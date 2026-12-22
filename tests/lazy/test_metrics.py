# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey

import copy
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn import base as sklearn_base
from sklearn import impute
from sklearn import preprocessing
import standins

import lazy
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics
from lazy.models import registry

GRID = np.linspace(0.0, 2.0, 401)


def _gaussian_grid_pdfs(centres, sigma):
    return stats.norm.pdf(GRID[None, :], loc=centres[:, None], scale=sigma)


def test_point_metrics_match_challenge_definitions():
    rng = np.random.default_rng(1)
    y_true = rng.uniform(0.1, 1.5, 20000)
    ez = rng.normal(0.01, 0.02, y_true.size)
    ez[:400] = 0.5  # gross outliers
    y_pred = y_true + ez * (1 + y_true)
    result = metrics.point_metrics(y_true, y_pred, scale="1+y")
    assert result.bias == pytest.approx(0.01, abs=1e-3)
    assert result.sigma_mad == pytest.approx(0.02, abs=2e-3)
    assert result.sigma_iqr == pytest.approx(0.02, abs=2e-3)
    assert result.outlier_threshold == pytest.approx(
        max(0.06, 3 * result.sigma_iqr)
    )
    # injected outliers plus the N(0.01, 0.02) tail beyond |ez| > 0.06
    tail = stats.norm.sf((0.06 - 0.01) / 0.02) + stats.norm.cdf(
        (-0.06 - 0.01) / 0.02
    )
    assert result.outlier_rate == pytest.approx(0.02 + 0.98 * tail, abs=3e-3)
    assert result.outlier_rate_015 == pytest.approx(0.02, abs=1e-3)


def test_outlier_threshold_has_006_floor():
    y_true = np.linspace(0.2, 1.0, 1000)
    y_pred = y_true * (1 + 1e-4 * np.sign(np.sin(np.arange(1000))))
    assert metrics.point_metrics(y_true, y_pred).outlier_threshold == 0.06


def test_normalization_and_point_estimates():
    centres = np.array([0.3, 0.9, 1.5])
    _, density = metrics.normalize_grid_pdfs(
        GRID, 5.0 * _gaussian_grid_pdfs(centres, 0.05)
    )
    np.testing.assert_allclose(
        np.trapezoid(density, GRID, axis=1), 1.0, atol=1e-10
    )
    estimates = metrics.grid_point_estimates(GRID, density)
    for key in ("mode", "peak_mean", "mean", "median"):
        np.testing.assert_allclose(estimates[key], centres, atol=0.006)


def test_calibrated_gaussians_give_uniform_pit_and_correct_cde_loss():
    rng = np.random.default_rng(2)
    sigma = 0.05
    centres = rng.uniform(0.4, 1.6, 20000)
    y_true = rng.normal(centres, sigma)
    pdfs = _gaussian_grid_pdfs(centres, sigma)
    scores, pit = metrics.pdf_metrics(y_true, GRID, pdfs)
    assert scores.pit_ks < 0.012
    assert scores.pit_ks_pvalue > 0.01
    assert scores.pit_rmse < 0.01
    assert scores.pit_kl < 0.005
    assert abs(scores.pit_cvm) < 0.5
    assert scores.pit_ad1 < 3.0 and scores.pit_ad2 < 5.0
    # E[int p^2] - 2 E[p(y_true)] for the true Gaussian model:
    expected = 1 / (2 * np.sqrt(np.pi) * sigma) - 2 / (
        2 * np.sqrt(np.pi) * sigma
    )
    assert scores.cde_loss == pytest.approx(expected, rel=0.02)
    assert np.all((pit >= 0) & (pit <= 1))


def test_cde_loss_prefers_correct_width():
    rng = np.random.default_rng(3)
    centres = rng.uniform(0.4, 1.6, 5000)
    y_true = rng.normal(centres, 0.05)
    right = metrics.cde_loss(y_true, GRID, _gaussian_grid_pdfs(centres, 0.05))
    too_wide = metrics.cde_loss(y_true, GRID, _gaussian_grid_pdfs(centres, 0.2))
    too_narrow = metrics.cde_loss(
        y_true, GRID, _gaussian_grid_pdfs(centres, 0.01)
    )
    assert right < too_wide and right < too_narrow


def test_anderson_darling_is_small_for_uniform_and_large_for_skewed():
    rng = np.random.default_rng(4)
    uniform = rng.uniform(size=20000)
    skewed = rng.beta(2.0, 5.0, size=20000)
    for cut in metrics.AD_CUTS:
        assert metrics.anderson_darling_dc1(uniform, *cut) < 3.0
        assert metrics.anderson_darling_dc1(skewed, *cut) > 100.0


def test_z_weight_ignores_a_secondary_peak():
    """z_WEIGHT averages only over the main peak.

    So a far secondary peak that drags the full-PDF mean must leave it alone.
    """
    grid = GRID
    main = stats.norm.pdf(grid, 0.5, 0.03)
    secondary = 0.3 * stats.norm.pdf(grid, 1.6, 0.03)
    _, dens = metrics.normalize_grid_pdfs(grid, (main + secondary)[None, :])
    est = metrics.grid_point_estimates(grid, dens)
    assert est["peak_mean"][0] == pytest.approx(0.5, abs=0.01)
    assert est["mean"][0] > 0.7  # the secondary peak moves the mean


def test_cde_loss_uses_the_nearest_grid_point():
    """DC1 and Cal-PIT read the density at the nearest grid point.

    That is the exact bin value for a piecewise-constant density.
    """
    grid = np.array([0.0, 1.0, 2.0])
    pdfs = np.array([[0.0, 1.0, 0.0]])
    pdfs = metrics.normalize_grid_pdfs(grid, pdfs)[1]
    # 0.6 is nearest to grid point 1.0, so the likelihood is that bin's density
    at_truth = (
        np.trapezoid(pdfs[0] ** 2, grid)
        - metrics.cde_loss(np.array([0.6]), grid, pdfs)
    ) / 2
    assert at_truth == pytest.approx(pdfs[0, 1])


def test_a_non_finite_truth_is_refused_rather_than_scored():
    """A NaN truth used to match the last grid point and score finitely."""
    centers = np.linspace(0.005, 1.995, 200)
    pdfs = np.ones((2, 200))
    with pytest.raises(ValueError, match="non-finite"):
        metrics.cde_loss(np.array([0.5, np.nan]), centers, pdfs)


def _histogram_case():
    edges = np.concatenate([[0.0], np.cumsum(np.geomspace(0.002, 0.2, 40))])
    grid = grid_lib.Grid.from_edges(edges, normalization="histogram")
    rng = np.random.default_rng(3)
    pdfs = rng.gamma(2.0, size=(25, grid.n_bins))
    y_true = rng.uniform(grid.y_min, grid.y_max, 25)
    return grid, pdfs, y_true


def test_a_trapezoid_grid_scores_like_its_centres():
    grid = grid_lib.Grid.linear(0.0, 2.0, 100, normalization="trapezoid")
    rng = np.random.default_rng(4)
    pdfs = rng.gamma(2.0, size=(10, 100))
    y_true = rng.uniform(0.0, 2.0, 10)
    assert metrics.cde_loss(y_true, grid, pdfs) == metrics.cde_loss(
        y_true, grid.centers, pdfs
    )


def test_point_metrics_leave_residuals_unscaled_by_default():
    y_true = np.array([0.0, 1.0, 3.0, 10.0])
    y_pred = np.array([0.1, 1.2, 3.1, 14.0])
    plain = metrics.point_metrics(y_true, y_pred)
    assert plain == metrics.point_metrics(y_true, y_pred, scale="none")
    scaled = metrics.point_metrics(y_true, y_pred, scale="1+y")
    assert scaled.scale == "1+y"
    assert scaled.bias == np.median((y_pred - y_true) / (1 + y_true))
    assert plain.scale == "none"
    residual = y_pred - y_true
    assert plain.bias == np.median(residual)
    assert plain.outlier_rate_015 == np.mean(np.abs(residual) > 0.15)
    assert plain.median_abs_error == np.median(np.abs(residual))
    with pytest.raises(ValueError, match="scale must be one of"):
        metrics.point_metrics(y_true, y_pred, scale="log")


def test_the_summary_table_records_the_residual_scale():
    grid, pdfs, y_true = _histogram_case()
    table = metrics.summarize(y_true, grid, pdfs, scale="1+y", point="mode")
    assert table.columns[:2].tolist() == ["point_estimate", "scale"]
    assert table["scale"].iloc[0] == "1+y"
    plain = metrics.summarize(y_true, grid, pdfs, point="mode")
    assert plain["scale"].iloc[0] == "none"
    y_pred = metrics.grid_point_estimates(grid, pdfs)["mode"]
    assert plain["bias"].iloc[0] == np.median(y_pred - y_true)
    pdf_columns = ["cde_loss", "pit_ks", "pit_ad1"]
    pd.testing.assert_frame_equal(plain[pdf_columns], table[pdf_columns])


FINE_GRID = np.linspace(0.0, 2.0, 4001)


def _gaussian_crps(y_true, mean, sigma):
    z = (y_true - mean) / sigma
    return sigma * (
        z * (2 * stats.norm.cdf(z) - 1)
        + 2 * stats.norm.pdf(z)
        - 1 / np.sqrt(np.pi)
    )


def test_crps_of_a_gaussian_matches_the_closed_form():
    rng = np.random.default_rng(5)
    sigma = 0.05
    centres = rng.uniform(0.5, 1.5, 200)
    y_true = centres + rng.normal(0.0, 2.0 * sigma, centres.size)
    pdfs = stats.norm.pdf(FINE_GRID[None, :], loc=centres[:, None], scale=sigma)
    expected = _gaussian_crps(y_true, centres, sigma)
    np.testing.assert_allclose(
        metrics.per_object_crps(y_true, FINE_GRID, pdfs),
        expected,
        rtol=1e-5,
        atol=1e-7,
    )
    assert metrics.crps(y_true, FINE_GRID, pdfs) == pytest.approx(
        expected.mean(), rel=1e-5
    )


def test_crps_of_a_point_mass_is_the_absolute_error():
    # All mass in one histogram bin of width 1e-6 at 1.0.
    edges = np.array([0.0, 1.0, 1.0 + 1e-6, 2.0])
    grid = grid_lib.Grid.from_edges(edges, normalization="histogram")
    pdfs = np.array([[0.0, 1.0, 0.0]] * 3)
    y_true = np.array([0.25, 1.75, 3.0])
    np.testing.assert_allclose(
        metrics.per_object_crps(y_true, grid, pdfs),
        np.abs(y_true - 1.0),
        atol=1e-6,
    )


def test_crps_is_exact_on_a_histogram_grid():
    # U(0, 3) as two unequal bins: the CDF is linear, and the CRPS at t is
    # ((t - a)^3 + (b - t)^3) / (3 L^2) inside, plus the distance outside.
    grid = grid_lib.Grid.from_edges([0.0, 1.0, 3.0], normalization="histogram")
    y_true = np.array([0.5, 2.2, -1.0, 4.0])
    inside = np.clip(y_true, 0.0, 3.0)
    expected = (inside**3 + (3.0 - inside) ** 3) / 27.0 + np.abs(
        y_true - inside
    )
    np.testing.assert_allclose(
        metrics.per_object_crps(y_true, grid, np.ones((4, 2))),
        expected,
        rtol=1e-14,
    )


def test_crps_on_a_random_histogram_matches_brute_force():
    grid, pdfs, y_true = _histogram_case()
    y_true[:3] = [-0.5, grid.y_max + 0.3, grid.edges[7]]
    density = grid.normalize(pdfs)
    cdf_at_edges = np.column_stack(
        (np.zeros(len(density)), np.cumsum(density * grid.widths, axis=1))
    )
    expected = []
    for row, truth in zip(cdf_at_edges, y_true):
        # Midpoint sums on a fine grid holding the step and every kink.
        fine = np.union1d(
            np.linspace(-1.0, grid.y_max + 1.0, 200001),
            np.append(grid.edges, truth),
        )
        middles = 0.5 * (fine[1:] + fine[:-1])
        cdf = np.interp(middles, grid.edges, row, left=0.0, right=1.0)
        step = (middles >= truth).astype(float)
        expected.append(np.sum((cdf - step) ** 2 * np.diff(fine)))
    np.testing.assert_allclose(
        metrics.per_object_crps(y_true, grid, pdfs), expected, rtol=1e-8
    )


def test_crps_prefers_the_correct_width():
    rng = np.random.default_rng(6)
    centres = rng.uniform(0.4, 1.6, 5000)
    y_true = rng.normal(centres, 0.05)
    right = metrics.crps(y_true, GRID, _gaussian_grid_pdfs(centres, 0.05))
    for sigma in (0.01, 0.2):
        wrong = metrics.crps(y_true, GRID, _gaussian_grid_pdfs(centres, sigma))
        assert right < wrong


def _reference_crps_piecewise_linear(truth, nodes, cdf):
    """Independent copy of the pre-refactor 1-D-node CRPS formula."""
    widths = np.diff(nodes)
    lower, upper = cdf[:, :-1], cdf[:, 1:]
    below = widths * (lower**2 + lower * upper + upper**2) / 3.0
    lower, upper = lower - 1.0, upper - 1.0
    above = widths * (lower**2 + lower * upper + upper**2) / 3.0
    below_before = np.concatenate(
        [np.zeros((len(cdf), 1)), np.cumsum(below, axis=1)], axis=1
    )
    above_before = np.concatenate(
        [np.zeros((len(cdf), 1)), np.cumsum(above, axis=1)], axis=1
    )
    rows = np.arange(truth.size)
    index = np.clip(
        np.searchsorted(nodes, truth, side="right") - 1, 0, widths.size - 1
    )
    start, stop = nodes[index], nodes[index + 1]
    split = np.clip(truth, start, stop)
    cdf_start, cdf_stop = cdf[rows, index], cdf[rows, index + 1]
    cdf_split = cdf_start + (cdf_stop - cdf_start) * (split - start) / (
        stop - start
    )
    left = (
        (split - start)
        * (cdf_start**2 + cdf_start * cdf_split + cdf_split**2)
        / 3.0
    )
    right = (
        (stop - split)
        * (
            (cdf_split - 1.0) ** 2
            + (cdf_split - 1.0) * (cdf_stop - 1.0)
            + (cdf_stop - 1.0) ** 2
        )
        / 3.0
    )
    after = above_before[:, -1] - above_before[rows, index + 1]
    outside = np.maximum(nodes[0] - truth, 0.0) + np.maximum(
        truth - nodes[-1], 0.0
    )
    return below_before[rows, index] + left + right + after + outside


def test_per_object_crps_is_bit_identical_to_the_reference_formula():
    """Pins bits to guard the CRPS refactor; other tests check correctness."""
    hist_grid, hist_pdfs, hist_true = _histogram_case()
    hist_true[:3] = [-0.5, hist_grid.y_max + 0.3, hist_grid.edges[7]]
    hist_density = hist_grid.normalize(hist_pdfs)
    hist_mass = hist_density * hist_grid.widths
    hist_cdf = np.concatenate(
        [np.zeros((len(hist_density), 1)), np.cumsum(hist_mass, axis=1)], axis=1
    )
    np.testing.assert_array_equal(
        metrics.per_object_crps(hist_true, hist_grid, hist_pdfs),
        _reference_crps_piecewise_linear(hist_true, hist_grid.edges, hist_cdf),
    )

    trap_grid = grid_lib.Grid.from_centers(GRID)
    rng = np.random.default_rng(19)
    centres = rng.uniform(0.3, 1.7, 12)
    trap_pdfs = _gaussian_grid_pdfs(centres, 0.08)
    trap_true = rng.uniform(-0.2, 2.2, 12)
    trap_true[:3] = [-0.2, 2.2, trap_grid.centers[17]]
    trap_density = trap_grid.normalize(trap_pdfs)
    increments = (
        0.5
        * (trap_density[:, :-1] + trap_density[:, 1:])
        * np.diff(trap_grid.centers)
    )
    trap_cdf = np.concatenate(
        [np.zeros((len(trap_density), 1)), np.cumsum(increments, axis=1)],
        axis=1,
    )
    np.testing.assert_array_equal(
        metrics.per_object_crps(trap_true, trap_grid, trap_pdfs),
        _reference_crps_piecewise_linear(
            trap_true, trap_grid.centers, trap_cdf
        ),
    )


def test_nll_of_a_gaussian_is_minus_its_log_density():
    sigma = 0.05
    centres = np.array([0.5, 1.0, 1.4])
    # Truths on grid points, where the nearest-point density is exact.
    y_true = FINE_GRID[[1100, 2050, 3100]]
    pdfs = stats.norm.pdf(FINE_GRID[None, :], loc=centres[:, None], scale=sigma)
    expected = -stats.norm.logpdf(y_true, centres, sigma)
    np.testing.assert_allclose(
        metrics.per_object_nll(y_true, FINE_GRID, pdfs), expected, rtol=1e-9
    )
    assert metrics.nll(y_true, FINE_GRID, pdfs) == pytest.approx(
        expected.mean(), rel=1e-9
    )


def test_nll_reads_the_density_the_cde_loss_reads():
    grid, pdfs, y_true = _histogram_case()
    _, _, at_truth, _ = metrics.evaluate_grid_at_truth(y_true, grid, pdfs)
    np.testing.assert_allclose(
        metrics.per_object_nll(y_true, grid, pdfs), -np.log(at_truth)
    )


def test_nll_clips_a_zero_density_at_the_floor():
    grid = grid_lib.Grid.linear(0.0, 2.0, 100, normalization="histogram")
    pdfs = np.ones((2, 100))
    y_true = np.array([1.0, 5.0])  # The second lies off the grid.
    scores = metrics.per_object_nll(y_true, grid, pdfs)
    assert scores[0] == pytest.approx(np.log(2.0))
    assert scores[1] == pytest.approx(-np.log(metrics.NLL_DENSITY_FLOOR))
    assert np.isfinite(metrics.nll(y_true, grid, pdfs))
    assert metrics.per_object_nll(y_true, grid, pdfs, floor=1e-3)[
        1
    ] == pytest.approx(-np.log(1e-3))
    with pytest.raises(ValueError, match="floor must be positive"):
        metrics.nll(y_true, grid, pdfs, floor=0.0)


def test_pinball_loss_matches_a_hand_computation():
    y_true = np.array([1.0, 2.0])
    quantiles = np.array([[0.5, 1.5], [2.5, 3.0]])
    levels = np.array([0.1, 0.9])
    # Residuals y - q: [[0.5, -0.5], [-0.5, -1.0]].
    # Losses: [[0.1 * 0.5, 0.1 * 0.5], [0.9 * 0.5, 0.1 * 1.0]].
    expected = (0.05 + 0.05 + 0.45 + 0.1) / 4
    assert metrics.pinball_loss(y_true, quantiles, levels) == pytest.approx(
        expected
    )
    # One level, as a 1-D array of quantiles and a scalar level.
    assert metrics.pinball_loss(y_true, quantiles[:, 0], 0.1) == pytest.approx(
        (0.05 + 0.45) / 2
    )
    assert metrics.pinball_loss(
        y_true, quantiles[:, 0], [0.1]
    ) == metrics.pinball_loss(y_true, quantiles[:, :1], [0.1])
    # At the median it is half the absolute error.
    assert metrics.pinball_loss(y_true, quantiles[:, 1], 0.5) == pytest.approx(
        0.5 * np.mean(np.abs(y_true - quantiles[:, 1]))
    )


def test_pinball_loss_is_minimised_at_the_true_quantile():
    rng = np.random.default_rng(7)
    y_true = rng.normal(0.0, 1.0, 200000)
    for tau in (0.1, 0.5, 0.84):
        true_quantile = stats.norm.ppf(tau)
        shifts = np.linspace(-0.5, 0.5, 21)
        losses = [
            metrics.pinball_loss(
                y_true, np.full(y_true.size, true_quantile + shift), tau
            )
            for shift in shifts
        ]
        assert abs(shifts[np.argmin(losses)]) < 0.06


def test_twice_the_mean_pinball_loss_over_levels_is_the_crps():
    sigma = 0.05
    centres = np.array([0.6, 1.0, 1.3])
    y_true = np.array([0.65, 0.9, 1.3])
    levels = (np.arange(20000) + 0.5) / 20000
    quantiles = stats.norm.ppf(
        levels[None, :], loc=centres[:, None], scale=sigma
    )
    pdfs = stats.norm.pdf(FINE_GRID[None, :], loc=centres[:, None], scale=sigma)
    assert 2 * metrics.pinball_loss(y_true, quantiles, levels) == pytest.approx(
        metrics.crps(y_true, FINE_GRID, pdfs), rel=1e-4
    )


def test_pinball_loss_validates_its_inputs():
    y_true = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="one column per level"):
        metrics.pinball_loss(y_true, np.zeros((2, 3)), [0.1, 0.9])
    with pytest.raises(ValueError, match="one row per truth"):
        metrics.pinball_loss(y_true, np.zeros((3, 2)), [0.1, 0.9])
    with pytest.raises(ValueError, match="within"):
        metrics.pinball_loss(y_true, np.zeros((2, 1)), [1.5])
    with pytest.raises(ValueError, match="non-finite"):
        metrics.pinball_loss(y_true, np.array([0.0, np.nan]), 0.5)
    with pytest.raises(ValueError, match="1D"):
        metrics.pinball_loss(np.zeros((2, 1)), np.zeros((2, 1)), [0.5])


def test_crps_and_nll_validate_their_inputs():
    pdfs = np.ones((2, GRID.size))
    with pytest.raises(ValueError, match="one value per PDF"):
        metrics.crps(np.array([0.5]), GRID, pdfs)
    with pytest.raises(ValueError, match="non-finite"):
        metrics.nll(np.array([0.5, np.inf]), GRID, pdfs)
    with pytest.raises(ValueError, match="shape"):
        metrics.crps(np.array([0.5, 1.0]), GRID, pdfs[:, :-1])


@pytest.mark.parametrize("histogram", [False, True])
def test_per_object_metrics_equals_the_three_functions_to_the_bit(histogram):
    grid, pdfs, y_true = _histogram_case()
    # Two truths off the grid, where the density and PIT are clipped.
    y_true[:2] = grid.y_min - 1.0, grid.y_max + 1.0
    if not histogram:
        grid = grid.centers
    cde_terms, pit = metrics.per_object_scores(y_true, grid, pdfs)
    expected = (
        cde_terms,
        pit,
        metrics.per_object_crps(y_true, grid, pdfs),
        metrics.per_object_nll(y_true, grid, pdfs, floor=1e-3),
    )
    got = metrics.per_object_metrics(y_true, grid, pdfs, floor=1e-3)
    for value, reference in zip(got, expected, strict=True):
        np.testing.assert_array_equal(value, reference)


def test_the_summary_table_adds_crps_and_nll():
    grid, pdfs, y_true = _histogram_case()
    table = metrics.summarize(y_true, grid, pdfs, point="mode")
    assert table.columns[-2:].tolist() == ["crps", "nll"]
    assert table["crps"].iloc[0] == metrics.crps(y_true, grid, pdfs)
    assert table["nll"].iloc[0] == metrics.nll(y_true, grid, pdfs)
    scores, _ = metrics.pdf_metrics(y_true, grid, pdfs)
    assert scores.crps == table["crps"].iloc[0]
    assert scores.nll == table["nll"].iloc[0]
    y_pred = metrics.grid_point_estimates(grid, pdfs)["mode"]
    cde_terms, pit = metrics.per_object_scores(y_true, grid, pdfs)
    pd.testing.assert_frame_equal(
        metrics.summarize_scores(
            y_true,
            y_pred,
            cde_terms,
            pit,
            point="mode",
            crps_terms=metrics.per_object_crps(y_true, grid, pdfs),
            nll_terms=metrics.per_object_nll(y_true, grid, pdfs),
        ),
        table,
    )
    # Without the per-object terms the columns are there, as NaN.
    partial = metrics.summarize_scores(
        y_true, y_pred, cde_terms, pit, point="mode"
    )
    assert partial.columns.tolist() == table.columns.tolist()
    assert partial[["crps", "nll"]].isna().all(axis=None)
    assert (
        metrics.summarize_scores(y_true, y_pred, cde_terms, pit)[
            "point_estimate"
        ].iloc[0]
        == "median"
    )
    with pytest.raises(ValueError, match="one value per object"):
        metrics.summarize_scores(
            y_true, y_pred, cde_terms, pit, crps_terms=np.zeros(3)
        )


def _streamed_inputs():
    grid, pdfs, y_true = _histogram_case()
    y_pred = metrics.grid_point_estimate(grid, pdfs, "median")
    cde_terms, pit, crps_terms, nll_terms = metrics.per_object_metrics(
        y_true, grid, pdfs
    )
    inputs = {
        "y_true": y_true,
        "y_pred": y_pred,
        "cde_terms": cde_terms,
        "pit": pit,
        "crps_terms": crps_terms,
        "nll_terms": nll_terms,
    }
    return grid, pdfs, inputs


def test_summarize_scores_rejects_short_cde_and_pit_vectors():
    with pytest.raises(ValueError, match=r"cde_terms.*expected shape \(3,\)"):
        metrics.summarize_scores(
            [1, 2, 3], [1, 2, 3], [2, 3], [0.1, 0.7], point="median"
        )


@pytest.mark.parametrize(
    "field", ["y_pred", "cde_terms", "pit", "crps_terms", "nll_terms"]
)
def test_summarize_scores_rejects_a_dropped_row_in_any_vector(field):
    _, _, inputs = _streamed_inputs()
    expected_n = len(inputs["y_true"])
    inputs[field] = inputs[field][:-1]
    with pytest.raises(
        ValueError, match=rf"{field}.*expected shape \({expected_n},\)"
    ):
        metrics.summarize_scores(point="median", **inputs)


@pytest.mark.parametrize(
    "field",
    ["y_true", "y_pred", "cde_terms", "pit", "crps_terms", "nll_terms"],
)
def test_summarize_scores_rejects_two_dimensional_vectors(field):
    _, _, inputs = _streamed_inputs()
    inputs[field] = inputs[field][:, None]
    expected = (
        r"y_true.*non-empty 1D"
        if field == "y_true"
        else rf"{field}.*expected shape"
    )
    with pytest.raises(ValueError, match=expected):
        metrics.summarize_scores(point="median", **inputs)


def test_summarize_scores_rejects_empty_targets():
    empty = np.array([], dtype=float)
    with pytest.raises(ValueError, match=r"y_true.*non-empty 1D"):
        metrics.summarize_scores(empty, empty, empty, empty, point="median")


def test_summarize_scores_joins_valid_blocks_to_match_summarize():
    grid, pdfs, inputs = _streamed_inputs()
    y_true = inputs["y_true"]
    slices = (slice(0, 9), slice(9, 17), slice(17, len(y_true)))
    blocks = [
        (
            metrics.grid_point_estimate(grid, pdfs[s], "median"),
            *metrics.per_object_metrics(y_true[s], grid, pdfs[s]),
        )
        for s in slices
    ]
    joined = [
        np.concatenate([block[index] for block in blocks]) for index in range(5)
    ]
    got = metrics.summarize_scores(
        y_true,
        joined[0],
        joined[1],
        joined[2],
        point="median",
        label="chunked",
        scale="1+y",
        crps_terms=joined[3],
        nll_terms=joined[4],
    )
    expected = metrics.summarize(
        y_true, grid, pdfs, point="median", label="chunked", scale="1+y"
    )
    pd.testing.assert_frame_equal(got, expected)


@pytest.mark.parametrize("histogram", [False, True])
def test_normalizing_leaves_the_callers_densities_unchanged(histogram):
    pdfs = np.array([[np.nan, -1.0, 2.0, np.inf], [0.0, 0.0, 0.0, 0.0]])
    before = pdfs.copy()
    grid = grid_lib.Grid.linear(
        0.0, 4.0, 4, normalization="histogram" if histogram else "trapezoid"
    )
    metrics.normalize_grid_pdfs(grid, pdfs)
    np.testing.assert_array_equal(pdfs, before)


@pytest.mark.parametrize("normalization", ["trapezoid", "histogram"])
def test_pit_never_exceeds_one_by_rounding(normalization):
    grid = grid_lib.Grid.linear(0.0, 1.0, 50, normalization=normalization)
    pdfs = np.random.default_rng(0).random((2000, 50))
    # Just below the last node of the CDF, where the cumulative sum ends.
    last = grid.y_max if normalization == "histogram" else grid.centers[-1]
    y_true = np.full(2000, np.nextafter(last, 0.0))
    pit = metrics.evaluate_grid_at_truth(y_true, grid, pdfs)[3]
    assert pit.max() <= 1.0


def test_a_truth_on_the_last_edge_of_a_histogram_grid_is_inside():
    """As in np.histogram, the last edge closes the last bin."""
    grid = grid_lib.Grid.linear(0.0, 3.0, 30, normalization="histogram")
    pdfs = np.ones((3, 30))
    y_true = np.array([0.0, 1.5, 3.0])
    np.testing.assert_allclose(
        metrics.per_object_nll(y_true, grid, pdfs), np.log(3.0)
    )
    density = metrics.evaluate_grid_at_truth(y_true, grid, pdfs)[2]
    np.testing.assert_allclose(density, 1.0 / 3.0)
    scores = metrics.per_object_scores(y_true, grid, pdfs)[0]
    np.testing.assert_allclose(scores, scores[1])


@pytest.mark.parametrize("normalization", ["trapezoid", "histogram"])
def test_one_point_estimate_equals_its_entry_in_the_full_set(normalization):
    rng = np.random.default_rng(3)
    edges = np.sort(rng.normal(size=41))
    grid = grid_lib.Grid.from_edges(edges, normalization=normalization)
    pdfs = rng.random((20, grid.n_bins)) ** 8
    pdfs[3] = 0.0  # An empty row takes the uniform fallback.
    every = metrics.grid_point_estimates(grid, pdfs)
    for method in metrics.POINT_ESTIMATORS:
        np.testing.assert_array_equal(
            metrics.grid_point_estimate(grid, pdfs, method), every[method]
        )


def test_an_unknown_point_estimate_is_refused():
    with pytest.raises(ValueError, match="method must be one of"):
        metrics.grid_point_estimate(np.linspace(0, 1, 5), np.ones((1, 5)), "x")


@pytest.mark.parametrize(
    "function", [metrics.evaluate_grid_pdfs, metrics.summarize]
)
def test_a_bad_grid_is_reported_before_a_bad_point(function):
    with pytest.raises(ValueError, match="expected y_grid shape"):
        function(np.ones(2), np.linspace(0, 1, 5), np.ones((2, 4)), point="x")


@pytest.mark.parametrize("score", metrics.DENSITY_SCORES)
def test_a_density_scorer_is_minus_the_score_of_the_densities(score):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 3))
    y = 2.0 * X[:, 0] + rng.normal(0.0, 0.1, 60)
    model = standins.HistogramStandIn(n_estimators=2, progress=False)
    model.fit(X, y)
    grid = grid_lib.Grid.linear(-6.0, 6.0, 40, normalization="trapezoid")
    scorer = pickle.loads(pickle.dumps(metrics.density_scorer(score, grid)))
    direct = getattr(metrics, score)(y, grid, model.predict_proba(X, grid))
    np.testing.assert_allclose(scorer(model, X, y), -direct, rtol=1e-12)


def test_a_density_scorer_computes_only_its_own_score(monkeypatch):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(30, 2))
    y = X[:, 0] + rng.normal(0.0, 0.1, 30)
    pipe = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        standins.HistogramStandIn(n_estimators=1, progress=False),
    ).fit(X, y)
    expected = -pipe.evaluate(X, y, method="mode")["nll"].iloc[0]
    asked = []
    row_terms = metrics._native_row_terms

    def recorded(truth, dist, names, **kwargs):
        asked.append(tuple(names))
        return row_terms(truth, dist, names, **kwargs)

    monkeypatch.setattr(metrics, "_native_row_terms", recorded)
    monkeypatch.setattr(metrics, "summarize_scores", None)
    assert metrics.density_scorer("nll")(pipe, X, y) == expected
    assert set(asked) == {("nll",)}


def test_an_unknown_density_score_is_refused():
    with pytest.raises(ValueError, match="score must be one of"):
        metrics.density_scorer("mae")


def test_a_density_scorer_refuses_a_bad_grid_before_any_scoring():
    metrics.density_scorer("crps", np.array([0.0, 1.0, 2.0]))
    metrics.density_scorer("crps", "native")
    with pytest.raises(ValueError, match="evenly spaced"):
        metrics.density_scorer("crps", np.array([0.0, 1.0, 3.0]))
    with pytest.raises(ValueError, match="bogus"):
        metrics.density_scorer("crps", "bogus")


def test_a_density_scorer_names_an_estimator_it_cannot_score():
    scorer = metrics.density_scorer("crps")
    with pytest.raises(TypeError, match="needs a lazy model or a LazyPipeline"):
        scorer(object(), np.zeros((2, 1)), np.zeros(2))


def test_the_default_density_scorer_matches_crps_on_regression(monkeypatch):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(30, 2))
    y = X[:, 0] + rng.normal(0.0, 0.1, 30)
    model = standins.HistogramStandIn(n_estimators=1, progress=False).fit(X, y)
    asked = []
    row_terms = metrics._native_row_terms

    def recorded(truth, dist, names, **kwargs):
        asked.append(tuple(names))
        return row_terms(truth, dist, names, **kwargs)

    monkeypatch.setattr(metrics, "_native_row_terms", recorded)
    default_scorer = pickle.loads(pickle.dumps(metrics.density_scorer()))
    crps_scorer = metrics.density_scorer("crps")
    expected = crps_scorer(model, X, y)
    assert default_scorer(model, X, y) == expected
    assert set(asked) == {("crps",)}


@pytest.mark.parametrize("score", ["brier", "log_loss", "rps"])
def test_a_regressor_refuses_classification_only_scorers(score):
    rng = np.random.default_rng(6)
    X = rng.normal(size=(20, 2))
    y = X[:, 0] + rng.normal(0.0, 0.1, 20)
    model = standins.HistogramStandIn(n_estimators=1, progress=False).fit(X, y)
    scorer = metrics.density_scorer(score)
    with pytest.raises(ValueError, match=f"(?=.*{score})(?=.*regression)"):
        scorer(model, X, y)


def test_row_scores_deduplicates_alias_names_and_keeps_requested_keys(
    monkeypatch,
):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(20, 2))
    y = X[:, 0] + rng.normal(0.0, 0.1, 20)
    model = standins.HistogramStandIn(n_estimators=1, progress=False).fit(X, y)
    asked = []
    row_terms = metrics._native_row_terms

    def recorded(truth, dist, names, **kwargs):
        asked.append(tuple(names))
        return row_terms(truth, dist, names, **kwargs)

    monkeypatch.setattr(metrics, "_native_row_terms", recorded)
    rows = model._row_scores(X, y, None, ("auto", "crps"))
    assert set(asked) == {("crps",)}
    assert set(rows.terms) == {"auto", "crps"}
    np.testing.assert_array_equal(rows.terms["auto"], rows.terms["crps"])


@pytest.mark.parametrize(
    "function", [metrics.summarize, metrics.evaluate_grid_pdfs]
)
def test_a_point_estimate_left_out_of_a_summary_uses_median_without_warning(
    function,
):
    grid, pdfs, y_true = _histogram_case()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        default = function(y_true, grid, pdfs)
        explicit = function(y_true, grid, pdfs, point="median")
        mode_res = function(y_true, grid, pdfs, point="mode")
    if isinstance(default, tuple):
        assert default[0] == explicit[0]
        assert default[1] == explicit[1]
        np.testing.assert_array_equal(default[2], explicit[2])
        assert mode_res[0] != default[0]
    else:
        pd.testing.assert_frame_equal(default, explicit)
        assert default["point_estimate"].iloc[0] == "median"
        assert mode_res["point_estimate"].iloc[0] == "mode"


def test_pit_coverage_matches_closed_form_and_boundary_oracles():
    # Dyadic points make |pit - 0.5| == 0.5 * q exact in IEEE-754 float64.
    pit = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    # |pit - 0.5| is [0.5, 0.25, 0.0, 0.25, 0.5].
    levels = np.array([0.0, 0.25, 0.5, 1.0])
    got = metrics.pit_coverage(pit, levels)
    np.testing.assert_array_equal(got, [0.2, 0.2, 0.6, 1.0])
    assert got.dtype == np.float64

    scalar = metrics.pit_coverage(pit, 0.5)
    assert scalar.shape == (1,)
    np.testing.assert_array_equal(scalar, [0.6])

    empty = metrics.pit_coverage(pit, [])
    assert empty.shape == (0,)
    assert empty.dtype == np.float64

    # Finite values outside [0, 1] are kept and miss every level in [0, 1].
    outside = metrics.pit_coverage([-0.5, 0.5, 1.5], [0.0, 1.0])
    np.testing.assert_array_equal(outside, [1.0 / 3.0, 1.0 / 3.0])
    extreme = metrics.pit_coverage([-1e308, 1e308], [0.0, 1.0])
    np.testing.assert_array_equal(extreme, [0.0, 0.0])


def test_pit_coverage_is_bit_identical_to_the_direct_definition():
    rng = np.random.default_rng(19)
    pit = np.r_[rng.uniform(0.0, 1.0, 300), [0.0, 0.25, 0.5, 0.75, 1.0]]
    levels = np.r_[rng.uniform(0.0, 1.0, 40), [0.0, 0.5, 0.5, 1.0]]
    ref = np.array(
        [np.mean(np.abs(pit - 0.5) <= 0.5 * q) for q in levels],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(metrics.pit_coverage(pit, levels), ref)


@pytest.mark.parametrize(
    ("pit", "levels", "pattern"),
    [
        ([], [0.5], "non-empty 1D"),
        ([[0.2, 0.8]], [0.5], "non-empty 1D"),
        (0.5, [0.5], "non-empty 1D"),
        ([0.2, np.nan], [0.5], "non-finite"),
        ([0.2, np.inf], [0.5], "non-finite"),
        ([0.2, -np.inf], [0.5], "non-finite"),
        ([0.2, 0.8], [-0.1], "within \\[0, 1\\]"),
        ([0.2, 0.8], [1.1], "within \\[0, 1\\]"),
        ([0.2, 0.8], [np.nan], "within \\[0, 1\\]"),
        ([0.2, 0.8], [np.inf], "within \\[0, 1\\]"),
        ([0.2, 0.8], [[0.5]], "within \\[0, 1\\]"),
    ],
)
def test_pit_coverage_refuses_invalid_inputs(pit, levels, pattern):
    with pytest.raises(ValueError, match=pattern):
        metrics.pit_coverage(pit, levels)


# -- native scores without y_grid (744-2) ------------------------------------


class _FixedDistributionDummy(lazy.base.BaseDensityRegressor):
    """Returns a fixed continuous distribution in optional row chunks."""

    def __init__(self, dist_factory, chunk_size=0, y_grid=None):
        self.dist_factory = dist_factory
        self.chunk_size = chunk_size
        self.y_grid = y_grid

    def _fit(self, X, y):
        return self

    def _predict_distribution(self, X):
        return self.dist_factory(len(X))

    def _distribution_chunks(self, X):
        full = self.dist_factory(len(X))
        step = self.chunk_size if self.chunk_size > 0 else len(X)
        for start in range(0, len(X), step):
            yield full[start : start + step]

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)


def _uniform_model(low, high, chunk_size=0):
    return _FixedDistributionDummy(
        lambda n: distributions.HistogramDistribution(
            [low, high], np.ones((n, 1))
        ),
        chunk_size=chunk_size,
    )


def test_native_scores_match_closed_form_uniform():
    low, high = 1.0, 3.0
    width = high - low
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 5)})
    y = np.array([1.2, 1.8, 2.0, 2.5, 2.9])
    model = _uniform_model(low, high).fit(X, y)

    expected_cde = 1.0 / width - 2.0 / width
    expected_nll = float(np.log(width))
    u = (y - low) / width
    expected_crps = float(np.mean(width * (u**3 + (1.0 - u) ** 3) / 3.0))

    table = model.evaluate(X, y)
    assert table["cde_loss"].iloc[0] == pytest.approx(
        expected_cde, rel=1e-12, abs=1e-12
    )
    assert table["nll"].iloc[0] == pytest.approx(
        expected_nll, rel=1e-12, abs=1e-12
    )
    assert table["crps"].iloc[0] == pytest.approx(
        expected_crps, rel=1e-12, abs=1e-12
    )
    assert metrics.density_scorer("cde_loss")(model, X, y) == pytest.approx(
        -expected_cde, rel=1e-12, abs=1e-12
    )
    assert metrics.density_scorer("nll")(model, X, y) == pytest.approx(
        -expected_nll, rel=1e-12, abs=1e-12
    )
    assert metrics.density_scorer("crps")(model, X, y) == pytest.approx(
        -expected_crps, rel=1e-12, abs=1e-12
    )
    assert metrics.density_scorer("auto")(model, X, y) == pytest.approx(
        -expected_crps, rel=1e-12, abs=1e-12
    )

    # Explicit y_grid stays bit-identical to metrics.summarize on legacy cols.
    grid = lazy.Grid.linear(0.5, 3.5, 20, normalization="histogram")
    pdfs = model.predict_proba(X, grid)
    got_grid = model.evaluate(X, y, y_grid=grid)
    legacy_grid = metrics.summarize(
        y, grid, pdfs, point="median", label=model.name_
    )
    assert list(got_grid.columns[: len(legacy_grid.columns)]) == list(
        legacy_grid.columns
    )
    pd.testing.assert_frame_equal(
        got_grid[legacy_grid.columns],
        legacy_grid,
        check_exact=True,
    )
    assert list(got_grid.columns[len(legacy_grid.columns) :]) == [
        "mae",
        "rmse",
        "coverage_0.68",
        "width_0.68",
        "coverage_0.95",
        "width_0.95",
    ]


def test_native_scores_for_quantile_and_mixture_distributions():
    X = pd.DataFrame({"x": np.arange(4.0)})
    y = np.array([0.2, 1.0, 2.2, 3.5])

    def make_quant(n):
        return distributions.QuantileDistribution(
            [0.2, 0.5, 0.8], np.tile([0.0, 1.0, 3.0], (n, 1))
        )

    q_model = _FixedDistributionDummy(make_quant).fit(X, y)
    q_dist = make_quant(len(X))
    # Knots: [-1, 0, 1, 3, 5]; levels: [0, 0.2, 0.5, 0.8, 1.0].
    # Segment densities: 0.2, 0.3, 0.15, 0.1; widths: 1, 1, 2, 2.
    expected_int_sq = 0.2**2 * 1.0 + 0.3**2 * 1.0 + 0.15**2 * 2.0 + 0.1**2 * 2.0
    expected_p = np.array([0.3, 0.15, 0.15, 0.1])
    q_table = q_model.evaluate(X, y)
    assert q_table["cde_loss"].iloc[0] == pytest.approx(
        float(np.mean(expected_int_sq - 2.0 * expected_p)),
        rel=1e-12,
        abs=1e-12,
    )
    assert q_table["nll"].iloc[0] == pytest.approx(
        float(np.mean(-np.log(expected_p))), rel=1e-12, abs=1e-12
    )
    assert q_table["crps"].iloc[0] == pytest.approx(
        float(np.mean(q_dist.crps(y))), rel=1e-12, abs=1e-12
    )

    def make_mix(n):
        h1 = distributions.HistogramDistribution([0.0, 2.0], np.ones((n, 1)))
        h2 = distributions.HistogramDistribution([1.0, 4.0], np.ones((n, 1)))
        return distributions.MixtureDistribution((h1, h2), [0.4, 0.6])

    m_model = _FixedDistributionDummy(make_mix).fit(X, y)
    flat = make_mix(len(X)).to_histogram()
    flat_model = _FixedDistributionDummy(lambda n: flat[:n]).fit(X, y)
    pd.testing.assert_frame_equal(
        m_model.evaluate(X, y),
        flat_model.evaluate(X, y),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_native_scores_atom_at_truth_raises_by_name_and_warns_once_in_eval():
    X = pd.DataFrame({"x": np.arange(6.0)})
    c = 2.0
    y = np.array([2.0, 2.0, 1.0, 2.0, 3.0, 2.0])
    pt_model = _FixedDistributionDummy(
        lambda n: distributions.HistogramDistribution([c, c], np.ones((n, 1))),
        chunk_size=2,
    ).fit(X, y)
    expected_crps = float(np.mean(np.abs(y - c)))
    assert metrics.density_scorer("crps")(pt_model, X, y) == pytest.approx(
        -expected_crps, rel=1e-12, abs=1e-12
    )
    assert metrics.density_scorer("auto")(pt_model, X, y) == pytest.approx(
        -expected_crps, rel=1e-12, abs=1e-12
    )
    with pytest.raises(ValueError, match="nll"):
        metrics.density_scorer("nll")(pt_model, X, y)
    with pytest.raises(ValueError, match="cde_loss"):
        metrics.density_scorer("cde_loss")(pt_model, X, y)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = pt_model.evaluate(X, y)
    lazy_warnings = [
        w for w in caught if issubclass(w.category, lazy.LazyWarning)
    ]
    assert len(lazy_warnings) == 1
    msg = str(lazy_warnings[0].message)
    assert "nll at an atom on 4 of 6" in msg
    assert "cde_loss on distributions with an atom on 6 of 6" in msg
    assert np.isnan(table["nll"].iloc[0])
    assert np.isnan(table["cde_loss"].iloc[0])
    assert table["crps"].iloc[0] == pytest.approx(
        expected_crps, rel=1e-12, abs=1e-12
    )


def test_native_scores_atom_away_from_truth_and_quantile_mixture_atoms():
    X = pd.DataFrame({"x": np.arange(3.0)})
    y = np.array([1.5, 2.5, 3.5])
    # Zero-width bucket at 0.0, away from every true value.
    bins = np.array([0.0, 0.0, 4.0])
    masses = np.tile([[0.2, 0.8]], (len(X), 1))
    away_model = _FixedDistributionDummy(
        lambda n: distributions.HistogramDistribution(bins, masses[:n])
    ).fit(X, y)
    # nll is finite because no atom lies at truth.
    expected_nll = float(-np.log(0.8 / 4.0))
    assert metrics.density_scorer("nll")(away_model, X, y) == pytest.approx(
        -expected_nll, rel=1e-12, abs=1e-12
    )
    # cde_loss is undefined because the distribution has an atom anywhere.
    with pytest.raises(ValueError, match="cde_loss.*anywhere"):
        metrics.density_scorer("cde_loss")(away_model, X, y)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = away_model.evaluate(X, y)
    lazy_warnings = [
        w for w in caught if issubclass(w.category, lazy.LazyWarning)
    ]
    assert len(lazy_warnings) == 1
    assert "cde_loss" in str(lazy_warnings[0].message)
    assert "nll" not in str(lazy_warnings[0].message)
    assert np.isnan(table["cde_loss"].iloc[0])
    assert table["nll"].iloc[0] == pytest.approx(
        expected_nll, rel=1e-12, abs=1e-12
    )

    # Tied quantile atom at truth (1.0) and away from truth (1.0 vs y=2.5).
    q_tied = distributions.QuantileDistribution(
        [0.2, 0.5, 0.8], np.array([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    )
    q_at_model = _FixedDistributionDummy(lambda n: q_tied[:n]).fit(
        X[:2], np.array([1.0, 2.0])
    )
    with pytest.raises(ValueError, match="nll"):
        metrics.density_scorer("nll")(q_at_model, X[:2], np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="cde_loss"):
        metrics.density_scorer("cde_loss")(
            q_at_model, X[:2], np.array([1.0, 2.0])
        )
    q_away_model = _FixedDistributionDummy(lambda n: q_tied[:n]).fit(
        X[:2], np.array([0.5, 0.5])
    )
    assert np.isfinite(
        metrics.density_scorer("nll")(q_away_model, X[:2], np.array([0.5, 0.5]))
    )
    with pytest.raises(ValueError, match="cde_loss"):
        metrics.density_scorer("cde_loss")(
            q_away_model, X[:2], np.array([0.5, 0.5])
        )

    # Mixture of histogram and quantile with atom at truth.
    h_cont = distributions.HistogramDistribution([0.0, 2.0], np.ones((2, 1)))
    mix_atom = distributions.MixtureDistribution(
        (h_cont, q_tied), np.array([0.5, 0.5])
    )
    m_model = _FixedDistributionDummy(lambda n: mix_atom[:n]).fit(
        X[:2], np.array([1.0, 1.5])
    )
    with pytest.raises(ValueError, match="nll"):
        metrics.density_scorer("nll")(m_model, X[:2], np.array([1.0, 1.5]))
    with pytest.raises(ValueError, match="cde_loss"):
        metrics.density_scorer("cde_loss")(m_model, X[:2], np.array([1.0, 1.5]))


def test_native_scores_mixed_quantile_mixture_unnorm_edges_floor_and_pit():
    X = pd.DataFrame({"x": np.arange(4.0)})
    y = np.array([0.0, 1.0, 2.0, 5.0])  # edges, boundary, outside support

    # Unnormalized histogram masses: 5x scale must not affect density/integral.
    edges = np.array([0.0, 1.0, 2.0])
    masses = np.tile([[1.0, 3.0]], (len(X), 1))
    h_norm = distributions.HistogramDistribution(edges, masses)
    h_scaled = distributions.HistogramDistribution(edges, 5.0 * masses)
    np.testing.assert_allclose(
        h_scaled._pdf_rows(y), np.diag(h_scaled.pdf(y)), rtol=0.0, atol=1e-15
    )
    np.testing.assert_allclose(
        h_scaled._integral_sq(), h_norm._integral_sq(), rtol=0.0, atol=1e-15
    )
    # Row 3 (y=5.0) sits outside support -> NLL hits NLL_DENSITY_FLOOR.
    m_scaled = _FixedDistributionDummy(lambda n: h_scaled[:n]).fit(X, y)
    expected_nlls = -np.log(
        np.maximum(np.diag(h_norm.pdf(y)), metrics.NLL_DENSITY_FLOOR)
    )
    assert m_scaled.evaluate(X, y)["nll"].iloc[0] == pytest.approx(
        float(expected_nlls.mean()), rel=1e-12, abs=1e-12
    )

    # Mixture containing a quantile component works across crps, nll, cde_loss.
    h_part = distributions.HistogramDistribution(
        [0.0, 2.0], np.ones((len(X), 1))
    )
    q_part = distributions.QuantileDistribution(
        [0.2, 0.5, 0.8], np.tile([0.5, 1.5, 3.0], (len(X), 1))
    )
    mix = distributions.MixtureDistribution((h_part, q_part), [0.3, 0.7])
    mix_model = _FixedDistributionDummy(lambda n: mix[:n]).fit(X, y)
    mix_table = mix_model.evaluate(X, y)
    assert np.isfinite(mix_table["crps"].iloc[0])
    assert np.isfinite(mix_table["nll"].iloc[0])
    assert np.isfinite(mix_table["cde_loss"].iloc[0])
    np.testing.assert_allclose(
        mix._pdf_rows(y), np.diag(mix.pdf(y)), rtol=0.0, atol=1e-14
    )
    assert metrics.density_scorer("cde_loss")(mix_model, X, y) == pytest.approx(
        -mix_table["cde_loss"].iloc[0], rel=1e-12, abs=1e-12
    )
    # Check PIT values and stats against predict_pit (not 1 - PIT).
    direct_pit = mix_model.predict_pit(X, y)
    native_pit, _, _ = metrics._native_row_terms(y, mix, ("crps",))
    np.testing.assert_allclose(native_pit, direct_pit, rtol=0.0, atol=1e-15)
    expected_pit = metrics.pit_statistics(direct_pit)
    for col in (
        "pit_ks",
        "pit_cvm",
        "pit_ad1",
        "pit_ad2",
        "pit_rmse",
        "pit_kl",
        "pit_outlier_rate",
    ):
        assert mix_table[col].iloc[0] == pytest.approx(
            expected_pit[col], rel=1e-12, abs=1e-12
        )
    asym = distributions.HistogramDistribution(
        np.array([0.0, 1.0, 2.0, 3.0]), np.tile([[0.55, 0.40, 0.05]], (4, 1))
    )
    asym_model = _FixedDistributionDummy(lambda n: asym[:n]).fit(X, y)
    assert (
        asym_model.evaluate(X, y, method="peak_mean")["bias"].iloc[0]
        != asym_model.evaluate(X, y, method="mode")["bias"].iloc[0]
    )


@pytest.mark.parametrize("ordered", [False, True], ids=["nominal", "ordered"])
def test_classifier_score_refuses_y_grid(standin_backends, ordered):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 3))
    labels = np.array(["low", "mid", "high"])
    raw_y = labels[rng.integers(0, 3, size=len(X))]
    y = (
        pd.Categorical(raw_y, categories=labels, ordered=True)
        if ordered
        else raw_y
    )
    grid = lazy.Grid.linear(0.0, 1.0, 10)
    estimators = [
        lazy.LazyModel("tabpfn"),
        lazy.make_pipeline(impute.SimpleImputer(), lazy.LazyModel("tabpfn")),
        lazy.LazyEnsembleModel(["tabpfn", "tabicl"], pooling="linear"),
        lazy.CalibratedClassifier(lazy.LazyModel("tabpfn")),
    ]
    for est in estimators:
        est.fit(X, y)
        with pytest.raises(ValueError, match="grid"):
            est.score(X[:5], y[:5], y_grid=grid)


@pytest.mark.parametrize("chunk_size", [0, 2, 3, 7])
def test_native_evaluate_and_auto_scorer_agree_across_chunks(chunk_size):
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 10)})
    y = np.linspace(1.1, 2.9, 10)
    ref = _uniform_model(1.0, 3.0, chunk_size=0).fit(X, y)
    chunked = _uniform_model(1.0, 3.0, chunk_size=chunk_size).fit(X, y)
    pd.testing.assert_frame_equal(
        chunked.evaluate(X, y),
        ref.evaluate(X, y),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
    assert metrics.density_scorer("auto")(chunked, X, y) == pytest.approx(
        metrics.density_scorer("auto")(ref, X, y), rel=1e-12, abs=1e-12
    )


# --------------------------------------------------------------------------
# Class distribution evaluation, rows=True, and metric_info
# --------------------------------------------------------------------------


def test_metrics_evaluate_two_class_entropy_and_credible_sets():
    # Closed-form entropy for (p, 1 - p) and hand-counted credible sets
    # including deterministic (1, 0), exact coverage tie (0.68 == 0.68), and
    # equal probability tie (0.5, 0.5).
    probs = np.array(
        [
            [0.8, 0.2],
            [0.68, 0.32],
            [0.5, 0.5],
            [1.0, 0.0],
        ]
    )
    classes = np.array(["neg", "pos"], dtype=object)
    dist = distributions.CategoricalDistribution(probs, classes, ordered=False)
    y_true = np.array(["neg", "pos", "pos", "neg"], dtype=object)
    before = copy.deepcopy(dist)

    ev = metrics.evaluate(
        y_true, dist, levels=(0.5, 0.68, 0.9), rows=True, label="demo"
    )
    assert isinstance(ev, metrics.Evaluation)
    p = probs[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        expected_entropy = np.where(
            (p > 0.0) & (p < 1.0),
            -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)),
            0.0,
        )
    np.testing.assert_allclose(
        ev.rows["entropy"].to_numpy(), expected_entropy, rtol=1e-12, atol=1e-15
    )
    assert ev.summary["entropy"].iloc[0] == pytest.approx(
        float(expected_entropy.mean()), rel=1e-12, abs=1e-15
    )
    # Level 0.5: [0.8] covers neg; [0.68] misses pos; [0.5] picks first tie neg
    # (misses pos); [1.0] covers neg.
    assert ev.rows["set_size_0.5"].tolist() == [1, 1, 1, 1]
    assert ev.rows["set_coverage_0.5"].tolist() == [True, False, False, True]
    # Level 0.68: [0.8] covers neg; [0.68] stops at exact match (misses pos);
    # [0.5, 0.5] needs both (covers pos); [1.0] covers neg.
    assert ev.rows["set_size_0.68"].tolist() == [1, 1, 2, 1]
    assert ev.rows["set_coverage_0.68"].tolist() == [True, False, True, True]
    # Level 0.9: row 3 deterministic needs only 1 class; others need both.
    assert ev.rows["set_size_0.9"].tolist() == [2, 2, 2, 1]
    assert ev.rows["set_coverage_0.9"].tolist() == [True, True, True, True]
    assert ev.summary["set_size_0.68"].iloc[0] == pytest.approx(1.25)
    assert ev.summary["set_coverage_0.68"].iloc[0] == pytest.approx(0.75)
    assert ev.summary["model"].iloc[0] == "demo"
    assert np.isnan(ev.summary["rps"].iloc[0])
    assert "rps" not in ev.rows.columns
    assert "pit" not in ev.rows.columns

    # Forecast distribution is completely unchanged after evaluate.
    np.testing.assert_array_equal(dist.probabilities, before.probabilities)
    np.testing.assert_array_equal(dist.classes, before.classes)
    assert dist.ordered == before.ordered
    assert dist.ancil == before.ancil


@pytest.mark.parametrize("ordered", [False, True], ids=["nominal", "ordered"])
@pytest.mark.parametrize(
    "kind",
    ["standin", "pipeline", "calibrated"],
    ids=["standin", "pipe", "cal"],
)
def test_classifier_evaluate_matches_metrics_evaluate_and_single_pass(
    ordered, kind
):
    rng = np.random.default_rng(745)
    X_arr = rng.normal(size=(90, 3))
    idx_tr = [f"tr_{i}" for i in range(60)]
    idx_te = [f"te_{i}" for i in range(30)]
    X_tr = pd.DataFrame(X_arr[:60], columns=["a", "b", "c"], index=idx_tr)
    X_te = pd.DataFrame(X_arr[60:], columns=["a", "b", "c"], index=idx_te)
    cats = ["lo", "mid", "hi"]
    raw_y = np.array([cats[i % 3] for i in range(90)], dtype=object)
    y_tr = (
        pd.Categorical(raw_y[:60], categories=cats, ordered=True)
        if ordered
        else raw_y[:60]
    )
    y_te = (
        pd.Categorical(raw_y[60:], categories=cats, ordered=True)
        if ordered
        else raw_y[60:]
    )

    inner = standins.HistogramStandIn(n_estimators=2, progress=False)
    if kind == "standin":
        model = inner.fit(X_tr, y_tr)
        spy_target = model
    elif kind == "pipeline":
        model = lazy.make_pipeline(preprocessing.StandardScaler(), inner).fit(
            X_tr, y_tr
        )
        spy_target = model[-1]
    else:
        model = lazy.CalibratedClassifier(inner, conformal=None).fit(X_tr, y_tr)
        spy_target = model.estimator_

    dist = model.predict_distribution(X_te)
    fit_calls = 0
    pred_calls = 0
    orig_fit = spy_target._fit_classes
    orig_pred = spy_target._predict_class_proba

    def count_fit(*args, **kwargs):
        nonlocal fit_calls
        fit_calls += 1
        return orig_fit(*args, **kwargs)

    def count_pred(*args, **kwargs):
        nonlocal pred_calls
        pred_calls += 1
        return orig_pred(*args, **kwargs)

    spy_target._fit_classes = count_fit
    spy_target._predict_class_proba = count_pred

    expected_label = model[-1].name_ if kind == "pipeline" else model.name_
    got_default = model.evaluate(X_te, y_te)
    assert fit_calls == 0
    assert pred_calls == 1
    expected_default = metrics.evaluate(y_te, dist, label=expected_label)
    pd.testing.assert_frame_equal(
        got_default, expected_default, rtol=1e-12, atol=1e-12
    )

    got_ev = model.evaluate(
        X_te,
        y_te,
        levels=(0.5, 0.8),
        random_state=17,
        rows=True,
    )
    assert fit_calls == 0
    assert pred_calls == 2
    expected_ev = metrics.evaluate(
        y_te,
        dist,
        levels=(0.5, 0.8),
        random_state=17,
        rows=True,
        label=expected_label,
    )
    pd.testing.assert_frame_equal(
        got_ev.summary, expected_ev.summary, rtol=1e-12, atol=1e-12
    )
    assert list(got_ev.rows.index) == idx_te
    expected_ev.rows.index = got_ev.rows.index
    pd.testing.assert_frame_equal(
        got_ev.rows, expected_ev.rows, rtol=1e-12, atol=1e-12
    )
    if ordered:
        np.testing.assert_array_equal(
            got_ev.rows["pit"].to_numpy(),
            dist.pit(y_te, random_state=17),
        )
        other_ev = model.evaluate(X_te, y_te, random_state=99, rows=True)
        assert not np.array_equal(
            got_ev.rows["pit"].to_numpy(), other_ev.rows["pit"].to_numpy()
        )

    # Subset metrics and family shorthands.
    sub_cols = ["brier", "entropy", "set_size", "set_coverage"]
    got_sub = model.evaluate(
        X_te, y_te, metrics=sub_cols, levels=(0.6, 0.9), rows=True
    )
    expected_sub = metrics.evaluate(
        y_te,
        dist,
        metrics=sub_cols,
        levels=(0.6, 0.9),
        rows=True,
        label=expected_label,
    )
    pd.testing.assert_frame_equal(
        got_sub.summary, expected_sub.summary, rtol=1e-12, atol=1e-12
    )
    assert "set_size_0.6" in got_sub.summary.columns
    assert "set_coverage_0.9" in got_sub.rows.columns
    assert "accuracy" not in got_sub.summary.columns


def test_metrics_evaluate_pit_matches_categorical_pit_bit_for_bit():
    rng = np.random.default_rng(74501)
    probs = rng.gamma(1.0, size=(1000, 3))
    classes = np.array(["lo", "mid", "hi"], dtype=object)
    dist = distributions.CategoricalDistribution(probs, classes, ordered=True)
    y = rng.choice(classes, size=1000)
    ev = metrics.evaluate(y, dist, random_state=17, rows=True)
    np.testing.assert_array_equal(
        ev.rows["pit"].to_numpy(), dist.pit(y, random_state=17)
    )


def test_metrics_evaluate_summary_matches_direct_scores_multiclass():
    rng = np.random.default_rng(74502)
    classes = np.array(["c0", "c1", "c2", "c3"], dtype=object)
    counts = [28, 16, 10, 6]
    y = np.concatenate([np.full(c, lbl) for c, lbl in zip(counts, classes)])
    rng.shuffle(y)
    n = len(y)
    # Mix sharp, moderate, and near-uniform rows so credible sets span sizes
    # 1 through 4, losses are skewed (mean != median), and 10 != 15 ECE bins.
    probs = rng.dirichlet([0.6, 0.7, 0.8, 0.9], size=n)
    offsets = np.linspace(-0.015, 0.015, 8)[:, None]
    probs[:8] = (
        np.array([0.27, 0.26, 0.24, 0.23])
        + np.array([1.0, -0.5, -0.25, -0.25]) * offsets
    )
    probs[8:16] = (
        np.array([0.34, 0.30, 0.20, 0.16])
        + np.array([1.0, -0.5, -0.25, -0.25]) * offsets
    )
    dist = distributions.CategoricalDistribution(probs, classes, ordered=True)

    ev = metrics.evaluate(y, dist, random_state=3, rows=True, label="direct")
    legacy = metrics.summarize_classes(
        y, dist.probabilities, dist.classes, ordered=True, label="direct"
    )
    assert list(ev.summary.columns[: len(legacy.columns)]) == list(
        legacy.columns
    )
    pd.testing.assert_frame_equal(
        ev.summary[legacy.columns], legacy, rtol=1e-12, atol=1e-12
    )

    p = dist.probabilities
    direct_checks = {
        "cde_loss": metrics.class_cde_loss(y, p, classes),
        "brier": metrics.brier_score(y, p, classes),
        "log_loss": metrics.log_loss(y, p, classes),
        "rps": metrics.ranked_probability_score(y, p, classes),
        "accuracy": metrics.accuracy(y, p, classes),
        "balanced_accuracy": metrics.balanced_accuracy(y, p, classes),
        "ece": metrics.expected_calibration_error(y, p, classes, n_bins=15),
    }
    for col, expected_val in direct_checks.items():
        assert ev.summary[col].iloc[0] == pytest.approx(
            expected_val, rel=1e-12, abs=1e-12
        )
    assert ev.summary["accuracy"].iloc[0] != pytest.approx(
        ev.summary["balanced_accuracy"].iloc[0], abs=1e-3
    )
    ece_10 = metrics.expected_calibration_error(y, p, classes, n_bins=10)
    assert ev.summary["ece"].iloc[0] != pytest.approx(ece_10, abs=1e-5)

    with np.errstate(divide="ignore", invalid="ignore"):
        expected_entropy = -np.where(p > 0.0, p * np.log(p), 0.0).sum(axis=1)
    np.testing.assert_allclose(
        ev.rows["entropy"].to_numpy(), expected_entropy, rtol=1e-12, atol=1e-15
    )
    codes = dist.codes(y)
    for level in metrics.DEFAULT_LEVELS:
        tag = repr(float(level))
        cset = dist.credible_set(level)
        expected_size = cset.sum(axis=1)
        expected_cov = cset[np.arange(n), codes]
        np.testing.assert_array_equal(
            ev.rows[f"set_size_{tag}"].to_numpy(), expected_size
        )
        np.testing.assert_array_equal(
            ev.rows[f"set_coverage_{tag}"].to_numpy(), expected_cov
        )
    assert ev.rows["set_size_0.95"].max() == 4
    assert ev.rows["set_size_0.68"].max() >= 3

    for col in (
        "cde_loss",
        "brier",
        "log_loss",
        "rps",
        "entropy",
        "set_size_0.68",
        "set_coverage_0.68",
        "set_size_0.95",
        "set_coverage_0.95",
    ):
        assert ev.summary[col].iloc[0] == pytest.approx(
            float(ev.rows[col].mean()), rel=1e-12, abs=1e-15
        )
    assert ev.summary["accuracy"].iloc[0] == pytest.approx(
        float(ev.rows["correct"].mean()), rel=1e-12, abs=1e-15
    )
    assert ev.summary["brier"].iloc[0] != pytest.approx(
        float(ev.rows["brier"].median()), abs=1e-3
    )


def test_metrics_evaluate_unseen_floor_and_index_preservation():
    probs = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.8, 0.1, 0.1],
            [0.2, 0.2, 0.6],
            [0.8, 0.1, 0.1],
        ]
    )
    classes = np.array(["a", "b", "c"], dtype=object)
    dist = distributions.CategoricalDistribution(probs, classes, ordered=True)
    y_series = pd.Series(
        ["a", "unseen_1", "c", "unseen_2"],
        index=["r0", "r1", "r2", "r3"],
        dtype=object,
    )
    with pytest.raises(ValueError, match="unseen='floor'"):
        metrics.evaluate(y_series, dist)
    with pytest.warns(lazy.LazyWarning, match="outside the classes") as caught:
        ev = metrics.evaluate(
            y_series, dist, unseen="floor", random_state=5, rows=True
        )
    assert len(caught) == 1
    assert ev.summary.columns[-1] == "n_unseen"
    assert ev.summary["n_unseen"].iloc[0] == 2
    assert list(ev.rows.index) == ["r0", "r1", "r2", "r3"]
    for unseen_idx in ("r1", "r3"):
        assert ev.rows["correct"].loc[unseen_idx] is np.bool_(False)
        assert ev.rows["set_coverage_0.68"].loc[unseen_idx] is np.bool_(False)
        assert ev.rows["set_coverage_0.95"].loc[unseen_idx] is np.bool_(False)
        assert np.isnan(ev.rows["rps"].loc[unseen_idx])
        assert np.isnan(ev.rows["pit"].loc[unseen_idx])
    assert np.isfinite(ev.rows["pit"].loc["r0"])

    # Pipeline forwards unseen properly for both "raise" and "floor".
    rng = np.random.default_rng(74503)
    X_tr = pd.DataFrame(rng.normal(size=(30, 2)), columns=["x0", "x1"])
    y_tr = np.array([["a", "b", "c"][i % 3] for i in range(30)], dtype=object)
    X_te = pd.DataFrame(rng.normal(size=(4, 2)), columns=["x0", "x1"])
    pipe = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    ).fit(X_tr, y_tr)
    with pytest.raises(ValueError, match="unseen='floor'"):
        pipe.evaluate(X_te, y_series)
    with pytest.warns(lazy.LazyWarning, match="outside the classes"):
        pipe_ev = pipe.evaluate(X_te, y_series, unseen="floor")
    assert isinstance(pipe_ev, pd.DataFrame)
    assert pipe_ev.columns[-1] == "n_unseen"
    assert int(pipe_ev["n_unseen"].iloc[0]) == 2


def test_classifier_evaluate_validates_args_before_forward_pass():
    rng = np.random.default_rng(74504)
    X_tr = pd.DataFrame(rng.normal(size=(30, 2)), columns=["x0", "x1"])
    y_tr = np.array(["a", "b"] * 15, dtype=object)
    X_te = pd.DataFrame(rng.normal(size=(6, 2)), columns=["x0", "x1"])
    y_te = np.array(["a", "b"] * 3, dtype=object)
    model = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_tr, y_tr
    )
    pred_calls = 0
    orig_pred = model._predict_class_proba

    def count_pred(*args, **kwargs):
        nonlocal pred_calls
        pred_calls += 1
        return orig_pred(*args, **kwargs)

    model._predict_class_proba = count_pred

    for kwargs, err_type, match in (
        ({"metrics": "brierr"}, ValueError, "unknown metric"),
        ({"levels": (2,)}, ValueError, "levels"),
        ({"metrics": "rps"}, ValueError, "ordered"),
        ({"rows": "yes"}, TypeError, "rows"),
        ({"unseen": "bad"}, ValueError, "unseen"),
    ):
        with pytest.raises(err_type, match=match):
            model.evaluate(X_te, y_te, **kwargs)
        assert pred_calls == 0

    with pytest.raises(ValueError, match=r"X has 6 rows but y has 3 values"):
        model.evaluate(X_te, y_te[:3])
    assert pred_calls == 0


def test_pipeline_evaluate_supports_legacy_last_step_signature():
    class LegacyModel(sklearn_base.BaseEstimator):
        def fit(self, X, y):
            self.fitted_ = True
            return self

        def evaluate(
            self,
            X,
            y,
            method=None,
            y_grid=None,
            *,
            scale="none",
            unseen="raise",
        ):
            return pd.DataFrame([{"n": len(X), "scale": scale}])

    X = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    y = np.array([1.0, 2.0, 3.0])
    pipe = lazy.make_pipeline(preprocessing.StandardScaler(), LegacyModel())
    pipe.fit(X, y)
    got = pipe.evaluate(X, y)
    assert got["n"].iloc[0] == 3
    assert got["scale"].iloc[0] == "none"


def test_metrics_evaluate_validation_errors():
    probs = np.array([[0.6, 0.4], [0.2, 0.8]])
    classes = np.array(["a", "b"], dtype=object)
    dist = distributions.CategoricalDistribution(probs, classes, ordered=False)
    y = np.array(["a", "b"], dtype=object)

    for bad_metrics, match in (
        (["rps"], r"metrics.*rps.*ordered"),
        ("rps", r"metrics.*rps.*ordered"),
        (["crps"], r"metrics.*crps.*continuous"),
        (["nll"], r"metrics.*nll.*continuous"),
        (["nonexistent"], r"unknown metric.*metrics"),
        ([], r"metrics must be non-empty"),
        (["brier", "brier"], r"metrics.*duplicate"),
        (["set_size", "set_size_0.68"], r"metrics.*duplicate"),
    ):
        with pytest.raises(ValueError, match=match):
            metrics.evaluate(y, dist, metrics=bad_metrics)

    with pytest.raises(ValueError, match=r"y_true.*y_pred"):
        metrics.evaluate(["a"], dist)
    with pytest.raises(ValueError, match="non-empty"):
        metrics.evaluate([], dist[:0])
    for bad_levels in (
        (0.0,),
        (1.0,),
        (1.2,),
        (float("nan"),),
        (0.5, 0.5),
        ["a"],
        [True],
    ):
        with pytest.raises(ValueError, match="levels"):
            metrics.evaluate(y, dist, levels=bad_levels)
    with pytest.raises(TypeError, match="rows"):
        metrics.evaluate(y, dist, rows="yes")  # type: ignore[call-overload]
    with pytest.raises(TypeError, match="y_pred"):
        metrics.evaluate(y, probs)  # type: ignore[arg-type]

    for bad_cls_kwargs, match in (
        ({"point": "median"}, "point"),
        ({"point": "mean"}, "point"),
        ({"y_grid": grid_lib.Grid.linear(0.0, 1.0, 5)}, "y_grid"),
        ({"scale": "1+y"}, "scale"),
    ):
        with pytest.raises(ValueError, match=match):
            metrics.evaluate(y, dist, **bad_cls_kwargs)

    hist = distributions.HistogramDistribution(
        np.array([0.0, 1.0, 2.0]), np.array([[0.4, 0.6], [0.5, 0.5]])
    )
    for bad_cont_kwargs, err_type, match in (
        ({"metrics": "brier"}, ValueError, "classification"),
        ({"metrics": ["log_loss"]}, ValueError, "classification"),
        ({"metrics": ["set_size_0.68"]}, ValueError, "classification"),
        ({"metrics": ["coverage"], "levels": ()}, ValueError, "levels"),
        ({"metrics": ["width"], "levels": ()}, ValueError, "levels"),
        ({"metrics": ["coverage", "coverage_0.68"]}, ValueError, "duplicate"),
        ({"metrics": ["nonexistent"]}, ValueError, "unknown metric"),
        ({"metrics": []}, ValueError, "non-empty"),
        ({"point": "peak_mean"}, ValueError, "peak_mean"),
        ({"point": "bad"}, ValueError, "point must be one of"),
        ({"unseen": "bad"}, ValueError, "unseen"),
        ({"scale": "log"}, ValueError, "scale must be one of"),
        ({"rows": "yes"}, TypeError, "rows"),
        ({"levels": (0.0,)}, ValueError, "levels"),
        ({"levels": (0.5, 0.5)}, ValueError, "levels"),
        ({"random_state": -1}, ValueError, "seed|non-negative|negative"),
    ):
        with pytest.raises(err_type, match=match):
            metrics.evaluate([0.5, 1.5], hist, **bad_cont_kwargs)

    with pytest.raises(ValueError, match=r"y_pred.*y_true"):
        metrics.evaluate([0.5], hist)
    with pytest.raises(ValueError, match="non-finite"):
        metrics.evaluate([0.5, float("nan")], hist)
    with pytest.raises(ValueError, match="non-empty"):
        metrics.evaluate([], hist[:0])
    with pytest.raises(ValueError, match="y_grid|Grid"):
        metrics.evaluate([0.5, 1.5], hist, y_grid="native")


def test_metric_info_covers_every_evaluate_column():
    probs = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2]])
    classes = np.array(["a", "b", "c"], dtype=object)
    seen_cols: set[str] = set()
    for ordered in (False, True):
        dist = distributions.CategoricalDistribution(
            probs, classes, ordered=ordered
        )
        y = np.array(["a", "z" if ordered else "b"], dtype=object)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", lazy.LazyWarning)
            ev = metrics.evaluate(
                y,
                dist,
                unseen="floor",
                rows=True,
                label="m",
            )
        seen_cols.update(ev.summary.columns)
        seen_cols.update(ev.rows.columns)

    hist = distributions.HistogramDistribution(
        np.array([0.0, 1.0, 2.0, 3.0]),
        np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.1, 0.4, 0.5]]),
    )
    ev_reg = metrics.evaluate(
        np.array([0.4, 1.5, 2.2]), hist, rows=True, label="m"
    )
    seen_cols.update(ev_reg.summary.columns)
    seen_cols.update(ev_reg.rows.columns)

    info = metrics.metric_info()
    assert info.index.name == "name"
    assert list(info.columns) == ["label", "units", "task", "direction"]
    assert set(info.index) == seen_cols
    assert info["label"].str.len().gt(0).all()
    assert info["units"].str.len().gt(0).all()
    assert set(info["task"]).issubset(
        {"both", "regression", "classification", "ordered_classification"}
    )
    assert set(info["direction"]).issubset(
        {"lower", "higher", "zero", "at_least", "nominal", "none"}
    )
    assert info.loc["accuracy", "direction"] == "higher"
    assert info.loc["balanced_accuracy", "direction"] == "higher"
    assert info.loc["correct", "direction"] == "higher"
    for low_col in (
        "brier",
        "log_loss",
        "cde_loss",
        "crps",
        "nll",
        "mae",
        "rmse",
        "abs_error",
    ):
        assert info.loc[low_col, "direction"] == "lower"
    assert info.loc["residual", "direction"] == "zero"
    assert info.loc["set_coverage_0.68", "direction"] == "at_least"
    assert info.loc["set_coverage_0.95", "direction"] == "at_least"
    assert info.loc["coverage_0.68", "direction"] == "nominal"
    assert info.loc["coverage_0.95", "direction"] == "nominal"
    assert info.loc["width_0.68", "direction"] == "none"
    assert info.loc["width_0.95", "direction"] == "none"
    assert info.loc["log_loss", "units"] == "nats"
    assert info.loc["entropy", "units"] == "nats"
    assert info.loc["nll", "units"] == "nats"
    assert info.loc["nll", "label"] == "NLL"
    assert info.loc["crps", "label"] == "CRPS"
    for both_col in ("pit", "y_true", "y_pred"):
        assert info.loc[both_col, "task"] == "both"

    custom_levels = (0.5, 0.9)
    dist = distributions.CategoricalDistribution(probs, classes, ordered=True)
    ev_custom_cls = metrics.evaluate(
        ["a", "b"], dist, levels=custom_levels, rows=True
    )
    ev_custom_reg = metrics.evaluate(
        np.array([0.4, 1.5, 2.2]), hist, levels=custom_levels, rows=True
    )
    info_custom = metrics.metric_info(levels=custom_levels)
    custom_cols = (
        set(ev_custom_cls.summary.columns)
        | set(ev_custom_cls.rows.columns)
        | set(ev_custom_reg.summary.columns)
        | set(ev_custom_reg.rows.columns)
    )
    assert custom_cols.issubset(set(info_custom.index))
    assert info_custom.loc["set_coverage_0.5", "direction"] == "at_least"
    assert info_custom.loc["set_coverage_0.9", "direction"] == "at_least"
    assert info_custom.loc["coverage_0.5", "direction"] == "nominal"
    assert info_custom.loc["width_0.9", "direction"] == "none"


# --------------------------------------------------------------------------
# Continuous distribution evaluation and streaming parity
# --------------------------------------------------------------------------


def test_continuous_evaluate_matches_closed_form_uniform_and_quantile():
    low, high = 2.0, 7.0
    span = high - low
    y = np.array([2.1, 3.0, 4.5, 6.2, 8.0])
    uniform = distributions.HistogramDistribution(
        np.array([low, high]), np.ones((len(y), 1))
    )
    before = copy.deepcopy(uniform)
    ev = metrics.evaluate(y, uniform, rows=True, label="u")
    np.testing.assert_array_equal(uniform.bins, before.bins)
    np.testing.assert_array_equal(uniform.masses, before.masses)

    u = (y - low) / span
    expected_crps = np.where(
        u < 0.0,
        low - y + span / 3.0,
        np.where(
            u > 1.0,
            y - high + span / 3.0,
            span * (u**2 - u + 1.0 / 3.0),
        ),
    )
    np.testing.assert_allclose(
        ev.rows["crps"].to_numpy(), expected_crps, rtol=1e-12, atol=1e-12
    )
    assert ev.summary["crps"].iloc[0] == pytest.approx(
        float(np.mean(expected_crps)), rel=1e-12, abs=1e-12
    )
    # Interior rows match the exact (b - a)(u^2 - u + 1/3) formula directly.
    interior = slice(0, 4)
    np.testing.assert_allclose(
        ev.rows["crps"].to_numpy()[interior],
        span * (u[interior] ** 2 - u[interior] + 1.0 / 3.0),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        ev.rows["width_0.68"].to_numpy(), 0.68 * span, rtol=1e-12, atol=1e-12
    )
    assert ev.summary["width_0.68"].iloc[0] == pytest.approx(
        0.68 * span, rel=1e-12, abs=1e-12
    )
    expected_cov68 = (y >= low + 0.16 * span) & (y <= high - 0.16 * span)
    np.testing.assert_array_equal(
        ev.rows["coverage_0.68"].to_numpy(), expected_cov68
    )
    assert ev.summary["coverage_0.68"].iloc[0] == pytest.approx(
        float(np.mean(expected_cov68)), rel=1e-12, abs=1e-15
    )

    # Known medians on QuantileDistribution with skewed residuals.
    medians = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    locs = np.column_stack([medians - 1.0, medians, medians + 1.5])
    q_dist = distributions.QuantileDistribution([0.2, 0.5, 0.8], locs)
    q_y = np.array([0.5, 2.0, 3.5, 4.2, 2.0])
    for scale in ("none", "1+y"):
        ev_q = metrics.evaluate(q_y, q_dist, scale=scale, rows=True)
        err = (medians - q_y) / (1.0 + q_y) if scale == "1+y" else medians - q_y
        abs_err = np.abs(err)
        assert ev_q.summary["bias"].iloc[0] == pytest.approx(
            float(np.median(err)), rel=1e-12, abs=1e-12
        )
        assert ev_q.summary["mae"].iloc[0] == pytest.approx(
            float(np.mean(abs_err)), rel=1e-12, abs=1e-12
        )
        assert ev_q.summary["rmse"].iloc[0] == pytest.approx(
            float(np.sqrt(np.mean(err**2))), rel=1e-12, abs=1e-12
        )
        assert ev_q.summary["median_abs_error"].iloc[0] == pytest.approx(
            float(np.median(abs_err)), rel=1e-12, abs=1e-12
        )
        assert ev_q.summary["mae"].iloc[0] != pytest.approx(
            ev_q.summary["rmse"].iloc[0], abs=1e-3
        )
        assert ev_q.summary["mae"].iloc[0] != pytest.approx(
            ev_q.summary["median_abs_error"].iloc[0], abs=1e-3
        )
        np.testing.assert_allclose(
            ev_q.rows["residual"].to_numpy(), err, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            ev_q.rows["abs_error"].to_numpy(), abs_err, rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("y_grid_mode", ["native", "histogram", "trapezoid"])
def test_model_evaluate_matches_retained_and_single_pass(
    monkeypatch, y_grid_mode
):
    rng = np.random.default_rng(74510)
    X_tr = pd.DataFrame(rng.normal(size=(40, 3)), columns=["a", "b", "c"])
    y_tr = X_tr["a"].to_numpy() * 0.7 + rng.normal(size=40) * 0.3
    X_te = pd.DataFrame(
        rng.normal(size=(15, 3)),
        columns=["a", "b", "c"],
        index=[f"obj_{i}" for i in range(15)],
    )
    y_te = pd.Series(
        X_te["a"].to_numpy() * 0.7 + rng.normal(size=15) * 0.3,
        index=[f"y_{i}" for i in range(15)],
    )
    grid = (
        None
        if y_grid_mode == "native"
        else grid_lib.Grid.linear(-3.0, 3.0, 40, normalization=y_grid_mode)
    )

    monkeypatch.setitem(registry.ESTIMATORS, "tabicl", standins.QuantileStandIn)
    estimators = [
        standins.HistogramStandIn(n_estimators=2, chunk_size=4, progress=False),
        standins.QuantileStandIn(n_estimators=2, chunk_size=4, progress=False),
        lazy.LazyModel("tabicl", n_estimators=2, chunk_size=4, progress=False),
        lazy.make_pipeline(
            preprocessing.StandardScaler(),
            standins.HistogramStandIn(
                n_estimators=2, chunk_size=4, progress=False
            ),
        ),
        lazy.LazyEnsembleModel(
            [
                standins.HistogramStandIn(
                    n_estimators=2, chunk_size=4, progress=False
                ),
                standins.QuantileStandIn(
                    n_estimators=2, chunk_size=4, progress=False
                ),
            ],
            pooling="linear",
        ),
        lazy.LazyEnsembleModel(
            [
                standins.HistogramStandIn(
                    n_estimators=2, chunk_size=4, progress=False
                ),
                standins.QuantileStandIn(
                    n_estimators=2, chunk_size=4, progress=False
                ),
            ],
            pooling="quantile",
        ),
    ]
    for est in estimators:
        est.fit(X_tr, y_tr)
        dist = est.predict_distribution(X_te)
        dist_copy = copy.deepcopy(dist)
        label = (
            est[-1].name_ if isinstance(est, lazy.LazyPipeline) else est.name_
        )
        point = "mode" if y_grid_mode != "native" else "median"
        kw = {} if y_grid_mode == "native" else {"method": point}
        ev_model = est.evaluate(
            X_te,
            y_te,
            y_grid=grid,
            scale="1+y",
            random_state=7,
            rows=True,
            **kw,
        )
        ev_retained = metrics.evaluate(
            y_te,
            dist,
            point=point,
            y_grid=grid,
            scale="1+y",
            random_state=7,
            rows=True,
            label=label,
        )
        pd.testing.assert_frame_equal(
            ev_model.summary,
            ev_retained.summary,
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
        )
        assert list(ev_model.rows.index) == list(X_te.index)
        assert list(ev_retained.rows.index) == list(y_te.index)
        pd.testing.assert_frame_equal(
            ev_model.rows.reset_index(drop=True),
            ev_retained.rows.reset_index(drop=True),
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
        )
        # Verify retained distribution was never mutated.
        np.testing.assert_array_equal(dist.cdf(y_te), dist_copy.cdf(y_te))

    # Single forward pass and zero fits on fake backend; zero passes on errors.
    model = standins.HistogramStandIn(
        n_estimators=2, chunk_size=5, progress=False
    ).fit(X_tr, y_tr)
    fit_calls = 0
    chunk_calls = 0
    orig_fit = model._fit
    orig_chunks = model._distribution_chunks

    def count_fit(*args, **kwargs):
        nonlocal fit_calls
        fit_calls += 1
        return orig_fit(*args, **kwargs)

    def count_chunks(*args, **kwargs):
        nonlocal chunk_calls
        chunk_calls += 1
        yield from orig_chunks(*args, **kwargs)

    model._fit = count_fit
    model._distribution_chunks = count_chunks
    for bad_kwargs, err_type, match in (
        ({"metrics": "brier"}, ValueError, "classification"),
        ({"levels": (1.5,)}, ValueError, "levels"),
        ({"scale": "log"}, ValueError, "scale"),
        ({"method": "z_mode"}, ValueError, "method"),
        ({"unseen": "bad"}, ValueError, "unseen"),
        ({"rows": "yes"}, TypeError, "rows"),
        ({"random_state": -1}, ValueError, "seed|non-negative|negative"),
    ):
        with pytest.raises(err_type, match=match):
            model.evaluate(X_te, y_te, **bad_kwargs)
        assert chunk_calls == 0
    with pytest.raises(ValueError, match=r"X has 15 rows but y has 5 values"):
        model.evaluate(X_te, y_te[:5])
    assert chunk_calls == 0

    df_out = model.evaluate(X_te, y_te, rows=False)
    ev_out = model.evaluate(X_te, y_te, rows=True)
    assert isinstance(df_out, pd.DataFrame)
    assert isinstance(ev_out, metrics.Evaluation)
    assert fit_calls == 0
    assert chunk_calls == 2

    # When X is numpy and y is a pandas Series, rows keeps y.index.
    ev_y_idx = model.evaluate(X_te.to_numpy(), y_te, rows=True)
    assert list(ev_y_idx.rows.index) == list(y_te.index)

    # Regressors accept unseen="floor" like main and score.
    ev_raise = model.evaluate(X_te, y_te, unseen="raise")
    ev_floor = model.evaluate(X_te, y_te, unseen="floor")
    pd.testing.assert_frame_equal(ev_floor, ev_raise, check_exact=True)
    with pytest.raises(ValueError, match="classification"):
        metrics.evaluate(y_te, model.predict_distribution(X_te), unseen="floor")


def test_pipeline_evaluate_preserves_index_and_generator_levels():
    rng = np.random.default_rng(74513)

    def to_df_with_custom_index(arr):
        return pd.DataFrame(arr, index=np.arange(100, 100 + len(arr)))

    # Regression pipeline with a DataFrame-returning step.
    X_tr = rng.normal(size=(30, 2))
    y_tr = X_tr[:, 0] + 0.2 * rng.normal(size=30)
    X_te_np = rng.normal(size=(4, 2))
    y_te_np = np.array([0.1, 0.2, 0.3, 0.4])
    y_te_idx = pd.Series(y_te_np, index=[22, 20, 25, 4])
    X_te_df = pd.DataFrame(X_te_np, index=["a", "b", "c", "d"])
    reg_pipe = lazy.make_pipeline(
        preprocessing.FunctionTransformer(to_df_with_custom_index),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    ).fit(X_tr, y_tr)

    ev_y = reg_pipe.evaluate(X_te_np, y_te_idx, rows=True)
    assert list(ev_y.rows.index) == [22, 20, 25, 4]
    ev_np = reg_pipe.evaluate(X_te_np, y_te_np, rows=True)
    assert isinstance(ev_np.rows.index, pd.RangeIndex)
    assert list(ev_np.rows.index) == [0, 1, 2, 3]
    ev_x = reg_pipe.evaluate(X_te_df, y_te_idx, rows=True)
    assert list(ev_x.rows.index) == ["a", "b", "c", "d"]

    # Regressor pipeline also accepts unseen="floor" without error.
    pd.testing.assert_frame_equal(
        reg_pipe.evaluate(X_te_np, y_te_np, unseen="floor"),
        reg_pipe.evaluate(X_te_np, y_te_np, unseen="raise"),
        check_exact=True,
    )

    # Generator levels are not exhausted by the default check.
    ev_gen = reg_pipe.evaluate(
        X_te_np, y_te_np, levels=(lv for lv in (0.5, 0.8))
    )
    for col in ("coverage_0.5", "width_0.5", "coverage_0.8", "width_0.8"):
        assert col in ev_gen.columns

    # Classification pipeline with a DataFrame-returning step.
    y_cls_tr = np.array(["c0", "c1"] * 15, dtype=object)
    y_cls_te_np = np.array(["c0", "c1", "c0", "c1"], dtype=object)
    y_cls_te_idx = pd.Series(y_cls_te_np, index=[22, 20, 25, 4], dtype=object)
    cls_pipe = lazy.make_pipeline(
        preprocessing.FunctionTransformer(to_df_with_custom_index),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    ).fit(X_tr, y_cls_tr)
    cls_ev_y = cls_pipe.evaluate(X_te_np, y_cls_te_idx, rows=True)
    assert list(cls_ev_y.rows.index) == [22, 20, 25, 4]
    cls_ev_np = cls_pipe.evaluate(X_te_np, y_cls_te_np, rows=True)
    assert isinstance(cls_ev_np.rows.index, pd.RangeIndex)
    assert list(cls_ev_np.rows.index) == [0, 1, 2, 3]
    cls_ev_x = cls_pipe.evaluate(X_te_df, y_cls_te_idx, rows=True)
    assert list(cls_ev_x.rows.index) == ["a", "b", "c", "d"]


def test_continuous_evaluate_grid_intervals_and_native_points_analytical():
    # 1. Coarse trapezoid grid where 0.15 and 0.85 lie strictly inside cells.
    # Centers [0..5], density [0.0, 0.2, 0.3, 0.3, 0.2, 0.0] integrates to 1.0
    # with CDF [0.0, 0.1, 0.35, 0.65, 0.9, 1.0], giving [1.2, 3.8] for 0.70.
    trap_grid = grid_lib.Grid.from_centers([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    trap_masses = np.tile(np.array([0.0, 0.2, 0.3, 0.3, 0.2, 0.0]), (4, 1))
    trap_dist = distributions.HistogramDistribution(
        trap_grid.edges, trap_masses
    )
    trap_y = np.array([1.15, 1.25, 3.75, 3.85])
    trap_ev = metrics.evaluate(
        trap_y, trap_dist, y_grid=trap_grid, levels=(0.7,), rows=True
    )
    np.testing.assert_allclose(
        trap_ev.rows["width_0.7"].to_numpy(), 2.6, rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        trap_ev.summary["width_0.7"].iloc[0], 2.6, rtol=0.0, atol=1e-12
    )
    np.testing.assert_array_equal(
        trap_ev.rows["coverage_0.7"].to_numpy(),
        np.array([False, True, True, False]),
    )
    assert trap_ev.summary["coverage_0.7"].iloc[0] == 0.5
    trap_model = _FixedDistributionDummy(
        lambda m: distributions.HistogramDistribution(
            trap_grid.edges, trap_masses[:m]
        ),
        chunk_size=2,
    ).fit(np.zeros((4, 1)), trap_y)
    trap_model_ev = trap_model.evaluate(
        np.zeros((4, 1)), trap_y, y_grid=trap_grid, levels=(0.7,), rows=True
    )
    np.testing.assert_allclose(
        trap_model_ev.rows["width_0.7"].to_numpy(), 2.6, rtol=0.0, atol=1e-12
    )
    np.testing.assert_array_equal(
        trap_model_ev.rows["coverage_0.7"].to_numpy(),
        np.array([False, True, True, False]),
    )

    # 2. Uneven histogram grid with edges [0.0, 0.5, 2.5, 3.0, 6.0] and masses
    # [0.2, 0.3, 0.1, 0.4]; 0.70 interval is [0.375, 4.875] (width 4.5).
    hist_grid = grid_lib.Grid.from_edges(
        [0.0, 0.5, 2.5, 3.0, 6.0], normalization="histogram"
    )
    hist_masses = np.tile(np.array([0.2, 0.3, 0.1, 0.4]), (4, 1))
    hist_dist = distributions.HistogramDistribution(
        hist_grid.edges, hist_masses
    )
    hist_y = np.array([0.325, 0.425, 4.825, 4.925])
    hist_ev = metrics.evaluate(
        hist_y, hist_dist, y_grid=hist_grid, levels=(0.7,), rows=True
    )
    np.testing.assert_allclose(
        hist_ev.rows["width_0.7"].to_numpy(), 4.5, rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        hist_ev.summary["width_0.7"].iloc[0], 4.5, rtol=0.0, atol=1e-12
    )
    np.testing.assert_array_equal(
        hist_ev.rows["coverage_0.7"].to_numpy(),
        np.array([False, True, True, False]),
    )
    assert hist_ev.summary["coverage_0.7"].iloc[0] == 0.5

    # 3. Skewed retained distribution: mode=0.5, median=5/7, mean=1.25.
    skew = distributions.HistogramDistribution(
        np.array([0.0, 1.0, 5.0]), np.tile(np.array([0.7, 0.3]), (3, 1))
    )
    skew_y = np.array([0.0, 1.0, 2.0])
    mean_ev = metrics.evaluate(skew_y, skew, point="mean", rows=True)
    mode_ev = metrics.evaluate(skew_y, skew, point="mode", rows=True)
    np.testing.assert_allclose(
        mean_ev.rows["y_pred"].to_numpy(), 1.25, rtol=0.0, atol=1e-12
    )
    assert mean_ev.summary["bias"].iloc[0] == pytest.approx(0.25, abs=1e-12)
    assert mean_ev.summary["mae"].iloc[0] == pytest.approx(0.75, abs=1e-12)
    assert mean_ev.summary["rmse"].iloc[0] == pytest.approx(
        np.sqrt(2.1875 / 3.0), abs=1e-12
    )
    np.testing.assert_allclose(
        mode_ev.rows["y_pred"].to_numpy(), 0.5, rtol=0.0, atol=1e-12
    )

    # 4. scale="1+y" with y=-1 and metrics="crps" emits no residual warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scaled_ev = metrics.evaluate(
            np.array([-1.0, 0.5, 1.0]),
            skew,
            metrics="crps",
            scale="1+y",
            rows=True,
        )
    assert caught == []
    assert "y_pred" in scaled_ev.rows.columns
    assert "residual" not in scaled_ev.rows.columns
    assert "abs_error" not in scaled_ev.rows.columns


def test_continuous_evaluate_chunk_invariance_with_atoms_exact():
    rng = np.random.default_rng(74511)
    n = 17
    X = pd.DataFrame({"x": rng.normal(size=n)})
    y = np.zeros(n)

    def make_atom(m):
        locs = np.tile(np.array([0.0, 0.0, 0.0, 1.0, 2.0]), (m, 1))
        return distributions.QuantileDistribution(
            np.array([0.0, 0.25, 0.5, 0.75, 1.0]), locs
        )

    ref_model = _FixedDistributionDummy(make_atom, chunk_size=0).fit(X, y)
    with warnings.catch_warnings(record=True) as ref_warns:
        warnings.simplefilter("always")
        ev_one = ref_model.evaluate(X, y, random_state=13, rows=True)
    assert sum(issubclass(w.category, lazy.LazyWarning) for w in ref_warns) == 1

    for chunk_size in (1, 3, 7):
        chunked = _FixedDistributionDummy(make_atom, chunk_size=chunk_size).fit(
            X, y
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ev_chunk = chunked.evaluate(X, y, random_state=13, rows=True)
        assert (
            sum(issubclass(w.category, lazy.LazyWarning) for w in caught) == 1
        )
        pd.testing.assert_frame_equal(
            ev_chunk.summary, ev_one.summary, check_exact=True
        )
        pd.testing.assert_frame_equal(
            ev_chunk.rows, ev_one.rows, check_exact=True
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        ev_other_seed = ref_model.evaluate(X, y, random_state=99, rows=True)
    assert not np.array_equal(
        ev_one.rows["pit"].to_numpy(), ev_other_seed.rows["pit"].to_numpy()
    )

    # Explicit nll at atom and cde_loss with atom anywhere raise by name.
    with pytest.raises(ValueError, match="nll"):
        metrics.evaluate(y, make_atom(n), metrics="nll")
    with pytest.raises(ValueError, match="nll"):
        metrics.evaluate(y, make_atom(n), metrics=["crps", "nll"])
    with pytest.raises(ValueError, match="cde_loss"):
        metrics.evaluate(np.full(n, 1.5), make_atom(n), metrics="cde_loss")

    # Chunked explicit atom errors note the count is for the failing chunk.
    chunked_atom = _FixedDistributionDummy(make_atom, chunk_size=7).fit(X, y)
    with pytest.raises(ValueError, match="in this chunk"):
        chunked_atom.evaluate(X, y, metrics="nll")
    with pytest.raises(ValueError, match="in this chunk"):
        chunked_atom.evaluate(X, np.full(n, 1.5), metrics="cde_loss")

    # Explicit nll (atom away from truth) and explicit crps at atom succeed.
    with warnings.catch_warnings(record=True) as clean_warns:
        warnings.simplefilter("always")
        nll_away = metrics.evaluate(
            np.full(n, 1.5), make_atom(n), metrics="nll", rows=True
        )
        crps_atom = metrics.evaluate(y, make_atom(n), metrics="crps", rows=True)
    assert (
        sum(issubclass(w.category, lazy.LazyWarning) for w in clean_warns) == 0
    )
    assert np.isfinite(nll_away.summary["nll"].iloc[0])
    assert np.isfinite(crps_atom.summary["crps"].iloc[0])
    assert "residual" not in crps_atom.rows.columns
    assert "abs_error" not in crps_atom.rows.columns
    assert "pit" in crps_atom.rows.columns


def test_evaluate_single_row_returns_nan_pit_cvm_without_scipy_warning(
    monkeypatch,
):
    def _fail_cvm(*args, **kwargs):
        raise AssertionError("cramervonmises must not be called for n < 2")

    monkeypatch.setattr(stats, "cramervonmises", _fail_cvm)
    dist = distributions.HistogramDistribution(
        np.array([0.0, 1.0, 2.0]), np.array([[0.4, 0.6]])
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ev = metrics.evaluate(np.array([0.5]), dist)
    scipy_warnings = [
        w
        for w in caught
        if "/scipy/" in w.filename.replace("\\", "/")
        or w.category.__module__.startswith("scipy")
    ]
    assert scipy_warnings == []
    assert np.isnan(ev["pit_cvm"].iloc[0])

    # n == 2 still calls SciPy and returns a finite statistic.
    monkeypatch.undo()
    dist_two = distributions.HistogramDistribution(
        np.array([0.0, 1.0, 2.0]), np.array([[0.4, 0.6], [0.5, 0.5]])
    )
    ev_two = metrics.evaluate(np.array([0.5, 1.2]), dist_two)
    assert np.isfinite(ev_two["pit_cvm"].iloc[0])


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    ("backend", "kwargs"),
    [
        ("tabpfn", {"version": "v3.5-fast"}),
        ("tabicl", {}),
    ],
)
def test_evaluate_one_pass_matches_retained_on_cpu_checkpoint(backend, kwargs):
    pytest.importorskip(backend)
    rng = np.random.default_rng(74512)
    X = pd.DataFrame(rng.normal(size=(80, 4)), columns=list("abcd"))
    y = X["a"].to_numpy() + 0.5 * X["b"].to_numpy() + rng.normal(0.0, 0.2, 80)
    X_tr, y_tr = X.iloc[:60], y[:60]
    X_te, y_te = X.iloc[60:], y[60:]
    model = lazy.LazyModel(
        backend, device="cpu", chunk_size=5, progress=False, **kwargs
    ).fit(X_tr, y_tr)
    ev_one_pass = model.evaluate(X_te, y_te, random_state=7, rows=True)
    dist = model.predict_distribution(X_te)
    ev_retained = metrics.evaluate(
        y_te, dist, random_state=7, rows=True, label=model.name_
    )
    pd.testing.assert_frame_equal(
        ev_one_pass.summary,
        ev_retained.summary,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
    assert list(ev_one_pass.rows.index) == list(X_te.index)
    assert list(ev_retained.rows.index) == list(range(len(y_te)))
    pd.testing.assert_frame_equal(
        ev_one_pass.rows.reset_index(drop=True),
        ev_retained.rows.reset_index(drop=True),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_histogram_atom_detection_uses_normalized_probabilities():
    # Standalone pure zero-width bin with zero stored mass normalizes to mass 1.
    pure = distributions.HistogramDistribution(
        np.array([3.0, 3.0]), np.array([[0.0]])
    )
    assert pure._has_atom().tolist() == [True]
    assert pure._atom_at_truth(np.array([3.0])).tolist() == [True]
    assert pure._atom_at_truth(np.array([5.0])).tolist() == [False]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ev_pure = metrics.evaluate(np.array([3.0]), pure)
    assert any(issubclass(w.category, lazy.LazyWarning) for w in caught)
    assert np.isnan(ev_pure["cde_loss"].iloc[0])
    assert np.isnan(ev_pure["nll"].iloc[0])
    with pytest.raises(ValueError, match="cde_loss"):
        metrics.evaluate(np.array([3.0]), pure, metrics=["cde_loss"])
    with pytest.raises(ValueError, match="cde_loss"):
        metrics.evaluate(np.array([5.0]), pure, metrics=["cde_loss"])
    with pytest.raises(ValueError, match="nll"):
        metrics.evaluate(np.array([3.0]), pure, metrics=["nll"])

    # Mixture containing that empty pure zero-width component inherits the atom.
    cont = distributions.HistogramDistribution(
        np.array([0.0, 4.0]), np.array([[1.0]])
    )
    mix = distributions.MixtureDistribution((cont, pure), [0.6, 0.4])
    assert mix._has_atom().tolist() == [True]
    assert mix._atom_at_truth(np.array([3.0])).tolist() == [True]
    with warnings.catch_warnings(record=True) as mix_caught:
        warnings.simplefilter("always")
        ev_mix = metrics.evaluate(np.array([3.0]), mix)
    assert any(issubclass(w.category, lazy.LazyWarning) for w in mix_caught)
    assert np.isnan(ev_mix["cde_loss"].iloc[0])
    assert np.isnan(ev_mix["nll"].iloc[0])
    with pytest.raises(ValueError, match="cde_loss"):
        metrics.evaluate(np.array([3.0]), mix, metrics=["cde_loss"])

    # Extreme mass ratio where normalized atom probability underflows to 0.0.
    underflow = distributions.HistogramDistribution(
        np.array([0.0, 1.0, 1.0]), np.array([[1e308, 1e-308]])
    )
    np.testing.assert_array_equal(underflow.probabilities, [[1.0, 0.0]])
    assert underflow._has_atom().tolist() == [False]
    assert underflow._atom_at_truth(np.array([1.0])).tolist() == [False]
    with warnings.catch_warnings(record=True) as clean_caught:
        warnings.simplefilter("always")
        ev_clean = metrics.evaluate(
            np.array([1.0]), underflow, metrics=["cde_loss", "nll"]
        )
    assert (
        sum(issubclass(w.category, lazy.LazyWarning) for w in clean_caught) == 0
    )
    assert np.isfinite(ev_clean["cde_loss"].iloc[0])
    assert np.isfinite(ev_clean["nll"].iloc[0])
