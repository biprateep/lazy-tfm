# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Exactness of the distribution algebra, and agreement with the grid code."""

import dataclasses
import warnings

import numpy as np
import pytest
from scipy import integrate
from scipy import stats

import lazy
from lazy import distributions

LEVELS = np.array([0.01, 0.16, 0.5, 0.84, 0.99])


@pytest.fixture
def histogram():
    rng = np.random.default_rng(7)
    bins = np.concatenate([[0.0], np.cumsum(rng.uniform(0.01, 0.2, 30))])
    masses = rng.gamma(0.7, size=(6, 30))
    masses[2, :] = 0.0  # an empty row
    return distributions.HistogramDistribution(bins, masses)


@pytest.fixture
def quantiles():
    rng = np.random.default_rng(8)
    quants = np.linspace(0.02, 0.98, 25)
    locs = np.sort(rng.normal(1.0, 0.3, (5, 25)), axis=1)
    locs[1, 5:9] = locs[1, 5]  # a zero-width segment
    return distributions.QuantileDistribution(quants, locs)


def _integral_moments(dist, lo, hi, n=400_001):
    """Mean and variance by integrating the CDF numerically."""
    z = np.linspace(lo, hi, n)
    survival = 1.0 - dist.cdf(z)
    below = dist.cdf(z)
    mean = lo + np.trapezoid(survival, z, axis=1)
    second = (
        lo**2
        + 2 * np.trapezoid(z * survival, z, axis=1)
        - 0 * np.trapezoid(below, z, axis=1)
    )
    return mean, second - mean**2


# -- histograms --------------------------------------------------------------


def test_histogram_on_its_own_buckets_is_each_mass_over_its_width():
    rng = np.random.default_rng(4)
    edges = np.sort(rng.normal(size=301))
    masses = rng.random((6, 300)) ** 8  # Many small bins.
    dist = distributions.HistogramDistribution(edges, masses)
    grid = lazy.Grid.from_edges(edges, normalization="histogram")
    exact = grid.normalize(dist.probabilities / np.diff(edges))
    np.testing.assert_array_equal(dist.on_grid(grid), exact)
    # The CDF's differences reach the same densities, to the rounding of
    # its cumulative sums.
    differenced = grid.normalize(dist.histogramize(edges).masses / grid.widths)
    np.testing.assert_allclose(
        differenced, exact, rtol=0, atol=1e-12 * exact.max()
    )


def test_histogram_cdf_at_the_edges_is_the_cumulative_mass(histogram):
    cdf = histogram.cdf(histogram.bins)
    expected = np.concatenate(
        [np.zeros((6, 1)), np.cumsum(histogram.probabilities, axis=1)], axis=1
    )
    np.testing.assert_allclose(cdf, expected, atol=1e-15)
    assert (histogram.cdf([-1.0]) == 0).all()
    assert (histogram.cdf([99.0]) == 1).all()


def test_histogram_ppf_inverts_the_cdf(histogram):
    z = histogram.ppf(LEVELS)
    for row in range(histogram.npdf):
        np.testing.assert_allclose(
            histogram[row].cdf(z[row])[0], LEVELS, atol=1e-12
        )


def test_an_empty_row_is_a_uniform_density_even_on_huge_buckets():
    bins = [-1e308, 0.0, 1e308, 1.7e308]
    dist = distributions.HistogramDistribution(bins, [[0.0, 0.0, 0.0]])
    density = dist.probabilities[0] / np.diff(np.asarray(bins) / 1e308)
    np.testing.assert_allclose(density, density[0])


def test_masses_that_overflow_when_summed_give_their_exact_shares():
    bins = [0.0, 1.0, 2.0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        huge = distributions.HistogramDistribution(
            bins, [[1e308, 1e308], [0.2, 0.8], [0.0, 0.0], [1e308, 0.0]]
        )
        probabilities = huge.probabilities
    ordinary = distributions.HistogramDistribution(
        bins, [[1.0, 1.0], [0.2, 0.8], [0.0, 0.0], [1.0, 0.0]]
    )
    np.testing.assert_array_equal(probabilities, ordinary.probabilities)
    np.testing.assert_array_equal(probabilities[0], [0.5, 0.5])
    # The empty row keeps its uniform density.
    np.testing.assert_array_equal(probabilities[2], [0.5, 0.5])


def test_overflowing_masses_keep_a_finite_torch_gradient():
    torch = pytest.importorskip("torch")
    masses = torch.tensor([[1e308, 1e308]], dtype=torch.float64)
    masses.requires_grad_(True)
    probabilities = distributions._probabilities(masses, np.ones(2))
    probabilities[0, 0].backward()
    # d p_0 / d m_j is +-1 / (4e308) for the two equal masses; a factor 1e308
    # brings it to the scale of the gradient at masses of one.
    assert torch.isfinite(masses.grad).all()
    np.testing.assert_allclose(
        masses.grad.numpy() * 1e308, [[0.25, -0.25]], rtol=1e-3
    )


@pytest.mark.parametrize("n_bins", [3, 40])
def test_an_empty_row_is_on_a_grid_what_the_grid_makes_of_an_empty_row(
    n_bins,
):
    edges = [0.0, 0.1, 0.5, 2.0]
    dist = distributions.HistogramDistribution(edges, np.zeros((1, 3)))
    # The buckets' own edges, and a finer grid that reads the CDF.
    grid = (
        lazy.Grid.from_edges(edges, normalization="histogram")
        if n_bins == 3
        else lazy.Grid.linear(0.0, 2.0, n_bins, normalization="histogram")
    )
    np.testing.assert_allclose(
        dist.on_grid(grid), grid.normalize(np.zeros((1, n_bins)))
    )


def test_an_empty_row_puts_no_probability_on_a_zero_width_bucket():
    dist = distributions.HistogramDistribution(
        [0.0, 1.0, 1.0, 2.0], [[0, 0, 0]]
    )
    np.testing.assert_array_equal(dist.probabilities, [[0.5, 0.0, 0.5]])
    # No point mass at the zero-width bucket.
    np.testing.assert_allclose(
        dist.cdf([0.999, 1.0, 1.001]), [[0.4995, 0.5, 0.5005]]
    )
    # With no width at all, there is nowhere else for the probability to go.
    point = distributions.HistogramDistribution([1.0, 1.0], [[0.0]])
    np.testing.assert_array_equal(point.probabilities, [[1.0]])


def test_histogram_moments_match_integration(histogram):
    mean, var = _integral_moments(histogram, 0.0, histogram.bins[-1])
    np.testing.assert_allclose(histogram.mean(), mean, rtol=1e-6)
    np.testing.assert_allclose(histogram.var(), var, rtol=1e-4)


def test_histogram_pdf_integrates_to_one(histogram):
    z = np.linspace(-0.5, histogram.bins[-1] + 0.5, 200_001)
    np.testing.assert_allclose(
        np.trapezoid(histogram.pdf(z), z, axis=1), 1.0, atol=2e-3
    )


def test_histogram_mode_is_in_the_densest_bucket(histogram):
    density = histogram.probabilities / histogram.widths
    best = density.argmax(axis=1)
    centres = 0.5 * (histogram.bins[:-1] + histogram.bins[1:])
    np.testing.assert_allclose(histogram.mode(), centres[best])


def test_histogram_samples_follow_the_cdf(histogram):
    draws = histogram.rvs(20_000, random_state=1)
    empirical = (draws[0, :, None] <= histogram.bins[None, 10:20]).mean(axis=0)
    np.testing.assert_allclose(
        empirical, histogram[0].cdf(histogram.bins[10:20])[0], atol=0.02
    )


def test_histogramize_conserves_mass_inside_the_new_bins(histogram):
    coarse = histogram.histogramize(histogram.bins[::3])
    np.testing.assert_allclose(
        coarse.cdf(coarse.bins), histogram.cdf(coarse.bins), atol=1e-12
    )


def test_zero_width_buckets_are_allowed():
    dist = distributions.HistogramDistribution(
        [0.0, 1.0, 1.0, 2.0], [[0.5, 0.0, 0.5]]
    )
    np.testing.assert_allclose(dist.ppf([0.25, 0.75]), [[0.5, 1.5]])
    np.testing.assert_allclose(dist.pdf([0.5, 1.0, 1.5]), [[0.5, 0.5, 0.5]])


@pytest.mark.parametrize(
    ("bins", "masses", "match"),
    [
        ([0.0, 2.0, 1.0], [[1.0, 1.0]], "non-decreasing"),
        ([0.0, 1.0], [[1.0, 1.0]], "buckets for"),
        ([0.0, 1.0, 2.0], [[1.0, -0.1]], "non-negative"),
    ],
)
def test_histogram_validation(bins, masses, match):
    with pytest.raises(ValueError, match=match):
        distributions.HistogramDistribution(bins, masses)


# -- quantiles ---------------------------------------------------------------


def test_quantile_ppf_returns_the_knots_and_inverts_the_cdf(quantiles):
    np.testing.assert_array_equal(
        quantiles.ppf(quantiles.quants), quantiles.locs
    )
    inner = np.array([0.1, 0.33, 0.5, 0.9])
    z = quantiles.ppf(inner)
    for row in (0, 2, 3):
        np.testing.assert_allclose(quantiles[row].cdf(z[row])[0], inner)


def test_quantile_tails_spread_over_one_quantile_spacing(quantiles):
    """Uniform over one spacing beyond the outermost values, no atoms."""
    locs, head = quantiles.locs, quantiles.quants[0]
    spacing = np.diff(locs[:, [0, 1, -2, -1]], axis=1)[:, [0, 2]]
    ends = quantiles.ppf([0.0, 1.0])
    np.testing.assert_allclose(ends[:, 0], locs[:, 0] - spacing[:, 0])
    np.testing.assert_allclose(ends[:, 1], locs[:, -1] + spacing[:, 1])
    # The CDF runs linearly from 0 at the end of each tail to the
    # outermost level, and the density is the tail's mass over its width.
    for row in range(len(quantiles)):
        low, high = ends[row]
        middle = [0.5 * (low + locs[row, 0]), 0.5 * (high + locs[row, -1])]
        np.testing.assert_allclose(
            quantiles[row].cdf([low, *middle, high])[0],
            [0.0, 0.5 * head, 1.0 - 0.5 * head, 1.0],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            quantiles[row].pdf(middle)[0], head / spacing[row], rtol=1e-12
        )
        assert quantiles[row].pdf([np.nextafter(low, -np.inf)])[0, 0] == 0.0
    np.testing.assert_allclose(
        quantiles.ppf([0.5 * head]), 0.5 * (ends[:, :1] + locs[:, :1])
    )


def test_quantile_tails_leave_the_density_between_the_quantiles_alone(
    quantiles,
):
    """Bit for bit, the CDF, inverse and density of linear interpolation."""
    rng = np.random.default_rng(13)
    levels = np.sort(rng.uniform(quantiles.quants[0], quantiles.quants[-1], 50))
    levels = np.r_[quantiles.quants[[0, -1]], levels]
    ppf = quantiles.ppf(levels)
    for row in range(len(quantiles)):
        locs = quantiles.locs[row]
        values = np.r_[locs, rng.uniform(locs[0], locs[-1], 200)]
        np.testing.assert_array_equal(
            quantiles[row].cdf(values)[0],
            np.interp(values, locs, quantiles.quants),
        )
        np.testing.assert_array_equal(
            ppf[row], np.interp(levels, quantiles.quants, locs)
        )
        segment = np.clip(
            np.searchsorted(locs, values, side="right") - 1, 0, locs.size - 2
        )
        width = locs[segment + 1] - locs[segment]
        with np.errstate(divide="ignore", invalid="ignore"):
            density = np.where(
                width > 0, np.diff(quantiles.quants)[segment] / width, 0.0
            )
        np.testing.assert_array_equal(quantiles[row].pdf(values)[0], density)
    # The masses in bins between the outermost values, before the grid
    # renormalizes them.
    edges = np.linspace(
        quantiles.locs[:, 0].max(), quantiles.locs[:, -1].min(), 40
    )
    masses = quantiles.histogramize(edges).masses
    for row in range(len(quantiles)):
        np.testing.assert_array_equal(
            masses[row],
            np.diff(np.interp(edges, quantiles.locs[row], quantiles.quants)),
        )


def test_quantile_tails_add_no_spike_on_a_fine_grid():
    """A point mass would be a one-bin spike of height mass / width."""
    levels = np.linspace(0.001, 0.999, 999)
    dist = distributions.QuantileDistribution(
        levels, stats.norm.ppf(levels)[None]
    )
    grid = lazy.Grid.linear(-5.0, 5.0, 100_000, normalization="histogram")
    pdf = dist.on_grid(grid)[0]
    assert abs(grid.centers[np.argmax(pdf)]) < 0.01
    assert pdf.max() == pytest.approx(stats.norm.pdf(0.0), rel=1e-3)
    # The integral of p^2 (the CDE loss term) is the Gaussian's.
    np.testing.assert_allclose(
        np.sum(pdf**2 * grid.widths), 0.5 / np.sqrt(np.pi), rtol=1e-3
    )


def test_tied_outermost_quantiles_take_the_nearest_spacing():
    dist = distributions.QuantileDistribution(
        [0.1, 0.3, 0.5, 0.7, 0.9], [[0.0, 0.0, 1.0, 3.0, 3.0]]
    )
    np.testing.assert_array_equal(dist.ppf([0.0, 1.0]), [[-1.0, 5.0]])
    np.testing.assert_allclose(
        dist.pdf([-0.5, 0.5, 2.0, 4.0]), [[0.1, 0.2, 0.1, 0.05]]
    )


def test_a_constant_row_keeps_its_point_mass():
    dist = distributions.QuantileDistribution([0.25, 0.5, 0.75], [[2.0] * 3])
    np.testing.assert_array_equal(dist.ppf([0.0, 0.5, 1.0]), [[2.0] * 3])
    np.testing.assert_array_equal(
        dist.cdf([np.nextafter(2.0, 0.0), 2.0]), [[0.0, 1.0]]
    )
    assert dist.mean()[0] == 2.0 and dist.var()[0] == 0.0
    assert dist.mode()[0] == 2.0
    assert not dist.pdf([2.0]).any()


def test_a_tail_is_the_mode_only_when_denser():
    level_ties = distributions.QuantileDistribution(
        [0.25, 0.5, 0.75], [[0.0, 1.0, 2.0]]
    )
    np.testing.assert_array_equal(level_ties.mode(), [0.5])
    heavy = distributions.QuantileDistribution(
        [0.4, 0.5, 0.6], [[0.0, 1.0, 2.0]]
    )
    np.testing.assert_array_equal(heavy.mode(), [-0.5])
    # Evenly dense everywhere, to rounding: 1 / 14 rounds above the spacing
    # between the levels.
    levels = np.linspace(0.0, 1.0, 15)[1:-1]
    rng = np.random.default_rng(14)
    even = distributions.QuantileDistribution(
        levels, 1e4 + rng.uniform(0.1, 1.0, (50, 1)) * levels
    )
    mode = even.mode()
    assert ((mode >= even.locs[:, 0]) & (mode <= even.locs[:, -1])).all()


def test_quantile_moments_match_integration(quantiles):
    ends = quantiles.ppf([0.0, 1.0])
    lo, hi = ends.min() - 0.1, ends.max() + 0.1
    mean, var = _integral_moments(quantiles, lo, hi)
    np.testing.assert_allclose(quantiles.mean(), mean, rtol=1e-6)
    np.testing.assert_allclose(quantiles.var(), var, rtol=1e-4)


def test_quantile_average_averages_the_quantile_functions(quantiles):
    shifted = distributions.QuantileDistribution(
        quantiles.quants, quantiles.locs + 0.2
    )
    both = distributions.QuantileDistribution.average([quantiles, shifted])
    np.testing.assert_allclose(both.locs, quantiles.locs + 0.1)


def test_a_trimmed_average_drops_each_tail_per_level():
    """int(fraction * n) parts from each tail, at every row and level."""
    levels = [0.25, 0.5, 0.75]
    rng = np.random.default_rng(3)
    locs = np.sort(rng.normal(size=(8, 4, 3)), axis=-1)
    parts = [distributions.QuantileDistribution(levels, part) for part in locs]
    trimmed = distributions.QuantileDistribution.trimmed_average(parts, 0.2)
    expected = np.sort(locs, axis=0)[1:7].mean(axis=0)
    np.testing.assert_allclose(trimmed.locs, expected, rtol=0, atol=1e-15)


def test_an_untrimmed_average_is_the_equal_weight_average(quantiles):
    shifted = distributions.QuantileDistribution(
        quantiles.quants, quantiles.locs + 0.2
    )
    parts = [quantiles, shifted, quantiles]
    np.testing.assert_allclose(
        distributions.QuantileDistribution.trimmed_average(parts, 0.0).locs,
        distributions.QuantileDistribution.average(parts).locs,
    )
    # 0.2 of three parts rounds down to none trimmed.
    np.testing.assert_allclose(
        distributions.QuantileDistribution.trimmed_average(parts, 0.2).locs,
        distributions.QuantileDistribution.average(parts).locs,
    )


@pytest.mark.parametrize("fraction", [-0.1, 0.5])
def test_a_trim_fraction_outside_its_range_raises(quantiles, fraction):
    with pytest.raises(ValueError, match="trim_fraction"):
        distributions.QuantileDistribution.trimmed_average(
            [quantiles, quantiles], fraction
        )


def test_crossing_quantiles_are_sorted():
    dist = distributions.QuantileDistribution([0.25, 0.5, 0.75], [[1, 0.5, 2]])
    np.testing.assert_array_equal(dist.locs, [[1.0, 1.0, 2.0]])


# -- mixtures ----------------------------------------------------------------


@pytest.fixture
def mixture(histogram):
    other = distributions.HistogramDistribution(
        np.linspace(0.3, 4.0, 12),
        np.random.default_rng(9).uniform(size=(6, 11)),
    )
    return distributions.MixtureDistribution((histogram, other), [0.3, 0.7])


def test_mixture_on_grid_is_the_normalized_weighted_average(mixture):
    # The grid cuts the components' tails unequally, so normalizing the
    # average differs from averaging the normalized components.
    grid = lazy.Grid.linear(0.2, 3.0, 40, normalization="trapezoid")
    first, second = mixture.components
    masses = 0.3 * first.histogramize(grid.edges).masses
    masses += 0.7 * second.histogramize(grid.edges).masses
    np.testing.assert_allclose(
        mixture.on_grid(grid), grid.normalize(masses / grid.widths)
    )


def test_mixture_histogram_is_exact_on_the_union_of_edges(mixture):
    union = mixture.to_histogram()
    z = np.linspace(-0.5, 4.5, 1001)
    np.testing.assert_allclose(union.cdf(z), mixture.cdf(z), atol=1e-12)
    np.testing.assert_allclose(union.mean(), mixture.mean(), rtol=1e-12)
    np.testing.assert_allclose(union.var(), mixture.var(), rtol=1e-9)


def test_mixture_ppf_inverts_the_cdf(mixture):
    z = mixture.ppf(LEVELS)
    for row in range(mixture.npdf):
        np.testing.assert_allclose(
            mixture[row].cdf(z[row])[0], LEVELS, atol=1e-12
        )


def test_mixture_quantiles_mode_and_histogram_go_a_block_of_rows_at_a_time(
    mixture, monkeypatch
):
    # Six equal weights do not survive a second normalization exactly, so
    # a block that renormalized them would differ in the last bits.
    mixture = distributions.MixtureDistribution.equal(mixture.components * 3)
    expected = mixture.histogramize(mixture.bins)
    monkeypatch.setattr(
        distributions, "_MIXTURE_BLOCK_BYTES", 8 * 4 * mixture.bins.size
    )
    blocks = list(mixture._histogram_blocks())
    assert [rows.indices(mixture.npdf)[:2] for rows, _ in blocks] == [
        (0, 4),
        (4, 6),
    ]
    for rows, block in blocks:
        np.testing.assert_array_equal(block.masses, expected.masses[rows])
    np.testing.assert_array_equal(mixture.ppf(LEVELS), expected.ppf(LEVELS))
    np.testing.assert_array_equal(mixture.mode(), expected.mode())
    np.testing.assert_array_equal(
        mixture.to_histogram().masses, expected.masses
    )


INVALID_WEIGHTS = [
    [0.0, 0.0],
    [np.inf, 1.0],
    [np.nan, 1.0],
    [-1.0, 2.0],
    [1e308, 1e308],
    [1.0],
]


@pytest.mark.parametrize("weights", INVALID_WEIGHTS)
def test_invalid_weights_raise(histogram, quantiles, weights):
    with pytest.raises(ValueError, match="weights must be 2 finite"):
        distributions.MixtureDistribution((histogram, histogram), weights)
    with pytest.raises(ValueError, match="weights must be 2 finite"):
        distributions.QuantileDistribution.average(
            [quantiles, quantiles], weights
        )


def test_mixtures_take_continuous_components_only(histogram, quantiles):
    categorical = distributions.CategoricalDistribution(
        np.tile([0.4, 0.6], (len(histogram), 1)), classes=["a", "b"]
    )
    with pytest.raises(
        TypeError,
        match=(
            "HistogramDistribution, QuantileDistribution, or"
            " MixtureDistribution"
        ),
    ):
        distributions.MixtureDistribution((histogram, categorical), [0.5, 0.5])
    with pytest.raises(TypeError, match="mixture components"):
        distributions.MixtureDistribution((quantiles, object()), [0.5, 0.5])
    with pytest.raises(ValueError, match="at least one component"):
        distributions.MixtureDistribution.equal([])
    n = min(len(histogram), len(quantiles))
    mixed = distributions.MixtureDistribution(
        (histogram[:n], quantiles[:n]), [0.4, 0.6]
    )
    nested = distributions.MixtureDistribution.equal([mixed, histogram[:n]])
    assert all(
        not isinstance(c, distributions.MixtureDistribution)
        for c in nested.components
    )


# -- on a grid, and per-row CDFs, for every kind ------------------------------

KINDS = ["histogram", "quantiles", "mixture"]


@pytest.mark.parametrize("name", KINDS)
@pytest.mark.parametrize("normalization", ["trapezoid", "histogram"])
def test_on_grid_is_normalized_by_the_grid_even_when_it_cuts_mass(
    request, name, normalization
):
    dist = request.getfixturevalue(name)
    grid = lazy.Grid.linear(0.4, 1.6, 50, normalization=normalization)
    assert (np.diff(dist.cdf([grid.y_min, grid.y_max])) < 1.0).any()
    pdfs = dist.on_grid(grid)
    np.testing.assert_allclose(
        lazy.metrics.normalization_error(grid, pdfs), 0.0, atol=1e-12
    )
    np.testing.assert_allclose(grid.normalize(pdfs), pdfs, rtol=1e-12)


@pytest.mark.parametrize("name", ["histogram", "quantiles"])
@pytest.mark.parametrize("normalization", ["trapezoid", "histogram"])
def test_on_grid_is_exactly_the_normalized_histogramized_masses(
    request, name, normalization
):
    dist = request.getfixturevalue(name)
    grid = lazy.Grid.linear(0.0, 2.0, 57, normalization=normalization)
    masses = dist.histogramize(grid.edges).masses
    np.testing.assert_array_equal(
        dist.on_grid(grid), grid.normalize(masses / grid.widths)
    )


def _point_masses(at):
    """Half the probability at ``at`` and half uniform on [-1, 2], 3 ways.

    Returns:
        The histogram, mixture and quantile forms of that distribution, and
        each one's weight on the point mass.
    """
    uniform = distributions.HistogramDistribution([-1.0, 2.0], [[1.0]])
    point = distributions.HistogramDistribution([at, at], [[1.0]])
    histogram = distributions.HistogramDistribution(
        [-1.0, at, at, 2.0], [[(at + 1.0) / 6.0, 0.5, (2.0 - at) / 6.0]]
    )
    mixture = distributions.MixtureDistribution.equal([point, uniform])
    quantiles = distributions.QuantileDistribution([0.25, 0.75], [[at, at]])
    return [(histogram, 0.5), (mixture, 0.5), (quantiles, 1.0)]


@pytest.mark.parametrize("at", [-0.5, 0.0, 0.3, 0.5, 1.0, 1.5])
@pytest.mark.parametrize("normalization", ["trapezoid", "histogram"])
def test_a_point_mass_falls_in_the_bin_that_bin_index_gives(at, normalization):
    """Bins are [lo, hi), the last [lo, hi]; nothing outside the grid."""
    grid = lazy.Grid.linear(0.0, 1.0, 4, normalization=normalization)
    inside = grid.y_min <= at <= grid.y_max
    for dist, weight in _point_masses(at):
        expected = (1.0 - weight) * np.full((1, 4), 0.25 / 3.0)
        if inside:
            expected[0, grid.bin_index(at)] += weight
        masses = dist.histogramize(grid.edges).masses
        np.testing.assert_allclose(masses, expected, atol=1e-15)
        np.testing.assert_allclose(
            dist.on_grid(grid), grid.normalize(expected / grid.widths)
        )


def test_mixture_preserves_an_interior_atom_across_cdf_moments_and_quantiles():
    _, mixture, _ = (dist for dist, _ in _point_masses(0.0))
    np.testing.assert_array_equal(mixture.bins, [-1.0, 0.0, 0.0, 2.0])

    probe = np.array([-1e-12, 0.0, 1e-12])
    expected_probe = np.array(
        [[(1.0 - 1e-12) / 6.0, 2.0 / 3.0, 2.0 / 3.0 + 1e-12 / 6.0]]
    )
    np.testing.assert_allclose(
        mixture.cdf(probe), expected_probe, rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(mixture.cdf([-1e-12]), [[1.0 / 6.0]], atol=1e-10)
    np.testing.assert_allclose(mixture.cdf([0.0]), [[2.0 / 3.0]], atol=1e-15)
    np.testing.assert_allclose(mixture.cdf([1e-12]), [[2.0 / 3.0]], atol=1e-10)

    np.testing.assert_allclose(mixture.mean(), [0.25], rtol=0, atol=1e-10)
    np.testing.assert_allclose(mixture.var(), [0.4375], rtol=0, atol=1e-10)
    assert mixture.median()[0] == 0.0

    levels = np.array(
        [
            0.0,
            0.16,
            1.0 / 6.0 - 1e-12,
            1.0 / 6.0,
            1.0 / 6.0 + 1e-12,
            0.5,
            2.0 / 3.0 - 1e-12,
            2.0 / 3.0,
            2.0 / 3.0 + 1e-12,
            0.75,
            1.0,
        ]
    )
    expected_ppf = np.array(
        [[-1.0, -0.04, -6e-12, 0.0, 0.0, 0.0, 0.0, 0.0, 6e-12, 0.5, 2.0]]
    )
    ppf = mixture.ppf(levels)
    np.testing.assert_allclose(ppf, expected_ppf, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(ppf[:, [3, 4, 5, 6, 7]], 0.0)


def test_mixture_to_histogram_matches_mixture_with_an_interior_atom():
    reference, mixture, _ = (dist for dist, _ in _point_masses(0.0))
    levels = np.array([0.0, 0.16, 1.0 / 6.0, 0.5, 2.0 / 3.0, 0.75, 1.0])
    expected_ppf = np.array([[-1.0, -0.04, 0.0, 0.0, 0.0, 0.5, 2.0]])
    hist = mixture.to_histogram()
    np.testing.assert_array_equal(hist.bins, [-1.0, 0.0, 0.0, 2.0])
    np.testing.assert_allclose(
        hist.masses, [[1.0 / 6.0, 0.5, 1.0 / 3.0]], rtol=0, atol=1e-10
    )
    z = np.array([-1.5, -1.0, -1e-12, 0.0, 1e-12, 1.0, 2.0, 2.5])
    np.testing.assert_allclose(hist.cdf(z), mixture.cdf(z), rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        hist.cdf(z), reference.cdf(z), rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(hist.mean(), mixture.mean(), rtol=0, atol=1e-10)
    np.testing.assert_allclose(hist.var(), mixture.var(), rtol=0, atol=1e-10)
    assert hist.median()[0] == 0.0
    hist_ppf = hist.ppf(levels)
    np.testing.assert_allclose(hist_ppf, expected_ppf, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(hist_ppf[:, [2, 3, 4]], 0.0)
    # [-1, 0] and [0, 2] share exact density 1/6, so mixture.mode() picks
    # the first interval (-0.5, matching reference.mode()). to_histogram()'s
    # CDF subtraction rounds [0, 2] up by 1 ULP (2.78e-17), and
    # HistogramDistribution.mode() uses raw argmax.
    np.testing.assert_allclose(
        mixture.mode(), reference.mode(), rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        hist.pdf(hist.mode()), hist.pdf(mixture.mode()), rtol=1e-12, atol=0
    )
    grid = lazy.Grid.linear(-1.0, 2.0, 6, normalization="histogram")
    np.testing.assert_allclose(
        hist.on_grid(grid), mixture.on_grid(grid), rtol=0, atol=1e-10
    )


def test_mixture_deduplicates_repeated_atoms_and_keeps_distinct_atoms():
    point_zero_a = distributions.HistogramDistribution([0.0, 0.0], [[1.0]])
    point_zero_b = distributions.HistogramDistribution([0.0, 0.0], [[1.0]])
    uniform = distributions.HistogramDistribution([-1.0, 2.0], [[1.0]])
    repeated = distributions.MixtureDistribution(
        (point_zero_a, point_zero_b, uniform), [0.2, 0.3, 0.5]
    )
    np.testing.assert_array_equal(repeated.bins, [-1.0, 0.0, 0.0, 2.0])
    rep_hist = repeated.to_histogram()
    np.testing.assert_allclose(
        rep_hist.masses, [[1.0 / 6.0, 0.5, 1.0 / 3.0]], rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(rep_hist.mean(), [0.25], rtol=0, atol=1e-10)
    assert repeated.median()[0] == 0.0
    assert rep_hist.median()[0] == 0.0

    point_neg = distributions.HistogramDistribution([-0.5, -0.5], [[1.0]])
    point_pos = distributions.HistogramDistribution([1.0, 1.0], [[1.0]])
    multi = distributions.MixtureDistribution(
        (point_neg, point_pos, uniform), [0.2, 0.3, 0.5]
    )
    np.testing.assert_array_equal(multi.bins, [-1.0, -0.5, -0.5, 1.0, 1.0, 2.0])
    multi_hist = multi.to_histogram()
    expected_masses = [[1.0 / 12.0, 0.2, 1.5 / 6.0, 0.3, 1.0 / 6.0]]
    np.testing.assert_allclose(
        multi_hist.masses, expected_masses, rtol=0, atol=1e-10
    )
    z = np.array([-0.5 - 1e-12, -0.5, 0.25, 1.0 - 1e-12, 1.0, 1.0 + 1e-12])
    np.testing.assert_allclose(
        multi_hist.cdf(z), multi.cdf(z), rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        multi_hist.mean(), multi.mean(), rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        multi_hist.var(), multi.var(), rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        multi_hist.ppf(LEVELS), multi.ppf(LEVELS), rtol=0, atol=1e-10
    )


def test_mixture_handles_endpoint_and_outside_atoms():
    uniform = distributions.HistogramDistribution([-1.0, 2.0], [[1.0]])

    left = distributions.MixtureDistribution.equal(
        [distributions.HistogramDistribution([-1.0, -1.0], [[1.0]]), uniform]
    )
    np.testing.assert_array_equal(left.bins, [-1.0, -1.0, 2.0])
    left_hist = left.to_histogram()
    np.testing.assert_allclose(left_hist.masses, [[0.5, 0.5]], atol=1e-10)
    np.testing.assert_allclose(left_hist.mean(), [-0.25], atol=1e-10)
    np.testing.assert_allclose(left_hist.var(), left.var(), atol=1e-10)
    assert left.median()[0] == -1.0
    assert left_hist.median()[0] == -1.0

    right = distributions.MixtureDistribution.equal(
        [distributions.HistogramDistribution([2.0, 2.0], [[1.0]]), uniform]
    )
    np.testing.assert_array_equal(right.bins, [-1.0, 2.0, 2.0])
    right_hist = right.to_histogram()
    np.testing.assert_allclose(right_hist.masses, [[0.5, 0.5]], atol=1e-10)
    np.testing.assert_allclose(right_hist.mean(), [1.25], atol=1e-10)
    np.testing.assert_allclose(right_hist.var(), right.var(), atol=1e-10)
    assert right.median()[0] == 2.0
    assert right_hist.median()[0] == 2.0

    outside = distributions.MixtureDistribution(
        (
            distributions.HistogramDistribution([-5.0, -5.0], [[1.0]]),
            uniform,
            distributions.HistogramDistribution([5.0, 5.0], [[1.0]]),
        ),
        [0.25, 0.5, 0.25],
    )
    np.testing.assert_array_equal(
        outside.bins, [-5.0, -5.0, -1.0, 2.0, 5.0, 5.0]
    )
    out_hist = outside.to_histogram()
    np.testing.assert_allclose(
        out_hist.masses, [[0.25, 0.0, 0.5, 0.0, 0.25]], atol=1e-10
    )
    np.testing.assert_allclose(out_hist.mean(), [0.25], atol=1e-10)
    np.testing.assert_allclose(out_hist.var(), outside.var(), atol=1e-10)
    np.testing.assert_allclose(out_hist.median(), [0.5], atol=1e-10)
    np.testing.assert_allclose(outside.median(), [0.5], atol=1e-10)


def test_mixture_handles_purely_discrete_atoms():
    discrete = distributions.MixtureDistribution(
        (
            distributions.HistogramDistribution([0.0, 0.0], [[1.0]]),
            distributions.HistogramDistribution([1.0, 1.0], [[1.0]]),
        ),
        [0.3, 0.7],
    )
    np.testing.assert_array_equal(discrete.bins, [0.0, 0.0, 1.0, 1.0])
    disc_hist = discrete.to_histogram()
    np.testing.assert_allclose(disc_hist.masses, [[0.3, 0.0, 0.7]], atol=1e-10)
    np.testing.assert_allclose(
        disc_hist.cdf([-0.1, 0.0, 0.5, 1.0]), [[0.0, 0.3, 0.3, 1.0]], atol=1e-10
    )
    np.testing.assert_allclose(disc_hist.mean(), [0.7], atol=1e-10)
    np.testing.assert_allclose(disc_hist.var(), [0.21], atol=1e-10)
    np.testing.assert_array_equal(
        discrete.ppf([0.0, 0.3, 0.31, 1.0]), [[0.0, 0.0, 1.0, 1.0]]
    )
    assert discrete.mode()[0] == 1.0

    single = distributions.MixtureDistribution.equal(
        [
            distributions.HistogramDistribution([0.0, 0.0], [[1.0]]),
            distributions.HistogramDistribution([0.0, 0.0], [[1.0]]),
        ]
    )
    np.testing.assert_array_equal(single.bins, [0.0, 0.0])
    single_hist = single.to_histogram()
    np.testing.assert_allclose(single_hist.masses, [[1.0]], atol=1e-10)
    assert single_hist.mean()[0] == 0.0
    assert single_hist.var()[0] == 0.0
    assert single_hist.median()[0] == 0.0
    assert single_hist.mode()[0] == 0.0


def test_histogramize_allocates_atoms_to_zero_width_or_adjacent_bins():
    reference, mixture, _ = (dist for dist, _ in _point_masses(0.0))
    for dist in (reference, mixture):
        with_atom = dist.histogramize([-1.0, 0.0, 0.0, 2.0])
        np.testing.assert_allclose(
            with_atom.masses, [[1.0 / 6.0, 0.5, 1.0 / 3.0]], atol=1e-10
        )
        np.testing.assert_allclose(with_atom.masses.sum(), 1.0, atol=1e-12)

        left_atom = dist.histogramize([0.0, 0.0, 2.0])
        np.testing.assert_allclose(
            left_atom.masses, [[0.5, 1.0 / 3.0]], atol=1e-10
        )

        dup_atom = dist.histogramize([-1.0, 0.0, 0.0, 0.0, 2.0])
        np.testing.assert_allclose(
            dup_atom.masses, [[1.0 / 6.0, 0.5, 0.0, 1.0 / 3.0]], atol=1e-10
        )
        np.testing.assert_allclose(dup_atom.masses.sum(), 1.0, atol=1e-12)

        without_atom = dist.histogramize([-1.0, 0.0, 2.0])
        np.testing.assert_allclose(
            without_atom.masses, [[1.0 / 6.0, 5.0 / 6.0]], atol=1e-10
        )

    right_atom_dist = distributions.HistogramDistribution(
        [-1.0, 2.0, 2.0], [[0.5, 0.5]]
    )
    np.testing.assert_allclose(
        right_atom_dist.histogramize([-1.0, 2.0, 2.0]).masses,
        [[0.5, 0.5]],
        atol=1e-10,
    )
    np.testing.assert_allclose(
        right_atom_dist.histogramize([-1.0, 2.0]).masses, [[1.0]], atol=1e-10
    )


def test_histogramize_and_to_histogram_preserve_quantile_and_mixed_row_atoms():
    quant = distributions.QuantileDistribution(
        [0.0, 0.2, 0.8, 1.0], [[-1.0, 0.0, 0.0, 2.0]]
    )
    np.testing.assert_allclose(
        quant.histogramize([-1.0, 0.0, 0.0, 2.0]).masses,
        [[0.2, 0.6, 0.2]],
        atol=1e-10,
    )

    tiny = distributions.HistogramDistribution(
        [-1.0, 0.0, 0.0, 2.0], [[0.5, 1e-18, 0.5]]
    )
    assert tiny.histogramize([-1.0, 0.0, 0.0, 2.0]).masses[0, 1] > 0.0

    mixed_rows = distributions.MixtureDistribution.equal(
        [
            distributions.HistogramDistribution(
                [0.0, 0.0, 1.0], [[1.0, 0.0], [0.0, 1.0]]
            ),
            distributions.HistogramDistribution([-1.0, 2.0], [[1.0], [1.0]]),
        ]
    )
    mixed_hist = mixed_rows.to_histogram()
    np.testing.assert_allclose(
        mixed_hist.masses,
        [
            [1.0 / 6.0, 0.5, 1.0 / 6.0, 1.0 / 6.0],
            [1.0 / 6.0, 0.0, 2.0 / 3.0, 1.0 / 6.0],
        ],
        atol=1e-10,
    )
    np.testing.assert_allclose(mixed_hist.mean(), mixed_rows.mean(), atol=1e-10)
    np.testing.assert_allclose(mixed_hist.var(), mixed_rows.var(), atol=1e-10)
    assert mixed_rows.median()[0] == 0.0
    np.testing.assert_allclose(mixed_rows.median(), [0.0, 0.5], atol=1e-12)
    assert mixed_rows[:0].to_histogram().masses.shape == (0, 4)


def test_mixture_and_histogram_rvs_sample_atoms_at_exact_locations():
    _, mixture, _ = (dist for dist, _ in _point_masses(0.0))
    n_draws = 20_000
    mix_draws = mixture.rvs(n_draws, random_state=42)

    se_atom = np.sqrt(0.5 * 0.5 / n_draws)
    assert abs((mix_draws == 0.0).mean() - 0.5) <= 4.0 * se_atom
    se_left = np.sqrt((1.0 / 6.0) * (5.0 / 6.0) / n_draws)
    assert (
        abs(((mix_draws >= -1.0) & (mix_draws < 0.0)).mean() - 1.0 / 6.0)
        <= 4.0 * se_left
    )
    se_right = np.sqrt((1.0 / 3.0) * (2.0 / 3.0) / n_draws)
    assert abs((mix_draws > 0.0).mean() - 1.0 / 3.0) <= 4.0 * se_right
    assert np.all((mix_draws >= -1.0) & (mix_draws <= 2.0))


def test_histogram_mode_and_to_qp_handle_zero_width_buckets():
    mixed = distributions.HistogramDistribution(
        [-1.0, 0.0, 0.0, 2.0], [[0.1, 0.5, 0.4]]
    )
    assert mixed.mode()[0] == 1.0

    discrete = distributions.HistogramDistribution(
        [0.0, 0.0, 1.0, 1.0], [[0.2, 0.0, 0.8]]
    )
    assert discrete.mode()[0] == 1.0

    point = distributions.HistogramDistribution([0.0, 0.0], [[1.0]])
    assert point.mode()[0] == 0.0

    pytest.importorskip("qp")
    trailing = distributions.HistogramDistribution(
        [-1.0, 0.0, 2.0, 2.0], [[0.25, 0.25, 0.5]]
    )
    ensemble = trailing.to_qp()
    np.testing.assert_allclose(
        ensemble.cdf(np.array([0.0])), [[0.25]], atol=1e-12
    )
    with pytest.raises(ValueError, match="positive-width bucket"):
        point.to_qp()


def test_atom_free_mixture_matches_direct_cdf_masses_bit_for_bit(mixture):
    assert mixture._atoms(mixture.bins[:-1]) is None
    expected, _ = distributions._masses_from(mixture.cdf(mixture.bins), None)
    np.testing.assert_array_equal(mixture.to_histogram().masses, expected)


@pytest.mark.parametrize("name", KINDS)
def test_pit_is_the_diagonal_of_the_cdf(request, name):
    dist = request.getfixturevalue(name)
    rng = np.random.default_rng(11)
    values = rng.uniform(-0.5, 4.5, len(dist))
    values[0] = -np.inf
    values[1] = np.inf
    pit = dist.pit(values)
    assert pit.shape == (len(dist),)
    np.testing.assert_allclose(pit, np.diag(dist.cdf(values)), atol=1e-15)
    assert pit[0] == 0.0 and pit[1] == 1.0
    # Away from the quantile fixture's atom, the CDF inverts the ppf.
    median = dist.ppf([0.5])[:, 0]
    np.testing.assert_allclose(dist.pit(median), 0.5, atol=1e-12)


@pytest.mark.parametrize("name", KINDS)
def test_pit_matches_the_grid_metrics_on_a_fine_grid(request, name):
    dist = request.getfixturevalue(name)
    values = dist.ppf([0.37])[:, 0] + 0.01
    low, high = dist.ppf([0.0, 1.0]).T
    grid = lazy.Grid.linear(
        low.min() - 0.01, high.max() + 0.01, 20_000, normalization="histogram"
    )
    _, grid_pit = lazy.metrics.per_object_scores(
        values, grid, dist.on_grid(grid)
    )
    np.testing.assert_allclose(dist.pit(values), grid_pit, atol=1e-6)


def test_pit_is_exact_on_a_histogram_grid_of_its_own_buckets(histogram):
    grid = lazy.Grid.from_edges(histogram.bins, normalization="histogram")
    values = np.random.default_rng(12).uniform(0.0, histogram.bins[-1], 6)
    _, grid_pit = lazy.metrics.per_object_scores(
        values, grid, histogram.on_grid(grid)
    )
    np.testing.assert_allclose(histogram.pit(values), grid_pit, atol=1e-12)


@pytest.mark.parametrize(
    ("values", "match"),
    [
        (np.zeros(5), r"shape \(6,\)"),
        (np.zeros((6, 1)), r"shape \(6,\)"),
        (0.5, r"shape \(6,\)"),
        (np.r_[np.zeros(5), np.nan], "NaN"),
    ],
)
def test_pit_takes_one_value_per_row(histogram, values, match):
    with pytest.raises(ValueError, match=match):
        histogram.pit(values)


def test_pit_of_no_rows_is_empty(histogram):
    assert histogram[:0].pit(np.zeros(0)).shape == (0,)


# -- crps --------------------------------------------------------------------


def _quad_crps(dist, knots, y):
    """Integrate (F(x) - 1{x >= y})^2 piecewise over sorted breakpoints."""
    lo = min(float(knots[0]), float(y))
    hi = max(float(knots[-1]), float(y))
    points = np.unique(np.concatenate([knots, [lo, hi, float(y)]]))
    total = 0.0
    for left, right in zip(points[:-1], points[1:], strict=True):
        step = 1.0 if left >= y else 0.0
        area, _ = integrate.quad(
            lambda x, s=step: (dist.cdf([x])[0, 0] - s) ** 2,
            left,
            right,
            epsabs=1e-13,
            epsrel=1e-13,
            limit=200,
        )
        total += area
    return total


def test_crps_matches_closed_form_uniform_and_point_mass():
    y_in = np.array([0.0, 0.2, 0.5, 0.85, 1.0])
    expected_in = y_in**3 / 3.0 + (1.0 - y_in) ** 3 / 3.0
    unit_q = distributions.QuantileDistribution(
        [0.0, 1.0], np.tile([[0.0, 1.0]], (y_in.size, 1))
    )
    unit_h = distributions.HistogramDistribution(
        [0.0, 1.0], np.ones((y_in.size, 1))
    )
    np.testing.assert_allclose(
        unit_h.crps(y_in), expected_in, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        unit_q.crps(y_in), expected_in, rtol=0, atol=1e-12
    )

    a, b = -1.5, 2.5
    y_out = np.array([-4.0, -1.5, 2.5, 6.0])
    expected_out = np.array(
        [
            (a - (-4.0)) + (b - a) / 3.0,
            (b - a) / 3.0,
            (b - a) / 3.0,
            (6.0 - b) + (b - a) / 3.0,
        ]
    )
    hist_ab = distributions.HistogramDistribution(
        [a, b], np.ones((y_out.size, 1))
    )
    quant_ab = distributions.QuantileDistribution(
        [0.0, 1.0], np.tile([[a, b]], (y_out.size, 1))
    )
    np.testing.assert_allclose(
        hist_ab.crps(y_out), expected_out, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        quant_ab.crps(y_out), expected_out, rtol=0, atol=1e-12
    )

    c = 1.25
    y_pt = np.array([-1.0, c - 1e-6, c, c + 0.3, 4.0])
    expected_pt = np.abs(y_pt - c)
    hist_pt = distributions.HistogramDistribution(
        [c, c], np.ones((y_pt.size, 1))
    )
    quant_pt = distributions.QuantileDistribution(
        [0.1, 0.5, 0.9], np.full((y_pt.size, 3), c)
    )
    mix_pt = distributions.MixtureDistribution.equal(
        [
            hist_pt,
            distributions.HistogramDistribution(
                [c, c], np.ones((y_pt.size, 1))
            ),
        ]
    )
    for dist in (hist_pt, quant_pt, mix_pt):
        np.testing.assert_allclose(
            dist.crps(y_pt), expected_pt, rtol=0, atol=1e-12
        )


@pytest.mark.parametrize(
    ("bins", "masses", "probe_values"),
    [
        # Interior atom
        (
            [0.0, 1.0, 1.0, 2.0],
            [0.2, 0.5, 0.3],
            [-0.5, 0.0, 0.6, 1.0, 1.4, 2.0, 2.7],
        ),
        # Leading atom
        (
            [0.0, 0.0, 1.0, 2.0],
            [0.4, 0.35, 0.25],
            [-0.5, 0.0, 0.5, 1.0, 2.0, 2.5],
        ),
        # Trailing atom
        (
            [0.0, 1.0, 2.0, 2.0],
            [0.3, 0.25, 0.45],
            [-0.3, 0.0, 1.0, 1.8, 2.0, 2.9],
        ),
        # Repeated zero-width atom bucket
        (
            [0.0, 1.0, 1.0, 1.0, 2.0],
            [0.15, 0.3, 0.25, 0.3],
            [-0.4, 0.5, 1.0, 1.5, 2.4],
        ),
    ],
)
def test_histogram_crps_with_atoms_matches_quadrature(
    bins, masses, probe_values
):
    dist = distributions.HistogramDistribution(
        bins, np.tile([masses], (len(probe_values), 1))
    )
    y = np.asarray(probe_values, dtype=np.float64)
    expected = [_quad_crps(dist[i], dist.bins, y[i]) for i in range(len(y))]
    np.testing.assert_allclose(dist.crps(y), expected, rtol=0, atol=1e-10)


def test_histogram_crps_is_bit_identical_across_row_blocks(monkeypatch):
    rng = np.random.default_rng(23)
    bins = np.linspace(-2.0, 3.0, 11)
    masses = rng.uniform(0.1, 1.0, size=(7, bins.size - 1))
    dist = distributions.HistogramDistribution(bins, masses)
    y = rng.uniform(-2.5, 3.5, size=len(dist))
    unblocked = dist.crps(y)
    monkeypatch.setattr(
        distributions, "_MIXTURE_BLOCK_BYTES", 8 * 2 * bins.size
    )
    blocked = dist.crps(y)
    np.testing.assert_array_equal(blocked, unblocked)


@pytest.mark.parametrize(
    ("quants", "row", "probe_values"),
    [
        # Interior tie
        (
            [0.1, 0.3, 0.7, 0.9],
            [0.0, 1.0, 1.0, 2.0],
            [-1.5, 0.0, 0.5, 1.0, 1.6, 2.0, 3.5],
        ),
        # Leading tie
        (
            [0.1, 0.4, 0.7, 0.9],
            [0.0, 0.0, 1.0, 2.0],
            [-1.5, -0.3, 0.0, 0.5, 1.5, 2.0, 3.5],
        ),
        # Trailing tie
        (
            [0.1, 0.4, 0.7, 0.9],
            [0.0, 1.0, 2.0, 2.0],
            [-1.5, 0.0, 0.8, 1.5, 2.0, 2.6, 3.5],
        ),
        # Constant row (pure atom)
        (
            [0.1, 0.5, 0.9],
            [1.2, 1.2, 1.2],
            [-0.5, 1.2, 2.5],
        ),
    ],
)
def test_quantile_crps_with_atoms_matches_quadrature(quants, row, probe_values):
    y = np.asarray(probe_values, dtype=np.float64)
    dist = distributions.QuantileDistribution(
        quants, np.tile([row], (len(y), 1))
    )
    _, knots = distributions._knots(dist.quants, dist.locs)
    expected = [_quad_crps(dist[i], knots[i], y[i]) for i in range(len(y))]
    np.testing.assert_allclose(dist.crps(y), expected, rtol=0, atol=1e-10)


def test_mixture_crps_with_atoms_matches_quadrature_and_union_histogram():
    comp_a = distributions.HistogramDistribution(
        [0.0, 0.0, 1.0, 1.0, 2.0],
        [[0.2, 0.3, 0.4, 0.1]] * 6,
    )
    comp_b = distributions.HistogramDistribution(
        [0.0, 0.5, 1.0, 2.0, 2.0],
        [[0.15, 0.25, 0.35, 0.25]] * 6,
    )
    mix = distributions.MixtureDistribution([comp_a, comp_b], [0.35, 0.65])
    y = np.array([-0.5, 0.0, 0.5, 1.0, 2.0, 2.8])
    expected = [_quad_crps(mix[i], mix.bins, y[i]) for i in range(len(y))]
    np.testing.assert_allclose(mix.crps(y), expected, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(mix.crps(y), mix.to_histogram().crps(y))


def test_histogram_crps_matches_per_object_crps_on_its_own_edges(histogram):
    grid = lazy.Grid.from_edges(histogram.bins, normalization="histogram")
    y = np.array([-0.5, 0.0, 0.7, 1.4, histogram.bins[-1], 9.0])
    np.testing.assert_allclose(
        histogram.crps(y),
        lazy.metrics.per_object_crps(y, grid, histogram.on_grid(grid)),
        rtol=1e-14,
        atol=1e-14,
    )


@pytest.mark.parametrize("name", KINDS)
def test_crps_of_no_rows_is_empty_float64(request, name):
    dist = request.getfixturevalue(name)[:0]
    out = dist.crps(np.zeros(0))
    assert out.shape == (0,)
    assert out.dtype == np.float64


@pytest.mark.parametrize("name", KINDS)
def test_crps_at_infinities_is_plus_inf_without_warnings(request, name):
    dist = request.getfixturevalue(name)
    y = np.zeros(len(dist))
    y[0] = -np.inf
    y[1] = np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = dist.crps(y)
    assert out[0] == np.inf
    assert out[1] == np.inf
    assert not np.isnan(out).any()


def test_crps_at_infinities_for_point_masses_has_no_warnings():
    hist_pt = distributions.HistogramDistribution([1.0, 1.0], [[1.0], [1.0]])
    quant_pt = distributions.QuantileDistribution(
        [0.2, 0.5, 0.8], [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    )
    y = np.array([-np.inf, np.inf])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_array_equal(hist_pt.crps(y), [np.inf, np.inf])
        np.testing.assert_array_equal(quant_pt.crps(y), [np.inf, np.inf])


@pytest.mark.parametrize(
    ("values", "match"),
    [
        (np.zeros(5), r"shape \(6,\)"),
        (np.zeros((6, 1)), r"shape \(6,\)"),
        (0.5, r"shape \(6,\)"),
        (np.r_[np.zeros(5), np.nan], "NaN"),
    ],
)
def test_crps_takes_one_value_per_row(histogram, values, match):
    with pytest.raises(ValueError, match=match):
        histogram.crps(values)


def test_mixture_crps_matches_union_histogram_across_row_blocks(
    mixture, monkeypatch
):
    mixture = distributions.MixtureDistribution.equal(mixture.components * 3)
    expected = mixture.to_histogram()
    y = np.random.default_rng(17).uniform(-0.5, 4.5, len(mixture))
    monkeypatch.setattr(
        distributions, "_MIXTURE_BLOCK_BYTES", 8 * 2 * mixture.bins.size
    )
    np.testing.assert_array_equal(mixture.crps(y), expected.crps(y))


def test_histogram_crps_handles_empty_and_overflowing_mass_rows():
    bins = [0.0, 1.0, 2.0]
    y = np.array([0.4, 1.2, 0.8, 1.7])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        huge = distributions.HistogramDistribution(
            bins, [[1e308, 1e308], [0.0, 0.0], [0.2, 0.8], [1e308, 0.0]]
        )
        out = huge.crps(y)
    ordinary = distributions.HistogramDistribution(
        bins, [[1.0, 1.0], [0.0, 0.0], [0.2, 0.8], [1.0, 0.0]]
    )
    np.testing.assert_array_equal(out, ordinary.crps(y))
    # Empty row is U(0, 2).
    assert out[1] == pytest.approx(
        (y[1] ** 3 + (2.0 - y[1]) ** 3) / 12.0, abs=1e-12
    )


def test_categorical_distribution_has_no_crps():
    dist = distributions.CategoricalDistribution([[0.3, 0.7]], ["a", "b"])
    assert not hasattr(dist, "crps")


# -- rows, metadata, concatenation ------------------------------------------


def test_slicing_and_concatenation_keep_rows_and_ancil(histogram):
    tagged = distributions.HistogramDistribution(
        histogram.bins, histogram.masses, {"id": np.arange(6)}
    )
    parts = [tagged[:2], tagged[2:5], tagged[5:]]
    joined = distributions.concatenate(parts)
    np.testing.assert_array_equal(joined.masses, tagged.masses)
    np.testing.assert_array_equal(joined.ancil["id"], np.arange(6))
    assert len(joined) == 6


def test_concatenating_mixtures_keeps_their_components(mixture):
    joined = distributions.concatenate([mixture[:3], mixture[3:]])
    np.testing.assert_allclose(joined.cdf([1.0]), mixture.cdf([1.0]))


def test_slicing_and_concatenating_a_mixture_keep_its_weights(mixture):
    # Six equal weights move by an ulp if normalized a second time.
    mixture = distributions.MixtureDistribution.equal(mixture.components * 3)
    joined = distributions.concatenate([mixture[:3], mixture[3:]])
    np.testing.assert_array_equal(mixture[:3].weights, mixture.weights)
    np.testing.assert_array_equal(joined.weights, mixture.weights)
    np.testing.assert_array_equal(joined.ppf(LEVELS), mixture.ppf(LEVELS))


def test_ancil_must_have_one_entry_per_row(histogram):
    with pytest.raises(ValueError, match="entries for 6 rows"):
        distributions.HistogramDistribution(
            histogram.bins, histogram.masses, {"id": np.arange(3)}
        )


def test_interval_is_central(quantiles):
    np.testing.assert_allclose(
        quantiles.interval(0.68), quantiles.ppf([0.16, 0.84])
    )


# -- qp interoperability -----------------------------------------------------


def test_histograms_round_trip_through_qp(histogram):
    pytest.importorskip("qp")
    back = distributions.from_qp(histogram.to_qp())
    np.testing.assert_allclose(back.bins, histogram.bins)
    np.testing.assert_allclose(
        back.probabilities, histogram.probabilities, atol=1e-12
    )


def test_qp_agrees_on_histogram_quantiles(histogram):
    pytest.importorskip("qp")
    ours = histogram[[0, 1, 3]]
    theirs = ours.to_qp().ppf(np.array([0.16, 0.5, 0.84]))
    np.testing.assert_allclose(theirs, ours.ppf([0.16, 0.5, 0.84]), atol=1e-6)


def test_qp_agrees_at_the_quantile_levels(quantiles):
    pytest.importorskip("qp")
    levels = quantiles.quants[2:-2:4]
    np.testing.assert_allclose(
        quantiles.to_qp().ppf(levels), quantiles.ppf(levels), atol=1e-9
    )


def test_quantiles_round_trip_through_qp(quantiles):
    """The ensemble gets the knots, tails included; qp adds no tails."""
    pytest.importorskip("qp")
    back = distributions.from_qp(quantiles.to_qp())
    np.testing.assert_array_equal(back.quants[[0, -1]], [0.0, 1.0])
    values = np.linspace(-0.5, 2.5, 301)
    np.testing.assert_allclose(back.cdf(values), quantiles.cdf(values))
    np.testing.assert_allclose(back.mean(), quantiles.mean())


@pytest.mark.parametrize("row", [3, -1, np.int64(2)])
@pytest.mark.parametrize("name", ["histogram", "quantiles", "mixture"])
def test_an_integer_row_keeps_its_ancil(request, name, row):
    dist = request.getfixturevalue(name)
    n = len(dist)
    tagged = dataclasses.replace(
        dist, ancil={"id": np.arange(n), "pair": np.ones((n, 2))}
    )
    one = tagged[row]
    assert len(one) == 1
    np.testing.assert_array_equal(one.ancil["id"], [np.arange(n)[row]])
    assert one.ancil["pair"].shape == (1, 2)


def test_histogram_ppf_ends_at_the_support_despite_empty_edge_buckets():
    """Levels 0 and 1 are the edges of the buckets that carry mass."""
    masses = np.r_[0.0, 0.0, np.full(10, 0.1), 0.0, 0.0]
    dist = distributions.HistogramDistribution(np.arange(15.0), masses)
    np.testing.assert_array_equal(dist.ppf([0.0, 0.5, 1.0]), [[2.0, 7.0, 12.0]])
    samples = dist.rvs(2000, random_state=0)
    assert samples.min() >= 2.0 and samples.max() <= 12.0


# -- rounding ----------------------------------------------------------------


def _rounding_histogram():
    """0.3 + 0.6 + 0.1 rounds to just above one, then an empty bucket."""
    return distributions.HistogramDistribution(
        np.arange(5.0), [[0.3, 0.6, 0.1, 0.0]]
    )


def test_a_cumulative_sum_rounding_above_one_stays_a_probability():
    dist = _rounding_histogram()
    assert np.cumsum(dist.probabilities)[-1] > 1.0  # the rounding at issue
    cdf = dist.cdf(dist.bins)
    assert cdf.max() == 1.0 and (np.diff(cdf) >= 0).all()
    assert dist.pit(np.array([3.5]))[0] == 1.0
    np.testing.assert_allclose(cdf, [[0.0, 0.3, 0.9, 1.0, 1.0]])


def test_histogramize_on_its_own_edges_survives_rounding():
    dist = _rounding_histogram()
    masses = dist.histogramize(dist.bins).masses
    assert (masses >= 0).all()
    np.testing.assert_allclose(masses, dist.probabilities)
    # Random rows with an empty last bucket round about a quarter of the time.
    rng = np.random.default_rng(0)
    rows = rng.random((200, 30)) ** 3
    rows[:, -1] = 0.0
    dist = distributions.HistogramDistribution(np.linspace(0, 1, 31), rows)
    np.testing.assert_allclose(
        dist.histogramize(dist.bins).masses, dist.probabilities, atol=1e-15
    )
    shifted = rng.random((200, 20)) ** 3
    shifted[:, 15:] = 0.0
    other = distributions.HistogramDistribution(
        np.linspace(0.05, 1.5, 21), shifted
    )
    mixture = distributions.MixtureDistribution.equal([dist, other])
    union = mixture.to_histogram()
    np.testing.assert_allclose(union.masses.sum(axis=1), 1.0, atol=1e-12)


def test_a_mixture_of_rounding_histograms_has_quantiles_and_a_mode():
    dist = _rounding_histogram()
    mixture = distributions.MixtureDistribution.equal([dist, dist])
    np.testing.assert_allclose(mixture.median(), dist.median())
    np.testing.assert_allclose(mixture.mode(), dist.mode())
    np.testing.assert_allclose(
        mixture.to_histogram().probabilities[:, :4], dist.probabilities
    )
    assert mixture.rvs(10, random_state=0).shape == (1, 10)


# -- the last edge -----------------------------------------------------------


def test_the_last_edge_belongs_to_the_last_bucket():
    """As in np.histogram, so a value on the last edge has a density."""
    dist = distributions.HistogramDistribution([0.0, 1.0, 3.0], [[1.0, 1.0]])
    np.testing.assert_array_equal(
        dist.pdf([0.0, 1.0, 3.0, np.nextafter(3.0, 4.0)]),
        [[0.5, 0.25, 0.25, 0.0]],
    )
    # Behind a trailing zero-width bucket, the last bucket with a width.
    padded = distributions.HistogramDistribution(
        [0.0, 1.0, 3.0, 3.0], [[1.0, 1.0, 0.0]]
    )
    np.testing.assert_array_equal(padded.pdf([3.0]), [[0.25]])


def test_the_outermost_quantiles_belong_to_their_segments():
    """And the ends of the tails, one spacing beyond them, to the tails."""
    dist = distributions.QuantileDistribution([0.1, 0.5, 0.9], [[0, 1, 3]])
    np.testing.assert_allclose(
        dist.pdf([-1.5, -1.0, 0.0, 3.0, 5.0, 5.5]),
        [[0.0, 0.1, 0.4, 0.2, 0.05, 0.0]],
    )


def test_concatenating_mixtures_with_other_weights_raises(mixture):
    other = distributions.MixtureDistribution(mixture.components, [0.5, 0.5])
    with pytest.raises(ValueError, match="share their weights"):
        distributions.concatenate([mixture, other])


@pytest.mark.parametrize("reverse", [False, True])
def test_concatenating_mixtures_of_other_sizes_raises(mixture, reverse):
    three = distributions.MixtureDistribution.equal(
        [*mixture.components, mixture.components[0]]
    )
    parts = [three, mixture] if reverse else [mixture, three]
    with pytest.raises(ValueError, match="number of components: [23] != "):
        distributions.concatenate(parts)


# -- moments far from zero ---------------------------------------------------


def _narrow_gaussians(offset):
    """A histogram, quantiles and a mixture of sigma 0.01 at ``offset``."""
    edges = offset + np.linspace(-0.05, 0.05, 101)
    centres = np.linspace(-0.0495, 0.0495, 100)
    masses = np.exp(-0.5 * (centres / 0.01) ** 2)[None]
    histogram = distributions.HistogramDistribution(edges, masses)
    shifted = distributions.HistogramDistribution(edges + 0.01, masses)
    quantiles = distributions.QuantileDistribution(
        [0.1, 0.5, 0.9], [[offset - 0.0128, offset, offset + 0.0128]]
    )
    mixture = distributions.MixtureDistribution.equal([histogram, shifted])
    return histogram, quantiles, mixture


@pytest.mark.parametrize("offset", [1e6, 1e8])
def test_variance_does_not_cancel_far_from_zero(offset):
    for far, near in zip(
        _narrow_gaussians(offset), _narrow_gaussians(0.0), strict=True
    ):
        assert near.std()[0] > 0.008
        np.testing.assert_allclose(far.var(), near.var(), rtol=1e-4)


def test_a_quantile_distribution_of_no_rows_has_no_densities():
    dist = distributions.QuantileDistribution(
        [0.25, 0.5, 0.75], np.zeros((0, 3))
    )
    assert dist.pdf([0.0, 1.0]).shape == (0, 2)


# -- heterogeneous and nested mixtures (742-2) -------------------------------


def _heterogeneous_mixture():
    hist = distributions.HistogramDistribution(
        [0.0, 1.0, 3.0],
        [[0.2, 0.8], [0.7, 0.3], [0.5, 0.5]],
        ancil={"id": np.array([10, 20, 30])},
    )
    quant = distributions.QuantileDistribution(
        [0.2, 0.5, 0.8],
        [[-1.0, 0.5, 2.0], [0.0, 1.2, 4.0], [-0.5, 0.0, 0.5]],
    )
    weights = np.array([0.35, 0.65])
    mix = distributions.MixtureDistribution(
        (hist, quant), weights, ancil={"id": np.array([10, 20, 30])}
    )
    return hist, quant, weights, mix


def test_heterogeneous_mixture_cdf_pdf_ppf_and_moments():
    hist, quant, weights, mix = _heterogeneous_mixture()
    grid = np.linspace(-2.5, 6.0, 171)

    expected_cdf = weights[0] * hist.cdf(grid) + weights[1] * quant.cdf(grid)
    expected_pdf = weights[0] * hist.pdf(grid) + weights[1] * quant.pdf(grid)
    np.testing.assert_allclose(
        mix.cdf(grid), expected_cdf, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        mix.pdf(grid), expected_pdf, rtol=1e-12, atol=1e-12
    )

    interior = np.array([-0.5, 0.25, 0.75, 1.5, 2.5])
    cdfs = mix.cdf(interior)
    for row in range(len(mix)):
        strictly_inside = (cdfs[row] > 0.0) & (cdfs[row] < 1.0)
        recovered = mix[row].ppf(cdfs[row, strictly_inside])[0]
        np.testing.assert_allclose(
            recovered, interior[strictly_inside], rtol=1e-12, atol=1e-12
        )
    np.testing.assert_allclose(
        mix.ppf([0.5])[:, 0], mix.median(), rtol=0, atol=0
    )
    np.testing.assert_allclose(
        mix.interval(0.5), mix.ppf([0.25, 0.75]), rtol=0, atol=0
    )
    # Endpoints match outer support of component union.
    _, q_knots = distributions._knots(quant.quants, quant.locs)
    expected_ends = np.column_stack(
        [
            np.minimum(hist.bins[0], q_knots[:, 0]),
            np.maximum(hist.bins[-1], q_knots[:, -1]),
        ]
    )
    np.testing.assert_allclose(
        mix.ppf([0.0, 1.0]), expected_ends, rtol=1e-12, atol=1e-12
    )

    h_mean, q_mean = hist.mean(), quant.mean()
    expected_mean = weights[0] * h_mean + weights[1] * q_mean
    expected_var = weights[0] * (
        hist.var() + (h_mean - expected_mean) ** 2
    ) + weights[1] * (quant.var() + (q_mean - expected_mean) ** 2)
    np.testing.assert_allclose(
        mix.mean(), expected_mean, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(mix.var(), expected_var, rtol=1e-12, atol=1e-12)


def test_heterogeneous_mixture_variance_far_from_zero():
    offset = 1e8
    edges = offset + np.linspace(-0.05, 0.05, 101)
    centres = np.linspace(-0.0495, 0.0495, 100)
    masses = np.exp(-0.5 * (centres / 0.01) ** 2)[None]
    near_h = distributions.HistogramDistribution(edges - offset, masses)
    far_h = distributions.HistogramDistribution(edges, masses)
    near_q = distributions.QuantileDistribution(
        [0.1, 0.5, 0.9], [[-0.0128, 0.0, 0.0128]]
    )
    far_q = distributions.QuantileDistribution(
        [0.1, 0.5, 0.9], [[offset - 0.0128, offset, offset + 0.0128]]
    )
    near_mix = distributions.MixtureDistribution.equal([near_h, near_q])
    far_mix = distributions.MixtureDistribution.equal([far_h, far_q])
    np.testing.assert_allclose(far_mix.var(), near_mix.var(), rtol=1e-4)


def test_heterogeneous_mixture_mode_finds_overlap_peak():
    # Histogram has density 0.6 on [0, 1] and 0.4/3 on [1, 4]; quantile has
    # 0.4 on [0.5, 1.5], 0.4/1.5 on [1.5, 3.0], and tails 0.1 on [-0.5, 0.5]
    # and 0.1/1.5 on [3.0, 4.5]. Equal mixture peaks on [0.5, 1.0] (center
    # 0.75) with density 0.5 * (0.6 + 0.4) = 0.50, while component modes are
    # 0.5 and 1.0.
    quant = distributions.QuantileDistribution(
        [0.1, 0.5, 0.9], [[0.5, 1.5, 3.0]]
    )
    hist_shifted = distributions.HistogramDistribution(
        [0.0, 1.0, 4.0], [[0.6, 0.4]]
    )
    mix_shifted = distributions.MixtureDistribution.equal([hist_shifted, quant])
    assert hist_shifted.mode()[0] == pytest.approx(0.5)
    assert quant.mode()[0] == pytest.approx(1.0)
    np.testing.assert_allclose(mix_shifted.mode(), [0.75], atol=1e-12)


def test_heterogeneous_mixture_crps_matches_quad_and_point_mass_oracles():
    scipy_integrate = pytest.importorskip("scipy.integrate")
    hist, quant, weights, mix = _heterogeneous_mixture()
    y = np.array([0.3, 2.2, -0.2])
    actual = mix.crps(y)
    for row in range(len(mix)):
        q_row = quant[row]
        levels, q_knots = distributions._knots(q_row.quants, q_row.locs)
        pts = np.unique(np.concatenate([hist.bins, q_knots[0], [y[row]]]))

        def integrand(x, r=row, target=y[row]):
            cdf_val = float(mix[r].cdf([x])[0, 0])
            indicator = 1.0 if x >= target else 0.0
            return (cdf_val - indicator) ** 2

        expected, _ = scipy_integrate.quad(
            integrand,
            pts[0],
            pts[-1],
            points=pts[1:-1],
            epsabs=1e-12,
            epsrel=1e-11,
            limit=200,
        )
        np.testing.assert_allclose(
            actual[row], expected, rtol=1e-10, atol=1e-10
        )

    # Atom-bearing mixture: histogram atom at 0.0 + tied-quantile atom at 1.0.
    hist_atom = distributions.HistogramDistribution(
        [-1.0, 0.0, 0.0, 2.0], [[0.2, 0.5, 0.3]]
    )
    quant_atom = distributions.QuantileDistribution(
        [0.2, 0.5, 0.8], [[0.0, 1.0, 1.0]]
    )
    mix_atom = distributions.MixtureDistribution(
        (hist_atom, quant_atom), [0.4, 0.6]
    )
    targets = np.array([-0.3, 0.0, 1.0, 1.5])
    _, q_knots = distributions._knots(quant_atom.quants, quant_atom.locs)
    for target in targets:
        pts = np.unique(np.concatenate([hist_atom.bins, q_knots[0], [target]]))

        def atom_integrand(x, t=target):
            cdf_val = float(mix_atom.cdf([x])[0, 0])
            indicator = 1.0 if x >= t else 0.0
            return (cdf_val - indicator) ** 2

        expected, _ = scipy_integrate.quad(
            atom_integrand,
            pts[0],
            pts[-1],
            points=pts[1:-1],
            epsabs=1e-12,
            epsrel=1e-11,
            limit=200,
        )
        np.testing.assert_allclose(
            mix_atom.crps([target])[0], expected, rtol=1e-10, atol=1e-10
        )

    # Pure point-mass mixture: w at a, (1 - w) at b -> closed form.
    # For y in [a, b]: w*(y - a) + (1 - w)*(b - y) - w*(1 - w)*(b - a).
    # Identical point masses at c: |y - c|.
    p_hist = distributions.HistogramDistribution([1.0, 1.0], [[1.0]])
    p_quant = distributions.QuantileDistribution([0.25, 0.75], [[1.0, 1.0]])
    same_pt = distributions.MixtureDistribution((p_hist, p_quant), [0.3, 0.7])
    for target in (-1.5, 1.0, 4.2):
        np.testing.assert_allclose(
            same_pt.crps([target]), [abs(target - 1.0)], rtol=1e-12, atol=1e-12
        )
    p_quant_b = distributions.QuantileDistribution([0.25, 0.75], [[3.0, 3.0]])
    two_pt = distributions.MixtureDistribution(
        (p_hist, p_quant_b), [0.25, 0.75]
    )
    # y = 2.0 in [1, 3]: 0.25*1 + 0.75*1 - 0.25*0.75*2 = 1.0 - 0.375 = 0.625.
    np.testing.assert_allclose(
        two_pt.crps([2.0]), [0.625], rtol=1e-12, atol=1e-12
    )


def test_heterogeneous_mixture_on_grid_histogramize_and_shared_bin_errors():
    hist_atom = distributions.HistogramDistribution(
        [-1.0, 0.0, 0.0, 2.0], [[0.2, 0.5, 0.3]]
    )
    quant_atom = distributions.QuantileDistribution(
        [0.2, 0.5, 0.8], [[0.0, 1.0, 1.0]]
    )
    weights = np.array([0.4, 0.6])
    mix = distributions.MixtureDistribution((hist_atom, quant_atom), weights)

    grid = lazy.Grid.linear(-1.0, 2.0, 12, normalization="histogram")
    expected_dens = weights[0] * hist_atom._bin_densities(grid) + weights[
        1
    ] * quant_atom._bin_densities(grid)
    np.testing.assert_allclose(
        mix.on_grid(grid), grid.normalize(expected_dens), rtol=1e-12, atol=1e-12
    )

    edges = np.array([-1.0, 0.0, 0.0, 1.0, 1.0, 2.0])
    expected_masses = (
        weights[0] * hist_atom.histogramize(edges).masses
        + weights[1] * quant_atom.histogramize(edges).masses
    )
    np.testing.assert_allclose(
        mix.histogramize(edges).masses, expected_masses, rtol=1e-12, atol=1e-12
    )

    with pytest.raises(TypeError, match=r"histogramize\(bins\)"):
        _ = mix.bins
    with pytest.raises(TypeError, match=r"histogramize\(bins\)"):
        mix.to_histogram()
    with pytest.raises(TypeError, match=r"histogramize\(bins\)"):
        mix.to_qp()


def test_nested_mixtures_flatten_weights_and_match_flat_mixture():
    h1 = distributions.HistogramDistribution([0.0, 1.0, 2.0], [[0.3, 0.7]])
    h2 = distributions.HistogramDistribution([0.5, 1.5, 2.5], [[0.8, 0.2]])
    q1 = distributions.QuantileDistribution([0.2, 0.5, 0.8], [[-0.2, 0.9, 1.8]])

    inner_h = distributions.MixtureDistribution(
        (h1, h2), [0.25, 0.75], ancil={"tag": np.array(["inner"])}
    )
    outer_h = distributions.MixtureDistribution(
        (inner_h, h1), [0.4, 0.6], ancil={"tag": np.array(["outer"])}
    )
    assert outer_h.ancil is not None
    np.testing.assert_array_equal(outer_h.ancil["tag"], ["outer"])
    flat_h = distributions.MixtureDistribution((h1, h2, h1), [0.1, 0.3, 0.6])
    assert all(
        not isinstance(c, distributions.MixtureDistribution)
        for c in outer_h.components
    )
    np.testing.assert_allclose(outer_h.weights, flat_h.weights, rtol=1e-15)
    np.testing.assert_array_equal(outer_h.bins, flat_h.bins)
    np.testing.assert_allclose(
        outer_h.to_histogram().masses, flat_h.to_histogram().masses, atol=1e-15
    )

    level2 = distributions.MixtureDistribution((inner_h, q1), [0.5, 0.5])
    level3 = distributions.MixtureDistribution.equal([level2, h2])
    flat_3 = distributions.MixtureDistribution(
        (h1, h2, q1, h2), [0.0625, 0.1875, 0.25, 0.5]
    )
    assert len(level3.components) == 4
    assert all(
        not isinstance(c, distributions.MixtureDistribution)
        for c in level3.components
    )
    np.testing.assert_allclose(level3.weights, flat_3.weights, rtol=1e-15)
    xs = np.linspace(-0.5, 2.6, 51)
    np.testing.assert_allclose(level3.cdf(xs), flat_3.cdf(xs), rtol=1e-12)
    np.testing.assert_allclose(level3.pdf(xs), flat_3.pdf(xs), rtol=1e-12)
    np.testing.assert_allclose(
        level3.ppf([0.1, 0.5, 0.9]), flat_3.ppf([0.1, 0.5, 0.9]), rtol=1e-12
    )
    np.testing.assert_allclose(level3.mean(), flat_3.mean(), rtol=1e-12)
    np.testing.assert_allclose(level3.var(), flat_3.var(), rtol=1e-12)
    np.testing.assert_allclose(level3.mode(), flat_3.mode(), rtol=1e-12)
    np.testing.assert_allclose(
        level3.crps([0.8]), flat_3.crps([0.8]), rtol=1e-12
    )


def test_heterogeneous_mixture_slicing_concat_empty_and_block_parity(
    monkeypatch,
):
    _, _, _, mix = _heterogeneous_mixture()
    levels = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    y = np.array([0.1, 1.3, 0.2])

    # Slicing and concatenate preserve every output.
    rebuilt = distributions.concatenate([mix[:2], mix[2:]])
    np.testing.assert_array_equal(rebuilt.ppf(levels), mix.ppf(levels))
    np.testing.assert_array_equal(rebuilt.mean(), mix.mean())
    np.testing.assert_array_equal(rebuilt.var(), mix.var())
    np.testing.assert_array_equal(rebuilt.mode(), mix.mode())
    np.testing.assert_array_equal(rebuilt.crps(y), mix.crps(y))
    np.testing.assert_array_equal(rebuilt.ancil["id"], mix.ancil["id"])
    np.testing.assert_array_equal(mix[1].ppf(levels), mix.ppf(levels)[1:2])
    np.testing.assert_array_equal(mix[1].mode(), mix.mode()[1:2])
    np.testing.assert_array_equal(mix[1].crps(y[1:2]), mix.crps(y)[1:2])

    # Block-boundary parity.
    single_ppf = mix.ppf(levels)
    single_mode = mix.mode()
    single_crps = mix.crps(y)
    monkeypatch.setattr(distributions, "_MIXTURE_BLOCK_BYTES", 1)
    np.testing.assert_array_equal(mix.ppf(levels), single_ppf)
    np.testing.assert_array_equal(mix.mode(), single_mode)
    np.testing.assert_array_equal(mix.crps(y), single_crps)

    # Empty heterogeneous mixture.
    empty = mix[:0]
    assert len(empty) == 0
    assert empty.ppf(levels).shape == (0, levels.size)
    assert empty.mode().shape == (0,)
    assert empty.crps(np.empty(0)).shape == (0,)
    assert empty.mean().shape == (0,)
    assert empty.var().shape == (0,)
    assert empty.cdf([0.0, 1.0]).shape == (0, 2)


def test_single_component_quantile_mixture_preserves_component_mode():
    quant = distributions.QuantileDistribution(
        [0.25, 0.5, 0.75], [[0.0, 1.0, 2.0]]
    )
    single = distributions.MixtureDistribution((quant,), [1.0])
    np.testing.assert_array_equal(single.mode(), quant.mode())
    assert single.mode()[0] == pytest.approx(0.5)


def test_heterogeneous_mixture_rvs_inverts_row_cdfs():
    _, _, _, mix = _heterogeneous_mixture()
    size = 12
    draws = mix.rvs(size, random_state=17)
    assert draws.shape == (len(mix), size)
    expected_u = np.random.default_rng(17).uniform(size=(len(mix), size))
    for row in range(len(mix)):
        np.testing.assert_allclose(
            mix[row].cdf(draws[row])[0],
            expected_u[row],
            rtol=1e-12,
            atol=1e-12,
        )


def test_pmf_reports_atoms_for_histogram_quantile_and_mixture():
    hist = distributions.HistogramDistribution(
        [0.0, 1.0, 1.0, 3.0], [[0.2, 0.5, 0.3], [0.4, 0.0, 0.6]]
    )
    quant = distributions.QuantileDistribution(
        [0.0, 0.2, 0.6, 1.0], [[0.0, 1.0, 1.0, 3.0], [0.0, 1.0, 2.0, 3.0]]
    )
    mix = distributions.MixtureDistribution((hist, quant), [0.4, 0.6])
    probe = np.array([0.5, 1.0, 2.0])

    np.testing.assert_allclose(
        hist.pmf(probe), [[0.0, 0.5, 0.0], [0.0, 0.0, 0.0]], atol=1e-15
    )
    # pdf(1.0) reflects the right-open continuous bucket [1, 3], not the atom.
    np.testing.assert_allclose(hist.pdf([1.0]), [[0.15], [0.3]], atol=1e-15)
    np.testing.assert_allclose(
        quant.pmf(probe), [[0.0, 0.4, 0.0], [0.0, 0.0, 0.0]], atol=1e-15
    )
    np.testing.assert_allclose(quant.pdf([1.0]), [[0.2], [0.4]], atol=1e-15)
    np.testing.assert_allclose(
        mix.pmf(probe), [[0.0, 0.44, 0.0], [0.0, 0.0, 0.0]], atol=1e-15
    )
    np.testing.assert_allclose(mix.pdf([1.0]), [[0.18], [0.36]], atol=1e-15)

    pure_atom_h = distributions.HistogramDistribution([1.0, 1.0], [[1.0]])
    pure_atom_q = distributions.QuantileDistribution(
        [0.0, 0.5, 1.0], [[1.0, 1.0, 1.0]]
    )
    assert pure_atom_h.pmf([1.0])[0, 0] == 1.0
    assert pure_atom_h.pdf([1.0])[0, 0] == 0.0
    assert pure_atom_q.pmf([1.0])[0, 0] == 1.0
    assert pure_atom_q.pdf([1.0])[0, 0] == 0.0

    atom_free = distributions.HistogramDistribution([0.0, 1.0], [[1.0]])
    np.testing.assert_array_equal(atom_free.pmf(probe), np.zeros((1, 3)))


def test_randomized_pit_uniform_at_atoms_and_exact_without_atoms():
    from scipy import stats  # noqa: PLC0415

    n = 2000
    # Histogram: F(1-) = 0.2, F(1) = 0.7 (atom mass 0.5 at 1.0).
    hist = distributions.HistogramDistribution(
        [0.0, 1.0, 1.0, 3.0], np.tile([[0.2, 0.5, 0.3]], (n, 1))
    )
    y_atom = np.ones(n)
    p_hist = hist.pit(y_atom, random_state=42)
    assert np.all((p_hist >= 0.2) & (p_hist <= 0.7))
    assert stats.kstest(p_hist, "uniform", args=(0.2, 0.5)).pvalue > 0.01

    # Quantile: F(1-) = 0.2, F(1) = 0.6 (atom mass 0.4 at 1.0).
    quant = distributions.QuantileDistribution(
        [0.0, 0.2, 0.6, 1.0], np.tile([[0.0, 1.0, 1.0, 3.0]], (n, 1))
    )
    p_quant = quant.pit(y_atom, random_state=42)
    assert np.all((p_quant >= 0.2) & (p_quant <= 0.6))
    assert stats.kstest(p_quant, "uniform", args=(0.2, 0.4)).pvalue > 0.01

    # Mixture: F(1-) = 0.2, F(1) = 0.64 (atom mass 0.44 at 1.0).
    mix = distributions.MixtureDistribution((hist, quant), [0.4, 0.6])
    p_mix = mix.pit(y_atom, random_state=42)
    assert np.all((p_mix >= 0.2) & (p_mix <= 0.64))
    assert stats.kstest(p_mix, "uniform", args=(0.2, 0.44)).pvalue > 0.01

    # Atom-free rows match exact F(y) identically across seeds.
    y_free = np.full(n, 0.5)
    expected = hist._cdf_rows(y_free)
    for seed in (0, 7, 99):
        np.testing.assert_array_equal(
            hist.pit(y_free, random_state=seed), expected
        )
        np.testing.assert_array_equal(
            quant.pit(y_free, random_state=seed), quant._cdf_rows(y_free)
        )
        np.testing.assert_array_equal(
            mix.pit(y_free, random_state=seed), mix._cdf_rows(y_free)
        )

    # One block vs many blocks sharing a Generator are bit-identical.
    full = hist.pit(y_atom, random_state=123)
    rng = np.random.default_rng(123)
    chunks = [
        hist[start : start + 173].pit(y_atom[start : start + 173], rng)
        for start in range(0, n, 173)
    ]
    np.testing.assert_array_equal(np.concatenate(chunks), full)


def test_mixture_ppf_endpoints_stay_inside_support():
    # 300 random mixtures of 2 to 5 histograms with empty first and last bins
    # (reproducing the #881 setup where weighted CDF rounds below 1).
    rng = np.random.default_rng(0)
    bins = np.linspace(0.0, 3.2, 11)
    for _ in range(300):
        k = int(rng.integers(2, 6))
        comps = []
        for _ in range(k):
            masses = rng.random((1, 10))
            masses[:, 0] = 0.0
            masses[:, -1] = 0.0
            masses[:, -2] = 0.0
            comps.append(distributions.HistogramDistribution(bins, masses))
        weights = rng.random(k)
        weights /= weights.sum()
        mix = distributions.MixtureDistribution(tuple(comps), weights)
        lo_expected = min(c._support()[0][0] for c in comps)
        hi_expected = max(c._support()[1][0] for c in comps)
        ends = mix.ppf([0.0, 1.0])
        assert ends[0, 0] == lo_expected
        assert ends[0, 1] == hi_expected
        assert ends[0, 1] < bins[-1]

    # Separate bins and nested mixtures.
    h1 = distributions.HistogramDistribution(
        [0.0, 1.0, 2.0, 5.0], [[0.0, 1.0, 0.0]]
    )
    h2 = distributions.HistogramDistribution(
        [-2.0, 1.5, 3.0, 8.0], [[0.0, 1.0, 0.0]]
    )
    h3 = distributions.HistogramDistribution([1.0, 2.5, 4.0], [[0.0, 1.0]])
    nested = distributions.MixtureDistribution(
        (h1, distributions.MixtureDistribution((h2, h3), [0.5, 0.5])),
        [0.3, 0.7],
    )
    np.testing.assert_array_equal(nested.ppf([0.0, 1.0]), [[1.0, 4.0]])

    # Mixed histogram + quantile mixture.
    q = distributions.QuantileDistribution([0.0, 0.5, 1.0], [[1.2, 2.0, 3.5]])
    mixed = distributions.MixtureDistribution((h1, q), [0.4, 0.6])
    np.testing.assert_array_equal(mixed.ppf([0.0, 1.0]), [[1.0, 3.5]])

    # Weight-0 component with wider bounds does not widen support.
    wide_zero = distributions.HistogramDistribution(
        [-100.0, 0.0, 100.0], [[0.5, 0.5]]
    )
    weighted = distributions.MixtureDistribution((h1, wide_zero), [1.0, 0.0])
    np.testing.assert_array_equal(weighted.ppf([0.0, 1.0]), [[1.0, 2.0]])


def test_mixture_with_one_atom_component_randomizes_pit():
    with_atom = distributions.HistogramDistribution(
        [0.0, 1.0, 1.0, 2.0], [[0.2, 0.5, 0.3]]
    )
    atom_free = distributions.HistogramDistribution([0.0, 2.0], [[1.0]])
    mix = distributions.MixtureDistribution((with_atom, atom_free), [0.4, 0.6])
    y = np.array([1.0])
    p0 = mix.pit(y, random_state=0)
    p1 = mix.pit(y, random_state=7)
    # F(1-) = 0.4 * 0.2 + 0.6 * 0.5 = 0.38; F(1) = 0.58.
    expected0 = 0.38 + np.random.default_rng(0).uniform() * 0.20
    expected1 = 0.38 + np.random.default_rng(7).uniform() * 0.20
    np.testing.assert_allclose(p0, [expected0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(p1, [expected1], rtol=0, atol=1e-15)
    assert p0[0] != p1[0]


def _row_union_oracle(mix, row):
    """Independent single-row histogram oracle via ``histogramize``."""
    row_knots = []
    row_atoms = []
    for weight, comp in zip(mix.weights, mix.components, strict=True):
        if weight <= 0.0:
            continue
        if isinstance(comp, distributions.HistogramDistribution):
            row_knots.append(comp.bins)
            atoms = comp.bins[:-1][np.diff(comp.bins) == 0]
            if atoms.size:
                row_atoms.append(atoms)
        else:
            _, q_knots = distributions._knots(
                comp.quants, comp.locs[row : row + 1]
            )
            knots = q_knots[0]
            row_knots.append(knots)
            atoms = knots[:-1][np.diff(knots) == 0]
            if atoms.size:
                row_atoms.append(atoms)
    edges = np.unique(np.concatenate(row_knots))
    if row_atoms:
        atoms_u = np.unique(np.concatenate(row_atoms))
        row_bins = np.sort(np.concatenate([edges, atoms_u]))
    else:
        row_bins = edges
    return mix[row : row + 1].histogramize(row_bins)


def _assert_matches_row_oracle(mix, y, levels):
    """Checks ppf, mode, crps, and _integral_sq against the row oracle."""
    # _mixed_blocks computes interval masses as density * width directly; the
    # oracle subtracts CDF sums (error O(K * eps), <= 1e-12 for K <= 60).
    exp_ppf = np.vstack(
        [_row_union_oracle(mix, r).ppf(levels) for r in range(len(mix))]
    )
    exp_mode = np.array(
        [_row_union_oracle(mix, r).mode()[0] for r in range(len(mix))]
    )
    exp_crps = np.array(
        [
            _row_union_oracle(mix, r).crps(y[r : r + 1])[0]
            for r in range(len(mix))
        ]
    )
    exp_isq = np.array(
        [_row_union_oracle(mix, r)._integral_sq()[0] for r in range(len(mix))]
    )
    np.testing.assert_allclose(mix.ppf(levels), exp_ppf, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mix.mode(), exp_mode, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mix.crps(y), exp_crps, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        mix._integral_sq(), exp_isq, rtol=1e-11, atol=1e-12
    )


def test_mixed_blocks_match_row_oracle_across_edge_cases(monkeypatch):
    rng = np.random.default_rng(889)
    levels = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    y = np.array([0.0, 1.0, 2.5, 5.0, -0.5, 1.5])

    # Atoms (hist zero-width + quantile tie), gaps, tied knots, empty row.
    h1 = distributions.HistogramDistribution(
        [0.0, 1.0, 1.0, 2.0, 3.0, 4.0],
        np.array(
            [
                [0.2, 0.3, 0.0, 0.4, 0.1],
                [0.0, 0.5, 0.0, 0.0, 0.5],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.3, 0.0, 0.2, 0.2, 0.3],
                [0.1, 0.2, 0.3, 0.0, 0.4],
                [0.4, 0.0, 0.3, 0.3, 0.0],
            ]
        ),
    )
    h2 = distributions.HistogramDistribution(
        [1.0, 1.0, 2.0, 5.0],
        rng.uniform(0.1, 1.0, size=(6, 3)),
    )
    q1 = distributions.QuantileDistribution(
        [0.1, 0.3, 0.6, 0.9],
        np.array(
            [
                [0.0, 1.0, 1.0, 2.0],
                [1.0, 1.0, 1.0, 1.0],
                [-1.0, 0.0, 2.0, 3.0],
                [0.5, 1.0, 1.5, 4.0],
                [-2.0, 1.0, 1.0, 6.0],
                [0.0, 0.5, 2.0, 2.5],
            ]
        ),
    )
    # Weight-0 quantile + weight-0 atom + nested mixture.
    q_zero = distributions.QuantileDistribution(
        [0.25, 0.75], np.tile([[-50.0, 50.0]], (6, 1))
    )
    h_zero_atom = distributions.HistogramDistribution(
        [100.0, 100.0], np.ones((6, 1))
    )
    nested = distributions.MixtureDistribution(
        (
            distributions.MixtureDistribution((h1, h2), [0.4, 0.6]),
            distributions.MixtureDistribution((q1, q_zero), [1.0, 0.0]),
            h_zero_atom,
        ),
        [0.5, 0.5, 0.0],
    )
    _assert_matches_row_oracle(nested, y, levels)

    # Pure point-mass mixture (coinciding atoms across hist and quantile).
    pure_h = distributions.HistogramDistribution(
        [2.0, 2.0, 5.0, 5.0], np.array([[0.7, 0.0, 0.3], [0.2, 0.0, 0.8]])
    )
    pure_q = distributions.QuantileDistribution(
        [0.25, 0.75], np.array([[2.0, 2.0], [5.0, 5.0]])
    )
    pure_mix = distributions.MixtureDistribution((pure_h, pure_q), [0.4, 0.6])
    _assert_matches_row_oracle(pure_mix, np.array([2.0, 5.0]), levels)

    # Zero-weight quantile component mixed with histograms only.
    hist_only_plus_zero_q = distributions.MixtureDistribution(
        (h1, h2, q_zero), [0.3, 0.7, 0.0]
    )
    _assert_matches_row_oracle(hist_only_plus_zero_q, y, levels)

    # Empty (0-row) mixture.
    empty_mix = nested[:0]
    assert empty_mix.ppf(levels).shape == (0, levels.size)
    assert empty_mix.mode().shape == (0,)
    assert empty_mix.crps(np.empty(0)).shape == (0,)
    assert empty_mix._integral_sq().shape == (0,)

    # Small block budget produces bit-identical results across multiple blocks.
    full_ppf = nested.ppf(levels)
    full_mode = nested.mode()
    full_crps = nested.crps(y)
    full_isq = nested._integral_sq()
    monkeypatch.setattr(distributions, "_MIXTURE_BLOCK_BYTES", 1)
    np.testing.assert_array_equal(nested.ppf(levels), full_ppf)
    np.testing.assert_array_equal(nested.mode(), full_mode)
    np.testing.assert_array_equal(nested.crps(y), full_crps)
    np.testing.assert_array_equal(nested._integral_sq(), full_isq)


def test_histogram_only_mixture_is_bit_identical_to_histogram_blocks():
    rng = np.random.default_rng(889)
    h1 = distributions.HistogramDistribution(
        np.linspace(0.0, 4.0, 9), rng.gamma(1.0, size=(12, 8))
    )
    h2 = distributions.HistogramDistribution(
        np.array([-1.0, 0.5, 2.0, 2.0, 5.0]), rng.gamma(1.0, size=(12, 4))
    )
    mix = distributions.MixtureDistribution((h1, h2), [0.35, 0.65])
    levels = np.array([0.0, 0.16, 0.5, 0.84, 1.0])
    y = rng.normal(2.0, 1.0, size=12)

    low, high = mix._support()
    exp_ppf = np.concatenate(
        [
            block._ppf_rows(np.broadcast_to(levels, (block.npdf, levels.size)))
            for _, block in mix._histogram_blocks()
        ]
    )
    exp_ppf = np.clip(exp_ppf, low[:, None], high[:, None])
    exp_ppf = np.where(levels <= 0.0, low[:, None], exp_ppf)
    exp_ppf = np.where(levels >= 1.0, high[:, None], exp_ppf)
    exp_mode = np.concatenate(
        [block.mode() for _, block in mix._histogram_blocks()]
    )
    exp_crps = np.concatenate(
        [block._crps_rows(y[rows]) for rows, block in mix._histogram_blocks()]
    )
    exp_isq = np.concatenate(
        [block._integral_sq() for _, block in mix._histogram_blocks()]
    )
    np.testing.assert_array_equal(mix.ppf(levels), exp_ppf)
    np.testing.assert_array_equal(mix.mode(), exp_mode)
    np.testing.assert_array_equal(mix.crps(y), exp_crps)
    np.testing.assert_array_equal(mix._integral_sq(), exp_isq)


def _bisect_cdf_median(
    mix: distributions.MixtureDistribution, row: int
) -> float:
    """Direct bisection for the lowest x where mix[row].cdf(x) >= 0.5."""
    row_mix = mix[row : row + 1]
    low, high = row_mix._support()
    lo, hi = float(low[0]), float(high[0])
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if row_mix.cdf([mid])[0, 0] >= 0.5:
            hi = mid
        else:
            lo = mid
    return hi


def _make_separate_group_mixture(
    rng: np.random.Generator,
    n_rows: int,
    left_kinds: tuple[str, ...],
    right_kinds: tuple[str, ...],
) -> distributions.MixtureDistribution:
    """Equal-weight mixture with left support in [0, 1] and right in [5, 6]."""

    def _component(kind: str, offset: float) -> distributions.Distribution:
        if kind == "hist":
            n_bins = int(rng.integers(5, 16))
            edges = np.linspace(offset, offset + 1.0, n_bins + 1)
            masses = rng.gamma(1.0, size=(n_rows, n_bins))
            return distributions.HistogramDistribution(edges, masses)
        n_q = int(rng.integers(4, 14))
        quants = np.linspace(0.0, 1.0, n_q)
        locs = offset + np.sort(
            rng.uniform(0.0, 1.0, size=(n_rows, n_q)), axis=1
        )
        return distributions.QuantileDistribution(quants, locs)

    components = [_component(k, 0.0) for k in left_kinds] + [
        _component(k, 5.0) for k in right_kinds
    ]
    return distributions.MixtureDistribution.equal(components)


def test_mixture_ppf_lands_left_of_zero_density_gap():
    e = np.linspace(0.0, 1.0, 8)
    m = distributions.MixtureDistribution.equal(
        [
            distributions.HistogramDistribution(e, np.ones((1, 7))),
            distributions.QuantileDistribution(e, 5.0 + e[None]),
        ]
    )
    np.testing.assert_allclose(m.median(), [1.0], rtol=0.0, atol=0.0)

    rng = np.random.default_rng(896)
    configs = [
        (("hist",), ("quant",)),
        (("quant", "quant"), ("quant", "quant")),
        (("hist", "quant"), ("hist", "quant")),
        (("hist", "quant", "hist"), ("quant", "hist", "quant")),
    ]
    for left_kinds, right_kinds in configs:
        for _ in range(20):
            mix = _make_separate_group_mixture(rng, 5, left_kinds, right_kinds)
            medians = mix.median()
            assert (medians < 5.0).all()
            expected = np.array(
                [_bisect_cdf_median(mix, r) for r in range(mix.npdf)]
            )
            np.testing.assert_allclose(medians, expected, rtol=0.0, atol=1e-12)


def test_mixture_mode_skips_rounding_slivers():
    a = 0.7
    a_lo = float(np.nextafter(a, 0.0))
    a_hi = float(np.nextafter(a, 1.0))

    # Histogram + histogram, both edge orderings around 0.7.
    for edge in (a_lo, a_hi):
        comp_a = distributions.HistogramDistribution(
            [0.0, a, 3.0], [[1.0, 0.0]]
        )
        comp_b = distributions.HistogramDistribution(
            [0.0, edge, 2.0], [[0.0, 1.0]]
        )
        mix = distributions.MixtureDistribution((comp_a, comp_b), [0.5, 0.5])
        np.testing.assert_allclose(mix.mode(), [0.35], rtol=1e-12, atol=0.0)

    # Quantile + quantile 1-ULP sliver.
    q_a = distributions.QuantileDistribution([0.0, 1.0], [[0.0, a]])
    q_b = distributions.QuantileDistribution([0.0, 1.0], [[a_lo, 2.0]])
    qq_mix = distributions.MixtureDistribution((q_a, q_b), [0.5, 0.5])
    np.testing.assert_allclose(qq_mix.mode(), [0.35], rtol=1e-12, atol=0.0)

    # Histogram + quantile 1-ULP sliver.
    h_a = distributions.HistogramDistribution([0.0, a, 3.0], [[1.0, 0.0]])
    hq_mix = distributions.MixtureDistribution((h_a, q_b), [0.5, 0.5])
    np.testing.assert_allclose(hq_mix.mode(), [0.35], rtol=1e-12, atol=0.0)

    # Multi-ULP jitter near zero from permuted-row mean/std borders.
    rng = np.random.default_rng(88101)
    y = rng.normal(size=200)
    for n_bins in (30, 1000):
        borders = np.linspace(-3.0, 3.0, n_bins + 1)
        typical_w = 6.0 / n_bins
        for _ in range(15):
            members = []
            for _ in range(4):
                perm = rng.permutation(y)
                edges = perm.mean() + perm.std() * borders
                centres = 0.5 * (edges[:-1] + edges[1:])
                probs = np.exp(-0.5 * centres**2) * rng.uniform(
                    0.8, 1.2, size=n_bins
                )
                members.append(
                    distributions.HistogramDistribution(edges, probs[None])
                )
            mix = distributions.MixtureDistribution.equal(members)
            mode_val = float(mix.mode()[0])
            union = mix.bins
            idx = int(np.searchsorted(union, mode_val, side="right") - 1)
            idx = int(np.clip(idx, 0, union.size - 2))
            assert union[idx + 1] - union[idx] > 1e-6 * typical_w


def test_mixture_mode_keeps_narrow_buckets_with_mass():
    a = 0.7
    a_hi = float(np.nextafter(a, 1.0))
    wide_h = distributions.HistogramDistribution([0.0, 3.0], [[1.0]])

    # Genuine 1-ULP histogram bucket with positive mass wins.
    narrow_ulp = distributions.HistogramDistribution(
        [0.0, a, a_hi, 3.0], [[0.35, 0.3, 0.35]]
    )
    mix_ulp = distributions.MixtureDistribution.equal([narrow_ulp, wide_h])
    assert mix_ulp.mode()[0] == a

    # Genuine 1e-9 histogram bucket with positive mass wins.
    narrow_1e9 = distributions.HistogramDistribution(
        [0.0, a, a + 1e-9, 3.0], [[0.35, 0.3, 0.35]]
    )
    mix_1e9 = distributions.MixtureDistribution.equal([narrow_1e9, wide_h])
    np.testing.assert_allclose(
        mix_1e9.mode(), [a + 0.5e-9], rtol=0.0, atol=1e-15
    )

    # Genuine 1-ULP quantile segment wins.
    narrow_q = distributions.QuantileDistribution(
        [0.0, 0.35, 0.65, 1.0], [[0.0, a, a_hi, 3.0]]
    )
    mix_q = distributions.MixtureDistribution.equal([narrow_q, wide_h])
    assert mix_q.mode()[0] == a

    # Empty 1-ULP bucket inside one component must not keep a sliver.
    empty_sliver = distributions.HistogramDistribution(
        [0.0, a, a_hi, 3.0], [[1.0, 0.0, 0.0]]
    )
    shifted = distributions.HistogramDistribution([0.0, a, 2.0], [[0.0, 1.0]])
    mix_empty = distributions.MixtureDistribution.equal([empty_sliver, shifted])
    np.testing.assert_allclose(mix_empty.mode(), [0.35], rtol=1e-12, atol=0.0)


def test_mixture_mode_breaks_equal_density_ties_with_first_interval():
    # Mixed path: density is 0.25 on [-0.9, -0.8] (center -0.85) and later.
    equal_mixed = distributions.MixtureDistribution.equal(
        [
            distributions.HistogramDistribution(
                np.linspace(-3.0, 3.0, 13), np.ones((1, 12))
            ),
            distributions.QuantileDistribution(
                np.linspace(0.0, 1.0, 11), np.linspace(-1.0, 2.0, 11)[None]
            ),
        ]
    )
    np.testing.assert_allclose(
        equal_mixed.mode(), [-0.85], rtol=0.0, atol=1e-15
    )

    # Histogram-only path with 0.3-step float widths.
    equal_hist = distributions.MixtureDistribution.equal(
        [
            distributions.HistogramDistribution(
                np.linspace(0.0, 1.0, 11), np.ones((1, 10))
            ),
            distributions.HistogramDistribution(
                np.linspace(0.0, 1.0, 6), np.ones((1, 5))
            ),
        ]
    )
    np.testing.assert_allclose(equal_hist.mode(), [0.05], rtol=0.0, atol=1e-15)

    # Relative 1e-12 boundary: 1e-13 denser picks first; 1e-10 picks second.
    for delta, expected in ((1e-13, 0.5), (1e-10, 1.5)):
        h1 = distributions.HistogramDistribution(
            [0.0, 1.0, 2.0], [[1.0, 1.0 + delta]]
        )
        h2 = distributions.HistogramDistribution(
            [0.0, 1.0, 2.0], [[1.0, 1.0 + delta]]
        )
        q2 = distributions.QuantileDistribution(
            [0.0, 1.0 / (2.0 + delta), 1.0], [[0.0, 1.0, 2.0]]
        )
        mix_h = distributions.MixtureDistribution.equal([h1, h2])
        mix_m = distributions.MixtureDistribution.equal([h1, q2])
        np.testing.assert_allclose(mix_h.mode(), [expected], atol=1e-15)
        np.testing.assert_allclose(mix_m.mode(), [expected], atol=1e-15)

    # Pure-atom tie with 0.3 (first) vs 0.1 + 0.2 = 0.3 + 5.5e-17 (second)
    # picks the first atom; remaining mass splits across atoms 3.0 and 4.0.
    atom_mix_h_tie = distributions.MixtureDistribution(
        (
            distributions.HistogramDistribution(
                [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
                [[0.6, 0.0, 0.2, 0.0, 0.2, 0.0, 0.0]],
            ),
            distributions.HistogramDistribution(
                [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
                [[0.0, 0.0, 0.4, 0.0, 0.3, 0.0, 0.3]],
            ),
        ),
        [0.5, 0.5],
    )
    assert atom_mix_h_tie.mode()[0] == 1.0
    atom_q = distributions.QuantileDistribution([0.25, 0.75], [[2.0, 2.0]])
    atom_mix_m_tie = distributions.MixtureDistribution(
        (
            distributions.HistogramDistribution(
                [1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
                [[0.6, 0.0, 0.2, 0.0, 0.2]],
            ),
            distributions.HistogramDistribution(
                [3.0, 3.0, 4.0, 4.0],
                [[0.5, 0.0, 0.5]],
            ),
            atom_q,
        ),
        [0.5, 0.3, 0.2],
    )
    assert atom_mix_m_tie.mode()[0] == 1.0


def test_mixture_mode_ignores_zero_weight_component_knots():
    base_h = distributions.HistogramDistribution([0.0, 4.0, 6.0], [[0.8, 0.2]])
    base_q = distributions.QuantileDistribution([0.0, 1.0], [[0.0, 4.0]])
    base_h2 = distributions.HistogramDistribution([0.0, 4.0], [[1.0]])
    zero_q = distributions.QuantileDistribution(
        [0.0, 0.5, 1.0], [[0.0, 1.0, 8.0]]
    )
    zero_h = distributions.HistogramDistribution([0.0, 1.0, 8.0], [[0.5, 0.5]])

    # Mixed active components + weight-0 quantile component.
    mix_mixed = distributions.MixtureDistribution(
        (base_h, base_q, zero_q), [0.5, 0.5, 0.0]
    )
    assert mix_mixed.mode()[0] == 2.0

    # Histogram-only active components + weight-0 histogram component.
    mix_hist = distributions.MixtureDistribution(
        (base_h, base_h2, zero_h), [0.5, 0.5, 0.0]
    )
    assert mix_hist.mode()[0] == 2.0

    # Histogram active components + weight-0 quantile component.
    mix_hist_zero_q = distributions.MixtureDistribution(
        (base_h, base_h2, zero_q), [0.5, 0.5, 0.0]
    )
    assert mix_hist_zero_q.mode()[0] == 2.0

    # Single active component + weight-0 component matches active mode().
    single_q = distributions.QuantileDistribution(
        [0.1, 0.5, 0.9], [[0.0, 1.0, 3.0]]
    )
    np.testing.assert_array_equal(
        distributions.MixtureDistribution(
            (single_q, zero_h), [1.0, 0.0]
        ).mode(),
        single_q.mode(),
    )
    np.testing.assert_array_equal(
        distributions.MixtureDistribution((base_h, zero_q), [1.0, 0.0]).mode(),
        base_h.mode(),
    )


def test_mixture_mode_handles_extreme_scale_and_pure_atoms():
    scale = 1e-310
    h1 = distributions.HistogramDistribution(
        [0.0, scale, 2.0 * scale], [[0.2, 0.8]]
    )
    h2 = distributions.HistogramDistribution(
        [0.0, scale, 2.0 * scale], [[0.2, 0.8]]
    )
    q2 = distributions.QuantileDistribution(
        [0.0, 0.2, 1.0], [[0.0, scale, 2.0 * scale]]
    )
    np.testing.assert_allclose(
        distributions.MixtureDistribution.equal([h1, h2]).mode(),
        [1.5 * scale],
        rtol=1e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        distributions.MixtureDistribution.equal([h1, q2]).mode(),
        [1.5 * scale],
        rtol=1e-12,
        atol=0.0,
    )

    # Pure point-mass mixtures pick the heaviest atom.
    a1 = distributions.HistogramDistribution(
        [1.0, 1.0, 3.0, 3.0], [[0.7, 0.0, 0.3]]
    )
    a2 = distributions.HistogramDistribution(
        [1.0, 1.0, 3.0, 3.0], [[0.1, 0.0, 0.9]]
    )
    aq = distributions.QuantileDistribution([0.25, 0.75], [[3.0, 3.0]])
    assert (
        distributions.MixtureDistribution((a1, a2), [0.25, 0.75]).mode()[0]
        == 3.0
    )
    assert (
        distributions.MixtureDistribution((a1, aq), [0.4, 0.6]).mode()[0] == 3.0
    )


def test_mixed_blocks_heavily_tied_quantiles_match_oracle():
    rng = np.random.default_rng(89603)
    h1 = distributions.HistogramDistribution(
        np.linspace(0.0, 5.0, 11), rng.gamma(1.0, size=(6, 10))
    )
    h2 = distributions.HistogramDistribution(
        np.array([0.0, 1.0, 1.0, 2.5, 5.0]), rng.gamma(1.0, size=(6, 4))
    )
    quants = np.linspace(0.0, 1.0, 15)
    locs1 = (
        np.round(np.sort(rng.uniform(0.0, 5.0, size=(6, 15)), axis=1) * 2.0)
        / 2.0
    )
    locs2 = (
        np.round(np.sort(rng.uniform(0.0, 5.0, size=(6, 15)), axis=1) * 2.0)
        / 2.0
    )
    mix = distributions.MixtureDistribution.equal(
        [
            h1,
            h2,
            distributions.QuantileDistribution(quants, locs1),
            distributions.QuantileDistribution(quants, locs2),
        ]
    )
    levels = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    y = rng.uniform(0.0, 5.0, size=6)
    _assert_matches_row_oracle(mix, y, levels)


def test_mixed_blocks_respect_memory_bound(monkeypatch):
    rng = np.random.default_rng(89604)
    n_rows = 20
    h = distributions.HistogramDistribution(
        np.linspace(0.0, 10.0, 21), rng.gamma(1.0, size=(n_rows, 20))
    )
    q = distributions.QuantileDistribution(
        np.linspace(0.0, 1.0, 11),
        np.sort(rng.uniform(0.0, 10.0, size=(n_rows, 11)), axis=1),
    )
    mix = distributions.MixtureDistribution.equal([h, q])
    levels = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    y = rng.uniform(0.0, 10.0, size=n_rows)

    monkeypatch.setattr(distributions, "_MIXTURE_BLOCK_BYTES", 10**9)
    single_ppf = mix.ppf(levels)
    single_mode = mix.mode()
    single_crps = mix.crps(y)
    single_isq = mix._integral_sq()

    h_other = distributions.HistogramDistribution(
        np.linspace(-1.0, 9.0, 16), rng.gamma(1.0, size=(n_rows, 15))
    )
    hist_mix = distributions.MixtureDistribution.equal([h, h_other])
    single_hist_mode = hist_mix.mode()

    monkeypatch.setattr(distributions, "_MIXTURE_BLOCK_BYTES", 512)
    cdf_slices = [rows for rows, _, _ in mix._mixed_cdf_blocks()]
    dens_slices = [rows for rows, _, _ in mix._mixed_density_blocks()]
    assert len(cdf_slices) > 1
    assert len(dens_slices) > 1
    assert sum(s.stop - s.start for s in cdf_slices) == n_rows
    assert sum(s.stop - s.start for s in dens_slices) == n_rows
    for s_prev, s_next in zip(cdf_slices, cdf_slices[1:], strict=False):
        assert s_prev.stop == s_next.start
    for s_prev, s_next in zip(dens_slices, dens_slices[1:], strict=False):
        assert s_prev.stop == s_next.start
    np.testing.assert_array_equal(mix.ppf(levels), single_ppf)
    np.testing.assert_array_equal(mix.mode(), single_mode)
    np.testing.assert_array_equal(hist_mix.mode(), single_hist_mode)
    np.testing.assert_array_equal(mix.crps(y), single_crps)
    np.testing.assert_allclose(
        mix._integral_sq(), single_isq, rtol=1e-15, atol=0.0
    )


def test_invert_piecewise_cdf_clamps_last_cumulative_to_one():
    edges_1d = np.concatenate([np.linspace(0.0, 1.0, 22), [10.0, 100.0]])
    masses = np.concatenate([np.full(21, 1.0 / 21.0), [0.0, 0.0]])
    h = distributions.HistogramDistribution(edges_1d, masses[None])
    assert np.cumsum(h.probabilities[0])[-1] < np.nextafter(1.0, 0.0)
    level = np.nextafter(1.0, 0.0)
    # Without clamping cum[:, last:] = 1.0, searchsorted clips to the last
    # empty bucket [10.0, 100.0] and returns 10.0 instead of ~1.0 inside [0, 1].
    got_1d = h.ppf([level])[0, 0]
    assert edges_1d[20] < got_1d < 1.0
    np.testing.assert_allclose(got_1d, 1.0, rtol=0.0, atol=1e-15)

    # 2-D per-row edges with cumulative rounding below 1 at last active bucket.
    edges_2d = edges_1d[None, :]
    probs = h.probabilities
    cum = np.cumsum(probs, axis=1)
    cum[0, 20:] = 1.0 - 1e-15
    got_2d = distributions._invert_piecewise_cdf(
        edges_2d, probs, np.array([[level]]), cumulative=cum
    )[0, 0]
    assert edges_1d[20] < got_2d < 1.0
    np.testing.assert_allclose(got_2d, 1.0, rtol=0.0, atol=1e-15)


def test_mixed_blocks_extreme_scales():
    m_small = distributions.MixtureDistribution.equal(
        [
            distributions.QuantileDistribution([0.0, 1.0], [[0.0, 1e-160]]),
            distributions.HistogramDistribution([0.0, 1e-160], [[1.0]]),
        ]
    )
    np.testing.assert_allclose(
        m_small._integral_sq(), [1e160], rtol=1e-12, atol=0.0
    )

    m_large = distributions.MixtureDistribution.equal(
        [
            distributions.QuantileDistribution([0.0, 1.0], [[0.0, 1e160]]),
            distributions.HistogramDistribution([0.0, 1e160], [[1.0]]),
        ]
    )
    np.testing.assert_allclose(
        m_large._integral_sq(), [1e-160], rtol=1e-12, atol=0.0
    )

    m_tiny = distributions.MixtureDistribution.equal(
        [
            distributions.QuantileDistribution([0.0, 1.0], [[0.0, 1e-310]]),
            distributions.HistogramDistribution([0.0, 1e-310], [[1.0]]),
        ]
    )
    np.testing.assert_allclose(m_tiny.median(), [5e-311], rtol=1e-12, atol=0.0)

    m_tiny_interior = distributions.MixtureDistribution.equal(
        [
            distributions.QuantileDistribution([0.0, 1.0], [[0.0, 1e-310]]),
            distributions.HistogramDistribution(
                [0.0, 5e-311, 1e-310], [[0.5, 0.5]]
            ),
        ]
    )
    np.testing.assert_allclose(
        m_tiny_interior.median(), [5e-311], rtol=1e-12, atol=0.0
    )
    assert np.isfinite(m_tiny_interior.crps([5e-311])).all()


# --------------------------------------------------------------------------
# Slice, chunk-concatenation, and undefined-operation matrix
# --------------------------------------------------------------------------

_INVARIANCE_KINDS = (
    "histogram",
    "quantile",
    "mixture_hist",
    "mixture_mixed",
    "categorical_nominal",
    "categorical_ordered",
)

_CONT_KINDS = ("histogram", "quantile", "mixture_hist", "mixture_mixed")
_CAT_KINDS = ("categorical_nominal", "categorical_ordered")
_CONT_EVAL_POINTS = np.array([-1.5, -0.5, 0.0, 0.75, 1.5, 2.5, 4.5])
_CONT_LEVELS = np.array([0.0, 0.15, 0.5, 0.85, 1.0])
_CONT_Y_NO_ATOM = np.array([-0.8, 0.3, 0.9, 1.2, 1.8, 2.2, 0.6, 1.4, 3.1])
_CONT_Y_ATOM = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0])
_HIST_TARGET_BINS = np.array([-0.5, 0.0, 0.0, 1.0, 3.0])
_NOM_CLASSES = np.array(["c", "a", "d", "b"], dtype=object)
_ORD_CLASSES = np.array(["low", "mid", "high", "top"], dtype=object)


def _invariance_distribution(kind):
    n = 9
    ancil = {"row_id": np.arange(n)}
    if kind == "histogram":
        bins = np.array([-1.0, 0.0, 0.0, 1.5, 4.0])
        masses = np.array(
            [
                [0.2, 0.1, 0.5, 0.2],
                [0.1, 0.6, 0.2, 0.1],
                [0.4, 0.0, 0.4, 0.2],
                [0.0, 0.8, 0.1, 0.1],
                [0.25, 0.25, 0.25, 0.25],
                [0.3, 0.1, 0.3, 0.3],
                [0.15, 0.35, 0.2, 0.3],
                [0.5, 0.2, 0.1, 0.2],
                [0.05, 0.15, 0.5, 0.3],
            ],
            dtype=np.float64,
        )
        return distributions.HistogramDistribution(bins, masses, ancil)
    if kind == "quantile":
        quants = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        locs = np.array(
            [
                [-0.5, 0.0, 0.5, 1.2, 2.0],
                [-0.2, 0.0, 0.0, 1.0, 2.5],  # tied atom at 0.0
                [0.0, 0.4, 1.0, 1.7, 2.6],
                [-1.0, -0.2, 0.6, 1.5, 3.0],
                [0.2, 1.0, 1.0, 1.0, 2.2],  # tied atom at 1.0
                [-0.4, 0.1, 0.8, 1.6, 2.8],
                [0.1, 0.5, 0.9, 1.4, 2.1],
                [-0.8, 0.2, 0.7, 1.3, 2.4],
                [-0.3, 0.3, 1.1, 1.9, 3.2],
            ],
            dtype=np.float64,
        )
        return distributions.QuantileDistribution(quants, locs, ancil)
    if kind == "mixture_hist":
        h1 = _invariance_distribution("histogram")
        h2_bins = np.array([-0.5, 0.5, 2.0, 3.5])
        rng = np.random.default_rng(74241)
        h2_masses = rng.uniform(0.1, 1.0, size=(n, 3))
        h2 = distributions.HistogramDistribution(h2_bins, h2_masses)
        h_zero = distributions.HistogramDistribution(
            np.array([-2.0, 5.0]), np.ones((n, 1))
        )
        return distributions.MixtureDistribution(
            (h1, h2, h_zero), [0.35, 0.65, 0.0], ancil
        )
    if kind == "mixture_mixed":
        h = distributions.HistogramDistribution(
            np.array([-1.0, 0.5, 2.5]),
            np.array(
                [
                    [0.3, 0.7],
                    [0.6, 0.4],
                    [0.2, 0.8],
                    [0.5, 0.5],
                    [0.7, 0.3],
                    [0.4, 0.6],
                    [0.25, 0.75],
                    [0.8, 0.2],
                    [0.35, 0.65],
                ]
            ),
        )
        q = _invariance_distribution("quantile")
        h_zero = distributions.HistogramDistribution(
            np.array([-3.0, 6.0]), np.ones((n, 1))
        )
        return distributions.MixtureDistribution(
            (h, q, h_zero), [0.4, 0.6, 0.0], ancil
        )
    probs = np.array(
        [
            [0.5, 0.2, 0.2, 0.1],
            [0.1, 0.6, 0.2, 0.1],
            [0.2, 0.1, 0.5, 0.2],
            [0.1, 0.2, 0.1, 0.6],
            [0.4, 0.3, 0.2, 0.1],
            [0.25, 0.25, 0.25, 0.25],
            [0.05, 0.15, 0.6, 0.2],
            [0.3, 0.4, 0.1, 0.2],
            [0.15, 0.15, 0.2, 0.5],
        ],
        dtype=np.float64,
    )
    if kind == "categorical_nominal":
        return distributions.CategoricalDistribution(
            probs, _NOM_CLASSES, ordered=False, ancil=ancil
        )
    return distributions.CategoricalDistribution(
        probs, _ORD_CLASSES, ordered=True, ancil=ancil
    )


def _continuous_method_outputs(kind, dist, y_pit, y_crps):
    hist_grid = lazy.Grid.linear(-1.0, 3.0, 12, normalization="histogram")
    trap_grid = lazy.Grid.linear(-1.0, 3.0, 12, normalization="trapezoid")
    out = {
        "pdf": dist.pdf(_CONT_EVAL_POINTS),
        "pmf": dist.pmf(_CONT_EVAL_POINTS),
        "cdf": dist.cdf(_CONT_EVAL_POINTS),
        "sf": dist.sf(_CONT_EVAL_POINTS),
        "ppf": dist.ppf(_CONT_LEVELS),
        "quantiles": dist.quantiles(_CONT_LEVELS),
        "median": dist.median(),
        "interval": dist.interval(0.68),
        "mean": dist.mean(),
        "var": dist.var(),
        "std": dist.std(),
        "mode": dist.mode(),
        "pit": dist.pit(y_pit, random_state=17),
        "crps": dist.crps(y_crps),
        "histogramize": dist.histogramize(_HIST_TARGET_BINS).masses,
        "on_grid_hist": dist.on_grid(hist_grid),
        "on_grid_trap": dist.on_grid(trap_grid),
    }
    if kind == "mixture_hist":
        out["to_histogram"] = dist.to_histogram().masses
    return out


def _categorical_method_outputs(dist, y_labels):
    classes = dist.classes
    out = {
        "pmf": dist.pmf(classes),
        "log_prob": dist.log_prob(y_labels),
        "mode": dist.mode(),
        "entropy": dist.entropy(),
        "credible_set": dist.credible_set(0.68),
    }
    if dist.ordered:
        out["cdf"] = dist.cdf(classes)
        out["ppf"] = dist.ppf(_CONT_LEVELS)
        out["median"] = dist.median()
        out["interval"] = dist.interval(0.68)
    return out


# Only these traced 1-2 ULP sources use rtol=1e-15, atol=1e-15:
# - continuous "mean": BLAS DGEMV rounding in _histogram_mean (<= 1.11e-16)
#   differs between n_rows == 1 and n_rows > 1.
# - continuous "on_grid_hist": _histogram_cdf produces a Fortran-contiguous
#   array via probabilities[:, index] (non-unit inner stride for n_rows > 1 vs
#   unit stride for n_rows == 1); metrics.normalize_grid_pdfs preserves memory
#   order, so metrics._mass's (density[:, None, :] @ widths[:, None])[:, 0, 0]
#   calls BLAS ddot with incx == 1 vs incx > 1, differing by up to 1.11e-16 on
#   OpenBLAS kernels such as Haswell, Zen, and Prescott (observed on both
#   NumPy 2.0.0 and 2.5.3).
# - continuous "on_grid_trap": SIMD reduction order in metrics._trapezoid
#   (<= 4.44e-16) differs between n_rows == 1 and n_rows > 1.
# - categorical float outputs ("pmf", "log_prob", "entropy", "cdf", "pit"):
#   CategoricalDistribution.__getitem__ and concatenate re-run
#   normalize_probability_rows on rows already normalized to 1 +/- 1 ULP
#   (<= 1.11e-16).
_CONT_APPROX_METHODS = frozenset({"mean", "on_grid_hist", "on_grid_trap"})
_CAT_APPROX_METHODS = frozenset({"pmf", "log_prob", "entropy", "cdf", "pit"})


def _assert_invariance(name, got, expected, *, approx_names):
    if name in approx_names:
        np.testing.assert_allclose(got, expected, rtol=1e-15, atol=1e-15)
    else:
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("kind", _INVARIANCE_KINDS)
@pytest.mark.parametrize(
    "selector",
    [slice(2, 7), slice(1, 8, 2), np.array([6, 0, 4]), slice(3, 4)],
    ids=["contiguous", "strided", "fancy", "single"],
)
def test_distribution_methods_are_slice_invariant(kind, selector):
    dist = _invariance_distribution(kind)
    sliced = dist[selector]
    assert len(sliced) == len(dist.ancil["row_id"][selector])
    np.testing.assert_array_equal(
        sliced.ancil["row_id"], dist.ancil["row_id"][selector]
    )
    if kind in _CONT_KINDS:
        full = _continuous_method_outputs(
            kind, dist, _CONT_Y_NO_ATOM, _CONT_Y_ATOM
        )
        part = _continuous_method_outputs(
            kind,
            sliced,
            _CONT_Y_NO_ATOM[selector],
            _CONT_Y_ATOM[selector],
        )
        for name in full:
            _assert_invariance(
                name,
                part[name],
                full[name][selector],
                approx_names=_CONT_APPROX_METHODS,
            )
        # Single integer indexing matches the corresponding 1-row slice.
        one = dist[3]
        ref = dist[3:4]
        np.testing.assert_array_equal(one.ancil["row_id"], ref.ancil["row_id"])
        np.testing.assert_array_equal(
            one.cdf(_CONT_EVAL_POINTS), ref.cdf(_CONT_EVAL_POINTS)
        )
        np.testing.assert_array_equal(
            one.pmf(_CONT_EVAL_POINTS), ref.pmf(_CONT_EVAL_POINTS)
        )
        np.testing.assert_array_equal(one.mode(), ref.mode())
    else:
        classes = dist.classes
        y_labels = classes[np.arange(len(dist)) % len(classes)]
        np.testing.assert_array_equal(
            sliced.codes(classes), dist.codes(classes)
        )
        full = _categorical_method_outputs(dist, y_labels)
        part = _categorical_method_outputs(sliced, y_labels[selector])
        for name in full:
            _assert_invariance(
                name,
                part[name],
                full[name][selector],
                approx_names=_CAT_APPROX_METHODS,
            )
        one = dist[3]
        ref = dist[3:4]
        np.testing.assert_array_equal(one.ancil["row_id"], ref.ancil["row_id"])
        _assert_invariance(
            "pmf",
            one.pmf(classes),
            ref.pmf(classes),
            approx_names=_CAT_APPROX_METHODS,
        )
        np.testing.assert_array_equal(one.mode(), ref.mode())
        if dist.ordered:
            _assert_invariance(
                "cdf",
                one.cdf(classes),
                ref.cdf(classes),
                approx_names=_CAT_APPROX_METHODS,
            )


@pytest.mark.parametrize("kind", _INVARIANCE_KINDS)
@pytest.mark.parametrize("stop", [1, 4, 7])
def test_distribution_rvs_and_pit_prefix_slice_invariant(kind, stop):
    dist = _invariance_distribution(kind)
    sliced = dist[:stop]
    np.testing.assert_array_equal(
        sliced.rvs(3, random_state=17), dist.rvs(3, random_state=17)[:stop]
    )
    if kind in _CONT_KINDS:
        np.testing.assert_array_equal(
            sliced.pit(_CONT_Y_ATOM[:stop], random_state=17),
            dist.pit(_CONT_Y_ATOM, random_state=17)[:stop],
        )
    elif dist.ordered:
        y_labels = dist.classes[np.arange(len(dist)) % len(dist.classes)]
        _assert_invariance(
            "pit",
            sliced.pit(y_labels[:stop], random_state=17),
            dist.pit(y_labels, random_state=17)[:stop],
            approx_names=_CAT_APPROX_METHODS,
        )


@pytest.mark.parametrize("kind", _INVARIANCE_KINDS)
def test_distribution_methods_are_chunk_concatenation_invariant(kind):
    dist = _invariance_distribution(kind)
    bounds = [slice(0, 1), slice(1, 4), slice(4, 5), slice(5, 9)]
    chunks = [dist[s] for s in bounds]
    rebuilt = distributions.concatenate(chunks)
    np.testing.assert_array_equal(rebuilt.ancil["row_id"], dist.ancil["row_id"])

    if kind in _CONT_KINDS:
        full = _continuous_method_outputs(
            kind, dist, _CONT_Y_ATOM, _CONT_Y_ATOM
        )
        got = _continuous_method_outputs(
            kind, rebuilt, _CONT_Y_ATOM, _CONT_Y_ATOM
        )
        for name in full:
            _assert_invariance(
                name, got[name], full[name], approx_names=_CONT_APPROX_METHODS
            )
        rng_full = np.random.default_rng(19)
        rng_chunks = np.random.default_rng(19)
        np.testing.assert_array_equal(
            rebuilt.rvs(3, random_state=19), dist.rvs(3, random_state=19)
        )
        np.testing.assert_array_equal(
            np.concatenate(
                [c.rvs(3, random_state=rng_chunks) for c in chunks], axis=0
            ),
            dist.rvs(3, random_state=rng_full),
        )
        rng_pit_full = np.random.default_rng(19)
        rng_pit_chunks = np.random.default_rng(19)
        np.testing.assert_array_equal(
            np.concatenate(
                [
                    c.pit(_CONT_Y_ATOM[s], random_state=rng_pit_chunks)
                    for c, s in zip(chunks, bounds, strict=True)
                ],
                axis=0,
            ),
            dist.pit(_CONT_Y_ATOM, random_state=rng_pit_full),
        )
        chunk_out = [
            _continuous_method_outputs(
                kind, c, _CONT_Y_ATOM[s], _CONT_Y_ATOM[s]
            )
            for c, s in zip(chunks, bounds, strict=True)
        ]
        for name in full:
            if name == "pit":
                continue
            _assert_invariance(
                name,
                np.concatenate([co[name] for co in chunk_out], axis=0),
                full[name],
                approx_names=_CONT_APPROX_METHODS,
            )
    else:
        classes = dist.classes
        y_labels = classes[np.arange(len(dist)) % len(classes)]
        full = _categorical_method_outputs(dist, y_labels)
        got = _categorical_method_outputs(rebuilt, y_labels)
        for name in full:
            _assert_invariance(
                name, got[name], full[name], approx_names=_CAT_APPROX_METHODS
            )
        chunk_out = [
            _categorical_method_outputs(c, y_labels[s])
            for c, s in zip(chunks, bounds, strict=True)
        ]
        for name in full:
            _assert_invariance(
                name,
                np.concatenate([co[name] for co in chunk_out], axis=0),
                full[name],
                approx_names=_CAT_APPROX_METHODS,
            )
        rng_full = np.random.default_rng(19)
        rng_chunks = np.random.default_rng(19)
        np.testing.assert_array_equal(
            rebuilt.rvs(3, random_state=19), dist.rvs(3, random_state=19)
        )
        np.testing.assert_array_equal(
            np.concatenate(
                [c.rvs(3, random_state=rng_chunks) for c in chunks], axis=0
            ),
            dist.rvs(3, random_state=rng_full),
        )
        if dist.ordered:
            rng_pit_full = np.random.default_rng(19)
            rng_pit_chunks = np.random.default_rng(19)
            _assert_invariance(
                "pit",
                rebuilt.pit(y_labels, random_state=19),
                dist.pit(y_labels, random_state=19),
                approx_names=_CAT_APPROX_METHODS,
            )
            _assert_invariance(
                "pit",
                np.concatenate(
                    [
                        c.pit(y_labels[s], random_state=rng_pit_chunks)
                        for c, s in zip(chunks, bounds, strict=True)
                    ],
                    axis=0,
                ),
                dist.pit(y_labels, random_state=rng_pit_full),
                approx_names=_CAT_APPROX_METHODS,
            )


def test_undefined_distribution_operations_matrix():
    nominal = _invariance_distribution("categorical_nominal")
    y_nom = nominal.classes[np.arange(len(nominal)) % len(nominal.classes)]
    for call in (
        lambda d: d.cdf(d.classes),
        lambda d: d.ppf([0.5]),
        lambda d: d.median(),
        lambda d: d.interval(0.68),
        lambda d: d.pit(y_nom),
    ):
        with pytest.raises(TypeError, match="ordered"):
            call(nominal)

    cont_only = (
        "pdf",
        "sf",
        "quantiles",
        "mean",
        "var",
        "std",
        "crps",
        "histogramize",
        "on_grid",
        "to_histogram",
        "to_qp",
    )
    for cat_kind in _CAT_KINDS:
        cat = _invariance_distribution(cat_kind)
        for name in cont_only:
            assert not hasattr(cat, name)

    cat_only = ("credible_set", "entropy", "log_prob", "codes", "n_classes")
    for cont_kind in _CONT_KINDS:
        cont = _invariance_distribution(cont_kind)
        for name in cat_only:
            assert not hasattr(cont, name)

    mixed = _invariance_distribution("mixture_mixed")
    with pytest.raises(TypeError, match="histogramize"):
        _ = mixed.bins
    with pytest.raises(TypeError, match="histogramize"):
        mixed.to_histogram()
    with pytest.raises(TypeError, match="histogramize"):
        mixed.to_qp()
