# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Smoke tests: the diagnostics must draw cleanly and honour a given axes."""

import io
import warnings

import matplotlib as mpl
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import lazy
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics
from lazy import plotting
from lazy.plotting import _figures
from lazy.plotting import _interp_style


@pytest.fixture
def predictions():
    generator = np.random.default_rng(0)
    y_true = generator.uniform(0.1, 1.9, 300)
    centers = y_true + generator.normal(0.0, 0.05, 300)
    z = lazy.datasets.DC1_GRID.centers[None, :]
    pdfs = lazy.datasets.DC1_GRID.normalize(
        np.exp(-0.5 * ((z - centers[:, None]) / 0.08) ** 2)
    )
    _, _, pit = metrics.evaluate_grid_pdfs(
        y_true, lazy.datasets.DC1_GRID.centers, pdfs, point="mode"
    )
    return y_true, pdfs, pit


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_use_style_sets_the_house_rcparams():
    plotting.use_style()
    assert plt.rcParams["xtick.direction"] == "in"
    assert plt.rcParams["legend.frameon"] is False
    assert plt.rcParams["font.family"] == ["serif"]


def test_figsize_is_column_width_by_default():
    width, height = plotting.figsize()
    assert 3.3 < width < 3.4  # AASTeX column, in inches
    assert height < width


@pytest.mark.parametrize(
    "plot", [plotting.plot_pit, plotting.plot_pit_qq, plotting.plot_coverage]
)
def test_calibration_plots_draw_into_a_given_axes(predictions, plot):
    _, _, pit = predictions
    _, ax = plt.subplots()
    assert plot(pit, ax=ax) is ax
    assert ax.lines or ax.patches


def test_point_plots_draw(predictions):
    y_true, pdfs, _ = predictions
    y_pred = lazy.datasets.DC1_GRID.centers[np.argmax(pdfs, axis=1)]
    assert plotting.plot_actual_vs_predicted(y_true, y_pred).get_xlabel()
    assert plotting.plot_residuals(y_true, y_pred).get_ylabel()


def test_nz_plot_overlays_the_truth(predictions):
    y_true, pdfs, _ = predictions
    ax = plotting.plot_stacked_pdfs(
        lazy.datasets.DC1_GRID.centers, pdfs, y_true=y_true
    )
    assert ax.lines
    assert ax.patches or len(ax.lines) >= 2


def test_pdf_examples_make_one_axes_per_galaxy(predictions):
    _, pdfs, _ = predictions
    axes = plotting.plot_pdfs(lazy.datasets.DC1_GRID.centers, pdfs, n_objects=4)
    assert sum(bool(a.get_visible()) for a in axes) == 4


def test_diagnostic_panel_has_four_populated_axes(predictions):
    y_true, pdfs, _ = predictions
    fig = plotting.diagnostic_panel(
        y_true,
        lazy.datasets.DC1_GRID.centers,
        pdfs,
        point="mode",
        label="dummy",
    )
    assert len(fig.axes) == 4
    assert fig._suptitle.get_text() == "dummy"


def test_coverage_is_monotone_and_ends_at_one(predictions):
    _, _, pit = predictions
    ax = plotting.plot_coverage(pit)
    empirical = ax.lines[0].get_ydata()
    assert (np.diff(empirical) >= -1e-12).all()
    assert empirical[-1] == pytest.approx(1.0)


def test_plot_coverage_matches_direct_formula_with_and_without_nans(
    predictions,
):
    _, _, pit = predictions
    nominal = np.linspace(0.0, 1.0, 101)
    ref_empirical = np.array(
        [np.mean(np.abs(pit - 0.5) <= 0.5 * q) for q in nominal]
    )
    expected = np.column_stack([nominal, ref_empirical])
    np.testing.assert_array_equal(
        plotting.plot_coverage(pit).lines[0].get_xydata(), expected
    )
    dirty = np.r_[pit, [np.nan, np.inf, -np.inf]]
    np.testing.assert_array_equal(
        plotting.plot_coverage(dirty).lines[0].get_xydata(), expected
    )


@pytest.mark.parametrize("plot", [plotting.plot_pit_qq, plotting.plot_coverage])
def test_calibration_plots_ignore_nan_pit_values(predictions, plot):
    """A NaN PIT is an object with no answer, not one at the top of [0, 1]."""
    _, _, pit = predictions
    clean = plot(pit).lines[0].get_xydata()
    with_nan = plot(np.r_[pit, np.full(100, np.nan)]).lines[0].get_xydata()
    np.testing.assert_array_equal(with_nan, clean)


@pytest.mark.parametrize(
    "plot", [plotting.plot_pit, plotting.plot_pit_qq, plotting.plot_coverage]
)
def test_calibration_plots_refuse_a_pit_with_nothing_finite(plot):
    with pytest.raises(ValueError, match="no object has a finite PIT"):
        plot(np.full(5, np.nan))


def test_binned_quantiles_drops_points_outside_explicit_bins():
    x = np.array([-100.0, 0.5, 1.5, 2.0, 100.0])
    y = np.array([-50.0, 1.0, 2.0, 3.0, 50.0])
    edges, values = plotting.style.binned_quantiles(
        x, y, bins=[0, 1, 2], percentiles=(0, 100)
    )
    np.testing.assert_array_equal(edges, [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(values, [[1.0, 2.0], [1.0, 3.0]])


@pytest.mark.parametrize("bins", [None, [1.0], [0.0, np.nan]])
def test_binned_quantiles_refuses_what_it_cannot_bin(bins):
    x = [] if bins is None else [0.5]
    with pytest.raises(ValueError):
        plotting.style.binned_quantiles(x, x, bins=bins)


@pytest.fixture
def native():
    """Histogram PDFs on a wide, non-uniform grid, like a model's native one."""
    generator = np.random.default_rng(3)
    inner = np.linspace(-0.5, 2.5, 301)
    edges = np.concatenate(
        [-np.geomspace(60.0, 0.6, 40), inner, np.geomspace(2.6, 60.0, 40)]
    )
    native_grid = grid_lib.Grid.from_edges(edges, normalization="histogram")
    y_true = generator.uniform(0.1, 1.9, 300)
    centers = y_true + generator.normal(0.0, 0.05, 300)
    z = native_grid.centers[None, :]
    pdfs = native_grid.normalize(
        np.exp(-0.5 * ((z - centers[:, None]) / 0.08) ** 2)
    )
    return y_true, native_grid, pdfs


def test_nz_on_a_native_grid_is_histogram_exact_and_framed(native):
    y_true, native_grid, pdfs = native
    ax = plotting.plot_stacked_pdfs(native_grid, pdfs, y_true=y_true)
    lo, hi = ax.get_xlim()
    assert -0.5 < lo < 0.1 and 1.9 < hi < 2.5  # not the grid's +-60
    stacked, truth = ax.patches[0], ax.patches[1]
    values, edges = stacked.get_data()[:2]
    np.testing.assert_array_equal(edges, native_grid.edges)
    assert np.sum(values * np.diff(edges)) == pytest.approx(1.0)
    assert len(truth.get_xy()) < 200  # on the truth's own coarse bins


def test_bin_edges_stand_in_for_the_grid(native):
    y_true, native_grid, pdfs = native
    from_grid = plotting.plot_stacked_pdfs(native_grid, pdfs, y_true=y_true)
    from_edges = plotting.plot_stacked_pdfs(
        native_grid.centers, pdfs, y_true=y_true, bin_edges=native_grid.edges
    )
    assert from_grid.get_xlim() == from_edges.get_xlim()
    np.testing.assert_array_equal(
        from_grid.patches[0].get_data()[0], from_edges.patches[0].get_data()[0]
    )


def test_a_point_estimate_left_out_of_the_panel_uses_median_without_warning(
    predictions,
):
    y_true, pdfs, _ = predictions
    centers = lazy.datasets.DC1_GRID.centers
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        default_fig = plotting.diagnostic_panel(y_true, centers, pdfs)
        median_fig = plotting.diagnostic_panel(
            y_true, centers, pdfs, point="median"
        )
        mode_fig = plotting.diagnostic_panel(
            y_true, centers, pdfs, point="mode"
        )
    np.testing.assert_array_equal(
        default_fig.axes[0].collections[0].get_offsets(),
        median_fig.axes[0].collections[0].get_offsets(),
    )
    assert len(mode_fig.axes) == 4


def test_bin_edges_score_the_callers_centres_without_a_warning():
    pdfs = np.array([[0.1, 0.2, 0.9], [0.9, 0.2, 0.1]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        fig = plotting.diagnostic_panel(
            [5.0, 0.5],
            [0.2, 1.5, 5.9],
            pdfs,
            point="mode",
            bin_edges=[0, 1, 3, 6],
        )
    # The one-to-one line spans the modes, 5.9 and 0.2, which are the
    # caller's centres and not the edges' midpoints, 4.5 and 0.5.
    line = fig.axes[0].lines[0].get_xdata()
    assert (line[0], line[-1]) == (0.2, 5.9)


@pytest.mark.parametrize(
    "plot", [plotting.plot_stacked_pdfs, plotting.plot_pdfs, "diagnostic_panel"]
)
def test_bare_non_uniform_centres_are_refused(native, plot):
    y_true, native_grid, pdfs = native
    with pytest.raises(ValueError, match="bin_edges"):
        if plot == "diagnostic_panel":
            plotting.diagnostic_panel(
                y_true, native_grid.centers, pdfs, point="mode"
            )
        else:
            plot(native_grid.centers, pdfs)


def test_the_panel_scores_a_native_grid_by_its_histograms(native):
    y_true, native_grid, pdfs = native
    fig = plotting.diagnostic_panel(y_true, native_grid, pdfs, point="mode")
    _, _, pit = metrics.evaluate_grid_pdfs(
        y_true, native_grid, pdfs, point="mode"
    )
    np.testing.assert_allclose(fig.axes[2].lines[0].get_ydata(), np.sort(pit))
    assert fig.axes[3].get_xlim()[1] < 2.5


def test_pdf_examples_on_a_native_grid_frame_the_mass(native):
    y_true, native_grid, pdfs = native
    axes = plotting.plot_pdfs(native_grid, pdfs, y_true=y_true, indices=[0, 1])
    lo, hi = axes[0].get_xlim()
    assert hi - lo < 3.0
    assert lo <= min(y_true[:2]) and hi >= max(y_true[:2])


def test_the_point_plot_frames_any_range_and_skips_nan_pairs():
    z = np.linspace(-7.0, -5.0, 50)
    ax = plotting.plot_actual_vs_predicted(z, z)
    assert ax.get_xlim() == ax.get_ylim() == (-7.0, -5.0)
    ax = plotting.plot_actual_vs_predicted(
        z + 1e4, z + 1e4, outlier_lines=False
    )
    assert ax.get_xlim() == (1e4 - 7.0, 1e4 - 5.0)
    predicted = z.copy()
    predicted[3] = np.nan
    truth = z.copy()
    truth[0] = np.nan
    ax = plotting.plot_actual_vs_predicted(truth, predicted)
    assert ax.get_xlim() == (z[1], z[-1])
    with pytest.raises(ValueError, match="finite"):
        plotting.plot_actual_vs_predicted([np.nan], [1.0])


def test_residuals_are_plain_unless_scaled_by_one_plus_y():
    y_true = np.array([-1.0, 0.5, 1.0, 2.0])
    y_pred = y_true + 0.1
    ax = plotting.plot_residuals(y_true, y_pred, n_bins=2)
    np.testing.assert_allclose(ax.lines[-1].get_ydata(), 0.1)
    with pytest.raises(ValueError, match="scale='none'"):
        plotting.plot_residuals(y_true, y_pred, scale="1+y")
    ax = plotting.plot_residuals(y_true[1:], y_pred[1:], scale="1+y", n_bins=1)
    assert ax.lines[-1].get_ydata()[0] == pytest.approx(0.1 / 2.0)
    with pytest.raises(ValueError, match="scale must be"):
        plotting.plot_residuals(y_true, y_pred, scale="log")


def test_a_small_sample_is_not_a_blank_point_plot():
    z = np.array([0.2, 0.5, 0.9, 1.3])
    ax = plotting.plot_actual_vs_predicted(z, z + 0.01)
    mesh = ax.collections[0]
    assert (mesh.norm.vmin, mesh.norm.vmax) == (1.0, 2.0)
    counts = np.ma.masked_invalid(mesh.get_array())
    assert counts.count() == 4  # every object shows, the empty bins do not
    colours = mesh.to_rgba(counts.compressed())
    assert np.all(colours[:, 3] > 0)


@pytest.mark.parametrize("sheet", ["shipped", "fallback"])
def test_use_style_leaves_the_on_screen_dpi_alone(sheet, tmp_path):
    with plt.rc_context({"figure.dpi": 100}):
        if sheet == "shipped":
            plotting.use_style()
        else:
            plotting.use_style(style_file=tmp_path / "missing.mplstyle")
        assert plt.rcParams["figure.dpi"] == 100
        assert plt.rcParams["savefig.dpi"] == 300


def _without_the_paper_font(monkeypatch):
    monkeypatch.setattr(
        plotting.style.font_manager,
        "findfont",
        lambda properties: "/fonts/DejaVuSerif.ttf",
    )


def test_a_missing_paper_font_warns_rather_than_raises(monkeypatch):
    _without_the_paper_font(monkeypatch)
    with plt.rc_context():
        plotting.use_style()
        with pytest.warns(UserWarning, match="Nimbus Roman"):
            report = plotting.verify_style()
        assert report["problems"] and "DejaVu" in report["problems"][0]
        with pytest.raises(RuntimeError, match="Nimbus Roman"):
            plotting.verify_style(strict_font=True)


def test_a_wrong_rcparam_still_raises():
    with plt.rc_context():
        plotting.use_style()
        plt.rcParams["xtick.direction"] = "out"
        with (
            warnings.catch_warnings(),
            pytest.raises(RuntimeError, match="xtick.direction"),
        ):
            warnings.simplefilter("ignore")  # this machine's font, if any
            plotting.verify_style()


def test_one_pdf_can_be_drawn_on_its_own(predictions):
    y_true, pdfs, _ = predictions
    axes = plotting.plot_pdfs(lazy.datasets.DC1_GRID, pdfs[0], y_true=y_true[0])
    assert sum(bool(a.get_visible()) for a in axes) == 1
    assert axes[0].lines


@pytest.mark.parametrize(
    "arguments",
    [{"n_objects": 0}, {"n_objects": -2}, {"n_objects": 1.5}, {"indices": []}],
)
def test_asking_for_no_pdf_is_refused(predictions, arguments):
    _, pdfs, _ = predictions
    with pytest.raises(ValueError, match="n_objects|no PDF"):
        plotting.plot_pdfs(lazy.datasets.DC1_GRID, pdfs, **arguments)


def test_plot_pdfs_index_and_axes_validation(predictions):
    _, pdfs, _ = predictions
    int_axes = plotting.plot_pdfs(lazy.datasets.DC1_GRID, pdfs, indices=[1, 2])
    float_axes = plotting.plot_pdfs(
        lazy.datasets.DC1_GRID, pdfs, indices=[1.0, 2.0]
    )
    for a, b in zip(int_axes, float_axes, strict=True):
        np.testing.assert_array_equal(
            a.lines[0].get_ydata(), b.lines[0].get_ydata()
        )
    with pytest.raises(ValueError, match="integer row positions"):
        plotting.plot_pdfs(lazy.datasets.DC1_GRID, pdfs, indices=[True, False])
    with pytest.raises(ValueError, match="indices must lie in"):
        plotting.plot_pdfs(lazy.datasets.DC1_GRID, pdfs, indices=[999])
    _, two_axes = plt.subplots(1, 2)
    with pytest.raises(ValueError, match="at least 3"):
        plotting.plot_pdfs(
            lazy.datasets.DC1_GRID, pdfs, indices=[0, 1, 2], axes=two_axes
        )


@pytest.mark.parametrize(
    ("name", "written"),
    [
        ("model", "model.png"),
        ("model.v2", "model.v2.png"),
        ("model.pdf", "model.pdf"),
        ("model.SVG", "model.SVG"),
    ],
)
def test_save_adds_png_unless_the_suffix_is_a_format(tmp_path, name, written):
    fig = plt.figure()
    path = plotting.save(fig, tmp_path / "out" / name)
    assert path == tmp_path / "out" / written
    assert path.is_file()


def test_the_style_sheet_holds_the_settings_of_rc_params_and_the_palette():
    sheet = mpl.rc_params_from_file(
        plotting.style.STYLE_FILE, use_default_template=False
    )
    code = mpl.RcParams(
        {**plotting.style.RC_PARAMS, **plotting.style.DEFAULT_PALETTE}
    )
    assert sheet.keys() == code.keys()
    for key in code:
        if key == "axes.prop_cycle":  # The sheet spells colours as hex.
            sheet_cycle = sheet[key].by_key()
            code_cycle = code[key].by_key()
            assert sheet_cycle.keys() == code_cycle.keys()
            for name, values in code_cycle.items():
                normalize = mpl.colors.to_rgba if name == "color" else str
                assert [normalize(v) for v in sheet_cycle[name]] == [
                    normalize(v) for v in values
                ], name
        else:
            assert sheet[key] == code[key], key


def test_bin_edges_out_of_order_are_refused_by_name():
    with pytest.raises(ValueError, match="bin_edges must be strictly"):
        plotting.plot_stacked_pdfs(
            [0.5, 1.5, 2.5], np.ones((1, 3)), bin_edges=[0, 2, 1, 3]
        )


def test_plot_width_vs_error_draws_into_given_axes_with_labels():
    rng = np.random.default_rng(7)
    width = rng.uniform(0.1, 2.0, 120)
    error = rng.normal(0.0, 0.5 * width)
    _, ax = plt.subplots()
    returned = plotting.plot_width_vs_error(width, error, n_bins=6, ax=ax)
    assert returned is ax
    assert ax.get_xlabel() == "interval width"
    assert ax.get_ylabel() == "median absolute error"
    assert ax.get_ylim()[0] == 0.0
    assert len(ax.lines) == 1
    assert len(ax.collections) == 1


def test_plot_width_vs_error_matches_numpy_quantile_bins():
    rng = np.random.default_rng(11)
    width = rng.uniform(0.05, 3.0, 200)
    error = rng.normal(0.0, width)
    n_bins = 5

    edges = np.unique(np.quantile(width, np.linspace(0.0, 1.0, n_bins + 1)))
    index = np.clip(
        np.searchsorted(edges, width, side="right") - 1, 0, len(edges) - 2
    )
    abs_err = np.abs(error)
    exp_x = np.array([np.median(width[index == i]) for i in range(n_bins)])
    exp_stats = np.array(
        [
            np.percentile(abs_err[index == i], [16.0, 50.0, 84.0])
            for i in range(n_bins)
        ]
    )

    ax = plotting.plot_width_vs_error(width, error, n_bins=n_bins)
    np.testing.assert_allclose(ax.lines[0].get_xdata(), exp_x)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), exp_stats[:, 1])

    verts = ax.collections[0].get_paths()[0].vertices
    for x_val, low_val, high_val in zip(
        exp_x, exp_stats[:, 0], exp_stats[:, 2], strict=True
    ):
        ys = verts[np.isclose(verts[:, 0], x_val), 1]
        np.testing.assert_allclose([ys.min(), ys.max()], [low_val, high_val])


def test_plot_width_vs_error_drops_non_finite_pairs():
    rng = np.random.default_rng(13)
    width = rng.uniform(0.2, 1.5, 80)
    error = rng.normal(0.0, 0.3 * width)
    clean_ax = plotting.plot_width_vs_error(width, error, n_bins=4)
    dirty_w = np.r_[width, [np.nan, np.inf, -np.inf, 0.5, -1.0]]
    dirty_e = np.r_[error, [0.1, 0.2, 0.3, np.nan, np.inf]]
    dirty_ax = plotting.plot_width_vs_error(dirty_w, dirty_e, n_bins=4)
    np.testing.assert_array_equal(
        dirty_ax.lines[0].get_xydata(), clean_ax.lines[0].get_xydata()
    )
    np.testing.assert_array_equal(
        dirty_ax.collections[0].get_paths()[0].vertices,
        clean_ax.collections[0].get_paths()[0].vertices,
    )


def test_plot_width_vs_error_handles_constant_width_as_one_bin():
    width = np.full(25, 0.4)
    error = np.linspace(-1.0, 1.0, 25)
    ax = plotting.plot_width_vs_error(width, error, n_bins=5)
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [0.4])
    np.testing.assert_allclose(
        ax.lines[0].get_ydata(), [np.median(np.abs(error))]
    )
    assert len(ax.collections) == 0


def test_plot_width_vs_error_matches_for_signed_and_unsigned_errors():
    rng = np.random.default_rng(17)
    width = rng.uniform(0.1, 2.0, 90)
    error = rng.normal(0.0, 0.4 * width)
    signed_ax = plotting.plot_width_vs_error(width, error, n_bins=6)
    unsigned_ax = plotting.plot_width_vs_error(width, np.abs(error), n_bins=6)
    np.testing.assert_array_equal(
        signed_ax.lines[0].get_xydata(), unsigned_ax.lines[0].get_xydata()
    )
    np.testing.assert_array_equal(
        signed_ax.collections[0].get_paths()[0].vertices,
        unsigned_ax.collections[0].get_paths()[0].vertices,
    )


def test_plot_width_vs_error_forwards_style_kwargs_without_conflict():
    width = np.linspace(0.1, 1.0, 40)
    error = np.linspace(-0.2, 0.2, 40)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ax = plotting.plot_width_vs_error(
            width,
            error,
            n_bins=4,
            c="C3",
            marker="s",
            ls="--",
            markersize=5,
            label="sharpness",
        )
    assert not caught
    assert ax.lines[0].get_color() == "C3"
    assert ax.lines[0].get_marker() == "s"
    assert ax.lines[0].get_linestyle() == "--"
    assert ax.lines[0].get_markersize() == 5
    assert ax.lines[0].get_label() == "sharpness"


def test_plot_width_vs_error_keeps_tied_top_and_bottom_bins():
    for n_zero, n_one in ((51, 50), (50, 51)):
        width = np.array([0.0] * n_zero + [1.0] * n_one)
        error = np.array([0.0] * n_zero + [1.0] * n_one)
        for n_bins in (2, 20):
            ax = plotting.plot_width_vs_error(width, error, n_bins=n_bins)
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0.0, 1.0])
            np.testing.assert_array_equal(ax.lines[0].get_ydata(), [0.0, 1.0])
            plt.close(ax.figure)


def test_plot_width_vs_error_cycles_colors_and_expands_ylim():
    width = np.linspace(0.1, 1.0, 40)
    small = np.full(40, 0.1)
    large = np.full(40, 1.0)
    _, ax = plt.subplots()
    try:
        plotting.plot_width_vs_error(width, small, n_bins=4, ax=ax)
        plotting.plot_width_vs_error(width, large, n_bins=4, ax=ax)
        assert ax.lines[0].get_color() != ax.lines[1].get_color()
        low, high = ax.get_ylim()
        assert low == 0.0
        assert high >= 1.0
    finally:
        plt.close(ax.figure)


def test_plot_residuals_handles_ties_and_matches_main_without_ties():
    # Tied top values stay in their own point bin rather than merging down.
    y_tied = np.array([0.0] * 50 + [1.0] * 51)
    pred_tied = y_tied + np.array([0.0] * 50 + [1.0] * 51)
    ax_tied = plotting.plot_residuals(y_tied, pred_tied, n_bins=2)
    try:
        np.testing.assert_array_equal(ax_tied.lines[-1].get_xdata(), [0.0, 1.0])
        np.testing.assert_array_equal(ax_tied.lines[-1].get_ydata(), [0.0, 1.0])
    finally:
        plt.close(ax_tied.figure)

    # Without ties, points match the original quantile-edge computation.
    rng = np.random.default_rng(19)
    y_true = np.sort(rng.uniform(0.0, 5.0, 100))
    y_pred = y_true + rng.normal(0.0, 0.2, 100)
    n_bins = 6
    edges = np.unique(np.quantile(y_true, np.linspace(0, 1, n_bins + 1)))
    centers = 0.5 * (edges[1:] + edges[:-1])
    index = np.clip(
        np.searchsorted(edges, y_true, side="right") - 1, 0, len(centers) - 1
    )
    expected_med = np.array(
        [
            np.percentile((y_pred - y_true)[index == i], 50.0)
            for i in range(len(centers))
        ]
    )
    ax_clean = plotting.plot_residuals(y_true, y_pred, n_bins=n_bins)
    try:
        np.testing.assert_array_equal(ax_clean.lines[-1].get_xdata(), centers)
        np.testing.assert_array_equal(
            ax_clean.lines[-1].get_ydata(), expected_med
        )
    finally:
        plt.close(ax_clean.figure)


@pytest.mark.parametrize("n_bins", [0, -1, True, 1.5])
def test_plot_width_vs_error_refuses_invalid_n_bins(n_bins):
    with pytest.raises(ValueError, match="n_bins"):
        plotting.plot_width_vs_error([0.1, 0.2], [0.0, 0.1], n_bins=n_bins)


def test_plot_width_vs_error_refuses_negative_mismatched_and_all_nan_inputs():
    with pytest.raises(ValueError, match="width"):
        plotting.plot_width_vs_error([-0.1, 0.5], [0.1, 0.2])
    with pytest.raises(ValueError, match="width and error"):
        plotting.plot_width_vs_error([0.1, 0.2], [0.1])
    with pytest.raises(ValueError, match="finite"):
        plotting.plot_width_vs_error([np.nan, np.inf], [1.0, 2.0])


def test_plot_slices_matches_pandas_groupby_for_unsorted_strings():
    # Include a skewed 3-row group (mean 3.0 != median 0.0).
    values = np.array([1.0, 0.0, 2.0, 4.0, 0.0, 9.0])
    groups = ["zebra", "alpha", "zebra", "middle", "alpha", "alpha"]
    expected = pd.Series(values).groupby(groups).agg(["mean", "count"])

    _, ax = plt.subplots()
    try:
        returned = plotting.plot_slices(values, groups, ax=ax)
        assert returned is ax
        assert ax.get_xlabel() == "group"
        assert ax.get_ylabel() == "mean value"
        heights = np.array([patch.get_height() for patch in ax.patches])
        np.testing.assert_array_equal(heights, expected["mean"].to_numpy())
        assert [tick.get_text() for tick in ax.get_xticklabels()] == list(
            expected.index
        )
        assert [txt.get_text() for txt in ax.texts] == [
            f"n={int(c)}" for c in expected["count"]
        ]
        assert ax.get_ylim()[1] > heights.max()
        assert len(ax.lines) == 0
    finally:
        plt.close(ax.figure)


def test_plot_slices_formats_dates_rotates_many_labels_and_skips_mathtext():
    dates = pd.date_range("2024-01-01", periods=3)
    ax_dates = plotting.plot_slices([1.0, 2.0, 3.0], dates)
    try:
        assert [t.get_text() for t in ax_dates.get_xticklabels()] == [
            "2024-01-01",
            "2024-01-02",
            "2024-01-03",
        ]
    finally:
        plt.close(ax_dates.figure)

    # Literal dollar signs and malformed TeX render without parsing math.
    raw_labels = ["$0-$50k", r"$\bad$", "plain"]
    ax_math = plotting.plot_slices([1.0, 2.0, 3.0], raw_labels)
    try:
        ax_math.figure.canvas.draw()
        assert [t.get_text() for t in ax_math.get_xticklabels()] == sorted(
            raw_labels
        )
        assert all(not t.get_parse_math() for t in ax_math.get_xticklabels())
    finally:
        plt.close(ax_math.figure)

    # 30 groups rotate labels and keep every group.
    many_groups = [f"group_{i:02d}" for i in range(30)]
    ax_many = plotting.plot_slices(np.arange(30, dtype=float), many_groups)
    try:
        ticks = ax_many.get_xticklabels()
        assert len(ticks) == 30
        assert ticks[0].get_rotation() == 45
        assert ax_many.texts[0].get_rotation() == 90
    finally:
        plt.close(ax_many.figure)


@pytest.mark.parametrize("ordered", [False, True])
def test_plot_slices_preserves_declared_categorical_order(ordered):
    values = np.array([1.0, 2.0, 5.0, 9.0, 11.0])
    categories = ["high", "low", "unused", "mid"]
    groups = pd.Categorical(
        ["mid", "high", "low", "high", "low"],
        categories=categories,
        ordered=ordered,
    )
    expected = (
        pd.Series(values)
        .groupby(groups, observed=True, sort=True)
        .agg(["mean", "count"])
    )

    ax = plotting.plot_slices(values, groups)
    heights = np.array([patch.get_height() for patch in ax.patches])
    np.testing.assert_array_equal(heights, expected["mean"].to_numpy())
    assert [tick.get_text() for tick in ax.get_xticklabels()] == [
        "high",
        "low",
        "mid",
    ]
    assert [txt.get_text() for txt in ax.texts] == [
        f"n={int(c)}" for c in expected["count"]
    ]


def test_plot_slices_drops_non_finite_values_missing_groups_and_custom_index():
    values = np.array([2.0, np.nan, np.inf, 6.0, 4.0, -2.0])
    groups = pd.Series(
        ["b", "b", "a", None, "a", np.nan], index=[10, 20, 30, 40, 50, 60]
    )
    ax = plotting.plot_slices(values, groups)
    heights = np.array([patch.get_height() for patch in ax.patches])
    np.testing.assert_array_equal(heights, [4.0, 2.0])
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["a", "b"]
    assert [txt.get_text() for txt in ax.texts] == ["n=1", "n=1"]


def test_plot_slices_adds_zero_line_only_when_means_cross_zero():
    cross_ax = plotting.plot_slices([-1.0, 2.0, -3.0], ["a", "b", "a"])
    assert len(cross_ax.lines) == 1
    np.testing.assert_array_equal(cross_ax.lines[0].get_ydata(), [0.0, 0.0])

    pos_ax = plotting.plot_slices([1.0, 2.0], ["a", "b"])
    neg_ax = plotting.plot_slices([-1.0, -2.0], ["a", "b"])
    assert len(pos_ax.lines) == 0
    assert len(neg_ax.lines) == 0


def test_plot_slices_refuses_mismatched_and_empty_valid_inputs():
    with pytest.raises(ValueError, match="values and groups"):
        plotting.plot_slices([1.0, 2.0], ["a"])
    with pytest.raises(ValueError, match="finite value"):
        plotting.plot_slices([np.nan, 1.0], ["a", None])
    with pytest.raises(ValueError, match="finite value"):
        plotting.plot_slices([], [])


def _panel_snapshot(ax):
    lines = [line.get_xydata().copy() for line in ax.lines]
    meshes = [
        np.ma.filled(col.get_array(), np.nan)
        for col in ax.collections
        if hasattr(col, "get_array") and col.get_array() is not None
    ]
    polys = [
        col.get_paths()[0].vertices.copy()
        for col in ax.collections
        if col.get_paths()
    ]
    patches = [patch.get_xy().copy() for patch in ax.patches]
    return lines, meshes, polys, patches


def test_diagnostic_panel_supplied_axes_match_default_and_skip_tight_layout(
    predictions, monkeypatch
):
    y_true, pdfs, _ = predictions
    centers = lazy.datasets.DC1_GRID.centers
    default_fig, default_axes = plt.subplots(
        2, 2, figsize=plotting.style.figsize(width="text", aspect=0.85)
    )
    default_tight = False

    def track_default_tight(*args, **kwargs):
        nonlocal default_tight
        default_tight = True

    monkeypatch.setattr(
        plt, "subplots", lambda *a, **k: (default_fig, default_axes)
    )
    monkeypatch.setattr(default_fig, "tight_layout", track_default_tight)
    plotting.diagnostic_panel(
        y_true, centers, pdfs, point="mode", label="model"
    )
    assert default_tight
    np.testing.assert_allclose(
        default_fig.get_size_inches(),
        plotting.style.figsize(width="text", aspect=0.85),
    )
    monkeypatch.undo()

    supplied_fig, supplied_axes = plt.subplots(2, 2, figsize=(7.0, 6.0))
    supplied_fig.suptitle("caller title")
    fignums_before = set(plt.get_fignums())
    tight_called = False

    def fail_if_called(*args, **kwargs):
        nonlocal tight_called
        tight_called = True

    monkeypatch.setattr(supplied_fig, "tight_layout", fail_if_called)
    returned_fig = plotting.diagnostic_panel(
        y_true,
        centers,
        pdfs,
        point="mode",
        label="model",
        axes=supplied_axes,
    )
    assert returned_fig is supplied_fig
    assert set(plt.get_fignums()) == fignums_before
    assert not tight_called
    assert supplied_fig.axes == list(supplied_axes.ravel())
    assert supplied_fig._suptitle.get_text() == "caller title"

    for default_ax, supplied_ax in zip(
        default_fig.axes, supplied_axes.ravel(), strict=True
    ):
        d_lines, d_meshes, d_polys, d_patches = _panel_snapshot(default_ax)
        s_lines, s_meshes, s_polys, s_patches = _panel_snapshot(supplied_ax)
        assert len(d_lines) == len(s_lines)
        for dl, sl in zip(d_lines, s_lines, strict=True):
            np.testing.assert_array_equal(dl, sl)
        assert len(d_meshes) == len(s_meshes)
        for dm, sm in zip(d_meshes, s_meshes, strict=True):
            np.testing.assert_array_equal(dm, sm)
        assert len(d_polys) == len(s_polys)
        for dp, sp in zip(d_polys, s_polys, strict=True):
            np.testing.assert_array_equal(dp, sp)
        assert len(d_patches) == len(s_patches)
        for dp, sp in zip(d_patches, s_patches, strict=True):
            np.testing.assert_array_equal(dp, sp)


@pytest.mark.parametrize("shape", [(1,), (3,), (2, 3)])
def test_diagnostic_panel_refuses_wrong_number_of_axes(predictions, shape):
    y_true, pdfs, _ = predictions
    fig = plt.figure()
    count = int(np.prod(shape))
    bad_axes = np.array(
        [fig.add_subplot(1, count, i + 1) for i in range(count)], dtype=object
    ).reshape(shape)
    with pytest.raises(ValueError, match=f"4.*{count}"):
        plotting.diagnostic_panel(
            y_true, lazy.datasets.DC1_GRID.centers, pdfs, axes=bad_axes
        )


def test_diagnostic_panel_refuses_non_axes_and_mixed_figures(predictions):
    y_true, pdfs, _ = predictions
    centers = lazy.datasets.DC1_GRID.centers
    fig_a, axes_a = plt.subplots(2, 2)
    with pytest.raises(ValueError, match="4.*non-Axes"):
        plotting.diagnostic_panel(
            y_true,
            centers,
            pdfs,
            axes=[axes_a[0, 0], axes_a[0, 1], axes_a[1, 0], "not-an-axes"],
        )
    with pytest.raises(ValueError, match="distinct"):
        plotting.diagnostic_panel(
            y_true,
            centers,
            pdfs,
            axes=[axes_a[0, 0], axes_a[0, 0], axes_a[1, 0], axes_a[1, 1]],
        )
    sub_fig = plt.figure()
    try:
        top_sub, bot_sub = sub_fig.subfigures(2, 1)
        sub_axes = [
            *top_sub.subplots(1, 2).ravel(),
            *bot_sub.subplots(1, 2).ravel(),
        ]
        assert (
            plotting.diagnostic_panel(y_true, centers, pdfs, axes=sub_axes)
            is sub_fig
        )
    finally:
        plt.close(sub_fig)
    fig_b, ax_b = plt.subplots()
    assert fig_a is not fig_b
    with pytest.raises(ValueError, match="same Figure"):
        plotting.diagnostic_panel(
            y_true,
            centers,
            pdfs,
            axes=[axes_a[0, 0], axes_a[0, 1], axes_a[1, 0], ax_b],
        )


def test_plot_width_vs_error_collapses_rounding_ties_only():
    rng = np.random.default_rng(90904)
    # Homoscedastic quantile forecasts whose widths differ only by ULPs.
    q = np.linspace(0.0, 1.0, 201)
    z = stats.norm.ppf(np.clip(q, 1e-4, 1.0 - 1e-4))
    mu = rng.normal(0.0, 5.0, size=300)
    dist = distributions.QuantileDistribution(q, mu[:, None] + 0.9 * z[None, :])
    bounds = dist.interval(0.68)
    widths = bounds[:, 1] - bounds[:, 0]
    assert np.unique(widths).size > 1
    assert np.ptp(widths) > 0.0
    errors = rng.normal(0.0, 0.5, size=300)

    ax_const = plotting.plot_width_vs_error(widths, errors, n_bins=8)
    assert len(ax_const.lines[0].get_xdata()) == 1
    assert len(ax_const.collections) == 0
    np.testing.assert_allclose(
        ax_const.lines[0].get_ydata(), [np.median(np.abs(errors))]
    )

    # Bimodal rounding-jittered ties stay 2 bins (no leaked third bin).
    w_bimod = np.concatenate(
        [
            1.0 + rng.uniform(-2e-16, 2e-16, size=150),
            2.0 + rng.uniform(-2e-16, 2e-16, size=150),
        ]
    )
    e_bimod = np.concatenate([np.full(150, 0.2), np.full(150, 0.8)])
    ax_bimod = plotting.plot_width_vs_error(w_bimod, e_bimod, n_bins=10)
    assert len(ax_bimod.lines[0].get_xdata()) == 2
    np.testing.assert_allclose(ax_bimod.lines[0].get_ydata(), [0.2, 0.8])

    # Distinct small widths stay 4 bins (pure relative tolerance).
    w_small = np.repeat([1e-8, 2e-8, 3e-8, 4e-8], 20)
    e_small = np.repeat([0.1, 0.2, 0.3, 0.4], 20)
    ax_small = plotting.plot_width_vs_error(w_small, e_small, n_bins=4)
    assert len(ax_small.lines[0].get_xdata()) == 4

    # Distinct close widths separated by 1e-9 around 1.0 stay 2 bins.
    w_close = np.repeat([1.0, 1.0 + 1e-9], 40)
    e_close = np.repeat([0.3, 0.7], 40)
    ax_close = plotting.plot_width_vs_error(w_close, e_close, n_bins=4)
    assert len(ax_close.lines[0].get_xdata()) == 2
    np.testing.assert_allclose(ax_close.lines[0].get_ydata(), [0.3, 0.7])


def test_beeswarm_omits_nonfinite_attributions_and_reports_count():
    metric = lazy.interp.Metric("entropy", "entropy", "nats", directed=False)
    # 3 non-finite values: nan, +inf, -inf; 1 finite zero; 2 finite non-zero.
    vals = np.array([[[np.nan, 0.0], [np.inf, 1.0], [-np.inf, 2.0]]])
    full = np.array([[np.nan, 1.0, 2.0]])
    exp = lazy.interp.Explanation(
        "loco", (metric,), ("a", "b"), vals, full, None
    )
    drawn = exp.plot(kind="beeswarm", highlight=0)
    try:
        drawn.figure.canvas.draw()
        assert "Omitted: 3 non-finite points." in drawn.caption
        zero_texts = [
            ann.get_text()
            for ann in drawn.axes[0].texts
            if ann.get_gid() == "zero_count"
        ]
        assert zero_texts == ["0\N{MULTIPLICATION SIGN}1"]
    finally:
        plt.close(drawn.figure)

    # All-non-finite attributions render cleanly with finite axis limits.
    all_bad = lazy.interp.Explanation(
        "loco",
        (metric,),
        ("a", "b"),
        np.full((1, 2, 2), np.nan),
        np.full((1, 2), np.nan),
        None,
    )
    drawn_bad = all_bad.plot(kind="beeswarm")
    try:
        drawn_bad.figure.canvas.draw()
        assert all(np.isfinite(drawn_bad.axes[0].get_xlim()))
        assert "Omitted: 4 non-finite points." in drawn_bad.caption
    finally:
        plt.close(drawn_bad.figure)


def test_wrap_text_prefers_underscores_and_spaces_before_midword_breaks():
    font = font_manager.FontProperties(
        family=_interp_style.RC_PARAMS["font.family"],
        size=10.0,
    )
    max_pt = 150.0

    assert _figures.wrap_text("short_name", max_pt, font) == "short_name"

    snake = "very_long_astrophysical_feature_name_with_units_in_parsecs"
    wrapped_snake = _figures.wrap_text(snake, max_pt, font)
    snake_lines = wrapped_snake.split("\n")
    assert len(snake_lines) > 1
    assert "".join(snake_lines) == snake
    assert all(line.endswith("_") for line in snake_lines[:-1])

    spaced = "very long astrophysical feature name with units in parsecs"
    wrapped_spaced = _figures.wrap_text(spaced, max_pt, font)
    spaced_lines = wrapped_spaced.split("\n")
    assert len(spaced_lines) > 1
    assert " ".join(spaced_lines) == spaced

    unbroken = "supercalifragilisticexpialidociousfeaturenamewithoutseparators"
    wrapped_unbroken = _figures.wrap_text(unbroken, max_pt, font)
    unbroken_lines = wrapped_unbroken.split("\n")
    assert len(unbroken_lines) > 1
    assert "".join(unbroken_lines) == unbroken
    assert all(
        _figures.measure(line, font) <= max_pt for line in unbroken_lines
    )

    leading = "_leading_underscore_segment_name_that_wraps_across_lines"
    leading_lines = _figures.wrap_text(leading, max_pt, font).split("\n")
    assert len(leading_lines) > 1
    assert all(line != "_" for line in leading_lines)
    assert leading_lines[0].startswith("_leading")


@pytest.mark.parametrize(
    ("names", "n_members", "stage"),
    [
        (("feat_a", "feat_b", "feat_c"), None, None),
        (("feat_a",), 3, "very_long_custom_preprocessing_stage"),
        (
            (
                "photometric_redshift_colour_g_minus_r_corrected_for_extinction",
                "feat_b",
                "feat_c",
            ),
            None,
            None,
        ),
        (
            (
                "photometric_redshift_colour_g_minus_r_corrected_for_extinction",
                (
                    "spectroscopic_metallicity_iron_over_hydrogen_"
                    "aperture_corrected"
                ),
                "feat_c",
            ),
            None,
            None,
        ),
    ],
)
def test_plot_importance_wraps_column_width_title_without_clipping_or_overlap(
    names, n_members, stage
):
    rng = np.random.default_rng(0)
    exp = lazy.interp.Explanation(
        "shapley",
        lazy.interp._check_metric("crps"),
        names,
        rng.normal(size=(1, 10, len(names))),
        np.zeros((1, 10)),
        None,
        levels=("column",) * len(names),
        sources=names,
        n_members=n_members,
        stage=stage,
    )
    drawn = exp.plot()
    try:
        for dpi in (100, 300):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                drawn.figure.savefig(io.BytesIO(), format="png", dpi=dpi)
            layout_warnings = [
                str(w.message)
                for w in caught
                if "constrained_layout" in str(w.message)
            ]
            assert not layout_warnings
            renderer = drawn.figure.canvas.get_renderer()
            fig_box = drawn.figure.get_window_extent(renderer=renderer)
            st_box = drawn.figure._suptitle.get_window_extent(renderer=renderer)
            title_box = drawn.axes[0].title.get_window_extent(renderer=renderer)
            ax_box = drawn.axes[0].get_window_extent(renderer=renderer)
            assert st_box.x0 >= fig_box.x0 - 1.0
            assert st_box.x1 <= fig_box.x1 + 1.0
            assert st_box.y0 >= title_box.y1 - 1.0
            assert ax_box.width >= 0.45 * fig_box.width
            assert ax_box.height > 15.0
            tick_items = [
                (label.get_text(), label.get_window_extent(renderer=renderer))
                for label in drawn.axes[0].get_yticklabels()
            ]
            for text, box in tick_items:
                assert box.x0 >= fig_box.x0 - 1.0
                assert box.x1 <= fig_box.x1 + 1.0
                assert box.y0 >= fig_box.y0 - 1.0
                assert box.y1 <= st_box.y0 + 1.0
                lines = text.split("\n")
                raw = "".join(lines)
                assert raw in names
                if len(lines) > 1:
                    assert all(line.endswith("_") for line in lines[:-1])
            ordered = sorted(tick_items, key=lambda item: -item[1].y0)
            for (_, upper), (_, lower) in zip(
                ordered, ordered[1:], strict=False
            ):
                assert upper.y0 >= lower.y1 - 1.0
    finally:
        plt.close(drawn.figure)
