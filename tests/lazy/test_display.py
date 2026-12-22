# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey

import copy
import warnings

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.text as mpl_text
import matplotlib.transforms as mpl_transforms
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn import exceptions as sk_exceptions
from sklearn import metrics as sk_metrics
from sklearn import pipeline as sk_pipeline
from sklearn import preprocessing
import standins

import lazy
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics
from lazy import plotting
from lazy.plotting import diagnostics
from lazy.plotting import display

_REG_PANELS = (
    "actual_vs_predicted",
    "residuals",
    "pit",
    "pit_qq",
    "coverage",
    "width_vs_error",
    "laws",
    "stacked",
    "slices",
)
_CLS_PANELS = ("confusion", "reliability", "class_probabilities", "slices")
_ORD_PANELS = (
    "confusion",
    "reliability",
    "class_probabilities",
    "pit",
    "coverage",
    "slices",
)


def _artist_snapshot(ax):
    lines = [
        (
            np.asarray(line.get_xdata(), float),
            np.asarray(line.get_ydata(), float),
        )
        for line in ax.lines
    ]
    bars = [
        (
            float(p.get_x()),
            float(p.get_y()),
            float(p.get_width()),
            float(p.get_height()),
        )
        for p in ax.patches
        if hasattr(p, "get_width")
    ]
    step_paths = [
        np.asarray(p.get_path().vertices, float)
        for p in ax.patches
        if not hasattr(p, "get_width")
    ]
    offsets = [
        np.asarray(c.get_offsets(), float)
        for c in ax.collections
        if hasattr(c, "get_offsets") and len(c.get_offsets())
    ]
    images = [np.asarray(im.get_array(), float) for im in ax.images]
    return lines, bars, step_paths, offsets, images


def _assert_same_artists(ax_a, ax_b):
    snap_a = _artist_snapshot(ax_a)
    snap_b = _artist_snapshot(ax_b)
    for part_a, part_b in zip(snap_a, snap_b, strict=True):
        assert len(part_a) == len(part_b)
        for item_a, item_b in zip(part_a, part_b, strict=True):
            if isinstance(item_a, tuple):
                for arr_a, arr_b in zip(item_a, item_b, strict=True):
                    np.testing.assert_array_equal(arr_a, arr_b)
            else:
                np.testing.assert_array_equal(item_a, item_b)


def _assert_labels_and_legends(report, multi_mark_panels):
    assert report.axes_ is not None
    for name, ax in report.axes_.items():
        assert ax.get_xlabel().strip(), f"{name} missing x label"
        assert ax.get_ylabel().strip(), f"{name} missing y label"
        if name in multi_mark_panels:
            legend = ax.get_legend()
            assert legend is not None, f"{name} missing legend"
            assert len(legend.legend_handles) >= 2, (
                f"{name} legend has fewer than 2 handles"
            )


def _text_polygon(text, renderer):
    """Returns 4 display-space corners for a (possibly rotated) Text."""
    raw_rot = text.get_rotation() % 360.0
    if raw_rot % 90.0 == 0.0:
        bb = text.get_window_extent(renderer=renderer)
        if bb.width <= 0 or bb.height <= 0:
            return None
        return np.array(
            [[bb.x0, bb.y0], [bb.x1, bb.y0], [bb.x1, bb.y1], [bb.x0, bb.y1]],
            dtype=np.float64,
        )
    saved = text.get_rotation()
    try:
        text.set_rotation(0.0)
        bb0 = text.get_window_extent(renderer=renderer)
    finally:
        text.set_rotation(saved)
    if bb0.width <= 0 or bb0.height <= 0:
        return None
    px, py = text.get_transform().transform(text.get_position())
    rot = mpl_transforms.Affine2D().rotate_deg_around(px, py, saved)
    corners = np.array(
        [
            [bb0.x0, bb0.y0],
            [bb0.x1, bb0.y0],
            [bb0.x1, bb0.y1],
            [bb0.x0, bb0.y1],
        ],
        dtype=np.float64,
    )
    return rot.transform(corners)


def _polygons_overlap(p1, p2, shrink=1.0):
    """Separating-axis intersection test for two convex 2D quads."""
    for poly in (p1, p2):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            normal = np.array([-edge[1], edge[0]], dtype=np.float64)
            norm = float(np.hypot(normal[0], normal[1]))
            if norm == 0.0:
                continue
            normal /= norm
            proj1 = p1 @ normal
            proj2 = p2 @ normal
            if proj1.max() - shrink <= proj2.min() + shrink:
                return False
            if proj2.max() - shrink <= proj1.min() + shrink:
                return False
    return True


def _assert_no_text_clipping_or_overlap(fig):
    """Asserts in-view visible texts and legends fit and do not overlap."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fw, fh = fig.canvas.get_width_height()

    out_of_view_ticks = set()
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks():
                loc = tick.get_loc()
                if not (lo - 1e-9 <= loc <= hi + 1e-9):
                    out_of_view_ticks.add(id(tick.label1))
                    out_of_view_ticks.add(id(tick.label2))
        leg = ax.get_legend()
        if leg is not None:
            lb = leg.get_window_extent(renderer=renderer)
            ab = ax.get_window_extent(renderer=renderer)
            assert lb.x0 >= ab.x0 - 1.5 and lb.x1 <= ab.x1 + 1.5, (
                f"legend wider than axis: {lb.bounds} vs {ab.bounds}"
            )
            assert lb.y0 >= ab.y0 - 1.5 and lb.y1 <= ab.y1 + 1.5, (
                f"legend taller than axis: {lb.bounds} vs {ab.bounds}"
            )
            assert lb.x0 >= -1.0 and lb.x1 <= fw + 1.0
            assert lb.y0 >= -1.0 and lb.y1 <= fh + 1.0

    items = []
    # Track which texts belong to x vs y ticks of the same axes so we trim
    # empty font descender/ascender padding only on corner x/y tick pairs.
    axis_tick_info = {}
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for axis_id, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            for tick in axis.get_major_ticks():
                axis_tick_info[id(tick.label1)] = (id(ax), axis_id)
                axis_tick_info[id(tick.label2)] = (id(ax), axis_id)

    for text in fig.findobj(mpl_text.Text):
        if id(text) in out_of_view_ticks or not text.get_visible():
            continue
        s = text.get_text().strip()
        if not s:
            continue
        poly = _text_polygon(text, renderer)
        if poly is None:
            continue
        assert poly[:, 0].min() >= -1.5 and poly[:, 0].max() <= fw + 1.5, (
            f"text {s!r} clipped horizontally on ({fw}, {fh}): {poly}"
        )
        assert poly[:, 1].min() >= -1.5 and poly[:, 1].max() <= fh + 1.5, (
            f"text {s!r} clipped vertically on ({fw}, {fh}): {poly}"
        )
        items.append((s, poly, axis_tick_info.get(id(text))))

    for i in range(len(items)):
        s1, p1, info1 = items[i]
        for j in range(i + 1, len(items)):
            s2, p2, info2 = items[j]
            # House-style inward ticks sit close enough that blank font
            # ascender/descender boxes of a single axis's corner x/y tick
            # labels touch by ~3 px without overlapping glyph ink.
            same_ax_xy = (
                info1 is not None
                and info2 is not None
                and info1[0] == info2[0]
                and info1[1] != info2[1]
            )
            tol = 3.5 if same_ax_xy else 1.0
            assert not _polygons_overlap(p1, p2, shrink=tol), (
                f"texts overlap: {s1!r} and {s2!r}"
            )


def _regression_fixture(seed=74601):
    rng = np.random.default_rng(seed)
    X_tr = pd.DataFrame(rng.normal(size=(40, 2)), columns=["a", "b"])
    y_tr = X_tr["a"].to_numpy() + 0.3 * rng.normal(size=40)
    X_te = pd.DataFrame(
        rng.normal(size=(36, 2)),
        columns=["a", "b"],
        index=np.arange(100, 136),
    )
    y_te = X_te["a"].to_numpy() + 0.3 * rng.normal(size=36)
    groups = np.array(["g0", "g1", "g2"] * 12)
    return X_tr, y_tr, X_te, y_te, groups


def _classification_fixture(ordered=False, seed=74602):
    rng = np.random.default_rng(seed)
    labels = (
        np.array(["low", "mid", "high"], dtype=object)
        if ordered
        else np.array(["zeta", "alpha", "mu"], dtype=object)
    )
    X_tr = pd.DataFrame(rng.normal(size=(45, 2)), columns=["a", "b"])
    y_tr_raw = labels[rng.integers(0, 3, size=45)]
    y_tr = (
        pd.Categorical(y_tr_raw, categories=labels, ordered=True)
        if ordered
        else y_tr_raw
    )
    X_te = pd.DataFrame(
        rng.normal(size=(36, 2)),
        columns=["a", "b"],
        index=np.arange(200, 236),
    )
    y_te = labels[rng.integers(0, 3, size=36)]
    groups = np.array(["north", "south", "west"] * 12)
    return X_tr, y_tr, X_te, y_te, groups, labels


def _normal_quantile_dist(medians, sigmas):
    u_q = np.array(
        [0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999]
    )
    std_q = stats.norm.ppf(u_q)
    locs = (
        np.asarray(medians)[:, None]
        + np.asarray(sigmas)[:, None] * std_q[None, :]
    )
    return distributions.QuantileDistribution(u_q, locs)


def test_panel_constants_are_not_exported():
    assert display.__all__ == ["DiagnosticDisplay"]
    for public_name in (
        "REGRESSION_PANELS",
        "CLASSIFICATION_PANELS",
        "ORDERED_CLASSIFICATION_PANELS",
    ):
        assert not hasattr(display, public_name)
        assert not hasattr(plotting, public_name)


@pytest.mark.parametrize("kind", ["regression", "nominal", "ordered"])
def test_from_estimator_calls_predict_distribution_once_and_checks_fitted(kind):
    if kind == "regression":
        X_tr, y_tr, X_te, y_te, groups = _regression_fixture()
        unfitted = standins.HistogramStandIn(n_estimators=2, progress=False)
    else:
        ordered = kind == "ordered"
        X_tr, y_tr, X_te, y_te, groups, _ = _classification_fixture(
            ordered=ordered
        )
        unfitted = standins.HistogramStandIn(n_estimators=2, progress=False)

    unfitted_pipe = lazy.make_pipeline(preprocessing.StandardScaler(), unfitted)
    with pytest.raises(sk_exceptions.NotFittedError):
        plotting.DiagnosticDisplay.from_estimator(unfitted, X_te, y_te)
    with pytest.raises(sk_exceptions.NotFittedError):
        plotting.DiagnosticDisplay.from_estimator(unfitted_pipe, X_te, y_te)

    model = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_tr, y_tr
    )
    fit_calls = 0
    pred_calls = 0
    orig_fit = model._fit
    orig_pred = model.predict_distribution

    def count_fit(*args, **kwargs):
        nonlocal fit_calls
        fit_calls += 1
        return orig_fit(*args, **kwargs)

    def count_pred(*args, **kwargs):
        nonlocal pred_calls
        pred_calls += 1
        return orig_pred(*args, **kwargs)

    model._fit = count_fit
    model.predict_distribution = count_pred

    disp = plotting.DiagnosticDisplay.from_estimator(
        model, X_te, y_te, groups=groups
    )
    assert fit_calls == 0
    assert pred_calls == 1
    assert disp.figure_ is None
    assert disp.axes_ is None
    assert list(disp.evaluation_.rows.index) == list(X_te.index)
    assert len(disp.evaluation_.rows) == len(X_te)

    dist = orig_pred(X_te)
    disp_pred = plotting.DiagnosticDisplay.from_predictions(
        y_te, dist, groups=groups, label=model.name_
    )
    disp.plot()
    disp_pred.plot()
    try:
        assert list(disp.axes_.keys()) == list(disp_pred.axes_.keys())
        for name in disp.axes_:
            _assert_same_artists(disp.axes_[name], disp_pred.axes_[name])
        assert disp.figure_._suptitle.get_text() == model.name_
        for name, ax in disp.axes_.items():
            leg = ax.get_legend()
            if leg is not None:
                texts = [t.get_text() for t in leg.get_texts()]
                assert model.name_ not in texts, (
                    f"model name leaked into {name} legend: {texts}"
                )
        disp.figure_.canvas.draw()
    finally:
        plt.close(disp.figure_)
        plt.close(disp_pred.figure_)


def test_from_estimator_on_pipeline_makes_one_prediction_pass():
    X_tr, y_tr, X_te, y_te, groups = _regression_fixture()
    est = standins.HistogramStandIn(n_estimators=2, progress=False)
    pipe = lazy.make_pipeline(preprocessing.StandardScaler(), est).fit(
        X_tr, y_tr
    )
    pred_calls = 0
    fit_calls = 0
    orig_pred = est.predict_distribution
    orig_fit = est._fit

    def count_pred(*args, **kwargs):
        nonlocal pred_calls
        pred_calls += 1
        return orig_pred(*args, **kwargs)

    def count_fit(*args, **kwargs):
        nonlocal fit_calls
        fit_calls += 1
        return orig_fit(*args, **kwargs)

    est.predict_distribution = count_pred
    est._fit = count_fit

    disp = plotting.DiagnosticDisplay.from_estimator(
        pipe, X_te, y_te, grid="native", groups=groups
    )
    assert fit_calls == 0
    assert pred_calls == 1
    assert disp.task == "regression"
    assert disp.classes_ is None
    assert list(disp.evaluation_.rows.index) == list(X_te.index)
    assert disp.evaluation_.summary["model"].iloc[0] == pipe.name_
    disp.plot()
    try:
        disp.figure_.canvas.draw()
    finally:
        plt.close(disp.figure_)


def test_from_estimator_on_pipeline_without_name_inherits_final_name():
    X_tr, y_tr, X_te, y_te, _ = _regression_fixture()

    class _NoNamePipe(sk_pipeline.Pipeline):
        def predict_distribution(self, X):
            return self.steps[-1][1].predict_distribution(
                self.steps[0][1].transform(X)
            )

    sk_pipe = _NoNamePipe(
        [
            ("scaler", preprocessing.StandardScaler()),
            ("est", standins.HistogramStandIn(n_estimators=2, progress=False)),
        ]
    ).fit(X_tr, y_tr)
    sk_disp = plotting.DiagnosticDisplay.from_estimator(sk_pipe, X_te, y_te)
    assert (
        sk_disp.evaluation_.summary["model"].iloc[0]
        == sk_pipe.steps[-1][1].name_
    )


@pytest.mark.parametrize("kind", ["regression", "nominal", "ordered"])
def test_single_panel_matches_report_and_checks_labels_and_legends(kind):
    if kind == "regression":
        X_tr, y_tr, X_te, y_te, groups = _regression_fixture()
        model = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
            X_tr, y_tr
        )
        expected_panels = _REG_PANELS
        multi_mark = set(_REG_PANELS) - {"slices", "actual_vs_predicted"}
    else:
        ordered = kind == "ordered"
        X_tr, y_tr, X_te, y_te, groups, _ = _classification_fixture(
            ordered=ordered
        )
        model = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
            X_tr, y_tr
        )
        expected_panels = _ORD_PANELS if ordered else _CLS_PANELS
        multi_mark = {"reliability", "class_probabilities"}
        if ordered:
            multi_mark |= {"pit", "coverage"}

    dist = model.predict_distribution(X_te)
    disp = plotting.DiagnosticDisplay.from_predictions(
        y_te, dist, groups=groups, label=model.name_
    )
    disp.plot()
    try:
        assert tuple(disp.axes_.keys()) == expected_panels
        _assert_labels_and_legends(disp, multi_mark)
        disp.figure_.canvas.draw()
        for name in expected_panels:
            fig_single, ax_single = plt.subplots()
            try:
                single_disp = disp.plot(name, axes=ax_single)
                assert single_disp is disp
                assert disp.figure_ is fig_single
                assert list(disp.axes_.keys()) == [name]
                ref = plotting.DiagnosticDisplay.from_predictions(
                    y_te, dist, groups=groups, label=model.name_
                ).plot()
                try:
                    _assert_same_artists(ax_single, ref.axes_[name])
                finally:
                    plt.close(ref.figure_)
            finally:
                plt.close(fig_single)
    finally:
        plt.close(disp.figure_)


def test_direct_computation_regression_panels_and_options():
    rng = np.random.default_rng(74611)
    n = 240
    y = rng.gamma(2.0, 1.0, size=n)
    sig = 0.1 * (1.0 + y)
    medians = y + rng.normal(0.0, 0.5 * sig)
    dist = _normal_quantile_dist(medians, sig)
    custom_grid = grid_lib.Grid.linear(
        0.0, float(y.max() + 2.0), 60, normalization="histogram"
    )
    groups = np.array(["g0", "g1", "g2", "g3"] * (n // 4))

    # point="mean", scale="1+y", custom grid, levels=(0.5, 0.9)
    disp = plotting.DiagnosticDisplay.from_predictions(
        y,
        dist,
        grid=custom_grid,
        point="mean",
        scale="1+y",
        levels=(0.5, 0.9),
        groups=groups,
        random_state=7,
    )
    expected_ev = metrics.evaluate(
        y,
        dist,
        point="mean",
        y_grid=custom_grid,
        scale="1+y",
        levels=(0.5, 0.9),
        random_state=7,
        rows=True,
    )
    pd.testing.assert_frame_equal(disp.evaluation_.rows, expected_ev.rows)
    expected_pred = dist.on_grid(custom_grid)
    expected_point = metrics.grid_point_estimate(
        custom_grid, expected_pred, "mean"
    )
    unscaled_err = np.abs(expected_point - y)
    row = int(diagnostics._rows_to_draw(n, None, 1, 7)[0])

    disp.plot()
    try:
        # actual_vs_predicted uses point="mean"
        fig_ref, ax_ref = plt.subplots()
        diagnostics.plot_actual_vs_predicted(
            y, expected_point, ax=ax_ref, outlier_lines=True
        )
        _assert_same_artists(disp.axes_["actual_vs_predicted"], ax_ref)
        plt.close(fig_ref)

        # residuals uses scale="1+y"
        fig_ref, ax_ref = plt.subplots()
        diagnostics.plot_residuals(y, expected_point, ax=ax_ref, scale="1+y")
        _assert_same_artists(disp.axes_["residuals"], ax_ref)
        plt.close(fig_ref)

        # pit & pit_qq match direct evaluate PIT
        expected_pit = expected_ev.rows["pit"].to_numpy()
        fig_ref, ax_ref = plt.subplots()
        diagnostics.plot_pit(expected_pit, ax=ax_ref)
        _assert_same_artists(disp.axes_["pit"], ax_ref)
        plt.close(fig_ref)

        fig_ref, ax_ref = plt.subplots()
        diagnostics.plot_pit_qq(expected_pit, ax=ax_ref)
        _assert_same_artists(disp.axes_["pit_qq"], ax_ref)
        plt.close(fig_ref)

        # coverage matches pit_coverage
        nominal = np.linspace(0.0, 1.0, 101)
        np.testing.assert_array_equal(
            disp.axes_["coverage"].lines[0].get_ydata(),
            metrics.pit_coverage(expected_pit, nominal),
        )

        # width_vs_error uses FIRST level (0.5) and UNSCALED |y_pred - y_true|
        expected_width_grid = expected_ev.rows["width_0.5"].to_numpy()
        fig_ref, ax_ref = plt.subplots()
        diagnostics.plot_width_vs_error(
            expected_width_grid, unscaled_err, ax=ax_ref
        )
        _assert_same_artists(disp.axes_["width_vs_error"], ax_ref)
        assert disp.axes_["width_vs_error"].get_xlabel() == "50% interval width"
        plt.close(fig_ref)

        # laws uses custom grid and names drawn row in title
        fig_ref, ax_ref = plt.subplots()
        diagnostics.plot_pdfs(
            custom_grid,
            expected_pred[row : row + 1],
            y_true=y[row : row + 1],
            indices=[0],
            axes=ax_ref,
        )
        _assert_same_artists(disp.axes_["laws"], ax_ref)
        assert f"(row {row})" in disp.axes_["laws"].get_title()
        plt.close(fig_ref)

        # stacked uses custom grid (1-ULP diff from re-normalizing the 1-row
        # chunk-averaged density inside plot_stacked_pdfs).
        fig_ref, ax_ref = plt.subplots()
        diagnostics.plot_stacked_pdfs(
            custom_grid, expected_pred, y_true=y, ax=ax_ref
        )
        snap_a = _artist_snapshot(disp.axes_["stacked"])
        snap_b = _artist_snapshot(ax_ref)
        for part_a, part_b in zip(snap_a, snap_b, strict=True):
            assert len(part_a) == len(part_b)
            for item_a, item_b in zip(part_a, part_b, strict=True):
                if isinstance(item_a, tuple):
                    for arr_a, arr_b in zip(item_a, item_b, strict=True):
                        np.testing.assert_allclose(
                            arr_a, arr_b, rtol=1e-14, atol=1e-15
                        )
                else:
                    np.testing.assert_allclose(
                        item_a, item_b, rtol=1e-14, atol=1e-15
                    )
        plt.close(fig_ref)

        # slices matches direct pandas groupby mean
        expected_slices = (
            expected_ev.rows["crps"]
            .reset_index(drop=True)
            .groupby(pd.Series(groups), observed=True, sort=True)
            .mean()
            .to_numpy()
        )
        bar_heights = np.array(
            [p.get_height() for p in disp.axes_["slices"].patches]
        )
        np.testing.assert_allclose(bar_heights, expected_slices, atol=1e-12)
    finally:
        plt.close(disp.figure_)


def test_random_state_and_generator_match_evaluate():
    # Point-mass distribution so PIT randomization depends on random_state.
    n = 300
    edges = np.array([0.0, 0.5, 0.5, 1.0])
    masses = np.tile(np.array([0.2, 0.5, 0.3]), (n, 1))
    hist = distributions.HistogramDistribution(edges, masses)
    y = np.full(n, 0.5)
    y[:40] = 0.5

    d1 = plotting.DiagnosticDisplay.from_predictions(y, hist, random_state=1)
    d2 = plotting.DiagnosticDisplay.from_predictions(y, hist, random_state=2)
    assert not np.array_equal(
        d1.evaluation_.rows["pit"].to_numpy(),
        d2.evaluation_.rows["pit"].to_numpy(),
    )

    disp_gen = plotting.DiagnosticDisplay.from_predictions(
        y, hist, random_state=np.random.default_rng(5)
    )
    ev_gen = metrics.evaluate(
        y, hist, random_state=np.random.default_rng(5), rows=True
    )
    np.testing.assert_array_equal(
        disp_gen.evaluation_.rows["pit"].to_numpy(),
        ev_gen.rows["pit"].to_numpy(),
    )


def test_width_vs_error_grid_none_uses_native_ppf_and_unscaled_error():
    rng = np.random.default_rng(74615)
    n = 240
    y = rng.gamma(2.0, 1.0, size=n)
    sig = 0.1 * (1.0 + y)
    dist = _normal_quantile_dist(y + rng.normal(0.0, 0.5 * sig), sig)
    disp = plotting.DiagnosticDisplay.from_predictions(
        y, dist, scale="1+y", levels=(0.5, 0.9)
    ).plot("width_vs_error")
    try:
        expected_w = dist.ppf([0.75])[:, 0] - dist.ppf([0.25])[:, 0]
        expected_e = np.abs(dist.ppf([0.5])[:, 0] - y)
        fig_ref, ax_ref = plt.subplots()
        diagnostics.plot_width_vs_error(expected_w, expected_e, ax=ax_ref)
        _assert_same_artists(disp.axes_["width_vs_error"], ax_ref)
        assert disp.axes_["width_vs_error"].get_xlabel() == "50% interval width"
        plt.close(fig_ref)
    finally:
        plt.close(disp.figure_)


def test_laws_and_stacked_outlier_resistance_and_single_row_memory(
    monkeypatch,
):
    rng = np.random.default_rng(74612)
    # 399 narrow forecasts spanning 0..9 + 1 huge outlier (sd=333)
    medians = np.concatenate([np.linspace(0.5, 9.0, 399), [4.0]])
    sigmas = np.concatenate([np.full(399, 0.05), [333.0]])
    dist = _normal_quantile_dist(medians, sigmas)
    y = medians + np.concatenate([rng.normal(0.0, 0.05, size=399), [0.0]])

    row_counts = []
    orig_on_grid = distributions.QuantileDistribution.on_grid

    def spy_on_grid(self, g):
        row_counts.append(len(self))
        return orig_on_grid(self, g)

    monkeypatch.setattr(
        distributions.QuantileDistribution, "on_grid", spy_on_grid
    )
    disp = plotting.DiagnosticDisplay.from_predictions(y, dist, random_state=3)
    disp.plot(["laws", "stacked"])
    try:
        laws_peak = (
            disp.axes_["laws"].patches[0].get_path().vertices[:, 1].max()
        )
        stacked_peak = (
            disp.axes_["stacked"].patches[0].get_path().vertices[:, 1].max()
        )
        assert laws_peak > 5.0
        assert stacked_peak > 0.09
        assert disp._laws_pdf is not None and disp._laws_pdf.shape[0] == 1
        assert (
            disp._stacked_mean is not None and disp._stacked_mean.shape[0] == 1
        )
        assert row_counts[0] == 1
        before_replot = len(row_counts)
    finally:
        plt.close(disp.figure_)

    disp.plot(["laws", "stacked"])
    plt.close(disp.figure_)
    assert len(row_counts) == before_replot

    # Single-row laws resolves narrow peaks cleanly even with wide medians.
    narrow_only = _normal_quantile_dist(
        np.linspace(0.0, 9.0, 400), np.full(400, 0.05)
    )
    y_narrow = np.linspace(0.0, 9.0, 400)
    disp_n = plotting.DiagnosticDisplay.from_predictions(
        y_narrow, narrow_only, random_state=2
    )
    disp_n.plot("laws")
    try:
        peak = disp_n.axes_["laws"].patches[0].get_path().vertices[:, 1].max()
        assert peak > 5.0
        assert disp_n._laws_grid.edges.size >= 100
    finally:
        plt.close(disp_n.figure_)

    # Centered narrow forecasts plus one sd=333 outlier preserve the peak.
    centered = _normal_quantile_dist(
        np.zeros(200), np.concatenate([np.full(199, 0.05), [333.0]])
    )
    disp_c = plotting.DiagnosticDisplay.from_predictions(
        np.zeros(200), centered
    ).plot("stacked")
    try:
        c_peak = (
            disp_c.axes_["stacked"].patches[0].get_path().vertices[:, 1].max()
        )
        assert c_peak > 5.0
    finally:
        plt.close(disp_c.figure_)

    # Histogram [0, 1] with y_true = 4 keeps truth visible on both panels.
    h_dist = distributions.HistogramDistribution(
        np.array([0.0, 0.5, 1.0]), np.tile(np.array([0.4, 0.6]), (10, 1))
    )
    disp_h = plotting.DiagnosticDisplay.from_predictions(
        np.full(10, 4.0), h_dist
    )
    disp_h.plot(["laws", "stacked"])
    try:
        assert disp_h.axes_["laws"].get_xlim()[1] >= 4.0
        assert disp_h.axes_["stacked"].get_xlim()[1] >= 4.0
    finally:
        plt.close(disp_h.figure_)


def test_direct_computation_classification_and_bool_int_and_no_repeat_warning():
    # Permuted integer classes, unseen="floor", drawn row != 0.
    classes = np.array([30, 10, 20], dtype=int)
    probs = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],
            [0.2, 0.2, 0.6],
            [0.6, 0.3, 0.1],
            [0.1, 0.6, 0.3],
            [0.2, 0.1, 0.7],
        ],
        dtype=np.float64,
    )
    cat_dist = distributions.CategoricalDistribution(
        probs, classes, ordered=False
    )
    y_cls = np.array([30, 10, 99, 20, 10, 20], dtype=int)
    cls_groups = np.array(["a", "a", "b", "b", "a", "b"])
    with pytest.warns(lazy.LazyWarning, match="outside the classes"):
        cls_disp = plotting.DiagnosticDisplay.from_predictions(
            y_cls, cat_dist, unseen="floor", groups=cls_groups, random_state=3
        )
    # Copy check on classes_
    saved_cls = cat_dist.classes.copy()
    cls_disp.classes_[0] = -999
    np.testing.assert_array_equal(cat_dist.classes, saved_cls)
    cls_disp.classes_[0] = saved_cls[0]

    drawn_row = int(diagnostics._rows_to_draw(len(y_cls), None, 1, 3)[0])
    assert drawn_row != 0

    # Second plot("reliability") emits zero warnings (cached class codes).
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cls_disp.plot(
            ["confusion", "reliability", "class_probabilities", "slices"]
        )
        plt.close(cls_disp.figure_)
        cls_disp.plot("reliability")
        plt.close(cls_disp.figure_)
    assert not [w for w in caught if issubclass(w.category, lazy.LazyWarning)]

    cls_disp.plot(["confusion", "reliability", "class_probabilities", "slices"])
    try:
        cm_img = np.asarray(cls_disp.axes_["confusion"].images[0].get_array())
        expected_cm = sk_metrics.confusion_matrix(
            y_cls,
            cls_disp.evaluation_.rows["y_pred"].to_numpy(),
            labels=classes,
        )
        np.testing.assert_array_equal(cm_img, expected_cm)
        assert "(1 unseen omitted)" in cls_disp.axes_["confusion"].get_title()

        with pytest.warns(lazy.LazyWarning, match="outside the classes"):
            rel_table = metrics.reliability(
                y_cls, probs, classes, unseen="floor"
            )
        order = np.argsort(rel_table["confidence"].to_numpy(), kind="mergesort")
        rel_line = cls_disp.axes_["reliability"].lines[1]
        np.testing.assert_array_equal(
            rel_line.get_xdata(), rel_table["confidence"].to_numpy()[order]
        )
        np.testing.assert_array_equal(
            rel_line.get_ydata(), rel_table["accuracy"].to_numpy()[order]
        )
        ece_ev = float(
            metrics.evaluate(y_cls, cat_dist, metrics=["ece"], unseen="floor")[
                "ece"
            ].iloc[0]
        )
        ece_from_plot = float(
            np.sum(
                rel_table["n"].to_numpy()
                * np.abs(
                    rel_table["accuracy"].to_numpy()
                    - rel_table["confidence"].to_numpy()
                )
            )
            / len(y_cls)
        )
        np.testing.assert_allclose(ece_from_plot, ece_ev, atol=1e-15)

        # class_probabilities matches drawn_row (NOT row 0)
        bar_h = np.array(
            [
                p.get_height()
                for p in cls_disp.axes_["class_probabilities"].patches
            ]
        )
        np.testing.assert_array_equal(bar_h, cat_dist.probabilities[drawn_row])
        assert (
            f"(row {drawn_row})"
            in cls_disp.axes_["class_probabilities"].get_title()
        )
        truth_lines = cls_disp.axes_["class_probabilities"].lines
        expected_pos = int(np.flatnonzero(classes == y_cls[drawn_row])[0])
        assert truth_lines[-1].get_xdata()[0] == expected_pos
    finally:
        plt.close(cls_disp.figure_)

    # Bool labels vs int classes AND int labels vs bool classes.
    int_dist = distributions.CategoricalDistribution(probs, np.array([0, 1, 2]))
    disp_bool = plotting.DiagnosticDisplay.from_predictions(
        np.array([False, True, False, True, False, True]), int_dist
    ).plot()
    plt.close(disp_bool.figure_)

    bool_dist = distributions.CategoricalDistribution(
        probs[:, :2], np.array([False, True])
    )
    disp_int = plotting.DiagnosticDisplay.from_predictions(
        np.array([0, 1, 0, 1, 0, 1]), bool_dist
    ).plot()
    plt.close(disp_int.figure_)

    # Ordered classes coverage and slices.
    X_ord_tr, y_ord_tr, X_ord_te, y_ord_te, ord_groups, _ = (
        _classification_fixture(ordered=True)
    )
    ord_model = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_ord_tr, y_ord_tr
    )
    ord_disp = plotting.DiagnosticDisplay.from_estimator(
        ord_model, X_ord_te, y_ord_te, groups=ord_groups
    ).plot(["coverage", "slices"])
    try:
        nominal = np.linspace(0.0, 1.0, 101)
        expected_ord_cov = metrics.pit_coverage(
            ord_disp.evaluation_.rows["pit"].to_numpy(), nominal
        )
        np.testing.assert_array_equal(
            ord_disp.axes_["coverage"].lines[0].get_ydata(), expected_ord_cov
        )
        expected_ord_slices = (
            ord_disp.evaluation_.rows["rps"]
            .reset_index(drop=True)
            .groupby(pd.Series(ord_groups), observed=True, sort=True)
            .mean()
            .to_numpy()
        )
        bar_heights = np.array(
            [p.get_height() for p in ord_disp.axes_["slices"].patches]
        )
        np.testing.assert_allclose(bar_heights, expected_ord_slices, atol=1e-12)
    finally:
        plt.close(ord_disp.figure_)


def test_default_report_omits_slices_without_groups_and_width_without_levels():
    X_tr, y_tr, X_te, y_te, _ = _regression_fixture()
    reg = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_tr, y_tr
    )
    disp = plotting.DiagnosticDisplay.from_estimator(reg, X_te, y_te).plot()
    try:
        assert "slices" not in disp.axes_
        assert tuple(disp.axes_.keys()) == _REG_PANELS[:-1]
    finally:
        plt.close(disp.figure_)

    disp_nl = plotting.DiagnosticDisplay.from_predictions(
        y_te, reg.predict_distribution(X_te), levels=()
    ).plot()
    try:
        assert "width_vs_error" not in disp_nl.axes_
        assert tuple(disp_nl.axes_.keys()) == tuple(
            n for n in _REG_PANELS if n not in {"width_vs_error", "slices"}
        )
    finally:
        plt.close(disp_nl.figure_)
    with pytest.raises(ValueError, match="levels"):
        disp_nl.plot("width_vs_error")


def test_existing_axes_labels_are_preserved():
    X_tr, y_tr, X_te, y_te, _ = _regression_fixture()
    reg = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_tr, y_tr
    )
    reg_disp = plotting.DiagnosticDisplay.from_estimator(reg, X_te, y_te)
    for panel in ("coverage", "residuals", "width_vs_error", "laws"):
        fig, ax = plt.subplots()
        try:
            ax.plot([0, 1], [0, 1], label="my line")
            ax.plot([0, 1], [1, 0], label="other")
            reg_disp.plot(panel, axes=ax)
            assert ax.lines[0].get_label() == "my line"
            assert ax.lines[1].get_label() == "other"
            legend_labels = [t.get_text() for t in ax.get_legend().get_texts()]
            assert "my line" in legend_labels
            assert "other" in legend_labels
        finally:
            plt.close(fig)

    X_ct, y_ct, X_ce, y_ce, _, _ = _classification_fixture(ordered=False)
    clf = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_ct, y_ct
    )
    clf_disp = plotting.DiagnosticDisplay.from_estimator(clf, X_ce, y_ce)
    fig, ax = plt.subplots()
    try:
        ax.plot([0, 1], [0, 1], label="my line")
        ax.plot([0, 1], [1, 0], label="other")
        clf_disp.plot("reliability", axes=ax)
        assert ax.lines[0].get_label() == "my line"
        assert ax.lines[1].get_label() == "other"
        legend_labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "ideal" in legend_labels
        assert "model" in legend_labels
    finally:
        plt.close(fig)


def test_from_estimator_validates_before_predicting():
    X_tr, y_tr, X_te, y_te, groups = _regression_fixture()
    reg = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_tr, y_tr
    )
    pred_calls = 0
    orig_reg_pred = reg.predict_distribution

    def count_reg(*args, **kwargs):
        nonlocal pred_calls
        pred_calls += 1
        return orig_reg_pred(*args, **kwargs)

    reg.predict_distribution = count_reg
    for kwargs, err_y in (
        ({"levels": (2.0,)}, y_te),
        ({"scale": "zz"}, y_te),
        ({"point": "zz"}, y_te),
        ({"groups": groups[:3]}, y_te),
        ({"unseen": "floor"}, y_te),
        ({}, y_te[:3]),
    ):
        with pytest.raises(ValueError):
            plotting.DiagnosticDisplay.from_estimator(
                reg, X_te, err_y, **kwargs
            )
    assert pred_calls == 0

    X_ct, y_ct, X_ce, y_ce, _, _ = _classification_fixture(ordered=False)
    clf = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_ct, y_ct
    )
    clf_calls = 0
    orig_clf_pred = clf.predict_distribution

    def count_clf(*args, **kwargs):
        nonlocal clf_calls
        clf_calls += 1
        return orig_clf_pred(*args, **kwargs)

    clf.predict_distribution = count_clf
    for kwargs in (
        {"grid": "native"},
        {"scale": "1+y"},
        {"point": "mean"},
        {"levels": (2.0,)},
    ):
        with pytest.raises(ValueError):
            plotting.DiagnosticDisplay.from_estimator(clf, X_ce, y_ce, **kwargs)
    assert clf_calls == 0


def test_unusable_panels_omit_with_one_warning_and_close_figure_on_failure(
    monkeypatch,
):
    before = set(plt.get_fignums())

    # scale="1+y" with y_true <= -1
    X_tr, y_tr, X_te, y_te, _ = _regression_fixture()
    reg = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_tr, y_tr
    )
    y_neg = y_te.copy()
    y_neg[0] = -2.0
    disp_neg = plotting.DiagnosticDisplay.from_predictions(
        y_neg, reg.predict_distribution(X_te), scale="1+y"
    )
    with pytest.warns(lazy.LazyWarning, match="residuals") as record:
        disp_neg.plot()
    assert len(record) == 1
    assert "residuals" not in disp_neg.axes_
    plt.close(disp_neg.figure_)
    with pytest.raises(ValueError, match="residuals"):
        disp_neg.plot("residuals")
    assert set(plt.get_fignums()) == before

    # groups=[None]*n
    disp_none_grp = plotting.DiagnosticDisplay.from_predictions(
        y_te, reg.predict_distribution(X_te), groups=[None] * len(y_te)
    )
    with pytest.warns(lazy.LazyWarning, match="slices") as record:
        disp_none_grp.plot()
    assert len(record) == 1
    assert "slices" not in disp_none_grp.axes_
    plt.close(disp_none_grp.figure_)

    # All unseen labels on ordered classifier
    cat_ord = distributions.CategoricalDistribution(
        np.array([[0.6, 0.4], [0.3, 0.7]]), np.array(["a", "b"]), ordered=True
    )
    with pytest.warns(lazy.LazyWarning, match="outside the classes"):
        disp_unseen = plotting.DiagnosticDisplay.from_predictions(
            np.array(["x", "y"], dtype=object),
            cat_ord,
            unseen="floor",
            groups=["g1", "g2"],
        )
    with pytest.warns(lazy.LazyWarning, match="confusion") as record:
        disp_unseen.plot()
    assert len(record) == 1
    assert set(disp_unseen.axes_.keys()) == {
        "reliability",
        "class_probabilities",
    }
    plt.close(disp_unseen.figure_)
    assert set(plt.get_fignums()) == before

    # Exception during draw closes own figure, leaves caller figure open.
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(diagnostics, "plot_pit", boom)
    with pytest.raises(RuntimeError, match="boom"):
        disp_neg.plot("pit")
    assert set(plt.get_fignums()) == before

    fig_caller, ax_caller = plt.subplots()
    try:
        with pytest.raises(RuntimeError, match="boom"):
            disp_neg.plot("pit", axes=ax_caller)
        assert fig_caller.number in plt.get_fignums()
    finally:
        plt.close(fig_caller)


def test_confusion_math_text_rotation_and_many_classes():
    rng = np.random.default_rng(74613)
    # Invalid mathtext label $\q$ renders cleanly with parse_math=False.
    classes_math = np.array([r"$\q$", "ok"], dtype=object)
    dist_math = distributions.CategoricalDistribution(
        np.array([[0.8, 0.2], [0.3, 0.7]]), classes_math
    )
    disp_m = plotting.DiagnosticDisplay.from_predictions(
        classes_math, dist_math
    ).plot("confusion")
    try:
        disp_m.figure_.canvas.draw()
    finally:
        plt.close(disp_m.figure_)

    # 12 classes omit cell text and rotate x-tick labels.
    cls12 = np.array([f"class number {i}" for i in range(12)], dtype=object)
    p12 = rng.dirichlet(np.ones(12), size=120)
    y12 = cls12[rng.integers(0, 12, size=120)]
    dist12 = distributions.CategoricalDistribution(p12, cls12)
    disp12 = plotting.DiagnosticDisplay.from_predictions(y12, dist12).plot(
        "confusion"
    )
    try:
        assert len(disp12.axes_["confusion"].texts) == 0
        assert all(
            t.get_rotation() > 0
            for t in disp12.axes_["confusion"].get_xticklabels()
        )
        disp12.figure_.canvas.draw()
    finally:
        plt.close(disp12.figure_)


def test_default_reports_have_no_clipped_or_overlapping_text():
    rng = np.random.default_rng(74614)
    n = 400
    y_reg = rng.gamma(2.0, 1.0, size=n)
    sig = 0.1 * (1.0 + y_reg)
    q_reg = _normal_quantile_dist(y_reg + rng.normal(0.0, 0.5 * sig), sig)
    grp = np.array(["group_a", "group_b", "group_c", "group_d"] * (n // 4))
    label = "geometric(tabpfn:v3.5, tabicl:v2)"

    for use_house in (False, True):
        with plt.rc_context():
            if use_house:
                plotting.use_style()
            disp_r = plotting.DiagnosticDisplay.from_predictions(
                y_reg, q_reg, scale="1+y", groups=grp, label=label
            ).plot()
            try:
                _assert_no_text_clipping_or_overlap(disp_r.figure_)
            finally:
                plt.close(disp_r.figure_)

            ord_cls = np.array(["low", "medium", "high"], dtype=object)
            cat_ord = distributions.CategoricalDistribution(
                rng.dirichlet([2.0, 2.0, 2.0], size=n), ord_cls, ordered=True
            )
            disp_o = plotting.DiagnosticDisplay.from_predictions(
                ord_cls[rng.integers(0, 3, size=n)],
                cat_ord,
                groups=grp,
                label=label,
            ).plot()
            try:
                _assert_no_text_clipping_or_overlap(disp_o.figure_)
            finally:
                plt.close(disp_o.figure_)

    nom_cls = np.array(
        ["star", "galaxy", "quasar", "unknown object"], dtype=object
    )
    cat_nom = distributions.CategoricalDistribution(
        rng.dirichlet([2.0, 2.0, 2.0, 2.0], size=n), nom_cls
    )
    disp_n = plotting.DiagnosticDisplay.from_predictions(
        nom_cls[rng.integers(0, 4, size=n)], cat_nom, groups=grp, label=label
    ).plot()
    try:
        _assert_no_text_clipping_or_overlap(disp_n.figure_)
    finally:
        plt.close(disp_n.figure_)

    cls12 = np.array([f"class number {i}" for i in range(12)], dtype=object)
    cat12 = distributions.CategoricalDistribution(
        rng.dirichlet(np.ones(12), size=n), cls12
    )
    disp_12 = plotting.DiagnosticDisplay.from_predictions(
        cls12[rng.integers(0, 12, size=n)], cat12, groups=grp, label=label
    ).plot()
    try:
        _assert_no_text_clipping_or_overlap(disp_12.figure_)
    finally:
        plt.close(disp_12.figure_)


def test_mixed_type_unseen_label_renders_confusion_and_classification_panels():
    classes = np.array(["a", "b"], dtype=object)
    probs = np.array([[0.8, 0.2], [0.7, 0.3], [0.1, 0.9]], dtype=np.float64)
    cat_dist = distributions.CategoricalDistribution(
        probs, classes, ordered=False
    )
    y_true = np.array(["a", 99, "b"], dtype=object)
    with pytest.warns(lazy.LazyWarning, match="outside the classes"):
        disp = plotting.DiagnosticDisplay.from_predictions(
            y_true, cat_dist, unseen="floor", random_state=1
        )
    disp.plot(["confusion", "reliability", "class_probabilities"])
    try:
        cm_img = np.asarray(disp.axes_["confusion"].images[0].get_array())
        np.testing.assert_array_equal(cm_img, np.array([[1, 0], [0, 1]]))
        disp.figure_.canvas.draw()
    finally:
        plt.close(disp.figure_)


def test_agg_render_across_continuous_variants_and_options():
    rng = np.random.default_rng(74603)
    n = 20
    y = rng.uniform(0.2, 1.8, size=n)
    hist_atom = distributions.HistogramDistribution(
        np.array([0.0, 0.5, 0.5, 1.5, 2.0]), rng.uniform(0.1, 1.0, size=(n, 4))
    )
    quant = distributions.QuantileDistribution(
        np.array([0.1, 0.3, 0.5, 0.7, 0.9]),
        np.sort(rng.uniform(0.0, 2.0, size=(n, 5)), axis=1),
    )
    mix = distributions.MixtureDistribution((hist_atom, quant), [0.4, 0.6])
    trap_grid = grid_lib.Grid.linear(0.0, 2.0, 25, normalization="trapezoid")

    for dist, kwargs in (
        (hist_atom, {"scale": "1+y"}),
        (quant, {"levels": (0.8,)}),
        (mix, {"grid": trap_grid}),
    ):
        disp = plotting.DiagnosticDisplay.from_predictions(y, dist, **kwargs)
        disp.plot()
        try:
            disp.figure_.canvas.draw()
            if kwargs.get("scale") == "1+y":
                legend = disp.axes_["actual_vs_predicted"].get_legend()
                assert legend is not None
                assert len(legend.legend_handles) == 2
        finally:
            plt.close(disp.figure_)


def test_validation_errors():
    X_tr, y_tr, X_te, y_te, groups = _regression_fixture()
    reg = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_tr, y_tr
    )
    reg_disp = plotting.DiagnosticDisplay.from_estimator(reg, X_te, y_te)
    with pytest.raises(ValueError, match="actual_vs_predicted"):
        reg_disp.plot("bogus")
    with pytest.raises(ValueError, match="actual_vs_predicted"):
        reg_disp.plot("confusion")
    with pytest.raises(ValueError, match="groups"):
        reg_disp.plot("slices")
    with pytest.raises(ValueError, match="non-empty"):
        reg_disp.plot([])
    with pytest.raises(ValueError, match="duplicate"):
        reg_disp.plot(["pit", "pit"])

    fig_a, ax_a = plt.subplots(1, 2)
    fig_b, ax_b = plt.subplots()
    try:
        with pytest.raises(ValueError, match="2.*1"):
            reg_disp.plot(["pit", "pit_qq"], axes=ax_a[0])
        with pytest.raises(ValueError, match="non-Axes"):
            reg_disp.plot(["pit", "pit_qq"], axes=[ax_a[0], "bad"])
        with pytest.raises(ValueError, match="distinct"):
            reg_disp.plot(["pit", "pit_qq"], axes=[ax_a[0], ax_a[0]])
        with pytest.raises(ValueError, match="same Figure"):
            reg_disp.plot(["pit", "pit_qq"], axes=[ax_a[0], ax_b])
    finally:
        plt.close(fig_a)
        plt.close(fig_b)

    with pytest.raises(ValueError, match="groups"):
        plotting.DiagnosticDisplay.from_estimator(
            reg, X_te, y_te, groups=groups[:3]
        )
    with pytest.raises(TypeError, match="y_pred"):
        plotting.DiagnosticDisplay.from_predictions(y_te, np.zeros_like(y_te))

    X_ct, y_ct, X_ce, y_ce, _, _ = _classification_fixture(ordered=False)
    clf = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_ct, y_ct
    )
    with pytest.raises(ValueError, match="regression"):
        plotting.DiagnosticDisplay.from_estimator(
            clf, X_ce, y_ce, grid=grid_lib.Grid.linear(0.0, 1.0, 5)
        )
    clf_disp = plotting.DiagnosticDisplay.from_estimator(clf, X_ce, y_ce)
    with pytest.raises(ValueError, match="confusion"):
        clf_disp.plot("pit")


def test_forecast_is_unchanged_after_from_predictions_and_plot():
    rng = np.random.default_rng(74604)
    n = 12
    y = rng.uniform(0.1, 1.9, size=n)
    hist = distributions.HistogramDistribution(
        np.array([0.0, 0.5, 1.0, 2.0]), rng.uniform(0.1, 1.0, size=(n, 3))
    )
    quant = distributions.QuantileDistribution(
        np.array([0.1, 0.5, 0.9]),
        np.sort(rng.uniform(0.0, 2.0, size=(n, 3)), axis=1),
    )
    mix = distributions.MixtureDistribution((hist, quant), [0.5, 0.5])
    cat = distributions.CategoricalDistribution(
        np.tile(np.array([0.2, 0.5, 0.3]), (n, 1)),
        np.array(["a", "b", "c"], dtype=object),
        ordered=True,
    )
    for dist in (hist, quant, mix, cat):
        before = copy.deepcopy(dist)
        targets = (
            np.array(["a", "b", "c"] * 4, dtype=object)
            if isinstance(dist, distributions.CategoricalDistribution)
            else y
        )
        disp = plotting.DiagnosticDisplay.from_predictions(targets, dist).plot()
        plt.close(disp.figure_)
        if isinstance(dist, distributions.HistogramDistribution):
            np.testing.assert_array_equal(dist.bins, before.bins)
            np.testing.assert_array_equal(dist.masses, before.masses)
        elif isinstance(dist, distributions.QuantileDistribution):
            np.testing.assert_array_equal(dist.quants, before.quants)
            np.testing.assert_array_equal(dist.locs, before.locs)
        elif isinstance(dist, distributions.MixtureDistribution):
            np.testing.assert_array_equal(dist.weights, before.weights)
            np.testing.assert_array_equal(
                dist.components[0].masses, before.components[0].masses
            )
            np.testing.assert_array_equal(
                dist.components[1].locs, before.components[1].locs
            )
        else:
            np.testing.assert_array_equal(
                dist.probabilities, before.probabilities
            )
            np.testing.assert_array_equal(dist.classes, before.classes)


def _regression_ensemble(pooling="geometric", chunk_size=0, weights=None):
    X_tr, y_tr, X_te, y_te, groups = _regression_fixture(seed=74641)
    members = [
        standins.HistogramStandIn(n_estimators=2, progress=False),
        standins.HistogramStandIn(n_estimators=3, progress=False),
        standins.HistogramStandIn(n_estimators=4, progress=False),
    ]
    ens = lazy.LazyEnsembleModel(
        members,
        pooling=pooling,
        weights=weights,
        chunk_size=chunk_size,
    ).fit(X_tr, y_tr)
    return ens, X_tr, y_tr, X_te, y_te, groups


def _extract_errorbar_summary(ax, n_members):
    """Extracts plotted member medians and CI segment bounds from ax."""
    medians = []
    lows = []
    highs = []
    for cont in ax.containers[:n_members]:
        data_line, _caplines, barlinecols = cont
        medians.append(np.asarray(data_line.get_ydata(), dtype=np.float64))
        segs = barlinecols[0].get_segments()
        lows.append(np.array([seg[:, 1].min() for seg in segs]))
        highs.append(np.array([seg[:, 1].max() for seg in segs]))
    return np.stack(medians), np.stack(lows), np.stack(highs)


@pytest.mark.parametrize("pooling", ["geometric", "linear", "quantile"])
@pytest.mark.parametrize("chunk_size", [0, 7])
def test_disagreement_matches_predict_members_across_poolings(
    pooling, chunk_size
):
    ens, _X_tr, _y_tr, X_te, y_te, _groups = _regression_ensemble(
        pooling=pooling, chunk_size=chunk_size
    )
    member_dists = ens.predict_members(X_te)
    pooled_ref = ens.predict_distribution(X_te)
    disp = plotting.DiagnosticDisplay.from_estimator(
        ens, X_te, y_te, levels=(0.68, 0.95)
    )
    assert not hasattr(disp, "_unseen")
    disp_pred = plotting.DiagnosticDisplay.from_predictions(
        y_te,
        pooled_ref,
        members=member_dists,
        levels=(0.68, 0.95),
        label=ens.name_,
    )
    disp.plot()
    disp_pred.plot()
    try:
        assert "disagreement" in disp.axes_
        _assert_same_artists(
            disp.axes_["disagreement"], disp_pred.axes_["disagreement"]
        )
        # Single-panel parity vs full report.
        fig_s, ax_s = plt.subplots()
        try:
            disp.plot("disagreement", axes=ax_s)
            _assert_same_artists(ax_s, disp_pred.axes_["disagreement"])
        finally:
            plt.close(fig_s)

        # Direct computation parity for spread envelope and member CIs.
        qs_list = [d.ppf([0.16, 0.5, 0.84]) for d in member_dists.values()]
        all_lo = np.stack([q[:, 0] for q in qs_list], axis=0)
        all_med = np.stack([q[:, 1] for q in qs_list], axis=0)
        all_hi = np.stack([q[:, 2] for q in qs_list], axis=0)
        expected_spread = np.std(all_med, axis=0, ddof=0)
        order = np.argsort(expected_spread, kind="mergesort")
        pos = np.round(np.linspace(0, len(y_te) - 1, 10)).astype(int)
        picks = order[pos]
        mean_med = np.mean(all_med[:, picks], axis=0)

        ax = disp_pred.axes_["disagreement"]
        # lines: 0 = zero ref, 1 = +std, 2 = -std
        np.testing.assert_array_equal(
            ax.lines[1].get_ydata(), expected_spread[order]
        )
        np.testing.assert_array_equal(
            ax.lines[2].get_ydata(), -expected_spread[order]
        )
        plotted_med, plotted_lo, plotted_hi = _extract_errorbar_summary(
            ax, len(member_dists)
        )
        np.testing.assert_allclose(
            plotted_med, all_med[:, picks] - mean_med, atol=1e-14
        )
        np.testing.assert_allclose(
            plotted_lo, all_lo[:, picks] - mean_med, atol=1e-14
        )
        np.testing.assert_allclose(
            plotted_hi, all_hi[:, picks] - mean_med, atol=1e-14
        )
    finally:
        plt.close(disp.figure_)
        plt.close(disp_pred.figure_)


def test_disagreement_single_pass_pipeline_and_pre_prediction_checks():
    ens, X_tr, y_tr, X_te, y_te, groups = _regression_ensemble(
        pooling="geometric", chunk_size=0
    )
    pipe = lazy.make_pipeline(preprocessing.StandardScaler(), ens).fit(
        X_tr, y_tr
    )
    pm_calls = 0
    orig_pm = ens.predict_members
    member_calls = [0] * len(ens.estimators_)
    fit_calls = [0] * len(ens.estimators_)
    for i, m in enumerate(ens.estimators_):
        orig_m_pred = m.predict_distribution
        orig_m_fit = m._fit

        def _make_pred(idx, fn):
            def _wrapped(*args, **kwargs):
                member_calls[idx] += 1
                return fn(*args, **kwargs)

            return _wrapped

        def _make_fit(idx, fn):
            def _wrapped(*args, **kwargs):
                fit_calls[idx] += 1
                return fn(*args, **kwargs)

            return _wrapped

        m.predict_distribution = _make_pred(i, orig_m_pred)
        m._fit = _make_fit(i, orig_m_fit)

    def _count_pm(*args, **kwargs):
        nonlocal pm_calls
        pm_calls += 1
        return orig_pm(*args, **kwargs)

    ens.predict_members = _count_pm
    for kwargs, bad_y in (
        ({"levels": (2.0,)}, y_te),
        ({"scale": "zz"}, y_te),
        ({"groups": groups[:3]}, y_te),
        ({}, y_te[:3]),
    ):
        with pytest.raises(ValueError):
            plotting.DiagnosticDisplay.from_estimator(
                pipe, X_te, bad_y, **kwargs
            )
    assert pm_calls == 0
    assert member_calls == [0, 0, 0]

    disp = plotting.DiagnosticDisplay.from_estimator(
        pipe, X_te, y_te, groups=groups
    )
    assert pm_calls == 1
    assert member_calls == [1, 1, 1]
    assert fit_calls == [0, 0, 0]
    assert disp.evaluation_.summary["model"].iloc[0] == pipe.name_

    Xt = pipe._features(X_te)
    ref_members = orig_pm(Xt)
    ref_pooled = ens.predict_distribution(Xt)
    disp_ref = plotting.DiagnosticDisplay.from_predictions(
        y_te, ref_pooled, members=ref_members, groups=groups, label=pipe.name_
    )
    disp.plot("disagreement")
    disp_ref.plot("disagreement")
    try:
        _assert_same_artists(
            disp.axes_["disagreement"], disp_ref.axes_["disagreement"]
        )
    finally:
        plt.close(disp.figure_)
        plt.close(disp_ref.figure_)


def test_disagreement_refused_for_non_ensembles_and_classifiers():
    before = set(plt.get_fignums())
    X_tr, y_tr, X_te, y_te, _ = _regression_fixture()
    reg = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_tr, y_tr
    )
    pipe = lazy.make_pipeline(preprocessing.StandardScaler(), reg).fit(
        X_tr, y_tr
    )
    for est in (reg, pipe):
        disp = plotting.DiagnosticDisplay.from_estimator(est, X_te, y_te).plot()
        assert "disagreement" not in disp.axes_
        plt.close(disp.figure_)
        with pytest.raises(ValueError, match="LazyEnsembleModel"):
            disp.plot("disagreement")
        assert set(plt.get_fignums()) == before

    dist = reg.predict_distribution(X_te)
    disp_plain = plotting.DiagnosticDisplay.from_predictions(y_te, dist).plot()
    assert "disagreement" not in disp_plain.axes_
    plt.close(disp_plain.figure_)
    with pytest.raises(ValueError, match="LazyEnsembleModel"):
        disp_plain.plot("disagreement")

    for ordered in (False, True):
        X_ct, y_ct, X_ce, y_ce, _, _ = _classification_fixture(ordered=ordered)
        ens_clf = lazy.LazyEnsembleModel(
            [
                standins.HistogramStandIn(n_estimators=2, progress=False),
                standins.HistogramStandIn(n_estimators=3, progress=False),
            ]
        ).fit(X_ct, y_ct)
        c_disp = plotting.DiagnosticDisplay.from_estimator(
            ens_clf, X_ce, y_ce
        ).plot()
        assert "disagreement" not in c_disp.axes_
        plt.close(c_disp.figure_)
        with pytest.raises(ValueError, match="regression"):
            c_disp.plot("disagreement")
        cat_dist = ens_clf.predict_distribution(X_ce)
        with pytest.raises(ValueError, match="regression"):
            plotting.DiagnosticDisplay.from_predictions(
                y_ce, cat_dist, members={"m": dist}
            )
    assert set(plt.get_fignums()) == before


def test_disagreement_edge_cases_and_validation():
    # Zero-weight member included, custom level, and empty-levels 68% fallback.
    ens, X_tr, _y_tr, X_te, y_te, _ = _regression_ensemble(
        pooling="linear", weights=[2.0, 1.0, 0.0]
    )
    d50 = plotting.DiagnosticDisplay.from_estimator(
        ens, X_te, y_te, levels=(0.5, 0.9)
    ).plot("disagreement")
    try:
        assert len(d50.axes_["disagreement"].containers) == 3
        assert "50%" in d50.axes_["disagreement"].get_ylabel()
    finally:
        plt.close(d50.figure_)

    d_empty = plotting.DiagnosticDisplay.from_estimator(
        ens, X_te, y_te, levels=()
    ).plot("disagreement")
    try:
        assert "68%" in d_empty.axes_["disagreement"].get_ylabel()
    finally:
        plt.close(d_empty.figure_)

    # Constant target yields zero spread.
    y_const = np.full(len(X_tr), 3.0)
    ens_c = lazy.LazyEnsembleModel(
        [
            standins.HistogramStandIn(n_estimators=2, progress=False),
            standins.HistogramStandIn(n_estimators=3, progress=False),
        ]
    ).fit(X_tr, y_const)
    d_const = plotting.DiagnosticDisplay.from_estimator(
        ens_c, X_te[:5], np.full(5, 3.0)
    ).plot("disagreement")
    try:
        np.testing.assert_array_equal(
            d_const.axes_["disagreement"].lines[1].get_ydata(), np.zeros(5)
        )
    finally:
        plt.close(d_const.figure_)

    # Single row, math-text & underscore member names, immutability, caller.
    m_a = _normal_quantile_dist(np.array([1.0]), np.array([0.5]))
    m_b = _normal_quantile_dist(np.array([2.5]), np.array([0.4]))
    m_a_before = copy.deepcopy(m_a)
    m_b_before = copy.deepcopy(m_b)
    pooled_1 = distributions.MixtureDistribution((m_a, m_b), [0.5, 0.5])
    d_one = plotting.DiagnosticDisplay.from_predictions(
        np.array([1.5]),
        pooled_1,
        members={r"$\q$": m_a, "_baseline": m_b},
    )
    fig, ax = plt.subplots()
    try:
        ax.plot([0, 1], [0, 1], label="my line")
        d_one.plot("disagreement", axes=ax)
        assert ax.lines[0].get_label() == "my line"
        leg_texts = [t.get_text().strip() for t in ax.get_legend().get_texts()]
        assert "_baseline" in leg_texts
        fig.canvas.draw()
    finally:
        plt.close(fig)
    np.testing.assert_array_equal(m_a.locs, m_a_before.locs)
    np.testing.assert_array_equal(m_b.locs, m_b_before.locs)

    # 8-member ensemble renders cleanly and notes "+3 more" in the legend.
    rng_8 = np.random.default_rng(74643)
    members8 = {
        f"m{i}": _normal_quantile_dist(
            rng_8.normal(0.0, 1.0, size=12) + 0.1 * i, np.full(12, 0.5)
        )
        for i in range(8)
    }
    pool8 = distributions.MixtureDistribution(
        tuple(members8.values()), np.full(8, 1.0 / 8.0)
    )
    d8 = plotting.DiagnosticDisplay.from_predictions(
        rng_8.normal(size=12), pool8, members=members8
    ).plot("disagreement")
    try:
        leg8 = [
            t.get_text().strip()
            for t in d8.axes_["disagreement"].get_legend().get_texts()
        ]
        assert "+3 more" in leg8
        _assert_no_text_clipping_or_overlap(d8.figure_)
    finally:
        plt.close(d8.figure_)

    # Invalid members inputs.
    m_ok = _normal_quantile_dist(np.zeros(4), np.ones(4))
    y_4 = np.zeros(4)
    with pytest.raises(ValueError, match="non-empty"):
        plotting.DiagnosticDisplay.from_predictions(y_4, m_ok, members={})
    with pytest.raises(ValueError, match="non-empty strings"):
        plotting.DiagnosticDisplay.from_predictions(
            y_4, m_ok, members={"": m_ok}
        )
    with pytest.raises(TypeError, match="continuous distribution"):
        plotting.DiagnosticDisplay.from_predictions(
            y_4, m_ok, members={"m": np.zeros(4)}
        )
    with pytest.raises(ValueError, match="rows"):
        plotting.DiagnosticDisplay.from_predictions(
            y_4,
            m_ok,
            members={"m": _normal_quantile_dist(np.zeros(2), np.ones(2))},
        )


def _assert_legend_disjoint_from_intervals(fig, ax):
    """Asserts the disagreement legend never overlaps any interval bar."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    leg = ax.get_legend()
    assert leg is not None
    lb = leg.get_window_extent(renderer=renderer)
    for cont in ax.containers:
        data_line, caplines, barlinecols = cont
        for seg in barlinecols[0].get_segments():
            pts = ax.transData.transform(seg)
            x0, x1 = float(pts[:, 0].min()), float(pts[:, 0].max())
            y0, y1 = float(pts[:, 1].min()), float(pts[:, 1].max())
            hits = x1 >= lb.x0 and x0 <= lb.x1 and y1 >= lb.y0 and y0 <= lb.y1
            assert not hits, (
                f"legend {(lb.x0, lb.y0, lb.x1, lb.y1)} overlaps "
                f"interval {(x0, y0, x1, y1)}"
            )
            if x1 >= lb.x0 and x0 <= lb.x1:
                assert y1 < lb.y0, f"interval top {y1} reaches legend {lb.y0}"
        for artist in (data_line, *caplines):
            xs = np.asarray(artist.get_xdata(), dtype=np.float64)
            ys = np.asarray(artist.get_ydata(), dtype=np.float64)
            if xs.size == 0:
                continue
            pts = ax.transData.transform(np.column_stack([xs, ys]))
            for px, py in pts:
                if lb.x0 <= px <= lb.x1:
                    assert py < lb.y0, f"marker y={py} reaches legend {lb.y0}"


@pytest.mark.parametrize("pooling", ["geometric", "linear", "quantile"])
@pytest.mark.parametrize("use_pipeline", [False, True])
def test_disagreement_chunks_predict_members_to_chunk_size(
    pooling, use_pipeline
):
    chunk_size = 7
    ens, X_tr, y_tr, X_te, y_te, _ = _regression_ensemble(
        pooling=pooling, chunk_size=chunk_size
    )
    est = (
        lazy.make_pipeline(preprocessing.StandardScaler(), ens).fit(X_tr, y_tr)
        if use_pipeline
        else ens
    )
    seen: list[list[int]] = [[] for _ in ens.estimators_]
    for idx, member in enumerate(ens.estimators_):
        orig_pred = member.predict_distribution

        def _wrap(i, fn):
            def _wrapped(X, *args, **kwargs):
                seen[i].append(len(X))
                return fn(X, *args, **kwargs)

            return _wrapped

        member.predict_distribution = _wrap(idx, orig_pred)

    disp = plotting.DiagnosticDisplay.from_estimator(est, X_te, y_te)
    for lengths in seen:
        assert lengths
        assert max(lengths) <= chunk_size
        assert sum(lengths) == len(X_te)

    ref_ev = metrics.evaluate(
        y_te, est.predict_distribution(X_te), rows=True
    ).rows
    ref_ev.index = X_te.index.copy()
    pd.testing.assert_frame_equal(disp.evaluation_.rows, ref_ev)


def test_disagreement_reports_have_no_clipped_or_overlapping_text():
    ens, _X_tr, _y_tr, X_te, y_te, groups = _regression_ensemble(
        pooling="geometric", chunk_size=0
    )
    # 3-member: 9-panel default, 10-panel house, and standalone disagreement.
    disp9 = plotting.DiagnosticDisplay.from_estimator(ens, X_te, y_te).plot()
    try:
        assert len(disp9.axes_) == 9
        assert "disagreement" in disp9.axes_
        _assert_no_text_clipping_or_overlap(disp9.figure_)
        _assert_legend_disjoint_from_intervals(
            disp9.figure_, disp9.axes_["disagreement"]
        )
    finally:
        plt.close(disp9.figure_)

    d3_s = plotting.DiagnosticDisplay.from_estimator(ens, X_te, y_te).plot(
        "disagreement"
    )
    try:
        _assert_legend_disjoint_from_intervals(
            d3_s.figure_, d3_s.axes_["disagreement"]
        )
    finally:
        plt.close(d3_s.figure_)

    with plt.rc_context():
        plotting.use_style()
        disp10 = plotting.DiagnosticDisplay.from_estimator(
            ens, X_te, y_te, groups=groups
        ).plot()
        try:
            assert len(disp10.axes_) == 10
            assert "disagreement" in disp10.axes_
            _assert_no_text_clipping_or_overlap(disp10.figure_)
            _assert_legend_disjoint_from_intervals(
                disp10.figure_, disp10.axes_["disagreement"]
            )
        finally:
            plt.close(disp10.figure_)

    # 8-member ensemble: standalone and full report in default & house styles.
    rng8 = np.random.default_rng(74642)
    members8 = {
        f"model_{i}": _normal_quantile_dist(
            rng8.normal(0.0, 1.0, size=12) + 0.1 * i, np.full(12, 0.5)
        )
        for i in range(8)
    }
    pool8 = distributions.MixtureDistribution(
        tuple(members8.values()), np.full(8, 1.0 / 8.0)
    )
    y8 = rng8.normal(size=12)
    for use_house in (False, True):
        with plt.rc_context():
            if use_house:
                plotting.use_style()
            for panels in ("disagreement", None):
                d8 = plotting.DiagnosticDisplay.from_predictions(
                    y8,
                    pool8,
                    members=members8,
                    label="linear(8 members)",
                ).plot(panels)
                try:
                    _assert_no_text_clipping_or_overlap(d8.figure_)
                    _assert_legend_disjoint_from_intervals(
                        d8.figure_, d8.axes_["disagreement"]
                    )
                finally:
                    plt.close(d8.figure_)


def test_disagreement_legend_labels_stay_distinct_and_keep_ends():
    rng = np.random.default_rng(74644)
    y = rng.normal(size=10)

    def _member_labels(names):
        dists = {
            name: _normal_quantile_dist(
                rng.normal(0.0, 1.0, size=10) + 0.2 * idx, np.full(10, 0.4)
            )
            for idx, name in enumerate(names)
        }
        pool = distributions.MixtureDistribution(
            tuple(dists.values()), np.full(len(names), 1.0 / len(names))
        )
        disp = plotting.DiagnosticDisplay.from_predictions(
            y, pool, members=dists
        ).plot("disagreement")
        try:
            _assert_no_text_clipping_or_overlap(disp.figure_)
            _assert_legend_disjoint_from_intervals(
                disp.figure_, disp.axes_["disagreement"]
            )
            texts = [
                t.get_text()
                for t in disp.axes_["disagreement"].get_legend().get_texts()
            ]
            # Drop the envelope entry so only member labels remain.
            return [t for t in texts if t != "±std(medians)"]
        finally:
            plt.close(disp.figure_)

    # Differ only at the end: keeps suffixes and leaves <=16 chars intact.
    end_names = ["histogramstandin", "histogramstandin_2", "histogramstandin_3"]
    end_labels = _member_labels(end_names)
    assert len(end_labels) == 3
    assert len(set(end_labels)) == 3
    assert end_labels[0] == "histogramstandin"
    assert end_labels[1].endswith("_2")
    assert end_labels[2].endswith("_3")
    assert all(len(lbl) <= 16 for lbl in end_labels)

    # Differ only in the middle (short span).
    mid_names = [
        "same_prefix_alpha_same_suffix",
        "same_prefix_bravo_same_suffix",
    ]
    mid_labels = _member_labels(mid_names)
    assert len(mid_labels) == 2
    assert len(set(mid_labels)) == 2
    assert "alpha" in mid_labels[0]
    assert "bravo" in mid_labels[1]
    assert all(len(lbl) <= 16 for lbl in mid_labels)

    # Differ only in the middle (long span + 3-way partial overlap).
    long_mid_names = [
        "prefix_" + "x" * 15 + "_alpha_1111111111_" + "z" * 15,
        "prefix_" + "x" * 15 + "_alpha_2222222222_" + "z" * 15,
        "prefix_" + "x" * 15 + "_bravo_1111111111_" + "z" * 15,
    ]
    long_mid_labels = _member_labels(long_mid_names)
    assert len(long_mid_labels) == 3
    assert len(set(long_mid_labels)) == 3
    assert all(len(lbl) <= 16 for lbl in long_mid_labels)

    # Leading underscore and leading space on a long name stay distinct/visible.
    guard_names = ["_very_long_member_1", " _very_long_member_1"]
    guard_labels = _member_labels(guard_names)
    assert len(guard_labels) == 2
    assert len(set(guard_labels)) == 2
    assert not any(lbl.startswith("_") for lbl in guard_labels)
