# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey

import copy

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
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
from lazy.plotting import display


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
    disp.plot()
    try:
        disp.figure_.canvas.draw()
    finally:
        plt.close(disp.figure_)


@pytest.mark.parametrize("kind", ["regression", "nominal", "ordered"])
def test_single_panel_matches_report_and_checks_labels_and_legends(kind):
    if kind == "regression":
        X_tr, y_tr, X_te, y_te, groups = _regression_fixture()
        model = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
            X_tr, y_tr
        )
        expected_panels = display.REGRESSION_PANELS
        multi_mark = set(display.REGRESSION_PANELS) - {
            "slices",
            "actual_vs_predicted",
        }
    else:
        ordered = kind == "ordered"
        X_tr, y_tr, X_te, y_te, groups, _ = _classification_fixture(
            ordered=ordered
        )
        model = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
            X_tr, y_tr
        )
        expected_panels = (
            display.ORDERED_CLASSIFICATION_PANELS
            if ordered
            else display.CLASSIFICATION_PANELS
        )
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
                # Compare against a fresh report before disp.axes_ changes.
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


def test_default_report_omits_slices_without_groups():
    X_tr, y_tr, X_te, y_te, _ = _regression_fixture()
    model = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_tr, y_tr
    )
    disp = plotting.DiagnosticDisplay.from_estimator(model, X_te, y_te).plot()
    try:
        assert "slices" not in disp.axes_
        assert tuple(disp.axes_.keys()) == display.REGRESSION_PANELS[:-1]
    finally:
        plt.close(disp.figure_)


def test_numerical_accuracy_of_coverage_confusion_slices_and_reliability():
    # Regression coverage and slices.
    X_tr, y_tr, X_te, y_te, groups = _regression_fixture()
    model = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_tr, y_tr
    )
    disp = plotting.DiagnosticDisplay.from_estimator(
        model, X_te, y_te, groups=groups
    ).plot(["coverage", "slices"])
    try:
        cov_line = disp.axes_["coverage"].lines[0]
        nominal = np.linspace(0.0, 1.0, 101)
        expected_cov = metrics.pit_coverage(
            disp.evaluation_.rows["pit"].to_numpy(), nominal
        )
        np.testing.assert_array_equal(cov_line.get_xdata(), nominal)
        np.testing.assert_array_equal(cov_line.get_ydata(), expected_cov)

        expected_slices = (
            disp.evaluation_.rows["crps"]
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

    # Permuted integer classes and unseen="floor".
    classes = np.array([30, 10, 20], dtype=int)
    probs = np.array(
        [
            [0.7, 0.2, 0.1],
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
            y_cls,
            cat_dist,
            unseen="floor",
            groups=cls_groups,
        )
    cls_disp.plot(["confusion", "reliability", "class_probabilities", "slices"])
    try:
        cm_img = np.asarray(cls_disp.axes_["confusion"].images[0].get_array())
        expected_cm = sk_metrics.confusion_matrix(
            y_cls,
            cls_disp.evaluation_.rows["y_pred"].to_numpy(),
            labels=classes,
        )
        np.testing.assert_array_equal(cm_img, expected_cm)

        rel_table = metrics.reliability(
            y_cls, cat_dist.probabilities, classes, unseen="floor"
        )
        order = np.argsort(rel_table["confidence"].to_numpy(), kind="mergesort")
        rel_line = cls_disp.axes_["reliability"].lines[1]
        np.testing.assert_array_equal(
            rel_line.get_xdata(), rel_table["confidence"].to_numpy()[order]
        )
        np.testing.assert_array_equal(
            rel_line.get_ydata(), rel_table["accuracy"].to_numpy()[order]
        )
        cls_disp.figure_.canvas.draw()
    finally:
        plt.close(cls_disp.figure_)

    # Ordered classes coverage curve.
    _, y_ord_tr, X_ord_te, y_ord_te, ord_groups, _ = _classification_fixture(
        ordered=True
    )
    X_ord_tr, _, _, _, _ = _regression_fixture()
    ord_model = (
        standins.HistogramStandIn(n_estimators=2, progress=False).fit(
            X_ord_tr[:45], y_ord_tr
        )
        if len(X_ord_tr) >= 45
        else None
    )
    if ord_model is None:
        X_ord_tr, y_ord_tr, X_ord_te, y_ord_te, ord_groups, _ = (
            _classification_fixture(ordered=True)
        )
        ord_model = standins.HistogramStandIn(
            n_estimators=2, progress=False
        ).fit(X_ord_tr, y_ord_tr)
    ord_disp = plotting.DiagnosticDisplay.from_estimator(
        ord_model, X_ord_te, y_ord_te, groups=ord_groups
    ).plot(["coverage", "slices"])
    try:
        nominal = np.linspace(0.0, 1.0, 101)
        expected_ord_cov = metrics.pit_coverage(
            ord_disp.evaluation_.rows["pit"].to_numpy(), nominal
        )
        cov_line = ord_disp.axes_["coverage"].lines[0]
        np.testing.assert_array_equal(cov_line.get_ydata(), expected_ord_cov)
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


def test_agg_render_across_continuous_variants_and_options():
    rng = np.random.default_rng(74603)
    n = 20
    y = rng.uniform(0.2, 1.8, size=n)
    hist_atom = distributions.HistogramDistribution(
        np.array([0.0, 0.5, 0.5, 1.5, 2.0]),
        rng.uniform(0.1, 1.0, size=(n, 4)),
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

    no_levels = plotting.DiagnosticDisplay.from_predictions(
        y_te, reg.predict_distribution(X_te), levels=()
    )
    with pytest.raises(ValueError, match="levels"):
        no_levels.plot("width_vs_error")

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


def test_default_report_omits_width_vs_error_when_levels_empty():
    X_tr, y_tr, X_te, y_te, _ = _regression_fixture()
    reg = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_tr, y_tr
    )
    disp = plotting.DiagnosticDisplay.from_predictions(
        y_te, reg.predict_distribution(X_te), levels=()
    )
    disp.plot()
    try:
        assert "width_vs_error" not in disp.axes_
        assert tuple(disp.axes_.keys()) == tuple(
            name
            for name in display.REGRESSION_PANELS
            if name not in {"width_vs_error", "slices"}
        )
        disp.figure_.canvas.draw()
    finally:
        plt.close(disp.figure_)
    with pytest.raises(ValueError, match="levels"):
        disp.plot("width_vs_error")


def test_from_estimator_rejects_grid_on_classifier_before_predicting():
    X_tr, y_tr, X_te, y_te, _, _ = _classification_fixture(ordered=False)
    clf = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_tr, y_tr
    )
    pred_calls = 0
    orig_pred = clf.predict_distribution

    def count_pred(*args, **kwargs):
        nonlocal pred_calls
        pred_calls += 1
        return orig_pred(*args, **kwargs)

    clf.predict_distribution = count_pred
    with pytest.raises(
        ValueError, match="grid applies to regression, not classification"
    ):
        plotting.DiagnosticDisplay.from_estimator(
            clf, X_te, y_te, grid="native"
        )
    assert pred_calls == 0


def test_from_estimator_on_pipeline_inherits_name():
    X_tr, y_tr, X_te, y_te, _ = _regression_fixture()
    est = standins.HistogramStandIn(n_estimators=2, progress=False)
    lazy_pipe = lazy.make_pipeline(preprocessing.StandardScaler(), est).fit(
        X_tr, y_tr
    )
    lazy_disp = plotting.DiagnosticDisplay.from_estimator(lazy_pipe, X_te, y_te)
    assert lazy_disp.evaluation_.summary["model"].iloc[0] == lazy_pipe.name_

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
        expected = np.array([[1, 0], [0, 1]])
        np.testing.assert_array_equal(cm_img, expected)
        disp.figure_.canvas.draw()
    finally:
        plt.close(disp.figure_)
