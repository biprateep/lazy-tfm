# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for distributional partial dependence and ICE plots."""

import inspect
import pathlib
import pickle
import warnings

import fakes
from matplotlib import collections as mpl_collections
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from scipy import stats
from sklearn import base as sklearn_base
import standins

from lazy import _dependence
from lazy import _warnings
from lazy import distributions
from lazy import encoders
from lazy import interp
from lazy import pipeline as pipeline_lib
from lazy import plotting
from lazy.models import ensemble as ensemble_lib


class _AdditiveNormalModel:
    """Closed-form N(a * x0 + b * x1, sigma^2) quantile stand-in."""

    def __init__(self, a=2.0, b=0.5, sigma=1.2):
        self.a = float(a)
        self.b = float(b)
        self.sigma = float(sigma)
        self.quants = np.array(
            [0.005, 0.025, 0.16, 0.5, 0.84, 0.975, 0.995], dtype=np.float64
        )
        self.z = stats.norm.ppf(self.quants)

    def predict_distribution(self, X):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        x0 = np.nan_to_num(frame.iloc[:, 0].to_numpy(dtype=np.float64))
        x1 = np.nan_to_num(frame.iloc[:, 1].to_numpy(dtype=np.float64))
        mu = self.a * x0 + self.b * x1
        locs = mu[:, None] + self.sigma * self.z[None, :]
        return distributions.QuantileDistribution(self.quants, locs)


class _CategoricalSpyModel:
    """Records received chunk dtypes and returns additive normal quantiles."""

    def __init__(self, offsets):
        self.offsets = dict(offsets)
        self.seen_dtypes = []
        self.seen_categories = []
        self.seen_ordered = []
        self.quants = np.array([0.025, 0.16, 0.5, 0.84, 0.975])
        self.z = stats.norm.ppf(self.quants)

    def predict_distribution(self, X):
        self.seen_dtypes.append(dict(X.dtypes))
        cat_col = X["grp"]
        self.seen_categories.append(list(cat_col.cat.categories))
        self.seen_ordered.append(bool(cat_col.cat.ordered))
        mu = np.array([self.offsets[v] for v in cat_col], dtype=np.float64)
        mu = mu + X["num"].to_numpy(dtype=np.float64)
        locs = mu[:, None] + 0.5 * self.z[None, :]
        return distributions.QuantileDistribution(self.quants, locs)


class _ShuffledClassifier:
    """Classifier emitting shuffled and subset class distribution chunks."""

    def __init__(self, classes=("cat", "dog", "bird"), *, expose_classes=True):
        if expose_classes:
            self.classes_ = np.asarray(classes)
        self._canonical = np.asarray(classes)
        self._call = 0

    def _probs(self, X):
        x0 = X.iloc[:, 0].to_numpy(dtype=np.float64)
        x1 = X.iloc[:, 1].to_numpy(dtype=np.float64)
        logits = np.column_stack([x0, -x0 + 0.3 * x1, 0.5 * x1 - 0.2])
        logits -= logits.max(axis=1, keepdims=True)
        exps = np.exp(logits)
        return exps / exps.sum(axis=1, keepdims=True)

    def predict_distribution(self, X):
        probs = self._probs(X)
        mode = self._call % 3
        self._call += 1
        if mode == 0:
            perm = np.array([2, 0, 1])
            return distributions.CategoricalDistribution(
                probs[:, perm], self._canonical[perm]
            )
        if mode == 1:
            # Drop column 2 ("bird") and renormalize via CategoricalDistribution
            # only if we want exact subset semantics: zero out absent class.
            return distributions.CategoricalDistribution(
                probs[:, [1, 0]], self._canonical[[1, 0]]
            )
        return distributions.CategoricalDistribution(probs, self._canonical)


class _ExactSubsetClassifier:
    """Returns exact subset probabilities that already sum to 1."""

    def __init__(self):
        self.classes_ = np.array(["z", "a", "m"])
        self._call = 0

    def predict_distribution(self, X):
        x0 = X.iloc[:, 0].to_numpy(dtype=np.float64)
        n = len(x0)
        p_z = 1.0 / (1.0 + np.exp(-x0))
        p_m = 1.0 - p_z
        self._call += 1
        if self._call % 2 == 1:
            # Reverse order and omit "a" (true probability 0).
            probs = np.column_stack([p_m, p_z])
            return distributions.CategoricalDistribution(
                probs, np.array(["m", "z"])
            )
        probs = np.column_stack([np.zeros(n), p_z, p_m])
        return distributions.CategoricalDistribution(
            probs, np.array(["a", "z", "m"])
        )


def test_dependence_has_no_method_parameter():
    params = inspect.signature(interp.dependence).parameters
    assert "method" not in params
    assert (
        "method" not in inspect.signature(plotting.plot_dependence).parameters
    )


def test_additive_normal_closed_form_matches_exact_per_row_average():
    rng = np.random.default_rng(7)
    x0 = rng.uniform(-2.0, 2.0, size=60)
    x1 = rng.normal(loc=1.5, scale=0.8, size=60)
    X = pd.DataFrame({"x0": x0, "x1": x1, "unused": rng.normal(size=60)})
    a, b, sigma = 2.5, -0.75, 1.4
    model = _AdditiveNormalModel(a=a, b=b, sigma=sigma)
    grid = [-2.0, -0.5, 0.0, 1.25, 3.0]
    levels = (0.68, 0.95)

    dep = interp.dependence(model, X, "x0", grid=grid, levels=levels)

    assert dep.task == "regression"
    assert dep.feature == "x0"
    assert not dep.is_categorical
    assert dep.levels == levels
    assert dep.classes is None
    assert dep.probabilities is None
    assert dep.ice_probabilities is None

    grid_arr = np.asarray(grid, dtype=np.float64)
    expected_med = a * grid_arr + b * np.mean(x1)
    np.testing.assert_allclose(dep.median, expected_med, atol=1e-10, rtol=0.0)
    for c in levels:
        z_c = stats.norm.ppf((1.0 + c) / 2.0)
        np.testing.assert_allclose(
            dep.lower[c], expected_med - z_c * sigma, atol=1e-10, rtol=0.0
        )
        np.testing.assert_allclose(
            dep.upper[c], expected_med + z_c * sigma, atol=1e-10, rtol=0.0
        )
        np.testing.assert_allclose(
            dep.upper[c] - dep.lower[c],
            2.0 * z_c * sigma,
            atol=1e-10,
            rtol=0.0,
        )

    table = dep.table()
    assert list(table.columns) == [
        "x0",
        "median",
        "lower_0.68",
        "upper_0.68",
        "lower_0.95",
        "upper_0.95",
    ]
    np.testing.assert_allclose(table["median"], expected_med, atol=1e-10)


def test_bimodal_x1_distinguishes_per_row_average_from_mixture_median():
    # 40% at -10, 60% at +10, sigma = 1.0, a = 0, b = 1.
    # Average of per-row medians is 0.4*(-10) + 0.6*(+10) = +2.0.
    # Median of the mixture 0.4*N(-10, 1) + 0.6*N(+10, 1) solves
    # 0.4 + 0.6 * Phi(m - 10) = 0.5 => m = 10 + Phi^{-1}(1/6) ~= 9.0326.
    x1 = np.concatenate([np.full(40, -10.0), np.full(60, 10.0)])
    rng = np.random.default_rng(13)
    X = pd.DataFrame({"x0": rng.normal(size=100), "x1": x1})
    model = _AdditiveNormalModel(a=0.0, b=1.0, sigma=1.0)

    dep = interp.dependence(model, X, "x0", grid=[0.0, 1.0], levels=(0.68,))

    expected_avg_median = 2.0
    mixture_median = 10.0 + stats.norm.ppf(1.0 / 6.0)
    np.testing.assert_allclose(
        dep.median, np.full(2, expected_avg_median), atol=1e-10, rtol=0.0
    )
    assert np.all(np.abs(dep.median - mixture_median) > 6.0)

    # Also verify interval endpoints are per-row averages, not mixture width.
    z_68 = stats.norm.ppf(0.84)
    np.testing.assert_allclose(
        dep.upper[0.68] - dep.lower[0.68],
        np.full(2, 2.0 * z_68),
        atol=1e-10,
        rtol=0.0,
    )

    drawn = dep.plot()
    try:
        assert "not the median or interval of the averaged mixture" in (
            drawn.caption
        )
    finally:
        plt.close(drawn.figure)


def test_unused_feature_is_flat_to_machine_precision():
    rng = np.random.default_rng(11)
    X = pd.DataFrame(
        {
            "x0": rng.normal(size=40),
            "x1": rng.normal(size=40),
            "unused": rng.normal(size=40),
        }
    )
    model = _AdditiveNormalModel(a=1.5, b=-2.0, sigma=0.7)
    dep = interp.dependence(model, X, "unused", n_grid=12, levels=(0.68, 0.95))

    assert np.ptp(dep.median) <= 1e-12
    assert np.ptp(dep.ice_median, axis=0).max() <= 1e-12
    for c in dep.levels:
        assert np.ptp(dep.lower[c]) <= 1e-12
        assert np.ptp(dep.upper[c]) <= 1e-12
        assert np.ptp(dep.ice_lower[c], axis=0).max() <= 1e-12
        assert np.ptp(dep.ice_upper[c], axis=0).max() <= 1e-12


def test_correlation_warning_single_warning_and_uncorrelated_silent():
    rng = np.random.default_rng(3)
    n = 120
    x = rng.normal(size=n)
    strong_neg = -0.95 * x + 0.1 * rng.normal(size=n)
    mod_pos = 0.7 * x + 0.6 * rng.normal(size=n)
    weak = rng.normal(size=n)
    const_col = np.full(n, 4.0)
    bool_col = x > 0.0
    # Inject NaNs to verify pairwise-finite handling.
    strong_neg[0] = np.nan
    x_with_nan = x.copy()
    x_with_nan[1] = np.nan
    X = pd.DataFrame(
        {
            "target_feat": x_with_nan,
            "mod_pos": mod_pos,
            "strong_neg": strong_neg,
            "weak": weak,
            "const": const_col,
            "flag": bool_col,
            "label": ["a" if i % 2 == 0 else "b" for i in range(n)],
        }
    )
    model = _AdditiveNormalModel()

    with pytest.warns(_warnings.LazyWarning) as record:
        dep = interp.dependence(model, X, "target_feat", grid=[-1.0, 0.0, 1.0])

    lazy_warnings = [
        w for w in record if issubclass(w.category, _warnings.LazyWarning)
    ]
    assert len(lazy_warnings) == 1
    msg = str(lazy_warnings[0].message)
    assert "strong_neg" in msg
    assert "mod_pos" in msg
    assert "weak" not in msg
    assert "const" not in msg
    assert "flag" not in msg
    assert "some rows evaluated on the plot may not occur in practice" in msg
    assert [name for name, _ in dep.correlated_features] == [
        "strong_neg",
        "mod_pos",
    ]
    assert abs(dep.correlated_features[0][1]) > abs(
        dep.correlated_features[1][1]
    )

    drawn = dep.plot()
    try:
        assert "strong_neg" in drawn.caption
        assert "some rows evaluated on the plot may not occur in practice" in (
            drawn.caption
        )
    finally:
        plt.close(drawn.figure)

    # Uncorrelated feature emits zero warnings.
    with warnings.catch_warnings(record=True) as quiet:
        warnings.simplefilter("always")
        dep_weak = interp.dependence(model, X, "weak", grid=[-1.0, 0.0, 1.0])
    assert dep_weak.correlated_features == ()
    assert not quiet, [str(w.message) for w in quiet]


def test_correlation_tie_break_and_short_columns_skipped():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    X = pd.DataFrame(
        {
            "x": x,
            "b_tie": x.copy(),
            "a_tie": -x.copy(),
            "too_short": np.array([1.0, np.nan, np.nan, np.nan, np.nan]),
        }
    )
    model = _AdditiveNormalModel()
    with pytest.warns(_warnings.LazyWarning) as record:
        dep = interp.dependence(model, X, "x", grid=[1.0, 5.0])
    assert len(record) == 1
    assert [name for name, _ in dep.correlated_features] == ["a_tie", "b_tie"]


def test_chunk_invariance_regression_and_classification():
    rng = np.random.default_rng(19)
    X = pd.DataFrame({"x0": rng.normal(size=35), "x1": rng.normal(size=35)})
    reg_model = _AdditiveNormalModel(a=1.2, b=-0.9, sigma=0.6)
    cls_model = _ExactSubsetClassifier()
    grid = np.linspace(-1.5, 1.5, 9)

    ref_reg = interp.dependence(reg_model, X, "x0", grid=grid, chunk_size=1000)
    ref_cls = interp.dependence(cls_model, X, "x0", grid=grid, chunk_size=1000)
    for size in (1, 7, 64, 1000):
        got_reg = interp.dependence(
            reg_model, X, "x0", grid=grid, chunk_size=size
        )
        np.testing.assert_allclose(
            got_reg.median, ref_reg.median, atol=1e-12, rtol=0.0
        )
        np.testing.assert_allclose(
            got_reg.ice_median, ref_reg.ice_median, atol=1e-12, rtol=0.0
        )
        for c in ref_reg.levels:
            np.testing.assert_allclose(
                got_reg.lower[c], ref_reg.lower[c], atol=1e-12, rtol=0.0
            )
            np.testing.assert_allclose(
                got_reg.upper[c], ref_reg.upper[c], atol=1e-12, rtol=0.0
            )
            np.testing.assert_allclose(
                got_reg.ice_lower[c], ref_reg.ice_lower[c], atol=1e-12, rtol=0.0
            )
            np.testing.assert_allclose(
                got_reg.ice_upper[c], ref_reg.ice_upper[c], atol=1e-12, rtol=0.0
            )

        got_cls = interp.dependence(
            cls_model, X, "x0", grid=grid, chunk_size=size
        )
        np.testing.assert_allclose(
            got_cls.probabilities, ref_cls.probabilities, atol=1e-12, rtol=0.0
        )
        np.testing.assert_allclose(
            got_cls.ice_probabilities,
            ref_cls.ice_probabilities,
            atol=1e-12,
            rtol=0.0,
        )


def test_classification_alignment_plot_order_and_fallback():
    X = pd.DataFrame({"x0": np.linspace(-2.0, 2.0, 12), "x1": np.zeros(12)})
    model = _ExactSubsetClassifier()
    dep = interp.dependence(model, X, "x0", grid=[-1.0, 0.0, 2.0], chunk_size=5)

    assert dep.task == "classification"
    assert dep.levels == ()
    assert dep.median is None
    assert dep.lower is None
    assert dep.upper is None
    assert dep.ice_median is None
    assert list(dep.classes) == ["z", "a", "m"]
    np.testing.assert_allclose(dep.probabilities[:, 1], 0.0, atol=1e-12)
    expected_pz = 1.0 / (1.0 + np.exp(-np.array([-1.0, 0.0, 2.0])))
    np.testing.assert_allclose(dep.probabilities[:, 0], expected_pz, atol=1e-12)
    np.testing.assert_allclose(
        dep.probabilities[:, 2], 1.0 - expected_pz, atol=1e-12
    )

    table = dep.table()
    assert list(table.columns) == ["x0", "p_z", "p_a", "p_m"]

    fig, ax = plt.subplots()
    try:
        drawn = plotting.plot_dependence(dep, ax=ax, ice=True, max_ice=4)
        assert drawn.ax is ax
        assert drawn.figure is fig
        legend_labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert legend_labels == ["z", "a", "m"]
        # 3 summary lines + 3 classes * 4 ICE lines = 15 lines.
        assert len(ax.lines) == 15
    finally:
        plt.close(fig)

    # Subset classes preserves classes_ order.
    drawn_sub = plotting.plot_dependence(dep, classes=["m", "z"])
    try:
        legend = drawn_sub.ax.get_legend() or drawn_sub.figure.legends[0]
        legend_labels = [t.get_text() for t in legend.get_texts()]
        assert legend_labels == ["z", "m"]
        assert list(drawn_sub.data.columns) == ["x0", "p_z", "p_m"]
        _assert_standalone_layout(drawn_sub)
    finally:
        plt.close(drawn_sub.figure)

    # Unknown class label raises ValueError.
    class _BadClassModel:
        classes_ = np.array(["z", "a"])

        def predict_distribution(self, X_in):
            return distributions.CategoricalDistribution(
                np.ones((len(X_in), 2)) * 0.5, np.array(["z", "unknown"])
            )

    with pytest.raises(ValueError, match="not among"):
        interp.dependence(_BadClassModel(), X, "x0", grid=[0.0])

    # Fallback to distribution.classes when model lacks classes_.
    no_attr_model = _ShuffledClassifier(
        classes=("c2", "c0", "c1"), expose_classes=False
    )
    dep_fallback = interp.dependence(no_attr_model, X, "x0", grid=[0.0, 1.0])
    assert dep_fallback.classes.size == 3


def test_pd_categorical_order_and_dtype_preserved():
    cats = ["high", "low", "mid"]
    cat_type = pd.CategoricalDtype(categories=cats, ordered=True)
    X = pd.DataFrame(
        {
            "grp": pd.Series(["mid", "low", "mid", "low"], dtype=cat_type),
            "num": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        }
    )
    model = _CategoricalSpyModel({"high": 10.0, "low": -2.0, "mid": 3.0})

    dep = interp.dependence(model, X, "grp", chunk_size=3)

    assert dep.is_categorical
    assert dep.ordered
    assert list(dep.grid) == cats
    # Confirm every chunk kept CategoricalDtype(categories, ordered=True)
    # and preserved float32 on the untouched column.
    assert all(
        isinstance(d["grp"], pd.CategoricalDtype) for d in model.seen_dtypes
    )
    assert all(c == cats for c in model.seen_categories)
    assert all(model.seen_ordered)
    assert all(d["num"] == np.float32 for d in model.seen_dtypes)

    table = dep.table()
    assert isinstance(table["grp"].dtype, pd.CategoricalDtype)
    assert list(table["grp"].cat.categories) == cats
    assert table["grp"].cat.ordered
    assert list(table["grp"]) == cats
    np.testing.assert_allclose(
        table["median"], np.array([12.5, 0.5, 5.5]), atol=1e-10
    )

    drawn = dep.plot(ice=True)
    try:
        tick_labels = [t.get_text() for t in drawn.ax.get_xticklabels()]
        assert tick_labels == cats
        assert any(
            isinstance(c, mpl_collections.PolyCollection)
            for c in drawn.ax.collections
        )
        legend = drawn.ax.get_legend() or drawn.figure.legends[0]
        legend_texts = [t.get_text() for t in legend.get_texts()]
        assert "single rows (4)" in legend_texts
        assert "mean 68% interval" in legend_texts
        assert "mean 95% interval" in legend_texts
        assert "mean row median" in legend_texts
        # Ordered categorical keeps joined median line.
        med_line = next(
            line
            for line in drawn.ax.lines
            if line.get_label() == "mean row median"
        )
        assert med_line.get_linestyle() != "None"
        _assert_standalone_layout(drawn)
    finally:
        plt.close(drawn.figure)

    # Caller-supplied subset grid keeps exact caller order and rejects unknown.
    dep_sub = interp.dependence(model, X, "grp", grid=["mid", "high"])
    assert list(dep_sub.grid) == ["mid", "high"]
    assert list(dep_sub.table()["grp"]) == ["mid", "high"]

    with pytest.raises(ValueError, match="declared categories"):
        interp.dependence(model, X, "grp", grid=["mid", "bogus"])


def test_rows_grid_array_input_pickle_readonly_and_ice():
    rng = np.random.default_rng(42)
    arr = rng.normal(size=(30, 2))
    model = _AdditiveNormalModel(a=1.0, b=0.5, sigma=0.8)

    dep_a = interp.dependence(model, arr, 0, rows=10, random_state=5, n_grid=6)
    dep_b = interp.dependence(model, arr, 0, rows=10, random_state=5, n_grid=6)
    assert dep_a.feature == "0"
    np.testing.assert_array_equal(dep_a.row_indices, dep_b.row_indices)
    assert np.all(np.diff(dep_a.row_indices) > 0)
    assert dep_a.row_indices.size == 10

    # Explicit array-like row selection.
    dep_rows = interp.dependence(model, arr, 0, rows=[5, 2, 0], grid=[0.0])
    np.testing.assert_array_equal(dep_rows.row_indices, np.array([5, 2, 0]))
    assert dep_rows.ice_median.shape == (1, 3)

    # Read-only arrays before and after pickle round-trip.
    for obj in (dep_a, pickle.loads(pickle.dumps(dep_a))):
        assert not obj.grid.flags.writeable
        assert not obj.row_indices.flags.writeable
        assert not obj.median.flags.writeable
        assert not obj.ice_median.flags.writeable
        for c in obj.levels:
            assert not obj.lower[c].flags.writeable
            assert not obj.upper[c].flags.writeable
            assert not obj.ice_lower[c].flags.writeable
            assert not obj.ice_upper[c].flags.writeable

    # Caller ax= respected and ICE curves capped at max_ice.
    fig, ax = plt.subplots()
    try:
        drawn = dep_a.plot(ax=ax, ice=True, max_ice=4, level=0.68)
        assert drawn.ax is ax
        assert drawn.figure is fig
        # 4 ICE curves + 1 median curve = 5 lines.
        assert len(ax.lines) == 5
        assert list(drawn.data.columns) == [
            "0",
            "median",
            "lower_0.68",
            "upper_0.68",
        ]
    finally:
        plt.close(fig)

    # Single-point regression plot renders interval vlines without error.
    drawn_one = dep_rows.plot()
    try:
        assert drawn_one.data.shape[0] == 1
        assert not any(
            isinstance(c, mpl_collections.PolyCollection)
            for c in drawn_one.ax.collections
        )
        assert all(
            line.get_linestyle() == "None" for line in drawn_one.ax.lines
        )
    finally:
        plt.close(drawn_one.figure)


def test_unordered_categories_draw_points_and_bars_without_lines():
    cats = ["high", "low", "mid"]
    cat_type = pd.CategoricalDtype(categories=cats, ordered=False)
    X = pd.DataFrame(
        {
            "grp": pd.Series(["mid", "low", "mid", "low"], dtype=cat_type),
            "num": np.array([1.0, 2.0, 3.0, 4.0]),
        }
    )
    reg_model = _CategoricalSpyModel({"high": 10.0, "low": -2.0, "mid": 3.0})
    dep_reg = interp.dependence(reg_model, X, "grp")
    assert dep_reg.is_categorical
    assert not dep_reg.ordered

    drawn_reg = dep_reg.plot(ice=True)
    try:
        # No shaded PolyCollection, vertical bars via LineCollection, no lines.
        assert not any(
            isinstance(c, mpl_collections.PolyCollection)
            for c in drawn_reg.ax.collections
        )
        assert any(
            isinstance(c, mpl_collections.LineCollection)
            for c in drawn_reg.ax.collections
        )
        assert all(
            line.get_linestyle() == "None" for line in drawn_reg.ax.lines
        )
        single_line = next(
            line
            for line in drawn_reg.ax.lines
            if line.get_label() == "single rows (4)"
        )
        assert single_line.get_marker() == "."
        _assert_standalone_layout(drawn_reg)
    finally:
        plt.close(drawn_reg.figure)

    # Classification unordered categories draw horizontally offset points.
    class _CatClassifier:
        classes_ = np.array(["a", "b", "c"])

        def predict_distribution(self, X_in):
            n = len(X_in)
            probs = np.tile(np.array([0.5, 0.3, 0.2]), (n, 1))
            return distributions.CategoricalDistribution(probs, self.classes_)

    dep_cls = interp.dependence(_CatClassifier(), X, "grp")
    assert not dep_cls.ordered
    drawn_cls = dep_cls.plot(ice=True)
    try:
        assert all(
            line.get_linestyle() == "None" for line in drawn_cls.ax.lines
        )
        summary_lines = [
            line
            for line in drawn_cls.ax.lines
            if line.get_label() in ("a", "b", "c")
        ]
        assert len(summary_lines) == 3
        xs = [line.get_xdata()[0] for line in summary_lines]
        assert xs[0] < xs[1] < xs[2]
        assert drawn_cls.ax.get_ylabel() == "mean probability"
        _assert_standalone_layout(drawn_cls)
    finally:
        plt.close(drawn_cls.figure)


def test_item_columns_raise_clear_value_error():
    model = _AdditiveNormalModel()
    img = Image.new("RGB", (4, 4))
    X = pd.DataFrame(
        {
            "arr": [np.zeros((2, 2)), np.ones((2, 2))],
            "lst": [[1, 2], [3, 4]],
            "pic": [img, img],
            "pth": [pathlib.Path("a.png"), pathlib.Path("b.png")],
            "dct": [{"k": 1}, {"k": 2}],
            "num": [0.0, 1.0],
        }
    )
    for col in ("arr", "lst", "pic", "pth", "dct"):
        with pytest.raises(
            ValueError,
            match=(
                rf"'{col}' holds items.*"
                r"needs a column of numbers or categories"
            ),
        ):
            interp.dependence(model, X, col)

    # Also detect string-path item columns declared by a fitted Tabularizer.
    tab = encoders.Tabularizer({"img_path": "image_pixels"})
    tab.encoders_ = {"img_path": object()}
    pipe = pipeline_lib.LazyPipeline([("tab", tab), ("model", model)])
    X_paths = pd.DataFrame({"img_path": ["a.png", "b.png"], "num": [0.0, 1.0]})
    with pytest.raises(
        ValueError,
        match=(
            r"'img_path' holds items.*"
            r"needs a column of numbers or categories"
        ),
    ):
        interp.dependence(pipe, X_paths, "img_path")


def test_string_and_bool_auto_grid_and_numeric_unique_grid():
    class _ConstantReg:
        def predict_distribution(self, X):
            n = len(X)
            quants = np.array([0.025, 0.16, 0.5, 0.84, 0.975])
            locs = np.broadcast_to(stats.norm.ppf(quants), (n, quants.size))
            return distributions.QuantileDistribution(quants, locs)

    X = pd.DataFrame(
        {
            "txt": ["zeta", "alpha", None, "zeta", "beta"],
            "flag": [True, False, True, False, True],
            "small_num": [3.0, 1.0, 1.0, 2.0, np.nan],
        }
    )
    model = _ConstantReg()
    assert list(interp.dependence(model, X, "txt").grid) == [
        "zeta",
        "alpha",
        "beta",
    ]
    assert list(interp.dependence(model, X, "flag").grid) == [True, False]
    np.testing.assert_array_equal(
        interp.dependence(model, X, "small_num", n_grid=10).grid,
        np.array([1.0, 2.0, 3.0]),
    )


def test_validation_errors():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [np.nan, np.nan, np.nan]})
    model = _AdditiveNormalModel()

    with pytest.raises(ValueError, match="non-empty"):
        interp.dependence(model, pd.DataFrame(), "a")
    with pytest.raises(ValueError, match="2-D"):
        interp.dependence(model, np.array([1.0, 2.0]), 0)
    with pytest.raises(KeyError, match="missing"):
        interp.dependence(model, X, "missing")
    with pytest.raises(ValueError, match="out of range"):
        interp.dependence(model, X, 5)
    with pytest.raises(ValueError, match="feature"):
        interp.dependence(model, X, True)
    with pytest.raises(ValueError, match="n_grid"):
        interp.dependence(model, X, "a", n_grid=0)
    with pytest.raises(ValueError, match="n_grid"):
        interp.dependence(model, X, "a", n_grid=True)
    with pytest.raises(ValueError, match="chunk_size"):
        interp.dependence(model, X, "a", chunk_size=0)
    with pytest.raises(ValueError, match="levels"):
        interp.dependence(model, X, "a", levels=())
    with pytest.raises(ValueError, match="strictly in"):
        interp.dependence(model, X, "a", levels=(1.0,))
    with pytest.raises(ValueError, match="strictly in"):
        interp.dependence(model, X, "a", levels=(0.0,))
    with pytest.raises(ValueError, match="duplicate"):
        interp.dependence(model, X, "a", levels=(0.5, 0.5))
    with pytest.raises(ValueError, match="rows"):
        interp.dependence(model, X, "a", rows=0)
    with pytest.raises(ValueError, match="rows"):
        interp.dependence(model, X, "a", rows=True)
    with pytest.raises(ValueError, match="booleans"):
        interp.dependence(model, X, "a", rows=[True, False])
    with pytest.raises(ValueError, match="non-empty"):
        interp.dependence(model, X, "a", rows=[])
    with pytest.raises(ValueError, match="rows indices"):
        interp.dependence(model, X, "a", rows=[0, 10])
    with pytest.raises(ValueError, match="non-empty"):
        interp.dependence(model, X, "a", grid=[])
    with pytest.raises(ValueError, match="grid"):
        interp.dependence(model, X, "a", grid="abc")
    with pytest.raises(ValueError, match="no finite values"):
        interp.dependence(model, X, "b")

    dep = interp.dependence(model, X, "a", grid=[1.0, 2.0])
    with pytest.raises(ValueError, match="max_ice"):
        plotting.plot_dependence(dep, max_ice=0)
    with pytest.raises(ValueError, match="not among computed levels"):
        plotting.plot_dependence(dep, level=0.5)
    with pytest.raises(ValueError, match="classification"):
        plotting.plot_dependence(dep, classes=["x"])


def test_fake_tabpfn_regression_smoke(monkeypatch):
    rng = np.random.default_rng(101)
    X = pd.DataFrame(rng.normal(size=(80, 3)), columns=["a", "b", "c"])
    y = 2.0 * X["a"].to_numpy() + 0.1 * rng.normal(size=80)
    model = fakes.install("tabpfn", monkeypatch)(
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X[:60], y[:60])

    dep = interp.dependence(
        model, X[60:], "a", n_grid=5, levels=(0.68, 0.95), chunk_size=12
    )
    assert dep.task == "regression"
    assert dep.median.shape == (5,)
    assert dep.ice_median.shape == (5, 20)
    assert np.isfinite(dep.median).all()

    drawn = dep.plot(ice=True)
    try:
        assert drawn.data.shape[0] == 5
    finally:
        plt.close(drawn.figure)


def test_standin_classifier_smoke():
    rng = np.random.default_rng(202)
    X = pd.DataFrame(rng.normal(size=(160, 3)), columns=["s", "n1", "n2"])
    y = np.where(X["s"] > 0.4, "high", np.where(X["s"] < -0.4, "low", "mid"))
    model = standins.HistogramStandIn(
        n_estimators=2, progress=False, task="classification"
    ).fit(X[:120], y[:120])

    dep = interp.dependence(model, X[120:], "s", n_grid=5, chunk_size=16)
    assert dep.task == "classification"
    assert list(dep.classes) == list(model.classes_)
    assert dep.probabilities.shape == (5, 3)
    np.testing.assert_allclose(
        dep.probabilities.sum(axis=1), np.ones(5), atol=1e-12
    )

    drawn = dep.plot(ice=True)
    try:
        legend = drawn.ax.get_legend() or drawn.figure.legends[0]
        labels = [t.get_text() for t in legend.get_texts()]
        assert labels == [str(c) for c in model.classes_]
        _assert_standalone_layout(drawn)
    finally:
        plt.close(drawn.figure)


def _assert_standalone_layout(drawn: plotting.DependencePlot) -> None:
    fig = drawn.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_box = fig.bbox
    assert len(fig.legends) == 1
    assert fig._suptitle is not None
    boxes = {
        "legend": fig.legends[0].get_window_extent(renderer),
        "title": fig._suptitle.get_window_extent(renderer),
        "axes": drawn.ax.get_window_extent(renderer),
        "xlabel": drawn.ax.xaxis.label.get_window_extent(renderer),
        "ylabel": drawn.ax.yaxis.label.get_window_extent(renderer),
    }
    for name, box in boxes.items():
        assert box.x0 >= fig_box.x0 - 1.0, f"{name} clipped left: {box}"
        assert box.x1 <= fig_box.x1 + 1.0, f"{name} clipped right: {box}"
        assert box.y0 >= fig_box.y0 - 1.0, f"{name} clipped bottom: {box}"
        assert box.y1 <= fig_box.y1 + 1.0, f"{name} clipped top: {box}"
    names = list(boxes)
    for idx, a_name in enumerate(names):
        for b_name in names[idx + 1 :]:
            assert not boxes[a_name].overlaps(boxes[b_name]), (
                f"{a_name} overlaps {b_name}: {boxes[a_name]} vs "
                f"{boxes[b_name]}"
            )
    assert boxes["axes"].height / fig_box.height >= 0.45


def test_standalone_numeric_regression_layout():
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        {"feature": np.linspace(-2.0, 2.0, 25), "x1": rng.normal(size=25)}
    )
    dep = interp.dependence(_AdditiveNormalModel(), X, "feature")
    drawn = dep.plot(ice=True)
    try:
        _assert_standalone_layout(drawn)
    finally:
        plt.close(drawn.figure)


def test_ensemble_of_pipelines_rejects_item_column():
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        {
            "note": [
                "red car fast" if i % 2 == 0 else "blue boat slow"
                for i in range(20)
            ],
            "num": rng.normal(size=20),
        }
    )
    y = 1.5 * X["num"].to_numpy()
    model = ensemble_lib.LazyEnsembleModel(
        [
            pipeline_lib.LazyPipeline(
                [
                    ("tab", encoders.Tabularizer({"note": "text_statistics"})),
                    (
                        "m",
                        standins.HistogramStandIn(
                            n_estimators=1, progress=False, random_state=seed
                        ),
                    ),
                ]
            )
            for seed in (1, 2)
        ],
        pooling="linear",
    ).fit(X[:12], y[:12])
    with pytest.raises(ValueError, match="holds items"):
        interp.dependence(model, X[12:], "note")
    dep_num = interp.dependence(model, X[12:], "num", n_grid=4)
    assert dep_num.grid.shape == (4,)


def test_categorical_grid_with_pd_na_raises_value_error():
    X = pd.DataFrame({"c": pd.Categorical(["a", "b"], categories=["a", "b"])})
    with pytest.raises(ValueError, match="declared categories"):
        interp.dependence(_AdditiveNormalModel(), X, "c", grid=[pd.NA])


def test_int_zero_column_allowed_when_tabularizer_encodes_str_zero():
    class _FittedModel(sklearn_base.BaseEstimator, _AdditiveNormalModel):
        fitted_ = True

        def fit(self, X, y=None):
            del X, y
            self.fitted_ = True
            return self

    tab = encoders.Tabularizer({"0": "image_pixels"})
    tab.encoders_ = {"0": object()}
    tab.transform = lambda df: df[[0, 1]]
    pipe = pipeline_lib.LazyPipeline(
        [("tab", tab), ("m", _FittedModel().fit(None))]
    )
    X = pd.DataFrame(
        {
            0: [1.0, 2.0, 3.0],
            1: [0.0, 0.5, 1.0],
            "0": ["a.png", "b.png", "c.png"],
        }
    )
    dep = interp.dependence(pipe, X, 0, n_grid=2)
    assert dep.grid.shape == (2,)
    with pytest.raises(ValueError, match="holds items"):
        interp.dependence(pipe, X, "0")


def test_many_class_unordered_ice_jitter_does_not_overlap_neighbors():
    n_cls = 10
    classes = np.array([f"c{i}" for i in range(n_cls)])

    class _ManyCls:
        classes_ = classes

        def predict_distribution(self, X):
            probs = np.full((len(X), n_cls), 1.0 / n_cls)
            return distributions.CategoricalDistribution(probs, classes)

    X = pd.DataFrame({"grp": pd.Categorical(["a", "b", "c", "a", "b", "c"])})
    dep = interp.dependence(_ManyCls(), X, "grp")
    drawn = dep.plot(ice=True)
    try:
        xs = [
            np.asarray(line.get_xdata(), dtype=np.float64)
            for line in drawn.ax.lines
            if line.get_marker() == "."
        ]
        assert xs
        # For 10 classes span=0.32 -> spacing=0.03556 -> max |jitter| <= 0.0125.
        span = 0.32
        spacing = span / (n_cls - 1)
        class_centers = np.linspace(-span / 2.0, span / 2.0, n_cls)
        all_offsets = np.concatenate(xs)
        # Every ICE point around category 0 sits strictly closer to its class
        # center than half the spacing to an adjacent class.
        near_cat0 = all_offsets[np.abs(all_offsets) < 0.4]
        assert near_cat0.size > 0
        min_dists = np.min(
            np.abs(near_cat0[:, None] - class_centers[None, :]), axis=1
        )
        assert float(np.max(min_dists)) < 0.5 * spacing
    finally:
        plt.close(drawn.figure)


@pytest.mark.parametrize(
    ("name", "mode"),
    [
        (
            "very_long_astrophysical_feature_name_with_units_in_parsecs",
            "underscore",
        ),
        ("very long astrophysical feature name with units in parsecs", "space"),
        (
            "supercalifragilisticexpialidociousfeaturenamewithoutseparators",
            "unbroken",
        ),
    ],
)
def test_long_feature_name_wraps_without_clipping(name, mode):
    X = pd.DataFrame({name: np.linspace(0.0, 1.0, 8), "x1": np.zeros(8)})
    dep = interp.dependence(_AdditiveNormalModel(), X, name, n_grid=4)
    drawn = dep.plot()
    try:
        xlabel_lines = drawn.ax.get_xlabel().split("\n")
        assert len(xlabel_lines) > 1
        title_lines = drawn.figure._suptitle.get_text().split("\n")
        if mode == "underscore":
            assert "".join(xlabel_lines) == name
            assert all(line.endswith("_") for line in xlabel_lines[:-1])
            assert all(
                line.endswith("_") or " " in line for line in title_lines[:-1]
            )
            assert "".join(title_lines).replace(" ", "") == (
                f"Dependence on {name}".replace(" ", "")
            )
        elif mode == "space":
            assert " ".join(xlabel_lines) == name
            assert " ".join(title_lines) == f"Dependence on {name}"
        else:
            assert "".join(xlabel_lines) == name
        for dpi in (100, 300):
            drawn.figure.set_dpi(dpi)
            drawn.figure.canvas.draw()
            renderer = drawn.figure.canvas.get_renderer()
            fig_box = drawn.figure.get_window_extent(renderer=renderer)
            xl_box = drawn.ax.xaxis.label.get_window_extent(renderer=renderer)
            st_box = drawn.figure._suptitle.get_window_extent(renderer=renderer)
            for label, box in (("xlabel", xl_box), ("suptitle", st_box)):
                assert box.x0 >= fig_box.x0 - 1.0, (
                    f"{label} clipped left at {dpi} dpi: {box}"
                )
                assert box.x1 <= fig_box.x1 + 1.0, (
                    f"{label} clipped right at {dpi} dpi: {box}"
                )
    finally:
        plt.close(drawn.figure)


def test_dependence_does_not_flag_removed_item_names():
    assert not hasattr(_dependence, "_ITEM_NAMES")
    Spectrum = type("Spectrum", (), {"__module__": "lazy.fake_mod"})
    assert not _dependence._is_item(Spectrum())
