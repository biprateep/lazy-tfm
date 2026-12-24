# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Callable and mapping distribution targets for gradient-free explanations."""

import functools
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
import standins

from lazy import distributions
from lazy import interp


@pytest.fixture(name="reg_data")
def _reg_data():
    """Small synthetic regression set with one signal and two distractors."""
    rng = np.random.default_rng(17)
    X = pd.DataFrame(
        {
            "signal": rng.normal(size=120),
            "noise": rng.normal(size=120),
            "zero": np.zeros(120),
        }
    )
    y = 2.5 * X["signal"].to_numpy() + rng.normal(0.0, 0.2, size=120)
    return X.iloc[:90], y[:90], X.iloc[90:], y[90:]


@pytest.fixture(name="class_data")
def _class_data():
    """Three-class dataset driven by ``signal`` plus two distractors."""
    rng = np.random.default_rng(23)
    X = pd.DataFrame(
        {
            "signal": rng.normal(size=120),
            "noise": rng.normal(size=120),
            "zero": np.zeros(120),
        }
    )
    y = np.where(
        X["signal"] > 0.4,
        "hi",
        np.where(X["signal"] < -0.4, "lo", "mid"),
    )
    return X.iloc[:90], y[:90], X.iloc[90:], y[90:]


class _GridlessRegressor(sklearn_base.BaseEstimator):
    """Minimal fitted regressor with no ``grid_`` attribute."""

    def fit(self, X, y):
        frame = np.asarray(X, dtype=np.float64)
        self._means = frame.mean(axis=0)
        self._y_mean = float(np.mean(y))
        self._y_std = float(np.std(y))
        self.edges_ = np.linspace(
            self._y_mean - 4.0 * self._y_std,
            self._y_mean + 4.0 * self._y_std,
            21,
        )
        self.is_fitted_ = True
        return self

    def predict_distribution(self, X):
        frame = np.asarray(X, dtype=np.float64)
        centers = 0.5 * (self.edges_[:-1] + self.edges_[1:])
        widths = np.diff(self.edges_)
        loc = self._y_mean + 0.5 * (frame[:, 0] - self._means[0])
        scale = np.maximum(0.3, 0.5 + 0.2 * np.abs(frame[:, 1]))
        log_p = -0.5 * ((centers[None, :] - loc[:, None]) / scale[:, None]) ** 2
        log_p -= log_p.max(axis=1, keepdims=True)
        weights = np.exp(log_p)
        density = weights / (weights * widths[None, :]).sum(
            axis=1, keepdims=True
        )
        return distributions.HistogramDistribution(self.edges_, density)


class _SpyModel(sklearn_base.BaseEstimator):
    """Estimator that fails if fit or predict_distribution is ever called."""

    def fit(self, X, y):
        raise AssertionError("fit should not be called on early rejection")

    def predict_distribution(self, X):
        raise AssertionError(
            "predict_distribution should not be called on early rejection"
        )


def _reg_model():
    return standins.HistogramStandIn(n_estimators=2, progress=False)


def _width_80(dist):
    return dist.ppf(0.9)[:, 0] - dist.ppf(0.1)[:, 0]


@pytest.mark.parametrize(
    ("builtin", "fn"),
    [
        ("mean", lambda d: d.mean()),
        ("width:0.8", _width_80),
        ("sf:0.5", lambda d: d.sf(0.5)[:, 0]),
    ],
)
@pytest.mark.parametrize("method", ["loco", "permutation", "shapley"])
def test_callable_matches_builtin_targets_across_explain_methods(
    reg_data, builtin, fn, method
):
    X_ctx, y_ctx, X, _ = reg_data
    model = _reg_model()
    if method == "permutation":
        fitted = model.fit(X_ctx, y_ctx)
        ref = interp.explain(
            fitted, X, None, metric=builtin, method=method, random_state=3
        )
        got = interp.explain(
            fitted, X, None, metric=fn, method=method, random_state=3
        )
    else:
        ref = interp.explain(
            model,
            X,
            None,
            X_ctx,
            y_ctx,
            metric=builtin,
            method=method,
            random_state=3,
        )
        got = interp.explain(
            model,
            X,
            None,
            X_ctx,
            y_ctx,
            metric=fn,
            method=method,
            random_state=3,
        )
    np.testing.assert_allclose(got.values, ref.values, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        got.full_values, ref.full_values, atol=1e-12, rtol=1e-12
    )
    if ref.base_values is not None:
        assert got.base_values is not None
        np.testing.assert_allclose(
            got.base_values, ref.base_values, atol=1e-12, rtol=1e-12
        )
    assert got.y is None
    assert not got.metrics[0].directed


@pytest.mark.parametrize(
    ("builtin", "fn"),
    [
        ("mean", lambda d: d.mean()),
        ("width:0.8", _width_80),
        ("sf:0.5", lambda d: d.sf(0.5)[:, 0]),
    ],
)
def test_callable_matches_builtin_targets_in_buildup_and_context_loo(
    reg_data, builtin, fn
):
    X_ctx, y_ctx, X, _ = reg_data
    model = _reg_model()

    built_ref = interp.buildup(
        model,
        X.iloc[:5],
        None,
        X_ctx,
        y_ctx,
        row=0,
        order=["signal", "noise", "zero"],
        metric=builtin,
        random_state=4,
    )
    built_got = interp.buildup(
        model,
        X.iloc[:5],
        None,
        X_ctx,
        y_ctx,
        row=0,
        order=["signal", "noise", "zero"],
        metric=fn,
        random_state=4,
    )
    np.testing.assert_allclose(
        built_got.scores, built_ref.scores, atol=1e-12, rtol=1e-12
    )
    assert built_got.y is None

    # Default ranking path (explanation=None) also evaluates the callable.
    built_auto = interp.buildup(
        model,
        X.iloc[:5],
        None,
        X_ctx,
        y_ctx,
        row=0,
        metric=fn,
        random_state=4,
    )
    built_auto_ref = interp.buildup(
        model,
        X.iloc[:5],
        None,
        X_ctx,
        y_ctx,
        row=0,
        metric=builtin,
        random_state=4,
    )
    np.testing.assert_allclose(
        built_auto.scores, built_auto_ref.scores, atol=1e-12, rtol=1e-12
    )

    ctx_ref = interp.explain_context(
        model,
        X.iloc[:4],
        None,
        X_ctx,
        y_ctx,
        metric=builtin,
        method="loo",
        rows=[0, 5, 10],
    )
    ctx_got = interp.explain_context(
        model,
        X.iloc[:4],
        None,
        X_ctx,
        y_ctx,
        metric=fn,
        method="loo",
        rows=[0, 5, 10],
    )
    np.testing.assert_allclose(
        ctx_got.values, ctx_ref.values, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        ctx_got.full_values, ctx_ref.full_values, atol=1e-12, rtol=1e-12
    )
    assert ctx_got.y is None


@pytest.mark.parametrize("method", ["loco", "permutation", "shapley"])
def test_classifier_callable_entropy_matches_builtin(class_data, method):
    X_ctx, y_ctx, X, _ = class_data
    model = _reg_model()

    def _entropy(d):
        return d.entropy()

    if method == "permutation":
        fitted = model.fit(X_ctx, y_ctx)
        ref = interp.explain(
            fitted, X, None, metric="entropy", method=method, random_state=2
        )
        got = interp.explain(
            fitted, X, None, metric=_entropy, method=method, random_state=2
        )
    else:
        ref = interp.explain(
            model,
            X,
            None,
            X_ctx,
            y_ctx,
            metric="entropy",
            method=method,
            random_state=2,
        )
        got = interp.explain(
            model,
            X,
            None,
            X_ctx,
            y_ctx,
            metric=_entropy,
            method=method,
            random_state=2,
        )
    np.testing.assert_allclose(got.values, ref.values, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        got.full_values, ref.full_values, atol=1e-12, rtol=1e-12
    )
    assert got.metrics[0].name == "_entropy"

    if method == "loco":
        built_ref = interp.buildup(
            model,
            X.iloc[:4],
            None,
            X_ctx,
            y_ctx,
            row=0,
            metric="entropy",
            random_state=2,
        )
        built_got = interp.buildup(
            model,
            X.iloc[:4],
            None,
            X_ctx,
            y_ctx,
            row=0,
            metric=_entropy,
            random_state=2,
        )
        np.testing.assert_allclose(
            built_got.scores, built_ref.scores, atol=1e-12, rtol=1e-12
        )
        ctx_ref = interp.explain_context(
            model,
            X.iloc[:4],
            None,
            X_ctx,
            y_ctx,
            metric="entropy",
            method="loo",
            rows=[0, 3, 7],
        )
        ctx_got = interp.explain_context(
            model,
            X.iloc[:4],
            None,
            X_ctx,
            y_ctx,
            metric=_entropy,
            method="loo",
            rows=[0, 3, 7],
        )
        np.testing.assert_allclose(
            ctx_got.values, ctx_ref.values, atol=1e-12, rtol=1e-12
        )


def test_mapping_preserves_key_order_without_y_or_fitted_grid(reg_data):
    X_ctx, y_ctx, X, _ = reg_data
    fitted = _GridlessRegressor().fit(X_ctx, y_ctx)
    assert not hasattr(fitted, "grid_")

    targets = {
        "zeta_spread": lambda d: d.std(),
        "alpha_tail": lambda d: d.sf(0.25)[:, 0],
        "mean": lambda d: d.mean() + 10.0,
        "entropy": lambda d: d.std() * 2.0,
    }
    exp = interp.explain(
        fitted, X, None, metric=targets, method="permutation", random_state=5
    )
    expected_names = ("zeta_spread", "alpha_tail", "mean", "entropy")
    assert tuple(m.name for m in exp.metrics) == expected_names
    assert all(not m.directed for m in exp.metrics)
    assert exp.y is None

    # Colliding keys ("mean", "entropy") must invoke the caller's callables.
    dist = fitted.predict_distribution(X)
    np.testing.assert_allclose(
        exp.full_values[2], dist.mean() + 10.0, atol=1e-12
    )
    np.testing.assert_allclose(exp.full_values[3], dist.std() * 2.0, atol=1e-12)

    imp = exp.importance(signed=False)
    assert tuple(imp.columns) == expected_names
    assert exp.table("zeta_spread").shape == (len(X), 3)
    assert exp.table("alpha_tail").shape == (len(X), 3)

    drawn = exp.plot()
    try:
        assert len(drawn.axes) == len(expected_names)
    finally:
        plt.close(drawn.figure)

    # Metric objects store strings only, so explanations remain picklable.
    restored = pickle.loads(pickle.dumps(exp))
    assert tuple(m.name for m in restored.metrics) == expected_names
    np.testing.assert_array_equal(restored.values, exp.values)


def test_bare_callable_naming_rules(reg_data):
    X_ctx, y_ctx, X, _ = reg_data
    fitted = _GridlessRegressor().fit(X_ctx, y_ctx)

    def my_spread(d):
        return d.ppf(0.9)[:, 0] - d.ppf(0.1)[:, 0]

    named_exp = interp.explain(
        fitted, X, None, metric=my_spread, method="permutation", random_state=0
    )
    assert named_exp.metrics[0].name == "my_spread"
    assert named_exp.metrics[0].label == "my_spread"
    assert list(named_exp.importance().columns) == ["my_spread"]
    assert named_exp.table("my_spread").shape == (len(X), 3)

    lambda_exp = interp.explain(
        fitted,
        X,
        None,
        metric=lambda d: d.std(),
        method="permutation",
        random_state=0,
    )
    assert lambda_exp.metrics[0].name == "target"

    unnamed_fn = functools.partial(lambda d, k: k * d.std(), k=1.0)
    unnamed_exp = interp.explain(
        fitted,
        X,
        None,
        metric=unnamed_fn,
        method="permutation",
        random_state=0,
    )
    assert unnamed_exp.metrics[0].name == "target"


def test_linearity_and_exact_shapley_efficiency(reg_data):
    X_ctx, y_ctx, X, _ = reg_data
    model = _reg_model()
    a, b = 2.25, -1.75

    def f1(d):
        return d.mean()

    def f2(d):
        return d.ppf(0.9)[:, 0] - d.ppf(0.1)[:, 0]

    def combo(d):
        return a * f1(d) + b * f2(d)

    for method in ("loco", "shapley"):
        exp_combo = interp.explain(
            model,
            X.iloc[:10],
            None,
            X_ctx,
            y_ctx,
            metric={"f1": f1, "f2": f2, "combo": combo},
            method=method,
            random_state=11,
        )
        np.testing.assert_allclose(
            exp_combo.values[2],
            a * exp_combo.values[0] + b * exp_combo.values[1],
            atol=1e-10,
            rtol=1e-10,
        )
        if method == "shapley":
            d_full = model.fit(X_ctx, y_ctx).predict_distribution(X.iloc[:10])
            empty_ctx, empty_q = interp._noise(
                11,
                X_ctx.reset_index(drop=True),
                X.iloc[:10].reset_index(drop=True),
            )
            d_empty = model.fit(
                empty_ctx.set_axis(X_ctx.index), y_ctx
            ).predict_distribution(empty_q.set_axis(X.iloc[:10].index))
            assert exp_combo.sum_error is not None
            np.testing.assert_allclose(exp_combo.sum_error, 0.0, atol=1e-10)
            for idx, fn in enumerate((f1, f2, combo)):
                np.testing.assert_allclose(
                    exp_combo.full_values[idx], fn(d_full), atol=1e-10
                )
                np.testing.assert_allclose(
                    exp_combo.base_values[idx], fn(d_empty), atol=1e-10
                )
                np.testing.assert_allclose(
                    exp_combo.values[idx].sum(axis=-1),
                    fn(d_full) - fn(d_empty),
                    atol=1e-10,
                    rtol=1e-10,
                )

    ctx = interp.explain_context(
        model,
        X.iloc[:5],
        None,
        X_ctx,
        y_ctx,
        metric={"f1": f1, "f2": f2, "combo": combo},
        method="loo",
        rows=[0, 4, 9],
    )
    np.testing.assert_allclose(
        ctx.values[2],
        a * ctx.values[0] + b * ctx.values[1],
        atol=1e-10,
        rtol=1e-10,
    )
    assert list(ctx.importance().columns) == ["f1", "f2", "combo"]
    assert len(ctx.top(2, metric="combo")) == 2 * 5
    drawn_ctx = ctx.plot("combo")
    try:
        assert len(drawn_ctx.axes) == 1
    finally:
        plt.close(drawn_ctx.figure)

    built = interp.buildup(
        model,
        X.iloc[:5],
        None,
        X_ctx,
        y_ctx,
        row=0,
        order=["signal", "noise", "zero"],
        metric={"f1": f1, "f2": f2, "combo": combo},
        random_state=11,
    )
    np.testing.assert_allclose(
        built.scores[2],
        a * built.scores[0] + b * built.scores[1],
        atol=1e-10,
        rtol=1e-10,
    )
    drawn_buildup = built.plot(["f1", "combo"])
    try:
        assert len(drawn_buildup.axes) == 3
    finally:
        plt.close(drawn_buildup.figure)


@pytest.mark.parametrize("method", ["gradient", "integrated_gradients"])
def test_explain_refuses_callable_on_gradient_methods_early(reg_data, method):
    X_ctx, y_ctx, X, y = reg_data

    def my_target(d):
        return d.mean()

    with pytest.raises(ValueError) as exc_info:
        interp.explain(
            _SpyModel(), X, y, X_ctx, y_ctx, metric=my_target, method=method
        )
    message = str(exc_info.value)
    assert "my_target" in message
    assert "loco" in message
    assert "permutation" in message
    assert "shapley" in message

    with pytest.raises(ValueError, match="first_target"):
        interp.explain(
            _SpyModel(),
            X,
            None,
            metric={"first_target": my_target},
            method=method,
        )


def test_explain_context_refuses_callable_on_gradient_early(reg_data):
    X_ctx, y_ctx, X, y = reg_data

    def ctx_target(d):
        return d.mean()

    with pytest.raises(ValueError) as exc_info:
        interp.explain_context(
            _SpyModel(),
            X,
            y,
            X_ctx,
            y_ctx,
            metric=ctx_target,
            method="gradient",
        )
    message = str(exc_info.value)
    assert "ctx_target" in message
    assert "loo" in message


def test_unknown_method_still_reports_invalid_method(reg_data):
    X_ctx, y_ctx, X, _ = reg_data

    def _mean(d):
        return d.mean()

    with pytest.raises(ValueError, match="method must be"):
        interp.explain(
            _SpyModel(), X, None, X_ctx, y_ctx, metric=_mean, method="bogus"
        )
    with pytest.raises(ValueError, match="method must be"):
        interp.explain_context(
            _SpyModel(), X, None, X_ctx, y_ctx, metric=_mean, method="bogus"
        )


@pytest.mark.parametrize(
    "bad_fn",
    [
        lambda d: 1.0,
        lambda d: np.array(1.0),
        lambda d: d.sf(0.0),
        lambda d: np.zeros((len(d), 2)),
        lambda d: np.zeros(len(d) + 1),
        lambda d: np.ones(len(d), dtype=bool),
        lambda d: np.ones(len(d), dtype=np.complex128),
        lambda d: np.array(["x"] * len(d)),
        lambda d: np.array([None] * len(d), dtype=object),
    ],
)
def test_invalid_callable_return_raises_value_error_naming_target(
    reg_data, bad_fn
):
    X_ctx, y_ctx, X, _ = reg_data
    fitted = _GridlessRegressor().fit(X_ctx, y_ctx)
    with pytest.raises(ValueError) as exc_info:
        interp.explain(
            fitted,
            X.iloc[:5],
            None,
            metric={"bad_metric": bad_fn},
            method="permutation",
        )
    message = str(exc_info.value)
    assert "bad_metric" in message
    assert "float64" in message
    assert "5" in message


def test_integer_and_float32_returns_are_converted_to_float64(reg_data):
    X_ctx, y_ctx, X, _ = reg_data
    fitted = _GridlessRegressor().fit(X_ctx, y_ctx)
    exp = interp.explain(
        fitted,
        X.iloc[:6],
        None,
        metric={
            "ints": lambda d: np.arange(len(d), dtype=np.int64),
            "f32": lambda d: d.mean().astype(np.float32),
        },
        method="permutation",
        random_state=1,
    )
    assert exp.values.dtype == np.float64
    assert exp.full_values.dtype == np.float64


@pytest.mark.parametrize(
    ("mapping", "error_type"),
    [
        ({}, ValueError),
        ({"": lambda d: d.mean()}, ValueError),
        ({"   ": lambda d: d.mean()}, ValueError),
        ({1: lambda d: d.mean()}, TypeError),
        ({None: lambda d: d.mean()}, TypeError),
        ({"not_callable": 123}, TypeError),
    ],
)
def test_invalid_metric_mapping_is_rejected(reg_data, mapping, error_type):
    X_ctx, y_ctx, X, _ = reg_data
    for call in (
        lambda: interp.explain(
            _SpyModel(), X, None, X_ctx, y_ctx, metric=mapping, method="loco"
        ),
        lambda: interp.buildup(
            _SpyModel(), X, None, X_ctx, y_ctx, row=0, metric=mapping
        ),
        lambda: interp.explain_context(
            _SpyModel(), X, None, X_ctx, y_ctx, metric=mapping, method="loo"
        ),
    ):
        with pytest.raises(error_type):
            call()


def test_callable_target_copies_reused_float64_buffer(reg_data):
    X_ctx, y_ctx, X, _ = reg_data
    X_q = X.iloc[:4]
    model = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_ctx, y_ctx
    )
    buf = np.empty(len(X_q), dtype=np.float64)

    def f_mean(d):
        buf[:] = d.mean()
        return buf

    def f_std(d):
        buf[:] = d.std()
        return buf

    aliased = interp.explain(
        model,
        X_q,
        None,
        metric={"m": f_mean, "s": f_std},
        method="permutation",
        n_repeats=1,
        random_state=0,
    )
    separate = interp.explain(
        model,
        X_q,
        None,
        metric={"m": lambda d: d.mean().copy(), "s": lambda d: d.std().copy()},
        method="permutation",
        n_repeats=1,
        random_state=0,
    )
    np.testing.assert_allclose(
        aliased.full_values[0], separate.full_values[0], atol=1e-12
    )
    np.testing.assert_allclose(
        aliased.full_values[1], separate.full_values[1], atol=1e-12
    )
    assert not np.allclose(aliased.full_values[0], aliased.full_values[1])


def test_callable_target_rejects_masked_array_and_grad_tensor(reg_data):
    torch = pytest.importorskip("torch")
    X_ctx, y_ctx, X, _ = reg_data
    X_q = X.iloc[:4]
    model = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_ctx, y_ctx
    )
    ma = np.ma.masked_array(
        [1e9, 1.0, 2.0, 3.0], mask=[True, False, False, False]
    )
    for name, fn in (
        ("ma", lambda d: ma),
        ("t", lambda d: torch.tensor(d.mean(), requires_grad=True)),
    ):
        with pytest.raises(ValueError, match=rf"{name!r}.*float64.*\(4,\)"):
            interp.explain(
                model,
                X_q,
                None,
                metric={name: fn},
                method="permutation",
                n_repeats=1,
            )


def test_callable_target_loco_skips_grid_with_extreme_context_targets():
    rng = np.random.default_rng(0)
    X_ctx = pd.DataFrame({"a": rng.normal(size=20), "b": rng.normal(size=20)})
    y_extreme = np.where(np.arange(20) == 0, -1e308, 1e308)

    class _NoGrid(sklearn_base.BaseEstimator):
        def fit(self, X, y):
            del X, y
            self.fitted_ = True
            return self

        def predict_distribution(self, X):
            return distributions.QuantileDistribution(
                np.array([0.16, 0.5, 0.84]),
                np.tile([-1.0, 0.0, 1.0], (len(X), 1)),
            )

    model = _NoGrid().fit(X_ctx, np.zeros(20))
    exp = interp.explain(
        model,
        X_ctx.iloc[:3],
        None,
        X_ctx,
        y_extreme,
        metric=lambda d: d.mean(),
        method="loco",
    )
    assert exp.values.shape == (1, 3, 2)
