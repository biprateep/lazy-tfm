# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The estimator protocol, exercised through a backend-free stand-in.

Nothing here needs a GPU or a checkpoint: a Gaussian whose mean tracks the first
feature satisfies the same contract the real backends do, so it can carry the
whole scikit-learn conformance suite.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import ensemble
from sklearn import exceptions
from sklearn import inspection
from sklearn import model_selection
from sklearn import preprocessing
import standins

import lazy
from lazy import distributions
from lazy.models import registry

GaussianDummy = standins.GaussianDummy


def _point(method):
    """The point-estimate argument that ``method`` needs, if any."""
    return {"method": "mode"} if method == "evaluate" else {}


@pytest.fixture
def data():
    generator = np.random.default_rng(0)
    X = pd.DataFrame(
        {"a": generator.uniform(0.2, 1.8, 64), "b": generator.normal(size=64)}
    )
    return X, X["a"].to_numpy()


def _default_grid(y):
    """The grid a model without a native grid defaults to: over y's range."""
    low, high = float(np.min(y)), float(np.max(y))
    pad = lazy.base.DEFAULT_PADDING * (high - low)
    return lazy.Grid.linear(
        low - pad,
        high + pad,
        lazy.base.DEFAULT_N_BINS,
        normalization="trapezoid",
    )


def test_fit_returns_self_and_sets_fitted_attributes(data):
    X, y = data
    est = GaussianDummy()
    assert est.fit(X, y) is est
    assert est.n_features_in_ == 2
    assert list(est.feature_names_in_) == ["a", "b"]
    assert est.y_range_ == (float(y.min()), float(y.max()))
    assert est.grid_ == _default_grid(y)


def test_predict_proba_is_normalized_on_the_grid(data):
    X, y = data
    pdfs = GaussianDummy().fit(X, y).predict_proba(X)
    grid = _default_grid(y)
    assert pdfs.shape == (len(X), grid.n_bins)
    assert np.allclose(np.trapezoid(pdfs, grid.centers, axis=1), 1.0)


def test_predict_pdf_is_an_alias_of_predict_proba(data):
    X, y = data
    est = GaussianDummy().fit(X, y)
    assert np.array_equal(est.predict_pdf(X), est.predict_proba(X))


def test_predict_recovers_the_truth_for_a_well_specified_model(data):
    X, y = data
    z = GaussianDummy(sigma=0.05).fit(X, y).predict(X, method="mode")
    # One grid bin plus the peak's discreteness.
    assert np.abs(z - y).max() < 0.02


@pytest.mark.parametrize("method", lazy.POINT_ESTIMATORS)
def test_every_point_estimate_method_is_usable(data, method):
    X, y = data
    z = GaussianDummy().fit(X, y).predict(X, method=method)
    assert z.shape == (len(X),)
    assert np.isfinite(z).all()


def test_unknown_method_names_the_alternatives(data):
    X, y = data
    est = GaussianDummy().fit(X, y)
    with pytest.raises(ValueError, match="method must be one of"):
        # The un-prefixed spelling is not accepted.
        est.predict(X, method="peak")


def test_score_is_negated_crps_so_higher_is_better(data):
    X, y = data
    sharp = GaussianDummy(sigma=0.05).fit(X, y).score(X, y)
    blunt = GaussianDummy(sigma=0.5).fit(X, y).score(X, y)
    assert sharp > blunt


def test_regressor_meta_estimators_accept_a_model(data):
    X, y = data
    stack = ensemble.StackingRegressor([("dummy", GaussianDummy())], cv=2)
    assert stack.fit(X, y).predict(X).shape == (len(X),)
    # The dummy's mode tracks column a, in steps of the grid, so the
    # dependence on a never falls and rises overall.
    average = inspection.partial_dependence(
        GaussianDummy().fit(X, y), X, ["a"]
    )["average"][0]
    assert np.all(np.diff(average) >= 0) and average[-1] > average[0] + 1


# -- the grid is an argument to the prediction, not to the fit ---------------


def test_a_grid_passed_at_call_time_is_used(data):
    X, y = data
    est = GaussianDummy().fit(X, y)
    assert est.predict_proba(
        X, lazy.Grid.linear(0.0, 3.0, 37, normalization="trapezoid")
    ).shape == (
        len(X),
        37,
    )
    assert est.predict_proba(X, np.linspace(0.05, 2.95, 30)).shape == (
        len(X),
        30,
    )
    assert est.predict(
        X, y_grid=np.linspace(0.05, 2.95, 30), method="mode"
    ).shape == (len(X),)


def test_one_fitted_model_answers_on_many_grids_without_refitting(data):
    X, y = data
    est = GaussianDummy(sigma=0.05).fit(X, y)
    coarse = est.predict(
        X,
        y_grid=lazy.Grid.linear(0.0, 2.0, 50, normalization="trapezoid"),
        method="mode",
    )
    fine = est.predict(
        X,
        y_grid=lazy.Grid.linear(0.0, 2.0, 400, normalization="trapezoid"),
        method="mode",
    )
    assert est.offset_ is not None  # nothing was refitted
    # Same estimator, coarser resolution.
    assert np.abs(coarse - fine).max() < 0.05


def test_the_constructor_grid_is_the_default(data):
    X, y = data
    est = GaussianDummy(
        y_grid=lazy.Grid.linear(0.0, 3.0, 37, normalization="trapezoid")
    ).fit(X, y)
    assert est.predict_proba(X).shape == (len(X), 37)
    # ... and a call-time grid still wins
    assert est.predict_proba(
        X, lazy.Grid.linear(0.0, 2.0, 11, normalization="trapezoid")
    ).shape == (
        len(X),
        11,
    )


def test_predict_cdf_is_zero_below_and_one_above_the_distribution(data):
    X, y = data
    wide = lazy.Grid.linear(
        -5.0, 7.0, 60, normalization="trapezoid"
    )  # beyond the default grid's ends
    cdf = GaussianDummy().fit(X, y).predict_cdf(X, wide)
    assert (np.diff(cdf, axis=1) >= 0.0).all()
    np.testing.assert_array_equal(cdf[:, [0, -1]], [[0.0, 1.0]] * len(X))


# -- input validation --------------------------------------------------------


def test_columns_may_be_reordered_but_not_renamed(data):
    X, y = data
    est = GaussianDummy().fit(X, y)
    assert np.allclose(est.predict_proba(X[["b", "a"]]), est.predict_proba(X))
    with pytest.raises(ValueError, match="feature names differ"):
        est.predict_proba(X.rename(columns={"a": "c"}))


def test_feature_count_mismatch_is_caught(data):
    X, y = data
    est = GaussianDummy().fit(X, y)
    with pytest.raises(ValueError, match="expecting 2 features"):
        est.predict_proba(X[["a"]])


def test_numpy_input_is_accepted(data):
    X, y = data
    est = GaussianDummy().fit(X.to_numpy(), y)
    assert est.n_features_in_ == 2
    assert not hasattr(est, "feature_names_in_")  # as in scikit-learn
    assert est.predict_proba(X.to_numpy()).shape == (
        len(X),
        lazy.datasets.DC1_GRID.n_bins,
    )


def test_mismatched_lengths_are_rejected(data):
    X, y = data
    with pytest.raises(ValueError, match="rows but y has"):
        GaussianDummy().fit(X, y[:-1])


def test_non_finite_targets_are_rejected(data):
    X, y = data
    y = y.copy()
    y[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        GaussianDummy().fit(X, y)


def test_predict_before_fit_raises(data):
    X, _ = data
    with pytest.raises(exceptions.NotFittedError):
        GaussianDummy().predict_proba(X)


# -- scikit-learn conformance ------------------------------------------------


def test_sklearn_get_set_params_and_clone_round_trip():
    est = GaussianDummy(sigma=0.3)
    assert est.get_params()["sigma"] == 0.3
    copy = sklearn_base.clone(est)
    assert copy.get_params() == est.get_params()
    assert not hasattr(copy, "offset_")
    est.set_params(sigma=0.7)
    assert est.sigma == 0.7


def test_point_estimates_returns_every_definition_at_once(data):
    X, y = data
    est = GaussianDummy().fit(X, y)
    estimates = est.point_estimates(est.predict_proba(X))
    assert set(estimates) == set(lazy.POINT_ESTIMATORS)


def test_evaluate_returns_a_one_row_metric_table(data):
    X, y = data
    table = GaussianDummy().fit(X, y).evaluate(X, y, method="mode")
    assert len(table) == 1
    assert table["model"].iloc[0] == "GaussianDummy"
    assert table["point_estimate"].iloc[0] == "mode"
    assert {"bias", "sigma_iqr", "cde_loss", "pit_ks"} <= set(table.columns)


# -- native distributions, quantiles and native grids ------------------------


class _WithNativeGrid(GaussianDummy):
    """The stand-in, plus a native grid fixed at fit."""

    def _fit(self, X, y):
        super()._fit(X, y)
        self.native_grid_ = lazy.Grid.linear(
            0.0, 3.0, 30, normalization="histogram"
        )


def test_the_default_distribution_is_the_density_on_the_default_grid(data):
    X, y = data
    est = GaussianDummy().fit(X, y)
    dist = est.predict_distribution(X)
    assert isinstance(dist, lazy.distributions.HistogramDistribution)
    np.testing.assert_array_equal(dist.bins, _default_grid(y).edges)
    masses = est.predict_proba(X) * _default_grid(y).widths
    np.testing.assert_allclose(
        dist.probabilities,
        masses / masses.sum(axis=1, keepdims=True),
        atol=1e-12,
    )


def test_quantiles_agree_with_the_grid_median(data):
    X, y = data
    est = GaussianDummy().fit(X, y)
    median = est.predict_quantiles(X, [0.5])[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        omitted = est.predict(X)
    np.testing.assert_array_equal(omitted, est.predict(X, method="median"))
    np.testing.assert_array_equal(omitted, est.predict_distribution(X).median())
    np.testing.assert_array_equal(median, omitted)
    np.testing.assert_allclose(
        median,
        est.predict(X, method="median", y_grid=est.grid_),
        atol=_default_grid(y).widths[0],
    )
    low, mid, high = est.predict_quantiles(X).T
    assert (low <= mid).all() and (mid <= high).all()


def test_predict_proba_is_the_distribution_on_the_default_grid(data):
    X, y = data
    est = GaussianDummy().fit(X, y)
    np.testing.assert_allclose(
        est.predict_proba(X),
        est.predict_distribution(X).on_grid(est.grid_),
        rtol=1e-12,
        atol=1e-12,
    )


def test_predict_pit_is_the_distributions_cdf_at_the_truth(data):
    X, y = data
    est = GaussianDummy().fit(X, y)
    pit = est.predict_pit(X, y)
    assert pit.shape == (len(X),)
    dist = est.predict_distribution(X)
    np.testing.assert_allclose(pit, np.diag(dist.cdf(y)), atol=1e-15)
    # The same distribution, scored bin by bin as a histogram grid.
    grid = lazy.Grid.from_edges(est.grid_.edges, normalization="histogram")
    _, grid_pit = lazy.metrics.per_object_scores(y, grid, est.predict_proba(X))
    np.testing.assert_allclose(pit, grid_pit, atol=1e-12)


def test_the_native_grid_is_requested_by_name(data):
    X, y = data
    est = _WithNativeGrid().fit(X, y)
    assert est.predict_proba(X, "native").shape == (len(X), 30)
    assert est.grid_ == _default_grid(y)  # still the default
    native = _WithNativeGrid(y_grid="native").fit(X, y)
    assert native.grid_ == native.native_grid
    assert native.predict_proba(X).shape == (len(X), 30)


def test_an_estimator_without_a_native_grid_says_so(data):
    X, y = data
    est = GaussianDummy().fit(X, y)
    with pytest.raises(AttributeError, match="no native grid"):
        est.predict_proba(X, "native")


def test_as_grid_refuses_the_native_sentinel():
    with pytest.raises(ValueError, match="native grid"):
        lazy.as_grid("native")


@pytest.mark.parametrize(
    "call",
    [
        lambda est, X, y: est.predict_proba(X),
        lambda est, X, y: est.predict_cdf(X),
        lambda est, X, y: est.predict(X, method="mode"),
        lambda est, X, y: est.predict_pdf(X),
        lambda est, X, y: est.predict_quantiles(X),
        lambda est, X, y: est.predict_interval(X),
        lambda est, X, y: est.predict_pit(X, y),
        lambda est, X, y: est.predict_distribution(X),
        lambda est, X, y: est.score(X, y),
        lambda est, X, y: est.evaluate(X, y, method="mode"),
    ],
)
def test_no_rows_are_refused_before_the_model_runs(data, call):
    X, y = data
    est = _CountingDummy().fit(X, y)
    with pytest.raises(ValueError, match=r"Found array with 0 sample\(s\)"):
        call(est, X.iloc[:0], y[:0])
    assert getattr(est, "calls_", 0) == 0


@pytest.mark.parametrize(
    "call",
    [
        lambda est, X, y: est.predict_proba(X),
        lambda est, X, y: est.predict_pdf(X),
        lambda est, X, y: est.predict_cdf(X),
        lambda est, X, y: est.predict(X),
        lambda est, X, y: est.predict_distribution(X),
        lambda est, X, y: est.predict_quantiles(X),
        lambda est, X, y: est.predict_pit(X, y),
        lambda est, X, y: est.score(X, y),
        lambda est, X, y: est.evaluate(X, y),
        lambda est, X, y: est.point_estimates(np.ones((len(X), 200))),
        lambda est, X, y: est.predict_proba(X, "native"),
        lambda est, X, y: est.native_grid,
    ],
)
@pytest.mark.parametrize("y_grid", [None, "native"])
def test_every_method_of_an_unfitted_model_raises_not_fitted(
    data, call, y_grid
):
    X, y = data
    with pytest.raises(exceptions.NotFittedError):
        call(_WithNativeGrid(y_grid=y_grid), X, y)


def test_the_native_grid_error_tells_unfitted_from_absent(data):
    X, y = data
    with pytest.raises(exceptions.NotFittedError, match="not fitted yet"):
        GaussianDummy().native_grid  # noqa: B018 - the access is the test.
    with pytest.raises(AttributeError, match="has no native grid") as info:
        GaussianDummy().fit(X, y).native_grid  # noqa: B018 - as above.
    assert not isinstance(info.value, exceptions.NotFittedError)


class _CountingDummy(GaussianDummy):
    """The stand-in, counting how often inference runs."""

    def _predict_pdf(self, X, grid):
        self.calls_ = getattr(self, "calls_", 0) + 1
        return super()._predict_pdf(X, grid)


@pytest.mark.parametrize(
    "call",
    [
        lambda est, X, y: est.predict(X, method="z_mode"),
        lambda est, X, y: est.evaluate(X, y, method="z_mode"),
    ],
)
def test_an_unknown_method_is_refused_before_inference(data, call):
    X, y = data
    est = _CountingDummy().fit(X, y)
    with pytest.raises(ValueError, match="method must be one of"):
        call(est, X, y)
    assert getattr(est, "calls_", 0) == 0


@pytest.mark.parametrize("method", ["score", "evaluate", "predict_pit"])
def test_scoring_refuses_non_finite_targets_before_inference(data, method):
    X, y = data
    est = _CountingDummy().fit(X, y)
    y = y.copy()
    y[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        getattr(est, method)(X, y, **_point(method))
    assert getattr(est, "calls_", 0) == 0


@pytest.mark.parametrize("method", ["score", "evaluate", "predict_pit"])
def test_scoring_refuses_a_length_mismatch_before_inference(data, method):
    X, y = data
    est = _CountingDummy().fit(X, y)
    with pytest.raises(ValueError, match="rows but y has"):
        getattr(est, method)(X, y[:-1], **_point(method))
    assert getattr(est, "calls_", 0) == 0


@pytest.mark.parametrize("quantiles", [[0.5, 1.5], [np.nan], [[0.5]], "a"])
def test_predict_quantiles_refuses_bad_quantiles_before_inference(
    data, quantiles
):
    X, y = data
    est = _CountingDummy().fit(X, y)
    with pytest.raises(ValueError, match="quantiles must be"):
        est.predict_quantiles(X, quantiles)
    assert getattr(est, "calls_", 0) == 0


class _FailingDummy(GaussianDummy):
    """The stand-in, its fit failing after it has set attributes."""

    def __init__(self, *, sigma=0.1, fail=False, y_grid=None):
        super().__init__(sigma=sigma, y_grid=y_grid)
        self.fail = fail

    def _fit(self, X, y):
        super()._fit(X, y)
        if self.fail:
            raise RuntimeError("the backend failed")


def _fitted_attributes(est):
    return [name for name in vars(est) if name.endswith("_")]


@pytest.mark.parametrize(
    ("params", "target", "error"),
    [
        ({}, lambda y: np.where(np.arange(y.size) == 0, np.nan, y), ValueError),
        ({"fail": True}, lambda y: y, RuntimeError),
    ],
    ids=["refused", "failed"],
)
def test_a_failed_refit_leaves_the_model_unfitted(data, params, target, error):
    X, y = data
    est = _FailingDummy().fit(X, y)
    wider = np.column_stack([X, X, X.iloc[:, 0]])  # five unnamed columns
    with pytest.raises(error):
        est.set_params(**params).fit(wider, target(y))
    assert not _fitted_attributes(est)
    for features in (X, wider):
        with pytest.raises(exceptions.NotFittedError):
            est.predict(features, method="mode")


def test_fitting_no_rows_is_refused_like_scikit_learn(data):
    X, y = data
    est = GaussianDummy()
    with pytest.raises(ValueError, match=r"Found array with 0 sample\(s\)"):
        est.fit(X.iloc[:0], y[:0])
    with pytest.raises(exceptions.NotFittedError):
        est.predict_proba(X)  # the refused fit left it unfitted


@pytest.mark.parametrize(
    "call",
    [
        lambda est, X, y: est.predict_proba(X),
        lambda est, X, y: est.predict(X, method="mode"),
        lambda est, X, y: est.predict_cdf(X),
        lambda est, X, y: est.predict_quantiles(X),
        lambda est, X, y: est.predict_pit(X, y),
        lambda est, X, y: est.score(X, y),
        lambda est, X, y: est.evaluate(X, y, method="mode"),
    ],
)
def test_feature_name_warnings_point_at_the_callers_line(data, call):
    X, y = data
    est = GaussianDummy().fit(X, y)
    with pytest.warns(UserWarning, match="feature names") as record:
        call(est, X.to_numpy(), y)
    assert record[0].filename == __file__


def test_blocked_scoring_matches_the_whole_array_on_a_trapezoid_grid(
    data, monkeypatch
):
    X, y = data
    est = GaussianDummy().fit(X, y)
    pdfs = est.predict_proba(X)
    grid = _default_grid(y)
    monkeypatch.setattr(lazy.base, "_BLOCK_BYTES", 10 * 8 * grid.n_bins)
    np.testing.assert_array_equal(
        est.predict(X),
        est.predict_distribution(X).median(),
    )
    np.testing.assert_array_equal(
        est.predict(X, method="median", y_grid=grid),
        lazy.metrics.grid_point_estimates(grid, pdfs)["median"],
    )
    assert est.score(X, y, y_grid=grid) == -lazy.metrics.crps(y, grid, pdfs)
    assert est.score(X, y) == lazy.metrics.density_scorer("auto")(est, X, y)
    got_eval = est.evaluate(X, y, method="mode", y_grid=grid)
    legacy = lazy.metrics.summarize(
        y, grid, pdfs, label=est.name_, point="mode"
    )
    assert list(got_eval.columns[: len(legacy.columns)]) == list(legacy.columns)
    pd.testing.assert_frame_equal(got_eval[legacy.columns], legacy)
    assert list(got_eval.columns[len(legacy.columns) :]) == [
        "mae",
        "rmse",
        "coverage_0.68",
        "width_0.68",
        "coverage_0.95",
        "width_0.95",
    ]


def test_evaluate_scores_plain_residuals_by_default(data):
    X, y = data
    est = _CountingDummy().fit(X, y)
    table = est.evaluate(X, y, method="mode")
    assert table["scale"].iloc[0] == "none"
    assert table["bias"].iloc[0] == np.median(est.predict(X, method="mode") - y)
    scaled = est.evaluate(X, y, scale="1+y", method="mode")
    assert scaled["scale"].iloc[0] == "1+y"
    expected = np.median((est.predict(X, method="mode") - y) / (1 + y))
    assert scaled["bias"].iloc[0] == pytest.approx(expected)
    calls = est.calls_
    with pytest.raises(ValueError, match="scale must be one of"):
        est.evaluate(X, y, scale="log", method="mode")
    assert est.calls_ == calls


def test_every_warning_class_lazy_exports_is_a_lazy_warning():
    classes = [
        getattr(lazy, name)
        for name in lazy.__all__
        if isinstance(getattr(lazy, name), type)
        and issubclass(getattr(lazy, name), Warning)
    ]
    assert lazy.LazyWarning in classes
    assert [c for c in classes if not issubclass(c, lazy.LazyWarning)] == []


@pytest.mark.parametrize(
    "call",
    [
        lambda model, X, y: model.predict(X),
        lambda model, X, y: model.evaluate(X, y),
    ],
    ids=["predict", "evaluate"],
)
def test_omitted_point_estimate_uses_median_without_warning(data, call):
    X, y = data
    model = GaussianDummy().fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = call(model, X, y)
    expected = model.predict(X, method="median")
    if hasattr(result, "columns"):
        assert result["point_estimate"].iloc[0] == "median"
    else:
        np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(
        expected, model.predict_distribution(X).median()
    )
    assert (
        model.evaluate(X, y, method="mode")["point_estimate"].iloc[0] == "mode"
    )


@pytest.mark.parametrize("method", lazy.base.POINT_ESTIMATORS)
def test_a_point_estimate_passed_does_not_warn(data, method):
    X, y = data
    model = GaussianDummy().fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.predict(X, method=method)
        model.evaluate(X, y, method=method)
        lazy.metrics.density_scorer("crps")(model, X, y)


class _AtomMixtureDummy(lazy.base.BaseDensityRegressor):
    """Forecasts fixed atom-plus-continuous mixtures, native without a grid."""

    _BINS = np.array([0.0, 0.0, 1.0, 2.0, 2.0, 4.0])

    def __init__(self, y_grid=None):
        self.y_grid = y_grid

    def _fit(self, X, y):
        self.n_rows_ = len(y)
        self.y_range_ = (0.0, 4.0)

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)

    def _predict_distribution(self, X):
        atom_weights = np.array(
            [
                [0.5, 0.5, 0.0, 0.0, 0.0],
                [0.2, 0.2, 0.3, 0.2, 0.1],
            ],
            dtype=np.float64,
        )
        rows = atom_weights[np.arange(len(X)) % 2]
        left = distributions.HistogramDistribution(self._BINS, rows)
        cont = distributions.HistogramDistribution(
            np.array([0.0, 1.0, 4.0]),
            np.tile([0.8, 0.2], (len(X), 1)),
        )
        return distributions.MixtureDistribution(
            (left, cont), np.array([0.8, 0.2])
        )


class _GridMismatchDummy(lazy.base.BaseDensityRegressor):
    """Skewed quantile model whose grid median differs from native median."""

    def __init__(self, y_grid=None):
        self.y_grid = y_grid

    def _fit(self, X, y):
        self.y_range_ = (float(np.min(y)), float(np.max(y)))

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)

    def _predict_distribution(self, X):
        quants = np.array([0.1, 0.5, 0.9])
        offsets = np.asarray(X.iloc[:, 0], dtype=np.float64)[:, None]
        locs = offsets + np.array([[0.0, 0.05, 5.0]])
        return distributions.QuantileDistribution(quants, locs)


class _PureAtomDummy(lazy.base.BaseDensityRegressor):
    """Exact #723 mixture: 0.5 point mass at 0 plus 0.5 Uniform(0, 1)."""

    def __init__(self, y_grid=None):
        self.y_grid = y_grid

    def _fit(self, X, y):
        self.y_range_ = (0.0, 1.0)

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)

    def _predict_distribution(self, X):
        return distributions.HistogramDistribution(
            np.array([0.0, 0.0, 1.0]),
            np.tile([0.5, 0.5], (len(X), 1)),
        )


def test_native_summaries_match_predict_distribution_including_atoms(data):
    X, y = data
    for est in (
        GaussianDummy().fit(X, y),
        standins.HistogramStandIn(n_estimators=2, progress=False).fit(X, y),
        standins.QuantileStandIn(n_estimators=2, progress=False).fit(X, y),
        _PureAtomDummy().fit(X, y),
        _AtomMixtureDummy().fit(X, y),
    ):
        dist = est.predict_distribution(X)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            median_default = est.predict(X)
            median_explicit = est.predict(X, method="median")
            mean_est = est.predict(X, method="mean")
            mode_est = est.predict(X, method="mode")
        np.testing.assert_array_equal(median_default, median_explicit)
        np.testing.assert_array_equal(median_default, dist.median())
        np.testing.assert_array_equal(
            median_default, est.predict_quantiles(X, [0.5])[:, 0]
        )
        np.testing.assert_array_equal(mean_est, dist.mean())
        np.testing.assert_array_equal(
            mode_est,
            lazy.metrics.grid_point_estimate(
                est.grid_, est.predict_proba(X), "mode"
            ),
        )

    pure = _PureAtomDummy().fit(X, y)
    np.testing.assert_array_equal(pure.predict(X), 0.0)
    np.testing.assert_array_equal(pure.predict(X, method="mean"), 0.25)

    coarse = np.linspace(-2.0, 8.0, 5)
    skewed = _GridMismatchDummy(y_grid=coarse).fit(X, y)
    native = skewed.predict(X)
    gridded = skewed.predict(X, y_grid=coarse)
    np.testing.assert_array_equal(
        native, skewed.predict_distribution(X).median()
    )
    assert not np.allclose(native, gridded)


def test_clone_and_cross_val_predict_match_per_fold_median(data, monkeypatch):
    monkeypatch.setitem(registry.ESTIMATORS, "tabicl", standins.QuantileStandIn)
    X, y = data
    cv = model_selection.KFold(n_splits=3, shuffle=True, random_state=2)
    estimators = (
        standins.HistogramStandIn(n_estimators=2, progress=False),
        lazy.LazyModel("tabicl", n_estimators=2, progress=False),
        lazy.make_pipeline(
            preprocessing.StandardScaler(),
            lazy.LazyModel("tabicl", n_estimators=2, progress=False),
        ),
    )
    for template in estimators:
        expected = np.empty(len(y), dtype=np.float64)
        for train_idx, test_idx in cv.split(X, y):
            fold = sklearn_base.clone(template).fit(
                X.iloc[train_idx], y[train_idx]
            )
            expected[test_idx] = fold.predict_distribution(
                X.iloc[test_idx]
            ).median()
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            got = model_selection.cross_val_predict(template, X, y, cv=cv)
        np.testing.assert_array_equal(got, expected)


def test_scalar_table_and_chunked_predict_without_hidden_cache(
    data, monkeypatch
):
    monkeypatch.setitem(registry.ESTIMATORS, "tabicl", standins.QuantileStandIn)
    X, y = data
    wrapped = lazy.LazyModel("tabicl", chunk_size=7, progress=False).fit(X, y)
    piped = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        lazy.LazyModel("tabicl", chunk_size=7, progress=False),
    ).fit(X, y)
    scaled = piped[0].transform(X)

    for method in (None, *lazy.POINT_ESTIMATORS):
        kwargs = {} if method is None else {"method": method}
        table = wrapped.evaluate(X, y, **kwargs)
        assert wrapped.evaluate(X, y, y_grid=wrapped.grid_, **kwargs)[
            "crps"
        ].iloc[0] == -wrapped.score(X, y, y_grid=wrapped.grid_)
        assert wrapped.evaluate(X, y, **kwargs)["crps"].iloc[
            0
        ] == -wrapped.score(X, y)
        pd.testing.assert_frame_equal(
            table.drop(columns=["model"]),
            wrapped.estimator_.evaluate(X, y, **kwargs).drop(columns=["model"]),
        )
        pipe_table = piped.evaluate(X, y, **kwargs)
        step_table = piped[-1].evaluate(scaled, y, **kwargs)
        assert pipe_table["model"].iloc[0] == piped.name_
        assert step_table["model"].iloc[0] == piped[-1].name_
        pd.testing.assert_frame_equal(
            pipe_table.drop(columns=["model"]),
            step_table.drop(columns=["model"]),
        )

    hist_chunked = standins.HistogramStandIn(chunk_size=7, progress=False).fit(
        X, y
    )
    for method in (None, *lazy.POINT_ESTIMATORS):
        kwargs = {} if method is None else {"method": method}
        assert hist_chunked.evaluate(X, y, y_grid=hist_chunked.grid_, **kwargs)[
            "crps"
        ].iloc[0] == -hist_chunked.score(X, y, y_grid=hist_chunked.grid_)
        assert hist_chunked.evaluate(X, y, **kwargs)["crps"].iloc[
            0
        ] == -hist_chunked.score(X, y)

    default_table = wrapped.evaluate(X, y)
    assert default_table["model"].iloc[0] == wrapped.name_
    assert default_table["point_estimate"].iloc[0] == "median"
    assert default_table["bias"].iloc[0] == pytest.approx(
        float(np.median(wrapped.predict(X) - y))
    )

    dist = wrapped.predict_distribution(X)
    expected_mode = lazy.metrics.grid_point_estimate(
        wrapped.grid_, wrapped.predict_proba(X), "mode"
    )
    expected_native_grid_table = wrapped.estimator_.evaluate(
        X, y, y_grid=wrapped.native_grid_
    )
    pd.testing.assert_frame_equal(
        wrapped.evaluate(X, y, y_grid=wrapped.native_grid_)[
            ["cde_loss", "crps", "nll", "pit_ks"]
        ],
        expected_native_grid_table[["cde_loss", "crps", "nll", "pit_ks"]],
    )

    monkeypatch.setattr(
        standins.QuantileStandIn,
        "_predict_distribution",
        standins.refuse_every_row,
    )
    monkeypatch.setattr(
        lazy.LazyModel, "_predict_distribution", standins.refuse_every_row
    )
    monkeypatch.setattr(
        lazy.base, "_BLOCK_BYTES", 7 * 8 * wrapped.native_grid_.n_bins
    )

    calls = 0
    original = standins.QuantileStandIn._distribution_chunks

    def counting(self, features, size=None):
        nonlocal calls
        calls += 1
        yield from original(self, features, size)

    monkeypatch.setattr(
        standins.QuantileStandIn, "_distribution_chunks", counting
    )
    np.testing.assert_array_equal(wrapped.predict(X), dist.median())
    np.testing.assert_array_equal(
        wrapped.predict(X, method="mean"), dist.mean()
    )
    np.testing.assert_array_equal(
        wrapped.predict(X, method="mode"), expected_mode
    )
    assert calls == 3

    chunked_table = wrapped.evaluate(X, y)
    assert calls == 4
    pd.testing.assert_frame_equal(chunked_table, default_table)
    # Repeated call on the same X re-runs chunked inference (no hidden cache).
    np.testing.assert_array_equal(wrapped.predict(X), dist.median())
    assert calls == 5


class _UniformEstimator(lazy.base.BaseDensityRegressor):
    """Minimal regression estimator predicting Uniform(low, high)."""

    def __init__(self, low: float = 0.0, high: float = 1.0) -> None:
        self.low = low
        self.high = high

    def _fit(self, X: pd.DataFrame, y: np.ndarray) -> None:
        self._n_features = X.shape[1]

    def _default_grid(self) -> lazy.Grid:
        return lazy.Grid.linear(min(self.low, -5.0), max(self.high, 5.0), 2001)

    def _predict_distribution(self, X: pd.DataFrame):
        from lazy import distributions  # noqa: PLC0415

        edges = np.array([self.low, self.high], dtype=float)
        probs = np.ones((len(X), 1), dtype=float)
        return distributions.HistogramDistribution(edges, probs)

    def _predict_pdf(self, X: pd.DataFrame, grid: lazy.Grid) -> np.ndarray:
        return self._predict_distribution(X).on_grid(grid)


class _FixedOrderedEstimator(lazy.base.BaseDensityRegressor):
    """Minimal ordered classifier predicting fixed probabilities."""

    def __init__(
        self, probs: tuple[float, float, float] = (1.0, 0.0, 0.0)
    ) -> None:
        self.probs = probs

    def _classifies(self) -> bool:
        return True

    def _fit(self, X: pd.DataFrame, y: np.ndarray) -> None:
        raise TypeError("classifier")

    def _fit_classes(self, X: pd.DataFrame, y: np.ndarray) -> None:
        self._n_features = X.shape[1]

    def _predict_class_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.broadcast_to(
            np.asarray(self.probs, dtype=float), (len(X), 3)
        ).copy()

    def _predict_pdf(self, X: pd.DataFrame, grid: lazy.Grid) -> np.ndarray:
        raise TypeError("classifier")


def test_regression_score_matches_density_scorer_auto_and_flips_rankings():
    from sklearn import model_selection  # noqa: PLC0415

    rng = np.random.default_rng(744)
    X = pd.DataFrame({"x": rng.normal(size=12)})
    y_zero = np.zeros(12)
    grid = lazy.Grid.linear(-5.0, 5.0, 2001)

    est_a = _UniformEstimator(0.5, 0.6).fit(X, y_zero)
    est_b = _UniformEstimator(-5.0, 5.0).fit(X, y_zero)

    assert est_a.score(X, y_zero) == pytest.approx(
        lazy.metrics.density_scorer("auto")(est_a, X, y_zero), abs=1e-12
    )
    assert est_b.score(X, y_zero) == pytest.approx(
        lazy.metrics.density_scorer("auto")(est_b, X, y_zero), abs=1e-12
    )
    # Closed form at y=0: U(0.5, 0.6) has CDE 10, CRPS 8/15; U(-5, 5) has
    # CDE -0.1, CRPS 5/6. Legacy CDE prefers B; new score prefers A.
    assert est_a.score(X, y_zero) == pytest.approx(-8.0 / 15.0, abs=1e-12)
    assert est_b.score(X, y_zero) == pytest.approx(-5.0 / 6.0, abs=1e-12)
    assert est_a.score(X, y_zero) > est_b.score(X, y_zero)
    cde_scorer = lazy.metrics.density_scorer("cde_loss", grid)
    assert cde_scorer(est_b, X, y_zero) > cde_scorer(est_a, X, y_zero)

    cv = model_selection.KFold(n_splits=3)
    cv_a = model_selection.cross_val_score(est_a, X, y_zero, cv=cv).mean()
    cv_b = model_selection.cross_val_score(est_b, X, y_zero, cv=cv).mean()
    assert cv_a > cv_b
    cv_cde_a = model_selection.cross_val_score(
        est_a, X, y_zero, cv=cv, scoring=cde_scorer
    ).mean()
    cv_cde_b = model_selection.cross_val_score(
        est_b, X, y_zero, cv=cv, scoring=cde_scorer
    ).mean()
    assert cv_cde_b > cv_cde_a


def test_ordered_score_matches_density_scorer_auto_and_flips_rankings():
    from sklearn import model_selection  # noqa: PLC0415

    rng = np.random.default_rng(744)
    X = pd.DataFrame({"x": rng.normal(size=12)})
    # Ordered classification ranking flip at class 0:
    # A=(0, 0.9, 0.1) has Brier 1.82, RPS 1.01;
    # B=(0.2, 0, 0.8) has Brier 1.28, RPS 1.28.
    y_fit_ord = pd.Categorical(
        [0, 1, 2] * 4, categories=[0, 1, 2], ordered=True
    )
    y_ord = pd.Categorical(
        np.zeros(12, dtype=int), categories=[0, 1, 2], ordered=True
    )
    ord_a = _FixedOrderedEstimator((0.0, 0.9, 0.1)).fit(X, y_fit_ord)
    ord_b = _FixedOrderedEstimator((0.2, 0.0, 0.8)).fit(X, y_fit_ord)
    assert ord_a.score(X, y_ord) == pytest.approx(-1.01, abs=1e-12)
    assert ord_b.score(X, y_ord) == pytest.approx(-1.28, abs=1e-12)
    assert ord_a.score(X, y_ord) == pytest.approx(
        lazy.metrics.density_scorer("auto")(ord_a, X, y_ord), abs=1e-12
    )
    assert ord_a.score(X, y_ord) > ord_b.score(X, y_ord)
    brier_scorer = lazy.metrics.density_scorer("brier")
    assert brier_scorer(ord_b, X, y_ord) > brier_scorer(ord_a, X, y_ord)
    # Train folds see all three classes; test rows are all class 0.
    y_cv_ord = pd.Categorical(
        [0, 1, 2] + [0] * 9, categories=[0, 1, 2], ordered=True
    )
    ord_cv = [(np.arange(3), np.arange(3, 12))]
    cv_ord_a = model_selection.cross_val_score(
        ord_a, X, y_cv_ord, cv=ord_cv
    ).mean()
    cv_ord_b = model_selection.cross_val_score(
        ord_b, X, y_cv_ord, cv=ord_cv
    ).mean()
    assert cv_ord_a == pytest.approx(-1.01, abs=1e-12)
    assert cv_ord_b == pytest.approx(-1.28, abs=1e-12)
    assert cv_ord_a > cv_ord_b


def test_cde_migration_recipes_match_former_formulas():
    import standins  # noqa: PLC0415

    rng = np.random.default_rng(744)
    X = rng.normal(size=(30, 3))
    y = X[:, 0] + 0.2 * rng.normal(size=30)
    reg_scorer = lazy.metrics.density_scorer("cde_loss", "native")
    for est in (standins.HistogramStandIn(), standins.QuantileStandIn()):
        est.fit(X[:20], y[:20])
        expected = -lazy.metrics.cde_loss(
            y[20:], est._default_grid(), est.predict_proba(X[20:])
        )
        assert reg_scorer(est, X[20:], y[20:]) == pytest.approx(
            expected, abs=1e-12
        )

    X_df = pd.DataFrame({"x": rng.normal(size=12)})
    y_nom = np.array(["a", "b", "c"] * 4)
    y_ord = pd.Categorical(y_nom, categories=["a", "b", "c"], ordered=True)
    clf_scorer = lazy.metrics.density_scorer("cde_loss")
    for y_cls in (y_nom, y_ord):
        clf = _FixedOrderedEstimator((0.2, 0.5, 0.3)).fit(X_df, y_cls)
        expected = -lazy.metrics.class_cde_loss(
            y_cls, clf.predict_proba(X_df), clf.classes_
        )
        assert clf_scorer(clf, X_df, y_cls) == pytest.approx(
            expected, abs=1e-12
        )


def test_ordered_score_unseen_floor_returns_nan_and_warns():
    X_df = pd.DataFrame({"x": np.linspace(0.0, 1.0, 6)})
    y_fit = pd.Categorical([0, 1, 2] * 2, categories=[0, 1, 2], ordered=True)
    y_eval = pd.Categorical([0, 1, 3], categories=[0, 1, 2, 3], ordered=True)
    clf = _FixedOrderedEstimator((0.2, 0.5, 0.3)).fit(X_df, y_fit)
    with pytest.raises(ValueError, match="outside the classes"):
        clf.score(X_df.iloc[:3], y_eval)
    with pytest.warns(lazy.LazyWarning, match="NaN for the RPS"):
        got = clf.score(X_df.iloc[:3], y_eval, unseen="floor")
    assert np.isnan(got)
    with pytest.warns(lazy.LazyWarning, match="NaN for the RPS"):
        table = clf.evaluate(X_df.iloc[:3], y_eval, unseen="floor")
    assert np.isnan(table["rps"].iloc[0])


def test_predict_pit_and_evaluate_are_chunk_invariant_with_atoms(monkeypatch):
    rng = np.random.default_rng(11)
    n = 25
    X = pd.DataFrame({"a": rng.normal(size=n)})
    y = np.zeros(n)

    class _AtomStandIn(standins.QuantileStandIn):
        def _predict_quantiles(self, features, levels):
            del levels
            # Half mass tied at 0.0 for every row.
            locs = np.tile(
                np.array([0.0, 0.0, 0.0, 1.0, 2.0]), (len(features), 1)
            )
            return lazy.distributions.QuantileDistribution(
                np.array([0.0, 0.25, 0.5, 0.75, 1.0]), locs
            )

    model = _AtomStandIn().fit(X, y)
    model.chunk_size = 100
    pit_default = model.predict_pit(X, y)
    pit_one = model.predict_pit(X, y, random_state=7)
    eval_one = model.evaluate(X, y)
    expected_default = model.predict_distribution(X).pit(y, random_state=0)
    expected_seven = model.predict_distribution(X).pit(y, random_state=7)
    np.testing.assert_array_equal(pit_default, expected_default)
    np.testing.assert_array_equal(pit_one, expected_seven)
    assert not np.array_equal(pit_default, pit_one)
    # evaluate() uses default seed 0, matching predict_pit(X, y).
    pit_stats = lazy.metrics.pit_statistics(pit_default)
    assert eval_one["pit_ks"].iloc[0] == pytest.approx(
        pit_stats["pit_ks"], abs=1e-12
    )

    model.chunk_size = 6
    pit_many = model.predict_pit(X, y, random_state=7)
    eval_many = model.evaluate(X, y)

    np.testing.assert_array_equal(pit_many, pit_one)
    pd.testing.assert_frame_equal(eval_many, eval_one)
