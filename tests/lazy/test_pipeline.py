# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""LazyPipeline, on a stand-in model."""

import inspect
import pickle
from typing import ClassVar
import warnings

import fakes
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn import base as sklearn_base
from sklearn import compose
from sklearn import exceptions
from sklearn import linear_model
from sklearn import model_selection
from sklearn import pipeline as sklearn_pipeline
from sklearn import preprocessing
import standins
import test_sources

import lazy
from lazy import encoders
from lazy import interp
from lazy.models import _ensemble
from lazy.models import limix
from lazy.models import registry
from lazy.models import tabpfn

GRID = lazy.Grid.linear(-6.0, 6.0, 40, normalization="trapezoid")

# The methods that return arrays or a table, with the arguments after X, by
# position.
FORWARDED = {
    "predict": lambda y: ("median", GRID),
    "predict_proba": lambda y: (GRID,),
    "predict_pdf": lambda y: (GRID,),
    "predict_cdf": lambda y: (GRID,),
    "predict_quantiles": lambda y: ([0.1, 0.5],),
    "predict_interval": lambda y: (0.8,),
    "predict_pit": lambda y: (y,),
    "evaluate": lambda y: (y, "median", GRID),
}
# The methods of a classifier alone; test_classification.py runs them.
CLASS_FORWARDED = ("predict_log_proba", "predict_set")


@pytest.fixture(name="regression")
def _regression():
    """Features, shape (60, 3), and a target that follows the first."""
    rng = np.random.default_rng(3)
    X = 5.0 + 3.0 * rng.normal(size=(60, 3))
    return X, 2.0 * X[:, 0] + rng.normal(0.0, 0.1, 60)


@pytest.fixture(name="fitted")
def _fitted(regression):
    """A fitted pipeline, and its model fitted alone on the scaled features."""
    X, y = regression
    model = standins.HistogramStandIn(n_estimators=2, progress=False)
    piped = lazy.make_pipeline(
        "passthrough", preprocessing.StandardScaler(), model
    )
    piped = sklearn_base.clone(piped).fit(X, y)
    scaled = preprocessing.StandardScaler().fit_transform(X)
    return piped, model.fit(scaled, y), scaled


class _Unreachable(sklearn_base.TransformerMixin, sklearn_base.BaseEstimator):
    """A step that fits, and fails the test if anything transforms with it."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        raise AssertionError("a step ran before the arguments were checked")


@pytest.mark.parametrize(
    ("method", "argument"),
    [("predict_quantiles", [0.5, 1.5]), ("predict_interval", 1.5)],
)
def test_a_bad_level_is_refused_before_any_step_runs(
    regression, method, argument
):
    X, y = regression
    piped = lazy.make_pipeline(
        _Unreachable(), standins.HistogramStandIn(n_estimators=2)
    )
    piped.steps[-1][1].fit(X, y)
    piped.steps[0][1].fit(X)
    with pytest.raises(ValueError, match="must"):
        getattr(piped, method)(X, argument)


@pytest.mark.parametrize("method", [*FORWARDED, "score"])
def test_an_empty_x_is_refused_before_any_step_runs(regression, method):
    X, y = regression
    piped = lazy.make_pipeline(
        _Unreachable(), standins.HistogramStandIn(n_estimators=2)
    )
    piped.steps[-1][1].fit(X, y)
    piped.steps[0][1].fit(X)
    arguments = FORWARDED.get(method, lambda y: (y,))(y[:0])
    with pytest.raises(ValueError, match="0 sample"):
        getattr(piped, method)(X[:0], *arguments)


@pytest.mark.parametrize("method", FORWARDED)
def test_a_density_method_answers_as_the_model_on_transformed_features(
    regression, fitted, method
):
    X, y = regression
    piped, model, scaled = fitted
    args = FORWARDED[method](y)
    got = getattr(piped, method)(X, *args)
    want = getattr(model, method)(scaled, *args)
    if method == "evaluate":
        assert got["model"].iloc[0] == piped.name_
        assert want["model"].iloc[0] == model.name_
        pd.testing.assert_frame_equal(
            got.drop(columns="model"), want.drop(columns="model")
        )
    else:
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_the_native_distribution_is_the_models_on_transformed_features(
    regression, fitted
):
    X, _ = regression
    piped, model, scaled = fitted
    np.testing.assert_array_equal(
        piped.predict_distribution(X).ppf([0.3]),
        model.predict_distribution(scaled).ppf([0.3]),
    )


def test_score_uses_the_grid_it_is_given(regression, fitted):
    """scikit-learn's Pipeline.score drops keywords without routing."""
    X, y = regression
    piped, model, scaled = fitted
    assert piped.score(X, y, GRID) == model.score(scaled, y, GRID)
    assert piped.score(X, y) == model.score(scaled, y)
    assert piped.score(X, y, GRID) != piped.score(X, y)


def test_a_method_the_last_step_lacks_is_absent(regression, fitted):
    X, y = regression
    piped, _, _ = fitted
    plain = lazy.make_pipeline(linear_model.LinearRegression()).fit(X, y)
    assert not hasattr(plain, "predict_quantiles")
    assert not hasattr(piped[:-1], "predict")


def test_a_pipeline_can_end_in_a_pipeline(regression, fitted):
    X, y = regression
    piped, _, _ = fitted
    nested = lazy.make_pipeline("passthrough", sklearn_base.clone(piped))
    np.testing.assert_array_equal(
        nested.fit(X, y).predict_quantiles(X, [0.5]),
        piped.predict_quantiles(X, [0.5]),
    )


@pytest.mark.parametrize("method", [*FORWARDED, *CLASS_FORWARDED, "score"])
def test_a_method_has_the_signature_of_the_models(method):
    """A change to the model's API must reach the pipeline."""
    ours = inspect.signature(getattr(lazy.LazyPipeline, method))
    theirs = inspect.signature(getattr(lazy.BaseDensityRegressor, method))
    assert [(p.name, p.kind, p.default) for p in ours.parameters.values()] == [
        (p.name, p.kind, p.default) for p in theirs.parameters.values()
    ]


def test_every_prediction_method_of_a_model_is_forwarded():
    predictions = {
        name
        for name in vars(lazy.BaseDensityRegressor)
        if name.startswith("predict") or name in ("score", "evaluate")
    }
    assert predictions == {
        *FORWARDED,
        *CLASS_FORWARDED,
        "predict_distribution",
        "score",
    }


class _Weighted(sklearn_base.TransformerMixin, sklearn_base.BaseEstimator):
    """A transformer that takes sample weights, and records those of fit."""

    def fit(self, X, y=None, sample_weight=None):
        self.weights_ = sample_weight
        return self

    def transform(self, X, sample_weight=None):
        return X


# _Weighted's inherited fit_transform passes no metadata to transform.
@pytest.mark.filterwarnings("ignore:.*fit_transform. does not forward")
def test_a_search_routes_metadata_to_fit_and_scores_without_it(regression):
    """The methods that predict take no metadata, and the routing says so."""
    X, y = regression
    weights = np.arange(1.0, 61.0)
    with sklearn.config_context(enable_metadata_routing=True):
        step = _Weighted().set_fit_request(sample_weight=True)
        step = step.set_transform_request(sample_weight=True)
        piped = lazy.make_pipeline(
            step, standins.HistogramStandIn(n_estimators=2, progress=False)
        )
        result = model_selection.cross_validate(
            piped,
            X,
            y,
            cv=2,
            params={"sample_weight": weights},
            return_estimator=True,
            error_score="raise",
        )
    assert np.isfinite(result["test_score"]).all()
    fold = result["estimator"][0][0].weights_
    assert len(fold) == 30 and set(fold) <= set(weights)


@pytest.mark.parametrize("name", ["predict", "evaluate"])
def test_a_pipeline_defaults_to_median_without_warning(
    fitted, regression, name
):
    piped, _, _ = fitted
    X, y = regression
    args = (X, y) if name == "evaluate" else (X,)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        default = getattr(piped, name)(*args)
        explicit = getattr(piped, name)(*args, method="median")
        mode_res = getattr(piped, name)(*args, method="mode")
    if name == "evaluate":
        pd.testing.assert_frame_equal(default, explicit)
        assert default["point_estimate"].iloc[0] == "median"
        assert mode_res["point_estimate"].iloc[0] == "mode"
    else:
        np.testing.assert_array_equal(default, explicit)
        np.testing.assert_array_equal(
            default, piped.predict_distribution(X).median()
        )


def test_a_classifier_pipeline_aligns_integer_targets_for_tabularizer_corr(
    monkeypatch,
):
    import pandas as pd  # noqa: PLC0415 - only here.

    from lazy.models import registry  # noqa: PLC0415 - only here.

    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        {
            "a": rng.normal(size=90),
            "b": rng.normal(size=90),
            "notes": rng.choice(["red", "blue", "green"], size=90),
        }
    )
    y_int = np.where(X["a"] ** 2 > 0.7, 2, np.where(X["b"] > 0, 1, 0))
    piped = lazy.make_pipeline(
        lazy.Tabularizer({"notes": "text_hashing"}, table="corr"),
        lazy.LazyClassifier("standin", n_estimators=2, progress=False),
    )
    piped.fit(X, y_int)
    assert piped.steps[-1][1].task_ == "classification"
    np.testing.assert_array_equal(piped.steps[-1][1].classes_, [0, 1, 2])
    assert piped.predict_proba(X.iloc[:5]).shape == (5, 3)


def test_a_trained_step_through_a_classifier_trains_and_sets_context_rows(
    regression, monkeypatch
):
    X, _ = regression
    y_str = np.array(["a", "b", "c"] * (len(X) // 3))
    y_ord = pd.Categorical(y_str, categories=["c", "b", "a"], ordered=True)
    y_int = np.array([0, 1, 2] * (len(X) // 3))
    monkeypatch.setitem(registry.ESTIMATORS, "tabpfn", standins.SoftKNNStandIn)
    seen = {}

    class _TrainedStep(
        sklearn_base.TransformerMixin, sklearn_base.BaseEstimator
    ):
        trains_through_model = True

        def fit(self, X, y=None):
            return self

        def _fit_through(self, X, y, later, model, params_for):
            del later, model, params_for
            seen["y"] = y
            self.context_rows_ = np.arange(0, len(X), 2)
            return X

        def transform(self, X):
            return X

    for targets, model in (
        (y_str, standins.SoftKNNStandIn(n_estimators=1, progress=False)),
        (y_ord, standins.SoftKNNStandIn(n_estimators=1, progress=False)),
        (y_int, lazy.LazyClassifier("tabpfn", n_estimators=1, progress=False)),
    ):
        piped = lazy.make_pipeline(_TrainedStep(), model).fit(X, targets)
        assert isinstance(seen["y"], pd.Categorical)
        assert piped.steps[-1][1].n_context_ == len(X) // 2
        if targets is y_ord:
            assert piped.steps[-1][1].ordered_ is True
            assert list(piped.steps[-1][1].classes_) == ["c", "b", "a"]
        probs = piped.predict_proba(X[:5])
        assert probs.shape == (5, 3)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)

    pytest.importorskip("torch")
    curves = [np.concatenate([X[i], X[i]]) for i in range(len(X))]
    frame = pd.DataFrame({"curve": curves, "x0": X[:, 0]})
    tab_pipe = lazy.make_pipeline(
        lazy.Tabularizer(
            {"curve": lazy.image.Pixels(size=1, n_channels=6)},
            n_columns=2,
            reducer=encoders.AdaptiveReducer(
                n_steps=2, validate_first=2, random_state=0
            ),
            table="reduce",
            statistics=False,
        ),
        lazy.LazyClassifier("tabpfn", n_estimators=2, progress=False),
    )
    frame_img = frame.assign(curve=[c.reshape(1, 1, 6) for c in frame["curve"]])
    fitted = tab_pipe.fit(frame_img, y_int)
    assert fitted.predict_proba(frame_img.iloc[:4]).shape == (4, 3)


def test_predict_pit_forwards_without_random_state_for_custom_estimators(
    regression,
):
    X, y = regression

    class _LegacyPitEstimator(sklearn_base.BaseEstimator):
        def fit(self, X, y):
            self.is_fitted_ = True
            return self

        def predict_pit(self, X, y):
            return np.full(len(X), 0.5)

    piped = lazy.make_pipeline(
        preprocessing.StandardScaler(), _LegacyPitEstimator()
    ).fit(X, y)
    np.testing.assert_array_equal(piped.predict_pit(X[:4], y[:4]), 0.5)


def _adaptive_corr_pipe(model):
    """An adaptive Tabularizer with table='corr' before ``model``."""
    return lazy.make_pipeline(
        lazy.Tabularizer(
            {
                "curve": lazy.Source(
                    lazy.image.Pixels(size=1, n_channels=8), columns=1
                )
            },
            n_columns=2,
            table=lazy.Source(method="corr", columns=1),
            reducer=encoders.AdaptiveReducer(
                n_steps=2, validate_first=2, random_state=0
            ),
            statistics=False,
        ),
        model,
    )


def _tabpfn_regressor(task):
    """Unfitted differentiable TabPFN model of ``task`` for fake tests."""
    return lazy.LazyModel(
        "tabpfn",
        task=task,
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    )


@pytest.mark.parametrize("task", ["regression", "auto"])
def test_adaptive_regression_pipeline_matches_float_and_numeric_text_targets(
    task, monkeypatch
):
    pytest.importorskip("torch")
    fakes.install("tabpfn", monkeypatch)
    rng = np.random.default_rng(1)
    y = np.arange(60, dtype=float)
    X_img = pd.DataFrame(
        {
            "noise": rng.normal(size=len(y)),
            "signal": y,
            "curve": [c.reshape(1, 1, 8) for c in rng.normal(size=(len(y), 8))],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        ad_float = _adaptive_corr_pipe(_tabpfn_regressor(task)).fit(X_img, y)
    ad_text = _adaptive_corr_pipe(_tabpfn_regressor(task))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ad_text.fit(X_img, y.astype(str))
    parsed = [w for w in caught if "parses as numbers" in str(w.message)]
    # The model's own warning, once, from the caller's line; none when the
    # task is explicit.
    assert len(parsed) == (task == "auto")
    assert all(w.filename == __file__ for w in parsed)
    assert ad_float[0].selected_ == {("table", None): ["remainder__signal"]}
    assert ad_text[0].selected_ == ad_float[0].selected_
    np.testing.assert_array_equal(
        ad_text.predict(X_img.iloc[:8], method="median"),
        ad_float.predict(X_img.iloc[:8], method="median"),
    )


def test_adaptive_pipeline_keeps_ordered_labels_in_their_order(monkeypatch):
    pytest.importorskip("torch")
    from lazy.encoders import _adaptive  # noqa: PLC0415 - optional torch.

    X, classes = test_sources._peaked_classes()
    order = ["hi", "mid", "lo"]
    labels = pd.Categorical(
        np.array(["lo", "mid", "hi"])[classes], categories=order, ordered=True
    )
    X_img = X.assign(curve=[c.reshape(1, 1, 8) for c in X["curve"]])
    monkeypatch.setattr(_adaptive, "improves", lambda losses, floor: False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        piped = _adaptive_corr_pipe(
            standins.SoftKNNStandIn(n_estimators=2, progress=False)
        ).fit(X_img, labels)
    assert piped[0].kept_ == "default"
    assert piped[0].selected_ == {("table", None): ["remainder__class_peak"]}
    assert piped[-1].ordered_ is True
    assert list(piped[-1].classes_) == order


def test_auto_pipeline_preserves_boolean_warning_without_class_head(
    monkeypatch,
):
    pytest.importorskip("torch")
    from lazy.models import tabpfn  # noqa: PLC0415 - only here.

    monkeypatch.delitem(tabpfn._CLASS_RECIPES, "v3")
    fakes.install("tabpfn", monkeypatch)
    rng = np.random.default_rng(2)
    y_bool = rng.random(60) > 0.5
    X = pd.DataFrame(
        {
            "noise": rng.normal(size=len(y_bool)),
            "signal": y_bool.astype(float) + 0.1 * rng.normal(size=len(y_bool)),
            "curve": list(rng.normal(size=(len(y_bool), 8))),
        }
    )
    settings = {
        **fakes.settings("tabpfn"),
        "version": "v3",
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
    }
    for table_method in ("corr", "pls"):
        pipe = lazy.make_pipeline(
            lazy.Tabularizer(
                test_sources._ASIDE, n_columns=1, table=table_method
            ),
            lazy.LazyModel("tabpfn", **settings),
        )
        with pytest.warns(
            FutureWarning, match="reads it as a regression on 0 and 1"
        ) as caught:
            pipe.fit(X, y_bool)
        matched = [w for w in caught if "y is boolean" in str(w.message)]
        assert len(matched) == 1
        assert matched[0].filename == __file__
        assert pipe[-1].task_ == "regression"


def test_adaptive_auto_pipeline_preserves_boolean_warning_without_class_head(
    monkeypatch,
):
    pytest.importorskip("torch")
    from lazy.models import tabpfn  # noqa: PLC0415 - only here.

    monkeypatch.delitem(tabpfn._CLASS_RECIPES, "v3")
    fakes.install("tabpfn", monkeypatch)
    rng = np.random.default_rng(2)
    y_bool = rng.random(60) > 0.5
    X_img = pd.DataFrame(
        {
            "noise": rng.normal(size=len(y_bool)),
            "signal": y_bool.astype(float) + 0.1 * rng.normal(size=len(y_bool)),
            "curve": [
                c.reshape(1, 1, 8) for c in rng.normal(size=(len(y_bool), 8))
            ],
        }
    )
    settings = {
        **fakes.settings("tabpfn"),
        "version": "v3",
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
    }
    ad_pipe = _adaptive_corr_pipe(lazy.LazyModel("tabpfn", **settings))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ad_pipe.fit(X_img, y_bool)
    bool_warns = [w for w in caught if "y is boolean" in str(w.message)]
    assert len(bool_warns) == 1
    assert issubclass(bool_warns[0].category, FutureWarning)
    assert ad_pipe[-1].task_ == "regression"


def test_auto_pipeline_with_class_head_warns_once_on_booleans():
    rng = np.random.default_rng(5)
    y_bool = rng.random(60) > 0.5
    X = pd.DataFrame(
        {
            "noise": rng.normal(size=len(y_bool)),
            "signal": y_bool.astype(float) + 0.1 * rng.normal(size=len(y_bool)),
            "curve": list(rng.normal(size=(len(y_bool), 8))),
        }
    )
    pipe = lazy.make_pipeline(
        lazy.Tabularizer(test_sources._ASIDE, n_columns=1),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    )
    with pytest.warns(FutureWarning, match="read as two classes") as caught:
        pipe.fit(X, y_bool)
    matched = [w for w in caught if "y is boolean" in str(w.message)]
    assert len(matched) == 1
    assert matched[0].filename == __file__
    assert pipe[-1].task_ == "classification"
    assert pipe.classes_.dtype == bool
    np.testing.assert_array_equal(pipe.classes_, [False, True])


def test_pipeline_leaves_missing_and_invalid_targets_for_validation():
    rng = np.random.default_rng(6)
    X = pd.DataFrame(
        {
            "x0": rng.normal(size=30),
            "x1": rng.normal(size=30),
            "curve": list(rng.normal(size=(30, 8))),
        }
    )
    pipe = lazy.make_pipeline(
        lazy.Tabularizer(test_sources._ASIDE, n_columns=1),
        standins.HistogramStandIn(
            task="regression", n_estimators=2, progress=False
        ),
    )
    with pytest.warns(lazy.LazyWarning, match="reduced by 'pca'"):
        with pytest.raises(ValueError, match="target y is None"):
            pipe.fit(X, None)
    with pytest.raises(ValueError, match="could not convert string to float"):
        pipe.fit(X, np.array(["bad"] * 30))
    with pytest.raises(ValueError, match="non-finite"):
        pipe.fit(X, np.array(["1.0"] * 29 + ["nan"]))


def test_pipeline_rejects_unsupported_tasks_and_limits_before_steps(
    monkeypatch,
):
    calls = 0

    class _TrackingTransformer(
        sklearn_base.TransformerMixin, sklearn_base.BaseEstimator
    ):
        def fit(self, X, y=None):
            nonlocal calls
            del X, y
            calls += 1
            return self

        def transform(self, X):
            return X

    def fail_download(self):
        raise AssertionError("checkpoint loaded")

    monkeypatch.setattr(
        _ensemble.ContextEnsembleEstimator, "_load_checkpoint", fail_download
    )
    rng = np.random.default_rng(14)
    X = rng.normal(size=(36, 2))
    y_12 = np.array([f"c{i}" for i in range(12)] * 3)
    y_3 = np.array(["a", "b", "c"] * 12)
    y_reg = rng.normal(size=len(X))

    with pytest.raises(ValueError, match="at most 10 classes"):
        lazy.make_pipeline(_TrackingTransformer(), lazy.LazyModel("tabfm")).fit(
            X, y_12
        )
    assert calls == 0

    monkeypatch.delitem(tabpfn._CLASS_RECIPES, "v3")
    with pytest.raises(NotImplementedError, match="does not classify"):
        lazy.make_pipeline(
            _TrackingTransformer(), lazy.LazyModel("tabpfn", version="v3")
        ).fit(X, y_3)
    assert calls == 0

    with pytest.raises(ValueError, match="conflicts with regression"):
        lazy.make_pipeline(
            _TrackingTransformer(),
            lazy.LazyEnsembleModel(
                [lazy.LazyClassifier("tabpfn")], task="regression"
            ),
        ).fit(X, y_reg)
    assert calls == 0

    with pytest.raises(ValueError, match="at most 10 classes"):
        lazy.make_pipeline(
            _TrackingTransformer(),
            lazy.LazyEnsembleModel(["tabpfn", "tabfm"], pooling="linear"),
        ).fit(X, y_12)
    assert calls == 0

    with pytest.raises(ValueError, match="task='regression'"):
        lazy.make_pipeline(
            _TrackingTransformer(),
            lazy.CalibratedClassifier(
                lazy.LazyModel("tabpfn", task="regression")
            ),
        ).fit(X, y_3)
    assert calls == 0

    with pytest.raises(lazy.UnknownNameError, match="unknown version 'v99'"):
        lazy.make_pipeline(
            _TrackingTransformer(), lazy.LazyModel("tabpfn", version="v99")
        ).fit(X, y_3)
    assert calls == 0


def test_trains_through_pipeline_warns_once_on_boolean_classes():
    class _TrainedStep(
        sklearn_base.TransformerMixin, sklearn_base.BaseEstimator
    ):
        trains_through_model = True

        def fit(self, X, y=None):
            return self

        def _fit_through(self, X, y, later, model, params_for):
            del y, later, model, params_for
            self.context_rows_ = np.arange(len(X))
            return X

        def transform(self, X):
            return X

    X = np.random.default_rng(15).normal(size=(40, 2))
    y_bool = X[:, 0] > 0
    pipe = lazy.make_pipeline(
        _TrainedStep(),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    )
    with pytest.warns(FutureWarning, match="read as two classes") as caught:
        pipe.fit(X, y_bool)
    bool_warns = [w for w in caught if "y is boolean" in str(w.message)]
    assert len(bool_warns) == 1
    assert pipe.classes_.dtype == bool
    np.testing.assert_array_equal(pipe.classes_, [False, True])


def _scalar_and_mixed_tables(seed=17):
    """Scalar and mixed DataFrames with regression and class targets."""
    rng = np.random.default_rng(seed)
    n = 48
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    cat = pd.Categorical(rng.choice(["low", "mid", "high"], size=n))
    scalar = pd.DataFrame({"x0": x0, "x1": x1, "cat": cat})
    mixed = scalar.assign(
        curve=[
            rng.normal(loc=float(v), size=12).cumsum()
            for v in np.linspace(-1.0, 1.0, n)
        ]
    )
    y_reg = 1.5 * x0 - 0.5 * x1 + rng.normal(0.0, 0.1, n)
    y_cls = pd.Series(np.where(x0 > 0.3, "pos", np.where(x1 < 0, "neg", "mid")))
    return scalar, mixed, y_reg, y_cls


def _assert_same_predictions(first, second, X, y, *, grid=GRID):
    """Asserts bit-for-bit equality across LazyModel prediction methods."""
    np.testing.assert_array_equal(first.predict(X), second.predict(X))
    assert first.score(X, y) == second.score(X, y)
    ev_first = first.evaluate(X, y).reset_index(drop=True)
    ev_second = second.evaluate(X, y).reset_index(drop=True)
    assert ev_first["model"].iloc[0] == first.name_
    assert ev_second["model"].iloc[0] == second.name_
    pd.testing.assert_frame_equal(
        ev_first.drop(columns="model"),
        ev_second.drop(columns="model"),
    )
    dist_first = first.predict_distribution(X)
    dist_second = second.predict_distribution(X)
    if isinstance(dist_first, lazy.distributions.CategoricalDistribution):
        np.testing.assert_array_equal(
            first.predict_proba(X), second.predict_proba(X)
        )
        np.testing.assert_array_equal(
            first.predict_log_proba(X), second.predict_log_proba(X)
        )
        np.testing.assert_array_equal(
            first.predict_set(X), second.predict_set(X)
        )
        np.testing.assert_array_equal(
            dist_first.probabilities, dist_second.probabilities
        )
        np.testing.assert_array_equal(dist_first.classes, dist_second.classes)
        assert dist_first.ordered == dist_second.ordered
        return
    np.testing.assert_array_equal(
        first.predict(X, method="median"), second.predict(X, method="median")
    )
    np.testing.assert_array_equal(
        first.predict_proba(X, grid), second.predict_proba(X, grid)
    )
    np.testing.assert_array_equal(
        first.predict_pdf(X, grid), second.predict_pdf(X, grid)
    )
    np.testing.assert_array_equal(
        first.predict_cdf(X, grid), second.predict_cdf(X, grid)
    )
    np.testing.assert_array_equal(
        first.predict_quantiles(X, [0.1, 0.5, 0.9]),
        second.predict_quantiles(X, [0.1, 0.5, 0.9]),
    )
    np.testing.assert_array_equal(
        first.predict_interval(X, 0.8), second.predict_interval(X, 0.8)
    )
    np.testing.assert_array_equal(
        first.predict_pit(X, y), second.predict_pit(X, y)
    )
    np.testing.assert_array_equal(dist_first.mean(), dist_second.mean())
    np.testing.assert_array_equal(dist_first.median(), dist_second.median())
    np.testing.assert_array_equal(
        dist_first.ppf([0.1, 0.5, 0.9]), dist_second.ppf([0.1, 0.5, 0.9])
    )


def test_direct_explicit_and_pipeline_models_agree_on_scalar_tables(
    monkeypatch,
):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    scalar, _, y_reg, y_cls = _scalar_and_mixed_tables()
    X_train, X_test = scalar.iloc[:36], scalar.iloc[36:]
    for cls, y in ((lazy.LazyModel, y_reg), (lazy.LazyClassifier, y_cls)):
        y_train, y_test = (
            y.iloc[:36] if hasattr(y, "iloc") else y[:36],
            (y.iloc[36:] if hasattr(y, "iloc") else y[36:]),
        )
        direct = cls("standin", n_estimators=2, progress=False).fit(
            X_train, y_train
        )
        explicit = lazy.LazyPipeline(
            [("model", cls("standin", n_estimators=2, progress=False))]
        ).fit(X_train, y_train)
        passthrough = lazy.make_pipeline(
            "passthrough", cls("standin", n_estimators=2, progress=False)
        ).fit(X_train, y_train)
        _assert_same_predictions(direct, explicit, X_test, y_test)
        _assert_same_predictions(direct, passthrough, X_test, y_test)

    num_train, num_test = X_train[["x0", "x1"]], X_test[["x0", "x1"]]
    scaled_pipe = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        lazy.LazyModel("standin", n_estimators=2, progress=False),
    ).fit(num_train, y_reg[:36])
    scaled_explicit = lazy.LazyPipeline(
        [
            ("standardscaler", preprocessing.StandardScaler()),
            (
                "model",
                lazy.LazyModel("standin", n_estimators=2, progress=False),
            ),
        ]
    ).fit(num_train, y_reg[:36])
    _assert_same_predictions(scaled_pipe, scaled_explicit, num_test, y_reg[36:])


def test_direct_explicit_and_pipeline_models_agree_on_mixed_tables(
    monkeypatch,
):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    _, mixed, y_reg, y_cls = _scalar_and_mixed_tables()
    X_train, X_test = mixed.iloc[:36], mixed.iloc[36:]
    for cls, y in ((lazy.LazyModel, y_reg), (lazy.LazyClassifier, y_cls)):
        y_train = y.iloc[:36] if hasattr(y, "iloc") else y[:36]
        y_test = y.iloc[36:] if hasattr(y, "iloc") else y[36:]

        def _tab():
            return lazy.Tabularizer(
                {"curve": "time_statistics"}, n_columns=2, table="keep"
            )

        made = lazy.make_pipeline(
            _tab(), cls("standin", n_estimators=2, progress=False)
        ).fit(X_train, y_train)
        explicit = lazy.LazyPipeline(
            [
                ("tabularizer", _tab()),
                ("model", cls("standin", n_estimators=2, progress=False)),
            ]
        ).fit(X_train, y_train)
        fitted_tab = _tab().fit(X_train, y_train)
        direct = cls("standin", n_estimators=2, progress=False).fit(
            fitted_tab.transform(X_train), y_train
        )
        _assert_same_predictions(made, explicit, X_test, y_test)
        _assert_same_predictions(
            direct, explicit[-1], fitted_tab.transform(X_test), y_test
        )


def test_cloned_models_and_pipelines_reproduce_predictions(monkeypatch):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    scalar, mixed, y_reg, _ = _scalar_and_mixed_tables()
    candidates = [
        (
            lazy.LazyModel("standin", n_estimators=2, progress=False),
            scalar.iloc[:36],
            scalar.iloc[36:],
        ),
        (
            lazy.make_pipeline(
                preprocessing.StandardScaler(),
                lazy.LazyModel("standin", n_estimators=2, progress=False),
            ),
            scalar[["x0", "x1"]].iloc[:36],
            scalar[["x0", "x1"]].iloc[36:],
        ),
        (
            lazy.make_pipeline(
                lazy.Tabularizer({"curve": "time_statistics"}, n_columns=2),
                lazy.LazyModel("standin", n_estimators=2, progress=False),
            ),
            mixed.iloc[:36],
            mixed.iloc[36:],
        ),
    ]
    for estimator, X_train, X_test in candidates:
        fitted = estimator.fit(X_train, y_reg[:36])
        before = fitted.predict_distribution(X_test).ppf([0.2, 0.8])
        cloned = sklearn_base.clone(fitted)
        with pytest.raises(exceptions.NotFittedError):
            cloned.predict(X_test)
        cloned.fit(X_train, y_reg[:36])
        _assert_same_predictions(fitted, cloned, X_test, y_reg[36:])
        np.testing.assert_array_equal(
            fitted.predict_distribution(X_test).ppf([0.2, 0.8]), before
        )


def test_reordered_named_queries_agree_on_models_and_pipelines(monkeypatch):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    scalar, mixed, y_reg, _ = _scalar_and_mixed_tables()
    scalar_num = scalar[["x0", "x1"]]
    estimators = [
        (
            lazy.LazyModel("standin", n_estimators=2, progress=False),
            scalar.iloc[:36],
            scalar.iloc[36:],
            ["cat", "x1", "x0"],
        ),
        (
            lazy.make_pipeline(
                preprocessing.StandardScaler(),
                lazy.LazyModel("standin", n_estimators=2, progress=False),
            ),
            scalar_num.iloc[:36],
            scalar_num.iloc[36:],
            ["x1", "x0"],
        ),
        (
            lazy.make_pipeline(
                "passthrough",
                preprocessing.StandardScaler(),
                lazy.LazyModel("standin", n_estimators=2, progress=False),
            ),
            scalar_num.iloc[:36],
            scalar_num.iloc[36:],
            ["x1", "x0"],
        ),
        (
            lazy.make_pipeline(
                lazy.Tabularizer({"curve": "time_statistics"}, n_columns=2),
                lazy.LazyModel("standin", n_estimators=2, progress=False),
            ),
            mixed.iloc[:36],
            mixed.iloc[36:],
            ["curve", "x1", "cat", "x0"],
        ),
    ]
    for estimator, X_train, X_test, reordered in estimators:
        estimator.fit(X_train, y_reg[:36])
        shuffled = X_test[reordered].copy()
        snapshot = shuffled.copy()
        np.testing.assert_array_equal(
            estimator.predict(shuffled), estimator.predict(X_test)
        )
        np.testing.assert_array_equal(
            estimator.predict_proba(shuffled, GRID),
            estimator.predict_proba(X_test, GRID),
        )
        np.testing.assert_array_equal(
            estimator.predict_distribution(shuffled).ppf([0.1, 0.5, 0.9]),
            estimator.predict_distribution(X_test).ppf([0.1, 0.5, 0.9]),
        )
        pd.testing.assert_frame_equal(shuffled, snapshot)
        renamed = X_test.rename(columns={"x0": "renamed_x0"})
        with pytest.raises(ValueError, match="feature names"):
            estimator.predict(renamed)


def test_repeated_fit_replaces_state_and_drops_prior_attributes(monkeypatch):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    scalar, mixed, y_reg, y_cls = _scalar_and_mixed_tables()
    model = lazy.LazyModel(
        "standin", class_prior="uniform", n_estimators=2, progress=False
    )
    model.fit(scalar.iloc[:36], y_cls.iloc[:36])
    assert model.task_ == "classification"
    assert "_fit_class_prior" not in vars(model)

    X_unnamed = scalar[["x0", "x1"]].iloc[:36].to_numpy()
    X_unnamed_test = scalar[["x0", "x1"]].iloc[36:].to_numpy()
    model.set_params(class_prior="context").fit(X_unnamed, y_reg[:36])
    assert "_fit_class_prior" not in vars(model)
    assert "_fit_class_prior_" not in vars(model)
    assert "feature_names_in_" not in vars(model)
    fresh = lazy.LazyModel(
        "standin", class_prior="context", n_estimators=2, progress=False
    ).fit(X_unnamed, y_reg[:36])
    _assert_same_predictions(model, fresh, X_unnamed_test, y_reg[36:])

    pipe = lazy.make_pipeline(
        lazy.Tabularizer({"curve": "time_statistics"}, n_columns=2),
        lazy.LazyModel("standin", n_estimators=2, progress=False),
    )
    pipe.fit(mixed.iloc[:36], y_cls.iloc[:36])
    mixed_next = mixed.assign(extra=np.arange(len(mixed), dtype=float)).drop(
        columns="cat"
    )
    pipe.fit(mixed_next.iloc[:36], y_reg[:36])
    fresh_pipe = sklearn_base.clone(pipe).fit(mixed_next.iloc[:36], y_reg[:36])
    _assert_same_predictions(pipe, fresh_pipe, mixed_next.iloc[36:], y_reg[36:])


def _failing_step_factory(fail_on_call=1):
    """Returns a step whose ``fit`` fails on the requested call count."""

    class _FailOnCall(
        sklearn_base.TransformerMixin, sklearn_base.BaseEstimator
    ):
        def __init__(self, fail_on=fail_on_call):
            self.fail_on = fail_on

        def fit(self, X, y=None):
            del X, y
            self.calls_ = getattr(self, "calls_", 0) + 1
            if self.calls_ == self.fail_on:
                raise RuntimeError("step exploded")
            return self

        def transform(self, X):
            return X

    return _FailOnCall()


def test_failed_refit_leaves_scalar_and_mixed_pipelines_unfitted(
    monkeypatch,
):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    scalar, mixed, y_reg, _ = _scalar_and_mixed_tables()
    X_num = scalar[["x0", "x1"]]
    pipe = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        _failing_step_factory(fail_on_call=2),
        lazy.LazyModel("standin", n_estimators=2, progress=False),
    ).fit(X_num.iloc[:36], y_reg[:36])
    with pytest.raises(RuntimeError, match="step exploded"):
        pipe.fit(X_num.iloc[:24] * 3.0, y_reg[:24] + 10.0)
    with pytest.raises(exceptions.NotFittedError):
        pipe.predict(X_num.iloc[36:])
    with pytest.raises(exceptions.NotFittedError):
        pipe[0].transform(X_num.iloc[36:])

    # Target failure at the final model after earlier steps refit leaves all
    # steps unfitted instead of mixing old and new state.
    mixed_pipe = lazy.make_pipeline(
        lazy.Tabularizer({"curve": "time_statistics"}, n_columns=2),
        lazy.LazyModel("standin", n_estimators=2, progress=False),
    ).fit(mixed.iloc[:36], y_reg[:36])
    with pytest.raises(ValueError, match="non-finite"):
        mixed_pipe.fit(mixed.iloc[:24], np.full(24, np.nan))
    with pytest.raises(exceptions.NotFittedError):
        mixed_pipe.predict(mixed.iloc[36:])
    with pytest.raises(exceptions.NotFittedError):
        mixed_pipe[0].transform(mixed.iloc[36:])

    fresh_mixed = sklearn_base.clone(mixed_pipe).fit(
        mixed.iloc[:36], y_reg[:36]
    )
    fresh_mixed[0].set_params(columns={"missing_col": "time_statistics"})
    with pytest.raises(ValueError, match="names 'missing_col'"):
        fresh_mixed.fit(mixed.iloc[:24], y_reg[:24])
    with pytest.raises(exceptions.NotFittedError):
        fresh_mixed.predict(mixed.iloc[36:])


def test_failed_refit_resets_composite_and_adaptive_pipelines(monkeypatch):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    scalar, mixed, y_reg, _ = _scalar_and_mixed_tables()
    X_num = scalar[["x0", "x1"]]
    composites = [
        sklearn_pipeline.FeatureUnion(
            [
                ("scale", preprocessing.StandardScaler()),
                ("minmax", preprocessing.MinMaxScaler()),
            ]
        ),
        compose.ColumnTransformer(
            [("scale", preprocessing.StandardScaler(), ["x0", "x1"])]
        ),
        lazy.make_pipeline(
            preprocessing.StandardScaler(), preprocessing.MinMaxScaler()
        ),
    ]
    for step in composites:
        pipe = lazy.make_pipeline(
            step, lazy.LazyModel("standin", n_estimators=2, progress=False)
        ).fit(X_num.iloc[:36], y_reg[:36])
        with pytest.raises(ValueError, match="non-finite"):
            pipe.fit(X_num.iloc[:24] * 100.0 + 7.0, np.full(24, np.nan))
        with pytest.raises(exceptions.NotFittedError):
            pipe.predict(X_num.iloc[36:])
        with pytest.raises(exceptions.NotFittedError):
            pipe[0].transform(X_num.iloc[36:])

    # Adaptive pipeline also becomes clearly unfitted on failed _fit_through.
    pytest.importorskip("torch")
    fakes.install("tabpfn", monkeypatch)
    img_frame = mixed.assign(
        curve=[c[:8].reshape(1, 1, 8) for c in mixed["curve"]]
    )
    adaptive = _adaptive_corr_pipe(_tabpfn_regressor("regression")).fit(
        img_frame.iloc[:36], y_reg[:36]
    )
    adaptive[1].set_params(transforms=("power",))
    with pytest.raises(ValueError, match="an adaptive reducer"):
        adaptive.fit(img_frame.iloc[:24], y_reg[:24])
    with pytest.raises(exceptions.NotFittedError):
        adaptive.predict(img_frame.iloc[36:])


def test_failed_refit_clears_lazy_model_and_keeps_legacy_prior_fallback(
    monkeypatch,
):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    scalar, _, _, y_cls = _scalar_and_mixed_tables()
    clf = lazy.LazyModel(
        "standin", class_prior="uniform", n_estimators=2, progress=False
    ).fit(scalar.iloc[:36], y_cls.iloc[:36])
    prior = clf.provenance_["class_prior"]
    assert prior == "uniform"

    # Legacy pickles storing `_fit_class_prior` (without trailing underscore)
    # still report fit-time prior even if `class_prior` param is changed.
    saved = clf.__dict__.copy()
    saved["_fit_class_prior"] = saved.pop("_fit_class_prior_")
    legacy = sklearn_base.clone(clf)
    legacy.__dict__.update(saved)
    legacy.set_params(class_prior="context")
    assert legacy.provenance_["class_prior"] == "uniform"

    with pytest.raises(ValueError, match="non-finite"):
        clf.fit(scalar.iloc[:36], np.full(36, np.nan))
    assert not [name for name in vars(clf) if name.endswith("_")]
    with pytest.raises(exceptions.NotFittedError):
        clf.predict(scalar.iloc[36:])


def test_two_interleaved_estimators_keep_independent_states(monkeypatch):
    fakes.install("tabpfn", monkeypatch)
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    scalar, mixed, y_reg, y_cls = _scalar_and_mixed_tables()
    settings = {
        **fakes.settings("tabpfn"),
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
    }
    first_model = lazy.LazyModel("tabpfn", **settings).fit(
        scalar.iloc[:32], y_reg[:32]
    )
    first_pred = first_model.predict(scalar.iloc[32:])
    first_dist = first_model.predict_distribution(scalar.iloc[32:]).ppf(
        [0.16, 0.5, 0.84]
    )

    second_x = scalar[["x0", "x1"]]
    second_model = lazy.LazyModel("tabpfn", **settings).fit(
        second_x.iloc[:28], y_reg[:28] * 2.0 + 3.0
    )
    second_pred = second_model.predict(second_x.iloc[28:])

    # Interleave predictions and a refit of the second estimator, comparing
    # predictions of both estimators directly.
    np.testing.assert_array_equal(
        first_model.predict(scalar.iloc[32:]), first_pred
    )
    np.testing.assert_array_equal(
        second_model.predict(second_x.iloc[28:]), second_pred
    )
    second_refit = lazy.LazyModel("tabpfn", **settings).fit(
        scalar.iloc[:20], y_reg[:20] - 1.0
    )
    second_refit_pred = second_refit.predict(scalar.iloc[20:])
    second_model.fit(scalar.iloc[:20], y_reg[:20] - 1.0)
    np.testing.assert_array_equal(
        second_model.predict(scalar.iloc[20:]), second_refit_pred
    )
    np.testing.assert_array_equal(
        first_model.predict(scalar.iloc[32:]), first_pred
    )
    np.testing.assert_array_equal(
        first_model.predict_distribution(scalar.iloc[32:]).ppf(
            [0.16, 0.5, 0.84]
        ),
        first_dist,
    )

    # Interleave two mixed Tabularizer pipelines on different schemas.
    pipe_a = lazy.make_pipeline(
        lazy.Tabularizer({"curve": "time_statistics"}, n_columns=2),
        lazy.LazyModel("standin", n_estimators=2, progress=False),
    ).fit(mixed.iloc[:32], y_reg[:32])
    pipe_a_dist = pipe_a.predict_distribution(mixed.iloc[32:]).ppf([0.2, 0.8])
    pipe_a_proba = pipe_a.predict_proba(mixed.iloc[32:], GRID)

    mixed_b = mixed.rename(columns={"curve": "series", "x0": "z0"}).drop(
        columns="cat"
    )
    pipe_b = lazy.make_pipeline(
        lazy.Tabularizer(
            {"series": lazy.time.PowerSpectrum(n_octaves=3)}, n_columns=2
        ),
        lazy.LazyClassifier("standin", n_estimators=2, progress=False),
    ).fit(mixed_b.iloc[:30], y_cls.iloc[:30])
    pipe_b_proba = pipe_b.predict_proba(mixed_b.iloc[30:])

    np.testing.assert_array_equal(
        pipe_a.predict_distribution(mixed.iloc[32:]).ppf([0.2, 0.8]),
        pipe_a_dist,
    )
    np.testing.assert_array_equal(
        pipe_a.predict_proba(mixed.iloc[32:], GRID), pipe_a_proba
    )
    np.testing.assert_array_equal(
        pipe_b.predict_proba(mixed_b.iloc[30:]), pipe_b_proba
    )
    restored = pickle.loads(pickle.dumps(pipe_a))
    _assert_same_predictions(pipe_a, restored, mixed.iloc[32:], y_reg[32:])


def _image_mixed_tables(n_rows=48):
    """Scalar + unambiguous (H, W, C) image table with regression/class y."""
    rng = np.random.default_rng(17)
    x0 = rng.normal(size=n_rows)
    x1 = rng.integers(0, 10, size=n_rows)
    cat = pd.Categorical(rng.choice(["a", "b", "c"], size=n_rows))
    images = [
        rng.uniform(0.0, 1.0, size=(6, 6, 3)).astype(np.float32)
        for _ in range(n_rows)
    ]
    frame = pd.DataFrame({"x0": x0, "x1": x1, "cat": cat, "cutout": images})
    y_reg = 2.0 * x0 - 0.3 * x1 + rng.normal(0.0, 0.1, size=n_rows)
    y_cls = pd.Series(
        np.where(y_reg > np.median(y_reg), "high", "low"), dtype="object"
    )
    return frame, y_reg, y_cls


def _scalar_rich_table(n_rows=48):
    """Scalar-only table spanning numeric, bool, categorical, and time."""
    rng = np.random.default_rng(23)
    x0 = rng.normal(size=n_rows)
    x1 = rng.integers(-5, 5, size=n_rows)
    flag = rng.choice([False, True], size=n_rows)
    cat = pd.Categorical(rng.choice(["r", "g", "b"], size=n_rows))
    ordered = pd.Categorical(
        rng.choice(["lo", "mid", "hi"], size=n_rows),
        categories=["lo", "mid", "hi"],
        ordered=True,
    )
    when = pd.date_range("2025-01-01", periods=n_rows, freq="D")
    span = pd.to_timedelta(np.arange(n_rows), unit="h")
    frame = pd.DataFrame(
        {
            "x0": x0,
            "x1": x1,
            "flag": flag,
            "cat": cat,
            "ordered": ordered,
            "when": when,
            "span": span,
        }
    )
    y_reg = 1.5 * x0 + 0.2 * x1 + rng.normal(0.0, 0.1, size=n_rows)
    y_cls = pd.Series(
        np.where(y_reg > np.median(y_reg), "pos", "neg"), dtype="object"
    )
    return frame, y_reg, y_cls


def test_scalar_tables_go_straight_to_the_backend(monkeypatch):
    fakes.install("limix", monkeypatch)
    settings = {
        **fakes.settings("limix"),
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
    }
    scalar, y_reg, y_cls = _scalar_rich_table()
    rng = np.random.default_rng(31)
    unnamed = rng.normal(size=(48, 3))

    for X_all in (scalar, unnamed):
        X_train, X_test = X_all[:36], X_all[36:]
        auto_reg = lazy.LazyModel("limix", **settings).fit(X_train, y_reg[:36])
        concrete_reg = limix.LimiXBarDistribution(**settings).fit(
            X_train, y_reg[:36]
        )
        assert "pipeline_" not in vars(auto_reg)
        assert "tabularizer_" not in vars(auto_reg)
        with pytest.raises(AttributeError):
            _ = auto_reg.schema_
        assert (
            auto_reg.predict(X_test).tobytes()
            == concrete_reg.predict(X_test).tobytes()
        )
        assert (
            auto_reg.predict_proba(X_test, GRID).tobytes()
            == concrete_reg.predict_proba(X_test, GRID).tobytes()
        )
        assert (
            auto_reg.predict_distribution(X_test).ppf([0.1, 0.5, 0.9]).tobytes()
            == concrete_reg.predict_distribution(X_test)
            .ppf([0.1, 0.5, 0.9])
            .tobytes()
        )
        assert (
            auto_reg.grid_.centers.tobytes()
            == concrete_reg.grid_.centers.tobytes()
        )
        assert (
            auto_reg.grid_.edges.tobytes() == concrete_reg.grid_.edges.tobytes()
        )
        assert auto_reg.provenance_ == concrete_reg.provenance_

        auto_cls = lazy.LazyClassifier("limix", **settings).fit(
            X_train, y_cls[:36]
        )
        concrete_cls = limix.LimiXBarDistribution(
            task="classification", **settings
        ).fit(X_train, y_cls[:36])
        assert "pipeline_" not in vars(auto_cls)
        assert "tabularizer_" not in vars(auto_cls)
        with pytest.raises(AttributeError):
            _ = auto_cls.schema_
        assert (
            auto_cls.predict_proba(X_test).tobytes()
            == concrete_cls.predict_proba(X_test).tobytes()
        )
        assert (
            auto_cls.predict_log_proba(X_test).tobytes()
            == concrete_cls.predict_log_proba(X_test).tobytes()
        )
        assert (
            auto_cls.predict_set(X_test).tobytes()
            == concrete_cls.predict_set(X_test).tobytes()
        )
        assert np.array_equal(
            auto_cls.predict(X_test), concrete_cls.predict(X_test)
        )
        assert np.array_equal(auto_cls.classes_, concrete_cls.classes_)
        assert auto_cls.provenance_ == concrete_cls.provenance_


def test_automatic_regression_matches_an_explicit_pipeline(monkeypatch):
    fakes.install("limix", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "image_statistics"
    )
    settings = {
        **fakes.settings("limix"),
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
    }
    mixed, y_reg, _ = _image_mixed_tables()
    X_train, X_test = mixed.iloc[:36], mixed.iloc[36:]
    y_train, y_test = y_reg[:36], y_reg[36:]

    with pytest.warns(lazy.LazyWarning, match="cutout"):
        auto = lazy.LazyModel("limix", **settings).fit(X_train, y_train)
    with pytest.warns(lazy.LazyWarning, match="cutout"):
        explicit = lazy.make_pipeline(
            lazy.Tabularizer(), lazy.LazyModel("limix", **settings)
        ).fit(X_train, y_train)

    assert "pipeline_" in vars(auto)
    assert "tabularizer_" in vars(auto)
    assert auto.schema_ == explicit[0].schema_
    assert auto.pipeline_.provenance_ == explicit.provenance_
    assert auto.provenance_["steps"] == ["tabularizer"]
    flat_prov = {k: v for k, v in auto.provenance_.items() if k != "steps"}
    assert flat_prov == explicit[-1].provenance_
    assert auto.member_groups_ == explicit[-1].member_groups_
    _assert_same_predictions(auto, explicit, X_test, y_test)


def test_automatic_classification_matches_an_explicit_pipeline(monkeypatch):
    fakes.install("limix", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "image_statistics"
    )
    settings = {
        **fakes.settings("limix"),
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
        "class_prior": "uniform",
    }
    mixed, _, y_cls = _image_mixed_tables()
    X_train, X_test = mixed.iloc[:36], mixed.iloc[36:]
    y_train, y_test = y_cls.iloc[:36], y_cls.iloc[36:]

    with pytest.warns(lazy.LazyWarning, match="cutout"):
        auto = lazy.LazyClassifier("limix", **settings).fit(X_train, y_train)
    with pytest.warns(lazy.LazyWarning, match="cutout"):
        explicit = lazy.make_pipeline(
            lazy.Tabularizer(), lazy.LazyClassifier("limix", **settings)
        ).fit(X_train, y_train)

    assert auto.schema_ == explicit[0].schema_
    assert np.array_equal(auto.classes_, explicit[-1].classes_)
    assert auto.provenance_["steps"] == ["tabularizer"]
    assert auto.provenance_["class_prior"] == "uniform"
    _assert_same_predictions(auto, explicit, X_test, y_test)


def _prose_notes(n_rows=48):
    """Unique multi-word prose strings that infer as ``'text'``."""
    return [
        f"Unique descriptive astronomical note number {i} with several words"
        for i in range(n_rows)
    ]


def test_prose_text_routes_automatically_with_one_warning(
    monkeypatch,
):
    fakes.install("limix", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "image_statistics"
    )
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "text", "text_hashing"
    )
    settings = {
        **fakes.settings("limix"),
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
    }
    mixed, y_reg, y_cls = _image_mixed_tables()
    prose = _prose_notes(len(mixed))
    text_only = mixed.drop(columns=["cutout"]).assign(notes=prose)
    X_train, X_test = text_only.iloc[:36], text_only.iloc[36:]

    # Classical text encoder emits one routing warning (no "download") and no
    # duplicate "inferred item columns" warning from Tabularizer.
    with pytest.warns(lazy.LazyWarning) as caught:
        auto_reg = lazy.LazyModel("limix", **settings).fit(X_train, y_reg[:36])
    msgs = [str(item.message) for item in caught]
    routing = [m for m in msgs if "auto-routing" in m]
    assert len(routing) == 1
    assert not any("inferred item columns" in m for m in msgs)
    msg = routing[0]
    assert "notes" in msg
    assert "text_hashing" in msg
    assert "download" not in msg
    assert "category" in msg
    assert "Tabularizer" in msg
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        explicit_reg = lazy.make_pipeline(
            lazy.Tabularizer(), lazy.LazyModel("limix", **settings)
        ).fit(X_train, y_reg[:36])
    assert auto_reg.schema_ == explicit_reg[0].schema_
    assert auto_reg.pipeline_.provenance_ == explicit_reg.provenance_
    _assert_same_predictions(auto_reg, explicit_reg, X_test, y_reg[36:])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        auto_cls = lazy.LazyClassifier("limix", **settings).fit(
            X_train, y_cls.iloc[:36]
        )
        explicit_cls = lazy.make_pipeline(
            lazy.Tabularizer(), lazy.LazyClassifier("limix", **settings)
        ).fit(X_train, y_cls.iloc[:36])
    assert auto_cls.schema_ == explicit_cls[0].schema_
    assert auto_cls.pipeline_.provenance_ == explicit_cls.provenance_
    _assert_same_predictions(auto_cls, explicit_cls, X_test, y_cls.iloc[36:])

    img_and_text = mixed.assign(notes=prose)
    with pytest.warns(lazy.LazyWarning) as mixed_caught:
        auto_both = lazy.LazyModel("limix", **settings).fit(
            img_and_text.iloc[:36], y_reg[:36]
        )
    mixed_msgs = [str(item.message) for item in mixed_caught]
    assert any("auto-routing" in m and "notes" in m for m in mixed_msgs)
    assert any(
        "inferred item columns" in m and "cutout" in m and "notes" not in m
        for m in mixed_msgs
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        explicit_both = lazy.make_pipeline(
            lazy.Tabularizer(), lazy.LazyModel("limix", **settings)
        ).fit(img_and_text.iloc[:36], y_reg[:36])
    assert auto_both.schema_["cutout"].role == "image"
    assert auto_both.schema_["notes"].role == "text"
    _assert_same_predictions(
        auto_both, explicit_both, img_and_text.iloc[36:], y_reg[36:]
    )


def test_pretrained_text_warning_names_network_and_download(monkeypatch):
    fakes.install("limix", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "text", "text_pretrained"
    )
    monkeypatch.setattr(lazy.text.Pretrained, "_import", lambda _self: None)
    monkeypatch.setattr(
        lazy.text.Pretrained,
        "_identity_head",
        lambda _self: ("text_pretrained", "fake-version"),
    )

    def _offline_load(_self, _path, _device):
        raise OSError("offline: checkpoint weights absent")

    monkeypatch.setattr(lazy.text.Pretrained, "_load", _offline_load)
    mixed, y_reg, _ = _image_mixed_tables()
    text_only = mixed.drop(columns=["cutout"]).assign(
        notes=_prose_notes(len(mixed))
    )
    model = lazy.LazyModel("limix", **fakes.settings("limix"))
    with pytest.warns(lazy.LazyWarning) as caught, pytest.raises(OSError):
        model.fit(text_only.iloc[:36], y_reg[:36])
    assert len(caught) == 1
    msg = str(caught[0].message)
    assert "notes" in msg
    assert "text_pretrained" in msg
    assert "e5-small-v2" in msg
    assert "download" in msg
    assert "category" in msg
    assert "Tabularizer" in msg
    assert not [name for name in vars(model) if name.endswith("_")]


def test_prose_text_stays_categorical_without_the_encoders_extra(
    monkeypatch,
):
    fakes.install("limix", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "image_statistics"
    )
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "text", "text_pretrained"
    )

    def _missing_extra(_self):
        raise ImportError(
            "lazy.text.Pretrained needs the transformers backend:"
            " pip install 'lazy-tfm[encoders]'"
        )

    monkeypatch.setattr(lazy.text.Pretrained, "_import", _missing_extra)
    settings = {
        **fakes.settings("limix"),
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
    }
    mixed, y_reg, _ = _image_mixed_tables()
    prose = _prose_notes(len(mixed))
    text_only = mixed.drop(columns=["cutout"]).assign(notes=prose)
    X_train = text_only.iloc[:36].copy()
    snapshot = X_train.copy()
    X_test = text_only.iloc[36:].copy()
    X_test.iloc[0, X_test.columns.get_loc("notes")] = (
        "Completely unseen prose description not present in fit"
    )

    with pytest.warns(lazy.LazyWarning) as caught:
        auto = lazy.LazyModel("limix", **settings).fit(X_train, y_reg[:36])
    pd.testing.assert_frame_equal(X_train, snapshot)
    assert any(
        "notes" in str(item.message)
        and "lazy-tfm[encoders]" in str(item.message)
        for item in caught
    )
    assert "pipeline_" not in vars(auto)
    assert "tabularizer_" not in vars(auto)
    notes_pos = list(X_train.columns).index("notes")
    assert bool(auto.is_categorical_[notes_pos])

    cat_train = X_train.assign(notes=pd.Categorical(X_train["notes"]))
    direct = lazy.LazyModel("limix", **settings).fit(cat_train, y_reg[:36])
    assert auto.predict(X_test).tobytes() == direct.predict(X_test).tobytes()
    assert (
        auto.predict_proba(X_test, GRID).tobytes()
        == direct.predict_proba(X_test, GRID).tobytes()
    )

    # Mixed image (available) + text (missing extra) encodes image and keeps
    # text categorical without mutating caller input.
    img_and_text = mixed.assign(notes=prose)
    with pytest.warns(lazy.LazyWarning) as mixed_caught:
        auto_mixed = lazy.LazyModel("limix", **settings).fit(
            img_and_text.iloc[:36], y_reg[:36]
        )
    assert any(
        "notes" in str(item.message)
        and "lazy-tfm[encoders]" in str(item.message)
        for item in mixed_caught
    )
    assert "pipeline_" in vars(auto_mixed)
    assert auto_mixed.schema_["cutout"].role == "image"
    assert auto_mixed.schema_["notes"].role == "categorical"
    assert auto_mixed.schema_["notes"].encoder is None
    assert auto_mixed.predict(img_and_text.iloc[36:]).shape == (12,)


def test_inferred_images_without_the_encoders_extra_raise_with_install_hint(
    monkeypatch,
):
    fakes.install("limix", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "image_pretrained"
    )

    def _missing_extra(_self):
        raise ImportError(
            "lazy.image.Pretrained needs the transformers backend:"
            " pip install 'lazy-tfm[encoders]'"
        )

    monkeypatch.setattr(lazy.image.Pretrained, "_import", _missing_extra)
    settings = {
        **fakes.settings("limix"),
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
    }
    mixed, y_reg, _ = _image_mixed_tables()
    model = lazy.LazyModel("limix", **settings)
    with pytest.raises(ImportError, match=r"cutout.*lazy-tfm\[encoders\]"):
        model.fit(mixed.iloc[:36], y_reg[:36])
    assert not [name for name in vars(model) if name.endswith("_")]


def test_category_dtype_opts_out_of_automatic_text_routing(
    monkeypatch,
):
    fakes.install("limix", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "text", "text_pretrained"
    )

    def _exploding_import(_self):
        raise AssertionError("text_pretrained should not be checked")

    monkeypatch.setattr(lazy.text.Pretrained, "_import", _exploding_import)
    settings = {
        **fakes.settings("limix"),
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
    }
    mixed, y_reg, _ = _image_mixed_tables()
    prose = _prose_notes(len(mixed))
    cat_df = mixed.drop(columns=["cutout"]).assign(notes=pd.Categorical(prose))
    X_train, X_test = cat_df.iloc[:36], cat_df.iloc[36:]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        auto = lazy.LazyModel("limix", **settings).fit(X_train, y_reg[:36])
    assert not [
        item for item in caught if issubclass(item.category, lazy.LazyWarning)
    ]
    assert "pipeline_" not in vars(auto)
    assert "tabularizer_" not in vars(auto)
    concrete = limix.LimiXBarDistribution(**settings).fit(X_train, y_reg[:36])
    assert auto.predict(X_test).tobytes() == concrete.predict(X_test).tobytes()
    assert (
        auto.predict_proba(X_test, GRID).tobytes()
        == concrete.predict_proba(X_test, GRID).tobytes()
    )

    text_df = mixed.drop(columns=["cutout"]).assign(notes=prose)
    pipe = lazy.make_pipeline(
        lazy.Tabularizer({"notes": "text_hashing"}),
        lazy.LazyModel("limix", **settings),
    ).fit(text_df.iloc[:36], y_reg[:36])
    assert pipe.predict(text_df.iloc[36:]).shape == (12,)


@pytest.mark.parametrize("with_extra", [False, True])
def test_tabularizer_categorical_declaration_opts_out_of_text_routing(
    monkeypatch, with_extra
):
    fakes.install("limix", monkeypatch)
    if with_extra:
        monkeypatch.setitem(
            encoders.registry.DEFAULT_ENCODERS, "text", "text_hashing"
        )
    else:
        monkeypatch.setitem(
            encoders.registry.DEFAULT_ENCODERS, "text", "text_pretrained"
        )

        def _missing(_self):
            raise ImportError("pip install 'lazy-tfm[encoders]'")

        monkeypatch.setattr(lazy.text.Pretrained, "_import", _missing)
    settings = {
        **fakes.settings("limix"),
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
    }
    mixed, y_reg, _ = _image_mixed_tables()
    prose = _prose_notes(len(mixed))
    text_df = mixed.drop(columns=["cutout"]).assign(notes=prose)
    X_train, X_test = text_df.iloc[:36].copy(), text_df.iloc[36:].copy()
    X_test.iloc[0, X_test.columns.get_loc("notes")] = "Unseen query description"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe = lazy.make_pipeline(
            lazy.Tabularizer({"notes": "categorical"}),
            lazy.LazyModel("limix", **settings),
        ).fit(X_train, y_reg[:36])
        transformed = pipe[0].transform(X_train)
        assert isinstance(
            transformed["remainder__notes"].dtype, pd.CategoricalDtype
        )
    lazy_warnings = [
        str(item.message)
        for item in caught
        if issubclass(item.category, lazy.LazyWarning)
    ]
    assert not any(
        "auto-routing" in msg or "stay categorical" in msg
        for msg in lazy_warnings
    )
    assert "pipeline_" not in vars(pipe[-1])
    assert pipe.predict(X_test).shape == (12,)


@pytest.mark.parametrize(
    "spec",
    [
        ["notes"],
        [4],
        np.array([False, False, False, False, True]),
        np.array([4]),
    ],
)
def test_categorical_features_routes_through_automatic_tabularizer(
    monkeypatch, spec
):
    fakes.install("limix", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "image_statistics"
    )
    mixed, y_reg, _ = _image_mixed_tables()
    prose = _prose_notes(len(mixed))
    frame = mixed.drop(columns=["cat"]).assign(
        flag=np.arange(len(mixed)) % 2 == 0, notes=prose
    )
    # Reorder so "notes" is at position 4.
    frame = frame[["x0", "x1", "flag", "cutout", "notes"]]
    X_train, X_test = frame.iloc[:36].copy(), frame.iloc[36:].copy()
    X_test.iloc[0, X_test.columns.get_loc("notes")] = "Unseen query note"
    settings = {
        **fakes.settings("limix"),
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
        "categorical_features": spec,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        model = lazy.LazyModel("limix", **settings).fit(X_train, y_reg[:36])
    assert model.schema_["cutout"].role == "image"
    assert model.schema_["notes"].role == "categorical"
    assert model.schema_["notes"].encoder is None
    assert model.is_categorical_.tolist() == [False, False, False, False, True]
    assert model.categories_[4] is not None
    assert model.estimator_.is_categorical_.tolist()[-1] is True
    assert model.predict(X_test).shape == (12,)


def test_low_cardinality_strings_become_categorical_with_a_warning(monkeypatch):
    fakes.install("limix", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "image_statistics"
    )
    mixed, y_reg, _ = _image_mixed_tables()
    colors = np.array(["red", "green", "blue"])[np.arange(len(mixed)) % 3]
    scalar_str = mixed.drop(columns=["cutout"]).assign(
        color=pd.Series(colors, dtype=object)
    )
    snapshot = scalar_str.iloc[:36].copy()
    X_test = scalar_str.iloc[36:].copy()
    X_test.iloc[0, X_test.columns.get_loc("color")] = "purple"
    settings = {
        **fakes.settings("limix"),
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
    }
    with pytest.warns(lazy.LazyWarning, match="color"):
        model = lazy.LazyModel("limix", **settings).fit(
            scalar_str.iloc[:36], y_reg[:36]
        )
    pd.testing.assert_frame_equal(scalar_str.iloc[:36], snapshot)
    assert "pipeline_" not in vars(model)
    assert bool(model.is_categorical_[list(scalar_str.columns).index("color")])
    assert model.predict(X_test).shape == (12,)

    img_str = mixed.assign(color=pd.Series(colors, dtype=object))
    with pytest.warns(lazy.LazyWarning, match="color"):
        model_img = lazy.LazyModel("limix", **settings).fit(
            img_str.iloc[:36], y_reg[:36]
        )
    assert "pipeline_" in vars(model_img)
    assert model_img.schema_["color"].role == "categorical"
    assert model_img.schema_["color"].encoder is None
    assert model_img.predict(img_str.iloc[36:]).shape == (12,)


def _auto_limix_fit(monkeypatch):
    fakes.install("limix", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "image_statistics"
    )
    settings = {
        **fakes.settings("limix"),
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
    }
    mixed, y_reg, _ = _image_mixed_tables()
    X_train, X_test = mixed.iloc[:36], mixed.iloc[36:]
    y_train, y_test = y_reg[:36], y_reg[36:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        auto = lazy.LazyModel("limix", **settings).fit(X_train, y_train)
    return auto, mixed, X_train, X_test, y_reg, y_train, y_test, settings


def test_reordered_named_queries_match_original_order(monkeypatch):
    auto, _, _, X_test, _, _, y_test, _ = _auto_limix_fit(monkeypatch)
    reordered = X_test[["cutout", "cat", "x1", "x0"]].copy()
    snapshot = reordered.copy()
    np.testing.assert_array_equal(auto.predict(reordered), auto.predict(X_test))
    np.testing.assert_array_equal(
        auto.predict_proba(reordered, GRID), auto.predict_proba(X_test, GRID)
    )
    pd.testing.assert_frame_equal(reordered, snapshot)


def test_automatic_fit_exposes_raw_categorical_attributes_and_pickles(
    monkeypatch,
):
    auto, _, X_train, X_test, _, _, y_test, _ = _auto_limix_fit(monkeypatch)
    cat_pos = list(X_train.columns).index("cat")
    assert auto.is_categorical_.tolist() == [
        i == cat_pos for i in range(X_train.shape[1])
    ]
    assert auto.categories_[cat_pos] is not None
    assert all(
        auto.categories_[i] is None
        for i in range(X_train.shape[1])
        if i != cat_pos
    )
    cloned = sklearn_base.clone(auto)
    assert "pipeline_" not in vars(cloned)
    assert "tabularizer_" not in vars(cloned)
    with pytest.raises(exceptions.NotFittedError):
        cloned.predict(X_test)
    restored = pickle.loads(pickle.dumps(auto))
    assert restored.schema_ == auto.schema_
    np.testing.assert_array_equal(
        restored.is_categorical_, auto.is_categorical_
    )
    _assert_same_predictions(auto, restored, X_test, y_test)


def test_interleaved_automatic_models_keep_independent_states(monkeypatch):
    auto, mixed, _, X_test, y_reg, _, _, settings = _auto_limix_fit(monkeypatch)
    mixed_b = mixed.assign(extra=np.arange(len(mixed), dtype=float)).drop(
        columns=["cat"]
    )
    pred_a = auto.predict(X_test)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        other = lazy.LazyModel("limix", **settings).fit(
            mixed_b.iloc[:32], y_reg[:32] * 3.0
        )
    pred_b = other.predict(mixed_b.iloc[32:])
    np.testing.assert_array_equal(auto.predict(X_test), pred_a)
    np.testing.assert_array_equal(other.predict(mixed_b.iloc[32:]), pred_b)


def test_repeated_fit_switches_between_mixed_and_scalar_paths(monkeypatch):
    auto, mixed, X_train, _, _, y_train, _, _ = _auto_limix_fit(monkeypatch)
    scalar = mixed.drop(columns=["cutout"])
    auto.fit(scalar.iloc[:36], y_train)
    assert "pipeline_" not in vars(auto)
    assert "tabularizer_" not in vars(auto)
    with pytest.raises(AttributeError):
        _ = auto.schema_
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        auto.fit(X_train, y_train)
    assert "pipeline_" in vars(auto)
    assert auto.schema_["cutout"].role == "image"


def test_a_failed_automatic_fit_leaves_the_model_unfitted(monkeypatch):
    auto, _, X_train, X_test, _, _, _, _ = _auto_limix_fit(monkeypatch)
    with (
        warnings.catch_warnings(),
        pytest.raises(ValueError, match="non-finite"),
    ):
        warnings.simplefilter("ignore", lazy.LazyWarning)
        auto.fit(X_train, np.full(len(X_train), np.nan))
    assert not [name for name in vars(auto) if name.endswith("_")]
    with pytest.raises(exceptions.NotFittedError):
        auto.predict(X_test)


def test_backend_validation_runs_before_building_inferred_encoders(monkeypatch):
    mixed, y_reg, _ = _image_mixed_tables()
    X_train, y_train = mixed.iloc[:36], y_reg[:36]

    class _ExplodingEncoder:
        def __init__(self):
            raise AssertionError("image encoder should not have been built")

    monkeypatch.setitem(
        encoders.registry.ENCODERS, "exploding_image", _ExplodingEncoder
    )
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "exploding_image"
    )
    with pytest.raises(lazy.UnknownNameError):
        lazy.LazyModel("not_a_backend").fit(X_train, y_train)
    with pytest.raises(TypeError):
        lazy.LazyModel("limix", not_a_param=1).fit(X_train, y_train)
    with pytest.raises(ValueError, match="classification"):
        lazy.LazyClassifier("limix", task="regression").fit(X_train, y_train)
    with pytest.raises(ValueError, match="task must be one of"):
        lazy.LazyModel("limix", task="bogus").fit(X_train, y_train)


def test_path_strings_are_never_opened_as_images(monkeypatch):
    fakes.install("limix", monkeypatch)
    mixed, y_reg, _ = _image_mixed_tables()
    paths = mixed.drop(columns=["cutout"]).assign(
        file=[f"/nonexistent/img_{i}.png" for i in range(len(mixed))]
    )
    with pytest.warns(lazy.LazyWarning, match="file"):
        model = lazy.LazyModel("limix", **fakes.settings("limix")).fit(
            paths.iloc[:36], y_reg[:36]
        )
    assert "pipeline_" not in vars(model)
    assert bool(model.is_categorical_[list(paths.columns).index("file")])


def test_automatic_interp_matches_an_explicit_pipeline(monkeypatch):
    pytest.importorskip("torch")
    fakes.install("tabpfn", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "image_statistics"
    )
    mixed, y_reg, _ = _image_mixed_tables(n_rows=32)
    X_train, X_test = mixed.iloc[:24], mixed.iloc[24:]
    y_train, y_test = y_reg[:24], y_reg[24:]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        auto = _tabpfn_regressor("regression").fit(X_train, y_train)
        explicit = lazy.make_pipeline(
            lazy.Tabularizer(), _tabpfn_regressor("regression")
        ).fit(X_train, y_train)

    assert interp.stages(auto) == interp.stages(explicit)
    assert interp.groups_by(auto, X_test, by="encoder") == interp.groups_by(
        explicit, X_test, by="encoder"
    )
    # Gradients require numeric tabular columns alongside inferred images.
    num_mixed = mixed.drop(columns=["cat"])
    num_train, num_test = num_mixed.iloc[:24], num_mixed.iloc[24:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        auto_num = _tabpfn_regressor("regression").fit(num_train, y_train)
        explicit_num = lazy.make_pipeline(
            lazy.Tabularizer(), _tabpfn_regressor("regression")
        ).fit(num_train, y_train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        grad_auto = interp.explain(
            auto_num,
            num_test,
            y_test,
            num_train,
            y_train,
            method="gradient",
            y_grid=GRID,
        )
        grad_explicit = interp.explain(
            explicit_num,
            num_test,
            y_test,
            num_train,
            y_train,
            method="gradient",
            y_grid=GRID,
        )
    assert grad_auto.feature_names == grad_explicit.feature_names
    pd.testing.assert_frame_equal(grad_auto.table(), grad_explicit.table())
    for exact in (True, False):
        loco_auto = interp.explain(
            auto,
            X_test,
            y_test,
            X_train,
            y_train,
            method="loco",
            exact=exact,
            y_grid=GRID,
        )
        loco_explicit = interp.explain(
            explicit,
            X_test,
            y_test,
            X_train,
            y_train,
            method="loco",
            exact=exact,
            y_grid=GRID,
        )
        assert loco_auto.feature_names == loco_explicit.feature_names
        pd.testing.assert_frame_equal(loco_auto.table(), loco_explicit.table())
    perm_auto = interp.explain(
        auto,
        X_test,
        y_test,
        method="permutation",
        n_repeats=2,
        random_state=0,
        y_grid=GRID,
    )
    perm_explicit = interp.explain(
        explicit,
        X_test,
        y_test,
        method="permutation",
        n_repeats=2,
        random_state=0,
        y_grid=GRID,
    )
    assert perm_auto.feature_names == perm_explicit.feature_names
    pd.testing.assert_frame_equal(perm_auto.table(), perm_explicit.table())


def test_explicit_categorical_features_handles_scalar_and_unmarked_cat(
    monkeypatch,
):
    fakes.install("limix", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "image_statistics"
    )
    mixed, y_reg, _ = _image_mixed_tables()
    base = mixed.drop(columns=["cat"]).assign(
        i_col=np.arange(len(mixed)) % 4,
        b_col=(np.arange(len(mixed)) % 2) == 0,
        ord_col=pd.Categorical(
            ["low", "mid", "high"] * (len(mixed) // 3),
            categories=["low", "mid", "high"],
            ordered=True,
        ),
    )
    settings = {
        **fakes.settings("limix"),
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
    }
    for col in ("i_col", "b_col", "ord_col"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", lazy.LazyWarning)
            model = lazy.LazyModel(
                "limix", categorical_features=[col], **settings
            ).fit(base.iloc[:36], y_reg[:36])
        pos = list(base.columns).index(col)
        assert bool(model.is_categorical_[pos])
        assert model.predict(base.iloc[36:]).shape == (12,)

    # Unmarked unordered pd.Categorical must raise like scalar LazyModel.
    with (
        warnings.catch_warnings(),
        pytest.raises(ValueError, match="not marked as categorical"),
    ):
        warnings.simplefilter("ignore", lazy.LazyWarning)
        lazy.LazyModel("limix", categorical_features=[], **settings).fit(
            mixed.iloc[:36], y_reg[:36]
        )

    # Explicit [] / all-False must not auto-cast undeclared object strings.
    colors = np.array(["red", "green", "blue"])[np.arange(len(mixed)) % 3]
    with_str = mixed.drop(columns=["cat"]).assign(
        color=pd.Series(colors, dtype=object)
    )
    for spec in ([], [False, False, False, False]):
        with (
            warnings.catch_warnings(),
            pytest.raises(ValueError, match="color"),
        ):
            warnings.simplefilter("ignore", lazy.LazyWarning)
            lazy.LazyModel("limix", categorical_features=spec, **settings).fit(
                with_str.iloc[:36], y_reg[:36]
            )


def test_categorical_none_refuses_fallback_prose_without_encoders(monkeypatch):
    fakes.install("limix", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "text", "text_pretrained"
    )
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "image_statistics"
    )

    def _missing(_self):
        raise ImportError("pip install 'lazy-tfm[encoders]'")

    monkeypatch.setattr(lazy.text.Pretrained, "_import", _missing)
    mixed, y_reg, _ = _image_mixed_tables()
    prose = _prose_notes(len(mixed))
    for frame in (
        mixed.drop(columns=["cutout"]).assign(notes=prose),
        mixed.assign(notes=prose),
    ):
        with (
            warnings.catch_warnings(record=True) as caught,
            pytest.raises(ImportError, match="categorical_features=None"),
        ):
            warnings.simplefilter("always")
            lazy.LazyModel(
                "limix", categorical_features=None, **fakes.settings("limix")
            ).fit(frame.iloc[:36], y_reg[:36])
        assert not any("stay categorical" in str(w.message) for w in caught)


def test_tabularizer_remainder_drop_and_categorical_query_no_warning():
    mixed, y_reg, _ = _image_mixed_tables()
    prose = _prose_notes(len(mixed))
    frame = mixed.assign(notes=pd.Series(prose, dtype=object))
    tab = lazy.Tabularizer(
        {"cutout": "image_statistics", "notes": "categorical"},
        remainder="drop",
    ).fit(frame.iloc[:36], y_reg[:36])
    assert tab.schema_["x0"].dropped is True
    assert tab.schema_["notes"].dropped is False
    query = frame.iloc[36:].assign(
        notes=pd.Categorical(["Unseen"] + list(frame["notes"].iloc[37:]))
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = tab.transform(query)
    assert not any("Pandas4Warning" in str(w.category) for w in caught)
    assert isinstance(out["remainder__notes"].dtype, pd.CategoricalDtype)
    assert pd.isna(out["remainder__notes"].iloc[0])


def test_auto_tabularizer_transform_and_loco_exact_keep_categorical_dtype(
    monkeypatch,
):
    fakes.install("limix", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "image_statistics"
    )
    mixed, y_reg, _ = _image_mixed_tables(n_rows=32)
    colors = np.array(["red", "green", "blue"])[np.arange(len(mixed)) % 3]
    frame = mixed.drop(columns=["cat"]).assign(
        color=pd.Series(colors, dtype=object)
    )
    X_train, X_test = frame.iloc[:24], frame.iloc[24:]
    y_train, y_test = y_reg[:24], y_reg[24:]
    settings = {
        **fakes.settings("limix"),
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        model = lazy.LazyModel("limix", **settings).fit(X_train, y_train)
    assert isinstance(
        model.tabularizer_.transform(X_test)["remainder__color"].dtype,
        pd.CategoricalDtype,
    )
    for exact in (True, False):
        res = interp.explain(
            model,
            X_test,
            y_test,
            X_train,
            y_train,
            method="loco",
            exact=exact,
            y_grid=GRID,
        )
        assert "color" in res.feature_names


def test_duplicate_and_colliding_column_names_do_not_attribute_error(
    monkeypatch,
):
    fakes.install("limix", monkeypatch)
    rng = np.random.default_rng(7)
    colors = np.array(["red", "green", "blue"])[np.arange(36) % 3]
    y = rng.normal(size=36)
    dup = pd.DataFrame(
        [
            [float(i), str(c1), str(c2)]
            for i, (c1, c2) in enumerate(zip(colors, colors))
        ],
        columns=["x0", "c", "c"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        dup_model = lazy.LazyModel("limix", **fakes.settings("limix")).fit(
            dup, y
        )
    assert dup_model.is_categorical_.tolist() == [False, True, True]
    colliding = pd.DataFrame(
        [[float(i), str(c)] for i, c in enumerate(colors)],
        columns=pd.Index([1, True], dtype=object),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        model = lazy.LazyModel("limix", **fakes.settings("limix")).fit(
            colliding, y
        )
    assert model.is_categorical_.tolist() == [False, True]


def test_interrupt_in_fit_categories_leaves_auto_classifier_unfitted(
    monkeypatch,
):
    fakes.install("limix", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "image_statistics"
    )
    mixed, _, y_cls = _image_mixed_tables()
    from lazy import _inputs  # noqa: PLC0415

    def _interrupt(_frame, _mask):
        raise KeyboardInterrupt("stop")

    monkeypatch.setattr(_inputs, "fit_categories", _interrupt)
    clf = lazy.LazyClassifier("limix", **fakes.settings("limix"))
    with warnings.catch_warnings(), pytest.raises(KeyboardInterrupt):
        warnings.simplefilter("ignore", lazy.LazyWarning)
        clf.fit(mixed.iloc[:36], y_cls.iloc[:36])
    assert not [name for name in vars(clf) if name.endswith("_")]


@pytest.mark.parametrize("backend", ["limix", "tabpfn"])
def test_auto_and_explicit_pipeline_agree_on_image_and_low_cardinality_strings(
    monkeypatch, backend
):
    fakes.install(backend, monkeypatch)
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "image_statistics"
    )
    mixed, y_reg, _ = _image_mixed_tables(n_rows=32)
    colors = np.array(["red", "green", "blue"])[np.arange(len(mixed)) % 3]
    frame = mixed.drop(columns=["cat"]).assign(
        c=pd.Series(colors, dtype=object)
    )
    X_train = frame.iloc[:24].copy()
    X_query = frame.iloc[24:].copy()
    X_unseen = X_query.copy()
    X_unseen.iloc[0, X_unseen.columns.get_loc("c")] = "yellow"
    y_train, y_query = y_reg[:24], y_reg[24:]
    settings = {
        **fakes.settings(backend),
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
        "random_state": 0,
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        auto = lazy.LazyModel(backend, **settings).fit(X_train, y_train)
    cast_warnings = [
        str(w.message)
        for w in caught
        if issubclass(w.category, lazy.LazyWarning)
        and "are cast to pandas 'category' dtype" in str(w.message)
    ]
    assert len(cast_warnings) == 1
    assert "'c'" in cast_warnings[0]
    assert "cutout" not in cast_warnings[0]
    assert "image" not in cast_warnings[0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        explicit = lazy.make_pipeline(
            lazy.Tabularizer(),
            lazy.LazyModel(backend, **settings),
        ).fit(X_train, y_train)

    assert isinstance(
        explicit.steps[0][1].transform(X_train)["remainder__c"].dtype,
        pd.CategoricalDtype,
    )
    for query in (X_query, X_unseen):
        np.testing.assert_array_equal(
            auto.predict_proba(query, GRID),
            explicit.predict_proba(query, GRID),
        )
        np.testing.assert_array_equal(
            auto.predict_quantiles(query, [0.1, 0.5, 0.9]),
            explicit.predict_quantiles(query, [0.1, 0.5, 0.9]),
        )
        assert auto.score(query, y_query) == explicit.score(query, y_query)

    if backend == "limix":
        res = interp.explain(
            explicit,
            X_query,
            y_query,
            X_train,
            y_train,
            method="loco",
            exact=True,
            y_grid=GRID,
        )
        assert "c" in res.feature_names


def test_auto_fallback_prose_does_not_mutate_params_with_explicit_cat(
    monkeypatch,
):
    fakes.install("limix", monkeypatch)

    def _missing(_self):
        raise ImportError("pip install 'lazy-tfm[encoders]'")

    monkeypatch.setattr(lazy.text.Pretrained, "_import", _missing)
    mixed, y_reg, _ = _image_mixed_tables(n_rows=32)
    prose = _prose_notes(len(mixed))
    frame = mixed.drop(columns=["cutout"]).assign(
        notes=pd.Series(prose, dtype=object)
    )
    model = lazy.LazyModel(
        "limix",
        categorical_features=["cat"],
        **fakes.settings("limix"),
    )
    original_params = model._params
    original_copy = dict(original_params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        model.fit(frame.iloc[:24], y_reg[:24])
    assert model._params is original_params
    assert model._params == original_copy
    assert model.is_categorical_.tolist() == [False, False, True, True]


class _CachedImageStatistics(lazy.image.Statistics):
    """Image statistics encoder that enables disk caching and counts calls."""

    calls: ClassVar[int] = 0

    def __init__(self, *, n_channels=None, batch_size=64, cache=True):
        super().__init__(
            n_channels=n_channels, batch_size=batch_size, cache=cache
        )

    def _encode(self, items):
        type(self).calls += len(items)
        return super()._encode(items)


def test_automatic_and_explicit_pipelines_agree_across_cache_reuse(
    monkeypatch, tmp_path
):
    fakes.install("limix", monkeypatch)
    monkeypatch.setitem(
        encoders.registry.ENCODERS, "image_statistics", _CachedImageStatistics
    )
    monkeypatch.setitem(
        encoders.registry.DEFAULT_ENCODERS, "image", "image_statistics"
    )
    mixed, y_reg, _ = _image_mixed_tables()
    X_train, X_test = mixed.iloc[:36], mixed.iloc[36:]
    y_train, y_test = y_reg[:36], y_reg[36:]
    settings = {
        **fakes.settings("limix"),
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
        "random_state": 0,
    }

    # Disk embedding cache: cold explicit -> warm auto and warm clone.
    fwd = tmp_path / "fwd"
    monkeypatch.setenv("LAZY_DATA_HOME", str(fwd))
    _CachedImageStatistics.calls = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        cold_explicit = lazy.make_pipeline(
            lazy.Tabularizer(), lazy.LazyModel("limix", **settings)
        ).fit(X_train, y_train)
        cold_explicit.predict(X_test)
    assert list((fwd / "embeddings" / "v1").rglob("*.npy"))
    assert _CachedImageStatistics.calls == len(mixed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        warm_auto = lazy.LazyModel("limix", **settings).fit(X_train, y_train)
        warm_clone = sklearn_base.clone(warm_auto).fit(X_train, y_train)
    _assert_same_predictions(cold_explicit, warm_auto, X_test, y_test)
    _assert_same_predictions(cold_explicit, warm_clone, X_test, y_test)
    assert _CachedImageStatistics.calls == len(mixed)

    # Reverse direction: cold auto -> warm explicit.
    rev = tmp_path / "rev"
    monkeypatch.setenv("LAZY_DATA_HOME", str(rev))
    _CachedImageStatistics.calls = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        cold_auto = lazy.LazyModel("limix", **settings).fit(X_train, y_train)
        cold_auto.predict(X_test)
    assert _CachedImageStatistics.calls == len(mixed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        warm_explicit = lazy.make_pipeline(
            lazy.Tabularizer(), lazy.LazyModel("limix", **settings)
        ).fit(X_train, y_train)
    _assert_same_predictions(cold_auto, warm_explicit, X_test, y_test)
    assert _CachedImageStatistics.calls == len(mixed)


def test_pipeline_evaluate_uses_pipeline_name_():
    pytest.importorskip("matplotlib")
    from lazy import plotting  # noqa: PLC0415 - optional plotting extra.

    rng = np.random.default_rng(90902)
    X = pd.DataFrame(rng.normal(size=(40, 2)), columns=["a", "b"])
    y_reg = X["a"].to_numpy() + 0.1 * rng.normal(size=40)
    y_cls = np.where(X["a"].to_numpy() > 0.0, "pos", "neg")
    X_tr, X_te = X.iloc[:30], X.iloc[30:]

    reg_pipe = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    ).fit(X_tr, y_reg[:30])
    cls_pipe = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    ).fit(X_tr, y_cls[:30])
    nested_pipe = lazy.make_pipeline(
        preprocessing.FunctionTransformer(),
        reg_pipe,
    ).fit(X_tr, y_reg[:30])

    for pipe, y_te in (
        (reg_pipe, y_reg[30:]),
        (cls_pipe, y_cls[30:]),
        (nested_pipe, y_reg[30:]),
    ):
        assert "+" in pipe.name_
        df_ev = pipe.evaluate(X_te, y_te)
        assert df_ev["model"].iloc[0] == pipe.name_
        ev = pipe.evaluate(X_te, y_te, rows=True)
        assert ev.summary["model"].iloc[0] == pipe.name_
        disp = plotting.DiagnosticDisplay.from_estimator(pipe, X_te, y_te)
        assert disp.evaluation_.summary["model"].iloc[0] == pipe.name_


def test_pipeline_row_scores_forwards_unseen():
    base_param = inspect.signature(
        lazy.base.BaseDensityRegressor._row_scores
    ).parameters["unseen"]
    pipe_param = inspect.signature(lazy.LazyPipeline._row_scores).parameters[
        "unseen"
    ]
    assert pipe_param.kind is inspect.Parameter.KEYWORD_ONLY
    assert pipe_param.default == base_param.default == "raise"

    rng = np.random.default_rng(90905)
    X = pd.DataFrame(rng.normal(size=(36, 2)), columns=["a", "b"])
    y_tr = np.where(X["a"].to_numpy()[:30] > 0.0, "pos", "neg")
    X_tr, X_te = X.iloc[:30], X.iloc[30:]
    y_unseen = np.array(["pos", "neg", "unknown", "pos", "neg", "pos"])

    pipe = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    ).fit(X_tr, y_tr)

    with pytest.raises(ValueError, match="unknown"):
        pipe._row_scores(X_te, y_unseen, None, ("brier",))
    with pytest.warns(lazy.LazyWarning, match="unknown"):
        rows = pipe._row_scores(
            X_te, y_unseen, None, ("brier",), unseen="floor"
        )
    with pytest.warns(lazy.LazyWarning, match="unknown"):
        ev = lazy.metrics.evaluate(
            y_unseen,
            pipe.predict_distribution(X_te),
            unseen="floor",
            rows=True,
        )
    np.testing.assert_allclose(
        rows.terms["brier"], ev.rows["brier"].to_numpy(), rtol=1e-12, atol=1e-12
    )


def _adaptive_fit_params_data():
    """60-row image+tabular regression table and non-uniform sample weights."""
    rng = np.random.default_rng(933)
    n = 60
    curves = rng.normal(size=(n, 8))
    X = pd.DataFrame(
        {
            "noise": rng.normal(size=n),
            "signal": np.linspace(-2.0, 2.0, n),
            "curve": [row.reshape(1, 1, 8) for row in curves],
        }
    )
    y = 1.5 * X["signal"].to_numpy() + 0.1 * rng.normal(size=n)
    # Strongly skewed weights so weighted and uniform scalings clearly differ.
    weights = np.exp(np.linspace(-2.0, 2.5, n))
    return X, y, weights


def _adaptive_mlp_tabularizer(random_state=0, n_steps=2):
    """Adaptive Tabularizer with deterministic split and short training."""
    return lazy.Tabularizer(
        {
            "curve": lazy.Source(
                lazy.image.Pixels(size=1, n_channels=8), columns=1
            )
        },
        n_columns=2,
        table=lazy.Source(method="corr", columns=1),
        reducer=encoders.AdaptiveReducer(
            n_steps=n_steps,
            validate_first=n_steps,
            learning_rate=1e-2,
            random_state=random_state,
        ),
        statistics=False,
    )


@pytest.mark.parametrize("routing", [False, True])
@pytest.mark.parametrize("keep_mode", ["network", "default"])
def test_adaptive_pipeline_forwards_and_slices_fit_params(
    routing, keep_mode, monkeypatch
):
    torch = pytest.importorskip("torch")
    from lazy.encoders import _adaptive  # noqa: PLC0415 - optional torch.

    fakes.install("tabpfn", monkeypatch)
    if keep_mode == "network":
        monkeypatch.setattr(_adaptive, "improves", lambda losses, floor: True)
    else:
        monkeypatch.setattr(_adaptive, "improves", lambda losses, floor: False)

    X, y, sw = _adaptive_fit_params_data()
    scaler_calls = []
    model_calls = []

    class _RecordingScaler(preprocessing.StandardScaler):
        gradient_kind = "differentiable"

        def fit(self, X, y=None, sample_weight=None, scale_tag=None):
            scaler_calls.append(
                {
                    "n_rows": len(X),
                    "sample_weight": (
                        None
                        if sample_weight is None
                        else np.array(sample_weight, dtype=np.float64)
                    ),
                    "scale_tag": scale_tag,
                }
            )
            return super().fit(X, y, sample_weight=sample_weight)

        def forward(self, X):
            mean = torch.as_tensor(self.mean_, dtype=X.dtype, device=X.device)
            scale = torch.as_tensor(self.scale_, dtype=X.dtype, device=X.device)
            return (X - mean) / scale

    class _RecordingTabPFN(lazy.LazyModel):
        def fit(self, X, y, sample_weight=None, model_tag=None):
            model_calls.append(
                {
                    "n_rows": len(X),
                    "sample_weight": (
                        None
                        if sample_weight is None
                        else np.array(sample_weight, dtype=np.float64)
                    ),
                    "model_tag": model_tag,
                }
            )
            return super().fit(X, y)

    tab = _adaptive_mlp_tabularizer(random_state=0, n_steps=2)
    reducer = tab.reducer
    parts = reducer.split(len(y), np.random.default_rng(reducer.random_state))
    support, queries = parts[0], parts[1]
    fitting = np.setdiff1d(np.arange(len(y)), np.concatenate(parts[2:]))
    reads = _adaptive.default_context(
        support, queries, len(y), reducer.random_state
    )

    model_kwargs = {
        "model": "tabpfn",
        "task": "regression",
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "transforms": ("none",),
        "outlier_threshold": None,
    }
    if routing:
        with sklearn.config_context(enable_metadata_routing=True):
            scaler = _RecordingScaler().set_fit_request(
                sample_weight=True, scale_tag=True
            )
            model = _RecordingTabPFN(**model_kwargs).set_fit_request(
                sample_weight=True, model_tag=True
            )
            pipe = lazy.make_pipeline(tab, scaler, model)
            pipe.fit(X, y, sample_weight=sw, scale_tag="scalar", model_tag=7)
    else:
        pipe = lazy.make_pipeline(
            tab, _RecordingScaler(), _RecordingTabPFN(**model_kwargs)
        )
        pipe.fit(
            X,
            y,
            _recordingscaler__sample_weight=sw,
            _recordingscaler__scale_tag="scalar",
            _recordingtabpfn__sample_weight=sw,
            _recordingtabpfn__model_tag=7,
        )

    assert pipe[0].kept_ == keep_mode
    context_rows = pipe[0].context_rows_
    if keep_mode == "network":
        assert pipe[0].best_step_ > 0
        assert len(context_rows) < len(y)
    else:
        assert len(context_rows) == len(y)

    # Scaler: initial full fit, train_later fit on fitting rows inside
    # _fit_through, _floor fit on fitting rows, final fit on context_rows_.
    assert len(scaler_calls) == 4
    for call, expected_rows in zip(
        scaler_calls,
        (np.arange(len(y)), fitting, fitting, context_rows),
        strict=True,
    ):
        assert call["n_rows"] == len(expected_rows)
        assert call["scale_tag"] == "scalar"
        np.testing.assert_array_equal(call["sample_weight"], sw[expected_rows])

    # Model: initial full fit, support fit in _fit_through, default comparison
    # fit in _floor, final fit on context_rows_.
    assert len(model_calls) == 4
    for call, expected_rows in zip(
        model_calls,
        (np.arange(len(y)), support, reads, context_rows),
        strict=True,
    ):
        assert call["n_rows"] == len(expected_rows)
        assert call["model_tag"] == 7
        np.testing.assert_array_equal(call["sample_weight"], sw[expected_rows])


@pytest.mark.parametrize("routing", [False, True])
@pytest.mark.parametrize("keep_mode", ["network", "default"])
def test_adaptive_standard_scaler_matches_direct_weighted_fit(
    routing, keep_mode, monkeypatch
):
    pytest.importorskip("torch")
    from lazy.encoders import _adaptive  # noqa: PLC0415 - optional torch.

    fakes.install("tabpfn", monkeypatch)
    if keep_mode == "network":
        monkeypatch.setattr(_adaptive, "improves", lambda losses, floor: True)
    else:
        monkeypatch.setattr(_adaptive, "improves", lambda losses, floor: False)

    X, y, sw = _adaptive_fit_params_data()
    tab_w = _adaptive_mlp_tabularizer(random_state=0, n_steps=2)
    tab_u = _adaptive_mlp_tabularizer(random_state=0, n_steps=2)
    if routing:
        with sklearn.config_context(enable_metadata_routing=True):
            scaler_w = preprocessing.StandardScaler().set_fit_request(
                sample_weight=True
            )
            pipe_w = lazy.make_pipeline(
                tab_w, scaler_w, _tabpfn_regressor("regression")
            )
            pipe_w.fit(X, y, sample_weight=sw)
    else:
        pipe_w = lazy.make_pipeline(
            tab_w,
            preprocessing.StandardScaler(),
            _tabpfn_regressor("regression"),
        )
        pipe_w.fit(X, y, standardscaler__sample_weight=sw)

    pipe_u = lazy.make_pipeline(
        tab_u, preprocessing.StandardScaler(), _tabpfn_regressor("regression")
    ).fit(X, y)

    assert pipe_w[0].kept_ == keep_mode
    rows = pipe_w[0].context_rows_
    assert (
        (len(rows) < len(y))
        if keep_mode == "network"
        else (len(rows) == len(y))
    )
    table = pipe_w[0].transform(X).iloc[rows]
    direct = preprocessing.StandardScaler().fit(table, sample_weight=sw[rows])
    np.testing.assert_allclose(
        pipe_w[1].mean_, direct.mean_, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        pipe_w[1].scale_, direct.scale_, rtol=0, atol=1e-12
    )
    assert not np.allclose(pipe_w[1].mean_, pipe_u[1].mean_)
    assert not np.allclose(pipe_w[1].scale_, pipe_u[1].scale_)


def test_adaptive_pipeline_rejects_unslicable_fit_params(monkeypatch):
    torch = pytest.importorskip("torch")
    fakes.install("tabpfn", monkeypatch)
    X, y, _ = _adaptive_fit_params_data()

    class _ExtraParamScaler(preprocessing.StandardScaler):
        gradient_kind = "differentiable"

        def fit(self, X, y=None, extra=None):
            del extra
            return super().fit(X, y)

        def forward(self, X):
            mean = torch.as_tensor(self.mean_, dtype=X.dtype, device=X.device)
            scale = torch.as_tensor(self.scale_, dtype=X.dtype, device=X.device)
            return (X - mean) / scale

    class _Opaque:
        pass

    for bad_value in (
        [1.0] * (len(y) - 1),
        np.ones(len(y) - 1),
        _Opaque(),
    ):
        pipe = lazy.make_pipeline(
            _adaptive_mlp_tabularizer(random_state=0, n_steps=1),
            _ExtraParamScaler(),
            _tabpfn_regressor("regression"),
        )
        with pytest.raises(ValueError, match="_extraparamscaler__extra"):
            pipe.fit(X, y, _extraparamscaler__extra=bad_value)


def test_slice_fit_params_handles_supported_and_unsupported_values():
    from scipy import sparse  # noqa: PLC0415 - only here.

    from lazy import pipeline as pipeline_mod  # noqa: PLC0415 - private helper.

    rows = np.array([3, 1], dtype=np.intp)
    n_total = 4
    series = pd.Series([10.0, 20.0, 30.0, 40.0], index=[100, 200, 300, 400])
    frame = pd.DataFrame({"a": [1, 2, 3, 4]}, index=[10, 20, 30, 40])
    mat = sparse.csr_matrix(np.arange(8).reshape(4, 2))
    params = {
        "none": None,
        "flag": True,
        "count": 3,
        "rate": 0.5,
        "label": "tag",
        "raw": b"abc",
        "np_scalar": np.float64(2.5),
        "arr": np.array([0.0, 1.0, 2.0, 3.0]),
        "lst": [10, 20, 30, 40],
        "tup": (10, 20, 30, 40),
        "ser": series,
        "df": frame,
        "csr": mat,
    }
    got = pipeline_mod._slice_fit_params("step", params, rows, n_total)
    assert got["none"] is None
    assert got["flag"] is True
    assert got["count"] == 3
    assert got["rate"] == 0.5
    assert got["label"] == "tag"
    assert got["raw"] == b"abc"
    assert got["np_scalar"] == np.float64(2.5)
    np.testing.assert_array_equal(got["arr"], np.array([3.0, 1.0]))
    assert got["lst"] == [40, 20]
    assert got["tup"] == (40, 20)
    assert isinstance(got["tup"], tuple)
    pd.testing.assert_series_equal(got["ser"], series.iloc[rows])
    pd.testing.assert_frame_equal(got["df"], frame.iloc[rows])
    np.testing.assert_array_equal(got["csr"].toarray(), mat.toarray()[rows])

    # Identity row order returns values unchanged without slicing.
    same = pipeline_mod._slice_fit_params(
        "step", {"bad": object()}, np.arange(n_total), n_total
    )
    assert "bad" in same

    class _Unindexable:
        shape = (n_total,)

    for bad in (np.array(1.0), {"a": 1}, [1, 2], _Unindexable()):
        with pytest.raises(ValueError, match="step__bad"):
            pipeline_mod._slice_fit_params("step", {"bad": bad}, rows, n_total)


def test_adaptive_pipeline_rejects_non_differentiable_estimator_before_fit(
    monkeypatch,
):
    pytest.importorskip("torch")
    fakes.install("tabpfn", monkeypatch)
    fakes.install("limix", monkeypatch)
    X, y, _ = _adaptive_fit_params_data()

    fit_calls = 0
    orig_fit = lazy.LazyModel.fit

    def counting_fit(self, X_in, y_in, *args, **kwargs):
        nonlocal fit_calls
        fit_calls += 1
        return orig_fit(self, X_in, y_in, *args, **kwargs)

    monkeypatch.setattr(lazy.LazyModel, "fit", counting_fit)

    pipe = lazy.make_pipeline(
        _adaptive_mlp_tabularizer(random_state=0, n_steps=1),
        lazy.LazyEnsembleModel(["tabpfn", "limix"], device="cpu"),
    )
    with pytest.raises(
        ValueError,
        match="differentiable; LazyEnsembleModel has none",
    ):
        pipe.fit(X, y)
    assert fit_calls == 0


@pytest.mark.parametrize("with_prestep", [False, True])
def test_adaptive_pipeline_skips_initial_model_fit_for_non_model_params(
    monkeypatch, with_prestep
):
    pytest.importorskip("torch")
    fakes.install("tabpfn", monkeypatch)
    X, y, _ = _adaptive_fit_params_data()
    groups = np.arange(len(y)) % 6

    fit_calls = 0
    orig_fit = lazy.LazyModel.fit

    def counting_fit(self, X_in, y_in, *args, **kwargs):
        nonlocal fit_calls
        fit_calls += 1
        return orig_fit(self, X_in, y_in, *args, **kwargs)

    monkeypatch.setattr(lazy.LazyModel, "fit", counting_fit)

    def make_pipe():
        steps = [
            _adaptive_mlp_tabularizer(random_state=0, n_steps=1),
            _tabpfn_regressor("regression"),
        ]
        if with_prestep:
            steps.insert(
                0, preprocessing.FunctionTransformer(lambda df: df.copy())
            )
        return lazy.make_pipeline(*steps)

    fit_calls = 0
    make_pipe().fit(X, y)
    baseline_calls = fit_calls
    assert baseline_calls == 3

    fit_calls = 0
    make_pipe().fit(X, y, tabularizer__groups=groups)
    assert fit_calls == baseline_calls

    fit_calls = 0
    with sklearn.config_context(enable_metadata_routing=True):
        make_pipe().fit(X, y, groups=groups)
    assert fit_calls == baseline_calls
