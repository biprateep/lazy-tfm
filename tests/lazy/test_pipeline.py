# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""LazyPipeline, on a stand-in model."""

import inspect
import warnings

import fakes
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn import base as sklearn_base
from sklearn import linear_model
from sklearn import model_selection
from sklearn import preprocessing
import standins

import lazy
from lazy import encoders
from lazy.models import registry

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
    np.testing.assert_array_equal(
        np.asarray(getattr(piped, method)(X, *args)),
        np.asarray(getattr(model, method)(scaled, *args)),
    )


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
def test_a_pipeline_warns_once_of_a_point_estimate_left_out(
    fitted, regression, name
):
    piped, _, _ = fitted
    X, y = regression
    args = (X, y) if name == "evaluate" else (X,)
    with pytest.warns(FutureWarning, match="lazy 0.8.0") as record:
        getattr(piped, name)(*args)
    assert len(record) == 1
    assert record[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        getattr(piped, name)(*args, method="mode")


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

        def _fit_through(self, X, y, later, model):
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


def _classification_table(n_rows=90, seed=4):
    """Features with weak monotonic signal, strong class-1 peak, and curves."""
    rng = np.random.default_rng(seed)
    y_int = np.arange(n_rows) % 3
    X = pd.DataFrame(
        {
            "weak_linear": 0.15 * y_int + rng.normal(size=n_rows),
            "class_peak": np.where(y_int == 1, 4.0, 0.0)
            + 0.2 * rng.normal(size=n_rows),
            "curve": list(rng.normal(size=(n_rows, 8))),
        }
    )
    return X, y_int


def test_auto_regression_pipeline_warns_once_and_matches_float_targets():
    rng = np.random.default_rng(1)
    y = np.arange(60, dtype=float)
    X = pd.DataFrame(
        {
            "noise": rng.normal(size=len(y)),
            "signal": y,
            "curve": list(rng.normal(size=(len(y), 8))),
        }
    )
    aside = {"curve": lazy.Source("time_statistics", columns=None)}
    by_float = lazy.make_pipeline(
        lazy.Tabularizer(aside, n_columns=1),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    ).fit(X, y)
    with pytest.warns(lazy.LazyWarning, match="parses as numbers") as caught:
        by_text = lazy.make_pipeline(
            lazy.Tabularizer(aside, n_columns=1),
            standins.HistogramStandIn(n_estimators=2, progress=False),
        ).fit(X, y.astype(str))
    assert sum("parses as numbers" in str(w.message) for w in caught) == 1
    assert caught[0].filename == __file__
    assert by_text[0].selected_ == {("table", None): ["remainder__signal"]}
    assert by_text[0].selected_ == by_float[0].selected_
    np.testing.assert_array_equal(
        by_text.predict(X.iloc[:8], method="median"),
        by_float.predict(X.iloc[:8], method="median"),
    )


def _tabpfn_regressor():
    """Unfitted differentiable TabPFN regression model for fake tests."""
    return lazy.LazyModel(
        "tabpfn",
        task="regression",
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    )


def test_adaptive_regression_pipeline_matches_float_and_numeric_text_targets(
    monkeypatch,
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
        ad_float = _adaptive_corr_pipe(_tabpfn_regressor()).fit(X_img, y)
        ad_text = _adaptive_corr_pipe(_tabpfn_regressor()).fit(
            X_img, y.astype(str)
        )
    assert ad_float[0].selected_ == {("table", None): ["remainder__signal"]}
    assert ad_text[0].selected_ == ad_float[0].selected_
    np.testing.assert_array_equal(
        ad_text.predict(X_img.iloc[:8], method="median"),
        ad_float.predict(X_img.iloc[:8], method="median"),
    )


def test_explicit_classification_pipeline_selects_categorically_across_wrappers(
    monkeypatch,
):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    X, y_int = _classification_table()
    aside = {"curve": lazy.Source("time_statistics", columns=None)}
    for model in (
        standins.HistogramStandIn(
            task="classification", n_estimators=2, progress=False
        ),
        lazy.LazyClassifier("standin", n_estimators=2, progress=False),
        lazy.CalibratedClassifier(
            standins.HistogramStandIn(n_estimators=2, progress=False)
        ),
        lazy.LazyEnsembleModel(
            [
                lazy.LazyModel("standin", n_estimators=2, progress=False),
                lazy.LazyModel("standin", n_estimators=2, progress=False),
            ],
            task="classification",
        ),
        lazy.make_pipeline(
            "passthrough",
            lazy.LazyClassifier("standin", n_estimators=2, progress=False),
        ),
    ):
        piped = lazy.make_pipeline(lazy.Tabularizer(aside, n_columns=1), model)
        piped.fit(X, y_int)
        end = piped[-1]
        while isinstance(end, lazy.LazyPipeline):
            end = end[-1]
        assert piped[0].selected_ == {
            ("table", None): ["remainder__class_peak"]
        }
        assert end.task_ == "classification"
        assert end.ordered_ is False
        np.testing.assert_array_equal(end.classes_, [0, 1, 2])


def test_classification_pipeline_preserves_string_and_numeric_text_labels():
    X, y_int = _classification_table()
    aside = {"curve": lazy.Source("time_statistics", columns=None)}
    y_str = np.array(["lo", "mid", "hi"])[y_int]
    for labels, expected_classes in (
        (y_str, ["hi", "lo", "mid"]),
        (y_int.astype(str), ["0", "1", "2"]),
    ):
        piped = lazy.make_pipeline(
            lazy.Tabularizer(aside, n_columns=1),
            standins.HistogramStandIn(
                task="classification", n_estimators=2, progress=False
            ),
        ).fit(X, labels)
        assert piped[0].selected_ == {
            ("table", None): ["remainder__class_peak"]
        }
        assert piped[-1].ordered_ is False
        assert list(piped[-1].classes_) == expected_classes


def test_classification_pipeline_preserves_ordered_categoricals(monkeypatch):
    X, y_int = _classification_table()
    aside = {"curve": lazy.Source("time_statistics", columns=None)}
    cats = ["hi", "mid", "lo"]
    y_ord = pd.Categorical(
        np.array(["lo", "mid", "hi"])[y_int], categories=cats, ordered=True
    )
    ord_pipe = lazy.make_pipeline(
        lazy.Tabularizer(aside, n_columns=1),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    ).fit(X, y_ord)
    assert ord_pipe[0].selected_ == {("table", None): ["remainder__class_peak"]}
    assert ord_pipe[-1].ordered_ is True
    assert list(ord_pipe[-1].classes_) == cats
    assert set(ord_pipe.predict(X.iloc[:5], method="median")) <= set(cats)

    pytest.importorskip("torch")
    from lazy.encoders import _adaptive  # noqa: PLC0415 - optional torch.

    X_img = X.assign(curve=[c.reshape(1, 1, 8) for c in X["curve"]])
    monkeypatch.setattr(_adaptive, "improves", lambda losses, floor: False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        ad_ord = _adaptive_corr_pipe(
            standins.SoftKNNStandIn(n_estimators=2, progress=False)
        ).fit(X_img, y_ord)
    assert ad_ord[0].kept_ == "default"
    assert ad_ord[0].selected_ == {("table", None): ["remainder__class_peak"]}
    assert ad_ord[-1].ordered_ is True
    assert list(ad_ord[-1].classes_) == cats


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
    aside = {"curve": lazy.Source("time_statistics", columns=None)}
    for table_method in ("corr", "pls"):
        pipe = lazy.make_pipeline(
            lazy.Tabularizer(aside, n_columns=1, table=table_method),
            lazy.LazyModel("tabpfn", **settings),
        )
        with pytest.warns(
            FutureWarning, match="reads it as a regression on 0 and 1"
        ) as caught:
            pipe.fit(X, y_bool)
        assert sum("y is boolean" in str(w.message) for w in caught) == 1
        assert caught[0].filename == __file__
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
    aside = {"curve": lazy.Source("time_statistics", columns=None)}
    pipe = lazy.make_pipeline(
        lazy.Tabularizer(aside, n_columns=1),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    )
    with pytest.warns(FutureWarning, match="read as two classes") as caught:
        pipe.fit(X, y_bool)
    assert sum("y is boolean" in str(w.message) for w in caught) == 1
    assert caught[0].filename == __file__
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
    aside = {"curve": lazy.Source("time_statistics", columns=None)}
    pipe = lazy.make_pipeline(
        lazy.Tabularizer(aside, n_columns=1),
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
