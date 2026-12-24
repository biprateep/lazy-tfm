# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for unseen-category and far-outside-numeric LazyWarning checks."""

from __future__ import annotations

import contextvars
import copy
import pickle
import warnings

import fakes as backend_fakes
import numpy as np
import pandas as pd
import pytest
from sklearn import decomposition

import lazy
from lazy import _unseen
from lazy import base
from lazy import calibration
from lazy import distributions
from lazy import grid as grid_lib
from lazy import interp
from lazy import pipeline
from lazy.encoders import _base
from lazy.encoders import tabularizer
from lazy.models import registry


class _FakeEstimator(base.BaseDensityRegressor):
    """Minimal deterministic regressor/classifier recording coerced inputs."""

    def __init__(
        self,
        *,
        y_grid: grid_lib.GridLike = None,
        categorical_features: object = "from_dtype",
        task: str = "auto",
        class_prior: object = "context",
        device: str = "auto",
        random_state: int | None = 0,
    ):
        self.y_grid = y_grid
        self.categorical_features = categorical_features
        self.task = task
        self.class_prior = class_prior
        self.device = device
        self.random_state = random_state

    def _has_class_head(self) -> bool:
        return True

    def _fit(self, X: pd.DataFrame, y: np.ndarray) -> None:
        self.last_fit_ = X.copy()
        self.mean_ = float(np.mean(y))
        self.std_ = float(max(np.std(y), 0.1))
        lo = min(float(np.min(y)), self.mean_ - 3.0 * self.std_)
        hi = max(float(np.max(y)), self.mean_ + 3.0 * self.std_)
        if lo == hi:
            lo -= 1.0
            hi += 1.0
        self.native_grid_ = grid_lib.Grid(np.linspace(lo, hi, 33))
        self.provenance_ = {"backend": "fake", "version": "0.0"}

    def _fit_classes(self, X: pd.DataFrame, y: np.ndarray) -> None:
        self.last_fit_ = X.copy()
        counts = np.bincount(y, minlength=self.n_classes_) + 1.0
        self.probs_ = counts / counts.sum()
        self.provenance_ = {"backend": "fake", "version": "0.0"}

    def _predict_class_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.last_predict_ = X.copy()
        return np.tile(self.probs_, (len(X), 1))

    def _predict_distribution(
        self, X: pd.DataFrame
    ) -> distributions.HistogramDistribution:
        self.last_predict_ = X.copy()
        edges = self.native_grid_.edges
        centers = self.native_grid_.centers
        log_p = -0.5 * ((centers - self.mean_) / self.std_) ** 2
        probs = np.exp(log_p - np.max(log_p))
        probs /= probs.sum()
        masses = np.tile(probs, (len(X), 1))
        return distributions.HistogramDistribution(edges, masses)

    def _predict_pdf(self, X: pd.DataFrame, grid: grid_lib.Grid) -> np.ndarray:
        return self._predict_distribution(X).on_grid(grid)


def _capture_lazy_warnings(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
    return out, [w for w in caught if issubclass(w.category, lazy.LazyWarning)]


def _basic_regression_frame() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    n = 40
    ord_dtype = pd.CategoricalDtype(["lo", "mid", "high", "top"], ordered=True)
    X = pd.DataFrame(
        {
            "num": rng.uniform(0.0, 1.0, size=n),
            "const": np.full(n, 3.0),
            "nom": pd.Categorical(rng.choice(["a", "b"], size=n)),
            "ord": pd.Categorical(
                rng.choice(["lo", "mid", "high"], size=n), dtype=ord_dtype
            ),
        }
    )
    y = rng.normal(size=n)
    return X, y


def test_clean_query_with_nans_and_constant_col_emits_no_warning():
    X, y = _basic_regression_frame()
    model = _FakeEstimator().fit(X, y)
    q = X.iloc[:5].copy()
    q.loc[q.index[0], "num"] = np.nan
    q.loc[q.index[1], "const"] = 9999.0  # constant in context -> skipped
    q.loc[q.index[2], "nom"] = np.nan
    q.loc[q.index[3], "ord"] = np.nan
    _, warns = _capture_lazy_warnings(lambda: model.predict(q))
    assert warns == []


def test_nominal_unseen_categorical_object_string_and_int():
    # Unordered pd.Categorical
    X_cat = pd.DataFrame({"c": pd.Categorical(["a", "b", "a", "b"])})
    y = np.array([0.0, 1.0, 0.2, 0.8])
    m = _FakeEstimator().fit(X_cat, y)
    q_cat = pd.DataFrame(
        {
            "c": pd.Categorical(
                ["a", "z", "m", np.nan, "z"],
                categories=["a", "b", "z", "m"],
            )
        }
    )
    _, warns = _capture_lazy_warnings(lambda: m.predict(q_cat))
    assert len(warns) == 1
    assert warns[0].category is lazy.LazyWarning
    assert warns[0].filename == __file__
    msg = str(warns[0].message)
    assert (
        "'c': unseen categories ['m', 'z'] (3/5 rows; read as missing)" in msg
    )
    assert np.isnan(m.last_predict_["c"].iloc[1])
    assert np.isnan(m.last_predict_["c"].iloc[2])
    assert np.isnan(m.last_predict_["c"].iloc[3])

    # Object column with explicit categorical_features
    X_obj = pd.DataFrame({"o": np.array(["x", "y", "x", "y"], dtype=object)})
    m_obj = _FakeEstimator(categorical_features=["o"]).fit(X_obj, y)
    q_obj = pd.DataFrame({"o": np.array(["x", None, "q", "b"], dtype=object)})
    _, warns_obj = _capture_lazy_warnings(lambda: m_obj.predict(q_obj))
    assert len(warns_obj) == 1
    assert "['b', 'q'] (2/4 rows; read as missing)" in str(warns_obj[0].message)

    # pandas StringDtype column
    X_str = pd.DataFrame({"s": pd.Series(["u", "v", "u", "v"], dtype="string")})
    m_str = _FakeEstimator(categorical_features=["s"]).fit(X_str, y)
    q_str = pd.DataFrame({"s": pd.Series(["u", pd.NA, "w"], dtype="string")})
    _, warns_str = _capture_lazy_warnings(lambda: m_str.predict(q_str))
    assert len(warns_str) == 1
    assert "['w'] (1/3 rows; read as missing)" in str(warns_str[0].message)

    # Explicit integer categorical
    X_int = pd.DataFrame({"i": [10, 20, 10, 20]})
    m_int = _FakeEstimator(categorical_features=["i"]).fit(X_int, y)
    q_int = pd.DataFrame({"i": [10, 30, 5]})
    _, warns_int = _capture_lazy_warnings(lambda: m_int.predict(q_int))
    assert len(warns_int) == 1
    assert "[5, 30] (2/3 rows; read as missing)" in str(warns_int[0].message)


def test_unseen_values_truncated_at_five_and_sorted_deterministically():
    X = pd.DataFrame({"c": pd.Categorical(["k0", "k1"])})
    m = _FakeEstimator().fit(X, np.array([0.0, 1.0]))
    extra = [f"u{i}" for i in range(7, -1, -1)]
    q = pd.DataFrame(
        {"c": pd.Categorical(extra, categories=["k0", "k1", *extra])}
    )
    _, warns = _capture_lazy_warnings(lambda: m.predict(q))
    assert len(warns) == 1
    msg = str(warns[0].message)
    assert "['u0', 'u1', 'u2', 'u3', 'u4'] (+3 more)" in msg
    assert "(8/8 rows; read as missing)" in msg


def test_ordered_items_two_and_three_combined_end_and_undeclared():
    ord_dtype = pd.CategoricalDtype(["lo", "mid", "high", "top"], ordered=True)
    X_tr = pd.DataFrame(
        {
            "ord": pd.Categorical(
                ["lo", "mid", "high", "lo", "high"], dtype=ord_dtype
            )
        }
    )
    y_tr = np.array([0.0, 1.0, 2.0, 0.1, 1.9])
    m = _FakeEstimator().fit(X_tr, y_tr)

    # Known categories keep remove_unused_categories() codes untouched.
    assert list(m.categories_[0]) == ["lo", "mid", "high"]

    q = pd.DataFrame(
        {
            "ord": pd.Categorical(
                ["lo", "top", "ultra", np.nan, "high"],
                categories=["lo", "mid", "high", "top", "ultra"],
                ordered=True,
            )
        }
    )
    _, warns = _capture_lazy_warnings(lambda: m.predict(q))
    assert len(warns) == 1
    msg = str(warns[0].message)
    assert (
        "ordered categories absent from context ['top']"
        " (1/5 rows; read as one step past the end)" in msg
    )
    assert "outside declared order ['ultra'] (1/5 rows; read as missing)" in msg
    assert "far outside" not in msg
    np.testing.assert_allclose(
        m.last_predict_["ord"].to_numpy(),
        [0.0, 3.0, np.nan, np.nan, 2.0],
        equal_nan=True,
    )


def test_far_numeric_boundaries_nan_quiet_and_inf_raises():
    # Context in [0, 1] -> span = 1, bounds = [-5, 6].
    X_tr = pd.DataFrame({"x": [0.0, 0.5, 1.0]})
    m = _FakeEstimator().fit(X_tr, np.array([0.0, 0.5, 1.0]))

    # Exact boundaries stay quiet; NaN stays quiet.
    q_ok = pd.DataFrame({"x": [-5.0, 0.0, 6.0, np.nan]})
    _, warns_ok = _capture_lazy_warnings(lambda: m.predict(q_ok))
    assert warns_ok == []

    # Strictly beyond bounds warns once.
    q_bad = pd.DataFrame({"x": [-5.001, 0.5, 50.0, np.nan]})
    _, warns_bad = _capture_lazy_warnings(lambda: m.predict(q_bad))
    assert len(warns_bad) == 1
    msg = str(warns_bad[0].message)
    assert "'x': values far outside context range [0, 1] (2/4 rows)" in msg

    # +/-inf still raises ValueError.
    with pytest.raises(ValueError, match="infinite"):
        m.predict(pd.DataFrame({"x": [0.5, np.inf]}))
    with pytest.raises(ValueError, match="infinite"):
        m.predict(pd.DataFrame({"x": [-np.inf, 0.5]}))


def test_far_numeric_example_from_issue_921():
    # Context within [-3, 3] -> span = 6, bounds = [-33, 33]; 50 warns.
    X_tr = pd.DataFrame({"x": [-3.0, -1.0, 0.0, 1.5, 3.0]})
    m = _FakeEstimator().fit(X_tr, np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
    q = pd.DataFrame({"x": [0.0, 50.0, 1.5]})
    _, warns = _capture_lazy_warnings(lambda: m.predict(q))
    assert len(warns) == 1
    msg = str(warns[0].message)
    assert "'x': values far outside context range [-3, 3] (1/3 rows)" in msg


def test_far_numeric_extreme_float64_overflow_is_safe():
    X_tr = pd.DataFrame({"x": [-1e308, 1e308]})
    m = _FakeEstimator().fit(X_tr, np.array([0.0, 1.0]))
    _, warns = _capture_lazy_warnings(
        lambda: m.predict(pd.DataFrame({"x": [0.0, 1e308]}))
    )
    assert warns == []


def test_single_combined_warning_across_columns_and_all_public_methods():
    X_tr, y_tr = _basic_regression_frame()
    m = _FakeEstimator().fit(X_tr, y_tr)
    q = pd.DataFrame(
        {
            "num": [0.2, 50.0, 0.5],
            "const": [3.0, 3.0, 3.0],
            "nom": pd.Categorical(
                ["a", "zz", "b"], categories=["a", "b", "zz"]
            ),
            "ord": pd.Categorical(
                ["lo", "top", "omega"],
                categories=["lo", "mid", "high", "top", "omega"],
                ordered=True,
            ),
        }
    )
    y_q = np.array([0.0, 1.0, 2.0])
    calls = [
        lambda: m.predict(q),
        lambda: m.predict_proba(q),
        lambda: m.predict_pdf(q),
        lambda: m.predict_cdf(q),
        lambda: m.predict_distribution(q),
        lambda: m.predict_quantiles(q, [0.5]),
        lambda: m.predict_interval(q, 0.9),
        lambda: m.predict_pit(q, y_q),
        lambda: m.score(q, y_q),
        lambda: m.evaluate(q, y_q),
    ]
    for fn in calls:
        _, warns = _capture_lazy_warnings(fn)
        assert len(warns) == 1
        msg = str(warns[0].message)
        assert "'num':" in msg and "'nom':" in msg and "'ord':" in msg
        assert msg.index("'num':") < msg.index("'nom':") < msg.index("'ord':")
        assert "'const'" not in msg


def test_all_six_registered_backends_via_fakes(monkeypatch):
    names = ("tabpfn", "tabicl", "limix", "tabfm", "kumo", "causilo")
    for name in names:
        monkeypatch.setitem(registry.ESTIMATORS, name, _FakeEstimator)
        model = lazy.LazyModel(name)
        X_tr = pd.DataFrame(
            {"x": [0.0, 1.0, 0.5], "c": pd.Categorical(["a", "b", "a"])}
        )
        y_tr = np.array([0.0, 1.0, 0.5])
        model.fit(X_tr, y_tr)
        q = pd.DataFrame(
            {
                "x": [0.5, 100.0],
                "c": pd.Categorical(
                    ["a", "unseen"], categories=["a", "b", "unseen"]
                ),
            }
        )
        _, warns = _capture_lazy_warnings(lambda m=model, q=q: m.predict(q))
        assert len(warns) == 1, f"{name} emitted {len(warns)} warnings"
        msg = str(warns[0].message)
        assert "'x':" in msg and "'c':" in msg


def test_lazy_ensemble_single_warning_and_pipeline_checks_only_raw_inputs():
    X_tr, y_tr = _basic_regression_frame()
    num_only_tr = X_tr[["num", "nom", "ord"]]
    q = pd.DataFrame(
        {
            "num": [0.5, 100.0, 0.3, 0.4, 0.5],
            "nom": pd.Categorical(
                ["a", "b", "new", "a", "b"], categories=["a", "b", "new"]
            ),
            "ord": pd.Categorical(
                ["lo", "mid", "high", "top", "lo"],
                categories=["lo", "mid", "high", "top"],
                ordered=True,
            ),
        }
    )
    # Multiple members and chunks (chunk_size=2 -> 3 chunks * 2 members).
    ens = lazy.LazyEnsembleModel(
        [_FakeEstimator(), _FakeEstimator()], chunk_size=2
    ).fit(num_only_tr, y_tr)
    _, warns = _capture_lazy_warnings(lambda: ens.predict(q))
    assert len(warns) == 1
    msg = str(warns[0].message)
    assert "'num':" in msg and "'nom':" in msg and "'ord':" in msg

    _, warns_m = _capture_lazy_warnings(lambda: ens.predict_members(q))
    assert len(warns_m) == 1

    # Ensemble of pipelines: exploding reducer shifts coordinates, raw is clean.
    rng = np.random.default_rng(1)
    X_raw = pd.DataFrame(
        {
            "f0": rng.uniform(0.0, 1.0, size=30),
            "f1": rng.uniform(0.0, 1.0, size=30),
        }
    )
    y_raw = rng.normal(size=30)

    class _ExplodingReducer:
        """Shifts reduced coordinates wildly at transform time only."""

        def fit(self, X, y=None):
            del y
            self.n_ = X.shape[1]
            return self

        def transform(self, X):
            return np.full((len(X), 2), 1e6)

    pipe_ens = lazy.LazyEnsembleModel(
        [
            pipeline.make_pipeline(_ExplodingReducer(), _FakeEstimator()),
            pipeline.make_pipeline(
                decomposition.PCA(n_components=1),
                _FakeEstimator(),
            ),
        ],
        chunk_size=2,
    ).fit(X_raw, y_raw)
    # Replace PCA test query with clean raw values inside [0, 1].
    q_clean = X_raw.iloc[:4].copy()
    _, warns_clean = _capture_lazy_warnings(lambda: pipe_ens.predict(q_clean))
    assert warns_clean == []


def test_tabularizer_kept_and_lazy_pipeline_emit_one_combined_warning():
    ord_dtype = pd.CategoricalDtype(["lo", "mid", "high", "top"], ordered=True)
    X_tr = pd.DataFrame(
        {
            "x": [0.0, 0.5, 1.0, 0.2, 0.8],
            "c": pd.Categorical(["a", "b", "a", "b", "a"]),
            "ord": pd.Categorical(
                ["lo", "mid", "high", "lo", "high"], dtype=ord_dtype
            ),
        }
    )
    y_tr = np.array([0.0, 1.0, 2.0, 0.5, 1.5])
    tab = tabularizer.Tabularizer(
        columns={"c": "categorical", "ord": "ordered_categorical"}
    )
    pipe = pipeline.make_pipeline(tab, _FakeEstimator()).fit(X_tr, y_tr)

    q = pd.DataFrame(
        {
            "x": [0.5, 100.0, 0.3],
            "c": pd.Categorical(
                ["a", "ghost", "b"], categories=["a", "b", "ghost"]
            ),
            "ord": pd.Categorical(
                ["lo", "top", "ultra"],
                categories=["lo", "mid", "high", "top", "ultra"],
                ordered=True,
            ),
        }
    )
    _, warns = _capture_lazy_warnings(lambda: pipe.predict(q))
    assert len(warns) == 1
    msg = str(warns[0].message)
    assert "'c':" in msg and "ghost" in msg
    assert "'remainder__ord':" in msg and "top" in msg and "ultra" in msg
    assert "far outside" in msg

    # Direct Tabularizer.transform also warns once on unseen categories.
    _, tab_warns = _capture_lazy_warnings(lambda: tab.transform(q))
    assert len(tab_warns) == 1


def test_calibrated_classifier_warns_once():
    rng = np.random.default_rng(2)
    X_tr = pd.DataFrame(
        {
            "x": rng.uniform(0.0, 1.0, size=30),
            "c": pd.Categorical(rng.choice(["a", "b"], size=30)),
        }
    )
    y_tr = pd.Categorical(rng.choice(["yes", "no"], size=30))
    q = pd.DataFrame(
        {
            "x": [0.5, 100.0],
            "c": pd.Categorical(["a", "zzz"], categories=["a", "b", "zzz"]),
        }
    )

    cal = calibration.CalibratedClassifier(
        _FakeEstimator(), method=None, conformal=None
    )
    cal.fit(X_tr, y_tr)
    _, warns = _capture_lazy_warnings(lambda: cal.predict_proba(q))
    assert len(warns) == 1
    assert "'x':" in str(warns[0].message) and "'c':" in str(warns[0].message)

    inner = _FakeEstimator(task="classification").fit(X_tr, y_tr)
    wrapped = calibration.CalibratedClassifier.from_fitted(
        inner, method=None, conformal=None
    )
    _, warns_w = _capture_lazy_warnings(lambda: wrapped.predict_proba(q))
    assert len(warns_w) == 1


def test_constant_target_warns_on_direct_predict():
    X_tr = pd.DataFrame({"x": [0.0, 0.5, 1.0]})
    y_tr = np.full(3, 7.0)
    m = _FakeEstimator().fit(X_tr, y_tr)
    _, warns = _capture_lazy_warnings(
        lambda: m.predict(pd.DataFrame({"x": [50.0]}))
    )
    assert len(warns) == 1
    assert "'x':" in str(warns[0].message)


def test_old_pickle_without_unseen_summary_loads_and_predicts():
    copied = copy.deepcopy(_FakeEstimator())
    assert not hasattr(copied, "_unseen_summary_")

    X_tr = pd.DataFrame({"x": [0.0, 0.5, 1.0]})
    m = _FakeEstimator().fit(X_tr, np.array([0.0, 1.0, 0.5]))
    state = m.__getstate__() if hasattr(m, "__getstate__") else dict(vars(m))
    state.pop("_unseen_summary_", None)
    restored = object.__new__(_FakeEstimator)
    restored.__setstate__(state)
    assert not hasattr(restored, "_unseen_summary_")
    roundtripped = pickle.loads(pickle.dumps(restored))
    assert not hasattr(roundtripped, "_unseen_summary_")
    preds, warns = _capture_lazy_warnings(
        lambda: roundtripped.predict(pd.DataFrame({"x": [1000.0]}))
    )
    assert preds.shape == (1,)
    assert warns == []


def test_lazy_model_auto_pipeline_checks_only_raw_inputs(monkeypatch):
    monkeypatch.setitem(registry.ESTIMATORS, "tabpfn", _FakeEstimator)
    rng = np.random.default_rng(3)
    n = 20
    X_tr = pd.DataFrame(
        {
            "x": rng.uniform(0.0, 1.0, size=n),
            "c": pd.Categorical(rng.choice(["a", "b"], size=n)),
            "note": [
                f"document number {i} with several words" for i in range(n)
            ],
        }
    )
    y_tr = rng.normal(size=n)

    # Force a deterministic lightweight text encoder returning values that jump
    # dramatically at predict time; LazyModel must check ONLY raw inputs.

    class _ExplodingEncoder(_base.BaseEncoder):
        modality = "text"

        def __init__(self, *, batch_size=64, cache=False):
            self.batch_size = batch_size
            self.cache = cache
            self._calls = 0

        def _width(self):
            return 2

        def _encode(self, items):
            self._calls += 1
            val = 0.0 if self._calls == 1 else 1e6
            return np.full((len(items), 2), val, dtype=np.float64)

    monkeypatch.setattr(
        "lazy.models.lazy_model._check_encoder_available",
        lambda name: (True, None, "fake-net", False),
    )
    monkeypatch.setattr(
        "lazy.encoders.registry.get_encoder",
        lambda name: _ExplodingEncoder(),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = lazy.LazyModel("tabpfn").fit(X_tr, y_tr)
    assert "pipeline_" in vars(model)

    # Clean raw inputs with exploding encoded column -> NO warning.
    _, clean_warns = _capture_lazy_warnings(
        lambda: model.predict(X_tr.iloc[:4].copy())
    )
    assert clean_warns == []

    # Unseen raw category + far raw numeric -> ONE warning on raw names.
    q_bad = X_tr.iloc[:3].copy()
    q_bad.loc[q_bad.index[0], "x"] = 100.0
    q_bad["c"] = pd.Categorical(
        ["a", "novel", "b"], categories=["a", "b", "novel"]
    )
    _, bad_warns = _capture_lazy_warnings(lambda: model.predict(q_bad))
    assert len(bad_warns) == 1
    msg = str(bad_warns[0].message)
    assert "'x':" in msg and "'c':" in msg and "novel" in msg
    assert "remainder__" not in msg
    assert "note__" not in msg


def test_unseen_mixed_incomparable_types_sort_deterministically():
    X_tr = pd.DataFrame({"c": pd.Series(["a", "b"], dtype=object)})
    m = _FakeEstimator(categorical_features=["c"]).fit(
        X_tr, np.array([0.0, 1.0])
    )
    q = pd.DataFrame({"c": pd.Series(["a", 3, "z", 1], dtype=object)})
    _, warns = _capture_lazy_warnings(lambda: m.predict(q))
    assert len(warns) == 1
    assert "[1, 3, 'z']" in str(warns[0].message)


def test_interp_internal_calls_suppress_unseen_warnings():
    X_tr = pd.DataFrame(
        {"x": [0.0, 0.5, 1.0, 0.2, 0.8], "z": [1.0, 2.0, 3.0, 1.5, 2.5]}
    )
    y_tr = np.array([0.0, 1.0, 2.0, 0.4, 1.6])
    m = _FakeEstimator().fit(X_tr, y_tr)
    q = pd.DataFrame({"x": [100.0, 0.5], "z": [2.0, 500.0]})

    # Direct predict_distribution warns once.
    _, direct_warns = _capture_lazy_warnings(lambda: m.predict_distribution(q))
    assert len(direct_warns) == 1

    # Internal interp.explain calls suppress unseen/far warnings.
    _, interp_warns = _capture_lazy_warnings(
        lambda: interp.explain(
            m, q, np.array([0.0, 1.0]), X_tr, y_tr, method="loco"
        )
    )
    assert not any(
        "outside the fitted context" in str(w.message) for w in interp_warns
    )

    # Also verify _unseen.suppress() guard directly.
    with _unseen.suppress():
        _, sup_warns = _capture_lazy_warnings(lambda: m.predict_distribution(q))
    assert sup_warns == []


def test_ensemble_distribution_chunks_does_not_leak_suppress_across_yield():
    X_tr = pd.DataFrame({"x": [0.0, 0.5, 1.0]})
    y_tr = np.array([0.0, 1.0, 2.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ens = lazy.LazyEnsembleModel(
            [_FakeEstimator(), _FakeEstimator()], chunk_size=2
        ).fit(X_tr, y_tr)
    other = _FakeEstimator().fit(X_tr, y_tr)
    q = pd.DataFrame({"x": [0.1, 0.2, 0.3, 0.4]})

    gen = ens._distribution_chunks(q)
    next(gen)
    assert not _unseen.is_suppressed()
    _, warns = _capture_lazy_warnings(
        lambda: other.predict(pd.DataFrame({"x": [50.0]}))
    )
    assert len(warns) == 1
    assert "outside the fitted context" in str(warns[0].message)
    # Closing the paused generator in a copied context must not raise.
    contextvars.copy_context().run(gen.close)


class _FeatureSensitiveFake(_FakeEstimator):
    """Fake whose regression and class outputs vary with coded features."""

    def _fit(self, X: pd.DataFrame, y: np.ndarray) -> None:
        super()._fit(X, y)
        self.predict_chunks_: list[pd.DataFrame] = []
        lo = float(np.min(y)) - 10.0
        hi = float(np.max(y)) + 10.0
        self.native_grid_ = grid_lib.Grid(np.linspace(lo, hi, 65))

    def _fit_classes(self, X: pd.DataFrame, y: np.ndarray) -> None:
        super()._fit_classes(X, y)
        self.predict_chunks_ = []
        self.log_prior_ = np.log(self.probs_)

    def _row_signal(self, X: pd.DataFrame) -> np.ndarray:
        arr = np.nan_to_num(X.to_numpy(dtype=np.float64), nan=10.0)
        return arr.sum(axis=1)

    def _predict_distribution(
        self, X: pd.DataFrame
    ) -> distributions.HistogramDistribution:
        self.last_predict_ = X.copy()
        self.predict_chunks_.append(X.copy())
        edges = self.native_grid_.edges
        centers = self.native_grid_.centers
        shift = self.mean_ + 0.5 * self._row_signal(X)
        log_p = -0.5 * ((centers[None, :] - shift[:, None]) / self.std_) ** 2
        log_p -= log_p.max(axis=1, keepdims=True)
        probs = np.exp(log_p)
        probs /= probs.sum(axis=1, keepdims=True)
        return distributions.HistogramDistribution(edges, probs)

    def _predict_class_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.last_predict_ = X.copy()
        self.predict_chunks_.append(X.copy())
        signal = self._row_signal(X)[:, None]
        weights = np.arange(1.0, self.n_classes_ + 1.0)[None, :]
        logits = self.log_prior_[None, :] + 0.25 * weights * signal
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        return probs / probs.sum(axis=1, keepdims=True)


def _ordered_end_fixture(
    task: str = "regression",
) -> tuple[pd.DataFrame, np.ndarray | pd.Categorical, pd.DataFrame, list[str]]:
    declared = ["z0", "z1", "lo", "mid", "high", "top", "ultra"]
    ord_dtype = pd.CategoricalDtype(declared, ordered=True)
    X_tr = pd.DataFrame(
        {"ord": pd.Categorical(["lo", "high", "lo", "high"], dtype=ord_dtype)}
    )
    if task == "classification":
        y_tr: np.ndarray | pd.Categorical = pd.Categorical(["a", "b", "a", "b"])
    else:
        y_tr = np.array([0.0, 2.0, 0.2, 1.8])
    q_levels = ["z0", "z1", "lo", "mid", "high", "top", "ultra", "alien"]
    q_cats = [*declared, "alien"]
    q = pd.DataFrame(
        {
            "ord": pd.Categorical(
                [*q_levels, np.nan], categories=q_cats, ordered=True
            )
        }
    )
    return X_tr, y_tr, q, declared


def test_ordered_end_both_ends_multiple_interior_undeclared_and_single_known():
    X_tr, y_tr, q, _ = _ordered_end_fixture("regression")
    m = _FeatureSensitiveFake().fit(X_tr, y_tr)
    _, warns = _capture_lazy_warnings(lambda: m.predict(q))
    assert len(warns) == 1
    msg = str(warns[0].message)
    assert (
        "'ord': ordered categories absent from context"
        " ['top', 'ultra', 'z0', 'z1'] (4/9 rows; read as one step past the"
        " end), interior categories ['mid'] (1/9 rows; read as missing) and"
        " outside declared order ['alien'] (1/9 rows; read as missing)" in msg
    )
    assert "far outside" not in msg
    np.testing.assert_allclose(
        m.last_predict_["ord"].to_numpy(),
        [-1.0, -1.0, 0.0, np.nan, 1.0, 2.0, 2.0, np.nan, np.nan],
        equal_nan=True,
    )

    q_nan = pd.DataFrame(
        {
            "ord": pd.Categorical(
                [np.nan], categories=q["ord"].cat.categories, ordered=True
            )
        }
    )
    _, nan_warns = _capture_lazy_warnings(lambda: m.predict(q_nan))
    assert nan_warns == []
    assert np.isnan(m.last_predict_["ord"].iloc[0])

    # Single known level (k=1): below -> -1.0, known -> 0.0, above -> 1.0.
    one_dtype = pd.CategoricalDtype(["a", "b", "c"], ordered=True)
    X_one = pd.DataFrame({"ord": pd.Categorical(["b", "b"], dtype=one_dtype)})
    m_one = _FeatureSensitiveFake().fit(X_one, np.array([1.0, 1.0]))
    q_one = pd.DataFrame(
        {"ord": pd.Categorical(["a", "b", "c"], dtype=one_dtype)}
    )
    _, one_warns = _capture_lazy_warnings(lambda: m_one.predict(q_one))
    assert len(one_warns) == 1
    assert "['a', 'c'] (2/3 rows; read as one step past the end)" in str(
        one_warns[0].message
    )
    np.testing.assert_array_equal(
        m_one.last_predict_["ord"].to_numpy(), [-1.0, 0.0, 1.0]
    )


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_ordered_end_known_rows_unchanged_and_distinct_from_missing(task):
    X_tr, y_tr, q, _ = _ordered_end_fixture(task)
    X_base = pd.DataFrame(
        {
            "ord": pd.Categorical(
                ["lo", "high", "lo", "high"],
                categories=["lo", "high"],
                ordered=True,
            )
        }
    )
    m_extra = _FeatureSensitiveFake(task=task).fit(X_tr, y_tr)
    m_base = _FeatureSensitiveFake(task=task).fit(X_base, y_tr)

    q_known = q.iloc[[2, 4]].copy()
    fn = (
        (lambda m, frame: m.predict_proba(frame))
        if task == "classification"
        else (lambda m, frame: m.predict(frame))
    )
    pred_mixed, warns = _capture_lazy_warnings(lambda: fn(m_extra, q))
    assert len(warns) == 1
    pred_known_extra, kw_warns = _capture_lazy_warnings(
        lambda: fn(m_extra, q_known)
    )
    assert kw_warns == []
    pred_known_base, bw_warns = _capture_lazy_warnings(
        lambda: fn(m_base, q_known)
    )
    assert bw_warns == []

    np.testing.assert_array_equal(pred_mixed[[2, 4]], pred_known_extra)
    np.testing.assert_array_equal(pred_known_extra, pred_known_base)
    # Two levels past the same end match each other.
    np.testing.assert_array_equal(pred_mixed[0], pred_mixed[1])
    np.testing.assert_array_equal(pred_mixed[5], pred_mixed[6])
    # Interior and undeclared match missing (NaN).
    np.testing.assert_array_equal(pred_mixed[3], pred_mixed[8])
    np.testing.assert_array_equal(pred_mixed[7], pred_mixed[8])
    # End levels differ from missing (NaN) and from each other.
    assert not np.array_equal(pred_mixed[0], pred_mixed[8])
    assert not np.array_equal(pred_mixed[5], pred_mixed[8])
    assert not np.array_equal(pred_mixed[0], pred_mixed[5])


def test_ordered_end_calibrated_classifier_keeps_codes_under_suppression():
    X_tr, y_tr, q, _ = _ordered_end_fixture("classification")
    cal = calibration.CalibratedClassifier(
        _FeatureSensitiveFake(task="classification"),
        method=None,
        conformal=None,
    ).fit(X_tr, y_tr)
    _, warns = _capture_lazy_warnings(lambda: cal.predict_proba(q))
    assert len(warns) == 1
    msg = str(warns[0].message)
    assert "read as one step past the end" in msg
    assert "read as missing" in msg
    np.testing.assert_allclose(
        cal.estimator_.last_predict_["ord"].to_numpy(),
        [-1.0, -1.0, 0.0, np.nan, 1.0, 2.0, 2.0, np.nan, np.nan],
        equal_nan=True,
    )

    inner = _FeatureSensitiveFake(task="classification").fit(X_tr, y_tr)
    wrapped = calibration.CalibratedClassifier.from_fitted(
        inner, method=None, conformal=None
    )
    _, warns_w = _capture_lazy_warnings(lambda: wrapped.predict_proba(q))
    assert len(warns_w) == 1
    np.testing.assert_allclose(
        inner.last_predict_["ord"].to_numpy(),
        [-1.0, -1.0, 0.0, np.nan, 1.0, 2.0, 2.0, np.nan, np.nan],
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "name", ["tabpfn", "tabicl", "limix", "tabfm", "kumo", "causilo"]
)
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_all_six_registered_backends_ordered_end_codes_via_fakes(
    monkeypatch, name, task
):
    monkeypatch.setitem(registry.ESTIMATORS, name, _FeatureSensitiveFake)
    X_tr, y_tr, q, _ = _ordered_end_fixture(task)
    model = lazy.LazyModel(name, task=task).fit(X_tr, y_tr)
    call = (
        (lambda: model.predict_proba(q))
        if task == "classification"
        else (lambda: model.predict(q))
    )
    _, warns = _capture_lazy_warnings(call)
    assert len(warns) == 1, f"{name}/{task} emitted {len(warns)} warnings"
    msg = str(warns[0].message)
    assert "read as one step past the end" in msg
    assert "read as missing" in msg
    np.testing.assert_allclose(
        model.estimator_.last_predict_["ord"].to_numpy(),
        [-1.0, -1.0, 0.0, np.nan, 1.0, 2.0, 2.0, np.nan, np.nan],
        equal_nan=True,
    )


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_tabularizer_pipeline_ordered_end_codes(task):
    X_tr_ord, y_tr, q_ord, declared = _ordered_end_fixture(task)
    X_tr = pd.DataFrame(
        {
            "c": pd.Categorical(["a", "b", "a", "b"]),
            "ord": X_tr_ord["ord"],
        }
    )
    q = pd.DataFrame(
        {
            "c": pd.Categorical(["a"] * len(q_ord), categories=["a", "b"]),
            "ord": q_ord["ord"],
        }
    )
    assert "z0" in declared
    tab = tabularizer.Tabularizer(
        columns={"c": "categorical", "ord": "ordered_categorical"}
    )
    est = _FeatureSensitiveFake(task=task)
    pipe = pipeline.make_pipeline(tab, est).fit(X_tr, y_tr)
    call = (
        (lambda: pipe.predict_proba(q))
        if task == "classification"
        else (lambda: pipe.predict(q))
    )
    _, warns = _capture_lazy_warnings(call)
    assert len(warns) == 1
    msg = str(warns[0].message)
    assert "'remainder__ord':" in msg
    assert "read as one step past the end" in msg
    assert "read as missing" in msg
    np.testing.assert_allclose(
        est.last_predict_["remainder__ord"].to_numpy(),
        [-1.0, -1.0, 0.0, np.nan, 1.0, 2.0, 2.0, np.nan, np.nan],
        equal_nan=True,
    )


def test_lazy_model_auto_pipeline_ordered_end_codes(monkeypatch):
    monkeypatch.setitem(registry.ESTIMATORS, "tabpfn", _FeatureSensitiveFake)
    declared = ["z0", "lo", "mid", "high", "top"]
    ord_dtype = pd.CategoricalDtype(declared, ordered=True)
    n = 20
    rng = np.random.default_rng(4)
    X_tr = pd.DataFrame(
        {
            "ord": pd.Categorical(["lo", "high"] * (n // 2), dtype=ord_dtype),
            "note": [
                f"document number {i} with several words" for i in range(n)
            ],
        }
    )
    y_tr = rng.normal(size=n)

    class _ConstantTextEncoder(_base.BaseEncoder):
        modality = "text"

        def __init__(self, *, batch_size=64, cache=False):
            self.batch_size = batch_size
            self.cache = cache

        def _width(self):
            return 2

        def _encode(self, items):
            return np.zeros((len(items), 2), dtype=np.float64)

    monkeypatch.setattr(
        "lazy.models.lazy_model._check_encoder_available",
        lambda name: (True, None, "fake-net", False),
    )
    monkeypatch.setattr(
        "lazy.encoders.registry.get_encoder",
        lambda name: _ConstantTextEncoder(),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = lazy.LazyModel("tabpfn").fit(X_tr, y_tr)
    assert "pipeline_" in vars(model)

    q = pd.DataFrame(
        {
            "ord": pd.Categorical(
                ["z0", "lo", "mid", "high", "top", "alien"],
                categories=[*declared, "alien"],
                ordered=True,
            ),
            "note": [f"query note {i} with several words" for i in range(6)],
        }
    )
    _, warns = _capture_lazy_warnings(lambda: model.predict(q))
    assert len(warns) == 1
    msg = str(warns[0].message)
    assert "'ord':" in msg and "remainder__" not in msg
    assert "read as one step past the end" in msg
    assert "read as missing" in msg
    inner_est = model.pipeline_[-1].estimator_
    np.testing.assert_allclose(
        inner_est.last_predict_["remainder__ord"].to_numpy(),
        [-1.0, 0.0, np.nan, 1.0, 2.0, np.nan],
        equal_nan=True,
    )


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_lazy_ensemble_ordered_end_codes_direct_and_pipeline(task):
    X_tr, y_tr, q, _ = _ordered_end_fixture(task)
    ens = lazy.LazyEnsembleModel(
        [_FeatureSensitiveFake(task=task), _FeatureSensitiveFake(task=task)],
        chunk_size=2,
        task=task,
    ).fit(X_tr, y_tr)
    call = (
        (lambda e, frame: e.predict_proba(frame))
        if task == "classification"
        else (lambda e, frame: e.predict(frame))
    )
    preds, warns = _capture_lazy_warnings(lambda: call(ens, q))
    assert len(warns) == 1
    msg = str(warns[0].message)
    assert "read as one step past the end" in msg
    assert "read as missing" in msg
    expected_codes = np.array(
        [-1.0, -1.0, 0.0, np.nan, 1.0, 2.0, 2.0, np.nan, np.nan]
    )
    for member in ens.estimators_:
        seen = pd.concat(member.predict_chunks_, ignore_index=True)
        np.testing.assert_allclose(
            seen["ord"].to_numpy(), expected_codes, equal_nan=True
        )
    preds_known, kw_warns = _capture_lazy_warnings(
        lambda: call(ens, q.iloc[[2, 4]].copy())
    )
    assert kw_warns == []
    np.testing.assert_array_equal(preds[[2, 4]], preds_known)

    # Pipeline members still code -1/k under ensemble warning suppression.
    X_tr_p = pd.DataFrame(
        {"c": pd.Categorical(["a", "b", "a", "b"]), "ord": X_tr["ord"]}
    )
    q_p = pd.DataFrame(
        {
            "c": pd.Categorical(["a"] * len(q), categories=["a", "b"]),
            "ord": q["ord"],
        }
    )
    pipe_ens = lazy.LazyEnsembleModel(
        [
            pipeline.make_pipeline(
                tabularizer.Tabularizer(
                    columns={"c": "categorical", "ord": "ordered_categorical"}
                ),
                _FeatureSensitiveFake(task=task),
            ),
            pipeline.make_pipeline(
                tabularizer.Tabularizer(
                    columns={"c": "categorical", "ord": "ordered_categorical"}
                ),
                _FeatureSensitiveFake(task=task),
            ),
        ],
        chunk_size=3,
        task=task,
    ).fit(X_tr_p, y_tr)
    _, p_warns = _capture_lazy_warnings(lambda: call(pipe_ens, q_p))
    assert len(p_warns) == 1
    p_msg = str(p_warns[0].message)
    assert "read as one step past the end" in p_msg
    assert "read as missing" in p_msg
    for member in pipe_ens.estimators_:
        seen = pd.concat(member[-1].predict_chunks_, ignore_index=True)
        np.testing.assert_allclose(
            seen["remainder__ord"].to_numpy(), expected_codes, equal_nan=True
        )


def test_ordered_category_marked_nominal_stays_missing():
    declared = ["z0", "lo", "high", "top"]
    ord_dtype = pd.CategoricalDtype(declared, ordered=True)
    X_tr = pd.DataFrame(
        {"ord": pd.Categorical(["lo", "high", "lo", "high"], dtype=ord_dtype)}
    )
    m = _FeatureSensitiveFake(categorical_features=["ord"]).fit(
        X_tr, np.array([0.0, 1.0, 0.2, 0.8])
    )
    q = pd.DataFrame(
        {"ord": pd.Categorical(["z0", "lo", "high", "top"], dtype=ord_dtype)}
    )
    _, warns = _capture_lazy_warnings(lambda: m.predict(q))
    assert len(warns) == 1
    assert (
        "'ord': unseen categories ['top', 'z0'] (2/4 rows; read as missing)"
        in str(warns[0].message)
    )
    np.testing.assert_allclose(
        m.last_predict_["ord"].to_numpy(),
        [np.nan, 0.0, 1.0, np.nan],
        equal_nan=True,
    )


def test_old_pickles_with_ordered_categoricals_load_and_predict():
    declared = ["z0", "lo", "mid", "high", "top"]
    ord_dtype = pd.CategoricalDtype(declared, ordered=True)
    X_tr = pd.DataFrame(
        {"ord": pd.Categorical(["lo", "high", "lo", "high"], dtype=ord_dtype)}
    )
    y_tr = np.array([0.0, 1.0, 0.1, 0.9])
    q = pd.DataFrame(
        {
            "ord": pd.Categorical(
                ["z0", "lo", "mid", "high", "top"], dtype=ord_dtype
            )
        }
    )

    # 0.9-style pickle without _unseen_summary_.
    m_old = _FeatureSensitiveFake().fit(X_tr, y_tr)
    state_09 = dict(vars(m_old))
    state_09.pop("_unseen_summary_", None)
    restored_09 = object.__new__(_FeatureSensitiveFake)
    restored_09.__setstate__(state_09)
    round_09 = pickle.loads(pickle.dumps(restored_09))
    _, warns_09 = _capture_lazy_warnings(lambda: round_09.predict(q))
    assert warns_09 == []
    np.testing.assert_allclose(
        round_09.last_predict_["ord"].to_numpy(),
        [np.nan, 0.0, np.nan, 1.0, np.nan],
        equal_nan=True,
    )

    # PR 1-style pickle with _unseen_summary_.ordered_categories set.
    m_pr1 = _FeatureSensitiveFake().fit(X_tr, y_tr)
    round_pr1 = pickle.loads(pickle.dumps(m_pr1))
    _, warns_pr1 = _capture_lazy_warnings(lambda: round_pr1.predict(q))
    assert len(warns_pr1) == 1
    assert "read as one step past the end" in str(warns_pr1[0].message)
    np.testing.assert_allclose(
        round_pr1.last_predict_["ord"].to_numpy(),
        [-1.0, 0.0, np.nan, 1.0, 2.0],
        equal_nan=True,
    )

    # PR 1-style pickle where an ordered column was marked nominal and still
    # recorded inside summary.ordered_categories must stay nominal (NaN).
    m_nom = _FeatureSensitiveFake(categorical_features=["ord"]).fit(X_tr, y_tr)
    old_summary = m_nom._unseen_summary_
    m_nom._unseen_summary_ = _unseen.ContextSummary(
        columns=old_summary.columns,
        lower=old_summary.lower,
        upper=old_summary.upper,
        ctx_low=old_summary.ctx_low,
        ctx_high=old_summary.ctx_high,
        active_indices=old_summary.active_indices,
        ordered_categories={0: pd.Index(declared)},
    )
    round_nom = pickle.loads(pickle.dumps(m_nom))
    _, warns_nom = _capture_lazy_warnings(lambda: round_nom.predict(q))
    assert len(warns_nom) == 1
    assert (
        "'ord': unseen categories ['mid', 'top', 'z0']"
        " (3/5 rows; read as missing)" in str(warns_nom[0].message)
    )
    np.testing.assert_allclose(
        round_nom.last_predict_["ord"].to_numpy(),
        [np.nan, 0.0, np.nan, 1.0, np.nan],
        equal_nan=True,
    )


def _table_reduce_frame() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(11)
    n = 24
    declared = ["z0", "lo", "mid", "high", "top"]
    ord_dtype = pd.CategoricalDtype(declared, ordered=True)
    X_tr = pd.DataFrame(
        {
            "x": rng.uniform(0.0, 1.0, size=n),
            "nom": pd.Categorical(["a", "b"] * (n // 2)),
            "ord": pd.Categorical(["lo", "high"] * (n // 2), dtype=ord_dtype),
            "curve": [np.linspace(0.0, 1.0, 8) + 0.1 * i for i in range(n)],
        }
    )
    y_tr = rng.normal(size=n)
    q = pd.DataFrame(
        {
            "x": [0.2, 0.4, 0.6, 0.8, 0.3, 0.5],
            "nom": pd.Categorical(
                ["a", "new_nom", "b", "a", np.nan, "b"],
                categories=["a", "b", "new_nom"],
            ),
            "ord": pd.Categorical(
                ["lo", "z0", "mid", "top", "alien", np.nan],
                categories=[*declared, "alien"],
                ordered=True,
            ),
            "curve": [np.linspace(0.0, 1.0, 8) + 0.1 * i for i in range(6)],
        }
    )
    return X_tr, y_tr, q


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_tabularizer_table_reduce_warns_ignored_for_unseen_levels(task):
    X_tr, y_num, q = _table_reduce_frame()
    y = (
        pd.Categorical(["c0", "c1"] * (len(y_num) // 2))
        if task == "classification"
        else y_num
    )
    tab = tabularizer.Tabularizer(
        columns={"curve": lazy.time.Statistics()},
        table="reduce",
        n_columns=4,
    )
    _, fit_warns = _capture_lazy_warnings(lambda: tab.fit(X_tr, y))
    assert not any(
        "outside the fitted context" in str(w.message) for w in fit_warns
    )
    assert tab.table_encoders_

    # Direct transform emits one combined warning for nominal and ordered.
    _, tr_warns = _capture_lazy_warnings(lambda: tab.transform(q))
    assert len(tr_warns) == 1
    msg = str(tr_warns[0].message)
    assert (
        "'nom': unseen categories ['new_nom']"
        " (1/6 rows; ignored by table encoding)" in msg
    )
    assert (
        "'ord': ordered categories absent from context ['mid', 'top', 'z0']"
        " (3/6 rows; ignored by table encoding) and outside declared order"
        " ['alien'] (1/6 rows; ignored by table encoding)" in msg
    )

    # NaN-only missing query stays silent.
    q_nan = q.iloc[[0]].copy()
    q_nan["nom"] = pd.Categorical([np.nan], categories=["a", "b"])
    q_nan["ord"] = pd.Categorical(
        [np.nan], categories=X_tr["ord"].cat.categories, ordered=True
    )
    _, nan_warns = _capture_lazy_warnings(lambda: tab.transform(q_nan))
    assert nan_warns == []

    # Pipeline emits one combined warning and keeps known rows unchanged.
    pipe = pipeline.make_pipeline(
        tabularizer.Tabularizer(
            columns={"curve": lazy.time.Statistics()},
            table="reduce",
            n_columns=4,
        ),
        _FeatureSensitiveFake(task=task),
    ).fit(X_tr, y)
    call = (
        (lambda p, f: p.predict_proba(f))
        if task == "classification"
        else (lambda p, f: p.predict(f))
    )
    pred_mixed, pipe_warns = _capture_lazy_warnings(lambda: call(pipe, q))
    assert len(pipe_warns) == 1
    p_msg = str(pipe_warns[0].message)
    assert "'nom':" in p_msg and "'ord':" in p_msg
    assert p_msg.count("ignored by table encoding") == 3
    q_known = q.copy()
    q_known["nom"] = pd.Categorical(
        ["a", "b", "b", "a", "a", "b"], categories=["a", "b"]
    )
    q_known["ord"] = pd.Categorical(
        ["lo", "high", "lo", "high", "lo", "high"],
        categories=X_tr["ord"].cat.categories,
        ordered=True,
    )
    pred_known, kw_warns = _capture_lazy_warnings(lambda: call(pipe, q_known))
    assert kw_warns == []
    np.testing.assert_array_equal(pred_mixed[[0]], pred_known[[0]])


def test_tabularizer_table_reduce_declared_cat_no_double_warn_and_pickle():
    rng = np.random.default_rng(12)
    n = 20
    cat_dtype = pd.CategoricalDtype(["a", "b", "unused"])
    X_tr = pd.DataFrame(
        {
            "x": rng.uniform(0.0, 1.0, size=n),
            "c": pd.Categorical(["a", "b"] * (n // 2), dtype=cat_dtype),
            "curve": [np.linspace(0.0, 1.0, 8) + 0.1 * i for i in range(n)],
        }
    )
    y_tr = rng.normal(size=n)
    tab = tabularizer.Tabularizer(
        columns={"curve": lazy.time.Statistics(), "c": "categorical"},
        table="reduce",
        n_columns=4,
    ).fit(X_tr, y_tr)
    assert tab.table_encoders_

    q = pd.DataFrame(
        {
            "x": [0.2, 0.4, 0.6],
            "c": pd.Categorical(
                ["a", "unused", "ghost"],
                categories=["a", "b", "unused", "ghost"],
            ),
            "curve": [np.linspace(0.0, 1.0, 8) + 0.1 * i for i in range(3)],
        }
    )
    _, warns = _capture_lazy_warnings(lambda: tab.transform(q))
    assert len(warns) == 1
    msg = str(warns[0].message)
    assert (
        "'c': unseen categories ['ghost'] (1/3 rows; read as missing);"
        " unseen categories ['unused'] (1/3 rows; ignored by table encoding)"
        in msg
    )
    assert msg.count("'ghost'") == 1
    assert msg.count("'unused'") == 1

    # Old pickle without _table_encoder_categories uses encoder.categories_.
    state = dict(vars(tab))
    state.pop("_table_encoder_categories", None)
    restored = object.__new__(tabularizer.Tabularizer)
    restored.__setstate__(state)
    roundtripped = pickle.loads(pickle.dumps(restored))
    _, old_warns = _capture_lazy_warnings(lambda: roundtripped.transform(q))
    assert len(old_warns) == 1
    old_msg = str(old_warns[0].message)
    assert "'ghost'" in old_msg and "read as missing" in old_msg
    assert "'unused'" in old_msg and "ignored by table encoding" in old_msg


def _all_missing_tab_frame():
    n = 12
    X_tr = pd.DataFrame(
        {
            "x": np.linspace(0.0, 1.0, n),
            "notes": [f"item text number {i}" for i in range(n)],
            "cat_empty": pd.Series([None] * n, dtype="category"),
            "cat_decl": pd.Categorical([None] * n, categories=["a", "b"]),
            "cat_ord": pd.Categorical(
                [None] * n, categories=["lo", "mid", "hi"], ordered=True
            ),
            "cat_obj": pd.Series([None] * n, dtype=object),
        }
    )
    y_tr = np.linspace(1.0, 10.0, n)
    q_nan = pd.DataFrame(
        {
            "x": [0.25, 0.75],
            "notes": ["item text number 0", "item text number 1"],
            "cat_empty": pd.Series([None, None], dtype="category"),
            "cat_decl": pd.Categorical([None, None], categories=["a", "b"]),
            "cat_ord": pd.Categorical(
                [None, None], categories=["lo", "mid", "hi"], ordered=True
            ),
            "cat_obj": pd.Series([None, None], dtype=object),
        }
    )
    q_val = pd.DataFrame(
        {
            "x": [0.25, 0.75],
            "notes": ["item text number 0", "item text number 1"],
            "cat_empty": pd.Categorical(["u", None], categories=["u"]),
            "cat_decl": pd.Categorical(
                ["a", "ghost"], categories=["a", "b", "ghost"]
            ),
            "cat_ord": pd.Categorical(
                ["lo", "extra"],
                categories=["lo", "mid", "hi", "extra"],
                ordered=True,
            ),
            "cat_obj": pd.Series(["w", None], dtype=object),
        }
    )
    return X_tr, y_tr, q_nan, q_val


def test_tabularizer_keep_all_missing_categorical_warns_on_values():
    X_tr, y_tr, q_nan, q_val = _all_missing_tab_frame()
    pipe = pipeline.make_pipeline(
        tabularizer.Tabularizer(
            columns={"notes": "text_hashing", "cat_obj": "categorical"},
            n_columns=4,
            table="keep",
        ),
        _FakeEstimator(),
    ).fit(X_tr, y_tr)
    ref, nan_warns = _capture_lazy_warnings(lambda: pipe.predict(q_nan))
    assert nan_warns == []
    got, val_warns = _capture_lazy_warnings(lambda: pipe.predict(q_val))
    assert len(val_warns) == 1
    msg = str(val_warns[0].message)
    assert "'remainder__cat_empty': unseen categories ['u']" in msg
    assert "'remainder__cat_decl': unseen categories ['a', 'ghost']" in msg
    assert (
        "'remainder__cat_ord': ordered categories absent from context ['lo']"
        in msg
    )
    assert "outside declared order ['extra']" in msg
    assert "'cat_obj': unseen categories ['w']" in msg
    np.testing.assert_array_equal(got, ref)


def test_tabularizer_reduce_all_missing_categorical_warns_ignored():
    X_tr, y_tr, q_nan, q_val = _all_missing_tab_frame()
    tab = tabularizer.Tabularizer(
        columns={"notes": "text_hashing"},
        n_columns=4,
        table="reduce",
    )
    pipe = pipeline.make_pipeline(tab, _FakeEstimator())
    with warnings.catch_warnings(record=True) as fit_warns:
        warnings.simplefilter("always", lazy.LazyWarning)
        pipe.fit(X_tr, y_tr)
    zero_msgs = [
        str(w.message)
        for w in fit_warns
        if issubclass(w.category, lazy.LazyWarning)
        and "0 encoded columns" in str(w.message)
    ]
    assert len(zero_msgs) == 4
    ref, nan_warns = _capture_lazy_warnings(lambda: pipe.predict(q_nan))
    assert nan_warns == []
    got, val_warns = _capture_lazy_warnings(lambda: pipe.predict(q_val))
    assert len(val_warns) == 1
    msg = str(val_warns[0].message)
    for expected in (
        "'cat_empty': unseen categories ['u'] (1/2 rows; ignored by table"
        " encoding)",
        "'cat_decl': unseen categories ['a', 'ghost'] (2/2 rows; ignored by"
        " table encoding)",
        "'cat_ord': ordered categories absent from context ['lo'] (1/2 rows;"
        " ignored by table encoding) and outside declared order ['extra']"
        " (1/2 rows; ignored by table encoding)",
        "'cat_obj': unseen categories ['w'] (1/2 rows; read as missing)",
    ):
        assert expected in msg
    assert "'cat_obj'" not in msg.replace(
        "'cat_obj': unseen categories ['w'] (1/2 rows; read as missing)", ""
    )
    np.testing.assert_array_equal(got, ref)


def test_tabularizer_reduce_only_all_missing_categorical_remainder():
    n = 12
    X_tr = pd.DataFrame(
        {
            "notes": [f"item text number {i}" for i in range(n)],
            "cat_empty": pd.Series([None] * n, dtype="category"),
        }
    )
    y_tr = np.linspace(1.0, 10.0, n)
    tab = tabularizer.Tabularizer(
        columns={"notes": "text_hashing"},
        n_columns=4,
        table="reduce",
    )
    with pytest.warns(lazy.LazyWarning, match="'cat_empty'.*0 encoded"):
        fit_out = tab.fit_transform(X_tr, y_tr)
    assert fit_out.shape[0] == n
    assert not tab.table_numeric_
    assert not tab.table_encoders_
    q_nan = pd.DataFrame(
        {
            "notes": ["item text number 0", "item text number 1"],
            "cat_empty": pd.Series([None, None], dtype="category"),
        }
    )
    ref, nan_warns = _capture_lazy_warnings(lambda: tab.transform(q_nan))
    assert nan_warns == []
    q_val = pd.DataFrame(
        {
            "notes": ["item text number 0", "item text number 1"],
            "cat_empty": pd.Categorical(["u", None], categories=["u"]),
        }
    )
    got, val_warns = _capture_lazy_warnings(lambda: tab.transform(q_val))
    assert len(val_warns) == 1
    assert (
        "'cat_empty': unseen categories ['u'] (1/2 rows; ignored by table"
        " encoding)" in str(val_warns[0].message)
    )
    pd.testing.assert_frame_equal(got, ref, check_exact=True)


def test_tabularizer_reduce_declared_all_missing_cat_no_double_warn():
    X_tr, y_tr, _, q_val = _all_missing_tab_frame()
    tab = tabularizer.Tabularizer(
        columns={
            "notes": "text_hashing",
            "cat_obj": "categorical",
            "cat_decl": "categorical",
        },
        n_columns=4,
        table="reduce",
    )
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always", lazy.LazyWarning)
        tab.fit(X_tr, y_tr)
    _, warns = _capture_lazy_warnings(lambda: tab.transform(q_val))
    assert len(warns) == 1
    msg = str(warns[0].message)
    assert (
        "'cat_obj': unseen categories ['w'] (1/2 rows; read as missing)" in msg
    )
    assert "'cat_obj'" not in msg.replace(
        "'cat_obj': unseen categories ['w'] (1/2 rows; read as missing)", ""
    )
    assert (
        "'cat_decl': unseen categories ['ghost'] (1/2 rows; read as missing);"
        " unseen categories ['a'] (1/2 rows; ignored by table encoding)" in msg
    )


def test_auto_lazy_model_all_missing_categorical_warns_on_values(monkeypatch):
    backend_fakes.install("tabicl", monkeypatch)
    monkeypatch.setitem(
        lazy.encoders.registry.DEFAULT_ENCODERS, "image", "image_statistics"
    )
    rng = np.random.default_rng(0)
    n = 12
    X_tr = pd.DataFrame(
        {
            "x": np.linspace(0.0, 1.0, n),
            "img": [
                rng.integers(0, 255, size=(6, 6, 3), dtype=np.uint8)
                for _ in range(n)
            ],
            "cat_empty": pd.Series([None] * n, dtype="category"),
            "cat_decl": pd.Categorical([None] * n, categories=["a", "b"]),
            "cat_obj": pd.Series([None] * n, dtype=object),
        }
    )
    y_tr = np.linspace(1.0, 10.0, n)
    model = lazy.LazyModel(
        "tabicl",
        device="cpu",
        progress=False,
        **backend_fakes.settings("tabicl"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        model.fit(X_tr, y_tr)
    assert "pipeline_" in vars(model)
    imgs_q = [
        rng.integers(0, 255, size=(6, 6, 3), dtype=np.uint8) for _ in range(2)
    ]
    q_nan = pd.DataFrame(
        {
            "x": [0.25, 0.75],
            "img": imgs_q,
            "cat_empty": pd.Series([None, None], dtype="category"),
            "cat_decl": pd.Categorical([None, None], categories=["a", "b"]),
            "cat_obj": pd.Series([None, None], dtype=object),
        }
    )
    ref, nan_warns = _capture_lazy_warnings(lambda: model.predict(q_nan))
    assert nan_warns == []
    q_val = pd.DataFrame(
        {
            "x": [0.25, 0.75],
            "img": imgs_q,
            "cat_empty": pd.Categorical(["u", None], categories=["u"]),
            "cat_decl": pd.Categorical(["a", None], categories=["a", "b"]),
            "cat_obj": pd.Series(["w", None], dtype=object),
        }
    )
    got, val_warns = _capture_lazy_warnings(lambda: model.predict(q_val))
    assert len(val_warns) == 1
    msg = str(val_warns[0].message)
    assert (
        "'cat_empty': unseen categories ['u'] (1/2 rows; read as missing)"
        in msg
    )
    assert (
        "'cat_decl': unseen categories ['a'] (1/2 rows; read as missing)" in msg
    )
    assert (
        "'cat_obj': unseen categories ['w'] (1/2 rows; read as missing)" in msg
    )
    np.testing.assert_array_equal(got, ref)
