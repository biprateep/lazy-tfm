# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for unseen-category and far-outside-numeric LazyWarning checks."""

from __future__ import annotations

import contextvars
import copy
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn import decomposition

import lazy
from lazy import _inputs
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


def test_ordered_items_two_and_three_combined_without_code_change():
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

    # Confirm PR 1 keeps remove_unused_categories() codes untouched.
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
    expected_codes = _inputs.numeric_frame(q, True, m.categories_)
    _, warns = _capture_lazy_warnings(lambda: m.predict(q))
    assert len(warns) == 1
    msg = str(warns[0].message)
    assert (
        "ordered categories absent from context ['top']"
        " (1/5 rows; read as missing)" in msg
    )
    assert "outside declared order ['ultra'] (1/5 rows; read as missing)" in msg
    assert "far outside" not in msg
    pd.testing.assert_frame_equal(m.last_predict_, expected_codes)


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
