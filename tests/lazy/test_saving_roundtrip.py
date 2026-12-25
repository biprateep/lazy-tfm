# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Fresh-process reload and offline missing-checkpoint tests (#753)."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import fakes
import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import lazy
from lazy import base
from lazy import distributions
from lazy import encoders
from lazy import grid as grid_lib
from lazy import text as text_mod
from lazy import time as time_mod
from lazy.encoders import _adaptive
from lazy.models import _hub
from lazy.models import _limix_source
from lazy.models import _members
from lazy.models import ensemble

_TESTS_DIR = str(pathlib.Path(__file__).resolve().parent)


def _hist_from_gaussians(
    edges: np.ndarray, means: np.ndarray, scale: float
) -> distributions.HistogramDistribution:
    cdf = stats.norm.cdf(edges[None, :], means[:, None], scale)
    return distributions.HistogramDistribution(edges, np.diff(cdf, axis=1))


class _RoundtripBaggedRegressor(base.BaseDensityRegressor):
    """Top-level picklable bagged Gaussian regressor with deterministic bags."""

    def __init__(
        self,
        offset: float = 0.0,
        scale: float = 0.6,
        bag_size: int | None = 18,
        n_bags: int = 3,
        random_state: int = 0,
    ):
        self.offset = offset
        self.scale = scale
        self.bag_size = bag_size
        self.n_bags = n_bags
        self.random_state = random_state

    def _fit(self, X, y):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        num = frame.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        num = np.nan_to_num(num, nan=0.0)
        self.n_context_ = int(num.shape[0])
        self.bag_rows_ = (
            self.n_context_
            if self.bag_size is None
            else min(self.bag_size, self.n_context_)
        )
        self.bags_ = _members.draw_bags(
            self.n_bags, self.bag_rows_, self.n_context_, self.random_state
        )
        counts = np.zeros(self.n_context_, dtype=np.int64)
        for bag in self.bags_:
            counts[bag] += 1
        self.context_counts_ = counts
        y_arr = np.asarray(y, dtype=float)
        self.native_grid_ = grid_lib.Grid.linear(
            float(y_arr.min()) - 4.0,
            float(y_arr.max()) + 4.0,
            120,
            normalization="histogram",
        )
        bag_means = [float(y_arr[b].mean()) for b in self.bags_]
        self.bag_bias_ = float(np.mean(bag_means))
        self.coef_ = np.linspace(0.4, -0.2, num.shape[1], dtype=float)

    def _predict_distribution(self, X):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        num = frame.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        num = np.nan_to_num(num, nan=0.0)
        means = self.bag_bias_ + self.offset + num @ self.coef_
        return _hist_from_gaussians(self.native_grid_.edges, means, self.scale)

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)

    def _default_grid(self):
        return self.native_grid_


class _RoundtripClassifier(base.BaseDensityRegressor):
    """Top-level picklable classifier respecting class order."""

    def __init__(self, bias: float = 0.0, temperature: float = 1.0):
        self.bias = bias
        self.temperature = temperature

    def _fit(self, X, y):
        raise NotImplementedError("classification only")

    def _predict_pdf(self, X, grid):
        raise NotImplementedError("classification only")

    def _fit_classes(self, X, y):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        num = frame.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        num = np.nan_to_num(num, nan=0.0)
        self.n_features_ = int(num.shape[1])
        self.n_classes_fit_ = int(len(np.unique(y)))
        self.feature_mean_ = num.mean(axis=0)

    def _predict_class_proba(self, X):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        num = frame.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        num = np.nan_to_num(num, nan=0.0)
        score = (num - self.feature_mean_).mean(axis=1) + self.bias
        offsets = np.linspace(-1.0, 1.0, self.n_classes_fit_, dtype=float)
        logits = (score[:, None] - offsets[None, :]) / self.temperature
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        return probs / probs.sum(axis=1, keepdims=True)


def _run_subprocess(code: str, env_overrides: dict[str, str] | None = None):
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        os.pathsep.join([_TESTS_DIR, prev_pp]) if prev_pp else _TESTS_DIR
    )
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )


def _mixed_regression_data():
    rng = np.random.default_rng(753)
    n = 60
    X = pd.DataFrame(
        {
            "x0": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "nom": pd.Categorical(rng.choice(["a", "b", "c"], size=n)),
            "ord": pd.Categorical(
                rng.choice(["low", "mid", "high"], size=n),
                categories=["low", "mid", "high"],
                ordered=True,
            ),
            "note": rng.choice(
                ["red fox", "blue jay", "green oak", "amber sky"], size=n
            ),
            "sig": [rng.normal(size=12) for _ in range(n)],
        }
    )
    y = (
        0.8 * X["x0"].to_numpy()
        - 0.5 * X["x1"].to_numpy()
        + rng.normal(0, 0.3, n)
    )
    return (
        X.iloc[:45].reset_index(drop=True),
        y[:45],
        X.iloc[45:].reset_index(drop=True),
        y[45:],
    )


def _assert_eval_close(a: pd.DataFrame, b: pd.DataFrame) -> None:
    assert list(a.columns) == list(b.columns)
    assert list(a.index) == list(b.index)
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]):
            np.testing.assert_allclose(
                a[col].to_numpy(dtype=float),
                b[col].to_numpy(dtype=float),
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )
        else:
            assert list(a[col]) == list(b[col])


def test_fresh_process_regression_reload_bags_schema_and_weights(tmp_path):
    X_tr, y_tr, X_te, y_te = _mixed_regression_data()
    tab = lazy.Tabularizer(
        {
            "note": text_mod.Hashing(n_features=6),
            "sig": time_mod.Statistics(),
        },
        n_columns=4,
        reducer="pca",
        table="reduce",
        statistics=False,
    )
    ens = ensemble.LazyEnsembleModel(
        [
            _RoundtripBaggedRegressor(
                offset=0.1, scale=0.5, bag_size=15, random_state=1
            ),
            _RoundtripBaggedRegressor(
                offset=-0.8, scale=1.2, bag_size=15, random_state=2
            ),
        ],
        pooling="linear",
        weights="auto",
        validation=3,
        random_state=7,
    )
    pipe = lazy.make_pipeline(tab, ens)
    pipe.fit(X_tr, y_tr)

    grid = grid_lib.Grid.linear(-5.0, 5.0, 64, normalization="histogram")
    pdf_ref = pipe.predict_pdf(X_te, y_grid=grid)
    q_ref = pipe.predict_quantiles(X_te, [0.1, 0.5, 0.9])
    eval_ref = pipe.evaluate(X_te, y_te)
    fitted_ens = pipe.steps[-1][1]
    w_ref = np.asarray(fitted_ens.weights_, dtype=np.float64)
    bags_ref = [
        np.asarray(b, dtype=np.int64) for b in fitted_ens.estimators_[0].bags_
    ]
    counts_ref = np.asarray(
        fitted_ens.estimators_[0].context_counts_, dtype=np.int64
    )
    cols_ref = list(pipe[0].transform(X_te).columns)

    model_path = tmp_path / "reg_pipe.joblib"
    data_path = tmp_path / "reg_data.joblib"
    out_path = tmp_path / "reg_out.joblib"
    joblib.dump(pipe, model_path)
    joblib.dump((X_te, y_te, grid), data_path)

    _run_subprocess(
        f"""
import joblib
pipe = joblib.load({str(model_path)!r})
X_te, y_te, grid = joblib.load({str(data_path)!r})
ens = pipe.steps[-1][1]
joblib.dump({{
    "pdf": pipe.predict_pdf(X_te, y_grid=grid),
    "q": pipe.predict_quantiles(X_te, [0.1, 0.5, 0.9]),
    "eval": pipe.evaluate(X_te, y_te),
    "weights": ens.weights_,
    "prov": ens.weight_provenance_,
    "bags": ens.estimators_[0].bags_,
    "counts": ens.estimators_[0].context_counts_,
    "cols": list(pipe[0].transform(X_te).columns),
}}, {str(out_path)!r})
"""
    )
    got = joblib.load(out_path)
    np.testing.assert_allclose(got["weights"], w_ref, rtol=0.0, atol=1e-15)
    prov_ref = fitted_ens.weight_provenance_
    prov_got = got["prov"]
    assert prov_got.mode == prov_ref.mode
    assert prov_got.objective == prov_ref.objective
    assert prov_got.pooling == prov_ref.pooling
    assert prov_got.n_rows == prov_ref.n_rows
    assert prov_got.member_losses == prov_ref.member_losses
    assert prov_got.learned_loss == prov_ref.learned_loss
    assert prov_got.equal_loss == prov_ref.equal_loss
    assert prov_got.split.kind == prov_ref.split.kind
    assert prov_got.split.n_rows == prov_ref.split.n_rows
    assert prov_got.split.n_splits == prov_ref.split.n_splits
    np.testing.assert_array_equal(
        prov_got.split.covered_rows, prov_ref.split.covered_rows
    )
    np.testing.assert_array_equal(
        prov_got.split.uncovered_rows, prov_ref.split.uncovered_rows
    )
    assert got["cols"] == cols_ref
    for b_got, b_ref in zip(got["bags"], bags_ref, strict=True):
        np.testing.assert_array_equal(b_got, b_ref)
    np.testing.assert_array_equal(got["counts"], counts_ref)
    np.testing.assert_allclose(got["pdf"], pdf_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got["q"], q_ref, rtol=1e-12, atol=1e-12)
    _assert_eval_close(got["eval"], eval_ref)


@pytest.mark.parametrize("ordered", [False, True])
def test_fresh_process_classification_reload_order_and_weights(
    tmp_path, ordered
):
    rng = np.random.default_rng(754 + int(ordered))
    n = 60
    X = pd.DataFrame({"x0": rng.normal(size=n), "x1": rng.normal(size=n)})
    cats = ["low", "mid", "high"]
    y = pd.Categorical(
        rng.choice(cats, size=n), categories=cats, ordered=ordered
    )
    X_tr, y_tr = X.iloc[:45].reset_index(drop=True), y[:45]
    X_te, y_te = X.iloc[45:].reset_index(drop=True), y[45:]

    ens = ensemble.LazyEnsembleModel(
        [
            _RoundtripClassifier(bias=0.0, temperature=0.8),
            _RoundtripClassifier(bias=0.6, temperature=1.5),
        ],
        pooling="linear",
        weights="auto",
        validation=3,
        random_state=11,
    )
    ens.fit(X_tr, y_tr)
    proba_ref = ens.predict_proba(X_te)
    eval_ref = ens.evaluate(X_te, y_te)

    model_path = tmp_path / f"clf_{int(ordered)}.joblib"
    data_path = tmp_path / f"clf_data_{int(ordered)}.joblib"
    out_path = tmp_path / f"clf_out_{int(ordered)}.joblib"
    joblib.dump(ens, model_path)
    joblib.dump((X_te, y_te), data_path)

    _run_subprocess(
        f"""
import joblib
ens = joblib.load({str(model_path)!r})
X_te, y_te = joblib.load({str(data_path)!r})
joblib.dump({{
    "classes": list(ens.classes_),
    "ordered": bool(ens.ordered_),
    "weights": ens.weights_,
    "proba": ens.predict_proba(X_te),
    "eval": ens.evaluate(X_te, y_te),
}}, {str(out_path)!r})
"""
    )
    got = joblib.load(out_path)
    assert got["classes"] == list(ens.classes_) == cats
    assert got["ordered"] is bool(ens.ordered_) is ordered
    np.testing.assert_allclose(
        got["weights"], ens.weights_, rtol=0.0, atol=1e-15
    )
    np.testing.assert_allclose(got["proba"], proba_ref, rtol=1e-12, atol=1e-12)
    _assert_eval_close(got["eval"], eval_ref)


def test_fresh_process_adaptive_reducer_reload(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    fakes.install("tabpfn", monkeypatch)
    monkeypatch.setattr(_adaptive, "improves", lambda losses, floor: True)
    rng = np.random.default_rng(756)
    n_tr, n_te = 90, 20
    curves = rng.normal(size=(n_tr + n_te, 6))
    X = pd.DataFrame(
        {
            "curve": [c.reshape(1, 1, 6) for c in curves],
            "number": rng.normal(size=n_tr + n_te),
        }
    )
    y = (
        np.sin(2.0 * curves[:, 0])
        + curves[:, 1] ** 2
        + 0.05 * rng.normal(size=n_tr + n_te)
    )
    X_tr, y_tr = X.iloc[:n_tr].reset_index(drop=True), y[:n_tr]
    X_te, y_te = X.iloc[n_tr:].reset_index(drop=True), y[n_tr:]

    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        n_columns=3,
        reducer=encoders.AdaptiveReducer(
            n_steps=3, learning_rate=1e-2, random_state=0
        ),
        table="reduce",
        statistics=False,
    )
    model = lazy.LazyModel(
        "tabpfn",
        n_estimators=2,
        device="cpu",
        progress=False,
        kv_cache=False,
        transforms=("none",),
        feature_shuffle=False,
        outlier_threshold=None,
    )
    pipe = lazy.make_pipeline(tab, model).fit(X_tr, y_tr)
    assert pipe[0].kept_ == "network"
    assert pipe[0].network_ is not None

    grid = grid_lib.Grid.linear(-3.0, 5.0, 64, normalization="histogram")
    trans_ref = pipe[0].transform(X_te)
    pdf_ref = pipe.predict_pdf(X_te, y_grid=grid)
    q_ref = pipe.predict_quantiles(X_te, [0.1, 0.5, 0.9])
    eval_ref = pipe.evaluate(X_te, y_te)

    model_path = tmp_path / "adaptive.joblib"
    data_path = tmp_path / "adaptive_data.joblib"
    out_path = tmp_path / "adaptive_out.joblib"
    joblib.dump(pipe, model_path)
    joblib.dump((X_te, y_te, grid), data_path)

    _run_subprocess(
        f"""
import fakes, joblib, pytest
mp = pytest.MonkeyPatch()
try:
    fakes.install("tabpfn", mp)
    pipe = joblib.load({str(model_path)!r})
    X_te, y_te, grid = joblib.load({str(data_path)!r})
    joblib.dump({{
        "kept": pipe[0].kept_,
        "trans": pipe[0].transform(X_te),
        "pdf": pipe.predict_pdf(X_te, y_grid=grid),
        "q": pipe.predict_quantiles(X_te, [0.1, 0.5, 0.9]),
        "eval": pipe.evaluate(X_te, y_te),
    }}, {str(out_path)!r})
finally:
    mp.undo()
"""
    )
    got = joblib.load(out_path)
    assert got["kept"] == "network"
    pd.testing.assert_frame_equal(
        got["trans"], trans_ref, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(got["pdf"], pdf_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got["q"], q_ref, rtol=1e-12, atol=1e-12)
    _assert_eval_close(got["eval"], eval_ref)


@pytest.mark.parametrize("ordered", [False, True])
def test_fresh_process_calibrated_classifier_reload(tmp_path, ordered):
    rng = np.random.default_rng(757 + int(ordered))
    n = 90
    X = pd.DataFrame({"x0": rng.normal(size=n), "x1": rng.normal(size=n)})
    cats = ["low", "mid", "high"]
    y = pd.Categorical(
        rng.choice(cats, size=n), categories=cats, ordered=ordered
    )
    X_tr, y_tr = X.iloc[:45].reset_index(drop=True), y[:45]
    X_cal, y_cal = X.iloc[45:60].reset_index(drop=True), y[45:60]
    X_conf, y_conf = X.iloc[60:75].reset_index(drop=True), y[60:75]
    X_te, y_te = X.iloc[75:].reset_index(drop=True), y[75:]

    inner = ensemble.LazyEnsembleModel(
        [
            _RoundtripClassifier(bias=0.0, temperature=0.8),
            _RoundtripClassifier(bias=0.6, temperature=1.5),
        ],
        pooling="linear",
        weights="auto",
        validation=3,
        random_state=11,
    )
    cal = lazy.CalibratedClassifier(
        inner, method="temperature", conformal="lac"
    )
    cal.fit(X_tr, y_tr).calibrate(
        X_cal, y_cal, X_conformal=X_conf, y_conformal=y_conf
    )
    w_ref = np.asarray(cal.estimator_.weights_, dtype=np.float64)
    proba_ref = cal.predict_proba(X_te)
    set_ref = cal.predict_set(X_te, coverage=0.8)
    eval_ref = cal.evaluate(X_te, y_te)

    model_path = tmp_path / f"cal_clf_{int(ordered)}.joblib"
    data_path = tmp_path / f"cal_clf_data_{int(ordered)}.joblib"
    out_path = tmp_path / f"cal_clf_out_{int(ordered)}.joblib"
    joblib.dump(cal, model_path)
    joblib.dump((X_te, y_te), data_path)

    _run_subprocess(
        f"""
import joblib
cal = joblib.load({str(model_path)!r})
X_te, y_te = joblib.load({str(data_path)!r})
joblib.dump({{
    "classes": list(cal.classes_),
    "ordered": bool(cal.ordered_),
    "weights": cal.estimator_.weights_,
    "proba": cal.predict_proba(X_te),
    "sets": cal.predict_set(X_te, coverage=0.8),
    "eval": cal.evaluate(X_te, y_te),
}}, {str(out_path)!r})
"""
    )
    got = joblib.load(out_path)
    assert got["classes"] == list(cal.classes_) == cats
    assert got["ordered"] is bool(cal.ordered_) is ordered
    np.testing.assert_allclose(got["weights"], w_ref, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(got["proba"], proba_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(got["sets"], set_ref)
    _assert_eval_close(got["eval"], eval_ref)


def test_fresh_process_config_roundtrip_excludes_context_and_weights(tmp_path):
    est = lazy.make_pipeline(
        lazy.Tabularizer(
            {
                "note": text_mod.Hashing(n_features=6),
                "sig": time_mod.Statistics(),
            },
            n_columns=4,
            reducer="pca",
            table="reduce",
            statistics=False,
        ),
        lazy.LazyModel(
            "causilo",
            version="v1.0",
            n_estimators=2,
            device="cpu",
            random_state=3,
        ),
    )
    cfg = lazy.to_config(est)
    cfg_text = json.dumps(cfg, allow_nan=False)
    assert "red fox" not in cfg_text
    assert "weights_" not in cfg_text
    assert "context_" not in cfg_text

    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(cfg_text, encoding="utf-8")
    out_path = tmp_path / "cfg_check.json"
    _run_subprocess(
        f"""
import json, lazy
with open({str(cfg_path)!r}, encoding="utf-8") as f:
    rebuilt = lazy.from_config(json.load(f))
assert lazy.to_config(rebuilt) == json.loads({cfg_text!r})
with open({str(out_path)!r}, "w", encoding="utf-8") as f:
    json.dump({{"ok": True}}, f)
"""
    )
    assert json.loads(out_path.read_text(encoding="utf-8")) == {"ok": True}


def test_fresh_process_reloaded_model_predict_missing_checkpoint_error(
    tmp_path, monkeypatch
):
    pytest.importorskip("causilo")
    pytest.importorskip("torch")
    fakes.install("causilo", monkeypatch)
    rng = np.random.default_rng(758)
    X_tr = pd.DataFrame(rng.normal(size=(25, 3)), columns=["a", "b", "c"])
    y_tr = (
        1.5 * X_tr["a"].to_numpy()
        - 0.5 * X_tr["b"].to_numpy()
        + rng.normal(0, 0.2, 25)
    )
    X_te = pd.DataFrame(rng.normal(size=(5, 3)), columns=["a", "b", "c"])
    model = lazy.LazyModel(
        "causilo",
        version="v1.0",
        n_estimators=1,
        device="cpu",
        random_state=0,
        progress=False,
    ).fit(X_tr, y_tr)
    model_path = tmp_path / "causilo_unpatched.joblib"
    data_path = tmp_path / "causilo_unpatched_X.joblib"
    joblib.dump(model, model_path)
    joblib.dump(X_te, data_path)

    empty_hf = tmp_path / "empty_hf"
    empty_hf.mkdir()
    spec = _hub.get_checkpoint("causilo", "v1.0")
    proc = _run_subprocess(
        f"""
import joblib, sys
model = joblib.load({str(model_path)!r})
X_te = joblib.load({str(data_path)!r})
try:
    model.predict(X_te)
except FileNotFoundError as exc:
    msg = str(exc)
    assert {spec.repo_id!r} in msg, msg
    assert {spec.revision!r} in msg, msg
    assert {f"lazy download {spec.key}"!r} in msg, msg
    sys.exit(0)
raise SystemExit("expected FileNotFoundError")
""",
        env_overrides={
            "HF_HOME": str(empty_hf),
            "HUGGINGFACE_HUB_CACHE": str(empty_hf / "hub"),
        },
    )
    assert proc.returncode == 0


@pytest.mark.checkpoint
@pytest.mark.skipif(
    not lazy.is_cached("causilo", "v1.0"),
    reason="causilo:v1.0 checkpoint not cached locally",
)
def test_fresh_process_cached_causilo_reload_offline(tmp_path):
    rng = np.random.default_rng(755)
    X_tr = pd.DataFrame(rng.normal(size=(25, 3)), columns=["a", "b", "c"])
    y_tr = (
        1.5 * X_tr["a"].to_numpy()
        - 0.5 * X_tr["b"].to_numpy()
        + rng.normal(0, 0.2, 25)
    )
    X_te = pd.DataFrame(rng.normal(size=(8, 3)), columns=["a", "b", "c"])
    y_te = 1.5 * X_te["a"].to_numpy() - 0.5 * X_te["b"].to_numpy()

    model = lazy.LazyModel(
        "causilo",
        version="v1.0",
        n_estimators=2,
        bag_size=15,
        device="cpu",
        random_state=0,
        progress=False,
    ).fit(X_tr, y_tr)
    grid = grid_lib.Grid.linear(-5.0, 5.0, 64, normalization="histogram")
    pdf_ref = model.predict_pdf(X_te, y_grid=grid)
    eval_ref = model.evaluate(X_te, y_te)
    counts_ref = np.asarray(model.context_.inclusion_counts, dtype=np.int64)

    model_path = tmp_path / "causilo.joblib"
    data_path = tmp_path / "causilo_data.joblib"
    out_path = tmp_path / "causilo_out.joblib"
    joblib.dump(model, model_path)
    joblib.dump((X_te, y_te, grid), data_path)

    _run_subprocess(
        f"""
import joblib
m = joblib.load({str(model_path)!r})
X_te, y_te, grid = joblib.load({str(data_path)!r})
joblib.dump({{
    "pdf": m.predict_pdf(X_te, y_grid=grid),
    "eval": m.evaluate(X_te, y_te),
    "counts": m.context_.inclusion_counts,
}}, {str(out_path)!r})
"""
    )
    got = joblib.load(out_path)
    np.testing.assert_array_equal(got["counts"], counts_ref)
    np.testing.assert_allclose(got["pdf"], pdf_ref, rtol=1e-12, atol=1e-12)
    _assert_eval_close(got["eval"], eval_ref)


@pytest.mark.parametrize(
    "spec_key",
    ["tabpfn:v3.5", "tabicl:v2", "text:e5-small-v2", "time:chronos-2"],
)
def test_fresh_process_missing_checkpoint_error_offline(tmp_path, spec_key):
    empty_hf = tmp_path / "hf_home"
    empty_hf.mkdir()
    spec = _hub.get_checkpoint(spec_key)
    proc = _run_subprocess(
        f"""
import sys
from lazy.models import _hub
spec = _hub.get_checkpoint({spec_key!r})
try:
    spec.download(local_files_only=True)
except FileNotFoundError as exc:
    msg = str(exc)
    assert {spec.repo_id!r} in msg, msg
    assert {spec.revision!r} in msg, msg
    assert {f"lazy download {spec.key}"!r} in msg, msg
    sys.exit(0)
raise SystemExit("expected FileNotFoundError")
""",
        env_overrides={
            "HF_HOME": str(empty_hf),
            "HUGGINGFACE_HUB_CACHE": str(empty_hf / "hub"),
        },
    )
    assert proc.returncode == 0


def test_missing_limix_source_error_names_repo_commit_and_command(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("LAZY_LIMIX_SRC", raising=False)
    monkeypatch.delenv("LIMIX_SRC", raising=False)
    monkeypatch.setattr(_limix_source.SOURCE, "_installed", lambda: None)
    monkeypatch.setattr(
        _limix_source.SOURCE, "cache_dir", lambda: tmp_path / "limix"
    )
    with pytest.raises(ImportError) as exc_info:
        _limix_source.SOURCE.locate(download=False)
    msg = str(exc_info.value)
    assert _limix_source.SOURCE.repository in msg
    assert _limix_source.SOURCE.commit in msg
    assert 'lazy.download_checkpoint("limix")' in msg
