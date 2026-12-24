# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline unit tests for ``benchmarks/reducer_study.py`` (#455)."""

from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any

import fakes
import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import linear_model
from sklearn import metrics as sk_metrics

import lazy
from lazy import _multabench
from lazy import encoders

BENCH_DIR = pathlib.Path(__file__).resolve().parents[2] / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import _common  # noqa: E402
import budget_study  # noqa: E402
import reducer_study as study_mod  # noqa: E402


class _LinearGaussianFake(sklearn_base.BaseEstimator):
    def __init__(self) -> None:
        self.grid_ = np.linspace(-6.0, 6.0, 241)
        self.n_features_in_ = 0

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        return {"version": "lin-v1"}

    def _clean(self, X: pd.DataFrame) -> np.ndarray[Any, Any]:
        arr = X.to_numpy(dtype=np.float64, copy=True)
        bad = ~np.isfinite(arr)
        if bool(bad.any()):
            arr[bad] = np.take(self.col_mean_, np.nonzero(bad)[1])
        return arr

    def fit(self, X: pd.DataFrame, y: Any) -> _LinearGaussianFake:
        arr = X.to_numpy(dtype=np.float64, copy=True)
        mu = np.nanmean(arr, axis=0)
        self.col_mean_ = np.where(np.isfinite(mu), mu, 0.0)
        arr = self._clean(X)
        y_arr = np.asarray(y, dtype=np.float64)
        self.model_ = linear_model.Ridge(alpha=1.0).fit(arr, y_arr)
        resid = y_arr - self.model_.predict(arr)
        self.sigma_ = float(max(np.std(resid), 0.1))
        self.n_features_in_ = int(arr.shape[1])
        return self

    def predict_proba(
        self, X: pd.DataFrame, y_grid: Any = None
    ) -> np.ndarray[Any, Any]:
        del y_grid
        mu = self.model_.predict(self._clean(X))[:, None]
        raw = np.exp(-0.5 * ((self.grid_[None, :] - mu) / self.sigma_) ** 2)
        return raw / np.trapezoid(raw, self.grid_, axis=1)[:, None]


def test_planted_signal_ridge_recovers_low_variance_and_crps() -> None:
    rng = np.random.default_rng(101)
    n_tr, n_te, dim = 512, 256, 256
    n_tot = n_tr + n_te
    base, diff = rng.normal(size=n_tot), rng.normal(size=n_tot)
    emb = np.column_stack(
        [
            rng.normal(size=(n_tot, dim - 2)),
            base + 0.14 * diff,
            base - 0.14 * diff,
        ]
    )
    y = diff + 0.05 * rng.normal(size=n_tot)
    X = pd.DataFrame({f"tab_{i}": rng.normal(size=n_tot) for i in range(8)})
    X["emb"] = pd.Series(list(emb), dtype=object)
    X_tr, X_te, y_tr, y_te = X.iloc[:n_tr], X.iloc[n_tr:], y[:n_tr], y[n_tr:]
    cols = {"emb": budget_study._FixedEmbeddingEncoder(width=dim)}

    ridge_tab = study_mod.CrossFittedRidgeTabularizer(cols, random_state=0)
    ridge_tab.fit_transform(X_tr, y_tr)
    r2_ridge = float(
        sk_metrics.r2_score(y_te, ridge_tab.transform(X_te)["ridge__emb"])
    )
    pca_tab = lazy.Tabularizer(cols, random_state=0)
    r2_pca = budget_study._probe_r2(
        pca_tab.fit_transform(X_tr, y_tr), y_tr, pca_tab.transform(X_te), y_te
    )
    assert r2_ridge >= 0.80
    assert r2_pca < 0.25

    p_def = study_mod.build_estimator(
        "default", cols, _LinearGaussianFake(), seed=0
    ).fit(X_tr, y_tr)
    p_rid = study_mod.build_estimator(
        "ridge_columns", cols, _LinearGaussianFake(), seed=0
    ).fit(X_tr, y_tr)
    assert (
        _common.score(p_rid, X_te, y_te)["crps"]
        < 0.6 * _common.score(p_def, X_te, y_te)["crps"]
    )


class _PartialNaNEncoder:
    def fit(self, series: pd.Series) -> _PartialNaNEncoder:
        del series
        return self

    def transform(self, series: pd.Series) -> np.ndarray[Any, Any]:
        return np.stack([np.asarray(v, dtype=np.float64) for v in series])


def test_cross_fitted_ridge_no_target_leakage_and_missing_items() -> None:
    rng = np.random.default_rng(7)
    n_tr, n_te, w = 80, 20, 24
    tr_emb: list[Any] = [rng.normal(size=w) for _ in range(n_tr)]
    te_emb: list[Any] = [rng.normal(size=w) for _ in range(n_te)]
    y_tr = np.array([v[0] - 0.5 * v[1] for v in tr_emb]) + 0.1 * rng.normal(
        size=n_tr
    )
    tr_emb[3] = tr_emb[25] = te_emb[5] = None
    idx_tr = np.arange(100, 100 + n_tr)
    idx_te = np.arange(500, 500 + n_te)
    X_tr = pd.DataFrame(
        {
            "f0": rng.normal(size=n_tr),
            "emb": pd.Series(tr_emb, index=idx_tr, dtype=object),
        },
        index=idx_tr,
    )
    X_te = pd.DataFrame(
        {
            "f0": rng.normal(size=n_te),
            "emb": pd.Series(te_emb, index=idx_te, dtype=object),
        },
        index=idx_te,
    )
    cols = {"emb": budget_study._FixedEmbeddingEncoder(width=w)}
    tab = study_mod.CrossFittedRidgeTabularizer(
        cols, n_splits=5, random_state=0
    )
    Z_orig = tab.fit_transform(X_tr, y_tr)
    p_orig = tab.transform(X_te)

    assert list(Z_orig.index) == list(X_tr.index)
    assert list(p_orig.index) == list(X_te.index)
    assert np.isnan(Z_orig.iloc[3]["ridge__emb"])
    assert np.isnan(Z_orig.iloc[25]["ridge__emb"])
    assert np.isnan(p_orig.iloc[5]["ridge__emb"])
    obs_tr = np.array([i not in (3, 25) for i in range(n_tr)])
    obs_te = np.array([i != 5 for i in range(n_te)])
    assert np.all(np.isfinite(Z_orig["ridge__emb"].to_numpy()[obs_tr]))
    assert np.all(np.isfinite(p_orig["ridge__emb"].to_numpy()[obs_te]))

    for row_i in (0, 7, 19, 42):
        y_pert = y_tr.copy()
        y_pert[row_i] += 1e6
        tp = study_mod.CrossFittedRidgeTabularizer(
            cols, n_splits=5, random_state=0
        )
        Z_pert = tp.fit_transform(X_tr, y_pert)
        p_pert = tp.transform(X_te)
        assert float(Z_pert.iloc[row_i]["ridge__emb"]) == float(
            Z_orig.iloc[row_i]["ridge__emb"]
        )
        diff = np.abs(
            p_pert["ridge__emb"].to_numpy()[obs_te]
            - p_orig["ridge__emb"].to_numpy()[obs_te]
        )
        assert float(np.max(diff)) > 1.0

    part = rng.normal(size=(20, 4))
    part[0, 1] = np.nan
    part[2, :] = np.nan
    y_part = rng.normal(size=20)
    y_part[4] = np.nan
    arr = study_mod._encode_column(
        _PartialNaNEncoder(), pd.Series(list(part), dtype=object)
    )
    preds = study_mod._predict_ridge(
        study_mod._fit_ridge(
            arr, y_part, np.asarray(study_mod.DEFAULT_RIDGE_ALPHAS)
        ),
        arr,
    )
    assert np.isfinite(preds[0])
    assert np.isnan(preds[2])
    assert np.isfinite(preds[4])

    est = study_mod.build_estimator(
        "adaptive_current", cols, _LinearGaussianFake(), seed=17
    )
    assert isinstance(est[0].reducer, encoders.AdaptiveReducer)
    assert est[0].reducer.random_state == 17
    with pytest.raises(ValueError, match="Unknown arm"):
        study_mod.build_estimator("bogus", cols, _LinearGaussianFake(), seed=0)


class _CountingCachedEncoder(encoders.BaseEncoder):
    modality = "text"
    encode_calls = 0

    def __init__(
        self, width: int = 6, *, batch_size: int = 64, cache: bool | str = False
    ) -> None:
        self.width = width
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        return int(self.width)

    def _encode(self, items: Any) -> np.ndarray[Any, Any]:
        type(self).encode_calls += len(items)
        return np.stack(
            [np.asarray(it, dtype=np.float64).ravel() for it in items]
        )


def test_runner_preencode_rotation_splits_fallback_and_resume(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("tabpfn")
    fakes.install("tabpfn", monkeypatch)

    real_reducer = encoders.AdaptiveReducer
    monkeypatch.setattr(
        encoders,
        "AdaptiveReducer",
        lambda **kw: real_reducer(
            n_steps=2, validate_first=1, patience=1, query_size=8, **kw
        ),
    )
    monkeypatch.setattr(_common, "check_backends", lambda *a, **kw: None)
    monkeypatch.setattr(budget_study, "_check_encoder_caches", lambda **_: None)
    monkeypatch.setattr(_common, "set_gpu_memory_limit", lambda *_: None)
    monkeypatch.setattr(
        _common, "setup", lambda *a, **kw: {"commit": "fakeabc", "machine": "t"}
    )
    monkeypatch.setattr(
        _common, "model_identity", lambda spec, p: ("tabpfn", "v3.5", "{}")
    )
    monkeypatch.setattr(
        _common,
        "make_model",
        lambda spec, p, seed, task="regression": lazy.LazyModel(
            "tabpfn",
            version="v3.5",
            n_estimators=2,
            device="cpu",
            progress=False,
            transforms=("none",),
            outlier_threshold=None,
            random_state=seed,
        ),
    )
    calls = 0

    def _toggle_improves(losses: Any, floor: Any) -> bool:
        nonlocal calls
        del losses, floor
        calls += 1
        return calls % 2 == 1

    monkeypatch.setattr(encoders._adaptive, "improves", _toggle_improves)

    def _fake_load(
        table_name: str, data_home: str | None, *, images: bool = True
    ) -> tuple[pd.DataFrame, np.ndarray[Any, Any], dict[str, str]]:
        del table_name, data_home, images
        rng = np.random.default_rng(11)
        n = 80
        X = pd.DataFrame(
            {
                "f0": rng.normal(size=n),
                "f1": rng.normal(size=n),
                "txt": pd.Series(
                    [list(rng.normal(size=6)) for _ in range(n)], dtype=object
                ),
            }
        )
        return X, rng.normal(size=n), {"txt": "text"}

    cache_dir = str(tmp_path / "emb_cache")
    _CountingCachedEncoder.encode_calls = 0
    monkeypatch.setattr(study_mod, "_load_multabench_cached", _fake_load)
    monkeypatch.setattr(
        study_mod,
        "_build_column_encoders",
        lambda mods: {
            k: _CountingCachedEncoder(width=6, cache=cache_dir) for k in mods
        },
    )
    orig_fit = study_mod._fit_and_score_row
    rec: list[dict[str, Any]] = []

    def _spy(**kw: Any) -> dict[str, Any]:
        before = _CountingCachedEncoder.encode_calls
        out = orig_fit(**kw)
        rec.append(
            {
                "arm": str(kw["arm"]),
                "seed": int(kw["seed"]),
                "tr": tuple(int(i) for i in kw["train"][0].index),
                "te": tuple(int(i) for i in kw["test"][0].index),
                "delta": _CountingCachedEncoder.encode_calls - before,
            }
        )
        return out

    monkeypatch.setattr(study_mod, "_fit_and_score_row", _spy)
    out_csv = tmp_path / "reducer.csv"
    argv = [
        "--stage",
        "pilot",
        "--tables",
        "toy_tbl",
        "--arms",
        *study_mod.BASELINE_ARMS,
        "--models",
        "tabpfn:v3.5",
        "--folds",
        "0",
        "1",
        "--context-sizes",
        "32",
        "--max-test",
        "16",
        "--n-refits",
        "2",
        "--seed",
        "5",
        "--out",
        str(out_csv),
    ]
    study_mod.main(argv)

    assert _CountingCachedEncoder.encode_calls > 0
    assert len(rec) == 16
    assert all(r["delta"] == 0 for r in rec)
    n_arms = len(study_mod.BASELINE_ARMS)
    first_arms = []
    for slot in range(4):
        chunk = rec[slot * n_arms : (slot + 1) * n_arms]
        first_arms.append(chunk[0]["arm"])
        assert {r["arm"] for r in chunk} == set(study_mod.BASELINE_ARMS)
        assert len({r["seed"] for r in chunk}) == 1
        assert len({r["tr"] for r in chunk}) == 1
        assert len({r["te"] for r in chunk}) == 1
    assert first_arms == list(study_mod.BASELINE_ARMS)

    df = study_mod.read_results_csv(out_csv)
    assert len(df) == 16 and bool((df["error"].str.strip() == "").all())
    cur = df.loc[df["arm"] == study_mod.CURRENT_NETWORK]
    assert set(cur["kept"].unique()) == {"network", "default"}
    assert np.all(
        cur["used_fallback"].to_numpy()
        == (cur["kept"] == "default").astype(float).to_numpy()
    )
    assert np.all(np.isfinite(cur["best_step"].to_numpy()))
    other = df.loc[df["arm"] != study_mod.CURRENT_NETWORK]
    assert bool((other["kept"] == "").all())
    assert bool(other["used_fallback"].isna().all())

    rec.clear()
    study_mod.main([*argv, "--resume"])
    assert not rec and len(study_mod.read_results_csv(out_csv)) == 16

    idx = argv.index("--n-refits") + 1
    with pytest.raises(ValueError, match="refusing to resume"):
        study_mod.main([*argv[:idx], "3", *argv[idx + 1 :], "--resume"])

    raw = pd.read_csv(out_csv, dtype=str, keep_default_na=False)
    raw.loc[0, ["error", "crps"]] = ["transient", ""]
    raw.to_csv(out_csv, index=False)
    rec.clear()
    study_mod.main([*argv, "--resume", "--retry-errors"])
    assert len(rec) == 1
    fixed = study_mod.read_results_csv(out_csv)
    assert len(fixed) == 16 and bool((fixed["error"].str.strip() == "").all())


def test_dry_run_pilot_and_selection_offline(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("torch")
    data_home = tmp_path / "data"
    rng = np.random.default_rng(0)
    for name in study_mod.SELECTION_TABLES:
        tbl = _multabench.DATASETS[name]
        folder = data_home / "multabench" / f"{tbl.repo}@{tbl.revision}"
        folder.mkdir(parents=True, exist_ok=True)
        f0 = rng.normal(size=28)
        f0[1] = np.nan
        txt: list[Any] = [f"item {i}" for i in range(28)]
        txt[0] = None
        cols: dict[str, Any] = {
            tbl.target: rng.normal(size=28),
            "f0": f0,
            "cat": pd.Categorical(["a", "b"] * 14),
            "txt": txt,
        }
        if tbl.image_column is not None:
            cols[tbl.image_column] = [f"images/{i}.png" for i in range(28)]
            (folder / "images").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(cols).to_parquet(folder / "data.parquet", index=False)

    orig_fit_through = lazy.Tabularizer._fit_through
    fit_calls: list[int] = []

    def spy_fit_through(self, *args: Any, **kwargs: Any) -> Any:
        fit_calls.append(1)
        return orig_fit_through(self, *args, **kwargs)

    monkeypatch.setattr(lazy.Tabularizer, "_fit_through", spy_fit_through)

    n_arms = len(study_mod.ARMS)
    assert n_arms == 10
    n_adaptive = 1 + len(study_mod.DESIGN_ARMS)
    for stage, expected, n_tbl in (
        ("pilot", "2/2", 2),
        ("selection", "8/8", 8),
    ):
        fit_calls.clear()
        study_mod.main(
            ["--stage", stage, "--dry-run", "--data-home", str(data_home)]
        )
        out = capsys.readouterr().out
        planned = (
            n_tbl
            * len(study_mod.DEFAULT_FOLDS)
            * len(study_mod.DEFAULT_CONTEXT_SIZES)
            * len(study_mod.DEFAULT_MODELS)
            * n_arms
            * study_mod.DEFAULT_N_REFITS
        )
        assert f"{expected} tables ok" in out
        assert f"{planned} planned run rows" in out
        assert "0 weights loaded" in out
        assert len(fit_calls) == n_tbl * n_adaptive

    # A failing design arm fit fails --dry-run with non-zero exit.
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("injected fit failure")

    monkeypatch.setattr(lazy.Tabularizer, "_fit_through", boom)
    with pytest.raises(SystemExit) as exc:
        study_mod.main(
            [
                "--stage",
                "pilot",
                "--tables",
                study_mod.SELECTION_TABLES[0],
                "--arms",
                "default",
                "design_residual_pca",
                "--dry-run",
                "--data-home",
                str(data_home),
            ]
        )
    assert exc.value.code == 1
    assert "injected fit failure" in capsys.readouterr().out


def _make_manifest(
    stage: str,
    tables: tuple[str, ...],
    arms: tuple[str, ...],
    *,
    run_id: str = "run-1",
    commit: str = "abc123",
    dirty: bool = False,
    models: list[dict[str, str]] | None = None,
    folds: tuple[int, ...] = (0, 1, 2),
    ctxs: tuple[int, ...] = (1024, 4096),
) -> dict[str, Any]:
    resolved_models = (
        models
        if models is not None
        else [
            {"spec": "tabpfn:v3.5", "backend": "tabpfn", "version": "v3.5"},
            {"spec": "tabicl:v2", "backend": "tabicl", "version": "v2"},
        ]
    )
    return {
        "run": run_id,
        "stage": stage,
        "expected_tables": list(tables),
        "expected_arms": list(arms),
        "commit": commit,
        "dirty": dirty,
        "comparison_settings": {
            "models": resolved_models,
            "folds": list(folds),
            "context_sizes": list(ctxs),
            "max_test": 2000,
            "seed": 0,
            "n_refits": 2,
            "ridge_folds": 5,
            "ridge_alphas": [1.0],
            "data_home": None,
        },
    }


def _sim_rows(
    stage: str,
    tables: tuple[str, ...],
    arms: tuple[str, ...],
    ratio_fn: Any,
    *,
    n_refits: int = 2,
    models: tuple[tuple[str, str], ...] = (
        ("tabpfn", "v3.5"),
        ("tabicl", "v2"),
    ),
    folds: tuple[int, ...] = (0, 1, 2),
    ctxs: tuple[int, ...] = (1024, 4096),
    time_fn: Any = None,
    gpu_fn: Any = None,
) -> pd.DataFrame:
    rows = []
    for t in tables:
        for bk, ver in models:
            for ctx in ctxs:
                for fold in folds:
                    for refit in range(n_refits):
                        for arm in arms:
                            is_cur = arm == study_mod.CURRENT_NETWORK
                            fb = (
                                ("1" if refit % 2 == 0 else "0")
                                if is_cur
                                else ""
                            )
                            rows.append(
                                {
                                    "stage": stage,
                                    "dataset": t,
                                    "fold": fold,
                                    "context_size": ctx,
                                    "arm": arm,
                                    "backend": bk,
                                    "version": ver,
                                    "params": "{}",
                                    "seed": 0,
                                    "refit": refit,
                                    "n_train": ctx,
                                    "n_test": 200,
                                    "n_table_raw": 5,
                                    "n_item_cols": 1,
                                    "n_features": 120,
                                    "kept": (
                                        "default"
                                        if fb == "1"
                                        else ("network" if fb == "0" else "")
                                    ),
                                    "used_fallback": fb,
                                    "best_step": 5.0 if is_cur else math.nan,
                                    "crps": float(ratio_fn(t, arm, refit)),
                                    "cde_loss": 0.0,
                                    "nll": 0.0,
                                    "rmse": 1.0,
                                    "fit_seconds": float(time_fn(arm))
                                    if time_fn
                                    else 2.0,
                                    "score_seconds": 1.0,
                                    "peak_rss_mib": 100.0,
                                    "peak_gpu_mib": float(gpu_fn(arm))
                                    if gpu_fn
                                    else 500.0,
                                    "peak_gpu_reserved_mib": 600.0,
                                    "run": "run-1",
                                    "error": "",
                                }
                            )
    return pd.DataFrame(rows)


def _write_pair(
    tmp_path: pathlib.Path,
    df: pd.DataFrame,
    runs: list[dict[str, Any]] | None,
    name: str,
) -> tuple[pathlib.Path, pathlib.Path | None]:
    cp = tmp_path / name
    df.to_csv(cp, index=False)
    if runs is None:
        return cp, None
    mp = _common.manifest_path(cp)
    mp.write_text(json.dumps({"runs": runs}), encoding="utf-8")
    return cp, mp


def test_summary_selection_picks_best_or_stops(tmp_path: pathlib.Path) -> None:
    arms = (
        "default",
        "adaptive_current",
        "ridge_columns",
        "design_a",
        "design_b",
        "tabular_only",
    )
    run = _make_manifest("selection", study_mod.SELECTION_TABLES, arms)
    ok_r = {
        "default": 1.0,
        "adaptive_current": 0.99,
        "ridge_columns": 0.96,
        "design_a": 0.94,
        "design_b": 0.98,
        "tabular_only": 0.70,
    }
    cp, mp = _write_pair(
        tmp_path,
        _sim_rows(
            "selection",
            study_mod.SELECTION_TABLES,
            arms,
            lambda t, a, r: ok_r[a],
        ),
        [run],
        "sel_ok.csv",
    )
    res = study_mod.summarize_csv(cp, manifest_path=mp)
    assert res.decision == "proceed"
    assert res.selected_ridge == "ridge_columns"
    assert res.selected_design == "design_a"

    st_r = {
        "default": 1.0,
        "adaptive_current": 1.01,
        "ridge_columns": 1.00,
        "design_a": 1.02,
        "design_b": 1.03,
        "tabular_only": 0.70,
    }
    cp2, mp2 = _write_pair(
        tmp_path,
        _sim_rows(
            "selection",
            study_mod.SELECTION_TABLES,
            arms,
            lambda t, a, r: st_r[a],
        ),
        [run],
        "sel_stop.csv",
    )
    res2 = study_mod.summarize_csv(cp2, manifest_path=mp2)
    assert res2.decision == "stop_keep_default"
    assert res2.selected_ridge is None and res2.selected_design is None


def test_summary_confirmation_rules_3_4_5(tmp_path: pathlib.Path) -> None:
    tables = study_mod.CONFIRMATION_TABLES
    arms = ("default", "adaptive_current", "ridge_columns", "design_x")
    run = _make_manifest("confirmation", tables, arms)
    worse_3, worse_4 = set(tables[:3]), set(tables[:4])
    idx = {t: i for i, t in enumerate(tables)}

    df_pass = _sim_rows(
        "confirmation",
        tables,
        arms,
        lambda t, a, r: (
            1.0
            if a == "default"
            else (
                0.98
                if a == "adaptive_current"
                else (
                    (1.03 if t in worse_3 else 0.96)
                    if a == "ridge_columns"
                    else 0.95
                )
            )
        ),
        time_fn=lambda a: 3.0 if a == "ridge_columns" else 2.0,
        gpu_fn=lambda a: 750.0 if a == "design_x" else 500.0,
    )
    cp, mp = _write_pair(tmp_path, df_pass, [run], "pass.csv")
    rp = study_mod.summarize_csv(cp, manifest_path=mp)
    assert rp.beats_default == {"ridge_columns": True, "design_x": True}
    assert rp.beats_default_arms == ("design_x", "ridge_columns")
    assert rp.replaces_current_network == {"design_x": True}
    assert rp.replaces_current_arms == ("design_x",)
    assert (
        rp.decision == "beats_default: design_x,ridge_columns;"
        " replaces_current_network: design_x"
    )
    md = study_mod.format_markdown_report(rp)
    assert "adopt" not in md.lower()
    assert "- **beats_default:** `design_x,ridge_columns`" in md
    assert "- **replaces_current_network:** `design_x`" in md
    assert all(
        tok in md
        for tok in (
            "Fallback rate",
            "0.500",
            "750.0",
            "Paired CRPS vs adaptive_current",
        )
    )

    fail_cases = [
        ("gain", lambda t, a, r: 0.995 if a == "ridge_columns" else 1.0),
        (
            "ci",
            lambda t, a, r: (
                (0.85 if idx[t] % 2 == 0 else 1.15)
                if a == "ridge_columns"
                else 1.0
            ),
        ),
        (
            "worse4",
            lambda t, a, r: (
                (1.03 if t in worse_4 else 0.96)
                if a == "ridge_columns"
                else 1.0
            ),
        ),
    ]
    for label, fn in fail_cases:
        c, m = _write_pair(
            tmp_path,
            _sim_rows("confirmation", tables, arms, fn),
            [run],
            f"f_{label}.csv",
        )
        rc = study_mod.summarize_csv(c, manifest_path=m)
        assert rc.beats_default["ridge_columns"] is False
        assert rc.beats_default_arms == ()
        assert rc.replaces_current_arms == ()
        assert (
            rc.decision == "beats_default: none; replaces_current_network: none"
        )

    # replaces_current_network passes independently of beats_default.
    df_r4_only = _sim_rows(
        "confirmation",
        tables,
        arms,
        lambda t, a, r: (
            1.0
            if a in ("default", "ridge_columns")
            else (0.995 if a == "design_x" else 1.05)
        ),
    )
    c4, m4 = _write_pair(tmp_path, df_r4_only, [run], "r4_only.csv")
    r4 = study_mod.summarize_csv(c4, manifest_path=m4)
    assert r4.beats_default["design_x"] is False
    assert r4.beats_default_arms == ()
    assert r4.replaces_current_network["design_x"] is True
    assert r4.replaces_current_arms == ("design_x",)
    assert (
        r4.decision == "beats_default: none; replaces_current_network: design_x"
    )

    # beats_default passes independently when CI vs adaptive_current crosses 0.
    df_r3_only = _sim_rows(
        "confirmation",
        tables,
        arms,
        lambda t, a, r: (
            1.0
            if a in ("default", "ridge_columns")
            else (
                0.96
                if a == "design_x"
                else 0.96 * (0.90 if idx[t] % 2 == 0 else 1.10)
            )
        ),
    )
    c3, m3 = _write_pair(tmp_path, df_r3_only, [run], "r3_only.csv")
    r3 = study_mod.summarize_csv(c3, manifest_path=m3)
    assert r3.beats_default["design_x"] is True
    assert r3.beats_default_arms == ("design_x",)
    assert r3.replaces_current_network["design_x"] is False
    assert r3.replaces_current_arms == ()
    assert (
        r3.decision == "beats_default: design_x; replaces_current_network: none"
    )

    # Rule 5 completeness checks.
    c_nom, _ = _write_pair(tmp_path, df_pass, None, "nom.csv")
    r_nom = study_mod.summarize_csv(c_nom)
    assert r_nom.decision is None
    assert r_nom.beats_default_arms == ()
    assert r_nom.replaces_current_arms == ()
    df_err, df_np = df_pass.copy(), df_pass.copy()
    df_err.loc[0, "error"] = "boom"
    df_np.loc[0, "crps"] = 0.0
    run_mix = _make_manifest(
        "confirmation", tables, arms, run_id="run-2", commit="other"
    )
    for name, frame, runs in (
        ("miss.csv", df_pass.iloc[1:], [run]),
        ("err.csv", df_err, [run]),
        ("np.csv", df_np, [run]),
        ("mix.csv", df_pass, [run, run_mix]),
    ):
        cx, mx = _write_pair(tmp_path, frame, runs, name)
        rx = study_mod.summarize_csv(cx, manifest_path=mx)
        assert rx.decision == "no_conclusion"
        assert rx.beats_default_arms == ()
        assert rx.replaces_current_arms == ()


def test_summary_rejects_shrunk_protocol_grid(tmp_path: pathlib.Path) -> None:
    arms = ("default", "adaptive_current", "ridge_columns", "design_x")
    small_tables = study_mod.CONFIRMATION_TABLES[:2]
    small_models = [
        {"spec": "tabpfn:v3.5", "backend": "tabpfn", "version": "v3.5"}
    ]
    run_small = _make_manifest(
        "confirmation",
        small_tables,
        arms,
        models=small_models,
        folds=(0,),
        ctxs=(1024,),
    )
    df_small = _sim_rows(
        "confirmation",
        small_tables,
        arms,
        lambda t, a, r: 0.95 if a in ("ridge_columns", "design_x") else 1.0,
        models=(("tabpfn", "v3.5"),),
        folds=(0,),
        ctxs=(1024,),
    )
    cp, mp = _write_pair(tmp_path, df_small, [run_small], "conf_small.csv")
    res = study_mod.summarize_csv(cp, manifest_path=mp)
    assert res.decision == "no_conclusion"
    assert res.beats_default_arms == ()
    assert res.replaces_current_arms == ()
    joined = " ".join(res.completeness_issues)
    assert "tabicl" in joined
    assert "fold" in joined and "1" in joined and "2" in joined
    assert "4096" in joined
    assert "26 protocol table(s)" in joined

    sel_small_tables = study_mod.SELECTION_TABLES[:2]
    run_sel_small = _make_manifest("selection", sel_small_tables, arms)
    df_sel_small = _sim_rows(
        "selection",
        sel_small_tables,
        arms,
        lambda t, a, r: 0.95 if a == "ridge_columns" else 1.0,
    )
    cs, ms = _write_pair(
        tmp_path, df_sel_small, [run_sel_small], "sel_small.csv"
    )
    res_sel = study_mod.summarize_csv(cs, manifest_path=ms)
    assert res_sel.decision == "no_conclusion"
    assert "6 protocol table(s)" in " ".join(res_sel.completeness_issues)


def test_summary_beats_default_and_replaces_current_separate(
    tmp_path: pathlib.Path,
) -> None:
    tables = study_mod.CONFIRMATION_TABLES
    arms = ("default", "adaptive_current", "ridge_columns", "design_x")
    run = _make_manifest("confirmation", tables, arms)
    ratios = {
        "default": 1.00,
        "adaptive_current": 1.15,
        "ridge_columns": 1.00,
        "design_x": 1.05,
    }
    cp, mp = _write_pair(
        tmp_path,
        _sim_rows("confirmation", tables, arms, lambda t, a, r: ratios[a]),
        [run],
        "separate.csv",
    )
    res = study_mod.summarize_csv(cp, manifest_path=mp)
    assert res.beats_default_arms == ()
    assert res.replaces_current_arms == ("design_x",)
    assert (
        res.decision
        == "beats_default: none; replaces_current_network: design_x"
    )
    md = study_mod.format_markdown_report(res)
    assert "adopt" not in md.lower()
    assert "- **beats_default:** `none`" in md
    assert "- **replaces_current_network:** `design_x`" in md


def test_summary_checks_expected_arms_dirty_and_selection_link(
    tmp_path: pathlib.Path,
) -> None:
    conf_tables = study_mod.CONFIRMATION_TABLES
    sel_tables = study_mod.SELECTION_TABLES
    full_arms = ("default", "adaptive_current", "ridge_columns", "design_x")
    run_conf = _make_manifest("confirmation", conf_tables, full_arms)
    df_conf = _sim_rows(
        "confirmation",
        conf_tables,
        full_arms,
        lambda t, a, r: 0.95 if a in ("ridge_columns", "design_x") else 1.0,
    )

    # (a) Second manifest run with different expected_arms.
    run_arms_diff = _make_manifest(
        "confirmation",
        conf_tables,
        ("default", "adaptive_current", "ridge_columns"),
        run_id="run-2",
    )
    ca, ma = _write_pair(
        tmp_path, df_conf, [run_conf, run_arms_diff], "arms_diff.csv"
    )
    ra = study_mod.summarize_csv(ca, manifest_path=ma)
    assert ra.decision == "no_conclusion"
    assert "expected_arms" in " ".join(ra.completeness_issues)

    # (b) Manifest run recorded on a dirty working tree.
    run_dirty = _make_manifest(
        "confirmation", conf_tables, full_arms, dirty=True
    )
    cb, mb = _write_pair(tmp_path, df_conf, [run_dirty], "dirty.csv")
    rb = study_mod.summarize_csv(cb, manifest_path=mb)
    assert rb.decision == "no_conclusion"
    assert "dirty" in " ".join(rb.completeness_issues)

    # (c) Confirmation missing adaptive_current.
    no_cur_arms = ("default", "ridge_columns", "design_x")
    run_no_cur = _make_manifest("confirmation", conf_tables, no_cur_arms)
    df_no_cur = _sim_rows(
        "confirmation",
        conf_tables,
        no_cur_arms,
        lambda t, a, r: 0.95 if a in ("ridge_columns", "design_x") else 1.0,
    )
    cc, mc = _write_pair(tmp_path, df_no_cur, [run_no_cur], "no_cur.csv")
    rc = study_mod.summarize_csv(cc, manifest_path=mc)
    assert rc.decision == "no_conclusion"
    assert "adaptive_current" in " ".join(rc.completeness_issues)

    # (d1) Combined selection+confirmation omitting a selection-chosen arm.
    sel_arms = ("default", "adaptive_current", "ridge_columns", "design_a")
    run_sel = _make_manifest("selection", sel_tables, sel_arms, run_id="sel-1")
    sel_ratios = {
        "default": 1.0,
        "adaptive_current": 1.0,
        "ridge_columns": 0.96,
        "design_a": 0.94,
    }
    df_sel = _sim_rows(
        "selection", sel_tables, sel_arms, lambda t, a, r: sel_ratios[a]
    )
    omit_arms = ("default", "adaptive_current", "ridge_columns")
    run_omit = _make_manifest(
        "confirmation", conf_tables, omit_arms, run_id="conf-1"
    )
    df_omit = _sim_rows(
        "confirmation",
        conf_tables,
        omit_arms,
        lambda t, a, r: 0.95 if a == "ridge_columns" else 1.0,
    )
    cd1, md1 = _write_pair(
        tmp_path,
        pd.concat([df_sel, df_omit], ignore_index=True),
        [run_sel, run_omit],
        "omit_chosen.csv",
    )
    rd1 = study_mod.summarize_csv(cd1, manifest_path=md1, stage="confirmation")
    assert rd1.decision == "no_conclusion"
    assert rd1.selection_checked is True
    assert "not checked against selection" not in (
        study_mod.format_markdown_report(rd1)
    )
    assert "design_a" in " ".join(rd1.completeness_issues)

    # (d1b) Confirmation-only CSV notes that selection rows were absent.
    c_only, m_only = _write_pair(tmp_path, df_conf, [run_conf], "conf_only.csv")
    r_only = study_mod.summarize_csv(c_only, manifest_path=m_only)
    assert r_only.selection_checked is False
    assert (
        "selection rows absent; confirmation arm choice was not checked "
        "against selection."
    ) in study_mod.format_markdown_report(r_only)

    # (d2) Combined selection+confirmation where selection stopped at default.
    df_sel_stop = _sim_rows(
        "selection", sel_tables, sel_arms, lambda t, a, r: 1.0
    )
    cd2, md2 = _write_pair(
        tmp_path,
        pd.concat([df_sel_stop, df_conf], ignore_index=True),
        [run_sel, run_conf],
        "sel_stop_conf.csv",
    )
    rd2 = study_mod.summarize_csv(cd2, manifest_path=md2, stage="confirmation")
    assert rd2.decision == "no_conclusion"
    assert "stop_keep_default" in " ".join(rd2.completeness_issues)


def test_summary_averages_refits_before_log_ratio() -> None:
    df = _sim_rows(
        "selection",
        ("t1",),
        ("default", "ridge_columns"),
        lambda t, a, r: (1.0 if r == 0 else 3.0) if a == "default" else 2.0,
        n_refits=2,
        models=(("tabpfn", "v3.5"),),
        folds=(0,),
        ctxs=(1024,),
    )
    df["used_fallback"] = study_mod._parse_fallback_col(df["used_fallback"])
    stats = study_mod._compute_paired(df, "ridge_columns", baseline="default")
    assert stats is not None
    assert stats.mean_log_ratio == pytest.approx(0.0, abs=1e-12)


def test_design_grid_arms_configure_check_and_fit_with_fallback_logging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    fakes.install("tabpfn", monkeypatch)
    assert len(study_mod.DESIGN_GRID) == 6
    assert len(study_mod.DESIGN_GRID) <= study_mod.MAX_DESIGN_ARMS
    assert (
        len({tuple(sorted(v.items())) for v in study_mod.DESIGN_GRID.values()})
        == 6
    )
    assert set(study_mod.DESIGN_ARMS) == set(study_mod.DESIGN_GRID)
    assert study_mod.ARMS == (
        *study_mod.BASELINE_ARMS,
        *study_mod.DESIGN_ARMS,
    )
    for cfg in study_mod.DESIGN_GRID.values():
        assert "read_passed_table" not in cfg
        assert "min_delta" not in cfg
    pca_no_res = dict(study_mod.DESIGN_GRID["design_pca"])
    pca_res = dict(study_mod.DESIGN_GRID["design_residual_pca"])
    assert pca_no_res.pop("residual") is False
    assert pca_res.pop("residual") is True
    assert pca_no_res == pca_res

    covered_options: set[str] = set()
    cols = {"curve": lazy.image.Pixels(size=1, n_channels=4)}
    for arm, kwargs in study_mod.DESIGN_GRID.items():
        covered_options.update(kwargs)
        est = study_mod.build_estimator(
            arm, cols, _LinearGaussianFake(), seed=11
        )
        red = est[0].reducer
        assert isinstance(red, encoders.AdaptiveReducer)
        assert red.random_state == 11
        red.check()
        for key, val in kwargs.items():
            assert getattr(red, key) == val

    expected_opts = {
        "resample_queries",
        "input_components",
        "residual",
        "lr_schedule",
        "warmup_steps",
        "min_lr_ratio",
        "objective",
        "validation_objective",
    }
    assert expected_opts <= covered_options

    rng = np.random.default_rng(13)
    n_tr, n_te = 48, 12
    X_tr = pd.DataFrame(
        {
            "x": rng.normal(size=n_tr),
            "curve": [rng.normal(size=(1, 1, 4)) for _ in range(n_tr)],
        }
    )
    y_tr = X_tr["x"].to_numpy() + rng.normal(0.0, 0.2, size=n_tr)
    X_te = pd.DataFrame(
        {
            "x": rng.normal(size=n_te),
            "curve": [rng.normal(size=(1, 1, 4)) for _ in range(n_te)],
        }
    )
    y_te = X_te["x"].to_numpy() + rng.normal(0.0, 0.2, size=n_te)
    monkeypatch.setattr(
        study_mod,
        "_build_column_encoders",
        lambda mods: {"curve": lazy.image.Pixels(size=1, n_channels=4)},
    )
    row = study_mod._fit_and_score_row(
        model_spec="tabpfn:v3.5",
        params_by_backend={"tabpfn": {"device": "cpu"}},
        arm="design_fresh",
        train=(X_tr, y_tr),
        test=(X_te, y_te),
        modalities={"curve": "image"},
        seed=0,
        n_ridge_folds=3,
        ridge_alphas=(1.0,),
    )
    assert row.get("error", "") == ""
    assert row["kept"] in {"network", "default"}
    assert row["used_fallback"] == ("1" if row["kept"] == "default" else "0")
    assert math.isfinite(row["best_step"])

    # TabICL CRPS-equivalence note appears when CRPS design arms are present.
    summary = study_mod.StageSummary(
        stage="selection",
        decision="proceed",
        selected_ridge=None,
        selected_design="design_crps_train",
        beats_default={},
        replaces_current_network={},
        beats_default_arms=(),
        replaces_current_arms=(),
        vs_default={},
        vs_current={},
        arm_stats={
            "design_crps_train": study_mod.ArmStats(
                "design_crps_train", 1, 1.0, math.nan, 0.0
            )
        },
        completeness_issues=(),
    )
    report = study_mod.format_markdown_report(summary)
    assert "TabICL trains on CRPS by default" in report
    assert "design_residual_pca" in report


def test_design_grid_restricted_to_tuning_tables_only(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("pyarrow")
    data_home = tmp_path / "data"
    rng = np.random.default_rng(1)
    tbl_name = study_mod.CONFIRMATION_TABLES[0]
    tbl = _multabench.DATASETS[tbl_name]
    folder = data_home / "multabench" / f"{tbl.repo}@{tbl.revision}"
    folder.mkdir(parents=True, exist_ok=True)
    cols: dict[str, Any] = {
        tbl.target: rng.normal(size=24),
        "f0": rng.normal(size=24),
        "txt": [f"item {i}" for i in range(24)],
    }
    if tbl.image_column is not None:
        cols[tbl.image_column] = [f"images/{i}.png" for i in range(24)]
        (folder / "images").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cols).to_parquet(folder / "data.parquet", index=False)

    with pytest.raises(ValueError, match="requires explicit --arms"):
        study_mod.main(
            [
                "--stage",
                "confirmation",
                "--tables",
                tbl_name,
                "--dry-run",
                "--data-home",
                str(data_home),
            ]
        )

    with pytest.raises(ValueError, match="at most 1 selected design arm"):
        study_mod.main(
            [
                "--stage",
                "confirmation",
                "--tables",
                tbl_name,
                "--arms",
                "default",
                "adaptive_current",
                "design_fresh",
                "design_residual_pca",
                "--dry-run",
                "--data-home",
                str(data_home),
            ]
        )

    study_mod.main(
        [
            "--stage",
            "confirmation",
            "--tables",
            tbl_name,
            "--arms",
            "default",
            "adaptive_current",
            "ridge_columns",
            "design_residual_crps_val",
            "--dry-run",
            "--data-home",
            str(data_home),
        ]
    )
    assert "1/1 tables ok" in capsys.readouterr().out

    with pytest.raises(ValueError, match="at most 6 design arms"):
        study_mod._validate_stage_arms(
            "selection",
            (*study_mod.ARMS, "design_extra_7"),
        )

    bad_arms = (
        "default",
        "adaptive_current",
        "design_fresh",
        "design_residual_pca",
    )
    df = _sim_rows(
        "confirmation",
        study_mod.CONFIRMATION_TABLES,
        bad_arms,
        lambda t, a, r: 1.0,
    )
    run = _make_manifest(
        "confirmation", study_mod.CONFIRMATION_TABLES, bad_arms
    )
    cp, mp = _write_pair(tmp_path, df, [run], "bad_conf.csv")
    summary = study_mod.summarize_csv(
        cp, manifest_path=mp, stage="confirmation"
    )
    assert summary.decision == "no_conclusion"
    assert "at most 1 selected design arm" in " ".join(
        summary.completeness_issues
    )


def test_manifest_design_grid_resume_mismatch(tmp_path: pathlib.Path) -> None:
    out_csv = tmp_path / "study.csv"
    mpath = tmp_path / "study.manifest.json"
    settings = {
        "models": [],
        "design_grid": {"design_fresh": {"resample_queries": True}},
    }
    manifest = {
        "run": "r1",
        "stage": "pilot",
        "commit": "abc",
        "dirty": False,
        "comparison_settings": settings,
    }
    _common.save_manifest(manifest, mpath)
    out_csv.write_text("stage\npilot\n", encoding="utf-8")
    changed = {
        "models": [],
        "design_grid": {"design_fresh": {"resample_queries": False}},
    }
    with pytest.raises(ValueError, match="refusing to resume"):
        budget_study._check_resume_compatible(
            out_csv,
            manifest_path=mpath,
            stage="pilot",
            commit="abc",
            dirty=False,
            comparison_settings=changed,
        )


def test_summarize_frame_rejects_duplicate_keys_and_retry_resume(
    tmp_path: pathlib.Path,
) -> None:
    sel_arms = ("default", "adaptive_current", "ridge_columns", "design_fresh")
    df = _sim_rows(
        "selection",
        study_mod.SELECTION_TABLES,
        sel_arms,
        lambda t, a, r: 0.95 if a == "design_fresh" else 1.0,
    )
    run = _make_manifest("selection", study_mod.SELECTION_TABLES, sel_arms)
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate key row"):
        study_mod.summarize_frame(dup, [run], stage="selection")

    # End-to-end error row -> --retry-errors rewrite -> clean resume & summary.
    df_err = df.copy()
    err_idx = df_err.index[0]
    err_row = df_err.loc[[err_idx]].copy()
    df_err.loc[err_idx, ["crps", "error"]] = [float("nan"), "transient failure"]
    cp, mp = _write_pair(tmp_path, df_err, [run], "retry.csv")
    # Strict reader sees the single error row (no duplicate keys).
    assert (
        study_mod.summarize_csv(
            cp, manifest_path=mp, stage="selection"
        ).decision
        == "no_conclusion"
    )
    # Simulate --resume --retry-errors: record remaining done keys, drop error
    # rows in place, append the retried ok row, and verify read + summarize.
    done = study_mod._existing_keys(cp, retry_errors=True)
    err_key = tuple(err_row.iloc[0][c] for c in study_mod.KEY_COLUMNS)
    assert err_key not in done
    budget_study._rewrite_without_errors(cp)
    err_row.to_csv(cp, mode="a", header=False, index=False)
    loaded = study_mod.read_results_csv(cp)
    assert len(loaded) == len(df)
    summary = study_mod.summarize_csv(cp, manifest_path=mp, stage="selection")
    assert summary.decision == "proceed"
    assert summary.selected_design == "design_fresh"
