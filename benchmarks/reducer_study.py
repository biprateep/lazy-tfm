# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Adaptive-reducer study harness for issue #455."""

from __future__ import annotations

import argparse
from collections.abc import Hashable, Mapping, Sequence
import dataclasses
import itertools
import math
import pathlib
import sys
import time
import traceback
from typing import Any, cast
import uuid

import _budget_study_summary as _bss
import _common
import budget_study
import numpy as np
import pandas as pd
from sklearn import base as sklearn_base
from sklearn import linear_model
from sklearn import model_selection

import lazy
from lazy import encoders

ROOT = pathlib.Path(__file__).resolve().parent.parent
SELECTION_TABLES, CONFIRMATION_TABLES = (
    _bss.SELECTION_TABLES,
    _bss.CONFIRMATION_TABLES,
)
PILOT_TABLES: tuple[str, ...] = SELECTION_TABLES[:2]
DEFAULT_MODELS, DEFAULT_FOLDS, DEFAULT_MAX_TEST = (
    _bss.DEFAULT_MODELS,
    _bss.DEFAULT_FOLDS,
    _bss.DEFAULT_MAX_TEST,
)
DEFAULT_CONTEXT_SIZES: tuple[int, ...] = (1024, 4096)
DEFAULT_SEED, DEFAULT_N_REFITS, DEFAULT_RIDGE_FOLDS = 0, 3, 5
DEFAULT_RIDGE_ALPHAS: tuple[float, ...] = tuple(
    float(a) for a in np.logspace(-1, 5, 13)
)
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = _bss.BOOTSTRAP_DRAWS, _bss.BOOTSTRAP_SEED
BASELINE, CURRENT_NETWORK, RIDGE_ARM = (
    "default",
    "adaptive_current",
    "ridge_columns",
)
REFERENCE_ARMS: tuple[str, ...] = ("tabular_only",)
ARMS: tuple[str, ...] = (BASELINE, CURRENT_NETWORK, RIDGE_ARM, *REFERENCE_ARMS)
CONFIRM_MIN_GAIN_RATIO, CONFIRM_TABLE_WORSE_RATIO = 0.99, 1.02
CONFIRM_MAX_WORSE_TABLES = 3
COLUMNS: tuple[str, ...] = (
    "stage",
    "dataset",
    "fold",
    "context_size",
    "arm",
    "backend",
    "version",
    "params",
    "seed",
    "refit",
    "n_train",
    "n_test",
    "n_table_raw",
    "n_item_cols",
    "n_features",
    "kept",
    "used_fallback",
    "best_step",
    "crps",
    "cde_loss",
    "nll",
    "rmse",
    "fit_seconds",
    "score_seconds",
    "peak_rss_mib",
    "peak_gpu_mib",
    "peak_gpu_reserved_mib",
    "run",
    "error",
)
KEY_COLUMNS: tuple[str, ...] = (
    "stage",
    "dataset",
    "fold",
    "context_size",
    "backend",
    "version",
    "arm",
    "seed",
    "refit",
)
REQUIRED_COLUMNS: tuple[str, ...] = (
    *KEY_COLUMNS,
    "n_train",
    "n_test",
    "n_features",
    "kept",
    "used_fallback",
    "best_step",
    "crps",
    "fit_seconds",
    "score_seconds",
    "peak_gpu_mib",
    "error",
)
_FLOATS: tuple[str, ...] = (
    "n_train",
    "n_test",
    "n_table_raw",
    "n_item_cols",
    "n_features",
    "best_step",
    "crps",
    "cde_loss",
    "nll",
    "rmse",
    "fit_seconds",
    "score_seconds",
    "peak_rss_mib",
    "peak_gpu_mib",
    "peak_gpu_reserved_mib",
)
_SLOT_COLS = ["dataset", "backend", "version", "context_size", "fold", "seed"]


def _load_multabench_cached(
    table_name: str, data_home: str | None, *, images: bool = True
) -> tuple[pd.DataFrame, np.ndarray[Any, Any], dict[str, str]]:
    return budget_study._load_multabench_cached(  # noqa: SLF001
        table_name, data_home, images=images
    )


def _build_column_encoders(modalities: Mapping[str, str]) -> dict[str, Any]:
    return budget_study._build_column_encoders(modalities)  # noqa: SLF001


def _resolve_encoder(spec: Any) -> encoders.BaseEncoder:
    return budget_study._resolve_encoder(spec)  # noqa: SLF001


def _preencode_table_items(
    X: pd.DataFrame, modalities: Mapping[str, str]
) -> None:
    for col, spec in _build_column_encoders(modalities).items():
        enc = _resolve_encoder(spec)
        enc.fit(X[col])
        enc.transform(X[col])
    lazy.clear_model_cache()


def _encode_column(spec: Any, series: pd.Series) -> np.ndarray[Any, Any]:
    enc = _resolve_encoder(spec)
    enc.fit(series)
    return np.asarray(enc.transform(series), dtype=np.float64)


class _DryRunModel(sklearn_base.BaseEstimator):
    def fit(self, X: Any, y: Any) -> _DryRunModel:  # noqa: GS030
        del X, y
        return self


def _fit_ridge(
    E_tr: np.ndarray[Any, Any],
    y_tr: np.ndarray[Any, Any],
    alphas: np.ndarray[Any, Any],
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], Any] | None:
    ok = np.any(np.isfinite(E_tr), axis=1) & np.isfinite(y_tr)
    if int(ok.sum()) < 2:
        return None
    sub = np.where(np.isfinite(E_tr[ok]), E_tr[ok], np.nan)
    col_ok = np.any(np.isfinite(sub), axis=0)
    mean = np.zeros(sub.shape[1], dtype=np.float64)
    if bool(col_ok.any()):
        mean[col_ok] = np.nanmean(sub[:, col_ok], axis=0)
    bad = ~np.isfinite(sub)
    if bool(bad.any()):
        sub[bad] = np.take(mean, np.nonzero(bad)[1])
    std = np.where(sub.std(axis=0) > 0.0, sub.std(axis=0), 1.0)
    model = linear_model.RidgeCV(alphas=alphas).fit(
        (sub - mean) / std, y_tr[ok]
    )
    return mean, std, model


def _predict_ridge(
    fitted: tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], Any] | None,
    E_pred: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    out = np.full(E_pred.shape[0], np.nan, dtype=np.float64)
    row_ok = np.any(np.isfinite(E_pred), axis=1)
    if fitted is None or not bool(row_ok.any()):
        return out
    mean, std, model = fitted
    vals = E_pred[row_ok].copy()
    bad = ~np.isfinite(vals)
    if bool(bad.any()):
        vals[bad] = np.take(mean, np.nonzero(bad)[1])
    out[row_ok] = model.predict((vals - mean) / std)
    return out


class CrossFittedRidgeTabularizer(
    sklearn_base.TransformerMixin, sklearn_base.BaseEstimator
):
    """Wraps ``lazy.Tabularizer`` and appends OOF ridge prediction columns.

    Fold splits depend only on row count and ``random_state``; scaling and
    ``RidgeCV`` fit strictly on each training fold's raw targets.
    """

    def __init__(
        self,
        columns: Mapping[str, Any],
        n_splits: int = DEFAULT_RIDGE_FOLDS,
        alphas: Sequence[float] = DEFAULT_RIDGE_ALPHAS,
        random_state: int = DEFAULT_SEED,
    ) -> None:
        """Stores constructor arguments unmodified."""
        self.columns = columns
        self.n_splits = n_splits
        self.alphas = alphas
        self.random_state = random_state

    def fit_transform(  # noqa: GS030 - scikit-learn's X, y.
        self, X: pd.DataFrame, y: Any
    ) -> pd.DataFrame:
        """Fits tabularizer and returns OOF ridge columns beside its output."""
        cols = dict(self.columns)
        tab_cols = cast(Mapping[Hashable, Any], cols)
        self.tabularizer_ = lazy.Tabularizer(
            tab_cols, random_state=self.random_state
        )
        Z_tr = self.tabularizer_.fit_transform(X, y)
        y_arr = np.asarray(y, dtype=np.float64)
        alphas_arr = np.asarray(self.alphas, dtype=np.float64)
        n_rows = len(y_arr)
        k = min(int(self.n_splits), n_rows)
        splits = (
            list(
                model_selection.KFold(
                    n_splits=k, shuffle=True, random_state=self.random_state
                ).split(np.arange(n_rows))
            )
            if k >= 2
            else []
        )
        models: dict[str, Any] = {}
        oof_cols: dict[str, np.ndarray[Any, Any]] = {}
        for col, spec in cols.items():
            emb = _encode_column(spec, X[col])
            oof = np.full(n_rows, np.nan, dtype=np.float64)
            for tr_idx, va_idx in splits:
                fit = _fit_ridge(emb[tr_idx], y_arr[tr_idx], alphas_arr)
                oof[va_idx] = _predict_ridge(fit, emb[va_idx])
            models[col] = _fit_ridge(emb, y_arr, alphas_arr)
            oof_cols[f"ridge__{col}"] = oof
        self.ridge_models_, self.oof_columns_ = models, tuple(oof_cols)
        if not oof_cols:
            return Z_tr
        return pd.concat(
            [Z_tr, pd.DataFrame(oof_cols, index=Z_tr.index)], axis=1
        )

    def fit(  # noqa: GS030 - scikit-learn's X, y.
        self, X: pd.DataFrame, y: Any
    ) -> CrossFittedRidgeTabularizer:
        """Fits the wrapped tabularizer and cross-fitted ridge models."""
        self.fit_transform(X, y)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: GS030
        """Transforms ``X`` using full-train ridge models per item column."""
        Z_te = self.tabularizer_.transform(X)
        cols = dict(self.columns)
        if not cols:
            return Z_te
        preds = {
            f"ridge__{col}": _predict_ridge(
                self.ridge_models_[col], _encode_column(spec, X[col])
            )
            for col, spec in cols.items()
        }
        return pd.concat([Z_te, pd.DataFrame(preds, index=Z_te.index)], axis=1)


def build_estimator(
    arm: str,
    columns: Mapping[str, Any],
    model: Any,
    *,
    seed: int = DEFAULT_SEED,
    n_ridge_folds: int = DEFAULT_RIDGE_FOLDS,
    ridge_alphas: Sequence[float] = DEFAULT_RIDGE_ALPHAS,
) -> Any:
    """Builds the pipeline or estimator for one study arm."""
    tab_cols = cast(Mapping[Hashable, Any], dict(columns))
    if arm == BASELINE:
        return lazy.make_pipeline(
            lazy.Tabularizer(tab_cols, random_state=seed), model
        )
    if arm == CURRENT_NETWORK:
        red = encoders.AdaptiveReducer(random_state=seed)
        return lazy.make_pipeline(
            lazy.Tabularizer(tab_cols, reducer=red, random_state=seed),
            model,
        )
    if arm == RIDGE_ARM:
        tab = CrossFittedRidgeTabularizer(
            dict(columns), n_ridge_folds, ridge_alphas, seed
        )
        return lazy.make_pipeline(tab, model)
    if arm == "tabular_only":
        return model
    raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")


def _fit_and_score_row(
    *,
    model_spec: str,
    params_by_backend: Mapping[str, Mapping[str, Any]],
    arm: str,
    train: tuple[pd.DataFrame, np.ndarray[Any, Any]],
    test: tuple[pd.DataFrame, np.ndarray[Any, Any]],
    modalities: Mapping[str, str],
    seed: int,
    n_ridge_folds: int,
    ridge_alphas: Sequence[float],
) -> dict[str, Any]:
    found: dict[str, Any] = {
        "n_item_cols": len(modalities),
        "n_table_raw": train[0].shape[1] - len(modalities),
        "kept": "",
        "used_fallback": "",
        "best_step": np.nan,
    }
    X_tr, y_tr = train
    X_te, y_te = test
    try:
        model = _common.make_model(
            model_spec, params_by_backend, seed, task="regression"
        )
        if ver := model.get_params().get("version"):
            found["version"] = str(ver)
        if arm == "tabular_only":
            X_tr = X_tr.drop(columns=list(modalities))
            X_te = X_te.drop(columns=list(modalities))
            if X_tr.shape[1] == 0:
                return {**found, "error": "no tabular columns"}
            est = build_estimator(arm, {}, model, seed=seed)
        else:
            est = build_estimator(
                arm,
                _build_column_encoders(modalities),
                model,
                seed=seed,
                n_ridge_folds=n_ridge_folds,
                ridge_alphas=ridge_alphas,
            )
        t0 = time.perf_counter()
        est.fit(X_tr, y_tr)
        t1 = time.perf_counter()
        found |= _common.score(est, X_te, y_te)
        t2 = time.perf_counter()
        final = getattr(est, "_final_estimator", est)
        found |= {
            "fit_seconds": t1 - t0,
            "score_seconds": t2 - t1,
            "n_features": int(final.n_features_in_),
        }
        if arm == CURRENT_NETWORK:
            kept = str(getattr(est[0], "kept_", ""))
            step = getattr(est[0], "best_step_", np.nan)
            found["kept"] = kept
            found["used_fallback"] = (
                "1" if kept == "default" else ("0" if kept else "")
            )
            found["best_step"] = float(step) if step is not None else np.nan
    except Exception as error:  # noqa: BLE001 - record failure and continue.
        traceback.print_exc()
        found["error"] = _common.message(error)
    return found


def _parse_fallback_col(series: pd.Series) -> pd.Series:
    vals = {
        "1": 1.0,
        "1.0": 1.0,
        "true": 1.0,
        "0": 0.0,
        "0.0": 0.0,
        "false": 0.0,
    }
    return series.astype(str).str.strip().str.lower().map(vals).astype(float)


def read_results_csv(csv_path: pathlib.Path) -> pd.DataFrame:
    """Reads a study CSV with exact identifiers and validated unique keys."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if missing := [c for c in REQUIRED_COLUMNS if c not in df.columns]:
        raise ValueError(f"{csv_path} is missing columns: {missing}")
    df = df.copy()
    for col in _FLOATS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].replace("", np.nan), errors="raise")
    for col in ("fold", "context_size", "seed", "refit"):
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)
    for col in (
        "stage",
        "dataset",
        "arm",
        "backend",
        "version",
        "kept",
        "error",
    ):
        df[col] = df[col].astype(str)
    df["used_fallback"] = _parse_fallback_col(df["used_fallback"])
    if not df.empty:
        dupes = df.duplicated(subset=list(KEY_COLUMNS), keep=False)
        if bool(dupes.any()):
            sample = df.loc[dupes, list(KEY_COLUMNS)].iloc[0].to_dict()
            raise ValueError(f"{csv_path} has duplicate key row: {sample}")
        slot_grp = df.groupby(
            ["stage", "dataset", "fold", "context_size"], sort=True
        )
        for key, grp in slot_grp:
            if (
                grp["n_train"].dropna().astype(int).nunique() > 1
                or grp["n_test"].dropna().astype(int).nunique() > 1
            ):
                raise ValueError(
                    f"{csv_path} has inconsistent n_train/n_test for {key}"
                )
    return df


def _existing_keys(
    out: pathlib.Path, *, retry_errors: bool
) -> set[tuple[Any, ...]]:
    if not out.exists():
        return set()
    df = read_results_csv(out)
    return {
        tuple(r[c] for c in KEY_COLUMNS)
        for r in df.to_dict(orient="records")
        if not (retry_errors and str(r.get("error", "")).strip())
    }


def _stage_tables(stage: str) -> tuple[str, ...]:
    if stage == "pilot":
        return PILOT_TABLES
    return SELECTION_TABLES if stage == "selection" else CONFIRMATION_TABLES


def _run_stage(
    *,
    stage: str,
    tables: Sequence[str],
    arms: Sequence[str],
    args: argparse.Namespace,
    params_by_backend: Mapping[str, Mapping[str, Any]],
) -> None:
    if args.n_refits < 1 or args.ridge_folds < 2:
        raise ValueError("--n-refits must be >= 1 and --ridge-folds >= 2")
    backends = [spec.partition(":")[0] for spec in args.models]
    model_entries = budget_study._manifest_models(  # noqa: SLF001
        args.models, params_by_backend
    )
    settings: dict[str, Any] = {
        "models": model_entries,
        "folds": [int(f) for f in args.folds],
        "context_sizes": [int(c) for c in args.context_sizes],
        "max_test": int(args.max_test),
        "seed": int(args.seed),
        "n_refits": int(args.n_refits),
        "ridge_folds": int(args.ridge_folds),
        "ridge_alphas": [float(a) for a in args.ridge_alphas],
        "data_home": args.data_home,
    }
    _common.check_header(args.out, COLUMNS)
    _common.set_gpu_memory_limit(args.gpu_memory_gb)
    setup = _common.setup(*backends, root=ROOT)
    commit, dirty = (
        setup["commit"].removesuffix("-dirty"),
        setup["commit"].endswith("-dirty"),
    )
    mpath = args.manifest_path or _common.manifest_path(args.out)
    done: set[tuple[Any, ...]] = set()
    if args.out.exists():
        budget_study._check_resume_compatible(  # noqa: SLF001
            args.out,
            manifest_path=mpath,
            stage=stage,
            commit=commit,
            dirty=dirty,
            comparison_settings=settings,
        )
        if args.resume:
            done = _existing_keys(args.out, retry_errors=args.retry_errors)
            if args.retry_errors:
                budget_study._rewrite_without_errors(args.out)  # noqa: SLF001
        elif bool((read_results_csv(args.out)["stage"] == stage).any()):
            raise ValueError(
                f"{args.out} already contains {stage!r}; pass --resume"
            )
    start = _common.now()
    run_id = f"{start}-{uuid.uuid4().hex[:8]}"
    manifest: dict[str, Any] = {
        "run": run_id,
        "stage": stage,
        "expected_tables": list(tables),
        "expected_arms": list(arms),
        "commit": commit,
        "dirty": dirty,
        "setup": setup,
        "command": list(sys.argv),
        "comparison_settings": settings,
        "splits": {},
        "started": start,
        "ended": None,
    }
    _common.save_manifest(manifest, mpath)
    slot_idx, active_spec = 0, None
    for table_name in tables:
        X, y, mods = _load_multabench_cached(
            table_name, args.data_home, images=not args.no_images
        )
        split_meta: dict[str, Any] = {}
        manifest["splits"][table_name] = split_meta
        splits: dict[tuple[int, int], tuple[Any, Any]] = {}
        for fold, ctx in itertools.product(args.folds, args.context_sizes):
            tr_i, te_i = budget_study._make_split(  # noqa: SLF001
                len(y), fold, ctx, max_test=args.max_test, seed=args.seed
            )
            splits[(int(fold), int(ctx))] = (tr_i, te_i)
            split_meta[f"context_size={ctx},fold={fold}"] = {
                "n_train": int(len(tr_i)),
                "n_test": int(len(te_i)),
                "train_sha256": _common.digest(tr_i),
                "test_sha256": _common.digest(te_i),
            }
        needs_pre = any(
            (
                stage,
                table_name,
                int(f),
                int(c),
                m["backend"],
                m["version"],
                arm,
                int(args.seed),
                int(r),
            )
            not in done
            for f, c, m, arm, r in itertools.product(
                args.folds,
                args.context_sizes,
                model_entries,
                (a for a in arms if a != "tabular_only"),
                range(args.n_refits),
            )
        )
        if needs_pre and mods and splits:
            parts: list[Any] = []
            for pair in splits.values():
                parts.extend(pair)
            used = np.unique(np.concatenate(parts))
            _preencode_table_items(X.iloc[used], mods)
        for fold, ctx in itertools.product(args.folds, args.context_sizes):
            tr_i, te_i = splits[(int(fold), int(ctx))]
            train, test = (X.iloc[tr_i], y[tr_i]), (X.iloc[te_i], y[te_i])
            for m in model_entries:
                if active_spec is not None and active_spec != m["spec"]:
                    lazy.clear_model_cache()
                active_spec = m["spec"]
                for refit in range(args.n_refits):
                    ordered = budget_study._rotated_arms(arms, slot_idx)  # noqa: SLF001
                    slot_idx += 1
                    for arm in ordered:
                        key = (
                            stage,
                            table_name,
                            int(fold),
                            int(ctx),
                            m["backend"],
                            m["version"],
                            arm,
                            int(args.seed),
                            int(refit),
                        )
                        if key in done:
                            continue
                        row: dict[str, Any] = {
                            "stage": stage,
                            "dataset": table_name,
                            "fold": int(fold),
                            "context_size": int(ctx),
                            "arm": arm,
                            "backend": m["backend"],
                            "version": m["version"],
                            "params": m["params"],
                            "seed": int(args.seed),
                            "refit": int(refit),
                            "n_train": int(len(tr_i)),
                            "n_test": int(len(te_i)),
                            "run": run_id,
                        }
                        with _common.peak_memory() as peaks:
                            row |= _fit_and_score_row(
                                model_spec=m["spec"],
                                params_by_backend=params_by_backend,
                                arm=arm,
                                train=train,
                                test=test,
                                modalities=mods,
                                seed=int(args.seed) + int(refit),
                                n_ridge_folds=args.ridge_folds,
                                ridge_alphas=args.ridge_alphas,
                            )
                        row |= peaks
                        _common.append(
                            {c: row.get(c) for c in COLUMNS}, args.out
                        )
                        done.add(key)
        _common.save_manifest(manifest, mpath)
    manifest["ended"] = _common.now()
    _common.save_manifest(manifest, mpath)


def _is_ridge(arm: str) -> bool:
    return arm == RIDGE_ARM or arm.startswith("ridge_")


def _is_design(arm: str) -> bool:
    return arm not in {
        BASELINE,
        CURRENT_NETWORK,
        *REFERENCE_ARMS,
    } and not _is_ridge(arm)


@dataclasses.dataclass(frozen=True)
class PairedStats:
    """Paired CRPS log-ratio and resource stats between two arms."""

    arm: str
    baseline: str
    n_tables: int
    mean_log_ratio: float
    geom_ratio: float
    pct_change: float
    ci_log_low: float
    ci_log_high: float
    ci_geom_low: float
    ci_geom_high: float
    n_tables_worse_2pct: int
    worse_tables_2pct: tuple[str, ...]
    time_ratio: float
    gpu_mem_ratio: float
    fallback_rate: float


@dataclasses.dataclass(frozen=True)
class ArmStats:
    """Per-arm median time, max GPU MiB, and fallback rate."""

    arm: str
    n_rows: int
    median_time_s: float
    max_gpu_mib: float
    fallback_rate: float


@dataclasses.dataclass(frozen=True)
class StageSummary:
    """Decision and metrics summary for one reducer-study stage."""

    stage: str
    decision: str | None
    selected_ridge: str | None
    selected_design: str | None
    beats_default: dict[str, bool]
    replaces_current_network: dict[str, bool]
    criteria_by_arm: dict[str, dict[str, bool]]
    vs_default: dict[str, PairedStats]
    vs_current: dict[str, PairedStats]
    arm_stats: dict[str, ArmStats]
    completeness_issues: tuple[str, ...]


def _valid_rows(df: pd.DataFrame) -> pd.DataFrame:
    crps = df["crps"].to_numpy(dtype=np.float64)
    return df.loc[
        (df["error"].str.strip() == "") & np.isfinite(crps) & (crps > 0.0)
    ].copy()


def _compute_arm_stats(stage_df: pd.DataFrame) -> dict[str, ArmStats]:
    out: dict[str, ArmStats] = {}
    for arm, grp in _valid_rows(stage_df).groupby("arm", sort=True):
        t = grp["fit_seconds"].to_numpy(float) + grp["score_seconds"].to_numpy(
            float
        )
        ft = t[np.isfinite(t) & (t > 0.0)]
        g = grp["peak_gpu_mib"].to_numpy(float)
        fg = g[np.isfinite(g) & (g > 0.0)]
        fb = grp["used_fallback"].to_numpy(float)
        ffb = fb[np.isfinite(fb)]
        out[str(arm)] = ArmStats(
            str(arm),
            int(len(grp)),
            float(np.median(ft)) if ft.size else math.nan,
            float(np.max(fg)) if fg.size else math.nan,
            float(np.mean(ffb)) if ffb.size else math.nan,
        )
    return out


def _compute_paired(
    stage_df: pd.DataFrame, arm: str, *, baseline: str = BASELINE
) -> PairedStats | None:
    """Averages CRPS over refits, folds, contexts, backends, and tables."""
    valid = _valid_rows(stage_df)
    valid["total_time"] = valid["fit_seconds"].to_numpy(float) + valid[
        "score_seconds"
    ].to_numpy(float)
    slots = (
        valid.groupby([*_SLOT_COLS, "arm"], sort=True)
        .agg(
            crps=("crps", "mean"),
            total_time=("total_time", "mean"),
            peak_gpu_mib=("peak_gpu_mib", "max"),
        )
        .reset_index()
    )
    cand, base = (
        slots.loc[slots["arm"] == arm],
        slots.loc[slots["arm"] == baseline],
    )
    if cand.empty or base.empty:
        return None
    cols = [*_SLOT_COLS, "crps", "total_time", "peak_gpu_mib"]
    m = pd.merge(
        cand[cols],
        base[cols],
        on=_SLOT_COLS,
        suffixes=("_c", "_b"),
        how="inner",
    )
    if m.empty:
        return None
    m["lr"] = np.log(m["crps_c"].to_numpy(float) / m["crps_b"].to_numpy(float))
    by_table = (
        m.groupby(["dataset", "backend", "version", "context_size"], sort=True)[
            "lr"
        ]
        .mean()
        .groupby(level=[0, 1, 2])
        .mean()
        .groupby(level=0)
        .mean()
    )
    vals = by_table.to_numpy(dtype=np.float64)
    mean_lr = float(np.mean(vals))
    geom = float(math.exp(mean_lr))
    ci_lo, ci_hi = _common.paired_bootstrap_ci(
        vals, n_boot=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED
    )
    worse = tuple(
        sorted(
            str(t)
            for t, v in by_table.items()
            if math.exp(float(v)) > CONFIRM_TABLE_WORSE_RATIO
        )
    )
    tc, tb = (
        m["total_time_c"].to_numpy(float),
        m["total_time_b"].to_numpy(float),
    )
    ft = np.isfinite(tc) & np.isfinite(tb) & (tc > 0.0) & (tb > 0.0)
    gc, gb = (
        m["peak_gpu_mib_c"].to_numpy(float),
        m["peak_gpu_mib_b"].to_numpy(float),
    )
    fg = np.isfinite(gc) & np.isfinite(gb) & (gc > 0.0) & (gb > 0.0)
    fb = valid.loc[valid["arm"] == arm, "used_fallback"].to_numpy(float)
    ffb = fb[np.isfinite(fb)]
    return PairedStats(
        arm,
        baseline,
        int(len(by_table)),
        mean_lr,
        geom,
        (geom - 1.0) * 100.0,
        ci_lo,
        ci_hi,
        math.exp(ci_lo) if math.isfinite(ci_lo) else math.nan,
        math.exp(ci_hi) if math.isfinite(ci_hi) else math.nan,
        len(worse),
        worse,
        float(np.median(tc[ft]) / np.median(tb[ft]))
        if bool(ft.any())
        else math.nan,
        float(np.max(gc[fg]) / np.max(gb[fg])) if bool(fg.any()) else math.nan,
        float(np.mean(ffb)) if ffb.size else math.nan,
    )


def _check_completeness(
    stage_df: pd.DataFrame,
    stage: str,
    manifest_runs: Sequence[Mapping[str, Any]],
) -> list[str]:
    runs = [dict(r) for r in manifest_runs if r.get("stage") == stage]
    if not runs:
        return [f"manifest has no run entry for stage {stage!r}"]
    issues: list[str] = []
    ref, ref_s = (
        runs[0],
        _common._canonical_settings(runs[0].get("comparison_settings", {})),  # noqa: SLF001
    )
    for run in runs[1:]:
        cur = _common._canonical_settings(run.get("comparison_settings", {}))  # noqa: SLF001
        if diffs := _common._diff_run_keys(  # noqa: SLF001
            str(ref.get("commit", "")),
            bool(ref.get("dirty", False)),
            ref_s,
            str(run.get("commit", "")),
            bool(run.get("dirty", False)),
            cur,
        ):
            issues.append(f"stage {stage!r} mixes runs: {', '.join(diffs)}")
    table_set: set[str] = set()
    for r in runs:
        table_set.update(str(t) for t in r.get("expected_tables", []))
    tables = sorted(table_set)
    arms = [str(a) for a in ref.get("expected_arms", [])]
    models = [
        (str(e["backend"]), str(e["version"]))
        if isinstance(e, Mapping)
        else (str(e).partition(":")[0], str(e).partition(":")[2])
        for e in ref_s.get("models", [])
    ]
    folds = [int(f) for f in ref_s.get("folds", [])]
    ctxs = [int(c) for c in ref_s.get("context_sizes", [])]
    seed, n_refits = (
        int(ref_s.get("seed", DEFAULT_SEED)),
        int(ref_s.get("n_refits", 1)),
    )
    if not (tables and arms and models and folds and ctxs):
        return [*issues, f"stage {stage!r} manifest lacks expected grid"]
    lookup = {
        (
            str(r["dataset"]),
            str(r["backend"]),
            str(r["version"]),
            int(r["context_size"]),
            int(r["fold"]),
            str(r["arm"]),
            int(r["seed"]),
            int(r["refit"]),
        ): r
        for r in stage_df.to_dict(orient="records")
    }
    miss = bad = 0
    for table, (backend, ver), ctx, fold, arm, refit in itertools.product(
        tables, models, ctxs, folds, arms, range(n_refits)
    ):
        rec = lookup.get((table, backend, ver, ctx, fold, arm, seed, refit))
        if rec is None:
            miss += 1
        else:
            crps = float(rec.get("crps", math.nan))
            if str(rec.get("error", "")).strip() or not (
                math.isfinite(crps) and crps > 0.0
            ):
                bad += 1
    if miss:
        issues.append(f"missing {miss} expected slot(s) in {stage}")
    if bad:
        issues.append(f"invalid/failed {bad} expected slot(s) in {stage}")
    return issues


def summarize_frame(
    frame: pd.DataFrame,
    manifest_runs: Sequence[Mapping[str, Any]] | None,
    *,
    stage: str | None = None,
) -> StageSummary:
    """Applies pre-registered #455 decision rules to a results DataFrame."""
    stages = sorted(str(s) for s in frame["stage"].unique())
    st = stage or (stages[0] if stages else "selection")
    stage_df = frame.loc[frame["stage"] == st]
    arm_stats = _compute_arm_stats(stage_df)
    arms = [str(a) for a in sorted(stage_df["arm"].unique()) if a != BASELINE]
    vs_def = {
        a: p
        for a in arms
        if (p := _compute_paired(stage_df, a, baseline=BASELINE)) is not None
    }
    vs_cur = {
        a: p
        for a in arms
        if _is_design(a)
        and (p := _compute_paired(stage_df, a, baseline=CURRENT_NETWORK))
        is not None
    }

    def _make(
        dec: str | None,
        issues: tuple[str, ...] = (),
        sel_r: str | None = None,
        sel_d: str | None = None,
        beats: dict[str, bool] | None = None,
        reps: dict[str, bool] | None = None,
        crit: dict[str, dict[str, bool]] | None = None,
    ) -> StageSummary:
        return StageSummary(
            st,
            dec,
            sel_r,
            sel_d,
            beats or {},
            reps or {},
            crit or {},
            vs_def,
            vs_cur,
            arm_stats,
            issues,
        )

    if manifest_runs is None:
        return _make(None, ("no manifest provided: decision withheld",))
    if issues := _check_completeness(stage_df, st, manifest_runs):
        return _make("no_conclusion", tuple(issues))
    if st == "selection":
        r_c = [a for a in vs_def if _is_ridge(a)]
        d_c = [a for a in vs_def if _is_design(a)]
        br = min(r_c, key=lambda a: vs_def[a].mean_log_ratio) if r_c else None
        bd = min(d_c, key=lambda a: vs_def[a].mean_log_ratio) if d_c else None
        sel_r = br if br and vs_def[br].mean_log_ratio < 0.0 else None
        sel_d = bd if bd and vs_def[bd].mean_log_ratio < 0.0 else None
        return _make(
            "proceed" if (sel_r or sel_d) else "stop_keep_default",
            sel_r=sel_r,
            sel_d=sel_d,
        )
    if st == "confirmation":
        beats, reps, crit_map = {}, {}, {}
        for arm, stats in sorted(vs_def.items()):
            if not (_is_ridge(arm) or _is_design(arm)):
                continue
            crit = {
                "gain_ge_1pct": stats.geom_ratio <= CONFIRM_MIN_GAIN_RATIO,
                "ci_below_0": (
                    math.isfinite(stats.ci_log_high) and stats.ci_log_high < 0.0
                ),
                "at_most_3_tables_worse_2pct": (
                    stats.n_tables_worse_2pct <= CONFIRM_MAX_WORSE_TABLES
                ),
            }
            crit_map[arm] = crit
            beats[arm] = all(crit.values())
            if _is_design(arm):
                pc = vs_cur.get(arm)
                reps[arm] = bool(
                    pc is not None
                    and math.isfinite(pc.ci_log_high)
                    and pc.ci_log_high < 0.0
                )
        winners = sorted(
            a for a in set(beats) | set(reps) if beats.get(a) or reps.get(a)
        )
        return _make(
            f"adopt:{','.join(winners)}" if winners else "keep_default",
            beats=beats,
            reps=reps,
            crit=crit_map,
        )
    return _make("pilot_complete")


def summarize_csv(
    csv_path: pathlib.Path,
    *,
    manifest_path: pathlib.Path | None = None,
    stage: str | None = None,
) -> StageSummary:
    """Reads a study CSV and optional manifest and summarizes one stage."""
    mpath = manifest_path or _common.manifest_path(csv_path)
    runs = _common.load_manifest(mpath) if mpath.exists() else None
    return summarize_frame(read_results_csv(csv_path), runs, stage=stage)


def _fmt_num(val: float, fmt: str = ".2f") -> str:
    return f"{val:{fmt}}" if math.isfinite(val) else "n/a"


def _fmt_paired_section(
    title: str, stats_map: Mapping[str, PairedStats], *, with_resources: bool
) -> list[str]:
    if not stats_map:
        return []
    head = "| Arm | Tables | Mean change | 95% CI | >2% worse |" + (
        " Time | GPU |" if with_resources else ""
    )
    sep = "| --- | ---: | ---: | :---: | ---: |" + (
        " ---: | ---: |" if with_resources else ""
    )
    lines = ["", f"## {title}", "", head, sep]
    for arm, ps in sorted(stats_map.items()):
        lo, hi = (ps.ci_geom_low - 1.0) * 100.0, (ps.ci_geom_high - 1.0) * 100.0
        ci = (
            f"[{lo:+.2f}%, {hi:+.2f}%]"
            if math.isfinite(lo) and math.isfinite(hi)
            else "n/a"
        )
        extra = (
            f" {_fmt_num(ps.time_ratio)}x | {_fmt_num(ps.gpu_mem_ratio)}x |"
            if with_resources
            else ""
        )
        lines.append(
            f"| `{arm}` | {ps.n_tables} | {ps.pct_change:+.2f}% | {ci} | "
            f"{ps.n_tables_worse_2pct} |{extra}"
        )
    return lines


def format_markdown_report(summary: StageSummary) -> str:
    """Formats a ``StageSummary`` as Markdown including Rule 5 metrics."""
    lines = [
        f"# Reducer Study Summary ({summary.stage})",
        "",
        f"- **Decision:** `{summary.decision}`",
    ]
    if summary.stage == "selection":
        lines.extend(
            [
                f"- **Selected ridge:** `{summary.selected_ridge}`",
                f"- **Selected design:** `{summary.selected_design}`",
            ]
        )
    if summary.completeness_issues:
        lines.append(
            "- **Completeness issues:** "
            + "; ".join(summary.completeness_issues)
        )
    base = summary.arm_stats.get(BASELINE)
    bt = base.median_time_s if base else math.nan
    bg = base.max_gpu_mib if base else math.nan
    lines.extend(
        [
            "",
            "## Arm resources and fallback rate",
            "",
            "| Arm | Rows | Median time (s) | Time vs default | Max GPU (MiB) |"
            " GPU vs default | Fallback rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm, st in sorted(summary.arm_stats.items()):
        tr = st.median_time_s / bt if bt > 0 else math.nan
        gr = st.max_gpu_mib / bg if bg > 0 else math.nan
        lines.append(
            f"| `{arm}` | {st.n_rows} | {_fmt_num(st.median_time_s)} | "
            f"{_fmt_num(tr)}x | {_fmt_num(st.max_gpu_mib, '.1f')} | "
            f"{_fmt_num(gr)}x | {_fmt_num(st.fallback_rate, '.3f')} |"
        )
    lines.extend(
        _fmt_paired_section(
            "Paired CRPS vs default", summary.vs_default, with_resources=True
        )
    )
    lines.extend(
        _fmt_paired_section(
            f"Paired CRPS vs {CURRENT_NETWORK}",
            summary.vs_current,
            with_resources=False,
        )
    )
    if summary.beats_default:
        lines.extend(["", "## Confirmation criteria"])
        for arm, ok in sorted(summary.beats_default.items()):
            lines.append(
                f"- `{arm}` beats_default: **{'PASS' if ok else 'FAIL'}**"
            )
            if arm in summary.replaces_current_network:
                rep = summary.replaces_current_network[arm]
                lines.append(
                    f"- `{arm}` replaces_current_network: "
                    f"**{'PASS' if rep else 'FAIL'}**"
                )
    return "\n".join(lines) + "\n"


def _dry_run(
    tables: Sequence[str], arms: Sequence[str], args: argparse.Namespace
) -> None:
    failures: list[str] = []
    planned = 0
    for table_name in tables:
        try:
            X, y, mods = _load_multabench_cached(
                table_name, args.data_home, images=not args.no_images
            )
            cols = _build_column_encoders(mods)
            for fold, ctx in itertools.product(args.folds, args.context_sizes):
                budget_study._make_split(  # noqa: SLF001
                    len(y), fold, ctx, max_test=args.max_test, seed=args.seed
                )
                for arm in arms:
                    build_estimator(
                        arm,
                        cols,
                        _DryRunModel(),
                        seed=args.seed,
                        n_ridge_folds=args.ridge_folds,
                        ridge_alphas=args.ridge_alphas,
                    )
                planned += len(args.models) * len(arms) * args.n_refits
            print(
                f"OK {table_name}: rows={len(y)} "
                f"table_cols={X.shape[1] - len(mods)} modalities={dict(mods)}",
                flush=True,
            )
        except Exception as error:  # noqa: BLE001 - report every table.
            failures.append(f"{table_name}: {error}")
            print(f"FAIL {table_name}: {error}", flush=True)
    print(
        f"Dry-run complete: {len(tables) - len(failures)}/{len(tables)} "
        f"tables ok, {len(failures)} failed, {planned} planned run rows "
        "(0 weights loaded).",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--stage", choices=("pilot", "selection", "confirmation"), default=None
    )
    p.add_argument("--tables", nargs="+", default=None)
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    p.add_argument(
        "--param", action="append", type=_common.parse_param, default=[]
    )
    p.add_argument(
        "--folds",
        type=int,
        nargs="+",
        choices=range(6),
        default=list(DEFAULT_FOLDS),
    )
    p.add_argument(
        "--context-sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_CONTEXT_SIZES),
    )
    p.add_argument("--max-test", type=int, default=DEFAULT_MAX_TEST)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--n-refits", type=int, default=DEFAULT_N_REFITS)
    p.add_argument("--ridge-folds", type=int, default=DEFAULT_RIDGE_FOLDS)
    p.add_argument(
        "--ridge-alphas",
        type=float,
        nargs="+",
        default=list(DEFAULT_RIDGE_ALPHAS),
    )
    p.add_argument("--data-home", default=None)
    for flag in (
        "--no-images",
        "--resume",
        "--retry-errors",
        "--dry-run",
        "--summarize",
        "--download-weights",
    ):
        p.add_argument(flag, action="store_true")
    p.add_argument("--gpu-memory-gb", type=float, default=14.0)
    p.add_argument("--out", type=pathlib.Path, default=None)
    p.add_argument("--manifest-path", type=pathlib.Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    """Runs or summarizes the #455 adaptive-reducer study."""
    args = _parser().parse_args(argv)
    if args.summarize:
        if args.out is None:
            raise ValueError("--summarize requires --out")
        s = summarize_csv(
            args.out, manifest_path=args.manifest_path, stage=args.stage
        )
        print(format_markdown_report(s), end="")
        return
    stage = args.stage or "pilot"
    tables = tuple(args.tables) if args.tables else _stage_tables(stage)
    arms = tuple(args.arms)
    if args.dry_run:
        _dry_run(tables, arms, args)
        return
    if args.out is None:
        raise ValueError("--out is required unless --dry-run")
    params = _common.collect_params(
        args.param, [s.partition(":")[0] for s in args.models]
    )
    _common.check_backends(
        args.models,
        params,
        task="regression",
        check_weights=True,
        download_weights=args.download_weights,
    )
    budget_study._check_encoder_caches(download_weights=args.download_weights)  # noqa: SLF001
    _run_stage(
        stage=stage,
        tables=tables,
        arms=arms,
        args=args,
        params_by_backend=params,
    )
    s = summarize_csv(args.out, manifest_path=args.manifest_path, stage=stage)
    print(format_markdown_report(s), end="", flush=True)


if __name__ == "__main__":
    main()
