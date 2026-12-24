# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Fresh query corruption study harness for issue #574.

Compares ``design_fresh`` (455-2) against ``design_fresh_corrupted``
(study-only prototype in ``benchmarks/_fresh_corruption.py``) across the 8
MulTaBench selection tables, scoring each fit at removal rates ``0.0``,
``0.25``, and ``0.50``, and optionally comparing permutation removal
attributions.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Hashable, Mapping, Sequence
import math
import os
import pathlib
import sys
import time
import traceback
from typing import Any, cast

import _common
import _corruption_study_summary as _summary
import _fresh_corruption
import budget_study
import numpy as np
import pandas as pd
from PIL import Image
import reducer_study

import lazy
from lazy import encoders

ROOT = pathlib.Path(__file__).resolve().parent.parent
TABLES: tuple[str, ...] = reducer_study.SELECTION_TABLES
ARMS: tuple[str, ...] = (
    _summary.BASELINE_ARM,
    _summary.CORRUPT_ARM,
)
REMOVAL_RATES: tuple[float, ...] = _summary.REMOVAL_RATES
DEFAULT_MODELS: tuple[str, ...] = ("tabpfn", "tabicl")
DEFAULT_CONTEXT_SIZE = 4096
DEFAULT_FOLD = 0
DEFAULT_SEEDS: tuple[int, ...] = (0,)
DEFAULT_N_REFITS = 3
DEFAULT_MAX_TEST = 1000
DEFAULT_EXPLAIN_ROWS = 32
DEFAULT_EXPLAIN_REPEATS = 5
KEY_COLS: tuple[str, ...] = _summary.KEY_COLS
COLUMNS: tuple[str, ...] = (
    "dataset",
    "fold",
    "context_size",
    "backend",
    "version",
    "seed",
    "refit",
    "arm",
    "removal_rate",
    "n_train",
    "n_test",
    "n_features",
    "kept",
    "used_fallback",
    "best_step",
    "best_val_loss",
    "default_val_loss",
    "crps",
    "cde_loss",
    "nll",
    "rmse",
    "fit_seconds",
    "score_seconds",
    "peak_rss_mib",
    "peak_gpu_mib",
    "peak_gpu_reserved_mib",
    "status",
    "error",
)


def _attr_path(out: pathlib.Path) -> pathlib.Path:
    return out.with_name(f"{out.stem}_attributions.csv")


def _col_attr_path(out: pathlib.Path) -> pathlib.Path:
    return out.with_name(f"{out.stem}_column_attributions.csv")


def _extract_best_val_loss(tabularizer: Any) -> float:
    """Reads the best validation loss from a fitted Tabularizer history."""
    history = getattr(tabularizer, "history_", None)
    if (
        not isinstance(history, pd.DataFrame)
        or history.empty
        or history.shape[1] < 2
    ):
        return math.nan
    vals = pd.to_numeric(history.iloc[:, 1], errors="coerce").to_numpy(
        dtype=np.float64
    )
    step = getattr(tabularizer, "best_step_", None)
    if step is not None:
        try:
            idx = int(step)
            if 0 <= idx < len(vals) and math.isfinite(float(vals[idx])):
                return float(vals[idx])
        except (TypeError, ValueError):
            pass
    if bool(np.isfinite(vals).any()):
        return float(np.nanmin(vals))
    return math.nan


def _expected_slots(
    tables: Sequence[str],
    fold: int,
    context_size: int,
    backends: Sequence[str],
    seeds: Sequence[int],
    n_refits: int,
    removal_rates: Sequence[float] = REMOVAL_RATES,
) -> set[tuple[Any, ...]]:
    slots: set[tuple[Any, ...]] = set()
    for table in tables:
        for backend in backends:
            for seed in seeds:
                for refit in range(int(n_refits)):
                    for arm in ARMS:
                        for rate in removal_rates:
                            slots.add(
                                (
                                    str(table),
                                    int(fold),
                                    int(context_size),
                                    str(backend),
                                    int(seed),
                                    int(refit),
                                    arm,
                                    round(float(rate), 4),
                                )
                            )
    return slots


def _load_done(out: pathlib.Path) -> set[tuple[Any, ...]]:
    if not out.exists():
        return set()
    df = pd.read_csv(out)
    if df.empty:
        return set()
    dedup = _common.keep_last_rows(df, KEY_COLS, round_cols={"removal_rate": 4})
    done_df = dedup[dedup["status"].isin(["ok", "oom"])]
    return {
        (
            str(d),
            int(f),
            int(c),
            str(b),
            int(s),
            int(r),
            str(a),
            round(float(rr), 4),
        )
        for d, f, c, b, s, r, a, rr in zip(
            done_df["dataset"].tolist(),
            done_df["fold"].tolist(),
            done_df["context_size"].tolist(),
            done_df["backend"].tolist(),
            done_df["seed"].tolist(),
            done_df["refit"].tolist(),
            done_df["arm"].tolist(),
            done_df["removal_rate"].tolist(),
            strict=True,
        )
    }


def _fit_and_score_arm(
    *,
    dataset: str,
    fold: int,
    context_size: int,
    model_spec: str,
    params_by_backend: Mapping[str, Mapping[str, Any]],
    seed: int,
    refit: int,
    arm: str,
    train: tuple[pd.DataFrame, np.ndarray[Any, Any]],
    test: tuple[pd.DataFrame, np.ndarray[Any, Any]],
    modalities: Mapping[str, str],
    removal_rates: Sequence[float] = REMOVAL_RATES,
    make_model_fn: Callable[[int], Any] | None = None,
    col_encoders: Mapping[str, Any] | None = None,
    dry_run: bool = False,
) -> tuple[list[dict[str, Any]], Any | None]:
    """Fits one arm once and scores at every requested removal rate."""
    backend, version, _ = _common.model_identity(model_spec, params_by_backend)
    run_seed = int(seed) * 100 + int(refit)
    X_tr, y_tr = train
    X_te, y_te = test
    mem: dict[str, float] = {
        "peak_rss_mib": math.nan,
        "peak_gpu_mib": math.nan,
        "peak_gpu_reserved_mib": math.nan,
    }
    base_row: dict[str, Any] = {
        "dataset": dataset,
        "fold": int(fold),
        "context_size": int(context_size),
        "backend": backend,
        "version": version,
        "seed": int(seed),
        "refit": int(refit),
        "arm": arm,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "n_features": math.nan,
        "kept": "",
        "used_fallback": "",
        "best_step": math.nan,
        "best_val_loss": math.nan,
        "default_val_loss": math.nan,
        "fit_seconds": math.nan,
        "score_seconds": math.nan,
        "peak_rss_mib": math.nan,
        "peak_gpu_mib": math.nan,
        "peak_gpu_reserved_mib": math.nan,
        "status": "ok",
        "error": "",
    }
    est_box: list[Any] = [None]
    scored_rows: list[dict[str, Any]] = []
    try:
        model = (
            make_model_fn(run_seed)
            if make_model_fn is not None
            else _common.make_model(
                model_spec, params_by_backend, run_seed, task="regression"
            )
        )
        if ver := model.get_params().get("version"):
            base_row["version"] = str(ver)
        cols = (
            dict(col_encoders)
            if col_encoders is not None
            else budget_study._build_column_encoders(modalities)  # noqa: SLF001
        )
        est = reducer_study.build_estimator(arm, cols, model, seed=run_seed)
        est_box[0] = est

        def _exec() -> None:
            t0 = time.perf_counter()
            est.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0
            final = getattr(est, "_final_estimator", est)
            kept = str(getattr(est[0], "kept_", ""))
            step = getattr(est[0], "best_step_", math.nan)
            def_loss = getattr(est[0], "default_loss_", math.nan)
            base_row["n_features"] = float(final.n_features_in_)
            base_row["fit_seconds"] = float(fit_s)
            base_row["kept"] = kept
            base_row["used_fallback"] = (
                "1" if kept == "default" else ("0" if kept else "")
            )
            base_row["best_step"] = (
                float(step) if step is not None else math.nan
            )
            base_row["best_val_loss"] = _extract_best_val_loss(est[0])
            base_row["default_val_loss"] = (
                float(def_loss)
                if def_loss is not None and math.isfinite(float(def_loss))
                else math.nan
            )
            for rate in removal_rates:
                X_eval = _fresh_corruption.remove_test_items(
                    X_te,
                    modalities,
                    float(rate),
                    seed=run_seed + 1000 + round(float(rate) * 100),
                )
                t1 = time.perf_counter()
                metrics = _common.score(est, X_eval, y_te)
                score_s = time.perf_counter() - t1
                scored_rows.append(
                    {
                        **base_row,
                        "removal_rate": float(rate),
                        **metrics,
                        "score_seconds": float(score_s),
                    }
                )

        if dry_run:
            _exec()
        else:
            with _common.peak_memory() as mem:
                _exec()
        for row in scored_rows:
            row["peak_rss_mib"] = float(mem.get("peak_rss_mib", math.nan))
            row["peak_gpu_mib"] = float(mem.get("peak_gpu_mib", math.nan))
            row["peak_gpu_reserved_mib"] = float(
                mem.get("peak_gpu_reserved_mib", math.nan)
            )
        return scored_rows, est_box[0]
    except Exception as exc:  # noqa: BLE001 - record failure and continue.
        traceback.print_exc()
        status = "oom" if _common.is_oom_error(exc) else "error"
        err = _common.message(exc)
        err_rows = [
            {
                **base_row,
                "removal_rate": float(rate),
                "crps": math.nan,
                "cde_loss": math.nan,
                "nll": math.nan,
                "rmse": math.nan,
                "peak_rss_mib": float(mem.get("peak_rss_mib", math.nan)),
                "peak_gpu_mib": float(mem.get("peak_gpu_mib", math.nan)),
                "peak_gpu_reserved_mib": float(
                    mem.get("peak_gpu_reserved_mib", math.nan)
                ),
                "status": status,
                "error": err,
            }
            for rate in removal_rates
        ]
        return err_rows, None


def _run_dry(args: argparse.Namespace) -> int:
    """Validates all 8 selection tables and Checks 1, 2, and 3 on CPU."""
    for table_name in args.tables:
        X, y, mods = budget_study._load_multabench_cached(  # noqa: SLF001
            table_name, args.data_home, images=not args.no_images
        )
        tr_idx, te_idx = budget_study._make_split(  # noqa: SLF001
            len(y),
            args.fold,
            args.context_size,
            max_test=args.max_test,
            seed=args.seeds[0],
        )
        cols = budget_study._build_column_encoders(mods)  # noqa: SLF001
        for arm in ARMS:
            reducer_study.build_estimator(
                arm,
                cols,
                reducer_study._DryRunModel(),  # noqa: SLF001
                seed=args.seeds[0],
            )
        print(
            f"OK {table_name}: n_train={len(tr_idx)} n_test={len(te_idx)}"
            f" modalities={dict(mods)}"
        )

    # Synthetic Checks 1 & 3 on mixed text + image + scalar DataFrame.
    rng = np.random.default_rng(574)
    X_syn = pd.DataFrame(
        {
            "txt": [f"word{i} extra{i}" for i in range(40)],
            "img": [
                rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
                for _ in range(40)
            ],
            "num": rng.normal(size=40),
        }
    )
    y_syn = rng.normal(size=40)
    mods_syn = {"txt": "text", "img": "image"}

    # Use row-independent encoders so re-encoding a query slice matches.
    class _RowTextEncoder(encoders.BaseEncoder):
        modality = "text"

        def __init__(
            self, width: int = 8, batch_size: int = 64, cache: bool = False
        ) -> None:
            self.width = width
            self.batch_size = batch_size
            self.cache = cache

        def _width(self) -> int:
            return self.width

        def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
            out = np.zeros((len(items), self.width), dtype=np.float32)
            for i, item in enumerate(items):
                s = str(item)
                out[i, 0] = float(len(s)) / 10.0
                out[i, 1] = float(sum(ord(ch) for ch in s) % 97) / 97.0
                out[i, 2] = float(len(s.split())) / 5.0
            return out

    class _RowImageEncoder(encoders.BaseEncoder):
        modality = "image"

        def __init__(
            self, width: int = 8, batch_size: int = 64, cache: bool = False
        ) -> None:
            self.width = width
            self.batch_size = batch_size
            self.cache = cache

        def _width(self) -> int:
            return self.width

        def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
            out = np.zeros((len(items), self.width), dtype=np.float32)
            for i, item in enumerate(items):
                if isinstance(item, (str, os.PathLike)):
                    with Image.open(item) as img:
                        arr = np.asarray(img, dtype=np.float32)
                else:
                    arr = np.asarray(item, dtype=np.float32)
                out[i, 0] = float(np.mean(arr)) / 255.0
                out[i, 1] = float(np.std(arr)) / 255.0
            return out

    cols_syn: dict[str, Any] = {
        "txt": _RowTextEncoder(width=8),
        "img": _RowImageEncoder(width=8),
    }
    red_a = encoders.AdaptiveReducer(
        resample_queries=True,
        n_steps=2,
        validate_first=0,
        patience=None,
        random_state=574,
    )
    red_b = encoders.AdaptiveReducer(
        resample_queries=True,
        n_steps=2,
        validate_first=0,
        patience=None,
        random_state=574,
    )
    red_c = encoders.AdaptiveReducer(
        resample_queries=True,
        n_steps=2,
        validate_first=0,
        patience=None,
        random_state=574,
    )
    est_base = lazy.make_pipeline(
        lazy.Tabularizer(
            cast(Mapping[Hashable, Any], cols_syn),
            reducer=red_a,
            random_state=574,
        ),
        reducer_study._DryRunDiffModel(device="cpu"),  # noqa: SLF001
    ).fit(X_syn, y_syn)
    est_zero = lazy.make_pipeline(
        _fresh_corruption.CorruptingTabularizer(
            cols_syn,
            reducer=red_b,
            corruption=_fresh_corruption.FreshCorruptionConfig.none(),
            corruption_seed=574,
            modalities=mods_syn,
            record_diagnostics=True,
            random_state=574,
        ),
        reducer_study._DryRunDiffModel(device="cpu"),  # noqa: SLF001
    ).fit(X_syn, y_syn)
    np.testing.assert_allclose(
        est_base[0].history_.to_numpy(),
        est_zero[0].history_.to_numpy(),
        rtol=1e-10,
        atol=1e-10,
    )
    est_corr = lazy.make_pipeline(
        _fresh_corruption.CorruptingTabularizer(
            cols_syn,
            reducer=red_c,
            corruption=_fresh_corruption.FreshCorruptionConfig(),
            corruption_seed=574,
            modalities=mods_syn,
            record_diagnostics=True,
            random_state=574,
        ),
        reducer_study._DryRunDiffModel(device="cpu"),  # noqa: SLF001
    ).fit(X_syn, y_syn)
    assert est_corr[0].support_clean_checks_
    assert all(est_corr[0].support_clean_checks_)
    print("corruption_study dry-run: Checks 1 & 3 OK")
    return 0


def _run_smoke(args: argparse.Namespace) -> int:
    """Runs a tiny CPU smoke on letterboxd_movies with cached causilo:v1.0."""
    if not lazy.is_cached("causilo", "v1.0"):
        raise RuntimeError("causilo:v1.0 weights are not cached locally")
    X, y, mods = budget_study._load_multabench_cached(  # noqa: SLF001
        "letterboxd_movies", args.data_home, images=True
    )
    valid = np.flatnonzero(np.isfinite(y))
    X_tr, y_tr = X.iloc[valid[:48]].reset_index(drop=True), y[valid[:48]]
    X_te, y_te = X.iloc[valid[48:68]].reset_index(drop=True), y[valid[48:68]]
    cols = {
        col: reducer_study._DryRunRandomEncoder(  # noqa: SLF001
            width=8, random_state=574 + idx
        )
        for idx, col in enumerate(mods)
    }

    class _SmokeImageEncoder(encoders.BaseEncoder):
        modality = "image"

        def __init__(
            self, width: int = 8, batch_size: int = 64, cache: bool = False
        ) -> None:
            self.width = width
            self.batch_size = batch_size
            self.cache = cache

        def _width(self) -> int:
            return self.width

        def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
            out = np.zeros((len(items), self.width), dtype=np.float32)
            for i, item in enumerate(items):
                if isinstance(item, (str, os.PathLike)):
                    with Image.open(item) as img:
                        arr = np.asarray(img, dtype=np.float32)
                else:
                    arr = np.asarray(item, dtype=np.float32)
                out[i, 0] = float(np.mean(arr)) / 255.0
                out[i, 1] = float(np.std(arr)) / 255.0
            return out

    cols_smoke: dict[str, Any] = {}
    for col, mod in mods.items():
        cols_smoke[col] = (
            _SmokeImageEncoder(width=8) if mod == "image" else cols[col]
        )

    def _make_causilo(seed: int) -> Any:
        return lazy.LazyModel(
            "causilo",
            version="v1.0",
            n_estimators=1,
            device="cpu",
            random_state=seed,
            progress=False,
        )

    fitted: dict[str, Any] = {}
    for arm in ARMS:
        model = _make_causilo(0)
        red = encoders.AdaptiveReducer(
            resample_queries=True,
            n_steps=2,
            validate_first=0,
            patience=None,
            random_state=0,
        )
        tab: Any = (
            _fresh_corruption.CorruptingTabularizer(
                cols_smoke,
                reducer=red,
                corruption=_fresh_corruption.FreshCorruptionConfig(),
                corruption_seed=0,
                modalities=mods,
                record_diagnostics=True,
                random_state=0,
            )
            if arm == _summary.CORRUPT_ARM
            else lazy.Tabularizer(
                cast(Mapping[Hashable, Any], cols_smoke),
                reducer=red,
                random_state=0,
            )
        )
        est = lazy.make_pipeline(tab, model).fit(X_tr, y_tr)
        if arm == _summary.CORRUPT_ARM:
            assert est[0].support_clean_checks_
            assert all(est[0].support_clean_checks_)
        for rate in REMOVAL_RATES:
            X_ev = _fresh_corruption.remove_test_items(
                X_te, mods, rate, seed=574 + round(rate * 100)
            )
            sc = _common.score(est, X_ev, y_te)
            assert math.isfinite(sc["crps"])
            print(f"smoke OK {arm} rate={rate:.2f}: crps={sc['crps']:.4f}")
        fitted[arm] = est
    attr = _fresh_corruption.compare_removal_attributions(
        fitted[_summary.BASELINE_ARM],
        fitted[_summary.CORRUPT_ARM],
        X_te,
        y_te,
        modalities=mods,
        seed=574,
        n_rows=10,
        n_repeats=2,
    )
    per_column = attr.pop("per_column", [])
    assert len(per_column) == X_te.shape[1]
    assert all(
        math.isfinite(float(c["removal_delta_crps_clean"]))
        and math.isfinite(float(c["removal_delta_crps_corrupt"]))
        for c in per_column
    )
    print(f"smoke OK attributions (n_cols={len(per_column)}): {attr}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("corruption_study.csv"),
    )
    p.add_argument("--tables", nargs="+", default=list(TABLES))
    p.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    p.add_argument(
        "--param", action="append", type=_common.parse_param, default=[]
    )
    p.add_argument("--fold", type=int, default=DEFAULT_FOLD)
    p.add_argument("--context-size", type=int, default=DEFAULT_CONTEXT_SIZE)
    p.add_argument("--max-test", type=int, default=DEFAULT_MAX_TEST)
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--n-refits", type=int, default=DEFAULT_N_REFITS)
    p.add_argument(
        "--removal-rates",
        type=float,
        nargs="+",
        default=list(REMOVAL_RATES),
    )
    p.add_argument("--explain-rows", type=int, default=DEFAULT_EXPLAIN_ROWS)
    p.add_argument(
        "--explain-repeats", type=int, default=DEFAULT_EXPLAIN_REPEATS
    )
    p.add_argument("--gpu-memory-gb", type=float, default=14.0)
    p.add_argument("--data-home", default=None)
    p.add_argument("--no-images", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--summarize", type=pathlib.Path, default=None)
    p.add_argument("--n-boot", type=int, default=10_000)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the #574 fresh query corruption study."""
    args = _build_parser().parse_args(argv)
    if args.dry_run:
        return _run_dry(args)
    if args.smoke:
        return _run_smoke(args)
    if args.summarize is not None:
        df = pd.read_csv(args.summarize)
        backends = [spec.partition(":")[0] for spec in args.models]
        expected = _expected_slots(
            args.tables,
            args.fold,
            args.context_size,
            backends,
            args.seeds,
            args.n_refits,
            removal_rates=args.removal_rates,
        )
        attr_file = _attr_path(args.summarize)
        attr_df = pd.read_csv(attr_file) if attr_file.is_file() else None
        summary = _summary.summarize_results(
            df,
            expected_slots=expected,
            attributions_df=attr_df,
            n_boot=args.n_boot,
        )
        print(_summary.format_report(summary))
        return 0 if summary["verdict"] != "undecided" else 2

    backends = [spec.partition(":")[0] for spec in args.models]
    params = _common.collect_params(args.param, backends)
    _common.check_backends(
        args.models, params, task="regression", check_weights=True
    )
    budget_study._check_encoder_caches(download_weights=False)  # noqa: SLF001
    _common.set_gpu_memory_limit(args.gpu_memory_gb)

    setup = _common.setup(*backends, root=ROOT)
    commit = setup["commit"].removesuffix("-dirty")
    dirty = setup["commit"].endswith("-dirty")
    settings = {
        "tables": list(args.tables),
        "models": list(args.models),
        "fold": int(args.fold),
        "context_size": int(args.context_size),
        "seeds": [int(s) for s in args.seeds],
        "n_refits": int(args.n_refits),
        "max_test": int(args.max_test),
        "removal_rates": [float(r) for r in args.removal_rates],
    }
    if args.resume:
        _common.check_manifest_compatible(
            args.out, commit=commit, dirty=dirty, settings=settings
        )
        _common.check_header(args.out, COLUMNS)
    _common.save_manifest(
        {
            "run": _common.now(),
            "commit": commit,
            "dirty": dirty,
            "setup": setup,
            "command": list(sys.argv),
            "comparison_settings": settings,
        },
        _common.manifest_path(args.out),
    )

    done = _load_done(args.out) if args.resume else set()
    attr_out = _attr_path(args.out)
    col_attr_out = _col_attr_path(args.out)
    for table_name in args.tables:
        X, y, mods = budget_study._load_multabench_cached(  # noqa: SLF001
            table_name, args.data_home, images=not args.no_images
        )
        for seed in args.seeds:
            tr_idx, te_idx = budget_study._make_split(  # noqa: SLF001
                len(y),
                args.fold,
                args.context_size,
                max_test=args.max_test,
                seed=int(seed),
            )
            X_tr, y_tr = X.iloc[tr_idx].reset_index(drop=True), y[tr_idx]
            X_te, y_te = X.iloc[te_idx].reset_index(drop=True), y[te_idx]
            for model_spec in args.models:
                backend = model_spec.partition(":")[0]
                for refit in range(int(args.n_refits)):
                    fitted_arms: dict[str, Any] = {}
                    for arm in ARMS:
                        needed_rates = [
                            float(r)
                            for r in args.removal_rates
                            if (
                                table_name,
                                int(args.fold),
                                int(args.context_size),
                                backend,
                                int(seed),
                                int(refit),
                                arm,
                                round(float(r), 4),
                            )
                            not in done
                        ]
                        if not needed_rates:
                            continue
                        rows, est = _fit_and_score_arm(
                            dataset=table_name,
                            fold=args.fold,
                            context_size=args.context_size,
                            model_spec=model_spec,
                            params_by_backend=params,
                            seed=int(seed),
                            refit=int(refit),
                            arm=arm,
                            train=(X_tr, y_tr),
                            test=(X_te, y_te),
                            modalities=mods,
                            removal_rates=args.removal_rates,
                        )
                        for row in rows:
                            key = (
                                table_name,
                                int(args.fold),
                                int(args.context_size),
                                backend,
                                int(seed),
                                int(refit),
                                arm,
                                round(float(row["removal_rate"]), 4),
                            )
                            if key not in done:
                                _common.append(row, args.out)
                                done.add(key)
                        if est is not None and all(
                            r["status"] == "ok" for r in rows
                        ):
                            fitted_arms[arm] = est
                    if (
                        args.explain_rows > 0
                        and _summary.BASELINE_ARM in fitted_arms
                        and _summary.CORRUPT_ARM in fitted_arms
                    ):
                        try:
                            attr = (
                                _fresh_corruption.compare_removal_attributions(
                                    fitted_arms[_summary.BASELINE_ARM],
                                    fitted_arms[_summary.CORRUPT_ARM],
                                    X_te,
                                    y_te,
                                    modalities=mods,
                                    seed=int(seed) * 100 + int(refit),
                                    n_rows=args.explain_rows,
                                    n_repeats=args.explain_repeats,
                                )
                            )
                            per_column = attr.pop("per_column", [])
                            prefix = {
                                "dataset": table_name,
                                "fold": int(args.fold),
                                "context_size": int(args.context_size),
                                "backend": backend,
                                "seed": int(seed),
                                "refit": int(refit),
                            }
                            _common.append(
                                {**prefix, **attr},
                                attr_out,
                            )
                            for col_row in per_column:
                                _common.append(
                                    {**prefix, **col_row},
                                    col_attr_out,
                                )
                        except Exception:  # noqa: BLE001 - keep remaining rows.
                            traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
