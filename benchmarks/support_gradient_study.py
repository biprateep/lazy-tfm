# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Study comparing queries-only vs queries+support gradients (#569).

Runs the two adaptive-reducer arms on the exact same splits, seeds, support
size, step count, and frozen TabPFN network without modifying ``src/``:
``queries_only`` runs stock ``AdaptiveReducer`` (detached support), while
``queries_and_support`` temporarily reconnects the support tensor inside
``differentiable.density`` so TabPFN automatically disables its KV cache and
propagates exact gradients through both queries and support.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
import contextlib
import gc
import math
import pathlib
import sys
import time
import traceback
from typing import Any, cast, ClassVar

import _common
import _support_gradient_summary as _summary
import budget_study
import numpy as np
import pandas as pd
import reducer_study

import lazy
from lazy import encoders
from lazy.encoders import _adaptive
from lazy.models import _differentiable as differentiable

ROOT = pathlib.Path(__file__).resolve().parent.parent
TABLES: tuple[str, ...] = ("rotten_tomatoes", "amazon_bestseller")
ARMS: tuple[str, ...] = ("queries_only", "queries_and_support")
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2)
DEFAULT_N_REFITS = 3
DEFAULT_CONTEXT_SIZE = 4096
DEFAULT_FOLD = 0
DEFAULT_MAX_TEST = 1000
DEFAULT_SUPPORT_SIZE = 1024
DEFAULT_N_STEPS = 200
PROBE_CANDIDATES: tuple[int, ...] = (
    3000,
    2048,
    1536,
    1024,
    768,
    512,
    384,
    256,
)
KEY_COLS: tuple[str, ...] = _summary.KEY_COLS
COLUMNS: tuple[str, ...] = (
    "dataset",
    "fold",
    "context_size",
    "support_size",
    "n_steps",
    "backend",
    "version",
    "seed",
    "refit",
    "arm",
    "n_train",
    "n_test",
    "n_features",
    "kept",
    "used_fallback",
    "best_step",
    "best_val_loss",
    "default_val_loss",
    "train_density_calls",
    "support_grad_calls",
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


@contextlib.contextmanager
def _with_support_gradient(enabled: bool) -> Iterator[dict[str, int]]:
    """Tracks training density calls and optionally attaches support grad."""
    import torch  # noqa: PLC0415 - torch is an optional extra.

    counts: dict[str, int] = {
        "train_density_calls": 0,
        "support_grad_calls": 0,
    }
    orig_train = _adaptive.train
    orig_density = differentiable.density
    latest: list[Any] = [None]

    def wrapped_density(
        model: Any,
        label: str,
        query: Any,
        context: Any,
        y_context: Any,
        *,
        context_moves: bool = False,
        members: Sequence[int] | None = None,
    ) -> Any:
        is_train_call = torch.is_grad_enabled() and bool(
            getattr(query, "requires_grad", False)
        )
        if is_train_call:
            counts["train_density_calls"] += 1
            if enabled:
                cand = latest[0]
                latest[0] = None
                if cand is not None:
                    sup = cand[: len(context)]
                    if (
                        sup.shape == context.shape
                        and sup.requires_grad
                        and torch.allclose(
                            context,
                            sup.detach(),
                            rtol=0.0,
                            atol=0.0,
                            equal_nan=True,
                        )
                    ):
                        context = sup
            if getattr(context, "requires_grad", False):
                counts["support_grad_calls"] += 1
        return orig_density(
            model,
            label,
            query,
            context,
            y_context,
            context_moves=context_moves,
            members=members,
        )

    def wrapped_train(
        reducer: Any,
        weights: Any,
        features: Callable[[bool, Any], Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        def wrapped_features(drop: bool, rows: Any) -> Any:
            cols = features(drop, rows)
            # Do not clear on drop=False: validation calls features(False, ...)
            # between features(True, episode) and the training losses() call.
            if drop and torch.is_grad_enabled():
                latest[0] = cols
            return cols

        try:
            return orig_train(
                reducer, weights, wrapped_features, *args, **kwargs
            )
        finally:
            latest[0] = None

    if enabled:
        _adaptive.train = wrapped_train
    differentiable.density = wrapped_density
    completed = False
    try:
        yield counts
        completed = True
    finally:
        latest[0] = None
        if enabled:
            _adaptive.train = orig_train
        differentiable.density = orig_density
    if completed:
        if (
            enabled
            and counts["support_grad_calls"] != counts["train_density_calls"]
        ):
            raise RuntimeError(
                "support gradient attached on "
                f"{counts['support_grad_calls']}/"
                f"{counts['train_density_calls']} training density calls"
            )
        if not enabled and counts["support_grad_calls"] != 0:
            raise RuntimeError(
                "unexpected support gradient on "
                f"{counts['support_grad_calls']} training density calls "
                "in queries_only arm"
            )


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


def build_pipeline(
    col_encoders: Mapping[str, Any],
    model: Any,
    *,
    support_size: int,
    n_steps: int,
    seed: int,
    validate_first: int = 20,
    patience: int | None = 3,
) -> Any:
    """Builds the adaptive-reducer pipeline shared by both arms."""
    tab_cols = cast(Mapping[Hashable, Any], dict(col_encoders))
    red = encoders.AdaptiveReducer(
        support_size=int(support_size),
        n_steps=int(n_steps),
        members_per_step=1,
        validate_first=int(validate_first),
        patience=patience,
        random_state=int(seed),
    )
    return lazy.make_pipeline(
        lazy.Tabularizer(tab_cols, reducer=red, random_state=int(seed)), model
    )


def run_slot(
    *,
    dataset: str,
    fold: int,
    context_size: int,
    support_size: int,
    n_steps: int,
    model_spec: str,
    params_by_backend: Mapping[str, Mapping[str, Any]],
    seed: int,
    refit: int,
    arm: str,
    train: tuple[pd.DataFrame, np.ndarray[Any, Any]],
    test: tuple[pd.DataFrame, np.ndarray[Any, Any]],
    modalities: Mapping[str, str],
    make_model_fn: Callable[[int], Any] | None = None,
    col_encoders: Mapping[str, Any] | None = None,
    validate_first: int = 20,
    patience: int | None = 3,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fits and scores one ``(dataset, seed, refit, arm)`` slot."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    backend, version, _ = _common.model_identity(model_spec, params_by_backend)
    run_seed = int(seed) * 100 + int(refit)
    X_tr, y_tr = train
    X_te, y_te = test
    row: dict[str, Any] = {
        "dataset": dataset,
        "fold": int(fold),
        "context_size": int(context_size),
        "support_size": int(support_size),
        "n_steps": int(n_steps),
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
        "train_density_calls": 0,
        "support_grad_calls": 0,
        "crps": math.nan,
        "cde_loss": math.nan,
        "nll": math.nan,
        "rmse": math.nan,
        "fit_seconds": math.nan,
        "score_seconds": math.nan,
        "peak_rss_mib": math.nan,
        "peak_gpu_mib": math.nan,
        "peak_gpu_reserved_mib": math.nan,
        "status": "error",
        "error": "",
    }
    mem: dict[str, float] = {
        "peak_rss_mib": math.nan,
        "peak_gpu_mib": math.nan,
        "peak_gpu_reserved_mib": math.nan,
    }
    counts_ref: dict[str, int] = {
        "train_density_calls": 0,
        "support_grad_calls": 0,
    }
    try:
        model = (
            make_model_fn(run_seed)
            if make_model_fn is not None
            else _common.make_model(
                model_spec, params_by_backend, run_seed, task="regression"
            )
        )
        if ver := model.get_params().get("version"):
            row["version"] = str(ver)
        cols = (
            dict(col_encoders)
            if col_encoders is not None
            else budget_study._build_column_encoders(modalities)  # noqa: SLF001
        )
        est = build_pipeline(
            cols,
            model,
            support_size=support_size,
            n_steps=n_steps,
            seed=run_seed,
            validate_first=validate_first,
            patience=patience,
        )

        def _exec() -> None:
            nonlocal counts_ref
            t0 = time.perf_counter()
            with _with_support_gradient(arm == "queries_and_support") as counts:
                counts_ref = counts
                est.fit(X_tr, y_tr)
            t1 = time.perf_counter()
            row.update(_common.score(est, X_te, y_te))
            t2 = time.perf_counter()
            final = getattr(est, "_final_estimator", est)
            row["n_features"] = float(final.n_features_in_)
            row["fit_seconds"] = float(t1 - t0)
            row["score_seconds"] = float(t2 - t1)
            kept = str(getattr(est[0], "kept_", ""))
            step = getattr(est[0], "best_step_", math.nan)
            def_loss = getattr(est[0], "default_loss_", math.nan)
            row["kept"] = kept
            row["used_fallback"] = (
                "1" if kept == "default" else ("0" if kept else "")
            )
            row["best_step"] = float(step) if step is not None else math.nan
            row["best_val_loss"] = _extract_best_val_loss(est[0])
            row["default_val_loss"] = (
                float(def_loss)
                if def_loss is not None and math.isfinite(float(def_loss))
                else math.nan
            )

        if dry_run:
            _exec()
        else:
            with _common.peak_memory() as mem:
                _exec()
        row["train_density_calls"] = int(counts_ref["train_density_calls"])
        row["support_grad_calls"] = int(counts_ref["support_grad_calls"])
        row["peak_rss_mib"] = float(mem.get("peak_rss_mib", math.nan))
        row["peak_gpu_mib"] = float(mem.get("peak_gpu_mib", math.nan))
        row["peak_gpu_reserved_mib"] = float(
            mem.get("peak_gpu_reserved_mib", math.nan)
        )
        row["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - record failure and continue.
        traceback.print_exc()
        row["train_density_calls"] = int(counts_ref["train_density_calls"])
        row["support_grad_calls"] = int(counts_ref["support_grad_calls"])
        row["peak_rss_mib"] = float(mem.get("peak_rss_mib", math.nan))
        row["peak_gpu_mib"] = float(mem.get("peak_gpu_mib", math.nan))
        row["peak_gpu_reserved_mib"] = float(
            mem.get("peak_gpu_reserved_mib", math.nan)
        )
        row["status"] = "oom" if _common.is_oom_error(exc) else "error"
        row["error"] = _common.message(exc)
    return row


def probe_max_support_size(
    *,
    candidates: Sequence[int] = PROBE_CANDIDATES,
    try_fit_fn: Callable[[int], None],
) -> int:
    """Returns the largest candidate support size that fits without OOM."""
    ordered = sorted({int(c) for c in candidates}, reverse=True)
    last_oom: BaseException | None = None
    for cand in ordered:
        try:
            try_fit_fn(cand)
            return cand
        except Exception as exc:
            if not _common.is_oom_error(exc):
                raise
            last_oom = exc
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
    raise RuntimeError(
        f"no support_size candidate fit without OOM (tried {ordered})"
    ) from last_oom


def probe_tables_support_size(
    tables: Sequence[str],
    *,
    candidates: Sequence[int] = PROBE_CANDIDATES,
    try_fit_table_fn: Callable[[str, int], None],
) -> tuple[int, dict[str, int]]:
    """Probes every table and returns the minimum fitting support size."""
    if not tables:
        raise ValueError("tables must not be empty")
    remaining = sorted({int(c) for c in candidates}, reverse=True)
    per_table: dict[str, int] = {}
    for table in tables:
        t_name = str(table)

        def _try_one(cand: int, _t: str = t_name) -> None:
            try_fit_table_fn(_t, cand)

        found = probe_max_support_size(
            candidates=remaining,
            try_fit_fn=_try_one,
        )
        per_table[t_name] = found
        remaining = [c for c in remaining if c <= found]
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return min(per_table.values()), per_table


def _expected_slots(
    tables: Sequence[str],
    fold: int,
    context_size: int,
    support_size: int,
    seeds: Sequence[int],
    n_refits: int,
) -> set[tuple[Any, ...]]:
    slots: set[tuple[Any, ...]] = set()
    for table in tables:
        for seed in seeds:
            for refit in range(int(n_refits)):
                for arm in ARMS:
                    slots.add(
                        (
                            str(table),
                            int(fold),
                            int(context_size),
                            int(support_size),
                            int(seed),
                            int(refit),
                            arm,
                        )
                    )
    return slots


def _load_done(out: pathlib.Path) -> set[tuple[Any, ...]]:
    if not out.exists():
        return set()
    df = pd.read_csv(out)
    if df.empty:
        return set()
    dedup = _common.keep_last_rows(df, KEY_COLS)
    done_df = dedup[dedup["status"].isin(["ok", "oom"])]
    return {
        (str(d), int(f), int(c), int(s), int(sd), int(r), str(a))
        for d, f, c, s, sd, r, a in zip(
            done_df["dataset"].tolist(),
            done_df["fold"].tolist(),
            done_df["context_size"].tolist(),
            done_df["support_size"].tolist(),
            done_df["seed"].tolist(),
            done_df["refit"].tolist(),
            done_df["arm"].tolist(),
            strict=True,
        )
    }


class _SmokeRandomEncoder(encoders.BaseEncoder):
    """Deterministic lightweight embeddings for offline dry-run/smoke."""

    modality = "text"

    def __init__(
        self,
        *,
        width: int = 8,
        random_state: int = 0,
        batch_size: int = 64,
        cache: bool = False,
    ) -> None:
        self.width = width
        self.random_state = random_state
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        return self.width

    def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
        rng = np.random.default_rng(self.random_state)
        return rng.standard_normal((len(items), self.width)).astype(np.float32)


def _check_support_grad_oracle() -> None:
    """Verifies zero vs finite-difference-matched support gradient."""
    import torch  # noqa: PLC0415

    from lazy import grid as grid_lib  # noqa: PLC0415

    class _SupportSensitiveModel(lazy.base.BaseDensityRegressor):
        native_output: ClassVar[str] = "density"

        def _fit(self, X: Any, y: Any) -> None:
            del X
            arr = np.asarray(y, dtype=np.float64)
            self.native_grid_ = grid_lib.Grid.linear(
                float(arr.min()) - 2.0,
                float(arr.max()) + 2.0,
                8,
                normalization="histogram",
            )

        def _predict_pdf(self, X: Any, grid: Any) -> Any:
            arr = np.asarray(X, dtype=np.float64)
            loc = arr.mean(axis=1)
            centers = 0.5 * (grid.edges[:-1] + grid.edges[1:])
            logits = -0.5 * (centers[None, :] - loc[:, None]) ** 2
            logits -= np.max(logits, axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= np.sum(probs, axis=1, keepdims=True)
            return probs / np.diff(grid.edges)[None, :]

        def _default_grid(self) -> Any:
            return self.native_grid_

        def _differentiable_density(
            self,
            query: Any,
            context: Any,
            y_context: Any,
            *,
            context_moves: bool = False,
            members: Sequence[int] | None = None,
        ) -> Any:
            del y_context, context_moves, members
            loc = query.mean(dim=1) + 0.7 * context.mean(dim=0).mean()
            edges = torch.tensor(self.native_grid_.edges, dtype=torch.float64)
            centers = 0.5 * (edges[:-1] + edges[1:])
            logits = -0.5 * (centers[None, :] - loc[:, None]) ** 2
            log_probs = torch.log_softmax(logits, dim=1)
            return differentiable.TorchHistogram(
                self.native_grid_.edges, log_probs
            )

    rng = np.random.default_rng(569)
    X_df = pd.DataFrame(
        {
            "t": [f"row {i}" for i in range(40)],
            "num": rng.normal(size=40),
        }
    )
    y = rng.normal(size=40)
    cols = {"t": _SmokeRandomEncoder(width=8, random_state=569)}
    hists: dict[str, pd.DataFrame] = {}
    for arm in ARMS:
        model = _SupportSensitiveModel()
        est = build_pipeline(
            cols,
            model,
            support_size=16,
            n_steps=2,
            seed=569,
            validate_first=0,
            patience=None,
        )
        with _with_support_gradient(arm == "queries_and_support") as counts:
            est.fit(X_df, y)
        assert counts["train_density_calls"] > 0
        if arm == "queries_and_support":
            assert counts["support_grad_calls"] == counts["train_density_calls"]
        else:
            assert counts["support_grad_calls"] == 0
        hists[arm] = est[0].history_
    # Step 0 has identical initial weights, so step-0 losses agree.
    assert math.isclose(
        float(hists["queries_only"]["train_nll"].iloc[0]),
        float(hists["queries_and_support"]["train_nll"].iloc[0]),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    # After step 0, support gradients move parameters differently.
    assert not math.isclose(
        float(hists["queries_only"]["train_nll"].iloc[1]),
        float(hists["queries_and_support"]["train_nll"].iloc[1]),
        rel_tol=1e-9,
        abs_tol=1e-9,
    )


def _run_dry(args: argparse.Namespace) -> int:
    """Validates cached tables, pipelines, and support-gradient oracle."""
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
        for _ in ARMS:
            build_pipeline(
                cols,
                reducer_study._DryRunModel(),  # noqa: SLF001
                support_size=args.support_size,
                n_steps=args.n_steps,
                seed=args.seeds[0],
            )
        print(
            f"OK {table_name}: n_train={len(tr_idx)} n_test={len(te_idx)}"
            f" modalities={dict(mods)}"
        )
    _check_support_grad_oracle()
    print("support_gradient_study dry-run: oracle OK")
    return 0


def _run_smoke(args: argparse.Namespace) -> int:
    """Runs a tiny CPU real-TabPFN check on 36 rows of rotten_tomatoes."""
    if not lazy.is_cached("tabpfn"):
        raise RuntimeError("tabpfn weights are not cached locally")
    X, y, mods = budget_study._load_multabench_cached(  # noqa: SLF001
        "rotten_tomatoes", args.data_home, images=False
    )
    valid = np.flatnonzero(np.isfinite(y))
    sub_tr = valid[:36]
    sub_te = valid[36:48]
    X_tr, y_tr = X.iloc[sub_tr].reset_index(drop=True), y[sub_tr]
    X_te, y_te = X.iloc[sub_te].reset_index(drop=True), y[sub_te]
    cols = {
        col: _SmokeRandomEncoder(width=8, random_state=569 + i)
        for i, col in enumerate(mods)
    }

    def _make_cpu(seed: int) -> Any:
        return lazy.LazyModel(
            "tabpfn",
            n_estimators=1,
            device="cpu",
            random_state=seed,
            progress=False,
        )

    rows: dict[str, dict[str, Any]] = {}
    hists: dict[str, pd.DataFrame] = {}
    for arm in ARMS:
        est = build_pipeline(
            cols,
            _make_cpu(0),
            support_size=16,
            n_steps=2,
            seed=0,
            validate_first=0,
            patience=None,
        )
        with contextlib.ExitStack() as stack:
            if arm == "queries_only":
                # Match the uncached float32 attention path in _run_smoke so
                # step-0 equality checks exact parity without KV-cache rounding.
                orig_cc = differentiable.constant_context
                differentiable.constant_context = contextlib.nullcontext  # type: ignore[assignment]
                stack.callback(
                    setattr, differentiable, "constant_context", orig_cc
                )
            counts = stack.enter_context(
                _with_support_gradient(arm == "queries_and_support")
            )
            est.fit(X_tr, y_tr)
        assert counts["train_density_calls"] > 0
        if arm == "queries_and_support":
            assert counts["support_grad_calls"] == counts["train_density_calls"]
        else:
            assert counts["support_grad_calls"] == 0
        sc = _common.score(est, X_te, y_te)
        assert math.isfinite(sc["crps"])
        assert math.isfinite(sc["cde_loss"])
        hists[arm] = est[0].history_
        rows[arm] = sc
        print(
            f"smoke OK {arm}: crps={sc['crps']:.4f},"
            f" cde_loss={sc['cde_loss']:.4f}"
        )
    # Step 0 has identical weights and uncached path; step 1 reflects grad.
    assert math.isclose(
        float(hists["queries_only"]["train_nll"].iloc[0]),
        float(hists["queries_and_support"]["train_nll"].iloc[0]),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert not math.isclose(
        float(hists["queries_only"]["train_nll"].iloc[1]),
        float(hists["queries_and_support"]["train_nll"].iloc[1]),
        rel_tol=1e-7,
        abs_tol=1e-7,
    )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("support_gradient_study.csv"),
    )
    p.add_argument("--tables", nargs="+", default=list(TABLES))
    p.add_argument("--model", default="tabpfn")
    p.add_argument(
        "--param", action="append", type=_common.parse_param, default=[]
    )
    p.add_argument("--fold", type=int, default=DEFAULT_FOLD)
    p.add_argument("--context-size", type=int, default=DEFAULT_CONTEXT_SIZE)
    p.add_argument("--max-test", type=int, default=DEFAULT_MAX_TEST)
    p.add_argument("--support-size", type=int, default=DEFAULT_SUPPORT_SIZE)
    p.add_argument("--probe-support-size", action="store_true")
    p.add_argument(
        "--probe-candidates",
        type=int,
        nargs="+",
        default=list(PROBE_CANDIDATES),
    )
    p.add_argument("--n-steps", type=int, default=DEFAULT_N_STEPS)
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--n-refits", type=int, default=DEFAULT_N_REFITS)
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
    """CLI entry point for the #569 support-gradient study."""
    args = _build_parser().parse_args(argv)
    if args.dry_run:
        return _run_dry(args)
    if args.smoke:
        return _run_smoke(args)
    if args.summarize is not None:
        df = pd.read_csv(args.summarize)
        support_sz = _summary._extract_support_size(df)  # noqa: SLF001
        sz = args.support_size if support_sz is None else support_sz
        expected = _expected_slots(
            args.tables,
            args.fold,
            args.context_size,
            sz,
            args.seeds,
            args.n_refits,
        )
        summary = _summary.summarize_results(
            df, expected_slots=expected, tables=args.tables, n_boot=args.n_boot
        )
        print(_summary.format_report(summary))
        return 0 if summary["verdict"] != "undecided" else 2

    backend = args.model.partition(":")[0]
    params = _common.collect_params(args.param, [backend])
    _common.check_backends(
        [args.model], params, task="regression", check_weights=True
    )
    budget_study._check_encoder_caches(download_weights=False)  # noqa: SLF001
    _common.set_gpu_memory_limit(args.gpu_memory_gb)

    support_size = int(args.support_size)
    probed_support_sizes: dict[str, int] | None = None
    if args.probe_support_size:
        probe_data: dict[
            str, tuple[pd.DataFrame, np.ndarray[Any, Any], dict[str, Any]]
        ] = {}
        for probe_table in args.tables:
            X_p, y_p, mods_p = budget_study._load_multabench_cached(  # noqa: SLF001
                probe_table, args.data_home, images=not args.no_images
            )
            tr_idx, _ = budget_study._make_split(  # noqa: SLF001
                len(y_p),
                args.fold,
                args.context_size,
                max_test=args.max_test,
                seed=args.seeds[0],
            )
            probe_data[str(probe_table)] = (
                X_p.iloc[tr_idx].reset_index(drop=True),
                y_p[tr_idx],
                budget_study._build_column_encoders(mods_p),  # noqa: SLF001
            )

        def _try_table_cand(table: str, cand: int) -> None:
            X_ptr, y_ptr, cols_p = probe_data[table]
            model_c = _common.make_model(
                args.model, params, args.seeds[0], task="regression"
            )
            est_c = build_pipeline(
                cols_p,
                model_c,
                support_size=cand,
                n_steps=2,
                seed=args.seeds[0],
                validate_first=0,
                patience=None,
            )
            with _with_support_gradient(True):
                est_c.fit(X_ptr, y_ptr)

        support_size, probed_support_sizes = probe_tables_support_size(
            args.tables,
            candidates=args.probe_candidates,
            try_fit_table_fn=_try_table_cand,
        )
        print(
            f"probed support_size={support_size}"
            f" (per table: {probed_support_sizes})"
        )

    setup = _common.setup(backend, root=ROOT)
    commit = setup["commit"].removesuffix("-dirty")
    dirty = setup["commit"].endswith("-dirty")
    settings = {
        "tables": list(args.tables),
        "model": args.model,
        "fold": int(args.fold),
        "context_size": int(args.context_size),
        "support_size": support_size,
        "n_steps": int(args.n_steps),
        "seeds": [int(s) for s in args.seeds],
        "n_refits": int(args.n_refits),
        "max_test": int(args.max_test),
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
            "probed_support_sizes": probed_support_sizes,
            "comparison_settings": settings,
        },
        _common.manifest_path(args.out),
    )

    done = _load_done(args.out) if args.resume else set()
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
            for refit in range(int(args.n_refits)):
                for arm in ARMS:
                    key = (
                        table_name,
                        int(args.fold),
                        int(args.context_size),
                        support_size,
                        int(seed),
                        int(refit),
                        arm,
                    )
                    if key in done:
                        continue
                    row = run_slot(
                        dataset=table_name,
                        fold=args.fold,
                        context_size=args.context_size,
                        support_size=support_size,
                        n_steps=args.n_steps,
                        model_spec=args.model,
                        params_by_backend=params,
                        seed=int(seed),
                        refit=int(refit),
                        arm=arm,
                        train=(X_tr, y_tr),
                        test=(X_te, y_te),
                        modalities=mods,
                    )
                    _common.append(row, args.out)
                    done.add(key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
