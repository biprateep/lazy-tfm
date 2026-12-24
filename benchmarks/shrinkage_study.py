# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Study comparing ensemble-weight shrinkage strategies (#751).

Each ``(dataset, fold, member_id)`` runs one fit and prediction pass, caches
the member's native validation and outer-test distributions to a ``.joblib``
file (so ``diverse`` and ``one_weak`` share ``tabpfn``, ``tabicl``, and
``causilo``), and scores ``equal``, ``free``, ``fixed@<lam>``, and
``automatic`` (inner CV on the validation slice alone) under both
``geometric`` (primary) and ``linear`` pooling using ``objective="auto"`` and
lazy's own pooling helpers and positive proper loss (CRPS or full Brier score).
Outer test rows never enter weight optimization or shrinkage selection.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import functools
import json
import math
import pathlib
import subprocess
import sys
import time
from typing import Any, Literal

import _common
import _shrinkage_study_summary as _summary
import joblib
import numpy as np
import pandas as pd
from sklearn import model_selection

from lazy import _ctr23
from lazy import _tabarena
from lazy import datasets
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics as metrics_lib
from lazy import models as models_lib
from lazy.models import ensemble

SPLIT_SEED = 751
VAL_SIZES: tuple[int, ...] = (50, 200, 1000)
MIN_FIT_ROWS = 200
AUTO_CV_FOLDS = 5
STAGES: tuple[str, ...] = ("forecasts", "scores", "both")
POOLINGS: tuple[Literal["geometric", "linear"], ...] = (
    "geometric",
    "linear",
)
FIXED_GRID: tuple[float, ...] = (
    0.01,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    25.0,
    100.0,
)
MEMBER_SETS: tuple[str, ...] = ("diverse", "near_copies", "one_weak")
MEMBER_SET_MEMBERS: dict[str, tuple[str, ...]] = {
    "diverse": ("tabpfn", "tabicl", "causilo", "kumo_small"),
    "near_copies": (
        "tabpfn_copy0",
        "tabpfn_copy1",
        "tabpfn_copy2",
        "tabpfn_copy3",
    ),
    "one_weak": ("tabpfn", "tabicl", "causilo", "tabpfn_weak"),
}
FIXED_CANDIDATES: tuple[str, ...] = tuple(
    f"fixed@{lam:g}" for lam in FIXED_GRID
)
ALL_CANDIDATES: tuple[str, ...] = (
    "equal",
    "free",
    *FIXED_CANDIDATES,
    "automatic",
)
KEY_COLS: tuple[str, ...] = (
    "dataset",
    "fold",
    "member_set",
    "n_val",
    "pooling",
    "candidate",
)
COLUMNS: tuple[str, ...] = (
    "dataset",
    "suite",
    "task",
    "half",
    "fold",
    "member_set",
    "n_val",
    "pooling",
    "n_fit",
    "n_test",
    "candidate",
    "shrinkage",
    "selected_shrinkage",
    "score",
    "equal_score",
    "log_ratio",
    "weights_json",
    "max_weight",
    "eff_n_members",
    "forecast_seconds",
    "opt_seconds",
    "peak_rss_mib",
    "peak_gpu_mib",
    "status",
    "error",
)


def dataset_halves(seed: int = SPLIT_SEED) -> dict[str, str]:
    """Splits CTR23 regression and TabArena classification into two halves."""
    rng = np.random.default_rng(seed)
    halves: dict[str, str] = {}
    ctr_names = sorted(f"{_ctr23.PREFIX}_{slug}" for slug in _ctr23.TASKS)
    tab_names = sorted(
        f"{_tabarena.PREFIX}_{slug}"
        for slug, task in _tabarena.TASKS.items()
        if task.task == "classification"
    )
    for group in (ctr_names, tab_names):
        perm = rng.permutation(len(group))
        cut = len(group) // 2
        for idx in perm[:cut]:
            halves[group[int(idx)]] = "selection"
        for idx in perm[cut:]:
            halves[group[int(idx)]] = "confirmation"
    return halves


def eligible_val_sizes(
    n_train_outer: int,
    val_sizes: Sequence[int] = VAL_SIZES,
    *,
    min_fit_rows: int = MIN_FIT_ROWS,
) -> list[int]:
    """Returns validation sizes leaving at least ``min_fit_rows`` fit rows."""
    return [int(v) for v in val_sizes if n_train_outer - int(v) >= min_fit_rows]


def _suite_and_task(name: str) -> tuple[str, str]:
    if name.startswith("ctr23_"):
        return "ctr23", "regression"
    return "tabarena", "classification"


def _build_member(member_id: str, *, seed: int, device: str) -> Any:
    """Builds one unfitted estimator by shared cache member ID."""
    if member_id == "tabpfn":
        return models_lib.LazyModel(
            "tabpfn", device=device, random_state=seed, progress=False
        )
    if member_id == "tabicl":
        return models_lib.LazyModel(
            "tabicl", device=device, random_state=seed + 1, progress=False
        )
    if member_id == "causilo":
        return models_lib.LazyModel(
            "causilo", device=device, random_state=seed + 2, progress=False
        )
    if member_id == "kumo_small":
        return models_lib.LazyModel(
            "kumo",
            version="v1-small",
            device=device,
            random_state=seed + 3,
            progress=False,
        )
    if member_id == "tabpfn_weak":
        return models_lib.LazyModel(
            "tabpfn",
            bag_size=20,
            n_estimators=1,
            device=device,
            random_state=seed + 99,
            progress=False,
        )
    if member_id.startswith("tabpfn_copy"):
        k = int(member_id.removeprefix("tabpfn_copy"))
        return models_lib.LazyModel(
            "tabpfn",
            n_estimators=4,
            device=device,
            random_state=seed + k,
            progress=False,
        )
    raise ValueError(f"unknown member_id: {member_id!r}")


def _member_cache_path(
    forecast_dir: pathlib.Path, dataset: str, fold: int, member_id: str
) -> pathlib.Path:
    return forecast_dir / f"{dataset}__f{fold}__{member_id}.joblib"


def _split_fit_val(
    y_train: Any,
    *,
    max_val: int,
    max_fit_rows: int | None,
    task: str,
    seed: int,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Splits outer train indices into ``(fit_idx, val_idx)``.

    For classification, any singleton class (count 1) is pinned to ``fit_idx``
    so validation targets remain covered by training classes.
    """
    n = len(y_train)
    rng = np.random.default_rng(seed)
    if task == "classification":
        codes = pd.Categorical(y_train).codes
        uniq, counts = np.unique(codes, return_counts=True)
        singletons = uniq[counts == 1]
        singleton_rows = np.flatnonzero(np.isin(codes, singletons))
        multi_uniq = uniq[counts >= 2]
        multi_counts = counts[counts >= 2]
        multi_rows = np.flatnonzero(np.isin(codes, multi_uniq))
        if multi_uniq.size > 0 and max_val >= multi_uniq.size:
            val_parts: list[np.ndarray[Any, Any]] = []
            fit_parts: list[np.ndarray[Any, Any]] = (
                [singleton_rows] if singleton_rows.size > 0 else []
            )
            # Allocate exact Hamilton shares so prefixes stay balanced.
            raw = max_val * multi_counts / len(multi_rows)
            take = np.maximum(1, np.floor(raw).astype(np.int64))
            take = np.minimum(take, multi_counts - 1)
            while int(take.sum()) < max_val:
                rem = raw - take
                rem[take >= multi_counts - 1] = -math.inf
                take[int(np.argmax(rem))] += 1
            while int(take.sum()) > max_val:
                rem = take - raw
                rem[take <= 1] = -math.inf
                take[int(np.argmax(rem))] -= 1
            for cls_code, n_take in zip(multi_uniq, take, strict=True):
                rows = np.flatnonzero(codes == cls_code)
                perm = rng.permutation(rows)
                val_parts.append(perm[: int(n_take)])
                fit_parts.append(perm[int(n_take) :])
            val_idx = np.concatenate(val_parts)
            rng.shuffle(val_idx)
            fit_idx = np.concatenate(fit_parts)
            rng.shuffle(fit_idx)
            if max_fit_rows is not None and len(fit_idx) > max_fit_rows:
                # Preserve singleton rows when capping fit size.
                keep = singleton_rows
                if len(keep) >= max_fit_rows:
                    fit_idx = keep[:max_fit_rows]
                else:
                    rest = fit_idx[~np.isin(fit_idx, keep)]
                    fit_idx = np.concatenate(
                        [keep, rest[: max_fit_rows - len(keep)]]
                    )
            return np.sort(fit_idx), val_idx
        perm = rng.permutation(multi_rows)
        val_idx = perm[:max_val]
        fit_parts_fb: list[np.ndarray[Any, Any]] = [perm[max_val:]]
        if singleton_rows.size > 0:
            fit_parts_fb.insert(0, singleton_rows)
        fit_idx = np.concatenate(fit_parts_fb)
        if max_fit_rows is not None and len(fit_idx) > max_fit_rows:
            if len(singleton_rows) >= max_fit_rows:
                fit_idx = singleton_rows[:max_fit_rows]
            else:
                rest = fit_idx[~np.isin(fit_idx, singleton_rows)]
                fit_idx = np.concatenate(
                    [singleton_rows, rest[: max_fit_rows - len(singleton_rows)]]
                )
        return np.sort(fit_idx), val_idx
    perm = rng.permutation(n)
    val_idx = perm[:max_val]
    fit_idx = perm[max_val:]
    if max_fit_rows is not None and len(fit_idx) > max_fit_rows:
        fit_idx = fit_idx[:max_fit_rows]
    return np.sort(fit_idx), val_idx


class _ForecastMismatchError(ValueError):
    """Raised when a cached forecast's commit or settings differ."""


def _forecast_settings(
    *,
    dataset: str,
    fold: int,
    member_id: str,
    seed: int,
    max_val: int,
    max_fit_rows: int | None,
    max_test: int,
    n_fit: int,
    n_val: int,
    n_test: int,
) -> dict[str, Any]:
    return {
        "dataset": str(dataset),
        "fold": int(fold),
        "member_id": str(member_id),
        "seed": int(seed),
        "max_val": int(max_val),
        "max_fit_rows": None if max_fit_rows is None else int(max_fit_rows),
        "max_test": int(max_test),
        "n_fit": int(n_fit),
        "n_val": int(n_val),
        "n_test": int(n_test),
    }


def _validate_cached_member(
    loaded: dict[str, Any],
    cache_path: pathlib.Path,
    *,
    commit: str,
    forecast_settings: dict[str, Any],
) -> None:
    if "commit" not in loaded or "forecast_settings" not in loaded:
        raise _ForecastMismatchError(
            f"cached forecast {cache_path.name} is missing provenance "
            "metadata (commit/forecast_settings)"
        )
    saved_commit = str(loaded["commit"])
    if saved_commit != str(commit):
        raise _ForecastMismatchError(
            f"cached forecast {cache_path.name} commit mismatch: "
            f"saved={saved_commit!r}, current={str(commit)!r}"
        )
    saved_settings = loaded["forecast_settings"]
    if not isinstance(saved_settings, dict):
        raise _ForecastMismatchError(
            f"cached forecast {cache_path.name} has invalid forecast_settings"
        )
    all_keys = sorted(set(saved_settings) | set(forecast_settings))
    diffs: list[str] = []
    for key in all_keys:
        if key not in saved_settings:
            diffs.append(
                f"{key}: missing vs expected={forecast_settings[key]!r}"
            )
        elif key not in forecast_settings:
            diffs.append(f"{key}: saved={saved_settings[key]!r} vs unexpected")
        elif saved_settings[key] != forecast_settings[key]:
            diffs.append(
                f"{key}: saved={saved_settings[key]!r} vs "
                f"expected={forecast_settings[key]!r}"
            )
    if diffs:
        raise _ForecastMismatchError(
            f"cached forecast {cache_path.name} settings mismatch: "
            + ", ".join(diffs)
        )
    if loaded.get("status", "ok") == "ok":
        n_val = int(forecast_settings["n_val"])
        n_test = int(forecast_settings["n_test"])
        if (
            len(loaded["val_dist"]) != n_val
            or len(loaded["test_dist"]) != n_test
        ):
            raise _ForecastMismatchError(
                f"cached forecast length mismatch for {cache_path.name}: "
                f"got ({len(loaded['val_dist'])}, {len(loaded['test_dist'])}), "
                f"expected ({n_val}, {n_test})"
            )


def _dump_atomic_joblib(
    cache_path: pathlib.Path, payload: dict[str, Any]
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(cache_path.name + ".tmp")
    joblib.dump(payload, tmp, compress=3)
    tmp.replace(cache_path)


def _save_oom_member(
    cache_path: pathlib.Path,
    *,
    member_id: str,
    task: str,
    error: str,
    commit: str,
    forecast_settings: dict[str, Any],
    device: str = "",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "member_id": member_id,
        "task": task,
        "status": "oom",
        "error": error,
        "commit": str(commit),
        "forecast_settings": dict(forecast_settings),
        "device": device,
    }
    _dump_atomic_joblib(cache_path, payload)
    return payload


def _save_or_load_member(
    cache_path: pathlib.Path,
    *,
    member_id: str,
    task: str,
    X_fit: pd.DataFrame,
    y_fit: Any,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    commit: str,
    forecast_settings: dict[str, Any],
    estimator_factory: Callable[[], Any] | None = None,
    load_only: bool = False,
    device: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Loads one member's cached native distributions or fits and saves it."""
    if cache_path.is_file():
        loaded = joblib.load(cache_path)
        _validate_cached_member(
            loaded,
            cache_path,
            commit=commit,
            forecast_settings=forecast_settings,
        )
        return dict(loaded)
    if load_only:
        raise FileNotFoundError(f"missing cached forecast: {cache_path}")
    assert estimator_factory is not None

    est = estimator_factory()
    t0 = time.perf_counter()
    mem: dict[str, float] = {
        "peak_rss_mib": float("nan"),
        "peak_gpu_mib": float("nan"),
    }
    out_box: list[tuple[Any, Any, Any]] = []

    def _run_one() -> None:
        est.fit(X_fit, y_fit)
        val_dist = est.predict_distribution(X_val)
        test_dist = est.predict_distribution(X_test)
        member_grid = (
            ensemble._member_grid(est)  # noqa: SLF001 - match LazyEnsembleModel.
            if task == "regression"
            else None
        )
        out_box.append((val_dist, test_dist, member_grid))

    if dry_run:
        _run_one()
    else:
        with _common.peak_memory() as mem:
            _run_one()
    elapsed = time.perf_counter() - t0
    val_dist, test_dist, member_grid = out_box[0]
    payload: dict[str, Any] = {
        "member_id": member_id,
        "task": task,
        "status": "ok",
        "error": "",
        "commit": str(commit),
        "forecast_settings": dict(forecast_settings),
        "device": device,
        "val_dist": val_dist,
        "test_dist": test_dist,
        "member_grid": member_grid,
        "forecast_seconds": float(elapsed),
        "peak_rss_mib": float(mem.get("peak_rss_mib", float("nan"))),
        "peak_gpu_mib": float(mem.get("peak_gpu_mib", float("nan"))),
    }
    _dump_atomic_joblib(cache_path, payload)
    return payload


def _nanmax_or_nan(values: Sequence[float]) -> float:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    return max(finite) if finite else float("nan")


def load_member_set_bundle(
    forecast_dir: pathlib.Path,
    *,
    dataset: str,
    fold: int,
    task: str,
    member_ids: Sequence[str],
    X_fit: pd.DataFrame,
    y_fit: Any,
    X_val: pd.DataFrame,
    y_val: Any,
    X_test: pd.DataFrame,
    y_test: Any,
    commit: str,
    seed: int,
    max_val: int,
    max_fit_rows: int | None,
    max_test: int,
    make_member: Callable[[str], Any] | None = None,
    load_only: bool = False,
    device: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Assembles a member set from per-member cached native distributions."""
    if load_only:
        missing = [
            _member_cache_path(forecast_dir, dataset, fold, mid)
            for mid in member_ids
            if not _member_cache_path(
                forecast_dir, dataset, fold, mid
            ).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "missing cached forecast(s): "
                + ", ".join(str(path) for path in missing)
            )

    val_dists: list[Any] = []
    test_dists: list[Any] = []
    member_grids: list[Any] = []
    times: list[float] = []
    rss_vals: list[float] = []
    gpu_vals: list[float] = []
    for mid in member_ids:
        cache_path = _member_cache_path(forecast_dir, dataset, fold, mid)
        f_settings = _forecast_settings(
            dataset=dataset,
            fold=fold,
            member_id=mid,
            seed=seed,
            max_val=max_val,
            max_fit_rows=max_fit_rows,
            max_test=max_test,
            n_fit=len(X_fit),
            n_val=len(X_val),
            n_test=len(X_test),
        )
        factory = (
            None if make_member is None else functools.partial(make_member, mid)
        )
        item = _save_or_load_member(
            cache_path,
            member_id=mid,
            task=task,
            X_fit=X_fit,
            y_fit=y_fit,
            X_val=X_val,
            X_test=X_test,
            commit=commit,
            forecast_settings=f_settings,
            estimator_factory=factory,
            load_only=load_only,
            device=device,
            dry_run=dry_run,
        )
        if item.get("status") == "oom":
            return {
                "status": "oom",
                "error": str(item.get("error", "out of memory")),
                "task": task,
                "member_names": list(member_ids),
            }
        val_dists.append(item["val_dist"])
        test_dists.append(item["test_dist"])
        if task == "regression":
            member_grids.append(item["member_grid"])
        times.append(float(item["forecast_seconds"]))
        rss_vals.append(float(item["peak_rss_mib"]))
        gpu_vals.append(float(item["peak_gpu_mib"]))

    if task == "regression":
        y_fit_arr = np.asarray(y_fit, dtype=np.float64)
        pool_grid: Any = ensemble._pool_grid(  # noqa: SLF001 - exact ensemble grid.
            (float(np.min(y_fit_arr)), float(np.max(y_fit_arr))),
            member_grids,
            pool_bins=None,
        )
        y_val_out: Any = np.asarray(y_val, dtype=np.float64)
        y_test_out: Any = np.asarray(y_test, dtype=np.float64)
        classes: np.ndarray[Any, Any] | None = None
        ordered = False
    else:
        pool_grid = None
        y_val_out = np.asarray(y_val)
        y_test_out = np.asarray(y_test)
        classes = np.asarray(val_dists[0].classes)
        ordered = bool(val_dists[0].ordered)

    return {
        "status": "ok",
        "task": task,
        "member_names": list(member_ids),
        "val_dists": val_dists,
        "test_dists": test_dists,
        "y_val": y_val_out,
        "y_test": y_test_out,
        "pool_grid": pool_grid,
        "classes": classes,
        "ordered": ordered,
        "forecast_seconds": float(sum(times)),
        "peak_rss_mib": _nanmax_or_nan(rss_vals),
        "peak_gpu_mib": _nanmax_or_nan(gpu_vals),
    }


def _score_pool(
    task: str,
    dists: Sequence[Any],
    y: Any,
    weights: np.ndarray[Any, Any],
    *,
    pooling: Literal["geometric", "linear"],
    pool_grid: Any,
    classes: np.ndarray[Any, Any] | None = None,
    ordered: bool = False,
) -> float:
    """Computes lazy's positive proper loss (CRPS or full Brier score)."""
    if task == "regression":
        pooled = ensemble._pool(dists, weights, pooling, pool_grid)  # noqa: SLF001
        return float(np.mean(pooled.crps(np.asarray(y, dtype=np.float64))))
    assert classes is not None
    probs = ensemble._pool_classes(  # noqa: SLF001
        dists, weights, pooling, classes, ordered=ordered
    )
    return float(metrics_lib.brier_score(y, probs, classes=classes))


def _git_state(root: pathlib.Path) -> tuple[str, bool]:
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True
        ).strip()
    )
    return commit, dirty


def _fit_weights(
    task: str,
    dists: Sequence[Any],
    y: Any,
    *,
    pooling: Literal["geometric", "linear"],
    shrinkage: float,
    pool_grid: Any,
    ordered: bool = False,
) -> np.ndarray[Any, Any]:
    y_opt: Any = np.asarray(y, dtype=np.float64) if task == "regression" else y
    y_grid = (
        pool_grid if (task == "regression" and pooling == "geometric") else None
    )
    res = models_lib.optimize_weights(
        dists,
        y_opt,
        pooling=pooling,
        objective="auto",
        y_grid=y_grid,
        shrinkage=shrinkage,
        ordered=ordered,
    )
    return np.asarray(res.weights, dtype=np.float64)


def _select_auto_shrinkage(
    task: str,
    val_dists: Sequence[Any],
    y_val: Any,
    *,
    pooling: Literal["geometric", "linear"],
    pool_grid: Any,
    classes: np.ndarray[Any, Any] | None,
    ordered: bool,
    seed: int,
    grid: Sequence[float] = FIXED_GRID,
) -> float:
    """Selects shrinkage strictly via inner CV on the validation slice."""
    n = len(y_val)
    k = min(AUTO_CV_FOLDS, n)
    if task == "classification":
        codes = pd.Categorical(y_val).codes
        _, counts = np.unique(codes, return_counts=True)
        if np.all(counts >= k) and k >= 2:
            splitter: Any = model_selection.StratifiedKFold(
                n_splits=k, shuffle=True, random_state=seed
            )
            folds = list(splitter.split(np.zeros(n), codes))
        else:
            splitter = model_selection.KFold(
                n_splits=k, shuffle=True, random_state=seed
            )
            folds = list(splitter.split(np.zeros(n)))
    else:
        splitter = model_selection.KFold(
            n_splits=k, shuffle=True, random_state=seed
        )
        folds = list(splitter.split(np.zeros(n)))

    candidates = (0.0, *grid, math.inf)
    best_lam = math.inf
    best_score = math.inf
    for lam in candidates:
        fold_scores: list[float] = []
        for tr_i, va_i in folds:
            tr_dists = [d[tr_i] for d in val_dists]
            va_dists = [d[va_i] for d in val_dists]
            w = _fit_weights(
                task,
                tr_dists,
                y_val[tr_i],
                pooling=pooling,
                shrinkage=lam,
                pool_grid=pool_grid,
                ordered=ordered,
            )
            fold_scores.append(
                _score_pool(
                    task,
                    va_dists,
                    y_val[va_i],
                    w,
                    pooling=pooling,
                    pool_grid=pool_grid,
                    classes=classes,
                    ordered=ordered,
                )
            )
        mean_score = float(np.mean(fold_scores))
        # Break ties in favor of stronger shrinkage.
        if mean_score < best_score - 1e-12 or (
            abs(mean_score - best_score) <= 1e-12 and lam > best_lam
        ):
            best_score = mean_score
            best_lam = lam
    return best_lam


def score_saved_forecasts(
    bundle: dict[str, Any],
    *,
    dataset: str,
    suite: str,
    half: str,
    fold: int,
    member_set: str,
    n_val: int,
    n_fit: int,
    pooling: Literal["geometric", "linear"],
    seed: int,
    fixed_grid: Sequence[float] = FIXED_GRID,
) -> list[dict[str, Any]]:
    """Scores equal, free, fixed@*, and automatic from native forecasts."""
    task = str(bundle["task"])
    val_dists = [d[:n_val] for d in bundle["val_dists"]]
    test_dists = bundle["test_dists"]
    y_val = bundle["y_val"][:n_val]
    y_test = bundle["y_test"]
    pool_grid = bundle["pool_grid"]
    classes: np.ndarray[Any, Any] | None = bundle["classes"]
    ordered = bool(bundle["ordered"])
    n_members = len(val_dists)
    u_w = np.full(n_members, 1.0 / n_members, dtype=np.float64)
    eq_score = _score_pool(
        task,
        test_dists,
        y_test,
        u_w,
        pooling=pooling,
        pool_grid=pool_grid,
        classes=classes,
        ordered=ordered,
    )

    rows: list[dict[str, Any]] = []
    specs: list[tuple[str, float | None]] = [
        ("equal", math.inf),
        ("free", 0.0),
        *[(f"fixed@{lam:g}", float(lam)) for lam in fixed_grid],
        ("automatic", None),
    ]
    for cand, lam in specs:
        t0 = time.perf_counter()
        if cand == "equal":
            w = u_w
            chosen_lam = math.inf
        elif cand == "automatic":
            chosen_lam = _select_auto_shrinkage(
                task,
                val_dists,
                y_val,
                pooling=pooling,
                pool_grid=pool_grid,
                classes=classes,
                ordered=ordered,
                seed=seed + n_val,
                grid=fixed_grid,
            )
            w = _fit_weights(
                task,
                val_dists,
                y_val,
                pooling=pooling,
                shrinkage=chosen_lam,
                pool_grid=pool_grid,
                ordered=ordered,
            )
        else:
            assert lam is not None
            chosen_lam = lam
            w = _fit_weights(
                task,
                val_dists,
                y_val,
                pooling=pooling,
                shrinkage=lam,
                pool_grid=pool_grid,
                ordered=ordered,
            )
        opt_s = time.perf_counter() - t0
        sc = _score_pool(
            task,
            test_dists,
            y_test,
            w,
            pooling=pooling,
            pool_grid=pool_grid,
            classes=classes,
            ordered=ordered,
        )
        eff_n = float(1.0 / np.sum(w * w))
        log_ratio = (
            float(math.log(sc / eq_score))
            if (sc > 0.0 and eq_score > 0.0)
            else float("nan")
        )
        rows.append(
            {
                "dataset": dataset,
                "suite": suite,
                "task": task,
                "half": half,
                "fold": fold,
                "member_set": member_set,
                "n_val": n_val,
                "pooling": pooling,
                "n_fit": n_fit,
                "n_test": int(len(y_test)),
                "candidate": cand,
                "shrinkage": "auto" if lam is None else f"{lam:g}",
                "selected_shrinkage": (
                    "inf" if math.isinf(chosen_lam) else f"{chosen_lam:g}"
                ),
                "score": sc,
                "equal_score": eq_score,
                "log_ratio": log_ratio,
                "weights_json": json.dumps([float(x) for x in w]),
                "max_weight": float(np.max(w)),
                "eff_n_members": eff_n,
                "forecast_seconds": float(bundle["forecast_seconds"]),
                "opt_seconds": float(opt_s),
                "peak_rss_mib": float(bundle["peak_rss_mib"]),
                "peak_gpu_mib": float(bundle["peak_gpu_mib"]),
                "status": "ok",
                "error": "",
            }
        )
    return rows


def _expected_slots(
    names: Sequence[str],
    folds: Sequence[int],
    member_sets: Sequence[str],
    val_sizes: Sequence[int],
    *,
    poolings: Sequence[str] = POOLINGS,
    candidates: Sequence[str] = ALL_CANDIDATES,
) -> set[tuple[str, int, str, int, str, str]]:
    slots: set[tuple[str, int, str, int, str, str]] = set()
    for name in names:
        meta = _ctr23.TASKS if name.startswith("ctr23_") else _tabarena.TASKS
        slug = name.removeprefix("ctr23_").removeprefix("tabarena_")
        task_obj = meta[slug]
        for fold in folds:
            n_tr = int(
                round(task_obj.n_rows * (task_obj.folds - 1) / task_obj.folds)
            )
            for n_val in eligible_val_sizes(n_tr, val_sizes):
                for mset in member_sets:
                    for pol in poolings:
                        for cand in candidates:
                            slots.add(
                                (name, int(fold), mset, n_val, str(pol), cand)
                            )
    return slots


def _load_done(out: pathlib.Path) -> set[tuple[str, int, str, int, str, str]]:
    if not out.exists():
        return set()
    df = pd.read_csv(out)
    if df.empty:
        return set()
    dedup = _common.keep_last_rows(df, KEY_COLS)
    done_df = dedup[dedup["status"].isin(["ok", "oom"])]
    return {
        (str(d), int(f), str(ms), int(nv), str(p), str(c))
        for d, f, ms, nv, p, c in zip(
            done_df["dataset"].tolist(),
            done_df["fold"].tolist(),
            done_df["member_set"].tolist(),
            done_df["n_val"].tolist(),
            done_df["pooling"].tolist(),
            done_df["candidate"].tolist(),
            strict=True,
        )
    }


def _run_dry() -> int:
    """Validates halves, text/date encoding, and pooling invariance."""
    halves = dataset_halves()
    ctr = [k for k in halves if k.startswith("ctr23_")]
    tab = [k for k in halves if k.startswith("tabarena_")]
    print(
        f"shrinkage_study dry-run: {len(ctr)} ctr23"
        f" ({sum(halves[k] == 'selection' for k in ctr)} sel),"
        f" {len(tab)} tabarena"
        f" ({sum(halves[k] == 'selection' for k in tab)} sel)"
    )

    tr_bm, te_bm = datasets.load_dataset(
        "tabarena_bank_marketing", split=True, fold=0
    )
    X_bm_tr, X_bm_te = _common.encode_text_columns(
        tr_bm.X.iloc[:200], te_bm.X.iloc[:50]
    )
    assert isinstance(X_bm_tr["poutcome"].dtype, pd.CategoricalDtype)
    assert isinstance(X_bm_te["poutcome"].dtype, pd.CategoricalDtype)

    tr_mc, te_mc = datasets.load_dataset(
        "tabarena_marketing_campaign", split=True, fold=0
    )
    X_mc_tr, X_mc_te = _common.encode_text_columns(
        tr_mc.X.iloc[:200], te_mc.X.iloc[:50]
    )
    assert pd.api.types.is_float_dtype(X_mc_tr["Dt_Customer"].dtype)
    assert bool(X_mc_tr["Dt_Customer"].notna().all())
    assert bool(X_mc_te["Dt_Customer"].notna().all())
    print("shrinkage_study dry-run: text/date encoding OK")

    rng = np.random.default_rng(SPLIT_SEED)
    y = rng.normal(size=40)
    # Use exact binary float64 inputs so affine rescaling stays exact.
    edges = np.arange(-5.0, 5.25, 0.25)
    mids = 0.5 * (edges[:-1] + edges[1:])
    cdfs = []
    for off, sc in ((0.1, 0.6), (-0.7, 1.1)):
        raw_m = np.exp(-0.5 * ((mids[None, :] - (y + off)[:, None]) / sc) ** 2)
        raw_m = raw_m / raw_m.sum(axis=1, keepdims=True)
        cdfs.append(distributions.HistogramDistribution(edges, raw_m))
    scaled_edges = 1024.0 * edges + 50.0
    scaled_y = 1024.0 * y + 50.0
    scaled_cdfs = [
        distributions.HistogramDistribution(scaled_edges, d.probabilities)
        for d in cdfs
    ]
    g0 = grid_lib.Grid.from_edges(edges, normalization="histogram")
    g1 = grid_lib.Grid.from_edges(scaled_edges, normalization="histogram")
    for pooling in POOLINGS:
        w0 = _fit_weights(
            "regression",
            cdfs,
            y,
            pooling=pooling,
            shrinkage=0.25,
            pool_grid=g0,
        )
        w1 = _fit_weights(
            "regression",
            scaled_cdfs,
            scaled_y,
            pooling=pooling,
            shrinkage=0.25,
            pool_grid=g1,
        )
        diff = float(np.max(np.abs(w0 - w1)))
        assert diff < 1e-10, f"{pooling} rescaling diff too large: {diff}"
        print(
            f"shrinkage_study dry-run: {pooling} rescaling max |dw|={diff:.3e}"
            " OK"
        )
    # Check native QuantileDistribution pooling works directly.
    q_levels = np.array([0.1, 0.25, 0.5, 0.75, 0.9], dtype=np.float64)
    q_dists = [
        distributions.QuantileDistribution(
            q_levels,
            y[:, None] + np.array([-1.2, -0.5, 0.0, 0.5, 1.2])[None, :],
        ),
        distributions.QuantileDistribution(
            q_levels,
            y[:, None] + np.array([-0.8, -0.3, 0.2, 0.7, 1.4])[None, :],
        ),
    ]
    w_q = np.array([0.5, 0.5], dtype=np.float64)
    assert math.isfinite(
        _score_pool(
            "regression", q_dists, y, w_q, pooling="geometric", pool_grid=g0
        )
    )
    assert math.isfinite(
        _score_pool(
            "regression", q_dists, y, w_q, pooling="linear", pool_grid=g0
        )
    )
    print("shrinkage_study dry-run: QuantileDistribution pooling OK")
    return 0


def _run_smoke(tmp_dir: pathlib.Path) -> int:
    """Runs a tiny CPU real-model smoke on cached causilo:v1.0."""
    for name, task in (
        ("ctr23_energy_efficiency", "regression"),
        ("tabarena_blood_transfusion_service_center", "classification"),
    ):
        tr, te = datasets.load_dataset(name, split=True, fold=0)
        X_fit_raw, y_fit = tr.X.iloc[:40].reset_index(drop=True), tr.y[:40]
        X_val_raw, y_val = tr.X.iloc[40:60].reset_index(drop=True), tr.y[40:60]
        X_test_raw, y_test = te.X.iloc[:20].reset_index(drop=True), te.y[:20]
        X_fit, X_val, X_test = _common.encode_text_columns(
            X_fit_raw, X_val_raw, X_test_raw
        )

        def _make_one(mid: str) -> Any:
            k = int(mid.removeprefix("causilo_"))
            return models_lib.LazyModel(
                "causilo",
                version="v1.0",
                n_estimators=1,
                device="cpu",
                random_state=k,
                progress=False,
            )

        load_member_set_bundle(
            tmp_dir,
            dataset=name,
            fold=0,
            task=task,
            member_ids=("causilo_0", "causilo_1"),
            X_fit=X_fit,
            y_fit=y_fit,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            commit="smoke",
            seed=SPLIT_SEED,
            max_val=20,
            max_fit_rows=40,
            max_test=20,
            make_member=_make_one,
            device="cpu",
            dry_run=True,
        )
        bundle = load_member_set_bundle(
            tmp_dir,
            dataset=name,
            fold=0,
            task=task,
            member_ids=("causilo_0", "causilo_1"),
            X_fit=X_fit,
            y_fit=y_fit,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            commit="smoke",
            seed=SPLIT_SEED,
            max_val=20,
            max_fit_rows=40,
            max_test=20,
            make_member=None,
            load_only=True,
            dry_run=True,
        )
        for pol in POOLINGS:
            rows = score_saved_forecasts(
                bundle,
                dataset=name,
                suite=_suite_and_task(name)[0],
                half="selection",
                fold=0,
                member_set="smoke",
                n_val=20,
                n_fit=40,
                pooling=pol,
                seed=SPLIT_SEED,
                fixed_grid=(0.1, 1.0),
            )
            assert len(rows) == 5
            assert all(math.isfinite(float(r["score"])) for r in rows)
            print(f"smoke OK {name} {pol}: {len(rows)} candidates scored")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=pathlib.Path, default=pathlib.Path("shrinkage_study.csv")
    )
    parser.add_argument(
        "--forecast-dir",
        type=pathlib.Path,
        default=pathlib.Path("shrinkage_forecasts"),
    )
    parser.add_argument("--datasets", nargs="+", default=["all"])
    parser.add_argument("--folds", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--member-sets",
        nargs="+",
        choices=MEMBER_SETS,
        default=list(MEMBER_SETS),
    )
    parser.add_argument(
        "--val-sizes", nargs="+", type=int, default=list(VAL_SIZES)
    )
    parser.add_argument(
        "--poolings", nargs="+", choices=POOLINGS, default=list(POOLINGS)
    )
    parser.add_argument("--max-fit-rows", type=int, default=4000)
    parser.add_argument("--max-test", type=int, default=5000)
    parser.add_argument("--stage", choices=STAGES, default="both")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--summarize", type=pathlib.Path, default=None)
    parser.add_argument("--n-boot", type=int, default=10_000)
    return parser


def _append_status_rows(
    out: pathlib.Path,
    done: set[tuple[str, int, str, int, str, str]],
    *,
    name: str,
    suite: str,
    task: str,
    half: str,
    fold: int,
    mset: str,
    needed_pairs: Sequence[tuple[int, Literal["geometric", "linear"]]],
    n_fit: int,
    n_test: int,
    status: str,
    err: str,
) -> None:
    for nv, pol_lit in needed_pairs:
        for cand in ALL_CANDIDATES:
            key = (name, fold, mset, nv, pol_lit, cand)
            if key not in done:
                _common.append(
                    {
                        "dataset": name,
                        "suite": suite,
                        "task": task,
                        "half": half,
                        "fold": fold,
                        "member_set": mset,
                        "n_val": nv,
                        "pooling": pol_lit,
                        "n_fit": n_fit,
                        "n_test": n_test,
                        "candidate": cand,
                        "shrinkage": "",
                        "selected_shrinkage": "",
                        "score": float("nan"),
                        "equal_score": float("nan"),
                        "log_ratio": float("nan"),
                        "weights_json": "",
                        "max_weight": float("nan"),
                        "eff_n_members": float("nan"),
                        "forecast_seconds": float("nan"),
                        "opt_seconds": float("nan"),
                        "peak_rss_mib": float("nan"),
                        "peak_gpu_mib": float("nan"),
                        "status": status,
                        "error": err,
                    },
                    out,
                )
                done.add(key)


def _unique_member_ids(member_sets: Sequence[str]) -> list[str]:
    unique: list[str] = []
    for mset in member_sets:
        for mid in MEMBER_SET_MEMBERS[mset]:
            if mid not in unique:
                unique.append(mid)
    return unique


def _needed_pairs_for_set(
    *,
    name: str,
    fold: int,
    mset: str,
    val_sizes: Sequence[int],
    poolings: Sequence[str],
    done: set[tuple[str, int, str, int, str, str]],
) -> list[tuple[int, Literal["geometric", "linear"]]]:
    needed: list[tuple[int, Literal["geometric", "linear"]]] = []
    for nv in val_sizes:
        for pol_raw in poolings:
            pol_lit: Literal["geometric", "linear"] = (
                "geometric" if pol_raw == "geometric" else "linear"
            )
            if any(
                (name, fold, mset, nv, pol_lit, c) not in done
                for c in ALL_CANDIDATES
            ):
                needed.append((nv, pol_lit))
    return needed


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the #751 shrinkage study."""
    args = _build_parser().parse_args(argv)
    halves = dataset_halves()
    names = sorted(halves) if args.datasets == ["all"] else list(args.datasets)

    if args.dry_run:
        return _run_dry()
    if args.smoke:
        import tempfile  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            return _run_smoke(pathlib.Path(tmp))
    if args.summarize is not None:
        df = pd.read_csv(args.summarize)
        expected = _expected_slots(
            names,
            args.folds,
            args.member_sets,
            args.val_sizes,
            poolings=args.poolings,
        )
        summary = _summary.summarize_results(
            df,
            expected_slots=expected,
            fixed_candidates=FIXED_CANDIDATES,
            poolings=tuple(args.poolings),
            n_boot=args.n_boot,
            seed=args.seed,
        )
        print(_summary.format_report(summary))
        return 0 if summary["verdict"] != "undecided" else 2

    setup = _common.setup()
    commit, dirty = _git_state(pathlib.Path(__file__).resolve().parent.parent)
    settings = {
        "datasets": names,
        "folds": args.folds,
        "member_sets": args.member_sets,
        "val_sizes": args.val_sizes,
        "poolings": args.poolings,
        "max_fit_rows": args.max_fit_rows,
        "max_test": args.max_test,
        "seed": args.seed,
    }
    if args.stage in ("scores", "both"):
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

    done = (
        _load_done(args.out)
        if (args.resume and args.stage in ("scores", "both"))
        else set()
    )
    unique_members = _unique_member_ids(args.member_sets)
    n_forecast_errors = 0
    n_missing_cases = 0

    for name in names:
        suite, task = _suite_and_task(name)
        half = halves[name]
        for fold in args.folds:
            tr, te = datasets.load_dataset(name, split=True, fold=fold)
            val_sizes = eligible_val_sizes(len(tr.y), args.val_sizes)
            if not val_sizes:
                continue
            max_val = max(val_sizes)
            fit_idx, val_idx = _split_fit_val(
                tr.y,
                max_val=max_val,
                max_fit_rows=args.max_fit_rows,
                task=task,
                seed=args.seed + fold,
            )
            test_idx = _common.draw(
                len(te.y), args.max_test, args.seed + 17 + fold
            )
            X_fit_raw, y_fit = (
                tr.X.iloc[fit_idx].reset_index(drop=True),
                tr.y[fit_idx],
            )
            X_val_raw, y_val = (
                tr.X.iloc[val_idx].reset_index(drop=True),
                tr.y[val_idx],
            )
            X_test_raw, y_test = (
                te.X.iloc[test_idx].reset_index(drop=True),
                te.y[test_idx],
            )
            X_fit, X_val, X_test = _common.encode_text_columns(
                X_fit_raw, X_val_raw, X_test_raw
            )

            if args.stage == "forecasts":
                for mid in unique_members:
                    cache_path = _member_cache_path(
                        args.forecast_dir, name, fold, mid
                    )
                    f_settings = _forecast_settings(
                        dataset=name,
                        fold=fold,
                        member_id=mid,
                        seed=args.seed,
                        max_val=max_val,
                        max_fit_rows=args.max_fit_rows,
                        max_test=args.max_test,
                        n_fit=len(fit_idx),
                        n_val=len(val_idx),
                        n_test=len(test_idx),
                    )
                    try:
                        _save_or_load_member(
                            cache_path,
                            member_id=mid,
                            task=task,
                            X_fit=X_fit,
                            y_fit=y_fit,
                            X_val=X_val,
                            X_test=X_test,
                            commit=commit,
                            forecast_settings=f_settings,
                            estimator_factory=functools.partial(
                                _build_member,
                                mid,
                                seed=args.seed + fold,
                                device=args.device,
                            ),
                            load_only=False,
                            device=args.device,
                        )
                    except _ForecastMismatchError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        err = _common.message(exc)
                        if _common.is_oom_error(exc):
                            _save_oom_member(
                                cache_path,
                                member_id=mid,
                                task=task,
                                error=err,
                                commit=commit,
                                forecast_settings=f_settings,
                                device=args.device,
                            )
                        else:
                            print(
                                f"forecast error ({name} fold={fold} {mid}): "
                                f"{err}",
                                file=sys.stderr,
                            )
                            n_forecast_errors += 1
                continue

            load_only = args.stage == "scores"
            make_member = (
                None
                if load_only
                else functools.partial(
                    _build_member,
                    seed=args.seed + fold,
                    device=args.device,
                )
            )
            for mset in args.member_sets:
                needed_pairs = _needed_pairs_for_set(
                    name=name,
                    fold=fold,
                    mset=mset,
                    val_sizes=val_sizes,
                    poolings=args.poolings,
                    done=done,
                )
                if not needed_pairs:
                    continue
                try:
                    bundle = load_member_set_bundle(
                        args.forecast_dir,
                        dataset=name,
                        fold=fold,
                        task=task,
                        member_ids=MEMBER_SET_MEMBERS[mset],
                        X_fit=X_fit,
                        y_fit=y_fit,
                        X_val=X_val,
                        y_val=y_val,
                        X_test=X_test,
                        y_test=y_test,
                        commit=commit,
                        seed=args.seed,
                        max_val=max_val,
                        max_fit_rows=args.max_fit_rows,
                        max_test=args.max_test,
                        make_member=make_member,
                        load_only=load_only,
                        device=args.device,
                    )
                except _ForecastMismatchError:
                    raise
                except FileNotFoundError as exc:
                    if load_only:
                        print(
                            f"missing forecast ({name} fold={fold} {mset}): "
                            f"{exc}",
                            file=sys.stderr,
                        )
                        n_missing_cases += 1
                        continue
                    _append_status_rows(
                        args.out,
                        done,
                        name=name,
                        suite=suite,
                        task=task,
                        half=half,
                        fold=fold,
                        mset=mset,
                        needed_pairs=needed_pairs,
                        n_fit=len(fit_idx),
                        n_test=len(test_idx),
                        status="error",
                        err=_common.message(exc),
                    )
                    continue
                except Exception as exc:  # noqa: BLE001
                    err = _common.message(exc)
                    status = "oom" if _common.is_oom_error(exc) else "error"
                    _append_status_rows(
                        args.out,
                        done,
                        name=name,
                        suite=suite,
                        task=task,
                        half=half,
                        fold=fold,
                        mset=mset,
                        needed_pairs=needed_pairs,
                        n_fit=len(fit_idx),
                        n_test=len(test_idx),
                        status=status,
                        err=err,
                    )
                    continue

                if bundle.get("status") == "oom":
                    _append_status_rows(
                        args.out,
                        done,
                        name=name,
                        suite=suite,
                        task=task,
                        half=half,
                        fold=fold,
                        mset=mset,
                        needed_pairs=needed_pairs,
                        n_fit=len(fit_idx),
                        n_test=len(test_idx),
                        status="oom",
                        err=str(bundle.get("error", "out of memory")),
                    )
                    continue

                try:
                    for nv, pol_lit in needed_pairs:
                        rows = score_saved_forecasts(
                            bundle,
                            dataset=name,
                            suite=suite,
                            half=half,
                            fold=fold,
                            member_set=mset,
                            n_val=nv,
                            n_fit=len(fit_idx),
                            pooling=pol_lit,
                            seed=args.seed + fold,
                        )
                        for row in rows:
                            key = (
                                name,
                                fold,
                                mset,
                                nv,
                                pol_lit,
                                str(row["candidate"]),
                            )
                            if key not in done:
                                _common.append(row, args.out)
                                done.add(key)
                except Exception as exc:  # noqa: BLE001
                    err = _common.message(exc)
                    status = "oom" if _common.is_oom_error(exc) else "error"
                    _append_status_rows(
                        args.out,
                        done,
                        name=name,
                        suite=suite,
                        task=task,
                        half=half,
                        fold=fold,
                        mset=mset,
                        needed_pairs=needed_pairs,
                        n_fit=len(fit_idx),
                        n_test=len(test_idx),
                        status=status,
                        err=err,
                    )
    if args.stage == "forecasts":
        return 1 if n_forecast_errors > 0 else 0
    if args.stage == "scores":
        return 2 if n_missing_cases > 0 else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
