# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Study comparing ensemble-weight shrinkage strategies (#751).

Each ``(dataset, fold, member_set)`` runs one prediction pass per member,
saves the validation and outer-test forecasts to an ``.npz`` file, and scores
``equal``, ``free``, ``fixed@<lam>``, and ``automatic`` (inner CV on the
validation slice alone) from those saved forecasts. Outer test rows never
enter weight optimization or shrinkage selection.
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
from typing import Any, cast, Literal

import _common
import _shrinkage_study_summary as _summary
import numpy as np
import pandas as pd
from sklearn import model_selection

from lazy import _ctr23
from lazy import _tabarena
from lazy import datasets
from lazy import distributions
from lazy import grid as grid_lib
from lazy import models as models_lib

SPLIT_SEED = 751
VAL_SIZES: tuple[int, ...] = (50, 200, 1000)
MIN_FIT_ROWS = 200
AUTO_CV_FOLDS = 5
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
FIXED_CANDIDATES: tuple[str, ...] = tuple(
    f"fixed@{lam:g}" for lam in FIXED_GRID
)
ALL_CANDIDATES: tuple[str, ...] = (
    "equal",
    "free",
    *FIXED_CANDIDATES,
    "automatic",
)
COLUMNS: tuple[str, ...] = (
    "dataset",
    "suite",
    "task",
    "half",
    "fold",
    "member_set",
    "n_val",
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
    "peak_rss_mb",
    "peak_vram_mb",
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


def _build_members(
    member_set: str, *, seed: int, device: str
) -> list[tuple[str, Any]]:
    """Builds the named unfitted estimators for one member set."""
    if member_set == "diverse":
        return [
            (
                "tabpfn",
                models_lib.LazyModel(
                    "tabpfn", device=device, random_state=seed, progress=False
                ),
            ),
            (
                "tabicl",
                models_lib.LazyModel(
                    "tabicl",
                    device=device,
                    random_state=seed + 1,
                    progress=False,
                ),
            ),
            (
                "causilo",
                models_lib.LazyModel(
                    "causilo",
                    device=device,
                    random_state=seed + 2,
                    progress=False,
                ),
            ),
            (
                "kumo_small",
                models_lib.LazyModel(
                    "kumo",
                    version="v1-small",
                    device=device,
                    random_state=seed + 3,
                    progress=False,
                ),
            ),
        ]
    if member_set == "near_copies":
        return [
            (
                f"tabpfn_{k}",
                models_lib.LazyModel(
                    "tabpfn",
                    n_estimators=4,
                    device=device,
                    random_state=seed + k,
                    progress=False,
                ),
            )
            for k in range(4)
        ]
    if member_set == "one_weak":
        return [
            (
                "tabpfn",
                models_lib.LazyModel(
                    "tabpfn", device=device, random_state=seed, progress=False
                ),
            ),
            (
                "tabicl",
                models_lib.LazyModel(
                    "tabicl",
                    device=device,
                    random_state=seed + 1,
                    progress=False,
                ),
            ),
            (
                "causilo",
                models_lib.LazyModel(
                    "causilo",
                    device=device,
                    random_state=seed + 2,
                    progress=False,
                ),
            ),
            (
                "tabpfn_weak",
                models_lib.LazyModel(
                    "tabpfn",
                    bag_size=20,
                    n_estimators=1,
                    device=device,
                    random_state=seed + 99,
                    progress=False,
                ),
            ),
        ]
    raise ValueError(f"unknown member_set: {member_set!r}")


def _shared_grid(
    y_fit: np.ndarray[Any, Any], n_bins: int = 256
) -> grid_lib.Grid:
    """Builds one shared histogram grid strictly from ``y_fit``."""
    arr = np.asarray(y_fit, dtype=np.float64)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    span = hi - lo
    pad = 0.2 * span if span > 0.0 else max(abs(lo) * 0.1, 1.0)
    return grid_lib.Grid.linear(
        lo - pad, hi + pad, n_bins, normalization="histogram"
    )


def _split_fit_val(
    y_train: Any,
    *,
    max_val: int,
    max_fit_rows: int | None,
    task: str,
    seed: int,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Splits outer train indices into ``(fit_idx, val_idx)``."""
    n = len(y_train)
    rng = np.random.default_rng(seed)
    if task == "classification":
        codes = pd.Categorical(y_train).codes
        uniq, counts = np.unique(codes, return_counts=True)
        # Stratified draw when every class has >= 2 rows.
        if np.all(counts >= 2) and max_val >= len(uniq):
            val_parts: list[np.ndarray[Any, Any]] = []
            fit_parts: list[np.ndarray[Any, Any]] = []
            # Allocate exact Hamilton shares so prefixes stay balanced.
            raw = max_val * counts / n
            take = np.maximum(1, np.floor(raw).astype(np.int64))
            take = np.minimum(take, counts - 1)
            while int(take.sum()) < max_val:
                rem = raw - take
                rem[take >= counts - 1] = -math.inf
                take[int(np.argmax(rem))] += 1
            while int(take.sum()) > max_val:
                rem = take - raw
                rem[take <= 1] = -math.inf
                take[int(np.argmax(rem))] -= 1
            for cls_code, n_take in zip(uniq, take, strict=True):
                rows = np.flatnonzero(codes == cls_code)
                perm = rng.permutation(rows)
                val_parts.append(perm[: int(n_take)])
                fit_parts.append(perm[int(n_take) :])
            val_idx = np.concatenate(val_parts)
            rng.shuffle(val_idx)
            fit_idx = np.concatenate(fit_parts)
            rng.shuffle(fit_idx)
            if max_fit_rows is not None and len(fit_idx) > max_fit_rows:
                fit_idx = fit_idx[:max_fit_rows]
            return np.sort(fit_idx), val_idx
    perm = rng.permutation(n)
    val_idx = perm[:max_val]
    fit_idx = perm[max_val:]
    if max_fit_rows is not None and len(fit_idx) > max_fit_rows:
        fit_idx = fit_idx[:max_fit_rows]
    return np.sort(fit_idx), val_idx


def _save_or_load_forecasts(
    cache_path: pathlib.Path,
    *,
    task: str,
    X_fit: pd.DataFrame,
    y_fit: Any,
    X_val: pd.DataFrame,
    y_val: Any,
    X_test: pd.DataFrame,
    y_test: Any,
    member_builder: Callable[[], list[tuple[str, Any]]],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Loads cached forecasts or runs each member once and writes ``.npz``."""
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as data:
            return {
                "task": str(data["task"]),
                "member_names": [str(x) for x in data["member_names"]],
                "val_probs": np.asarray(data["val_probs"], dtype=np.float64),
                "test_probs": np.asarray(data["test_probs"], dtype=np.float64),
                "y_val": np.asarray(data["y_val"]),
                "y_test": np.asarray(data["y_test"]),
                "edges": (
                    np.asarray(data["edges"], dtype=np.float64)
                    if "edges" in data
                    else np.array([], dtype=np.float64)
                ),
                "classes": (
                    [str(x) for x in data["classes"]]
                    if "classes" in data
                    else []
                ),
                "forecast_seconds": float(data["forecast_seconds"]),
                "peak_rss_mb": float(data["peak_rss_mb"]),
                "peak_vram_mb": float(data["peak_vram_mb"]),
            }

    members = member_builder()
    member_names = [m[0] for m in members]
    edges = np.array([], dtype=np.float64)
    classes: list[str] = []
    if task == "regression":
        grid = _shared_grid(np.asarray(y_fit, dtype=np.float64))
        edges = np.asarray(grid.edges, dtype=np.float64)
        y_val_arr = np.asarray(y_val, dtype=np.float64)
        y_test_arr = np.asarray(y_test, dtype=np.float64)
    else:
        y_fit_cat = pd.Categorical(y_fit)
        classes = [str(c) for c in y_fit_cat.categories]
        cat_dtype = pd.CategoricalDtype(categories=classes)
        y_val_arr = pd.Categorical(
            [str(v) for v in y_val], dtype=cat_dtype
        ).codes.astype(np.int64)
        y_test_arr = pd.Categorical(
            [str(v) for v in y_test], dtype=cat_dtype
        ).codes.astype(np.int64)

    t0 = time.perf_counter()
    mem: dict[str, float] = {"rss_mb": 0.0, "vram_mb": 0.0}
    val_list: list[np.ndarray[Any, Any]] = []
    test_list: list[np.ndarray[Any, Any]] = []

    def _run_all() -> None:
        for _, est in members:
            est.fit(X_fit, y_fit)
            if task == "regression":
                vp = np.asarray(
                    est.predict_pdf(X_val, y_grid=grid), dtype=np.float64
                )
                tp = np.asarray(
                    est.predict_pdf(X_test, y_grid=grid), dtype=np.float64
                )
                widths = np.diff(edges)[None, :]
                vp = vp * widths
                tp = tp * widths
                vp = vp / np.maximum(vp.sum(axis=1, keepdims=True), 1e-300)
                tp = tp / np.maximum(tp.sum(axis=1, keepdims=True), 1e-300)
            else:
                vp_raw = np.asarray(est.predict_proba(X_val), dtype=np.float64)
                tp_raw = np.asarray(est.predict_proba(X_test), dtype=np.float64)
                est_cls = [str(c) for c in est.classes_]
                if est_cls == classes:
                    vp, tp = vp_raw, tp_raw
                else:
                    vp = np.zeros((len(X_val), len(classes)), dtype=np.float64)
                    tp = np.zeros((len(X_test), len(classes)), dtype=np.float64)
                    for src_i, c in enumerate(est_cls):
                        if c in classes:
                            dst_i = classes.index(c)
                            vp[:, dst_i] = vp_raw[:, src_i]
                            tp[:, dst_i] = tp_raw[:, src_i]
            val_list.append(vp)
            test_list.append(tp)

    if dry_run:
        _run_all()
    else:
        with _common.peak_memory() as mem:
            _run_all()
    elapsed = time.perf_counter() - t0

    val_probs = np.stack(val_list, axis=0)
    test_probs = np.stack(test_list, axis=0)
    payload: dict[str, Any] = {
        "task": np.array(task),
        "member_names": np.array(member_names),
        "val_probs": val_probs,
        "test_probs": test_probs,
        "y_val": y_val_arr,
        "y_test": y_test_arr,
        "edges": edges,
        "classes": np.array(classes),
        "forecast_seconds": np.array(elapsed, dtype=np.float64),
        "peak_rss_mb": np.array(
            float(mem.get("rss_mb", 0.0)), dtype=np.float64
        ),
        "peak_vram_mb": np.array(
            float(mem.get("vram_mb", 0.0)), dtype=np.float64
        ),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(cache_path.name + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(cache_path)
    return {
        "task": task,
        "member_names": member_names,
        "val_probs": val_probs,
        "test_probs": test_probs,
        "y_val": y_val_arr,
        "y_test": y_test_arr,
        "edges": edges,
        "classes": classes,
        "forecast_seconds": float(elapsed),
        "peak_rss_mb": float(mem.get("rss_mb", 0.0)),
        "peak_vram_mb": float(mem.get("vram_mb", 0.0)),
    }


def _score_pool(
    task: str,
    probs: np.ndarray[Any, Any],
    y: np.ndarray[Any, Any],
    weights: np.ndarray[Any, Any],
    edges: np.ndarray[Any, Any],
) -> float:
    """Computes proper score of linearly pooled saved forecasts."""
    pooled = np.tensordot(weights, probs, axes=(0, 0))
    if task == "regression":
        pooled = np.maximum(pooled, 0.0)
        pooled = pooled / np.maximum(pooled.sum(axis=1, keepdims=True), 1e-300)
        dist = distributions.HistogramDistribution(edges, pooled)
        return float(np.mean(dist.crps(y)))
    clipped = np.clip(pooled, 1e-15, 1.0)
    idx = np.arange(len(y))
    return float(-np.mean(np.log(clipped[idx, y])))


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


def _make_member_dists(
    task: str,
    probs: np.ndarray[Any, Any],
    edges: np.ndarray[Any, Any],
    classes: Sequence[str] = (),
) -> list[Any]:
    if task == "regression":
        return [
            distributions.HistogramDistribution(edges, probs[m])
            for m in range(probs.shape[0])
        ]
    labels = (
        list(classes) if classes else [str(i) for i in range(probs.shape[2])]
    )
    labels_arr = np.asarray(labels, dtype=object)
    return [
        distributions.CategoricalDistribution(probs[m], labels_arr)
        for m in range(probs.shape[0])
    ]


def _fit_weights(
    task: str,
    probs: np.ndarray[Any, Any],
    y: np.ndarray[Any, Any],
    edges: np.ndarray[Any, Any],
    *,
    pooling: str,
    shrinkage: float,
    classes: Sequence[str] = (),
) -> np.ndarray[Any, Any]:
    obj = "crps" if task == "regression" else "log_loss"
    members = _make_member_dists(task, probs, edges, classes=classes)
    pool_lit = cast(Literal["linear", "geometric"], pooling)
    if task == "classification":
        labels = (
            list(classes)
            if classes
            else [str(i) for i in range(probs.shape[2])]
        )
        y_opt: Any = np.array([labels[int(c)] for c in y], dtype=object)
        res = models_lib.optimize_weights(
            members,
            y_opt,
            pooling=pool_lit,
            objective=obj,
            shrinkage=shrinkage,
        )
    else:
        res = models_lib.optimize_weights(
            members,
            np.asarray(y, dtype=np.float64),
            pooling=pool_lit,
            objective=obj,
            shrinkage=shrinkage,
        )
    return np.asarray(res.weights, dtype=np.float64)


def _select_auto_shrinkage(
    task: str,
    val_probs: np.ndarray[Any, Any],
    y_val: np.ndarray[Any, Any],
    edges: np.ndarray[Any, Any],
    *,
    pooling: str,
    seed: int,
    grid: Sequence[float] = FIXED_GRID,
    classes: Sequence[str] = (),
) -> float:
    """Selects shrinkage strictly via inner CV on the validation slice."""
    n = len(y_val)
    k = min(AUTO_CV_FOLDS, n)
    if task == "classification":
        _, counts = np.unique(y_val, return_counts=True)
        if np.all(counts >= k) and k >= 2:
            splitter: Any = model_selection.StratifiedKFold(
                n_splits=k, shuffle=True, random_state=seed
            )
            folds = list(splitter.split(np.zeros(n), y_val))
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
            w = _fit_weights(
                task,
                val_probs[:, tr_i, :],
                y_val[tr_i],
                edges,
                pooling=pooling,
                shrinkage=lam,
                classes=classes,
            )
            fold_scores.append(
                _score_pool(task, val_probs[:, va_i, :], y_val[va_i], w, edges)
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
    pooling: str,
    seed: int,
    fixed_grid: Sequence[float] = FIXED_GRID,
) -> list[dict[str, Any]]:
    """Scores equal, free, fixed@*, and automatic from saved forecasts."""
    task = bundle["task"]
    val_probs = bundle["val_probs"][:, :n_val, :]
    test_probs = bundle["test_probs"]
    y_val = bundle["y_val"][:n_val]
    y_test = bundle["y_test"]
    edges = bundle["edges"]
    classes: list[str] = bundle.get("classes", [])
    n_members = val_probs.shape[0]
    u_w = np.full(n_members, 1.0 / n_members, dtype=np.float64)
    eq_score = _score_pool(task, test_probs, y_test, u_w, edges)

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
                val_probs,
                y_val,
                edges,
                pooling=pooling,
                seed=seed + n_val,
                grid=fixed_grid,
                classes=classes,
            )
            w = _fit_weights(
                task,
                val_probs,
                y_val,
                edges,
                pooling=pooling,
                shrinkage=chosen_lam,
                classes=classes,
            )
        else:
            assert lam is not None
            chosen_lam = lam
            w = _fit_weights(
                task,
                val_probs,
                y_val,
                edges,
                pooling=pooling,
                shrinkage=lam,
                classes=classes,
            )
        opt_s = time.perf_counter() - t0
        sc = _score_pool(task, test_probs, y_test, w, edges)
        eff_n = float(1.0 / np.sum(w * w))
        rows.append(
            {
                "dataset": dataset,
                "suite": suite,
                "task": task,
                "half": half,
                "fold": fold,
                "member_set": member_set,
                "n_val": n_val,
                "n_fit": n_fit,
                "n_test": int(len(y_test)),
                "candidate": cand,
                "shrinkage": "auto" if lam is None else f"{lam:g}",
                "selected_shrinkage": (
                    "inf" if math.isinf(chosen_lam) else f"{chosen_lam:g}"
                ),
                "score": sc,
                "equal_score": eq_score,
                "log_ratio": float(math.log(sc / eq_score)),
                "weights_json": json.dumps([float(x) for x in w]),
                "max_weight": float(np.max(w)),
                "eff_n_members": eff_n,
                "forecast_seconds": bundle["forecast_seconds"],
                "opt_seconds": float(opt_s),
                "peak_rss_mb": bundle["peak_rss_mb"],
                "peak_vram_mb": bundle["peak_vram_mb"],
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
    candidates: Sequence[str] = ALL_CANDIDATES,
) -> set[tuple[str, int, str, int, str]]:
    slots: set[tuple[str, int, str, int, str]] = set()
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
                    for cand in candidates:
                        slots.add((name, int(fold), mset, n_val, cand))
    return slots


def _load_done(out: pathlib.Path) -> set[tuple[str, int, str, int, str]]:
    if not out.exists():
        return set()
    df = pd.read_csv(out)
    if df.empty:
        return set()
    ok = df[df["status"] == "ok"]
    return {
        (str(d), int(f), str(ms), int(nv), str(c))
        for d, f, ms, nv, c in zip(
            ok["dataset"].tolist(),
            ok["fold"].tolist(),
            ok["member_set"].tolist(),
            ok["n_val"].tolist(),
            ok["candidate"].tolist(),
            strict=True,
        )
    }


def _run_dry() -> int:
    """Validates dataset discovery, halves, and rescaling invariance."""
    halves = dataset_halves()
    ctr = [k for k in halves if k.startswith("ctr23_")]
    tab = [k for k in halves if k.startswith("tabarena_")]
    print(
        f"shrinkage_study dry-run: {len(ctr)} ctr23"
        f" ({sum(halves[k] == 'selection' for k in ctr)} sel),"
        f" {len(tab)} tabarena"
        f" ({sum(halves[k] == 'selection' for k in tab)} sel)"
    )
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
    base_probs = np.stack([d.probabilities for d in cdfs], axis=0)
    w0 = _fit_weights(
        "regression", base_probs, y, edges, pooling="linear", shrinkage=0.25
    )
    w1 = _fit_weights(
        "regression",
        base_probs,
        1024.0 * y + 50.0,
        1024.0 * edges + 50.0,
        pooling="linear",
        shrinkage=0.25,
    )
    diff = float(np.max(np.abs(w0 - w1)))
    assert diff < 1e-10, f"rescaling diff too large: {diff}"
    print(f"shrinkage_study dry-run: rescaling max |dw|={diff:.3e} OK")
    return 0


def _run_smoke(tmp_dir: pathlib.Path) -> int:
    """Runs a tiny CPU real-model smoke on cached causilo:v1.0."""
    for name, task in (
        ("ctr23_energy_efficiency", "regression"),
        ("tabarena_blood_transfusion_service_center", "classification"),
    ):
        tr, te = datasets.load_dataset(name, split=True, fold=0)
        X_fit, y_fit = tr.X.iloc[:40].reset_index(drop=True), tr.y[:40]
        X_val, y_val = tr.X.iloc[40:60].reset_index(drop=True), tr.y[40:60]
        X_test, y_test = te.X.iloc[:20].reset_index(drop=True), te.y[:20]

        def _build(seed_offset: int = 0) -> list[tuple[str, Any]]:
            return [
                (
                    f"causilo_{k}",
                    models_lib.LazyModel(
                        "causilo",
                        version="v1.0",
                        n_estimators=1,
                        device="cpu",
                        random_state=seed_offset + k,
                        progress=False,
                    ),
                )
                for k in range(2)
            ]

        bundle = _save_or_load_forecasts(
            tmp_dir / f"{name}.npz",
            task=task,
            X_fit=X_fit,
            y_fit=y_fit,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            member_builder=_build,
            dry_run=True,
        )
        rows = score_saved_forecasts(
            bundle,
            dataset=name,
            suite=_suite_and_task(name)[0],
            half="selection",
            fold=0,
            member_set="smoke",
            n_val=20,
            n_fit=40,
            pooling="linear",
            seed=SPLIT_SEED,
            fixed_grid=(0.1, 1.0),
        )
        assert len(rows) == 5
        assert all(math.isfinite(float(r["score"])) for r in rows)
        print(f"smoke OK {name}: {len(rows)} candidates scored")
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
        "--pooling", choices=("linear", "geometric"), default="linear"
    )
    parser.add_argument("--max-fit-rows", type=int, default=4000)
    parser.add_argument("--max-test", type=int, default=5000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--summarize", type=pathlib.Path, default=None)
    parser.add_argument("--n-boot", type=int, default=10_000)
    return parser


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
            names, args.folds, args.member_sets, args.val_sizes
        )
        summary = _summary.summarize_results(
            df,
            expected_slots=expected,
            fixed_candidates=FIXED_CANDIDATES,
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
        "pooling": args.pooling,
        "max_fit_rows": args.max_fit_rows,
        "max_test": args.max_test,
        "device": args.device,
        "seed": args.seed,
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
            X_fit, y_fit = (
                tr.X.iloc[fit_idx].reset_index(drop=True),
                tr.y[fit_idx],
            )
            X_val, y_val = (
                tr.X.iloc[val_idx].reset_index(drop=True),
                tr.y[val_idx],
            )
            X_test, y_test = (
                te.X.iloc[test_idx].reset_index(drop=True),
                te.y[test_idx],
            )
            for mset in args.member_sets:
                needed = [
                    nv
                    for nv in val_sizes
                    if any(
                        (name, fold, mset, nv, c) not in done
                        for c in ALL_CANDIDATES
                    )
                ]
                if not needed:
                    continue
                cache_path = args.forecast_dir / f"{name}__f{fold}__{mset}.npz"
                try:
                    bundle = _save_or_load_forecasts(
                        cache_path,
                        task=task,
                        X_fit=X_fit,
                        y_fit=y_fit,
                        X_val=X_val,
                        y_val=y_val,
                        X_test=X_test,
                        y_test=y_test,
                        member_builder=functools.partial(
                            _build_members,
                            mset,
                            seed=args.seed + fold,
                            device=args.device,
                        ),
                    )
                    for nv in needed:
                        rows = score_saved_forecasts(
                            bundle,
                            dataset=name,
                            suite=suite,
                            half=half,
                            fold=fold,
                            member_set=mset,
                            n_val=nv,
                            n_fit=len(fit_idx),
                            pooling=args.pooling,
                            seed=args.seed + fold,
                        )
                        for row in rows:
                            key = (name, fold, mset, nv, str(row["candidate"]))
                            if key not in done:
                                _common.append(row, args.out)
                                done.add(key)
                except Exception as exc:  # noqa: BLE001
                    err = _common.message(exc)
                    for nv in needed:
                        for cand in ALL_CANDIDATES:
                            key = (name, fold, mset, nv, cand)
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
                                        "n_fit": len(fit_idx),
                                        "n_test": len(test_idx),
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
                                        "peak_rss_mb": float("nan"),
                                        "peak_vram_mb": float("nan"),
                                        "status": "error",
                                        "error": err,
                                    },
                                    args.out,
                                )
                                done.add(key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
