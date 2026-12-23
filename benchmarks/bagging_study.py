# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Study comparing coordinated vs independent context bags (#797).

For every ``(dataset, fold, model, bag_fraction, seed, policy)`` slot, each
single-member forecast is fitted and saved once to an ``.npz`` file (using
identical member seeds across policies so only the bag draw changes). The
pooled proper score, secondary per-member mean score, coverage statistics,
runtime, and peak memory are computed from the saved forecasts.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import functools
import math
import pathlib
import subprocess
import sys
import time
from typing import Any

import _bagging_study_summary as _summary
import _common
import numpy as np
import pandas as pd

from lazy import _ctr23
from lazy import _tabarena
from lazy import datasets
from lazy import distributions
from lazy import grid as grid_lib
from lazy import models as models_lib
from lazy.models import _members

MODELS: tuple[str, ...] = ("tabpfn", "tabicl")
BAG_FRACTIONS: tuple[float, ...] = (0.05, 0.10, 0.25)
SEEDS: tuple[int, ...] = (0, 1, 2)
POLICIES: tuple[str, ...] = ("independent", "coordinated")
N_MEMBERS = 8
MIN_TRAIN_ROWS = 10_000
COLUMNS: tuple[str, ...] = (
    "dataset",
    "canonical_dataset",
    "suite",
    "task",
    "fold",
    "model",
    "bag_fraction",
    "bag_rows",
    "n_train",
    "n_test",
    "n_members",
    "seed",
    "policy",
    "score",
    "member_mean_score",
    "uncovered_rows",
    "covered_fraction",
    "min_count",
    "max_count",
    "count_spread",
    "forecast_seconds",
    "peak_rss_mb",
    "peak_vram_mb",
    "status",
    "error",
)

_CANONICAL_OVERRIDES: dict[str, str] = {
    "ctr23_diamonds": "diamonds",
    "tabarena_diamonds": "diamonds",
    "ctr23_california_housing": "california_housing",
    "tabarena_houses": "california_housing",
    "ctr23_physiochemical_protein": "physiochemical_protein",
    "tabarena_physiochemical_protein": "physiochemical_protein",
    "ctr23_superconductivity": "superconductivity",
    "tabarena_superconductivity": "superconductivity",
}


def canonical_dataset(name: str) -> str:
    """Maps overlapping CTR23 and TabArena regression tasks to one id."""
    return _CANONICAL_OVERRIDES.get(name, name)


def _suite_and_task(name: str) -> tuple[str, str]:
    if name.startswith("ctr23_"):
        return "ctr23", "regression"
    slug = name.removeprefix("tabarena_")
    return "tabarena", _tabarena.TASKS[slug].task


def discover_large_datasets(
    *, min_train_rows: int = MIN_TRAIN_ROWS
) -> list[str]:
    """Lists CTR23 and TabArena tasks with >= ``min_train_rows`` in fold 0."""
    names: list[str] = []
    for prefix, tasks in (
        ("ctr23", _ctr23.TASKS),
        ("tabarena", _tabarena.TASKS),
    ):
        for slug, task_obj in sorted(tasks.items()):
            est_train = int(
                round(task_obj.n_rows * (task_obj.folds - 1) / task_obj.folds)
            )
            if est_train >= min_train_rows:
                names.append(f"{prefix}_{slug}")
    return names


def draw_independent_bags(
    n_members: int,
    bag_rows: int,
    n_rows: int,
    seed: int,
    strata: np.ndarray[Any, Any] | None = None,
) -> list[np.ndarray[Any, Any]]:
    """Delegates independent draws to ``lazy.models._members.draw_bags``."""
    return _members.draw_bags(n_members, bag_rows, n_rows, seed, strata=strata)


def draw_coordinated_bags(
    n_members: int,
    bag_rows: int,
    n_rows: int,
    seed: int,
    strata: np.ndarray[Any, Any] | None = None,
) -> list[np.ndarray[Any, Any]]:
    """Deals shuffled rows evenly across members (wrapping cyclically).

    When ``strata`` is given, class shares follow
    ``_members.stratum_counts`` and each class is dealt cyclically so every
    class's coverage counts differ by at most 1.
    """
    if bag_rows >= n_rows:
        return [np.arange(n_rows, dtype=np.int64) for _ in range(n_members)]
    rng = np.random.default_rng(seed)
    if strata is None:
        perm = rng.permutation(n_rows).astype(np.int64)
        idx = np.arange(bag_rows, dtype=np.int64)
        return [
            np.sort(perm[(m * bag_rows + idx) % n_rows])
            for m in range(n_members)
        ]

    n_strata = int(np.max(strata)) + 1
    rows = [
        np.flatnonzero(strata == k).astype(np.int64) for k in range(n_strata)
    ]
    sizes = np.array([r.size for r in rows], dtype=np.int64)
    counts = _members.stratum_counts(sizes, bag_rows, rng)
    perms = [rng.permutation(r) for r in rows]
    bags: list[np.ndarray[Any, Any]] = []
    for m in range(n_members):
        parts: list[np.ndarray[Any, Any]] = []
        for k, c_k in enumerate(counts):
            ck = int(c_k)
            if ck == 0:
                continue
            sk = int(sizes[k])
            pos = (m * ck + np.arange(ck, dtype=np.int64)) % sk
            parts.append(perms[k][pos])
        bags.append(np.sort(np.concatenate(parts)))
    return bags


def bag_coverage_stats(
    bags: Sequence[np.ndarray[Any, Any]], n_rows: int
) -> dict[str, Any]:
    """Computes row coverage statistics across a set of bags."""
    counts = np.zeros(n_rows, dtype=np.int64)
    for bag in bags:
        counts[bag] += 1
    uncovered = int(np.sum(counts == 0))
    min_c = int(np.min(counts))
    max_c = int(np.max(counts))
    return {
        "uncovered_rows": uncovered,
        "covered_fraction": float(1.0 - uncovered / max(1, n_rows)),
        "min_count": min_c,
        "max_count": max_c,
        "count_spread": max_c - min_c,
    }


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


def _shared_grid(
    y_train: np.ndarray[Any, Any], n_bins: int = 256
) -> grid_lib.Grid:
    arr = np.asarray(y_train, dtype=np.float64)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    span = hi - lo
    pad = 0.2 * span if span > 0.0 else max(abs(lo) * 0.1, 1.0)
    return grid_lib.Grid.linear(
        lo - pad, hi + pad, n_bins, normalization="histogram"
    )


def _member_cache_path(
    forecast_dir: pathlib.Path,
    *,
    dataset: str,
    fold: int,
    model: str,
    bag_fraction: float,
    seed: int,
    policy: str,
    member_idx: int,
) -> pathlib.Path:
    pct = f"{round(bag_fraction * 100.0):03d}"
    fname = (
        f"{dataset}__f{fold}__{model}__bf{pct}"
        f"__s{seed}__{policy}__m{member_idx}.npz"
    )
    return forecast_dir / fname


def _save_or_load_member(
    path: pathlib.Path,
    *,
    task: str,
    X_bag: pd.DataFrame,
    y_bag: Any,
    X_test: pd.DataFrame,
    edges: np.ndarray[Any, Any],
    classes: list[str],
    estimator_factory: Callable[[], Any],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fits and saves one member forecast once, or loads it from disk."""
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            return {
                "probs": np.asarray(data["probs"], dtype=np.float64),
                "seconds": float(data["seconds"]),
                "peak_rss_mb": float(data["peak_rss_mb"]),
                "peak_vram_mb": float(data["peak_vram_mb"]),
            }
    est = estimator_factory()
    t0 = time.perf_counter()
    mem: dict[str, float] = {"rss_mb": 0.0, "vram_mb": 0.0}
    probs_box: list[np.ndarray[Any, Any]] = []

    def _run_one() -> None:
        est.fit(X_bag, y_bag)
        if task == "regression":
            grid = grid_lib.Grid.from_edges(edges, normalization="histogram")
            dens = np.asarray(
                est.predict_pdf(X_test, y_grid=grid), dtype=np.float64
            )
            mass = dens * np.diff(edges)[None, :]
            mass = np.maximum(mass, 0.0)
            mass = mass / np.maximum(mass.sum(axis=1, keepdims=True), 1e-300)
            probs_box.append(mass)
        else:
            raw = np.asarray(est.predict_proba(X_test), dtype=np.float64)
            est_cls = [str(c) for c in est.classes_]
            if est_cls == classes:
                aligned = raw
            else:
                aligned = np.zeros(
                    (len(X_test), len(classes)), dtype=np.float64
                )
                for src_i, c in enumerate(est_cls):
                    if c in classes:
                        aligned[:, classes.index(c)] = raw[:, src_i]
            probs_box.append(aligned)

    if dry_run:
        _run_one()
    else:
        with _common.peak_memory() as mem:
            _run_one()
    elapsed = time.perf_counter() - t0
    probs = probs_box[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(
        tmp,
        probs=probs,
        seconds=np.array(elapsed, dtype=np.float64),
        peak_rss_mb=np.array(float(mem.get("rss_mb", 0.0)), dtype=np.float64),
        peak_vram_mb=np.array(float(mem.get("vram_mb", 0.0)), dtype=np.float64),
    )
    tmp.replace(path)
    return {
        "probs": probs,
        "seconds": float(elapsed),
        "peak_rss_mb": float(mem.get("rss_mb", 0.0)),
        "peak_vram_mb": float(mem.get("vram_mb", 0.0)),
    }


def _score_probs(
    task: str,
    probs: np.ndarray[Any, Any],
    y_test_arr: np.ndarray[Any, Any],
    edges: np.ndarray[Any, Any],
) -> float:
    if task == "regression":
        norm = np.maximum(probs, 0.0)
        norm = norm / np.maximum(norm.sum(axis=1, keepdims=True), 1e-300)
        dist = distributions.HistogramDistribution(edges, norm)
        return float(np.mean(dist.crps(y_test_arr)))
    clipped = np.clip(probs, 1e-15, 1.0)
    idx = np.arange(len(y_test_arr))
    return float(-np.mean(np.log(clipped[idx, y_test_arr])))


def run_policy_slot(
    *,
    forecast_dir: pathlib.Path,
    dataset: str,
    suite: str,
    task: str,
    fold: int,
    model: str,
    bag_fraction: float,
    seed: int,
    policy: str,
    n_members: int,
    X_train: pd.DataFrame,
    y_train: Any,
    X_test: pd.DataFrame,
    y_test: Any,
    edges: np.ndarray[Any, Any],
    classes: list[str],
    make_member: Callable[[int], Any],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Draws bags, saves/reuses member forecasts, and scores one policy slot."""
    n_rows = len(y_train)
    bag_rows = max(1, int(round(bag_fraction * n_rows)))
    strata: np.ndarray[Any, Any] | None = None
    if task == "classification":
        y_cat = pd.Categorical(y_train, categories=classes)
        strata = np.asarray(y_cat.codes, dtype=np.int64)
        y_test_arr = np.asarray(
            pd.Categorical([str(v) for v in y_test], categories=classes).codes,
            dtype=np.int64,
        )
    else:
        y_test_arr = np.asarray(y_test, dtype=np.float64)

    bags = (
        draw_independent_bags(n_members, bag_rows, n_rows, seed, strata=strata)
        if policy == "independent"
        else draw_coordinated_bags(
            n_members, bag_rows, n_rows, seed, strata=strata
        )
    )
    cov = bag_coverage_stats(bags, n_rows)

    member_probs: list[np.ndarray[Any, Any]] = []
    member_scores: list[float] = []
    total_s = 0.0
    max_rss = 0.0
    max_vram = 0.0
    for m_idx, bag in enumerate(bags):
        m_seed = _members.member_seed(seed, m_idx)
        m_path = _member_cache_path(
            forecast_dir,
            dataset=dataset,
            fold=fold,
            model=model,
            bag_fraction=bag_fraction,
            seed=seed,
            policy=policy,
            member_idx=m_idx,
        )
        m_out = _save_or_load_member(
            m_path,
            task=task,
            X_bag=X_train.iloc[bag].reset_index(drop=True),
            y_bag=y_train[bag],
            X_test=X_test,
            edges=edges,
            classes=classes,
            estimator_factory=functools.partial(make_member, m_seed),
            dry_run=dry_run,
        )
        member_probs.append(m_out["probs"])
        member_scores.append(
            _score_probs(task, m_out["probs"], y_test_arr, edges)
        )
        total_s += m_out["seconds"]
        max_rss = max(max_rss, m_out["peak_rss_mb"])
        max_vram = max(max_vram, m_out["peak_vram_mb"])

    pooled = np.mean(np.stack(member_probs, axis=0), axis=0)
    pooled_score = _score_probs(task, pooled, y_test_arr, edges)
    return {
        "dataset": dataset,
        "canonical_dataset": canonical_dataset(dataset),
        "suite": suite,
        "task": task,
        "fold": int(fold),
        "model": model,
        "bag_fraction": float(bag_fraction),
        "bag_rows": int(bag_rows),
        "n_train": int(n_rows),
        "n_test": int(len(y_test_arr)),
        "n_members": int(n_members),
        "seed": int(seed),
        "policy": policy,
        "score": pooled_score,
        "member_mean_score": float(np.mean(member_scores)),
        **cov,
        "forecast_seconds": float(total_s),
        "peak_rss_mb": float(max_rss),
        "peak_vram_mb": float(max_vram),
        "status": "ok",
        "error": "",
    }


def _expected_slots(
    names: Sequence[str],
    folds: Sequence[int],
    models: Sequence[str],
    bag_fractions: Sequence[float],
    seeds: Sequence[int],
) -> set[tuple[str, int, str, float, int, str]]:
    slots: set[tuple[str, int, str, float, int, str]] = set()
    for name in names:
        for fold in folds:
            for mod in models:
                for bf in bag_fractions:
                    for seed in seeds:
                        for pol in POLICIES:
                            slots.add(
                                (
                                    name,
                                    int(fold),
                                    mod,
                                    float(bf),
                                    int(seed),
                                    pol,
                                )
                            )
    return slots


def _load_done(
    out: pathlib.Path,
) -> set[tuple[str, int, str, float, int, str]]:
    if not out.exists():
        return set()
    df = pd.read_csv(out)
    if df.empty:
        return set()
    ok = df[df["status"] == "ok"]
    return {
        (str(d), int(f), str(m), round(float(bf), 6), int(s), str(p))
        for d, f, m, bf, s, p in zip(
            ok["dataset"].tolist(),
            ok["fold"].tolist(),
            ok["model"].tolist(),
            ok["bag_fraction"].tolist(),
            ok["seed"].tolist(),
            ok["policy"].tolist(),
            strict=True,
        )
    }


def _run_dry() -> int:
    """Validates >=10k-row task discovery and coverage invariants."""
    large = discover_large_datasets()
    print(f"bagging_study dry-run: {len(large)} tasks with est train >= 10,000")
    for bf in BAG_FRACTIONS:
        b = int(round(bf * 10_000))
        indep = bag_coverage_stats(
            draw_independent_bags(N_MEMBERS, b, 10_000, 0), 10_000
        )
        coord = bag_coverage_stats(
            draw_coordinated_bags(N_MEMBERS, b, 10_000, 0), 10_000
        )
        assert coord["count_spread"] <= 1
        if N_MEMBERS * b >= 10_000:
            assert coord["uncovered_rows"] == 0
        print(
            f"  bf={bf:.2f}: indep uncovered={indep['uncovered_rows']},"
            f" coord uncovered={coord['uncovered_rows']},"
            f" spread={coord['count_spread']}"
        )
    return 0


def _build_single_member(model: str, device: str, seed: int) -> Any:
    return models_lib.LazyModel(
        model,
        n_estimators=1,
        device=device,
        random_state=seed,
        progress=False,
    )


def _run_smoke(tmp_dir: pathlib.Path) -> int:
    """Runs a tiny CPU real-model smoke on cached tabicl:v2."""
    for name, task in (
        ("ctr23_energy_efficiency", "regression"),
        ("tabarena_blood_transfusion_service_center", "classification"),
    ):
        tr, te = datasets.load_dataset(name, split=True, fold=0)
        X_tr, y_tr = tr.X.iloc[:60].reset_index(drop=True), tr.y[:60]
        X_te, y_te = te.X.iloc[:20].reset_index(drop=True), te.y[:20]
        if task == "regression":
            edges = np.asarray(
                _shared_grid(
                    np.asarray(y_tr, dtype=np.float64), n_bins=64
                ).edges,
                dtype=np.float64,
            )
            classes: list[str] = []
        else:
            edges = np.array([], dtype=np.float64)
            classes = [str(c) for c in pd.Categorical(y_tr).categories]
        for pol in POLICIES:
            row = run_policy_slot(
                forecast_dir=tmp_dir,
                dataset=name,
                suite=_suite_and_task(name)[0],
                task=task,
                fold=0,
                model="tabicl",
                bag_fraction=0.5,
                seed=0,
                policy=pol,
                n_members=2,
                X_train=X_tr,
                y_train=y_tr,
                X_test=X_te,
                y_test=y_te,
                edges=edges,
                classes=classes,
                make_member=lambda ms: models_lib.LazyModel(
                    "tabicl",
                    n_estimators=1,
                    device="cpu",
                    random_state=ms,
                    progress=False,
                ),
                dry_run=True,
            )
            assert math.isfinite(float(row["score"]))
            print(f"smoke OK {name} {pol}: score={row['score']:.4f}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=pathlib.Path, default=pathlib.Path("bagging_study.csv")
    )
    parser.add_argument(
        "--forecast-dir",
        type=pathlib.Path,
        default=pathlib.Path("bagging_forecasts"),
    )
    parser.add_argument("--datasets", nargs="+", default=["all"])
    parser.add_argument(
        "--models", nargs="+", choices=MODELS, default=list(MODELS)
    )
    parser.add_argument(
        "--bag-fractions", nargs="+", type=float, default=list(BAG_FRACTIONS)
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--n-members", type=int, default=N_MEMBERS)
    parser.add_argument("--folds", nargs="+", type=int, default=[0])
    parser.add_argument("--max-test", type=int, default=5000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--summarize", type=pathlib.Path, default=None)
    parser.add_argument("--n-boot", type=int, default=10_000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the #797 bagging study."""
    args = _build_parser().parse_args(argv)
    names = (
        discover_large_datasets()
        if args.datasets == ["all"]
        else list(args.datasets)
    )
    if args.dry_run:
        return _run_dry()
    if args.smoke:
        import tempfile  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            return _run_smoke(pathlib.Path(tmp))
    if args.summarize is not None:
        df = pd.read_csv(args.summarize)
        expected = _expected_slots(
            names, args.folds, args.models, args.bag_fractions, args.seeds
        )
        summary = _summary.summarize_results(
            df,
            expected_slots=expected,
            bag_fractions=tuple(args.bag_fractions),
            n_boot=args.n_boot,
        )
        print(_summary.format_report(summary))
        return 0 if summary["verdict"] != "undecided" else 2

    setup = _common.setup()
    commit, dirty = _git_state(pathlib.Path(__file__).resolve().parent.parent)
    settings = {
        "datasets": names,
        "models": args.models,
        "bag_fractions": args.bag_fractions,
        "seeds": args.seeds,
        "n_members": args.n_members,
        "folds": args.folds,
        "max_test": args.max_test,
        "device": args.device,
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
        for fold in args.folds:
            tr, te = datasets.load_dataset(name, split=True, fold=fold)
            test_idx = _common.draw(len(te.y), args.max_test, 797 + fold)
            X_test = te.X.iloc[test_idx].reset_index(drop=True)
            y_test = te.y[test_idx]
            if task == "regression":
                edges = np.asarray(
                    _shared_grid(np.asarray(tr.y, dtype=np.float64)).edges,
                    dtype=np.float64,
                )
                classes: list[str] = []
            else:
                edges = np.array([], dtype=np.float64)
                classes = [str(c) for c in pd.Categorical(tr.y).categories]
            for mod in args.models:
                for bf in args.bag_fractions:
                    for seed in args.seeds:
                        for pol in POLICIES:
                            key = (
                                name,
                                int(fold),
                                mod,
                                round(float(bf), 6),
                                int(seed),
                                pol,
                            )
                            if key in done:
                                continue
                            try:
                                row = run_policy_slot(
                                    forecast_dir=args.forecast_dir,
                                    dataset=name,
                                    suite=suite,
                                    task=task,
                                    fold=fold,
                                    model=mod,
                                    bag_fraction=float(bf),
                                    seed=int(seed),
                                    policy=pol,
                                    n_members=args.n_members,
                                    X_train=tr.X.reset_index(drop=True),
                                    y_train=tr.y,
                                    X_test=X_test,
                                    y_test=y_test,
                                    edges=edges,
                                    classes=classes,
                                    make_member=functools.partial(
                                        _build_single_member, mod, args.device
                                    ),
                                )
                            except Exception as exc:  # noqa: BLE001
                                row = {
                                    "dataset": name,
                                    "canonical_dataset": canonical_dataset(
                                        name
                                    ),
                                    "suite": suite,
                                    "task": task,
                                    "fold": int(fold),
                                    "model": mod,
                                    "bag_fraction": float(bf),
                                    "bag_rows": max(
                                        1, int(round(float(bf) * len(tr.y)))
                                    ),
                                    "n_train": int(len(tr.y)),
                                    "n_test": int(len(y_test)),
                                    "n_members": int(args.n_members),
                                    "seed": int(seed),
                                    "policy": pol,
                                    "score": float("nan"),
                                    "member_mean_score": float("nan"),
                                    "uncovered_rows": -1,
                                    "covered_fraction": float("nan"),
                                    "min_count": -1,
                                    "max_count": -1,
                                    "count_spread": -1,
                                    "forecast_seconds": float("nan"),
                                    "peak_rss_mb": float("nan"),
                                    "peak_vram_mb": float("nan"),
                                    "status": "error",
                                    "error": _common.message(exc),
                                }
                            _common.append(row, args.out)
                            done.add(key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
