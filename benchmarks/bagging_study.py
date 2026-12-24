# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Study comparing coordinated vs independent context bags (#797).

For every ``(dataset, fold, model, bag_fraction, seed, policy)`` slot, fits a
real ``LazyModel(model, n_estimators=8, bag_size=bag_fraction, ...)`` once
(patching ``lazy.models._members.draw_bags`` to ``draw_coordinated_bags``
during ``fit`` under ``"coordinated"``) and scores with lazy's native positive
proper loss ``-est.score(X_test, y_test)`` (CRPS for regression, full Brier
score for classification). Row coverage statistics come straight from
``est.context_``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Sequence
import contextlib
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
from lazy import models as models_lib
from lazy.models import _members

MODELS: tuple[str, ...] = ("tabpfn", "tabicl")
BAG_FRACTIONS: tuple[float, ...] = (0.05, 0.10, 0.25)
SEEDS: tuple[int, ...] = (0, 1, 2)
POLICIES: tuple[str, ...] = ("independent", "coordinated")
N_MEMBERS = 8
MIN_TRAIN_ROWS = 10_000
MAX_TRAIN_ROWS = 20_000
MAX_TEST_ROWS = 2_048

# The four TabArena regression tasks that duplicate CTR23 entries are excluded
# so only the CTR23 copy is kept (25 unique tasks total).
_EXCLUDED_DUPLICATES: frozenset[str] = frozenset(
    {
        "tabarena_diamonds",
        "tabarena_houses",
        "tabarena_physiochemical_protein",
        "tabarena_superconductivity",
    }
)

KEY_COLS: tuple[str, ...] = (
    "dataset",
    "fold",
    "model",
    "bag_fraction",
    "seed",
    "policy",
)
COLUMNS: tuple[str, ...] = (
    "dataset",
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
    "uncovered_rows",
    "covered_fraction",
    "min_count",
    "max_count",
    "count_spread",
    "fit_seconds",
    "score_seconds",
    "peak_rss_mib",
    "peak_gpu_mib",
    "status",
    "error",
)


def _suite_and_task(name: str) -> tuple[str, str]:
    if name.startswith("ctr23_"):
        return "ctr23", "regression"
    slug = name.removeprefix("tabarena_")
    return "tabarena", _tabarena.TASKS[slug].task


def discover_large_datasets(
    *, min_train_rows: int = MIN_TRAIN_ROWS
) -> list[str]:
    """Lists unique CTR23 and TabArena tasks with >= ``min_train_rows``."""
    names: list[str] = []
    for prefix, tasks in (
        ("ctr23", _ctr23.TASKS),
        ("tabarena", _tabarena.TASKS),
    ):
        for slug, task_obj in sorted(tasks.items()):
            full_name = f"{prefix}_{slug}"
            if full_name in _EXCLUDED_DUPLICATES:
                continue
            est_train = int(
                round(task_obj.n_rows * (task_obj.folds - 1) / task_obj.folds)
            )
            if est_train >= min_train_rows:
                names.append(full_name)
    return names


def draw_independent_bags(
    n_members: int,
    bag_rows: int,
    n_rows: int,
    seed: int | np.random.SeedSequence,
    strata: np.ndarray[Any, Any] | None = None,
) -> list[np.ndarray[Any, Any]]:
    """Delegates independent draws to ``lazy.models._members.draw_bags``."""
    return _members.draw_bags(n_members, bag_rows, n_rows, seed, strata=strata)


def draw_coordinated_bags(
    n_members: int,
    bag_rows: int,
    n_rows: int,
    seed: int | np.random.SeedSequence,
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


@contextlib.contextmanager
def _patch_draw_bags(policy: str) -> Iterator[None]:
    """Patches ``lazy.models._members.draw_bags`` for coordinated bagging."""
    if policy == "independent":
        yield
        return
    if policy != "coordinated":
        raise ValueError(f"unknown policy: {policy!r}")
    original = _members.draw_bags
    _members.draw_bags = draw_coordinated_bags
    try:
        yield
    finally:
        _members.draw_bags = original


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


def _cap_split(
    X: pd.DataFrame,
    y: Any,
    *,
    max_rows: int,
    task: str,
    seed: int,
) -> tuple[pd.DataFrame, Any]:
    """Deterministically caps a split to ``max_rows``."""
    n = len(y)
    if n <= max_rows:
        return X.reset_index(drop=True), y
    if task == "classification":
        codes = pd.Categorical(y).codes
        uniq, counts = np.unique(codes, return_counts=True)
        if max_rows >= uniq.size and np.all(counts >= 1):
            rng = np.random.default_rng(seed)
            take = _members.stratum_counts(counts, max_rows, rng)
            parts: list[np.ndarray[Any, Any]] = []
            for cls_code, n_take in zip(uniq, take, strict=True):
                cls_rows = np.flatnonzero(codes == cls_code)
                parts.append(rng.choice(cls_rows, int(n_take), replace=False))
            idx = np.sort(np.concatenate(parts))
            return X.iloc[idx].reset_index(drop=True), y[idx]
    idx = _common.draw(n, max_rows, seed)
    return X.iloc[idx].reset_index(drop=True), y[idx]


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


def _build_model(
    device: str, model: str, n_members: int, bag_fraction: float, seed: int
) -> Any:
    return models_lib.LazyModel(
        model,
        n_estimators=n_members,
        bag_size=bag_fraction,
        random_state=seed,
        device=device,
        progress=False,
    )


def run_policy_slot(
    *,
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
    make_model: Callable[[str, int, float, int], Any],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fits one ``LazyModel`` under ``policy`` and scores native loss."""
    est = make_model(model, n_members, float(bag_fraction), int(seed))
    mem: dict[str, float] = {
        "peak_rss_mib": float("nan"),
        "peak_gpu_mib": float("nan"),
    }
    timings: dict[str, float] = {}
    loss_box: list[float] = []

    def _run_one() -> None:
        t0 = time.perf_counter()
        with _patch_draw_bags(policy):
            est.fit(X_train, y_train)
        timings["fit_seconds"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        loss_box.append(-float(est.score(X_test, y_test)))
        timings["score_seconds"] = time.perf_counter() - t1

    if dry_run:
        _run_one()
    else:
        with _common.peak_memory() as mem:
            _run_one()

    ctx = est.context_
    counts = np.asarray(ctx.inclusion_counts, dtype=np.int64)
    min_c = int(np.min(counts))
    max_c = int(np.max(counts))
    return {
        "dataset": dataset,
        "suite": suite,
        "task": task,
        "fold": int(fold),
        "model": model,
        "bag_fraction": float(bag_fraction),
        "bag_rows": int(ctx.bag_rows),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_members": int(n_members),
        "seed": int(seed),
        "policy": policy,
        "score": float(loss_box[0]),
        "uncovered_rows": int(len(ctx.uncovered_rows)),
        "covered_fraction": float(ctx.coverage),
        "min_count": min_c,
        "max_count": max_c,
        "count_spread": max_c - min_c,
        "fit_seconds": float(timings["fit_seconds"]),
        "score_seconds": float(timings["score_seconds"]),
        "peak_rss_mib": float(mem.get("peak_rss_mib", float("nan"))),
        "peak_gpu_mib": float(mem.get("peak_gpu_mib", float("nan"))),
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
                                    round(float(bf), 6),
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
    dedup = _common.keep_last_rows(df, KEY_COLS, round_cols={"bag_fraction": 6})
    done_df = dedup[dedup["status"].isin(["ok", "oom"])]
    return {
        (str(d), int(f), str(m), round(float(bf), 6), int(s), str(p))
        for d, f, m, bf, s, p in zip(
            done_df["dataset"].tolist(),
            done_df["fold"].tolist(),
            done_df["model"].tolist(),
            done_df["bag_fraction"].tolist(),
            done_df["seed"].tolist(),
            done_df["policy"].tolist(),
            strict=True,
        )
    }


def _run_dry() -> int:
    """Validates 25 unique tasks, text encoding, and coverage invariants."""
    large = discover_large_datasets()
    assert len(large) == 25, f"expected 25 unique tasks, got {len(large)}"
    assert not any(name in _EXCLUDED_DUPLICATES for name in large)
    print(f"bagging_study dry-run: {len(large)} unique tasks (>= 10,000 train)")

    for ds_name, col in (
        ("tabarena_bank_marketing", "poutcome"),
        ("tabarena_hr_analytics_job_change_of_data_scientists", "experience"),
    ):
        tr, te = datasets.load_dataset(ds_name, split=True, fold=0)
        X_tr, X_te = _common.encode_text_columns(
            tr.X.iloc[:200], te.X.iloc[:50]
        )
        assert isinstance(X_tr[col].dtype, pd.CategoricalDtype)
        assert isinstance(X_te[col].dtype, pd.CategoricalDtype)
    print("bagging_study dry-run: text encoding OK")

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


def _run_smoke() -> int:
    """Runs a tiny CPU real-model smoke on cached tabicl:v2."""
    for name, task in (
        ("ctr23_energy_efficiency", "regression"),
        ("tabarena_blood_transfusion_service_center", "classification"),
    ):
        tr, te = datasets.load_dataset(name, split=True, fold=0)
        X_tr_raw, y_tr = tr.X.iloc[:60].reset_index(drop=True), tr.y[:60]
        X_te_raw, y_te = te.X.iloc[:20].reset_index(drop=True), te.y[:20]
        X_tr, X_te = _common.encode_text_columns(X_tr_raw, X_te_raw)
        for pol in POLICIES:
            fitted: list[Any] = []

            def _make(
                model_name: str,
                n_est: int,
                bf: float,
                seed: int,
                _box: list[Any] = fitted,
            ) -> Any:
                est = _build_model("cpu", model_name, n_est, bf, seed)
                _box.append(est)
                return est

            row = run_policy_slot(
                dataset=name,
                suite=_suite_and_task(name)[0],
                task=task,
                fold=0,
                model="tabicl",
                bag_fraction=0.5,
                seed=0,
                policy=pol,
                n_members=4,
                X_train=X_tr,
                y_train=y_tr,
                X_test=X_te,
                y_test=y_te,
                make_model=_make,
                dry_run=True,
            )
            assert math.isfinite(float(row["score"]))
            if pol == "coordinated":
                assert row["uncovered_rows"] == 0
                if task == "regression":
                    assert row["count_spread"] <= 1
                else:
                    # Stratified Hamilton shares guarantee spread <= 1 per
                    # class, though global spread can exceed 1 when rounding
                    # shifts small- and large-class inclusion rates apart.
                    counts = np.asarray(fitted[0].context_.inclusion_counts)
                    codes = pd.Categorical(y_tr).codes
                    for cls_code in np.unique(codes):
                        ck = counts[codes == cls_code]
                        assert int(ck.max() - ck.min()) <= 1
            print(
                f"smoke OK {name} {pol}: score={row['score']:.4f},"
                f" spread={row['count_spread']},"
                f" uncovered={row['uncovered_rows']}"
            )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=pathlib.Path, default=pathlib.Path("bagging_study.csv")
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
    parser.add_argument("--max-train", type=int, default=MAX_TRAIN_ROWS)
    parser.add_argument("--max-test", type=int, default=MAX_TEST_ROWS)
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
        return _run_smoke()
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
        "max_train": args.max_train,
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
            X_tr_raw, y_train = _cap_split(
                tr.X, tr.y, max_rows=args.max_train, task=task, seed=797 + fold
            )
            X_te_raw, y_test = _cap_split(
                te.X,
                te.y,
                max_rows=args.max_test,
                task=task,
                seed=797 + 100 + fold,
            )
            X_train, X_test = _common.encode_text_columns(X_tr_raw, X_te_raw)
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
                                    dataset=name,
                                    suite=suite,
                                    task=task,
                                    fold=fold,
                                    model=mod,
                                    bag_fraction=float(bf),
                                    seed=int(seed),
                                    policy=pol,
                                    n_members=args.n_members,
                                    X_train=X_train,
                                    y_train=y_train,
                                    X_test=X_test,
                                    y_test=y_test,
                                    make_model=functools.partial(
                                        _build_model, args.device
                                    ),
                                )
                            except Exception as exc:  # noqa: BLE001
                                status = (
                                    "oom"
                                    if _common.is_oom_error(exc)
                                    else "error"
                                )
                                row = {
                                    "dataset": name,
                                    "suite": suite,
                                    "task": task,
                                    "fold": int(fold),
                                    "model": mod,
                                    "bag_fraction": float(bf),
                                    "bag_rows": max(
                                        1, int(round(float(bf) * len(y_train)))
                                    ),
                                    "n_train": int(len(y_train)),
                                    "n_test": int(len(y_test)),
                                    "n_members": int(args.n_members),
                                    "seed": int(seed),
                                    "policy": pol,
                                    "score": float("nan"),
                                    "uncovered_rows": -1,
                                    "covered_fraction": float("nan"),
                                    "min_count": -1,
                                    "max_count": -1,
                                    "count_spread": -1,
                                    "fit_seconds": float("nan"),
                                    "score_seconds": float("nan"),
                                    "peak_rss_mib": float("nan"),
                                    "peak_gpu_mib": float("nan"),
                                    "status": status,
                                    "error": _common.message(exc),
                                }
                            _common.append(row, args.out)
                            done.add(key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
