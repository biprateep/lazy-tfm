# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Decision-rule summary for the #797 coordinated bagging study."""

from __future__ import annotations

import math
from typing import Any

import _common
import numpy as np
import pandas as pd

GAIN_THRESHOLD = 0.005  # 0.5% improvement required at some bag size.
REGRESS_LIMIT = 0.005  # No bag size may regress by more than 0.5% on average.
KEY_COLS: tuple[str, ...] = (
    "dataset",
    "fold",
    "model",
    "bag_fraction",
    "seed",
    "policy",
)
OOM_GROUP_COLS: tuple[str, ...] = (
    "dataset",
    "fold",
    "model",
    "bag_fraction",
    "seed",
)


def bonferroni_bootstrap_ci(
    values: np.ndarray[Any, Any],
    *,
    n_tests: int = 3,
    n_boot: int = 10_000,
    seed: int = 797,
) -> tuple[float, float]:
    """Computes a two-sided Bonferroni-corrected percentile bootstrap CI."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = 0.05 / max(1, int(n_tests))
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def _paired_log_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Pairs coordinated vs independent rows on matched slots."""
    keys = ["dataset", "fold", "model", "bag_fraction", "seed"]
    coord = df[df["policy"] == "coordinated"][[*keys, "score"]].rename(
        columns={"score": "s_coord"}
    )
    indep = df[df["policy"] == "independent"][[*keys, "score"]].rename(
        columns={"score": "s_indep"}
    )
    merged = coord.merge(indep, on=keys, how="inner")
    if merged.empty:
        return merged
    sc = merged["s_coord"].to_numpy(dtype=np.float64)
    si = merged["s_indep"].to_numpy(dtype=np.float64)
    return merged.assign(log_ratio=np.log(sc / si))


def summarize_results(
    df: pd.DataFrame,
    *,
    expected_slots: set[tuple[str, int, str, float, int, str]],
    bag_fractions: tuple[float, ...] = (0.05, 0.10, 0.25),
    n_boot: int = 10_000,
    seed: int = 797,
) -> dict[str, Any]:
    """Applies #797's decision rule to a bagging study results table.

    Keeps the last row per slot so ``--resume`` retries supersede earlier
    failures. Excludes both policies of any
    ``(dataset, fold, model, bag_fraction, seed)`` pair that hits OOM and lists
    every excluded case explicitly. Returns ``verdict="undecided"`` if any
    non-OOM slot is missing or failed.
    """
    classified = _common.classify_slots(
        df,
        key_cols=KEY_COLS,
        expected_slots=expected_slots,
        oom_group_cols=OOM_GROUP_COLS,
        round_cols={"bag_fraction": 6},
    )
    counts = {
        "n_expected": classified["n_expected"],
        "n_active_expected": classified["n_active_expected"],
        "n_ok": classified["n_ok"],
        "n_missing": classified["n_missing"],
        "n_failed": classified["n_failed"],
        "n_oom_excluded_slots": classified["n_oom_excluded_slots"],
        "n_oom_excluded_cases": classified["n_oom_excluded_cases"],
        "excluded_oom_cases": classified["excluded_oom_cases"],
    }
    if not classified["complete"]:
        return {
            "verdict": "undecided",
            "reason": (
                f"incomplete results: {classified['n_missing']} missing slots,"
                f" {classified['n_failed']} failed rows"
            ),
            **counts,
            "by_bag_fraction": {},
        }

    ok_df = classified["ok_df"]
    bad_scores = _common.find_invalid_scores(
        ok_df, score_col="score", key_cols=KEY_COLS
    )
    if bad_scores:
        return {
            "verdict": "undecided",
            "reason": (
                f"{len(bad_scores)} ok row(s) with non-finite or non-positive"
                f" score (first: {bad_scores[0]})"
            ),
            "invalid_score_rows": bad_scores,
            **counts,
            "by_bag_fraction": {},
        }
    paired = _paired_log_ratios(ok_df)
    if paired.empty:
        return {
            "verdict": "undecided",
            "reason": "no matched coordinated/independent pairs",
            **counts,
            "by_bag_fraction": {},
        }

    n_tests = len(bag_fractions)
    by_bf: dict[str, dict[str, float]] = {}
    any_win = False
    any_regress = False
    coverage_issues: list[str] = []
    for idx, bf in enumerate(bag_fractions):
        key_bf = round(float(bf), 6)
        exp_tables = {
            str(s[0]) for s in expected_slots if round(float(s[3]), 6) == key_bf
        }
        sub = paired[paired["bag_fraction"].round(6) == key_bf]
        if sub.empty:
            by_bf[f"{bf:.2f}"] = {
                "n_datasets": 0.0,
                "mean_log_ratio": float("nan"),
                "rel_gain": float("nan"),
                "bonf_ci_lo": float("nan"),
                "bonf_ci_hi": float("nan"),
                "uncorr_ci_lo": float("nan"),
                "uncorr_ci_hi": float("nan"),
            }
            _, cov_msg = _common.check_surviving_tables(
                exp_tables, set(), label=f"tables at bag_fraction={bf:.2f}"
            )
            if cov_msg is not None:
                coverage_issues.append(cov_msg)
            continue
        ds_means = sub.groupby("dataset", sort=True)["log_ratio"].mean()
        cov_ok, cov_msg = _common.check_surviving_tables(
            exp_tables,
            set(ds_means.index.astype(str)),
            label=f"tables at bag_fraction={bf:.2f}",
        )
        if not cov_ok and cov_msg is not None:
            coverage_issues.append(cov_msg)
        vals = ds_means.to_numpy(dtype=np.float64)
        mean_lr = float(vals.mean())
        bonf_lo, bonf_hi = bonferroni_bootstrap_ci(
            vals, n_tests=n_tests, n_boot=n_boot, seed=seed + idx
        )
        unc_lo, unc_hi = _common.paired_bootstrap_ci(
            vals, n_boot=n_boot, seed=seed + idx
        )
        rel_gain = 1.0 - math.exp(mean_lr)
        rel_worse = math.exp(mean_lr) - 1.0
        if not (math.isfinite(mean_lr) and math.isfinite(bonf_hi)):
            coverage_issues.append(
                f"non-finite statistic at bag_fraction={bf:.2f}"
            )
        if rel_gain >= GAIN_THRESHOLD and bonf_hi < 0.0:
            any_win = True
        if rel_worse > REGRESS_LIMIT:
            any_regress = True
        by_bf[f"{bf:.2f}"] = {
            "n_datasets": float(vals.size),
            "mean_log_ratio": mean_lr,
            "rel_gain": rel_gain,
            "bonf_ci_lo": bonf_lo,
            "bonf_ci_hi": bonf_hi,
            "uncorr_ci_lo": unc_lo,
            "uncorr_ci_hi": unc_hi,
        }

    if coverage_issues:
        return {
            "verdict": "undecided",
            "reason": "; ".join(coverage_issues),
            **counts,
            "by_bag_fraction": by_bf,
        }

    if any_win and not any_regress:
        verdict = "build_option"
        reason = (
            "at least one bag fraction improves >= 0.5% with Bonferroni CI < 0"
            " and no bag fraction regresses > 0.5%"
        )
    elif any_win and any_regress:
        verdict = "no_change"
        reason = (
            "a bag fraction met the >= 0.5% gain criterion, but another bag"
            " fraction regressed > 0.5% on average"
        )
    else:
        verdict = "no_change"
        reason = (
            "no bag fraction achieved >= 0.5% mean gain with"
            " Bonferroni-corrected CI wholly below 0"
        )

    cov_summary: dict[str, float] = {}
    for pol in ("independent", "coordinated"):
        sub_p = ok_df[ok_df["policy"] == pol]
        if not sub_p.empty:
            cov_summary[f"{pol}_mean_uncovered_frac"] = float(
                1.0 - sub_p["covered_fraction"].mean()
            )
            cov_summary[f"{pol}_max_count_spread"] = float(
                sub_p["count_spread"].max()
            )

    by_model: dict[str, float] = {}
    for mod, grp in paired.groupby("model", sort=True):
        by_model[str(mod)] = float(
            grp.groupby("dataset", sort=True)["log_ratio"].mean().mean()
        )

    by_task: dict[str, float] = {}
    if "task" in ok_df.columns:
        task_map = (
            ok_df[["dataset", "task"]]
            .drop_duplicates()
            .set_index("dataset")["task"]
            .to_dict()
        )
        paired_t = paired.assign(task=paired["dataset"].map(task_map))
        for tname, grp in paired_t.groupby("task", sort=True):
            by_task[str(tname)] = float(
                grp.groupby("dataset", sort=True)["log_ratio"].mean().mean()
            )

    return {
        "verdict": verdict,
        "reason": reason,
        **counts,
        "by_bag_fraction": by_bf,
        "by_model_mean_log_ratio": by_model,
        "by_task_mean_log_ratio": by_task,
        "coverage": cov_summary,
    }


def format_report(summary: dict[str, Any]) -> str:
    """Formats a summary dict as a concise plain-text report."""
    lines = [
        f"verdict: {summary['verdict']}",
        f"reason: {summary['reason']}",
        (
            f"slots: {summary['n_ok']}/{summary['n_active_expected']} ok"
            f" (expected {summary['n_expected']}),"
            f" {summary['n_missing']} missing, {summary['n_failed']} failed,"
            f" {summary['n_oom_excluded_slots']} oom_excluded"
        ),
    ]
    if summary.get("excluded_oom_cases"):
        lines.append(f"oom_excluded_cases ({summary['n_oom_excluded_cases']}):")
        for case in summary["excluded_oom_cases"]:
            lines.append(f"  {case}")
    if summary["verdict"] == "undecided":
        return "\n".join(lines)
    for bf, st in summary["by_bag_fraction"].items():
        lines.append(
            f"bag_fraction={bf}: n_ds={int(st['n_datasets'])}"
            f" lr={st['mean_log_ratio']:+.4f}"
            f" gain={100.0 * st['rel_gain']:+.2f}%"
            f" bonf=[{st['bonf_ci_lo']:+.4f}, {st['bonf_ci_hi']:+.4f}]"
            f" uncorr=[{st['uncorr_ci_lo']:+.4f}, {st['uncorr_ci_hi']:+.4f}]"
        )
    lines.append(f"by_model: {summary['by_model_mean_log_ratio']}")
    lines.append(f"by_task: {summary['by_task_mean_log_ratio']}")
    lines.append(f"coverage: {summary['coverage']}")
    return "\n".join(lines)
