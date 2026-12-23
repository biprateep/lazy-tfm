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


def _paired_log_ratios(
    df: pd.DataFrame, *, group_col: str = "dataset"
) -> pd.DataFrame:
    """Pairs coordinated vs independent rows on matched slots."""
    keys = [group_col, "dataset", "fold", "model", "bag_fraction", "seed"]
    if group_col == "dataset":
        keys = keys[1:]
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

    Returns ``verdict="undecided"`` whenever any expected slot is missing or
    did not finish with ``status == "ok"``.
    """
    failed_df = (
        df[df["status"] != "ok"] if "status" in df.columns else df.iloc[0:0]
    )
    ok_df = df[df["status"] == "ok"] if "status" in df.columns else df
    present_ok = {
        (str(d), int(f), str(m), round(float(bf), 6), int(s), str(p))
        for d, f, m, bf, s, p in zip(
            ok_df["dataset"].tolist(),
            ok_df["fold"].tolist(),
            ok_df["model"].tolist(),
            ok_df["bag_fraction"].tolist(),
            ok_df["seed"].tolist(),
            ok_df["policy"].tolist(),
            strict=True,
        )
    }
    norm_expected = {
        (d, f, m, round(float(bf), 6), s, p)
        for d, f, m, bf, s, p in expected_slots
    }
    missing = norm_expected - present_ok
    if missing or len(failed_df) > 0:
        return {
            "verdict": "undecided",
            "reason": (
                f"incomplete results: {len(missing)} missing slots,"
                f" {len(failed_df)} failed rows"
            ),
            "n_expected": len(norm_expected),
            "n_ok": len(present_ok),
            "n_missing": len(missing),
            "n_failed": int(len(failed_df)),
            "by_bag_fraction": {},
        }

    paired = _paired_log_ratios(ok_df)
    if paired.empty:
        return {
            "verdict": "undecided",
            "reason": "no matched coordinated/independent pairs",
            "n_expected": len(norm_expected),
            "n_ok": len(present_ok),
            "n_missing": 0,
            "n_failed": 0,
            "by_bag_fraction": {},
        }

    n_tests = len(bag_fractions)
    by_bf: dict[str, dict[str, float]] = {}
    any_win = False
    any_regress = False
    for idx, bf in enumerate(bag_fractions):
        key_bf = round(float(bf), 6)
        sub = paired[paired["bag_fraction"].round(6) == key_bf]
        ds_means = sub.groupby("dataset", sort=True)["log_ratio"].mean()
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

    # Deduplicated sensitivity (shared CTR23/TabArena regression pairs).
    dedup_bf: dict[str, float] = {}
    if "canonical_dataset" in ok_df.columns:
        paired_can = _paired_log_ratios(ok_df, group_col="canonical_dataset")
        for bf in bag_fractions:
            key_bf = round(float(bf), 6)
            sub = paired_can[paired_can["bag_fraction"].round(6) == key_bf]
            if not sub.empty:
                can_means = sub.groupby("canonical_dataset", sort=True)[
                    "log_ratio"
                ].mean()
                dedup_bf[f"{bf:.2f}"] = float(can_means.mean())

    # Coverage summary and per-model / per-task breakdowns.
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
        "n_expected": len(norm_expected),
        "n_ok": len(present_ok),
        "n_missing": 0,
        "n_failed": 0,
        "by_bag_fraction": by_bf,
        "dedup_mean_log_ratio": dedup_bf,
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
            f"slots: {summary['n_ok']}/{summary['n_expected']} ok,"
            f" {summary['n_missing']} missing, {summary['n_failed']} failed"
        ),
    ]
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
    if summary["dedup_mean_log_ratio"]:
        lines.append(f"dedup_sensitivity: {summary['dedup_mean_log_ratio']}")
    lines.append(f"by_model: {summary['by_model_mean_log_ratio']}")
    lines.append(f"by_task: {summary['by_task_mean_log_ratio']}")
    lines.append(f"coverage: {summary['coverage']}")
    return "\n".join(lines)
