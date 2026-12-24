# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Decision-rule summary for the #569 support-gradient study."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import _common
import numpy as np
import pandas as pd

TABLES: tuple[str, ...] = ("rotten_tomatoes", "amazon_bestseller")
ARMS: tuple[str, ...] = ("queries_only", "queries_and_support")
MIN_CRPS_GAIN = 0.01  # At least 1% mean CRPS improvement.
MIN_PAIRS_IMPROVED = 5  # At least 5 of 6 (dataset, seed) pairs improve.
REQUIRED_PAIRS = 6
KEY_COLS: tuple[str, ...] = (
    "dataset",
    "fold",
    "context_size",
    "support_size",
    "seed",
    "refit",
    "arm",
)
OOM_GROUP_COLS: tuple[str, ...] = (
    "dataset",
    "fold",
    "context_size",
    "support_size",
    "seed",
    "refit",
)


def _is_fallback_series(df: pd.DataFrame) -> pd.Series:
    """Returns a boolean Series flagging rows that fell back to default."""
    flag = pd.Series(False, index=df.index, dtype=bool)
    if "kept" in df.columns:
        flag = flag | (df["kept"].astype(str) == "default")
    if "used_fallback" in df.columns:
        fb = pd.to_numeric(df["used_fallback"], errors="coerce")
        flag = flag | (fb == 1.0)
    return flag


def _fallback_refit_counts(ok_df: pd.DataFrame) -> dict[str, int]:
    """Counts matched refits where both, one, or neither arm fell back."""
    fb_df = ok_df[list(OOM_GROUP_COLS)].copy()
    fb_df["arm"] = ok_df["arm"].astype(str)
    fb_df["is_fb"] = _is_fallback_series(ok_df)
    left = fb_df[fb_df["arm"] == "queries_only"].rename(
        columns={"is_fb": "fb_q"}
    )
    right = fb_df[fb_df["arm"] == "queries_and_support"].rename(
        columns={"is_fb": "fb_f"}
    )
    matched = left[[*OOM_GROUP_COLS, "fb_q"]].merge(
        right[[*OOM_GROUP_COLS, "fb_f"]],
        on=list(OOM_GROUP_COLS),
        how="inner",
    )
    if matched.empty:
        return {
            "n_matched_refits": 0,
            "both_fallback": 0,
            "one_fallback": 0,
            "queries_only_fallback": 0,
            "full_only_fallback": 0,
            "no_fallback": 0,
        }
    fb_q = matched["fb_q"].to_numpy(dtype=bool)
    fb_f = matched["fb_f"].to_numpy(dtype=bool)
    both = int(np.sum(fb_q & fb_f))
    q_only = int(np.sum(fb_q & ~fb_f))
    f_only = int(np.sum(~fb_q & fb_f))
    none = int(np.sum(~fb_q & ~fb_f))
    return {
        "n_matched_refits": int(len(matched)),
        "both_fallback": both,
        "one_fallback": q_only + f_only,
        "queries_only_fallback": q_only,
        "full_only_fallback": f_only,
        "no_fallback": none,
    }


def _extract_support_size(df: pd.DataFrame) -> int | None:
    if df.empty or "support_size" not in df.columns:
        return None
    vals = pd.to_numeric(df["support_size"], errors="coerce").dropna()
    if vals.empty:
        return None
    return int(vals.iloc[0])


def summarize_results(
    df: pd.DataFrame,
    *,
    expected_slots: set[tuple[Any, ...]],
    tables: Sequence[str] = TABLES,
    n_boot: int = 10_000,
    seed: int = 569,
) -> dict[str, Any]:
    """Applies #569's decision rule to a support-gradient results table.

    Keeps the last row per slot so ``--resume`` retries supersede earlier
    failures. Excludes both arms of any refit that hits OOM and lists excluded
    cases explicitly. Returns ``verdict="undecided"`` if any non-OOM slot is
    missing or failed, or if fewer than ``REQUIRED_PAIRS`` pairs remain.
    """
    classified = _common.classify_slots(
        df,
        key_cols=KEY_COLS,
        expected_slots=expected_slots,
        oom_group_cols=OOM_GROUP_COLS,
    )
    support_size = _extract_support_size(df)
    counts: dict[str, Any] = {
        "support_size": support_size,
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
        }

    ok_df = classified["ok_df"]
    if ok_df.empty:
        return {
            "verdict": "undecided",
            "reason": "no completed rows remain after OOM exclusions",
            **counts,
        }
    bad_scores = _common.find_invalid_scores(
        ok_df, score_col="crps", key_cols=KEY_COLS
    )
    if bad_scores:
        return {
            "verdict": "undecided",
            "reason": (
                f"{len(bad_scores)} ok row(s) with non-finite or non-positive"
                f" crps (first: {bad_scores[0]})"
            ),
            "invalid_score_rows": bad_scores,
            **counts,
        }

    agg = (
        ok_df.groupby(["dataset", "seed", "arm"], sort=True)[
            ["crps", "cde_loss"]
        ]
        .mean()
        .reset_index()
    )
    left = agg[agg["arm"] == "queries_only"].rename(
        columns={"crps": "crps_queries", "cde_loss": "cde_queries"}
    )
    right = agg[agg["arm"] == "queries_and_support"].rename(
        columns={"crps": "crps_full", "cde_loss": "cde_full"}
    )
    paired = left[["dataset", "seed", "crps_queries", "cde_queries"]].merge(
        right[["dataset", "seed", "crps_full", "cde_full"]],
        on=["dataset", "seed"],
        how="inner",
    )
    present_tables = set(paired["dataset"].astype(str).tolist())
    missing_tables = [t for t in tables if t not in present_tables]
    if paired.empty or len(paired) < REQUIRED_PAIRS or missing_tables:
        return {
            "verdict": "undecided",
            "reason": (
                f"insufficient paired results: {len(paired)}/{REQUIRED_PAIRS}"
                f" pairs, missing tables={missing_tables}"
            ),
            **counts,
        }

    crps_q = paired["crps_queries"].to_numpy(dtype=np.float64)
    crps_f = paired["crps_full"].to_numpy(dtype=np.float64)
    cde_q = paired["cde_queries"].to_numpy(dtype=np.float64)
    cde_f = paired["cde_full"].to_numpy(dtype=np.float64)
    if not (
        np.all(np.isfinite(crps_q))
        and np.all(np.isfinite(crps_f))
        and np.all(crps_q > 0.0)
        and np.all(crps_f > 0.0)
    ):
        return {
            "verdict": "undecided",
            "reason": "non-finite or non-positive paired CRPS values",
            **counts,
        }

    log_ratios = np.log(crps_f / crps_q)
    cde_diffs = cde_f - cde_q
    improved_flags = log_ratios < 0.0
    n_pairs = int(len(paired))
    n_pairs_improved = int(np.sum(improved_flags))
    mean_lr = float(np.mean(log_ratios))
    geom_ratio = math.exp(mean_lr)
    rel_gain = 1.0 - geom_ratio
    ci_lo, ci_hi = _common.paired_bootstrap_ci(
        log_ratios, n_boot=n_boot, seed=seed
    )
    mean_cde_diff = float(np.mean(cde_diffs))

    pair_rows: list[dict[str, Any]] = []
    for ds, sd, cq, cf, lr, cd, imp in zip(
        paired["dataset"].tolist(),
        paired["seed"].tolist(),
        crps_q.tolist(),
        crps_f.tolist(),
        log_ratios.tolist(),
        cde_diffs.tolist(),
        improved_flags.tolist(),
        strict=True,
    ):
        pair_rows.append(
            {
                "dataset": str(ds),
                "seed": int(sd),
                "crps_queries": float(cq),
                "crps_full": float(cf),
                "crps_log_ratio": float(lr),
                "crps_rel_gain": float(1.0 - math.exp(float(lr))),
                "cde_diff": float(cd),
                "improved": bool(imp),
            }
        )

    per_table: dict[str, dict[str, Any]] = {}
    for table in tables:
        mask = paired["dataset"].astype(str) == table
        t_lr = log_ratios[mask.to_numpy()]
        t_cq = crps_q[mask.to_numpy()]
        t_cf = crps_f[mask.to_numpy()]
        t_dq = cde_q[mask.to_numpy()]
        t_df = cde_f[mask.to_numpy()]
        t_mean_lr = float(np.mean(t_lr))
        per_table[str(table)] = {
            "n_seeds": int(t_lr.size),
            "mean_crps_queries": float(np.mean(t_cq)),
            "mean_crps_full": float(np.mean(t_cf)),
            "mean_crps_log_ratio": t_mean_lr,
            "crps_rel_gain": float(1.0 - math.exp(t_mean_lr)),
            "mean_cde_queries": float(np.mean(t_dq)),
            "mean_cde_full": float(np.mean(t_df)),
            "mean_cde_diff": float(np.mean(t_df - t_dq)),
            "improved": bool(t_mean_lr < 0.0),
        }

    by_arm: dict[str, dict[str, float]] = {}
    for arm in ARMS:
        sub = ok_df[ok_df["arm"] == arm]
        if sub.empty:
            continue
        if "used_fallback" in sub.columns:
            fb_vals = np.asarray(
                pd.to_numeric(sub["used_fallback"], errors="coerce"),
                dtype=np.float64,
            )
            fb_rate = (
                float(np.nanmean(fb_vals))
                if bool(np.isfinite(fb_vals).any())
                else math.nan
            )
        else:
            fb_rate = math.nan
        if "best_val_loss" in sub.columns:
            val_losses = np.asarray(
                pd.to_numeric(sub["best_val_loss"], errors="coerce"),
                dtype=np.float64,
            )
            mean_val_loss = (
                float(np.nanmean(val_losses))
                if bool(np.isfinite(val_losses).any())
                else math.nan
            )
        else:
            mean_val_loss = math.nan
        by_arm[arm] = {
            "n_rows": float(len(sub)),
            "mean_fit_seconds": float(sub["fit_seconds"].mean()),
            "mean_best_val_loss": mean_val_loss,
            "max_peak_gpu_mib": float(sub["peak_gpu_mib"].max()),
            "max_peak_rss_mib": float(sub["peak_rss_mib"].max()),
            "fallback_rate": fb_rate,
        }

    fallback_refits = _fallback_refit_counts(ok_df)
    both_improved = all(per_table[t]["improved"] for t in tables)
    if (
        rel_gain >= MIN_CRPS_GAIN
        and n_pairs_improved >= MIN_PAIRS_IMPROVED
        and both_improved
    ):
        verdict = "write_design_task"
        reason = (
            f"mean CRPS gain {100.0 * rel_gain:.2f}% >= 1.00%, "
            f"{n_pairs_improved}/{n_pairs} pairs improved (>= 5), "
            "and both tables improved on average"
        )
    else:
        verdict = "close_no_gain"
        reason = (
            f"mean CRPS gain {100.0 * rel_gain:+.2f}%, "
            f"{n_pairs_improved}/{n_pairs} pairs improved, "
            f"both_tables_improved={both_improved}"
        )

    return {
        "verdict": verdict,
        "reason": reason,
        **counts,
        "mean_crps_log_ratio": mean_lr,
        "crps_geom_ratio": geom_ratio,
        "crps_rel_gain": rel_gain,
        "ci_log_lo": ci_lo,
        "ci_log_hi": ci_hi,
        "mean_cde_diff": mean_cde_diff,
        "n_pairs": n_pairs,
        "n_pairs_improved": n_pairs_improved,
        "per_table": per_table,
        "by_arm": by_arm,
        "fallback_refits": fallback_refits,
        "pairs": pair_rows,
    }


def format_report(summary: dict[str, Any]) -> str:
    """Formats a #569 summary dict as a concise plain-text report."""
    lines = [
        f"verdict: {summary['verdict']}",
        f"reason: {summary['reason']}",
        f"support_size: {summary['support_size']}",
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
    lines.append(
        f"overall CRPS: lr={summary['mean_crps_log_ratio']:+.4f}"
        f" [{summary['ci_log_lo']:+.4f}, {summary['ci_log_hi']:+.4f}],"
        f" gain={100.0 * summary['crps_rel_gain']:+.2f}%"
    )
    lines.append(
        f"overall CDE diff (full - queries): {summary['mean_cde_diff']:+.4f}"
    )
    lines.append(
        f"pairs_improved: {summary['n_pairs_improved']}/{summary['n_pairs']}"
    )
    fr = summary["fallback_refits"]
    lines.append(
        f"fallback_refits (n={fr['n_matched_refits']}):"
        f" both={fr['both_fallback']},"
        f" one={fr['one_fallback']}"
        f" (queries_only={fr['queries_only_fallback']},"
        f" full_only={fr['full_only_fallback']}),"
        f" none={fr['no_fallback']}"
    )
    lines.append("per_table:")
    for table, st in summary["per_table"].items():
        lines.append(
            f"  {table}: n={st['n_seeds']}"
            f" crps_q={st['mean_crps_queries']:.4f}"
            f" crps_f={st['mean_crps_full']:.4f}"
            f" gain={100.0 * st['crps_rel_gain']:+.2f}%"
            f" cde_diff={st['mean_cde_diff']:+.4f}"
            f" improved={st['improved']}"
        )
    lines.append("pairs:")
    for row in summary["pairs"]:
        lines.append(
            f"  {row['dataset']} seed={row['seed']}:"
            f" crps_q={row['crps_queries']:.4f}"
            f" crps_f={row['crps_full']:.4f}"
            f" gain={100.0 * row['crps_rel_gain']:+.2f}%"
            f" cde_diff={row['cde_diff']:+.4f}"
            f" improved={row['improved']}"
        )
    lines.append("by_arm:")
    for arm, st in summary["by_arm"].items():
        lines.append(
            f"  {arm}: fit_s={st['mean_fit_seconds']:.2f}"
            f" best_val_loss={st['mean_best_val_loss']:.4f}"
            f" gpu_mib={st['max_peak_gpu_mib']:.1f}"
            f" rss_mib={st['max_peak_rss_mib']:.1f}"
            f" fallback_rate={st['fallback_rate']:.3f}"
        )
    return "\n".join(lines)
