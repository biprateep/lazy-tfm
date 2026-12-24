# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Decision-rule summary for the #574 fresh query corruption study."""

from __future__ import annotations

import math
from typing import Any

import _common
import numpy as np
import pandas as pd

BASELINE_ARM = "design_fresh"
CORRUPT_ARM = "design_fresh_corrupted"
REMOVAL_RATES: tuple[float, ...] = (0.0, 0.25, 0.50)
MIN_REMOVED_GAIN = 0.01  # >= 1% mean CRPS gain with items removed.
MAX_COMPLETE_WORSE = 0.005  # <= 0.5% worse on complete rows.
KEY_COLS: tuple[str, ...] = (
    "dataset",
    "fold",
    "context_size",
    "backend",
    "seed",
    "refit",
    "arm",
    "removal_rate",
)
OOM_GROUP_COLS: tuple[str, ...] = (
    "dataset",
    "fold",
    "context_size",
    "backend",
    "seed",
    "refit",
)


def _paired_rate_stats(
    ok_df: pd.DataFrame,
    rates: tuple[float, ...],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Computes per-dataset paired log CRPS ratio for a removal rate slice."""
    sub = ok_df[
        ok_df["removal_rate"].round(4).isin([round(r, 4) for r in rates])
    ]
    pair_keys = [
        "dataset",
        "fold",
        "context_size",
        "backend",
        "seed",
        "refit",
        "removal_rate",
    ]
    left = sub[sub["arm"] == BASELINE_ARM][[*pair_keys, "crps"]].rename(
        columns={"crps": "crps_clean"}
    )
    right = sub[sub["arm"] == CORRUPT_ARM][[*pair_keys, "crps"]].rename(
        columns={"crps": "crps_corrupt"}
    )
    merged = left.merge(right, on=pair_keys, how="inner")
    if merged.empty:
        return {
            "n_tables": 0,
            "mean_log_ratio": math.nan,
            "geom_ratio": math.nan,
            "rel_gain": math.nan,
            "rel_worse": math.nan,
            "ci_lo": math.nan,
            "ci_hi": math.nan,
            "by_table": {},
        }
    c_clean = merged["crps_clean"].to_numpy(dtype=np.float64)
    c_corr = merged["crps_corrupt"].to_numpy(dtype=np.float64)
    if not (
        np.all(np.isfinite(c_clean))
        and np.all(np.isfinite(c_corr))
        and np.all(c_clean > 0.0)
        and np.all(c_corr > 0.0)
    ):
        return {
            "n_tables": 0,
            "mean_log_ratio": math.nan,
            "geom_ratio": math.nan,
            "rel_gain": math.nan,
            "rel_worse": math.nan,
            "ci_lo": math.nan,
            "ci_hi": math.nan,
            "by_table": {},
        }
    merged = merged.assign(lr=np.log(c_corr / c_clean))
    grouped = merged.groupby("dataset", sort=True)["lr"].mean()
    vals = grouped.to_numpy(dtype=np.float64)
    mean_lr = float(np.mean(vals))
    geom_ratio = math.exp(mean_lr)
    ci_lo, ci_hi = _common.paired_bootstrap_ci(vals, n_boot=n_boot, seed=seed)
    by_table = {
        str(k): {
            "mean_log_ratio": float(v),
            "rel_gain": float(1.0 - math.exp(float(v))),
        }
        for k, v in grouped.items()
    }
    return {
        "n_tables": int(vals.size),
        "mean_log_ratio": mean_lr,
        "geom_ratio": geom_ratio,
        "rel_gain": float(1.0 - geom_ratio),
        "rel_worse": float(geom_ratio - 1.0),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "by_table": by_table,
    }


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
    per_fit = (
        fb_df.groupby([*OOM_GROUP_COLS, "arm"], sort=True)["is_fb"]
        .any()
        .reset_index()
    )
    left = per_fit[per_fit["arm"] == BASELINE_ARM].rename(
        columns={"is_fb": "fb_base"}
    )
    right = per_fit[per_fit["arm"] == CORRUPT_ARM].rename(
        columns={"is_fb": "fb_corr"}
    )
    matched = left[[*OOM_GROUP_COLS, "fb_base"]].merge(
        right[[*OOM_GROUP_COLS, "fb_corr"]],
        on=list(OOM_GROUP_COLS),
        how="inner",
    )
    if matched.empty:
        return {
            "n_matched_refits": 0,
            "both_fallback": 0,
            "one_fallback": 0,
            "baseline_only_fallback": 0,
            "corrupt_only_fallback": 0,
            "no_fallback": 0,
        }
    fb_b = matched["fb_base"].to_numpy(dtype=bool)
    fb_c = matched["fb_corr"].to_numpy(dtype=bool)
    both = int(np.sum(fb_b & fb_c))
    b_only = int(np.sum(fb_b & ~fb_c))
    c_only = int(np.sum(~fb_b & fb_c))
    none = int(np.sum(~fb_b & ~fb_c))
    return {
        "n_matched_refits": int(len(matched)),
        "both_fallback": both,
        "one_fallback": b_only + c_only,
        "baseline_only_fallback": b_only,
        "corrupt_only_fallback": c_only,
        "no_fallback": none,
    }


def _summarize_attributions(
    attributions_df: pd.DataFrame | None,
) -> dict[str, Any] | None:
    if attributions_df is None or attributions_df.empty:
        return None
    out: dict[str, Any] = {"n_pairs": int(len(attributions_df))}
    for col in (
        "mean_item_importance_clean",
        "mean_item_importance_corrupt",
        "mean_table_importance_clean",
        "mean_table_importance_corrupt",
        "item_share_clean",
        "item_share_corrupt",
        "spearman_rank_corr",
        "removal_mean_item_delta_clean",
        "removal_mean_item_delta_corrupt",
        "removal_mean_table_delta_clean",
        "removal_mean_table_delta_corrupt",
        "removal_item_share_clean",
        "removal_item_share_corrupt",
        "removal_spearman_rank_corr",
        "removal_vs_perm_spearman_clean",
        "removal_vs_perm_spearman_corrupt",
    ):
        if col in attributions_df.columns:
            vals = pd.to_numeric(attributions_df[col], errors="coerce")
            out[col] = float(vals.mean()) if vals.notna().any() else math.nan
    return out


def summarize_results(
    df: pd.DataFrame,
    *,
    expected_slots: set[tuple[Any, ...]],
    attributions_df: pd.DataFrame | None = None,
    n_boot: int = 10_000,
    seed: int = 574,
) -> dict[str, Any]:
    """Applies #574's decision rule to a corruption study results table.

    Keeps the last row per slot so ``--resume`` retries supersede earlier
    failures. Excludes both arms of any OOM refit and lists excluded cases
    explicitly. Returns ``verdict="undecided"`` if any non-OOM slot is missing
    or failed.
    """
    classified = _common.classify_slots(
        df,
        key_cols=KEY_COLS,
        expected_slots=expected_slots,
        oom_group_cols=OOM_GROUP_COLS,
        round_cols={"removal_rate": 4},
    )
    counts: dict[str, Any] = {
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
    complete_s = _paired_rate_stats(ok_df, (0.0,), n_boot=n_boot, seed=seed)
    rem_25 = _paired_rate_stats(ok_df, (0.25,), n_boot=n_boot, seed=seed + 1)
    rem_50 = _paired_rate_stats(ok_df, (0.50,), n_boot=n_boot, seed=seed + 2)
    rem_comb = _paired_rate_stats(
        ok_df, (0.25, 0.50), n_boot=n_boot, seed=seed + 3
    )
    if (
        complete_s["n_tables"] == 0
        or rem_comb["n_tables"] == 0
        or not math.isfinite(complete_s["mean_log_ratio"])
        or not math.isfinite(rem_comb["mean_log_ratio"])
    ):
        return {
            "verdict": "undecided",
            "reason": "no matched clean/corrupted pairs for required slices",
            **counts,
        }
    exp_tables = {str(s[0]) for s in expected_slots}
    surv_tables = set(complete_s["by_table"]) & set(rem_comb["by_table"])
    cov_ok, cov_msg = _common.check_surviving_tables(
        exp_tables, surv_tables, label="tables"
    )
    if not cov_ok:
        return {
            "verdict": "undecided",
            "reason": str(cov_msg),
            **counts,
        }

    gain_ok = (
        rem_comb["rel_gain"] >= MIN_REMOVED_GAIN and rem_comb["ci_hi"] < 0.0
    )
    complete_ok = complete_s["rel_worse"] <= MAX_COMPLETE_WORSE
    if gain_ok and complete_ok:
        verdict = "proceed_574_1"
        reason = (
            f"removed CRPS gain {100.0 * rem_comb['rel_gain']:.2f}% >= 1.00% "
            f"(CI high {rem_comb['ci_hi']:.4f} < 0) and complete rows "
            f"{100.0 * complete_s['rel_worse']:+.2f}% <= +0.50%"
        )
    else:
        verdict = "stop_no_gain"
        reason = (
            f"removed CRPS gain {100.0 * rem_comb['rel_gain']:+.2f}% "
            f"(CI [{rem_comb['ci_lo']:+.4f}, {rem_comb['ci_hi']:+.4f}]), "
            f"complete change {100.0 * complete_s['rel_worse']:+.2f}%"
        )

    return {
        "verdict": verdict,
        "reason": reason,
        **counts,
        "complete": complete_s,
        "removed_25": rem_25,
        "removed_50": rem_50,
        "removed_combined": rem_comb,
        "fallback_refits": _fallback_refit_counts(ok_df),
        "attribution_summary": _summarize_attributions(attributions_df),
    }


def format_report(summary: dict[str, Any]) -> str:
    """Formats a #574 summary dict as a concise plain-text report."""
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
    fr = summary["fallback_refits"]
    lines.append(
        f"fallback_refits (n={fr['n_matched_refits']}):"
        f" both={fr['both_fallback']},"
        f" one={fr['one_fallback']}"
        f" (baseline_only={fr['baseline_only_fallback']},"
        f" corrupt_only={fr['corrupt_only_fallback']}),"
        f" none={fr['no_fallback']}"
    )
    for label in ("complete", "removed_25", "removed_50", "removed_combined"):
        st = summary[label]
        lines.append(
            f"{label}: n_tables={st['n_tables']}"
            f" lr={st['mean_log_ratio']:+.4f}"
            f" [{st['ci_lo']:+.4f}, {st['ci_hi']:+.4f}]"
            f" gain={100.0 * st['rel_gain']:+.2f}%"
        )
    lines.append("per_table (removed_combined):")
    for table, tst in summary["removed_combined"]["by_table"].items():
        lines.append(
            f"  {table}: lr={tst['mean_log_ratio']:+.4f}"
            f" gain={100.0 * tst['rel_gain']:+.2f}%"
        )
    if summary.get("attribution_summary") is not None:
        lines.append(f"attributions: {summary['attribution_summary']}")
    return "\n".join(lines)
