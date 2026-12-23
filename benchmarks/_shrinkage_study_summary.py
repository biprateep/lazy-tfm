# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Decision-rule summary for the #751 ensemble-weight shrinkage study."""

from __future__ import annotations

import math
from typing import Any

import _common
import numpy as np
import pandas as pd

TIE_MARGIN = 0.001  # 0.1% mean log-ratio margin favoring fixed over automatic.
SMALL_VAL_GAIN = 0.005  # 0.5% improvement over free at n_val = 50.
SMALL_VAL_SIZE = 50


def _dataset_log_ratios(
    df: pd.DataFrame,
    cand: str,
    ref: str,
    *,
    n_val: int | None = None,
) -> tuple[np.ndarray[Any, Any], list[str]]:
    """Computes one mean ``log(score_cand / score_ref)`` per dataset."""
    sub = df if n_val is None else df[df["n_val"] == n_val]
    keys = ["dataset", "fold", "member_set", "n_val"]
    left = sub[sub["candidate"] == cand][[*keys, "score"]].rename(
        columns={"score": "s_cand"}
    )
    right = sub[sub["candidate"] == ref][[*keys, "score"]].rename(
        columns={"score": "s_ref"}
    )
    merged = left.merge(right, on=keys, how="inner")
    if merged.empty:
        return np.array([], dtype=np.float64), []
    s_cand = merged["s_cand"].to_numpy(dtype=np.float64)
    s_ref = merged["s_ref"].to_numpy(dtype=np.float64)
    merged = merged.assign(lr=np.log(s_cand / s_ref))
    grouped = merged.groupby("dataset", sort=True)["lr"].mean()
    return grouped.to_numpy(dtype=np.float64), list(grouped.index)


def _stats(
    values: np.ndarray[Any, Any], *, n_boot: int, seed: int
) -> dict[str, float]:
    """Mean log ratio, percent gain, and 95% paired bootstrap CI."""
    if values.size == 0 or not np.all(np.isfinite(values)):
        return {
            "n_datasets": float(values.size),
            "mean_log_ratio": float("nan"),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
            "rel_gain": float("nan"),
        }
    mean_lr = float(values.mean())
    lo, hi = _common.paired_bootstrap_ci(values, n_boot=n_boot, seed=seed)
    return {
        "n_datasets": float(values.size),
        "mean_log_ratio": mean_lr,
        "ci_lo": lo,
        "ci_hi": hi,
        "rel_gain": 1.0 - math.exp(mean_lr),
    }


def _breakdown(df: pd.DataFrame, group_col: str) -> list[dict[str, Any]]:
    """Reports score, weights, runtime, and peak memory grouped by a column."""
    rows: list[dict[str, Any]] = []
    for key, grp in df.groupby(group_col, sort=True):
        rows.append(
            {
                group_col: key,
                "n_rows": int(len(grp)),
                "mean_score": float(grp["score"].mean()),
                "mean_log_ratio_vs_equal": float(grp["log_ratio"].mean()),
                "mean_max_weight": float(grp["max_weight"].mean()),
                "mean_eff_n_members": float(grp["eff_n_members"].mean()),
                "mean_forecast_seconds": float(grp["forecast_seconds"].mean()),
                "mean_opt_seconds": float(grp["opt_seconds"].mean()),
                "max_peak_rss_mb": float(grp["peak_rss_mb"].max()),
                "max_peak_vram_mb": float(grp["peak_vram_mb"].max()),
            }
        )
    return rows


def summarize_results(
    df: pd.DataFrame,
    *,
    expected_slots: set[tuple[str, int, str, int, str]],
    fixed_candidates: tuple[str, ...],
    n_boot: int = 10_000,
    seed: int = 751,
) -> dict[str, Any]:
    """Applies #751 Rules 1-4 to a study results table.

    Returns ``verdict="undecided"`` whenever any expected slot is missing or
    did not finish with ``status == "ok"``.
    """
    failed_df = (
        df[df["status"] != "ok"] if "status" in df.columns else df.iloc[0:0]
    )
    ok_df = df[df["status"] == "ok"] if "status" in df.columns else df
    present_ok = {
        (str(d), int(f), str(ms), int(nv), str(c))
        for d, f, ms, nv, c in zip(
            ok_df["dataset"].tolist(),
            ok_df["fold"].tolist(),
            ok_df["member_set"].tolist(),
            ok_df["n_val"].tolist(),
            ok_df["candidate"].tolist(),
            strict=True,
        )
    }
    missing = expected_slots - present_ok
    if missing or len(failed_df) > 0:
        return {
            "verdict": "undecided",
            "reason": (
                f"incomplete results: {len(missing)} missing slots,"
                f" {len(failed_df)} failed rows"
            ),
            "n_expected": len(expected_slots),
            "n_ok": len(present_ok),
            "n_missing": len(missing),
            "n_failed": int(len(failed_df)),
            "selected_fixed": None,
            "rule1_winner": None,
            "guide_note_equal_unbeaten": False,
        }

    sel_df = ok_df[ok_df["half"] == "selection"]
    conf_df = ok_df[ok_df["half"] == "confirmation"]
    if sel_df.empty or conf_df.empty:
        return {
            "verdict": "undecided",
            "reason": "selection or confirmation half has no rows",
            "n_expected": len(expected_slots),
            "n_ok": len(present_ok),
            "n_missing": len(missing),
            "n_failed": 0,
            "selected_fixed": None,
            "rule1_winner": None,
            "guide_note_equal_unbeaten": False,
        }

    # Rule 1: selection half picks best fixed lambda, then fixed vs automatic.
    fixed_scores: dict[str, dict[str, float]] = {}
    for idx, cand in enumerate(fixed_candidates):
        vals, _ = _dataset_log_ratios(sel_df, cand, "equal")
        fixed_scores[cand] = _stats(vals, n_boot=n_boot, seed=seed + idx)
    best_fixed = min(
        fixed_candidates,
        key=lambda c: fixed_scores[c]["mean_log_ratio"],
    )
    auto_sel_vals, _ = _dataset_log_ratios(sel_df, "automatic", "equal")
    auto_sel = _stats(auto_sel_vals, n_boot=n_boot, seed=seed + 101)
    fix_sel = fixed_scores[best_fixed]
    # Favor fixed if difference is below 0.1%.
    if fix_sel["mean_log_ratio"] - auto_sel["mean_log_ratio"] < TIE_MARGIN:
        rule1_winner = best_fixed
        winner_kind = "fixed"
    else:
        rule1_winner = "automatic"
        winner_kind = "automatic"

    # Rule 2 & 3: confirmation half compares winner vs free overall & at n=50.
    win_vs_free_all, _ = _dataset_log_ratios(conf_df, rule1_winner, "free")
    win_vs_free_50, _ = _dataset_log_ratios(
        conf_df, rule1_winner, "free", n_val=SMALL_VAL_SIZE
    )
    s_all = _stats(win_vs_free_all, n_boot=n_boot, seed=seed + 201)
    s_50 = _stats(win_vs_free_50, n_boot=n_boot, seed=seed + 202)
    beats_overall = s_all["ci_hi"] < 0.0
    ties_overall = s_all["ci_lo"] <= 0.0 <= s_all["ci_hi"]
    beats_50 = (
        not math.isnan(s_50["rel_gain"]) and s_50["rel_gain"] >= SMALL_VAL_GAIN
    )
    if beats_overall or (ties_overall and beats_50):
        verdict = f"default_{winner_kind}"
        reason = (
            f"{rule1_winner} beats free overall (CI high {s_all['ci_hi']:.4f})"
            if beats_overall
            else (
                f"{rule1_winner} ties free overall and gains"
                f" {100.0 * s_50['rel_gain']:.2f}% at n_val={SMALL_VAL_SIZE}"
            )
        )
    else:
        verdict = "default_free"
        reason = (
            f"{rule1_winner} did not beat free overall or by >= 0.5% at"
            f" n_val={SMALL_VAL_SIZE}"
        )

    # Rule 4: check whether any learned candidate beats equal on confirmation.
    vs_equal: dict[str, dict[str, float]] = {}
    for offset, cand in enumerate(("free", best_fixed, "automatic")):
        vals, _ = _dataset_log_ratios(conf_df, cand, "equal")
        vs_equal[cand] = _stats(vals, n_boot=n_boot, seed=seed + 301 + offset)
    guide_note_equal_unbeaten = all(
        stat["ci_hi"] >= 0.0 for stat in vs_equal.values()
    )

    return {
        "verdict": verdict,
        "reason": reason,
        "n_expected": len(expected_slots),
        "n_ok": len(present_ok),
        "n_missing": 0,
        "n_failed": 0,
        "selected_fixed": best_fixed,
        "rule1_winner": rule1_winner,
        "selection_fixed": fix_sel,
        "selection_automatic": auto_sel,
        "confirmation_winner_vs_free": s_all,
        "confirmation_winner_vs_free_50": s_50,
        "confirmation_vs_equal": vs_equal,
        "guide_note_equal_unbeaten": guide_note_equal_unbeaten,
        "by_n_val": _breakdown(conf_df, "n_val"),
        "by_suite": _breakdown(conf_df, "suite"),
        "by_member_set": _breakdown(conf_df, "member_set"),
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
    lines.append(
        f"rule1: fixed={summary['selected_fixed']}"
        f" (lr={summary['selection_fixed']['mean_log_ratio']:+.4f}),"
        f" automatic"
        f" (lr={summary['selection_automatic']['mean_log_ratio']:+.4f})"
        f" -> {summary['rule1_winner']}"
    )
    sa = summary["confirmation_winner_vs_free"]
    s50 = summary["confirmation_winner_vs_free_50"]
    lines.append(
        f"confirmation vs free: overall lr={sa['mean_log_ratio']:+.4f}"
        f" [{sa['ci_lo']:+.4f}, {sa['ci_hi']:+.4f}],"
        f" n_val=50 gain={100.0 * s50['rel_gain']:+.2f}%"
    )
    for cand, st in summary["confirmation_vs_equal"].items():
        lines.append(
            f"confirmation {cand} vs equal: lr={st['mean_log_ratio']:+.4f}"
            f" [{st['ci_lo']:+.4f}, {st['ci_hi']:+.4f}]"
        )
    if summary["guide_note_equal_unbeaten"]:
        lines.append(
            "rule4: no learned candidate beat equal on confirmation;"
            " document this beside the option in the guide"
        )
    for key in ("by_n_val", "by_suite", "by_member_set"):
        lines.append(f"{key}:")
        for row in summary[key]:
            lines.append(f"  {row}")
    return "\n".join(lines)
