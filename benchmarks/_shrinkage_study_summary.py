# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Decision-rule summary for the #751 ensemble-weight shrinkage study."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import _common
import numpy as np
import pandas as pd

TIE_MARGIN = 0.001  # 0.1% mean log-ratio margin favoring fixed over automatic.
SMALL_VAL_GAIN = 0.005  # 0.5% improvement over free at n_val = 50.
SMALL_VAL_SIZE = 50
KEY_COLS: tuple[str, ...] = (
    "dataset",
    "fold",
    "member_set",
    "n_val",
    "pooling",
    "candidate",
)
OOM_GROUP_COLS: tuple[str, ...] = (
    "dataset",
    "fold",
    "member_set",
    "n_val",
    "pooling",
)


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
                "max_peak_rss_mib": float(grp["peak_rss_mib"].max()),
                "max_peak_gpu_mib": float(grp["peak_gpu_mib"].max()),
            }
        )
    return rows


def _evaluate_one_pooling(
    ok_df: pd.DataFrame,
    *,
    fixed_candidates: tuple[str, ...],
    expected_sel_tables: set[str],
    expected_conf_tables: set[str],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Applies #751 Rules 1-4 to rows from a single pooling mode."""
    sel_df = ok_df[ok_df["half"] == "selection"]
    conf_df = ok_df[ok_df["half"] == "confirmation"]
    if sel_df.empty or conf_df.empty:
        return {
            "verdict": "undecided",
            "reason": "selection or confirmation half has no rows",
            "selected_fixed": None,
            "rule1_winner": None,
            "guide_note_equal_unbeaten": False,
        }

    # Rule 1: selection half picks best fixed lambda, then fixed vs automatic.
    fixed_scores: dict[str, dict[str, float]] = {}
    sel_ds_sets: list[set[str]] = []
    for idx, cand in enumerate(fixed_candidates):
        vals, ds_names = _dataset_log_ratios(sel_df, cand, "equal")
        fixed_scores[cand] = _stats(vals, n_boot=n_boot, seed=seed + idx)
        sel_ds_sets.append(set(ds_names))
    auto_sel_vals, auto_ds = _dataset_log_ratios(sel_df, "automatic", "equal")
    auto_sel = _stats(auto_sel_vals, n_boot=n_boot, seed=seed + 101)
    sel_ds_sets.append(set(auto_ds))
    sel_surv = set.intersection(*sel_ds_sets) if sel_ds_sets else set()
    sel_ok, sel_msg = _common.check_surviving_tables(
        expected_sel_tables, sel_surv, label="selection tables"
    )
    if not sel_ok:
        return {
            "verdict": "undecided",
            "reason": str(sel_msg),
            "selected_fixed": None,
            "rule1_winner": None,
            "guide_note_equal_unbeaten": False,
        }
    if any(
        not math.isfinite(st["mean_log_ratio"])
        for st in (*fixed_scores.values(), auto_sel)
    ):
        return {
            "verdict": "undecided",
            "reason": "non-finite selection log ratio",
            "selected_fixed": None,
            "rule1_winner": None,
            "guide_note_equal_unbeaten": False,
        }
    best_fixed = min(
        fixed_candidates,
        key=lambda c: fixed_scores[c]["mean_log_ratio"],
    )
    fix_sel = fixed_scores[best_fixed]
    # Favor fixed if difference is below 0.1%.
    if fix_sel["mean_log_ratio"] - auto_sel["mean_log_ratio"] < TIE_MARGIN:
        rule1_winner = best_fixed
        winner_kind = "fixed"
    else:
        rule1_winner = "automatic"
        winner_kind = "automatic"

    # Rule 2 & 3: confirmation half compares winner vs free overall & at n=50.
    win_vs_free_all, conf_win_ds = _dataset_log_ratios(
        conf_df, rule1_winner, "free"
    )
    win_vs_free_50, _ = _dataset_log_ratios(
        conf_df, rule1_winner, "free", n_val=SMALL_VAL_SIZE
    )
    s_all = _stats(win_vs_free_all, n_boot=n_boot, seed=seed + 201)
    s_50 = _stats(win_vs_free_50, n_boot=n_boot, seed=seed + 202)
    # Rule 4: check whether any learned candidate beats equal on confirmation.
    vs_equal: dict[str, dict[str, float]] = {}
    conf_ds_sets: list[set[str]] = [set(conf_win_ds)]
    for offset, cand in enumerate(("free", best_fixed, "automatic")):
        vals, ds_names = _dataset_log_ratios(conf_df, cand, "equal")
        vs_equal[cand] = _stats(vals, n_boot=n_boot, seed=seed + 301 + offset)
        conf_ds_sets.append(set(ds_names))
    conf_surv = set.intersection(*conf_ds_sets) if conf_ds_sets else set()
    conf_ok, conf_msg = _common.check_surviving_tables(
        expected_conf_tables, conf_surv, label="confirmation tables"
    )
    if not conf_ok:
        return {
            "verdict": "undecided",
            "reason": str(conf_msg),
            "selected_fixed": best_fixed,
            "rule1_winner": rule1_winner,
            "guide_note_equal_unbeaten": False,
        }
    if not (
        math.isfinite(s_all["mean_log_ratio"])
        and math.isfinite(s_all["ci_lo"])
        and math.isfinite(s_all["ci_hi"])
        and math.isfinite(s_50["rel_gain"])
        and all(math.isfinite(st["ci_hi"]) for st in vs_equal.values())
    ):
        return {
            "verdict": "undecided",
            "reason": "non-finite confirmation statistic",
            "selected_fixed": best_fixed,
            "rule1_winner": rule1_winner,
            "guide_note_equal_unbeaten": False,
        }
    beats_overall = s_all["ci_hi"] < 0.0
    ties_overall = s_all["ci_lo"] <= 0.0 <= s_all["ci_hi"]
    beats_50 = s_50["rel_gain"] >= SMALL_VAL_GAIN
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

    guide_note_equal_unbeaten = all(
        stat["ci_hi"] >= 0.0 for stat in vs_equal.values()
    )

    return {
        "verdict": verdict,
        "reason": reason,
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


def summarize_results(
    df: pd.DataFrame,
    *,
    expected_slots: set[tuple[str, int, str, int, str, str]],
    fixed_candidates: tuple[str, ...],
    poolings: Sequence[str] = ("geometric", "linear"),
    n_boot: int = 10_000,
    seed: int = 751,
) -> dict[str, Any]:
    """Applies #751 Rules 1-4 to geometric (primary) and linear pooling.

    Keeps the last row per slot so ``--resume`` retries supersede earlier
    failures. Excludes any ``(dataset, fold, member_set, n_val, pooling)``
    group containing an OOM row and lists every excluded case explicitly.
    Returns ``verdict="undecided"`` if any non-OOM slot is missing or failed.
    """
    classified = _common.classify_slots(
        df,
        key_cols=KEY_COLS,
        expected_slots=expected_slots,
        oom_group_cols=OOM_GROUP_COLS,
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
            "primary_pooling": "geometric",
            "selected_fixed": None,
            "rule1_winner": None,
            "guide_note_equal_unbeaten": False,
        }

    ok_df = classified["ok_df"]
    primary_pooling = "geometric" if "geometric" in poolings else poolings[0]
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
            "primary_pooling": primary_pooling,
            "selected_fixed": None,
            "rule1_winner": None,
            "guide_note_equal_unbeaten": False,
        }
    half_map: dict[str, str] = {}
    if not df.empty and "half" in df.columns:
        for ds_val, half_val in (
            df[["dataset", "half"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        ):
            half_map[str(ds_val)] = str(half_val)
    by_pooling: dict[str, dict[str, Any]] = {}
    for offset, pol in enumerate(poolings):
        pol_str = str(pol)
        pol_exp_tables = {
            str(s[0]) for s in expected_slots if str(s[4]) == pol_str
        }
        exp_sel = {t for t in pol_exp_tables if half_map.get(t) == "selection"}
        exp_conf = {
            t for t in pol_exp_tables if half_map.get(t) == "confirmation"
        }
        sub = ok_df[ok_df["pooling"] == pol]
        by_pooling[pol_str] = _evaluate_one_pooling(
            sub,
            fixed_candidates=fixed_candidates,
            expected_sel_tables=exp_sel,
            expected_conf_tables=exp_conf,
            n_boot=n_boot,
            seed=seed + 1000 * offset,
        )

    primary = by_pooling[primary_pooling]
    result: dict[str, Any] = {
        **primary,
        **counts,
        "primary_pooling": primary_pooling,
        "geometric": by_pooling.get("geometric"),
    }
    if "linear" in by_pooling:
        result["linear"] = by_pooling["linear"]
    return result


def _format_pooling_section(label: str, res: dict[str, Any]) -> list[str]:
    lines = [
        f"[{label}] verdict: {res['verdict']}",
        f"[{label}] reason: {res['reason']}",
    ]
    if res["verdict"] == "undecided":
        return lines
    lines.append(
        f"[{label}] rule1: fixed={res['selected_fixed']}"
        f" (lr={res['selection_fixed']['mean_log_ratio']:+.4f}),"
        f" automatic"
        f" (lr={res['selection_automatic']['mean_log_ratio']:+.4f})"
        f" -> {res['rule1_winner']}"
    )
    sa = res["confirmation_winner_vs_free"]
    s50 = res["confirmation_winner_vs_free_50"]
    lines.append(
        f"[{label}] confirmation vs free:"
        f" overall lr={sa['mean_log_ratio']:+.4f}"
        f" [{sa['ci_lo']:+.4f}, {sa['ci_hi']:+.4f}],"
        f" n_val=50 gain={100.0 * s50['rel_gain']:+.2f}%"
    )
    for cand, st in res["confirmation_vs_equal"].items():
        lines.append(
            f"[{label}] confirmation {cand} vs equal:"
            f" lr={st['mean_log_ratio']:+.4f}"
            f" [{st['ci_lo']:+.4f}, {st['ci_hi']:+.4f}]"
        )
    if res["guide_note_equal_unbeaten"]:
        lines.append(
            f"[{label}] rule4: equal weights were not beaten by any learned"
            " candidate on the confirmation set; the verdict above chooses"
            " only the default within learned weights (weights='auto'), so"
            " document this beside the option in the guide"
        )
    for key in ("by_n_val", "by_suite", "by_member_set"):
        lines.append(f"[{label}] {key}:")
        for row in res[key]:
            lines.append(f"  {row}")
    return lines


def format_report(summary: dict[str, Any]) -> str:
    """Formats a summary dict as a concise plain-text report."""
    lines = [
        f"verdict: {summary['verdict']} (primary={summary['primary_pooling']})",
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
    if summary.get("guide_note_equal_unbeaten"):
        lines.append(
            "note: equal weights were not beaten by any learned candidate on"
            " the confirmation set (verdict applies only within learned"
            " weights)"
        )
    if summary.get("geometric") is not None:
        lines.extend(_format_pooling_section("geometric", summary["geometric"]))
    if summary.get("linear") is not None:
        lines.extend(_format_pooling_section("linear", summary["linear"]))
    return "\n".join(lines)
