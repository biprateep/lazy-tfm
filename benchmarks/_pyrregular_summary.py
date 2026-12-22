# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Paired statistical summarization for ``benchmarks/pyrregular.py``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import pathlib
from typing import Any

import _common
import numpy as np
import pandas as pd

KEY_COLUMNS = ("dataset", "arm", "backend", "version", "params", "seed")
MIN_PAIRED_DATASETS = 5
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0


def _geom_ratio(log_vals: Sequence[float]) -> float:
    """Returns ``exp(mean(log_vals))`` over finite entries, or NaN."""
    arr = np.asarray(log_vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(math.exp(float(np.mean(arr)))) if arr.size else float("nan")


def _safe_log_ratio(num: float, den: float) -> float:
    """Returns ``log(num / den)`` when both are finite and positive."""
    if math.isfinite(num) and math.isfinite(den) and num > 0.0 and den > 0.0:
        return math.log(num / den)
    return float("nan")


def _check_csv_consistency(df: pd.DataFrame, path: pathlib.Path) -> None:
    """Refuses mixed column budgets or row caps inside one CSV."""
    non_base = df.loc[
        (df["arm"] != "no_series") & (df["arm_group"] != "load_error")
    ]
    for (bk, ver, pj), grp in non_base.groupby(
        ["backend", "version", "params"], dropna=False
    ):
        if grp["n_columns"].nunique(dropna=False) > 1:
            raise ValueError(f"{path} mixes n_columns for {(bk, ver, pj)}")
        for ds, dgrp in grp.groupby("dataset", dropna=False):
            if (
                dgrp["n_train"].nunique(dropna=False) > 1
                or dgrp["n_test"].nunique(dropna=False) > 1
            ):
                raise ValueError(f"{path} mixes n_train/n_test on {ds}")


def _collect_pairs(
    active: pd.DataFrame,
    baselines: Mapping[str, float],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, str]],
    list[dict[str, str]],
    set[str],
]:
    """Pairs ``bin`` and ``linear`` rows on ``(dataset, network, seed)``.

    Pairs where both sides failed (or both have non-finite Brier) are placed in
    ``both_failed`` so they are reported and excluded without blocking. Single
    missing or one-sided failures are placed in ``unpaired`` and block.
    """
    slots: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
    for rec in active.to_dict(orient="records"):
        slot = (str(rec["dataset"]), str(rec["network"]), int(rec["seed"]))
        slots.setdefault(slot, {})[str(rec["method"])] = rec
    base_excl: set[str] = set()
    ok_pairs: list[dict[str, Any]] = []
    unpaired: list[dict[str, str]] = []
    both_failed: list[dict[str, str]] = []
    for (ds, net, sd), sides in sorted(slots.items()):
        rb, rl = sides.get("bin"), sides.get("linear")
        if rb is None or rl is None:
            miss = "bin" if rb is None else "linear"
            unpaired.append(
                {
                    "dataset": ds,
                    "network": net,
                    "seed": str(sd),
                    "reason": f"missing {miss}",
                }
            )
            continue
        if rb["status"] == "error" and rl["status"] == "error":
            both_failed.append(
                {
                    "dataset": ds,
                    "network": net,
                    "seed": str(sd),
                    "bin_error": str(rb.get("error", "")),
                    "linear_error": str(rl.get("error", "")),
                }
            )
            continue
        if rb["status"] != "ok" or rl["status"] != "ok":
            reason = (
                f"bin={rb['status']}:{rb.get('error', '')}; "
                f"linear={rl['status']}:{rl.get('error', '')}"
            )
            unpaired.append(
                {
                    "dataset": ds,
                    "network": net,
                    "seed": str(sd),
                    "reason": reason,
                }
            )
            continue
        b0 = baselines.get(ds)
        if b0 is None or not math.isfinite(b0) or b0 <= 0.0:
            base_excl.add(ds)
            continue
        bb, bl = float(rb["brier"]), float(rl["brier"])
        if not math.isfinite(bb) and not math.isfinite(bl):
            both_failed.append(
                {
                    "dataset": ds,
                    "network": net,
                    "seed": str(sd),
                    "bin_error": "non-finite brier",
                    "linear_error": "non-finite brier",
                }
            )
            continue
        if not (math.isfinite(bb) and math.isfinite(bl)):
            unpaired.append(
                {
                    "dataset": ds,
                    "network": net,
                    "seed": str(sd),
                    "reason": "non-finite brier",
                }
            )
            continue
        ok_pairs.append(
            {
                "dataset": ds,
                "network": net,
                "seed": sd,
                "dbss": (bb - bl) / b0,
                "log_rt": _safe_log_ratio(
                    float(rl["fit_seconds"]) + float(rl["score_seconds"]),
                    float(rb["fit_seconds"]) + float(rb["score_seconds"]),
                ),
                "log_gpu": _safe_log_ratio(
                    float(rl["peak_gpu_mib"]), float(rb["peak_gpu_mib"])
                ),
            }
        )
    return ok_pairs, unpaired, both_failed, base_excl


def _summarize_group(
    group: pd.DataFrame,
    baselines: Mapping[str, float],
    *,
    n_boot: int,
    seed: int,
    global_load_errors: set[str] | None = None,
) -> dict[str, Any]:
    """Summarizes strictly paired ``linear`` vs ``bin`` for one model group."""
    res = group.loc[group["arm_group"] == "resample"]
    recovered_ds = set(
        res.loc[
            res["status"].isin(["ok", "tie", "excluded"]), "dataset"
        ].astype(str)
    )
    grp_load_err = set(
        group.loc[group["arm_group"] == "load_error", "dataset"].astype(str)
    )
    load_err_ds = sorted(
        (grp_load_err | (global_load_errors or set())) - recovered_ds
    )
    excl_ds = sorted(res.loc[res["status"] == "excluded", "dataset"].unique())
    tie_ds = sorted(res.loc[res["status"] == "tie", "dataset"].unique())
    active = res.loc[~res["status"].isin(["excluded", "tie"])]
    ok_pairs, unpaired, both_failed, base_excl = _collect_pairs(
        active, baselines
    )
    pdf = pd.DataFrame(ok_pairs)
    by_ds: list[dict[str, Any]] = []
    per_net: list[dict[str, Any]] = []
    if not pdf.empty:
        ds_net = pdf.groupby(["dataset", "network"], as_index=False)[
            ["dbss", "log_rt", "log_gpu"]
        ].mean()
        by_ds = (
            ds_net.groupby("dataset", as_index=False)[
                ["dbss", "log_rt", "log_gpu"]
            ]
            .mean()
            .to_dict(orient="records")
        )
        for net, ng in ds_net.groupby("network"):
            vals = ng["dbss"].to_numpy(dtype=np.float64)
            lo, hi = _common.paired_bootstrap_ci(vals, n_boot=n_boot, seed=seed)
            if len(vals) < MIN_PAIRED_DATASETS:
                lbl = "too few"
            elif lo > 0.0:
                lbl = "linear>bin"
            elif hi < 0.0:
                lbl = "bin>linear"
            else:
                lbl = "tie"
            per_net.append(
                {
                    "network": str(net),
                    "n_datasets": len(vals),
                    "mean_dbss": float(np.mean(vals)),
                    "ci_low": lo,
                    "ci_high": hi,
                    "label": lbl,
                    "rt_ratio": _geom_ratio(ng["log_rt"].tolist()),
                    "gpu_ratio": _geom_ratio(ng["log_gpu"].tolist()),
                }
            )
    dbss = np.array([r["dbss"] for r in by_ds], dtype=np.float64)
    n_diff = len(dbss)
    lo, hi = _common.paired_bootstrap_ci(dbss, n_boot=n_boot, seed=seed)
    win_f = float(np.mean(dbss > 0.0)) if n_diff else float("nan")
    loo = (
        float(np.mean(np.delete(dbss, int(np.argmax(np.abs(dbss))))))
        if n_diff >= 2
        else float("nan")
    )
    rt_r = _geom_ratio([r["log_rt"] for r in by_ds])
    gpu_r = _geom_ratio([r["log_gpu"] for r in by_ds])
    gpu_st = (
        "no conclusion"
        if not math.isfinite(gpu_r)
        else ("PASS" if gpu_r < 1.5 else "FAIL")
    )
    if load_err_ds or unpaired or n_diff < MIN_PAIRED_DATASETS:
        rec = "no_conclusion"
    elif lo > 0.0 and win_f > 0.5 and math.isfinite(rt_r) and rt_r < 2.0:
        if not math.isfinite(gpu_r):
            rec = "no_conclusion"
        else:
            rec = "linear" if gpu_r < 1.5 else "bin"
    else:
        rec = "bin"
    top = sorted(
        [
            {
                "dataset": r["dataset"],
                "dbss": float(r["dbss"]),
                "baseline_brier": float(baselines[r["dataset"]]),
            }
            for r in by_ds
        ],
        key=lambda x: abs(x["dbss"]),
        reverse=True,
    )[:3]
    return {
        "n_differing": n_diff,
        "n_ties": len(tie_ds),
        "tie_datasets": tie_ds,
        "excluded_datasets": excl_ds,
        "load_error_datasets": load_err_ds,
        "baseline_excluded_datasets": sorted(base_excl),
        "unpaired_pairs": unpaired,
        "both_failed_pairs": both_failed,
        "top_contributions": top,
        "per_network": per_net,
        "recommendation": rec,
        "pooled": {
            "mean_dbss": float(np.mean(dbss)) if n_diff else float("nan"),
            "median_dbss": float(np.median(dbss)) if n_diff else float("nan"),
            "loo_mean_dbss": loo,
            "ci_low": lo,
            "ci_high": hi,
            "win_frac": win_f,
            "runtime_ratio": rt_r,
            "gpu_ratio": gpu_r,
        },
        "checks": {
            "no_load_errors": not load_err_ds,
            "no_unpaired_failures": not unpaired,
            "min_datasets": n_diff >= MIN_PAIRED_DATASETS,
            "dbss_ci_low_gt_0": bool(math.isfinite(lo) and lo > 0.0),
            "win_frac_gt_0.5": bool(math.isfinite(win_f) and win_f > 0.5),
            "runtime_ratio_lt_2.0": bool(math.isfinite(rt_r) and rt_r < 2.0),
            "gpu_ratio_lt_1.5": bool(math.isfinite(gpu_r) and gpu_r < 1.5),
            "gpu_status": gpu_st,
        },
    }


def summarize(
    csv_path: pathlib.Path,
    *,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Summarizes a PYRREGULAR results CSV with strict pairing and CIs."""
    _common.check_manifest_consistent(csv_path)
    df = pd.read_csv(csv_path)
    df["version"] = df["version"].fillna("").astype(str)
    df["params"] = df["params"].fillna("{}").astype(str)
    _check_csv_consistency(df, csv_path)
    dedup = df.drop_duplicates(subset=list(KEY_COLUMNS), keep="last")
    base_df = dedup.loc[
        (dedup["arm"] == "no_series") & (dedup["status"] == "ok")
    ]
    baselines = {
        str(r["dataset"]): float(r["brier"])
        for r in base_df.to_dict(orient="records")
        if math.isfinite(float(r["brier"])) and float(r["brier"]) > 0.0
    }
    blank_load_errs = set(
        dedup.loc[
            (dedup["arm_group"] == "load_error")
            & (dedup["backend"].fillna("").astype(str) == ""),
            "dataset",
        ].astype(str)
    )
    groups: dict[str, dict[str, Any]] = {}
    for (bk, ver, pj), grp in dedup.loc[dedup["arm"] != "no_series"].groupby(
        ["backend", "version", "params"], dropna=False
    ):
        lbl = f"{bk}:{ver}" if ver else str(bk)
        groups[lbl if pj == "{}" else f"{lbl} {pj}"] = _summarize_group(
            grp,
            baselines,
            n_boot=n_boot,
            seed=seed,
            global_load_errors=blank_load_errs,
        )
    return {"groups": groups, "n_boot": n_boot, "seed": seed}


def print_summary(summary: Mapping[str, Any]) -> None:
    """Prints a human-readable summary of paired ``linear`` vs ``bin``."""
    groups = summary["groups"]
    if not groups:
        print("No model results found. Recommendation: no conclusion")
        return
    for lbl, g in groups.items():
        p = g["pooled"]
        print(f"=== {lbl} (n_boot={summary['n_boot']}) ===")
        print(
            f"Differing: {g['n_differing']} | Ties: {g['n_ties']} | "
            f"Excluded: {len(g['excluded_datasets'])} | "
            f"Load errors: {len(g['load_error_datasets'])} | "
            f"Baseline-excluded: {len(g['baseline_excluded_datasets'])}"
        )
        for title, items in (
            ("Excluded names", g["excluded_datasets"]),
            ("Load-error names", g["load_error_datasets"]),
            ("Baseline-excluded names", g["baseline_excluded_datasets"]),
        ):
            if items:
                print(f"  {title}: {', '.join(items)}")
        if g["both_failed_pairs"]:
            print(
                f"  Both-sides failed (excluded, non-blocking, "
                f"{len(g['both_failed_pairs'])}):"
            )
            for it in g["both_failed_pairs"][:20]:
                print(
                    f"    {it['dataset']} {it['network']} s={it['seed']}: "
                    f"bin={it['bin_error']}; linear={it['linear_error']}"
                )
        if g["unpaired_pairs"]:
            print(
                f"  Unpaired/one-sided failures ({len(g['unpaired_pairs'])}):"
            )
            for it in g["unpaired_pairs"][:20]:
                print(
                    f"    {it['dataset']} {it['network']} "
                    f"s={it['seed']}: {it['reason']}"
                )
        print(
            f"POOLED dBSS={p['mean_dbss']:+.4f} "
            f"95% CI [{p['ci_low']:+.4f}, {p['ci_high']:+.4f}] "
            f"median={p['median_dbss']:+.4f} LOO={p['loo_mean_dbss']:+.4f} "
            f"win={p['win_frac']:.2%} rt={p['runtime_ratio']:.3f}x "
            f"gpu={p['gpu_ratio']:.3f}x ({g['checks']['gpu_status']})"
        )
        if g["top_contributions"]:
            top = ", ".join(
                f"{c['dataset']}({c['dbss']:+.4f}, "
                f"b0={c['baseline_brier']:.3f})"
                for c in g["top_contributions"]
            )
            print(f"  Top |dBSS|: {top}")
        if g["per_network"]:
            print("  Per-network (uncorrected for 10 comparisons):")
            for r in g["per_network"]:
                print(
                    f"    {r['network']:20s} n={r['n_datasets']:2d} "
                    f"dBSS={r['mean_dbss']:+.4f} "
                    f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] {r['label']}"
                )
        rec = g["recommendation"]
        print(
            "Recommendation: no conclusion"
            if rec == "no_conclusion"
            else f"Recommendation: use Resample(method='{rec}')"
        )
