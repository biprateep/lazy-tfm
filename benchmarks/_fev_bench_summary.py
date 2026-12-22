# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Source-clustered log-ratio summarization for ``benchmarks/fev_bench.py``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import pathlib
from typing import Any

import _common
import numpy as np
import pandas as pd

REFERENCE_ARM = "classical_statistics"
BASELINE_ARM = "pretrained:chronos-t5-tiny"
KEY_COLUMNS = (
    "dataset",
    "target",
    "arm",
    "backend",
    "version",
    "params",
    "seed",
)
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
MIN_SOURCES = 4
MIN_CRPS_REL = 1e-12


def _cluster_bootstrap_ci(
    source_vals: Sequence[float],
    *,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """95% percentile bootstrap CI resampling at the source-cluster level."""
    return _common.paired_bootstrap_ci(
        np.asarray(source_vals, dtype=np.float64), n_boot=n_boot, seed=seed
    )


def _check_csv_consistency(df: pd.DataFrame, path: pathlib.Path) -> None:
    """Refuses mixed context, cap, or column settings inside one CSV."""
    non_base = df.loc[df["arm"] != "seasonal_naive"]
    for (bk, ver, pj), grp in non_base.groupby(
        ["backend", "version", "params"], dropna=False
    ):
        for col in ("n_columns", "context_length"):
            if col in grp and grp[col].nunique(dropna=False) > 1:
                raise ValueError(f"{path} mixes {col} for {(bk, ver, pj)}")
        for ds, dgrp in grp.groupby("dataset", dropna=False):
            for col in ("n_train", "n_test"):
                if col in dgrp and dgrp[col].nunique(dropna=False) > 1:
                    raise ValueError(f"{path} mixes {col} on {ds}")


def _valid_ok(df: pd.DataFrame) -> pd.DataFrame:
    """Filters to ``status=='ok'`` rows with CRPS above the relative floor."""
    sub = df.loc[df["status"] == "ok"].copy()
    if sub.empty:
        return sub
    crps = pd.to_numeric(sub["crps"], errors="coerce")
    scale = pd.to_numeric(sub["scale"], errors="coerce").fillna(1.0)
    floor = MIN_CRPS_REL * np.maximum(scale.abs(), 1.0)
    return sub.loc[np.isfinite(crps) & (crps > floor)]


def _paired_log_ratios(
    arm_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    expected_keys: set[tuple[str, str, int]],
    source_map: Mapping[str, str],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Computes geometric mean CRPS ratio and source-cluster CI vs ``ref``."""
    keys = ["dataset", "target", "seed"]
    if arm_df.empty or ref_df.empty:
        return {
            "n_paired": 0,
            "n_tasks": 0,
            "n_sources": 0,
            "missing_keys": len(expected_keys),
            "gmr": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "task_win_rate": float("nan"),
            "per_source": {},
        }
    merged = arm_df[keys + ["crps"]].merge(
        ref_df[keys + ["crps"]], on=keys, suffixes=("_arm", "_ref")
    )
    if merged.empty:
        return {
            "n_paired": 0,
            "n_tasks": 0,
            "n_sources": 0,
            "missing_keys": len(expected_keys),
            "gmr": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "task_win_rate": float("nan"),
            "per_source": {},
        }
    merged["log_ratio"] = np.log(merged["crps_arm"] / merged["crps_ref"])
    paired_keys = {
        (str(r["dataset"]), str(r["target"]), int(r["seed"]))
        for r in merged[keys].to_dict(orient="records")
    }
    missing = len(expected_keys - paired_keys)
    by_target = merged.groupby(["dataset", "target"], as_index=False)[
        "log_ratio"
    ].mean()
    by_task = by_target.groupby("dataset", as_index=False)["log_ratio"].mean()
    by_task["source"] = [
        source_map.get(str(ds), str(ds)) for ds in by_task["dataset"]
    ]
    by_source = by_task.groupby("source", as_index=False)["log_ratio"].mean()
    src_vals = by_source["log_ratio"].to_numpy(dtype=np.float64)
    lo, hi = _cluster_bootstrap_ci(src_vals, n_boot=n_boot, seed=seed)
    per_source = {
        str(r["source"]): float(math.exp(float(r["log_ratio"])))
        for r in by_source.to_dict(orient="records")
    }
    return {
        "n_paired": len(paired_keys),
        "n_tasks": len(by_task),
        "n_sources": len(by_source),
        "missing_keys": missing,
        "gmr": float(math.exp(float(by_task["log_ratio"].mean()))),
        "ci_low": float(math.exp(lo)) if math.isfinite(lo) else float("nan"),
        "ci_high": float(math.exp(hi)) if math.isfinite(hi) else float("nan"),
        "task_win_rate": float(np.mean(by_task["log_ratio"] < 0.0)),
        "per_source": per_source,
    }


def _summarize_model_group(
    group: pd.DataFrame,
    source_map: Mapping[str, str],
    *,
    n_boot: int,
    seed: int,
    min_sources: int,
) -> list[dict[str, Any]]:
    """Summarizes every arm inside one ``(backend, version, params)`` group."""
    valid = _valid_ok(group)
    expected_keys = {
        (str(r["dataset"]), str(r["target"]), int(r["seed"]))
        for r in group.loc[group["status"] != "excluded"].to_dict(
            orient="records"
        )
    }
    ref_df = valid.loc[valid["arm"] == REFERENCE_ARM]
    base_df = valid.loc[valid["arm"] == BASELINE_ARM]
    ref_keys = {
        (str(r["dataset"]), str(r["target"]), int(r["seed"]))
        for r in ref_df.to_dict(orient="records")
    }
    base_keys = {
        (str(r["dataset"]), str(r["target"]), int(r["seed"]))
        for r in base_df.to_dict(orient="records")
    }
    ref_complete = bool(expected_keys) and ref_keys >= expected_keys
    base_complete = bool(expected_keys) and base_keys >= expected_keys
    out: list[dict[str, Any]] = []
    for arm in sorted(group["arm"].unique()):
        arm_all = group.loc[group["arm"] == arm]
        arm_ok = valid.loc[valid["arm"] == arm]
        arm_keys = {
            (str(r["dataset"]), str(r["target"]), int(r["seed"]))
            for r in arm_ok.to_dict(orient="records")
        }
        missing_arm = len(expected_keys - arm_keys)
        vs_ref = _paired_log_ratios(
            arm_ok, ref_df, expected_keys, source_map, n_boot=n_boot, seed=seed
        )
        vs_base = _paired_log_ratios(
            arm_ok, base_df, expected_keys, source_map, n_boot=n_boot, seed=seed
        )
        candidate = (
            arm.startswith("pretrained:")
            and missing_arm == 0
            and ref_complete
            and base_complete
            and vs_ref["missing_keys"] == 0
            and vs_base["missing_keys"] == 0
            and vs_ref["n_sources"] >= min_sources
            and vs_base["n_sources"] >= min_sources
            and math.isfinite(vs_ref["ci_high"])
            and vs_ref["ci_high"] < 1.0
            and math.isfinite(vs_base["ci_high"])
            and vs_base["ci_high"] < 1.0
            and vs_ref["task_win_rate"] > 0.5
            and vs_base["task_win_rate"] > 0.5
        )
        enc_s = (
            float(arm_ok["encode_seconds"].mean())
            if "encode_seconds" in arm_ok and not arm_ok.empty
            else float("nan")
        )
        fit_s = (
            float(arm_ok["fit_seconds"].mean())
            if "fit_seconds" in arm_ok and not arm_ok.empty
            else float("nan")
        )
        enc_gpu = (
            float(arm_ok["encode_peak_gpu_mib"].max())
            if "encode_peak_gpu_mib" in arm_ok and not arm_ok.empty
            else float("nan")
        )
        fit_gpu = (
            float(arm_ok["peak_gpu_mib"].max())
            if "peak_gpu_mib" in arm_ok and not arm_ok.empty
            else float("nan")
        )
        out.append(
            {
                "arm": str(arm),
                "n_ok": len(arm_ok),
                "n_error": int((arm_all["status"] == "error").sum()),
                "missing_keys": missing_arm,
                "vs_ref": vs_ref,
                "vs_base": vs_base,
                "encode_seconds": enc_s,
                "fit_seconds": fit_s,
                "encode_peak_gpu_mib": enc_gpu,
                "peak_gpu_mib": fit_gpu,
                "candidate_default": bool(candidate),
            }
        )
    return out


def summarize_results(
    df: pd.DataFrame,
    source_map: Mapping[str, str],
    *,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    min_sources: int = MIN_SOURCES,
) -> dict[str, Any]:
    """Summarizes fev-bench rows grouped by ``(backend, version, params)``."""
    work = df.copy()
    if "version" not in work:
        work["version"] = ""
    if "params" not in work:
        work["params"] = "{}"
    if "status" not in work:
        work["status"] = np.where(work["error"].isna(), "ok", "error")
    work["version"] = work["version"].fillna("").astype(str)
    work["params"] = work["params"].fillna("{}").astype(str)
    dedup = work.drop_duplicates(subset=list(KEY_COLUMNS), keep="last")
    excl_df = dedup.loc[dedup["status"] == "excluded"]
    excluded_targets = sorted(
        {
            (
                str(r["dataset"]),
                str(r["target"]),
                "" if pd.isna(r.get("error")) else str(r.get("error")),
            )
            for r in excl_df.to_dict(orient="records")
        }
    )
    active = dedup.loc[dedup["status"] != "excluded"]
    sn_df = active.loc[active["arm"] == "seasonal_naive"]
    non_sn = active.loc[active["arm"] != "seasonal_naive"]
    groups: dict[str, list[dict[str, Any]]] = {}
    for (bk, ver, pj), grp in non_sn.groupby(
        ["backend", "version", "params"], dropna=False
    ):
        lbl = f"{bk}:{ver}" if ver else str(bk)
        lbl = lbl if pj == "{}" else f"{lbl} {pj}"
        groups[lbl] = _summarize_model_group(
            grp,
            source_map,
            n_boot=n_boot,
            seed=seed,
            min_sources=min_sources,
        )
    sn_crps = (
        float(pd.to_numeric(sn_df["crps"], errors="coerce").mean())
        if not sn_df.empty
        else float("nan")
    )
    return {
        "groups": groups,
        "excluded_targets": excluded_targets,
        "seasonal_naive_mean_crps": sn_crps,
        "n_boot": n_boot,
        "seed": seed,
        "min_sources": min_sources,
    }


def summarize_csv(
    csv_path: pathlib.Path,
    source_map: Mapping[str, str],
    *,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    min_sources: int = MIN_SOURCES,
) -> dict[str, Any]:
    """Loads ``csv_path``, enforces manifest consistency, and summarizes."""
    _common.check_manifest_consistent(csv_path)
    df = pd.read_csv(csv_path)
    _check_csv_consistency(df, csv_path)
    return summarize_results(
        df, source_map, n_boot=n_boot, seed=seed, min_sources=min_sources
    )


def format_summary(summary: Mapping[str, Any]) -> str:
    """Formats a summary dict into a readable multi-line report."""
    lines = [
        f"fev-bench summary (n_boot={summary['n_boot']}, "
        f"seed={summary['seed']}, cluster bootstrap over sources; "
        "exploratory across 10 networks, candidate_default never "
        "auto-switches default)"
    ]
    lines.append(
        f"Excluded targets: {len(summary['excluded_targets'])} | "
        f"seasonal_naive mean CRPS: {summary['seasonal_naive_mean_crps']:.5g}"
    )
    for ds, tgt, reason in summary["excluded_targets"][:20]:
        lines.append(f"  excluded {ds}/{tgt}: {reason}")
    for lbl, rows in summary["groups"].items():
        lines.append(f"\n=== {lbl} ===")
        lines.append(
            f"{'arm':30s} {'GMR/ref':>8s} {'95% CI':>17s} {'win':>6s} "
            f"{'GMR/base':>8s} {'miss':>5s} {'enc_s':>6s} {'fit_s':>6s} cand"
        )
        for r in rows:
            vr, vb = r["vs_ref"], r["vs_base"]
            ci = f"[{vr['ci_low']:.3f},{vr['ci_high']:.3f}]"
            cand = "yes" if r["candidate_default"] else "no"
            lines.append(
                f"{r['arm']:30s} {vr['gmr']:8.3f} {ci:>17s} "
                f"{vr['task_win_rate']:5.1%} {vb['gmr']:8.3f} "
                f"{r['missing_keys']:5d} {r['encode_seconds']:6.2f} "
                f"{r['fit_seconds']:6.2f} {cand}"
            )
            if vr["per_source"]:
                srcs = ", ".join(
                    f"{s}={v:.3f}" for s, v in sorted(vr["per_source"].items())
                )
                lines.append(f"    per-source GMR/ref: {srcs}")
    return "\n".join(lines)
