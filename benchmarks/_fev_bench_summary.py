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
    non_base = df.loc[
        (df["arm"] != "seasonal_naive") & (df["arm"] != "load_error")
    ]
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
    """Filters to ``status=='ok'`` rows with CRPS above unit-free floor."""
    sub = df.loc[df["status"] == "ok"].copy()
    if sub.empty:
        return sub
    crps = pd.to_numeric(sub["crps"], errors="coerce")
    scale = pd.to_numeric(sub["scale"], errors="coerce")
    floor = np.where(np.isfinite(scale), MIN_CRPS_REL * np.abs(scale), 0.0)
    return sub.loc[np.isfinite(crps) & (crps > floor)]


def _empty_paired_stats(missing: int) -> dict[str, Any]:
    """Empty paired log-ratio stats record."""
    return {
        "n_paired": 0,
        "n_tasks": 0,
        "n_sources": 0,
        "missing_keys": missing,
        "gmr": float("nan"),
        "task_gmr": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "source_win_rate": float("nan"),
        "task_win_rate": float("nan"),
        "per_source": {},
    }


def _paired_log_ratios(
    arm_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    expected_keys: set[tuple[str, str, int]],
    source_map: Mapping[str, str],
    *,
    n_boot: int,
    seed: int,
    broadcast_seed: bool = False,
) -> dict[str, Any]:
    """Computes source-weighted GMR and cluster-bootstrap CI vs ``ref``.

    Equal weight is assigned to every source for both ``gmr`` and its 95%
    cluster-bootstrap interval; ``task_gmr`` is reported alongside without an
    interval. When ``broadcast_seed`` is True (for seed-independent analytical
    baselines such as ``seasonal_naive``), ``arm_df`` merges on
    ``(dataset, target)`` against every seed present in ``ref_df``.
    """
    keys = ["dataset", "target", "seed"]
    if arm_df.empty or ref_df.empty:
        return _empty_paired_stats(len(expected_keys))
    if broadcast_seed:
        sn_unique = arm_df.drop_duplicates(
            subset=["dataset", "target"], keep="last"
        )[["dataset", "target", "crps"]]
        merged = sn_unique.merge(
            ref_df[keys + ["crps"]],
            on=["dataset", "target"],
            suffixes=("_arm", "_ref"),
        )
    else:
        merged = arm_df[keys + ["crps"]].merge(
            ref_df[keys + ["crps"]], on=keys, suffixes=("_arm", "_ref")
        )
    if merged.empty:
        return _empty_paired_stats(len(expected_keys))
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
        "gmr": float(math.exp(float(np.mean(src_vals)))),
        "task_gmr": float(math.exp(float(by_task["log_ratio"].mean()))),
        "ci_low": float(math.exp(lo)) if math.isfinite(lo) else float("nan"),
        "ci_high": float(math.exp(hi)) if math.isfinite(hi) else float("nan"),
        "source_win_rate": float(np.mean(src_vals < 0.0)),
        "task_win_rate": float(np.mean(by_task["log_ratio"] < 0.0)),
        "per_source": per_source,
    }


def _arm_row_metrics(
    arm: str,
    arm_all: pd.DataFrame,
    arm_ok: pd.DataFrame,
    ref_df: pd.DataFrame,
    base_df: pd.DataFrame,
    expected_keys: set[tuple[str, str, int]],
    source_map: Mapping[str, str],
    *,
    ref_complete: bool,
    base_complete: bool,
    has_load_errors: bool,
    n_boot: int,
    seed: int,
    min_sources: int,
    broadcast_seed: bool = False,
) -> dict[str, Any]:
    """Builds one summary row dict for an arm."""
    if broadcast_seed:
        arm_dt = {
            (str(r["dataset"]), str(r["target"]))
            for r in arm_ok.to_dict(orient="records")
        }
        expected_dt = {(d, t) for d, t, _ in expected_keys}
        missing_arm = len(expected_dt - arm_dt)
    else:
        arm_keys = {
            (str(r["dataset"]), str(r["target"]), int(r["seed"]))
            for r in arm_ok.to_dict(orient="records")
        }
        missing_arm = len(expected_keys - arm_keys)
    vs_ref = _paired_log_ratios(
        arm_ok,
        ref_df,
        expected_keys,
        source_map,
        n_boot=n_boot,
        seed=seed,
        broadcast_seed=broadcast_seed,
    )
    vs_base = _paired_log_ratios(
        arm_ok,
        base_df,
        expected_keys,
        source_map,
        n_boot=n_boot,
        seed=seed,
        broadcast_seed=broadcast_seed,
    )
    candidate = (
        arm.startswith("pretrained:")
        and not has_load_errors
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
        and vs_ref["source_win_rate"] > 0.5
        and vs_base["source_win_rate"] > 0.5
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
    return {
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


def _summarize_model_group(
    group: pd.DataFrame,
    sn_df: pd.DataFrame,
    source_map: Mapping[str, str],
    *,
    n_boot: int,
    seed: int,
    min_sources: int,
    global_load_errors: set[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Summarizes every arm inside one ``(backend, version, params)`` group."""
    non_load = group.loc[group["arm"] != "load_error"]
    recovered_ds = set(
        non_load.loc[non_load["status"] == "ok", "dataset"].astype(str)
    )
    grp_load_err = set(
        group.loc[group["arm"] == "load_error", "dataset"].astype(str)
    )
    load_err_ds = sorted((grp_load_err | global_load_errors) - recovered_ds)
    valid = _valid_ok(non_load)
    expected_keys = {
        (str(r["dataset"]), str(r["target"]), int(r["seed"]))
        for r in non_load.loc[non_load["status"] != "excluded"].to_dict(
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
    for arm in sorted(non_load["arm"].unique()):
        arm_all = non_load.loc[non_load["arm"] == arm]
        arm_ok = valid.loc[valid["arm"] == arm]
        out.append(
            _arm_row_metrics(
                str(arm),
                arm_all,
                arm_ok,
                ref_df,
                base_df,
                expected_keys,
                source_map,
                ref_complete=ref_complete,
                base_complete=base_complete,
                has_load_errors=bool(load_err_ds),
                n_boot=n_boot,
                seed=seed,
                min_sources=min_sources,
            )
        )
    if not sn_df.empty:
        sn_ok = _valid_ok(sn_df)
        out.append(
            _arm_row_metrics(
                "seasonal_naive",
                sn_df,
                sn_ok,
                ref_df,
                base_df,
                expected_keys,
                source_map,
                ref_complete=ref_complete,
                base_complete=base_complete,
                has_load_errors=bool(load_err_ds),
                n_boot=n_boot,
                seed=seed,
                min_sources=min_sources,
                broadcast_seed=True,
            )
        )
    return out, load_err_ds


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
    blank_load_errs = set(
        dedup.loc[
            (dedup["arm"] == "load_error")
            & (dedup["backend"].fillna("").astype(str) == ""),
            "dataset",
        ].astype(str)
    )
    groups: dict[str, list[dict[str, Any]]] = {}
    load_errors_by_group: dict[str, list[str]] = {}
    all_load_errors: set[str] = set(blank_load_errs)
    model_rows = non_sn.loc[non_sn["backend"].fillna("").astype(str) != ""]
    for (bk, ver, pj), grp in model_rows.groupby(
        ["backend", "version", "params"], dropna=False
    ):
        lbl = f"{bk}:{ver}" if ver else str(bk)
        lbl = lbl if pj == "{}" else f"{lbl} {pj}"
        rows_g, load_err_ds = _summarize_model_group(
            grp,
            sn_df,
            source_map,
            n_boot=n_boot,
            seed=seed,
            min_sources=min_sources,
            global_load_errors=blank_load_errs,
        )
        groups[lbl] = rows_g
        load_errors_by_group[lbl] = load_err_ds
        all_load_errors.update(load_err_ds)
    return {
        "groups": groups,
        "load_error_datasets": sorted(all_load_errors),
        "load_errors_by_group": load_errors_by_group,
        "excluded_targets": excluded_targets,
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
        f"Load-error tasks: {len(summary['load_error_datasets'])}"
    )
    if summary["load_error_datasets"]:
        lines.append(
            f"  load errors (no candidate named): "
            f"{', '.join(summary['load_error_datasets'])}"
        )
    for ds, tgt, reason in summary["excluded_targets"][:20]:
        lines.append(f"  excluded {ds}/{tgt}: {reason}")
    for lbl, rows in summary["groups"].items():
        lines.append(f"\n=== {lbl} ===")
        lines.append(
            f"{'arm':28s} {'GMR/ref':>7s} {'taskGMR':>7s} {'95% CI':>15s} "
            f"{'srcWin':>6s} {'GMR/b':>7s} {'miss':>4s} {'enc_s':>5s} "
            f"{'fit_s':>5s} cand"
        )
        for r in rows:
            vr, vb = r["vs_ref"], r["vs_base"]
            ci = f"[{vr['ci_low']:.3f},{vr['ci_high']:.3f}]"
            cand = "yes" if r["candidate_default"] else "no"
            lines.append(
                f"{r['arm']:28s} {vr['gmr']:7.3f} {vr['task_gmr']:7.3f} "
                f"{ci:>15s} {vr['source_win_rate']:5.1%} {vb['gmr']:7.3f} "
                f"{r['missing_keys']:4d} {r['encode_seconds']:5.2f} "
                f"{r['fit_seconds']:5.2f} {cand}"
            )
            if vr["per_source"]:
                srcs = ", ".join(
                    f"{s}={v:.3f}" for s, v in sorted(vr["per_source"].items())
                )
                lines.append(f"    per-source GMR/ref: {srcs}")
    return "\n".join(lines)
