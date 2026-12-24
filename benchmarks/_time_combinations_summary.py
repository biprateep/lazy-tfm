# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Paired statistical summarization for ``benchmarks/time_combinations.py``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import pathlib
from typing import Any

import _common
import numpy as np
import pandas as pd

from lazy import _fev_bench
from lazy import _pyrregular

KEY_COLUMNS = (
    "suite",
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
ALPHA_BONFERRONI_CI = (0.004, 0.996)
ALPHA_95_CI = (0.025, 0.975)
REFERENCE_ARM = "stats"
BASELINE_ARM = "no_series"
NOISE_ARM = "+noise"
AFTER_RESAMPLE_ARM = "+bolt-small-after-resample"
BOLT_ARM = "+bolt-small"
CANDIDATE_ARMS = (
    "+classical",
    "+minirocket",
    "+t5-tiny",
    "+bolt-small",
    "+chronos-2",
    "+mantis",
)
NETWORK_CANDIDATES = (
    "+t5-tiny",
    "+bolt-small",
    "+chronos-2",
    "+mantis",
)
CLASSICAL_CANDIDATES = ("+classical", "+minirocket")
STANDALONE_ARMS = ("stats_120", "mantis_only", "minirocket_only")
MIN_PAIRED_DATASETS = 5
MIN_SENSITIVITY_TEST_ROWS = 30
EFFECT_THRESHOLD = 0.01
PYRREGULAR_EXCLUDED = frozenset(
    {"geolife_supervised", "insect_wingbeat", "pamap2"}
)
EXPECTED_PYRREGULAR_DATASETS: tuple[str, ...] = tuple(
    sorted(set(_pyrregular.DATASETS) - PYRREGULAR_EXCLUDED)
)
EXPECTED_FEV_DATASETS: tuple[str, ...] = tuple(
    f"fev_bench/{slug}" for slug in sorted(_fev_bench.DATASETS)
)
EXPECTED_SEEDS: tuple[int, ...] = (0, 1, 2)
PLASTICC_DISAGREE_REL = 0.02
_SHARED_SETTING_KEYS = (
    "reducer",
    "candidate_columns",
    "standalone_columns",
    "max_stats_columns",
    "mantis_pooling",
    "minirocket_kernels",
    "max_cross_channel",
    "n_train",
    "n_test",
    "plasticc_n_train",
    "plasticc_n_test",
    "fev_n_train",
    "context_length",
)


def bootstrap_mean_ci(
    values: Sequence[float] | np.ndarray[Any, Any],
    *,
    low_q: float = ALPHA_95_CI[0],
    high_q: float = ALPHA_95_CI[1],
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Computes a percentile bootstrap CI for the mean of 1-D values.

    Args:
        values: 1-D sequence of paired differences or log ratios.
        low_q: Lower quantile in ``(0, 1)``.
        high_q: Upper quantile in ``(0, 1)``.
        n_boot: Number of bootstrap resamples.
        seed: Explicit NumPy RNG seed.

    Returns:
        ``(low, high)`` bootstrap percentiles, or ``(nan, nan)`` if no finite
        values are supplied.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    low, high = np.quantile(means, [low_q, high_q])
    return float(low), float(high)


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


def _as_bool(value: Any) -> bool:
    """Coerces a CSV/DataFrame boolean flag, raising on unknown values."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        ival = int(value)
        if ival in (0, 1):
            return bool(ival)
        raise ValueError(f"invalid boolean value: {value!r}")
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if fval == 0.0:
            return False
        if fval == 1.0:
            return True
        raise ValueError(f"invalid boolean value: {value!r}")
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1", "1.0", "yes"):
            return True
        if text in ("false", "0", "0.0", "no"):
            return False
        raise ValueError(f"invalid boolean value: {value!r}")
    raise ValueError(f"invalid boolean value: {value!r}")


def _check_cross_file_manifests(paths: Sequence[pathlib.Path]) -> None:
    """Checks per-file manifest consistency and shared run settings."""
    runs: list[tuple[pathlib.Path, dict[str, Any]]] = []
    for path in paths:
        _common.check_manifest_consistent(path)
        for run in _common.load_manifest(_common.manifest_path(path)):
            runs.append((path, run))
    if len(runs) < 2:
        return
    ref_path, ref = runs[0]
    ref_commit = str(ref.get("commit", ""))
    ref_dirty = bool(ref.get("dirty", False))
    ref_raw = ref.get("comparison_settings", ref.get("settings", {}))
    ref_cfg = _common._canonical_settings(ref_raw)  # noqa: SLF001 - shared helper.
    for path, cur in runs[1:]:
        cur_commit = str(cur.get("commit", ""))
        cur_dirty = bool(cur.get("dirty", False))
        cur_raw = cur.get("comparison_settings", cur.get("settings", {}))
        cur_cfg = _common._canonical_settings(cur_raw)  # noqa: SLF001 - shared helper.
        diffs: list[str] = []
        if cur_commit != ref_commit:
            diffs.append(f"commit ({ref_commit!r} vs {cur_commit!r})")
        if cur_dirty != ref_dirty:
            diffs.append(f"dirty ({ref_dirty!r} vs {cur_dirty!r})")
        for key in _SHARED_SETTING_KEYS:
            if (
                key in ref_cfg
                and key in cur_cfg
                and ref_cfg[key] != cur_cfg[key]
            ):
                diffs.append(f"{key} ({ref_cfg[key]!r} vs {cur_cfg[key]!r})")
        if diffs:
            joined = ", ".join(diffs)
            raise ValueError(
                f"Manifests for {ref_path} and {path} differ in {joined}:"
                " refusing to summarize mixed settings"
            )


def _dedupe_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keeps the latest row for each unique benchmark key."""
    if df.empty:
        return df.copy()
    work = df.copy()
    for col in (
        "suite",
        "dataset",
        "target",
        "arm",
        "backend",
        "version",
        "params",
    ):
        if col in work.columns:
            work[col] = work[col].where(work[col].notna(), "").astype(str)
    work["seed"] = work["seed"].fillna(0).astype(int)
    return work.drop_duplicates(
        subset=list(KEY_COLUMNS), keep="last"
    ).reset_index(drop=True)


def _select_backends(df: pd.DataFrame) -> tuple[str | None, str | None]:
    """Selects primary (preferring ``tabpfn``) and confirmation backends."""
    backends = sorted(
        {
            str(b)
            for b in df["backend"].dropna().unique()
            if str(b) and str(b) != "analytical"
        }
    )
    if not backends:
        return None, None
    primary = "tabpfn" if "tabpfn" in backends else backends[0]
    secondary = (
        "tabicl" if "tabicl" in backends and primary != "tabicl" else None
    )
    return primary, secondary


def _baselines_from_df(df: pd.DataFrame) -> tuple[dict[str, float], list[str]]:
    """Extracts valid positive analytical ``no_series`` Brier denominators."""
    base_rows = df.loc[(df["arm"] == BASELINE_ARM) & (df["status"] == "ok")]
    baselines: dict[str, float] = {}
    excluded: list[str] = []
    for ds, grp in base_rows.groupby("dataset"):
        val = float(grp["brier"].iloc[-1])
        if math.isfinite(val) and val > 0.0:
            baselines[str(ds)] = val
        else:
            excluded.append(str(ds))
    return baselines, sorted(excluded)


def _pair_errors_for_arm(
    backend_df: pd.DataFrame,
    arm: str,
    ref_arm: str,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Identifies one-sided and both-failed ``(dataset, seed)`` slots."""
    sub = backend_df.loc[backend_df["arm"].isin((arm, ref_arm))]
    slots: dict[tuple[str, str, str, int], dict[str, dict[Any, Any]]] = {}
    for rec in sub.to_dict(orient="records"):
        slot = (
            str(rec["dataset"]),
            str(rec["version"]),
            str(rec["params"]),
            int(rec["seed"]),
        )
        slots.setdefault(slot, {})[str(rec["arm"])] = rec
    one_sided: list[dict[str, str]] = []
    both_failed: list[dict[str, str]] = []
    for (ds, _, _, sd), sides in sorted(slots.items()):
        ra = sides.get(arm)
        rr = sides.get(ref_arm)
        if ra is None or rr is None:
            miss = arm if ra is None else ref_arm
            present = rr if ra is None else ra
            if present is not None and present.get("status") == "skipped":
                continue
            one_sided.append(
                {
                    "dataset": ds,
                    "arm": arm,
                    "seed": str(sd),
                    "reason": f"missing {miss}",
                }
            )
            continue
        sa = str(ra.get("status", ""))
        sr = str(rr.get("status", ""))
        if sa == "skipped" and sr == "skipped":
            continue
        if sa == "error" and sr == "error":
            both_failed.append(
                {
                    "dataset": ds,
                    "arm": arm,
                    "seed": str(sd),
                    "arm_error": str(ra.get("error", "")),
                    "ref_error": str(rr.get("error", "")),
                }
            )
            continue
        if sa != "ok" or sr != "ok":
            one_sided.append(
                {
                    "dataset": ds,
                    "arm": arm,
                    "seed": str(sd),
                    "reason": f"{arm}={sa}; {ref_arm}={sr}",
                }
            )
    return one_sided, both_failed


def _as_float(value: Any) -> float:
    """Coerces a scalar value to float, returning NaN when missing/invalid."""
    if value is None or isinstance(value, bool):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _format_names(items: Sequence[str], *, limit: int = 8) -> str:
    """Formats a compact comma-separated list of names with overflow count."""
    if len(items) <= limit:
        return ", ".join(items)
    shown = ", ".join(items[:limit])
    return f"{shown}, +{len(items) - limit} more"


def _check_cls_completeness(
    backend_df: pd.DataFrame | None,
    baselines: Mapping[str, float],
    arm: str,
    ref_arm: str,
) -> dict[str, Any]:
    """Checks all 31 expected datasets and 3 seeds for a paired arm."""
    missing_baselines = [
        ds for ds in EXPECTED_PYRREGULAR_DATASETS if ds not in baselines
    ]
    missing_datasets: list[str] = []
    failed_both_datasets: list[str] = []
    incomplete_datasets: list[str] = []
    missing_seeds: set[int] = set()
    lookup: dict[tuple[str, int, str], tuple[str, float]] = {}
    if backend_df is not None and not backend_df.empty:
        sub = backend_df.loc[
            backend_df["dataset"].isin(EXPECTED_PYRREGULAR_DATASETS)
            & backend_df["arm"].isin((arm, ref_arm))
            & backend_df["seed"].isin(EXPECTED_SEEDS)
        ]
        for rec in sub.to_dict(orient="records"):
            brier = _as_float(rec.get("brier"))
            lookup[(str(rec["dataset"]), int(rec["seed"]), str(rec["arm"]))] = (
                str(rec.get("status", "")),
                brier,
            )
    for ds in EXPECTED_PYRREGULAR_DATASETS:
        seen_any = False
        for sd in EXPECTED_SEEDS:
            if (ds, sd, arm) in lookup or (ds, sd, ref_arm) in lookup:
                seen_any = True
                break
        if not seen_any:
            missing_datasets.append(ds)
            missing_seeds.update(EXPECTED_SEEDS)
            continue
        ds_incomplete = False
        ds_both_failed = False
        for sd in EXPECTED_SEEDS:
            ra = lookup.get((ds, sd, arm))
            rr = lookup.get((ds, sd, ref_arm))
            arm_ok = ra is not None and ra[0] == "ok" and math.isfinite(ra[1])
            ref_ok = rr is not None and rr[0] == "ok" and math.isfinite(rr[1])
            if (
                ra is not None
                and rr is not None
                and (ra[0] == "error" and rr[0] == "error")
            ):
                ds_both_failed = True
            if not (arm_ok and ref_ok):
                ds_incomplete = True
                missing_seeds.add(sd)
        if ds_both_failed:
            failed_both_datasets.append(ds)
        elif ds_incomplete:
            incomplete_datasets.append(ds)
    reasons: list[str] = []
    if backend_df is None or backend_df.empty:
        reasons.append(
            f"missing all {len(EXPECTED_PYRREGULAR_DATASETS)} datasets"
        )
    else:
        if missing_datasets:
            reasons.append(
                f"missing {len(missing_datasets)} dataset(s): "
                f"{_format_names(missing_datasets)}"
            )
        if failed_both_datasets:
            reasons.append(
                f"both failed on {len(failed_both_datasets)} dataset(s): "
                f"{_format_names(failed_both_datasets)}"
            )
        if incomplete_datasets:
            reasons.append(
                f"incomplete/failed on {len(incomplete_datasets)} dataset(s): "
                f"{_format_names(incomplete_datasets)}"
            )
    if missing_baselines:
        reasons.append(
            f"missing no_series baseline on {len(missing_baselines)} "
            f"dataset(s): {_format_names(missing_baselines)}"
        )
    complete = (
        backend_df is not None
        and not backend_df.empty
        and not missing_baselines
        and not missing_datasets
        and not failed_both_datasets
        and not incomplete_datasets
    )
    return {
        "complete": complete,
        "missing_baselines": missing_baselines,
        "missing_datasets": missing_datasets,
        "failed_both_datasets": failed_both_datasets,
        "incomplete_datasets": incomplete_datasets,
        "missing_seeds": sorted(missing_seeds),
        "reasons": reasons,
    }


def _paired_dataset_frame(
    backend_df: pd.DataFrame,
    baselines: Mapping[str, float],
    arm: str,
    ref_arm: str,
    *,
    expected_datasets: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Computes seed-averaged dataset-level paired BSS differences."""
    mask = (
        backend_df["arm"].isin((arm, ref_arm))
        & (backend_df["status"] == "ok")
        & backend_df["dataset"].isin(baselines)
    )
    if expected_datasets is not None:
        mask = mask & backend_df["dataset"].isin(expected_datasets)
    ok = backend_df.loc[mask].copy()
    if ok.empty:
        return pd.DataFrame()
    ok["brier"] = pd.to_numeric(ok["brier"], errors="coerce")
    ok["fit_seconds"] = pd.to_numeric(ok["fit_seconds"], errors="coerce")
    ok["score_seconds"] = pd.to_numeric(ok["score_seconds"], errors="coerce")
    ok["peak_gpu_mib"] = pd.to_numeric(ok["peak_gpu_mib"], errors="coerce")
    ok["peak_rss_mib"] = pd.to_numeric(ok["peak_rss_mib"], errors="coerce")
    ok["total_seconds"] = ok["fit_seconds"] + ok["score_seconds"]
    ok["bss"] = 1.0 - ok["brier"] / ok["dataset"].map(baselines)
    ok = ok.loc[np.isfinite(ok["bss"])]
    if ok.empty:
        return pd.DataFrame()
    # Keep only (dataset, seed) pairs where both arms completed cleanly.
    arm_ok = ok.loc[ok["arm"] == arm]
    ref_ok = ok.loc[ok["arm"] == ref_arm]
    arm_keys = set(
        zip(
            arm_ok["dataset"].astype(str),
            arm_ok["seed"].astype(int),
            strict=True,
        )
    )
    ref_keys = set(
        zip(
            ref_ok["dataset"].astype(str),
            ref_ok["seed"].astype(int),
            strict=True,
        )
    )
    shared_keys = arm_keys & ref_keys
    if not shared_keys:
        return pd.DataFrame()
    keep = [
        (str(ds), int(sd)) in shared_keys
        for ds, sd in zip(ok["dataset"], ok["seed"], strict=True)
    ]
    ok = ok.loc[keep].copy()
    per_ds_arm = ok.groupby(["dataset", "arm"], as_index=False).agg(
        bss=("bss", "mean"),
        total_seconds=("total_seconds", "mean"),
        peak_gpu_mib=("peak_gpu_mib", "mean"),
        peak_rss_mib=("peak_rss_mib", "mean"),
        n_test=("n_test", "first"),
        n_channels=("n_channels", "first"),
        is_irregular=("is_irregular", "first"),
        median_length=("median_length", "first"),
    )
    arm_df = per_ds_arm.loc[per_ds_arm["arm"] == arm].set_index("dataset")
    ref_df = per_ds_arm.loc[per_ds_arm["arm"] == ref_arm].set_index("dataset")
    common = sorted(set(arm_df.index) & set(ref_df.index))
    if not common:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for ds in common:
        ra = arm_df.loc[ds]
        rr = ref_df.loc[ds]
        rows.append(
            {
                "dataset": ds,
                "bss_arm": float(ra["bss"]),
                "bss_ref": float(rr["bss"]),
                "dbss": float(ra["bss"] - rr["bss"]),
                "log_runtime_ratio": _safe_log_ratio(
                    float(ra["total_seconds"]), float(rr["total_seconds"])
                ),
                "peak_gpu_mib": float(ra["peak_gpu_mib"]),
                "peak_rss_mib": float(ra["peak_rss_mib"]),
                "n_test": int(ra["n_test"]) if pd.notna(ra["n_test"]) else 0,
                "n_channels": (
                    int(ra["n_channels"]) if pd.notna(ra["n_channels"]) else 1
                ),
                "is_irregular": _as_bool(ra["is_irregular"]),
                "median_length": (
                    float(ra["median_length"])
                    if pd.notna(ra["median_length"])
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


def _stats_summary(
    paired: pd.DataFrame,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Summarizes paired dataset rows with 95% and 99.2% bootstrap CIs."""
    if paired.empty:
        return {
            "n_datasets": 0,
            "mean_dbss": float("nan"),
            "median_dbss": float("nan"),
            "ci95": (float("nan"), float("nan")),
            "ci992": (float("nan"), float("nan")),
            "wins": 0,
            "runtime_ratio_gmr": float("nan"),
            "mean_peak_gpu_mib": float("nan"),
            "mean_peak_rss_mib": float("nan"),
        }
    vals = paired["dbss"].to_numpy(dtype=np.float64)
    ci95 = bootstrap_mean_ci(
        vals,
        low_q=ALPHA_95_CI[0],
        high_q=ALPHA_95_CI[1],
        n_boot=n_boot,
        seed=seed,
    )
    ci992 = bootstrap_mean_ci(
        vals,
        low_q=ALPHA_BONFERRONI_CI[0],
        high_q=ALPHA_BONFERRONI_CI[1],
        n_boot=n_boot,
        seed=seed,
    )
    gpu = paired["peak_gpu_mib"].to_numpy(dtype=np.float64)
    rss = paired["peak_rss_mib"].to_numpy(dtype=np.float64)
    return {
        "n_datasets": int(vals.size),
        "mean_dbss": float(np.mean(vals)),
        "median_dbss": float(np.median(vals)),
        "ci95": ci95,
        "ci992": ci992,
        "wins": int(np.sum(vals > 0.0)),
        "runtime_ratio_gmr": _geom_ratio(
            paired["log_runtime_ratio"].to_numpy(dtype=np.float64).tolist()
        ),
        "mean_peak_gpu_mib": (
            float(np.nanmean(gpu)) if np.isfinite(gpu).any() else float("nan")
        ),
        "mean_peak_rss_mib": (
            float(np.nanmean(rss)) if np.isfinite(rss).any() else float("nan")
        ),
    }


def _length_bucket(length: float) -> str:
    """Buckets median series length for descriptive breakdowns."""
    if not math.isfinite(length):
        return "unknown"
    if length < 64:
        return "<64"
    if length < 256:
        return "64-255"
    return ">=256"


def _channel_bucket(n_channels: int) -> str:
    """Buckets channel count for descriptive breakdowns."""
    if n_channels <= 1:
        return "1"
    if n_channels <= 4:
        return "2-4"
    return "5+"


def _descriptive_splits(
    paired: pd.DataFrame,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Computes descriptive breakdowns by irregularity, channels, and length."""
    if paired.empty:
        return {"by_irregularity": {}, "by_channels": {}, "by_length": {}}
    work = paired.copy()
    work["irr_bucket"] = work["is_irregular"].map(
        lambda flag: "irregular" if flag else "regular_tie"
    )
    work["ch_bucket"] = work["n_channels"].map(_channel_bucket)
    work["len_bucket"] = work["median_length"].map(_length_bucket)
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for out_key, col in (
        ("by_irregularity", "irr_bucket"),
        ("by_channels", "ch_bucket"),
        ("by_length", "len_bucket"),
    ):
        bucket_map: dict[str, dict[str, Any]] = {}
        for label, grp in work.groupby(col):
            bucket_map[str(label)] = _stats_summary(
                grp, n_boot=n_boot, seed=seed
            )
        out[out_key] = bucket_map
    return out


def _evaluate_candidate(
    arm: str,
    primary_df: pd.DataFrame,
    secondary_df: pd.DataFrame | None,
    baselines: Mapping[str, float],
    load_errors: Sequence[str],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluates one candidate arm against all 5 protocol rules."""
    primary_comp = _check_cls_completeness(
        primary_df, baselines, arm, REFERENCE_ARM
    )
    paired = _paired_dataset_frame(
        primary_df,
        baselines,
        arm,
        REFERENCE_ARM,
        expected_datasets=EXPECTED_PYRREGULAR_DATASETS,
    )
    one_sided, both_failed = _pair_errors_for_arm(
        primary_df, arm, REFERENCE_ARM
    )
    summary = _stats_summary(paired, n_boot=n_boot, seed=seed)
    if not paired.empty:
        sens_mask = paired["n_test"] >= MIN_SENSITIVITY_TEST_ROWS
        sens_df = paired.loc[sens_mask]
        excl_tiny = sorted(
            paired.loc[~sens_mask, "dataset"].astype(str).tolist()
        )
    else:
        sens_df = pd.DataFrame()
        excl_tiny = []
    sens_summary = _stats_summary(sens_df, n_boot=n_boot, seed=seed)
    sens = {
        "n_datasets": sens_summary["n_datasets"],
        "mean_dbss": sens_summary["mean_dbss"],
        "ci95": sens_summary["ci95"],
        "excluded_datasets": excl_tiny,
    }
    sec_comp = _check_cls_completeness(
        secondary_df, baselines, arm, REFERENCE_ARM
    )
    if secondary_df is not None and not secondary_df.empty:
        sec_paired = _paired_dataset_frame(
            secondary_df,
            baselines,
            arm,
            REFERENCE_ARM,
            expected_datasets=EXPECTED_PYRREGULAR_DATASETS,
        )
        sec_summary = _stats_summary(sec_paired, n_boot=n_boot, seed=seed)
        tabicl_check = {
            "checked": True,
            "complete": sec_comp["complete"],
            "n_datasets": sec_summary["n_datasets"],
            "mean_dbss": sec_summary["mean_dbss"],
            "ci95": sec_summary["ci95"],
            "missing_datasets": sec_comp["missing_datasets"],
            "incomplete_datasets": sec_comp["incomplete_datasets"],
            "failed_both_datasets": sec_comp["failed_both_datasets"],
            "missing_baselines": sec_comp["missing_baselines"],
            "reasons": sec_comp["reasons"],
            "passed": bool(
                sec_comp["complete"]
                and sec_summary["n_datasets"]
                == len(EXPECTED_PYRREGULAR_DATASETS)
                and math.isfinite(sec_summary["mean_dbss"])
                and sec_summary["mean_dbss"] > 0.0
            ),
        }
    else:
        tabicl_check = {
            "checked": False,
            "complete": False,
            "n_datasets": 0,
            "mean_dbss": float("nan"),
            "ci95": (float("nan"), float("nan")),
            "missing_datasets": sec_comp["missing_datasets"],
            "incomplete_datasets": sec_comp["incomplete_datasets"],
            "failed_both_datasets": sec_comp["failed_both_datasets"],
            "missing_baselines": sec_comp["missing_baselines"],
            "reasons": sec_comp["reasons"],
            "passed": False,
        }
    reasons: list[str] = []
    if load_errors:
        reasons.append(f"load_error datasets: {list(load_errors)}")
    if not primary_comp["complete"]:
        reasons.extend(primary_comp["reasons"])
    if one_sided:
        reasons.append(f"{len(one_sided)} one-sided error/missing pair(s)")
    n_ds = int(summary["n_datasets"])
    can_decide = (
        not load_errors
        and primary_comp["complete"]
        and n_ds == len(EXPECTED_PYRREGULAR_DATASETS)
    )
    ci95 = summary["ci95"]
    ci992 = summary["ci992"]
    adds_checks = (
        math.isfinite(summary["mean_dbss"])
        and summary["mean_dbss"] >= EFFECT_THRESHOLD
        and math.isfinite(ci992[0])
        and ci992[0] > 0.0
        and summary["wins"] > n_ds / 2.0
        and sens["n_datasets"] > 0
        and math.isfinite(sens["mean_dbss"])
        and sens["mean_dbss"] > 0.0
        and math.isfinite(sens["ci95"][0])
        and sens["ci95"][0] > 0.0
        and tabicl_check["checked"]
        and tabicl_check["complete"]
        and tabicl_check["passed"]
    )
    if can_decide and adds_checks:
        verdict = "adds"
    elif can_decide and math.isfinite(ci95[1]) and ci95[1] < EFFECT_THRESHOLD:
        verdict = "does_not_add"
    else:
        verdict = "undecided"
        if can_decide:
            if not (summary["mean_dbss"] >= EFFECT_THRESHOLD):
                reasons.append(
                    f"mean dBSS {summary['mean_dbss']:.4f} < {EFFECT_THRESHOLD}"
                )
            if not (math.isfinite(ci992[0]) and ci992[0] > 0.0):
                reasons.append(f"99.2% CI low {ci992[0]:.4f} <= 0")
            if not (summary["wins"] > n_ds / 2.0):
                reasons.append(f"wins {summary['wins']}/{n_ds} <= half")
            if not (
                sens["n_datasets"] > 0
                and math.isfinite(sens["mean_dbss"])
                and sens["mean_dbss"] > 0.0
                and math.isfinite(sens["ci95"][0])
                and sens["ci95"][0] > 0.0
            ):
                reasons.append("n_test>=30 sensitivity failed")
            if not tabicl_check["checked"]:
                reasons.append("tabicl check missing")
            elif not tabicl_check["complete"]:
                reasons.append(
                    f"tabicl incomplete: {'; '.join(tabicl_check['reasons'])}"
                )
            elif not tabicl_check["passed"]:
                reasons.append(
                    f"tabicl mean dBSS {tabicl_check['mean_dbss']:.4f} <= 0"
                )
    return {
        **summary,
        "verdict": verdict,
        "reasons": reasons,
        "completeness": primary_comp,
        "sens_n_test_ge_30": sens,
        "tabicl_check": tabicl_check,
        "one_sided_errors": one_sided,
        "both_failed": both_failed,
        "splits": _descriptive_splits(paired, n_boot=n_boot, seed=seed),
    }


def _summarize_classification(
    cls_df: pd.DataFrame,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Summarizes the PYRREGULAR main classification suite."""
    if cls_df.empty:
        return {"present": False}
    load_errors = sorted(
        cls_df.loc[
            (cls_df["arm_group"] == "load_error")
            | (cls_df["arm"] == "load_dataset"),
            "dataset",
        ]
        .astype(str)
        .unique()
        .tolist()
    )
    baselines, base_excluded = _baselines_from_df(cls_df)
    primary, secondary = _select_backends(cls_df)
    if primary is None:
        return {
            "present": True,
            "primary_backend": None,
            "secondary_backend": None,
            "load_errors": load_errors,
            "baseline_excluded": base_excluded,
            "n_irregular": 0,
            "n_regular": 0,
            "candidates": {},
            "noise_control": {},
            "standalone": {},
            "after_resample_diagnostic": {},
        }
    primary_df = cls_df.loc[cls_df["backend"] == primary].copy()
    irr_by_ds: dict[str, bool] = {}
    ok_irr = primary_df.loc[
        primary_df["status"] == "ok", ["dataset", "is_irregular"]
    ]
    for rec in ok_irr.to_dict(orient="records"):
        ds_name = str(rec["dataset"])
        flag = _as_bool(rec["is_irregular"])
        if ds_name in irr_by_ds and irr_by_ds[ds_name] != flag:
            raise ValueError(
                f"conflicting is_irregular values for dataset {ds_name!r}:"
                f" {irr_by_ds[ds_name]!r} vs {flag!r}"
            )
        irr_by_ds[ds_name] = flag
    n_irregular = sum(1 for flag in irr_by_ds.values() if flag)
    n_regular = sum(1 for flag in irr_by_ds.values() if not flag)
    secondary_df = (
        cls_df.loc[cls_df["backend"] == secondary].copy()
        if secondary is not None
        else None
    )
    candidates: dict[str, dict[str, Any]] = {}
    for arm in CANDIDATE_ARMS:
        candidates[arm] = _evaluate_candidate(
            arm,
            primary_df,
            secondary_df,
            baselines,
            load_errors,
            n_boot=n_boot,
            seed=seed,
        )
    noise_paired = _paired_dataset_frame(
        primary_df, baselines, NOISE_ARM, REFERENCE_ARM
    )
    noise_control = _stats_summary(noise_paired, n_boot=n_boot, seed=seed)
    standalone: dict[str, dict[str, Any]] = {}
    for arm in STANDALONE_ARMS:
        vs_stats = _paired_dataset_frame(
            primary_df, baselines, arm, REFERENCE_ARM
        )
        vs_120 = _paired_dataset_frame(primary_df, baselines, arm, "stats_120")
        bss_vals = (
            vs_stats["bss_arm"].to_numpy(dtype=np.float64)
            if not vs_stats.empty
            else np.array([], dtype=np.float64)
        )
        standalone[arm] = {
            "mean_bss": float(np.mean(bss_vals))
            if bss_vals.size
            else float("nan"),
            "median_bss": (
                float(np.median(bss_vals)) if bss_vals.size else float("nan")
            ),
            "vs_stats": _stats_summary(vs_stats, n_boot=n_boot, seed=seed),
            "vs_stats_120": _stats_summary(vs_120, n_boot=n_boot, seed=seed),
        }
    diag_paired = _paired_dataset_frame(
        primary_df,
        baselines,
        BOLT_ARM,
        AFTER_RESAMPLE_ARM,
        expected_datasets=EXPECTED_PYRREGULAR_DATASETS,
    )
    if not diag_paired.empty:
        diag_irr = diag_paired.loc[diag_paired["is_irregular"]].copy()
    else:
        diag_irr = pd.DataFrame()
    diag_stats = _stats_summary(diag_irr, n_boot=n_boot, seed=seed)
    after_diag = {
        **diag_stats,
        "n_irregular": int(diag_stats["n_datasets"]),
        "tabularizer_pre_resample_followup": bool(
            diag_stats["n_datasets"] > 0
            and math.isfinite(diag_stats["mean_dbss"])
            and diag_stats["mean_dbss"] >= EFFECT_THRESHOLD
            and math.isfinite(diag_stats["ci95"][0])
            and diag_stats["ci95"][0] > 0.0
        ),
    }
    return {
        "present": True,
        "primary_backend": primary,
        "secondary_backend": secondary,
        "load_errors": load_errors,
        "baseline_excluded": base_excluded,
        "n_irregular": n_irregular,
        "n_regular": n_regular,
        "candidates": candidates,
        "noise_control": noise_control,
        "standalone": standalone,
        "after_resample_diagnostic": after_diag,
    }


def _summarize_regression(
    reg_df: pd.DataFrame,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Summarizes the PLAsTiCC and ``fev-bench`` regression check suite."""
    if reg_df.empty:
        return {
            "present": False,
            "complete": False,
            "missing": ["regression check results missing"],
        }
    reg_load_errors = sorted(
        reg_df.loc[
            (reg_df["arm_group"] == "load_error")
            | (reg_df["arm"] == "load_dataset"),
            "dataset",
        ]
        .astype(str)
        .unique()
        .tolist()
    )
    primary, _ = _select_backends(reg_df)
    if primary is None:
        return {
            "present": True,
            "complete": False,
            "missing": ["no regression backend present"],
            "load_errors": reg_load_errors,
            "primary_backend": None,
            "plasticc": {},
            "fev_bench": {},
        }
    pdf = reg_df.loc[reg_df["backend"] == primary].copy()
    pdf["crps"] = pd.to_numeric(pdf["crps"], errors="coerce")
    pdf["source"] = pdf["source"].where(pdf["source"].notna(), "").astype(str)
    lookup: dict[tuple[str, str, int], tuple[str, float, str]] = {}
    for rec in pdf.to_dict(orient="records"):
        crps = _as_float(rec.get("crps"))
        lookup[(str(rec["dataset"]), str(rec["arm"]), int(rec["seed"]))] = (
            str(rec.get("status", "")),
            crps,
            str(rec.get("source", "")),
        )
    arms = list(CANDIDATE_ARMS)
    if NOISE_ARM in set(pdf["arm"].unique()):
        arms.append(NOISE_ARM)
    plasticc_out: dict[str, dict[str, Any]] = {}
    fev_out: dict[str, dict[str, Any]] = {}
    missing_reg: list[str] = []
    if reg_load_errors:
        missing_reg.append(
            f"regression load_error datasets: {_format_names(reg_load_errors)}"
        )
    for arm in arms:
        # PLAsTiCC: require all 3 seeds paired with finite positive CRPS.
        per_seed_rel: dict[int, float] = {}
        pl_missing_seeds: list[int] = []
        pl_arm_vals: list[float] = []
        pl_ref_vals: list[float] = []
        for sd in EXPECTED_SEEDS:
            ra = lookup.get(("plasticc_ddf", arm, sd))
            rr = lookup.get(("plasticc_ddf", REFERENCE_ARM, sd))
            ok_pair = (
                ra is not None
                and rr is not None
                and ra[0] == "ok"
                and rr[0] == "ok"
                and math.isfinite(ra[1])
                and math.isfinite(rr[1])
                and ra[1] > 0.0
                and rr[1] > 0.0
            )
            if not ok_pair:
                pl_missing_seeds.append(sd)
                continue
            assert ra is not None and rr is not None
            per_seed_rel[sd] = (ra[1] - rr[1]) / rr[1]
            pl_arm_vals.append(ra[1])
            pl_ref_vals.append(rr[1])
        pl_complete = not pl_missing_seeds and not reg_load_errors
        worsens_all = bool(
            pl_complete
            and all(
                rel > PLASTICC_DISAGREE_REL for rel in per_seed_rel.values()
            )
        )
        improves_all = bool(
            pl_complete
            and all(
                rel < -PLASTICC_DISAGREE_REL for rel in per_seed_rel.values()
            )
        )
        pl_logs = [
            _safe_log_ratio(av, rv)
            for av, rv in zip(pl_arm_vals, pl_ref_vals, strict=True)
        ]
        plasticc_out[arm] = {
            "complete": pl_complete,
            "missing_seeds": pl_missing_seeds,
            "per_seed_rel_diff": per_seed_rel,
            "worsens_all_seeds_2pct": worsens_all,
            "improves_all_seeds_2pct": improves_all,
            "n_targets": 1 if pl_arm_vals else 0,
            "mean_crps": (
                float(np.mean(pl_arm_vals)) if pl_arm_vals else float("nan")
            ),
            "stats_mean_crps": (
                float(np.mean(pl_ref_vals)) if pl_ref_vals else float("nan")
            ),
            "mean_log_ratio": (
                float(np.mean(pl_logs)) if pl_logs else float("nan")
            ),
            "gmr": _geom_ratio(pl_logs),
            "wins": sum(1 for lv in pl_logs if lv < 0.0),
        }
        if arm in CANDIDATE_ARMS and pl_missing_seeds:
            missing_reg.append(
                f"plasticc_ddf {arm} missing/failed seeds {pl_missing_seeds}"
            )

        # fev-bench: every task must be excluded on all 3 seeds or ok on all 3.
        excluded_tasks: list[str] = []
        missing_tasks: list[str] = []
        pair_rows: list[dict[str, Any]] = []
        for ds in EXPECTED_FEV_DATASETS:
            slug = ds.removeprefix("fev_bench/")
            all_excl = True
            all_ok = True
            arm_vals: list[float] = []
            ref_vals: list[float] = []
            src = _fev_bench.DATASETS[slug].source
            for sd in EXPECTED_SEEDS:
                ra = lookup.get((ds, arm, sd))
                rr = lookup.get((ds, REFERENCE_ARM, sd))
                if not (
                    ra is not None
                    and rr is not None
                    and ra[0] == "excluded"
                    and rr[0] == "excluded"
                ):
                    all_excl = False
                ok_pair = (
                    ra is not None
                    and rr is not None
                    and ra[0] == "ok"
                    and rr[0] == "ok"
                    and math.isfinite(ra[1])
                    and math.isfinite(rr[1])
                    and ra[1] > 0.0
                    and rr[1] > 0.0
                )
                if not ok_pair:
                    all_ok = False
                else:
                    assert ra is not None and rr is not None
                    arm_vals.append(ra[1])
                    ref_vals.append(rr[1])
                    if ra[2]:
                        src = ra[2]
            if all_excl:
                excluded_tasks.append(ds)
                continue
            if all_ok:
                lr = _safe_log_ratio(
                    float(np.mean(arm_vals)), float(np.mean(ref_vals))
                )
                if math.isfinite(lr):
                    pair_rows.append({"source": src, "log_ratio": lr})
                    continue
            missing_tasks.append(ds)
        fev_complete = (
            not missing_tasks and not reg_load_errors and bool(pair_rows)
        )
        if pair_rows:
            pf = pd.DataFrame(pair_rows)
            src_means = pf.groupby("source")["log_ratio"].mean()
            vals = src_means.to_numpy(dtype=np.float64)
            ci95 = bootstrap_mean_ci(
                vals,
                low_q=ALPHA_95_CI[0],
                high_q=ALPHA_95_CI[1],
                n_boot=n_boot,
                seed=seed,
            )
            fev_out[arm] = {
                "complete": fev_complete,
                "missing_tasks": missing_tasks,
                "excluded_tasks": excluded_tasks,
                "n_sources": int(vals.size),
                "n_tasks": int(len(pair_rows)),
                "dropped_nonpositive": 0,
                "mean_log_ratio": float(np.mean(vals)),
                "gmr": float(math.exp(float(np.mean(vals)))),
                "ci95": ci95,
                "wins": int(np.sum(vals < 0.0)),
            }
        else:
            fev_out[arm] = {
                "complete": False,
                "missing_tasks": missing_tasks,
                "excluded_tasks": excluded_tasks,
                "n_sources": 0,
                "n_tasks": 0,
                "dropped_nonpositive": 0,
                "mean_log_ratio": float("nan"),
                "gmr": float("nan"),
                "ci95": (float("nan"), float("nan")),
                "wins": 0,
            }
        if arm in CANDIDATE_ARMS and (missing_tasks or not pair_rows):
            detail = (
                _format_names(missing_tasks)
                if missing_tasks
                else "no completed non-excluded tasks"
            )
            missing_reg.append(
                f"fev_bench {arm} incomplete ({len(missing_tasks)} missing): "
                f"{detail}"
            )
    reg_complete = not reg_load_errors and all(
        plasticc_out[arm]["complete"] and fev_out[arm]["complete"]
        for arm in CANDIDATE_ARMS
    )
    return {
        "present": True,
        "complete": reg_complete,
        "missing": missing_reg,
        "load_errors": reg_load_errors,
        "primary_backend": primary,
        "plasticc": plasticc_out,
        "fev_bench": fev_out,
    }


def _decide_next_step(
    cls_summary: Mapping[str, Any],
    reg_summary: Mapping[str, Any],
) -> tuple[str, list[str], bool, list[str], list[str]]:
    """Computes overall ``next_step`` following the issue #953 protocol."""
    if not reg_summary.get("present") or not reg_summary.get("complete"):
        missing = list(reg_summary.get("missing", ()))
        if not missing:
            missing = ["regression check incomplete or missing"]
        return "undecided", [], False, [], missing
    candidates: Mapping[str, Any] = cls_summary.get("candidates", {})
    adds_nets = [
        arm
        for arm in NETWORK_CANDIDATES
        if candidates.get(arm, {}).get("verdict") == "adds"
    ]
    adds_cls = [
        arm
        for arm in CLASSICAL_CANDIDATES
        if candidates.get(arm, {}).get("verdict") == "adds"
    ]
    all_no = bool(candidates) and all(
        candidates.get(arm, {}).get("verdict") == "does_not_add"
        for arm in CANDIDATE_ARMS
    )
    disagreements: list[str] = []
    fev_map: Mapping[str, Any] = reg_summary.get("fev_bench", {})
    pl_map: Mapping[str, Any] = reg_summary.get("plasticc", {})
    for arm in CANDIDATE_ARMS:
        verdict = candidates.get(arm, {}).get("verdict")
        fev = fev_map.get(arm)
        if fev:
            ci_low, ci_high = fev["ci95"]
            if verdict == "adds" and math.isfinite(ci_low) and ci_low > 0.0:
                disagreements.append(
                    f"{arm} adds in classification but worsens fev_bench"
                    f" (log-ratio 95% CI [{ci_low:.4f}, {ci_high:.4f}])"
                )
            elif (
                verdict == "does_not_add"
                and math.isfinite(ci_high)
                and ci_high < 0.0
            ):
                disagreements.append(
                    f"{arm} does_not_add in classification but improves"
                    f" fev_bench (log-ratio 95% CI [{ci_low:.4f},"
                    f" {ci_high:.4f}])"
                )
        pl = pl_map.get(arm)
        if pl and pl.get("complete"):
            pct = ", ".join(
                f"s{sd}:{100.0 * rel:+.2f}%"
                for sd, rel in sorted(pl.get("per_seed_rel_diff", {}).items())
            )
            if verdict == "adds" and pl.get("worsens_all_seeds_2pct"):
                disagreements.append(
                    f"{arm} adds in classification but worsens PLAsTiCC CRPS"
                    f" by >2% in all 3 seeds ({pct})"
                )
            elif verdict == "does_not_add" and pl.get(
                "improves_all_seeds_2pct"
            ):
                disagreements.append(
                    f"{arm} does_not_add in classification but improves"
                    f" PLAsTiCC CRPS by >2% in all 3 seeds ({pct})"
                )
    if disagreements:
        return (
            "defer_to_maintainer_regression_disagreement",
            [*adds_nets, *adds_cls],
            True,
            disagreements,
            [],
        )
    if adds_nets:
        return (
            "run_layers_and_pooling_for_winning_networks",
            adds_nets,
            False,
            [],
            [],
        )
    if adds_cls:
        return "propose_stats_plus_classical_default", adds_cls, False, [], []
    if all_no:
        return "propose_statistics_default", [], False, [], []
    return "undecided", [], False, [], []


def summarize(
    csv_paths: pathlib.Path | Sequence[pathlib.Path],
    *,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Summarizes one or more ``time_combinations.py`` result CSV files.

    Args:
        csv_paths: Single CSV path or sequence of CSV paths from compatible
            runs (for example, TabPFN, TabICL, and regression check CSVs).
        n_boot: Number of dataset/source bootstrap resamples.
        seed: Explicit NumPy RNG seed.

    Returns:
        Dictionary containing classification results, regression checks,
        descriptive breakdowns, observation-time diagnostic, and ``next_step``.
    """
    paths = (
        [pathlib.Path(csv_paths)]
        if isinstance(csv_paths, (str, pathlib.Path))
        else [pathlib.Path(p) for p in csv_paths]
    )
    _check_cross_file_manifests(paths)
    frames = [pd.read_csv(path) for path in paths]
    combined = (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    )
    deduped = _dedupe_rows(combined)
    cls_df = (
        deduped.loc[deduped["suite"] == "pyrregular"].copy()
        if not deduped.empty
        else pd.DataFrame()
    )
    reg_df = (
        deduped.loc[deduped["suite"] == "regression"].copy()
        if not deduped.empty
        else pd.DataFrame()
    )
    cls_summary = _summarize_classification(cls_df, n_boot=n_boot, seed=seed)
    reg_summary = _summarize_regression(reg_df, n_boot=n_boot, seed=seed)
    next_step, winners, reg_disagrees, dis_reasons, next_reasons = (
        _decide_next_step(cls_summary, reg_summary)
    )
    return {
        "paths": [str(p) for p in paths],
        "classification": cls_summary,
        "regression": reg_summary,
        "next_step": next_step,
        "next_step_reasons": next_reasons,
        "winners": winners,
        "regression_disagrees": reg_disagrees,
        "disagreement_reasons": dis_reasons,
    }


def print_summary(result: Mapping[str, Any]) -> None:
    """Prints a compact human-readable report of :func:`summarize` output."""
    print(f"Summary for: {', '.join(result.get('paths', ()))}")
    cls_s = result.get("classification", {})
    if cls_s.get("present"):
        primary_b = cls_s.get("primary_backend")
        secondary_b = cls_s.get("secondary_backend")
        print(
            f"\nPYRREGULAR classification (primary={primary_b},"
            f" secondary={secondary_b},"
            f" irregular={cls_s.get('n_irregular', 0)},"
            f" regular={cls_s.get('n_regular', 0)})"
        )
        if cls_s.get("load_errors"):
            print(f"  load_errors: {', '.join(cls_s['load_errors'])}")
        if cls_s.get("baseline_excluded"):
            print(
                f"  baseline_excluded: {', '.join(cls_s['baseline_excluded'])}"
            )
        print(
            f"  {'arm':14s} {'n':>3s} {'mean':>8s} {'95% CI':>19s}"
            f" {'99.2% CI':>19s} {'wins':>6s} {'verdict':>13s}"
        )
        for arm in CANDIDATE_ARMS:
            c = cls_s.get("candidates", {}).get(arm, {})
            if not c:
                continue
            ci95 = c["ci95"]
            ci992 = c["ci992"]
            print(
                f"  {arm:14s} {c['n_datasets']:3d} {c['mean_dbss']:+8.4f}"
                f" [{ci95[0]:+7.4f}, {ci95[1]:+7.4f}]"
                f" [{ci992[0]:+7.4f}, {ci992[1]:+7.4f}]"
                f" {c['wins']:2d}/{c['n_datasets']:<3d} {c['verdict']:>13s}"
            )
            if c.get("reasons"):
                print(f"    reasons: {'; '.join(c['reasons'])}")
        nc = cls_s.get("noise_control", {})
        if nc and nc.get("n_datasets", 0) > 0:
            print(
                f"  noise_control: n={nc['n_datasets']}"
                f" mean={nc['mean_dbss']:+.4f}"
                f" 95%=[{nc['ci95'][0]:+.4f}, {nc['ci95'][1]:+.4f}]"
                f" wins={nc['wins']}/{nc['n_datasets']}"
            )
        diag = cls_s.get("after_resample_diagnostic", {})
        if diag:
            if diag.get("n_datasets", 0) > 0:
                print(
                    "  pre_vs_post_resample (irregular):"
                    f" n={diag['n_datasets']}"
                    f" mean={diag['mean_dbss']:+.4f}"
                    f" 95%=[{diag['ci95'][0]:+.4f}, {diag['ci95'][1]:+.4f}]"
                    f" followup={diag['tabularizer_pre_resample_followup']}"
                )
            else:
                print(
                    "  pre_vs_post_resample (irregular): n=0"
                    f" followup={diag['tabularizer_pre_resample_followup']}"
                )
    reg_s = result.get("regression", {})
    if reg_s.get("present"):
        print(
            f"\nRegression check (primary={reg_s.get('primary_backend')},"
            f" complete={reg_s.get('complete')})"
        )
        for item in reg_s.get("missing", ()):
            print(f"  missing: {item}")
        for arm, row in sorted(reg_s.get("plasticc", {}).items()):
            pct = ", ".join(
                f"s{sd}:{100.0 * rel:+.2f}%"
                for sd, rel in sorted(row.get("per_seed_rel_diff", {}).items())
            )
            suffix = f", {pct}" if pct else ""
            print(
                f"  plasticc {arm:14s}: CRPS={row['mean_crps']:.4f}"
                f" (stats={row['stats_mean_crps']:.4f}, GMR={row['gmr']:.4f},"
                f" complete={row['complete']}{suffix})"
            )
        for arm, row in sorted(reg_s.get("fev_bench", {}).items()):
            ci = row["ci95"]
            print(
                f"  fev_bench {arm:13s}: sources={row['n_sources']}"
                f" tasks={row['n_tasks']}"
                f" GMR={row['gmr']:.4f}"
                f" log95=[{ci[0]:+.4f}, {ci[1]:+.4f}]"
                f" wins={row['wins']}/{row['n_sources']}"
                f" complete={row['complete']}"
            )
    print(f"\nnext_step: {result.get('next_step')}")
    for reason in result.get("next_step_reasons", ()):
        print(f"  next_step reason: {reason}")
    if result.get("winners"):
        print(f"winners: {', '.join(result['winners'])}")
    if result.get("disagreement_reasons"):
        for reason in result["disagreement_reasons"]:
            print(f"  disagreement: {reason}")
