# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Canonical-source pooling and decision rules for ``forecast_suites.py``.

Implements the confirmatory replication protocol for GIFT-Eval and Chronos
Benchmark II:

* Collapses related raw sources (``m4_*``, ``ett*``, ``bitbrains_*``,
  ``bizitobs_*``, and cross-suite Monash repeats) into canonical sources.
* Applies per-network training-data overlap gating with strict primary-source
  provenance (unverified networks remain ``"descriptive_only"``).
* Averages ``log(CRPS(arm) / CRPS(stats))`` strictly
  ``seeds -> targets -> configs -> canonical sources`` in ``float64`` using
  ``_common.paired_bootstrap_ci`` with Bonferroni adjustment over all
  evaluated network arms (``0.05 / len(network_arms)``), plus unadjusted
  per-suite 95% CIs.
* When both ``stats+<net>`` and ``pretrained:<net>`` are present for the same
  network, also computes direct paired ``combo_vs_alone``
  (``stats+<net> / pretrained:<net>``) GMRs and unadjusted 95% CIs (pooled,
  per-suite, and TabICL).
* Emits one of four verdicts per network arm: ``"replicates"``,
  ``"does_not_replicate"``, ``"mixed"``, or ``"descriptive_only"``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import pathlib
from typing import Any

import _common
import numpy as np
import pandas as pd

from lazy import _gift_eval

REFERENCE_ARM = "stats"
CONTROL_ARM = "stats+noise"
DEFAULT_BASELINE_ARM = "pretrained:chronos-t5-tiny"
BRIDGE_ARM = "classical_statistics_pca120"
NON_NETWORK_ARMS = frozenset(
    {
        "seasonal_naive",
        "tabular",
        REFERENCE_ARM,
        CONTROL_ARM,
        BRIDGE_ARM,
    }
)
DECIDING_BACKEND = "tabpfn"
AGREEMENT_BACKEND = "tabicl"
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
MIN_CLEAN_SOURCES = 8
MAX_OOM_SOURCE_FRAC = 0.05
MIN_GAIN_GMR = 0.99
MIN_CRPS_REL = 1e-12

FEV_OVERLAP_SOURCES: frozenset[str] = frozenset(
    {"ett", "jena_weather", "bizitobs", "monash_fred_md"}
)

_CHRONOS_GIFT_IN_DOMAIN: frozenset[str] = frozenset(
    _gift_eval._IN_DOMAIN_CHRONOS  # noqa: SLF001 - shared task metadata.
)
_CHRONOS_V1_ENTRY: dict[str, dict[str, Any]] = {
    "gift_eval": {
        "verified": True,
        "in_domain_sources": _CHRONOS_GIFT_IN_DOMAIN,
        "source": "arXiv:2403.07815 (zero-shot.yaml / in-domain.yaml)",
    },
    "chronos": {
        "verified": True,
        "in_domain_sources": frozenset(),
        "source": "arXiv:2403.07815 (zero-shot.yaml)",
    },
}
_UNVERIFIED_ENTRY: dict[str, dict[str, Any]] = {
    "gift_eval": {
        "verified": False,
        "in_domain_sources": frozenset(),
        "source": "not verified",
    },
    "chronos": {
        "verified": False,
        "in_domain_sources": frozenset(),
        "source": "not verified",
    },
}
NETWORK_OVERLAP_REGISTRY: dict[str, dict[str, dict[str, Any]]] = {
    "chronos-t5-tiny": _CHRONOS_V1_ENTRY,
    "chronos-t5-mini": _CHRONOS_V1_ENTRY,
    "chronos-t5-small": _CHRONOS_V1_ENTRY,
    "chronos-bolt-small": _CHRONOS_V1_ENTRY,
    "chronos-2": {
        "gift_eval": {
            "verified": False,
            "in_domain_sources": frozenset(),
            "source": "arXiv:2510.15821 (per-task mapping not verified)",
        },
        "chronos": {
            "verified": True,
            "in_domain_sources": frozenset(),
            "source": "arXiv:2510.15821 (held-out zero-shot)",
        },
    },
    "timesfm-2.5-200m": _UNVERIFIED_ENTRY,
    "timesfm-2.0-500m": _UNVERIFIED_ENTRY,
    "timesfm-3.0": _UNVERIFIED_ENTRY,
    "tirex": _UNVERIFIED_ENTRY,
    "t0-gamma": _UNVERIFIED_ENTRY,
}

_CANONICAL_EXACT: dict[str, str] = {
    "ett": "ett",
    "ett1": "ett",
    "ett2": "ett",
    "monash_car_parts": "car_parts",
    "monash_covid_deaths": "covid_deaths",
    "monash_hospital": "hospital",
}


def canonical_source(raw_source: str) -> str:
    """Maps a raw GIFT-Eval or Chronos II source label to its canonical name.

    Args:
        raw_source: Raw source label from ``_gift_eval`` or ``_chronos_bench``.

    Returns:
        Collapsed canonical source identifier used as the cluster unit.
    """
    if raw_source in _CANONICAL_EXACT:
        return _CANONICAL_EXACT[raw_source]
    if raw_source == "m4" or raw_source.startswith("m4_"):
        return "m4"
    if raw_source.startswith("bitbrains_"):
        return "bitbrains"
    if raw_source.startswith("bizitobs_"):
        return "bizitobs"
    return raw_source


def arm_network(arm: str) -> str | None:
    """Returns the pretrained network name carried by ``arm``, or ``None``."""
    if arm in NON_NETWORK_ARMS:
        return None
    if arm.startswith("pretrained:"):
        return arm.partition(":")[2] or None
    if arm.startswith("stats+"):
        suffix = arm.partition("+")[2]
        return None if suffix == "noise" else (suffix or None)
    return None


def task_overlap_status(
    arm: str,
    suite: str,
    raw_source: str,
    canon_source: str | None = None,
    *,
    overlap_registry: Mapping[str, Mapping[str, Mapping[str, Any]]]
    | None = None,
) -> str:
    """Classifies a task's independence status for ``arm``.

    Returns:
        One of ``"fev_overlap"``, ``"in_domain"``, ``"not_verified"``, or
        ``"clean"``.
    """
    canon = (
        canon_source
        if canon_source is not None
        else canonical_source(raw_source)
    )
    if canon in FEV_OVERLAP_SOURCES:
        return "fev_overlap"
    net = arm_network(arm)
    if net is None:
        return "clean"
    registry = (
        NETWORK_OVERLAP_REGISTRY
        if overlap_registry is None
        else overlap_registry
    )
    net_entry = registry.get(net)
    if net_entry is None:
        return "not_verified"
    suite_entry = net_entry.get(suite)
    if suite_entry is None or not bool(suite_entry.get("verified", False)):
        return "not_verified"
    in_domain = suite_entry.get("in_domain_sources", frozenset())
    if raw_source in in_domain or canon in in_domain:
        return "in_domain"
    return "clean"


def _normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes optional columns and deduplicates via keep-last-row."""
    work = df.copy()
    defaults: dict[str, Any] = {
        "version": "",
        "params": "{}",
        "status": "ok",
        "suite": "",
        "term": "short",
        "domain": "",
        "source": "",
        "canonical_source": "",
        "is_multivariate": False,
        "error": "",
    }
    for col, val in defaults.items():
        if col not in work.columns:
            work[col] = val
    for col in (
        "dataset",
        "target",
        "arm",
        "backend",
        "version",
        "params",
        "status",
        "suite",
        "term",
        "domain",
        "source",
        "canonical_source",
    ):
        work[col] = work[col].fillna("").astype(str)
    work["error"] = work["error"].fillna("").astype(str)
    work["seed"] = pd.to_numeric(work["seed"], errors="raise").astype(int)
    missing_canon = work["canonical_source"] == ""
    if bool(missing_canon.any()):
        work.loc[missing_canon, "canonical_source"] = [
            canonical_source(s)
            for s in work.loc[missing_canon, "source"].tolist()
        ]
    work["is_multivariate"] = work["is_multivariate"].map(
        lambda v: (
            v
            if isinstance(v, bool)
            else str(v).strip().lower() in ("true", "1", "yes")
        )
    )
    for col in (
        "crps",
        "scaled_crps",
        "cde_loss",
        "nll",
        "rmse",
        "scale",
        "encode_seconds",
        "fit_seconds",
        "score_seconds",
        "encode_peak_gpu_mib",
        "peak_gpu_mib",
    ):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
    return _common.keep_last_rows(work, KEY_COLUMNS)


def _valid_ok(df: pd.DataFrame) -> pd.DataFrame:
    """Filters to ``status == 'ok'`` rows above the unit-free CRPS floor."""
    sub = df.loc[df["status"] == "ok"].copy()
    if sub.empty:
        return sub
    crps = sub["crps"].to_numpy(dtype=np.float64)
    scale = (
        sub["scale"].to_numpy(dtype=np.float64)
        if "scale" in sub.columns
        else np.full(len(sub), np.nan, dtype=np.float64)
    )
    floor = np.where(np.isfinite(scale), MIN_CRPS_REL * np.abs(scale), 0.0)
    keep = np.isfinite(crps) & (crps > floor)
    return sub.loc[keep].copy()


def _is_oom_row(row: Mapping[str, Any]) -> bool:
    """Returns whether a deduplicated row represents an OOM exclusion."""
    status = str(row.get("status", ""))
    if status == "oom":
        return True
    if status == "error":
        return _common.is_oom_error(str(row.get("error", "")))
    return False


def _empty_paired(missing: int, alpha: float) -> dict[str, Any]:
    """Builds an empty paired log-ratio summary record."""
    return {
        "n_paired": 0,
        "n_tasks": 0,
        "n_sources": 0,
        "missing_keys": missing,
        "mean_log_ratio": float("nan"),
        "gmr": float("nan"),
        "task_gmr": float("nan"),
        "ci_alpha": float(alpha),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "source_win_rate": float("nan"),
        "task_win_rate": float("nan"),
        "per_source": {},
    }


def _paired_vs_ref(
    arm_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    expected_keys: set[tuple[str, str, int]],
    *,
    alpha: float,
    n_boot: int,
    seed: int,
    broadcast_seed: bool = False,
) -> dict[str, Any]:
    """Computes source-clustered paired CRPS log-ratio stats against ``ref``."""
    keys = ["dataset", "target", "seed"]
    if arm_df.empty or ref_df.empty:
        return _empty_paired(len(expected_keys), alpha)
    keep_arm = ["dataset", "target", "seed", "crps", "canonical_source"]
    if broadcast_seed:
        sn_unique = arm_df.drop_duplicates(
            subset=["dataset", "target"], keep="last"
        )[["dataset", "target", "crps"]]
        merged = sn_unique.merge(
            ref_df[keep_arm],
            on=["dataset", "target"],
            suffixes=("_arm", "_ref"),
        )
    else:
        merged = arm_df[keys + ["crps"]].merge(
            ref_df[keep_arm], on=keys, suffixes=("_arm", "_ref")
        )
    if merged.empty:
        return _empty_paired(len(expected_keys), alpha)
    merged["log_ratio"] = np.log(
        merged["crps_arm"].to_numpy(dtype=np.float64)
        / merged["crps_ref"].to_numpy(dtype=np.float64)
    )
    paired_keys = {
        (str(r["dataset"]), str(r["target"]), int(r["seed"]))
        for r in merged[keys].to_dict(orient="records")
    }
    missing = len(expected_keys - paired_keys)
    by_target = merged.groupby(
        ["dataset", "canonical_source", "target"], as_index=False
    )["log_ratio"].mean()
    by_task = by_target.groupby(
        ["dataset", "canonical_source"], as_index=False
    )["log_ratio"].mean()
    by_source = by_task.groupby("canonical_source", as_index=False)[
        "log_ratio"
    ].mean()
    src_vals = by_source["log_ratio"].to_numpy(dtype=np.float64)
    lo_log, hi_log = _common.paired_bootstrap_ci(
        src_vals, n_boot=n_boot, seed=seed, alpha=alpha
    )
    mean_log = float(np.mean(src_vals))
    per_source = {
        str(r["canonical_source"]): float(math.exp(float(r["log_ratio"])))
        for r in by_source.to_dict(orient="records")
    }
    return {
        "n_paired": len(paired_keys),
        "n_tasks": len(by_task),
        "n_sources": len(by_source),
        "missing_keys": missing,
        "mean_log_ratio": mean_log,
        "gmr": float(math.exp(mean_log)),
        "task_gmr": float(math.exp(float(by_task["log_ratio"].mean()))),
        "ci_alpha": float(alpha),
        "ci_low": float(math.exp(lo_log))
        if math.isfinite(lo_log)
        else float("nan"),
        "ci_high": float(math.exp(hi_log))
        if math.isfinite(hi_log)
        else float("nan"),
        "source_win_rate": float(np.mean(src_vals < 0.0)),
        "task_win_rate": float(np.mean(by_task["log_ratio"] < 0.0)),
        "per_source": per_source,
    }


def _expected_keys_and_oom(
    df: pd.DataFrame,
    *,
    arm: str,
    overlap_registry: Mapping[str, Mapping[str, Mapping[str, Any]]] | None,
) -> tuple[pd.DataFrame, set[str], set[str], set[tuple[str, str, int]]]:
    """Splits a short-term model slice into clean rows, OOM sources, keys."""
    statuses = [
        task_overlap_status(
            arm,
            str(r["suite"]),
            str(r["source"]),
            str(r["canonical_source"]),
            overlap_registry=overlap_registry,
        )
        for r in df.to_dict(orient="records")
    ]
    work = df.copy()
    work["_overlap"] = statuses
    clean = work.loc[work["_overlap"] == "clean"].copy()
    active_clean = clean.loc[
        (clean["status"] != "excluded") & (clean["arm"] != "load_error")
    ]
    all_clean_sources = set(active_clean["canonical_source"].astype(str))
    oom_mask = [
        _is_oom_row(r)
        for r in active_clean.loc[active_clean["arm"] == arm].to_dict(
            orient="records"
        )
    ]
    oom_sources = set(
        active_clean.loc[active_clean["arm"] == arm]
        .loc[oom_mask, "canonical_source"]
        .astype(str)
    )
    non_oom_clean = active_clean.loc[
        ~active_clean["canonical_source"].isin(oom_sources)
    ]
    expected_keys = {
        (str(r["dataset"]), str(r["target"]), int(r["seed"]))
        for r in non_oom_clean.to_dict(orient="records")
    }
    return work, all_clean_sources, oom_sources, expected_keys


def _secondary_metrics(arm_ok: pd.DataFrame) -> dict[str, float]:
    """Aggregates secondary score, runtime, and peak GPU metrics."""
    out: dict[str, float] = {}
    for col in (
        "scaled_crps",
        "cde_loss",
        "nll",
        "rmse",
        "encode_seconds",
        "fit_seconds",
        "score_seconds",
    ):
        out[col] = (
            float(arm_ok[col].mean())
            if col in arm_ok.columns and not arm_ok.empty
            else float("nan")
        )
    for col in ("encode_peak_gpu_mib", "peak_gpu_mib"):
        out[col] = (
            float(arm_ok[col].max())
            if col in arm_ok.columns and not arm_ok.empty
            else float("nan")
        )
    return out


def _backend_slice(dedup: pd.DataFrame, backend: str) -> pd.DataFrame:
    """Returns deduplicated rows belonging to ``backend``."""
    return dedup.loc[dedup["backend"] == backend].copy()


def _decide_verdict(
    *,
    has_load_errors: bool,
    missing_non_oom: int,
    oom_source_frac: float,
    n_clean_sources: int,
    min_clean_sources: int,
    pooled: Mapping[str, Any],
    vs_control: Mapping[str, Any],
    suite_stats: Mapping[str, Mapping[str, Any]],
    tabicl_pooled: Mapping[str, Any] | None,
) -> tuple[str, bool, list[str]]:
    """Evaluates the pre-registered 4-branch confirmatory verdict."""
    reasons: list[str] = []
    if has_load_errors:
        reasons.append("load_error task(s) present")
    if missing_non_oom > 0:
        reasons.append(f"{missing_non_oom} missing non-OOM key(s)")
    if (
        math.isfinite(oom_source_frac)
        and oom_source_frac >= MAX_OOM_SOURCE_FRAC
    ):
        reasons.append(
            f"OOM-excluded clean source fraction {oom_source_frac:.1%} "
            f">= {MAX_OOM_SOURCE_FRAC:.0%}"
        )
    if n_clean_sources < min_clean_sources:
        reasons.append(
            f"{n_clean_sources} verified clean canonical source(s) "
            f"< {min_clean_sources}"
        )
    if tabicl_pooled is None or tabicl_pooled["n_sources"] == 0:
        reasons.append("missing TabICL sign-agreement results")
    if reasons:
        return "descriptive_only", False, reasons

    ci_lo = float(pooled["ci_low"])
    ci_hi = float(pooled["ci_high"])
    gmr = float(pooled["gmr"])
    win_rate = float(pooled["source_win_rate"])
    ctrl_log = float(vs_control["mean_log_ratio"])
    assert tabicl_pooled is not None  # noqa: GS003 - guarded above.
    tabicl_log = float(tabicl_pooled["mean_log_ratio"])

    suite_blocks = [
        suite
        for suite, st in sorted(suite_stats.items())
        if st["n_sources"] > 0
        and math.isfinite(st["ci_low"])
        and float(st["ci_low"]) > 1.0
    ]
    if math.isfinite(ci_lo) and ci_lo > 1.0:
        return (
            "does_not_replicate",
            True,
            ["TabPFN pooled Bonferroni CI wholly > 1.0"],
        )

    mixed_reasons: list[str] = []
    if suite_blocks:
        mixed_reasons.append(
            f"suite CI wholly > 1.0: {', '.join(suite_blocks)}"
        )
    if not (math.isfinite(gmr) and gmr <= MIN_GAIN_GMR):
        mixed_reasons.append(f"GMR {gmr:.4f} > {MIN_GAIN_GMR:.2f}")
    if not (math.isfinite(ci_hi) and ci_hi < 1.0):
        mixed_reasons.append(
            f"Bonferroni CI [{ci_lo:.4f}, {ci_hi:.4f}] crosses 1.0"
        )
    if not (math.isfinite(win_rate) and win_rate > 0.5):
        mixed_reasons.append(f"source win rate {win_rate:.1%} <= 50%")
    if not (math.isfinite(ctrl_log) and ctrl_log < 0.0):
        mixed_reasons.append(
            f"does not beat {CONTROL_ARM} (log ratio {ctrl_log:.4f})"
        )
    if not (math.isfinite(tabicl_log) and tabicl_log < 0.0):
        mixed_reasons.append(
            f"TabICL disagrees in sign (log ratio {tabicl_log:.4f})"
        )
    if mixed_reasons:
        return "mixed", bool(suite_blocks), mixed_reasons
    return (
        "replicates",
        False,
        ["all confirmatory replication criteria met"],
    )


def _split_breakdown(
    arm_ok: pd.DataFrame,
    ref_ok: pd.DataFrame,
    column: str,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Computes non-deciding paired GMR breakdown grouped by ``column``."""
    out: dict[str, dict[str, Any]] = {}
    if column not in ref_ok.columns:
        return out
    values = sorted({str(v) for v in ref_ok[column].unique() if str(v) != ""})
    for val in values:
        r_sub = ref_ok.loc[ref_ok[column].astype(str) == val]
        a_sub = arm_ok.loc[arm_ok[column].astype(str) == val]
        exp_keys = {
            (str(r["dataset"]), str(r["target"]), int(r["seed"]))
            for r in r_sub.to_dict(orient="records")
        }
        out[val] = _paired_vs_ref(
            a_sub, r_sub, exp_keys, alpha=0.05, n_boot=n_boot, seed=seed
        )
    return out


def _pair_combo_vs_alone_slice(
    short_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    combo_arm: str,
    alone_arm: str,
    *,
    n_boot: int,
    seed: int,
    overlap_registry: Mapping[str, Mapping[str, Mapping[str, Any]]] | None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Computes paired ``stats+<net> / pretrained:<net>`` on one backend."""
    c_tag, _, c_oom, _ = _expected_keys_and_oom(
        short_df, arm=combo_arm, overlap_registry=overlap_registry
    )
    a_tag, _, a_oom, _ = _expected_keys_and_oom(
        short_df, arm=alone_arm, overlap_registry=overlap_registry
    )
    clean_ds = set(
        c_tag.loc[c_tag["_overlap"] == "clean", "dataset"].astype(str)
    ) & set(a_tag.loc[a_tag["_overlap"] == "clean", "dataset"].astype(str))
    oom_src = c_oom | a_oom
    active_clean = c_tag.loc[
        (c_tag["_overlap"] == "clean")
        & (c_tag["dataset"].isin(clean_ds))
        & (c_tag["status"] != "excluded")
        & (c_tag["arm"] != "load_error")
        & (~c_tag["canonical_source"].astype(str).isin(oom_src))
    ]
    exp_keys = {
        (str(r["dataset"]), str(r["target"]), int(r["seed"]))
        for r in active_clean.to_dict(orient="records")
    }
    combo_ok = valid_df.loc[
        (valid_df["arm"] == combo_arm)
        & (valid_df["dataset"].isin(clean_ds))
        & (~valid_df["canonical_source"].astype(str).isin(oom_src))
    ]
    alone_ok = valid_df.loc[
        (valid_df["arm"] == alone_arm)
        & (valid_df["dataset"].isin(clean_ds))
        & (~valid_df["canonical_source"].astype(str).isin(oom_src))
    ]
    pooled = _paired_vs_ref(
        combo_ok, alone_ok, exp_keys, alpha=0.05, n_boot=n_boot, seed=seed
    )
    suites: dict[str, dict[str, Any]] = {}
    for suite in ("gift_eval", "chronos"):
        c_suite = combo_ok.loc[combo_ok["suite"] == suite]
        a_suite = alone_ok.loc[alone_ok["suite"] == suite]
        suite_keys = {
            (str(r["dataset"]), str(r["target"]), int(r["seed"]))
            for r in a_suite.to_dict(orient="records")
        }
        suites[suite] = _paired_vs_ref(
            c_suite, a_suite, suite_keys, alpha=0.05, n_boot=n_boot, seed=seed
        )
    return pooled, suites


def _summarize_combo_vs_alone(
    all_arms: Sequence[str],
    pfn_short: pd.DataFrame,
    pfn_valid: pd.DataFrame,
    icl_short: pd.DataFrame,
    icl_valid: pd.DataFrame,
    *,
    n_boot: int,
    seed: int,
    overlap_registry: Mapping[str, Mapping[str, Mapping[str, Any]]] | None,
) -> dict[str, dict[str, Any]]:
    """Builds direct paired ``stats+<net>`` vs ``pretrained:<net>`` records."""
    arm_set = set(all_arms)
    out: dict[str, dict[str, Any]] = {}
    for combo_arm in all_arms:
        if not combo_arm.startswith("stats+") or combo_arm == CONTROL_ARM:
            continue
        net = combo_arm.partition("+")[2]
        alone_arm = f"pretrained:{net}"
        if not net or alone_arm not in arm_set:
            continue
        pooled, suites = _pair_combo_vs_alone_slice(
            pfn_short,
            pfn_valid,
            combo_arm,
            alone_arm,
            n_boot=n_boot,
            seed=seed,
            overlap_registry=overlap_registry,
        )
        tabicl_pooled: dict[str, Any] | None = None
        if not icl_short.empty:
            tabicl_pooled, _ = _pair_combo_vs_alone_slice(
                icl_short,
                icl_valid,
                combo_arm,
                alone_arm,
                n_boot=n_boot,
                seed=seed,
                overlap_registry=overlap_registry,
            )
        out[net] = {
            "combo_arm": combo_arm,
            "alone_arm": alone_arm,
            "pooled": pooled,
            "suites": suites,
            "tabicl_pooled": tabicl_pooled,
        }
    return out


def summarize_results(
    df: pd.DataFrame,
    *,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    min_clean_sources: int = MIN_CLEAN_SOURCES,
    overlap_registry: Mapping[str, Mapping[str, Mapping[str, Any]]]
    | None = None,
) -> dict[str, Any]:
    """Summarizes ``forecast_suites.py`` rows and evaluates decision rules.

    Args:
        df: Raw or combined CSV rows from ``forecast_suites.py``.
        n_boot: Bootstrap resamples for canonical-source cluster CIs.
        seed: Explicit RNG seed for the bootstrap.
        min_clean_sources: Minimum verified clean canonical sources required
            for a confirmatory verdict (defaults to 8).
        overlap_registry: Optional override mapping network names to per-suite
            verification records (used by offline smoke and unit tests).

    Returns:
        Structured summary dictionary containing per-arm verdicts, pooled and
        per-suite CIs, control/baseline comparisons, secondary splits, load
        errors, OOM exclusions, and excluded targets.
    """
    dedup = _normalize_frame(df)
    excl_df = dedup.loc[dedup["status"] == "excluded"]
    excluded_targets = sorted(
        {
            (str(r["dataset"]), str(r["target"]), str(r["error"]))
            for r in excl_df.to_dict(orient="records")
        }
    )
    active = dedup.loc[dedup["status"] != "excluded"]
    load_err_all = set(
        active.loc[active["arm"] == "load_error", "dataset"].astype(str)
    )
    recovered_ds = set(
        active.loc[active["status"] == "ok", "dataset"].astype(str)
    )
    load_error_datasets = sorted(load_err_all - recovered_ds)

    sn_df = active.loc[active["arm"] == "seasonal_naive"]
    short_df = active.loc[active["term"] == "short"]
    pfn_short = _backend_slice(short_df, DECIDING_BACKEND)
    icl_short = _backend_slice(short_df, AGREEMENT_BACKEND)

    all_arms = sorted(
        {
            str(a)
            for a in active["arm"].unique()
            if str(a) not in ("load_error", "excluded")
        }
    )
    network_arms = [a for a in all_arms if arm_network(a) is not None]
    n_net = max(1, len(network_arms))
    bonferroni_alpha = 0.05 / n_net

    pfn_valid = _valid_ok(pfn_short)
    icl_valid = _valid_ok(icl_short)
    pfn_ref = pfn_valid.loc[pfn_valid["arm"] == REFERENCE_ARM]
    pfn_ctrl = pfn_valid.loc[pfn_valid["arm"] == CONTROL_ARM]
    pfn_base = pfn_valid.loc[pfn_valid["arm"] == DEFAULT_BASELINE_ARM]
    icl_ref = icl_valid.loc[icl_valid["arm"] == REFERENCE_ARM]
    sn_valid = _valid_ok(sn_df.loc[sn_df["term"] == "short"])

    pfn_all_valid = _valid_ok(_backend_slice(active, DECIDING_BACKEND))
    pfn_all_ref = pfn_all_valid.loc[pfn_all_valid["arm"] == REFERENCE_ARM]

    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm in all_arms:
        is_net = arm_network(arm) is not None
        is_sn = arm == "seasonal_naive"
        tagged, all_clean_src, oom_src, exp_keys = _expected_keys_and_oom(
            pfn_short, arm=arm, overlap_registry=overlap_registry
        )
        clean_datasets = set(
            tagged.loc[tagged["_overlap"] == "clean", "dataset"].astype(str)
        )
        overlap_datasets = set(
            tagged.loc[
                tagged["_overlap"].isin(("in_domain", "not_verified")),
                "dataset",
            ].astype(str)
        )
        arm_clean_ok = (
            sn_valid.loc[sn_valid["dataset"].isin(clean_datasets)]
            if is_sn
            else pfn_valid.loc[
                (pfn_valid["arm"] == arm)
                & (pfn_valid["dataset"].isin(clean_datasets))
            ]
        )
        ref_clean_ok = pfn_ref.loc[pfn_ref["dataset"].isin(clean_datasets)]
        ctrl_clean_ok = pfn_ctrl.loc[pfn_ctrl["dataset"].isin(clean_datasets)]
        base_clean_ok = pfn_base.loc[pfn_base["dataset"].isin(clean_datasets)]
        non_oom_clean_src = all_clean_src - oom_src
        oom_frac = (
            len(oom_src) / len(all_clean_src) if all_clean_src else float("nan")
        )
        alpha = bonferroni_alpha if is_net else 0.05
        pooled = _paired_vs_ref(
            arm_clean_ok,
            ref_clean_ok,
            exp_keys,
            alpha=alpha,
            n_boot=n_boot,
            seed=seed,
            broadcast_seed=is_sn,
        )
        vs_control = _paired_vs_ref(
            arm_clean_ok,
            ctrl_clean_ok,
            exp_keys,
            alpha=alpha,
            n_boot=n_boot,
            seed=seed,
            broadcast_seed=is_sn,
        )
        vs_default = _paired_vs_ref(
            arm_clean_ok,
            base_clean_ok,
            exp_keys,
            alpha=alpha,
            n_boot=n_boot,
            seed=seed,
            broadcast_seed=is_sn,
        )
        suite_stats: dict[str, dict[str, Any]] = {}
        for suite in ("gift_eval", "chronos"):
            r_suite = ref_clean_ok.loc[ref_clean_ok["suite"] == suite]
            a_suite = arm_clean_ok.loc[arm_clean_ok["suite"] == suite]
            suite_keys = {
                (str(r["dataset"]), str(r["target"]), int(r["seed"]))
                for r in r_suite.to_dict(orient="records")
            }
            suite_stats[suite] = _paired_vs_ref(
                a_suite,
                r_suite,
                suite_keys,
                alpha=0.05,
                n_boot=n_boot,
                seed=seed,
                broadcast_seed=is_sn,
            )

        icl_tagged, _, _, icl_exp_keys = _expected_keys_and_oom(
            icl_short, arm=arm, overlap_registry=overlap_registry
        )
        icl_clean_ds = set(
            icl_tagged.loc[icl_tagged["_overlap"] == "clean", "dataset"].astype(
                str
            )
        )
        icl_arm_ok = (
            sn_valid.loc[sn_valid["dataset"].isin(icl_clean_ds)]
            if is_sn
            else icl_valid.loc[
                (icl_valid["arm"] == arm)
                & (icl_valid["dataset"].isin(icl_clean_ds))
            ]
        )
        icl_ref_ok = icl_ref.loc[icl_ref["dataset"].isin(icl_clean_ds)]
        tabicl_pooled = (
            _paired_vs_ref(
                icl_arm_ok,
                icl_ref_ok,
                icl_exp_keys,
                alpha=alpha,
                n_boot=n_boot,
                seed=seed,
                broadcast_seed=is_sn,
            )
            if not icl_short.empty
            else None
        )

        overlap_arm_ok = (
            sn_valid.loc[sn_valid["dataset"].isin(overlap_datasets)]
            if is_sn
            else pfn_valid.loc[
                (pfn_valid["arm"] == arm)
                & (pfn_valid["dataset"].isin(overlap_datasets))
            ]
        )
        overlap_ref_ok = pfn_ref.loc[pfn_ref["dataset"].isin(overlap_datasets)]
        overlap_keys = {
            (str(r["dataset"]), str(r["target"]), int(r["seed"]))
            for r in overlap_ref_ok.to_dict(orient="records")
        }
        overlap_stats = _paired_vs_ref(
            overlap_arm_ok,
            overlap_ref_ok,
            overlap_keys,
            alpha=0.05,
            n_boot=n_boot,
            seed=seed,
            broadcast_seed=is_sn,
        )

        verdict: str | None = None
        blocks = False
        reasons: list[str] = []
        if is_net:
            ref_keys_ok = {
                (str(r["dataset"]), str(r["target"]), int(r["seed"]))
                for r in ref_clean_ok.to_dict(orient="records")
            }
            ctrl_keys_ok = {
                (str(r["dataset"]), str(r["target"]), int(r["seed"]))
                for r in ctrl_clean_ok.to_dict(orient="records")
            }
            icl_miss = (
                int(tabicl_pooled["missing_keys"])
                if tabicl_pooled is not None
                else len(icl_exp_keys)
            )
            missing_non_oom = max(
                int(pooled["missing_keys"]),
                len(exp_keys - ref_keys_ok),
                len(exp_keys - ctrl_keys_ok),
                icl_miss,
            )
            verdict, blocks, reasons = _decide_verdict(
                has_load_errors=bool(load_error_datasets),
                missing_non_oom=missing_non_oom,
                oom_source_frac=oom_frac,
                n_clean_sources=len(non_oom_clean_src),
                min_clean_sources=min_clean_sources,
                pooled=pooled,
                vs_control=vs_control,
                suite_stats=suite_stats,
                tabicl_pooled=tabicl_pooled,
            )

        pfn_arm_all = pfn_all_valid.loc[pfn_all_valid["arm"] == arm]
        arm_summaries[arm] = {
            "is_network": is_net,
            "verdict": verdict,
            "blocks_default_change": blocks,
            "reasons": reasons,
            "n_clean_sources": len(non_oom_clean_src),
            "oom_sources": sorted(oom_src),
            "oom_source_frac": oom_frac,
            "pooled": pooled,
            "vs_control": vs_control,
            "vs_default": vs_default,
            "suites": suite_stats,
            "tabicl_pooled": tabicl_pooled,
            "overlapping": overlap_stats,
            "by_term": _split_breakdown(
                pfn_arm_all, pfn_all_ref, "term", n_boot=n_boot, seed=seed
            ),
            "by_domain": _split_breakdown(
                pfn_arm_all.loc[pfn_arm_all["suite"] == "gift_eval"],
                pfn_all_ref.loc[pfn_all_ref["suite"] == "gift_eval"],
                "domain",
                n_boot=n_boot,
                seed=seed,
            ),
            "by_variate": _split_breakdown(
                pfn_arm_all.assign(
                    _var=np.where(
                        pfn_arm_all["is_multivariate"],
                        "multivariate",
                        "univariate",
                    )
                ),
                pfn_all_ref.assign(
                    _var=np.where(
                        pfn_all_ref["is_multivariate"],
                        "multivariate",
                        "univariate",
                    )
                ),
                "_var",
                n_boot=n_boot,
                seed=seed,
            ),
            "secondary": _secondary_metrics(arm_clean_ok),
        }

    combo_vs_alone = _summarize_combo_vs_alone(
        all_arms,
        pfn_short,
        pfn_valid,
        icl_short,
        icl_valid,
        n_boot=n_boot,
        seed=seed,
        overlap_registry=overlap_registry,
    )
    for arm, info in arm_summaries.items():
        if arm.startswith("stats+") and arm != CONTROL_ARM:
            net = arm.partition("+")[2]
            info["vs_alone"] = combo_vs_alone.get(net)
        else:
            info["vs_alone"] = None

    return {
        "arms": arm_summaries,
        "network_arms": network_arms,
        "combo_vs_alone": combo_vs_alone,
        "bonferroni_alpha": bonferroni_alpha,
        "n_boot": n_boot,
        "seed": seed,
        "min_clean_sources": min_clean_sources,
        "load_error_datasets": load_error_datasets,
        "excluded_targets": excluded_targets,
    }


def summarize_csv(
    csv_path: pathlib.Path,
    *,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    min_clean_sources: int = MIN_CLEAN_SOURCES,
    overlap_registry: Mapping[str, Mapping[str, Mapping[str, Any]]]
    | None = None,
) -> dict[str, Any]:
    """Loads ``csv_path``, enforces manifest consistency, and summarizes."""
    _common.check_manifest_consistent(csv_path)
    df = pd.read_csv(csv_path)
    return summarize_results(
        df,
        n_boot=n_boot,
        seed=seed,
        min_clean_sources=min_clean_sources,
        overlap_registry=overlap_registry,
    )


def format_summary(summary: Mapping[str, Any]) -> str:
    """Formats a ``summarize_results`` dict into a readable report."""
    lines = [
        "forecast_suites summary "
        f"(n_boot={summary['n_boot']}, seed={summary['seed']}, "
        f"Bonferroni alpha={summary['bonferroni_alpha']:.4f}, "
        f"min_clean_sources={summary['min_clean_sources']})"
    ]
    lines.append(
        f"Load-error tasks: {len(summary['load_error_datasets'])} | "
        f"Excluded targets: {len(summary['excluded_targets'])}"
    )
    if summary["load_error_datasets"]:
        lines.append(
            "  load errors: " + ", ".join(summary["load_error_datasets"])
        )
    lines.append(
        f"{'arm':30s} {'src':>3s} {'GMR/stats':>9s} {'adj CI':>15s} "
        f"{'win':>6s} {'/ctrl':>7s} {'icl':>7s} {'verdict':>18s}"
    )
    for arm, info in summary["arms"].items():
        p = info["pooled"]
        vc = info["vs_control"]
        icl = info["tabicl_pooled"]
        ci = f"[{p['ci_low']:.3f},{p['ci_high']:.3f}]"
        icl_str = f"{icl['gmr']:7.3f}" if icl is not None else "    n/a"
        verdict = info["verdict"] or "-"
        lines.append(
            f"{arm:30s} {info['n_clean_sources']:3d} {p['gmr']:9.3f} "
            f"{ci:>15s} {p['source_win_rate']:5.1%} {vc['gmr']:7.3f} "
            f"{icl_str} {verdict:>18s}"
        )
        if info["reasons"]:
            lines.append("    reasons: " + "; ".join(info["reasons"]))
        if info["oom_sources"]:
            lines.append(
                "    OOM-excluded sources: " + ", ".join(info["oom_sources"])
            )
        suite_parts = [
            f"{s}={st['gmr']:.3f} [{st['ci_low']:.3f},{st['ci_high']:.3f}]"
            f" (n={st['n_sources']})"
            for s, st in info["suites"].items()
            if st["n_sources"] > 0
        ]
        if suite_parts:
            lines.append("    per-suite: " + " | ".join(suite_parts))
    combo_vs_alone = summary.get("combo_vs_alone") or {}
    if combo_vs_alone:
        lines.append(
            "Combo vs alone (GMR = stats+net / pretrained:net, "
            "<1 favors combo):"
        )
        for net, pair in combo_vs_alone.items():
            p = pair["pooled"]
            icl = pair["tabicl_pooled"]
            icl_str = (
                f"{icl['gmr']:.3f}"
                if icl is not None and icl["n_sources"] > 0
                else "n/a"
            )
            parts = [
                f"  {net}: GMR={p['gmr']:.3f} "
                f"[{p['ci_low']:.3f},{p['ci_high']:.3f}] "
                f"(n={p['n_sources']}, win={p['source_win_rate']:.1%})",
                f"icl={icl_str}",
            ]
            for s_name, st in pair["suites"].items():
                if st["n_sources"] > 0:
                    parts.append(
                        f"{s_name}={st['gmr']:.3f} "
                        f"[{st['ci_low']:.3f},{st['ci_high']:.3f}]"
                    )
            lines.append(" | ".join(parts))
    return "\n".join(lines)
