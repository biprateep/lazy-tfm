# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Paired sky-patch summarization for ``benchmarks/spectra_study.py``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import pathlib
from typing import Any

import _common
import numpy as np
import pandas as pd

KEY_COLUMNS = (
    "survey",
    "target",
    "feature_set",
    "mask_mode",
    "arm",
    "backend",
    "version",
    "params",
    "seed",
    "fold",
    "patch",
)
STAGE1_ARMS: tuple[str, ...] = (
    "flux_pca",
    "flux_pca_512",
    "flux_pca+stats",
    "default",
    "stats",
    "moment",
    "mantis",
    "moment+stats",
    "mantis+stats",
    "moment_mean",
    "chronos2",
    "none",
)
SHIPPED_ARMS: tuple[str, ...] = (
    "default",
    "stats",
    "moment",
    "mantis",
    "moment+stats",
    "mantis+stats",
    "moment_mean",
    "chronos2",
)
STAGE2_ARMS: tuple[str, ...] = ("flux_pca", "moment+stats")
PRIMARY_TARGETS: tuple[tuple[str, str], ...] = (
    ("sdss", "z"),
    ("sdss", "veldisp"),
    ("desi", "z"),
    ("desi", "log_mstar"),
    ("desi", "log_sfr"),
)
EXPECTED_SEEDS: tuple[int, ...] = (0, 1, 2)
EXPECTED_FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
EXPECTED_SDSS_PATCHES = 25
EXPECTED_DESI_PATCHES = 12
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
ALPHA_95_CI = (0.025, 0.975)
RANK_TIE_REL = 0.02
_SHARED_SETTING_KEYS = (
    "n_columns",
    "n_folds",
    "desi_healpix_order",
    "vdisp_min",
    "vdisp_max",
    "vdisp_max_rel_err",
    "split_seed",
)


def _as_float(value: Any) -> float:
    """Coerces a scalar value to float, returning NaN when missing/invalid."""
    if value is None or isinstance(value, bool):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _format_names(items: Sequence[str], *, limit: int = 8) -> str:
    """Formats a compact comma-separated list with overflow count."""
    if len(items) <= limit:
        return ", ".join(items)
    shown = ", ".join(items[:limit])
    return f"{shown}, +{len(items) - limit} more"


def _expected_patch_count(
    survey: str,
    manifest_patches: Mapping[str, int] | None = None,
) -> int:
    """Returns expected sky-patch count for ``survey``."""
    if manifest_patches and survey in manifest_patches:
        return max(int(manifest_patches[survey]), 5)
    return EXPECTED_SDSS_PATCHES if survey == "sdss" else EXPECTED_DESI_PATCHES


def _expected_patch_sets(
    paths: Sequence[pathlib.Path],
) -> tuple[dict[str, set[str]], dict[str, int]]:
    """Extracts expected patch names/counts from paired manifests if present."""
    patch_sets: dict[str, set[str]] = {}
    patch_counts: dict[str, int] = {}
    for path in paths:
        for run in _common.load_manifest(_common.manifest_path(path)):
            raw_sets = run.get("expected_patches", {})
            if not isinstance(raw_sets, Mapping):
                continue
            for survey, vals in raw_sets.items():
                if isinstance(vals, list) and vals:
                    patch_sets[str(survey)] = {str(v) for v in vals}
                    patch_counts[str(survey)] = len(vals)
    return patch_sets, patch_counts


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
        "survey",
        "target",
        "feature_set",
        "mask_mode",
        "arm",
        "backend",
        "version",
        "params",
        "patch",
    ):
        if col in work.columns:
            work[col] = work[col].where(work[col].notna(), "").astype(str)
    for col in ("seed", "fold"):
        work[col] = (
            pd.to_numeric(work[col], errors="coerce").fillna(-1).astype(int)
        )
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


def _slice_df(
    df: pd.DataFrame | None,
    *,
    survey: str,
    target: str,
    feature_set: str,
    mask_mode: str,
    arm: str | None = None,
) -> pd.DataFrame:
    """Filters rows to one study slice."""
    if df is None or df.empty:
        return pd.DataFrame()
    mask = (
        (df["survey"] == survey)
        & (df["target"] == target)
        & (df["feature_set"] == feature_set)
        & (df["mask_mode"] == mask_mode)
    )
    if arm is not None:
        mask = mask & (df["arm"] == arm)
    return df.loc[mask].copy()


def _load_errors_for(df: pd.DataFrame, survey: str, target: str) -> list[str]:
    """Returns sorted load-error markers matching ``(survey, target)``."""
    if df.empty:
        return []
    sub = df.loc[
        (df["survey"] == survey)
        & (df["arm"] == "load_dataset")
        & ((df["target"] == target) | (df["target"] == ""))
    ]
    if sub.empty:
        return []
    return sorted(
        {
            f"{r['survey']}:{r['target'] or 'all'}"
            for r in sub.to_dict(orient="records")
        }
    )


def _slot_lookup(
    sub: pd.DataFrame,
) -> dict[tuple[int, str, int], tuple[str, float, int, float]]:
    """Maps ``(fold, patch, seed)`` to ``(status, crps, n_test, total_sec)``."""
    out: dict[tuple[int, str, int], tuple[str, float, int, float]] = {}
    for rec in sub.to_dict(orient="records"):
        status = str(rec.get("status", ""))
        crps = _as_float(rec.get("crps"))
        n_test_raw = _as_float(rec.get("n_test"))
        n_test = int(n_test_raw) if math.isfinite(n_test_raw) else 0
        fit_s = _as_float(rec.get("fit_seconds"))
        score_s = _as_float(rec.get("score_seconds"))
        enc_s = _as_float(rec.get("encode_seconds"))
        enc_add = enc_s if math.isfinite(enc_s) else 0.0
        total_s = (
            (fit_s + score_s + enc_add)
            if math.isfinite(fit_s) and math.isfinite(score_s)
            else float("nan")
        )
        out[(int(rec["fold"]), str(rec["patch"]), int(rec["seed"]))] = (
            status,
            crps,
            n_test,
            total_s,
        )
    return out


def _is_ok_slot(entry: tuple[str, float, int, float] | None) -> bool:
    """Returns True when a slot completed with finite positive CRPS."""
    return (
        entry is not None
        and entry[0] == "ok"
        and math.isfinite(entry[1])
        and entry[1] > 0.0
        and entry[2] > 0
    )


def _check_pair_completeness(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    survey: str,
    load_errors: Sequence[str],
    expected_patches: set[str] | None,
    expected_patch_count: int,
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    """Checks fold, seed, and sky-patch completeness for a paired comparison."""
    lut_a = _slot_lookup(df_a)
    lut_b = _slot_lookup(df_b)
    seen_patches = {p for _, p, _ in lut_a} | {p for _, p, _ in lut_b}
    if expected_patches:
        target_patches = sorted(expected_patches)
        missing_patches = sorted(expected_patches - seen_patches)
    elif survey == "sdss" and expected_patch_count == EXPECTED_SDSS_PATCHES:
        canon = {f"{i:02d}" for i in range(EXPECTED_SDSS_PATCHES)}
        target_patches = sorted(canon)
        missing_patches = sorted(canon - seen_patches)
    else:
        target_patches = sorted(seen_patches)
        missing_patches = (
            [
                f"<missing_{i}>"
                for i in range(expected_patch_count - len(seen_patches))
            ]
            if len(seen_patches) < expected_patch_count
            else []
        )
    seen_folds = {f for f, _, _ in lut_a} | {f for f, _, _ in lut_b}
    seen_seeds = {s for _, _, s in lut_a} | {s for _, _, s in lut_b}
    missing_folds = [f for f in EXPECTED_FOLDS if f not in seen_folds]
    missing_seeds = [s for s in EXPECTED_SEEDS if s not in seen_seeds]
    patch_to_folds: dict[str, set[int]] = {}
    for f, p, _ in set(lut_a) | set(lut_b):
        patch_to_folds.setdefault(p, set()).add(f)
    failed_slots: list[str] = []
    ok_patches: set[str] = set()
    for patch in target_patches:
        folds_here = sorted(patch_to_folds.get(patch, set()))
        if not folds_here:
            continue
        patch_all_ok = True
        for fold in folds_here:
            for seed in EXPECTED_SEEDS:
                ok_a = _is_ok_slot(lut_a.get((fold, patch, seed)))
                ok_b = _is_ok_slot(lut_b.get((fold, patch, seed)))
                if not (ok_a and ok_b):
                    patch_all_ok = False
                    failed_slots.append(
                        f"{patch}:f{fold}:s{seed}({label_a}={ok_a},{label_b}={ok_b})"
                    )
        if patch_all_ok:
            ok_patches.add(patch)
    reasons: list[str] = []
    if load_errors:
        reasons.append(f"load_error: {_format_names(list(load_errors))}")
    if missing_patches:
        reasons.append(
            f"missing {len(missing_patches)} patch(es): "
            f"{_format_names(missing_patches)}"
        )
    if missing_folds:
        reasons.append(f"missing folds {missing_folds}")
    if missing_seeds:
        reasons.append(f"missing seeds {missing_seeds}")
    if failed_slots:
        reasons.append(
            f"{len(failed_slots)} missing/failed slot(s): "
            f"{_format_names(failed_slots)}"
        )
    complete = (
        not load_errors
        and not missing_patches
        and not missing_folds
        and not missing_seeds
        and not failed_slots
        and len(ok_patches) >= expected_patch_count
    )
    return {
        "complete": complete,
        "n_patches": len(ok_patches),
        "expected_patches": expected_patch_count,
        "missing_folds": missing_folds,
        "missing_seeds": missing_seeds,
        "missing_patches": missing_patches,
        "failed_slots": failed_slots,
        "reasons": reasons,
    }


def _weighted_patch_reduction(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Computes weighted % CRPS reduction and whole-patch bootstrap 95% CI.

    Paired CRPS reductions are weighted by patch test-row count (``n_test``),
    i.e., ``100 * sum(n_test * (crps_b - crps_a)) / sum(n_test * crps_b)``,
    with whole-patch bootstrap resampling for the 95% CI, matching the protocol
    clarification on #582.
    """
    lut_a = _slot_lookup(df_a)
    lut_b = _slot_lookup(df_b)
    shared = sorted(
        k
        for k in set(lut_a) & set(lut_b)
        if _is_ok_slot(lut_a[k]) and _is_ok_slot(lut_b[k])
    )
    if not shared:
        return {
            "n_patches": 0,
            "pct_reduction": float("nan"),
            "ci95": (float("nan"), float("nan")),
            "mean_crps_a": float("nan"),
            "mean_crps_b": float("nan"),
        }
    by_patch: dict[str, list[tuple[float, float, float]]] = {}
    fold_patch: dict[tuple[int, str], list[tuple[float, float, float]]] = {}
    for fold, patch, sd in shared:
        _, crps_a, n_a, _ = lut_a[(fold, patch, sd)]
        _, crps_b, _, _ = lut_b[(fold, patch, sd)]
        fold_patch.setdefault((fold, patch), []).append(
            (crps_a, crps_b, float(n_a))
        )
    for (_, patch), entries in sorted(fold_patch.items()):
        ca = float(np.mean([e[0] for e in entries]))
        cb = float(np.mean([e[1] for e in entries]))
        nw = float(np.mean([e[2] for e in entries]))
        by_patch.setdefault(patch, []).append((ca, cb, nw))
    patches = sorted(by_patch)
    num_p = np.array(
        [sum(nw * (cb - ca) for ca, cb, nw in by_patch[p]) for p in patches],
        dtype=np.float64,
    )
    den_p = np.array(
        [sum(nw * cb for _, cb, nw in by_patch[p]) for p in patches],
        dtype=np.float64,
    )
    sum_a_p = np.array(
        [sum(nw * ca for ca, _, nw in by_patch[p]) for p in patches],
        dtype=np.float64,
    )
    wt_p = np.array(
        [sum(nw for _, _, nw in by_patch[p]) for p in patches],
        dtype=np.float64,
    )
    total_den = float(den_p.sum())
    pct = (
        100.0 * float(num_p.sum()) / total_den
        if total_den > 0.0
        else float("nan")
    )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(patches), size=(n_boot, len(patches)))
    boot_den = den_p[idx].sum(axis=1)
    boot_num = num_p[idx].sum(axis=1)
    valid = boot_den > 0.0
    if bool(valid.any()):
        boot_pct = 100.0 * boot_num[valid] / boot_den[valid]
        lo, hi = np.quantile(boot_pct, list(ALPHA_95_CI))
        ci95 = (float(lo), float(hi))
    else:
        ci95 = (float("nan"), float("nan"))
    total_w = float(wt_p.sum())
    return {
        "n_patches": len(patches),
        "pct_reduction": float(pct),
        "ci95": ci95,
        "mean_crps_a": float(sum_a_p.sum()) / total_w
        if total_w > 0
        else float("nan"),
        "mean_crps_b": total_den / total_w if total_w > 0 else float("nan"),
    }


def _compare_pair(
    primary_df: pd.DataFrame,
    secondary_df: pd.DataFrame | None,
    *,
    survey: str,
    target: str,
    feature_set: str,
    mask_a: str,
    mask_b: str,
    arm_a: str,
    arm_b: str,
    load_errors: Sequence[str],
    expected_patches: set[str] | None,
    expected_patch_count: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compares two settings on primary and optional TabICL confirmation."""
    pa = _slice_df(
        primary_df,
        survey=survey,
        target=target,
        feature_set=feature_set,
        mask_mode=mask_a,
        arm=arm_a,
    )
    pb = _slice_df(
        primary_df,
        survey=survey,
        target=target,
        feature_set=feature_set,
        mask_mode=mask_b,
        arm=arm_b,
    )
    label_a = f"{arm_a}:{mask_a}" if mask_a != mask_b else arm_a
    label_b = f"{arm_b}:{mask_b}" if mask_a != mask_b else arm_b
    p_comp = _check_pair_completeness(
        pa,
        pb,
        survey=survey,
        load_errors=load_errors,
        expected_patches=expected_patches,
        expected_patch_count=expected_patch_count,
        label_a=label_a,
        label_b=label_b,
    )
    p_stats = _weighted_patch_reduction(pa, pb, n_boot=n_boot, seed=seed)
    sa = _slice_df(
        secondary_df,
        survey=survey,
        target=target,
        feature_set=feature_set,
        mask_mode=mask_a,
        arm=arm_a,
    )
    sb = _slice_df(
        secondary_df,
        survey=survey,
        target=target,
        feature_set=feature_set,
        mask_mode=mask_b,
        arm=arm_b,
    )
    sec_present = not sa.empty or not sb.empty
    s_comp = _check_pair_completeness(
        sa,
        sb,
        survey=survey,
        load_errors=load_errors,
        expected_patches=expected_patches,
        expected_patch_count=expected_patch_count,
        label_a=f"tabicl:{label_a}",
        label_b=f"tabicl:{label_b}",
    )
    s_stats = (
        _weighted_patch_reduction(sa, sb, n_boot=n_boot, seed=seed)
        if sec_present
        else {
            "n_patches": 0,
            "pct_reduction": float("nan"),
            "ci95": (float("nan"), float("nan")),
            "mean_crps_a": float("nan"),
            "mean_crps_b": float("nan"),
        }
    )
    return {
        "survey": survey,
        "target": target,
        "feature_set": feature_set,
        "arm_a": label_a,
        "arm_b": label_b,
        "primary_complete": p_comp["complete"],
        "primary_reasons": p_comp["reasons"],
        "primary_completeness": p_comp,
        "pct_reduction": p_stats["pct_reduction"],
        "ci95": p_stats["ci95"],
        "mean_crps_a": p_stats["mean_crps_a"],
        "mean_crps_b": p_stats["mean_crps_b"],
        "tabicl_present": sec_present,
        "tabicl_complete": s_comp["complete"],
        "tabicl_reasons": (
            s_comp["reasons"] if sec_present else ["tabicl check missing"]
        ),
        "tabicl_pct_reduction": s_stats["pct_reduction"],
        "tabicl_ci95": s_stats["ci95"],
    }


def _better_by(
    comp: Mapping[str, Any], threshold_pct: float
) -> tuple[str, list[str]]:
    """Judges whether ``arm_a`` beats ``arm_b`` by ``threshold_pct``."""
    if not comp["primary_complete"]:
        return "undecided", list(comp["primary_reasons"])
    pct = float(comp["pct_reduction"])
    ci_low = float(comp["ci95"][0])
    if not (math.isfinite(pct) and math.isfinite(ci_low)):
        return "undecided", ["non-finite primary comparison"]
    if pct < threshold_pct or ci_low <= 0.0:
        return "no", []
    if not comp["tabicl_complete"]:
        return "undecided", list(comp["tabicl_reasons"])
    t_pct = float(comp["tabicl_pct_reduction"])
    if math.isfinite(t_pct) and t_pct > 0.0:
        return "yes", []
    return "no", []


def _worse_by(comp: Mapping[str, Any], threshold_pct: float) -> bool:
    """Returns True when ``arm_a`` trails ``arm_b`` by ``>= threshold_pct``."""
    if not comp["primary_complete"]:
        return False
    pct = float(comp["pct_reduction"])
    ci_high = float(comp["ci95"][1])
    return (
        math.isfinite(pct)
        and math.isfinite(ci_high)
        and pct <= -threshold_pct
        and ci_high < 0.0
    )


def _arm_mean_metrics(
    df: pd.DataFrame,
    *,
    survey: str,
    target: str,
    arm: str,
    feature_set: str = "spectrum_only",
    mask_mode: str = "stored",
    load_errors: Sequence[str],
    expected_patches: set[str] | None,
    expected_patch_count: int,
) -> dict[str, Any]:
    """Computes complete weighted mean CRPS and mean fold time for one arm."""
    sub = _slice_df(
        df,
        survey=survey,
        target=target,
        feature_set=feature_set,
        mask_mode=mask_mode,
        arm=arm,
    )
    comp = _check_pair_completeness(
        sub,
        sub,
        survey=survey,
        load_errors=load_errors,
        expected_patches=expected_patches,
        expected_patch_count=expected_patch_count,
        label_a=arm,
        label_b=arm,
    )
    lut = _slot_lookup(sub)
    ok_vals = [v for v in lut.values() if _is_ok_slot(v)]
    if not ok_vals:
        return {
            "complete": False,
            "reasons": comp["reasons"],
            "mean_crps": float("nan"),
            "mean_seconds": float("nan"),
        }
    total_w = sum(v[2] for v in ok_vals)
    mean_crps = sum(v[1] * v[2] for v in ok_vals) / float(total_w)
    secs = [v[3] for v in ok_vals if math.isfinite(v[3])]
    mean_sec = float(np.mean(secs)) if secs else float("nan")
    return {
        "complete": comp["complete"],
        "reasons": comp["reasons"],
        "mean_crps": float(mean_crps),
        "mean_seconds": mean_sec,
    }


def _evaluate_rule1(
    primary_df: pd.DataFrame,
    secondary_df: pd.DataFrame | None,
    *,
    load_by_target: Mapping[tuple[str, str], list[str]],
    patch_sets: Mapping[str, set[str]],
    patch_counts: Mapping[str, int],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluates Rule 1: whether to recommend a common-grid flux PCA."""
    targets = (("sdss", "z"), ("sdss", "veldisp"), ("desi", "z"))
    best_shipped: dict[tuple[str, str], str] = {}
    missing: list[str] = []
    for survey, target in targets:
        errs = load_by_target.get((survey, target), [])
        p_set = patch_sets.get(survey)
        p_cnt = _expected_patch_count(survey, patch_counts)
        best_arm: str | None = None
        best_crps = math.inf
        for arm in SHIPPED_ARMS:
            info = _arm_mean_metrics(
                primary_df,
                survey=survey,
                target=target,
                arm=arm,
                load_errors=errs,
                expected_patches=p_set,
                expected_patch_count=p_cnt,
            )
            if not info["complete"]:
                missing.append(
                    f"{survey}:{target} {arm} ({'; '.join(info['reasons'])})"
                )
            elif info["mean_crps"] < best_crps:
                best_crps = info["mean_crps"]
                best_arm = arm
        if best_arm is not None:
            best_shipped[(survey, target)] = best_arm
    if missing:
        return {
            "verdict": "undecided",
            "best_shipped": best_shipped,
            "comparisons": {},
            "reasons": missing,
        }
    comps: dict[str, dict[str, Any]] = {}
    undecided_reasons: list[str] = []
    triggered = False
    for cand in ("flux_pca", "flux_pca+stats"):
        c_map: dict[str, Any] = {}
        for survey, target in targets:
            comp = _compare_pair(
                primary_df,
                secondary_df,
                survey=survey,
                target=target,
                feature_set="spectrum_only",
                mask_a="stored",
                mask_b="stored",
                arm_a=cand,
                arm_b=best_shipped[(survey, target)],
                load_errors=load_by_target.get((survey, target), []),
                expected_patches=patch_sets.get(survey),
                expected_patch_count=_expected_patch_count(
                    survey, patch_counts
                ),
                n_boot=n_boot,
                seed=seed,
            )
            verdict10, r10 = _better_by(comp, 10.0)
            comp["better_10pct"] = verdict10
            comp["reasons_10pct"] = r10
            c_map[f"{survey}:{target}"] = comp
            if verdict10 == "undecided":
                undecided_reasons.extend(
                    f"{cand} {survey}:{target}: {r}" for r in r10
                )
        comps[cand] = c_map
        both_z = (
            c_map["sdss:z"]["better_10pct"] == "yes"
            and c_map["desi:z"]["better_10pct"] == "yes"
        )
        vdisp_ok = (
            c_map["sdss:veldisp"]["better_10pct"] == "yes"
            and c_map["sdss:z"]["primary_complete"]
            and math.isfinite(c_map["sdss:z"]["pct_reduction"])
            and c_map["sdss:z"]["pct_reduction"] >= -2.0
        )
        if both_z or vdisp_ok:
            triggered = True
    if triggered:
        verdict = "recommend_flux_pca_encoder"
    elif undecided_reasons:
        verdict = "undecided"
    else:
        verdict = "no_change"
    return {
        "verdict": verdict,
        "best_shipped": {f"{s}:{t}": a for (s, t), a in best_shipped.items()},
        "comparisons": comps,
        "reasons": undecided_reasons,
    }


def _evaluate_rule6(
    primary_df: pd.DataFrame,
    *,
    load_by_target: Mapping[tuple[str, str], list[str]],
    patch_sets: Mapping[str, set[str]],
    patch_counts: Mapping[str, int],
) -> dict[str, Any]:
    """Evaluates Rule 6: 5-target mean relative CRPS ranking with 2% ties."""
    missing: list[str] = []
    ratios: dict[str, list[float]] = {arm: [] for arm in STAGE1_ARMS}
    times: dict[str, list[float]] = {arm: [] for arm in STAGE1_ARMS}
    for survey, target in PRIMARY_TARGETS:
        errs = load_by_target.get((survey, target), [])
        p_set = patch_sets.get(survey)
        p_cnt = _expected_patch_count(survey, patch_counts)
        floor = _arm_mean_metrics(
            primary_df,
            survey=survey,
            target=target,
            arm="none",
            load_errors=errs,
            expected_patches=p_set,
            expected_patch_count=p_cnt,
        )
        if not floor["complete"] or not (floor["mean_crps"] > 0.0):
            missing.append(
                f"{survey}:{target} none ({'; '.join(floor['reasons'])})"
            )
            continue
        for arm in STAGE1_ARMS:
            info = _arm_mean_metrics(
                primary_df,
                survey=survey,
                target=target,
                arm=arm,
                load_errors=errs,
                expected_patches=p_set,
                expected_patch_count=p_cnt,
            )
            if not info["complete"]:
                missing.append(
                    f"{survey}:{target} {arm} ({'; '.join(info['reasons'])})"
                )
            else:
                ratios[arm].append(info["mean_crps"] / floor["mean_crps"])
                if math.isfinite(info["mean_seconds"]):
                    times[arm].append(info["mean_seconds"])
    if missing:
        return {"complete": False, "ranking": [], "reasons": missing}
    entries: list[dict[str, Any]] = [
        {
            "arm": arm,
            "mean_rel_crps": float(np.mean(ratios[arm])),
            "mean_seconds": (
                float(np.mean(times[arm])) if times[arm] else float("nan")
            ),
        }
        for arm in STAGE1_ARMS
    ]
    entries.sort(key=lambda r: r["mean_rel_crps"])
    # Swap adjacent tied entries (within 2%) when the second is cheaper.
    swapped = True
    while swapped:
        swapped = False
        for idx in range(len(entries) - 1):
            a, b = entries[idx], entries[idx + 1]
            denom = min(a["mean_rel_crps"], b["mean_rel_crps"])
            rel_gap = (
                abs(b["mean_rel_crps"] - a["mean_rel_crps"]) / denom
                if denom > 0.0
                else math.inf
            )
            if (
                rel_gap <= RANK_TIE_REL
                and math.isfinite(a["mean_seconds"])
                and math.isfinite(b["mean_seconds"])
                and b["mean_seconds"] < a["mean_seconds"]
            ):
                entries[idx], entries[idx + 1] = b, a
                swapped = True
    return {"complete": True, "ranking": entries, "reasons": []}


def _evaluate_rules(
    primary_df: pd.DataFrame,
    secondary_df: pd.DataFrame | None,
    *,
    load_by_target: Mapping[tuple[str, str], list[str]],
    patch_sets: Mapping[str, set[str]],
    patch_counts: Mapping[str, int],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluates all 6 Stage 1 protocol rules and the Stage 2 masking rule."""

    def _pair(
        survey: str,
        target: str,
        arm_a: str,
        arm_b: str,
        *,
        mask_a: str = "stored",
        mask_b: str = "stored",
        feature_set: str = "spectrum_only",
    ) -> dict[str, Any]:
        return _compare_pair(
            primary_df,
            secondary_df,
            survey=survey,
            target=target,
            feature_set=feature_set,
            mask_a=mask_a,
            mask_b=mask_b,
            arm_a=arm_a,
            arm_b=arm_b,
            load_errors=load_by_target.get((survey, target), []),
            expected_patches=patch_sets.get(survey),
            expected_patch_count=_expected_patch_count(survey, patch_counts),
            n_boot=n_boot,
            seed=seed,
        )

    rule1 = _evaluate_rule1(
        primary_df,
        secondary_df,
        load_by_target=load_by_target,
        patch_sets=patch_sets,
        patch_counts=patch_counts,
        n_boot=n_boot,
        seed=seed,
    )

    # Rule 2: default network -> mantis if better by 5% on both SDSS targets.
    r2_z = _pair("sdss", "z", "mantis", "moment")
    r2_v = _pair("sdss", "veldisp", "mantis", "moment")
    r2_zv, r2_zr = _better_by(r2_z, 5.0)
    r2_vv, r2_vr = _better_by(r2_v, 5.0)
    if r2_zv == "yes" and r2_vv == "yes":
        r2_verdict = "change_default_network_to_mantis"
    elif r2_zv == "no" or r2_vv == "no":
        r2_verdict = "keep_moment"
    else:
        r2_verdict = "undecided"
    rule2 = {
        "verdict": r2_verdict,
        "comparisons": {"sdss:z": r2_z, "sdss:veldisp": r2_v},
        "reasons": [*r2_zr, *r2_vr],
    }

    # Rule 3: spatial pooling stays unless moment_mean wins >=5% on one SDSS
    # target and is not worse by >=5% on the other.
    r3_z = _pair("sdss", "z", "moment_mean", "moment")
    r3_v = _pair("sdss", "veldisp", "moment_mean", "moment")
    r3_zv, r3_zr = _better_by(r3_z, 5.0)
    r3_vv, r3_vr = _better_by(r3_v, 5.0)
    z_ok = r3_z["primary_complete"] and not _worse_by(r3_z, 5.0)
    v_ok = r3_v["primary_complete"] and not _worse_by(r3_v, 5.0)
    if (r3_zv == "yes" and v_ok) or (r3_vv == "yes" and z_ok):
        r3_verdict = "reconsider_spatial_pooling"
    elif (
        r3_zv == "undecided"
        or r3_vv == "undecided"
        or not (r3_z["primary_complete"] and r3_v["primary_complete"])
    ):
        r3_verdict = "undecided"
    else:
        r3_verdict = "keep_spatial_pooling"
    rule3 = {
        "verdict": r3_verdict,
        "comparisons": {"sdss:z": r3_z, "sdss:veldisp": r3_v},
        "reasons": [*r3_zr, *r3_vr],
    }

    # Rule 4: 512-point resolution limit on SDSS veldisp.
    r4_c = _pair("sdss", "veldisp", "flux_pca", "flux_pca_512")
    r4_v, r4_r = _better_by(r4_c, 10.0)
    r4_verdict = (
        "name_512_resolution_limit"
        if r4_v == "yes"
        else ("no_512_limit_found" if r4_v == "no" else "undecided")
    )
    rule4 = {
        "verdict": r4_verdict,
        "comparison": r4_c,
        "reasons": r4_r,
    }

    # Rule 5: Statistics as default if better by 5% on >=3/5 and worse on <=1.
    r5_comps: dict[str, dict[str, Any]] = {}
    r5_wins = 0
    r5_losses = 0
    r5_undecided: list[str] = []
    for survey, target in PRIMARY_TARGETS:
        comp = _pair(survey, target, "stats", "default")
        bv, br = _better_by(comp, 5.0)
        comp["better_5pct"] = bv
        comp["worse_5pct"] = _worse_by(comp, 5.0)
        r5_comps[f"{survey}:{target}"] = comp
        if bv == "yes":
            r5_wins += 1
        elif bv == "undecided":
            r5_undecided.extend(f"{survey}:{target}: {r}" for r in br)
        if comp["worse_5pct"]:
            r5_losses += 1
    if r5_undecided:
        r5_verdict = "undecided"
    elif r5_wins >= 3 and r5_losses <= 1:
        r5_verdict = "propose_statistics_default"
    else:
        r5_verdict = "keep_default"
    rule5 = {
        "verdict": r5_verdict,
        "wins_5pct": r5_wins,
        "losses_5pct": r5_losses,
        "comparisons": r5_comps,
        "reasons": r5_undecided,
    }

    rule6 = _evaluate_rule6(
        primary_df,
        load_by_target=load_by_target,
        patch_sets=patch_sets,
        patch_counts=patch_counts,
    )

    # Stage 2: SDSS bad-pixel masking (flux_pca, moment+stats).
    has_masked = (
        bool(
            (
                (primary_df["survey"] == "sdss")
                & (primary_df["mask_mode"] == "masked")
            ).any()
        )
        if not primary_df.empty
        else False
    )
    stage2: dict[str, Any] = {
        "present": has_masked,
        "verdict": "not_run",
        "comparisons": {},
        "reasons": [],
    }
    if has_masked:
        s2_hit = False
        s2_reasons: list[str] = []
        s2_comps: dict[str, dict[str, Any]] = {}
        for arm in STAGE2_ARMS:
            for target in ("z", "veldisp"):
                comp = _pair(
                    "sdss",
                    target,
                    arm,
                    arm,
                    mask_a="masked",
                    mask_b="stored",
                )
                bv, br = _better_by(comp, 3.0)
                comp["better_3pct"] = bv
                s2_comps[f"{arm}:{target}"] = comp
                if bv == "yes":
                    s2_hit = True
                elif bv == "undecided":
                    s2_reasons.extend(f"{arm}:{target}: {r}" for r in br)
        if s2_hit:
            s2_verdict = "open_masking_input_contract_task"
        elif s2_reasons:
            s2_verdict = "undecided"
        else:
            s2_verdict = "keep_stored"
        stage2 = {
            "present": True,
            "verdict": s2_verdict,
            "comparisons": s2_comps,
            "reasons": s2_reasons,
        }

    return {
        "rule1_flux_pca": rule1,
        "rule2_default_network": rule2,
        "rule3_spatial_pooling": rule3,
        "rule4_resolution_512": rule4,
        "rule5_statistics_default": rule5,
        "rule6_ranking": rule6,
        "stage2_masking": stage2,
    }


def _sensitivity_summaries(
    primary_df: pd.DataFrame,
    *,
    load_by_target: Mapping[tuple[str, str], list[str]],
    patch_sets: Mapping[str, set[str]],
    patch_counts: Mapping[str, int],
) -> dict[str, Any]:
    """Reports descriptive mean CRPS for sensitivity slices when present."""
    out: dict[str, dict[str, float]] = {}
    slices = [
        ("sdss", "veldisp_all", "spectrum_only"),
        ("desi", "z", "spectrum_phot"),
        ("desi", "log_mstar", "spectrum_phot"),
        ("desi", "log_sfr", "spectrum_phot"),
    ]
    for survey, target, fset in slices:
        sub = _slice_df(
            primary_df,
            survey=survey,
            target=target,
            feature_set=fset,
            mask_mode="stored",
        )
        if sub.empty:
            continue
        arms_present = sorted(
            {str(a) for a in sub["arm"].unique() if str(a) != "load_dataset"}
        )
        entry: dict[str, float] = {}
        for arm in arms_present:
            info = _arm_mean_metrics(
                primary_df,
                survey=survey,
                target=target,
                arm=arm,
                feature_set=fset,
                load_errors=load_by_target.get((survey, target), []),
                expected_patches=patch_sets.get(survey),
                expected_patch_count=_expected_patch_count(
                    survey, patch_counts
                ),
            )
            entry[arm] = info["mean_crps"]
        out[f"{survey}:{target}:{fset}"] = entry
    return out


def summarize(
    csv_paths: pathlib.Path | Sequence[pathlib.Path],
    *,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Summarizes one or more ``spectra_study.py`` result CSV files.

    Args:
        csv_paths: Single CSV path or sequence of CSV paths from compatible
            runs (for example, TabPFN, TabICL, and Stage 2 masking CSVs).
        n_boot: Number of sky-patch bootstrap resamples.
        seed: Explicit NumPy RNG seed.

    Returns:
        Dictionary containing backend selection, Rule 1 to Rule 6 verdicts,
        Stage 2 masking verdict, and sensitivity slice summaries.
    """
    paths = (
        [pathlib.Path(csv_paths)]
        if isinstance(csv_paths, (str, pathlib.Path))
        else [pathlib.Path(p) for p in csv_paths]
    )
    _check_cross_file_manifests(paths)
    patch_sets, patch_counts = _expected_patch_sets(paths)
    frames = [pd.read_csv(path, dtype={"patch": str}) for path in paths]
    combined = (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    )
    deduped = _dedupe_rows(combined)
    primary, secondary = _select_backends(deduped)
    if primary is None:
        return {
            "paths": [str(p) for p in paths],
            "primary_backend": None,
            "secondary_backend": None,
            "rules": {},
            "sensitivity": {},
        }
    primary_df = deduped.loc[deduped["backend"] == primary].copy()
    secondary_df = (
        deduped.loc[deduped["backend"] == secondary].copy()
        if secondary is not None
        else None
    )
    load_by_target = {
        (s, t): _load_errors_for(deduped, s, t) for s, t in PRIMARY_TARGETS
    }
    rules = _evaluate_rules(
        primary_df,
        secondary_df,
        load_by_target=load_by_target,
        patch_sets=patch_sets,
        patch_counts=patch_counts,
        n_boot=n_boot,
        seed=seed,
    )
    sensitivity = _sensitivity_summaries(
        primary_df,
        load_by_target=load_by_target,
        patch_sets=patch_sets,
        patch_counts=patch_counts,
    )
    return {
        "paths": [str(p) for p in paths],
        "primary_backend": primary,
        "secondary_backend": secondary,
        "rules": rules,
        "sensitivity": sensitivity,
    }


def print_summary(result: Mapping[str, Any]) -> None:
    """Prints a compact human-readable report of :func:`summarize` output."""
    print(f"Summary for: {', '.join(result.get('paths', ()))}")
    print(
        f"Backends: primary={result.get('primary_backend')},"
        f" secondary={result.get('secondary_backend')}"
    )
    rules: Mapping[str, Any] = result.get("rules", {})
    for key in (
        "rule1_flux_pca",
        "rule2_default_network",
        "rule3_spatial_pooling",
        "rule4_resolution_512",
        "rule5_statistics_default",
        "stage2_masking",
    ):
        block = rules.get(key)
        if not block:
            continue
        print(f"  {key}: {block.get('verdict')}")
        for reason in block.get("reasons", ())[:5]:
            print(f"    reason: {reason}")
    r6 = rules.get("rule6_ranking", {})
    if r6.get("complete"):
        print("  rule6_ranking:")
        for idx, row in enumerate(r6.get("ranking", ()), start=1):
            print(
                f"    {idx:2d}. {row['arm']:15s}"
                f" rel_crps={row['mean_rel_crps']:.4f}"
                f" mean_s={row['mean_seconds']:.2f}"
            )
    else:
        print("  rule6_ranking: incomplete")
