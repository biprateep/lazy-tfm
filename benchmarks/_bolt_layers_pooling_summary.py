# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Family-clustered summary and decision rules for #953 steps 2-3.

Pure NumPy/Pandas summarization for ``benchmarks/bolt_layers_pooling.py`` so
the statistical rules and unit tests run without ``torch`` or
``transformers``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import pathlib
from typing import Any

import _common
import numpy as np
import pandas as pd

REFERENCE_ARM = "L6-mean"
REFERENCE_ONLY_ARM = "L6-mean_only"
SPATIAL_ARM = "L6-spatial"
BASE_CANDIDATE_ARMS: tuple[str, ...] = (
    "L2-mean",
    "L3-mean",
    "L4-mean",
    "L3+L6-mean",
    "L6-spatial",
    "L6-stats",
    "L6-reg",
)
STAGE1_ARMS: tuple[str, ...] = (REFERENCE_ARM, *BASE_CANDIDATE_ARMS)

SELECTION_FAMILIES: dict[str, tuple[str, ...]] = {
    "gesture_mid_air": (
        "gesture_mid_air_d1",
        "gesture_mid_air_d2",
        "gesture_mid_air_d3",
    ),
    "dodger_loop": (
        "dodger_loop_day",
        "dodger_loop_game",
        "dodger_loop_weekend",
    ),
    "asphalt": (
        "asphalt_obstacles_coordinates",
        "asphalt_pavement_type_coordinates",
        "asphalt_regularity_coordinates",
    ),
    "japanese_vowels": ("japanese_vowels",),
    "animals": ("animals",),
    "ldfpa": ("ldfpa",),
}
CONFIRMATION_FAMILIES: dict[str, tuple[str, ...]] = {
    "wiimote": (
        "all_gesture_wiimote_x",
        "all_gesture_wiimote_y",
        "all_gesture_wiimote_z",
        "pickup_gesture_wiimote_z",
        "shake_gesture_wiimote_z",
    ),
    "gesture_pebble": ("gesture_pebble_z1", "gesture_pebble_z2"),
    "physionet": ("physionet2012", "physionet2019"),
    "plaid": ("plaid",),
    "character_trajectories": ("character_trajectories",),
    "seabirds": ("seabirds",),
    "spoken_arabic_digits": ("spoken_arabic_digits",),
    "taxi": ("taxi",),
    "abf": ("abf",),
    "melbourne_pedestrian": ("melbourne_pedestrian",),
    "vehicles": ("vehicles",),
    "garment": ("garment",),
    "mimic3": ("mimic3",),
}
SMALL_TEST_DATASETS: frozenset[str] = frozenset({"garment", "mimic3"})


def _flatten_families(
    families: Mapping[str, tuple[str, ...]],
) -> tuple[str, ...]:
    """Returns sorted unique dataset names belonging to ``families``."""
    items: list[str] = []
    for members in families.values():
        items.extend(members)
    return tuple(sorted(items))


SELECTION_DATASETS: tuple[str, ...] = _flatten_families(SELECTION_FAMILIES)
CONFIRMATION_DATASETS: tuple[str, ...] = _flatten_families(
    CONFIRMATION_FAMILIES
)
CONFIRMATION_FAMILIES_LARGE: dict[str, tuple[str, ...]] = {
    fam: items
    for fam, items in CONFIRMATION_FAMILIES.items()
    if all(ds not in SMALL_TEST_DATASETS for ds in items)
}


def _build_dataset_maps() -> tuple[dict[str, str], dict[str, str]]:
    """Builds dataset-to-family and dataset-to-split lookup dictionaries."""
    family_map: dict[str, str] = {}
    split_map: dict[str, str] = {}
    for fam, items in SELECTION_FAMILIES.items():
        for ds in items:
            family_map[ds] = fam
            split_map[ds] = "selection"
    for fam, items in CONFIRMATION_FAMILIES.items():
        for ds in items:
            family_map[ds] = fam
            split_map[ds] = "confirmation"
    return family_map, split_map


FAMILY_BY_DATASET, SPLIT_BY_DATASET = _build_dataset_maps()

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
EXPECTED_SEEDS: tuple[int, ...] = (0, 1, 2)
DECIDING_BACKEND = "tabpfn"
AGREEMENT_BACKEND = "tabicl"
STAGE1_MIN_GAIN = 0.005
STAGE1_TIE_TOL = 0.002
STAGE2_MIN_GAIN = 0.01
PLASTICC_MAX_WORSE_PCT = 2.0
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
EXPECTED_FEV_TASKS = 35
EXPECTED_FEV_SOURCES = 8


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes optional columns and keeps last row per key."""
    work = df.copy()
    defaults: dict[str, Any] = {
        "suite": "pyrregular",
        "target": "",
        "version": "",
        "params": "{}",
        "status": "ok",
        "source": "",
        "family": "",
        "error": "",
    }
    for col, val in defaults.items():
        if col not in work.columns:
            work[col] = val
    for col in (
        "suite",
        "dataset",
        "target",
        "arm",
        "backend",
        "version",
        "params",
        "status",
        "source",
        "family",
    ):
        work[col] = work[col].fillna("").astype(str)
    work["error"] = (
        work["error"]
        .astype(object)
        .where(work["error"].notna(), "")
        .astype(str)
    )
    work["seed"] = pd.to_numeric(work["seed"], errors="raise").astype(int)
    for col in ("brier", "crps", "scale"):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
    return _common.keep_last_rows(work, KEY_COLUMNS)


def _split_arm_label(arm: str) -> tuple[tuple[int, ...], str, bool] | None:
    """Parses ``L<layers>-<pool>[_only]`` into ``(layers, pool, is_only)``."""
    is_only = arm.endswith("_only")
    core = arm.removesuffix("_only")
    if "-" not in core or not core.startswith("L"):
        return None
    layer_part, pool = core.split("-", 1)
    try:
        layers = tuple(
            int(tok.removeprefix("L")) for tok in layer_part[1:].split("+")
        )
    except ValueError:
        return None
    if not layers or pool not in ("mean", "spatial", "stats", "reg"):
        return None
    return layers, pool, is_only


def _family_paired_bss(
    dedup: pd.DataFrame,
    arm: str,
    ref_arm: str,
    families: Mapping[str, tuple[str, ...]],
    *,
    backend: str,
    seeds: Sequence[int] = EXPECTED_SEEDS,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Computes family-weighted paired Brier-skill gain ``arm - ref_arm``."""
    pyr = dedup.loc[
        (dedup["suite"] == "pyrregular") & (dedup["status"] == "ok")
    ]
    base_rows = pyr.loc[pyr["arm"] == "no_series"]
    base_map: dict[str, float] = {}
    for rec in base_rows.to_dict(orient="records"):
        val = float(rec["brier"])
        if math.isfinite(val) and val > 0.0:
            base_map[str(rec["dataset"])] = val

    bk = pyr.loc[pyr["backend"] == backend]
    lookup: dict[tuple[str, str, int], float] = {}
    for rec in bk.to_dict(orient="records"):
        brier = rec["brier"]
        if brier is None or not math.isfinite(float(brier)):
            continue
        ds = str(rec["dataset"])
        if ds not in base_map:
            continue
        bs = 1.0 - float(brier) / base_map[ds]
        lookup[(ds, str(rec["arm"]), int(rec["seed"]))] = bs

    seed_set = tuple(int(s) for s in seeds)
    missing: list[str] = []
    fam_diffs: dict[str, float] = {}
    ds_diffs: dict[str, float] = {}
    for fam, members in families.items():
        member_vals: list[float] = []
        fam_ok = True
        for ds in members:
            arm_seeds = [lookup.get((ds, arm, s)) for s in seed_set]
            ref_seeds = [lookup.get((ds, ref_arm, s)) for s in seed_set]
            if ds not in base_map:
                missing.append(f"{ds}:no_series")
                fam_ok = False
                continue
            for s, val in zip(seed_set, arm_seeds, strict=True):
                if val is None:
                    missing.append(f"{ds}:{arm}:s{s}")
                    fam_ok = False
            for s, val in zip(seed_set, ref_seeds, strict=True):
                if val is None:
                    missing.append(f"{ds}:{ref_arm}:s{s}")
                    fam_ok = False
            if all(v is not None for v in arm_seeds) and all(
                v is not None for v in ref_seeds
            ):
                a_mean = float(np.mean([v for v in arm_seeds if v is not None]))
                r_mean = float(np.mean([v for v in ref_seeds if v is not None]))
                diff = a_mean - r_mean
                ds_diffs[ds] = diff
                member_vals.append(diff)
        if fam_ok and len(member_vals) == len(members):
            fam_diffs[fam] = float(np.mean(member_vals))

    complete = not missing and len(fam_diffs) == len(families)
    if fam_diffs:
        vals = np.asarray(list(fam_diffs.values()), dtype=np.float64)
        mean_val = float(np.mean(vals))
        lo, hi = _common.paired_bootstrap_ci(
            vals, n_boot=n_boot, seed=seed, alpha=0.05
        )
        wins = int(np.sum(vals > 0.0))
    else:
        mean_val = float("nan")
        lo, hi = float("nan"), float("nan")
        wins = 0
    return {
        "arm": arm,
        "ref_arm": ref_arm,
        "backend": backend,
        "n_families": len(fam_diffs),
        "expected_families": len(families),
        "complete": complete,
        "missing": sorted(missing),
        "mean": mean_val,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "family_wins": wins,
        "per_family": fam_diffs,
        "per_dataset": ds_diffs,
    }


def _tie_break_key(
    arm: str, mean_gain: float, best_mean: float
) -> tuple[Any, ...]:
    """Prefers ``L6-spatial``, then single-layer, within ``STAGE1_TIE_TOL``."""
    parsed = _split_arm_label(arm)
    n_layers = len(parsed[0]) if parsed is not None else 99
    within_tol = (best_mean - mean_gain) <= STAGE1_TIE_TOL
    if not within_tol:
        return (1, 1, n_layers, -mean_gain, arm)
    is_spatial_pref = 0 if arm == SPATIAL_ARM else 1
    is_single = 0 if n_layers == 1 else 1
    return (0, is_spatial_pref, is_single, -mean_gain, arm)


def select_stage1_winner(
    df: pd.DataFrame,
    *,
    seeds: Sequence[int] = EXPECTED_SEEDS,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluates Stage 1 selection families and chooses at most one winner."""
    dedup = _normalize(df)
    pyr_sel = dedup.loc[
        (dedup["suite"] == "pyrregular")
        & (dedup["backend"] == DECIDING_BACKEND)
        & (dedup["dataset"].isin(SELECTION_DATASETS))
    ]
    present_arms = sorted(str(a) for a in pyr_sel["arm"].unique())
    candidates: list[str] = []
    for arm in present_arms:
        if arm in (REFERENCE_ARM, "no_series", "stats"):
            continue
        parsed = _split_arm_label(arm)
        if parsed is not None and not parsed[2]:
            candidates.append(arm)

    arm_stats: dict[str, dict[str, Any]] = {}
    for arm in candidates:
        arm_stats[arm] = _family_paired_bss(
            dedup,
            arm,
            REFERENCE_ARM,
            SELECTION_FAMILIES,
            backend=DECIDING_BACKEND,
            seeds=seeds,
            n_boot=n_boot,
            seed=seed,
        )

    complete_arms = {
        arm: info
        for arm, info in arm_stats.items()
        if info["complete"] and math.isfinite(info["mean"])
    }

    # Check if an interaction arm L*-P* should be screened (complete only).
    best_layer: tuple[str, float] | None = None
    best_pool: tuple[str, float] | None = None
    for arm, info in complete_arms.items():
        parsed = _split_arm_label(arm)
        if parsed is None:
            continue
        layers, pool, _ = parsed
        gain = float(info["mean"])
        if pool == "mean" and layers != (6,) and gain > 0.0:
            if best_layer is None or gain > best_layer[1]:
                tag = "L" + "+".join(str(x) for x in layers)
                best_layer = (tag, gain)
        if layers == (6,) and pool != "mean" and gain > 0.0:
            if best_pool is None or gain > best_pool[1]:
                best_pool = (pool, gain)
    recommended_interaction: str | None = None
    if best_layer is not None and best_pool is not None:
        cand = f"{best_layer[0]}-{best_pool[0]}"
        if cand not in complete_arms:
            recommended_interaction = cand

    missing_base = [
        arm for arm in BASE_CANDIDATE_ARMS if arm not in complete_arms
    ]
    selection_complete = (
        not missing_base
        and recommended_interaction is None
        and bool(complete_arms)
    )
    if not complete_arms:
        return {
            "status": "incomplete",
            "winner": None,
            "selection_complete": False,
            "missing_base": missing_base,
            "recommended_interaction": recommended_interaction,
            "arms": arm_stats,
        }
    best_mean = max(float(info["mean"]) for info in complete_arms.values())
    ranked = sorted(
        complete_arms,
        key=lambda arm: _tie_break_key(
            arm, float(complete_arms[arm]["mean"]), best_mean
        ),
    )
    winner = ranked[0]
    win_gain = float(complete_arms[winner]["mean"])
    status = "advance" if win_gain >= STAGE1_MIN_GAIN else "stop_early"
    return {
        "status": status,
        "winner": winner,
        "winner_gain": win_gain,
        "selection_complete": selection_complete,
        "missing_base": missing_base,
        "recommended_interaction": recommended_interaction,
        "arms": arm_stats,
    }


def _regression_pair_check(
    dedup: pd.DataFrame,
    arm: str,
    ref_arm: str,
    *,
    seeds: Sequence[int],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Checks PLAsTiCC and fev-bench regression rows for ``arm / ref_arm``."""
    reg = dedup.loc[
        (dedup["suite"] == "regression")
        & (dedup["backend"] == DECIDING_BACKEND)
    ]
    seed_set = tuple(int(s) for s in seeds)
    pl_rows = reg.loc[
        (reg["dataset"] == "plasticc_ddf") & (reg["status"] == "ok")
    ]
    pl_map: dict[tuple[str, int], float] = {}
    for rec in pl_rows.to_dict(orient="records"):
        val = rec["crps"]
        if val is not None and math.isfinite(float(val)) and float(val) > 0.0:
            pl_map[(str(rec["arm"]), int(rec["seed"]))] = float(val)
    pl_pcts: list[float] = []
    pl_missing: list[str] = []
    for sd in seed_set:
        a_val = pl_map.get((arm, sd))
        r_val = pl_map.get((ref_arm, sd))
        if a_val is None or r_val is None:
            pl_missing.append(f"plasticc_ddf:s{sd}")
        else:
            pl_pcts.append((a_val - r_val) / r_val * 100.0)
    pl_complete = not pl_missing and len(pl_pcts) == len(seed_set)
    pl_disagrees = bool(
        pl_complete and all(pct > PLASTICC_MAX_WORSE_PCT for pct in pl_pcts)
    )

    fev = reg.loc[reg["dataset"].str.startswith("fev_bench/")]
    excluded_fev = set(
        fev.loc[fev["status"] == "excluded", "dataset"].astype(str)
    )
    fev_ok = fev.loc[fev["status"] == "ok"]
    fev_datasets = sorted(set(fev["dataset"].astype(str)) - excluded_fev)
    fev_lookup: dict[tuple[str, str, int], tuple[str, float]] = {}
    for rec in fev_ok.to_dict(orient="records"):
        val = rec["crps"]
        if val is not None and math.isfinite(float(val)) and float(val) > 0.0:
            fev_lookup[
                (str(rec["dataset"]), str(rec["arm"]), int(rec["seed"]))
            ] = (
                str(rec["source"]),
                float(val),
            )
    fev_missing: list[str] = []
    by_source: dict[str, list[float]] = {}
    for ds in fev_datasets:
        logs: list[float] = []
        src_name: str | None = None
        ds_ok = True
        for sd in seed_set:
            a_ent = fev_lookup.get((ds, arm, sd))
            r_ent = fev_lookup.get((ds, ref_arm, sd))
            if a_ent is None or r_ent is None:
                fev_missing.append(f"{ds}:s{sd}")
                ds_ok = False
            else:
                src_name = r_ent[0]
                logs.append(math.log(a_ent[1] / r_ent[1]))
        if ds_ok and src_name is not None and len(logs) == len(seed_set):
            by_source.setdefault(src_name, []).append(float(np.mean(logs)))

    n_present_fev = len(fev_datasets) + len(excluded_fev)
    fev_complete = (
        not fev_missing
        and n_present_fev >= EXPECTED_FEV_TASKS
        and len(by_source) >= EXPECTED_FEV_SOURCES
    )
    if not fev_complete and n_present_fev < EXPECTED_FEV_TASKS:
        fev_missing.append(
            f"fev_bench_tasks:{n_present_fev}/{EXPECTED_FEV_TASKS}"
        )
    if by_source:
        src_means = np.asarray(
            [float(np.mean(vals)) for vals in by_source.values()],
            dtype=np.float64,
        )
        mean_log = float(np.mean(src_means))
        lo_log, hi_log = _common.paired_bootstrap_ci(
            src_means, n_boot=n_boot, seed=seed, alpha=0.05
        )
        gmr = float(math.exp(mean_log))
        ci_lo = (
            float(math.exp(lo_log)) if math.isfinite(lo_log) else float("nan")
        )
        ci_hi = (
            float(math.exp(hi_log)) if math.isfinite(hi_log) else float("nan")
        )
        fev_disagrees = bool(math.isfinite(ci_lo) and ci_lo > 1.0)
    else:
        gmr, ci_lo, ci_hi = float("nan"), float("nan"), float("nan")
        fev_disagrees = False

    return {
        "arm": arm,
        "ref_arm": ref_arm,
        "complete": pl_complete and fev_complete,
        "disagrees": pl_disagrees or fev_disagrees,
        "plasticc": {
            "complete": pl_complete,
            "missing": pl_missing,
            "pct_worse_by_seed": pl_pcts,
            "mean_pct_worse": float(np.mean(pl_pcts))
            if pl_pcts
            else float("nan"),
            "disagrees": pl_disagrees,
        },
        "fev_bench": {
            "complete": fev_complete,
            "missing": fev_missing,
            "n_sources": len(by_source),
            "n_tasks": len(fev_datasets),
            "n_excluded": len(excluded_fev),
            "gmr": gmr,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "disagrees": fev_disagrees,
        },
    }


def summarize_frames(
    df: pd.DataFrame,
    *,
    winner: str | None = None,
    seeds: Sequence[int] = EXPECTED_SEEDS,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluates Stage 1 and Stage 2 rules on combined study rows."""
    dedup = _normalize(df)
    stage1 = select_stage1_winner(dedup, seeds=seeds, n_boot=n_boot, seed=seed)
    chosen = winner if winner is not None else stage1.get("winner")
    if chosen is None:
        return {
            "stage1": stage1,
            "winner": None,
            "confirmation": None,
            "regression": None,
            "verdict": "undecided",
            "reasons": ["no complete Stage 1 candidate arm"],
            "n_boot": n_boot,
            "seed": seed,
        }
    if (
        stage1.get("selection_complete")
        and stage1.get("status") == "stop_early"
        and winner is None
    ):
        return {
            "stage1": stage1,
            "winner": chosen,
            "confirmation": None,
            "regression": None,
            "verdict": "stop_early",
            "reasons": [
                f"best Stage 1 arm {chosen} gained "
                f"{stage1['winner_gain']:+.4f} < +{STAGE1_MIN_GAIN:.3f}"
            ],
            "n_boot": n_boot,
            "seed": seed,
        }

    pfn_13 = _family_paired_bss(
        dedup,
        chosen,
        REFERENCE_ARM,
        CONFIRMATION_FAMILIES,
        backend=DECIDING_BACKEND,
        seeds=seeds,
        n_boot=n_boot,
        seed=seed,
    )
    pfn_11 = _family_paired_bss(
        dedup,
        chosen,
        REFERENCE_ARM,
        CONFIRMATION_FAMILIES_LARGE,
        backend=DECIDING_BACKEND,
        seeds=seeds,
        n_boot=n_boot,
        seed=seed,
    )
    icl_13 = _family_paired_bss(
        dedup,
        chosen,
        REFERENCE_ARM,
        CONFIRMATION_FAMILIES,
        backend=AGREEMENT_BACKEND,
        seeds=seeds,
        n_boot=n_boot,
        seed=seed,
    )
    vs_stats = _family_paired_bss(
        dedup,
        chosen,
        "stats",
        CONFIRMATION_FAMILIES,
        backend=DECIDING_BACKEND,
        seeds=seeds,
        n_boot=n_boot,
        seed=seed,
    )
    reg_combo = _regression_pair_check(
        dedup, chosen, REFERENCE_ARM, seeds=seeds, n_boot=n_boot, seed=seed
    )
    reg_only = _regression_pair_check(
        dedup,
        f"{chosen}_only",
        REFERENCE_ONLY_ARM,
        seeds=seeds,
        n_boot=n_boot,
        seed=seed,
    )

    complete = (
        pfn_13["complete"]
        and pfn_11["complete"]
        and icl_13["complete"]
        and reg_combo["complete"]
        and reg_only["complete"]
    )
    reasons: list[str] = []
    if not complete:
        if not pfn_13["complete"]:
            n_miss = len(pfn_13["missing"])
            reasons.append(f"incomplete TabPFN confirmation ({n_miss} missing)")
        if not icl_13["complete"]:
            n_miss = len(icl_13["missing"])
            reasons.append(f"incomplete TabICL confirmation ({n_miss} missing)")
        if not reg_combo["complete"]:
            reasons.append("incomplete regression combo rows")
        if not reg_only["complete"]:
            reasons.append("incomplete regression _only rows")
        verdict = "undecided"
    elif reg_combo["disagrees"] or reg_only["disagrees"]:
        if reg_combo["disagrees"]:
            reasons.append(
                f"regression disagrees for {chosen} vs {REFERENCE_ARM}"
            )
        if reg_only["disagrees"]:
            reasons.append(
                f"regression disagrees for {chosen}_only vs "
                f"{REFERENCE_ONLY_ARM}"
            )
        verdict = "regression_disagrees"
    else:
        checks = {
            "mean>=0.01": pfn_13["mean"] >= STAGE2_MIN_GAIN,
            "ci95>0": pfn_13["ci_low"] > 0.0,
            "wins>50%": pfn_13["family_wins"] > len(CONFIRMATION_FAMILIES) / 2,
            "large11_ci95>0": pfn_11["mean"] > 0.0 and pfn_11["ci_low"] > 0.0,
            "tabicl>0": icl_13["mean"] > 0.0,
        }
        if all(checks.values()):
            verdict = "improves"
            reasons.append("all 6 Stage 2 criteria met")
        elif (
            math.isfinite(pfn_13["ci_high"])
            and pfn_13["ci_high"] < STAGE2_MIN_GAIN
        ):
            verdict = "does_not_improve"
            reasons.append(
                f"upper 95% CI {pfn_13['ci_high']:+.4f} < "
                f"+{STAGE2_MIN_GAIN:.2f}"
            )
        else:
            verdict = "undecided"
            reasons.extend(
                f"unmet: {name}" for name, ok in checks.items() if not ok
            )

    if stage1.get("selection_complete"):
        if stage1.get("status") == "stop_early":
            reasons.insert(
                0,
                f"Stage 1 stopped early (best arm {stage1['winner']} gained "
                f"{stage1['winner_gain']:+.4f} < +{STAGE1_MIN_GAIN:.3f})",
            )
            verdict = "undecided"
        elif stage1.get("winner") != chosen:
            reasons.insert(
                0,
                f"Stage 1 selected {stage1['winner']!r}, which disagrees "
                f"with --winner {chosen!r}",
            )
            verdict = "undecided"
    else:
        reasons.insert(0, "no complete Stage 1 selection rows")
        if verdict == "improves":
            verdict = "undecided"

    return {
        "stage1": stage1,
        "winner": chosen,
        "complete": complete,
        "confirmation": {
            "pfn_13": pfn_13,
            "pfn_11": pfn_11,
            "icl_13": icl_13,
            "vs_stats": vs_stats,
        },
        "regression": {"combo": reg_combo, "only": reg_only},
        "verdict": verdict,
        "reasons": reasons,
        "n_boot": n_boot,
        "seed": seed,
    }


def summarize(
    csv_paths: pathlib.Path | Sequence[pathlib.Path],
    *,
    winner: str | None = None,
    seeds: Sequence[int] = EXPECTED_SEEDS,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Loads one or more CSVs, checks manifests, and evaluates all rules."""
    paths = (
        [pathlib.Path(csv_paths)]
        if isinstance(csv_paths, (str, pathlib.Path))
        else [pathlib.Path(p) for p in csv_paths]
    )
    frames: list[pd.DataFrame] = []
    for path in paths:
        _common.check_manifest_consistent(path)
        frames.append(pd.read_csv(path))
    combined = (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    )
    return summarize_frames(
        combined, winner=winner, seeds=seeds, n_boot=n_boot, seed=seed
    )


def format_summary(summary: Mapping[str, Any]) -> str:
    """Formats a ``summarize_frames`` output dictionary for stdout."""
    lines = [
        "bolt_layers_pooling summary "
        f"(n_boot={summary['n_boot']}, seed={summary['seed']})",
        f"Verdict: {summary['verdict']} | Winner: {summary.get('winner')}",
    ]
    if summary.get("reasons"):
        lines.append("Reasons: " + "; ".join(summary["reasons"]))
    s1 = summary.get("stage1") or {}
    if s1.get("arms"):
        lines.append(
            f"Stage 1 ({s1.get('status')}, "
            f"interaction={s1.get('recommended_interaction')}):"
        )
        for arm, info in sorted(s1["arms"].items()):
            lines.append(
                f"  {arm:14s}: fam_d={info['mean']:+.4f} "
                f"[{info['ci_low']:+.4f},{info['ci_high']:+.4f}] "
                f"wins={info['family_wins']}/{info['expected_families']} "
                f"complete={info['complete']}"
            )
    conf = summary.get("confirmation")
    if conf is not None:
        p13 = conf["pfn_13"]
        p11 = conf["pfn_11"]
        i13 = conf["icl_13"]
        lines.append(
            f"Confirmation TabPFN (13 fam): {p13['mean']:+.4f} "
            f"[{p13['ci_low']:+.4f},{p13['ci_high']:+.4f}] "
            f"wins={p13['family_wins']}/{p13['expected_families']}"
        )
        lines.append(
            f"Confirmation TabPFN (11 fam, n_test>=30): {p11['mean']:+.4f} "
            f"[{p11['ci_low']:+.4f},{p11['ci_high']:+.4f}]"
        )
        lines.append(
            f"Confirmation TabICL (13 fam): {i13['mean']:+.4f} "
            f"[{i13['ci_low']:+.4f},{i13['ci_high']:+.4f}]"
        )
    reg = summary.get("regression")
    if reg is not None:
        for label in ("combo", "only"):
            ent = reg[label]
            fev = ent["fev_bench"]
            pl = ent["plasticc"]
            lines.append(
                f"Regression ({label}, {ent['arm']} vs {ent['ref_arm']}): "
                f"fev GMR={fev['gmr']:.4f} "
                f"[{fev['ci_low']:.4f},{fev['ci_high']:.4f}] "
                f"(n_src={fev['n_sources']}) | "
                f"PLAsTiCC={pl['mean_pct_worse']:+.2f}% "
                f"disagrees={ent['disagrees']}"
            )
    return "\n".join(lines)
