# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Paired statistical summarization for ``benchmarks/ordinal_unseen.py``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import math
import pathlib
from typing import Any, Literal

import _common
import numpy as np
import pandas as pd

TaskKind = Literal["regression", "classification"]
PositionKind = Literal["end", "interior"]


@dataclasses.dataclass(frozen=True)
class OrdinalSpec:
    """Specification of one ordered column and its held-out levels."""

    dataset: str
    group: str
    task: TaskKind
    column: str
    levels: tuple[Any, ...]
    end_levels: tuple[Any, ...]
    interior_levels: tuple[Any, ...]
    missing_tokens: tuple[Any, ...] = ()


SPECS: tuple[OrdinalSpec, ...] = (
    # Real regression datasets (primary R2 adoption rule).
    OrdinalSpec(
        dataset="diamonds",
        group="regression",
        task="regression",
        column="cut",
        levels=("Fair", "Good", "Very Good", "Premium", "Ideal"),
        end_levels=("Fair", "Ideal"),
        interior_levels=("Very Good",),
    ),
    OrdinalSpec(
        dataset="diamonds",
        group="regression",
        task="regression",
        column="color",
        levels=("J", "I", "H", "G", "F", "E", "D"),
        end_levels=("J", "D"),
        interior_levels=("G",),
    ),
    OrdinalSpec(
        dataset="diamonds",
        group="regression",
        task="regression",
        column="clarity",
        levels=("I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"),
        end_levels=("I1", "IF"),
        interior_levels=("VS2",),
    ),
    OrdinalSpec(
        dataset="ames_housing",
        group="regression",
        task="regression",
        column="Exter_Qual",
        levels=("Fair", "Typical", "Good", "Excellent"),
        end_levels=("Fair", "Excellent"),
        interior_levels=("Typical", "Good"),
    ),
    OrdinalSpec(
        dataset="ames_housing",
        group="regression",
        task="regression",
        column="Overall_Qual",
        levels=(
            "Very_Poor",
            "Poor",
            "Fair",
            "Below_Average",
            "Average",
            "Above_Average",
            "Good",
            "Very_Good",
            "Excellent",
            "Very_Excellent",
        ),
        end_levels=("Very_Excellent",),
        interior_levels=("Average", "Good"),
    ),
    OrdinalSpec(
        dataset="ames_housing",
        group="regression",
        task="regression",
        column="Heating_QC",
        levels=("Poor", "Fair", "Typical", "Good", "Excellent"),
        end_levels=("Excellent",),
        interior_levels=("Typical", "Good"),
    ),
    OrdinalSpec(
        dataset="ctr23_health_insurance",
        group="regression",
        task="regression",
        column="education",
        levels=(
            "<9years",
            "9-11years",
            "12years",
            "13-15years",
            "16years",
            ">16years",
        ),
        end_levels=("<9years", ">16years"),
        interior_levels=("12years", "13-15years"),
    ),
    OrdinalSpec(
        dataset="kings_county",
        group="regression",
        task="regression",
        column="condition",
        levels=(1.0, 2.0, 3.0, 4.0, 5.0),
        end_levels=(1.0, 5.0),
        interior_levels=(3.0,),
    ),
    OrdinalSpec(
        dataset="kings_county",
        group="regression",
        task="regression",
        column="view",
        levels=(0.0, 1.0, 2.0, 3.0, 4.0),
        end_levels=(0.0, 4.0),
        interior_levels=(2.0,),
    ),
    OrdinalSpec(
        dataset="ctr23_miami_housing",
        group="regression",
        task="regression",
        column="structure_quality",
        levels=(1, 2, 3, 4, 5),
        end_levels=(1, 5),
        interior_levels=(2, 3, 4),
    ),
    OrdinalSpec(
        dataset="ctr23_student_performance_por",
        group="regression",
        task="regression",
        column="studytime",
        levels=(1, 2, 3, 4),
        end_levels=(1, 4),
        interior_levels=(2, 3),
    ),
    OrdinalSpec(
        dataset="ctr23_student_performance_por",
        group="regression",
        task="regression",
        column="Walc",
        levels=(1, 2, 3, 4, 5),
        end_levels=(1, 5),
        interior_levels=(3,),
    ),
    OrdinalSpec(
        dataset="ctr23_solar_flare",
        group="regression",
        task="regression",
        column="evolution",
        levels=(1.0, 2.0, 3.0),
        end_levels=(1.0, 3.0),
        interior_levels=(2.0,),
    ),
    OrdinalSpec(
        dataset="bike_sharing",
        group="regression",
        task="regression",
        column="weather",
        levels=("0", "2", "3", "1"),
        end_levels=("0",),
        interior_levels=("2", "3"),
    ),
    # Cyclic regression controls (reported separately).
    OrdinalSpec(
        dataset="ctr23_forest_fires",
        group="cyclic",
        task="regression",
        column="day",
        levels=("mon", "tue", "wed", "thu", "fri", "sat", "sun"),
        end_levels=("mon", "sun"),
        interior_levels=("thu",),
    ),
    OrdinalSpec(
        dataset="kings_county",
        group="cyclic",
        task="regression",
        column="date_month",
        levels=tuple(str(m) for m in range(1, 13)),
        end_levels=("1", "12"),
        interior_levels=("6",),
    ),
    OrdinalSpec(
        dataset="bike_sharing",
        group="cyclic",
        task="regression",
        column="month",
        levels=tuple(range(1, 13)),
        end_levels=(1, 12),
        interior_levels=(6,),
    ),
    # Synthetic controls (reported separately).
    OrdinalSpec(
        dataset="synthetic_monotonic",
        group="synthetic_monotonic",
        task="regression",
        column="grade",
        levels=("L0", "L1", "L2", "L3", "L4"),
        end_levels=("L0", "L4"),
        interior_levels=("L2",),
    ),
    OrdinalSpec(
        dataset="synthetic_ushaped",
        group="synthetic_ushaped",
        task="regression",
        column="grade",
        levels=("L0", "L1", "L2", "L3", "L4"),
        end_levels=("L0", "L4"),
        interior_levels=("L2",),
    ),
    # Real classification datasets (reported separately).
    OrdinalSpec(
        dataset="tabarena_customer_satisfaction_in_airline",
        group="classification",
        task="classification",
        column="Class",
        levels=("Eco", "Eco Plus", "Business"),
        end_levels=("Eco", "Business"),
        interior_levels=("Eco Plus",),
    ),
    OrdinalSpec(
        dataset="tabarena_customer_satisfaction_in_airline",
        group="classification",
        task="classification",
        column="Seatcomfort",
        levels=("0", "1", "2", "3", "4", "5"),
        end_levels=("0", "5"),
        interior_levels=("3",),
    ),
    OrdinalSpec(
        dataset="tabarena_hr_analytics_job_change_of_data_scientists",
        group="classification",
        task="classification",
        column="education_level",
        levels=(
            "Primary School",
            "High School",
            "Graduate",
            "Masters",
            "Phd",
        ),
        end_levels=("Primary School", "Phd"),
        interior_levels=("Graduate",),
        missing_tokens=("nan",),
    ),
    OrdinalSpec(
        dataset="tabarena_in_vehicle_coupon_recommendation",
        group="classification",
        task="classification",
        column="education",
        levels=(
            "Some High School",
            "High School Graduate",
            "Some college - no degree",
            "Associates degree",
            "Bachelors degree",
            "Graduate degree (Masters or Doctorate)",
        ),
        end_levels=(
            "Some High School",
            "Graduate degree (Masters or Doctorate)",
        ),
        interior_levels=("Associates degree",),
    ),
    OrdinalSpec(
        dataset="tabarena_credit_g",
        group="classification",
        task="classification",
        column="employment_since",
        levels=(
            "unemployed",
            "< 1 year",
            "1 <= ... < 4 years",
            "4 <= ... < 7 years",
            ">= 7 years",
        ),
        end_levels=("unemployed", ">= 7 years"),
        interior_levels=("1 <= ... < 4 years",),
    ),
    OrdinalSpec(
        dataset="tabarena_ecommerce_shipping_data",
        group="classification",
        task="classification",
        column="Product_importance",
        levels=("low", "medium", "high"),
        end_levels=("low", "high"),
        interior_levels=("medium",),
    ),
)

_STRING_COLUMNS: tuple[str, ...] = (
    "dataset",
    "group",
    "column",
    "held_out_level",
    "position_kind",
    "treatment",
    "backend",
    "version",
    "params",
    "seed",
    "status",
    "error",
)
_STRING_DTYPE: dict[str, type[str]] = {col: str for col in _STRING_COLUMNS}

TREATMENTS: tuple[str, ...] = ("missing", "rank", "insert")
POSITION_KINDS: tuple[str, ...] = ("end", "interior")
GROUPS: tuple[str, ...] = (
    "regression",
    "cyclic",
    "synthetic_monotonic",
    "synthetic_ushaped",
    "classification",
)
KEY_COLUMNS: tuple[str, ...] = (
    "dataset",
    "group",
    "column",
    "held_out_level",
    "position_kind",
    "treatment",
    "backend",
    "version",
    "params",
    "seed",
)
SLOT_COLUMNS: tuple[str, ...] = (
    "dataset",
    "group",
    "column",
    "held_out_level",
    "position_kind",
    "backend",
    "version",
    "params",
    "seed",
)

MIN_REGRESSION_DATASETS = 5
MIN_CRPS_IMPROVEMENT = 0.05
MAX_COV90_DEGRADATION = 0.05
RANK_PREFERENCE_MARGIN = 0.02
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0


def _safe_log_ratio(num: float, den: float) -> float:
    """Returns ``log(num / den)`` when both are finite and positive."""
    if math.isfinite(num) and math.isfinite(den) and num > 0.0 and den > 0.0:
        return math.log(num / den)
    return float("nan")


def _mean_finite(values: Sequence[float]) -> float:
    """Returns the float64 mean over finite entries, or NaN if none exist."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")


def _as_float(value: Any) -> float:
    """Converts a cell value to float, returning NaN when missing."""
    if value is None or pd.isna(value):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def read_results_csv(path: pathlib.Path) -> pd.DataFrame:
    """Reads a study CSV preserving key/status columns as exact strings."""
    df = pd.read_csv(path, dtype=_STRING_DTYPE)
    for col in _STRING_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna("")
    return df


def _check_csv_consistency(df: pd.DataFrame, path: pathlib.Path) -> None:
    """Rejects duplicate keys and mixed counts within one held-out level."""
    missing = [col for col in KEY_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing key columns: {missing}")
    dupes = df.duplicated(subset=list(KEY_COLUMNS), keep=False)
    if dupes.any():
        count = int(dupes.sum())
        raise ValueError(f"{path} contains {count} duplicate key rows")
    ok_rows = df.loc[df["status"] == "ok"]
    if ok_rows.empty:
        return
    group_cols = [
        "dataset",
        "group",
        "column",
        "held_out_level",
        "position_kind",
        "backend",
        "version",
        "params",
    ]
    for key, grp in ok_rows.groupby(group_cols, dropna=False):
        if (
            grp["n_train"].nunique(dropna=False) > 1
            or grp["n_test"].nunique(dropna=False) > 1
        ):
            raise ValueError(f"{path} mixes n_train/n_test for {key}")


def _collect_triples(
    df: pd.DataFrame,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, str]],
]:
    """Pairs ``(missing, rank, insert)`` rows on each experiment slot."""
    slots: dict[tuple[str, ...], dict[str, dict[str, Any]]] = {}
    for rec in df.to_dict(orient="records"):
        slot = tuple(str(rec[col]) for col in SLOT_COLUMNS)
        slots.setdefault(slot, {})[str(rec["treatment"])] = rec

    ok_triples: list[dict[str, Any]] = []
    unpaired: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []
    all_failed: list[dict[str, str]] = []

    for slot, sides in sorted(slots.items()):
        ds, grp, col, lvl, pos, bk, ver, par, sd = slot
        meta = {
            "dataset": ds,
            "group": grp,
            "column": col,
            "held_out_level": lvl,
            "position_kind": pos,
            "backend": bk,
            "version": ver,
            "params": par,
            "seed": sd,
        }
        missing_tr = [t for t in TREATMENTS if t not in sides]
        if missing_tr:
            unpaired.append(
                {**meta, "reason": f"missing treatments: {missing_tr}"}
            )
            continue
        statuses = {t: str(sides[t]["status"]) for t in TREATMENTS}
        if all(st == "excluded" for st in statuses.values()):
            excluded.append({**meta, "reason": str(sides["missing"]["error"])})
            continue
        if all(st == "error" for st in statuses.values()):
            all_failed.append(
                {
                    **meta,
                    "reason": "; ".join(
                        f"{t}={sides[t].get('error', '')}" for t in TREATMENTS
                    ),
                }
            )
            continue
        if not all(st == "ok" for st in statuses.values()):
            unpaired.append(
                {
                    **meta,
                    "reason": "; ".join(
                        f"{t}={statuses[t]}:{sides[t].get('error', '')}"
                        for t in TREATMENTS
                    ),
                }
            )
            continue
        if grp == "classification":
            bad = [
                t
                for t in TREATMENTS
                if not (
                    math.isfinite(_as_float(sides[t].get("log_loss")))
                    and _as_float(sides[t].get("log_loss")) > 0.0
                    and math.isfinite(_as_float(sides[t].get("brier")))
                    and _as_float(sides[t].get("brier")) > 0.0
                )
            ]
            if bad:
                unpaired.append(
                    {**meta, "reason": f"non-positive/non-finite metric: {bad}"}
                )
                continue
        else:
            bad = [
                t
                for t in TREATMENTS
                if not (
                    math.isfinite(_as_float(sides[t].get("crps")))
                    and _as_float(sides[t].get("crps")) > 0.0
                )
            ]
            if bad:
                unpaired.append(
                    {**meta, "reason": f"non-positive/non-finite crps: {bad}"}
                )
                continue
        ok_triples.append({**meta, "sides": sides})

    return ok_triples, unpaired, excluded, all_failed


def _aggregate_hierarchy(
    triples: Sequence[dict[str, Any]],
    value_fn: Any,
) -> tuple[dict[str, float], dict[str, float], float]:
    """Averages ``seeds -> levels -> backends -> datasets``.

    Args:
        triples: Paired ``(missing, rank, insert)`` records for one
            ``(group, position_kind)``.
        value_fn: Callable mapping one triple dict to a float value.

    Returns:
        ``(by_backend, by_dataset, overall_mean)`` where each key in
        ``by_backend`` is ``"backend:version"`` (with params suffix when
        non-empty) and each dataset receives equal weight in ``overall_mean``.
    """
    level_seed_vals: dict[tuple[str, str, str, str], list[float]] = {}
    for triple in triples:
        val = float(value_fn(triple))
        if not math.isfinite(val):
            continue
        ver = triple["version"]
        par = triple["params"]
        bk_id = f"{triple['backend']}:{ver}" if ver else triple["backend"]
        if par and par != "{}":
            bk_id = f"{bk_id}({par})"
        key = (
            triple["dataset"],
            triple["column"],
            triple["held_out_level"],
            bk_id,
        )
        level_seed_vals.setdefault(key, []).append(val)

    ds_bk_vals: dict[tuple[str, str], list[float]] = {}
    for (ds, _col, _lvl, bk_id), vals in sorted(level_seed_vals.items()):
        ds_bk_vals.setdefault((ds, bk_id), []).append(_mean_finite(vals))

    bk_ds_means: dict[str, list[float]] = {}
    ds_bk_means: dict[str, list[float]] = {}
    for (ds, bk_id), vals in sorted(ds_bk_vals.items()):
        mean_val = _mean_finite(vals)
        bk_ds_means.setdefault(bk_id, []).append(mean_val)
        ds_bk_means.setdefault(ds, []).append(mean_val)

    by_backend = {
        bk_id: _mean_finite(vals) for bk_id, vals in sorted(bk_ds_means.items())
    }
    by_dataset = {
        ds: _mean_finite(vals) for ds, vals in sorted(ds_bk_means.items())
    }
    overall = _mean_finite(list(by_dataset.values()))
    return by_backend, by_dataset, overall


def _slot_key(rec: Mapping[str, Any]) -> tuple[str, ...]:
    """Returns the canonical 9-tuple slot key for a parsed record."""
    return tuple(str(rec[col]) for col in SLOT_COLUMNS)


def _expected_primary_slots(
    runs: Sequence[Mapping[str, Any]],
    specs: Sequence[OrdinalSpec],
) -> tuple[set[str], dict[str, set[tuple[str, ...]]]]:
    """Computes expected primary regression slots from manifest and specs."""
    first = runs[0]
    settings = first.get("comparison_settings", first.get("settings", {}))
    groups_cfg = set(settings.get("groups", GROUPS))
    datasets_cfg = set(settings.get("datasets", []))
    models_cfg = list(settings.get("models", []))
    seeds_cfg = [int(seed) for seed in settings.get("seeds", [])]
    params_cfg = settings.get("params", {})

    expected: dict[str, set[tuple[str, ...]]] = {
        pos: set() for pos in POSITION_KINDS
    }
    if "regression" not in groups_cfg:
        return groups_cfg, expected

    identities = [
        _common.model_identity(mspec, params_cfg) for mspec in models_cfg
    ]
    for spec in specs:
        if spec.group != "regression":
            continue
        if datasets_cfg and spec.dataset not in datasets_cfg:
            continue
        for pos in POSITION_KINDS:
            levels = spec.end_levels if pos == "end" else spec.interior_levels
            for lvl in levels:
                for bk, ver, par_json in identities:
                    for seed in seeds_cfg:
                        expected[pos].add(
                            (
                                spec.dataset,
                                spec.group,
                                spec.column,
                                str(lvl),
                                pos,
                                bk,
                                ver,
                                par_json,
                                str(seed),
                            )
                        )
    return groups_cfg, expected


def _summarize_regression_slice(
    triples: Sequence[dict[str, Any]],
    unpaired_count: int,
    *,
    all_failed_count: int = 0,
    excluded_count: int = 0,
    expected_count: int = 0,
    missing_count: int = 0,
    missing_slots: Sequence[tuple[str, ...]] = (),
    has_manifest: bool = False,
    regression_in_run: bool = True,
    is_primary: bool,
    min_datasets: int,
) -> dict[str, Any]:
    """Summarizes one ``(group, position_kind)`` regression slice."""
    cov90_by_tr: dict[str, float] = {}
    cov95_by_tr: dict[str, float] = {}
    for tr in TREATMENTS:
        _, _, cov90_by_tr[tr] = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _as_float(rec["sides"][t].get("cov90")),
        )
        _, _, cov95_by_tr[tr] = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _as_float(rec["sides"][t].get("cov95")),
        )

    datasets_seen = sorted({rec["dataset"] for rec in triples})
    candidates: dict[str, dict[str, Any]] = {}
    for tr in ("insert", "rank"):
        by_bk, by_ds, mean_log = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _safe_log_ratio(
                _as_float(rec["sides"][t].get("crps")),
                _as_float(rec["sides"]["missing"].get("crps")),
            ),
        )
        _, _, known_mean_log = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _safe_log_ratio(
                _as_float(rec["sides"][t].get("known_crps")),
                _as_float(rec["sides"]["missing"].get("known_crps")),
            ),
        )
        _, _, width_mean_log = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _safe_log_ratio(
                _as_float(rec["sides"][t].get("width90")),
                _as_float(rec["sides"]["missing"].get("width90")),
            ),
        )
        _, _, rmse_mean_log = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _safe_log_ratio(
                _as_float(rec["sides"][t].get("rmse")),
                _as_float(rec["sides"]["missing"].get("rmse")),
            ),
        )
        ds_vals = np.asarray(
            [by_ds[ds] for ds in sorted(by_ds)], dtype=np.float64
        )
        ci_lo, ci_hi = _common.paired_bootstrap_ci(
            ds_vals,
            n_boot=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        geom_ratio = (
            float(math.exp(mean_log))
            if math.isfinite(mean_log)
            else float("nan")
        )
        improvement = (
            1.0 - geom_ratio if math.isfinite(geom_ratio) else float("nan")
        )
        cov90_t = cov90_by_tr[tr]
        cov90_m = cov90_by_tr["missing"]
        cov90_deg = (
            abs(cov90_t - 0.90) - abs(cov90_m - 0.90)
            if math.isfinite(cov90_t) and math.isfinite(cov90_m)
            else float("nan")
        )
        no_backend_worse = bool(by_bk) and all(
            math.isfinite(v) and v <= 0.0 for v in by_bk.values()
        )
        ci_wholly_improves = math.isfinite(ci_hi) and ci_hi < 0.0
        cov90_ok = (
            math.isfinite(cov90_deg) and cov90_deg <= MAX_COV90_DEGRADATION
        )
        crps_ok = (
            math.isfinite(geom_ratio)
            and geom_ratio <= 1.0 - MIN_CRPS_IMPROVEMENT
        )
        passes = bool(
            crps_ok and ci_wholly_improves and no_backend_worse and cov90_ok
        )
        candidates[tr] = {
            "mean_log_ratio": mean_log,
            "geom_ratio": geom_ratio,
            "improvement": improvement,
            "ci_log_lo": ci_lo,
            "ci_log_hi": ci_hi,
            "by_backend": by_bk,
            "by_dataset": by_ds,
            "known_crps_geom_ratio": (
                float(math.exp(known_mean_log))
                if math.isfinite(known_mean_log)
                else float("nan")
            ),
            "width90_geom_ratio": (
                float(math.exp(width_mean_log))
                if math.isfinite(width_mean_log)
                else float("nan")
            ),
            "rmse_geom_ratio": (
                float(math.exp(rmse_mean_log))
                if math.isfinite(rmse_mean_log)
                else float("nan")
            ),
            "cov90": cov90_t,
            "cov95": cov95_by_tr[tr],
            "cov90_degradation": cov90_deg,
            "crps_ok": crps_ok,
            "ci_wholly_improves": ci_wholly_improves,
            "no_backend_worse": no_backend_worse,
            "cov90_ok": cov90_ok,
            "passes": passes,
        }

    result: dict[str, Any] = {
        "n_triples": len(triples),
        "n_datasets": len(datasets_seen),
        "datasets": datasets_seen,
        "unpaired_count": unpaired_count,
        "all_failed_count": all_failed_count,
        "excluded_count": excluded_count,
        "missing_cov90": cov90_by_tr["missing"],
        "missing_cov95": cov95_by_tr["missing"],
        "candidates": candidates,
    }
    if not is_primary:
        return result

    insufficient = len(datasets_seen) < min_datasets
    result["has_manifest"] = has_manifest
    result["expected_count"] = expected_count
    result["missing_count"] = missing_count
    result["missing_slots"] = list(missing_slots)
    result["insufficient_datasets"] = insufficient
    if not has_manifest or not regression_in_run:
        result["decision"] = None
    elif unpaired_count > 0 or all_failed_count > 0 or missing_count > 0:
        result["decision"] = "no_conclusion"
    elif insufficient:
        result["decision"] = "keep_missing"
    else:
        ins = candidates["insert"]
        rnk = candidates["rank"]
        if ins["passes"] and rnk["passes"]:
            if (ins["geom_ratio"] - rnk["geom_ratio"]) >= (
                RANK_PREFERENCE_MARGIN
            ):
                result["decision"] = "adopt_rank"
            else:
                result["decision"] = "adopt_insert"
        elif ins["passes"]:
            result["decision"] = "adopt_insert"
        elif rnk["passes"]:
            result["decision"] = "adopt_rank"
        else:
            result["decision"] = "keep_missing"
    return result


def _summarize_classification_slice(
    triples: Sequence[dict[str, Any]],
    unpaired_count: int,
    *,
    all_failed_count: int = 0,
    excluded_count: int = 0,
) -> dict[str, Any]:
    """Summarizes one classification ``position_kind`` slice."""
    datasets_seen = sorted({rec["dataset"] for rec in triples})
    candidates: dict[str, dict[str, Any]] = {}
    for tr in ("insert", "rank"):
        by_bk_ll, by_ds_ll, mean_ll = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _safe_log_ratio(
                _as_float(rec["sides"][t].get("log_loss")),
                _as_float(rec["sides"]["missing"].get("log_loss")),
            ),
        )
        _, _, mean_br = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _safe_log_ratio(
                _as_float(rec["sides"][t].get("brier")),
                _as_float(rec["sides"]["missing"].get("brier")),
            ),
        )
        _, _, mean_acc = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: (
                _as_float(rec["sides"][t].get("accuracy"))
                - _as_float(rec["sides"]["missing"].get("accuracy"))
            ),
        )
        _, _, mean_ece = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: (
                _as_float(rec["sides"][t].get("ece"))
                - _as_float(rec["sides"]["missing"].get("ece"))
            ),
        )
        ds_vals = np.asarray(
            [by_ds_ll[ds] for ds in sorted(by_ds_ll)], dtype=np.float64
        )
        ci_lo, ci_hi = _common.paired_bootstrap_ci(
            ds_vals,
            n_boot=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        candidates[tr] = {
            "log_loss_geom_ratio": (
                float(math.exp(mean_ll))
                if math.isfinite(mean_ll)
                else float("nan")
            ),
            "log_loss_ci_log_lo": ci_lo,
            "log_loss_ci_log_hi": ci_hi,
            "log_loss_by_backend": by_bk_ll,
            "log_loss_by_dataset": by_ds_ll,
            "brier_geom_ratio": (
                float(math.exp(mean_br))
                if math.isfinite(mean_br)
                else float("nan")
            ),
            "accuracy_diff": mean_acc,
            "ece_diff": mean_ece,
        }
    return {
        "n_triples": len(triples),
        "n_datasets": len(datasets_seen),
        "datasets": datasets_seen,
        "unpaired_count": unpaired_count,
        "all_failed_count": all_failed_count,
        "excluded_count": excluded_count,
        "candidates": candidates,
    }


def _count_slice(
    items: Sequence[Mapping[str, Any]], group: str, position_kind: str
) -> int:
    """Counts records matching ``(group, position_kind)``."""
    return sum(
        1
        for rec in items
        if rec["group"] == group and rec["position_kind"] == position_kind
    )


def summarize(
    csv_path: pathlib.Path,
    *,
    min_datasets: int = MIN_REGRESSION_DATASETS,
    require_manifest: bool = False,
    specs: Sequence[OrdinalSpec] | None = None,
) -> dict[str, Any]:
    """Summarizes an ordinal unseen-level study CSV under the R2 rules.

    Args:
        csv_path: Path to the study results CSV.
        min_datasets: Minimum number of paired real regression datasets
            required before adopting a treatment.
        require_manifest: If ``True``, raises when the paired manifest file
            does not exist.
        specs: Optional override for the expected ``OrdinalSpec`` catalog.

    Returns:
        Structured summary with separate ``primary`` decisions (for ``end``
        and ``interior`` on ``group == "regression"``) and separate
        diagnostic summaries for cyclic, synthetic, and classification groups.

    Raises:
        ValueError: If manifest checks fail, keys are duplicated, or
            train/test counts conflict within a single held-out level.
    """
    mpath = _common.manifest_path(csv_path)
    if require_manifest and not mpath.exists():
        raise ValueError(f"{csv_path} is missing required manifest {mpath}")
    runs: list[dict[str, Any]] = []
    if mpath.exists():
        _common.check_manifest_consistent(csv_path)
        runs = _common.load_manifest(mpath)
    has_manifest = bool(runs)
    active_specs = SPECS if specs is None else specs
    groups_cfg, expected_by_pos = (
        _expected_primary_slots(runs, active_specs)
        if has_manifest
        else (set(GROUPS), {pos: set() for pos in POSITION_KINDS})
    )
    regression_in_run = "regression" in groups_cfg

    df = read_results_csv(csv_path)
    _check_csv_consistency(df, csv_path)
    ok_triples, unpaired, excluded, all_failed = _collect_triples(df)

    primary: dict[str, dict[str, Any]] = {}
    diagnostics: dict[str, dict[str, dict[str, Any]]] = {}
    for pos in POSITION_KINDS:
        reg_triples = [
            rec
            for rec in ok_triples
            if rec["group"] == "regression" and rec["position_kind"] == pos
        ]
        reg_unpaired = _count_slice(unpaired, "regression", pos)
        reg_failed = _count_slice(all_failed, "regression", pos)
        reg_excluded = _count_slice(excluded, "regression", pos)
        missing_slots: list[tuple[str, ...]] = []
        if has_manifest:
            observed: set[tuple[str, ...]] = set()
            for bucket in (ok_triples, unpaired, excluded, all_failed):
                for rec in bucket:
                    if (
                        rec["group"] == "regression"
                        and rec["position_kind"] == pos
                    ):
                        observed.add(_slot_key(rec))
            missing_slots = sorted(expected_by_pos[pos] - observed)
        primary[pos] = _summarize_regression_slice(
            reg_triples,
            reg_unpaired,
            all_failed_count=reg_failed,
            excluded_count=reg_excluded,
            expected_count=len(expected_by_pos[pos]) if has_manifest else 0,
            missing_count=len(missing_slots),
            missing_slots=missing_slots,
            has_manifest=has_manifest,
            regression_in_run=regression_in_run,
            is_primary=True,
            min_datasets=min_datasets,
        )

    for grp in GROUPS:
        if grp == "regression":
            continue
        diagnostics[grp] = {}
        for pos in POSITION_KINDS:
            grp_triples = [
                rec
                for rec in ok_triples
                if rec["group"] == grp and rec["position_kind"] == pos
            ]
            grp_unpaired = _count_slice(unpaired, grp, pos)
            grp_failed = _count_slice(all_failed, grp, pos)
            grp_excluded = _count_slice(excluded, grp, pos)
            if grp == "classification":
                diagnostics[grp][pos] = _summarize_classification_slice(
                    grp_triples,
                    grp_unpaired,
                    all_failed_count=grp_failed,
                    excluded_count=grp_excluded,
                )
            else:
                diagnostics[grp][pos] = _summarize_regression_slice(
                    grp_triples,
                    grp_unpaired,
                    all_failed_count=grp_failed,
                    excluded_count=grp_excluded,
                    is_primary=False,
                    min_datasets=min_datasets,
                )

    return {
        "csv": str(csv_path),
        "has_manifest": has_manifest,
        "primary": primary,
        "diagnostics": diagnostics,
        "n_ok_triples": len(ok_triples),
        "unpaired": unpaired,
        "excluded": excluded,
        "all_failed": all_failed,
    }


def _fmt_ratio(value: float) -> str:
    """Formats a geometric ratio as ``x.xxx`` or ``nan``."""
    return f"{value:.4f}" if math.isfinite(value) else "nan"


def _fmt_pct(value: float) -> str:
    """Formats a fractional improvement as a signed percentage or ``nan``."""
    return f"{100.0 * value:+.2f}%" if math.isfinite(value) else "nan"


def format_summary(summary: Mapping[str, Any]) -> str:
    """Formats the structured summary dictionary as plain text."""
    lines: list[str] = [
        f"Ordinal unseen-level study summary: {summary['csv']}",
        (
            f"Paired triples: {summary['n_ok_triples']} | "
            f"unpaired: {len(summary['unpaired'])} | "
            f"excluded: {len(summary['excluded'])} | "
            f"all_failed: {len(summary['all_failed'])}"
        ),
    ]
    for pos in POSITION_KINDS:
        sec = summary["primary"][pos]
        decision_val = sec["decision"]
        if not sec.get("has_manifest", False):
            decision_text = "none (no manifest)"
        elif decision_val is None:
            decision_text = "none (not run)"
        else:
            decision_text = str(decision_val)
        suffix = (
            " (insufficient datasets)"
            if sec.get("insufficient_datasets") and decision_val is not None
            else ""
        )
        lines.append(
            f"\n[PRIMARY regression / {pos}] decision={decision_text}"
            f"{suffix} (n_datasets={sec['n_datasets']}, "
            f"n_triples={sec['n_triples']}, unpaired={sec['unpaired_count']}, "
            f"all_failed={sec['all_failed_count']}, "
            f"missing={sec['missing_count']}, "
            f"excluded={sec['excluded_count']}, "
            f"missing_cov90={sec['missing_cov90']:.3f})"
        )
        for tr in ("insert", "rank"):
            cand = sec["candidates"][tr]
            lines.append(
                f"  {tr:6s}: crps_ratio={_fmt_ratio(cand['geom_ratio'])} "
                f"({_fmt_pct(cand['improvement'])}) "
                f"95%CI_log=[{cand['ci_log_lo']:.4f}, {cand['ci_log_hi']:.4f}] "
                f"cov90={cand['cov90']:.3f} "
                f"deg={cand['cov90_degradation']:+.3f} "
                f"known_ratio={_fmt_ratio(cand['known_crps_geom_ratio'])} "
                f"flags(crps={cand['crps_ok']}, "
                f"ci={cand['ci_wholly_improves']}, "
                f"bk={cand['no_backend_worse']}, cov={cand['cov90_ok']}) "
                f"pass={cand['passes']}"
            )
    for grp in GROUPS:
        if grp == "regression":
            continue
        for pos in POSITION_KINDS:
            sec = summary["diagnostics"][grp][pos]
            if (
                sec["n_triples"] == 0
                and sec["unpaired_count"] == 0
                and sec["excluded_count"] == 0
                and sec["all_failed_count"] == 0
            ):
                continue
            lines.append(
                f"\n[DIAGNOSTIC {grp} / {pos}] "
                f"(n_datasets={sec['n_datasets']}, "
                f"n_triples={sec['n_triples']}, "
                f"unpaired={sec['unpaired_count']}, "
                f"excluded={sec['excluded_count']})"
            )
            for tr in ("insert", "rank"):
                cand = sec["candidates"][tr]
                if grp == "classification":
                    lines.append(
                        f"  {tr:6s}: "
                        f"ll_ratio={_fmt_ratio(cand['log_loss_geom_ratio'])} "
                        f"brier_ratio={_fmt_ratio(cand['brier_geom_ratio'])} "
                        f"acc_diff={cand['accuracy_diff']:+.4f} "
                        f"ece_diff={cand['ece_diff']:+.4f}"
                    )
                else:
                    lines.append(
                        f"  {tr:6s}: "
                        f"crps_ratio={_fmt_ratio(cand['geom_ratio'])} "
                        f"({_fmt_pct(cand['improvement'])}) "
                        f"cov90={cand['cov90']:.3f} "
                        f"known_ratio={_fmt_ratio(cand['known_crps_geom_ratio'])}"
                    )
    return "\n".join(lines)
