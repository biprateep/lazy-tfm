# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
r"""Unseen ordinal-level study (``missing`` vs ``rank`` vs ``insert``).

Evaluates the three R2 treatments from issue #921 on held-out end and interior
levels of declared ordered ``pd.Categorical`` columns across regression
datasets, cyclic controls, synthetic monotonic/U-shaped controls, and
classification datasets:

* ``missing``: today's production path (keeps ordered ``pd.Categorical``;
  ``lazy._inputs`` strips absent levels, shifts remaining codes to
  ``0 .. k - 1``, maps held-out rows to ``NaN``, and warns).
* ``rank``: every declared level keeps its full-order float64 rank
  ``0 .. K - 1`` (missing/undeclared -> ``NaN``).
* ``insert``: known levels present in the context keep ``0 .. k - 1``; an
  absent declared level maps halfway between its known neighbors or one step
  beyond the first/last known level (missing/undeclared -> ``NaN``).

Usage::

    python benchmarks/ordinal_unseen.py --dry-run
    python benchmarks/ordinal_unseen.py --out ordinal_unseen.csv
    python benchmarks/ordinal_unseen.py --summarize ordinal_unseen.csv
"""

from __future__ import annotations

import argparse
import bisect
from collections.abc import Sequence
import dataclasses
import gc
import math
import pathlib
import time
import traceback
from typing import Any, Literal
import uuid
import warnings

import _common
import _ordinal_unseen_summary
import numpy as np
import pandas as pd

from lazy import _warnings
from lazy import datasets
from lazy import metrics

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPLIT_SEED = 42
TREATMENTS: tuple[str, ...] = _ordinal_unseen_summary.TREATMENTS
GROUPS: tuple[str, ...] = _ordinal_unseen_summary.GROUPS
DEFAULT_MODELS: tuple[str, ...] = (
    "tabpfn:v3.5",
    "tabicl:v2",
    "tabfm:v1.0",
    "limix:v2",
    "kumo:v1-large",
    "causilo:v1.5",
)
DEFAULT_CLS_MODELS: tuple[str, ...] = (
    "tabpfn:v3",
    "tabicl:v2",
    "kumo:v1-large",
    "causilo:v1.5",
)
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2)
COLUMNS: tuple[str, ...] = (
    "dataset",
    "group",
    "task",
    "column",
    "held_out_level",
    "position_kind",
    "treatment",
    "backend",
    "version",
    "params",
    "seed",
    "n_train",
    "n_test",
    "n_known_test",
    "n_known_levels",
    "rank_code",
    "insert_code",
    "status",
    "crps",
    "cov90",
    "cov95",
    "width90",
    "rmse",
    "bias",
    "known_crps",
    "known_cov90",
    "log_loss",
    "brier",
    "accuracy",
    "balanced_accuracy",
    "ece",
    "known_log_loss",
    "known_brier",
    "warned",
    "known_warned",
    "fit_s",
    "score_s",
    "peak_rss_mib",
    "peak_gpu_mib",
    "peak_gpu_reserved_mib",
    "error",
)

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


@dataclasses.dataclass(frozen=True)
class HoldoutSplit:
    """Result of holding one declared ordinal level out of a dataset."""

    status: Literal["ok", "excluded"]
    reason: str
    X_train: pd.DataFrame | None = None
    y_train: Any = None
    X_test: pd.DataFrame | None = None
    y_test: Any = None
    X_known: pd.DataFrame | None = None
    y_known: Any = None


def encode_ordinal_treatment(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    column: str,
    levels: Sequence[Any],
    treatment: str,
    *,
    held_out_level: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Encodes ``column`` under one of ``missing``, ``rank``, or ``insert``.

    Args:
        X_train: Context features.
        X_test: Query features.
        column: Name of the ordered categorical column.
        levels: Full declared category order.
        treatment: One of ``"missing"``, ``"rank"``, or ``"insert"``.
        held_out_level: Optional held-out level whose mapped code is reported
            in the returned metadata dictionary.

    Returns:
        ``(X_train_enc, X_test_enc, info)`` with copies of both frames and
        metadata (``n_known_levels``, ``rank_code``, ``insert_code``).

    Raises:
        ValueError: If ``treatment`` is unknown or ``column`` has no known
            level in ``X_train``.
    """
    if treatment not in TREATMENTS:
        raise ValueError(f"Unknown treatment {treatment!r}; use {TREATMENTS}")
    level_tuple = tuple(levels)
    train_cat = pd.Categorical(
        X_train[column], categories=level_tuple, ordered=True
    )
    test_cat = pd.Categorical(
        X_test[column], categories=level_tuple, ordered=True
    )
    train_codes = np.asarray(train_cat.codes, dtype=np.int64)
    test_codes = np.asarray(test_cat.codes, dtype=np.int64)
    present = sorted({int(code) for code in train_codes if code >= 0})
    if not present:
        raise ValueError(
            f"Column {column!r} has no declared level present in X_train"
        )

    code_map: dict[int, float] = {
        orig: float(pos) for pos, orig in enumerate(present)
    }
    for orig in range(len(level_tuple)):
        if orig in code_map:
            continue
        pos = bisect.bisect_left(present, orig)
        if pos == 0:
            code_map[orig] = -1.0
        elif pos == len(present):
            code_map[orig] = float(len(present))
        else:
            code_map[orig] = pos - 0.5

    rank_code = float("nan")
    insert_code = float("nan")
    if held_out_level is not None and held_out_level in level_tuple:
        h_idx = level_tuple.index(held_out_level)
        rank_code = float(h_idx)
        insert_code = code_map[h_idx]

    info = {
        "n_known_levels": len(present),
        "rank_code": rank_code,
        "insert_code": insert_code,
    }
    X_tr = X_train.copy()
    X_te = X_test.copy()
    if treatment == "missing":
        X_tr[column] = train_cat
        X_te[column] = test_cat
        return X_tr, X_te, info

    if treatment == "rank":
        X_tr[column] = np.where(
            train_codes >= 0, train_codes.astype(np.float64), np.nan
        )
        X_te[column] = np.where(
            test_codes >= 0, test_codes.astype(np.float64), np.nan
        )
        return X_tr, X_te, info

    lut = np.full(len(level_tuple), np.nan, dtype=np.float64)
    for orig, mapped in code_map.items():
        lut[orig] = mapped
    X_tr[column] = np.where(
        train_codes >= 0, lut[np.maximum(train_codes, 0)], np.nan
    )
    X_te[column] = np.where(
        test_codes >= 0, lut[np.maximum(test_codes, 0)], np.nan
    )
    return X_tr, X_te, info


def _prepare_column(
    X: pd.DataFrame, spec: OrdinalSpec
) -> tuple[pd.DataFrame, pd.Categorical]:
    """Copies ``X`` and casts ``spec.column`` to ordered ``pd.Categorical``."""
    out = X.copy()
    series = out[spec.column]
    if spec.missing_tokens:
        as_obj = series.astype(object)
        mask = as_obj.isin(spec.missing_tokens)
        series = as_obj.where(~mask, np.nan)
    cat = pd.Categorical(series, categories=spec.levels, ordered=True)
    out[spec.column] = cat
    return out, cat


def _sample_train_indices(
    pool_idx: np.ndarray[Any, Any],
    pool_codes: np.ndarray[Any, Any],
    y_pool: Any,
    *,
    task: TaskKind,
    n_train: int,
    rng: np.random.Generator,
    seed: int,
) -> np.ndarray[Any, Any]:
    """Draws up to ``n_train`` pool rows preserving every known level."""
    n_take = min(n_train, int(pool_idx.size))
    chosen_local: list[int] = []
    chosen_set: set[int] = set()

    present_codes = sorted({int(c) for c in pool_codes if c >= 0})
    for code in present_codes:
        if len(chosen_local) >= n_take:
            break
        candidates = np.flatnonzero(pool_codes == code)
        pick = int(rng.choice(candidates))
        chosen_local.append(pick)
        chosen_set.add(pick)

    if task == "classification" and len(chosen_local) < n_take:
        y_arr = np.asarray(y_pool)
        present_cls = set(np.asarray(y_arr[chosen_local]).tolist())
        all_cls = sorted(set(y_arr.tolist()), key=str)
        for cls_val in all_cls:
            if cls_val in present_cls or len(chosen_local) >= n_take:
                continue
            candidates = np.flatnonzero(y_arr == cls_val)
            pick = int(rng.choice(candidates))
            if pick not in chosen_set:
                chosen_local.append(pick)
                chosen_set.add(pick)

    remaining_count = n_take - len(chosen_local)
    if remaining_count > 0:
        remaining = np.array(
            [i for i in range(pool_idx.size) if i not in chosen_set],
            dtype=np.int64,
        )
        if task == "classification":
            extra = _common.draw_classes(
                remaining,
                np.asarray(y_pool)[remaining],
                remaining_count,
                seed + 1009,
            )
        else:
            extra = remaining[
                np.sort(rng.permutation(remaining.size)[:remaining_count])
            ]
        chosen_local.extend(int(i) for i in extra)

    return np.sort(pool_idx[np.asarray(chosen_local, dtype=np.int64)])


def make_holdout_split(
    X: pd.DataFrame,
    y: Any,
    spec: OrdinalSpec,
    held_out_level: Any,
    position_kind: PositionKind,
    *,
    seed: int,
    n_train: int,
    n_test: int,
    n_known_test: int,
    min_held_out: int,
) -> HoldoutSplit:
    """Builds train, held-out, and known-level splits for one level."""
    X_prep, cat = _prepare_column(X, spec)
    codes = np.asarray(cat.codes, dtype=np.int64)
    h_idx = spec.levels.index(held_out_level)
    held_idx = np.flatnonzero(codes == h_idx)
    if held_idx.size < min_held_out:
        return HoldoutSplit(
            status="excluded",
            reason=(
                f"held-out level {held_out_level!r} has {held_idx.size} rows"
                f" (< min_held_out={min_held_out})"
            ),
        )
    pool_idx = np.flatnonzero(codes != h_idx)
    pool_codes = codes[pool_idx]
    present_pool = sorted({int(c) for c in pool_codes if c >= 0})
    if len(present_pool) < 2:
        return HoldoutSplit(
            status="excluded",
            reason=f"fewer than 2 known levels remain for {held_out_level!r}",
        )

    rng = np.random.default_rng(seed)
    y_pool = y.iloc[pool_idx] if isinstance(y, pd.Series) else y[pool_idx]
    train_idx = _sample_train_indices(
        pool_idx,
        pool_codes,
        y_pool,
        task=spec.task,
        n_train=n_train,
        rng=rng,
        seed=seed,
    )
    train_present = sorted({int(c) for c in codes[train_idx] if c >= 0})
    is_end = len(train_present) >= 2 and (
        h_idx < min(train_present) or h_idx > max(train_present)
    )
    is_interior = len(train_present) >= 2 and min(train_present) < h_idx < max(
        train_present
    )
    if position_kind == "end" and not is_end:
        return HoldoutSplit(
            status="excluded",
            reason=(
                f"level {held_out_level!r} is not an end level relative to"
                f" train codes {train_present}"
            ),
        )
    if position_kind == "interior" and not is_interior:
        return HoldoutSplit(
            status="excluded",
            reason=(
                f"level {held_out_level!r} is not interior relative to"
                f" train codes {train_present}"
            ),
        )

    test_pick = held_idx[_common.draw(int(held_idx.size), n_test, seed + 17)]
    known_pool = np.setdiff1d(pool_idx, train_idx, assume_unique=True)
    known_pick = known_pool[
        _common.draw(int(known_pool.size), n_known_test, seed + 31)
    ]

    def _take_y(indices: np.ndarray[Any, Any]) -> Any:
        if isinstance(y, pd.Categorical):
            return y[indices]
        if isinstance(y, pd.Series):
            return y.iloc[indices]
        return np.asarray(y)[indices]

    return HoldoutSplit(
        status="ok",
        reason="",
        X_train=X_prep.iloc[train_idx].reset_index(drop=True),
        y_train=_take_y(train_idx),
        X_test=X_prep.iloc[test_pick].reset_index(drop=True),
        y_test=_take_y(test_pick),
        X_known=X_prep.iloc[known_pick].reset_index(drop=True),
        y_known=_take_y(known_pick),
    )


def make_synthetic_dataset(
    name: str,
    *,
    n_rows: int = 1500,
    seed: int = SPLIT_SEED,
) -> tuple[pd.DataFrame, np.ndarray[Any, Any]]:
    """Generates deterministic monotonic or U-shaped ordinal controls."""
    rng = np.random.default_rng(seed)
    levels = ("L0", "L1", "L2", "L3", "L4")
    ranks = rng.integers(0, len(levels), size=n_rows)
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    x2 = rng.normal(size=n_rows)
    noise = rng.normal(0.0, 0.5, size=n_rows)
    if name == "synthetic_monotonic":
        y = 2.0 * ranks + 0.5 * x0 - 0.3 * x1 + noise
    elif name == "synthetic_ushaped":
        y = 2.0 * (ranks - 2.0) ** 2 + 0.5 * x0 - 0.3 * x1 + noise
    else:
        raise ValueError(f"Unknown synthetic dataset {name!r}")
    grade = pd.Categorical(
        [levels[int(r)] for r in ranks], categories=levels, ordered=True
    )
    X = pd.DataFrame({"x0": x0, "x1": x1, "x2": x2, "grade": grade})
    return X, np.asarray(y, dtype=np.float64)


def _load_dataset(
    name: str,
    *,
    data_home: str | None,
    synthetic_n: int,
) -> tuple[pd.DataFrame, Any]:
    """Loads one cached dataset or generates one synthetic control."""
    if name in ("synthetic_monotonic", "synthetic_ushaped"):
        return make_synthetic_dataset(name, n_rows=synthetic_n)
    ds = datasets.load_dataset(name, data_home=data_home)
    X = _common.tabular(pd.DataFrame(ds.X), ds.modalities)
    if ds.task == "classification":
        return X, pd.Categorical(ds.y, ordered=False)
    return X, np.asarray(ds.y, dtype=np.float64)


def _has_lazy_warning(caught: Sequence[warnings.WarningMessage]) -> bool:
    """Returns whether any captured warning is a ``LazyWarning``."""
    return any(
        issubclass(item.category, _warnings.LazyWarning) for item in caught
    )


def _score_regression_split(
    model: Any,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray[Any, Any],
) -> tuple[dict[str, float], bool]:
    """Scores one regression query set and checks for ``LazyWarning``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dist = model.predict_distribution(X_eval)
    crps = float(np.mean(np.asarray(dist.crps(y_eval), dtype=np.float64)))
    iv90 = np.asarray(dist.interval(0.90), dtype=np.float64)
    iv95 = np.asarray(dist.interval(0.95), dtype=np.float64)
    cov90 = float(np.mean((y_eval >= iv90[:, 0]) & (y_eval <= iv90[:, 1])))
    cov95 = float(np.mean((y_eval >= iv95[:, 0]) & (y_eval <= iv95[:, 1])))
    width90 = float(np.mean(iv90[:, 1] - iv90[:, 0]))
    med = np.asarray(dist.median(), dtype=np.float64)
    rmse = float(np.sqrt(np.mean((med - y_eval) ** 2)))
    bias = float(np.mean(med - y_eval))
    return (
        {
            "crps": crps,
            "cov90": cov90,
            "cov95": cov95,
            "width90": width90,
            "rmse": rmse,
            "bias": bias,
        },
        _has_lazy_warning(caught),
    )


def _score_classification_split(
    model: Any,
    X_eval: pd.DataFrame,
    y_eval: Any,
) -> tuple[dict[str, float], bool]:
    """Scores one classification query set and checks for ``LazyWarning``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        probs = model.predict_proba(X_eval)
    classes = getattr(model, "_final_estimator", model).classes_
    ordered = bool(getattr(getattr(y_eval, "dtype", None), "ordered", False))
    table = metrics.summarize_classes(
        y_eval, probs, classes, ordered=ordered, unseen="floor"
    )
    return (
        {
            "log_loss": float(table["log_loss"].iloc[0]),
            "brier": float(table["brier"].iloc[0]),
            "accuracy": float(table["accuracy"].iloc[0]),
            "balanced_accuracy": float(table["balanced_accuracy"].iloc[0]),
            "ece": float(table["ece"].iloc[0]),
        },
        _has_lazy_warning(caught),
    )


def _empty_row(
    spec: OrdinalSpec,
    held_out_level: Any,
    position_kind: PositionKind,
    treatment: str,
    backend: str,
    version: str,
    params_json: str,
    seed: int,
    status: str,
    error: str = "",
) -> dict[str, Any]:
    """Builds a full-schema row initialized with NaN metrics."""
    row: dict[str, Any] = {col: math.nan for col in COLUMNS}
    row.update(
        {
            "dataset": spec.dataset,
            "group": spec.group,
            "task": spec.task,
            "column": spec.column,
            "held_out_level": str(held_out_level),
            "position_kind": position_kind,
            "treatment": treatment,
            "backend": backend,
            "version": version,
            "params": params_json,
            "seed": seed,
            "n_train": 0,
            "n_test": 0,
            "n_known_test": 0,
            "n_known_levels": 0,
            "status": status,
            "warned": False,
            "known_warned": False,
            "error": error,
        }
    )
    return row


def _iter_levels(spec: OrdinalSpec) -> list[tuple[PositionKind, Any]]:
    """Returns ``(position_kind, level)`` pairs for one spec."""
    pairs: list[tuple[PositionKind, Any]] = [
        ("end", lvl) for lvl in spec.end_levels
    ]
    pairs.extend(("interior", lvl) for lvl in spec.interior_levels)
    return pairs


def _select_specs(
    groups: Sequence[str], dataset_filter: Sequence[str] | None
) -> list[OrdinalSpec]:
    """Filters ``SPECS`` by selected groups and optional dataset names."""
    group_set = set(groups)
    ds_set = set(dataset_filter) if dataset_filter else None
    return [
        spec
        for spec in SPECS
        if spec.group in group_set
        and (ds_set is None or spec.dataset in ds_set)
    ]


def _load_completed_keys(out: pathlib.Path) -> set[tuple[str, ...]]:
    """Reads already-recorded ``KEY_COLUMNS`` tuples for resuming."""
    if not out.exists():
        return set()
    df = pd.read_csv(out)
    _common.check_header(out, COLUMNS)
    return {
        tuple(str(rec[col]) for col in _ordinal_unseen_summary.KEY_COLUMNS)
        for rec in df.to_dict(orient="records")
    }


def _run_dry(
    specs: Sequence[OrdinalSpec],
    args: argparse.Namespace,
) -> int:
    """Loads every selected dataset from cache and validates seed-0 splits."""
    cache: dict[str, tuple[pd.DataFrame, Any]] = {}
    counts: dict[str, int] = {}
    failures: list[str] = []
    for spec in specs:
        if spec.dataset not in cache:
            try:
                cache[spec.dataset] = _load_dataset(
                    spec.dataset,
                    data_home=args.data_home,
                    synthetic_n=args.synthetic_n,
                )
            except Exception as err:  # noqa: BLE001 - report all load errors.
                failures.append(f"load {spec.dataset}: {_common.message(err)}")
                continue
        X, y = cache[spec.dataset]
        if spec.column not in X.columns:
            failures.append(f"{spec.dataset}.{spec.column}: column not found")
            continue
        for pos, lvl in _iter_levels(spec):
            split = make_holdout_split(
                X,
                y,
                spec,
                lvl,
                pos,
                seed=args.seeds[0],
                n_train=args.n_train,
                n_test=args.n_test,
                n_known_test=args.n_known_test,
                min_held_out=args.min_held_out,
            )
            if split.status != "ok":
                failures.append(
                    f"{spec.dataset}.{spec.column}[{pos}={lvl!r}]: "
                    f"{split.reason}"
                )
                continue
            assert split.X_train is not None and split.X_test is not None
            _, _, info = encode_ordinal_treatment(
                split.X_train,
                split.X_test,
                spec.column,
                spec.levels,
                "insert",
                held_out_level=lvl,
            )
            counts[spec.group] = counts.get(spec.group, 0) + 1
            print(
                f"OK {spec.group:19s} {spec.dataset} "
                f"{spec.column}[{pos}={lvl}] "
                f"train={len(split.X_train)} held={len(split.X_test)} "
                f"known="
                f"{len(split.X_known) if split.X_known is not None else 0} "
                f"k={info['n_known_levels']} "
                f"rank={info['rank_code']} insert={info['insert_code']}",
                flush=True,
            )
    print(f"DRY-RUN SUMMARY: ok_levels={counts} failures={len(failures)}")
    for msg in failures:
        print(f"  FAIL: {msg}")
    return 1 if failures else 0


def _build_parser() -> argparse.ArgumentParser:
    """Builds the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--summarize", type=pathlib.Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument(
        "--cls-models", nargs="+", default=list(DEFAULT_CLS_MODELS)
    )
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--n-train", type=int, default=512)
    parser.add_argument("--n-test", type=int, default=256)
    parser.add_argument("--n-known-test", type=int, default=128)
    parser.add_argument("--min-held-out", type=int, default=15)
    parser.add_argument("--synthetic-n", type=int, default=1500)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu-memory-gb", type=float, default=None)
    parser.add_argument(
        "--param",
        action="append",
        type=_common.parse_param,
        default=[],
        help="Extra estimator keyword as backend.name=value (repeatable).",
    )
    parser.add_argument("--data-home", default=None)
    parser.add_argument("--download-weights", action="store_true")
    return parser


def _merged_params(
    parsed_params: Sequence[tuple[str, str, Any]],
    model_specs: Sequence[str],
    device: str,
) -> dict[str, dict[str, Any]]:
    """Collects per-backend params with default ``device`` and ``progress``."""
    backends = [spec.partition(":")[0] for spec in model_specs]
    params = _common.collect_params(parsed_params, backends)
    merged: dict[str, dict[str, Any]] = {}
    for bk in set(backends):
        merged[bk] = {"device": device, "progress": False, **params.get(bk, {})}
    return merged


def _run_study(
    specs: Sequence[OrdinalSpec],
    args: argparse.Namespace,
) -> int:
    """Runs the study matrix and appends results to ``args.out``."""
    if args.out is None:
        raise SystemExit("--out is required unless --dry-run or --summarize")
    out: pathlib.Path = args.out
    _common.check_header(out, COLUMNS)

    has_reg = any(spec.task == "regression" for spec in specs)
    has_cls = any(spec.task == "classification" for spec in specs)
    all_specs = (list(args.models) if has_reg else []) + (
        list(args.cls_models) if has_cls else []
    )
    params_by_bk = _merged_params(args.param, all_specs, args.device)
    if has_reg:
        _common.check_backends(
            args.models,
            params_by_bk,
            task="regression",
            download_weights=args.download_weights,
        )
    if has_cls:
        _common.check_backends(
            args.cls_models,
            params_by_bk,
            task="classification",
            download_weights=args.download_weights,
        )
    if args.gpu_memory_gb is not None:
        _common.set_gpu_memory_limit(args.gpu_memory_gb)

    setup = _common.setup(
        *sorted({spec.partition(":")[0] for spec in all_specs}), root=ROOT
    )
    print(setup, flush=True)
    raw_commit = setup["commit"]
    dirty = raw_commit.endswith("-dirty")
    commit = raw_commit.removesuffix("-dirty")
    settings = {
        "models": list(args.models),
        "cls_models": list(args.cls_models),
        "groups": list(args.groups),
        "datasets": sorted({s.dataset for s in specs}),
        "seeds": list(args.seeds),
        "n_train": args.n_train,
        "n_test": args.n_test,
        "n_known_test": args.n_known_test,
        "min_held_out": args.min_held_out,
        "synthetic_n": args.synthetic_n,
        "params": params_by_bk,
    }
    _common.check_manifest_compatible(
        out, commit=commit, dirty=dirty, settings=settings
    )
    manifest = {
        "run": uuid.uuid4().hex,
        "timestamp": _common.now(),
        "commit": commit,
        "dirty": dirty,
        "setup": setup,
        "comparison_settings": settings,
    }
    _common.save_manifest(manifest, _common.manifest_path(out))
    done = _load_completed_keys(out)

    dataset_cache: dict[str, tuple[pd.DataFrame, Any]] = {}
    for spec in specs:
        model_list = (
            args.cls_models if spec.task == "classification" else args.models
        )
        if spec.dataset not in dataset_cache:
            dataset_cache[spec.dataset] = _load_dataset(
                spec.dataset,
                data_home=args.data_home,
                synthetic_n=args.synthetic_n,
            )
        X_full, y_full = dataset_cache[spec.dataset]
        for pos, lvl in _iter_levels(spec):
            for seed in args.seeds:
                split = make_holdout_split(
                    X_full,
                    y_full,
                    spec,
                    lvl,
                    pos,
                    seed=seed,
                    n_train=args.n_train,
                    n_test=args.n_test,
                    n_known_test=args.n_known_test,
                    min_held_out=args.min_held_out,
                )
                for mspec in model_list:
                    bk, ver, par_json = _common.model_identity(
                        mspec, params_by_bk
                    )
                    for treatment in TREATMENTS:
                        key = (
                            spec.dataset,
                            spec.group,
                            spec.column,
                            str(lvl),
                            pos,
                            treatment,
                            bk,
                            ver,
                            par_json,
                            str(seed),
                        )
                        if key in done:
                            continue
                        if split.status != "ok":
                            row = _empty_row(
                                spec,
                                lvl,
                                pos,
                                treatment,
                                bk,
                                ver,
                                par_json,
                                seed,
                                "excluded",
                                split.reason,
                            )
                            _common.append(row, out)
                            done.add(key)
                            continue
                        assert (
                            split.X_train is not None
                            and split.X_test is not None
                            and split.X_known is not None
                        )
                        row = _empty_row(
                            spec,
                            lvl,
                            pos,
                            treatment,
                            bk,
                            ver,
                            par_json,
                            seed,
                            "ok",
                        )
                        try:
                            X_tr, X_te, info = encode_ordinal_treatment(
                                split.X_train,
                                split.X_test,
                                spec.column,
                                spec.levels,
                                treatment,
                                held_out_level=lvl,
                            )
                            _, X_kn, _ = encode_ordinal_treatment(
                                split.X_train,
                                split.X_known,
                                spec.column,
                                spec.levels,
                                treatment,
                                held_out_level=lvl,
                            )
                            row.update(
                                {
                                    "n_train": len(X_tr),
                                    "n_test": len(X_te),
                                    "n_known_test": len(X_kn),
                                    "n_known_levels": info["n_known_levels"],
                                    "rank_code": info["rank_code"],
                                    "insert_code": info["insert_code"],
                                }
                            )
                            model = _common.make_model(
                                mspec, params_by_bk, seed, task=spec.task
                            )
                            with _common.peak_memory() as mem:
                                t0 = time.perf_counter()
                                model.fit(X_tr, split.y_train)
                                t1 = time.perf_counter()
                                if spec.task == "classification":
                                    scores, warned = (
                                        _score_classification_split(
                                            model, X_te, split.y_test
                                        )
                                    )
                                    row.update(scores)
                                    row["warned"] = warned
                                    if len(X_kn) > 0:
                                        k_scores, k_warned = (
                                            _score_classification_split(
                                                model, X_kn, split.y_known
                                            )
                                        )
                                        row["known_log_loss"] = k_scores[
                                            "log_loss"
                                        ]
                                        row["known_brier"] = k_scores["brier"]
                                        row["known_warned"] = k_warned
                                else:
                                    scores, warned = _score_regression_split(
                                        model, X_te, split.y_test
                                    )
                                    row.update(scores)
                                    row["warned"] = warned
                                    if len(X_kn) > 0:
                                        k_scores, k_warned = (
                                            _score_regression_split(
                                                model, X_kn, split.y_known
                                            )
                                        )
                                        row["known_crps"] = k_scores["crps"]
                                        row["known_cov90"] = k_scores["cov90"]
                                        row["known_warned"] = k_warned
                                t2 = time.perf_counter()
                            row["fit_s"] = t1 - t0
                            row["score_s"] = t2 - t1
                            row.update(mem)
                        except Exception as err:  # noqa: BLE001 - record row.
                            traceback.print_exc()
                            row["status"] = "error"
                            row["error"] = _common.message(err)
                        finally:
                            gc.collect()
                        _common.append(row, out)
                        done.add(key)

    summary = _ordinal_unseen_summary.summarize(out, require_manifest=True)
    print(_ordinal_unseen_summary.format_summary(summary), flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for running, dry-running, or summarizing the study."""
    args = _build_parser().parse_args(argv)
    if args.summarize is not None:
        summary = _ordinal_unseen_summary.summarize(
            args.summarize, require_manifest=False
        )
        print(_ordinal_unseen_summary.format_summary(summary))
        return 0
    specs = _select_specs(args.groups, args.datasets)
    if not specs:
        raise SystemExit("No ordinal specs matched --groups / --datasets")
    if args.dry_run:
        return _run_dry(specs, args)
    return _run_study(specs, args)


if __name__ == "__main__":
    raise SystemExit(main())
