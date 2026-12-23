# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Statistical summarization for ``benchmarks/budget_study.py``.

Implements the pre-registered two-stage protocol for issues #738 and #696:

* Stage 1 (selection): 8 MulTaBench regression tables, comparing all 7
  candidates against ``default``. Picks the candidate with the lowest mean
  log CRPS ratio (averaged over folds, then context sizes, then backends,
  so each table counts once). If none is below 0, ``default`` stays.
* Stage 2 (confirmation): 28 remaining cached MulTaBench regression tables,
  comparing only the winning candidate against ``default``. Recommends the
  candidate only if mean CRPS improves by at least 1% with 95% bootstrap CI
  wholly below 0, no context size is more than 0.5% worse, at most 3 of 28
  tables are more than 2% worse, median fit+predict time grows by at most
  25%, and peak GPU memory grows by at most 25%.

Sensitivity reports excluding the 7 image-tuned confirmation tables named
in ``docs/guide/encoders.md`` (21 tables) and excluding all 12 confirmation
image tables (16 text-only tables) are always reported beside the primary
28-table result.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import json
import math
import pathlib
from typing import Any

import _common
import numpy as np
import pandas as pd

BASELINE = "default"
REFERENCE_ARMS: tuple[str, ...] = ("tabular_only",)
CANDIDATES: tuple[str, ...] = (
    "floor",
    "keep",
    "keep_and_floor",
    "table_first",
    "pls",
    "narrow",
    "small_context_floor",
)
ALL_ARMS: tuple[str, ...] = (BASELINE, *CANDIDATES, *REFERENCE_ARMS)

SELECTION_TABLES: tuple[str, ...] = (
    "amazon_bestseller",
    "book_price",
    "chocolate_bar_ratings",
    "letterboxd_movies",
    "mango_mass",
    "painting_price",
    "rotten_tomatoes",
    "wine_vivino_spain",
)
CONFIRMATION_TABLES: tuple[str, ...] = (
    "airbnb_nyc",
    "airbnb_seattle",
    "anime_planet",
    "babies_prices",
    "book_readability",
    "dvm_car",
    "fifa22_wages",
    "goias_houses",
    "hnm_fashion",
    "kamernet_size",
    "khaadi_clothes",
    "lahaina_auction",
    "mercari_marketplace",
    "mkphoto_bots",
    "montgomery_salaries",
    "ramen_ratings",
    "sao_paulo_houses",
    "scimagojr_impact",
    "socal_houses",
    "tokopedia_weight",
    "used_car_pakistan",
    "used_car_saudi",
    "vancouver_salaries",
    "video_games_sales",
    "watch_tier",
    "wikiliq_prices",
    "wine_polish_market",
    "zomato_restaurants",
)
IMAGE_TUNED_CONFIRMATION_7: tuple[str, ...] = (
    "dvm_car",
    "goias_houses",
    "hnm_fashion",
    "kamernet_size",
    "khaadi_clothes",
    "mkphoto_bots",
    "watch_tier",
)
IMAGE_ALL_CONFIRMATION_12: tuple[str, ...] = (
    "airbnb_nyc",
    "dvm_car",
    "goias_houses",
    "hnm_fashion",
    "kamernet_size",
    "khaadi_clothes",
    "lahaina_auction",
    "mkphoto_bots",
    "sao_paulo_houses",
    "socal_houses",
    "tokopedia_weight",
    "watch_tier",
)

DEFAULT_MODELS: tuple[str, ...] = ("tabpfn:v3.5", "tabicl:v2")
DEFAULT_FOLDS: tuple[int, ...] = (0, 1, 2)
DEFAULT_CONTEXT_SIZES: tuple[int, ...] = (256, 1024, 4096)
REQUIRED_BACKENDS: tuple[str, ...] = ("tabpfn", "tabicl")
REQUIRED_FOLDS: tuple[int, ...] = DEFAULT_FOLDS
REQUIRED_CONTEXT_SIZES: tuple[int, ...] = DEFAULT_CONTEXT_SIZES
DEFAULT_MAX_TEST = 2000
DEFAULT_SEED = 0

CONFIRM_MIN_GAIN_RATIO = 0.99
CONFIRM_MAX_CONTEXT_WORSE_RATIO = 1.005
CONFIRM_TABLE_WORSE_RATIO = 1.02
CONFIRM_MAX_WORSE_TABLES = 3
CONFIRM_MAX_TIME_RATIO = 1.25
CONFIRM_MAX_GPU_MEM_RATIO = 1.25

BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20260401

REQUIRED_COLUMNS: tuple[str, ...] = (
    "stage",
    "dataset",
    "fold",
    "context_size",
    "arm",
    "backend",
    "version",
    "seed",
    "n_train",
    "n_test",
    "n_features",
    "crps",
    "fit_seconds",
    "score_seconds",
    "peak_gpu_mib",
    "error",
)

KEY_COLUMNS: tuple[str, ...] = (
    "stage",
    "dataset",
    "fold",
    "context_size",
    "backend",
    "version",
    "arm",
    "seed",
)

_FLOAT_COLUMNS: tuple[str, ...] = (
    "n_train",
    "n_test",
    "n_table_raw",
    "n_item_cols",
    "n_features",
    "crps",
    "cde_loss",
    "nll",
    "rmse",
    "fit_seconds",
    "score_seconds",
    "peak_rss_mib",
    "peak_gpu_mib",
    "peak_gpu_reserved_mib",
)


@dataclasses.dataclass(frozen=True)
class CandidateStats:
    """Paired summary metrics for one candidate against ``default``."""

    candidate: str
    n_tables: int
    mean_log_ratio: float
    geom_ratio: float
    pct_change: float
    ci_log_low: float
    ci_log_high: float
    ci_geom_low: float
    ci_geom_high: float
    per_context_geom_ratios: dict[int, float]
    per_table_geom_ratios: dict[str, float]
    n_tables_worse_2pct: int
    worse_tables_2pct: tuple[str, ...]
    time_ratio: float
    median_paired_time_ratio: float
    gpu_mem_ratio: float
    median_paired_gpu_mem_ratio: float


@dataclasses.dataclass(frozen=True)
class WidthSummary:
    """Output feature-count summary for one arm."""

    arm: str
    n_rows: int
    min_features: int
    median_features: float
    max_features: int
    n_over_120: int
    per_dataset_context: dict[tuple[str, int], list[int]]


@dataclasses.dataclass(frozen=True)
class SelectionSummary:
    """Stage 1 selection result across the 8 selection tables."""

    decision: str | None
    selected_candidate: str | None
    stats_by_candidate: dict[str, CandidateStats]
    reference_stats: dict[str, CandidateStats]
    widths: dict[str, WidthSummary]
    completeness_issues: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class ConfirmationSummary:
    """Stage 2 confirmation result across the 28 confirmation tables."""

    candidate: str | None
    decision: str | None
    criteria: dict[str, bool]
    primary: CandidateStats | None
    excluding_image_tuned_7: CandidateStats | None
    excluding_image_all_12: CandidateStats | None
    reference_stats: dict[str, CandidateStats]
    widths: dict[str, WidthSummary]
    completeness_issues: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class StudySummary:
    """Combined Stage 1 and Stage 2 study summary."""

    selection: SelectionSummary | None
    confirmation: ConfirmationSummary | None
    has_manifest: bool


def read_results_csv(csv_path: pathlib.Path) -> pd.DataFrame:
    """Reads a study CSV with exact string identifiers and parsed floats.

    Args:
        csv_path: Path to the results CSV produced by ``budget_study.py``.

    Returns:
        DataFrame with string identifier columns and parsed numeric columns.

    Raises:
        ValueError: If required columns are missing, duplicate keys exist, or
            ``n_train``/``n_test`` disagree within a
            ``(stage, dataset, fold, context_size)`` slot.
    """
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    missing = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {missing}")

    frame = frame.copy()
    for col in _FLOAT_COLUMNS:
        if col not in frame.columns:
            continue
        frame[col] = pd.to_numeric(
            frame[col].replace("", np.nan), errors="raise"
        )

    for col in ("fold", "context_size", "seed"):
        frame[col] = pd.to_numeric(frame[col], errors="raise").astype(int)

    for col in ("stage", "dataset", "arm", "backend", "version", "error"):
        frame[col] = frame[col].astype(str)

    validate_frame(frame, source=str(csv_path))
    return frame


def validate_frame(frame: pd.DataFrame, *, source: str = "results") -> None:
    """Validates key uniqueness and per-slot row-count consistency.

    Raises:
        ValueError: On missing columns, duplicate primary keys, or
            inconsistent ``n_train``/``n_test`` inside any
            ``(stage, dataset, fold, context_size)`` slot.
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"{source} is missing columns: {missing}")
    if frame.empty:
        return

    dupes = frame.duplicated(subset=list(KEY_COLUMNS), keep=False)
    if bool(dupes.any()):
        sample = frame.loc[dupes, list(KEY_COLUMNS)].iloc[0].to_dict()
        raise ValueError(f"{source} has duplicate key row: {sample}")

    slot_cols = ["stage", "dataset", "fold", "context_size"]
    for slot_key, group in frame.groupby(slot_cols, sort=True):
        valid_tr = group["n_train"].dropna().astype(int).unique()
        valid_te = group["n_test"].dropna().astype(int).unique()
        if valid_tr.size > 1:
            raise ValueError(
                f"{source} has inconsistent n_train"
                f" {sorted(valid_tr.tolist())} for slot {slot_key}"
            )
        if valid_te.size > 1:
            raise ValueError(
                f"{source} has inconsistent n_test {sorted(valid_te.tolist())}"
                f" for slot {slot_key}"
            )


def _load_manifest_runs(
    manifest_path: pathlib.Path | None,
) -> list[dict[str, Any]] | None:
    """Loads manifest runs list, or returns ``None`` if no manifest exists."""
    if manifest_path is None or not manifest_path.exists():
        return None
    return _common.load_manifest(manifest_path)


def _check_stage_manifest_consistent(
    runs: Sequence[Mapping[str, Any]],
    stage: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Filters manifest runs for ``stage`` and checks consistency."""
    issues: list[str] = []
    stage_runs = [dict(run) for run in runs if run.get("stage") == stage]
    if not stage_runs:
        issues.append(f"manifest has no run entry for stage {stage!r}")
        return [], issues

    ref = stage_runs[0]
    ref_commit = str(ref.get("commit", ""))
    ref_dirty = bool(ref.get("dirty", False))
    ref_settings = _common._canonical_settings(  # noqa: SLF001 - shared.
        ref.get("comparison_settings", {})
    )
    for run in stage_runs[1:]:
        cur_settings = _common._canonical_settings(  # noqa: SLF001 - shared.
            run.get("comparison_settings", {})
        )
        diffs = _common._diff_run_keys(  # noqa: SLF001 - shared helper.
            ref_commit,
            ref_dirty,
            ref_settings,
            str(run.get("commit", "")),
            bool(run.get("dirty", False)),
            cur_settings,
        )
        if diffs:
            issues.append(
                f"stage {stage!r} manifest mixes runs differing in "
                + ", ".join(diffs)
            )
    return stage_runs, issues


def _expected_models_from_manifest(
    settings: Mapping[str, Any],
) -> list[tuple[str, str]]:
    """Extracts expected ``(backend, version)`` pairs from manifest."""
    models = settings.get("models", [])
    found: list[tuple[str, str]] = []
    for entry in models:
        if isinstance(entry, Mapping):
            backend = str(entry.get("backend", ""))
            version = str(entry.get("version", ""))
        else:
            backend, _, version = str(entry).partition(":")
        pair = (backend, version)
        if backend and pair not in found:
            found.append(pair)
    return found


def _row_ok(row: Mapping[str, Any], *, require_gpu: bool) -> tuple[bool, str]:
    """Checks whether a CSV row holds usable finite positive measurements."""
    err = str(row.get("error", "")).strip()
    if err:
        return False, f"error={err!r}"
    crps = float(row.get("crps", math.nan))
    if not (math.isfinite(crps) and crps > 0.0):
        return False, f"non-positive/non-finite crps={crps}"
    fit_s = float(row.get("fit_seconds", math.nan))
    score_s = float(row.get("score_seconds", math.nan))
    total_s = fit_s + score_s
    if not (math.isfinite(total_s) and total_s > 0.0):
        return False, f"non-positive/non-finite time={total_s}"
    if require_gpu:
        gpu = float(row.get("peak_gpu_mib", math.nan))
        if not (math.isfinite(gpu) and gpu > 0.0):
            return False, f"missing/non-positive peak_gpu_mib={gpu}"
    return True, ""


def _check_completeness(
    stage_df: pd.DataFrame,
    stage: str,
    stage_runs: Sequence[Mapping[str, Any]],
    protocol_tables: Sequence[str],
    expected_arms: Sequence[str],
    *,
    require_gpu: bool,
) -> list[str]:
    """Verifies every expected slot exists and holds valid measurements."""
    issues: list[str] = []
    if not stage_runs:
        return [f"missing manifest run for stage {stage!r}"]

    settings = stage_runs[0].get("comparison_settings", {})
    models = _expected_models_from_manifest(settings)
    if not models:
        issues.append(f"stage {stage!r} manifest lists no expected models")
        return issues
    present_backends = {backend for backend, _ in models}
    missing_backends = [
        b for b in REQUIRED_BACKENDS if b not in present_backends
    ]
    if missing_backends:
        issues.append(
            f"stage {stage!r} manifest omits required backend(s): "
            f"{missing_backends}"
        )
    folds = [int(f) for f in settings.get("folds", [])]
    if not folds:
        issues.append(f"stage {stage!r} manifest lists no expected folds")
        return issues
    missing_folds = [f for f in REQUIRED_FOLDS if f not in folds]
    if missing_folds:
        issues.append(
            f"stage {stage!r} manifest omits required fold(s): {missing_folds}"
        )
    context_sizes = [int(s) for s in settings.get("context_sizes", [])]
    if not context_sizes:
        issues.append(
            f"stage {stage!r} manifest lists no expected context_sizes"
        )
        return issues
    missing_ctx = [c for c in REQUIRED_CONTEXT_SIZES if c not in context_sizes]
    if missing_ctx:
        issues.append(
            f"stage {stage!r} manifest omits required context size(s): "
            f"{missing_ctx}"
        )
    seed = int(settings.get("seed", DEFAULT_SEED))

    covered_tables: set[str] = set()
    for run in stage_runs:
        for table in run.get("expected_tables", []):
            covered_tables.add(str(table))
    missing_manifest_tables = [
        table for table in protocol_tables if table not in covered_tables
    ]
    if missing_manifest_tables:
        issues.append(
            f"stage {stage!r} manifest expected_tables omits "
            f"{len(missing_manifest_tables)} protocol table(s): "
            f"{missing_manifest_tables[:5]}"
        )

    row_index: dict[tuple[Any, ...], dict[str, Any]] = {}
    for rec in stage_df.to_dict(orient="records"):
        key = (
            str(rec["dataset"]),
            str(rec["backend"]),
            str(rec["version"]),
            int(rec["context_size"]),
            int(rec["fold"]),
            str(rec["arm"]),
            int(rec["seed"]),
        )
        row_index[key] = rec

    missing_slots: list[str] = []
    bad_slots: list[str] = []
    for table in protocol_tables:
        for backend, version in models:
            for ctx in context_sizes:
                for fold in folds:
                    for arm in expected_arms:
                        key = (table, backend, version, ctx, fold, arm, seed)
                        rec = row_index.get(key)
                        slot = (
                            f"{table}/{backend}:{version}/ctx={ctx}"
                            f"/fold={fold}/{arm}"
                        )
                        if rec is None:
                            missing_slots.append(slot)
                            continue
                        ok, reason = _row_ok(rec, require_gpu=require_gpu)
                        if not ok:
                            bad_slots.append(f"{slot} ({reason})")

    if missing_slots:
        issues.append(
            f"missing {len(missing_slots)} expected slot(s) in {stage}: "
            f"e.g. {', '.join(missing_slots[:5])}"
        )
    if bad_slots:
        issues.append(
            f"invalid/failed {len(bad_slots)} expected slot(s) in {stage}: "
            f"e.g. {', '.join(bad_slots[:5])}"
        )
    return issues


def _compute_widths(stage_df: pd.DataFrame) -> dict[str, WidthSummary]:
    """Summarizes output feature widths per arm."""
    summaries: dict[str, WidthSummary] = {}
    if stage_df.empty:
        return summaries
    for arm, group in stage_df.groupby("arm", sort=True):
        valid = group.loc[
            (group["error"].str.strip() == "") & group["n_features"].notna()
        ]
        if valid.empty:
            continue
        widths = valid["n_features"].astype(int)
        per_dc: dict[tuple[str, int], list[int]] = {}
        for (dataset, ctx), sub in valid.groupby(
            ["dataset", "context_size"], sort=True
        ):
            per_dc[(str(dataset), int(ctx))] = sorted(
                int(v) for v in sub["n_features"].astype(int).tolist()
            )
        summaries[str(arm)] = WidthSummary(
            arm=str(arm),
            n_rows=int(len(valid)),
            min_features=int(widths.min()),
            median_features=float(widths.median()),
            max_features=int(widths.max()),
            n_over_120=int((widths > 120).sum()),
            per_dataset_context=per_dc,
        )
    return summaries


def _compute_paired_stats(
    stage_df: pd.DataFrame,
    candidate: str,
    *,
    tables: Sequence[str] | None = None,
    baseline: str = BASELINE,
) -> CandidateStats | None:
    """Computes paired CRPS log-ratio and resource stats for ``candidate``.

    Aggregation strictly follows ``folds -> context_sizes -> backends ->
    tables`` so each table receives equal weight regardless of row counts.
    """
    if stage_df.empty:
        return None
    sub = stage_df
    if tables is not None:
        keep = set(tables)
        sub = sub.loc[sub["dataset"].isin(keep)]
    valid = sub.loc[sub["error"].str.strip() == ""].copy()
    valid = valid.loc[
        np.isfinite(valid["crps"].to_numpy(dtype=np.float64))
        & (valid["crps"].to_numpy(dtype=np.float64) > 0.0)
    ]
    join_cols = [
        "dataset",
        "backend",
        "version",
        "context_size",
        "fold",
        "seed",
    ]
    base_df = valid.loc[valid["arm"] == baseline].copy()
    cand_df = valid.loc[valid["arm"] == candidate].copy()
    if base_df.empty or cand_df.empty:
        return None

    merged = pd.merge(
        cand_df[
            [
                *join_cols,
                "crps",
                "fit_seconds",
                "score_seconds",
                "peak_gpu_mib",
            ]
        ],
        base_df[
            [
                *join_cols,
                "crps",
                "fit_seconds",
                "score_seconds",
                "peak_gpu_mib",
            ]
        ],
        on=join_cols,
        suffixes=("_cand", "_base"),
        how="inner",
    )
    if merged.empty:
        return None

    merged["log_ratio"] = np.log(
        merged["crps_cand"].to_numpy(dtype=np.float64)
        / merged["crps_base"].to_numpy(dtype=np.float64)
    )
    merged["time_cand"] = merged["fit_seconds_cand"].to_numpy(
        dtype=np.float64
    ) + merged["score_seconds_cand"].to_numpy(dtype=np.float64)
    merged["time_base"] = merged["fit_seconds_base"].to_numpy(
        dtype=np.float64
    ) + merged["score_seconds_base"].to_numpy(dtype=np.float64)

    # Hierarchical average: folds -> context_sizes -> backends -> tables.
    by_tbs = (
        merged.groupby(
            ["dataset", "backend", "version", "context_size"], sort=True
        )["log_ratio"]
        .mean()
        .reset_index()
    )
    by_tb = (
        by_tbs.groupby(["dataset", "backend", "version"], sort=True)[
            "log_ratio"
        ]
        .mean()
        .reset_index()
    )
    by_table = by_tb.groupby("dataset", sort=True)["log_ratio"].mean()
    table_vals = by_table.to_numpy(dtype=np.float64)
    mean_log = float(np.mean(table_vals))
    geom_ratio = float(math.exp(mean_log))
    ci_lo, ci_hi = _common.paired_bootstrap_ci(
        table_vals, n_boot=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED
    )

    per_ctx_table = (
        by_tbs.groupby(["dataset", "context_size"], sort=True)["log_ratio"]
        .mean()
        .reset_index()
    )
    per_ctx_means = per_ctx_table.groupby("context_size", sort=True)[
        "log_ratio"
    ].mean()
    per_context_geom: dict[int, float] = {}
    for ctx, val in per_ctx_means.items():
        per_context_geom[int(ctx)] = float(math.exp(float(val)))

    per_table_geom: dict[str, float] = {}
    worse_tables: list[str] = []
    for table, val in by_table.items():
        ratio = float(math.exp(float(val)))
        per_table_geom[str(table)] = ratio
        if ratio > CONFIRM_TABLE_WORSE_RATIO:
            worse_tables.append(str(table))

    time_cand = merged["time_cand"].to_numpy(dtype=np.float64)
    time_base = merged["time_base"].to_numpy(dtype=np.float64)
    finite_time = (
        np.isfinite(time_cand)
        & np.isfinite(time_base)
        & (time_cand > 0.0)
        & (time_base > 0.0)
    )
    if bool(finite_time.any()):
        time_ratio = float(
            np.median(time_cand[finite_time])
            / np.median(time_base[finite_time])
        )
        med_paired_time = float(
            np.median(time_cand[finite_time] / time_base[finite_time])
        )
    else:
        time_ratio = float("nan")
        med_paired_time = float("nan")

    gpu_cand = merged["peak_gpu_mib_cand"].to_numpy(dtype=np.float64)
    gpu_base = merged["peak_gpu_mib_base"].to_numpy(dtype=np.float64)
    finite_gpu = (
        np.isfinite(gpu_cand)
        & np.isfinite(gpu_base)
        & (gpu_cand > 0.0)
        & (gpu_base > 0.0)
    )
    if bool(finite_gpu.any()):
        gpu_ratio = float(
            np.max(gpu_cand[finite_gpu]) / np.max(gpu_base[finite_gpu])
        )
        med_paired_gpu = float(
            np.median(gpu_cand[finite_gpu] / gpu_base[finite_gpu])
        )
    else:
        gpu_ratio = float("nan")
        med_paired_gpu = float("nan")

    return CandidateStats(
        candidate=candidate,
        n_tables=int(len(by_table)),
        mean_log_ratio=mean_log,
        geom_ratio=geom_ratio,
        pct_change=(geom_ratio - 1.0) * 100.0,
        ci_log_low=ci_lo,
        ci_log_high=ci_hi,
        ci_geom_low=(
            float(math.exp(ci_lo)) if math.isfinite(ci_lo) else math.nan
        ),
        ci_geom_high=(
            float(math.exp(ci_hi)) if math.isfinite(ci_hi) else math.nan
        ),
        per_context_geom_ratios=per_context_geom,
        per_table_geom_ratios=per_table_geom,
        n_tables_worse_2pct=len(worse_tables),
        worse_tables_2pct=tuple(sorted(worse_tables)),
        time_ratio=time_ratio,
        median_paired_time_ratio=med_paired_time,
        gpu_mem_ratio=gpu_ratio,
        median_paired_gpu_mem_ratio=med_paired_gpu,
    )


def summarize_selection(
    frame: pd.DataFrame,
    manifest_runs: Sequence[Mapping[str, Any]] | None,
) -> SelectionSummary:
    """Evaluates Stage 1 selection on the 8 selection tables."""
    stage_df = frame.loc[frame["stage"] == "selection"]
    widths = _compute_widths(stage_df)
    stats_by_cand: dict[str, CandidateStats] = {}
    for cand in CANDIDATES:
        stats = _compute_paired_stats(stage_df, cand, tables=SELECTION_TABLES)
        if stats is not None:
            stats_by_cand[cand] = stats

    ref_stats: dict[str, CandidateStats] = {}
    for ref in REFERENCE_ARMS:
        stats = _compute_paired_stats(stage_df, ref, tables=SELECTION_TABLES)
        if stats is not None:
            ref_stats[ref] = stats

    if manifest_runs is None:
        return SelectionSummary(
            decision=None,
            selected_candidate=None,
            stats_by_candidate=stats_by_cand,
            reference_stats=ref_stats,
            widths=widths,
            completeness_issues=("no manifest provided: decision withheld",),
        )

    stage_runs, issues = _check_stage_manifest_consistent(
        manifest_runs, "selection"
    )
    issues.extend(
        _check_completeness(
            stage_df,
            "selection",
            stage_runs,
            SELECTION_TABLES,
            (BASELINE, *CANDIDATES),
            require_gpu=False,
        )
    )
    if issues or len(stats_by_cand) != len(CANDIDATES):
        return SelectionSummary(
            decision="no_conclusion",
            selected_candidate=None,
            stats_by_candidate=stats_by_cand,
            reference_stats=ref_stats,
            widths=widths,
            completeness_issues=tuple(issues),
        )

    best_cand = min(
        CANDIDATES,
        key=lambda cand: stats_by_cand[cand].mean_log_ratio,
    )
    if stats_by_cand[best_cand].mean_log_ratio < 0.0:
        return SelectionSummary(
            decision=f"select:{best_cand}",
            selected_candidate=best_cand,
            stats_by_candidate=stats_by_cand,
            reference_stats=ref_stats,
            widths=widths,
            completeness_issues=(),
        )
    return SelectionSummary(
        decision="keep_default",
        selected_candidate=None,
        stats_by_candidate=stats_by_cand,
        reference_stats=ref_stats,
        widths=widths,
        completeness_issues=(),
    )


def _infer_confirmation_candidate(
    stage_df: pd.DataFrame,
    stage_runs: Sequence[Mapping[str, Any]],
) -> str | None:
    """Infers the confirmation candidate from manifest or dataframe."""
    for run in stage_runs:
        cand = run.get("candidate")
        if cand is not None and str(cand) in CANDIDATES:
            return str(cand)
    present = sorted(
        arm for arm in stage_df["arm"].unique() if arm in CANDIDATES
    )
    if len(present) == 1:
        return present[0]
    return None


def summarize_confirmation(
    frame: pd.DataFrame,
    manifest_runs: Sequence[Mapping[str, Any]] | None,
    *,
    candidate: str | None = None,
    selection: SelectionSummary | None = None,
) -> ConfirmationSummary:
    """Evaluates Stage 2 confirmation on the 28 confirmation tables."""
    stage_df = frame.loc[frame["stage"] == "confirmation"]
    widths = _compute_widths(stage_df)
    ref_stats: dict[str, CandidateStats] = {}
    for ref in REFERENCE_ARMS:
        stats = _compute_paired_stats(stage_df, ref, tables=CONFIRMATION_TABLES)
        if stats is not None:
            ref_stats[ref] = stats

    stage_runs: list[dict[str, Any]] = []
    manifest_issues: list[str] = []
    if manifest_runs is not None:
        stage_runs, manifest_issues = _check_stage_manifest_consistent(
            manifest_runs, "confirmation"
        )

    chosen = candidate or _infer_confirmation_candidate(stage_df, stage_runs)
    if chosen is None:
        issues = [
            *manifest_issues,
            "could not determine confirmation candidate",
        ]
        return ConfirmationSummary(
            candidate=None,
            decision=None if manifest_runs is None else "no_conclusion",
            criteria={},
            primary=None,
            excluding_image_tuned_7=None,
            excluding_image_all_12=None,
            reference_stats=ref_stats,
            widths=widths,
            completeness_issues=tuple(issues),
        )

    primary = _compute_paired_stats(
        stage_df, chosen, tables=CONFIRMATION_TABLES
    )
    tables_no_7 = tuple(
        t for t in CONFIRMATION_TABLES if t not in IMAGE_TUNED_CONFIRMATION_7
    )
    tables_no_12 = tuple(
        t for t in CONFIRMATION_TABLES if t not in IMAGE_ALL_CONFIRMATION_12
    )
    excl_7 = _compute_paired_stats(stage_df, chosen, tables=tables_no_7)
    excl_12 = _compute_paired_stats(stage_df, chosen, tables=tables_no_12)

    if manifest_runs is None:
        return ConfirmationSummary(
            candidate=chosen,
            decision=None,
            criteria={},
            primary=primary,
            excluding_image_tuned_7=excl_7,
            excluding_image_all_12=excl_12,
            reference_stats=ref_stats,
            widths=widths,
            completeness_issues=("no manifest provided: decision withheld",),
        )

    issues = list(manifest_issues)
    has_selection = (
        selection is not None
        or bool((frame["stage"] == "selection").any())
        or any(r.get("stage") == "selection" for r in manifest_runs)
    )
    if has_selection:
        sel = (
            selection
            if selection is not None
            else summarize_selection(frame, manifest_runs)
        )
        if sel.decision is None or sel.decision == "no_conclusion":
            issues.append(
                f"selection stage has no decision ({sel.decision!r}); "
                f"cannot adopt confirmation candidate {chosen!r}"
            )
        elif sel.decision == "keep_default" or sel.selected_candidate is None:
            issues.append(
                f"selection stage kept default ({sel.decision!r}); "
                f"cannot adopt confirmation candidate {chosen!r}"
            )
        elif sel.selected_candidate != chosen:
            issues.append(
                f"confirmed candidate {chosen!r} does not match "
                f"selection winner {sel.selected_candidate!r}"
            )
    issues.extend(
        _check_completeness(
            stage_df,
            "confirmation",
            stage_runs,
            CONFIRMATION_TABLES,
            (BASELINE, chosen),
            require_gpu=True,
        )
    )
    if issues or primary is None:
        return ConfirmationSummary(
            candidate=chosen,
            decision="no_conclusion",
            criteria={},
            primary=primary,
            excluding_image_tuned_7=excl_7,
            excluding_image_all_12=excl_12,
            reference_stats=ref_stats,
            widths=widths,
            completeness_issues=tuple(issues),
        )

    criteria = {
        "gain_ge_1pct_and_ci_below_0": (
            primary.geom_ratio <= CONFIRM_MIN_GAIN_RATIO
            and math.isfinite(primary.ci_log_high)
            and primary.ci_log_high < 0.0
        ),
        "no_context_worse_0_5pct": all(
            ratio <= CONFIRM_MAX_CONTEXT_WORSE_RATIO
            for ratio in primary.per_context_geom_ratios.values()
        ),
        "at_most_3_tables_worse_2pct": (
            primary.n_tables_worse_2pct <= CONFIRM_MAX_WORSE_TABLES
        ),
        "median_time_le_1_25x": (
            math.isfinite(primary.time_ratio)
            and primary.time_ratio <= CONFIRM_MAX_TIME_RATIO
        ),
        "peak_gpu_mem_le_1_25x": (
            math.isfinite(primary.gpu_mem_ratio)
            and primary.gpu_mem_ratio <= CONFIRM_MAX_GPU_MEM_RATIO
        ),
    }
    decision = f"adopt:{chosen}" if all(criteria.values()) else "keep_default"
    return ConfirmationSummary(
        candidate=chosen,
        decision=decision,
        criteria=criteria,
        primary=primary,
        excluding_image_tuned_7=excl_7,
        excluding_image_all_12=excl_12,
        reference_stats=ref_stats,
        widths=widths,
        completeness_issues=(),
    )


def summarize_csv(
    csv_path: pathlib.Path,
    *,
    manifest_path: pathlib.Path | None = None,
    candidate: str | None = None,
) -> StudySummary:
    """Summarizes Stage 1 and/or Stage 2 results from ``csv_path``."""
    frame = read_results_csv(csv_path)
    resolved_manifest = (
        manifest_path
        if manifest_path is not None
        else _common.manifest_path(csv_path)
    )
    runs = _load_manifest_runs(resolved_manifest)
    stages = set(frame["stage"].unique())
    selection = (
        summarize_selection(frame, runs) if "selection" in stages else None
    )
    confirmation = (
        summarize_confirmation(
            frame, runs, candidate=candidate, selection=selection
        )
        if "confirmation" in stages
        else None
    )
    return StudySummary(
        selection=selection,
        confirmation=confirmation,
        has_manifest=runs is not None,
    )


def _fmt_stats_row(stats: CandidateStats) -> str:
    """Formats one Markdown table row for ``CandidateStats``."""
    ctx_parts = [
        f"{ctx}: {(ratio - 1.0) * 100.0:+.2f}%"
        for ctx, ratio in sorted(stats.per_context_geom_ratios.items())
    ]
    return (
        f"| `{stats.candidate}` | {stats.n_tables} | "
        f"{stats.pct_change:+.2f}% | "
        f"[{(stats.ci_geom_low - 1.0) * 100.0:+.2f}%, "
        f"{(stats.ci_geom_high - 1.0) * 100.0:+.2f}%] | "
        f"{stats.n_tables_worse_2pct} | "
        f"{stats.time_ratio:.2f}x | {stats.gpu_mem_ratio:.2f}x | "
        f"{', '.join(ctx_parts)} |"
    )


def _fmt_widths_section(widths: Mapping[str, WidthSummary]) -> list[str]:
    """Formats aggregate and per-(dataset, context_size) output widths."""
    if not widths:
        return []
    arms = sorted(widths)
    lines = [
        "",
        "### Output widths (`n_features`)",
        "",
        "| Arm | Rows | Min | Median | Max | Rows > 120 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in arms:
        w = widths[arm]
        lines.append(
            f"| `{w.arm}` | {w.n_rows} | {w.min_features} | "
            f"{w.median_features:.1f} | {w.max_features} | {w.n_over_120} |"
        )
    all_keys: set[tuple[str, int]] = set()
    for arm in arms:
        all_keys.update(widths[arm].per_dataset_context.keys())
    if all_keys:
        header = (
            "| Dataset | Context | "
            + " | ".join(f"`{arm}`" for arm in arms)
            + " |"
        )
        sep = "| --- | ---: | " + " | ".join("---:" for _ in arms) + " |"
        lines.extend(["", "#### Per-dataset output widths", "", header, sep])
        for dataset, ctx in sorted(all_keys):
            cells: list[str] = []
            for arm in arms:
                vals = widths[arm].per_dataset_context.get((dataset, ctx))
                if not vals:
                    cells.append("-")
                elif vals[0] == vals[-1]:
                    cells.append(str(vals[0]))
                else:
                    cells.append(f"{vals[0]}..{vals[-1]}")
            lines.append(f"| `{dataset}` | {ctx} | " + " | ".join(cells) + " |")
    return lines


def format_markdown_report(
    summary: StudySummary,
    *,
    synthetic_results: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Formats a ``StudySummary`` (and optional synthetic checks)."""
    lines: list[str] = ["# Tabularizer Feature-Budget Study Summary"]

    if summary.selection is not None:
        sel = summary.selection
        lines.extend(
            [
                "",
                "## Stage 1: Selection (8 tables)",
                "",
                f"- **Decision:** `{sel.decision}`",
            ]
        )
        if sel.completeness_issues:
            lines.append(
                "- **Completeness issues:** "
                + "; ".join(sel.completeness_issues)
            )
        lines.extend(
            [
                "",
                "| Arm | Tables | Mean CRPS change | 95% CI | >2% worse | "
                "Time | Peak GPU | By context |",
                "| --- | ---: | ---: | :---: | ---: | ---: | ---: | --- |",
            ]
        )
        ordered = sorted(
            sel.stats_by_candidate.values(),
            key=lambda s: s.mean_log_ratio,
        )
        for stats in ordered:
            lines.append(_fmt_stats_row(stats))
        for stats in sel.reference_stats.values():
            lines.append(_fmt_stats_row(stats))
        lines.extend(_fmt_widths_section(sel.widths))

    if summary.confirmation is not None:
        conf = summary.confirmation
        lines.extend(
            [
                "",
                "## Stage 2: Confirmation (28 tables)",
                "",
                f"- **Candidate:** `{conf.candidate}`",
                f"- **Decision:** `{conf.decision}`",
            ]
        )
        if conf.completeness_issues:
            lines.append(
                "- **Completeness issues:** "
                + "; ".join(conf.completeness_issues)
            )
        if conf.criteria:
            lines.append("")
            lines.append("### Decision criteria (all 28 confirmation tables)")
            for name, passed in conf.criteria.items():
                mark = "PASS" if passed else "FAIL"
                lines.append(f"- `{name}`: **{mark}**")

        rows: list[tuple[str, CandidateStats | None]] = [
            ("All 28 confirmation tables", conf.primary),
            (
                "21 tables (excl. 7 image-tuned)",
                conf.excluding_image_tuned_7,
            ),
            (
                "16 text-only tables (excl. 12 image)",
                conf.excluding_image_all_12,
            ),
        ]
        lines.extend(
            [
                "",
                "| Subset | Arm | Tables | Mean CRPS change | 95% CI | "
                ">2% worse | Time | Peak GPU | By context |",
                "| --- | --- | ---: | ---: | :---: |"
                " ---: | ---: | ---: | --- |",
            ]
        )
        for label, stats in rows:
            if stats is None:
                continue
            body = _fmt_stats_row(stats).lstrip("| ")
            lines.append(f"| {label} | {body}")
        for stats in conf.reference_stats.values():
            body = _fmt_stats_row(stats).lstrip("| ")
            lines.append(f"| Reference (all 28) | {body}")

        if conf.primary is not None and conf.primary.worse_tables_2pct:
            lines.append("")
            lines.append(
                "Tables > 2% worse: "
                + ", ".join(f"`{t}`" for t in conf.primary.worse_tables_2pct)
            )
        lines.extend(_fmt_widths_section(conf.widths))

    if synthetic_results is not None:
        lines.extend(
            [
                "",
                "## Synthetic checks",
                "",
                "| Check | Arm | R2 | Kept signal | n_features | Details |",
                "| --- | --- | ---: | :---: | ---: | --- |",
            ]
        )
        for rec in synthetic_results:
            details = json.dumps(rec.get("details", {}), sort_keys=True)
            lines.append(
                f"| `{rec['check']}` | `{rec['arm']}` | {rec['r2']:.3f} | "
                f"{rec['kept_signal']} | {rec['n_features']} | `{details}` |"
            )

    return "\n".join(lines) + "\n"
