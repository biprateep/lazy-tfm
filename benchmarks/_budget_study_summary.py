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
    return _common.read_study_csv(
        csv_path,
        required_columns=REQUIRED_COLUMNS,
        key_columns=KEY_COLUMNS,
        float_columns=_FLOAT_COLUMNS,
        int_columns=("fold", "context_size", "seed"),
        str_columns=("stage", "dataset", "arm", "backend", "version", "error"),
    )


def validate_frame(frame: pd.DataFrame, *, source: str = "results") -> None:
    """Validates key uniqueness and per-slot row-count consistency.

    Raises:
        ValueError: On missing columns, duplicate primary keys, or
            inconsistent ``n_train``/``n_test`` inside any
            ``(stage, dataset, fold, context_size)`` slot.
    """
    _common.validate_study_frame(
        frame,
        required_columns=REQUIRED_COLUMNS,
        key_columns=KEY_COLUMNS,
        source=source,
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
    return _common.check_stage_manifest_consistent(runs, stage)


def _expected_models_from_manifest(
    settings: Mapping[str, Any],
) -> list[tuple[str, str]]:
    """Extracts expected ``(backend, version)`` pairs from manifest."""
    return _common.expected_models_from_manifest(settings)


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
    return _common.check_protocol_slots(
        stage_df,
        stage,
        stage_runs,
        protocol_tables=protocol_tables,
        expected_arms=expected_arms,
        required_backends=REQUIRED_BACKENDS,
        required_folds=REQUIRED_FOLDS,
        required_context_sizes=REQUIRED_CONTEXT_SIZES,
        require_gpu=require_gpu,
        check_refits=False,
    )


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
    metrics = _common.paired_log_ratio_metrics(
        valid,
        candidate,
        baseline,
        slot_cols=(
            "dataset",
            "backend",
            "version",
            "context_size",
            "fold",
            "seed",
        ),
        worse_ratio=CONFIRM_TABLE_WORSE_RATIO,
        n_boot=BOOTSTRAP_DRAWS,
        seed=BOOTSTRAP_SEED,
    )
    if metrics is None:
        return None
    return CandidateStats(candidate=candidate, **metrics)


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
