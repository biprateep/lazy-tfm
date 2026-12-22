# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline unit tests for ``benchmarks/budget_study.py`` (#738, #696)."""

from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

import lazy
from lazy import _multabench
from lazy import distributions

BENCH_DIR = pathlib.Path(__file__).resolve().parents[2] / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import _budget_study_summary as summary_mod  # noqa: E402
import _common  # noqa: E402
import budget_study as study_mod  # noqa: E402


def _make_manifest(
    *,
    stage: str,
    tables: list[str] | tuple[str, ...],
    arms: list[str] | tuple[str, ...],
    models: list[dict[str, str]] | None = None,
    folds: list[int] | None = None,
    context_sizes: list[int] | None = None,
    candidate: str | None = None,
    seed: int = 0,
    run_id: str = "run-1",
    commit: str = "abc1234",
) -> dict[str, Any]:
    """Builds a minimal valid manifest run dictionary for summary tests."""
    resolved_models = models or [
        {"spec": "tabpfn:v3.5", "backend": "tabpfn", "version": "v3.5"},
        {"spec": "tabicl:v2", "backend": "tabicl", "version": "v2"},
    ]
    return {
        "run": run_id,
        "stage": stage,
        "candidate": candidate,
        "expected_tables": list(tables),
        "expected_arms": list(arms),
        "commit": commit,
        "dirty": False,
        "comparison_settings": {
            "models": resolved_models,
            "folds": folds if folds is not None else [0, 1, 2],
            "context_sizes": (
                context_sizes
                if context_sizes is not None
                else [256, 1024, 4096]
            ),
            "max_test": 2000,
            "seed": seed,
            "data_home": None,
        },
    }


def _sim_selection_rows(
    *,
    cand_ratios: dict[str, float],
    models: tuple[tuple[str, str], ...] = (
        ("tabpfn", "v3.5"),
        ("tabicl", "v2"),
    ),
    folds: tuple[int, ...] = (0, 1, 2),
    context_sizes: tuple[int, ...] = (256, 1024, 4096),
    include_ref: bool = True,
    seed: int = 0,
) -> pd.DataFrame:
    """Generates simulated Stage 1 selection rows."""
    arms = [summary_mod.BASELINE, *summary_mod.CANDIDATES]
    if include_ref:
        arms.append("tabular_only")
    rows: list[dict[str, Any]] = []
    for table in summary_mod.SELECTION_TABLES:
        for backend, version in models:
            for ctx in context_sizes:
                for fold in folds:
                    for arm in arms:
                        ratio = (
                            1.0
                            if arm == "default"
                            else cand_ratios.get(arm, 1.02)
                        )
                        n_feat = (
                            140 if arm in ("keep", "keep_and_floor") else 120
                        )
                        rows.append(
                            {
                                "stage": "selection",
                                "dataset": table,
                                "fold": fold,
                                "context_size": ctx,
                                "arm": arm,
                                "backend": backend,
                                "version": version,
                                "params": "{}",
                                "seed": seed,
                                "n_train": ctx,
                                "n_test": 500,
                                "n_table_raw": 10,
                                "n_item_cols": 1,
                                "n_features": n_feat,
                                "allocations_json": "{}",
                                "noise_floor_active": arm
                                in (
                                    "floor",
                                    "keep_and_floor",
                                ),
                                "noise_floor_json": "{}",
                                "crps": 1.0 * ratio,
                                "cde_loss": 0.0,
                                "nll": 0.0,
                                "rmse": 1.0,
                                "fit_seconds": 2.0,
                                "score_seconds": 1.0,
                                "peak_rss_mib": 100.0,
                                "peak_gpu_mib": 1000.0,
                                "peak_gpu_reserved_mib": 1200.0,
                                "run": "run-1",
                                "error": "",
                            }
                        )
    return pd.DataFrame(rows)


def _sim_confirmation_rows(
    *,
    candidate: str = "floor",
    table_ratios: dict[str, float] | None = None,
    context_ratios: dict[int, float] | None = None,
    default_ratio: float = 0.97,
    time_mult: float = 1.05,
    gpu_mult: float = 1.05,
    models: tuple[tuple[str, str], ...] = (
        ("tabpfn", "v3.5"),
        ("tabicl", "v2"),
    ),
    folds: tuple[int, ...] = (0, 1, 2),
    context_sizes: tuple[int, ...] = (256, 1024, 4096),
    seed: int = 0,
) -> pd.DataFrame:
    """Generates simulated Stage 2 confirmation rows across all 28 tables."""
    tmap = table_ratios or {}
    cmap = context_ratios or {}
    rows: list[dict[str, Any]] = []
    for table in summary_mod.CONFIRMATION_TABLES:
        for backend, version in models:
            for ctx in context_sizes:
                for fold in folds:
                    base_crps = 2.0
                    c_ratio = tmap.get(table, cmap.get(ctx, default_ratio))
                    for arm in (summary_mod.BASELINE, candidate):
                        is_cand = arm == candidate
                        rows.append(
                            {
                                "stage": "confirmation",
                                "dataset": table,
                                "fold": fold,
                                "context_size": ctx,
                                "arm": arm,
                                "backend": backend,
                                "version": version,
                                "params": "{}",
                                "seed": seed,
                                "n_train": ctx,
                                "n_test": 500,
                                "n_table_raw": 10,
                                "n_item_cols": 1,
                                "n_features": 145 if arm == "keep" else 120,
                                "allocations_json": "{}",
                                "noise_floor_active": arm == "floor",
                                "noise_floor_json": "{}",
                                "crps": base_crps
                                * (c_ratio if is_cand else 1.0),
                                "cde_loss": 0.0,
                                "nll": 0.0,
                                "rmse": 1.0,
                                "fit_seconds": 4.0
                                * (time_mult if is_cand else 1.0),
                                "score_seconds": 1.0
                                * (time_mult if is_cand else 1.0),
                                "peak_rss_mib": 100.0,
                                "peak_gpu_mib": 2000.0
                                * (gpu_mult if is_cand else 1.0),
                                "peak_gpu_reserved_mib": 2200.0,
                                "run": "run-1",
                                "error": "",
                            }
                        )
    return pd.DataFrame(rows)


def _write_csv_and_manifest(
    tmp_path: pathlib.Path,
    frame: pd.DataFrame,
    runs: list[dict[str, Any]] | None,
    name: str = "study.csv",
) -> tuple[pathlib.Path, pathlib.Path | None]:
    """Writes CSV and optional manifest JSON into ``tmp_path``."""
    csv_path = tmp_path / name
    frame.to_csv(csv_path, index=False)
    if runs is None:
        return csv_path, None
    mpath = _common.manifest_path(csv_path)
    mpath.write_text(json.dumps({"runs": runs}), encoding="utf-8")
    return csv_path, mpath


def test_protocol_tables_and_candidates_match_multabench() -> None:
    """Protocol lists 8+28 disjoint valid MulTaBench regression tables."""
    sel = set(summary_mod.SELECTION_TABLES)
    conf = set(summary_mod.CONFIRMATION_TABLES)
    img7 = set(summary_mod.IMAGE_TUNED_CONFIRMATION_7)
    img12 = set(summary_mod.IMAGE_ALL_CONFIRMATION_12)
    assert len(summary_mod.SELECTION_TABLES) == 8
    assert len(summary_mod.CONFIRMATION_TABLES) == 28
    assert len(sel) == 8
    assert len(conf) == 28
    assert sel.isdisjoint(conf)
    assert len(summary_mod.IMAGE_TUNED_CONFIRMATION_7) == 7
    assert len(summary_mod.IMAGE_ALL_CONFIRMATION_12) == 12
    assert img7 < img12 < conf
    for name in sel | conf:
        table = _multabench.DATASETS[name]
        assert table.task == "regression"
    for name in img12:
        assert _multabench.DATASETS[name].image_column is not None
    assert len(summary_mod.CANDIDATES) == 7
    assert "tabular_only" in summary_mod.REFERENCE_ARMS
    assert "tabular_only" not in summary_mod.CANDIDATES


def test_build_tabularizer_matches_protocol_candidates() -> None:
    """Each candidate sets its exact Tabularizer parameters."""
    cols = {"txt": "text"}
    default = study_mod.build_tabularizer(
        "default", cols, n_context=256, seed=7
    )
    assert default.n_columns == 120
    assert default.table == "corr"
    assert default.noise_floor is False
    assert default.reducer == "pca"
    assert default.weights == "equal"
    assert default.random_state == 7

    floor = study_mod.build_tabularizer("floor", cols, n_context=2000, seed=0)
    assert floor.noise_floor is True

    keep = study_mod.build_tabularizer("keep", cols, n_context=256, seed=0)
    assert keep.table == "keep"
    assert keep.noise_floor is False

    keep_floor = study_mod.build_tabularizer(
        "keep_and_floor", cols, n_context=256, seed=0
    )
    assert keep_floor.table == "keep"
    assert keep_floor.noise_floor is True

    tfirst = study_mod.build_tabularizer(
        "table_first", cols, n_context=256, seed=0
    )
    assert isinstance(tfirst.table, lazy.Source)
    assert tfirst.table.method == "corr"
    assert tfirst.table.weight == pytest.approx(1000.0)

    pls = study_mod.build_tabularizer("pls", cols, n_context=256, seed=0)
    assert pls.reducer == "pls"

    narrow = study_mod.build_tabularizer("narrow", cols, n_context=256, seed=0)
    assert narrow.n_columns == 60

    scf_small = study_mod.build_tabularizer(
        "small_context_floor", cols, n_context=999, seed=0
    )
    scf_large = study_mod.build_tabularizer(
        "small_context_floor", cols, n_context=1000, seed=0
    )
    assert scf_small.noise_floor is True
    assert scf_large.noise_floor is False


@pytest.mark.parametrize("arm", (summary_mod.BASELINE, *summary_mod.CANDIDATES))
def test_ordinary_tables_pass_unchanged_under_every_candidate(
    arm: str,
) -> None:
    """Narrow and wide ordinary tables bypass reduction under every arm."""
    rng = np.random.default_rng(42)
    n_rows = 40
    y = rng.normal(size=n_rows)

    narrow_df = pd.DataFrame(
        {f"x{i}": rng.normal(size=n_rows) for i in range(8)}
    )
    narrow_df["cat"] = pd.Categorical(rng.choice(["a", "b", "c"], size=n_rows))
    narrow_df["flag"] = rng.choice([True, False], size=n_rows)

    tab_narrow = study_mod.build_tabularizer(arm, {}, n_context=256, seed=0)
    out_narrow = tab_narrow.fit_transform(narrow_df, y)
    assert out_narrow.shape == narrow_df.shape
    for col in narrow_df.columns:
        out_col = f"remainder__{col}"
        assert out_col in out_narrow.columns
        assert out_narrow[out_col].dtype == narrow_df[col].dtype
        pd.testing.assert_series_equal(
            out_narrow[out_col].reset_index(drop=True),
            narrow_df[col].reset_index(drop=True),
            check_names=False,
        )

    wide_df = pd.DataFrame(
        {f"w{i}": rng.normal(size=n_rows) for i in range(150)}
    )
    tab_wide = study_mod.build_tabularizer(arm, {}, n_context=256, seed=0)
    out_wide = tab_wide.fit_transform(wide_df, y)
    assert out_wide.shape == (n_rows, 150)
    np.testing.assert_array_equal(out_wide.to_numpy(), wide_df.to_numpy())


def test_synthetic_checks_signal_retention_offline() -> None:
    """Offline synthetic checks separate PLS, table-first, and stats block."""
    results = study_mod.run_synthetic_checks(
        ("pls", "keep", "table_first", "floor"), seed=0
    )
    by_key = {(r["check"], r["arm"]): r for r in results}

    # Check 1: PLS recovers low-variance orthogonal embedding direction.
    lv_default = by_key[("low_variance_embedding_signal", "default")]
    lv_pls = by_key[("low_variance_embedding_signal", "pls")]
    assert lv_default["kept_signal"] is False
    assert lv_pls["kept_signal"] is True
    assert lv_pls["r2"] > lv_default["r2"] + 0.4

    # Check 2: keep and table_first retain all signal columns under noise.
    cn_keep = by_key[("correlated_noise", "keep")]
    cn_tfirst = by_key[("correlated_noise", "table_first")]
    assert cn_keep["kept_signal"] is True
    assert cn_tfirst["kept_signal"] is True
    assert cn_keep["details"]["n_signal_raw_kept"] == 4
    assert cn_tfirst["details"]["n_signal_raw_kept"] == 4

    # Check 3: z-scored image encoder loses brightness; statistics keeps it.
    br_default = by_key[("brightness_removed_by_scaling", "default")]
    assert br_default["details"]["no_statistics_r2"] < 0.2
    assert br_default["details"]["statistics_cols"] > 0
    assert br_default["kept_signal"] is True


def test_selection_picks_lowest_and_ignores_reference(
    tmp_path: pathlib.Path,
) -> None:
    """Stage 1 selects lowest candidate < 0 and ignores tabular_only."""
    frame = _sim_selection_rows(
        cand_ratios={
            "floor": 0.96,
            "keep": 0.98,
            "keep_and_floor": 0.97,
            "table_first": 0.99,
            "pls": 1.01,
            "narrow": 1.00,
            "small_context_floor": 0.975,
            "tabular_only": 0.80,
        }
    )
    run = _make_manifest(
        stage="selection",
        tables=summary_mod.SELECTION_TABLES,
        arms=(summary_mod.BASELINE, *summary_mod.CANDIDATES),
    )
    csv_path, mpath = _write_csv_and_manifest(tmp_path, frame, [run])
    summary = summary_mod.summarize_csv(csv_path, manifest_path=mpath)
    assert summary.selection is not None
    assert summary.selection.decision == "select:floor"
    assert summary.selection.selected_candidate == "floor"
    assert "tabular_only" in summary.selection.reference_stats
    assert summary.selection.widths["keep"].n_over_120 > 0

    frame_none = _sim_selection_rows(
        cand_ratios={
            "floor": 1.00,
            "keep": 1.02,
            "keep_and_floor": 1.01,
            "table_first": 1.03,
            "pls": 1.04,
            "narrow": 1.02,
            "small_context_floor": 1.005,
            "tabular_only": 0.70,
        }
    )
    csv_none, mpath_none = _write_csv_and_manifest(
        tmp_path, frame_none, [run], name="none.csv"
    )
    res_none = summary_mod.summarize_csv(csv_none, manifest_path=mpath_none)
    assert res_none.selection is not None
    assert res_none.selection.decision == "keep_default"
    assert res_none.selection.selected_candidate is None


def test_selection_completeness_and_no_manifest(
    tmp_path: pathlib.Path,
) -> None:
    """Missing manifest -> None; missing/failed slots -> no_conclusion."""
    frame = _sim_selection_rows(cand_ratios={"floor": 0.95})
    csv_no_m, _ = _write_csv_and_manifest(tmp_path, frame, None, name="nom.csv")
    res_no_m = summary_mod.summarize_csv(csv_no_m, manifest_path=None)
    assert res_no_m.selection is not None
    assert res_no_m.selection.decision is None

    run = _make_manifest(
        stage="selection",
        tables=summary_mod.SELECTION_TABLES,
        arms=(summary_mod.BASELINE, *summary_mod.CANDIDATES),
    )
    dropped = frame.loc[
        ~(
            (frame["dataset"] == "mango_mass")
            & (frame["arm"] == "narrow")
            & (frame["backend"] == "tabicl")
        )
    ]
    csv_drop, mpath_drop = _write_csv_and_manifest(
        tmp_path, dropped, [run], name="drop.csv"
    )
    res_drop = summary_mod.summarize_csv(csv_drop, manifest_path=mpath_drop)
    assert res_drop.selection is not None
    assert res_drop.selection.decision == "no_conclusion"

    failed = frame.copy()
    mask = (failed["dataset"] == "book_price") & (failed["arm"] == "pls")
    failed.loc[mask, "error"] = "boom"
    csv_fail, mpath_fail = _write_csv_and_manifest(
        tmp_path, failed, [run], name="fail.csv"
    )
    res_fail = summary_mod.summarize_csv(csv_fail, manifest_path=mpath_fail)
    assert res_fail.selection is not None
    assert res_fail.selection.decision == "no_conclusion"


def test_confirmation_all_criteria_and_sensitivities(
    tmp_path: pathlib.Path,
) -> None:
    """Stage 2 adopts only when all criteria pass; reports 28/21/16."""
    run = _make_manifest(
        stage="confirmation",
        tables=summary_mod.CONFIRMATION_TABLES,
        arms=(summary_mod.BASELINE, "keep"),
        candidate="keep",
    )
    good = _sim_confirmation_rows(
        candidate="keep",
        default_ratio=0.97,
        time_mult=1.20,
        gpu_mult=1.20,
    )
    csv_ok, mpath_ok = _write_csv_and_manifest(
        tmp_path, good, [run], name="ok.csv"
    )
    res_ok = summary_mod.summarize_csv(csv_ok, manifest_path=mpath_ok)
    conf = res_ok.confirmation
    assert conf is not None
    assert conf.decision == "adopt:keep"
    assert all(conf.criteria.values())
    assert conf.primary is not None and conf.primary.n_tables == 28
    assert conf.excluding_image_tuned_7 is not None
    assert conf.excluding_image_tuned_7.n_tables == 21
    assert conf.excluding_image_all_12 is not None
    assert conf.excluding_image_all_12.n_tables == 16
    assert conf.widths["keep"].n_over_120 > 0
    md = summary_mod.format_markdown_report(res_ok)
    assert "21 tables (excl. 7 image-tuned)" in md
    assert "16 text-only tables (excl. 12 image)" in md
    assert "Output widths (`n_features`)" in md
    assert "#### Per-dataset output widths" in md
    assert f"| `{summary_mod.CONFIRMATION_TABLES[0]}` | 256 | 120 | 145 |" in md

    # Mean gain < 1% fails.
    small_gain = _sim_confirmation_rows(candidate="keep", default_ratio=0.992)
    csv_sg, m_sg = _write_csv_and_manifest(
        tmp_path, small_gain, [run], name="sg.csv"
    )
    res_sg = summary_mod.summarize_csv(csv_sg, manifest_path=m_sg)
    assert res_sg.confirmation is not None
    assert res_sg.confirmation.decision == "keep_default"
    assert not res_sg.confirmation.criteria["gain_ge_1pct_and_ci_below_0"]

    # High variance so mean >= 1% gain but CI crosses 0 fails.
    wide_ci_map = {
        t: (0.85 if i % 2 == 0 else 1.15)
        for i, t in enumerate(summary_mod.CONFIRMATION_TABLES)
    }
    wide_ci = _sim_confirmation_rows(candidate="keep", table_ratios=wide_ci_map)
    csv_ci, m_ci = _write_csv_and_manifest(
        tmp_path, wide_ci, [run], name="ci.csv"
    )
    res_ci = summary_mod.summarize_csv(csv_ci, manifest_path=m_ci)
    assert res_ci.confirmation is not None
    assert res_ci.confirmation.decision == "keep_default"
    assert not res_ci.confirmation.criteria["gain_ge_1pct_and_ci_below_0"]

    # One context size > 0.5% worse fails.
    bad_ctx = _sim_confirmation_rows(
        candidate="keep",
        context_ratios={256: 1.006, 1024: 0.96, 4096: 0.96},
    )
    csv_ctx, m_ctx = _write_csv_and_manifest(
        tmp_path, bad_ctx, [run], name="ctx.csv"
    )
    res_ctx = summary_mod.summarize_csv(csv_ctx, manifest_path=m_ctx)
    assert res_ctx.confirmation is not None
    assert res_ctx.confirmation.decision == "keep_default"
    assert not res_ctx.confirmation.criteria["no_context_worse_0_5pct"]

    # Exactly 3 tables > 2% worse passes; 4 fails.
    three_worse = {summary_mod.CONFIRMATION_TABLES[i]: 1.03 for i in range(3)}
    four_worse = {summary_mod.CONFIRMATION_TABLES[i]: 1.03 for i in range(4)}
    csv_3, m_3 = _write_csv_and_manifest(
        tmp_path,
        _sim_confirmation_rows(
            candidate="keep", default_ratio=0.96, table_ratios=three_worse
        ),
        [run],
        name="w3.csv",
    )
    csv_4, m_4 = _write_csv_and_manifest(
        tmp_path,
        _sim_confirmation_rows(
            candidate="keep", default_ratio=0.96, table_ratios=four_worse
        ),
        [run],
        name="w4.csv",
    )
    res_3 = summary_mod.summarize_csv(csv_3, manifest_path=m_3)
    res_4 = summary_mod.summarize_csv(csv_4, manifest_path=m_4)
    assert res_3.confirmation is not None
    assert res_3.confirmation.decision == "adopt:keep"
    assert res_4.confirmation is not None
    assert res_4.confirmation.decision == "keep_default"
    assert not res_4.confirmation.criteria["at_most_3_tables_worse_2pct"]

    # Time +26% fails; GPU +26% fails.
    csv_t, m_t = _write_csv_and_manifest(
        tmp_path,
        _sim_confirmation_rows(candidate="keep", time_mult=1.26),
        [run],
        name="time.csv",
    )
    csv_g, m_g = _write_csv_and_manifest(
        tmp_path,
        _sim_confirmation_rows(candidate="keep", gpu_mult=1.26),
        [run],
        name="gpu.csv",
    )
    res_t = summary_mod.summarize_csv(csv_t, manifest_path=m_t)
    res_g = summary_mod.summarize_csv(csv_g, manifest_path=m_g)
    assert res_t.confirmation is not None
    assert not res_t.confirmation.criteria["median_time_le_1_25x"]
    assert res_t.confirmation.decision == "keep_default"
    assert res_g.confirmation is not None
    assert not res_g.confirmation.criteria["peak_gpu_mem_le_1_25x"]
    assert res_g.confirmation.decision == "keep_default"

    # Missing GPU memory forces no_conclusion.
    no_gpu = good.copy()
    no_gpu.loc[0, "peak_gpu_mib"] = float("nan")
    csv_ng, m_ng = _write_csv_and_manifest(
        tmp_path, no_gpu, [run], name="ng.csv"
    )
    res_ng = summary_mod.summarize_csv(csv_ng, manifest_path=m_ng)
    assert res_ng.confirmation is not None
    assert res_ng.confirmation.decision == "no_conclusion"


def test_confirmation_missing_protocol_backend_fold_or_context(
    tmp_path: pathlib.Path,
) -> None:
    """Omitting a required backend, fold, or context yields no_conclusion."""
    # Missing tabicl.
    run_no_b = _make_manifest(
        stage="confirmation",
        tables=summary_mod.CONFIRMATION_TABLES,
        arms=(summary_mod.BASELINE, "floor"),
        candidate="floor",
        models=[
            {"spec": "tabpfn:v3.5", "backend": "tabpfn", "version": "v3.5"}
        ],
    )
    df_no_b = _sim_confirmation_rows(
        candidate="floor", models=(("tabpfn", "v3.5"),)
    )
    c_b, m_b = _write_csv_and_manifest(
        tmp_path, df_no_b, [run_no_b], name="nob.csv"
    )
    r_b = summary_mod.summarize_csv(c_b, manifest_path=m_b)
    assert r_b.confirmation is not None
    assert r_b.confirmation.decision == "no_conclusion"

    # Missing fold 2.
    run_no_f = _make_manifest(
        stage="confirmation",
        tables=summary_mod.CONFIRMATION_TABLES,
        arms=(summary_mod.BASELINE, "floor"),
        candidate="floor",
        folds=[0, 1],
    )
    df_no_f = _sim_confirmation_rows(candidate="floor", folds=(0, 1))
    c_f, m_f = _write_csv_and_manifest(
        tmp_path, df_no_f, [run_no_f], name="nof.csv"
    )
    r_f = summary_mod.summarize_csv(c_f, manifest_path=m_f)
    assert r_f.confirmation is not None
    assert r_f.confirmation.decision == "no_conclusion"

    # Missing context size 4096.
    run_no_c = _make_manifest(
        stage="confirmation",
        tables=summary_mod.CONFIRMATION_TABLES,
        arms=(summary_mod.BASELINE, "floor"),
        candidate="floor",
        context_sizes=[256, 1024],
    )
    df_no_c = _sim_confirmation_rows(
        candidate="floor", context_sizes=(256, 1024)
    )
    c_c, m_c = _write_csv_and_manifest(
        tmp_path, df_no_c, [run_no_c], name="noc.csv"
    )
    r_c = summary_mod.summarize_csv(c_c, manifest_path=m_c)
    assert r_c.confirmation is not None
    assert r_c.confirmation.decision == "no_conclusion"


def test_consistency_validation_and_hierarchy(tmp_path: pathlib.Path) -> None:
    """Validates per-slot n_train/n_test consistency and aggregation order."""
    frame = _sim_confirmation_rows(candidate="floor", default_ratio=0.98)
    bad = frame.copy()
    mask = (
        (bad["dataset"] == summary_mod.CONFIRMATION_TABLES[0])
        & (bad["fold"] == 0)
        & (bad["context_size"] == 256)
        & (bad["arm"] == "floor")
        & (bad["backend"] == "tabpfn")
    )
    bad.loc[mask, "n_train"] = 999
    csv_bad = tmp_path / "bad.csv"
    bad.to_csv(csv_bad, index=False)
    with pytest.raises(ValueError, match="inconsistent n_train"):
        summary_mod.read_results_csv(csv_bad)

    # Hierarchical average check: table A has 3 folds at ctx=256 and 1 at 1024.
    rows: list[dict[str, Any]] = []
    specs = [
        ("t1", 256, 0, math.exp(0.1)),
        ("t1", 256, 1, math.exp(0.1)),
        ("t1", 256, 2, math.exp(0.1)),
        ("t1", 1024, 0, math.exp(0.5)),
    ]
    for ds, ctx, fold, ratio in specs:
        for arm, val in (("default", 1.0), ("floor", ratio)):
            rows.append(
                {
                    "stage": "selection",
                    "dataset": ds,
                    "fold": fold,
                    "context_size": ctx,
                    "arm": arm,
                    "backend": "tabpfn",
                    "version": "v3.5",
                    "seed": 0,
                    "n_train": ctx,
                    "n_test": 100,
                    "n_features": 120,
                    "crps": val,
                    "fit_seconds": 1.0,
                    "score_seconds": 1.0,
                    "peak_gpu_mib": 100.0,
                    "error": "",
                }
            )
    stats = summary_mod._compute_paired_stats(
        pd.DataFrame(rows), "floor", tables=("t1",)
    )
    assert stats is not None
    # Mean over folds: ctx 256 -> 0.1, ctx 1024 -> 0.5; mean over ctx -> 0.3
    # (naive row mean would be (0.1*3 + 0.5)/4 = 0.2).
    assert stats.mean_log_ratio == pytest.approx(0.3)


class _FakeEstimator:
    """Minimal fake estimator exposing ``grid_`` and ``predict_proba``."""

    def __init__(self, *, score_scale: float = 1.0, fail: bool = False) -> None:
        self.score_scale = score_scale
        self.fail = fail
        self.grid_ = np.linspace(-3.0, 3.0, 61)
        self.n_features_in_ = 0

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        return {"version": "fake-v1"}

    def fit(self, X: pd.DataFrame, y: np.ndarray[Any, Any]) -> _FakeEstimator:
        del y
        if self.fail:
            raise RuntimeError("simulated fit failure")
        self.n_features_in_ = int(X.shape[1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray[Any, Any]:
        n_rows = len(X)
        centers = self.grid_[None, :]
        sigma = 0.5 * self.score_scale
        pdf = np.exp(-0.5 * (centers / sigma) ** 2)
        dist = distributions.HistogramDistribution.from_centers(
            self.grid_, pdf, normalization="trapezoid"
        )
        return np.repeat(dist.pdf(self.grid_), n_rows, axis=0)


def test_cli_auto_resume_retry_and_mismatch(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI runs auto workflow, resumes, retries errors, and checks config."""
    fake_tables = ("tbl_a", "tbl_b")
    conf_tables = ("conf_a",)
    monkeypatch.setattr(study_mod, "SELECTION_TABLES", fake_tables)
    monkeypatch.setattr(study_mod, "CONFIRMATION_TABLES", conf_tables)
    monkeypatch.setattr(summary_mod, "SELECTION_TABLES", fake_tables)
    monkeypatch.setattr(summary_mod, "CONFIRMATION_TABLES", conf_tables)
    monkeypatch.setattr(summary_mod, "REQUIRED_BACKENDS", ("fake",))
    monkeypatch.setattr(summary_mod, "REQUIRED_FOLDS", (0,))
    monkeypatch.setattr(summary_mod, "REQUIRED_CONTEXT_SIZES", (32,))
    monkeypatch.setattr(summary_mod, "IMAGE_TUNED_CONFIRMATION_7", ())
    monkeypatch.setattr(summary_mod, "IMAGE_ALL_CONFIRMATION_12", ())
    monkeypatch.setattr(study_mod, "_check_encoder_caches", lambda **_: None)
    monkeypatch.setattr(_common, "check_backends", lambda *a, **kw: None)
    monkeypatch.setattr(
        _common,
        "model_identity",
        lambda spec, params: ("fake", "fake-v1", "{}"),
    )

    def _fake_load(
        table_name: str, data_home: str | None, *, images: bool = True
    ) -> tuple[pd.DataFrame, np.ndarray[Any, Any], dict[str, str]]:
        del data_home, images
        rng = np.random.default_rng(hash(table_name) & 0xFFFF)
        n_rows = 80
        X = pd.DataFrame(
            {
                "f0": rng.normal(size=n_rows),
                "f1": rng.normal(size=n_rows),
                "txt": pd.Series(
                    [list(rng.normal(size=6)) for _ in range(n_rows)],
                    dtype=object,
                ),
            }
        )
        y = rng.normal(0.0, 0.5, size=n_rows)
        return X, y, {"txt": "text"}

    monkeypatch.setattr(study_mod, "_load_multabench_cached", _fake_load)
    monkeypatch.setattr(
        study_mod,
        "_build_column_encoders",
        lambda mods: {
            k: study_mod._FixedEmbeddingEncoder(width=6) for k in mods
        },
    )
    monkeypatch.setattr(
        _common, "make_model", lambda *a, **kw: _FakeEstimator(score_scale=1.0)
    )
    monkeypatch.setattr(
        _common,
        "score",
        lambda est, X, y: (
            {
                "crps": 1.0 if est[0].noise_floor else 1.2,
                "cde_loss": 0.0,
                "nll": 0.0,
                "rmse": 1.0,
            }
            if hasattr(est, "__getitem__")
            else {"crps": 2.0, "cde_loss": 0.0, "nll": 0.0, "rmse": 2.0}
        ),
    )
    monkeypatch.setattr(_common, "set_gpu_memory_limit", lambda *_: None)
    monkeypatch.setattr(
        _common,
        "setup",
        lambda *a, **kw: {"commit": "fakeabc", "machine": "test"},
    )

    out_csv = tmp_path / "auto.csv"
    study_mod.main(
        [
            "--stage",
            "auto",
            "--out",
            str(out_csv),
            "--models",
            "fake:fake-v1",
            "--folds",
            "0",
            "--context-sizes",
            "32",
            "--max-test",
            "20",
        ]
    )
    frame = summary_mod.read_results_csv(out_csv)
    sel_df = frame.loc[frame["stage"] == "selection"]
    conf_df = frame.loc[frame["stage"] == "confirmation"]
    assert set(sel_df["dataset"].unique()) == set(fake_tables)
    assert set(conf_df["dataset"].unique()) == set(conf_tables)
    # Confirmation runs only default + winning candidate + tabular_only ref.
    assert set(conf_df["arm"].unique()) == {"default", "floor", "tabular_only"}

    # Resume skips every completed row without duplicating.
    n_before = len(frame)
    # Re-running without --resume on an existing stage refuses.
    with pytest.raises(ValueError, match="already contains 'selection' rows"):
        study_mod.main(
            [
                "--stage",
                "selection",
                "--out",
                str(out_csv),
                "--models",
                "fake:fake-v1",
                "--folds",
                "0",
                "--context-sizes",
                "32",
                "--max-test",
                "20",
            ]
        )
    study_mod.main(
        [
            "--stage",
            "selection",
            "--out",
            str(out_csv),
            "--models",
            "fake:fake-v1",
            "--folds",
            "0",
            "--context-sizes",
            "32",
            "--max-test",
            "20",
            "--resume",
        ]
    )
    assert len(summary_mod.read_results_csv(out_csv)) == n_before

    # Mismatched resume config raises.
    with pytest.raises(ValueError, match="refusing to resume"):
        study_mod.main(
            [
                "--stage",
                "selection",
                "--out",
                str(out_csv),
                "--models",
                "fake:fake-v1",
                "--folds",
                "0",
                "--context-sizes",
                "64",
                "--max-test",
                "20",
                "--resume",
            ]
        )

    # Inject one error row and verify --retry-errors reruns only that row.
    raw = pd.read_csv(out_csv, dtype=str, keep_default_na=False)
    raw.loc[0, "error"] = "transient"
    raw.loc[0, "crps"] = ""
    raw.to_csv(out_csv, index=False)
    study_mod.main(
        [
            "--stage",
            "selection",
            "--out",
            str(out_csv),
            "--models",
            "fake:fake-v1",
            "--folds",
            "0",
            "--context-sizes",
            "32",
            "--max-test",
            "20",
            "--resume",
            "--retry-errors",
        ]
    )
    fixed = summary_mod.read_results_csv(out_csv)
    assert len(fixed) == n_before
    assert bool((fixed["error"].str.strip() == "").all())

    # When default beats every candidate, --stage auto stops after selection.
    stop_csv = tmp_path / "auto_stop.csv"
    monkeypatch.setattr(
        _common,
        "score",
        lambda est, X, y: {
            "crps": (
                1.0
                if (
                    hasattr(est, "__getitem__")
                    and est[0].noise_floor is False
                    and est[0].n_columns == 120
                    and est[0].table == "corr"
                    and est[0].reducer == "pca"
                )
                else 1.5
            ),
            "cde_loss": 0.0,
            "nll": 0.0,
            "rmse": 1.0,
        },
    )
    study_mod.main(
        [
            "--stage",
            "auto",
            "--out",
            str(stop_csv),
            "--models",
            "fake:fake-v1",
            "--folds",
            "0",
            "--context-sizes",
            "32",
            "--max-test",
            "20",
        ]
    )
    stop_df = summary_mod.read_results_csv(stop_csv)
    assert set(stop_df["stage"].unique()) == {"selection"}


class _CountingCachedEncoder(lazy.encoders.BaseEncoder):
    """Module-level cached encoder tracking calls to ``_encode``."""

    modality = "text"
    encode_calls = 0

    def __init__(
        self,
        width: int = 6,
        *,
        batch_size: int = 64,
        cache: bool | str = False,
    ) -> None:
        self.width = width
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        return int(self.width)

    def _encode(self, items: Any) -> np.ndarray[Any, Any]:
        type(self).encode_calls += len(items)
        rows = [np.asarray(item, dtype=np.float64).ravel() for item in items]
        return np.stack(rows, axis=0)


def test_preencode_outside_timing_and_arm_rotation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No arm computes embeddings inside its timed block; arm order rotates."""
    fake_tables = ("tbl_a", "tbl_b")
    monkeypatch.setattr(study_mod, "SELECTION_TABLES", fake_tables)
    monkeypatch.setattr(summary_mod, "SELECTION_TABLES", fake_tables)
    monkeypatch.setattr(summary_mod, "REQUIRED_BACKENDS", ("fake",))
    monkeypatch.setattr(summary_mod, "REQUIRED_FOLDS", (0, 1))
    monkeypatch.setattr(summary_mod, "REQUIRED_CONTEXT_SIZES", (32,))
    monkeypatch.setattr(study_mod, "_check_encoder_caches", lambda **_: None)
    monkeypatch.setattr(_common, "check_backends", lambda *a, **kw: None)
    monkeypatch.setattr(
        _common,
        "model_identity",
        lambda spec, params: ("fake", "fake-v1", "{}"),
    )
    monkeypatch.setattr(_common, "set_gpu_memory_limit", lambda *_: None)
    monkeypatch.setattr(
        _common,
        "setup",
        lambda *a, **kw: {"commit": "fakeabc", "machine": "test"},
    )
    monkeypatch.setattr(
        _common, "make_model", lambda *a, **kw: _FakeEstimator(score_scale=1.0)
    )
    monkeypatch.setattr(
        _common,
        "score",
        lambda est, X, y: {
            "crps": 1.0,
            "cde_loss": 0.0,
            "nll": 0.0,
            "rmse": 1.0,
        },
    )

    def _fake_load(
        table_name: str, data_home: str | None, *, images: bool = True
    ) -> tuple[pd.DataFrame, np.ndarray[Any, Any], dict[str, str]]:
        del data_home, images
        rng = np.random.default_rng(hash(table_name) & 0xFFFF)
        n_rows = 60
        X = pd.DataFrame(
            {
                "f0": rng.normal(size=n_rows),
                "f1": rng.normal(size=n_rows),
                "txt": pd.Series(
                    [list(rng.normal(size=6)) for _ in range(n_rows)],
                    dtype=object,
                ),
            }
        )
        y = rng.normal(0.0, 0.5, size=n_rows)
        return X, y, {"txt": "text"}

    cache_dir = str(tmp_path / "emb_cache")
    _CountingCachedEncoder.encode_calls = 0
    monkeypatch.setattr(study_mod, "_load_multabench_cached", _fake_load)
    monkeypatch.setattr(
        study_mod,
        "_build_column_encoders",
        lambda mods: {
            k: _CountingCachedEncoder(width=6, cache=cache_dir) for k in mods
        },
    )

    orig_fit = study_mod._fit_and_score_row
    recorded: list[tuple[str, int]] = []

    def _spy_fit(**kwargs: Any) -> dict[str, Any]:
        before = _CountingCachedEncoder.encode_calls
        out = orig_fit(**kwargs)
        delta = _CountingCachedEncoder.encode_calls - before
        recorded.append((str(kwargs["arm"]), delta))
        return out

    monkeypatch.setattr(study_mod, "_fit_and_score_row", _spy_fit)

    out_csv = tmp_path / "rot.csv"
    study_mod.main(
        [
            "--stage",
            "selection",
            "--out",
            str(out_csv),
            "--models",
            "fake:fake-v1",
            "--folds",
            "0",
            "1",
            "--context-sizes",
            "32",
            "--max-test",
            "16",
        ]
    )
    assert _CountingCachedEncoder.encode_calls > 0
    assert recorded
    assert all(delta == 0 for _, delta in recorded)
    n_arms = len(
        (summary_mod.BASELINE, *summary_mod.CANDIDATES, "tabular_only")
    )
    first_arms = [recorded[i * n_arms][0] for i in range(4)]
    assert first_arms[0] == "default"
    assert first_arms[1] != "default"
    assert len(set(first_arms)) == 4


def test_confirmation_checks_selection_winner_consistency(
    tmp_path: pathlib.Path,
) -> None:
    """Confirmation requires matching winning selection decision."""
    sel_run = _make_manifest(
        stage="selection",
        tables=summary_mod.SELECTION_TABLES,
        arms=(summary_mod.BASELINE, *summary_mod.CANDIDATES),
        run_id="sel-1",
    )
    conf_floor_run = _make_manifest(
        stage="confirmation",
        tables=summary_mod.CONFIRMATION_TABLES,
        arms=(summary_mod.BASELINE, "floor"),
        candidate="floor",
        run_id="conf-1",
    )
    conf_keep_run = _make_manifest(
        stage="confirmation",
        tables=summary_mod.CONFIRMATION_TABLES,
        arms=(summary_mod.BASELINE, "keep"),
        candidate="keep",
        run_id="conf-2",
    )
    sel_floor = _sim_selection_rows(cand_ratios={"floor": 0.95})
    conf_floor = _sim_confirmation_rows(candidate="floor", default_ratio=0.96)
    conf_keep = _sim_confirmation_rows(candidate="keep", default_ratio=0.96)

    # Matching winner adopts cleanly.
    c_ok, m_ok = _write_csv_and_manifest(
        tmp_path,
        pd.concat([sel_floor, conf_floor], ignore_index=True),
        [sel_run, conf_floor_run],
        name="match.csv",
    )
    r_ok = summary_mod.summarize_csv(c_ok, manifest_path=m_ok)
    assert r_ok.confirmation is not None
    assert r_ok.confirmation.decision == "adopt:floor"

    # Non-winner confirmation yields no_conclusion.
    c_mis, m_mis = _write_csv_and_manifest(
        tmp_path,
        pd.concat([sel_floor, conf_keep], ignore_index=True),
        [sel_run, conf_keep_run],
        name="mismatch.csv",
    )
    r_mis = summary_mod.summarize_csv(c_mis, manifest_path=m_mis)
    assert r_mis.confirmation is not None
    assert r_mis.confirmation.decision == "no_conclusion"
    joined = " ".join(r_mis.confirmation.completeness_issues)
    assert "keep" in joined and "floor" in joined

    # Incomplete selection yields no_conclusion.
    sel_incomplete = sel_floor.iloc[1:].copy()
    c_inc, m_inc = _write_csv_and_manifest(
        tmp_path,
        pd.concat([sel_incomplete, conf_floor], ignore_index=True),
        [sel_run, conf_floor_run],
        name="inc_sel.csv",
    )
    r_inc = summary_mod.summarize_csv(c_inc, manifest_path=m_inc)
    assert r_inc.confirmation is not None
    assert r_inc.confirmation.decision == "no_conclusion"
    assert "no decision" in " ".join(r_inc.confirmation.completeness_issues)

    # Selection kept default yields no_conclusion.
    sel_default = _sim_selection_rows(cand_ratios={"floor": 1.01})
    c_def, m_def = _write_csv_and_manifest(
        tmp_path,
        pd.concat([sel_default, conf_floor], ignore_index=True),
        [sel_run, conf_floor_run],
        name="def_sel.csv",
    )
    r_def = summary_mod.summarize_csv(c_def, manifest_path=m_def)
    assert r_def.confirmation is not None
    assert r_def.confirmation.decision == "no_conclusion"
    assert "kept default" in " ".join(r_def.confirmation.completeness_issues)


def test_cli_refuses_confirmation_for_non_winner(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI refuses confirmation unless candidate matches finished selection."""
    fake_tables = ("tbl_a",)
    conf_tables = ("conf_a",)
    monkeypatch.setattr(study_mod, "SELECTION_TABLES", fake_tables)
    monkeypatch.setattr(study_mod, "CONFIRMATION_TABLES", conf_tables)
    monkeypatch.setattr(summary_mod, "SELECTION_TABLES", fake_tables)
    monkeypatch.setattr(summary_mod, "CONFIRMATION_TABLES", conf_tables)
    monkeypatch.setattr(summary_mod, "REQUIRED_BACKENDS", ("fake",))
    monkeypatch.setattr(summary_mod, "REQUIRED_FOLDS", (0,))
    monkeypatch.setattr(summary_mod, "REQUIRED_CONTEXT_SIZES", (32,))
    monkeypatch.setattr(summary_mod, "IMAGE_TUNED_CONFIRMATION_7", ())
    monkeypatch.setattr(summary_mod, "IMAGE_ALL_CONFIRMATION_12", ())
    monkeypatch.setattr(study_mod, "_check_encoder_caches", lambda **_: None)
    monkeypatch.setattr(_common, "check_backends", lambda *a, **kw: None)
    monkeypatch.setattr(
        _common,
        "model_identity",
        lambda spec, params: ("fake", "fake-v1", "{}"),
    )
    monkeypatch.setattr(_common, "set_gpu_memory_limit", lambda *_: None)
    monkeypatch.setattr(
        _common,
        "setup",
        lambda *a, **kw: {"commit": "fakeabc", "machine": "test"},
    )
    monkeypatch.setattr(
        _common, "make_model", lambda *a, **kw: _FakeEstimator(score_scale=1.0)
    )

    def _fake_load(
        table_name: str, data_home: str | None, *, images: bool = True
    ) -> tuple[pd.DataFrame, np.ndarray[Any, Any], dict[str, str]]:
        del table_name, data_home, images
        rng = np.random.default_rng(7)
        n_rows = 60
        X = pd.DataFrame(
            {
                "f0": rng.normal(size=n_rows),
                "txt": pd.Series(
                    [list(rng.normal(size=6)) for _ in range(n_rows)],
                    dtype=object,
                ),
            }
        )
        return X, rng.normal(size=n_rows), {"txt": "text"}

    monkeypatch.setattr(study_mod, "_load_multabench_cached", _fake_load)
    monkeypatch.setattr(
        study_mod,
        "_build_column_encoders",
        lambda mods: {
            k: study_mod._FixedEmbeddingEncoder(width=6) for k in mods
        },
    )
    monkeypatch.setattr(
        _common,
        "score",
        lambda est, X, y: {
            "crps": (
                0.8
                if (
                    hasattr(est, "__getitem__")
                    and est[0].noise_floor is True
                    and est[0].table == "corr"
                    and est[0].n_columns == 120
                )
                else 1.2
            ),
            "cde_loss": 0.0,
            "nll": 0.0,
            "rmse": 1.0,
        },
    )

    out_csv = tmp_path / "sel_win.csv"
    base_args = [
        "--out",
        str(out_csv),
        "--models",
        "fake:fake-v1",
        "--folds",
        "0",
        "--context-sizes",
        "32",
        "--max-test",
        "16",
    ]
    study_mod.main(["--stage", "selection", *base_args])

    with pytest.raises(ValueError, match="winner is 'floor'"):
        study_mod.main(
            ["--stage", "confirmation", "--candidate", "keep", *base_args]
        )

    study_mod.main(
        ["--stage", "confirmation", "--candidate", "floor", *base_args]
    )
    conf_df = summary_mod.read_results_csv(out_csv)
    assert set(conf_df["stage"].unique()) == {"selection", "confirmation"}

    # Selection that keeps default refuses confirmation for any candidate.
    def_csv = tmp_path / "sel_def.csv"
    monkeypatch.setattr(
        _common,
        "score",
        lambda est, X, y: {
            "crps": (
                0.8
                if (
                    hasattr(est, "__getitem__")
                    and est[0].noise_floor is False
                    and est[0].table == "corr"
                    and est[0].n_columns == 120
                    and est[0].reducer == "pca"
                )
                else 1.2
            ),
            "cde_loss": 0.0,
            "nll": 0.0,
            "rmse": 1.0,
        },
    )
    def_args = [
        "--out",
        str(def_csv),
        "--models",
        "fake:fake-v1",
        "--folds",
        "0",
        "--context-sizes",
        "32",
        "--max-test",
        "16",
    ]
    study_mod.main(["--stage", "selection", *def_args])
    with pytest.raises(ValueError, match="no winning candidate"):
        study_mod.main(
            ["--stage", "confirmation", "--candidate", "floor", *def_args]
        )
