# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline unit and runner tests for ``benchmarks/ordinal_unseen.py``."""

from __future__ import annotations

import importlib.util
import math
import pathlib
import sys
import warnings

import fakes
import numpy as np
import pandas as pd
import pytest

import lazy
from lazy import _inputs
from lazy import _warnings

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "benchmarks"
SCRIPT = BENCHMARKS / "ordinal_unseen.py"
SUMMARY_SCRIPT = BENCHMARKS / "_ordinal_unseen_summary.py"


def _load_module(name: str, path: pathlib.Path, monkeypatch):
    """Loads a benchmark script as an isolated module."""
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(name="study")
def _study(monkeypatch):
    """Loads ``benchmarks/ordinal_unseen.py`` and its summary sibling."""
    _load_module("_common", BENCHMARKS / "_common.py", monkeypatch)
    summary_mod = _load_module(
        "_ordinal_unseen_summary", SUMMARY_SCRIPT, monkeypatch
    )
    study_mod = _load_module("ordinal_unseen_benchmark", SCRIPT, monkeypatch)
    return study_mod, summary_mod


def _make_row(
    summary_mod,
    *,
    dataset: str,
    group: str = "regression",
    column: str = "grade",
    held_out_level: str = "L0",
    position_kind: str = "end",
    treatment: str,
    backend: str = "tabpfn",
    version: str = "v3.5",
    params: str = "{}",
    seed: int = 0,
    status: str = "ok",
    crps: float = 1.0,
    cov90: float = 0.90,
    cov95: float = 0.95,
    width90: float = 2.0,
    rmse: float = 1.2,
    known_crps: float = 0.8,
    log_loss: float = 0.5,
    brier: float = 0.2,
    accuracy: float = 0.8,
    ece: float = 0.05,
    n_train: int = 100,
    n_test: int = 20,
    error: str = "",
) -> dict[str, object]:
    """Builds one minimal CSV row for ``_ordinal_unseen_summary.summarize``."""
    return {
        "dataset": dataset,
        "group": group,
        "column": column,
        "held_out_level": held_out_level,
        "position_kind": position_kind,
        "treatment": treatment,
        "backend": backend,
        "version": version,
        "params": params,
        "seed": seed,
        "n_train": n_train,
        "n_test": n_test,
        "status": status,
        "crps": crps,
        "cov90": cov90,
        "cov95": cov95,
        "width90": width90,
        "rmse": rmse,
        "known_crps": known_crps,
        "log_loss": log_loss,
        "brier": brier,
        "accuracy": accuracy,
        "ece": ece,
        "error": error,
    }


def _write_csv(path: pathlib.Path, rows: list[dict[str, object]]) -> None:
    """Writes rows to ``path`` as a CSV."""
    pd.DataFrame(rows).to_csv(path, index=False)


def _toy_specs(
    summary_mod,
    datasets: list[str],
    *,
    end_by_ds: dict[str, tuple[str, ...]] | None = None,
    interior_by_ds: dict[str, tuple[str, ...]] | None = None,
):
    """Builds minimal regression ``OrdinalSpec`` entries for tests."""
    specs = []
    for ds in datasets:
        ends = ("L0",) if end_by_ds is None else end_by_ds.get(ds, ())
        ints = () if interior_by_ds is None else interior_by_ds.get(ds, ())
        specs.append(
            summary_mod.OrdinalSpec(
                dataset=ds,
                group="regression",
                task="regression",
                column="grade",
                levels=tuple(dict.fromkeys([*ends, *ints, "L_extra"])),
                end_levels=ends,
                interior_levels=ints,
            )
        )
    return specs


def _write_study(
    summary_mod,
    path: pathlib.Path,
    rows: list[dict[str, object]],
    *,
    models: list[str] | None = None,
    seeds: list[int] | None = None,
    datasets: list[str],
    groups: list[str] | None = None,
    write_manifest: bool = True,
) -> None:
    """Writes study CSV and an optional matching ``.manifest.json``."""
    _write_csv(path, rows)
    if not write_manifest:
        return
    mpath = summary_mod._common.manifest_path(path)
    manifest = {
        "run": "test",
        "timestamp": "2026-12-22T00:00:00+00:00",
        "commit": "abc1234",
        "dirty": False,
        "comparison_settings": {
            "models": ["tabpfn:v3.5"] if models is None else models,
            "groups": ["regression"] if groups is None else groups,
            "datasets": datasets,
            "seeds": [0] if seeds is None else seeds,
            "params": {},
        },
    }
    summary_mod._common.save_manifest(manifest, mpath)


def _triple_rows(
    summary_mod,
    *,
    dataset: str,
    missing_crps: float = 1.0,
    insert_crps: float = 0.85,
    rank_crps: float = 0.85,
    missing_cov90: float = 0.90,
    insert_cov90: float = 0.90,
    rank_cov90: float = 0.90,
    **kwargs,
) -> list[dict[str, object]]:
    """Builds one matched ``(missing, rank, insert)`` triple."""
    return [
        _make_row(
            summary_mod,
            dataset=dataset,
            treatment="missing",
            crps=missing_crps,
            cov90=missing_cov90,
            **kwargs,
        ),
        _make_row(
            summary_mod,
            dataset=dataset,
            treatment="insert",
            crps=insert_crps,
            cov90=insert_cov90,
            **kwargs,
        ),
        _make_row(
            summary_mod,
            dataset=dataset,
            treatment="rank",
            crps=rank_crps,
            cov90=rank_cov90,
            **kwargs,
        ),
    ]


def test_encode_ordinal_treatment_positions_and_missing_parity(study):
    study_mod, _ = study
    levels = ("L0", "L1", "L2", "L3", "L4")

    # Low end held out (L0 absent).
    X_tr = pd.DataFrame({"g": ["L1", "L2", "L3", "L4"]})
    X_te = pd.DataFrame({"g": ["L0", None, "L2"]})
    tr_r, te_r, info_r = study_mod.encode_ordinal_treatment(
        X_tr, X_te, "g", levels, "rank", held_out_level="L0"
    )
    assert info_r == {
        "n_known_levels": 4,
        "rank_code": 0.0,
        "insert_code": -1.0,
    }
    np.testing.assert_array_equal(tr_r["g"].to_numpy(), [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(
        te_r["g"].to_numpy(), [0.0, np.nan, 2.0], equal_nan=True
    )

    tr_i, te_i, _ = study_mod.encode_ordinal_treatment(
        X_tr, X_te, "g", levels, "insert", held_out_level="L0"
    )
    np.testing.assert_array_equal(tr_i["g"].to_numpy(), [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(
        te_i["g"].to_numpy(), [-1.0, np.nan, 1.0], equal_nan=True
    )

    # High end held out (L4 absent).
    X_tr_hi = pd.DataFrame({"g": ["L0", "L1", "L2", "L3"]})
    X_te_hi = pd.DataFrame({"g": ["L4", None]})
    _, te_hi_i, info_hi = study_mod.encode_ordinal_treatment(
        X_tr_hi, X_te_hi, "g", levels, "insert", held_out_level="L4"
    )
    assert info_hi == {
        "n_known_levels": 4,
        "rank_code": 4.0,
        "insert_code": 4.0,
    }
    np.testing.assert_allclose(
        te_hi_i["g"].to_numpy(), [4.0, np.nan], equal_nan=True
    )

    # Interior held out (L2 absent) and multi-gap interior (L1, L2 absent).
    X_tr_mid = pd.DataFrame({"g": ["L0", "L1", "L3", "L4"]})
    X_te_mid = pd.DataFrame({"g": ["L2", "L3", None]})
    tr_mid_i, te_mid_i, info_mid = study_mod.encode_ordinal_treatment(
        X_tr_mid, X_te_mid, "g", levels, "insert", held_out_level="L2"
    )
    assert info_mid == {
        "n_known_levels": 4,
        "rank_code": 2.0,
        "insert_code": 1.5,
    }
    np.testing.assert_array_equal(
        tr_mid_i["g"].to_numpy(), [0.0, 1.0, 2.0, 3.0]
    )
    np.testing.assert_allclose(
        te_mid_i["g"].to_numpy(), [1.5, 2.0, np.nan], equal_nan=True
    )

    X_tr_gap = pd.DataFrame({"g": ["L0", "L3", "L4"]})
    X_te_gap = pd.DataFrame({"g": ["L1", "L2"]})
    _, te_gap_i, info_gap = study_mod.encode_ordinal_treatment(
        X_tr_gap, X_te_gap, "g", levels, "insert", held_out_level="L2"
    )
    assert info_gap == {
        "n_known_levels": 3,
        "rank_code": 2.0,
        "insert_code": 0.5,
    }
    np.testing.assert_allclose(te_gap_i["g"].to_numpy(), [0.5, 0.5])

    # missing matches lazy._inputs.numeric_frame exactly.
    tr_m, te_m, _ = study_mod.encode_ordinal_treatment(
        X_tr_mid, X_te_mid, "g", levels, "missing", held_out_level="L2"
    )
    mask = np.array([False])
    cats = _inputs.fit_categories(tr_m, mask)
    tr_num = _inputs.numeric_frame(tr_m, True, cats)["g"].to_numpy()
    te_num = _inputs.numeric_frame(te_m, True, cats)["g"].to_numpy()
    np.testing.assert_array_equal(tr_num, tr_mid_i["g"].to_numpy())
    np.testing.assert_allclose(te_num, [np.nan, 2.0, np.nan], equal_nan=True)


def test_missing_vs_insert_parity_and_warnings_on_fake_backend(
    study, monkeypatch
):
    study_mod, _ = study
    fakes.install("tabpfn", monkeypatch)
    X, y = study_mod.make_synthetic_dataset("synthetic_monotonic", n_rows=200)
    spec = next(
        s for s in study_mod.SPECS if s.dataset == "synthetic_monotonic"
    )
    split = study_mod.make_holdout_split(
        X,
        y,
        spec,
        "L2",
        "interior",
        seed=0,
        n_train=100,
        n_test=25,
        n_known_test=30,
        min_held_out=10,
    )
    assert split.status == "ok"
    assert split.X_train is not None and split.X_test is not None
    assert split.X_known is not None

    preds_known = {}
    warned_held = {}
    train_num = {}
    for treatment in ("missing", "insert", "rank"):
        X_tr, X_te, _ = study_mod.encode_ordinal_treatment(
            split.X_train, split.X_test, spec.column, spec.levels, treatment
        )
        _, X_kn, _ = study_mod.encode_ordinal_treatment(
            split.X_train, split.X_known, spec.column, spec.levels, treatment
        )
        mask = np.array([False, False, False, False])
        cats = _inputs.fit_categories(X_tr, mask)
        train_num[treatment] = _inputs.numeric_frame(
            X_tr, True, cats
        ).to_numpy()
        model = lazy.LazyModel(
            "tabpfn", version="v3.5", device="cpu", random_state=0
        ).fit(X_tr, split.y_train)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.predict_distribution(X_te)
        warned_held[treatment] = any(
            issubclass(w.category, _warnings.LazyWarning)
            and "ordered categories absent from context" in str(w.message)
            for w in caught
        )
        preds_known[treatment] = model.predict_distribution(X_kn).median()

    np.testing.assert_array_equal(train_num["missing"], train_num["insert"])
    np.testing.assert_array_equal(preds_known["missing"], preds_known["insert"])
    assert warned_held["missing"] is True
    assert warned_held["insert"] is False
    assert warned_held["rank"] is False


def test_make_holdout_split_invariants(study):
    study_mod, _ = study
    levels = ("a", "b", "c", "d", "e")
    rng = np.random.default_rng(7)
    raw = rng.choice(["a", "b", "c", "d", "e", "nan"], size=200)
    # Force rare interior neighbor to verify seeding preserves it.
    raw[:] = "a"
    raw[:60] = "b"
    raw[60:110] = "c"
    raw[110:150] = "d"
    raw[150:190] = "e"
    raw[190:195] = "nan"
    raw[195] = "b"
    X = pd.DataFrame({"x": rng.normal(size=200), "ord": raw})
    y = rng.normal(size=200)
    spec = study_mod.OrdinalSpec(
        dataset="toy",
        group="regression",
        task="regression",
        column="ord",
        levels=levels,
        end_levels=("a", "e"),
        interior_levels=("c",),
        missing_tokens=("nan",),
    )

    split = study_mod.make_holdout_split(
        X,
        y,
        spec,
        "c",
        "interior",
        seed=0,
        n_train=30,
        n_test=20,
        n_known_test=15,
        min_held_out=10,
    )
    assert split.status == "ok"
    assert split.X_train is not None and split.X_test is not None
    assert split.X_known is not None
    assert "c" not in set(split.X_train["ord"].dropna().tolist())
    assert set(split.X_test["ord"].tolist()) == {"c"}
    assert "c" not in set(split.X_known["ord"].dropna().tolist())
    # Neighboring levels above and below "c" are present in X_train.
    tr_codes = set(split.X_train["ord"].cat.codes.tolist()) - {-1}
    assert min(tr_codes) < 2 < max(tr_codes)
    # missing_tokens were converted to NaN.
    assert "nan" not in set(split.X_train["ord"].dropna().tolist())

    # min_held_out excludes scarce levels.
    excl = study_mod.make_holdout_split(
        X,
        y,
        spec,
        "c",
        "interior",
        seed=0,
        n_train=30,
        n_test=20,
        n_known_test=15,
        min_held_out=500,
    )
    assert excl.status == "excluded"


def test_cli_runner_resume_manifest_and_summarize(study, monkeypatch, tmp_path):
    study_mod, _ = study
    fakes.install("tabpfn", monkeypatch)
    fakes.install("tabicl", monkeypatch)
    monkeypatch.setattr(
        study_mod._common, "check_backends", lambda *a, **kw: None
    )
    out = tmp_path / "ordinal.csv"
    argv = [
        "--out",
        str(out),
        "--groups",
        "synthetic_monotonic",
        "synthetic_ushaped",
        "--models",
        "tabpfn:v3.5",
        "tabicl:v2",
        "--seeds",
        "0",
        "--n-train",
        "60",
        "--n-test",
        "20",
        "--n-known-test",
        "15",
        "--min-held-out",
        "10",
        "--synthetic-n",
        "250",
        "--device",
        "cpu",
    ]
    assert study_mod.main(argv) == 0
    df1 = pd.read_csv(out)
    assert tuple(df1.columns) == study_mod.COLUMNS
    # 2 synthetic datasets * 3 levels * 1 seed * 2 models * 3 treatments = 36
    assert len(df1) == 36
    assert (df1["status"] == "ok").all()
    assert study_mod._common.manifest_path(out).exists()

    # Re-running with identical settings resumes cleanly with zero duplicates.
    assert study_mod.main(argv) == 0
    df2 = pd.read_csv(out)
    assert len(df2) == 36

    # Mismatched settings fail loudly.
    with pytest.raises(ValueError, match="refusing to append"):
        study_mod.main(
            [*argv[:-5], "12", "--synthetic-n", "250", "--device", "cpu"]
        )

    # --summarize prints cleanly.
    assert study_mod.main(["--summarize", str(out)]) == 0


def test_r2_summary_hierarchy_and_all_criteria(study, tmp_path):
    _, summary_mod = study

    # 1. Equal dataset weight (d0 has 10 levels, d1..d4 have 1 level) and
    # independent end vs interior decisions.
    rows: list[dict[str, object]] = []
    for i in range(10):
        rows.extend(
            _triple_rows(
                summary_mod,
                dataset="d0",
                held_out_level=f"L{i}",
                position_kind="end",
                missing_crps=1.0,
                insert_crps=0.80,
                rank_crps=0.80,
            )
        )
    for ds in ("d1", "d2", "d3", "d4"):
        rows.extend(
            _triple_rows(
                summary_mod,
                dataset=ds,
                position_kind="end",
                missing_crps=1.0,
                insert_crps=0.90,
                rank_crps=0.90,
            )
        )
    # Interior slice fails (< 5% gain) independently.
    for ds in ("d0", "d1", "d2", "d3", "d4"):
        rows.extend(
            _triple_rows(
                summary_mod,
                dataset=ds,
                position_kind="interior",
                missing_crps=1.0,
                insert_crps=0.98,
                rank_crps=0.98,
            )
        )
    # Diagnostic groups must never alter the primary decision.
    rows.extend(
        _triple_rows(
            summary_mod,
            dataset="cyc",
            group="cyclic",
            position_kind="end",
            missing_crps=1.0,
            insert_crps=2.5,
            rank_crps=2.5,
        )
    )
    rows.extend(
        _triple_rows(
            summary_mod,
            dataset="cls",
            group="classification",
            position_kind="end",
            log_loss=0.9,
            brier=0.3,
        )
    )
    csv = tmp_path / "hier.csv"
    all_ds = ["d0", "d1", "d2", "d3", "d4"]
    hier_specs = _toy_specs(
        summary_mod,
        all_ds,
        end_by_ds={
            "d0": tuple(f"L{i}" for i in range(10)),
            "d1": ("L0",),
            "d2": ("L0",),
            "d3": ("L0",),
            "d4": ("L0",),
        },
        interior_by_ds={ds: ("L0",) for ds in all_ds},
    )
    _write_study(
        summary_mod,
        csv,
        rows,
        datasets=all_ds,
        groups=["regression", "cyclic", "classification"],
    )
    res = summary_mod.summarize(csv, specs=hier_specs)
    expected_log = (math.log(0.80) + 4.0 * math.log(0.90)) / 5.0
    assert res["primary"]["end"]["candidates"]["insert"]["mean_log_ratio"] == (
        pytest.approx(expected_log, rel=1e-10)
    )
    assert res["primary"]["end"]["decision"] == "adopt_insert"
    assert res["primary"]["interior"]["decision"] == "keep_missing"
    assert res["diagnostics"]["cyclic"]["end"]["n_datasets"] == 1
    assert res["diagnostics"]["classification"]["end"]["n_datasets"] == 1
    text = summary_mod.format_summary(res)
    assert "[DIAGNOSTIC cyclic / end]" in text
    assert "[DIAGNOSTIC classification / end]" in text

    base_specs = _toy_specs(summary_mod, all_ds)

    # 2. < 5% improvement fails.
    rows_small: list[dict[str, object]] = []
    for ds in ("d0", "d1", "d2", "d3", "d4"):
        rows_small.extend(
            _triple_rows(
                summary_mod,
                dataset=ds,
                missing_crps=1.0,
                insert_crps=0.97,
                rank_crps=0.97,
            )
        )
    _write_study(
        summary_mod, tmp_path / "small.csv", rows_small, datasets=all_ds
    )
    assert (
        summary_mod.summarize(tmp_path / "small.csv", specs=base_specs)[
            "primary"
        ]["end"]["decision"]
        == "keep_missing"
    )

    # 3. Bootstrap CI crossing 0 fails.
    mixed_ratios = [0.60, 0.65, 0.70, 1.15, 1.20]
    rows_ci: list[dict[str, object]] = []
    for ds, ratio in zip(
        ("d0", "d1", "d2", "d3", "d4"), mixed_ratios, strict=True
    ):
        rows_ci.extend(
            _triple_rows(
                summary_mod,
                dataset=ds,
                missing_crps=1.0,
                insert_crps=ratio,
                rank_crps=ratio,
            )
        )
    _write_study(summary_mod, tmp_path / "ci.csv", rows_ci, datasets=all_ds)
    res_ci = summary_mod.summarize(tmp_path / "ci.csv", specs=base_specs)
    assert (
        res_ci["primary"]["end"]["candidates"]["insert"]["ci_wholly_improves"]
        is False
    )
    assert res_ci["primary"]["end"]["decision"] == "keep_missing"

    # 4. One backend worse on average fails.
    rows_bk: list[dict[str, object]] = []
    for ds in ("d0", "d1", "d2", "d3", "d4"):
        rows_bk.extend(
            _triple_rows(
                summary_mod,
                dataset=ds,
                backend="tabpfn",
                missing_crps=1.0,
                insert_crps=0.70,
                rank_crps=0.70,
            )
        )
        rows_bk.extend(
            _triple_rows(
                summary_mod,
                dataset=ds,
                backend="tabicl",
                version="v2",
                missing_crps=1.0,
                insert_crps=1.05,
                rank_crps=1.05,
            )
        )
    _write_study(
        summary_mod,
        tmp_path / "bk.csv",
        rows_bk,
        models=["tabpfn:v3.5", "tabicl:v2"],
        datasets=all_ds,
    )
    res_bk = summary_mod.summarize(tmp_path / "bk.csv", specs=base_specs)
    assert (
        res_bk["primary"]["end"]["candidates"]["insert"]["no_backend_worse"]
        is False
    )
    assert res_bk["primary"]["end"]["decision"] == "keep_missing"

    # 5. cov90 > 5 pts further from 0.90 fails.
    rows_cov: list[dict[str, object]] = []
    for ds in ("d0", "d1", "d2", "d3", "d4"):
        rows_cov.extend(
            _triple_rows(
                summary_mod,
                dataset=ds,
                missing_crps=1.0,
                insert_crps=0.80,
                rank_crps=0.80,
                missing_cov90=0.89,
                insert_cov90=0.83,
                rank_cov90=0.88,
            )
        )
    _write_study(summary_mod, tmp_path / "cov.csv", rows_cov, datasets=all_ds)
    res_cov = summary_mod.summarize(tmp_path / "cov.csv", specs=base_specs)
    assert (
        res_cov["primary"]["end"]["candidates"]["insert"]["cov90_ok"] is False
    )
    assert res_cov["primary"]["end"]["candidates"]["rank"]["cov90_ok"] is True
    assert res_cov["primary"]["end"]["decision"] == "adopt_rank"

    # 6. Tie-breaker: rank needs >= 0.02 lower geom_ratio to beat insert.
    rows_tie: list[dict[str, object]] = []
    for ds in ("d0", "d1", "d2", "d3", "d4"):
        rows_tie.extend(
            _triple_rows(
                summary_mod,
                dataset=ds,
                missing_crps=1.0,
                insert_crps=0.85,
                rank_crps=0.835,
            )
        )
    _write_study(summary_mod, tmp_path / "tie.csv", rows_tie, datasets=all_ds)
    assert (
        summary_mod.summarize(tmp_path / "tie.csv", specs=base_specs)[
            "primary"
        ]["end"]["decision"]
        == "adopt_insert"
    )
    rows_rnk: list[dict[str, object]] = []
    for ds in ("d0", "d1", "d2", "d3", "d4"):
        rows_rnk.extend(
            _triple_rows(
                summary_mod,
                dataset=ds,
                missing_crps=1.0,
                insert_crps=0.85,
                rank_crps=0.82,
            )
        )
    _write_study(summary_mod, tmp_path / "rnk.csv", rows_rnk, datasets=all_ds)
    assert (
        summary_mod.summarize(tmp_path / "rnk.csv", specs=base_specs)[
            "primary"
        ]["end"]["decision"]
        == "adopt_rank"
    )

    # 7. < 5 regression datasets -> keep_missing + insufficient_datasets.
    few_ds = ["d0", "d1", "d2", "d3"]
    rows_few: list[dict[str, object]] = []
    for ds in few_ds:
        rows_few.extend(
            _triple_rows(
                summary_mod,
                dataset=ds,
                missing_crps=1.0,
                insert_crps=0.70,
                rank_crps=0.70,
            )
        )
    _write_study(summary_mod, tmp_path / "few.csv", rows_few, datasets=few_ds)
    res_few = summary_mod.summarize(
        tmp_path / "few.csv", specs=_toy_specs(summary_mod, few_ds)
    )
    assert res_few["primary"]["end"]["decision"] == "keep_missing"
    assert res_few["primary"]["end"]["insufficient_datasets"] is True

    # 8. Unpaired / one-sided error -> no_conclusion.
    rows_unp = list(rows_tie)
    rows_unp[-1] = {**rows_unp[-1], "status": "error", "error": "boom"}
    _write_study(summary_mod, tmp_path / "unp.csv", rows_unp, datasets=all_ds)
    res_unp = summary_mod.summarize(tmp_path / "unp.csv", specs=base_specs)
    assert res_unp["primary"]["end"]["decision"] == "no_conclusion"
    assert len(res_unp["unpaired"]) == 1


def test_summary_allows_per_level_counts_and_rejects_within_level_mismatch(
    study, tmp_path
):
    _, summary_mod = study
    all_ds = ["d0", "d1", "d2", "d3", "d4"]
    specs = _toy_specs(
        summary_mod,
        all_ds,
        end_by_ds={
            "d0": ("Fair", "Excellent"),
            "d1": ("L0", "L4"),
            "d2": ("L0",),
            "d3": ("L0",),
            "d4": ("L0",),
        },
    )
    rows: list[dict[str, object]] = []
    # Distinct levels of one dataset have different n_train/n_test counts.
    rows.extend(
        _triple_rows(
            summary_mod,
            dataset="d0",
            held_out_level="Fair",
            n_train=512,
            n_test=35,
            missing_crps=1.0,
            insert_crps=0.80,
            rank_crps=0.80,
        )
    )
    rows.extend(
        _triple_rows(
            summary_mod,
            dataset="d0",
            held_out_level="Excellent",
            n_train=512,
            n_test=107,
            missing_crps=1.0,
            insert_crps=0.80,
            rank_crps=0.80,
        )
    )
    rows.extend(
        _triple_rows(
            summary_mod,
            dataset="d1",
            held_out_level="L0",
            n_train=437,
            n_test=212,
            missing_crps=1.0,
            insert_crps=0.80,
            rank_crps=0.80,
        )
    )
    rows.extend(
        _triple_rows(
            summary_mod,
            dataset="d1",
            held_out_level="L4",
            n_train=512,
            n_test=35,
            missing_crps=1.0,
            insert_crps=0.80,
            rank_crps=0.80,
        )
    )
    for ds in ("d2", "d3", "d4"):
        rows.extend(
            _triple_rows(
                summary_mod,
                dataset=ds,
                missing_crps=1.0,
                insert_crps=0.80,
                rank_crps=0.80,
            )
        )
    ok_csv = tmp_path / "varying_levels.csv"
    _write_study(summary_mod, ok_csv, rows, datasets=all_ds)
    res = summary_mod.summarize(ok_csv, specs=specs)
    assert res["primary"]["end"]["decision"] == "adopt_insert"

    # Differing counts between treatments of the same level still raise.
    bad_rows = [dict(r) for r in rows]
    bad_rows[1]["n_test"] = 36
    bad_csv = tmp_path / "bad_within_level.csv"
    _write_study(summary_mod, bad_csv, bad_rows, datasets=all_ds)
    with pytest.raises(ValueError, match="mixes n_train/n_test"):
        summary_mod.summarize(bad_csv, specs=specs)


def test_summary_blocks_on_all_failed_absent_backends_and_absent_seeds(
    study, tmp_path
):
    _, summary_mod = study
    all_ds = ["d0", "d1", "d2", "d3", "d4"]
    models = [
        "tabpfn:v3.5",
        "tabicl:v2",
        "tabfm:v1.0",
        "limix:v2",
        "kumo:v1-large",
        "causilo:v1.5",
    ]
    seeds = [0, 1, 2]
    specs = _toy_specs(summary_mod, all_ds)

    full_rows: list[dict[str, object]] = []
    for ds in all_ds:
        for mspec in models:
            bk, ver = mspec.split(":")
            for seed in seeds:
                full_rows.extend(
                    _triple_rows(
                        summary_mod,
                        dataset=ds,
                        backend=bk,
                        version=ver,
                        seed=seed,
                        missing_crps=1.0,
                        insert_crps=0.80,
                        rank_crps=0.80,
                    )
                )

    full_csv = tmp_path / "full.csv"
    _write_study(
        summary_mod,
        full_csv,
        full_rows,
        models=models,
        seeds=seeds,
        datasets=all_ds,
    )
    res_full = summary_mod.summarize(full_csv, specs=specs)
    assert res_full["primary"]["end"]["decision"] == "adopt_insert"
    assert res_full["primary"]["end"]["all_failed_count"] == 0
    assert res_full["primary"]["end"]["missing_count"] == 0

    # 1. LimiX and TabFM fail in all three treatments -> no_conclusion.
    failed_rows = [
        {**r, "status": "error", "error": "oom"}
        if r["backend"] in ("limix", "tabfm")
        else r
        for r in full_rows
    ]
    failed_csv = tmp_path / "all_failed.csv"
    _write_study(
        summary_mod,
        failed_csv,
        failed_rows,
        models=models,
        seeds=seeds,
        datasets=all_ds,
    )
    res_failed = summary_mod.summarize(failed_csv, specs=specs)
    assert res_failed["primary"]["end"]["decision"] == "no_conclusion"
    assert res_failed["primary"]["end"]["all_failed_count"] == 30

    # 2. Four of the six backends absent -> no_conclusion.
    two_bk_rows = [r for r in full_rows if r["backend"] in ("tabpfn", "tabicl")]
    two_bk_csv = tmp_path / "missing_backends.csv"
    _write_study(
        summary_mod,
        two_bk_csv,
        two_bk_rows,
        models=models,
        seeds=seeds,
        datasets=all_ds,
    )
    res_bk = summary_mod.summarize(two_bk_csv, specs=specs)
    assert res_bk["primary"]["end"]["decision"] == "no_conclusion"
    assert res_bk["primary"]["end"]["missing_count"] == 60

    # 3. Only seed 0 present -> no_conclusion.
    seed0_rows = [r for r in full_rows if r["seed"] == 0]
    seed0_csv = tmp_path / "missing_seeds.csv"
    _write_study(
        summary_mod,
        seed0_csv,
        seed0_rows,
        models=models,
        seeds=seeds,
        datasets=all_ds,
    )
    res_seed = summary_mod.summarize(seed0_csv, specs=specs)
    assert res_seed["primary"]["end"]["decision"] == "no_conclusion"
    assert res_seed["primary"]["end"]["missing_count"] == 60


def test_summary_allows_excluded_slots_and_withholds_decision_without_manifest(
    study, tmp_path
):
    _, summary_mod = study
    all_ds = ["d0", "d1", "d2", "d3", "d4"]
    specs = _toy_specs(
        summary_mod,
        all_ds,
        end_by_ds={
            "d0": ("L0", "L_excl"),
            "d1": ("L0",),
            "d2": ("L0",),
            "d3": ("L0",),
            "d4": ("L0",),
        },
    )
    rows: list[dict[str, object]] = []
    for ds in all_ds:
        rows.extend(
            _triple_rows(
                summary_mod,
                dataset=ds,
                missing_crps=1.0,
                insert_crps=0.80,
                rank_crps=0.80,
            )
        )
    rows.extend(
        _triple_rows(
            summary_mod,
            dataset="d0",
            held_out_level="L_excl",
            status="excluded",
            error="too few rows",
            missing_crps=math.nan,
            insert_crps=math.nan,
            rank_crps=math.nan,
        )
    )

    with_manifest = tmp_path / "with_manifest.csv"
    _write_study(summary_mod, with_manifest, rows, datasets=all_ds)
    res_ok = summary_mod.summarize(with_manifest, specs=specs)
    assert res_ok["primary"]["end"]["decision"] == "adopt_insert"
    assert res_ok["primary"]["end"]["excluded_count"] == 1
    assert "excluded=1" in summary_mod.format_summary(res_ok)

    no_manifest = tmp_path / "no_manifest.csv"
    _write_study(
        summary_mod, no_manifest, rows, datasets=all_ds, write_manifest=False
    )
    res_no = summary_mod.summarize(no_manifest, specs=specs)
    assert res_no["has_manifest"] is False
    assert res_no["primary"]["end"]["decision"] is None
    assert res_no["primary"]["end"]["candidates"]["insert"][
        "mean_log_ratio"
    ] == pytest.approx(math.log(0.80), rel=1e-10)
    text_no = summary_mod.format_summary(res_no)
    assert "decision=none (no manifest)" in text_no
    assert "excluded=1" in text_no
