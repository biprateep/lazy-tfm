# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for the #797 coordinated vs independent bagging study."""

from __future__ import annotations

import math
import pathlib
import sys

import fakes
import numpy as np
import pandas as pd
import pytest

import lazy
from lazy.models import _members

_BENCH_DIR = str(pathlib.Path(__file__).resolve().parents[2] / "benchmarks")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import _bagging_study_summary as summary_mod  # noqa: E402
import _common  # noqa: E402
import bagging_study as study  # noqa: E402


def test_discover_25_unique_and_cap_split():
    large = study.discover_large_datasets()
    assert len(large) == 25
    for dup in (
        "tabarena_diamonds",
        "tabarena_houses",
        "tabarena_physiochemical_protein",
        "tabarena_superconductivity",
    ):
        assert dup not in large
    assert "tabarena_food_delivery_time" in large
    assert len(set(large)) == 25

    rng = np.random.default_rng(797)
    X = pd.DataFrame({"a": rng.normal(size=100)})
    y_reg = rng.normal(size=100)
    Xc, yc = study._cap_split(X, y_reg, max_rows=30, task="regression", seed=1)
    Xc2, yc2 = study._cap_split(
        X, y_reg, max_rows=30, task="regression", seed=1
    )
    assert len(Xc) == 30 and len(yc) == 30
    pd.testing.assert_frame_equal(Xc, Xc2)
    np.testing.assert_array_equal(yc, yc2)

    y_clf = np.array(["a"] * 70 + ["b"] * 25 + ["c"] * 5)
    Xcc, ycc = study._cap_split(
        X, y_clf, max_rows=30, task="classification", seed=2
    )
    assert len(Xcc) == 30
    assert set(ycc.tolist()) == {"a", "b", "c"}


def test_draw_coordinated_bags_regression_and_stratified_oracles():
    for n_members, bag_rows, n_rows in (
        (4, 6, 20),  # gcd(4, 20) > 1, m*b > n
        (8, 5, 100),  # m*b < n
        (4, 25, 100),  # m*b == n
        (6, 20, 50),  # m*b > n
        (3, 40, 30),  # bag_rows >= n_rows
    ):
        b1 = study.draw_coordinated_bags(n_members, bag_rows, n_rows, seed=7)
        b2 = study.draw_coordinated_bags(n_members, bag_rows, n_rows, seed=7)
        assert len(b1) == n_members
        for a, b in zip(b1, b2, strict=True):
            np.testing.assert_array_equal(a, b)
            assert len(np.unique(a)) == len(a)
        stats_d = study.bag_coverage_stats(b1, n_rows)
        assert stats_d["count_spread"] <= 1
        if n_members * min(bag_rows, n_rows) >= n_rows:
            assert stats_d["uncovered_rows"] == 0

    rng = np.random.default_rng(797)
    strata = np.array([0] * 70 + [1] * 25 + [2] * 5, dtype=np.int64)
    rng.shuffle(strata)
    bags = study.draw_coordinated_bags(
        n_members=8, bag_rows=20, n_rows=len(strata), seed=3, strata=strata
    )
    ref_counts = _members.stratum_counts(
        np.array([70, 25, 5], dtype=np.int64), 20, np.random.default_rng(3)
    )
    for bag in bags:
        assert len(bag) == 20
        assert len(np.unique(bag)) == 20
        cls_counts = np.bincount(strata[bag], minlength=3)
        np.testing.assert_array_equal(cls_counts, ref_counts)
    for k in range(3):
        rows_k = np.flatnonzero(strata == k)
        occ = np.zeros(len(rows_k), dtype=np.int64)
        pos_map = {int(r): i for i, r in enumerate(rows_k)}
        for bag in bags:
            for r in bag:
                if int(r) in pos_map:
                    occ[pos_map[int(r)]] += 1
        assert int(occ.max() - occ.min()) <= 1


def test_patch_draw_bags_restores_and_drives_real_lazy_model(monkeypatch):
    orig = _members.draw_bags
    with study._patch_draw_bags("coordinated"):
        assert _members.draw_bags is study.draw_coordinated_bags
    assert _members.draw_bags is orig

    with pytest.raises(RuntimeError, match="boom"):
        with study._patch_draw_bags("coordinated"):
            assert _members.draw_bags is study.draw_coordinated_bags
            raise RuntimeError("boom")
    assert _members.draw_bags is orig

    fakes.install("tabicl", monkeypatch)
    rng = np.random.default_rng(797)
    X_tr = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    y_tr = (
        1.5 * X_tr["a"].to_numpy()
        - 0.5 * X_tr["b"].to_numpy()
        + rng.normal(0.0, 0.2, size=60)
    )
    X_te = pd.DataFrame(rng.normal(size=(20, 3)), columns=["a", "b", "c"])
    y_te = 1.5 * X_te["a"].to_numpy() - 0.5 * X_te["b"].to_numpy()

    row_coord = study.run_policy_slot(
        dataset="syn_reg",
        suite="ctr23",
        task="regression",
        fold=0,
        model="tabicl",
        bag_fraction=0.5,
        seed=0,
        policy="coordinated",
        n_members=4,
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        make_model=lambda m, nm, bf, s: lazy.LazyModel(
            m,
            n_estimators=nm,
            bag_size=bf,
            random_state=s,
            device="cpu",
            progress=False,
        ),
        dry_run=True,
    )
    assert _members.draw_bags is orig
    assert row_coord["count_spread"] <= 1
    assert row_coord["uncovered_rows"] == 0
    assert math.isfinite(float(row_coord["score"]))

    # Match direct LazyModel.score sign convention (-est.score).
    with study._patch_draw_bags("coordinated"):
        direct = lazy.LazyModel(
            "tabicl",
            n_estimators=4,
            bag_size=0.5,
            random_state=0,
            device="cpu",
            progress=False,
        ).fit(X_tr, y_tr)
    assert math.isclose(
        float(row_coord["score"]),
        -float(direct.score(X_te, y_te)),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    row_indep = study.run_policy_slot(
        dataset="syn_reg",
        suite="ctr23",
        task="regression",
        fold=0,
        model="tabicl",
        bag_fraction=0.5,
        seed=0,
        policy="independent",
        n_members=4,
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        make_model=lambda m, nm, bf, s: lazy.LazyModel(
            m,
            n_estimators=nm,
            bag_size=bf,
            random_state=s,
            device="cpu",
            progress=False,
        ),
        dry_run=True,
    )
    assert math.isfinite(float(row_indep["score"]))
    assert row_indep["count_spread"] >= 2


def test_common_helpers_and_load_done_retry(tmp_path):
    tr = pd.DataFrame(
        {
            "num": [1.0, 2.0],
            "txt": ["a", "b"],
            "dt_str": ["2020-01-01", "2020-01-02"],
        }
    )
    te = pd.DataFrame(
        {"num": [3.0], "txt": ["unseen"], "dt_str": ["2020-01-03"]}
    )
    tr_o, te_o = _common.encode_text_columns(tr, te)
    assert isinstance(tr_o["txt"].dtype, pd.CategoricalDtype)
    assert pd.isna(te_o["txt"].iloc[0])
    assert pd.api.types.is_float_dtype(tr_o["dt_str"].dtype)
    assert _common.is_oom_error(MemoryError("oom"))
    assert _common.is_oom_error("CUDA out of memory")
    assert not _common.is_oom_error("shape mismatch")

    csv_path = tmp_path / "bag.csv"
    base_row = {
        "dataset": "ds",
        "suite": "ctr23",
        "task": "regression",
        "fold": 0,
        "model": "tabpfn",
        "bag_fraction": 0.1000000001,
        "bag_rows": 1000,
        "n_train": 10000,
        "n_test": 500,
        "n_members": 8,
        "seed": 0,
        "score": 1.0,
        "uncovered_rows": 0,
        "covered_fraction": 1.0,
        "min_count": 1,
        "max_count": 1,
        "count_spread": 0,
        "fit_seconds": 0.1,
        "score_seconds": 0.05,
        "peak_rss_mib": 10.0,
        "peak_gpu_mib": float("nan"),
        "error": "",
    }
    rows = [
        {
            **base_row,
            "policy": "independent",
            "status": "error",
            "error": "net",
        },
        {
            **base_row,
            "policy": "coordinated",
            "status": "error",
            "error": "net",
        },
        {**base_row, "policy": "coordinated", "status": "ok"},
    ]
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    done = study._load_done(csv_path)
    assert ("ds", 0, "tabpfn", 0.1, 0, "independent") not in done
    assert ("ds", 0, "tabpfn", 0.1, 0, "coordinated") in done


def test_dry_run_and_smoke():
    assert study.main(["--dry-run"]) == 0
    if not lazy.is_cached("tabicl", "v2"):
        pytest.skip("tabicl:v2 not cached")
    assert study._run_smoke() == 0


def _synth_bag_table(
    effects: dict[float, list[float]],
) -> tuple[pd.DataFrame, set[tuple[str, int, str, float, int, str]]]:
    rows: list[dict[str, object]] = []
    expected: set[tuple[str, int, str, float, int, str]] = set()
    for bf, lrs in effects.items():
        for di, lr in enumerate(lrs):
            ds = f"ds_{di}"
            for pol, sc in (
                ("independent", 1.0),
                ("coordinated", math.exp(lr)),
            ):
                expected.add((ds, 0, "tabpfn", bf, 0, pol))
                rows.append(
                    {
                        "dataset": ds,
                        "suite": "ctr23",
                        "task": "regression",
                        "fold": 0,
                        "model": "tabpfn",
                        "bag_fraction": bf,
                        "bag_rows": 1000,
                        "n_train": 10000,
                        "n_test": 1000,
                        "n_members": 8,
                        "seed": 0,
                        "policy": pol,
                        "score": sc,
                        "uncovered_rows": 0 if pol == "coordinated" else 100,
                        "covered_fraction": 1.0
                        if pol == "coordinated"
                        else 0.99,
                        "min_count": 1 if pol == "coordinated" else 0,
                        "max_count": 2 if pol == "coordinated" else 4,
                        "count_spread": 1 if pol == "coordinated" else 4,
                        "fit_seconds": 0.1,
                        "score_seconds": 0.05,
                        "peak_rss_mib": 100.0,
                        "peak_gpu_mib": float("nan"),
                        "status": "ok",
                        "error": "",
                    }
                )
    return pd.DataFrame(rows), expected


def test_summary_bonferroni_rules_and_oom_exclusion():
    df_win, exp_win = _synth_bag_table(
        {
            0.05: [-0.012] * 12,
            0.10: [-0.002] * 12,
            0.25: [0.001] * 12,
        }
    )
    # Missing & non-OOM failed -> undecided.
    assert (
        summary_mod.summarize_results(
            df_win.iloc[:-1], expected_slots=exp_win, n_boot=200
        )["verdict"]
        == "undecided"
    )
    df_fail = df_win.copy()
    df_fail.loc[0, "status"] = "error"
    assert (
        summary_mod.summarize_results(
            df_fail, expected_slots=exp_win, n_boot=200
        )["verdict"]
        == "undecided"
    )
    # Retry superseding error row -> build_option.
    df_retried = pd.concat([df_fail, df_win.iloc[[0]]], ignore_index=True)
    assert (
        summary_mod.summarize_results(
            df_retried, expected_slots=exp_win, n_boot=200
        )["verdict"]
        == "build_option"
    )

    # OOM on one policy excludes both policies for that pair and lists it.
    df_oom = df_win.copy()
    df_oom.loc[1, "status"] = "oom"
    df_oom.loc[1, "error"] = "CUDA out of memory"
    res_oom = summary_mod.summarize_results(
        df_oom, expected_slots=exp_win, n_boot=200
    )
    assert res_oom["verdict"] == "build_option"
    assert res_oom["n_oom_excluded_cases"] == 1
    assert res_oom["n_oom_excluded_slots"] == 2
    assert "oom_excluded_cases (1):" in summary_mod.format_report(res_oom)

    # Gain < 0.5% -> no_change.
    df_small, exp_small = _synth_bag_table(
        {0.05: [-0.003] * 12, 0.10: [-0.001] * 12, 0.25: [0.0] * 12}
    )
    assert (
        summary_mod.summarize_results(
            df_small, expected_slots=exp_small, n_boot=200
        )["verdict"]
        == "no_change"
    )

    # Regression > 0.5% at another bag fraction blocks build_option.
    df_reg, exp_reg = _synth_bag_table(
        {0.05: [-0.015] * 12, 0.10: [0.0] * 12, 0.25: [0.010] * 12}
    )
    assert (
        summary_mod.summarize_results(
            df_reg, expected_slots=exp_reg, n_boot=200
        )["verdict"]
        == "no_change"
    )

    # Uncorrected 95% CI < 0 but 3-size Bonferroni CI crosses 0 -> no_change.
    found = None
    arr = np.array(
        [
            -0.015,
            -0.015,
            -0.012,
            -0.010,
            -0.009,
            -0.008,
            -0.007,
            -0.006,
            -0.005,
            -0.004,
            0.002,
            0.012,
        ]
    )
    for pos in np.linspace(0.004, 0.030, 53):
        cand = arr.copy()
        cand[-1] = float(pos)
        df_b, exp_b = _synth_bag_table(
            {0.05: cand.tolist(), 0.10: [0.0] * 12, 0.25: [0.0] * 12}
        )
        res_b = summary_mod.summarize_results(
            df_b, expected_slots=exp_b, n_boot=400, seed=797
        )
        st = res_b["by_bag_fraction"]["0.05"]
        if (
            st["rel_gain"] >= 0.005
            and st["uncorr_ci_hi"] < 0.0
            and st["bonf_ci_hi"] >= 0.0
        ):
            found = res_b
            break
    assert found is not None
    assert found["verdict"] == "no_change"


def test_summary_rejects_invalid_ok_scores_and_under_80pct_oom_coverage():
    df_win, exp_win = _synth_bag_table(
        {0.05: [-0.012] * 12, 0.10: [-0.002] * 12, 0.25: [0.001] * 12}
    )
    # S1: status="ok" with NaN or non-positive score -> undecided, naming row.
    for bad_val in (float("nan"), 0.0, -0.5):
        df_bad = df_win.copy()
        df_bad.loc[0, "score"] = bad_val
        res_bad = summary_mod.summarize_results(
            df_bad, expected_slots=exp_win, n_boot=200
        )
        assert res_bad["verdict"] == "undecided"
        assert str(df_bad.loc[0, "dataset"]) in res_bad["reason"]
        assert res_bad["invalid_score_rows"]

    # S4: 3/12 tables OOM at bag_fraction=0.05 -> 9/12 (75%) -> undecided.
    df_oom3 = df_win.copy()
    bad_ds = sorted(df_oom3["dataset"].unique())[:3]
    mask3 = (df_oom3["dataset"].isin(bad_ds)) & (
        df_oom3["bag_fraction"] == 0.05
    )
    df_oom3.loc[mask3, ["status", "score", "error"]] = [
        "oom",
        float("nan"),
        "CUDA out of memory",
    ]
    res_oom3 = summary_mod.summarize_results(
        df_oom3, expected_slots=exp_win, n_boot=200
    )
    assert res_oom3["verdict"] == "undecided"
    assert "9/12" in res_oom3["reason"]

    # 2/12 tables OOM at bag_fraction=0.05 -> 10/12 (83.3%) -> build_option.
    df_oom2 = df_win.copy()
    mask2 = (df_oom2["dataset"].isin(bad_ds[:2])) & (
        df_oom2["bag_fraction"] == 0.05
    )
    df_oom2.loc[mask2, ["status", "score", "error"]] = [
        "oom",
        float("nan"),
        "CUDA out of memory",
    ]
    res_oom2 = summary_mod.summarize_results(
        df_oom2, expected_slots=exp_win, n_boot=200
    )
    assert res_oom2["verdict"] == "build_option"
