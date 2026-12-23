# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for the #797 coordinated vs independent bagging study."""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import lazy
from lazy import base
from lazy import distributions
from lazy import grid as grid_lib
from lazy.models import _members

_BENCH_DIR = str(pathlib.Path(__file__).resolve().parents[2] / "benchmarks")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import _bagging_study_summary as summary_mod  # noqa: E402
import bagging_study as study  # noqa: E402


def test_draw_coordinated_bags_regression_oracles():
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


def test_draw_coordinated_bags_stratified_classification():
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


class _StubReg(base.BaseDensityRegressor):
    def __init__(
        self, random_state: int, seen_seeds: list[int], calls: list[int]
    ):
        self.random_state = random_state
        self.seen_seeds = seen_seeds
        self.calls = calls

    def _fit(self, X, y):
        del X
        self.seen_seeds.append(self.random_state)
        self.calls.append(1)
        self.mu_ = float(np.mean(y))
        self.native_grid_ = grid_lib.Grid.linear(
            -4.0, 4.0, 40, normalization="histogram"
        )

    def _predict_distribution(self, X):
        means = np.full(len(X), self.mu_, dtype=float)
        cdf = stats.norm.cdf(
            self.native_grid_.edges[None, :], means[:, None], 0.8
        )
        return distributions.HistogramDistribution(
            self.native_grid_.edges, np.diff(cdf, axis=1)
        )

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)

    def _default_grid(self):
        return self.native_grid_


class _StubClf(base.BaseDensityRegressor):
    def __init__(self, random_state: int, calls: list[int]):
        self.random_state = random_state
        self.calls = calls

    def _fit(self, X, y):
        raise NotImplementedError

    def _predict_pdf(self, X, grid):
        raise NotImplementedError

    def _fit_classes(self, X, y):
        del X
        self.calls.append(1)
        self.p1_ = float(np.mean(y == 1))

    def _predict_class_proba(self, X):
        p = np.full(len(X), np.clip(self.p1_, 0.05, 0.95), dtype=float)
        return np.column_stack([1.0 - p, p])


def test_saved_member_forecast_reuse_and_matching_seeds(tmp_path):
    rng = np.random.default_rng(797)
    X_tr = pd.DataFrame({"x0": rng.normal(size=40)})
    y_tr = rng.normal(size=40)
    X_te = pd.DataFrame({"x0": rng.normal(size=15)})
    y_te = rng.normal(size=15)
    edges = np.linspace(-4.0, 4.0, 41)

    seeds_by_pol: dict[str, list[int]] = {}
    calls: list[int] = []
    for pol in study.POLICIES:
        seen: list[int] = []
        row = study.run_policy_slot(
            forecast_dir=tmp_path,
            dataset="syn_reg",
            suite="ctr23",
            task="regression",
            fold=0,
            model="tabpfn",
            bag_fraction=0.25,
            seed=5,
            policy=pol,
            n_members=4,
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_te,
            y_test=y_te,
            edges=edges,
            classes=[],
            make_member=lambda ms, s=seen: _StubReg(ms, s, calls),
            dry_run=True,
        )
        seeds_by_pol[pol] = seen
        assert math.isfinite(float(row["score"]))
    assert seeds_by_pol["independent"] == seeds_by_pol["coordinated"]
    assert len(calls) == 8

    # Second run must reuse cached member .npz files without re-calling fit.
    row_cached = study.run_policy_slot(
        forecast_dir=tmp_path,
        dataset="syn_reg",
        suite="ctr23",
        task="regression",
        fold=0,
        model="tabpfn",
        bag_fraction=0.25,
        seed=5,
        policy="coordinated",
        n_members=4,
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        edges=edges,
        classes=[],
        make_member=lambda ms: (_ for _ in ()).throw(
            AssertionError("must reuse member cache")
        ),
        dry_run=True,
    )
    assert len(calls) == 8
    assert row_cached["count_spread"] <= 1

    # Classification slot.
    clf_calls: list[int] = []
    y_c = pd.Categorical(rng.choice(["a", "b"], size=55), categories=["a", "b"])
    row_c = study.run_policy_slot(
        forecast_dir=tmp_path / "clf",
        dataset="syn_clf",
        suite="tabarena",
        task="classification",
        fold=0,
        model="tabicl",
        bag_fraction=0.25,
        seed=0,
        policy="coordinated",
        n_members=4,
        X_train=X_tr,
        y_train=y_c[:40],
        X_test=X_te,
        y_test=y_c[40:],
        edges=np.array([], dtype=np.float64),
        classes=["a", "b"],
        make_member=lambda ms: _StubClf(ms, clf_calls),
        dry_run=True,
    )
    assert len(clf_calls) == 4
    assert math.isfinite(float(row_c["score"]))


def test_dry_run_and_smoke(tmp_path):
    assert study.main(["--dry-run"]) == 0
    if not lazy.is_cached("tabicl", "v2"):
        pytest.skip("tabicl:v2 not cached")
    assert study._run_smoke(tmp_path / "smoke") == 0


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
                        "canonical_dataset": ds,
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
                        "member_mean_score": sc,
                        "uncovered_rows": 0 if pol == "coordinated" else 100,
                        "covered_fraction": 1.0
                        if pol == "coordinated"
                        else 0.99,
                        "min_count": 1 if pol == "coordinated" else 0,
                        "max_count": 2 if pol == "coordinated" else 4,
                        "count_spread": 1 if pol == "coordinated" else 4,
                        "forecast_seconds": 0.1,
                        "peak_rss_mb": 100.0,
                        "peak_vram_mb": 0.0,
                        "status": "ok",
                        "error": "",
                    }
                )
    return pd.DataFrame(rows), expected


def test_summary_bonferroni_rules_and_completeness():
    # Missing & failed -> undecided.
    df_win, exp_win = _synth_bag_table(
        {
            0.05: [-0.012] * 12,
            0.10: [-0.002] * 12,
            0.25: [0.001] * 12,
        }
    )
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

    # Clear >= 0.5% win with Bonferroni CI < 0, no regression -> build_option.
    res_win = summary_mod.summarize_results(
        df_win, expected_slots=exp_win, n_boot=200
    )
    assert res_win["verdict"] == "build_option"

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
    # Search deterministic 12-element sample meeting that exact gap.
    found = None
    for seed in range(50):
        rng = np.random.default_rng(seed)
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
        _ = rng
        # Try scaling positive outlier until uncorr_hi < 0 <= bonf_hi.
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
        if found is not None:
            break
    assert found is not None
    assert found["verdict"] == "no_change"
