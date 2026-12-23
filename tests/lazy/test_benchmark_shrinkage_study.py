# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for the #751 ensemble-weight shrinkage study."""

from __future__ import annotations

import json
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

_BENCH_DIR = str(pathlib.Path(__file__).resolve().parents[2] / "benchmarks")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import _shrinkage_study_summary as summary_mod  # noqa: E402
import shrinkage_study as study  # noqa: E402


def _hist_probs(
    edges: np.ndarray, means: np.ndarray, scale: float
) -> np.ndarray:
    cdf = stats.norm.cdf(edges[None, :], means[:, None], scale)
    return np.diff(cdf, axis=1)


class _CountingRegressor(base.BaseDensityRegressor):
    def __init__(self, offset: float, scale: float, counter: list[int]):
        self.offset = offset
        self.scale = scale
        self.counter = counter

    def _fit(self, X, y):
        del X
        self.counter.append(1)
        arr = np.asarray(y, dtype=float)
        self.native_grid_ = grid_lib.Grid.linear(
            float(arr.min()) - 4.0,
            float(arr.max()) + 4.0,
            64,
            normalization="histogram",
        )

    def _predict_distribution(self, X):
        x0 = X["x0"].to_numpy(dtype=float)
        return distributions.HistogramDistribution(
            self.native_grid_.edges,
            _hist_probs(self.native_grid_.edges, x0 + self.offset, self.scale),
        )

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)

    def _default_grid(self):
        return self.native_grid_


class _CountingClassifier(base.BaseDensityRegressor):
    def __init__(self, sharp: float, counter: list[int]):
        self.sharp = sharp
        self.counter = counter

    def _fit(self, X, y):
        raise NotImplementedError

    def _predict_pdf(self, X, grid):
        raise NotImplementedError

    def _fit_classes(self, X, y):
        del X, y
        self.counter.append(1)

    def _predict_class_proba(self, X):
        z = X["x0"].to_numpy(dtype=float) * self.sharp
        p1 = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        return np.column_stack([1.0 - p1, p1])


def test_dataset_halves_and_eligible_val_sizes():
    halves = study.dataset_halves()
    assert halves == study.dataset_halves()
    ctr = [k for k in halves if k.startswith("ctr23_")]
    tab = [k for k in halves if k.startswith("tabarena_")]
    assert len(ctr) == 35
    assert sum(halves[k] == "selection" for k in ctr) == 17
    assert sum(halves[k] == "confirmation" for k in ctr) == 18
    assert len(tab) == 38
    assert sum(halves[k] == "selection" for k in tab) == 19
    assert sum(halves[k] == "confirmation" for k in tab) == 19
    assert study.eligible_val_sizes(260) == [50]
    assert study.eligible_val_sizes(400) == [50, 200]
    assert study.eligible_val_sizes(1200) == [50, 200, 1000]


def test_save_once_reuse_poison_test_and_rescaling(tmp_path):
    rng = np.random.default_rng(751)
    n_fit, n_val, n_test = 30, 25, 20
    X_all = pd.DataFrame({"x0": rng.normal(size=n_fit + n_val + n_test)})
    y_all = X_all["x0"].to_numpy() + rng.normal(0.0, 0.35, size=len(X_all))
    X_fit, y_fit = X_all.iloc[:n_fit], y_all[:n_fit]
    X_val, y_val = (
        X_all.iloc[n_fit : n_fit + n_val],
        y_all[n_fit : n_fit + n_val],
    )
    X_test, y_test = X_all.iloc[n_fit + n_val :], y_all[n_fit + n_val :]

    calls: list[int] = []
    cache = tmp_path / "reg.npz"
    b1 = study._save_or_load_forecasts(
        cache,
        task="regression",
        X_fit=X_fit,
        y_fit=y_fit,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        member_builder=lambda: [
            ("m0", _CountingRegressor(0.0, 0.4, calls)),
            ("m1", _CountingRegressor(0.9, 1.2, calls)),
        ],
        dry_run=True,
    )
    assert len(calls) == 2
    b2 = study._save_or_load_forecasts(
        cache,
        task="regression",
        X_fit=X_fit,
        y_fit=y_fit,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        member_builder=lambda: (_ for _ in ()).throw(
            AssertionError("must reuse cache")
        ),
        dry_run=True,
    )
    assert len(calls) == 2
    assert b2["member_names"] == b1["member_names"]

    # Poisoning outer test targets must not change any learned weight.
    rows_clean = study.score_saved_forecasts(
        b2,
        dataset="syn",
        suite="ctr23",
        half="selection",
        fold=0,
        member_set="diverse",
        n_val=20,
        n_fit=n_fit,
        pooling="linear",
        seed=751,
        fixed_grid=(0.1, 1.0),
    )
    poison = dict(b2, y_test=y_test + 1e6)
    rows_poison = study.score_saved_forecasts(
        poison,
        dataset="syn",
        suite="ctr23",
        half="selection",
        fold=0,
        member_set="diverse",
        n_val=20,
        n_fit=n_fit,
        pooling="linear",
        seed=751,
        fixed_grid=(0.1, 1.0),
    )
    for rc, rp in zip(rows_clean, rows_poison, strict=True):
        assert rc["weights_json"] == rp["weights_json"]
        assert rc["selected_shrinkage"] == rp["selected_shrinkage"]

    # Affine rescaling of targets/edges preserves regression weights.
    scaled = dict(
        b2,
        y_val=1024.0 * b2["y_val"] + 50.0,
        y_test=1024.0 * b2["y_test"] + 50.0,
        edges=1024.0 * b2["edges"] + 50.0,
    )
    rows_scaled = study.score_saved_forecasts(
        scaled,
        dataset="syn",
        suite="ctr23",
        half="selection",
        fold=0,
        member_set="diverse",
        n_val=20,
        n_fit=n_fit,
        pooling="linear",
        seed=751,
        fixed_grid=(0.1, 1.0),
    )
    for rc, rs in zip(rows_clean, rows_scaled, strict=True):
        np.testing.assert_allclose(
            json.loads(rs["weights_json"]),
            json.loads(rc["weights_json"]),
            rtol=1e-10,
            atol=1e-12,
        )

    # Classification forecast-once reuse.
    clf_calls: list[int] = []
    y_clf = pd.Categorical(
        np.where(X_all["x0"].to_numpy() > 0, "pos", "neg"),
        categories=["neg", "pos"],
    )
    b_clf = study._save_or_load_forecasts(
        tmp_path / "clf.npz",
        task="classification",
        X_fit=X_fit,
        y_fit=y_clf[:n_fit],
        X_val=X_val,
        y_val=y_clf[n_fit : n_fit + n_val],
        X_test=X_test,
        y_test=y_clf[n_fit + n_val :],
        member_builder=lambda: [
            ("c0", _CountingClassifier(2.5, clf_calls)),
            ("c1", _CountingClassifier(0.1, clf_calls)),
        ],
        dry_run=True,
    )
    assert len(clf_calls) == 2
    clf_rows = study.score_saved_forecasts(
        b_clf,
        dataset="syn_clf",
        suite="tabarena",
        half="confirmation",
        fold=0,
        member_set="diverse",
        n_val=20,
        n_fit=n_fit,
        pooling="linear",
        seed=751,
        fixed_grid=(0.1, 1.0),
    )
    assert len(clf_rows) == 5
    assert all(math.isfinite(float(r["score"])) for r in clf_rows)


def test_dry_run_and_smoke(tmp_path):
    assert study.main(["--dry-run"]) == 0
    if not lazy.is_cached("causilo", "v1.0"):
        pytest.skip("causilo:v1.0 not cached")
    assert study._run_smoke(tmp_path / "smoke") == 0


def _synth_table(
    *,
    sel_fixed_mult: float,
    sel_auto_mult: float,
    conf_free_mult: float,
    conf_fixed_mult: float,
    conf_auto_mult: float,
    conf_fixed_50_mult: float | None = None,
) -> tuple[pd.DataFrame, set[tuple[str, int, str, int, str]]]:
    fixed_cands = ("fixed@0.1", "fixed@1")
    all_cands = ("equal", "free", *fixed_cands, "automatic")
    rows: list[dict[str, object]] = []
    expected: set[tuple[str, int, str, int, str]] = set()
    rng = np.random.default_rng(751)
    for half in ("selection", "confirmation"):
        for di in range(10):
            ds = f"{half}_{di}"
            jitter = float(rng.normal(0.0, 0.0005))
            for n_val in (50, 200):
                eq = 1.0
                for cand in all_cands:
                    expected.add((ds, 0, "diverse", n_val, cand))
                    if cand == "equal":
                        mult = 1.0
                    elif half == "selection":
                        mult = (
                            sel_fixed_mult
                            if cand == "fixed@1"
                            else (
                                sel_fixed_mult * 1.03
                                if cand == "fixed@0.1"
                                else (
                                    sel_auto_mult
                                    if cand == "automatic"
                                    else 1.0
                                )
                            )
                        )
                    else:
                        if cand == "free":
                            mult = conf_free_mult
                        elif cand == "fixed@1":
                            mult = (
                                conf_fixed_50_mult
                                if (
                                    n_val == 50
                                    and conf_fixed_50_mult is not None
                                )
                                else conf_fixed_mult
                            )
                        elif cand == "fixed@0.1":
                            mult = conf_fixed_mult * 1.03
                        else:
                            mult = conf_auto_mult
                    sc = max(
                        1e-6,
                        eq
                        * mult
                        * math.exp(jitter if cand != "equal" else 0.0),
                    )
                    rows.append(
                        {
                            "dataset": ds,
                            "suite": "ctr23",
                            "task": "regression",
                            "half": half,
                            "fold": 0,
                            "member_set": "diverse",
                            "n_val": n_val,
                            "n_fit": 300,
                            "n_test": 100,
                            "candidate": cand,
                            "shrinkage": cand,
                            "selected_shrinkage": "1",
                            "score": sc,
                            "equal_score": eq,
                            "log_ratio": math.log(sc / eq),
                            "weights_json": "[0.5, 0.5]",
                            "max_weight": 0.5,
                            "eff_n_members": 2.0,
                            "forecast_seconds": 0.1,
                            "opt_seconds": 0.01,
                            "peak_rss_mb": 100.0,
                            "peak_vram_mb": 0.0,
                            "status": "ok",
                            "error": "",
                        }
                    )
    return pd.DataFrame(rows), expected


def test_summary_rules_and_completeness():
    fixed = ("fixed@0.1", "fixed@1")

    # Missing slot -> undecided.
    df, exp = _synth_table(
        sel_fixed_mult=0.95,
        sel_auto_mult=0.95,
        conf_free_mult=0.98,
        conf_fixed_mult=0.95,
        conf_auto_mult=0.95,
    )
    res_miss = summary_mod.summarize_results(
        df.iloc[:-1], expected_slots=exp, fixed_candidates=fixed, n_boot=200
    )
    assert res_miss["verdict"] == "undecided"
    assert res_miss["n_missing"] == 1

    # Failed row -> undecided.
    df_fail = df.copy()
    df_fail.loc[0, "status"] = "error"
    res_fail = summary_mod.summarize_results(
        df_fail, expected_slots=exp, fixed_candidates=fixed, n_boot=200
    )
    assert res_fail["verdict"] == "undecided"
    assert res_fail["n_failed"] == 1

    # Rule 1 tie-break (< 0.1% favors fixed) + Rule 2a (default_fixed).
    df_tie, exp_tie = _synth_table(
        sel_fixed_mult=0.9505,
        sel_auto_mult=0.9500,
        conf_free_mult=0.98,
        conf_fixed_mult=0.95,
        conf_auto_mult=0.96,
    )
    res_tie = summary_mod.summarize_results(
        df_tie, expected_slots=exp_tie, fixed_candidates=fixed, n_boot=200
    )
    assert res_tie["rule1_winner"] == "fixed@1"
    assert res_tie["verdict"] == "default_fixed"
    assert res_tie["guide_note_equal_unbeaten"] is False

    # Rule 1 automatic wins (> 0.1%) + Rule 2a (default_automatic).
    df_auto, exp_auto = _synth_table(
        sel_fixed_mult=0.96,
        sel_auto_mult=0.94,
        conf_free_mult=0.98,
        conf_fixed_mult=0.97,
        conf_auto_mult=0.94,
    )
    res_auto = summary_mod.summarize_results(
        df_auto, expected_slots=exp_auto, fixed_candidates=fixed, n_boot=200
    )
    assert res_auto["rule1_winner"] == "automatic"
    assert res_auto["verdict"] == "default_automatic"

    # Rule 2b: overall tie with free, >= 0.5% gain at n_val=50 -> default_fixed.
    df_50, exp_50 = _synth_table(
        sel_fixed_mult=0.95,
        sel_auto_mult=0.96,
        conf_free_mult=0.98,
        conf_fixed_mult=0.99,
        conf_auto_mult=0.99,
        conf_fixed_50_mult=0.97,
    )
    res_50 = summary_mod.summarize_results(
        df_50, expected_slots=exp_50, fixed_candidates=fixed, n_boot=200
    )
    assert res_50["verdict"] == "default_fixed"

    # Rule 3: neither 2a nor 2b -> default_free.
    df_free, exp_free = _synth_table(
        sel_fixed_mult=0.95,
        sel_auto_mult=0.96,
        conf_free_mult=0.95,
        conf_fixed_mult=0.97,
        conf_auto_mult=0.97,
    )
    res_free = summary_mod.summarize_results(
        df_free, expected_slots=exp_free, fixed_candidates=fixed, n_boot=200
    )
    assert res_free["verdict"] == "default_free"

    # Rule 4: nothing beats equal on confirmation -> flag set.
    df_eq, exp_eq = _synth_table(
        sel_fixed_mult=0.99,
        sel_auto_mult=0.99,
        conf_free_mult=1.02,
        conf_fixed_mult=1.01,
        conf_auto_mult=1.01,
    )
    res_eq = summary_mod.summarize_results(
        df_eq, expected_slots=exp_eq, fixed_candidates=fixed, n_boot=200
    )
    assert res_eq["guide_note_equal_unbeaten"] is True
    assert "rule4:" in summary_mod.format_report(res_eq)
