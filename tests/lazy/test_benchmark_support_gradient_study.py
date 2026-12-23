# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for the #569 support-gradient study."""

from __future__ import annotations

import math
import pathlib
import sys
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import torch

import lazy
from lazy import grid as grid_lib
from lazy.models import _differentiable as differentiable

_BENCH_DIR = str(pathlib.Path(__file__).resolve().parents[2] / "benchmarks")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import _support_gradient_summary as summary_mod  # noqa: E402
import support_gradient_study as study  # noqa: E402


class _LinearSupportModel(lazy.base.BaseDensityRegressor):
    """Differentiable stand-in depending smoothly on both query and support."""

    native_output: ClassVar[str] = "density"

    def _fit(self, X, y):
        del X
        arr = np.asarray(y, dtype=np.float64)
        self.native_grid_ = grid_lib.Grid.linear(
            float(arr.min()) - 2.0,
            float(arr.max()) + 2.0,
            8,
            normalization="histogram",
        )

    def _predict_pdf(self, X, grid):
        arr = np.asarray(X, dtype=np.float64)
        loc = 0.5 * arr.mean(axis=1)
        centers = 0.5 * (grid.edges[:-1] + grid.edges[1:])
        logits = -0.5 * (centers[None, :] - loc[:, None]) ** 2
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=1, keepdims=True)
        return probs / np.diff(grid.edges)[None, :]

    def _default_grid(self):
        return self.native_grid_

    def _differentiable_density(
        self, query, context, y_context, *, context_moves=False, members=None
    ):
        del y_context, context_moves, members
        loc = 0.5 * query.mean(dim=1) + 0.9 * context.mean(dim=0).mean()
        edges = torch.tensor(self.native_grid_.edges, dtype=torch.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])
        logits = -0.5 * (centers[None, :] - loc[:, None]) ** 2
        return differentiable.TorchHistogram(
            self.native_grid_.edges, torch.log_softmax(logits, dim=1)
        )


def test_with_support_gradient_matches_finite_diff_and_restores():
    rng = np.random.default_rng(569)
    X = pd.DataFrame(
        {"t": [f"doc {i}" for i in range(40)], "num": rng.normal(size=40)}
    )
    y = rng.normal(size=40)
    cols = {"t": study._SmokeRandomEncoder(width=8, random_state=569)}

    hists: dict[str, pd.DataFrame] = {}
    for arm in study.ARMS:
        est = study.build_pipeline(
            cols,
            _LinearSupportModel(),
            support_size=16,
            n_steps=2,
            seed=569,
            validate_first=0,
            patience=None,
        )
        with study._with_support_gradient(arm == "queries_and_support"):
            est.fit(X, y)
        hists[arm] = est[0].history_

    # Step 0 has identical weights so losses agree to float rounding.
    assert math.isclose(
        float(hists["queries_only"]["train_nll"].iloc[0]),
        float(hists["queries_and_support"]["train_nll"].iloc[0]),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert not math.isclose(
        float(hists["queries_only"]["train_nll"].iloc[1]),
        float(hists["queries_and_support"]["train_nll"].iloc[1]),
        rel_tol=1e-9,
        abs_tol=1e-9,
    )

    # Central finite-difference check on support sensitivity directly.
    model = _LinearSupportModel().fit(rng.normal(size=(6, 3)), y[:6])
    sup = torch.tensor(
        rng.normal(size=(6, 3)), dtype=torch.float64, requires_grad=True
    )
    qry = torch.tensor(
        rng.normal(size=(4, 3)), dtype=torch.float64, requires_grad=True
    )
    y_q = y[:4]
    d_full = differentiable.density(
        model, "test", qry, sup, y[:6], context_moves=True
    )
    loss_full = -d_full.log_prob(y_q).mean()
    loss_full.backward()
    assert sup.grad is not None
    assert float(sup.grad.abs().max()) > 0.0
    eps = 1e-6
    sup_p = sup.detach().clone()
    sup_m = sup.detach().clone()
    sup_p[0, 0] += eps
    sup_m[0, 0] -= eps
    with torch.no_grad():
        lp = (
            -differentiable.density(
                model, "test", qry.detach(), sup_p, y[:6], context_moves=True
            )
            .log_prob(y_q)
            .mean()
        )
        lm = (
            -differentiable.density(
                model, "test", qry.detach(), sup_m, y[:6], context_moves=True
            )
            .log_prob(y_q)
            .mean()
        )
    fd = float((lp - lm) / (2.0 * eps))
    assert math.isclose(float(sup.grad[0, 0]), fd, rel_tol=1e-6, abs_tol=1e-7)

    # Hooks must restore cleanly after an exception.
    orig_train = study._adaptive.train
    orig_density = differentiable.density
    with pytest.raises(RuntimeError, match="boom"):
        with study._with_support_gradient(True):
            assert study._adaptive.train is not orig_train
            assert differentiable.density is not orig_density
            raise RuntimeError("boom")
    assert study._adaptive.train is orig_train
    assert differentiable.density is orig_density


def test_probe_max_support_size():
    tried: list[int] = []

    def _try(sz: int) -> None:
        tried.append(sz)
        if sz > 1024:
            raise MemoryError("CUDA out of memory")

    assert (
        study.probe_max_support_size(
            candidates=(512, 1024, 2048), try_fit_fn=_try
        )
        == 1024
    )
    assert tried == [2048, 1024]

    with pytest.raises(ValueError, match="bad shape"):
        study.probe_max_support_size(
            candidates=(512, 1024),
            try_fit_fn=lambda _: (_ for _ in ()).throw(ValueError("bad shape")),
        )

    with pytest.raises(RuntimeError, match="no support_size candidate fit"):
        study.probe_max_support_size(
            candidates=(256, 512),
            try_fit_fn=lambda _: (_ for _ in ()).throw(
                MemoryError("out of memory")
            ),
        )


def test_load_done_keep_last_retries_error(tmp_path):
    csv_path = tmp_path / "sg.csv"
    base_row = {
        "dataset": "rotten_tomatoes",
        "fold": 0,
        "context_size": 4096,
        "support_size": 1024,
        "n_steps": 200,
        "backend": "tabpfn",
        "version": "v3.5",
        "seed": 0,
        "arm": "queries_only",
        "n_train": 4096,
        "n_test": 1000,
        "n_features": 10,
        "kept": "network",
        "used_fallback": "0",
        "best_step": 10,
        "crps": 1.0,
        "cde_loss": -1.0,
        "nll": 0.5,
        "rmse": 1.2,
        "fit_seconds": 1.0,
        "score_seconds": 0.1,
        "peak_rss_mib": 100.0,
        "peak_gpu_mib": 200.0,
        "peak_gpu_reserved_mib": 300.0,
        "error": "",
    }
    rows = [
        {**base_row, "refit": 0, "status": "error", "error": "transient"},
        {**base_row, "refit": 1, "status": "error", "error": "transient"},
        {**base_row, "refit": 1, "status": "ok"},
        {**base_row, "refit": 2, "status": "oom", "error": "out of memory"},
    ]
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    done = study._load_done(csv_path)
    assert ("rotten_tomatoes", 0, 4096, 1024, 0, 0, "queries_only") not in done
    assert ("rotten_tomatoes", 0, 4096, 1024, 0, 1, "queries_only") in done
    assert ("rotten_tomatoes", 0, 4096, 1024, 0, 2, "queries_only") in done


def _synth_table(
    pair_gains: dict[tuple[str, int], float], *, n_refits: int = 2
) -> tuple[pd.DataFrame, set[tuple[object, ...]]]:
    rows: list[dict[str, object]] = []
    expected: set[tuple[object, ...]] = set()
    for (ds, seed), gain in pair_gains.items():
        for refit in range(n_refits):
            for arm, crps in (
                ("queries_only", 1.0),
                ("queries_and_support", 1.0 - gain),
            ):
                expected.add((ds, 0, 4096, 1024, seed, refit, arm))
                rows.append(
                    {
                        "dataset": ds,
                        "fold": 0,
                        "context_size": 4096,
                        "support_size": 1024,
                        "n_steps": 200,
                        "backend": "tabpfn",
                        "version": "v3.5",
                        "seed": seed,
                        "refit": refit,
                        "arm": arm,
                        "n_train": 4096,
                        "n_test": 1000,
                        "n_features": 10,
                        "kept": "network",
                        "used_fallback": 0.0,
                        "best_step": 20.0,
                        "crps": crps,
                        "cde_loss": -1.0 - gain
                        if arm == "queries_and_support"
                        else -1.0,
                        "nll": 0.5,
                        "rmse": 1.0,
                        "fit_seconds": 1.0,
                        "score_seconds": 0.1,
                        "peak_rss_mib": 100.0,
                        "peak_gpu_mib": 500.0,
                        "peak_gpu_reserved_mib": 600.0,
                        "status": "ok",
                        "error": "",
                    }
                )
    return pd.DataFrame(rows), expected


def test_summary_rules_and_oom_handling():
    win_5_of_6 = {
        ("rotten_tomatoes", 0): 0.02,
        ("rotten_tomatoes", 1): 0.02,
        ("rotten_tomatoes", 2): -0.005,
        ("amazon_bestseller", 0): 0.02,
        ("amazon_bestseller", 1): 0.02,
        ("amazon_bestseller", 2): 0.02,
    }
    df_win, exp_win = _synth_table(win_5_of_6)
    res_win = summary_mod.summarize_results(
        df_win, expected_slots=exp_win, n_boot=200
    )
    assert res_win["verdict"] == "write_design_task"
    assert res_win["n_pairs_improved"] == 5
    assert "write_design_task" in summary_mod.format_report(res_win)

    # 4 of 6 pairs improved -> close_no_gain.
    only_4 = dict(win_5_of_6)
    only_4[("amazon_bestseller", 2)] = -0.005
    df_4, exp_4 = _synth_table(only_4)
    assert (
        summary_mod.summarize_results(df_4, expected_slots=exp_4, n_boot=200)[
            "verdict"
        ]
        == "close_no_gain"
    )

    # < 1% mean gain -> close_no_gain.
    small = {k: 0.005 for k in win_5_of_6}
    df_s, exp_s = _synth_table(small)
    assert (
        summary_mod.summarize_results(df_s, expected_slots=exp_s, n_boot=200)[
            "verdict"
        ]
        == "close_no_gain"
    )

    # One table regresses on average -> close_no_gain.
    one_reg = {
        ("rotten_tomatoes", 0): 0.05,
        ("rotten_tomatoes", 1): 0.05,
        ("rotten_tomatoes", 2): 0.05,
        ("amazon_bestseller", 0): -0.002,
        ("amazon_bestseller", 1): 0.001,
        ("amazon_bestseller", 2): -0.002,
    }
    df_r, exp_r = _synth_table(one_reg)
    assert (
        summary_mod.summarize_results(df_r, expected_slots=exp_r, n_boot=200)[
            "verdict"
        ]
        == "close_no_gain"
    )

    # Missing slot & non-OOM error -> undecided; retry superseding error -> ok.
    assert (
        summary_mod.summarize_results(
            df_win.iloc[:-1], expected_slots=exp_win, n_boot=200
        )["verdict"]
        == "undecided"
    )
    df_err = df_win.copy()
    df_err.loc[0, "status"] = "error"
    assert (
        summary_mod.summarize_results(
            df_err, expected_slots=exp_win, n_boot=200
        )["verdict"]
        == "undecided"
    )
    df_retry = pd.concat([df_err, df_win.iloc[[0]]], ignore_index=True)
    assert (
        summary_mod.summarize_results(
            df_retry, expected_slots=exp_win, n_boot=200
        )["verdict"]
        == "write_design_task"
    )

    # OOM on one refit excludes that refit's pair and still decides on 6 pairs.
    df_oom = df_win.copy()
    df_oom.loc[0, "status"] = "oom"
    df_oom.loc[0, "error"] = "CUDA out of memory"
    res_oom = summary_mod.summarize_results(
        df_oom, expected_slots=exp_win, n_boot=200
    )
    assert res_oom["verdict"] == "write_design_task"
    assert res_oom["n_oom_excluded_cases"] == 1
    assert res_oom["n_oom_excluded_slots"] == 2
    assert "oom_excluded_cases (1):" in summary_mod.format_report(res_oom)

    # OOM wiping an entire (dataset, seed) pair -> undecided (< 6 pairs).
    df_oom_pair = df_win.copy()
    mask_pair = (df_oom_pair["dataset"] == "rotten_tomatoes") & (
        df_oom_pair["seed"] == 0
    )
    df_oom_pair.loc[mask_pair, "status"] = "oom"
    assert (
        summary_mod.summarize_results(
            df_oom_pair, expected_slots=exp_win, n_boot=200
        )["verdict"]
        == "undecided"
    )


def test_dry_run_and_smoke():
    assert study.main(["--dry-run"]) == 0
    if not lazy.is_cached("tabpfn"):
        pytest.skip("tabpfn not cached")
    assert study.main(["--smoke"]) == 0
