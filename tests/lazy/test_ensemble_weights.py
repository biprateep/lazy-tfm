# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for standalone simplex weight optimization (optimize_weights)."""

from __future__ import annotations

import dataclasses
import json
import math
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import optimize
from scipy import stats
import sklearn
from sklearn import base as sklearn_base
from sklearn import model_selection
from sklearn import preprocessing

import lazy
from lazy import base
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics as metrics_lib
from lazy.models import _pool_weights
from lazy.models import ensemble

pytestmark = pytest.mark.filterwarnings("ignore::lazy.EnsembleSizeWarning")


def _hist_from_gaussians(
    edges: np.ndarray, means: np.ndarray, scale: float
) -> distributions.HistogramDistribution:
    cdf = stats.norm.cdf(edges[None, :], means[:, None], scale)
    masses = np.diff(cdf, axis=1)
    return distributions.HistogramDistribution(edges, masses)


def _quant_from_gaussians(
    quants: np.ndarray, means: np.ndarray, scale: float
) -> distributions.QuantileDistribution:
    locs = stats.norm.ppf(quants[None, :], means[:, None], scale)
    return distributions.QuantileDistribution(quants, locs)


def _fd_grad(fn, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference gradient in float64."""
    grad = np.empty_like(w, dtype=np.float64)
    for idx in range(w.size):
        step = np.zeros_like(w, dtype=np.float64)
        step[idx] = eps
        f_plus = fn(w + step)[0]
        f_minus = fn(w - step)[0]
        grad[idx] = (f_plus - f_minus) / (2.0 * eps)
    return grad


def _assert_kkt(w: np.ndarray, grad: np.ndarray, *, tol: float = 1e-10) -> None:
    lam = float(w @ grad)
    assert np.all(grad >= lam - tol), (
        f"dual violation: min={grad.min()}, {lam=}"
    )
    active = w > 1e-8
    if active.any():
        np.testing.assert_allclose(grad[active], lam, atol=tol, rtol=0.0)


class _FixedGaussian(base.BaseDensityRegressor):
    """Fake estimator returning exact binned Gaussian histograms."""

    def __init__(self, offset: float = 0.0, scale: float = 1.0):
        self.offset = offset
        self.scale = scale

    def _fit(self, X, y):
        self.native_grid_ = grid_lib.Grid.linear(
            -6.0, 6.0, 200, normalization="histogram"
        )

    def _predict_distribution(self, X):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        means = self.offset + frame.iloc[:, 0].to_numpy(dtype=float)
        return _hist_from_gaussians(self.native_grid_.edges, means, self.scale)

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)

    def _default_grid(self):
        return self.native_grid_


class _FixedClassifier(base.BaseDensityRegressor):
    """Fake classifier returning fixed class probabilities per row index."""

    def __init__(self, proba_by_key: dict[int, np.ndarray], classes: list[str]):
        self.proba_by_key = proba_by_key
        self.classes = classes

    def _fit(self, X, y):
        raise NotImplementedError("classification only")

    def _predict_pdf(self, X, grid):
        raise NotImplementedError("classification only")

    def _fit_classes(self, X, y):
        del y
        self.n_features_ = X.shape[1]

    def _predict_class_proba(self, X):
        keys = X.iloc[:, 0].to_numpy(dtype=int)
        return np.stack([self.proba_by_key[int(k)] for k in keys], axis=0)


# -- API exports and result contract -----------------------------------------


def test_public_exports_and_frozen_result():
    assert lazy.optimize_weights is lazy.models.optimize_weights
    assert lazy.WeightOptimizationResult is lazy.models.WeightOptimizationResult
    assert "optimize_weights" in lazy.__all__
    assert "WeightOptimizationResult" in lazy.__all__
    assert "optimize_weights" in lazy.models.__all__
    assert "WeightOptimizationResult" in lazy.models.__all__

    edges = np.linspace(-3.0, 3.0, 21)
    y = np.array([-0.5, 0.2, 0.8])
    d0 = _hist_from_gaussians(edges, y + 0.1, 0.5)
    d1 = _hist_from_gaussians(edges, y - 0.5, 1.0)
    res = lazy.optimize_weights({"a": d0, "b": d1}, y, pooling="linear")
    assert isinstance(res, lazy.WeightOptimizationResult)
    assert res.weights.dtype == np.float64
    assert res.weights.shape == (2,)
    assert not res.weights.flags.writeable
    assert np.isclose(res.weights.sum(), 1.0, atol=1e-15)
    assert np.all(res.weights >= 0.0)
    assert res.objective == "crps"
    assert res.pooling == "linear"
    assert res.convex is True
    assert res.n_rows == 3
    assert res.converged is True
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.loss = 0.0  # type: ignore[misc]
    with pytest.raises(ValueError, match="read-only"):
        res.weights[0] = 0.5


# -- Auto objective resolution -----------------------------------------------


@pytest.mark.parametrize(
    ("pooling", "expected"),
    [
        ("linear", "crps"),
        ("geometric", "nll"),
        ("quantile", "crps"),
    ],
)
def test_auto_objective_regression(pooling, expected):
    edges = np.linspace(-4.0, 4.0, 41)
    y = np.linspace(-1.0, 1.0, 10)
    d0 = _hist_from_gaussians(edges, y + 0.1, 0.5)
    d1 = _hist_from_gaussians(edges, y - 0.2, 0.8)
    res = lazy.optimize_weights([d0, d1], y, pooling=pooling)
    assert res.objective == expected
    assert res.pooling == pooling
    assert res.convex is True
    assert res.converged is True
    assert res.loss <= res.equal_loss + 1e-12


@pytest.mark.parametrize(
    ("pooling", "ordered", "expected"),
    [
        ("linear", False, "brier"),
        ("linear", True, "rps"),
        ("geometric", False, "log_loss"),
        ("geometric", True, "log_loss"),
    ],
)
def test_auto_objective_classification(pooling, ordered, expected):
    classes = np.array(["low", "mid", "high"])
    p0 = np.array([[0.7, 0.2, 0.1], [0.1, 0.7, 0.2], [0.1, 0.2, 0.7]])
    p1 = np.array([[0.4, 0.4, 0.2], [0.2, 0.5, 0.3], [0.2, 0.3, 0.5]])
    y = np.array(["low", "mid", "high"])
    d0 = distributions.CategoricalDistribution(p0, classes, ordered=ordered)
    d1 = distributions.CategoricalDistribution(p1, classes, ordered=ordered)
    res = lazy.optimize_weights([d0, d1], y, pooling=pooling, ordered=ordered)
    assert res.objective == expected
    assert res.convex is True
    assert res.converged is True
    assert res.loss <= res.equal_loss + 1e-12


# -- Linear CRPS exact oracles -----------------------------------------------


def test_linear_crps_native_gram_matches_mixture_with_atoms():
    y = np.array([-1.0, 0.5, 1.0, 2.5])
    # Histogram with an atom at 1.0 (repeated edge).
    h_bins = np.array([-2.0, 0.0, 1.0, 1.0, 2.0])
    h_masses = np.array(
        [
            [0.4, 0.2, 0.3, 0.1],
            [0.1, 0.2, 0.5, 0.2],
            [0.0, 0.3, 0.4, 0.3],
            [0.1, 0.1, 0.1, 0.7],
        ]
    )
    d_hist = distributions.HistogramDistribution(h_bins, h_masses)
    # Quantile distribution with a tie (atom) at 0.5 on row 1.
    q_levels = np.array([0.1, 0.5, 0.9])
    q_locs = np.array(
        [
            [-1.5, -0.8, 0.2],
            [0.5, 0.5, 1.5],
            [0.2, 1.0, 1.8],
            [1.0, 2.0, 3.0],
        ]
    )
    d_quant = distributions.QuantileDistribution(q_levels, q_locs)
    # Mixture of histogram and quantile.
    d_mix = distributions.MixtureDistribution((d_hist, d_quant), [0.3, 0.7])
    members = [d_hist, d_quant, d_mix]
    gram = _pool_weights._linear_crps_native_gram(members, y)
    for w in ([1.0, 0.0, 0.0], [0.2, 0.5, 0.3], [0.6, 0.4, 0.0]):
        w_arr = np.asarray(w, dtype=np.float64)
        mix_crps = float(
            distributions.MixtureDistribution(members, w_arr).crps(y).mean()
        )
        np.testing.assert_allclose(w_arr @ gram @ w_arr, mix_crps, atol=1e-12)

    # Also verify all-histogram path with repeated atom edges.
    d_hist_2 = distributions.HistogramDistribution(
        np.array([-1.5, 0.5, 0.5, 3.0]),
        np.array(
            [[0.3, 0.4, 0.3], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7], [0.0, 0.2, 0.8]]
        ),
    )
    gram_h = _pool_weights._linear_crps_native_gram([d_hist, d_hist_2], y)
    w_test = np.array([0.37, 0.63])
    expected = float(
        distributions.MixtureDistribution([d_hist, d_hist_2], w_test)
        .crps(y)
        .mean()
    )
    np.testing.assert_allclose(w_test @ gram_h @ w_test, expected, atol=1e-12)


def test_two_member_closed_form_qp_linear_crps():
    rng = np.random.default_rng(7)
    y = rng.normal(0.0, 1.0, size=60)
    edges = np.linspace(-6.0, 6.0, 121)
    d0 = _hist_from_gaussians(edges, y - 0.5 + rng.normal(0, 0.3, 60), 0.7)
    d1 = _hist_from_gaussians(edges, y + 0.6 + rng.normal(0, 0.4, 60), 0.9)
    gram = _pool_weights._linear_crps_native_gram([d0, d1], y)
    denom = gram[0, 0] + gram[1, 1] - 2.0 * gram[0, 1]
    w0_exact = float(np.clip((gram[1, 1] - gram[0, 1]) / denom, 0.0, 1.0))
    res = lazy.optimize_weights([d0, d1], y, pooling="linear", objective="crps")
    np.testing.assert_allclose(
        res.weights, [w0_exact, 1.0 - w0_exact], atol=1e-12
    )
    mix_crps = float(
        distributions.MixtureDistribution([d0, d1], res.weights).crps(y).mean()
    )
    np.testing.assert_allclose(res.loss, mix_crps, atol=1e-12)

    # Also verify explicit histogram and trapezoid y_grid match metrics.crps.
    for norm in ("histogram", "trapezoid"):
        grid = grid_lib.Grid.linear(-5.0, 5.0, 50, normalization=norm)
        g_gram = _pool_weights._linear_crps_grid_gram([d0, d1], y, grid)
        g_denom = g_gram[0, 0] + g_gram[1, 1] - 2.0 * g_gram[0, 1]
        w0_g = float(np.clip((g_gram[1, 1] - g_gram[0, 1]) / g_denom, 0.0, 1.0))
        g_res = lazy.optimize_weights(
            [d0, d1], y, pooling="linear", objective="crps", y_grid=grid
        )
        np.testing.assert_allclose(
            g_res.weights, [w0_g, 1.0 - w0_g], atol=1e-12
        )
        pooled_pdf = g_res.weights[0] * d0.on_grid(grid) + g_res.weights[
            1
        ] * d1.on_grid(grid)
        np.testing.assert_allclose(
            g_res.loss, metrics_lib.crps(y, grid, pooled_pdf), atol=1e-12
        )


def test_three_member_interior_qp_direct_solve_and_kkt_crps():
    rng = np.random.default_rng(11)
    n = 80
    y = rng.normal(0.0, 1.0, size=n)
    edges = np.linspace(-6.0, 6.0, 101)
    d0 = _hist_from_gaussians(edges, y + rng.normal(0.0, 0.8, n), 0.7)
    d1 = _hist_from_gaussians(edges, y + rng.normal(0.0, 0.7, n), 0.8)
    d2 = _hist_from_gaussians(edges, y + rng.normal(0.0, 0.9, n), 0.9)
    gram = _pool_weights._linear_crps_native_gram([d0, d1, d2], y)
    kkt = np.block(
        [[gram, -np.ones((3, 1))], [np.ones((1, 3)), np.zeros((1, 1))]]
    )
    rhs = np.array([0.0, 0.0, 0.0, 1.0])
    sol = np.linalg.solve(kkt, rhs)
    w_exact = sol[:3]
    assert np.all(w_exact > 0.05)

    res = lazy.optimize_weights(
        [d0, d1, d2], y, pooling="linear", objective="crps"
    )
    np.testing.assert_allclose(res.weights, w_exact, atol=1e-11)
    _assert_kkt(res.weights, 2.0 * (gram @ res.weights), tol=1e-12)
    assert res.converged is True


def test_linear_crps_scale_invariance():
    rng = np.random.default_rng(3)
    y = rng.normal(0.0, 1.0, size=40)
    edges = np.linspace(-5.0, 5.0, 51)
    d0 = _hist_from_gaussians(edges, y + rng.normal(0, 0.5, 40), 0.6)
    d1 = _hist_from_gaussians(edges, y + rng.normal(0, 0.8, 40), 0.9)
    d2 = _hist_from_gaussians(edges, y + rng.normal(0, 0.6, 40), 1.2)
    base_res = lazy.optimize_weights([d0, d1, d2], y, pooling="linear")
    scale = 1e4
    scaled = [
        distributions.HistogramDistribution(d.bins * scale, d.masses)
        for d in (d0, d1, d2)
    ]
    scaled_res = lazy.optimize_weights(scaled, y * scale, pooling="linear")
    np.testing.assert_allclose(scaled_res.weights, base_res.weights, atol=1e-10)
    np.testing.assert_allclose(
        scaled_res.loss, base_res.loss * scale, rtol=1e-10
    )


# -- Linear Brier and RPS exact oracles --------------------------------------


def test_two_and_three_member_brier_and_rps_exact_oracles():
    rng = np.random.default_rng(23)
    classes = np.array(["c0", "c1", "c2", "c3"])
    n = 120
    codes = rng.integers(0, 4, size=n)
    y = classes[codes]
    probas = []
    for bias in (0.4, 0.0, -0.3):
        logits = rng.normal(0.0, 1.0, size=(n, 4))
        logits[np.arange(n), codes] += 1.0 + bias
        logits[np.arange(n), (codes + 1) % 4] += 0.4 * (bias == 0.0)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        probas.append(p)

    # Brier (nominal) - 2-member closed form + 3-member direct solve.
    nom = [
        distributions.CategoricalDistribution(p, classes, ordered=False)
        for p in probas
    ]
    q_b2 = _pool_weights._linear_brier_gram(np.stack(probas[:2]), codes)
    w0_b2 = float(
        np.clip(
            (q_b2[1, 1] - q_b2[0, 1])
            / (q_b2[0, 0] + q_b2[1, 1] - 2 * q_b2[0, 1]),
            0.0,
            1.0,
        )
    )
    res_b2 = lazy.optimize_weights(
        nom[:2], y, pooling="linear", objective="brier"
    )
    np.testing.assert_allclose(res_b2.weights, [w0_b2, 1.0 - w0_b2], atol=1e-12)
    p_mix = res_b2.weights[0] * probas[0] + res_b2.weights[1] * probas[1]
    np.testing.assert_allclose(
        res_b2.loss, metrics_lib.brier_score(y, p_mix, classes), atol=1e-12
    )

    # Make 3-member problem strictly interior by blending independent noise.
    p_int = [
        0.5 * np.eye(4)[codes] + 0.5 * rng.dirichlet(np.ones(4), size=n)
        for _ in range(3)
    ]
    nom_int = [
        distributions.CategoricalDistribution(p, classes, ordered=False)
        for p in p_int
    ]
    q_b3 = _pool_weights._linear_brier_gram(np.stack(p_int), codes)
    kkt = np.block(
        [[q_b3, -np.ones((3, 1))], [np.ones((1, 3)), np.zeros((1, 1))]]
    )
    w_b3 = np.linalg.solve(kkt, np.array([0.0, 0.0, 0.0, 1.0]))[:3]
    assert np.all(w_b3 > 0.05)
    res_b3 = lazy.optimize_weights(
        nom_int, y, pooling="linear", objective="brier"
    )
    np.testing.assert_allclose(res_b3.weights, w_b3, atol=1e-12)
    _assert_kkt(res_b3.weights, 2.0 * (q_b3 @ res_b3.weights), tol=1e-12)

    # RPS (ordered) - 2-member closed form + 3-member direct solve + parity.
    ord_d = [
        distributions.CategoricalDistribution(p, classes, ordered=True)
        for p in p_int
    ]
    q_r2 = _pool_weights._linear_rps_gram(np.stack(p_int[:2]), codes)
    w0_r2 = float(
        np.clip(
            (q_r2[1, 1] - q_r2[0, 1])
            / (q_r2[0, 0] + q_r2[1, 1] - 2 * q_r2[0, 1]),
            0.0,
            1.0,
        )
    )
    res_r2 = lazy.optimize_weights(
        ord_d[:2], y, pooling="linear", objective="rps", ordered=True
    )
    np.testing.assert_allclose(res_r2.weights, [w0_r2, 1.0 - w0_r2], atol=1e-12)
    p_mix_r = res_r2.weights[0] * p_int[0] + res_r2.weights[1] * p_int[1]
    np.testing.assert_allclose(
        res_r2.loss,
        metrics_lib.ranked_probability_score(y, p_mix_r, classes),
        atol=1e-12,
    )

    q_r3 = _pool_weights._linear_rps_gram(np.stack(p_int), codes)
    kkt_r = np.block(
        [[q_r3, -np.ones((3, 1))], [np.ones((1, 3)), np.zeros((1, 1))]]
    )
    w_r3 = np.linalg.solve(kkt_r, np.array([0.0, 0.0, 0.0, 1.0]))[:3]
    assert np.all(w_r3 > 0.05)
    res_r3 = lazy.optimize_weights(
        ord_d, y, pooling="linear", objective="rps", ordered=True
    )
    np.testing.assert_allclose(res_r3.weights, w_r3, atol=1e-12)
    _assert_kkt(res_r3.weights, 2.0 * (q_r3 @ res_r3.weights), tol=1e-12)


# -- Linear NLL / log loss and geometric NLL / log loss ----------------------


def test_binary_geometric_log_loss_brentq_and_gradients():
    rng = np.random.default_rng(31)
    classes = np.array(["a", "b", "c"])
    n = 90
    codes = rng.integers(0, 3, size=n)
    y = classes[codes]
    p0 = 0.55 * np.eye(3)[codes] + 0.45 * rng.dirichlet(np.ones(3), size=n)
    p1 = 0.5 * np.eye(3)[codes] + 0.5 * rng.dirichlet(np.ones(3), size=n)
    d0 = distributions.CategoricalDistribution(p0, classes)
    d1 = distributions.CategoricalDistribution(p1, classes)
    log_p = np.log(
        np.maximum(np.stack([p0, p1]), ensemble.LOG_FLOOR / classes.size)
    )
    eval_fn = _pool_weights._geometric_nll_eval(
        log_p, codes, None, metrics_lib.NLL_DENSITY_FLOOR
    )

    # Finite-difference gradient check.
    w_check = np.array([0.35, 0.65])
    _, grad, _ = eval_fn(w_check, False)
    fd = _fd_grad(lambda w: eval_fn(w, False), w_check)
    np.testing.assert_allclose(grad, fd, atol=1e-8)

    # Exact derivative root via brentq.
    def dloss_dw0(w0: float) -> float:
        _, g, _ = eval_fn(np.array([w0, 1.0 - w0]), False)
        return float(g[0] - g[1])

    d0_val = dloss_dw0(0.0)
    d1_val = dloss_dw0(1.0)
    assert d0_val < 0.0 < d1_val
    w0_exact = optimize.brentq(dloss_dw0, 0.0, 1.0, xtol=1e-14, rtol=1e-14)
    res = lazy.optimize_weights([d0, d1], y, pooling="geometric")
    assert res.objective == "log_loss"
    np.testing.assert_allclose(
        res.weights, [w0_exact, 1.0 - w0_exact], atol=1e-10
    )
    pooled = ensemble._pool_classes(
        [d0, d1], res.weights, "geometric", classes, False
    )
    np.testing.assert_allclose(
        res.loss, metrics_lib.log_loss(y, pooled, classes), atol=1e-12
    )


def test_three_member_geometric_and_linear_log_loss_kkt():
    rng = np.random.default_rng(41)
    classes = np.array(["x", "y", "z"])
    n = 100
    codes = rng.integers(0, 3, size=n)
    y = classes[codes]
    probas = [
        0.4 * np.eye(3)[codes] + 0.6 * rng.dirichlet(np.ones(3), size=n)
        for _ in range(3)
    ]
    dists = [distributions.CategoricalDistribution(p, classes) for p in probas]

    # Geometric log_loss + "nll" alias.
    res_geo = lazy.optimize_weights(
        dists, y, pooling="geometric", objective="nll"
    )
    assert res_geo.objective == "log_loss"
    assert res_geo.converged is True
    log_p = np.log(
        np.maximum(np.stack(probas), ensemble.LOG_FLOOR / classes.size)
    )
    geo_eval = _pool_weights._geometric_nll_eval(
        log_p, codes, None, metrics_lib.NLL_DENSITY_FLOOR
    )
    _, g_geo, _ = geo_eval(res_geo.weights, False)
    _assert_kkt(res_geo.weights, g_geo, tol=1e-10)
    fd_geo = _fd_grad(lambda w: geo_eval(w, False), res_geo.weights)
    np.testing.assert_allclose(g_geo, fd_geo, atol=1e-8)

    # Linear log_loss + "nll" alias.
    res_lin = lazy.optimize_weights(
        dists, y, pooling="linear", objective="log_loss"
    )
    res_lin_alias = lazy.optimize_weights(
        dists, y, pooling="linear", objective="nll"
    )
    assert res_lin.objective == "log_loss"
    assert res_lin_alias.objective == "log_loss"
    np.testing.assert_allclose(
        res_lin.weights, res_lin_alias.weights, atol=1e-12
    )
    p_true = np.stack(probas)[:, np.arange(n), codes].T
    lin_eval = _pool_weights._linear_nll_eval(
        p_true, metrics_lib.NLL_DENSITY_FLOOR
    )
    _, g_lin, _ = lin_eval(res_lin.weights, False)
    _assert_kkt(res_lin.weights, g_lin, tol=1e-10)
    p_mix = sum(w * p for w, p in zip(res_lin.weights, probas, strict=True))
    np.testing.assert_allclose(
        res_lin.loss, metrics_lib.log_loss(y, p_mix, classes), atol=1e-12
    )


def test_linear_continuous_nll_native_and_grid():
    rng = np.random.default_rng(53)
    n = 60
    y = rng.normal(0.0, 1.0, size=n)
    edges = np.linspace(-6.0, 6.0, 121)
    d0 = _hist_from_gaussians(edges, y + rng.normal(0, 0.5, n), 0.7)
    d1 = _hist_from_gaussians(edges, y + rng.normal(0, 0.7, n), 1.0)
    d2 = _hist_from_gaussians(edges, y + rng.normal(0, 0.6, n), 1.3)
    res = lazy.optimize_weights(
        [d0, d1, d2], y, pooling="linear", objective="nll"
    )
    assert res.objective == "nll"
    assert res.convex is True
    assert res.converged is True
    p_true = _pool_weights._continuous_density_at_truth([d0, d1, d2], y, None)
    eval_fn = _pool_weights._linear_nll_eval(
        p_true, metrics_lib.NLL_DENSITY_FLOOR
    )
    _, grad, _ = eval_fn(res.weights, False)
    _assert_kkt(res.weights, grad, tol=1e-10)
    mix = distributions.MixtureDistribution([d0, d1, d2], res.weights)
    expected = float(
        -np.log(
            np.maximum(mix._pdf_rows(y), metrics_lib.NLL_DENSITY_FLOOR)
        ).mean()
    )
    np.testing.assert_allclose(res.loss, expected, atol=1e-12)

    # Explicit grid parity.
    grid = grid_lib.Grid.linear(-5.0, 5.0, 80, normalization="histogram")
    res_g = lazy.optimize_weights(
        [d0, d1, d2], y, pooling="linear", objective="nll", y_grid=grid
    )
    pooled_pdf = sum(
        w * d.on_grid(grid) for w, d in zip(res_g.weights, [d0, d1, d2])
    )
    np.testing.assert_allclose(
        res_g.loss, metrics_lib.nll(y, grid, pooled_pdf), atol=1e-12
    )


def test_geometric_continuous_matches_fitted_ensemble_loss():
    rng = np.random.default_rng(61)
    X = rng.uniform(-1.0, 1.0, size=(30, 1))
    y = X[:, 0] + rng.normal(0.0, 0.5, size=30)
    members = [
        _FixedGaussian(-0.4, 0.6),
        _FixedGaussian(0.5, 1.1),
        _FixedGaussian(0.1, 0.8),
    ]
    base_ens = lazy.LazyEnsembleModel(members, pooling="geometric").fit(X, y)
    parts = base_ens.predict_members(X)
    grid = base_ens.native_grid_

    res_grid = lazy.optimize_weights(
        parts, y, pooling="geometric", objective="nll", y_grid=grid
    )
    assert res_grid.converged is True
    weighted_ens = lazy.LazyEnsembleModel(
        members, pooling="geometric", weights=res_grid.weights
    ).fit(X, y)
    assert weighted_ens.native_grid_ == grid
    ens_nll = float(
        weighted_ens.evaluate(X, y, y_grid=grid, metrics="nll")["nll"].iloc[0]
    )
    np.testing.assert_allclose(res_grid.loss, ens_nll, atol=1e-12)
    # Also matches native NLL on the pooled HistogramDistribution.
    ens_nll_native = float(
        weighted_ens.evaluate(X, y, y_grid=None, metrics="nll")["nll"].iloc[0]
    )
    np.testing.assert_allclose(res_grid.loss, ens_nll_native, atol=1e-12)

    # Also verify y_grid=None constructs the same pooling grid when forecasts
    # live on the ensemble's native grid.
    on_native = {
        name: dist.histogramize(grid.edges) for name, dist in parts.items()
    }
    res_auto = lazy.optimize_weights(
        on_native, y, pooling="geometric", objective="nll"
    )
    np.testing.assert_allclose(res_auto.weights, res_grid.weights, atol=1e-12)
    np.testing.assert_allclose(res_auto.loss, ens_nll, atol=1e-12)

    # Gradient check for geometric continuous NLL.
    floor = ensemble.LOG_FLOOR / (grid.y_max - grid.y_min)
    log_dens = np.stack(
        [ensemble._log_density(d, grid, floor) for d in parts.values()], axis=0
    )
    bin_idx = distributions._closed_bucket(grid.edges, y)
    inside = (y >= grid.edges[0]) & (y <= grid.edges[-1])
    t_idx = np.where(inside, bin_idx, -1).astype(np.intp)
    ev = _pool_weights._geometric_nll_eval(
        log_dens, t_idx, np.log(grid.widths), metrics_lib.NLL_DENSITY_FLOOR
    )
    w_check = np.array([0.2, 0.5, 0.3])
    _, g_an, _ = ev(w_check, False)
    g_fd = _fd_grad(lambda w: ev(w, False), w_check)
    np.testing.assert_allclose(g_an, g_fd, atol=1e-8)


def test_geometric_class_matches_fitted_ensemble_loss():
    rng = np.random.default_rng(71)
    classes = ["c0", "c1", "c2"]
    n = 30
    X = np.arange(n, dtype=float)[:, None]
    codes = rng.integers(0, 3, size=n)
    y = np.array(classes)[codes]
    map0 = {
        i: 0.5 * np.eye(3)[codes[i]] + 0.5 * rng.dirichlet(np.ones(3))
        for i in range(n)
    }
    map1 = {
        i: 0.35 * np.eye(3)[codes[i]] + 0.65 * rng.dirichlet(np.ones(3))
        for i in range(n)
    }
    m0 = _FixedClassifier(map0, classes)
    m1 = _FixedClassifier(map1, classes)
    base_ens = lazy.LazyEnsembleModel([m0, m1], pooling="geometric").fit(X, y)
    parts = base_ens.predict_members(X)
    res = lazy.optimize_weights(parts, y, pooling="geometric")
    weighted_ens = lazy.LazyEnsembleModel(
        [m0, m1], pooling="geometric", weights=res.weights
    ).fit(X, y)
    ens_loss = float(
        weighted_ens.evaluate(X, y, metrics="log_loss")["log_loss"].iloc[0]
    )
    np.testing.assert_allclose(res.loss, ens_loss, atol=1e-12)


# -- Quantile pool CRPS exact gradient and convexity -------------------------


def test_quantile_crps_gradient_parity_and_slsqp_convexity():
    rng = np.random.default_rng(83)
    n = 40
    y = rng.normal(0.0, 1.0, size=n)
    edges = np.linspace(-5.0, 5.0, 101)
    d0 = _hist_from_gaussians(edges, y + rng.normal(0, 0.5, n), 0.5)
    d1 = _hist_from_gaussians(edges, y + rng.normal(0, 0.7, n), 1.0)
    d2 = _quant_from_gaussians(
        np.linspace(0.05, 0.95, 19), y + rng.normal(0, 0.6, n), 1.4
    )
    grid = grid_lib.Grid.linear(-5.0, 5.0, 100, normalization="histogram")
    q_stack = np.stack(
        [ensemble._quantiles(d, grid) for d in (d0, d1, d2)], axis=0
    )
    eval_fn = _pool_weights._quantile_crps_eval(
        q_stack, ensemble.QUANTILE_LEVELS, y
    )

    # Parity with QuantileDistribution.crps and finite-difference gradient.
    w_test = np.array([0.25, 0.45, 0.30])
    loss, grad, _ = eval_fn(w_test, False)
    locs = np.tensordot(w_test, q_stack, axes=(0, 0))
    expected_crps = float(
        distributions.QuantileDistribution(ensemble.QUANTILE_LEVELS, locs)
        .crps(y)
        .mean()
    )
    np.testing.assert_allclose(loss, expected_crps, atol=1e-12)
    fd = _fd_grad(lambda w: eval_fn(w, False), w_test)
    np.testing.assert_allclose(grad, fd, atol=1e-8)

    res = lazy.optimize_weights(
        [d0, d1, d2], y, pooling="quantile", y_grid=grid
    )
    assert res.objective == "crps"
    assert res.convex is True
    assert res.converged is True
    locs_opt = np.tensordot(res.weights, q_stack, axes=(0, 0))
    expected_opt = float(
        distributions.QuantileDistribution(ensemble.QUANTILE_LEVELS, locs_opt)
        .crps(y)
        .mean()
    )
    np.testing.assert_allclose(res.loss, expected_opt, atol=1e-12)

    # Compare against independent derivative-free SLSQP from another start.
    slsqp = optimize.minimize(
        lambda w: eval_fn(w, False)[0],
        np.array([0.1, 0.8, 0.1]),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 3,
        constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
        options={"ftol": 1e-12, "maxiter": 400},
    )
    np.testing.assert_allclose(res.loss, slsqp.fun, atol=1e-9)
    assert res.loss <= slsqp.fun + 1e-10
    _, g_opt, _ = eval_fn(res.weights, False)
    _assert_kkt(res.weights, g_opt, tol=1e-6)


# -- Non-convex geometric overrides ------------------------------------------


def test_geometric_nonconvex_overrides_and_gradients():
    rng = np.random.default_rng(97)
    # Continuous geometric + CRPS.
    n = 30
    y = rng.normal(0.0, 1.0, size=n)
    grid = grid_lib.Grid.linear(-5.0, 5.0, 60, normalization="histogram")
    d0 = _hist_from_gaussians(grid.edges, y + rng.normal(0, 0.4, n), 0.6)
    d1 = _hist_from_gaussians(grid.edges, y + rng.normal(0, 0.8, n), 1.2)
    floor = ensemble.LOG_FLOOR / (grid.y_max - grid.y_min)
    log_dens = np.stack(
        [ensemble._log_density(d, grid, floor) for d in (d0, d1)], axis=0
    )
    crps_ev = _pool_weights._geometric_crps_eval(log_dens, grid, y)
    w_check = np.array([0.4, 0.6])
    loss_c, grad_c, _ = crps_ev(w_check, False)
    fd_c = _fd_grad(lambda w: crps_ev(w, False), w_check)
    np.testing.assert_allclose(grad_c, fd_c, atol=1e-8)
    pooled_hist = ensemble._pool([d0, d1], w_check, "geometric", grid)
    np.testing.assert_allclose(
        loss_c, float(pooled_hist.crps(y).mean()), atol=1e-12
    )

    res_crps = lazy.optimize_weights(
        [d0, d1], y, pooling="geometric", objective="crps", y_grid=grid
    )
    assert res_crps.convex is False
    assert res_crps.objective == "crps"
    assert res_crps.loss <= res_crps.equal_loss + 1e-12
    assert res_crps.loss <= crps_ev(np.array([1.0, 0.0]), False)[0] + 1e-12
    assert res_crps.loss <= crps_ev(np.array([0.0, 1.0]), False)[0] + 1e-12

    # Classification geometric + Brier / RPS.
    classes = np.array(["s", "m", "l"])
    codes = rng.integers(0, 3, size=n)
    yc = classes[codes]
    p0 = 0.6 * np.eye(3)[codes] + 0.4 * rng.dirichlet(np.ones(3), size=n)
    p1 = 0.4 * np.eye(3)[codes] + 0.6 * rng.dirichlet(np.ones(3), size=n)
    log_p = np.log(
        np.maximum(np.stack([p0, p1]), ensemble.LOG_FLOOR / classes.size)
    )
    brier_ev = _pool_weights._geometric_class_brier_eval(log_p, codes)
    rps_ev = _pool_weights._geometric_class_rps_eval(log_p, codes)
    np.testing.assert_allclose(
        brier_ev(w_check, False)[1],
        _fd_grad(lambda w: brier_ev(w, False), w_check),
        atol=1e-8,
    )
    np.testing.assert_allclose(
        rps_ev(w_check, False)[1],
        _fd_grad(lambda w: rps_ev(w, False), w_check),
        atol=1e-8,
    )

    c0_nom = distributions.CategoricalDistribution(p0, classes, ordered=False)
    c1_nom = distributions.CategoricalDistribution(p1, classes, ordered=False)
    res_brier = lazy.optimize_weights(
        [c0_nom, c1_nom], yc, pooling="geometric", objective="brier"
    )
    assert res_brier.convex is False
    assert res_brier.objective == "brier"
    assert res_brier.loss <= res_brier.equal_loss + 1e-12

    c0_ord = distributions.CategoricalDistribution(p0, classes, ordered=True)
    c1_ord = distributions.CategoricalDistribution(p1, classes, ordered=True)
    res_rps = lazy.optimize_weights(
        [c0_ord, c1_ord], yc, pooling="geometric", objective="rps", ordered=True
    )
    assert res_rps.convex is False
    assert res_rps.objective == "rps"
    assert res_rps.loss <= res_rps.equal_loss + 1e-12


# -- Invariances, edge cases, and alignment ----------------------------------


def test_dominant_member_duplicate_members_and_permutation_equivariance():
    rng = np.random.default_rng(101)
    n = 50
    y = rng.normal(0.0, 1.0, size=n)
    edges = np.linspace(-5.0, 5.0, 101)
    oracle = _hist_from_gaussians(edges, y, 0.2)
    weak = _hist_from_gaussians(edges, y + 1.5, 1.2)
    mid = _hist_from_gaussians(edges, y + rng.normal(0, 0.5, n), 0.7)

    # Dominant oracle gets weight 1.0.
    res_dom = lazy.optimize_weights(
        [weak, oracle, mid], y, pooling="linear", objective="crps"
    )
    np.testing.assert_allclose(res_dom.weights, [0.0, 1.0, 0.0], atol=1e-10)

    # Duplicate members trigger SLSQP fallback in active-set QP cleanly.
    res_dup = lazy.optimize_weights(
        [oracle, oracle, weak], y, pooling="linear", objective="crps"
    )
    assert res_dup.converged is True
    np.testing.assert_allclose(res_dup.weights[2], 0.0, atol=1e-10)
    np.testing.assert_allclose(res_dup.weights[:2].sum(), 1.0, atol=1e-12)
    np.testing.assert_allclose(res_dup.loss, res_dom.loss, atol=1e-12)

    # Member permutation equivariance on strictly distinct members.
    members = [weak, oracle, mid]
    d_a = _hist_from_gaussians(edges, y + rng.normal(0, 0.6, n), 0.7)
    d_b = _hist_from_gaussians(edges, y + rng.normal(0, 0.8, n), 0.9)
    d_c = _hist_from_gaussians(edges, y + rng.normal(0, 0.7, n), 1.1)
    del members
    r_orig = lazy.optimize_weights([d_a, d_b, d_c], y, pooling="linear")
    perm = [2, 0, 1]
    r_perm = lazy.optimize_weights(
        [[d_a, d_b, d_c][i] for i in perm], y, pooling="linear"
    )
    np.testing.assert_allclose(r_perm.weights, r_orig.weights[perm], atol=1e-11)


def test_nominal_class_permutation_invariance_and_ordered_enforcement():
    rng = np.random.default_rng(109)
    classes = np.array(["cat", "dog", "fox"])
    n = 45
    codes = rng.integers(0, 3, size=n)
    y = classes[codes]
    p0 = 0.5 * np.eye(3)[codes] + 0.5 * rng.dirichlet(np.ones(3), size=n)
    p1 = 0.4 * np.eye(3)[codes] + 0.6 * rng.dirichlet(np.ones(3), size=n)
    d0 = distributions.CategoricalDistribution(p0, classes, ordered=False)
    d1 = distributions.CategoricalDistribution(p1, classes, ordered=False)
    perm = np.array([2, 0, 1])
    d1_perm = distributions.CategoricalDistribution(
        p1[:, perm], classes[perm], ordered=False
    )
    r_ref = lazy.optimize_weights([d0, d1], y, pooling="linear")
    r_perm = lazy.optimize_weights([d0, d1_perm], y, pooling="linear")
    np.testing.assert_allclose(r_perm.weights, r_ref.weights, atol=1e-12)
    np.testing.assert_allclose(r_perm.loss, r_ref.loss, atol=1e-12)

    # Ordered mismatch and order mismatch raise ValueError.
    d1_ord = distributions.CategoricalDistribution(p1, classes, ordered=True)
    with pytest.raises(ValueError, match="ordered_"):
        lazy.optimize_weights([d0, d1_ord], y, pooling="linear")
    with pytest.raises(ValueError, match="ordered_"):
        lazy.optimize_weights([d0, d1], y, pooling="linear", ordered=True)
    d0_ord = distributions.CategoricalDistribution(p0, classes, ordered=True)
    d1_ord_perm = distributions.CategoricalDistribution(
        p1[:, perm], classes[perm], ordered=True
    )
    with pytest.raises(ValueError, match="declared class order"):
        lazy.optimize_weights(
            [d0_ord, d1_ord_perm], y, pooling="linear", ordered=True
        )
    # Nominal class-set mismatch raises ValueError.
    d1_other = distributions.CategoricalDistribution(
        p1, np.array(["cat", "dog", "owl"]), ordered=False
    )
    with pytest.raises(ValueError, match="same classes_"):
        lazy.optimize_weights([d0, d1_other], y, pooling="linear")


def test_shrinkage_single_member_single_row_and_single_class():
    rng = np.random.default_rng(113)
    y = rng.normal(0.0, 1.0, size=30)
    edges = np.linspace(-5.0, 5.0, 51)
    d0 = _hist_from_gaussians(edges, y, 0.4)
    d1 = _hist_from_gaussians(edges, y + 1.0, 1.2)
    r0 = lazy.optimize_weights([d0, d1], y, pooling="linear", shrinkage=0.0)
    r_s = lazy.optimize_weights([d0, d1], y, pooling="linear", shrinkage=0.4)
    gram = _pool_weights._linear_crps_native_gram([d0, d1], y)
    pen_c = 0.4 * r0.equal_loss
    w0_exact = float(
        np.clip(
            (gram[1, 1] - gram[0, 1] + pen_c)
            / (gram[0, 0] + gram[1, 1] - 2.0 * gram[0, 1] + 2.0 * pen_c),
            0.0,
            1.0,
        )
    )
    expected_w = np.array([w0_exact, 1.0 - w0_exact], dtype=np.float64)
    np.testing.assert_allclose(r_s.weights, expected_w, atol=1e-12)
    assert r_s.shrinkage == 0.4
    mix_s = distributions.MixtureDistribution([d0, d1], r_s.weights)
    np.testing.assert_allclose(
        r_s.loss, float(mix_s.crps(y).mean()), atol=1e-12
    )
    np.testing.assert_allclose(r_s.equal_loss, r0.equal_loss, atol=1e-12)

    r_inf = lazy.optimize_weights(
        [d0, d1], y, pooling="linear", shrinkage=math.inf
    )
    np.testing.assert_allclose(r_inf.weights, [0.5, 0.5], atol=1e-15)
    assert r_inf.n_iter == 0
    assert r_inf.converged is True
    assert math.isinf(r_inf.shrinkage)
    np.testing.assert_allclose(r_inf.loss, r_inf.equal_loss, atol=1e-15)

    # Single member (M = 1).
    solo = lazy.optimize_weights([d0], y, pooling="linear")
    np.testing.assert_array_equal(solo.weights, [1.0])
    assert solo.n_iter == 0
    assert solo.converged is True
    np.testing.assert_allclose(solo.loss, solo.equal_loss, atol=1e-15)

    # Single row (N = 1) works for every pooling including geometric/quantile.
    for pooling in ("linear", "geometric", "quantile"):
        one = lazy.optimize_weights([d0[0], d1[0]], y[:1], pooling=pooling)
        assert one.n_rows == 1
        assert np.isclose(one.weights.sum(), 1.0, atol=1e-15)

    # Single class (n_classes = 1).
    c_only = distributions.CategoricalDistribution(
        np.ones((5, 1)), np.array(["only"]), ordered=True
    )
    res_1c = lazy.optimize_weights(
        [c_only, c_only], ["only"] * 5, pooling="linear", ordered=True
    )
    assert res_1c.objective == "rps"
    np.testing.assert_allclose(res_1c.loss, 0.0, atol=1e-15)
    res_1c_geo = lazy.optimize_weights(
        [c_only, c_only],
        ["only"] * 5,
        pooling="geometric",
        objective="rps",
        ordered=True,
    )
    assert res_1c_geo.convex is False
    np.testing.assert_allclose(res_1c_geo.loss, 0.0, atol=1e-15)


def test_unseen_labels_and_continuous_atoms():
    classes = np.array(["a", "b"])
    p0 = np.array([[0.8, 0.2], [0.2, 0.8], [0.7, 0.3]])
    p1 = np.array([[0.5, 0.5], [0.5, 0.5], [0.6, 0.4]])
    d0 = distributions.CategoricalDistribution(p0, classes, ordered=True)
    d1 = distributions.CategoricalDistribution(p1, classes, ordered=True)
    y_unseen = ["a", "b", "c"]
    with pytest.raises(ValueError, match="outside the classes"):
        lazy.optimize_weights(
            [d0, d1], y_unseen, pooling="linear", ordered=True
        )
    with (
        pytest.warns(lazy.LazyWarning, match="outside the classes"),
        pytest.raises(ValueError, match="unseen"),
    ):
        lazy.optimize_weights(
            [d0, d1],
            y_unseen,
            pooling="linear",
            objective="rps",
            ordered=True,
            unseen="floor",
        )
    with pytest.warns(lazy.LazyWarning, match="outside the classes"):
        res_u = lazy.optimize_weights(
            [d0, d1],
            y_unseen,
            pooling="linear",
            objective="brier",
            ordered=True,
            unseen="floor",
        )
    p_mix = res_u.weights[0] * p0 + res_u.weights[1] * p1
    with pytest.warns(lazy.LazyWarning, match="outside the classes"):
        expected_b = metrics_lib.brier_score(
            y_unseen, p_mix, classes, unseen="floor"
        )
    np.testing.assert_allclose(res_u.loss, expected_b, atol=1e-12)

    with pytest.warns(lazy.LazyWarning, match="outside the classes"):
        res_ll = lazy.optimize_weights(
            [d0, d1],
            y_unseen,
            pooling="geometric",
            objective="log_loss",
            ordered=True,
            unseen="floor",
        )
    pooled_geo = ensemble._pool_classes(
        [d0, d1], res_ll.weights, "geometric", classes, True
    )
    with pytest.warns(lazy.LazyWarning, match="outside the classes"):
        expected_ll = metrics_lib.log_loss(
            y_unseen, pooled_geo, classes, unseen="floor"
        )
    np.testing.assert_allclose(res_ll.loss, expected_ll, atol=1e-12)

    # Atoms: native linear NLL raises when atom hits truth, allowed otherwise.
    h_atom = distributions.HistogramDistribution(
        np.array([0.0, 1.0, 1.0, 2.0]),
        np.array([[0.2, 0.5, 0.3], [0.3, 0.4, 0.3]]),
    )
    h_smooth = distributions.HistogramDistribution(
        np.array([0.0, 2.0]), np.array([[1.0], [1.0]])
    )
    with pytest.raises(ValueError, match="atom"):
        lazy.optimize_weights(
            [h_atom, h_smooth],
            np.array([1.0, 0.5]),
            pooling="linear",
            objective="nll",
        )
    # Atom away from truth is allowed.
    res_ok = lazy.optimize_weights(
        [h_atom, h_smooth],
        np.array([0.5, 1.5]),
        pooling="linear",
        objective="nll",
    )
    assert res_ok.converged is True
    # Explicit y_grid allows atom at truth.
    grid = grid_lib.Grid.linear(0.0, 2.0, 10, normalization="histogram")
    res_grid = lazy.optimize_weights(
        [h_atom, h_smooth],
        np.array([1.0, 0.5]),
        pooling="linear",
        objective="nll",
        y_grid=grid,
    )
    assert res_grid.converged is True


# -- Error validation --------------------------------------------------------


def test_invalid_inputs_and_unsupported_combinations():
    edges = np.linspace(-3.0, 3.0, 11)
    y = np.array([0.0, 0.5])
    d_cont = _hist_from_gaussians(edges, y, 0.5)
    d_cat = distributions.CategoricalDistribution(
        np.array([[0.7, 0.3], [0.2, 0.8]]), np.array(["a", "b"])
    )

    with pytest.raises(ValueError, match="pooling must be one of"):
        lazy.optimize_weights([d_cont], y, pooling="harmonic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        lazy.optimize_weights([], y, pooling="linear")
    with pytest.raises(ValueError, match="non-empty"):
        lazy.optimize_weights({}, y, pooling="linear")
    with pytest.raises(ValueError, match="str"):
        lazy.optimize_weights("ab", y, pooling="linear")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bytes"):
        lazy.optimize_weights(b"ab", y, pooling="linear")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot mix"):
        lazy.optimize_weights([d_cont, d_cat], y, pooling="linear")  # type: ignore[list-item]
    with pytest.raises(ValueError, match="same number of rows"):
        lazy.optimize_weights([d_cont, d_cont[:1]], y, pooling="linear")
    with pytest.raises(ValueError, match="values"):
        lazy.optimize_weights([d_cont], [0.0], pooling="linear")
    with pytest.raises(ValueError, match="non-finite"):
        lazy.optimize_weights([d_cont], [0.0, np.nan], pooling="linear")
    with pytest.raises(ValueError, match="shrinkage"):
        lazy.optimize_weights([d_cont], y, pooling="linear", shrinkage=-0.1)
    with pytest.raises(ValueError, match="shrinkage"):
        lazy.optimize_weights(
            [d_cont], y, pooling="linear", shrinkage=-math.inf
        )
    with pytest.raises(ValueError, match="shrinkage"):
        lazy.optimize_weights([d_cont], y, pooling="linear", shrinkage=np.nan)
    with pytest.raises(ValueError, match="shrinkage"):
        lazy.optimize_weights([d_cont], y, pooling="linear", shrinkage=True)
    with pytest.raises(ValueError, match="shrinkage"):
        lazy.optimize_weights([d_cont], y, pooling="linear", shrinkage="0.5")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ordered=True"):
        lazy.optimize_weights([d_cont], y, pooling="linear", ordered=True)
    with pytest.raises(ValueError, match="unseen"):
        lazy.optimize_weights([d_cont], y, pooling="linear", unseen="floor")
    with pytest.raises(ValueError, match="quantile"):
        lazy.optimize_weights([d_cat], ["a", "b"], pooling="quantile")
    for bad_obj in ("nll", "log_loss", "brier", "rps"):
        with pytest.raises(ValueError, match="quantile"):
            lazy.optimize_weights(
                [d_cont], y, pooling="quantile", objective=bad_obj
            )
    for bad_obj in ("brier", "log_loss", "rps"):
        with pytest.raises(ValueError, match="classification"):
            lazy.optimize_weights(
                [d_cont], y, pooling="linear", objective=bad_obj
            )
    with pytest.raises(ValueError, match="ordered classes"):
        lazy.optimize_weights(
            [d_cat], ["a", "b"], pooling="linear", objective="rps"
        )
    with pytest.raises(ValueError, match="ordered classes"):
        lazy.optimize_weights(
            [d_cat], ["a", "b"], pooling="linear", objective="crps"
        )
    with pytest.raises(ValueError, match="y_grid"):
        lazy.optimize_weights(
            [d_cat], ["a", "b"], pooling="linear", y_grid=edges
        )
    with pytest.raises(ValueError, match="objective must be one of"):
        lazy.optimize_weights(
            [d_cont], y, pooling="linear", objective="cde_loss"
        )


@pytest.mark.parametrize(
    ("pooling", "objective", "atol"),
    [
        ("linear", "crps", 1e-6),
        ("linear", "nll", 1e-6),
        ("quantile", "crps", 1e-6),
        ("geometric", "nll", 1e-6),
        ("geometric", "crps", 1e-4),
    ],
)
@pytest.mark.parametrize("factor", [1e-9, 1e-3, 1.0, 1e6])
def test_scale_invariance_across_pools_and_objectives(
    pooling, objective, atol, factor
):
    rng = np.random.default_rng(127)
    n = 40
    y = rng.normal(0.0, 1.0, size=n)
    edges = np.linspace(-6.0, 6.0, 61)
    d0 = _hist_from_gaussians(edges, y + rng.normal(0.0, 0.4, n), 0.7)
    d1 = _hist_from_gaussians(edges, y + rng.normal(0.0, 0.6, n), 0.9)
    d2 = _hist_from_gaussians(edges, y + rng.normal(0.0, 0.5, n), 1.2)
    base_grid = (
        None
        if pooling == "linear"
        else grid_lib.Grid.linear(-6.0, 6.0, 60, normalization="histogram")
    )
    ref = lazy.optimize_weights(
        [d0, d1, d2], y, pooling=pooling, objective=objective, y_grid=base_grid
    )
    assert ref.converged is True

    scaled_members = [
        distributions.HistogramDistribution(d.bins * factor, d.masses)
        for d in (d0, d1, d2)
    ]
    scaled_grid = (
        None
        if base_grid is None
        else grid_lib.Grid.from_edges(
            base_grid.edges * factor, normalization=base_grid.normalization
        )
    )
    res = lazy.optimize_weights(
        scaled_members,
        y * factor,
        pooling=pooling,
        objective=objective,
        y_grid=scaled_grid,
    )
    assert res.converged is True
    np.testing.assert_allclose(res.weights, ref.weights, atol=atol)
    if objective == "crps":
        np.testing.assert_allclose(res.loss, ref.loss * factor, rtol=1e-6)
        np.testing.assert_allclose(
            res.equal_loss, ref.equal_loss * factor, rtol=1e-6
        )
    else:
        shift = float(np.log(factor))
        np.testing.assert_allclose(res.loss, ref.loss + shift, atol=1e-6)
        np.testing.assert_allclose(
            res.equal_loss, ref.equal_loss + shift, atol=1e-6
        )


def test_zero_loss_scale_zero_returns_uniform():
    # Pure point masses at y[i] yield exact zero CRPS and zero gradient.
    d_zero = distributions.HistogramDistribution(
        np.array([1.0, 1.0]), np.array([[1.0]])
    )
    res_crps = lazy.optimize_weights(
        [d_zero, d_zero, d_zero],
        np.array([1.0]),
        pooling="linear",
        objective="crps",
    )
    np.testing.assert_allclose(res_crps.weights, np.full(3, 1.0 / 3.0))
    assert res_crps.loss == 0.0
    assert res_crps.equal_loss == 0.0
    assert res_crps.n_iter == 0
    assert res_crps.converged is True

    # Perfect one-hot class forecasts yield zero Brier and zero RPS.
    classes = np.array(["a", "b", "c"])
    onehot = np.eye(3)
    d_nom = distributions.CategoricalDistribution(
        onehot, classes, ordered=False
    )
    res_b = lazy.optimize_weights(
        [d_nom, d_nom], classes, pooling="linear", objective="brier"
    )
    np.testing.assert_allclose(res_b.weights, [0.5, 0.5])
    assert res_b.loss == 0.0
    assert res_b.n_iter == 0
    assert res_b.converged is True

    d_ord = distributions.CategoricalDistribution(onehot, classes, ordered=True)
    res_r = lazy.optimize_weights(
        [d_ord, d_ord], classes, pooling="linear", objective="rps", ordered=True
    )
    np.testing.assert_allclose(res_r.weights, [0.5, 0.5])
    assert res_r.loss == 0.0
    assert res_r.n_iter == 0
    assert res_r.converged is True


# -- LazyEnsembleModel integration tests (750-2) -----------------------------


class _CountingGaussian(base.BaseDensityRegressor):
    """Fake estimator recording fits and optionally varying histogram edges."""

    _fit_log: dict[str, list[np.ndarray]] | None = None

    def __init__(
        self,
        offset: float = 0.0,
        scale: float = 1.0,
        vary_edges: bool = False,
        with_atom: bool = False,
        tag: str = "",
    ):
        self.offset = offset
        self.scale = scale
        self.vary_edges = vary_edges
        self.with_atom = with_atom
        self.tag = tag

    def _fit(self, X, y):
        if self._fit_log is not None:
            self._fit_log.setdefault(self.tag, []).append(
                X.iloc[:, 0].to_numpy(copy=True)
            )
        if self.vary_edges:
            lo = float(np.min(y)) - 3.0
            hi = float(np.max(y)) + 3.0
            edges = np.linspace(lo, hi, 41)
            if self.with_atom:
                atom = round(float(np.median(y)), 3)
                edges = np.sort(np.concatenate([edges, [atom, atom]]))
            self.native_grid_ = grid_lib.Grid.linear(
                lo, hi, 40, normalization="histogram"
            )
            self._edges_ = edges
        else:
            self.native_grid_ = grid_lib.Grid.linear(
                -6.0, 6.0, 80, normalization="histogram"
            )
            self._edges_ = self.native_grid_.edges

    def _predict_distribution(self, X):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        means = self.offset + frame.iloc[:, 0].to_numpy(dtype=float)
        if not self.with_atom:
            return _hist_from_gaussians(self._edges_, means, self.scale)
        edges = self._edges_
        cdf = stats.norm.cdf(edges[None, :], means[:, None], self.scale)
        masses = np.diff(cdf, axis=1)
        atom_idx = int(np.flatnonzero(np.diff(edges) == 0.0)[0])
        masses[:, atom_idx] = 0.1
        masses /= masses.sum(axis=1, keepdims=True)
        return distributions.HistogramDistribution(edges, masses)

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)

    def _default_grid(self):
        return self.native_grid_


class _CountingQuantile(base.BaseDensityRegressor):
    """Fake estimator returning QuantileDistributions with varying levels."""

    def __init__(
        self,
        offset: float = 0.0,
        scale: float = 1.0,
        vary_levels: bool = False,
    ):
        self.offset = offset
        self.scale = scale
        self.vary_levels = vary_levels

    def _fit(self, X, y):
        self.native_grid_ = grid_lib.Grid.linear(
            -6.0, 6.0, 80, normalization="histogram"
        )
        n_q = 9 + (len(y) % 4) if self.vary_levels else 11
        self._quants_ = np.linspace(0.05, 0.95, n_q)

    def _predict_distribution(self, X):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        means = self.offset + frame.iloc[:, 0].to_numpy(dtype=float)
        return _quant_from_gaussians(self._quants_, means, self.scale)

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)

    def _default_grid(self):
        return self.native_grid_


class _CountingClassifier(base.BaseDensityRegressor):
    """Fake classifier recording fits and seen training rows."""

    _fit_log: dict[str, list[np.ndarray]] | None = None

    def __init__(
        self,
        proba_by_key: dict[int, np.ndarray],
        classes: list[str],
        tag: str = "",
    ):
        self.proba_by_key = proba_by_key
        self.classes = classes
        self.tag = tag

    def _fit(self, X, y):
        raise NotImplementedError("classification only")

    def _predict_pdf(self, X, grid):
        raise NotImplementedError("classification only")

    def _fit_classes(self, X, y):
        del y
        if self._fit_log is not None:
            self._fit_log.setdefault(self.tag, []).append(
                X.iloc[:, 0].to_numpy(copy=True)
            )

    def _predict_class_proba(self, X):
        keys = X.iloc[:, 0].to_numpy(dtype=int)
        return np.stack([self.proba_by_key[int(k)] for k in keys], axis=0)


@pytest.mark.parametrize("pooling", ["linear", "geometric", "quantile"])
def test_ensemble_auto_weights_separate_val_matches_oracle_single_fit(
    pooling, monkeypatch
):
    rng = np.random.default_rng(21)
    X_tr = pd.DataFrame({"x": rng.normal(0.0, 1.0, size=40)})
    y_tr = X_tr["x"].to_numpy() + rng.normal(0.0, 0.5, size=40)
    X_va = pd.DataFrame({"x": rng.normal(0.0, 1.0, size=25)})
    y_va = X_va["x"].to_numpy() + 0.1 + rng.normal(0.0, 0.4, size=25)

    log: dict[str, list[np.ndarray]] = {}
    monkeypatch.setattr(_CountingGaussian, "_fit_log", log)
    m0 = _CountingGaussian(offset=0.1, scale=0.6, tag="m0")
    m1 = _CountingGaussian(offset=-0.8, scale=1.2, tag="m1")
    ens = ensemble.LazyEnsembleModel(
        [m0, m1], pooling=pooling, weights="auto", validation=(X_va, y_va)
    )
    ens.fit(X_tr, y_tr)

    # Separate validation fits each member exactly once (no refits).
    assert len(log["m0"]) == 1 and len(log["m1"]) == 1
    assert len(log["m0"][0]) == 40 and len(log["m1"][0]) == 40

    forecasts = {
        name: est.predict_distribution(X_va)
        for name, est in ens.named_estimators_.items()
    }
    opt_grid = None if pooling == "linear" else ens.native_grid_
    ref = lazy.optimize_weights(
        forecasts, y_va, pooling=pooling, y_grid=opt_grid
    )
    np.testing.assert_allclose(ens.weights_, ref.weights, atol=1e-12)
    X_te = pd.DataFrame({"x": rng.normal(0.0, 1.0, size=10)})
    ens_fixed = ensemble.LazyEnsembleModel(
        [
            _CountingGaussian(offset=0.1, scale=0.6),
            _CountingGaussian(offset=-0.8, scale=1.2),
        ],
        pooling=pooling,
        weights=ref.weights,
    ).fit(X_tr, y_tr)
    np.testing.assert_allclose(
        ens.predict_proba(X_te), ens_fixed.predict_proba(X_te), atol=1e-12
    )
    meta = ens.provenance_["weight_learning"]
    assert meta["mode"] == "auto"
    assert meta["objective"] == ref.objective
    assert meta["n_rows"] == 25
    assert meta["converged"] is True
    assert meta["split"]["kind"] == "separate"
    assert meta["split"]["n_splits"] == 0


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("pooling", ["linear", "geometric"])
def test_ensemble_auto_weights_classification_matches_oracle(
    ordered, pooling, monkeypatch
):
    classes = ["low", "mid", "high"]
    rng = np.random.default_rng(31)
    n_tr, n_va = 30, 18
    p0: dict[int, np.ndarray] = {}
    p1: dict[int, np.ndarray] = {}
    y_all = rng.integers(0, 3, size=n_tr + n_va)
    for idx in range(n_tr + n_va):
        onehot = np.eye(3)[y_all[idx]]
        p0[idx] = 0.75 * onehot + 0.25 / 3.0
        p1[idx] = 0.35 * onehot + 0.65 / 3.0
    X_tr = pd.DataFrame({"k": np.arange(n_tr)})
    X_va = pd.DataFrame({"k": np.arange(n_tr, n_tr + n_va)})
    y_tr = pd.Categorical.from_codes(
        y_all[:n_tr], categories=classes, ordered=ordered
    )
    y_va = pd.Categorical.from_codes(
        y_all[n_tr:], categories=classes, ordered=ordered
    )
    log: dict[str, list[np.ndarray]] = {}
    monkeypatch.setattr(_CountingClassifier, "_fit_log", log)
    m0 = _CountingClassifier(p0, classes, tag="c0")
    m1 = _CountingClassifier(p1, classes, tag="c1")
    ens = ensemble.LazyEnsembleModel(
        [m0, m1],
        pooling=pooling,
        weights="auto",
        validation=(X_va, y_va),
        task="classification",
    )
    ens.fit(X_tr, y_tr)
    assert len(log["c0"]) == 1 and len(log["c1"]) == 1
    forecasts = {
        name: est.predict_distribution(X_va)
        for name, est in ens.named_estimators_.items()
    }
    ref = lazy.optimize_weights(
        forecasts, np.asarray(y_va), pooling=pooling, ordered=ordered
    )
    np.testing.assert_allclose(ens.weights_, ref.weights, atol=1e-12)
    X_te = X_va.iloc[:6]
    ens_fixed = ensemble.LazyEnsembleModel(
        [
            _CountingClassifier(p0, classes),
            _CountingClassifier(p1, classes),
        ],
        pooling=pooling,
        weights=ref.weights,
        task="classification",
    ).fit(X_tr, y_tr)
    np.testing.assert_allclose(
        ens.predict_proba(X_te), ens_fixed.predict_proba(X_te), atol=1e-12
    )
    expected_obj = (
        "log_loss"
        if pooling == "geometric"
        else ("rps" if ordered else "brier")
    )
    assert ens.provenance_["weight_learning"]["objective"] == expected_obj


def test_ensemble_oof_varying_histogram_bins_with_atoms_and_quantile_levels():
    rng = np.random.default_rng(41)
    n = 36
    X = pd.DataFrame({"x": rng.normal(0.0, 1.0, size=n)})
    y = X["x"].to_numpy() + rng.normal(0.0, 0.5, size=n)
    folds = [
        (np.arange(12, n), np.arange(0, 12)),
        (
            np.concatenate([np.arange(0, 12), np.arange(24, n)]),
            np.arange(12, 24),
        ),
        (np.arange(0, 24), np.arange(24, n)),
    ]
    # Varying histogram edges including repeated atom edge.
    m0 = _CountingGaussian(
        offset=0.1, scale=0.6, vary_edges=True, with_atom=True
    )
    m1 = _CountingGaussian(
        offset=-0.7, scale=1.1, vary_edges=True, with_atom=False
    )
    ens = ensemble.LazyEnsembleModel(
        [m0, m1], pooling="linear", weights="auto", validation=folds
    )
    ens.fit(X, y)

    # Independent standalone OOF reconstruction using exact union edges.
    d0_parts, d1_parts = [], []
    for tr, va in folds:
        f0 = _CountingGaussian(
            offset=0.1, scale=0.6, vary_edges=True, with_atom=True
        ).fit(X.iloc[tr], y[tr])
        f1 = _CountingGaussian(
            offset=-0.7, scale=1.1, vary_edges=True, with_atom=False
        ).fit(X.iloc[tr], y[tr])
        d0_parts.append(f0.predict_distribution(X.iloc[va]))
        d1_parts.append(f1.predict_distribution(X.iloc[va]))
    u0 = ensemble._union_edges(d0_parts)
    u1 = ensemble._union_edges(d1_parts)
    assert np.any(np.diff(u0) == 0.0)
    d0_all = distributions.concatenate([d.histogramize(u0) for d in d0_parts])
    d1_all = distributions.concatenate([d.histogramize(u1) for d in d1_parts])
    ref = lazy.optimize_weights([d0_all, d1_all], y, pooling="linear")
    np.testing.assert_allclose(ens.weights_, ref.weights, atol=1e-12)

    # Varying QuantileDistribution levels across folds.
    q0 = _CountingQuantile(offset=0.05, scale=0.6, vary_levels=True)
    q1 = _CountingQuantile(offset=-0.8, scale=1.2, vary_levels=True)
    ens_q = ensemble.LazyEnsembleModel(
        [q0, q1], pooling="linear", weights="auto", validation=folds
    )
    ens_q.fit(X, y)
    assert ens_q.provenance_["weight_learning"]["converged"] is True
    assert ens_q.weights_[0] > ens_q.weights_[1]


def test_ensemble_oof_fallback_when_union_exceeds_limit(monkeypatch):
    rng = np.random.default_rng(43)
    X = pd.DataFrame({"x": rng.normal(0.0, 1.0, size=24)})
    y = X["x"].to_numpy() + rng.normal(0.0, 0.4, size=24)
    folds = [
        (np.arange(12, 24), np.arange(0, 12)),
        (np.arange(0, 12), np.arange(12, 24)),
    ]
    monkeypatch.setattr(ensemble, "_EXACT_PPF_MAX_EDGES", 5)
    m0 = _CountingGaussian(offset=0.1, scale=0.6, vary_edges=True)
    m1 = _CountingGaussian(offset=-0.6, scale=1.0, vary_edges=True)
    ens = ensemble.LazyEnsembleModel(
        [m0, m1], pooling="linear", weights="auto", validation=folds
    )
    ens.fit(X, y)
    assert np.isclose(ens.weights_.sum(), 1.0, atol=1e-15)
    assert ens.provenance_["weight_learning"]["converged"] is True


def test_ensemble_timeseries_split_uses_only_covered_rows():
    rng = np.random.default_rng(51)
    n = 40
    X = pd.DataFrame({"x": rng.normal(0.0, 1.0, size=n)})
    y = X["x"].to_numpy() + rng.normal(0.0, 0.5, size=n)
    tscv = model_selection.TimeSeriesSplit(n_splits=3)
    folds = list(tscv.split(X, y))
    covered = np.unique(np.concatenate([va for _, va in folds]))
    assert covered.size < n

    m0 = _CountingGaussian(offset=0.1, scale=0.6)
    m1 = _CountingGaussian(offset=-0.8, scale=1.1)
    ens = ensemble.LazyEnsembleModel(
        [m0, m1], pooling="linear", weights="auto", validation=tscv
    )
    ens.fit(X, y)
    split_meta = ens.provenance_["weight_learning"]["split"]
    assert split_meta["chronological"] is True
    assert split_meta["n_covered"] == int(covered.size)
    assert split_meta["n_uncovered"] == int(n - covered.size)
    assert ens.provenance_["weight_learning"]["n_rows"] == int(covered.size)

    d0 = distributions.concatenate(
        [
            _CountingGaussian(offset=0.1, scale=0.6)
            .fit(X.iloc[tr], y[tr])
            .predict_distribution(X.iloc[va])
            for tr, va in folds
        ]
    )
    d1 = distributions.concatenate(
        [
            _CountingGaussian(offset=-0.8, scale=1.1)
            .fit(X.iloc[tr], y[tr])
            .predict_distribution(X.iloc[va])
            for tr, va in folds
        ]
    )
    ref = lazy.optimize_weights([d0, d1], y[covered], pooling="linear")
    np.testing.assert_allclose(ens.weights_, ref.weights, atol=1e-12)


def test_ensemble_callable_weight_strategy_and_group_kfold(monkeypatch):
    rng = np.random.default_rng(61)
    n = 36
    X = pd.DataFrame({"x": np.arange(n, dtype=float)})
    y = rng.normal(0.0, 1.0, size=n)
    groups = np.arange(n) % 6
    seen_args: list[tuple[list[str], int]] = []

    def strategy(forecasts, y_eval):
        seen_args.append((list(forecasts), int(len(y_eval))))
        return [3.0, 1.0]

    log: dict[str, list[np.ndarray]] = {}
    monkeypatch.setattr(_CountingGaussian, "_fit_log", log)
    m0 = _CountingGaussian(offset=0.0, scale=0.7, tag="m0")
    m1 = _CountingGaussian(offset=0.5, scale=1.0, tag="m1")
    ens = ensemble.LazyEnsembleModel(
        [m0, m1], pooling="linear", weights=strategy, validation=3
    )
    ens.fit(X, y, groups=groups)
    np.testing.assert_allclose(ens.weights_, [0.75, 0.25], atol=1e-15)
    assert seen_args == [(list(ens.named_estimators_), n)]
    assert ens.provenance_["weight_learning"]["mode"] == "callable"
    assert ens.provenance_["weight_learning"]["split"]["grouped"] is True
    # 1 full fit + 3 fold fits per member.
    assert len(log["m0"]) == 4 and len(log["m1"]) == 4
    # Full fit saw all rows; fold fits saw strict subsets with group separation.
    assert len(log["m0"][0]) == n
    for tr_x in log["m0"][1:]:
        tr_idx = tr_x.astype(int)
        va_idx = np.setdiff1d(np.arange(n), tr_idx)
        assert not (set(groups[tr_idx]) & set(groups[va_idx]))


def test_ensemble_defaults_identity_single_member_and_errors(monkeypatch):
    rng = np.random.default_rng(71)
    X = pd.DataFrame({"x": rng.normal(0.0, 1.0, size=24)})
    y = X["x"].to_numpy() + rng.normal(0.0, 0.5, size=24)
    m0 = _CountingGaussian(offset=0.0, scale=0.7)
    m1 = _CountingGaussian(offset=0.4, scale=1.0)

    # Default weights=None and fixed weights keep provenance unchanged.
    ens_eq = ensemble.LazyEnsembleModel([m0, m1], pooling="linear").fit(X, y)
    np.testing.assert_allclose(ens_eq.weights_, [0.5, 0.5], atol=0.0)
    assert "weight_learning" not in ens_eq.provenance_
    ens_fx = ensemble.LazyEnsembleModel(
        [m0, m1], pooling="linear", weights=[2.0, 6.0]
    ).fit(X, y)
    np.testing.assert_allclose(ens_fx.weights_, [0.25, 0.75], atol=0.0)
    assert "weight_learning" not in ens_fx.provenance_

    # Single member with weights="auto" skips K-fold refits.
    single_log: dict[str, list[np.ndarray]] = {}
    monkeypatch.setattr(_CountingGaussian, "_fit_log", single_log)
    ens_one = ensemble.LazyEnsembleModel(
        [_CountingGaussian(tag="only")],
        pooling="linear",
        weights="auto",
        validation=4,
    ).fit(X, y)
    assert len(single_log["only"]) == 1
    np.testing.assert_allclose(ens_one.weights_, [1.0], atol=0.0)
    assert ens_one.provenance_["weight_learning"]["skipped"] == "single_member"

    # Constant target does not crash with learned weights.
    y_const = np.full(len(X), 3.0)
    ens_c = ensemble.LazyEnsembleModel(
        [_CountingGaussian(offset=0.0), _CountingGaussian(offset=1.0)],
        pooling="linear",
        weights="auto",
        validation=3,
    ).fit(X, y_const)
    assert np.isclose(ens_c.weights_.sum(), 1.0, atol=1e-15)

    # Early errors leave fit_count == 0.
    err_log: dict[str, list[np.ndarray]] = {}
    monkeypatch.setattr(_CountingGaussian, "_fit_log", err_log)
    bad_cases = [
        dict(weights="bogus"),
        dict(weights="auto", weight_objective="brier"),
        dict(weights="auto", validation=1),
        dict(
            weights="auto",
            validation=[
                (np.arange(0, 12), np.arange(12, 24)),
                (np.arange(14, 24), np.arange(0, 14)),
            ],
        ),
        dict(weights="auto", validation=(X.iloc[:5], y[:4])),
        dict(weights="auto", validation=(pd.DataFrame({"z": [1.0]}), [1.0])),
    ]
    for kwargs in bad_cases:
        bad = ensemble.LazyEnsembleModel(
            [
                _CountingGaussian(tag="bad"),
                _CountingGaussian(tag="bad"),
            ],
            pooling="linear",
            **kwargs,
        )
        with pytest.raises(ValueError):
            bad.fit(X, y)
    assert err_log == {}

    # Unseen class label in separate validation fails before any member fits.
    cls_log: dict[str, list[np.ndarray]] = {}
    monkeypatch.setattr(_CountingClassifier, "_fit_log", cls_log)
    classes = ["a", "b"]
    probas = {i: np.array([0.7, 0.3]) for i in range(6)}
    Xc = pd.DataFrame({"k": np.arange(6)})
    yc = np.array(["a", "b", "a", "b", "a", "b"])
    bad_cls = ensemble.LazyEnsembleModel(
        [
            _CountingClassifier(probas, classes, tag="bad_c"),
            _CountingClassifier(probas, classes, tag="bad_c"),
        ],
        pooling="linear",
        weights="auto",
        validation=(Xc.iloc[:2], np.array(["a", "unseen"])),
        task="classification",
    )
    with pytest.raises(ValueError):
        bad_cls.fit(Xc, yc)
    assert cls_log == {}


def test_ensemble_clone_params_and_legacy_pickle():
    ens = ensemble.LazyEnsembleModel(
        [_CountingGaussian(offset=0.1), _CountingGaussian(offset=-0.2)],
        pooling="linear",
        weights="auto",
        validation=3,
        weight_objective="crps",
    )
    params = ens.get_params(deep=False)
    assert params["validation"] == 3
    assert params["weight_objective"] == "crps"
    cloned = sklearn_base.clone(ens)
    assert cloned.validation == 3
    assert cloned.weight_objective == "crps"
    cloned.set_params(validation=4, weight_objective="nll")
    assert cloned.validation == 4
    assert cloned.weight_objective == "nll"

    X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 10)})
    y = X["x"].to_numpy()
    fitted = ensemble.LazyEnsembleModel(
        [_CountingGaussian(offset=0.1), _CountingGaussian(offset=-0.2)],
        pooling="linear",
    ).fit(X, y)
    state = fitted.__dict__.copy()
    state.pop("validation")
    state.pop("weight_objective")
    raw = pickle.dumps(fitted)
    restored = pickle.loads(raw)
    restored.__setstate__(state)
    assert restored.validation == 5
    assert restored.weight_objective == "auto"


@pytest.mark.parametrize("pooling", ["linear", "geometric", "quantile"])
def test_ensemble_oof_regression_predictions_match_standalone(pooling):
    rng = np.random.default_rng(81)
    n = 45
    X_tr = pd.DataFrame({"x": rng.normal(0.0, 1.0, size=n)})
    y_tr = X_tr["x"].to_numpy() + rng.normal(0.0, 0.5, size=n)
    X_te = pd.DataFrame({"x": rng.normal(0.0, 1.0, size=12)})
    folds = list(
        model_selection.KFold(n_splits=3, shuffle=True, random_state=0).split(
            X_tr, y_tr
        )
    )
    m0: base.BaseDensityRegressor = (
        _CountingQuantile(offset=0.1, scale=0.6)
        if pooling == "geometric"
        else _CountingGaussian(offset=0.1, scale=0.6)
    )
    m1: base.BaseDensityRegressor = _CountingGaussian(offset=-0.7, scale=1.1)
    ens = ensemble.LazyEnsembleModel(
        [m0, m1],
        pooling=pooling,
        weights="auto",
        validation=3,
        random_state=0,
    ).fit(X_tr, y_tr)

    d0_parts, d1_parts = [], []
    all_va = np.concatenate([va for _, va in folds])
    order = np.argsort(all_va)
    for tr, va in folds:
        f0 = sklearn_base.clone(m0).fit(X_tr.iloc[tr], y_tr[tr])
        f1 = sklearn_base.clone(m1).fit(X_tr.iloc[tr], y_tr[tr])
        d0_parts.append(f0.predict_distribution(X_tr.iloc[va]))
        d1_parts.append(f1.predict_distribution(X_tr.iloc[va]))
    d0 = distributions.concatenate(d0_parts)[order]
    d1 = distributions.concatenate(d1_parts)[order]
    all_grid = ensemble._pool_grid(
        ens.y_range_,
        [ensemble._member_grid(est) for est in ens.estimators_],
        ens.pool_bins,
    )
    opt_grid = None if pooling == "linear" else all_grid
    ref = lazy.optimize_weights(
        [d0, d1], y_tr, pooling=pooling, y_grid=opt_grid
    )
    np.testing.assert_allclose(ens.weights_, ref.weights, atol=1e-12)
    ens_fixed = ensemble.LazyEnsembleModel(
        [m0, m1], pooling=pooling, weights=ref.weights, random_state=0
    ).fit(X_tr, y_tr)
    np.testing.assert_allclose(
        ens.predict_proba(X_te), ens_fixed.predict_proba(X_te), atol=1e-12
    )


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("pooling", ["linear", "geometric"])
@pytest.mark.parametrize("grouped", [False, True])
def test_ensemble_oof_classification_predictions_match_standalone(
    ordered, pooling, grouped
):
    classes = ["low", "mid", "high"]
    rng = np.random.default_rng(83)
    n = 36
    groups = np.arange(n) % 6 if grouped else None
    y_codes = np.arange(n) % 3
    rng.shuffle(y_codes)
    p0: dict[int, np.ndarray] = {}
    p1: dict[int, np.ndarray] = {}
    for idx in range(n):
        oh = np.eye(3)[y_codes[idx]]
        p0[idx] = 0.72 * oh + 0.28 / 3.0
        p1[idx] = 0.30 * oh + 0.70 / 3.0
    X = pd.DataFrame({"k": np.arange(n)})
    y = pd.Categorical.from_codes(y_codes, categories=classes, ordered=ordered)
    m0 = _CountingClassifier(p0, classes)
    m1 = _CountingClassifier(p1, classes)
    ens = ensemble.LazyEnsembleModel(
        [m0, m1],
        pooling=pooling,
        weights="auto",
        validation=3,
        random_state=0,
        task="classification",
    ).fit(X, y, groups=groups)
    splitter = (
        model_selection.StratifiedGroupKFold(
            n_splits=3, shuffle=True, random_state=0
        )
        if grouped
        else model_selection.StratifiedKFold(
            n_splits=3, shuffle=True, random_state=0
        )
    )
    folds = list(splitter.split(X, y_codes, groups))
    all_va = np.concatenate([va for _, va in folds])
    order = np.argsort(all_va)
    d0 = distributions.concatenate(
        [
            _CountingClassifier(p0, classes)
            .fit(X.iloc[tr], y[tr])
            .predict_distribution(X.iloc[va])
            for tr, va in folds
        ]
    )[order]
    d1 = distributions.concatenate(
        [
            _CountingClassifier(p1, classes)
            .fit(X.iloc[tr], y[tr])
            .predict_distribution(X.iloc[va])
            for tr, va in folds
        ]
    )[order]
    ref = lazy.optimize_weights(
        [d0, d1], np.asarray(y), pooling=pooling, ordered=ordered
    )
    np.testing.assert_allclose(ens.weights_, ref.weights, atol=1e-12)
    ens_fixed = ensemble.LazyEnsembleModel(
        [m0, m1],
        pooling=pooling,
        weights=ref.weights,
        random_state=0,
        task="classification",
    ).fit(X, y)
    np.testing.assert_allclose(
        ens.predict_proba(X.iloc[:8]),
        ens_fixed.predict_proba(X.iloc[:8]),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("pooling", "objective", "convex"),
    [
        ("linear", "nll", True),
        ("geometric", "crps", False),
    ],
)
def test_ensemble_explicit_weight_objective_regression(
    pooling, objective, convex
):
    rng = np.random.default_rng(89)
    X_tr = pd.DataFrame({"x": rng.normal(0.0, 1.0, size=30)})
    y_tr = X_tr["x"].to_numpy() + rng.normal(0.0, 0.5, size=30)
    X_va = pd.DataFrame({"x": rng.normal(0.0, 1.0, size=20)})
    y_va = X_va["x"].to_numpy() + rng.normal(0.0, 0.5, size=20)
    ens = ensemble.LazyEnsembleModel(
        [
            _CountingGaussian(offset=0.1, scale=0.6),
            _CountingGaussian(offset=-0.6, scale=1.2),
        ],
        pooling=pooling,
        weights="auto",
        weight_objective=objective,
        validation=(X_va, y_va),
    ).fit(X_tr, y_tr)
    forecasts = {
        name: est.predict_distribution(X_va)
        for name, est in ens.named_estimators_.items()
    }
    opt_grid = None if pooling == "linear" else ens.native_grid_
    ref = lazy.optimize_weights(
        forecasts, y_va, pooling=pooling, objective=objective, y_grid=opt_grid
    )
    np.testing.assert_allclose(ens.weights_, ref.weights, atol=1e-12)
    meta = ens.provenance_["weight_learning"]
    assert meta["objective"] == objective
    assert meta["convex"] is convex


@pytest.mark.parametrize(
    ("pooling", "objective", "ordered", "convex"),
    [
        ("linear", "log_loss", False, True),
        ("geometric", "brier", False, False),
        ("geometric", "rps", True, False),
    ],
)
def test_ensemble_explicit_weight_objective_classification(
    pooling, objective, ordered, convex
):
    classes = ["low", "mid", "high"]
    rng = np.random.default_rng(91)
    y_codes = rng.integers(0, 3, size=30)
    p0 = {i: 0.7 * np.eye(3)[y_codes[i]] + 0.1 for i in range(30)}
    p1 = {i: 0.4 * np.eye(3)[y_codes[i]] + 0.2 for i in range(30)}
    X_tr = pd.DataFrame({"k": np.arange(18)})
    X_va = pd.DataFrame({"k": np.arange(18, 30)})
    y_tr = pd.Categorical.from_codes(
        y_codes[:18], categories=classes, ordered=ordered
    )
    y_va = pd.Categorical.from_codes(
        y_codes[18:], categories=classes, ordered=ordered
    )
    ens = ensemble.LazyEnsembleModel(
        [
            _CountingClassifier(p0, classes),
            _CountingClassifier(p1, classes),
        ],
        pooling=pooling,
        weights="auto",
        weight_objective=objective,
        validation=(X_va, y_va),
        task="classification",
    ).fit(X_tr, y_tr)
    forecasts = {
        name: est.predict_distribution(X_va)
        for name, est in ens.named_estimators_.items()
    }
    ref = lazy.optimize_weights(
        forecasts,
        np.asarray(y_va),
        pooling=pooling,
        objective=objective,
        ordered=ordered,
    )
    np.testing.assert_allclose(ens.weights_, ref.weights, atol=1e-12)
    meta = ens.provenance_["weight_learning"]
    assert meta["objective"] == objective
    assert meta["convex"] is convex


def test_ensemble_edge_specs_and_invalid_callable(monkeypatch):
    rng = np.random.default_rng(97)
    n = 30
    X = pd.DataFrame({"x": rng.normal(0.0, 1.0, size=n)})
    y = X["x"].to_numpy() + rng.normal(0.0, 0.5, size=n)

    # Duplicate members receive symmetric weights and unique names.
    dup = _CountingGaussian(offset=0.2, scale=0.8)
    ens_dup = ensemble.LazyEnsembleModel(
        [dup, dup], pooling="linear", weights="auto", validation=3
    ).fit(X, y)
    assert len(ens_dup.named_estimators_) == 2
    np.testing.assert_allclose(ens_dup.weights_, [0.5, 0.5], atol=1e-12)

    # One-shot generator is consumed once and reused across members.
    folds = [
        (np.arange(15, n), np.arange(0, 15)),
        (np.arange(0, 15), np.arange(15, n)),
    ]
    ens_gen = ensemble.LazyEnsembleModel(
        [_CountingGaussian(offset=0.1), _CountingGaussian(offset=-0.5)],
        pooling="linear",
        weights="auto",
        validation=((tr, va) for tr, va in folds),
    ).fit(X, y)
    assert ens_gen.provenance_["weight_learning"]["n_rows"] == n

    # Holdout 1-D index array and boolean mask.
    idx_hold = np.arange(0, 10)
    mask_hold = np.arange(n) < 10
    ens_idx = ensemble.LazyEnsembleModel(
        [_CountingGaussian(offset=0.1), _CountingGaussian(offset=-0.5)],
        pooling="linear",
        weights="auto",
        validation=idx_hold,
    ).fit(X, y)
    ens_mask = ensemble.LazyEnsembleModel(
        [_CountingGaussian(offset=0.1), _CountingGaussian(offset=-0.5)],
        pooling="linear",
        weights="auto",
        validation=mask_hold,
    ).fit(X, y)
    np.testing.assert_allclose(ens_idx.weights_, ens_mask.weights_, atol=1e-15)
    assert ens_idx.provenance_["weight_learning"]["n_rows"] == 10

    # Callable returning invalid weights raises ValueError.
    for bad_w in ([-1.0, 2.0], [np.nan, 1.0], [0.0, 0.0], [1.0, 2.0, 3.0]):
        bad = ensemble.LazyEnsembleModel(
            [_CountingGaussian(), _CountingGaussian()],
            pooling="linear",
            weights=lambda _f, _y, out=bad_w: out,
            validation=2,
        )
        with pytest.raises(ValueError):
            bad.fit(X, y)

    # Reversed ordered Categorical in separate validation fails pre-fit.
    cls_log: dict[str, list[np.ndarray]] = {}
    monkeypatch.setattr(_CountingClassifier, "_fit_log", cls_log)
    classes = ["low", "mid", "high"]
    probas = {i: np.array([0.6, 0.3, 0.1]) for i in range(6)}
    Xc = pd.DataFrame({"k": np.arange(6)})
    yc = pd.Categorical.from_codes(
        [0, 1, 2, 0, 1, 2], categories=classes, ordered=True
    )
    y_bad = pd.Categorical(
        ["low", "high"], categories=list(reversed(classes)), ordered=True
    )
    bad_ord = ensemble.LazyEnsembleModel(
        [
            _CountingClassifier(probas, classes, tag="o"),
            _CountingClassifier(probas, classes, tag="o"),
        ],
        pooling="linear",
        weights="auto",
        validation=(Xc.iloc[:2], y_bad),
        task="classification",
    )
    with pytest.raises(ValueError, match="ordered categories"):
        bad_ord.fit(Xc, yc)
    assert cls_log == {}

    # Early _check_task_support validates weight_objective.
    bad_obj = ensemble.LazyEnsembleModel(
        [_CountingGaussian(), _CountingGaussian()],
        pooling="linear",
        weights="auto",
        weight_objective="brier",
    )
    with pytest.raises(ValueError, match="classification"):
        bad_obj._check_task_support("regression")


def test_ensemble_metadata_routing_non_consuming_and_opted_out_pipeline(
    monkeypatch,
):
    rng = np.random.default_rng(101)
    n = 36
    X = pd.DataFrame(
        {
            "x": rng.normal(0.0, 1.0, size=n),
            "curve": [rng.normal(size=(1, 1, 4)) for _ in range(n)],
        }
    )
    X_num = X[["x"]]
    y = X["x"].to_numpy() + rng.normal(0.0, 0.5, size=n)
    groups = np.arange(n) % 6

    orig_tab_fit_transform = lazy.Tabularizer.fit_transform
    tab_groups: list[bool] = []

    def spy_tab_fit_transform(self, X_in, y_in=None, groups=None):
        tab_groups.append(groups is not None)
        return orig_tab_fit_transform(self, X_in, y_in, groups=groups)

    monkeypatch.setattr(
        lazy.Tabularizer, "fit_transform", spy_tab_fit_transform
    )

    pipe_scaler = lazy.make_pipeline(
        preprocessing.StandardScaler(), _CountingGaussian(offset=0.1, scale=0.7)
    )
    with sklearn.config_context(enable_metadata_routing=True):
        tab_off = lazy.Tabularizer(
            {"curve": lazy.image.Pixels(size=1, n_channels=4)},
            n_columns=2,
            table="reduce",
            reducer="pls",
            statistics=False,
            random_state=0,
        ).set_fit_request(groups=False)
        pipe_tab_off = lazy.make_pipeline(
            tab_off, _CountingGaussian(offset=-0.2, scale=0.9)
        )
        ens_scaler = ensemble.LazyEnsembleModel(
            [pipe_scaler, _CountingGaussian(offset=-0.4, scale=1.0)],
            pooling="linear",
            weights="auto",
            validation=3,
        ).fit(X_num, y, groups=groups)
        assert ens_scaler.provenance_["weight_learning"]["split"]["grouped"]

        ens_off = ensemble.LazyEnsembleModel(
            [pipe_tab_off, pipe_tab_off],
            pooling="linear",
            weights="auto",
            validation=3,
        ).fit(X, y, groups=groups)
        assert ens_off.provenance_["weight_learning"]["split"]["grouped"]
    assert len(tab_groups) == 8 and not any(tab_groups)


def test_ensemble_classification_missing_fold_class_fails_before_fit(
    monkeypatch,
):
    classes = ["a", "b", "rare"]
    # Case A: single-row rare class with default 5-fold CV.
    y_single = np.array(["a"] * 10 + ["b"] * 10 + ["rare"])
    X_single = pd.DataFrame({"k": np.arange(len(y_single))})
    probas_a = {i: np.array([0.5, 0.3, 0.2]) for i in range(len(y_single) + 3)}
    log_a: dict[str, list[np.ndarray]] = {}
    monkeypatch.setattr(_CountingClassifier, "_fit_log", log_a)
    ens_a = ensemble.LazyEnsembleModel(
        [
            _CountingClassifier(probas_a, classes, tag="a0"),
            _CountingClassifier(probas_a, classes, tag="a1"),
        ],
        pooling="linear",
        weights="auto",
        validation=5,
        task="classification",
    )
    with pytest.raises(ValueError) as exc_a:
        ens_a.fit(X_single, y_single)
    msg_a = str(exc_a.value)
    assert "class(es) 'rare' (1 row)" in msg_a
    assert "np.str_" not in msg_a
    assert "merge or drop" in msg_a
    assert "validation=(X_val, y_val)" in msg_a
    assert "fixed weights" in msg_a
    assert log_a == {}

    # Same single-row data fits cleanly with equal weights or separate val.
    ens_eq = ensemble.LazyEnsembleModel(
        [
            _CountingClassifier(probas_a, classes),
            _CountingClassifier(probas_a, classes),
        ],
        pooling="linear",
        task="classification",
    ).fit(X_single, y_single)
    np.testing.assert_allclose(ens_eq.weights_, [0.5, 0.5], atol=0.0)
    X_va = pd.DataFrame({"k": np.arange(len(y_single), len(y_single) + 3)})
    y_va = np.array(["a", "b", "rare"])
    ens_sep = ensemble.LazyEnsembleModel(
        [
            _CountingClassifier(probas_a, classes, tag="s0"),
            _CountingClassifier(probas_a, classes, tag="s1"),
        ],
        pooling="linear",
        weights="auto",
        validation=(X_va, y_va),
        task="classification",
    ).fit(X_single, y_single)
    assert len(log_a["s0"]) == 1 and len(log_a["s1"]) == 1
    assert np.isclose(ens_sep.weights_.sum(), 1.0, atol=1e-15)

    # Case B: rare class confined to one group (2 rows) with GroupKFold.
    y_grp = np.array(["a", "b", "a", "b"] * 3 + ["rare", "rare"])
    groups = np.repeat(np.arange(7), 2)
    X_grp = pd.DataFrame({"k": np.arange(len(y_grp))})
    probas_b = {i: np.array([0.4, 0.4, 0.2]) for i in range(len(y_grp))}
    log_b: dict[str, list[np.ndarray]] = {}
    monkeypatch.setattr(_CountingClassifier, "_fit_log", log_b)
    for val in (model_selection.GroupKFold(n_splits=3), 3):
        ens_b = ensemble.LazyEnsembleModel(
            [
                _CountingClassifier(probas_b, classes, tag="b0"),
                _CountingClassifier(probas_b, classes, tag="b1"),
            ],
            pooling="linear",
            weights="auto",
            validation=val,
            task="classification",
        )
        with pytest.raises(ValueError) as exc_b:
            ens_b.fit(X_grp, y_grp, groups=groups)
        assert "'rare'" in str(exc_b.value)
        assert "np.str_" not in str(exc_b.value)
        assert "2 rows" in str(exc_b.value)
        assert log_b == {}

    # Case C: custom (train, val) fold omitting a class from training.
    y_cust = np.array(["a", "a", "b", "b", "rare", "rare"])
    X_cust = pd.DataFrame({"k": np.arange(6)})
    folds_cust = [
        (np.array([0, 1, 2, 3]), np.array([4, 5])),
        (np.array([2, 3, 4, 5]), np.array([0, 1])),
    ]
    log_c: dict[str, list[np.ndarray]] = {}
    monkeypatch.setattr(_CountingClassifier, "_fit_log", log_c)
    ens_c = ensemble.LazyEnsembleModel(
        [
            _CountingClassifier(probas_b, classes, tag="c0"),
            _CountingClassifier(probas_b, classes, tag="c1"),
        ],
        pooling="linear",
        weights="auto",
        validation=folds_cust,
        task="classification",
    )
    with pytest.raises(ValueError) as exc_c:
        ens_c.fit(X_cust, y_cust)
    assert "'rare'" in str(exc_c.value)
    assert "np.str_" not in str(exc_c.value)
    assert "2 rows" in str(exc_c.value)
    assert log_c == {}


class _ProvenanceCountingGaussian(_FixedGaussian):
    """Fake regressor recording every ``fit`` call by tag."""

    _fit_log: dict[str, int] = {}

    def __init__(self, offset: float = 0.0, scale: float = 1.0, tag: str = ""):
        super().__init__(offset=offset, scale=scale)
        self.tag = tag

    def _fit(self, X, y):
        self._fit_log[self.tag] = self._fit_log.get(self.tag, 0) + 1
        super()._fit(X, y)


def test_weight_provenance_exact_fit_and_refit_counts(monkeypatch):
    rng = np.random.default_rng(7)
    n = 30
    x = rng.normal(size=n)
    X = pd.DataFrame({"x": x})
    y = x + 0.1 * rng.normal(size=n)
    X_val = pd.DataFrame({"x": rng.normal(size=10)})
    y_val = X_val["x"].to_numpy() + 0.1 * rng.normal(size=10)

    def _members(n_mem: int) -> list[_ProvenanceCountingGaussian]:
        return [
            _ProvenanceCountingGaussian(
                offset=0.2 * i, scale=0.5 + 0.5 * i, tag=f"m{i}"
            )
            for i in range(n_mem)
        ]

    # Equal weights: M fits, 0 refits, no weight_learning summary.
    log: dict[str, int] = {}
    monkeypatch.setattr(_ProvenanceCountingGaussian, "_fit_log", log)
    eq = ensemble.LazyEnsembleModel(_members(2), pooling="linear").fit(X, y)
    wp_eq = eq.weight_provenance_
    assert wp_eq.mode == "equal"
    assert (wp_eq.member_fits, wp_eq.refits) == (2, 0)
    assert sum(log.values()) == 2
    assert wp_eq.folds == () and wp_eq.split is None
    assert "weight_learning" not in eq.provenance_

    # K=3 out-of-fold auto: K*M + M = 8 fits, M = 2 refits, read-only folds.
    log = {}
    monkeypatch.setattr(_ProvenanceCountingGaussian, "_fit_log", log)
    oof = ensemble.LazyEnsembleModel(
        _members(2), pooling="linear", weights="auto", validation=3
    ).fit(X, y)
    wp_oof = oof.weight_provenance_
    assert wp_oof.mode == "auto"
    assert (wp_oof.member_fits, wp_oof.refits) == (8, 2)
    assert sum(log.values()) == 8
    assert len(wp_oof.folds) == 3 and wp_oof.split is not None
    assert wp_oof.split.n_splits == 3
    for tr, va in wp_oof.folds:
        assert not tr.flags.writeable and not va.flags.writeable

    # Separate holdout: M fits, 0 refits, empty folds.
    log = {}
    monkeypatch.setattr(_ProvenanceCountingGaussian, "_fit_log", log)
    sep = ensemble.LazyEnsembleModel(
        _members(2),
        pooling="linear",
        weights="auto",
        validation=(X_val, y_val),
    ).fit(X, y)
    wp_sep = sep.weight_provenance_
    assert (wp_sep.member_fits, wp_sep.refits) == (2, 0)
    assert sum(log.values()) == 2
    assert wp_sep.folds == () and wp_sep.fold_member_losses == ()

    # Single member with weights="auto": 1 fit, 0 refits, skipped.
    log = {}
    monkeypatch.setattr(_ProvenanceCountingGaussian, "_fit_log", log)
    one = ensemble.LazyEnsembleModel(
        _members(1), pooling="linear", weights="auto", validation=3
    ).fit(X, y)
    wp_one = one.weight_provenance_
    assert (wp_one.member_fits, wp_one.refits) == (1, 0)
    assert sum(log.values()) == 1
    assert wp_one.skipped == "single_member"

    # Callable weights with K=3 OOF: K*M + M = 8 fits, M = 2 refits.
    log = {}
    monkeypatch.setattr(_ProvenanceCountingGaussian, "_fit_log", log)
    call_ens = ensemble.LazyEnsembleModel(
        _members(2),
        pooling="linear",
        weights=lambda forecasts, y_eval: [0.3, 0.7],
        validation=3,
    ).fit(X, y)
    wp_call = call_ens.weight_provenance_
    assert wp_call.mode == "callable"
    assert (wp_call.member_fits, wp_call.refits) == (8, 2)
    assert sum(log.values()) == 8


@pytest.mark.parametrize(
    ("pooling", "objective", "expected_obj", "expected_convex"),
    [
        ("linear", "auto", "crps", True),
        ("geometric", "auto", "nll", True),
        ("geometric", "crps", "crps", False),
    ],
)
def test_weight_provenance_regression_losses_match_evaluate_oracle(
    pooling, objective, expected_obj, expected_convex
):
    rng = np.random.default_rng(11)
    n = 30
    x = rng.normal(size=n)
    X = pd.DataFrame({"x": x})
    y = x + 0.15 * rng.normal(size=n)
    members = [
        _FixedGaussian(offset=0.0, scale=0.35),
        _FixedGaussian(offset=0.8, scale=0.9),
    ]
    ens = ensemble.LazyEnsembleModel(
        members,
        pooling=pooling,
        weights="auto",
        weight_objective=objective,
        validation=3,
    ).fit(X, y)
    wp = ens.weight_provenance_
    assert wp.objective == expected_obj
    assert wp.convex is expected_convex
    if expected_convex:
        assert wp.learned_loss is not None and wp.equal_loss is not None
        assert wp.learned_loss <= wp.equal_loss + 1e-12

    opt_grid = (
        ensemble._pool_grid(
            ens.y_range_,
            [m._default_grid() for m in ens.estimators_],
            ens.pool_bins,
        )
        if pooling == "geometric"
        else None
    )
    eval_grid = opt_grid if expected_obj == "nll" else None
    names = list(ens.named_estimators_)
    fold_sizes = np.array([len(va) for _, va in wp.folds], dtype=np.float64)
    all_va = np.concatenate([va for _, va in wp.folds])
    order = np.argsort(all_va)
    for name, est in zip(names, ens.estimators_, strict=True):
        fold_dists = [
            est.predict_distribution(X.iloc[va]) for _, va in wp.folds
        ]
        for fi, ((_, va), dist) in enumerate(
            zip(wp.folds, fold_dists, strict=True)
        ):
            scored = (
                ensemble._pool([dist], np.array([1.0]), "geometric", opt_grid)
                if pooling == "geometric"
                else dist
            )
            oracle_f = float(
                metrics_lib.evaluate(
                    y[va], scored, metrics=expected_obj, y_grid=eval_grid
                ).iloc[0][expected_obj]
            )
            assert abs(wp.fold_member_losses[fi][name] - oracle_f) <= 1e-12
        oof_dist = distributions.concatenate(fold_dists)[order]
        scored_all = (
            ensemble._pool([oof_dist], np.array([1.0]), "geometric", opt_grid)
            if pooling == "geometric"
            else oof_dist
        )
        oracle_all = float(
            metrics_lib.evaluate(
                y[all_va[order]],
                scored_all,
                metrics=expected_obj,
                y_grid=eval_grid,
            ).iloc[0][expected_obj]
        )
        assert abs(wp.member_losses[name] - oracle_all) <= 1e-12
        wmean = float(
            np.average(
                [fl[name] for fl in wp.fold_member_losses], weights=fold_sizes
            )
        )
        assert abs(wmean - wp.member_losses[name]) <= 1e-12


@pytest.mark.parametrize(
    ("pooling", "ordered", "expected_obj"),
    [
        ("linear", False, "brier"),
        ("geometric", False, "log_loss"),
        ("linear", True, "rps"),
    ],
)
def test_weight_provenance_classification_losses_match_evaluate_oracle(
    pooling, ordered, expected_obj
):
    classes = ["c0", "c1", "c2"]
    n = 18
    X = pd.DataFrame({"k": np.arange(n)})
    codes = np.array([0, 1, 2] * 6)
    y = pd.Categorical.from_codes(codes, categories=classes, ordered=ordered)
    p_good = {
        i: (
            np.array([0.8, 0.15, 0.05])
            if codes[i] == 0
            else (
                np.array([0.1, 0.8, 0.1])
                if codes[i] == 1
                else np.array([0.05, 0.15, 0.8])
            )
        )
        for i in range(n)
    }
    p_weak = {i: np.array([0.4, 0.3, 0.3]) for i in range(n)}
    ens = ensemble.LazyEnsembleModel(
        [
            _FixedClassifier(p_good, classes),
            _FixedClassifier(p_weak, classes),
        ],
        pooling=pooling,
        weights="auto",
        validation=3,
        task="classification",
    ).fit(X, y)
    wp = ens.weight_provenance_
    assert wp.objective == expected_obj
    assert wp.convex is True
    assert wp.learned_loss is not None and wp.equal_loss is not None
    assert wp.learned_loss <= wp.equal_loss + 1e-12

    all_va = np.concatenate([va for _, va in wp.folds])
    order = np.argsort(all_va)
    fold_sizes = np.array([len(va) for _, va in wp.folds], dtype=np.float64)
    for name, est in zip(ens.named_estimators_, ens.estimators_, strict=True):
        fold_dists = [
            est.predict_distribution(X.iloc[va]) for _, va in wp.folds
        ]
        for fi, ((_, va), dist) in enumerate(
            zip(wp.folds, fold_dists, strict=True)
        ):
            oracle_f = float(
                metrics_lib.evaluate(y[va], dist, metrics=expected_obj).iloc[0][
                    expected_obj
                ]
            )
            assert abs(wp.fold_member_losses[fi][name] - oracle_f) <= 1e-12
        oof_dist = distributions.concatenate(fold_dists)[order]
        oracle_all = float(
            metrics_lib.evaluate(
                y[all_va[order]], oof_dist, metrics=expected_obj
            ).iloc[0][expected_obj]
        )
        assert abs(wp.member_losses[name] - oracle_all) <= 1e-12
        wmean = float(
            np.average(
                [fl[name] for fl in wp.fold_member_losses], weights=fold_sizes
            )
        )
        assert abs(wmean - wp.member_losses[name]) <= 1e-12


def test_weight_provenance_json_summary_and_pickle_round_trip():
    rng = np.random.default_rng(19)
    n = 24
    x = rng.normal(size=n)
    X = pd.DataFrame({"x": x})
    y = x + 0.1 * rng.normal(size=n)
    ens = ensemble.LazyEnsembleModel(
        [
            _FixedGaussian(offset=0.0, scale=0.4),
            _FixedGaussian(offset=0.5, scale=0.8),
        ],
        pooling="linear",
        weights="auto",
        validation=3,
    ).fit(X, y)
    summary = ens.provenance_["weight_learning"]
    dumped = json.loads(json.dumps(summary))
    wp = ens.weight_provenance_
    assert dumped["mode"] == wp.mode
    assert dumped["objective"] == wp.objective
    assert dumped["member_losses"] == wp.member_losses
    assert dumped["member_fits"] == wp.member_fits
    assert dumped["refits"] == wp.refits
    assert dumped["loss"] == wp.learned_loss
    assert dumped["equal_loss"] == wp.equal_loss

    restored = pickle.loads(pickle.dumps(ens))
    rwp = restored.weight_provenance_
    assert rwp.mode == wp.mode
    assert rwp.objective == wp.objective
    assert rwp.member_losses == wp.member_losses
    assert rwp.fold_member_losses == wp.fold_member_losses
    assert (rwp.member_fits, rwp.refits) == (wp.member_fits, wp.refits)
    assert len(rwp.folds) == len(wp.folds)
    for (tr_a, va_a), (tr_b, va_b) in zip(rwp.folds, wp.folds, strict=True):
        np.testing.assert_array_equal(tr_a, tr_b)
        np.testing.assert_array_equal(va_a, va_b)
        assert not tr_a.flags.writeable and not va_a.flags.writeable
    assert restored.provenance_["weight_learning"] == summary


# -- Scale-aware shrinkage (#751) --------------------------------------------


def _exact_qp_2(gram: np.ndarray, pen_c: float) -> np.ndarray:
    denom = float(gram[0, 0] + gram[1, 1] - 2.0 * gram[0, 1] + 2.0 * pen_c)
    w0 = float(np.clip((gram[1, 1] - gram[0, 1] + pen_c) / denom, 0.0, 1.0))
    return np.array([w0, 1.0 - w0], dtype=np.float64)


def _exact_kkt_active_solve(
    gram: np.ndarray, pen_c: float, active: np.ndarray
) -> np.ndarray:
    m = gram.shape[0]
    u = np.full(m, 1.0 / float(m), dtype=np.float64)
    k = active.size
    mat = np.zeros((k + 1, k + 1), dtype=np.float64)
    mat[:k, :k] = gram[np.ix_(active, active)] + pen_c * np.eye(
        k, dtype=np.float64
    )
    mat[:k, k] = -1.0
    mat[k, :k] = 1.0
    rhs = np.concatenate([pen_c * u[active], [1.0]])
    return np.linalg.solve(mat, rhs)[:k]


def _brentq_2_member(eval_fn, pen_c: float) -> np.ndarray:
    def dphi(t: float) -> float:
        w = np.array([t, 1.0 - t], dtype=np.float64)
        _, g, _ = eval_fn(w, False)
        return float(g[0] - g[1] + 4.0 * pen_c * (t - 0.5))

    if dphi(0.0) >= 0.0:
        return np.array([0.0, 1.0], dtype=np.float64)
    if dphi(1.0) <= 0.0:
        return np.array([1.0, 0.0], dtype=np.float64)
    w0 = float(optimize.brentq(dphi, 0.0, 1.0, xtol=1e-14, rtol=1e-14))
    return np.array([w0, 1.0 - w0], dtype=np.float64)


def test_shrinkage_linear_exact_2_and_3_member_oracles():
    rng = np.random.default_rng(751)
    y = rng.normal(0.0, 1.0, size=40)
    edges = np.linspace(-5.0, 5.0, 41)
    grid = grid_lib.Grid.from_edges(edges, normalization="histogram")
    d0 = _hist_from_gaussians(edges, y + 0.05, 0.45)
    d1 = _hist_from_gaussians(edges, y + 0.75, 1.05)
    d2 = _hist_from_gaussians(edges, y - 0.40, 0.70)
    d_bad = _hist_from_gaussians(edges, y + 2.8, 1.8)

    classes = np.array(["a", "b", "c"])
    yc = rng.choice(classes, size=50)
    idx = np.searchsorted(classes, yc)
    base_p = np.full((50, 3), 0.1)
    base_p[np.arange(50), idx] = 0.8
    p0 = 0.75 * base_p + 0.25 * rng.dirichlet([1.0, 1.0, 1.0], size=50)
    p1 = 0.45 * base_p + 0.55 * rng.dirichlet([1.0, 1.0, 1.0], size=50)
    p_bad = np.roll(base_p, shift=1, axis=1)
    c0 = distributions.CategoricalDistribution(p0, classes, ordered=True)
    c1 = distributions.CategoricalDistribution(p1, classes, ordered=True)
    c_bad = distributions.CategoricalDistribution(p_bad, classes, ordered=True)
    c2 = distributions.CategoricalDistribution(
        0.60 * base_p + 0.40 * rng.dirichlet([1.0, 1.0, 1.0], size=50),
        classes,
        ordered=True,
    )
    codes = np.searchsorted(classes, yc)

    cases = [
        (
            "crps_native",
            [d0, d1],
            [d0, d1, d2],
            [d0, d_bad],
            y,
            "linear",
            "crps",
            None,
            False,
            _pool_weights._linear_crps_native_gram([d0, d1], y),
            _pool_weights._linear_crps_native_gram([d0, d1, d2], y),
            _pool_weights._linear_crps_native_gram([d0, d_bad], y),
            True,
        ),
        (
            "crps_grid",
            [d0, d1],
            [d0, d1, d2],
            [d0, d_bad],
            y,
            "linear",
            "crps",
            grid,
            False,
            _pool_weights._linear_crps_grid_gram([d0, d1], y, grid),
            _pool_weights._linear_crps_grid_gram([d0, d1, d2], y, grid),
            _pool_weights._linear_crps_grid_gram([d0, d_bad], y, grid),
            True,
        ),
        (
            "brier",
            [c0, c1],
            [c0, c1, c2],
            [c0, c_bad],
            yc,
            "linear",
            "brier",
            None,
            False,
            _pool_weights._linear_brier_gram(np.stack([p0, p1], axis=0), codes),
            _pool_weights._linear_brier_gram(
                np.stack([p0, p1, c2.probabilities], axis=0), codes
            ),
            _pool_weights._linear_brier_gram(
                np.stack([p0, p_bad], axis=0), codes
            ),
            False,
        ),
        (
            "rps",
            [c0, c1],
            [c0, c1, c2],
            [c0, c_bad],
            yc,
            "linear",
            "rps",
            None,
            True,
            _pool_weights._linear_rps_gram(np.stack([p0, p1], axis=0), codes),
            _pool_weights._linear_rps_gram(
                np.stack([p0, p1, c2.probabilities], axis=0), codes
            ),
            _pool_weights._linear_rps_gram(
                np.stack([p0, p_bad], axis=0), codes
            ),
            False,
        ),
    ]
    strengths = (0.0, 0.1, 1.0, 10.0, 1e4)
    for (
        label,
        m2,
        m3,
        mb,
        yt,
        pool,
        obj,
        yg,
        ordered,
        g2,
        g3,
        gb,
        is_crps,
    ) in cases:
        for lam in strengths:
            for pair, gram in ((m2, g2), (mb, gb)):
                r2 = lazy.optimize_weights(
                    pair,
                    yt,
                    pooling=pool,
                    objective=obj,
                    y_grid=yg,
                    shrinkage=lam,
                    ordered=ordered,
                )
                pen_c = lam * (r2.equal_loss if is_crps else 1.0)
                expected = _exact_qp_2(gram, pen_c)
                np.testing.assert_allclose(
                    r2.weights,
                    expected,
                    rtol=1e-10,
                    atol=1e-10,
                    err_msg=f"{label} 2-member lam={lam}",
                )
                assert r2.loss <= r2.equal_loss + 1e-14
                assert r2.converged is True

            r3 = lazy.optimize_weights(
                m3,
                yt,
                pooling=pool,
                objective=obj,
                y_grid=yg,
                shrinkage=lam,
                ordered=ordered,
            )
            pen_c3 = lam * (r3.equal_loss if is_crps else 1.0)
            u3 = np.full(3, 1.0 / 3.0, dtype=np.float64)
            pen_grad = 2.0 * (g3 @ r3.weights) + 2.0 * pen_c3 * (
                r3.weights - u3
            )
            _assert_kkt(r3.weights, pen_grad, tol=1e-10)
            active = np.flatnonzero(r3.weights > 1e-8)
            w_exact = _exact_kkt_active_solve(g3, pen_c3, active)
            np.testing.assert_allclose(
                r3.weights[active],
                w_exact,
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"{label} 3-member active KKT lam={lam}",
            )

    # Boundary-active 3-member CRPS where weak member drops to 0 at lam=0
    # and re-enters at larger lam.
    r_free = lazy.optimize_weights(
        [d0, d2, d_bad], y, pooling="linear", objective="crps", shrinkage=0.0
    )
    r_big = lazy.optimize_weights(
        [d0, d2, d_bad], y, pooling="linear", objective="crps", shrinkage=5.0
    )
    assert r_free.weights[2] < 1e-8
    assert r_big.weights[2] > 0.1
    g_bnd = _pool_weights._linear_crps_native_gram([d0, d2, d_bad], y)
    pen_cb = 5.0 * r_big.equal_loss
    _assert_kkt(
        r_big.weights,
        2.0 * (g_bnd @ r_big.weights)
        + 2.0 * pen_cb * (r_big.weights - np.full(3, 1.0 / 3.0)),
        tol=1e-10,
    )

    # Linear NLL and geometric log_loss: 2-member brentq & 3-member KKT.
    prob_lnll_2 = _pool_weights._build_reg_problem(
        [d0, d1], y, "linear", "nll", None, False, "raise"
    )
    prob_lnll_3 = _pool_weights._build_reg_problem(
        [d0, d1, d2], y, "linear", "nll", None, False, "raise"
    )
    prob_gll_2 = _pool_weights._build_class_problem(
        [None, None], [c0, c1], yc, "geometric", "log_loss", None, True, "raise"
    )
    prob_gll_3 = _pool_weights._build_class_problem(
        [None, None, None],
        [c0, c1, c2],
        yc,
        "geometric",
        "log_loss",
        None,
        True,
        "raise",
    )
    for label, m2, m3, yt, pool, obj, ordered, pr2, pr3 in (
        (
            "linear_nll",
            [d0, d1],
            [d0, d1, d2],
            y,
            "linear",
            "nll",
            False,
            prob_lnll_2,
            prob_lnll_3,
        ),
        (
            "geo_log_loss",
            [c0, c1],
            [c0, c1, c2],
            yc,
            "geometric",
            "log_loss",
            True,
            prob_gll_2,
            prob_gll_3,
        ),
    ):
        for lam in (0.0, 0.1, 1.0, 10.0):
            r2 = lazy.optimize_weights(
                m2,
                yt,
                pooling=pool,
                objective=obj,
                shrinkage=lam,
                ordered=ordered,
            )
            w_ref = _brentq_2_member(pr2.eval_fn, lam)
            np.testing.assert_allclose(
                r2.weights,
                w_ref,
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"{label} 2-member lam={lam}",
            )
            r3 = lazy.optimize_weights(
                m3,
                yt,
                pooling=pool,
                objective=obj,
                shrinkage=lam,
                ordered=ordered,
            )
            _, g3_val, _ = pr3.eval_fn(r3.weights, False)
            pen_g = g3_val + 2.0 * lam * (r3.weights - np.full(3, 1.0 / 3.0))
            _assert_kkt(r3.weights, pen_g, tol=1e-10)

    # Duplicate/identical members with shrinkage > 0 -> exact equal weights.
    dup = lazy.optimize_weights(
        [d0, d0, d0], y, pooling="linear", shrinkage=0.5
    )
    np.testing.assert_allclose(dup.weights, np.full(3, 1.0 / 3.0), atol=1e-12)

    # Monotonic non-increasing distance from equal weights.
    u3 = np.full(3, 1.0 / 3.0, dtype=np.float64)
    dists = [
        float(
            np.linalg.norm(
                lazy.optimize_weights(
                    [d0, d1, d2], y, pooling="linear", shrinkage=lam
                ).weights
                - u3
            )
        )
        for lam in (0.0, 0.05, 0.5, 5.0, 50.0, math.inf)
    ]
    for prev, curr in zip(dists[:-1], dists[1:], strict=True):
        assert curr <= prev + 1e-12


def test_shrinkage_crps_affine_target_rescaling_invariance():
    rng = np.random.default_rng(752)
    step = 2.0**16
    y = np.round(rng.normal(0.0, 1.0, size=35) * step) / step
    edges = np.arange(-5.0, 5.25, 0.25)
    quants = np.linspace(0.05, 0.95, 19)
    h0 = _hist_from_gaussians(edges, y + 0.05, 0.45)
    h1 = _hist_from_gaussians(edges, y + 0.9, 1.1)
    h2 = _hist_from_gaussians(edges, y - 0.5, 0.8)
    q0, q1, q2 = (
        distributions.QuantileDistribution(
            q.quants, np.round(q.locs * step) / step
        )
        for q in (
            _quant_from_gaussians(quants, y + 0.05, 0.45),
            _quant_from_gaussians(quants, y + 0.9, 1.1),
            _quant_from_gaussians(quants, y - 0.5, 0.8),
        )
    )
    base_grid = grid_lib.Grid.from_edges(edges, normalization="histogram")

    transforms = ((1024.0, -50.0), (2.0**-10, 25.0), (8.0, 0.0))
    for lam in (0.0, 0.25, 2.0, 50.0):
        # Linear CRPS (native and explicit grid).
        for use_grid in (False, True):
            g_base = base_grid if use_grid else None
            r_base = lazy.optimize_weights(
                [h0, h1, h2],
                y,
                pooling="linear",
                objective="crps",
                y_grid=g_base,
                shrinkage=lam,
            )
            for a, b in transforms:
                yt = a * y + b
                et = a * edges + b
                ht = [
                    distributions.HistogramDistribution(et, m.probabilities)
                    for m in (h0, h1, h2)
                ]
                gt = (
                    grid_lib.Grid.from_edges(et, normalization="histogram")
                    if use_grid
                    else None
                )
                rt = lazy.optimize_weights(
                    ht,
                    yt,
                    pooling="linear",
                    objective="crps",
                    y_grid=gt,
                    shrinkage=lam,
                )
                np.testing.assert_allclose(
                    rt.weights,
                    r_base.weights,
                    rtol=1e-10,
                    atol=1e-12,
                    err_msg=f"linear crps grid={use_grid} lam={lam} ({a},{b})",
                )
                np.testing.assert_allclose(
                    rt.loss, a * r_base.loss, rtol=1e-10, atol=0.0
                )

        # Quantile CRPS and geometric CRPS (explicit rescaled y_grid).
        for pooling, base_members, obj in (
            ("quantile", (q0, q1, q2), "crps"),
            ("geometric", (h0, h1, h2), "crps"),
        ):
            r_base = lazy.optimize_weights(
                list(base_members),
                y,
                pooling=pooling,
                objective=obj,
                y_grid=base_grid,
                shrinkage=lam,
            )
            for a, b in transforms:
                yt = a * y + b
                et = a * edges + b
                gt = grid_lib.Grid.from_edges(et, normalization="histogram")
                if pooling == "quantile":
                    mt = [
                        distributions.QuantileDistribution(
                            m.quants, a * m.locs + b
                        )
                        for m in base_members
                    ]
                else:
                    mt = [
                        distributions.HistogramDistribution(et, m.probabilities)
                        for m in base_members
                    ]
                rt = lazy.optimize_weights(
                    mt,
                    yt,
                    pooling=pooling,
                    objective=obj,
                    y_grid=gt,
                    shrinkage=lam,
                )
                np.testing.assert_allclose(
                    rt.weights,
                    r_base.weights,
                    rtol=1e-10,
                    atol=1e-12,
                    err_msg=f"{pooling} crps lam={lam} ({a},{b})",
                )
                np.testing.assert_allclose(
                    rt.loss, a * r_base.loss, rtol=1e-10, atol=0.0
                )

        # Linear and geometric NLL (weights unchanged; loss shifts by log(a)).
        for pooling in ("linear", "geometric"):
            r_base = lazy.optimize_weights(
                [h0, h1, h2],
                y,
                pooling=pooling,
                objective="nll",
                y_grid=base_grid,
                shrinkage=lam,
            )
            for a, b in transforms:
                yt = a * y + b
                et = a * edges + b
                gt = grid_lib.Grid.from_edges(et, normalization="histogram")
                ht = [
                    distributions.HistogramDistribution(et, m.probabilities)
                    for m in (h0, h1, h2)
                ]
                rt = lazy.optimize_weights(
                    ht,
                    yt,
                    pooling=pooling,
                    objective="nll",
                    y_grid=gt,
                    shrinkage=lam,
                )
                np.testing.assert_allclose(
                    rt.weights,
                    r_base.weights,
                    rtol=1e-10,
                    atol=1e-12,
                    err_msg=f"{pooling} nll lam={lam} ({a},{b})",
                )
                np.testing.assert_allclose(
                    rt.loss,
                    r_base.loss + math.log(a),
                    rtol=1e-10,
                    atol=1e-10,
                )


def test_shrinkage_zero_infinite_and_extreme_limits():
    rng = np.random.default_rng(753)
    y = rng.normal(0.0, 1.0, size=25)
    edges = np.linspace(-4.0, 4.0, 21)
    d0 = _hist_from_gaussians(edges, y + 0.1, 0.5)
    d1 = _hist_from_gaussians(edges, y - 0.5, 0.9)
    d2 = _hist_from_gaussians(edges, y + 0.8, 1.2)
    classes = np.array(["a", "b"])
    yc = rng.choice(classes, size=25)
    c0 = distributions.CategoricalDistribution(
        np.tile([0.75, 0.25], (25, 1)), classes
    )
    c1 = distributions.CategoricalDistribution(
        np.tile([0.35, 0.65], (25, 1)), classes
    )

    for pooling in ("linear", "geometric", "quantile"):
        r_omit = lazy.optimize_weights([d0, d1, d2], y, pooling=pooling)
        r_zero = lazy.optimize_weights(
            [d0, d1, d2], y, pooling=pooling, shrinkage=0.0
        )
        np.testing.assert_array_equal(r_zero.weights, r_omit.weights)
        assert r_zero.loss == r_omit.loss
        assert r_zero.shrinkage == 0.0

        r_neg0 = lazy.optimize_weights(
            [d0, d1, d2], y, pooling=pooling, shrinkage=-0.0
        )
        assert r_neg0.shrinkage == 0.0
        assert math.copysign(1.0, r_neg0.shrinkage) > 0.0

        r_inf = lazy.optimize_weights(
            [d0, d1, d2], y, pooling=pooling, shrinkage=math.inf
        )
        np.testing.assert_allclose(
            r_inf.weights, np.full(3, 1.0 / 3.0), atol=1e-15
        )
        assert r_inf.n_iter == 0
        assert r_inf.converged is True
        assert r_inf.loss == r_inf.equal_loss

        r_huge = lazy.optimize_weights(
            [d0, d1, d2], y, pooling=pooling, shrinkage=1e308
        )
        assert np.isfinite(r_huge.weights).all()
        assert r_huge.converged is True
        np.testing.assert_allclose(
            r_huge.weights, np.full(3, 1.0 / 3.0), atol=1e-12
        )

    for pooling in ("linear", "geometric"):
        rc_inf = lazy.optimize_weights(
            [c0, c1], yc, pooling=pooling, shrinkage=math.inf
        )
        np.testing.assert_allclose(rc_inf.weights, [0.5, 0.5], atol=1e-15)
        assert rc_inf.n_iter == 0
        assert rc_inf.converged is True
        assert rc_inf.loss == rc_inf.equal_loss

    # Zero-loss edge cases (CRPS = 0 and Brier/RPS = 0).
    h_exact = distributions.HistogramDistribution(
        np.array([0.0, 0.0, 1.0]), np.array([[1.0, 0.0], [1.0, 0.0]])
    )
    r_zcrps = lazy.optimize_weights(
        [h_exact, h_exact],
        np.array([0.0, 0.0]),
        pooling="linear",
        objective="crps",
        shrinkage=1.0,
    )
    np.testing.assert_allclose(r_zcrps.weights, [0.5, 0.5], atol=1e-15)
    assert r_zcrps.n_iter == 0 and r_zcrps.converged is True
    assert r_zcrps.loss == 0.0

    c_exact = distributions.CategoricalDistribution(
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        np.array(["a", "b"]),
        ordered=True,
    )
    for obj in ("brier", "rps"):
        r_zc = lazy.optimize_weights(
            [c_exact, c_exact],
            np.array(["a", "b"]),
            pooling="linear",
            objective=obj,
            ordered=True,
            shrinkage=1.0,
        )
        np.testing.assert_allclose(r_zc.weights, [0.5, 0.5], atol=1e-15)
        assert r_zc.n_iter == 0 and r_zc.converged is True
        assert r_zc.loss == 0.0


def test_ensemble_weight_shrinkage_integration_and_provenance(monkeypatch):
    rng = np.random.default_rng(754)
    n = 36
    X_tr = pd.DataFrame({"x": rng.normal(size=n)})
    y_tr = X_tr["x"].to_numpy() + 0.3 * rng.normal(size=n)
    folds = list(model_selection.KFold(n_splits=3).split(X_tr))

    for pooling in ("linear", "geometric", "quantile"):
        ens_def = ensemble.LazyEnsembleModel(
            [
                _FixedGaussian(offset=0.0, scale=0.4),
                _FixedGaussian(offset=0.6, scale=0.9),
            ],
            pooling=pooling,
            weights="auto",
            validation=folds,
        ).fit(X_tr, y_tr)
        ens_z = ensemble.LazyEnsembleModel(
            [
                _FixedGaussian(offset=0.0, scale=0.4),
                _FixedGaussian(offset=0.6, scale=0.9),
            ],
            pooling=pooling,
            weights="auto",
            validation=folds,
            weight_shrinkage=0.0,
        ).fit(X_tr, y_tr)
        np.testing.assert_array_equal(ens_z.weights_, ens_def.weights_)

        ens_s = ensemble.LazyEnsembleModel(
            [
                _FixedGaussian(offset=0.0, scale=0.4),
                _FixedGaussian(offset=0.6, scale=0.9),
            ],
            pooling=pooling,
            weights="auto",
            validation=folds,
            weight_shrinkage=0.75,
        ).fit(X_tr, y_tr)
        oof = {}
        for name, est in zip(
            ens_s.named_estimators_.keys(),
            [
                _FixedGaussian(offset=0.0, scale=0.4),
                _FixedGaussian(offset=0.6, scale=0.9),
            ],
            strict=True,
        ):
            parts = []
            for tr, va in folds:
                m = sklearn_base.clone(est).fit(X_tr.iloc[tr], y_tr[tr])
                parts.append(m.predict_distribution(X_tr.iloc[va]))
            order = np.argsort(np.concatenate([va for _, va in folds]))
            oof[name] = ensemble._stitch_oof_member(
                parts, order, pool_grid=ens_s.native_grid_
            )
        opt_grid = None if pooling == "linear" else ens_s.native_grid_
        standalone = lazy.optimize_weights(
            oof, y_tr, pooling=pooling, y_grid=opt_grid, shrinkage=0.75
        )
        np.testing.assert_allclose(
            ens_s.weights_, standalone.weights, atol=1e-12
        )
        assert ens_s.weight_provenance_.shrinkage == 0.75
        assert ens_s.provenance_["weight_learning"]["shrinkage"] == 0.75

    # Classification parity (linear and geometric).
    classes = ["a", "b"]
    Xc = pd.DataFrame({"k": np.arange(18)})
    yc = np.array(["a", "b"] * 9)
    p0_map = {
        i: np.array([0.8, 0.2] if yc[i] == "a" else [0.2, 0.8])
        for i in range(18)
    }
    p1_map = {
        i: np.array([0.55, 0.45] if yc[i] == "a" else [0.45, 0.55])
        for i in range(18)
    }
    cfolds = list(model_selection.StratifiedKFold(n_splits=3).split(Xc, yc))
    for pooling in ("linear", "geometric"):
        ens_c = ensemble.LazyEnsembleModel(
            [
                _CountingClassifier(p0_map, classes, tag="c0"),
                _CountingClassifier(p1_map, classes, tag="c1"),
            ],
            pooling=pooling,
            weights="auto",
            validation=cfolds,
            task="classification",
            weight_shrinkage=0.5,
        ).fit(Xc, yc)
        d_c0 = distributions.CategoricalDistribution(
            np.stack([p0_map[i] for i in range(18)]), np.array(classes)
        )
        d_c1 = distributions.CategoricalDistribution(
            np.stack([p1_map[i] for i in range(18)]), np.array(classes)
        )
        sc = lazy.optimize_weights(
            [d_c0, d_c1], yc, pooling=pooling, shrinkage=0.5
        )
        np.testing.assert_allclose(ens_c.weights_, sc.weights, atol=1e-12)
        assert ens_c.weight_provenance_.shrinkage == 0.5

    # Equal weights leave shrinkage=None; inf encodes strictly as "inf".
    ens_eq = ensemble.LazyEnsembleModel(
        [
            _FixedGaussian(offset=0.0, scale=0.4),
            _FixedGaussian(offset=0.6, scale=0.9),
        ],
        pooling="linear",
    ).fit(X_tr, y_tr)
    assert ens_eq.weight_provenance_.shrinkage is None

    ens_inf = ensemble.LazyEnsembleModel(
        [
            _FixedGaussian(offset=0.0, scale=0.4),
            _FixedGaussian(offset=0.6, scale=0.9),
        ],
        pooling="linear",
        weights="auto",
        validation=folds,
        weight_shrinkage=math.inf,
    ).fit(X_tr, y_tr)
    np.testing.assert_allclose(ens_inf.weights_, [0.5, 0.5], atol=1e-15)
    assert math.isinf(ens_inf.weight_provenance_.shrinkage)
    strict_json = json.dumps(
        ens_inf.provenance_["weight_learning"], allow_nan=False
    )
    assert json.loads(strict_json)["shrinkage"] == "inf"

    # clone / get_params / set_params / legacy __setstate__.
    params = ens_inf.get_params(deep=False)
    assert math.isinf(params["weight_shrinkage"])
    cloned = sklearn_base.clone(ens_inf)
    assert math.isinf(cloned.weight_shrinkage)
    cloned.set_params(weight_shrinkage=0.25)
    assert cloned.weight_shrinkage == 0.25
    state = ens_eq.__dict__.copy()
    state.pop("weight_shrinkage")
    restored = pickle.loads(pickle.dumps(ens_eq))
    restored.__setstate__(state)
    assert restored.weight_shrinkage == 0.0

    # Early validation rejects invalid weight_shrinkage with 0 member fits.
    err_log: dict[str, list[np.ndarray]] = {}
    monkeypatch.setattr(_CountingGaussian, "_fit_log", err_log)
    for bad_val in (-0.1, -math.inf, np.nan, True, "bad"):
        bad = ensemble.LazyEnsembleModel(
            [_CountingGaussian(tag="s0"), _CountingGaussian(tag="s1")],
            pooling="linear",
            weights="auto",
            weight_shrinkage=bad_val,  # type: ignore[arg-type]
        )
        with pytest.raises(ValueError, match="shrinkage"):
            bad._check_task_support("regression")
        with pytest.raises(ValueError, match="shrinkage"):
            bad.fit(X_tr, y_tr)
    assert err_log == {}


def test_quantile_pool_convergence_polish_seeds():
    def _make_members(kind: str, seed: int):
        rng = np.random.default_rng(seed)
        n_rows, n_members = 80, 4
        y = rng.normal(size=n_rows) * 1.3
        out = []
        for _ in range(n_members):
            loc = y * rng.uniform(0.2, 0.95) + rng.normal(
                size=n_rows
            ) * rng.uniform(0.2, 0.9)
            sc = np.full(n_rows, rng.uniform(0.4, 1.2))
            if kind == "h":
                edges = np.linspace(-9.0, 9.0, 61)
                centers = 0.5 * (edges[1:] + edges[:-1])
                pdf = (
                    np.exp(-0.5 * ((centers - loc[:, None]) / sc[:, None]) ** 2)
                    + 1e-9
                )
                widths = np.diff(edges)
                masses = pdf / (pdf * widths).sum(axis=1, keepdims=True)
                out.append(distributions.HistogramDistribution(edges, masses))
            else:
                q = np.arange(1, 50) / 50.0
                locs = loc[:, None] + sc[:, None] * stats.norm.ppf(q)
                out.append(distributions.QuantileDistribution(q, locs))
        return out, y

    for kind, lam, seed in (
        ("q", 1.0, 2),
        ("h", 0.0, 36),
        ("h", 0.1, 10),
        ("h", 1.0, 2),
    ):
        members, y = _make_members(kind, seed)
        res = lazy.optimize_weights(
            members, y, pooling="quantile", shrinkage=lam
        )
        assert res.converged is True, f"{kind=} {lam=} {seed=}"
        assert res.loss <= res.equal_loss + 1e-14

        prob = _pool_weights._build_reg_problem(
            members, y, "quantile", "auto", None, False, "raise"
        )
        u = np.full(4, 0.25, dtype=np.float64)
        eq_l, g0, _ = prob.eval_fn(u, False)
        pen_c = lam * max(eq_l, 0.0)
        scale = max(abs(eq_l), float(np.max(np.abs(g0))), 2.0 * pen_c)
        _, g_opt, _ = prob.eval_fn(res.weights, False)
        pen_g = (g_opt + 2.0 * pen_c * (res.weights - u)) / scale
        assert _pool_weights._kkt_gap(res.weights, pen_g) <= 1e-6

        def pen_obj(w: np.ndarray, p=prob, pc=pen_c, sc=scale, un=u) -> float:
            val, _, _ = p.eval_fn(np.asarray(w, dtype=np.float64), False)
            diff = np.asarray(w, dtype=np.float64) - un
            return float((val + pc * float(diff @ diff)) / sc)

        ref = optimize.minimize(
            pen_obj,
            u,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 4,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            options={"ftol": 1e-14, "maxiter": 500},
        )
        w_ref = _pool_weights._project_simplex(ref.x)
        np.testing.assert_allclose(res.weights, w_ref, atol=1e-4)
        assert pen_obj(res.weights) <= pen_obj(w_ref) + 1e-11


# -- Issue #994 regression tests (F4, F5, F9, F11) ---------------------------


class _FixedQuantile(base.BaseDensityRegressor):
    """Fake estimator returning bounded QuantileDistributions."""

    def __init__(
        self,
        levels: tuple[float, ...] = (0.0, 0.5, 1.0),
        offsets: tuple[float, ...] = (-0.2, 0.0, 0.2),
    ):
        self.levels = levels
        self.offsets = offsets

    def _fit(self, X, y):
        del X, y
        self.native_grid_ = grid_lib.Grid.linear(
            -6.0, 6.0, 120, normalization="histogram"
        )

    def _predict_distribution(self, X):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        centers = frame.iloc[:, 0].to_numpy(dtype=float)
        levels = np.asarray(self.levels, dtype=np.float64)
        locs = centers[:, None] + np.asarray(self.offsets, dtype=np.float64)
        return distributions.QuantileDistribution(levels, locs)

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)

    def _default_grid(self):
        return self.native_grid_


@pytest.mark.parametrize(
    ("pooling", "m0", "m1", "y_spike"),
    [
        # geometric/nll: peaked m0 beats uniform m1 despite one zero-tail row
        # where raw metrics.evaluate clips at NLL_DENSITY_FLOOR instead of
        # LOG_FLOOR / (y_max - y_min).
        (
            "geometric",
            _FixedQuantile(
                levels=(0.0, 0.1, 0.9, 1.0),
                offsets=(-1.0, -0.05, 0.05, 1.0),
            ),
            _FixedQuantile(
                levels=(0.0, 0.5, 1.0),
                offsets=(-1.0, 0.0, 1.0),
            ),
            1.5,
        ),
        # quantile/crps: slightly high m0 with tails beyond pool_grid beats m1
        # clipped entirely to pool_grid.y_max, so weights_ == [1.0, 0.0].
        (
            "quantile",
            _FixedQuantile(
                levels=(0.0, 0.02, 0.5, 0.98, 1.0),
                offsets=(-5.5, 0.01, 0.1, 0.2, 5.5),
            ),
            _FixedQuantile(
                levels=(0.0, 0.5, 1.0),
                offsets=(6.0, 10.0, 14.0),
            ),
            0.0,
        ),
    ],
)
def test_member_losses_match_optimizer_vertex_evaluator(
    pooling, m0, m1, y_spike
):
    n = 12
    x = np.linspace(-0.3, 0.3, n)
    X = pd.DataFrame({"x": x})
    y = x.copy()
    if y_spike:
        y[0] = x[0] + y_spike
    ens = ensemble.LazyEnsembleModel(
        [m0, m1],
        pooling=pooling,
        weights="auto",
        validation=3,
    ).fit(X, y)
    wp = ens.weight_provenance_
    names = list(ens.named_estimators_)
    winner = names[0]
    assert ens.weights_[0] == 1.0
    assert wp.learned_loss is not None
    assert math.isclose(
        wp.learned_loss, wp.member_losses[winner], rel_tol=1e-12, abs_tol=1e-12
    )

    fold_sizes = np.array([len(va) for _, va in wp.folds], dtype=np.float64)
    for name in names:
        wmean = float(
            np.average(
                [fl[name] for fl in wp.fold_member_losses], weights=fold_sizes
            )
        )
        assert math.isclose(
            wmean, wp.member_losses[name], rel_tol=1e-12, abs_tol=1e-12
        )

    opt_grid = ensemble._pool_grid(
        ens.y_range_,
        [m._default_grid() for m in ens.estimators_],
        ens.pool_bins,
    )
    eval_grid = opt_grid if wp.objective == "nll" else None
    raw_winner = float(
        metrics_lib.evaluate(
            y,
            ens.estimators_[0].predict_distribution(X),
            metrics=wp.objective,
            y_grid=eval_grid,
        ).iloc[0][wp.objective]
    )
    assert abs(wp.member_losses[winner] - raw_winner) > 1e-3


def test_constant_target_skips_auto_weight_learning(monkeypatch):
    log: dict[str, list[np.ndarray]] = {}
    monkeypatch.setattr(_CountingGaussian, "_fit_log", log)
    X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 8)})
    y_const = np.full(len(X), 3.0)
    ens = ensemble.LazyEnsembleModel(
        [
            _CountingGaussian(offset=0.0, tag="m0"),
            _CountingGaussian(offset=1.0, tag="m1"),
        ],
        pooling="linear",
        weights="auto",
        weight_objective="nll",
        validation=3,
    ).fit(X, y_const)
    wp = ens.weight_provenance_
    assert ens.constant_target_ == 3.0
    np.testing.assert_array_equal(ens.weights_, [0.5, 0.5])
    assert wp.skipped == "constant_target"
    assert wp.member_fits == 2
    assert wp.refits == 0
    assert wp.n_rows == 0
    assert wp.split is None
    assert wp.folds == ()
    assert len(log["m0"]) == 1 and len(log["m1"]) == 1
    meta = ens.provenance_["weight_learning"]
    assert meta["skipped"] == "constant_target"
    assert meta["member_fits"] == 2
    assert meta["refits"] == 0
    assert "split" not in meta


def test_single_member_auto_weights_skips_splits_on_single_row(monkeypatch):
    # Regression on n=1 with validation=5.
    reg_log: dict[str, list[np.ndarray]] = {}
    monkeypatch.setattr(_CountingGaussian, "_fit_log", reg_log)
    X_one = pd.DataFrame({"x": [0.5]})
    y_reg = np.array([1.25])
    ens_reg = ensemble.LazyEnsembleModel(
        [_CountingGaussian(tag="only_reg")],
        pooling="linear",
        weights="auto",
        validation=5,
    ).fit(X_one, y_reg)
    wp_reg = ens_reg.weight_provenance_
    assert len(reg_log["only_reg"]) == 1
    np.testing.assert_array_equal(ens_reg.weights_, [1.0])
    assert wp_reg.skipped == "single_member"
    assert wp_reg.member_fits == 1
    assert wp_reg.refits == 0
    assert wp_reg.n_rows == 0
    assert wp_reg.split is None
    assert wp_reg.folds == ()
    assert "split" not in ens_reg.provenance_["weight_learning"]

    # Classification on n=1 with validation=5.
    cls_log: dict[str, list[np.ndarray]] = {}
    monkeypatch.setattr(_CountingClassifier, "_fit_log", cls_log)
    X_cls = pd.DataFrame({"k": [0]})
    y_cls = np.array(["only"])
    ens_cls = ensemble.LazyEnsembleModel(
        [_CountingClassifier({0: np.array([1.0])}, ["only"], tag="only_cls")],
        pooling="linear",
        weights="auto",
        validation=5,
        task="classification",
    ).fit(X_cls, y_cls)
    wp_cls = ens_cls.weight_provenance_
    assert len(cls_log["only_cls"]) == 1
    np.testing.assert_array_equal(ens_cls.weights_, [1.0])
    assert wp_cls.skipped == "single_member"
    assert wp_cls.member_fits == 1
    assert wp_cls.refits == 0
    assert wp_cls.n_rows == 0
    assert wp_cls.split is None
    assert wp_cls.folds == ()
    assert "split" not in ens_cls.provenance_["weight_learning"]


def test_single_class_int_provenance_is_json_serializable():
    X = pd.DataFrame({"k": np.arange(4)})
    y = np.array([7, 7, 7, 7], dtype=np.int64)
    probas = {i: np.array([1.0]) for i in range(4)}
    ens = ensemble.LazyEnsembleModel(
        [_FixedClassifier(probas, [7]), _FixedClassifier(probas, [7])],
        task="classification",
    ).fit(X, y)
    assert type(ens.provenance_["constant_class"]) is int
    assert ens.provenance_["constant_class"] == 7
    dumped = json.loads(json.dumps(ens.provenance_, allow_nan=False))
    assert dumped["constant_class"] == 7


@pytest.mark.parametrize("n", [10, 100, 1000])
@pytest.mark.parametrize("n_members", [2, 3])
@pytest.mark.parametrize("p_bad", [0.0, 1e-305])
def test_linear_log_loss_zero_density_corner(n, n_members, p_bad):
    classes = np.array(["a", "b"])
    p0 = np.tile([0.9, 0.1], (n, 1))
    p0[0] = [p_bad, 1.0 - p_bad]
    probs = [p0] + [
        np.tile([0.6 - 0.05 * j, 0.4 + 0.05 * j], (n, 1))
        for j in range(1, n_members)
    ]
    dists = [distributions.CategoricalDistribution(p, classes) for p in probs]
    y = np.array(["a"] * n)

    res = lazy.optimize_weights(
        dists, y, pooling="linear", objective="log_loss"
    )
    assert res.converged is True
    assert res.loss <= res.equal_loss

    p_true = np.stack([p[:, 0] for p in probs], axis=1)
    eval_fn = _pool_weights._linear_nll_eval(
        p_true, metrics_lib.NLL_DENSITY_FLOOR
    )
    _, grad, _ = eval_fn(res.weights, False)
    assert _pool_weights._kkt_gap(res.weights, grad) <= 1e-10
    _assert_kkt(res.weights, grad, tol=1e-10)

    if n_members == 2:
        w0_ref = optimize.brentq(
            lambda w0: float(
                (g := eval_fn(np.array([w0, 1.0 - w0]), False)[1])[0] - g[1]
            ),
            1e-9,
            1.0 - 1e-9,
            xtol=1e-14,
            rtol=1e-14,
        )
        ref_loss = eval_fn(np.array([w0_ref, 1.0 - w0_ref]), False)[0]
        assert abs(res.loss - ref_loss) <= 1e-10
        assert abs(float(res.weights[0]) - w0_ref) <= 1e-7


def test_linear_continuous_nll_zero_density_row():
    n = 100
    edges = np.array([-2.0, 0.0, 2.0])
    masses_0 = np.tile([0.05, 0.95], (n, 1))
    masses_0[0] = [1.0, 0.0]
    masses_1 = np.tile([0.5, 0.5], (n, 1))
    y = np.full(n, 1.0)
    d0 = distributions.HistogramDistribution(edges, masses_0)
    d1 = distributions.HistogramDistribution(edges, masses_1)

    res = lazy.optimize_weights([d0, d1], y, pooling="linear", objective="nll")
    assert res.converged is True
    assert res.loss <= res.equal_loss

    p_true = _pool_weights._continuous_density_at_truth([d0, d1], y, None)
    eval_fn = _pool_weights._linear_nll_eval(
        p_true, metrics_lib.NLL_DENSITY_FLOOR
    )
    _, grad, _ = eval_fn(res.weights, False)
    assert _pool_weights._kkt_gap(res.weights, grad) <= 1e-10
    _assert_kkt(res.weights, grad, tol=1e-10)

    ref = optimize.minimize_scalar(
        lambda w0: eval_fn(np.array([w0, 1.0 - w0]), False)[0],
        bounds=(0.0, 1.0),
        method="bounded",
        options={"xatol": 1e-14},
    )
    assert abs(res.loss - float(ref.fun)) <= 1e-10
    assert abs(float(res.weights[0]) - float(ref.x)) <= 1e-7


@pytest.mark.parametrize("k", [2, 3])
def test_identical_members_geometric_crps_exact_equal_weights(k):
    y = np.random.default_rng(123).normal(size=10)
    edges = np.linspace(-4.0, 4.0, 21)
    d = _hist_from_gaussians(edges, y, 0.8)

    res = lazy.optimize_weights(
        [d] * k, y, pooling="geometric", objective="crps"
    )
    expected = np.full(k, 1.0 / float(k), dtype=np.float64)
    np.testing.assert_array_equal(res.weights, expected)
    assert res.loss == res.equal_loss
    assert res.converged is True


@pytest.mark.parametrize("shrinkage", [0.0, 0.1])
def test_convex_never_exceeds_equal_weight_objective(shrinkage):
    rng = np.random.default_rng(994)
    n = 40
    y = rng.normal(size=n)
    edges = np.linspace(-5.0, 5.0, 41)
    d0 = _hist_from_gaussians(edges, y + 0.1, 0.5)
    d1 = _hist_from_gaussians(edges, y - 0.5, 1.0)
    classes = np.array(["a", "b"])
    p0 = np.tile([0.9, 0.1], (n, 1))
    p0[0] = [1e-305, 1.0 - 1e-305]
    p1 = np.tile([0.55, 0.45], (n, 1))
    c0 = distributions.CategoricalDistribution(p0, classes)
    c1 = distributions.CategoricalDistribution(p1, classes)
    u = np.array([0.5, 0.5], dtype=np.float64)

    cases = [
        ([d0, d1], y, "linear", "crps"),
        ([d0, d1], y, "linear", "nll"),
        ([d0, d1], y, "geometric", "nll"),
        ([d0, d1], y, "quantile", "crps"),
        ([c0, c1], np.array(["a"] * n), "linear", "log_loss"),
        ([c0, c1], np.array(["a"] * n), "geometric", "log_loss"),
    ]
    for members, truth, pooling, objective in cases:
        res = lazy.optimize_weights(
            members,
            truth,
            pooling=pooling,
            objective=objective,
            shrinkage=shrinkage,
        )
        pen_scale = (
            max(float(res.equal_loss), 0.0) if objective == "crps" else 1.0
        )
        pen_val = res.loss + shrinkage * pen_scale * float(
            np.sum((res.weights - u) ** 2)
        )
        assert pen_val <= res.equal_loss
        if shrinkage == 0.0:
            assert res.loss <= res.equal_loss
        assert res.converged is True


def test_linear_log_loss_seeded_fuzz_floor_regimes():
    floor = metrics_lib.NLL_DENSITY_FLOOR
    classes = np.array(["a", "b"])
    rng = np.random.default_rng(20260994)
    grid = np.unique(
        np.r_[
            np.linspace(0.0, 1.0, 2001),
            np.logspace(-13, -3, 200),
            1.0 - np.logspace(-13, -3, 200),
        ]
    )
    kinds = ("zero", "allbelow", "mixed")
    for idx in range(210):
        kind = kinds[idx % 3]
        n = int(rng.choice([8, 30, 200, 1000]))
        p = rng.beta(5.0, 2.0, size=(n, 2))
        k = int(rng.integers(1, 4))
        if kind == "zero":
            p[:k, 0] = 0.0
        elif kind == "allbelow":
            p[:k] = 10.0 ** rng.uniform(-16.0, -12.05, size=(k, 2))
        else:
            p[:k, 0] = 10.0 ** rng.uniform(-14.0, -9.0, size=k)
            p[:k, 1] = 10.0 ** rng.uniform(-14.0, -2.0, size=k)
        dists = [
            distributions.CategoricalDistribution(
                np.column_stack([p[:, j], 1.0 - p[:, j]]), classes
            )
            for j in (0, 1)
        ]
        q = np.maximum(p, floor)

        def loss_at(alpha: float, _q: np.ndarray = q) -> float:
            return float(-np.mean(np.log(_q @ np.array([alpha, 1.0 - alpha]))))

        res = lazy.optimize_weights(
            dists, np.array(["a"] * n), pooling="linear", objective="log_loss"
        )
        vals = np.array([loss_at(float(a)) for a in grid])
        best_i = int(np.argmin(vals))
        opt = optimize.minimize_scalar(
            loss_at,
            bounds=(
                float(grid[max(best_i - 1, 0)]),
                float(grid[min(best_i + 1, grid.size - 1)]),
            ),
            method="bounded",
            options={"xatol": 1e-15},
        )
        ref = min(float(opt.fun), float(vals[best_i]))
        assert res.converged is True, f"case {idx} ({kind}, n={n})"
        assert res.loss <= res.equal_loss, f"case {idx} ({kind}, n={n})"
        assert res.loss - ref <= 1e-9, (
            f"case {idx} ({kind}, n={n}): {res.loss - ref}"
        )


def test_solve_newton_rejects_uphill_full_step_even_if_kkt_gap_drops():
    # Synthetic evaluator whose full Newton step lands at [1, 0] with a smaller
    # KKT gap (0.0) but strictly higher objective value than [0.5, 0.5].
    def fake_eval(w: np.ndarray, need_hess: bool = False):
        if float(w[0]) > 0.99:
            val, grad = 10.0, np.array([0.0, 1.0], dtype=np.float64)
        else:
            val = float((w[0] - 0.5) ** 2)
            grad = np.array([float(w[0] - 1.0), 0.0], dtype=np.float64)
        hess = np.eye(2, dtype=np.float64) if need_hess else None
        return val, grad, hess

    w_opt, _ = _pool_weights._solve_newton(fake_eval, 2, max_iter=1)
    assert float(fake_eval(w_opt, False)[0]) <= float(
        fake_eval(np.array([0.5, 0.5]), False)[0]
    )
