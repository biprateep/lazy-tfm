# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for standalone simplex weight optimization (optimize_weights)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from scipy import optimize
from scipy import stats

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
    expected_w = 0.6 * r0.weights + 0.4 * np.array([0.5, 0.5])
    np.testing.assert_allclose(r_s.weights, expected_w, atol=1e-12)
    mix_s = distributions.MixtureDistribution([d0, d1], r_s.weights)
    np.testing.assert_allclose(
        r_s.loss, float(mix_s.crps(y).mean()), atol=1e-12
    )
    np.testing.assert_allclose(r_s.equal_loss, r0.equal_loss, atol=1e-12)

    r1 = lazy.optimize_weights([d0, d1], y, pooling="linear", shrinkage=1.0)
    np.testing.assert_allclose(r1.weights, [0.5, 0.5], atol=1e-15)
    np.testing.assert_allclose(r1.loss, r1.equal_loss, atol=1e-15)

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
        lazy.optimize_weights([d_cont], y, pooling="linear", shrinkage=1.1)
    with pytest.raises(ValueError, match="shrinkage"):
        lazy.optimize_weights([d_cont], y, pooling="linear", shrinkage=np.nan)
    with pytest.raises(ValueError, match="shrinkage"):
        lazy.optimize_weights([d_cont], y, pooling="linear", shrinkage=True)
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
