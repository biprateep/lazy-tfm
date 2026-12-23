# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Simplex weight optimization for pools of predictive distributions."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
from typing import Literal, TypeAlias

import numpy as np
import numpy.typing as npt
from scipy import optimize
from scipy import special

from lazy import _inputs
from lazy import _typing
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics as metrics_lib
from lazy.models import _ensemble
from lazy.models import ensemble

__all__ = ["WeightOptimizationResult", "optimize_weights"]

_Dist: TypeAlias = (
    distributions.Distribution | distributions.CategoricalDistribution
)
_ContDist: TypeAlias = distributions.Distribution
_EvalFn: TypeAlias = Callable[
    [_typing.FloatArray, bool],
    tuple[float, _typing.FloatArray, _typing.FloatArray | None],
]
_CONT_TYPES = (
    distributions.HistogramDistribution,
    distributions.QuantileDistribution,
    distributions.MixtureDistribution,
)
_VALID_OBJECTIVES = frozenset(
    {"auto", "crps", "nll", "brier", "log_loss", "rps"}
)
_NONNEG_OBJECTIVES = frozenset({"crps", "brier", "rps"})
_MAX_VERTICES = 16
_N_DIRICHLET = 5
_MULTISTART_SEED = 0
_KKT_STOP_TOL = 1e-12
# Float64 line search and SLSQP BFGS hit noise near sqrt(eps) ~ 1.5e-8;
# 1e-6 leaves headroom for N-row sums and piecewise-linear CRPS kinks.
_KKT_ACCEPT_TOL = 1e-6
_SLSQP_FTOL = 1e-12
_SLSQP_POLISH_FTOL = 1e-15
_SLSQP_MAXITER = 300
_BLOCK_BYTES = 32 * 2**20


@dataclasses.dataclass(frozen=True)
class WeightOptimizationResult:
    """Result of optimizing pooling weights on the probability simplex.

    Attributes:
        weights: Optimal weights, shape ``(n_members,)``, float64,
            read-only, non-negative, summing to ``1.0``.
        objective: Resolved objective: ``"crps"``, ``"nll"``, ``"brier"``,
            ``"log_loss"``, or ``"rps"``.
        pooling: Pool rule: ``"linear"``, ``"geometric"``, or ``"quantile"``.
        loss: Unpenalized objective at returned ``weights``, in target units
            (CRPS), nats (NLL/log loss), or dimensionless (Brier/RPS).
        equal_loss: Unpenalized objective at equal weights ``1 / n_members``.
        convex: ``True`` for convex formulations, ``False`` for geometric
            overrides with CRPS, Brier, or RPS.
        n_rows: Number of target rows used.
        n_iter: Optimizer iterations (summed across starts for multi-start).
        converged: Whether the scaled simplex KKT duality gap of the penalized
            objective is ``<= 1e-6``.
        shrinkage: Non-negative L2 penalty strength toward equal weights
            (``0.0`` disables the penalty; ``math.inf`` returns equal weights).
    """

    weights: _typing.FloatArray
    objective: str
    pooling: ensemble.Pooling
    loss: float
    equal_loss: float
    convex: bool
    n_rows: int
    n_iter: int
    converged: bool
    shrinkage: float = 0.0

    def __post_init__(self) -> None:
        arr = np.array(self.weights, dtype=np.float64, copy=True)
        arr.flags.writeable = False
        object.__setattr__(self, "weights", arr)


@dataclasses.dataclass(frozen=True)
class _Problem:
    """Validated simplex optimization problem."""

    objective: str
    pooling: ensemble.Pooling
    n_members: int
    n_rows: int
    convex: bool
    has_hessian: bool
    eval_fn: _EvalFn


def optimize_weights(
    forecasts: (
        Mapping[
            str,
            distributions.Distribution | distributions.CategoricalDistribution,
        ]
        | Sequence[
            distributions.Distribution | distributions.CategoricalDistribution
        ]
    ),
    y: npt.ArrayLike,
    *,
    pooling: ensemble.Pooling,
    objective: str = "auto",
    y_grid: grid_lib.GridLike = None,
    shrinkage: float = 0.0,
    ordered: bool = False,
    unseen: metrics_lib.Unseen = "raise",
) -> WeightOptimizationResult:
    """Optimizes simplex pooling weights for precomputed forecasts.

    Objective ``"auto"`` resolves to ``"crps"`` (linear regression, quantile),
    ``"brier"`` (linear nominal classes), ``"rps"`` (linear ordered classes),
    ``"nll"`` (geometric regression), or ``"log_loss"`` (geometric classes).

    Args:
        forecasts: Non-empty mapping or sequence of member distributions with
            matching row counts ``n_rows >= 1``, all continuous or all
            categorical. Strings and bytes are rejected.
        y: Observed targets, shape ``(n_rows,)``: finite reals (regression) or
            class labels (classification).
        pooling: Pool rule: ``"linear"``, ``"geometric"``, or ``"quantile"``.
        objective: Proper score name: ``"auto"``, ``"crps"``, ``"nll"``,
            ``"brier"``, ``"log_loss"``, or ``"rps"``. On classification,
            ``"nll"`` aliases ``"log_loss"`` and ``"crps"`` aliases ``"rps"``
            for ordered classes.
        y_grid: Optional grid for continuous laws. Linear CRPS uses the exact
            native union-knot QP when ``None``, or the mixture of
            ``member.on_grid(grid)`` when given. Geometric pools infer the grid
            via :data:`~lazy.models.ensemble.POOL_PADDING`,
            :data:`~lazy.models.ensemble.MIN_POOL_BINS`, and
            :data:`~lazy.models.ensemble.MAX_POOL_BINS` when ``None`` (using
            member union support when ``y`` is constant). Refused for classes.
        shrinkage: Non-negative strength in ``[0.0, inf]`` of the scale-aware
            quadratic penalty ``shrinkage * scale * ||w - u||_2^2`` toward
            equal weights ``u = 1 / n_members`` added inside the objective.
            ``scale`` is the equal-pool validation CRPS for ``"crps"`` (so the
            penalty carries target units and weights are invariant to positive
            affine target rescaling) and ``1.0`` for unitless scores
            (``"nll"``, ``"log_loss"``, ``"brier"``, ``"rps"``). ``0.0``
            disables the penalty (``free``); ``math.inf`` returns equal weights.
            Returned ``loss`` and ``equal_loss`` report the unpenalized proper
            score.
        ordered: Enforce ordered classes (all members ``ordered=True`` with
            identical ``classes`` order); if ``False`` and any member is
            ordered, consistency is still enforced. Refused for regression.
        unseen: Unseen-label policy for classification
            (:data:`~lazy.metrics.UNSEEN`). Must be ``"raise"`` for regression;
            ``"rps"`` refuses unseen labels.

    Returns:
        Frozen :class:`WeightOptimizationResult` with read-only float64
        weights summing to ``1.0``, losses, metadata, and convergence status.

    Raises:
        ValueError: If inputs are malformed, mismatched, non-finite, violate
            class order or ``ordered`` consistency, hit an atom under native
            continuous ``"nll"``, contain disallowed unseen labels, or request
            an unsupported ``(task, pooling, objective)`` combination.
    """
    pool = ensemble._check_pooling(pooling)  # noqa: SLF001 - package-internal contract.
    shrink = _check_shrinkage(shrinkage)
    if not isinstance(ordered, bool):
        raise ValueError(f"ordered must be a bool: {ordered=}")
    if unseen not in metrics_lib.UNSEEN:
        raise ValueError(f"unseen must be in {metrics_lib.UNSEEN}: {unseen=}")
    names, members, is_class = _check_forecasts(forecasts)
    if is_class:
        prob = _build_class_problem(
            names,
            members,  # type: ignore[arg-type]
            y,
            pool,
            objective,
            y_grid,
            ordered,
            unseen,
        )
    else:
        prob = _build_reg_problem(
            members,  # type: ignore[arg-type]
            y,
            pool,
            objective,
            y_grid,
            ordered,
            unseen,
        )
    return _solve_problem(prob, shrink)


def _check_shrinkage(shrinkage: float) -> float:
    """Validates non-negative real ``shrinkage`` in ``[0.0, inf]``."""
    if isinstance(shrinkage, bool) or not isinstance(
        shrinkage, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"shrinkage must be non-negative (0.0 to inf): {shrinkage=}"
        )
    val = float(shrinkage)
    if math.isnan(val) or val < 0.0:
        raise ValueError(
            f"shrinkage must be non-negative (0.0 to inf): {shrinkage=}"
        )
    return 0.0 if val == 0.0 else val


def _check_forecasts(
    forecasts: Mapping[str, _Dist] | Sequence[_Dist],
) -> tuple[list[str | None], list[_Dist], bool]:
    """Validates ``forecasts`` and returns ``(names, members, is_class)``."""
    bad = ValueError(
        "forecasts must be a non-empty mapping or sequence of distributions, "
        f"not {type(forecasts).__name__}"
    )
    if isinstance(forecasts, (str, bytes, bytearray)):
        raise bad
    if isinstance(forecasts, Mapping):
        if not forecasts:
            raise ValueError("forecasts must be non-empty")
        names: list[str | None] = [str(k) for k in forecasts]
        members = list(forecasts.values())
    elif isinstance(forecasts, Sequence):
        if not forecasts:
            raise ValueError("forecasts must be non-empty")
        names, members = [None] * len(forecasts), list(forecasts)
    else:
        raise bad
    first = members[0]
    if isinstance(first, _CONT_TYPES):
        is_class = False
    elif isinstance(first, distributions.CategoricalDistribution):
        is_class = True
    else:
        raise ValueError(f"unsupported forecast type {type(first).__name__}")
    n_rows = len(first)
    if n_rows < 1:
        raise ValueError("forecasts must contain at least 1 row")
    allowed = (
        (distributions.CategoricalDistribution,) if is_class else _CONT_TYPES
    )
    for idx, m in enumerate(members[1:], start=1):
        if not isinstance(m, allowed):
            raise ValueError(
                f"forecasts cannot mix types ({type(first).__name__} vs "
                f"{type(m).__name__} at member {idx})"
            )
        if len(m) != n_rows:
            raise ValueError(
                f"every forecast must have the same number of rows: "
                f"member 0 has {n_rows}, member {idx} has {len(m)}"
            )
    return names, members, is_class


def _resolve_objective(
    objective: str, pool: ensemble.Pooling, *, is_class: bool, ordered: bool
) -> tuple[str, bool]:
    """Resolves ``objective`` to ``(canonical_name, convex)``."""
    if not isinstance(objective, str) or objective not in _VALID_OBJECTIVES:
        raise ValueError(
            f"objective must be one of {sorted(_VALID_OBJECTIVES)}, "
            f"got {objective!r}"
        )
    if is_class:
        if pool == "quantile":
            raise ValueError(
                "pooling='quantile' is not defined for classification"
            )
        if objective == "auto":
            if pool == "geometric":
                return "log_loss", True
            return ("rps" if ordered else "brier"), True
        if objective == "nll":
            return "log_loss", True
        if objective in ("crps", "rps"):
            if not ordered:
                raise ValueError(
                    f"objective={objective!r} requires ordered classes"
                )
            return "rps", (pool == "linear")
        return objective, (pool == "linear" or objective == "log_loss")
    if pool == "quantile":
        if objective in ("auto", "crps"):
            return "crps", True
        raise ValueError(
            f"pooling='quantile' supports only 'crps', got {objective!r}"
        )
    if objective in ("brier", "log_loss", "rps"):
        raise ValueError(
            f"objective={objective!r} applies to classification, not regression"
        )
    name = (
        ("nll" if pool == "geometric" else "crps")
        if objective == "auto"
        else objective
    )
    return name, (pool == "linear" or name == "nll")


def _build_class_problem(
    names: list[str | None],
    members: list[distributions.CategoricalDistribution],
    y: npt.ArrayLike,
    pool: ensemble.Pooling,
    objective: str,
    y_grid: grid_lib.GridLike,
    ordered: bool,
    unseen: metrics_lib.Unseen,
) -> _Problem:
    """Validates categorical inputs and returns a ``_Problem``."""
    if y_grid is not None:
        raise ValueError(f"y_grid applies to regression only: {y_grid=}")
    if pool == "quantile":
        raise ValueError("pooling='quantile' is not defined for classification")
    classes, is_ord = members[0].classes, ordered or members[0].ordered
    aligned = [
        ensemble._align_member_distribution(  # noqa: SLF001 - package-internal contract.
            m, classes, is_ord, member=n
        ).probabilities
        for n, m in zip(names, members, strict=True)
    ]
    canon, convex = _resolve_objective(
        objective, pool, is_class=True, ordered=is_ord
    )
    codes, _ = metrics_lib._class_rows(  # noqa: SLF001 - package-internal contract.
        y,
        aligned[0],
        classes,
        unseen,
        has_rps=(canon == "rps"),
        normalized=True,
    )
    if canon == "rps" and bool((codes < 0).any()):
        raise ValueError("objective='rps' refuses unseen labels")
    probas = np.stack(aligned, axis=0)
    m_cnt, n_rows, n_cls = probas.shape
    if pool == "linear":
        if canon in ("brier", "rps"):
            gram = (
                _linear_brier_gram(probas, codes)
                if canon == "brier"
                else _linear_rps_gram(probas, codes)
            )
            return _Problem(
                canon, pool, m_cnt, n_rows, True, True, _quadratic_eval(gram)
            )
        p_true = np.zeros((n_rows, m_cnt), dtype=np.float64)
        seen = np.flatnonzero(codes >= 0)
        if seen.size > 0:
            p_true[seen] = probas[:, seen, codes[seen]].T
        ev = _linear_nll_eval(p_true, metrics_lib.NLL_DENSITY_FLOOR)
        return _Problem(canon, pool, m_cnt, n_rows, True, True, ev)
    log_p = np.log(np.maximum(probas, ensemble.LOG_FLOOR / float(n_cls)))
    if canon == "log_loss":
        ev = _geometric_nll_eval(
            log_p, codes, None, metrics_lib.NLL_DENSITY_FLOOR
        )
        return _Problem(canon, pool, m_cnt, n_rows, True, True, ev)
    fn = (
        _geometric_class_brier_eval(log_p, codes)
        if canon == "brier"
        else _geometric_class_rps_eval(log_p, codes)
    )
    return _Problem(canon, pool, m_cnt, n_rows, convex, False, fn)


def _build_reg_problem(
    members: list[_ContDist],
    y: npt.ArrayLike,
    pool: ensemble.Pooling,
    objective: str,
    y_grid: grid_lib.GridLike,
    ordered: bool,
    unseen: metrics_lib.Unseen,
) -> _Problem:
    """Validates continuous inputs and returns a ``_Problem``."""
    if ordered:
        raise ValueError("ordered=True applies to classification only")
    if unseen != "raise":
        raise ValueError(f"unseen applies to classification only: {unseen=}")
    canon, convex = _resolve_objective(
        objective, pool, is_class=False, ordered=False
    )
    grid = None if y_grid is None else grid_lib.as_grid(y_grid)
    n_rows, m_cnt = len(members[0]), len(members)
    truth = _inputs.check_target(y, n_rows, names=("forecasts", "y"))
    if pool == "linear":
        if canon == "crps":
            gram = (
                _linear_crps_native_gram(members, truth)
                if grid is None
                else _linear_crps_grid_gram(members, truth, grid)
            )
            return _Problem(
                canon, pool, m_cnt, n_rows, True, True, _quadratic_eval(gram)
            )
        p_true = _continuous_density_at_truth(members, truth, grid)
        ev = _linear_nll_eval(p_true, metrics_lib.NLL_DENSITY_FLOOR)
        return _Problem(canon, pool, m_cnt, n_rows, True, True, ev)
    pgrid = _resolve_pool_grid(members, truth) if grid is None else grid
    if pool == "quantile":
        q_stack = np.stack(
            [
                ensemble._quantiles(m, pgrid)  # noqa: SLF001 - package-internal contract.
                for m in members
            ],
            axis=0,
        )
        ev = _quantile_crps_eval(q_stack, ensemble.QUANTILE_LEVELS, truth)
        return _Problem(canon, pool, m_cnt, n_rows, True, False, ev)
    floor = ensemble.LOG_FLOOR / (pgrid.y_max - pgrid.y_min)
    log_d = np.stack(
        [
            ensemble._log_density(m, pgrid, floor)  # noqa: SLF001 - package-internal contract.
            for m in members
        ],
        axis=0,
    )
    if canon == "nll":
        edges = pgrid.edges
        bins = distributions._closed_bucket(edges, truth)  # noqa: SLF001 - package-internal contract.
        idx = np.where(
            (truth >= edges[0]) & (truth <= edges[-1]), bins, -1
        ).astype(np.intp)
        ev = _geometric_nll_eval(
            log_d, idx, np.log(pgrid.widths), metrics_lib.NLL_DENSITY_FLOOR
        )
        return _Problem(canon, pool, m_cnt, n_rows, True, True, ev)
    ev = _geometric_crps_eval(log_d, pgrid, truth)
    return _Problem(canon, pool, m_cnt, n_rows, convex, False, ev)


def _grid_from_edges(edges: _typing.FloatArray) -> grid_lib.Grid:
    """Histogram Grid from sorted edges, handling < 3 distinct edges."""
    u = np.unique(edges)
    if u.size >= 3:
        return grid_lib.Grid.from_edges(u, normalization="histogram")
    if u.size == 2:
        return grid_lib.Grid.linear(
            float(u[0]), float(u[1]), 2, normalization="histogram"
        )
    return _ensemble.constant_grid(float(u[0]))


def _bounded_grid(low: float, high: float, width: float) -> grid_lib.Grid:
    """Linear histogram Grid on ``[low, high]`` within pool bin limits."""
    if low == high:
        return _ensemble.constant_grid(low)
    n_bins = (
        math.ceil((high - low) / width)
        if math.isfinite(width) and width > 0.0
        else ensemble.MAX_POOL_BINS
    )
    n_bins = min(max(n_bins, ensemble.MIN_POOL_BINS), ensemble.MAX_POOL_BINS)
    return grid_lib.Grid.linear(low, high, n_bins, normalization="histogram")


def _inferred_grid(member: _ContDist) -> grid_lib.Grid:
    """Infers a histogram Grid representing one continuous member."""
    if isinstance(member, distributions.HistogramDistribution):
        return _grid_from_edges(member.bins)
    if isinstance(member, distributions.QuantileDistribution):
        _, knots = distributions._knots(member.quants, member.locs)  # noqa: SLF001 - package-internal contract.
        diffs = np.diff(knots, axis=1)
        pos = diffs[diffs > 0.0]
        lo, hi = float(knots.min()), float(knots.max())
        width = (
            float(np.median(pos))
            if pos.size > 0
            else (hi - lo) / float(ensemble.MIN_POOL_BINS)
        )
        return _bounded_grid(lo, hi, width)
    if member._all_histograms():  # noqa: SLF001 - package-internal contract.
        return _grid_from_edges(member.bins)
    gs = [
        _inferred_grid(c)
        for w, c in zip(member.weights, member.components, strict=True)
        if w > 0.0
    ]
    return _bounded_grid(
        min(g.y_min for g in gs),
        max(g.y_max for g in gs),
        min(float(np.median(g.widths)) for g in gs),
    )


def _resolve_pool_grid(
    members: Sequence[_ContDist], truth: _typing.FloatArray
) -> grid_lib.Grid:
    """Builds the pooling grid following ``LazyEnsembleModel`` rules."""
    m_grids = [_inferred_grid(m) for m in members]
    y_min, y_max = float(truth.min()), float(truth.max())
    if y_min == y_max:
        u_lo = min(g.y_min for g in m_grids)
        u_hi = max(g.y_max for g in m_grids)
        if u_lo < u_hi:
            return ensemble._pool_grid((u_lo, u_hi), m_grids, None)  # noqa: SLF001 - package-internal contract.
        return _ensemble.constant_grid(y_min)
    return ensemble._pool_grid((y_min, y_max), m_grids, None)  # noqa: SLF001 - package-internal contract.


def _continuous_density_at_truth(
    members: Sequence[_ContDist],
    truth: _typing.FloatArray,
    grid: grid_lib.Grid | None,
) -> _typing.FloatArray:
    """Each member's density at ``truth``, shape ``(N, M)``."""
    out = np.empty((truth.size, len(members)), dtype=np.float64)
    for col, m in enumerate(members):
        if grid is None:
            n_atoms = int(m._atom_at_truth(truth).sum())  # noqa: SLF001 - package-internal contract.
            if n_atoms > 0:
                raise ValueError(
                    f"nll is undefined at an atom ({n_atoms} of {truth.size} "
                    f"rows in member {col}); pass y_grid or use 'crps'"
                )
            out[:, col] = m._pdf_rows(truth)  # noqa: SLF001 - package-internal contract.
        else:
            pdf_y, _ = metrics_lib._at_truth(  # noqa: SLF001 - package-internal contract.
                truth, grid.centers, grid.histogram_edges, m.on_grid(grid)
            )
            out[:, col] = np.asarray(pdf_y, dtype=np.float64)
    return out


# --------------------------------------------------------------------------
# Exact Gram matrices (linear CRPS, Brier, RPS)
# --------------------------------------------------------------------------


def _eval_pw_cdf(
    knots: _typing.FloatArray,
    levels: _typing.FloatArray,
    x: _typing.FloatArray,
    *,
    left: bool,
) -> _typing.FloatArray:
    """Right-limit ``F(x+)`` or left-limit ``F(x-)`` without atom bleed."""
    n_seg = knots.size - 1
    if n_seg <= 0:
        return (x > knots[0] if left else x >= knots[0]).astype(np.float64)
    side: Literal["left", "right"] = "left" if left else "right"
    idx = np.clip(np.searchsorted(knots, x, side=side) - 1, 0, n_seg - 1)
    lo, hi = knots[idx], knots[idx + 1]
    w = hi - lo
    safe_w = np.where(w > 0.0, w, 1.0)
    frac = np.where(w > 0.0, np.clip((x - lo) / safe_w, 0.0, 1.0), 1.0)
    val = levels[idx] + frac * (levels[idx + 1] - levels[idx])
    if left:
        return np.where(x <= knots[0], 0.0, np.where(x > knots[-1], 1.0, val))
    return np.where(x < knots[0], 0.0, np.where(x >= knots[-1], 1.0, val))


def _row_components(
    member: _ContDist, row: int
) -> list[tuple[float, _typing.FloatArray, _typing.FloatArray]]:
    """``(weight, knots, levels)`` leaf components for one row."""
    if isinstance(member, distributions.HistogramDistribution):
        lv = np.clip(
            np.concatenate([[0.0], np.cumsum(member.probabilities[row])]),
            0.0,
            1.0,
        )
        lv[-1] = 1.0
        return [(1.0, member.bins, lv)]
    if isinstance(member, distributions.QuantileDistribution):
        lv, k = distributions._knots(  # noqa: SLF001 - package-internal contract.
            member.quants, member.locs[row : row + 1]
        )
        return [(1.0, k[0], lv)]
    parts: list[tuple[float, _typing.FloatArray, _typing.FloatArray]] = []
    for w, c in zip(member.weights, member.components, strict=True):
        if w > 0.0:
            parts.extend(
                (float(w) * sw, sk, sl)
                for sw, sk, sl in _row_components(c, row)
            )
    return parts


def _simpson_gram(
    left_v: _typing.FloatArray,
    right_v: _typing.FloatArray,
    widths: _typing.FloatArray,
) -> _typing.FloatArray:
    """Exact Simpson Gram matrix for affine segments of width ``widths``."""
    mid = 0.5 * (left_v + right_v)
    g = (
        (left_v * widths) @ left_v.T
        + 4.0 * (mid * widths) @ mid.T
        + (right_v * widths) @ right_v.T
    ) / 6.0
    return 0.5 * (g + g.T)


def _split_row_gram(
    edges: _typing.FloatArray,
    c_l: _typing.FloatArray,
    c_r: _typing.FloatArray,
    widths: _typing.FloatArray,
    y_i: float,
) -> _typing.FloatArray:
    """One row's exact CRPS Gram matrix on ``edges`` split at ``y_i``."""
    m = c_l.shape[0]
    if widths.size == 0:
        return np.zeros((m, m), dtype=np.float64)
    if y_i <= edges[0]:
        return _simpson_gram(c_l - 1.0, c_r - 1.0, widths) + (
            float(edges[0]) - y_i
        )
    if y_i >= edges[-1]:
        return _simpson_gram(c_l, c_r, widths) + (y_i - float(edges[-1]))
    idx = min(
        max(int(np.searchsorted(edges, y_i, side="right")) - 1, 0),
        widths.size - 1,
    )
    ind = np.zeros(widths.size, dtype=np.float64)
    ind[idx:] = 1.0
    if y_i == edges[idx]:
        return _simpson_gram(c_l - ind, c_r - ind, widths)
    w_lo, w_hi = y_i - float(edges[idx]), float(edges[idx + 1]) - y_i
    c_mid = c_l[:, idx] + (w_lo / widths[idx]) * (c_r[:, idx] - c_l[:, idx])
    lv = np.empty((m, widths.size + 1), dtype=np.float64)
    rv = np.empty((m, widths.size + 1), dtype=np.float64)
    dw = np.empty(widths.size + 1, dtype=np.float64)
    lv[:, :idx], rv[:, :idx], dw[:idx] = (
        c_l[:, :idx],
        c_r[:, :idx],
        widths[:idx],
    )
    lv[:, idx], rv[:, idx], dw[idx] = c_l[:, idx], c_mid, w_lo
    lv[:, idx + 1], rv[:, idx + 1], dw[idx + 1] = (
        c_mid - 1.0,
        c_r[:, idx] - 1.0,
        w_hi,
    )
    lv[:, idx + 2 :] = c_l[:, idx + 1 :] - 1.0
    rv[:, idx + 2 :] = c_r[:, idx + 1 :] - 1.0
    dw[idx + 2 :] = widths[idx + 1 :]
    return _simpson_gram(lv, rv, dw)


def _linear_crps_native_gram(
    members: Sequence[_ContDist], truth: _typing.FloatArray
) -> _typing.FloatArray:
    """Exact native union-knot CRPS Gram matrix."""
    m_cnt, n_rows = len(members), truth.size
    gram = np.zeros((m_cnt, m_cnt), dtype=np.float64)
    if all(isinstance(m, distributions.HistogramDistribution) for m in members):
        hists: Sequence[distributions.HistogramDistribution] = members  # type: ignore[assignment]
        edges = np.unique(np.concatenate([m.bins for m in hists]))
        t_l, t_r = edges[:-1], edges[1:]
        widths = t_r - t_l
        probs = [m.probabilities for m in hists]
        c_l = np.empty((m_cnt, widths.size), dtype=np.float64)
        c_r = np.empty((m_cnt, widths.size), dtype=np.float64)
        for row in range(n_rows):
            for j, (m, p) in enumerate(zip(hists, probs, strict=True)):
                lv = np.clip(
                    np.concatenate([[0.0], np.cumsum(p[row])]), 0.0, 1.0
                )
                lv[-1] = 1.0
                c_l[j] = _eval_pw_cdf(m.bins, lv, t_l, left=False)
                c_r[j] = _eval_pw_cdf(m.bins, lv, t_r, left=True)
            gram += _split_row_gram(edges, c_l, c_r, widths, float(truth[row]))
        return 0.5 * (gram + gram.T) / float(n_rows)
    for row in range(n_rows):
        y_i = float(truth[row])
        parts = [_row_components(m, row) for m in members]
        all_knots = [np.array([y_i])]
        for mp in parts:
            for _, k, _ in mp:
                all_knots.append(k)
        union = np.unique(np.concatenate(all_knots))
        if union.size < 2:
            continue
        t_l, t_r = union[:-1], union[1:]
        dw = t_r - t_l
        ind = (t_l >= y_i).astype(np.float64)
        lv_mat = np.empty((m_cnt, dw.size), dtype=np.float64)
        rv_mat = np.empty((m_cnt, dw.size), dtype=np.float64)
        for j, mp in enumerate(parts):
            cl = np.zeros(dw.size, dtype=np.float64)
            cr = np.zeros(dw.size, dtype=np.float64)
            for w, k, lv in mp:
                cl += w * _eval_pw_cdf(k, lv, t_l, left=False)
                cr += w * _eval_pw_cdf(k, lv, t_r, left=True)
            lv_mat[j], rv_mat[j] = cl - ind, cr - ind
        gram += _simpson_gram(lv_mat, rv_mat, dw)
    return 0.5 * (gram + gram.T) / float(n_rows)


def _linear_crps_grid_gram(
    members: Sequence[_ContDist],
    truth: _typing.FloatArray,
    grid: grid_lib.Grid,
) -> _typing.FloatArray:
    """Exact grid-CRPS Gram matrix for mixtures of ``member.on_grid(grid)``."""
    m_cnt, n_rows = len(members), truth.size
    edges = grid.histogram_edges
    nodes = grid.centers if edges is None else np.asarray(edges, dtype=float)
    widths = np.diff(nodes)
    cdfs = np.empty((n_rows, m_cnt, nodes.size), dtype=np.float64)
    for j, m in enumerate(members):
        dens = m.on_grid(grid)
        if edges is None:
            cdfs[:, j, :] = metrics_lib._grid_cdf(grid.centers, None, dens)  # noqa: SLF001 - package-internal contract.
        else:
            cdfs[:, j, 0] = 0.0
            cdfs[:, j, 1:] = np.cumsum(dens * grid.widths, axis=1)
    gram = np.zeros((m_cnt, m_cnt), dtype=np.float64)
    for row in range(n_rows):
        gram += _split_row_gram(
            nodes,
            cdfs[row, :, :-1],
            cdfs[row, :, 1:],
            widths,
            float(truth[row]),
        )
    return 0.5 * (gram + gram.T) / float(n_rows)


def _linear_brier_gram(
    probas: _typing.FloatArray, codes: _typing.IntArray
) -> _typing.FloatArray:
    """Exact unhalved Brier Gram matrix matching ``metrics.brier_score``."""
    m_cnt, n_rows, n_cls = probas.shape
    seen = np.flatnonzero(codes >= 0)
    onehot = np.zeros((n_rows, n_cls), dtype=np.float64)
    if seen.size > 0:
        onehot[seen, codes[seen]] = 1.0
    resid = (probas - onehot[None, :, :]).reshape(m_cnt, -1)
    gram = (resid @ resid.T + float(n_rows - seen.size)) / float(n_rows)
    return 0.5 * (gram + gram.T)


def _linear_rps_gram(
    probas: _typing.FloatArray, codes: _typing.IntArray
) -> _typing.FloatArray:
    """Exact RPS Gram matrix matching ``metrics.ranked_probability_score``."""
    m_cnt, n_rows, n_cls = probas.shape
    if n_cls <= 1:
        return np.zeros((m_cnt, m_cnt), dtype=np.float64)
    cdfs = np.cumsum(probas[:, :, :-1], axis=2)
    target = (codes[:, None] <= np.arange(n_cls - 1)[None, :]).astype(float)
    resid = (cdfs - target[None, :, :]).reshape(m_cnt, -1)
    gram = (resid @ resid.T) / float(n_rows)
    return 0.5 * (gram + gram.T)


# --------------------------------------------------------------------------
# Objective evaluators
# --------------------------------------------------------------------------


def _quadratic_eval(gram: _typing.FloatArray) -> _EvalFn:
    """Value, gradient, and Hessian evaluator for ``w @ gram @ w``."""
    sym = 0.5 * (gram + gram.T)
    hess = 2.0 * sym

    def evaluate(
        w: _typing.FloatArray, need_hess: bool = False
    ) -> tuple[float, _typing.FloatArray, _typing.FloatArray | None]:
        gw = sym @ w
        return float(w @ gw), 2.0 * gw, (hess if need_hess else None)

    return evaluate


def _linear_nll_eval(p_true: _typing.FloatArray, floor: float) -> _EvalFn:
    """Value, gradient, and Hessian evaluator for linear NLL / log loss."""
    n_rows, m_cnt = p_true.shape
    p_act = p_true[np.max(p_true, axis=1) > floor]
    c_loss = -float(n_rows - p_act.shape[0]) * math.log(floor) / float(n_rows)

    def evaluate(
        w: _typing.FloatArray, need_hess: bool = False
    ) -> tuple[float, _typing.FloatArray, _typing.FloatArray | None]:
        if p_act.shape[0] == 0:
            zg = np.zeros(m_cnt, dtype=np.float64)
            zh = (
                np.zeros((m_cnt, m_cnt), dtype=np.float64)
                if need_hess
                else None
            )
            return c_loss, zg, zh
        mix = p_act @ w
        above = mix > floor
        safe = np.where(above, mix, floor)
        loss = c_loss - float(np.sum(np.log(safe))) / float(n_rows)
        grad = -(p_act.T @ (np.where(above, 1.0 / safe, 0.0) / float(n_rows)))
        if not need_hess:
            return loss, grad, None
        inv_sq = np.where(above, 1.0 / (safe * safe), 0.0) / float(n_rows)
        hess = (p_act.T * inv_sq) @ p_act
        return loss, grad, 0.5 * (hess + hess.T)

    return evaluate


def _geometric_nll_eval(
    log_terms: _typing.FloatArray,
    target_idx: _typing.IntArray,
    log_measure: _typing.FloatArray | None,
    floor: float,
) -> _EvalFn:
    """Strictly-convex geometric log-loss / NLL evaluator."""
    m_cnt, n_rows, n_bins = log_terms.shape
    v_rows = np.flatnonzero(target_idx >= 0)
    c_loss = -float(n_rows - v_rows.size) * math.log(floor) / float(n_rows)
    terms_v = log_terms[:, v_rows, :]
    l_true = terms_v[:, np.arange(v_rows.size), target_idx[v_rows]]
    bsize = max(1, _BLOCK_BYTES // max(8 * m_cnt * max(n_bins, 1), 1))

    def evaluate(
        w: _typing.FloatArray, need_hess: bool = False
    ) -> tuple[float, _typing.FloatArray, _typing.FloatArray | None]:
        if v_rows.size == 0:
            zg = np.zeros(m_cnt, dtype=np.float64)
            zh = (
                np.zeros((m_cnt, m_cnt), dtype=np.float64)
                if need_hess
                else None
            )
            return c_loss, zg, zh
        total = 0.0
        grad = np.zeros(m_cnt, dtype=np.float64)
        hess: _typing.FloatArray | None = (
            np.zeros((m_cnt, m_cnt), dtype=np.float64) if need_hess else None
        )
        for s in range(0, v_rows.size, bsize):
            e = min(s + bsize, v_rows.size)
            blk = terms_v[:, s:e, :]
            sc = np.tensordot(w, blk, axes=(0, 0))
            sh = sc if log_measure is None else sc + log_measure
            lz = special.logsumexp(sh, axis=1)
            total += float(np.sum(lz - w @ l_true[:, s:e]))
            pr = np.exp(sh - lz[:, None])
            mu = np.einsum("mbk,bk->mb", blk, pr)
            grad += np.sum(mu - l_true[:, s:e], axis=1)
            if hess is not None:
                ct = blk - mu[:, :, None]
                hess += np.einsum("mbk,lbk->ml", ct * pr[None, :, :], ct)
        grad /= float(n_rows)
        if hess is not None:
            hess = 0.5 * (hess + hess.T) / float(n_rows)
        return c_loss + total / float(n_rows), grad, hess

    return evaluate


def _quantile_crps_eval(
    q_stack: _typing.FloatArray,
    levels: _typing.FloatArray,
    truth: _typing.FloatArray,
) -> _EvalFn:
    """Exact convex quantile-pool CRPS via the pinball integral."""
    m_cnt, n_rows, n_knots = q_stack.shape
    q_centered = np.ascontiguousarray(
        (q_stack - truth[None, :, None]).reshape(m_cnt, -1)
    )
    dtau = (levels[1:] - levels[:-1])[None, :]
    c0 = (2.0 * levels[:-1] + levels[1:])[None, :] / 3.0
    c1 = (levels[:-1] + 2.0 * levels[1:])[None, :] / 3.0

    def evaluate(
        w: _typing.FloatArray, need_hess: bool = False
    ) -> tuple[float, _typing.FloatArray, _typing.FloatArray | None]:
        del need_hess
        locs = (w @ q_centered).reshape(n_rows, n_knots)
        u0, u1 = locs[:, :-1], locs[:, 1:]
        straddle = (u0 < 0.0) & (u1 > 0.0)
        s = np.where(
            u1 <= 0.0,
            1.0,
            np.where(u0 >= 0.0, 0.0, -u0 / np.where(straddle, u1 - u0, 1.0)),
        )
        d_q0 = dtau * ((1.0 - s) ** 2 - c0)
        d_q1 = dtau * (1.0 - s * s - c1)
        loss = float(np.sum(u0 * d_q0 + u1 * d_q1)) / float(n_rows)
        d_locs = np.zeros((n_rows, n_knots), dtype=np.float64)
        d_locs[:, :-1] += d_q0
        d_locs[:, 1:] += d_q1
        return loss, (q_centered @ d_locs.ravel()) / float(n_rows), None

    return evaluate


def _softmax_rows(scores: _typing.FloatArray) -> _typing.FloatArray:
    """Row-wise softmax in float64."""
    p = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    return p / np.sum(p, axis=1, keepdims=True)


def _softmax_vjp(
    log_terms: _typing.FloatArray,
    probs: _typing.FloatArray,
    dl_dp: _typing.FloatArray,
    n_rows: int,
) -> _typing.FloatArray:
    """Backpropagates ``dl_dp`` through row-wise softmax."""
    dl_ds = probs * (dl_dp - np.sum(probs * dl_dp, axis=1, keepdims=True))
    return np.tensordot(log_terms, dl_ds, axes=([1, 2], [0, 1])) / float(n_rows)


def _geometric_class_brier_eval(
    log_p: _typing.FloatArray, codes: _typing.IntArray
) -> _EvalFn:
    """Geometric pool + unhalved Brier evaluator."""
    _, n_rows, n_cls = log_p.shape
    seen = np.flatnonzero(codes >= 0)
    onehot = np.zeros((n_rows, n_cls), dtype=np.float64)
    if seen.size > 0:
        onehot[seen, codes[seen]] = 1.0
    unseen_sum = float(n_rows - seen.size)

    def evaluate(
        w: _typing.FloatArray, need_hess: bool = False
    ) -> tuple[float, _typing.FloatArray, _typing.FloatArray | None]:
        del need_hess
        probs = _softmax_rows(np.tensordot(w, log_p, axes=(0, 0)))
        diff = probs - onehot
        loss = (float(np.sum(diff * diff)) + unseen_sum) / float(n_rows)
        return loss, _softmax_vjp(log_p, probs, 2.0 * diff, n_rows), None

    return evaluate


def _geometric_class_rps_eval(
    log_p: _typing.FloatArray, codes: _typing.IntArray
) -> _EvalFn:
    """Geometric pool + RPS evaluator."""
    m_cnt, n_rows, n_cls = log_p.shape
    if n_cls <= 1:

        def zero_eval(
            w: _typing.FloatArray, need_hess: bool = False
        ) -> tuple[float, _typing.FloatArray, _typing.FloatArray | None]:
            del w, need_hess
            return 0.0, np.zeros(m_cnt, dtype=np.float64), None

        return zero_eval
    target = (codes[:, None] <= np.arange(n_cls - 1)[None, :]).astype(float)

    def evaluate(
        w: _typing.FloatArray, need_hess: bool = False
    ) -> tuple[float, _typing.FloatArray, _typing.FloatArray | None]:
        del need_hess
        probs = _softmax_rows(np.tensordot(w, log_p, axes=(0, 0)))
        diff = np.cumsum(probs[:, :-1], axis=1) - target
        dl_dp = np.zeros((n_rows, n_cls), dtype=np.float64)
        dl_dp[:, :-1] = np.cumsum((2.0 * diff)[:, ::-1], axis=1)[:, ::-1]
        return (
            float(np.sum(diff * diff)) / float(n_rows),
            _softmax_vjp(log_p, probs, dl_dp, n_rows),
            None,
        )

    return evaluate


def _geometric_crps_eval(
    log_d: _typing.FloatArray,
    pgrid: grid_lib.Grid,
    truth: _typing.FloatArray,
) -> _EvalFn:
    """Geometric pool + CRPS evaluator on ``pgrid``."""
    edges, widths = pgrid.edges, pgrid.widths
    log_w = np.log(widths)
    m_cnt, n_rows, n_bins = log_d.shape
    below = edges[1:][None, :] <= truth[:, None]
    above = edges[:-1][None, :] >= truth[:, None]
    straddle = (~below) & (~above)
    w_lo = np.where(straddle, truth[:, None] - edges[:-1][None, :], 0.0)
    w_hi = np.where(straddle, edges[1:][None, :] - truth[:, None], 0.0)
    alpha = np.where(straddle, w_lo / widths[None, :], 0.0)
    oma = 1.0 - alpha
    out = np.maximum(edges[0] - truth, 0.0) + np.maximum(truth - edges[-1], 0.0)
    bsize = max(1, _BLOCK_BYTES // max(8 * m_cnt * max(n_bins, 1), 1))

    def evaluate(
        w: _typing.FloatArray, need_hess: bool = False
    ) -> tuple[float, _typing.FloatArray, _typing.FloatArray | None]:
        del need_hess
        total, grad = 0.0, np.zeros(m_cnt, dtype=np.float64)
        for s in range(0, n_rows, bsize):
            e = min(s + bsize, n_rows)
            blk = log_d[:, s:e, :]
            pr = _softmax_rows(np.tensordot(w, blk, axes=(0, 0)) + log_w)
            cdf = np.concatenate(
                [np.zeros((e - s, 1)), np.cumsum(pr, axis=1)], axis=1
            )
            f0, f1 = cdf[:, :-1], cdf[:, 1:]
            st, wl, wh = straddle[s:e], w_lo[s:e], w_hi[s:e]
            a, om = alpha[s:e], oma[s:e]
            u = np.where(above[s:e], f0 - 1.0, f0)
            v = np.where(above[s:e], f1 - 1.0, f1)
            seg_f = widths[None, :] * (u * u + u * v + v * v) / 3.0
            du_f = widths[None, :] * (2.0 * u + v) / 3.0
            dv_f = widths[None, :] * (u + 2.0 * v) / 3.0
            fy = om * f0 + a * f1
            fy1, f11 = fy - 1.0, f1 - 1.0
            seg_s = (
                wl * (f0 * f0 + f0 * fy + fy * fy)
                + wh * (fy1 * fy1 + fy1 * f11 + f11 * f11)
            ) / 3.0
            dfy = (wl * (f0 + 2.0 * fy) + wh * (2.0 * fy1 + f11)) / 3.0
            du = np.where(st, wl * (2.0 * f0 + fy) / 3.0 + om * dfy, du_f)
            dv = np.where(st, wh * (fy1 + 2.0 * f11) / 3.0 + a * dfy, dv_f)
            total += float(
                np.sum(np.where(st, seg_s, seg_f)) + np.sum(out[s:e])
            )
            dl_dp = np.zeros((e - s, n_bins), dtype=np.float64)
            dl_dp[:, :-1] = np.cumsum(
                (dv[:, :-1] + du[:, 1:])[:, ::-1], axis=1
            )[:, ::-1]
            grad += _softmax_vjp(blk, pr, dl_dp, n_rows)
        return total / float(n_rows), grad, None

    return evaluate


# --------------------------------------------------------------------------
# Unified scaling, convergence, and simplex solvers
# --------------------------------------------------------------------------


def _project_simplex(w: _typing.FloatArray) -> _typing.FloatArray:
    """Clamps ``w`` to non-negative values and normalizes to sum to ``1.0``."""
    out = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
    total = float(out.sum())
    if total <= 0.0 or not math.isfinite(total):
        return np.full(out.size, 1.0 / float(out.size), dtype=np.float64)
    return out / total


def _kkt_gap(w: _typing.FloatArray, grad: _typing.FloatArray) -> float:
    """Exact simplex KKT / Frank-Wolfe duality gap."""
    return max(float(w @ grad) - float(np.min(grad)), 0.0)


def _solve_problem(
    problem: _Problem, shrinkage: float
) -> WeightOptimizationResult:
    """Scales ``problem``, applies L2 penalty, runs solver, builds result."""
    m = problem.n_members
    uniform = np.full(m, 1.0 / float(m), dtype=np.float64)
    eq_loss, g0, _ = problem.eval_fn(uniform, False)
    pen_scale = max(float(eq_loss), 0.0) if problem.objective == "crps" else 1.0
    if problem.objective in _NONNEG_OBJECTIVES:
        offset, base_scale = 0.0, max(abs(eq_loss), float(np.max(np.abs(g0))))
    else:
        offset, base_scale = eq_loss, max(float(np.max(np.abs(g0))), 1.0)
    if m == 1 or math.isinf(shrinkage) or base_scale == 0.0:
        return WeightOptimizationResult(
            weights=uniform,
            objective=problem.objective,
            pooling=problem.pooling,
            loss=float(eq_loss),
            equal_loss=float(eq_loss),
            convex=problem.convex,
            n_rows=problem.n_rows,
            n_iter=0,
            converged=True,
            shrinkage=shrinkage,
        )
    pen_coeff = shrinkage * pen_scale
    if not math.isfinite(2.0 * pen_coeff):
        return WeightOptimizationResult(
            weights=uniform,
            objective=problem.objective,
            pooling=problem.pooling,
            loss=float(eq_loss),
            equal_loss=float(eq_loss),
            convex=problem.convex,
            n_rows=problem.n_rows,
            n_iter=0,
            converged=True,
            shrinkage=shrinkage,
        )
    scale = max(base_scale, 2.0 * pen_coeff)
    eye_m = (
        np.eye(m, dtype=np.float64)
        if pen_coeff > 0.0 and problem.has_hessian
        else None
    )

    def scaled_eval(
        w: _typing.FloatArray, need_hess: bool = False
    ) -> tuple[float, _typing.FloatArray, _typing.FloatArray | None]:
        val, g, h = problem.eval_fn(w, need_hess)
        if pen_coeff > 0.0:
            diff = w - uniform
            val = val + pen_coeff * float(diff @ diff)
            g = g + (2.0 * pen_coeff) * diff
            if h is not None and eye_m is not None:
                h = h + (2.0 * pen_coeff) * eye_m
        return (
            (val - offset) / scale,
            g / scale,
            (None if h is None else h / scale),
        )

    if problem.has_hessian:
        w_opt, n_iter = _solve_newton(scaled_eval, m)
    else:
        w_opt, n_iter = _solve_slsqp(
            scaled_eval, m, multistart=not problem.convex
        )
    _, s_grad, _ = scaled_eval(w_opt, False)
    converged = bool(_kkt_gap(w_opt, s_grad) <= _KKT_ACCEPT_TOL)
    weights = _project_simplex(w_opt)
    loss, _, _ = problem.eval_fn(weights, False)
    return WeightOptimizationResult(
        weights=weights,
        objective=problem.objective,
        pooling=problem.pooling,
        loss=float(loss),
        equal_loss=float(eq_loss),
        convex=problem.convex,
        n_rows=problem.n_rows,
        n_iter=n_iter,
        converged=converged,
        shrinkage=shrinkage,
    )


def _solve_slsqp(
    eval_fn: _EvalFn,
    n_members: int,
    *,
    multistart: bool,
    x0: _typing.FloatArray | None = None,
) -> tuple[_typing.FloatArray, int]:
    """Minimizes a smooth objective over the simplex via SLSQP."""
    constraint = {
        "type": "eq",
        "fun": lambda w: float(np.sum(w) - 1.0),
        "jac": lambda w: np.ones(w.size, dtype=np.float64),
    }
    bounds = [(0.0, 1.0)] * n_members

    def obj_grad(x: _typing.FloatArray) -> tuple[float, _typing.FloatArray]:
        val, g, _ = eval_fn(x, False)
        return float(val), g

    def run_once(
        start: _typing.FloatArray,
    ) -> tuple[_typing.FloatArray, float, int]:
        res = optimize.minimize(
            obj_grad,
            start,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=constraint,
            options={"ftol": _SLSQP_FTOL, "maxiter": _SLSQP_MAXITER},
        )
        w = _project_simplex(res.x)
        return w, float(obj_grad(w)[0]), int(res.nit)

    base = np.full(n_members, 1.0 / float(n_members)) if x0 is None else x0
    best_w, best_loss, total_iter = run_once(base)
    if (b_loss := float(obj_grad(base)[0])) < best_loss:
        best_w, best_loss = base, b_loss
    starts = [
        np.eye(n_members, dtype=np.float64)[i]
        for i in range(min(n_members, _MAX_VERTICES))
    ]
    if multistart:
        rng = np.random.default_rng(_MULTISTART_SEED)
        starts.extend(
            rng.dirichlet(np.ones(n_members)) for _ in range(_N_DIRICHLET)
        )
    for start in starts:
        s_loss = float(obj_grad(start)[0])
        if not multistart and s_loss >= best_loss:
            continue
        if s_loss < best_loss:
            best_w, best_loss = start, s_loss
        cw, c_loss, nit = run_once(start)
        total_iter += nit
        if c_loss < best_loss:
            best_w, best_loss = cw, c_loss
    best_w, polish_iter = _polish_slsqp(eval_fn, best_w)
    return best_w, total_iter + polish_iter


def _project_simplex_euclidean(v: _typing.FloatArray) -> _typing.FloatArray:
    """Exact Euclidean projection onto the simplex (Duchi et al. 2008)."""
    arr = np.asarray(v, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        return np.full(
            arr.size, 1.0 / float(max(arr.size, 1)), dtype=np.float64
        )
    u = np.sort(arr)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, arr.size + 1, dtype=np.float64)
    pos = np.flatnonzero(u - cssv / ind > 0.0)
    if pos.size == 0:
        return _project_simplex(arr)
    rho = int(pos[-1])
    theta = float(cssv[rho]) / float(rho + 1)
    return np.maximum(arr - theta, 0.0)


def _polish_slsqp(
    eval_fn: _EvalFn,
    w: _typing.FloatArray,
    *,
    max_pg: int = 40,
) -> tuple[_typing.FloatArray, int]:
    """Polishes an SLSQP solution when its scaled KKT gap exceeds tolerance."""
    f_best, g_best, _ = eval_fn(w, False)
    gap_best = _kkt_gap(w, g_best)
    if gap_best <= _KKT_ACCEPT_TOL:
        return w, 0
    n_members = w.size
    constraint = {
        "type": "eq",
        "fun": lambda x: float(np.sum(x) - 1.0),
        "jac": lambda x: np.ones(x.size, dtype=np.float64),
    }
    bounds = [(0.0, 1.0)] * n_members

    def obj_grad(x: _typing.FloatArray) -> tuple[float, _typing.FloatArray]:
        val, g, _ = eval_fn(x, False)
        return float(val), g

    total_iter = 0
    uniform = np.full(n_members, 1.0 / float(n_members), dtype=np.float64)
    for start in (w, _project_simplex(0.999 * w + 0.001 * uniform)):
        res = optimize.minimize(
            obj_grad,
            start,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=constraint,
            options={"ftol": _SLSQP_POLISH_FTOL, "maxiter": _SLSQP_MAXITER},
        )
        total_iter += int(res.nit)
        wc = _project_simplex(res.x)
        fc, gc = obj_grad(wc)
        gapc = _kkt_gap(wc, gc)
        if math.isfinite(fc) and gapc < gap_best and fc <= f_best + 1e-12:
            w, f_best, g_best, gap_best = wc, fc, gc, gapc
        if gap_best <= _KKT_ACCEPT_TOL:
            return w, total_iter

    step = 1.0
    prev_w: _typing.FloatArray | None = None
    prev_g: _typing.FloatArray | None = None
    for _ in range(max_pg):
        if gap_best <= _KKT_ACCEPT_TOL:
            break
        if prev_w is not None and prev_g is not None:
            dw, dg = w - prev_w, g_best - prev_g
            denom = float(dw @ dg)
            if denom > 1e-30:
                step = min(max(float(dw @ dw) / denom, 1e-8), 1e6)
        direction = _project_simplex_euclidean(w - step * g_best) - w
        slope = float(g_best @ direction)
        if slope >= 0.0:
            break
        alpha = 1.0
        accepted = False
        while alpha >= 1e-12:
            wt = _project_simplex(w + alpha * direction)
            ft, gt = obj_grad(wt)
            gapt = _kkt_gap(wt, gt)
            if math.isfinite(ft) and (
                ft <= f_best + 1e-4 * alpha * slope
                or (gapt < 0.9 * gap_best and ft <= f_best + 1e-12)
            ):
                prev_w, prev_g = w, g_best
                w, f_best, g_best, gap_best = wt, ft, gt, gapt
                total_iter += 1
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    return w, total_iter


def _solve_newton(
    eval_fn: _EvalFn, n_members: int, *, max_iter: int = 80
) -> tuple[_typing.FloatArray, int]:
    """Damped projected Newton solver on the simplex with SLSQP polish."""
    w = np.full(n_members, 1.0 / float(n_members), dtype=np.float64)
    n_iter = 0
    for step in range(1, max_iter + 1):
        loss, grad, hess = eval_fn(w, True)
        if hess is None:
            raise RuntimeError("expected Hessian from convex evaluator")
        gap = _kkt_gap(w, grad)
        if gap <= _KKT_STOP_TOL:
            return w, n_iter
        n_iter = step
        h_scale = max(float(np.max(np.abs(np.diag(hess)))), 1e-30)
        accepted = False
        for power in (-16, -12, -9, -6, -3, 0):
            reg = 0.0 if power == -16 else (10.0**power) * h_scale
            h_reg = hess + reg * np.eye(n_members, dtype=np.float64)
            u, ok = _solve_simplex_qp(h_reg, grad - h_reg @ w)
            if not ok:
                continue
            direction = u - w
            slope = float(grad @ direction)
            if slope >= 0.0:
                continue
            alpha = 1.0
            while alpha >= 1e-12:
                wt = _project_simplex(w + alpha * direction)
                lt, gt, _ = eval_fn(wt, False)
                if math.isfinite(lt) and (
                    lt <= loss + 1e-4 * alpha * slope
                    or (alpha == 1.0 and _kkt_gap(wt, gt) < 0.5 * gap)
                ):
                    w, accepted = wt, True
                    break
                alpha *= 0.5
            if accepted:
                break
        if not accepted:
            break
    lc, gc, _ = eval_fn(w, False)
    if _kkt_gap(w, gc) <= _KKT_STOP_TOL:
        return w, n_iter
    w_sl, nit_sl = _solve_slsqp(eval_fn, n_members, multistart=False, x0=w)
    return (w_sl if eval_fn(w_sl, False)[0] <= lc else w), n_iter + nit_sl


def _solve_simplex_qp(
    quad: _typing.FloatArray,
    lin: _typing.FloatArray | None = None,
    *,
    tol: float = _KKT_STOP_TOL,
) -> tuple[_typing.FloatArray, bool]:
    """Solves ``min 0.5 w^T quad w + lin^T w`` on the simplex."""
    m = quad.shape[0]
    sym = 0.5 * (quad + quad.T)
    c = np.zeros(m, dtype=np.float64) if lin is None else lin
    if m == 1:
        return np.array([1.0], dtype=np.float64), True
    if m == 2:
        denom = float(sym[0, 0] + sym[1, 1] - 2.0 * sym[0, 1])
        if denom <= 0.0:
            v0, v1 = (
                0.5 * float(sym[0, 0]) + float(c[0]),
                0.5 * float(sym[1, 1]) + float(c[1]),
            )
            w0 = 1.0 if v0 < v1 else (0.0 if v1 < v0 else 0.5)
            return np.array([w0, 1.0 - w0], dtype=np.float64), True
        w0 = min(
            max(float(sym[1, 1] - sym[0, 1] + c[1] - c[0]) / denom, 0.0), 1.0
        )
        return np.array([w0, 1.0 - w0], dtype=np.float64), True
    q_scale = max(float(np.max(np.abs(sym))), float(np.max(np.abs(c))))
    if q_scale == 0.0:
        return np.full(m, 1.0 / float(m), dtype=np.float64), True
    h_s, c_s = sym / q_scale, c / q_scale
    start = int(np.argmin(0.5 * np.diag(h_s) + c_s))
    w = np.zeros(m, dtype=np.float64)
    w[start] = 1.0
    free, seen = [start], set()
    for _ in range(10 * m + 50):
        fi = np.asarray(free, dtype=np.intp)
        k = fi.size
        kkt = np.zeros((k + 1, k + 1), dtype=np.float64)
        kkt[:k, :k], kkt[:k, k], kkt[k, :k] = h_s[np.ix_(fi, fi)], -1.0, 1.0
        rhs = np.concatenate([-c_s[fi], [1.0]])
        try:
            sol = np.linalg.solve(kkt, rhs)
        except np.linalg.LinAlgError:
            return w, False
        if not np.isfinite(sol).all() or np.max(np.abs(kkt @ sol - rhs)) > 1e-9:
            return w, False
        ws = sol[:k]
        if bool(np.all(ws >= -1e-14)):
            wc = np.zeros(m, dtype=np.float64)
            wc[fi] = np.maximum(ws, 0.0)
            w = _project_simplex(wc)
            g = h_s @ w + c_s
            if _kkt_gap(w, g) <= tol:
                return w, True
            outside = [j for j in range(m) if j not in free]
            if not outside:
                return w, bool(_kkt_gap(w, g) <= _KKT_ACCEPT_TOL)
            nxt = min(outside, key=lambda j: float(g[j]))
            key = tuple(sorted([*free, nxt]))
            if float(g[nxt]) >= float(w @ g) - tol or key in seen:
                return w, False
            seen.add(key)
            free.append(nxt)
            continue
        df = ws - w[fi]
        neg = df < -1e-15
        if not bool(neg.any()):
            return w, False
        ratios = np.where(neg, -w[fi] / np.where(neg, df, -1.0), np.inf)
        drop = int(np.argmin(ratios))
        wn = np.zeros(m, dtype=np.float64)
        wn[fi] = np.maximum(
            w[fi] + min(max(float(ratios[drop]), 0.0), 1.0) * df, 0.0
        )
        wn[free.pop(drop)] = 0.0
        w = _project_simplex(wn)
        if not free:
            return w, False
    return w, False
