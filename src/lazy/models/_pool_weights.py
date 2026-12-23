# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Simplex weight optimization for pools of predictive distributions.

Provides :func:`optimize_weights` and :class:`WeightOptimizationResult` to
solve for convex-combination weights over the probability simplex for linear,
geometric, and quantile pools across regression and classification tasks.
"""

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

__all__ = [
    "WeightOptimizationResult",
    "optimize_weights",
]

_DistributionLike: TypeAlias = (
    distributions.Distribution | distributions.CategoricalDistribution
)
_ContinuousDistribution: TypeAlias = distributions.Distribution

_CONTINUOUS_TYPES = (
    distributions.HistogramDistribution,
    distributions.QuantileDistribution,
    distributions.MixtureDistribution,
)
_VALID_OBJECTIVES = frozenset(
    {"auto", "crps", "nll", "brier", "log_loss", "rps"}
)
_MAX_MULTISTART_VERTICES = 16
_N_DIRICHLET_STARTS = 5
_MULTISTART_SEED = 0
_KKT_TOL = 1e-12
_KKT_ACCEPT_TOL = 1e-10
_BLOCK_BYTES = 32 * 2**20


@dataclasses.dataclass(frozen=True)
class WeightOptimizationResult:
    """Result of optimizing pooling weights on the probability simplex.

    Attributes:
        weights: Optimal (or shrunk) member weights, shape ``(n_members,)``,
            float64, read-only, non-negative, summing to ``1.0``.
        objective: Resolved canonical objective name: ``"crps"``, ``"nll"``,
            ``"brier"``, ``"log_loss"``, or ``"rps"``.
        pooling: Pool type used (``"linear"``, ``"geometric"``, or
            ``"quantile"``).
        loss: Objective value evaluated at the returned ``weights`` (including
            any ``shrinkage``), in the objective's units (target units for
            CRPS, nats for NLL/log loss, dimensionless for Brier/RPS).
        equal_loss: Objective value evaluated at equal weights
            ``1 / n_members``.
        convex: ``True`` for convex formulations and ``False`` for explicit
            non-convex overrides (geometric pool with CRPS, Brier, or RPS).
        n_rows: Number of target rows used to fit the weights.
        n_iter: Number of optimizer iterations performed (total across starts
            for non-convex multi-start optimization).
        converged: Whether the solver met its convergence criteria.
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

    def __post_init__(self) -> None:
        arr = np.array(self.weights, dtype=np.float64, copy=True)
        arr.flags.writeable = False
        object.__setattr__(self, "weights", arr)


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
    """Optimizes simplex pooling weights for precomputed forecast distributions.

    Supports continuous regression laws
    (:class:`~lazy.distributions.HistogramDistribution`,
    :class:`~lazy.distributions.QuantileDistribution`,
    :class:`~lazy.distributions.MixtureDistribution`) and
    :class:`~lazy.distributions.CategoricalDistribution` forecasts without
    fitting or calling estimators.

    Objective ``"auto"`` resolves as follows:

    * ``pooling="linear"``: ``"crps"`` (regression), ``"brier"`` (nominal
      classes), ``"rps"`` (ordered classes).
    * ``pooling="geometric"``: ``"nll"`` (regression), ``"log_loss"``
      (classes).
    * ``pooling="quantile"``: ``"crps"`` (regression only).

    Args:
        forecasts: Non-empty mapping or sequence of member distributions with
            matching row counts ``n_rows >= 1``. All entries must be continuous
            or all categorical. Strings and bytes are rejected.
        y: Observed targets, shape ``(n_rows,)``: finite real values for
            regression, or class labels for classification.
        pooling: Pool rule: ``"linear"``, ``"geometric"``, or ``"quantile"``.
        objective: Proper score to minimize: ``"auto"``, ``"crps"``, ``"nll"``,
            ``"brier"``, ``"log_loss"``, or ``"rps"``. On classification,
            ``"nll"`` aliases ``"log_loss"`` and ``"crps"`` aliases ``"rps"``
            for ordered classes.
        y_grid: Optional grid for continuous distributions. For
            ``pooling="linear"`` with ``objective="crps"``, ``None`` solves the
            exact native union-knot QP; supplying a grid solves the exact QP
            over the mixture of each member's grid-normalized densities
            (``member.on_grid(grid)``), matching :func:`lazy.metrics.crps`.
            For ``pooling="geometric"``, ``None`` builds the pooling grid
            using :data:`~lazy.models.ensemble.POOL_PADDING`,
            :data:`~lazy.models.ensemble.MIN_POOL_BINS`, and
            :data:`~lazy.models.ensemble.MAX_POOL_BINS` (falling back to the
            members' union support when ``y`` is constant); supplying a grid
            pools on its edges and widths with
            :data:`~lazy.models.ensemble.LOG_FLOOR`. Refused for
            classification.
        shrinkage: Linear shrinkage toward uniform weights in ``[0.0, 1.0]``.
            Applied after optimization as
            ``w = (1.0 - shrinkage) * w + shrinkage / n_members``; ``loss`` is
            evaluated at the returned shrunk weights.
        ordered: Enforce ordered classification (every member must have
            ``ordered=True`` and identical ``classes`` order). If ``False``
            and any member has ``ordered=True``, ordered consistency is still
            enforced across all members. Rejected on continuous distributions.
        unseen: Handling of labels outside the classes for classification
            (:data:`~lazy.metrics.UNSEEN`). Must remain ``"raise"`` for
            continuous distributions; ``objective="rps"`` refuses unseen labels.

    Returns:
        Frozen :class:`WeightOptimizationResult` containing read-only float64
        weights summing to ``1.0``, resolved objective metadata, losses, and
        solver status.

    Raises:
        ValueError: If inputs are malformed, empty, mismatched in row count or
            type, contain non-finite continuous targets, violate class order or
            ``ordered`` consistency, hit a point mass (atom) under native
            continuous ``"nll"``, pass unseen labels when disallowed, or request
            an unsupported ``(task, pooling, objective)`` combination.
    """
    resolved_pooling = ensemble._check_pooling(pooling)  # noqa: SLF001 - package-internal contract.
    shrink = _check_shrinkage(shrinkage)
    if not isinstance(ordered, bool):
        raise ValueError(f"ordered must be a bool: {ordered=}")
    if unseen not in metrics_lib.UNSEEN:
        raise ValueError(
            f"unseen must be one of {metrics_lib.UNSEEN}: {unseen=}"
        )
    names, members, is_class = _check_forecasts(forecasts)
    n_rows = len(members[0])
    if is_class:
        return _optimize_classification(
            names,
            members,  # type: ignore[arg-type]
            y,
            pooling=resolved_pooling,
            objective=objective,
            y_grid=y_grid,
            shrinkage=shrink,
            ordered=ordered,
            unseen=unseen,
        )
    return _optimize_regression(
        members,  # type: ignore[arg-type]
        y,
        n_rows=n_rows,
        pooling=resolved_pooling,
        objective=objective,
        y_grid=y_grid,
        shrinkage=shrink,
        ordered=ordered,
        unseen=unseen,
    )


def _check_shrinkage(shrinkage: float) -> float:
    """Validates ``shrinkage`` as a finite real number in ``[0.0, 1.0]``."""
    if isinstance(shrinkage, bool) or not isinstance(
        shrinkage, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"shrinkage must be a finite number in [0.0, 1.0]: {shrinkage=}"
        )
    value = float(shrinkage)
    if not (math.isfinite(value) and 0.0 <= value <= 1.0):
        raise ValueError(
            f"shrinkage must be a finite number in [0.0, 1.0]: {shrinkage=}"
        )
    return value


def _check_forecasts(
    forecasts: Mapping[str, _DistributionLike] | Sequence[_DistributionLike],
) -> tuple[list[str | None], list[_DistributionLike], bool]:
    """Validates ``forecasts`` and returns ``(names, members, is_class)``."""
    if isinstance(forecasts, (str, bytes, bytearray)):
        raise ValueError(
            "forecasts must be a mapping or sequence of distributions, not"
            f" {type(forecasts).__name__}"
        )
    names: list[str | None]
    members: list[_DistributionLike]
    if isinstance(forecasts, Mapping):
        if not forecasts:
            raise ValueError("forecasts must be non-empty")
        names = [str(key) for key in forecasts]
        members = list(forecasts.values())
    elif isinstance(forecasts, Sequence):
        if not forecasts:
            raise ValueError("forecasts must be non-empty")
        names = [None] * len(forecasts)
        members = list(forecasts)
    else:
        raise ValueError(
            "forecasts must be a mapping or sequence of distributions, not"
            f" {type(forecasts).__name__}"
        )
    first = members[0]
    if isinstance(first, _CONTINUOUS_TYPES):
        is_class = False
    elif isinstance(first, distributions.CategoricalDistribution):
        is_class = True
    else:
        raise ValueError(
            "forecasts must contain lazy Distribution or "
            f"CategoricalDistribution instances, got {type(first).__name__}"
        )
    expected_rows = len(first)
    if expected_rows < 1:
        raise ValueError("forecasts must contain at least 1 row")
    for idx, member in enumerate(members[1:], start=1):
        if is_class:
            if not isinstance(member, distributions.CategoricalDistribution):
                raise ValueError(
                    "forecasts cannot mix CategoricalDistribution and "
                    f"{type(member).__name__} (member {idx})"
                )
        elif not isinstance(member, _CONTINUOUS_TYPES):
            raise ValueError(
                "forecasts cannot mix continuous distributions and "
                f"{type(member).__name__} (member {idx})"
            )
        if len(member) != expected_rows:
            raise ValueError(
                "every forecast must have the same number of rows: "
                f"member 0 has {expected_rows}, member {idx} has {len(member)}"
            )
    return names, members, is_class


def _resolve_objective(
    objective: str,
    *,
    pooling: ensemble.Pooling,
    is_class: bool,
    ordered: bool,
) -> tuple[str, bool]:
    """Resolves ``objective`` and returns ``(canonical_name, convex)``."""
    if not isinstance(objective, str) or objective not in _VALID_OBJECTIVES:
        raise ValueError(
            f"objective must be one of {sorted(_VALID_OBJECTIVES)}, "
            f"got {objective!r}"
        )
    if is_class:
        if pooling == "quantile":
            raise ValueError(
                "pooling='quantile' is not defined for classification"
            )
        if objective == "auto":
            if pooling == "geometric":
                return "log_loss", True
            return ("rps" if ordered else "brier"), True
        if objective == "nll":
            canonical = "log_loss"
        elif objective == "crps":
            if not ordered:
                raise ValueError(
                    "objective='crps' maps to 'rps' for classification, "
                    "which requires ordered classes"
                )
            canonical = "rps"
        elif objective == "rps":
            if not ordered:
                raise ValueError("objective='rps' requires ordered classes")
            canonical = "rps"
        else:
            canonical = objective
        convex = pooling == "linear" or canonical == "log_loss"
        return canonical, convex
    if pooling == "quantile":
        if objective in ("auto", "crps"):
            return "crps", True
        raise ValueError(
            f"pooling='quantile' supports only objective='crps' for "
            f"regression, got {objective!r}"
        )
    if objective in ("brier", "log_loss", "rps"):
        raise ValueError(
            f"objective={objective!r} applies to classification, not regression"
        )
    if objective == "auto":
        return ("nll" if pooling == "geometric" else "crps"), True
    convex = pooling == "linear" or objective == "nll"
    return objective, convex


def _optimize_classification(
    names: list[str | None],
    members: list[distributions.CategoricalDistribution],
    y: npt.ArrayLike,
    *,
    pooling: ensemble.Pooling,
    objective: str,
    y_grid: grid_lib.GridLike,
    shrinkage: float,
    ordered: bool,
    unseen: metrics_lib.Unseen,
) -> WeightOptimizationResult:
    """Validates and optimizes weights for categorical forecasts."""
    if y_grid is not None:
        raise ValueError(
            f"y_grid applies to continuous distributions, not classification: "
            f"{y_grid=}"
        )
    if pooling == "quantile":
        raise ValueError("pooling='quantile' is not defined for classification")
    first = members[0]
    effective_ordered = ordered or first.ordered
    classes = first.classes
    aligned: list[_typing.FloatArray] = []
    for name, member in zip(names, members, strict=True):
        checked = ensemble._align_member_distribution(  # noqa: SLF001 - package-internal contract.
            member, classes, effective_ordered, member=name
        )
        aligned.append(checked.probabilities)
    canonical, convex = _resolve_objective(
        objective,
        pooling=pooling,
        is_class=True,
        ordered=effective_ordered,
    )
    codes, _ = metrics_lib._class_rows(  # noqa: SLF001 - package-internal contract.
        y,
        aligned[0],
        classes,
        unseen,
        has_rps=(canonical == "rps"),
        normalized=True,
    )
    if canonical == "rps" and bool((codes < 0).any()):
        raise ValueError(
            "objective='rps' cannot optimize weights with unseen labels; "
            "use unseen='raise' or another objective"
        )
    n_rows = int(codes.size)
    n_members = len(aligned)
    probas = np.stack(aligned, axis=0)  # (M, N, K)
    if pooling == "linear":
        if canonical == "brier":
            gram = _linear_brier_gram(probas, codes)
            return _solve_and_finalize_qp(
                gram,
                objective=canonical,
                pooling=pooling,
                n_rows=n_rows,
                shrinkage=shrinkage,
            )
        if canonical == "rps":
            gram = _linear_rps_gram(probas, codes)
            return _solve_and_finalize_qp(
                gram,
                objective=canonical,
                pooling=pooling,
                n_rows=n_rows,
                shrinkage=shrinkage,
            )
        p_true = _true_class_probs(probas, codes)
        eval_fn = _linear_nll_eval(p_true, metrics_lib.NLL_DENSITY_FLOOR)
        return _solve_and_finalize_convex(
            eval_fn,
            n_members=n_members,
            objective=canonical,
            pooling=pooling,
            n_rows=n_rows,
            shrinkage=shrinkage,
        )
    log_floor = ensemble.LOG_FLOOR / float(classes.size)
    log_probas = np.log(np.maximum(probas, log_floor))
    if canonical == "log_loss":
        eval_fn = _geometric_class_log_loss_eval(
            log_probas, codes, metrics_lib.NLL_DENSITY_FLOOR
        )
        return _solve_and_finalize_convex(
            eval_fn,
            n_members=n_members,
            objective=canonical,
            pooling=pooling,
            n_rows=n_rows,
            shrinkage=shrinkage,
        )
    if canonical == "brier":
        obj_fn = _geometric_class_brier_eval(log_probas, codes)
    else:
        obj_fn = _geometric_class_rps_eval(log_probas, codes)
    return _solve_and_finalize_nonconvex(
        obj_fn,
        n_members=n_members,
        objective=canonical,
        pooling=pooling,
        n_rows=n_rows,
        shrinkage=shrinkage,
    )


def _optimize_regression(
    members: list[_ContinuousDistribution],
    y: npt.ArrayLike,
    *,
    n_rows: int,
    pooling: ensemble.Pooling,
    objective: str,
    y_grid: grid_lib.GridLike,
    shrinkage: float,
    ordered: bool,
    unseen: metrics_lib.Unseen,
) -> WeightOptimizationResult:
    """Validates and optimizes weights for continuous forecasts."""
    if ordered:
        raise ValueError(
            "ordered=True applies to classification, not continuous "
            "distributions"
        )
    if unseen != "raise":
        raise ValueError(
            "unseen applies to classification, not continuous distributions: "
            f"{unseen=}"
        )
    canonical, _ = _resolve_objective(
        objective,
        pooling=pooling,
        is_class=False,
        ordered=False,
    )
    grid: grid_lib.Grid | None = (
        None if y_grid is None else grid_lib.as_grid(y_grid)
    )
    truth = _inputs.check_target(y, n_rows, names=("forecasts", "y"))
    n_members = len(members)
    if pooling == "linear":
        if canonical == "crps":
            if grid is None:
                gram = _linear_crps_native_gram(members, truth)
            else:
                gram = _linear_crps_grid_gram(members, truth, grid)
            return _solve_and_finalize_qp(
                gram,
                objective=canonical,
                pooling=pooling,
                n_rows=n_rows,
                shrinkage=shrinkage,
            )
        p_true = _continuous_density_at_truth(members, truth, grid)
        eval_fn = _linear_nll_eval(p_true, metrics_lib.NLL_DENSITY_FLOOR)
        return _solve_and_finalize_convex(
            eval_fn,
            n_members=n_members,
            objective=canonical,
            pooling=pooling,
            n_rows=n_rows,
            shrinkage=shrinkage,
        )
    pool_grid = _resolve_pool_grid(members, truth) if grid is None else grid
    if pooling == "quantile":
        q_stack = np.stack(
            [ensemble._quantiles(member, pool_grid) for member in members],  # noqa: SLF001 - package-internal contract.
            axis=0,
        )  # (M, N, K)
        eval_fn = _quantile_crps_eval(q_stack, ensemble.QUANTILE_LEVELS, truth)
        return _solve_and_finalize_convex(
            eval_fn,
            n_members=n_members,
            objective=canonical,
            pooling=pooling,
            n_rows=n_rows,
            shrinkage=shrinkage,
            use_newton=False,
        )
    floor = ensemble.LOG_FLOOR / (pool_grid.y_max - pool_grid.y_min)
    log_dens = np.stack(
        [
            ensemble._log_density(member, pool_grid, floor)  # noqa: SLF001 - package-internal contract.
            for member in members
        ],
        axis=0,
    )  # (M, N, B)
    if canonical == "nll":
        eval_fn = _geometric_continuous_nll_eval(
            log_dens, pool_grid, truth, metrics_lib.NLL_DENSITY_FLOOR
        )
        return _solve_and_finalize_convex(
            eval_fn,
            n_members=n_members,
            objective=canonical,
            pooling=pooling,
            n_rows=n_rows,
            shrinkage=shrinkage,
        )
    obj_fn = _geometric_continuous_crps_eval(log_dens, pool_grid, truth)
    return _solve_and_finalize_nonconvex(
        obj_fn,
        n_members=n_members,
        objective=canonical,
        pooling=pooling,
        n_rows=n_rows,
        shrinkage=shrinkage,
    )


# --------------------------------------------------------------------------
# Pooling grids and continuous helpers
# --------------------------------------------------------------------------


def _grid_from_edges(edges: _typing.FloatArray) -> grid_lib.Grid:
    """Builds a histogram Grid from sorted finite edges, handling < 3 edges."""
    unique = np.unique(edges)
    if unique.size >= 3:
        return grid_lib.Grid.from_edges(unique, normalization="histogram")
    if unique.size == 2:
        return grid_lib.Grid.linear(
            float(unique[0]),
            float(unique[1]),
            2,
            normalization="histogram",
        )
    return _ensemble.constant_grid(float(unique[0]))


def _inferred_member_grid(member: _ContinuousDistribution) -> grid_lib.Grid:
    """Infers a representative histogram Grid for one continuous forecast."""
    if isinstance(member, distributions.HistogramDistribution):
        return _grid_from_edges(member.bins)
    if isinstance(member, distributions.QuantileDistribution):
        _, knots = distributions._knots(member.quants, member.locs)  # noqa: SLF001 - package-internal contract.
        low = float(knots.min())
        high = float(knots.max())
        if low == high:
            return _ensemble.constant_grid(low)
        diffs = np.diff(knots, axis=1)
        positive = diffs[diffs > 0.0]
        if positive.size == 0:
            n_bins = ensemble.MIN_POOL_BINS
        else:
            width = float(np.median(positive))
            n_bins = math.ceil((high - low) / width)
        n_bins = min(
            max(n_bins, ensemble.MIN_POOL_BINS), ensemble.MAX_POOL_BINS
        )
        return grid_lib.Grid.linear(
            low, high, n_bins, normalization="histogram"
        )
    if member._all_histograms():  # noqa: SLF001 - package-internal contract.
        return _grid_from_edges(member.bins)
    lows: list[float] = []
    highs: list[float] = []
    widths: list[float] = []
    for weight, component in zip(
        member.weights, member.components, strict=True
    ):
        if weight <= 0.0:
            continue
        comp_grid = _inferred_member_grid(component)
        lows.append(comp_grid.y_min)
        highs.append(comp_grid.y_max)
        widths.append(float(np.median(comp_grid.widths)))
    low = min(lows)
    high = max(highs)
    if low == high:
        return _ensemble.constant_grid(low)
    min_width = min(widths)
    n_bins = (
        math.ceil((high - low) / min_width)
        if math.isfinite(min_width) and min_width > 0.0
        else ensemble.MAX_POOL_BINS
    )
    n_bins = min(max(n_bins, ensemble.MIN_POOL_BINS), ensemble.MAX_POOL_BINS)
    return grid_lib.Grid.linear(low, high, n_bins, normalization="histogram")


def _resolve_pool_grid(
    members: Sequence[_ContinuousDistribution],
    truth: _typing.FloatArray,
) -> grid_lib.Grid:
    """Builds the automatic pooling grid matching ``LazyEnsembleModel``."""
    member_grids = [_inferred_member_grid(member) for member in members]
    y_min = float(truth.min())
    y_max = float(truth.max())
    if y_min == y_max:
        union_start = min(grid.y_min for grid in member_grids)
        union_stop = max(grid.y_max for grid in member_grids)
        if union_start < union_stop:
            return ensemble._pool_grid(  # noqa: SLF001 - package-internal contract.
                (union_start, union_stop), member_grids, None
            )
        return _ensemble.constant_grid(y_min)
    return ensemble._pool_grid((y_min, y_max), member_grids, None)  # noqa: SLF001 - package-internal contract.


def _continuous_density_at_truth(
    members: Sequence[_ContinuousDistribution],
    truth: _typing.FloatArray,
    grid: grid_lib.Grid | None,
) -> _typing.FloatArray:
    """Evaluates each member's density at ``truth``, shape ``(N, M)``."""
    n_rows = truth.size
    n_members = len(members)
    p_true = np.empty((n_rows, n_members), dtype=np.float64)
    if grid is None:
        for col, member in enumerate(members):
            atom_mask = member._atom_at_truth(truth)  # noqa: SLF001 - package-internal contract.
            n_atoms = int(atom_mask.sum())
            if n_atoms > 0:
                raise ValueError(
                    "nll is undefined on a distribution with a point mass "
                    f"(atom) at the true value ({n_atoms} of {n_rows} rows in "
                    f"member {col}); pass an explicit y_grid to score on a "
                    "grid, or use 'crps'"
                )
            p_true[:, col] = member._pdf_rows(truth)  # noqa: SLF001 - package-internal contract.
        return p_true
    centers = grid.centers
    edges = grid.histogram_edges
    for col, member in enumerate(members):
        density = member.on_grid(grid)
        pdf_at_truth, _ = metrics_lib._at_truth(truth, centers, edges, density)  # noqa: SLF001 - package-internal contract.
        p_true[:, col] = np.asarray(pdf_at_truth, dtype=np.float64)
    return p_true


def _true_class_probs(
    probas: _typing.FloatArray, codes: _typing.IntArray
) -> _typing.FloatArray:
    """Extracts each member's true-class probability, shape ``(N, M)``."""
    n_members, n_rows, _ = probas.shape
    out = np.zeros((n_rows, n_members), dtype=np.float64)
    seen = codes >= 0
    if bool(seen.any()):
        rows = np.flatnonzero(seen)
        out[rows, :] = probas[:, rows, codes[rows]].T
    return out


# --------------------------------------------------------------------------
# Exact quadratic Gram matrices (Linear CRPS, Brier, RPS)
# --------------------------------------------------------------------------


def _eval_piecewise_cdf(
    knots: _typing.FloatArray,
    levels: _typing.FloatArray,
    x: _typing.FloatArray,
    *,
    left: bool,
) -> _typing.FloatArray:
    """Evaluates right-limit ``F(x+)`` or left-limit ``F(x-)`` exactly."""
    n_seg = knots.size - 1
    if n_seg <= 0:
        if left:
            return (x > knots[0]).astype(np.float64)
        return (x >= knots[0]).astype(np.float64)
    side: Literal["left", "right"] = "left" if left else "right"
    idx = np.clip(np.searchsorted(knots, x, side=side) - 1, 0, n_seg - 1)
    lo = knots[idx]
    hi = knots[idx + 1]
    width = hi - lo
    safe_w = np.where(width > 0.0, width, 1.0)
    frac = np.where(width > 0.0, np.clip((x - lo) / safe_w, 0.0, 1.0), 1.0)
    val = levels[idx] + frac * (levels[idx + 1] - levels[idx])
    if left:
        return np.where(x <= knots[0], 0.0, np.where(x > knots[-1], 1.0, val))
    return np.where(x < knots[0], 0.0, np.where(x >= knots[-1], 1.0, val))


def _piecewise_cdf_pair(
    knots: _typing.FloatArray,
    levels: _typing.FloatArray,
    query_left: _typing.FloatArray,
    query_right: _typing.FloatArray,
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """Evaluates ``(F(query_left+), F(query_right-))`` for one monotone CDF."""
    right = _eval_piecewise_cdf(knots, levels, query_left, left=False)
    left = _eval_piecewise_cdf(knots, levels, query_right, left=True)
    return right, left


def _collect_row_components(
    member: _ContinuousDistribution, row: int
) -> list[tuple[float, _typing.FloatArray, _typing.FloatArray]]:
    """Returns ``(weight, knots, levels)`` components for one row."""
    if isinstance(member, distributions.HistogramDistribution):
        probs = member.probabilities[row]
        levels = np.clip(np.concatenate([[0.0], np.cumsum(probs)]), 0.0, 1.0)
        levels[-1] = 1.0
        return [(1.0, member.bins, levels)]
    if isinstance(member, distributions.QuantileDistribution):
        levels, knots = distributions._knots(  # noqa: SLF001 - package-internal contract.
            member.quants, member.locs[row : row + 1]
        )
        return [(1.0, knots[0], levels)]
    parts: list[tuple[float, _typing.FloatArray, _typing.FloatArray]] = []
    for weight, comp in zip(member.weights, member.components, strict=True):
        if weight <= 0.0:
            continue
        for sub_w, sub_knots, sub_levels in _collect_row_components(comp, row):
            parts.append((float(weight) * sub_w, sub_knots, sub_levels))
    return parts


def _gram_from_interval_values(
    left_vals: _typing.FloatArray,
    right_vals: _typing.FloatArray,
    widths: _typing.FloatArray,
) -> _typing.FloatArray:
    """Exact Simpson Gram matrix for affine functions on intervals.

    Args:
        left_vals: Right-limit values ``F(t_r+) - 1[t_r >= y]``, shape
            ``(M, R)``.
        right_vals: Left-limit values ``F(t_{r+1}-) - 1[t_r >= y]``, shape
            ``(M, R)``.
        widths: Strictly positive interval widths ``t_{r+1} - t_r``, shape
            ``(R,)``.

    Returns:
        Symmetric PSD Gram matrix, shape ``(M, M)``.
    """
    mid_vals = 0.5 * (left_vals + right_vals)
    gram = (
        (left_vals * widths) @ left_vals.T
        + 4.0 * (mid_vals * widths) @ mid_vals.T
        + (right_vals * widths) @ right_vals.T
    ) / 6.0
    return 0.5 * (gram + gram.T)


def _linear_crps_native_gram(
    members: Sequence[_ContinuousDistribution],
    truth: _typing.FloatArray,
) -> _typing.FloatArray:
    """Exact union-knot CRPS Gram matrix ``Q`` with ``CRPS(w) = w @ Q @ w``."""
    n_members = len(members)
    n_rows = truth.size
    if all(isinstance(m, distributions.HistogramDistribution) for m in members):
        return _linear_crps_histogram_gram(
            members,  # type: ignore[arg-type]
            truth,
        )
    gram = np.zeros((n_members, n_members), dtype=np.float64)
    for row in range(n_rows):
        y_i = float(truth[row])
        member_parts = [_collect_row_components(m, row) for m in members]
        all_knots = [np.array([y_i], dtype=np.float64)]
        for parts in member_parts:
            for _, knots, _ in parts:
                all_knots.append(knots)
        union = np.unique(np.concatenate(all_knots))
        if union.size < 2:
            continue
        t_left = union[:-1]
        t_right = union[1:]
        widths = t_right - t_left
        indicator = (t_left >= y_i).astype(np.float64)
        left_vals = np.empty((n_members, widths.size), dtype=np.float64)
        right_vals = np.empty((n_members, widths.size), dtype=np.float64)
        for m_idx, parts in enumerate(member_parts):
            cdf_l = np.zeros(widths.size, dtype=np.float64)
            cdf_r = np.zeros(widths.size, dtype=np.float64)
            for weight, knots, levels in parts:
                r_lim, l_lim = _piecewise_cdf_pair(
                    knots, levels, t_left, t_right
                )
                cdf_l += weight * r_lim
                cdf_r += weight * l_lim
            left_vals[m_idx] = cdf_l - indicator
            right_vals[m_idx] = cdf_r - indicator
        gram += _gram_from_interval_values(left_vals, right_vals, widths)
    gram /= float(n_rows)
    return 0.5 * (gram + gram.T)


def _linear_crps_histogram_gram(
    members: Sequence[distributions.HistogramDistribution],
    truth: _typing.FloatArray,
) -> _typing.FloatArray:
    """Fast exact CRPS Gram matrix for all-histogram member forecasts."""
    n_members = len(members)
    n_rows = truth.size
    union_edges = np.unique(np.concatenate([m.bins for m in members]))
    n_base = union_edges.size
    t_left = union_edges[:-1]
    t_right = union_edges[1:]
    base_widths = t_right - t_left
    base_n = base_widths.size
    block_size = max(1, _BLOCK_BYTES // max(8 * n_members * max(n_base, 1), 1))
    gram = np.zeros((n_members, n_members), dtype=np.float64)
    for start in range(0, n_rows, block_size):
        stop = min(start + block_size, n_rows)
        n_block = stop - start
        c_left = np.zeros((n_block, n_members, base_n), dtype=np.float64)
        c_right = np.zeros((n_block, n_members, base_n), dtype=np.float64)
        for m_idx, member in enumerate(members):
            probs = member[start:stop].probabilities
            levels = np.clip(
                np.concatenate(
                    [
                        np.zeros((n_block, 1), dtype=np.float64),
                        np.cumsum(probs, axis=1),
                    ],
                    axis=1,
                ),
                0.0,
                1.0,
            )
            levels[:, -1] = 1.0
            for local in range(n_block):
                c_left[local, m_idx], c_right[local, m_idx] = (
                    _piecewise_cdf_pair(
                        member.bins, levels[local], t_left, t_right
                    )
                )
        for local in range(n_block):
            y_i = float(truth[start + local])
            gram += _split_row_gram(
                union_edges,
                c_left[local],
                c_right[local],
                base_widths,
                y_i,
            )
    gram /= float(n_rows)
    return 0.5 * (gram + gram.T)


def _split_row_gram(
    edges: _typing.FloatArray,
    c_left: _typing.FloatArray,
    c_right: _typing.FloatArray,
    base_widths: _typing.FloatArray,
    y_i: float,
) -> _typing.FloatArray:
    """Computes one row's exact CRPS Gram matrix by splitting at ``y_i``."""
    n_members = c_left.shape[0]
    if base_widths.size == 0:
        return np.zeros((n_members, n_members), dtype=np.float64)
    if y_i <= edges[0]:
        left_vals = c_left - 1.0
        right_vals = c_right - 1.0
        return _gram_from_interval_values(
            left_vals, right_vals, base_widths
        ) + (float(edges[0]) - y_i)
    if y_i >= edges[-1]:
        return _gram_from_interval_values(c_left, c_right, base_widths) + (
            y_i - float(edges[-1])
        )
    idx = int(np.searchsorted(edges, y_i, side="right")) - 1
    idx = min(max(idx, 0), base_widths.size - 1)
    indicator = np.zeros(base_widths.size, dtype=np.float64)
    indicator[idx:] = 1.0
    if y_i == edges[idx]:
        return _gram_from_interval_values(
            c_left - indicator, c_right - indicator, base_widths
        )
    # Split interval [edges[idx], edges[idx + 1]] into [edges[idx], y_i] and
    # [y_i, edges[idx + 1]] where each member's CDF is linear.
    w_full = base_widths[idx]
    w_lo = y_i - float(edges[idx])
    w_hi = float(edges[idx + 1]) - y_i
    frac = w_lo / w_full
    c_mid = c_left[:, idx] + frac * (c_right[:, idx] - c_left[:, idx])
    l_vals = np.empty((n_members, base_widths.size + 1), dtype=np.float64)
    r_vals = np.empty((n_members, base_widths.size + 1), dtype=np.float64)
    widths = np.empty(base_widths.size + 1, dtype=np.float64)
    if idx > 0:
        l_vals[:, :idx] = c_left[:, :idx]
        r_vals[:, :idx] = c_right[:, :idx]
        widths[:idx] = base_widths[:idx]
    l_vals[:, idx] = c_left[:, idx]
    r_vals[:, idx] = c_mid
    widths[idx] = w_lo
    l_vals[:, idx + 1] = c_mid - 1.0
    r_vals[:, idx + 1] = c_right[:, idx] - 1.0
    widths[idx + 1] = w_hi
    if idx + 1 < base_widths.size:
        l_vals[:, idx + 2 :] = c_left[:, idx + 1 :] - 1.0
        r_vals[:, idx + 2 :] = c_right[:, idx + 1 :] - 1.0
        widths[idx + 2 :] = base_widths[idx + 1 :]
    return _gram_from_interval_values(l_vals, r_vals, widths)


def _linear_crps_grid_gram(
    members: Sequence[_ContinuousDistribution],
    truth: _typing.FloatArray,
    grid: grid_lib.Grid,
) -> _typing.FloatArray:
    """Exact grid-CRPS Gram matrix for mixtures of ``member.on_grid(grid)``."""
    n_members = len(members)
    n_rows = truth.size
    centers = grid.centers
    edges = grid.histogram_edges
    if edges is None:
        nodes = centers
    else:
        nodes = np.asarray(edges, dtype=np.float64)
    widths = np.diff(nodes)
    cdfs = np.empty((n_rows, n_members, nodes.size), dtype=np.float64)
    for m_idx, member in enumerate(members):
        density = member.on_grid(grid)
        if edges is None:
            cdfs[:, m_idx, :] = metrics_lib._grid_cdf(centers, None, density)  # noqa: SLF001 - package-internal contract.
        else:
            mass = density * grid.widths
            cdfs[:, m_idx, 0] = 0.0
            cdfs[:, m_idx, 1:] = np.cumsum(mass, axis=1)
    gram = np.zeros((n_members, n_members), dtype=np.float64)
    for row in range(n_rows):
        gram += _split_row_gram(
            nodes,
            cdfs[row, :, :-1],
            cdfs[row, :, 1:],
            widths,
            float(truth[row]),
        )
    gram /= float(n_rows)
    return 0.5 * (gram + gram.T)


def _linear_brier_gram(
    probas: _typing.FloatArray, codes: _typing.IntArray
) -> _typing.FloatArray:
    """Exact unhalved Brier Gram matrix matching ``metrics.brier_score``."""
    n_members, n_rows, n_classes = probas.shape
    seen = codes >= 0
    onehot = np.zeros((n_rows, n_classes), dtype=np.float64)
    if bool(seen.any()):
        seen_idx = np.flatnonzero(seen)
        onehot[seen_idx, codes[seen_idx]] = 1.0
    unseen_const = float(np.sum(~seen)) / float(n_rows)
    residual = (probas - onehot[None, :, :]).reshape(n_members, -1)
    gram = (residual @ residual.T) / float(n_rows) + unseen_const
    return 0.5 * (gram + gram.T)


def _linear_rps_gram(
    probas: _typing.FloatArray, codes: _typing.IntArray
) -> _typing.FloatArray:
    """Exact RPS Gram matrix matching ``metrics.ranked_probability_score``."""
    n_members, n_rows, n_classes = probas.shape
    if n_classes <= 1:
        return np.zeros((n_members, n_members), dtype=np.float64)
    cdfs = np.cumsum(probas[:, :, :-1], axis=2)
    thresholds = np.arange(n_classes - 1)[None, :]
    target_cdf = (codes[:, None] <= thresholds).astype(np.float64)
    residual = (cdfs - target_cdf[None, :, :]).reshape(n_members, -1)
    gram = (residual @ residual.T) / float(n_rows)
    return 0.5 * (gram + gram.T)


# --------------------------------------------------------------------------
# Smooth convex and non-convex objective evaluators
# --------------------------------------------------------------------------


_EvalFn: TypeAlias = Callable[
    [_typing.FloatArray, bool],
    tuple[float, _typing.FloatArray, _typing.FloatArray | None],
]


def _linear_nll_eval(p_true: _typing.FloatArray, floor: float) -> _EvalFn:
    """Builds value, gradient, and Hessian evaluator for linear NLL/log loss."""
    n_rows = p_true.shape[0]
    row_max = np.max(p_true, axis=1)
    active = row_max > floor
    p_act = p_true[active]
    n_inactive = int(n_rows - p_act.shape[0])
    const_loss = -float(n_inactive) * math.log(floor) / float(n_rows)

    def evaluate(
        w: _typing.FloatArray, need_hess: bool = False
    ) -> tuple[float, _typing.FloatArray, _typing.FloatArray | None]:
        if p_act.shape[0] == 0:
            grad = np.zeros(p_true.shape[1], dtype=np.float64)
            hess = (
                np.zeros((p_true.shape[1], p_true.shape[1]), dtype=np.float64)
                if need_hess
                else None
            )
            return const_loss, grad, hess
        mix = p_act @ w
        above = mix > floor
        safe = np.where(above, mix, floor)
        loss = const_loss - float(np.sum(np.log(safe))) / float(n_rows)
        inv = np.where(above, 1.0 / safe, 0.0) / float(n_rows)
        grad = -(p_act.T @ inv)
        if not need_hess:
            return loss, grad, None
        inv_sq = np.where(above, 1.0 / (safe * safe), 0.0) / float(n_rows)
        hess = (p_act.T * inv_sq) @ p_act
        hess = 0.5 * (hess + hess.T)
        return loss, grad, hess

    return evaluate


def _geometric_softmax_nll_eval(
    log_terms: _typing.FloatArray,
    target_idx: _typing.IntArray,
    log_measure: _typing.FloatArray | None,
    floor: float,
) -> _EvalFn:
    """Shared strictly-convex geometric log-loss / NLL evaluator.

    Args:
        log_terms: Log densities or log probabilities, shape ``(M, N, B)``.
        target_idx: True class/bin index per row, shape ``(N,)``; negative
            entries mark unseen classes or out-of-grid truths, scored at
            ``-log(floor)``.
        log_measure: Optional ``log(widths)`` of shape ``(B,)`` for histogram
            integration; ``None`` uses counting measure.
        floor: Density/probability floor for negative ``target_idx`` entries.
    """
    n_members, n_rows, n_bins = log_terms.shape
    valid = target_idx >= 0
    valid_rows = np.flatnonzero(valid)
    valid_idx = target_idx[valid_rows]
    n_invalid = int(n_rows - valid_rows.size)
    const_loss = -float(n_invalid) * math.log(floor) / float(n_rows)
    terms_v = log_terms[:, valid_rows, :]  # (M, N_v, B)
    l_true = terms_v[:, np.arange(valid_rows.size), valid_idx]  # (M, N_v)
    block_size = max(1, _BLOCK_BYTES // max(8 * n_members * max(n_bins, 1), 1))

    def evaluate(
        w: _typing.FloatArray, need_hess: bool = False
    ) -> tuple[float, _typing.FloatArray, _typing.FloatArray | None]:
        n_valid = valid_rows.size
        if n_valid == 0:
            grad = np.zeros(n_members, dtype=np.float64)
            hess: _typing.FloatArray | None = (
                np.zeros((n_members, n_members), dtype=np.float64)
                if need_hess
                else None
            )
            return const_loss, grad, hess
        total_loss = 0.0
        grad = np.zeros(n_members, dtype=np.float64)
        hess = (
            np.zeros((n_members, n_members), dtype=np.float64)
            if need_hess
            else None
        )
        for start in range(0, n_valid, block_size):
            stop = min(start + block_size, n_valid)
            block = terms_v[:, start:stop, :]  # (M, b, B)
            scores = np.tensordot(w, block, axes=(0, 0))  # (b, B)
            shifted = scores if log_measure is None else scores + log_measure
            log_z = special.logsumexp(shifted, axis=1)
            true_scores = w @ l_true[:, start:stop]
            total_loss += float(np.sum(log_z - true_scores))
            probs = np.exp(shifted - log_z[:, None])  # (b, B)
            means = np.einsum("mbk,bk->mb", block, probs)  # (M, b)
            grad += np.sum(means - l_true[:, start:stop], axis=1)
            if hess is not None:
                centered = block - means[:, :, None]  # (M, b, B)
                weighted = centered * probs[None, :, :]
                hess += np.einsum("mbk,lbk->ml", weighted, centered)
        loss = const_loss + total_loss / float(n_rows)
        grad /= float(n_rows)
        if hess is not None:
            hess /= float(n_rows)
            hess = 0.5 * (hess + hess.T)
        return loss, grad, hess

    return evaluate


def _geometric_class_log_loss_eval(
    log_probas: _typing.FloatArray,
    codes: _typing.IntArray,
    floor: float,
) -> _EvalFn:
    """Convex geometric log-loss evaluator for classification."""
    return _geometric_softmax_nll_eval(log_probas, codes, None, floor)


def _geometric_continuous_nll_eval(
    log_dens: _typing.FloatArray,
    pool_grid: grid_lib.Grid,
    truth: _typing.FloatArray,
    floor: float,
) -> _EvalFn:
    """Convex geometric NLL evaluator on ``pool_grid``."""
    edges = pool_grid.edges
    bin_idx = distributions._closed_bucket(edges, truth)  # noqa: SLF001 - package-internal contract.
    inside = (truth >= edges[0]) & (truth <= edges[-1])
    target_idx = np.where(inside, bin_idx, -1).astype(np.intp)
    log_widths = np.log(pool_grid.widths)
    return _geometric_softmax_nll_eval(log_dens, target_idx, log_widths, floor)


def _quantile_crps_eval(
    q_stack: _typing.FloatArray,
    levels: _typing.FloatArray,
    truth: _typing.FloatArray,
) -> _EvalFn:
    """Convex quantile-pool CRPS value and exact gradient via pinball integral.

    For a piecewise-linear CDF through knots ``(q_{i,k}, tau_k)`` with
    ``tau_0 = 0`` and ``tau_{K-1} = 1``, CRPS equals
    ``integral_0^1 2 * rho_tau(y_i - q_i(tau)) dtau``.
    """
    n_members, n_rows, _ = q_stack.shape
    tau_lo = levels[:-1][None, :]
    tau_hi = levels[1:][None, :]
    dtau = (levels[1:] - levels[:-1])[None, :]
    c0 = (2.0 * tau_lo + tau_hi) / 3.0
    c1 = (tau_lo + 2.0 * tau_hi) / 3.0
    q_lo_stack = q_stack[:, :, :-1]
    q_hi_stack = q_stack[:, :, 1:]

    def evaluate(
        w: _typing.FloatArray, need_hess: bool = False
    ) -> tuple[float, _typing.FloatArray, _typing.FloatArray | None]:
        del need_hess
        locs = np.tensordot(w, q_stack, axes=(0, 0))  # (N, K)
        u0 = locs[:, :-1] - truth[:, None]
        u1 = locs[:, 1:] - truth[:, None]
        span = u1 - u0
        straddle = (u0 < 0.0) & (u1 > 0.0)
        safe_span = np.where(straddle, span, 1.0)
        s_star = np.where(
            u1 <= 0.0,
            1.0,
            np.where(u0 >= 0.0, 0.0, -u0 / safe_span),
        )
        one_minus = 1.0 - s_star
        d_q0 = dtau * (one_minus * one_minus - c0)
        d_q1 = dtau * (1.0 - s_star * s_star - c1)
        # Homogeneous degree-1 Euler identity gives exact segment CRPS.
        loss = float(np.sum(u0 * d_q0 + u1 * d_q1)) / float(n_rows)
        grad = (
            np.tensordot(d_q0, q_lo_stack, axes=([0, 1], [1, 2]))
            + np.tensordot(d_q1, q_hi_stack, axes=([0, 1], [1, 2]))
        ) / float(n_rows)
        return loss, grad, None

    return evaluate


def _geometric_class_brier_eval(
    log_probas: _typing.FloatArray, codes: _typing.IntArray
) -> Callable[[_typing.FloatArray], tuple[float, _typing.FloatArray]]:
    """Value and exact gradient for geometric pool + unhalved Brier score."""
    _, n_rows, n_classes = log_probas.shape
    seen = codes >= 0
    onehot = np.zeros((n_rows, n_classes), dtype=np.float64)
    if bool(seen.any()):
        seen_idx = np.flatnonzero(seen)
        onehot[seen_idx, codes[seen_idx]] = 1.0
    unseen_vec = (~seen).astype(np.float64)

    def evaluate(
        w: _typing.FloatArray,
    ) -> tuple[float, _typing.FloatArray]:
        scores = np.tensordot(w, log_probas, axes=(0, 0))
        scores -= np.max(scores, axis=1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=1, keepdims=True)
        diff = probs - onehot
        loss = float(np.sum(diff * diff) + np.sum(unseen_vec)) / float(n_rows)
        dl_dp = 2.0 * diff
        dot = np.sum(probs * dl_dp, axis=1, keepdims=True)
        dl_ds = probs * (dl_dp - dot)
        grad = np.tensordot(log_probas, dl_ds, axes=([1, 2], [0, 1])) / float(
            n_rows
        )
        return loss, grad

    return evaluate


def _geometric_class_rps_eval(
    log_probas: _typing.FloatArray, codes: _typing.IntArray
) -> Callable[[_typing.FloatArray], tuple[float, _typing.FloatArray]]:
    """Value and exact gradient for geometric pool + RPS."""
    n_members, n_rows, n_classes = log_probas.shape
    if n_classes <= 1:

        def zero_eval(
            w: _typing.FloatArray,
        ) -> tuple[float, _typing.FloatArray]:
            del w
            return 0.0, np.zeros(n_members, dtype=np.float64)

        return zero_eval
    thresholds = np.arange(n_classes - 1)[None, :]
    target_cdf = (codes[:, None] <= thresholds).astype(np.float64)

    def evaluate(
        w: _typing.FloatArray,
    ) -> tuple[float, _typing.FloatArray]:
        scores = np.tensordot(w, log_probas, axes=(0, 0))
        scores -= np.max(scores, axis=1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=1, keepdims=True)
        cdf = np.cumsum(probs[:, :-1], axis=1)
        diff = cdf - target_cdf
        loss = float(np.sum(diff * diff)) / float(n_rows)
        dl_dp = np.zeros((n_rows, n_classes), dtype=np.float64)
        dl_dp[:, :-1] = np.cumsum((2.0 * diff)[:, ::-1], axis=1)[:, ::-1]
        dot = np.sum(probs * dl_dp, axis=1, keepdims=True)
        dl_ds = probs * (dl_dp - dot)
        grad = np.tensordot(log_probas, dl_ds, axes=([1, 2], [0, 1])) / float(
            n_rows
        )
        return loss, grad

    return evaluate


def _geometric_continuous_crps_eval(
    log_dens: _typing.FloatArray,
    pool_grid: grid_lib.Grid,
    truth: _typing.FloatArray,
) -> Callable[[_typing.FloatArray], tuple[float, _typing.FloatArray]]:
    """Value and exact gradient for geometric pool + CRPS on ``pool_grid``."""
    edges = pool_grid.edges
    widths = pool_grid.widths
    log_widths = np.log(widths)
    n_members, n_rows, n_bins = log_dens.shape
    below_y = edges[1:][None, :] <= truth[:, None]
    above_y = edges[:-1][None, :] >= truth[:, None]
    straddle = (~below_y) & (~above_y)
    w_lo = np.where(straddle, truth[:, None] - edges[:-1][None, :], 0.0)
    w_hi = np.where(straddle, edges[1:][None, :] - truth[:, None], 0.0)
    alpha = np.where(straddle, w_lo / widths[None, :], 0.0)
    one_minus_alpha = 1.0 - alpha
    outside = np.maximum(edges[0] - truth, 0.0) + np.maximum(
        truth - edges[-1], 0.0
    )
    block_size = max(1, _BLOCK_BYTES // max(8 * n_members * max(n_bins, 1), 1))

    def evaluate(
        w: _typing.FloatArray,
    ) -> tuple[float, _typing.FloatArray]:
        total_loss = 0.0
        grad = np.zeros(n_members, dtype=np.float64)
        for start in range(0, n_rows, block_size):
            stop = min(start + block_size, n_rows)
            block = log_dens[:, start:stop, :]
            scores = np.tensordot(w, block, axes=(0, 0)) + log_widths
            scores -= np.max(scores, axis=1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=1, keepdims=True)
            cdf_full = np.concatenate(
                [
                    np.zeros((stop - start, 1), dtype=np.float64),
                    np.cumsum(probs, axis=1),
                ],
                axis=1,
            )
            f0 = cdf_full[:, :-1]
            f1 = cdf_full[:, 1:]
            ay = above_y[start:stop]
            st = straddle[start:stop]
            wl = w_lo[start:stop]
            wh = w_hi[start:stop]
            a = alpha[start:stop]
            oma = one_minus_alpha[start:stop]
            # Below truth: c = 0. Above truth: c = 1.
            u = np.where(ay, f0 - 1.0, f0)
            v = np.where(ay, f1 - 1.0, f1)
            seg_full = widths[None, :] * (u * u + u * v + v * v) / 3.0
            du_full = widths[None, :] * (2.0 * u + v) / 3.0
            dv_full = widths[None, :] * (u + 2.0 * v) / 3.0
            fy = oma * f0 + a * f1
            fy1 = fy - 1.0
            f11 = f1 - 1.0
            seg_st = (
                wl * (f0 * f0 + f0 * fy + fy * fy)
                + wh * (fy1 * fy1 + fy1 * f11 + f11 * f11)
            ) / 3.0
            dfy = (wl * (f0 + 2.0 * fy) + wh * (2.0 * fy1 + f11)) / 3.0
            du_st = wl * (2.0 * f0 + fy) / 3.0 + oma * dfy
            dv_st = wh * (fy1 + 2.0 * f11) / 3.0 + a * dfy
            seg = np.where(st, seg_st, seg_full)
            du = np.where(st, du_st, du_full)
            dv = np.where(st, dv_st, dv_full)
            total_loss += float(np.sum(seg) + np.sum(outside[start:stop]))
            # Internal CDF nodes k = 1, ..., B - 1 depend on bins 0..k-1.
            dl_df_internal = dv[:, :-1] + du[:, 1:]  # (b, B - 1)
            dl_dp = np.zeros((stop - start, n_bins), dtype=np.float64)
            dl_dp[:, :-1] = np.cumsum(dl_df_internal[:, ::-1], axis=1)[:, ::-1]
            dot = np.sum(probs * dl_dp, axis=1, keepdims=True)
            dl_ds = probs * (dl_dp - dot)
            grad += np.tensordot(block, dl_ds, axes=([1, 2], [0, 1]))
        return total_loss / float(n_rows), grad / float(n_rows)

    return evaluate


# --------------------------------------------------------------------------
# Simplex optimization solvers
# --------------------------------------------------------------------------


def _project_simplex(w: _typing.FloatArray) -> _typing.FloatArray:
    """Clamps ``w`` to non-negative values and normalizes to sum to ``1.0``."""
    out = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
    total = float(out.sum())
    if total <= 0.0 or not math.isfinite(total):
        return np.full(out.size, 1.0 / float(out.size), dtype=np.float64)
    return out / total


def _kkt_gap(w: _typing.FloatArray, grad: _typing.FloatArray) -> float:
    """Computes the simplex KKT residual for gradient ``grad`` at ``w``."""
    lam = float(w @ grad)
    dual_viol = lam - float(grad.min())
    active = w > 1e-12
    eq_viol = float(np.max(np.abs(grad[active] - lam))) if active.any() else 0.0
    return max(dual_viol, eq_viol)


def _slsqp_simplex(
    obj_grad: Callable[[_typing.FloatArray], tuple[float, _typing.FloatArray]],
    x0: _typing.FloatArray,
    *,
    ftol: float = 1e-15,
    maxiter: int = 500,
) -> tuple[_typing.FloatArray, float, int, bool]:
    """Minimizes a smooth function over the simplex using SLSQP."""
    n_members = x0.size
    constraint = {
        "type": "eq",
        "fun": lambda w: float(np.sum(w) - 1.0),
        "jac": lambda w: np.ones(w.size, dtype=np.float64),
    }
    bounds = [(0.0, 1.0)] * n_members
    res = optimize.minimize(
        obj_grad,
        x0,
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=constraint,
        options={"ftol": ftol, "maxiter": maxiter},
    )
    w = _project_simplex(res.x)
    loss, _ = obj_grad(w)
    return w, float(loss), int(res.nit), bool(res.success)


def _solve_simplex_qp(
    quad: _typing.FloatArray,
    lin: _typing.FloatArray | None = None,
    *,
    max_iter: int | None = None,
    tol: float = _KKT_TOL,
) -> tuple[_typing.FloatArray, int, bool]:
    """Solves ``min 0.5 w^T quad w + lin^T w`` over the probability simplex.

    Uses the exact closed form for ``M = 1, 2`` and a primal active-set KKT
    solver for ``M >= 3``, falling back to SLSQP if the active-set system is
    singular or degenerate.

    Args:
        quad: Symmetric PSD matrix, shape ``(M, M)``.
        lin: Optional linear term, shape ``(M,)``.
        max_iter: Maximum active-set iterations.
        tol: KKT gap convergence tolerance (relative to matrix scale).

    Returns:
        Tuple ``(weights, n_iter, converged)``.
    """
    n_members = quad.shape[0]
    sym = 0.5 * (quad + quad.T)
    c = np.zeros(n_members, dtype=np.float64) if lin is None else lin
    if n_members == 1:
        return np.array([1.0], dtype=np.float64), 0, True
    if n_members == 2:
        denom = float(sym[0, 0] + sym[1, 1] - 2.0 * sym[0, 1])
        num = float(sym[1, 1] - sym[0, 1] + c[1] - c[0])
        if denom <= 0.0:
            val_0 = 0.5 * float(sym[0, 0]) + float(c[0])
            val_1 = 0.5 * float(sym[1, 1]) + float(c[1])
            if val_0 < val_1:
                return np.array([1.0, 0.0], dtype=np.float64), 1, True
            if val_1 < val_0:
                return np.array([0.0, 1.0], dtype=np.float64), 1, True
            return np.array([0.5, 0.5], dtype=np.float64), 1, True
        w0 = min(max(num / denom, 0.0), 1.0)
        return np.array([w0, 1.0 - w0], dtype=np.float64), 1, True
    scale = max(float(np.max(np.abs(sym))), float(np.max(np.abs(c))), 1.0)
    h_s = sym / scale
    c_s = c / scale
    if float(np.max(np.abs(h_s))) == 0.0 and float(np.max(np.abs(c_s))) == 0.0:
        return np.full(n_members, 1.0 / float(n_members)), 0, True
    limit = max_iter if max_iter is not None else 10 * n_members + 50
    vertex_vals = 0.5 * np.diag(h_s) + c_s
    start_idx = int(np.argmin(vertex_vals))
    w = np.zeros(n_members, dtype=np.float64)
    w[start_idx] = 1.0
    free: list[int] = [start_idx]
    seen_sets: set[tuple[int, ...]] = set()
    need_fallback = False
    n_iter = 0
    for step in range(1, limit + 1):
        n_iter = step
        f_idx = np.asarray(free, dtype=np.intp)
        k_size = f_idx.size
        kkt = np.zeros((k_size + 1, k_size + 1), dtype=np.float64)
        kkt[:k_size, :k_size] = h_s[np.ix_(f_idx, f_idx)]
        kkt[:k_size, k_size] = -1.0
        kkt[k_size, :k_size] = 1.0
        rhs = np.zeros(k_size + 1, dtype=np.float64)
        rhs[:k_size] = -c_s[f_idx]
        rhs[k_size] = 1.0
        try:
            sol = np.linalg.solve(kkt, rhs)
        except np.linalg.LinAlgError:
            need_fallback = True
            break
        if not np.isfinite(sol).all():
            need_fallback = True
            break
        res_err = float(np.max(np.abs(kkt @ sol - rhs)))
        if res_err > 1e-9:
            need_fallback = True
            break
        w_star_f = sol[:k_size]
        if bool(np.all(w_star_f >= -1e-14)):
            w_cand = np.zeros(n_members, dtype=np.float64)
            w_cand[f_idx] = np.maximum(w_star_f, 0.0)
            w_cand = _project_simplex(w_cand)
            grad = h_s @ w_cand + c_s
            gap = _kkt_gap(w_cand, grad)
            w = w_cand
            if gap <= tol:
                return w, n_iter, True
            outside = [m for m in range(n_members) if m not in free]
            if not outside:
                return w, n_iter, bool(gap <= 1e-10)
            lam = float(w @ grad)
            best_out = min(outside, key=lambda m: float(grad[m]))
            if float(grad[best_out]) >= lam - tol:
                need_fallback = True
                break
            state = tuple(sorted([*free, best_out]))
            if state in seen_sets:
                need_fallback = True
                break
            seen_sets.add(state)
            free.append(best_out)
            continue
        direction_f = w_star_f - w[f_idx]
        neg = direction_f < -1e-15
        if not bool(neg.any()):
            need_fallback = True
            break
        ratios = np.where(
            neg, -w[f_idx] / np.where(neg, direction_f, -1.0), np.inf
        )
        drop_pos = int(np.argmin(ratios))
        alpha = float(min(max(ratios[drop_pos], 0.0), 1.0))
        w_new = np.zeros(n_members, dtype=np.float64)
        w_new[f_idx] = np.maximum(w[f_idx] + alpha * direction_f, 0.0)
        dropped = free.pop(drop_pos)
        w_new[dropped] = 0.0
        w = _project_simplex(w_new)
        if not free:
            need_fallback = True
            break
    else:
        need_fallback = True
    if not need_fallback:
        return w, n_iter, True

    def qp_obj(x: _typing.FloatArray) -> tuple[float, _typing.FloatArray]:
        hx = h_s @ x
        val = 0.5 * float(x @ hx) + float(c_s @ x)
        return val, hx + c_s

    w_sl, _, nit_sl, _ = _slsqp_simplex(qp_obj, w, ftol=1e-15, maxiter=1000)
    val_as, _ = qp_obj(w)
    val_sl, _ = qp_obj(w_sl)
    if val_sl <= val_as:
        w = w_sl
    gap = _kkt_gap(w, h_s @ w + c_s)
    return w, n_iter + nit_sl, bool(gap <= _KKT_ACCEPT_TOL)


def _solve_and_finalize_qp(
    gram: _typing.FloatArray,
    *,
    objective: str,
    pooling: ensemble.Pooling,
    n_rows: int,
    shrinkage: float,
) -> WeightOptimizationResult:
    """Solves ``min w @ gram @ w`` on the simplex and builds the result."""
    n_members = gram.shape[0]
    uniform = np.full(n_members, 1.0 / float(n_members), dtype=np.float64)
    if n_members == 1 or shrinkage == 1.0:
        weights = uniform
        n_iter = 0
        converged = True
    else:
        # Pass 2 * gram so 0.5 * w^T (2 * gram) w == w^T gram w.
        w_opt, n_iter, converged = _solve_simplex_qp(2.0 * gram)
        weights = _apply_shrinkage(w_opt, shrinkage)
    loss = float(weights @ gram @ weights)
    equal_loss = float(uniform @ gram @ uniform)
    return WeightOptimizationResult(
        weights=weights,
        objective=objective,
        pooling=pooling,
        loss=loss,
        equal_loss=equal_loss,
        convex=True,
        n_rows=n_rows,
        n_iter=n_iter,
        converged=converged,
    )


def _solve_and_finalize_convex(
    eval_fn: _EvalFn,
    *,
    n_members: int,
    objective: str,
    pooling: ensemble.Pooling,
    n_rows: int,
    shrinkage: float,
    use_newton: bool = True,
) -> WeightOptimizationResult:
    """Solves a smooth convex simplex problem and builds the result."""
    uniform = np.full(n_members, 1.0 / float(n_members), dtype=np.float64)
    equal_loss, _, _ = eval_fn(uniform, False)
    if n_members == 1 or shrinkage == 1.0:
        return WeightOptimizationResult(
            weights=uniform,
            objective=objective,
            pooling=pooling,
            loss=float(equal_loss),
            equal_loss=float(equal_loss),
            convex=True,
            n_rows=n_rows,
            n_iter=0,
            converged=True,
        )
    if use_newton:
        w_opt, n_iter, converged = _solve_convex_newton(eval_fn, n_members)
    else:

        def obj_grad(
            x: _typing.FloatArray,
        ) -> tuple[float, _typing.FloatArray]:
            loss_val, grad_val, _ = eval_fn(x, False)
            return float(loss_val), grad_val

        w_opt, loss_opt, n_iter, ok = _slsqp_simplex(
            obj_grad, uniform, ftol=1e-15, maxiter=500
        )
        _, grad_opt = obj_grad(w_opt)
        gap = _kkt_gap(w_opt, grad_opt)
        converged = bool(ok or gap <= _KKT_ACCEPT_TOL)
        # If SLSQP stalls away from the optimum, compare against vertices.
        best_loss = loss_opt
        for m_idx in range(min(n_members, _MAX_MULTISTART_VERTICES)):
            v = np.zeros(n_members, dtype=np.float64)
            v[m_idx] = 1.0
            v_loss, _ = obj_grad(v)
            if v_loss < best_loss:
                w_cand, c_loss, c_nit, c_ok = _slsqp_simplex(
                    obj_grad, v, ftol=1e-15, maxiter=500
                )
                n_iter += c_nit
                if c_loss < best_loss:
                    w_opt = w_cand
                    best_loss = c_loss
                    _, c_grad = obj_grad(w_opt)
                    converged = bool(
                        c_ok or _kkt_gap(w_opt, c_grad) <= _KKT_ACCEPT_TOL
                    )
    weights = _apply_shrinkage(w_opt, shrinkage)
    final_loss, _, _ = eval_fn(weights, False)
    return WeightOptimizationResult(
        weights=weights,
        objective=objective,
        pooling=pooling,
        loss=float(final_loss),
        equal_loss=float(equal_loss),
        convex=True,
        n_rows=n_rows,
        n_iter=n_iter,
        converged=converged,
    )


def _solve_convex_newton(
    eval_fn: _EvalFn,
    n_members: int,
    *,
    max_iter: int = 80,
    kkt_tol: float = _KKT_TOL,
) -> tuple[_typing.FloatArray, int, bool]:
    """Damped projected Newton solver on the simplex with SLSQP fallback."""
    w = np.full(n_members, 1.0 / float(n_members), dtype=np.float64)
    n_iter = 0
    for step in range(1, max_iter + 1):
        loss, grad, hess = eval_fn(w, True)
        if hess is None:
            raise RuntimeError("expected Hessian from convex evaluator")
        gap = _kkt_gap(w, grad)
        if gap <= kkt_tol:
            return w, n_iter, True
        n_iter = step
        h_scale = max(float(np.max(np.abs(np.diag(hess)))), 1.0)
        accepted = False
        for power in (-16, -12, -9, -6, -3, 0):
            reg = 0.0 if power == -16 else (10.0**power) * h_scale
            h_reg = hess + reg * np.eye(n_members, dtype=np.float64)
            u, _, _ = _solve_simplex_qp(h_reg, grad - h_reg @ w)
            direction = u - w
            slope = float(grad @ direction)
            if slope >= -1e-16:
                continue
            alpha = 1.0
            while alpha >= 1e-12:
                w_try = _project_simplex(w + alpha * direction)
                loss_try, _, _ = eval_fn(w_try, False)
                if math.isfinite(loss_try) and (
                    loss_try <= loss + 1e-4 * alpha * slope
                ):
                    w = w_try
                    accepted = True
                    break
                alpha *= 0.5
            if accepted:
                break
        if not accepted:
            break
    _, grad, _ = eval_fn(w, False)
    if _kkt_gap(w, grad) <= kkt_tol:
        return w, n_iter, True

    def obj_grad(x: _typing.FloatArray) -> tuple[float, _typing.FloatArray]:
        loss_val, grad_val, _ = eval_fn(x, False)
        return float(loss_val), grad_val

    w_sl, loss_sl, nit_sl, _ = _slsqp_simplex(
        obj_grad, w, ftol=1e-15, maxiter=500
    )
    loss_cur, _ = obj_grad(w)
    if loss_sl < loss_cur:
        w = w_sl
    _, grad_fin = obj_grad(w)
    converged = bool(_kkt_gap(w, grad_fin) <= _KKT_ACCEPT_TOL)
    return w, n_iter + nit_sl, converged


def _solve_and_finalize_nonconvex(
    obj_fn: Callable[[_typing.FloatArray], tuple[float, _typing.FloatArray]],
    *,
    n_members: int,
    objective: str,
    pooling: ensemble.Pooling,
    n_rows: int,
    shrinkage: float,
) -> WeightOptimizationResult:
    """Multi-start SLSQP over the simplex for explicit non-convex overrides."""
    uniform = np.full(n_members, 1.0 / float(n_members), dtype=np.float64)
    equal_loss, _ = obj_fn(uniform)
    if n_members == 1 or shrinkage == 1.0:
        return WeightOptimizationResult(
            weights=uniform,
            objective=objective,
            pooling=pooling,
            loss=float(equal_loss),
            equal_loss=float(equal_loss),
            convex=False,
            n_rows=n_rows,
            n_iter=0,
            converged=True,
        )
    starts: list[_typing.FloatArray] = [uniform]
    n_vertices = min(n_members, _MAX_MULTISTART_VERTICES)
    for m_idx in range(n_vertices):
        vertex = np.zeros(n_members, dtype=np.float64)
        vertex[m_idx] = 1.0
        starts.append(vertex)
    rng = np.random.default_rng(_MULTISTART_SEED)
    for _ in range(_N_DIRICHLET_STARTS):
        starts.append(rng.dirichlet(np.ones(n_members, dtype=np.float64)))
    best_w = uniform
    best_loss = float(equal_loss)
    best_ok = False
    total_iter = 0
    for start in starts:
        s_loss, _ = obj_fn(start)
        if s_loss < best_loss:
            best_w = start
            best_loss = float(s_loss)
            best_ok = True
        w_cand, c_loss, nit, ok = _slsqp_simplex(
            obj_fn, start, ftol=1e-13, maxiter=300
        )
        total_iter += nit
        if c_loss < best_loss:
            best_w = w_cand
            best_loss = float(c_loss)
            best_ok = ok
        elif c_loss == best_loss and ok:
            best_ok = True
    weights = _apply_shrinkage(best_w, shrinkage)
    final_loss, _ = obj_fn(weights)
    return WeightOptimizationResult(
        weights=weights,
        objective=objective,
        pooling=pooling,
        loss=float(final_loss),
        equal_loss=float(equal_loss),
        convex=False,
        n_rows=n_rows,
        n_iter=total_iter,
        converged=bool(best_ok),
    )


def _apply_shrinkage(
    weights: _typing.FloatArray, shrinkage: float
) -> _typing.FloatArray:
    """Applies linear shrinkage toward uniform weights on the simplex."""
    if shrinkage == 0.0:
        return _project_simplex(weights)
    n_members = weights.size
    return _project_simplex(
        (1.0 - shrinkage) * weights + shrinkage / float(n_members)
    )
