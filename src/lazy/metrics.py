# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Metrics for conditional density estimates of a continuous target.

The definitions are those of the LSST DESC PZ Data Challenge (DC1, Schmidt et
al. 2020), read off ``LSSTDESC/PZDC1paper/metric_scripts/individual_metrics.py``
rather than paraphrased, so on DC1's data the numbers match its Tables 2, 3
and B1. Nothing else about them is specific to redshifts.

The PDF metrics -- the CDE loss, the PIT and its goodness-of-fit statistics --
apply to any continuous target. The point metrics take ``scale``: ``"none"``
(the default) measures the plain residual ``y_pred - y_true``, in the target's
units, and so the outlier thresholds (the 0.06 floor, the fixed 0.15) are in
those units too; ``"1+y"`` divides it by ``1 + y_true``, the photometric-
redshift convention, which DC1's published numbers need. The tables say which
in their ``scale`` column.

Point estimates (DC1 Appendix B1), with ``e`` the residual::

    e         = y_pred - y_true                (scale="none")
              = (y_pred - y_true) / (1 + y_true)   (scale="1+y")
    bias      = median(e)
    sigma_IQR = (Q75 - Q25) / 1.349
    sigma_MAD = 1.4826 * median(|e - median(e)|)
    outlier   = fraction(|e| > max(0.06, 3 * sigma_IQR))

PDF metrics on a grid of bin centers (:class:`lazy.grid.Grid`)::

    CDE loss  = mean_i [ trapz(p_i^2, y) - 2 p_i(y nearest to y_true_i) ]
    PIT_i     = integral of the gridded (linearly interpolated) p_i up to
                y_true_i
    KS, CvM   = one-sample goodness-of-fit statistics of the PIT sample
                against U(0, 1) (DC1 used skgof; scipy.stats gives the
                identical statistics)
    AD        = DC1 discards PIT values outside (vmin, vmax) -- the
                statistic diverges at 0 and 1 -- and runs a one-sample
                Anderson-Darling test of the survivors against
                U(vmin, vmax). DC1 reports two cuts; AD_CUTS holds them.

Proper scoring rules (Gneiting & Raftery 2007), on the same grids::

    CRPS      = mean_i integral (F_i(y) - 1{y >= y_true_i})^2 dy, with F_i
                the CDF of the gridded p_i (piecewise linear between grid
                points, or between bin edges on a histogram grid)
    NLL       = mean_i -log max(p_i(y_true_i), NLL_DENSITY_FLOOR), with
                p_i(y_true_i) the density the CDE loss reads

Quantile predictions (Koenker & Bassett 1978)::

    pinball   = mean_{i,k} rho_{tau_k}(y_true_i - q_ik), with
                rho_tau(u) = max(tau * u, (tau - 1) * u)

The nearest-grid-point likelihood (rather than linear interpolation) is also
what the Cal-PIT reference implementation uses, and is exact for the
piecewise-constant densities this package produces.

Every function that takes ``y_grid`` accepts either the bin centers, shape
(g,), or the :class:`lazy.grid.Grid` itself. Pass the grid: its normalization
convention then comes with it, so densities from a model's
histogram-normalized native grid are scored exactly rather than by the
trapezoid rule over their centers. With bare centers, the densities are
trapezoid-normalized. To score densities that are constant across each bin on
edges ``e``, pass ``lazy.Grid.from_edges(e)`` (which uses ``"histogram"``
normalization by default).

Typical usage example::

  pdfs = model.predict_proba(X_test)
  table = metrics.summarize(
      y_true, model.grid_, pdfs, point="mode", label="tabfm")
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import dataclasses
import functools
import operator
from typing import Any, Literal, NamedTuple, overload, TypeAlias

import array_api_compat
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from lazy import _arrays
from lazy import _inputs
from lazy import _typing
from lazy import _warnings
from lazy import distributions
from lazy import grid as grid_lib

Scale: TypeAlias = Literal["1+y", "none"]
"""How the point metrics scale a residual. ``"none"`` leaves ``y_pred - y_true``
as it is; ``"1+y"`` divides it by ``1 + y_true`` (the photometric-redshift
convention, needed for DC1's numbers).
"""
SCALES: tuple[str, ...] = ("1+y", "none")
"""The accepted values of ``scale``."""

OUTLIER_FLOOR = 0.06
"""The smallest outlier threshold of :func:`point_metrics`. A residual is an
outlier when its size exceeds ``max(OUTLIER_FLOOR, 3 * sigma_IQR)``.
"""
DC1_OUTLIER_THRESHOLD = 0.15
"""The fixed outlier threshold of DC1's ``outlier_rate_015``."""
PIT_EXTREME = 1e-4
"""How close to 0 or 1 a PIT value is to count in ``pit_outlier_rate``."""
NLL_DENSITY_FLOOR = 1e-12
"""The density below which :func:`nll` clips, in the target's inverse units. A
zero density at the truth (a truth off the grid, an empty bin) then scores
``-log(1e-12) ~ 27.6`` rather than infinity.
"""
AD_CUTS = ((0.05, 0.95), (0.01, 0.99))
"""The two Anderson-Darling cut ranges that DC1 tabulates (AD1, AD2). DC1's
script also computed (0.1, 0.9), which the paper does not quote.
"""


@dataclasses.dataclass(frozen=True)
class PointMetrics:
    """The DC1 Appendix B1 point-estimate statistics for one sample.

    All statistics are of the residual ``e``: by default the plain
    ``y_pred - y_true``, in the target's units (the thresholds too), or
    ``(y_pred - y_true) / (1 + y_true)`` when :attr:`scale` is ``"1+y"``.

    Attributes:
        n: Number of objects.
        bias: Median of ``e``.
        sigma_mad: ``1.4826 * median(|e - median(e)|)``.
        sigma_iqr: Interquartile range of ``e`` divided by 1.349.
        outlier_rate: Fraction of objects with
            ``|e| > outlier_threshold``.
        outlier_threshold: ``max(0.06, 3 * sigma_iqr)``.
        outlier_rate_015: Fraction of objects with ``|e| > 0.15``.
        median_abs_error: Median of ``|e|``.
        scale: The residual's scaling, ``"1+y"`` or ``"none"``.
    """

    n: int
    bias: float
    sigma_mad: float
    sigma_iqr: float
    outlier_rate: float
    outlier_threshold: float
    outlier_rate_015: float
    median_abs_error: float
    scale: str = "none"

    def as_dict(self) -> dict[str, float | int | str]:
        """Returns the metrics as a plain dict, for building a table row."""
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class PDFMetrics:
    """The DC1 conditional-density and PIT statistics for one sample.

    Attributes:
        n: Number of objects.
        cde_loss: Conditional-density-estimate loss (see :func:`cde_loss`).
        pit_ks: Kolmogorov-Smirnov statistic of the PIT against U(0, 1).
        pit_ks_pvalue: Its p-value.
        pit_cvm: Cramer-von Mises statistic of the PIT against U(0, 1).
        pit_ad1: DC1 Anderson-Darling statistic for the first cut of
            :data:`AD_CUTS`.
        pit_ad2: The same for the second cut.
        pit_rmse: RMS difference between the sorted PIT values and the
            uniform quantiles.
        pit_kl: KL divergence of the binned PIT histogram from uniform.
        pit_outlier_rate: Fraction of PIT values within :data:`PIT_EXTREME`
            of 0 or 1.
        crps: Continuous ranked probability score (see :func:`crps`), in
            the target's units; NaN when not computed.
        nll: Negative log predictive density at the truth (see
            :func:`nll`); NaN when not computed.
    """

    n: int
    cde_loss: float
    pit_ks: float
    pit_ks_pvalue: float
    pit_cvm: float
    pit_ad1: float
    pit_ad2: float
    pit_rmse: float
    pit_kl: float
    pit_outlier_rate: float
    crps: float
    nll: float

    def as_dict(self) -> dict[str, float | int]:
        """Returns the metrics as a plain dict, for building a table row."""
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------
# Point estimates
# --------------------------------------------------------------------------


def scaled_residual(
    y_true: npt.ArrayLike, y_pred: npt.ArrayLike
) -> _typing.FloatArray:
    """The scaled residual ``(y_pred - y_true) / (1 + y_true)``.

    The residual of the point metrics under ``scale="1+y"``. It suits a
    target whose errors grow in proportion to ``1 + y``: photometric
    redshifts, whose errors scale with the observed wavelength shift, so
    that a 0.05 error at y = 0.2 and at y = 1.5 become comparable.

    Args:
        y_true: True values, finite, shape (n,).
        y_pred: Point estimates, finite, shape (n,).

    Returns:
        The scaled residuals ``e``, shape (n,).
    """
    truth, pred = _check_pair(y_true, y_pred)
    return (pred - truth) / (1.0 + truth)


def point_metrics(
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
    *,
    scale: Scale = "none",
) -> PointMetrics:
    """Bias, scatter and outlier rate of a set of point estimates.

    ``sigma_iqr`` and ``sigma_mad`` are both robust widths; they differ when
    the residual distribution has heavy tails, and reporting both is what DC1
    does. The outlier threshold is ``max(0.06, 3 * sigma_IQR)``, so a model
    with tiny scatter is not credited for having few "outliers" merely
    because its own threshold shrank.

    Args:
        y_true: True values, finite, shape (n,).
        y_pred: Point estimates, finite, shape (n,).
        scale: ``"none"`` (the default) for the plain residual
            ``y_pred - y_true``, every statistic and both outlier thresholds
            then in the target's units; ``"1+y"`` for residuals scaled by
            ``1 + y_true``, the photometric-redshift convention and DC1's.

    Returns:
        The statistics.
    """
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}: {scale=}")
    if scale == "1+y":
        e = scaled_residual(y_true, y_pred)
    else:
        truth, pred = _check_pair(y_true, y_pred)
        e = pred - truth
    median = float(np.median(e))
    q25, q75 = np.percentile(e, [25.0, 75.0])
    sigma_iqr = float((q75 - q25) / 1.349)
    threshold = max(OUTLIER_FLOOR, 3.0 * sigma_iqr)
    return PointMetrics(
        n=int(e.size),
        bias=median,
        sigma_mad=float(1.4826 * np.median(np.abs(e - median))),
        sigma_iqr=sigma_iqr,
        outlier_rate=float(np.mean(np.abs(e) > threshold)),
        outlier_threshold=float(threshold),
        outlier_rate_015=float(np.mean(np.abs(e) > DC1_OUTLIER_THRESHOLD)),
        median_abs_error=float(np.median(np.abs(e))),
        scale=scale,
    )


def _check_pair(
    y_true: npt.ArrayLike, y_pred: npt.ArrayLike
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """True values and point estimates as equal-length finite 1-D arrays."""
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if truth.shape != pred.shape or truth.ndim != 1:
        raise ValueError("y_true and y_pred must be equal-length 1D arrays")
    if not (np.isfinite(truth).all() and np.isfinite(pred).all()):
        raise ValueError("non-finite values supplied")
    return truth, pred


# --------------------------------------------------------------------------
# Grid PDFs
# --------------------------------------------------------------------------


def normalize_grid_pdfs(
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """Clip to non-negative, then renormalize each row to unit trapezoid mass.

    Trapezoid is the DC1/``qp`` convention
    (``Ensemble.evaluate(..., norm=True)``) and the one :func:`cde_loss`
    integrates with, so normalizing any other way would leave
    ``trapz(p) != 1`` inside the loss. Non-finite values are treated as zero,
    and a row with no mass left becomes a uniform density.

    Args:
        y_grid: Strictly increasing bin centers, shape (g,) with g >= 2, or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g).

    Returns:
        A tuple (grid, density) -- the centers as a float array, shape (g,),
        and the normalized densities, shape (n, g).
    """
    y_grid, bin_edges = _split_grid(y_grid)
    grid = np.asarray(y_grid, dtype=float)
    density = np.array(pdfs, dtype=float)
    if grid.ndim != 1 or density.ndim != 2 or density.shape[1] != grid.size:
        raise ValueError("expected y_grid shape (g,) and pdfs shape (n, g)")
    if grid.size < 2 or not np.all(np.diff(grid) > 0):
        raise ValueError(
            "y_grid must be strictly increasing with at least two points"
        )
    return grid, _normalized(grid, bin_edges, density)


def _normalized(
    grid: _typing.FloatArray, bin_edges: npt.ArrayLike | None, density: Any
) -> Any:
    """:func:`normalize_grid_pdfs`'s densities, for numpy's or torch's.

    Args:
        grid: Strictly increasing bin centers, shape (g,).
        bin_edges: The edges of a histogram grid, shape (g + 1,), or None
            for a trapezoid grid.
        density: Densities at the centers, shape (n, g): a numpy array,
            which is normalized in place, or a torch tensor.

    Returns:
        The normalized densities, of ``density``'s kind and shape.
    """
    xp = array_api_compat.array_namespace(density)
    finite = xp.isfinite(density)
    if not bool(xp.all(finite)):
        density = _arrays.put(density, ~finite, 0.0)
    density = _arrays.clip(density, 0.0)
    mass = _mass(grid, bin_edges, density)
    bad = ~(mass > 0)
    if bool(xp.any(bad)):
        density = _arrays.put(density, bad[:, None], 1.0)
        mass = _mass(grid, bin_edges, density)
    return _arrays.update(density, operator.truediv, mass[:, None])


def _mass(
    grid: _typing.FloatArray, bin_edges: npt.ArrayLike | None, density: Any
) -> Any:
    """Each row's mass by the grid's convention, shape (n,).

    On a histogram grid, ``sum(density * widths)``, one dot product per
    row, so a row's mass does not depend on how many rows come with it;
    ``density @ widths`` is one BLAS matrix-vector product, which rounds a
    row differently with the row count and would make chunked predictions
    differ from unchunked ones in the last bit.
    """
    if bin_edges is None:
        return _trapezoid(density, grid)
    xp = array_api_compat.array_namespace(density)
    widths = xp.asarray(_bin_widths(bin_edges, grid.size))
    return (density[:, None, :] @ widths[:, None])[:, 0, 0]


def _trapezoid(y: Any, x: _typing.FloatArray) -> Any:
    """``np.trapezoid(y, x, axis=1)`` by its own formula, for any array.

    Args:
        y: Values at ``x``, shape (n, g), a numpy array or a torch tensor.
        x: Strictly increasing points, shape (g,).

    Returns:
        The integral of each row, of ``y``'s kind and shape (n,).
    """
    xp = array_api_compat.array_namespace(y)
    return xp.sum(xp.asarray(np.diff(x)) * (y[:, 1:] + y[:, :-1]) / 2.0, axis=1)


def normalization_error(
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> _typing.FloatArray:
    """``|trapz(p, y) - 1|`` per row: the check callers assert on.

    Args:
        y_grid: Bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g).

    Returns:
        The absolute normalization error of each row, shape (n,).
    """
    y_grid, bin_edges = _split_grid(y_grid)
    grid = np.asarray(y_grid, dtype=float)
    if bin_edges is not None:
        widths = _bin_widths(bin_edges, grid.size)
        return np.abs(np.asarray(pdfs, dtype=float) @ widths - 1.0)
    return np.abs(
        np.trapezoid(np.asarray(pdfs, dtype=float), grid, axis=1) - 1.0
    )


def grid_cdf(
    y_grid: grid_lib.Grid | npt.ArrayLike,
    density: _typing.FloatArray,
) -> _typing.FloatArray:
    """Cumulative mass at each grid point, by the trapezoid rule of the norm.

    Args:
        y_grid: Bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        density: Densities at those centers, shape (n, g).

    Returns:
        The cumulative mass below each center, shape (n, g). By trapezoid
        column 0 is zero; for a histogram grid each entry is the mass below
        the bin's left edge plus half its own.
    """
    y_grid, bin_edges = _split_grid(y_grid)
    grid = np.asarray(y_grid, dtype=float)
    return _grid_cdf(grid, bin_edges, np.asarray(density, dtype=float))


def _grid_cdf(
    grid: _typing.FloatArray, bin_edges: npt.ArrayLike | None, density: Any
) -> Any:
    """:func:`grid_cdf` of numpy's or torch's densities, of their kind."""
    xp = array_api_compat.array_namespace(density)
    if bin_edges is not None:
        mass = density * xp.asarray(_bin_widths(bin_edges, grid.size))
        return xp.cumulative_sum(mass, axis=1) - 0.5 * mass
    increments = (
        0.5 * (density[:, 1:] + density[:, :-1]) * xp.asarray(np.diff(grid))
    )
    return xp.cumulative_sum(increments, axis=1, include_initial=True)


def mode(
    y_grid: grid_lib.Grid | npt.ArrayLike, density: npt.ArrayLike
) -> _typing.FloatArray:
    """DC1 ``z_PEAK``: the mode of the PDF.

    Args:
        y_grid: Bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        density: Densities at those centers, shape (n, g).

    Returns:
        The center of each row's highest bin, shape (n,).
    """
    y_grid, _ = _split_grid(y_grid)
    grid = np.asarray(y_grid, dtype=float)
    return grid[np.argmax(np.asarray(density, dtype=float), axis=1)]


def peak_mean(
    y_grid: grid_lib.Grid | npt.ArrayLike,
    density: npt.ArrayLike,
    frac: float = 0.05,
) -> _typing.FloatArray:
    """The mean over the main peak: DC1's ``z_WEIGHT`` (Dahlen et al. 2013).

    The main peak is the contiguous run of grid points containing the mode
    over which ``p(y) >= frac * p(mode)``; the result is the
    probability-weighted mean of ``y`` over that run.

    Args:
        y_grid: Bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        density: Densities at those centers, shape (n, g).
        frac: Fraction of the peak density that bounds the main peak.

    Returns:
        The main-peak weighted mean of each row, shape (n,). A peak one grid
        point wide falls back to the mode.
    """
    y_grid, bin_edges = _split_grid(y_grid)
    grid = np.asarray(y_grid, dtype=float)
    dens = np.asarray(density, dtype=float)
    n, g = dens.shape
    idx = np.arange(g)
    rows = np.arange(n)
    peak = np.argmax(dens, axis=1)
    below = dens < (frac * dens[rows, peak])[:, None]
    left = (
        np.maximum.accumulate(np.where(below, idx, -1), axis=1)[rows, peak] + 1
    )
    right = (
        np.minimum.accumulate(np.where(below, idx, g)[:, ::-1], axis=1)[
            :, ::-1
        ][rows, peak]
        - 1
    )
    inside = (idx[None, :] >= left[:, None]) & (idx[None, :] <= right[:, None])
    weights = dens * inside
    if bin_edges is not None:
        weights = weights * _bin_widths(bin_edges, g)
        mass = weights.sum(axis=1)
        weighted = weights @ grid
    else:
        mass = np.trapezoid(weights, grid, axis=1)
        weighted = np.trapezoid(weights * grid[None, :], grid, axis=1)
    # A peak one grid point wide integrates to zero mass; fall back to the mode.
    out = grid[peak].astype(float)
    np.divide(weighted, mass, out=out, where=mass > 0)
    return out


POINT_ESTIMATORS = ("mode", "peak_mean", "mean", "median")
"""The point estimates of a density, in the order :func:`grid_point_estimates`
returns them."""


def grid_point_estimates(
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> dict[str, _typing.FloatArray]:
    """Every point estimate of each row: mode, peak mean, mean and median.

    The densities are normalized first (see :func:`normalize_grid_pdfs`).
    For one estimate, :func:`grid_point_estimate` is cheaper.

    Args:
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g).

    Returns:
        A dict with keys ``"mode"``, ``"peak_mean"``, ``"mean"`` and
        ``"median"``, each an array of shape (n,).
    """
    _, bin_edges = _split_grid(y_grid)
    grid, density = normalize_grid_pdfs(y_grid, pdfs)
    return {
        method: _point_estimate(grid, density, method, bin_edges)
        for method in POINT_ESTIMATORS
    }


def grid_point_estimate(
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    method: str,
) -> _typing.FloatArray:
    """One point estimate of each row, as :func:`grid_point_estimates` gives it.

    Args:
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g).
        method: One of :data:`POINT_ESTIMATORS`.

    Returns:
        The estimate of each row, shape (n,).
    """
    # A set, so that an unhashable method raises TypeError.
    if method not in frozenset(POINT_ESTIMATORS):
        raise ValueError(
            f"method must be one of {POINT_ESTIMATORS}, got {method!r}"
        )
    _, bin_edges = _split_grid(y_grid)
    grid, density = normalize_grid_pdfs(y_grid, pdfs)
    return _point_estimate(grid, density, method, bin_edges)


def _checked_point_estimate(
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    point: str,
) -> _typing.FloatArray:
    """:func:`grid_point_estimate` for ``point``, checked after the densities.

    The grid and densities are validated first, and an unhashable ``point``
    raises TypeError, as ``evaluate_grid_pdfs`` and ``summarize`` always have.
    """
    _, bin_edges = _split_grid(y_grid)
    grid, density = normalize_grid_pdfs(y_grid, pdfs)
    if point not in frozenset(POINT_ESTIMATORS):
        raise ValueError(f"point must be one of {sorted(POINT_ESTIMATORS)}")
    return _point_estimate(grid, density, point, bin_edges)


def _point_estimate(
    grid: _typing.FloatArray,
    density: _typing.FloatArray,
    method: str,
    bin_edges: npt.ArrayLike | None,
) -> _typing.FloatArray:
    """One point estimate of normalized densities.

    On a histogram grid (``bin_edges`` given), ``mode`` is the center of the
    densest bin, ``mean`` the exact mean of the piecewise-constant density,
    ``median`` the exact inverse of its CDF at one half, and ``peak_mean``
    the main-peak mean with bin masses as weights.
    """
    if method == "mode":
        return mode(grid, density)
    if method == "peak_mean":
        return peak_mean(_with_edges(grid, bin_edges), density)
    if bin_edges is None:
        if method == "mean":
            return np.asarray(
                np.trapezoid(density * grid[None, :], grid, axis=1),
                dtype=np.float64,
            )
        return _trapezoid_median(grid, density)
    edges = np.asarray(bin_edges, dtype=float)
    widths = _bin_widths(edges, grid.size)
    mass = density * widths
    if method == "mean":
        return mass @ grid
    return _histogram_median(edges, widths, mass)


def _trapezoid_median(
    grid: _typing.FloatArray, density: _typing.FloatArray
) -> _typing.FloatArray:
    """Each row's median, interpolating its trapezoid CDF linearly."""
    rows = np.arange(len(density))
    cdf = grid_cdf(grid, density)
    right = np.clip(np.argmax(cdf >= 0.5, axis=1), 1, grid.size - 1)
    left = right - 1
    span = cdf[rows, right] - cdf[rows, left]
    frac = np.divide(
        0.5 - cdf[rows, left],
        span,
        out=np.zeros(len(density)),
        where=span > 0,
    )
    return grid[left] + frac * (grid[right] - grid[left])


def _histogram_median(
    edges: _typing.FloatArray,
    widths: _typing.FloatArray,
    mass: _typing.FloatArray,
) -> _typing.FloatArray:
    """Each row's median: the exact inverse of its piecewise-linear CDF."""
    rows = np.arange(len(mass))
    cumulative = np.cumsum(mass, axis=1)
    index = np.clip(np.argmax(cumulative >= 0.5, axis=1), 0, widths.size - 1)
    below = cumulative[rows, index] - mass[rows, index]
    fraction = np.divide(
        0.5 - below,
        mass[rows, index],
        out=np.zeros(len(mass)),
        where=mass[rows, index] > 0,
    )
    return edges[index] + np.clip(fraction, 0.0, 1.0) * widths[index]


def evaluate_grid_at_truth(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> tuple[
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
]:
    """Returns ``(grid, density, pdf_at_truth, pit)``.

    ``pdf_at_truth`` is the density at the grid point *nearest* the truth
    (the DC1 and Cal-PIT convention, exact for a piecewise-constant density);
    ``pit`` is the integral of the linearly interpolated density from the
    grid's left edge to the truth, which is what ``qp``'s gridded
    ``integrate`` computes.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g).

    Returns:
        A tuple (grid, density, pdf_at_truth, pit) -- the centers, shape (g,);
        the normalized densities, shape (n, g); the density at the truth,
        shape (n,), zero for a truth more than half a bin outside the grid;
        and the PIT values, shape (n,), in [0, 1].
    """
    _, bin_edges = _split_grid(y_grid)
    truth = np.asarray(y_true, dtype=float)
    grid, density = normalize_grid_pdfs(y_grid, pdfs)
    if truth.ndim != 1 or truth.size != len(density):
        raise ValueError("y_true must have one value per PDF")
    if not np.isfinite(truth).all():
        raise ValueError("y_true contains non-finite values")
    return grid, density, *_at_truth(truth, grid, bin_edges, density)


def _at_truth(
    truth: _typing.FloatArray,
    grid: _typing.FloatArray,
    bin_edges: npt.ArrayLike | None,
    density: Any,
) -> tuple[Any, Any]:
    """Returns a tuple (pdf_at_truth, pit) of normalized densities.

    As :func:`evaluate_grid_at_truth` gives them, for numpy's or torch's
    densities.

    Args:
        truth: Finite true values, shape (n,).
        grid: Strictly increasing bin centers, shape (g,).
        bin_edges: The edges of a histogram grid, shape (g + 1,), or None
            for a trapezoid grid.
        density: Normalized densities at the centers, shape (n, g).

    Returns:
        The density at each truth and its PIT value, each of ``density``'s
        kind and shape (n,).
    """
    if bin_edges is not None:
        return _histogram_at_truth(truth, bin_edges, density)
    xp = array_api_compat.array_namespace(density)
    rows = np.arange(truth.size)
    cdf = _grid_cdf(grid, None, density)
    right = np.clip(
        np.searchsorted(grid, truth, side="right"), 1, grid.size - 1
    )
    left = right - 1
    frac = np.clip((truth - grid[left]) / (grid[right] - grid[left]), 0.0, 1.0)
    nearest = np.clip(
        np.searchsorted(0.5 * (grid[1:] + grid[:-1]), truth, side="right"),
        0,
        grid.size - 1,
    )
    off = (truth < grid[0] - 0.5 * (grid[1] - grid[0])) | (
        truth > grid[-1] + 0.5 * (grid[-1] - grid[-2])
    )
    pdf_at_truth = xp.where(xp.asarray(off), 0.0, density[rows, nearest])
    pit = cdf[rows, left] + xp.asarray(frac) * (
        cdf[rows, right] - cdf[rows, left]
    )
    return pdf_at_truth, _pit(pit, truth <= grid[0], truth >= grid[-1])


def _pit(
    pit: Any, below: npt.NDArray[np.bool_], above: npt.NDArray[np.bool_]
) -> Any:
    """PIT values: 0 below the grid, 1 above it, within [0, 1] in between.

    Args:
        pit: The PIT values interpolated inside the grid, shape (n,), a
            numpy array the caller made or a torch tensor.
        below: Where the truth is below the grid, shape (n,).
        above: Where the truth is above the grid, shape (n,).

    Returns:
        The PIT values, of ``pit``'s kind and shape (n,).
    """
    pit = _arrays.put(pit, above, 1.0)
    pit = _arrays.put(pit, below, 0.0)
    # A cumulative sum of unit mass can round to just above one.
    return _arrays.clip(pit, 0.0, 1.0)


def cde_loss(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> float:
    """The conditional-density-estimate loss; lower is better.

    ``E[integral p^2] - 2 E[p(y_true)]`` is the L2 distance between the
    estimated and true conditional densities, up to a constant that does not
    depend on the estimator -- so it ranks methods without knowing the
    truth's density. It is the single number this project optimizes.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.

    Returns:
        The loss, averaged over objects.
    """
    terms, _ = per_object_scores(y_true, y_grid, pdfs)
    return float(np.mean(terms))


def per_object_scores(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """Each object's contribution to the CDE loss, and its PIT.

    :func:`cde_loss` is the mean of the first. For the CRPS and NLL as
    well, from one normalization, use :func:`per_object_metrics`.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.

    Returns:
        A tuple (cde_terms, pit) -- ``integral p_i^2 - 2 p_i(z_true_i)`` per
        object, shape (n,), and the PIT values, shape (n,).
    """
    rows = _checked_rows(y_true, y_grid, pdfs)
    return _cde_terms(rows), rows.pit


def crps(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> float:
    """The continuous ranked probability score; lower is better.

    ``CRPS = integral (F(y) - 1{y >= y_true})^2 dy`` is a strictly proper
    scoring rule (Gneiting & Raftery 2007): the squared distance between
    the predicted CDF and the step function at the truth. It is in the
    target's units, and for a point mass it reduces to the absolute error.
    The integral is exact for the CDF each convention implies (see
    :func:`per_object_crps`).

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.

    Returns:
        The score, averaged over objects, in the target's units.
    """
    return float(np.mean(per_object_crps(y_true, y_grid, pdfs)))


def per_object_crps(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> _typing.FloatArray:
    """Each object's continuous ranked probability score.

    The densities are normalized on the grid first (see
    :func:`normalize_grid_pdfs`), so no mass lies outside it: the CDF is 0
    below the first node and 1 above the last. Between nodes it is linear:
    on a trapezoid grid the nodes are the centers and the CDF takes the
    values of :func:`grid_cdf` there (the CDF the PIT interpolates); on a
    histogram grid the nodes are the bin edges, where the CDF of the
    piecewise-constant density is exactly linear. The squared difference
    from the step at the truth is then integrated exactly, piece by piece.
    A truth outside the grid adds its distance to the nearest end, over
    which the integrand is 1.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.

    Returns:
        The score of each object, shape (n,), in the target's units.
    """
    return _crps_terms(_checked_rows(y_true, y_grid, pdfs))


def nll(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    *,
    floor: float = NLL_DENSITY_FLOOR,
) -> float:
    """The mean negative log predictive density at the truth; lower is better.

    The logarithmic score, ``-log p(y_true)``, is strictly proper and local
    (Gneiting & Raftery 2007). Unlike the CDE loss and the CRPS it is
    unbounded, so one object with no density at its truth dominates the
    mean; the density is therefore clipped below at ``floor`` (see
    :func:`per_object_nll`). Its value depends on the target's units: a
    rescaling of ``y`` by ``a`` shifts it by ``log a``.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.
        floor: Positive density, in the target's inverse units, below which
            the density at the truth is clipped.

    Returns:
        The score, averaged over objects.
    """
    return float(np.mean(per_object_nll(y_true, y_grid, pdfs, floor=floor)))


def per_object_nll(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    *,
    floor: float = NLL_DENSITY_FLOOR,
) -> _typing.FloatArray:
    """Each object's negative log predictive density at its truth.

    The density at the truth is the one the CDE loss reads (see
    :func:`evaluate_grid_at_truth`): the nearest grid point's on a
    trapezoid grid, the bin's on a histogram grid, and zero off the grid.
    It is clipped below at ``floor``, so a zero density scores
    ``-log(floor)`` (about 27.6 for :data:`NLL_DENSITY_FLOOR`), a large
    but finite value.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.
        floor: Positive density, in the target's inverse units, below which
            the density at the truth is clipped.

    Returns:
        ``-log max(p_i(y_true_i), floor)`` for each object, shape (n,).
    """
    _check_floor(floor)
    return _nll_terms(_checked_rows(y_true, y_grid, pdfs, floor))


def per_object_metrics(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    *,
    floor: float = NLL_DENSITY_FLOOR,
) -> tuple[
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
]:
    """Every per-object score of each row, from one normalization.

    Each array equals what its own function returns:
    :func:`per_object_scores` (the CDE terms and PIT values),
    :func:`per_object_crps` and :func:`per_object_nll`. One normalization
    makes this cheaper than calling the three. :func:`summarize_scores`
    turns the arrays of blocks of rows, joined, into the :func:`summarize`
    table.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.
        floor: The NLL's density floor, as in :func:`per_object_nll`.

    Returns:
        A tuple (cde_terms, pit, crps_terms, nll_terms), each of shape (n,).
    """
    _check_floor(floor)
    rows = _checked_rows(y_true, y_grid, pdfs, floor)
    return _cde_terms(rows), rows.pit, _crps_terms(rows), _nll_terms(rows)


def _check_floor(floor: float) -> None:
    """Refuses an NLL floor that is not a positive finite number."""
    if not (np.isfinite(floor) and floor > 0):
        raise ValueError(f"floor must be positive and finite: {floor=}")


@dataclasses.dataclass(frozen=True)
class _Rows:
    """Normalized densities on a grid, and what the metrics read of them.

    The arrays are numpy's or torch's, of the densities' kind.

    Attributes:
        truth: Finite true values, shape (n,).
        centers: Strictly increasing bin centers, shape (g,).
        density: Normalized densities at the centers, shape (n, g).
        pdf_at_truth: The density at each truth, shape (n,), as
            :func:`evaluate_grid_at_truth` reads it.
        pit: The PIT value of each truth, shape (n,).
        edges: The edges of a histogram grid, shape (g + 1,), or None for
            a trapezoid grid.
        floor: The NLL's density floor, in the target's inverse units.
    """

    truth: _typing.FloatArray
    centers: _typing.FloatArray
    density: Any
    pdf_at_truth: Any
    pit: Any
    edges: npt.ArrayLike | None
    floor: float


def _checked_rows(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    floor: float = NLL_DENSITY_FLOOR,
) -> _Rows:
    """The rows of a public metric's arguments, once they are checked.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Bin centers, shape (g,), or a :class:`~lazy.grid.Grid`.
        pdfs: Densities at the centers, shape (n, g); a copy is normalized.
        floor: The NLL's density floor, already checked.

    Returns:
        The rows, as numpy arrays.
    """
    _, bin_edges = _split_grid(y_grid)
    truth = np.asarray(y_true, dtype=float)
    grid, density, pdf_at_truth, pit = evaluate_grid_at_truth(
        truth, y_grid, pdfs
    )
    return _Rows(truth, grid, density, pdf_at_truth, pit, bin_edges, floor)


def _cde_terms(rows: _Rows) -> Any:
    """``integral p_i^2 - 2 p_i(y_true_i)`` of each row, shape (n,)."""
    return (
        _integral_of_square(rows.centers, rows.density, rows.edges)
        - 2.0 * rows.pdf_at_truth
    )


def _nll_terms(rows: _Rows) -> Any:
    """``-log max(p_i(y_true_i), floor)`` of each row, shape (n,)."""
    xp = array_api_compat.array_namespace(rows.pdf_at_truth)
    p = rows.pdf_at_truth
    return -xp.log(xp.where(p < rows.floor, rows.floor, p))


def _crps_terms(rows: _Rows) -> Any:
    """The CRPS of each row, by its grid's convention, shape (n,)."""
    truth, centers, density = rows.truth, rows.centers, rows.density
    if rows.edges is None:
        return _arrays.crps_piecewise_linear(
            truth, centers, _grid_cdf(centers, None, density)
        )
    xp = array_api_compat.array_namespace(density)
    edges = np.asarray(rows.edges, dtype=float)
    mass = density * xp.asarray(_bin_widths(edges, centers.size))
    cdf = xp.cumulative_sum(mass, axis=1, include_initial=True)
    return _arrays.crps_piecewise_linear(truth, edges, cdf)


@dataclasses.dataclass(frozen=True)
class _Metric:
    """A score of densities on a grid, lower is better.

    Attributes:
        terms: The function of each row's term, whose mean is the score.
        label: The score's name in prose, such as ``"CRPS"``.
        units: The units of a term, such as ``"target units"``.
    """

    terms: Callable[[_Rows], Any]
    label: str
    units: str


_METRICS: dict[str, _Metric] = {
    "cde_loss": _Metric(_cde_terms, "CDE loss", "inverse target units"),
    "crps": _Metric(_crps_terms, "CRPS", "target units"),
    "nll": _Metric(_nll_terms, "NLL", "nats"),
}
"""Each score of densities on a grid, by name. :func:`_row_terms` computes
the terms from here, and :func:`lazy.interp.explain` names and orients its
attributions from here; :func:`summarize_scores` names its columns itself."""

DENSITY_SCORES: tuple[str, ...] = tuple(_METRICS)
"""The continuous density scores on a grid, each lower-is-better."""

SCORER_NAMES: tuple[str, ...] = (
    "auto",
    "crps",
    "cde_loss",
    "nll",
    "brier",
    "log_loss",
    "rps",
)
"""The score names :func:`density_scorer` accepts.

``"auto"`` selects the default score by task; each remaining name is a
lower-is-better score that :func:`density_scorer` negates so higher is better.
"""


def _pit_from_draws(
    dist: distributions.Distribution,
    truth: _typing.FloatArray,
    draws: _typing.FloatArray,
) -> _typing.FloatArray:
    """Computes each row's PIT using pre-drawn uniform variates at atoms."""
    right = dist._cdf_rows(truth)  # noqa: SLF001 - same package.
    mass = dist._pmf_rows(truth)  # noqa: SLF001 - same package.
    if mass is None:
        return right
    has_atom = mass > 0.0
    if not has_atom.any():
        return right
    left = dist._cdf_left_rows(truth)  # noqa: SLF001 - same package.
    step = np.maximum(right - left, 0.0)
    randomized = np.clip(left + draws * step, 0.0, 1.0)
    return np.where(has_atom, randomized, right)


def _trapezoid_ppf(
    grid: _typing.FloatArray,
    density: _typing.FloatArray,
    levels: _typing.FloatArray,
) -> _typing.FloatArray:
    """Inverse of a trapezoid-normalized CDF, linearly interpolated."""
    n_rows = len(density)
    rows = np.arange(n_rows)[:, None]
    cdf = grid_cdf(grid, density)
    q = levels[None, :]
    reached = cdf[:, None, :] >= q[:, :, None]
    # np.argmax returns 0 when rounding leaves cdf[:, -1] just below q.
    hit = np.any(reached, axis=2)
    right = np.where(
        hit,
        np.clip(np.argmax(reached, axis=2), 1, grid.size - 1),
        grid.size - 1,
    )
    left = right - 1
    span = cdf[rows, right] - cdf[rows, left]
    frac = np.divide(
        q - cdf[rows, left],
        span,
        out=np.zeros((n_rows, levels.size), dtype=np.float64),
        where=span > 0,
    )
    out = grid[left] + np.clip(frac, 0.0, 1.0) * (grid[right] - grid[left])
    return np.where(hit, out, grid[-1])


def _grid_intervals(
    grid: grid_lib.Grid,
    density: _typing.FloatArray,
    levels: Sequence[float],
) -> _typing.FloatArray:
    """Central credible intervals of normalized densities on ``grid``.

    Returns shape ``(n_rows, len(levels), 2)``.
    """
    q_list: list[float] = []
    for confidence in levels:
        tail = 0.5 * (1.0 - confidence)
        q_list.extend((tail, 1.0 - tail))
    q = np.asarray(q_list, dtype=np.float64)
    if grid.histogram_edges is not None:
        bounds = distributions.HistogramDistribution(
            grid.edges, density * grid.widths
        ).ppf(q)
    else:
        bounds = _trapezoid_ppf(grid.centers, density, q)
    return bounds.reshape(len(density), len(levels), 2)


def _warn_atom_scores(atom_totals: dict[str, int], n: int) -> None:
    """Emits one warning summarizing undefined native atom scores."""
    details = []
    if "nll" in atom_totals:
        details.append(f"nll at an atom on {atom_totals['nll']} of {n} rows")
    if "cde_loss" in atom_totals:
        details.append(
            f"cde_loss on distributions with an atom on"
            f" {atom_totals['cde_loss']} of {n} rows"
        )
    _warnings.warn(
        "undefined scores were set to NaN ("
        + "; ".join(details)
        + "); pass an explicit y_grid to score on a grid or use crps",
        _warnings.LazyWarning,
    )


def _native_row_terms(
    truth: _typing.FloatArray,
    dist: distributions.Distribution,
    names: Sequence[str],
    *,
    allow_atom_nan: bool = False,
    random_state: int | np.random.Generator | None = 0,
    pit_draws: _typing.FloatArray | None = None,
    compute_pit: bool = True,
) -> tuple[_typing.FloatArray, dict[str, _typing.FloatArray], dict[str, int]]:
    """Native PIT values and per-row score terms for one distribution chunk.

    Args:
        truth: Finite true target values, shape ``(n,)``.
        dist: Continuous distribution chunk with ``n`` rows.
        names: Unique regression score names from :data:`DENSITY_SCORES`.
        allow_atom_nan: If ``True``, set ``nll`` to ``NaN`` on rows with an
            atom at ``truth[i]`` and ``cde_loss`` to ``NaN`` on rows with an
            atom anywhere, instead of raising.
        random_state: Seed or NumPy Generator for randomized PIT draws at
            atoms when ``pit_draws`` is ``None``.
        pit_draws: Optional pre-drawn uniform variates, shape ``(n,)``, for
            chunk-invariant randomized PIT draws at atoms.
        compute_pit: If ``False``, skip PIT evaluation and return an empty
            array.

    Returns:
        Tuple ``(pit, terms, atom_counts)`` where ``atom_counts`` maps each
        affected score name (``"nll"``, ``"cde_loss"``) to its undefined row
        count.

    Raises:
        ValueError: If ``allow_atom_nan`` is ``False`` and a requested
            ``"nll"`` encounters an atom at truth or ``"cde_loss"``
            encounters an atom anywhere.
    """
    if not compute_pit:
        pit = np.empty(0, dtype=np.float64)
    elif pit_draws is not None:
        pit = _pit_from_draws(dist, truth, pit_draws)
    else:
        pit = dist.pit(truth, random_state=random_state)
    need_nll = "nll" in names
    need_cde = "cde_loss" in names
    nll_mask = np.zeros(dist.npdf, dtype=bool)
    cde_mask = np.zeros(dist.npdf, dtype=bool)
    atom_counts: dict[str, int] = {}
    pdf_at_truth: _typing.FloatArray | None = None
    if need_nll or need_cde:
        if need_nll:
            nll_mask = dist._atom_at_truth(truth)  # noqa: SLF001 - same package.
            n_nll = int(nll_mask.sum())
            if n_nll > 0:
                atom_counts["nll"] = n_nll
        if need_cde:
            cde_mask = dist._has_atom()  # noqa: SLF001 - same package.
            n_cde = int(cde_mask.sum())
            if n_cde > 0:
                atom_counts["cde_loss"] = n_cde
        if atom_counts and not allow_atom_nan:
            parts = []
            if "nll" in atom_counts:
                parts.append(
                    f"nll is undefined on a distribution with a point mass"
                    f" (atom) at the true value ({atom_counts['nll']} of"
                    f" {dist.npdf} rows in this chunk)"
                )
            if "cde_loss" in atom_counts:
                parts.append(
                    f"cde_loss is undefined on a distribution with a point"
                    f" mass (atom) anywhere ({atom_counts['cde_loss']} of"
                    f" {dist.npdf} rows in this chunk)"
                )
            raise ValueError(
                "; ".join(parts)
                + "; pass an explicit y_grid to score on a grid, or use"
                " 'crps'"
            )
        pdf_at_truth = dist._pdf_rows(truth)  # noqa: SLF001 - same package.
    terms: dict[str, _typing.FloatArray] = {}
    for name in names:
        if name == "crps":
            terms[name] = dist.crps(truth)
        elif name == "nll":
            assert pdf_at_truth is not None
            nll = -np.log(np.maximum(pdf_at_truth, NLL_DENSITY_FLOOR))
            if "nll" in atom_counts:
                nll = np.where(nll_mask, np.nan, nll)
            terms[name] = nll
        elif name == "cde_loss":
            assert pdf_at_truth is not None
            cde = dist._integral_sq() - 2.0 * pdf_at_truth  # noqa: SLF001 - same package.
            if "cde_loss" in atom_counts:
                cde = np.where(cde_mask, np.nan, cde)
            terms[name] = cde
        else:
            raise ValueError(
                f"unknown regression score {name!r}; expected one of"
                f" {DENSITY_SCORES}"
            )
    return pit, terms, atom_counts


def _row_terms(
    truth: _typing.FloatArray,
    grid: grid_lib.Grid,
    density: Any,
    names: Sequence[str],
) -> tuple[Any, dict[str, Any]]:
    """The PIT values and the named scores' terms of densities on a grid.

    Args:
        truth: Finite true values, shape (n,).
        grid: The grid the densities are on.
        density: Densities at its centers, shape (n, grid.n_bins): a numpy
            array, of which a float64 copy is normalized, or a torch tensor,
            whose autograd graph the terms keep.
        names: Keys of :data:`_METRICS`.

    Returns:
        A tuple (pit, terms): the PIT values, and each named score's terms
        by name, with the default NLL floor, each of ``density``'s kind and
        shape (n,).
    """
    if not array_api_compat.is_torch_array(density):
        density = np.array(density, dtype=np.float64)
    centers, edges = grid.centers, grid.histogram_edges
    density = _normalized(centers, edges, density)
    pdf_at_truth, pit = _at_truth(truth, centers, edges, density)
    rows = _Rows(
        truth, centers, density, pdf_at_truth, pit, edges, NLL_DENSITY_FLOOR
    )
    return pit, {name: _METRICS[name].terms(rows) for name in names}


def _negated_mean(terms: _typing.FloatArray) -> float:
    """Minus the mean of a score's terms, so that higher is better.

    Args:
        terms: Each row's term of a lower-is-better score, shape (n,).

    Returns:
        Minus their mean.
    """
    return -float(np.mean(terms))


# --------------------------------------------------------------------------
# scikit-learn scorers
# --------------------------------------------------------------------------


def density_scorer(
    score: str = "auto", y_grid: grid_lib.GridLike = None
) -> Callable[[Any, Any, npt.ArrayLike], float]:
    """A scikit-learn scorer for one score of the predicted distributions.

    scikit-learn's own scorers score ``predict``, a point estimate. This
    one scores the whole distribution, for ``GridSearchCV(scoring=...)``,
    ``cross_val_score`` or ``permutation_importance``::

        inspection.permutation_importance(
            model, X, y, scoring=metrics.density_scorer()
        )

    Each call of the scorer predicts ``X`` once, and computes only its own
    score. For regression with ``y_grid=None``, scores are computed directly
    on the native distribution (raising ``ValueError`` if ``"nll"`` encounters
    a point mass at the true value or ``"cde_loss"`` encounters a point mass
    anywhere); pass an explicit ``y_grid`` to score on a grid. For a classifier
    it indexes
    ``predict_proba`` by ``estimator.classes_`` (see
    :doc:`/guide/classification`). The estimator
    must be a model or a :class:`~lazy.pipeline.LazyPipeline`, not a
    scikit-learn ``Pipeline`` or a search object around one.

    Args:
        score: One of :data:`SCORER_NAMES`. ``"auto"`` (the default) picks
            :func:`crps` for regression, the full :func:`brier_score` for
            nominal classification, and :func:`ranked_probability_score` for
            ordered classification. The continuous density names are
            ``"crps"`` (:func:`crps`), ``"cde_loss"`` (:func:`cde_loss`),
            and ``"nll"`` (:func:`nll`). The class names are ``"brier"``
            (:func:`brier_score`, the unhalved sum over all classes),
            ``"log_loss"`` (:func:`log_loss`), and ``"rps"``
            (:func:`ranked_probability_score`, ordered classes only). For
            classifiers, ``"nll"`` maps to ``"log_loss"`` and ``"crps"``
            maps to ``"rps"`` on ordered classes.
        y_grid: The grid to score on; ``None`` scores regression models on the
            native distribution (raising ``ValueError`` if ``"nll"`` hits an
            atom at truth or ``"cde_loss"`` hits an atom anywhere). Pass one
            grid to compare estimators whose default grids differ.
            Classifiers refuse a grid and raise ``ValueError``.

    Returns:
        A picklable ``scorer(estimator, X, y)`` that returns minus the
        score, so that higher is better, as scikit-learn expects. Calling
        the returned scorer raises ``ValueError`` if ``score`` does not
        apply to the fitted estimator (a class-only score on a regressor,
        or ``"rps"`` or ``"crps"`` on a nominal classifier).

    Raises:
        ValueError: If ``score`` is not one of :data:`SCORER_NAMES`, or
            ``y_grid`` is not a grid.
    """
    if score not in SCORER_NAMES:
        raise ValueError(f"score must be one of {SCORER_NAMES}: {score=}")
    if y_grid is not None and not (
        isinstance(y_grid, str) and y_grid == grid_lib.NATIVE
    ):
        y_grid = grid_lib.as_grid(y_grid)
    return functools.partial(_negative_score, score=score, y_grid=y_grid)


def _negative_score(
    estimator: Any,
    X: Any,  # noqa: GS030 - scikit-learn's X, y.
    y: npt.ArrayLike,
    *,
    score: str,
    y_grid: grid_lib.GridLike,
) -> float:
    """Minus ``estimator``'s ``score`` of ``X`` and ``y``."""
    if not hasattr(estimator, "_row_scores"):
        raise TypeError(
            "density_scorer needs a lazy model or a LazyPipeline: got"
            f" {estimator!r}"
        )
    rows = estimator._row_scores(X, y, y_grid, (score,))  # noqa: SLF001 - lazy's own estimators.
    return _negated_mean(rows.terms[score])


# --------------------------------------------------------------------------
# Class probabilities
# --------------------------------------------------------------------------

Unseen: TypeAlias = Literal["raise", "floor"]
"""What the class scores do with a true label outside the classes."""

UNSEEN: tuple[str, ...] = ("raise", "floor")
"""The accepted values of ``unseen``: ``"raise"`` refuses such a label, and
``"floor"`` scores it as a class of probability 0, with a warning (the log
loss at :data:`NLL_DENSITY_FLOOR`; the RPS, which needs the label's rank
among the classes, is NaN). A missing label (None or NaN) is refused
either way."""

CLASS_SCORES: tuple[str, ...] = ("cde_loss", "brier", "log_loss", "rps")
"""The proper scores of class probabilities, each lower-is-better.

``cde_loss`` is :func:`class_cde_loss`, ``brier`` :func:`brier_score`,
``log_loss`` :func:`log_loss`, and ``rps`` :func:`ranked_probability_score`,
for ordinal classes only.
"""

CLASS_COUNTERPARTS: dict[str, str] = {
    "cde_loss": "cde_loss",
    "nll": "log_loss",
    "crps": "rps",
}
"""The class score that stands for each of :data:`DENSITY_SCORES`.

Each is the density score under the counting measure on the classes: the
CDE loss is ``sum_k p_k^2 - 2 p_y``, the NLL is the log loss, and the CRPS
of the class CDF over ordered classes one unit apart is the RPS.
:func:`density_scorer` maps continuous score names through these while also
accepting class score names directly.
"""

ECE_BINS = 15
"""The equal-count bins :func:`reliability` and
:func:`expected_calibration_error` use by default.
"""

DEFAULT_LEVELS: tuple[float, ...] = (0.68, 0.95)
"""The default credible-set and interval levels used by :func:`evaluate`."""

_BASE_CLASS_METRICS: tuple[str, ...] = (
    *CLASS_SCORES,
    "accuracy",
    "balanced_accuracy",
    "ece",
    "entropy",
)

_CONTINUOUS_POINT_METRICS: tuple[str, ...] = (
    "bias",
    "sigma_mad",
    "sigma_iqr",
    "outlier_rate",
    "outlier_threshold",
    "outlier_rate_015",
    "median_abs_error",
    "mae",
    "rmse",
)

_PIT_METRICS: tuple[str, ...] = (
    "pit_ks",
    "pit_ks_pvalue",
    "pit_cvm",
    "pit_ad1",
    "pit_ad2",
    "pit_rmse",
    "pit_kl",
    "pit_outlier_rate",
)

# Keeps legacy summarize_scores column order first, then appends mae and rmse.
_BASE_CONTINUOUS_METRICS: tuple[str, ...] = (
    "bias",
    "sigma_mad",
    "sigma_iqr",
    "outlier_rate",
    "outlier_threshold",
    "outlier_rate_015",
    "median_abs_error",
    "cde_loss",
    *_PIT_METRICS,
    "crps",
    "nll",
    "mae",
    "rmse",
)

_CLASS_ONLY_METRICS: frozenset[str] = frozenset(
    {
        "brier",
        "log_loss",
        "rps",
        "accuracy",
        "balanced_accuracy",
        "ece",
        "entropy",
        "set_size",
        "set_coverage",
    }
)

_REGRESSION_ONLY_METRICS: frozenset[str] = frozenset(
    {
        "crps",
        "nll",
        "bias",
        "mae",
        "rmse",
        "sigma_mad",
        "sigma_iqr",
        "median_abs_error",
        "outlier_rate",
        "outlier_threshold",
        "outlier_rate_015",
        "residual",
        "abs_error",
        "coverage",
        "width",
    }
)


class Evaluation(NamedTuple):
    """Result of :func:`evaluate` when ``rows=True``.

    Attributes:
        summary: One-row summary DataFrame of aggregated metrics.
        rows: Per-object DataFrame aligned with the input rows.
    """

    summary: pd.DataFrame
    rows: pd.DataFrame


def _format_level(level: float) -> str:
    """Validates one coverage level in ``(0, 1)`` and formats its suffix."""
    if isinstance(level, bool) or not isinstance(
        level, (int, float, np.number)
    ):
        raise ValueError(
            f"levels entries must be finite numbers in (0, 1): levels={level!r}"
        )
    value = float(level)
    _inputs.check_coverage(value, name="levels")
    return repr(value)


def _is_default_levels(levels: Any) -> bool:
    """Whether ``levels`` equals :data:`DEFAULT_LEVELS` without raising."""
    if levels is DEFAULT_LEVELS:
        return True
    if isinstance(levels, (str, bytes)):
        return False
    try:
        return tuple(levels) == DEFAULT_LEVELS
    except TypeError:
        return False


def _is_default_random_state(random_state: Any) -> bool:
    """Whether ``random_state`` is the default integer seed ``0``."""
    return (
        isinstance(random_state, int)
        and not isinstance(random_state, bool)
        and random_state == 0
    )


def _validate_class_evaluate_args(
    metrics: str | Sequence[str] | None,
    levels: Sequence[float],
    unseen: str,
    rows: Any,
    *,
    ordered: bool,
) -> tuple[tuple[tuple[float, str], ...], list[str]]:
    """Validates classification ``evaluate`` keyword arguments upfront."""
    if not isinstance(rows, bool):
        raise TypeError(f"rows must be a bool: {rows=}")
    if unseen not in UNSEEN:
        raise ValueError(f"unseen must be one of {UNSEEN}: {unseen=}")
    checked_levels = _check_levels(levels)
    selected = _resolve_class_metrics(metrics, checked_levels, ordered=ordered)
    return checked_levels, selected


def _check_levels(levels: Sequence[float]) -> tuple[tuple[float, str], ...]:
    """Validates a sequence of distinct coverage levels in ``(0, 1)``."""
    if isinstance(levels, (str, bytes)):
        raise ValueError(f"levels must be a sequence of numbers: {levels=}")
    try:
        items = list(levels)
    except TypeError as exc:
        raise ValueError(
            f"levels must be a sequence of numbers: {levels=}"
        ) from exc
    out: list[tuple[float, str]] = []
    seen: set[str] = set()
    for raw in items:
        tag = _format_level(raw)
        if tag in seen:
            raise ValueError(f"levels must be distinct: duplicate {tag}")
        seen.add(tag)
        out.append((float(raw), tag))
    return tuple(out)


def _validate_continuous_evaluate_args(
    point: str | None,
    y_grid: grid_lib.GridLike,
    scale: str,
    metrics: str | Sequence[str] | None,
    levels: Sequence[float],
    unseen: str,
    random_state: Any,
    rows: Any,
    *,
    has_default_grid: bool = False,
    point_arg_name: str = "point",
    allow_unseen: bool = False,
) -> tuple[
    str,
    grid_lib.Grid | None,
    tuple[tuple[float, str], ...],
    list[str],
    np.random.Generator,
]:
    """Validates continuous ``evaluate`` arguments before inference."""
    if not isinstance(rows, bool):
        raise TypeError(f"rows must be a bool: {rows=}")
    resolved_point = "median" if point is None else point
    if not (
        isinstance(resolved_point, str) and resolved_point in POINT_ESTIMATORS
    ):
        raise ValueError(
            f"{point_arg_name} must be one of {POINT_ESTIMATORS}, got {point!r}"
        )
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}: {scale=}")
    if unseen not in UNSEEN:
        raise ValueError(f"unseen must be one of {UNSEEN}: {unseen=}")
    if not allow_unseen and unseen != "raise":
        raise ValueError(
            "unseen applies to classification, not continuous distributions:"
            f" {unseen=}"
        )
    rng = np.random.default_rng(random_state)
    checked_grid: grid_lib.Grid | None
    if y_grid is None or (
        has_default_grid
        and isinstance(y_grid, str)
        and y_grid == grid_lib.NATIVE
    ):
        checked_grid = None
    else:
        checked_grid = grid_lib.as_grid(y_grid)
    if (
        resolved_point == "peak_mean"
        and y_grid is None
        and not has_default_grid
    ):
        raise ValueError(
            f"{point_arg_name}='peak_mean' requires an explicit y_grid on a"
            " retained distribution"
        )
    checked_levels = _check_levels(levels)
    selected = _resolve_continuous_metrics(metrics, checked_levels)
    return resolved_point, checked_grid, checked_levels, selected, rng


def _resolve_continuous_metrics(
    requested: str | Sequence[str] | None,
    checked_levels: tuple[tuple[float, str], ...],
) -> list[str]:
    """Resolves and validates requested metric names for continuous laws."""
    cov_cols = [f"coverage_{tag}" for _, tag in checked_levels]
    width_cols = [f"width_{tag}" for _, tag in checked_levels]
    if requested is None:
        defaults = list(_BASE_CONTINUOUS_METRICS)
        for _, tag in checked_levels:
            defaults.append(f"coverage_{tag}")
            defaults.append(f"width_{tag}")
        return defaults
    names: list[str]
    if isinstance(requested, str):
        names = [requested]
    else:
        try:
            raw = list(requested)
        except TypeError as exc:
            raise ValueError(
                f"metrics must be a string or sequence of strings: {requested=}"
            ) from exc
        if not raw:
            raise ValueError("metrics must be non-empty when supplied")
        if any(not isinstance(item, str) for item in raw):
            raise ValueError(f"metrics entries must be strings: {requested=}")
        names = raw
    valid = {*_BASE_CONTINUOUS_METRICS, *cov_cols, *width_cols}
    resolved: list[str] = []
    seen: set[str] = set()
    for name in names:
        if name == "coverage":
            if not cov_cols:
                raise ValueError(
                    "metrics includes 'coverage', which needs non-empty levels"
                )
            expanded = cov_cols
        elif name == "width":
            if not width_cols:
                raise ValueError(
                    "metrics includes 'width', which needs non-empty levels"
                )
            expanded = width_cols
        elif name in _CLASS_ONLY_METRICS or name.startswith(
            ("set_size_", "set_coverage_")
        ):
            raise ValueError(
                f"metrics includes {name!r}, which applies to classification,"
                " not continuous distributions"
            )
        elif name not in valid:
            raise ValueError(
                f"unknown metric {name!r} in metrics; valid continuous metrics"
                f" are {sorted(valid | {'coverage', 'width'})}"
            )
        else:
            expanded = [name]
        for col in expanded:
            if col in seen:
                raise ValueError(f"metrics contains duplicate entry {col!r}")
            seen.add(col)
            resolved.append(col)
    return resolved


def metric_info(levels: Sequence[float] = DEFAULT_LEVELS) -> pd.DataFrame:
    """Metadata table describing columns returned by :func:`evaluate`.

    Covers regression and classification summary and per-row columns. For
    residual-based regression metrics (``bias``, ``mae``, ``rmse``,
    ``sigma_mad``, ``sigma_iqr``, ``outlier_threshold``,
    ``median_abs_error``, ``residual``, and ``abs_error``), ``"target units"``
    means the units of the residual under the chosen ``scale`` (the target's
    units for ``scale="none"``, dimensionless for ``scale="1+y"``). For
    ``width_<level>``, ``y_true``, and ``y_pred`` on regression tasks,
    ``"target units"`` always denotes the unscaled target's units.

    Direction values:
        * ``"lower"``: smaller values are better.
        * ``"higher"``: larger values are better.
        * ``"zero"``: closer to 0 is better.
        * ``"at_least"``: a calibrated forecast achieves at least the nominal
          coverage level (discrete credible sets include whole classes, so
          exact calibration typically exceeds the level).
        * ``"nominal"``: a calibrated forecast matches the nominal central
          interval coverage level.
        * ``"none"``: descriptive or identifier column with no optimization
          direction.

    Args:
        levels: Coverage levels in ``(0, 1)`` whose per-level column names
            (``set_size_<level>``, ``set_coverage_<level>``,
            ``coverage_<level>``, ``width_<level>``) are included.

    Returns:
        A DataFrame indexed by ``"name"`` with columns ``label``, ``units``,
        ``task`` (``"both"``, ``"regression"``, ``"classification"``, or
        ``"ordered_classification"``), and ``direction`` (``"lower"``,
        ``"higher"``, ``"zero"``, ``"at_least"``, ``"nominal"``, or
        ``"none"``).
    """
    checked = _check_levels(levels)
    entries: list[tuple[str, str, str, str, str]] = [
        ("model", "Model label", "none", "both", "none"),
        ("n", "Number of rows", "count", "both", "none"),
        ("n_classes", "Number of classes", "count", "classification", "none"),
        (
            "n_unseen",
            "Rows with unseen labels",
            "count",
            "classification",
            "none",
        ),
        (
            "point_estimate",
            "Point-estimate method",
            "none",
            "regression",
            "none",
        ),
        ("scale", "Residual scaling", "none", "regression", "none"),
        (
            "cde_loss",
            _METRICS["cde_loss"].label,
            f"{_METRICS['cde_loss'].units} (regression) / "
            "dimensionless (classification)",
            "both",
            "lower",
        ),
        ("brier", "Brier score", "dimensionless", "classification", "lower"),
        ("log_loss", "Log loss", "nats", "classification", "lower"),
        (
            "rps",
            "Ranked probability score",
            "dimensionless",
            "ordered_classification",
            "lower",
        ),
        ("accuracy", "Accuracy", "probability", "classification", "higher"),
        (
            "balanced_accuracy",
            "Balanced accuracy",
            "probability",
            "classification",
            "higher",
        ),
        (
            "ece",
            "Expected calibration error",
            "probability",
            "classification",
            "lower",
        ),
        ("entropy", "Shannon entropy", "nats", "classification", "none"),
    ]
    for _, tag in checked:
        entries.append(
            (
                f"set_size_{tag}",
                f"Credible-set size ({tag})",
                "classes",
                "classification",
                "none",
            )
        )
        entries.append(
            (
                f"set_coverage_{tag}",
                f"Credible-set coverage ({tag})",
                "probability",
                "classification",
                "at_least",
            )
        )
        entries.append(
            (
                f"coverage_{tag}",
                f"Central interval coverage ({tag})",
                "probability",
                "regression",
                "nominal",
            )
        )
        entries.append(
            (
                f"width_{tag}",
                f"Central interval width ({tag})",
                "target units",
                "regression",
                "none",
            )
        )
    entries.extend(
        [
            ("bias", "Median residual", "target units", "regression", "zero"),
            ("sigma_mad", "MAD scatter", "target units", "regression", "lower"),
            ("sigma_iqr", "IQR scatter", "target units", "regression", "lower"),
            (
                "outlier_rate",
                "Outlier rate",
                "probability",
                "regression",
                "lower",
            ),
            (
                "outlier_threshold",
                "Outlier threshold",
                "target units",
                "regression",
                "none",
            ),
            (
                "outlier_rate_015",
                "Outlier rate (> 0.15)",
                "probability",
                "regression",
                "lower",
            ),
            (
                "median_abs_error",
                "Median absolute error",
                "target units",
                "regression",
                "lower",
            ),
            (
                "mae",
                "Mean absolute error",
                "target units",
                "regression",
                "lower",
            ),
            (
                "rmse",
                "Root mean squared error",
                "target units",
                "regression",
                "lower",
            ),
            (
                "crps",
                _METRICS["crps"].label,
                _METRICS["crps"].units,
                "regression",
                "lower",
            ),
            (
                "nll",
                _METRICS["nll"].label,
                _METRICS["nll"].units,
                "regression",
                "lower",
            ),
            (
                "pit_ks",
                "PIT KS statistic",
                "dimensionless",
                "regression",
                "lower",
            ),
            (
                "pit_ks_pvalue",
                "PIT KS p-value",
                "dimensionless",
                "regression",
                "none",
            ),
            (
                "pit_cvm",
                "PIT CvM statistic",
                "dimensionless",
                "regression",
                "lower",
            ),
            (
                "pit_ad1",
                "PIT AD1 statistic",
                "dimensionless",
                "regression",
                "lower",
            ),
            (
                "pit_ad2",
                "PIT AD2 statistic",
                "dimensionless",
                "regression",
                "lower",
            ),
            ("pit_rmse", "PIT RMSE", "dimensionless", "regression", "lower"),
            ("pit_kl", "PIT KL divergence", "nats", "regression", "lower"),
            (
                "pit_outlier_rate",
                "PIT outlier rate",
                "probability",
                "regression",
                "lower",
            ),
            (
                "y_true",
                "True value or label",
                "target units (regression) / none (classification)",
                "both",
                "none",
            ),
            (
                "y_pred",
                "Predicted value or label",
                "target units (regression) / none (classification)",
                "both",
                "none",
            ),
            ("residual", "Residual", "target units", "regression", "zero"),
            (
                "abs_error",
                "Absolute error",
                "target units",
                "regression",
                "lower",
            ),
            (
                "confidence",
                "Top-class probability",
                "probability",
                "classification",
                "none",
            ),
            (
                "correct",
                "Correct prediction",
                "dimensionless",
                "classification",
                "higher",
            ),
            (
                "pit",
                "Probability integral transform",
                "probability",
                "both",
                "none",
            ),
        ]
    )
    table = pd.DataFrame(
        entries, columns=["name", "label", "units", "task", "direction"]
    ).set_index("name")
    return table


def _resolve_class_metrics(
    requested: str | Sequence[str] | None,
    checked_levels: tuple[tuple[float, str], ...],
    *,
    ordered: bool,
) -> list[str]:
    """Resolves and validates requested metric column names for classes."""
    size_cols = [f"set_size_{tag}" for _, tag in checked_levels]
    cov_cols = [f"set_coverage_{tag}" for _, tag in checked_levels]
    if requested is None:
        defaults = list(_BASE_CLASS_METRICS)
        for _, tag in checked_levels:
            defaults.append(f"set_size_{tag}")
            defaults.append(f"set_coverage_{tag}")
        return defaults
    names: list[str]
    if isinstance(requested, str):
        names = [requested]
    else:
        try:
            raw = list(requested)
        except TypeError as exc:
            raise ValueError(
                f"metrics must be a string or sequence of strings: {requested=}"
            ) from exc
        if not raw:
            raise ValueError("metrics must be non-empty when supplied")
        if any(not isinstance(item, str) for item in raw):
            raise ValueError(f"metrics entries must be strings: {requested=}")
        names = raw
    valid = {*_BASE_CLASS_METRICS, *size_cols, *cov_cols}
    resolved: list[str] = []
    seen: set[str] = set()
    for name in names:
        if name == "set_size":
            if not size_cols:
                raise ValueError(
                    "metrics includes 'set_size', which needs non-empty levels"
                )
            expanded = size_cols
        elif name == "set_coverage":
            if not cov_cols:
                raise ValueError(
                    "metrics includes 'set_coverage', which needs non-empty"
                    " levels"
                )
            expanded = cov_cols
        elif name == "rps" and not ordered:
            raise ValueError(
                "metrics includes 'rps', which requires ordered classes"
            )
        elif name in _REGRESSION_ONLY_METRICS or name.startswith(
            ("pit_", "coverage_", "width_")
        ):
            raise ValueError(
                f"metrics includes {name!r}, which applies to continuous"
                " distributions, not classification"
            )
        elif name not in valid:
            raise ValueError(
                f"unknown metric {name!r} in metrics; valid class metrics are"
                f" {sorted(valid | {'set_size', 'set_coverage'})}"
            )
        else:
            expanded = [name]
        for col in expanded:
            if col in seen:
                raise ValueError(f"metrics contains duplicate entry {col!r}")
            seen.add(col)
            resolved.append(col)
    return resolved


def _summarize_continuous_evaluation(
    truth: _typing.FloatArray,
    y_pred_point: _typing.FloatArray | None,
    pit: _typing.FloatArray | None,
    score_terms: dict[str, _typing.FloatArray],
    cov_arrays: dict[str, npt.NDArray[np.bool_]],
    width_arrays: dict[str, _typing.FloatArray],
    *,
    point: str,
    scale: Scale,
    selected: list[str],
    rows: bool,
    label: str | None,
    row_index: pd.Index | None,
) -> pd.DataFrame | Evaluation:
    """Builds the one-row summary and optional aligned per-row DataFrame."""
    n = truth.size
    selected_set = set(selected)
    need_point_metrics = any(
        col in _CONTINUOUS_POINT_METRICS for col in selected_set
    )
    need_pit_stats = any(col in _PIT_METRICS for col in selected_set)
    point_values: dict[str, float] = {}
    residuals: _typing.FloatArray | None = None
    abs_errors: _typing.FloatArray | None = None
    if need_point_metrics:
        assert y_pred_point is not None
        residuals = (
            scaled_residual(truth, y_pred_point)
            if scale == "1+y"
            else y_pred_point - truth
        )
        abs_errors = np.abs(residuals)
        pm = point_metrics(truth, y_pred_point, scale=scale)
        pm_dict = pm.as_dict()
        for key in (
            "bias",
            "sigma_mad",
            "sigma_iqr",
            "outlier_rate",
            "outlier_threshold",
            "outlier_rate_015",
            "median_abs_error",
        ):
            point_values[key] = float(pm_dict[key])
        point_values["mae"] = float(np.mean(abs_errors))
        point_values["rmse"] = float(np.sqrt(np.mean(residuals**2)))
    pit_stats: dict[str, float] = {}
    if need_pit_stats:
        assert pit is not None
        pit_stats = pit_statistics(pit)
    summary_row: dict[str, object] = {}
    if label is not None:
        summary_row["model"] = label
    summary_row["point_estimate"] = point
    summary_row["scale"] = scale
    summary_row["n"] = n
    for col in selected:
        if col in point_values:
            summary_row[col] = point_values[col]
        elif col in score_terms:
            summary_row[col] = float(np.mean(score_terms[col]))
        elif col in pit_stats:
            summary_row[col] = pit_stats[col]
        elif col in cov_arrays:
            summary_row[col] = float(np.mean(cov_arrays[col]))
        elif col in width_arrays:
            summary_row[col] = float(np.mean(width_arrays[col]))
    summary = pd.DataFrame([summary_row])
    if not rows:
        return summary
    assert y_pred_point is not None
    assert pit is not None
    row_data: dict[str, object] = {
        "y_true": truth,
        "y_pred": y_pred_point,
    }
    if need_point_metrics:
        assert residuals is not None
        assert abs_errors is not None
        row_data["residual"] = residuals
        row_data["abs_error"] = abs_errors
    row_data["pit"] = pit
    for name in ("cde_loss", "crps", "nll"):
        if name in score_terms:
            row_data[name] = score_terms[name]
    for col in selected:
        if col in cov_arrays:
            row_data[col] = cov_arrays[col]
        elif col in width_arrays:
            row_data[col] = width_arrays[col]
    return Evaluation(
        summary=summary, rows=pd.DataFrame(row_data, index=row_index)
    )


def _evaluate_continuous_chunks(
    truth: _typing.FloatArray,
    chunks: Iterable[distributions.Distribution],
    *,
    point: str,
    scale: Scale,
    checked_levels: tuple[tuple[float, str], ...],
    selected: list[str],
    metrics_requested: str | Sequence[str] | None,
    rng: np.random.Generator,
    rows: bool,
    label: str | None,
    row_index: pd.Index | None,
    point_grid: grid_lib.Grid | None = None,
) -> pd.DataFrame | Evaluation:
    """Streams native distribution chunks through the shared row builder."""
    n = truth.size
    selected_set = set(selected)
    need_scores = [name for name in DENSITY_SCORES if name in selected_set]
    need_pit = rows or any(col in _PIT_METRICS for col in selected_set)
    need_point = rows or any(
        col in _CONTINUOUS_POINT_METRICS for col in selected_set
    )
    need_levels = [
        (lv, tag)
        for lv, tag in checked_levels
        if f"coverage_{tag}" in selected_set or f"width_{tag}" in selected_set
    ]
    allow_atom_nan = metrics_requested is None
    # Draw all n PIT uniforms once so chunk boundaries never change draws.
    pit_draws = rng.uniform(size=n) if need_pit else None
    has_median_ppf = need_point and point == "median"
    ppf_levels: list[float] = [0.5] if has_median_ppf else []
    for lv, _ in need_levels:
        tail = 0.5 * (1.0 - lv)
        ppf_levels.extend((tail, 1.0 - tail))
    ppf_arr = np.asarray(ppf_levels, dtype=np.float64) if ppf_levels else None
    pit_parts: list[_typing.FloatArray] = []
    point_parts: list[_typing.FloatArray] = []
    score_parts: dict[str, list[_typing.FloatArray]] = {
        name: [] for name in need_scores
    }
    cov_parts: dict[str, list[npt.NDArray[np.bool_]]] = {
        f"coverage_{tag}": []
        for _, tag in need_levels
        if f"coverage_{tag}" in selected_set
    }
    width_parts: dict[str, list[_typing.FloatArray]] = {
        f"width_{tag}": []
        for _, tag in need_levels
        if f"width_{tag}" in selected_set
    }
    atom_totals: dict[str, int] = {}
    start = 0
    for dist in chunks:
        stop = start + dist.npdf
        y_part = truth[start:stop]
        draws_part = None if pit_draws is None else pit_draws[start:stop]
        if need_scores:
            pit_chunk, terms_chunk, counts = _native_row_terms(
                y_part,
                dist,
                need_scores,
                allow_atom_nan=allow_atom_nan,
                pit_draws=draws_part,
                compute_pit=need_pit,
            )
            for key, value in counts.items():
                atom_totals[key] = atom_totals.get(key, 0) + value
            if need_pit:
                pit_parts.append(pit_chunk)
            for name in need_scores:
                score_parts[name].append(terms_chunk[name])
        elif need_pit:
            assert draws_part is not None
            pit_parts.append(_pit_from_draws(dist, y_part, draws_part))
        q_vals = dist.ppf(ppf_arr) if ppf_arr is not None else None
        if need_point:
            if has_median_ppf:
                assert q_vals is not None
                point_parts.append(q_vals[:, 0])
            elif point == "mean":
                point_parts.append(dist.mean())
            elif point == "mode" and point_grid is None:
                point_parts.append(dist.mode())
            else:
                assert point_grid is not None
                point_parts.append(
                    grid_point_estimate(
                        point_grid, dist.on_grid(point_grid), point
                    )
                )
        offset = 1 if has_median_ppf else 0
        for idx, (_, tag) in enumerate(need_levels):
            assert q_vals is not None
            low = q_vals[:, offset + 2 * idx]
            high = q_vals[:, offset + 2 * idx + 1]
            cov_col = f"coverage_{tag}"
            width_col = f"width_{tag}"
            if cov_col in cov_parts:
                cov_parts[cov_col].append((y_part >= low) & (y_part <= high))
            if width_col in width_parts:
                width_parts[width_col].append(high - low)
        start = stop
    if start != n:
        raise ValueError(
            f"distribution chunks yielded {start} rows but y_true has {n}"
        )
    if allow_atom_nan and atom_totals:
        _warn_atom_scores(atom_totals, n)
    return _summarize_continuous_evaluation(
        truth,
        np.concatenate(point_parts) if point_parts else None,
        np.concatenate(pit_parts) if pit_parts else None,
        {name: np.concatenate(parts) for name, parts in score_parts.items()},
        {name: np.concatenate(parts) for name, parts in cov_parts.items()},
        {name: np.concatenate(parts) for name, parts in width_parts.items()},
        point=point,
        scale=scale,
        selected=selected,
        rows=rows,
        label=label,
        row_index=row_index,
    )


def _evaluate_grid_blocks(
    truth: _typing.FloatArray,
    grid: grid_lib.Grid,
    blocks: Iterable[tuple[slice, _typing.FloatArray]],
    *,
    point: str,
    scale: Scale,
    checked_levels: tuple[tuple[float, str], ...],
    selected: list[str],
    rows: bool,
    label: str | None,
    row_index: pd.Index | None,
) -> pd.DataFrame | Evaluation:
    """Streams normalized grid density blocks through the shared row builder."""
    n = truth.size
    selected_set = set(selected)
    need_scores = [name for name in DENSITY_SCORES if name in selected_set]
    need_pit = rows or any(col in _PIT_METRICS for col in selected_set)
    need_point = rows or any(
        col in _CONTINUOUS_POINT_METRICS for col in selected_set
    )
    need_levels = [
        (lv, tag)
        for lv, tag in checked_levels
        if f"coverage_{tag}" in selected_set or f"width_{tag}" in selected_set
    ]
    levels = [lv for lv, _ in need_levels]
    pit_parts: list[_typing.FloatArray] = []
    point_parts: list[_typing.FloatArray] = []
    score_parts: dict[str, list[_typing.FloatArray]] = {
        name: [] for name in need_scores
    }
    cov_parts: dict[str, list[npt.NDArray[np.bool_]]] = {
        f"coverage_{tag}": []
        for _, tag in need_levels
        if f"coverage_{tag}" in selected_set
    }
    width_parts: dict[str, list[_typing.FloatArray]] = {
        f"width_{tag}": []
        for _, tag in need_levels
        if f"width_{tag}" in selected_set
    }
    seen = 0
    for row_slice, density in blocks:
        y_part = truth[row_slice]
        seen += y_part.size
        if need_scores or need_pit:
            pit_chunk, terms_chunk = _row_terms(
                y_part, grid, density, need_scores
            )
            if need_pit:
                pit_parts.append(pit_chunk)
            for name in need_scores:
                score_parts[name].append(terms_chunk[name])
        if need_point:
            point_parts.append(grid_point_estimate(grid, density, point))
        if levels:
            bounds = _grid_intervals(grid, density, levels)
            for idx, (_, tag) in enumerate(need_levels):
                low = bounds[:, idx, 0]
                high = bounds[:, idx, 1]
                cov_col = f"coverage_{tag}"
                width_col = f"width_{tag}"
                if cov_col in cov_parts:
                    cov_parts[cov_col].append(
                        (y_part >= low) & (y_part <= high)
                    )
                if width_col in width_parts:
                    width_parts[width_col].append(high - low)
    if seen != n:
        raise ValueError(
            f"density blocks yielded {seen} rows but y_true has {n}"
        )
    return _summarize_continuous_evaluation(
        truth,
        np.concatenate(point_parts) if point_parts else None,
        np.concatenate(pit_parts) if pit_parts else None,
        {name: np.concatenate(parts) for name, parts in score_parts.items()},
        {name: np.concatenate(parts) for name, parts in cov_parts.items()},
        {name: np.concatenate(parts) for name, parts in width_parts.items()},
        point=point,
        scale=scale,
        selected=selected,
        rows=rows,
        label=label,
        row_index=row_index,
    )


@overload
def evaluate(
    y_true: npt.ArrayLike,
    y_pred: distributions.Distribution | distributions.CategoricalDistribution,
    *,
    point: str | None = None,
    y_grid: grid_lib.GridLike = None,
    scale: Scale = "none",
    metrics: str | Sequence[str] | None = None,
    levels: Sequence[float] = DEFAULT_LEVELS,
    unseen: Unseen = "raise",
    random_state: int | np.random.Generator | None = 0,
    rows: Literal[False] = False,
    label: str | None = None,
) -> pd.DataFrame: ...


@overload
def evaluate(
    y_true: npt.ArrayLike,
    y_pred: distributions.Distribution | distributions.CategoricalDistribution,
    *,
    point: str | None = None,
    y_grid: grid_lib.GridLike = None,
    scale: Scale = "none",
    metrics: str | Sequence[str] | None = None,
    levels: Sequence[float] = DEFAULT_LEVELS,
    unseen: Unseen = "raise",
    random_state: int | np.random.Generator | None = 0,
    rows: Literal[True],
    label: str | None = None,
) -> Evaluation: ...


@overload
def evaluate(
    y_true: npt.ArrayLike,
    y_pred: distributions.Distribution | distributions.CategoricalDistribution,
    *,
    point: str | None = None,
    y_grid: grid_lib.GridLike = None,
    scale: Scale = "none",
    metrics: str | Sequence[str] | None = None,
    levels: Sequence[float] = DEFAULT_LEVELS,
    unseen: Unseen = "raise",
    random_state: int | np.random.Generator | None = 0,
    rows: bool,
    label: str | None = None,
) -> pd.DataFrame | Evaluation: ...


def evaluate(
    y_true: npt.ArrayLike,
    y_pred: distributions.Distribution | distributions.CategoricalDistribution,
    *,
    point: str | None = None,
    y_grid: grid_lib.GridLike = None,
    scale: Scale = "none",
    metrics: str | Sequence[str] | None = None,
    levels: Sequence[float] = DEFAULT_LEVELS,
    unseen: Unseen = "raise",
    random_state: int | np.random.Generator | None = 0,
    rows: bool = False,
    label: str | None = None,
) -> pd.DataFrame | Evaluation:
    """Evaluates a retained forecast distribution without refitting.

    Supports both continuous distributions
    (:class:`~lazy.distributions.HistogramDistribution`,
    :class:`~lazy.distributions.QuantileDistribution`,
    :class:`~lazy.distributions.MixtureDistribution`) and
    :class:`~lazy.distributions.CategoricalDistribution`. Never mutates
    ``y_pred``.

    Args:
        y_true: True values or labels, shape ``(n,)``. If a pandas ``Series``,
            ``DataFrame``, or ``Index``, its index is preserved on ``rows``.
        y_pred: Predicted distribution with ``n`` rows.
        point: Point-estimate reduction for continuous distributions (one of
            :data:`POINT_ESTIMATORS`; defaults to ``"median"``). On a retained
            distribution with ``y_grid=None``, ``"mode"`` uses ``y_pred.mode()``
            and ``"peak_mean"`` requires an explicit ``y_grid``. Classifiers
            accept only ``None`` or ``"mode"``.
        y_grid: Optional grid for continuous distributions; ``None`` scores
            natively on ``y_pred`` (setting ``nll`` at an atom and ``cde_loss``
            with an atom anywhere to ``NaN`` with one ``LazyWarning`` when
            ``metrics=None``, or raising ``ValueError`` when requested
            explicitly). Classifiers refuse a grid.
        scale: Residual scaling for continuous point metrics (``"none"`` or
            ``"1+y"``). Classifiers accept only ``"none"``.
        metrics: Optional metric name or sequence of metric names to return
            (including ``"coverage"`` and ``"width"`` shorthands for continuous
            laws, or ``"set_size"`` and ``"set_coverage"`` for classes).
            ``None`` returns all task metrics and per-level summaries.
        levels: Distinct coverage levels in ``(0, 1)``.
        unseen: How to handle labels outside ``y_pred.classes`` for
            classification; see :data:`UNSEEN`. Under ``"floor"``, the
            summary appends ``n_unseen`` as its last column. Continuous
            distributions accept only ``"raise"``.
        random_state: Seed or NumPy Generator for the randomized PIT at
            continuous atoms and on ordered classes. All ``n`` uniforms are
            drawn once so randomized PIT draws are identical across chunk sizes
            while other metrics agree to floating-point rounding.
        rows: If ``True``, return ``Evaluation(summary, rows)`` with one row
            per forecast row; if ``False``, return the one-row ``summary``.
            For continuous distributions, ``rows`` always includes ``y_true``,
            ``y_pred``, and ``pit``, adds ``residual`` and ``abs_error`` when
            point metrics are selected (or ``metrics=None``), and adds each
            requested score, ``coverage_<level>``, and ``width_<level>``.
            For classification, ``rows`` includes ``y_true``, ``y_pred``,
            ``correct`` (for accuracy), ``confidence`` (for ``ece``), per-row
            scores, ``entropy``, set columns, and always ``pit`` for ordered
            classes.
        label: Optional model name for a leading ``model`` column.

    Returns:
        A one-row summary ``DataFrame``, or :class:`Evaluation` when
        ``rows=True``.

    Raises:
        TypeError: If ``rows`` is not a bool or ``y_pred`` is not a
            :mod:`lazy.distributions` object.
        ValueError: If ``y_pred`` is empty, ``y_true`` length disagrees with
            ``y_pred`` or contains non-finite values, any option is invalid
            for the distribution task, an explicit native score hits an atom,
            or an unseen label appears under ``unseen="raise"``.
    """
    if not isinstance(rows, bool):
        raise TypeError(f"rows must be a bool: {rows=}")
    if isinstance(
        y_pred,
        (
            distributions.HistogramDistribution,
            distributions.QuantileDistribution,
            distributions.MixtureDistribution,
        ),
    ):
        n = y_pred.npdf
        if n == 0:
            raise ValueError("y_pred must be non-empty: got 0 rows")
        row_index: pd.Index | None
        if isinstance(y_true, (pd.Series, pd.DataFrame)):
            row_index = y_true.index.copy()
        elif isinstance(y_true, pd.Index):
            row_index = y_true.copy()
        else:
            row_index = None
        resolved_point, checked_grid, checked_levels, selected, rng = (
            _validate_continuous_evaluate_args(
                point,
                y_grid,
                scale,
                metrics,
                levels,
                unseen,
                random_state,
                rows,
                has_default_grid=False,
                point_arg_name="point",
            )
        )
        truth = _inputs.check_target(y_true, n, names=("y_pred", "y_true"))
        if checked_grid is None:
            return _evaluate_continuous_chunks(
                truth,
                (y_pred,),
                point=resolved_point,
                scale=scale,
                checked_levels=checked_levels,
                selected=selected,
                metrics_requested=metrics,
                rng=rng,
                rows=rows,
                label=label,
                row_index=row_index,
            )
        block_size = max(1, (256 * 2**20) // (8 * checked_grid.n_bins))
        blocks = (
            (
                slice(start, min(start + block_size, n)),
                y_pred[start : min(start + block_size, n)].on_grid(
                    checked_grid
                ),
            )
            for start in range(0, n, block_size)
        )
        return _evaluate_grid_blocks(
            truth,
            checked_grid,
            blocks,
            point=resolved_point,
            scale=scale,
            checked_levels=checked_levels,
            selected=selected,
            rows=rows,
            label=label,
            row_index=row_index,
        )
    if not isinstance(y_pred, distributions.CategoricalDistribution):
        raise TypeError(
            f"y_pred must be a Distribution or CategoricalDistribution, got"
            f" {type(y_pred).__name__}"
        )
    if point not in (None, "mode"):
        raise ValueError(
            f"point must be None or 'mode' for classification, got {point!r}"
        )
    if y_grid is not None:
        raise ValueError(
            "y_grid applies to continuous distributions, not classification:"
            f" {y_grid=}"
        )
    if scale != "none":
        raise ValueError(
            "scale applies to continuous distributions, not classification:"
            f" {scale=}"
        )
    n = y_pred.npdf
    if n == 0:
        raise ValueError("y_pred must be non-empty: got 0 rows")
    checked_levels, selected = _validate_class_evaluate_args(
        metrics, levels, unseen, rows, ordered=y_pred.ordered
    )
    if isinstance(y_true, (pd.Series, pd.DataFrame)):
        row_index = y_true.index.copy()
    elif isinstance(y_true, pd.Index):
        row_index = y_true.copy()
    else:
        row_index = None
    y_values = np.asarray(_inputs.class_values(y_true, n_rows=None))
    if len(y_values) != n:
        raise ValueError(
            f"y_true has {len(y_values)} rows but y_pred has {n} rows"
        )
    selected_set = set(selected)
    want_rps = y_pred.ordered and ("rps" in selected_set)
    codes, checked_p = _class_rows(
        y_values,
        y_pred.probabilities,
        y_pred.classes,
        unseen,
        has_rps=want_rps,
        normalized=True,
    )
    score_names = [
        name
        for name in CLASS_SCORES
        if name in selected_set and (name != "rps" or y_pred.ordered)
    ]
    terms = _class_terms(checked_p, codes, score_names) if score_names else {}
    pred_idx = np.argmax(checked_p, axis=1)
    pred_labels = y_pred.classes[pred_idx]
    confidence = checked_p[np.arange(n), pred_idx]
    correct = _correct(checked_p, codes)
    entropy_rows = y_pred.entropy() if "entropy" in selected_set else None
    set_sizes: dict[str, npt.NDArray[np.int64]] = {}
    set_covs: dict[str, npt.NDArray[np.bool_]] = {}
    for lv, tag in checked_levels:
        size_col = f"set_size_{tag}"
        cov_col = f"set_coverage_{tag}"
        if size_col in selected_set or cov_col in selected_set:
            cset = y_pred.credible_set(lv)
            if size_col in selected_set:
                set_sizes[size_col] = cset.sum(axis=1).astype(np.int64)
            if cov_col in selected_set:
                in_set = cset[np.arange(n), np.maximum(codes, 0)]
                set_covs[cov_col] = np.where(codes >= 0, in_set, False)
    summary_row: dict[str, object] = {}
    if label is not None:
        summary_row["model"] = label
    summary_row["n"] = n
    summary_row["n_classes"] = checked_p.shape[1]
    for col in selected:
        if col in terms:
            summary_row[col] = float(np.mean(terms[col]))
        elif col == "rps":
            summary_row[col] = float("nan")
        elif col == "accuracy":
            summary_row[col] = float(np.mean(correct))
        elif col == "balanced_accuracy":
            summary_row[col] = _balanced_accuracy(correct, y_values)
        elif col == "ece":
            summary_row[col] = _calibration_error(checked_p, codes, ECE_BINS)
        elif col == "entropy":
            assert entropy_rows is not None
            summary_row[col] = float(np.mean(entropy_rows))
        elif col in set_sizes:
            summary_row[col] = float(np.mean(set_sizes[col]))
        elif col in set_covs:
            summary_row[col] = float(np.mean(set_covs[col]))
    if unseen == "floor":
        summary_row["n_unseen"] = int((codes < 0).sum())
    summary = pd.DataFrame([summary_row])
    if not rows:
        return summary
    row_data: dict[str, object] = {
        "y_true": y_values,
        "y_pred": pred_labels,
    }
    if metrics is None or "ece" in selected_set:
        row_data["confidence"] = confidence
    if metrics is None or (
        "accuracy" in selected_set or "balanced_accuracy" in selected_set
    ):
        row_data["correct"] = correct
    for name in score_names:
        row_data[name] = terms[name]
    if entropy_rows is not None:
        row_data["entropy"] = entropy_rows
    for col in selected:
        if col in set_sizes:
            row_data[col] = set_sizes[col]
        elif col in set_covs:
            row_data[col] = set_covs[col]
    if y_pred.ordered:
        row_data["pit"] = distributions._categorical_pit(  # noqa: SLF001 - same package.
            checked_p, codes, random_state
        )
    rows_df = pd.DataFrame(row_data, index=row_index)
    return Evaluation(summary=summary, rows=rows_df)


def class_cde_loss(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    unseen: Unseen = "raise",
) -> float:
    """The CDE loss of class probabilities; lower is better.

    The CDE loss of :func:`cde_loss` under the counting measure:
    ``mean_i [sum_k p_ik^2 - 2 p_i(y_i)]``, which is exactly the Brier
    score minus 1 (:func:`brier_score`). Pass
    ``density_scorer("cde_loss")`` to recover the pre-0.10 classifier
    ``score`` ranking.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K);
            each row is normalized here.
        classes: The label of each column, shape (K,), as a model's
            ``classes_``; None for the codes 0 to K - 1.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`.

    Returns:
        The loss, averaged over objects, in [-1, 1].

    Raises:
        ValueError: If a label is outside ``classes`` under
            ``unseen="raise"``, or the shapes disagree.
    """
    return _mean_class_score(
        "cde_loss", y_true, probabilities, classes, unseen=unseen
    )


def brier_score(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    unseen: Unseen = "raise",
) -> float:
    """The Brier score of class probabilities; lower is better.

    ``mean_i sum_k (p_ik - 1{y_i = k})^2``, over all K classes (Brier
    1950), in [0, 2]. It is scikit-learn's
    ``brier_score_loss(..., scale_by_half=False)``; on two classes,
    scikit-learn's default halves it.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K);
            each row is normalized here.
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`.

    Returns:
        The score, averaged over objects.

    Raises:
        ValueError: If a label is outside ``classes`` under
            ``unseen="raise"``, or the shapes disagree.
    """
    return _mean_class_score(
        "brier", y_true, probabilities, classes, unseen=unseen
    )


def log_loss(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    floor: float = NLL_DENSITY_FLOOR,
    unseen: Unseen = "raise",
) -> float:
    """The mean negative log-probability of the true class; lower is better.

    The class counterpart of :func:`nll`: ``-log max(p_i(y_i), floor)``,
    averaged over objects. It is scikit-learn's ``log_loss`` wherever no
    true class has a probability below ``floor``.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K);
            each row is normalized here.
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.
        floor: Positive probability below which that of the true class is
            clipped.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`.

    Returns:
        The score, averaged over objects, in nats.

    Raises:
        ValueError: If a label is outside ``classes`` under
            ``unseen="raise"``, or the shapes disagree.
    """
    return _mean_class_score(
        "log_loss", y_true, probabilities, classes, floor=floor, unseen=unseen
    )


def ranked_probability_score(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
) -> float:
    """The ranked probability score of ordered classes; lower is better.

    ``mean_i sum_{k < K} (F_ik - 1{y_i <= k})^2``, with ``F_ik`` the
    probability of class ``k`` or a lower one (Epstein 1969), unnormalized:
    the CRPS (:func:`crps`) of the class CDF over classes one unit apart.
    The columns are taken to be in the classes' order.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K),
            the classes in increasing order; each row is normalized here.
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.

    Returns:
        The score, averaged over objects.

    Raises:
        ValueError: If a label is outside ``classes``, or the shapes
            disagree.
    """
    return _mean_class_score("rps", y_true, probabilities, classes)


def per_object_class_scores(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    ordered: bool = False,
    floor: float = NLL_DENSITY_FLOOR,
    unseen: Unseen = "raise",
) -> dict[str, _typing.FloatArray]:
    """Each object's term of every proper class score.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K);
            each row is normalized here.
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.
        ordered: Whether the classes are ordinal, in the order given,
            which adds the RPS.
        floor: The log loss's probability floor, as in :func:`log_loss`.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`. The RPS refuses one either way.

    Returns:
        The terms of each name in :data:`CLASS_SCORES` (``rps`` only when
        ``ordered``), each of shape (n,).

    Raises:
        ValueError: If a label is outside ``classes`` and may not be, or
            the shapes disagree.
    """
    names = CLASS_SCORES if ordered else CLASS_SCORES[:-1]
    codes, probabilities = _class_rows(
        y_true, probabilities, classes, unseen, floor, has_rps=ordered
    )
    return _class_terms(probabilities, codes, names, floor=floor)


def accuracy(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    unseen: Unseen = "raise",
) -> float:
    """The share of objects whose most probable class is the true one.

    The first class of a tie is the one predicted, as a model's
    ``predict`` takes it.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K).
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`.

    Returns:
        The accuracy, in [0, 1]; higher is better.

    Raises:
        ValueError: If a label is outside ``classes`` under
            ``unseen="raise"``, or the shapes disagree.
    """
    codes, checked = _class_rows(y_true, probabilities, classes, unseen)
    return float(np.mean(_correct(checked, codes)))


def balanced_accuracy(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    unseen: Unseen = "raise",
) -> float:
    """The mean over the true classes of the share predicted correctly.

    The recall of each label in ``y_true``, averaged with equal weight, as
    scikit-learn's ``balanced_accuracy_score`` takes it, so that a rare
    class counts as much as a common one. A label outside ``classes`` is
    never predicted, so its recall is 0.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K).
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`.

    Returns:
        The balanced accuracy, in [0, 1]; higher is better.

    Raises:
        ValueError: If a label is outside ``classes`` under
            ``unseen="raise"``, or the shapes disagree.
    """
    codes, checked = _class_rows(y_true, probabilities, classes, unseen)
    return _balanced_accuracy(_correct(checked, codes), y_true)


def reliability(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    n_bins: int = ECE_BINS,
    unseen: Unseen = "raise",
) -> pd.DataFrame:
    """Confidence and accuracy per equal-count bin of the top class.

    The objects are sorted by the probability of their most probable class
    and split into at most ``n_bins`` bins of about equal count: each edge
    of :func:`numpy.array_split`'s equal split moves down to the first
    object of its probability, so that objects of equal probability share
    a bin, and the table does not depend on the order of the rows.
    :func:`expected_calibration_error` is the count-weighted mean of
    ``|accuracy - confidence|`` over this table.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K);
            each row is normalized here.
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.
        n_bins: The number of bins, a positive int; fewer objects give
            one bin each.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`.

    Returns:
        A DataFrame with ``RangeIndex(0, B)`` (``1 <= B <= min(n_bins, n)``)
        and columns ``n`` (``int64``), ``confidence`` (``float64``) and
        ``accuracy`` (``float64``), sorted by ascending confidence.

    Raises:
        ValueError: If ``n_bins`` is not a positive int, ``probabilities``
            has no rows or no classes, a label is outside ``classes`` under
            ``unseen="raise"``, or the shapes disagree.
    """
    _check_n_bins(n_bins)
    codes, checked = _class_rows(y_true, probabilities, classes, unseen)
    return _reliability(checked, codes, n_bins)


def expected_calibration_error(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    n_bins: int = ECE_BINS,
    unseen: Unseen = "raise",
) -> float:
    """How far the top class's probability is from its accuracy; lower wins.

    The objects are sorted by the probability of their most probable class
    and split into at most ``n_bins`` bins of about equal count: each edge
    of :func:`numpy.array_split`'s equal split moves down to the first
    object of its probability, so that objects of equal probability share
    a bin, and the error does not depend on the order of the rows. In
    each bin the mean of that probability is compared with the share of
    its objects whose most probable class is the true one:
    ``sum_b (n_b / n) |accuracy_b - confidence_b|``.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K);
            each row is normalized here.
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.
        n_bins: The number of bins, a positive int; fewer objects give
            one bin each.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`.

    Returns:
        The calibration error, in [0, 1].

    Raises:
        ValueError: If ``n_bins`` is not a positive int, ``probabilities``
            has no rows or no classes, a label is outside ``classes`` under
            ``unseen="raise"``, or the shapes disagree.
    """
    _check_n_bins(n_bins)
    codes, checked = _class_rows(y_true, probabilities, classes, unseen)
    return _calibration_error(checked, codes, n_bins)


def summarize_classes(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    ordered: bool = False,
    label: str | None = None,
    unseen: Unseen = "raise",
) -> pd.DataFrame:
    """Every class score of class probabilities, as a one-row table.

    The columns are ``n``, ``n_classes``, the means of each of
    :data:`CLASS_SCORES` (``rps`` NaN unless ``ordered``), ``accuracy``,
    ``balanced_accuracy`` and ``ece`` (:func:`expected_calibration_error`).
    For a :class:`~lazy.distributions.CategoricalDistribution` (and a
    classifier's ``evaluate``), use :func:`evaluate`, which adds entropy,
    credible-set columns, and optional per-row output.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K);
            each row is normalized here.
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.
        ordered: Whether the classes are ordinal, in the order given.
        label: Model name for a leading ``model`` column; no such column
            when ``None``.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`. One warning covers the table.

    Returns:
        The one-row table.

    Raises:
        ValueError: If ``probabilities`` has no rows, a label is outside
            ``classes`` under ``unseen="raise"``, or the shapes disagree.
    """
    codes, checked = _class_rows(
        y_true, probabilities, classes, unseen, has_rps=ordered
    )
    names = CLASS_SCORES if ordered else CLASS_SCORES[:-1]
    terms = _class_terms(checked, codes, names)
    correct = _correct(checked, codes)
    row: dict[str, object] = {}
    if label is not None:
        row["model"] = label
    row["n"] = len(codes)
    row["n_classes"] = checked.shape[1]
    for name in CLASS_SCORES:
        row[name] = float(np.mean(terms[name])) if name in terms else np.nan
    row["accuracy"] = float(np.mean(correct))
    row["balanced_accuracy"] = _balanced_accuracy(correct, y_true)
    row["ece"] = _calibration_error(checked, codes, ECE_BINS)
    return pd.DataFrame([row])


def _correct(
    probabilities: _typing.FloatArray, codes: _typing.IntArray
) -> npt.NDArray[np.bool_]:
    """Whether each row's most probable class, the first of ties, is true."""
    return np.argmax(probabilities, axis=1) == codes


def _balanced_accuracy(
    correct: npt.NDArray[np.bool_], y_true: npt.ArrayLike
) -> float:
    """The mean over the labels of ``y_true`` of the share ``correct``."""
    groups, _ = pd.factorize(np.asarray(_inputs.class_values(y_true)))
    recall = np.bincount(groups, weights=correct) / np.bincount(groups)
    return float(np.mean(recall))


def _check_n_bins(n_bins: int) -> None:
    """Refuses a bin count that is not a positive int."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be a positive int: {n_bins=}")


def _reliability(
    probabilities: _typing.FloatArray, codes: _typing.IntArray, n_bins: int
) -> pd.DataFrame:
    """The reliability table of checked class probability rows."""
    n_rows = len(codes)
    if n_rows == 0 or probabilities.shape[1] == 0:
        raise ValueError(
            f"probabilities must be non-empty: {probabilities.shape=}"
        )
    top = np.argmax(probabilities, axis=1)
    confidence = probabilities[np.arange(n_rows), top]
    correct = (top == codes).astype(np.float64)
    order = np.argsort(confidence, kind="stable")
    ranked = confidence[order]
    # array_split's edges, each moved to the start of its run of ties.
    size, extra = divmod(n_rows, min(n_bins, n_rows))
    edges = np.arange(1, min(n_bins, n_rows)) * size + np.minimum(
        np.arange(1, min(n_bins, n_rows)), extra
    )
    edges = np.unique(np.searchsorted(ranked, ranked[edges], side="left"))
    bins = np.split(order, edges[edges > 0])
    return pd.DataFrame(
        {
            "n": np.array([len(rows) for rows in bins], dtype=np.int64),
            "confidence": np.array(
                [float(confidence[rows].mean()) for rows in bins],
                dtype=np.float64,
            ),
            "accuracy": np.array(
                [float(correct[rows].mean()) for rows in bins],
                dtype=np.float64,
            ),
        }
    )


def _calibration_error(
    probabilities: _typing.FloatArray, codes: _typing.IntArray, n_bins: int
) -> float:
    """:func:`expected_calibration_error` of checked rows."""
    table = _reliability(probabilities, codes, n_bins)
    # Sequential loop matches the summation order of the direct computation.
    error = 0.0
    for count, acc, conf in zip(
        table["n"], table["accuracy"], table["confidence"], strict=True
    ):
        error += int(count) * abs(float(acc) - float(conf))
    return float(error / len(codes))


def _class_terms(
    probabilities: Any,
    codes: _typing.IntArray,
    names: Sequence[str],
    *,
    floor: float = NLL_DENSITY_FLOOR,
) -> dict[str, Any]:
    """The named class scores' terms, for numpy's arrays or torch's.

    Args:
        probabilities: Normalized probabilities, shape (n, K): a numpy
            array, or a torch tensor whose autograd graph the terms keep.
        codes: Each row's true class, in [0, K), or -1 for one outside
            the classes, shape (n,).
        names: Names of :data:`CLASS_SCORES`; ``rps`` is NaN for a code
            of -1.
        floor: The log loss's probability floor.

    Returns:
        Each named score's terms by name, of ``probabilities``' kind and
        shape (n,).
    """
    xp = array_api_compat.array_namespace(probabilities)
    seen = codes >= 0
    onehot = np.zeros(tuple(probabilities.shape))
    onehot[np.flatnonzero(seen), codes[seen]] = 1.0
    truth = _arrays.constant(onehot, probabilities)
    p_true = xp.sum(probabilities * truth, axis=1)
    terms: dict[str, Any] = {}
    for name in names:
        if name == "cde_loss":
            terms[name] = xp.sum(probabilities**2, axis=1) - 2.0 * p_true
        elif name == "brier":
            # An unseen label's own column, absent here, adds (0 - 1)^2.
            unseen = _arrays.constant((~seen).astype(np.float64), p_true)
            terms[name] = xp.sum((probabilities - truth) ** 2, axis=1) + unseen
        elif name == "log_loss":
            terms[name] = -xp.log(_arrays.clip(p_true, floor))
        elif name == "rps":
            below = xp.cumulative_sum(probabilities - truth, axis=1)
            # An unseen label has no rank among the classes: NaN.
            rankless = _arrays.constant(np.where(seen, 0.0, np.nan), p_true)
            terms[name] = xp.sum(below[:, :-1] ** 2, axis=1) + rankless
        else:
            raise ValueError(f"unknown class score {name!r}")
    return terms


def _mean_class_score(
    name: str,
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None,
    *,
    floor: float = NLL_DENSITY_FLOOR,
    unseen: Unseen = "raise",
) -> float:
    """The mean of one class score's terms."""
    codes, checked = _class_rows(y_true, probabilities, classes, unseen, floor)
    terms = _class_terms(checked, codes, [name], floor=floor)
    return float(np.mean(terms[name]))


def _lookup_class_codes(
    values: npt.NDArray[Any], labels: npt.NDArray[Any]
) -> _typing.IntArray:
    """Maps ``values`` to indices in ``labels``, with ``-1`` for unseen."""
    return (
        pd.Index(labels, dtype=object)
        .get_indexer(pd.Index(values, dtype=object))
        .astype(np.intp)
    )


def _class_rows(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None,
    unseen: str,
    floor: float = NLL_DENSITY_FLOOR,
    *,
    has_rps: bool = False,
    normalized: bool = False,
) -> tuple[_typing.IntArray, _typing.FloatArray]:
    """The class of each row, and the probabilities checked and normalized.

    Args:
        y_true: The true labels, shape (n,).
        probabilities: The probabilities, shape (n, K).
        classes: The labels of the columns, shape (K,), or None for codes.
        unseen: One of :data:`UNSEEN`.
        floor: The log loss's probability floor, checked here.
        has_rps: Whether the caller also evaluates RPS, which produces ``NaN``
            for unseen labels because they have no rank among the classes.
        normalized: If ``True``, skip copying and re-normalizing
            ``probabilities`` (used when rows already come from a
            :class:`~lazy.distributions.CategoricalDistribution`).

    Returns:
        A tuple (codes, probabilities): each row's column, -1 for a label
        outside ``classes`` (under ``"floor"``, with a warning), shape (n,),
        and the probabilities as float64 rows that sum to one, (n, K).

    Raises:
        ValueError: If ``unseen`` or ``floor`` is not valid, the shapes
            disagree, a probability is negative or not finite, a row sums
            to 0, or a label is outside ``classes`` under ``"raise"``.
    """
    if unseen not in UNSEEN:
        raise ValueError(f"unseen must be one of {UNSEEN}: {unseen=}")
    _check_floor(floor)
    if normalized:
        p = np.asarray(probabilities, dtype=np.float64)
        if p.ndim != 2:
            raise ValueError(
                f"probabilities must have shape (n, K): {p.shape=}"
            )
    else:
        p = np.array(probabilities, dtype=np.float64)
        if p.ndim != 2:
            raise ValueError(
                f"probabilities must have shape (n, K): {p.shape=}"
            )
        p = _arrays.normalize_probability_rows(
            p,
            zero_total_message=(
                "every row of probabilities needs a positive sum"
            ),
        )
    labels = np.arange(p.shape[1]) if classes is None else np.asarray(classes)
    if labels.shape != (p.shape[1],):
        raise ValueError(
            f"classes must label the {p.shape[1]} columns: {labels.shape=}"
        )
    values = np.asarray(_inputs.class_values(y_true, len(p)))
    if pd.isna(values).any():
        raise ValueError(
            "y contains missing labels (None or NaN); a label must be one "
            "of the classes"
        )
    codes = _lookup_class_codes(values, labels)
    outside = codes < 0
    if outside.any():
        found = list(dict.fromkeys(values[outside].tolist()))
        if unseen == "raise":
            raise ValueError(
                f"y has labels {found} outside the classes {labels.tolist()};"
                " pass unseen='floor' to score them as classes of probability"
                " 0"
            )
        detail = (
            "they are scored as classes of probability 0 "
            "(NaN for the RPS, which needs the label's rank)"
            if has_rps
            else "they are scored as classes of probability 0"
        )
        _warnings.warn(
            f"{int(outside.sum())} rows have labels {found} outside the "
            f"classes {labels.tolist()}; {detail}",
            _warnings.LazyWarning,
        )
    return codes.astype(np.intp), p


# --------------------------------------------------------------------------
# Quantile predictions
# --------------------------------------------------------------------------


def pinball_loss(
    y_true: npt.ArrayLike,
    quantiles: npt.ArrayLike,
    levels: npt.ArrayLike,
) -> float:
    """The mean pinball (quantile) loss of predicted quantiles; lower is better.

    ``rho_tau(u) = max(tau * u, (tau - 1) * u)`` with ``u = y_true - q``
    is the loss whose expectation the ``tau`` quantile minimises (Koenker &
    Bassett 1978); it is averaged over objects and levels. At
    ``tau = 0.5`` it is half the absolute error, and twice its average over
    all levels in (0, 1) is the CRPS. Takes the output of
    ``model.predict_quantiles(X, levels)`` as it is.

    Args:
        y_true: Finite true values, shape (n,).
        quantiles: Finite predicted quantiles, shape (n, k), column ``j``
            at ``levels[j]``; or shape (n,) for a single level.
        levels: Cumulative probabilities within [0, 1], shape (k,); a
            scalar (or shape (1,)) with one-dimensional ``quantiles``.

    Returns:
        The loss, averaged over objects and levels, in the target's units.
    """
    truth = np.asarray(y_true, dtype=float)
    predicted = np.asarray(quantiles, dtype=float)
    tau = _inputs.check_levels(levels, name="levels")
    if truth.ndim != 1:
        raise ValueError(f"y_true must be 1D: {truth.shape=}")
    if predicted.ndim == 1:
        predicted = predicted[:, None]
    if predicted.ndim != 2:
        raise ValueError(
            "expected quantiles shape (n, k) or (n,) and levels shape (k,): "
            f"{predicted.shape=}, {tau.shape=}"
        )
    if predicted.shape != (truth.size, tau.size):
        raise ValueError(
            "quantiles must have one row per truth and one column per "
            f"level: {predicted.shape=}, {truth.shape=}, {tau.shape=}"
        )
    if not (np.isfinite(truth).all() and np.isfinite(predicted).all()):
        raise ValueError("non-finite values supplied")
    residual = truth[:, None] - predicted
    return float(np.mean(np.maximum(tau * residual, (tau - 1.0) * residual)))


# --------------------------------------------------------------------------
# PIT statistics
# --------------------------------------------------------------------------


def anderson_darling_dc1(
    pit: npt.ArrayLike, vmin: float = 0.05, vmax: float = 0.95
) -> float:
    """DC1's Anderson-Darling statistic of the PIT sample.

    The statistic diverges at 0 and 1, so DC1 discards PIT values outside
    ``(vmin, vmax)`` and tests the survivors against ``U(vmin, vmax)``
    (``individual_metrics.EvaluateMetric.AD``, which calls
    ``skgof.ad_test``).

    Args:
        pit: PIT values, shape (n,).
        vmin: Lower cut; values at or below it are discarded.
        vmax: Upper cut; values at or above it are discarded.

    Returns:
        The statistic, or NaN when no value survives the cuts.
    """
    values = np.asarray(pit, dtype=float)
    kept = np.sort(values[(values > vmin) & (values < vmax)])
    n = kept.size
    if n == 0:
        return float("nan")
    u = np.clip((kept - vmin) / (vmax - vmin), 1e-15, 1.0 - 1e-15)
    i = np.arange(1, n + 1)
    return float(-n - np.mean((2 * i - 1) * (np.log(u) + np.log1p(-u[::-1]))))


def pit_statistics(pit: npt.ArrayLike, n_bins: int = 20) -> dict[str, float]:
    """Goodness-of-fit of the PIT sample against U(0, 1), several ways.

    A well-calibrated set of PDFs has uniform PIT values. Each statistic is
    sensitive to a different departure, which is why DC1 quotes all of them:
    KS to the largest CDF gap, CvM and AD to the whole shape (AD weighted
    towards the tails), KL to the binned histogram, and ``pit_outlier_rate``
    to the spikes at 0 and 1 that mark catastrophic failures.

    Args:
        pit: PIT values, non-empty, shape (n,).
        n_bins: Number of histogram bins on [0, 1] for the KL divergence.

    Returns:
        A dict with the :class:`PDFMetrics` PIT fields (``pit_ks``,
        ``pit_ks_pvalue``, ``pit_cvm``, ``pit_ad1``, ``pit_ad2``,
        ``pit_rmse``, ``pit_kl``, ``pit_outlier_rate``). ``pit_cvm`` is
        ``NaN`` when ``n == 1`` without calling
        :func:`scipy.stats.cramervonmises` (which requires at least two
        observations).
    """
    values = _check_nonempty_1d(pit, "pit")
    ks = stats.kstest(values, "uniform")
    pit_cvm = (
        float("nan")
        if values.size < 2
        else float(stats.cramervonmises(values, "uniform").statistic)
    )
    ordered = np.sort(values)
    ideal = (np.arange(1, values.size + 1) - 0.5) / values.size
    counts, _ = np.histogram(values, bins=n_bins, range=(0.0, 1.0))
    probabilities = counts / counts.sum()
    nonzero = probabilities > 0
    return {
        "pit_ks": float(ks.statistic),
        "pit_ks_pvalue": float(ks.pvalue),
        "pit_cvm": pit_cvm,
        "pit_ad1": anderson_darling_dc1(values, *AD_CUTS[0]),
        "pit_ad2": anderson_darling_dc1(values, *AD_CUTS[1]),
        "pit_rmse": float(np.sqrt(np.mean((ordered - ideal) ** 2))),
        "pit_kl": float(
            np.sum(
                probabilities[nonzero] * np.log(probabilities[nonzero] * n_bins)
            )
        ),
        "pit_outlier_rate": float(
            np.mean((values < PIT_EXTREME) | (values > 1.0 - PIT_EXTREME))
        ),
    }


def pit_coverage(
    pit: npt.ArrayLike, levels: npt.ArrayLike
) -> _typing.FloatArray:
    """Empirical coverage of central credible intervals from PIT values.

    For each nominal level ``q`` in ``levels``, this is the fraction of PIT
    values satisfying ``|pit - 0.5| <= 0.5 * q``. Finite PIT values outside
    ``[0, 1]`` are kept and fall outside every central interval for
    ``q <= 1``.

    Args:
        pit: Finite PIT values, non-empty, shape (n,).
        levels: Nominal central coverage levels in [0, 1], a scalar or
            1-D array of shape (k,).

    Returns:
        Empirical coverage at each level, float64 array of shape (k,)
        (shape ``(1,)`` for a scalar level, ``(0,)`` for empty ``levels``).

    Raises:
        ValueError: If ``pit`` is empty, not 1-D, or contains non-finite
            values, or if ``levels`` is not a scalar or 1-D array within
            [0, 1].
    """
    values = _check_nonempty_1d(pit, "pit")
    if not np.isfinite(values).all():
        raise ValueError("pit contains non-finite values")
    nominal = _inputs.check_levels(levels, name="levels")
    ordered = np.sort(np.abs(values - 0.5))
    return np.asarray(
        np.searchsorted(ordered, 0.5 * nominal, side="right") / values.size,
        dtype=np.float64,
    )


def pdf_metrics(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> tuple[PDFMetrics, _typing.FloatArray]:
    """Scores grid PDFs with the CDE loss, the PIT statistics, CRPS and NLL.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.

    Returns:
        A tuple (metrics, pit) -- the metric bundle and the per-object PIT
        values, shape (n,).
    """
    terms, pit, crps_terms, nll_terms = per_object_metrics(y_true, y_grid, pdfs)
    return _pdf_metrics_from(terms, pit, crps_terms, nll_terms), pit


def _pdf_metrics_from(
    cde_terms: _typing.FloatArray,
    pit: _typing.FloatArray,
    crps_terms: _typing.FloatArray | None,
    nll_terms: _typing.FloatArray | None,
) -> PDFMetrics:
    """The PDF metric bundle from the per-object scores; NaN for a None."""
    pit_values = _check_nonempty_1d(pit, "pit")
    n = pit_values.size
    cde_values = _check_vector(cde_terms, n, "cde_terms")
    return PDFMetrics(
        n=n,
        cde_loss=float(np.mean(cde_values)),
        **pit_statistics(pit_values),
        crps=_mean_or_nan(crps_terms, n, "crps_terms"),
        nll=_mean_or_nan(nll_terms, n, "nll_terms"),
    )


def _check_nonempty_1d(values: npt.ArrayLike, name: str) -> _typing.FloatArray:
    """Returns ``values`` as a non-empty 1-D float array of shape ``(n,)``."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(
            f"{name} must be a non-empty 1D array, got shape {array.shape}"
        )
    return array


def _check_vector(
    values: npt.ArrayLike, n: int, name: str
) -> _typing.FloatArray:
    """Validates one per-object score vector against shape ``(n,)``.

    Args:
        values: Array-like per-object values, shape ``(n,)``.
        n: Expected number of objects.
        name: Argument name included in shape mismatch errors.

    Returns:
        Float array of shape ``(n,)``.

    Raises:
        ValueError: If ``values`` does not have shape ``(n,)``.
    """
    array = np.asarray(values, dtype=float)
    if array.shape != (n,):
        expected = (n,)
        raise ValueError(
            f"{name} must have one value per object: "
            f"expected shape {expected}, got {array.shape}"
        )
    return array


def _mean_or_nan(terms: npt.ArrayLike | None, n: int, name: str) -> float:
    """The mean of ``n`` per-object terms, or NaN when there are none."""
    if terms is None:
        return float("nan")
    return float(np.mean(_check_vector(terms, n, name)))


def evaluate_grid_pdfs(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    point: str = "median",
    *,
    scale: Scale = "none",
) -> tuple[PointMetrics, PDFMetrics, _typing.FloatArray]:
    """Convenience: point metrics from a PDF reduction plus the PDF metrics.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.
        point: The reduction to score as the point estimate: a key of
            :func:`grid_point_estimates` (``"mode"``, ``"peak_mean"``,
            ``"mean"`` or ``"median"``). Defaults to ``"median"``.
        scale: How the point metrics scale residuals: ``"none"`` (the
            default) or ``"1+y"`` (DC1's); see :func:`point_metrics`.

    Returns:
        A tuple (point_metrics, pdf_metrics, pit) -- the point statistics of
        the chosen reduction, the PDF metric bundle and the per-object PIT
        values, shape (n,).
    """
    estimate = _checked_point_estimate(y_grid, pdfs, point)
    distribution, pit = pdf_metrics(y_true, y_grid, pdfs)
    return (
        point_metrics(y_true, estimate, scale=scale),
        distribution,
        pit,
    )


def summarize(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    point: str = "median",
    label: str | None = None,
    *,
    scale: Scale = "none",
) -> pd.DataFrame:
    """Every point and PDF metric as a one-row table.

    Built for stacking: ``pd.concat([summarize(..., label=name) for ...])``
    gives the comparison table that the tutorials and the paper both report.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.
        point: The point-estimate reduction, as in
            :func:`evaluate_grid_pdfs` (defaults to ``"median"``).
        label: Model name for a leading ``model`` column; no such column
            when ``None``.
        scale: How the point metrics scale residuals: ``"none"`` (the
            default) for plain residuals, or ``"1+y"`` for DC1's
            photometric-redshift convention; see :func:`point_metrics`.

    Returns:
        A one-row table -- ``model`` (if labeled), ``point_estimate``,
        ``scale``, the other :class:`PointMetrics` fields and the
        :class:`PDFMetrics` fields other than ``n`` (``crps`` and ``nll``
        last).

    Examples:
        >>> y = np.array([0.5, 1.0])
        >>> grid = np.linspace(0.005, 1.995, 200)
        >>> pdfs = np.ones((2, 200))
        >>> table = summarize(y, grid, pdfs, label="uniform")
        >>> table["model"].tolist()
        ['uniform']
    """
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}: {scale=}")
    estimate = _checked_point_estimate(y_grid, pdfs, point)
    cde_terms, pit, crps_terms, nll_terms = per_object_metrics(
        y_true, y_grid, pdfs
    )
    return summarize_scores(
        y_true,
        estimate,
        cde_terms,
        pit,
        point=point,
        label=label,
        scale=scale,
        crps_terms=crps_terms,
        nll_terms=nll_terms,
    )


def summarize_scores(
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
    cde_terms: npt.ArrayLike,
    pit: npt.ArrayLike,
    point: str = "median",
    label: str | None = None,
    *,
    scale: Scale = "none",
    crps_terms: npt.ArrayLike | None = None,
    nll_terms: npt.ArrayLike | None = None,
) -> pd.DataFrame:
    """The :func:`summarize` table from per-object pieces.

    For data too large to hold as one ``(n, g)`` array: compute the point
    estimates and :func:`per_object_metrics` a block of rows at a time, join
    them, and pass them here. The table is the one :func:`summarize` gives
    on the whole array; a score left out gives a NaN column.

    Args:
        y_true: Finite true values, non-empty, shape (n,).
        y_pred: Finite point estimates, shape (n,).
        cde_terms: Each object's CDE-loss term, shape (n,).
        pit: Each object's PIT value, shape (n,).
        point: The name of the point estimate, for the table.
        label: Model name for a leading ``model`` column; no such column
            when ``None``.
        scale: How the point metrics scale residuals; see
            :func:`point_metrics`.
        crps_terms: Each object's CRPS, shape (n,); ``None`` for a NaN
            ``crps`` column.
        nll_terms: Each object's negative log density at the truth, shape
            (n,); ``None`` for a NaN ``nll`` column.

    Returns:
        The one-row table :func:`summarize` describes.

    Raises:
        ValueError: If ``y_true`` is not a non-empty 1D array, ``scale`` is
            not in :data:`SCALES`, any supplied score vector does not have
            shape ``(n,)``, or ``y_true`` or ``y_pred`` has non-finite
            values.
    """
    truth = _check_nonempty_1d(y_true, "y_true")
    n = truth.size
    pred = _check_vector(y_pred, n, "y_pred")
    cde = _check_vector(cde_terms, n, "cde_terms")
    pit_values = _check_vector(pit, n, "pit")
    crps_values = (
        None
        if crps_terms is None
        else _check_vector(crps_terms, n, "crps_terms")
    )
    nll_values = (
        None if nll_terms is None else _check_vector(nll_terms, n, "nll_terms")
    )
    point_metrics_ = point_metrics(truth, pred, scale=scale)
    pdf_metrics_ = _pdf_metrics_from(cde, pit_values, crps_values, nll_values)
    row: dict[str, object] = {}
    if label is not None:
        row["model"] = label
    row["point_estimate"] = point
    point_row = point_metrics_.as_dict()
    row["scale"] = point_row.pop("scale")
    row.update(point_row)
    row.update({k: v for k, v in pdf_metrics_.as_dict().items() if k != "n"})
    return pd.DataFrame([row])


# --------------------------------------------------------------------------
# Histogram grids: densities constant across each bin
# --------------------------------------------------------------------------


class _Centers(np.ndarray):
    """Bin centers that carry the edges of their histogram densities.

    The metrics pass them to one another, and the plots to the metrics, in
    place of a grid: a :class:`~lazy.grid.Grid` cannot hold centers that are
    not the midpoints of its edges, which the plots allow.
    """

    edges: _typing.FloatArray | None


def _with_edges(
    centers: npt.ArrayLike, edges: npt.ArrayLike | None
) -> _Centers:
    """Marks ``centers`` with ``edges``, or with None for a trapezoid grid."""
    marked = np.asarray(centers, dtype=float).view(_Centers)
    marked.edges = None if edges is None else np.asarray(edges, dtype=float)
    return marked


def _split_grid(
    y_grid: grid_lib.Grid | npt.ArrayLike,
) -> tuple[npt.ArrayLike, npt.ArrayLike | None]:
    """Returns the centers and histogram edges of a Grid or bare centers.

    A :class:`~lazy.grid.Grid` gives its centers and, when it is
    histogram-normalized, its edges, so its own convention scores it. Bare
    centers have no edges, unless :func:`_with_edges` marked them.
    """
    if isinstance(y_grid, _Centers):
        return np.asarray(y_grid), y_grid.edges
    if isinstance(y_grid, grid_lib.Grid):
        return y_grid.centers, y_grid.histogram_edges
    return y_grid, None


def _bin_widths(bin_edges: npt.ArrayLike, n_bins: int) -> _typing.FloatArray:
    """The widths of ``n_bins`` bins from their strictly increasing edges."""
    edges = np.asarray(bin_edges, dtype=float)
    if edges.ndim != 1 or edges.size != n_bins + 1:
        raise ValueError(
            f"histogram edges must have one more entry than the grid: "
            f"{edges.shape=}, {n_bins=}"
        )
    widths = np.diff(edges)
    if not np.all(widths > 0):
        raise ValueError("histogram edges must be strictly increasing")
    return widths


def _integral_of_square(
    grid: _typing.FloatArray, density: Any, bin_edges: npt.ArrayLike | None
) -> Any:
    """The integral of p(y)^2 per row, by each grid convention.

    For numpy's or torch's densities, of their kind.
    """
    if bin_edges is None:
        return _trapezoid(density**2, grid)
    xp = array_api_compat.array_namespace(density)
    return (density**2) @ xp.asarray(_bin_widths(bin_edges, grid.size))


def _histogram_at_truth(
    truth: _typing.FloatArray,
    bin_edges: npt.ArrayLike,
    density: _typing.FloatArray,
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """Returns a tuple (density at the truth, PIT) for a histogram grid.

    The density is that of the bin holding the truth, zero outside the
    edges (the last edge belongs to the last bin, as in ``np.histogram``);
    the PIT is the mass below the truth, linear within its bin. This
    is the exact scoring of a bar distribution. For numpy's or torch's
    densities, of their kind.
    """
    xp = array_api_compat.array_namespace(density)
    edges = np.asarray(bin_edges, dtype=float)
    widths = _bin_widths(edges, density.shape[1])
    mass = density * xp.asarray(widths)
    below = xp.cumulative_sum(mass, axis=1) - mass
    rows = np.arange(truth.size)
    index = np.clip(
        np.searchsorted(edges, truth, side="right") - 1, 0, widths.size - 1
    )
    inside = (truth >= edges[0]) & (truth <= edges[-1])
    pdf_at_truth = xp.where(xp.asarray(inside), density[rows, index], 0.0)
    fraction = np.clip((truth - edges[index]) / widths[index], 0.0, 1.0)
    pit = below[rows, index] + mass[rows, index] * xp.asarray(fraction)
    return pdf_at_truth, _pit(pit, truth < edges[0], truth >= edges[-1])
