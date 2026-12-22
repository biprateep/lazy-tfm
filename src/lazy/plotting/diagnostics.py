# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The standard diagnostic figures, drawn from PDFs and truth.

These are the plots that decide whether a conditional density estimator is any
good, for any continuous target, and the reason they live in the library
rather than in a notebook is that the
comparison only means anything when every method is drawn the same way, on the
same axes, at the same limits. Each function draws into an axes you supply (or
makes one), returns it, and changes no global state -- call
:func:`lazy.plotting.use_style` once in your preamble to get the publication
rcParams::

    from lazy import plotting

    plotting.use_style()
    fig = plotting.diagnostic_panel(y_true, est.grid_, pdfs, point="median")

The PDF plots take the grid the densities are on: a
:class:`lazy.grid.Grid`, which says how they integrate (a
``"histogram"`` grid, such as a model's native one, holds each density
constant across its bin), or bare, uniformly spaced bin centers, read by the
trapezoid rule, with ``bin_edges=`` to mark them as histograms.

Two families of diagnostic, and they answer different questions:

* **Point accuracy** -- :func:`plot_actual_vs_predicted`,
  :func:`plot_residuals`. How close is the single value you would quote?
  Scatter, bias, outliers.
* **Calibration** -- :func:`plot_pit`, :func:`plot_pit_qq`,
  :func:`plot_coverage`, :func:`plot_width_vs_error`. Are the *widths* honest?
  A model can have excellent point accuracy and badly wrong error bars, and
  only these plots show it.
* **Group slices** -- :func:`plot_slices`. Does a per-object quantity vary
  systematically across categories?

:func:`plot_stacked_pdfs` is a third thing again: whether the stacked PDFs
recover the distribution of the target over the whole sample (for photometric
redshifts, the n(z) that cosmological analyses consume).

The point plots measure plain residuals, ``y_pred - y_true``, by default.
``scale="1+y"`` and ``outlier_lines=True`` add the photometric-redshift
conventions: residuals divided by ``1 + y_true``, and DC1's outlier boundary.
"""

from __future__ import annotations

from collections.abc import Sequence
import datetime
from typing import Any, Literal

from matplotlib import axes as mpl_axes
from matplotlib import colors as mcolors
from matplotlib import figure as mpl_figure
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy import grid
from lazy import metrics
from lazy.plotting import style

__all__ = [
    "diagnostic_panel",
    "plot_coverage",
    "plot_stacked_pdfs",
    "plot_pdfs",
    "plot_pit",
    "plot_pit_qq",
    "plot_residuals",
    "plot_slices",
    "plot_width_vs_error",
    "plot_actual_vs_predicted",
]

_OUTLIER_FLOOR = 0.06
# The share of stacked PDF mass left outside the x-axis at each end.
_TAIL_MASS = 1e-3
# How far the x-axis reaches past the truth and the central mass, as a share
# of their span.
_MARGIN = 0.02

_GridLike = npt.ArrayLike | grid.Grid


def _axes(ax: mpl_axes.Axes | None, **kwargs: Any) -> mpl_axes.Axes:
    """Returns ``ax``, or the axes of a new figure of ``style.figsize``."""
    if ax is not None:
        return ax
    return plt.subplots(figsize=style.figsize(**kwargs))[1]


def _geometry(
    y_grid: _GridLike, bin_edges: npt.ArrayLike | None
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64] | None]:
    """The grid's centers, and its bin edges if its densities are histograms.

    Args:
        y_grid: A :class:`lazy.grid.Grid`, or bin centers, shape (g,).
        bin_edges: The edges of histogram densities on centers, shape
            (g + 1,), or None.

    Returns:
        A tuple (centers, edges) -- centers shape (g,), and the histogram
        edges, shape (g + 1,), or None for trapezoid densities.

    Raises:
        ValueError: If both a Grid and ``bin_edges`` are given, the edges
            do not fit the centers or do not increase strictly, or bare
            centers are not uniformly spaced, which leaves their bins
            unknown.
    """
    if isinstance(y_grid, grid.Grid):
        if bin_edges is not None:
            raise ValueError(
                "pass either a Grid or bin_edges, not both: the Grid "
                "carries its own edges"
            )
        return y_grid.centers, y_grid.histogram_edges
    centers = np.asarray(y_grid, dtype=float)
    if bin_edges is not None:
        edges = np.asarray(bin_edges, dtype=float)
        if edges.shape != (centers.size + 1,):
            raise ValueError(
                f"bin_edges must have one more value than y_grid: "
                f"{edges.shape=}, {centers.shape=}"
            )
        if not np.all(np.diff(edges) > 0):
            raise ValueError(f"bin_edges must be strictly increasing: {edges}")
        return centers, edges
    spacing = np.diff(centers)
    if spacing.size and not np.allclose(spacing, spacing[0], rtol=1e-6):
        raise ValueError(
            "y_grid's centres are not uniformly spaced, so their bins "
            "cannot be told from them: pass the lazy.grid.Grid the PDFs are "
            "on (e.g. est.grid_) or bin_edges="
        )
    return centers, None


def _for_metrics(
    centers: npt.NDArray[np.float64], edges: npt.NDArray[np.float64] | None
) -> npt.NDArray[np.float64]:
    """The grid as the metrics take it: the caller's centers and edges.

    A Grid cannot hold centers that are not the midpoints of its edges, which
    the plots' ``bin_edges`` allows, so the metrics get both.
    """
    return metrics._with_edges(centers, edges)  # noqa: SLF001 - see docstring.


def _stairs_or_line(
    ax: mpl_axes.Axes,
    centers: npt.NDArray[np.float64],
    edges: npt.NDArray[np.float64] | None,
    values: npt.NDArray[np.float64],
    **kwargs: Any,
) -> None:
    """Draws densities as steps on histogram bins, else as a line."""
    if edges is None:
        ax.plot(centers, values, **kwargs)
    else:
        ax.stairs(values, edges, **kwargs)


def _central_range(
    centers: npt.NDArray[np.float64],
    edges: npt.NDArray[np.float64] | None,
    density: npt.NDArray[np.float64],
    truth: npt.NDArray[np.float64] | None = None,
) -> tuple[float, float]:
    """The x-range holding the central mass of a density, and the truth.

    Args:
        centers: Bin centers, shape (g,).
        edges: Histogram edges, shape (g + 1,), or None for trapezoid.
        density: A normalized density on the grid, shape (g,).
        truth: True values to keep in view, or None.

    Returns:
        A tuple (lo, hi) -- from the density's 0.1st to 99.9th mass
        percentiles, widened to the finite truth and by a small margin, and
        clipped to the grid.
    """
    if edges is None:
        where = centers
        cdf = metrics.grid_cdf(centers, density[None, :])[0]
    else:
        where = edges
        cdf = np.concatenate([[0.0], np.cumsum(density * np.diff(edges))])
    lo_grid, hi_grid = float(where[0]), float(where[-1])
    if not cdf[-1] > 0:
        return lo_grid, hi_grid
    cdf = cdf / cdf[-1]
    lo = float(np.interp(_TAIL_MASS, cdf, where))
    hi = float(np.interp(1.0 - _TAIL_MASS, cdf, where))
    if truth is not None and np.isfinite(truth).any():
        lo = min(lo, float(np.nanmin(truth)))
        hi = max(hi, float(np.nanmax(truth)))
    margin = _MARGIN * (hi - lo)
    return max(lo - margin, lo_grid), min(hi + margin, hi_grid)


def _validate_positive_int(value: int, name: str) -> int:
    """Validates that ``value`` is a positive integer (excluding ``bool``).

    Raises:
        ValueError: If ``value`` is a ``bool``, not an integer, or below 1.
    """
    if isinstance(value, bool) or not (
        isinstance(value, int | np.integer) and value >= 1
    ):
        raise ValueError(f"{name} must be a positive integer: {name}={value!r}")
    return int(value)


def _finite_pairs(
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
    *,
    names: tuple[str, str] = ("y_true", "y_pred"),
    empty_message: str = "no object has a finite true and predicted value",
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The pairs where both arrays are finite.

    Raises:
        ValueError: If the shapes differ or no pair is finite.
    """
    first = np.asarray(y_true, dtype=float).ravel()
    second = np.asarray(y_pred, dtype=float).ravel()
    if first.shape != second.shape:
        raise ValueError(
            f"{names[0]} and {names[1]} differ in size: "
            f"{first.size} != {second.size}"
        )
    finite = np.isfinite(first) & np.isfinite(second)
    if not finite.any():
        raise ValueError(empty_message)
    return first[finite], second[finite]


def _finite_pit(pit: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """The finite PIT values, shape (n_finite,).

    Raises:
        ValueError: If none is finite.
    """
    pit = np.asarray(pit, dtype=float).ravel()
    pit = pit[np.isfinite(pit)]
    if not pit.size:
        raise ValueError("no object has a finite PIT value")
    return pit


def plot_actual_vs_predicted(
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
    *,
    ax: mpl_axes.Axes | None = None,
    bins: int = 200,
    y_min: float | None = None,
    y_max: float | None = None,
    outlier_lines: bool = False,
    cmap: str | None = None,
    **kwargs: Any,
) -> mpl_axes.Axes:
    """Plots predicted against true values as a log-density image.

    A scatter plot of a large sample is a black blob, so this is a 2D
    histogram on a log color scale -- which is also the only way the outlier
    islands (catastrophic failures at the wrong value) stay visible against
    the main locus. Objects whose true or predicted value is not finite are
    left out.

    Args:
        y_true: True values, shape (n_objects,).
        y_pred: Point estimates, shape (n_objects,).
        ax: The axes to draw into; a new column-width square figure if None.
        bins: Number of histogram bins along each axis.
        y_min: Lower limit of both axes; the smallest value if None.
        y_max: Upper limit of both axes; the largest value if None.
        outlier_lines: Draw DC1's photometric-redshift outlier boundary,
            ``|y_pred - y_true| = 0.06 (1 + y_true)``, so the fraction of
            points outside it is readable by eye.
        cmap: Colormap name; the rcParams default if None.
        **kwargs: Passed to ``ax.hist2d``.

    Returns:
        The axes drawn into.

    Raises:
        ValueError: If no object has a finite true and predicted value.
    """
    y_true, y_pred = _finite_pairs(y_true, y_pred)
    ax = _axes(ax, width="column", aspect="square")
    both = np.concatenate([y_true, y_pred])
    lo = float(y_min if y_min is not None else both.min())
    hi = float(y_max if y_max is not None else both.max())
    if not hi > lo:  # One value: center a unit range on it.
        lo, hi = lo - 0.5, hi + 0.5
    extent = [[lo, hi], [lo, hi]]
    counts, _, _ = np.histogram2d(y_true, y_pred, bins=bins, range=extent)
    # Fixed limits: autoscaling a sample whose every bin holds one object
    # gives vmin == vmax, and a blank panel.
    kwargs.setdefault(
        "norm", mcolors.LogNorm(vmin=1, vmax=max(2.0, float(counts.max())))
    )
    kwargs.setdefault("cmin", 1)
    ax.hist2d(
        y_true,
        y_pred,
        bins=bins,
        range=extent,
        cmap=cmap or plt.rcParams["image.cmap"],
        **kwargs,
    )
    style.one_to_one(ax, lo, hi)
    if outlier_lines:
        edge = np.array([lo, hi])
        for sign in (+1, -1):
            ax.plot(
                edge, edge + sign * _OUTLIER_FLOOR * (1 + edge), "k:", lw=0.8
            )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"$y_{\rm true}$")
    ax.set_ylabel(r"$y_{\rm pred}$")
    return ax


# interval(level) subtracts high - low, so mathematically equal widths carry
# O(1) ULPs of float64 rounding from location/quantile interpolation. A pure
# relative tolerance of 64 * eps (~1.42e-14) merges rounding jitter up to
# ~32x location/width scale without collapsing distinct small widths.
_ROUNDING_TIE_RTOL = 64.0 * float(np.finfo(np.float64).eps)


def _snap_rounding_ties(
    x: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Merges sorted clusters whose span fits float64 rounding jitter."""
    if x.size <= 1:
        return x
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    span_scale = max(abs(float(xs[0])), abs(float(xs[-1])))
    if xs[-1] - xs[0] <= _ROUNDING_TIE_RTOL * span_scale:
        return np.full_like(x, float(np.median(xs)))
    close = np.diff(xs) <= _ROUNDING_TIE_RTOL * np.maximum(
        np.abs(xs[:-1]), np.abs(xs[1:])
    )
    if not close.any():
        return x
    snapped = x.copy()
    start = 0
    while start < xs.size:
        stop = start + 1
        while stop < xs.size:
            scale = max(abs(float(xs[start])), abs(float(xs[stop])))
            if xs[stop] - xs[start] <= _ROUNDING_TIE_RTOL * scale:
                stop += 1
            else:
                break
        if stop - start > 1:
            snapped[order[start:stop]] = float(np.median(xs[start:stop]))
        start = stop
    return snapped


def _equal_count_bin_percentiles(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    n_bins: int,
    quantiles: Sequence[float] = (16.0, 50.0, 84.0),
    *,
    x_mode: Literal["median", "midpoint"] = "median",
    keep_empty: bool = False,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Bins ``(x, y)`` by equal-count quantiles without hiding tied values.

    Every row of a tied ``x`` value stays in the same bin; a tied value that
    fills one or more quantile bins (appearing at least twice in the quantile
    edges) receives its own point bin, so ties can make bin counts unequal.

    Args:
        x: Finite horizontal values, shape (n_objects,).
        y: Finite vertical values, shape (n_objects,).
        n_bins: Target number of equal-count bins, a positive integer.
        quantiles: Percentiles of ``y`` to compute per bin.
        x_mode: ``"median"`` for each bin's median ``x``, or ``"midpoint"`` for
            the bin edge midpoint (trimmed to data bounds beside a point bin).
        keep_empty: Whether to emit ``NaN`` percentile rows for empty untied
            intervals (matching ``plot_residuals``).

    Returns:
        Tuple ``(xs, stats)`` with ``xs`` of shape ``(n_out,)`` and ``stats``
        of shape ``(n_out, len(quantiles))``.
    """
    n_bins = _validate_positive_int(n_bins, "n_bins")
    x = _snap_rounding_ties(x)
    raw_edges = np.quantile(x, np.linspace(0.0, 1.0, n_bins + 1))
    unique_edges, counts = np.unique(raw_edges, return_counts=True)
    if len(unique_edges) == 1:
        return (
            unique_edges.astype(float, copy=False),
            np.percentile(y, quantiles)[None, :],
        )

    xs_list: list[float] = []
    stats_list: list[npt.NDArray[np.float64]] = []
    m = len(unique_edges)
    for k in range(m):
        if counts[k] >= 2:
            rows = x == unique_edges[k]
            if rows.any():
                xs_list.append(float(unique_edges[k]))
                stats_list.append(np.percentile(y[rows], quantiles))
        if k < m - 1:
            lo = float(unique_edges[k])
            hi = float(unique_edges[k + 1])
            lo_mask = (x > lo) if counts[k] >= 2 else (x >= lo)
            hi_mask = (
                (x <= hi) if (k == m - 2 and counts[k + 1] == 1) else (x < hi)
            )
            rows = lo_mask & hi_mask
            if rows.any():
                if x_mode == "median":
                    x_val = float(np.median(x[rows]))
                elif counts[k] == 1 and counts[k + 1] == 1:
                    x_val = 0.5 * (lo + hi)
                else:
                    x_val = 0.5 * (float(x[rows].min()) + float(x[rows].max()))
                xs_list.append(x_val)
                stats_list.append(np.percentile(y[rows], quantiles))
            elif keep_empty and counts[k] == 1 and counts[k + 1] == 1:
                xs_list.append(0.5 * (lo + hi))
                stats_list.append(np.full(len(quantiles), np.nan))
    return np.asarray(xs_list, dtype=float), np.asarray(stats_list, dtype=float)


def _format_slice_label(label: Any) -> str:
    """Formats a slice tick label, omitting midnight times from dates."""
    if isinstance(label, (pd.Timestamp, datetime.datetime)) and (
        label.hour,
        label.minute,
        label.second,
        label.microsecond,
        getattr(label, "nanosecond", 0),
    ) == (0, 0, 0, 0, 0):
        return label.strftime("%Y-%m-%d")
    return str(label)


def plot_residuals(
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
    *,
    ax: mpl_axes.Axes | None = None,
    n_bins: int = 20,
    quantiles: tuple[float, float, float] = (16.0, 50.0, 84.0),
    scale: Literal["1+y", "none"] = "none",
) -> mpl_axes.Axes:
    """Plots the residual against the true value.

    The residual is ``y_pred - y_true``, or with ``scale="1+y"`` the
    photometric-redshift convention ``(y_pred - y_true) / (1 + y_true)``.
    The running median and its 16th-84th percentile band say where the bias
    lives: a model can have a fine global bias and still be systematically
    high at low values and low at high ones, which this shows and a single
    number hides. Objects whose true or predicted value is not
    finite are left out.

    Args:
        y_true: True values, shape (n_objects,).
        y_pred: Point estimates, shape (n_objects,).
        ax: The axes to draw into; a new column-width figure if None.
        n_bins: Number of equal-count bins in the true value. Tied values stay
            in the same bin; a tied value that fills a bin gets its own bin,
            so ties make bin counts unequal.
        quantiles: Lower edge, center line and upper edge of the band, as
            percentiles between 0 and 100.
        scale: ``"1+y"`` to divide the residual by ``1 + y_true``, or
            ``"none"``.

    Returns:
        The axes drawn into.

    Raises:
        ValueError: If ``scale`` is unknown, no object has a finite true
            and predicted value, or ``scale="1+y"`` meets a true value at
            or below -1, where ``1 + y_true`` is not a scale.
    """
    if scale not in ("1+y", "none"):
        raise ValueError(f"scale must be '1+y' or 'none': {scale=}")
    y_true, y_pred = _finite_pairs(y_true, y_pred)
    if scale == "1+y":
        if (y_true <= -1.0).any():
            raise ValueError(
                "scale='1+y' needs every true value above -1; pass "
                "scale='none' for plain residuals"
            )
        residual = (y_pred - y_true) / (1.0 + y_true)
        ylabel = r"$(y_{\rm pred} - y_{\rm true}) / (1 + y_{\rm true})$"
    else:
        residual = y_pred - y_true
        ylabel = r"$y_{\rm pred} - y_{\rm true}$"
    ax = _axes(ax, width="column", aspect="tall")
    centers, stats = _equal_count_bin_percentiles(
        y_true,
        residual,
        n_bins,
        quantiles,
        x_mode="midpoint",
        keep_empty=True,
    )
    ax.axhline(0.0, color="k", ls="--", lw=0.8)
    ax.fill_between(
        centers, stats[:, 0], stats[:, 2], alpha=0.3, lw=0, color="C0"
    )
    if len(centers) == 1:
        ax.plot(centers, stats[:, 1], color="C0", marker="o", markersize=3)
    else:
        ax.plot(centers, stats[:, 1], color="C0")
    ax.set_xlabel(r"$y_{\rm true}$")
    ax.set_ylabel(ylabel)
    return ax


def plot_pit(
    pit: npt.ArrayLike,
    *,
    ax: mpl_axes.Axes | None = None,
    n_bins: int = 20,
    label: str | None = None,
    **kwargs: Any,
) -> mpl_axes.Axes:
    """Plots a histogram of the PIT values against the expected uniform.

    The shape names the failure: a U means the PDFs are too narrow
    (over-confident), a dome means they are too wide, a slope means they are
    biased (falling from 0 to 1 when the predictions are too high, rising
    when they are too low), and a spike at 0 or 1 counts catastrophic
    outliers.

    Args:
        pit: Probability integral transform of each object, in [0, 1],
            shape (n_objects,). Values that are not finite are dropped.
        ax: The axes to draw into; a new column-width figure if None.
        n_bins: Number of histogram bins on [0, 1].
        label: Legend label.
        **kwargs: Passed to ``ax.hist``.

    Returns:
        The axes drawn into.

    Raises:
        ValueError: If no PIT value is finite.
    """
    pit = _finite_pit(pit)
    ax = _axes(ax, width="column", aspect="golden")
    ax.hist(
        pit,
        bins=n_bins,
        range=(0, 1),
        density=True,
        histtype="step",
        label=label,
        **kwargs,
    )
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("PIT")
    ax.set_ylabel("density")
    return ax


def plot_pit_qq(
    pit: npt.ArrayLike,
    *,
    ax: mpl_axes.Axes | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> mpl_axes.Axes:
    """Quantile-quantile plot of the PIT sample against U(0, 1).

    The sorted PIT values are drawn against the quantiles of a uniform
    distribution, so perfect calibration is the diagonal and the deviation is
    in the same units as the probability itself. PDFs that are too narrow
    (over-confident) put too many PIT values near 0 and 1, which makes an S
    that runs below the diagonal on the left and above it on the right, while
    PDFs that are too wide make the mirrored S, above on the left and below on
    the right. A curve that lies entirely below the diagonal means the
    predictions are biased high (the true values fall low in their PDFs), and
    one entirely above it means they are biased low.

    Args:
        pit: Probability integral transform of each object, in [0, 1],
            shape (n_objects,). Values that are not finite are dropped.
        ax: The axes to draw into; a new column-width square figure if None.
        label: Legend label.
        **kwargs: Passed to ``ax.plot``.

    Returns:
        The axes drawn into.

    Raises:
        ValueError: If no PIT value is finite.
    """
    pit = _finite_pit(pit)
    ax = _axes(ax, width="column", aspect="square")
    ordered = np.sort(pit)
    uniform = (np.arange(1, ordered.size + 1) - 0.5) / ordered.size
    ax.plot(uniform, ordered, label=label, **kwargs)
    style.one_to_one(ax, 0.0, 1.0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("uniform quantile")
    ax.set_ylabel("PIT quantile")
    return ax


def plot_coverage(
    pit: npt.ArrayLike,
    *,
    ax: mpl_axes.Axes | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> mpl_axes.Axes:
    """Empirical against nominal coverage of central credible intervals.

    For each nominal level ``q``, the fraction of objects whose true value
    falls inside the central ``q`` credible interval of its own PDF. This is
    the plot to quote when someone asks "if I take your 68% interval, how often
    is it right?" -- the answer should be 68% of the time, i.e. the diagonal.

    Args:
        pit: Probability integral transform of each object, in [0, 1],
            shape (n_objects,). Values that are not finite are dropped.
        ax: The axes to draw into; a new column-width square figure if None.
        label: Legend label.
        **kwargs: Passed to ``ax.plot``.

    Returns:
        The axes drawn into.

    Raises:
        ValueError: If no PIT value is finite.
    """
    pit = _finite_pit(pit)
    ax = _axes(ax, width="column", aspect="square")
    nominal = np.linspace(0.0, 1.0, 101)
    empirical = metrics.pit_coverage(pit, nominal)
    ax.plot(nominal, empirical, label=label, **kwargs)
    style.one_to_one(ax, 0.0, 1.0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage")
    return ax


def plot_width_vs_error(
    width: npt.ArrayLike,
    error: npt.ArrayLike,
    *,
    n_bins: int = 20,
    ax: mpl_axes.Axes | None = None,
    **kwargs: Any,
) -> mpl_axes.Axes:
    """Plots median absolute error against predicted interval width.

    Objects are grouped into equal-count quantile bins of ``width``. Tied
    values stay in the same bin, and a tied value that fills a bin gets its
    own bin, so ties make bin counts unequal. In each non-empty bin the median
    width is plotted against the median of ``|error|``, with a shaded
    16th-84th percentile band when at least two bins are present. Non-finite
    ``(width, error)`` pairs are dropped first.

    Args:
        width: Non-negative predicted interval widths, shape (n_objects,).
        error: Prediction errors (signed or absolute), shape (n_objects,).
        n_bins: Number of equal-count quantile bins in ``width``, at least 1.
        ax: The axes to draw into; a new column-width figure if None.
        **kwargs: Passed to ``ax.plot`` for the median curve.

    Returns:
        The axes drawn into.

    Raises:
        ValueError: If ``n_bins`` is not a positive integer, ``width`` and
            ``error`` differ in size, no pair is finite, or any finite width
            is negative.
    """
    n_bins = _validate_positive_int(n_bins, "n_bins")
    w, err = _finite_pairs(
        width,
        error,
        names=("width", "error"),
        empty_message="no object has a finite width and error",
    )
    if (w < 0.0).any():
        raise ValueError("width must be non-negative")
    xs, stats = _equal_count_bin_percentiles(
        w,
        np.abs(err),
        n_bins,
        (16.0, 50.0, 84.0),
        x_mode="median",
        keep_empty=False,
    )
    low, median, high = stats[:, 0], stats[:, 1], stats[:, 2]

    ax = _axes(ax, width="column", aspect="tall")
    if "linestyle" not in kwargs and "ls" not in kwargs:
        kwargs["linestyle"] = "-"
    if "marker" not in kwargs:
        kwargs["marker"] = "o"
    if "markersize" not in kwargs and "ms" not in kwargs:
        kwargs["markersize"] = 3
    (line,) = ax.plot(xs, median, **kwargs)
    if len(xs) >= 2:
        ax.fill_between(xs, low, high, alpha=0.3, lw=0, color=line.get_color())
    ax.set_autoscaley_on(True)
    ax.autoscale_view(scalex=True, scaley=True)
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel("interval width")
    ax.set_ylabel("median absolute error")
    return ax


def plot_slices(
    values: npt.ArrayLike,
    groups: npt.ArrayLike | pd.Series | pd.Categorical | pd.Index,
    *,
    ax: mpl_axes.Axes | None = None,
    **kwargs: Any,
) -> mpl_axes.Axes:
    """Plots mean values across categorical or discrete groups as a bar chart.

    Rows where ``values`` is not finite or ``groups`` is missing are dropped.
    Group means and counts come from pandas ``groupby`` so they match a
    direct grouped summary, and a declared :class:`pandas.Categorical`
    preserves its category order.

    Args:
        values: Per-object numeric values to average, shape (n_objects,).
        groups: Per-object group labels, shape (n_objects,).
        ax: The axes to draw into; a new column-width figure if None.
        **kwargs: Passed to ``ax.bar``.

    Returns:
        The axes drawn into.

    Raises:
        ValueError: If ``values`` and ``groups`` differ in size or no row has
            a finite value and a non-missing group.
    """
    vals = np.asarray(values, dtype=float).ravel()
    grp = pd.Series(groups).reset_index(drop=True)
    if vals.size != len(grp):
        raise ValueError(
            f"values and groups differ in size: {vals.size} != {len(grp)}"
        )
    keep = np.isfinite(vals) & grp.notna().to_numpy()
    if not keep.any():
        raise ValueError("no object has a finite value and non-missing group")
    filtered_vals = pd.Series(vals[keep])
    filtered_grp = grp.iloc[np.flatnonzero(keep)].reset_index(drop=True)
    # sort=True preserves declared Categorical category order in pandas
    # (sort=False switches to first-appearance order) and sorts other dtypes.
    summary = filtered_vals.groupby(filtered_grp, observed=True, sort=True).agg(
        ["mean", "count"]
    )
    means = summary["mean"].to_numpy(dtype=float)
    counts = summary["count"].to_numpy(dtype=int)

    ax = _axes(ax, width="column", aspect="golden")
    positions = np.arange(len(summary))
    labels = [_format_slice_label(g) for g in summary.index]
    kwargs.setdefault("color", "C0")
    bars = ax.bar(positions, means, **kwargs)
    rotate = (
        len(labels) > 6
        or max(len(s) for s in labels) > 10
        or sum(len(s) for s in labels) > 35
    )
    tick_kwargs: dict[str, Any] = {"parse_math": False}
    if rotate:
        tick_kwargs["rotation"] = 45
        tick_kwargs["ha"] = "right"
    if len(labels) >= 15:
        tick_kwargs["fontsize"] = "x-small"
    ax.set_xticks(positions, labels, **tick_kwargs)
    label_kwargs: dict[str, Any] = {"padding": 2, "parse_math": False}
    if len(labels) >= 15:
        label_kwargs["rotation"] = 90
        label_kwargs["fontsize"] = "x-small"
    ax.bar_label(bars, labels=[f"n={int(c)}" for c in counts], **label_kwargs)
    ax.margins(y=0.22 if len(labels) >= 15 else 0.14)
    if (means.min() < 0.0) and (means.max() > 0.0):
        ax.axhline(0.0, color="k", ls="--", lw=0.8)
    ax.set_xlabel("group")
    ax.set_ylabel("mean value")
    return ax


def plot_stacked_pdfs(
    y_grid: _GridLike,
    pdfs: npt.ArrayLike,
    *,
    y_true: npt.ArrayLike | None = None,
    ax: mpl_axes.Axes | None = None,
    label: str | None = "stacked PDFs",
    truth_label: str | None = "truth",
    bin_edges: npt.ArrayLike | None = None,
    truth_bins: int | str | npt.ArrayLike = "auto",
    **kwargs: Any,
) -> mpl_axes.Axes:
    """Plots the sample distribution of the target: stacked PDFs against truth.

    The mean of the PDFs estimates the sample's distribution of the target
    only under assumptions that real PDFs rarely satisfy exactly (in
    photometric-redshift work this is the stacked n(z)), but it is what many
    analyses do, so how badly it fails is worth knowing. Each PDF is
    normalized by its grid's own rule before stacking, and the x-axis spans
    the truth and the central 99.8% of the stacked mass, not the whole grid
    -- a model's native grid reaches far into the tails.

    Args:
        y_grid: The grid the PDFs are on: a :class:`lazy.grid.Grid`, or
            uniformly spaced bin centers, shape (n_grid,).
        pdfs: PDFs on ``y_grid``, shape (n_objects, n_grid).
        y_true: True values, shape (n_objects,). If given, histogrammed
            on ``truth_bins`` for comparison.
        ax: The axes to draw into; a new column-width figure if None.
        label: Legend label of the stacked PDFs.
        truth_label: Legend label of the true histogram.
        bin_edges: With bare centers, the bin edges of histogram densities,
            shape (n_grid + 1,), as the module docstring describes.
        truth_bins: The true histogram's bins, as :func:`numpy.histogram`
            takes them, over the finite true values.
        **kwargs: Passed to ``ax.plot`` for the stacked PDFs, or to
            ``ax.stairs`` on a histogram grid.

    Returns:
        The axes drawn into.

    Raises:
        ValueError: If bare centers are not uniformly spaced; pass the Grid
            or ``bin_edges``.
    """
    centers, edges = _geometry(y_grid, bin_edges)
    _, density = metrics.normalize_grid_pdfs(_for_metrics(centers, edges), pdfs)
    stacked = density.mean(axis=0)
    ax = _axes(ax, width="column", aspect="golden")
    _stairs_or_line(ax, centers, edges, stacked, label=label, **kwargs)
    truth = None
    if y_true is not None:
        truth = np.asarray(y_true, dtype=float)
        finite = truth[np.isfinite(truth)]
        ax.hist(
            finite,
            bins=np.histogram_bin_edges(finite, bins=truth_bins).tolist(),
            density=True,
            histtype="step",
            color="k",
            lw=0.8,
            label=truth_label,
        )
    ax.set_xlim(*_central_range(centers, edges, stacked, truth))
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"$y$")
    ax.set_ylabel("density")
    return ax


def _rows_to_draw(
    n_rows: int,
    indices: npt.ArrayLike | None,
    n_objects: int,
    random_state: int,
    *,
    empty_message: str = "there is no object to draw",
) -> npt.NDArray[np.int_]:
    """Selects row indices to plot: ``indices``, or a reproducible draw.

    Raises:
        ValueError: If ``n_objects`` is not a positive integer, there is no
            row to draw, or ``indices`` is empty, non-integer, or out of
            range.
    """
    if n_rows < 1:
        raise ValueError(empty_message)
    if indices is None:
        n_objects = _validate_positive_int(n_objects, "n_objects")
        rng = np.random.default_rng(random_state)
        return np.asarray(
            rng.choice(n_rows, size=min(n_objects, n_rows), replace=False),
            dtype=int,
        )
    selected = np.atleast_1d(np.asarray(indices))
    if selected.ndim != 1:
        raise ValueError("indices must be a non-empty 1-D sequence")
    if selected.size == 0:
        raise ValueError(f"indices: {empty_message}")
    if selected.dtype.kind == "f":
        if not np.isfinite(selected).all() or not np.all(
            selected == np.floor(selected)
        ):
            raise ValueError("indices must contain integer row positions")
    elif selected.dtype.kind not in ("i", "u"):
        raise ValueError("indices must contain integer row positions")
    out = selected.astype(int)
    if (out < -n_rows).any() or (out >= n_rows).any():
        raise ValueError(
            f"indices must lie in [{-n_rows}, {n_rows - 1}], got {out.tolist()}"
        )
    return out % n_rows


def _panel_axes(
    axes: mpl_axes.Axes
    | Sequence[mpl_axes.Axes]
    | npt.NDArray[np.object_]
    | None,
    n_panels: int,
    *,
    sharex: bool = False,
    layout: str | None = None,
) -> npt.NDArray[np.object_]:
    """``axes`` flattened, or a new grid of up to three columns of them."""
    if axes is None:
        ncols = min(3, n_panels)
        nrows = int(np.ceil(n_panels / ncols))
        _, axes = plt.subplots(
            nrows,
            ncols,
            figsize=style.figsize(width="text", aspect=0.33 * nrows),
            squeeze=False,
            sharex=sharex,
            layout=layout,
        )
    flat = np.atleast_1d(np.asarray(axes, dtype=object)).ravel()
    if flat.size < n_panels:
        raise ValueError(
            f"axes must contain at least {n_panels} matplotlib Axes, "
            f"got {flat.size}"
        )
    if not all(isinstance(ax, mpl_axes.Axes) for ax in flat):
        raise ValueError("axes must contain only matplotlib Axes")
    return flat


def plot_pdfs(
    y_grid: _GridLike,
    pdfs: npt.ArrayLike,
    *,
    y_true: npt.ArrayLike | None = None,
    indices: npt.ArrayLike | None = None,
    n_objects: int = 6,
    random_state: int = 0,
    axes: mpl_axes.Axes
    | Sequence[mpl_axes.Axes]
    | npt.NDArray[np.object_]
    | None = None,
    bin_edges: npt.ArrayLike | None = None,
) -> npt.NDArray[np.object_]:
    """Plots a handful of individual PDFs, with their true values marked.

    Summary statistics hide multimodality; this is where you see it. By
    default ``n_objects`` objects are drawn at random (reproducibly), or pass
    ``indices`` to pick them yourself. The shared x-axis spans the drawn
    objects' true values and the central 99.8% of each one's mass.

    Args:
        y_grid: The grid the PDFs are on: a :class:`lazy.grid.Grid`, or
            uniformly spaced bin centers, shape (n_grid,).
        pdfs: PDFs on ``y_grid``, shape (n_objects, n_grid), or one PDF,
            shape (n_grid,).
        y_true: True values, shape (n_objects,), marked as dashed
            vertical lines if given; a scalar with one PDF.
        indices: Rows of ``pdfs`` to draw; ``n_objects`` random rows if None.
        n_objects: Number of objects drawn at random when ``indices`` is
            None, at least one.
        random_state: Seed of the random draw.
        axes: Axes to draw into, one per object; a new text-width grid of
            up to three columns if None. Spare axes are hidden.
        bin_edges: With bare centers, the bin edges of histogram densities,
            shape (n_grid + 1,), drawn as steps.

    Returns:
        The flattened array of axes.

    Raises:
        ValueError: If bare centers are not uniformly spaced (pass the Grid
            or ``bin_edges``), ``pdfs`` does not fit the grid, or there is
            no object to draw.
    """
    centers, edges = _geometry(y_grid, bin_edges)
    pdfs = np.atleast_2d(np.asarray(pdfs, dtype=float))
    if pdfs.ndim != 2 or pdfs.shape[1] != centers.size:
        raise ValueError(
            f"pdfs must have shape (n_objects, {centers.size}): {pdfs.shape=}"
        )
    indices = _rows_to_draw(
        len(pdfs),
        indices,
        n_objects,
        random_state,
        empty_message="there is no PDF to draw",
    )
    axes_array = _panel_axes(axes, len(indices), sharex=True)
    truth = (
        None
        if y_true is None
        else np.atleast_1d(np.asarray(y_true, dtype=float))
    )
    _, density = metrics.normalize_grid_pdfs(
        _for_metrics(centers, edges), pdfs[indices]
    )
    ranges = [
        _central_range(
            centers, edges, row, None if truth is None else truth[[index]]
        )
        for row, index in zip(density, indices, strict=True)
    ]
    xlim = (min(lo for lo, _ in ranges), max(hi for _, hi in ranges))
    for ax, row in zip(axes_array, indices, strict=False):
        _stairs_or_line(ax, centers, edges, pdfs[row], color="C0")
        if truth is not None:
            ax.axvline(float(truth[row]), color="k", ls="--", lw=0.8)
        ax.set_xlim(*xlim)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(r"$y$")
    for ax in axes_array[len(indices) :]:
        ax.set_visible(False)
    return axes_array


def _root_figure(ax: mpl_axes.Axes) -> mpl_figure.Figure | None:
    """The top-level Figure enclosing ``ax``, walking out of any SubFigure."""
    fig: Any = ax.figure
    while fig is not None and not isinstance(fig, mpl_figure.Figure):
        parent = fig.figure
        if parent is fig:
            break
        fig = parent
    return fig if isinstance(fig, mpl_figure.Figure) else None


def _validate_exact_axes(
    axes: mpl_axes.Axes | Sequence[mpl_axes.Axes] | npt.NDArray[np.object_],
    n_panels: int,
) -> tuple[mpl_figure.Figure, npt.NDArray[np.object_]]:
    """Validates ``axes`` holds ``n_panels`` distinct Axes on one Figure."""
    supplied = np.asarray(axes, dtype=object).ravel()
    if supplied.size != n_panels:
        raise ValueError(
            f"axes must contain {n_panels} matplotlib Axes, got {supplied.size}"
        )
    if not all(isinstance(ax, mpl_axes.Axes) for ax in supplied):
        raise ValueError(
            f"axes must contain {n_panels} matplotlib Axes, got "
            f"{supplied.size} with a non-Axes element"
        )
    if len({id(ax) for ax in supplied}) != n_panels:
        raise ValueError(
            f"axes must contain {n_panels} distinct matplotlib Axes"
        )
    figs = {_root_figure(ax) for ax in supplied}
    if len(figs) != 1 or None in figs:
        raise ValueError(f"all {n_panels} axes must belong to the same Figure")
    fig = figs.pop()
    assert fig is not None
    return fig, supplied


def diagnostic_panel(
    y_true: npt.ArrayLike,
    y_grid: _GridLike,
    pdfs: npt.ArrayLike,
    *,
    point: str = "median",
    label: str | None = None,
    bin_edges: npt.ArrayLike | None = None,
    scale: Literal["1+y", "none"] = "none",
    axes: Sequence[mpl_axes.Axes] | npt.NDArray[np.object_] | None = None,
) -> mpl_figure.Figure:
    """Draws the four-panel summary of one estimator.

    The panels cover accuracy, bias, calibration and the sample
    distribution: predicted against true values, the residual trend, the
    PIT Q-Q and the stacked PDFs against the truth. The figure is returned
    open; closing it is up to the caller.

    Args:
        y_true: True values, shape (n_objects,).
        y_grid: The grid the PDFs are on: a :class:`lazy.grid.Grid`, or
            uniformly spaced bin centers, shape (n_grid,). Point estimates
            and PIT follow its normalization, so a histogram grid's
            densities are read as constant across their bins.
        pdfs: PDFs on ``y_grid``, shape (n_objects, n_grid).
        point: Point estimate to use, a key of
            :func:`lazy.metrics.grid_point_estimates` (defaults to
            ``"median"``).
        label: Legend label (and figure title when creating a new figure;
            leaves any caller title untouched when ``axes`` is supplied).
        bin_edges: With bare centers, the bin edges of histogram densities,
            shape (n_grid + 1,).
        scale: ``"none"`` for plain residuals, or ``"1+y"`` for the
            photometric-redshift convention, which also draws DC1's
            outlier boundary on the first panel.
        axes: Four distinct :class:`matplotlib.axes.Axes` sharing one root
            figure, drawn in row-major order. When supplied,
            ``fig.tight_layout()`` and ``fig.suptitle(label)`` are skipped so
            the caller's layout and title are preserved. A new 2x2 figure is
            created if None.

    Returns:
        The :class:`matplotlib.figure.Figure` containing the panels.

    Raises:
        ValueError: If ``axes`` does not contain exactly four distinct
            matplotlib ``Axes`` from the same figure, or if bare centers are
            not uniformly spaced (pass the Grid or ``bin_edges``).
    """
    panel_axes: npt.NDArray[np.object_] | None = None
    fig: mpl_figure.Figure | None = None
    if axes is not None:
        fig, panel_axes = _validate_exact_axes(axes, 4)

    y_true = np.asarray(y_true, dtype=float)
    marked = _for_metrics(*_geometry(y_grid, bin_edges))
    y_pred = metrics.grid_point_estimate(marked, pdfs, point)
    _, pit = metrics.pdf_metrics(y_true, marked, pdfs)

    if panel_axes is None or fig is None:
        fig, grid_axes = plt.subplots(
            2, 2, figsize=style.figsize(width="text", aspect=0.85)
        )
        panel_axes = np.asarray(grid_axes, dtype=object).ravel()
        own_figure = True
    else:
        own_figure = False

    plot_actual_vs_predicted(
        y_true, y_pred, ax=panel_axes[0], outlier_lines=scale == "1+y"
    )
    plot_residuals(y_true, y_pred, ax=panel_axes[1], scale=scale)
    plot_pit_qq(pit, ax=panel_axes[2], label=label)
    plot_stacked_pdfs(
        y_grid, pdfs, y_true=y_true, ax=panel_axes[3], bin_edges=bin_edges
    )
    panel_axes[3].legend(loc="upper right")
    if label and own_figure:
        fig.suptitle(label)
    if own_figure:
        fig.tight_layout()
    return fig
