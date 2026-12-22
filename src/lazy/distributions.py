# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Per-object distributions of the target, in the form each model produces.

A model's native answer is a *distribution*, not a table on some grid. The
bar-distribution models (TabPFN, LimiX) and TabFM's bin hierarchy give
probability masses in buckets; TabICL gives quantiles. Both are exactly a
piecewise-linear cumulative distribution function (CDF), so one small algebra
serves them all without approximation:

* :class:`HistogramDistribution` -- masses in buckets shared by every row,
  uniform within each bucket (qp's ``hist`` parameterization);
* :class:`QuantileDistribution` -- values at fixed cumulative levels,
  linear in between, each tail beyond the outermost levels spread evenly
  over one quantile spacing (qp's ``quant``);
* :class:`MixtureDistribution` -- a weighted mixture of continuous
  distributions (histograms, quantiles, or nested mixtures, flattened on
  construction), as bagged members and TabFM's dithers produce.

The method names are those of :mod:`scipy.stats` and LSST DESC's ``qp``:
``pdf``, ``cdf``, ``ppf``, ``sf``, ``rvs``, ``mean``, ``median``, ``mode``,
``std``, ``var``, ``interval``. ``pmf`` gives each row's point masses (atoms)
at the requested values, ``0`` where there is no atom. ``pit`` gives each
row's CDF at its own value, ``F_i(y_i)``, without the full ``cdf(values)``
table, randomized uniformly inside ``[F_i(y_i-), F_i(y_i)]`` at atoms.
``crps`` gives each row's exact continuous ranked probability score at its own
value, without a grid.
:meth:`~HistogramDistribution.on_grid` gives the densities on a
:class:`~lazy.grid.Grid` exactly as ``predict_proba`` returns them, and
``to_qp`` / :func:`from_qp` convert to and from qp ensembles (install
``lazy-tfm[qp]``) for RAIL.

The private functions that put a distribution on a grid, and compute its
mean and variance, take numpy arrays or torch tensors (through
``array_api_compat``), so that :mod:`lazy.models._differentiable` runs the
same code on torch's autograd graph. Gradients pass through the arithmetic
on the masses and on the quantile values. Every search for an index (a
bucket, a knot, a tie) runs in numpy on detached values, carries no gradient,
and gathers from the arrays with the indices it finds. The point masses of tied
quantile values are steps between fixed levels, so they carry none either.

Typical usage example:

  dist = model.predict_distribution(X_test)
  low, median, high = dist.ppf([0.16, 0.5, 0.84]).T
  samples = dist.rvs(100, random_state=0)
  pit = dist.pit(y_test)
  crps = dist.crps(y_test)
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
import dataclasses
import operator
from typing import Any, cast, Literal, overload, TypeAlias

import array_api_compat
import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy import _arrays
from lazy import _inputs
from lazy import _typing
from lazy import grid as grid_lib

__all__ = [
    "CategoricalDistribution",
    "Distribution",
    "HistogramDistribution",
    "MixtureDistribution",
    "QuantileDistribution",
    "concatenate",
    "from_qp",
]

# How much denser than every segment between the quantiles a quantile
# distribution's tail must be to be its mode, relatively.
_MODE_RTOL = 1e-9

# Equal-density tie tolerance for ``MixtureDistribution.mode()``: pick the
# first eligible interval whose density is within this relative tolerance of
# the row's peak density.
_MODE_TIE_RTOL = 1e-12

# Union intervals in ``MixtureDistribution.mode()`` at most this many ULPs
# wide (relative to the local edge magnitude or half the row's support span)
# are skipped as rounding slivers unless an active component has its own
# positive-mass bucket that narrow covering the interval.
_MODE_SLIVER_ULPS = 16

# A mixture's quantiles, mode and ``to_histogram`` come from its histogram
# on the union of the components' edges, which holds members x buckets
# values per row: a bagged model's 40,008 for eight members of 5,000
# buckets. ``_histogram_blocks`` sizes blocks so each union histogram holds
# about this many bytes. Mixed blocks size rows with ``64 * knots_per_row``
# bytes per row so their ~8 working arrays together stay near this bound
# (each array holds about one eighth of it).
_MIXTURE_BLOCK_BYTES = 32 * 2**20

Ancil: TypeAlias = Mapping[str, npt.NDArray[Any]]
"""Optional per-object metadata carried alongside a distribution, as in qp: each
value has one entry per row.
"""


def _freeze(array: npt.ArrayLike) -> _typing.FloatArray:
    """A read-only float64 copy of ``array``."""
    out = np.array(array, dtype=np.float64)
    out.flags.writeable = False
    return out


def _validate_bins(bins: npt.ArrayLike) -> _typing.FloatArray:
    """Validates bucket edges as a finite, non-decreasing 1-D float64 array."""
    edges = np.asarray(bins, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all():
        raise ValueError("bins must be a finite 1-D array of >= 2 edges")
    if np.any(np.diff(edges) < 0):
        raise ValueError("bins must be non-decreasing")
    return edges


def _check_ancil(ancil: Ancil | None, n_rows: int) -> dict[str, Any] | None:
    """Validates that every metadata column has one entry per row."""
    if ancil is None:
        return None
    checked = {key: np.asarray(value) for key, value in ancil.items()}
    for key, value in checked.items():
        if len(value) != n_rows:
            raise ValueError(
                f"ancil[{key!r}] has {len(value)} entries for {n_rows} rows"
            )
    return checked


def _slice_ancil(ancil: dict[str, Any] | None, rows: Any) -> Any:
    """The metadata of the selected rows, one entry per selected row.

    A single integer row selects a one-row distribution, so its metadata is
    indexed by a one-element array to keep one entry per row rather than a
    bare scalar.
    """
    if ancil is None:
        return None
    if np.ndim(rows) == 0 and np.issubdtype(np.asarray(rows).dtype, np.integer):
        rows = np.atleast_1d(rows)
    return {key: value[rows] for key, value in ancil.items()}


def _as_row_values(values: npt.ArrayLike, n_rows: int) -> _typing.FloatArray:
    """One value per row as a float array, shape (n_rows,), without NaN."""
    out = np.asarray(values, dtype=np.float64)
    if out.shape != (n_rows,):
        raise ValueError(
            f"values must have shape ({n_rows},), one per row: {out.shape=}"
        )
    if np.isnan(out).any():
        raise ValueError("values must not contain NaN")
    return out


def _unit(values: Any) -> Any:
    """Cumulative probabilities clipped to [0, 1], numpy's or torch's.

    A cumulative sum of masses that add to one can round to just above one
    (or a weighted sum of CDFs to just outside [0, 1]); clipping keeps every
    CDF a probability and non-decreasing, so differences between its values
    are never negative masses.
    """
    return _arrays.clip(values, 0.0, 1.0)


def _closed_bucket(
    edges: _typing.FloatArray, values: _typing.FloatArray
) -> _typing.IntArray:
    """The bucket holding each value, ``edges[i] <= value < edges[i + 1]``.

    As in ``np.histogram``, the last edge closes the last bucket of non-zero
    width, so a value on it is inside. Values outside the edges give -1 or
    ``edges.size - 1``.
    """
    index = np.searchsorted(edges, values, side="right") - 1
    last = np.searchsorted(edges, edges[-1], side="left") - 1
    return np.where(values == edges[-1], last, index)


def _tail_gaps(
    gaps: _typing.FloatArray,
) -> tuple[_typing.IntArray, _typing.IntArray]:
    """The spacing each tail of a quantile row borrows as its width.

    The outermost spacing or, where the outermost values are tied, the
    nearest non-zero one; for a row of equal values, whose spacings are all
    zero, the first and the last.

    Args:
        gaps: The spacings of each row's values, shape (n_rows, n_gaps).

    Returns:
        A tuple (first, last) of spacing indices, each of shape (n_rows,).
    """
    wide = gaps > 0
    first = np.argmax(wide, axis=1)
    last = gaps.shape[1] - 1 - np.argmax(wide[:, ::-1], axis=1)
    return first, last


def _quantile_pieces(
    quants: _typing.FloatArray,
    locs: _typing.FloatArray,
    values: _typing.FloatArray,
) -> tuple[_typing.FloatArray, _typing.IntArray]:
    """Which piece of each quantile row's density holds each value.

    The pieces of :meth:`QuantileDistribution.pdf`: the segments between
    adjacent values, the outermost values belonging to the segments they
    end, and one tail on each side that carries probability, reaching one
    spacing (:func:`_tail_gaps`) beyond the outermost value, its far end
    included. A piece's density is its probability over its width.

    Args:
        quants: The levels, increasing, shape (n_levels,).
        locs: Each row's values, non-decreasing, shape (n_rows, n_levels).
        values: Where to look, one row of values per row, shape (n_rows,
            n_values).

    Returns:
        A tuple (mass, gap): the probability of the piece holding each
        value, 0 beyond the tails; and the index ``k`` of the spacing
        ``locs[:, k + 1] - locs[:, k]`` that is the piece's width; both of
        the shape of ``values``.
    """
    steps = np.diff(quants)
    gaps = np.diff(locs, axis=1)
    rows = np.arange(len(locs))
    segment = np.array(
        [
            _closed_bucket(row, row_values)
            for row, row_values in zip(locs, values)
        ],
        dtype=np.intp,
    ).reshape(values.shape)
    mass = np.where((segment >= 0) & (segment < steps.size), 1.0, 0.0)
    gap = np.clip(segment, 0, steps.size - 1)
    mass = mass * steps[gap]
    first, last = _tail_gaps(gaps)
    below = (gaps[rows, first] * (quants[0] > 0))[:, None]
    above = (gaps[rows, last] * (quants[-1] < 1))[:, None]
    lowest, highest = locs[:, :1], locs[:, -1:]
    in_below = (below > 0) & (values >= lowest - below) & (values < lowest)
    in_above = (above > 0) & (values > highest) & (values <= highest + above)
    mass = np.where(
        in_below, quants[0], np.where(in_above, 1 - quants[-1], mass)
    )
    gap = np.where(
        in_below, first[:, None], np.where(in_above, last[:, None], gap)
    )
    return mass, gap


def _tail_widths(quants: _typing.FloatArray, locs: Any) -> tuple[Any, Any]:
    """How far each quantile row's tails reach: a tuple (below, above).

    One quantile spacing (:func:`_tail_gaps`); zero for a row whose values
    are all equal and for a tail that carries no probability (a level of 0
    or 1).

    Args:
        quants: The levels, increasing, shape (n_levels,).
        locs: Each row's values, non-decreasing, shape (n_rows, n_levels), a
            numpy array or a torch tensor.

    Returns:
        A tuple (below, above), each of ``locs``'s kind and shape (n_rows,).
    """
    gaps = locs[:, 1:] - locs[:, :-1]
    first, last = _tail_gaps(_arrays.detached(gaps))
    rows = np.arange(len(first))
    return (
        gaps[rows, first] * float(quants[0] > 0),
        gaps[rows, last] * float(quants[-1] < 1),
    )


def _knots(quants: _typing.FloatArray, locs: Any) -> tuple[Any, Any]:
    """Returns a tuple (levels, locs): a quantile CDF's knots, tails included.

    The levels gain 0 below and 1 above unless they already reach them,
    and each row's values gain the ends of its tails.

    Args:
        quants: The levels, increasing, shape (n_levels,).
        locs: Each row's values, non-decreasing, shape (n_rows, n_levels), a
            numpy array or a torch tensor.

    Returns:
        The levels, a numpy array of shape (n_knots,), and the values, of
        ``locs``'s kind and shape (n_rows, n_knots).
    """
    xp = array_api_compat.array_namespace(locs)
    levels = quants
    below, above = _tail_widths(quants, locs)
    if levels[0] > 0:
        levels = np.concatenate([[0.0], levels])
        locs = xp.concat([(locs[:, 0] - below)[:, None], locs], axis=1)
    if levels[-1] < 1:
        levels = np.concatenate([levels, [1.0]])
        locs = xp.concat([locs, (locs[:, -1] + above)[:, None]], axis=1)
    return levels, locs


def _quantile_cdf(
    quants: _typing.FloatArray,
    locs: Any,
    values: _typing.FloatArray,
    *,
    clip: bool = True,
    close_right: _typing.BoolArray | None = None,
) -> Any:
    """Each quantile row's CDF at its own values; exact.

    ``np.interp`` between the knots of :func:`_knots`; on a torch tensor,
    np.interp's own formula, which keeps the graph.

    Args:
        quants: The levels, increasing, shape (n_levels,).
        locs: Each row's values, non-decreasing, shape (n_rows, n_levels), a
            numpy array or a torch tensor.
        values: Where to evaluate each row, shape (n_rows, n_values).
        clip: Whether to clip the result into [0, 1].
        close_right: Optional boolean mask over columns (shape (n_values,))
            that keeps the upper segment's gradient at ``row[-1]``.

    Returns:
        The cumulative probabilities, within [0, 1] when ``clip`` is True,
        of ``locs``'s kind and shape (n_rows, n_values).
    """
    xp = array_api_compat.array_namespace(locs)
    levels, knots = _knots(quants, locs)
    if array_api_compat.is_numpy_array(knots):
        # The same values, several times faster: np.interp's C loop finds
        # each knot from the one before.
        out = np.empty(values.shape)
        for row, row_values in enumerate(values):
            out[row] = np.interp(
                row_values, knots[row], levels, left=0.0, right=1.0
            )
        return _unit(out) if clip else out
    fixed = _arrays.detached(knots)
    row_indices = []
    for row, row_values in zip(fixed, values, strict=True):
        row_idx = np.searchsorted(row, row_values, side="right") - 1
        if close_right is not None:
            row_last = np.searchsorted(row, row[-1], side="left") - 1
            row_idx = np.where(
                close_right & (row_values == row[-1]), row_last, row_idx
            )
        row_indices.append(row_idx)
    index = np.array(row_indices, dtype=np.intp).reshape(values.shape)
    last = levels.size - 1
    start = np.clip(index, 0, last - 1)
    rows = np.arange(len(fixed))[:, None]
    # As np.interp: 0 below the knots, 1 from the last on, and a segment of
    # no width at its level. On a knot, the formula gives the knot's own
    # level exactly, and keeps the gradient of the segment above it.
    exact = (
        (index < 0)
        | (index >= last)
        | (fixed[rows, start + 1] == fixed[rows, start])
    )
    level = np.where(
        index < 0, 0.0, np.where(index >= last, 1.0, levels[start])
    )
    low, high = knots[rows, start], knots[rows, start + 1]
    safe_width = xp.where(xp.asarray(exact), 1.0, high - low)
    # A copy: torch cannot wrap a read-only (broadcast) numpy array.
    frac = (xp.asarray(values.copy()) - low) / safe_width
    value = (
        xp.asarray(levels[start]) + xp.asarray(np.diff(levels)[start]) * frac
    )
    res = xp.where(xp.asarray(exact), xp.asarray(level), value)
    if clip:
        res = _unit(res)
    val_nan = np.isnan(values)
    row_nan = xp.any(xp.isnan(knots), axis=1, keepdims=True)
    return xp.where(xp.asarray(val_nan) | row_nan, float("nan"), res)


def _quantile_atoms(
    quants: _typing.FloatArray,
    locs: _typing.FloatArray,
    values: _typing.FloatArray,
) -> _typing.FloatArray | None:
    """Each quantile row's point mass at ``values``, or None for none.

    A tail has no width only in a row of equal values, so every point mass
    is a tie between values; most rows have none to look for.

    Args:
        quants: The levels, increasing, shape (n_levels,).
        locs: Each row's values, non-decreasing, shape (n_rows, n_levels).
        values: Where to look, shape (n_values,).

    Returns:
        The point masses, shape (n_rows, n_values), or None.
    """
    if not (locs[:, 1:] == locs[:, :-1]).any():
        return None
    levels, knots = _knots(quants, locs)
    steps = np.diff(levels)
    tied = (np.diff(knots, axis=1) == 0) & (steps > 0)
    if not tied.any():
        return None
    out = np.zeros((len(locs), values.size))
    for row, knot in zip(*np.nonzero(tied), strict=True):
        out[row] += steps[knot] * (values == knots[row, knot])
    return out


def _quantile_bin_densities(
    quants: _typing.FloatArray, locs: Any, edges: _typing.FloatArray
) -> Any:
    """The mass of each quantile row in each bin over its width.

    Args:
        quants: The levels, increasing, shape (n_levels,).
        locs: Each row's values, non-decreasing, shape (n_rows, n_levels), a
            numpy array or a torch tensor.
        edges: The bin edges, strictly increasing, shape (n_bins + 1,).

    Returns:
        The unnormalized densities, of ``locs``'s kind and shape (n_rows,
        n_bins).
    """
    xp = array_api_compat.array_namespace(locs)
    cdf = _quantile_cdf(
        quants, locs, np.broadcast_to(edges, (len(locs), edges.size))
    )
    atoms = _quantile_atoms(quants, _arrays.detached(locs), edges[:-1])
    if atoms is not None:
        atoms = xp.asarray(atoms)
    masses = _masses_from(cdf, atoms)[0]
    return _arrays.update(masses, operator.truediv, xp.asarray(np.diff(edges)))


def _quantile_mean(quants: _typing.FloatArray, locs: Any) -> Any:
    """The mean of each quantile row, of ``locs``'s kind, shape (n_rows,)."""
    xp = array_api_compat.array_namespace(locs)
    levels, knots = _knots(quants, locs)
    step = np.diff(levels)
    return xp.sum(
        xp.asarray(step * 0.5) * (knots[:, :-1] + knots[:, 1:]), axis=1
    )


def _quantile_var(quants: _typing.FloatArray, locs: Any) -> Any:
    """The variance of each quantile row, of ``locs``'s kind, shape (n_rows,).

    About each row's mean, not as E[x^2] - mean^2, which cancels when the
    values sit far from zero.
    """
    xp = array_api_compat.array_namespace(locs)
    levels, knots = _knots(quants, locs)
    step = np.diff(levels)
    mean = xp.sum(
        xp.asarray(step * 0.5) * (knots[:, :-1] + knots[:, 1:]), axis=1
    )
    shifted = knots - mean[:, None]
    low, high = shifted[:, :-1], shifted[:, 1:]
    return xp.sum(
        xp.asarray(step) * (low**2 + low * high + high**2) / 3.0, axis=1
    )


def _probabilities(masses: Any, widths: _typing.FloatArray) -> Any:
    """Histogram rows' masses renormalized to sum to one per row.

    An empty row is a uniform density over the buckets, as
    :meth:`lazy.grid.Grid.normalize` makes an empty row: each bucket's
    probability is its share of the total width, so that a zero-width
    bucket carries none; uniform over every bucket if none has a width.

    Args:
        masses: Non-negative masses, shape (n_rows, n_buckets), a numpy
            array or a torch tensor.
        widths: The bucket widths, shape (n_buckets,).

    Returns:
        A new array of ``masses``'s kind and shape.
    """
    xp = array_api_compat.array_namespace(masses)
    masses, total = _arrays.row_totals(masses)
    full = total > 0
    probabilities = masses / xp.where(full, total, 1.0)
    if bool(xp.all(full)):
        return probabilities
    # Over the widest bucket first, so that finite widths cannot sum to inf.
    weights = (
        widths / widths.max() if widths.max() > 0 else np.ones_like(widths)
    )
    return _arrays.put(probabilities, ~full, weights / weights.sum())


def _locate(
    bins: _typing.FloatArray,
    values: _typing.FloatArray,
    side: Literal["left", "right"] = "right",
) -> tuple[_typing.IntArray, _typing.FloatArray]:
    """Returns a tuple (bucket, fraction of it below each value).

    Both have the shape of ``values``; the bucket is clipped to the
    buckets, the fraction to [0, 1], and a zero-width bucket counts as
    wholly below.
    """
    widths = np.diff(bins)
    index = np.clip(
        np.searchsorted(bins, values, side=side) - 1, 0, widths.size - 1
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = np.where(
            widths[index] > 0, (values - bins[index]) / widths[index], 1.0
        )
    return index, np.clip(fraction, 0.0, 1.0, out=fraction)


def _histogram_cdf(
    bins: _typing.FloatArray,
    probabilities: Any,
    values: _typing.FloatArray,
    *,
    left: bool = False,
    clip: bool = True,
) -> Any:
    """Histogram rows' CDF at ``values``; exact.

    Args:
        bins: The bucket edges, non-decreasing, shape (n_buckets + 1,).
        probabilities: Each row's renormalized masses, shape (n_rows,
            n_buckets), a numpy array or a torch tensor.
        values: Where to evaluate, shape (n_values,) or (n_rows, n_values).
        left: When True, evaluate the left limit ``F(y-)`` instead of ``F(y)``.
        clip: Whether to clip the result into [0, 1].

    Returns:
        The cumulative probabilities, of ``probabilities``'s kind and shape
        (n_rows, n_values).
    """
    xp = array_api_compat.array_namespace(probabilities)
    index, fraction = _locate(bins, values, side="left" if left else "right")
    rows: Any = (
        np.arange(probabilities.shape[0])[:, None]
        if values.ndim == 2
        else slice(None)
    )
    below = _mass_below(probabilities, rows, index)
    value = _arrays.update(
        probabilities[rows, index], operator.mul, xp.asarray(fraction)
    )
    value = _arrays.update(value, operator.add, below)
    if left:
        value = _arrays.put(value, values <= bins[0], 0.0)
        value = _arrays.put(value, values > bins[-1], 1.0)
    else:
        value = _arrays.put(value, values < bins[0], 0.0)
        value = _arrays.put(value, values >= bins[-1], 1.0)
    value = _arrays.put(value, np.isnan(values), float("nan"))
    return _unit(value) if clip else value


def _mass_below(probabilities: Any, rows: Any, index: Any) -> Any:
    """Histogram rows' mass in the buckets below ``index``.

    Gathered from the cumulative sum at ``index - 1`` and zeroed at bucket
    0, without the leading zero column that ``include_initial`` would copy
    the whole cumulative sum to add.

    Args:
        probabilities: Each row's renormalized masses, shape (n_rows,
            n_buckets), a numpy array or a torch tensor.
        rows: The rows to gather from, paired with ``index``, or
            ``slice(None)`` for every row at every index.
        index: The buckets, a numpy integer array.

    Returns:
        The masses, of ``probabilities``'s kind, shaped as the gather.
    """
    xp = array_api_compat.array_namespace(probabilities)
    below = xp.cumulative_sum(probabilities, axis=1)[rows, index - 1]
    return _arrays.put(below, index == 0, 0.0)


def _histogram_atoms(
    bins: _typing.FloatArray, probabilities: Any, values: _typing.FloatArray
) -> Any:
    """Histogram rows' point masses at ``values``, or None for none.

    Args:
        bins: The bucket edges, non-decreasing, shape (n_buckets + 1,).
        probabilities: Each row's renormalized masses, shape (n_rows,
            n_buckets), a numpy array or a torch tensor.
        values: Where to look, shape (n_values,).

    Returns:
        The mass of the zero-width buckets on each value, of
        ``probabilities``'s kind and shape (n_rows, n_values), or None.
    """
    zero = np.diff(bins) == 0
    if not zero.any():
        return None
    xp = array_api_compat.array_namespace(probabilities)
    at = values[:, None] == bins[:-1][zero]
    return probabilities[:, zero] @ xp.asarray(at.T, dtype=xp.float64)


def _histogram_bin_densities(
    bins: _typing.FloatArray, probabilities: Any, edges: _typing.FloatArray
) -> Any:
    """The mass of each histogram row in each bin over its width.

    On the buckets' own edges, each bin is one bucket: its mass over its
    width, without the cumulative sums of the CDF, which lose a small bin's
    precision.

    Args:
        bins: The bucket edges, non-decreasing, shape (n_buckets + 1,).
        probabilities: Each row's renormalized masses, shape (n_rows,
            n_buckets), a numpy array, overwritten on the buckets' own
            edges, or a torch tensor.
        edges: The bin edges, strictly increasing, shape (n_bins + 1,).

    Returns:
        The unnormalized densities, of ``probabilities``'s kind and shape
        (n_rows, n_bins).
    """
    xp = array_api_compat.array_namespace(probabilities)
    if np.array_equal(edges, bins):
        masses = probabilities
    else:
        cdf = _histogram_cdf(bins, probabilities, edges)
        atoms = _histogram_atoms(bins, probabilities, edges[:-1])
        masses = _masses_from(cdf, atoms)[0]
    return _arrays.update(masses, operator.truediv, xp.asarray(np.diff(edges)))


def _histogram_mean(bins: _typing.FloatArray, probabilities: Any) -> Any:
    """The mean of each histogram row, of ``probabilities``'s kind."""
    xp = array_api_compat.array_namespace(probabilities)
    return probabilities @ xp.asarray(0.5 * (bins[:-1] + bins[1:]))


def _histogram_var(bins: _typing.FloatArray, probabilities: Any) -> Any:
    """The variance of each histogram row, of ``probabilities``'s kind.

    About each row's mean, not as E[x^2] - mean^2, which cancels when the
    values sit far from zero: a bucket centered ``d`` from the mean and ``w``
    wide contributes ``d^2 + w^2 / 12``.
    """
    widths = np.diff(bins)
    centres = 0.5 * (bins[:-1] + bins[1:])
    mean = _histogram_mean(bins, probabilities)
    if array_api_compat.is_numpy_array(probabilities):
        offset = centres - mean[:, None]
        offset **= 2
        spread = probabilities @ (widths**2 / 12.0)
        return np.einsum("ij,ij->i", probabilities, offset) + spread
    xp = array_api_compat.array_namespace(probabilities)
    offset = xp.asarray(centres) - mean[:, None]
    spread = probabilities @ xp.asarray(widths**2 / 12.0)
    return xp.sum(probabilities * (offset**2), axis=1) + spread


def _masses_from(cdf: Any, atoms: Any) -> tuple[Any, Any]:
    """The mass in each bucket from the CDF at the bucket edges.

    The left limit of the CDF at every edge but the last, so that a point
    mass on an edge counts in the bucket above it.

    Args:
        cdf: The CDF at the edges, shape (n_rows, n_buckets + 1), a numpy
            array, overwritten, or a torch tensor.
        atoms: The point masses at every edge but the last, of ``cdf``'s
            kind and shape (n_rows, n_buckets), or None for none.

    Returns:
        A tuple ``(masses, outside)``: the non-negative masses, shape
        (n_rows, n_buckets), and the probability below the first edge plus
        that above the last, shape (n_rows,).
    """
    xp = array_api_compat.array_namespace(cdf)
    if atoms is not None:
        head = cdf[:, :-1]
        updated = _arrays.update(head, operator.sub, atoms)
        if updated is not head:
            cdf = xp.concat([updated, cdf[:, -1:]], axis=1)
        cdf = _unit(cdf)
    masses = _arrays.clip(cdf[:, 1:] - cdf[:, :-1], 0.0)
    return masses, cdf[:, 0] + (1.0 - cdf[:, -1])


def _invert_piecewise_cdf(
    edges: _typing.FloatArray,
    probabilities: _typing.FloatArray,
    levels: _typing.FloatArray,
    *,
    cumulative: _typing.FloatArray | None = None,
) -> _typing.FloatArray:
    """Inverts piecewise-linear CDF rows on shared or per-row edges.

    Args:
        edges: Non-decreasing edges, shape ``(n_buckets + 1,)`` (shared) or
            ``(n_rows, n_buckets + 1)`` (per row).
        probabilities: Non-negative bucket masses, shape
            ``(n_rows, n_buckets)``.
        levels: Cumulative probability levels per row, shape ``(n_rows, k)``.
        cumulative: Optional right-endpoint CDF values of shape
            ``(n_rows, n_buckets)``. When omitted, computed via
            ``np.cumsum(probabilities, axis=1)``.

    Returns:
        Inverted quantiles, shape ``(n_rows, k)``.
    """
    n_rows, n_buckets = probabilities.shape
    carries = probabilities > 0.0
    first = np.argmax(carries, axis=1)
    last = n_buckets - 1 - np.argmax(carries[:, ::-1], axis=1)
    cum = (
        np.cumsum(probabilities, axis=1)
        if cumulative is None
        else cumulative.copy()
    )
    # Exactly one from the last bucket with mass on, so that a level near
    # one is not pushed past a sum rounded to just below it.
    cum[np.arange(n_buckets)[None, :] >= last[:, None]] = 1.0
    widths = np.diff(edges, axis=-1)
    shared = edges.ndim == 1
    out = np.empty(levels.shape, dtype=np.float64)
    for row in range(n_rows):
        row_edges = edges if shared else edges[row]
        row_widths = widths if shared else widths[row]
        row_levels = levels[row]
        bucket = np.clip(
            np.searchsorted(cum[row], row_levels, side="left"),
            0,
            n_buckets - 1,
        )
        mass = probabilities[row, bucket]
        below = cum[row, bucket] - mass
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = np.where(mass > 0.0, (row_levels - below) / mass, 0.0)
        value = (
            row_edges[bucket] + np.clip(fraction, 0.0, 1.0) * row_widths[bucket]
        )
        # The end levels are the ends of the support exactly, never an edge
        # of an empty bucket beyond it.
        value = np.where(row_levels <= 0.0, row_edges[first[row]], value)
        out[row] = np.where(row_levels >= 1.0, row_edges[last[row] + 1], value)
    return out


@dataclasses.dataclass(frozen=True)
class _HistMemberSpec:
    """Precomputed index maps from one histogram member to the union grid."""

    weight: float
    component: HistogramDistribution
    widths: _typing.FloatArray
    pos: _typing.BoolArray
    density_in: _typing.BoolArray
    density_idx: _typing.IntArray
    cdf_idx: _typing.IntArray
    cdf_frac: _typing.FloatArray
    cdf_below: _typing.BoolArray
    cdf_above: _typing.BoolArray


@dataclasses.dataclass(frozen=True)
class _HistUnion:
    """Shared union edges and per-member maps for active histogram members."""

    bins: _typing.FloatArray
    pos: _typing.BoolArray
    specs: tuple[_HistMemberSpec, ...]


def _build_hist_union(
    hist_active: list[tuple[float, HistogramDistribution]],
) -> _HistUnion | None:
    """Builds the shared union grid and member lookup maps for histograms."""
    if not hist_active:
        return None
    all_edges = np.unique(np.concatenate([c.bins for _, c in hist_active]))
    all_atoms = np.unique(
        np.concatenate(
            [c.bins[:-1][np.diff(c.bins) == 0] for _, c in hist_active]
        )
    )
    hist_bins = (
        np.sort(np.concatenate([all_edges, all_atoms]))
        if all_atoms.size
        else all_edges
    )
    hist_pos = np.diff(hist_bins) > 0
    is_atom_left = np.zeros(hist_bins.size, dtype=bool)
    is_atom_left[:-1] = ~hist_pos
    specs: list[_HistMemberSpec] = []
    for weight, comp in hist_active:
        c_widths = comp.widths
        c_pos = c_widths > 0
        c_idx = np.searchsorted(comp.bins, hist_bins[:-1], side="right") - 1
        density_in = (c_idx >= 0) & (c_idx < c_widths.size)
        density_idx = np.clip(c_idx, 0, c_widths.size - 1)
        idx_l, frac_l = _locate(comp.bins, hist_bins, side="left")
        idx_r, frac_r = _locate(comp.bins, hist_bins, side="right")
        cdf_idx = np.where(is_atom_left, idx_l, idx_r)
        cdf_frac = np.where(is_atom_left, frac_l, frac_r)
        cdf_below = np.where(
            is_atom_left, hist_bins <= comp.bins[0], hist_bins < comp.bins[0]
        )
        cdf_above = np.where(
            is_atom_left, hist_bins > comp.bins[-1], hist_bins >= comp.bins[-1]
        )
        specs.append(
            _HistMemberSpec(
                weight=weight,
                component=comp,
                widths=c_widths,
                pos=c_pos,
                density_in=density_in,
                density_idx=density_idx,
                cdf_idx=cdf_idx,
                cdf_frac=cdf_frac,
                cdf_below=cdf_below,
                cdf_above=cdf_above,
            )
        )
    return _HistUnion(bins=hist_bins, pos=hist_pos, specs=tuple(specs))


def _hist_union_cdf(
    union: _HistUnion, start: int, stop: int
) -> _typing.FloatArray:
    """Weighted sum of active histogram CDFs on ``union.bins`` for a block."""
    n_block = stop - start
    total = np.zeros((n_block, union.bins.size), dtype=np.float64)
    zeros = np.zeros((n_block, 1), dtype=np.float64)
    for spec in union.specs:
        probs = _probabilities(spec.component.masses[start:stop], spec.widths)
        n_b = probs.shape[1]
        carries = probs > 0.0
        last = n_b - 1 - np.argmax(carries[:, ::-1], axis=1)
        c_hi = np.cumsum(probs, axis=1)
        c_hi[np.arange(n_b)[None, :] >= last[:, None]] = 1.0
        c_lo = np.concatenate([zeros, c_hi[:, :-1]], axis=1)
        comp_cdf = np.where(
            spec.cdf_frac[None, :] == 1.0,
            c_hi[:, spec.cdf_idx],
            c_lo[:, spec.cdf_idx]
            + spec.cdf_frac[None, :] * probs[:, spec.cdf_idx],
        )
        comp_cdf[:, spec.cdf_below] = 0.0
        comp_cdf[:, spec.cdf_above] = 1.0
        total += spec.weight * comp_cdf
    return total


def _sliver_threshold(edges: _typing.FloatArray) -> _typing.FloatArray:
    """Width threshold below which a union interval counts as rounding jitter.

    Works on both 1-D shared edges ``(n_edges,)`` and 2-D per-row edges
    ``(n_rows, n_edges)``. Using half the support span alongside ``|lo|`` and
    ``|hi|`` catches rounding jitter near zero without overflowing at extreme
    scales, and ``np.spacing`` handles subnormals without underflowing to zero.
    """
    lo = edges[..., :-1]
    hi = edges[..., 1:]
    half_span = 0.5 * edges[..., -1:] - 0.5 * edges[..., :1]
    scale = np.maximum(np.maximum(np.abs(lo), np.abs(hi)), half_span)
    return _MODE_SLIVER_ULPS * np.spacing(scale)


def _width_scale(half_span: Any) -> Any:
    """Exact power-of-two factor keeping densities finite at extreme spans."""
    return np.where(
        (half_span > 0.0) & (half_span < 1e-200),
        2.0**512,
        np.where(half_span > 1e200, 2.0**-512, 1.0),
    )


def _hist_union_density_data(
    union: _HistUnion,
    start: int,
    stop: int,
    *,
    width_scale: float | _typing.FloatArray = 1.0,
    track_min_width: bool = False,
) -> tuple[_typing.FloatArray, _typing.FloatArray | None]:
    """Weighted sum of active histogram densities and optional min widths."""
    n_block = stop - start
    n_bins = max(union.bins.size - 1, 0)
    density = np.zeros((n_block, n_bins), dtype=np.float64)
    min_width = (
        np.full((n_block, n_bins), np.inf, dtype=np.float64)
        if track_min_width
        else None
    )
    for spec in union.specs:
        probs = _probabilities(spec.component.masses[start:stop], spec.widths)
        safe_w = np.where(spec.pos, spec.widths, 1.0)
        c_dens = np.where(
            spec.pos[None, :], probs / (safe_w[None, :] * width_scale), 0.0
        )
        valid = spec.density_in[None, :] & union.pos[None, :]
        density += spec.weight * np.where(
            valid, c_dens[:, spec.density_idx], 0.0
        )
        if min_width is not None:
            has_own_mass = (
                valid
                & spec.pos[spec.density_idx][None, :]
                & (probs[:, spec.density_idx] > 0.0)
            )
            own_w = spec.widths[spec.density_idx][None, :]
            np.minimum(
                min_width,
                np.where(has_own_mass, own_w, np.inf),
                out=min_width,
            )
    return density, min_width


def _hist_union_density(
    union: _HistUnion, start: int, stop: int
) -> _typing.FloatArray:
    """Weighted sum of active histogram densities on ``union.bins``."""
    density, _ = _hist_union_density_data(union, start, stop)
    return density


def _select_mixture_mode(
    mix: MixtureDistribution,
    rows: slice,
    edges: _typing.FloatArray,
    mix_density: _typing.FloatArray,
    min_bucket_width: _typing.FloatArray,
) -> _typing.FloatArray:
    """Picks each row's mixture mode from union intervals and active densities.

    Skips rounding slivers unless an active component has its own positive-mass
    bucket at most ``_MODE_SLIVER_ULPS`` ULPs wide covering the interval, and
    returns the center of the first eligible interval within ``_MODE_TIE_RTOL``
    of the row's peak density. Rows with no positive eligible density fall back
    to the first heaviest point mass.
    """
    widths = np.diff(edges, axis=-1)
    tol = _sliver_threshold(edges)
    eligible = (widths > 0.0) & ((widths > tol) | (min_bucket_width <= tol))
    eff_density = np.where(eligible, mix_density, -np.inf)
    peak = np.max(eff_density, axis=1)
    has_density = peak > 0.0
    threshold = np.where(has_density, peak * (1.0 - _MODE_TIE_RTOL), np.inf)
    best = np.argmax(eff_density >= threshold[:, None], axis=1)
    if edges.ndim == 1:
        lo = edges[best]
        hi = edges[best + 1]
    else:
        row_idx = np.arange(edges.shape[0])
        lo = edges[row_idx, best]
        hi = edges[row_idx, best + 1]
    summed = lo + hi
    mid = np.where(np.isfinite(summed), 0.5 * summed, 0.5 * lo + 0.5 * hi)
    start = rows.start or 0
    for local_i in np.flatnonzero(~has_density):
        row_edges = edges if edges.ndim == 1 else edges[local_i]
        unique_knots = np.unique(row_edges)
        atom_mass = mix[start + int(local_i) : start + int(local_i) + 1].pmf(
            unique_knots
        )[0]
        if atom_mass.size:
            max_mass = float(np.max(atom_mass))
            if max_mass > 0.0:
                atom_idx = int(
                    np.argmax(atom_mass >= max_mass * (1.0 - _MODE_TIE_RTOL))
                )
                mid[local_i] = unique_knots[atom_idx]
    return mid


def _mixed_block_cdf(
    edges: _typing.FloatArray,
    hist_union: _HistUnion | None,
    hist_cdf: _typing.FloatArray | None,
    quant_groups: list[tuple[float, _typing.FloatArray, _typing.FloatArray]],
) -> _typing.FloatArray:
    """Weighted sum of component CDFs at per-row sorted ``edges``."""
    n_block = edges.shape[0]
    h_has_atoms = hist_union is not None and not hist_union.pos.all()
    any_atoms = h_has_atoms or any(
        bool((qk[:, 1:] == qk[:, :-1]).any()) for _, _, qk in quant_groups
    )
    h_bins = hist_union.bins if hist_union is not None else None
    neg_h_bins = -h_bins[::-1] if (h_bins is not None and any_atoms) else None
    lv_revs = [lv[::-1] for _, lv, _ in quant_groups] if any_atoms else []
    cdf = np.empty(edges.shape, dtype=np.float64)
    for row in range(n_block):
        er = edges[row]
        span = float(er[-1] - er[0])
        if 0.0 < span < 1e-200:
            factor = 2.0**512
        elif not np.isfinite(span):
            factor = 0.25
        else:
            factor = 1.0
        er_s = er if factor == 1.0 else er * factor
        if h_bins is not None and hist_cdf is not None:
            h_bins_s = h_bins if factor == 1.0 else h_bins * factor
            cr = np.interp(er_s, h_bins_s, hist_cdf[row])
        else:
            cr = np.zeros(er.size, dtype=np.float64)
        for weight, lv, qk in quant_groups:
            qk_r = qk[row] if factor == 1.0 else qk[row] * factor
            cr += weight * np.interp(er_s, qk_r, lv)
        if any_atoms:
            rep = er[:-1] == er[1:]
            if rep.any():
                left_idx = np.flatnonzero(
                    rep & np.concatenate([[True], ~rep[:-1]])
                )
                neg_ax = -er_s[left_idx][::-1]
                if neg_h_bins is not None and hist_cdf is not None:
                    neg_hb_s = (
                        neg_h_bins if factor == 1.0 else neg_h_bins * factor
                    )
                    lval = np.interp(neg_ax, neg_hb_s, hist_cdf[row, ::-1])
                else:
                    lval = np.zeros(neg_ax.size, dtype=np.float64)
                for (weight, _, qk), lv_rev in zip(
                    quant_groups, lv_revs, strict=True
                ):
                    qk_r = qk[row] if factor == 1.0 else qk[row] * factor
                    lval += weight * np.interp(neg_ax, -qk_r[::-1], lv_rev)
                cr[left_idx] = lval[::-1]
        cdf[row] = cr
    cdf = _unit(cdf)
    np.maximum.accumulate(cdf, axis=1, out=cdf)
    return cdf


def _mixed_block_size(
    hist_size: int,
    quant_active: list[tuple[float, QuantileDistribution]],
) -> int:
    """Block row count keeping mixed-block working arrays bounded."""
    knots_per_row = hist_size + sum(
        comp.quants.size
        + int(comp.quants[0] > 0.0)
        + int(comp.quants[-1] < 1.0)
        for _, comp in quant_active
    )
    return max(1, _MIXTURE_BLOCK_BYTES // (64 * max(knots_per_row, 1)))


class _Base:
    """Methods every distribution derives from its own ``cdf`` and ``ppf``."""

    ancil: dict[str, Any] | None

    def __len__(self) -> int:
        return self.npdf

    @property
    def npdf(self) -> int:
        """The number of rows (objects), as qp calls it."""
        raise NotImplementedError

    def cdf(self, values: npt.ArrayLike) -> _typing.FloatArray:
        """The CDF at ``values``, shape (n_rows, len(values))."""
        raise NotImplementedError

    def _ppf_rows(self, levels: _typing.FloatArray) -> _typing.FloatArray:
        """Per-row inverse CDF at per-row levels, shape (n_rows, k)."""
        raise NotImplementedError

    def _cdf_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        """Each row's CDF at its own value, shape (n_rows,)."""
        raise NotImplementedError

    def _crps_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        """Each row's exact CRPS at its own value, shape (n_rows,)."""
        raise NotImplementedError

    def _atoms(self, values: _typing.FloatArray) -> _typing.FloatArray | None:
        """Each row's point mass at ``values``, shape (n_rows, len(values)).

        None when the distribution has no point mass at all, so that callers
        skip the correction.
        """
        raise NotImplementedError

    def _pdf_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        """Each row's density at its own value, shape (n_rows,)."""
        raise NotImplementedError

    def _atom_at_truth(self, values: _typing.FloatArray) -> _typing.BoolArray:
        """Whether each row places positive point mass at ``values[i]``."""
        raise NotImplementedError

    def _has_atom(self) -> _typing.BoolArray:
        """Whether each row has a positive point mass anywhere."""
        raise NotImplementedError

    def _integral_sq(self) -> _typing.FloatArray:
        """Exact ``integral p_i(x)^2 dx`` over each row's continuous pieces."""
        raise NotImplementedError

    def _cdf_left(self, values: _typing.FloatArray) -> _typing.FloatArray:
        """Each row's left-limit CDF ``F(y-)`` at ``values``."""
        cdf = self.cdf(values)
        atoms = self._atoms(values)
        return cdf if atoms is None else _unit(cdf - atoms)

    def _cdf_left_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        """Each row's left-limit CDF ``F_i(y_i-)``, shape (n_rows,)."""
        raise NotImplementedError

    def _pmf_rows(
        self, values: _typing.FloatArray
    ) -> _typing.FloatArray | None:
        """Each row's point mass at ``values[i]``, or None if atom-free."""
        raise NotImplementedError

    def _support(self) -> tuple[_typing.FloatArray, _typing.FloatArray]:
        """Each row's ``(low, high)`` support bounds, each shape (n_rows,)."""
        raise NotImplementedError

    def pmf(self, values: npt.ArrayLike) -> _typing.FloatArray:
        """The point mass (atom) at ``values``, shape (n_rows, len(values)).

        Returns ``0`` everywhere a row has no point mass (zero-width bucket or
        tied quantiles). Continuous density remains in :meth:`pdf`, which leaves
        point masses out and returns the density of the continuous interval at
        or immediately to the right of the value.

        Args:
            values: Scalar or 1-D values to query, shape (k,).

        Returns:
            Point masses in [0, 1], shape (n_rows, k), float64.
        """
        y = np.atleast_1d(np.asarray(values, dtype=np.float64))
        atoms = self._atoms(y)
        if atoms is None:
            return np.zeros((self.npdf, y.size), dtype=np.float64)
        return atoms

    def pit(
        self,
        values: npt.ArrayLike,
        random_state: int | np.random.Generator | None = 0,
    ) -> _typing.FloatArray:
        """The probability integral transform of each row at its own value.

        Row ``i`` gives ``F_i(values[i])`` wherever row ``i`` has no point
        mass at ``values[i]``. At a point mass (atom), it draws uniformly
        inside ``[F_i(y_i-), F_i(y_i)]`` using ``random_state``, matching
        :meth:`CategoricalDistribution.pit`, so calibrated laws with atoms
        yield uniform PIT values. One vector of uniforms is drawn for all
        rows so chunked callers sharing a ``Generator`` stay invariant. Avoid
        passing ``dist.rvs(1, random_state=seed)[:, 0]`` back with the same
        ``seed``, which reuses the same uniform draws.

        Args:
            values: One value per row, e.g. the true targets, shape
                (n_rows,); infinite values give 0 or 1.
            random_state: Seed or NumPy Generator for draws at atoms.

        Returns:
            The cumulative probabilities, within [0, 1], shape (n_rows,).
        """
        y = _as_row_values(values, self.npdf)
        right = self._cdf_rows(y)
        draws = np.random.default_rng(random_state).uniform(size=self.npdf)
        mass = self._pmf_rows(y)
        if mass is None:
            return right
        has_atom = mass > 0.0
        if not has_atom.any():
            return right
        left = self._cdf_left_rows(y)
        step = np.maximum(right - left, 0.0)
        randomized = _unit(left + draws * step)
        return np.where(has_atom, randomized, right)

    def crps(self, values: npt.ArrayLike) -> _typing.FloatArray:
        """The exact continuous ranked probability score of each row.

        Row ``i`` gives ``integral (F_i(x) - 1{x >= values[i]})^2 dx`` over
        the real line, computed directly on the native piecewise-linear CDF
        (including point masses from repeated edges or tied quantiles) without
        a grid. Units match the target.

        Cost is ``O(n_rows * n_knots)`` time. :class:`HistogramDistribution`
        and :class:`MixtureDistribution` evaluate rows in fixed-size blocks so
        working memory stays bounded independently of ``n_rows``, whereas
        :class:`QuantileDistribution` evaluates all rows at its per-row knots.

        Args:
            values: One value per row, e.g. the true targets, shape
                (n_rows,); infinite values give ``+inf``.

        Returns:
            Non-negative CRPS values, shape (n_rows,), float64.

        Raises:
            ValueError: If ``values`` does not have shape (n_rows,) or
                contains NaN.
        """
        return self._crps_rows(_as_row_values(values, self.npdf))

    def sf(self, values: npt.ArrayLike) -> _typing.FloatArray:
        """The survival function 1 - CDF, shape (n_rows, len(values))."""
        return 1.0 - self.cdf(values)

    def ppf(self, levels: npt.ArrayLike) -> _typing.FloatArray:
        """The inverse CDF (quantile function), exact.

        Args:
            levels: Cumulative probabilities within [0, 1], a scalar or shape
                (k,).

        Returns:
            The values at those levels, shape (n_rows, k).

        Raises:
            ValueError: If ``levels`` is not a scalar or 1-D array within
                [0, 1].
        """
        levels = _inputs.check_levels(levels, name="levels")
        return self._ppf_rows(np.broadcast_to(levels, (self.npdf, levels.size)))

    def quantiles(self, levels: npt.ArrayLike) -> _typing.FloatArray:
        """Alias of :meth:`ppf`."""
        return self.ppf(levels)

    def median(self) -> _typing.FloatArray:
        """The median of each row, shape (n_rows,)."""
        return self.ppf([0.5])[:, 0]

    def interval(self, confidence: float) -> _typing.FloatArray:
        """The central interval holding ``confidence`` of the probability.

        Args:
            confidence: A probability in (0, 1), e.g. 0.68.

        Returns:
            The lower and upper values, shape (n_rows, 2).
        """
        _inputs.check_coverage(confidence, name="confidence")
        tail = 0.5 * (1.0 - confidence)
        return self.ppf([tail, 1.0 - tail])

    def std(self) -> _typing.FloatArray:
        """The standard deviation of each row, shape (n_rows,)."""
        return np.sqrt(np.maximum(self.var(), 0.0))

    def var(self) -> _typing.FloatArray:
        """The variance of each row, shape (n_rows,)."""
        raise NotImplementedError

    def rvs(
        self, size: int, random_state: int | np.random.Generator | None = None
    ) -> _typing.FloatArray:
        """Draws values from each row by inverse-transform sampling.

        Args:
            size: Draws per row.
            random_state: A seed or a NumPy Generator.

        Returns:
            The draws, shape (n_rows, size).
        """
        rng = np.random.default_rng(random_state)
        return self._ppf_rows(rng.uniform(size=(self.npdf, size)))

    def histogramize(self, bins: npt.ArrayLike) -> HistogramDistribution:
        """The masses this distribution puts in ``bins``, exactly.

        A zero-width bucket ``[x, x]`` holds the point mass at ``x`` (with any
        repeated ``[x, x]`` receiving none), and positive-width buckets
        adjacent to it hold only continuous mass. Otherwise each bucket holds
        ``bins[i] <= y < bins[i + 1]``, and the last also its upper edge, as
        :meth:`lazy.grid.Grid.bin_index` assigns values; a point mass on an
        edge goes to the bucket above it (or the last bucket at the upper
        edge). Probability outside ``bins`` is dropped and each row
        renormalized.

        Args:
            bins: The bucket edges, shape (n_buckets + 1,), non-decreasing.

        Returns:
            The distribution's masses in those buckets, with its ``ancil``.
        """
        target = _validate_bins(bins)
        masses, _ = self._masses(target)
        return HistogramDistribution(target, masses, self.ancil)

    def _masses(
        self, edges: _typing.FloatArray
    ) -> tuple[_typing.FloatArray, _typing.FloatArray]:
        """The mass in each bucket of ``edges``, as :meth:`histogramize`'s.

        The CDF at the last edge and after each zero-width bucket, and its left
        limit at every other edge, so that a zero-width bucket receives only the
        point mass at its location and remaining edge point masses count in the
        positive-width bucket above (or the last bucket at ``edges[-1]``).

        Args:
            edges: Non-decreasing bucket edges, shape (n_buckets + 1,).

        Returns:
            A tuple ``(masses, outside)``: the non-negative masses, shape
            (n_rows, n_buckets), and the probability below ``edges[0]``
            plus that above ``edges[-1]``, shape (n_rows,).
        """
        widths = np.diff(edges)
        zero = widths == 0
        has_zero_edges = bool(zero.any())
        atoms = self._atoms(edges[:-1])
        if atoms is None:
            masses, outside = _masses_from(self.cdf(edges), None)
            if has_zero_edges:
                masses[:, zero] = 0.0
            return masses, outside
        # Evaluate left limits F(x-) directly at leading/single edges and F(x)
        # after zero-width bins and at the last edge to avoid F - atom
        # cancellation on discrete gaps.
        left_limit = np.concatenate([[True], widths[:-1] > 0, [False]])
        cdf = np.empty((self.npdf, edges.size))
        if left_limit.any():
            cdf[:, left_limit] = self._cdf_left(edges[left_limit])
        if (~left_limit).any():
            cdf[:, ~left_limit] = self.cdf(edges[~left_limit])
        masses = _arrays.clip(cdf[:, 1:] - cdf[:, :-1], 0.0)
        if has_zero_edges:
            masses[:, zero] = 0.0
            first_zero = zero & left_limit[:-1]
            masses[:, first_zero] = atoms[:, first_zero]
        return masses, cdf[:, 0] + (1.0 - cdf[:, -1])

    def _bin_densities(self, grid: grid_lib.Grid) -> _typing.FloatArray:
        """The mass in each bin of ``grid`` over its width, unnormalized."""
        raise NotImplementedError

    def _bin_densities_and_outside(
        self, grid: grid_lib.Grid
    ) -> tuple[_typing.FloatArray, _typing.FloatArray]:
        """:meth:`_bin_densities`, and each row's probability outside ``grid``.

        Both come from one evaluation of the CDF at the grid's edges
        (:meth:`_masses`), so the probability outside costs no second one.

        Args:
            grid: The grid to put the densities on.

        Returns:
            A tuple ``(density, outside)``: the unnormalized densities, shape
            (n_rows, grid.n_bins), and the probability below ``grid.y_min``
            plus that above ``grid.y_max``, shape (n_rows,).
        """
        masses, outside = self._masses(grid.edges)
        return _arrays.update(masses, operator.truediv, grid.widths), outside


@dataclasses.dataclass(frozen=True, eq=False)
class HistogramDistribution(_Base):
    """Probability masses in buckets shared by all rows, uniform within each.

    This is a bar distribution (TabPFN, LimiX) or a histogram over bins
    (TabFM). Buckets may be of any widths. The mass of a zero-width bucket
    is a point mass at its edge: the CDF steps there, and the quantiles, the
    moments and :meth:`on_grid` (in the bin above the edge) include it, while
    :meth:`pdf`, :meth:`mode` (when positive-width buckets carry mass) and
    :meth:`to_qp` (which merges zero-width buckets away) do not, since it has
    no density.

    Attributes:
        bins: Bucket edges, shape (n_buckets + 1,), non-decreasing, finite.
        masses: Non-negative weight in each bucket, shape (n_rows,
            n_buckets), stored as given; every method treats each row as
            renormalized to sum to one (an empty row as a uniform density
            over the buckets). :attr:`probabilities` gives the renormalized
            masses.
        ancil: Optional per-row metadata, each value of length n_rows.
    """

    bins: _typing.FloatArray
    masses: _typing.FloatArray
    ancil: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        bins = _validate_bins(self.bins)
        masses = np.atleast_2d(np.asarray(self.masses, dtype=np.float64))
        if masses.shape[1] != bins.size - 1:
            raise ValueError(
                f"masses have {masses.shape[1]} buckets for {bins.size} edges"
            )
        if np.any(masses < 0) or not np.isfinite(masses).all():
            raise ValueError("masses must be finite and non-negative")
        object.__setattr__(self, "bins", _freeze(bins))
        object.__setattr__(self, "masses", _freeze(masses))
        object.__setattr__(
            self, "ancil", _check_ancil(self.ancil, masses.shape[0])
        )

    @property
    def npdf(self) -> int:
        """The number of rows (objects)."""
        return int(self.masses.shape[0])

    @property
    def widths(self) -> _typing.FloatArray:
        """The bucket widths, shape (n_buckets,)."""
        return np.diff(self.bins)

    @property
    def probabilities(self) -> _typing.FloatArray:
        """The masses renormalized to sum to one per row, (n_rows, n_buckets).

        An empty row is a uniform density over the buckets, as
        :func:`_probabilities` explains. Each access returns a new array,
        which the caller may modify.
        """
        return _probabilities(self.masses, self.widths)

    def __getitem__(self, rows: Any) -> HistogramDistribution:
        return HistogramDistribution(
            self.bins,
            np.atleast_2d(self.masses[rows]),
            _slice_ancil(self.ancil, rows),
        )

    def on_grid(self, grid: grid_lib.Grid) -> _typing.FloatArray:
        """Densities on ``grid`` as ``predict_proba`` gives them.

        Each bin gets the exact mass the buckets put in it, as
        ``histogramize`` counts it, divided by its width (on the
        buckets' own edges, each bucket's own mass); the probability outside
        the grid is dropped and each row is normalized by the grid's
        convention (:meth:`lazy.grid.Grid.normalize`). For the masses before
        that normalization, use ``histogramize(grid.edges).masses``.

        Args:
            grid: The grid to put the densities on.

        Returns:
            Normalized densities, shape (n_rows, grid.n_bins).
        """
        return grid.normalize(self._bin_densities(grid))

    def _bin_densities(self, grid: grid_lib.Grid) -> _typing.FloatArray:
        """:func:`_histogram_bin_densities` of this distribution."""
        return _histogram_bin_densities(
            self.bins, self.probabilities, grid.edges
        )

    def pdf(self, values: npt.ArrayLike) -> _typing.FloatArray:
        """The density at ``values``, shape (n_rows, len(values)).

        The density inside a bucket is its mass over its width; zero outside
        the buckets and in zero-width buckets. The last edge belongs to the
        last bucket, as in ``np.histogram``.
        """
        y = np.atleast_1d(np.asarray(values, dtype=np.float64))
        widths = self.widths
        index = _closed_bucket(self.bins, y)
        inside = (index >= 0) & (index < widths.size)
        index = np.clip(index, 0, widths.size - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            density = np.where(
                widths[index] > 0,
                self.probabilities[:, index] / widths[index],
                0.0,
            )
        return np.where(inside, density, 0.0)

    def cdf(self, values: npt.ArrayLike) -> _typing.FloatArray:
        """The CDF at ``values``, shape (n_rows, len(values)); exact."""
        y = np.atleast_1d(np.asarray(values, dtype=np.float64))
        return _histogram_cdf(self.bins, self.probabilities, y)

    def _cdf_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        probabilities = self.probabilities
        index, fraction = _locate(self.bins, values)
        rows = np.arange(self.npdf)
        below = _mass_below(probabilities, rows, index)
        value = probabilities[rows, index]
        value *= fraction
        value += below
        value[values < self.bins[0]] = 0.0
        value[values >= self.bins[-1]] = 1.0
        return _unit(value)

    def _crps_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        # Cumulative masses keep both limits at each zero-width atom bucket;
        # self.cdf(self.bins) is right-continuous and loses the left limit.
        # Process rows in blocks so working memory stays bounded for wide grids.
        if self.npdf == 0:
            return np.empty(0, dtype=np.float64)
        size = max(1, _MIXTURE_BLOCK_BYTES // (8 * self.bins.size))
        out = np.empty(self.npdf, dtype=np.float64)
        for start in range(0, self.npdf, size):
            rows = slice(start, start + size)
            probabilities = _probabilities(self.masses[rows], self.widths)
            xp = array_api_compat.array_namespace(probabilities)
            cdf = _unit(
                xp.cumulative_sum(probabilities, axis=1, include_initial=True)
            )
            out[rows] = _arrays.crps_piecewise_linear(
                values[rows], self.bins, cdf
            )
        return out

    def _atoms(self, values: _typing.FloatArray) -> _typing.FloatArray | None:
        return _histogram_atoms(self.bins, self.probabilities, values)

    def _pdf_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        if self.npdf == 0:
            return np.zeros(0, dtype=np.float64)
        widths = self.widths
        index = _closed_bucket(self.bins, values)
        inside = (index >= 0) & (index < widths.size)
        clipped = np.clip(index, 0, widths.size - 1)
        size = max(1, _MIXTURE_BLOCK_BYTES // (8 * self.bins.size))
        out = np.zeros(self.npdf, dtype=np.float64)
        for start in range(0, self.npdf, size):
            stop = min(start + size, self.npdf)
            probs = _probabilities(self.masses[start:stop], widths)
            idx = clipped[start:stop]
            rows = np.arange(stop - start)
            with np.errstate(divide="ignore", invalid="ignore"):
                density = np.where(
                    widths[idx] > 0, probs[rows, idx] / widths[idx], 0.0
                )
            out[start:stop] = np.where(inside[start:stop], density, 0.0)
        return out

    def _atom_at_truth(self, values: _typing.FloatArray) -> _typing.BoolArray:
        if self.npdf == 0:
            return np.zeros(0, dtype=bool)
        zero = np.diff(self.bins) == 0
        if not zero.any():
            return np.zeros(self.npdf, dtype=bool)
        atom_locs = self.bins[:-1][zero]
        size = max(1, _MIXTURE_BLOCK_BYTES // (8 * max(int(zero.sum()), 1)))
        out = np.zeros(self.npdf, dtype=bool)
        for start in range(0, self.npdf, size):
            stop = min(start + size, self.npdf)
            positive = self.masses[start:stop][:, zero] > 0
            match = values[start:stop, None] == atom_locs[None, :]
            out[start:stop] = (match & positive).any(axis=1)
        return out

    def _has_atom(self) -> _typing.BoolArray:
        if self.npdf == 0:
            return np.zeros(0, dtype=bool)
        zero = np.diff(self.bins) == 0
        if not zero.any():
            return np.zeros(self.npdf, dtype=bool)
        size = max(1, _MIXTURE_BLOCK_BYTES // (8 * max(int(zero.sum()), 1)))
        out = np.zeros(self.npdf, dtype=bool)
        for start in range(0, self.npdf, size):
            stop = min(start + size, self.npdf)
            out[start:stop] = (self.masses[start:stop][:, zero] > 0).any(axis=1)
        return out

    def _integral_sq(self) -> _typing.FloatArray:
        if self.npdf == 0:
            return np.zeros(0, dtype=np.float64)
        widths = self.widths
        pos = widths > 0
        if not pos.any():
            return np.zeros(self.npdf, dtype=np.float64)
        pos_widths = widths[pos]
        size = max(1, _MIXTURE_BLOCK_BYTES // (8 * self.bins.size))
        out = np.empty(self.npdf, dtype=np.float64)
        for start in range(0, self.npdf, size):
            stop = min(start + size, self.npdf)
            probs = _probabilities(self.masses[start:stop], widths)
            out[start:stop] = (probs[:, pos] ** 2 / pos_widths).sum(axis=1)
        return out

    def _cdf_left(self, values: _typing.FloatArray) -> _typing.FloatArray:
        return _histogram_cdf(self.bins, self.probabilities, values, left=True)

    def _cdf_left_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        if self.npdf == 0:
            return np.zeros(0, dtype=np.float64)
        size = max(1, _MIXTURE_BLOCK_BYTES // (8 * self.bins.size))
        out = np.empty(self.npdf, dtype=np.float64)
        for start in range(0, self.npdf, size):
            stop = min(start + size, self.npdf)
            probs = _probabilities(self.masses[start:stop], self.widths)
            vals = values[start:stop]
            index, fraction = _locate(self.bins, vals, side="left")
            rows = np.arange(stop - start)
            below = _mass_below(probs, rows, index)
            part = probs[rows, index]
            part *= fraction
            part += below
            part[vals <= self.bins[0]] = 0.0
            part[vals > self.bins[-1]] = 1.0
            out[start:stop] = _unit(part)
        return out

    def _pmf_rows(
        self, values: _typing.FloatArray
    ) -> _typing.FloatArray | None:
        zero = np.diff(self.bins) == 0
        if not zero.any():
            return None
        if self.npdf == 0:
            return np.zeros(0, dtype=np.float64)
        atom_locs = self.bins[:-1][zero]
        size = max(1, _MIXTURE_BLOCK_BYTES // (8 * self.bins.size))
        out = np.zeros(self.npdf, dtype=np.float64)
        for start in range(0, self.npdf, size):
            stop = min(start + size, self.npdf)
            probs = _probabilities(self.masses[start:stop], self.widths)
            match = values[start:stop, None] == atom_locs[None, :]
            out[start:stop] = (probs[:, zero] * match).sum(axis=1)
        return out

    def _support(self) -> tuple[_typing.FloatArray, _typing.FloatArray]:
        probabilities = self.probabilities
        n_buckets = probabilities.shape[1]
        carries = probabilities > 0
        first = np.argmax(carries, axis=1)
        last = n_buckets - 1 - np.argmax(carries[:, ::-1], axis=1)
        return self.bins[first], self.bins[last + 1]

    def _ppf_rows(self, levels: _typing.FloatArray) -> _typing.FloatArray:
        return _invert_piecewise_cdf(self.bins, self.probabilities, levels)

    def mean(self) -> _typing.FloatArray:
        """The mean of each row, shape (n_rows,)."""
        return _histogram_mean(self.bins, self.probabilities)

    def var(self) -> _typing.FloatArray:
        """The variance of each row, shape (n_rows,); buckets are uniform.

        About each row's mean, not as E[x^2] - mean^2, which cancels when
        the values sit far from zero: a bucket centered ``d`` from the mean
        and ``w`` wide contributes ``d^2 + w^2 / 12``.
        """
        return _histogram_var(self.bins, self.probabilities)

    def mode(self) -> _typing.FloatArray:
        """The center of each row's densest bucket, shape (n_rows,).

        Zero-width buckets have no density and are skipped unless every
        positive-width bucket in the row has zero mass, in which case the
        heaviest zero-width bucket is returned.
        """
        probabilities = self.probabilities
        widths = self.widths
        with np.errstate(divide="ignore", invalid="ignore"):
            density = np.where(widths > 0, probabilities / widths, -np.inf)
        best = np.where(
            np.any(density > 0, axis=1),
            np.argmax(density, axis=1),
            np.argmax(probabilities, axis=1),
        )
        return 0.5 * (self.bins[best] + self.bins[best + 1])

    def to_qp(self) -> Any:
        """This distribution as a ``qp.Ensemble`` (``hist``); needs qp.

        Zero-width buckets are merged away into the positive-width bin above
        each edge (or the last bin at the upper edge), since qp requires
        strictly increasing bins.

        Raises:
            ImportError: If qp is not installed.
            ValueError: If every bucket has zero width.
        """
        qp = _import_qp()
        keep = np.concatenate([[True], np.diff(self.bins) > 0])
        bins = self.bins[keep]
        if bins.size < 2:
            raise ValueError(
                "to_qp requires at least one positive-width bucket; "
                "a pure point mass has no density"
            )
        cumulative = np.concatenate(
            [np.zeros((self.npdf, 1)), np.cumsum(self.probabilities, axis=1)],
            axis=1,
        )
        kept = cumulative[:, keep]
        if not keep[-1]:
            kept[:, -1] = cumulative[:, -1]
        pdfs = np.diff(kept, axis=1) / np.diff(bins)
        ensemble = qp.Ensemble(qp.hist, data={"bins": bins, "pdfs": pdfs})
        if self.ancil is not None:
            ensemble.set_ancil(dict(self.ancil))
        return ensemble


@dataclasses.dataclass(frozen=True, eq=False)
class QuantileDistribution(_Base):
    """Values at fixed cumulative levels, linear in between.

    The CDF passes through each (``locs[i, j]``, ``quants[j]``) and is linear
    between consecutive knots, so the density is constant there. Beyond the
    outermost levels, each tail is spread evenly over one quantile spacing:
    the ``quants[0]`` below over ``[l_1 - (l_2 - l_1), l_1]`` and the
    ``1 - quants[-1]`` above over ``[l_n, l_n + (l_n - l_{n-1})]``, where
    ``l_j`` are the row's values. The CDF is therefore piecewise linear
    through two more knots, at the levels 0 and 1, and has no point masses,
    which on a fine grid would be one-bin spikes that a mode or a peak
    picks. For levels evenly spaced from the spacing itself (TabICL's and
    Kumo Tabular's 0.001, ..., 0.999), these are the knots qp's ``quant``
    adds by extrapolating linearly to 0 and 1. Where the outermost values
    are tied, a tail is spread over the nearest non-zero spacing in the
    row instead; only a row whose values are all equal keeps its tails as
    point masses on that value.

    Attributes:
        quants: The cumulative levels, shape (n_levels,), strictly
            increasing inside [0, 1].
        locs: The value at each level, shape (n_rows, n_levels), made
            non-decreasing on construction (a value below the one before it
            is raised to it).
        ancil: Optional per-row metadata, each value of length n_rows.
    """

    quants: _typing.FloatArray
    locs: _typing.FloatArray
    ancil: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        quants = np.asarray(self.quants, dtype=np.float64)
        locs = np.atleast_2d(np.asarray(self.locs, dtype=np.float64))
        if quants.ndim != 1 or quants.size < 2:
            raise ValueError("quants must be a 1-D array of >= 2 levels")
        if np.any(np.diff(quants) <= 0) or quants[0] < 0 or quants[-1] > 1:
            raise ValueError("quants must increase strictly inside [0, 1]")
        if locs.shape[1] != quants.size:
            raise ValueError(
                f"locs have {locs.shape[1]} columns for {quants.size} levels"
            )
        if not np.isfinite(locs).all():
            raise ValueError("locs must be finite")
        object.__setattr__(self, "quants", _freeze(quants))
        object.__setattr__(
            self, "locs", _freeze(np.maximum.accumulate(locs, axis=1))
        )
        object.__setattr__(self, "ancil", _check_ancil(self.ancil, len(locs)))

    @property
    def npdf(self) -> int:
        """The number of rows (objects)."""
        return int(self.locs.shape[0])

    def __getitem__(self, rows: Any) -> QuantileDistribution:
        return QuantileDistribution(
            self.quants,
            np.atleast_2d(self.locs[rows]),
            _slice_ancil(self.ancil, rows),
        )

    @classmethod
    def average(
        cls,
        parts: Sequence[QuantileDistribution],
        weights: npt.ArrayLike | None = None,
    ) -> QuantileDistribution:
        """The weighted average of quantile functions at shared levels.

        This is how TabICL combines its own ensemble members, so bagged
        TabICL members are combined the same way.

        Args:
            parts: One distribution per member, at the same levels and with
                the same rows.
            weights: One finite, non-negative weight per part with a positive
                sum, normalized here; ``None`` for equal weights.

        Returns:
            The weighted average, with the first part's ``ancil``.
        """
        quants = parts[0].quants
        if any(not np.array_equal(p.quants, quants) for p in parts):
            raise ValueError("every part must share the same levels")
        weight = _arrays.normalized_weights(weights, len(parts))
        locs = np.tensordot(weight, np.stack([p.locs for p in parts]), axes=1)
        return cls(quants, locs, parts[0].ancil)

    @classmethod
    def trimmed_average(
        cls,
        parts: Sequence[QuantileDistribution],
        trim_fraction: float,
    ) -> QuantileDistribution:
        """The trimmed mean of quantile functions at shared levels.

        At every row and level, the parts' values are sorted, the lowest and
        the highest ``int(trim_fraction * len(parts))`` are dropped, and the
        rest are averaged. This is how Kumo Tabular combines its ensemble
        members, so that one member far from the rest moves the answer less.

        Args:
            parts: One distribution per member, at the same levels and with
                the same rows.
            trim_fraction: The fraction of parts dropped from each tail, in
                [0, 0.5); 0 is :meth:`average` with equal weights.

        Returns:
            The trimmed mean, with the first part's ``ancil``.

        Raises:
            ValueError: If the parts' levels differ or ``trim_fraction`` is
                outside [0, 0.5).

        Examples:
            >>> parts = [
            ...     QuantileDistribution([0.25, 0.75], [[value, value + 1]])
            ...     for value in (0.0, 1.0, 9.0)
            ... ]
            >>> QuantileDistribution.trimmed_average(parts, 0.34).locs
            array([[1., 2.]])
        """
        if not 0.0 <= trim_fraction < 0.5:
            raise ValueError(
                f"trim_fraction must be in [0, 0.5): {trim_fraction=}"
            )
        quants = parts[0].quants
        if any(not np.array_equal(p.quants, quants) for p in parts):
            raise ValueError("every part must share the same levels")
        locs = np.stack([p.locs for p in parts])
        cut = int(trim_fraction * len(parts))
        if cut > 0:
            locs = np.sort(locs, axis=0)[cut : len(parts) - cut]
        return cls(quants, locs.mean(axis=0), parts[0].ancil)

    def on_grid(self, grid: grid_lib.Grid) -> _typing.FloatArray:
        """Densities on ``grid`` as ``predict_proba`` gives them.

        The mass in each bin, as ``histogramize`` counts it, tails
        included, over the bin's width, with the probability outside the
        grid dropped and each row normalized by the grid's convention.

        Args:
            grid: The grid to put the densities on.

        Returns:
            Normalized densities, shape (n_rows, grid.n_bins).
        """
        return grid.normalize(self._bin_densities(grid))

    def _bin_densities(self, grid: grid_lib.Grid) -> _typing.FloatArray:
        """:func:`_quantile_bin_densities` of this distribution."""
        return _quantile_bin_densities(self.quants, self.locs, grid.edges)

    def _atoms(self, values: _typing.FloatArray) -> _typing.FloatArray | None:
        return _quantile_atoms(self.quants, self.locs, values)

    def cdf(self, values: npt.ArrayLike) -> _typing.FloatArray:
        """The CDF at ``values``, shape (n_rows, len(values)); exact."""
        y = np.atleast_1d(np.asarray(values, dtype=np.float64))
        return _quantile_cdf(
            self.quants, self.locs, np.broadcast_to(y, (self.npdf, y.size))
        )

    def _cdf_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        return _quantile_cdf(self.quants, self.locs, values[:, None])[:, 0]

    def _cdf_left_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        if self.npdf == 0:
            return np.zeros(0, dtype=np.float64)
        size = max(1, _MIXTURE_BLOCK_BYTES // (8 * max(self.locs.shape[1], 1)))
        out = np.empty(self.npdf, dtype=np.float64)
        for start in range(0, self.npdf, size):
            stop = min(start + size, self.npdf)
            levels, knots = _knots(self.quants, self.locs[start:stop])
            for offset in range(stop - start):
                row_knots = knots[offset]
                y_val = values[start + offset]
                if y_val <= row_knots[0]:
                    out[start + offset] = 0.0
                elif y_val > row_knots[-1]:
                    out[start + offset] = 1.0
                else:
                    idx = (
                        int(np.searchsorted(row_knots, y_val, side="left")) - 1
                    )
                    dx = row_knots[idx + 1] - row_knots[idx]
                    frac = (y_val - row_knots[idx]) / dx
                    out[start + offset] = float(
                        _unit(
                            levels[idx] + frac * (levels[idx + 1] - levels[idx])
                        )
                    )
        return out

    def _pmf_rows(
        self, values: _typing.FloatArray
    ) -> _typing.FloatArray | None:
        if self.npdf == 0:
            return None
        if not (self.locs[:, 1:] == self.locs[:, :-1]).any():
            return None
        size = max(1, _MIXTURE_BLOCK_BYTES // (8 * max(self.locs.shape[1], 1)))
        out = np.zeros(self.npdf, dtype=np.float64)
        found = False
        for start in range(0, self.npdf, size):
            stop = min(start + size, self.npdf)
            locs = self.locs[start:stop]
            if not (locs[:, 1:] == locs[:, :-1]).any():
                continue
            levels, knots = _knots(self.quants, locs)
            steps = np.diff(levels)
            tied = (np.diff(knots, axis=1) == 0) & (steps > 0)
            if not tied.any():
                continue
            found = True
            match = knots[:, :-1] == values[start:stop, None]
            out[start:stop] = ((tied & match) * steps[None, :]).sum(axis=1)
        return out if found else None

    def _support(self) -> tuple[_typing.FloatArray, _typing.FloatArray]:
        _, locs = _knots(self.quants, self.locs)
        return locs[:, 0], locs[:, -1]

    def _crps_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        if self.npdf == 0:
            return np.empty(0, dtype=np.float64)
        size = max(1, _MIXTURE_BLOCK_BYTES // (8 * max(self.locs.shape[1], 1)))
        out = np.empty(self.npdf, dtype=np.float64)
        for start in range(0, self.npdf, size):
            stop = min(start + size, self.npdf)
            levels, knots = _knots(self.quants, self.locs[start:stop])
            out[start:stop] = _arrays.crps_piecewise_linear(
                values[start:stop], knots, levels
            )
        return out

    def _pdf_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        if self.npdf == 0:
            return np.zeros(0, dtype=np.float64)
        size = max(1, _MIXTURE_BLOCK_BYTES // (8 * max(self.locs.shape[1], 1)))
        out = np.empty(self.npdf, dtype=np.float64)
        for start in range(0, self.npdf, size):
            stop = min(start + size, self.npdf)
            locs = self.locs[start:stop]
            mass, gap = _quantile_pieces(
                self.quants, locs, values[start:stop, None]
            )
            rows = np.arange(stop - start)
            width = np.diff(locs, axis=1)[rows, gap[:, 0]]
            with np.errstate(divide="ignore", invalid="ignore"):
                out[start:stop] = np.where(
                    (mass[:, 0] > 0) & (width > 0), mass[:, 0] / width, 0.0
                )
        return out

    def _atom_at_truth(self, values: _typing.FloatArray) -> _typing.BoolArray:
        if self.npdf == 0:
            return np.zeros(0, dtype=bool)
        size = max(1, _MIXTURE_BLOCK_BYTES // (8 * max(self.locs.shape[1], 1)))
        out = np.zeros(self.npdf, dtype=bool)
        for start in range(0, self.npdf, size):
            stop = min(start + size, self.npdf)
            locs = self.locs[start:stop]
            if not (locs[:, 1:] == locs[:, :-1]).any():
                continue
            levels, knots = _knots(self.quants, locs)
            tied = (np.diff(knots, axis=1) == 0) & (np.diff(levels) > 0)
            match = knots[:, :-1] == values[start:stop, None]
            out[start:stop] = (tied & match).any(axis=1)
        return out

    def _has_atom(self) -> _typing.BoolArray:
        if self.npdf == 0:
            return np.zeros(0, dtype=bool)
        size = max(1, _MIXTURE_BLOCK_BYTES // (8 * max(self.locs.shape[1], 1)))
        out = np.zeros(self.npdf, dtype=bool)
        for start in range(0, self.npdf, size):
            stop = min(start + size, self.npdf)
            locs = self.locs[start:stop]
            if not (locs[:, 1:] == locs[:, :-1]).any():
                continue
            levels, knots = _knots(self.quants, locs)
            tied = (np.diff(knots, axis=1) == 0) & (np.diff(levels) > 0)
            out[start:stop] = tied.any(axis=1)
        return out

    def _integral_sq(self) -> _typing.FloatArray:
        if self.npdf == 0:
            return np.zeros(0, dtype=np.float64)
        size = max(1, _MIXTURE_BLOCK_BYTES // (8 * max(self.locs.shape[1], 1)))
        out = np.empty(self.npdf, dtype=np.float64)
        for start in range(0, self.npdf, size):
            stop = min(start + size, self.npdf)
            levels, knots = _knots(self.quants, self.locs[start:stop])
            dx = np.diff(knots, axis=1)
            dm = np.diff(levels)
            pos = dx > 0
            safe_dx = np.where(pos, dx, 1.0)
            out[start:stop] = np.where(pos, (dm**2) / safe_dx, 0.0).sum(axis=1)
        return out

    def pdf(self, values: npt.ArrayLike) -> _typing.FloatArray:
        """The density at ``values``, shape (n_rows, len(values)).

        Constant between knots: in each tail, its probability over its
        width. Zero beyond the tails and on zero-width segments (a point
        mass has no density). The outermost values belong to the segments
        they end, and the ends of the tails to the tails.
        """
        y = np.atleast_1d(np.asarray(values, dtype=np.float64))
        mass, gap = _quantile_pieces(
            self.quants, self.locs, np.broadcast_to(y, (self.npdf, y.size))
        )
        width = np.take_along_axis(np.diff(self.locs, axis=1), gap, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((mass > 0) & (width > 0), mass / width, 0.0)

    def _ppf_rows(self, levels: _typing.FloatArray) -> _typing.FloatArray:
        knot_levels, locs = _knots(self.quants, self.locs)
        out = np.empty(levels.shape)
        for row in range(self.npdf):
            out[row] = np.interp(levels[row], knot_levels, locs[row])
        return out

    def mean(self) -> _typing.FloatArray:
        """The mean of each row, shape (n_rows,)."""
        return _quantile_mean(self.quants, self.locs)

    def var(self) -> _typing.FloatArray:
        """The variance of each row, shape (n_rows,).

        About each row's mean, not as E[x^2] - mean^2, which cancels when
        the values sit far from zero.
        """
        return _quantile_var(self.quants, self.locs)

    def mode(self) -> _typing.FloatArray:
        """The center of each row's densest segment, shape (n_rows,).

        A tail is the mode only where it is denser than every segment
        between the quantiles by more than rounding. With evenly spaced
        levels, a tail is as dense, to rounding, as the segment it borrows
        its width from, and the mode then stays between the quantiles.
        """
        rows = np.arange(self.npdf)
        width = np.diff(self.locs, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            density = np.where(width > 0, np.diff(self.quants) / width, -np.inf)
        best = np.argmax(density, axis=1)
        peak = density[rows, best]
        mode = 0.5 * (self.locs[rows, best] + self.locs[rows, best + 1])
        widths = np.stack(_tail_widths(self.quants, self.locs), axis=1)
        masses = np.array([self.quants[0], 1.0 - self.quants[-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            tails = np.where(widths > 0, masses / widths, -np.inf)
        centres = (
            self.locs[:, 0] - 0.5 * widths[:, 0],
            self.locs[:, -1] + 0.5 * widths[:, 1],
        )
        for side, centre in enumerate(centres):
            denser = tails[:, side] > peak * (1.0 + _MODE_RTOL)
            mode = np.where(denser, centre, mode)
            peak = np.where(denser, tails[:, side], peak)
        return mode

    def to_qp(self) -> Any:
        """This distribution as a ``qp.Ensemble`` (``quant``); needs qp.

        The ensemble gets the knots, the ends of the tails at the levels 0
        and 1 included, so that qp has no tails of its own to add. The two
        then agree exactly at the knots; between them qp interpolates its
        quantile function its own way, so its values there differ slightly
        from the piecewise-linear CDF used here. For an exact copy, export
        ``histogramize(bins).to_qp()``.

        Raises:
            ImportError: If qp is not installed.
        """
        qp = _import_qp()
        levels, locs = _knots(self.quants, self.locs)
        ensemble = qp.Ensemble(qp.quant, data={"quants": levels, "locs": locs})
        if self.ancil is not None:
            ensemble.set_ancil(dict(self.ancil))
        return ensemble


@dataclasses.dataclass(frozen=True, eq=False)
class MixtureDistribution(_Base):
    """A weighted mixture of continuous distributions.

    Components may be :class:`HistogramDistribution`,
    :class:`QuantileDistribution`, or nested :class:`MixtureDistribution`
    instances (flattened on construction with weights multiplied). Bagged
    ensemble members and TabFM's dithered hierarchies each put their masses
    in different buckets, which cannot be added bucket by bucket; the
    mixture keeps components apart, so its densities on any grid are the
    weighted average of the components' (what averaging on the output grid
    always meant), and its CDF is exact on the union of the components'
    knots. Operations that require shared edges across rows (``bins``,
    ``to_histogram()``, and ``to_qp()``) raise ``TypeError`` when any
    component is a :class:`QuantileDistribution`; use ``histogramize(bins)``
    with explicit edges instead. Evaluating ``ppf``, ``mode``, or ``crps``
    when any component is a :class:`QuantileDistribution` builds the sorted
    union of knots in memory-bounded blocks of rows, which is slower than the
    shared-edge histogram path on wide histograms.

    Attributes:
        components: The flattened continuous distributions, all with the
            same rows.
        weights: Their weights, shape (n_components,), summing to one.
        ancil: Optional per-row metadata, each value of length n_rows.
    """

    components: tuple[Distribution, ...]
    weights: _typing.FloatArray
    ancil: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        components = tuple(self.components)
        if not components:
            raise ValueError("a mixture needs at least one component")
        if any(
            not isinstance(
                c,
                (
                    HistogramDistribution,
                    QuantileDistribution,
                    MixtureDistribution,
                ),
            )
            for c in components
        ):
            raise TypeError(
                "mixture components must be HistogramDistribution, "
                "QuantileDistribution, or MixtureDistribution"
            )
        if len({c.npdf for c in components}) != 1:
            raise ValueError("every component must have the same rows")
        weights = _arrays.normalized_weights(self.weights, len(components))
        if any(isinstance(c, MixtureDistribution) for c in components):
            flat_components: list[Distribution] = []
            flat_weights: list[float] = []
            for comp, weight in zip(components, weights, strict=True):
                if isinstance(comp, MixtureDistribution):
                    flat_components.extend(comp.components)
                    flat_weights.extend((weight * comp.weights).tolist())
                else:
                    flat_components.append(comp)
                    flat_weights.append(float(weight))
            components = tuple(flat_components)
            weights = _arrays.normalized_weights(flat_weights, len(components))
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "weights", _freeze(weights))
        object.__setattr__(
            self, "ancil", _check_ancil(self.ancil, components[0].npdf)
        )

    @classmethod
    def equal(
        cls,
        components: Sequence[Distribution],
        ancil: Ancil | None = None,
    ) -> MixtureDistribution:
        """An equal-weight mixture of ``components``."""
        if not components:
            raise ValueError("a mixture needs at least one component")
        return cls(
            tuple(components),
            np.full(len(components), 1.0 / len(components)),
            None if ancil is None else dict(ancil),
        )

    @property
    def npdf(self) -> int:
        """The number of rows (objects)."""
        return self.components[0].npdf

    def _all_histograms(self) -> bool:
        """Whether every stored component is a HistogramDistribution."""
        return all(
            isinstance(c, HistogramDistribution) for c in self.components
        )

    def _require_shared_bins(
        self, operation: str
    ) -> tuple[HistogramDistribution, ...]:
        """Returns histogram components, or raises for per-row knots."""
        if not self._all_histograms():
            raise TypeError(
                f"{operation} requires components with shared bins, not"
                " per-row knots; call histogramize(bins) with explicit edges"
                " instead"
            )
        return cast(tuple[HistogramDistribution, ...], self.components)

    @property
    def bins(self) -> _typing.FloatArray:
        """The union of the components' edges, shape (n_edges,).

        Each atom location where any component has a zero-width bucket
        ``[x, x]`` is included twice so repeated identical atoms merge into a
        single zero-width bucket in the union.

        Raises:
            TypeError: If any component is a :class:`QuantileDistribution`
                (call ``histogramize(bins)`` with explicit edges instead).
        """
        components = self._require_shared_bins("bins")
        edges = np.unique(np.concatenate([c.bins for c in components]))
        atoms = np.unique(
            np.concatenate(
                [c.bins[:-1][np.diff(c.bins) == 0] for c in components]
            )
        )
        if atoms.size:
            return np.sort(np.concatenate([edges, atoms]))
        return edges

    def __getitem__(self, rows: Any) -> MixtureDistribution:
        return self._with_components(
            tuple(c[rows] for c in self.components),
            _slice_ancil(self.ancil, rows),
        )

    def _with_components(
        self,
        components: tuple[Distribution, ...],
        ancil: dict[str, Any] | None,
    ) -> MixtureDistribution:
        """A mixture of ``components`` with this one's weights, bit for bit.

        Normalizing weights that already sum to one can move them by an ulp
        (six weights of 1/6 sum to just under one), so they are not
        normalized again.
        """
        out = MixtureDistribution(components, self.weights, ancil)
        object.__setattr__(out, "weights", self.weights)
        return out

    def to_histogram(self) -> HistogramDistribution:
        """The mixture as one histogram on the union of edges; exact.

        The rows are built a block at a time, so the components' CDFs
        exist for one block at once. The result takes ``8 * n_rows *
        n_edges`` bytes, held twice while the constructor copies it.

        Raises:
            TypeError: If any component is a :class:`QuantileDistribution`
                (call ``histogramize(bins)`` with explicit edges instead).
        """
        self._require_shared_bins("to_histogram()")
        bins = self.bins
        masses = np.empty((self.npdf, bins.size - 1))
        for rows, block in self._histogram_blocks():
            masses[rows] = block.masses
        return HistogramDistribution(bins, masses, self.ancil)

    def _weighted(self, values: Iterable[_typing.FloatArray]) -> Any:
        """The weighted sum of one array per component, accumulated in turn.

        A generator of the arrays keeps only the running sum and one array.
        """
        return _arrays.weighted_sum(self.weights, values)

    def _histogram_blocks(
        self,
    ) -> Iterator[tuple[slice, HistogramDistribution]]:
        """The union histogram a block of rows at a time.

        Yields:
            Tuples (rows, histogram): the slice of rows a block covers, and
            those rows' histogram on the union of edges. No rows give one
            empty block.
        """
        bins = self.bins
        size = max(1, _MIXTURE_BLOCK_BYTES // (8 * bins.size))
        for start in range(0, max(self.npdf, 1), size):
            rows = slice(start, start + size)
            yield rows, self[rows].histogramize(bins)

    def _active_mixed_components(
        self,
    ) -> tuple[
        list[tuple[float, HistogramDistribution]],
        list[tuple[float, QuantileDistribution]],
    ]:
        """Active (positive-weight) histogram and quantile components."""
        hist_active: list[tuple[float, HistogramDistribution]] = []
        quant_active: list[tuple[float, QuantileDistribution]] = []
        for weight, comp in zip(self.weights, self.components, strict=True):
            if weight <= 0.0:
                continue
            if isinstance(comp, HistogramDistribution):
                hist_active.append((float(weight), comp))
            elif isinstance(comp, QuantileDistribution):
                quant_active.append((float(weight), comp))
        return hist_active, quant_active

    def _mixed_cdf_blocks(
        self,
    ) -> Iterator[tuple[slice, _typing.FloatArray, _typing.FloatArray]]:
        """Union knots and exact weighted component CDFs in row blocks.

        Evaluates each component group's own CDF at the sorted union knots so
        components contribute exact 0 or ``weight`` inside zero-density gaps
        rather than summing ``density * width``.
        """
        if self.npdf == 0:
            return
        hist_active, quant_active = self._active_mixed_components()
        hist_union = _build_hist_union(hist_active)
        hist_size = int(hist_union.bins.size) if hist_union is not None else 0
        block_size = _mixed_block_size(hist_size, quant_active)
        for start in range(0, self.npdf, block_size):
            stop = min(start + block_size, self.npdf)
            n_block = stop - start
            knot_blocks: list[_typing.FloatArray] = []
            if hist_union is not None:
                knot_blocks.append(
                    np.broadcast_to(hist_union.bins, (n_block, hist_size))
                )
            quant_groups: list[
                tuple[float, _typing.FloatArray, _typing.FloatArray]
            ] = []
            for weight, comp in quant_active:
                levels, q_knots = _knots(comp.quants, comp.locs[start:stop])
                knot_blocks.append(q_knots)
                quant_groups.append((weight, levels, q_knots))
            edges = np.concatenate(knot_blocks, axis=1)
            edges.sort(axis=1)
            hist_cdf = (
                _hist_union_cdf(hist_union, start, stop)
                if hist_union is not None
                else None
            )
            cdf = _mixed_block_cdf(edges, hist_union, hist_cdf, quant_groups)
            yield slice(start, stop), edges, cdf

    def _mixed_density_blocks_impl(
        self,
        *,
        track_min_width: bool,
    ) -> Iterator[
        tuple[
            slice,
            _typing.FloatArray,
            _typing.FloatArray,
            _typing.FloatArray | None,
        ]
    ]:
        """Union knots, continuous densities, and optional min bucket widths."""
        if self.npdf == 0:
            return
        hist_active, quant_active = self._active_mixed_components()
        hist_union = _build_hist_union(hist_active)
        hist_size = int(hist_union.bins.size) if hist_union is not None else 0
        block_size = _mixed_block_size(hist_size, quant_active)
        for start in range(0, self.npdf, block_size):
            stop = min(start + block_size, self.npdf)
            n_block = stop - start
            rows_idx = np.arange(n_block)[:, None]
            knot_blocks: list[_typing.FloatArray] = []
            row_min: _typing.FloatArray | None = None
            row_max: _typing.FloatArray | None = None
            if hist_union is not None:
                knot_blocks.append(
                    np.broadcast_to(hist_union.bins, (n_block, hist_size))
                )
                row_min = np.full(
                    (n_block, 1), float(hist_union.bins[0]), dtype=np.float64
                )
                row_max = np.full(
                    (n_block, 1), float(hist_union.bins[-1]), dtype=np.float64
                )
            quant_knots: list[
                tuple[float, _typing.FloatArray, _typing.FloatArray]
            ] = []
            for weight, comp in quant_active:
                levels, q_knots = _knots(comp.quants, comp.locs[start:stop])
                knot_blocks.append(q_knots)
                quant_knots.append((weight, levels, q_knots))
                if track_min_width:
                    q_lo = q_knots[:, :1]
                    q_hi = q_knots[:, -1:]
                    row_min = (
                        q_lo if row_min is None else np.minimum(row_min, q_lo)
                    )
                    row_max = (
                        q_hi if row_max is None else np.maximum(row_max, q_hi)
                    )
            row_scale: float | _typing.FloatArray = 1.0
            if track_min_width and row_min is not None and row_max is not None:
                half_span = 0.5 * row_max - 0.5 * row_min
                row_scale = _width_scale(half_span)
            hist_density: _typing.FloatArray | None = None
            hist_min_w: _typing.FloatArray | None = None
            if hist_union is not None:
                hist_density, hist_min_w = _hist_union_density_data(
                    hist_union,
                    start,
                    stop,
                    width_scale=row_scale,
                    track_min_width=track_min_width,
                )
            quant_densities: list[
                tuple[int, int, float, _typing.FloatArray, _typing.FloatArray]
            ] = []
            col = hist_size
            for weight, levels, q_knots in quant_knots:
                step = np.diff(levels)
                q_widths = np.diff(q_knots, axis=1)
                q_pos = q_widths > 0.0
                safe_qw = np.where(q_pos, q_widths, 1.0)
                q_dens = np.where(
                    q_pos, step[None, :] / (safe_qw * row_scale), 0.0
                )
                n_q = int(q_knots.shape[1])
                quant_densities.append(
                    (col, col + n_q, weight, q_dens, q_widths)
                )
                col += n_q
            raw_knots = np.concatenate(knot_blocks, axis=1)
            order = np.argsort(raw_knots, axis=1)
            edges = np.take_along_axis(raw_knots, order, axis=1)
            pos = np.diff(edges, axis=1) > 0.0
            n_bins = edges.shape[1] - 1
            mix_density = np.zeros((n_block, n_bins), dtype=np.float64)
            min_width = (
                np.full((n_block, n_bins), np.inf, dtype=np.float64)
                if track_min_width
                else None
            )
            order_head = order[:, :-1]
            if hist_density is not None:
                h_idx = (
                    np.cumsum(order_head < hist_size, axis=1, dtype=np.int32)
                    - 1
                )
                h_valid = pos & (h_idx >= 0) & (h_idx < hist_size - 1)
                h_clip = np.clip(h_idx, 0, max(hist_size - 2, 0))
                mix_density += np.where(
                    h_valid, hist_density[rows_idx, h_clip], 0.0
                )
                if min_width is not None and hist_min_w is not None:
                    np.minimum(
                        min_width,
                        np.where(h_valid, hist_min_w[rows_idx, h_clip], np.inf),
                        out=min_width,
                    )
            for col_start, col_end, weight, q_dens, q_widths in quant_densities:
                n_q = col_end - col_start
                q_idx = (
                    np.cumsum(
                        (order_head >= col_start) & (order_head < col_end),
                        axis=1,
                        dtype=np.int32,
                    )
                    - 1
                )
                q_valid = pos & (q_idx >= 0) & (q_idx < n_q - 1)
                q_clip = np.clip(q_idx, 0, max(n_q - 2, 0))
                mix_density += np.where(
                    q_valid, weight * q_dens[rows_idx, q_clip], 0.0
                )
                if min_width is not None:
                    q_w_at = q_widths[rows_idx, q_clip]
                    np.minimum(
                        min_width,
                        np.where(q_valid & (q_w_at > 0.0), q_w_at, np.inf),
                        out=min_width,
                    )
            yield slice(start, stop), edges, mix_density, min_width

    def _mixed_density_blocks(
        self,
    ) -> Iterator[tuple[slice, _typing.FloatArray, _typing.FloatArray]]:
        """Union knots and continuous densities in memory-bounded row blocks."""
        for rows, edges, mix_density, _ in self._mixed_density_blocks_impl(
            track_min_width=False
        ):
            yield rows, edges, mix_density

    def _mixed_mode_blocks(
        self,
    ) -> Iterator[
        tuple[
            slice,
            _typing.FloatArray,
            _typing.FloatArray,
            _typing.FloatArray,
        ]
    ]:
        """Union knots, scaled densities, and min bucket widths for ``mode``."""
        for (
            rows,
            edges,
            mix_density,
            min_width,
        ) in self._mixed_density_blocks_impl(track_min_width=True):
            assert min_width is not None
            yield rows, edges, mix_density, min_width

    def on_grid(self, grid: grid_lib.Grid) -> _typing.FloatArray:
        """Densities on ``grid`` as ``predict_proba`` gives them.

        The weighted average of the mass each component puts in each bin,
        over the bin's width, with the probability outside the grid dropped
        and each row then normalized by the grid's convention. Normalizing
        after averaging, not before, is the mixture itself restricted to the
        grid, even when its components put different mass outside it.

        Args:
            grid: The grid to put the densities on.

        Returns:
            Normalized densities, shape (n_rows, grid.n_bins).
        """
        return grid.normalize(self._bin_densities(grid))

    def _bin_densities(self, grid: grid_lib.Grid) -> _typing.FloatArray:
        """The components' bin densities, weighted and unnormalized."""
        return _arrays.weighted_total(
            self.weights,
            (c._bin_densities(grid) for c in self.components),  # noqa: SLF001 - same module.
        )

    def pdf(self, values: npt.ArrayLike) -> _typing.FloatArray:
        """The density at ``values``, shape (n_rows, len(values))."""
        return self._weighted(c.pdf(values) for c in self.components)

    def cdf(self, values: npt.ArrayLike) -> _typing.FloatArray:
        """The CDF at ``values``, shape (n_rows, len(values)); exact."""
        return _unit(self._weighted(c.cdf(values) for c in self.components))

    def _cdf_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        return _unit(
            self._weighted(
                c._cdf_rows(values)  # noqa: SLF001 - same module.
                for c in self.components
            )
        )

    def _crps_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        if self._all_histograms():
            return np.concatenate(
                [
                    block._crps_rows(values[rows])  # noqa: SLF001 - same module.
                    for rows, block in self._histogram_blocks()
                ]
            )
        out = np.empty(self.npdf, dtype=np.float64)
        for rows, edges, cdf in self._mixed_cdf_blocks():
            out[rows] = _arrays.crps_piecewise_linear(values[rows], edges, cdf)
        return out

    def _atoms(self, values: _typing.FloatArray) -> _typing.FloatArray | None:
        atoms = [c._atoms(values) for c in self.components]  # noqa: SLF001 - same module.
        if all(a is None for a in atoms):
            return None
        zero = np.zeros((self.npdf, values.size))
        return self._weighted(zero if a is None else a for a in atoms)

    def _pdf_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        return self._weighted(
            c._pdf_rows(values)  # noqa: SLF001 - same module.
            for c in self.components
        )

    def _atom_at_truth(self, values: _typing.FloatArray) -> _typing.BoolArray:
        present = np.zeros(self.npdf, dtype=bool)
        for weight, component in zip(
            self.weights, self.components, strict=True
        ):
            if weight > 0.0:
                present |= component._atom_at_truth(values)  # noqa: SLF001 - same module.
        return present

    def _has_atom(self) -> _typing.BoolArray:
        present = np.zeros(self.npdf, dtype=bool)
        for weight, component in zip(
            self.weights, self.components, strict=True
        ):
            if weight > 0.0:
                present |= component._has_atom()  # noqa: SLF001 - same module.
        return present

    def _integral_sq(self) -> _typing.FloatArray:
        if self.npdf == 0:
            return np.zeros(0, dtype=np.float64)
        if self._all_histograms():
            return np.concatenate(
                [
                    block._integral_sq()  # noqa: SLF001 - same module.
                    for _, block in self._histogram_blocks()
                ]
            )
        out = np.empty(self.npdf, dtype=np.float64)
        for rows, edges, mix_density in self._mixed_density_blocks():
            widths = np.diff(edges, axis=1)
            out[rows] = np.where(
                widths > 0, mix_density * (mix_density * widths), 0.0
            ).sum(axis=1)
        return out

    def _cdf_left(self, values: _typing.FloatArray) -> _typing.FloatArray:
        return _unit(
            self._weighted(
                c._cdf_left(values)  # noqa: SLF001 - same module.
                for c in self.components
            )
        )

    def _cdf_left_rows(self, values: _typing.FloatArray) -> _typing.FloatArray:
        return _unit(
            self._weighted(
                c._cdf_left_rows(values)  # noqa: SLF001 - same module.
                for c in self.components
            )
        )

    def _pmf_rows(
        self, values: _typing.FloatArray
    ) -> _typing.FloatArray | None:
        parts = [
            c._pmf_rows(values)  # noqa: SLF001 - same module.
            for c in self.components
        ]
        if all(part is None for part in parts):
            return None
        zero = np.zeros(self.npdf, dtype=np.float64)
        return self._weighted(zero if part is None else part for part in parts)

    def _support(self) -> tuple[_typing.FloatArray, _typing.FloatArray]:
        lows: list[_typing.FloatArray] = []
        highs: list[_typing.FloatArray] = []
        for weight, component in zip(
            self.weights, self.components, strict=True
        ):
            if weight > 0.0:
                low, high = component._support()  # noqa: SLF001 - same module.
                lows.append(low)
                highs.append(high)
        return np.minimum.reduce(lows), np.maximum.reduce(highs)

    def _ppf_rows(self, levels: _typing.FloatArray) -> _typing.FloatArray:
        # The union histogram is the same distribution, so its inverse is
        # this one's for interior levels; clamp endpoints to exact support so
        # weighted CDF sums rounding just below 1 cannot leak into empty bins.
        if self._all_histograms():
            out = np.concatenate(
                [
                    block._ppf_rows(levels[rows])  # noqa: SLF001 - same module.
                    for rows, block in self._histogram_blocks()
                ]
            )
        else:
            out = np.empty(levels.shape, dtype=np.float64)
            for rows, edges, cdf in self._mixed_cdf_blocks():
                probs = np.diff(cdf, axis=1)
                out[rows] = _invert_piecewise_cdf(
                    edges, probs, levels[rows], cumulative=cdf[:, 1:]
                )
        low, high = self._support()
        out = np.clip(out, low[:, None], high[:, None])
        out = np.where(levels <= 0.0, low[:, None], out)
        return np.where(levels >= 1.0, high[:, None], out)

    def mean(self) -> _typing.FloatArray:
        """The mean of each row, shape (n_rows,)."""
        return _arrays.weighted_total(
            self.weights, (c.mean() for c in self.components)
        )

    def var(self) -> _typing.FloatArray:
        """The variance of each row, shape (n_rows,).

        Each component's variance plus its mean's squared distance from the
        mixture's, which does not cancel when the values sit far from zero.
        """
        means = [c.mean() for c in self.components]
        mean = self._weighted(means)
        return self._weighted(
            c.var() + (m - mean) ** 2
            for c, m in zip(self.components, means, strict=True)
        )

    def mode(self) -> _typing.FloatArray:
        """The mode of each row, shape (n_rows,).

        Components of weight zero are ignored so their knots never split an
        interval on either the histogram-only or the mixed path. A mixture with
        one active (positive-weight) component returns that component's mode
        directly. With multiple active components, returns the center of the
        first union interval whose density lies within relative ``1e-12`` of
        the row's peak density, skipping union intervals at most 16 ULPs wide
        unless an active component has its own positive-mass bucket that narrow
        covering the interval. Rows with no positive eligible density fall back
        to the first heaviest point mass.
        """
        if self.npdf == 0:
            return np.empty(0, dtype=np.float64)
        hist_active, quant_active = self._active_mixed_components()
        if len(hist_active) + len(quant_active) == 1:
            sole = hist_active[0][1] if hist_active else quant_active[0][1]
            return sole.mode()
        out = np.empty(self.npdf, dtype=np.float64)
        if not quant_active:
            hist_union = _build_hist_union(hist_active)
            assert hist_union is not None
            half_span = 0.5 * float(hist_union.bins[-1]) - 0.5 * float(
                hist_union.bins[0]
            )
            width_scale = float(_width_scale(half_span))
            block_size = max(
                1, _MIXTURE_BLOCK_BYTES // (24 * max(hist_union.bins.size, 1))
            )
            for start in range(0, self.npdf, block_size):
                stop = min(start + block_size, self.npdf)
                rows = slice(start, stop)
                density, min_width = _hist_union_density_data(
                    hist_union,
                    start,
                    stop,
                    width_scale=width_scale,
                    track_min_width=True,
                )
                assert min_width is not None
                out[rows] = _select_mixture_mode(
                    self, rows, hist_union.bins, density, min_width
                )
            return out
        for rows, edges, mix_density, min_width in self._mixed_mode_blocks():
            out[rows] = _select_mixture_mode(
                self, rows, edges, mix_density, min_width
            )
        return out

    def to_qp(self) -> Any:
        """The mixture as a ``qp.Ensemble`` (``hist`` on the union edges).

        Raises:
            ImportError: If qp is not installed.
            TypeError: If any component is a :class:`QuantileDistribution`
                (call ``histogramize(bins)`` with explicit edges instead).
        """
        self._require_shared_bins("to_qp()")
        return self.to_histogram().to_qp()


def _categorical_pit(
    probabilities: _typing.FloatArray,
    codes: _typing.IntArray,
    random_state: int | np.random.Generator | None = 0,
) -> _typing.FloatArray:
    """Randomized PIT ``F(y-) + V p(y)`` for ordered class codes.

    Rows with negative codes (unseen labels under ``unseen="floor"``) receive
    ``NaN`` while still drawing one uniform per row to keep seed order fixed.
    """
    n = probabilities.shape[0]
    rows = np.arange(n)
    safe_codes = np.maximum(codes, 0)
    below = np.cumsum(probabilities, axis=1)[rows, safe_codes]
    mass = probabilities[rows, safe_codes]
    draws = np.random.default_rng(random_state).uniform(size=n)
    pit = _unit(below - mass + draws * mass)
    if (codes < 0).any():
        return np.where(codes >= 0, pit, np.nan)
    return pit


@dataclasses.dataclass(frozen=True, eq=False)
class CategoricalDistribution:
    """Probabilities of a finite set of classes, one row per object.

    The class counterpart of the distributions of a continuous target, as
    a classifier's ``predict_distribution`` gives it. The columns follow
    :attr:`classes`, a model's ``classes_``. Labels are passed and returned
    as the classes hold them, never as codes.

    The classes of an ordinal target (``ordered=True``, from a pandas
    categorical with ordered categories) have an order, so they also have a
    CDF, quantiles, a median and a PIT. Nominal classes do not, and those
    methods raise :class:`TypeError`; :meth:`credible_set` is their
    counterpart of an interval.

    Attributes:
        probabilities: Each row's probability of each class, shape (n_rows,
            n_classes), float64, non-negative; each row is renormalized to
            sum to one, and must have a positive sum.
        classes: The labels of the columns, shape (n_classes,), distinct.
        ordered: Whether the classes are ordinal, in the order given.
        ancil: Optional per-row metadata, each value of length n_rows.
    """

    probabilities: _typing.FloatArray
    classes: npt.NDArray[Any]
    ordered: bool = False
    ancil: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        probabilities = np.atleast_2d(
            np.asarray(self.probabilities, dtype=np.float64)
        )
        classes = np.asarray(self.classes)
        if probabilities.ndim != 2:
            raise ValueError(
                "probabilities must have shape (n_rows, n_classes)"
            )
        if classes.ndim != 1 or classes.size != probabilities.shape[1]:
            raise ValueError(
                f"classes must label the {probabilities.shape[1]} columns: "
                f"{classes.shape=}"
            )
        if not _class_index(classes).is_unique:
            raise ValueError("classes must be distinct")
        normalized = _arrays.normalize_probability_rows(probabilities)
        object.__setattr__(self, "probabilities", _freeze(normalized))
        classes = classes.copy()
        classes.flags.writeable = False
        object.__setattr__(self, "classes", classes)
        object.__setattr__(self, "ordered", bool(self.ordered))
        object.__setattr__(
            self, "ancil", _check_ancil(self.ancil, probabilities.shape[0])
        )

    def __len__(self) -> int:
        return self.npdf

    @property
    def npdf(self) -> int:
        """The number of rows (objects), as qp calls it."""
        return int(self.probabilities.shape[0])

    @property
    def n_classes(self) -> int:
        """The number of classes."""
        return int(self.classes.size)

    def __getitem__(self, rows: Any) -> CategoricalDistribution:
        return CategoricalDistribution(
            np.atleast_2d(self.probabilities[rows]),
            self.classes,
            self.ordered,
            _slice_ancil(self.ancil, rows),
        )

    def codes(self, labels: npt.ArrayLike) -> _typing.IntArray:
        """The column of each label.

        Args:
            labels: Labels of :attr:`classes`, shape (k,).

        Returns:
            Their columns, shape (k,).

        Raises:
            ValueError: If a label is not one of :attr:`classes`.
        """
        return _inputs.label_codes(labels, self.classes, warn=True)

    def pmf(self, labels: npt.ArrayLike) -> _typing.FloatArray:
        """Each row's probability of each of ``labels``.

        Args:
            labels: Labels of :attr:`classes`, a scalar or shape (k,).

        Returns:
            The probabilities, shape (n_rows, k).
        """
        return self.probabilities[:, self.codes(np.atleast_1d(labels))]

    def log_prob(self, y: npt.ArrayLike) -> _typing.FloatArray:
        """Each row's log-probability of its own label.

        Args:
            y: One label per row, shape (n_rows,).

        Returns:
            The log-probabilities, ``-inf`` for a class of probability 0,
            shape (n_rows,).
        """
        codes = self._row_codes(y)
        with np.errstate(divide="ignore"):
            return np.log(self.probabilities[np.arange(self.npdf), codes])

    def mode(self) -> npt.NDArray[Any]:
        """Each row's most probable class, the first of ties, (n_rows,)."""
        return self.classes[np.argmax(self.probabilities, axis=1)]

    def entropy(self) -> _typing.FloatArray:
        """Each row's Shannon entropy, in nats, shape (n_rows,)."""
        p = self.probabilities
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(p > 0, p * np.log(p), 0.0)
        return -terms.sum(axis=1)

    def rvs(
        self, size: int, random_state: int | np.random.Generator | None = None
    ) -> npt.NDArray[Any]:
        """Draws labels from each row by inverse-transform sampling.

        Args:
            size: Draws per row.
            random_state: A seed or a NumPy Generator.

        Returns:
            The labels drawn, shape (n_rows, size).
        """
        rng = np.random.default_rng(random_state)
        return self.classes[
            _code_at(self.probabilities, rng.uniform(size=(self.npdf, size)))
        ]

    def credible_set(self, coverage: float) -> _typing.BoolArray:
        """Each row's smallest set of classes holding ``coverage``.

        The classes are taken from the most probable down, the first column
        of a tie first, until their probability, summed in that order,
        reaches ``coverage``: the Bayes credible set, the class counterpart
        of a central interval.

        Args:
            coverage: The probability the set must hold, in (0, 1).

        Returns:
            Whether each class is in each row's set, shape (n_rows,
            n_classes).
        """
        _inputs.check_coverage(coverage, name="coverage")
        order = np.argsort(-self.probabilities, axis=1, kind="stable")
        ranked = np.take_along_axis(self.probabilities, order, axis=1)
        cumulative = np.cumsum(ranked, axis=1)
        # The mass above each class, summed without the class itself: a
        # cumulative sum less the class's own mass can round below a
        # coverage that the mass above the class already reaches.
        before = np.concatenate(
            [np.zeros((self.npdf, 1)), cumulative[:, :-1]], axis=1
        )
        inside = np.zeros(self.probabilities.shape, dtype=bool)
        np.put_along_axis(inside, order, before < coverage, axis=1)
        return inside

    def cdf(self, labels: npt.ArrayLike) -> _typing.FloatArray:
        """The probability of each label or a lower class, ordinal only.

        Args:
            labels: Labels of :attr:`classes`, a scalar or shape (k,).

        Returns:
            The CDF, shape (n_rows, k).

        Raises:
            TypeError: If the classes are not ordered.
        """
        self._require_order("cdf")
        cumulative = np.cumsum(self.probabilities, axis=1)
        return _unit(cumulative[:, self.codes(np.atleast_1d(labels))])

    def ppf(self, levels: npt.ArrayLike) -> npt.NDArray[Any]:
        """The lowest class whose CDF reaches each level, ordinal only.

        Args:
            levels: Cumulative probabilities within [0, 1], a scalar or
                shape (k,).

        Returns:
            The labels, shape (n_rows, k).

        Raises:
            TypeError: If the classes are not ordered.
            ValueError: If ``levels`` is not a scalar or 1-D array within
                [0, 1].
        """
        self._require_order("ppf")
        levels = _inputs.check_levels(levels, name="levels")
        return self.classes[
            _code_at(
                self.probabilities,
                np.broadcast_to(levels, (self.npdf, levels.size)),
            )
        ]

    def median(self) -> npt.NDArray[Any]:
        """Each row's median class, ordinal only, shape (n_rows,).

        Raises:
            TypeError: If the classes are not ordered.
        """
        return self.ppf([0.5])[:, 0]

    def interval(self, coverage: float = 0.95) -> npt.NDArray[Any]:
        """Equal-tailed credible interval of classes, ordinal only.

        The lower and upper bounds are the discrete quantiles at
        ``(1 - coverage) / 2`` and ``(1 + coverage) / 2`` from :meth:`ppf`.

        Args:
            coverage: The probability the interval spans, in (0, 1).

        Returns:
            The lower and upper class labels, shape (n_rows, 2).

        Raises:
            TypeError: If the classes are not ordered.
            ValueError: If ``coverage`` is not in (0, 1).
        """
        self._require_order("interval")
        _inputs.check_coverage(coverage, name="coverage")
        half = 0.5 * (1.0 - coverage)
        return self.ppf([half, 1.0 - half])

    def pit(
        self,
        values: npt.ArrayLike,
        random_state: int | np.random.Generator | None = 0,
    ) -> _typing.FloatArray:
        """The randomized PIT of each row at its own label, ordinal only.

        A discrete CDF has steps, so its PIT is drawn uniformly within the
        step at the label: ``F(y-) + V p(y)`` with ``V ~ U(0, 1)``, which
        is uniform on [0, 1] for a calibrated model (Brockwell 2007).

        Args:
            values: One label per row, shape (n_rows,).
            random_state: A seed or a NumPy Generator for ``V``.

        Returns:
            The PIT values, within [0, 1], shape (n_rows,).

        Raises:
            TypeError: If the classes are not ordered.
        """
        self._require_order("pit")
        codes = self._row_codes(values)
        return _categorical_pit(self.probabilities, codes, random_state)

    def _row_codes(self, y: npt.ArrayLike) -> _typing.IntArray:
        """The column of each row's own label, checked to be one per row."""
        codes = self.codes(y)
        if codes.shape != (self.npdf,):
            raise ValueError(
                f"y must have one label per row, shape ({self.npdf},): "
                f"{codes.shape=}"
            )
        return codes

    def _require_order(self, method: str) -> None:
        """Refuses a method that needs ordered classes, unless they are."""
        if not self.ordered:
            raise TypeError(
                f"{method} needs ordered classes, and these are nominal; "
                "credible_set is the counterpart of an interval"
            )


def _class_index(classes: npt.NDArray[Any]) -> pd.Index:
    """``classes`` as a pandas Index, which finds a label's column."""
    return pd.Index(classes, dtype=object)


def _code_at(
    probabilities: _typing.FloatArray, levels: _typing.FloatArray
) -> _typing.IntArray:
    """Each row's lowest column whose cumulative probability reaches a level.

    Args:
        probabilities: Each row's probabilities, shape (n_rows, n_classes).
        levels: Levels in [0, 1] per row, shape (n_rows, k).

    Returns:
        The columns, shape (n_rows, k).
    """
    # Every level is reached by the last column, even where the cumulative
    # sum rounds below 1, so it is not compared.
    cumulative = np.cumsum(probabilities, axis=1)[:, :-1]
    codes = np.empty(levels.shape, dtype=np.intp)
    # Rows a block at a time, so that the comparisons hold about 2**24.
    step = max(1, 2**24 // max(1, levels.shape[1] * cumulative.shape[1]))
    for start in range(0, len(levels), step):
        rows = slice(start, start + step)
        codes[rows] = (cumulative[rows, None, :] < levels[rows, :, None]).sum(
            axis=2
        )
    return codes


Distribution: TypeAlias = (
    HistogramDistribution | QuantileDistribution | MixtureDistribution
)
"""Any per-object distribution this module defines."""


@overload
def concatenate(
    parts: Sequence[CategoricalDistribution],
) -> CategoricalDistribution: ...


@overload
def concatenate(parts: Sequence[Distribution]) -> Distribution: ...


def concatenate(
    parts: Sequence[Distribution] | Sequence[CategoricalDistribution],
) -> Distribution | CategoricalDistribution:
    """Stacks the rows of distributions of the same kind and parameters.

    Args:
        parts: Distributions from consecutive chunks of rows: histograms
            with the same bins, quantiles at the same levels, mixtures
            with the same weights and aligned components, or class
            probabilities of the same classes.

    Returns:
        One distribution holding every row, in order.

    Raises:
        TypeError: If the parts are of different kinds.
        ValueError: If their bins, levels, weights, numbers of components
            or classes differ.
    """
    first = parts[0]
    ancil = _concatenate_ancil([p.ancil for p in parts])
    if isinstance(first, CategoricalDistribution):
        pieces_c = [_same_kind(p, CategoricalDistribution) for p in parts]
        if any(
            not np.array_equal(p.classes, first.classes)
            or p.ordered != first.ordered
            for p in pieces_c
        ):
            raise ValueError("class distributions must share their classes")
        probabilities = np.concatenate([p.probabilities for p in pieces_c])
        return CategoricalDistribution(
            probabilities, first.classes, first.ordered, ancil
        )
    if isinstance(first, HistogramDistribution):
        pieces = [_same_kind(p, HistogramDistribution) for p in parts]
        if any(not np.array_equal(p.bins, first.bins) for p in pieces):
            raise ValueError("histograms must share their bins")
        masses = np.concatenate([p.masses for p in pieces])
        return HistogramDistribution(first.bins, masses, ancil)
    if isinstance(first, QuantileDistribution):
        pieces_q = [_same_kind(p, QuantileDistribution) for p in parts]
        if any(not np.array_equal(p.quants, first.quants) for p in pieces_q):
            raise ValueError("quantile distributions must share their levels")
        locs = np.concatenate([p.locs for p in pieces_q])
        return QuantileDistribution(first.quants, locs, ancil)
    pieces_m = [_same_kind(p, MixtureDistribution) for p in parts]
    for part in pieces_m:
        if len(part.components) != len(first.components):
            raise ValueError(
                "mixtures must have the same number of components: "
                f"{len(part.components)} != {len(first.components)}"
            )
        if not np.array_equal(part.weights, first.weights):
            raise ValueError(
                "mixtures must share their weights: "
                f"{part.weights} != {first.weights}"
            )
    components = tuple(
        concatenate([p.components[k] for p in pieces_m])
        for k in range(len(first.components))
    )
    return pieces_m[0]._with_components(components, ancil)  # noqa: SLF001 - same module.


def _same_kind(
    part: Distribution | CategoricalDistribution, kind: type[Any]
) -> Any:
    """``part``, checked to be of the expected kind."""
    if not isinstance(part, kind):
        raise TypeError(
            f"cannot concatenate {type(part).__name__} with {kind.__name__}"
        )
    return part


def _concatenate_ancil(
    ancils: Sequence[dict[str, Any] | None],
) -> dict[str, Any] | None:
    """The row-wise concatenation of every part's metadata, if all have it."""
    if any(a is None for a in ancils):
        return None
    keys = ancils[0].keys()  # type: ignore[union-attr]  # checked above
    return {k: np.concatenate([a[k] for a in ancils]) for k in keys}  # type: ignore[index]  # checked above


def from_qp(ensemble: Any) -> HistogramDistribution | QuantileDistribution:
    """Converts a ``qp.Ensemble`` of ``hist`` or ``quant`` PDFs; needs qp.

    Args:
        ensemble: A qp ensemble whose parameterization is ``hist`` or
            ``quant``; convert others first with ``ensemble.convert_to``.

    Returns:
        The equivalent distribution, with the ensemble's ancil, if any.

    Raises:
        ImportError: If qp is not installed.
    """
    qp = _import_qp()
    data = ensemble.objdata
    ancil = None if ensemble.ancil is None else dict(ensemble.ancil)
    if isinstance(ensemble.gen_obj, qp.hist_gen):
        bins = np.asarray(ensemble.metadata["bins"], dtype=np.float64).ravel()
        pdfs = np.asarray(data["pdfs"], dtype=np.float64)
        return HistogramDistribution(bins, pdfs * np.diff(bins), ancil)
    if isinstance(ensemble.gen_obj, qp.quant_gen):
        quants = np.asarray(ensemble.metadata["quants"], dtype=np.float64)
        locs = np.asarray(data["locs"], dtype=np.float64)
        return QuantileDistribution(quants.ravel(), locs, ancil)
    raise TypeError(
        "from_qp handles hist and quant ensembles; convert with "
        f"ensemble.convert_to(qp.hist, ...) first, not {type(ensemble.gen_obj)}"
    )


def _import_qp() -> Any:
    """Imports qp, naming the extra to install when it is missing."""
    try:
        import qp  # noqa: PLC0415 - optional extra, imported on use.
    except ImportError as error:
        raise ImportError(
            "qp interoperability needs qp: pip install 'lazy-tfm[qp]'"
        ) from error
    return qp
