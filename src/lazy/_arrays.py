# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Array arithmetic that the distributions, the metrics and the ensemble share.

The functions that take ``Any`` arrays work on any array of the Python array
API standard, numpy's or torch's, through ``array_api_compat``; on a torch
tensor they keep its autograd graph. :func:`update`, :func:`put` and
:func:`clip` write into a writable numpy array, which saves the copy of a
large array, so a caller passes them only arrays it made itself.
"""

from collections.abc import Callable, Iterable
import operator
from typing import Any

import array_api_compat
import numpy as np
import numpy.typing as npt

from lazy import _typing


def normalized_weights(
    weights: npt.ArrayLike | None, n: int
) -> _typing.FloatArray:
    """``weights`` over their sum, or equal weights for ``None``.

    Args:
        weights: n finite, non-negative numbers with a positive, finite sum,
            or ``None``.
        n: The number of weights expected.

    Returns:
        A new float64 array, shape (n,), that sums to one.

    Raises:
        ValueError: If ``weights`` is not as described.
    """
    if weights is None:
        return np.full(n, 1.0 / n)
    try:
        array = np.asarray(weights, dtype=np.float64)
        valid = (
            array.shape == (n,)
            and np.isfinite(array).all()
            and not np.any(array < 0)
            and 0 < array.sum() < np.inf
        )
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(
            f"weights must be {n} finite, non-negative values with a positive "
            f"sum: {weights=}"
        )
    return array / array.sum()


def weighted_sum(
    weights: Iterable[float], terms: Iterable[_typing.FloatArray]
) -> Any:
    """``sum(weight * term)``, added in order into one running total.

    The terms may come from a generator, one at a time: only the total and
    the current term are held. The total starts as the first weighted term,
    so it keeps that term's memory order (see :func:`weighted_total`); the
    ensemble's pools and the mixtures' pdf, cdf and variance round as that
    order makes them, and a C-ordered start changes their last bits.

    Args:
        weights: One weight per term.
        terms: Arrays of one shape, as many as ``weights``.

    Returns:
        The weighted sum, an array of the terms' shape, or ``None`` for no
        terms.
    """
    total = None
    for weight, term in zip(weights, terms, strict=True):
        if total is None:
            total = weight * term
        else:
            total += weight * term
        # Released before the next term is computed, not after.
        del term
    return total


def weighted_total(weights: Iterable[float], terms: Iterable[Any]) -> Any:
    """``sum(weight * term)``, out of place on torch's arrays.

    Out of place keeps torch's graph. The terms are added in order into
    zeros, so that the total is C-ordered whatever the terms' order: numpy
    sums a row of a C-ordered array pairwise, and a row of an F-ordered one
    in sequence, which rounds differently. A mixture's densities on a grid
    are normalized by such row sums, and they round as a C-ordered total
    makes them; :func:`weighted_sum` keeps the first term's order instead,
    and the two cannot be one function without changing one of them.

    Args:
        weights: One weight per term.
        terms: Arrays of one shape, as many as ``weights``, numpy arrays or
            torch tensors.

    Returns:
        The weighted sum, an array of the terms' kind and shape.
    """
    total = None
    for weight, term in zip(weights, terms, strict=True):
        if total is None:
            xp = array_api_compat.array_namespace(term)
            total = xp.zeros(
                term.shape,
                dtype=term.dtype,
                device=array_api_compat.device(term),
            )
        total = update(total, operator.add, weight * term)
    return total


def detached(array: Any) -> _typing.FloatArray:
    """An array's values as a numpy array, off any autograd graph.

    A search or a lookup of an index carries no gradient, so numpy does it
    on these values, and the arithmetic gathers with the indices it finds.

    Args:
        array: A numpy array or a torch tensor.

    Returns:
        Its values; a numpy array is returned as it is.
    """
    if array_api_compat.is_torch_array(array):
        array = array.detach().cpu()
    return np.asarray(array)


def deviation(variance: Any, at_zero: Any) -> Any:
    """The square root of a variance, and ``at_zero`` where it is 0.

    The square root's gradient at 0 is infinite, and a ``where`` that does
    not take that branch still multiplies it by 0, which gives NaN; so the
    root is taken of 1 there, and the gradient of a zero variance is 0.

    Args:
        variance: Non-negative variances, a numpy array or a torch tensor.
        at_zero: What a zero variance gives: a number, or an array
            broadcastable to ``variance``'s shape.

    Returns:
        The standard deviations, of ``variance``'s shape and namespace.
    """
    xp = array_api_compat.array_namespace(variance)
    positive = variance > 0
    root = xp.sqrt(xp.where(positive, variance, xp.ones_like(variance)))
    if isinstance(at_zero, (int, float)):
        at_zero = xp.full_like(variance, at_zero)
    return xp.where(positive, root, at_zero)


def constant(values: Any, like: Any) -> Any:
    """Fixed values as an array of the kind, type and device of another.

    Args:
        values: The values, such as a fitted parameter held as numpy.
        like: A numpy array or a torch tensor.

    Returns:
        ``values`` as an array of the namespace of ``like``, with its type
        and on its device; it carries no gradient.
    """
    xp = array_api_compat.array_namespace(like)
    return xp.asarray(
        # In C order: torch takes no view with a negative stride.
        np.require(values, requirements="C"),
        dtype=like.dtype,
        device=array_api_compat.device(like),
    )


_IN_PLACE = {
    operator.add: operator.iadd,
    operator.sub: operator.isub,
    operator.mul: operator.imul,
    operator.truediv: operator.itruediv,
}


def _writable(array: Any) -> bool:
    """Whether ``array`` is a numpy array that may be written into."""
    return isinstance(array, np.ndarray) and array.flags.writeable


def update(array: Any, operation: Callable[[Any, Any], Any], other: Any) -> Any:
    """``operation(array, other)``, written into ``array`` when it can be.

    Args:
        array: A numpy array the caller made, or a torch tensor.
        operation: ``operator.add``, ``sub``, ``mul`` or ``truediv``.
        other: The other operand, broadcastable to ``array``'s shape.

    Returns:
        ``array`` itself, updated, if it is a writable numpy array; else a
        new array, which keeps torch's graph.
    """
    if _writable(array):
        return _IN_PLACE[operation](array, other)
    return operation(array, other)


def put(array: Any, mask: Any, value: Any) -> Any:
    """``array`` with ``value`` where ``mask`` holds, written in if it can be.

    Args:
        array: A numpy array the caller made, or a torch tensor.
        mask: Booleans broadcastable to ``array``'s shape, a numpy array
            or a torch tensor.
        value: A number, or an array broadcastable to ``array``'s shape.

    Returns:
        ``array`` itself, updated, if it is a writable numpy array; else a
        new array, which keeps torch's graph.
    """
    if _writable(array):
        if np.ndim(mask) == 1 and np.ndim(value) == 0:
            # A mask of the last axis indexes its columns, faster than a
            # copyto that scans the whole array.
            array[..., mask] = value
        else:
            np.copyto(array, value, where=mask)
        return array
    xp = array_api_compat.array_namespace(array)
    if not isinstance(value, float):
        value = xp.asarray(value)
    return xp.where(xp.asarray(mask), value, array)


def clip(array: Any, low: float, high: float | None = None) -> Any:
    """``np.clip(array, low, high)``, written in if it can be.

    Args:
        array: A numpy array the caller made, or a torch tensor.
        low: The lowest value kept.
        high: The highest value kept, or ``None`` for no upper bound.

    Returns:
        ``array`` itself, clipped, if it is a writable numpy array; else a
        new array, which keeps torch's graph. NaN stays NaN, as in
        ``np.clip``.
    """
    if _writable(array):
        return np.clip(array, low, high, out=array)
    return array_api_compat.array_namespace(array).clip(array, low, high)


def row_totals(values: Any) -> tuple[Any, Any]:
    """The rows of ``values`` and their sums, rescaled where a sum overflows.

    A row whose sum is not finite, such as two weights of ``1e308``, is
    divided by its largest entry first, so that its sum is finite and its
    shares are what they are in exact arithmetic. Every other row is left
    as it is, bit for bit, so that a caller's normalization of an ordinary
    row does not change.

    Args:
        values: Non-negative values, shape (n_rows, n_columns): a numpy
            array or a torch tensor, which keeps its graph.

    Returns:
        A tuple (values, totals): ``values``, or a new array with the
        overflowing rows rescaled, shape (n_rows, n_columns), and each
        row's sum, shape (n_rows, 1).
    """
    xp = array_api_compat.array_namespace(values)
    with np.errstate(over="ignore"):
        totals = xp.sum(values, axis=1, keepdims=True)
    overflow = ~xp.isfinite(totals)
    if not bool(xp.any(overflow)):
        return values, totals
    peak = xp.max(values, axis=1, keepdims=True)
    values = values / xp.where(overflow, peak, 1.0)
    return values, xp.sum(values, axis=1, keepdims=True)


def normalize_probability_rows(
    probabilities: _typing.FloatArray,
    *,
    zero_total_message: str = "every row needs a positive total probability",
) -> _typing.FloatArray:
    """Validates non-negative finite 2-D weights and row-normalizes them.

    Args:
        probabilities: Class weights or probabilities,
            shape (n_rows, n_classes).
        zero_total_message: Error message raised if any row has a non-positive
            total.

    Returns:
        Row-normalized float64 probabilities, shape (n_rows, n_classes).

    Raises:
        ValueError: If any entry is non-finite or negative, or if any row has
            a non-positive sum.
    """
    if not np.isfinite(probabilities).all() or (probabilities < 0.0).any():
        raise ValueError("probabilities must be finite and non-negative")
    scaled, totals = row_totals(probabilities)
    if (totals <= 0.0).any():
        raise ValueError(zero_total_message)
    return np.asarray(scaled / totals, dtype=np.float64)


def crps_piecewise_linear(
    truth: _typing.FloatArray,
    nodes: _typing.FloatArray,
    cdf: Any,
) -> Any:
    """Exact CRPS of a CDF linear between nodes, 0 before and 1 after them.

    On a piece of width ``w`` where ``F - c`` runs linearly from ``u`` to
    ``v``, ``integral (F - c)^2 = w (u^2 + u v + v^2) / 3``; ``c`` is 0
    below the truth and 1 above it, and the piece holding the truth is split
    there. Repeated nodes encode point-mass jumps whose zero widths add
    nothing inside the interval while keeping left and right CDF limits
    distinct on either side of the jump. Because the upper tail subtracts two
    prefix sums (``above_before[:, -1] - above_before[rows, index + 1]``),
    cancellation grows absolute error with the support width when empty outer
    buckets are far wider than the CRPS; this formula is retained for
    bit-identity with :func:`lazy.metrics.per_object_crps`.

    Args:
        truth: True values, shape (n,); infinite values return ``+inf``.
        nodes: Non-decreasing nodes, shape (m,) shared across rows or shape
            (n, m) per row, m >= 2.
        cdf: The CDF at the nodes, shape (m,) shared across rows or shape
            (n, m) per row, a numpy array or a torch tensor. At least one of
            ``nodes`` and ``cdf`` must be 2-D.

    Returns:
        The CRPS of each row, of ``cdf``'s kind and shape (n,).
    """
    xp = array_api_compat.array_namespace(cdf)
    widths = np.diff(nodes, axis=-1)
    n_pieces = widths.shape[-1]
    lower, upper = cdf[..., :-1], cdf[..., 1:]
    below = xp.asarray(widths) * (lower**2 + lower * upper + upper**2) / 3.0
    lower, upper = lower - 1.0, upper - 1.0
    above = xp.asarray(widths) * (lower**2 + lower * upper + upper**2) / 3.0
    below_before = xp.cumulative_sum(below, axis=1, include_initial=True)
    above_before = xp.cumulative_sum(above, axis=1, include_initial=True)
    rows = np.arange(truth.size)
    if nodes.ndim == 1:
        index = np.clip(
            np.searchsorted(nodes, truth, side="right") - 1, 0, n_pieces - 1
        )
        start, stop = nodes[index], nodes[index + 1]
        first, last = nodes[0], nodes[-1]
    else:
        index = np.clip(
            (nodes <= truth[:, None]).sum(axis=1) - 1, 0, n_pieces - 1
        )
        start, stop = nodes[rows, index], nodes[rows, index + 1]
        first, last = nodes[:, 0], nodes[:, -1]
    split = np.clip(truth, start, stop)
    cdf_start = cdf[index] if cdf.ndim == 1 else cdf[rows, index]
    cdf_stop = cdf[index + 1] if cdf.ndim == 1 else cdf[rows, index + 1]
    span = stop - start
    safe_span = np.where(span > 0, span, 1.0)
    cdf_split = cdf_start + (cdf_stop - cdf_start) * xp.asarray(
        split - start
    ) / xp.asarray(safe_span)
    left = (
        xp.asarray(split - start)
        * (cdf_start**2 + cdf_start * cdf_split + cdf_split**2)
        / 3.0
    )
    right = (
        xp.asarray(stop - split)
        * (
            (cdf_split - 1.0) ** 2
            + (cdf_split - 1.0) * (cdf_stop - 1.0)
            + (cdf_stop - 1.0) ** 2
        )
        / 3.0
    )
    after = above_before[:, -1] - above_before[rows, index + 1]
    outside = np.maximum(first - truth, 0.0) + np.maximum(truth - last, 0.0)
    return (
        below_before[rows, index] + left + right + after + xp.asarray(outside)
    )
