# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Diagnostic figures for classifiers, drawn from tables and probabilities.

:func:`plot_reliability` plots the per-bin calibration table returned by
:func:`lazy.metrics.reliability`, and :func:`plot_class_probabilities` plots
individual rows' predicted class probabilities (plus the cumulative
distribution for ordered classes) in the exact order of ``classes``.
Requires the optional ``plotting`` extra (``pip install 'lazy-tfm[plotting]'``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from matplotlib import axes as mpl_axes
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy.plotting import _guard  # noqa: F401 - checks matplotlib on import.
from lazy.plotting import style

__all__ = ["plot_class_probabilities", "plot_reliability"]

_REQUIRED_RELIABILITY_COLUMNS = frozenset({"n", "confidence", "accuracy"})


def _axes(ax: mpl_axes.Axes | None, **kwargs: Any) -> mpl_axes.Axes:
    """Returns ``ax``, or the axes of a new figure of ``style.figsize``."""
    if ax is not None:
        return ax
    return plt.subplots(figsize=style.figsize(**kwargs))[1]


def _validate_positive_int(value: int, name: str) -> int:
    """Checks that ``value`` is a positive non-bool integer."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer, got {parsed}")
    return parsed


def _rows_to_draw(
    n_rows: int,
    indices: npt.ArrayLike | None,
    n_objects: int,
    random_state: int,
) -> npt.NDArray[np.int_]:
    """Selects row indices to plot from ``indices`` or a reproducible draw."""
    if n_rows < 1:
        raise ValueError("there is no object to draw")
    if indices is None:
        n_objects = _validate_positive_int(n_objects, "n_objects")
        rng = np.random.default_rng(random_state)
        return np.asarray(
            rng.choice(n_rows, size=min(n_objects, n_rows), replace=False),
            dtype=int,
        )
    selected = np.atleast_1d(np.asarray(indices))
    if selected.ndim != 1 or selected.size == 0:
        raise ValueError("indices must be a non-empty 1-D sequence")
    if selected.dtype.kind not in ("i", "u"):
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
) -> npt.NDArray[np.object_]:
    """Flattens supplied ``axes`` or allocates a grid of up to 3 columns."""
    if axes is None:
        ncols = min(3, n_panels)
        nrows = int(np.ceil(n_panels / ncols))
        _, axes = plt.subplots(
            nrows,
            ncols,
            figsize=style.figsize(width="text", aspect=0.33 * nrows),
            squeeze=False,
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


def _bar_widths(confidence: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Computes non-overlapping bar widths capped at 0.08."""
    if confidence.size <= 1:
        return np.full(confidence.size, 0.08, dtype=np.float64)
    order = np.argsort(confidence, kind="mergesort")
    sorted_conf = confidence[order]
    gaps = np.diff(sorted_conf)
    widths_sorted = np.empty(confidence.size, dtype=np.float64)
    for i in range(confidence.size):
        neighbors = []
        if i > 0:
            neighbors.append(gaps[i - 1])
        if i < confidence.size - 1:
            neighbors.append(gaps[i])
        gap = min(neighbors)
        widths_sorted[i] = min(0.08, 0.9 * gap) if gap > 0.0 else 0.005
    widths = np.empty_like(widths_sorted)
    widths[order] = widths_sorted
    return widths


def plot_reliability(
    table: pd.DataFrame,
    *,
    ax: mpl_axes.Axes | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> mpl_axes.Axes:
    """Plots observed accuracy against mean predicted confidence per bin.

    Draws bars directly from a table produced by
    :func:`lazy.metrics.reliability`, with each bin's count annotated above
    its bar and the ideal calibration diagonal for reference.

    Args:
        table: Non-empty DataFrame with columns ``n``, ``confidence``, and
            ``accuracy`` (as :func:`lazy.metrics.reliability` returns).
        ax: Axes to draw into; a new square column-width figure if ``None``.
        label: Optional legend label for the bars.
        **kwargs: Passed to ``ax.bar``.

    Returns:
        The axes drawn into.

    Raises:
        ValueError: If ``table`` is not a non-empty DataFrame with valid
            ``n``, ``confidence``, and ``accuracy`` columns.
    """
    if not isinstance(table, pd.DataFrame):
        raise ValueError("table must be a pandas DataFrame")
    missing = _REQUIRED_RELIABILITY_COLUMNS - set(table.columns)
    if missing:
        raise ValueError(
            f"table is missing required columns: {sorted(missing)}"
        )
    if table.empty:
        raise ValueError("table must be non-empty")

    counts_arr = np.asarray(table["n"], dtype=float)
    confidence = np.asarray(table["confidence"], dtype=np.float64)
    accuracy = np.asarray(table["accuracy"], dtype=np.float64)
    if (
        not np.isfinite(counts_arr).all()
        or (counts_arr < 0).any()
        or not np.all(counts_arr == np.floor(counts_arr))
    ):
        raise ValueError("table['n'] must contain finite non-negative integers")
    if (
        not np.isfinite(confidence).all()
        or (confidence < 0.0).any()
        or (confidence > 1.0).any()
    ):
        raise ValueError("table['confidence'] must be finite and within [0, 1]")
    if (
        not np.isfinite(accuracy).all()
        or (accuracy < 0.0).any()
        or (accuracy > 1.0).any()
    ):
        raise ValueError("table['accuracy'] must be finite and within [0, 1]")

    counts = counts_arr.astype(np.int64)
    widths = _bar_widths(confidence)
    ax = _axes(ax, width="column", aspect=1.0)
    style.one_to_one(ax, 0.0, 1.0)
    bars = ax.bar(
        confidence,
        accuracy,
        width=widths,
        label=label,
        **kwargs,
    )
    label_kwargs: dict[str, Any] = {"padding": 2, "parse_math": False}
    if counts.size >= 10:
        label_kwargs["rotation"] = 90
        label_kwargs["fontsize"] = "x-small"
    ax.bar_label(bars, labels=[f"n={int(c)}" for c in counts], **label_kwargs)
    left = min(-0.04, float((confidence - 0.5 * widths).min()) - 0.02)
    right = max(1.04, float((confidence + 0.5 * widths).max()) + 0.02)
    ax.set_xlim(left, right)
    ax.set_ylim(0.0, 1.14)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("mean predicted confidence")
    ax.set_ylabel("observed accuracy")
    return ax


def _check_probabilities(
    probabilities: npt.ArrayLike, classes: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[Any]]:
    """Validates and normalizes class probabilities against ``classes``."""
    probs = np.atleast_2d(np.asarray(probabilities, dtype=np.float64))
    if probs.ndim != 2:
        raise ValueError(
            "probabilities must have shape (n_classes,) or "
            "(n_objects, n_classes)"
        )
    if probs.shape[0] == 0 or probs.shape[1] == 0:
        raise ValueError("probabilities must be non-empty")
    if not np.isfinite(probs).all() or (probs < 0.0).any():
        raise ValueError("probabilities must be finite and non-negative")
    row_sums = probs.sum(axis=1, keepdims=True)
    if (row_sums <= 0.0).any():
        raise ValueError("every row of probabilities must have a positive sum")
    cls_arr = np.asarray(classes)
    if cls_arr.ndim != 1 or cls_arr.size != probs.shape[1]:
        raise ValueError(
            f"classes must be 1-D with length {probs.shape[1]}, "
            f"got shape {cls_arr.shape}"
        )
    if not pd.Index(cls_arr, dtype=object).is_unique:
        raise ValueError("classes must be distinct")
    return probs / row_sums, cls_arr


def plot_class_probabilities(
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike,
    *,
    ordered: bool = False,
    y_true: npt.ArrayLike | None = None,
    indices: npt.ArrayLike | None = None,
    n_objects: int = 6,
    random_state: int = 0,
    axes: mpl_axes.Axes
    | Sequence[mpl_axes.Axes]
    | npt.NDArray[np.object_]
    | None = None,
) -> npt.NDArray[np.object_]:
    """Plots individual objects' predicted class probabilities in class order.

    Bars preserve the exact order of ``classes`` without sorting. For ordinal
    targets (``ordered=True``), the cumulative probability is overlaid as a
    step curve on the same axis.

    Args:
        probabilities: Class probabilities, shape (n_objects, n_classes) or
            (n_classes,) for a single object. Rows are normalized to sum to 1.
        classes: Distinct class labels matching the columns, shape
            (n_classes,).
        ordered: If ``True``, overlay the cumulative probability (CDF) curve.
        y_true: Optional true class labels, shape (n_objects,) or a scalar for
            a single object, marked with a dashed vertical line.
        indices: Integer row indices to plot; ``n_objects`` random rows if
            ``None``.
        n_objects: Number of random rows drawn when ``indices`` is ``None``.
        random_state: Seed for random row selection.
        axes: Axes to draw into (at least one per selected row); a new
            text-width grid of up to three columns if ``None``. Spare axes
            are hidden.

    Returns:
        Flattened array of axes.

    Raises:
        ValueError: If probabilities, classes, ``y_true``, ``indices``,
            ``n_objects``, or ``axes`` are invalid.
    """
    probs, cls_arr = _check_probabilities(probabilities, classes)
    chosen = _rows_to_draw(probs.shape[0], indices, n_objects, random_state)
    truth: npt.NDArray[Any] | None = None
    cls_index = pd.Index(cls_arr, dtype=object)
    if y_true is not None:
        truth = np.atleast_1d(np.asarray(y_true, dtype=object))
        if truth.ndim != 1 or truth.size != probs.shape[0]:
            raise ValueError(
                f"y_true must have length {probs.shape[0]}, "
                f"got shape {truth.shape}"
            )

    flat_axes = _panel_axes(axes, chosen.size)
    positions = np.arange(cls_arr.size)
    labels = [str(c) for c in cls_arr]
    tick_kwargs: dict[str, Any] = {}
    if cls_arr.size >= 6 or max(len(lbl) for lbl in labels) > 8:
        tick_kwargs["rotation"] = 45
        tick_kwargs["ha"] = "right"
    if cls_arr.size >= 15:
        tick_kwargs["fontsize"] = "x-small"

    for ax, row in zip(flat_axes, chosen, strict=False):
        row_probs = probs[row]
        ax.bar(positions, row_probs, label="probability")
        if ordered:
            cdf = np.minimum(np.cumsum(row_probs), 1.0)
            ax.step(
                positions,
                cdf,
                where="mid",
                marker="o",
                markersize=3,
                lw=1.2,
                label="CDF",
            )
        if truth is not None:
            match = int(cls_index.get_indexer([truth[row]])[0])
            if match >= 0:
                ax.axvline(match, color="k", ls="--", lw=0.8, label="truth")
        ax.set_xticks(positions, labels, **tick_kwargs)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("class")
        ax.set_ylabel("probability")
        if ordered or truth is not None:
            ax.legend(loc="best", fontsize="x-small")
    for ax in flat_axes[chosen.size :]:
        ax.set_visible(False)
    return flat_axes
