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
import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy import _arrays
from lazy.plotting import _guard  # noqa: F401 - checks matplotlib on import.
from lazy.plotting import diagnostics
from lazy.plotting import style

__all__ = ["plot_class_probabilities", "plot_reliability"]

_REQUIRED_RELIABILITY_COLUMNS = frozenset({"n", "confidence", "accuracy"})
_MIN_MARKER_AREA = 16.0
_MAX_MARKER_AREA = 90.0
_DEFAULT_MARKER_AREA = 36.0
_DIAGONAL_GID = "lazy_one_to_one"
_COUNTS_GID = "lazy_reliability_counts"


def _marker_areas(counts: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
    """Maps bin counts linearly to marker areas in fixed bounds."""
    peak = float(counts.max())
    if peak <= 0.0:
        return np.full(counts.size, _DEFAULT_MARKER_AREA, dtype=np.float64)
    return np.clip(
        _MAX_MARKER_AREA * (counts.astype(np.float64) / peak),
        _MIN_MARKER_AREA,
        _MAX_MARKER_AREA,
    )


def _format_count_range(
    counts: npt.NDArray[np.int64], label: str | None
) -> str:
    """Formats a single summary string for bin counts."""
    lo = int(counts.min())
    hi = int(counts.max())
    summary = f"n = {lo} per bin" if lo == hi else f"n = {lo} to {hi} per bin"
    return f"{label}: {summary}" if label else summary


def _update_counts_text(
    ax: mpl_axes.Axes, counts: npt.NDArray[np.int64], label: str | None
) -> None:
    """Writes or appends bin counts once in the upper-left corner of ``ax``."""
    entry = _format_count_range(counts, label)
    existing = next((t for t in ax.texts if t.get_gid() == _COUNTS_GID), None)
    if existing is None:
        ax.text(
            0.04,
            0.96,
            entry,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize="x-small",
            parse_math=False,
            gid=_COUNTS_GID,
        )
    else:
        existing.set_text(f"{existing.get_text()}\n{entry}")


def plot_reliability(
    table: pd.DataFrame,
    *,
    ax: mpl_axes.Axes | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> mpl_axes.Axes:
    """Plots observed accuracy against mean predicted confidence per bin.

    Draws each bin from :func:`lazy.metrics.reliability` as a point at
    ``(confidence, accuracy)`` joined by a thin line over the ideal
    calibration diagonal. Point areas scale with bin count within fixed
    bounds, and the count range is stated once inside the axes so dense
    high-confidence bins and multiple models on the same axes remain readable.

    Args:
        table: Non-empty DataFrame with columns ``n``, ``confidence``, and
            ``accuracy`` (as :func:`lazy.metrics.reliability` returns).
        ax: Axes to draw into; a new square column-width figure if ``None``.
        label: Optional legend label for the curve.
        **kwargs: Passed to ``ax.plot`` (``marker`` and ``s``, if given, are
            forwarded to ``ax.scatter`` instead).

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
    order = np.argsort(confidence, kind="mergesort")
    x_vals = confidence[order]
    y_vals = accuracy[order]
    sizes = _marker_areas(counts[order])

    ax = diagnostics._axes(ax, width="column", aspect=1.0)  # noqa: SLF001 - shared helper.
    if not any(line.get_gid() == _DIAGONAL_GID for line in ax.lines):
        style.one_to_one(ax, 0.0, 1.0, gid=_DIAGONAL_GID)

    plot_kwargs = dict(kwargs)
    marker = plot_kwargs.pop("marker", "o")
    override_size = plot_kwargs.pop("s", None)
    if "linewidth" not in plot_kwargs and "lw" not in plot_kwargs:
        plot_kwargs["linewidth"] = 1.0
    (line,) = ax.plot(x_vals, y_vals, label=label, **plot_kwargs)
    ax.scatter(
        x_vals,
        y_vals,
        s=sizes if override_size is None else override_size,
        color=line.get_color(),
        alpha=line.get_alpha(),
        marker=marker,
        zorder=line.get_zorder() + 0.1,
    )
    _update_counts_text(ax, counts, label)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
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
    normed = _arrays.normalize_probability_rows(
        probs,
        zero_total_message=(
            "every row of probabilities must have a positive sum"
        ),
    )
    cls_arr = np.asarray(classes)
    if cls_arr.ndim != 1 or cls_arr.size != probs.shape[1]:
        raise ValueError(
            f"classes must be 1-D with length {probs.shape[1]}, "
            f"got shape {cls_arr.shape}"
        )
    if not pd.Index(cls_arr, dtype=object).is_unique:
        raise ValueError("classes must be distinct")
    return normed, cls_arr


def _validate_y_true(
    y_true: npt.ArrayLike, cls_arr: npt.NDArray[Any], n_rows: int
) -> npt.NDArray[np.intp]:
    """Maps ``y_true`` labels to ``cls_arr`` positions and checks them."""
    truth = np.atleast_1d(np.asarray(y_true, dtype=object))
    if truth.ndim != 1 or truth.size != n_rows:
        raise ValueError(
            f"y_true must have length {n_rows}, got shape {truth.shape}"
        )
    if pd.isna(truth).any():
        raise ValueError(
            "y_true contains missing labels (None or NaN); each label must be "
            "one of classes"
        )
    cls_index = pd.Index(cls_arr, dtype=object)
    codes = cls_index.get_indexer(pd.Index(truth, dtype=object))
    # Reject bool vs int confusion (e.g. False matching 0).
    for i, code in enumerate(codes):
        if code >= 0 and isinstance(truth[i], (bool, np.bool_)) != isinstance(
            cls_arr[code], (bool, np.bool_)
        ):
            codes[i] = -1
    outside = codes < 0
    if outside.any():
        found = list(dict.fromkeys(truth[outside].tolist()))
        raise ValueError(
            f"y_true has labels {found} outside classes {cls_arr.tolist()}"
        )
    return codes.astype(np.intp)


def _format_class_label(value: Any) -> str:
    """Formats a class label, omitting midnight times from dates."""
    if isinstance(value, np.datetime64):
        value = pd.Timestamp(value)
    return diagnostics._format_slice_label(value)  # noqa: SLF001 - shared helper.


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
    step curve on the same axis in a distinct color.

    Args:
        probabilities: Class probabilities, shape (n_objects, n_classes) or
            (n_classes,) for a single object. Rows are normalized to sum to 1.
        classes: Distinct class labels matching the columns, shape
            (n_classes,).
        ordered: If ``True``, overlay the cumulative probability (CDF) curve.
        y_true: Optional true class labels, shape (n_objects,) or a scalar for
            a single object, marked with a dashed vertical line. Every label
            must appear in ``classes``.
        indices: Integer row indices to plot; ``n_objects`` random rows if
            ``None``.
        n_objects: Number of random rows drawn when ``indices`` is ``None``.
        random_state: Seed for random row selection.
        axes: Axes to draw into (at least one per selected row); a new
            text-width constrained-layout grid of up to three columns if
            ``None``. Spare axes are hidden.

    Returns:
        Flattened array of axes.

    Raises:
        ValueError: If probabilities, classes, ``y_true``, ``indices``,
            ``n_objects``, or ``axes`` are invalid.
    """
    probs, cls_arr = _check_probabilities(probabilities, classes)
    chosen = diagnostics._rows_to_draw(  # noqa: SLF001 - shared helper.
        probs.shape[0], indices, n_objects, random_state
    )
    truth_codes: npt.NDArray[np.intp] | None = None
    if y_true is not None:
        truth_codes = _validate_y_true(y_true, cls_arr, probs.shape[0])

    created = axes is None
    flat_axes = diagnostics._panel_axes(  # noqa: SLF001 - shared helper.
        axes, chosen.size, layout="constrained"
    )
    positions = np.arange(cls_arr.size)
    labels = [_format_class_label(c) for c in cls_arr]
    tick_kwargs: dict[str, Any] = {"parse_math": False}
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
                color="C1",
                marker="o",
                markersize=3,
                lw=1.2,
                label="CDF",
            )
        if truth_codes is not None:
            ax.axvline(
                int(truth_codes[row]),
                color="k",
                ls="--",
                lw=0.8,
                label="truth",
            )
        ax.set_xticks(positions, labels, **tick_kwargs)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("class")
        ax.set_ylabel("probability")
    if ordered or truth_codes is not None:
        if created:
            handles, legend_labels = flat_axes[0].get_legend_handles_labels()
            flat_axes[0].figure.legend(
                handles,
                legend_labels,
                loc="outside upper center",
                ncol=len(legend_labels),
                frameon=False,
                fontsize="small",
            )
        else:
            flat_axes[0].legend(loc="best", fontsize="x-small")
    for ax in flat_axes[chosen.size :]:
        ax.set_visible(False)
    return flat_axes
