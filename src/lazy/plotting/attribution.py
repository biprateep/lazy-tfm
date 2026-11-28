# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Figures of the attributions of :func:`lazy.interp.explain`.

Each figure draws numbers that :class:`lazy.interp.Explanation` computes, and
returns them with the matplotlib objects, so that the table, the figure and
the user see the same values. A figure draws one panel per metric, with one
order of the features shared across the panels, and its titles and caption
state the method, the stage, the level of the features, the metric, the sign
and the source of any error bars. Each metric keeps one colour in every
figure, and the axes recede behind the bars::

    from lazy import plotting

    plotting.use_style()
    drawn = plotting.plot_importance(
        explanation, ["cde_loss", "nll"], uncertainty="bootstrap"
    )
    drawn.figure.savefig("importance.pdf")
    print(drawn.caption)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import math
import numbers
import typing

from matplotlib import axes as mpl_axes
from matplotlib import figure as mpl_figure
from matplotlib import ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lazy.plotting import _interp_style
from lazy.plotting import style

if typing.TYPE_CHECKING:
    from lazy import interp

__all__ = ["ImportancePlot", "plot_importance"]

_METHOD_LABELS = {
    "shapley": "Shapley values",
    "loco": "Leave one covariate out",
    "permutation": "Permutation importance",
    "gradient": "Gradient times input",
    "integrated_gradients": "Integrated gradients",
}

# The ratio of the largest bar to the next above which "auto" draws a
# panel on a symmetric log scale.
_DOMINANCE = 10.0
_SCALES = ("auto", "linear", "symlog")
# The thickness of a bar, as a fraction of a row: the rest is air between
# the bars.
_BAR_HEIGHT = 0.62


@dataclasses.dataclass
class ImportancePlot:
    """A figure of importances, with the numbers it draws.

    Attributes:
        figure: The figure, or the subfigure, of the axes.
        axes: One axes per metric, in the order of the metrics.
        importance: The numbers drawn: the table of
            :meth:`lazy.interp.Explanation.importance`, with the features
            drawn as rows, from the top bar to the bottom one.
        caption: What the bars and the error bars are, in a sentence or
            two, for the figure's caption.
    """

    figure: mpl_figure.Figure | mpl_figure.SubFigure
    axes: tuple[mpl_axes.Axes, ...]
    importance: pd.DataFrame
    caption: str


def plot_importance(
    explanation: interp.Explanation,
    metric: str | Sequence[str] | None = None,
    *,
    signed: bool = True,
    uncertainty: str | None = None,
    n_resamples: int = 2000,
    seed: int = 0,
    interval: tuple[float, float] = (0.16, 0.84),
    order: Sequence[str] | None = None,
    max_features: int | None = 15,
    hide_zeros: bool = True,
    scale: str = "auto",
    ax: mpl_axes.Axes | Sequence[mpl_axes.Axes] | None = None,
    fig: mpl_figure.Figure | None = None,
) -> ImportancePlot:
    """Draws each feature's importance as horizontal bars, a panel a metric.

    The numbers are those of :meth:`lazy.interp.Explanation.importance`,
    with the same ``metric``, ``signed`` and ``uncertainty``. Error bars
    show its interval when ``uncertainty`` is set. A new figure has a title
    that names the method, the stage, the features' levels and the sign,
    such as "Shapley values at the input, by column: mean attribution", its
    panels in one row, and the features labelled on the left of the row.
    Each panel's title names the metric, and its axis the units.

    Args:
        explanation: The attributions to draw.
        metric: The name of one of the explanation's metrics, or a list of
            them, one panel each; ``None`` for every metric.
        signed: Whether to draw the mean attribution (``True``) or the mean
            absolute attribution (``False``), for every metric.
        uncertainty: ``None`` for no error bars, ``"bootstrap"`` or
            ``"method"``, as :meth:`~lazy.interp.Explanation.importance`
            takes it.
        n_resamples: The bootstrap's resamples.
        seed: The seed of the bootstrap's resamples.
        interval: The quantiles of the bootstrap's interval.
        order: The features to draw, from the top bar down, each once; by
            default every feature, by the absolute importance of the first
            metric, the largest on top.
        max_features: The most features to draw, the first of ``order``;
            ``None`` for all. The caption counts those left out.
        hide_zeros: Whether to leave out the features whose importance,
            and interval, is exactly zero in every metric drawn, such as a
            constant column; the caption counts them.
        scale: The scale of each panel's values: ``"linear"``,
            ``"symlog"`` (linear up to the second-largest bar, logarithmic
            beyond), or ``"auto"``, which is ``"symlog"`` in a panel whose
            largest bar is over ten times the next and ``"linear"``
            otherwise. The axis label and the caption state a log scale.
        ax: The axes to draw into: one axes for one metric, or one per
            metric; new axes if ``None``.
        fig: The figure to lay the panels out in, if ``ax`` is ``None``; a
            new figure if ``None``.

    Returns:
        The figure, its axes, the numbers drawn and a caption.

    Raises:
        ValueError: If ``metric`` names no metric of the explanation, if
            ``scale`` is not one of the scales, or with
            ``uncertainty="method"`` for a method that keeps no error of
            its own.
    """
    if scale not in _SCALES:
        raise ValueError(f"scale must be one of {_SCALES}: {scale=}")
    if ax is not None and fig is not None:
        raise ValueError("pass ax or fig, not both")
    if max_features is not None and (
        not isinstance(max_features, numbers.Integral)
        or isinstance(max_features, bool)
        or max_features < 1
    ):
        raise ValueError(
            f"max_features must be a positive integer: {max_features=}"
        )
    _check_order(order, explanation.feature_names)
    frame = explanation.importance(
        metric,
        signed=signed,
        uncertainty=uncertainty,
        n_resamples=n_resamples,
        seed=seed,
        interval=interval,
    )
    chosen = frame.attrs["metrics"]
    axes = _axes(len(chosen), ax)
    if order is None:
        first = frame[chosen[0].name].abs()
        order = first.sort_values(ascending=False, kind="stable").index
    level = _level(frame.attrs["levels"])
    order = list(order)
    drawn = frame.select_dtypes("number").to_numpy()
    zero = set(frame.index[(drawn == 0).all(axis=1)]) if hide_zeros else set()
    kept = [name for name in order if name not in zero]
    shown = kept[:max_features]
    hidden = (len(order) - len(kept), len(kept) - len(shown))
    frame = frame.loc[shown]
    if not axes:
        figure = fig if fig is not None else _figure(len(chosen), len(frame))
        axes = list(
            figure.subplots(1, len(chosen), sharey=True, squeeze=False)[0]
        )
        stage = frame.attrs["stage"] or "the input"
        label = _METHOD_LABELS.get(frame.attrs["method"], frame.attrs["method"])
        kind = "attribution" if signed else "absolute attribution"
        figure.suptitle(
            f"{label} at {stage}{level}: mean {kind}",
            color=_interp_style.INK,
            x=0.0,
            ha="left",
            fontweight="bold",
        )
    logs = [
        _bars(axis, frame, one, scale=scale)
        for one, axis in zip(chosen, axes, strict=True)
    ]
    for axis in axes[1:]:
        axis.tick_params(axis="y", labelleft=False)
    caption = _caption(frame.attrs, hidden, any(logs))
    return ImportancePlot(axes[0].figure, tuple(axes), frame, caption)


def _level(levels: Sequence[str]) -> str:
    """The granularity of an explanation's features, for a title.

    Args:
        levels: Each feature's level, as ``Explanation.levels`` gives it.

    Returns:
        ``", by column"``, or ``", by column and patch"`` for several
        levels, in the order they first appear; empty with no levels.
    """
    distinct = list(dict.fromkeys(levels))
    if not distinct:
        return ""
    if len(distinct) == 1:
        return f", by {distinct[0]}"
    return f", by {', '.join(distinct[:-1])} and {distinct[-1]}"


def _check_order(order: Sequence[str] | None, features: Sequence[str]) -> None:
    """Checks ``order`` of :func:`plot_importance`.

    Args:
        order: The features to draw, or ``None``.
        features: The explanation's features.

    Raises:
        ValueError: If ``order`` is a string, is empty, repeats a feature or
            names one that is not among ``features``.
    """
    if order is None:
        return
    if isinstance(order, str) or not len(order):
        raise ValueError(f"order must be a list of features: {order=}")
    order = list(order)
    unknown = [name for name in order if name not in features]
    if unknown or len(set(order)) < len(order):
        raise ValueError(
            f"order must name distinct features of {list(features)}: "
            f"{unknown=}, {order=}"
        )


def _axes(
    n_panels: int, ax: mpl_axes.Axes | Sequence[mpl_axes.Axes] | None
) -> list[mpl_axes.Axes]:
    """The axes given for the panels, checked.

    Args:
        n_panels: The number of panels, one per metric.
        ax: An axes, a sequence of axes, or ``None``.

    Returns:
        One axes per panel, or none if ``ax`` is ``None``.

    Raises:
        ValueError: If ``ax`` does not hold one axes per panel.
    """
    if ax is None:
        return []
    axes = [ax] if isinstance(ax, mpl_axes.Axes) else list(ax)
    if len(axes) != n_panels:
        raise ValueError(
            f"ax must hold one axes per metric, {n_panels}: {len(axes)=}; "
            f"or pass fig=, or neither"
        )
    return axes


def _figure(n_panels: int, n_features: int) -> mpl_figure.Figure:
    """A new figure sized for the panels.

    One panel spans a column, and more span the text, in one row tall
    enough for one bar a feature.

    Args:
        n_panels: The number of panels.
        n_features: The number of bars in each panel.

    Returns:
        The figure, with a constrained layout.
    """
    width, _ = style.figsize("column" if n_panels == 1 else "text")
    height = max(
        style.GOLDEN * width / max(n_panels, 2), 0.9 + 0.2 * n_features
    )
    return plt.figure(figsize=(width, height), layout="constrained")


def _bars(
    ax: mpl_axes.Axes,
    frame: pd.DataFrame,
    metric: interp.Metric,
    *,
    scale: str,
) -> bool:
    """Draws one metric's importances as bars, the first feature on top.

    Args:
        ax: The axes to draw into.
        frame: The importances drawn, as :func:`plot_importance` holds them.
        metric: The metric of this panel.
        scale: ``scale`` of :func:`plot_importance`.

    Returns:
        Whether the panel is on a symmetric log scale.
    """
    positions = np.arange(len(frame))[::-1]
    values = frame[metric.name].to_numpy()
    error = None
    if frame.attrs["uncertainty"] is not None:
        bounds = frame[[f"{metric.name}_lower", f"{metric.name}_upper"]]
        # A percentile interval need not hold its point; draw it from the
        # point outwards then, rather than fail on a negative length.
        error = np.abs(bounds.to_numpy().T - values)
    ax.barh(
        positions,
        values,
        height=_BAR_HEIGHT,
        color=_interp_style.METRIC_COLORS[metric.name],
        linewidth=0,
        xerr=error,
        error_kw={
            "ecolor": _interp_style.ERROR,
            "elinewidth": 0.9,
            "capsize": 0,
        },
    )
    low, high = values.min(), values.max()
    if error is not None:
        low, high = (values - error[0]).min(), (values + error[1]).max()
    # Bars of one sign grow from the edge of the panel, with no margin
    # before zero.
    if low >= 0:
        ax.set_xlim(left=0.0)
    elif high <= 0:
        ax.set_xlim(right=0.0)
    ax.axvline(0.0, color=_interp_style.BASELINE, lw=0.8, zorder=2.5)
    ax.set_yticks(positions, frame.index)
    _quiet_axes(ax)
    sizes = np.sort(np.abs(values))[::-1]
    log = scale == "symlog" or (
        scale == "auto"
        and len(sizes) > 1
        and sizes[1] > 0
        and sizes[0] > _DOMINANCE * sizes[1]
    )
    if log:
        second = sizes[1] if len(sizes) > 1 and sizes[1] > 0 else sizes[0]
        ax.set_xscale("symlog", linthresh=second or 1.0, linscale=1.0)
        _decade_ticks(ax, second or 1.0)
    ax.set_xlabel(
        metric.units + ("\n(symlog)" if log else ""),
        color=_interp_style.INK_SECONDARY,
    )
    ax.set_title(
        metric.label, color=_interp_style.INK, loc="left", fontsize="medium"
    )
    return bool(log)


def _decade_ticks(ax: mpl_axes.Axes, linthresh: float) -> None:
    """Ticks a symlog axis at zero and at the decades past its linear range.

    Matplotlib's default ticks of a symlog axis crowd its linear range,
    where their labels overlap.

    Args:
        ax: The axes of a panel on a symmetric log scale.
        linthresh: The half-width of its linear range.
    """
    low, high = ax.get_xlim()
    top = max(abs(low), abs(high))
    first = math.ceil(math.log10(linthresh))
    decades = 10.0 ** np.arange(first, math.floor(math.log10(top)) + 1)
    if not decades.size:
        decades = np.array([10.0**first])
    ticks = [-d for d in decades[::-1] if -d >= low] + [0.0]
    ticks += [d for d in decades if d <= high]
    ax.set_xticks(ticks)
    ax.xaxis.set_minor_locator(ticker.NullLocator())


def _quiet_axes(ax: mpl_axes.Axes) -> None:
    """Makes the axes recede behind the bars.

    A hairline grid marks the values, the features' axis has no line and no
    ticks, and the values' axis keeps a thin line and short ticks.

    Args:
        ax: The axes of a panel.
    """
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set(color=_interp_style.BASELINE, linewidth=0.6)
    ax.grid(axis="x", color=_interp_style.GRID, linewidth=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(
        axis="x",
        which="both",
        top=False,
        direction="out",
        length=3,
        width=0.6,
        color=_interp_style.BASELINE,
        labelcolor=_interp_style.INK_SECONDARY,
    )
    ax.tick_params(
        axis="y",
        which="both",
        left=False,
        right=False,
        pad=3,
        labelcolor=_interp_style.INK,
    )


def _caption(
    attrs: Mapping[typing.Any, typing.Any],
    hidden: tuple[int, int],
    log: bool,
) -> str:
    """What the bars and their error bars are, and what is not drawn.

    Args:
        attrs: The ``attrs`` of the table of importances.
        hidden: The features left out: with no effect, and beyond
            ``max_features``.
        log: Whether a panel is on a symmetric log scale.

    Returns:
        A caption of one or two sentences.
    """
    rows = f"the {attrs['n_rows']:,} explained rows"
    kind = "attribution" if attrs["signed"] else "absolute attribution"
    caption = f"Bars: each feature's mean {kind} over {rows}."
    if attrs["uncertainty"] == "bootstrap":
        lower, upper = (f"{100 * one:g}" for one in attrs["interval"])
        caption += (
            f" Error bars: the {lower}–{upper}% bootstrap interval over "
            f"{rows}, {attrs['n_resamples']:,} resamples."
        )
    exact = attrs.get("exact")
    if exact is not None:
        caption += (
            " Each coalition refit the whole model, any steps included."
            if exact
            else " Each coalition refit the final model alone; the"
            " pipeline's steps, any reducer included, stayed as fitted."
        )
    zero, beyond = hidden
    if zero or beyond:
        parts = [f"{zero:,} with no effect"] if zero else []
        parts += [f"{beyond:,} smaller ones"] if beyond else []
        caption += f" Not shown: {' and '.join(parts)}."
    if log:
        caption += (
            " A symlog axis is linear up to the panel's second-largest bar"
            " and logarithmic beyond."
        )
    return caption
