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

# The most panels in a row of a figure that plot_importance makes.
_MAX_COLUMNS = 3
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
    max_features: int | None = None,
    ax: mpl_axes.Axes | Sequence[mpl_axes.Axes] | None = None,
    fig: mpl_figure.Figure | None = None,
) -> ImportancePlot:
    """Draws each feature's importance as horizontal bars, a panel a metric.

    The numbers are those of :meth:`lazy.interp.Explanation.importance`,
    with the same ``metric``, ``signed`` and ``uncertainty``. Error bars
    show its interval when ``uncertainty`` is set. A new figure has a title
    that names the method, the stage and the features' levels, such as
    "Shapley values at the input, by column and patch", panels laid out in
    rows of at most three, and features labelled on the left of each row. Each
    panel's title names the metric, its units and whether the importance is
    signed or absolute.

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
        max_features: The most features to draw, the first of ``order``.
        ax: The axes to draw into: one axes for one metric, or one per
            metric; new axes if ``None``.
        fig: The figure to lay the panels out in, if ``ax`` is ``None``; a
            new figure if ``None``.

    Returns:
        The figure, its axes, the numbers drawn and a caption.

    Raises:
        ValueError: If ``metric`` names no metric of the explanation, or
            with ``uncertainty="method"`` for a method that keeps no error
            of its own.
    """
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
    frame = frame.loc[list(order)[:max_features]]
    if not axes:
        figure = fig if fig is not None else _figure(len(chosen), len(frame))
        axes = _grid(figure, len(chosen))
        stage = frame.attrs["stage"] or "the input"
        label = _METHOD_LABELS.get(frame.attrs["method"], frame.attrs["method"])
        figure.suptitle(f"{label} at {stage}{level}", color=_interp_style.INK)
    for one, axis in zip(chosen, axes, strict=True):
        _bars(axis, frame, one, signed=signed)
    return ImportancePlot(
        axes[0].figure, tuple(axes), frame, _caption(frame.attrs)
    )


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

    One panel spans a column, and more span the text. Each row of panels
    is tall enough for one bar a feature.

    Args:
        n_panels: The number of panels.
        n_features: The number of bars in each panel.

    Returns:
        The figure, with a constrained layout.
    """
    width, _ = style.figsize("column" if n_panels == 1 else "text")
    n_rows = math.ceil(n_panels / _MAX_COLUMNS)
    row_height = max(
        style.GOLDEN * width / _MAX_COLUMNS, 0.8 + 0.18 * n_features
    )
    return plt.figure(
        figsize=(width, 0.3 + n_rows * row_height), layout="constrained"
    )


def _grid(figure: mpl_figure.Figure, n_panels: int) -> list[mpl_axes.Axes]:
    """Lays out one axes per panel, in rows of at most three.

    The axes share the features' axis, so the features are labelled on the
    left of each row only.

    Args:
        figure: The figure to lay them out in.
        n_panels: The number of panels.

    Returns:
        The axes, by rows.
    """
    n_columns = min(n_panels, _MAX_COLUMNS)
    grid = figure.subplots(
        math.ceil(n_panels / n_columns), n_columns, sharey=True, squeeze=False
    )
    for spare in grid.flat[n_panels:]:
        spare.remove()
    return list(grid.flat[:n_panels])


def _bars(
    ax: mpl_axes.Axes,
    frame: pd.DataFrame,
    metric: interp.Metric,
    *,
    signed: bool,
) -> None:
    """Draws one metric's importances as bars, the first feature on top.

    Args:
        ax: The axes to draw into.
        frame: The importances drawn, as :func:`plot_importance` holds them.
        metric: The metric of this panel.
        signed: Whether the importances are signed.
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
    attribution = "attribution" if signed else "|attribution|"
    ax.set_xlabel(
        f"mean {attribution} ({metric.units})",
        color=_interp_style.INK_SECONDARY,
    )
    sign = "signed" if signed else "absolute"
    ax.set_title(
        f"{metric.label} ({metric.units}), {sign}",
        color=_interp_style.INK,
    )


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


def _caption(attrs: Mapping[typing.Any, typing.Any]) -> str:
    """What the bars and their error bars are.

    Args:
        attrs: The ``attrs`` of the table of importances.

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
    return caption
