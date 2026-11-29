# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""A card of one explained row's attributions, by group of columns.

:func:`plot_row` draws, for one row of :func:`lazy.interp.explain`, the
sum of its attributions over each group of source columns, such as each
modality, then a panel per group that draws its columns' inputs coloured
by their attributions: an image under a heat map, a series as a line, a
text's tokenizer pieces in shaded boxes and a table's columns as bars::

    from lazy import plotting

    drawn = plotting.plot_row(explanation, 12, X=X_test, model=model)
    drawn.figure.savefig("row_12.pdf")
    print(drawn.caption)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import math
import numbers
import os
import pathlib
import typing

import matplotlib as mpl
from matplotlib import axes as mpl_axes
from matplotlib import cm
from matplotlib import collections as mpl_collections
from matplotlib import colors
from matplotlib import figure as mpl_figure
from matplotlib import font_manager
from matplotlib import text as mpl_text
from matplotlib import textpath
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from PIL import Image

from lazy import image as image_lib
from lazy import interp
from lazy.plotting import _interp_style
from lazy.plotting import attribution
from lazy.plotting import style

__all__ = ["RowPlot", "plot_row"]

# The modalities whose columns hold items that a panel draws, in the
# order of their panels.
_ITEMS = ("image", "time", "text")
# The hatch of a negative bar.
_HATCH = "////"
# The share of an image's pixels whose share of its absolute attribution a
# panel's second title line gives.
_TOP_SHARE = 0.1
# The thickness of a bar, as a fraction of a row.
_BAR_HEIGHT = 0.62
# The half-height of a summary bar's tick at the net, as a fraction of a
# row.
_TICK = 0.38
# The font size of a text's pieces, and the gap between their boxes and
# the box's padding, in points.
_PIECE_SIZE = 10.0
_PIECE_GAP = 4.0
_PIECE_PAD = 3.0
# The space from the bottom of a line of pieces' text to the top of the
# next's, which holds the boxes' padding and the values, in points.
_LINE_GAP = 2 * _PIECE_PAD + 15.0
# The share of a panel's estimated width that a text's lines fill; the
# estimate already leaves out the labels and margins of the row.
_TEXT_SHARE = 1.0
# The heights of a panel's title of two lines and of a colour bar under
# it, in inches.
_TITLE_HEIGHT = 0.5
_BAR_ROOM = 0.45
# The longest text a bar's label shows of a value.
_LONGEST_VALUE = 16
# The suffixes of the image files that a column of paths holds.
_IMAGE_SUFFIXES = frozenset(
    (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp")
)


@dataclasses.dataclass
class RowPlot:
    """A card of one explained row's attributions, with the numbers drawn.

    Attributes:
        figure: The figure, or the subfigure, of the axes.
        axes: The summary's axes.
        panels: Each panel's axes, by its group, or by its column for a
            group of several columns of items, a panel each, in the order
            drawn; empty when ``ax`` was given.
        summary: The numbers the summary draws: a row per group, from the
            top bar down, with the columns ``positive`` (the sum of the
            row's positive attributions to the group's features),
            ``negative`` (of its negative ones), ``net`` (of all),
            ``absolute`` (of their absolute values), in the metric's units,
            and ``n_columns``.
        caption: What the bars, ticks and panels are, in a few sentences,
            for the figure's caption.
    """

    figure: mpl_figure.Figure | mpl_figure.SubFigure
    axes: mpl_axes.Axes
    panels: Mapping[str, mpl_axes.Axes]
    summary: pd.DataFrame
    caption: str


@dataclasses.dataclass
class _Panel:
    """What one panel of a card draws.

    Attributes:
        key: The panel's name in :attr:`RowPlot.panels`.
        kind: ``"image"``, ``"time"``, ``"text"`` or ``"bars"``.
        title: The first line of its title.
        index: The positions of its features in the column level.
        source: The column of items it draws; ``None`` for bars.
        values: The attributions to the column's elements for the row:
            an image's pixels, shape (height, width, ...), a series' or a
            text's positions, shape (length,); ``None`` if there are none.
        names: The names of the features that ``expand`` opened the
            column into, whose attributions ``values`` then holds, shape
            (n_features,); ``None`` for elements of ``item_values``.
        item: The row's item from ``X``; ``None`` without it.
        pieces: A text's tokenizer pieces, with ``values`` theirs;
            ``None`` without the model's tokenizer or the text.
        lines: The pieces' positions on each line of a text panel.
        order: The positions in ``index`` of the features that a panel of
            bars draws, from the top bar down.
        labels: Their labels.
        note: Why an item has no ``values``, for its title; ``""`` for
            the default reason.
    """

    key: str
    kind: str
    title: str
    index: list[int]
    source: str | None = None
    values: npt.NDArray[np.float64] | None = None
    names: list[str] | None = None
    item: typing.Any = None
    pieces: list[str] | None = None
    lines: list[list[int]] = dataclasses.field(default_factory=list)
    order: list[int] = dataclasses.field(default_factory=list)
    labels: list[str] = dataclasses.field(default_factory=list)
    note: str = ""


@mpl.rc_context(_interp_style.RC_PARAMS)
def plot_row(  # noqa: GS030 - scikit-learn's X.
    explanation: interp.Explanation,
    row: int,
    metric: str | None = None,
    *,
    X: pd.DataFrame | None = None,
    model: typing.Any = None,
    groups: str | Mapping[str, Sequence[str]] = "modality",
    signed: bool = True,
    max_features: int = 8,
    patch: int | None = 10,
    ax: mpl_axes.Axes | None = None,
    fig: mpl_figure.Figure | mpl_figure.SubFigure | None = None,
) -> RowPlot:
    """Draws one explained row's attributions as a card, by group.

    The top panel, the summary, draws a row per group of source columns,
    in the order of their absolute attributions summed, the largest on
    top. With ``signed``, a solid bar to the right of zero is the sum of
    the group's positive attributions for the row, a hatched bar to the
    left the sum of its negative ones, and a dark tick their net sum;
    without, a solid bar is the sum of their absolute values. It takes the
    column level, the explanation's ``columns`` when ``expand`` opened a
    column, and its scale is ``"auto"`` as in
    :func:`~lazy.plotting.plot_importance`.

    Below, in two columns, a panel per group draws its columns, each with
    its own colour scale, centred at zero when ``signed``:

    * a column of images: the row's image in grey under its attributions,
      summed over the channels and into square patches of ``patch``
      pixels, from a gradient method's ``item_values``, or under the
      patches or elements that ``expand`` opened it into;
    * a column of series: the row's series as a line coloured point by
      point by its attributions, the last ``k`` positions of
      ``item_values`` for a series of length ``k``, as a series' encoder
      pads on the left;
    * a column of texts: the pieces that the model's tokenizer splits the
      text into, each in a box shaded by its attribution, with its value
      under it; the prefix and the special tokens, which get none, are
      left out;
    * any other group: a bar per column of the ``max_features`` of
      largest absolute attribution, labelled with the row's value,
      negative ones hatched.

    A group whose columns are all items of one modality gets a panel per
    column. A column of items with no attributions below the column, as a
    removal method gives without ``expand``, draws its item alone. Without
    ``X``, the panels draw the attributions alone: heat maps on the grid
    of the patches, and series and texts as bars by position. The title
    names the row by its label in the index of ``X``, or by its position
    without ``X``. The text takes the fonts of the attribution figures.

    Args:
        explanation: The attributions, of :func:`lazy.interp.explain`.
        row: The position of the explained row to draw.
        metric: The name of one of the explanation's metrics; ``None`` for
            the first.
        X: The explained rows, in the order explained, as a table with the
            source columns; ``None`` to draw without the inputs.
        model: The fitted model explained, whose text encoders split a
            text into the tokens of its attributions, through their
            ``token_spans``; ``None`` to draw texts by token position. It
            also gives the modalities of an explanation that does not
            record them.
        groups: ``"modality"``, a group per modality of the columns'
            encoders and ``"tabular"`` for the others, from the
            explanation's ``modalities``, else from ``model``, else from
            the items: a column of ``item_values`` with two or more axes
            per item, or of arrays of two or more axes in ``X``, is an
            image, one of strings a text and one of other arrays a series.
            Or ``{group: source columns}``, as :func:`lazy.interp.explain`
            takes them, a feature in no group a group of its own.
        signed: Whether to draw the attributions with their sign (``True``)
            or their absolute values (``False``).
        max_features: The most columns a panel of bars draws.
        patch: The side of the square patches, in pixels, that an image's
            attributions from ``item_values`` are summed into; ``None``
            for each pixel.
        ax: The axes to draw the summary alone into; ``None`` for a new
            card.
        fig: The figure, or subfigure, to lay the card out in; ``None`` for
            a new figure.

    Returns:
        The figure, the summary's and the panels' axes, the summary's
        numbers and a caption.

    Raises:
        ValueError: If ``row`` is not an explained row, ``metric`` names no
            metric of the explanation, ``X`` is not a table of the
            explained rows, ``groups`` is neither ``"modality"`` nor a
            mapping of the column level's source columns, each in one
            group, ``max_features`` or ``patch`` is not a positive
            integer, both ``ax`` and ``fig`` are given, or an item does
            not fit its attributions.
    """
    n_rows = explanation.values.shape[1]
    attribution._check_row("row", row, n_rows)  # noqa: SLF001 - one check.
    position = interp._metric_index(explanation.metrics, metric)  # noqa: SLF001 - as importance chooses it.
    chosen = explanation.metrics[position]
    if max_features is None:
        raise ValueError("max_features must be a positive integer: None")
    attribution._check_most("max_features", max_features)  # noqa: SLF001 - one check.
    attribution._check_most("patch", patch)  # noqa: SLF001 - one check.
    if ax is not None and fig is not None:
        raise ValueError("pass ax or fig, not both")
    if X is not None and not (isinstance(X, pd.DataFrame) and len(X) == n_rows):
        raise ValueError(
            f"X must be a table of the {n_rows} explained rows, in order:"
            f" {type(X).__name__} of {len(X)} rows"
        )
    top = explanation if explanation.columns is None else explanation.columns
    values = top.values[position, row]
    sources = attribution._sources(top)  # noqa: SLF001 - one reading.
    modalities = _modalities(explanation, model, X)
    members = _groups(groups, top.feature_names, sources, modalities)
    summary = _summary(members, values)
    colour = _interp_style.METRIC_COLORS.get(
        chosen.name, _interp_style.CATEGORICAL[0]
    )
    words = ("helps", "hurts") if chosen.directed else ("raises", "lowers")
    labels = {
        str(group): f"{group} ({count} column{'s' if count > 1 else ''})"
        for group, count in summary["n_columns"].items()
    }
    panels: dict[str, mpl_axes.Axes] = {}
    if ax is not None:
        log = _summary_bars(ax, summary, labels, chosen, colour, signed, words)
        caption = _caption(chosen, signed, log, words, [], X is not None)
        return RowPlot(ax.figure, ax, panels, summary, caption)
    planned = _plan(
        members,
        summary,
        labels,
        values,
        explanation,
        sources,
        modalities,
        position,
        row,
        X,
        model,
        signed,
    )
    for one in planned:
        if one.kind == "bars":
            own = np.abs(values[one.index])
            one.order = list(np.argsort(-own, kind="stable")[:max_features])
            one.labels = [
                _labelled(top.feature_names[one.index[k]], X, row)
                for k in one.order
            ]
    width = style.TEXT_WIDTH
    panel_width = width / 2 - 0.3
    for k, one in enumerate(planned):
        if one.kind == "text" and one.pieces is not None:
            pair = planned[k - k % 2 : k - k % 2 + 2]
            one.lines = _wrap(one, _text_width(pair, width))
    heights = [_height(one, panel_width) for one in planned]
    rows = [max(heights[k : k + 2]) for k in range(0, len(planned), 2)]
    summary_height = 0.9 + 0.3 * len(summary)
    figure = fig or plt.figure(
        figsize=(width, summary_height + sum(rows)), layout="constrained"
    )
    grid = figure.add_gridspec(
        1 + len(rows), 2, height_ratios=[summary_height, *rows]
    )
    axes = figure.add_subplot(grid[0, :])
    log = _summary_bars(axes, summary, labels, chosen, colour, signed, words)
    # Each row of panels is a grid of its own, so that the long labels of
    # a panel of bars do not narrow the panel above or below it.
    cells = [grid[1 + r, :].subgridspec(1, 2) for r in range(len(rows))]
    cropped = False
    for k, one in enumerate(planned):
        panel = figure.add_subplot(cells[k // 2][0, k % 2])
        panels[one.key] = panel
        cropped |= _draw(
            panel,
            one,
            values,
            chosen,
            colour,
            signed,
            patch,
        )
    stage = explanation.stage or "the input"
    method = attribution._METHOD_LABELS.get(  # noqa: SLF001 - shared labels.
        explanation.method, explanation.method
    )
    truth = (
        ""
        if explanation.y is None
        else f" (true value {explanation.y[row]:.3g})"
    )
    pooled = (
        ""
        if explanation.n_members is None
        else f" (ensemble of {explanation.n_members})"
    )
    name = row if X is None else X.index[row]
    figure.suptitle(
        f"Explained row {name}{truth}: {method}{pooled} at {stage},"
        f" {chosen.label}",
        color=_interp_style.INK,
        x=0.0,
        ha="left",
        fontweight="bold",
    )
    caption = _caption(chosen, signed, log, words, planned, X is not None)
    caption += _groups_caption(groups, cropped)
    return RowPlot(figure, axes, panels, summary, caption)


def _modalities(
    explanation: interp.Explanation,
    model: typing.Any,
    X: pd.DataFrame | None,
) -> dict[str, str]:
    """The modality of each column of items.

    Args:
        explanation: The attributions.
        model: ``model`` of :func:`plot_row`.
        X: ``X`` of :func:`plot_row`.

    Returns:
        ``{column: modality}``: the explanation's ``modalities``; else
        those of the model's encoders; else, for each column of
        ``item_values`` or of arrays or strings in ``X``, ``"image"`` for
        items of two or more axes, ``"text"`` for strings and ``"time"``
        otherwise.
    """
    if explanation.modalities is not None:
        return dict(explanation.modalities)
    if model is not None:
        encoder_of = interp._encoders(interp._members(model)[0][1])  # noqa: SLF001 - the encoders as explain reads them.
        return {column: one.modality for column, one in encoder_of.items()}
    found = {
        column: "image" if np.ndim(held) >= 4 else "time"
        for column, held in (explanation.item_values or {}).items()
    }
    found.update(_item_kinds(X))
    return found


def _item_kinds(X: pd.DataFrame | None) -> dict[str, str]:
    """The modality of each column of items of a table, from its first row.

    Args:
        X: The table, or ``None``.

    Returns:
        ``{column: modality}`` for each column whose first value is an
        item: ``"image"`` for an array of two or more axes, a Pillow
        image, a path or a string that names an image file; ``"text"``
        for any other string; ``"time"`` for any other array or list.
    """
    found = {}
    for name, first in ({} if X is None else X.iloc[0]).items():
        if isinstance(first, Image.Image | os.PathLike) or (
            isinstance(first, str)
            and pathlib.PurePath(first).suffix.lower() in _IMAGE_SUFFIXES
        ):
            found[str(name)] = "image"
        elif isinstance(first, str):
            found[str(name)] = "text"
        elif isinstance(first, np.ndarray | list):
            found[str(name)] = "image" if np.ndim(first) >= 2 else "time"
    return found


def _pixels(item: typing.Any) -> npt.NDArray[np.float64]:
    """An image item's pixels.

    Args:
        item: An array, a Pillow image, or the path of an image file.

    Returns:
        Its pixels, shape (height, width, ...), a file or a Pillow image
        read as RGB unless it is one band of more than 8 bits.
    """
    read = image_lib._read(item, image_lib._rgb)  # noqa: SLF001 - one reading of an image.
    return np.asarray(read, dtype=float)


def _groups(
    groups: str | Mapping[str, Sequence[str]],
    features: Sequence[str],
    sources: Sequence[str],
    modalities: Mapping[str, str],
) -> dict[str, list[int]]:
    """The column level's features of each group.

    Args:
        groups: ``groups`` of :func:`plot_row`.
        features: The column level's features.
        sources: Their source columns.
        modalities: The modality of each column of items.

    Returns:
        ``{group: positions of its features}``, in the order of each
        group's first feature.

    Raises:
        ValueError: If ``groups`` is neither ``"modality"`` nor a mapping
            of source columns of the column level, each in one group.
    """
    if isinstance(groups, str):
        if groups != "modality":
            raise ValueError(
                f"groups must be 'modality' or {{group: columns}}: {groups=}"
            )
        group_of = {
            source: modalities.get(source, "tabular") for source in sources
        }
    elif isinstance(groups, Mapping):
        group_of = {}
        for group, columns in groups.items():
            if isinstance(columns, str):
                raise ValueError(
                    f"groups[{group!r}] must be a list of columns: {columns=}"
                )
            for column in columns:
                if column not in sources or column in group_of:
                    raise ValueError(
                        f"groups[{group!r}] must name source columns of the"
                        f" column level, {list(dict.fromkeys(sources))}, each"
                        f" in one group: {column!r}"
                    )
                group_of[column] = str(group)
    else:
        raise ValueError(
            f"groups must be 'modality' or {{group: columns}}: {groups=}"
        )
    members: dict[str, list[int]] = {}
    for k, (name, source) in enumerate(zip(features, sources, strict=True)):
        members.setdefault(group_of.get(source, name), []).append(k)
    return members


def _summary(
    members: Mapping[str, list[int]], values: npt.NDArray[np.float64]
) -> pd.DataFrame:
    """The sums of each group's attributions, largest absolute sum first.

    Args:
        members: The features of each group, as :func:`_groups` gives them.
        values: The row's attributions to the column level's features,
            shape (n_features,).

    Returns:
        :attr:`RowPlot.summary`.
    """
    rows = {}
    for group, index in members.items():
        own = values[index]
        rows[group] = {
            "positive": own[own > 0].sum(),
            "negative": own[own < 0].sum(),
            "net": own.sum(),
            "absolute": np.abs(own).sum(),
            "n_columns": len(index),
        }
    frame = pd.DataFrame.from_dict(rows, orient="index")
    return frame.sort_values("absolute", ascending=False, kind="stable")


def _split_bars(
    ax: mpl_axes.Axes,
    positions: npt.NDArray[np.float64],
    positive: npt.NDArray[np.float64],
    negative: npt.NDArray[np.float64],
    colour: str,
) -> None:
    """Draws positive sums as solid bars and negative ones as hatched bars.

    Args:
        ax: The axes to draw into.
        positions: Each bar's row, shape (n,).
        positive: The bars to the right of zero, shape (n,).
        negative: The bars to the left of zero, shape (n,).
        colour: The metric's colour.
    """
    ax.barh(positions, positive, height=_BAR_HEIGHT, color=colour, lw=0)
    ax.barh(
        positions,
        negative,
        height=_BAR_HEIGHT,
        facecolor="white",
        edgecolor=colour,
        hatch=_HATCH,
        linewidth=0.8,
        gid="negative",
    )


def _value_axis(
    ax: mpl_axes.Axes,
    reach: npt.NDArray[np.float64],
    low: float,
    high: float,
    units: str,
) -> bool:
    """Sets a panel of horizontal bars' scale, limits, zero line and label.

    Args:
        ax: The axes of the panel.
        reach: How far each bar reaches from zero, shape (n,).
        low: The lowest value drawn.
        high: The highest value drawn.
        units: The label of the values' axis.

    Returns:
        Whether the panel is on a symmetric log scale.
    """
    log, linthresh = attribution._log_scale(reach, "bar", "auto")  # noqa: SLF001 - one scale for the figures.
    if log:
        ax.set_xscale("symlog", linthresh=linthresh, linscale=1.0)
    if low >= 0:
        ax.set_xlim(left=0.0)
    elif high <= 0:
        ax.set_xlim(right=0.0)
    ax.axvline(0.0, color=_interp_style.BASELINE, lw=0.8, zorder=2.5)
    attribution._quiet_axes(ax)  # noqa: SLF001 - one look for the figures.
    if log:
        attribution._decade_ticks(ax, linthresh)  # noqa: SLF001 - see above.
    ax.set_xlabel(
        units + ("\n(symlog)" if log else ""),
        color=_interp_style.INK_SECONDARY,
        fontsize="small",
    )
    return log


def _summary_bars(
    ax: mpl_axes.Axes,
    summary: pd.DataFrame,
    labels: Mapping[str, str],
    metric: interp.Metric,
    colour: str,
    signed: bool,
    words: tuple[str, str],
) -> bool:
    """Draws the summary: a row of bars per group, the first on top.

    Args:
        ax: The axes to draw into.
        summary: :attr:`RowPlot.summary`.
        labels: Each group's label.
        metric: The metric drawn.
        colour: Its colour.
        signed: ``signed`` of :func:`plot_row`.
        words: What a positive and a negative attribution do, such as
            ``("helps", "hurts")``.

    Returns:
        Whether the panel is on a symmetric log scale.
    """
    positions = np.arange(len(summary))[::-1].astype(float)
    if signed:
        positive = summary["positive"].to_numpy(dtype=float)
        negative = summary["negative"].to_numpy(dtype=float)
        _split_bars(ax, positions, positive, negative, colour)
        ax.vlines(
            summary["net"].to_numpy(dtype=float),
            positions - _TICK,
            positions + _TICK,
            color=_interp_style.INK,
            linewidth=2.0,
            zorder=4,
            gid="net",
        )
        reach = np.maximum(positive, -negative)
        low, high = float(negative.min()), float(positive.max())
    else:
        absolute = summary["absolute"].to_numpy(dtype=float)
        ax.barh(positions, absolute, height=_BAR_HEIGHT, color=colour, lw=0)
        reach, low, high = absolute, 0.0, float(absolute.max())
    ax.set_yticks(positions, [labels[group] for group in summary.index])
    log = _value_axis(ax, reach, low, high, metric.units)
    modalities = set(_interp_style.MODALITY_COLORS)
    by = "by modality" if set(summary.index) <= modalities else "by group"
    ax.set_title(
        f"{by}: "
        + (
            f"{words[0]} (solid), {words[1]} (hatched), tick at the net"
            if signed
            else "absolute attribution"
        ),
        color=_interp_style.INK,
        loc="left",
        fontsize="medium",
    )
    return log


def _plan(
    members: Mapping[str, list[int]],
    summary: pd.DataFrame,
    labels: Mapping[str, str],
    values: npt.NDArray[np.float64],
    explanation: interp.Explanation,
    sources: Sequence[str],
    modalities: Mapping[str, str],
    position: int,
    row: int,
    X: pd.DataFrame | None,
    model: typing.Any,
    signed: bool,
) -> list[_Panel]:
    """The panels of a card, in the order drawn.

    Columns of items come first, images, series then texts, each in the
    order of the summary, then the panels of bars, in that order.

    Args:
        members: The features of each group.
        summary: :attr:`RowPlot.summary`.
        labels: Each group's label.
        values: The row's attributions to the column level's features,
            shape (n_features,).
        explanation: The attributions.
        sources: The column level's source columns.
        modalities: The modality of each column of items.
        position: The metric's position.
        row: The explained row.
        X: ``X`` of :func:`plot_row`.
        model: ``model`` of :func:`plot_row`.
        signed: ``signed`` of :func:`plot_row`.

    Returns:
        The panels.
    """
    items, bars = [], []
    net = summary["net"]
    for group in summary.index:
        index = members[group]
        columns = list(dict.fromkeys(sources[k] for k in index))
        kinds = {modalities.get(column, "tabular") for column in columns}
        kind = kinds.pop() if len(kinds) == 1 else "tabular"
        title = f"{labels[group]}   net {net[group]:+.3g}"
        if kind not in _ITEMS:
            bars.append(_Panel(group, "bars", title, index))
            continue
        for column in columns:
            one = _Panel(
                group if len(columns) == 1 else column,
                kind,
                title,
                [k for k in index if sources[k] == column],
                column,
            )
            if len(columns) > 1:
                own = values[one.index].sum()
                one.title = f"{column} ({labels[group]})   net {own:+.3g}"
            _fill(one, explanation, position, row, X, model, signed)
            items.append(one)
    items.sort(key=lambda one: _ITEMS.index(one.kind))
    return items + bars


def _fill(
    panel: _Panel,
    explanation: interp.Explanation,
    position: int,
    row: int,
    X: pd.DataFrame | None,
    model: typing.Any,
    signed: bool,
) -> None:
    """Fills a panel of a column of items with what it draws.

    Args:
        panel: The panel, of a column of items.
        explanation: The attributions.
        position: The metric's position.
        row: The explained row.
        X: ``X`` of :func:`plot_row`.
        model: ``model`` of :func:`plot_row`.
        signed: ``signed`` of :func:`plot_row`.
    """
    source = typing.cast(str, panel.source)
    if X is not None and source in X.columns:
        panel.item = X[source].iloc[row]
        if panel.kind == "image" and panel.item is not None:
            panel.item = _pixels(panel.item)
    sources = attribution._sources(explanation)  # noqa: SLF001 - one reading.
    held = [
        np.asarray(kept[position, row], dtype=float)
        for key, kept in (explanation.item_values or {}).items()
        if key == source or (key.endswith(f"__{source}") and key not in sources)
    ]
    # An image's pixels and a series' points are the item's own grid, which
    # every member shares; a text's tokens are each tokenizer's own, so
    # members' token values never add, whatever their count.
    apart = len(held) > 1 and panel.kind == "text"
    if apart or len({one.shape for one in held}) > 1:
        panel.note = "members' values do not share one grid"
    elif held:
        # An ensemble's members' values, already weighted, sum to its own.
        values = np.sum(held, axis=0)
        if panel.kind != "image":
            values = values.reshape(len(values), -1).sum(axis=1)
        panel.values = values
    elif explanation.columns is not None:
        levels = explanation.levels or ("embedding",) * len(sources)
        index = [
            k
            for k, (one, level) in enumerate(zip(sources, levels, strict=True))
            if one == source and level in ("element", "patch")
        ]
        if index:
            panel.names = [explanation.feature_names[k] for k in index]
            panel.values = explanation.values[position, row, index]
    if panel.values is not None and not signed:
        panel.values = np.abs(panel.values)
    if (
        panel.kind == "text"
        and panel.values is not None
        and isinstance(panel.item, str)
        and model is not None
    ):
        encoder = interp._encoders(interp._members(model)[0][1]).get(source)  # noqa: SLF001 - the encoders as explain reads them.
        if encoder is not None and hasattr(encoder, "token_spans"):
            spans = encoder.token_spans(panel.item)
            kept = spans[:, 0] >= 0
            panel.pieces = [panel.item[a:b] for a, b in spans[kept]]
            panel.values = panel.values[: len(spans)][kept]


def _measure(text: str, size: str | float) -> float:
    """The width of a line of text in the figures' font, in points.

    Args:
        text: The text.
        size: Its font size, in points or as a name such as
            ``"x-small"``.

    Returns:
        The width.
    """
    width, _, _ = textpath.text_to_path.get_text_width_height_descent(
        text, font_manager.FontProperties(size=size), ismath=False
    )
    return float(width)


def _slots(panel: _Panel) -> list[tuple[float, float]]:
    """The width of each piece's text and of the room it takes, in points.

    A piece takes the room of its box, or of the value under it if that is
    wider.

    Args:
        panel: A text panel with pieces.

    Returns:
        One (text width, room) per piece.
    """
    pieces = typing.cast(list[str], panel.pieces)
    values = typing.cast(npt.NDArray[np.float64], panel.values)
    found = []
    for piece, value in zip(pieces, values, strict=True):
        text = _measure(piece, _PIECE_SIZE)
        room = max(text + 2 * _PIECE_PAD, _measure(f"{value:+.2g}", "x-small"))
        found.append((text, room))
    return found


def _wrap(panel: _Panel, width: float) -> list[list[int]]:
    """Breaks a text's pieces into lines no wider than a panel.

    Args:
        panel: A text panel with pieces.
        width: The panel's width, in points.

    Returns:
        The positions of the pieces of each line.
    """
    lines: list[list[int]] = [[]]
    used = 0.0
    for k, (_, room) in enumerate(_slots(panel)):
        if lines[-1] and used + _PIECE_GAP + room > width:
            lines.append([])
            used = 0.0
        used += (_PIECE_GAP if lines[-1] else 0.0) + room
        lines[-1].append(k)
    return lines


def _line_height() -> float:
    """The height of a line of a text's pieces with their values, in points.

    Returns:
        The height.
    """
    return 1.2 * _PIECE_SIZE + _LINE_GAP


def _text_width(pair: Sequence[_Panel], width: float) -> float:
    """The width of a text panel's axes in a row of two panels, in points.

    The two panels' axes share what their labels leave of the row; a
    panel of bars labels its bars on its left.

    Args:
        pair: The row's panels, the text panel among them.
        width: The figure's width, in inches.

    Returns:
        The width, about.
    """
    labels = [
        max(_measure(label, "small") for label in one.labels) + 12.0
        for one in pair
        if one.labels
    ]
    room = width * 72.0 - sum(labels) - 30.0
    return _TEXT_SHARE * room / 2


def _height(panel: _Panel, width: float) -> float:
    """The height of a panel, in inches.

    Args:
        panel: The panel.
        width: A panel's width, in inches.

    Returns:
        The height.
    """
    if panel.kind == "bars":
        return _TITLE_HEIGHT + 0.5 + 0.22 * len(panel.order)
    if panel.kind == "image":
        rows, columns = _image_shape(panel)
        drawn = float(np.clip(0.85 * width * rows / columns, 1.2, 3.2))
        return _TITLE_HEIGHT + drawn + _BAR_ROOM
    if panel.kind == "text" and panel.lines:
        lines = len(panel.lines) * _line_height() / 72.0
        return _TITLE_HEIGHT + lines + 0.2 + _BAR_ROOM
    return _TITLE_HEIGHT + 1.4 + _BAR_ROOM


def _image_shape(panel: _Panel) -> tuple[int, int]:
    """The rows and columns of an image panel's pixels.

    Args:
        panel: A panel of an image column.

    Returns:
        Those of its opened features, else of its values, else of its
        item; (1, 1) with none.
    """
    if panel.names is not None:
        bounds = [
            attribution._bounds(name, typing.cast(str, panel.source))  # noqa: SLF001 - one reading of a feature's name.
            for name in panel.names
        ]
        return (
            max(one[0][1] for one in bounds),
            max(one[1][1] for one in bounds),
        )
    held: typing.Any
    for held in (panel.values, panel.item):
        if np.ndim(held) >= 2:
            rows, columns = np.shape(held)[:2]
            return int(rows), int(columns)
    return 1, 1


def _scale(
    values: npt.NDArray[np.float64], signed: bool
) -> tuple[colors.Colormap, colors.Normalize]:
    """The colour map and the norm of a panel's own colour scale.

    Args:
        values: The values the panel shades.
        signed: Whether they are signed.

    Returns:
        A diverging map centred at zero for signed values, else a
        sequential one from zero, each to the largest absolute value.
    """
    top = float(np.abs(values).max()) if np.size(values) else 0.0
    top = top or 1.0
    if signed:
        return _interp_style.DIVERGING, colors.CenteredNorm(0.0, top)
    return _interp_style.SEQUENTIAL, colors.Normalize(0.0, top)


def _bar_under(
    ax: mpl_axes.Axes, mappable: cm.ScalarMappable, signed: bool
) -> None:
    """Adds a panel's colour bar under it, below its axis's label.

    Args:
        ax: The panel's axes.
        mappable: What the bar shows.
        signed: Whether the values are signed.
    """
    bar = ax.figure.colorbar(
        mappable,
        ax=ax,
        location="bottom",
        fraction=0.06,
        pad=0.02,
        aspect=40,
    )
    top = float(typing.cast(float, mappable.norm.vmax))
    bar.set_ticks([-top, 0.0, top] if signed else [0.0, top])
    bar.ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2g"))
    bar.outline.set_visible(False)
    bar.ax.tick_params(
        labelsize="x-small", length=2, labelcolor=_interp_style.INK_SECONDARY
    )


def _draw(
    ax: mpl_axes.Axes,
    panel: _Panel,
    values: npt.NDArray[np.float64],
    metric: interp.Metric,
    colour: str,
    signed: bool,
    patch: int | None,
) -> bool:
    """Draws one panel, with its title.

    Args:
        ax: The axes to draw into.
        panel: The panel.
        values: The row's attributions to the column level's features,
            shape (n_features,).
        metric: The metric drawn.
        colour: Its colour.
        signed: ``signed`` of :func:`plot_row`.
        patch: ``patch`` of :func:`plot_row`.

    Returns:
        Whether an image's map has a border of no attribution.
    """
    second = ""
    cropped = False
    if panel.kind == "bars":
        second = _bars(ax, panel, values, metric, colour, signed)
    elif panel.values is None:
        second = panel.note or "no values below the column"
        _plain(ax, panel)
    elif panel.kind == "image":
        second, cropped = _image(ax, panel, signed, patch)
    elif panel.kind == "time":
        second = _series(ax, panel, signed)
    else:
        second = _text(ax, panel, signed)
    ax.set_title(
        panel.title + (f"\n{second}" if second else ""),
        color=_interp_style.INK,
        loc="left",
        fontsize="medium",
    )
    return cropped


def _plain(ax: mpl_axes.Axes, panel: _Panel) -> None:
    """Draws a column's item with no attributions, or leaves it blank.

    Args:
        ax: The axes to draw into.
        panel: The panel of a column of items.
    """
    ax.set_axis_off()
    item = panel.item
    if panel.kind == "image" and np.ndim(item) >= 2:
        ax.set_axis_on()
        _show_image(ax, item, grey=True)
    elif panel.kind == "time" and item is not None:
        ax.set_axis_on()
        ax.plot(np.asarray(item, dtype=float), color=_interp_style.NEUTRAL)
        attribution._quiet_columns(ax, "position in the series")  # noqa: SLF001 - one look.
    elif isinstance(item, str):
        ax.text(
            0.0,
            1.0,
            item,
            va="top",
            wrap=True,
            transform=ax.transAxes,
            parse_math=False,
        )


def _show_image(
    ax: mpl_axes.Axes, pixels: npt.NDArray[np.float64], grey: bool
) -> None:
    """Draws an image's pixels, with no ticks or spines.

    Args:
        ax: The axes to draw into.
        pixels: The pixels, shape (height, width, ...).
        grey: Whether to draw the mean over the axes after the first two
            in grey (``True``), or an image of 3 or 4 channels in colour,
            its values read on [0, 255] if any exceeds 1, else on [0, 1].
    """
    array = np.asarray(pixels, dtype=float)
    if grey or array.ndim != 3 or array.shape[2] not in (3, 4):
        shown = array.mean(axis=tuple(range(2, array.ndim)))
        ax.imshow(shown, cmap="gray", interpolation="nearest")
    else:
        scale = 255.0 if array.max() > 1.0 else 1.0
        ax.imshow(np.clip(array / scale, 0.0, 1.0), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _image(
    ax: mpl_axes.Axes, panel: _Panel, signed: bool, patch: int | None
) -> tuple[str, bool]:
    """Draws an image's attributions as a heat map, over the image if given.

    Args:
        ax: The axes to draw into.
        panel: The panel of an image column with values.
        signed: ``signed`` of :func:`plot_row`.
        patch: ``patch`` of :func:`plot_row`.

    Returns:
        The second line of its title, and whether the map has a border of
        no attribution.
    """
    source = typing.cast(str, panel.source)
    values = typing.cast(npt.NDArray[np.float64], panel.values)
    item = None if np.ndim(panel.item) < 2 else np.asarray(panel.item, float)
    if panel.names is not None:
        cropped = attribution._heat(  # noqa: SLF001 - one heat map.
            ax, panel.names, values, source, signed, item
        )
        return "", cropped
    pixels = values.reshape(*values.shape[:2], -1).sum(axis=-1)
    grid, spread = pixels, pixels
    if patch is not None:
        height, width = pixels.shape
        grid = np.add.reduceat(
            np.add.reduceat(pixels, np.arange(0, height, patch), axis=0),
            np.arange(0, width, patch),
            axis=1,
        )
        spread = np.repeat(np.repeat(grid, patch, axis=0), patch, axis=1)
        spread = spread[:height, :width]
    cropped = attribution._heat_map(ax, grid, spread, source, signed, item)  # noqa: SLF001 - one heat map.
    sizes = np.sort(np.abs(pixels).ravel())[::-1]
    total = sizes.sum()
    n_top = max(1, math.ceil(_TOP_SHARE * sizes.size))
    share = sizes[:n_top].sum() / total if total > 0 else 0.0
    # Short, since an image's axes are as narrow as its aspect makes them
    # and a longer title would run into the next panel's.
    unit = "pixels" if patch is None else f"{patch}-px patches"
    return f"{unit}; top 10%: {share:.0%}", cropped


def _per_position(panel: _Panel, length: int) -> npt.NDArray[np.float64]:
    """Each position's attribution in a series of ``length``.

    Args:
        panel: A panel of a series column with values.
        length: The series' length.

    Returns:
        For ``item_values``, their last ``length``, as a series' encoder
        pads on the left, 0 before the first it holds; for elements or
        patches that ``expand`` opened, each position's feature's value.
        Shape (length,).
    """
    values = typing.cast(npt.NDArray[np.float64], panel.values)
    if panel.names is None:
        # A series longer than its encoder reads keeps its last positions.
        return np.pad(values, (max(length - len(values), 0), 0))[-length:]
    found = np.zeros(length)
    source = typing.cast(str, panel.source)
    for name, value in zip(panel.names, values, strict=True):
        start, stop = attribution._bounds(name, source)[0]  # noqa: SLF001 - one reading of a feature's name.
        found[start:stop] = value
    return found


def _series(ax: mpl_axes.Axes, panel: _Panel, signed: bool) -> str:
    """Draws a series coloured by its attributions, or them as bars.

    Args:
        ax: The axes to draw into.
        panel: The panel of a series column with values.
        signed: ``signed`` of :func:`plot_row`.

    Returns:
        The second line of its title.
    """
    if panel.item is None:
        values = typing.cast(npt.NDArray[np.float64], panel.values)
        if panel.names is not None:
            values = _per_position(panel, len(values))
        ax.bar(np.arange(len(values)), values, color=_interp_style.NEUTRAL)
        attribution._quiet_columns(ax, "position")  # noqa: SLF001 - one look.
        return "attributions by position; the series was not given"
    series = np.asarray(panel.item, dtype=float).ravel()
    own = _per_position(panel, len(series))
    cmap, norm = _scale(own, signed)
    x = np.arange(len(series))
    ax.plot(x, series, color=_interp_style.GRID, lw=5, zorder=1)
    points = np.column_stack([x, series])[:, None, :]
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    lines = mpl_collections.LineCollection(
        list(segments), cmap=cmap, norm=norm, linewidths=2.4, zorder=2
    )
    lines.set_array((own[:-1] + own[1:]) / 2)
    ax.add_collection(lines)
    if len(series) == 1:
        ax.scatter(x, series, c=own, cmap=cmap, norm=norm, zorder=3)
    ax.autoscale_view()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set(color=_interp_style.BASELINE, linewidth=0.6)
    ax.tick_params(
        labelsize="x-small", labelcolor=_interp_style.INK_SECONDARY, length=2
    )
    ax.set_xlabel(
        "position in the series",
        color=_interp_style.INK_SECONDARY,
        fontsize="x-small",
    )
    _bar_under(ax, lines, signed)
    return ""


def _text(ax: mpl_axes.Axes, panel: _Panel, signed: bool) -> str:
    """Draws a text's pieces in boxes shaded by their attributions.

    Each piece is placed after the one before it in points, from the top
    left, so no layout can make two overlap; the lines break as
    :func:`_wrap` planned. Without the pieces, the attributions are bars
    by token position.

    Args:
        ax: The axes to draw into.
        panel: The panel of a text column with values.
        signed: ``signed`` of :func:`plot_row`.

    Returns:
        The second line of its title.
    """
    values = typing.cast(npt.NDArray[np.float64], panel.values)
    if panel.pieces is None:
        kept = np.flatnonzero(values)
        values = values[: (kept[-1] + 1) if kept.size else 0]
        ax.bar(np.arange(len(values)), values, color=_interp_style.NEUTRAL)
        attribution._quiet_columns(ax, "token position")  # noqa: SLF001 - one look.
        return "by token position; model and X give the pieces"
    cmap, norm = _scale(values, signed)
    ax.set_axis_off()
    slots = _slots(panel)
    pieces = panel.pieces
    # Each line's first piece is placed under the last line's first, the
    # first of all at the top left; every other after the piece before it.
    anchor: tuple[typing.Any, tuple[float, float], float, str] = (
        "axes fraction",
        (0.0, 1.0),
        _PIECE_PAD,
        "top",
    )
    margin_before = 0.0
    for line in panel.lines:
        first: tuple[mpl_text.Text, float] | None = None
        last: tuple[mpl_text.Text, float] | None = None
        for k in line:
            text, room = slots[k]
            margin = (room - text) / 2
            if last is None:
                coords, xy, down, va = anchor
                offset = (margin - margin_before, -down)
            else:
                coords, xy, va = last[0], (1.0, 0.5), "center"
                offset = (last[1] + _PIECE_GAP + margin, 0.0)
            shown = ax.annotate(
                pieces[k],
                xy,
                xycoords=coords,
                xytext=offset,
                textcoords="offset points",
                ha="left",
                va=va,
                fontsize=_PIECE_SIZE,
                bbox={
                    "boxstyle": f"round,pad={_PIECE_PAD / _PIECE_SIZE:.3g}",
                    "fc": cmap(norm(values[k])),
                    "ec": "none",
                },
                parse_math=False,
                annotation_clip=False,
                gid="piece",
            )
            ax.annotate(
                f"{values[k]:+.2g}",
                (0.5, 0.0),
                xycoords=shown,
                xytext=(0.0, -_PIECE_PAD - 1.0),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize="x-small",
                color=_interp_style.INK_SECONDARY,
                annotation_clip=False,
            )
            last = (shown, margin)
            first = first or last
        if first is not None:
            anchor = (first[0], (0.0, 0.0), _LINE_GAP, "top")
            margin_before = first[1]
    _bar_under(ax, cm.ScalarMappable(norm, cmap), signed)
    return "tokenizer pieces; the prefix and special tokens get none"


def _bars(
    ax: mpl_axes.Axes,
    panel: _Panel,
    values: npt.NDArray[np.float64],
    metric: interp.Metric,
    colour: str,
    signed: bool,
) -> str:
    """Draws a group's columns of largest absolute attribution as bars.

    Args:
        ax: The axes to draw into.
        panel: The panel of bars, its order and labels set.
        values: The row's attributions to the column level's features,
            shape (n_features,).
        metric: The metric drawn.
        colour: Its colour.
        signed: ``signed`` of :func:`plot_row`.

    Returns:
        The second line of its title: how many columns it draws of the
        group's, when not all.
    """
    order = panel.order
    shown = values[panel.index][order]
    positions = np.arange(len(order))[::-1].astype(float)
    if signed:
        _split_bars(
            ax,
            positions,
            np.maximum(shown, 0.0),
            np.minimum(shown, 0.0),
            colour,
        )
    else:
        shown = np.abs(shown)
        ax.barh(positions, shown, height=_BAR_HEIGHT, color=colour, lw=0)
    ax.set_yticks(positions, panel.labels)
    ax.tick_params(axis="y", labelsize="small")
    _value_axis(
        ax,
        np.abs(shown),
        float(min(shown.min(), 0.0)),
        float(max(shown.max(), 0.0)),
        metric.units,
    )
    n_columns = len(panel.index)
    return "" if len(order) == n_columns else f"top {len(order)} of {n_columns}"


def _labelled(name: str, X: pd.DataFrame | None, row: int) -> str:
    """A bar's label: the column's name, and its value in the row if known.

    Args:
        name: The column's name.
        X: ``X`` of :func:`plot_row`.
        row: The explained row.

    Returns:
        ``"<name> = <value>"``, or the name for a column not in ``X`` or
        of items.
    """
    if X is None or name not in X.columns:
        return name
    shown = _shown(X[name].iloc[row])
    return name if shown is None else f"{name} = {shown}"


def _shown(value: typing.Any) -> str | None:
    """A tabular value as text.

    Args:
        value: The value.

    Returns:
        An integer as it is, a real number as an integer if it is one
        below a million, else to 3 significant figures, a string cut to
        :data:`_LONGEST_VALUE` characters with an ellipsis; ``None`` for
        any other value, such as an item.
    """
    if isinstance(value, numbers.Integral | np.bool_):
        return f"{value}"
    if isinstance(value, numbers.Real):
        number = float(value)
        if number.is_integer() and abs(number) < 1e6:
            return f"{int(number)}"
        return f"{number:.3g}"
    if isinstance(value, str):
        if len(value) <= _LONGEST_VALUE:
            return value
        return value[: _LONGEST_VALUE - 1] + "\N{HORIZONTAL ELLIPSIS}"
    return None


def _caption(
    metric: interp.Metric,
    signed: bool,
    log: bool,
    words: tuple[str, str],
    planned: Sequence[_Panel],
    given: bool,
) -> str:
    """What the summary and the panels draw.

    Args:
        metric: The metric drawn.
        signed: ``signed`` of :func:`plot_row`.
        log: Whether the summary is on a symmetric log scale.
        words: What a positive and a negative attribution do, such as
            ``("helps", "hurts")``.
        planned: The panels drawn.
        given: Whether ``X`` was given.

    Returns:
        A caption of a few sentences.
    """
    helps, hurts = words
    if signed:
        caption = (
            "Top: the row's attributions summed over each group's columns:"
            f" solid, those that {helps[:-1]} the {metric.label} (positive);"
            f" hatched, those that {hurts[:-1]} it (negative); the tick,"
            " their net sum."
        )
    else:
        caption = (
            "Top: the row's absolute attributions summed over each group's"
            " columns."
        )
    if log:
        caption += attribution._symlog_caption("bar")  # noqa: SLF001 - one sentence.
    if not planned:
        return caption
    caption += (
        " Below: a panel per group, or per column of a group of several"
        " columns of items, each with its own colour scale"
        + (
            f", centred at zero: blue where an element {helps}, warm where"
            f" it {hurts}."
            if signed
            else ", from zero (light) to the largest (dark)."
        )
    )
    if any(one.kind == "bars" for one in planned):
        caption += (
            " Bars: a group's columns of largest absolute attribution,"
            " labelled with the row's value"
            + ("; hatched where negative." if signed else ".")
        )
    opened = [one.source for one in planned if one.values is not None]
    whole = [
        one.source
        for one in planned
        if one.kind != "bars" and one.values is None and not one.note
    ]
    apart = [one.source for one in planned if one.note]
    if opened:
        caption += (
            f" Values below the column: {', '.join(map(str, opened))}, whose"
            " attributions a gradient method spreads over their elements"
            " or expand opened."
        )
    if whole:
        caption += (
            f" No values below the column: {', '.join(map(str, whole))},"
            " which the method removes whole: expand it, or use a gradient"
            " method."
        )
    if apart:
        caption += (
            f" Drawn plain: {', '.join(map(str, apart))}, whose ensemble"
            " members' encoders give values of different shapes."
        )
    if not given:
        caption += " The inputs (X) were not given: the panels draw values."
    return caption


def _groups_caption(
    groups: str | Mapping[str, Sequence[str]], cropped: bool
) -> str:
    """The sentences of a card's caption on its groups and crops.

    Args:
        groups: ``groups`` of :func:`plot_row`.
        cropped: Whether an image's map has a border of no attribution.

    Returns:
        The sentences, each after a space.
    """
    caption = (
        " Groups: the modality of each column's encoder, tabular for the"
        " others."
        if isinstance(groups, str)
        else " Groups: as given."
    )
    if cropped:
        caption += " Pixels outside the network's crop get no attribution."
    return caption
