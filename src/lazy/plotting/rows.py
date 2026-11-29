# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""A preview of a table's rows, and of an explained row's context rows.

:func:`plot_rows` draws rows of a table as strips, one cell per column in
a compact form: an image as a thumbnail, a series as a sparkline, a text
wrapped or cut to its cell and a tabular value as text, with an optional
target and a signed value per row. :func:`plot_neighbors` draws, through
it, an explained row and the context rows that most help and hurt its
score, from :func:`lazy.interp.explain_context`::

    from lazy import plotting

    drawn = plotting.plot_neighbors(
        context, 12, X=X_test, X_context=X_train, explanation=explanation
    )
    drawn.figure.savefig("neighbors_12.pdf")
    print(drawn.caption)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import math
import numbers
import typing

import matplotlib as mpl
from matplotlib import axes as mpl_axes
from matplotlib import figure as mpl_figure
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy import interp
from lazy.plotting import _interp_style
from lazy.plotting import attribution
from lazy.plotting import row as row_lib

__all__ = ["RowsPlot", "plot_neighbors", "plot_rows"]

# The heights of a strip with an image or a series, of one with neither,
# of the header and of a group's rule, and a title line's, in inches.
_ITEM_HEIGHT = 0.9
_TABULAR_HEIGHT = 0.3
_HEADER_HEIGHT = 0.3
_RULE_HEIGHT = 0.26
_TITLE_LINE = 0.3
# The height a header gains with a second line, in inches.
_HEADER_LINE = 0.15
# The room after each cell's content, in inches.
_PAD = 0.15
# The gap between two strips, as a fraction of the mean strip's height.
_GAP = 0.1
# The widths of a cell of values and of a series, and the widest of a
# text and of an image, in inches.
_VALUE_WIDTH = 1.3
_SERIES_WIDTH = 1.5
_TEXT_WIDTH = 2.6
_IMAGE_WIDTH = 1.8
# The share of a strip's height that a thumbnail fills.
_THUMBNAIL = 0.92
# A cell of values' limits, as multiples of the largest absolute value,
# which leave room beside each bar for its value; and the gap between a
# bar and its value, as a multiple of the largest.
_VALUE_REACH = 2.1
_VALUE_GAP = 0.08
# The height of a line of a text, in inches, at the size its cell draws.
_TEXT_LINE = 1.25 * 6.94 / 72.0
# The tabular columns that plot_neighbors draws by default.
_N_TABULAR = 4
# The largest distance from a reference's number at which a number is near
# it, as a fraction of its column's interquartile range.
_NEAR = 0.05


@dataclasses.dataclass
class RowsPlot:
    """A preview of rows of a table, with what each cell shows.

    Attributes:
        figure: The figure, or the subfigure, of the axes.
        axes: The cells' axes, shape (1 + n_rows, n_cells): the header,
            then a strip per row in the order drawn; the cells are the
            label, the target and the value when given, then a cell per
            column.
        rules: The axes of each group's rule, by group, in the order
            drawn; empty without ``groups``.
        table: What each strip shows, a row per strip in the order drawn,
            indexed by its label: ``row``, its position in ``X``;
            ``group`` with groups, missing for a strip in none;
            ``target`` and the value under its label when given; and a
            column per column of ``X`` drawn, with the text a text or a
            tabular value shows, or the modality of an image or a series.
        caption: What the cells are, in a few sentences, for the figure's
            caption.
    """

    figure: mpl_figure.Figure | mpl_figure.SubFigure
    axes: npt.NDArray[np.object_]
    rules: Mapping[str, mpl_axes.Axes]
    table: pd.DataFrame
    caption: str


@mpl.rc_context(_interp_style.RC_PARAMS)
def plot_rows(  # noqa: GS030 - scikit-learn's X.
    X: pd.DataFrame,
    rows: Sequence[int],
    *,
    columns: Sequence[str] | None = None,
    values: npt.ArrayLike | None = None,
    labels: Sequence[str] | None = None,
    targets: npt.ArrayLike | None = None,
    differences: npt.ArrayLike | None = None,
    emphasize: Mapping[str, typing.Any] | None = None,
    groups: Mapping[str, Sequence[int]] | None = None,
    max_text: int | None = None,
    modalities: Mapping[str, str] | None = None,
    value_label: str = "value",
    color: str | None = None,
    title: str | None = None,
    fig: mpl_figure.Figure | mpl_figure.SubFigure | None = None,
) -> RowsPlot:
    """Draws rows of a table as strips, one compact cell per column.

    Each strip holds a label, the row's target and a signed value when
    given, then a cell per column: an image as a thumbnail in colour, a
    series as a sparkline, a text wrapped to its cell, and any other value
    as text, as :func:`plot_row` labels a bar. A value is a small bar,
    solid to the right of zero and hatched to the left, with the value
    printed beside it; every bar is on one scale, symmetric about zero. A
    strip with an image or a series is taller than one without, so that
    the thumbnails are legible, and a long text makes its strip taller. A
    header names the cells, a name wider than its column's values broken
    at an underscore onto two lines. The text takes the fonts of the attribution
    figures, and the plot changes no global state.

    Args:
        X: The table, shape (n, n_columns).
        rows: The positions in ``X`` of the rows to draw, in order.
        columns: The columns of ``X`` to draw, in order; ``None`` for
            every column, the columns of items first (images, series, then
            texts), then the others in the order of ``X``.
        values: A signed value per row, shape (len(rows),), such as an
            attribution; NaN leaves a cell empty. ``None`` for no cell.
        labels: Each row's label, shape (len(rows),); ``None`` for
            ``"row <position>"``.
        targets: Each row's target, shape (len(rows),), in the target's
            units; NaN leaves a cell empty. ``None`` for no cell.
        differences: A signed difference per row, shape (len(rows),), in
            the target's units, printed after its target to 2 significant
            figures, as "2.85 (−0.27)"; NaN prints the target alone.
            ``None`` for none; it needs ``targets``.
        emphasize: A reference row's values, by column: a tabular value
            equal to the reference's is drawn bold in ink, a number within
            5% of its column's interquartile range over the rows of ``X``
            of the reference's semibold in ink, and any other value in the
            secondary ink. ``None`` draws every value in ink.
        groups: ``{group: positions in rows}``, each strip in at most one
            group: the strips in no group come first, then each group's
            strips, in the order given, after a thin rule labelled with
            the group. ``None`` for the order of ``rows``.
        max_text: The most characters a text shows, cut with an ellipsis
            beyond; ``None`` for every character. Either way the text is
            wrapped to its cell.
        modalities: ``{column: "image", "time" or "text"}`` for the columns
            of items; ``None`` to infer them from the first row: an array
            of two or more axes, a Pillow image, a path or a string that
            names an image file is an image, any other string a text and
            any other array or list a series.
        value_label: The header of the values' cell.
        color: The colour of the bars; ``None`` for the colour of the
            CDE loss.
        title: The figure's title; ``None`` for none.
        fig: The figure, or subfigure, to lay the strips out in; ``None``
            for a new figure, sized to the cells.

    Returns:
        The figure, the cells' and the rules' axes, what each strip shows
        and a caption.

    Raises:
        ValueError: If ``X`` is not a table, ``rows`` is empty or holds a
            position outside ``X``, ``columns`` names no column of ``X``,
            ``values``, ``labels``, ``targets`` or ``differences`` has not
            one entry per row, ``differences`` is given without
            ``targets``, ``groups`` holds a position outside ``rows`` or
            one twice, ``max_text`` is not a positive integer or ``None``, or
            ``modalities`` names a modality other than an image, a series
            or a text.
    """
    if not isinstance(X, pd.DataFrame):
        raise ValueError(f"X must be a table: {type(X).__name__}")
    positions = list(rows)
    if not positions:
        raise ValueError("rows must hold at least one position: []")
    for position in positions:
        attribution._check_row("rows", position, len(X))  # noqa: SLF001 - one check.
    attribution._check_most("max_text", max_text)  # noqa: SLF001 - one check.
    found = row_lib._item_kinds(X) if modalities is None else dict(modalities)  # noqa: SLF001 - one inference.
    unknown = set(found.values()) - set(row_lib._ITEMS)  # noqa: SLF001 - the item modalities.
    if unknown:
        raise ValueError(
            f"modalities must be 'image', 'time' or 'text': {sorted(unknown)}"
        )
    shown = _columns(X, columns, found)
    n = len(positions)
    value = _per_row("values", values, n)
    target = _per_row("targets", targets, n)
    difference = _per_row("differences", differences, n)
    if difference is not None and target is None:
        raise ValueError("differences are printed after targets: pass targets")
    names = [f"row {k}" for k in positions] if labels is None else labels
    if len(names) != n:
        raise ValueError(
            f"labels must have one entry per row, {n}: {len(names)}"
        )
    order, group_of = _order(groups, n)
    frame = X.iloc[np.asarray(positions)]
    kinds = {name: found.get(name, "tabular") for name in shown}
    cells = {
        name: _cell_texts(frame[name], kinds[name], max_text) for name in shown
    }
    pixels = {
        name: [
            None if _missing(one) else row_lib._pixels(one)  # noqa: SLF001 - one reading of an image.
            for one in frame[name]
        ]
        for name in shown
        if kinds[name] == "image"
    }

    heads = ["row"]
    widths = [_text_cell(["row", *names], "small")]
    shown_targets: list[str] = []
    if target is not None:
        shown_targets = [
            _number(one)
            if difference is None or math.isnan(by)
            else f"{_number(one)} ({_signed(by)})"
            for one, by in zip(
                target,
                np.full(n, np.nan) if difference is None else difference,
                strict=True,
            )
        ]
        heads.append("target")
        widths.append(_text_cell(["target", *shown_targets], "small"))
    if value is not None:
        heads.append(value_label)
        widths.append(max(_VALUE_WIDTH, _text_cell([value_label], "small")))
    lines: dict[str, list[list[str]]] = {}
    for name in shown:
        if kinds[name] == "image":
            widths.append(_image_width(pixels[name]))
        elif kinds[name] == "time":
            widths.append(_SERIES_WIDTH + _PAD)
        elif kinds[name] == "text":
            widths.append(min(_text_cell(cells[name], "x-small"), _TEXT_WIDTH))
            lines[name] = [
                _wrapped(text, widths[-1] - _PAD) for text in cells[name]
            ]
        else:
            widths.append(_text_cell(cells[name], "small"))
        heads.append(_head(name, widths[-1] - _PAD))
        if kinds[name] == "tabular":
            widths[-1] = max(
                widths[-1], _text_cell(heads[-1].split("\n"), "small")
            )
    base = (
        _ITEM_HEIGHT
        if {"image", "time"} & set(kinds.values())
        else _TABULAR_HEIGHT
    )
    heights = [
        max([base] + [len(one[k]) * _TEXT_LINE + 0.1 for one in lines.values()])
        for k in range(n)
    ]
    header = _HEADER_HEIGHT + _HEADER_LINE * max(
        head.count("\n") for head in heads
    )
    layout, sizes = _layout(order, group_of, heights, header)
    room = 0.0 if title is None else _TITLE_LINE * (1 + title.count("\n"))
    height = sum(sizes) * (1.0 + _GAP * (len(sizes) - 1) / len(sizes))
    height += room
    figure = fig or plt.figure(figsize=(sum(widths), height))
    grid = figure.add_gridspec(
        len(layout),
        len(widths),
        width_ratios=widths,
        height_ratios=sizes,
        left=0.0,
        right=1.0,
        bottom=0.0,
        top=1.0 - room / height,
        wspace=0.0,
        hspace=_GAP,
    )
    colour = color or _interp_style.METRIC_COLORS["cde_loss"]
    near = _tolerances(X, shown, kinds) if emphasize is not None else {}
    reach = 1.0
    if value is not None and np.isfinite(value).any():
        reach = float(np.nanmax(np.abs(value))) or 1.0
    axes = np.empty((1 + n, len(widths)), dtype=object)
    rules: dict[str, mpl_axes.Axes] = {}
    strip = 0
    for line, (kind, key) in enumerate(layout):
        if kind == "rule":
            rules[key] = _rule(figure.add_subplot(grid[line, :]), key)
            continue
        drawn = [figure.add_subplot(grid[line, c]) for c in range(len(widths))]
        for one in drawn:
            one.set_axis_off()
        if kind == "header":
            for one, head in zip(drawn, heads, strict=True):
                _write(one, head, "small", _interp_style.INK_SECONDARY, "bold")
            axes[0] = drawn
            continue
        strip += 1
        axes[strip] = drawn
        cell = iter(drawn)
        _write(next(cell), names[key], "small", _interp_style.INK)
        if target is not None:
            _write(next(cell), shown_targets[key], "small", _interp_style.INK)
        if value is not None:
            _value(next(cell), float(value[key]), reach, colour)
        for name, one in zip(shown, cell, strict=True):
            item = frame[name].iloc[key]
            if kinds[name] == "image" and pixels[name][key] is not None:
                row_lib._show_image(one, pixels[name][key], grey=False)  # noqa: SLF001 - one look for images.
                one.set_anchor("W")
                one.set_axis_on()
            elif kinds[name] == "time" and not _missing(item):
                _sparkline(one, item)
            elif kinds[name] == "text":
                text = "\n".join(lines[name][key])
                _write(one, text, "x-small", _interp_style.INK)
            elif kinds[name] == "tabular":
                _tabular(one, cells[name][key], item, name, emphasize, near)
    if title is not None:
        figure.suptitle(
            title,
            color=_interp_style.INK,
            x=0.0,
            y=1.0,
            ha="left",
            va="top",
            fontweight="bold",
        )

    table = pd.DataFrame(
        {"row": [positions[k] for k in order]},
        index=pd.Index([names[k] for k in order], name="label"),
    )
    if groups is not None:
        table["group"] = [group_of.get(k) for k in order]
    if target is not None:
        table["target"] = target[order]
    if value is not None:
        table[value_label] = value[order]
    for name in shown:
        table[name] = [cells[name][k] for k in order]
    caption = _caption(value is not None, emphasize is not None, max_text)
    return RowsPlot(figure, axes, rules, table, caption)


# A reference's value for a column it does not hold, equal to nothing.
_NOTHING = object()


def _layout(
    order: Sequence[int],
    group_of: Mapping[int, str],
    heights: Sequence[float],
    header: float,
) -> tuple[list[tuple[str, typing.Any]], list[float]]:
    """The lines of :func:`plot_rows`'s grid, from the top, and their heights.

    Args:
        order: The strips' positions in ``rows``, in the order drawn.
        group_of: The group of each strip in a group.
        heights: Each strip's height, in inches, by its position.
        header: The header's height, in inches.

    Returns:
        ``("header", None)``, then ``("rule", group)`` before each group's
        first strip and ``("strip", position)`` for each strip; and each
        line's height, in inches.
    """
    layout: list[tuple[str, typing.Any]] = [("header", None)]
    sizes = [header]
    for k in order:
        group = group_of.get(k)
        if group is not None and ("rule", group) not in layout:
            layout.append(("rule", group))
            sizes.append(_RULE_HEIGHT)
        layout.append(("strip", k))
        sizes.append(heights[k])
    return layout, sizes


def _tabular(
    ax: mpl_axes.Axes,
    text: str,
    item: typing.Any,
    name: str,
    emphasize: Mapping[str, typing.Any] | None,
    near: Mapping[str, float],
) -> None:
    """Writes a tabular value, bold where it equals the reference's.

    Args:
        ax: The cell's axes.
        text: The value as text.
        item: The value.
        name: Its column.
        emphasize: ``emphasize`` of :func:`plot_rows`.
        near: The largest distance from the reference's number at which a
            number is near it, by numeric column.
    """
    if emphasize is None:
        _write(ax, text, "small", _interp_style.INK)
        return
    reference = emphasize.get(name, _NOTHING)
    if _same(item, reference):
        _write(ax, text, "small", _interp_style.INK, "bold")
    elif name in near and _near(item, reference, near[name]):
        _write(ax, text, "small", _interp_style.INK, "semibold")
    else:
        _write(ax, text, "small", _interp_style.INK_SECONDARY)


def _tolerances(
    X: pd.DataFrame, shown: Sequence[str], kinds: Mapping[str, str]
) -> dict[str, float]:
    """How near a number must be to a reference's to be drawn semibold.

    Args:
        X: The table.
        shown: The columns drawn.
        kinds: The modality of each column drawn, or ``"tabular"``.

    Returns:
        ``{column: 5% of its interquartile range over the rows of X}``,
        for each numeric tabular column drawn.
    """
    numeric = [
        name
        for name in shown
        if kinds[name] == "tabular"
        and pd.api.types.is_numeric_dtype(X[name])
        and not pd.api.types.is_bool_dtype(X[name])
    ]
    spread = X[numeric].quantile([0.25, 0.75])
    return {
        name: _NEAR * float(spread[name].iloc[1] - spread[name].iloc[0])
        for name in numeric
    }


def _near(value: typing.Any, reference: typing.Any, tolerance: float) -> bool:
    """Whether a number is within a tolerance of a reference's.

    Args:
        value: The number.
        reference: The reference's.
        tolerance: The largest distance, in the column's units.

    Returns:
        Whether both are numbers at most ``tolerance`` apart.
    """
    if not isinstance(reference, numbers.Real) or _missing(value):
        return False
    return bool(abs(float(value) - float(reference)) <= tolerance)


def _columns(
    X: pd.DataFrame,
    columns: Sequence[str] | None,
    modalities: Mapping[str, str],
) -> list[str]:
    """The columns that :func:`plot_rows` draws, in order.

    Args:
        X: The table.
        columns: ``columns`` of :func:`plot_rows`.
        modalities: The modality of each column of items.

    Returns:
        The columns.

    Raises:
        ValueError: If ``columns`` names no column of ``X``.
    """
    if columns is None:
        items = [name for name in X.columns if name in modalities]
        items.sort(key=lambda name: row_lib._ITEMS.index(modalities[name]))  # noqa: SLF001 - the order of the items.
        return items + [name for name in X.columns if name not in modalities]
    names = [columns] if isinstance(columns, str) else list(columns)
    missing = [name for name in names if name not in X.columns]
    if missing:
        raise ValueError(
            f"columns must name columns of X, {list(X.columns)}: {missing}"
        )
    return names


def _per_row(
    name: str, given: npt.ArrayLike | None, n: int
) -> npt.NDArray[np.float64] | None:
    """A number per row, checked.

    Args:
        name: The argument, for the error.
        given: Its value.
        n: The number of rows.

    Returns:
        The numbers, shape (n,); ``None`` for ``None``.

    Raises:
        ValueError: If ``given`` has not one number per row.
    """
    if given is None:
        return None
    numbers_ = np.asarray(given, dtype=float)
    if numbers_.shape != (n,):
        raise ValueError(
            f"{name} must have one number per row, {n}: {numbers_.shape=}"
        )
    return numbers_


def _order(
    groups: Mapping[str, Sequence[int]] | None, n: int
) -> tuple[list[int], dict[int, str]]:
    """The order of the strips and the group of each in a group.

    Args:
        groups: ``groups`` of :func:`plot_rows`.
        n: The number of strips.

    Returns:
        The strips' positions in ``rows``, in the order drawn, and
        ``{position: group}``.

    Raises:
        ValueError: If ``groups`` holds a position outside ``rows`` or one
            twice.
    """
    group_of: dict[int, str] = {}
    for group, members in (groups or {}).items():
        for k in members:
            if (
                not (isinstance(k, numbers.Integral) and 0 <= k < n)
                or k in group_of
            ):
                raise ValueError(
                    f"groups[{group!r}] must hold positions in rows, below"
                    f" {n}, each in one group: {k!r}"
                )
            group_of[int(k)] = str(group)
    order = [k for k in range(n) if k not in group_of]
    for members in (groups or {}).values():
        order += [int(k) for k in members]
    return order, group_of


def _missing(item: typing.Any) -> bool:
    """Whether an item is missing: ``None`` or a scalar NaN.

    Args:
        item: The item.

    Returns:
        Whether it is missing.
    """
    return item is None or (np.ndim(item) == 0 and bool(pd.isna(item)))


def _same(value: typing.Any, reference: typing.Any) -> bool:
    """Whether a tabular value equals a reference's, NaN equal to NaN.

    Args:
        value: The value.
        reference: The reference's.

    Returns:
        Whether they are equal.
    """
    if _missing(value) and _missing(reference):
        return True
    try:
        return bool(value == reference)
    except (TypeError, ValueError):
        return False


def _signed(value: float) -> str:
    """A signed difference as text: 2 significant figures, a true minus.

    Args:
        value: The difference.

    Returns:
        The text, such as ``"+0.27"`` or ``"−0.27"``.
    """
    return f"{value:+.2g}".replace("-", "\N{MINUS SIGN}")


def _head(name: str, width: float) -> str:
    """A column's header, broken onto two lines where it is too wide.

    Args:
        name: The column's name.
        width: The width of its cell's content, in inches.

    Returns:
        ``name``, or, when it is wider than ``width`` and holds an
        underscore inside it, ``name`` broken after the underscore
        nearest its middle.
    """
    cuts = [k for k in range(1, len(name) - 1) if name[k] == "_"]
    if not cuts or row_lib._measure(name, "small") <= 72.0 * width:  # noqa: SLF001 - one measure of text.
        return name
    cut = min(cuts, key=lambda k: abs(2 * k + 1 - len(name)))
    return f"{name[: cut + 1]}\n{name[cut + 1 :]}"


def _number(value: float) -> str:
    """A target as text: 3 significant figures, empty for NaN.

    Args:
        value: The target.

    Returns:
        The text.
    """
    return "" if math.isnan(value) else f"{value:.3g}"


def _cell_texts(items: pd.Series, kind: str, max_text: int | None) -> list[str]:
    """The text each cell of a column shows, before wrapping.

    Args:
        items: The column's values in the rows drawn.
        kind: The column's modality, or ``"tabular"``.
        max_text: ``max_text`` of :func:`plot_rows`.

    Returns:
        A text's text, cut at ``max_text`` characters with an ellipsis;
        a tabular value as :func:`plot_row` labels one, or its ``str``;
        the modality for an image or a series. Empty for a missing text.
    """
    if kind in ("image", "time"):
        return [kind] * len(items)
    if kind == "tabular":
        shown = map(row_lib._shown, items)  # noqa: SLF001 - one look for values.
        return [
            str(item) if text is None else text
            for item, text in zip(items, shown, strict=True)
        ]
    texts = ["" if _missing(item) else str(item) for item in items]
    if max_text is None:
        return texts
    return [
        text
        if len(text) <= max_text
        else text[: max_text - 1].rstrip() + "\N{HORIZONTAL ELLIPSIS}"
        for text in texts
    ]


def _text_cell(texts: Sequence[str], size: str) -> float:
    """The width of a cell that holds its widest text on one line.

    Args:
        texts: The texts.
        size: Their font size.

    Returns:
        The width, with the cell's room after it, in inches.
    """
    widest = max(row_lib._measure(text, size) for text in texts)  # noqa: SLF001 - one measure of text.
    return widest / 72.0 + _PAD


def _image_width(pixels: Sequence[npt.NDArray[np.float64] | None]) -> float:
    """The width of a cell of thumbnails.

    Args:
        pixels: Each row's image, or ``None``.

    Returns:
        The width of the widest thumbnail at a strip's height, within
        bounds, with the cell's room after it, in inches.
    """
    aspects = [one.shape[1] / one.shape[0] for one in pixels if one is not None]
    widest = _THUMBNAIL * _ITEM_HEIGHT * max(aspects, default=1.0)
    return float(np.clip(widest, 0.3, _IMAGE_WIDTH)) + _PAD


def _wrapped(text: str, width: float) -> list[str]:
    """Breaks a text at its spaces into lines no wider than a cell.

    A word wider than the cell has a line of its own.

    Args:
        text: The text.
        width: The cell's width, in inches.

    Returns:
        The lines.
    """
    lines: list[str] = []
    for word in text.split():
        joined = f"{lines[-1]} {word}" if lines else word
        if lines and row_lib._measure(joined, "x-small") <= 72.0 * width:  # noqa: SLF001 - one measure of text.
            lines[-1] = joined
        else:
            lines.append(word)
    return lines or [""]


def _write(
    ax: mpl_axes.Axes, text: str, size: str, ink: str, weight: str = "normal"
) -> None:
    """Writes a cell's text at its left, centred vertically.

    Args:
        ax: The cell's axes.
        text: The text.
        size: Its font size.
        ink: Its colour.
        weight: Its font weight.
    """
    ax.text(
        0.0,
        0.5,
        text,
        va="center",
        ha="left",
        fontsize=size,
        color=ink,
        fontweight=weight,
        linespacing=1.25,
        parse_math=False,
        transform=ax.transAxes,
    )


def _value(ax: mpl_axes.Axes, value: float, reach: float, colour: str) -> None:
    """Draws a signed value as a small bar, with the value beside it.

    Args:
        ax: The cell's axes.
        value: The value; NaN leaves the cell empty.
        reach: The largest absolute value of the cells.
        colour: The bars' colour.
    """
    if math.isnan(value):
        return
    ax.set_axis_on()
    row_lib._split_bars(  # noqa: SLF001 - one look for signed bars.
        ax,
        np.zeros(1),
        np.array([max(value, 0.0)]),
        np.array([min(value, 0.0)]),
        colour,
    )
    ax.axvline(0.0, color=_interp_style.BASELINE, lw=0.6)
    ax.set_xlim(-_VALUE_REACH * reach, _VALUE_REACH * reach)
    ax.set_ylim(-0.9, 0.9)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    gap = _VALUE_GAP * reach
    ax.text(
        value + (gap if value >= 0 else -gap),
        0.0,
        f"{value:+.2g}",
        ha="left" if value >= 0 else "right",
        va="center",
        fontsize="x-small",
        color=_interp_style.INK,
        gid="value",
    )


def _sparkline(ax: mpl_axes.Axes, item: typing.Any) -> None:
    """Draws a series as a line with no axes, leaving the cell's room.

    Args:
        ax: The cell's axes.
        item: The series.
    """
    series = np.asarray(item, dtype=float).ravel()
    ax.plot(series, color=_interp_style.INK, lw=0.8)
    ax.margins(y=0.08)
    end = max(len(series) - 1, 1) * (1.0 + _PAD / _SERIES_WIDTH)
    ax.set_xlim(0.0, end)


def _rule(ax: mpl_axes.Axes, group: str) -> mpl_axes.Axes:
    """Draws a group's rule across the strips, with its label above it.

    Args:
        ax: The axes across the strips.
        group: The group's label.

    Returns:
        ``ax``.
    """
    ax.set_axis_off()
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axhline(0.2, color=_interp_style.BASELINE, lw=0.6, gid="rule")
    ax.text(
        0.0,
        0.3,
        group,
        va="bottom",
        fontsize="x-small",
        color=_interp_style.INK_SECONDARY,
        fontweight="bold",
    )
    return ax


def _caption(signed: bool, emphasized: bool, max_text: int | None) -> str:
    """What the cells of :func:`plot_rows` are.

    Args:
        signed: Whether a cell of values is drawn.
        emphasized: Whether ``emphasize`` was given.
        max_text: ``max_text`` of :func:`plot_rows`.

    Returns:
        A caption of a few sentences.
    """
    text = (
        "wrapped to its cell"
        if max_text is None
        else f"cut at {max_text} characters"
    )
    caption = (
        "One strip per row: an image as a thumbnail, a series as a line,"
        f" a text {text} and any other value as text."
    )
    if signed:
        caption += (
            " Bars: each row's value, solid where positive and hatched where"
            " negative, on one scale symmetric about zero."
        )
    if emphasized:
        caption += (
            " Bold: equal to the reference row; semibold: within 5% of the"
            " column's interquartile range."
        )
    return caption


_MOVES = {True: ("helps", "hurts"), False: ("raises", "lowers")}


@mpl.rc_context(_interp_style.RC_PARAMS)
def plot_neighbors(  # noqa: GS030 - scikit-learn's X.
    context_explanation: interp.ContextExplanation,
    row: int,
    *,
    X: pd.DataFrame,
    X_context: pd.DataFrame,
    metric: str | None = None,
    max_neighbors: int = 4,
    columns: Sequence[str] | None = None,
    sort: str = "influence",
    explanation: interp.Explanation | None = None,
    max_text: int | None = None,
) -> RowsPlot:
    """Draws an explained row and the context rows that most move its score.

    A table of :func:`plot_rows`: the explained row first, then the
    ``max_neighbors`` context rows of largest positive influence on its
    metric (they help a score, or raise the mean), then the
    ``max_neighbors`` of most negative, after a rule labelled with each
    group. Each strip holds the row's target, a context row's with its
    difference from the explained row's, its influence and its columns; a
    tabular value equal to the explained row's is bold, and a number
    within 5% of its column's interquartile range over the rows drawn of
    the explained row's semibold. A context row of no influence is in
    neither group.

    Args:
        context_explanation: The attributions of
            :func:`lazy.interp.explain_context`.
        row: The position of an explained row.
        X: The explained rows, as given to
            :func:`lazy.interp.explain_context`, as a table.
        X_context: The context that was explained, as a table with the
            columns drawn.
        metric: The name of one of the explanation's metrics; ``None`` for
            the first.
        max_neighbors: The most context rows of each group.
        columns: The columns to draw, in order; ``None`` for the columns
            of items, then the explained row's 4 tabular columns of
            largest absolute attribution in ``explanation``, or, without
            it, the first 4.
        sort: The order within each group: ``"influence"``, from the
            largest absolute influence, or ``"target"``, from the lowest
            target.
        explanation: The attributions of :func:`lazy.interp.explain` of
            the same rows, for the default columns and the columns'
            modalities; its metric of the same name is read, else its
            first. ``None`` for none.
        max_text: The most characters a text shows, as
            :func:`plot_rows` takes it.

    Returns:
        The figure, its axes, what each strip shows, with the influence
        under ``influence``, and a caption.

    Raises:
        ValueError: If ``row`` is not an explained row, ``metric`` names no
            metric of the explanation, ``X`` is not a table of the
            explained rows, ``X_context`` is not a table that holds the
            explained context rows and the columns drawn,
            ``max_neighbors`` is not a positive integer, ``sort`` is
            neither ``"influence"`` nor ``"target"``, ``sort="target"``
            without the targets, or ``explanation`` is not one of the
            explained rows.
    """
    context = context_explanation
    n_rows = context.values.shape[1]
    attribution._check_row("row", row, n_rows)  # noqa: SLF001 - one check.
    position = interp._metric_index(context.metrics, metric)  # noqa: SLF001 - the metric lookup explain uses.
    chosen = context.metrics[position]
    if max_neighbors is None:
        raise ValueError("max_neighbors must be a positive integer: None")
    attribution._check_most("max_neighbors", max_neighbors)  # noqa: SLF001 - one check.
    if sort not in ("influence", "target"):
        raise ValueError(f"sort must be 'influence' or 'target': {sort=}")
    if not (isinstance(X, pd.DataFrame) and len(X) == n_rows):
        raise ValueError(
            f"X must be a table of the {n_rows} explained rows, in order:"
            f" {type(X).__name__} of {len(X)} rows"
        )
    if not (
        isinstance(X_context, pd.DataFrame)
        and len(X_context) > context.context_rows.max()
    ):
        raise ValueError(
            "X_context must be the table that explain_context was given,"
            f" with context row {context.context_rows.max()}:"
            f" {type(X_context).__name__} of {len(X_context)} rows"
        )
    if explanation is not None and explanation.values.shape[1] != n_rows:
        raise ValueError(
            f"explanation must explain the {n_rows} rows of X:"
            f" {explanation.values.shape[1]} rows"
        )
    has_targets = context.y_context is not None and context.y is not None
    if sort == "target" and not has_targets:
        raise ValueError(
            "sort='target' needs the targets, which explain_context keeps:"
            " this ContextExplanation has none"
        )
    modalities = (
        dict(explanation.modalities)
        if explanation is not None and explanation.modalities is not None
        else row_lib._item_kinds(X)  # noqa: SLF001 - one inference.
    )
    shown, ranked = _neighbor_columns(
        X, columns, modalities, explanation, chosen.name, row
    )
    missing = [name for name in shown if name not in X_context.columns]
    if missing:
        raise ValueError(f"X_context must hold the columns drawn: {missing}")

    influence = context.values[position, row]
    targets = (
        context.y_context[context.context_rows]
        if context.y_context is not None
        else np.full(len(influence), np.nan)
    )
    order = np.argsort(-influence, kind="stable")
    helps = [k for k in order if influence[k] > 0][:max_neighbors]
    hurts = [k for k in order[::-1] if influence[k] < 0][:max_neighbors]
    if sort == "target":
        helps.sort(key=lambda k: targets[k])
        hurts.sort(key=lambda k: targets[k])
    chosen_rows = context.context_rows[helps + hurts]
    frame = pd.concat(
        [X.iloc[[row]][shown], X_context.iloc[chosen_rows][shown]],
        ignore_index=True,
    )
    truth = np.nan if context.y is None else float(context.y[row])
    words = _MOVES[chosen.directed]
    groups = {
        word: list(members)
        for word, members in zip(
            words,
            (
                range(1, 1 + len(helps)),
                range(1 + len(helps), 1 + len(helps) + len(hurts)),
            ),
            strict=True,
        )
        if members
    }
    method = attribution._CONTEXT_LABELS[context.method]  # noqa: SLF001 - shared labels.
    verbs = [word[:-1] for word in words]
    drawn = plot_rows(
        frame,
        range(len(frame)),
        columns=shown,
        values=[np.nan, *influence[helps + hurts]],
        labels=[f"explained {row}", *(f"context {r}" for r in chosen_rows)],
        targets=([truth, *targets[helps + hurts]] if has_targets else None),
        differences=(
            [np.nan, *(targets[helps + hurts] - truth)] if has_targets else None
        ),
        emphasize={str(k): v for k, v in X.iloc[row].items()},
        groups=groups,
        max_text=max_text,
        modalities={k: v for k, v in modalities.items() if k in shown},
        value_label="influence",
        color=_interp_style.METRIC_COLORS.get(
            chosen.name, _interp_style.CATEGORICAL[0]
        ),
        title=(
            f"Explained row {row} and the context rows that most"
            f" {verbs[0]} and {verbs[1]} its {chosen.label}\n"
            f"({method[0].lower() + method[1:]})"
            + (
                ""
                if context.n_members is None
                else f" (ensemble of {context.n_members})"
            )
        ),
    )
    drawn.axes[1, 0].texts[0].set_fontweight("bold")
    influence_is = attribution._INFLUENCE[context.method].format(  # noqa: SLF001 - one sentence.
        "the explained row's"
    )
    by = ", by target" if sort == "target" else ""
    caption = (
        f"The explained row, then the context rows of largest positive"
        f" influence on its {chosen.label} ({words[0]}) and of most negative"
        f" ({words[1]}), up to {max_neighbors} each{by}. A context row's"
        f" influence: {influence_is}. Bars: solid where positive, hatched"
        " where negative, on one scale."
    )
    if has_targets:
        caption += (
            " Target: a context row's, with its difference from the"
            " explained row's in parentheses."
        )
    if columns is None:
        tabular = [name for name in shown if name not in modalities]
        how = f"the first {len(tabular)} tabular columns"
        if ranked and explanation is not None:
            label = attribution._METHOD_LABELS.get(  # noqa: SLF001 - shared labels.
                explanation.method, explanation.method
            )
            how = (
                f"the {len(tabular)} tabular columns of largest absolute"
                f" attribution for the explained row ({label.lower()})"
            )
        caption += f" Columns: the columns of items, then {how}."
    caption += (
        " Bold: equal to the explained row; semibold: within 5% of the"
        " column's interquartile range over the rows drawn."
    )
    drawn.caption = caption
    return drawn


def _neighbor_columns(
    X: pd.DataFrame,
    columns: Sequence[str] | None,
    modalities: Mapping[str, str],
    explanation: interp.Explanation | None,
    metric: str,
    row: int,
) -> tuple[list[str], bool]:
    """The columns that :func:`plot_neighbors` draws, in order.

    Args:
        X: The explained rows.
        columns: ``columns`` of :func:`plot_neighbors`.
        modalities: The modality of each column of items.
        explanation: ``explanation`` of :func:`plot_neighbors`.
        metric: The name of the metric drawn.
        row: The explained row.

    Returns:
        The columns, and whether the tabular ones are ranked by
        ``explanation``.

    Raises:
        ValueError: If ``columns`` names no column of ``X``.
    """
    if columns is not None:
        return _columns(X, columns, modalities), False
    every = _columns(X, None, modalities)
    items = [name for name in every if name in modalities]
    tabular = [name for name in every if name not in modalities]
    if explanation is None:
        return items + tabular[:_N_TABULAR], False
    top = explanation if explanation.columns is None else explanation.columns
    names = [one.name for one in top.metrics]
    values = top.values[names.index(metric) if metric in names else 0, row]
    ranked = [
        top.feature_names[k]
        for k in np.argsort(-np.abs(values), kind="stable")
        if top.feature_names[k] in tabular
    ]
    return items + list(dict.fromkeys(ranked))[:_N_TABULAR], True
