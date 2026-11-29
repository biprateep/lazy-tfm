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

import matplotlib as mpl
from matplotlib import axes as mpl_axes
from matplotlib import colors
from matplotlib import figure as mpl_figure
from matplotlib import ticker
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy import _granularity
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
# The height of a row of an expanded column's features, in inches.
_ROW_HEIGHT = 1.7
# The bounds, in inches, of the height of a row of image heat maps, which
# otherwise follows the image's aspect ratio.
_IMAGE_HEIGHT = (1.7, 3.6)
# The levels of features drawn in their native form, and what a row of each
# is "by".
_UNITS = {
    "element": "element",
    "patch": "patch",
    "embedding": "embedding dimension",
    "component": "component",
}


@dataclasses.dataclass
class ImportancePlot:
    """A figure of importances, with the numbers it draws.

    Attributes:
        figure: The figure, or the subfigure, of the axes.
        axes: The top row's axes, one per metric, in the order of the
            metrics.
        importance: The numbers the top row draws: the table of
            :meth:`lazy.interp.Explanation.importance` at the column level,
            with the features drawn as rows, from the top bar to the
            bottom one.
        caption: What the bars and the error bars are, in a sentence or
            two, for the figure's caption.
        rows: The axes of the rows below, one per expanded source column,
            from the top: its name -> one axes per metric.
    """

    figure: mpl_figure.Figure | mpl_figure.SubFigure
    axes: tuple[mpl_axes.Axes, ...]
    importance: pd.DataFrame
    caption: str
    rows: Mapping[str, tuple[mpl_axes.Axes, ...]] = dataclasses.field(
        default_factory=dict
    )


@mpl.rc_context(_interp_style.RC_PARAMS)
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
    max_expanded: int | Mapping[str, int | None] | None = None,
    hide_zeros: bool = True,
    scale: str = "auto",
    items: Mapping[str, Sequence[npt.ArrayLike]] | None = None,
    example: int | None = None,
    patch: int | tuple[int, int] | None = None,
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

    The top row draws the column level, each source column one bar: the
    explanation's ``columns`` when ``expand`` opened a column. In a new
    figure, each opened column then gets a row below, in the order of the
    top row, its panels under the top row's, which draws its features as
    they are, with the same ``signed``:

    * elements, or patches, of items with two or more axes, such as
      images: a heat map on the grid of the patches, or of the pixels
      summed over the channels, diverging around zero when ``signed``, as
      tall as the image's aspect ratio makes it; with ``example``, that
      explained row's own attributions over its own image;
    * elements of series: bars along the series;
    * reduced columns and an embedding's columns: horizontal bars of the
      components, or dimensions, of largest importance, ranked as the top
      row's bars are, at most ``max_expanded``.

    For a gradient method, ``patch`` sums the attributions to each pixel
    of an image column, its ``item_values``, into patches as it draws:
    each image column then gets a row of heat maps on the grid of the
    patches, opened by ``expand`` or not. A removal method has no such
    sums, since removing a patch is not removing its pixels one by one.

    Error bars, ``order``, ``max_features`` and ``hide_zeros`` apply to the
    top row only. With ``ax``, only the top row is drawn. The text takes
    the fonts of the attribution figures, matplotlib's sans-serif, whether
    or not :func:`lazy.plotting.use_style` set the paper fonts.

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
        interval: The quantiles of the interval.
        order: The features to draw, from the top bar down, each once; by
            default every feature, by the absolute importance of the first
            metric, the largest on top.
        max_features: The most features to draw, the first of ``order``;
            ``None`` for all. The caption counts those left out.
        max_expanded: The most features of an expanded column's row to
            draw: the dimensions of an embedding, or the components of a
            reduction, of largest importance. An integer for every
            row, or a column's name -> its own, the others taking
            ``max_features``; ``None`` for ``max_features`` in every row.
            Image rows draw every patch.
        hide_zeros: Whether to leave out the features whose importance,
            and interval, is exactly zero in every metric drawn, such as a
            constant column; the caption counts them.
        scale: The scale of each panel's values: ``"linear"``,
            ``"symlog"`` (linear up to the second-largest bar, logarithmic
            beyond), or ``"auto"``, which is ``"symlog"`` in a panel whose
            largest bar is over ten times the next and ``"linear"``
            otherwise. The axis label and the caption state a log scale.
            It applies to the top row.
        items: For a column whose elements are drawn as a heat map, the
            explained rows' items, in order, such as their images: the
            column's name -> arrays of the items' shape. Only ``example``
            uses them. ``None`` for none.
        example: The position of an explained row, whose own attributions
            the heat maps then draw over its own item from ``items``,
            instead of the mean over the rows; ``None`` for the mean.
        patch: For a gradient method, the patch of an image's pixels, in
            rows and columns, that its heat maps draw: an integer for a
            square, or a pair; ``None`` for the features of ``expand``.
        ax: The axes to draw into: one axes for one metric, or one per
            metric; new axes if ``None``. Only the top row is drawn.
        fig: The figure to lay the panels out in, if ``ax`` is ``None``; a
            new figure if ``None``.

    Returns:
        The figure, its axes, the numbers drawn and a caption.

    Raises:
        ValueError: If ``metric`` names no metric of the explanation, if
            ``scale`` is not one of the scales, if ``example`` is not a
            row of the explanation or of ``items``, or its item does not
            fit its column's pixels, with ``uncertainty="method"`` for a
            method that keeps no error of its own, or with ``patch`` for a
            method other than a gradient method, an explanation with no
            image in its ``item_values``, or ``ax``.
    """
    if scale not in _SCALES:
        raise ValueError(f"scale must be one of {_SCALES}: {scale=}")
    sizes = _check_patch(explanation, patch)
    if sizes is not None and ax is not None:
        raise ValueError("patch draws rows that ax leaves out: pass no ax")
    if example is not None:
        if uncertainty is not None:
            raise ValueError("example draws one row: pass no uncertainty")
        explanation = _one_row(explanation, example)
    if ax is not None and fig is not None:
        raise ValueError("pass ax or fig, not both")
    _check_most("max_features", max_features)
    if isinstance(max_expanded, Mapping):
        for name, most in max_expanded.items():
            _check_most(f"max_expanded[{name!r}]", most)
    else:
        _check_most("max_expanded", max_expanded)
    top = explanation if explanation.columns is None else explanation.columns
    _check_order(order, top.feature_names)
    frame = top.importance(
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
    order = list(order)
    drawn = frame.select_dtypes("number").to_numpy()
    zero = set(frame.index[(drawn == 0).all(axis=1)]) if hide_zeros else set()
    kept = [name for name in order if name not in zero]
    shown = kept[:max_features]
    hidden = (len(order) - len(kept), len(kept) - len(shown))
    frame = frame.loc[shown]
    created = not axes
    opened = _opened(explanation, top, order) if created else []
    patches = (
        {}
        if sizes is None
        else _patches(explanation, sizes, chosen, signed=signed)
    )
    if patches:
        rank = {name: k for k, name in enumerate(order)}
        opened = sorted(
            [
                *((source, "patch") for source in patches),
                *(one for one in opened if one[0] not in patches),
            ],
            key=lambda one: rank.get(one[0], len(rank)),
        )
    caps = {
        source: (
            max_expanded.get(source, max_features)
            if isinstance(max_expanded, Mapping)
            else max_features
            if max_expanded is None
            else max_expanded
        )
        for source, _ in opened
    }
    rows: dict[str, tuple[mpl_axes.Axes, ...]] = {}
    if created:
        figure = fig if fig is not None else _figure(len(chosen), len(frame))
        # A subfigure has no size of its own, only its box.
        width = figure.bbox.width / figure.dpi
        top_height = figure.bbox.height / figure.dpi
        panel = width / len(chosen)
        heights = [
            _row_height(
                explanation,
                source,
                level,
                panel,
                caps[source],
                None if source not in patches else list(patches[source].index),
            )
            for source, level in opened
        ]
        if fig is None:
            figure.set_figheight(top_height + sum(heights))
        grid = figure.add_gridspec(
            1 + len(opened), len(chosen), height_ratios=[top_height, *heights]
        )
        axes = [figure.add_subplot(grid[0, 0])]
        axes += [
            figure.add_subplot(grid[0, k], sharey=axes[0])
            for k in range(1, len(chosen))
        ]
        rows = {
            source: tuple(
                figure.add_subplot(grid[1 + r, k]) for k in range(len(chosen))
            )
            for r, (source, _) in enumerate(opened)
        }
        stage = frame.attrs["stage"] or "the input"
        label = _METHOD_LABELS.get(frame.attrs["method"], frame.attrs["method"])
        kind = "attribution" if signed else "absolute attribution"
        levels = [*frame.attrs["levels"], *(level for _, level in opened)]
        pooled = (
            ""
            if explanation.n_members is None
            else f" (ensemble of {explanation.n_members})"
        )
        figure.suptitle(
            f"{label} at {stage}{_level(levels)}{pooled}: "
            + (f"mean {kind}" if example is None else f"{kind}, row {example}"),
            color=_interp_style.INK,
            x=0.0,
            ha="left",
            fontweight="bold",
        )
    level_of = dict(zip(top.feature_names, top.levels, strict=False))
    labels = [
        f"{name} (mixed)" if level_of.get(name) == "mixed" else name
        for name in frame.index
    ]
    logs = [
        _bars(axis, frame, one, scale=scale, labels=labels)
        for one, axis in zip(chosen, axes, strict=True)
    ]
    if created:
        for axis in axes[1:]:
            axis.tick_params(axis="y", labelleft=False)
    shapes, cropped = _draw_rows(
        explanation,
        opened,
        rows,
        chosen,
        signed=signed,
        items=items or {},
        example=example,
        most=caps,
        patches=patches,
    )
    caption = _caption(frame.attrs, hidden, any(logs))
    caption += _rows_caption(
        shapes, signed, uncertainty is not None, example, cropped
    )
    return ImportancePlot(axes[0].figure, tuple(axes), frame, caption, rows)


def _one_row(explanation: interp.Explanation, row: int) -> interp.Explanation:
    """The attributions of one explained row, its column level included.

    Args:
        explanation: The attributions.
        row: The position of the explained row.

    Returns:
        The explanation of that row alone, as one explained row.

    Raises:
        ValueError: If ``row`` is not an explained row.
    """
    n_rows = explanation.values.shape[1]
    if not (
        isinstance(row, numbers.Integral)
        and not isinstance(row, bool)
        and 0 <= row < n_rows
    ):
        raise ValueError(f"example must be a row of the {n_rows}: {row=}")
    keep = slice(row, row + 1)

    def cut(array: typing.Any) -> typing.Any:
        """The row of an array whose second axis is the rows."""
        return None if array is None else array[:, keep]

    columns = explanation.columns
    return dataclasses.replace(
        explanation,
        values=explanation.values[:, keep],
        full_values=cut(explanation.full_values),
        base_values=cut(explanation.base_values),
        smoothing_gap=cut(explanation.smoothing_gap),
        # Error bars are refused for one row, so its draws are not kept.
        draws=None,
        item_values=None
        if explanation.item_values is None
        else {name: cut(one) for name, one in explanation.item_values.items()},
        columns=None if columns is None else _one_row(columns, row),
    )


# What each method that keeps its draws draws, for the caption.
_DRAWS = {
    "permutation": "shuffles",
    "shapley": "antithetic pairs of permutations",
}


def _check_patch(
    explanation: interp.Explanation, patch: int | tuple[int, int] | None
) -> tuple[int, int] | None:
    """``patch`` of :func:`plot_importance`, checked.

    Args:
        explanation: The attributions.
        patch: ``None``, a positive integer or a pair of them.

    Returns:
        The patch's rows and columns, or ``None``.

    Raises:
        ValueError: If ``patch`` is not ``None``, a positive integer or a
            pair of them, or the explanation is not of a gradient method
            or holds no image in its ``item_values``.
    """
    from lazy import interp as interp_lib  # noqa: PLC0415 - a cycle.

    if patch is None:
        return None
    sizes = _granularity.check_patch(patch, "patch")
    if len(sizes) == 1:
        sizes *= 2
    if len(sizes) != 2:
        raise ValueError(
            f"patch must be a positive integer or a pair of them: {patch=}"
        )
    if explanation.method not in interp_lib._GRADIENT_METHODS:  # noqa: SLF001 - the methods' own list.
        raise ValueError(
            f"patch sums a gradient method's attributions to pixels; for"
            f" {explanation.method!r}, the patch defines the features, which"
            " are removed whole, so give it to explain(expand={column:"
            " ('elements', patch)})"
        )
    if not any(
        one.ndim >= 4 for one in (explanation.item_values or {}).values()
    ):
        raise ValueError(
            "patch needs the attributions to an image's pixels, and this"
            " explanation's item_values hold none"
        )
    return int(sizes[0]), int(sizes[1])


def _patches(
    explanation: interp.Explanation,
    sizes: tuple[int, int],
    chosen: Sequence[interp.Metric],
    *,
    signed: bool,
) -> dict[str, pd.DataFrame]:
    """The importances of the patches of each image of ``item_values``.

    A row's attribution to a patch is the sum over its pixels and
    channels; a patch's importance is its mean over the rows, or that of
    its absolute value.

    Args:
        explanation: The attributions of a gradient method.
        sizes: The patch's rows and columns.
        chosen: The metrics, one per panel.
        signed: Whether the importances are signed.

    Returns:
        For each column of items with two or more axes, such as images,
        a table with a row per patch, named ``<column>[0:8, 0:8]``, and a
        column of importances per metric.
    """
    names = [one.name for one in explanation.metrics]
    found = {}
    for source, held in (explanation.item_values or {}).items():
        if held.ndim < 4:
            continue
        n_rows = held.shape[1]
        patch_names, patch_of = _granularity.element_features(
            source, held.shape[2:], sizes
        )
        n_patches = len(patch_names)
        index = (np.arange(n_rows)[:, None] * n_patches + patch_of).ravel()
        columns = {}
        for one in chosen:
            flat = held[names.index(one.name)].reshape(n_rows, -1)
            sums = np.bincount(
                index, weights=flat.ravel(), minlength=n_rows * n_patches
            ).reshape(n_rows, n_patches)
            columns[one.name] = (sums if signed else np.abs(sums)).mean(axis=0)
        found[source] = pd.DataFrame(columns, index=patch_names)
    return found


def _sources(explanation: interp.Explanation) -> tuple[str, ...]:
    """Each feature's source column.

    Args:
        explanation: The attributions.

    Returns:
        Its ``sources``, or, for an explanation made by hand without them,
        each feature as its own source; :func:`_opened` then opens none.
    """
    return explanation.sources or explanation.feature_names


def _opened(
    explanation: interp.Explanation,
    top: interp.Explanation,
    order: Sequence[str],
) -> list[tuple[str, str]]:
    """The source columns that ``expand`` opened, and their features' level.

    Args:
        explanation: The attributions, at the granularity of ``expand``.
        top: Their column level, which the top row draws.
        order: The top row's features, from the top bar down.

    Returns:
        One (source, level) per opened source column, in the order of
        ``order``, those outside it last.
    """
    if top is explanation or not explanation.sources:
        return []
    levels = explanation.levels or ("embedding",) * len(
        explanation.feature_names
    )
    found: dict[str, str] = {}
    for name, source, level in zip(
        explanation.feature_names, _sources(explanation), levels, strict=True
    ):
        if name not in top.feature_names:
            found.setdefault(source, level)
    rank = {name: k for k, name in enumerate(order)}
    return sorted(found.items(), key=lambda one: rank.get(one[0], len(rank)))


def _draw_rows(
    explanation: interp.Explanation,
    opened: Sequence[tuple[str, str]],
    rows: Mapping[str, Sequence[mpl_axes.Axes]],
    chosen: Sequence[interp.Metric],
    *,
    signed: bool,
    items: Mapping[str, Sequence[npt.ArrayLike]],
    example: int | None,
    most: Mapping[str, int | None],
    patches: Mapping[str, pd.DataFrame],
) -> tuple[list[str], bool]:
    """Draws each opened column's features, a row a column.

    Args:
        explanation: The attributions, at the granularity of ``expand``.
        opened: Each opened column and its features' level, from the top.
        rows: The axes of each opened column's row, one per metric.
        chosen: The metrics, one per panel.
        signed: ``signed`` of :func:`plot_importance`.
        items: ``items`` of :func:`plot_importance`.
        example: ``example`` of :func:`plot_importance`.
        most: The most features to draw of each opened column; ``None``
            for all.
        patches: The importances of the patches of the columns that
            ``patch`` sums, which their rows draw.

    Returns:
        A tuple (shapes, cropped): what each row draws, ``"image"``,
        ``"series"``, ``"embedding"`` or ``"component"``, from the top;
        and whether a heat map has a border of no attribution, as
        :func:`_heat` returns it.

    Raises:
        ValueError: If ``example`` is not a row of ``items``, or its item
            does not fit the pixels.
    """
    if not opened:
        return [], False
    frame = explanation.importance([one.name for one in chosen], signed=signed)
    sources = np.array(_sources(explanation))
    shapes = []
    cropped = False
    for source, level in opened:
        mine = (
            patches[source]
            if source in patches
            else frame.loc[
                np.array(explanation.feature_names)[sources == source]
            ]
        )
        names = list(mine.index)
        shape = _shape(level, names, source)
        shapes.append(shape)
        unit = "pixel" if shape == "image" and level == "element" else None
        # One order of an embedding's dimensions, or a reduction's
        # components, for every panel, by the first metric, as the top row
        # orders its features.
        ranked = np.argsort(
            -np.abs(mine[chosen[0].name].to_numpy()), kind="stable"
        )
        for k, (one, axis) in enumerate(zip(chosen, rows[source], strict=True)):
            values = mine[one.name].to_numpy()
            if shape == "image":
                item = None
                if example is not None and source in items:
                    if not 0 <= example < len(items[source]):
                        raise ValueError(
                            f"example must be a row of items[{source!r}],"
                            f" of {len(items[source])}: {example=}"
                        )
                    # By position, as the explained rows are numbered.
                    item = np.asarray(list(items[source])[example])
                cropped |= _heat(axis, names, values, source, signed, item)
            elif shape == "series":
                _series(axis, names, values, source, one)
            else:
                prefix = "dim" if shape == "embedding" else "pc"
                _ranked(
                    axis,
                    values,
                    ranked[: most[source]],
                    one,
                    prefix=prefix,
                    labelled=k == 0,
                )
            # The row's label stands on the left of its first panel, as the
            # top row's feature names do.
            label = ""
            if k == 0:
                row = (
                    ""
                    if example is None or shape != "image"
                    else (f", row {example}")
                )
                by = unit or _UNITS.get(level, level)
                label = f"{source}{row}\nby {by}"
            axis.set_ylabel(label, color=_interp_style.INK, fontsize="small")
    return shapes, cropped


def _shape(level: str, names: Sequence[str], source: str) -> str:
    """How a row draws an opened column's features.

    Args:
        level: The features' level.
        names: Their names.
        source: Their source column.

    Returns:
        ``"image"`` for elements, or patches, of items of two or more
        axes; ``"series"`` for those of one axis; ``"embedding"`` or
        ``"component"`` otherwise, by ``level``.
    """
    if level in ("element", "patch"):
        n_axes = len(_bounds(names[0], source))
        return "image" if n_axes >= 2 else "series"
    return "embedding" if level == "embedding" else "component"


def _bounds(name: str, source: str) -> list[tuple[int, int]]:
    """The bounds of an element's, or a patch's, index along each axis.

    Args:
        name: Its name, ``<source>[i, j, k]`` or ``<source>[0:16, 16:32]``.
        source: Its source column.

    Returns:
        One (start, stop) per axis that the name gives.
    """
    bounds = []
    for part in name[len(source) + 1 : -1].split(", "):
        start, _, stop = part.partition(":")
        bounds.append((int(start), int(stop) if stop else int(start) + 1))
    return bounds


def _heat(
    ax: mpl_axes.Axes,
    names: Sequence[str],
    values: npt.NDArray[np.float64],
    source: str,
    signed: bool,
    item: npt.NDArray[typing.Any] | None,
) -> bool:
    """Draws the importances of an image's elements, or patches, as a map.

    The axes after the first two are summed, such as an image's channels.
    Over an item, drawn in grey, the map is on its pixels, translucent.

    Args:
        ax: The axes to draw into.
        names: The features' names.
        values: Their importances, shape (n_features,).
        source: Their source column.
        signed: Whether the importances are signed.
        item: The item to draw under the map, or ``None``.

    Returns:
        Whether the map, not all zero, has a first or last row or column
        of exactly zero: pixels that, as outside a pretrained encoder's
        crop, never reach the network.

    Raises:
        ValueError: If ``item`` does not fit the pixels.
    """
    bounds = [_bounds(name, source)[:2] for name in names]
    starts = [sorted({one[axis][0] for one in bounds}) for axis in (0, 1)]
    grid = np.zeros([len(one) for one in starts])
    pixels = np.zeros([max(one[axis][1] for one in bounds) for axis in (0, 1)])
    for ((r0, r1), (c0, c1)), value in zip(bounds, values, strict=True):
        grid[starts[0].index(r0), starts[1].index(c0)] += value
        pixels[r0:r1, c0:c1] += value
    top = float(np.abs(grid).max()) or 1.0
    norm = (
        colors.CenteredNorm(0.0, top) if signed else colors.Normalize(0.0, top)
    )
    cmap = _interp_style.DIVERGING if signed else _interp_style.SEQUENTIAL
    shown = grid
    if item is not None:
        if item.shape[:2] != pixels.shape:
            raise ValueError(
                f"the item of {source!r} must have {pixels.shape} pixels"
                f" along its first two axes: {item.shape=}"
            )
        grey = item.mean(axis=tuple(range(2, item.ndim)))
        ax.imshow(grey, cmap="gray", interpolation="nearest")
        shown = pixels
    image = ax.imshow(
        shown,
        cmap=cmap,
        norm=norm,
        alpha=0.55 if item is not None else 1.0,
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    # In axes coordinates, which an equal aspect fits to the image, so the
    # bar is exactly as wide as the map.
    bar = ax.figure.colorbar(
        image,
        cax=ax.inset_axes((0.0, -0.08, 1.0, 0.035)),
        orientation="horizontal",
    )
    if bar.solids is not None:
        bar.solids.set_alpha(1.0)
    bar.set_ticks([-top, 0.0, top] if signed else [0.0, top])
    bar.ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2g"))
    bar.outline.set_visible(False)
    bar.ax.tick_params(
        labelsize="x-small", length=2, labelcolor=_interp_style.INK_SECONDARY
    )
    edges = (pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1])
    return bool(pixels.any()) and any(not edge.any() for edge in edges)


def _series(
    ax: mpl_axes.Axes,
    names: Sequence[str],
    values: npt.NDArray[np.float64],
    source: str,
    metric: interp.Metric,
) -> None:
    """Draws the importances of a series' elements, or patches, as bars.

    Args:
        ax: The axes to draw into.
        names: The features' names.
        values: Their importances, shape (n_features,).
        source: Their source column.
        metric: The metric of this panel.
    """
    bounds = np.array([_bounds(name, source)[0] for name in names])
    ax.bar(
        bounds[:, 0],
        values,
        width=bounds[:, 1] - bounds[:, 0],
        align="edge",
        color=_interp_style.METRIC_COLORS[metric.name],
        linewidth=0,
    )
    _quiet_columns(ax, "position in the series")


def _ranked(
    ax: mpl_axes.Axes,
    values: npt.NDArray[np.float64],
    top: npt.NDArray[np.intp],
    metric: interp.Metric,
    *,
    prefix: str,
    labelled: bool,
) -> None:
    """Draws an expanded column's features of largest importance as bars.

    Like the top row: horizontal bars of the features of ``top``, such as
    an embedding's dimensions or a reduction's components, the first on
    top, each labelled by its index among them. The axis label gives the
    share of the total absolute importance that they carry.

    Args:
        ax: The axes to draw into.
        values: The importances of the column's features, in their order,
            shape (n_features,).
        top: The features to draw, in order, shape (k,).
        metric: The metric of this panel.
        prefix: What a label puts before a feature's index, such as
            ``"dim"`` or ``"pc"``.
        labelled: Whether to label the features, on the first panel.
    """
    positions = np.arange(len(top))[::-1]
    ax.barh(
        positions,
        values[top],
        height=_BAR_HEIGHT,
        color=_interp_style.METRIC_COLORS[metric.name],
        linewidth=0,
    )
    ax.axvline(0.0, color=_interp_style.BASELINE, lw=0.8, zorder=2.5)
    ax.set_yticks(positions, [f"{prefix} {k}" for k in top] if labelled else [])
    _quiet_axes(ax)
    ax.tick_params(axis="y", labelsize="small")
    ax.tick_params(axis="x", labelsize="small")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    total = np.abs(values).sum()
    share = np.abs(values[top]).sum() / total if total > 0 else 0.0
    ax.set_xlabel(
        f"{metric.units}; top {len(top)} of {len(values)}:"
        f" {share:.0%} of total",
        color=_interp_style.INK_SECONDARY,
        fontsize="small",
    )


def _quiet_columns(ax: mpl_axes.Axes, label: str) -> None:
    """Makes a panel of vertical bars recede behind them, with a zero line.

    Args:
        ax: The axes of the panel.
        label: The label of its horizontal axis.
    """
    ax.axhline(0.0, color=_interp_style.BASELINE, lw=0.8, zorder=2.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set(color=_interp_style.BASELINE, linewidth=0.6)
    ax.grid(axis="y", color=_interp_style.GRID, linewidth=0.6)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(
        which="both",
        top=False,
        right=False,
        length=2,
        width=0.6,
        color=_interp_style.BASELINE,
        labelcolor=_interp_style.INK_SECONDARY,
        labelsize="x-small",
    )
    ax.set_xlabel(label, color=_interp_style.INK_SECONDARY, fontsize="x-small")


def _level(levels: Sequence[str]) -> str:
    """The granularity of an explanation's features, for a title.

    Args:
        levels: Each feature's level, as ``Explanation.levels`` gives it.

    Returns:
        ``", by column"``, or ``", by column and patch"`` for several
        levels, in the order they first appear; empty with no levels.
    """
    words = {"mixed": "mixed reduced column"}
    distinct = list(dict.fromkeys(words.get(one, one) for one in levels))
    if not distinct:
        return ""
    if len(distinct) == 1:
        return f", by {distinct[0]}"
    return f", by {', '.join(distinct[:-1])} and {distinct[-1]}"


def _check_most(name: str, most: typing.Any) -> None:
    """Checks a most number of features to draw.

    Args:
        name: The argument, for the error.
        most: Its value.

    Raises:
        ValueError: If ``most`` is neither ``None`` nor a positive integer.
    """
    if most is not None and (
        not isinstance(most, numbers.Integral)
        or isinstance(most, bool)
        or most < 1
    ):
        raise ValueError(f"{name} must be a positive integer: {most=}")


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
    """A new figure sized for the top row of panels.

    One panel spans a column, and more span the text, in a row tall enough
    for one bar a feature.

    Args:
        n_panels: The number of panels a row.
        n_features: The number of bars in each top panel.

    Returns:
        The figure, with a constrained layout.
    """
    width, _ = style.figsize("column" if n_panels == 1 else "text")
    height = max(
        style.GOLDEN * width / max(n_panels, 2), 0.9 + 0.2 * n_features
    )
    return plt.figure(figsize=(width, height), layout="constrained")


def _row_height(
    explanation: interp.Explanation,
    source: str,
    level: str,
    panel: float,
    most: int | None,
    names: Sequence[str] | None = None,
) -> float:
    """The height of an opened column's row, in inches.

    A row of image heat maps is as tall as the image's aspect ratio makes a
    panel, within :data:`_IMAGE_HEIGHT`; a row of an embedding's bars, as
    tall as the top row's bars; any other row is :data:`_ROW_HEIGHT`.

    Args:
        explanation: The attributions, at the granularity of ``expand``.
        source: The opened column.
        level: Its features' level.
        panel: The width of a panel, in inches.
        most: The most of its features to draw; ``None`` for all.
        names: Its features' names; ``None`` for those of the
            explanation.

    Returns:
        The height.
    """
    if names is None:
        names = [
            name
            for name, one in zip(
                explanation.feature_names, _sources(explanation), strict=True
            )
            if one == source
        ]
    shape = _shape(level, names, source)
    if shape in ("embedding", "component"):
        return 0.7 + 0.2 * min(len(names), most or len(names))
    if shape != "image":
        return _ROW_HEIGHT
    bounds = [_bounds(name, source) for name in names]
    rows, columns = (max(one[axis][1] for one in bounds) for axis in (0, 1))
    low, high = _IMAGE_HEIGHT
    return float(np.clip(0.8 * panel * rows / columns, low, high))


def _bars(
    ax: mpl_axes.Axes,
    frame: pd.DataFrame,
    metric: interp.Metric,
    *,
    scale: str,
    labels: Sequence[str],
) -> bool:
    """Draws one metric's importances as bars, the first feature on top.

    Args:
        ax: The axes to draw into.
        frame: The importances drawn, as :func:`plot_importance` holds them.
        metric: The metric of this panel.
        scale: ``scale`` of :func:`plot_importance`.
        labels: The label of each feature, in the frame's order.

    Returns:
        Whether the panel is on a symmetric log scale.
    """
    positions = np.arange(len(frame))[::-1]
    values = frame[metric.name].to_numpy()
    error = None
    if frame.attrs["uncertainty"] is not None:
        bounds = frame[[f"{metric.name}_lower", f"{metric.name}_upper"]]
        # A bootstrap interval need not hold its point, though a method's
        # always does; draw it from the point outwards then, rather than
        # fail on a negative length.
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
    ax.set_title(
        metric.label, color=_interp_style.INK, loc="left", fontsize="medium"
    )
    if not len(values):
        # Every feature's importance is zero, and hide_zeros hid them all.
        ax.set_yticks([])
        ax.text(
            0.5,
            0.5,
            "every importance is zero",
            transform=ax.transAxes,
            ha="center",
            color=_interp_style.INK_SECONDARY,
        )
        return False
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
    ax.set_yticks(positions, labels)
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
    caption = (
        f"Bars: each feature's mean {kind} over {rows}."
        if attrs["n_rows"] > 1
        else f"Bars: each feature's {kind} for one explained row."
    )
    if attrs["uncertainty"] == "bootstrap":
        lower, upper = (f"{100 * one:g}" for one in attrs["interval"])
        caption += (
            f" Error bars: the {lower}–{upper}% bootstrap interval over "
            f"{rows}, {attrs['n_resamples']:,} resamples."
        )
    elif attrs["uncertainty"] == "method":
        lower, upper = (f"{100 * one:g}" for one in attrs["interval"])
        draws = _DRAWS[attrs["method"]]
        caption += (
            f" Error bars: the {lower}–{upper}% normal interval of the"
            f" method's own sampling error, the rows fixed, from the"
            f" jackknife standard error over its {attrs['n_draws']:,}"
            f" {draws}."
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


def _rows_caption(
    shapes: Sequence[str],
    signed: bool,
    uncertain: bool,
    example: int | None,
    cropped: bool,
) -> str:
    """What the rows below the top row draw, a sentence a kind of row.

    Args:
        shapes: What each row draws, as :func:`_draw_rows` returns it.
        signed: Whether the importances are signed.
        uncertain: Whether the top row has error bars.
        example: ``example`` of :func:`plot_importance`.
        cropped: Whether a heat map has a border of no attribution.

    Returns:
        The sentences, each after a space; empty with no rows.
    """
    if not shapes:
        return ""
    kind = "mean attribution" if signed else "mean absolute attribution"
    sentences = {
        "image": (
            (
                f" Heat maps: an expanded image column's {kind} over its"
                " pixels or patches"
                if example is None
                else " Heat maps: explained row"
                f" {example}'s own attribution"
                + ("" if signed else " in size")
                + " over its image's pixels or patches, drawn over it"
            )
            + ", summed over channels"
            + (", centred at zero." if signed else ".")
        ),
        "series": (
            f" Bars along a series: an expanded series column's {kind} over"
            " its elements or patches."
        ),
        "component": (
            f" Bars by component: a reduction's components of largest"
            f" {kind} in size by the first metric, in one order, labelled"
            " by their rank in explained variance; each axis gives the"
            " share of the total they carry."
        ),
        "embedding": (
            f" Bars by dimension: an embedding's dimensions of largest"
            f" {kind} in size by the first metric, in one order;"
            " each axis gives the share of the total they carry."
        ),
    }
    caption = " Lower rows: one expanded column each, over the same rows."
    caption += "".join(sentences[one] for one in dict.fromkeys(shapes))
    if cropped:
        caption += (
            " A border of pixels gets no attribution, as the pixels"
            " outside a network's crop do."
        )
    if uncertain:
        caption += " Error bars apply to the top row only."
    return caption
