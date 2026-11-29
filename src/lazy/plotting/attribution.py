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

:func:`plot_buildup` draws the density build-up of one row, from
:func:`lazy.interp.buildup`, as a ridgeline beside a panel per metric of
each step's change in the score. :func:`plot_importance` also draws the
context rows of :func:`lazy.interp.explain_context` as its features, and
:func:`plot_context_density` draws one row's density over the targets of
the context rows that help and hurt it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import itertools
import math
import numbers
import typing

import matplotlib as mpl
from matplotlib import artist as mpl_artist
from matplotlib import axes as mpl_axes
from matplotlib import cm
from matplotlib import collections as mpl_collections
from matplotlib import colors
from matplotlib import figure as mpl_figure
from matplotlib import ticker
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from lazy import _granularity
from lazy import interp
from lazy.plotting import _interp_style
from lazy.plotting import style

__all__ = [
    "BuildupPlot",
    "ContextDensityPlot",
    "ImportancePlot",
    "plot_buildup",
    "plot_context_density",
    "plot_importance",
]

_METHOD_LABELS = {
    "shapley": "Shapley values",
    "loco": "Leave one covariate out",
    "permutation": "Permutation importance",
    "gradient": "Gradient times input",
    "integrated_gradients": "Integrated gradients",
}
# The title of each method of explain_context, whose features are the
# context rows.
_CONTEXT_LABELS = {
    "loo": "Leave one out over the context",
    "gradient": "Gradient times input over the context",
}
# What a context row's influence on explained rows is, by method, with
# whose score it is to fill in.
_INFLUENCE = {
    "loo": "{} score with the whole context minus that without the row",
    "gradient": (
        "the gradient of {} score in the context row's features times"
        " their offsets from the baseline"
    ),
}

# The ratio of the largest feature's reach to the next above which "auto"
# draws a panel on a symmetric log scale: of the largest bar to the next, or
# of the largest absolute attribution over the rows to the next.
_DOMINANCE = 10.0
_SCALES = ("auto", "linear", "symlog")
_KINDS = ("bar", "violin", "beeswarm")
# The thickness of a bar, as a fraction of a row: the rest is air between
# the bars.
_BAR_HEIGHT = 0.62
# The half-height of a violin, and of a beeswarm's band, as a fraction of a
# row.
_HALF = 0.4
# The diameter of a beeswarm's dot, in points.
_DOT = 3.2
# The area of the highlighted row's diamond, and of a violin's mean dot, in
# square points.
_DIAMOND = 30.0
_MEAN_DOT = 18.0
# The half-height of the tick that counts a beeswarm's rows of exactly zero,
# as a fraction of a row.
_ZERO_TICK = 0.2
# The points at which a violin's density is drawn.
_DENSITY_POINTS = 128
# The height of a row of the top panels, and of an expanded column's
# ranked features, per feature, in inches, by kind.
_FEATURE_HEIGHT = {"bar": 0.2, "violin": 0.3, "beeswarm": 0.3}
# The least space between the ticks of a symlog axis, in inches, so that
# labels such as "-10^-2" and "0" do not overlap.
_TICK_GAP = 0.55
# The noun of each kind's marks, for a caption.
_MARKS = {"bar": "Bars", "violin": "Violins", "beeswarm": "Dots"}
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
    explanation: interp.Explanation | interp.ContextExplanation,
    metric: str | Sequence[str] | None = None,
    *,
    kind: str = "bar",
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
    highlight: int | None = None,
    color_by: str | None = None,
    X: pd.DataFrame | npt.ArrayLike | None = None,
    patch: int | tuple[int, int] | None = None,
    ax: mpl_axes.Axes | Sequence[mpl_axes.Axes] | None = None,
    fig: mpl_figure.Figure | None = None,
) -> ImportancePlot:
    """Draws each feature's attributions, a row a feature, a panel a metric.

    The numbers are those of :meth:`lazy.interp.Explanation.importance`,
    with the same ``metric``, ``signed`` and ``uncertainty``. Error bars
    show its interval when ``uncertainty`` is set. A new figure has a title
    that names the method, the stage, the features' levels and the sign,
    such as "Shapley values at the input, by column: mean attribution", its
    panels in one row, and the features labelled on the left of the row.
    Each panel's title names the metric, and its axis the units.

    ``kind`` sets how each feature's attributions are drawn, in the top row
    and in the rows of an embedding's dimensions or a reduction's
    components:

    * ``"bar"``: a bar of the importance, the mean over the explained rows;
    * ``"violin"``: the density of the explained rows' attributions,
      absolute ones when not ``signed``, with a thick bar from their 25th
      to their 75th percentile and the mean as a white dot. The density is
      a Gaussian kernel density estimate, of Scott's bandwidth, in the
      axis's coordinates, so that on a symlog axis its shape is true to
      the axis; it is drawn over the range of the rows, each feature's
      scaled to the same height at its peak. A feature whose rows all
      agree is a line;
    * ``"beeswarm"``: a dot per explained row, spread across its feature's
      row so that no two dots overlap, or squeezed together when they
      would spill out of it. The rows whose attribution is exactly zero
      are no dots but a short tick at zero, labelled with their count.
      The dots are spread each time the figure is drawn, at the axes'
      final size. It costs about ``n_rows`` times the dots that overlap
      one dot, per feature and panel.

    Every kind ranks and leaves out the features by their importance, as
    the bars do. Rows of image heat maps draw the mean in every kind.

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

    A :class:`~lazy.interp.ContextExplanation` draws its context rows as
    the features, a row each, labelled with their targets: each context
    row's influence on the explained rows, with its title naming the
    method over the context, such as "Leave one out over the context:
    mean attribution". ``max_features`` keeps the most influential.

    Error bars, ``order``, ``max_features``, ``hide_zeros`` and the colours
    of ``color_by`` apply to the top row only. With ``ax``, only the top
    row is drawn. The text takes the fonts of the attribution figures,
    matplotlib's sans-serif, whether or not :func:`lazy.plotting.use_style`
    set the paper fonts.

    Args:
        explanation: The attributions to draw, of :func:`lazy.interp.explain`
            or of :func:`lazy.interp.explain_context`.
        metric: The name of one of the explanation's metrics, or a list of
            them, one panel each; ``None`` for every metric.
        kind: How to draw each feature's attributions: ``"bar"``,
            ``"violin"`` or ``"beeswarm"``.
        signed: Whether to draw the mean attribution (``True``) or the mean
            absolute attribution (``False``), for every metric.
        uncertainty: ``None`` for no error bars, ``"bootstrap"`` or
            ``"method"``, as :meth:`~lazy.interp.Explanation.importance`
            takes it; ``kind="bar"`` only.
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
            ``"symlog"``, or ``"auto"``, which is ``"symlog"`` in a panel
            whose largest feature reaches over ten times as far from zero
            as a typical one, and ``"linear"`` otherwise. For bars, a
            feature reaches its mean and the typical one is the next
            largest; for a violin or a swarm, it reaches its largest
            absolute attribution over the rows and the typical one is the
            median of the others that reach past zero. A symlog axis is
            linear up to the typical reach and logarithmic beyond. The
            axis label and the caption state a log scale. It applies to
            the top row.
        items: For a column whose elements are drawn as a heat map, the
            explained rows' items, in order, such as their images: the
            column's name -> arrays of the items' shape. Only ``example``
            uses them. ``None`` for none.
        example: The position of an explained row, whose own attributions
            the heat maps then draw over its own item from ``items``,
            instead of the mean over the rows; ``None`` for the mean.
            ``kind="bar"`` only.
        highlight: The position of an explained row to draw over the
            others, in every panel and row but those of heat maps: its own
            attributions as hollow bars, or as dark diamonds over the
            violins or the dots; ``None`` for none.
        color_by: ``None`` to draw every mark in its metric's colour, or,
            with ``kind="beeswarm"``, ``"value"`` to colour each dot of a
            top-row feature by its row's value of the feature, ranked
            within the explained rows, ties sharing a rank, from low to
            high on :data:`lazy.plotting._interp_style.RANK`, under a
            colour bar. A feature with no single number per row (a column
            of items, a group, a mixed reduced column, or one missing from
            ``X``), and each row below the top row, is grey.
        X: For ``color_by="value"``, the explained rows, in the order
            explained: a table whose columns include the top row's
            features, or an array of shape (n_rows, n_features) with one
            column per top-row feature, in their order.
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
            ``kind`` or ``scale`` is not one of theirs, if ``example`` or
            ``highlight`` is not an explained row, or ``example`` not a row
            of ``items``, or its item does not fit its column's pixels, if
            ``X`` does not hold the explained rows, with
            ``uncertainty="method"`` for a method that keeps no error of
            its own, with ``uncertainty`` or ``example`` for a kind other
            than ``"bar"``, with ``color_by="value"`` for a kind other than
            ``"beeswarm"`` or without ``X``, or with ``patch`` for a method
            other than a gradient method, an explanation with no image in
            its ``item_values``, or ``ax``, or with ``color_by``, ``patch``
            or ``items`` for a context explanation.
    """
    context = isinstance(explanation, interp.ContextExplanation)
    if isinstance(explanation, interp.ContextExplanation):
        if color_by is not None or patch is not None or items is not None:
            raise ValueError(
                "color_by, patch and items draw an Explanation's features;"
                " a ContextExplanation's are context rows: pass none of them"
            )
        explanation = explanation.as_explanation()
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}: {kind=}")
    if scale not in _SCALES:
        raise ValueError(f"scale must be one of {_SCALES}: {scale=}")
    _check_colour(kind, color_by, X)
    sizes = _check_patch(explanation, patch)
    if sizes is not None and ax is not None:
        raise ValueError("patch draws rows that ax leaves out: pass no ax")
    if kind != "bar" and uncertainty is not None:
        raise ValueError(
            f"uncertainty draws error bars, which kind={kind!r} does not"
            " draw: pass no uncertainty, or kind='bar'"
        )
    if highlight is not None:
        if example is not None:
            raise ValueError("pass example or highlight, not both")
        _check_row("highlight", highlight, explanation.values.shape[1])
    if example is not None:
        if kind != "bar":
            raise ValueError(
                f"example draws one row, and kind={kind!r} draws them all:"
                f" pass highlight={example} to mark that row among them"
            )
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
    shades = None if X is None else _shades(X, top)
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
        figure = (
            fig if fig is not None else _figure(len(chosen), len(frame), kind)
        )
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
                kind,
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
        what = "attribution" if signed else "absolute attribution"
        levels = [*frame.attrs["levels"], *(level for _, level in opened)]
        _suptitle(
            figure,
            _CONTEXT_LABELS[frame.attrs["method"]]
            if context
            else f"{label} at {stage}{_level(levels)}",
            explanation.n_members,
            f"{what}, row {example}"
            if example is not None
            else f"mean {what}"
            if kind == "bar"
            else f"{what} of each row",
        )
    level_of = dict(zip(top.feature_names, top.levels, strict=False))
    labels = [
        f"{name} (mixed)" if level_of.get(name) == "mixed" else name
        for name in frame.index
    ]
    index = [top.feature_names.index(name) for name in frame.index]
    logs = [
        _bars(
            axis,
            frame,
            one,
            _per_row(top, one, index, signed),
            kind=kind,
            scale=scale,
            labels=labels,
            highlight=highlight,
            shades=None
            if shades is None
            else [shades[name] for name in frame.index],
        )
        for one, axis in zip(chosen, axes, strict=True)
    ]
    if created:
        for axis in axes[1:]:
            axis.tick_params(axis="y", labelleft=False)
    # None with no color_by; else whether a top-row feature is coloured.
    coloured = (
        None
        if shades is None
        else any(shades[name] is not None for name in frame.index)
    )
    # A colour bar would take space from axes that the caller laid out.
    if coloured and created:
        _rank_bar(axes)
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
        kind=kind,
        highlight=highlight,
        grey=shades is not None,
    )
    panels = [*axes, *itertools.chain.from_iterable(rows.values())]
    ticked = any(
        drawn.get_gid() == "zeros"
        for drawn in itertools.chain.from_iterable(
            axis.collections for axis in panels
        )
    )
    caption = _caption(frame.attrs, hidden, any(logs), kind, coloured, ticked)
    caption += _rows_caption(
        shapes, signed, uncertainty is not None, example, cropped, kind
    )
    if highlight is not None:
        caption += _highlight_caption(highlight, kind, signed, shapes)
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
    _check_row("example", row, explanation.values.shape[1])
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
        # Error bars are refused for one row, so its draws and its
        # quadrature error are not kept.
        draws=None,
        item_values=None
        if explanation.item_values is None
        else {name: cut(one) for name, one in explanation.item_values.items()},
        columns=None if columns is None else _one_row(columns, row),
        y=None if explanation.y is None else explanation.y[keep],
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


def _levels(explanation: interp.Explanation) -> tuple[str, ...]:
    """Each feature's level.

    Args:
        explanation: The attributions.

    Returns:
        Its ``levels``, or ``"embedding"`` for each feature of an
        explanation made by hand without them.
    """
    return explanation.levels or ("embedding",) * len(explanation.feature_names)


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
    found: dict[str, str] = {}
    for name, source, level in zip(
        explanation.feature_names,
        _sources(explanation),
        _levels(explanation),
        strict=True,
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
    kind: str,
    highlight: int | None,
    grey: bool,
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
        kind: ``kind`` of :func:`plot_importance`.
        highlight: ``highlight`` of :func:`plot_importance`.
        grey: Whether a beeswarm's dots are grey, as ``color_by`` makes
            the dots of features with no single value.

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
        index = np.flatnonzero(sources == source)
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
                bounds = [_bounds(name, source) for name in names]
                cropped |= _heat(axis, bounds, values, source, signed, item)
            elif shape == "series":
                own = None
                if highlight is not None:
                    own = _per_row(explanation, one, index, signed)[highlight]
                _series(axis, names, values, source, one, own)
            else:
                prefix = "dim" if shape == "embedding" else "pc"
                _ranked(
                    axis,
                    values,
                    _per_row(explanation, one, index, signed),
                    ranked[: most[source]],
                    one,
                    prefix=prefix,
                    labelled=k == 0,
                    kind=kind,
                    highlight=highlight,
                    grey=grey,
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
    bounds: Sequence[Sequence[tuple[int, int]]],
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
        bounds: Each feature's bounds along each axis, as :func:`_bounds`
            reads them from its name.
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
    starts = [sorted({one[axis][0] for one in bounds}) for axis in (0, 1)]
    grid = np.zeros([len(one) for one in starts])
    pixels = np.zeros([max(one[axis][1] for one in bounds) for axis in (0, 1)])
    for one, value in zip(bounds, values, strict=True):
        (r0, r1), (c0, c1) = one[:2]
        grid[starts[0].index(r0), starts[1].index(c0)] += value
        pixels[r0:r1, c0:c1] += value
    return _heat_map(ax, grid, pixels, source, signed, item)


def _heat_map(
    ax: mpl_axes.Axes,
    grid: npt.NDArray[np.float64],
    pixels: npt.NDArray[np.float64],
    source: str,
    signed: bool,
    item: npt.NDArray[typing.Any] | None,
) -> bool:
    """Draws a map of an image's patches, with its colour bar under it.

    Args:
        ax: The axes to draw into.
        grid: Each patch's value, on the grid of the patches, shape
            (n_patch_rows, n_patch_columns).
        pixels: Each pixel's patch's value, shape (height, width).
        source: The source column, for an error.
        signed: Whether the values are signed.
        item: The item to draw in grey under ``pixels``, or ``None`` to
            draw ``grid`` alone.

    Returns:
        Whether the map, not all zero, has a first or last row or column
        of exactly zero, as :func:`_heat` returns it.

    Raises:
        ValueError: If ``item`` does not fit the pixels.
    """
    norm, cmap = _norm(grid, signed)
    top = float(typing.cast(float, norm.vmax))
    shown = grid
    if item is not None:
        if item.shape[:2] != pixels.shape:
            raise ValueError(
                f"the item of {source!r} must have {pixels.shape} pixels"
                f" along its first two axes: {item.shape=}"
            )
        _grey_image(ax, item)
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
    _quiet_colorbar(bar, "x-small")
    edges = (pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1])
    return bool(pixels.any()) and any(not edge.any() for edge in edges)


def _norm(
    values: npt.NDArray[np.float64], signed: bool
) -> tuple[colors.Normalize, colors.Colormap]:
    """The norm and colour map of a panel's own colour scale.

    Args:
        values: The values the panel shades, of any shape.
        signed: Whether they are signed.

    Returns:
        A norm centred at zero with a diverging map for signed values,
        else one from zero with a sequential map, each to the largest
        absolute value, 1 for none or all zero.
    """
    top = (float(np.abs(values).max()) if np.size(values) else 0.0) or 1.0
    if signed:
        return colors.CenteredNorm(0.0, top), _interp_style.DIVERGING
    return colors.Normalize(0.0, top), _interp_style.SEQUENTIAL


def _grey_image(ax: mpl_axes.Axes, item: npt.NDArray[typing.Any]) -> None:
    """Draws an image in grey, its channels averaged, with no ticks or frame.

    Args:
        ax: The axes to draw into.
        item: The image, shape (height, width, ...).
    """
    ax.imshow(
        item.mean(axis=tuple(range(2, item.ndim))),
        cmap="gray",
        interpolation="nearest",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _series(
    ax: mpl_axes.Axes,
    names: Sequence[str],
    values: npt.NDArray[np.float64],
    source: str,
    metric: interp.Metric,
    own: npt.NDArray[np.float64] | None,
) -> None:
    """Draws the importances of a series' elements, or patches, as bars.

    Args:
        ax: The axes to draw into.
        names: The features' names.
        values: Their importances, shape (n_features,).
        source: Their source column.
        metric: The metric of this panel.
        own: The highlighted row's attributions, shape (n_features,),
            drawn as hollow bars; ``None`` for none.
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
    if own is not None:
        ax.bar(
            bounds[:, 0],
            own,
            width=bounds[:, 1] - bounds[:, 0],
            align="edge",
            fill=False,
            edgecolor=_interp_style.INK,
            linewidth=1.2,
            gid="highlight",
        )
    _quiet_columns(ax, "position in the series")


def _ranked(
    ax: mpl_axes.Axes,
    values: npt.NDArray[np.float64],
    samples: npt.NDArray[np.float64],
    top: npt.NDArray[np.intp],
    metric: interp.Metric,
    *,
    prefix: str,
    labelled: bool,
    kind: str,
    highlight: int | None,
    grey: bool,
) -> None:
    """Draws an expanded column's features of largest importance.

    Like the top row: the marks of ``kind`` for the features of ``top``,
    such as an embedding's dimensions or a reduction's components, the
    first on top, each labelled by its index among them. The axis label
    gives the share of the total absolute importance that they carry.

    Args:
        ax: The axes to draw into.
        values: The importances of the column's features, in their order,
            shape (n_features,).
        samples: Each explained row's attributions to them, as the
            importances average them, shape (n_rows, n_features).
        top: The features to draw, in order, shape (k,).
        metric: The metric of this panel.
        prefix: What a label puts before a feature's index, such as
            ``"dim"`` or ``"pc"``.
        labelled: Whether to label the features, on the first panel.
        kind: ``kind`` of :func:`plot_importance`.
        highlight: ``highlight`` of :func:`plot_importance`.
        grey: Whether a beeswarm's dots are grey rather than the metric's
            colour.
    """
    positions = np.arange(len(top))[::-1]
    _marks(
        ax,
        values[top],
        samples[:, top],
        _interp_style.METRIC_COLORS[metric.name],
        kind=kind,
        highlight=highlight,
        shades=[None] * len(top) if grey else None,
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
    ax.grid(axis="y", color=_interp_style.GRID, linewidth=0.6)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    _quiet_frame(ax, label)


def _quiet_frame(ax: mpl_axes.Axes, label: str) -> None:
    """Thins a panel's left and bottom axes, hides the others, greys ticks.

    Args:
        ax: The axes of the panel.
        label: The label of its horizontal axis.
    """
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set(color=_interp_style.BASELINE, linewidth=0.6)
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


def _suptitle(
    figure: mpl_figure.Figure | mpl_figure.SubFigure,
    head: str,
    n_members: int | None,
    tail: str,
) -> None:
    """Titles an attribution figure: what, where, the ensemble, and how.

    Args:
        figure: The figure.
        head: The method, the stage and the level.
        n_members: The ensemble's number of members; ``None`` for none.
        tail: What the figure shows.
    """
    pooled = "" if n_members is None else f" (ensemble of {n_members})"
    figure.suptitle(
        f"{head}{pooled}: {tail}",
        color=_interp_style.INK,
        x=0.0,
        ha="left",
        fontweight="bold",
    )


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


def _figure(n_panels: int, n_features: int, kind: str) -> mpl_figure.Figure:
    """A new figure sized for the top row of panels.

    One panel spans a column, and more span the text, in a row tall enough
    for one bar, violin or swarm a feature.

    Args:
        n_panels: The number of panels a row.
        n_features: The number of features in each top panel.
        kind: ``kind`` of :func:`plot_importance`.

    Returns:
        The figure, with a constrained layout.
    """
    width, _ = style.figsize("column" if n_panels == 1 else "text")
    height = max(
        style.GOLDEN * width / max(n_panels, 2),
        0.9 + _FEATURE_HEIGHT[kind] * n_features,
    )
    return plt.figure(figsize=(width, height), layout="constrained")


def _row_height(
    explanation: interp.Explanation,
    source: str,
    level: str,
    panel: float,
    most: int | None,
    kind: str,
    names: Sequence[str] | None = None,
) -> float:
    """The height of an opened column's row, in inches.

    A row of image heat maps is as tall as the image's aspect ratio makes a
    panel, within :data:`_IMAGE_HEIGHT`; a row of an embedding's dimensions
    or a reduction's components, as tall per feature as the top row; any
    other row is :data:`_ROW_HEIGHT`.

    Args:
        explanation: The attributions, at the granularity of ``expand``.
        source: The opened column.
        level: Its features' level.
        panel: The width of a panel, in inches.
        most: The most of its features to draw; ``None`` for all.
        kind: ``kind`` of :func:`plot_importance`.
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
        n_drawn = min(len(names), most or len(names))
        return 0.7 + _FEATURE_HEIGHT[kind] * n_drawn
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
    samples: npt.NDArray[np.float64],
    *,
    kind: str,
    scale: str,
    labels: Sequence[str],
    highlight: int | None,
    shades: Sequence[npt.NDArray[np.float64] | None] | None,
) -> bool:
    """Draws one metric's attributions, the first feature on top.

    Args:
        ax: The axes to draw into.
        frame: The importances drawn, as :func:`plot_importance` holds them.
        metric: The metric of this panel.
        samples: Each explained row's attribution to each feature of the
            frame, as the importances average them, shape
            (n_rows, n_features).
        kind: ``kind`` of :func:`plot_importance`.
        scale: ``scale`` of :func:`plot_importance`.
        labels: The label of each feature, in the frame's order.
        highlight: ``highlight`` of :func:`plot_importance`.
        shades: Each feature's dots' shades, as :func:`_marks` takes them.

    Returns:
        Whether the panel is on a symmetric log scale.
    """
    values = frame[metric.name].to_numpy()
    error = None
    if frame.attrs["uncertainty"] is not None:
        bounds = frame[[f"{metric.name}_lower", f"{metric.name}_upper"]]
        # A bootstrap interval need not hold its point, though a method's
        # always does; draw it from the point outwards then, rather than
        # fail on a negative length.
        error = np.abs(bounds.to_numpy().T - values)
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
    # How far each feature's marks reach from zero: its bar, or its rows.
    reach = np.abs(values) if kind == "bar" else np.abs(samples).max(axis=0)
    log, linthresh = _log_scale(reach, kind, scale)
    if log:
        # Before the marks, which a violin or a swarm places on the axis's
        # scale.
        ax.set_xscale("symlog", linthresh=linthresh, linscale=1.0)
    _marks(
        ax,
        values,
        samples,
        _interp_style.METRIC_COLORS[metric.name],
        kind=kind,
        highlight=highlight,
        error=error,
        shades=shades,
    )
    if kind == "bar":
        drawn = [values]
        if error is not None:
            drawn = [values - error[0], values + error[1]]
        if highlight is not None:
            drawn.append(samples[highlight])
        low, high = (
            min(one.min() for one in drawn),
            max(one.max() for one in drawn),
        )
        # Bars of one sign grow from the edge of the panel, with no margin
        # before zero.
        if low >= 0:
            ax.set_xlim(left=0.0)
        elif high <= 0:
            ax.set_xlim(right=0.0)
    ax.axvline(0.0, color=_interp_style.BASELINE, lw=0.8, zorder=2.5)
    ax.set_yticks(np.arange(len(frame))[::-1], labels)
    _quiet_axes(ax)
    if log:
        _decade_ticks(ax, linthresh)
    ax.set_xlabel(
        metric.units + ("\n(symlog)" if log else ""),
        color=_interp_style.INK_SECONDARY,
    )
    return log


def _log_scale(
    reach: npt.NDArray[np.float64], kind: str, scale: str
) -> tuple[bool, float]:
    """Whether a panel is on a symmetric log scale, and its linear range.

    Args:
        reach: How far each feature's marks reach from zero, shape
            (n_features,).
        kind: ``kind`` of :func:`plot_importance`.
        scale: ``scale`` of :func:`plot_importance`.

    Returns:
        Whether the panel is on a symmetric log scale, and the half-width
        of the linear range that such a scale would have, as a tuple
        (log, linthresh).
    """
    sizes = np.sort(reach)[::-1]
    # A bar panel compares its largest bar with the next. A distribution
    # compares its widest feature with a typical one, the median of the
    # features that reach past zero: several wide features can each be
    # far wider than the rest without one being ten times the next.
    # The widest is left out of the median, which it would pull up: with
    # two features, the median is the other one.
    reaching = sizes[1:][sizes[1:] > 0]
    typical = (
        (sizes[1] if len(sizes) > 1 else 0.0)
        if kind == "bar"
        else (float(np.median(reaching)) if len(reaching) else 0.0)
    )
    log = scale == "symlog" or (
        scale == "auto"
        and len(sizes) > 1
        and typical > 0
        and sizes[0] > _DOMINANCE * typical
    )
    second = typical if typical > 0 else (sizes[0] if sizes.size else 0.0)
    return bool(log), float(second or 1.0)


def _marks(
    ax: mpl_axes.Axes,
    means: npt.NDArray[np.float64],
    samples: npt.NDArray[np.float64],
    color: str,
    *,
    kind: str,
    highlight: int | None,
    error: npt.NDArray[np.float64] | None = None,
    shades: Sequence[npt.NDArray[np.float64] | None] | None = None,
) -> None:
    """Draws each feature's attributions on its own row, the first on top.

    Bars of the means; violins of the rows, with their middle half and
    their mean; or a dot per row, but for the rows of exactly zero, which a
    tick at zero counts. A violin and a swarm are placed in the axis's
    coordinates, so set its scale first. The highlighted row is a hollow
    bar, or a dark diamond over a violin or a swarm.

    Args:
        ax: The axes to draw into.
        means: Each feature's importance, shape (n_features,).
        samples: Each explained row's attribution to each feature, as the
            importances average them, shape (n_rows, n_features).
        color: The metric's colour.
        kind: ``kind`` of :func:`plot_importance`.
        highlight: ``highlight`` of :func:`plot_importance`.
        error: For bars, the lengths of the error bars below and above
            the means, shape (2, n_features); ``None`` for none.
        shades: For a swarm, each feature's rows' places on
            :data:`~lazy.plotting._interp_style.RANK`, in [0, 1] (NaN for
            a row with no value), shape (n_rows,), or ``None`` for a
            feature drawn in :data:`~lazy.plotting._interp_style.NEUTRAL`;
            ``None`` to draw every dot in ``color``.
    """
    n_features = len(means)
    positions = np.arange(n_features)[::-1].astype(float)
    if kind == "bar":
        ax.barh(
            positions,
            means,
            height=_BAR_HEIGHT,
            color=color,
            linewidth=0,
            xerr=error,
            error_kw={
                "ecolor": _interp_style.ERROR,
                "elinewidth": 0.9,
                "capsize": 0,
            },
        )
        if highlight is not None:
            ax.barh(
                positions,
                samples[highlight],
                height=_BAR_HEIGHT,
                fill=False,
                edgecolor=_interp_style.INK,
                linewidth=1.2,
                gid="highlight",
            )
        return
    ax.set_ylim(-0.6, n_features - 0.4)
    forward, inverse = _scale_maps(ax)
    if kind == "violin":
        for y, values in zip(positions, samples.T, strict=True):
            _violin(ax, values, y, color, forward, inverse)
        lower, upper = np.percentile(samples, [25, 75], axis=0)
        ax.hlines(positions, lower, upper, color=color, linewidth=3.0)
        ax.scatter(
            means,
            positions,
            s=_MEAN_DOT,
            facecolor="white",
            edgecolor=_interp_style.INK,
            linewidth=0.8,
            zorder=4,
        )
        if highlight is not None:
            _diamond(ax, samples[highlight], positions)
        return
    placed = forward(samples)
    # Zero stays in view, as the bars and violins keep it.
    low, high = min(placed.min(), 0.0), max(placed.max(), 0.0)
    pad = 0.04 * (high - low) or 0.5
    ax.set_xlim(*inverse(np.array([low - pad, high + pad])))
    # Rows of exactly zero are counted by a tick, not piled into dots.
    nonzero = samples != 0
    rows = np.broadcast_to(positions, samples.shape)
    swarm = ax.scatter(
        samples[nonzero],
        rows[nonzero],
        s=_DOT**2,
        c=_faces(color, samples.shape, shades)[nonzero],
        linewidths=0,
        zorder=3,
        gid="swarm",
    )
    diamond = None
    if highlight is not None:
        diamond = _diamond(ax, samples[highlight], positions)
    ax.add_artist(_Spread(ax, swarm, diamond, samples, positions, highlight))
    _zero_ticks(
        ax,
        np.count_nonzero(~nonzero, axis=0),
        positions,
        color if shades is None else _interp_style.NEUTRAL,
    )


def _zero_ticks(
    ax: mpl_axes.Axes,
    zeros: npt.NDArray[np.intp],
    positions: npt.NDArray[np.float64],
    color: str,
) -> None:
    """Draws a tick at zero, labelled with its count, for a swarm's zeros.

    Args:
        ax: The axes of the swarm.
        zeros: Each feature's rows whose attribution is exactly zero, a
            count, shape (n_features,); a feature with none gets no tick.
        positions: Each feature's row, shape (n_features,).
        color: The ticks' colour.
    """
    ticked = zeros > 0
    if not ticked.any():
        return
    ax.vlines(
        np.zeros(np.count_nonzero(ticked)),
        positions[ticked] - _ZERO_TICK,
        positions[ticked] + _ZERO_TICK,
        color=color,
        linewidth=1.2,
        zorder=3,
        gid="zeros",
    )
    # The counts stand in a column at the panel's right edge, where no
    # mark of a band can cover them.
    for y, count in zip(positions[ticked], zeros[ticked], strict=True):
        ax.annotate(
            f"0\N{MULTIPLICATION SIGN}{count}",
            (1.0, y),
            xycoords=("axes fraction", "data"),
            xytext=(3.0, 0.0),
            textcoords="offset points",
            ha="left",
            va="center",
            annotation_clip=False,
            fontsize="x-small",
            color=_interp_style.INK_SECONDARY,
            gid="zero_count",
        )


def _diamond(
    ax: mpl_axes.Axes,
    values: npt.NDArray[np.float64],
    positions: npt.NDArray[np.float64],
) -> mpl_collections.PathCollection:
    """Draws the highlighted row's attributions as dark diamonds, on top.

    Args:
        ax: The axes to draw into.
        values: The row's attribution to each feature, shape (n_features,).
        positions: Each feature's row, shape (n_features,).

    Returns:
        The diamonds.
    """
    return ax.scatter(
        values,
        positions,
        s=_DIAMOND,
        marker="D",
        facecolor=_interp_style.INK,
        edgecolor="white",
        linewidth=0.8,
        zorder=5,
        gid="highlight",
    )


class _Spread(mpl_artist.Artist):
    """Spreads a swarm's dots across their rows each time the axes draw.

    It draws nothing itself, and draws before the dots, once a constrained
    layout has set the axes' final size, so that the dots' spacing in
    points holds in the figure as drawn, at any size or resolution.
    """

    def __init__(
        self,
        ax: mpl_axes.Axes,
        swarm: mpl_collections.PathCollection,
        diamond: mpl_collections.PathCollection | None,
        samples: npt.NDArray[np.float64],
        positions: npt.NDArray[np.float64],
        highlight: int | None,
    ) -> None:
        """Keeps what the spreading needs.

        Args:
            ax: The axes of the swarm, its scale and limits set.
            swarm: The dots of the rows whose attribution is not exactly
                zero, in the order of ``samples[samples != 0]``.
            diamond: The highlighted row's diamonds, or ``None``.
            samples: Every row's attribution to each feature, shape
                (n_rows, n_features).
            positions: Each feature's row, shape (n_features,).
            highlight: ``highlight`` of :func:`plot_importance`.
        """
        super().__init__()
        self.set_zorder(0)
        self.set_in_layout(False)
        self._ax = ax
        self._swarm = swarm
        self._diamond = diamond
        self._samples = samples
        self._positions = positions
        self._highlight = highlight

    def draw(self, renderer: typing.Any) -> None:
        """Moves the dots, and the diamonds onto theirs, to their offsets.

        Args:
            renderer: The renderer, unused: nothing is drawn.
        """
        del renderer
        ax = self._ax
        forward, _ = _scale_maps(ax)
        low, high = forward(np.array(ax.get_xlim()))
        bottom, top = ax.get_ylim()
        # Points of the axes per unit of the scale and per row.
        points = 72.0 / ax.figure.dpi
        across = ax.bbox.width * points / abs(high - low)
        down = ax.bbox.height * points / abs(top - bottom)
        samples = self._samples
        kept = samples != 0
        placed = forward(samples) * across
        heights = np.broadcast_to(self._positions, samples.shape).copy()
        for k in range(samples.shape[1]):
            spread = _swarm(placed[kept[:, k], k], 1.1 * _DOT, _HALF * down)
            heights[kept[:, k], k] += spread / down
        self._swarm.set_offsets(np.column_stack([samples[kept], heights[kept]]))
        if self._diamond is not None:
            row = self._highlight
            self._diamond.set_offsets(
                np.column_stack([samples[row], heights[row]])
            )


def _faces(
    color: str,
    shape: tuple[int, ...],
    shades: Sequence[npt.NDArray[np.float64] | None] | None,
) -> npt.NDArray[np.float64]:
    """The colour of each dot of a swarm.

    Args:
        color: The metric's colour.
        shape: The dots' shape, (n_rows, n_features).
        shades: ``shades`` of :func:`_marks`.

    Returns:
        RGBA colours, shape (n_rows, n_features, 4).
    """
    faces = np.broadcast_to(colors.to_rgba(color), (*shape, 4)).copy()
    if shades is not None:
        for k, shade in enumerate(shades):
            faces[:, k] = colors.to_rgba(_interp_style.NEUTRAL)
            if shade is not None:
                known = ~np.isnan(shade)
                faces[known, k] = _interp_style.RANK(shade[known])
    return faces


def _scale_maps(
    ax: mpl_axes.Axes,
) -> tuple[
    Callable[[npt.ArrayLike], npt.NDArray[np.float64]],
    Callable[[npt.ArrayLike], npt.NDArray[np.float64]],
]:
    """The maps of a panel's values to its axis's coordinates and back.

    Args:
        ax: The axes of a panel, on a linear or a symmetric log scale.

    Returns:
        The forward map and its inverse, each of an array of any shape.
    """
    if ax.get_xscale() == "linear":
        return np.asarray, np.asarray
    transform = ax.xaxis.get_transform()
    inverted = transform.inverted()

    def forward(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """The values in the axis's coordinates."""
        shape = np.shape(values)
        return transform.transform(np.ravel(values)).reshape(shape)

    def inverse(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """The axis's coordinates as values."""
        shape = np.shape(values)
        return inverted.transform(np.ravel(values)).reshape(shape)

    return forward, inverse


def _violin(
    ax: mpl_axes.Axes,
    values: npt.NDArray[np.float64],
    y: float,
    color: str,
    forward: Callable[[npt.ArrayLike], npt.NDArray[np.float64]],
    inverse: Callable[[npt.ArrayLike], npt.NDArray[np.float64]],
) -> None:
    """Draws the density of one feature's attributions about its row.

    The density is a Gaussian kernel density estimate, of Scott's
    bandwidth, of the values in the axis's coordinates, drawn over their
    range and scaled to the half-height :data:`_HALF` at its peak.

    Args:
        ax: The axes to draw into.
        values: The explained rows' attributions, shape (n_rows,).
        y: The feature's row.
        color: The metric's colour.
        forward: The map of values to the axis's coordinates.
        inverse: Its inverse.
    """
    placed = forward(values)
    if not np.ptp(placed) > 0:
        ax.vlines(
            values[0],
            y - _HALF,
            y + _HALF,
            color=color,
            linewidth=1.2,
            gid="violin",
        )
        return
    grid = np.linspace(placed.min(), placed.max(), _DENSITY_POINTS)
    density = stats.gaussian_kde(placed)(grid)
    width = _HALF * density / density.max()
    ax.fill_between(
        inverse(grid),
        y - width,
        y + width,
        facecolor=color,
        alpha=0.35,
        linewidth=0,
        gid="violin",
    )


def _swarm(
    x: npt.NDArray[np.float64], diameter: float, band: float
) -> npt.NDArray[np.float64]:
    """The offsets across a row that keep a row of dots from overlapping.

    From the smallest ``x`` up, each dot takes the offset nearest zero at
    which it overlaps no dot placed before it. If the offsets would leave
    the band, they are scaled into it, and the dots then overlap.

    Args:
        x: The dots' places along the row, in points, shape (n,).
        diameter: A dot's diameter, in points.
        band: The largest offset, in points.

    Returns:
        Each dot's offset, in points, shape (n,).
    """
    order = np.argsort(x, kind="stable")
    along = x[order]
    placed = np.zeros(len(along))
    start = 0
    for k in range(len(along)):
        while along[start] <= along[k] - diameter:
            start += 1
        if start == k:
            continue
        # Each nearer dot rules out the offsets within a diameter of it.
        reach = np.sqrt(diameter**2 - (along[start:k] - along[k]) ** 2)
        placed[k] = _nearest_free(
            placed[start:k] - reach, placed[start:k] + reach
        )
    widest = np.abs(placed).max(initial=0.0)
    if widest > band:
        placed *= band / widest
    offsets = np.empty_like(placed)
    offsets[order] = placed
    return offsets


def _nearest_free(
    low: npt.NDArray[np.float64], high: npt.NDArray[np.float64]
) -> float:
    """The number nearest zero inside none of the open intervals given.

    Args:
        low: The intervals' lower ends, shape (n,).
        high: Their upper ends, shape (n,).

    Returns:
        The number, an end of an interval or zero.
    """
    order = np.argsort(low, kind="stable")
    low = low[order]
    covered = np.maximum.accumulate(high[order])
    # The gaps between the merged intervals, open at both far ends.
    starts = np.concatenate([[-np.inf], covered])
    stops = np.concatenate([low, [np.inf]])
    gaps = starts <= stops
    nearest = np.clip(0.0, starts[gaps], stops[gaps])
    return float(nearest[np.argmin(np.abs(nearest))])


def _decade_ticks(ax: mpl_axes.Axes, linthresh: float) -> None:
    """Ticks a symlog axis at zero and at the decades past its linear range.

    Matplotlib's default ticks of a symlog axis crowd its linear range,
    where their labels overlap; :class:`_DecadeLocator` places them as
    the axis is drawn.

    Args:
        ax: The axes of a panel on a symmetric log scale.
        linthresh: The half-width of its linear range.
    """
    ax.xaxis.set_major_locator(_DecadeLocator(ax, linthresh))
    ax.xaxis.set_minor_locator(ticker.NullLocator())


class _DecadeLocator(ticker.Locator):
    """Zero, and the decades past a linear range, spaced to be read.

    The ticks are chosen when the axis is drawn, at the panel's final
    width. Outwards from zero, on each side, the outermost decade is kept
    first, so that the far end is labelled, then each decade inwards that
    is :data:`_TICK_GAP` from every tick kept.
    """

    def __init__(self, ax: mpl_axes.Axes, linthresh: float) -> None:
        """Stores the axes and the half-width of its linear range."""
        self.ax = ax
        self.linthresh = linthresh

    def __call__(self) -> list[float]:
        """The ticks of the axis as it is now."""
        ax = self.ax
        low, high = ax.get_xlim()
        top = max(abs(low), abs(high))
        first = math.ceil(math.log10(self.linthresh))
        decades = 10.0 ** np.arange(first, math.floor(math.log10(top)) + 1)
        if not decades.size:
            decades = np.array([10.0**first])
        forward, _ = _scale_maps(ax)
        span = np.ptp(forward(np.array([low, high])))
        gap = _TICK_GAP * span * ax.figure.dpi / max(ax.bbox.width, 1.0)
        kept = [0.0]
        places = [float(forward(np.array([0.0]))[0])]
        for sign in (1.0, -1.0):
            for decade in sign * decades[::-1]:
                place = float(forward(np.array([decade]))[0])
                if low <= decade <= high and all(
                    abs(place - one) >= gap for one in places
                ):
                    kept.append(float(decade))
                    places.append(place)
        return sorted(kept)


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
    kind: str,
    coloured: bool | None,
    ticked: bool,
) -> str:
    """What the marks and their error bars are, and what is not drawn.

    Args:
        attrs: The ``attrs`` of the table of importances.
        hidden: The features left out: with no effect, and beyond
            ``max_features``.
        log: Whether a panel is on a symmetric log scale.
        kind: ``kind`` of :func:`plot_importance`.
        coloured: Whether the dots are coloured by the rank of a value;
            ``None`` without ``color_by``.
        ticked: Whether a tick at zero counts a swarm's rows of zero.

    Returns:
        A caption of a few sentences.
    """
    rows = f"the {attrs['n_rows']:,} explained rows"
    context = "context row" in attrs["levels"]
    noun = "context row" if context else "feature"
    what = "attribution" if attrs["signed"] else "absolute attribution"
    if context:
        what = "influence" if attrs["signed"] else "absolute influence"
    if kind == "violin":
        caption = (
            f"Violins: the density of each {noun}'s {what} over {rows};"
            " bars, the middle half; white dots, the mean."
        )
    elif kind == "beeswarm":
        caption = f"Dots: each explained row's {what}, over {rows}."
    elif attrs["n_rows"] > 1:
        caption = f"Bars: each {noun}'s mean {what} over {rows}."
    else:
        caption = f"Bars: each {noun}'s {what} for one explained row."
    if context:
        influence = _INFLUENCE[attrs["method"]].format("the explained rows'")
        caption += f" A context row's influence: {influence}."
    if coloured:
        caption += (
            " Colour: each row's value of the feature, ranked within the"
            " explained rows, from low (violet) to high (ochre); grey for a"
            " feature with no single value."
        )
    elif coloured is False:
        caption += (
            " Colour: grey, as no feature drawn has a numeric value in X"
            " under its name."
        )
    elif kind != "bar":
        caption += " Colour: the metric."
    if ticked:
        caption += " A tick at zero counts the rows with no effect."
    if attrs["uncertainty"] == "bootstrap":
        lower, upper = (f"{100 * one:g}" for one in attrs["interval"])
        caption += (
            f" Error bars: the {lower}–{upper}% bootstrap interval over "
            f"{rows}, {attrs['n_resamples']:,} resamples."
        )
    elif attrs["uncertainty"] == "method" and (
        attrs["method"] == "integrated_gradients"
    ):
        lower, upper = (f"{100 * one:g}" for one in attrs["interval"])
        caption += (
            f" Error bars: the {lower}–{upper}% normal interval of the"
            " quadrature error of integrated gradients, from halving its"
            " steps."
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
    fit = "fit without a row" if context else "coalition"
    if exact is not None:
        caption += (
            f" Each {fit} refit the whole model, any steps included."
            if exact
            else f" Each {fit} refit the final model alone; the"
            " pipeline's steps, any reducer included, stayed as fitted."
        )
    zero, beyond = hidden
    if zero or beyond:
        parts = [f"{zero:,} with no effect"] if zero else []
        parts += [f"{beyond:,} smaller ones"] if beyond else []
        caption += f" Not shown: {' and '.join(parts)}."
    if log:
        caption += _symlog_caption(kind)
    return caption


def _symlog_caption(kind: str) -> str:
    """The sentence of a caption that explains a symlog axis.

    Args:
        kind: ``kind`` of :func:`plot_importance`.

    Returns:
        The sentence, after a space.
    """
    reach = (
        "second-largest bar"
        if kind == "bar"
        else "median feature's largest absolute attribution over the rows"
    )
    return (
        f" A symlog axis is linear up to the panel's {reach} and"
        " logarithmic beyond."
    )


def _rows_caption(
    shapes: Sequence[str],
    signed: bool,
    uncertain: bool,
    example: int | None,
    cropped: bool,
    kind: str,
) -> str:
    """What the rows below the top row draw, a sentence a kind of row.

    Args:
        shapes: What each row draws, as :func:`_draw_rows` returns it.
        signed: Whether the importances are signed.
        uncertain: Whether the top row has error bars.
        example: ``example`` of :func:`plot_importance`.
        cropped: Whether a heat map has a border of no attribution.
        kind: ``kind`` of :func:`plot_importance`.

    Returns:
        The sentences, each after a space; empty with no rows.
    """
    if not shapes:
        return ""
    what = "mean attribution" if signed else "mean absolute attribution"
    sentences = {
        "image": (
            (
                f" Heat maps: an expanded image column's {what} over its"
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
            f" Bars along a series: an expanded series column's {what} over"
            " its elements or patches."
        ),
        "component": (
            f" {_MARKS[kind]} by component: a reduction's components of"
            f" largest {what} in size by the first metric, in one order,"
            " labelled by their rank in explained variance; each axis gives the"
            " share of the total they carry."
        ),
        "embedding": (
            f" {_MARKS[kind]} by dimension: an embedding's dimensions of"
            f" largest {what} in size by the first metric, in one order;"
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


def _highlight_caption(
    highlight: int, kind: str, signed: bool, shapes: Sequence[str]
) -> str:
    """What marks the highlighted row, in a sentence.

    Args:
        highlight: ``highlight`` of :func:`plot_importance`.
        kind: ``kind`` of :func:`plot_importance`.
        signed: Whether the importances are signed.
        shapes: What each lower row draws, as :func:`_draw_rows` returns
            it.

    Returns:
        The sentence, after a space.
    """
    what = "attribution" if signed else "absolute attribution"
    marks = {"bar": "Outlined", "violin": "Diamond", "beeswarm": "Diamond"}
    series = kind != "bar" and "series" in shapes
    return (
        f" {marks[kind]}{', and outlined along a series' if series else ''}:"
        f" explained row {highlight}'s own {what}."
    )


def _check_row(name: str, row: typing.Any, n_rows: int) -> None:
    """Checks the position of an explained row.

    Args:
        name: The argument, for the error.
        row: Its value.
        n_rows: The number of explained rows.

    Raises:
        ValueError: If ``row`` is not an integer in [0, ``n_rows``).
    """
    if not (
        isinstance(row, numbers.Integral)
        and not isinstance(row, bool)
        and 0 <= int(row) < n_rows
    ):
        raise ValueError(f"{name} must be a row of the {n_rows}: {row=}")


def _check_colour(kind: str, color_by: str | None, X: typing.Any) -> None:
    """Checks ``color_by`` and ``X`` of :func:`plot_importance`.

    Args:
        kind: ``kind`` of :func:`plot_importance`.
        color_by: ``None`` or ``"value"``.
        X: The explained rows, or ``None``.

    Raises:
        ValueError: If ``color_by`` is neither, or is ``"value"`` with a
            kind other than ``"beeswarm"`` or without ``X``, or if ``X``
            is given without it.
    """
    if color_by not in (None, "value"):
        raise ValueError(f"color_by must be None or 'value': {color_by=}")
    if color_by is None:
        if X is not None:
            raise ValueError("X only colours the dots: pass color_by='value'")
        return
    if kind != "beeswarm":
        raise ValueError(
            "color_by='value' colours the dots of kind='beeswarm', one a"
            f" row: {kind=}"
        )
    if X is None:
        raise ValueError("color_by='value' needs X, the explained rows")


def _shades(
    X: pd.DataFrame | npt.ArrayLike,
    top: interp.Explanation,
) -> dict[str, npt.NDArray[np.float64] | None]:
    """Each top-row feature's rows' places on the colour map of ranks.

    A row's place is the dense rank of its value among the explained rows'
    distinct values, scaled to [0, 1], so that a binary or a skewed column
    spans the map and ties share a place; a single distinct value is 0.5,
    and a missing one NaN.

    Args:
        X: The explained rows, as :func:`plot_importance` takes them.
        top: The attributions of the top row.

    Returns:
        Each feature's name -> its places, shape (n_rows,), or ``None``
        for a feature with no single number per row.

    Raises:
        ValueError: If ``X`` does not hold one row per explained row, or an
            array does not hold one column per feature.
    """
    names = list(top.feature_names)
    n_rows = top.values.shape[1]
    if isinstance(X, pd.DataFrame):
        table = X
    else:
        array = np.asarray(X)
        if array.ndim != 2 or array.shape[1] != len(names):
            raise ValueError(
                f"an array X must have one column per feature, {len(names)}"
                f" ({names}): {array.shape=}"
            )
        table = pd.DataFrame(array, columns=names).infer_objects()
    if len(table) != n_rows:
        raise ValueError(
            f"X must hold the {n_rows} explained rows, in order: {len(table)=}"
        )
    levels = top.levels or ("column",) * len(names)
    shades: dict[str, npt.NDArray[np.float64] | None] = {}
    for name, level in zip(names, levels, strict=True):
        column = table[name] if name in table.columns else None
        if (
            level != "column"
            or column is None
            or not pd.api.types.is_numeric_dtype(column)
        ):
            shades[name] = None
            continue
        values = column.to_numpy(dtype=float, na_value=np.nan)
        known = ~np.isnan(values)
        place = np.full(n_rows, np.nan)
        distinct, rank = np.unique(values[known], return_inverse=True)
        place[known] = rank / (len(distinct) - 1) if len(distinct) > 1 else 0.5
        shades[name] = place
    return shades


def _per_row(
    explanation: interp.Explanation,
    metric: interp.Metric,
    index: Sequence[int] | npt.NDArray[np.intp],
    signed: bool,
) -> npt.NDArray[np.float64]:
    """Each explained row's attributions to some features, for one metric.

    Args:
        explanation: The attributions.
        metric: One of its metrics.
        index: The positions of the features, shape (k,).
        signed: Whether to keep the sign, as the importances average them.

    Returns:
        The attributions, shape (n_rows, k).
    """
    names = [one.name for one in explanation.metrics]
    values = explanation.values[names.index(metric.name)][:, index]
    return values if signed else np.abs(values)


def _quiet_colorbar(bar: typing.Any, size: str) -> None:
    """Hides a colour bar's frame and greys its small ticks."""
    bar.outline.set_visible(False)
    bar.ax.tick_params(
        labelsize=size, length=2, labelcolor=_interp_style.INK_SECONDARY
    )


def _rank_bar(axes: Sequence[mpl_axes.Axes]) -> None:
    """Adds the colour bar of the ranks of values beside the top row.

    Args:
        axes: The top row's axes.
    """
    mappable = cm.ScalarMappable(colors.Normalize(0.0, 1.0), _interp_style.RANK)
    bar = axes[0].figure.colorbar(
        mappable, ax=list(axes), location="right", shrink=0.6, aspect=25
    )
    bar.set_ticks([0.0, 1.0], labels=["low", "high"])
    _quiet_colorbar(bar, "small")
    bar.set_label(
        "rank within the explained rows",
        color=_interp_style.INK_SECONDARY,
        fontsize="small",
    )


# The width of a sidebar's bar, as a fraction of a ridge's row.
_STEP_BAR = 0.45
# The fraction of the tallest density below which the ridges' x axis is
# trimmed away at either end.
_TRIM = 1e-3
# The margin of a sidebar's values' axis beyond its bars, as a fraction of
# their span, which holds the value written beside each bar.
_SIDEBAR_MARGIN = 0.4
# The sentence of a build-up's caption on its order, by ``order_by``.
_ORDER_CAPTIONS = {
    "population": "Features in the order of the absolute value of their"
    " mean attribution over the explained rows, as the bar plot ranks them.",
    "row": "Features in the order of this row's own attributions.",
    None: "Features in a given order.",
}


@dataclasses.dataclass
class BuildupPlot:
    """A ridgeline of a density build-up, with the numbers it draws.

    Attributes:
        figure: The figure, or the subfigure, of the axes.
        axes: The ridges' axes, then one sidebar's axes per metric, in the
            order of the metrics.
        steps: The numbers drawn: one row per step, from the top ridge to
            the bottom one, labelled as drawn, with two columns per metric:
            its name (the score after the step) and ``<name>_change`` (its
            change from the step above; ``NaN`` for the first).
        caption: What the ridges, the line and the bars are, in a few
            sentences, for the figure's caption.
    """

    figure: mpl_figure.Figure | mpl_figure.SubFigure
    axes: tuple[mpl_axes.Axes, ...]
    steps: pd.DataFrame
    caption: str


@mpl.rc_context(_interp_style.RC_PARAMS)
def plot_buildup(
    buildup: interp.Buildup,
    metric: str | Sequence[str] | None = None,
    *,
    overlap: float = 1.5,
    scale: str = "auto",
    ax: Sequence[mpl_axes.Axes] | None = None,
    fig: mpl_figure.Figure | mpl_figure.SubFigure | None = None,
) -> BuildupPlot:
    """Draws how one row's predicted density builds up, as a ridgeline.

    Each step of :func:`lazy.interp.buildup` is a ridge, the first (no
    features) at the top and the full prediction at the bottom, drawn
    thicker. Every ridge shares one vertical scale, so heights compare
    across steps, and each lower ridge hides the one above where they
    overlap. A dashed line marks the true target. The x axis is trimmed to
    where any density exceeds a thousandth of the tallest, the true target
    kept in view.

    To the right of the ridges, a sidebar panel per metric draws each
    step's change in the metric as a bar in the metric's colour, with its
    value, on the ridges' rows. Its title names the metric, and its axis
    the units; the score with no features stands beside its first row
    ("base") and the full score beside its last ("full"). A new figure
    has a title that names the stage, the features' levels and the row,
    such as "Density build-up at the input, by column: explained row 12".
    The text takes the fonts of the attribution figures, as
    :func:`plot_importance` does. The plot changes no global state.

    Args:
        buildup: The build-up of :func:`lazy.interp.buildup`.
        metric: The name of one of ``buildup.metrics``, or a list of them,
            one sidebar panel each; ``None`` for every metric.
        overlap: How far a ridge's tallest peak may rise into the row above,
            as a fraction of a row; 0 for none.
        scale: The scale of each sidebar panel's changes: ``"linear"``,
            ``"symlog"``, or ``"auto"``, which is ``"symlog"`` in a panel
            whose largest absolute change is over ten times the next, and
            ``"linear"`` otherwise, as :func:`plot_importance` scales its
            bars. The axis label and the caption state a log scale.
        ax: The ridges' axes, then one axes per metric for its sidebar,
            which should share the ridges' y axis; ``None`` for new ones.
        fig: A figure or subfigure to draw the axes into; ``None`` for a
            new one. Ignored with ``ax``.

    Returns:
        The figure, its axes, the numbers drawn and a caption.

    Raises:
        ValueError: If ``metric`` names no metric of ``buildup.metrics`` or
            repeats one, ``overlap`` is negative or not finite, ``scale``
            is not one of its values, or ``ax`` does not hold one axes
            more than the metrics.
    """
    # The metrics are chosen as Explanation.importance chooses them.
    positions = interp._metric_positions(  # noqa: SLF001 - see above.
        buildup.metrics, metric
    )
    if not (isinstance(overlap, numbers.Real) and 0 <= overlap < math.inf):
        raise ValueError(f"overlap must be a finite number >= 0: {overlap=}")
    if scale not in _SCALES:
        raise ValueError(f"scale must be one of {_SCALES}: {scale=}")
    chosen = [buildup.metrics[position] for position in positions]
    n_steps = len(buildup.steps)
    if ax is not None:
        axes = list(ax)
        if len(axes) != 1 + len(chosen):
            raise ValueError(
                "ax must hold the ridges' axes and one axes per metric,"
                f" {1 + len(chosen)}: {len(axes)=}"
            )
        ridges, *sidebars = axes
    else:
        width, _ = style.figsize("text")
        figure = fig or plt.figure(
            figsize=(width, 1.0 + 0.32 * n_steps), layout="constrained"
        )
        grid = figure.add_gridspec(
            1, 1 + len(chosen), width_ratios=[1.5, *[1.0] * len(chosen)]
        )
        ridges = figure.add_subplot(grid[0, 0])
        sidebars = [
            figure.add_subplot(grid[0, 1 + k], sharey=ridges)
            for k in range(len(chosen))
        ]
    level_of = dict(zip(buildup.feature_names, buildup.levels, strict=False))
    labels = [
        f"{label} (mixed)"
        if len(added) == 1 and level_of.get(added[0]) == "mixed"
        else label
        for label, added in zip(
            buildup.steps, buildup.features_added, strict=True
        )
    ]
    bases = np.arange(n_steps)[::-1].astype(float)
    _ridges(ridges, buildup, bases, labels, overlap)
    columns: dict[str, npt.NDArray[np.float64]] = {}
    logs = []
    for one, position, axis in zip(chosen, positions, sidebars, strict=True):
        scores = buildup.scores[position]
        changes, log = _sidebar(axis, one, scores, bases, scale)
        columns[one.name] = scores
        columns[f"{one.name}_change"] = np.concatenate([[np.nan], changes])
        logs.append(log)
    # A title would replace one that the caller set.
    if ax is None:
        _suptitle(
            ridges.figure,
            f"Density build-up at {buildup.stage or 'the input'}"
            f"{_level(buildup.levels)}",
            buildup.n_members,
            f"explained row {buildup.row}",
        )
    return BuildupPlot(
        ridges.figure,
        (ridges, *sidebars),
        pd.DataFrame(columns, index=labels),
        _buildup_caption(buildup, any(logs)),
    )


def _ridges(
    ax: mpl_axes.Axes,
    buildup: interp.Buildup,
    bases: npt.NDArray[np.float64],
    labels: Sequence[str],
    overlap: float,
) -> None:
    """Draws the densities of a build-up as ridges, the first on top.

    Each ridge is filled with white under its line, and a later ridge is
    drawn above an earlier one, so that it hides the earlier one where
    they overlap. The ridges are ink, since the metrics' colours belong to
    the sidebar and the densities do not depend on a metric.

    Args:
        ax: The axes to draw into.
        buildup: The build-up.
        bases: The baseline of each step's ridge, shape (n_steps,).
        labels: The label of each step.
        overlap: ``overlap`` of :func:`plot_buildup`.
    """
    x = buildup.grid.centers
    densities = buildup.densities
    peak = float(densities.max()) or 1.0
    heights = densities / peak * (1.0 + overlap)
    n_steps = len(bases)
    color = _interp_style.INK
    for step in range(n_steps):
        last = step == n_steps - 1
        base, top = bases[step], bases[step] + heights[step]
        z = 3 + 3 * step
        ax.fill_between(x, base, top, color="white", lw=0, zorder=z)
        ax.fill_between(
            x,
            base,
            top,
            color=color,
            alpha=0.3 if last else 0.08,
            lw=0,
            zorder=z + 1,
        )
        ax.plot(x, top, color=color, lw=1.6 if last else 0.9, zorder=z + 2)
    ax.axvline(
        buildup.y,
        color=_interp_style.INK,
        ls="--",
        lw=0.8,
        zorder=3 + 3 * n_steps,
        gid="truth",
    )
    shown = np.flatnonzero(densities.max(axis=0) > _TRIM * peak)
    if shown.size:
        low = min(x[shown[0]], buildup.y)
        high = max(x[shown[-1]], buildup.y)
        pad = 0.03 * (high - low or 1.0)
        ax.set_xlim(low - pad, high + pad)
    ax.set_yticks(bases, labels)
    ax.set_ylim(-0.25, n_steps + overlap)
    _quiet_axes(ax)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("target", color=_interp_style.INK_SECONDARY)


def _sidebar(
    ax: mpl_axes.Axes,
    metric: interp.Metric,
    scores: npt.NDArray[np.float64],
    bases: npt.NDArray[np.float64],
    scale: str,
) -> tuple[npt.NDArray[np.float64], bool]:
    """Draws each step's change in one metric as a bar, with its value.

    Args:
        ax: The axes to draw into.
        metric: The metric of this panel.
        scores: The score after each step, shape (n_steps,), in the
            metric's units.
        bases: The row of each step, shape (n_steps,).
        scale: ``scale`` of :func:`plot_buildup`.

    Returns:
        The changes, shape (n_steps - 1,), and whether the panel is on a
        symmetric log scale, as a tuple (changes, log).
    """
    changes = np.diff(scores)
    log, linthresh = _log_scale(np.abs(changes), "bar", scale)
    if log:
        ax.set_xscale("symlog", linthresh=linthresh, linscale=1.0)
    ax.barh(
        bases[1:],
        changes,
        height=_STEP_BAR,
        color=_interp_style.METRIC_COLORS[metric.name],
        zorder=3,
    )
    ax.axvline(0.0, color=_interp_style.BASELINE, lw=0.8, zorder=2.5)
    # The margin, in the axis's own scale, holds each bar's value; a bar's
    # base at zero stays at the panel's edge when every bar has one sign.
    ax.margins(x=_SIDEBAR_MARGIN)
    for step, change in enumerate(changes, start=1):
        ax.text(
            change,
            bases[step],
            f" {change:+.2g} ",
            ha="left" if change >= 0 else "right",
            va="center",
            color=_interp_style.INK,
            fontsize="small",
        )
    # The base and full scores stand in a column at the panel's right
    # edge, where no bar can cover them.
    for word, score, base in (
        ("base", scores[0], bases[0]),
        ("full", scores[-1], bases[-1]),
    ):
        ax.annotate(
            f"{word} {score:.3g}",
            (1.0, base),
            xycoords=("axes fraction", "data"),
            xytext=(3.0, 0.0),
            textcoords="offset points",
            ha="left",
            va="center",
            annotation_clip=False,
            fontsize="x-small",
            color=_interp_style.INK_SECONDARY,
            gid=word,
        )
    _quiet_axes(ax)
    ax.tick_params(axis="y", labelleft=False)
    if log:
        _decade_ticks(ax, linthresh)
    # The units go on a line of their own, since a sidebar is narrow.
    ax.set_xlabel(
        f"change\n({metric.units})" + ("\n(symlog)" if log else ""),
        color=_interp_style.INK_SECONDARY,
    )
    ax.set_title(
        metric.label, color=_interp_style.INK, loc="left", fontsize="medium"
    )
    return changes, log


def _buildup_level(buildup: interp.Buildup) -> str:
    """The granularity of a build-up's features, for a caption.

    Args:
        buildup: The build-up.

    Returns:
        ``", by column"``, ``", by modality group"``, ``", by embedding
        dimension of poster"`` and the like; empty with no levels.
    """
    groups = {
        name
        for name, level in zip(
            buildup.feature_names, buildup.levels, strict=False
        )
        if level == "group"
    }
    words = {
        "mixed": "mixed reduced column",
        "group": "modality group"
        if groups <= set(_interp_style.MODALITY_COLORS)
        else "group",
    }
    parts = []
    for level in dict.fromkeys(buildup.levels):
        if level not in _UNITS:
            parts.append(words.get(level, level))
            continue
        opened = dict.fromkeys(
            source
            for source, one in zip(
                buildup.sources, buildup.levels, strict=False
            )
            if one == level
        )
        parts.append(f"{_UNITS[level]} of {', '.join(opened)}")
    return f", by {' and '.join(parts)}" if parts else ""


def _buildup_caption(buildup: interp.Buildup, log: bool) -> str:
    """What a build-up's ridges, line and bars are.

    Args:
        buildup: The build-up drawn.
        log: Whether a sidebar panel is on a symmetric log scale.

    Returns:
        A caption of a few sentences.
    """
    stage = buildup.stage or "the input"
    parts = [
        f"Ridges: the predicted density of explained row {buildup.row} after"
        f" adding the features at {stage}{_buildup_level(buildup)} in order,"
        " from none at the top (the model's estimate of the target's"
        " marginal distribution) to all at the bottom.",
        "Dashed line: the true value.",
        "Bars: each step's change in the score, the feature's marginal"
        " contribution given the features above it in this order, not its"
        " attribution.",
        _ORDER_CAPTIONS[buildup.order_by],
    ]
    n_folded = len(buildup.features_added[-1])
    if n_folded > 1:
        which = "remaining" if buildup.order_by is None else "smaller"
        parts.append(
            f"The last step adds the {n_folded} {which} features together."
        )
    parts.append(
        "Each step refit the whole model, its steps included."
        if buildup.exact
        else "Each step refit the final model alone; the pipeline's steps"
        " stayed as fitted."
    )
    return " ".join(parts) + (_symlog_caption("bar") if log else "")


# The lanes of the context rows' ticks, as (bottom, top) on their axes:
# the rows that help, or raise a prediction, above those that hurt.
_LANES = {"up": (0.55, 0.95), "down": (0.05, 0.45)}
# The width of a context row's tick, in points, at no influence and at the
# largest drawn.
_TICK_WIDTHS = (0.6, 3.0)


@dataclasses.dataclass
class ContextDensityPlot:
    """A row's density over its context rows' targets, with the numbers.

    Attributes:
        figure: The figure of the axes.
        axes: The density's axes, then the lanes' axes below it.
        context: The context rows drawn, one row each, indexed by their
            position in ``X_context``, from the most positive influence to
            the most negative: ``y_context``, the row's target, and
            ``influence``, its attribution for the explained row, in the
            metric's units, and ``lane``, ``"up"`` or ``"down"``.
        caption: What the line, the ticks, their lanes, colours and widths
            are, in a few sentences, for the figure's caption.
    """

    figure: mpl_figure.Figure
    axes: tuple[mpl_axes.Axes, mpl_axes.Axes]
    context: pd.DataFrame
    caption: str


@mpl.rc_context(_interp_style.RC_PARAMS)
def plot_context_density(  # noqa: GS030 - scikit-learn's X.
    context_explanation: interp.ContextExplanation,
    row: int,
    *,
    model: typing.Any,
    X: typing.Any,
    metric: str | None = None,
    max_context: int | None = None,
) -> ContextDensityPlot:
    """Draws one explained row's density over the context rows' targets.

    The top panel draws the row's predicted density, from
    ``model.predict_distribution``, on the model's grid, with its true
    target as a dashed line. Its x axis is trimmed to where the density
    exceeds a thousandth of its peak, the true target and the context
    targets drawn kept in view. Below, each context row is a tick at its
    target, in one of two lanes: the upper the rows whose influence on
    the row's metric is positive (they help a score, or raise the mean),
    the lower those whose influence is negative. A tick's colour is its
    influence on :data:`lazy.plotting._interp_style.DIVERGING`, centred at
    zero, blue for a positive one, and its width grows with the influence's
    size. A context row of no influence is not drawn. The text takes the
    fonts of the attribution figures, and the plot changes no global
    state.

    Args:
        context_explanation: The attributions of
            :func:`lazy.interp.explain_context`, which keep ``y_context``
            and ``y``.
        row: The position of an explained row.
        model: The fitted model that was explained.
        X: The explained rows, as given to :func:`lazy.interp.explain_context`,
            shape (n_rows, n_columns).
        metric: The name of one of the explanation's metrics; ``None`` for
            the first.
        max_context: The most context rows to draw, those of largest
            absolute influence; ``None`` for every row of nonzero
            influence. The caption counts those left out.

    Returns:
        The figure, its axes, the numbers drawn and a caption.

    Raises:
        ValueError: If the explanation keeps no ``y_context`` or ``y``,
            ``row`` is not an explained row, ``X`` does not hold the
            explained rows, ``metric`` names no metric of the explanation
            or ``max_context`` is not a positive integer or ``None``.
        sklearn.exceptions.NotFittedError: If ``model`` is not fitted.
    """
    explanation = context_explanation
    if explanation.y_context is None or explanation.y is None:
        raise ValueError(
            "plot_context_density needs the targets of the context and of"
            " the explained rows, which explain_context keeps: this"
            " ContextExplanation was made by hand or pickled before"
        )
    n_rows = explanation.values.shape[1]
    _check_row("row", row, n_rows)
    if len(X) != n_rows:
        raise ValueError(
            f"X must hold the {n_rows} explained rows: got {len(X)} rows"
        )
    _check_most("max_context", max_context)
    position = interp._metric_index(  # noqa: SLF001 - the metric lookup explain uses.
        explanation.metrics, metric
    )
    chosen = explanation.metrics[position]
    query = (
        X.iloc[row : row + 1]
        if isinstance(X, pd.DataFrame)
        else np.asarray(X)[row : row + 1]
    )
    truth = float(explanation.y[row])
    grid = interp._grid(  # noqa: SLF001 - the grid explain scores on.
        None, model, explanation.y_context, explanation.y
    )
    density = model.predict_distribution(query).on_grid(grid)[0]
    influence = explanation.values[position, row]
    drawn = np.flatnonzero(influence != 0)
    n_zero = len(influence) - len(drawn)
    order = np.argsort(-np.abs(influence[drawn]), kind="stable")
    drawn = drawn[order[:max_context]]
    n_beyond = len(order) - len(drawn)
    drawn = drawn[np.argsort(-influence[drawn], kind="stable")]
    targets = explanation.y_context[explanation.context_rows[drawn]]
    table = pd.DataFrame(
        {
            "y_context": targets,
            "influence": influence[drawn],
            "lane": np.where(influence[drawn] > 0, "up", "down"),
        },
        index=pd.Index(explanation.context_rows[drawn], name="context_row"),
    )

    width, _ = style.figsize("text")
    figure = plt.figure(figsize=(width, 0.5 * width), layout="constrained")
    top, lanes = figure.subplots(
        2, 1, sharex=True, gridspec_kw={"height_ratios": [3.0, 1.0]}
    )
    x = grid.centers
    ink = _interp_style.INK
    top.fill_between(x, 0.0, density, color=ink, alpha=0.08, lw=0)
    top.plot(x, density, color=ink, lw=1.2)
    for ax in (top, lanes):
        ax.axvline(truth, color=ink, ls="--", lw=0.8, gid="truth")
    peak = float(density.max()) or 1.0
    shown = np.flatnonzero(density > _TRIM * peak)
    ends = [truth, *targets]
    if shown.size:
        ends += [x[shown[0]], x[shown[-1]]]
    low, high = min(ends), max(ends)
    pad = 0.03 * (high - low or 1.0)
    top.set_xlim(low - pad, high + pad)
    top.set_ylim(0.0, 1.05 * peak)
    _quiet_axes(top)
    top.tick_params(axis="x", labelbottom=False)
    top.tick_params(axis="y", labelcolor=_interp_style.INK_SECONDARY)
    top.set_ylabel(
        "density\n(inverse target units)", color=_interp_style.INK_SECONDARY
    )

    reach = float(np.abs(table["influence"]).max()) if len(table) else 1.0
    norm = colors.CenteredNorm(0.0, reach)
    words = ("helps", "hurts") if chosen.directed else ("raises", "lowers")
    verbs = [word[:-1] for word in words]
    for lane, word in zip(_LANES, words, strict=True):
        part = table[table["lane"] == lane]
        bottom, ceiling = _LANES[lane]
        segments = [
            [(target, bottom), (target, ceiling)]
            for target in part["y_context"]
        ]
        size = np.abs(part["influence"].to_numpy()) / reach
        lanes.add_collection(
            mpl_collections.LineCollection(
                segments,
                colors=_interp_style.DIVERGING(norm(part["influence"])),
                linewidths=_TICK_WIDTHS[0]
                + (_TICK_WIDTHS[1] - _TICK_WIDTHS[0]) * size,
                gid=lane,
            )
        )
    lanes.set_ylim(0.0, 1.0)
    lanes.set_yticks(
        [sum(_LANES["up"]) / 2, sum(_LANES["down"]) / 2], labels=list(words)
    )
    _quiet_axes(lanes)
    lanes.grid(axis="x", visible=False)
    lanes.set_xlabel("target", color=_interp_style.INK_SECONDARY)
    bar = figure.colorbar(
        cm.ScalarMappable(norm, _interp_style.DIVERGING),
        ax=[top, lanes],
        location="right",
        shrink=0.6,
        aspect=25,
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(
        labelsize="small", length=2, labelcolor=_interp_style.INK_SECONDARY
    )
    bar.set_label(
        f"influence ({chosen.units})",
        color=_interp_style.INK_SECONDARY,
        fontsize="small",
    )
    figure.suptitle(
        # Two lines, so that the title fits the text's width.
        f"Explained row {row}: predicted density and the context rows'"
        f" targets,\nby influence on {chosen.label}",
        color=ink,
        x=0.0,
        ha="left",
        fontweight="bold",
    )
    own = "the row's"
    caption = (
        f"Line: explained row {row}'s predicted density; dashed line: its"
        f" true target. Ticks: one per context row, at its target; the upper"
        f" lane holds the rows that {verbs[0]} the row's {chosen.label}"
        f" (positive influence), the lower those that {verbs[1]} it."
        " Colour: the influence, blue for positive and warm for negative,"
        " centred at zero; width grows with its size. A context row's"
        f" influence: {_INFLUENCE[explanation.method].format(own)}."
    )
    parts = [f"{n_zero:,} with no influence"] if n_zero else []
    parts += [f"{n_beyond:,} of smaller influence"] if n_beyond else []
    if parts:
        caption += f" Not shown: {' and '.join(parts)}."
    return ContextDensityPlot(figure, (top, lanes), table, caption)
