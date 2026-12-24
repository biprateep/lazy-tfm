# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Plots of distributional partial dependence and ICE curves."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import math
import numbers
from typing import Any

import matplotlib as mpl
from matplotlib import axes as mpl_axes
from matplotlib import figure as mpl_figure
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy import _dependence
from lazy.plotting import _figures
from lazy.plotting import _guard  # noqa: F401 - checks matplotlib on import.
from lazy.plotting import _interp_style
from lazy.plotting import style

__all__ = ["DependencePlot", "plot_dependence"]

_is_bool = _dependence._is_bool  # noqa: SLF001 - shared helper.
_check_positive_int = _dependence._check_positive_int  # noqa: SLF001 - shared helper.


@dataclasses.dataclass(frozen=True)
class DependencePlot:
    """A distributional partial-dependence figure, with its data and caption.

    Attributes:
        figure: The figure, or subfigure, holding ``ax``.
        ax: The axes drawn into.
        data: Summary table matching :meth:`lazy.interp.Dependence.table`
            restricted to any selected ``level`` or ``classes`` subset.
        caption: Caption stating the per-row-average definition and caveats.
    """

    figure: mpl_figure.Figure | mpl_figure.SubFigure
    ax: mpl_axes.Axes
    data: pd.DataFrame
    caption: str


def _select_levels(
    dep: _dependence.Dependence, level: float | Sequence[float] | None
) -> tuple[float, ...]:
    if level is None:
        return tuple(sorted(dep.levels, reverse=True))
    if _is_bool(level) or isinstance(level, (str, bytes)):
        raise ValueError(f"level must be a float or sequence: {level!r}")
    raw: tuple[Any, ...] = (
        (level,)
        if isinstance(level, numbers.Real)
        else tuple(level)
        if isinstance(level, Sequence) and level
        else ()
    )
    if not raw:
        raise ValueError(f"level must be a non-empty sequence: {level!r}")
    matched: list[float] = []
    for item in raw:
        if _is_bool(item) or not isinstance(item, numbers.Real):
            raise ValueError(f"each level must be in (0, 1): {item!r}")
        found = next(
            (
                s
                for s in dep.levels
                if math.isclose(float(item), s, rel_tol=0, abs_tol=1e-12)
            ),
            None,
        )
        if found is None:
            raise ValueError(
                f"level {float(item)!r} not among computed levels {dep.levels}"
            )
        if found not in matched:
            matched.append(found)
    return tuple(sorted(matched, reverse=True))


def _select_classes(
    dep_classes: npt.NDArray[Any], requested: Sequence[Any] | None
) -> list[int]:
    if requested is None:
        return list(range(dep_classes.size))
    if (
        isinstance(requested, (str, bytes))
        or not isinstance(requested, Sequence)
        or not requested
    ):
        raise ValueError(f"classes must be a non-empty sequence: {requested!r}")
    positions: list[int] = []
    for label in requested:
        match = next(
            (
                i
                for i, c in enumerate(dep_classes)
                if _is_bool(c) == _is_bool(label) and c == label
            ),
            None,
        )
        if match is None:
            raise ValueError(f"class {label!r} not in {dep_classes.tolist()}")
        if match in positions:
            raise ValueError(f"classes contains duplicate label: {label!r}")
        positions.append(match)
    return sorted(positions)


def _plot_ice(
    ax: mpl_axes.Axes,
    x: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    *,
    joined: bool,
    color: str,
    alpha: float,
    lw: float,
    jitter: float,
    rng: np.random.Generator,
    label: str | None = None,
) -> None:
    if joined:
        lines = ax.plot(
            x, values, color=color, alpha=alpha, linewidth=lw, zorder=0.5
        )
        if label:
            lines[0].set_label(label)
    else:
        dx = rng.uniform(-jitter, jitter, size=values.size)
        ax.plot(
            np.repeat(x, values.shape[1]) + dx,
            values.ravel(),
            linestyle="none",
            marker=".",
            markersize=3.5,
            color=color,
            alpha=min(1.0, alpha + 0.06),
            zorder=0.5,
            label=label,
        )


def _build_caption(
    dep: _dependence.Dependence,
    levels: tuple[float, ...],
    *,
    ice: bool,
    n_ice: int,
) -> str:
    n_rows = int(dep.row_indices.size)
    if dep.task == "regression":
        lvl_text = ", ".join(f"{lvl * 100.0:g}%" for lvl in levels)
        text = (
            f"Partial dependence of {dep.feature} averaged across {n_rows} "
            "rows. Markers show the average of each row's predicted median, "
            "and intervals span the averages of each row's central-interval "
            f"endpoints ({lvl_text}), not the median or interval of the "
            "averaged mixture distribution."
        )
        noun = "individual row medians"
    else:
        text = (
            f"Partial dependence of {dep.feature} averaged across {n_rows} "
            "rows. Each class shows the average predicted probability in "
            "classes_ order."
        )
        noun = "individual rows per class"
    if ice:
        scope = f"{n_ice} of {n_rows}" if n_ice < n_rows else f"all {n_ice}"
        text += f" Single rows show {scope} {noun}."
    if dep.correlated_features:
        names = ", ".join(
            f"{n} (r={r:+.2f})" for n, r in dep.correlated_features
        )
        text += (
            f" Caution: {dep.feature} is correlated with {names}; "
            "some rows evaluated on the plot may not occur in practice."
        )
    return text


def _draw_regression(
    ax: mpl_axes.Axes,
    dep: _dependence.Dependence,
    x: npt.NDArray[np.float64],
    levels: tuple[float, ...],
    ice_idx: npt.NDArray[np.intp],
    *,
    joined: bool,
    kwargs: dict[str, Any],
) -> None:
    assert dep.median is not None and dep.ice_median is not None  # noqa: GS003
    assert dep.lower is not None and dep.upper is not None  # noqa: GS003
    opts = dict(kwargs)
    color = opts.pop("color", _interp_style.CATEGORICAL[0])
    label = opts.pop("label", "mean row median")
    lw = opts.pop("linewidth", opts.pop("lw", 1.8))
    zorder = opts.pop("zorder", 3.0)
    if ice_idx.size:
        _plot_ice(
            ax,
            x,
            dep.ice_median[:, ice_idx],
            joined=joined,
            color=_interp_style.INK_SECONDARY,
            alpha=0.22,
            lw=0.7,
            jitter=0.08,
            rng=np.random.default_rng(0),
            label=f"single rows ({ice_idx.size})",
        )
    n_bands = len(levels)
    for i, lvl in enumerate(levels):
        frac = 0.5 if n_bands == 1 else i / (n_bands - 1)
        band_label = f"mean {lvl * 100.0:g}% interval"
        if joined:
            ax.fill_between(
                x,
                dep.lower[lvl],
                dep.upper[lvl],
                color=color,
                alpha=0.24 if n_bands == 1 else 0.14 + 0.18 * frac,
                linewidth=0.0,
                label=band_label,
                zorder=1.0 + 0.1 * i,
            )
        else:
            ax.vlines(
                x,
                dep.lower[lvl],
                dep.upper[lvl],
                color=color,
                alpha=0.7 if n_bands == 1 else 0.45 + 0.45 * frac,
                linewidth=3.0 if n_bands == 1 else 1.8 + 2.6 * frac,
                label=band_label,
                zorder=1.0 + 0.1 * i,
            )
    if not joined or dep.is_categorical:
        opts.setdefault("marker", "o")
    ax.plot(
        x,
        dep.median,
        color=color,
        linestyle="-" if joined else "none",
        linewidth=lw,
        label=label,
        zorder=zorder,
        **opts,
    )
    ax.set_ylabel("predicted target", color=_interp_style.INK_SECONDARY)


def _draw_classification(
    ax: mpl_axes.Axes,
    dep: _dependence.Dependence,
    x: npt.NDArray[np.float64],
    cls_pos: list[int],
    ice_idx: npt.NDArray[np.intp],
    *,
    joined: bool,
    kwargs: dict[str, Any],
) -> None:
    assert dep.classes is not None  # noqa: GS003
    assert dep.probabilities is not None  # noqa: GS003
    assert dep.ice_probabilities is not None  # noqa: GS003
    opts = dict(kwargs)
    lw = opts.pop("linewidth", opts.pop("lw", 1.6))
    zorder = opts.pop("zorder", 2.0)
    override_color = opts.pop("color", None)
    opts.pop("label", None)
    n_cls = len(cls_pos)
    span = min(0.32, 0.14 * (n_cls - 1)) if not joined and n_cls > 1 else 0.0
    offsets = (
        np.linspace(-span / 2.0, span / 2.0, n_cls)
        if span > 0
        else np.zeros(n_cls)
    )
    rng = np.random.default_rng(0)
    jitter = min(0.05, 0.35 * (span / (n_cls - 1))) if span > 0 else 0.05
    for k, pos in enumerate(cls_pos):
        color = (
            override_color
            if override_color is not None
            else _interp_style.CATEGORICAL[k % len(_interp_style.CATEGORICAL)]
        )
        xk = x + offsets[k]
        if ice_idx.size:
            _plot_ice(
                ax,
                xk,
                dep.ice_probabilities[:, ice_idx, pos],
                joined=joined,
                color=color,
                alpha=0.18,
                lw=0.6,
                jitter=jitter,
                rng=rng,
            )
        cls_opts = dict(opts)
        if not joined or dep.is_categorical:
            cls_opts.setdefault("marker", "o")
        ax.plot(
            xk,
            dep.probabilities[:, pos],
            color=color,
            linestyle="-" if joined else "none",
            linewidth=lw,
            label=str(dep.classes[pos]),
            zorder=zorder,
            **cls_opts,
        )
    ax.set_ylabel("mean probability", color=_interp_style.INK_SECONDARY)
    ax.set_ylim(-0.02, 1.02)


@mpl.rc_context(_interp_style.RC_PARAMS)
def plot_dependence(
    dep: _dependence.Dependence,
    *,
    ax: mpl_axes.Axes | None = None,
    ice: bool = False,
    level: float | Sequence[float] | None = None,
    max_ice: int = 50,
    classes: Sequence[Any] | None = None,
    **kwargs: Any,
) -> DependencePlot:
    """Plots distributional partial-dependence curves with optional single rows.

    Numeric columns and ordered ``pd.Categorical`` columns draw joined lines
    and shaded nested bands. Unordered categories and single-point grids draw
    points with vertical interval bars (or horizontally offset points for
    multi-class classification) and jittered single-row dots when ``ice=True``.
    Standalone figures place the legend below the axes so it never covers data.

    Args:
        dep: Output of :func:`lazy.interp.dependence`.
        ax: Existing axes to draw into; creates a new figure when ``None``.
        ice: Whether to overlay individual rows behind the summary.
        level: Coverage level or sequence for regression; ``None`` draws all.
        max_ice: Maximum single rows shown when ``ice=True``.
        classes: Subset of class labels for classification in ``classes_``
            order.
        **kwargs: Forwarded to summary ``ax.plot`` calls.

    Returns:
        Frozen :class:`DependencePlot`.

    Raises:
        ValueError: If ``max_ice``, ``level``, or ``classes`` are invalid, or
            passed for the wrong task.
    """
    max_ice_i = _check_positive_int(max_ice, "max_ice")
    if dep.task == "regression" and classes is not None:
        raise ValueError("classes applies only to classification dependence")
    if dep.task == "classification" and level is not None:
        raise ValueError("level applies only to regression dependence")

    created = ax is None
    if ax is None:
        col_w = style.figsize("column")[0]
        fig_h = 3.45 if (dep.task == "regression" and ice) else 3.25
        target_ax = plt.figure(
            figsize=(col_w, fig_h), layout="constrained"
        ).add_subplot(1, 1, 1)
    else:
        target_ax = ax
    if dep.is_categorical:
        x = np.arange(dep.grid.size, dtype=np.float64)
        target_ax.set_xticks(x, [str(v) for v in dep.grid])
        target_ax.set_xlim(-0.5, x.size - 0.5)
    else:
        x = np.asarray(dep.grid, dtype=np.float64)
    joined = dep.ordered and x.size > 1
    n_rows = int(dep.row_indices.size)
    ice_idx = (
        np.empty(0, dtype=np.intp)
        if not ice
        else (
            np.arange(n_rows, dtype=np.intp)
            if n_rows <= max_ice_i
            else np.round(np.linspace(0, n_rows - 1, max_ice_i)).astype(np.intp)
        )
    )
    table = dep.table()
    if dep.task == "regression":
        levels = _select_levels(dep, level)
        _draw_regression(
            target_ax, dep, x, levels, ice_idx, joined=joined, kwargs=kwargs
        )
        want = {"median"}
        for lvl in levels:
            want.update((f"lower_{lvl}", f"upper_{lvl}"))
        idx = [
            0,
            *(i for i, c in enumerate(table.columns) if i >= 1 and c in want),
        ]
        caption = _build_caption(dep, levels, ice=ice, n_ice=int(ice_idx.size))
    else:
        assert dep.classes is not None
        cls_pos = _select_classes(dep.classes, classes)
        _draw_classification(
            target_ax, dep, x, cls_pos, ice_idx, joined=joined, kwargs=kwargs
        )
        idx = [0, *(1 + pos for pos in cls_pos)]
        caption = _build_caption(dep, (), ice=ice, n_ice=int(ice_idx.size))
    data = (
        table
        if idx == list(range(table.shape[1]))
        else table.iloc[:, idx].copy()
    )

    fig_w_pt = (target_ax.figure.bbox.width / target_ax.figure.dpi) * 72.0
    label_max_pt = (
        0.78 * fig_w_pt
        if created
        else max(
            72.0,
            min(
                0.78 * fig_w_pt,
                0.95 * target_ax.get_position().width * fig_w_pt,
            ),
        )
    )
    label_font = font_manager.FontProperties(
        family=_interp_style.RC_PARAMS["font.family"],
        size=mpl.rcParams["axes.labelsize"],
    )
    xlabel = _figures.wrap_text(dep.feature, label_max_pt, label_font)
    target_ax.set_xlabel(xlabel, color=_interp_style.INK_SECONDARY)
    target_ax.spines["top"].set_visible(False)
    target_ax.spines["right"].set_visible(False)
    target_ax.spines["bottom"].set(color=_interp_style.BASELINE, linewidth=0.6)
    target_ax.spines["left"].set(color=_interp_style.BASELINE, linewidth=0.6)
    target_ax.grid(axis="y", color=_interp_style.GRID, linewidth=0.6)
    target_ax.grid(axis="x", visible=False)
    target_ax.set_axisbelow(True)
    target_ax.tick_params(
        axis="both",
        which="both",
        top=False,
        right=False,
        direction="out",
        length=3,
        width=0.6,
        color=_interp_style.BASELINE,
        labelcolor=_interp_style.INK_SECONDARY,
    )
    if created:
        handles, labels = target_ax.get_legend_handles_labels()
        ncol = min(max(len(handles), 1), 2 if dep.task == "regression" else 3)
        title_font = font_manager.FontProperties(
            family=_interp_style.RC_PARAMS["font.family"],
            size=mpl.rcParams["figure.titlesize"],
            weight="bold",
        )
        title = _figures.wrap_text(
            f"Dependence on {dep.feature}", 0.96 * fig_w_pt, title_font
        )
        target_ax.figure.suptitle(
            title,
            color=_interp_style.INK,
            x=0.02,
            ha="left",
            fontweight="bold",
        )
        target_ax.figure.legend(
            handles,
            labels,
            loc="outside lower left",
            ncol=ncol,
            frameon=False,
            fontsize="x-small",
            handlelength=1.2,
            handletextpad=0.4,
            columnspacing=0.8,
            labelspacing=0.25,
            borderaxespad=0.0,
        )
    else:
        target_ax.legend(frameon=False, fontsize="small")
    return DependencePlot(
        figure=target_ax.figure, ax=target_ax, data=data, caption=caption
    )
