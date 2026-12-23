# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Plots of distributional partial dependence and ICE curves.

:func:`plot_dependence` draws the output of :func:`lazy.interp.dependence` for
both regression (average across rows of each row's predicted median and
central-interval endpoints, with optional ICE median curves) and
classification (average across rows of predicted class probabilities in
``classes_`` order, with optional per-class ICE curves). Requires the optional
``plotting`` extra (``pip install 'lazy-tfm[plotting]'``).
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import math
import numbers
from typing import Any

import matplotlib as mpl
from matplotlib import axes as mpl_axes
from matplotlib import figure as mpl_figure
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy import _dependence
from lazy.plotting import _guard  # noqa: F401 - checks matplotlib on import.
from lazy.plotting import _interp_style
from lazy.plotting import style

__all__ = ["DependencePlot", "plot_dependence"]


@dataclasses.dataclass(frozen=True)
class DependencePlot:
    """A distributional partial-dependence figure, with its data and caption.

    Attributes:
        figure: The figure, or subfigure, holding ``ax``.
        ax: The axes drawn into.
        data: The plotted summary table, matching
            :meth:`lazy.interp.Dependence.table` restricted to any selected
            ``level`` or ``classes`` subset.
        caption: Caption stating the per-row-average definition and any
            correlated-feature caveat.
    """

    figure: mpl_figure.Figure | mpl_figure.SubFigure
    ax: mpl_axes.Axes
    data: pd.DataFrame
    caption: str


def _is_bool(value: Any) -> bool:
    """Whether ``value`` is a Python or NumPy boolean."""
    return isinstance(value, (bool, np.bool_))


def _check_max_ice(max_ice: int) -> int:
    """Validates ``max_ice`` as a strictly positive integer."""
    if (
        not isinstance(max_ice, numbers.Integral)
        or _is_bool(max_ice)
        or int(max_ice) < 1
    ):
        raise ValueError(f"max_ice must be a positive integer: {max_ice!r}")
    return int(max_ice)


def _select_levels(
    dep: _dependence.Dependence,
    level: float | Sequence[float] | None,
) -> tuple[float, ...]:
    """Selects regression coverage levels, sorted widest to narrowest."""
    if level is None:
        return tuple(sorted(dep.levels, reverse=True))
    if _is_bool(level):
        raise ValueError(
            f"level must be a float or sequence of floats: {level!r}"
        )
    if isinstance(level, numbers.Real):
        raw_levels: tuple[Any, ...] = (level,)
    elif isinstance(level, (str, bytes)) or not isinstance(level, Sequence):
        raise ValueError(
            f"level must be a float or non-empty sequence: {level!r}"
        )
    else:
        if not level:
            raise ValueError("level sequence must be non-empty")
        raw_levels = tuple(level)

    matched: list[float] = []
    for raw in raw_levels:
        if _is_bool(raw) or not isinstance(raw, numbers.Real):
            raise ValueError(
                f"each level must be a real number in (0, 1): {raw!r}"
            )
        val = float(raw)
        found = next(
            (
                stored
                for stored in dep.levels
                if math.isclose(val, stored, rel_tol=0.0, abs_tol=1e-12)
            ),
            None,
        )
        if found is None:
            raise ValueError(
                f"level {val!r} is not among computed levels {dep.levels}"
            )
        if found not in matched:
            matched.append(found)
    return tuple(sorted(matched, reverse=True))


def _select_class_positions(
    dep_classes: npt.NDArray[Any],
    requested: Sequence[Any] | None,
) -> list[int]:
    """Maps requested class labels to indices in ``classes_`` order."""
    if requested is None:
        return list(range(dep_classes.size))
    if isinstance(requested, (str, bytes)) or not isinstance(
        requested, Sequence
    ):
        raise ValueError(
            f"classes must be a non-empty sequence of labels: {requested!r}"
        )
    if not requested:
        raise ValueError("classes must be non-empty")
    positions: list[int] = []
    for label in requested:
        is_bool = _is_bool(label)
        match = next(
            (
                idx
                for idx, candidate in enumerate(dep_classes)
                if _is_bool(candidate) == is_bool and candidate == label
            ),
            None,
        )
        if match is None:
            raise ValueError(
                f"class {label!r} is not among {dep_classes.tolist()}"
            )
        if match in positions:
            raise ValueError(f"classes contains duplicate label: {label!r}")
        positions.append(match)
    positions.sort()
    return positions


def _ice_indices(n_rows: int, max_ice: int) -> npt.NDArray[np.intp]:
    """Deterministically selects up to ``max_ice`` evenly spaced row indices."""
    if n_rows <= max_ice:
        return np.arange(n_rows, dtype=np.intp)
    return np.round(np.linspace(0, n_rows - 1, max_ice)).astype(np.intp)


def _style_axes(ax: mpl_axes.Axes) -> None:
    """Applies quiet horizontal-grid styling matching attribution figures."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set(color=_interp_style.BASELINE, linewidth=0.6)
    ax.grid(axis="y", color=_interp_style.GRID, linewidth=0.6)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(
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


def _correlation_caption(dep: _dependence.Dependence) -> str:
    """Formats the correlated-feature caveat sentence, if applicable."""
    if not dep.correlated_features:
        return ""
    details = ", ".join(
        f"{name} (r={r:+.2f})" for name, r in dep.correlated_features
    )
    return (
        f" Caution: {dep.feature} is correlated with {details}; "
        "some rows evaluated on the plot may not occur in practice."
    )


def _format_level(level: float) -> str:
    """Formats a coverage level as a compact percentage label."""
    return f"{level * 100.0:g}%"


def _build_caption(
    dep: _dependence.Dependence,
    selected_levels: tuple[float, ...],
    *,
    ice: bool,
    n_ice: int,
) -> str:
    """Builds the figure caption stating the per-row-average definition."""
    n_rows = int(dep.row_indices.size)
    if dep.task == "regression":
        level_text = ", ".join(_format_level(lvl) for lvl in selected_levels)
        text = (
            f"Partial dependence of {dep.feature} averaged across {n_rows} "
            "rows. The line is the average of each row's predicted median, "
            "and each shaded band spans the averages of each row's lower and "
            f"upper central-interval endpoints ({level_text}), not the median "
            "or interval of the averaged mixture distribution."
        )
        if ice:
            if n_ice < n_rows:
                text += (
                    f" Faint curves show {n_ice} of {n_rows} individual row "
                    "medians."
                )
            else:
                text += (
                    f" Faint curves show all {n_ice} individual row medians."
                )
    else:
        text = (
            f"Partial dependence of {dep.feature} averaged across {n_rows} "
            "rows. Each curve is the average across rows of each row's "
            "predicted class probability, in classes_ order."
        )
        if ice:
            if n_ice < n_rows:
                text += (
                    f" Faint curves show {n_ice} of {n_rows} individual rows "
                    "per class."
                )
            else:
                text += (
                    f" Faint curves show all {n_ice} individual rows per class."
                )
    return text + _correlation_caption(dep)


def _filter_table(
    dep: _dependence.Dependence,
    selected_levels: tuple[float, ...],
    class_positions: list[int] | None,
) -> pd.DataFrame:
    """Filters :meth:`lazy.interp.Dependence.table` to plotted columns."""
    table = dep.table()
    if dep.task == "regression":
        want = {"median"}
        for lvl in dep.levels:
            if lvl in selected_levels:
                want.add(f"lower_{lvl}")
                want.add(f"upper_{lvl}")
        indices = [
            0,
            *(
                idx
                for idx, name in enumerate(table.columns)
                if idx >= 1 and name in want
            ),
        ]
    else:
        assert class_positions is not None
        indices = [0, *(1 + pos for pos in class_positions)]
    if indices == list(range(table.shape[1])):
        return table
    return table.iloc[:, indices].copy()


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
    """Plots a distributional partial-dependence summary with optional ICE.

    For regression, nested shaded bands are drawn widest to narrowest for the
    selected ``level`` values, showing the average across rows of each row's
    lower and upper central-interval endpoints, with the average of each row's
    predicted median as the central line. For classification, one curve is
    drawn per class in ``classes_`` order. Categorical features (including
    ``pd.Categorical``) are plotted at integer positions ``0..n_grid - 1`` with
    x-tick labels matching the exact order of ``dep.grid``.

    Args:
        dep: Output of :func:`lazy.interp.dependence`.
        ax: Existing matplotlib axes to draw into; when ``None``, a new
            column-width figure and axes are created.
        ice: If ``True``, draw faint per-row ICE curves behind the summary
            curves (row medians for regression; per-class probabilities for
            classification).
        level: Coverage level or sequence of coverage levels to shade for
            regression; ``None`` draws all levels in ``dep.levels``.
        max_ice: Maximum number of ICE curves drawn per series when
            ``ice=True`` (deterministic evenly spaced subset if exceeded).
        classes: Optional subset of class labels to plot for classification,
            rendered in ``classes_`` order.
        **kwargs: Additional keyword arguments forwarded to the summary
            ``ax.plot`` calls.

    Returns:
        Frozen :class:`DependencePlot` holding ``figure``, ``ax``, ``data``,
        and ``caption``.

    Raises:
        ValueError: If ``max_ice``, ``level``, or ``classes`` are invalid, or
            if ``level`` is passed for classification or ``classes`` for
            regression.
    """
    max_ice_int = _check_max_ice(max_ice)
    if dep.task == "regression" and classes is not None:
        raise ValueError("classes applies only to classification dependence")
    if dep.task == "classification" and level is not None:
        raise ValueError("level applies only to regression dependence")

    created = ax is None
    if ax is None:
        width, height = style.figsize("column")
        figure = plt.figure(figsize=(width, height), layout="constrained")
        target_ax = figure.add_subplot(1, 1, 1)
    else:
        target_ax = ax

    if dep.is_categorical:
        x = np.arange(dep.grid.size, dtype=np.float64)
        target_ax.set_xticks(x, [str(value) for value in dep.grid])
    else:
        x = np.asarray(dep.grid, dtype=np.float64)

    n_rows = int(dep.row_indices.size)
    ice_idx = _ice_indices(n_rows, max_ice_int) if ice else np.empty(0, np.intp)
    use_marker = dep.is_categorical or x.size == 1

    if dep.task == "regression":
        if (
            dep.median is None
            or dep.lower is None
            or dep.upper is None
            or dep.ice_median is None
        ):
            raise ValueError("regression Dependence is missing required arrays")
        selected_levels = _select_levels(dep, level)
        plot_kwargs = dict(kwargs)
        base_color = plot_kwargs.pop("color", _interp_style.CATEGORICAL[0])
        median_label = plot_kwargs.pop("label", "mean row median")
        linewidth = plot_kwargs.pop("linewidth", plot_kwargs.pop("lw", 1.8))
        zorder_line = plot_kwargs.pop("zorder", 3.0)
        if use_marker and "marker" not in plot_kwargs:
            plot_kwargs["marker"] = "o"

        if ice:
            for pos, row_pos in enumerate(ice_idx):
                target_ax.plot(
                    x,
                    dep.ice_median[:, row_pos],
                    color=_interp_style.INK_SECONDARY,
                    alpha=0.22,
                    linewidth=0.7,
                    zorder=0.5,
                    label=f"ICE (n={ice_idx.size})" if pos == 0 else None,
                )

        n_bands = len(selected_levels)
        for idx, lvl in enumerate(selected_levels):
            alpha = (
                0.24
                if n_bands == 1
                else 0.14 + 0.18 * (idx / max(n_bands - 1, 1))
            )
            lo = dep.lower[lvl]
            hi = dep.upper[lvl]
            band_label = f"{_format_level(lvl)} interval"
            if x.size == 1:
                target_ax.vlines(
                    x[0],
                    lo[0],
                    hi[0],
                    color=base_color,
                    alpha=min(1.0, alpha + 0.35),
                    linewidth=3.0 + 1.5 * (n_bands - 1 - idx),
                    label=band_label,
                    zorder=1.0 + 0.1 * idx,
                )
            else:
                target_ax.fill_between(
                    x,
                    lo,
                    hi,
                    color=base_color,
                    alpha=alpha,
                    linewidth=0.0,
                    label=band_label,
                    zorder=1.0 + 0.1 * idx,
                )

        target_ax.plot(
            x,
            dep.median,
            color=base_color,
            linewidth=linewidth,
            label=median_label,
            zorder=zorder_line,
            **plot_kwargs,
        )
        target_ax.set_xlabel(dep.feature, color=_interp_style.INK_SECONDARY)
        target_ax.set_ylabel(
            "predicted target", color=_interp_style.INK_SECONDARY
        )
        target_ax.legend(frameon=False, fontsize="small")
        data = _filter_table(dep, selected_levels, None)
        caption = _build_caption(
            dep, selected_levels, ice=ice, n_ice=int(ice_idx.size)
        )
    else:
        if (
            dep.classes is None
            or dep.probabilities is None
            or dep.ice_probabilities is None
        ):
            raise ValueError(
                "classification Dependence is missing required arrays"
            )
        class_positions = _select_class_positions(dep.classes, classes)
        plot_kwargs = dict(kwargs)
        linewidth = plot_kwargs.pop("linewidth", plot_kwargs.pop("lw", 1.6))
        zorder_line = plot_kwargs.pop("zorder", 2.0)
        if use_marker and "marker" not in plot_kwargs:
            plot_kwargs["marker"] = "o"
        override_color = plot_kwargs.pop("color", None)
        plot_kwargs.pop("label", None)

        for k, cls_pos in enumerate(class_positions):
            color = (
                override_color
                if override_color is not None
                else _interp_style.CATEGORICAL[
                    k % len(_interp_style.CATEGORICAL)
                ]
            )
            if ice:
                for row_pos in ice_idx:
                    target_ax.plot(
                        x,
                        dep.ice_probabilities[:, row_pos, cls_pos],
                        color=color,
                        alpha=0.18,
                        linewidth=0.6,
                        zorder=0.5,
                    )
            target_ax.plot(
                x,
                dep.probabilities[:, cls_pos],
                color=color,
                linewidth=linewidth,
                label=str(dep.classes[cls_pos]),
                zorder=zorder_line,
                **plot_kwargs,
            )

        target_ax.set_xlabel(dep.feature, color=_interp_style.INK_SECONDARY)
        target_ax.set_ylabel(
            "mean predicted probability", color=_interp_style.INK_SECONDARY
        )
        target_ax.set_ylim(-0.02, 1.02)
        target_ax.legend(frameon=False, fontsize="small")
        data = _filter_table(dep, (), class_positions)
        caption = _build_caption(dep, (), ice=ice, n_ice=int(ice_idx.size))

    _style_axes(target_ax)
    if created:
        target_ax.set_title(
            f"Dependence on {dep.feature}",
            color=_interp_style.INK,
            loc="left",
            fontweight="bold",
        )
    return DependencePlot(
        figure=target_ax.figure,
        ax=target_ax,
        data=data,
        caption=caption,
    )
