# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Composite diagnostic reports over the existing plotting functions.

:class:`DiagnosticDisplay` computes a full :class:`~lazy.metrics.Evaluation`
once from a fitted estimator or a retained distribution, then draws any subset
of the task's diagnostic panels by delegating to the public functions in
:mod:`lazy.plotting.diagnostics` and :mod:`lazy.plotting.classes` (plus
:class:`sklearn.metrics.ConfusionMatrixDisplay` for classifiers).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import matplotlib.axes as mpl_axes
import matplotlib.figure as mpl_figure
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import metrics as sk_metrics
from sklearn.utils import validation

from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics
from lazy.plotting import _guard  # noqa: F401 - checks matplotlib on import.
from lazy.plotting import classes as classes_plot
from lazy.plotting import diagnostics
from lazy.plotting import style

__all__ = [
    "CLASSIFICATION_PANELS",
    "ORDERED_CLASSIFICATION_PANELS",
    "REGRESSION_PANELS",
    "DiagnosticDisplay",
]

_Task = Literal["regression", "classification", "ordered_classification"]

REGRESSION_PANELS: tuple[str, ...] = (
    "actual_vs_predicted",
    "residuals",
    "pit",
    "pit_qq",
    "coverage",
    "width_vs_error",
    "laws",
    "stacked",
    "slices",
)
"""Valid panel names for regression diagnostic displays."""

CLASSIFICATION_PANELS: tuple[str, ...] = (
    "confusion",
    "reliability",
    "class_probabilities",
    "slices",
)
"""Valid panel names for nominal classification diagnostic displays."""

ORDERED_CLASSIFICATION_PANELS: tuple[str, ...] = (
    "confusion",
    "reliability",
    "class_probabilities",
    "pit",
    "coverage",
    "slices",
)
"""Valid panel names for ordered classification diagnostic displays."""

_PANELS_BY_TASK: dict[_Task, tuple[str, ...]] = {
    "regression": REGRESSION_PANELS,
    "classification": CLASSIFICATION_PANELS,
    "ordered_classification": ORDERED_CLASSIFICATION_PANELS,
}

_SLICE_SCORE: dict[_Task, tuple[str, str]] = {
    "regression": ("crps", "mean CRPS"),
    "classification": ("brier", "mean Brier score"),
    "ordered_classification": ("rps", "mean RPS"),
}

_CONTINUOUS_TYPES = (
    distributions.HistogramDistribution,
    distributions.QuantileDistribution,
    distributions.MixtureDistribution,
)


def _grid_shape(n_panels: int) -> tuple[int, int]:
    """Selects a compact ``(nrows, ncols)`` grid for ``n_panels`` panels."""
    if n_panels <= 3:
        return 1, n_panels
    if n_panels == 4:
        return 2, 2
    if n_panels <= 6:
        return 2, 3
    return int(np.ceil(n_panels / 3)), 3


def _validate_axes(
    axes: mpl_axes.Axes | Sequence[mpl_axes.Axes] | npt.NDArray[np.object_],
    n_panels: int,
) -> tuple[mpl_figure.Figure, list[mpl_axes.Axes]]:
    """Validates ``axes`` holds ``n_panels`` distinct Axes on one Figure."""
    supplied = np.asarray(axes, dtype=object).ravel()
    if supplied.size != n_panels:
        raise ValueError(
            f"axes must contain {n_panels} matplotlib Axes, got {supplied.size}"
        )
    if not all(isinstance(ax, mpl_axes.Axes) for ax in supplied):
        raise ValueError(
            f"axes must contain {n_panels} matplotlib Axes, got "
            f"{supplied.size} with a non-Axes element"
        )
    if len({id(ax) for ax in supplied}) != n_panels:
        raise ValueError(
            f"axes must contain {n_panels} distinct matplotlib Axes"
        )
    figs = {diagnostics._root_figure(ax) for ax in supplied}  # noqa: SLF001 - shared helper.
    if len(figs) != 1 or None in figs:
        raise ValueError(f"all {n_panels} axes must belong to the same Figure")
    fig = figs.pop()
    assert fig is not None
    return fig, list(supplied)


def _label_first_line(ax: mpl_axes.Axes, index: int, text: str) -> None:
    """Assigns a legend label to ``ax.lines[index]`` when present."""
    if len(ax.lines) > index:
        ax.lines[index].set_label(text)


def _class_codes(
    values: Any, classes: npt.NDArray[Any]
) -> npt.NDArray[np.intp]:
    """Maps ``values`` to column indices in ``classes`` (``-1`` if unseen)."""
    return (
        pd.Index(classes, dtype=object)
        .get_indexer(pd.Index(values, dtype=object))
        .astype(np.intp)
    )


def _final_estimator(estimator: Any) -> Any:
    """Walks nested ``steps`` pipelines to return the final estimator."""
    current = estimator
    while hasattr(current, "steps"):
        current = current.steps[-1][1]
    return current


class DiagnosticDisplay:
    """Diagnostic evaluation and multi-panel report for one forecast.

    Computes :attr:`evaluation_` once (with ``rows=True``) from a fitted
    estimator via :meth:`from_estimator` or from a retained distribution via
    :meth:`from_predictions`, then renders any subset of task-appropriate
    panels via :meth:`plot` without modifying the forecast.

    Attributes:
        task: One of ``"regression"``, ``"classification"``, or
            ``"ordered_classification"``.
        classes_: Copy of the class labels in column order for classifiers, or
            ``None`` for regression.
        evaluation_: :class:`~lazy.metrics.Evaluation` containing ``summary``
            and per-object ``rows``.
        figure_: The :class:`matplotlib.figure.Figure` from the last
            :meth:`plot` call, or ``None`` before plotting.
        axes_: Mapping of panel name to :class:`matplotlib.axes.Axes` from the
            last :meth:`plot` call, or ``None`` before plotting.
    """

    def __init__(
        self,
        *,
        task: Literal["regression", "classification", "ordered_classification"],
        y_pred: distributions.Distribution
        | distributions.CategoricalDistribution,
        classes: npt.NDArray[Any] | None,
        evaluation: metrics.Evaluation,
        grid: grid_lib.Grid | None,
        checked_levels: tuple[tuple[float, str], ...],
        scale: metrics.Scale,
        unseen: metrics.Unseen,
        plot_seed: int,
        groups: pd.Series | None,
        label: str | None,
    ) -> None:
        """Initializes a display; prefer the ``from_*`` constructors."""
        self.task: Literal[
            "regression", "classification", "ordered_classification"
        ] = task
        self.classes_: npt.NDArray[Any] | None = classes
        self.evaluation_: metrics.Evaluation = evaluation
        self.figure_: mpl_figure.Figure | None = None
        self.axes_: dict[str, mpl_axes.Axes] | None = None
        self._y_pred = y_pred
        self._grid = grid
        self._checked_levels = checked_levels
        self._scale: metrics.Scale = scale
        self._unseen: metrics.Unseen = unseen
        self._plot_seed = plot_seed
        self._groups = groups
        self._label = label
        self._display_grid: grid_lib.Grid | None = None
        self._display_pdfs: npt.NDArray[np.float64] | None = None

    @classmethod
    def from_predictions(
        cls,
        y_true: npt.ArrayLike,
        y_pred: distributions.Distribution
        | distributions.CategoricalDistribution,
        *,
        grid: grid_lib.GridLike = None,
        levels: Sequence[float] = metrics.DEFAULT_LEVELS,
        point: str | None = None,
        scale: metrics.Scale = "none",
        unseen: metrics.Unseen = "raise",
        random_state: int | np.random.Generator | None = 0,
        groups: npt.ArrayLike
        | pd.Series
        | pd.Categorical
        | pd.Index
        | None = None,
        label: str | None = None,
    ) -> DiagnosticDisplay:
        """Builds a display from true targets and a retained distribution.

        Args:
            y_true: True target values or class labels, shape (n_objects,).
            y_pred: Retained continuous or categorical distribution from
                :mod:`lazy.distributions`. Never mutated.
            grid: Optional regression evaluation and display grid (coerced with
                :func:`lazy.grid.as_grid`). Rejected for classifiers.
            levels: Distinct coverage levels in ``(0, 1)`` for intervals or
                credible sets.
            point: Optional regression point estimator name (defaults to
                ``"median"``).
            scale: Residual scaling for regression (``"none"`` or ``"1+y"``).
            unseen: How classifiers handle labels outside ``classes`` (see
                :data:`lazy.metrics.UNSEEN`).
            random_state: Seed or NumPy Generator controlling randomized PIT
                and the random row chosen by ``laws`` or
                ``class_probabilities``.
            groups: Optional per-object group labels enabling the ``"slices"``
                panel.
            label: Optional model label for legends and report title.

        Returns:
            A :class:`DiagnosticDisplay` ready for :meth:`plot`.

        Raises:
            TypeError: If ``y_pred`` is not a supported distribution.
            ValueError: If options are invalid for the task or ``groups``
                length disagrees with ``y_pred``.
        """
        checked_grid: grid_lib.Grid | None = None
        classes: npt.NDArray[Any] | None = None
        if isinstance(y_pred, distributions.CategoricalDistribution):
            task: _Task = (
                "ordered_classification" if y_pred.ordered else "classification"
            )
            if grid is not None:
                raise ValueError(
                    "grid applies to regression, not classification"
                )
            classes = y_pred.classes.copy()
        elif isinstance(y_pred, _CONTINUOUS_TYPES):
            task = "regression"
            if grid is not None:
                checked_grid = grid_lib.as_grid(grid)
        else:
            raise TypeError(
                "y_pred must be a lazy.distributions continuous or "
                f"CategoricalDistribution, got {type(y_pred).__name__}"
            )

        checked_groups: pd.Series | None = None
        if groups is not None:
            checked_groups = pd.Series(groups).reset_index(drop=True)
            if len(checked_groups) != len(y_pred):
                raise ValueError(
                    f"groups has {len(checked_groups)} entries but y_pred has "
                    f"{len(y_pred)} rows"
                )

        if isinstance(random_state, (int, np.integer)) and not isinstance(
            random_state, bool
        ):
            plot_seed = int(random_state)
            eval_rng: int | np.random.Generator = plot_seed
        else:
            rng = np.random.default_rng(random_state)
            plot_seed = int(rng.integers(0, 2**31 - 1))
            eval_rng = rng

        checked_levels = metrics._check_levels(levels)  # noqa: SLF001 - same package.
        evaluation = metrics.evaluate(
            y_true,
            y_pred,
            point=point,
            y_grid=checked_grid,
            scale=scale,
            levels=[lv for lv, _ in checked_levels],
            unseen=unseen,
            random_state=eval_rng,
            rows=True,
            label=label,
        )
        return cls(
            task=task,
            y_pred=y_pred,
            classes=classes,
            evaluation=evaluation,
            grid=checked_grid,
            checked_levels=checked_levels,
            scale=scale,
            unseen=unseen,
            plot_seed=plot_seed,
            groups=checked_groups,
            label=label,
        )

    @classmethod
    def from_estimator(
        cls,
        estimator: Any,
        X: Any,  # noqa: GS030 - scikit-learn's X, y.
        y: npt.ArrayLike,
        *,
        grid: grid_lib.GridLike = None,
        levels: Sequence[float] = metrics.DEFAULT_LEVELS,
        point: str | None = None,
        scale: metrics.Scale = "none",
        unseen: metrics.Unseen = "raise",
        random_state: int | np.random.Generator | None = 0,
        groups: npt.ArrayLike
        | pd.Series
        | pd.Categorical
        | pd.Index
        | None = None,
        label: str | None = None,
    ) -> DiagnosticDisplay:
        """Builds a display by calling ``predict_distribution`` once.

        Args:
            estimator: Fitted lazy estimator or pipeline exposing
                ``predict_distribution``.
            X: Features for evaluation, n_objects rows.
            y: True target values or class labels, shape (n_objects,).
            grid: Optional regression evaluation and display grid; ``"native"``
                resolves the estimator's native grid. Rejected for classifiers.
            levels: Distinct coverage levels in ``(0, 1)`` for intervals or
                credible sets.
            point: Optional regression point estimator name (defaults to
                ``"median"``).
            scale: Residual scaling for regression (``"none"`` or ``"1+y"``).
            unseen: How classifiers handle labels outside ``classes_`` (see
                :data:`lazy.metrics.UNSEEN`).
            random_state: Seed or NumPy Generator controlling randomized PIT
                and random row selection.
            groups: Optional per-object group labels enabling the ``"slices"``
                panel.
            label: Optional model label; defaults to ``estimator.name_`` (or
                the final step's ``name_`` for a pipeline) when present.

        Returns:
            A :class:`DiagnosticDisplay` ready for :meth:`plot`.

        Raises:
            sklearn.exceptions.NotFittedError: If ``estimator`` is not fitted.
            TypeError: If ``predict_distribution`` returns an unsupported type.
            ValueError: If options are invalid for the task or ``groups``
                length disagrees with the forecast.
        """
        validation.check_is_fitted(estimator)
        final = _final_estimator(estimator)
        if getattr(final, "_classifies", lambda: False)():
            if grid is not None:
                raise ValueError(
                    "grid applies to regression, not classification"
                )
            resolved_grid: grid_lib.GridLike = None
        elif isinstance(grid, str) and grid == grid_lib.NATIVE:
            resolved_grid = final._resolve_grid(grid_lib.NATIVE)  # noqa: SLF001 - same package.
        else:
            resolved_grid = grid
        resolved_label = (
            getattr(estimator, "name_", getattr(final, "name_", None))
            if label is None
            else label
        )
        y_pred = estimator.predict_distribution(X)
        display = cls.from_predictions(
            y,
            y_pred,
            grid=resolved_grid,
            levels=levels,
            point=point,
            scale=scale,
            unseen=unseen,
            random_state=random_state,
            groups=groups,
            label=resolved_label,
        )
        if isinstance(X, (pd.DataFrame, pd.Series)):
            display.evaluation_.rows.index = X.index.copy()
        return display

    def _pdf_grid_and_values(
        self,
    ) -> tuple[grid_lib.Grid, npt.NDArray[np.float64]]:
        """Lazily computes and caches PDFs for ``laws`` and ``stacked``."""
        if self._display_grid is not None and self._display_pdfs is not None:
            return self._display_grid, self._display_pdfs
        assert isinstance(self._y_pred, _CONTINUOUS_TYPES)
        if self._grid is not None:
            display_grid = self._grid
        elif (
            isinstance(self._y_pred, distributions.HistogramDistribution)
            and self._y_pred.bins.size >= 3
            and bool(np.all(np.diff(self._y_pred.bins) > 0))
        ):
            display_grid = grid_lib.Grid.from_edges(
                self._y_pred.bins, normalization="histogram"
            )
        else:
            y_vals = self.evaluation_.rows["y_true"].to_numpy(dtype=np.float64)
            q_lo = self._y_pred.ppf([0.001])[:, 0]
            q_hi = self._y_pred.ppf([0.999])[:, 0]
            finite = np.concatenate(
                [
                    y_vals[np.isfinite(y_vals)],
                    q_lo[np.isfinite(q_lo)],
                    q_hi[np.isfinite(q_hi)],
                ]
            )
            lo = float(finite.min())
            hi = float(finite.max())
            if hi > lo:
                pad = 0.05 * (hi - lo)
                lo -= pad
                hi += pad
            else:
                lo -= 0.5
                hi += 0.5
            display_grid = grid_lib.Grid.linear(
                lo, hi, 200, normalization="histogram"
            )
        self._display_grid = display_grid
        self._display_pdfs = self._y_pred.on_grid(display_grid)
        return self._display_grid, self._display_pdfs

    def _resolve_panels(self, panels: str | Sequence[str] | None) -> list[str]:
        """Validates and resolves the requested panel list."""
        valid = _PANELS_BY_TASK[self.task]
        if panels is None:
            return [
                name
                for name in valid
                if (name != "slices" or self._groups is not None)
                and (name != "width_vs_error" or bool(self._checked_levels))
            ]
        names = [panels] if isinstance(panels, str) else list(panels)
        if not names:
            raise ValueError("panels must be non-empty")
        seen: set[str] = set()
        chosen: list[str] = []
        for name in names:
            if name not in valid:
                raise ValueError(
                    f"unknown panel {name!r} for task {self.task!r}; "
                    f"valid panels are {valid}"
                )
            if name in seen:
                raise ValueError(f"panels contains duplicate entry {name!r}")
            if name == "slices" and self._groups is None:
                raise ValueError(
                    "panel 'slices' requires groups to be provided"
                )
            if name == "width_vs_error" and not self._checked_levels:
                raise ValueError(
                    "panel 'width_vs_error' requires at least one level in "
                    "levels"
                )
            seen.add(name)
            chosen.append(name)
        return chosen

    def _draw_panel(self, name: str, ax: mpl_axes.Axes) -> None:
        """Draws one named panel into ``ax`` using public plot functions."""
        rows = self.evaluation_.rows
        if name == "actual_vs_predicted":
            diagnostics.plot_actual_vs_predicted(
                rows["y_true"].to_numpy(),
                rows["y_pred"].to_numpy(),
                ax=ax,
                outlier_lines=self._scale == "1+y",
            )
            _label_first_line(ax, 0, "1:1")
            if self._scale == "1+y":
                _label_first_line(ax, 1, "±0.06(1+y)")
            ax.legend(loc="upper left", fontsize="x-small")
            ax.set_title("Actual vs predicted")
        elif name == "residuals":
            diagnostics.plot_residuals(
                rows["y_true"].to_numpy(),
                rows["y_pred"].to_numpy(),
                ax=ax,
                scale=self._scale,
            )
            _label_first_line(ax, 0, "zero")
            _label_first_line(ax, 1, "median")
            if ax.collections:
                ax.collections[0].set_label("16th-84th pct")
            ax.legend(loc="best", fontsize="x-small")
            ax.set_title("Residuals")
        elif name == "pit":
            diagnostics.plot_pit(
                rows["pit"].to_numpy(), ax=ax, label=self._label or "PIT"
            )
            _label_first_line(ax, 0, "uniform")
            ax.legend(loc="best", fontsize="x-small")
            ax.set_title("PIT histogram")
        elif name == "pit_qq":
            diagnostics.plot_pit_qq(
                rows["pit"].to_numpy(), ax=ax, label=self._label or "PIT"
            )
            _label_first_line(ax, 1, "ideal")
            ax.legend(loc="upper left", fontsize="x-small")
            ax.set_title("PIT Q-Q")
        elif name == "coverage":
            diagnostics.plot_coverage(
                rows["pit"].to_numpy(), ax=ax, label=self._label or "empirical"
            )
            _label_first_line(ax, 1, "ideal")
            ax.legend(loc="upper left", fontsize="x-small")
            ax.set_title("Coverage")
        elif name == "width_vs_error":
            _, tag = self._checked_levels[0]
            diagnostics.plot_width_vs_error(
                rows[f"width_{tag}"].to_numpy(),
                rows["abs_error"].to_numpy(),
                ax=ax,
                label="median |error|",
            )
            if ax.collections:
                ax.collections[0].set_label("16th-84th pct")
            if ax.lines or ax.collections:
                ax.legend(loc="best", fontsize="x-small")
            ax.set_title("Width vs error")
        elif name == "laws":
            display_grid, display_pdfs = self._pdf_grid_and_values()
            diagnostics.plot_pdfs(
                display_grid,
                display_pdfs,
                y_true=rows["y_true"].to_numpy(),
                n_objects=1,
                random_state=self._plot_seed,
                axes=ax,
            )
            ax.set_ylabel("density")
            if ax.patches:
                ax.patches[0].set_label("PDF")
                if ax.lines:
                    ax.lines[-1].set_label("truth")
            elif ax.lines:
                ax.lines[0].set_label("PDF")
                if len(ax.lines) >= 2:
                    ax.lines[-1].set_label("truth")
            ax.legend(loc="best", fontsize="x-small")
            ax.set_title("Individual PDF")
        elif name == "stacked":
            display_grid, display_pdfs = self._pdf_grid_and_values()
            diagnostics.plot_stacked_pdfs(
                display_grid,
                display_pdfs,
                y_true=rows["y_true"].to_numpy(),
                ax=ax,
            )
            ax.legend(loc="best", fontsize="x-small")
            ax.set_title("Stacked PDFs")
        elif name == "slices":
            assert self._groups is not None
            col_name, ylabel = _SLICE_SCORE[self.task]
            diagnostics.plot_slices(
                rows[col_name].to_numpy(), self._groups, ax=ax
            )
            ax.set_ylabel(ylabel)
            ax.set_title("Score by group")
        elif name == "confusion":
            assert self.classes_ is not None
            true_codes = _class_codes(rows["y_true"], self.classes_)
            pred_codes = _class_codes(rows["y_pred"], self.classes_)
            cm = sk_metrics.confusion_matrix(
                true_codes,
                pred_codes,
                labels=np.arange(len(self.classes_), dtype=np.intp),
            )
            display_labels = [
                classes_plot._format_class_label(c)  # noqa: SLF001 - shared helper.
                for c in self.classes_
            ]
            sk_metrics.ConfusionMatrixDisplay(
                confusion_matrix=cm, display_labels=display_labels
            ).plot(ax=ax, colorbar=False)
            ax.set_title("Confusion matrix")
        elif name == "reliability":
            assert isinstance(
                self._y_pred, distributions.CategoricalDistribution
            )
            assert self.classes_ is not None
            rel = metrics.reliability(
                rows["y_true"].to_numpy(),
                self._y_pred.probabilities,
                self.classes_,
                unseen=self._unseen,
            )
            classes_plot.plot_reliability(
                rel, ax=ax, label=self._label or "model"
            )
            _label_first_line(ax, 0, "ideal")
            ax.legend(loc="lower right", fontsize="x-small")
            ax.set_title("Reliability")
        elif name == "class_probabilities":
            assert isinstance(
                self._y_pred, distributions.CategoricalDistribution
            )
            assert self.classes_ is not None
            row = int(
                diagnostics._rows_to_draw(  # noqa: SLF001 - shared helper.
                    len(self._y_pred), None, 1, self._plot_seed
                )[0]
            )
            truth_val = rows["y_true"].iloc[row]
            row_truth: Any = (
                np.array([truth_val], dtype=object)
                if int(_class_codes([truth_val], self.classes_)[0]) >= 0
                else None
            )
            classes_plot.plot_class_probabilities(
                self._y_pred.probabilities[row : row + 1],
                self.classes_,
                ordered=self.task == "ordered_classification",
                y_true=row_truth,
                indices=[0],
                axes=ax,
            )
            ax.set_title("Class probabilities")

    def plot(
        self,
        panels: str | Sequence[str] | None = None,
        *,
        axes: mpl_axes.Axes
        | Sequence[mpl_axes.Axes]
        | npt.NDArray[np.object_]
        | None = None,
    ) -> DiagnosticDisplay:
        """Draws requested panels and stores ``figure_`` and ``axes_``.

        Args:
            panels: One panel name, a sequence of panel names, or ``None`` for
                the task's full report (including ``"slices"`` only when
                ``groups`` was supplied, and ``"width_vs_error"`` only when
                ``levels`` is non-empty).
            axes: Optional Matplotlib axes matching ``len(chosen)`` exactly
                (a single ``Axes`` when drawing one panel, or distinct axes
                sharing one root figure). Leaves caller layout and title
                untouched when supplied.

        Returns:
            ``self``, with ``figure_`` and ``axes_`` updated.

        Raises:
            ValueError: If ``panels`` or ``axes`` are invalid.
        """
        chosen = self._resolve_panels(panels)
        n_panels = len(chosen)
        if axes is None:
            nrows, ncols = _grid_shape(n_panels)
            fig, grid_axes = plt.subplots(
                nrows,
                ncols,
                figsize=style.figsize(
                    width="text", aspect=max(0.42, 0.34 * nrows)
                ),
                squeeze=False,
                layout="constrained",
            )
            all_axes = list(grid_axes.ravel())
            flat_axes = all_axes[:n_panels]
            for extra_ax in all_axes[n_panels:]:
                extra_ax.set_visible(False)
            if self._label and n_panels > 1:
                fig.suptitle(self._label)
        else:
            fig, flat_axes = _validate_axes(axes, n_panels)

        for name, ax in zip(chosen, flat_axes, strict=True):
            self._draw_panel(name, ax)
        self.figure_ = fig
        self.axes_ = dict(zip(chosen, flat_axes, strict=True))
        return self
