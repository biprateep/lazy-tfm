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

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import matplotlib.axes as mpl_axes
import matplotlib.figure as mpl_figure
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import base as sk_base
from sklearn import metrics as sk_metrics
from sklearn.utils import validation

from lazy import _inputs
from lazy import _warnings
from lazy import calibration
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics
from lazy.models import _ensemble
from lazy.models import ensemble as ensemble_mod
from lazy.plotting import _guard  # noqa: F401 - checks matplotlib on import.
from lazy.plotting import classes as classes_plot
from lazy.plotting import diagnostics

__all__ = ["DiagnosticDisplay"]

_Task = Literal["regression", "classification", "ordered_classification"]

_REGRESSION_PANELS: tuple[str, ...] = (
    "actual_vs_predicted",
    "residuals",
    "pit",
    "pit_qq",
    "coverage",
    "width_vs_error",
    "laws",
    "stacked",
    "slices",
    "disagreement",
)

_CLASSIFICATION_PANELS: tuple[str, ...] = (
    "confusion",
    "reliability",
    "class_probabilities",
    "slices",
)

_ORDERED_CLASSIFICATION_PANELS: tuple[str, ...] = (
    "confusion",
    "reliability",
    "class_probabilities",
    "pit",
    "coverage",
    "slices",
)

_PANELS_BY_TASK: dict[_Task, tuple[str, ...]] = {
    "regression": _REGRESSION_PANELS,
    "classification": _CLASSIFICATION_PANELS,
    "ordered_classification": _ORDERED_CLASSIFICATION_PANELS,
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

_STACK_CHUNK_ROWS = 4096
_AUTO_GRID_BINS = 200
_STACK_SAMPLE_LEVELS = np.linspace(0.005, 0.995, 21)
_MAX_DISAGREEMENT_ROWS = 10
_DEFAULT_DISAGREEMENT_LEVEL = 0.68


def _grid_shape(n_panels: int) -> tuple[int, int]:
    """Selects a compact ``(nrows, ncols)`` grid for ``n_panels`` panels."""
    if n_panels <= 3:
        return 1, n_panels
    if n_panels == 4:
        return 2, 2
    if n_panels <= 6:
        return 2, 3
    return int(np.ceil(n_panels / 3)), 3


def _label_new(
    artists: Sequence[Any], before: int, offset: int, text: str
) -> None:
    """Labels ``artists[before + offset]`` when that artist was just added."""
    idx = before + offset
    if len(artists) > idx:
        artists[idx].set_label(text)


def _extend_edges_to_values(
    edges: npt.NDArray[np.float64], values: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Pads ``edges`` outward if ``values`` fall outside its bounds."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return edges
    edge_lo = float(edges[0])
    edge_hi = float(edges[-1])
    val_lo = float(finite.min())
    val_hi = float(finite.max())
    if val_lo >= edge_lo and val_hi <= edge_hi:
        return edges
    total_span = max(edge_hi, val_hi) - min(edge_lo, val_lo)
    margin = 0.05 * total_span if total_span > 0.0 else 0.5
    parts: list[npt.NDArray[np.float64]] = []
    if val_lo < edge_lo:
        parts.append(np.array([val_lo - margin], dtype=np.float64))
    parts.append(np.asarray(edges, dtype=np.float64))
    if val_hi > edge_hi:
        parts.append(np.array([val_hi + margin], dtype=np.float64))
    return np.concatenate(parts)


def _transform_for_final(estimator: Any, X: Any) -> Any:  # noqa: GS030 - scikit-learn's X.
    """Transforms ``X`` through any wrapping pipelines up to the final step."""
    current = estimator
    Xt = X
    while hasattr(current, "steps"):
        if hasattr(current, "_features"):
            Xt = current._features(Xt)  # noqa: SLF001 - preserves LazyPipeline column alignment.
        else:
            for _, step in current.steps[:-1]:
                if step is not None and step != "passthrough":
                    Xt = step.transform(Xt)
        current = current.steps[-1][1]
    return Xt


def _shorten_member_labels(
    names: Sequence[str], max_len: int = 16
) -> list[str]:
    """Shorten long member names from the middle while keeping them distinct."""
    ellipsis = "..."
    avail = max_len - len(ellipsis)
    head = avail // 2
    tail = avail - head
    labels = [
        name
        if len(name) <= max_len
        else f"{name[:head]}{ellipsis}{name[-tail:]}"
        for name in names
    ]
    for _ in range(len(names) + 4):
        by_label: dict[str, list[int]] = {}
        for idx, lbl in enumerate(labels):
            by_label.setdefault(lbl, []).append(idx)
        collisions = [idxs for idxs in by_label.values() if len(idxs) > 1]
        if not collisions:
            break
        for idxs in collisions:
            group = [names[i] for i in idxs]
            min_len = min(len(g) for g in group)
            p = 0
            while p < min_len and len({g[p] for g in group}) == 1:
                p += 1
            s = 0
            while (
                s < min_len - p and len({g[len(g) - 1 - s] for g in group}) == 1
            ):
                s += 1
            for i in idxs:
                name = names[i]
                if len(name) <= max_len:
                    continue
                mid_end = len(name) - s
                mid_len = mid_end - p
                left_ell = ellipsis if p > 0 else ""
                right_ell = ellipsis if s > 0 else ""
                rem = max_len - len(left_ell) - len(right_ell) - mid_len
                if rem >= 0:
                    h = min(p, rem // 2)
                    t = min(s, rem - h)
                    h = min(p, rem - t)
                    left = name[:h] + (ellipsis if p > h else "")
                    right = (ellipsis if s > t else "") + (
                        name[-t:] if t > 0 else ""
                    )
                    labels[i] = f"{left}{name[p:mid_end]}{right}"
                else:
                    lead = ellipsis if p > 0 else ""
                    budget = max_len - len(lead)
                    if p + budget < len(name):
                        budget -= len(ellipsis)
                        trail = ellipsis
                    else:
                        trail = ""
                    labels[i] = f"{lead}{name[p : p + budget]}{trail}"
    seen: set[str] = set()
    guarded: list[str] = []
    for lbl in labels:
        # Prefix leading underscores so Matplotlib does not hide the entry.
        item = f" {lbl}" if lbl.startswith("_") else lbl
        if item in seen:
            k = 2
            while f"{item}~{k}" in seen:
                k += 1
            item = f"{item}~{k}"
        seen.add(item)
        guarded.append(item)
    return guarded


def _slice_rows(X: Any, start: int, stop: int) -> Any:  # noqa: GS030 - scikit-learn's X.
    """Slices rows ``[start:stop]`` from a DataFrame, Series, or array."""
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return X.iloc[start:stop]
    return X[start:stop]


def _predict_and_pool_members(
    final: ensemble_mod.LazyEnsembleModel,
    Xt: Any,  # noqa: GS030 - scikit-learn's X.
    n_rows: int,
    disagreement_level: float,
) -> tuple[
    distributions.Distribution,
    tuple[
        tuple[str, ...],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ],
]:
    """Runs ``predict_members`` per chunk, pooling and releasing each chunk."""
    constant = getattr(final, "constant_target_", None)
    size = int(final.chunk_size) or n_rows
    pooled_chunks: list[distributions.Distribution] = []
    med_chunks: list[npt.NDArray[np.float64]] = []
    lo_chunks: list[npt.NDArray[np.float64]] = []
    hi_chunks: list[npt.NDArray[np.float64]] = []
    member_names: tuple[str, ...] | None = None
    for start in range(0, n_rows, size):
        stop = min(start + size, n_rows)
        chunk_len = stop - start
        chunk_X = (
            Xt
            if (start == 0 and stop == n_rows)
            else _slice_rows(Xt, start, stop)
        )
        chunk_members = final.predict_members(chunk_X)
        c_names, c_med, c_lo, c_hi, _ = _extract_member_summaries(
            chunk_members, chunk_len, disagreement_level
        )
        if constant is not None:
            pooled_chunks.append(_ensemble.point_masses(constant, chunk_len))
        else:
            cont_parts: list[distributions.Distribution] = [
                d
                for d in chunk_members.values()
                if isinstance(d, _CONTINUOUS_TYPES)
            ]
            pooled_chunks.append(
                ensemble_mod._pool(  # noqa: SLF001 - same package.
                    cont_parts,
                    final.weights_,
                    final.pooling_,
                    final.native_grid_,
                )
            )
        if member_names is None:
            member_names = c_names
        elif c_names != member_names:
            raise ValueError(
                f"chunk member names {c_names} disagree with {member_names}"
            )
        med_chunks.append(c_med)
        lo_chunks.append(c_lo)
        hi_chunks.append(c_hi)
        del chunk_members
    assert member_names is not None
    y_pred = (
        pooled_chunks[0]
        if len(pooled_chunks) == 1
        else distributions.concatenate(pooled_chunks)
    )
    med_arr = (
        med_chunks[0]
        if len(med_chunks) == 1
        else np.concatenate(med_chunks, axis=1)
    )
    lo_arr = (
        lo_chunks[0]
        if len(lo_chunks) == 1
        else np.concatenate(lo_chunks, axis=1)
    )
    hi_arr = (
        hi_chunks[0]
        if len(hi_chunks) == 1
        else np.concatenate(hi_chunks, axis=1)
    )
    spread = np.std(med_arr, axis=0, ddof=0)
    return y_pred, (member_names, med_arr, lo_arr, hi_arr, spread)


def _extract_member_summaries(
    members: Mapping[str, Any], n_rows: int, level: float
) -> tuple[
    tuple[str, ...],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Extracts per-member medians, central intervals, and median spread."""
    if not isinstance(members, Mapping) or not members:
        raise ValueError(
            "members must be a non-empty mapping of member names to "
            "continuous distributions"
        )
    alpha = 0.5 * (1.0 - level)
    levels = np.array([alpha, 0.5, 1.0 - alpha], dtype=np.float64)
    names: list[str] = []
    lows: list[npt.NDArray[np.float64]] = []
    medians: list[npt.NDArray[np.float64]] = []
    highs: list[npt.NDArray[np.float64]] = []
    for name, dist in members.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"member names must be non-empty strings, got {name!r}"
            )
        if not isinstance(dist, _CONTINUOUS_TYPES):
            raise TypeError(
                f"member {name!r} must be a continuous distribution, "
                f"got {type(dist).__name__}"
            )
        if len(dist) != n_rows:
            raise ValueError(
                f"member {name!r} has {len(dist)} rows but y_pred has "
                f"{n_rows} rows"
            )
        qs = np.asarray(dist.ppf(levels), dtype=np.float64)
        names.append(name)
        lows.append(qs[:, 0])
        medians.append(qs[:, 1])
        highs.append(qs[:, 2])
    med_arr = np.stack(medians, axis=0)
    lo_arr = np.stack(lows, axis=0)
    hi_arr = np.stack(highs, axis=0)
    spread = np.std(med_arr, axis=0, ddof=0)
    return tuple(names), med_arr, lo_arr, hi_arr, spread


class DiagnosticDisplay:
    """Diagnostic evaluation and multi-panel report for one forecast.

    Computes :attr:`evaluation_` once (with ``rows=True``) from a fitted
    estimator via :meth:`from_estimator` or from a retained distribution via
    :meth:`from_predictions`. Unlike scikit-learn's single-panel displays,
    drawing is deferred until :meth:`plot` is called so callers can render any
    panel subset from one evaluation without modifying the forecast.

    For regression, ``"width_vs_error"`` plots unscaled ``|y_pred - y_true|``
    in units of ``y`` (regardless of ``scale``) against the interval width for
    the first entry of ``levels``. When no explicit ``grid`` is supplied,
    ``"laws"`` builds a 200-bin histogram grid around the drawn row (extended
    to keep its true value visible) and ``"stacked"`` uses a 200-bin histogram
    grid over the central 99% of sampled predictive quantiles across all rows
    (extended to the central 99% of finite ``y_true``), leaving out the outer
    0.5% of each tail so one wide forecast cannot flatten the density. A
    ``HistogramDistribution`` with strictly increasing edges uses its own edges
    extended to cover ``y_true``. The single-row panels (``"laws"`` and
    ``"class_probabilities"``) select one row reproducibly from
    ``random_state`` and print that row's position in their titles. For a
    regression :class:`~lazy.models.ensemble.LazyEnsembleModel` (or when
    ``members`` is passed to :meth:`from_predictions`), :meth:`from_estimator`
    calls :meth:`~lazy.models.ensemble.LazyEnsembleModel.predict_members` one
    ``chunk_size`` chunk at a time, pooling and summarizing each chunk before
    releasing member distributions, and enables the ``"disagreement"`` panel
    showing each member's centered median and central interval (at the first
    entry of ``levels``, or 68% when ``levels`` is empty) over the
    ``±std(medians)`` spread envelope across all rows.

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
        true_codes: npt.NDArray[Any] | None,
        pred_codes: npt.NDArray[Any] | None,
        evaluation: metrics.Evaluation,
        grid: grid_lib.Grid | None,
        checked_levels: tuple[tuple[float, str], ...],
        scale: metrics.Scale,
        plot_seed: int,
        groups: pd.Series | None,
        label: str | None,
        member_names: tuple[str, ...] | None = None,
        member_medians: npt.NDArray[Any] | None = None,
        member_lows: npt.NDArray[Any] | None = None,
        member_highs: npt.NDArray[Any] | None = None,
        member_spread: npt.NDArray[Any] | None = None,
        disagreement_level: float = _DEFAULT_DISAGREEMENT_LEVEL,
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
        self._true_codes = true_codes
        self._pred_codes = pred_codes
        self._grid = grid
        self._checked_levels = checked_levels
        self._scale: metrics.Scale = scale
        self._plot_seed = plot_seed
        self._groups = groups
        self._label = label
        self._member_names = member_names
        self._member_medians = member_medians
        self._member_lows = member_lows
        self._member_highs = member_highs
        self._member_spread = member_spread
        self._disagreement_level = disagreement_level
        self._laws_row: int | None = None
        self._laws_grid: grid_lib.Grid | None = None
        self._laws_pdf: npt.NDArray[np.float64] | None = None
        self._stacked_grid: grid_lib.Grid | None = None
        self._stacked_mean: npt.NDArray[np.float64] | None = None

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
        members: Mapping[str, distributions.Distribution] | None = None,
    ) -> DiagnosticDisplay:
        """Builds a display from true targets and a retained distribution.

        Args:
            y_true: True target values or class labels, shape (n_objects,).
            y_pred: Retained continuous or categorical distribution from
                :mod:`lazy.distributions`. Never mutated.
            grid: Optional regression evaluation and display grid (coerced with
                :func:`lazy.grid.as_grid`). Rejected for classifiers.
            levels: Distinct coverage levels in ``(0, 1)`` for intervals or
                credible sets. The first entry supplies ``"width_vs_error"``.
            point: Optional regression point estimator name (defaults to
                ``"median"``).
            scale: Residual scaling for regression (``"none"`` or ``"1+y"``).
                Applies to ``"residuals"`` and ``"actual_vs_predicted"``
                outlier boundaries; ``"width_vs_error"`` stays in units of
                ``y``.
            unseen: How classifiers handle labels outside ``classes`` (see
                :data:`lazy.metrics.UNSEEN`).
            random_state: Seed or NumPy Generator controlling randomized PIT
                and the random row chosen by ``"laws"`` or
                ``"class_probabilities"``. When a ``Generator`` is passed,
                evaluation consumes it first so PIT matches
                :func:`lazy.metrics.evaluate`.
            groups: Optional per-object group labels enabling the ``"slices"``
                panel.
            label: Optional model label shown in the figure title (never in
                panel legends).
            members: Optional mapping from member name to continuous per-row
                distribution (as returned by
                :meth:`~lazy.models.ensemble.LazyEnsembleModel.predict_members`)
                enabling the ``"disagreement"`` panel. Never mutated. Only
                their medians and central intervals are retained.

        Returns:
            A :class:`DiagnosticDisplay` ready for :meth:`plot`.

        Raises:
            TypeError: If ``y_pred`` is not a supported distribution.
            ValueError: If options are invalid for the task or ``groups``
                length disagrees with ``y_pred``.
        """
        return cls._from_predictions_impl(
            y_true,
            y_pred,
            grid=grid,
            levels=levels,
            point=point,
            scale=scale,
            unseen=unseen,
            random_state=random_state,
            groups=groups,
            label=label,
            members=members,
        )

    @classmethod
    def _from_predictions_impl(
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
        members: Mapping[str, distributions.Distribution] | None = None,
        member_summary: tuple[
            tuple[str, ...],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ]
        | None = None,
    ) -> DiagnosticDisplay:
        """Shared constructor supporting pre-summarized chunked members."""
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

        is_int_seed = isinstance(
            random_state, (int, np.integer)
        ) and not isinstance(random_state, bool)
        if is_int_seed:
            assert isinstance(random_state, (int, np.integer))
            eval_rng: int | np.random.Generator = int(random_state)
            rng_for_plot: np.random.Generator | None = None
        else:
            rng_for_plot = np.random.default_rng(random_state)
            eval_rng = rng_for_plot

        checked_levels = metrics._check_levels(levels)  # noqa: SLF001 - same package.
        member_names: tuple[str, ...] | None = None
        member_medians: npt.NDArray[np.float64] | None = None
        member_lows: npt.NDArray[np.float64] | None = None
        member_highs: npt.NDArray[np.float64] | None = None
        member_spread: npt.NDArray[np.float64] | None = None
        disagreement_level = (
            checked_levels[0][0]
            if checked_levels
            else _DEFAULT_DISAGREEMENT_LEVEL
        )
        if member_summary is not None:
            if task != "regression":
                raise ValueError(
                    "members applies to regression, not classification"
                )
            (
                member_names,
                member_medians,
                member_lows,
                member_highs,
                member_spread,
            ) = member_summary
        elif members is not None:
            if task != "regression":
                raise ValueError(
                    "members applies to regression, not classification"
                )
            (
                member_names,
                member_medians,
                member_lows,
                member_highs,
                member_spread,
            ) = _extract_member_summaries(
                members, len(y_pred), disagreement_level
            )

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
        # Draw the single-row plot seed after evaluate so a caller's Generator
        # produces the exact same randomized PIT as metrics.evaluate.
        if rng_for_plot is None:
            assert isinstance(eval_rng, int)
            plot_seed = eval_rng
        else:
            plot_seed = int(rng_for_plot.integers(0, 2**31 - 1))

        true_codes: npt.NDArray[np.intp] | None = None
        pred_codes: npt.NDArray[np.intp] | None = None
        if classes is not None:
            true_codes = metrics._lookup_class_codes(  # noqa: SLF001 - same package.
                evaluation.rows["y_true"].to_numpy(), classes
            )
            pred_codes = metrics._lookup_class_codes(  # noqa: SLF001 - same package.
                evaluation.rows["y_pred"].to_numpy(), classes
            )
        return cls(
            task=task,
            y_pred=y_pred,
            classes=classes,
            true_codes=true_codes,
            pred_codes=pred_codes,
            evaluation=evaluation,
            grid=checked_grid,
            checked_levels=checked_levels,
            scale=scale,
            plot_seed=plot_seed,
            groups=checked_groups,
            label=label,
            member_names=member_names,
            member_medians=member_medians,
            member_lows=member_lows,
            member_highs=member_highs,
            member_spread=member_spread,
            disagreement_level=disagreement_level,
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
        """Builds a display by calling the estimator once for predictions.

        Validates task options, ``groups``, ``levels``, ``random_state``, and
        ``y`` before running inference. For a regression
        :class:`~lazy.models.ensemble.LazyEnsembleModel`, loops over
        ``chunk_size`` chunks, calling ``predict_members``, pooling, extracting
        member medians and central intervals, and releasing each chunk's member
        distributions so peak memory matches ``predict_distribution`` while
        enabling the ``"disagreement"`` panel.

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
            label: Optional model label shown in the figure title; defaults to
                ``estimator.name_`` (or the final step's ``name_`` for a
                pipeline without ``name_``).

        Returns:
            A :class:`DiagnosticDisplay` ready for :meth:`plot`.

        Raises:
            sklearn.exceptions.NotFittedError: If ``estimator`` is not fitted.
            TypeError: If ``predict_distribution`` returns an unsupported type.
            ValueError: If options are invalid for the task, ``y`` is invalid,
                or ``groups`` length disagrees with ``X``.
        """
        validation.check_is_fitted(estimator)
        final = calibration._final_step(estimator)  # noqa: SLF001 - shared helper.
        n_rows = (
            int(X.shape[0])
            if hasattr(X, "shape") and len(X.shape) >= 1
            else len(X)
        )
        if groups is not None:
            n_groups = len(pd.Series(groups))
            if n_groups != n_rows:
                raise ValueError(
                    f"groups has {n_groups} entries but X has {n_rows} rows"
                )
        is_classifier = bool(
            getattr(final, "_classifies", lambda: False)()
        ) or (
            isinstance(final, sk_base.ClassifierMixin)
            and hasattr(final, "classes_")
        )
        resolved_grid: grid_lib.GridLike
        if is_classifier:
            if grid is not None:
                raise ValueError(
                    "grid applies to regression, not classification"
                )
            if point is not None:
                raise ValueError(
                    f"point applies to regression, not classification: {point=}"
                )
            if scale != "none":
                raise ValueError(
                    f"scale applies to regression, not classification: {scale=}"
                )
            metrics._validate_class_evaluate_args(  # noqa: SLF001 - same package.
                None,
                levels,
                unseen,
                True,
                ordered=bool(getattr(final, "ordered_", False)),
            )
            if not isinstance(random_state, np.random.Generator):
                np.random.default_rng(random_state)
            vals = np.asarray(
                _inputs.class_values(y, n_rows=n_rows, warn=False)
            )
            if pd.isna(vals).any():
                raise ValueError(
                    "y contains missing labels (None or NaN); a label must be "
                    "one of the classes"
                )
            resolved_grid = None
        else:
            if isinstance(grid, str) and grid == grid_lib.NATIVE:
                resolved_grid = final._resolve_grid(grid_lib.NATIVE)  # noqa: SLF001 - same package.
            else:
                resolved_grid = grid
            rng_check: Any = (
                0
                if isinstance(random_state, np.random.Generator)
                else random_state
            )
            _, _, checked_levels, _, _ = (
                metrics._validate_continuous_evaluate_args(  # noqa: SLF001 - same package.
                    point,
                    resolved_grid,
                    scale,
                    None,
                    levels,
                    unseen,
                    rng_check,
                    True,
                    has_default_grid=False,
                    point_arg_name="point",
                    allow_unseen=False,
                )
            )
            _inputs.check_target(y, n_rows)

        resolved_label = (
            getattr(estimator, "name_", getattr(final, "name_", None))
            if label is None
            else label
        )
        member_summary: (
            tuple[
                tuple[str, ...],
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
            ]
            | None
        ) = None
        if not is_classifier and isinstance(
            final, ensemble_mod.LazyEnsembleModel
        ):
            disagreement_level = (
                checked_levels[0][0]
                if checked_levels
                else _DEFAULT_DISAGREEMENT_LEVEL
            )
            Xt = _transform_for_final(estimator, X)
            y_pred, member_summary = _predict_and_pool_members(
                final, Xt, n_rows, disagreement_level
            )
        else:
            y_pred = estimator.predict_distribution(X)
        display = cls._from_predictions_impl(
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
            member_summary=member_summary,
        )
        if isinstance(X, (pd.DataFrame, pd.Series)):
            display.evaluation_.rows.index = X.index.copy()
        return display

    def _laws_grid_and_pdf(
        self, row: int
    ) -> tuple[grid_lib.Grid, npt.NDArray[np.float64]]:
        """Lazily computes and caches a single row's PDF on its own grid."""
        if (
            self._laws_row == row
            and self._laws_grid is not None
            and self._laws_pdf is not None
        ):
            return self._laws_grid, self._laws_pdf
        assert isinstance(self._y_pred, _CONTINUOUS_TYPES)
        row_dist = self._y_pred[row : row + 1]
        y_row = (
            self.evaluation_.rows["y_true"]
            .iloc[row : row + 1]
            .to_numpy(dtype=np.float64)
        )
        if self._grid is not None:
            row_grid = self._grid
        elif (
            isinstance(row_dist, distributions.HistogramDistribution)
            and row_dist.bins.size >= 3
            and bool(np.all(np.diff(row_dist.bins) > 0))
        ):
            edges = _extend_edges_to_values(row_dist.bins, y_row)
            row_grid = grid_lib.Grid.from_edges(
                edges, normalization="histogram"
            )
        else:
            q = np.asarray(row_dist.ppf([0.001, 0.999])[0], dtype=np.float64)
            finite_q = q[np.isfinite(q)]
            if finite_q.size == 0:
                finite_y = y_row[np.isfinite(y_row)]
                lo = float(finite_y.min()) if finite_y.size else 0.0
                hi = float(finite_y.max()) if finite_y.size else 1.0
            else:
                lo = float(finite_q.min())
                hi = float(finite_q.max())
            pad = 0.05 * (hi - lo) if hi > lo else 0.5
            base_edges = np.linspace(
                lo - pad, hi + pad, _AUTO_GRID_BINS + 1, dtype=np.float64
            )
            edges = _extend_edges_to_values(base_edges, y_row)
            row_grid = grid_lib.Grid.from_edges(
                edges, normalization="histogram"
            )
        row_pdf = row_dist.on_grid(row_grid)
        self._laws_row = row
        self._laws_grid = row_grid
        self._laws_pdf = row_pdf
        return row_grid, row_pdf

    def _stacked_grid_and_mean(
        self,
    ) -> tuple[grid_lib.Grid, npt.NDArray[np.float64]]:
        """Lazily computes and caches only the mean stacked density."""
        if self._stacked_grid is not None and self._stacked_mean is not None:
            return self._stacked_grid, self._stacked_mean
        assert isinstance(self._y_pred, _CONTINUOUS_TYPES)
        y_vals = self.evaluation_.rows["y_true"].to_numpy(dtype=np.float64)
        finite_y = y_vals[np.isfinite(y_vals)]
        if self._grid is not None:
            stacked_grid = self._grid
        elif (
            isinstance(self._y_pred, distributions.HistogramDistribution)
            and self._y_pred.bins.size >= 3
            and bool(np.all(np.diff(self._y_pred.bins) > 0))
        ):
            edges = _extend_edges_to_values(self._y_pred.bins, finite_y)
            stacked_grid = grid_lib.Grid.from_edges(
                edges, normalization="histogram"
            )
        else:
            samples = np.asarray(
                self._y_pred.ppf(_STACK_SAMPLE_LEVELS), dtype=np.float64
            )
            finite_samples = samples[np.isfinite(samples)]
            if finite_samples.size > 0:
                lo, hi = (
                    float(v)
                    for v in np.quantile(finite_samples, [0.005, 0.995])
                )
            elif finite_y.size > 0:
                lo, hi = (
                    float(v) for v in np.quantile(finite_y, [0.005, 0.995])
                )
            else:
                lo, hi = 0.0, 1.0
            pad = 0.05 * (hi - lo) if hi > lo else 0.5
            base_edges = np.linspace(
                lo - pad, hi + pad, _AUTO_GRID_BINS + 1, dtype=np.float64
            )
            if finite_y.size > 0:
                y_central = np.quantile(finite_y, [0.005, 0.995])
                edges = _extend_edges_to_values(base_edges, y_central)
            else:
                edges = base_edges
            stacked_grid = grid_lib.Grid.from_edges(
                edges, normalization="histogram"
            )

        n_rows = len(self._y_pred)
        total: npt.NDArray[np.float64] | None = None
        for start in range(0, n_rows, _STACK_CHUNK_ROWS):
            stop = min(start + _STACK_CHUNK_ROWS, n_rows)
            chunk_pdfs = self._y_pred[start:stop].on_grid(stacked_grid)
            _, norm = metrics.normalize_grid_pdfs(stacked_grid, chunk_pdfs)
            chunk_sum = norm.sum(axis=0, dtype=np.float64)
            total = chunk_sum if total is None else total + chunk_sum
        assert total is not None
        mean_density = (total / float(n_rows))[None, :]
        self._stacked_grid = stacked_grid
        self._stacked_mean = mean_density
        return stacked_grid, mean_density

    def _panel_unusable_reason(self, name: str) -> str | None:
        """Returns why ``name`` cannot be drawn for this evaluation, or None."""
        rows = self.evaluation_.rows
        if name == "residuals":
            if (
                self._scale == "1+y"
                and (rows["y_true"].to_numpy(dtype=np.float64) <= -1.0).any()
            ):
                return "scale='1+y' requires every true value above -1"
        elif name == "width_vs_error":
            if self._checked_levels:
                _, tag = self._checked_levels[0]
                width = rows[f"width_{tag}"].to_numpy(dtype=np.float64)
                abs_err = np.abs(
                    rows["y_pred"].to_numpy(dtype=np.float64)
                    - rows["y_true"].to_numpy(dtype=np.float64)
                )
                if not (np.isfinite(width) & np.isfinite(abs_err)).any():
                    return "no object has a finite width and error"
        elif name == "slices":
            if self._groups is not None:
                col_name, _ = _SLICE_SCORE[self.task]
                vals = rows[col_name].to_numpy(dtype=np.float64)
                if not (
                    np.isfinite(vals) & self._groups.notna().to_numpy()
                ).any():
                    return "no object has a finite score and non-missing group"
        elif name == "confusion":
            if (
                self._true_codes is not None
                and not (self._true_codes >= 0).any()
            ):
                return "every true label is outside classes"
        elif name in ("pit", "pit_qq", "coverage"):
            if not np.isfinite(rows["pit"].to_numpy(dtype=np.float64)).any():
                return "no object has a finite PIT value"
        elif name == "disagreement":
            if (
                self._member_spread is not None
                and not np.isfinite(self._member_spread).any()
            ):
                return "no object has finite member medians"
        return None

    def _resolve_panels(self, panels: str | Sequence[str] | None) -> list[str]:
        """Validates and resolves the requested panel list."""
        valid = _PANELS_BY_TASK[self.task]
        if panels is None:
            candidates = [
                name
                for name in valid
                if (name != "slices" or self._groups is not None)
                and (name != "width_vs_error" or bool(self._checked_levels))
                and (name != "disagreement" or self._member_names is not None)
            ]
            chosen: list[str] = []
            omitted: list[str] = []
            for name in candidates:
                reason = self._panel_unusable_reason(name)
                if reason is not None:
                    omitted.append(f"{name} ({reason})")
                else:
                    chosen.append(name)
            if omitted:
                _warnings.warn(
                    "omitting unusable diagnostic panel(s): "
                    f"{'; '.join(omitted)}",
                    _warnings.LazyWarning,
                )
            if not chosen:
                raise ValueError(
                    "no diagnostic panel can be drawn for this evaluation"
                )
            return chosen

        names = [panels] if isinstance(panels, str) else list(panels)
        if not names:
            raise ValueError("panels must be non-empty")
        seen: set[str] = set()
        chosen = []
        for name in names:
            if name == "disagreement" and self.task != "regression":
                raise ValueError(
                    "panel 'disagreement' applies to regression ensembles, "
                    "not classification"
                )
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
            if name == "disagreement" and self._member_names is None:
                raise ValueError(
                    "panel 'disagreement' requires a LazyEnsembleModel or "
                    "member predictions"
                )
            reason = self._panel_unusable_reason(name)
            if reason is not None:
                raise ValueError(f"cannot draw panel {name!r}: {reason}")
            seen.add(name)
            chosen.append(name)
        return chosen

    def _draw_panel(self, name: str, ax: mpl_axes.Axes) -> None:
        """Draws one named panel into ``ax`` using public plot functions."""
        rows = self.evaluation_.rows
        n_lines = len(ax.lines)
        n_colls = len(ax.collections)
        n_patches = len(ax.patches)
        if name == "actual_vs_predicted":
            diagnostics.plot_actual_vs_predicted(
                rows["y_true"].to_numpy(),
                rows["y_pred"].to_numpy(),
                ax=ax,
                outlier_lines=self._scale == "1+y",
            )
            _label_new(ax.lines, n_lines, 0, "1:1")
            if self._scale == "1+y":
                _label_new(ax.lines, n_lines, 1, "±0.06(1+y)")
            ax.legend(loc="upper left", fontsize="x-small")
            ax.set_title("Actual vs predicted")
        elif name == "residuals":
            diagnostics.plot_residuals(
                rows["y_true"].to_numpy(),
                rows["y_pred"].to_numpy(),
                ax=ax,
                scale=self._scale,
            )
            _label_new(ax.lines, n_lines, 0, "zero")
            _label_new(ax.lines, n_lines, 1, "median")
            _label_new(ax.collections, n_colls, 0, "16th-84th pct")
            ax.legend(loc="best", fontsize="x-small")
            ax.set_title("Residuals")
        elif name == "pit":
            diagnostics.plot_pit(rows["pit"].to_numpy(), ax=ax, label="PIT")
            _label_new(ax.lines, n_lines, 0, "uniform")
            ax.legend(loc="best", fontsize="x-small")
            ax.set_title("PIT histogram")
        elif name == "pit_qq":
            diagnostics.plot_pit_qq(rows["pit"].to_numpy(), ax=ax, label="PIT")
            _label_new(ax.lines, n_lines, 1, "ideal")
            ax.legend(loc="upper left", fontsize="x-small")
            ax.set_title("PIT Q-Q")
        elif name == "coverage":
            diagnostics.plot_coverage(
                rows["pit"].to_numpy(), ax=ax, label="empirical"
            )
            _label_new(ax.lines, n_lines, 1, "ideal")
            ax.legend(loc="upper left", fontsize="x-small")
            ax.set_title("Coverage")
        elif name == "width_vs_error":
            level, tag = self._checked_levels[0]
            abs_error = np.abs(
                rows["y_pred"].to_numpy(dtype=np.float64)
                - rows["y_true"].to_numpy(dtype=np.float64)
            )
            diagnostics.plot_width_vs_error(
                rows[f"width_{tag}"].to_numpy(),
                abs_error,
                ax=ax,
                label="median |error|",
            )
            _label_new(ax.collections, n_colls, 0, "16th-84th pct")
            if len(ax.lines) > n_lines or len(ax.collections) > n_colls:
                ax.legend(loc="best", fontsize="x-small")
            ax.set_xlabel(f"{100.0 * level:.6g}% interval width")
            ax.set_title("Width vs error")
        elif name == "laws":
            row = int(
                diagnostics._rows_to_draw(  # noqa: SLF001 - shared helper.
                    len(rows), None, 1, self._plot_seed
                )[0]
            )
            row_grid, row_pdf = self._laws_grid_and_pdf(row)
            y_row = (
                rows["y_true"].iloc[row : row + 1].to_numpy(dtype=np.float64)
            )
            diagnostics.plot_pdfs(
                row_grid,
                row_pdf,
                y_true=y_row,
                indices=[0],
                axes=ax,
            )
            ax.set_ylabel("density")
            new_patches = ax.patches[n_patches:]
            new_lines = ax.lines[n_lines:]
            if new_patches:
                new_patches[0].set_label("PDF")
                if new_lines:
                    new_lines[-1].set_label("truth")
            elif new_lines:
                new_lines[0].set_label("PDF")
                if len(new_lines) >= 2:
                    new_lines[-1].set_label("truth")
            ax.legend(loc="best", fontsize="x-small")
            ax.set_title(f"Individual PDF (row {row})")
        elif name == "stacked":
            stacked_grid, mean_density = self._stacked_grid_and_mean()
            diagnostics.plot_stacked_pdfs(
                stacked_grid,
                mean_density,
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
            assert self._true_codes is not None
            assert self._pred_codes is not None
            cm = sk_metrics.confusion_matrix(
                self._true_codes,
                self._pred_codes,
                labels=np.arange(len(self.classes_), dtype=np.intp),
            )
            display_labels = [
                classes_plot._format_class_label(c)  # noqa: SLF001 - shared helper.
                for c in self.classes_
            ]
            n_classes = len(display_labels)
            rotate = (
                n_classes >= 6
                or max(len(lbl) for lbl in display_labels) > 8
                or sum(len(lbl) for lbl in display_labels) > 28
            )
            include_values = n_classes <= 8
            sk_metrics.ConfusionMatrixDisplay(
                confusion_matrix=cm, display_labels=display_labels
            ).plot(
                ax=ax,
                colorbar=False,
                include_values=include_values,
                xticks_rotation=45.0 if rotate else "horizontal",
            )
            for tick in ax.get_xticklabels():
                tick.set_parse_math(False)
                if rotate:
                    tick.set_horizontalalignment("right")
                    tick.set_rotation_mode("anchor")
                if n_classes >= 10:
                    tick.set_fontsize("x-small")
            for tick in ax.get_yticklabels():
                tick.set_parse_math(False)
                if n_classes >= 10:
                    tick.set_fontsize("x-small")
            n_unseen = int((self._true_codes < 0).sum())
            title = (
                "Confusion matrix"
                if n_unseen == 0
                else f"Confusion matrix ({n_unseen} unseen omitted)"
            )
            ax.set_title(title)
        elif name == "reliability":
            assert isinstance(
                self._y_pred, distributions.CategoricalDistribution
            )
            assert self._true_codes is not None
            rel = metrics._reliability(  # noqa: SLF001 - reuse cached codes (no repeat warning).
                self._y_pred.probabilities, self._true_codes, metrics.ECE_BINS
            )
            classes_plot.plot_reliability(rel, ax=ax, label="model")
            for line in ax.lines[n_lines:]:
                if line.get_gid() == classes_plot._DIAGONAL_GID:  # noqa: SLF001 - shared id.
                    line.set_label("ideal")
                    break
            ax.legend(loc="lower right", fontsize="x-small")
            ax.set_title("Reliability")
        elif name == "class_probabilities":
            assert isinstance(
                self._y_pred, distributions.CategoricalDistribution
            )
            assert self.classes_ is not None
            assert self._true_codes is not None
            row = int(
                diagnostics._rows_to_draw(  # noqa: SLF001 - shared helper.
                    len(self._y_pred), None, 1, self._plot_seed
                )[0]
            )
            code = int(self._true_codes[row])
            row_truth: npt.NDArray[Any] | None = (
                self.classes_[[code]] if code >= 0 else None
            )
            classes_plot.plot_class_probabilities(
                self._y_pred.probabilities[row : row + 1],
                self.classes_,
                ordered=self.task == "ordered_classification",
                y_true=row_truth,
                indices=[0],
                axes=ax,
            )
            ax.set_title(f"Class probabilities (row {row})")
        elif name == "disagreement":
            assert self._member_names is not None
            assert self._member_medians is not None
            assert self._member_lows is not None
            assert self._member_highs is not None
            assert self._member_spread is not None
            medians = self._member_medians
            lows = self._member_lows
            highs = self._member_highs
            spread = self._member_spread
            n_members, n_rows = medians.shape
            order = np.argsort(spread, kind="mergesort")
            sorted_spread = spread[order]
            k = min(n_rows, _MAX_DISAGREEMENT_ROWS)
            if n_rows == 1:
                pos = np.array([0], dtype=int)
                x_all = np.array([0.0], dtype=np.float64)
                x_picks = x_all
            else:
                pos = np.round(np.linspace(0, n_rows - 1, k)).astype(int)
                x_picks = np.arange(k, dtype=np.float64)
                x_all = np.interp(
                    np.arange(n_rows, dtype=np.float64),
                    pos.astype(np.float64),
                    x_picks,
                )
            picks = order[pos]

            ax.axhline(0.0, color="0.5", ls=":", lw=0.8)
            if n_rows == 1:
                s0 = float(sorted_spread[0])
                ax.fill_between(
                    [-0.38, 0.38],
                    [-s0, -s0],
                    [s0, s0],
                    color="0.82",
                    alpha=0.5,
                    lw=0,
                )
                ax.plot(
                    [0.0],
                    [s0],
                    color="0.3",
                    ls="--",
                    lw=1.0,
                    marker="_",
                    ms=10,
                    label="±std(medians)",
                )
                ax.plot(
                    [0.0],
                    [-s0],
                    color="0.3",
                    ls="--",
                    lw=1.0,
                    marker="_",
                    ms=10,
                )
            else:
                ax.fill_between(
                    x_all,
                    -sorted_spread,
                    sorted_spread,
                    color="0.82",
                    alpha=0.5,
                    lw=0,
                )
                ax.plot(
                    x_all,
                    sorted_spread,
                    color="0.3",
                    ls="--",
                    lw=1.0,
                    label="±std(medians)",
                )
                ax.plot(x_all, -sorted_spread, color="0.3", ls="--", lw=1.0)

            mean_median = np.mean(medians[:, picks], axis=0)
            offsets = (
                np.array([0.0], dtype=np.float64)
                if n_members == 1
                else np.linspace(-0.28, 0.28, n_members, dtype=np.float64)
            )
            shown_names = (
                self._member_names[:5] if n_members > 6 else self._member_names
            )
            shown_labels = _shorten_member_labels(shown_names)
            for m_idx in range(n_members):
                med = medians[m_idx, picks] - mean_median
                lo = lows[m_idx, picks] - mean_median
                hi = highs[m_idx, picks] - mean_median
                yerr_lo = np.maximum(0.0, med - lo)
                yerr_hi = np.maximum(0.0, hi - med)
                lbl = (
                    "_nolegend_"
                    if n_members > 6 and m_idx >= 5
                    else shown_labels[m_idx]
                )
                ax.errorbar(
                    x_picks + offsets[m_idx],
                    med,
                    yerr=[yerr_lo, yerr_hi],
                    fmt="o",
                    ms=3.0,
                    elinewidth=1.1,
                    capsize=1.8,
                    label=lbl,
                )
            if n_members > 6:
                ax.plot([], [], ls="none", label=f"+{n_members - 5} more")

            all_lo_drawn = lows[:, picks] - mean_median
            all_hi_drawn = highs[:, picks] - mean_median
            max_spread = float(np.nanmax(sorted_spread))
            data_lo = min(float(np.nanmin(all_lo_drawn)), -max_spread)
            data_hi = max(float(np.nanmax(all_hi_drawn)), max_spread)
            if np.isfinite(ax.dataLim.y0):
                data_lo = min(data_lo, float(ax.dataLim.y0))
            if np.isfinite(ax.dataLim.y1):
                data_hi = max(data_hi, float(ax.dataLim.y1))
            if (
                not np.isfinite(data_lo)
                or not np.isfinite(data_hi)
                or data_hi <= data_lo
            ):
                center = float(data_lo) if np.isfinite(data_lo) else 0.0
                data_lo, data_hi = center - 0.5, center + 0.5
            data_span = data_hi - data_lo

            tick_labels = [str(int(idx)) for idx in picks]
            rotate = k >= 6 or max(len(t) for t in tick_labels) > 4
            tick_kwargs: dict[str, Any] = {"parse_math": False}
            if rotate:
                tick_kwargs["rotation"] = 45
                tick_kwargs["ha"] = "right"
                tick_kwargs["rotation_mode"] = "anchor"
            ax.set_xticks(x_picks, tick_labels, **tick_kwargs)
            ax.set_xlim(
                (-0.6, 0.6) if n_rows == 1 else (-0.55, float(k - 1) + 0.55)
            )
            n_handles = max(1, len(ax.get_legend_handles_labels()[0]))
            ncol = 2 if n_handles >= 3 else 1
            n_leg_rows = int(np.ceil(n_handles / ncol))
            fontsize = "xx-small" if n_handles > 6 else "x-small"
            leg_frac = min(
                0.46, 0.10 + n_leg_rows * (0.075 if n_handles > 6 else 0.095)
            )
            top_pad = data_span * leg_frac / (1.0 - leg_frac)
            ax.set_ylim(data_lo - 0.06 * data_span, data_hi + top_pad)
            ax.set_xlabel(
                "row (sorted by spread)"
                if n_rows <= k
                else f"row ({k} of {n_rows}, sorted by spread)"
            )
            ax.set_ylabel(
                f"member {100.0 * self._disagreement_level:.6g}% CI "
                "- mean median"
            )
            leg = ax.legend(
                loc="upper center",
                ncol=ncol,
                fontsize=fontsize,
            )
            for txt in leg.get_texts():
                txt.set_parse_math(False)
            ax.set_title("Member disagreement")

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
                ``groups`` was supplied, ``"width_vs_error"`` only when
                ``levels`` is non-empty, and ``"disagreement"`` only for a
                regression ensemble or when ``members`` was supplied).
                Unusable panels are omitted with one warning on the default
                report, or raise ``ValueError`` when requested explicitly.
            axes: Optional Matplotlib axes matching ``len(chosen)`` exactly
                (a single ``Axes`` when drawing one panel, or distinct axes
                sharing one root figure). Leaves caller layout and title
                untouched when supplied.

        Returns:
            ``self``, with ``figure_`` and ``axes_`` updated.

        Raises:
            ValueError: If ``panels`` or ``axes`` are invalid or no requested
                panel can be drawn.
        """
        chosen = self._resolve_panels(panels)
        n_panels = len(chosen)
        own_figure = axes is None
        if own_figure:
            nrows, ncols = _grid_shape(n_panels)
            fig_w = max(5.0, 4.2 * ncols)
            fig_h = 3.6 * nrows + (0.45 if self._label else 0.0)
            fig, grid_axes = plt.subplots(
                nrows,
                ncols,
                figsize=(fig_w, fig_h),
                squeeze=False,
                layout="constrained",
            )
            all_axes = list(grid_axes.ravel())
            flat_axes = all_axes[:n_panels]
            for extra_ax in all_axes[n_panels:]:
                extra_ax.set_visible(False)
        else:
            assert axes is not None
            fig, validated = diagnostics._validate_exact_axes(  # noqa: SLF001 - shared helper.
                axes, n_panels
            )
            flat_axes = list(validated)

        try:
            for name, ax in zip(chosen, flat_axes, strict=True):
                self._draw_panel(name, ax)
            if own_figure and self._label:
                fig.suptitle(self._label, parse_math=False)
        except BaseException:
            if own_figure:
                plt.close(fig)
            raise

        self.figure_ = fig
        self.axes_ = dict(zip(chosen, flat_axes, strict=True))
        return self
