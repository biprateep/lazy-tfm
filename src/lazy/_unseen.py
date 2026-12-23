# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Warnings for predict-time values outside the fitted context.

At ``fit`` time, :func:`fit_summary` stores compact 1-D float64 bounds for
numeric columns (``[min - k * span, max + k * span]`` with ``k = 5.0``,
calibrated offline on CTR23 and TabArena) and fit-time declared categories of
ordered ``pd.Categorical`` columns (allowing :func:`lazy._inputs.numeric_frame`
to code absent end levels as ``-1`` or ``k`` while interior and undeclared
levels remain ``NaN``). No raw training data is retained.

At predict time, one combined :class:`~lazy.LazyWarning` is emitted per public
call via a single ``contextvars`` state that handles both :func:`suppress`
(wrappers and :mod:`lazy.interp`) and :func:`collect`
(:class:`~lazy.pipeline.LazyPipeline`).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import contextlib
import contextvars
import dataclasses
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy import _inputs
from lazy import _warnings

# Calibrated on the 81 cached CTR23 and TabArena fold-0 splits with varying
# numeric columns (row-level budget <= 0.1% at >= 1,000 context rows): 0.010%
# of rows (6.2% of datasets) at full context, 0.040% at 1,000 rows, 0.148% at
# 200 rows; catches 85% of columns under a 10x unit error at full context.
FAR_RANGE_FACTOR: float = 5.0
MAX_LISTED_VALUES: int = 5

_FindingKind = Literal[
    "nominal",
    "nominal_ignored",
    "ordered_end",
    "ordered_interior",
    "ordered_absent_ignored",
    "ordered_undeclared",
    "ordered_undeclared_ignored",
    "far",
]

# None = emit immediately, False = suppressed, list = collect into one warning.
_STATE: contextvars.ContextVar[list[_Finding] | Literal[False] | None] = (
    contextvars.ContextVar("_UNSEEN_STATE", default=None)
)


@dataclasses.dataclass(frozen=True)
class _Finding:
    """One column's unseen or far-outside summary for a single call."""

    column: str
    kind: _FindingKind
    n_rows: int
    total_rows: int
    values: tuple[Any, ...] = ()
    ctx_low: float = np.nan
    ctx_high: float = np.nan
    position: int | None = None


@dataclasses.dataclass(frozen=True)
class ContextSummary:
    """Compact fit-time bounds and declared ordinal categories.

    Attributes:
        columns: Column names in fit order (``x0, x1, ...`` when unnamed).
        lower: Lower far-outside bound per column, shape (n_features,).
            ``-inf`` disables checking.
        upper: Upper far-outside bound per column, shape (n_features,).
            ``+inf`` disables checking.
        ctx_low: Fitted context minimum per active column, shape (n_features,).
        ctx_high: Fitted context maximum per active column, shape (n_features,).
        active_indices: Positions with at least one finite bound,
            shape (n_active,).
        ordered_categories: Fit-time declared ``dtype.categories`` for ordered
            ``pd.Categorical`` columns, keyed by fit position.
    """

    columns: tuple[str, ...]
    lower: npt.NDArray[np.float64]
    upper: npt.NDArray[np.float64]
    ctx_low: npt.NDArray[np.float64]
    ctx_high: npt.NDArray[np.float64]
    active_indices: npt.NDArray[np.intp]
    ordered_categories: dict[int, pd.Index]


def is_suppressed() -> bool:
    """Whether unseen/far-outside checks are suppressed in this context."""
    return _STATE.get() is False


@contextlib.contextmanager
def suppress() -> Iterator[None]:
    """Suppresses unseen/far-outside checks and warnings in this block."""
    token = _STATE.set(False)
    try:
        yield
    finally:
        _STATE.reset(token)


@contextlib.contextmanager
def collect() -> Iterator[None]:
    """Combines findings across steps into one :class:`~lazy.LazyWarning`."""
    if _STATE.get() is not None:
        yield
        return
    bucket: list[_Finding] = []
    token = _STATE.set(bucket)
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        _STATE.reset(token)
        if succeeded and bucket:
            _emit(bucket)


def _minmax_1d(col: npt.NDArray[np.float64]) -> tuple[float, float]:
    """Returns NaN-ignoring ``(min, max)`` while preserving ``+/-inf``."""
    with np.errstate(invalid="ignore"):
        cmin = float(col.min())
        cmax = float(col.max())
        if np.isnan(cmin) or np.isnan(cmax):
            cmin = float(np.fmin.reduce(col))
            cmax = float(np.fmax.reduce(col))
    return (cmin, cmax)


def _column_bounds(
    col: npt.NDArray[np.float64],
) -> tuple[float, float, float, float]:
    """Computes ``(lo, hi, ctx_low, ctx_high)``, skipping constant/NaN."""
    if col.size == 0:
        return (-np.inf, np.inf, np.nan, np.nan)
    cmin, cmax = _minmax_1d(col)
    if not (np.isfinite(cmin) and np.isfinite(cmax)):
        return (-np.inf, np.inf, np.nan, np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        span = cmax - cmin
        if not np.isfinite(span) or span <= 0.0:
            return (-np.inf, np.inf, np.nan, np.nan)
        lo = cmin - FAR_RANGE_FACTOR * span
        hi = cmax + FAR_RANGE_FACTOR * span
    return (
        lo if np.isfinite(lo) else -np.inf,
        hi if np.isfinite(hi) else np.inf,
        cmin,
        cmax,
    )


def fit_summary(
    frame: pd.DataFrame,
    is_categorical: npt.NDArray[np.bool_],
    categories: Sequence[pd.Index | None],
    *,
    named: bool,
    numeric_values: npt.NDArray[np.float64] | None = None,
) -> ContextSummary:
    """Records compact numeric bounds and declared ordered categories at fit.

    Args:
        frame: Raw training frame, shape (n_samples, n_features).
        is_categorical: Nominal categorical mask, shape (n_features,).
        categories: Present categories per column from
            :func:`lazy._inputs.fit_categories`.
        named: Whether column names came from the input.
        numeric_values: Pre-converted float64 array matching ``frame``, shape
            (n_samples, n_features), or ``None`` to convert columns one by one.

    Returns:
        Pickle-safe :class:`ContextSummary` retaining no raw training rows.
    """
    n_cols = frame.shape[1]
    columns = (
        tuple(str(name) for name in frame.columns)
        if named
        else tuple(f"x{i}" for i in range(n_cols))
    )
    lower = np.full(n_cols, -np.inf, dtype=np.float64)
    upper = np.full(n_cols, np.inf, dtype=np.float64)
    ctx_low = np.full(n_cols, np.nan, dtype=np.float64)
    ctx_high = np.full(n_cols, np.nan, dtype=np.float64)
    ordered_categories: dict[int, pd.Index] = {}

    for pos in range(n_cols):
        if bool(is_categorical[pos]):
            continue
        series = frame.iloc[:, pos]
        dtype = series.dtype
        if isinstance(dtype, pd.CategoricalDtype) and dtype.ordered:
            ordered_categories[pos] = dtype.categories.copy()
            continue
        if categories[pos] is not None:
            continue
        if numeric_values is not None:
            col = numeric_values[:, pos]
        else:
            try:
                col = series.to_numpy(dtype=np.float64, na_value=np.nan)
            except (TypeError, ValueError):
                continue
            if np.isinf(col).any():
                continue
        lower[pos], upper[pos], ctx_low[pos], ctx_high[pos] = _column_bounds(
            col
        )

    active = np.flatnonzero(np.isfinite(lower) | np.isfinite(upper))
    return ContextSummary(
        columns=columns,
        lower=lower,
        upper=upper,
        ctx_low=ctx_low,
        ctx_high=ctx_high,
        active_indices=active,
        ordered_categories=ordered_categories,
    )


def check_numeric_result(
    frame: pd.DataFrame,
    result: pd.DataFrame | npt.NDArray[np.float64],
    summary: ContextSummary,
    unseen_cats: Sequence[tuple[int, npt.NDArray[np.bool_]]],
    minmax: Sequence[npt.NDArray[np.float64]],
    *,
    categories: Sequence[pd.Index | None] | None = None,
    ordered_categories: Mapping[int, pd.Index] | None = None,
) -> None:
    """Checks unseen categories and far-outside numerics using cached minmax.

    Args:
        frame: Aligned raw predict-time DataFrame, shape (n_rows, n_features).
        result: Coerced float64 frame or array, shape (n_rows, n_features).
        summary: Fit-time :class:`ContextSummary`.
        unseen_cats: ``(position, neg_mask)`` pairs where ``codes < 0``.
        minmax: ``[col_min, col_max]`` from :func:`lazy._inputs.numeric_frame`.
        categories: Optional fit-time present categories per column, used to
            distinguish absent end levels from interior levels.
        ordered_categories: Optional override for
            ``summary.ordered_categories`` (for example, omitting ordered
            columns explicitly marked nominal).
    """
    state = _STATE.get()
    if state is False or frame.shape[0] == 0:
        return
    has_minmax = len(minmax) == 2 and summary.active_indices.size > 0
    if has_minmax:
        with np.errstate(invalid="ignore"):
            bad = np.flatnonzero(
                (minmax[0] < summary.lower) | (minmax[1] > summary.upper)
            )
    else:
        bad = np.empty(0, dtype=np.intp)
    if not unseen_cats and bad.size == 0:
        return

    ord_map = (
        summary.ordered_categories
        if ordered_categories is None
        else ordered_categories
    )
    n_rows = frame.shape[0]
    findings: list[_Finding] = []
    for pos, neg in unseen_cats:
        found = None if categories is None else categories[pos]
        findings.extend(
            _category_findings(
                frame.iloc[:, pos],
                neg,
                summary.columns[pos],
                n_rows,
                ord_map.get(pos),
                found,
                position=pos,
            )
        )
    if bad.size:
        values = (
            result.to_numpy(dtype=np.float64, copy=False)
            if isinstance(result, pd.DataFrame)
            else result
        )
        for bad_pos in bad:
            idx = int(bad_pos)
            finding = _far_finding(
                values[:, idx],
                idx,
                summary,
                n_rows,
                skip_inf=False,
                prechecked=True,
            )
            if finding is not None:
                findings.append(finding)
    _emit_or_collect(findings, state)


def check_raw_frame(
    frame: pd.DataFrame,
    categories: Sequence[pd.Index | None],
    summary: ContextSummary,
    *,
    ordered_categories: Mapping[int, pd.Index] | None = None,
) -> None:
    """Checks raw input columns without converting non-numeric item columns.

    Args:
        frame: Aligned raw predict-time DataFrame, shape (n_rows, n_features).
        categories: Fit-time present categories per column.
        summary: Fit-time :class:`ContextSummary`.
        ordered_categories: Optional override for
            ``summary.ordered_categories`` (for example, omitting ordered
            columns explicitly marked nominal).
    """
    state = _STATE.get()
    if state is False or frame.shape[0] == 0:
        return
    ord_map = (
        summary.ordered_categories
        if ordered_categories is None
        else ordered_categories
    )
    n_rows = frame.shape[0]
    findings: list[_Finding] = []
    for pos, found in enumerate(categories):
        if found is None:
            continue
        series = frame.iloc[:, pos]
        neg = found.get_indexer(pd.Index(series)) < 0
        if neg.any():
            findings.extend(
                _category_findings(
                    series,
                    neg,
                    summary.columns[pos],
                    n_rows,
                    ord_map.get(pos),
                    found,
                    position=pos,
                )
            )
    for pos in summary.active_indices:
        idx = int(pos)
        try:
            col = frame.iloc[:, idx].to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError):
            continue
        finding = _far_finding(
            col, idx, summary, n_rows, skip_inf=True, prechecked=False
        )
        if finding is not None:
            findings.append(finding)
    _emit_or_collect(findings, state)


def check_kept_categoricals(
    entries: Sequence[tuple[str, pd.Series, pd.CategoricalDtype, pd.Series]],
) -> None:
    """Checks pass-through categoricals inside ``Tabularizer._kept``.

    Args:
        entries: Tuples ``(column_name, series, fit_dtype, known_mask)``.
    """
    state = _STATE.get()
    if state is False or not entries:
        return
    findings: list[_Finding] = []
    for name, series, dtype, known in entries:
        n_rows = len(series)
        if n_rows == 0:
            continue
        neg = (~known).to_numpy(dtype=bool, copy=False)
        if not neg.any():
            continue
        sub = series.iloc[np.flatnonzero(neg)]
        not_na = ~pd.isna(sub).to_numpy(dtype=bool, copy=False)
        if not not_na.any():
            continue
        kind: _FindingKind = (
            "ordered_undeclared" if dtype.ordered else "nominal"
        )
        findings.append(
            _Finding(
                column=name,
                kind=kind,
                n_rows=int(not_na.sum()),
                total_rows=n_rows,
                values=_unique_values(sub.iloc[np.flatnonzero(not_na)]),
            )
        )
    _emit_or_collect(findings, state)


def check_encoded_categoricals(
    entries: Sequence[tuple[int, str, pd.Series, pd.Index, pd.Index | None]],
) -> None:
    """Checks table-encoded categoricals inside ``Tabularizer._others``.

    Args:
        entries: Tuples ``(position, column_name, series, found, declared)``
            where ``found`` holds the non-missing categories seen in ``fit``
            and ``declared`` holds fit-time declared categories for ordered
            ``pd.Categorical`` columns (or ``None`` otherwise).
    """
    state = _STATE.get()
    if state is False or not entries:
        return
    findings: list[_Finding] = []
    for pos, col_name, series, found, declared_order in entries:
        n_rows = len(series)
        if n_rows == 0:
            continue
        neg = found.get_indexer(pd.Index(series)) < 0
        if not neg.any():
            continue
        sub = series.iloc[np.flatnonzero(neg)]
        not_na = ~pd.isna(sub).to_numpy(dtype=bool, copy=False)
        if not not_na.any():
            continue
        unseen = sub.iloc[np.flatnonzero(not_na)]
        if declared_order is None:
            findings.append(
                _Finding(
                    column=col_name,
                    kind="nominal_ignored",
                    n_rows=int(not_na.sum()),
                    total_rows=n_rows,
                    values=_unique_values(unseen),
                    position=pos,
                )
            )
            continue
        is_declared = declared_order.get_indexer(pd.Index(unseen)) >= 0
        pairs: tuple[tuple[npt.NDArray[np.bool_], _FindingKind], ...] = (
            (is_declared, "ordered_absent_ignored"),
            (~is_declared, "ordered_undeclared_ignored"),
        )
        for mask, kind in pairs:
            if mask.any():
                findings.append(
                    _Finding(
                        column=col_name,
                        kind=kind,
                        n_rows=int(mask.sum()),
                        total_rows=n_rows,
                        values=_unique_values(
                            unseen.iloc[np.flatnonzero(mask)]
                        ),
                        position=pos,
                    )
                )
    _emit_or_collect(findings, state)


def _category_findings(
    series: pd.Series,
    neg: npt.NDArray[np.bool_],
    col_name: str,
    total_rows: int,
    declared_order: pd.Index | None,
    found: pd.Index | None,
    *,
    position: int,
) -> list[_Finding]:
    """Extracts non-missing unseen values, splitting ordered columns."""
    sub = series.iloc[np.flatnonzero(neg)]
    not_na = ~pd.isna(sub).to_numpy(dtype=bool, copy=False)
    if not not_na.any():
        return []
    unseen = sub.iloc[np.flatnonzero(not_na)]
    if declared_order is None:
        return [
            _Finding(
                column=col_name,
                kind="nominal",
                n_rows=int(not_na.sum()),
                total_rows=total_rows,
                values=_unique_values(unseen),
                position=position,
            )
        ]
    decl_codes = declared_order.get_indexer(pd.Index(unseen))
    is_declared = decl_codes >= 0
    bounds = (
        None
        if found is None
        else _inputs.ordered_end_bounds(found, declared_order)
    )
    if bounds is not None:
        lo_pos, hi_pos = bounds
        is_end = is_declared & ((decl_codes < lo_pos) | (decl_codes > hi_pos))
        is_interior = is_declared & ~is_end
    else:
        is_end = np.zeros(len(unseen), dtype=bool)
        is_interior = is_declared
    out: list[_Finding] = []
    pairs: tuple[tuple[npt.NDArray[np.bool_], _FindingKind], ...] = (
        (is_end, "ordered_end"),
        (is_interior, "ordered_interior"),
        (~is_declared, "ordered_undeclared"),
    )
    for mask, kind in pairs:
        if mask.any():
            out.append(
                _Finding(
                    column=col_name,
                    kind=kind,
                    n_rows=int(mask.sum()),
                    total_rows=total_rows,
                    values=_unique_values(unseen.iloc[np.flatnonzero(mask)]),
                    position=position,
                )
            )
    return out


def _far_finding(
    col: npt.NDArray[np.float64],
    position: int,
    summary: ContextSummary,
    total_rows: int,
    *,
    skip_inf: bool,
    prechecked: bool,
) -> _Finding | None:
    """Checks one float64 column against ``[lower, upper]`` bounds."""
    if col.size == 0:
        return None
    lo = float(summary.lower[position])
    hi = float(summary.upper[position])
    if not prechecked:
        cmin, cmax = _minmax_1d(col)
        if not (cmin < lo or cmax > hi):
            return None
    with np.errstate(invalid="ignore"):
        oob = (col < lo) | (col > hi)
        if skip_inf:
            oob &= np.isfinite(col)
    n_oob = int(oob.sum())
    if n_oob == 0:
        return None
    return _Finding(
        column=summary.columns[position],
        kind="far",
        n_rows=n_oob,
        total_rows=total_rows,
        ctx_low=float(summary.ctx_low[position]),
        ctx_high=float(summary.ctx_high[position]),
        position=position,
    )


def _unique_values(series: pd.Series) -> tuple[Any, ...]:
    """Returns deterministically sorted distinct values from a non-NA Series."""
    items = [
        v.item() if isinstance(v, np.generic) else v for v in pd.unique(series)
    ]
    try:
        return tuple(sorted(items))
    except TypeError:
        return tuple(sorted(items, key=lambda v: (type(v).__name__, repr(v))))


def _format_values(values: Sequence[Any]) -> str:
    """Formats up to ``MAX_LISTED_VALUES`` values plus ``(+N more)``."""
    shown = ", ".join(repr(v) for v in values[:MAX_LISTED_VALUES])
    extra = len(values) - MAX_LISTED_VALUES
    return f"[{shown}] (+{extra} more)" if extra > 0 else f"[{shown}]"


def _emit_or_collect(
    findings: list[_Finding],
    state: list[_Finding] | Literal[False] | None,
) -> None:
    if not findings:
        return
    if isinstance(state, list):
        state.extend(findings)
    elif state is not False:
        _emit(findings)


def _emit(findings: Sequence[_Finding]) -> None:
    """Formats and issues one combined :class:`~lazy.LazyWarning`."""
    grouped: dict[str, dict[_FindingKind, _Finding]] = {}
    for f in sorted(
        findings, key=lambda x: (x.position is None, x.position or 0)
    ):
        grouped.setdefault(f.column, {})[f.kind] = f

    clauses: list[str] = []
    for col, by_kind in grouped.items():
        parts: list[str] = []
        if "nominal" in by_kind:
            f = by_kind["nominal"]
            parts.append(
                f"unseen categories {_format_values(f.values)}"
                f" ({f.n_rows}/{f.total_rows} rows; read as missing)"
            )
        if "nominal_ignored" in by_kind:
            f = by_kind["nominal_ignored"]
            parts.append(
                f"unseen categories {_format_values(f.values)}"
                f" ({f.n_rows}/{f.total_rows} rows;"
                " ignored by table encoding)"
            )
        ord_parts: list[str] = []
        if "ordered_end" in by_kind:
            f = by_kind["ordered_end"]
            ord_parts.append(
                f"ordered categories absent from context"
                f" {_format_values(f.values)}"
                f" ({f.n_rows}/{f.total_rows} rows;"
                " read as one step past the end)"
            )
        if "ordered_interior" in by_kind:
            f = by_kind["ordered_interior"]
            lead = (
                "interior categories"
                if ord_parts
                else "ordered categories absent from context"
            )
            ord_parts.append(
                f"{lead} {_format_values(f.values)}"
                f" ({f.n_rows}/{f.total_rows} rows; read as missing)"
            )
        if "ordered_undeclared" in by_kind:
            f = by_kind["ordered_undeclared"]
            lead = (
                "outside declared order"
                if ord_parts
                else "categories outside declared order"
            )
            ord_parts.append(
                f"{lead} {_format_values(f.values)}"
                f" ({f.n_rows}/{f.total_rows} rows; read as missing)"
            )
        if len(ord_parts) == 1:
            parts.append(ord_parts[0])
        elif len(ord_parts) == 2:
            parts.append(f"{ord_parts[0]} and {ord_parts[1]}")
        elif len(ord_parts) > 2:
            parts.append(f"{', '.join(ord_parts[:-1])} and {ord_parts[-1]}")
        ord_ignored_parts: list[str] = []
        if "ordered_absent_ignored" in by_kind:
            f = by_kind["ordered_absent_ignored"]
            ord_ignored_parts.append(
                f"ordered categories absent from context"
                f" {_format_values(f.values)}"
                f" ({f.n_rows}/{f.total_rows} rows;"
                " ignored by table encoding)"
            )
        if "ordered_undeclared_ignored" in by_kind:
            f = by_kind["ordered_undeclared_ignored"]
            lead = (
                "outside declared order"
                if ord_ignored_parts
                else "categories outside declared order"
            )
            ord_ignored_parts.append(
                f"{lead} {_format_values(f.values)}"
                f" ({f.n_rows}/{f.total_rows} rows;"
                " ignored by table encoding)"
            )
        if ord_ignored_parts:
            parts.append(" and ".join(ord_ignored_parts))
        if "far" in by_kind:
            f = by_kind["far"]
            parts.append(
                "values far outside context range"
                f" [{f.ctx_low:.4g}, {f.ctx_high:.4g}]"
                f" ({f.n_rows}/{f.total_rows} rows)"
            )
        clauses.append(f"{col!r}: {'; '.join(parts)}")

    _warnings.warn(
        "Input values outside the fitted context: " + "; ".join(clauses),
        _warnings.LazyWarning,
    )
