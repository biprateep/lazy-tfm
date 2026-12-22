# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Warnings for predict-time values outside the fitted context.

At ``fit`` time, :func:`fit_summary` stores compact 1-D float64 bounds for
numeric columns (``[min - k * span, max + k * span]`` with ``k = 20.0``,
calibrated offline on CTR23 and TabArena) and the fit-time declared categories
of ordered ``pd.Categorical`` columns (without altering the codes produced by
:mod:`lazy._inputs`). No raw training data is retained.

At predict time, a single combined :class:`~lazy.LazyWarning` is emitted per
public call, covering unseen nominal categories, declared-but-absent or
undeclared levels of ordered ``pd.Categorical`` columns, and numeric values
far outside the context range. Nested wrapper calls and internal
interpretability calls suppress duplicates via :func:`suppress`, and
:class:`~lazy.pipeline.LazyPipeline` combines transformer and estimator
findings into one warning via :func:`collect`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
import contextvars
import dataclasses
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy import _warnings

# Calibrated on all 86 cached CTR23 (35) and TabArena (51) fold-0 splits:
# ordinary random-split dataset warning rate 2.33% at full context (<= 5%
# budget) and 8.14% at 200 rows (<= 10% budget), with 99.42% (full) and
# 99.95% (200 rows) column-level unit-error (x1000) sensitivity.
FAR_RANGE_FACTOR: float = 20.0
MAX_LISTED_VALUES: int = 5

_FindingKind = Literal["nominal", "ordered_absent", "ordered_undeclared", "far"]

_SUPPRESSED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_UNSEEN_SUPPRESSED", default=False
)
_COLLECTOR: contextvars.ContextVar[list[_Finding] | None] = (
    contextvars.ContextVar("_UNSEEN_COLLECTOR", default=None)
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
            ``-inf`` disables checking for that column.
        upper: Upper far-outside bound per column, shape (n_features,).
            ``+inf`` disables checking for that column.
        ctx_low: Fitted context minimum per active column, shape (n_features,).
            ``nan`` for unchecked columns.
        ctx_high: Fitted context maximum per active column, shape (n_features,).
            ``nan`` for unchecked columns.
        active_indices: Column positions with at least one finite bound,
            shape (n_active,).
        ordered_categories: Fit-time declared ``dtype.categories`` for each
            ordered ``pd.Categorical`` column, keyed by fit position.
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
    return _SUPPRESSED.get()


@contextlib.contextmanager
def suppress() -> Iterator[None]:
    """Suppresses unseen/far-outside checks and warnings in this block."""
    token = _SUPPRESSED.set(True)
    try:
        yield
    finally:
        _SUPPRESSED.reset(token)


@contextlib.contextmanager
def collect() -> Iterator[None]:
    """Combines findings across steps into one :class:`~lazy.LazyWarning`.

    If checks are suppressed or an outer ``collect()`` block is already active,
    this block is a no-op so the outermost public call emits the single warning.
    """
    if _SUPPRESSED.get() or _COLLECTOR.get() is not None:
        yield
        return
    bucket: list[_Finding] = []
    token = _COLLECTOR.set(bucket)
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        _COLLECTOR.reset(token)
        if succeeded and bucket:
            _emit(bucket)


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
        is_categorical: Nominal categorical mask from
            :func:`lazy._inputs.categorical_mask`, shape (n_features,).
        categories: Present categories per column from
            :func:`lazy._inputs.fit_categories`.
        named: Whether column names came from the input.
        numeric_values: Pre-converted float64 matrix matching ``frame`` when
            already computed by :func:`lazy._inputs.numeric_frame`, shape
            (n_samples, n_features). When ``None``, columns without categories
            are converted individually and non-numeric/item columns are skipped.

    Returns:
        A pickle-safe :class:`ContextSummary` retaining no raw training rows.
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
        series = frame.iloc[:, pos]
        dtype = series.dtype
        if isinstance(dtype, pd.CategoricalDtype) and dtype.ordered:
            # Ordered columns warn under items 2/3, never item 4.
            ordered_categories[pos] = dtype.categories.copy()
            continue
        if bool(is_categorical[pos]) or categories[pos] is not None:
            continue
        if numeric_values is not None:
            col = numeric_values[:, pos]
        else:
            if pd.api.types.is_bool_dtype(dtype):
                col = series.to_numpy(dtype=np.float64, na_value=np.nan)
            else:
                try:
                    col = series.to_numpy(dtype=np.float64, na_value=np.nan)
                except (TypeError, ValueError):
                    continue
            if np.isinf(col).any():
                continue
        lo, hi, cmin, cmax = _column_bounds(col)
        lower[pos] = lo
        upper[pos] = hi
        ctx_low[pos] = cmin
        ctx_high[pos] = cmax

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


def _column_bounds(
    col: npt.NDArray[np.float64],
) -> tuple[float, float, float, float]:
    """Computes ``[min - k * span, max + k * span]``, skipping constant/NaN."""
    if col.size == 0:
        return (-np.inf, np.inf, np.nan, np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        cmin = float(np.min(col))
        cmax = float(np.max(col))
        if np.isnan(cmin) or np.isnan(cmax):
            cmin = float(np.fmin.reduce(col))
            cmax = float(np.fmax.reduce(col))
        if not (np.isfinite(cmin) and np.isfinite(cmax)):
            return (-np.inf, np.inf, np.nan, np.nan)
        span = cmax - cmin
        if not np.isfinite(span) or span <= 0.0:
            return (-np.inf, np.inf, np.nan, np.nan)
        lo = cmin - FAR_RANGE_FACTOR * span
        hi = cmax + FAR_RANGE_FACTOR * span
    if not np.isfinite(lo):
        lo = -np.inf
    if not np.isfinite(hi):
        hi = np.inf
    return (lo, hi, cmin, cmax)


def check_numeric_result(
    frame: pd.DataFrame,
    result: pd.DataFrame | npt.NDArray[np.float64],
    categories: Sequence[pd.Index | None],
    summary: ContextSummary,
    unseen_cats: Sequence[tuple[int, npt.NDArray[np.bool_]]],
    minmax: Sequence[npt.NDArray[np.float64]] | None = None,
) -> None:
    """Checks unseen categories and far-outside numeric values after coercion.

    Args:
        frame: Aligned raw predict-time DataFrame, shape (n_rows, n_features).
        result: Coerced float64 DataFrame or array from
            :func:`lazy._inputs.numeric_frame`, shape (n_rows, n_features).
        categories: Fit-time present categories per column.
        summary: Fit-time :class:`ContextSummary`.
        unseen_cats: Pairs ``(position, neg_mask)`` recorded during
            :func:`lazy._inputs.numeric_frame` where ``codes < 0``.
        minmax: Optional ``[col_min, col_max]`` arrays computed by
            :func:`lazy._inputs.numeric_frame` during its infinity check,
            avoiding a second scan over ``result`` on clean tables.
    """
    if _SUPPRESSED.get():
        return
    # Fast path for clean tables: no allocations or pandas BlockManager access.
    if not unseen_cats and minmax is not None and len(minmax) == 2:
        if not summary.active_indices.size:
            return
        cmin, cmax = minmax
        if not ((cmin < summary.lower).any() or (cmax > summary.upper).any()):
            return
    n_rows = frame.shape[0]
    if n_rows == 0:
        return
    findings: list[_Finding] = []
    for pos, neg in unseen_cats:
        findings.extend(
            _category_findings(
                frame.iloc[:, pos],
                neg,
                summary.columns[pos],
                n_rows,
                summary.ordered_categories.get(pos),
                position=pos,
            )
        )
    del categories  # Retained for signature symmetry with check_raw_frame.
    if summary.active_indices.size:
        values = (
            result.to_numpy(dtype=np.float64, copy=False)
            if isinstance(result, pd.DataFrame)
            else result
        )
        findings.extend(
            _numeric_findings(values, summary, skip_inf=False, minmax=minmax)
        )
    _emit_or_collect(findings)


def check_raw_frame(
    frame: pd.DataFrame,
    categories: Sequence[pd.Index | None],
    summary: ContextSummary,
) -> None:
    """Checks raw input columns without converting non-numeric item columns.

    Used by wrappers with ``_numeric_features = False`` (such as
    ``LazyEnsembleModel`` and ``CalibratedClassifier``) and auto-pipeline
    ``LazyModel`` fits so reduced/embedding columns are never checked.

    Args:
        frame: Aligned raw predict-time DataFrame, shape (n_rows, n_features).
        categories: Fit-time present categories per column.
        summary: Fit-time :class:`ContextSummary`.
    """
    if _SUPPRESSED.get():
        return
    n_rows = frame.shape[0]
    if n_rows == 0:
        return
    findings: list[_Finding] = []
    for pos, found in enumerate(categories):
        if found is None:
            continue
        series = frame.iloc[:, pos]
        codes = found.get_indexer(pd.Index(series))
        neg = codes < 0
        if neg.any():
            findings.extend(
                _category_findings(
                    series,
                    neg,
                    summary.columns[pos],
                    n_rows,
                    summary.ordered_categories.get(pos),
                    position=pos,
                )
            )
    active = summary.active_indices
    if active.size:
        lower = summary.lower
        upper = summary.upper
        for pos in active:
            series = frame.iloc[:, int(pos)]
            try:
                col = series.to_numpy(dtype=np.float64, na_value=np.nan)
            except (TypeError, ValueError):
                continue
            finding = _check_column_bounds(
                col,
                float(lower[pos]),
                float(upper[pos]),
                float(summary.ctx_low[pos]),
                float(summary.ctx_high[pos]),
                summary.columns[int(pos)],
                n_rows,
                position=int(pos),
                skip_inf=True,
            )
            if finding is not None:
                findings.append(finding)
    _emit_or_collect(findings)


def check_kept_categoricals(
    entries: Sequence[
        tuple[str, pd.Series, pd.CategoricalDtype, pd.Series | None]
    ],
) -> None:
    """Checks pass-through categoricals inside ``Tabularizer._kept``.

    For nominal columns, reports values absent from ``dtype.categories``. For
    ordered columns, reports only values outside ``dtype.categories`` (item 3,
    which ``_kept`` replaces with ``NaN``); declared-but-absent levels (item 2)
    remain intact for the downstream estimator.

    Args:
        entries: Tuples ``(column_name, series, fit_dtype, known_mask)`` where
            ``known_mask`` is computed via ``series.isin(dtype.categories)`` if
            ``None``.
    """
    if _SUPPRESSED.get() or not entries:
        return
    findings: list[_Finding] = []
    for name, series, dtype, known_mask in entries:
        n_rows = len(series)
        if n_rows == 0:
            continue
        known = (
            known_mask
            if known_mask is not None
            else series.isin(dtype.categories)
        )
        neg = (~known).to_numpy(dtype=bool, copy=False)
        if not neg.any():
            continue
        sub = series.iloc[np.flatnonzero(neg)]
        not_na = ~pd.isna(sub).to_numpy(dtype=bool, copy=False)
        if not not_na.any():
            continue
        unseen_vals = _unique_values(sub.iloc[np.flatnonzero(not_na)])
        kind: _FindingKind = (
            "ordered_undeclared" if dtype.ordered else "nominal"
        )
        findings.append(
            _Finding(
                column=str(name),
                kind=kind,
                n_rows=int(not_na.sum()),
                total_rows=n_rows,
                values=unseen_vals,
            )
        )
    _emit_or_collect(findings)


def _category_findings(
    series: pd.Series,
    neg: npt.NDArray[np.bool_],
    col_name: str,
    total_rows: int,
    declared_order: pd.Index | None,
    *,
    position: int,
) -> list[_Finding]:
    """Extracts non-missing unseen categories, split for ordered columns."""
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
    is_absent = decl_codes >= 0
    is_undeclared = ~is_absent
    out: list[_Finding] = []
    if is_absent.any():
        out.append(
            _Finding(
                column=col_name,
                kind="ordered_absent",
                n_rows=int(is_absent.sum()),
                total_rows=total_rows,
                values=_unique_values(unseen.iloc[np.flatnonzero(is_absent)]),
                position=position,
            )
        )
    if is_undeclared.any():
        out.append(
            _Finding(
                column=col_name,
                kind="ordered_undeclared",
                n_rows=int(is_undeclared.sum()),
                total_rows=total_rows,
                values=_unique_values(
                    unseen.iloc[np.flatnonzero(is_undeclared)]
                ),
                position=position,
            )
        )
    return out


def _numeric_findings(
    values: npt.NDArray[np.float64],
    summary: ContextSummary,
    *,
    skip_inf: bool,
    minmax: Sequence[npt.NDArray[np.float64]] | None = None,
) -> list[_Finding]:
    """Checks active numeric columns, short-circuiting on clean tables."""
    active = summary.active_indices
    n_rows, n_cols = values.shape
    if active.size == 0 or n_rows == 0:
        return []
    lower = summary.lower
    upper = summary.upper
    if minmax is not None and len(minmax) == 2:
        cmin, cmax = minmax
        with np.errstate(invalid="ignore"):
            bad = np.flatnonzero((cmin < lower) | (cmax > upper))
        if bad.size == 0:
            return []
        findings: list[_Finding] = []
        for pos in bad:
            idx = int(pos)
            finding = _check_column_bounds(
                values[:, idx],
                float(lower[idx]),
                float(upper[idx]),
                float(summary.ctx_low[idx]),
                float(summary.ctx_high[idx]),
                summary.columns[idx],
                n_rows,
                position=idx,
                skip_inf=skip_inf,
            )
            if finding is not None:
                findings.append(finding)
        return findings
    if active.size == n_cols:
        with np.errstate(invalid="ignore"):
            cmin = values.min(axis=0)
            cmax = values.max(axis=0)
        nan_cols = np.flatnonzero(np.isnan(cmin))
        if nan_cols.size:
            sub = values[:, nan_cols]
            cmin = cmin.copy()
            cmax = cmax.copy()
            cmin[nan_cols] = np.fmin.reduce(sub, axis=0)
            cmax[nan_cols] = np.fmax.reduce(sub, axis=0)
        with np.errstate(invalid="ignore"):
            bad = np.flatnonzero((cmin < lower) | (cmax > upper))
        if bad.size == 0:
            return []
        findings = []
        for pos in bad:
            idx = int(pos)
            finding = _check_column_bounds(
                values[:, idx],
                float(lower[idx]),
                float(upper[idx]),
                float(summary.ctx_low[idx]),
                float(summary.ctx_high[idx]),
                summary.columns[idx],
                n_rows,
                position=idx,
                skip_inf=skip_inf,
            )
            if finding is not None:
                findings.append(finding)
        return findings

    findings = []
    for pos in active:
        idx = int(pos)
        finding = _check_column_bounds(
            values[:, idx],
            float(lower[idx]),
            float(upper[idx]),
            float(summary.ctx_low[idx]),
            float(summary.ctx_high[idx]),
            summary.columns[idx],
            n_rows,
            position=idx,
            skip_inf=skip_inf,
        )
        if finding is not None:
            findings.append(finding)
    return findings


def _check_column_bounds(
    col: npt.NDArray[np.float64],
    lo: float,
    hi: float,
    ctx_lo: float,
    ctx_hi: float,
    col_name: str,
    total_rows: int,
    *,
    position: int,
    skip_inf: bool,
) -> _Finding | None:
    """Checks one float64 column against ``[lo, hi]`` with lazy allocation."""
    if col.size == 0:
        return None
    with np.errstate(invalid="ignore"):
        cmin = float(col.min())
        cmax = float(col.max())
        if np.isnan(cmin) or np.isnan(cmax):
            cmin = float(np.fmin.reduce(col))
            cmax = float(np.fmax.reduce(col))
        if not (cmin < lo or cmax > hi):
            return None
        oob = (col < lo) | (col > hi)
        if skip_inf:
            oob &= np.isfinite(col)
    n_oob = int(oob.sum())
    if n_oob == 0:
        return None
    return _Finding(
        column=col_name,
        kind="far",
        n_rows=n_oob,
        total_rows=total_rows,
        ctx_low=ctx_lo,
        ctx_high=ctx_hi,
        position=position,
    )


def _unique_values(series: pd.Series) -> tuple[Any, ...]:
    """Returns deterministically sorted distinct values from a non-NA Series."""
    raw = pd.unique(series)
    items = [v.item() if isinstance(v, np.generic) else v for v in raw]
    try:
        ordered = sorted(items)
    except TypeError:
        ordered = sorted(items, key=lambda v: (type(v).__name__, repr(v)))
    return tuple(ordered)


def _format_values(values: Sequence[Any]) -> str:
    """Formats up to ``MAX_LISTED_VALUES`` values plus ``(+N more)``."""
    shown = ", ".join(repr(v) for v in values[:MAX_LISTED_VALUES])
    extra = len(values) - MAX_LISTED_VALUES
    if extra > 0:
        return f"[{shown}] (+{extra} more)"
    return f"[{shown}]"


def _emit_or_collect(findings: list[_Finding]) -> None:
    if not findings:
        return
    bucket = _COLLECTOR.get()
    if bucket is not None:
        bucket.extend(findings)
        return
    _emit(findings)


def _normalize_col_key(name: str, known: set[str]) -> str:
    """Merges ``Tabularizer``'s ``remainder__<col>`` with raw ``<col>``."""
    prefix = "remainder__"
    if name.startswith(prefix) and name[len(prefix) :] in known:
        return name[len(prefix) :]
    return name


def _emit(findings: Sequence[_Finding]) -> None:
    """Formats and issues one combined :class:`~lazy.LazyWarning`."""
    raw_names = {f.column for f in findings}
    ordered_findings = sorted(
        enumerate(findings),
        key=lambda item: (
            item[1].position is None,
            item[1].position if item[1].position is not None else item[0],
            item[0],
        ),
    )
    grouped: dict[str, dict[_FindingKind, _Finding]] = {}
    order: list[str] = []
    for _, f in ordered_findings:
        key = _normalize_col_key(f.column, raw_names)
        if key not in grouped:
            grouped[key] = {}
            order.append(key)
        slot = grouped[key]
        if f.kind not in slot:
            slot[f.kind] = f
            continue
        prev = slot[f.kind]
        merged_vals = tuple(dict.fromkeys((*prev.values, *f.values)))
        slot[f.kind] = dataclasses.replace(
            prev,
            n_rows=max(prev.n_rows, f.n_rows),
            values=merged_vals,
        )

    clauses: list[str] = []
    for col in order:
        by_kind = grouped[col]
        parts: list[str] = []
        if "nominal" in by_kind:
            f = by_kind["nominal"]
            parts.append(
                f"unseen categories {_format_values(f.values)}"
                f" ({f.n_rows}/{f.total_rows} rows; read as missing)"
            )
        ord_parts: list[str] = []
        if "ordered_absent" in by_kind:
            f = by_kind["ordered_absent"]
            ord_parts.append(
                f"ordered categories absent from context"
                f" {_format_values(f.values)}"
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
        if ord_parts:
            parts.append(" and ".join(ord_parts))
        if "far" in by_kind:
            f = by_kind["far"]
            parts.append(
                "values far outside context range"
                f" [{f.ctx_low:.4g}, {f.ctx_high:.4g}]"
                f" ({f.n_rows}/{f.total_rows} rows)"
            )
        clauses.append(f"{col!r}: {'; '.join(parts)}")

    message = "Input values outside the fitted context: " + "; ".join(clauses)
    _warnings.warn(message, _warnings.LazyWarning)
