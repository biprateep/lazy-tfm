# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Internal representation and validation for irregular time series.

A long DataFrame cell with columns ``('time', 'channel', 'value')`` encodes
an irregularly sampled multi-channel series whose channels may be observed
at different times. This module validates those frames early, converts both
irregular frames and regular 1-D/2-D arrays or wide DataFrames into one
``(values, times, mask)`` layout, and pads batches into
``(n, n_channels, length)`` arrays (or torch tensors).
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import datetime
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy import _typing
from lazy import _warnings
from lazy.encoders import _base

IRREGULAR_COLUMNS: tuple[str, str, str] = ("time", "channel", "value")
"""Required columns of an irregular long-format time-series DataFrame."""

_IRREGULAR_COLUMN_SET: frozenset[str] = frozenset(IRREGULAR_COLUMNS)
_UNIT_SCALES: dict[str, float] = {
    "s": 1.0,
    "ms": 1e3,
    "us": 1e6,
    "ns": 1e9,
}
_TimeUnit = Literal["numeric", "seconds"]


@dataclasses.dataclass(frozen=True)
class IrregularSeries:
    """One time series in ``(values, times, mask)`` channel-major layout.

    Attributes:
        values: Float64 values, shape ``(n_channels, longest)``, ``NaN`` where
            ``~mask``.
        times: Float64 times relative to the item's earliest observed
            timestamp ``t0`` (``0.0`` at ``t0``), in ``time_unit`` units,
            shape ``(n_channels, longest)``, ``NaN`` where ``~mask``.
        mask: Boolean mask of observed entries, shape
            ``(n_channels, longest)``.
        channels: Channel identifiers in row order, length ``n_channels``.
        span: Non-negative float64 duration ``t_max - t_min`` across observed
            entries, in ``time_unit`` units.
        time_unit: ``"numeric"`` for numeric/index times or ``"seconds"`` for
            datetime and timedelta timestamps.
    """

    values: _typing.FloatArray
    times: _typing.FloatArray
    mask: _typing.BoolArray
    channels: tuple[Any, ...]
    span: float
    time_unit: _TimeUnit


@dataclasses.dataclass(frozen=True)
class IrregularBatch:
    """A padded batch of irregular time series for vectorized or torch ops.

    Missing items stay in place with an all-``False`` mask row, ``NaN``
    values and times, and a ``NaN`` entry in ``spans``.

    Attributes:
        values: Float64 values, shape ``(n, n_channels, length)``, ``NaN``
            where ``~mask``.
        times: Float64 relative times in ``time_unit`` units, shape
            ``(n, n_channels, length)``, ``NaN`` where ``~mask``.
        mask: Boolean mask of observed entries, shape
            ``(n, n_channels, length)``.
        channels: Fixed channel vocabulary, length ``n_channels``.
        spans: Non-negative float64 durations in ``time_unit`` units, shape
            ``(n,)``, with ``NaN`` for missing items.
        time_unit: ``"numeric"`` for numeric/index times or ``"seconds"`` for
            datetime and timedelta timestamps.
    """

    values: _typing.FloatArray
    times: _typing.FloatArray
    mask: _typing.BoolArray
    channels: tuple[Any, ...]
    spans: _typing.FloatArray
    time_unit: _TimeUnit

    def as_tensors(
        self,
        *,
        device: Any = None,
        dtype: Any = None,
    ) -> tuple[Any, Any, Any]:
        """Converts ``(values, times, mask)`` to torch tensors.

        Note that ``float16`` and ``bfloat16`` can overflow or lose precision
        on large ``"seconds"`` spans, and ``times`` narrower than ``float64``
        (including ``float32``) can shift grid-endpoint boundaries relative
        to ``1e-12``. CPU tensors with ``dtype=None`` or ``torch.float64``
        share memory with the batch's NumPy buffers.

        Args:
            device: Optional target torch device.
            dtype: Optional floating-point torch dtype for ``values`` and
                ``times``; defaults to ``torch.float64``.

        Returns:
            Tuple ``(values_t, times_t, mask_t)``, each of shape
            ``(n, n_channels, length)``; ``values_t`` and ``times_t`` have
            dtype ``dtype``, and ``mask_t`` has dtype ``torch.bool``.

        Raises:
            ValueError: If ``dtype`` is not a floating-point torch dtype.
        """
        import torch  # noqa: PLC0415 - optional heavy dependency.

        target_dtype = torch.float64 if dtype is None else dtype
        if not (
            isinstance(target_dtype, torch.dtype)
            and target_dtype.is_floating_point
        ):
            raise ValueError(
                f"dtype must be a floating-point torch dtype; got {dtype!r}"
            )
        return (
            torch.as_tensor(self.values, dtype=target_dtype, device=device),
            torch.as_tensor(self.times, dtype=target_dtype, device=device),
            torch.as_tensor(self.mask, dtype=torch.bool, device=device),
        )


@dataclasses.dataclass(frozen=True)
class _ParsedTimes:
    """Pre-shift timestamp array with unit metadata."""

    raw: _typing.IntArray | _typing.FloatArray
    unit: _TimeUnit
    scale: float
    kind: Literal["int64", "float64"]


def _empty_buffers(
    shape: tuple[int, ...],
) -> tuple[_typing.FloatArray, _typing.FloatArray, _typing.BoolArray]:
    """Allocates unpopulated ``(values, times, mask)`` arrays of ``shape``."""
    return (
        np.full(shape, np.nan, dtype=np.float64),
        np.full(shape, np.nan, dtype=np.float64),
        np.zeros(shape, dtype=bool),
    )


def _normalize_channel(raw: Any, *, source: str) -> Any:
    """Unboxes NumPy scalars and validates non-missing hashable labels."""
    label = raw.item() if isinstance(raw, np.generic) else raw
    if pd.api.types.is_scalar(label) and bool(pd.isna(label)):
        raise ValueError(
            f"{source} in an irregular time series contains missing identifiers"
        )
    try:
        hash(label)
    except TypeError as error:
        raise ValueError(
            f"{source} in an irregular time series must contain hashable "
            f"identifiers; got {type(label).__name__}"
        ) from error
    return label


def _validated_channels(
    channels: Sequence[Any], *, source: str = "channel vocabulary"
) -> tuple[Any, ...]:
    """Validates a non-empty, hashable, non-missing, unique channel list."""
    if isinstance(channels, (str, bytes)):
        raise ValueError(
            f"{source} must be a sequence of identifiers, not "
            f"{type(channels).__name__}"
        )
    resolved = tuple(_normalize_channel(c, source=source) for c in channels)
    if not resolved:
        raise ValueError(f"{source} must not be empty")
    seen: set[Any] = set()
    dupes: list[str] = []
    for label in resolved:
        if label in seen:
            dupes.append(repr(label))
        else:
            seen.add(label)
    if dupes:
        raise ValueError(
            f"{source} contains duplicate identifier(s): "
            f"{', '.join(sorted(set(dupes)))}"
        )
    return resolved


def _sort_channels(labels: Sequence[Any], *, source: str) -> tuple[Any, ...]:
    """Deduplicates and deterministically sorts channel identifiers."""
    unique = list(dict.fromkeys(labels))
    try:
        return tuple(sorted(unique))
    except TypeError as error:
        types = sorted({type(c).__name__ for c in unique})
        raise ValueError(
            f"{source} identifiers must be mutually comparable; got {types}"
        ) from error


def _filter_known_channels(
    obs_unique: Sequence[Any],
    unique_labels: Sequence[Any],
    codes: npt.NDArray[np.intp],
    observed: _typing.BoolArray,
    target: tuple[Any, ...],
    *,
    source: str,
) -> tuple[_typing.BoolArray, tuple[str, ...]]:
    """Drops finite rows in unknown channels; errors if no known row remains."""
    known = set(target)
    unknown = sorted({repr(c) for c in obs_unique if c not in known})
    if not unknown:
        return observed, ()
    known_mask = np.array([ch in known for ch in unique_labels], dtype=bool)
    keep = observed & known_mask[codes]
    if not bool(keep.any()):
        raise ValueError(
            f"unknown channel(s) in {source}: {', '.join(unknown)}; "
            f"expected one of {target}"
        )
    return keep, tuple(unknown)


def warn_unknown_channels(
    dropped_by_row: Sequence[tuple[str, ...]],
    *,
    channels: tuple[Any, ...],
    n_rows: int,
) -> None:
    """Emits one :class:`~lazy.LazyWarning` for dropped unknown channels.

    Args:
        dropped_by_row: Per-row tuples of formatted unknown channel labels
            dropped from irregular series with at least one known observation.
        channels: Expected ordered channel vocabulary.
        n_rows: Total number of items processed in the call.
    """
    if not dropped_by_row:
        return
    seen_labels: set[str] = set()
    for row in dropped_by_row:
        seen_labels.update(row)
    labels = ", ".join(sorted(seen_labels))
    _warnings.warn(
        f"dropped unknown channel(s) {labels} in {len(dropped_by_row)} of "
        f"{n_rows} irregular series; expected one of {channels}",
        _warnings.LazyWarning,
    )


def looks_like_irregular_frame(item: Any) -> bool:
    """Whether ``item`` shares at least two names with irregular columns."""
    return (
        isinstance(item, pd.DataFrame)
        and len(_IRREGULAR_COLUMN_SET.intersection(item.columns)) >= 2
    )


def validate_irregular_frame(frame: pd.DataFrame) -> None:
    """Validates that ``frame`` has exactly columns ``(time, channel, value)``.

    Args:
        frame: Candidate irregular long-format DataFrame.

    Raises:
        ValueError: If columns are duplicated, missing, or unexpected.
    """
    if frame.columns.has_duplicates:
        dupes = sorted(
            {repr(c) for c in frame.columns[frame.columns.duplicated()]}
        )
        raise ValueError(
            "irregular time series DataFrame has duplicate column(s) "
            f"{', '.join(dupes)}; expected exactly {IRREGULAR_COLUMNS}"
        )
    missing = [col for col in IRREGULAR_COLUMNS if col not in frame.columns]
    extra = [col for col in frame.columns if col not in _IRREGULAR_COLUMN_SET]
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing {tuple(missing)}")
        if extra:
            parts.append(f"unexpected {tuple(extra)}")
        raise ValueError(
            "irregular time series DataFrame must have exactly columns "
            f"{IRREGULAR_COLUMNS}; "
            + " and ".join(parts)
            + "; if this is a regular wide time series, rename its columns"
            " or pass frame.to_numpy()"
        )


def _index_to_int64_seconds(
    index: pd.DatetimeIndex | pd.TimedeltaIndex,
) -> _ParsedTimes:
    """Converts a datetime or timedelta index to int64 with unit scale."""
    unit = getattr(index, "unit", "ns")
    raw_i64 = index.to_numpy().view(np.int64)
    return _ParsedTimes(
        raw=raw_i64, unit="seconds", scale=_UNIT_SCALES[unit], kind="int64"
    )


def _parse_times(series: pd.Series) -> _ParsedTimes:
    """Validates ``'time'`` column as numeric, datetime, or timedelta."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        raise ValueError(
            "column 'time' in an irregular time series must be numeric, "
            "datetime, or timedelta, not boolean"
        )
    if pd.api.types.is_datetime64_any_dtype(dtype):
        if bool(series.isna().any()):
            raise ValueError(
                "column 'time' in an irregular time series contains missing "
                "timestamps (NaT)"
            )
        index = pd.DatetimeIndex(series)
        if index.tz is not None:
            index = index.tz_convert("UTC").tz_localize(None)
        return _index_to_int64_seconds(index)
    if pd.api.types.is_timedelta64_dtype(dtype):
        if bool(series.isna().any()):
            raise ValueError(
                "column 'time' in an irregular time series contains missing "
                "timestamps (NaT)"
            )
        return _index_to_int64_seconds(pd.TimedeltaIndex(series))
    if pd.api.types.is_complex_dtype(dtype):
        raise ValueError(
            "column 'time' in an irregular time series must be real numeric, "
            "datetime, or timedelta, not complex"
        )
    if pd.api.types.is_unsigned_integer_dtype(dtype):
        if bool(series.isna().any()):
            raise ValueError(
                "column 'time' in an irregular time series must contain only "
                "finite values"
            )
        return _ParsedTimes(
            raw=series.to_numpy(dtype=np.float64),
            unit="numeric",
            scale=1.0,
            kind="float64",
        )
    if pd.api.types.is_integer_dtype(dtype):
        if bool(series.isna().any()):
            raise ValueError(
                "column 'time' in an irregular time series must contain only "
                "finite values"
            )
        return _ParsedTimes(
            raw=series.to_numpy(dtype=np.int64),
            unit="numeric",
            scale=1.0,
            kind="int64",
        )
    if pd.api.types.is_numeric_dtype(dtype):
        times = series.to_numpy(dtype=np.float64, na_value=np.nan)
        if not bool(np.isfinite(times).all()):
            raise ValueError(
                "column 'time' in an irregular time series must contain only "
                "finite values"
            )
        return _ParsedTimes(
            raw=times, unit="numeric", scale=1.0, kind="float64"
        )
    if pd.api.types.is_object_dtype(dtype):
        raw_vals = series.tolist()
        if any(
            isinstance(val, (pd.Timestamp, datetime.datetime))
            for val in raw_vals
        ):
            raise ValueError(
                "column 'time' in an irregular time series mixes time zones "
                "or datetime objects; convert to one time zone first"
            )
        if any(isinstance(val, (bool, np.bool_)) for val in raw_vals):
            raise ValueError(
                "column 'time' in an irregular time series must contain only "
                "real numbers"
            )
        try:
            times = pd.to_numeric(series, errors="raise").to_numpy(
                dtype=np.float64, na_value=np.nan
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                "column 'time' in an irregular time series must contain only "
                "real numbers"
            ) from error
        if not bool(np.isfinite(times).all()):
            raise ValueError(
                "column 'time' in an irregular time series must contain only "
                "finite values"
            )
        return _ParsedTimes(
            raw=times, unit="numeric", scale=1.0, kind="float64"
        )
    raise ValueError(
        "column 'time' in an irregular time series must be numeric, datetime, "
        f"or timedelta; got dtype {dtype}"
    )


def _parse_values(series: pd.Series) -> _typing.FloatArray:
    """Validates and converts ``'value'`` to a 1-D float64 array."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        raise ValueError(
            "column 'value' in an irregular time series must be real numeric, "
            "not boolean"
        )
    if pd.api.types.is_complex_dtype(dtype):
        raise ValueError(
            "column 'value' in an irregular time series must be real numeric, "
            "not complex"
        )
    if pd.api.types.is_numeric_dtype(dtype):
        return series.to_numpy(dtype=np.float64, na_value=np.nan)
    if pd.api.types.is_object_dtype(dtype):
        if any(isinstance(val, (bool, np.bool_)) for val in series.tolist()):
            raise ValueError(
                "column 'value' in an irregular time series must contain only "
                "real numbers"
            )
        try:
            return pd.to_numeric(series, errors="raise").to_numpy(
                dtype=np.float64, na_value=np.nan
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                "column 'value' in an irregular time series must contain only "
                "real numbers"
            ) from error
    raise ValueError(
        "column 'value' in an irregular time series must be real numeric; "
        f"got dtype {dtype}"
    )


def _parse_channels(
    series: pd.Series,
) -> tuple[npt.NDArray[np.intp], list[Any]]:
    """Factorizes ``'channel'`` and validates non-missing hashable labels."""
    if bool(series.isna().any()):
        raise ValueError(
            "column 'channel' in an irregular time series contains missing "
            "identifiers"
        )
    try:
        codes, uniques = pd.factorize(series, sort=False)
    except TypeError as error:
        raise ValueError(
            "column 'channel' in an irregular time series must contain "
            "hashable identifiers"
        ) from error
    unique_labels = [
        _normalize_channel(label, source="column 'channel'")
        for label in uniques.tolist()
    ]
    return np.asarray(codes, dtype=np.intp), unique_labels


def _relative_times(
    parsed: _ParsedTimes, observed: _typing.BoolArray
) -> tuple[npt.NDArray[Any], _typing.FloatArray, float]:
    """Computes sort keys, float64 relative times from first finite, span."""
    obs_raw = parsed.raw[observed]
    if parsed.kind == "int64":
        with np.errstate(over="ignore"):
            sort_keys: npt.NDArray[Any] = obs_raw - obs_raw.min()
        if bool((sort_keys < 0).any()):
            raise ValueError(
                "column 'time' span in an irregular time series overflows int64"
            )
        rel_times = sort_keys.astype(np.float64) / parsed.scale
    else:
        with np.errstate(over="ignore"):
            rel_times = np.asarray(
                obs_raw - float(obs_raw.min()), dtype=np.float64
            )
        if not bool(np.isfinite(rel_times).all()):
            raise ValueError(
                "column 'time' span in an irregular time series overflows "
                "float64"
            )
        sort_keys = rel_times
    return sort_keys, rel_times, float(rel_times.max())


def _parse_columns(
    frame: pd.DataFrame,
) -> (
    tuple[
        _typing.FloatArray,
        _ParsedTimes,
        npt.NDArray[np.intp],
        list[Any],
        _typing.BoolArray,
    ]
    | None
):
    """Validates frame columns/dtypes; returns ``None`` when no finite obs."""
    validate_irregular_frame(frame)
    values = _parse_values(frame["value"])
    times = _parse_times(frame["time"])
    codes, unique_labels = _parse_channels(frame["channel"])
    if frame.empty:
        return None
    observed = np.isfinite(values)
    if not bool(observed.any()):
        return None
    return values, times, codes, unique_labels, observed


def is_missing_series(item: Any) -> bool:
    """Whether any time-series item is missing, including irregular frames.

    Malformed irregular-looking DataFrames fail early even when empty or
    all-NaN.

    Args:
        item: Candidate 1-D/2-D array, wide DataFrame, or irregular long
            DataFrame.

    Returns:
        ``True`` if ``item`` is missing, empty, or has no finite value.

    Raises:
        ValueError: If an irregular-looking DataFrame is malformed.
    """
    if _base._is_missing(item):  # noqa: SLF001 - shared missing semantics.
        return True
    if looks_like_irregular_frame(item):
        return _parse_columns(item) is None
    if isinstance(item, pd.DataFrame):
        if item.empty:
            return True
        try:
            values = item.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError):
            return False
        return not bool(np.isfinite(values).any())
    return False


def _fill_irregular_arrays(
    obs_codes: npt.NDArray[np.intp],
    unique_labels: list[Any],
    channel_order: tuple[Any, ...],
    sort_keys: npt.NDArray[Any],
    rel_times: _typing.FloatArray,
    obs_values: _typing.FloatArray,
) -> tuple[_typing.FloatArray, _typing.FloatArray, _typing.BoolArray]:
    """Groups observations by channel and sorts stably with ``np.lexsort``."""
    pos_map = {ch: idx for idx, ch in enumerate(channel_order)}
    code_to_row = np.array(
        [pos_map.get(ch, -1) for ch in unique_labels], dtype=np.intp
    )
    row_idx = code_to_row[obs_codes]
    order = np.lexsort((sort_keys, row_idx))
    sorted_rows = row_idx[order]
    counts = np.bincount(sorted_rows, minlength=len(channel_order))
    longest = int(counts.max())
    starts = np.cumsum(counts) - counts
    col_idx = np.arange(len(sorted_rows), dtype=np.intp) - starts[sorted_rows]
    values, times, mask = _empty_buffers((len(channel_order), longest))
    values[sorted_rows, col_idx] = obs_values[order]
    times[sorted_rows, col_idx] = rel_times[order]
    mask[sorted_rows, col_idx] = True
    return values, times, mask


def _build_irregular_series(
    parsed: tuple[
        _typing.FloatArray,
        _ParsedTimes,
        npt.NDArray[np.intp],
        list[Any],
        _typing.BoolArray,
    ],
    *,
    channels: Sequence[Any] | None = None,
) -> tuple[IrregularSeries, tuple[str, ...]]:
    """Builds :class:`IrregularSeries` and reports dropped unknown labels."""
    raw_values, parsed_times, codes, unique_labels, observed = parsed
    obs_codes_all = codes[observed]
    obs_unique = [unique_labels[c] for c in np.unique(obs_codes_all).tolist()]
    if channels is None:
        channel_order = _sort_channels(obs_unique, source="column 'channel'")
        keep = observed
        dropped: tuple[str, ...] = ()
    else:
        channel_order = _validated_channels(channels)
        keep, dropped = _filter_known_channels(
            obs_unique,
            unique_labels,
            codes,
            observed,
            channel_order,
            source="column 'channel'",
        )
    obs_values = raw_values[keep]
    obs_codes = codes[keep]
    sort_keys, rel_times, span = _relative_times(parsed_times, keep)
    values, times, mask = _fill_irregular_arrays(
        obs_codes,
        unique_labels,
        channel_order,
        sort_keys,
        rel_times,
        obs_values,
    )
    series = IrregularSeries(
        values=values,
        times=times,
        mask=mask,
        channels=channel_order,
        span=span,
        time_unit=parsed_times.unit,
    )
    return series, dropped


def parse_irregular(
    frame: pd.DataFrame, *, channels: Sequence[Any] | None = None
) -> IrregularSeries:
    """Parses one irregular long DataFrame into :class:`IrregularSeries`.

    Duplicate ``(time, channel)`` rows are retained in input order, non-finite
    ``'value'`` entries (including ``inf``) are dropped as unobserved, and
    ``t0`` is the earliest timestamp with a finite ``'value'``. When
    ``channels`` is provided, unknown channels are dropped with a
    :class:`~lazy.LazyWarning` before computing ``t0`` and ``span`` if at
    least one known channel has a finite observation; otherwise ``ValueError``
    is raised.

    Args:
        frame: DataFrame with columns ``('time', 'channel', 'value')``.
        channels: Optional ordered channel vocabulary. When ``None``, uses
            the sorted unique channels present among finite observations.

    Returns:
        An :class:`IrregularSeries` with each channel's finite observations
        stably sorted by ascending relative time.

    Raises:
        ValueError: If columns, dtypes, timestamps, channels, or finite
            ``'value'`` observations are invalid, or if finite observations lie
            only in unknown channels.
    """
    parsed = _parse_columns(frame)
    if parsed is None:
        raise ValueError(
            "column 'value' in an irregular time series has no finite "
            "observation"
        )
    series, dropped = _build_irregular_series(parsed, channels=channels)
    if dropped:
        warn_unknown_channels([dropped], channels=series.channels, n_rows=1)
    return series


def from_regular(
    item: Any, *, channels: Sequence[Any] | None = None
) -> IrregularSeries:
    """Converts a 1-D/2-D regular series or wide DataFrame to layout.

    Converts into :class:`IrregularSeries` layout. Wide DataFrames keep
    positional column order (matching the regular time encoders'
    ``to_numpy`` reading) and use positional labels ``0, 1, ...`` only;
    passing named channels raises ``ValueError``.

    Args:
        item: 1-D array ``(length,)``, 2-D array ``(length, n_channels)``,
            or wide DataFrame with channels as columns.
        channels: Optional positional channel vocabulary ``(0, 1, ..., C-1)``
            matching the item's channel count.

    Returns:
        An :class:`IrregularSeries` with ``time_unit="numeric"`` and index
        times shifted so the first finite row is ``0.0``.

    Raises:
        ValueError: If ``item`` is unreadable, has rank other than 1 or 2,
            has no finite value, or ``channels`` is not positional
            ``(0, 1, ..., n_channels - 1)``.
    """
    try:
        arr = (
            item.to_numpy(dtype=np.float64, na_value=np.nan)
            if isinstance(item, pd.DataFrame)
            else np.asarray(item, dtype=np.float64)
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "a regular time series must have shape (length,) or "
            f"(length, n_channels); could not read {type(item).__name__} "
            "as numbers"
        ) from error
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    elif arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError(
            "a regular time series must have shape (length,) or "
            f"(length, n_channels); got shape {arr.shape}"
        )
    n_channels = int(arr.shape[1])
    native: tuple[Any, ...] = tuple(range(n_channels))
    if channels is None:
        out_channels = native
    else:
        target = _validated_channels(channels)
        if len(target) != n_channels or not all(
            type(ch) is not bool and ch == idx for idx, ch in enumerate(target)
        ):
            raise ValueError(
                f"expected channels {target}, got positional {native}"
            )
        out_channels = target
    finite = np.isfinite(arr)
    finite_rows = np.flatnonzero(finite.any(axis=1))
    if not finite_rows.size:
        raise ValueError("a time series has no finite value")
    t0 = float(finite_rows[0])
    span = float(finite_rows[-1] - finite_rows[0])
    time_axis = np.arange(arr.shape[0], dtype=np.float64) - t0
    mask = finite.T.copy()
    values = np.where(mask, arr.T, np.nan)
    times = np.where(mask, time_axis[np.newaxis, :], np.nan)
    return IrregularSeries(
        values=values,
        times=times,
        mask=mask,
        channels=out_channels,
        span=span,
        time_unit="numeric",
    )


def parse_optional_item(
    item: Any,
    *,
    channels: Sequence[Any] | None = None,
    dropped_unknown: list[tuple[str, ...]] | None = None,
) -> IrregularSeries | None:
    """Parses one series item in a single pass, returning ``None`` if missing.

    For irregular frames with ``channels`` given, unknown channels alongside
    at least one known channel with a finite observation are dropped before
    computing ``t0`` and ``span``; when ``dropped_unknown`` is ``None``, emits
    a :class:`~lazy.LazyWarning` directly, otherwise appends the formatted
    dropped labels so batch callers can emit one warning per call.

    Args:
        item: Missing marker, irregular long DataFrame, 1-D/2-D regular
            array, or wide DataFrame.
        channels: Optional ordered channel vocabulary.
        dropped_unknown: Optional collector list populated with per-item
            tuples of formatted dropped unknown channel labels.

    Returns:
        An :class:`IrregularSeries`, or ``None`` when ``item`` is missing,
        empty, or has no finite observation.

    Raises:
        ValueError: If ``item`` or ``channels`` is invalid, or if an irregular
            item has finite observations only in unknown channels.
    """
    if _base._is_missing(item):  # noqa: SLF001 - shared missing semantics.
        return None
    if looks_like_irregular_frame(item):
        parsed = _parse_columns(item)
        if parsed is None:
            return None
        series, dropped = _build_irregular_series(parsed, channels=channels)
        if dropped:
            if dropped_unknown is None:
                warn_unknown_channels(
                    [dropped], channels=series.channels, n_rows=1
                )
            else:
                dropped_unknown.append(dropped)
        return series
    if is_missing_series(item):
        return None
    return from_regular(item, channels=channels)


def check_same_time_unit(series: Sequence[IrregularSeries]) -> _TimeUnit:
    """Verifies every series in ``series`` shares one ``time_unit``.

    Args:
        series: Non-empty sequence of parsed :class:`IrregularSeries`.

    Returns:
        The shared ``"numeric"`` or ``"seconds"`` time unit.

    Raises:
        ValueError: If numeric and datetime/timedelta units are mixed.
    """
    time_unit: _TimeUnit = series[0].time_unit
    for entry in series[1:]:
        if entry.time_unit != time_unit:
            raise ValueError(
                "column 'time' cannot mix numeric/index and datetime/"
                "timedelta timestamps within one batch"
            )
    return time_unit


def parse_items(
    items: Sequence[Any],
) -> tuple[list[IrregularSeries], list[bool], tuple[Any, ...]]:
    """Parses non-missing items and infers the sorted channel vocabulary.

    Args:
        items: Sequence of irregular or regular time-series items.

    Returns:
        Tuple ``(valid, regular_flags, channels)`` where ``valid`` holds the
        parsed non-missing :class:`IrregularSeries`, ``regular_flags`` marks
        whether each entry came from a regular array or wide DataFrame, and
        ``channels`` is the sorted unique channel vocabulary (or ``(0,)``
        when every item is missing or empty).

    Raises:
        ValueError: If any item is invalid or channel labels are incomparable.
    """
    valid: list[IrregularSeries] = []
    regular_flags: list[bool] = []
    labels: list[Any] = []
    for item in items:
        series = parse_optional_item(item)
        if series is None:
            continue
        valid.append(series)
        regular_flags.append(not looks_like_irregular_frame(item))
        labels.extend(series.channels)
    channels = (
        _sort_channels(labels, source="channel vocabulary") if labels else (0,)
    )
    return valid, regular_flags, channels


def infer_channels(items: Sequence[Any]) -> tuple[Any, ...]:
    """Infers the sorted union of observed channels across non-missing items.

    Args:
        items: Sequence of irregular or regular time-series items.

    Returns:
        Sorted tuple of unique channel identifiers, or ``(0,)`` when every
        item is missing or empty.

    Raises:
        ValueError: If any item is invalid or channel labels are incomparable.
    """
    return parse_items(items)[2]


def stack_irregular(
    items: Sequence[Any], channels: Sequence[Any]
) -> IrregularBatch:
    """Pads a sequence of series onto a fixed channel vocabulary.

    Every item is validated even when other items are missing. Missing items
    stay in place as rows with an all-``False`` mask, ``NaN`` values and
    times, and ``NaN`` span.

    Args:
        items: Sequence of series items.
        channels: Required ordered channel vocabulary, such as the tuple
            returned by :func:`infer_channels`.

    Returns:
        An :class:`IrregularBatch` with shapes ``(n, n_channels, length)`` and
        ``spans`` of shape ``(n,)``.

    Raises:
        ValueError: If ``channels``, any item, or mixed ``time_unit`` values
            are invalid.
    """
    target = _validated_channels(channels)
    dropped_unknown: list[tuple[str, ...]] = []
    parsed = [
        parse_optional_item(
            item, channels=target, dropped_unknown=dropped_unknown
        )
        for item in items
    ]

    valid = [series for series in parsed if series is not None]
    if valid:
        time_unit = check_same_time_unit(valid)
        max_width = max(series.values.shape[1] for series in valid)
    else:
        time_unit = "numeric"
        max_width = 0

    values, times, mask = _empty_buffers((len(items), len(target), max_width))
    spans = np.full(len(items), np.nan, dtype=np.float64)
    for idx, entry in enumerate(parsed):
        if entry is None:
            continue
        width = entry.values.shape[1]
        values[idx, :, :width] = entry.values
        times[idx, :, :width] = entry.times
        mask[idx, :, :width] = entry.mask
        spans[idx] = entry.span
    warn_unknown_channels(dropped_unknown, channels=target, n_rows=len(items))
    return IrregularBatch(
        values=values,
        times=times,
        mask=mask,
        channels=target,
        spans=spans,
        time_unit=time_unit,
    )
