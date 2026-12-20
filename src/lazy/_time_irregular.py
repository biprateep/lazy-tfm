# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Internal representation and validation for irregular time series.

A long DataFrame cell with columns ``('time', 'channel', 'value')`` encodes
an irregularly sampled multi-channel series whose channels may be observed
at different times. This module validates those frames early, converts both
irregular frames and regular 1-D/2-D arrays or wide DataFrames into one
``(values, times, mask)`` layout, and pads batches into
``(n, n_channels, length)`` arrays (or torch tensors) for ``forward``.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import numbers
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy import _typing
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
            datetime timestamps.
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

    Attributes:
        values: Float64 values, shape ``(n, n_channels, length)``, ``NaN``
            where ``~mask``.
        times: Float64 relative times in ``time_unit`` units, shape
            ``(n, n_channels, length)``, ``NaN`` where ``~mask``.
        mask: Boolean mask of observed entries, shape
            ``(n, n_channels, length)``.
        channels: Shared channel identifiers, length ``n_channels``.
        spans: Non-negative float64 durations in ``time_unit`` units, shape
            ``(n,)``.
        time_unit: ``"numeric"`` for numeric/index times or ``"seconds"`` for
            datetime timestamps.
    """

    values: _typing.FloatArray
    times: _typing.FloatArray
    mask: _typing.BoolArray
    channels: tuple[Any, ...]
    spans: _typing.FloatArray
    time_unit: _TimeUnit

    def as_tensors(
        self, *, device: Any = None, dtype: Any = None
    ) -> tuple[Any, Any, Any]:
        """Converts ``(values, times, mask)`` to torch tensors.

        Note that ``float16`` and ``bfloat16`` can overflow or lose precision
        on large ``"seconds"`` spans, and CPU tensors with ``dtype=None`` or
        ``torch.float64`` share memory with the batch's NumPy buffers.

        Args:
            device: Optional target torch device.
            dtype: Optional floating-point torch dtype for ``values`` and
                ``times``; defaults to ``torch.float64``.

        Returns:
            Tuple ``(values_t, times_t, mask_t)``, each of shape
            ``(n, n_channels, length)``; ``values_t`` and ``times_t`` have
            ``target_dtype`` and ``mask_t`` has dtype ``torch.bool``.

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
    """Exact pre-shift timestamp array with unit metadata."""

    raw: Any
    unit: _TimeUnit
    scale: float
    kind: Literal["datetime", "int64", "uint64", "float64", "object_int"]


def _empty_buffers(
    shape: tuple[int, ...],
) -> tuple[_typing.FloatArray, _typing.FloatArray, _typing.BoolArray]:
    """Allocates unpopulated ``(values, times, mask)`` arrays of ``shape``."""
    return (
        np.full(shape, np.nan, dtype=np.float64),
        np.full(shape, np.nan, dtype=np.float64),
        np.zeros(shape, dtype=bool),
    )


def _channel_key(label: Any) -> tuple[bool, Any]:
    """Hashable key separating booleans from numeric channel identifiers."""
    return (type(label) is bool, label)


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


def _check_no_bool_numeric_mix(labels: Sequence[Any], *, source: str) -> None:
    """Rejects mixing boolean and real-numeric channel identifiers."""
    has_bool = any(isinstance(c, bool) for c in labels)
    has_num = any(
        isinstance(c, numbers.Real) and not isinstance(c, bool) for c in labels
    )
    if has_bool and has_num:
        raise ValueError(
            f"{source} cannot mix boolean and numeric channel identifiers"
        )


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
    _check_no_bool_numeric_mix(resolved, source=source)
    seen: dict[tuple[bool, Any], Any] = {}
    dupes: list[str] = []
    for label in resolved:
        key = _channel_key(label)
        if key in seen:
            dupes.append(repr(label))
        else:
            seen[key] = label
    if dupes:
        unique_dupes = sorted(set(dupes))
        raise ValueError(
            f"{source} contains duplicate identifier(s): "
            f"{', '.join(unique_dupes)}"
        )
    return resolved


def _sort_channels(labels: Sequence[Any], *, source: str) -> tuple[Any, ...]:
    """Deduplicates and deterministically sorts channel identifiers."""
    unique: dict[tuple[bool, Any], Any] = {}
    for label in labels:
        unique.setdefault(_channel_key(label), label)
    values = list(unique.values())
    _check_no_bool_numeric_mix(values, source=source)
    try:
        return tuple(sorted(values))
    except TypeError as error:
        types = sorted({type(c).__name__ for c in values})
        raise ValueError(
            f"{source} identifiers must be mutually comparable to sort "
            f"consistently; got {types}"
        ) from error


def _check_expected_channels(actual: int, expected: int | None) -> None:
    """Checks ``actual`` channel count against ``expected`` when provided."""
    if expected is not None and actual != expected:
        raise ValueError(
            f"time series has {actual} channel(s), expected {expected}"
        )


def _check_known_channels(
    observed: Sequence[Any], target: tuple[Any, ...], *, source: str
) -> None:
    """Verifies every label in ``observed`` belongs to ``target``."""
    known = {_channel_key(c) for c in target}
    unknown = sorted(
        {repr(c) for c in observed if _channel_key(c) not in known}
    )
    if unknown:
        raise ValueError(
            f"unknown channel(s) in {source}: {', '.join(unknown)}; "
            f"expected one of {target}"
        )


def is_irregular_frame(item: Any) -> bool:
    """Whether ``item`` is a long DataFrame with exact irregular columns.

    Args:
        item: Candidate time-series item.

    Returns:
        ``True`` if ``item`` is a DataFrame with unique columns equal to
        ``('time', 'channel', 'value')`` as a set.
    """
    if not isinstance(item, pd.DataFrame) or item.columns.has_duplicates:
        return False
    try:
        return set(item.columns) == _IRREGULAR_COLUMN_SET
    except TypeError:
        return False


def looks_like_irregular_frame(item: Any) -> bool:
    """Whether ``item`` appears to be an irregular long DataFrame.

    Matches exact ``('time', 'channel', 'value')`` DataFrames and DataFrames
    sharing at least two of those column names (catching missing, extra, or
    duplicated required columns while leaving wide multi-channel DataFrames
    untouched).

    Args:
        item: Candidate time-series item.

    Returns:
        ``True`` if ``item`` is a DataFrame sharing at least two names with
        ``('time', 'channel', 'value')``.
    """
    if not isinstance(item, pd.DataFrame):
        return False
    try:
        return len(_IRREGULAR_COLUMN_SET.intersection(item.columns)) >= 2
    except TypeError:
        return False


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
            f"{IRREGULAR_COLUMNS}; " + " and ".join(parts)
        )


def _parse_datetime_times(series: pd.Series) -> _ParsedTimes:
    """Parses datetime timestamps preserving native resolution."""
    if bool(series.isna().any()):
        raise ValueError(
            "column 'time' in an irregular time series contains missing "
            "timestamps (NaT)"
        )
    try:
        index = pd.DatetimeIndex(series)
        if index.tz is not None:
            index = index.tz_convert("UTC").tz_localize(None)
        unit = getattr(index, "unit", "ns")
        if unit not in _UNIT_SCALES:
            index = index.as_unit("ns")
            unit = "ns"
        raw_i64 = index.to_numpy(dtype=f"datetime64[{unit}]").view(np.int64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "column 'time' in an irregular time series could not be "
            "converted to integer timestamps"
        ) from error
    return _ParsedTimes(
        raw=raw_i64, unit="seconds", scale=_UNIT_SCALES[unit], kind="datetime"
    )


def _parse_real_object(
    series: pd.Series, name: str, *, allow_missing: bool
) -> list[Any]:
    """Validates scalar real entries in an ``object``-dtype column."""
    cleaned: list[Any] = []
    for val in series.tolist():
        if not pd.api.types.is_scalar(val):
            raise ValueError(
                f"column {name!r} in an irregular time series must contain "
                f"scalar real numbers; got {type(val).__name__}"
            )
        if val is None or bool(pd.isna(val)):
            if not allow_missing:
                raise ValueError(
                    f"column {name!r} in an irregular time series must "
                    "contain only finite real numbers"
                )
            cleaned.append(np.nan)
            continue
        if isinstance(val, (bool, np.bool_)) or not isinstance(
            val, numbers.Real
        ):
            raise ValueError(
                f"column {name!r} in an irregular time series must contain "
                f"only real numbers; got {type(val).__name__}"
            )
        cleaned.append(val)
    return cleaned


def _parse_times(series: pd.Series) -> _ParsedTimes:
    """Validates ``'time'`` column, retaining exact precision before shift."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        raise ValueError(
            "column 'time' in an irregular time series must be numeric or "
            "datetime, not boolean"
        )
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return _parse_datetime_times(series)
    if pd.api.types.is_complex_dtype(dtype):
        raise ValueError(
            "column 'time' in an irregular time series must be real numeric "
            "or datetime, not complex"
        )
    if pd.api.types.is_integer_dtype(dtype):
        if bool(series.isna().any()):
            raise ValueError(
                "column 'time' in an irregular time series must contain only "
                "finite values"
            )
        np_dtype = (
            np.uint64
            if pd.api.types.is_unsigned_integer_dtype(dtype)
            else np.int64
        )
        raw_int = series.to_numpy(dtype=np_dtype)
        kind: Literal["uint64", "int64"] = (
            "uint64" if np_dtype is np.uint64 else "int64"
        )
        return _ParsedTimes(raw=raw_int, unit="numeric", scale=1.0, kind=kind)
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
        raw_obj = _parse_real_object(series, "time", allow_missing=False)
        if raw_obj and all(isinstance(v, (int, np.integer)) for v in raw_obj):
            try:
                span_val = float(max(raw_obj) - min(raw_obj))
            except OverflowError as error:
                raise ValueError(
                    "column 'time' duration in an irregular time series "
                    "overflows float64"
                ) from error
            if not np.isfinite(span_val):
                raise ValueError(
                    "column 'time' duration in an irregular time series "
                    "overflows float64"
                )
            return _ParsedTimes(
                raw=np.asarray(raw_obj, dtype=object),
                unit="numeric",
                scale=1.0,
                kind="object_int",
            )
        try:
            times = np.asarray(raw_obj, dtype=np.float64)
        except OverflowError as error:
            raise ValueError(
                "column 'time' in an irregular time series overflows float64"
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
        "column 'time' in an irregular time series must be numeric or "
        f"datetime; got dtype {dtype}"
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
        cleaned = _parse_real_object(series, "value", allow_missing=True)
        try:
            return np.asarray(cleaned, dtype=np.float64)
        except OverflowError as error:
            raise ValueError(
                "column 'value' in an irregular time series overflows float64"
            ) from error
    raise ValueError(
        "column 'value' in an irregular time series must be real numeric; "
        f"got dtype {dtype}"
    )


def _parse_channels(series: pd.Series) -> list[Any]:
    """Validates ``'channel'`` and returns normalized hashable labels."""
    return [
        _normalize_channel(raw, source="column 'channel'")
        for raw in series.tolist()
    ]


def _relative_times(
    parsed: _ParsedTimes, observed: _typing.BoolArray
) -> tuple[npt.NDArray[Any], _typing.FloatArray, float]:
    """Computes exact sort keys, float64 relative times, and item span."""
    obs_raw = parsed.raw[observed]
    if parsed.kind in ("datetime", "int64"):
        t0_i64 = obs_raw.min()
        sort_keys = obs_raw.view(np.uint64) - np.int64(t0_i64).view(np.uint64)
        rel_times = sort_keys.astype(np.float64) / parsed.scale
    elif parsed.kind == "uint64":
        sort_keys = obs_raw - obs_raw.min()
        rel_times = sort_keys.astype(np.float64)
    elif parsed.kind == "object_int":
        t0_obj = min(obs_raw)
        diffs = [val - t0_obj for val in obs_raw]
        try:
            rel_times = np.asarray(diffs, dtype=np.float64)
        except OverflowError as error:
            raise ValueError(
                "column 'time' duration in an irregular time series overflows "
                "float64"
            ) from error
        sort_keys = np.asarray(diffs, dtype=object)
    else:
        t0 = float(obs_raw.min())
        with np.errstate(over="ignore"):
            rel_times = obs_raw - t0
        sort_keys = rel_times
    if not bool(np.isfinite(rel_times).all()):
        raise ValueError(
            "column 'time' duration in an irregular time series overflows "
            "float64"
        )
    span = float(rel_times.max())
    return sort_keys, rel_times, span


def _parse_columns(
    frame: pd.DataFrame,
) -> (
    tuple[_typing.FloatArray, _ParsedTimes, list[Any], _typing.BoolArray] | None
):
    """Validates frame columns/dtypes; returns ``None`` when no finite obs."""
    validate_irregular_frame(frame)
    values = _parse_values(frame["value"])
    times = _parse_times(frame["time"])
    channels = _parse_channels(frame["channel"])
    if frame.empty:
        return None
    observed = np.isfinite(values)
    if not bool(observed.any()):
        return None
    return values, times, channels, observed


def is_missing_irregular(item: pd.DataFrame) -> bool:
    """Whether an irregular long DataFrame is empty or has no finite value.

    Validates columns and column dtypes/content even on 0-row or all-NaN
    frames so malformed frames fail early.

    Args:
        item: Candidate irregular long-format DataFrame.

    Returns:
        ``True`` if empty or containing no finite ``'value'`` entries.

    Raises:
        ValueError: If columns, dtypes, timestamps, or channels are invalid.
    """
    return _parse_columns(item) is None


def is_missing_series(item: Any) -> bool:
    """Whether any time-series item is missing, including irregular frames.

    Args:
        item: Candidate 1-D/2-D array, wide DataFrame, ``IrregularSeries``,
            or irregular long DataFrame.

    Returns:
        ``True`` if ``item`` is missing, empty, or has no finite value.

    Raises:
        ValueError: If an irregular-looking DataFrame is malformed.
    """
    if _base._is_missing(item):  # noqa: SLF001 - shared missing semantics.
        return True
    if isinstance(item, IrregularSeries):
        return not bool(item.mask.any())
    if looks_like_irregular_frame(item):
        return is_missing_irregular(item)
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
    obs_channels: list[Any],
    channel_order: tuple[Any, ...],
    sort_keys: npt.NDArray[Any],
    rel_times: _typing.FloatArray,
    obs_values: _typing.FloatArray,
) -> tuple[_typing.FloatArray, _typing.FloatArray, _typing.BoolArray]:
    """Groups observations by channel and sorts stably by unrounded key."""
    pos_map = {_channel_key(ch): idx for idx, ch in enumerate(channel_order)}
    groups: list[list[int]] = [[] for _ in channel_order]
    for obs_idx, ch in enumerate(obs_channels):
        groups[pos_map[_channel_key(ch)]].append(obs_idx)
    longest = max(len(g) for g in groups)
    values, times, mask = _empty_buffers((len(channel_order), longest))
    for row, idx_list in enumerate(groups):
        if not idx_list:
            continue
        idx_arr = np.asarray(idx_list, dtype=np.intp)
        row_keys = sort_keys[idx_arr]
        if row_keys.dtype == object:
            order = sorted(range(len(idx_arr)), key=lambda i: row_keys[i])
        else:
            order = np.argsort(row_keys, kind="mergesort").tolist()
        ordered = idx_arr[order]
        count = len(ordered)
        times[row, :count] = rel_times[ordered]
        values[row, :count] = obs_values[ordered]
        mask[row, :count] = True
    return values, times, mask


def parse_irregular(
    frame: pd.DataFrame, *, channels: Sequence[Any] | None = None
) -> IrregularSeries:
    """Parses one irregular long DataFrame into :class:`IrregularSeries`.

    Args:
        frame: DataFrame with columns ``('time', 'channel', 'value')``.
        channels: Optional ordered channel vocabulary. When ``None``, uses
            the sorted unique channels present among finite observations.

    Returns:
        An :class:`IrregularSeries` with each channel's finite observations
        stably sorted by ascending relative time.

    Raises:
        ValueError: If columns, dtypes, timestamps, channels, or finite
            ``'value'`` observations are invalid.
    """
    parsed = _parse_columns(frame)
    if parsed is None:
        raise ValueError(
            "column 'value' in an irregular time series has no finite "
            "observation"
        )
    raw_values, parsed_times, raw_channels, observed = parsed
    obs_values = raw_values[observed]
    obs_channels = [
        ch
        for ch, keep in zip(raw_channels, observed.tolist(), strict=True)
        if keep
    ]
    if channels is None:
        channel_order = _sort_channels(obs_channels, source="column 'channel'")
    else:
        channel_order = _validated_channels(channels)
        _check_known_channels(
            obs_channels, channel_order, source="column 'channel'"
        )
    sort_keys, rel_times, span = _relative_times(parsed_times, observed)
    values, times, mask = _fill_irregular_arrays(
        obs_channels, channel_order, sort_keys, rel_times, obs_values
    )
    return IrregularSeries(
        values=values,
        times=times,
        mask=mask,
        channels=channel_order,
        span=span,
        time_unit=parsed_times.unit,
    )


def _reindex_series(
    series: IrregularSeries, target: tuple[Any, ...]
) -> IrregularSeries:
    """Maps an :class:`IrregularSeries` onto channel vocabulary ``target``."""
    src_keys = tuple(_channel_key(c) for c in series.channels)
    dst_keys = tuple(_channel_key(c) for c in target)
    _check_known_channels(
        series.channels, target, source="IrregularSeries.channels"
    )
    if src_keys == dst_keys:
        if (
            series.values.dtype == np.float64
            and series.times.dtype == np.float64
        ):
            return series
        return IrregularSeries(
            values=np.asarray(series.values, dtype=np.float64),
            times=np.asarray(series.times, dtype=np.float64),
            mask=series.mask,
            channels=target,
            span=series.span,
            time_unit=series.time_unit,
        )
    src_pos = {key: i for i, key in enumerate(src_keys)}
    values, times, mask = _empty_buffers((len(target), series.values.shape[1]))
    for dst, key in enumerate(dst_keys):
        if key in src_pos:
            src = src_pos[key]
            values[dst] = series.values[src]
            times[dst] = series.times[src]
            mask[dst] = series.mask[src]
    return IrregularSeries(
        values=values,
        times=times,
        mask=mask,
        channels=target,
        span=series.span,
        time_unit=series.time_unit,
    )


def from_regular(
    item: Any,
    *,
    channels: Sequence[Any] | None = None,
    expected_channels: int | None = None,
) -> IrregularSeries:
    """Converts a 1-D/2-D regular series or wide DataFrame to layout.

    Named wide DataFrames are aligned by column name when ``channels`` is
    provided instead of relabeling columns positionally.

    Args:
        item: 1-D array ``(length,)``, 2-D array ``(length, n_channels)``,
            or wide DataFrame with channels as columns.
        channels: Optional target channel vocabulary.
        expected_channels: Optional expected channel count.

    Returns:
        An :class:`IrregularSeries` with ``time_unit="numeric"`` and index
        times shifted so the first finite row is ``0.0``.

    Raises:
        ValueError: If ``item`` is unreadable, has rank other than 1 or 2,
            has no finite value, or disagrees with ``channels`` or
            ``expected_channels``.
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
    if isinstance(item, pd.DataFrame):
        native_channels = _validated_channels(
            list(item.columns), source="DataFrame columns"
        )
    else:
        native_channels = tuple(range(n_channels))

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
    series = IrregularSeries(
        values=values,
        times=times,
        mask=mask,
        channels=native_channels,
        span=span,
        time_unit="numeric",
    )
    if channels is None:
        _check_expected_channels(n_channels, expected_channels)
        return series
    target = _validated_channels(channels)
    _check_expected_channels(len(target), expected_channels)
    if isinstance(item, pd.DataFrame):
        return _reindex_series(series, target)
    _check_expected_channels(n_channels, len(target))
    return IrregularSeries(
        values=values,
        times=times,
        mask=mask,
        channels=target,
        span=span,
        time_unit="numeric",
    )


def as_irregular(
    item: Any,
    *,
    channels: Sequence[Any] | None = None,
    expected_channels: int | None = None,
) -> IrregularSeries:
    """Converts or reindexes any supported series into :class:`IrregularSeries`.

    Args:
        item: An :class:`IrregularSeries`, irregular long DataFrame, or
            regular 1-D/2-D array / wide DataFrame.
        channels: Optional target channel vocabulary.
        expected_channels: Optional expected channel count.

    Returns:
        An :class:`IrregularSeries` in float64 ``(values, times, mask)`` layout.

    Raises:
        ValueError: If validation, channel alignment, or channel counts fail.
    """
    if isinstance(item, IrregularSeries):
        if channels is None:
            _check_expected_channels(len(item.channels), expected_channels)
            if (
                item.values.dtype == np.float64
                and item.times.dtype == np.float64
            ):
                return item
            return IrregularSeries(
                values=np.asarray(item.values, dtype=np.float64),
                times=np.asarray(item.times, dtype=np.float64),
                mask=item.mask,
                channels=item.channels,
                span=item.span,
                time_unit=item.time_unit,
            )
        target = _validated_channels(channels)
        _check_expected_channels(len(target), expected_channels)
        return _reindex_series(item, target)
    if looks_like_irregular_frame(item):
        series = parse_irregular(item, channels=channels)
        _check_expected_channels(len(series.channels), expected_channels)
        return series
    return from_regular(
        item, channels=channels, expected_channels=expected_channels
    )


def infer_channels(items: Sequence[Any]) -> tuple[Any, ...]:
    """Infers the sorted union of observed channels across non-missing items.

    Args:
        items: Sequence of irregular or regular time-series items.

    Returns:
        Sorted tuple of unique channel identifiers, or ``(0,)`` when every
        item is missing or empty.

    Raises:
        ValueError: If any item is invalid or channel labels are incomparable
            or mix booleans with numbers.
    """
    labels: list[Any] = []
    for item in items:
        if is_missing_series(item):
            continue
        series = as_irregular(item)
        labels.extend(series.channels)
    if not labels:
        return (0,)
    return _sort_channels(labels, source="channel vocabulary")


def stack_irregular(
    items: Sequence[Any],
    *,
    channels: Sequence[Any] | None = None,
    expected_channels: int | None = None,
) -> IrregularBatch | None:
    """Pads a sequence of series into an :class:`IrregularBatch` in one pass.

    Validates every item (including irregular-looking frames, explicit
    ``channels``, ``expected_channels``, and uniform ``time_unit`` across
    non-missing items) even when another item is missing. Returns ``None``
    when ``items`` is empty or any item is missing.

    Args:
        items: Sequence of series items.
        channels: Optional shared channel vocabulary.
        expected_channels: Optional expected channel count.

    Returns:
        An :class:`IrregularBatch` with shapes ``(n, n_channels, length)`` and
        ``spans`` of shape ``(n,)``, or ``None`` if empty or any item is
        missing.

    Raises:
        ValueError: If any item, channel vocabulary, channel count, or mixed
            ``time_unit`` is invalid.
    """
    if not items:
        return None
    explicit_channels = (
        None if channels is None else _validated_channels(channels)
    )
    if explicit_channels is not None:
        _check_expected_channels(len(explicit_channels), expected_channels)

    has_missing = False
    parsed: list[IrregularSeries] = []
    for item in items:
        if is_missing_series(item):
            has_missing = True
            continue
        if explicit_channels is not None and not isinstance(
            item, (pd.DataFrame, IrregularSeries)
        ):
            parsed.append(from_regular(item, channels=explicit_channels))
        else:
            parsed.append(as_irregular(item))

    if parsed:
        time_unit = parsed[0].time_unit
        for series in parsed[1:]:
            if series.time_unit != time_unit:
                raise ValueError(
                    "column 'time' cannot mix numeric/index and datetime "
                    "timestamps within one batch"
                )
        if explicit_channels is None:
            observed_labels: list[Any] = []
            for series in parsed:
                observed_labels.extend(series.channels)
            shared_channels = _sort_channels(
                observed_labels, source="channel vocabulary"
            )
        else:
            shared_channels = explicit_channels
        _check_expected_channels(len(shared_channels), expected_channels)
        reindexed = [_reindex_series(s, shared_channels) for s in parsed]
    else:
        return None

    if has_missing:
        return None

    n_items = len(reindexed)
    length = max(series.values.shape[1] for series in reindexed)
    values, times, mask = _empty_buffers(
        (n_items, len(shared_channels), length)
    )
    spans = np.empty(n_items, dtype=np.float64)
    for idx, series in enumerate(reindexed):
        width = series.values.shape[1]
        values[idx, :, :width] = series.values
        times[idx, :, :width] = series.times
        mask[idx, :, :width] = series.mask
        spans[idx] = series.span
    return IrregularBatch(
        values=values,
        times=times,
        mask=mask,
        channels=shared_channels,
        spans=spans,
        time_unit=time_unit,
    )
