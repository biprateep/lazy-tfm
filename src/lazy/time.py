# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Encoders of time series.

A time series is one row of a numeric array, or a sequence of numbers of
any length, read as evenly sampled. A series with no finite value, such as
one of ``NaN``, is a missing item, as ``None`` is: its row is ``NaN``.

:class:`Pretrained`
    A frozen Chronos, TimesFM, TiRex or t0-gamma network, chosen by ``model``:
    the default of the modality ``"time"``. Its weights download on first use;
    it needs the ``encoders`` extra, TiRex the ``tirex`` extra, and t0-gamma
    the ``tfc-t0`` extra.
:class:`Statistics`
    Summary statistics of the values: location, spread, shape, trend and
    roughness.
:class:`PowerSpectrum`
    How the variance is shared among octaves of frequency.
:class:`CrossChannel`
    Pairwise zero-lag correlation, peak cross-correlation and lag, and
    octave-band coherence between channels of a multi-channel series.
:class:`Resample`
    Resample regular or irregular time series onto an evenly spaced grid
    by nearest-grid-point binning or linear interpolation.

Typical usage example:

  columns = lazy.time.Statistics().fit_transform(light_curves)
"""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import dataclasses
import datetime
import functools
import math
import numbers
import os
import pathlib
import types
from typing import Any, ClassVar, Literal

import array_api_compat
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import base as sklearn_base
from sklearn.utils import validation

from lazy import _arrays
from lazy import _steps
from lazy import _time_irregular
from lazy import _typing
from lazy import _warnings
from lazy.encoders import _base
from lazy.encoders import _pretrained
from lazy.models import _device
from lazy.models import _ensemble

__all__ = [
    "STATISTICS",
    "CrossChannel",
    "PowerSpectrum",
    "Pretrained",
    "Resample",
    "Spectrum",
    "Statistics",
]

STATISTICS: tuple[str, ...] = (
    "mean",
    "std",
    "min",
    "q25",
    "median",
    "q75",
    "max",
    "skewness",
    "kurtosis",
    "slope",
    "autocorrelation",
    "roughness",
    "length",
)
"""The columns of :class:`Statistics`, in order."""

_QUARTILES = (0.0, 0.25, 0.5, 0.75, 1.0)


class _SeriesEncoder(_base.BaseEncoder):
    """What the encoders of series share: channels, cache key and forward.

    Their embeddings are differentiable in the values of a series.
    """

    modality = "time"
    gradient_kind = "differentiable"
    group_member_ndim = 1
    group_allows_missing_channel = True
    _KEYED_UNLESS: ClassVar[dict[str, Any]] = {"n_channels": None}

    # Set by each subclass's __init__; declared for the type checker only.
    n_channels: int | None

    _IRREGULAR_EXTRACT_HINT: ClassVar[str] = (
        "wrap as [df] and resample first with [lazy.time.Resample(), ...]"
    )
    _IRREGULAR_ITEM_ERROR: ClassVar[str] = (
        "{owner} does not read irregular long DataFrames directly; resample"
        " first with [lazy.time.Resample(), ...]. If this is a regular wide"
        " time series using two of ('time', 'channel', 'value'), rename its"
        " columns or pass frame.to_numpy()"
    )

    def _reject_irregular(self, X: Any) -> Any:  # noqa: GS030 - sklearn's X.
        """Extracts series and refuses irregular long DataFrames."""
        owner = type(self).__name__
        items = _extract_series_items(
            X, owner=owner, hint=self._IRREGULAR_EXTRACT_HINT
        )
        if _contains_irregular_item(items):
            raise ValueError(self._IRREGULAR_ITEM_ERROR.format(owner=owner))
        return items

    def fit(self, X: Any, y: Any = None) -> _SeriesEncoder:  # noqa: GS030 - scikit-learn's X, y.
        """Checks the parameters; sets ``n_channels_`` if not given.

        Args:
            X: One column of time series: 1-D items of shape (length,) or
                2-D items of shape (length, n_channels), including
                DataFrames with times as rows and channels as columns.
                With ``n_channels=None``, the first item that is not
                missing sets ``n_channels_`` (1 for 1-D, or when every
                item is missing).
            y: Ignored; scikit-learn passes it.

        Returns:
            The encoder itself.

        Raises:
            TypeError: If ``X`` is not a column of items.
            ValueError: If a parameter is not valid, ``X`` has more than
                one column, or ``X`` contains irregular long DataFrames.
        """
        for attr in ("n_channels_", "_n_features_out"):
            self.__dict__.pop(attr, None)
        items = self._reject_irregular(X)
        channels = self.n_channels
        if channels is not None:
            channels = _base.positive_integer("n_channels", channels)
        first = next(
            (
                item
                for item in items
                if not _time_irregular.is_missing_series(item)
            ),
            None,
        )
        if channels is None:
            channels = 1 if first is None else _inferred_channels(first)
        self.n_channels_ = channels
        try:
            super().fit(X, y)
        except BaseException:
            self.__dict__.pop("n_channels_", None)
            self.__dict__.pop("_n_features_out", None)
            raise
        transposed = _transposed_shape(items)
        if transposed is not None:
            length, width = transposed
            _warnings.warn(
                f"{type(self).__name__} reads time series with shape"
                f" (length, n_channels) and read {width} channels of"
                f" length {length}; transpose each item to"
                f" ({width}, {length}) if it has"
                f" {length} channels of length {width}.",
                _warnings.LazyWarning,
            )
        return self

    def _count(self) -> int | None:
        """``n_channels``, or ``n_channels_`` once fitted."""
        if self.n_channels is not None:
            return self.n_channels
        if hasattr(self, "n_channels_"):
            return self.n_channels_
        return 1 if hasattr(self, "_n_features_out") else None

    def _width_channels(self) -> int:
        """Validated channel count for width/names; defaults to 1 before fit."""
        count = self._count()
        if count is None:
            return 1
        return _base.positive_integer("n_channels", count)

    def _channel_names(self, names: Sequence[str]) -> list[str]:
        """Per-channel column names, prefixed ``channel{j}_`` when > 1."""
        channels = self._width_channels()
        if channels == 1:
            return list(names)
        prefixed: list[str] = []
        for ch in range(channels):
            for name in names:
                prefixed.append(f"channel{ch}_{name}")
        return prefixed

    def _as_block_beside(
        self, encoder: _base.BaseEncoder, items: Any
    ) -> _base.BaseEncoder:
        """The encoder of a column's block, with the column's channels."""
        self._reject_irregular(items)
        channels = getattr(encoder, "n_channels", None)
        if isinstance(channels, int) and not isinstance(channels, bool):
            return self.set_params(n_channels=int(channels))
        first = next(
            (
                item
                for item in items
                if not _time_irregular.is_missing_series(item)
            ),
            None,
        )
        if first is not None:
            return self.set_params(n_channels=_inferred_channels(first))
        return self

    def _item_bytes(self, item: Any) -> bytes:
        """Key DataFrame cells by their float values like numeric arrays."""
        if isinstance(item, pd.DataFrame):
            return super()._item_bytes(
                item.to_numpy(dtype=float, na_value=np.nan)
            )
        return super()._item_bytes(item)

    def _encode_1d(
        self, series: list[_typing.FloatArray]
    ) -> _typing.FloatArray:
        """Encodes one batch of 1-D channel arrays."""
        raise NotImplementedError

    # Keeps direct _encode_1d calls outside caller autocast.
    @_ensemble.own_precision()
    def transform(self, X: Any) -> _typing.FloatArray:  # noqa: GS030 - scikit-learn's X, y.
        """The embedding of each series; a row of ``NaN`` if missing.

        When a multi-channel series has observed values in at least one
        channel and no finite values in another, ``transform`` emits one
        warning per call and sets only the unobserved channels' columns
        to ``NaN``.

        Args:
            X: One column of time series; see the class docstring.

        Returns:
            The embeddings, shape (n, n_features_out).
        """
        validation.check_is_fitted(self, "_n_features_out")
        items = self._reject_irregular(X)
        return self._transform_regular(items)

    def _transform_regular(self, items: Any) -> _typing.FloatArray:
        """Transforms already-validated regular series items."""
        expected = self._count()
        if expected is None or expected == 1:
            if (
                type(items) is np.ndarray
                and items.dtype.kind in "biuf"
                or not any(isinstance(item, pd.DataFrame) for item in items)
            ):
                return super().transform(items)
            cleaned = [
                None
                if (
                    isinstance(item, pd.DataFrame)
                    and _time_irregular.is_missing_series(item)
                )
                else item
                for item in items
            ]
            return super().transform(cleaned)

        raw = list(items)
        full_or_missing: list[Any] = []
        partial: list[
            tuple[int, _typing.FloatArray, npt.NDArray[np.bool_]]
        ] = []
        for index, item in enumerate(raw):
            if _time_irregular.is_missing_series(item):
                full_or_missing.append(None)
                continue
            arr = _as_2d_channels(item, expected)
            observed = np.isfinite(arr).any(axis=0)
            if observed.all():
                full_or_missing.append(item)
            elif not observed.any():
                full_or_missing.append(None)
            else:
                full_or_missing.append(None)
                partial.append((index, arr, observed))
        if not partial:
            return super().transform(full_or_missing)

        # Pre-masking non-missing items passed through to _warn_of_cuts.
        self._cut_items: list[Any] | None = [
            item for item in raw if not _time_irregular.is_missing_series(item)
        ]
        try:
            embeddings = super().transform(full_or_missing)
        finally:
            self.__dict__.pop("_cut_items", None)
        _warnings.warn(
            f"{type(self).__name__} sets unobserved channel columns to NaN for"
            f" {len(partial)} of {len(raw)} series that have a channel with"
            " no finite value.",
            _warnings.LazyWarning,
        )
        self._fill_partial_channels(embeddings, partial, expected)
        return embeddings

    def _fill_partial_channels(
        self,
        embeddings: _typing.FloatArray,
        partial: list[tuple[int, _typing.FloatArray, npt.NDArray[np.bool_]]],
        expected: int,
    ) -> None:
        """Fills observed channel slices for partially missing items."""
        per_channel = embeddings.shape[1] // expected
        locations: list[tuple[int, int]] = []
        channel_series: list[_typing.FloatArray] = []
        for index, arr, observed in partial:
            for ch in range(expected):
                if observed[ch]:
                    locations.append((index, ch))
                    channel_series.append(arr[:, ch])
        encoded = self._encode_1d(channel_series)
        for (index, ch), row in zip(locations, encoded, strict=True):
            start = ch * per_channel
            embeddings[index, start : start + per_channel] = row

    def _array(self, item: Any) -> _typing.FloatArray | None:
        """One series as an array, shape (length,) or (length, n_channels).

        ``transform`` drops or masks non-finite values; unless the encoder
        pads its items, a series with any non-finite value returns
        ``None``.
        """
        raw = _raw_series(item)
        if raw is None or not raw.size or not np.isfinite(raw).all():
            return None
        channels = self._count()
        if raw.ndim == 1:
            return raw if channels in (None, 1) else None
        if (
            raw.ndim == 2
            and raw.shape[1] >= 1
            and channels in (None, raw.shape[1])
        ):
            return raw
        return None

    def _stack(self, items: Any) -> Any:
        """Stacked series, normalised to shape (n, length, n_channels).

        Args:
            items: A float torch tensor of shape (n, length) or (n, length,
                n_channels).

        Returns:
            Float tensor of shape (n, length, n_channels).

        Raises:
            lazy._steps.BarrierError: If shape or channel count disagrees
                or, unless padded, any value is not finite.
        """
        if not (self.pads_items or bool(items.isfinite().all())):
            raise _steps.BarrierError(
                f"{type(self).__name__} has a forward only for series of"
                " one length whose values are all finite"
            )
        if items.ndim == 2:
            items = items[:, :, None]
        channels = self._count()
        expected = channels if channels is not None else items.shape[2]
        if (
            items.ndim != 3
            or items.shape[1] == 0
            or items.shape[2] == 0
            or items.shape[2] != expected
        ):
            count_note = (
                f" with {channels} channels" if channels is not None else ""
            )
            raise _steps.BarrierError(
                f"{type(self).__name__} has a forward only for series of"
                f" one length{count_note} whose values are all finite"
            )
        return items


_RESAMPLE_METHODS: tuple[str, ...] = ("bin", "linear")
_DEFAULT_MAX_RESAMPLE_LENGTH = 16_384
_GRID_TOL = 1e-12
_CHRONOS_T5_BARRIER = (
    "Chronos-T5 reads each value as one of a set of tokens, which have"
    " no gradient"
)
_IRREGULAR_BARRIER_TAIL = (
    "fitted on irregular long DataFrames has variable timestamps; call"
    " forward(values, times, mask) directly or use perturbation explanations"
    " (loco, permutation, shapley)"
)
_DEFAULT_N_LAGS = 4
_FLOAT64_EPS = float(np.finfo(np.float64).eps)
_LAG_EDGE_RTOL = 1e-8
_GRID_STEP_RTOL = 1e-9
_DEFAULT_OVERSAMPLING = 5
_DEFAULT_MAX_FREQUENCIES = 4096
_GLS_MIN_DISTINCT_TIMES = 4
_GLS_EIG_TOL = 1e-12
_GLS_MAX_BLOCK_ELEMENTS = 1_000_000
_DEFAULT_N_OCTAVES_XCORR = 4
_DEFAULT_MAX_LAG_BINS = 128
_DEFAULT_MIN_PAIRS = 2
_DCF_CHUNK_BINS = 64


def _scan_fit_layout(items: Any) -> tuple[bool, bool]:
    """Detects regular and irregular items while validating irregular frames."""
    has_irregular = False
    has_regular = False
    for item in items:
        is_irr = _time_irregular.looks_like_irregular_frame(item)
        is_miss = _time_irregular.is_missing_series(item)
        if is_irr:
            has_irregular = True
        elif not is_miss:
            has_regular = True
    return has_irregular, has_regular


def _check_time_unit_match(
    series_unit: str,
    expected_unit: str,
    *,
    param: str | None = None,
) -> None:
    """Checks timestamp-unit compatibility against a parameter or fit."""
    if series_unit == expected_unit:
        return
    if param is not None:
        if expected_unit == "seconds":
            raise ValueError(
                f"timedelta {param} requires datetime or timedelta "
                "timestamps, not numeric times"
            )
        raise ValueError(
            f"datetime or timedelta timestamps require a timedelta {param} "
            "(for example pd.Timedelta('1s')), not a plain number"
        )
    raise ValueError(
        f"series time unit {series_unit!r} does not match fitted "
        f"time_unit_={expected_unit!r}"
    )


def _within_channel_gaps_and_spans(
    valid: Sequence[_time_irregular.IrregularSeries],
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """Collects consecutive distinct gaps and positive spans per channel.

    Falls back to pooled distinct timestamps across channels if no single
    channel in ``valid`` has at least two distinct timestamps.
    """
    gaps: list[_typing.FloatArray] = []
    spans: list[float] = []
    for series in valid:
        for ch in range(series.times.shape[0]):
            ch_mask = series.mask[ch]
            if int(ch_mask.sum()) < 2:
                continue
            distinct = np.unique(series.times[ch, ch_mask])
            if distinct.size >= 2:
                gaps.append(np.diff(distinct))
                spans.append(float(distinct[-1] - distinct[0]))
    if not gaps:
        for series in valid:
            distinct = np.unique(series.times[series.mask])
            if distinct.size >= 2:
                gaps.append(np.diff(distinct))
                spans.append(float(distinct[-1] - distinct[0]))
    gap_arr = (
        np.concatenate(gaps).astype(np.float64, copy=False)
        if gaps
        else np.empty(0, dtype=np.float64)
    )
    span_arr = (
        np.asarray(spans, dtype=np.float64)
        if spans
        else np.empty(0, dtype=np.float64)
    )
    return gap_arr, span_arr


def _parse_lag_range(
    lag_range: Any,
) -> tuple[float, float, Literal["numeric", "seconds"]]:
    """Validates ``lag_range=(low, high)`` and returns ``(lo, hi, unit)``."""
    if (
        isinstance(lag_range, (str, bytes))
        or not isinstance(lag_range, Sequence)
        or len(lag_range) != 2
    ):
        raise ValueError(
            "lag_range must be None or a 2-tuple (low, high) of positive "
            f"finite numbers or timedeltas; got {lag_range!r}"
        )
    try:
        lo, lo_unit = _parse_resample_step(lag_range[0])
        hi, hi_unit = _parse_resample_step(lag_range[1])
    except ValueError as error:
        raise ValueError(
            "lag_range must be None or a 2-tuple (low, high) of positive "
            f"finite numbers or timedeltas; got {lag_range!r}"
        ) from error
    if lo_unit != hi_unit:
        raise ValueError(
            "lag_range endpoints must share one time unit (both numeric or "
            f"both timedeltas); got {lag_range!r}"
        )
    if lo >= hi:
        raise ValueError(
            f"lag_range must satisfy low < high; got {lag_range!r}"
        )
    return lo, hi, lo_unit


def _infer_lag_edges(
    valid: Sequence[_time_irregular.IrregularSeries],
    n_lags: int,
    parsed_range: tuple[float, float, Literal["numeric", "seconds"]] | None,
) -> _typing.FloatArray:
    """Computes ``n_lags - 1`` strictly increasing interior lag cutoffs."""
    if n_lags == 1:
        return np.empty(0, dtype=np.float64)
    if parsed_range is not None:
        lo, hi, _ = parsed_range
        if n_lags == 2:
            return np.array([math.sqrt(lo * hi)], dtype=np.float64)
        return np.geomspace(lo, hi, n_lags - 1, dtype=np.float64)
    gaps, spans = _within_channel_gaps_and_spans(valid)
    if not gaps.size:
        raise ValueError(
            "cannot infer structure-function lag bins: no context series has "
            "two distinct timestamps; pass lag_range explicitly"
        )
    tau_lo = float(np.median(gaps))
    if not math.isfinite(tau_lo) or tau_lo <= 0.0:
        raise ValueError(
            "inferred lag lower bound must be positive and finite; "
            f"got {tau_lo!r}"
        )
    tau_hi = 0.5 * float(np.median(spans)) if spans.size else tau_lo
    if n_lags == 2:
        if tau_hi <= tau_lo:
            return np.array([tau_lo], dtype=np.float64)
        return np.array([math.sqrt(tau_lo * tau_hi)], dtype=np.float64)
    if tau_hi < tau_lo * (2.0 ** (n_lags - 2)):
        return tau_lo * (2.0 ** np.arange(n_lags - 1, dtype=np.float64))
    return np.geomspace(tau_lo, tau_hi, n_lags - 1, dtype=np.float64)


def _irregular_item_bytes(series: _time_irregular.IrregularSeries) -> bytes:
    """Canonical cache bytes for one parsed :class:`IrregularSeries`."""
    values = np.ascontiguousarray(
        np.where(series.mask, series.values, np.nan), dtype="<f8"
    )
    times = np.ascontiguousarray(
        np.where(series.mask, series.times, np.nan), dtype="<f8"
    )
    mask = np.ascontiguousarray(series.mask, dtype=np.bool_)
    header = (
        f"irregular:{series.time_unit}:{series.channels!r}:"
        f"{series.span!r}:{values.shape}:"
    ).encode()
    return header + values.tobytes() + times.tobytes() + mask.tobytes()


def _normalize_irregular_forward_inputs(
    owner: str,
    values: Any,
    times: Any,
    mask: Any,
    expected_channels: int,
) -> tuple[Any, Any, _typing.FloatArray, _typing.BoolArray]:
    """Validates 3-tensor irregular ``forward`` inputs and detaches times."""
    import torch  # noqa: PLC0415 - optional heavy dependency.

    if not torch.is_tensor(values) or not values.is_floating_point():
        detail = (
            f"dtype {values.dtype}"
            if torch.is_tensor(values)
            else type(values).__name__
        )
        raise ValueError(
            f"values in {owner}.forward must be a floating-point torch "
            f"tensor; got {detail}"
        )
    if times is None or mask is None:
        raise ValueError(
            f"{owner} was fitted on irregular long DataFrames and requires "
            "times and mask in forward"
        )
    if not (torch.is_tensor(times) and times.is_floating_point()):
        detail = (
            f"dtype {times.dtype}"
            if torch.is_tensor(times)
            else type(times).__name__
        )
        raise ValueError(
            f"times in {owner}.forward must be a floating-point torch "
            f"tensor; got {detail}"
        )
    if not (torch.is_tensor(mask) and mask.dtype == torch.bool):
        detail = (
            f"dtype {mask.dtype}"
            if torch.is_tensor(mask)
            else type(mask).__name__
        )
        raise ValueError(
            f"mask in {owner}.forward must be a boolean torch tensor; "
            f"got {detail}"
        )
    if values.ndim != 3:
        raise ValueError(
            f"irregular values in {owner}.forward must have shape "
            f"(n, n_channels, length); got {tuple(values.shape)}"
        )
    if times.shape != values.shape or mask.shape != values.shape:
        raise ValueError(
            f"values, times, and mask in {owner}.forward must have matching "
            f"shapes; got {tuple(values.shape)}, {tuple(times.shape)}, and "
            f"{tuple(mask.shape)}"
        )
    if times.device != values.device or mask.device != values.device:
        raise ValueError(
            f"values, times, and mask in {owner}.forward must reside on the "
            f"same device; got {values.device}, {times.device}, and "
            f"{mask.device}"
        )
    if int(values.shape[1]) != expected_channels:
        raise ValueError(
            f"expected {expected_channels} channel(s); got "
            f"{int(values.shape[1])}"
        )
    mask_t = (mask & values.isfinite()).detach()
    times_np = times.detach().to(device="cpu", dtype=torch.float64).numpy()
    mask_np = mask_t.cpu().numpy()
    return values, mask_t, times_np, mask_np


def _irregular_row_plans(
    owner: str,
    times_np: _typing.FloatArray,
    mask_np: _typing.BoolArray,
) -> list[tuple[float, float] | None]:
    """Computes ``(t0, span)`` per row from detached timestamps and masks."""
    plans: list[tuple[float, float] | None] = []
    for row in range(mask_np.shape[0]):
        row_mask = mask_np[row]
        if not bool(row_mask.any()):
            plans.append(None)
            continue
        obs_times = times_np[row][row_mask]
        if not bool(np.isfinite(obs_times).all()):
            raise ValueError(
                f"observed times in {owner}.forward must be finite"
            )
        t0 = float(obs_times.min())
        with np.errstate(over="ignore"):
            rel_all = obs_times - t0
        if not bool(np.isfinite(rel_all).all()):
            raise ValueError(f"time span in {owner}.forward overflows float64")
        plans.append((t0, float(rel_all.max())))
    return plans


def _parse_resample_step(
    step: Any,
) -> tuple[float, Literal["numeric", "seconds"]]:
    """Validates an explicit resampling step and returns ``(value, unit)``."""
    if isinstance(step, (bool, np.bool_)):
        raise ValueError(
            "step must be None, a positive finite number, or a positive "
            f"timedelta; got {step!r}"
        )
    if isinstance(step, (pd.Timedelta, datetime.timedelta, np.timedelta64)):
        td = pd.Timedelta(step)
        if bool(pd.isna(td)):
            raise ValueError(
                "step must be a positive finite timedelta, not NaT"
            )
        value = float(td.total_seconds())
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"step must be positive and finite; got {step!r}")
        return value, "seconds"
    if isinstance(step, numbers.Real):
        try:
            value = float(step)
        except OverflowError as error:
            raise ValueError(
                f"step must be positive and finite; got {step!r}"
            ) from error
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"step must be positive and finite; got {step!r}")
        return value, "numeric"
    raise ValueError(
        "step must be None, a positive finite number, or a positive "
        f"timedelta; got {step!r}"
    )


def _resample_grid_length(
    span: float, step: float, method: str, max_length: int
) -> int:
    """Computes grid length for ``span`` and ``step``, guarded by max."""
    if not (math.isfinite(span) and span >= 0.0):
        raise ValueError(
            f"time series span must be finite and non-negative; got {span!r}"
        )
    if not (math.isfinite(step) and step > 0.0):
        raise ValueError(f"step must be positive and finite; got {step!r}")
    ratio = span / step
    if not math.isfinite(ratio) or ratio >= max_length:
        raise ValueError(
            f"resampling span {span:g} at step {step:g} exceeds "
            f"max_length={max_length}; increase step or max_length"
        )
    if method == "bin":
        length = int(math.floor(ratio + 0.5)) + 1
    else:
        length = int(math.floor(ratio + _GRID_TOL * max(1.0, ratio))) + 1
    if length > max_length:
        raise ValueError(
            f"resampling span {span:g} at step {step:g} requires {length} "
            f"grid points, exceeding max_length={max_length}; increase step "
            "or max_length"
        )
    return length


def _bin_indices(
    times: _typing.FloatArray, step: float, length: int
) -> npt.NDArray[np.intp]:
    """Maps non-negative relative times to nearest-grid-point bin indices."""
    return np.clip(np.floor(times / step + 0.5).astype(np.intp), 0, length - 1)


def _linear_plan(
    times: _typing.FloatArray, step: float, length: int
) -> tuple[
    npt.NDArray[np.intp],
    _typing.FloatArray,
    npt.NDArray[np.intp],
    npt.NDArray[np.intp],
    npt.NDArray[np.intp],
    _typing.FloatArray,
    _typing.FloatArray,
]:
    """Builds duplicate-collapse and linear-interpolation weights on a grid."""
    unique_t, inv = np.unique(times, return_inverse=True)
    counts = np.bincount(inv, minlength=len(unique_t)).astype(np.float64)
    t_u = unique_t / step
    grid_u = np.arange(length, dtype=np.float64)
    u_min = float(t_u[0])
    u_max = float(t_u[-1])
    tol_min = _GRID_TOL * max(1.0, abs(u_min))
    tol_max = _GRID_TOL * max(1.0, abs(u_max))
    support = (grid_u >= u_min - tol_min) & (grid_u <= u_max + tol_max)
    sup_idx = np.flatnonzero(support)
    if not sup_idx.size:
        empty_i = np.empty(0, dtype=np.intp)
        empty_f = np.empty(0, dtype=np.float64)
        return inv, counts, empty_i, empty_i, empty_i, empty_f, empty_f
    if len(unique_t) == 1:
        zeros = np.zeros(sup_idx.size, dtype=np.intp)
        ones = np.ones(sup_idx.size, dtype=np.float64)
        zero_w = np.zeros(sup_idx.size, dtype=np.float64)
        return inv, counts, sup_idx, zeros, zeros, ones, zero_w
    g_sup = grid_u[sup_idx]
    right = np.clip(
        np.searchsorted(t_u, g_sup, side="right"), 1, len(unique_t) - 1
    )
    left = right - 1
    denom = t_u[right] - t_u[left]
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    alpha = np.where(denom > 0.0, (g_sup - t_u[left]) / safe_denom, 0.0)
    alpha = np.clip(alpha, 0.0, 1.0)
    return inv, counts, sup_idx, left, right, 1.0 - alpha, alpha


def _scatter_add_1d(
    values: Any, indices: npt.NDArray[np.intp], size: int
) -> Any:
    """Scatters and sums 1-D ``values`` into a length-``size`` buffer."""
    if array_api_compat.is_torch_array(values):
        import torch  # noqa: PLC0415 - optional heavy dependency.

        idx_t = torch.as_tensor(indices, dtype=torch.long, device=values.device)
        return torch.zeros(
            size, dtype=values.dtype, device=values.device
        ).index_add(0, idx_t, values)
    return np.bincount(
        indices, weights=np.asarray(values), minlength=size
    ).astype(values.dtype, copy=False)


def _resample_channel(
    values: Any,
    times: _typing.FloatArray,
    length: int,
    max_grid_len: int,
    step: float,
    method: str,
) -> Any:
    """Resamples one observed channel on the input's array namespace."""
    xp = array_api_compat.array_namespace(values)
    dev = array_api_compat.device(values)
    out_dtype = values.dtype
    work_dtype = (
        _device.widest_float(values.device)
        if array_api_compat.is_torch_array(values)
        else xp.float64
    )
    nan_scalar = xp.asarray(float("nan"), dtype=out_dtype, device=dev)
    v_work = xp.astype(values, work_dtype)
    if method == "bin":
        idx = _bin_indices(times, step, length)
        bin_counts = np.bincount(idx, minlength=max_grid_len)
        denom = xp.asarray(
            np.maximum(bin_counts, 1)[idx], dtype=work_dtype, device=dev
        )
        means = _scatter_add_1d(v_work / denom, idx, max_grid_len)
        has_obs = xp.asarray(bin_counts > 0, dtype=xp.bool, device=dev)
        return xp.where(has_obs, xp.astype(means, out_dtype), nan_scalar)

    inv, counts, sup_idx, left, right, w_left, w_right = _linear_plan(
        times, step, length
    )
    if not sup_idx.size:
        return xp.full(
            (max_grid_len,), float("nan"), dtype=out_dtype, device=dev
        )
    denom = xp.asarray(counts[inv], dtype=work_dtype, device=dev)
    unique_v = _scatter_add_1d(v_work / denom, inv, len(counts))
    left_v = xp.take(
        unique_v, xp.asarray(left, dtype=xp.int64, device=dev), axis=0
    )
    right_v = xp.take(
        unique_v, xp.asarray(right, dtype=xp.int64, device=dev), axis=0
    )
    wl = xp.asarray(w_left, dtype=work_dtype, device=dev)
    wr = xp.asarray(w_right, dtype=work_dtype, device=dev)
    zero = xp.asarray(0.0, dtype=work_dtype, device=dev)
    left_term = xp.where(wl != 0.0, wl * left_v, zero)
    right_term = xp.where(wr != 0.0, wr * right_v, zero)
    interp = xp.astype(left_term + right_term, out_dtype)
    has_sup_np = np.zeros(max_grid_len, dtype=bool)
    has_sup_np[sup_idx] = True
    has_sup = xp.asarray(has_sup_np, dtype=xp.bool, device=dev)
    filled = _scatter_add_1d(interp, sup_idx, max_grid_len)
    return xp.where(has_sup, filled, nan_scalar)


def _resample_series(
    series: _time_irregular.IrregularSeries,
    step: float,
    method: str,
    max_length: int,
) -> _typing.FloatArray:
    """Resamples one parsed series to shape ``(grid_len, n_channels)``."""
    length = _resample_grid_length(series.span, step, method, max_length)
    n_channels = series.values.shape[0]
    out = np.full((length, n_channels), np.nan, dtype=np.float64)
    for ch in range(n_channels):
        obs = series.mask[ch]
        if not bool(obs.any()):
            continue
        out[:, ch] = _resample_channel(
            series.values[ch, obs],
            series.times[ch, obs],
            length,
            length,
            step,
            method,
        )
    return out


class Resample(sklearn_base.TransformerMixin, sklearn_base.BaseEstimator):
    """Resamples regular or irregular time series onto an evenly spaced grid.

    Each series is placed on its own grid ``k * step_`` starting at its
    earliest observed timestamp ``t0`` with spacing ``step_``. Both methods
    are linear in the observed values, so gradients flow through
    :meth:`forward` to the values only while timestamps act as fixed
    coordinates. For ``method="bin"``, bins are centered on grid points
    (``-step_ / 2 <= t - k * step_ < step_ / 2``) with midpoint ties
    following floating-point division ``floor(t / step_ + 0.5)``, so bin 0
    spans ``[0, step_ / 2)``. ``method="bin"`` is the default, confirmed on
    the PYRREGULAR irregular-series benchmark; pass
    ``[lazy.time.Resample(method="linear"), "time"]`` for linear
    interpolation.

    After fitting on regular or irregular items, :meth:`transform` and
    :meth:`forward` reject the opposite layout (missing items are skipped
    in ``transform``; an all-missing fit with an explicit ``step`` accepts
    either layout). :attr:`gradient_kind` is ``"differentiable"`` when
    unfitted or fitted on regular (or all-missing) inputs, and ``"barrier"``
    when fitted on irregular long DataFrames; :meth:`forward` still runs
    directly on ``(values, times, mask)``.

    When every context item in :meth:`fit` is missing or empty, ``fit``
    raises ``ValueError`` if ``step=None``. With an explicit ``step``, it
    sets ``channels_=(0,)``, ``step_`` from ``step``, and ``time_unit_``
    from ``step``. On irregular fits, unknown channels passed to
    :meth:`transform` alongside at least one known channel with a finite
    observation are dropped with a :class:`~lazy.LazyWarning` before computing
    ``t0`` and ``span``. Downstream classical encoders (:class:`Statistics`,
    :class:`PowerSpectrum`, and :class:`CrossChannel`) drop or compress
    non-finite entries in ``transform``, so ``Statistics`` reads observed
    bins as one contiguous series (meaning after ``method="bin"``,
    ``slope``, ``autocorrelation``, and ``roughness`` are computed over
    observed bins with empty bins removed until gap-aware statistics are
    added). Only ``forward`` raises :class:`~lazy._steps.BarrierError` on
    non-finite values in those encoders. :class:`Pretrained` accepts
    interior ``NaN`` gaps and trims trailing ``NaN`` right-padding per
    channel.

    Args:
        method: Resampling rule: ``"bin"`` (mean of observations in each
            nearest-grid-point bin, leaving empty bins as ``NaN``) or
            ``"linear"`` (linear interpolation between consecutive distinct
            timestamps per channel, collapsing duplicate times by mean and
            leaving values outside a channel's observed span as ``NaN``).
        step: Explicit grid spacing (positive finite number for numeric
            series, or positive timedelta for datetime/timedelta series).
            When ``None``, :meth:`fit` sets ``step_`` to the median gap
            between consecutive distinct times across all channels pooled
            over the non-missing context series.
        max_length: Upper bound on resampled grid length per series (default
            16,384, matching the TimesFM 2.5 context window); pass a coarser
            ``step`` or use classical irregular encoders directly when a
            series' span exceeds it.

    Attributes:
        step_: Fitted float64 grid spacing (in seconds for datetime/timedelta
            series, or numeric units otherwise).
        channels_: Fitted ordered channel vocabulary inferred from context.
        n_channels_: Number of channels in ``channels_``.
        time_unit_: ``"numeric"`` or ``"seconds"``.
    """

    @property
    def gradient_kind(self) -> str:
        """``"barrier"`` for irregular fits, else ``"differentiable"``."""
        if getattr(self, "_from_regular", None) is False:
            return "barrier"
        return "differentiable"

    @property
    def barrier_reason(self) -> str:
        """Reason for irregular fits, else ``""``."""
        if getattr(self, "_from_regular", None) is False:
            return f"Resample {_IRREGULAR_BARRIER_TAIL}"
        return ""

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        method: str = "bin",
        *,
        step: Any = None,
        max_length: int = _DEFAULT_MAX_RESAMPLE_LENGTH,
    ) -> None:
        self.method = method
        self.step = step
        self.max_length = max_length

    def _for_modality(self, modality: str) -> None:
        """Restricts use inside ``Tabularizer`` to ``"time"`` columns."""
        if modality != "time":
            raise ValueError(
                f"time.Resample applies to 'time' columns, not {modality!r}"
            )

    def _extract_items(self, X: Any) -> list[Any]:  # noqa: GS030 - sklearn X.
        """Reads a column of series and rejects a single irregular frame."""
        return list(_extract_series_items(X, owner="Resample"))

    def _validate_params(
        self, *, parse_step: bool = True
    ) -> tuple[int, tuple[float, Literal["numeric", "seconds"]] | None]:
        """Validates estimator parameters without mutating state."""
        if self.method not in _RESAMPLE_METHODS:
            raise ValueError(
                f"method must be one of {_RESAMPLE_METHODS}; "
                f"got {self.method!r}"
            )
        max_length = _base.positive_integer("max_length", self.max_length)
        parsed_step = (
            _parse_resample_step(self.step)
            if parse_step and self.step is not None
            else None
        )
        return max_length, parsed_step

    def _check_unit_match(
        self,
        series_unit: str,
        expected_unit: str,
        *,
        from_step: bool,
    ) -> None:
        """Checks timestamp-unit compatibility between series and step/fit."""
        if series_unit == expected_unit:
            return
        if from_step:
            if expected_unit == "seconds":
                raise ValueError(
                    "timedelta step requires datetime or timedelta "
                    "timestamps, not numeric times"
                )
            raise ValueError(
                "datetime or timedelta timestamps require a timedelta step "
                "(for example pd.Timedelta('1s')), not a plain number"
            )
        raise ValueError(
            f"series time unit {series_unit!r} does not match fitted "
            f"time_unit_={expected_unit!r}"
        )

    def fit(
        self,
        X: Any,  # noqa: GS030 - scikit-learn's X.
        y: Any = None,  # noqa: GS030 - scikit-learn's y.
    ) -> Resample:
        """Infers channel vocabulary, time unit, and default grid spacing.

        Args:
            X: One column of irregular long DataFrames, 1-D/2-D regular
                arrays, wide DataFrames, or missing items.
            y: Ignored; scikit-learn passes it.

        Returns:
            The fitted transformer.

        Raises:
            ValueError: If parameters, items, units, or grid lengths are
                invalid.
        """
        del y
        # A failed fit leaves the resampler unfitted.
        for name in (
            "step_",
            "channels_",
            "n_channels_",
            "time_unit_",
            "_from_regular",
        ):
            self.__dict__.pop(name, None)
        max_length, parsed_step = self._validate_params()
        items = self._extract_items(X)
        valid, regular_flags, channels = _time_irregular.parse_items(items)
        if any(regular_flags) and not all(regular_flags):
            raise ValueError(
                "cannot mix regular arrays (index time) and irregular "
                "time-series DataFrames in one fit context"
            )
        for series, is_regular in zip(valid, regular_flags, strict=True):
            if is_regular and series.channels != channels:
                raise ValueError(
                    f"expected channels {channels}, "
                    f"got positional {series.channels}"
                )
        if valid:
            time_unit = _time_irregular.check_same_time_unit(valid)
            if parsed_step is not None:
                step_val, step_unit = parsed_step
                self._check_unit_match(time_unit, step_unit, from_step=True)
            else:
                gaps: list[_typing.FloatArray] = []
                for series in valid:
                    distinct = np.unique(series.times[series.mask])
                    if distinct.size >= 2:
                        gaps.append(np.diff(distinct))
                if not gaps:
                    raise ValueError(
                        "cannot infer resampling step: no context series has "
                        "two distinct timestamps; pass step explicitly"
                    )
                step_val = float(np.median(np.concatenate(gaps)))
                if not math.isfinite(step_val) or step_val <= 0.0:
                    raise ValueError(
                        "inferred resampling step must be positive and "
                        f"finite; got {step_val!r}"
                    )
            for series in valid:
                _resample_grid_length(
                    series.span, step_val, self.method, max_length
                )
        elif parsed_step is not None:
            step_val, time_unit = parsed_step
        else:
            raise ValueError(
                "cannot infer resampling step: no context series has "
                "two distinct timestamps; pass step explicitly"
            )

        self.step_ = step_val
        self.channels_ = channels
        self.n_channels_ = len(channels)
        self.time_unit_ = time_unit
        self._from_regular: bool | None = (
            bool(regular_flags[0]) if valid else None
        )
        return self

    def _transform_with_spans(
        self,
        X: Any,  # noqa: GS030 - scikit-learn's X.
    ) -> tuple[list[_typing.FloatArray | None], _typing.FloatArray]:
        """Resamples each series and returns per-item observed spans."""
        validation.check_is_fitted(
            self, ("step_", "channels_", "n_channels_", "time_unit_")
        )
        max_length, _ = self._validate_params(parse_step=False)
        items = self._extract_items(X)
        from_regular = getattr(self, "_from_regular", None)
        out: list[_typing.FloatArray | None] = []
        spans = np.full(len(items), np.nan, dtype=np.float64)
        dropped_unknown: list[tuple[str, ...]] = []
        for row, item in enumerate(items):
            if from_regular is not None:
                is_irregular = _time_irregular.looks_like_irregular_frame(item)
                if (
                    from_regular == is_irregular
                    and not _time_irregular.is_missing_series(item)
                ):
                    fitted_kind = (
                        "regular time series"
                        if from_regular
                        else "irregular long DataFrames"
                    )
                    got_kind = (
                        "an irregular long DataFrame"
                        if is_irregular
                        else "a regular time series"
                    )
                    raise ValueError(
                        f"Resample was fitted on {fitted_kind} and cannot"
                        f" transform {got_kind}"
                    )
            series = _time_irregular.parse_optional_item(
                item,
                channels=self.channels_,
                dropped_unknown=dropped_unknown,
            )
            if series is None:
                out.append(None)
                continue
            self._check_unit_match(
                series.time_unit, self.time_unit_, from_step=False
            )
            spans[row] = series.span
            out.append(
                _resample_series(series, self.step_, self.method, max_length)
            )
        _time_irregular.warn_unknown_channels(
            dropped_unknown, channels=self.channels_, n_rows=len(items)
        )
        return out, spans

    def transform(
        self,
        X: Any,  # noqa: GS030 - scikit-learn's X.
    ) -> list[_typing.FloatArray | None]:
        """Resamples each series independently using the fitted ``step_``.

        Args:
            X: One column of time series matching the fitted ``channels_``
                and ``time_unit_``.

        Returns:
            List of float64 arrays of shape ``(grid_len, n_channels_)``, or
            ``None`` for missing items.

        Raises:
            sklearn.exceptions.NotFittedError: If called before :meth:`fit`.
            ValueError: If an item is invalid, exceeds ``max_length``, or
                does not match the fitted regular or irregular layout.
        """
        return self._transform_with_spans(X)[0]

    def _normalize_forward_inputs(
        self, values: Any, times: Any, mask: Any
    ) -> tuple[Any, Any, _typing.FloatArray, _typing.BoolArray]:
        """Validates ``forward`` inputs and returns channel-major arrays."""
        import torch  # noqa: PLC0415 - optional heavy dependency.

        if not torch.is_tensor(values):
            raise ValueError(
                "values in Resample.forward must be a floating-point torch "
                f"tensor; got {type(values).__name__}"
            )
        if not values.is_floating_point():
            raise ValueError(
                "values in Resample.forward must be a floating-point torch "
                f"tensor; got dtype {values.dtype}"
            )
        if (times is None) != (mask is None):
            raise ValueError(
                "pass both times and mask for irregular input, or neither "
                "for regular input"
            )
        if times is None:
            self._check_unit_match("numeric", self.time_unit_, from_step=False)
            if values.ndim == 2:
                vals_t = values[:, None, :]
            elif values.ndim == 3:
                vals_t = values.permute(0, 2, 1)
            else:
                raise ValueError(
                    "regular values in Resample.forward must have shape "
                    "(n, length) or (n, length, n_channels); got "
                    f"{tuple(values.shape)}"
                )
            n, n_channels, raw_len = vals_t.shape
            mask_t = vals_t.isfinite().detach()
            mask_np = mask_t.cpu().numpy()
            times_np = np.broadcast_to(
                np.arange(raw_len, dtype=np.float64), (n, n_channels, raw_len)
            )
        else:
            if not (torch.is_tensor(times) and times.is_floating_point()):
                detail = (
                    f"dtype {times.dtype}"
                    if torch.is_tensor(times)
                    else type(times).__name__
                )
                raise ValueError(
                    "times in Resample.forward must be a floating-point "
                    f"torch tensor; got {detail}"
                )
            if not (torch.is_tensor(mask) and mask.dtype == torch.bool):
                detail = (
                    f"dtype {mask.dtype}"
                    if torch.is_tensor(mask)
                    else type(mask).__name__
                )
                raise ValueError(
                    "mask in Resample.forward must be a boolean torch "
                    f"tensor; got {detail}"
                )
            if values.ndim != 3:
                raise ValueError(
                    "irregular values in Resample.forward must have shape "
                    f"(n, n_channels, length); got {tuple(values.shape)}"
                )
            if times.shape != values.shape or mask.shape != values.shape:
                raise ValueError(
                    "values, times, and mask in Resample.forward must have "
                    f"matching shapes; got {tuple(values.shape)}, "
                    f"{tuple(times.shape)}, and {tuple(mask.shape)}"
                )
            if times.device != values.device or mask.device != values.device:
                raise ValueError(
                    "values, times, and mask in Resample.forward must reside "
                    f"on the same device; got {values.device}, "
                    f"{times.device}, and {mask.device}"
                )
            vals_t = values
            n_channels = int(vals_t.shape[1])
            mask_t = (mask & vals_t.isfinite()).detach()
            times_np = (
                times.detach().to(device="cpu", dtype=torch.float64).numpy()
            )
            mask_np = mask_t.cpu().numpy()
        if n_channels != self.n_channels_:
            raise ValueError(
                f"expected {self.n_channels_} channel(s); got {n_channels}"
            )
        from_regular = getattr(self, "_from_regular", None)
        is_regular = times is None
        if from_regular is not None and from_regular != is_regular:
            if from_regular:
                raise ValueError(
                    "Resample was fitted on regular time series and does not"
                    " accept times or mask in forward"
                )
            raise ValueError(
                "Resample was fitted on irregular long DataFrames and"
                " requires times and mask in forward"
            )
        return vals_t, mask_t, times_np, mask_np

    def _plan_forward_grids(
        self,
        times_np: _typing.FloatArray,
        mask_np: _typing.BoolArray,
        max_length: int,
    ) -> tuple[list[tuple[int, float, float] | None], int]:
        """Computes per-item grid length, ``t0``, and span from times."""
        item_plans: list[tuple[int, float, float] | None] = []
        max_grid_len = 0
        for row in range(mask_np.shape[0]):
            row_mask = mask_np[row]
            if not bool(row_mask.any()):
                item_plans.append(None)
                continue
            obs_times = times_np[row][row_mask]
            if not bool(np.isfinite(obs_times).all()):
                raise ValueError(
                    "observed times in Resample.forward must be finite"
                )
            t0 = float(obs_times.min())
            with np.errstate(over="ignore"):
                rel_all = obs_times - t0
            if not bool(np.isfinite(rel_all).all()):
                raise ValueError(
                    "time span in Resample.forward overflows float64"
                )
            span = float(rel_all.max())
            length = _resample_grid_length(
                span, self.step_, self.method, max_length
            )
            max_grid_len = max(max_grid_len, length)
            item_plans.append((length, t0, span))
        return item_plans, max_grid_len

    def _forward_with_spans(
        self, values: Any, times: Any = None, mask: Any = None
    ) -> tuple[Any, _typing.FloatArray]:
        """Resamples stacked series tensors and returns detached spans."""
        import torch  # noqa: PLC0415 - optional heavy dependency.

        validation.check_is_fitted(
            self, ("step_", "channels_", "n_channels_", "time_unit_")
        )
        max_length, _ = self._validate_params(parse_step=False)
        vals_t, mask_t, times_np, mask_np = self._normalize_forward_inputs(
            values, times, mask
        )
        n, n_channels, _ = vals_t.shape
        safe_vals = torch.where(mask_t, vals_t, 0.0)
        item_plans, max_grid_len = self._plan_forward_grids(
            times_np, mask_np, max_length
        )
        spans = np.full(n, np.nan, dtype=np.float64)
        if n == 0 or max_grid_len == 0:
            return (
                torch.empty(
                    (n, 0, n_channels),
                    dtype=vals_t.dtype,
                    device=vals_t.device,
                ),
                spans,
            )
        out_dtype = vals_t.dtype
        nan_scalar = torch.tensor(
            float("nan"), dtype=out_dtype, device=vals_t.device
        )
        nan_full = nan_scalar.expand(max_grid_len)
        nan_row = nan_scalar.expand(max_grid_len, n_channels)
        row_tensors = []
        for row, plan in enumerate(item_plans):
            if plan is None:
                row_tensors.append(nan_row)
                continue
            length, t0, span = plan
            spans[row] = span
            ch_tensors = []
            for ch in range(n_channels):
                obs_pos = np.flatnonzero(mask_np[row, ch])
                if not obs_pos.size:
                    ch_tensors.append(nan_full)
                    continue
                rel_t = times_np[row, ch, obs_pos] - t0
                order = np.argsort(rel_t, kind="mergesort")
                pos_t = torch.as_tensor(
                    obs_pos[order], dtype=torch.long, device=vals_t.device
                )
                v_sorted = safe_vals[row, ch].index_select(0, pos_t)
                ch_tensors.append(
                    _resample_channel(
                        v_sorted,
                        rel_t[order],
                        length,
                        max_grid_len,
                        self.step_,
                        self.method,
                    )
                )
            row_tensors.append(torch.stack(ch_tensors, dim=1))
        return torch.stack(row_tensors, dim=0), spans

    def forward(self, values: Any, times: Any = None, mask: Any = None) -> Any:
        """Resamples stacked series tensors on torch's autograd graph.

        Accepts either the 3-tensor irregular layout ``(values, times, mask)``
        of shape ``(n, n_channels, length)`` or the 1-tensor regular layout
        ``values`` of shape ``(n, length)`` or ``(n, length, n_channels)``.
        Gradients flow through ``values`` only; ``times`` and ``mask`` are
        detached, non-finite entries in ``values`` are treated as unobserved
        even where ``mask`` is ``True``, and shorter items are right-padded
        with ``NaN``. Reductions run in ``float64`` (``float32`` on MPS)
        before casting back to ``values.dtype``. Passing ``float64``
        ``times`` avoids endpoint drift against the ``1e-12`` grid tolerance
        when ``values`` uses ``float32``.

        Args:
            values: Floating-point torch tensor of values.
            times: Optional floating-point torch tensor of timestamps with
                the same shape and device as ``values``. Must be supplied
                with ``mask``.
            mask: Optional boolean torch tensor with the same shape and
                device as ``values`` marking observed entries.

        Returns:
            Floating-point torch tensor of shape
            ``(n, max_grid_len, n_channels_)`` with the same dtype and device
            as ``values``.

        Raises:
            sklearn.exceptions.NotFittedError: If called before :meth:`fit`.
            ValueError: If shapes, dtypes, devices, units, times, or grid
                lengths are invalid.
        """
        return self._forward_with_spans(values, times, mask)[0]


class Statistics(_SeriesEncoder):
    """Summary statistics of each channel of each time series.

    For regular 1-D/2-D arrays and wide DataFrames, each channel emits the
    13 columns of :data:`STATISTICS`: location, spread, shape, trend, lag-1
    autocorrelation, roughness and length. A statistic that a regular series
    does not define (the skewness of a constant series, the slope of one
    value) is 0.

    For irregular long-format DataFrames with columns
    ``('time', 'channel', 'value')``, ``fit`` locks the encoder to irregular
    inputs and infers ``channels_``, ``n_channels_``, ``time_unit_``, and
    ``lag_edges_``. An all-missing irregular context requires an explicit
    ``lag_range`` and sets ``channels_=(0,)``, matching :class:`Resample`,
    so later irregular frames must include at least one finite observation in
    channel ``0``. Across irregular fits, unknown channels passed alongside at
    least one known channel with a finite observation are dropped with a
    :class:`~lazy.LazyWarning` before computing ``t0`` and ``span``, while
    frames with no finite observation in any known channel raise
    ``ValueError``. Each channel replaces ``autocorrelation`` with
    ``n_lags`` normalized structure-function bins (``structure_function0``
    .. ``structure_function{n_lags - 1}``), computes time-aware ``slope``
    and duplicate-collapsed ``roughness`` per unit time, and appends one
    trailing item-level ``span`` column. Empty structure-function bins and
    ``slope``/``roughness`` with fewer than two distinct timestamps are
    ``NaN``; populated bins and slopes of a constant series are ``0``.
    :doc:`/guide/encoders` gives the equations.

    On irregular fits, :attr:`gradient_kind` is ``"barrier"`` while
    :meth:`forward` accepts ``(values, times, mask)`` of shape
    ``(n, n_channels_, length)`` and keeps gradients in ``values`` only.
    Regular fits keep ``gradient_kind == "differentiable"`` and reject
    non-default ``n_lags`` or ``lag_range``. With one channel, column names
    carry no channel prefix; with more than one, each channel's columns are
    prefixed ``channel0_``, ``channel1_``, and so on (trailing ``span`` is
    unprefixed).

    Attributes:
        n_channels: The number of channels per series; ``None`` (the
            default) takes the number of the first non-missing item in
            ``fit`` (1 for regular 1-D or when all regular fit items are
            missing).
        n_lags: Number of log-spaced structure-function lag bins for
            irregular fits (default 4). Must stay at 4 for regular fits.
        lag_range: Optional ``(low, high)`` bounds for the interior
            structure-function lag cutoffs on irregular fits (positive
            finite numbers for numeric times, or positive timedeltas for
            datetime/timedelta times). Must stay ``None`` for regular fits.
        batch_size: The most series encoded in one batch.
        cache: Whether, or where, to file the embeddings on disk; see
            :class:`~lazy.encoders.BaseEncoder`.
        n_channels_: The number of channels read: ``n_channels``, or the
            context's.
        channels_: Fitted ordered channel vocabulary on irregular fits.
        time_unit_: ``"numeric"`` or ``"seconds"`` on irregular fits.
        lag_edges_: Fitted float64 interior lag bin edges, shape
            ``(n_lags - 1,)``, on irregular fits.
    """

    _UNKEYED: ClassVar[tuple[str, ...]] = (
        *_base.BASE_PARAMS,
        "lag_range",
    )
    _KEYED_UNLESS: ClassVar[dict[str, Any]] = {
        "n_channels": None,
        "n_lags": _DEFAULT_N_LAGS,
        "lag_range": None,
    }
    _IRREGULAR_ITEM_ERROR: ClassVar[str] = (
        "Statistics was fitted on regular time series and cannot transform"
        " irregular long DataFrames; fit on irregular DataFrames or resample"
        " first with [lazy.time.Resample(), ...]. If this is a regular wide"
        " time series using two of ('time', 'channel', 'value'), rename its"
        " columns or pass frame.to_numpy()"
    )

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        n_channels: int | None = None,
        n_lags: int = _DEFAULT_N_LAGS,
        lag_range: tuple[Any, Any] | None = None,
        batch_size: int = 64,
        cache: bool | str | os.PathLike[str] = False,
    ) -> None:
        self.n_channels = n_channels
        self.n_lags = n_lags
        self.lag_range = lag_range
        self.batch_size = batch_size
        self.cache = cache

    @property
    def gradient_kind(self) -> str:  # type: ignore[override]  # By fit.
        """``"barrier"`` for irregular fits, else ``"differentiable"``."""
        if getattr(self, "_from_regular", None) is False:
            return "barrier"
        return "differentiable"

    @property
    def barrier_reason(self) -> str:  # type: ignore[override]  # By fit.
        """Reason for irregular fits, else ``""``."""
        if getattr(self, "_from_regular", None) is False:
            return f"Statistics {_IRREGULAR_BARRIER_TAIL}"
        return ""

    def _is_irregular(self) -> bool:
        """Whether this encoder was fitted on irregular long DataFrames."""
        return getattr(self, "_from_regular", True) is False

    def _fitted_n_lags(self) -> int:
        """Fitted lag bin count on irregular fits, else validated ``n_lags``."""
        if hasattr(self, "lag_edges_"):
            return int(self.lag_edges_.size) + 1
        return _base.positive_integer("n_lags", self.n_lags)

    def _width(self) -> int:
        """The number of statistics per channel times channels (+ span)."""
        if self._is_irregular():
            n_lags = self._fitted_n_lags()
            return (12 + n_lags) * self._width_channels() + 1
        return len(STATISTICS) * self._width_channels()

    def _names(self) -> list[str]:
        """The names of the statistics, per channel (plus trailing span)."""
        if self._is_irregular():
            n_lags = self._fitted_n_lags()
            per_channel = (
                *STATISTICS[:10],
                *(f"structure_function{i}" for i in range(n_lags)),
                "roughness",
                "length",
            )
            return [*self._channel_names(per_channel), "span"]
        return self._channel_names(STATISTICS)

    def _identity_head(self) -> list[str]:
        """Adds fitted irregular vocabulary, unit, and lag edges to cache."""
        head = super()._identity_head()
        if not self._is_irregular():
            return head
        return [
            *head,
            f"irregular:{self.time_unit_}:{self.channels_!r}:"
            f"{self.lag_edges_.tolist()}",
        ]

    def _item_bytes(self, item: Any) -> bytes:
        """Hashes parsed irregular series canonically alongside regular."""
        if isinstance(item, _time_irregular.IrregularSeries):
            return _irregular_item_bytes(item)
        return super()._item_bytes(item)

    def _array(self, item: Any) -> _typing.FloatArray | None:
        """Returns ``None`` on irregular fits; regular path otherwise."""
        if self._is_irregular():
            return None
        return super()._array(item)

    def _as_block_beside(
        self, encoder: _base.BaseEncoder, items: Any
    ) -> _base.BaseEncoder:
        """Accepts irregular long DataFrames as a Tabularizer stats block."""
        if any(
            _time_irregular.looks_like_irregular_frame(item) for item in items
        ):
            channels = getattr(encoder, "n_channels", None)
            if isinstance(channels, int) and not isinstance(channels, bool):
                return self.set_params(n_channels=int(channels))
            return self
        return super()._as_block_beside(encoder, items)

    def _clear_fitted(self) -> None:
        """Clears all fitted attributes so failed refits stay unfitted."""
        for attr in (
            "n_channels_",
            "channels_",
            "time_unit_",
            "lag_edges_",
            "_from_regular",
            "_n_features_out",
        ):
            self.__dict__.pop(attr, None)

    def fit(self, X: Any, y: Any = None) -> Statistics:  # noqa: GS030 - sklearn X, y.
        """Validates parameters and fits regular or irregular layout state.

        Args:
            X: One column of regular time series (1-D/2-D arrays or wide
                DataFrames) or irregular long DataFrames with columns
                ``('time', 'channel', 'value')``.
            y: Ignored; scikit-learn passes it.

        Returns:
            The fitted encoder.

        Raises:
            TypeError: If ``X`` is not a column of items.
            ValueError: If parameters, items, units, or channel counts are
                invalid, regular and irregular items are mixed, or ``X`` is
                a single irregular DataFrame.
        """
        self._clear_fitted()
        try:
            n_lags = _base.positive_integer("n_lags", self.n_lags)
            parsed_range = (
                _parse_lag_range(self.lag_range)
                if self.lag_range is not None
                else None
            )
            items = _extract_series_items(X, owner="Statistics")
            has_irregular, has_regular = _scan_fit_layout(items)
            if has_irregular and has_regular:
                raise ValueError(
                    "cannot mix regular arrays (index time) and irregular "
                    "time-series DataFrames in one fit context"
                )
            if has_irregular or (parsed_range is not None and not has_regular):
                self._fit_irregular(items, n_lags, parsed_range)
                return self
            if n_lags != _DEFAULT_N_LAGS or parsed_range is not None:
                raise ValueError(
                    "n_lags and lag_range apply only to irregular long "
                    "DataFrames; leave them at their defaults for regular "
                    "time series"
                )
            super().fit(X, y)
            self._from_regular = True
            return self
        except BaseException:
            self._clear_fitted()
            raise

    def _fit_irregular(
        self,
        items: Any,
        n_lags: int,
        parsed_range: tuple[float, float, Literal["numeric", "seconds"]] | None,
    ) -> None:
        """Fits irregular channel vocabulary, time unit, and lag bin edges."""
        channels_param = self.n_channels
        if channels_param is not None:
            channels_param = _base.positive_integer(
                "n_channels", channels_param
            )
        valid, regular_flags, channels = _time_irregular.parse_items(items)
        if any(regular_flags):
            raise ValueError(
                "cannot mix regular arrays (index time) and irregular "
                "time-series DataFrames in one fit context"
            )
        if valid:
            time_unit = _time_irregular.check_same_time_unit(valid)
            if parsed_range is not None:
                _check_time_unit_match(
                    time_unit, parsed_range[2], param="lag_range"
                )
        elif parsed_range is not None:
            time_unit = parsed_range[2]
        else:
            raise ValueError(
                "cannot infer structure-function lag bins: no context series "
                "has two distinct timestamps; pass lag_range explicitly"
            )
        if channels_param is not None and channels_param != len(channels):
            raise ValueError(
                f"n_channels={channels_param} does not match the "
                f"{len(channels)} channel(s) inferred from irregular "
                f"DataFrames ({channels})"
            )
        lag_edges = _infer_lag_edges(valid, n_lags, parsed_range)
        self.channels_ = channels
        self.n_channels_ = len(channels)
        self.time_unit_ = time_unit
        self.lag_edges_ = lag_edges
        self._from_regular = False
        _base.BaseEncoder.fit(self, [None])

    @_ensemble.own_precision()
    def transform(self, X: Any) -> _typing.FloatArray:  # noqa: GS030 - sklearn X.
        """The statistics of each series; ``NaN`` for missing or undefined.

        Args:
            X: One column of time series matching the fitted regular or
                irregular layout.

        Returns:
            Float64 array of shape ``(n, n_features_out)``.

        Raises:
            sklearn.exceptions.NotFittedError: If called before :meth:`fit`.
            ValueError: If an item is invalid, does not match the fitted
                layout or time unit, or is a single irregular DataFrame.
        """
        validation.check_is_fitted(self, "_n_features_out")
        if self._is_irregular():
            items = _extract_series_items(X, owner="Statistics")
            return self._transform_irregular(items)
        return super().transform(X)

    def _transform_irregular(self, items: Any) -> _typing.FloatArray:
        """Encodes irregular series, masking undefined cells to ``NaN``."""
        raw = list(items)
        parsed: list[_time_irregular.IrregularSeries | None] = []
        dropped_unknown: list[tuple[str, ...]] = []
        n_unobserved_items = 0
        for item in raw:
            is_irr = _time_irregular.looks_like_irregular_frame(item)
            if not is_irr and not _time_irregular.is_missing_series(item):
                raise ValueError(
                    "Statistics was fitted on irregular long DataFrames and "
                    "cannot transform a regular time series"
                )
            series = _time_irregular.parse_optional_item(
                item,
                channels=self.channels_,
                dropped_unknown=dropped_unknown,
            )
            if series is None:
                parsed.append(None)
                continue
            _check_time_unit_match(series.time_unit, self.time_unit_)
            if not bool(series.mask.any(axis=1).all()):
                n_unobserved_items += 1
            parsed.append(series)
        masks_by_id: dict[int, _typing.BoolArray] = {}
        self._pending_undef_masks: dict[int, _typing.BoolArray] = masks_by_id
        try:
            embeddings = _base.BaseEncoder.transform(self, parsed)
        finally:
            self.__dict__.pop("_pending_undef_masks", None)
        _time_irregular.warn_unknown_channels(
            dropped_unknown, channels=self.channels_, n_rows=len(raw)
        )
        if n_unobserved_items:
            _warnings.warn(
                f"Statistics sets unobserved channel columns to NaN for "
                f"{n_unobserved_items} of {len(raw)} series that have a "
                "channel with no finite value.",
                _warnings.LazyWarning,
            )
        for index, series in enumerate(parsed):
            if series is None:
                continue
            undef = masks_by_id.get(id(series))
            if undef is None:
                undef = _irregular_stats_undefined_mask(series, self.lag_edges_)
            if bool(undef.any()):
                embeddings[index, undef] = np.nan
        return embeddings

    def _encode_1d(
        self, series: list[_typing.FloatArray]
    ) -> _typing.FloatArray:
        """The statistics of each 1-D channel array."""
        return np.array([_statistics(_values_1d(col)) for col in series])

    def _encode(self, items: list[Any]) -> _typing.FloatArray:
        """The statistics of each series across channels."""
        if self._is_irregular():
            masks = self.__dict__.get("_pending_undef_masks")
            rows_irr: list[_typing.FloatArray] = []
            for item in items:
                row_irr, undef = _encode_irregular_stats_row(
                    item, self.lag_edges_
                )
                if masks is not None:
                    masks[id(item)] = undef
                rows_irr.append(row_irr)
            return np.array(rows_irr, dtype=np.float64)
        expected = self._count()
        if expected == 1:
            return np.array([_statistics(_values_1d(item)) for item in items])
        rows: list[list[float]] = []
        for item in items:
            arr = _as_2d_channels(item, expected)
            row: list[float] = []
            for ch in range(arr.shape[1]):
                row.extend(_statistics(_values_1d(arr[:, ch])))
            rows.append(row)
        return np.array(rows)

    def forward(
        self,
        items: Any,
        times: Any = None,
        mask: Any = None,
    ) -> Any:
        """The statistics of stacked or irregular series on torch's graph.

        For regular fits, a quartile's gradient goes to the values it is
        interpolated from, and ``length`` has none. For irregular fits,
        pass ``(values, times, mask)`` of shape ``(n, n_channels_, length)``;
        gradients flow through ``values`` only while ``times`` and ``mask``
        are detached, and ``length``, ``span``, empty lag bins, and
        masked/``NaN`` entries carry zero gradient.

        Args:
            items: For regular fits, float tensor of shape ``(n, length)``
                or ``(n, length, n_channels)``. For irregular fits, float
                tensor of values of shape ``(n, n_channels_, length)``.
            times: Optional floating-point timestamp tensor matching
                ``items`` in shape and device (required with ``mask`` for
                irregular fits).
            mask: Optional boolean observation mask matching ``items`` in
                shape and device (required with ``times`` for irregular
                fits).

        Returns:
            What ``transform`` gives, shape ``(n, n_features_out)``, of the
            dtype and on the device of ``items``.

        Raises:
            sklearn.exceptions.NotFittedError: If called with ``times`` or
                ``mask`` before :meth:`fit`, or on an unfitted irregular
                call.
            ValueError: If irregular inputs are invalid or ``times`` /
                ``mask`` are passed to a regular-fitted encoder.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        if self._is_irregular():
            validation.check_is_fitted(
                self,
                (
                    "_n_features_out",
                    "channels_",
                    "n_channels_",
                    "time_unit_",
                    "lag_edges_",
                ),
            )
            return self._forward_irregular(items, times, mask)
        if times is not None or mask is not None:
            validation.check_is_fitted(self, "_n_features_out")
            raise ValueError(
                "Statistics was fitted on regular time series and does not "
                "accept times or mask"
            )
        stacked = self._stack(items)
        parts = [
            _forward_statistics(stacked[:, :, ch])
            for ch in range(stacked.shape[2])
        ]
        return torch.cat(parts, dim=1)

    def _forward_irregular(self, values: Any, times: Any, mask: Any) -> Any:
        """Computes autograd irregular stats for ``(values, times, mask)``."""
        import torch  # noqa: PLC0415 - optional heavy dependency.

        vals_t, mask_t, times_np, mask_np = _normalize_irregular_forward_inputs(
            "Statistics", values, times, mask, self.n_channels_
        )
        n, n_channels, _ = vals_t.shape
        out_dtype = vals_t.dtype
        per_channel = 12 + self.lag_edges_.size + 1
        if n == 0:
            return torch.empty(
                (0, self._n_features_out),
                dtype=out_dtype,
                device=vals_t.device,
            )
        safe_vals = torch.where(mask_t, vals_t, 0.0)
        plans = _irregular_row_plans("Statistics", times_np, mask_np)
        nan_scalar = torch.tensor(
            float("nan"), dtype=out_dtype, device=vals_t.device
        )
        nan_channel = nan_scalar.expand(per_channel)
        nan_row = nan_scalar.expand(self._n_features_out)
        rows = []
        for row, plan in enumerate(plans):
            if plan is None:
                rows.append(nan_row)
                continue
            t0, span = plan
            parts = []
            for ch in range(n_channels):
                obs_pos = np.flatnonzero(mask_np[row, ch])
                if not obs_pos.size:
                    parts.append(nan_channel)
                    continue
                rel_t = times_np[row, ch, obs_pos] - t0
                order = np.argsort(rel_t, kind="mergesort")
                pos_t = torch.as_tensor(
                    obs_pos[order], dtype=torch.long, device=vals_t.device
                )
                v_sorted = safe_vals[row, ch].index_select(0, pos_t)
                parts.append(
                    _forward_irregular_channel_statistics(
                        v_sorted, rel_t[order], self.lag_edges_, out_dtype
                    )
                )
            parts.append(
                torch.tensor([span], dtype=out_dtype, device=vals_t.device)
            )
            rows.append(torch.cat(parts, dim=0))
        return torch.stack(rows, dim=0)


def _collapse_duplicate_times_np(
    times: _typing.FloatArray, values: _typing.FloatArray
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """Averages ``values`` sharing exact timestamps in sorted ``times``."""
    if times.size < 2 or bool((np.diff(times) > 0.0).all()):
        return times, values
    unique_t, inv = np.unique(times, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    return unique_t, sums / counts


def _structure_function_windows(
    times: _typing.FloatArray, lag_edges: _typing.FloatArray
) -> list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], int]]:
    """Returns ``(left, right, total_pairs)`` per lag bin for sorted times."""
    n = int(times.size)
    bounds = [np.searchsorted(times, times, side="right")]
    abs_t = np.abs(times)
    with np.errstate(over="ignore"):
        for edge in lag_edges.tolist():
            e = float(edge)
            tol = _LAG_EDGE_RTOL * e + 8.0 * _FLOAT64_EPS * abs_t
            bounds.append(np.searchsorted(times, times + e + tol, side="right"))
    bounds.append(np.full(n, n, dtype=np.intp))
    windows: list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], int]] = []
    for idx in range(len(bounds) - 1):
        left = bounds[idx]
        right = np.maximum(bounds[idx + 1], left)
        windows.append((left, right, int((right - left).sum())))
    return windows


def _irregular_stats_undefined_mask(
    series: _time_irregular.IrregularSeries,
    lag_edges: _typing.FloatArray,
) -> _typing.BoolArray:
    """Boolean mask of undefined irregular statistics columns for one item."""
    n_lags = int(lag_edges.size) + 1
    n_channels = series.times.shape[0]
    per_channel = 12 + n_lags
    undef = np.zeros(per_channel * n_channels + 1, dtype=bool)
    for ch in range(n_channels):
        obs = series.mask[ch]
        start = ch * per_channel
        if not bool(obs.any()):
            undef[start : start + per_channel] = True
            continue
        t_ch = series.times[ch, obs]
        if t_ch.size < 2 or t_ch[0] == t_ch[-1]:
            undef[start + 9] = True
            undef[start + 10 + n_lags] = True
        for b, (_, _, total) in enumerate(
            _structure_function_windows(t_ch, lag_edges)
        ):
            if total == 0:
                undef[start + 10 + b] = True
    return undef


def _structure_function_np(
    times: _typing.FloatArray,
    values: _typing.FloatArray,
    mean: float,
    std: float,
    is_const: bool,
    lag_edges: _typing.FloatArray,
) -> tuple[_typing.FloatArray, _typing.BoolArray]:
    """Normalized structure function ``1 - rho(tau)`` with empty-bin mask."""
    windows = _structure_function_windows(times, lag_edges)
    out = np.zeros(len(windows), dtype=np.float64)
    empty = np.zeros(len(windows), dtype=bool)
    if is_const:
        for idx, (_, _, total) in enumerate(windows):
            if total == 0:
                empty[idx] = True
        return out, empty
    z = (values - mean) / std
    s1 = np.concatenate(([0.0], np.cumsum(z)))
    s2 = np.concatenate(([0.0], np.cumsum(z * z)))
    z_sq = z * z
    for idx, (left, right, total) in enumerate(windows):
        if total == 0:
            empty[idx] = True
            continue
        counts = right - left
        sum_sq = float(
            np.sum(
                (s2[right] - s2[left])
                - 2.0 * z * (s1[right] - s1[left])
                + counts * z_sq
            )
        )
        out[idx] = max(0.0, sum_sq) / (2.0 * total)
    return out, empty


def _irregular_channel_statistics(
    times: _typing.FloatArray,
    values: _typing.FloatArray,
    lag_edges: _typing.FloatArray,
) -> tuple[_typing.FloatArray, _typing.BoolArray]:
    """Computes finite stats plus undefined mask for one sorted channel."""
    n = int(values.size)
    n_lags = int(lag_edges.size) + 1
    undef = np.zeros(12 + n_lags, dtype=bool)
    mean = float(values.mean())
    is_const = _is_constant(values)
    quartiles = np.quantile(values, _QUARTILES)
    if is_const:
        std = 0.0
        skewness = 0.0
        kurtosis = 0.0
    else:
        std = float(values.std())
        scaled = (values - mean) / std
        skewness = float(np.mean(scaled**3))
        kurtosis = float(np.mean(scaled**4) - 3.0)
    unique_t, mean_v = _collapse_duplicate_times_np(times, values)
    if unique_t.size < 2:
        slope = 0.0
        roughness = 0.0
        undef[9] = True
        undef[10 + n_lags] = True
    elif is_const:
        slope = 0.0
        roughness = 0.0
    else:
        dt = times - times.mean()
        slope = float((dt @ (values - mean)) / (dt @ dt))
        roughness = float(np.mean(np.abs(np.diff(mean_v)) / np.diff(unique_t)))
    sf, sf_empty = _structure_function_np(
        times, values, mean, std, is_const, lag_edges
    )
    undef[10 : 10 + n_lags] = sf_empty
    row = np.array(
        [
            mean,
            std,
            *quartiles,
            skewness,
            kurtosis,
            slope,
            *sf,
            roughness,
            float(n),
        ],
        dtype=np.float64,
    )
    return row, undef


def _encode_irregular_stats_row(
    series: _time_irregular.IrregularSeries,
    lag_edges: _typing.FloatArray,
) -> tuple[_typing.FloatArray, _typing.BoolArray]:
    """Encodes finite placeholders plus undefined mask for one item."""
    n_channels = series.values.shape[0]
    per_channel = 12 + int(lag_edges.size) + 1
    row = np.zeros(per_channel * n_channels + 1, dtype=np.float64)
    undef = np.zeros(per_channel * n_channels + 1, dtype=bool)
    for ch in range(n_channels):
        obs = series.mask[ch]
        start = ch * per_channel
        if not bool(obs.any()):
            undef[start : start + per_channel] = True
            continue
        ch_row, ch_undef = _irregular_channel_statistics(
            series.times[ch, obs], series.values[ch, obs], lag_edges
        )
        row[start : start + per_channel] = ch_row
        undef[start : start + per_channel] = ch_undef
    row[-1] = series.span
    return row, undef


def _forward_irregular_channel_statistics(
    values_1d: Any,
    times_np: _typing.FloatArray,
    lag_edges: _typing.FloatArray,
    out_dtype: Any,
) -> Any:
    """Computes autograd irregular statistics for one sorted channel."""
    import torch  # noqa: PLC0415 - optional heavy dependency.

    work_dtype = (
        torch.float32 if values_1d.device.type == "mps" else torch.float64
    )
    v = values_1d.to(work_dtype)
    n = int(v.numel())
    zero = v.new_zeros(())
    one = v.new_ones(())
    nan_scalar = v.new_tensor(float("nan"))

    mean = v.mean()
    constant = v.min() == v.max()
    centred = v - mean
    variance = centred.square().mean()
    std_safe = torch.where(constant, one, variance).sqrt()
    std = torch.where(constant, zero, std_safe)
    scaled = centred / std_safe
    skewness = torch.where(constant, zero, scaled.pow(3).mean())
    kurtosis = torch.where(constant, zero, scaled.pow(4).mean() - 3.0)
    quartiles = torch.quantile(v, v.new_tensor(_QUARTILES))

    if times_np.size < 2 or bool((np.diff(times_np) > 0.0).all()):
        unique_t = times_np
        mean_v = v
    else:
        unique_t, inv = np.unique(times_np, return_inverse=True)
        inv_t = torch.as_tensor(inv, dtype=torch.long, device=v.device)
        counts_np = np.bincount(inv)
        cnt_t = torch.as_tensor(counts_np, dtype=work_dtype, device=v.device)
        mean_v = v.new_zeros(unique_t.size).index_add(0, inv_t, v) / cnt_t

    if unique_t.size < 2:
        slope = nan_scalar
        roughness = nan_scalar
    else:
        t_t = torch.as_tensor(times_np, dtype=work_dtype, device=v.device)
        dt = t_t - t_t.mean()
        denom = (dt * dt).sum().clamp(min=torch.finfo(work_dtype).tiny)
        slope = torch.where(constant, zero, (dt * centred).sum() / denom)
        dt_u = torch.as_tensor(
            np.diff(unique_t), dtype=work_dtype, device=v.device
        )
        rough_raw = (mean_v.diff().abs() / dt_u).mean()
        roughness = torch.where(constant, zero, rough_raw)

    windows = _structure_function_windows(times_np, lag_edges)
    z = scaled
    z_sq = z * z
    s1 = torch.cat([zero.reshape(1), torch.cumsum(z, dim=0)], dim=0)
    s2 = torch.cat([zero.reshape(1), torch.cumsum(z_sq, dim=0)], dim=0)
    sf_parts = []
    for left_np, right_np, total in windows:
        if total == 0:
            sf_parts.append(nan_scalar)
            continue
        left_t = torch.as_tensor(left_np, dtype=torch.long, device=v.device)
        right_t = torch.as_tensor(right_np, dtype=torch.long, device=v.device)
        cnt_t = torch.as_tensor(
            right_np - left_np, dtype=work_dtype, device=v.device
        )
        sum_sq = (
            (s2.index_select(0, right_t) - s2.index_select(0, left_t))
            - 2.0
            * z
            * (s1.index_select(0, right_t) - s1.index_select(0, left_t))
            + cnt_t * z_sq
        ).sum()
        sf_val = sum_sq.clamp(min=0.0) / (2.0 * float(total))
        sf_parts.append(torch.where(constant, zero, sf_val))

    out = torch.cat(
        [
            mean.reshape(1),
            std.reshape(1),
            quartiles,
            skewness.reshape(1),
            kurtosis.reshape(1),
            slope.reshape(1),
            torch.stack(sf_parts, dim=0),
            roughness.reshape(1),
            v.new_tensor([float(n)]),
        ],
        dim=0,
    )
    return out.to(out_dtype)


def _forward_statistics(items: Any) -> Any:
    """Computes autograd statistics on one (n, length) channel tensor."""
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    n = items.shape[1]
    mean = items.mean(dim=1, keepdim=True)
    constant = (items.min(dim=1).values == items.max(dim=1).values)[:, None]
    centred = items - mean
    variance = centred.square().mean(dim=1, keepdim=True)
    std = torch.where(constant, 1.0, variance).sqrt()
    scaled = centred / std
    time = torch.arange(n, dtype=items.dtype, device=items.device) - (n - 1) / 2
    shape = torch.stack(
        [
            std[:, 0],
            scaled.pow(3).mean(dim=1),
            scaled.pow(4).mean(dim=1) - 3,
            # 0.5 is its least value above zero, at two values.
            centred @ time / (time @ time).clamp(min=0.5),
            (scaled[:, :-1] * scaled[:, 1:]).sum(dim=1) / n,
            items.diff(dim=1).abs().sum(dim=1) / max(n - 1, 1),
        ],
        dim=1,
    )
    shape = torch.where(constant, 0.0, shape)
    quartiles = torch.quantile(items, items.new_tensor(_QUARTILES), dim=1).T
    return torch.cat(
        [
            mean,
            shape[:, :1],
            quartiles,
            shape[:, 1:],
            torch.full_like(mean, n),
        ],
        dim=1,
    )


def _statistics(series: _typing.FloatArray) -> list[float]:
    """The statistics of one series of finite values, as ``STATISTICS``."""
    n = series.size
    mean = series.mean()
    if _is_constant(series):
        # No spread, shape, trend or correlation. Tested exactly, since
        # x - mean leaves rounding residue that scaling would blow up.
        return [mean, 0.0, *np.quantile(series, _QUARTILES), *[0.0] * 5, n]
    centred = series - mean
    std = series.std()
    scaled = centred / std
    time = np.arange(n) - (n - 1) / 2
    return [
        mean,
        std,
        *np.quantile(series, _QUARTILES),
        np.mean(scaled**3),
        np.mean(scaled**4) - 3,
        time @ centred / (time @ time),
        scaled[:-1] @ scaled[1:] / n,
        np.abs(np.diff(series)).mean(),
        n,
    ]


def _is_constant(series: _typing.FloatArray) -> bool:
    """Whether every value of a series is the same, one value included."""
    return bool(series.min() == series.max())


def _parse_frequency_range(frequency_range: Any) -> tuple[float, float]:
    """Validates ``frequency_range=(f_min, f_max)`` in cycles per time unit."""
    if (
        isinstance(frequency_range, (str, bytes))
        or not isinstance(frequency_range, Sequence)
        or len(frequency_range) != 2
    ):
        raise ValueError(
            "frequency_range must be None or a 2-tuple (f_min, f_max) of "
            f"positive finite numbers; got {frequency_range!r}"
        )
    low, high = frequency_range
    if isinstance(low, (bool, np.bool_)) or isinstance(high, (bool, np.bool_)):
        raise ValueError(
            "frequency_range endpoints must be positive finite numbers; "
            f"got {frequency_range!r}"
        )
    if not (isinstance(low, numbers.Real) and isinstance(high, numbers.Real)):
        raise ValueError(
            "frequency_range endpoints must be positive finite numbers; "
            f"got {frequency_range!r}"
        )
    try:
        f_min = float(low)
        f_max = float(high)
    except OverflowError as error:
        raise ValueError(
            "frequency_range endpoints must be positive finite numbers; "
            f"got {frequency_range!r}"
        ) from error
    if not (math.isfinite(f_min) and math.isfinite(f_max) and 0.0 < f_min):
        raise ValueError(
            "frequency_range endpoints must be positive and finite; "
            f"got {frequency_range!r}"
        )
    if f_min >= f_max:
        raise ValueError(
            "frequency_range must satisfy f_min < f_max; "
            f"got {frequency_range!r}"
        )
    return f_min, f_max


def _infer_frequency_grid(
    valid: Sequence[_time_irregular.IrregularSeries],
    parsed_range: tuple[float, float] | None,
    oversampling: int,
    max_frequencies: int,
) -> tuple[float, float, _typing.FloatArray]:
    """Fits a linear GLS frequency grid ``(f_min, f_max, frequencies)``."""
    gaps, spans = (
        _within_channel_gaps_and_spans(valid)
        if valid
        else (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    )
    if parsed_range is None:
        if not gaps.size:
            raise ValueError(
                "cannot infer periodogram frequencies: no context series has "
                "two distinct timestamps; pass frequency_range explicitly"
            )
        tau_lo = float(np.median(gaps))
        if not math.isfinite(tau_lo) or tau_lo <= 0.0:
            raise ValueError(
                "inferred median time gap must be positive and finite; "
                f"got {tau_lo!r}"
            )
        f_max = 1.0 / (2.0 * tau_lo)
        t_ref = float(np.median(spans))
        if not math.isfinite(t_ref) or t_ref <= 0.0:
            raise ValueError(
                "inferred median time span must be positive and finite; "
                f"got {t_ref!r}"
            )
        f_min = min(1.0 / t_ref, 0.5 * f_max)
    else:
        f_min, f_max = parsed_range
        t_ref = float(np.median(spans)) if spans.size else 1.0 / f_min
        if not math.isfinite(t_ref) or t_ref <= 0.0:
            t_ref = 1.0 / f_min
    df = 1.0 / (float(oversampling) * t_ref)
    ratio = (f_max - f_min) / df
    n_steps = max(1, int(math.ceil(ratio - _GRID_STEP_RTOL * max(1.0, ratio))))
    n_freqs = min(n_steps + 1, max_frequencies)
    if n_freqs == 1:
        freqs = np.array([f_max], dtype=np.float64)
    else:
        freqs = np.linspace(f_min, f_max, n_freqs, dtype=np.float64)
    return f_min, f_max, freqs


def _irregular_octave_bins(
    frequencies: _typing.FloatArray, f_max: float, n_octaves: int
) -> npt.NDArray[np.intp]:
    """Maps positive frequencies to octaves downward from ``f_max``."""
    octave = np.floor(-np.log2(frequencies / f_max) + _GRID_STEP_RTOL).astype(
        int
    )
    return np.clip(octave, 0, n_octaves - 1).astype(np.intp)


def _gls_chunk_size(n_times: int, n_freqs: int) -> int:
    """Chooses frequency block length capping workspace near 1M elements."""
    return max(1, min(n_freqs, _GLS_MAX_BLOCK_ELEMENTS // max(n_times, 1)))


def _gls_basis_block(
    times: _typing.FloatArray, freqs: _typing.FloatArray
) -> tuple[
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.BoolArray,
]:
    """Computes rank-aware 2x2 diagonalized floating-mean GLS basis block."""
    phase = np.outer(2.0 * np.pi * freqs, times)
    c_tilde = np.cos(phase)
    c_tilde -= c_tilde.mean(axis=1, keepdims=True)
    s_tilde = np.sin(phase)
    s_tilde -= s_tilde.mean(axis=1, keepdims=True)
    cc = np.einsum("ij,ij->i", c_tilde, c_tilde)
    ss = np.einsum("ij,ij->i", s_tilde, s_tilde)
    cs = np.einsum("ij,ij->i", c_tilde, s_tilde)
    theta = 0.5 * np.arctan2(2.0 * cs, cc - ss)
    c_th = np.cos(theta)
    s_th = np.sin(theta)
    lam1 = cc * (c_th * c_th) + 2.0 * cs * c_th * s_th + ss * (s_th * s_th)
    lam2 = cc * (s_th * s_th) - 2.0 * cs * c_th * s_th + ss * (c_th * c_th)
    tol = _GLS_EIG_TOL * float(times.size)
    ok1 = lam1 > tol
    ok2 = lam2 > tol
    inv_lam1 = np.where(ok1, 1.0 / np.where(ok1, lam1, 1.0), 0.0)
    inv_lam2 = np.where(ok2, 1.0 / np.where(ok2, lam2, 1.0), 0.0)
    active = ok1 | ok2
    return c_tilde, s_tilde, c_th, s_th, inv_lam1, inv_lam2, active


def _gls_has_active_frequency(
    times: _typing.FloatArray, frequencies: _typing.FloatArray
) -> bool:
    """Whether any frequency in ``frequencies`` has a non-degenerate basis."""
    chunk = _gls_chunk_size(int(times.size), int(frequencies.size))
    for start in range(0, int(frequencies.size), chunk):
        *_, active = _gls_basis_block(times, frequencies[start : start + chunk])
        if bool(active.any()):
            return True
    return False


def _gls_power_np(
    times: _typing.FloatArray,
    centred: _typing.FloatArray,
    yy: float,
    frequencies: _typing.FloatArray,
) -> tuple[_typing.FloatArray, _typing.BoolArray]:
    """Computes chunked floating-mean GLS power in ``[0, 1]``."""
    n_freqs = int(frequencies.size)
    power = np.zeros(n_freqs, dtype=np.float64)
    active = np.zeros(n_freqs, dtype=bool)
    chunk = _gls_chunk_size(int(times.size), n_freqs)
    for start in range(0, n_freqs, chunk):
        stop = min(start + chunk, n_freqs)
        c_tilde, s_tilde, c_th, s_th, inv1, inv2, act = _gls_basis_block(
            times, frequencies[start:stop]
        )
        yc = c_tilde @ centred
        ys = s_tilde @ centred
        r1 = c_th * yc + s_th * ys
        r2 = -s_th * yc + c_th * ys
        raw = (inv1 * r1 * r1 + inv2 * r2 * r2) / yy
        power[start:stop] = np.maximum(raw, 0.0)
        active[start:stop] = act
    return power, active


def _irregular_spectrum_undefined_mask(
    series: _time_irregular.IrregularSeries,
    frequencies: _typing.FloatArray,
    f_max: float,
    n_octaves: int,
) -> _typing.BoolArray:
    """Boolean mask of undefined irregular spectrum columns for one item."""
    n_channels = series.times.shape[0]
    per_channel = n_octaves + 3
    undef = np.zeros(per_channel * n_channels + 1, dtype=bool)
    octaves = _irregular_octave_bins(frequencies, f_max, n_octaves)
    bin_counts = np.bincount(octaves, minlength=n_octaves)
    empty_octaves = bin_counts == 0
    for ch in range(n_channels):
        obs = series.mask[ch]
        start = ch * per_channel
        if not bool(obs.any()):
            undef[start : start + per_channel] = True
            continue
        t_ch = series.times[ch, obs]
        v_ch = series.values[ch, obs]
        if (
            np.unique(t_ch).size < _GLS_MIN_DISTINCT_TIMES
            or _is_constant(v_ch)
            or not _gls_has_active_frequency(t_ch, frequencies)
        ):
            undef[start : start + n_octaves + 1] = True
            continue
        undef[start : start + n_octaves] = empty_octaves
    return undef


def _irregular_channel_power_spectrum(
    times: _typing.FloatArray,
    values: _typing.FloatArray,
    frequencies: _typing.FloatArray,
    f_max: float,
    n_octaves: int,
) -> tuple[_typing.FloatArray, _typing.BoolArray]:
    """Computes finite GLS placeholders plus undefined mask for one channel."""
    per_channel = n_octaves + 3
    out = np.zeros(per_channel, dtype=np.float64)
    undef = np.zeros(per_channel, dtype=bool)
    mean = float(values.mean())
    is_const = _is_constant(values)
    scale = 0.0 if is_const else float(values.std())
    out[-2] = mean
    out[-1] = scale
    if is_const or np.unique(times).size < _GLS_MIN_DISTINCT_TIMES:
        undef[: n_octaves + 1] = True
        return out, undef
    octaves = _irregular_octave_bins(frequencies, f_max, n_octaves)
    empty_octaves = np.bincount(octaves, minlength=n_octaves) == 0
    if not (math.isfinite(scale) and scale > 0.0):
        undef[: n_octaves + 1] = True
        return out, undef
    z = (values - mean) / scale
    zz = float(z @ z)
    power, active = _gls_power_np(times, z, zz, frequencies)
    if not bool(active.any()):
        undef[: n_octaves + 1] = True
        return out, undef
    total = float(power.sum())
    if total <= 0.0:
        undef[: n_octaves + 1] = True
        return out, undef
    octave_power = np.bincount(octaves, weights=power, minlength=n_octaves)
    out[:n_octaves] = np.where(empty_octaves, 0.0, octave_power / total)
    undef[:n_octaves] = empty_octaves
    masked_power = np.where(active, power, -np.inf)
    out[-3] = float(frequencies[int(np.argmax(masked_power))])
    return out, undef


def _encode_irregular_spectrum_row(
    series: _time_irregular.IrregularSeries,
    frequencies: _typing.FloatArray,
    f_max: float,
    n_octaves: int,
) -> tuple[_typing.FloatArray, _typing.BoolArray]:
    """Encodes finite placeholders plus undefined mask for one item."""
    n_channels = series.values.shape[0]
    per_channel = n_octaves + 3
    row = np.zeros(per_channel * n_channels + 1, dtype=np.float64)
    undef = np.zeros(per_channel * n_channels + 1, dtype=bool)
    for ch in range(n_channels):
        obs = series.mask[ch]
        start = ch * per_channel
        if not bool(obs.any()):
            undef[start : start + per_channel] = True
            continue
        ch_row, ch_undef = _irregular_channel_power_spectrum(
            series.times[ch, obs],
            series.values[ch, obs],
            frequencies,
            f_max,
            n_octaves,
        )
        row[start : start + per_channel] = ch_row
        undef[start : start + per_channel] = ch_undef
    row[-1] = series.span
    return row, undef


def _forward_irregular_channel_power_spectrum(
    values_1d: Any,
    times_np: _typing.FloatArray,
    frequencies: _typing.FloatArray,
    f_max: float,
    n_octaves: int,
    out_dtype: Any,
) -> Any:
    """Computes autograd GLS power-spectrum columns for one sorted channel."""
    import torch  # noqa: PLC0415 - optional heavy dependency.

    work_dtype = (
        torch.float32 if values_1d.device.type == "mps" else torch.float64
    )
    v = values_1d.to(work_dtype)
    zero = v.new_zeros(())
    one = v.new_ones(())
    nan_scalar = v.new_tensor(float("nan"))

    mean = v.mean()
    constant = v.min() == v.max()
    centred = v - mean
    variance = centred.square().mean()
    scale_safe = torch.where(constant, one, variance).sqrt()
    scale = torch.where(constant, zero, scale_safe)

    if np.unique(times_np).size < _GLS_MIN_DISTINCT_TIMES:
        nans = nan_scalar.expand(n_octaves + 1)
        return torch.cat([nans, mean.reshape(1), scale.reshape(1)], dim=0).to(
            out_dtype
        )

    octaves_np = _irregular_octave_bins(frequencies, f_max, n_octaves)
    bin_counts = np.bincount(octaves_np, minlength=n_octaves)
    z = centred / scale_safe
    zz_safe = torch.where(constant, one, z.square().sum())
    octave_power = v.new_zeros(n_octaves)
    total_power = zero
    any_active = False
    best_power = -np.inf
    best_freq = float("nan")
    n_freqs = int(frequencies.size)
    chunk = _gls_chunk_size(int(times_np.size), n_freqs)
    for start in range(0, n_freqs, chunk):
        stop = min(start + chunk, n_freqs)
        c_tilde, s_tilde, c_th, s_th, inv1, inv2, act = _gls_basis_block(
            times_np, frequencies[start:stop]
        )
        if not bool(act.any()):
            continue
        any_active = True
        c_t = torch.as_tensor(c_tilde, dtype=work_dtype, device=v.device)
        s_t = torch.as_tensor(s_tilde, dtype=work_dtype, device=v.device)
        c_th_t = torch.as_tensor(c_th, dtype=work_dtype, device=v.device)
        s_th_t = torch.as_tensor(s_th, dtype=work_dtype, device=v.device)
        inv1_t = torch.as_tensor(inv1, dtype=work_dtype, device=v.device)
        inv2_t = torch.as_tensor(inv2, dtype=work_dtype, device=v.device)
        yc = c_t @ z
        ys = s_t @ z
        r1 = c_th_t * yc + s_th_t * ys
        r2 = -s_th_t * yc + c_th_t * ys
        p_chunk = (inv1_t * r1.square() + inv2_t * r2.square()) / zz_safe
        p_chunk = p_chunk.clamp(min=0.0)
        p_masked = np.where(act, _arrays.detached(p_chunk), -np.inf)
        idx_max = int(np.argmax(p_masked))
        cand = float(p_masked[idx_max])
        if cand > best_power:
            best_power = cand
            best_freq = float(frequencies[start + idx_max])
        bins_t = torch.as_tensor(
            octaves_np[start:stop], dtype=torch.long, device=v.device
        )
        octave_power = octave_power.index_add(0, bins_t, p_chunk)
        total_power = total_power + p_chunk.sum()

    if not any_active:
        nans = nan_scalar.expand(n_octaves + 1)
        return torch.cat([nans, mean.reshape(1), scale.reshape(1)], dim=0).to(
            out_dtype
        )

    zero_total = constant | (total_power <= 0.0)
    if bool(zero_total.detach().item()):
        nans = nan_scalar.expand(n_octaves + 1)
        return torch.cat([nans, mean.reshape(1), scale.reshape(1)], dim=0).to(
            out_dtype
        )
    shares = octave_power / total_power
    peak_t = v.new_tensor(best_freq).reshape(1)
    octave_vals = [
        nan_scalar if bin_counts[j] == 0 else shares[j]
        for j in range(n_octaves)
    ]
    return torch.cat(
        [
            torch.stack(octave_vals, dim=0),
            peak_t,
            mean.reshape(1),
            scale.reshape(1),
        ],
        dim=0,
    ).to(out_dtype)


class PowerSpectrum(_SeriesEncoder):
    """The share of each series' variance in each octave of frequency.

    For regular 1-D/2-D arrays and wide DataFrames, non-finite values are
    dropped first and octave ``j`` holds the frequencies above
    :math:`2^{-j-2}` and up to :math:`2^{-j-1}` cycles per sample, with the
    last octave holding everything below. A constant regular series gives
    zeros but for its mean.

    For irregular long-format DataFrames with columns
    ``('time', 'channel', 'value')``, ``fit`` locks the encoder to irregular
    inputs and fits a linear frequency grid ``frequencies_`` (cycles per
    time unit) spanning ``[f_min_, f_max_]``. An all-missing irregular
    context requires ``frequency_range`` and sets ``channels_=(0,)`` and
    ``time_unit_="numeric"``, matching :class:`Resample`, so later irregular
    frames must include at least one finite observation in channel ``0``.
    Across irregular fits, unknown channels passed alongside at least one
    known channel with a finite observation are dropped with a
    :class:`~lazy.LazyWarning` before computing ``t0`` and ``span``, while
    frames with no finite observation in any known channel raise
    ``ValueError``.
    Each channel computes the floating-mean generalized Lomb-Scargle (GLS)
    periodogram with rank-aware 2x2 diagonalization, aggregates power shares
    into octaves downward from ``f_max_``, records ``peak``, ``mean``, and
    ``scale``, and appends one trailing unprefixed item-level ``span``
    column. Empty octaves, constant channels, channels with fewer than four
    distinct timestamps, and fully aliased grids are ``NaN`` for octave
    shares and ``peak`` while keeping ``mean`` and ``scale``. One irregular
    transform costs ``O(n_observations * n_frequencies)`` per channel
    (capped by ``max_frequencies``). :doc:`/guide/encoders` gives the
    equations.

    On irregular fits, :attr:`gradient_kind` is ``"barrier"`` while
    :meth:`forward` accepts ``(values, times, mask)`` of shape
    ``(n, n_channels_, length)`` and keeps gradients in ``values`` only.
    Regular fits keep ``gradient_kind == "differentiable"`` and reject
    non-default ``frequency_range``, ``oversampling``, or
    ``max_frequencies``.

    Attributes:
        n_octaves: The number of octaves.
        n_channels: The number of channels per series; ``None`` takes the
            context's channels (1 for regular 1-D or all missing).
        frequency_range: Optional ``(f_min, f_max)`` bounds in cycles per
            time unit for irregular fits. Must stay ``None`` for regular
            fits.
        oversampling: Linear frequency-grid oversampling factor relative to
            the context median span for irregular fits (default 5). Must
            stay at 5 for regular fits.
        max_frequencies: Upper bound on the number of GLS grid frequencies
            for irregular fits (default 4,096). Must stay at 4,096 for
            regular fits.
        batch_size: The most series encoded in one batch.
        cache: Whether, or where, to file the embeddings on disk; see
            :class:`~lazy.encoders.BaseEncoder`.
        n_channels_: The number of channels read: ``n_channels``, or the
            context's.
        channels_: Fitted ordered channel vocabulary on irregular fits.
        time_unit_: ``"numeric"`` or ``"seconds"`` on irregular fits.
        f_min_: Fitted lower frequency bound (cycles per time unit).
        f_max_: Fitted upper frequency bound (cycles per time unit).
        frequencies_: Fitted float64 linear GLS frequency grid.
    """

    _UNKEYED: ClassVar[tuple[str, ...]] = (
        *_base.BASE_PARAMS,
        "frequency_range",
    )
    _KEYED_UNLESS: ClassVar[dict[str, Any]] = {
        "n_channels": None,
        "frequency_range": None,
        "oversampling": _DEFAULT_OVERSAMPLING,
        "max_frequencies": _DEFAULT_MAX_FREQUENCIES,
    }
    _IRREGULAR_ITEM_ERROR: ClassVar[str] = (
        "PowerSpectrum was fitted on regular time series and cannot transform"
        " irregular long DataFrames; fit on irregular DataFrames or resample"
        " first with [lazy.time.Resample(), ...]. If this is a regular wide"
        " time series using two of ('time', 'channel', 'value'), rename its"
        " columns or pass frame.to_numpy()"
    )

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        n_octaves: int = 8,
        n_channels: int | None = None,
        frequency_range: tuple[float, float] | None = None,
        oversampling: int = _DEFAULT_OVERSAMPLING,
        max_frequencies: int = _DEFAULT_MAX_FREQUENCIES,
        batch_size: int = 64,
        cache: bool | str | os.PathLike[str] = False,
    ) -> None:
        self.n_octaves = n_octaves
        self.n_channels = n_channels
        self.frequency_range = frequency_range
        self.oversampling = oversampling
        self.max_frequencies = max_frequencies
        self.batch_size = batch_size
        self.cache = cache

    @property
    def gradient_kind(self) -> str:  # type: ignore[override]  # By fit.
        """``"barrier"`` for irregular fits, else ``"differentiable"``."""
        if getattr(self, "_from_regular", None) is False:
            return "barrier"
        return "differentiable"

    @property
    def barrier_reason(self) -> str:  # type: ignore[override]  # By fit.
        """Reason for irregular fits, else ``""``."""
        if getattr(self, "_from_regular", None) is False:
            return f"PowerSpectrum {_IRREGULAR_BARRIER_TAIL}"
        return ""

    def _is_irregular(self) -> bool:
        """Whether this encoder was fitted on irregular long DataFrames."""
        return getattr(self, "_from_regular", True) is False

    def _fitted_n_octaves(self) -> int:
        """Fitted octave count once fitted, else validated ``n_octaves``."""
        if hasattr(self, "_n_octaves_"):
            return int(self._n_octaves_)
        return _base.positive_integer("n_octaves", self.n_octaves)

    def _width(self) -> int:
        """Columns per channel times channels (plus trailing span)."""
        per_channel = self._fitted_n_octaves() + 3
        width = per_channel * self._width_channels()
        return width + 1 if self._is_irregular() else width

    def _names(self) -> list[str]:
        """``octave0`` (the highest frequencies) onwards, per channel."""
        n_octaves = self._fitted_n_octaves()
        octaves = (f"octave{j}" for j in range(n_octaves))
        names = self._channel_names([*octaves, "peak", "mean", "scale"])
        return [*names, "span"] if self._is_irregular() else names

    def _identity_head(self) -> list[str]:
        """Adds fitted irregular vocabulary, unit, and frequency grid."""
        head = super()._identity_head()
        if not self._is_irregular():
            return head
        return [
            *head,
            f"irregular:{self.time_unit_}:{self.channels_!r}:"
            f"{self.f_min_!r}:{self.f_max_!r}:{int(self.frequencies_.size)}",
        ]

    def _item_bytes(self, item: Any) -> bytes:
        """Hashes parsed irregular series canonically alongside regular."""
        if isinstance(item, _time_irregular.IrregularSeries):
            return _irregular_item_bytes(item)
        return super()._item_bytes(item)

    def _array(self, item: Any) -> _typing.FloatArray | None:
        """Returns ``None`` on irregular fits; regular path otherwise."""
        if self._is_irregular():
            return None
        return super()._array(item)

    def _clear_fitted(self) -> None:
        """Clears all fitted attributes so failed refits stay unfitted."""
        for attr in (
            "n_channels_",
            "channels_",
            "time_unit_",
            "f_min_",
            "f_max_",
            "frequencies_",
            "_n_octaves_",
            "_from_regular",
            "_n_features_out",
        ):
            self.__dict__.pop(attr, None)

    def fit(self, X: Any, y: Any = None) -> PowerSpectrum:  # noqa: GS030 - sklearn X, y.
        """Validates parameters and fits regular or irregular layout state.

        Args:
            X: One column of regular time series (1-D/2-D arrays or wide
                DataFrames) or irregular long DataFrames with columns
                ``('time', 'channel', 'value')``.
            y: Ignored; scikit-learn passes it.

        Returns:
            The fitted encoder.

        Raises:
            TypeError: If ``X`` is not a column of items.
            ValueError: If parameters, items, units, or channel counts are
                invalid, regular and irregular items are mixed, or ``X`` is
                a single irregular DataFrame.
        """
        self._clear_fitted()
        try:
            n_octaves = _base.positive_integer("n_octaves", self.n_octaves)
            oversampling = _base.positive_integer(
                "oversampling", self.oversampling
            )
            max_frequencies = _base.positive_integer(
                "max_frequencies", self.max_frequencies
            )
            parsed_range = (
                _parse_frequency_range(self.frequency_range)
                if self.frequency_range is not None
                else None
            )
            items = _extract_series_items(X, owner="PowerSpectrum")
            has_irregular, has_regular = _scan_fit_layout(items)
            if has_irregular and has_regular:
                raise ValueError(
                    "cannot mix regular arrays (index time) and irregular "
                    "time-series DataFrames in one fit context"
                )
            if has_irregular or (parsed_range is not None and not has_regular):
                self._fit_irregular(
                    items,
                    n_octaves,
                    parsed_range,
                    oversampling,
                    max_frequencies,
                )
                return self
            if (
                parsed_range is not None
                or oversampling != _DEFAULT_OVERSAMPLING
                or max_frequencies != _DEFAULT_MAX_FREQUENCIES
            ):
                raise ValueError(
                    "frequency_range, oversampling, and max_frequencies apply "
                    "only to irregular long DataFrames; leave them at their "
                    "defaults for regular time series"
                )
            super().fit(X, y)
            self._n_octaves_ = n_octaves
            self._from_regular = True
            return self
        except BaseException:
            self._clear_fitted()
            raise

    def _fit_irregular(
        self,
        items: Any,
        n_octaves: int,
        parsed_range: tuple[float, float] | None,
        oversampling: int,
        max_frequencies: int,
    ) -> None:
        """Fits irregular channel vocabulary, time unit, and GLS grid."""
        channels_param = self.n_channels
        if channels_param is not None:
            channels_param = _base.positive_integer(
                "n_channels", channels_param
            )
        valid, regular_flags, channels = _time_irregular.parse_items(items)
        if any(regular_flags):
            raise ValueError(
                "cannot mix regular arrays (index time) and irregular "
                "time-series DataFrames in one fit context"
            )
        if valid:
            time_unit = _time_irregular.check_same_time_unit(valid)
        elif parsed_range is not None:
            time_unit = "numeric"
        else:
            raise ValueError(
                "cannot infer periodogram frequencies: no context series has "
                "two distinct timestamps; pass frequency_range explicitly"
            )
        if channels_param is not None and channels_param != len(channels):
            raise ValueError(
                f"n_channels={channels_param} does not match the "
                f"{len(channels)} channel(s) inferred from irregular "
                f"DataFrames ({channels})"
            )
        f_min, f_max, frequencies = _infer_frequency_grid(
            valid, parsed_range, oversampling, max_frequencies
        )
        self.channels_ = channels
        self.n_channels_ = len(channels)
        self.time_unit_ = time_unit
        self.f_min_ = f_min
        self.f_max_ = f_max
        self.frequencies_ = frequencies
        self._n_octaves_ = n_octaves
        self._from_regular = False
        _base.BaseEncoder.fit(self, [None])

    @_ensemble.own_precision()
    def transform(self, X: Any) -> _typing.FloatArray:  # noqa: GS030 - sklearn X.
        """Power-spectrum columns of each series; ``NaN`` when undefined.

        Args:
            X: One column of time series matching the fitted regular or
                irregular layout.

        Returns:
            Float64 array of shape ``(n, n_features_out)``.

        Raises:
            sklearn.exceptions.NotFittedError: If called before :meth:`fit`.
            ValueError: If an item is invalid, does not match the fitted
                layout or time unit, or is a single irregular DataFrame.
        """
        validation.check_is_fitted(self, "_n_features_out")
        if self._is_irregular():
            items = _extract_series_items(X, owner="PowerSpectrum")
            return self._transform_irregular(items)
        return super().transform(X)

    def _transform_irregular(self, items: Any) -> _typing.FloatArray:
        """Encodes irregular series, masking undefined cells to ``NaN``."""
        raw = list(items)
        parsed: list[_time_irregular.IrregularSeries | None] = []
        dropped_unknown: list[tuple[str, ...]] = []
        n_unobserved_items = 0
        for item in raw:
            is_irr = _time_irregular.looks_like_irregular_frame(item)
            if not is_irr and not _time_irregular.is_missing_series(item):
                raise ValueError(
                    "PowerSpectrum was fitted on irregular long DataFrames "
                    "and cannot transform a regular time series"
                )
            series = _time_irregular.parse_optional_item(
                item,
                channels=self.channels_,
                dropped_unknown=dropped_unknown,
            )
            if series is None:
                parsed.append(None)
                continue
            _check_time_unit_match(series.time_unit, self.time_unit_)
            if not bool(series.mask.any(axis=1).all()):
                n_unobserved_items += 1
            parsed.append(series)
        masks_by_id: dict[int, _typing.BoolArray] = {}
        self._pending_undef_masks: dict[int, _typing.BoolArray] = masks_by_id
        try:
            embeddings = _base.BaseEncoder.transform(self, parsed)
        finally:
            self.__dict__.pop("_pending_undef_masks", None)
        _time_irregular.warn_unknown_channels(
            dropped_unknown, channels=self.channels_, n_rows=len(raw)
        )
        if n_unobserved_items:
            _warnings.warn(
                f"PowerSpectrum sets unobserved channel columns to NaN for "
                f"{n_unobserved_items} of {len(raw)} series that have a "
                "channel with no finite value.",
                _warnings.LazyWarning,
            )
        n_octaves = self._fitted_n_octaves()
        for index, series in enumerate(parsed):
            if series is None:
                continue
            undef = masks_by_id.get(id(series))
            if undef is None:
                undef = _irregular_spectrum_undefined_mask(
                    series, self.frequencies_, self.f_max_, n_octaves
                )
            if bool(undef.any()):
                embeddings[index, undef] = np.nan
        return embeddings

    def _encode_1d(
        self, series: list[_typing.FloatArray]
    ) -> _typing.FloatArray:
        """Power-spectrum columns of each 1-D channel array."""
        return self._encode_channel(series)

    def _encode_channel(self, items: Sequence[Any]) -> _typing.FloatArray:
        """Power-spectrum columns for a batch of 1-D channel series."""
        rows = np.zeros((len(items), self.n_octaves + 3))
        for row, item in zip(rows, items, strict=True):
            series = _values_1d(item)
            row[-2] = series.mean()
            if _is_constant(series):
                continue
            row[-1] = series.std()
            power = np.abs(np.fft.rfft(series - series.mean())[1:]) ** 2
            if series.size % 2 == 0:
                # The Nyquist term appears once in the variance, the others
                # twice (as k and n - k).
                power[-1] /= 2
            total = power.sum()
            frequency = np.fft.rfftfreq(series.size)[1:]
            octave = _octave_bins(series.size, self.n_octaves)
            row[: self.n_octaves] = np.bincount(octave, power, self.n_octaves)
            row[: self.n_octaves] /= total
            row[-3] = frequency[np.argmax(power)]
        return rows

    def _encode(self, items: list[Any]) -> _typing.FloatArray:
        """The shares, peak, mean and scale across each series' channels."""
        if self._is_irregular():
            n_octaves = self._fitted_n_octaves()
            masks = self.__dict__.get("_pending_undef_masks")
            rows_irr: list[_typing.FloatArray] = []
            for item in items:
                row_irr, undef = _encode_irregular_spectrum_row(
                    item, self.frequencies_, self.f_max_, n_octaves
                )
                if masks is not None:
                    masks[id(item)] = undef
                rows_irr.append(row_irr)
            return np.array(rows_irr, dtype=np.float64)
        expected = self._count()
        if expected == 1:
            return self._encode_channel([_as_1d(item) for item in items])
        arrays = [_as_2d_channels(item, expected) for item in items]
        channels = arrays[0].shape[1]
        return np.hstack(
            [
                self._encode_channel([arr[:, ch] for arr in arrays])
                for ch in range(channels)
            ]
        )

    def _forward_channel(self, items: Any) -> Any:
        """Power spectrum on one stacked channel tensor of shape (n, length)."""
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        n = items.shape[1]
        encoded = items.new_tensor(
            self._encode_channel(list(_arrays.detached(items)))
        )
        mean = items.mean(dim=1, keepdim=True)
        if n < 2:
            # One value has no spectrum and no spread: only its mean.
            return torch.cat([encoded[:, :-2], mean, encoded[:, -1:]], dim=1)
        centred = items - mean
        power = torch.fft.rfft(centred, dim=1)[:, 1:].abs().square()
        if n % 2 == 0:
            power = torch.cat([power[:, :-1], power[:, -1:] / 2], dim=1)
        constant = (items.min(dim=1).values == items.max(dim=1).values)[:, None]
        total = torch.where(constant, 1.0, power.sum(dim=1, keepdim=True))
        bins = torch.as_tensor(
            _octave_bins(n, self.n_octaves), device=items.device
        )
        shares = items.new_zeros((len(items), self.n_octaves)).index_add(
            1, bins, power / total
        )
        shares = torch.where(constant, 0.0, shares)
        variance = items.var(dim=1, correction=0, keepdim=True)
        scale = _arrays.deviation(torch.where(constant, 0.0, variance), 0.0)
        return torch.cat([shares, encoded[:, -3:-2], mean, scale], dim=1)

    def forward(
        self,
        items: Any,
        times: Any = None,
        mask: Any = None,
    ) -> Any:
        """The spectrum of stacked or irregular series on torch's graph.

        For regular fits, ``peak`` has no gradient and comes from
        ``transform``. For irregular fits, pass ``(values, times, mask)`` of
        shape ``(n, n_channels_, length)``; gradients flow through ``values``
        only while ``times`` and ``mask`` are detached, and ``peak``,
        ``span``, empty octaves, constant channels, ``< 4`` distinct-time
        channels, and masked/``NaN`` entries carry zero gradient. Pass
        ``float64`` ``times`` to preserve offset precision before subtracting
        each item's earliest timestamp.

        Args:
            items: For regular fits, float tensor of shape ``(n, length)``
                or ``(n, length, n_channels)``. For irregular fits, float
                tensor of values of shape ``(n, n_channels_, length)``.
            times: Optional floating-point timestamp tensor matching
                ``items`` in shape and device (required with ``mask`` for
                irregular fits).
            mask: Optional boolean observation mask matching ``items`` in
                shape and device (required with ``times`` for irregular
                fits).

        Returns:
            What ``transform`` gives, shape ``(n, n_features_out)``, of the
            dtype and on the device of ``items``.

        Raises:
            sklearn.exceptions.NotFittedError: If called with ``times`` or
                ``mask`` before :meth:`fit`, or on an unfitted irregular
                call.
            ValueError: If irregular inputs are invalid or ``times`` /
                ``mask`` are passed to a regular-fitted encoder.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        if self._is_irregular():
            validation.check_is_fitted(
                self,
                (
                    "_n_features_out",
                    "channels_",
                    "n_channels_",
                    "time_unit_",
                    "f_min_",
                    "f_max_",
                    "frequencies_",
                ),
            )
            return self._forward_irregular(items, times, mask)
        if times is not None or mask is not None:
            validation.check_is_fitted(self, "_n_features_out")
            raise ValueError(
                "PowerSpectrum was fitted on regular time series and does not "
                "accept times or mask"
            )
        stacked = self._stack(items)
        parts = [
            self._forward_channel(stacked[:, :, ch])
            for ch in range(stacked.shape[2])
        ]
        return torch.cat(parts, dim=1)

    def _forward_irregular(self, values: Any, times: Any, mask: Any) -> Any:
        """Computes autograd GLS spectrum for ``(values, times, mask)``."""
        import torch  # noqa: PLC0415 - optional heavy dependency.

        vals_t, mask_t, times_np, mask_np = _normalize_irregular_forward_inputs(
            "PowerSpectrum", values, times, mask, self.n_channels_
        )
        n, n_channels, _ = vals_t.shape
        out_dtype = vals_t.dtype
        n_octaves = self._fitted_n_octaves()
        per_channel = n_octaves + 3
        if n == 0:
            return torch.empty(
                (0, self._n_features_out),
                dtype=out_dtype,
                device=vals_t.device,
            )
        safe_vals = torch.where(mask_t, vals_t, 0.0)
        plans = _irregular_row_plans("PowerSpectrum", times_np, mask_np)
        nan_scalar = torch.tensor(
            float("nan"), dtype=out_dtype, device=vals_t.device
        )
        nan_channel = nan_scalar.expand(per_channel)
        nan_row = nan_scalar.expand(self._n_features_out)
        rows = []
        for row, plan in enumerate(plans):
            if plan is None:
                rows.append(nan_row)
                continue
            t0, span = plan
            parts = []
            for ch in range(n_channels):
                obs_pos = np.flatnonzero(mask_np[row, ch])
                if not obs_pos.size:
                    parts.append(nan_channel)
                    continue
                rel_t = times_np[row, ch, obs_pos] - t0
                order = np.argsort(rel_t, kind="mergesort")
                pos_t = torch.as_tensor(
                    obs_pos[order], dtype=torch.long, device=vals_t.device
                )
                v_sorted = safe_vals[row, ch].index_select(0, pos_t)
                parts.append(
                    _forward_irregular_channel_power_spectrum(
                        v_sorted,
                        rel_t[order],
                        self.frequencies_,
                        self.f_max_,
                        n_octaves,
                        out_dtype,
                    )
                )
            parts.append(
                torch.tensor([span], dtype=out_dtype, device=vals_t.device)
            )
            rows.append(torch.cat(parts, dim=0))
        return torch.stack(rows, dim=0)


class Spectrum(PowerSpectrum):
    """Deprecated alias for :class:`PowerSpectrum`.

    Emits :class:`FutureWarning` on initialization and will be removed in
    lazy 0.13.
    """

    def __init__(  # noqa: D107 - arguments documented on PowerSpectrum.
        self,
        *,
        n_octaves: int = 8,
        n_channels: int | None = None,
        frequency_range: tuple[float, float] | None = None,
        oversampling: int = _DEFAULT_OVERSAMPLING,
        max_frequencies: int = _DEFAULT_MAX_FREQUENCIES,
        batch_size: int = 64,
        cache: bool | str | os.PathLike[str] = False,
    ) -> None:
        _warnings.warn(
            "lazy.time.Spectrum was renamed to lazy.time.PowerSpectrum;"
            " Spectrum will be removed in lazy 0.13",
            FutureWarning,
        )
        super().__init__(
            n_octaves=n_octaves,
            n_channels=n_channels,
            frequency_range=frequency_range,
            oversampling=oversampling,
            max_frequencies=max_frequencies,
            batch_size=batch_size,
            cache=cache,
        )


def _octave_bins(length: int, n_octaves: int) -> npt.NDArray[np.intp]:
    """Maps non-DC ``rfft`` bins of length ``length`` to octave indices."""
    frequency = np.fft.rfftfreq(length)[1:]
    octave = np.floor(-np.log2(2 * frequency)).astype(int)
    return np.minimum(octave, n_octaves - 1).astype(np.intp)


def _welch_nperseg(length: int) -> int:
    """Welch segment length for coherence estimation."""
    return max(4, length // 4)


@functools.lru_cache(maxsize=64)
def _hann_window(length: int) -> _typing.FloatArray:
    """Periodic Hann window matching ``scipy.signal.get_window``."""
    window = 0.5 - 0.5 * np.cos(
        2.0 * np.pi * np.arange(length, dtype=np.float64) / length
    )
    window.setflags(write=False)
    return window


@functools.lru_cache(maxsize=64)
def _cross_correlation_order(
    length: int,
) -> tuple[npt.NDArray[np.intp], _typing.FloatArray]:
    """FFT indices and sample lags ordered by ascending ``abs(lag)``."""
    idx = np.arange(1, length, dtype=np.intp)
    order = np.empty(2 * length - 1, dtype=np.intp)
    order[0] = 0
    order[1::2] = idx
    order[2::2] = 2 * length - idx
    lags = np.empty(2 * length - 1, dtype=np.float64)
    lags[0] = 0.0
    lags[1::2] = idx
    lags[2::2] = -idx
    order.setflags(write=False)
    lags.setflags(write=False)
    return order, lags


def _prescale_1d(
    series: _typing.FloatArray,
) -> tuple[float, float, _typing.FloatArray | None]:
    """Returns ``(mean, scale, z)`` rescaled by peak deviation."""
    mean = float(series.mean())
    if not math.isfinite(mean):
        return mean, 0.0, None
    if series.size < 2 or _is_constant(series):
        return mean, 0.0, None
    centred = series - mean
    peak = float(np.abs(centred).max())
    if peak <= 0.0:
        return mean, 0.0, None
    unit = centred / peak
    std_unit = float(unit.std())
    if std_unit <= 0.0:
        return mean, 0.0, None
    return mean, float(peak * std_unit), unit / std_unit


def _welch_octave_coherence_pair(
    zx: _typing.FloatArray,
    zy: _typing.FloatArray,
    n_octaves: int,
) -> _typing.FloatArray:
    """Welch segment-averaged octave coherence for one standardized pair."""
    n = zx.size
    nperseg = _welch_nperseg(n)
    step = nperseg - nperseg // 2
    if n < nperseg + step:
        return np.zeros(n_octaves, dtype=np.float64)
    win = _hann_window(nperseg)
    xs = np.lib.stride_tricks.sliding_window_view(zx, nperseg)[::step]
    ys = np.lib.stride_tricks.sliding_window_view(zy, nperseg)[::step]
    xs = (xs - xs.mean(axis=1, keepdims=True)) * win
    ys = (ys - ys.mean(axis=1, keepdims=True)) * win
    fx = np.fft.rfft(xs, axis=1)[:, 1:]
    fy = np.fft.rfft(ys, axis=1)[:, 1:]
    pxx = np.sum(fx.real**2 + fx.imag**2, axis=0)
    pyy = np.sum(fy.real**2 + fy.imag**2, axis=0)
    pxy_re = np.sum(fx.real * fy.real + fx.imag * fy.imag, axis=0)
    pxy_im = np.sum(fx.real * fy.imag - fx.imag * fy.real, axis=0)
    den = pxx * pyy
    safe_den = np.where(den > 0.0, den, 1.0)
    cxy = np.where(den > 0.0, (pxy_re**2 + pxy_im**2) / safe_den, 0.0)
    bins = _octave_bins(nperseg, n_octaves)
    counts = np.bincount(bins, minlength=n_octaves)
    sums = np.bincount(bins, cxy, n_octaves)
    return np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)


def _cross_channel_pair(
    first: _typing.FloatArray,
    second: _typing.FloatArray,
    n_octaves: int,
) -> list[float]:
    """Pairwise correlation, peak cross-correlation/lag, and coherence."""
    both = np.isfinite(first) & np.isfinite(second)
    x = first[both]
    y = second[both]
    n = x.size
    width = n_octaves + 3
    if n < 2:
        return [0.0] * width
    _, _, zx = _prescale_1d(x)
    _, _, zy = _prescale_1d(y)
    if zx is None or zy is None:
        return [0.0] * width
    corr0 = float((zx @ zy) / n)
    fft_len = 2 * n
    fx_pad = np.fft.rfft(zx, n=fft_len)
    fy_pad = np.fft.rfft(zy, n=fft_len)
    rho = np.fft.irfft(np.conj(fx_pad) * fy_pad, n=fft_len) / n
    order, lags = _cross_correlation_order(n)
    best = int(np.argmax(np.abs(rho[order])))
    xcorr_peak = float(rho[order[best]])
    xcorr_lag = float(lags[best])
    coherence = _welch_octave_coherence_pair(zx, zy, n_octaves)
    return [corr0, xcorr_peak, xcorr_lag, *coherence.tolist()]


def _encode_cross_channel_item(
    arr: _typing.FloatArray,
    pairs: list[tuple[int, int]],
    n_octaves: int,
) -> _typing.FloatArray:
    """Computes pairwise cross-channel columns and trailing mean/scale."""
    n, channels = arr.shape
    per_pair = n_octaves + 3
    pair_offset = len(pairs) * per_pair
    out = np.zeros(pair_offset + 2 * channels, dtype=np.float64)
    if not np.isfinite(arr).all():
        for ch in range(channels):
            mean, scale, _ = _prescale_1d(_values_1d(arr[:, ch]))
            out[pair_offset + 2 * ch] = mean
            out[pair_offset + 2 * ch + 1] = scale
        for pair_idx, (first, second) in enumerate(pairs):
            start = pair_idx * per_pair
            out[start : start + per_pair] = _cross_channel_pair(
                arr[:, first], arr[:, second], n_octaves
            )
        return out

    means = arr.mean(axis=0)
    const = arr.min(axis=0) == arr.max(axis=0)
    centred = arr - means
    peaks = np.abs(centred).max(axis=0)
    non_const = (~const) & (peaks > 0.0)
    safe_peaks = np.where(non_const, peaks, 1.0)
    unit = np.where(non_const, centred / safe_peaks, 0.0)
    std_unit = unit.std(axis=0)
    active = non_const & (std_unit > 0.0)
    scales = np.where(active, std_unit * safe_peaks, 0.0)
    out[pair_offset::2] = means
    out[pair_offset + 1 :: 2] = scales
    if n < 2 or not pairs or not active.any():
        return out

    zt = np.where(active, unit / np.where(active, std_unit, 1.0), 0.0).T
    fft_len = 2 * n
    fx_pad = np.fft.rfft(zt, n=fft_len, axis=1)
    order, lags = _cross_correlation_order(n)
    nperseg = _welch_nperseg(n)
    step = nperseg - nperseg // 2
    has_welch = n >= nperseg + step
    if has_welch:
        win = _hann_window(nperseg)
        segs = np.lib.stride_tricks.sliding_window_view(zt, nperseg, axis=1)[
            :, ::step, :
        ]
        segs = (segs - segs.mean(axis=2, keepdims=True)) * win
        fw = np.fft.rfft(segs, axis=2)[:, :, 1:]
        pxx = np.sum(fw.real**2 + fw.imag**2, axis=1)
        bins = _octave_bins(nperseg, n_octaves)
        counts = np.bincount(bins, minlength=n_octaves)
        has_bins = counts > 0
        safe_counts = np.maximum(counts, 1)

    for pair_idx, (first, second) in enumerate(pairs):
        if not (active[first] and active[second]):
            continue
        start = pair_idx * per_pair
        out[start] = float((zt[first] @ zt[second]) / n)
        rho = np.fft.irfft(np.conj(fx_pad[first]) * fx_pad[second], n=fft_len)
        rho /= n
        best = int(np.argmax(np.abs(rho[order])))
        out[start + 1] = float(rho[order[best]])
        out[start + 2] = float(lags[best])
        if has_welch:
            pxy_re = np.sum(
                fw[first].real * fw[second].real
                + fw[first].imag * fw[second].imag,
                axis=0,
            )
            pxy_im = np.sum(
                fw[first].real * fw[second].imag
                - fw[first].imag * fw[second].real,
                axis=0,
            )
            den = pxx[first] * pxx[second]
            safe_den = np.where(den > 0.0, den, 1.0)
            cxy = np.where(den > 0.0, (pxy_re**2 + pxy_im**2) / safe_den, 0.0)
            sums = np.bincount(bins, cxy, n_octaves)
            out[start + 3 : start + per_pair] = np.where(
                has_bins, sums / safe_counts, 0.0
            )
    return out


def _infer_dcf_grids(
    valid: Sequence[_time_irregular.IrregularSeries],
    n_lags: int,
    parsed_range: tuple[float, float, Literal["numeric", "seconds"]] | None,
    max_lag_bins: int,
) -> tuple[float, _typing.FloatArray, _typing.FloatArray]:
    """Infers symmetric linear DCF grid and bounded geometric profile edges."""
    if parsed_range is not None:
        tau_lo, tau_max, _ = parsed_range
    else:
        gaps, spans = _within_channel_gaps_and_spans(valid)
        if not gaps.size:
            raise ValueError(
                "cannot infer discrete correlation function lag bins: no "
                "context series has two distinct timestamps; pass lag_range "
                "explicitly"
            )
        tau_lo = float(np.median(gaps))
        if not math.isfinite(tau_lo) or tau_lo <= 0.0:
            raise ValueError(
                "inferred lag lower bound must be positive and finite; "
                f"got {tau_lo!r}"
            )
        tau_max = (
            max(tau_lo, 0.5 * float(np.median(spans))) if spans.size else tau_lo
        )
    ratio = tau_max / tau_lo
    n_steps_raw = max(
        1, int(math.floor(ratio + _GRID_STEP_RTOL * max(1.0, ratio)))
    )
    if n_steps_raw > max_lag_bins:
        n_steps = max_lag_bins
        lag_step = tau_max / float(max_lag_bins)
    else:
        n_steps = n_steps_raw
        lag_step = tau_lo
    lag_grid = np.arange(-n_steps, n_steps + 1, dtype=np.float64) * lag_step
    e0 = 0.5 * lag_step
    if n_lags == 1:
        lag_edges = np.array([e0, tau_max], dtype=np.float64)
    elif tau_max > 1.5 * lag_step:
        lag_edges = np.concatenate(
            ([e0], np.geomspace(1.5 * lag_step, tau_max, n_lags))
        ).astype(np.float64, copy=False)
    else:
        lag_edges = np.geomspace(e0, tau_max, n_lags + 1, dtype=np.float64)
    return float(lag_step), lag_grid, lag_edges


def _dcf_edge_bounds(
    t_a: _typing.FloatArray,
    t_b: _typing.FloatArray,
    edges: _typing.FloatArray,
) -> tuple[list[npt.NDArray[np.intp]], list[npt.NDArray[np.intp]]]:
    """Swap-symmetric ``searchsorted`` bounds for positive edges ``edges``."""
    abs_ta = np.abs(t_a)
    pos_bounds: list[npt.NDArray[np.intp]] = []
    neg_bounds: list[npt.NDArray[np.intp]] = []
    with np.errstate(over="ignore"):
        for edge in edges.tolist():
            e = float(edge)
            tol_pos = _LAG_EDGE_RTOL * e + 8.0 * _FLOAT64_EPS * np.maximum(
                abs_ta, np.abs(t_a + e)
            )
            tol_neg = _LAG_EDGE_RTOL * e + 8.0 * _FLOAT64_EPS * np.maximum(
                abs_ta, np.abs(t_a - e)
            )
            pos_bounds.append(
                np.searchsorted(t_b, t_a + e + tol_pos, side="right")
            )
            neg_bounds.append(
                np.searchsorted(t_b, t_a - e - tol_neg, side="left")
            )
    return pos_bounds, neg_bounds


def _dcf_linear_windows_ordered(
    t_a: _typing.FloatArray,
    t_b: _typing.FloatArray,
    lag_step: float,
    n_steps: int,
) -> list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], int, float]]:
    """Linear DCF windows in tie-break order ``0, +1, -1, +2, -2, ...``."""
    linear_edges = (np.arange(n_steps + 1, dtype=np.float64) + 0.5) * lag_step
    pos, neg = _dcf_edge_bounds(t_a, t_b, linear_edges)
    r0 = np.maximum(pos[0], neg[0])
    windows: list[
        tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], int, float]
    ] = [(neg[0], r0, int((r0 - neg[0]).sum()), 0.0)]
    for k in range(1, n_steps + 1):
        p_left = pos[k - 1]
        p_right = np.maximum(pos[k], p_left)
        windows.append(
            (p_left, p_right, int((p_right - p_left).sum()), k * lag_step)
        )
        n_right = neg[k - 1]
        n_left = np.minimum(neg[k], n_right)
        windows.append(
            (n_left, n_right, int((n_right - n_left).sum()), -k * lag_step)
        )
    return windows


def _dcf_profile_windows(
    t_a: _typing.FloatArray,
    t_b: _typing.FloatArray,
    lag_edges: _typing.FloatArray,
) -> tuple[
    list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], int]],
    list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], int]],
]:
    """Negative and positive geometric profile windows ordered outward."""
    pos, neg = _dcf_edge_bounds(t_a, t_b, lag_edges)
    neg_windows: list[
        tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], int]
    ] = []
    pos_windows: list[
        tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], int]
    ] = []
    for idx in range(int(lag_edges.size) - 1):
        n_right = neg[idx]
        n_left = np.minimum(neg[idx + 1], n_right)
        neg_windows.append((n_left, n_right, int((n_right - n_left).sum())))
        p_left = pos[idx]
        p_right = np.maximum(pos[idx + 1], p_left)
        pos_windows.append((p_left, p_right, int((p_right - p_left).sum())))
    return neg_windows, pos_windows


def _irregular_cross_channel_pair_np(
    t_a: _typing.FloatArray,
    z_a: _typing.FloatArray,
    t_b: _typing.FloatArray,
    z_b: _typing.FloatArray,
    lag_step: float,
    n_steps: int,
    lag_edges: _typing.FloatArray,
    min_pairs: int,
) -> tuple[_typing.FloatArray, _typing.BoolArray]:
    """Prefix-sum Edelson-Krolik DCF features plus undefined mask."""
    n_lags = int(lag_edges.size) - 1
    out = np.zeros(2 * n_lags + 3, dtype=np.float64)
    undef = np.zeros(2 * n_lags + 3, dtype=bool)
    s_b = np.concatenate(([0.0], np.cumsum(z_b)))

    linear_windows = _dcf_linear_windows_ordered(t_a, t_b, lag_step, n_steps)
    left0, right0, total0, _ = linear_windows[0]
    if total0 >= min_pairs:
        out[0] = float((z_a @ (s_b[right0] - s_b[left0])) / total0)
    else:
        undef[0] = True

    has_peak = False
    best_abs = -1.0
    best_val = 0.0
    best_lag = 0.0
    for left, right, total, lag in linear_windows:
        if total < min_pairs:
            continue
        val = float((z_a @ (s_b[right] - s_b[left])) / total)
        abs_val = abs(val)
        if not has_peak or abs_val > best_abs:
            has_peak = True
            best_abs = abs_val
            best_val = val
            best_lag = lag
    if has_peak:
        out[1] = best_val
        out[2] = best_lag
    else:
        undef[1] = True
        undef[2] = True

    neg_windows, pos_windows = _dcf_profile_windows(t_a, t_b, lag_edges)
    for idx, (left, right, total) in enumerate(neg_windows):
        if total >= min_pairs:
            out[3 + idx] = float((z_a @ (s_b[right] - s_b[left])) / total)
        else:
            undef[3 + idx] = True
    for idx, (left, right, total) in enumerate(pos_windows):
        if total >= min_pairs:
            out[3 + n_lags + idx] = float(
                (z_a @ (s_b[right] - s_b[left])) / total
            )
        else:
            undef[3 + n_lags + idx] = True
    return out, undef


def _encode_irregular_cross_channel_row(
    series: _time_irregular.IrregularSeries,
    pairs: list[tuple[int, int]],
    lag_step: float,
    n_steps: int,
    lag_edges: _typing.FloatArray,
    min_pairs: int,
) -> tuple[_typing.FloatArray, _typing.BoolArray]:
    """Encodes finite DCF placeholders plus undefined mask for one item."""
    n_channels = series.values.shape[0]
    n_lags = int(lag_edges.size) - 1
    per_pair = 2 * n_lags + 3
    pair_offset = len(pairs) * per_pair
    width = pair_offset + 2 * n_channels + 1
    row = np.zeros(width, dtype=np.float64)
    undef = np.zeros(width, dtype=bool)
    cached: list[tuple[_typing.FloatArray, _typing.FloatArray] | None] = []
    for ch in range(n_channels):
        obs = series.mask[ch]
        if not bool(obs.any()):
            undef[pair_offset + 2 * ch : pair_offset + 2 * ch + 2] = True
            cached.append(None)
            continue
        t_ch = series.times[ch, obs]
        v_ch = series.values[ch, obs]
        mean, scale, z_ch = _prescale_1d(v_ch)
        row[pair_offset + 2 * ch] = mean
        row[pair_offset + 2 * ch + 1] = scale
        cached.append(None if z_ch is None else (t_ch, z_ch))
    for pair_idx, (first, second) in enumerate(pairs):
        start = pair_idx * per_pair
        entry_a = cached[first]
        entry_b = cached[second]
        if entry_a is None or entry_b is None:
            undef[start : start + per_pair] = True
            continue
        pair_row, pair_undef = _irregular_cross_channel_pair_np(
            entry_a[0],
            entry_a[1],
            entry_b[0],
            entry_b[1],
            lag_step,
            n_steps,
            lag_edges,
            min_pairs,
        )
        row[start : start + per_pair] = pair_row
        undef[start : start + per_pair] = pair_undef
    row[-1] = series.span
    return row, undef


def _irregular_cross_channel_undefined_mask(
    series: _time_irregular.IrregularSeries,
    pairs: list[tuple[int, int]],
    lag_step: float,
    n_steps: int,
    lag_edges: _typing.FloatArray,
    min_pairs: int,
) -> _typing.BoolArray:
    """Boolean mask of undefined irregular CrossChannel columns for one item."""
    n_channels = series.values.shape[0]
    n_lags = int(lag_edges.size) - 1
    per_pair = 2 * n_lags + 3
    pair_offset = len(pairs) * per_pair
    undef = np.zeros(pair_offset + 2 * n_channels + 1, dtype=bool)
    active_times: list[_typing.FloatArray | None] = []
    for ch in range(n_channels):
        obs = series.mask[ch]
        if not bool(obs.any()):
            undef[pair_offset + 2 * ch : pair_offset + 2 * ch + 2] = True
            active_times.append(None)
            continue
        v_ch = series.values[ch, obs]
        _, _, z_ch = _prescale_1d(v_ch)
        active_times.append(None if z_ch is None else series.times[ch, obs])
    for pair_idx, (first, second) in enumerate(pairs):
        start = pair_idx * per_pair
        t_a = active_times[first]
        t_b = active_times[second]
        if t_a is None or t_b is None:
            undef[start : start + per_pair] = True
            continue
        linear_windows = _dcf_linear_windows_ordered(
            t_a, t_b, lag_step, n_steps
        )
        if linear_windows[0][2] < min_pairs:
            undef[start] = True
        if not any(w[2] >= min_pairs for w in linear_windows):
            undef[start + 1] = True
            undef[start + 2] = True
        neg_windows, pos_windows = _dcf_profile_windows(t_a, t_b, lag_edges)
        for idx, (_, _, total) in enumerate(neg_windows):
            if total < min_pairs:
                undef[start + 3 + idx] = True
        for idx, (_, _, total) in enumerate(pos_windows):
            if total < min_pairs:
                undef[start + 3 + n_lags + idx] = True
    return undef


def _prescale_torch_1d(v: Any) -> tuple[Any, Any, Any, Any]:
    """Returns ``(mean, scale, z, active)`` for a 1-D torch tensor."""
    import torch  # noqa: PLC0415 - optional heavy dependency.

    zero = v.new_zeros(())
    one = v.new_ones(())
    if int(v.numel()) == 0:
        nan_s = v.new_tensor(float("nan"))
        return (
            nan_s,
            nan_s,
            v,
            torch.zeros((), dtype=torch.bool, device=v.device),
        )
    mean = v.mean()
    if int(v.numel()) < 2:
        return (
            mean,
            zero,
            v.new_zeros(v.shape),
            torch.zeros((), dtype=torch.bool, device=v.device),
        )
    const = v.min() == v.max()
    centred = v - mean
    peak = centred.detach().abs().max()
    non_const = (~const) & (peak > 0.0)
    safe_peak = torch.where(non_const, peak, one)
    unit = torch.where(non_const, centred / safe_peak, zero)
    var_unit = unit.square().mean()
    active = non_const & (var_unit > 0.0)
    std_unit = _arrays.deviation(torch.where(active, var_unit, zero), 0.0)
    scale = torch.where(active, std_unit * safe_peak, zero)
    safe_std = torch.where(active, std_unit, one)
    z = torch.where(active, unit / safe_std, zero)
    return mean, scale, z, active


def _eval_dcf_windows_torch(
    z_a: Any,
    s_b: Any,
    windows: Sequence[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], int]],
) -> Any:
    """Evaluates populated DCF windows in chunks using detached indices."""
    import torch  # noqa: PLC0415 - optional heavy dependency.

    chunks = []
    for start in range(0, len(windows), _DCF_CHUNK_BINS):
        chunk = windows[start : start + _DCF_CHUNK_BINS]
        left_t = torch.as_tensor(
            np.stack([w[0] for w in chunk]), dtype=torch.long, device=z_a.device
        )
        right_t = torch.as_tensor(
            np.stack([w[1] for w in chunk]), dtype=torch.long, device=z_a.device
        )
        totals_t = z_a.new_tensor([float(w[2]) for w in chunk])
        diffs = s_b[right_t] - s_b[left_t]
        chunks.append((diffs @ z_a) / totals_t)
    return torch.cat(chunks, dim=0)


def _forward_irregular_cross_channel_pair(
    z_a: Any,
    t_a_np: _typing.FloatArray,
    z_b: Any,
    t_b_np: _typing.FloatArray,
    lag_step: float,
    n_steps: int,
    lag_edges: _typing.FloatArray,
    min_pairs: int,
) -> Any:
    """Computes autograd DCF features for one active sorted channel pair."""
    import torch  # noqa: PLC0415 - optional heavy dependency.

    zero = z_a.new_zeros(())
    nan_s = z_a.new_tensor(float("nan"))
    s_b = torch.cat([zero.reshape(1), torch.cumsum(z_b, dim=0)], dim=0)

    linear_windows = _dcf_linear_windows_ordered(
        t_a_np, t_b_np, lag_step, n_steps
    )
    pop_linear = [
        (w[0], w[1], w[2]) for w in linear_windows if w[2] >= min_pairs
    ]
    pop_lags = [w[3] for w in linear_windows if w[2] >= min_pairs]

    if linear_windows[0][2] >= min_pairs:
        corr0 = _eval_dcf_windows_torch(z_a, s_b, [linear_windows[0][:3]])[0]
    else:
        corr0 = nan_s

    if pop_linear:
        pop_dcfs = _eval_dcf_windows_torch(z_a, s_b, pop_linear)
        best = int(np.argmax(np.abs(pop_dcfs.detach().cpu().numpy())))
        xcorr_peak = pop_dcfs[best]
        xcorr_lag = z_a.new_tensor(pop_lags[best])
    else:
        xcorr_peak = nan_s
        xcorr_lag = nan_s

    neg_windows, pos_windows = _dcf_profile_windows(t_a_np, t_b_np, lag_edges)
    profile_parts: list[Any] = []
    for group in (neg_windows, pos_windows):
        pop_group = [w for w in group if w[2] >= min_pairs]
        vals = (
            _eval_dcf_windows_torch(z_a, s_b, pop_group) if pop_group else None
        )
        pos_idx = 0
        for w in group:
            if w[2] >= min_pairs:
                assert vals is not None
                profile_parts.append(vals[pos_idx].reshape(1))
                pos_idx += 1
            else:
                profile_parts.append(nan_s.reshape(1))
    return torch.cat(
        [
            corr0.reshape(1),
            xcorr_peak.reshape(1),
            xcorr_lag.reshape(1),
            *profile_parts,
        ],
        dim=0,
    )


class CrossChannel(_SeriesEncoder):
    """Pairwise cross-channel dependence features for multi-channel series.

    On regular evenly spaced inputs, for each unordered channel pair ``(a, b)``
    with ``a < b``, computes the zero-lag Pearson correlation (``corr0``), the
    signed peak of the biased linear cross-correlation (``xcorr_peak``) and its
    sample lag (``xcorr_lag``, positive when channel ``b`` lags channel ``a``),
    and the Welch segment-averaged magnitude-squared coherence averaged within
    each frequency octave of :class:`PowerSpectrum` (``coherence_octave0``
    through ``coherence_octave{n_octaves - 1}``). Coherence uses
    50%-overlapping Hann-windowed segments of length ``max(4, n // 4)``,
    giving 7 segments for ``n >= 16`` and an independent-noise baseline of
    about ``0.15`` across populated octaves; empty octaves and series shorter
    than 6 samples return ``0``. Trailing per-channel ``mean`` and ``scale``
    columns follow so callers retain the level and spread removed by
    normalization.

    On irregular long-format DataFrames with columns
    ``('time', 'channel', 'value')``, computes the global unclipped Edelson and
    Krolik (1988) discrete correlation function (DCF) directly from
    timestamps without resampling. Fits a fine symmetric linear grid
    (``lag_step_``, ``lag_grid_``, up to ``max_lag_bins`` per side) for
    ``corr0``, ``xcorr_peak``, and ``xcorr_lag``, plus ``n_lags`` signed
    geometric profile bins per side (``dcf_neg0..``, ``dcf_pos0..``) bounded at
    half the median positive within-channel span, per-channel ``mean`` and
    ``scale``, and one trailing item-level ``span``. Unobserved channels (one
    :class:`~lazy.LazyWarning` per call), constant channels (pairs only;
    regular fits keep ``0``), and bins with fewer than ``min_pairs`` pairs
    return ``NaN``. Unknown channels passed to :meth:`transform` alongside at
    least one known channel with a finite observation are dropped with a
    :class:`~lazy.LazyWarning` before computing ``t0`` and ``span``.

    On evenly spaced grids, ``corr0`` matches the regular encoder only while
    ``lag_step_`` stays below twice the sampling step (up to 512 evenly spaced
    samples at the default ``max_lag_bins=128``; above that, the cap widens bin
    0 so ``corr0`` averages lags up to ``lag_step_ / 2``). One irregular
    transform costs ``O(C^2 * (K + n_lags) * n log n)`` time per item and
    ``O((K + n_lags) * n_a)`` memory per pair (linear in ``n``).
    :doc:`/guide/encoders` gives the equations.

    Total output width is ``(n_octaves + 3) * C * (C - 1) // 2 + 2 * C`` on
    regular fits and ``(2 * n_lags + 3) * C * (C - 1) // 2 + 2 * C + 1`` on
    irregular fits for ``C`` channels. Single-channel series emit a
    :class:`~lazy.LazyWarning` on ``fit`` and yield only ``mean`` and ``scale``
    (plus ``span`` on irregular fits). On irregular fits, :attr:`gradient_kind`
    is ``"barrier"`` while :meth:`forward` accepts ``(values, times, mask)``
    of shape ``(n, n_channels_, length)`` with gradients in ``values`` only;
    ``xcorr_lag``, ``span``, empty bins, constant channels, and
    masked/``NaN`` entries carry zero gradient.

    Attributes:
        n_octaves: The number of frequency octaves for coherence bands on
            regular fits. Must stay ``4`` on irregular fits.
        n_channels: The number of channels per series; ``None`` takes the
            first non-missing fit item's channels (1 for 1-D or all missing).
        n_lags: Number of signed geometric DCF profile bins per side on
            irregular fits. Must stay ``4`` on regular fits.
        lag_range: Optional ``(low, high)`` lag range (numeric or timedeltas
            matching ``time_unit_``) overriding inferred DCF lag bounds on
            irregular fits. Must stay ``None`` on regular fits.
        max_lag_bins: Maximum linear DCF grid bins per side on irregular fits.
            Must stay ``128`` on regular fits.
        min_pairs: Minimum observation pairs required for a DCF bin on irregular
            fits. Must stay ``2`` on regular fits.
        batch_size: The most series encoded in one batch.
        cache: Whether, or where, to file the embeddings on disk; see
            :class:`~lazy.encoders.BaseEncoder`.
        n_channels_: The number of channels read: ``n_channels``, or the
            context's.
        channels_: Fitted ordered channel vocabulary on irregular fits.
        time_unit_: ``"numeric"`` or ``"seconds"`` on irregular fits.
        lag_step_: Fitted linear DCF bin step on irregular fits.
        lag_grid_: Fitted symmetric linear DCF lag centers on irregular fits.
        lag_edges_: Fitted positive geometric profile edges, length
            ``n_lags + 1``, on irregular fits.
    """

    _UNKEYED: ClassVar[tuple[str, ...]] = (
        *_base.BASE_PARAMS,
        "lag_range",
    )
    _KEYED_UNLESS: ClassVar[dict[str, Any]] = {
        "n_channels": None,
        "n_lags": _DEFAULT_N_LAGS,
        "lag_range": None,
        "max_lag_bins": _DEFAULT_MAX_LAG_BINS,
        "min_pairs": _DEFAULT_MIN_PAIRS,
    }
    _IRREGULAR_ITEM_ERROR: ClassVar[str] = (
        "CrossChannel was fitted on regular time series and cannot transform"
        " irregular long DataFrames; fit on irregular DataFrames or resample"
        " first with [lazy.time.Resample(), ...]. If this is a regular wide"
        " time series using two of ('time', 'channel', 'value'), rename its"
        " columns or pass frame.to_numpy()"
    )

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        n_octaves: int = _DEFAULT_N_OCTAVES_XCORR,
        n_channels: int | None = None,
        n_lags: int = _DEFAULT_N_LAGS,
        lag_range: tuple[Any, Any] | None = None,
        max_lag_bins: int = _DEFAULT_MAX_LAG_BINS,
        min_pairs: int = _DEFAULT_MIN_PAIRS,
        batch_size: int = 64,
        cache: bool | str | os.PathLike[str] = False,
    ) -> None:
        self.n_octaves = n_octaves
        self.n_channels = n_channels
        self.n_lags = n_lags
        self.lag_range = lag_range
        self.max_lag_bins = max_lag_bins
        self.min_pairs = min_pairs
        self.batch_size = batch_size
        self.cache = cache

    @property
    def gradient_kind(self) -> str:  # type: ignore[override]  # By fit.
        """``"barrier"`` for irregular fits, else ``"differentiable"``."""
        if getattr(self, "_from_regular", None) is False:
            return "barrier"
        return "differentiable"

    @property
    def barrier_reason(self) -> str:  # type: ignore[override]  # By fit.
        """Reason for irregular fits, else ``""``."""
        if getattr(self, "_from_regular", None) is False:
            return f"CrossChannel {_IRREGULAR_BARRIER_TAIL}"
        return ""

    def _is_irregular(self) -> bool:
        """Whether this encoder was fitted on irregular long DataFrames."""
        return getattr(self, "_from_regular", True) is False

    def _fitted_n_lags(self) -> int:
        """Fitted geometric profile bin count per side on irregular fits."""
        if hasattr(self, "lag_edges_"):
            return int(self.lag_edges_.size) - 1
        return _base.positive_integer("n_lags", self.n_lags)

    def _fitted_min_pairs(self) -> int:
        """Fitted minimum pair count on irregular fits."""
        if hasattr(self, "_min_pairs_"):
            return int(self._min_pairs_)
        return _base.positive_integer("min_pairs", self.min_pairs)

    def _fitted_n_octaves(self) -> int:
        """Fitted octave count on regular fits (safe after ``set_params``)."""
        if hasattr(self, "_n_octaves_"):
            return int(self._n_octaves_)
        return _base.positive_integer("n_octaves", self.n_octaves)

    def _clear_fitted(self) -> None:
        """Clears all fitted attributes so failed refits stay unfitted."""
        for attr in (
            "n_channels_",
            "channels_",
            "time_unit_",
            "lag_step_",
            "lag_grid_",
            "lag_edges_",
            "_n_lags_",
            "_n_octaves_",
            "_min_pairs_",
            "_from_regular",
            "_n_features_out",
        ):
            self.__dict__.pop(attr, None)

    def fit(self, X: Any, y: Any = None) -> CrossChannel:  # noqa: GS030 - sklearn X, y.
        """Validates parameters and fits regular or irregular layout state.

        Emits a :class:`~lazy.LazyWarning` when fitted on a single channel.

        Args:
            X: One column of regular time series (1-D/2-D arrays or wide
                DataFrames) or irregular long DataFrames with columns
                ``('time', 'channel', 'value')``.
            y: Ignored; scikit-learn passes it.

        Returns:
            The fitted encoder.

        Raises:
            TypeError: If ``X`` is not a column of items.
            ValueError: If parameters, items, units, or channel counts are
                invalid, regular and irregular items are mixed, or ``X`` is
                a single irregular DataFrame.
        """
        self._clear_fitted()
        try:
            n_octaves = _base.positive_integer("n_octaves", self.n_octaves)
            n_lags = _base.positive_integer("n_lags", self.n_lags)
            max_lag_bins = _base.positive_integer(
                "max_lag_bins", self.max_lag_bins
            )
            min_pairs = _base.positive_integer("min_pairs", self.min_pairs)
            parsed_range = (
                _parse_lag_range(self.lag_range)
                if self.lag_range is not None
                else None
            )
            items = _extract_series_items(X, owner="CrossChannel")
            has_irregular, has_regular = _scan_fit_layout(items)
            if has_irregular and has_regular:
                raise ValueError(
                    "cannot mix regular arrays (index time) and irregular "
                    "time-series DataFrames in one fit context"
                )
            if has_irregular or (parsed_range is not None and not has_regular):
                if n_octaves != _DEFAULT_N_OCTAVES_XCORR:
                    raise ValueError(
                        "n_octaves applies only to regular time series; use "
                        "n_lags, lag_range, max_lag_bins, and min_pairs for "
                        "irregular long DataFrames"
                    )
                self._fit_irregular(
                    items, n_lags, parsed_range, max_lag_bins, min_pairs
                )
            else:
                if (
                    n_lags != _DEFAULT_N_LAGS
                    or parsed_range is not None
                    or max_lag_bins != _DEFAULT_MAX_LAG_BINS
                    or min_pairs != _DEFAULT_MIN_PAIRS
                ):
                    raise ValueError(
                        "n_lags, lag_range, max_lag_bins, and min_pairs apply "
                        "only to irregular long DataFrames; leave them at "
                        "their defaults for regular time series"
                    )
                super().fit(X, y)
                self._n_octaves_ = n_octaves
                self._from_regular = True
            if self.n_channels_ == 1:
                _warnings.warn(
                    "CrossChannel computes pairwise features between channels"
                    " and received n_channels=1; emitting only mean and scale"
                    " columns.",
                    _warnings.LazyWarning,
                )
            return self
        except BaseException:
            self._clear_fitted()
            raise

    def _fit_irregular(
        self,
        items: Any,
        n_lags: int,
        parsed_range: tuple[float, float, Literal["numeric", "seconds"]] | None,
        max_lag_bins: int,
        min_pairs: int,
    ) -> None:
        """Fits irregular channel vocabulary, time unit, and DCF lag grids."""
        channels_param = self.n_channels
        if channels_param is not None:
            channels_param = _base.positive_integer(
                "n_channels", channels_param
            )
        valid, regular_flags, channels = _time_irregular.parse_items(items)
        if any(regular_flags):
            raise ValueError(
                "cannot mix regular arrays (index time) and irregular "
                "time-series DataFrames in one fit context"
            )
        if valid:
            time_unit = _time_irregular.check_same_time_unit(valid)
            if parsed_range is not None:
                _check_time_unit_match(
                    time_unit, parsed_range[2], param="lag_range"
                )
        elif parsed_range is not None:
            time_unit = parsed_range[2]
        else:
            raise ValueError(
                "cannot infer discrete correlation function lag bins: no "
                "context series has two distinct timestamps; pass lag_range "
                "explicitly"
            )
        if channels_param is not None and channels_param != len(channels):
            raise ValueError(
                f"n_channels={channels_param} does not match the "
                f"{len(channels)} channel(s) inferred from irregular "
                f"DataFrames ({channels})"
            )
        lag_step, lag_grid, lag_edges = _infer_dcf_grids(
            valid, n_lags, parsed_range, max_lag_bins
        )
        self.channels_ = channels
        self.n_channels_ = len(channels)
        self.time_unit_ = time_unit
        self.lag_step_ = lag_step
        self.lag_grid_ = lag_grid
        self.lag_edges_ = lag_edges
        self._n_lags_ = n_lags
        self._min_pairs_ = min_pairs
        self._from_regular = False
        _base.BaseEncoder.fit(self, [None])

    def _pairs(self) -> list[tuple[int, int]]:
        """Ordered channel pairs ``(a, b)`` with ``0 <= a < b < n_channels``."""
        channels = self._width_channels()
        pairs: list[tuple[int, int]] = []
        for first in range(channels):
            for second in range(first + 1, channels):
                pairs.append((first, second))
        return pairs

    def _per_pair(self) -> int:
        """Validated feature count per channel pair."""
        if self._is_irregular():
            return 2 * self._fitted_n_lags() + 3
        return self._fitted_n_octaves() + 3

    def _width(self) -> int:
        """Pairwise feature count plus per-channel stats (and trailing span)."""
        width = (
            len(self._pairs()) * self._per_pair() + 2 * self._width_channels()
        )
        return width + 1 if self._is_irregular() else width

    def _names(self) -> list[str]:
        """Pairwise names in lexicographic order, then channel stats."""
        names: list[str] = []
        irregular = self._is_irregular()
        for first, second in self._pairs():
            prefix = f"pair{first}_{second}_"
            names.append(f"{prefix}corr0")
            names.append(f"{prefix}xcorr_peak")
            names.append(f"{prefix}xcorr_lag")
            if irregular:
                n_lags = self._fitted_n_lags()
                for idx in range(n_lags):
                    names.append(f"{prefix}dcf_neg{idx}")
                for idx in range(n_lags):
                    names.append(f"{prefix}dcf_pos{idx}")
            else:
                for octave in range(self._fitted_n_octaves()):
                    names.append(f"{prefix}coherence_octave{octave}")
        names.extend(self._channel_names(["mean", "scale"]))
        if irregular:
            names.append("span")
        return names

    def _identity_head(self) -> list[str]:
        """Adds fitted irregular vocabulary, unit, and DCF lag grids."""
        head = super()._identity_head()
        if not self._is_irregular():
            return head
        return [
            *head,
            f"irregular:{self.time_unit_}:{self.channels_!r}:"
            f"{self.lag_step_!r}:{int(self.lag_grid_.size)}:"
            f"{self.lag_edges_.tolist()}:{self._fitted_min_pairs()}",
        ]

    def _item_bytes(self, item: Any) -> bytes:
        """Hashes parsed irregular series canonically alongside regular."""
        if isinstance(item, _time_irregular.IrregularSeries):
            return _irregular_item_bytes(item)
        return super()._item_bytes(item)

    def _array(self, item: Any) -> _typing.FloatArray | None:
        """Returns ``None`` on irregular fits; regular path otherwise."""
        if self._is_irregular():
            return None
        return super()._array(item)

    @_ensemble.own_precision()
    def transform(self, X: Any) -> _typing.FloatArray:  # noqa: GS030 - sklearn X.
        """Cross-channel features; ``NaN`` for missing or undefined entries.

        Args:
            X: One column of time series matching the fitted regular or
                irregular layout.

        Returns:
            Float64 array of shape ``(n, n_features_out)``.

        Raises:
            sklearn.exceptions.NotFittedError: If called before :meth:`fit`.
            ValueError: If an item is invalid, does not match the fitted
                layout or time unit, or is a single irregular DataFrame.
        """
        validation.check_is_fitted(self, "_n_features_out")
        if self._is_irregular():
            items = _extract_series_items(X, owner="CrossChannel")
            return self._transform_irregular(items)
        return super().transform(X)

    def _transform_irregular(self, items: Any) -> _typing.FloatArray:
        """Encodes irregular series, masking undefined DCF cells to ``NaN``."""
        raw = list(items)
        parsed: list[_time_irregular.IrregularSeries | None] = []
        dropped_unknown: list[tuple[str, ...]] = []
        n_unobserved_items = 0
        for item in raw:
            is_irr = _time_irregular.looks_like_irregular_frame(item)
            if not is_irr and not _time_irregular.is_missing_series(item):
                raise ValueError(
                    "CrossChannel was fitted on irregular long DataFrames "
                    "and cannot transform a regular time series"
                )
            series = _time_irregular.parse_optional_item(
                item,
                channels=self.channels_,
                dropped_unknown=dropped_unknown,
            )
            if series is None:
                parsed.append(None)
                continue
            _check_time_unit_match(series.time_unit, self.time_unit_)
            if not bool(series.mask.any(axis=1).all()):
                n_unobserved_items += 1
            parsed.append(series)
        masks_by_id: dict[int, _typing.BoolArray] = {}
        self._pending_undef_masks: dict[int, _typing.BoolArray] = masks_by_id
        try:
            embeddings = _base.BaseEncoder.transform(self, parsed)
        finally:
            self.__dict__.pop("_pending_undef_masks", None)
        _time_irregular.warn_unknown_channels(
            dropped_unknown, channels=self.channels_, n_rows=len(raw)
        )
        if n_unobserved_items:
            _warnings.warn(
                f"CrossChannel sets unobserved channel columns to NaN for "
                f"{n_unobserved_items} of {len(raw)} series that have a "
                "channel with no finite value.",
                _warnings.LazyWarning,
            )
        pairs = self._pairs()
        n_steps = int(self.lag_grid_.size) // 2
        min_pairs = self._fitted_min_pairs()
        for index, series in enumerate(parsed):
            if series is None:
                continue
            undef = masks_by_id.get(id(series))
            if undef is None:
                undef = _irregular_cross_channel_undefined_mask(
                    series,
                    pairs,
                    self.lag_step_,
                    n_steps,
                    self.lag_edges_,
                    min_pairs,
                )
            if bool(undef.any()):
                embeddings[index, undef] = np.nan
        return embeddings

    def _encode(self, items: list[Any]) -> _typing.FloatArray:
        """Computes pairwise features and channel stats for one batch."""
        if self._is_irregular():
            masks = self.__dict__.get("_pending_undef_masks")
            pairs = self._pairs()
            n_steps = int(self.lag_grid_.size) // 2
            min_pairs = self._fitted_min_pairs()
            rows_irr: list[_typing.FloatArray] = []
            for item in items:
                row_irr, undef = _encode_irregular_cross_channel_row(
                    item,
                    pairs,
                    self.lag_step_,
                    n_steps,
                    self.lag_edges_,
                    min_pairs,
                )
                if masks is not None:
                    masks[id(item)] = undef
                rows_irr.append(row_irr)
            return np.asarray(rows_irr, dtype=np.float64)
        expected = self._count()
        pairs = self._pairs()
        n_octaves = self._fitted_n_octaves()
        rows = [
            _encode_cross_channel_item(
                _as_2d_channels(item, expected), pairs, n_octaves
            )
            for item in items
        ]
        return np.asarray(rows, dtype=np.float64)

    def _fill_partial_channels(
        self,
        embeddings: _typing.FloatArray,
        partial: list[tuple[int, _typing.FloatArray, npt.NDArray[np.bool_]]],
        expected: int,
    ) -> None:
        """Fills observed pair features and channel stats for partial items."""
        pairs = self._pairs()
        per_pair = self._per_pair()
        n_octaves = self._fitted_n_octaves()
        pair_offset = len(pairs) * per_pair
        for index, arr, observed in partial:
            for pair_idx, (first, second) in enumerate(pairs):
                if observed[first] and observed[second]:
                    start = pair_idx * per_pair
                    embeddings[index, start : start + per_pair] = (
                        _cross_channel_pair(
                            arr[:, first], arr[:, second], n_octaves
                        )
                    )
            for ch in range(expected):
                if observed[ch]:
                    mean, scale, _ = _prescale_1d(_values_1d(arr[:, ch]))
                    embeddings[index, pair_offset + 2 * ch] = mean
                    embeddings[index, pair_offset + 2 * ch + 1] = scale

    def forward(
        self,
        items: Any,
        times: Any = None,
        mask: Any = None,
    ) -> Any:
        """Pairwise cross-channel features and stats on torch's autograd graph.

        For regular fits, ``xcorr_lag`` is selected from detached ``argmax``
        indices and has zero gradient, matching :class:`PowerSpectrum`'s
        ``peak``. For irregular fits, pass ``(values, times, mask)`` of shape
        ``(n, n_channels_, length)``; gradients flow through ``values`` only
        while ``times`` and ``mask`` are detached, and ``xcorr_lag``, ``span``,
        empty bins, constant channels, and masked/``NaN`` entries carry zero
        gradient. Pass ``float64`` ``times`` to preserve offset precision
        before subtracting each item's earliest timestamp.

        Args:
            items: For regular fits, float tensor of shape ``(n, length)`` or
                ``(n, length, n_channels)``. For irregular fits, float tensor
                of values of shape ``(n, n_channels_, length)``.
            times: Optional floating-point timestamp tensor matching ``items``
                in shape and device (required with ``mask`` for irregular
                fits).
            mask: Optional boolean observation mask matching ``items`` in shape
                and device (required with ``times`` for irregular fits).

        Returns:
            What ``transform`` gives, shape ``(n, n_features_out)``, of the
            dtype and on the device of ``items``.

        Raises:
            sklearn.exceptions.NotFittedError: If called with ``times`` or
                ``mask`` before :meth:`fit`, or on an unfitted irregular call.
            ValueError: If irregular inputs are invalid or ``times`` / ``mask``
                are passed to a regular-fitted encoder.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        if self._is_irregular():
            validation.check_is_fitted(
                self,
                (
                    "_n_features_out",
                    "channels_",
                    "n_channels_",
                    "time_unit_",
                    "lag_step_",
                    "lag_grid_",
                    "lag_edges_",
                ),
            )
            return self._forward_irregular(items, times, mask)
        if times is not None or mask is not None:
            validation.check_is_fitted(self, "_n_features_out")
            raise ValueError(
                "CrossChannel was fitted on regular time series and does not "
                "accept times or mask"
            )
        stacked = self._stack(items)
        batch, n, channels = stacked.shape
        mean = stacked.mean(dim=1)
        const = stacked.amin(dim=1) == stacked.amax(dim=1)
        centred = stacked - mean[:, None, :]
        peak = centred.detach().abs().amax(dim=1, keepdim=True)
        non_const = (~const) & (peak[:, 0, :] > 0.0)
        safe_peak = torch.where(non_const[:, None, :], peak, 1.0)
        unit = torch.where(non_const[:, None, :], centred / safe_peak, 0.0)
        var_unit = unit.square().mean(dim=1)
        active = non_const & (var_unit > 0.0)
        std_unit = _arrays.deviation(torch.where(active, var_unit, 0.0), 0.0)
        scale = std_unit * safe_peak[:, 0, :]
        safe_std_unit = torch.where(active, std_unit, 1.0)
        z = torch.where(
            active[:, None, :], unit / safe_std_unit[:, None, :], 0.0
        )
        stats = torch.stack([mean, scale], dim=2).reshape(batch, 2 * channels)

        pairs = self._pairs()
        if not pairs:
            return stats
        if n < 2:
            zeros = stacked.new_zeros((batch, len(pairs) * self._per_pair()))
            return torch.cat([zeros, stats], dim=1)

        n_octaves = self._fitted_n_octaves()
        fft_len = 2 * n
        fx_pad = torch.fft.rfft(z, n=fft_len, dim=1)
        order, lags = _cross_correlation_order(n)
        order_t = torch.tensor(order, dtype=torch.long, device=stacked.device)
        lags_t = stacked.new_tensor(lags)

        nperseg = _welch_nperseg(n)
        step = nperseg - nperseg // 2
        has_welch = n >= nperseg + step
        if has_welch:
            win = stacked.new_tensor(_hann_window(nperseg))
            segs = z.unfold(1, nperseg, step)
            segs = (segs - segs.mean(dim=-1, keepdim=True)) * win
            fw = torch.fft.rfft(segs, dim=-1)[..., 1:]
            pxx = (fw.real.square() + fw.imag.square()).sum(dim=1)
            bins = _octave_bins(nperseg, n_octaves)
            counts = np.bincount(bins, minlength=n_octaves)
            bins_t = torch.as_tensor(
                bins, dtype=torch.long, device=stacked.device
            )
            counts_t = stacked.new_tensor(np.maximum(counts, 1))
            has_bins = torch.as_tensor(
                counts > 0, dtype=torch.bool, device=stacked.device
            )[None, :]

        pair_parts: list[Any] = []
        for first, second in pairs:
            pair_active = active[:, first] & active[:, second]
            corr0 = torch.where(
                pair_active, (z[:, :, first] * z[:, :, second]).mean(dim=1), 0.0
            )
            rho = (
                torch.fft.irfft(
                    torch.conj(fx_pad[:, :, first]) * fx_pad[:, :, second],
                    n=fft_len,
                    dim=1,
                )
                / n
            )
            ordered_rho = rho[:, order_t]
            best = ordered_rho.detach().abs().argmax(dim=1)
            xcorr_peak = torch.where(
                pair_active, ordered_rho.gather(1, best[:, None])[:, 0], 0.0
            )
            xcorr_lag = torch.where(pair_active, lags_t[best], 0.0)
            if has_welch:
                fa = fw[:, :, first, :]
                fb = fw[:, :, second, :]
                pxy_re = (fa.real * fb.real + fa.imag * fb.imag).sum(dim=1)
                pxy_im = (fa.real * fb.imag - fa.imag * fb.real).sum(dim=1)
                den = pxx[:, first, :] * pxx[:, second, :]
                coh_ok = pair_active[:, None] & (den > 0.0)
                safe_den = torch.where(coh_ok, den, 1.0)
                cxy = torch.where(
                    coh_ok, (pxy_re.square() + pxy_im.square()) / safe_den, 0.0
                )
                sums = stacked.new_zeros((batch, n_octaves)).index_add(
                    1, bins_t, cxy
                )
                coherence = torch.where(has_bins, sums / counts_t[None, :], 0.0)
            else:
                coherence = stacked.new_zeros((batch, n_octaves))
            pair_parts.append(
                torch.cat(
                    [
                        corr0[:, None],
                        xcorr_peak[:, None],
                        xcorr_lag[:, None],
                        coherence,
                    ],
                    dim=1,
                )
            )
        return torch.cat([*pair_parts, stats], dim=1)

    def _forward_irregular(self, values: Any, times: Any, mask: Any) -> Any:
        """Computes autograd irregular DCF for ``(values, times, mask)``."""
        import torch  # noqa: PLC0415 - optional heavy dependency.

        vals_t, mask_t, times_np, mask_np = _normalize_irregular_forward_inputs(
            "CrossChannel", values, times, mask, self.n_channels_
        )
        n, n_channels, _ = vals_t.shape
        out_dtype = vals_t.dtype
        work_dtype = (
            torch.float32 if vals_t.device.type == "mps" else torch.float64
        )
        if n == 0:
            return torch.empty(
                (0, self._n_features_out),
                dtype=out_dtype,
                device=vals_t.device,
            )
        safe_vals = torch.where(mask_t, vals_t, 0.0).to(work_dtype)
        plans = _irregular_row_plans("CrossChannel", times_np, mask_np)
        pairs = self._pairs()
        per_pair = self._per_pair()
        n_steps = int(self.lag_grid_.size) // 2
        min_pairs = self._fitted_min_pairs()
        nan_w = torch.tensor(
            float("nan"), dtype=work_dtype, device=vals_t.device
        )
        nan_pair = nan_w.expand(per_pair)
        nan_row = torch.tensor(
            float("nan"), dtype=out_dtype, device=vals_t.device
        ).expand(self._n_features_out)
        rows = []
        for row, plan in enumerate(plans):
            if plan is None:
                rows.append(nan_row)
                continue
            t0, span = plan
            stats_parts: list[Any] = []
            channels_z: list[tuple[Any, _typing.FloatArray] | None] = []
            for ch in range(n_channels):
                obs_pos = np.flatnonzero(mask_np[row, ch])
                if not obs_pos.size:
                    stats_parts.extend([nan_w.reshape(1), nan_w.reshape(1)])
                    channels_z.append(None)
                    continue
                rel_t = times_np[row, ch, obs_pos] - t0
                order = np.argsort(rel_t, kind="mergesort")
                pos_t = torch.as_tensor(
                    obs_pos[order], dtype=torch.long, device=vals_t.device
                )
                v_sorted = safe_vals[row, ch].index_select(0, pos_t)
                mean, scale, z_ch, active = _prescale_torch_1d(v_sorted)
                stats_parts.extend([mean.reshape(1), scale.reshape(1)])
                if bool(active.detach().item()):
                    channels_z.append((z_ch, rel_t[order]))
                else:
                    channels_z.append(None)
            pair_parts: list[Any] = []
            for first, second in pairs:
                entry_a = channels_z[first]
                entry_b = channels_z[second]
                if entry_a is None or entry_b is None:
                    pair_parts.append(nan_pair)
                    continue
                pair_parts.append(
                    _forward_irregular_cross_channel_pair(
                        entry_a[0],
                        entry_a[1],
                        entry_b[0],
                        entry_b[1],
                        self.lag_step_,
                        n_steps,
                        self.lag_edges_,
                        min_pairs,
                    )
                )
            span_t = torch.tensor(
                [span], dtype=work_dtype, device=vals_t.device
            )
            rows.append(
                torch.cat([*pair_parts, *stats_parts, span_t], dim=0).to(
                    out_dtype
                )
            )
        return torch.stack(rows, dim=0)


def _observed_rows(states: Any, observed: _typing.FloatArray) -> list[Any]:
    """Observed token slices for each series in a batch."""
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    flags = torch.as_tensor(observed, dtype=torch.bool, device=states.device)
    return [row[flag] for row, flag in zip(states, flags, strict=True)]


@dataclasses.dataclass(frozen=True)
class _Recipe:
    """How one network turns a series into an embedding.

    A subclass per family of networks loads its network and pools its
    states.

    Attributes:
        states: The width of the pooled states.
        patch: The number of values in one token.
        context: The most values of a series, its last ones, that it reads.
        joint_channels: Whether multi-channel items are encoded together in
            :meth:`pooled_groups`.
        quantized: Whether the network reads each value as one of a set of
            tokens, which have no gradient: Chronos-T5's.
        package: The module that loads the network.
        cache_tag: Optional tag appended to the embedding cache identity when
            a recipe's preprocessing changes outputs.
    """

    states: int
    patch: int
    context: int
    joint_channels: bool = False
    quantized: ClassVar[bool] = False
    cache_tag: ClassVar[str] = ""
    package: ClassVar[str]

    def load(self, path: os.PathLike[str], device: str) -> Any:
        """The network, on ``device``, in float32."""
        raise NotImplementedError

    def pooled(
        self,
        network: Any,
        series: list[Any],
        *,
        pooling: str = "mean",
        n_bins: int = 16,
        n_groups: int = 64,
    ) -> Any:
        """Pooled states over the observed tokens of each series' window.

        It keeps torch's autograd graph, unless the network is quantized.

        Args:
            network: What :meth:`load` returned.
            series: The whole series, float torch tensors of shape
                (length,), with ``NaN`` for a missing value; none starts or
                ends with one.
            pooling: Pooling strategy (``"mean"`` or ``"spatial"``).
            n_bins: Number of sequence bins when ``pooling="spatial"``.
            n_groups: Target number of channel groups under ``"spatial"``.

        Returns:
            The pooled states, a float torch tensor of shape (len(series),
            states) under ``"mean"`` or (len(series), n_bins * min(n_groups,
            states)) under ``"spatial"``.
        """
        raise NotImplementedError

    def pooled_groups(
        self,
        network: Any,
        groups: list[list[Any]],
        *,
        pooling: str = "mean",
        n_bins: int = 16,
        n_groups: int = 64,
    ) -> Any:
        """Pooled states for grouped multi-channel items.

        Keeps torch's autograd graph unless the network is quantized. Groups
        must be non-empty; ``_TimesFm3.pooled_groups`` also expects equal
        channel counts across groups in one call and equal raw lengths across
        channels within each group.

        Args:
            network: What :meth:`load` returned.
            groups: Non-empty list of per-item channel lists; each channel is
                a float torch tensor of shape (length,) with ``NaN`` for
                missing values.
            pooling: Pooling strategy (``"mean"`` or ``"spatial"``).
            n_bins: Number of sequence bins when ``pooling="spatial"``.
            n_groups: Target number of channel groups under ``"spatial"``.

        Returns:
            Pooled states in group-then-channel order, shape
            ``(sum(len(g) for g in groups), width)`` where ``width`` is
            ``states`` under ``"mean"`` or ``n_bins * min(n_groups, states)``
            under ``"spatial"``.

        Raises:
            NotImplementedError: For recipes with ``joint_channels=False``.
        """
        raise NotImplementedError


@dataclasses.dataclass(frozen=True)
class _Chronos(_Recipe):
    """A Chronos pipeline, which masks a missing value.

    Chronos-Bolt and Chronos-2 read the series through their model's
    ``encode``, as the pipeline's ``embed`` does, but on torch's autograd
    graph.

    Attributes:
        outputs: The tokens that the network puts after the summary token,
            which the embedding leaves out: Chronos-2's masked output patch.
        pinned: Whether the pipeline takes the precision and the attention
            that transformers is pinned to; Chronos-T5's takes no attention.
    """

    outputs: int = 0
    pinned: bool = False
    cache_tag: ClassVar[str] = "const-zero-v1"
    package: ClassVar[str] = "chronos"

    def load(self, path: os.PathLike[str], device: str) -> Any:
        """The Chronos pipeline, on ``device``, in float32."""
        import chronos  # noqa: PLC0415 - an optional, heavy extra.
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        settings: dict[str, Any]
        if self.pinned:
            settings = _pretrained.PINNED
        else:
            settings = {"dtype": torch.float32}
        pipeline = chronos.BaseChronosPipeline.from_pretrained(
            path, device_map=device, **settings
        )
        norm = getattr(getattr(pipeline, "model", None), "instance_norm", None)
        if isinstance(norm, chronos.chronos_bolt.InstanceNorm):
            pipeline.model.instance_norm = _masked_norm(norm)
        return pipeline

    def pooled(
        self,
        network: Any,
        series: list[Any],
        *,
        pooling: str = "mean",
        n_bins: int = 16,
        n_groups: int = 64,
    ) -> Any:
        """Pooled state over the observed tokens and the summary token."""
        return self.pooled_groups(
            network,
            [[item] for item in series],
            pooling=pooling,
            n_bins=n_bins,
            n_groups=n_groups,
        )

    def pooled_groups(
        self,
        network: Any,
        groups: list[list[Any]],
        *,
        pooling: str = "mean",
        n_bins: int = 16,
        n_groups: int = 64,
    ) -> Any:
        """Pools channels jointly via ``group_ids`` attention (Chronos-2)."""
        windows: list[Any] = []
        group_ids_list: list[int] = []
        for idx, group in enumerate(groups):
            for values in group:
                windows.append(_steady(values[-self.context :].float()))
                group_ids_list.append(idx)
        group_ids = (
            group_ids_list if any(len(group) > 1 for group in groups) else None
        )
        states = self._states(network, windows, group_ids=group_ids)
        return self._pool_states(
            windows, states, pooling=pooling, n_bins=n_bins, n_groups=n_groups
        )

    def _pool_states(
        self,
        windows: list[Any],
        states: Any,
        *,
        pooling: str,
        n_bins: int,
        n_groups: int,
    ) -> Any:
        """Pools Chronos token states and summary token per channel row."""
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        rows = []
        for values, state in zip(windows, states, strict=True):
            # Chronos-2 gives each series' states as one variate.
            tokens = state.float().reshape(-1, self.states)
            # A batch pads on the left: a series' own tokens and its one
            # summary token come last, before the output tokens.
            flags = _tokens(_arrays.detached(values), self.patch)
            if not flags.any():
                # Peer channel left this channel unobserved inside context.
                width = (
                    n_bins * min(n_groups, self.states)
                    if pooling == "spatial"
                    else self.states
                )
                rows.append(tokens.new_zeros(width))
                continue
            observed = torch.as_tensor(np.append(flags, True))
            end = len(tokens) - self.outputs
            own = tokens[end - len(observed) : end][observed.to(tokens.device)]
            if pooling == "spatial":
                rows.append(_pretrained.spatial_pool(own, n_bins, n_groups))
            else:
                rows.append(own.mean(dim=0))
        return torch.stack(rows)

    def _states(
        self,
        network: Any,
        windows: list[Any],
        *,
        group_ids: list[int] | None = None,
    ) -> Any:
        """The token states of each window, on torch's autograd graph.

        Args:
            network: What :meth:`load` returned.
            windows: The windows, float32 torch tensors of shape (length,),
                with ``NaN`` for a missing value.
            group_ids: Optional per-row group indices for cross-channel
                attention on recipes that support it (Chronos-2).

        Returns:
            Each window's states, padded on the left to the batch's longest
            window: a tensor of shape (len(windows), tokens, states), or a
            sequence of len(windows) tensors with ``tokens * states``
            values each.
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        model = network.model
        context = _left_padded(windows, max(map(len, windows))).to(model.device)
        if group_ids is not None:
            gid = torch.as_tensor(
                group_ids, dtype=torch.long, device=model.device
            )
            states = model.encode(context=context, group_ids=gid)[0]
        else:
            states = model.encode(context=context)[0]
        # Chronos-2 gives the states in an output of the encoder.
        return getattr(states, "last_hidden_state", states)


@dataclasses.dataclass(frozen=True)
class _ChronosT5(_Chronos):
    """A Chronos-T5 pipeline, which reads each value as one of its tokens.

    The tokens have no gradient, so it reads the series through the
    pipeline's ``embed``.
    """

    quantized: ClassVar[bool] = True

    def _states(
        self,
        network: Any,
        windows: list[Any],
        *,
        group_ids: list[int] | None = None,
    ) -> Any:
        """The token states of each window, from the pipeline's ``embed``."""
        del group_ids  # Unused: Chronos-T5 encodes each series independently.
        states, _ = network.embed([values.cpu() for values in windows])
        return states


@dataclasses.dataclass(frozen=True)
class _TimesFm(_Recipe):
    """A TimesFM decoder, which reads a missing value filled in.

    As TimesFM's own forecast does, each series has its missing values
    filled by linear interpolation before its last ``context`` values are
    read, and is padded on the left with values that the network masks:
    here to whole patches of the batch's longest series, where the forecast
    pads to the whole context. Each series is standardized first. The
    network normalizes the values by statistics of the series itself
    (TimesFM 2.5 and 3 each patch by those of the series up to it,
    TimesFM 2.0 the series by those of its first patch of at least three
    values), so this leaves its states as they are, but keeps their
    precision in float32. TimesFM has no summary token.

    Attributes:
        freq: The frequency indicator that TimesFM 2.0 reads with each
            series; ``None`` for a network that reads none.
    """

    freq: int | None = None
    package: ClassVar[str] = "transformers"

    def load(self, path: os.PathLike[str], device: str) -> Any:
        """The decoder, without the file's forecast heads, on ``device``."""
        import transformers  # noqa: PLC0415 - an optional, heavy extra.

        network = _pretrained.load_quietly(transformers.AutoModel, path)
        return network.to(device)

    def pooled(
        self,
        network: Any,
        series: list[Any],
        *,
        pooling: str = "mean",
        n_bins: int = 16,
        n_groups: int = 64,
    ) -> Any:
        """Pooled state over the observed patches, on the device."""
        # Filled before the window is cut, so that a missing value at its
        # start is filled from the value before it.
        filled = [_interpolated(values)[-self.context :] for values in series]
        length = self.patch * max(-(-len(v) // self.patch) for v in filled)
        padding = np.ones((len(filled), length), dtype=np.float32)
        rows = []
        for pad, own in zip(padding, filled, strict=True):
            if _is_constant_tensor(own):
                rows.append((own * 0.0 + 0.0).float())
            else:
                mean, scale = _spread(own, constant=1.0)
                rows.append(((own - mean) / scale).float())
            pad[length - len(own) :] = 0
        windows = [
            _arrays.detached(values[-self.context :]) for values in series
        ]
        observed = _observed_tokens(windows, self.patch, length // self.patch)
        values = _left_padded(rows, length, fill=0.0)
        states = self._states(network, values, padding)
        return _pool_observed(
            states,
            observed,
            pooling=pooling,
            n_bins=n_bins,
            n_groups=n_groups,
        )

    def _states(
        self, network: Any, values: Any, padding: npt.NDArray[np.float32]
    ) -> Any:
        """The decoder's final states over the patches of each series.

        Args:
            network: What :meth:`load` returned.
            values: The standardized series, padded on the left to whole
                patches of the longest, a float32 torch tensor of shape
                (n_series, length).
            padding: 1 where ``values`` is padding, else 0; the same shape.

        Returns:
            The states, a tensor of shape (n_series, length // patch,
            states) on the network's device.
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        inputs = {
            "past_values": values,
            "past_values_padding": torch.from_numpy(padding),
        }
        if self.freq is not None:
            inputs["freq"] = torch.full((len(values), 1), self.freq)
        inputs = {name: x.to(network.device) for name, x in inputs.items()}
        return network(**inputs).last_hidden_state


def _pool_observed(
    states: Any,
    observed: npt.NDArray[np.float64],
    *,
    pooling: str,
    n_bins: int,
    n_groups: int,
) -> Any:
    """Pools observed patch states per row in float64 (float32 on MPS)."""
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    dtype = _device.widest_float(states.device)
    states = states.to(dtype)
    if pooling == "spatial":
        # A peer channel can leave this channel unobserved in context.
        width = n_bins * min(n_groups, states.shape[-1])
        return torch.stack(
            [
                _pretrained.spatial_pool(row, n_bins, n_groups)
                if len(row)
                else states.new_zeros(width)
                for row in _observed_rows(states, observed)
            ]
        )
    mask = torch.as_tensor(observed, dtype=dtype, device=states.device)[
        ..., None
    ]
    count = mask.sum(dim=1)
    # Clamp denominator so zero-count rows do not emit NaN gradients in where.
    return torch.where(
        count > 0, (states * mask).sum(dim=1) / count.clamp(min=1), 0.0
    )


def _timesfm3_update_running_stats(
    n: Any, mu: Any, sigma: Any, x: Any, mask: Any
) -> tuple[Any, Any, Any]:
    """Autograd-safe ``timesfm3.torch.util.update_running_stats``.

    Uses safe denominators and square roots inside ``torch.where`` so constant
    and fully-masked patches produce zero/finite derivatives instead of NaN.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    is_legit = ~mask
    inc_n = is_legit.float().sum(dim=-1)
    has_inc = inc_n > 0
    safe_inc_n = torch.where(has_inc, inc_n, 1.0)
    x_masked = torch.where(is_legit, x, 0.0)
    inc_mu = torch.where(has_inc, x_masked.sum(dim=-1) / safe_inc_n, 0.0)
    x_diff_sq = torch.where(is_legit, (x - inc_mu.unsqueeze(-1)).square(), 0.0)
    inc_var = torch.where(has_inc, x_diff_sq.sum(dim=-1) / safe_inc_n, 0.0)
    inc_sigma = _arrays.deviation(inc_var, 0.0)

    new_n = n + inc_n
    has_new = new_n > 0
    safe_new_n = torch.where(has_new, new_n, 1.0)
    new_mu = torch.where(has_new, (n * mu + inc_mu * inc_n) / safe_new_n, 0.0)
    new_var_num = (
        n * sigma * sigma
        + inc_n * inc_sigma * inc_sigma
        + n * (mu - new_mu).square()
        + inc_n * (inc_mu - new_mu).square()
    )
    new_var = torch.where(has_new, new_var_num / safe_new_n, 0.0)
    new_sigma = _arrays.deviation(new_var, 0.0)
    return new_n, new_mu, new_sigma


def _timesfm3_running_stats(values: Any, masks: Any) -> tuple[Any, Any, Any]:
    """Cumulative patch running stats matching TimesFM-3 with finite grads."""
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    b, v, n, _ = values.shape
    device = values.device
    cur_n = cur_mu = cur_sigma = torch.zeros(
        (b, v), dtype=torch.float32, device=device
    )
    all_n = []
    all_mu = []
    all_sigma = []
    for i in range(n):
        cur_n, cur_mu, cur_sigma = _timesfm3_update_running_stats(
            cur_n, cur_mu, cur_sigma, values[:, :, i, :], masks[:, :, i, :]
        )
        all_n.append(cur_n)
        all_mu.append(cur_mu)
        all_sigma.append(cur_sigma)
    return (
        torch.stack(all_n, dim=2),
        torch.stack(all_mu, dim=2),
        torch.stack(all_sigma, dim=2),
    )


def _timesfm3_wrap_preprocess(network: Any) -> Any:
    """Binds autograd-safe running stats onto one TimesFM-3 network instance."""
    if not hasattr(network, "_preprocess"):
        return network
    from timesfm3.torch import util as tfm3_util  # noqa: PLC0415
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    orig_preprocess = network._preprocess  # noqa: SLF001 - wrap instance only.

    # Mirrors upstream TimesFM3Torch._preprocess with one change: replaces
    # util.get_running_stats with _timesfm3_running_stats for finite grads.
    def _safe_preprocess(
        self: Any,
        values: Any,
        masks: Any,
        patch_is_target: Any,
        freeze_after: int | None = None,
        patch_cpm_mask: Any = None,
    ) -> Any:
        if not torch.is_grad_enabled():
            return orig_preprocess(
                values,
                masks,
                patch_is_target,
                freeze_after=freeze_after,
                patch_cpm_mask=patch_cpm_mask,
            )
        running_n, running_mean, running_std = _timesfm3_running_stats(
            values, masks
        )
        if freeze_after is not None and 0 <= freeze_after < values.shape[2] - 1:
            running_mean = running_mean.clone()
            running_std = running_std.clone()
            running_mean[:, :, freeze_after + 1 :] = running_mean[
                :, :, freeze_after : freeze_after + 1
            ]
            running_std[:, :, freeze_after + 1 :] = running_std[
                :, :, freeze_after : freeze_after + 1
            ]
        if patch_cpm_mask is not None:
            cpm_bvnp = patch_cpm_mask[:, None, :, None]
            masks = masks | (cpm_bvnp & patch_is_target.unsqueeze(-1))
        values_bvnp = torch.where(
            masks,
            0.0,
            tfm3_util.revin(values, running_mean, running_std, reverse=False),
        )
        values_fcov, wrap_mask = tfm3_util.get_output_patch_via_roll(
            values, self.rolls
        )
        values_fcov = tfm3_util.revin(
            values_fcov, running_mean, running_std, reverse=False
        )
        masks_fcov_raw, _ = tfm3_util.get_output_patch_via_roll(
            masks, self.rolls
        )
        masks_fcov = masks_fcov_raw | patch_is_target.unsqueeze(-1) | wrap_mask
        values_fcov = torch.where(masks_fcov, 0.0, values_fcov)
        values_cat = torch.cat([values_bvnp, values_fcov], dim=-1)
        masks_cat = torch.cat([masks, masks_fcov], dim=-1)
        resblock_input = torch.cat([values_cat, masks_cat.float()], dim=-1)
        resblock_output = self.pre_transformer_resblock(resblock_input)
        patch_mask_bvn = masks_cat.all(dim=3)
        return (
            resblock_input,
            resblock_output,
            patch_mask_bvn,
            (running_mean, running_std),
            running_n,
        )

    network._preprocess = types.MethodType(_safe_preprocess, network)  # noqa: SLF001
    return network


def _timesfm3_decode(
    network: Any,
    target: Any,
    *,
    mask: Any = None,
    target_mask: Any = None,
) -> Any:
    """Calls TimesFM-3 ``decode``, bypassing ``@no_grad`` for autograd."""
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    kwargs: dict[str, Any] = {"horizon": 1, "return_aux_outputs": True}
    if target.shape[1] == 1 and mask is not None:
        kwargs["mask"] = mask
    else:
        kwargs["target_mask"] = target_mask
    if not torch.is_grad_enabled():
        return network.decode(target, **kwargs)
    wrapped = getattr(network.decode, "__wrapped__", None)
    if wrapped is None:
        raise RuntimeError(
            "TimesFM3Torch.decode has no __wrapped__ attribute; cannot"
            " run with autograd enabled"
        )
    return wrapped(network, target, **kwargs)


@dataclasses.dataclass(frozen=True)
class _TimesFm3(_Recipe):
    """TimesFM 3, which reads a series from its first patch.

    TimesFM 3 normalizes its queries and keys after their rotary position
    embedding, so its states depend on the patch that a series starts at,
    not only on the order of its patches. Each item therefore starts at the
    earliest observed patch across its channels (as when TimesFM 3's
    forecast reads a 1-D series alone) and is padded on the right, which
    its causal attention keeps from the observed patches; their states then
    move back to the end. The network reads the series through its
    ``decode``, as its forecast does, with a horizon of one value.
    """

    package: ClassVar[str] = "timesfm3"

    def load(self, path: os.PathLike[str], device: str) -> Any:
        """The network, on ``device``, in float32."""
        import timesfm3.torch  # noqa: PLC0415 - an optional, heavy extra.
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        # huggingface_hub's loader prints that it reads a local directory.
        with contextlib.redirect_stdout(None):
            network = timesfm3.torch.TimesFM3Torch.from_pretrained(
                os.fspath(path)
            )
        network = network.to(device, torch.float32).eval()
        return _timesfm3_wrap_preprocess(network)

    def pooled(
        self,
        network: Any,
        series: list[Any],
        *,
        pooling: str = "mean",
        n_bins: int = 16,
        n_groups: int = 64,
    ) -> Any:
        """Pooled states for 1-D series via the unified ``(B, C, L)`` path."""
        return self.pooled_groups(
            network,
            [[item] for item in series],
            pooling=pooling,
            n_bins=n_bins,
            n_groups=n_groups,
        )

    def pooled_groups(
        self,
        network: Any,
        groups: list[list[Any]],
        *,
        pooling: str = "mean",
        n_bins: int = 16,
        n_groups: int = 64,
    ) -> Any:
        """Pools 1-D or multi-channel items via TimesFM-3 variate attention."""
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        channels = len(groups[0])
        batch = len(groups)
        max_len = max(min(len(group[0]), self.context) for group in groups)
        length = self.patch * -(-max_len // self.patch)
        tokens = length // self.patch
        padding = np.ones((batch, channels, length), dtype=bool)
        padded_rows = []
        windows: list[_typing.FloatArray] = []
        for i, group in enumerate(groups):
            raw_len = len(group[0])
            item_len = min(raw_len, self.context)
            win_start = raw_len - item_len
            pad_left = length - item_len
            ch_rows = []
            for ch, raw_ch in enumerate(group):
                detached = _arrays.detached(raw_ch)
                finite = np.flatnonzero(np.isfinite(detached))
                row_vals = None
                if finite.size:
                    first_finite = int(finite[0])
                    last_finite = int(finite[-1])
                    ov_start = max(first_finite, win_start)
                    ov_end = min(last_finite + 1, raw_len)
                    if ov_start < ov_end:
                        # Interpolate over the finite span before slicing so a
                        # gap at win_start uses the prior finite value only.
                        filled_span = _interpolated(
                            raw_ch[first_finite : last_finite + 1]
                        )
                        own = filled_span[
                            ov_start - first_finite : ov_end - first_finite
                        ]
                        if _is_constant_tensor(own):
                            normed = (own * 0.0 + 0.0).float()
                        else:
                            mean, scale = _spread(own, constant=1.0)
                            normed = ((own - mean) / scale).float()
                        dst_start = pad_left + (ov_start - win_start)
                        dst_end = pad_left + (ov_end - win_start)
                        row_vals = torch.cat(
                            [
                                normed.new_zeros(dst_start),
                                normed,
                                normed.new_zeros(length - dst_end),
                            ]
                        )
                        padding[i, ch, dst_start:dst_end] = False
                if row_vals is None:
                    row_vals = raw_ch.new_zeros(length, dtype=torch.float32)
                ch_rows.append(row_vals)
                windows.append(detached[win_start:])
            padded_rows.append(torch.stack(ch_rows))
        observed = _observed_tokens(windows, self.patch, tokens)
        values = torch.stack(padded_rows)

        # Shift by the earliest observed patch across all channels of the item.
        item_pad = padding.all(axis=1)
        shifts = item_pad.argmin(axis=1) // self.patch
        order = (np.arange(length) + self.patch * shifts[:, None]) % length
        order_bc = order[:, None, :]
        order_t = torch.as_tensor(order_bc, device=values.device)
        shifted_vals = torch.take_along_dim(values, order_t, dim=2)
        shifted_mask = np.take_along_axis(padding, order_bc, axis=2)

        device = next(network.parameters()).device
        # Upstream decode expects mask (B, L) for 1-D and target_mask (B, C, L).
        mask_t = torch.from_numpy(shifted_mask).to(device)
        _, outputs = _timesfm3_decode(
            network,
            shifted_vals.to(device),
            mask=mask_t[:, 0] if channels == 1 else None,
            target_mask=None if channels == 1 else mask_t,
        )

        # Shift states back so each item's observed patches end at the right.
        states = outputs["__call__:transformer_output"][:, :, :tokens]
        back = (np.arange(tokens) - shifts[:, None]) % tokens
        back_t = torch.as_tensor(back, device=states.device)[:, None, :, None]
        states = torch.take_along_dim(states, back_t, dim=2).reshape(
            batch * channels, tokens, -1
        )
        return _pool_observed(
            states,
            observed,
            pooling=pooling,
            n_bins=n_bins,
            n_groups=n_groups,
        )


@dataclasses.dataclass(frozen=True)
class _TiRex(_Recipe):
    """TiRex, an xLSTM, which masks a missing value.

    As TiRex's own embedding does (``TiRexEmbedding`` in tirex-ts), each
    series' window is padded on the left with missing values to the whole
    context, and every layer's states are kept: each layer's mean over the
    observed patches is scaled to unit length, and the layers' means are
    joined and standardized together, by a layer norm without weights.
    The network's matrix products run in float64, except on an Apple GPU,
    which has none; its RMS norms round to float32 and its recurrence keeps
    its state in bfloat16, as tirex-ts writes them, but each recurrent
    product is summed in float64 before it is rounded to bfloat16
    (:func:`_rounded_recurrence`). A row then depends on its batch, and on
    the processor, only by float rounding.
    """

    cache_tag: ClassVar[str] = "const-zero-v1-recurrence-v1"
    package: ClassVar[str] = "tirex"

    def load(self, path: os.PathLike[str], device: str) -> Any:
        """The network, on ``device``, in float64 where it can be."""
        import tirex  # noqa: PLC0415 - an optional, heavy extra.

        # tirex-ts prints that it reads a local file; its CUDA kernels,
        # which run in bfloat16, are not used.
        with contextlib.redirect_stdout(None):
            network = tirex.TiRexZero.from_pretrained(
                os.fspath(pathlib.Path(path) / "model.ckpt"),
                backend="torch",
                device=device,
            )
        dtype = _device.widest_float(device)
        recurrence = functools.partial(_rounded_recurrence, dtype)
        for block in network.blocks:
            # The hook through which tirex-ts compiles the recurrence.
            cell = block.slstm_layer.slstm_cell
            cell._impl_forward_torch = recurrence  # noqa: SLF001 - its hook.
        return network.to(dtype).eval()

    def pooled(
        self,
        network: Any,
        series: list[Any],
        *,
        pooling: str = "mean",
        n_bins: int = 16,
        n_groups: int = 64,
    ) -> Any:
        """Pooled layer states over observed patches, normalized."""
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        weight = next(network.parameters())
        windows = [
            _steady(values[-self.context :].to(weight.device, weight.dtype))
            for values in series
        ]
        context = _left_padded(windows, self.context)
        observed = _observed_tokens(
            [_arrays.detached(values) for values in windows],
            self.patch,
            self.context // self.patch,
        )
        # As TiRex's _prepare_context_for_embedding: the tokenizer
        # standardizes the window, and the network reads each patch's mask.
        tokens = self._scaled(context)
        mask = tokens.isfinite().to(tokens.dtype)
        tokens = torch.nan_to_num(tokens, nan=network.config.nan_mask_value)
        _, states = network._forward_model(  # noqa: SLF001 - TiRexEmbedding's.
            torch.cat([tokens, mask], dim=2), return_all_hidden=True
        )
        # The states are (series, patches, layers, width).
        if pooling == "spatial":
            pooled = torch.stack(
                [
                    _pretrained.spatial_pool(
                        torch.nn.functional.normalize(row, dim=-1).flatten(1),
                        n_bins,
                        n_groups,
                    )
                    for row in _observed_rows(states, observed)
                ]
            )
        else:
            weights = torch.as_tensor(observed, dtype=states.dtype)
            weights = weights.to(states.device)[..., None, None]
            means = (states * weights).sum(dim=1) / weights.sum(dim=1)
            pooled = torch.nn.functional.normalize(means, dim=-1).flatten(1)
        return torch.nn.functional.layer_norm(pooled, pooled.shape[-1:])

    def _scaled(self, context: Any) -> Any:
        """The patches of standardized values that TiRex's tokenizer gives.

        It computes what ``PatchedTokenizer.input_transform`` of tirex-ts
        does, with no ``NaN`` on the autograd graph, whose gradient would
        then be ``NaN`` everywhere; the gradient of a constant window is
        finite too.

        Args:
            context: The windows, padded on the left with ``NaN``, a float
                torch tensor of shape (n_series, context).

        Returns:
            The standardized values, ``NaN`` where missing, shape
            (n_series, context // patch, patch).
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        observed = context.isfinite()
        values = torch.where(observed, context, 0.0)
        count = observed.sum(dim=1, keepdim=True)
        lo = torch.where(observed, context, float("inf")).amin(
            dim=1, keepdim=True
        )
        hi = torch.where(observed, context, float("-inf")).amax(
            dim=1, keepdim=True
        )
        const = (count <= 1) | (hi == lo)
        loc = values.sum(dim=1, keepdim=True) / count
        centred = torch.where(
            observed,
            torch.where(const, values * 0.0 + 0.0, values - loc),
            0.0,
        )
        variance = centred.square().sum(dim=1, keepdim=True) / count
        # tirex-ts's StandardScaler: a constant window is scaled by its
        # level, plus its epsilon.
        scale = _arrays.deviation(variance, loc.abs() + 1e-5)
        scaled = torch.where(observed, centred / scale, np.nan)
        return scaled.unfold(-1, self.patch, self.patch)


def _t0_scale_input(scaler: Any, series: Any) -> tuple[Any, Any]:
    """Autograd-safe ``CausalScaler.scale_input`` twin for ``t0-gamma``.

    Implements the causal ``TARGET`` path with ``eps_mode='std_clamp'`` and
    ``zero_no_value=False`` used by ``t0-gamma``. Upstream
    ``compute_causal_stats`` computes ``sqrt(var).clamp(min=eps)``, whose
    backward at ``var == 0`` (always true at the first step and on constant
    stretches) produces ``0 * inf = NaN``. Clamping ``var`` to ``eps**2``
    before the square root preserves forward values with finite gradients, and
    ``masked_fill`` keeps ``NaN`` gradients out of missing or padded cells.
    """
    import t0.types  # noqa: PLC0415 - an optional, heavy extra.
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    x = series.variates
    mask = series.mask
    invalid = (mask != t0.types.MaskType.VALID) | ~torch.isfinite(x)
    masked = x.masked_fill(invalid, 0.0)
    valid = (~invalid).to(x.dtype)

    count = valid.cumsum(dim=-1).clamp(min=1.0)
    means = masked.cumsum(dim=-1) / count
    shifted = torch.cat([torch.zeros_like(means[:, :1]), means[:, :-1]], dim=-1)
    m_2 = (
        ((masked - shifted) * (masked - means) * valid)
        .cumsum(dim=-1)
        .clamp(min=0.0)
    )
    variance = m_2 / (count - 1.0).clamp(min=1.0)
    eps = float(scaler.eps)
    causal_scale = torch.sqrt(variance.clamp(min=eps * eps))

    is_causal = (series.group_ids >= 0) & (
        series.variate_type == t0.types.VariateType.TARGET
    )
    loc = torch.where(is_causal, means, torch.zeros_like(x))
    scale = torch.where(is_causal, causal_scale, torch.ones_like(x))
    scaled = (masked - loc) / scale
    if scaler.use_arcsinh:
        scaled = torch.asinh(scaled)
    return (
        dataclasses.replace(series, variates=scaled),
        (loc, scale),
    )


@dataclasses.dataclass(frozen=True)
class _T0(_Recipe):
    """t0-gamma, a decoder patch transformer with group attention.

    Channels of one multi-channel item share a ``group_id`` so the transformer's
    group-attention layers mix observed channels jointly while emitting one
    pooled embedding per channel over observed patches. Each non-constant
    window (maximum unequal to minimum among finite values) is divided by its
    population standard deviation in float64 on the CPU without subtracting
    the mean, and upstream's causal scaling runs in float64 on the CPU before
    converting to float32 for the network, so small-amplitude series and small
    variations on large offsets keep their shape while constant windows stay
    unscaled and float32 does not overflow. Each item is right-padded after
    its own patches so ``xpos_scale_layout="halves"`` stays batch-independent
    up to float rounding.
    """

    cache_tag: ClassVar[str] = "const-zero-v1"
    package: ClassVar[str] = "t0"
    requires: ClassVar[tuple[str, ...]] = ("rotary_embedding_torch",)

    def load(self, path: os.PathLike[str], device: str) -> Any:
        """Loads ``T0Forecaster`` strictly, quietly, and without RNG drift."""
        import t0  # noqa: PLC0415 - an optional, heavy extra.
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        with (
            contextlib.redirect_stdout(None),
            torch.random.fork_rng(devices=[]),
        ):
            network = t0.T0Forecaster.from_pretrained(
                os.fspath(path), strict=True
            )
        return network.to(device).eval()

    def pooled(
        self,
        network: Any,
        series: list[Any],
        *,
        pooling: str = "mean",
        n_bins: int = 16,
        n_groups: int = 64,
    ) -> Any:
        """Pools transformer hidden states over observed patches."""
        return self.pooled_groups(
            network,
            [[values] for values in series],
            pooling=pooling,
            n_bins=n_bins,
            n_groups=n_groups,
        )

    def pooled_groups(
        self,
        network: Any,
        groups: list[list[Any]],
        *,
        pooling: str = "mean",
        n_bins: int = 16,
        n_groups: int = 64,
    ) -> Any:
        """Pools per-channel hidden states with joint cross-channel groups."""
        import t0.data  # noqa: PLC0415 - an optional, heavy extra.
        import t0.types  # noqa: PLC0415 - an optional, heavy extra.
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        device = network._device()  # noqa: SLF001 - upstream device helper.
        windows: list[tuple[Any, Any]] = []
        row_groups: list[int] = []
        group_patched_lens: list[int] = []
        for idx, group in enumerate(groups):
            group_len = 0
            for values in group:
                raw = values[-self.context :]
                wide = raw.to(device="cpu", dtype=torch.float64)
                finite = torch.isfinite(wide)
                clean_wide = wide.masked_fill(~finite, 0.0)
                if bool(finite.any()):
                    if _is_constant_tensor(wide):
                        scaled_window = _steady(wide, detach=False).masked_fill(
                            ~finite, 0.0
                        )
                    else:
                        _, scale = _spread(wide, constant=1.0)
                        scaled_window = clean_wide / scale
                else:
                    scaled_window = clean_wide
                windows.append((scaled_window, finite))
                row_groups.append(idx)
                group_len = max(group_len, len(scaled_window))
            group_patched_lens.append(self.patch * -(-group_len // self.patch))
        total_len = max(group_patched_lens)
        n_rows = len(windows)

        mask = torch.full(
            (n_rows, total_len),
            int(t0.types.MaskType.PAD),
            dtype=torch.int8,
            device="cpu",
        )
        group_ids = torch.full(
            (n_rows, total_len), -1, dtype=torch.int64, device="cpu"
        )
        variate_type = torch.full(
            (n_rows, total_len), -1, dtype=torch.int64, device="cpu"
        )
        var_rows: list[Any] = []
        for i, (clean, finite) in enumerate(windows):
            g_idx = row_groups[i]
            own_len = group_patched_lens[g_idx]
            length = len(clean)
            start = own_len - length
            pad_right = total_len - own_len
            pieces = []
            if start > 0:
                pieces.append(clean.new_zeros(start))
            pieces.append(clean)
            if pad_right > 0:
                pieces.append(clean.new_zeros(pad_right))
            var_rows.append(
                pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
            )
            mask[i, start:own_len] = torch.where(
                finite,
                torch.full_like(
                    finite, int(t0.types.MaskType.VALID), dtype=torch.int8
                ),
                torch.full_like(
                    finite, int(t0.types.MaskType.MISSING), dtype=torch.int8
                ),
            )
            group_ids[i, start:own_len] = g_idx
            variate_type[i, start:own_len] = int(t0.types.VariateType.TARGET)
        variates = torch.stack(var_rows)

        series = t0.data.TimeSeries(
            variates=variates,
            mask=mask,
            group_ids=group_ids,
            variate_type=variate_type,
        )
        scaled, _ = _t0_scale_input(network.scaler, series)
        scaled = dataclasses.replace(
            scaled,
            variates=scaled.variates.to(device=device, dtype=torch.float32),
            mask=scaled.mask.to(device=device),
            group_ids=scaled.group_ids.to(device=device),
            variate_type=scaled.variate_type.to(device=device),
        )
        padded = network.patcher.pad(scaled, context_end=scaled.seq_len)
        values, mask_p, vtype_p, gids_p = (
            network.patcher.patch(field)
            for field in (
                padded.variates,
                padded.mask,
                padded.variate_type,
                padded.group_ids,
            )
        )
        embedded = network.patch_encoder(values, mask_p, vtype_p)
        states = network.transformer(embedded, gids_p, vtype_p, mask_p)
        observed = (mask_p == int(t0.types.MaskType.VALID)).any(dim=-1)

        out_width = (
            n_bins * min(n_groups, self.states)
            if pooling == "spatial"
            else self.states
        )
        rows = []
        for i in range(n_rows):
            flags = observed[i]
            if not bool(flags.any()):
                rows.append(states.new_zeros(out_width))
                continue
            own = states[i][flags]
            if pooling == "spatial":
                rows.append(_pretrained.spatial_pool(own, n_bins, n_groups))
            else:
                rows.append(own.mean(dim=0))
        return torch.stack(rows)


class Pretrained(_pretrained.SequencePretrainedEncoder, _SeriesEncoder):
    """The embedding of each time series, from a frozen pretrained network.

    ``model`` picks one of the networks of ``recipes``, each pinned to a
    commit on the Hugging Face Hub: ``"chronos-t5-tiny"`` (the default),
    ``"chronos-t5-mini"``, ``"chronos-t5-small"``, ``"chronos-bolt-small"``,
    ``"chronos-2"``, ``"timesfm-2.0-500m"``, ``"timesfm-2.5-200m"``,
    ``"timesfm-3.0"``, ``"tirex"`` and ``"t0-gamma"``. Chronos-T5 reads one
    value per token and the last 512 values of a series; Chronos-Bolt reads one
    patch of 16 values per token and the last 2,048, and Chronos-2 the last
    8,192. TimesFM reads patches of 32 values: TimesFM 2.0 the last 2,048,
    TimesFM 2.5 the last 16,384 and TimesFM 3 the last 15,360. TiRex reads
    patches of 32 values and the last 2,048. ``"t0-gamma"`` reads patches of
    32 values and the last 8,192 (requiring the ``tfc-t0`` extra). TimesFM 3
    and TiRex restrict commercial use, as their licences state.
    :doc:`/guide/encoders` lists the networks and gives the evidence behind
    the choice.

    A series longer than that is cut to its last values, and ``transform``
    warns once per call, with a :class:`~lazy.LazyWarning`, if it cuts any:
    the warning counts the series cut, those the cache serves included,
    and gives the largest share of one that is dropped. A value dropped
    gets no attribution, since the network does not read it; TimesFM reads
    the last finite one alone, to fill a missing value at the start of the
    window.

    With ``pooling="mean"`` (the default), the embedding is the mean of the
    network's final states over the tokens that hold an observed value and
    over its summary token, if it has one (TimesFM has none), or, for TiRex,
    each layer's such mean, normalized as its authors do. With
    ``pooling="spatial"``, observed token states are pooled into ``n_bins``
    sequence regions and ``n_groups`` channel groups. In both modes, ``mean``
    and ``scale`` follow: the mean and the standard deviation of the observed
    values in the window it read, missing values left out (on joint
    multi-channel models, if a peer channel leaves one channel completely
    unobserved inside the trailing context window, its pooled state is zero
    and its ``mean`` and ``scale`` fall back to that channel's full span).
    The network scales each series by its own level, so these two columns keep
    what it removes. A value that is not finite is a missing value: Chronos and
    TiRex mask it, and TimesFM reads it filled in by linear interpolation, as
    TimesFM's own forecasts fill it.

    Irregular long-format DataFrames with columns ``('time', 'channel',
    'value')`` are auto-resampled in :meth:`fit` and :meth:`transform` with
    a default :class:`Resample` instance stored in ``resampler_``, and one
    trailing item-level ``span`` column is appended (``t_max - t_min`` across
    all channels' finite observations, in seconds for datetime or timedelta
    timestamps, ``0.0`` for one observation, and ``NaN`` for missing items).
    Regular fits and ``[Resample(), Pretrained()]`` omit ``span`` and share
    the embedding cache with irregular fits. Regular and irregular
    representations cannot be mixed between ``fit`` and ``transform``, and a
    bare single irregular DataFrame is rejected.

    The encoder's ``forward`` gives the embeddings of series on torch's
    autograd graph, without the cache, so that an attribution reaches each
    value. Series of other lengths are stacked padded on the left with
    ``NaN``, which, as a missing value, has no gradient. For irregular
    fits, pass ``forward(values, times, mask)`` with shape
    ``(n, n_channels_, length)``; :attr:`gradient_kind` reports
    ``"barrier"`` for irregular fits so pipeline explanations fall back to
    perturbation methods or direct ``forward(values, times, mask)`` calls.
    Chronos-T5 reads each value as one of a set of tokens and is always a
    barrier to gradients. For multi-channel series,
    ``"chronos-2"``, ``"timesfm-3.0"`` and ``"t0-gamma"`` read all observed
    channels of an
    item jointly so they attend across channels and propagate cross-channel
    gradients in ``forward``, while still emitting one embedding per channel
    in channel order; the other models encode each channel independently.

    Attributes:
        model: The network; ``"chronos-t5-tiny"`` by default.
        pooling: How observed sequence states are pooled: ``"mean"`` (the
            default) or ``"spatial"`` over ``n_bins`` sequence regions and
            ``n_groups`` channel groups.
        n_bins: Number of sequence regions pooled under ``pooling="spatial"``.
        n_groups: Target number of channel groups under ``pooling="spatial"``.
        n_channels: The number of channels per series; ``None`` (the
            default) takes the first non-missing fit item's channels (1 for
            1-D or when all fit items are missing).
        device: ``"auto"``, or a torch device such as ``"cpu"``.
        batch_size: The most series in one forward pass (on joint
            multi-channel models, whole items stay together with at least one
            item per pass, so a pass holds ``n_channels`` series when
            ``n_channels > batch_size``).
        cache: Whether, or where, to file the embeddings on disk; see
            :class:`~lazy.encoders.BaseEncoder`.
        n_channels_: The number of channels read: ``n_channels``, or the
            first series'.
        resampler_: Fitted :class:`Resample` when fitted on irregular long
            DataFrames, else ``None``.
    """

    modality = "time"
    package = "chronos"
    pads_items = "left"
    _KEYED_UNLESS: ClassVar[dict[str, Any]] = {
        "n_channels": None,
        "pooling": "mean",
        "n_bins": 16,
        "n_groups": 64,
    }
    recipes = {
        "chronos-t5-tiny": _ChronosT5(256, 1, 512),
        "chronos-t5-mini": _ChronosT5(384, 1, 512),
        "chronos-t5-small": _ChronosT5(512, 1, 512),
        "chronos-bolt-small": _Chronos(512, 16, 2048),
        "chronos-2": _Chronos(
            768, 16, 8192, joint_channels=True, outputs=1, pinned=True
        ),
        # Each TimesFM's patch and context come from its config.json. The
        # states are the decoder stack's, before the forecast heads. A
        # missing value is filled as the timesfm package's forecast fills
        # it (linear_interpolation in timesfm_2p5_base.py), and as TimesFM
        # 2.0's card says it does. TimesFM 2.0 reads the frequency
        # indicator 0, "high frequency", which its card gives as the
        # default, for data up to daily.
        "timesfm-2.0-500m": _TimesFm(1280, 32, 2048, freq=0),
        "timesfm-2.5-200m": _TimesFm(1280, 32, 16384),
        # The context is the longest that TimesFM 3's forecast reads
        # (_MAX_CONTEXT_LENGTH in timesfm3_forecaster.py), which fills a
        # missing value as TimesFM 2.5's does.
        "timesfm-3.0": _TimesFm3(1280, 32, 15360, joint_channels=True),
        # 12 layers of 512 states, patches of 32 values and the context of
        # 2,048 (train_ctx_len), from the checkpoint's hyper-parameters.
        "tirex": _TiRex(12 * 512, 32, 2048),
        # Apache-2.0 decoder patch transformer (tfc-t0). 1,024 hidden dim,
        # 32-step patches, and the 8,192-step training context (256 patches).
        "t0-gamma": _T0(1024, 32, 8192, joint_channels=True),
    }

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        model: str = "chronos-t5-tiny",
        pooling: str = "mean",
        n_bins: int = 16,
        n_groups: int = 64,
        n_channels: int | None = None,
        device: str = "auto",
        batch_size: int = 64,
        cache: bool | str | os.PathLike[str] = True,
    ) -> None:
        self.model = model
        self.pooling = pooling
        self.n_bins = n_bins
        self.n_groups = n_groups
        self.n_channels = n_channels
        self.device = device
        self.batch_size = batch_size
        self.cache = cache

    def _is_irregular(self) -> bool:
        """Whether fitted on irregular long DataFrames."""
        return getattr(self, "resampler_", None) is not None

    def _has_span(self) -> bool:
        """Whether fitted output includes a trailing ``span`` column."""
        return bool(getattr(self, "_append_span", False))

    def _width(self) -> int:
        """Embedding width per channel times channels, plus ``span``."""
        width = super()._width() * self._width_channels()
        return width + 1 if self._has_span() else width

    def _cached_width(self) -> int:
        """Cached embedding width without the trailing ``span`` column."""
        return self._n_features_out - self._post_cache_width()

    def _post_cache_width(self) -> int:
        """Number of uncached columns appended after cache lookup."""
        return 1 if self._has_span() else 0

    def _names(self) -> list[str]:
        """Feature names per channel, plus trailing ``span`` if irregular."""
        names = self._channel_names(super()._names())
        return [*names, "span"] if self._has_span() else names

    def _length(self, item: Any) -> int:
        """The number of values, which the tokens grow with."""
        return int(
            item.size if isinstance(item, pd.DataFrame) else np.size(item)
        )

    def _warn_of_cuts(self, items: list[Any]) -> None:
        """Warns once if a series channel is longer than the context."""
        cut_items = getattr(self, "_cut_items", None)
        checked = items if cut_items is None else cut_items
        context = self._recipe().context
        expected = self._count()
        lengths = np.array(
            [
                _longest_observed_channel(item, expected)
                if _series_length(item) > context
                else 0
                for item in checked
            ]
        )
        _pretrained.warn_of_cuts(
            self,
            1 - context / np.maximum(lengths, context),
            f"the last {context:,} values of a series",
            "resample or bin the series",
        )

    def _package(self) -> str:
        """The module that loads ``model``, which its family names."""
        return self._recipe().package

    def _identity_head(self) -> list[str]:
        """Appends a recipe's cache tag when constant-window scaling changed."""
        head = super()._identity_head()
        tag = self._recipe().cache_tag
        return [*head, tag] if tag else head

    def _load(self, path: os.PathLike[str], device: str) -> Any:
        """The network of ``model``, on ``device``, in float32."""
        return self._recipe().load(path, device)

    @property
    def gradient_kind(self) -> str:  # type: ignore[override]  # By model/fit.
        """``"barrier"`` for Chronos-T5/irregular, else ``"differentiable"``."""
        if self._recipe().quantized or self._is_irregular():
            return "barrier"
        return "differentiable"

    @property
    def barrier_reason(self) -> str:  # type: ignore[override]  # By model/fit.
        """Reason for Chronos-T5 or irregular fits, else ``""``."""
        if self._recipe().quantized:
            return _CHRONOS_T5_BARRIER
        if self._is_irregular():
            return f"Pretrained {_IRREGULAR_BARRIER_TAIL}"
        return ""

    _IRREGULAR_EXTRACT_HINT: ClassVar[str] = ""
    _IRREGULAR_ITEM_ERROR: ClassVar[str] = (
        "Pretrained was fitted on regular time series and cannot transform"
        " irregular long DataFrames; fit on irregular DataFrames or resample"
        " first with lazy.time.Resample. If this is a regular wide time series"
        " using two of ('time', 'channel', 'value'), rename its columns or"
        " pass frame.to_numpy()"
    )

    def fit(self, X: Any, y: Any = None) -> Pretrained:  # noqa: GS030 - scikit-learn's X, y.
        """Validates parameters and inputs; auto-resamples irregular frames.

        Args:
            X: One column of regular series (1-D/2-D arrays or wide
                DataFrames) or irregular long DataFrames with columns
                ``('time', 'channel', 'value')``.
            y: Ignored; scikit-learn passes it.

        Returns:
            The encoder itself.

        Raises:
            UnknownNameError: If ``model`` is not one of ``recipes``.
            ImportError: If the extra of ``model`` is not installed.
            ValueError: If parameters, device, inputs, or ``n_channels`` are
                invalid, or if ``X`` is a single irregular DataFrame.
            RuntimeError: If ``device`` names an unavailable accelerator.
        """
        attrs = ("n_channels_", "resampler_", "_append_span", "_n_features_out")
        for attr in attrs:
            self.__dict__.pop(attr, None)
        try:
            items = _extract_series_items(X, owner="Pretrained")
            resampler: Resample | None = None
            fit_items: Any = items
            if _contains_irregular_item(items):
                channels = self.n_channels
                if channels is not None:
                    channels = _base.positive_integer("n_channels", channels)
                resampler = Resample().fit(items)
                if channels is not None and channels != resampler.n_channels_:
                    raise ValueError(
                        f"n_channels={channels} does not match the"
                        f" {resampler.n_channels_} channel(s) inferred from"
                        f" irregular DataFrames ({resampler.channels_})"
                    )
                # Shape (c, c) sets n_channels_ without triggering short-series
                # warnings or resampling the full context during fit.
                fit_items = [
                    np.zeros(
                        (resampler.n_channels_, resampler.n_channels_),
                        dtype=np.float64,
                    )
                ]
            self.resampler_ = resampler
            self._append_span = resampler is not None
            super().fit(fit_items, y)
        except BaseException:
            for attr in attrs:
                self.__dict__.pop(attr, None)
            raise
        return self

    @_ensemble.own_precision()
    def transform(self, X: Any) -> _typing.FloatArray:  # noqa: GS030 - scikit-learn's X.
        """Encodes each series, auto-resampling irregular long DataFrames.

        Args:
            X: One column of time series matching the fitted representation
                and channel count.

        Returns:
            The embeddings, shape ``(n, n_features_out)``, with a trailing
            ``span`` column on irregular fits.

        Raises:
            sklearn.exceptions.NotFittedError: If called before :meth:`fit`.
            ValueError: If ``X`` is a single irregular DataFrame or mixes
                regular and irregular representations against the fit.
        """
        validation.check_is_fitted(self, "_n_features_out")
        resampler = getattr(self, "resampler_", None)
        if resampler is not None:
            items = _extract_series_items(X, owner="Pretrained")
            if self._has_span():
                resampled, spans = resampler._transform_with_spans(items)  # noqa: SLF001 - same-module Resample helper.
                embeddings = self._transform_regular(resampled)
                return np.concatenate([embeddings, spans[:, None]], axis=1)
            return self._transform_regular(resampler.transform(items))
        return super().transform(X)

    def _array(self, item: Any) -> _typing.FloatArray | None:
        """One series from first to last finite entry, per channel.

        Returns:
            Shape (length,) for 1-D or (length, n_channels) for 2-D, with
            ``NaN`` for interior gaps; ``None`` if invalid or any channel has
            no finite value.
        """
        raw = _raw_series(item)
        if raw is None or not raw.size:
            return None
        channels = self._count()
        if raw.ndim == 1:
            if channels not in (None, 1):
                return None
            try:
                return _observed(raw)
            except ValueError:
                return None
        if (
            raw.ndim != 2
            or raw.shape[1] < 1
            or channels not in (None, raw.shape[1])
        ):
            return None
        if not np.isfinite(raw).any(axis=0).all():
            return None
        return _observed_2d(raw)

    def _encode_1d(
        self, series: list[_typing.FloatArray]
    ) -> _typing.FloatArray:
        """The pooled embeddings, mean and scale of each 1-D channel array."""
        torch = self._import()
        network = self._network()
        tensors = [torch.from_numpy(_observed(col)) for col in series]
        order = sorted(range(len(tensors)), key=lambda idx: len(tensors[idx]))
        ordered = [tensors[idx] for idx in order]
        with torch.inference_mode():
            packed = (
                self._in_passes(
                    ordered, lambda part: self._embedded(network, part)
                )
                .cpu()
                .numpy()
            )
        result = np.empty_like(packed, dtype=float)
        for rank, original in enumerate(order):
            result[original] = packed[rank]
        return result

    def _in_group_passes(self, network: Any, groups: list[list[Any]]) -> Any:
        """Encodes whole multi-channel items without splitting them."""
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        size = _base.positive_integer("batch_size", self.batch_size)
        step = max(1, size // max(1, len(groups[0])))
        parts = [
            self._embedded_groups(network, groups[start : start + step])
            for start in range(0, len(groups), step)
        ]
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def _embed_group_arrays(
        self, network: Any, arrays: list[_typing.FloatArray]
    ) -> _typing.FloatArray:
        """Encodes 2-D channel arrays jointly into a numpy array."""
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        groups = [
            [torch.from_numpy(arr[:, ch]) for ch in range(arr.shape[1])]
            for arr in (_observed_2d(raw) for raw in arrays)
        ]
        return self._in_group_passes(network, groups).cpu().numpy()

    def _fill_partial_channels(
        self,
        embeddings: _typing.FloatArray,
        partial: list[tuple[int, _typing.FloatArray, npt.NDArray[np.bool_]]],
        expected: int,
    ) -> None:
        """Fills observed channel slices, jointly when supported."""
        if not self._recipe().joint_channels:
            super()._fill_partial_channels(embeddings, partial, expected)
            return
        torch = self._import()
        network = self._network()
        per_channel = embeddings.shape[1] // expected
        # pooled_groups requires every item in one batch to share channel count.
        by_count: dict[
            int, list[tuple[int, _typing.FloatArray, npt.NDArray[np.intp]]]
        ] = {}
        for row_idx, arr, observed in partial:
            obs_chs = np.flatnonzero(observed)
            by_count.setdefault(len(obs_chs), []).append(
                (row_idx, arr, obs_chs)
            )
        with torch.inference_mode():
            for count, entries in by_count.items():
                encoded = self._embed_group_arrays(
                    network, [arr[:, obs_chs] for _, arr, obs_chs in entries]
                ).reshape(len(entries), count, per_channel)
                for item_idx, (row_idx, _, obs_chs) in enumerate(entries):
                    for pos, ch in enumerate(obs_chs):
                        start = int(ch) * per_channel
                        embeddings[row_idx, start : start + per_channel] = (
                            encoded[item_idx, pos]
                        )

    def _embed(self, network: Any, items: list[Any]) -> _typing.FloatArray:
        """The pooled embeddings, mean and scale per channel."""
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        expected = self._count()
        if (
            expected is not None
            and expected > 1
            and self._recipe().joint_channels
        ):
            encoded = self._embed_group_arrays(
                network, [_as_2d_channels(item, expected) for item in items]
            )
            return encoded.reshape(len(items), -1)
        series: list[Any] = []
        if expected == 1:
            for item in items:
                series.append(torch.from_numpy(_observed(_as_1d(item))))
        else:
            arrays = [_as_2d_channels(item, expected) for item in items]
            for arr in arrays:
                for ch in range(arr.shape[1]):
                    series.append(torch.from_numpy(_observed(arr[:, ch])))
        embeddings = self._in_passes(
            series, lambda part: self._embedded(network, part)
        )
        return embeddings.reshape(len(items), -1).cpu().numpy()

    def forward(self, items: Any, times: Any = None, mask: Any = None) -> Any:
        """The embeddings of stacked or irregular series on torch's graph.

        It runs the network on its ``device``, without the cache, in
        passes of at most ``batch_size`` channel series (on joint
        multi-channel models, whole items stay together with at least one
        item per pass). When fitted on irregular long DataFrames, pass
        ``(values, times, mask)`` with shape ``(n, n_channels_, length)``;
        gradients flow through ``values`` while ``times`` and ``mask`` are
        detached.

        Args:
            items: For regular fits, series padded on the left with ``NaN``,
                shape (n, length) or (n, length, n_channels). For irregular
                fits, floating-point values of shape
                ``(n, n_channels_, length)``.
            times: Optional floating-point timestamp tensor matching ``items``
                in shape and device (required with ``mask`` for irregular
                fits).
            mask: Optional boolean observation mask matching ``items`` in
                shape and device (required with ``times`` for irregular fits).

        Returns:
            What ``transform`` gives, shape (n, width * n_channels) on regular
            fits or (n, width * n_channels + 1) with a zero-gradient trailing
            ``span`` column on irregular fits, of the type and on the device
            of ``items``.

        Raises:
            sklearn.exceptions.NotFittedError: If called with ``times`` or
                ``mask`` before :meth:`fit`.
            lazy._steps.BarrierError: If ``model`` is Chronos-T5, ``items``
                has another shape, or a channel has no finite value.
            ValueError: If irregular inputs are invalid or ``times`` / ``mask``
                are passed to a regular-fitted encoder.
        """
        if self._recipe().quantized:
            raise _steps.BarrierError(self.barrier_reason)
        resampler = getattr(self, "resampler_", None)
        spans: _typing.FloatArray | None = None
        if resampler is not None:
            if self._has_span():
                items, spans = resampler._forward_with_spans(items, times, mask)  # noqa: SLF001 - same-module Resample helper.
            else:
                items = resampler.forward(items, times, mask)
            if items.shape[0] == 0:
                import torch  # noqa: PLC0415 - optional heavy dependency.

                return torch.empty(
                    (0, self._n_features_out),
                    dtype=items.dtype,
                    device=items.device,
                )
        elif times is not None or mask is not None:
            validation.check_is_fitted(self, "_n_features_out")
            raise ValueError(
                "Pretrained was fitted on regular time series and does not"
                " accept times or mask"
            )
        stacked = self._stack(items)
        network = self._network()
        if stacked.shape[2] > 1 and self._recipe().joint_channels:
            groups = []
            for row in stacked:
                trimmed = _trimmed_2d(row)
                groups.append(
                    [trimmed[:, ch] for ch in range(trimmed.shape[1])]
                )
            embeddings = self._in_group_passes(network, groups)
        else:
            series: list[Any] = []
            for row in stacked:
                for ch in range(stacked.shape[2]):
                    series.append(_trimmed(row[:, ch]))
            embeddings = self._in_passes(
                series, lambda part: self._embedded(network, part)
            )
        out = embeddings.reshape(len(stacked), -1).to(items)
        if spans is not None:
            import torch  # noqa: PLC0415 - optional heavy dependency.

            span_t = torch.tensor(
                spans, dtype=out.dtype, device=out.device
            ).unsqueeze(1)
            return torch.cat([out, span_t], dim=1)
        return out

    def _embedded_groups(self, network: Any, groups: list[list[Any]]) -> Any:
        """Joint embeddings, mean and scale for grouped multi-channel items.

        Returns:
            A float64 tensor of shape ``(sum(len(g) for g in groups), width)``
            in group-then-channel order.
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        recipe = self._recipe()
        spread_rows = []
        for group in groups:
            for col in group:
                tail = col[-recipe.context :]
                # Fall back to the full channel if a peer channel keeps it
                # unobserved inside the trailing context window.
                window = (
                    tail
                    if len(col) <= recipe.context or bool(tail.isfinite().any())
                    else col
                )
                spread_rows.append(torch.stack(_spread(window, constant=0.0)))
        spread = torch.stack(spread_rows).double()
        pooled = recipe.pooled_groups(
            network,
            groups,
            pooling=self.pooling,
            n_bins=self.n_bins,
            n_groups=self.n_groups,
        )
        return torch.cat([pooled.to(spread), spread], dim=1)

    def _embedded(self, network: Any, series: list[Any]) -> Any:
        """The embeddings of series, on torch's autograd graph.

        Args:
            network: What :meth:`_load` returned.
            series: Float torch tensors of shape (length,), with ``NaN``
                for a missing value; none starts or ends with one.

        Returns:
            The embeddings, a float64 tensor of shape (len(series), width)
            on the device of ``series``.
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        recipe = self._recipe()
        spread = torch.stack(
            [
                torch.stack(_spread(values[-recipe.context :], constant=0.0))
                for values in series
            ]
        ).double()
        pooled = recipe.pooled(
            network,
            series,
            pooling=self.pooling,
            n_bins=self.n_bins,
            n_groups=self.n_groups,
        )
        return torch.cat([pooled.to(spread), spread], dim=1)


def _spread(values: Any, constant: float) -> tuple[Any, Any]:
    """The mean and the standard deviation of a series' finite values.

    Args:
        values: A float torch tensor of shape (length,), with at least one
            finite value.
        constant: The standard deviation to give a constant series.

    Returns:
        Two tensors of shape (): the mean and the population standard
        deviation, whose gradient is finite for a constant series too.
    """
    observed = values[values.isfinite()]
    variance = observed.var(correction=0)
    return observed.mean(), _arrays.deviation(variance, constant)


def _is_constant_tensor(values: Any) -> bool:
    """Whether ``values`` has no finite values or equal min and max."""
    observed = values[values.isfinite()]
    return observed.numel() == 0 or bool(observed.max() == observed.min())


def _steady(values: Any, *, detach: bool = True) -> Any:
    """A window with constant finite values zeroed out (preserving ``NaN``).

    Args:
        values: The window a network normalizes, a float torch tensor of
            shape (length,), with ``NaN`` for a missing value.
        detach: Whether to detach a constant window from the autograd graph.

    Returns:
        ``values`` unchanged if non-constant; otherwise finite entries are
        replaced with ``0.0`` (preserving non-finite markers), detached when
        ``detach`` is ``True`` or keeping finite zero gradients when ``False``.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    finite = values.isfinite()
    observed = values[finite]
    if observed.numel() == 0:
        return values.detach() if detach else values
    if bool(observed.max() == observed.min()):
        if detach:
            return torch.where(
                finite, values.new_zeros(()), values.detach()
            ).detach()
        clean = values.masked_fill(~finite, 0.0)
        return torch.where(finite, clean * 0.0 + 0.0, values)
    return values


def _left_padded(windows: list[Any], length: int, fill: float = np.nan) -> Any:
    """Series padded on the left with ``fill`` to ``length`` and stacked.

    Args:
        windows: Float torch tensors of shape (at most ``length``,).
        length: The length of each padded series.
        fill: The value of the padding.

    Returns:
        A tensor of shape (len(windows), length).
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    return torch.stack(
        [
            torch.cat([values.new_full((length - len(values),), fill), values])
            for values in windows
        ]
    )


def _rounded_recurrence(
    dtype: Any, inputs: Any, states: Any, kernel: Any, bias: Any
) -> tuple[Any, Any]:
    """TiRex's sLSTM recurrence, with each product rounded once.

    tirex-ts (``sLSTMCellTorch.slstm_forward``) multiplies each step's
    bfloat16 state by the bfloat16 recurrent kernel in bfloat16, and keeps
    the state in bfloat16. Torch's kernel for that product, chosen by the
    processor (oneDNN's AVX512-BF16 or AVX-512 path, or torch's own), sums
    in float32 in its own order, so the product's bfloat16 rounding
    differs now and then; over the recurrence, the embeddings that two of
    those kernels give differ by up to 0.095. Here the product of the same
    bfloat16 values is summed in ``dtype`` and then rounded to bfloat16, so
    the kernel does not matter; the rest is tirex-ts's.

    Args:
        dtype: The torch float type each product is summed in.
        inputs: Each step's gate inputs, a bfloat16 tensor of shape
            (steps, batch, 4 * width).
        states: The initial states, shape (4, batch, width).
        kernel: The recurrent kernel, a bfloat16 tensor of shape
            (heads, width / heads, 4 * width / heads).
        bias: The gate biases, a float32 tensor of shape (4 * width,).

    Returns:
        Each step's output, of shape (steps, batch, width), and the last
        states, of shape (4, batch, width), both in bfloat16.
    """
    from tirex.models.slstm import cell  # noqa: PLC0415 - an optional extra.
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    steps, batch, _ = inputs.shape
    heads = kernel.shape[0]
    summed = kernel.to(dtype)
    state = states.to(kernel.dtype).unbind(dim=0)
    outputs = []
    for step in range(steps):
        # Each head's (batch, width / heads) by (width / heads, 4 * width /
        # heads) product, with no copy of the kernel per series.
        head_states = state[0].to(dtype).reshape(batch, heads, -1)
        product = (
            torch.bmm(head_states.transpose(0, 1), summed)
            .transpose(0, 1)
            .to(kernel.dtype)
            .reshape(batch, heads, 4, -1)
            .transpose(1, 2)
            .reshape(batch, -1)
        )
        state = [
            value.to(kernel.dtype)
            for value in cell.sLSTMCellTorch.slstm_forward_pointwise(
                inputs[step].float(),
                product.float(),
                bias.float(),
                [value.float() for value in state],
            )
        ]
        outputs.append(state[0])
    return torch.stack(outputs), torch.stack(state)


def _interpolated(values: Any) -> Any:
    """A series with each missing value filled linearly from its neighbours.

    It computes what ``np.interp`` does, on torch's autograd graph: a
    filled value's gradient goes to its two neighbours.

    Args:
        values: The series, a float torch tensor of shape (length,), with
            ``NaN`` for a missing value; it starts and ends with a finite
            one.

    Returns:
        The filled series, of the same shape.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    finite = values.isfinite()
    if bool(finite.all()):
        return values
    known = np.flatnonzero(_arrays.detached(finite))
    position = np.arange(len(values))
    # The known values on either side of each position, as np.interp's.
    right = np.clip(np.searchsorted(known, position, side="right"), 1, None)
    left = known[right - 1]
    right = known[np.minimum(right, len(known) - 1)]
    start = values[torch.as_tensor(left, device=values.device)]
    end = values[torch.as_tensor(right, device=values.device)]
    span = values.new_tensor(np.maximum(right - left, 1))
    offset = values.new_tensor(position - left)
    filled = (end - start) / span * offset + start
    return torch.where(finite, values, filled)


def _trimmed(row: Any) -> Any:
    """A padded series from its first finite value to its last.

    Args:
        row: A float torch tensor of shape (length,), with ``NaN`` for
            padding or a missing value.

    Returns:
        The series, a view of ``row`` that keeps its gradient.

    Raises:
        lazy._steps.BarrierError: If it has no finite value.
    """
    finite = np.flatnonzero(np.isfinite(_arrays.detached(row)))
    if not finite.size:
        raise _steps.BarrierError("a series has no finite value")
    return row[finite[0] : finite[-1] + 1]


def _trimmed_2d(row: Any) -> Any:
    """A padded multi-channel series trimmed to its first/last finite row.

    Raises:
        lazy._steps.BarrierError: If any channel has no finite value.
    """
    finite = np.isfinite(_arrays.detached(row))
    if not finite.any(axis=0).all():
        raise _steps.BarrierError("a channel has no finite value")
    finite_rows = np.flatnonzero(finite.any(axis=1))
    return row[finite_rows[0] : finite_rows[-1] + 1]


def _masked_norm(norm: Any) -> Any:
    """Chronos's instance norm, with no ``NaN`` on the autograd graph.

    Args:
        norm: A ``chronos.chronos_bolt.InstanceNorm``.

    Returns:
        An instance norm that gives what ``norm`` gives, but whose gradient
        is finite where the context has a missing value, and for a
        constant window.
    """
    import chronos  # noqa: PLC0415 - an optional, heavy extra.
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    class MaskedNorm(chronos.chronos_bolt.InstanceNorm):
        """``InstanceNorm`` whose statistics skip a missing value."""

        def forward(
            self, x: Any, loc_scale: tuple[Any, Any] | None = None
        ) -> tuple[Any, tuple[Any, Any]]:
            """Standardizes ``x``, as ``InstanceNorm.forward`` does.

            Its ``(x - loc).square().nanmean()`` and division multiply a
            ``NaN`` by a zero gradient, which gives ``NaN``; here a
            missing value takes no part in the arithmetic.
            """
            if loc_scale is not None:
                return super().forward(x, loc_scale)
            dtype = x.dtype
            x = x.to(torch.float32)
            observed = x.isfinite()
            values = torch.where(observed, x, 0.0)
            count = observed.sum(dim=-1, keepdim=True)
            # A window with no observed value: loc 0 and scale 1, as
            # upstream's nan_to_num gives.
            some = count > 0
            count = torch.where(some, count, 1)
            loc = values.sum(dim=-1, keepdim=True) / count
            centred = torch.where(observed, values - loc, 0.0)
            variance = centred.square().sum(dim=-1, keepdim=True) / count
            scale = _arrays.deviation(variance, self.eps)
            scale = torch.where(some, scale, 1.0)
            scaled = centred / scale
            if self.use_arcsinh:
                scaled = torch.arcsinh(scaled)
            scaled = torch.where(observed, scaled, np.nan)
            return scaled.to(dtype), (loc, scale)

    return MaskedNorm(eps=norm.eps, use_arcsinh=norm.use_arcsinh)


def _observed_tokens(
    windows: list[_typing.FloatArray], patch: int, tokens: int
) -> npt.NDArray[np.float64]:
    """Which tokens of a batch hold an observed value, as weights.

    Args:
        windows: The values each series' network reads, with ``NaN`` for
            a missing value.
        patch: The number of values in one token.
        tokens: The tokens of the batch; each series' come last.

    Returns:
        1 for a token with an observed value, else 0, shape
        (len(windows), tokens).
    """
    observed = np.zeros((len(windows), tokens))
    for row, values in zip(observed, windows, strict=True):
        flags = _tokens(values, patch)
        row[tokens - len(flags) :] = flags
    return observed


def _tokens(values: _typing.FloatArray, patch: int) -> npt.NDArray[np.bool_]:
    """Which tokens of a series hold an observed value.

    Args:
        values: The series, with ``NaN`` for a missing value.
        patch: The number of values in one token; a series is padded on
            the left to whole tokens.

    Returns:
        One flag per token, shape (ceil(len(values) / patch),).
    """
    padded = np.concatenate([np.full(-len(values) % patch, np.nan), values])
    return np.isfinite(padded.reshape(-1, patch)).any(axis=1)


def _extract_series_items(
    X: Any,  # noqa: GS030 - scikit-learn's X.
    *,
    owner: str,
    hint: str = "",
) -> Any:
    """Extracts a column of series and rejects a single irregular frame."""
    if isinstance(X, np.ndarray) and X.dtype != object:
        return X
    if _time_irregular.looks_like_irregular_frame(X):
        suffix = f"; {hint}" if hint else "; wrap it as [df]"
        raise ValueError(
            f"{owner} expects a column (sequence or Series) of time "
            f"series, not a single irregular DataFrame{suffix}"
        )
    return _base._as_items(X)  # noqa: SLF001 - shared item reader.


def _contains_irregular_item(items: Any) -> bool:
    """Whether any non-missing entry of ``items`` looks irregular."""
    if isinstance(items, np.ndarray) and items.dtype != object:
        return False
    for item in items:
        if not _time_irregular.looks_like_irregular_frame(item):
            continue
        if not _time_irregular.is_missing_series(item):
            return True
    return False


def _raw_series(item: Any) -> _typing.FloatArray | None:
    """Converts ``item`` (including DataFrames) to float array, or ``None``."""
    if _time_irregular.looks_like_irregular_frame(item):
        return None
    try:
        raw = (
            item.to_numpy(dtype=float, na_value=np.nan)
            if isinstance(item, pd.DataFrame)
            else np.asarray(item, dtype=float)
        )
    except (TypeError, ValueError):
        return None
    return np.asarray(raw, dtype=float)


def _transposed_shape(items: Any) -> tuple[int, int] | None:
    """Largest ``(length, n_channels)`` if every non-missing item is wider.

    Args:
        items: Extracted sequence or numeric array of regular series items.

    Returns:
        ``(length, n_channels)`` of the longest non-missing item when at
        least one non-missing item is present and every non-missing item is
        a 2-D numeric array with ``n_channels > length``; otherwise
        ``None``.
    """
    if isinstance(items, np.ndarray) and items.dtype != object:
        if items.ndim != 3 or items.shape[2] <= items.shape[1]:
            return None
        if any(not _time_irregular.is_missing_series(item) for item in items):
            return int(items.shape[1]), int(items.shape[2])
        return None
    longest: tuple[int, int] | None = None
    for item in items:
        if _time_irregular.is_missing_series(item):
            continue
        raw = _raw_series(item)
        if raw is None or raw.ndim != 2 or raw.shape[1] <= raw.shape[0]:
            return None
        shape = (int(raw.shape[0]), int(raw.shape[1]))
        if longest is None or shape > longest:
            longest = shape
    return longest


def _series_length(item: Any) -> int:
    """Time-axis length of a 1-D or (length, n_channels) item."""
    if isinstance(item, pd.DataFrame):
        return len(item)
    try:
        shape = item.shape if hasattr(item, "shape") else np.shape(item)
    except ValueError:
        return int(np.size(item))
    return int(shape[0]) if shape else int(np.size(item))


def _inferred_channels(item: Any) -> int:
    """Channel count inferred from the first non-missing item."""
    if isinstance(item, pd.DataFrame):
        return (
            int(item.shape[1]) if item.ndim == 2 and item.shape[1] >= 1 else 1
        )
    try:
        shape = item.shape if hasattr(item, "shape") else np.shape(item)
    except ValueError:
        return 1
    if len(shape) == 2 and shape[1] >= 1:
        return int(shape[1])
    return 1


def _shape_hint(expected: int | None) -> str:
    """Expected shape string for time-series validation errors."""
    if expected is None:
        return "(length,) or (length, n_channels)"
    if expected == 1:
        return "(length,) or (length, 1) for n_channels=1"
    return f"(length, {expected}) to match n_channels={expected}"


def _as_1d(item: Any) -> _typing.FloatArray:
    """Reads one single-channel item as a 1-D float array."""
    if (
        type(item) is np.ndarray
        and item.ndim == 1
        and item.dtype.kind in "biuf"
    ):
        return item.astype(float, copy=False)
    return _as_2d_channels(item, 1)[:, 0]


def _values_1d(item: Any) -> _typing.FloatArray:
    """Finite float values of one 1-D time series, in order."""
    series = _as_1d(item)
    finite = series[np.isfinite(series)]
    if not finite.size:
        raise ValueError("a time series has no finite value")
    return finite


def _as_2d_channels(item: Any, expected: int | None) -> _typing.FloatArray:
    """Reads a 1-D or 2-D series into shape (length, n_channels).

    Raises:
        ValueError: If ``item`` cannot read as floats, has rank other than
            1 or 2, has zero channels, or disagrees with ``expected``.
    """
    try:
        series = (
            item.to_numpy(dtype=float, na_value=np.nan)
            if isinstance(item, pd.DataFrame)
            else np.asarray(item, dtype=float)
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"a time series must have shape {_shape_hint(expected)};"
            f" could not read {type(item).__name__} as numbers"
        ) from error
    if series.ndim == 1:
        if expected not in (None, 1):
            raise ValueError(
                f"a time series must have shape (length, {expected}) to"
                f" match n_channels={expected}; got shape {series.shape}"
            )
        return series[:, np.newaxis]
    if series.ndim == 2 and series.shape[1] >= 1:
        if expected is not None and series.shape[1] != expected:
            raise ValueError(
                f"a time series must have shape {_shape_hint(expected)};"
                f" got shape {series.shape}"
            )
        return series
    raise ValueError(
        "a time series must have shape (length,) or (length, n_channels);"
        f" got shape {series.shape}"
    )


def _longest_observed_channel(item: Any, expected: int | None) -> int:
    """Longest trimmed channel length of ``item`` (0 if unreadable)."""
    try:
        arr = _as_2d_channels(item, expected)
    except (TypeError, ValueError):
        return 0
    lengths = [
        len(_observed(arr[:, ch]))
        for ch in range(arr.shape[1])
        if np.isfinite(arr[:, ch]).any()
    ]
    return max(lengths, default=0)


def _observed(item: Any) -> _typing.FloatArray:
    """One 1-D time series from its first finite value to its last."""
    series = np.asarray(item, dtype=float)
    if series.ndim != 1:
        raise ValueError(
            "a time series must be one-dimensional; got an item of shape"
            f" {series.shape}"
        )
    finite = np.flatnonzero(np.isfinite(series))
    if not finite.size:
        raise ValueError("a time series has no finite value")
    series = series[finite[0] : finite[-1] + 1]
    return np.where(np.isfinite(series), series, np.nan)


def _observed_2d(arr: _typing.FloatArray) -> _typing.FloatArray:
    """A 2-D series trimmed to its first/last finite row; gaps become NaN."""
    is_finite = np.isfinite(arr)
    finite = np.flatnonzero(is_finite.any(axis=1))
    if not finite.size:
        raise ValueError("a time series has no finite value")
    start, stop = finite[0], finite[-1] + 1
    return np.where(is_finite[start:stop], arr[start:stop], np.nan)
