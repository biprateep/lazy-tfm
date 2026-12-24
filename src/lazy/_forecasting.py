# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Causal loading and windowing for multi-target forecasting benchmarks.

Parquet and Arrow IPC stream files are fetched exclusively through
:func:`huggingface_hub.hf_hub_download` (honoring ``HF_HUB_OFFLINE``), verified
against pinned SHA-256 digests via :mod:`lazy._checksum`, and read with
:mod:`pyarrow` (the ``multabench`` extra).
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import datetime
import math
import os
import pathlib
import re
from typing import Any, Literal

import numpy as np
import pandas as pd

from lazy import _checksum

SERIES_COLUMN = "series"
"""Feature column holding each row's past-observed context window."""

_LEGACY_FREQ = {
    "A": "YE",
    "AS": "YS",
    "Y": "YE",
    "Q": "QE",
    "M": "ME",
    "H": "h",
    "T": "min",
    "S": "s",
    "L": "ms",
    "U": "us",
    "N": "ns",
}
_FREQ_RE = re.compile(r"^(\d*)([A-Za-z]+)(-[A-Za-z]+)?$")
_TEST_SPLIT = 0.1
_MAX_WINDOW = 20
_BINARY_SELECT_THRESHOLD = 1_000_000
_NS_MIN = pd.Timestamp("1678-01-01")
_NS_MAX = pd.Timestamp("2261-12-31")
_EPOCH = datetime.datetime(1970, 1, 1)


@dataclasses.dataclass(frozen=True)
class ForecastFile:
    """One pinned file inside a forecasting dataset repository.

    Attributes:
        path: Relative path to the file inside the repository.
        sha256: Pinned 64-character lowercase hex SHA-256 digest.
        size_bytes: Exact file size in bytes at the task revision.
    """

    path: str
    sha256: str
    size_bytes: int


@dataclasses.dataclass(frozen=True)
class ForecastTask:
    """Metadata for one pinned forecasting benchmark task.

    Attributes:
        name: Lowercase dataset slug after ``"<suite>/"``.
        task_id: Upstream benchmark task identifier (e.g. ``"ETT_1W"``).
        suite: Suite prefix and cache subdirectory (e.g. ``"fev_bench"``).
        source: Source family label used for grouped reporting.
        repo_id: Hugging Face Hub dataset repository identifier.
        revision: Pinned 40-character Hugging Face commit hash.
        parquet_path: Relative path to a single legacy parquet file inside the
            repository (superseded by ``files`` when non-empty).
        sha256: Pinned 64-character lowercase hex SHA-256 digest for
            ``parquet_path``.
        size_bytes: Exact file size in bytes for ``parquet_path``.
        n_series: Number of entity series reported upstream.
        targets: Ordered target column names.
        known_dynamic_columns: Covariate columns known at forecast horizon
            ``t0 + horizon``.
        past_dynamic_columns: Covariate columns observed only up to origin
            ``t0``.
        static_columns: Time-invariant entity metadata columns.
        horizon: Forecast horizon ``H`` in time steps (``>= 1``).
        num_windows: Number of non-overlapping evaluation windows ``W``
            (``>= 1``), or ``None`` to derive ``W`` dynamically from series
            length and horizon.
        seasonality: Seasonal lag period ``S`` in time steps.
        source_url: Upstream source page whose terms apply.
        default_n_rows: Finite row count (train plus test) for ``targets[0]``
            under default options (``context_length=512``, ``n_train=512``,
            ``n_test=None``).
        default_n_features: Feature column count (including ``"series"``) for
            ``targets[0]`` under default options.
        files: Ordered shard specifications for single- or multi-file tasks.
        file_format: Storage format, ``"parquet"`` or ``"arrow_ipc"``.
        offset: Optional split boundary offset (negative counts from series
            end) used to place test origin 0.
        freq: Optional pandas frequency string overriding per-row metadata.
        license: Upstream license label and terms summary.
        overlaps_fev_bench: Matching ``fev_bench/*`` task names, if any.
        overlaps_benchmarks: Matching task names in other benchmark suites
            (e.g. ``chronos/*``), if any.
        training_overlap_note: Sourced encoder training-overlap notes.
        unroll_columns: Multivariate parquet columns to unroll into separate
            univariate entity series ``f"{entity_id}__{col}"`` mapped to
            ``targets[0]``.
    """

    name: str
    task_id: str
    suite: str
    source: str
    repo_id: str
    revision: str
    parquet_path: str = ""
    sha256: str = ""
    size_bytes: int = 0
    n_series: int = 0
    targets: tuple[str, ...] = ()
    known_dynamic_columns: tuple[str, ...] = ()
    past_dynamic_columns: tuple[str, ...] = ()
    static_columns: tuple[str, ...] = ()
    horizon: int = 1
    num_windows: int | None = None
    seasonality: int = 1
    source_url: str = ""
    default_n_rows: int = 0
    default_n_features: int = 0
    files: tuple[ForecastFile, ...] = ()
    file_format: Literal["parquet", "arrow_ipc"] = "parquet"
    offset: int | None = None
    freq: str | None = None
    license: str = ""
    overlaps_fev_bench: tuple[str, ...] = ()
    overlaps_benchmarks: tuple[str, ...] = ()
    training_overlap_note: str = ""
    unroll_columns: tuple[str, ...] = ()

    @property
    def resolved_files(self) -> tuple[ForecastFile, ...]:
        """Ordered pinned files for this task."""
        if self.files:
            return self.files
        if self.parquet_path:
            return (
                ForecastFile(self.parquet_path, self.sha256, self.size_bytes),
            )
        return ()

    @property
    def total_size_bytes(self) -> int:
        """Total download size across all pinned files in bytes."""
        return sum(spec.size_bytes for spec in self.resolved_files)

    @property
    def url(self) -> str:
        """Pinned Hugging Face Hub blob URL for this task's primary file."""
        resolved = self.resolved_files
        path = resolved[0].path if resolved else self.parquet_path
        return (
            f"https://huggingface.co/datasets/{self.repo_id}/blob/"
            f"{self.revision}/{path}"
        )

    @property
    def series_columns(self) -> tuple[str, ...]:
        """Ordered past-observed channels placed in ``"series"``."""
        return (
            *self.targets,
            *self.past_dynamic_columns,
            *self.known_dynamic_columns,
        )

    @property
    def n_channels(self) -> int:
        """Total channel count inside ``"series"``."""
        return len(self.series_columns)


@dataclasses.dataclass(frozen=True)
class EntitySeries:
    """One entity's aligned series arrays, optional timestamps, and statics.

    Attributes:
        entity_id: String identifier for this entity.
        timestamps: Time-zone-naive UTC timestamps of shape ``(n_steps,)``,
            or ``None`` when the source provides no timestamps.
        values: Mapping from channel name to 1-D float64 array of shape
            ``(n_steps,)``.
        static: Mapping from static column name to scalar entity value.
    """

    entity_id: str
    timestamps: pd.DatetimeIndex | None
    values: dict[str, np.ndarray]
    static: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class ForecastSplit:
    """Strictly causal train/test split plus per-target lag features.

    Attributes:
        X_train: Base training feature frame (including ``"series"``).
        X_test: Base test feature frame (including ``"series"``).
        y_train: Mapping from target name to shape ``(n_train,)`` float64.
        y_test: Mapping from target name to shape ``(n_test,)`` float64.
        target_last_train: Mapping from target name to last finite value at
            ``<= t0``, shape ``(n_train,)``.
        target_last_test: Same as ``target_last_train`` for test rows, shape
            ``(n_test,)``.
        target_lag_train: Mapping from target name to seasonal lag value
            at or before ``t0``, shape ``(n_train,)``.
        target_lag_test: Same as ``target_lag_train`` for test rows, shape
            ``(n_test,)``.
        train_entity_idx: Entity index per training row, shape ``(n_train,)``.
        train_origins: Origin index ``t0`` per training row, shape
            ``(n_train,)``.
        train_target_idx: Target index ``t0 + H`` per training row, shape
            ``(n_train,)``.
        test_entity_idx: Entity index per test row, shape ``(n_test,)``.
        test_origins: Origin index ``t0`` per test row, shape ``(n_test,)``.
        test_target_idx: Target index ``t0 + H`` per test row, shape
            ``(n_test,)``.
        skipped_entities: Entity IDs shorter than ``horizon + 1``.
        no_train_entities: Kept entity IDs with no causal training origin.
        histories: Causal pre-cutoff slices per target and kept entity.
    """

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: dict[str, np.ndarray]
    y_test: dict[str, np.ndarray]
    target_last_train: dict[str, np.ndarray]
    target_last_test: dict[str, np.ndarray]
    target_lag_train: dict[str, np.ndarray]
    target_lag_test: dict[str, np.ndarray]
    train_entity_idx: np.ndarray
    train_origins: np.ndarray
    train_target_idx: np.ndarray
    test_entity_idx: np.ndarray
    test_origins: np.ndarray
    test_target_idx: np.ndarray
    skipped_entities: tuple[str, ...]
    no_train_entities: tuple[str, ...]
    histories: dict[str, tuple[np.ndarray, ...]] = dataclasses.field(
        default_factory=dict, repr=False
    )

    def training_histories(self, target: str) -> tuple[np.ndarray, ...]:
        """Returns copies of the causal pre-cutoff slices for ``target``.

        Args:
            target: Target column name from this split.

        Returns:
            Tuple of 1-D float64 arrays, one per kept entity with at least one
            pre-cutoff observation.

        Raises:
            ValueError: If ``target`` is not a target of this split.
        """
        if target not in self.histories:
            raise ValueError(
                f"unknown target {target!r}; choose one of {list(self.y_train)}"
            )
        return tuple(arr.copy() for arr in self.histories[target])

    def select_target(
        self, target: str, *, drop_nonfinite: bool = True
    ) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """Builds ``(X_train, X_test, y_train, y_test)`` for one target.

        Adds ``target_last_value`` and (when at least one training row has a
        finite lag) ``target_seasonal_lag`` immediately before ``"series"``.

        Args:
            target: Target column name from this split.
            drop_nonfinite: When ``True``, drop rows whose target value is
                NaN or infinite from both splits and reset indices.

        Returns:
            Tuple ``(X_train, X_test, y_train, y_test)`` where each ``y`` is
            1-D float64.

        Raises:
            ValueError: If ``target`` is not a target of this split.
        """
        if target not in self.y_train:
            raise ValueError(
                f"unknown target {target!r}; choose one of {list(self.y_train)}"
            )
        base_cols = [c for c in self.X_train.columns if c != SERIES_COLUMN]
        X_tr = self.X_train[base_cols].reset_index(drop=True).copy()
        X_te = self.X_test[base_cols].reset_index(drop=True).copy()
        X_tr["target_last_value"] = self.target_last_train[target]
        X_te["target_last_value"] = self.target_last_test[target]
        if np.isfinite(self.target_lag_train[target]).any():
            X_tr["target_seasonal_lag"] = self.target_lag_train[target]
            X_te["target_seasonal_lag"] = self.target_lag_test[target]
        X_tr[SERIES_COLUMN] = self.X_train[SERIES_COLUMN].reset_index(drop=True)
        X_te[SERIES_COLUMN] = self.X_test[SERIES_COLUMN].reset_index(drop=True)
        y_tr = self.y_train[target].copy()
        y_te = self.y_test[target].copy()
        if drop_nonfinite:
            fin_tr = np.isfinite(y_tr)
            fin_te = np.isfinite(y_te)
            X_tr = X_tr.iloc[fin_tr].reset_index(drop=True)
            X_te = X_te.iloc[fin_te].reset_index(drop=True)
            y_tr = y_tr[fin_tr]
            y_te = y_te[fin_te]
        return X_tr, X_te, y_tr, y_te


def _offline() -> bool:
    """True when Hugging Face offline mode is requested via env vars."""
    return os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes")


def _require_pyarrow() -> tuple[Any, Any]:
    """Imports ``pyarrow`` and ``pyarrow.parquet``, naming ``multabench``.

    Raises:
        ImportError: If ``pyarrow`` itself is not installed, or re-raises any
            transitive import failure untouched.
    """
    try:
        import pyarrow as pa  # noqa: PLC0415 - optional extra.
        import pyarrow.parquet as pq  # noqa: PLC0415 - optional extra.
    except ImportError as error:
        if (error.name or "").partition(".")[0] != "pyarrow":
            raise
        raise ImportError(
            "Forecasting benchmark tables require pyarrow:"
            " pip install 'lazy-tfm[multabench]'"
        ) from error
    return pa, pq


def _validate_positive_int(
    name: str, value: object, *, allow_none: bool
) -> int | None:
    """Validates an optional positive integer (rejecting booleans)."""
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be a positive integer, got None")
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be >= 1, got {out}")
    return out


def _validate_target(task: ForecastTask, target: str | None) -> str:
    """Validates the target column name, defaulting to ``targets[0]``."""
    if target is None:
        return task.targets[0]
    if target not in task.targets:
        raise ValueError(
            f"unknown target {target!r} for {task.name!r}; choose one of"
            f" {list(task.targets)}"
        )
    return target


def _cached_files(
    task: ForecastTask, folder: pathlib.Path
) -> list[pathlib.Path]:
    """Returns checksum-verified local paths, downloading missing shards."""
    resolved = task.resolved_files
    if not resolved:
        raise ValueError(f"task {task.task_id!r} defines no files")
    paths: list[pathlib.Path] = []
    for spec in resolved:
        target = folder / spec.path
        if target.is_file():
            _checksum.verify_path(target, spec.sha256, spec.path)
            paths.append(target)
            continue
        fetched = _fetch(task, spec.path, folder)
        try:
            _checksum.verify_path(fetched, spec.sha256, spec.path)
        except OSError:
            if fetched.resolve().is_relative_to(folder.resolve()):
                fetched.unlink(missing_ok=True)
            raise
        paths.append(fetched)
    return paths


def _fetch(
    task: ForecastTask, filename: str, folder: pathlib.Path
) -> pathlib.Path:
    """Downloads one file at the pinned Hub commit, reusing the HF cache."""
    import huggingface_hub  # noqa: PLC0415 - kept out of `import lazy`.

    cached = huggingface_hub.try_to_load_from_cache(
        repo_id=task.repo_id,
        filename=filename,
        repo_type="dataset",
        revision=task.revision,
    )
    if isinstance(cached, str):
        cached_path = pathlib.Path(cached)
        if cached_path.is_file():
            return cached_path
    return pathlib.Path(
        huggingface_hub.hf_hub_download(
            repo_id=task.repo_id,
            filename=filename,
            repo_type="dataset",
            revision=task.revision,
            local_dir=folder,
            local_files_only=_offline(),
        )
    )


def _normalize_freq(freq: str) -> str:
    """Normalizes legacy pandas frequency aliases to pandas 3 names."""
    match = _FREQ_RE.fullmatch(freq.strip())
    if match is None:
        return freq
    mult, unit, anchor = match.groups()
    mapped = _LEGACY_FREQ.get(unit, unit)
    return f"{mult}{mapped}{anchor or ''}"


def _is_nested_sequence(value: Any) -> bool:
    """True when ``value`` is a non-empty sequence of sequences/arrays."""
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) == 0:
        return False
    first = value[0]
    return isinstance(first, (list, tuple, np.ndarray))


def _unpack_channel_field(
    raw: Any,
    names: tuple[str, ...],
    field_name: str,
    entity_id: str,
) -> dict[str, np.ndarray]:
    """Unpacks a 1-D or 2-D ``(n_channels, n_steps)`` sequence field."""
    if _is_nested_sequence(raw):
        if len(raw) != len(names):
            raise ValueError(
                f"entity {entity_id!r} field {field_name!r} has {len(raw)}"
                f" channels, expected {len(names)}"
            )
        return {
            name: _to_float64(series)
            for name, series in zip(names, raw, strict=True)
        }
    if len(names) != 1:
        raise ValueError(
            f"entity {entity_id!r} field {field_name!r} is 1-D, expected"
            f" {len(names)} channels"
        )
    return {names[0]: _to_float64(raw)}


def _extract_float_list_column(col: Any, pa: Any) -> list[np.ndarray]:
    """Extracts a list-of-float Arrow column into 1-D float64 NumPy arrays."""
    out: list[np.ndarray] = []
    for chunk in col.chunks:
        ctype = chunk.type
        if (
            pa.types.is_list(ctype) or pa.types.is_large_list(ctype)
        ) and chunk.null_count == 0:
            offsets = chunk.offsets.to_numpy(zero_copy_only=False)
            vals = chunk.values.cast(pa.float64()).to_numpy(
                zero_copy_only=False
            )
            for i in range(len(chunk)):
                out.append(vals[int(offsets[i]) : int(offsets[i + 1])])
        else:
            out.extend(_to_float64(v) for v in chunk.to_pylist())
    return out


def _extract_timestamp_list_column(
    col: Any, pa: Any
) -> list[pd.DatetimeIndex | None]:
    """Extracts a list-of-timestamp Arrow column with grid caching."""
    cache: dict[
        tuple[int, int, int, str], list[tuple[np.ndarray, pd.DatetimeIndex]]
    ] = {}
    out: list[pd.DatetimeIndex | None] = []
    for chunk in col.chunks:
        ctype = chunk.type
        if (
            (pa.types.is_list(ctype) or pa.types.is_large_list(ctype))
            and pa.types.is_timestamp(ctype.value_type)
            and chunk.null_count == 0
        ):
            vt = ctype.value_type
            vals_arr = chunk.values
            if vt.tz is not None:
                vals_arr = vals_arr.cast(pa.timestamp(vt.unit, tz="UTC")).cast(
                    pa.timestamp(vt.unit)
                )
            np_vals = vals_arr.to_numpy(zero_copy_only=False)
            np_i8 = np_vals.view(np.int64)
            offsets = chunk.offsets.to_numpy(zero_copy_only=False)
            dtype_str = str(np_vals.dtype)
            for i in range(len(chunk)):
                s_idx = int(offsets[i])
                e_idx = int(offsets[i + 1])
                seg = np_vals[s_idx:e_idx]
                if seg.size == 0:
                    out.append(pd.DatetimeIndex(seg))
                    continue
                seg_i8 = np_i8[s_idx:e_idx]
                key = (
                    int(seg_i8[0]),
                    int(seg_i8[-1]),
                    int(seg_i8.size),
                    dtype_str,
                )
                bucket = cache.setdefault(key, [])
                hit: pd.DatetimeIndex | None = None
                for cached_seg, cached_idx in bucket:
                    if np.array_equal(cached_seg, seg_i8):
                        hit = cached_idx
                        break
                if hit is None:
                    hit = pd.DatetimeIndex(seg)
                    bucket.append((seg_i8, hit))
                out.append(hit)
        else:
            for raw in chunk.to_pylist():
                if raw is None:
                    out.append(None)
                else:
                    parsed = pd.DatetimeIndex(pd.to_datetime(raw))
                    if parsed.tz is not None:
                        parsed = parsed.tz_convert("UTC").tz_localize(None)
                    out.append(parsed)
    return out


def _read_parquet_entities(
    task: ForecastTask, paths: Sequence[pathlib.Path], pa: Any, pq: Any
) -> list[EntitySeries]:
    """Reads entity rows from one or more parquet files."""
    if task.unroll_columns:
        if (
            len(task.targets) != 1
            or task.past_dynamic_columns
            or task.known_dynamic_columns
        ):
            raise ValueError(
                f"task {task.task_id!r} unroll_columns requires exactly one"
                " target and no dynamic covariates"
            )
        value_cols = task.unroll_columns
    else:
        value_cols = task.series_columns

    if len(paths) == 1:
        table = pq.read_table(paths[0])
    else:
        table = pa.concat_tables([pq.read_table(p) for p in paths])
    missing = sorted(
        (set(value_cols) | set(task.static_columns)) - set(table.column_names)
    )
    if missing:
        raise ValueError(f"task {task.task_id!r} missing columns: {missing}")

    n_rows = table.num_rows
    has_id = "id" in table.column_names
    has_item = "item_id" in table.column_names
    has_ts = "timestamp" in table.column_names
    ids = (
        [str(v) for v in table["id"].to_pylist()]
        if has_id
        else (
            [str(v) for v in table["item_id"].to_pylist()]
            if has_item
            else [f"series_{i}" for i in range(n_rows)]
        )
    )
    static_cols = {c: table[c].to_pylist() for c in task.static_columns}
    col_arrays = {
        c: _extract_float_list_column(table[c], pa) for c in value_cols
    }
    timestamps: list[pd.DatetimeIndex | None] = (
        _extract_timestamp_list_column(table["timestamp"], pa)
        if has_ts
        else [None] * n_rows
    )

    entities: list[EntitySeries] = []
    for idx in range(n_rows):
        eid = ids[idx]
        ts = timestamps[idx]
        static = {c: static_cols[c][idx] for c in task.static_columns}
        vals = {c: col_arrays[c][idx] for c in value_cols}
        lens = {len(a) for a in vals.values()}
        if len(lens) != 1:
            raise ValueError(f"entity {eid!r} has mismatched lengths: {lens}")
        length = next(iter(lens))
        if ts is not None and len(ts) != length:
            raise ValueError(f"entity {eid!r} timestamp length mismatch")
        if task.unroll_columns:
            target_name = task.targets[0]
            for col in task.unroll_columns:
                entities.append(
                    EntitySeries(
                        f"{eid}__{col}", ts, {target_name: vals[col]}, static
                    )
                )
        else:
            entities.append(EntitySeries(eid, ts, vals, static))
    return entities


def _read_arrow_ipc_entities(
    task: ForecastTask, paths: Sequence[pathlib.Path], pa: Any
) -> list[EntitySeries]:
    """Reads entity rows from one or more Arrow IPC stream shards."""
    norm_task_freq = _normalize_freq(task.freq) if task.freq else None
    date_cache: dict[tuple[pd.Timestamp, int, str], pd.DatetimeIndex] = {}
    entities: list[EntitySeries] = []
    idx = 0
    for path in paths:
        with pa.OSFile(str(path), "rb") as source:
            table = pa.ipc.open_stream(source).read_all()
        col_names = set(table.column_names)
        has_id = "id" in col_names
        has_item = "item_id" in col_names
        has_start = "start" in col_names
        has_freq = "freq" in col_names
        packed = "target" in col_names and not all(
            c in col_names for c in task.series_columns if c != "target"
        )
        required = set(task.static_columns)
        if packed:
            required.add("target")
            if task.past_dynamic_columns:
                required.add("past_feat_dynamic_real")
            if task.known_dynamic_columns:
                required.update(task.known_dynamic_columns)
        else:
            required.update(task.series_columns)
        missing = sorted(required - col_names)
        if missing:
            raise ValueError(
                f"task {task.task_id!r} missing columns: {missing}"
            )
        for row in table.to_pylist():
            eid = (
                str(row["id"])
                if has_id
                else (str(row["item_id"]) if has_item else f"series_{idx}")
            )
            idx += 1
            if packed:
                vals = _unpack_channel_field(
                    row["target"], task.targets, "target", eid
                )
                if task.past_dynamic_columns:
                    vals.update(
                        _unpack_channel_field(
                            row["past_feat_dynamic_real"],
                            task.past_dynamic_columns,
                            "past_feat_dynamic_real",
                            eid,
                        )
                    )
                for col in task.known_dynamic_columns:
                    vals[col] = _to_float64(row[col])
            else:
                vals = {c: _to_float64(row[c]) for c in task.series_columns}
            lens = {len(a) for a in vals.values()}
            if len(lens) != 1:
                raise ValueError(
                    f"entity {eid!r} has mismatched lengths: {lens}"
                )
            length = next(iter(lens))
            ts: pd.DatetimeIndex | None = None
            raw_freq = (
                _normalize_freq(str(row["freq"]))
                if has_freq and row["freq"] is not None
                else norm_task_freq
            )
            if has_start and row["start"] is not None and raw_freq is not None:
                start_ts = pd.Timestamp(row["start"])
                if start_ts.tzinfo is not None:
                    start_ts = start_ts.tz_convert("UTC").tz_localize(None)
                grid_key = (start_ts, length, raw_freq)
                ts = date_cache.get(grid_key)
                if ts is None:
                    ts = pd.date_range(
                        start=start_ts, periods=length, freq=raw_freq
                    )
                    if len(ts) != length:
                        raise ValueError(
                            f"entity {eid!r} timestamp length mismatch"
                        )
                    date_cache[grid_key] = ts
            static = {c: row[c] for c in task.static_columns}
            entities.append(EntitySeries(eid, ts, vals, static))
    return entities


def _to_float64(values: Sequence[Any]) -> np.ndarray:
    """Converts a sequence column entry to 1-D ``float64`` with NaNs."""
    return np.fromiter(
        (np.nan if v is None else float(v) for v in values),
        dtype=np.float64,
        count=len(values),
    )


def load_entities(task: ForecastTask, root: pathlib.Path) -> list[EntitySeries]:
    """Downloads task files once, verifies SHA-256, and reads entities.

    Checks for ``pyarrow`` before touching the cache or calling Hugging Face
    Hub.

    Args:
        task: Pinned task definition.
        root: Cache root directory (``data_home()``).

    Returns:
        Non-empty list of :class:`EntitySeries` records.

    Raises:
        ImportError: If ``pyarrow`` is not installed.
        OSError: If downloading fails or SHA-256 verification fails.
        ValueError: If required columns are missing, lengths disagree,
            ``file_format`` is unsupported, or the table contains no rows.
    """
    if task.file_format not in ("parquet", "arrow_ipc"):
        raise ValueError(
            f"unsupported file_format {task.file_format!r} for"
            f" task {task.task_id!r}"
        )
    pa, pq = _require_pyarrow()
    folder = (root / task.suite / task.revision).resolve()
    paths = _cached_files(task, folder)
    if task.file_format == "parquet":
        entities = _read_parquet_entities(task, paths, pa, pq)
    else:
        entities = _read_arrow_ipc_entities(task, paths, pa)
    if not entities:
        raise ValueError(f"task {task.task_id!r} contains no series rows")
    return entities


def _calendar_features(ts: pd.Timestamp, prefix: str) -> dict[str, float]:
    """Deterministic sin/cos calendar features and elapsed days."""
    hour = float(ts.hour) + float(ts.minute) / 60 + float(ts.second) / 3600
    dow, doy = float(ts.day_of_week), float(ts.day_of_year) - 1.0
    py_ts = datetime.datetime(
        ts.year,
        ts.month,
        ts.day,
        ts.hour,
        ts.minute,
        ts.second,
        ts.microsecond,
    )
    days = (py_ts - _EPOCH).total_seconds() / 86400.0 + float(
        ts.nanosecond
    ) / 86_400_000_000_000.0
    return {
        f"{prefix}_hour_sin": math.sin(2.0 * math.pi * hour / 24.0),
        f"{prefix}_hour_cos": math.cos(2.0 * math.pi * hour / 24.0),
        f"{prefix}_dow_sin": math.sin(2.0 * math.pi * dow / 7.0),
        f"{prefix}_dow_cos": math.cos(2.0 * math.pi * dow / 7.0),
        f"{prefix}_doy_sin": math.sin(2.0 * math.pi * doy / 365.25),
        f"{prefix}_doy_cos": math.cos(2.0 * math.pi * doy / 365.25),
        f"{prefix}_elapsed_days": float(days),
    }


def _last_observed(arr: np.ndarray, t0: int) -> float:
    """Last finite value of ``arr`` at index ``<= t0``, or NaN."""
    seg = arr[: t0 + 1]
    fin = np.flatnonzero(np.isfinite(seg))
    return float(seg[int(fin[-1])]) if fin.size else float("nan")


def _seasonal_lag_value(
    arr: np.ndarray, t0: int, horizon: int, seasonality: int
) -> float:
    """Value full seasons before ``t0 + H`` (at or before ``t0``)."""
    s = max(1, int(seasonality))
    k = max(1, math.ceil(horizon / s))
    idx = t0 + horizon - k * s
    if 0 <= idx <= t0 and math.isfinite(arr[idx]):
        return float(arr[idx])
    return float("nan")


def _dynamic_num_windows(min_length: int, horizon: int) -> int:
    """Computes GIFT-Eval's dynamic window count from shortest series."""
    w = math.ceil(_TEST_SPLIT * min_length / horizon)
    return min(max(1, w), _MAX_WINDOW)


def _entity_test_origins(
    length: int,
    horizon: int,
    num_windows: int | None,
    *,
    offset: int | None = None,
) -> np.ndarray:
    """Computes non-overlapping test origin indices.

    When ``offset`` is ``None``, matches ``autogluon/fev``'s default cutoff:
    ``initial_cutoff = -n_w * horizon``, so the final horizon-end target lands
    at ``length - 1``. When ``offset`` is provided, negative values count from
    ``length`` (matching GluonTS ``split(..., offset=offset)``) and positive
    values count from ``0``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if num_windows is not None and num_windows < 1:
        raise ValueError(f"num_windows must be >= 1, got {num_windows}")
    if length < horizon + 1:
        raise ValueError(
            f"series length {length} must be >= horizon + 1 ({horizon + 1})"
        )
    if offset is not None:
        split_idx = length + offset if offset < 0 else offset
        first = split_idx - 1
        if first < 0:
            raise ValueError(
                f"offset {offset} leaves no past observations for length"
                f" {length}"
            )
        max_w = (length - 1 - first) // horizon
        if max_w < 1:
            raise ValueError(
                f"offset {offset} leaves no horizon={horizon} test window for"
                f" length {length}"
            )
        n_w = max_w if num_windows is None else min(num_windows, max_w)
        return np.array(
            [first + w * horizon for w in range(n_w)], dtype=np.int64
        )
    max_w = (length - 1) // horizon
    n_w = max_w if num_windows is None else min(num_windows, max_w)
    first = length - 1 - n_w * horizon
    return np.array([first + w * horizon for w in range(n_w)], dtype=np.int64)


def _select_train_pairs(
    kept: Sequence[EntitySeries],
    train_ranges: Sequence[tuple[int, int, int]],
    horizon: int,
    *,
    has_ts: bool,
    cap_tr: int | None,
) -> list[tuple[int, int]]:
    """Selects ``(ei, t0)`` pairs in exact ``(sk, ei, t0)`` sorted order."""
    if not train_ranges:
        return []
    use_ns = has_ts and all(
        e.timestamps is not None
        and e.timestamps[0] >= _NS_MIN
        and e.timestamps[-1] <= _NS_MAX
        for e in kept
    )
    unit: Literal["ns", "us"] = "ns" if use_ns else "us"
    slices: list[tuple[int, int, np.ndarray]] = []
    total = 0
    monotone = True
    for ei, min_orig, max_tr in train_ranges:
        if has_ts:
            ts = kept[ei].timestamps
            assert ts is not None
            ts_i64 = ts.as_unit(unit).asi8
            sk_ei = ts_i64[min_orig + horizon : max_tr + 1 + horizon]
        else:
            sk_ei = np.arange(
                min_orig + horizon, max_tr + 1 + horizon, dtype=np.int64
            )
        slices.append((ei, min_orig, sk_ei))
        total += len(sk_ei)
        if (
            monotone
            and len(sk_ei) > 1
            and not bool(np.all(sk_ei[:-1] <= sk_ei[1:]))
        ):
            monotone = False

    if (
        cap_tr is None
        or total <= cap_tr
        or total <= _BINARY_SELECT_THRESHOLD
        or not monotone
    ):
        sk_all = np.concatenate([sk for _, _, sk in slices])
        ei_all = np.concatenate(
            [np.full(len(sk), ei, dtype=np.int64) for ei, _, sk in slices]
        )
        t0_all = np.concatenate(
            [
                np.arange(min_orig, min_orig + len(sk), dtype=np.int64)
                for _, min_orig, sk in slices
            ]
        )
        order = np.lexsort((t0_all, ei_all, sk_all))
        if cap_tr is not None and total > cap_tr:
            pos = np.linspace(0, total - 1, cap_tr, dtype=np.int64)
            order = order[pos]
        return [(int(ei_all[i]), int(t0_all[i])) for i in order]

    pos = np.linspace(0, total - 1, cap_tr, dtype=np.int64)
    k_count = len(pos)
    groups_by_key: dict[tuple[int, int, int], list[list[Any]]] = {}
    min_key = min(int(sk[0]) for _, _, sk in slices)
    max_key = max(int(sk[-1]) for _, _, sk in slices)
    for _, _, sk in slices:
        gkey = (int(sk[0]), int(sk[-1]), len(sk))
        bucket = groups_by_key.setdefault(gkey, [])
        for entry in bucket:
            if np.array_equal(entry[0], sk):
                entry[1] += 1
                break
        else:
            bucket.append([sk, 1])
    unique_groups: list[tuple[np.ndarray, int]] = []
    for bucket in groups_by_key.values():
        for entry in bucket:
            unique_groups.append((entry[0], entry[1]))

    lo = np.full(k_count, min_key, dtype=np.int64)
    hi = np.full(k_count, max_key, dtype=np.int64)
    while bool(np.any(lo < hi)):
        # Overflow-free floor midpoint for signed int64 keys.
        mid = (lo & hi) + ((lo ^ hi) >> 1)
        cnt = np.zeros(k_count, dtype=np.int64)
        for arr, w in unique_groups:
            cnt += w * np.searchsorted(arr, mid, side="right")
        gt = cnt > pos
        hi = np.where(gt, mid, hi)
        lo = np.where(gt, lo, mid + 1)

    uniq_t = np.unique(lo)
    cnt_lt_arr = np.zeros(len(uniq_t), dtype=np.int64)
    for arr, w in unique_groups:
        cnt_lt_arr += w * np.searchsorted(arr, uniq_t, side="left")
    count_lt = {int(t): int(c) for t, c in zip(uniq_t, cnt_lt_arr, strict=True)}

    need: dict[int, list[tuple[int, int]]] = {}
    for k in range(k_count):
        t_val = int(lo[k])
        rem = int(pos[k]) - count_lt[t_val]
        need.setdefault(t_val, []).append((rem, k))
    for reqs in need.values():
        reqs.sort()
    ptrs = {t_val: 0 for t_val in need}
    seen = {t_val: 0 for t_val in need}
    out: list[tuple[int, int] | None] = [None] * k_count

    for ei, min_orig, sk_ei in slices:
        s_lo, s_hi = int(sk_ei[0]), int(sk_ei[-1])
        i0 = int(np.searchsorted(uniq_t, s_lo, side="left"))
        i1 = int(np.searchsorted(uniq_t, s_hi, side="right"))
        for idx in range(i0, i1):
            t_val = int(uniq_t[idx])
            reqs = need[t_val]
            p = ptrs[t_val]
            if p >= len(reqs):
                continue
            left = int(np.searchsorted(sk_ei, t_val, side="left"))
            right = int(np.searchsorted(sk_ei, t_val, side="right"))
            c = right - left
            base = seen[t_val]
            while p < len(reqs) and reqs[p][0] < base + c:
                rem, out_k = reqs[p]
                out[out_k] = (ei, min_orig + left + (rem - base))
                p += 1
            ptrs[t_val] = p
            seen[t_val] = base + c

    filled: list[tuple[int, int]] = []
    for item in out:
        assert item is not None
        filled.append(item)
    return filled


def _subsample_pairs(
    pairs: list[tuple[Any, int, int]], cap: int | None
) -> list[tuple[Any, int, int]]:
    """Deterministically keeps at most ``cap`` evenly spaced pairs."""
    if cap is None or len(pairs) <= cap:
        return pairs
    pos = np.linspace(0, len(pairs) - 1, cap, dtype=np.int64)
    return [pairs[int(i)] for i in pos]


def _check_split_causality(
    split: ForecastSplit, entities: Sequence[EntitySeries] | None = None
) -> None:
    """Verifies every training target precedes test origins in time/index."""
    if not (split.train_target_idx.size and split.test_origins.size):
        return
    if entities is not None and all(e.timestamps is not None for e in entities):
        max_tr_ts = max(
            entities[int(ei)].timestamps[int(ti)]  # type: ignore[index]
            for ei, ti in zip(
                split.train_entity_idx, split.train_target_idx, strict=True
            )
        )
        min_te_ts = min(
            entities[int(ei)].timestamps[int(oi)]  # type: ignore[index]
            for ei, oi in zip(
                split.test_entity_idx, split.test_origins, strict=True
            )
        )
        if max_tr_ts > min_te_ts:
            raise RuntimeError(
                f"chronological split leakage: max train target {max_tr_ts} "
                f"> min test origin {min_te_ts}"
            )
        return
    max_tr = int(np.max(split.train_target_idx))
    min_te = int(np.min(split.test_origins))
    if max_tr > min_te:
        raise RuntimeError(
            f"chronological split leakage: max train target {max_tr} "
            f"> min test origin {min_te}"
        )


def build_split(
    task: ForecastTask,
    entities: Sequence[EntitySeries],
    *,
    context_length: int | None = 512,
    n_train: int | None = 512,
    n_test: int | None = None,
) -> ForecastSplit:
    """Builds a strictly causal split with per-target lag features.

    Each ``"series"`` cell is 1-D float64 of shape ``(len_i,)`` when
    ``task.n_channels == 1``, or 2-D float64 of shape
    ``(len_i, task.n_channels)`` when ``task.n_channels > 1``.

    Args:
        task: Pinned task definition.
        entities: Sequence of :class:`EntitySeries` records.
        context_length: Trailing window length in time steps, or ``None`` for
            full history up to ``t0``.
        n_train: Maximum number of training rows kept via ``np.linspace``, or
            ``None`` for all causal training origins.
        n_test: Maximum number of test rows kept via ``np.linspace``, or
            ``None`` for all test origins.

    Returns:
        Causal :class:`ForecastSplit` holding base features, targets, lags,
        and causal histories.

    Raises:
        ValueError: If options are invalid, timestamps are mixed across
            entities, no entity meets ``horizon + 1``, or no training origins
            exist.
        RuntimeError: If the causality check detects any overlap between
            training targets and test origins.
    """
    ctx = _validate_positive_int(
        "context_length", context_length, allow_none=True
    )
    cap_tr = _validate_positive_int("n_train", n_train, allow_none=True)
    cap_te = _validate_positive_int("n_test", n_test, allow_none=True)

    has_ts = all(e.timestamps is not None for e in entities)
    if any(e.timestamps is not None for e in entities) and not has_ts:
        raise ValueError("mixes entities with and without timestamps")
    kept: list[EntitySeries] = []
    skipped: list[str] = []
    min_len = task.horizon + 1
    for e in entities:
        if len(e.values[task.targets[0]]) < min_len:
            skipped.append(e.entity_id)
        else:
            kept.append(e)
    if not kept:
        raise ValueError(f"task {task.task_id!r} has no entities >= {min_len}")
    effective_windows = (
        task.num_windows
        if task.num_windows is not None
        else _dynamic_num_windows(
            min(len(e.values[task.targets[0]]) for e in kept), task.horizon
        )
    )
    test_by_ent = [
        _entity_test_origins(
            len(e.values[task.targets[0]]),
            task.horizon,
            effective_windows,
            offset=task.offset,
        )
        for e in kept
    ]
    cutoff = (
        min(
            e.timestamps[int(orig[0])]  # type: ignore[index]
            for e, orig in zip(kept, test_by_ent, strict=True)
        )
        if has_ts
        else None
    )
    train_ranges: list[tuple[int, int, int]] = []
    te_cand: list[tuple[Any, int, int]] = []
    hist_limits: list[int] = []
    no_train: list[str] = []
    for ei, (e, origs) in enumerate(zip(kept, test_by_ent, strict=True)):
        earliest = int(origs[0])
        max_tr = earliest - task.horizon
        if has_ts and cutoff is not None:
            assert e.timestamps is not None
            ts_lim = int(e.timestamps.searchsorted(cutoff, side="right") - 1)
            h_lim = min(earliest, ts_lim)
            max_tr = min(max_tr, ts_lim - task.horizon)
        else:
            h_lim = earliest
        hist_limits.append(h_lim)
        min_orig = (
            min(task.n_channels, max_tr // 2)
            if max_tr >= 2 * task.n_channels
            else 0
        )
        if max_tr < min_orig:
            no_train.append(e.entity_id)
        else:
            train_ranges.append((ei, min_orig, max_tr))
        for t0 in origs:
            ti = int(t0)
            sk: Any = (
                e.timestamps[ti] if has_ts and e.timestamps is not None else ti
            )
            te_cand.append((sk, ei, ti))
    if not train_ranges:
        raise ValueError(f"task {task.task_id!r} has no training origins")
    tr_pairs = _select_train_pairs(
        kept, train_ranges, task.horizon, has_ts=has_ts, cap_tr=cap_tr
    )
    te_cand.sort(key=lambda x: (x[0], x[1], x[2]))
    te_pairs = [(ei, ti) for _, ei, ti in _subsample_pairs(te_cand, cap_te)]
    inc_id = len(kept) > 1
    ent_cats = list(dict.fromkeys(e.entity_id for e in kept))
    univariate = task.n_channels == 1

    def _split_part(
        pairs: list[tuple[int, int]],
    ) -> tuple[
        pd.DataFrame,
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        s_list: list[np.ndarray] = []
        rows: list[dict[str, Any]] = []
        e_arr = np.empty(len(pairs), dtype=np.int64)
        o_arr = np.empty(len(pairs), dtype=np.int64)
        t_arr = np.empty(len(pairs), dtype=np.int64)
        ys = {c: np.empty(len(pairs), dtype=np.float64) for c in task.targets}
        lasts = {
            c: np.empty(len(pairs), dtype=np.float64) for c in task.targets
        }
        lags = {c: np.empty(len(pairs), dtype=np.float64) for c in task.targets}
        for ri, (ei, t0) in enumerate(pairs):
            e = kept[ei]
            st = 0 if ctx is None else max(0, t0 - ctx + 1)
            if univariate:
                cell = e.values[task.series_columns[0]][st : t0 + 1].astype(
                    np.float64, copy=True
                )
            else:
                cell = np.column_stack(
                    [e.values[c][st : t0 + 1] for c in task.series_columns]
                ).astype(np.float64, copy=True)
            s_list.append(cell)
            tt = t0 + task.horizon
            row = {c: e.static[c] for c in task.static_columns}
            if inc_id:
                row["entity_id"] = e.entity_id
            if e.timestamps is not None:
                row |= _calendar_features(e.timestamps[t0], "origin")
                row |= _calendar_features(e.timestamps[tt], "target")
            else:
                row["origin_index"], row["target_index"] = float(t0), float(tt)
            for c in task.known_dynamic_columns:
                row[f"known_target__{c}"] = float(e.values[c][tt])
            rows.append(row)
            e_arr[ri], o_arr[ri], t_arr[ri] = ei, t0, tt
            for c in task.targets:
                arr = e.values[c]
                ys[c][ri] = arr[tt]
                lasts[c][ri] = _last_observed(arr, t0)
                lags[c][ri] = _seasonal_lag_value(
                    arr, t0, task.horizon, task.seasonality
                )
        cols = {
            k: (
                pd.Categorical([r[k] for r in rows], categories=ent_cats)
                if inc_id and k == "entity_id"
                else [r[k] for r in rows]
            )
            for k in rows[0]
        }
        frame = pd.DataFrame(cols)
        frame[SERIES_COLUMN] = pd.Series(
            s_list, index=frame.index, dtype=object
        )
        return frame, ys, lasts, lags, e_arr, o_arr, t_arr

    X_tr, y_tr, last_tr, lag_tr, tr_e, tr_o, tr_t = _split_part(tr_pairs)
    X_te, y_te, last_te, lag_te, te_e, te_o, te_t = _split_part(te_pairs)
    histories: dict[str, tuple[np.ndarray, ...]] = {}
    for c in task.targets:
        hists = tuple(
            e.values[c][: lim + 1]
            for e, lim in zip(kept, hist_limits, strict=True)
            if lim >= 0
        )
        histories[c] = hists
    split = ForecastSplit(
        X_train=X_tr,
        X_test=X_te,
        y_train=y_tr,
        y_test=y_te,
        target_last_train=last_tr,
        target_last_test=last_te,
        target_lag_train=lag_tr,
        target_lag_test=lag_te,
        train_entity_idx=tr_e,
        train_origins=tr_o,
        train_target_idx=tr_t,
        test_entity_idx=te_e,
        test_origins=te_o,
        test_target_idx=te_t,
        skipped_entities=tuple(skipped),
        no_train_entities=tuple(no_train),
        histories=histories,
    )
    _check_split_causality(split, kept)
    return split


def load_split(
    task: ForecastTask,
    root: pathlib.Path,
    *,
    context_length: int | None = 512,
    n_train: int | None = 512,
    n_test: int | None = None,
) -> ForecastSplit:
    """Downloads a task parquet once, verifies SHA-256, and builds a split.

    Args:
        task: Pinned task definition.
        root: Cache root directory (``data_home()``).
        context_length: Trailing window length in time steps, or ``None`` for
            full history up to ``t0``.
        n_train: Maximum number of training rows kept via ``np.linspace``, or
            ``None`` for all causal training origins.
        n_test: Maximum number of test rows kept via ``np.linspace``, or
            ``None`` for all test origins.

    Returns:
        Causal :class:`ForecastSplit` covering all targets in ``task``.

    Raises:
        ImportError: If ``pyarrow`` is not installed.
        OSError: If downloading fails or SHA-256 verification fails.
        ValueError: If options are invalid or the parquet fails validation.
    """
    _validate_positive_int("context_length", context_length, allow_none=True)
    _validate_positive_int("n_train", n_train, allow_none=True)
    _validate_positive_int("n_test", n_test, allow_none=True)
    entities = load_entities(task, root)
    return build_split(
        task,
        entities,
        context_length=context_length,
        n_train=n_train,
        n_test=n_test,
    )


def load(
    task: ForecastTask,
    root: pathlib.Path,
    *,
    target: str | None = None,
    context_length: int | None = 512,
    n_train: int | None = 512,
    n_test: int | None = None,
) -> tuple[list[tuple[pd.DataFrame, np.ndarray]], dict[str, str]]:
    """Loads one forecasting target as ``([(X_tr, y_tr), (X_te, y_te)], mod)``.

    Rows with non-finite target values are dropped after ``n_train`` and
    ``n_test`` subsampling so downstream estimators receive clean regression
    targets.

    Args:
        task: Pinned task definition.
        root: Cache root directory (``data_home()``).
        target: Target column name, or ``None`` for ``task.targets[0]``.
        context_length: Trailing window length in time steps, or ``None`` for
            full history up to ``t0``.
        n_train: Maximum number of training rows kept via ``np.linspace``
            before non-finite targets are dropped, or ``None`` for all causal
            training origins.
        n_test: Maximum number of test rows kept via ``np.linspace`` before
            non-finite targets are dropped, or ``None`` for all test origins.

    Returns:
        Tuple ``([(X_train, y_train), (X_test, y_test)], {"series": "time"})``.

    Raises:
        ImportError: If ``pyarrow`` is not installed.
        OSError: If downloading fails or SHA-256 verification fails.
        ValueError: If ``target`` or any numeric option is invalid, or if no
            finite training or test targets remain under ``n_train`` or
            ``n_test``.
    """
    chosen = _validate_target(task, target)
    split = load_split(
        task,
        root,
        context_length=context_length,
        n_train=n_train,
        n_test=n_test,
    )
    X_tr, X_te, y_tr, y_te = split.select_target(chosen, drop_nonfinite=True)
    if len(y_tr) == 0:
        raise ValueError(
            f"no finite training targets remain for {task.name!r} target"
            f" {chosen!r} with n_train={n_train!r}; increase n_train or pass"
            " n_train=None"
        )
    if len(y_te) == 0:
        raise ValueError(
            f"no finite test targets remain for {task.name!r} target"
            f" {chosen!r} with n_test={n_test!r}; increase n_test or pass"
            " n_test=None"
        )
    return [(X_tr, y_tr), (X_te, y_te)], {SERIES_COLUMN: "time"}
