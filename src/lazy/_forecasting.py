# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Causal loading and windowing for multi-target forecasting benchmarks.

Parquet files are fetched exclusively through
:func:`huggingface_hub.hf_hub_download` (honoring ``HF_HUB_OFFLINE``), verified
against pinned SHA-256 digests via :mod:`lazy._checksum`, and read with
:mod:`pyarrow` (the ``multabench`` extra).
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import math
import os
import pathlib
from typing import Any

import numpy as np
import pandas as pd

from lazy import _checksum

SERIES_COLUMN = "series"
"""Feature column holding each row's past-observed context window."""

_MIN_SCALE_REL_STD = 1e-6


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
        parquet_path: Relative path to the parquet file inside the repository.
        sha256: Pinned 64-character lowercase hex SHA-256 digest.
        size_bytes: Exact parquet file size in bytes at ``revision``.
        n_series: Number of entity series reported upstream.
        targets: Ordered target column names.
        known_dynamic_columns: Covariate columns known at forecast horizon
            ``t0 + horizon``.
        past_dynamic_columns: Covariate columns observed only up to origin
            ``t0``.
        static_columns: Time-invariant entity metadata columns.
        horizon: Forecast horizon ``H`` in time steps (``>= 1``).
        num_windows: Number of non-overlapping evaluation windows ``W``
            (``>= 1``).
        seasonality: Seasonal lag period ``S`` in time steps.
        source_url: Upstream source page whose terms apply.
        default_n_rows: Finite row count (train plus test) for ``targets[0]``
            under default options (``context_length=512``, ``n_train=512``,
            ``n_test=None``).
        default_n_features: Feature column count (including ``"series"``) for
            ``targets[0]`` under default options.
    """

    name: str
    task_id: str
    suite: str
    source: str
    repo_id: str
    revision: str
    parquet_path: str
    sha256: str
    size_bytes: int
    n_series: int
    targets: tuple[str, ...]
    known_dynamic_columns: tuple[str, ...]
    past_dynamic_columns: tuple[str, ...]
    static_columns: tuple[str, ...]
    horizon: int
    num_windows: int
    seasonality: int
    source_url: str
    default_n_rows: int = 0
    default_n_features: int = 0

    @property
    def url(self) -> str:
        """Pinned Hugging Face Hub blob URL for this task's parquet file."""
        return (
            f"https://huggingface.co/datasets/{self.repo_id}/blob/"
            f"{self.revision}/{self.parquet_path}"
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
            strictly ``<= t0``, shape ``(n_train,)``.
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
        scales: Mapping from target name to ``(scale, method)`` computed from
            causal training histories only.
        excluded_targets: Mapping from excluded target name to reason string.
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
    scales: dict[str, tuple[float, str]]
    excluded_targets: dict[str, str]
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


def _require_pyarrow() -> Any:
    """Imports ``pyarrow.parquet``, naming the ``multabench`` extra if absent.

    Raises:
        ImportError: If ``pyarrow`` itself is not installed, or re-raises any
            transitive import failure untouched.
    """
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415 - optional extra.
    except ImportError as error:
        if (error.name or "").partition(".")[0] != "pyarrow":
            raise
        raise ImportError(
            "Forecasting benchmark tables are parquet files, which pyarrow"
            " reads: pip install 'lazy-tfm[multabench]'"
        ) from error
    return pq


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


def _cached_file(task: ForecastTask, folder: pathlib.Path) -> pathlib.Path:
    """Returns a checksum-verified local parquet path, downloading if absent."""
    target = folder / task.parquet_path
    if target.is_file():
        _checksum.verify_path(target, task.sha256, task.parquet_path)
        return target
    fetched = _fetch(task, folder)
    try:
        _checksum.verify_path(fetched, task.sha256, task.parquet_path)
    except OSError:
        fetched.unlink(missing_ok=True)
        raise
    return fetched


def _fetch(task: ForecastTask, folder: pathlib.Path) -> pathlib.Path:
    """Downloads one parquet file at the pinned Hub commit."""
    import huggingface_hub  # noqa: PLC0415 - kept out of `import lazy`.

    return pathlib.Path(
        huggingface_hub.hf_hub_download(
            repo_id=task.repo_id,
            filename=task.parquet_path,
            repo_type="dataset",
            revision=task.revision,
            local_dir=folder,
            local_files_only=_offline(),
        )
    )


def _to_float64(values: Sequence[Any]) -> np.ndarray:
    """Converts a sequence column entry to 1-D ``float64`` with NaNs."""
    return np.fromiter(
        (np.nan if v is None else float(v) for v in values),
        dtype=np.float64,
        count=len(values),
    )


def load_entities(task: ForecastTask, root: pathlib.Path) -> list[EntitySeries]:
    """Downloads a task parquet once, verifies SHA-256, and reads entities.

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
        ValueError: If required columns are missing, lengths disagree, or the
            parquet table contains no rows.
    """
    pq = _require_pyarrow()
    folder = (root / task.suite / task.revision).resolve()
    path = _cached_file(task, folder)
    table = pq.read_table(path)
    missing = sorted(
        (set(task.series_columns) | set(task.static_columns))
        - set(table.column_names)
    )
    if missing:
        raise ValueError(f"task {task.task_id!r} missing columns: {missing}")
    has_id = "id" in table.column_names
    has_item = "item_id" in table.column_names
    has_ts = "timestamp" in table.column_names
    entities: list[EntitySeries] = []
    for idx, row in enumerate(table.to_pylist()):
        eid = (
            str(row["id"])
            if has_id
            else (str(row["item_id"]) if has_item else f"series_{idx}")
        )
        vals = {c: _to_float64(row[c]) for c in task.series_columns}
        lens = {len(a) for a in vals.values()}
        if len(lens) != 1:
            raise ValueError(f"entity {eid!r} has mismatched lengths: {lens}")
        length = next(iter(lens))
        ts: pd.DatetimeIndex | None = None
        if has_ts and row["timestamp"] is not None:
            parsed = pd.DatetimeIndex(pd.to_datetime(row["timestamp"]))
            if parsed.tz is not None:
                parsed = parsed.tz_convert("UTC").tz_localize(None)
            if len(parsed) != length:
                raise ValueError(f"entity {eid!r} timestamp length mismatch")
            ts = parsed
        static = {c: row[c] for c in task.static_columns}
        entities.append(EntitySeries(eid, ts, vals, static))
    if not entities:
        raise ValueError(f"task {task.task_id!r} contains no series rows")
    return entities


def _calendar_features(ts: pd.Timestamp, prefix: str) -> dict[str, float]:
    """Deterministic sin/cos calendar features and elapsed days."""
    hour = float(ts.hour) + float(ts.minute) / 60 + float(ts.second) / 3600
    dow, doy = float(ts.day_of_week), float(ts.day_of_year) - 1.0
    days = (ts - pd.Timestamp(0)) / pd.Timedelta(days=1)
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
    """Value one or more full seasons before ``t0 + H`` (strictly <= ``t0``)."""
    s = max(1, int(seasonality))
    k = max(1, math.ceil(horizon / s))
    idx = t0 + horizon - k * s
    if 0 <= idx <= t0 and math.isfinite(arr[idx]):
        return float(arr[idx])
    return float("nan")


def _training_scale(
    histories: Sequence[np.ndarray], seasonality: int
) -> tuple[float, str, float]:
    """Computes training-only ``(scale, method, std_train)``."""
    lag = max(1, int(seasonality))
    pooled_parts = [h[np.isfinite(h)] for h in histories]
    pooled = (
        np.concatenate(pooled_parts)
        if pooled_parts
        else np.empty(0, dtype=np.float64)
    )
    std_tr = float(np.std(pooled)) if pooled.size else float("nan")
    diffs: list[np.ndarray] = []
    for h in histories:
        if len(h) > lag:
            d = np.abs(h[lag:] - h[:-lag])
            f = d[np.isfinite(d)]
            if f.size:
                diffs.append(f)
    if diffs:
        mae = float(np.mean(np.concatenate(diffs)))
        if math.isfinite(mae) and mae > 0.0:
            return mae, "seasonal_naive", std_tr
    if pooled.size:
        med = float(np.median(pooled))
        mad = float(1.4826 * np.median(np.abs(pooled - med)))
        if math.isfinite(mad) and mad > 0.0:
            return mad, "mad", std_tr
        q25, q75 = np.quantile(pooled, [0.25, 0.75])
        iqr = float(q75 - q25)
        if math.isfinite(iqr) and iqr > 0.0:
            return iqr, "iqr", std_tr
    return float("nan"), "unavailable", std_tr


def _entity_test_origins(
    length: int, horizon: int, num_windows: int
) -> np.ndarray:
    """Computes non-overlapping test origin indices ending at ``length - 1``.

    Matches ``autogluon/fev``'s default cutoff formula:
    ``initial_cutoff = -n_w * horizon``, so the past ends at
    ``first = length - 1 - n_w * horizon`` and the final horizon-end target
    lands at ``length - 1``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if num_windows < 1:
        raise ValueError(f"num_windows must be >= 1, got {num_windows}")
    if length < horizon + 1:
        raise ValueError(
            f"series length {length} must be >= horizon + 1 ({horizon + 1})"
        )
    max_w = (length - 1) // horizon
    n_w = min(num_windows, max_w)
    first = length - 1 - n_w * horizon
    return np.array([first + w * horizon for w in range(n_w)], dtype=np.int64)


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
        training scales, excluded targets, and causal histories.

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
    test_by_ent = [
        _entity_test_origins(
            len(e.values[task.targets[0]]), task.horizon, task.num_windows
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
    tr_cand: list[tuple[Any, int, int]] = []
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
            for t0 in range(min_orig, max_tr + 1):
                sk: Any = (
                    e.timestamps[t0 + task.horizon]
                    if has_ts and e.timestamps is not None
                    else t0 + task.horizon
                )
                tr_cand.append((sk, ei, t0))
        for t0 in origs:
            ti = int(t0)
            sk = e.timestamps[ti] if has_ts and e.timestamps is not None else ti
            te_cand.append((sk, ei, ti))
    if not tr_cand:
        raise ValueError(f"task {task.task_id!r} has no training origins")
    tr_cand.sort(key=lambda x: (x[0], x[1], x[2]))
    te_cand.sort(key=lambda x: (x[0], x[1], x[2]))
    tr_pairs = _subsample_pairs(tr_cand, cap_tr)
    te_pairs = _subsample_pairs(te_cand, cap_te)
    inc_id = len(kept) > 1
    ent_cats = list(dict.fromkeys(e.entity_id for e in kept))
    univariate = task.n_channels == 1

    def _split_part(
        pairs: list[tuple[Any, int, int]],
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
        for ri, (_, ei, t0) in enumerate(pairs):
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
    scales: dict[str, tuple[float, str]] = {}
    excluded: dict[str, str] = {}
    histories: dict[str, tuple[np.ndarray, ...]] = {}
    for c in task.targets:
        hists = tuple(
            e.values[c][: lim + 1]
            for e, lim in zip(kept, hist_limits, strict=True)
            if lim >= 0
        )
        histories[c] = hists
        sc, meth, std_tr = _training_scale(hists, task.seasonality)
        scales[c] = (sc, meth)
        if not math.isfinite(sc) or sc <= 0.0:
            excluded[c] = f"non-positive scale ({meth})"
        elif math.isfinite(std_tr) and sc < _MIN_SCALE_REL_STD * std_tr:
            excluded[c] = (
                f"near-constant scale={sc:.3g} < "
                f"{_MIN_SCALE_REL_STD:.0e}*std={std_tr:.3g}"
            )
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
        scales=scales,
        excluded_targets=excluded,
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

    Rows with non-finite target values are dropped so downstream estimators
    receive clean regression targets.

    Args:
        task: Pinned task definition.
        root: Cache root directory (``data_home()``).
        target: Target column name, or ``None`` for ``task.targets[0]``.
        context_length: Trailing window length in time steps, or ``None`` for
            full history up to ``t0``.
        n_train: Maximum number of training rows kept via ``np.linspace``, or
            ``None`` for all causal training origins.
        n_test: Maximum number of test rows kept via ``np.linspace``, or
            ``None`` for all test origins.

    Returns:
        Tuple ``([(X_train, y_train), (X_test, y_test)], {"series": "time"})``.

    Raises:
        ImportError: If ``pyarrow`` is not installed.
        OSError: If downloading fails or SHA-256 verification fails.
        ValueError: If ``target`` or any numeric option is invalid.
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
    return [(X_tr, y_tr), (X_te, y_te)], {SERIES_COLUMN: "time"}
