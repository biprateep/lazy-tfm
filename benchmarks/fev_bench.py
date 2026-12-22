# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
r"""Multi-target ``fev-bench`` GPU benchmark for ``lazy.time`` encoders.

Pre-committed comparison rule (updated before any benchmark result exists):

* **Horizon and comparability:** only the horizon-end step ``t0 + H`` is scored
  (not steps ``1..H`` as in published fev-bench multi-step SQL rankings), so
  these scores are NOT directly comparable with published fev-bench tables.
* **Target features and baseline:** every arm (including ``tabular``) receives
  each scored target's last finite observed value ``target_last_value`` at
  ``<= t0`` and its seasonal lag ``target_seasonal_lag`` at
  ``t0 + H - ceil(H / s) * s`` (at or before ``t0``, omitted if all-NaN in
  training). ``seasonal_naive`` reports the analytical point forecast (CRPS
  equals MAE) with no model, seed, or GPU, summarized as a log-ratio row
  against ``classical_statistics`` like the other arms. Target remains
  ``target_c[t0 + H]``.
* **Constant-target exclusion rule:** compute training-only ``scale_c``
  (seasonal-naive MAE, else MAD, else IQR) and training ``std_train``. Exclude
  target ``c`` with ``status="excluded"`` if ``scale_c`` is non-finite,
  ``<= 0``, or ``< 1e-6 * std_train`` (scale-free, independent of target
  units); excluded targets are listed in the summary. Pairs with
  ``crps <= 1e-12 * scale_c`` are dropped before taking log ratios.
* **Primary score and cluster bootstrap:** average ``log(CRPS(arm) /
  CRPS(classical_statistics))`` over paired seeds, targets, tasks, then
  sources, giving equal weight to each source for both the reported geometric
  mean ratio (``GMR < 1.0`` beats reference; invariant to unit rescaling) and
  its 95% cluster-bootstrap CI (10,000 resamples, seed 0). Task-weighted
  ``task_gmr`` and per-source ``GMR/ref`` are reported alongside without CIs.
* **Exploratory rule:** with 10 pretrained networks tested simultaneously,
  results are exploratory and name ``candidate_default`` only (never
  auto-switching defaults). Tasks that fail to load (``load_error``) are
  recorded, listed by name, and block any candidate until fixed or omitted.
  Memory and time budgets are removed from the rule and reported alongside
  each arm. ``candidate_default`` requires a pretrained arm, zero
  ``load_error`` tasks, zero missing ``(task, target, seed)`` keys, both
  reference and ``pretrained:chronos-t5-tiny`` complete, ``>= 4`` sources, CI
  upper bound ``< 1.0``, and source win rate ``> 0.5`` vs both.
* **Cost and execution:** default ``--max-targets 5`` (evenly spaced),
  ``--n-train 512``, ``--context-length 512``, ``--n-columns 120``. Each task
  is encoded ONCE per arm with ``cache=False`` (timed in ``encode_seconds`` and
  ``encode_peak_gpu_mib``), then ``lazy.clear_model_cache()`` runs before and
  after each arm.
* **Install and first GPU run:** install extras with
  ``uv sync --extra tabpfn --extra encoders --extra tfc-t0 --extra tirex
  --extra multabench``. Run ``ETT_1W`` (13 KB) first on GPU::

      python benchmarks/fev_bench.py --dry-run
      python benchmarks/fev_bench.py --out ett1w.csv --datasets ETT_1W
      python benchmarks/fev_bench.py --out fev_bench.csv
      python benchmarks/fev_bench.py --summarize fev_bench.csv
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import dataclasses
import hashlib
import math
import pathlib
import sys
import tempfile
import time
import traceback
from typing import Any
from unittest import mock
import uuid

import _common
import _fev_bench_summary
import numpy as np
import pandas as pd

import lazy
from lazy import _fev_bench
from lazy import _forecasting
from lazy import datasets
from lazy import encoders
from lazy import time as lazy_time
from lazy.encoders import _base

ROOT = pathlib.Path(__file__).resolve().parent.parent
FEV_REPO = _fev_bench.FEV_REPO
FEV_COMMIT = _fev_bench.FEV_COMMIT
FEV_DATASETS_REPO = _fev_bench.REPO_ID
FEV_DATASETS_REVISION = _fev_bench.REVISION
CLASSICAL_ARMS = {
    "classical_statistics": "time_statistics",
    "classical_power_spectrum": "time_power_spectrum",
    "classical_cross_channel": "time_cross_channel",
}
PRETRAINED_NETWORKS: tuple[str, ...] = tuple(
    sorted(lazy_time.Pretrained.recipes)
)
if "t0-gamma" not in PRETRAINED_NETWORKS:
    raise RuntimeError(f"missing 't0-gamma' in {PRETRAINED_NETWORKS}")
DEFAULT_ARMS: tuple[str, ...] = (
    "seasonal_naive",
    "tabular",
    *CLASSICAL_ARMS,
    *(f"pretrained:{net}" for net in PRETRAINED_NETWORKS),
)
REFERENCE_ARM = _fev_bench_summary.REFERENCE_ARM
BASELINE_ARM = _fev_bench_summary.BASELINE_ARM
KEY_COLUMNS = _fev_bench_summary.KEY_COLUMNS
MIN_SCALE_REL_STD = 1e-6
COLUMNS = (
    "dataset",
    "source",
    "target",
    "arm",
    "backend",
    "version",
    "params",
    "seed",
    "context_length",
    "n_columns",
    "n_train",
    "n_test",
    "scale",
    "scale_method",
    "status",
    "crps",
    "scaled_crps",
    "cde_loss",
    "nll",
    "rmse",
    "encode_seconds",
    "fit_seconds",
    "score_seconds",
    "n_features",
    "encode_peak_rss_mib",
    "encode_peak_gpu_mib",
    "peak_rss_mib",
    "peak_gpu_mib",
    "peak_gpu_reserved_mib",
    "run",
    "error",
)


TaskSpec = _forecasting.ForecastTask
EntitySeries = _forecasting.EntitySeries


@dataclasses.dataclass(frozen=True)
class TaskTable(_forecasting.ForecastSplit):
    """Causal split augmented with benchmark training scales and exclusions."""

    scales: dict[str, tuple[float, str]] = dataclasses.field(
        default_factory=dict
    )
    excluded_targets: dict[str, str] = dataclasses.field(default_factory=dict)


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


def _attach_scales(
    task: TaskSpec, split: _forecasting.ForecastSplit
) -> TaskTable:
    """Computes benchmark scales and exclusions from causal histories."""
    scales: dict[str, tuple[float, str]] = {}
    excluded: dict[str, str] = {}
    for c in task.targets:
        hists = split.training_histories(c)
        sc, meth, std_tr = _training_scale(hists, task.seasonality)
        scales[c] = (sc, meth)
        if not math.isfinite(sc) or sc <= 0.0:
            excluded[c] = f"non-positive scale ({meth})"
        elif math.isfinite(std_tr) and sc < MIN_SCALE_REL_STD * std_tr:
            excluded[c] = (
                f"near-constant scale={sc:.3g} < "
                f"{MIN_SCALE_REL_STD:.0e}*std={std_tr:.3g}"
            )
    return TaskTable(
        X_train=split.X_train,
        X_test=split.X_test,
        y_train=split.y_train,
        y_test=split.y_test,
        target_last_train=split.target_last_train,
        target_last_test=split.target_last_test,
        target_lag_train=split.target_lag_train,
        target_lag_test=split.target_lag_test,
        train_entity_idx=split.train_entity_idx,
        train_origins=split.train_origins,
        train_target_idx=split.train_target_idx,
        test_entity_idx=split.test_entity_idx,
        test_origins=split.test_origins,
        test_target_idx=split.test_target_idx,
        skipped_entities=split.skipped_entities,
        no_train_entities=split.no_train_entities,
        histories=split.histories,
        scales=scales,
        excluded_targets=excluded,
    )


TASKS: tuple[TaskSpec, ...] = _fev_bench.TASKS
TASKS_BY_ID: dict[str, TaskSpec] = _fev_bench.TASKS_BY_ID
SOURCE_MAP: dict[str, str] = _fev_bench.SOURCE_MAP


def summarize_results(
    df: pd.DataFrame,
    *,
    n_boot: int = _fev_bench_summary.BOOTSTRAP_RESAMPLES,
    seed: int = _fev_bench_summary.BOOTSTRAP_SEED,
    min_sources: int = _fev_bench_summary.MIN_SOURCES,
) -> dict[str, Any]:
    """Delegates to :func:`_fev_bench_summary.summarize_results`."""
    return _fev_bench_summary.summarize_results(
        df, SOURCE_MAP, n_boot=n_boot, seed=seed, min_sources=min_sources
    )


def select_targets(task: TaskSpec, max_targets: int | None) -> tuple[str, ...]:
    """Selects up to ``max_targets`` evenly spaced targets per task."""
    if max_targets is None or len(task.targets) <= max_targets:
        return task.targets
    idx = np.linspace(0, len(task.targets) - 1, max_targets, dtype=np.int64)
    return tuple(task.targets[int(i)] for i in idx)


def unique_download_bytes(tasks: Sequence[TaskSpec]) -> tuple[int, int]:
    """Returns ``(n_unique_files, deduplicated_bytes)``."""
    seen: dict[str, tuple[str, int]] = {}
    for t in tasks:
        entry = (t.sha256, t.size_bytes)
        if t.parquet_path in seen and seen[t.parquet_path] != entry:
            raise ValueError(f"conflicting metadata for {t.parquet_path!r}")
        seen[t.parquet_path] = entry
    return len(seen), sum(size for _, size in seen.values())


def _max_table_mib(
    tasks: Sequence[TaskSpec], arms: Sequence[str], n_train: int | None
) -> float:
    """Upper-bound raw float64 embedding matrix size across selected tasks."""
    nets = [a.partition(":")[2] for a in arms if a.startswith("pretrained:")]
    max_w = max(
        (lazy_time.Pretrained.recipes[n].states for n in nets), default=0
    )
    rows = n_train if n_train is not None else 512
    max_ch = max((t.n_channels for t in tasks), default=0)
    return rows * max_ch * max_w * 8 / 2**20


def format_dry_run(
    tasks: Sequence[TaskSpec],
    *,
    arms: Sequence[str],
    max_targets: int | None,
    n_train: int | None,
    seeds: Sequence[int],
) -> str:
    """Formats offline task metadata, fit counts, and memory estimates."""
    n_cfg, n_bytes = unique_download_bytes(tasks)
    n_tgt_total = sum(len(select_targets(t, max_targets)) for t in tasks)
    n_fit_arms = sum(1 for a in arms if a != "seasonal_naive")
    n_fits = n_tgt_total * n_fit_arms * len(seeds)
    sources = sorted({t.source for t in tasks})
    lines = [
        f"fev-bench dry-run: {FEV_REPO}@{FEV_COMMIT} / "
        f"{FEV_DATASETS_REPO}@{FEV_DATASETS_REVISION[:12]}",
        f"{'task_id':36s} {'source':16s} {'ser':>3s} {'tgt':>7s} "
        f"{'H':>4s} {'W':>2s} {'S':>4s} {'bytes':>10s}",
    ]
    for t in tasks:
        sel = len(select_targets(t, max_targets))
        lines.append(
            f"{t.task_id:36s} {t.source:16s} {t.n_series:3d} "
            f"{sel:3d}/{len(t.targets):<3d} {t.horizon:4d} "
            f"{t.num_windows:2d} {t.seasonality:4d} {t.size_bytes:10,}"
        )
    lines.append(
        f"Unique dataset configs: {n_cfg} | Total: "
        f"{_common.format_bytes(n_bytes)}"
    )
    lines.append(
        f"Selected targets: {n_tgt_total} | Total model fits: {n_fits:,} | "
        f"Max raw float64 table: {_max_table_mib(tasks, arms, n_train):.1f} MiB"
    )
    lines.append(
        f"Sources ({len(sources)}): {', '.join(sources)}. "
        "Licence note: other (research only; refer to each upstream source "
        "URL in lazy._fev_bench / list_datasets())."
    )
    lines.append(
        "Suggested first GPU run: python benchmarks/fev_bench.py "
        "--out ett1w.csv --datasets ETT_1W"
    )
    return "\n".join(lines)


_entity_test_origins = _forecasting._entity_test_origins  # noqa: SLF001
_check_split_causality = _forecasting._check_split_causality  # noqa: SLF001


def load_fev_task(
    task: TaskSpec, data_home: str | None = None
) -> list[EntitySeries]:
    """Loads one ``fev-bench`` task parquet via :mod:`lazy._forecasting`."""
    return _forecasting.load_entities(task, datasets.data_home(data_home))


def build_task_table(
    task: TaskSpec,
    entities: Sequence[EntitySeries],
    *,
    context_length: int | None = 512,
    n_train: int | None = None,
    n_test: int | None = None,
) -> TaskTable:
    """Builds a strictly causal split with benchmark scales."""
    split = _forecasting.build_split(
        task,
        entities,
        context_length=context_length,
        n_train=n_train,
        n_test=n_test,
    )
    return _attach_scales(task, split)


class _MatrixEncoder(_base.BaseEncoder):
    """Wraps precomputed task embeddings for single-pass PCA reduction."""

    modality = "time"

    def __init__(
        self,
        splits: Mapping[str, np.ndarray],
        batch_size: int = 64,
        cache: bool = False,
    ) -> None:
        self.splits = splits
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        return int(next(iter(self.splits.values())).shape[1])

    def _encode(self, items: list[Any]) -> np.ndarray:
        del items
        raise NotImplementedError

    def transform(self, X: Any) -> np.ndarray:
        """Returns precomputed rows directly so Tabularizer handles NaNs."""
        items = list(X)
        split_key = items[0][0]
        idx = np.fromiter(
            (pos for _, pos in items), dtype=np.intp, count=len(items)
        )
        return self.splits[split_key][idx]


def _make_encoder(arm: str) -> Any:
    """Instantiates an uncached encoder for ``arm``."""
    if arm in CLASSICAL_ARMS:
        return encoders.get_encoder(CLASSICAL_ARMS[arm], cache=False)
    net = arm.partition(":")[2]
    return lazy_time.Pretrained(model=net, cache=False)


def _encode_and_reduce(
    arm: str,
    X_tr_s: pd.Series,
    X_te_s: pd.Series,
    seeds: Sequence[int],
    n_columns: int | None,
) -> tuple[dict[int, tuple[pd.DataFrame, pd.DataFrame]], dict[str, Any]]:
    """Encodes a task once with ``cache=False`` and reduces per seed."""
    lazy.clear_model_cache()
    with _common.peak_memory() as enc_peaks:
        enc = _make_encoder(arm)
        t0 = time.perf_counter()
        Z_tr = np.asarray(enc.fit_transform(X_tr_s), dtype=np.float64)
        Z_te = np.asarray(enc.transform(X_te_s), dtype=np.float64)
        enc_s = time.perf_counter() - t0
        del enc
    lazy.clear_model_cache()
    reduced: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for sd in seeds:
        if n_columns is None or Z_tr.shape[1] <= n_columns:
            cols = [f"series__e{i}" for i in range(Z_tr.shape[1])]
            reduced[sd] = (
                pd.DataFrame(Z_tr, columns=cols),
                pd.DataFrame(Z_te, columns=cols),
            )
        else:
            tab = lazy.Tabularizer(
                {"series": _MatrixEncoder({"tr": Z_tr, "te": Z_te})},
                n_columns=n_columns,
                reducer="pca",
                random_state=sd,
            )
            tr_f = pd.DataFrame(
                {"series": [("tr", i) for i in range(len(Z_tr))]}
            )
            te_f = pd.DataFrame(
                {"series": [("te", i) for i in range(len(Z_te))]}
            )
            reduced[sd] = (
                tab.fit_transform(tr_f).reset_index(drop=True),
                tab.transform(te_f).reset_index(drop=True),
            )
    del Z_tr, Z_te
    return reduced, {
        "encode_seconds": enc_s,
        "encode_peak_rss_mib": enc_peaks["peak_rss_mib"],
        "encode_peak_gpu_mib": enc_peaks["peak_gpu_mib"],
    }


def _target_features(
    table: TaskTable, target: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds tabular features including target last value and seasonal lag."""
    tr = table.X_train.drop(columns=["series"]).reset_index(drop=True).copy()
    te = table.X_test.drop(columns=["series"]).reset_index(drop=True).copy()
    tr["target_last_value"] = table.target_last_train[target]
    te["target_last_value"] = table.target_last_test[target]
    if np.isfinite(table.target_lag_train[target]).any():
        tr["target_seasonal_lag"] = table.target_lag_train[target]
        te["target_seasonal_lag"] = table.target_lag_test[target]
    return tr, te


def _emit(
    out: pathlib.Path,
    done: set[tuple[Any, ...]],
    key: tuple[Any, ...] | None,
    base: Mapping[str, Any],
    **fields: Any,
) -> None:
    """Appends one schema-aligned row via ``_common.append`` (prints once)."""
    row: dict[str, Any] = {c: None for c in COLUMNS}
    row.update(base)
    row.update(fields)
    _common.append({c: row.get(c) for c in COLUMNS}, out)
    if key is not None:
        done.add(key)


def _load_completed(
    out: pathlib.Path, *, retry_errors: bool
) -> tuple[set[tuple[Any, ...]], int]:
    """Loads completed keys and counts prior error rows."""
    if not out.exists():
        return set(), 0
    done: set[tuple[Any, ...]] = set()
    n_err = 0
    for rec in pd.read_csv(out).to_dict(orient="records"):
        st = str(rec.get("status", ""))
        key = (
            str(rec.get("dataset", "")),
            str(rec.get("target", "")),
            str(rec.get("arm", "")),
            "" if pd.isna(rec.get("backend")) else str(rec.get("backend")),
            "" if pd.isna(rec.get("version")) else str(rec.get("version")),
            "{}" if pd.isna(rec.get("params")) else str(rec.get("params")),
            int(rec.get("seed", 0)),
        )
        if st == "error":
            n_err += 1
            if not retry_errors:
                done.add(key)
        elif st in ("ok", "excluded"):
            done.add(key)
    return done, n_err


def _synthetic_tasks() -> list[
    tuple[TaskSpec, pathlib.Path, tempfile.TemporaryDirectory[str]]
]:
    """Creates parquet-backed synthetic task with gap, constant, empty ch."""
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    tmp = tempfile.TemporaryDirectory()
    rng = np.random.default_rng(7)
    n0, n1 = 36, 28
    ts0 = [
        pd.Timestamp("2024-01-01") + pd.Timedelta(hours=i) for i in range(n0)
    ]
    ts1 = [
        pd.Timestamp("2024-01-01") + pd.Timedelta(hours=i) for i in range(n1)
    ]
    y0 = np.cumsum(rng.normal(size=n0)).tolist()
    y0[5] = None
    y1 = np.cumsum(rng.normal(size=n1)).tolist()
    pfile = pathlib.Path(tmp.name) / "synth.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["s0", "s1"],
                "timestamp": [ts0, ts1],
                "y_sig": [y0, y1],
                "y_const": [[3.0] * n0, [3.0] * n1],
                "y_empty": [[None] * n0, [None] * n1],
                "k0": [
                    np.sin(np.arange(n0)).tolist(),
                    np.sin(np.arange(n1)).tolist(),
                ],
                "site": [0.0, 1.0],
            }
        ),
        pfile,
    )
    with pfile.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    spec = TaskSpec(
        name="synth_parquet",
        task_id="synth_parquet",
        suite="fev_bench",
        source="synth",
        repo_id=FEV_DATASETS_REPO,
        revision=FEV_DATASETS_REVISION,
        parquet_path="synth.parquet",
        sha256=digest,
        size_bytes=pfile.stat().st_size,
        n_series=2,
        targets=("y_sig", "y_const", "y_empty"),
        known_dynamic_columns=("k0",),
        past_dynamic_columns=(),
        static_columns=("site",),
        horizon=2,
        num_windows=2,
        seasonality=4,
        source_url="synthetic://local",
    )
    return [(spec, pfile, tmp)]


def _run_task_arm(
    task: TaskSpec,
    table: TaskTable,
    targets: Sequence[str],
    arm: str,
    model_specs: Sequence[str],
    params: Mapping[str, Mapping[str, Any]],
    args: argparse.Namespace,
    run_id: str,
    out: pathlib.Path,
    done: set[tuple[Any, ...]],
) -> None:
    """Encodes ``arm`` once per task, then fits all targets and seeds."""
    ctx = args.context_length or (32 if args.synthetic else 512)
    if arm == "seasonal_naive":
        for tgt in targets:
            if tgt in table.excluded_targets:
                continue
            key = (task.task_id, tgt, arm, "analytical", "", "{}", 0)
            if key in done:
                continue
            sc, meth = table.scales[tgt]
            y_te = table.y_test[tgt]
            lag = table.target_lag_test[tgt]
            last = table.target_last_test[tgt]
            yhat = np.where(np.isfinite(lag), lag, last)
            fin = np.isfinite(y_te) & np.isfinite(yhat)
            crps = (
                float(np.mean(np.abs(y_te[fin] - yhat[fin])))
                if fin.any()
                else float("nan")
            )
            rmse = (
                float(np.sqrt(np.mean((y_te[fin] - yhat[fin]) ** 2)))
                if fin.any()
                else float("nan")
            )
            _emit(
                out,
                done,
                key,
                {
                    "dataset": task.task_id,
                    "source": task.source,
                    "target": tgt,
                    "arm": arm,
                    "backend": "analytical",
                    "version": "",
                    "params": "{}",
                    "seed": 0,
                    "context_length": ctx,
                    "n_columns": args.n_columns,
                    "n_train": len(table.X_train),
                    "n_test": len(table.X_test),
                    "scale": sc,
                    "scale_method": meth,
                    "status": "ok",
                    "crps": crps,
                    "scaled_crps": crps / sc,
                    "rmse": rmse,
                    "encode_seconds": 0.0,
                    "fit_seconds": 0.0,
                    "score_seconds": 0.0,
                    "n_features": 0,
                    "run": run_id,
                },
            )
        return

    needed = False
    for spec in model_specs:
        bk, ver, pj = _common.model_identity(spec, params)
        for sd in args.seeds:
            for tgt in targets:
                if (
                    tgt not in table.excluded_targets
                    and (task.task_id, tgt, arm, bk, ver, pj, sd) not in done
                ):
                    needed = True
    if not needed:
        return

    enc_info: dict[str, Any] = {"encode_seconds": 0.0}
    reduced: dict[int, tuple[pd.DataFrame, pd.DataFrame]] | None = None
    enc_err: str | None = None
    if arm != "tabular":
        try:
            reduced, enc_info = _encode_and_reduce(
                arm,
                table.X_train["series"],
                table.X_test["series"],
                args.seeds,
                args.n_columns,
            )
        except Exception as err:  # noqa: BLE001 - record arm failure.
            traceback.print_exc()
            enc_err = _common.message(err)
    for spec in model_specs:
        bk, ver, pj = _common.model_identity(spec, params)
        for sd in args.seeds:
            for tgt in targets:
                if tgt in table.excluded_targets:
                    continue
                key = (task.task_id, tgt, arm, bk, ver, pj, sd)
                if key in done:
                    continue
                sc, meth = table.scales[tgt]
                base = {
                    "dataset": task.task_id,
                    "source": task.source,
                    "target": tgt,
                    "arm": arm,
                    "backend": bk,
                    "version": ver,
                    "params": pj,
                    "seed": sd,
                    "context_length": ctx,
                    "n_columns": args.n_columns,
                    "n_train": len(table.X_train),
                    "n_test": len(table.X_test),
                    "scale": sc,
                    "scale_method": meth,
                    "run": run_id,
                    **enc_info,
                }
                if enc_err is not None:
                    _emit(out, done, key, base, status="error", error=enc_err)
                    continue
                y_tr, y_te = table.y_train[tgt], table.y_test[tgt]
                fin_tr = np.isfinite(y_tr)
                X_tr_t, X_te_t = _target_features(table, tgt)
                if reduced is not None:
                    r_tr, r_te = reduced[sd]
                    X_tr_f = pd.concat([X_tr_t, r_tr], axis=1).iloc[fin_tr]
                    X_te_f = pd.concat([X_te_t, r_te], axis=1)
                else:
                    X_tr_f, X_te_f = X_tr_t.iloc[fin_tr], X_te_t
                y_tr_f = y_tr[fin_tr]
                fin_te = np.isfinite(y_te)
                if not fin_te.any():
                    _emit(
                        out,
                        done,
                        key,
                        base,
                        status="excluded",
                        error="no finite test targets",
                    )
                    continue
                with _common.peak_memory() as peaks:
                    try:
                        model = _common.make_model(
                            spec, params, sd, task="regression"
                        )
                        t0 = time.perf_counter()
                        model.fit(X_tr_f, y_tr_f)
                        t1 = time.perf_counter()
                        scores = _common.score(
                            model, X_te_f.iloc[fin_te], y_te[fin_te]
                        )
                        t2 = time.perf_counter()
                        n_feat = int(model.n_features_in_)
                        del model
                        extra: dict[str, Any] = {
                            "status": "ok",
                            **scores,
                            "scaled_crps": scores["crps"] / sc,
                            "fit_seconds": t1 - t0,
                            "score_seconds": t2 - t1,
                            "n_features": n_feat,
                        }
                    except Exception as err:  # noqa: BLE001 - record failure.
                        traceback.print_exc()
                        extra = {
                            "status": "error",
                            "error": _common.message(err),
                        }
                _emit(out, done, key, base, **extra, **peaks)
    lazy.clear_model_cache()


def _run_benchmark(
    args: argparse.Namespace, argv: Sequence[str] | None
) -> None:
    """Runs preflight, manifest checks, and task-by-arm benchmark loop."""
    out: pathlib.Path = args.out
    ctx = args.context_length or (32 if args.synthetic else 512)
    n_train = (
        args.n_train
        if args.n_train is not None
        else (24 if args.synthetic else 512)
    )
    backends = [s.partition(":")[0] for s in args.models]
    params = _common.collect_params(args.param, backends)
    tmps: list[tempfile.TemporaryDirectory[str]] = []
    if args.synthetic:
        syn = _synthetic_tasks()
        tasks = [s for s, _, _ in syn]
        pfiles = {s.task_id: pf for s, pf, _ in syn}
        tmps = [td for _, _, td in syn]
    else:
        tasks = [
            TASKS_BY_ID[t]
            for t in (args.datasets or [t.task_id for t in TASKS])
        ]
        pfiles = {}
        nets = [
            a.partition(":")[2]
            for a in args.arms
            if a.startswith("pretrained:")
        ]
        if nets:
            _common.check_time_networks(
                nets, check_weights=True, download_weights=args.download_weights
            )
        if any(a != "seasonal_naive" for a in args.arms):
            _common.check_backends(
                args.models,
                params,
                task="regression",
                check_weights=True,
                download_weights=args.download_weights,
            )
    n_tgts = sum(len(select_targets(t, args.max_targets)) for t in tasks)
    n_fit_arms = sum(1 for a in args.arms if a != "seasonal_naive")
    n_fits = n_tgts * n_fit_arms * len(args.seeds)
    max_mib = _max_table_mib(tasks, args.arms, n_train)
    print(
        f"Planned targets: {n_tgts} | fits: {n_fits:,} | "
        f"max raw float64 table: {max_mib:.1f} MiB",
        flush=True,
    )
    _common.check_header(out, COLUMNS)
    _common.set_gpu_memory_limit(args.gpu_memory_gb)
    setup = _common.setup(*backends, root=ROOT)
    commit = setup["commit"].removesuffix("-dirty")
    dirty = setup["commit"].endswith("-dirty")
    cmp_settings = {
        "synthetic": bool(args.synthetic),
        "context_length": ctx,
        "n_train": n_train,
        "n_test": args.n_test,
        "max_targets": args.max_targets,
        "n_columns": args.n_columns,
        "param": params,
        "gpu_memory_gb": args.gpu_memory_gb,
    }
    _common.check_manifest_compatible(
        out, commit=commit, dirty=dirty, settings=cmp_settings
    )
    retry = not args.no_retry_errors
    done, n_err = _load_completed(out, retry_errors=retry)
    print(
        f"Resume: {len(done)} completed, {n_err} error row(s) "
        f"({'retrying' if retry else 'skipping'})",
        flush=True,
    )
    start = _common.now()
    run_id = f"{start}-{uuid.uuid4().hex[:8]}"
    cmd = list([sys.argv[0], *(sys.argv[1:] if argv is None else argv)])
    for i, tok in enumerate(cmd):
        if tok == "--data-home" and i + 1 < len(cmd):
            cmd[i + 1] = "<redacted>"
        elif tok.startswith("--data-home="):
            cmd[i] = "--data-home=<redacted>"
    manifest: dict[str, Any] = {
        "run": run_id,
        "commit": commit,
        "dirty": dirty,
        "setup": setup,
        "command": cmd,
        "param": params,
        "data_home_set": args.data_home is not None,
        "comparison_settings": cmp_settings,
        "datasets": {},
        "started": start,
        "ended": None,
    }
    mpath = _common.manifest_path(out)
    _common.save_manifest(manifest, mpath)
    try:
        for task in tasks:
            try:
                if args.synthetic:
                    syn_home = pfiles[task.task_id].parent / "cache"
                    with mock.patch(
                        "huggingface_hub.hf_hub_download",
                        return_value=str(pfiles[task.task_id]),
                    ):
                        table = _attach_scales(
                            task,
                            _forecasting.load_split(
                                task,
                                syn_home,
                                context_length=ctx,
                                n_train=n_train,
                                n_test=args.n_test,
                            ),
                        )
                else:
                    table = _attach_scales(
                        task,
                        _forecasting.load_split(
                            task,
                            datasets.data_home(args.data_home),
                            context_length=ctx,
                            n_train=n_train,
                            n_test=args.n_test,
                        ),
                    )
            except Exception as err:  # noqa: BLE001 - record load error.
                traceback.print_exc()
                msg = _common.message(err)
                manifest["datasets"][task.task_id] = {
                    "source": task.source,
                    "load_error": msg,
                }
                _common.save_manifest(manifest, mpath)
                specs = (
                    args.models
                    if any(a != "seasonal_naive" for a in args.arms)
                    else [""]
                )
                for spec in specs:
                    bk, ver, pj = (
                        _common.model_identity(spec, params)
                        if spec
                        else ("", "", "{}")
                    )
                    _emit(
                        out,
                        done,
                        None,
                        {
                            "dataset": task.task_id,
                            "source": task.source,
                            "target": "",
                            "arm": "load_error",
                            "backend": bk,
                            "version": ver,
                            "params": pj,
                            "seed": 0,
                            "context_length": ctx,
                            "n_columns": args.n_columns,
                            "status": "error",
                            "run": run_id,
                            "error": msg,
                        },
                    )
                continue
            targets = select_targets(task, args.max_targets)
            manifest["datasets"][task.task_id] = {
                "source": task.source,
                "n_train": len(table.X_train),
                "n_test": len(table.X_test),
                "skipped_entities": list(table.skipped_entities),
                "no_train_entities": list(table.no_train_entities),
                "excluded_targets": dict(table.excluded_targets),
            }
            _common.save_manifest(manifest, mpath)
            for tgt in targets:
                if tgt in table.excluded_targets:
                    key = (task.task_id, tgt, "excluded", "", "", "{}", 0)
                    if key not in done:
                        _emit(
                            out,
                            done,
                            key,
                            {
                                "dataset": task.task_id,
                                "source": task.source,
                                "target": tgt,
                                "arm": "excluded",
                                "backend": "",
                                "version": "",
                                "params": "{}",
                                "seed": 0,
                                "context_length": ctx,
                                "n_columns": args.n_columns,
                                "n_train": len(table.X_train),
                                "n_test": len(table.X_test),
                                "scale": table.scales[tgt][0],
                                "scale_method": table.scales[tgt][1],
                                "status": "excluded",
                                "run": run_id,
                                "error": table.excluded_targets[tgt],
                            },
                        )
            for arm in args.arms:
                _run_task_arm(
                    task,
                    table,
                    targets,
                    arm,
                    args.models,
                    params,
                    args,
                    run_id,
                    out,
                    done,
                )
    finally:
        for td in tmps:
            td.cleanup()
    manifest["ended"] = _common.now()
    _common.save_manifest(manifest, mpath)


def _parser() -> argparse.ArgumentParser:
    """Builds the CLI parser."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=pathlib.Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summarize", type=pathlib.Path, default=None)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument(
        "--arms", nargs="+", choices=DEFAULT_ARMS, default=list(DEFAULT_ARMS)
    )
    p.add_argument("--models", nargs="+", default=["tabpfn"])
    p.add_argument(
        "--param", action="append", type=_common.parse_param, default=[]
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--max-targets", type=_common.parse_budget, default=5)
    p.add_argument("--context-length", type=_common.parse_budget, default=None)
    p.add_argument("--n-train", type=_common.parse_budget, default=None)
    p.add_argument("--n-test", type=_common.parse_budget, default=None)
    p.add_argument("--n-columns", type=_common.parse_budget, default=120)
    p.add_argument("--gpu-memory-gb", type=float, default=14.0)
    p.add_argument("--data-home", default=None)
    p.add_argument("--no-retry-errors", action="store_true")
    p.add_argument("--download-weights", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for dry-run, benchmark execution, or summarization."""
    args = _parser().parse_args(argv)
    if args.dry_run:
        tasks = [
            TASKS_BY_ID[t]
            for t in (args.datasets or [t.task_id for t in TASKS])
        ]
        print(
            format_dry_run(
                tasks,
                arms=args.arms,
                max_targets=args.max_targets,
                n_train=args.n_train,
                seeds=args.seeds,
            )
        )
        return
    if args.summarize is not None:
        summary = _fev_bench_summary.summarize_csv(args.summarize, SOURCE_MAP)
        print(_fev_bench_summary.format_summary(summary))
        return
    if args.out is None:
        raise SystemExit("--out is required unless --dry-run or --summarize")
    _run_benchmark(args, argv)


if __name__ == "__main__":
    main()
