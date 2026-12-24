# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
r"""Confirmatory replication study on GIFT-Eval and Chronos Benchmark II (#914).

Implements the merged #914 protocol across the 97 GIFT-Eval tasks and 27
Chronos Benchmark II tasks (pooled over clean canonical sources, ``short``
term only for the main verdict). Reuses :mod:`lazy._forecasting`,
:mod:`benchmarks.fev_bench`, and :mod:`benchmarks._common` directly so no
loader, scorer, or bootstrap helper is duplicated.

The open network arms are required CLI arguments (``--networks COMBO ALONE
[ALONE ...]``) with no default choice until #515 and #953 report. ``COMBO``
runs beside unreduced ``stats`` as ``stats+COMBO``; each remaining network
runs alone as ``pretrained:<net>``. ``COMBO`` may also appear in the ``ALONE``
list to compare ``stats+<net>`` directly against ``pretrained:<net>``.
``tirex`` is excluded.

Usage::

    python benchmarks/forecast_suites.py --dry-run
    python benchmarks/forecast_suites.py --smoke --out /tmp/smoke_914.csv
    python benchmarks/forecast_suites.py --summarize /tmp/smoke_914.csv
    python benchmarks/forecast_suites.py --out forecast_suites.csv \
        --networks <combo> <alone> [<alone> ...] --resume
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
import _forecast_suites_summary
import fev_bench
import numpy as np
import pandas as pd

import lazy
from lazy import _chronos_bench
from lazy import _forecasting
from lazy import _gift_eval
from lazy import datasets
from lazy import grid as grid_lib
from lazy import time as lazy_time
from lazy.encoders import _base

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXED_ARMS: tuple[str, ...] = (
    "seasonal_naive",
    "tabular",
    "stats",
    "stats+noise",
    "pretrained:chronos-t5-tiny",
    "classical_statistics_pca120",
)
NOISE_DIM = 32
NOISE_SEED_TAG = 914
FORBIDDEN_NETWORKS = frozenset({"tirex"})
KNOWN_NETWORKS: tuple[str, ...] = tuple(sorted(lazy_time.Pretrained.recipes))
COLUMNS = (
    "suite",
    "term",
    "domain",
    "dataset",
    "source",
    "canonical_source",
    "n_targets",
    "is_multivariate",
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


@dataclasses.dataclass(frozen=True)
class SuiteTask:
    """Forecasting task enriched with suite, term, domain, and source."""

    key: str
    suite: str
    term: str
    domain: str
    canonical_source: str
    task: fev_bench.TaskSpec

    @property
    def n_targets(self) -> int:
        """Number of target columns defined on this task."""
        return len(self.task.targets)

    @property
    def is_multivariate(self) -> bool:
        """Whether this task predicts more than one target column."""
        return len(self.task.targets) > 1


def build_catalog() -> tuple[SuiteTask, ...]:
    """Builds the 124-task catalog covering GIFT-Eval and Chronos II."""
    items: list[SuiteTask] = []
    for task in _gift_eval.TASKS:
        term = task.task_id.split("/")[-1]
        domain = _gift_eval.DOMAIN_MAP[task.task_id]
        items.append(
            SuiteTask(
                key=f"{task.suite}/{task.name}",
                suite=task.suite,
                term=term,
                domain=domain,
                canonical_source=_forecast_suites_summary.canonical_source(
                    task.source
                ),
                task=task,
            )
        )
    for task in _chronos_bench.TASKS:
        items.append(
            SuiteTask(
                key=f"{task.suite}/{task.name}",
                suite=task.suite,
                term="short",
                domain="chronos",
                canonical_source=_forecast_suites_summary.canonical_source(
                    task.source
                ),
                task=task,
            )
        )
    return tuple(items)


CATALOG: tuple[SuiteTask, ...] = build_catalog()
CATALOG_BY_KEY: dict[str, SuiteTask] = {st.key: st for st in CATALOG}


def validate_networks(
    networks: Sequence[str] | None, *, allow_missing: bool
) -> tuple[str, tuple[str, ...]] | None:
    """Validates ``COMBO ALONE [ALONE ...]`` network names (no ``tirex``)."""
    if networks is None:
        if allow_missing:
            return None
        raise SystemExit(
            "--networks COMBO ALONE [ALONE ...] requires at least 2 network "
            "names (no default choice)."
        )
    if len(networks) < 2:
        raise SystemExit(
            "--networks expects at least 2 names (COMBO ALONE [ALONE ...]), "
            f"got {list(networks)}"
        )
    for net in networks:
        if net in FORBIDDEN_NETWORKS:
            raise SystemExit(
                f"network {net!r} is excluded from the #914 protocol"
            )
        if net not in KNOWN_NETWORKS:
            raise SystemExit(
                f"unknown time network {net!r}; choose from {KNOWN_NETWORKS}"
            )
    combo_net = networks[0]
    alone_nets = tuple(networks[1:])
    if len(set(alone_nets)) != len(alone_nets):
        raise SystemExit(
            "--networks contains duplicate alone network(s): "
            f"{list(alone_nets)}"
        )
    for net in alone_nets:
        if f"pretrained:{net}" in FIXED_ARMS:
            raise SystemExit(
                f"alone network {net!r} is already included in fixed "
                f"baseline arms as 'pretrained:{net}'"
            )
    return combo_net, alone_nets


def resolve_arms(
    networks: tuple[str, tuple[str, ...]] | None, *, smoke: bool = False
) -> tuple[str, ...]:
    """Combines fixed baseline arms with ``stats+COMBO`` and alone arms."""
    if networks is None:
        if smoke:
            return (*FIXED_ARMS, "stats+smoke-combo", "pretrained:smoke-alone")
        return FIXED_ARMS
    combo_net, alone_nets = networks
    return (
        *FIXED_ARMS,
        f"stats+{combo_net}",
        *(f"pretrained:{net}" for net in alone_nets),
    )


def _filter_tasks(
    suites: Sequence[str],
    terms: Sequence[str],
    datasets_filter: Sequence[str] | None,
) -> list[SuiteTask]:
    """Filters ``CATALOG`` by suite, term, and optional dataset keys."""
    if datasets_filter is not None:
        chosen: list[SuiteTask] = []
        for raw in datasets_filter:
            if raw not in CATALOG_BY_KEY:
                raise SystemExit(f"unknown dataset key {raw!r}")
            st = CATALOG_BY_KEY[raw]
            if st.suite in suites and st.term in terms:
                chosen.append(st)
        return chosen
    suite_set = set(suites)
    term_set = set(terms)
    return [
        st for st in CATALOG if st.suite in suite_set and st.term in term_set
    ]


def _reduce_matrix_pca(
    Z_tr: np.ndarray[Any, Any],
    Z_te: np.ndarray[Any, Any],
    *,
    prefix: str,
    n_columns: int | None,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reduces a matrix to at most ``n_columns`` via PCA using ``fev_bench``."""
    if n_columns is None or Z_tr.shape[1] <= n_columns:
        cols = [f"{prefix}__e{i}" for i in range(Z_tr.shape[1])]
        return (
            pd.DataFrame(Z_tr, columns=cols),
            pd.DataFrame(Z_te, columns=cols),
        )
    tab = lazy.Tabularizer(
        {prefix: fev_bench._MatrixEncoder({"tr": Z_tr, "te": Z_te})},  # noqa: SLF001 - shared helper.
        n_columns=n_columns,
        reducer="pca",
        random_state=seed,
    )
    tr_f = pd.DataFrame({prefix: [("tr", i) for i in range(len(Z_tr))]})
    te_f = pd.DataFrame({prefix: [("te", i) for i in range(len(Z_te))]})
    return (
        tab.fit_transform(tr_f).reset_index(drop=True),
        tab.transform(te_f).reset_index(drop=True),
    )


def _encode_arm_features(
    arm: str,
    X_tr_s: pd.Series,
    X_te_s: pd.Series,
    seeds: Sequence[int],
    n_columns: int | None,
    *,
    make_stats: Any = None,
    make_pretrained: Any = None,
) -> tuple[dict[int, tuple[pd.DataFrame, pd.DataFrame]], dict[str, Any]]:
    """Encodes ``arm`` once with ``cache=False`` and prepares per-seed tables.

    ``stats`` and ``stats+noise`` never pass through PCA regardless of
    ``n_columns``. ``classical_statistics_pca120``, ``pretrained:<net>``, and
    only the network block of ``stats+<net>`` are PCA-reduced to ``n_columns``.
    """
    stats_factory = (
        make_stats
        if make_stats is not None
        else lambda: fev_bench._make_encoder("classical_statistics")  # noqa: SLF001 - shared encoder factory.
    )
    net_factory = (
        make_pretrained
        if make_pretrained is not None
        else lambda net: fev_bench._make_encoder(f"pretrained:{net}")  # noqa: SLF001 - shared encoder factory.
    )
    lazy.clear_model_cache()
    with _common.peak_memory() as enc_peaks:
        t0 = time.perf_counter()
        raw_stats_tr: np.ndarray[Any, Any] | None = None
        raw_stats_te: np.ndarray[Any, Any] | None = None
        net_tr: np.ndarray[Any, Any] | None = None
        net_te: np.ndarray[Any, Any] | None = None

        if arm in ("stats", "stats+noise", "classical_statistics_pca120"):
            enc = stats_factory()
            raw_stats_tr = np.asarray(enc.fit_transform(X_tr_s), dtype=float)
            raw_stats_te = np.asarray(enc.transform(X_te_s), dtype=float)
            del enc
        elif arm.startswith("pretrained:"):
            net = arm.partition(":")[2]
            enc = net_factory(net)
            net_tr = np.asarray(enc.fit_transform(X_tr_s), dtype=float)
            net_te = np.asarray(enc.transform(X_te_s), dtype=float)
            del enc
        elif arm.startswith("stats+"):
            net = arm.partition("+")[2]
            s_enc = stats_factory()
            raw_stats_tr = np.asarray(s_enc.fit_transform(X_tr_s), dtype=float)
            raw_stats_te = np.asarray(s_enc.transform(X_te_s), dtype=float)
            del s_enc
            n_enc = net_factory(net)
            net_tr = np.asarray(n_enc.fit_transform(X_tr_s), dtype=float)
            net_te = np.asarray(n_enc.transform(X_te_s), dtype=float)
            del n_enc
        else:
            raise ValueError(f"unsupported encoded arm {arm!r}")
        enc_s = time.perf_counter() - t0
    lazy.clear_model_cache()

    per_seed: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
    if raw_stats_tr is not None and raw_stats_te is not None:
        stat_cols = [f"stats__e{i}" for i in range(raw_stats_tr.shape[1])]
        stats_tr_df = pd.DataFrame(raw_stats_tr, columns=stat_cols)
        stats_te_df = pd.DataFrame(raw_stats_te, columns=stat_cols)
    else:
        stats_tr_df = None
        stats_te_df = None

    for sd in seeds:
        if arm == "stats":
            assert stats_tr_df is not None and stats_te_df is not None  # noqa: GS003
            per_seed[sd] = (stats_tr_df.copy(), stats_te_df.copy())
        elif arm == "stats+noise":
            assert stats_tr_df is not None and stats_te_df is not None  # noqa: GS003
            rng = np.random.default_rng([int(sd), NOISE_SEED_TAG])
            n_cols = [f"noise_{i}" for i in range(NOISE_DIM)]
            ntr = pd.DataFrame(
                rng.standard_normal((len(stats_tr_df), NOISE_DIM)),
                columns=n_cols,
            )
            nte = pd.DataFrame(
                rng.standard_normal((len(stats_te_df), NOISE_DIM)),
                columns=n_cols,
            )
            per_seed[sd] = (
                pd.concat([stats_tr_df, ntr], axis=1),
                pd.concat([stats_te_df, nte], axis=1),
            )
        elif arm == "classical_statistics_pca120":
            assert raw_stats_tr is not None and raw_stats_te is not None  # noqa: GS003
            per_seed[sd] = _reduce_matrix_pca(
                raw_stats_tr,
                raw_stats_te,
                prefix="stats",
                n_columns=n_columns,
                seed=sd,
            )
        elif arm.startswith("pretrained:"):
            assert net_tr is not None and net_te is not None  # noqa: GS003
            per_seed[sd] = _reduce_matrix_pca(
                net_tr,
                net_te,
                prefix="series",
                n_columns=n_columns,
                seed=sd,
            )
        elif arm.startswith("stats+"):
            assert stats_tr_df is not None and stats_te_df is not None  # noqa: GS003
            assert net_tr is not None and net_te is not None  # noqa: GS003
            r_tr, r_te = _reduce_matrix_pca(
                net_tr,
                net_te,
                prefix="series",
                n_columns=n_columns,
                seed=sd,
            )
            per_seed[sd] = (
                pd.concat([stats_tr_df, r_tr], axis=1),
                pd.concat([stats_te_df, r_te], axis=1),
            )

    return per_seed, {
        "encode_seconds": enc_s,
        "encode_peak_rss_mib": enc_peaks["peak_rss_mib"],
        "encode_peak_gpu_mib": enc_peaks["peak_gpu_mib"],
    }


def _unique_suite_files(tasks: Sequence[SuiteTask]) -> tuple[int, int]:
    """Returns deduplicated ``(n_files, total_bytes)`` for ``tasks``."""
    seen: dict[tuple[str, str], tuple[str, int]] = {}
    for st in tasks:
        for item in st.task.resolved_files:
            key = (st.task.repo_id, item.path)
            entry = (item.sha256, item.size_bytes)
            if key in seen and seen[key] != entry:
                raise ValueError(f"conflicting metadata for {key!r}")
            seen[key] = entry
    return len(seen), sum(size for _, size in seen.values())


def format_dry_run(
    tasks: Sequence[SuiteTask],
    *,
    arms: Sequence[str],
    max_targets: int | None,
    seeds: Sequence[int],
    models: Sequence[str],
) -> str:
    """Formats offline task counts, canonical sources, bytes, and fit plan."""
    n_cfg, n_bytes = _unique_suite_files(tasks)
    all_canon = sorted({st.canonical_source for st in tasks})
    non_fev = sorted(
        c
        for c in all_canon
        if c not in _forecast_suites_summary.FEV_OVERLAP_SOURCES
    )
    n_tgt_total = sum(
        len(fev_bench.select_targets(st.task, max_targets)) for st in tasks
    )
    n_model_arms = sum(1 for a in arms if a != "seasonal_naive")
    n_fits = n_tgt_total * n_model_arms * len(seeds) * len(models)
    lines = [
        "forecast_suites dry-run "
        f"({len(tasks)} tasks, {n_cfg} unique files, "
        f"{_common.format_bytes(n_bytes)})",
        f"Suites: {', '.join(sorted({st.suite for st in tasks}))} | "
        f"Terms: {', '.join(sorted({st.term for st in tasks}))}",
        f"Canonical sources: {len(all_canon)} total | "
        f"{len(non_fev)} excluding fev_bench overlaps",
        f"Selected targets: {n_tgt_total} | Models: {list(models)} | "
        f"Seeds: {list(seeds)} | Total model fits: {n_fits:,}",
        f"Arms ({len(arms)}): {', '.join(arms)}",
    ]
    for arm in arms:
        net = _forecast_suites_summary.arm_network(arm)
        if net is None:
            continue
        clean = sorted(
            {
                st.canonical_source
                for st in tasks
                if _forecast_suites_summary.task_overlap_status(
                    arm, st.suite, st.task.source, st.canonical_source
                )
                == "clean"
            }
        )
        lines.append(
            f"  {arm}: {len(clean)} verified clean canonical source(s)"
        )
    if "--networks" not in arms and not any(
        _forecast_suites_summary.arm_network(a) not in (None, "chronos-t5-tiny")
        for a in arms
    ):
        lines.append(
            "Open arms pending: pass --networks COMBO ALONE [ALONE ...] "
            "before executing a real run."
        )
    return "\n".join(lines)


class _SmokeTimeEncoder(_base.BaseEncoder):
    """Lightweight deterministic encoder used only by ``--smoke``."""

    modality = "time"

    def __init__(self, width: int = 8, tag: int = 0) -> None:
        self.width = width
        self.tag = tag
        self.batch_size = 64
        self.cache = False

    def _width(self) -> int:
        return self.width

    def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
        out = np.zeros((len(items), self.width), dtype=np.float64)
        for i, item in enumerate(items):
            arr = np.asarray(item, dtype=np.float64)
            finite = arr[np.isfinite(arr)]
            mean = float(np.mean(finite)) if finite.size else 0.0
            std = float(np.std(finite)) if finite.size else 1.0
            for j in range(self.width):
                out[i, j] = mean + 0.1 * std * ((j + self.tag) % 5 - 2)
        return out


class _SmokeRegressor:
    """Fast Gaussian stand-in regressor used only by ``--smoke``."""

    def __init__(self, seed: int = 0, scale_bias: float = 1.0) -> None:
        self.seed = seed
        self.scale_bias = scale_bias

    def fit(self, X: pd.DataFrame, y: np.ndarray[Any, Any]) -> _SmokeRegressor:
        self.n_features_in_ = X.shape[1]
        y_arr = np.asarray(y, dtype=np.float64)
        mu = float(np.mean(y_arr))
        sd = max(1e-3, float(np.std(y_arr)) * self.scale_bias)
        self.mu_ = mu
        self.sd_ = sd
        self.grid_ = grid_lib.Grid.linear(
            mu - 5.0 * sd, mu + 5.0 * sd, 64, normalization="trapezoid"
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray[Any, Any]:
        n = len(X)
        y = self.grid_.centers[None, :]
        feat_shift = (
            float(np.mean(np.nan_to_num(X.to_numpy(dtype=float))))
            if X.shape[1] > 0
            else 0.0
        )
        mu = self.mu_ + 0.01 * math.tanh(feat_shift)
        pdf = np.exp(-0.5 * ((y - mu) / self.sd_) ** 2)
        pdfs = np.repeat(pdf, n, axis=0)
        return self.grid_.normalize(pdfs)


def _smoke_tasks() -> list[
    tuple[SuiteTask, pathlib.Path, tempfile.TemporaryDirectory[str]]
]:
    """Creates synthetic Parquet tasks for ``gift_eval`` and ``chronos``."""
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    specs: list[
        tuple[SuiteTask, pathlib.Path, tempfile.TemporaryDirectory[str]]
    ] = []
    rng = np.random.default_rng(914)
    for idx, (suite, name, raw_src, domain) in enumerate(
        (
            ("gift_eval", "smoke_gift_a", "smoke_gift_a", "Energy"),
            ("chronos", "smoke_chronos_a", "smoke_chronos_a", "chronos"),
        )
    ):
        tmp = tempfile.TemporaryDirectory()
        ts = [
            pd.Timestamp("2024-01-01") + pd.Timedelta(hours=i)
            for i in range(40)
        ]
        y0 = (np.cumsum(rng.normal(size=40)) + 2.0 * idx).tolist()
        pfile = pathlib.Path(tmp.name) / f"{name}.parquet"
        pq.write_table(
            pa.table({"id": ["s0"], "timestamp": [ts], "target": [y0]}),
            pfile,
        )
        with pfile.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        ft = fev_bench.TaskSpec(
            name=name,
            task_id=f"{name}/H/short" if suite == "gift_eval" else name,
            suite=suite,
            source=raw_src,
            repo_id="synthetic/local",
            revision="0" * 40,
            parquet_path=pfile.name,
            sha256=digest,
            size_bytes=pfile.stat().st_size,
            n_series=1,
            targets=("target",),
            horizon=2,
            num_windows=2,
            seasonality=4,
            source_url="synthetic://local",
        )
        specs.append(
            (
                SuiteTask(
                    key=f"{suite}/{name}",
                    suite=suite,
                    term="short",
                    domain=domain,
                    canonical_source=raw_src,
                    task=ft,
                ),
                pfile,
                tmp,
            )
        )
    return specs


def _emit(
    out: pathlib.Path,
    done: set[tuple[Any, ...]],
    key: tuple[Any, ...] | None,
    base: Mapping[str, Any],
    **fields: Any,
) -> None:
    """Appends one schema-aligned row via ``_common.append``."""
    row: dict[str, Any] = {c: None for c in COLUMNS}
    row.update(base)
    row.update(fields)
    _common.append({c: row.get(c) for c in COLUMNS}, out)
    if key is not None:
        done.add(key)


def _load_completed(
    out: pathlib.Path, *, retry_errors: bool
) -> tuple[set[tuple[Any, ...]], int]:
    """Loads deduplicated completed keys using ``_common.keep_last_rows``."""
    if not out.exists():
        return set(), 0
    df = _common.keep_last_rows(
        pd.read_csv(out), _forecast_suites_summary.KEY_COLUMNS
    )
    done: set[tuple[Any, ...]] = set()
    n_err = 0
    for rec in df.to_dict(orient="records"):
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
        elif st in ("ok", "excluded", "oom"):
            done.add(key)
    return done, n_err


def _run_task_arm(
    st: SuiteTask,
    table: fev_bench.TaskTable,
    targets: Sequence[str],
    arm: str,
    model_specs: Sequence[str],
    params: Mapping[str, Mapping[str, Any]],
    args: argparse.Namespace,
    run_id: str,
    out: pathlib.Path,
    done: set[tuple[Any, ...]],
    *,
    ctx: int,
    make_stats: Any,
    make_pretrained: Any,
    make_model: Any,
) -> None:
    """Encodes ``arm`` once per task and fits all targets, models, seeds."""
    task = st.task
    meta = {
        "suite": st.suite,
        "term": st.term,
        "domain": st.domain,
        "dataset": st.key,
        "source": task.source,
        "canonical_source": st.canonical_source,
        "n_targets": st.n_targets,
        "is_multivariate": st.is_multivariate,
        "context_length": ctx,
        "n_columns": args.n_columns,
        "n_train": len(table.X_train),
        "n_test": len(table.X_test),
        "run": run_id,
    }
    if arm == "seasonal_naive":
        for tgt in targets:
            if tgt in table.excluded_targets:
                continue
            key = (st.key, tgt, arm, "analytical", "", "{}", 0)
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
                meta,
                target=tgt,
                arm=arm,
                backend="analytical",
                version="",
                params="{}",
                seed=0,
                scale=sc,
                scale_method=meth,
                status="ok",
                crps=crps,
                scaled_crps=crps / sc,
                rmse=rmse,
                encode_seconds=0.0,
                fit_seconds=0.0,
                score_seconds=0.0,
                n_features=0,
            )
        return

    needed = False
    for spec in model_specs:
        bk, ver, pj = _common.model_identity(spec, params)
        for sd in args.seeds:
            for tgt in targets:
                if (
                    tgt not in table.excluded_targets
                    and (st.key, tgt, arm, bk, ver, pj, sd) not in done
                ):
                    needed = True
    if not needed:
        return

    enc_info: dict[str, Any] = {"encode_seconds": 0.0}
    per_seed: dict[int, tuple[pd.DataFrame, pd.DataFrame]] | None = None
    enc_err: Exception | None = None
    if arm != "tabular":
        try:
            per_seed, enc_info = _encode_arm_features(
                arm,
                table.X_train["series"],
                table.X_test["series"],
                args.seeds,
                args.n_columns,
                make_stats=make_stats,
                make_pretrained=make_pretrained,
            )
        except Exception as err:  # noqa: BLE001 - record arm failure.
            traceback.print_exc()
            enc_err = err

    for spec in model_specs:
        bk, ver, pj = _common.model_identity(spec, params)
        for sd in args.seeds:
            for tgt in targets:
                if tgt in table.excluded_targets:
                    continue
                key = (st.key, tgt, arm, bk, ver, pj, sd)
                if key in done:
                    continue
                sc, meth = table.scales[tgt]
                base = {
                    **meta,
                    "target": tgt,
                    "arm": arm,
                    "backend": bk,
                    "version": ver,
                    "params": pj,
                    "seed": sd,
                    "scale": sc,
                    "scale_method": meth,
                    **enc_info,
                }
                if enc_err is not None:
                    status = "oom" if _common.is_oom_error(enc_err) else "error"
                    _emit(
                        out,
                        done,
                        key,
                        base,
                        status=status,
                        error=_common.message(enc_err),
                    )
                    continue
                y_tr, y_te = table.y_train[tgt], table.y_test[tgt]
                fin_tr = np.isfinite(y_tr)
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
                X_tr_t, X_te_t = fev_bench._target_features(table, tgt)  # noqa: SLF001 - shared helper.
                if per_seed is not None:
                    r_tr, r_te = per_seed[sd]
                    X_tr_f = pd.concat([X_tr_t, r_tr], axis=1).iloc[fin_tr]
                    X_te_f = pd.concat([X_te_t, r_te], axis=1)
                else:
                    X_tr_f, X_te_f = X_tr_t.iloc[fin_tr], X_te_t
                y_tr_f = y_tr[fin_tr]
                with _common.peak_memory() as peaks:
                    try:
                        model = make_model(spec, params, sd)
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
                            "status": (
                                "oom" if _common.is_oom_error(err) else "error"
                            ),
                            "error": _common.message(err),
                        }
                _emit(out, done, key, base, **extra, **peaks)
    lazy.clear_model_cache()


def _run_benchmark(
    args: argparse.Namespace, argv: Sequence[str] | None
) -> None:
    """Runs preflight, manifest checks, and the single-GPU task-by-arm loop."""
    out: pathlib.Path = args.out
    if out.exists() and not args.resume:
        raise SystemExit(
            f"{out} already exists; pass --resume to continue or pick a "
            "new --out path."
        )
    networks = validate_networks(args.networks, allow_missing=bool(args.smoke))
    arms = resolve_arms(networks, smoke=bool(args.smoke))
    ctx = args.context_length or (24 if args.smoke else 512)
    n_train = (
        args.n_train
        if args.n_train is not None
        else (24 if args.smoke else 512)
    )
    n_test = (
        args.n_test if args.n_test is not None else (16 if args.smoke else 512)
    )
    backends = [s.partition(":")[0] for s in args.models]
    params = _common.collect_params(args.param, backends)

    tmps: list[tempfile.TemporaryDirectory[str]] = []
    pfiles: dict[str, pathlib.Path] = {}
    if args.smoke:
        syn = _smoke_tasks()
        tasks = [st for st, _, _ in syn]
        pfiles = {st.key: pf for st, pf, _ in syn}
        tmps = [td for _, _, td in syn]
        make_stats: Any = lambda: _SmokeTimeEncoder(width=13, tag=0)  # noqa: E731
        make_pretrained: Any = lambda net: _SmokeTimeEncoder(  # noqa: E731
            width=12, tag=len(net)
        )

        def _make_smoke_model(
            spec: str, _params: Mapping[str, Any], sd: int
        ) -> _SmokeRegressor:
            del _params
            bias = 1.0 if spec.startswith("tabpfn") else 1.05
            return _SmokeRegressor(seed=sd, scale_bias=bias)

        make_model: Any = _make_smoke_model
    else:
        tasks = _filter_tasks(args.suites, args.terms, args.datasets)
        make_stats = None
        make_pretrained = None
        make_model = lambda spec, p, sd: _common.make_model(  # noqa: E731
            spec, p, sd, task="regression"
        )
        nets = sorted(
            {
                net
                for arm in arms
                if (net := _forecast_suites_summary.arm_network(arm))
                is not None
            }
        )
        if nets:
            _common.check_time_networks(
                nets,
                check_weights=True,
                download_weights=args.download_weights,
            )
        _common.check_backends(
            args.models,
            params,
            task="regression",
            check_weights=True,
            download_weights=args.download_weights,
        )

    _common.check_header(out, COLUMNS)
    _common.set_gpu_memory_limit(args.gpu_memory_gb)
    setup = _common.setup(*([] if args.smoke else backends), root=ROOT)
    commit = setup["commit"].removesuffix("-dirty")
    dirty = setup["commit"].endswith("-dirty")
    cmp_settings = {
        "smoke": bool(args.smoke),
        "suites": list(args.suites),
        "terms": list(args.terms),
        "arms": list(arms),
        "models": list(args.models),
        "seeds": list(args.seeds),
        "context_length": ctx,
        "n_train": n_train,
        "n_test": n_test,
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
    cmd = [sys.argv[0], *(sys.argv[1:] if argv is None else argv)]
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
        "comparison_settings": cmp_settings,
        "datasets": {},
        "started": start,
        "ended": None,
    }
    mpath = _common.manifest_path(out)
    _common.save_manifest(manifest, mpath)
    try:
        for st in tasks:
            task = st.task
            try:
                if args.smoke:
                    syn_home = pfiles[st.key].parent / "cache"
                    with mock.patch(
                        "huggingface_hub.hf_hub_download",
                        return_value=str(pfiles[st.key]),
                    ):
                        split = _forecasting.load_split(
                            task,
                            syn_home,
                            context_length=ctx,
                            n_train=n_train,
                            n_test=n_test,
                        )
                else:
                    split = _forecasting.load_split(
                        task,
                        datasets.data_home(args.data_home),
                        context_length=ctx,
                        n_train=n_train,
                        n_test=n_test,
                    )
                table = fev_bench._attach_scales(task, split)  # noqa: SLF001 - shared scale rule.
            except Exception as err:  # noqa: BLE001 - record load error.
                traceback.print_exc()
                msg = _common.message(err)
                manifest["datasets"][st.key] = {
                    "canonical_source": st.canonical_source,
                    "load_error": msg,
                }
                _common.save_manifest(manifest, mpath)
                for spec in args.models:
                    bk, ver, pj = _common.model_identity(spec, params)
                    _emit(
                        out,
                        done,
                        None,
                        {
                            "suite": st.suite,
                            "term": st.term,
                            "domain": st.domain,
                            "dataset": st.key,
                            "source": task.source,
                            "canonical_source": st.canonical_source,
                            "n_targets": st.n_targets,
                            "is_multivariate": st.is_multivariate,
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

            targets = fev_bench.select_targets(task, args.max_targets)
            manifest["datasets"][st.key] = {
                "canonical_source": st.canonical_source,
                "n_train": len(table.X_train),
                "n_test": len(table.X_test),
                "excluded_targets": dict(table.excluded_targets),
            }
            _common.save_manifest(manifest, mpath)
            for tgt in targets:
                if tgt in table.excluded_targets:
                    key = (st.key, tgt, "excluded", "", "", "{}", 0)
                    if key not in done:
                        _emit(
                            out,
                            done,
                            key,
                            {
                                "suite": st.suite,
                                "term": st.term,
                                "domain": st.domain,
                                "dataset": st.key,
                                "source": task.source,
                                "canonical_source": st.canonical_source,
                                "n_targets": st.n_targets,
                                "is_multivariate": st.is_multivariate,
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
            for arm in arms:
                _run_task_arm(
                    st,
                    table,
                    targets,
                    arm,
                    args.models,
                    params,
                    args,
                    run_id,
                    out,
                    done,
                    ctx=ctx,
                    make_stats=make_stats,
                    make_pretrained=make_pretrained,
                    make_model=make_model,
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
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--summarize", type=pathlib.Path, default=None)
    p.add_argument(
        "--networks",
        nargs="+",
        metavar="NET",
        default=None,
        help=(
            "Open network arms: COMBO ALONE [ALONE ...] (first runs as "
            "stats+COMBO, remaining run alone as pretrained:<net>; at "
            "least 2 names, no default choice; excludes 'tirex')."
        ),
    )
    p.add_argument(
        "--suites",
        nargs="+",
        choices=("gift_eval", "chronos"),
        default=["gift_eval", "chronos"],
    )
    p.add_argument(
        "--terms",
        nargs="+",
        choices=("short", "medium", "long"),
        default=["short"],
    )
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=["tabpfn", "tabicl"])
    p.add_argument(
        "--param", action="append", type=_common.parse_param, default=[]
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--max-targets", type=_common.parse_budget, default=3)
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
    """Entry point for dry-run, smoke, benchmark run, or summarization."""
    args = _parser().parse_args(argv)
    if args.dry_run:
        networks = validate_networks(args.networks, allow_missing=True)
        arms = resolve_arms(networks, smoke=False)
        tasks = _filter_tasks(args.suites, args.terms, args.datasets)
        print(
            format_dry_run(
                tasks,
                arms=arms,
                max_targets=args.max_targets,
                seeds=args.seeds,
                models=args.models,
            )
        )
        return
    if args.summarize is not None:
        summary = _forecast_suites_summary.summarize_csv(args.summarize)
        print(_forecast_suites_summary.format_summary(summary))
        return
    if args.out is None:
        raise SystemExit("--out is required unless --dry-run or --summarize")
    _run_benchmark(args, argv)


if __name__ == "__main__":
    main()
