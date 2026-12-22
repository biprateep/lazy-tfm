# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""PYRREGULAR ``Resample`` and irregular time-series encoders benchmark.

Pre-committed comparison rule (written before any benchmark result exists):

* **Primary score:** full multi-class Brier score
  (:func:`lazy.metrics.brier_score`, lower is better, matching
  ``LazyClassifier.score`` and ``_common.score_classes``), scaled per dataset
  via the Brier Skill Score

      BSS_d(a) = 1 - Brier_d(a) / Brier_d(no_series)

  and paired difference

      dBSS_d = BSS_d(linear) - BSS_d(bin)

  per dataset and pretrained network, so datasets with 2 to 26 classes and
  varying class imbalances are never averaged raw on incomparable scales.
  Positive ``dBSS_d`` means ``Resample(method="linear")`` achieved a lower
  (better) Brier score than ``Resample(method="bin")``. Datasets whose
  ``no_series`` baseline Brier score is missing or non-positive are excluded
  from BSS/dBSS with a reported count.
* **Secondary scores:** ``brier``, ``log_loss``, ``accuracy``,
  ``balanced_accuracy``, ``ece``, ``n_classes``, ``fit_seconds``,
  ``score_seconds``, ``peak_rss_mib``, ``peak_gpu_mib``, and
  ``peak_gpu_reserved_mib``.
* **Unit of comparison:** dataset (``N = 34`` PYRREGULAR datasets, or the
  subset selected via ``--datasets``). Equal weight ``1 / N`` per dataset:
  seeds are averaged within each ``(dataset, arm, backend)`` first, and paired
  comparisons average across common ``(network, backend)`` pairs within each
  dataset before averaging across datasets.
* **Uncertainty:** 10,000-resample paired bootstrap 95% percentile confidence
  interval over datasets (``--summarize <csv>``, deterministic RNG seed ``0``).
  Reports a per-arm summary, paired ``linear`` minus ``bin`` pooled across
  pinned pretrained networks and per network, and an explicit recommendation
  for the default ``Resample(method=...)``.
* **Default-change criterion:** ``Resample(method="bin")`` is the provisional
  default. Switch the default from ``"bin"`` to ``"linear"`` ONLY if
  ``"linear"`` satisfies all four criteria across the pinned pretrained
  networks:

  1. positive mean per-dataset ``dBSS`` with a 95% paired bootstrap CI strictly
     above ``0``;
  2. wins (``dBSS_d > 0``) on strictly more than ``50%`` of paired datasets;
  3. pooled paired fit+score runtime ratio strictly below ``2.0x`` that of
     ``"bin"``; and
  4. pooled paired peak allocated GPU memory ratio strictly below ``1.5x`` that
     of ``"bin"`` (must be measured on GPU; unmeasured ``NaN`` does not pass).

  Otherwise keep ``"bin"`` and report network-specific notes.

Arms (evaluated on identical rows, official train/test splits, and seeds):

* ``no_series``: constant zero feature column passed directly to the same
  classifier backend, measuring the class-prior baseline without the series.
* ``classical_statistics``: :class:`lazy.time.Statistics`.
* ``classical_power_spectrum``: :class:`lazy.time.PowerSpectrum`.
* ``classical_cross_channel``: :class:`lazy.time.CrossChannel`. If an encoder
  raises on any dataset (for example on a single-channel series or edge case),
  the error is recorded in the CSV row and the run continues.
* ``resample_<method>:<network>``: ``[lazy.time.Resample(method=method),
  lazy.time.Pretrained(model=network)]`` via :class:`lazy.Tabularizer` for each
  ``method`` in ``("bin", "linear")`` and each pinned recipe in
  ``sorted(lazy.time.Pretrained.recipes)``.

Data loading, download notes, and licence caveats:

* Real runs load ``pyrregular/<name>`` via
  :func:`lazy.datasets.load_dataset` with ``split=True`` (official train/test
  split from PYRREGULAR's ``split`` coordinate), honoring ``HF_HUB_OFFLINE``.
  Optional ``--n-train`` and ``--n-test`` caps draw stratified subsets via
  ``_common.draw_classes`` with a fixed split seed (``42`` for train, ``43``
  for test) so every arm and seed sees the exact same rows.
* ``pamap2`` (~0.89 GB) and ``insect_wingbeat`` (~0.39 GB) are the largest
  downloads of the 1.600 GB (1.490 GiB) suite.
* ``taxi`` builds 121,312 DataFrames (~18 s CPU load).
* ``geolife_supervised`` is under the Microsoft Research License Agreement
  (non-commercial research only).
* ``unknown`` licence entries are not permission to use or redistribute data.

Usage examples::

    python benchmarks/pyrregular.py --dry-run
    python benchmarks/pyrregular.py --synthetic --out /tmp/pyrregular_syn.csv
    python benchmarks/pyrregular.py --out pyrregular.csv --datasets abf garment
    python benchmarks/pyrregular.py --summarize pyrregular.csv
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import contextlib
import csv
import datetime
import hashlib
import importlib
import json
import os
import pathlib
import sys
import tempfile
import time
import traceback
from typing import Any
import uuid
import warnings

import _common
import numpy as np
import pandas as pd
import torch

import lazy
from lazy import _pyrregular
from lazy import datasets
from lazy import time as lazy_time

ROOT = pathlib.Path(__file__).resolve().parent.parent
"""Checkout root whose commit is recorded in run manifests."""

DATASETS: tuple[str, ...] = tuple(sorted(_pyrregular.DATASETS))
"""All 34 PYRREGULAR dataset keys in sorted order."""

DOWNLOAD_SIZES_BYTES: dict[str, int] = {
    "abf": 2266597,
    "all_gesture_wiimote_x": 308562,
    "all_gesture_wiimote_y": 297980,
    "all_gesture_wiimote_z": 306946,
    "animals": 144073,
    "asphalt_obstacles_coordinates": 5989421,
    "asphalt_pavement_type_coordinates": 21066710,
    "asphalt_regularity_coordinates": 14783827,
    "character_trajectories": 8267325,
    "dodger_loop_day": 157780,
    "dodger_loop_game": 157719,
    "dodger_loop_weekend": 157670,
    "garment": 40618,
    "geolife_supervised": 92618387,
    "gesture_mid_air_d1": 395084,
    "gesture_mid_air_d2": 316486,
    "gesture_mid_air_d3": 404902,
    "gesture_pebble_z1": 305273,
    "gesture_pebble_z2": 307375,
    "insect_wingbeat": 387017571,
    "japanese_vowels": 959462,
    "ldfpa": 4277366,
    "melbourne_pedestrian": 352308,
    "mimic3": 264871,
    "pamap2": 889201664,
    "physionet2012": 10894302,
    "physionet2019": 31620387,
    "pickup_gesture_wiimote_z": 57980,
    "plaid": 2748297,
    "seabirds": 8542499,
    "shake_gesture_wiimote_z": 71971,
    "spoken_arabic_digits": 24812033,
    "taxi": 87734232,
    "vehicles": 2751833,
}
"""Exact ``.h5`` byte sizes at ``lazy._pyrregular.REVISION`` (data-v1)."""

if set(DOWNLOAD_SIZES_BYTES) != set(_pyrregular.DATASETS):
    missing = sorted(set(_pyrregular.DATASETS) - set(DOWNLOAD_SIZES_BYTES))
    extra = sorted(set(DOWNLOAD_SIZES_BYTES) - set(_pyrregular.DATASETS))
    raise ValueError(
        f"DOWNLOAD_SIZES_BYTES mismatch: missing={missing}, extra={extra}"
    )

METHODS: tuple[str, ...] = ("bin", "linear")
"""Resampling methods compared by this benchmark."""

PRETRAINED_NETWORKS: tuple[str, ...] = tuple(
    sorted(lazy_time.Pretrained.recipes)
)
"""All pinned pretrained time-series encoder recipes."""

CLASSICAL_ARMS: tuple[str, ...] = (
    "classical_statistics",
    "classical_power_spectrum",
    "classical_cross_channel",
)
"""Arm names for the three classical irregular time-series encoders."""

DEFAULT_ARMS: tuple[str, ...] = ("no_series", "classical", "resample")
"""Default arm groups expanded to all 24 arms."""

SPLIT_SEED = 42
"""Fixed seed for optional stratified ``--n-train`` / ``--n-test`` caps."""

SPLIT_DESCRIPTION = (
    "Official PYRREGULAR train/test split via load_dataset('pyrregular/<name>',"
    " split=True). Optional --n-train and --n-test caps use"
    " _common.draw_classes with fixed seeds 42 (train) and 43 (test) so every"
    " arm and seed sees the exact same rows."
)
"""Description of the evaluation split recorded in run manifests."""

BOOTSTRAP_RESAMPLES = 10_000
"""Number of paired bootstrap resamples over datasets."""

BOOTSTRAP_SEED = 0
"""Deterministic RNG seed for bootstrap confidence intervals."""

SYNTHETIC_DATASETS: tuple[str, ...] = ("synthetic_multich", "synthetic_unich")
"""Synthetic dataset names run under ``--synthetic``."""

KEY_COLUMNS: tuple[str, ...] = ("dataset", "arm", "backend", "seed")
"""Resume key identifying one completed benchmark row."""

COLUMNS: tuple[str, ...] = (
    "dataset",
    "arm",
    "arm_group",
    "method",
    "network",
    "backend",
    "version",
    "params",
    "n_columns",
    "seed",
    "n_train",
    "n_test",
    "n_channels",
    "brier",
    "log_loss",
    "accuracy",
    "balanced_accuracy",
    "ece",
    "n_classes",
    "fit_seconds",
    "score_seconds",
    "n_features",
    "peak_rss_mib",
    "peak_gpu_mib",
    "peak_gpu_reserved_mib",
    "run",
    "error",
)
"""Columns written to ``--out`` CSV files, in order."""


def _now() -> str:
    """Returns the current UTC timestamp in ISO 8601 format to the second."""
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def _message(error: Exception) -> str:
    """Formats an exception as a single short line for the CSV."""
    return f"{type(error).__name__}: {error}"[:300]


def _digest(rows: np.ndarray[Any, Any]) -> str:
    """Computes the SHA-256 hex digest of integer row positions."""
    return hashlib.sha256(
        np.asarray(rows, dtype=np.int64).tobytes()
    ).hexdigest()


def _format_size(size_bytes: int) -> str:
    """Formats a byte count in decimal kB or MB for table display."""
    if size_bytes >= 1_000_000:
        return f"{size_bytes / 1e6:7.2f} MB"
    return f"{size_bytes / 1e3:7.1f} kB"


def _budget(text: str) -> int | None:
    """Parses ``--n-columns`` as ``none`` or a positive integer."""
    if text == "none":
        return None
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is neither a positive integer nor none"
        ) from None
    if value <= 0:
        raise argparse.ArgumentTypeError(
            f"--n-columns must be positive or none, got {value}"
        )
    return value


def _param(text: str) -> tuple[str, str, Any]:
    """Parses a ``--param backend.name=value`` flag."""
    key, equals, value = text.partition("=")
    backend, dot, name = key.partition(".")
    if not (equals and dot and backend and name):
        raise argparse.ArgumentTypeError(f"{text!r} is not backend.name=value")
    if name == "random_state":
        raise argparse.ArgumentTypeError("--seeds sets random_state")
    try:
        return backend, name, json.loads(value)
    except json.JSONDecodeError:
        return backend, name, value


def _valid_arm_token(token: str) -> bool:
    """Returns whether ``token`` is a valid arm name or arm group shortcut."""
    if token in {"no_series", "classical", "resample", *CLASSICAL_ARMS}:
        return True
    if token in {f"resample_{method}" for method in METHODS}:
        return True
    prefix, sep, network = token.partition(":")
    return (
        bool(sep)
        and prefix in {f"resample_{method}" for method in METHODS}
        and network in PRETRAINED_NETWORKS
    )


def _expand_arms(
    tokens: Sequence[str],
    methods: Sequence[str],
    networks: Sequence[str],
) -> list[dict[str, str]]:
    """Expands arm group shortcuts and exact arm names without duplicates.

    Args:
        tokens: Values passed via ``--arms``.
        methods: Resampling methods from ``--methods``.
        networks: Pretrained network names from ``--networks``.

    Returns:
        Ordered list of dicts with keys ``arm``, ``arm_group``, ``method``,
        and ``network``.

    Raises:
        ValueError: If any token is unknown.
    """
    seen: set[str] = set()
    specs: list[dict[str, str]] = []

    def _add(arm: str, group: str, method: str = "", network: str = "") -> None:
        if arm not in seen:
            seen.add(arm)
            specs.append(
                {
                    "arm": arm,
                    "arm_group": group,
                    "method": method,
                    "network": network,
                }
            )

    for token in tokens:
        if not _valid_arm_token(token):
            raise ValueError(f"unknown arm {token!r}")
        if token == "no_series":
            _add("no_series", "no_series")
        elif token == "classical":
            for arm in CLASSICAL_ARMS:
                _add(arm, "classical")
        elif token in CLASSICAL_ARMS:
            _add(token, "classical")
        elif token == "resample":
            for method in methods:
                for net in networks:
                    _add(f"resample_{method}:{net}", "resample", method, net)
        elif token in {f"resample_{method}" for method in METHODS}:
            method = token.removeprefix("resample_")
            for net in networks:
                _add(f"resample_{method}:{net}", "resample", method, net)
        else:
            prefix, _, net = token.partition(":")
            method = prefix.removeprefix("resample_")
            _add(token, "resample", method, net)
    return specs


def _save_manifest(manifest: dict[str, Any], path: pathlib.Path) -> None:
    """Atomically writes this run's entry into ``path``, preserving others."""
    runs: list[dict[str, Any]] = []
    if path.exists():
        try:
            runs = json.loads(path.read_text(encoding="utf-8"))["runs"]
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise ValueError(
                f"{path} is not a manifest of this benchmark ({error!r}):"
                " move it away, or write the results to another --out"
            ) from error
    runs = [run for run in runs if run["run"] != manifest["run"]]
    text = json.dumps({"runs": [*runs, manifest]}, indent=1, default=str)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _completed_keys(
    out: pathlib.Path, *, retry_errors: bool
) -> set[tuple[str, str, str, int]]:
    """Reads resume keys already written to ``out``.

    Args:
        out: Results CSV path (need not exist).
        retry_errors: When ``True``, rows with a non-empty ``error`` field are
            excluded so they are retried.

    Returns:
        Set of ``(dataset, arm, backend, seed)`` keys to skip.
    """
    if not out.exists():
        return set()
    _common.check_header(out, COLUMNS)
    keys: set[tuple[str, str, str, int]] = set()
    with out.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if retry_errors and (row.get("error") or "").strip():
                continue
            try:
                seed = int(row["seed"])
            except (KeyError, TypeError, ValueError):
                continue
            keys.add((row["dataset"], row["arm"], row["backend"], seed))
    return keys


def _write_row(row: dict[str, Any], out: pathlib.Path) -> None:
    """Prints a compact status line and appends ``row`` to ``out``."""
    err = row.get("error")
    fit_s = row.get("fit_seconds")
    score_s = row.get("score_seconds")
    elapsed = (
        f"{float(fit_s) + float(score_s):.2f}s"
        if fit_s is not None and score_s is not None
        else "n/a"
    )
    rss = row.get("peak_rss_mib")
    gpu = row.get("peak_gpu_mib")
    rss_txt = (
        f"{float(rss):.1f}" if rss is not None and np.isfinite(rss) else "nan"
    )
    gpu_txt = (
        f"{float(gpu):.1f}" if gpu is not None and np.isfinite(gpu) else "nan"
    )
    prefix = (
        f"[{row['dataset']} | {row['arm']} | {row['backend']}"
        f" | seed={row['seed']}]"
    )
    if err:
        print(
            f"{prefix} ERROR ({elapsed}, rss={rss_txt}MiB,"
            f" gpu={gpu_txt}MiB): {err}",
            flush=True,
        )
    else:
        brier = row.get("brier")
        brier_txt = f"{float(brier):.4f}" if brier is not None else "nan"
        print(
            f"{prefix} brier={brier_txt} time={elapsed}"
            f" rss={rss_txt}MiB gpu={gpu_txt}MiB",
            flush=True,
        )
    _common.check_header(out, COLUMNS)
    pd.DataFrame([{col: row.get(col) for col in COLUMNS}]).to_csv(
        out, mode="a", header=not out.exists(), index=False
    )


def _dry_run(selected: Sequence[str]) -> None:
    """Prints dataset metadata and exact download byte sizes without I/O."""
    unknown = [name for name in selected if name not in _pyrregular.DATASETS]
    if unknown:
        raise ValueError(
            f"unknown PYRREGULAR dataset(s): {unknown};"
            f" choose from {list(DATASETS)}"
        )
    name_w = max(len("name"), *(len(name) for name in selected))
    header = (
        f"{'name':<{name_w}}  {'rows':>7}  {'ch':>3}  {'cls':>3}"
        f"  {'size':>10}  licence"
    )
    print(header)
    print("-" * len(header))
    total_bytes = 0
    for name in selected:
        table = _pyrregular.DATASETS[name]
        size_bytes = DOWNLOAD_SIZES_BYTES[name]
        total_bytes += size_bytes
        print(
            f"{name:<{name_w}}  {table.n_rows:>7d}  {table.n_channels:>3d}"
            f"  {table.n_classes:>3d}  {_format_size(size_bytes):>10}"
            f"  {table.license}"
        )
    print("-" * len(header))
    print(
        f"Total ({len(selected)} datasets): {total_bytes:,} bytes"
        f" / {total_bytes / 1e9:.3f} GB / {total_bytes / 2**30:.3f} GiB"
    )
    print(f"Hub source: {_pyrregular.REPO_ID} @ {_pyrregular.REVISION}")
    print("Notes:")
    print(
        "  - Largest downloads: pamap2 (~0.89 GB) and"
        " insect_wingbeat (~0.39 GB)."
    )
    print("  - taxi builds 121,312 DataFrames (~18 s CPU load).")
    print("  - geolife_supervised is MSRLA non-commercial research only.")
    print(
        "  - 'unknown' licence entries are not permission to use or"
        " redistribute data."
    )


def _make_synthetic_dataset(
    name: str,
) -> tuple[
    pd.DataFrame,
    Any,
    pd.DataFrame,
    Any,
    dict[str, str],
    int,
]:
    """Builds one deterministic irregular long-format synthetic dataset.

    Generates uneven timestamps, variable lengths per series, occasional
    missing ``NaN`` values, and class-dependent oscillations for both
    multi-channel (``n_channels=3``) and single-channel (``n_channels=1``)
    cases.

    Args:
        name: Either ``"synthetic_multich"`` or ``"synthetic_unich"``.

    Returns:
        Tuple ``(X_train, y_train, X_test, y_test, modalities, n_channels)``.
        Each ``X`` has column ``"series"`` holding long-format DataFrames with
        columns ``("time", "channel", "value")``.

    Raises:
        ValueError: If ``name`` is not in :data:`SYNTHETIC_DATASETS`.
    """
    if name == "synthetic_multich":
        n_channels = 3
        seed = 101
    elif name == "synthetic_unich":
        n_channels = 1
        seed = 202
    else:
        raise ValueError(f"unknown synthetic dataset {name!r}")

    rng = np.random.default_rng(seed)
    n_train, n_test = 36, 18
    total = n_train + n_test
    channels = tuple(f"ch{idx}" for idx in range(n_channels))
    class_labels = ("c0", "c1", "c2")
    freqs = (0.4, 1.1, 2.0)
    codes = np.arange(total) % len(class_labels)
    rng.shuffle(codes)

    frames: list[pd.DataFrame] = []
    for code in codes:
        freq = freqs[int(code)]
        times_parts: list[np.ndarray[Any, Any]] = []
        ch_parts: list[np.ndarray[Any, Any]] = []
        vals_parts: list[np.ndarray[Any, Any]] = []
        for ch_idx in range(n_channels):
            n_obs = int(rng.integers(18, 30))
            gaps = rng.uniform(0.15, 0.75, size=n_obs)
            t = np.cumsum(gaps) - gaps[0]
            phase = 0.7 * ch_idx * (1 + int(code))
            amp = 1.0 + 0.4 * int(code)
            values = (
                amp * np.sin(2.0 * np.pi * freq * t / 4.0 + phase)
                + 0.15 * int(code)
                + 0.1 * rng.normal(size=n_obs)
            )
            # Inject 1 missing observation per channel without emptying it.
            miss_idx = int(rng.integers(1, n_obs - 1))
            values[miss_idx] = np.nan
            times_parts.append(t)
            ch_parts.append(np.full(n_obs, ch_idx, dtype=np.intp))
            vals_parts.append(values)
        times_all = np.concatenate(times_parts)
        ch_all = np.concatenate(ch_parts)
        vals_all = np.concatenate(vals_parts)
        order = np.lexsort((ch_all, times_all))
        frames.append(
            pd.DataFrame(
                {
                    "time": times_all[order],
                    "channel": pd.Categorical.from_codes(
                        ch_all[order], categories=pd.Index(channels)
                    ),
                    "value": vals_all[order],
                }
            )
        )

    labels = pd.Categorical(
        [class_labels[int(code)] for code in codes],
        categories=list(class_labels),
        ordered=False,
    )
    X_all = pd.DataFrame(
        {_pyrregular.SERIES_COLUMN: pd.Series(frames, dtype=object)}
    )
    modalities = {_pyrregular.SERIES_COLUMN: "time"}
    return (
        X_all.iloc[:n_train].reset_index(drop=True),
        labels[:n_train],
        X_all.iloc[n_train:].reset_index(drop=True),
        labels[n_train:],
        modalities,
        n_channels,
    )


def _load_dataset(
    name: str, data_home: str | None, *, synthetic: bool
) -> tuple[
    pd.DataFrame,
    Any,
    pd.DataFrame,
    Any,
    dict[str, str],
    int,
]:
    """Loads a real PYRREGULAR dataset split or generates a synthetic one."""
    if synthetic:
        return _make_synthetic_dataset(name)
    train_ds, test_ds = datasets.load_dataset(
        f"{_pyrregular.PREFIX}{name}",
        split=True,
        data_home=data_home,
    )
    n_channels = _pyrregular.DATASETS[name].n_channels
    return (
        train_ds.X,
        train_ds.y,
        test_ds.X,
        test_ds.y,
        dict(train_ds.modalities),
        n_channels,
    )


def _cap_split(
    X_train: pd.DataFrame,
    y_train: Any,
    X_test: pd.DataFrame,
    y_test: Any,
    n_train: int | None,
    n_test: int | None,
) -> tuple[
    pd.DataFrame,
    Any,
    pd.DataFrame,
    Any,
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
]:
    """Applies deterministic stratified row caps via ``_common.draw_classes``.

    Returns the capped train/test splits and the selected integer positions.
    """
    train_pos = _common.draw_classes(
        np.arange(len(y_train)), np.asarray(y_train), n_train, SPLIT_SEED
    )
    test_pos = _common.draw_classes(
        np.arange(len(y_test)), np.asarray(y_test), n_test, SPLIT_SEED + 1
    )
    return (
        X_train.iloc[train_pos],
        y_train[train_pos],
        X_test.iloc[test_pos],
        y_test[test_pos],
        train_pos,
        test_pos,
    )


def _build_classifier(
    model_spec: str,
    seed: int,
    params: dict[str, dict[str, Any]],
    *,
    standin_cls: type[Any] | None = None,
) -> Any:
    """Constructs an unfitted classifier for ``backend`` or ``backend:ver``."""
    backend, _, version = model_spec.partition(":")
    kw: dict[str, Any] = {"random_state": seed, **params.get(backend, {})}
    if version:
        kw["version"] = version
    if backend == "standin":
        if standin_cls is None:
            raise ValueError(
                "backend 'standin' is only available under --synthetic"
            )
        defaults: dict[str, Any] = {
            "task": "classification",
            "n_estimators": 2,
            "device": "cpu",
            "progress": False,
        }
        return standin_cls(**(defaults | kw))
    return lazy.LazyClassifier(backend, **kw)


def _build_arm_pipeline(
    arm_spec: dict[str, str],
    classifier: Any,
    *,
    n_columns: int | None,
    seed: int,
) -> Any:
    """Wraps ``classifier`` with the encoder pipeline of ``arm_spec``."""
    arm = arm_spec["arm"]
    if arm == "no_series":
        return classifier
    col = _pyrregular.SERIES_COLUMN
    step: Any
    if arm == "classical_statistics":
        step = lazy_time.Statistics()
    elif arm == "classical_power_spectrum":
        step = lazy_time.PowerSpectrum()
    elif arm == "classical_cross_channel":
        step = lazy_time.CrossChannel()
    elif arm_spec["arm_group"] == "resample":
        step = [
            lazy_time.Resample(method=arm_spec["method"]),
            lazy_time.Pretrained(model=arm_spec["network"]),
        ]
    else:
        raise ValueError(f"unsupported arm {arm!r}")
    tabularizer = lazy.Tabularizer(
        {col: step},
        n_columns=n_columns,
        random_state=seed,
    )
    return lazy.make_pipeline(tabularizer, classifier)


def _run_one_arm(
    arm_spec: dict[str, str],
    model_spec: str,
    train: tuple[pd.DataFrame, Any],
    test: tuple[pd.DataFrame, Any],
    args: argparse.Namespace,
    seed: int,
    params: dict[str, dict[str, Any]],
    *,
    standin_cls: type[Any] | None = None,
) -> dict[str, Any]:
    """Fits and scores one ``(dataset, arm, backend, seed)`` row."""
    found: dict[str, Any] = {}
    X_train, y_train = train
    X_test, y_test = test
    try:
        classifier = _build_classifier(
            model_spec, seed, params, standin_cls=standin_cls
        )
        found["version"] = classifier.get_params().get("version")
        model = _build_arm_pipeline(
            arm_spec,
            classifier,
            n_columns=args.n_columns,
            seed=seed,
        )
        if arm_spec["arm"] == "no_series":
            X_fit = pd.DataFrame(
                {"constant": np.zeros(len(X_train), dtype=np.float64)},
                index=X_train.index,
            )
            X_eval = pd.DataFrame(
                {"constant": np.zeros(len(X_test), dtype=np.float64)},
                index=X_test.index,
            )
        else:
            X_fit, X_eval = X_train, X_test
        start = time.perf_counter()
        model.fit(X_fit, y_train)
        fitted = time.perf_counter()
        scores = _common.score_classes(model, X_eval, y_test)
        scored = time.perf_counter()
        estimator = getattr(model, "_final_estimator", model)
        found |= scores
        found["fit_seconds"] = fitted - start
        found["score_seconds"] = scored - fitted
        found["n_features"] = int(estimator.n_features_in_)
    except Exception as error:  # noqa: BLE001 - a benchmark records a failure and goes on.
        traceback.print_exc()
        found["error"] = _message(error)
    return found


@contextlib.contextmanager
def _synthetic_env() -> Any:
    """Installs offline encoder fakes and ``HistogramStandIn`` for CPU runs."""
    import pytest  # noqa: PLC0415 - only needed for --synthetic.

    tests_lazy = str(ROOT / "tests" / "lazy")
    added = tests_lazy not in sys.path
    if added:
        sys.path.insert(0, tests_lazy)
    mp = pytest.MonkeyPatch()
    try:
        fake_encoders = importlib.import_module("fakes.encoders")
        standins = importlib.import_module("standins")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = pathlib.Path(tmp_dir)
            mp.setenv("LAZY_DATA_HOME", str(tmp_path / "data"))
            mp.setattr(torch.cuda, "is_available", lambda: False)
            fake_encoders.install(mp, tmp_path / "weights")
            yield standins.HistogramStandIn
    finally:
        mp.undo()
        if added and tests_lazy in sys.path:
            sys.path.remove(tests_lazy)


def _bootstrap_ci(
    values: np.ndarray[Any, Any],
    *,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Computes a paired percentile bootstrap 95% CI for the sample mean.

    Args:
        values: One-dimensional array of per-dataset values, shape (n,).
        n_boot: Number of bootstrap resamples.
        seed: Deterministic RNG seed.

    Returns:
        Tuple ``(ci_low, ci_high)``; ``(nan, nan)`` if ``values`` is empty.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return (float(low), float(high))


def _ratio_of_means(
    numer: np.ndarray[Any, Any], denom: np.ndarray[Any, Any]
) -> float:
    """Returns ``mean(numer) / mean(denom)`` on jointly finite pairs."""
    a = np.asarray(numer, dtype=np.float64)
    b = np.asarray(denom, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    if not bool(valid.any()):
        return float("nan")
    mean_denom = float(np.mean(b[valid]))
    if mean_denom <= 0.0:
        return float("nan")
    return float(np.mean(a[valid]) / mean_denom)


def _ci_tag(low: float, high: float) -> str:
    """Classifies a bootstrap CI relative to zero."""
    if not (np.isfinite(low) and np.isfinite(high)):
        return "undefined"
    if low > 0.0:
        return "linear>bin"
    if high < 0.0:
        return "bin>linear"
    return "tie/inconclusive"


def _evaluate_recommendation(
    pooled: dict[str, Any],
) -> tuple[str, dict[str, bool]]:
    """Applies the pre-committed default-change criterion to pooled stats."""
    ci_low = pooled["dbss_ci_low"]
    win_frac = pooled["win_frac"]
    rt_ratio = pooled["runtime_ratio"]
    gpu_ratio = pooled["gpu_ratio"]
    checks = {
        "dbss_ci_gt_0": bool(np.isfinite(ci_low) and ci_low > 0.0),
        "win_frac_gt_0.5": bool(np.isfinite(win_frac) and win_frac > 0.5),
        "runtime_ratio_lt_2.0": bool(np.isfinite(rt_ratio) and rt_ratio < 2.0),
        "gpu_ratio_lt_1.5": bool(np.isfinite(gpu_ratio) and gpu_ratio < 1.5),
    }
    recommendation = "linear" if all(checks.values()) else "bin"
    return recommendation, checks


def _build_paired_table(
    arm_means: pd.DataFrame,
) -> pd.DataFrame:
    """Builds paired ``(dataset, network, backend)`` bin-vs-linear records."""
    res = arm_means[
        (arm_means["arm_group"] == "resample")
        & arm_means["method"].isin(["bin", "linear"])
        & arm_means["network"].notna()
        & (arm_means["network"] != "")
        & np.isfinite(arm_means["bss"])
    ].copy()
    if res.empty:
        return pd.DataFrame()
    bin_df = res[res["method"] == "bin"].rename(
        columns={
            "bss": "bss_bin",
            "brier": "brier_bin",
            "runtime_seconds": "rt_bin",
            "peak_gpu_mib": "gpu_bin",
        }
    )
    lin_df = res[res["method"] == "linear"].rename(
        columns={
            "bss": "bss_linear",
            "brier": "brier_linear",
            "runtime_seconds": "rt_linear",
            "peak_gpu_mib": "gpu_linear",
        }
    )
    join_cols = ["dataset", "network", "backend"]
    paired = pd.merge(
        bin_df[[*join_cols, "bss_bin", "brier_bin", "rt_bin", "gpu_bin"]],
        lin_df[
            [
                *join_cols,
                "bss_linear",
                "brier_linear",
                "rt_linear",
                "gpu_linear",
            ]
        ],
        on=join_cols,
        how="inner",
    )
    if paired.empty:
        return paired
    paired["dbss"] = paired["bss_linear"] - paired["bss_bin"]
    return paired


def _paired_summary_stats(
    paired: pd.DataFrame, *, n_boot: int, seed: int
) -> dict[str, Any]:
    """Aggregates paired rows with equal weight ``1 / N`` per dataset."""
    if paired.empty:
        return {
            "n_datasets": 0,
            "mean_dbss": float("nan"),
            "dbss_ci_low": float("nan"),
            "dbss_ci_high": float("nan"),
            "win_frac": float("nan"),
            "n_wins": 0,
            "runtime_ratio": float("nan"),
            "gpu_ratio": float("nan"),
        }
    by_ds = paired.groupby("dataset", as_index=True).agg(
        dbss=("dbss", "mean"),
        rt_bin=("rt_bin", "mean"),
        rt_linear=("rt_linear", "mean"),
        gpu_bin=("gpu_bin", "mean"),
        gpu_linear=("gpu_linear", "mean"),
    )
    dbss = by_ds["dbss"].to_numpy(dtype=np.float64)
    ci_low, ci_high = _bootstrap_ci(dbss, n_boot=n_boot, seed=seed)
    n_wins = int(np.sum(dbss > 0.0))
    n_datasets = int(dbss.size)
    return {
        "n_datasets": n_datasets,
        "mean_dbss": float(np.mean(dbss)),
        "dbss_ci_low": ci_low,
        "dbss_ci_high": ci_high,
        "win_frac": float(n_wins / n_datasets),
        "n_wins": n_wins,
        "runtime_ratio": _ratio_of_means(
            by_ds["rt_linear"].to_numpy(dtype=np.float64),
            by_ds["rt_bin"].to_numpy(dtype=np.float64),
        ),
        "gpu_ratio": _ratio_of_means(
            by_ds["gpu_linear"].to_numpy(dtype=np.float64),
            by_ds["gpu_bin"].to_numpy(dtype=np.float64),
        ),
    }


def summarize(
    path: pathlib.Path,
    *,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Summarizes benchmark CSV results using the pre-committed rule.

    Deduplicates repeated ``(dataset, arm, backend, seed)`` rows by keeping the
    latest row (so ``--retry-errors`` replacements supersede earlier failures).

    Args:
        path: Path to a results CSV produced by this script.
        n_boot: Number of paired bootstrap resamples over datasets.
        seed: Deterministic RNG seed for the bootstrap.

    Returns:
        Structured summary dict with keys ``arms``, ``per_network``,
        ``pooled``, ``recommendation``, ``checks``, and
        ``excluded_no_baseline``.

    Raises:
        ValueError: If required columns are missing from ``path``.
    """
    df = pd.read_csv(path)
    required = {
        "dataset",
        "arm",
        "arm_group",
        "method",
        "network",
        "backend",
        "seed",
        "brier",
        "fit_seconds",
        "score_seconds",
        "peak_gpu_mib",
        "error",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    if df.empty:
        print(f"No rows in {path}. Keeping provisional default 'bin'.")
        return {
            "arms": [],
            "per_network": {},
            "pooled": _paired_summary_stats(
                pd.DataFrame(), n_boot=n_boot, seed=seed
            ),
            "recommendation": "bin",
            "checks": {
                "dbss_ci_gt_0": False,
                "win_frac_gt_0.5": False,
                "runtime_ratio_lt_2.0": False,
                "gpu_ratio_lt_1.5": False,
            },
            "excluded_no_baseline": 0,
        }

    df = df.drop_duplicates(subset=list(KEY_COLUMNS), keep="last").copy()
    err_text = (
        df["error"].where(df["error"].notna(), "").astype(str).str.strip()
    )
    is_error = err_text != ""
    for col in (
        "brier",
        "log_loss",
        "accuracy",
        "balanced_accuracy",
        "ece",
        "fit_seconds",
        "score_seconds",
        "peak_rss_mib",
        "peak_gpu_mib",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    error_counts = df.loc[is_error].groupby("arm").size().to_dict()
    valid = df.loc[~is_error & np.isfinite(df["brier"])].copy()
    valid["runtime_seconds"] = valid["fit_seconds"] + valid["score_seconds"]

    # Average seeds within each (dataset, arm, backend) first.
    arm_means = valid.groupby(
        ["dataset", "arm", "arm_group", "method", "network", "backend"],
        dropna=False,
        as_index=False,
    ).agg(
        brier=("brier", "mean"),
        log_loss=("log_loss", "mean"),
        accuracy=("accuracy", "mean"),
        balanced_accuracy=("balanced_accuracy", "mean"),
        ece=("ece", "mean"),
        fit_seconds=("fit_seconds", "mean"),
        score_seconds=("score_seconds", "mean"),
        runtime_seconds=("runtime_seconds", "mean"),
        peak_rss_mib=("peak_rss_mib", "mean"),
        peak_gpu_mib=("peak_gpu_mib", "mean"),
    )

    baselines = (
        arm_means.loc[
            arm_means["arm"] == "no_series", ["dataset", "backend", "brier"]
        ]
        .rename(columns={"brier": "brier_no_series"})
        .copy()
    )
    arm_means = arm_means.merge(
        baselines, on=["dataset", "backend"], how="left"
    )
    has_base = np.isfinite(arm_means["brier_no_series"]) & (
        arm_means["brier_no_series"] > 0.0
    )
    excluded_no_baseline = int((~has_base).sum())
    arm_means["bss"] = np.where(
        has_base,
        1.0 - arm_means["brier"] / arm_means["brier_no_series"],
        np.nan,
    )

    # Per-arm summary with equal weight 1/N per dataset.
    arm_rows: list[dict[str, Any]] = []
    all_arms = sorted(
        {str(arm) for arm in arm_means["arm"]}
        | {str(arm) for arm in error_counts}
    )
    for arm in all_arms:
        sub = arm_means[arm_means["arm"] == arm]
        if sub.empty:
            arm_rows.append(
                {
                    "arm": arm,
                    "n_datasets": 0,
                    "mean_bss": float("nan"),
                    "bss_ci_low": float("nan"),
                    "bss_ci_high": float("nan"),
                    "mean_brier": float("nan"),
                    "mean_log_loss": float("nan"),
                    "mean_accuracy": float("nan"),
                    "mean_balanced_accuracy": float("nan"),
                    "mean_ece": float("nan"),
                    "mean_fit_seconds": float("nan"),
                    "mean_score_seconds": float("nan"),
                    "mean_peak_rss_mib": float("nan"),
                    "mean_peak_gpu_mib": float("nan"),
                    "n_errors": int(error_counts.get(arm, 0)),
                }
            )
            continue
        by_ds = sub.groupby("dataset", as_index=True).mean(numeric_only=True)
        bss_vals = by_ds["bss"].to_numpy(dtype=np.float64)
        ci_low, ci_high = _bootstrap_ci(bss_vals, n_boot=n_boot, seed=seed)
        arm_rows.append(
            {
                "arm": arm,
                "n_datasets": int(len(by_ds)),
                "mean_bss": (
                    float(np.nanmean(bss_vals))
                    if np.isfinite(bss_vals).any()
                    else float("nan")
                ),
                "bss_ci_low": ci_low,
                "bss_ci_high": ci_high,
                "mean_brier": float(by_ds["brier"].mean()),
                "mean_log_loss": float(by_ds["log_loss"].mean()),
                "mean_accuracy": float(by_ds["accuracy"].mean()),
                "mean_balanced_accuracy": float(
                    by_ds["balanced_accuracy"].mean()
                ),
                "mean_ece": float(by_ds["ece"].mean()),
                "mean_fit_seconds": float(by_ds["fit_seconds"].mean()),
                "mean_score_seconds": float(by_ds["score_seconds"].mean()),
                "mean_peak_rss_mib": float(by_ds["peak_rss_mib"].mean()),
                "mean_peak_gpu_mib": float(by_ds["peak_gpu_mib"].mean()),
                "n_errors": int(error_counts.get(arm, 0)),
            }
        )

    paired = _build_paired_table(arm_means)
    per_network: dict[str, dict[str, Any]] = {}
    if not paired.empty:
        for net in sorted(paired["network"].unique()):
            per_network[str(net)] = _paired_summary_stats(
                paired[paired["network"] == net], n_boot=n_boot, seed=seed
            )
    pooled = _paired_summary_stats(paired, n_boot=n_boot, seed=seed)
    recommendation, checks = _evaluate_recommendation(pooled)

    _print_summary(
        path=path,
        arm_rows=arm_rows,
        per_network=per_network,
        pooled=pooled,
        recommendation=recommendation,
        checks=checks,
        excluded_no_baseline=excluded_no_baseline,
        n_boot=n_boot,
    )
    return {
        "arms": arm_rows,
        "per_network": per_network,
        "pooled": pooled,
        "recommendation": recommendation,
        "checks": checks,
        "excluded_no_baseline": excluded_no_baseline,
    }


def _print_summary(
    *,
    path: pathlib.Path,
    arm_rows: Sequence[dict[str, Any]],
    per_network: dict[str, dict[str, Any]],
    pooled: dict[str, Any],
    recommendation: str,
    checks: dict[str, bool],
    excluded_no_baseline: int,
    n_boot: int,
) -> None:
    """Prints human-readable summary tables and the default recommendation."""
    print(f"Summary for {path} (bootstrap resamples={n_boot})")
    if excluded_no_baseline:
        print(
            f"Note: {excluded_no_baseline} (dataset, arm, backend) entries"
            " excluded from BSS/dBSS (missing or non-positive no_series Brier)."
        )
    print("\nPer-arm summary (equal weight per dataset):")
    print(
        f"{'arm':<32} {'N':>3} {'BSS':>8} {'95% CI':>18} {'brier':>7}"
        f" {'ll':>7} {'acc':>6} {'bacc':>6} {'ece':>6} {'fit_s':>6}"
        f" {'gpuMiB':>7} {'err':>4}"
    )
    for row in arm_rows:
        ci = f"[{row['bss_ci_low']:+.4f},{row['bss_ci_high']:+.4f}]"
        print(
            f"{row['arm']:<32} {row['n_datasets']:>3d}"
            f" {row['mean_bss']:>+8.4f} {ci:>18}"
            f" {row['mean_brier']:>7.4f} {row['mean_log_loss']:>7.4f}"
            f" {row['mean_accuracy']:>6.3f}"
            f" {row['mean_balanced_accuracy']:>6.3f}"
            f" {row['mean_ece']:>6.3f} {row['mean_fit_seconds']:>6.2f}"
            f" {row['mean_peak_gpu_mib']:>7.1f} {row['n_errors']:>4d}"
        )

    print("\nPaired Resample linear - bin (dBSS = BSS(linear) - BSS(bin)):")
    if not per_network:
        print("  No paired resample_bin / resample_linear rows available.")
    else:
        print(
            f"{'network':<22} {'N':>3} {'dBSS':>8} {'95% CI':>18}"
            f" {'wins':>8} {'rt_x':>6} {'gpu_x':>6}  note"
        )
        for net, stats in per_network.items():
            ci = f"[{stats['dbss_ci_low']:+.4f},{stats['dbss_ci_high']:+.4f}]"
            wins = f"{stats['n_wins']}/{stats['n_datasets']}"
            tag = _ci_tag(stats["dbss_ci_low"], stats["dbss_ci_high"])
            print(
                f"{net:<22} {stats['n_datasets']:>3d}"
                f" {stats['mean_dbss']:>+8.4f} {ci:>18} {wins:>8}"
                f" {stats['runtime_ratio']:>6.2f} {stats['gpu_ratio']:>6.2f}"
                f"  {tag}"
            )
        p_ci = f"[{pooled['dbss_ci_low']:+.4f},{pooled['dbss_ci_high']:+.4f}]"
        p_wins = f"{pooled['n_wins']}/{pooled['n_datasets']}"
        print(
            f"{'POOLED':<22} {pooled['n_datasets']:>3d}"
            f" {pooled['mean_dbss']:>+8.4f} {p_ci:>18} {p_wins:>8}"
            f" {pooled['runtime_ratio']:>6.2f} {pooled['gpu_ratio']:>6.2f}"
            f"  {_ci_tag(pooled['dbss_ci_low'], pooled['dbss_ci_high'])}"
        )

    print("\nDefault-change checks (switch bin -> linear only if ALL pass):")
    labels = {
        "dbss_ci_gt_0": "pooled dBSS 95% CI lower bound > 0",
        "win_frac_gt_0.5": "linear win fraction > 0.50",
        "runtime_ratio_lt_2.0": "pooled runtime ratio < 2.0x",
        "gpu_ratio_lt_1.5": "pooled peak GPU memory ratio < 1.5x (measured)",
    }
    for key, desc in labels.items():
        status = "PASS" if checks[key] else "FAIL"
        if key == "gpu_ratio_lt_1.5" and not np.isfinite(pooled["gpu_ratio"]):
            status = "NOT MEASURED (FAIL)"
        print(f"  [{status}] {desc}")
    print(f"\nRecommendation: keep/use Resample(method={recommendation!r})")


def _parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser."""
    first_line = (__doc__ or "").split("\n")[0]
    parser = argparse.ArgumentParser(description=first_line)
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="results CSV path (required unless --dry-run or --summarize)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print dataset metadata and download sizes without downloading",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="run all arms offline on CPU using synthetic data and test fakes",
    )
    parser.add_argument(
        "--summarize",
        type=pathlib.Path,
        default=None,
        help="summarize an existing results CSV and exit",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="subset of dataset names (defaults to all 34, or 2 synthetic)",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=list(DEFAULT_ARMS),
        help=(
            "arm names or group shortcuts: no_series, classical, resample,"
            " classical_statistics, classical_power_spectrum,"
            " classical_cross_channel, resample_bin, resample_linear,"
            " resample_bin:<net>, resample_linear:<net>"
        ),
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=list(METHODS),
        help="Resample methods to evaluate for resample arms",
    )
    parser.add_argument(
        "--networks",
        nargs="+",
        choices=PRETRAINED_NETWORKS,
        default=list(PRETRAINED_NETWORKS),
        help="pinned pretrained time-series networks for resample arms",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="classifier backend or backend:version (default tabpfn/standin)",
    )
    parser.add_argument(
        "--param",
        action="append",
        type=_param,
        default=[],
        help="backend.name=value parameter override; may repeat",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0],
        help="random seeds passed to the classifier and Tabularizer",
    )
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--n-test", type=int, default=None)
    parser.add_argument(
        "--n-columns",
        type=_budget,
        default=120,
        help="Tabularizer n_columns budget; 'none' keeps all columns",
    )
    parser.add_argument(
        "--gpu-memory-gb",
        type=float,
        default=14.0,
        help="maximum GPU memory torch may allocate, in GB (10^9 bytes)",
    )
    parser.add_argument("--data-home", default=None)
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="re-run (dataset, arm, backend, seed) keys that failed before",
    )
    return parser


def _parse_params(
    raw_params: Sequence[tuple[str, str, Any]], models: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Groups ``--param`` overrides by backend, warning on unused backends."""
    backends = [spec.partition(":")[0] for spec in models]
    grouped: dict[str, dict[str, Any]] = {}
    for backend, name, value in raw_params:
        if backend not in backends:
            warnings.warn(
                f"--param {backend}.{name} is ignored: --models does not run"
                f" {backend}",
                stacklevel=2,
            )
        grouped.setdefault(backend, {})[name] = value
    return grouped


def _run_benchmark(
    args: argparse.Namespace,
    selected: Sequence[str],
    arm_specs: Sequence[dict[str, str]],
    models: Sequence[str],
    params: dict[str, dict[str, Any]],
    *,
    standin_cls: type[Any] | None = None,
) -> None:
    """Executes the benchmark loop with resumable CSV and manifest output."""
    out: pathlib.Path = args.out
    _common.check_header(out, COLUMNS)
    done = _completed_keys(out, retry_errors=args.retry_errors)
    if not args.synthetic and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = min(1.0, args.gpu_memory_gb * 1e9 / total)
        torch.cuda.set_per_process_memory_fraction(fraction)

    real_backends = [
        spec.partition(":")[0]
        for spec in models
        if spec.partition(":")[0] != "standin"
    ]
    setup = _common.setup(*real_backends, root=ROOT)
    print(setup, flush=True)
    started = _now()
    run_id = f"{started}-{uuid.uuid4().hex[:8]}"
    manifest_path = out.with_name(out.name + ".manifest.json")
    manifest: dict[str, Any] = {
        "run": run_id,
        "commit": setup["commit"].removesuffix("-dirty"),
        "dirty": setup["commit"].endswith("-dirty"),
        "setup": setup,
        "synthetic": bool(args.synthetic),
        "split": SPLIT_DESCRIPTION,
        "split_seed": SPLIT_SEED,
        "settings": {
            "datasets": list(selected),
            "arms": [spec["arm"] for spec in arm_specs],
            "methods": list(args.methods),
            "networks": list(args.networks),
            "models": list(models),
            "seeds": list(args.seeds),
            "n_train": args.n_train,
            "n_test": args.n_test,
            "n_columns": args.n_columns,
            "gpu_memory_gb": args.gpu_memory_gb,
            "retry_errors": bool(args.retry_errors),
        },
        "datasets": {},
        "started": started,
        "ended": None,
    }
    _save_manifest(manifest, manifest_path)

    for name in selected:
        pending: list[tuple[str, dict[str, str], int]] = []
        for model_spec in models:
            backend = model_spec.partition(":")[0]
            for arm_spec in arm_specs:
                for seed in args.seeds:
                    key = (name, arm_spec["arm"], backend, seed)
                    if key not in done:
                        pending.append((model_spec, arm_spec, seed))
        if not pending:
            print(f"[{name}] all requested keys already recorded; skipping.")
            continue
        try:
            X_tr, y_tr, X_te, y_te, modalities, n_channels = _load_dataset(
                name, args.data_home, synthetic=args.synthetic
            )
            X_tr, y_tr, X_te, y_te, tr_pos, te_pos = _cap_split(
                X_tr, y_tr, X_te, y_te, args.n_train, args.n_test
            )
        except Exception as error:  # noqa: BLE001 - a benchmark records a failure and goes on.
            traceback.print_exc()
            err_msg = _message(error)
            for model_spec, arm_spec, seed in pending:
                backend, _, version = model_spec.partition(":")
                row = {
                    "dataset": name,
                    "arm": arm_spec["arm"],
                    "arm_group": arm_spec["arm_group"],
                    "method": arm_spec["method"],
                    "network": arm_spec["network"],
                    "backend": backend,
                    "version": version or None,
                    "params": json.dumps(
                        params.get(backend, {}), sort_keys=True
                    ),
                    "n_columns": args.n_columns,
                    "seed": seed,
                    "run": run_id,
                    "error": err_msg,
                }
                _write_row(row, out)
                done.add((name, arm_spec["arm"], backend, seed))
            continue

        manifest["datasets"][name] = {
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "n_channels": int(n_channels),
            "modalities": modalities,
            "train_sha256": _digest(tr_pos),
            "test_sha256": _digest(te_pos),
        }
        _save_manifest(manifest, manifest_path)

        prev_model: str | None = None
        for model_spec, arm_spec, seed in pending:
            if model_spec != prev_model:
                lazy.clear_model_cache()
                prev_model = model_spec
            backend, _, version = model_spec.partition(":")
            base_row: dict[str, Any] = {
                "dataset": name,
                "arm": arm_spec["arm"],
                "arm_group": arm_spec["arm_group"],
                "method": arm_spec["method"],
                "network": arm_spec["network"],
                "backend": backend,
                "version": version or None,
                "params": json.dumps(params.get(backend, {}), sort_keys=True),
                "n_columns": args.n_columns,
                "seed": seed,
                "n_train": int(len(y_tr)),
                "n_test": int(len(y_te)),
                "n_channels": int(n_channels),
                "run": run_id,
            }
            with _common.peak_memory() as peaks:
                result = _run_one_arm(
                    arm_spec,
                    model_spec,
                    (X_tr, y_tr),
                    (X_te, y_te),
                    args,
                    seed,
                    params,
                    standin_cls=standin_cls,
                )
            _write_row(base_row | result | peaks, out)
            done.add((name, arm_spec["arm"], backend, seed))

    manifest["ended"] = _now()
    _save_manifest(manifest, manifest_path)


def main(argv: Sequence[str] | None = None) -> None:
    """Runs dry-run reporting, summarization, or the PYRREGULAR benchmark.

    Args:
        argv: Command-line arguments without the program name, or ``None`` to
            read ``sys.argv[1:]``.
    """
    args = _parser().parse_args(argv)
    if args.summarize is not None:
        summarize(args.summarize)
        return
    if args.dry_run:
        selected = args.datasets if args.datasets is not None else DATASETS
        _dry_run(selected)
        return
    if args.out is None:
        raise SystemExit("--out is required unless --dry-run or --summarize")

    if args.datasets is not None:
        selected = tuple(args.datasets)
    elif args.synthetic:
        selected = SYNTHETIC_DATASETS
    else:
        selected = DATASETS

    valid_names = set(SYNTHETIC_DATASETS) if args.synthetic else set(DATASETS)
    unknown = [name for name in selected if name not in valid_names]
    if unknown:
        raise ValueError(
            f"unknown dataset(s) {unknown}; choose from {sorted(valid_names)}"
        )

    models = (
        args.models
        if args.models is not None
        else (["standin"] if args.synthetic else ["tabpfn"])
    )
    params = _parse_params(args.param, models)
    arm_specs = _expand_arms(args.arms, args.methods, args.networks)

    if args.synthetic:
        with _synthetic_env() as standin_cls:
            _run_benchmark(
                args,
                selected,
                arm_specs,
                models,
                params,
                standin_cls=standin_cls,
            )
    else:
        _run_benchmark(args, selected, arm_specs, models, params)


if __name__ == "__main__":
    main()
