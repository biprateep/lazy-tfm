# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""What the benchmarks of a backend share.

:func:`setup` records what a run ran on, as "Measurements" in CLAUDE.md
asks; :func:`sample`, :func:`draw`, :func:`draw_classes`, :func:`tabular`
and :func:`days` prepare the rows, :func:`score` scores a fitted model from
one prediction, :func:`score_classes` a fitted classifier,
:func:`peak_memory` measures the peak memory of a block, and :func:`append`
and :func:`check_header` add rows to a file of results only under its own
columns. The benchmarks import this module from their own folder::

    import _common

    print(_common.setup("tabpfn"))
"""

import argparse
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
import contextlib
import csv
import datetime
import gc
import hashlib
from importlib import metadata
import itertools
import json
import math
import os
import pathlib
import platform
import subprocess
from typing import Any, cast, Literal
import warnings

import numpy as np
import pandas as pd

import lazy
from lazy import metrics
from lazy.models import _members

_PACKAGES = (
    "lazy-tfm",
    "torch",
    "numpy",
    "pandas",
    "scikit-learn",
    "pyarrow",
    # The packages of the encoders extra, TiRex's and t0-gamma's.
    "transformers",
    "chronos-forecasting",
    "timm",
    "timesfm",
    "tirex-ts",
    "tfc-t0",
    # The packages of the limix extra, whose backend has no upstream
    # package of its own.
    "einops",
    "kditransform",
)
_THREADS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)


def setup(*backends: str, root: pathlib.Path | None = None) -> dict[str, str]:
    """The commit, machine, GPU, threads and versions of a run.

    Args:
        *backends: The registered backends the run fits, whose upstream
            packages' versions are recorded too.
        root: The checkout whose commit is recorded; ``None`` for the one
            the process runs in.

    Returns:
        Each fact as text, by name.
    """
    import torch  # noqa: PLC0415 - every backend's extra installs it.

    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40"],
        capture_output=True,
        text=True,
        check=False,
        cwd=root,
    ).stdout.strip()
    cuda = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name() if cuda else "none"
    gpu_memory = torch.cuda.get_device_properties(0).total_memory if cuda else 0
    distributions = metadata.packages_distributions()
    upstream = []
    for backend in backends:
        module = lazy.ESTIMATORS[backend].upstream_package
        upstream += distributions.get(module, [])
    try:
        ram = float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):  # Not on Windows.
        ram = float("nan")
    return {
        "commit": commit,
        "machine": _cpu(),
        "ram_gib": f"{ram / 2**30:.1f}",
        "gpu": gpu,
        "gpu_memory_gib": f"{gpu_memory / 2**30:.1f}",
        "cuda": str(torch.version.cuda),
        "cpus": str(os.cpu_count()),
        "torch_threads": str(torch.get_num_threads()),
        **{name: os.environ.get(name, "unset") for name in _THREADS},
        "python": platform.python_version(),
        **{name: _version(name) for name in (*_PACKAGES, *upstream)},
    }


def sample(
    X: pd.DataFrame, y: np.ndarray, n: int | None, seed: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """At most ``n`` rows, drawn with ``seed``, in their original order.

    Args:
        X: The features.
        y: The targets.
        n: The most rows to keep; ``None`` keeps them all.
        seed: The seed of the draw.

    Returns:
        The rows kept, and their targets as float64.
    """
    y = np.asarray(y, dtype=float)
    rows = draw(len(X), n, seed)
    return X.iloc[rows], y[rows]


def draw(n_rows: int, n: int | None, seed: int) -> np.ndarray:
    """The positions of at most ``n`` of ``n_rows`` rows, drawn with ``seed``.

    Args:
        n_rows: The number of rows.
        n: The most rows to keep; ``None`` keeps them all.
        seed: The seed of the draw.

    Returns:
        The positions kept, sorted, shape (min(n, n_rows),).
    """
    if n is None or n >= n_rows:
        return np.arange(n_rows)
    return np.sort(np.random.default_rng(seed).permutation(n_rows)[:n])


def draw_classes(
    rows: np.ndarray, labels: np.ndarray, n: int | None, seed: int
) -> np.ndarray:
    """At most ``n`` of ``rows``, stratified by class, drawn with ``seed``.

    Each class gets one row first, as long as ``n`` has room (the largest
    classes first, ties broken at random), and the rest go by each class's
    share of ``rows``, by largest remainder: lazy's stratified bags
    (:func:`lazy.models._members.stratum_counts`). The rows of each class
    are then drawn at random, so a rare class is kept whatever the seed,
    and a class of one row is never an error.

    Args:
        rows: Row positions, shape (n_rows,).
        labels: The class of each, shape (n_rows,).
        n: The most rows to keep; ``None`` keeps them all.
        seed: The seed of the draw.

    Returns:
        The positions kept, sorted, shape (min(n, n_rows),).
    """
    rows = np.asarray(rows)
    if n is None or n >= len(rows):
        return np.sort(rows)
    rng = np.random.default_rng(seed)
    _, codes = np.unique(np.asarray(labels), return_inverse=True)
    counts = _members.stratum_counts(np.bincount(codes), n, rng)
    kept = [
        rng.choice(rows[codes == code], count, replace=False)
        for code, count in enumerate(counts)
    ]
    return np.sort(np.concatenate(kept))


def score_classes(
    model: Any, X: pd.DataFrame, y: np.ndarray
) -> dict[str, float]:
    """A classifier's class scores, from one prediction.

    A test label the model never saw is scored as a class of probability
    zero (``unseen="floor"``), with a warning, rather than failing the row.

    Args:
        model: A fitted classifier, or a pipeline that ends in one.
        X: The test features.
        y: Their labels, shape (n,).

    Returns:
        The mean log loss, Brier score and RPS (NaN unless the labels are an
        ordered categorical), the accuracy, the balanced accuracy, the
        expected calibration error and the number of classes the model
        knows; :func:`lazy.metrics.summarize_classes`.
    """
    classes = getattr(model, "_final_estimator", model).classes_
    ordered = bool(getattr(getattr(y, "dtype", None), "ordered", False))
    table = metrics.summarize_classes(
        y, model.predict_proba(X), classes, ordered=ordered, unseen="floor"
    )
    names = (
        "log_loss",
        "brier",
        "rps",
        "accuracy",
        "balanced_accuracy",
        "ece",
    )
    found = {name: float(table[name].iloc[0]) for name in names}
    return {**found, "n_classes": int(table["n_classes"].iloc[0])}


def score(model: Any, X: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    """The CRPS, CDE loss, NLL and RMSE of the mean, from one prediction.

    Args:
        model: A fitted model, or a pipeline that ends in one.
        X: The test features.
        y: Their targets, shape (n,).

    Returns:
        The mean CRPS, CDE loss and NLL over the rows, and the RMSE of the
        mean of each row's distribution, all on the model's default grid.
    """
    grid = getattr(model, "_final_estimator", model).grid_
    pdfs = model.predict_proba(X)
    cde, _, crps, nll = metrics.per_object_metrics(y, grid, pdfs)
    mean = metrics.grid_point_estimate(grid, pdfs, "mean")
    return {
        "crps": float(np.mean(crps)),
        "cde_loss": float(np.mean(cde)),
        "nll": float(np.mean(nll)),
        "rmse": float(np.sqrt(np.mean((mean - y) ** 2))),
    }


def tabular(X: pd.DataFrame, modalities: dict[str, str]) -> pd.DataFrame:
    """The columns of numbers, categories and dates, dates as days.

    Args:
        X: A dataset's features.
        modalities: Its columns of text, images or series, by name, which
            are dropped.

    Returns:
        The other columns of numbers, categories and dates.
    """
    keep = [
        column
        for column in X
        if column not in modalities
        and (
            isinstance(X[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_numeric_dtype(X[column])
            or pd.api.types.is_datetime64_any_dtype(X[column])
        )
    ]
    return days(X[keep])


@contextlib.contextmanager
def peak_memory() -> Iterator[dict[str, float]]:
    """Measures the peak memory of the block it runs.

    Unreachable objects are collected, and cuBLAS's workspaces and torch's
    cache of GPU memory are emptied first, so that what an earlier block
    left is not counted. The process's peak resident memory is then reset
    where Linux allows it (``/proc/self/clear_refs``), and torch's peaks of
    GPU memory always. A block's peak includes what the process holds when
    it starts: the data, the networks loaded, and the libraries that
    earlier blocks loaded, which stay.

    Yields:
        A dict that, once the block ends, even by an error, holds the peak
        resident memory of the process (``"peak_rss_mib"``) and the peaks
        of GPU memory that torch allocated and reserved
        (``"peak_gpu_mib"``, ``"peak_gpu_reserved_mib"``) during the
        block, in MiB; ``NaN`` where not measured.
    """
    import torch  # noqa: PLC0415 - every backend's extra installs it.

    gc.collect()
    cuda = torch.cuda.is_available()
    if cuda:
        # cuBLAS keeps a workspace per handle in torch's allocator, which an
        # earlier block's backward pass may have grown.
        # No public API; a torch without it keeps the workspaces.
        clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)  # noqa: SLF001
        if clear is not None:
            clear()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    try:
        pathlib.Path("/proc/self/clear_refs").write_text("5")
        rss = True
    except OSError:
        rss = False
    found: dict[str, float] = {}
    try:
        yield found
    finally:
        found["peak_rss_mib"] = _peak_rss_kib() / 2**10 if rss else np.nan
        found["peak_gpu_mib"] = (
            torch.cuda.max_memory_allocated() / 2**20 if cuda else np.nan
        )
        found["peak_gpu_reserved_mib"] = (
            torch.cuda.max_memory_reserved() / 2**20 if cuda else np.nan
        )


@contextlib.contextmanager
def checkouts(
    root: pathlib.Path, against: str | None, scratch: pathlib.Path
) -> Iterator[dict[str, pathlib.Path]]:
    """The checkouts a benchmark compares, by side.

    Args:
        root: This checkout, the ``"head"`` side.
        against: Another commit, checked out as the ``"base"`` side for the
            duration; ``None`` for the head alone.
        scratch: The folder to check the base out in.

    Yields:
        ``{"base": ..., "head": root}``, or ``{"head": root}`` alone.
    """
    if against is None:
        yield {"head": root}
        return
    base = scratch / "base"
    add = ["worktree", "add", "--detach", str(base), against]
    subprocess.run(["git", *add], check=True, cwd=root)
    try:
        yield {"base": base, "head": root}
    finally:
        # Not checked, so a failed removal cannot hide the real error; git
        # prunes the record once the directory is gone.
        remove = ["worktree", "remove", "--force", str(base)]
        subprocess.run(["git", *remove], check=False, cwd=root)


def check_header(out: pathlib.Path, columns: Sequence[str]) -> None:
    """Checks that rows of ``columns`` can be appended to ``out``.

    Args:
        out: A CSV file of results, which need not exist.
        columns: The columns of the rows to append, in order.

    Raises:
        ValueError: If ``out`` exists with other columns.
    """
    if not out.exists():
        return
    with out.open(newline="") as results:
        header = next(csv.reader(results), [])
    if header != list(columns):
        raise ValueError(
            f"{out} has the columns {header}, not {list(columns)}: write"
            " the results to a new file"
        )


def append(row: dict[str, Any], out: pathlib.Path) -> None:
    """Prints a row and appends it to ``out``, with a header if new.

    Raises:
        ValueError: If ``out`` exists with other columns than the row's.
    """
    print(row, flush=True)
    check_header(out, list(row))
    pd.DataFrame([row]).to_csv(
        out, mode="a", header=not out.exists(), index=False
    )


def now() -> str:
    """The current UTC time in ISO 8601 to the second."""
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def message(error: Exception) -> str:
    """An error formatted as one short line for benchmark result rows."""
    return f"{type(error).__name__}: {error}"[:300]


def digest(rows: np.ndarray[Any, Any]) -> str:
    """The SHA-256 hex digest of integer row positions (as int64 bytes)."""
    return hashlib.sha256(
        np.asarray(rows, dtype=np.int64).tobytes()
    ).hexdigest()


def format_bytes(size_bytes: int) -> str:
    """Formats a byte count with decimal and binary units."""
    if size_bytes >= 1_000_000_000:
        return (
            f"{size_bytes:,} bytes / {size_bytes / 1e9:.3f} GB"
            f" / {size_bytes / 2**30:.3f} GiB"
        )
    return (
        f"{size_bytes:,} bytes / {size_bytes / 1e6:.2f} MB"
        f" / {size_bytes / 2**20:.2f} MiB"
    )


def parse_param(text: str) -> tuple[str, str, Any]:
    """Parses a ``--param`` flag of the form ``backend.name=value``.

    The value is parsed as JSON when valid and kept as text otherwise.

    Raises:
        argparse.ArgumentTypeError: If ``text`` is malformed or sets
            ``random_state``, which ``--seed`` / ``--seeds`` controls.
    """
    key, equals, value = text.partition("=")
    backend, dot, name = key.partition(".")
    if not (equals and dot and backend and name):
        raise argparse.ArgumentTypeError(f"{text!r} is not backend.name=value")
    if name == "random_state":
        raise argparse.ArgumentTypeError("--seed sets random_state")
    try:
        return backend, name, json.loads(value)
    except json.JSONDecodeError:
        return backend, name, value


def collect_params(
    param_items: Sequence[tuple[str, str, Any]],
    backends: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Groups parsed ``--param`` triples by backend, warning on unused ones."""
    collected: dict[str, dict[str, Any]] = {}
    for backend, name, value in param_items:
        if backend not in backends:
            warnings.warn(
                f"--param {backend}.{name} is ignored: --models does not run"
                f" {backend}",
                stacklevel=2,
            )
        collected.setdefault(backend, {})[name] = value
    return collected


def parse_budget(text: str) -> int | None:
    """Parses a positive integer budget flag, or ``none`` for uncapped.

    Raises:
        argparse.ArgumentTypeError: If ``text`` is neither ``none`` nor a
            positive integer.
    """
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
            f"{text!r} must be a positive integer or none"
        )
    return value


def set_gpu_memory_limit(gpu_memory_gb: float) -> None:
    """Caps PyTorch's per-process CUDA memory allocation when CUDA exists."""
    import torch  # noqa: PLC0415 - every backend's extra installs it.

    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = min(1.0, gpu_memory_gb * 1e9 / total)
        torch.cuda.set_per_process_memory_fraction(fraction)


def make_model(
    spec: str,
    params_by_backend: Mapping[str, Mapping[str, Any]],
    seed: int,
    *,
    task: Literal["regression", "classification"] = "regression",
) -> Any:
    """Builds an unfitted ``LazyModel`` or ``LazyClassifier`` from ``spec``.

    Args:
        spec: ``"backend"`` or ``"backend:version"``.
        params_by_backend: Per-backend estimator keyword arguments.
        seed: Random seed passed as ``random_state``.
        task: ``"regression"`` or ``"classification"``.

    Returns:
        The unfitted lazy estimator.
    """
    backend, _, version = spec.partition(":")
    params: dict[str, Any] = {
        "random_state": seed,
        **params_by_backend.get(backend, {}),
    }
    if version:
        params["version"] = version
    if task == "classification":
        return lazy.LazyClassifier(backend, **params)
    return lazy.LazyModel(backend, **params)


def model_identity(
    spec: str,
    params_by_backend: Mapping[str, Mapping[str, Any]],
) -> tuple[str, str, str]:
    """Returns ``(backend, version, canonical_params_json)`` for ``spec``."""
    backend, _, version = spec.partition(":")
    if not version:
        try:
            version = lazy.get_checkpoint(backend).version
        except (KeyError, ValueError):
            version = ""
    params_json = json.dumps(
        dict(params_by_backend.get(backend, {})), sort_keys=True
    )
    return backend, version, params_json


def manifest_path(out: pathlib.Path) -> pathlib.Path:
    """Returns the manifest file path paired with results CSV ``out``."""
    return out.with_name(out.name + ".manifest.json")


def load_manifest(path: pathlib.Path) -> list[dict[str, Any]]:
    """Reads the ``runs`` list from a benchmark manifest (``[]`` if absent).

    Raises:
        ValueError: If ``path`` exists but is not a valid benchmark manifest.
    """
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        runs = data["runs"]
        if not isinstance(runs, list):
            raise TypeError("'runs' must be a list")
        return runs
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(
            f"{path} is not a manifest of this benchmark ({error!r}):"
            " move it away, or write the results to another --out"
        ) from error


def save_manifest(manifest: dict[str, Any], path: pathlib.Path) -> None:
    """Atomically inserts or updates ``manifest`` in ``path``.

    Raises:
        ValueError: If ``path`` exists but is not a valid benchmark manifest.
    """
    runs = load_manifest(path)
    runs = [run for run in runs if run["run"] != manifest["run"]]
    text = json.dumps({"runs": [*runs, manifest]}, indent=1, default=str)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _canonical_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Round-trips settings through JSON so tuples and lists match."""
    return dict(
        json.loads(json.dumps(dict(settings), sort_keys=True, default=str))
    )


def _diff_run_keys(
    ref_commit: str,
    ref_dirty: bool,
    ref_settings: Mapping[str, Any],
    cur_commit: str,
    cur_dirty: bool,
    cur_settings: Mapping[str, Any],
) -> list[str]:
    """Returns names of commit, dirty flag, or setting keys that differ."""
    diffs: list[str] = []
    if ref_commit != cur_commit:
        diffs.append(f"commit ({ref_commit!r} vs {cur_commit!r})")
    if ref_dirty != cur_dirty:
        diffs.append(f"dirty ({ref_dirty!r} vs {cur_dirty!r})")
    all_keys = sorted(set(ref_settings) | set(cur_settings))
    for key in all_keys:
        if ref_settings.get(key) != cur_settings.get(key):
            diffs.append(
                f"{key} ({ref_settings.get(key)!r} vs"
                f" {cur_settings.get(key)!r})"
            )
    return diffs


def check_manifest_compatible(
    out: pathlib.Path,
    *,
    commit: str,
    dirty: bool,
    settings: Mapping[str, Any],
) -> None:
    """Refuses to append to ``out`` if prior runs used different settings.

    Raises:
        ValueError: If ``out`` exists without a manifest, or any prior run
            differs in ``commit``, ``dirty``, or ``settings``.
    """
    mpath = manifest_path(out)
    if out.exists() and not mpath.exists():
        raise ValueError(
            f"{out} exists without manifest {mpath}: write to a new --out"
        )
    runs = load_manifest(mpath)
    cur = _canonical_settings(settings)
    for run in runs:
        raw = run.get("comparison_settings", run.get("settings", {}))
        diffs = _diff_run_keys(
            str(run.get("commit", "")),
            bool(run.get("dirty", False)),
            _canonical_settings(raw),
            commit,
            dirty,
            cur,
        )
        if diffs:
            joined = ", ".join(diffs)
            raise ValueError(
                f"{out} manifest run {run.get('run')!r} differs in {joined}:"
                " refusing to append mixed settings; write to a new --out"
            )


def check_manifest_consistent(out: pathlib.Path) -> None:
    """Refuses to summarize ``out`` if manifest runs mix commits or settings.

    Raises:
        ValueError: If ``out`` has two or more manifest runs that differ in
            ``commit``, ``dirty``, or comparison settings.
    """
    runs = load_manifest(manifest_path(out))
    if len(runs) < 2:
        return
    ref = runs[0]
    ref_commit = str(ref.get("commit", ""))
    ref_dirty = bool(ref.get("dirty", False))
    ref_settings = _canonical_settings(
        ref.get("comparison_settings", ref.get("settings", {}))
    )
    for run in runs[1:]:
        cur_settings = _canonical_settings(
            run.get("comparison_settings", run.get("settings", {}))
        )
        diffs = _diff_run_keys(
            ref_commit,
            ref_dirty,
            ref_settings,
            str(run.get("commit", "")),
            bool(run.get("dirty", False)),
            cur_settings,
        )
        if diffs:
            joined = ", ".join(diffs)
            raise ValueError(
                f"{out} manifest mixes runs with different {joined}:"
                " refusing to summarize mixed settings"
            )


def paired_bootstrap_ci(
    values: np.ndarray[Any, Any],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Computes a ``(1 - alpha)`` percentile bootstrap CI for the 1-D mean.

    Args:
        values: 1-D array of finite paired differences or log ratios.
        n_boot: Number of bootstrap resamples.
        seed: Explicit NumPy RNG seed.
        alpha: Two-sided significance level in ``(0, 1)``.

    Returns:
        ``(low, high)`` ``alpha / 2`` and ``1 - alpha / 2`` percentiles, or
        ``(nan, nan)`` if no finite values are given.

    Raises:
        ValueError: If ``alpha`` is not strictly between 0 and 1.
    """
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def validate_study_frame(
    frame: pd.DataFrame,
    *,
    required_columns: Sequence[str],
    key_columns: Sequence[str],
    source: str = "results",
) -> None:
    """Validates key uniqueness and per-slot row-count consistency.

    Args:
        frame: Study results DataFrame to check.
        required_columns: Column names that must exist in ``frame``.
        key_columns: Columns that uniquely identify each result row.
        source: Label used in validation error messages.

    Raises:
        ValueError: On missing columns, duplicate primary keys, or
            inconsistent ``n_train``/``n_test`` inside any
            ``(stage, dataset, fold, context_size)`` slot.
    """
    missing = [col for col in required_columns if col not in frame.columns]
    if missing:
        raise ValueError(f"{source} is missing columns: {missing}")
    if frame.empty:
        return

    dupes = frame.duplicated(subset=list(key_columns), keep=False)
    if bool(dupes.any()):
        sample = frame.loc[dupes, list(key_columns)].iloc[0].to_dict()
        raise ValueError(f"{source} has duplicate key row: {sample}")

    slot_cols = ["stage", "dataset", "fold", "context_size"]
    for slot_key, group in frame.groupby(slot_cols, sort=True):
        valid_tr = group["n_train"].dropna().astype(int).unique()
        valid_te = group["n_test"].dropna().astype(int).unique()
        if valid_tr.size > 1:
            raise ValueError(
                f"{source} has inconsistent n_train"
                f" {sorted(valid_tr.tolist())} for slot {slot_key}"
            )
        if valid_te.size > 1:
            raise ValueError(
                f"{source} has inconsistent n_test {sorted(valid_te.tolist())}"
                f" for slot {slot_key}"
            )


def read_study_csv(
    csv_path: pathlib.Path,
    *,
    required_columns: Sequence[str],
    key_columns: Sequence[str],
    float_columns: Sequence[str],
    int_columns: Sequence[str],
    str_columns: Sequence[str],
) -> pd.DataFrame:
    """Reads a study results CSV with exact identifiers and typed columns.

    Args:
        csv_path: Path to the study results CSV.
        required_columns: Column names that must be present.
        key_columns: Columns that uniquely identify each result row.
        float_columns: Optional or required columns parsed as float.
        int_columns: Required columns parsed as integer.
        str_columns: Required columns coerced to string.

    Returns:
        Validated DataFrame with parsed numeric and string columns.

    Raises:
        ValueError: If required columns are missing, keys are duplicated, or
            ``n_train``/``n_test`` disagree inside any slot.
    """
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    missing = [col for col in required_columns if col not in frame.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {missing}")

    frame = frame.copy()
    for col in float_columns:
        if col in frame.columns:
            frame[col] = pd.to_numeric(
                frame[col].replace("", np.nan), errors="raise"
            )
    for col in int_columns:
        frame[col] = pd.to_numeric(frame[col], errors="raise").astype(int)
    for col in str_columns:
        frame[col] = frame[col].astype(str)

    validate_study_frame(
        frame,
        required_columns=required_columns,
        key_columns=key_columns,
        source=str(csv_path),
    )
    return frame


def expected_models_from_manifest(
    settings: Mapping[str, Any],
) -> list[tuple[str, str]]:
    """Extracts unique ``(backend, version)`` pairs from manifest settings."""
    models = settings.get("models", [])
    found: list[tuple[str, str]] = []
    for entry in models:
        if isinstance(entry, Mapping):
            backend = str(entry.get("backend", ""))
            version = str(entry.get("version", ""))
        else:
            backend, _, version = str(entry).partition(":")
        pair = (backend, version)
        if backend and pair not in found:
            found.append(pair)
    return found


def check_stage_manifest_consistent(
    runs: Sequence[Mapping[str, Any]],
    stage: str,
    *,
    check_expected_arms: bool = False,
    reject_dirty: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Filters manifest runs for ``stage`` and checks consistency.

    Args:
        runs: Sequence of manifest run mappings.
        stage: Stage name to filter on.
        check_expected_arms: If ``True``, flag runs whose ``expected_arms``
            differ from the first run for ``stage``.
        reject_dirty: If ``True``, flag any run recorded with ``dirty=True``.

    Returns:
        ``(stage_runs, issues)`` containing matched run dicts and any
        consistency or cleanliness issues found.
    """
    issues: list[str] = []
    stage_runs = [dict(run) for run in runs if run.get("stage") == stage]
    if not stage_runs:
        issues.append(f"manifest has no run entry for stage {stage!r}")
        return [], issues

    if reject_dirty:
        for run in stage_runs:
            if bool(run.get("dirty", False)):
                run_id = run.get("run", "unknown")
                issues.append(
                    f"stage {stage!r} manifest run {run_id!r} ran on a dirty"
                    " working tree"
                )

    ref = stage_runs[0]
    ref_commit = str(ref.get("commit", ""))
    ref_dirty = bool(ref.get("dirty", False))
    ref_settings = _canonical_settings(ref.get("comparison_settings", {}))
    ref_arms = (
        [str(arm) for arm in ref.get("expected_arms", [])]
        if check_expected_arms
        else []
    )
    for run in stage_runs[1:]:
        cur_settings = _canonical_settings(run.get("comparison_settings", {}))
        diffs = _diff_run_keys(
            ref_commit,
            ref_dirty,
            ref_settings,
            str(run.get("commit", "")),
            bool(run.get("dirty", False)),
            cur_settings,
        )
        if check_expected_arms:
            cur_arms = [str(arm) for arm in run.get("expected_arms", [])]
            if cur_arms != ref_arms:
                diffs.append(f"expected_arms ({ref_arms!r} vs {cur_arms!r})")
        if diffs:
            issues.append(
                f"stage {stage!r} manifest mixes runs differing in "
                + ", ".join(diffs)
            )
    return stage_runs, issues


def _default_row_ok(
    row: Mapping[str, Any], *, require_gpu: bool
) -> tuple[bool, str]:
    """Checks whether a CSV row holds usable finite positive measurements."""
    err = str(row.get("error", "")).strip()
    if err:
        return False, f"error={err!r}"
    crps = float(row.get("crps", math.nan))
    if not (math.isfinite(crps) and crps > 0.0):
        return False, f"non-positive/non-finite crps={crps}"
    fit_s = float(row.get("fit_seconds", math.nan))
    score_s = float(row.get("score_seconds", math.nan))
    total_s = fit_s + score_s
    if not (math.isfinite(total_s) and total_s > 0.0):
        return False, f"non-positive/non-finite time={total_s}"
    if require_gpu:
        gpu = float(row.get("peak_gpu_mib", math.nan))
        if not (math.isfinite(gpu) and gpu > 0.0):
            return False, f"missing/non-positive peak_gpu_mib={gpu}"
    return True, ""


def _ratio_pair(
    cand: np.ndarray[Any, Any],
    base: np.ndarray[Any, Any],
    *,
    aggregate: Literal["median", "max"],
) -> tuple[float, float]:
    """Computes aggregate ratio and median paired ratio on positive values."""
    mask = np.isfinite(cand) & np.isfinite(base) & (cand > 0.0) & (base > 0.0)
    if not bool(mask.any()):
        return float("nan"), float("nan")
    c_ok = cand[mask]
    b_ok = base[mask]
    agg_ratio = (
        float(np.median(c_ok) / np.median(b_ok))
        if aggregate == "median"
        else float(np.max(c_ok) / np.max(b_ok))
    )
    return agg_ratio, float(np.median(c_ok / b_ok))


def paired_log_ratio_metrics(
    valid_df: pd.DataFrame,
    arm: str,
    baseline: str,
    *,
    slot_cols: Sequence[str],
    worse_ratio: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any] | None:
    """Computes hierarchical paired CRPS log-ratio and resource statistics.

    Averages ``crps`` and total time (``fit_seconds + score_seconds``) and
    takes the maximum ``peak_gpu_mib`` over each ``(*slot_cols, "arm")`` group
    before pairing ``arm`` with ``baseline``. Aggregation strictly follows
    ``folds -> context_sizes -> backends -> tables`` in ``float64``.

    Args:
        valid_df: Error-free DataFrame rows with finite positive ``crps``.
        arm: Candidate arm name.
        baseline: Baseline arm name to compare against.
        slot_cols: Pairing columns excluding ``"arm"`` and optional refit id.
        worse_ratio: Ratio threshold above which a table counts as worse.
        n_boot: Number of bootstrap resamples for the 95% CI.
        seed: Explicit NumPy RNG seed for the bootstrap CI.

    Returns:
        Dictionary of paired metrics, or ``None`` if no paired rows exist.
    """
    if valid_df.empty:
        return None
    work = valid_df.copy()
    work["crps"] = work["crps"].to_numpy(dtype=np.float64)
    work["peak_gpu_mib"] = work["peak_gpu_mib"].to_numpy(dtype=np.float64)
    work["total_time"] = work["fit_seconds"].to_numpy(dtype=np.float64) + work[
        "score_seconds"
    ].to_numpy(dtype=np.float64)
    join_cols = list(slot_cols)
    slots = (
        work.groupby([*join_cols, "arm"], sort=True)
        .agg(
            crps=("crps", "mean"),
            total_time=("total_time", "mean"),
            peak_gpu_mib=("peak_gpu_mib", "max"),
        )
        .reset_index()
    )
    cand_df = slots.loc[slots["arm"] == arm]
    base_df = slots.loc[slots["arm"] == baseline]
    if cand_df.empty or base_df.empty:
        return None

    keep_cols = [*join_cols, "crps", "total_time", "peak_gpu_mib"]
    merged = pd.merge(
        cand_df[keep_cols],
        base_df[keep_cols],
        on=join_cols,
        suffixes=("_cand", "_base"),
        how="inner",
    )
    if merged.empty:
        return None

    merged["log_ratio"] = np.log(
        merged["crps_cand"].to_numpy(dtype=np.float64)
        / merged["crps_base"].to_numpy(dtype=np.float64)
    )
    by_tbs = (
        merged.groupby(
            ["dataset", "backend", "version", "context_size"], sort=True
        )["log_ratio"]
        .mean()
        .reset_index()
    )
    by_tb = (
        by_tbs.groupby(["dataset", "backend", "version"], sort=True)[
            "log_ratio"
        ]
        .mean()
        .reset_index()
    )
    by_table = by_tb.groupby("dataset", sort=True)["log_ratio"].mean()
    table_vals = by_table.to_numpy(dtype=np.float64)
    mean_log = float(np.mean(table_vals))
    geom_ratio = float(math.exp(mean_log))
    ci_lo, ci_hi = paired_bootstrap_ci(table_vals, n_boot=n_boot, seed=seed)

    per_ctx_table = (
        by_tbs.groupby(["dataset", "context_size"], sort=True)["log_ratio"]
        .mean()
        .reset_index()
    )
    per_ctx_means = per_ctx_table.groupby("context_size", sort=True)[
        "log_ratio"
    ].mean()
    per_context_geom = {
        int(cast(Any, ctx)): float(math.exp(float(val)))
        for ctx, val in per_ctx_means.items()
    }
    per_table_geom: dict[str, float] = {}
    worse_tables: list[str] = []
    for table, val in by_table.items():
        ratio = float(math.exp(float(val)))
        per_table_geom[str(table)] = ratio
        if ratio > worse_ratio:
            worse_tables.append(str(table))

    time_ratio, med_paired_time = _ratio_pair(
        merged["total_time_cand"].to_numpy(dtype=np.float64),
        merged["total_time_base"].to_numpy(dtype=np.float64),
        aggregate="median",
    )
    gpu_ratio, med_paired_gpu = _ratio_pair(
        merged["peak_gpu_mib_cand"].to_numpy(dtype=np.float64),
        merged["peak_gpu_mib_base"].to_numpy(dtype=np.float64),
        aggregate="max",
    )
    return {
        "n_tables": int(len(by_table)),
        "mean_log_ratio": mean_log,
        "geom_ratio": geom_ratio,
        "pct_change": (geom_ratio - 1.0) * 100.0,
        "ci_log_low": ci_lo,
        "ci_log_high": ci_hi,
        "ci_geom_low": (
            float(math.exp(ci_lo)) if math.isfinite(ci_lo) else math.nan
        ),
        "ci_geom_high": (
            float(math.exp(ci_hi)) if math.isfinite(ci_hi) else math.nan
        ),
        "per_context_geom_ratios": per_context_geom,
        "per_table_geom_ratios": per_table_geom,
        "n_tables_worse_2pct": len(worse_tables),
        "worse_tables_2pct": tuple(sorted(worse_tables)),
        "time_ratio": time_ratio,
        "median_paired_time_ratio": med_paired_time,
        "gpu_mem_ratio": gpu_ratio,
        "median_paired_gpu_mem_ratio": med_paired_gpu,
    }


def _check_manifest_grid(
    stage: str,
    stage_runs: Sequence[Mapping[str, Any]],
    protocol_tables: Sequence[str],
    expected_arms: Sequence[str],
    required_backends: Sequence[str],
    required_folds: Sequence[int],
    required_context_sizes: Sequence[int],
    *,
    check_refits: bool,
) -> tuple[
    list[str],
    list[tuple[str, str]],
    list[int],
    list[int],
    int,
    int,
]:
    """Validates manifest grid settings against required protocol dimensions."""
    issues: list[str] = []
    settings = stage_runs[0].get("comparison_settings", {})
    models = expected_models_from_manifest(settings)
    if not models:
        issues.append(f"stage {stage!r} manifest lists no expected models")
        return issues, [], [], [], 0, 0
    present_backends = {backend for backend, _ in models}
    missing_backends = [
        b for b in required_backends if b not in present_backends
    ]
    if missing_backends:
        issues.append(
            f"stage {stage!r} manifest omits required backend(s): "
            f"{missing_backends}"
        )
    folds = [int(f) for f in settings.get("folds", [])]
    if not folds:
        issues.append(f"stage {stage!r} manifest lists no expected folds")
        return issues, models, [], [], 0, 0
    missing_folds = [f for f in required_folds if f not in folds]
    if missing_folds:
        issues.append(
            f"stage {stage!r} manifest omits required fold(s): {missing_folds}"
        )
    context_sizes = [int(s) for s in settings.get("context_sizes", [])]
    if not context_sizes:
        issues.append(
            f"stage {stage!r} manifest lists no expected context_sizes"
        )
        return issues, models, folds, [], 0, 0
    missing_ctx = [c for c in required_context_sizes if c not in context_sizes]
    if missing_ctx:
        issues.append(
            f"stage {stage!r} manifest omits required context size(s): "
            f"{missing_ctx}"
        )
    seed = int(settings.get("seed", 0))
    n_refits = int(settings.get("n_refits", 1)) if check_refits else 1
    if check_refits and n_refits < 1:
        issues.append(
            f"stage {stage!r} manifest has invalid n_refits={n_refits}"
        )
        return issues, models, folds, context_sizes, seed, 0

    covered_tables: set[str] = set()
    for run in stage_runs:
        for table in run.get("expected_tables", []):
            covered_tables.add(str(table))
    missing_tables = [
        table for table in protocol_tables if table not in covered_tables
    ]
    if missing_tables:
        issues.append(
            f"stage {stage!r} manifest expected_tables omits "
            f"{len(missing_tables)} protocol table(s): {missing_tables[:5]}"
        )
    manifest_arms = {str(a) for a in stage_runs[0].get("expected_arms", [])}
    missing_arms = [arm for arm in expected_arms if arm not in manifest_arms]
    if missing_arms:
        issues.append(
            f"stage {stage!r} manifest expected_arms omits required arm(s): "
            f"{missing_arms}"
        )
    if not protocol_tables or not expected_arms:
        issues.append(f"stage {stage!r} manifest lacks expected grid")
    return issues, models, folds, context_sizes, seed, n_refits


def check_protocol_slots(
    stage_df: pd.DataFrame,
    stage: str,
    stage_runs: Sequence[Mapping[str, Any]],
    *,
    protocol_tables: Sequence[str],
    expected_arms: Sequence[str],
    required_backends: Sequence[str],
    required_folds: Sequence[int],
    required_context_sizes: Sequence[int],
    require_gpu: bool = False,
    check_refits: bool = False,
    row_ok_fn: Callable[[Mapping[str, Any]], tuple[bool, str]] | None = None,
) -> list[str]:
    """Validates manifest grid coverage and every expected result slot.

    Args:
        stage_df: Results DataFrame filtered to ``stage``.
        stage: Stage name being validated.
        stage_runs: Consistent manifest run entries for ``stage``.
        protocol_tables: Required dataset names for ``stage``.
        expected_arms: Arms required in the manifest and results.
        required_backends: Backend names required in manifest models.
        required_folds: Fold indices required in manifest settings.
        required_context_sizes: Context sizes required in manifest settings.
        require_gpu: Whether default row validation requires positive GPU MiB.
        check_refits: Whether slot keys include integer ``refit`` indices.
        row_ok_fn: Optional row validator returning ``(ok, reason)``.

    Returns:
        List of human-readable completeness issues (empty when complete).
    """
    if not stage_runs:
        return [f"missing manifest run for stage {stage!r}"]
    issues, models, folds, context_sizes, seed, n_refits = _check_manifest_grid(
        stage,
        stage_runs,
        protocol_tables,
        expected_arms,
        required_backends,
        required_folds,
        required_context_sizes,
        check_refits=check_refits,
    )
    if not (
        models
        and folds
        and context_sizes
        and n_refits >= 1
        and protocol_tables
        and expected_arms
    ):
        return issues

    row_index: dict[tuple[Any, ...], dict[str, Any]] = {}
    for rec in stage_df.to_dict(orient="records"):
        base_key: tuple[Any, ...] = (
            str(rec["dataset"]),
            str(rec["backend"]),
            str(rec["version"]),
            int(rec["context_size"]),
            int(rec["fold"]),
            str(rec["arm"]),
            int(rec["seed"]),
        )
        key = (*base_key, int(rec["refit"])) if check_refits else base_key
        row_index[key] = cast(dict[str, Any], rec)

    refits: tuple[int | None, ...] = (
        tuple(range(n_refits)) if check_refits else (None,)
    )
    missing_slots: list[str] = []
    bad_slots: list[str] = []
    grid = itertools.product(
        protocol_tables, models, context_sizes, folds, expected_arms, refits
    )
    for table, (backend, version), ctx, fold, arm, refit in grid:
        if check_refits:
            key = (table, backend, version, ctx, fold, arm, seed, refit)
            slot = (
                f"{table}/{backend}:{version}/ctx={ctx}"
                f"/fold={fold}/refit={refit}/{arm}"
            )
        else:
            key = (table, backend, version, ctx, fold, arm, seed)
            slot = f"{table}/{backend}:{version}/ctx={ctx}/fold={fold}/{arm}"
        row_rec = row_index.get(key)
        if row_rec is None:
            missing_slots.append(slot)
            continue
        ok, reason = (
            row_ok_fn(row_rec)
            if row_ok_fn is not None
            else _default_row_ok(row_rec, require_gpu=require_gpu)
        )
        if not ok:
            bad_slots.append(f"{slot} ({reason})")

    if missing_slots:
        issues.append(
            f"missing {len(missing_slots)} expected slot(s) in {stage}: "
            f"e.g. {', '.join(missing_slots[:5])}"
        )
    if bad_slots:
        issues.append(
            f"invalid/failed {len(bad_slots)} expected slot(s) in {stage}: "
            f"e.g. {', '.join(bad_slots[:5])}"
        )
    return issues


def is_backend_cached(
    backend: str,
    version: str | None,
    *,
    task: Literal["regression", "classification"] = "regression",
) -> bool:
    """Checks whether ``backend``'s checkpoint is cached without downloading."""
    if task == "classification":
        resolved = version
        if not resolved:
            try:
                resolved = lazy.get_checkpoint(backend).version
            except (KeyError, ValueError):
                return False
        try:
            return bool(lazy.is_cached(f"{backend}:{resolved}:classifier"))
        except (KeyError, ValueError):
            pass
    try:
        return bool(lazy.is_cached(backend, version or None))
    except (KeyError, ValueError):
        return False


def check_time_networks(
    networks: Sequence[str],
    *,
    check_weights: bool = True,
    download_weights: bool = False,
) -> None:
    """Verifies packages and cached weights for pretrained time encoders.

    Raises:
        RuntimeError: If any network's extra is missing or weights are not
            cached (when ``check_weights`` is True and ``download_weights``
            is False), with exact install or prefetch commands.
    """
    missing_pkgs: list[tuple[str, str]] = []
    probe = [np.zeros((2, 1), dtype=np.float64)]
    for net in networks:
        try:
            lazy.time.Pretrained(model=net, cache=False).fit(probe)
        except ImportError:
            extra = lazy.get_checkpoint("time", net).extra or "encoders"
            missing_pkgs.append((net, extra))
    if missing_pkgs:
        extras = sorted({extra for _, extra in missing_pkgs})
        flags = " ".join(f"--extra {extra}" for extra in extras)
        names = ", ".join(net for net, _ in missing_pkgs)
        raise RuntimeError(
            f"Missing packages for time encoder(s): {names}. "
            f"Install with: uv sync {flags} "
            "(or omit optional networks via --networks / --arms)."
        )
    if not check_weights:
        return
    uncached = [net for net in networks if not lazy.is_cached("time", net)]
    if not uncached:
        return
    if download_weights:
        for net in uncached:
            lazy.download_checkpoint("time", net)
        return
    cmds = "; ".join(
        f'lazy.download_checkpoint("time", {net!r})' for net in uncached
    )
    raise RuntimeError(
        f"Uncached time encoder weights: {', '.join(uncached)}. "
        f"Prefetch with python -c 'import lazy; {cmds}' "
        "or pass --download-weights."
    )


def check_backends(
    model_specs: Sequence[str],
    params: Mapping[str, Mapping[str, Any]],
    *,
    task: Literal["regression", "classification"] = "regression",
    check_weights: bool = True,
    download_weights: bool = False,
) -> None:
    """Verifies packages and cached weights for tabular backend specs.

    Raises:
        RuntimeError: If any backend's extra is missing or weights are not
            cached (when ``check_weights`` is True and ``download_weights``
            is False), with exact install or prefetch commands.
    """
    missing_pkgs: list[tuple[str, str]] = []
    for spec in model_specs:
        backend, _, _ = spec.partition(":")
        if backend not in lazy.ESTIMATORS:
            continue
        est = lazy.ESTIMATORS[backend]()
        try:
            est._import_backend()  # noqa: SLF001 - matches lazy's check.
        except ImportError:
            extra = getattr(est, "extra", "") or backend
            missing_pkgs.append((spec, extra))
    if missing_pkgs:
        extras = sorted({extra for _, extra in missing_pkgs})
        flags = " ".join(f"--extra {extra}" for extra in extras)
        names = ", ".join(spec for spec, _ in missing_pkgs)
        raise RuntimeError(
            f"Missing packages for backend(s): {names}. "
            f"Install with: uv sync {flags}."
        )
    if not check_weights:
        return
    uncached: list[tuple[str, str | None]] = []
    for spec in model_specs:
        backend, version, _ = model_identity(spec, params)
        if backend not in lazy.ESTIMATORS:
            continue
        if not is_backend_cached(backend, version or None, task=task):
            uncached.append((backend, version or None))
    if not uncached:
        return
    if download_weights:
        for backend, opt_version in uncached:
            if task == "classification" and opt_version:
                try:
                    lazy.download_checkpoint(
                        f"{backend}:{opt_version}:classifier"
                    )
                    continue
                except (KeyError, ValueError):
                    pass
            lazy.download_checkpoint(backend, opt_version)
        return
    cmds = "; ".join(
        f"lazy.download_checkpoint({backend!r}, {opt_version!r})"
        for backend, opt_version in uncached
    )
    names = ", ".join(f"{b}:{v}" if v else b for b, v in uncached)
    raise RuntimeError(
        f"Uncached backend weights: {names}. "
        f"Prefetch with python -c 'import lazy; {cmds}' "
        "or pass --download-weights."
    )


def days(X: pd.DataFrame) -> pd.DataFrame:
    """The table with each date column as days since 1970."""
    X = X.copy()
    for column in X:
        if pd.api.types.is_datetime64_any_dtype(X[column]):
            X[column] = (X[column] - pd.Timestamp(0)).dt.total_seconds() / 86400
    return X


def _cpu() -> str:
    """The processor's model name, where Linux gives one."""
    try:
        with open("/proc/cpuinfo", encoding="ascii") as info:
            for line in info:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _peak_rss_kib() -> float:
    """The process's peak resident memory since its reset, in KiB."""
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmHWM:"):
                return float(line.split()[1])
    return np.nan


def _version(name: str) -> str:
    """A package's installed version, or ``"absent"``."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "absent"


_OOM_SUBSTRINGS: tuple[str, ...] = (
    "out of memory",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
    "cannot allocate memory",
    "unable to allocate",
    "memoryerror",
    "outofmemoryerror",
    "cuda_error_out_of_memory",
)


def encode_text_columns(
    X_train: pd.DataFrame, *others: pd.DataFrame
) -> tuple[pd.DataFrame, ...]:
    """Converts string/object and datetime columns using ``X_train`` only.

    Datetime columns (and string columns whose non-null training values all
    contain a date separator and parse cleanly with ``pd.to_datetime``) become
    float64 days since the Unix epoch in UTC. Other string or object columns
    become pandas categoricals whose levels come strictly from ``X_train``;
    unseen labels in ``others`` map to ``NaN``.

    Args:
        X_train: Training feature table used to infer column types and levels.
        *others: Additional feature tables (such as validation and test).

    Returns:
        Tuple ``(train_out, *others_out)`` with copies of every input table.
    """
    frames = [days(X_train), *(days(frame) for frame in others)]
    train_out = frames[0]
    epoch_utc = pd.Timestamp(0, tz="UTC")
    for col in train_out.columns:
        dtype = train_out[col].dtype
        if (
            isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_datetime64_any_dtype(dtype)
        ):
            continue
        if not (
            pd.api.types.is_string_dtype(dtype)
            or pd.api.types.is_object_dtype(dtype)
        ):
            continue
        raw_train = train_out[col].tolist()
        non_null = [v for v in raw_train if not pd.isna(v)]
        is_date = False
        if non_null:
            non_null_str = [str(v) for v in non_null]
            has_sep = all(
                any(sep in text for sep in ("-", "/", ":"))
                for text in non_null_str
            )
            if has_sep:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    parsed_train = pd.to_datetime(
                        pd.Series(non_null_str),
                        errors="coerce",
                        format="mixed",
                        utc=True,
                    )
                is_date = bool(parsed_train.notna().all())
        if is_date:
            for frame in frames:
                if col not in frame.columns:
                    continue
                vals = [
                    None if pd.isna(v) else str(v) for v in frame[col].tolist()
                ]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    parsed = pd.to_datetime(
                        pd.Series(vals, index=frame.index),
                        errors="coerce",
                        format="mixed",
                        utc=True,
                    )
                frame[col] = (
                    (parsed - epoch_utc).dt.total_seconds() / 86400.0
                ).astype(np.float64)
        else:
            categories = sorted({str(v) for v in non_null})
            category_set = set(categories)
            cat_dtype = pd.CategoricalDtype(categories=categories)
            for frame in frames:
                if col not in frame.columns:
                    continue
                vals = [
                    None if pd.isna(v) or str(v) not in category_set else str(v)
                    for v in frame[col].tolist()
                ]
                frame[col] = pd.Categorical(vals, dtype=cat_dtype)
    return tuple(frames)


def is_oom_error(error: BaseException | str) -> bool:
    """Returns whether an exception (or message) indicates memory exhaustion.

    Args:
        error: Exception instance (chained causes and contexts are inspected)
            or an error message string.

    Returns:
        ``True`` if CPU or GPU out-of-memory indicators are present.
    """
    if isinstance(error, str):
        text = error.lower()
        return any(token in text for token in _OOM_SUBSTRINGS)
    seen: set[int] = set()
    stack: list[BaseException] = [error]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if (
            isinstance(cur, MemoryError)
            or type(cur).__name__ == "OutOfMemoryError"
        ):
            return True
        text = str(cur).lower()
        if any(token in text for token in _OOM_SUBSTRINGS):
            return True
        if cur.__cause__ is not None:
            stack.append(cur.__cause__)
        if cur.__context__ is not None:
            stack.append(cur.__context__)
    return False


def keep_last_rows(
    df: pd.DataFrame,
    key_cols: Sequence[str],
    *,
    round_cols: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Keeps only the last row for each unique key combination.

    Args:
        df: Results table that may contain retried rows from ``--resume``.
        key_cols: Column names defining a unique slot.
        round_cols: Optional mapping from numeric key column name to decimal
            places used when matching floating-point keys.

    Returns:
        Deduplicated copy with a reset integer index.
    """
    if df.empty:
        return df.copy()
    rounds = round_cols or {}
    if not rounds:
        return df.drop_duplicates(
            subset=list(key_cols), keep="last"
        ).reset_index(drop=True)
    out = df.copy()
    temp_cols: list[str] = []
    subset: list[str] = []
    for col in key_cols:
        if col in rounds:
            tmp = f"__key_round_{col}"
            out[tmp] = pd.to_numeric(out[col], errors="coerce").round(
                rounds[col]
            )
            temp_cols.append(tmp)
            subset.append(tmp)
        else:
            subset.append(col)
    dedup = out.drop_duplicates(subset=subset, keep="last")
    return dedup.drop(columns=temp_cols).reset_index(drop=True)


def _norm_key_val(col: str, val: Any, round_cols: Mapping[str, int]) -> Any:
    if col in round_cols:
        return round(float(val), round_cols[col])
    if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
        return int(val)
    if isinstance(val, (float, np.floating)):
        return float(val)
    return str(val)


def classify_slots(
    df: pd.DataFrame,
    *,
    key_cols: Sequence[str],
    expected_slots: set[tuple[Any, ...]],
    oom_group_cols: Sequence[str],
    round_cols: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Partitions expected study slots into ok, non-OOM failed, missing, OOM.

    Deduplicates ``df`` by keeping the last row per slot so retries supersede
    earlier failures. Any slot group containing an OOM row is excluded across
    every slot in that group and returned explicitly in
    ``excluded_oom_cases``.

    Args:
        df: Results table.
        key_cols: Column names matching the order of tuples in
            ``expected_slots``.
        expected_slots: Complete set of expected slot tuples.
        oom_group_cols: Subset of ``key_cols`` defining the paired group to
            exclude when any member of that group hits OOM.
        round_cols: Optional decimal rounding for floating-point key columns.

    Returns:
        Summary dict with ``ok_df``, ``failed_df``, ``missing_slots``,
        ``excluded_oom_slots``, ``excluded_oom_cases``, slot counts, and
        ``complete``.
    """
    rounds = round_cols or {}
    keys = list(key_cols)
    norm_expected: set[tuple[Any, ...]] = set()
    for slot in expected_slots:
        norm_slot = tuple(
            _norm_key_val(col, val, rounds)
            for col, val in zip(keys, slot, strict=True)
        )
        norm_expected.add(norm_slot)

    dedup = keep_last_rows(df, keys, round_cols=rounds)
    row_keys: list[tuple[Any, ...]] = []
    statuses: list[str] = []
    errors: list[str] = []
    if not dedup.empty:
        col_lists = [dedup[col].tolist() for col in keys]
        raw_statuses = (
            dedup["status"].tolist()
            if "status" in dedup.columns
            else ["ok"] * len(dedup)
        )
        raw_errors = (
            dedup["error"].tolist()
            if "error" in dedup.columns
            else [""] * len(dedup)
        )
        for row_idx, raw_vals in enumerate(zip(*col_lists, strict=True)):
            row_key = tuple(
                _norm_key_val(col, val, rounds)
                for col, val in zip(keys, raw_vals, strict=True)
            )
            row_keys.append(row_key)
            statuses.append(str(raw_statuses[row_idx]))
            err_raw = raw_errors[row_idx]
            errors.append("" if pd.isna(err_raw) else str(err_raw))

    group_indices = [keys.index(col) for col in oom_group_cols]
    oom_groups: set[tuple[Any, ...]] = set()
    for row_key, status, err_text in zip(
        row_keys, statuses, errors, strict=True
    ):
        if row_key not in norm_expected:
            continue
        if status == "oom" or (status != "ok" and is_oom_error(err_text)):
            oom_groups.add(tuple(row_key[j] for j in group_indices))

    excluded_oom_slots: set[tuple[Any, ...]] = set()
    for slot in norm_expected:
        if tuple(slot[j] for j in group_indices) in oom_groups:
            excluded_oom_slots.add(slot)
    active_expected = norm_expected - excluded_oom_slots

    ok_indices: list[int] = []
    failed_indices: list[int] = []
    present_ok: set[tuple[Any, ...]] = set()
    present_failed: set[tuple[Any, ...]] = set()
    for row_idx, (row_key, status) in enumerate(
        zip(row_keys, statuses, strict=True)
    ):
        if row_key not in active_expected:
            continue
        if status == "ok":
            ok_indices.append(row_idx)
            present_ok.add(row_key)
        else:
            failed_indices.append(row_idx)
            present_failed.add(row_key)

    ok_df = dedup.iloc[ok_indices].reset_index(drop=True)
    failed_df = dedup.iloc[failed_indices].reset_index(drop=True)
    missing_slots = active_expected - present_ok - present_failed
    excluded_oom_cases = [
        dict(zip(oom_group_cols, grp, strict=True))
        for grp in sorted(oom_groups)
    ]
    return {
        "ok_df": ok_df,
        "failed_df": failed_df,
        "missing_slots": missing_slots,
        "excluded_oom_slots": excluded_oom_slots,
        "excluded_oom_cases": excluded_oom_cases,
        "n_expected": len(norm_expected),
        "n_active_expected": len(active_expected),
        "n_ok": len(present_ok),
        "n_missing": len(missing_slots),
        "n_failed": len(failed_df),
        "n_oom_excluded_slots": len(excluded_oom_slots),
        "n_oom_excluded_cases": len(excluded_oom_cases),
        "complete": not missing_slots and failed_df.empty,
    }


MIN_SURVIVING_TABLE_FRACTION = 0.80


def find_invalid_scores(
    df: pd.DataFrame,
    *,
    score_col: str,
    key_cols: Sequence[str],
) -> list[dict[str, Any]]:
    """Returns keys of rows whose ``score_col`` is not finite and positive."""
    if df.empty or score_col not in df.columns:
        return []
    vals = pd.to_numeric(df[score_col], errors="coerce").to_numpy(
        dtype=np.float64
    )
    bad_mask = ~(np.isfinite(vals) & (vals > 0.0))
    if not bool(bad_mask.any()):
        return []
    keys = [c for c in key_cols if c in df.columns]
    bad_df = df.loc[bad_mask, keys]
    return [
        {col: val for col, val in zip(keys, row, strict=True)}
        for row in bad_df.itertuples(index=False, name=None)
    ]


def check_surviving_tables(
    expected_tables: Collection[str],
    surviving_tables: Collection[str],
    *,
    label: str = "tables",
    min_fraction: float = MIN_SURVIVING_TABLE_FRACTION,
) -> tuple[bool, str | None]:
    """Checks that at least ``min_fraction`` of expected tables survive."""
    exp_set = {str(t) for t in expected_tables}
    n_exp = len(exp_set)
    if n_exp == 0:
        return False, f"no expected {label}"
    surv_set = {str(t) for t in surviving_tables} & exp_set
    n_surv = len(surv_set)
    min_required = math.ceil(min_fraction * n_exp - 1e-12)
    if n_surv >= min_required:
        return True, None
    pct = 100.0 * n_surv / n_exp
    req_pct = 100.0 * min_fraction
    return (
        False,
        f"only {n_surv}/{n_exp} {label} ({pct:.1f}%) survived after OOM"
        f" exclusions; need at least {req_pct:.0f}% ({min_required}/{n_exp})",
    )
