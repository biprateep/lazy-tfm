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
from collections.abc import Iterator, Mapping, Sequence
import contextlib
import csv
import datetime
import gc
import hashlib
from importlib import metadata
import json
import os
import pathlib
import platform
import subprocess
from typing import Any, Literal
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
        ["git", "describe", "--always", "--dirty"],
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
) -> tuple[float, float]:
    """Computes a 95% percentile bootstrap CI for the mean of 1-D values.

    Args:
        values: 1-D array of finite paired differences or log ratios.
        n_boot: Number of bootstrap resamples.
        seed: Explicit NumPy RNG seed.

    Returns:
        ``(low, high)`` 2.5th and 97.5th percentiles, or ``(nan, nan)`` if
        no finite values are given.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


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
