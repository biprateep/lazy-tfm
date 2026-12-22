# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
r"""Context-aware feature-budget study for ``lazy.Tabularizer`` (#738, #696).

Compares 7 candidate ``Tabularizer`` configurations against ``default``
(120 columns, ``table="corr"``, ``noise_floor=False``, ``reducer="pca"``,
``weights="equal"``), plus a ``tabular_only`` reference arm, on the 36 cached
MulTaBench regression tables (8 selection + 28 confirmation):

* ``floor``: ``noise_floor=True``
* ``keep``: ``table="keep"`` (table passes whole beside 120 columns)
* ``keep_and_floor``: ``table="keep", noise_floor=True``
* ``table_first``: ``table=lazy.Source(method="corr", weight=1000.0)``
* ``pls``: ``reducer="pls"``
* ``narrow``: ``n_columns=60``
* ``small_context_floor``: ``noise_floor=True`` when ``n_context < 1000``,
  else ``False``

Usage::

    python benchmarks/budget_study.py --stage selection --dry-run
    python benchmarks/budget_study.py --stage confirmation \
        --candidate floor --dry-run
    python benchmarks/budget_study.py --stage synthetic
    python benchmarks/budget_study.py --stage auto --out budget_study.csv
    python benchmarks/budget_study.py --summarize --out budget_study.csv
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import hashlib
import json
import math
import pathlib
import sys
import time
import traceback
from typing import Any
import uuid

import _budget_study_summary
import _common
import numpy as np
import pandas as pd
from sklearn import linear_model
from sklearn import metrics as sk_metrics

import lazy
from lazy import _home
from lazy import _multabench
from lazy import datasets
from lazy import encoders

ROOT = pathlib.Path(__file__).resolve().parent.parent

BASELINE = _budget_study_summary.BASELINE
REFERENCE_ARMS = _budget_study_summary.REFERENCE_ARMS
CANDIDATES = _budget_study_summary.CANDIDATES
ALL_ARMS = _budget_study_summary.ALL_ARMS
SELECTION_TABLES = _budget_study_summary.SELECTION_TABLES
CONFIRMATION_TABLES = _budget_study_summary.CONFIRMATION_TABLES
IMAGE_TUNED_CONFIRMATION_7 = _budget_study_summary.IMAGE_TUNED_CONFIRMATION_7
IMAGE_ALL_CONFIRMATION_12 = _budget_study_summary.IMAGE_ALL_CONFIRMATION_12
DEFAULT_MODELS = _budget_study_summary.DEFAULT_MODELS
DEFAULT_FOLDS = _budget_study_summary.DEFAULT_FOLDS
DEFAULT_CONTEXT_SIZES = _budget_study_summary.DEFAULT_CONTEXT_SIZES
DEFAULT_MAX_TEST = _budget_study_summary.DEFAULT_MAX_TEST
DEFAULT_SEED = _budget_study_summary.DEFAULT_SEED

COLUMNS: tuple[str, ...] = (
    "stage",
    "dataset",
    "fold",
    "context_size",
    "arm",
    "backend",
    "version",
    "params",
    "seed",
    "n_train",
    "n_test",
    "n_table_raw",
    "n_item_cols",
    "n_features",
    "allocations_json",
    "noise_floor_active",
    "noise_floor_json",
    "crps",
    "cde_loss",
    "nll",
    "rmse",
    "fit_seconds",
    "score_seconds",
    "peak_rss_mib",
    "peak_gpu_mib",
    "peak_gpu_reserved_mib",
    "run",
    "error",
)


def build_tabularizer(
    arm: str,
    columns: Mapping[str, Any],
    *,
    n_context: int,
    seed: int = DEFAULT_SEED,
) -> lazy.Tabularizer:
    """Builds the ``Tabularizer`` for one arm without modifying ``src/``.

    Ordinary tables (``not columns``) always pass unchanged under every
    candidate via ``table="keep", remainder="passthrough"``.

    Args:
        arm: One of ``"default"`` or :data:`CANDIDATES`.
        columns: Mapping from item column names to encoder specifications.
        n_context: Number of context (training) rows for this split.
        seed: Random seed passed as ``random_state``.

    Returns:
        Configured unfitted :class:`lazy.Tabularizer`.

    Raises:
        ValueError: If ``arm`` is unknown or ``tabular_only``.
    """
    if arm != BASELINE and arm not in CANDIDATES:
        raise ValueError(
            f"Unknown Tabularizer arm {arm!r}; expected {BASELINE!r} or "
            f"one of {CANDIDATES}"
        )
    if not columns:
        return lazy.Tabularizer(
            None,
            table="keep",
            remainder="passthrough",
            random_state=seed,
        )
    cols = dict(columns)
    if arm == BASELINE:
        return lazy.Tabularizer(cols, random_state=seed)
    if arm == "floor":
        return lazy.Tabularizer(cols, noise_floor=True, random_state=seed)
    if arm == "keep":
        return lazy.Tabularizer(cols, table="keep", random_state=seed)
    if arm == "keep_and_floor":
        return lazy.Tabularizer(
            cols, table="keep", noise_floor=True, random_state=seed
        )
    if arm == "table_first":
        return lazy.Tabularizer(
            cols,
            table=lazy.Source(method="corr", weight=1000.0),
            random_state=seed,
        )
    if arm == "pls":
        return lazy.Tabularizer(cols, reducer="pls", random_state=seed)
    if arm == "narrow":
        return lazy.Tabularizer(cols, n_columns=60, random_state=seed)
    return lazy.Tabularizer(
        cols, noise_floor=(n_context < 1000), random_state=seed
    )


def _table_entry(table_name: str) -> _multabench.Table:
    """Resolves a MulTaBench regression table name to its registry entry."""
    full_name = (
        table_name
        if table_name.startswith("multabench_")
        else f"multabench_{table_name}"
    )
    short = full_name.removeprefix("multabench_")
    table = _multabench.DATASETS.get(short)
    if table is None:
        raise ValueError(f"Unknown MulTaBench dataset {table_name!r}")
    return table


def is_multabench_cached(
    table_name: str,
    data_home: str | None = None,
    *,
    images: bool = True,
) -> bool:
    """Checks whether a MulTaBench table (and its images) is cached locally."""
    table = _table_entry(table_name)
    root = _home.data_home(data_home)
    folder = root / "multabench" / f"{table.repo}@{table.revision}"
    if not (folder / "data.parquet").is_file():
        return False
    if images and table.image_column is not None:
        return (folder / "images").is_dir()
    return True


def _load_multabench_cached(
    table_name: str,
    data_home: str | None,
    *,
    images: bool = True,
) -> tuple[pd.DataFrame, np.ndarray[Any, Any], dict[str, str]]:
    """Loads one cached MulTaBench table without triggering downloads."""
    if not is_multabench_cached(table_name, data_home, images=images):
        table = _table_entry(table_name)
        root = _home.data_home(data_home)
        folder = root / "multabench" / f"{table.repo}@{table.revision}"
        raise RuntimeError(
            f"MulTaBench table {table_name!r} is not cached at {folder}; "
            "this study uses cached tables only"
        )
    full_name = (
        table_name
        if table_name.startswith("multabench_")
        else f"multabench_{table_name}"
    )
    dataset = datasets.load_dataset(
        full_name, data_home=data_home, images=images
    )
    raw_modalities = dict(dataset.modalities or {})
    tabular = _common.tabular(dataset.X, raw_modalities)
    item_cols = [col for col in raw_modalities if col in dataset.X.columns]
    X = pd.concat([tabular, dataset.X[item_cols]], axis=1)
    y = np.asarray(dataset.y, dtype=np.float64)
    found = {col: raw_modalities[col] for col in item_cols}
    return X, y, found


def _indices_sha256(indices: np.ndarray[Any, Any]) -> str:
    """Computes a deterministic SHA-256 hex digest of integer indices."""
    arr = np.ascontiguousarray(indices, dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _make_split(
    n_rows: int,
    fold: int,
    context_size: int,
    *,
    max_test: int,
    seed: int,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Builds deterministic train and test index arrays for one slot."""
    train_full, test_full = _multabench.split(n_rows, fold, "10k")
    test_idx = test_full[_common.draw(len(test_full), max_test, seed + 1)]
    train_idx = train_full[_common.draw(len(train_full), context_size, seed)]
    return train_idx, test_idx


def _build_column_encoders(
    modalities: Mapping[str, str],
) -> dict[str, Any]:
    """Maps each item column to its modality default pretrained encoder."""
    return {column: kind for column, kind in modalities.items()}


def _resolve_encoder(spec: Any) -> encoders.BaseEncoder:
    """Resolves a modality/encoder name or returns an encoder instance."""
    if isinstance(spec, str):
        return encoders.get_encoder(spec)
    return spec


def _preencode_table_items(
    X: pd.DataFrame,
    modalities: Mapping[str, str],
) -> None:
    """Encodes every item column once outside timed blocks to warm disk cache.

    Evicts loaded pretrained encoder networks afterward so they do not hold
    VRAM or memory during timed model runs while leaving disk-cached
    embeddings intact.
    """
    col_encoders = _build_column_encoders(modalities)
    for col, spec in col_encoders.items():
        enc = _resolve_encoder(spec)
        enc.fit(X[col])
        enc.transform(X[col])
    lazy.clear_model_cache()


def _rotated_arms(arms: Sequence[str], slot_index: int) -> tuple[str, ...]:
    """Rotates ``arms`` deterministically by ``slot_index``."""
    if not arms:
        return ()
    shift = slot_index % len(arms)
    return tuple(arms[shift:]) + tuple(arms[:shift])


def _fit_and_score_row(
    *,
    model_spec: str,
    params_by_backend: Mapping[str, Mapping[str, Any]],
    arm: str,
    train: tuple[pd.DataFrame, np.ndarray[Any, Any]],
    test: tuple[pd.DataFrame, np.ndarray[Any, Any]],
    modalities: Mapping[str, str],
    seed: int,
) -> dict[str, Any]:
    """Fits and scores one ``(model, arm)`` pair on one prepared split."""
    found: dict[str, Any] = {}
    X_train, y_train = train
    X_test, y_test = test
    found["n_item_cols"] = len(modalities)
    found["n_table_raw"] = X_train.shape[1] - len(modalities)

    try:
        model = _common.make_model(
            model_spec, params_by_backend, seed, task="regression"
        )
        ver = model.get_params().get("version")
        if ver:
            found["version"] = str(ver)
        if arm == "tabular_only":
            X_tr = X_train.drop(columns=list(modalities))
            X_te = X_test.drop(columns=list(modalities))
            if X_tr.shape[1] == 0:
                found["error"] = "no tabular columns"
                return found
            estimator: Any = model
            found["noise_floor_active"] = False
            found["allocations_json"] = "{}"
            found["noise_floor_json"] = "{}"
        else:
            columns = _build_column_encoders(modalities)
            tab = build_tabularizer(
                arm, columns, n_context=len(y_train), seed=seed
            )
            estimator = lazy.make_pipeline(tab, model)
            X_tr = X_train
            X_te = X_test
            found["noise_floor_active"] = bool(tab.noise_floor)

        t0 = time.perf_counter()
        estimator.fit(X_tr, y_train)
        t1 = time.perf_counter()
        scores = _common.score(estimator, X_te, y_test)
        t2 = time.perf_counter()

        final = getattr(estimator, "_final_estimator", estimator)
        found |= scores
        found["fit_seconds"] = t1 - t0
        found["score_seconds"] = t2 - t1
        found["n_features"] = int(final.n_features_in_)

        if arm != "tabular_only":
            fitted_tab = estimator[0]
            allocs = {
                f"{key[0]}:{key[1]}": [method, width]
                for key, (method, width) in fitted_tab.methods_.items()
            }
            floors = {
                f"{key[0]}:{key[1]}": [int(val[0]), float(val[1])]
                for key, val in fitted_tab.noise_floor_.items()
            }
            found["allocations_json"] = json.dumps(allocs, sort_keys=True)
            found["noise_floor_json"] = json.dumps(floors, sort_keys=True)
    except Exception as error:  # noqa: BLE001 - record failure and continue.
        traceback.print_exc()
        found["error"] = _common.message(error)
    return found


def _existing_keys(
    out: pathlib.Path, *, retry_errors: bool
) -> set[tuple[Any, ...]]:
    """Reads completed primary keys from an existing CSV for ``--resume``."""
    if not out.exists():
        return set()
    frame = _budget_study_summary.read_results_csv(out)
    done: set[tuple[Any, ...]] = set()
    for rec in frame.to_dict(orient="records"):
        if retry_errors and str(rec.get("error", "")).strip():
            continue
        done.add(
            (
                str(rec["stage"]),
                str(rec["dataset"]),
                int(rec["fold"]),
                int(rec["context_size"]),
                str(rec["backend"]),
                str(rec["version"]),
                str(rec["arm"]),
                int(rec["seed"]),
            )
        )
    return done


def _rewrite_without_errors(out: pathlib.Path) -> None:
    """Drops error rows in place so ``--retry-errors`` leaves no duplicates."""
    if not out.exists():
        return
    frame = pd.read_csv(out, dtype=str, keep_default_na=False)
    kept = frame.loc[frame["error"].str.strip() == ""]
    if len(kept) == len(frame):
        return
    tmp = out.with_name(out.name + ".tmp")
    kept.to_csv(tmp, index=False)
    tmp.replace(out)


def _check_encoder_caches(*, download_weights: bool = False) -> None:
    """Verifies default pretrained image and text encoder checkpoints."""
    specs = (("image", None), ("text", None))
    uncached = [
        (mod, ver) for mod, ver in specs if not lazy.is_cached(mod, ver)
    ]
    if not uncached:
        return
    if download_weights:
        for mod, ver in uncached:
            lazy.download_checkpoint(mod, ver)
        return
    cmds = "; ".join(
        f"lazy.download_checkpoint({mod!r})" for mod, _ in uncached
    )
    names = ", ".join(mod for mod, _ in uncached)
    raise RuntimeError(
        f"Uncached encoder weights: {names}. "
        f"Prefetch with python -c 'import lazy; {cmds}' "
        "or pass --download-weights."
    )


def _manifest_models(
    model_specs: Sequence[str],
    params_by_backend: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Builds canonical resolved model metadata entries for the manifest."""
    entries: list[dict[str, str]] = []
    for spec in model_specs:
        backend, version, params_json = _common.model_identity(
            spec, params_by_backend
        )
        entries.append(
            {
                "spec": spec,
                "backend": backend,
                "version": version,
                "params": params_json,
            }
        )
    return entries


def _check_resume_compatible(
    out: pathlib.Path,
    *,
    manifest_path: pathlib.Path | None = None,
    stage: str,
    commit: str,
    dirty: bool,
    comparison_settings: Mapping[str, Any],
) -> None:
    """Refuses to resume into an output CSV with mismatched settings."""
    mpath = (
        manifest_path
        if manifest_path is not None
        else _common.manifest_path(out)
    )
    if out.exists() and not mpath.exists():
        raise ValueError(
            f"{out} exists without manifest {mpath}: write to a new --out"
        )
    runs = _common.load_manifest(mpath)
    cur = _common._canonical_settings(  # noqa: SLF001 - shared helper.
        comparison_settings
    )
    for run in runs:
        raw = run.get("comparison_settings", {})
        diffs = _common._diff_run_keys(  # noqa: SLF001 - shared helper.
            str(run.get("commit", "")),
            bool(run.get("dirty", False)),
            _common._canonical_settings(raw),  # noqa: SLF001 - shared helper.
            commit,
            dirty,
            cur,
        )
        if diffs:
            run_stage = run.get("stage")
            raise ValueError(
                f"{out} manifest run {run.get('run')!r} "
                f"(stage {run_stage!r}) differs in {', '.join(diffs)} "
                f"from stage {stage!r}: refusing to resume"
            )


def _run_stage(
    *,
    stage: str,
    tables: Sequence[str],
    arms: Sequence[str],
    candidate: str | None,
    args: argparse.Namespace,
    params_by_backend: Mapping[str, Mapping[str, Any]],
) -> None:
    """Executes one study stage (``selection`` or ``confirmation``)."""
    backends = [spec.partition(":")[0] for spec in args.models]
    model_entries = _manifest_models(args.models, params_by_backend)
    comparison_settings: dict[str, Any] = {
        "models": model_entries,
        "folds": [int(f) for f in args.folds],
        "context_sizes": [int(c) for c in args.context_sizes],
        "max_test": int(args.max_test),
        "seed": int(args.seed),
        "data_home": args.data_home,
    }
    _common.check_header(args.out, COLUMNS)
    _common.set_gpu_memory_limit(args.gpu_memory_gb)
    setup = _common.setup(*backends, root=ROOT)
    commit = setup["commit"].removesuffix("-dirty")
    dirty = setup["commit"].endswith("-dirty")
    mpath = (
        args.manifest_path
        if args.manifest_path is not None
        else _common.manifest_path(args.out)
    )
    if args.resume:
        _check_resume_compatible(
            args.out,
            manifest_path=mpath,
            stage=stage,
            commit=commit,
            dirty=dirty,
            comparison_settings=comparison_settings,
        )
        done = _existing_keys(args.out, retry_errors=args.retry_errors)
        if args.retry_errors:
            _rewrite_without_errors(args.out)
    else:
        if args.out.exists():
            _check_resume_compatible(
                args.out,
                manifest_path=mpath,
                stage=stage,
                commit=commit,
                dirty=dirty,
                comparison_settings=comparison_settings,
            )
            existing = _budget_study_summary.read_results_csv(args.out)
            if bool((existing["stage"] == stage).any()):
                raise ValueError(
                    f"{args.out} already contains {stage!r} rows; "
                    "pass --resume to continue or choose a new --out"
                )
        done = set()

    expected_arms = (
        [BASELINE, *CANDIDATES]
        if stage == "selection"
        else [BASELINE, str(candidate)]
    )
    start = _common.now()
    run_id = f"{start}-{uuid.uuid4().hex[:8]}"
    manifest: dict[str, Any] = {
        "run": run_id,
        "stage": stage,
        "candidate": candidate,
        "expected_tables": list(tables),
        "expected_arms": expected_arms,
        "commit": commit,
        "dirty": dirty,
        "setup": setup,
        "command": list(sys.argv),
        "comparison_settings": comparison_settings,
        "splits": {},
        "started": start,
        "ended": None,
    }
    _common.save_manifest(manifest, mpath)

    slot_index = 0
    active_model_spec: str | None = None
    for table_name in tables:
        X, y, modalities = _load_multabench_cached(
            table_name, args.data_home, images=not args.no_images
        )
        split_meta: dict[str, Any] = {}
        manifest["splits"][table_name] = split_meta
        table_splits: dict[
            tuple[int, int], tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
        ] = {}
        used_parts: list[np.ndarray[Any, Any]] = []
        needs_preencode = False
        for fold in args.folds:
            for ctx in args.context_sizes:
                train_idx, test_idx = _make_split(
                    len(y),
                    fold,
                    ctx,
                    max_test=args.max_test,
                    seed=args.seed,
                )
                table_splits[(int(fold), int(ctx))] = (train_idx, test_idx)
                used_parts.append(train_idx)
                used_parts.append(test_idx)
                split_meta[f"context_size={ctx},fold={fold}"] = {
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "train_sha256": _indices_sha256(train_idx),
                    "test_sha256": _indices_sha256(test_idx),
                }
                for model_info in model_entries:
                    backend = model_info["backend"]
                    version = model_info["version"]
                    for arm in arms:
                        if arm == "tabular_only":
                            continue
                        key = (
                            stage,
                            table_name,
                            int(fold),
                            int(ctx),
                            backend,
                            version,
                            arm,
                            int(args.seed),
                        )
                        if key not in done:
                            needs_preencode = True

        if needs_preencode and modalities and used_parts:
            used_idx = np.unique(np.concatenate(used_parts))
            _preencode_table_items(X.iloc[used_idx], modalities)

        for fold in args.folds:
            for ctx in args.context_sizes:
                train_idx, test_idx = table_splits[(int(fold), int(ctx))]
                train = (X.iloc[train_idx], y[train_idx])
                test = (X.iloc[test_idx], y[test_idx])
                for model_info in model_entries:
                    spec = model_info["spec"]
                    backend = model_info["backend"]
                    version = model_info["version"]
                    params_json = model_info["params"]
                    if (
                        active_model_spec is not None
                        and active_model_spec != spec
                    ):
                        lazy.clear_model_cache()
                    active_model_spec = spec
                    ordered_arms = _rotated_arms(arms, slot_index)
                    slot_index += 1
                    for arm in ordered_arms:
                        key = (
                            stage,
                            table_name,
                            int(fold),
                            int(ctx),
                            backend,
                            version,
                            arm,
                            int(args.seed),
                        )
                        if key in done:
                            continue
                        row: dict[str, Any] = {
                            "stage": stage,
                            "dataset": table_name,
                            "fold": int(fold),
                            "context_size": int(ctx),
                            "arm": arm,
                            "backend": backend,
                            "version": version,
                            "params": params_json,
                            "seed": int(args.seed),
                            "n_train": int(len(train_idx)),
                            "n_test": int(len(test_idx)),
                            "run": run_id,
                        }
                        with _common.peak_memory() as peaks:
                            row |= _fit_and_score_row(
                                model_spec=spec,
                                params_by_backend=params_by_backend,
                                arm=arm,
                                train=train,
                                test=test,
                                modalities=modalities,
                                seed=args.seed,
                            )
                        row |= peaks
                        _common.append(
                            {col: row.get(col) for col in COLUMNS}, args.out
                        )
                        done.add(key)
        _common.save_manifest(manifest, mpath)

    manifest["ended"] = _common.now()
    _common.save_manifest(manifest, mpath)


class _FixedEmbeddingEncoder(encoders.BaseEncoder):
    """Offline encoder returning a fixed-width embedding from object items."""

    modality = "text"

    def __init__(
        self, width: int = 256, *, batch_size: int = 64, cache: bool = False
    ) -> None:
        self.width = width
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        return int(self.width)

    def _encode(self, items: Any) -> np.ndarray[Any, Any]:
        rows = [np.asarray(item, dtype=np.float64).ravel() for item in items]
        return np.stack(rows, axis=0)


class _ZScoredImageEncoder(encoders.BaseEncoder):
    """Offline image encoder that z-scores each image, removing brightness."""

    modality = "image"

    def __init__(
        self, width: int = 16, *, batch_size: int = 64, cache: bool = False
    ) -> None:
        self.width = width
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        return int(self.width)

    def _encode(self, items: Any) -> np.ndarray[Any, Any]:
        out = np.empty((len(items), self.width), dtype=np.float64)
        for idx, img in enumerate(items):
            arr = np.asarray(img, dtype=np.float64).ravel()
            std = float(arr.std())
            normed = (arr - float(arr.mean())) / (std if std > 0.0 else 1.0)
            out[idx] = normed[: self.width]
        return out


def _probe_r2(
    X_train: pd.DataFrame,
    y_train: np.ndarray[Any, Any],
    X_test: pd.DataFrame,
    y_test: np.ndarray[Any, Any],
) -> float:
    """Fits Ridge regression on transformed features and returns test R2."""
    X_tr = X_train.to_numpy(dtype=np.float64, copy=True)
    X_te = X_test.to_numpy(dtype=np.float64, copy=True)
    col_mean = np.nanmean(X_tr, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    tr_bad = ~np.isfinite(X_tr)
    te_bad = ~np.isfinite(X_te)
    if bool(tr_bad.any()):
        X_tr[tr_bad] = np.take(col_mean, np.nonzero(tr_bad)[1])
    if bool(te_bad.any()):
        X_te[te_bad] = np.take(col_mean, np.nonzero(te_bad)[1])
    col_std = X_tr.std(axis=0)
    col_std = np.where(col_std > 0.0, col_std, 1.0)
    X_tr = (X_tr - col_mean) / col_std
    X_te = (X_te - col_mean) / col_std
    reg = linear_model.Ridge(alpha=1.0)
    reg.fit(X_tr, y_train)
    pred = reg.predict(X_te)
    return float(sk_metrics.r2_score(y_test, pred))


def _check_low_variance_signal(
    arms: Sequence[str],
    *,
    n_train: int = 512,
    n_test: int = 256,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Signal lives in a low-variance direction in standardized space.

    Constructs a 256-dim embedding of 254 noise columns plus two strongly
    correlated columns ``pair_base +/- 0.14 * pair_diff`` whose difference
    carries the target signal (variance ~0.04 after column standardization,
    below the top 120 principal components).
    """
    rng = np.random.default_rng(seed + 101)
    n_total = n_train + n_test
    dim = 256
    pair_base = rng.normal(size=n_total)
    pair_diff = rng.normal(size=n_total)
    noise_cols = rng.normal(size=(n_total, dim - 2))
    emb = np.column_stack(
        [
            noise_cols,
            pair_base + 0.14 * pair_diff,
            pair_base - 0.14 * pair_diff,
        ]
    )
    y = pair_diff + 0.05 * rng.normal(size=n_total)

    X = pd.DataFrame({f"tab_{i}": rng.normal(size=n_total) for i in range(8)})
    X["emb"] = pd.Series(list(emb), dtype=object)
    X_tr, X_te = X.iloc[:n_train], X.iloc[n_train:]
    y_tr, y_te = y[:n_train], y[n_train:]

    results: list[dict[str, Any]] = []
    for arm in arms:
        tab = build_tabularizer(
            arm,
            {"emb": _FixedEmbeddingEncoder(width=dim)},
            n_context=n_train,
            seed=seed,
        )
        Z_tr = tab.fit_transform(X_tr, y_tr)
        Z_te = tab.transform(X_te)
        r2 = _probe_r2(Z_tr, y_tr, Z_te, y_te)
        results.append(
            {
                "check": "low_variance_embedding_signal",
                "arm": arm,
                "r2": r2,
                "kept_signal": bool(r2 >= 0.5),
                "n_features": int(Z_tr.shape[1]),
                "details": {
                    "pair_diff_scale": 0.14,
                    "n_noise_cols": dim - 2,
                },
            }
        )
    return results


def _check_correlated_noise(
    arms: Sequence[str],
    *,
    n_train: int = 256,
    n_test: int = 256,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Strong correlated embedding noise competes with narrow signal table."""
    rng = np.random.default_rng(seed + 202)
    n_total = n_train + n_test
    n_tab = 8
    X_tab = rng.normal(size=(n_total, n_tab))
    weights = np.array([2.0, -2.0, 1.5, -1.5, 0.0, 0.0, 0.0, 0.0])
    y = X_tab @ weights + 0.1 * rng.normal(size=n_total)

    dim = 512
    n_factors = 30
    factors = rng.normal(size=(n_total, n_factors))
    loadings = rng.normal(size=(n_factors, dim)) * (3.0 / math.sqrt(n_factors))
    emb = factors @ loadings + 0.5 * rng.normal(size=(n_total, dim))

    X = pd.DataFrame({f"tab_{i}": X_tab[:, i] for i in range(n_tab)})
    X["emb"] = pd.Series(list(emb), dtype=object)
    X_tr, X_te = X.iloc[:n_train], X.iloc[n_train:]
    y_tr, y_te = y[:n_train], y[n_train:]

    results: list[dict[str, Any]] = []
    for arm in arms:
        tab = build_tabularizer(
            arm,
            {"emb": _FixedEmbeddingEncoder(width=dim)},
            n_context=n_train,
            seed=seed,
        )
        Z_tr = tab.fit_transform(X_tr, y_tr)
        Z_te = tab.transform(X_te)
        r2 = _probe_r2(Z_tr, y_tr, Z_te, y_te)
        signal_cols = {f"remainder__tab_{i}" for i in range(4)}
        kept_cols = sorted(signal_cols.intersection(Z_tr.columns))
        results.append(
            {
                "check": "correlated_noise",
                "arm": arm,
                "r2": r2,
                "kept_signal": bool(r2 >= 0.9),
                "n_features": int(Z_tr.shape[1]),
                "details": {
                    "n_signal_raw_kept": len(kept_cols),
                    "signal_raw_kept": kept_cols,
                },
            }
        )
    return results


def _check_brightness_removed(
    arms: Sequence[str],
    *,
    n_train: int = 256,
    n_test: int = 256,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Z-scored image encoder drops brightness; statistics block keeps it."""
    rng = np.random.default_rng(seed + 303)
    n_total = n_train + n_test
    log_scale = rng.uniform(-1.5, 1.5, size=n_total)
    scales = np.exp(log_scale)
    patterns = rng.uniform(0.2, 1.0, size=(n_total, 16, 16, 3)).astype(
        np.float32
    )
    images = [
        (patterns[i] * float(scales[i])).astype(np.float32)
        for i in range(n_total)
    ]
    y = log_scale + 0.05 * rng.normal(size=n_total)

    X = pd.DataFrame({"img": pd.Series(images, dtype=object)})
    X_tr, X_te = X.iloc[:n_train], X.iloc[n_train:]
    y_tr, y_te = y[:n_train], y[n_train:]

    no_stats_tab = lazy.Tabularizer(
        {"img": _ZScoredImageEncoder(width=16)},
        statistics=False,
        random_state=seed,
    )
    no_stats_r2 = _probe_r2(
        no_stats_tab.fit_transform(X_tr, y_tr),
        y_tr,
        no_stats_tab.transform(X_te),
        y_te,
    )

    results: list[dict[str, Any]] = []
    for arm in arms:
        tab = build_tabularizer(
            arm,
            {"img": _ZScoredImageEncoder(width=16)},
            n_context=n_train,
            seed=seed,
        )
        Z_tr = tab.fit_transform(X_tr, y_tr)
        Z_te = tab.transform(X_te)
        r2 = _probe_r2(Z_tr, y_tr, Z_te, y_te)
        stats_cols = int(
            sum(1 for origin in tab.origins_ if origin[0] == "statistics")
        )
        results.append(
            {
                "check": "brightness_removed_by_scaling",
                "arm": arm,
                "r2": r2,
                "kept_signal": bool(r2 >= 0.8),
                "n_features": int(Z_tr.shape[1]),
                "details": {
                    "statistics_cols": stats_cols,
                    "no_statistics_r2": round(no_stats_r2, 4),
                },
            }
        )
    return results


def run_synthetic_checks(
    candidates: Sequence[str] = CANDIDATES,
    *,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Runs the three offline synthetic checks on ``default`` + candidates."""
    arms: list[str] = [BASELINE]
    for cand in candidates:
        if cand not in arms:
            arms.append(cand)
    out: list[dict[str, Any]] = []
    out.extend(_check_low_variance_signal(arms, seed=seed))
    out.extend(_check_correlated_noise(arms, seed=seed))
    out.extend(_check_brightness_removed(arms, seed=seed))
    return out


def _dry_run(
    tables: Sequence[str],
    arms: Sequence[str],
    args: argparse.Namespace,
) -> None:
    """Validates cached tables, splits, and Tabularizer builders offline."""
    failures: list[str] = []
    total_rows = 0
    for table_name in tables:
        try:
            X, y, modalities = _load_multabench_cached(
                table_name, args.data_home, images=not args.no_images
            )
            n_tab = X.shape[1] - len(modalities)
            columns = _build_column_encoders(modalities)
            for ctx in args.context_sizes:
                for fold in args.folds:
                    train_idx, test_idx = _make_split(
                        len(y),
                        fold,
                        ctx,
                        max_test=args.max_test,
                        seed=args.seed,
                    )
                    for arm in arms:
                        if arm != "tabular_only":
                            build_tabularizer(
                                arm,
                                columns,
                                n_context=len(train_idx),
                                seed=args.seed,
                            )
                    total_rows += len(args.models) * len(arms)
            print(
                f"OK {table_name}: rows={len(y)} table_cols={n_tab} "
                f"modalities={dict(modalities)}",
                flush=True,
            )
        except Exception as error:  # noqa: BLE001 - report every table issue.
            failures.append(f"{table_name}: {error}")
            print(f"FAIL {table_name}: {error}", flush=True)
    print(
        f"Dry-run complete: {len(tables) - len(failures)}/{len(tables)} "
        f"tables ok, {len(failures)} failed, {total_rows} planned run rows "
        "(0 weights loaded).",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


def _parser() -> argparse.ArgumentParser:
    """Builds the CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--stage",
        choices=("selection", "confirmation", "auto", "synthetic"),
        default="selection",
    )
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--manifest-path", type=pathlib.Path, default=None)
    parser.add_argument("--synthetic-out", type=pathlib.Path, default=None)
    parser.add_argument("--synthetic-report", type=pathlib.Path, default=None)
    parser.add_argument(
        "--candidate",
        choices=CANDIDATES,
        default=None,
        help="winning candidate for --stage confirmation",
    )
    parser.add_argument(
        "--candidates",
        nargs="+",
        choices=CANDIDATES,
        default=list(CANDIDATES),
        help="candidates for --stage synthetic",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="backend or backend:version",
    )
    parser.add_argument(
        "--param",
        action="append",
        type=_common.parse_param,
        default=[],
        help="backend.name=value override; may repeat",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        choices=range(6),
        default=list(DEFAULT_FOLDS),
    )
    parser.add_argument(
        "--context-sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_CONTEXT_SIZES),
    )
    parser.add_argument("--max-test", type=int, default=DEFAULT_MAX_TEST)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--data-home", default=None)
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--download-weights", action="store_true")
    parser.add_argument("--gpu-memory-gb", type=float, default=14.0)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Runs the pre-registered Tabularizer feature-budget study."""
    args = _parser().parse_args(argv)
    if args.stage == "synthetic":
        results = run_synthetic_checks(args.candidates, seed=args.seed)
        if args.synthetic_out is not None:
            args.synthetic_out.write_text(
                json.dumps(results, indent=2) + "\n", encoding="utf-8"
            )
        summary = _budget_study_summary.StudySummary(
            selection=None, confirmation=None, has_manifest=False
        )
        print(
            _budget_study_summary.format_markdown_report(
                summary, synthetic_results=results
            ),
            end="",
        )
        return

    if args.summarize:
        if args.out is None:
            raise ValueError("--summarize requires --out")
        synth: list[dict[str, Any]] | None = None
        if args.synthetic_report is not None:
            synth = json.loads(
                args.synthetic_report.read_text(encoding="utf-8")
            )
        summary = _budget_study_summary.summarize_csv(
            args.out,
            manifest_path=args.manifest_path,
            candidate=args.candidate,
        )
        print(
            _budget_study_summary.format_markdown_report(
                summary, synthetic_results=synth
            ),
            end="",
        )
        return

    if args.stage == "confirmation" and args.candidate is None:
        raise ValueError("--stage confirmation requires --candidate")

    ref_arms = () if args.no_reference else REFERENCE_ARMS
    if args.dry_run:
        if args.stage == "confirmation":
            tables = CONFIRMATION_TABLES
            arms = (BASELINE, str(args.candidate), *ref_arms)
        elif args.stage == "auto":
            tables = (*SELECTION_TABLES, *CONFIRMATION_TABLES)
            arms = (BASELINE, *CANDIDATES, *ref_arms)
        else:
            tables = SELECTION_TABLES
            arms = (BASELINE, *CANDIDATES, *ref_arms)
        _dry_run(tables, arms, args)
        return

    if args.out is None:
        raise ValueError(
            "--out is required unless --dry-run or --stage synthetic"
        )

    backends = [spec.partition(":")[0] for spec in args.models]
    params_by_backend = _common.collect_params(args.param, backends)
    _common.check_backends(
        args.models,
        params_by_backend,
        task="regression",
        check_weights=True,
        download_weights=args.download_weights,
    )
    _check_encoder_caches(download_weights=args.download_weights)

    if args.stage in ("selection", "auto"):
        sel_arms = (BASELINE, *CANDIDATES, *ref_arms)
        _run_stage(
            stage="selection",
            tables=SELECTION_TABLES,
            arms=sel_arms,
            candidate=None,
            args=args,
            params_by_backend=params_by_backend,
        )
        summary = _budget_study_summary.summarize_csv(
            args.out, manifest_path=args.manifest_path
        )
        print(
            _budget_study_summary.format_markdown_report(summary),
            end="",
            flush=True,
        )
        if args.stage == "selection":
            return
        sel = summary.selection
        if sel is None or sel.selected_candidate is None:
            return
        winner = sel.selected_candidate
    else:
        winner = str(args.candidate)
        if args.out.exists():
            existing_summary = _budget_study_summary.summarize_csv(
                args.out, manifest_path=args.manifest_path
            )
            if existing_summary.selection is not None:
                sel = existing_summary.selection
                if sel.selected_candidate is None:
                    raise ValueError(
                        f"{args.out} holds a selection stage with decision "
                        f"{sel.decision!r} (no winning candidate); refusing "
                        f"to run confirmation for {winner!r}"
                    )
                if sel.selected_candidate != winner:
                    raise ValueError(
                        f"{args.out} holds a finished selection whose winner "
                        f"is {sel.selected_candidate!r}, not {winner!r}; "
                        "refusing to run confirmation"
                    )

    conf_arms = (BASELINE, winner, *ref_arms)
    _run_stage(
        stage="confirmation",
        tables=CONFIRMATION_TABLES,
        arms=conf_arms,
        candidate=winner,
        args=args,
        params_by_backend=params_by_backend,
    )
    synth_results = run_synthetic_checks([winner], seed=args.seed)
    final_summary = _budget_study_summary.summarize_csv(
        args.out, manifest_path=args.manifest_path, candidate=winner
    )
    print(
        _budget_study_summary.format_markdown_report(
            final_summary, synthetic_results=synth_results
        ),
        end="",
        flush=True,
    )


if __name__ == "__main__":
    main()
