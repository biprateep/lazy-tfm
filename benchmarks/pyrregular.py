# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
r"""PYRREGULAR ``Resample`` and irregular time-series encoders benchmark.

Pre-committed comparison rule (updated before any benchmark result exists):

* **Primary score:** multi-class Brier score (:func:`lazy.metrics.brier_score`,
  lower is better), scaled as ``BSS_d(a) = 1 - Brier_d(a) / Brier_d(no_series)``
  and paired difference ``dBSS_d = BSS_d(linear) - BSS_d(bin)`` per differing
  dataset and pretrained network. Positive ``dBSS_d`` favors ``"linear"``.
* **Baseline (``no_series``):** training class frequencies scored with
  ``lazy.metrics.summarize_classes(..., unseen="floor")`` (no model, seed, or
  GPU, because TabPFN rejects a constant column). Datasets with missing or
  non-positive baseline Brier are excluded from ``dBSS`` and listed by name.
* **Ties and grid-length exclusions:** before fitting ``Resample`` arms, both
  ``Resample("bin")`` and ``Resample("linear")`` run on train and test. If both
  fail (for example ``max_length=16,384`` on 100 Hz ``pamap2``), the dataset is
  recorded as ``status="excluded"`` and listed by name. If both produce
  identical resampled arrays (expected on gap-free step-index UEA/UCR sets,
  ~18 of 34), each network runs once with ``status="tie"`` and ties are
  excluded from the CI, win rate, and ratios. Both counts are printed.
* **Timing and memory fairness:** ``Pretrained`` runs with ``cache=False``,
  ``lazy.clear_model_cache()`` runs before every arm, one discarded warmup fit
  runs before each timed ``Resample`` arm, and method order alternates across
  ``(dataset, network, seed)``. Time and GPU memory ratios use the geometric
  mean of per-dataset ratios so datasets have equal weight.
* **Default-change criterion:** pair strictly on
  ``(dataset, network, backend, version, params, seed)`` before averaging.
  Datasets that fail to load (``load_error``) are listed by name and force
  ``"no_conclusion"`` until loaded or omitted via ``--datasets``. Pairs where
  both ``"bin"`` and ``"linear"`` fail are listed with both errors, left out
  of paired averages, and do not block; one-sided failures still block.
  Keep ``Resample(method="bin")`` unless ALL hold: (1) zero ``load_error``
  datasets and zero one-sided failed/unpaired pairs, (2) at least 5 differing
  paired datasets (else ``"no_conclusion"``), (3) mean ``dBSS > 0`` with 95%
  paired bootstrap CI (10,000 resamples, seed 0) strictly above 0, (4) wins
  (``dBSS_d > 0``) on strictly more than 50% of differing datasets,
  (5) geometric mean fit+score runtime ratio ``< 2.0x``, and (6) geometric mean
  peak GPU memory ratio ``< 1.5x`` (unmeasured ``NaN`` gives
  ``"no_conclusion"``). ``classical`` arms do not affect the decision and can
  run via ``--arms classical``.
* **Install and smoke run:**
  ``uv sync --extra tabpfn --extra encoders --extra tfc-t0 --extra tirex``
  (omit ``tirex`` via ``--networks`` if absent). Run a small real dataset
  first::

      python benchmarks/pyrregular.py --dry-run
      python benchmarks/pyrregular.py --out smoke.csv --datasets abf \\
          --n-train 30 --n-test 20 --seeds 0 --networks chronos-t5-tiny \\
          --models tabpfn:v3.5-fast
      python benchmarks/pyrregular.py --out pyrregular.csv
      python benchmarks/pyrregular.py --summarize pyrregular.csv

* **Licences:** ``geolife_supervised`` uses the Microsoft Research License
  Agreement (non-commercial research only); ``unknown`` entries are not
  permission to use or redistribute data.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import gc
import pathlib
import sys
import time
import traceback
from typing import Any
import uuid

import _common
import _pyrregular_summary
import numpy as np
import pandas as pd

import lazy
from lazy import _pyrregular
from lazy import datasets
from lazy import metrics
from lazy import time as lazy_time

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATASETS: tuple[str, ...] = tuple(sorted(_pyrregular.DATASETS))
METHODS: tuple[str, ...] = ("bin", "linear")
PRETRAINED_NETWORKS: tuple[str, ...] = tuple(
    sorted(lazy_time.Pretrained.recipes)
)
CLASSICAL_ARMS = (
    "classical_statistics",
    "classical_power_spectrum",
    "classical_cross_channel",
)
SPLIT_SEED = 42
SCORE_COLS = (
    "log_loss",
    "brier",
    "accuracy",
    "balanced_accuracy",
    "ece",
    "n_classes",
)
KEY_COLUMNS = _pyrregular_summary.KEY_COLUMNS
COLUMNS = (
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
    "status",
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


def summarize(
    csv_path: pathlib.Path,
    *,
    n_boot: int = _pyrregular_summary.BOOTSTRAP_RESAMPLES,
    seed: int = _pyrregular_summary.BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Delegates to :func:`_pyrregular_summary.summarize`."""
    return _pyrregular_summary.summarize(csv_path, n_boot=n_boot, seed=seed)


def _cap_split(
    X_tr: pd.DataFrame,
    y_tr: Any,
    X_te: pd.DataFrame,
    y_te: Any,
    n_train: int | None,
    n_test: int | None,
) -> tuple[pd.DataFrame, Any, pd.DataFrame, Any, np.ndarray, np.ndarray]:
    """Applies deterministic stratified caps via ``_common.draw_classes``."""
    tr = _common.draw_classes(
        np.arange(len(y_tr)), np.asarray(y_tr), n_train, SPLIT_SEED
    )
    te = _common.draw_classes(
        np.arange(len(y_te)), np.asarray(y_te), n_test, SPLIT_SEED + 1
    )
    return (
        X_tr.iloc[tr].reset_index(drop=True),
        y_tr[tr],
        X_te.iloc[te].reset_index(drop=True),
        y_te[te],
        tr,
        te,
    )


def _dry_run(args: argparse.Namespace) -> None:
    """Prints offline size, post-cap row, and memory estimates."""
    nets = args.networks if "resample" in args.arms else []
    max_w = max(
        (lazy_time.Pretrained.recipes[n].states for n in nets), default=0
    )
    n_res = len(args.methods) * len(nets)
    n_ms = len(args.models) * len(args.seeds)
    n_cls = (int("classical" in args.arms) * 2 + n_res) * n_ms
    n_cc = int("classical" in args.arms) * n_ms
    tot_b = tot_s = tot_fits = 0
    max_mib = 0.0
    print(
        f"PYRREGULAR dry-run: {_pyrregular.REPO_ID}@{_pyrregular.REVISION[:12]}"
    )
    print(
        f"{'dataset':35s} {'size':>9s} {'rows':>6s} {'cap':>5s}"
        f" {'ch':>3s} {'ch*cap':>8s} {'tbl_MiB':>8s} {'CC':>4s} license"
    )
    for name in args.datasets:
        t = _pyrregular.DATASETS[name]
        capped = args.n_train is not None or args.n_test is not None
        cap = (
            min(
                t.n_rows,
                (args.n_train or t.n_rows) + (args.n_test or t.n_rows),
            )
            if capped
            else t.n_rows
        )
        ch_s = cap * t.n_channels
        mib = ch_s * max_w * 8 / 2**20
        cc = 2 <= t.n_channels <= args.max_cross_channel
        tot_b += t.size_bytes
        tot_s += ch_s
        tot_fits += n_cls + (n_cc if cc else 0)
        max_mib = max(max_mib, mib)
        print(
            f"{name:35s} {t.size_bytes / 1e6:6.2f} MB {t.n_rows:6d}"
            f" {cap:5d} {t.n_channels:3d} {ch_s:8d} {mib:8.1f}"
            f" {'yes' if cc else 'skip':>4s} {t.license}"
        )
    print(
        f"Total ({len(args.datasets)} datasets): {_common.format_bytes(tot_b)}"
    )
    print(
        f"Post-cap channel-series: {tot_s:,} | Max raw float64 table: "
        f"{max_mib:.1f} MiB | Upper-bound fits (before ties/exclusions): "
        f"{tot_fits:,}"
    )
    print(
        "Notes: pamap2 (100 Hz) may exceed Resample max_length=16,384; "
        f"CrossChannel skips >{args.max_cross_channel} ch; taxi has 121k rows."
    )
    print(
        "Suggested first GPU run: python benchmarks/pyrregular.py --out "
        "smoke.csv --datasets abf --n-train 30 --n-test 20 --seeds 0 "
        "--networks chronos-t5-tiny --models tabpfn:v3.5-fast"
    )


def _analytical_baseline(y_tr: Any, y_te: Any) -> dict[str, Any]:
    """Scores test labels with training class frequencies (no model or GPU)."""
    classes = (
        np.asarray(y_tr.categories)
        if isinstance(y_tr, pd.Categorical)
        else np.unique(np.asarray(y_tr))
    )
    cnt = (
        pd.Series(np.asarray(y_tr))
        .value_counts()
        .reindex(classes, fill_value=0)
        .to_numpy(dtype=np.float64)
    )
    p1 = (
        cnt / cnt.sum()
        if cnt.sum() > 0
        else np.full(len(classes), 1 / len(classes))
    )
    probs = np.broadcast_to(p1, (len(y_te), len(classes)))
    ordered = bool(getattr(getattr(y_te, "dtype", None), "ordered", False))
    tbl = metrics.summarize_classes(
        y_te, probs, classes, ordered=ordered, unseen="floor"
    )
    out = {c: float(tbl[c].iloc[0]) for c in SCORE_COLS[:-1]}
    return {
        **out,
        "n_classes": int(tbl["n_classes"].iloc[0]),
        "fit_seconds": 0.0,
        "score_seconds": 0.0,
        "n_features": 0,
    }


def _arrays_equal(
    left: Sequence[np.ndarray | None], right: Sequence[np.ndarray | None]
) -> bool:
    """Checks exact equality (including NaNs and None) of resampled lists."""
    return len(left) == len(right) and all(
        (a is b)
        if (a is None or b is None)
        else np.array_equal(a, b, equal_nan=True)
        for a, b in zip(left, right, strict=True)
    )


def _precheck_resample(
    X_tr: pd.DataFrame, X_te: pd.DataFrame
) -> tuple[bool, str | None]:
    """Compares ``bin`` and ``linear`` resampled arrays across train+test."""
    res: dict[str, tuple[list[Any], list[Any]]] = {}
    errs: dict[str, str] = {}
    for method in METHODS:
        try:
            rs = lazy_time.Resample(method=method).fit(X_tr["series"])
            res[method] = (
                rs.transform(X_tr["series"]),
                rs.transform(X_te["series"]),
            )
        except Exception as err:  # noqa: BLE001 - record exclusion reason.
            errs[method] = _common.message(err)
    if len(errs) == 2:
        return False, errs["bin"]
    if errs:
        return False, None
    return (
        _arrays_equal(res["bin"][0], res["linear"][0])
        and _arrays_equal(res["bin"][1], res["linear"][1]),
        None,
    )


def _emit(
    out: pathlib.Path,
    done: set[tuple[Any, ...]],
    key: tuple[Any, ...] | None,
    base: Mapping[str, Any],
    **fields: Any,
) -> None:
    """Appends one schema-aligned row and marks ``key`` completed."""
    row: dict[str, Any] = {col: None for col in COLUMNS}
    row.update(base)
    row.update(fields)
    _common.append({col: row.get(col) for col in COLUMNS}, out)
    if key is not None:
        done.add(key)


def _load_completed_keys(
    out: pathlib.Path, *, retry_errors: bool
) -> tuple[set[tuple[Any, ...]], int]:
    """Returns completed keys in ``out`` and prior error row count."""
    if not out.exists():
        return set(), 0
    done: set[tuple[Any, ...]] = set()
    n_err = 0
    for rec in pd.read_csv(out).to_dict(orient="records"):
        status = str(rec.get("status", ""))
        ver = "" if pd.isna(rec.get("version")) else str(rec.get("version"))
        pj = "{}" if pd.isna(rec.get("params")) else str(rec.get("params"))
        key = (
            str(rec.get("dataset", "")),
            str(rec.get("arm", "")),
            str(rec.get("backend", "")),
            ver,
            pj,
            int(rec.get("seed", 0)),
        )
        if status == "error":
            n_err += 1
            if not retry_errors:
                done.add(key)
        elif status in ("ok", "tie", "skipped", "excluded"):
            done.add(key)
    return done, n_err


def _build_pipeline(
    arm_group: str,
    arm: str,
    method: str,
    net: str,
    model_spec: str,
    params: Mapping[str, Mapping[str, Any]],
    *,
    n_columns: int | None,
    seed: int,
) -> Any:
    """Constructs an unfitted Tabularizer + classifier pipeline."""
    clf = _common.make_model(model_spec, params, seed, task="classification")
    enc_map = {
        "classical_statistics": lazy_time.Statistics,
        "classical_power_spectrum": lazy_time.PowerSpectrum,
        "classical_cross_channel": lazy_time.CrossChannel,
    }
    spec: Any = (
        enc_map[arm]()
        if arm_group == "classical"
        else [
            lazy_time.Resample(method=method),
            lazy_time.Pretrained(model=net, cache=False),
        ]
    )
    tab = lazy.Tabularizer(
        {"series": spec}, n_columns=n_columns, random_state=seed
    )
    return lazy.make_pipeline(tab, clf)


def _run_fitted_arm(
    arm_group: str,
    arm: str,
    method: str,
    net: str,
    spec: str,
    params: Mapping[str, Mapping[str, Any]],
    n_columns: int | None,
    seed: int,
    split: tuple[pd.DataFrame, Any, pd.DataFrame, Any],
    *,
    warmup: bool,
    ok_status: str = "ok",
) -> dict[str, Any]:
    """Clears cache, warms up if asked, times fit+score, and logs errors."""
    X_tr, y_tr, X_te, y_te = split
    lazy.clear_model_cache()
    peaks: dict[str, float] = {}
    try:
        if warmup:
            idx = _common.draw_classes(
                np.arange(len(y_tr)),
                np.asarray(y_tr),
                min(8, len(y_tr)),
                SPLIT_SEED,
            )
            wp = _build_pipeline(
                arm_group,
                arm,
                method,
                net,
                spec,
                params,
                n_columns=n_columns,
                seed=seed,
            )
            wp.fit(X_tr.iloc[idx], y_tr[idx])
            wp.predict_proba(X_tr.iloc[idx[: min(2, len(idx))]])
            del wp
            gc.collect()
        with _common.peak_memory() as peaks:
            pipe = _build_pipeline(
                arm_group,
                arm,
                method,
                net,
                spec,
                params,
                n_columns=n_columns,
                seed=seed,
            )
            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            t1 = time.perf_counter()
            scores = _common.score_classes(pipe, X_te, y_te)
            t2 = time.perf_counter()
            n_feat = int(getattr(pipe, "_final_estimator", pipe).n_features_in_)
            del pipe
        return {
            "status": ok_status,
            **scores,
            "fit_seconds": t1 - t0,
            "score_seconds": t2 - t1,
            "n_features": n_feat,
            **peaks,
        }
    except Exception as err:  # noqa: BLE001 - benchmark records failure.
        traceback.print_exc()
        return {"status": "error", "error": _common.message(err), **peaks}


def _arm_meta(
    arm: str, group: str, method: str = "", net: str = ""
) -> dict[str, str]:
    """Compact identifier fields for an emitted row."""
    return {"arm": arm, "arm_group": group, "method": method, "network": net}


def _run_classical(
    sb: Mapping[str, Any],
    n_ch: int,
    spec: str,
    params: Mapping[str, Mapping[str, Any]],
    args: argparse.Namespace,
    split: tuple[pd.DataFrame, Any, pd.DataFrame, Any],
    out: pathlib.Path,
    done: set[tuple[Any, ...]],
) -> None:
    """Runs classical arms, skipping ``CrossChannel`` outside channel caps."""
    for arm in CLASSICAL_ARMS:
        key = (
            sb["dataset"],
            arm,
            sb["backend"],
            sb["version"],
            sb["params"],
            sb["seed"],
        )
        if key in done:
            continue
        meta = _arm_meta(arm, "classical")
        if arm == "classical_cross_channel" and not (
            2 <= n_ch <= args.max_cross_channel
        ):
            msg = f"n_channels={n_ch} outside [2, {args.max_cross_channel}]"
            _emit(out, done, key, sb, **meta, status="skipped", error=msg)
            continue
        res = _run_fitted_arm(
            "classical",
            arm,
            "",
            "",
            spec,
            params,
            args.n_columns,
            sb["seed"],
            split,
            warmup=False,
        )
        _emit(out, done, key, sb, **meta, **res)


def _run_resample_net(
    sb: Mapping[str, Any],
    net: str,
    order: Sequence[str],
    is_tie: bool,
    excl: str | None,
    spec: str,
    params: Mapping[str, Mapping[str, Any]],
    args: argparse.Namespace,
    split: tuple[pd.DataFrame, Any, pd.DataFrame, Any],
    out: pathlib.Path,
    done: set[tuple[Any, ...]],
) -> None:
    """Runs one ``(dataset, model, seed, network)`` pair with tie handling."""

    def _key(m: str) -> tuple[Any, ...]:
        return (
            sb["dataset"],
            f"resample_{m}:{net}",
            sb["backend"],
            sb["version"],
            sb["params"],
            sb["seed"],
        )

    if excl is not None:
        for m in order:
            k = _key(m)
            if k not in done:
                _emit(
                    out,
                    done,
                    k,
                    sb,
                    **_arm_meta(f"resample_{m}:{net}", "resample", m, net),
                    status="excluded",
                    error=excl,
                )
        return
    if is_tie and len(order) == 2:
        kb, kl = _key("bin"), _key("linear")
        if kb in done and kl in done:
            return
        res = _run_fitted_arm(
            "resample",
            f"resample_bin:{net}",
            "bin",
            net,
            spec,
            params,
            args.n_columns,
            sb["seed"],
            split,
            warmup=True,
            ok_status="tie",
        )
        lin = (
            {"status": "error", "error": res["error"]}
            if res["status"] == "error"
            else {
                "status": "tie",
                **{c: res[c] for c in SCORE_COLS},
                "n_features": res["n_features"],
            }
        )
        if kb not in done:
            _emit(
                out,
                done,
                kb,
                sb,
                **_arm_meta(f"resample_bin:{net}", "resample", "bin", net),
                **res,
            )
        if kl not in done:
            _emit(
                out,
                done,
                kl,
                sb,
                **_arm_meta(
                    f"resample_linear:{net}", "resample", "linear", net
                ),
                **lin,
            )
        return
    for m in order:
        k = _key(m)
        if k not in done:
            res = _run_fitted_arm(
                "resample",
                f"resample_{m}:{net}",
                m,
                net,
                spec,
                params,
                args.n_columns,
                sb["seed"],
                split,
                warmup=True,
            )
            _emit(
                out,
                done,
                k,
                sb,
                **_arm_meta(f"resample_{m}:{net}", "resample", m, net),
                **res,
            )


def _run_dataset(
    name: str,
    ds_idx: int,
    args: argparse.Namespace,
    params: Mapping[str, Mapping[str, Any]],
    out: pathlib.Path,
    done: set[tuple[Any, ...]],
    manifest: dict[str, Any],
    mpath: pathlib.Path,
    run_id: str,
) -> None:
    """Loads one dataset, checks ties/exclusions, and executes all arms."""
    n_ch = _pyrregular.DATASETS[name].n_channels
    try:
        tr_ds, te_ds = datasets.load_dataset(
            f"pyrregular/{name}", split=True, data_home=args.data_home
        )
        X_tr, y_tr, X_te, y_te, tr_pos, te_pos = _cap_split(
            tr_ds.X, tr_ds.y, te_ds.X, te_ds.y, args.n_train, args.n_test
        )
    except Exception as err:  # noqa: BLE001 - record load failure.
        traceback.print_exc()
        msg = _common.message(err)
        for spec in args.models:
            bk, ver, pj = _common.model_identity(spec, params)
            for sd in args.seeds:
                _emit(
                    out,
                    done,
                    None,
                    {
                        "dataset": name,
                        "backend": bk,
                        "version": ver,
                        "params": pj,
                        "n_columns": args.n_columns,
                        "seed": sd,
                        "n_channels": n_ch,
                        "run": run_id,
                    },
                    **_arm_meta("load_dataset", "load_error"),
                    status="error",
                    error=msg,
                )
        return
    split = (X_tr, y_tr, X_te, y_te)
    is_tie, excl = (
        _precheck_resample(X_tr, X_te)
        if "resample" in args.arms
        else (False, None)
    )
    manifest["datasets"][name] = {
        "n_train": len(y_tr),
        "n_test": len(y_te),
        "train_sha256": _common.digest(tr_pos),
        "test_sha256": _common.digest(te_pos),
        "is_resample_tie": is_tie,
        "excluded_reason": excl,
    }
    _common.save_manifest(manifest, mpath)
    ds_base = {
        "dataset": name,
        "n_columns": args.n_columns,
        "n_train": len(y_tr),
        "n_test": len(y_te),
        "n_channels": n_ch,
        "run": run_id,
    }
    if "no_series" in args.arms:
        k0 = (name, "no_series", "analytical", "", "{}", 0)
        if k0 not in done:
            _emit(
                out,
                done,
                k0,
                ds_base,
                **_arm_meta("no_series", "no_series"),
                backend="analytical",
                version="",
                params="{}",
                seed=0,
                status="ok",
                **_analytical_baseline(y_tr, y_te),
            )
    for spec in args.models:
        bk, ver, pj = _common.model_identity(spec, params)
        for sd_idx, sd in enumerate(args.seeds):
            sb = {
                **ds_base,
                "backend": bk,
                "version": ver,
                "params": pj,
                "seed": sd,
            }
            if "classical" in args.arms:
                _run_classical(sb, n_ch, spec, params, args, split, out, done)
            if "resample" in args.arms:
                for net_idx, net in enumerate(args.networks):
                    order = list(args.methods)
                    if len(order) == 2 and (ds_idx + net_idx + sd_idx) % 2 == 1:
                        order.reverse()
                    _run_resample_net(
                        sb,
                        net,
                        order,
                        is_tie,
                        excl,
                        spec,
                        params,
                        args,
                        split,
                        out,
                        done,
                    )


def _redact_data_home(cmd: Sequence[str]) -> list[str]:
    """Replaces ``--data-home`` path values so manifests omit local paths."""
    redacted = list(cmd)
    for i, tok in enumerate(redacted):
        if tok == "--data-home" and i + 1 < len(redacted):
            redacted[i + 1] = "<redacted>"
        elif tok.startswith("--data-home="):
            redacted[i] = "--data-home=<redacted>"
    return redacted


def _run_benchmark(
    args: argparse.Namespace, argv: Sequence[str] | None
) -> None:
    """Runs preflight checks, validates manifest, and executes all datasets."""
    out: pathlib.Path = args.out
    backends = [spec.partition(":")[0] for spec in args.models]
    params = _common.collect_params(args.param, backends)
    if "resample" in args.arms:
        _common.check_time_networks(
            args.networks,
            check_weights=True,
            download_weights=args.download_weights,
        )
    if "classical" in args.arms or "resample" in args.arms:
        _common.check_backends(
            args.models,
            params,
            task="classification",
            check_weights=True,
            download_weights=args.download_weights,
        )
    _common.check_header(out, COLUMNS)
    _common.set_gpu_memory_limit(args.gpu_memory_gb)
    setup = _common.setup(*backends, root=ROOT)
    commit = setup["commit"].removesuffix("-dirty")
    dirty = setup["commit"].endswith("-dirty")
    cmp_settings = {
        "n_train": args.n_train,
        "n_test": args.n_test,
        "n_columns": args.n_columns,
        "max_cross_channel": args.max_cross_channel,
        "param": params,
        "gpu_memory_gb": args.gpu_memory_gb,
    }
    _common.check_manifest_compatible(
        out, commit=commit, dirty=dirty, settings=cmp_settings
    )
    retry = not args.no_retry_errors
    done, n_err = _load_completed_keys(out, retry_errors=retry)
    print(
        f"Resume state: {len(done)} completed key(s), {n_err} prior error "
        f"row(s) ({'retrying' if retry else 'skipping'})",
        flush=True,
    )
    start = _common.now()
    run_id = f"{start}-{uuid.uuid4().hex[:8]}"
    raw_cmd = [sys.argv[0], *(sys.argv[1:] if argv is None else argv)]
    manifest: dict[str, Any] = {
        "run": run_id,
        "commit": commit,
        "dirty": dirty,
        "setup": setup,
        "command": _redact_data_home(raw_cmd),
        "param": params,
        "data_home_set": args.data_home is not None,
        "comparison_settings": cmp_settings,
        "datasets": {},
        "started": start,
        "ended": None,
    }
    mpath = _common.manifest_path(out)
    _common.save_manifest(manifest, mpath)
    for ds_idx, name in enumerate(args.datasets):
        _run_dataset(
            name, ds_idx, args, params, out, done, manifest, mpath, run_id
        )
    manifest["ended"] = _common.now()
    _common.save_manifest(manifest, mpath)


def _parser() -> argparse.ArgumentParser:
    """Builds the CLI parser."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=pathlib.Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summarize", type=pathlib.Path, default=None)
    p.add_argument(
        "--datasets", nargs="+", choices=DATASETS, default=list(DATASETS)
    )
    p.add_argument(
        "--arms",
        nargs="+",
        choices=("no_series", "classical", "resample"),
        default=["no_series", "classical", "resample"],
    )
    p.add_argument(
        "--methods", nargs="+", choices=METHODS, default=list(METHODS)
    )
    p.add_argument(
        "--networks",
        nargs="+",
        choices=PRETRAINED_NETWORKS,
        default=list(PRETRAINED_NETWORKS),
    )
    p.add_argument("--models", nargs="+", default=["tabpfn"])
    p.add_argument(
        "--param", action="append", type=_common.parse_param, default=[]
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n-columns", type=_common.parse_budget, default=120)
    p.add_argument("--n-train", type=_common.parse_budget, default=1000)
    p.add_argument("--n-test", type=_common.parse_budget, default=1000)
    p.add_argument("--max-cross-channel", type=int, default=20)
    p.add_argument("--gpu-memory-gb", type=float, default=14.0)
    p.add_argument("--data-home", default=None)
    p.add_argument("--no-retry-errors", action="store_true")
    p.add_argument("--download-weights", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for dry-run, benchmark execution, or summarization."""
    args = _parser().parse_args(argv)
    if args.dry_run:
        _dry_run(args)
        return
    if args.summarize is not None:
        summary = summarize(args.summarize)
        _pyrregular_summary.print_summary(summary)
        recs = [g["recommendation"] for g in summary["groups"].values()]
        if not recs or "no_conclusion" in recs:
            sys.exit(2)
        return
    if args.out is None:
        raise SystemExit("--out is required unless --dry-run or --summarize")
    _run_benchmark(args, argv)


if __name__ == "__main__":
    main()
