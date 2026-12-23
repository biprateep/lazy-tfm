# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for ``benchmarks/time_combinations.py`` and its summary."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import pathlib
import sys
from typing import Any

import fakes
from fakes import encoders as fake_encoders
import h5py
import huggingface_hub
import numpy as np
import pandas as pd
import pytest
import tiny_classifiers

import lazy
from lazy import _fev_bench
from lazy import _pyrregular
from lazy import datasets

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "benchmarks"
_IRREGULAR_DATASETS: frozenset[str] = frozenset(
    {
        "abf",
        "animals",
        "dodger_loop_day",
        "dodger_loop_game",
        "dodger_loop_weekend",
        "garment",
        "ldfpa",
        "melbourne_pedestrian",
        "mimic3",
        "physionet2012",
        "physionet2019",
        "vehicles",
    }
)


@pytest.fixture(name="bench")
def _bench(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Loads ``benchmarks/time_combinations.py`` as an isolated module."""
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    spec = importlib.util.spec_from_file_location(
        "time_combinations_module", BENCHMARKS / "time_combinations.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def _write_h5_payload(
    path: pathlib.Path,
    *,
    irregular: bool,
    n_train: int = 18,
    n_test: int = 12,
    n_channels: int = 2,
    n_classes: int = 3,
    seed: int = 0,
) -> bytes:
    """Writes a synthetic PYRREGULAR HDF5 file for offline tests."""
    rng = np.random.default_rng(seed)
    n_ts = n_train + n_test
    max_steps = 16
    time_vals = (
        np.array(
            [
                0.0,
                0.2,
                0.9,
                1.1,
                2.8,
                3.0,
                4.5,
                4.9,
                6.2,
                6.8,
                8.4,
                9.1,
                10.5,
                12.0,
                13.2,
                15.7,
            ],
            dtype=np.float64,
        )
        if irregular
        else np.arange(max_steps, dtype=np.float64)
    )
    ts_idx: list[int] = []
    sig_idx: list[int] = []
    t_idx: list[int] = []
    data: list[float] = []
    for i in range(n_ts):
        length = 8 + (i % 5)
        chosen = (
            sorted(rng.choice(max_steps, size=length, replace=False).tolist())
            if irregular
            else list(range(length))
        )
        for ch in range(n_channels):
            for ti in chosen:
                ts_idx.append(i)
                sig_idx.append(ch)
                t_idx.append(ti)
                data.append(float(rng.normal() + 0.8 * (i % n_classes)))
    coords = np.array([ts_idx, sig_idx, t_idx], dtype=np.int64)
    targets = np.array([i % n_classes for i in range(n_ts)], dtype=np.int64)
    splits = np.array(["train"] * n_train + ["test"] * n_test)
    signals = np.array([f"c{c}" for c in range(n_channels)])
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("data", data=np.asarray(data, dtype=np.float64))
        handle.create_dataset("coords", data=coords)
        handle.attrs["__shape"] = np.array(
            [n_ts, n_channels, len(time_vals)], dtype=np.int64
        )
        handle.create_dataset(
            "dims", data=np.array(["ts_id", "signal_id", "time_id"], dtype="S")
        )
        for name, vals in (
            ("ts_id", np.arange(n_ts, dtype=np.int64)),
            ("signal_id", signals),
            ("time_id", time_vals),
            ("class_default", targets),
            ("split_default", splits),
        ):
            if vals.dtype.kind == "U":
                handle.attrs[f"__{name}/type"] = "U"
                handle.create_dataset(
                    f"coords_xarray/{name}", data=vals.astype("S")
                )
            else:
                handle.attrs[f"__{name}/type"] = vals.dtype.kind
                handle.create_dataset(f"coords_xarray/{name}", data=vals)
            handle.create_dataset(
                f"coords_xarray_dims/{name}",
                data=np.array([name], dtype="S"),
            )
    return path.read_bytes()


def _install_pyrregular_payloads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    payloads: dict[str, bytes],
) -> None:
    """Serves synthetic HDF5 payloads through patched Hub downloads."""
    by_hub: dict[str, bytes] = {}
    for name, payload in payloads.items():
        tbl = _pyrregular.DATASETS[name]
        digest = hashlib.sha256(payload).hexdigest()
        patched = dataclasses.replace(tbl, sha256=digest)
        monkeypatch.setitem(_pyrregular.DATASETS, name, patched)
        key = f"{_pyrregular.PREFIX}{name}"
        monkeypatch.setitem(
            datasets._REGISTRY,
            key,
            dataclasses.replace(datasets._REGISTRY[key], pyrregular=patched),
        )
        by_hub[tbl.hub_path] = payload

    def _download(**kwargs: object) -> str:
        rel = str(kwargs["filename"])
        dest = pathlib.Path(str(kwargs["local_dir"])) / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(by_hub[rel])
        return str(dest)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _download)
    monkeypatch.setenv("LAZY_DATA_HOME", str(tmp_path / "home"))


def _write_manifest(
    csv_path: pathlib.Path,
    *,
    commit: str = "abc1234",
    dirty: bool = False,
    settings: dict[str, Any] | None = None,
) -> None:
    """Writes a minimal compatible manifest JSON beside ``csv_path``."""
    cfg = {
        "reducer": "pca",
        "candidate_columns": 32,
        "standalone_columns": 120,
        "max_stats_columns": None,
        "mantis_pooling": "mean",
        "minirocket_kernels": 10000,
        "max_cross_channel": 20,
        "n_train": 1000,
        "n_test": 1000,
        "plasticc_n_train": 2000,
        "plasticc_n_test": 1000,
        "fev_n_train": 512,
        "context_length": 512,
    }
    if settings:
        cfg.update(settings)
    mpath = csv_path.with_name(csv_path.name + ".manifest.json")
    payload = {
        "runs": [
            {
                "run": "r0",
                "commit": commit,
                "dirty": dirty,
                "comparison_settings": cfg,
            }
        ]
    }
    mpath.write_text(json.dumps(payload), encoding="utf-8")


def _cls_rows(
    bench: Any,
    *,
    dataset_names: list[str] | tuple[str, ...] | None = None,
    seeds: tuple[int, ...] = (0, 1, 2),
    cand_deltas: dict[str, float] | None = None,
    tiny_ds_boost: dict[str, float] | None = None,
    tabicl_deltas: dict[str, float] | None = None,
    include_tabicl: bool = True,
    after_resample_drop: float = 0.0,
) -> list[dict[str, Any]]:
    """Constructs synthetic PYRREGULAR CSV rows with exact known dBSS."""
    if dataset_names is None:
        dataset_names = bench.PYRREGULAR_DATASETS
    if cand_deltas is None:
        cand_deltas = {}
    if tiny_ds_boost is None:
        tiny_ds_boost = {}
    if tabicl_deltas is None:
        tabicl_deltas = {}
    rows: list[dict[str, Any]] = []
    for di, ds in enumerate(dataset_names):
        is_tiny = di < 2
        n_test = 10 if is_tiny else 50
        n_ch = 1 if di % 3 == 0 else (3 if di % 3 == 1 else 10)
        is_irr = ds in _IRREGULAR_DATASETS
        med_len = 32.0 if di % 3 == 0 else (128.0 if di % 3 == 1 else 300.0)
        base_brier = 0.5
        stats_bss = 0.5
        base_row = {col: None for col in bench.COLUMNS}
        base_row.update(
            {
                "suite": "pyrregular",
                "dataset": ds,
                "source": ds,
                "target": "",
                "reducer": "pca",
                "candidate_columns": 32,
                "max_stats_columns": None,
                "n_train": 100,
                "n_test": n_test,
                "n_channels": n_ch,
                "is_irregular": is_irr,
                "median_length": med_len,
                "status": "ok",
                "fit_seconds": 1.0,
                "score_seconds": 0.5,
                "peak_gpu_mib": 100.0,
                "peak_rss_mib": 500.0,
                "run": "r0",
            }
        )
        rows.append(
            {
                **base_row,
                "arm": "no_series",
                "arm_group": "baseline",
                "backend": "analytical",
                "version": "",
                "params": "{}",
                "seed": 0,
                "brier": base_brier,
            }
        )
        backends = [("tabpfn", "v3.5")]
        if include_tabicl:
            backends.append(("tabicl", "v2"))
        for bk, ver in backends:
            for sd in seeds:
                jitter = 0.0005 * (sd - 1)
                rows.append(
                    {
                        **base_row,
                        "arm": "stats",
                        "arm_group": "reference",
                        "backend": bk,
                        "version": ver,
                        "params": "{}",
                        "seed": sd,
                        "brier": base_brier * (1.0 - (stats_bss + jitter)),
                    }
                )
                for arm in (
                    "+classical",
                    "+minirocket",
                    "+t5-tiny",
                    "+bolt-small",
                    "+chronos-2",
                    "+mantis",
                    "+noise",
                    "stats_120",
                    "mantis_only",
                    "minirocket_only",
                    "+bolt-small-after-resample",
                ):
                    if bk == "tabpfn":
                        delta = cand_deltas.get(arm, 0.0)
                        if is_tiny and arm in tiny_ds_boost:
                            delta += tiny_ds_boost[arm]
                        if arm == "+bolt-small-after-resample" and is_irr:
                            delta = (
                                cand_deltas.get("+bolt-small", 0.0)
                                - after_resample_drop
                            )
                        elif arm == "+bolt-small-after-resample":
                            delta = cand_deltas.get("+bolt-small", 0.0)
                    else:
                        delta = tabicl_deltas.get(
                            arm, cand_deltas.get(arm, 0.0)
                        )
                    # Small dataset spread so bootstrap CIs are well-formed.
                    ds_noise = 0.001 * ((di % 5) - 2)
                    bss = stats_bss + delta + ds_noise + jitter
                    rows.append(
                        {
                            **base_row,
                            "arm": arm,
                            "arm_group": bench._arm_group(arm),
                            "backend": bk,
                            "version": ver,
                            "params": "{}",
                            "seed": sd,
                            "brier": base_brier * (1.0 - bss),
                        }
                    )
    return rows


def _reg_rows(
    bench: Any,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    plasticc_crps_mult: dict[str, float | dict[int, float]] | None = None,
    fev_crps_mult: dict[str, float] | None = None,
    excluded_fev: set[str] | frozenset[str] = frozenset(),
    drop_plasticc: bool = False,
    drop_fev: set[str] | frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Constructs synthetic complete PLAsTiCC and fev-bench regression rows."""
    if plasticc_crps_mult is None:
        plasticc_crps_mult = {}
    if fev_crps_mult is None:
        fev_crps_mult = {}
    all_arms = (
        "stats",
        "+classical",
        "+minirocket",
        "+t5-tiny",
        "+bolt-small",
        "+chronos-2",
        "+mantis",
    )
    rows: list[dict[str, Any]] = []

    def _make(
        ds: str,
        src: str,
        target: str,
        arm: str,
        sd: int,
        status: str,
        crps: float | None,
    ) -> dict[str, Any]:
        row = {col: None for col in bench.COLUMNS}
        row.update(
            {
                "suite": "regression",
                "dataset": ds,
                "source": src,
                "target": target,
                "arm": arm,
                "arm_group": bench._arm_group(arm),
                "backend": "tabpfn",
                "version": "v3.5",
                "params": "{}",
                "seed": sd,
                "status": status,
                "crps": crps,
                "run": "r0",
            }
        )
        return row

    if not drop_plasticc:
        for sd in seeds:
            for arm in all_arms:
                spec = plasticc_crps_mult.get(arm, 1.0)
                mult = spec[sd] if isinstance(spec, dict) else float(spec)
                rows.append(
                    _make(
                        "plasticc_ddf",
                        "plasticc_ddf",
                        "true_z",
                        arm,
                        sd,
                        "ok",
                        mult,
                    )
                )
    for si, slug in enumerate(bench.FEV_DATASETS):
        ds = f"fev_bench/{slug}"
        if ds in drop_fev or slug in drop_fev:
            continue
        src = _fev_bench.DATASETS[slug].source
        target = _fev_bench.DATASETS[slug].targets[0]
        is_excl = ds in excluded_fev or slug in excluded_fev
        for sd in seeds:
            for arm in all_arms:
                if is_excl:
                    rows.append(
                        _make(ds, src, target, arm, sd, "excluded", None)
                    )
                else:
                    mult = fev_crps_mult.get(arm, 1.0)
                    spread = 1.0 + 0.002 * ((si % 5) - 2)
                    rows.append(
                        _make(ds, src, target, arm, sd, "ok", mult * spread)
                    )
    return rows


def test_registry_and_dry_run(
    bench: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    assert len(bench.PYRREGULAR_DATASETS) == 31
    assert len(bench.FEV_DATASETS) == 35
    assert len(bench.REGRESSION_DATASETS) == 36
    assert len(bench.ALL_ARMS) == 13
    for excluded in ("geolife_supervised", "insect_wingbeat", "pamap2"):
        assert excluded not in bench.PYRREGULAR_DATASETS
    for suite in ("pyrregular", "regression", "all"):
        assert bench.main(["--dry-run", "--suite", suite]) == 0
        out = capsys.readouterr().out
        assert "time_combinations dry-run:" in out
        assert "dry-run fits:" in out
        assert "0 failed" in out


def test_minirocket_kernels_leakage_and_edge_cases(bench: Any) -> None:
    kernels = bench._canonical_minirocket_kernels()
    assert kernels.shape == (84, 9)
    np.testing.assert_allclose(kernels.sum(axis=1), 0.0, atol=1e-6)
    assert ((kernels == 2.0).sum(axis=1) == 3).all()
    assert ((kernels == -1.0).sum(axis=1) == 6).all()

    rng = np.random.default_rng(7)
    # Variable lengths, NaNs, all-NaN channel, short L=3, multivariate C=3.
    X_tr = [
        rng.normal(size=(24, 3)),
        rng.normal(size=(15, 3)),
        rng.normal(size=(3, 3)),
    ]
    X_tr[0][5, 1] = np.nan
    X_tr[1][:, 2] = np.nan
    X_te_a = [rng.normal(size=(18, 3)), rng.normal(size=(5, 3))]
    X_te_b = [arr * 1000.0 for arr in X_te_a]

    enc1 = bench._MiniRocketEncoder(num_kernels=336, random_state=11)
    Z_tr1 = enc1.fit_transform(X_tr)
    biases1: list[np.ndarray[Any, Any]] = []
    for dil in enc1.biases_:
        for b in dil:
            biases1.append(b.copy())
    Z_te1 = enc1.transform(X_te_a)

    enc2 = bench._MiniRocketEncoder(num_kernels=336, random_state=11)
    Z_tr2 = enc2.fit_transform(X_tr)
    biases2: list[np.ndarray[Any, Any]] = []
    for dil in enc2.biases_:
        for b in dil:
            biases2.append(b.copy())
    _ = enc2.transform(X_te_b)

    assert Z_tr1.shape[0] == 3 and Z_te1.shape[0] == 2
    assert Z_tr1.shape[1] == Z_te1.shape[1]
    assert np.isfinite(Z_tr1).all() and np.isfinite(Z_te1).all()
    assert (Z_tr1 >= 0.0).all() and (Z_tr1 <= 1.0).all()
    np.testing.assert_array_equal(Z_tr1, Z_tr2)
    for b1, b2 in zip(biases1, biases2, strict=True):
        np.testing.assert_array_equal(b1, b2)

    # Univariate C=1 and C=12 smoke check.
    for n_ch in (1, 12):
        items = [rng.normal(size=(14, n_ch)) for _ in range(4)]
        enc = bench._MiniRocketEncoder(num_kernels=168, random_state=3)
        out = enc.fit_transform(items)
        assert out.shape[0] == 4 and np.isfinite(out).all()


def test_multichannel_mantis_and_noise_encoder(
    bench: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    fake_encoders.install(monkeypatch, tmp_path / "weights")
    monkeypatch.setattr(lazy, "is_cached", lambda *a, **kw: True)
    rng = np.random.default_rng(5)

    # 1-D and 2-D arrays with an all-NaN channel in one row.
    s1 = [rng.normal(size=(20,)) for _ in range(3)]
    m_mean = bench._MultiChannelMantis(pooling="mean")
    out1 = m_mean.fit_transform(s1)
    assert out1.shape == (3, 258) and np.isfinite(out1).all()

    s2 = [rng.normal(size=(20, 2)) for _ in range(3)]
    s2[1][:, 1] = np.nan
    m_sp = bench._MultiChannelMantis(pooling="spatial", n_bins=4, n_groups=8)
    out2 = m_sp.fit_transform(s2)
    assert out2.shape == (3, 2 * (4 * 8 + 2)) and np.isfinite(out2).all()

    # Noise encoder: deterministic and independent train vs test draws.
    n1 = bench._NoiseEncoder(n_features=16, seed=9)
    tr1 = n1.fit_transform(s1)
    te1 = n1.transform(s1)
    n2 = bench._NoiseEncoder(n_features=16, seed=9)
    tr2 = n2.fit_transform(s1)
    te2 = n2.transform(s1)
    assert tr1.shape == (3, 16) and tr1.dtype == np.float64
    np.testing.assert_array_equal(tr1, tr2)
    np.testing.assert_array_equal(te1, te2)
    assert not np.array_equal(tr1, te1)


def test_dual_view_raw_vs_post_resample_statistics(
    bench: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    tabpfn_dir = tmp_path / "tabpfn"
    tabpfn_dir.mkdir()
    tiny_classifiers.install_tabpfn(monkeypatch, tabpfn_dir)
    fake_encoders.install(monkeypatch, tmp_path / "weights")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(lazy, "is_cached", lambda *a, **kw: True)

    _install_pyrregular_payloads(
        monkeypatch,
        tmp_path,
        {
            "abf": _write_h5_payload(
                tmp_path / "abf.h5", irregular=True, n_channels=2
            )
        },
    )
    tr_ds, te_ds = datasets.load_dataset("pyrregular/abf", split=True)
    kw = {
        "needs_resample": True,
        "n_channels": 2,
        "model_spec": "tabpfn:v3.5",
        "params": {},
        "task": "classification",
        "seed": 0,
        "reducer": "pca",
        "candidate_columns": 2,
        "standalone_columns": 10,
        "max_stats_columns": None,
        "mantis_pooling": "mean",
        "minirocket_kernels": 168,
        "max_cross_channel": 20,
    }
    p_stats, s_stats = bench._build_pipeline("stats", ("series",), **kw)
    p_bolt, s_bolt = bench._build_pipeline("+bolt-small", ("series",), **kw)
    p_after, s_after = bench._build_pipeline(
        "+bolt-small-after-resample", ("series",), **kw
    )
    p_noise, s_noise = bench._build_pipeline("+noise", ("series",), **kw)

    z_stats = p_stats.steps[0][1].fit_transform(
        bench._prepare_views(tr_ds.X, ("series",), s_stats), tr_ds.y
    )
    z_bolt = p_bolt.steps[0][1].fit_transform(
        bench._prepare_views(tr_ds.X, ("series",), s_bolt), tr_ds.y
    )
    z_after = p_after.steps[0][1].fit_transform(
        bench._prepare_views(tr_ds.X, ("series",), s_after), tr_ds.y
    )
    z_noise = p_noise.steps[0][1].fit_transform(
        bench._prepare_views(tr_ds.X, ("series",), s_noise), tr_ds.y
    )
    stats_cols = [c for c in z_stats.columns if "statistics" in c]
    bolt_stats_cols = [c for c in z_bolt.columns if "statistics" in c]
    after_stats_cols = [c for c in z_after.columns if "statistics" in c]
    assert z_bolt.shape[1] == z_stats.shape[1] + 2
    assert z_noise.shape[1] == z_stats.shape[1] + 2
    np.testing.assert_allclose(
        z_stats[stats_cols].to_numpy(dtype=np.float64),
        z_bolt[bolt_stats_cols].to_numpy(dtype=np.float64),
        equal_nan=True,
    )
    assert len(after_stats_cols) != len(stats_cols) or not np.allclose(
        z_stats[stats_cols].to_numpy(dtype=np.float64),
        z_after[after_stats_cols].to_numpy(dtype=np.float64),
        equal_nan=True,
    )
    assert len(te_ds.X) == 12


def test_end_to_end_pyrregular_and_resume_and_regression(
    bench: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    tabpfn_dir = tmp_path / "tabpfn"
    tabpfn_dir.mkdir()
    tiny_classifiers.install_tabpfn(monkeypatch, tabpfn_dir)
    fake_encoders.install(monkeypatch, tmp_path / "weights")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(lazy, "is_cached", lambda *a, **kw: True)

    _install_pyrregular_payloads(
        monkeypatch,
        tmp_path,
        {
            "abf": _write_h5_payload(
                tmp_path / "abf.h5", irregular=True, n_channels=2, seed=0
            ),
            "taxi": _write_h5_payload(
                tmp_path / "taxi.h5", irregular=False, n_channels=1, seed=1
            ),
        },
    )
    out_cls = tmp_path / "cls.csv"
    rc = bench.main(
        [
            "--out",
            str(out_cls),
            "--datasets",
            "abf",
            "taxi",
            "--arms",
            "no_series",
            "stats",
            "stats_120",
            "+noise",
            "+classical",
            "+minirocket",
            "+bolt-small",
            "+mantis",
            "+bolt-small-after-resample",
            "--seeds",
            "0",
            "--candidate-columns",
            "4",
            "--standalone-columns",
            "8",
            "--minirocket-kernels",
            "168",
        ]
    )
    assert rc == 0
    df = pd.read_csv(out_cls)
    assert list(df.columns) == list(bench.COLUMNS)
    assert (df["status"] == "ok").all()
    assert np.isfinite(df["brier"]).all()
    # Re-running without --resume refuses an existing output CSV.
    n_before = len(df)
    cls_argv = [
        "--out",
        str(out_cls),
        "--datasets",
        "abf",
        "taxi",
        "--arms",
        "no_series",
        "stats",
        "stats_120",
        "+noise",
        "+classical",
        "+minirocket",
        "+bolt-small",
        "+mantis",
        "+bolt-small-after-resample",
        "--seeds",
        "0",
        "--candidate-columns",
        "4",
        "--standalone-columns",
        "8",
        "--minirocket-kernels",
        "168",
    ]
    with pytest.raises(ValueError, match="--resume"):
        bench.main(cls_argv)
    # Re-running with --resume skips every already-completed key.
    assert bench.main([*cls_argv, "--resume"]) == 0
    assert len(pd.read_csv(out_cls)) == n_before

    # Regression suite check with tiny fake regressor.
    fakes.install("tabpfn", monkeypatch)
    fake_encoders.install(monkeypatch, tmp_path / "weights")
    monkeypatch.setattr(lazy, "is_cached", lambda *a, **kw: True)
    rng = np.random.default_rng(19)
    pl_rows = 24
    pl_data = {"hostgal_photoz": rng.normal(size=pl_rows)}
    for band in ("u", "g", "r", "i", "z", "y"):
        pl_data[f"flux_{band}"] = [rng.normal(size=20) for _ in range(pl_rows)]
    pl_ds = datasets.Dataset(
        X=pd.DataFrame(pl_data),
        y=rng.uniform(0.1, 2.0, size=pl_rows),
        modalities={
            f"flux_{b}": "time" for b in ("u", "g", "r", "i", "z", "y")
        },
        name="plasticc_ddf",
        target="true_z",
        description="synthetic plasticc",
        source="synthetic",
        license="CC BY 4.0",
        url="https://example.org/plasticc",
    )
    fev_slug = sorted(_fev_bench.DATASETS)[0]
    fev_task = _fev_bench.DATASETS[fev_slug]
    fev_tr = datasets.Dataset(
        X=pd.DataFrame(
            {
                "target_last_value": rng.normal(size=18),
                "series": [rng.normal(size=(24, 2)) for _ in range(18)],
            }
        ),
        y=rng.normal(size=18),
        modalities={"series": "time"},
        name=f"fev_bench/{fev_slug}",
        target=fev_task.targets[0],
        description="synthetic fev train",
        source=fev_task.source,
        license="other",
        url="https://example.org/fev",
    )
    fev_te = datasets.Dataset(
        X=pd.DataFrame(
            {
                "target_last_value": rng.normal(size=6),
                "series": [rng.normal(size=(24, 2)) for _ in range(6)],
            }
        ),
        y=rng.normal(size=6),
        modalities={"series": "time"},
        name=f"fev_bench/{fev_slug}",
        target=fev_task.targets[0],
        description="synthetic fev test",
        source=fev_task.source,
        license="other",
        url="https://example.org/fev",
    )

    def _fake_load(name: str, **kwargs: Any) -> Any:
        if name == "plasticc_ddf":
            return pl_ds
        if name == f"fev_bench/{fev_slug}":
            return fev_tr, fev_te
        raise AssertionError(f"unexpected dataset {name}")

    monkeypatch.setattr(datasets, "load_dataset", _fake_load)
    out_reg = tmp_path / "reg.csv"
    rc_reg = bench.main(
        [
            "--out",
            str(out_reg),
            "--datasets",
            "plasticc_ddf",
            f"fev_bench/{fev_slug}",
            "--arms",
            "no_series",
            "stats",
            "+noise",
            "+minirocket",
            "+mantis",
            "+bolt-small",
            "+bolt-small-after-resample",
            "--seeds",
            "0",
            "--plasticc-n-train",
            "12",
            "--plasticc-n-test",
            "6",
            "--candidate-columns",
            "4",
            "--minirocket-kernels",
            "168",
        ]
    )
    assert rc_reg == 0
    reg_df = pd.read_csv(out_reg)
    assert "no_series" not in set(reg_df["arm"])
    skipped_after = reg_df.loc[reg_df["arm"] == "+bolt-small-after-resample"]
    assert (skipped_after["status"] == "skipped").all()
    ok_reg = reg_df.loc[reg_df["status"] == "ok"]
    assert len(ok_reg) == 10
    assert np.isfinite(ok_reg["crps"]).all()


def test_summary_verdicts_splits_diagnostic_and_regression_disagreement(
    bench: Any,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    p_reg_ok = tmp_path / "reg_ok.csv"
    pd.DataFrame(_reg_rows(bench)).to_csv(p_reg_ok, index=False)
    _write_manifest(p_reg_ok)

    # 1. Network adds cleanly -> run_layers_and_pooling_for_winning_networks.
    p_adds = tmp_path / "adds.csv"
    pd.DataFrame(
        _cls_rows(
            bench,
            cand_deltas={"+bolt-small": 0.04, "+classical": 0.002},
            after_resample_drop=0.025,
        )
    ).to_csv(p_adds, index=False)
    _write_manifest(p_adds)
    res_adds = bench.summarize([p_adds, p_reg_ok], n_boot=500, seed=0)
    assert (
        res_adds["classification"]["candidates"]["+bolt-small"]["verdict"]
        == "adds"
    )
    assert (
        res_adds["classification"]["candidates"]["+classical"]["verdict"]
        == "does_not_add"
    )
    assert (
        res_adds["next_step"] == "run_layers_and_pooling_for_winning_networks"
    )
    assert res_adds["winners"] == ["+bolt-small"]
    assert res_adds["classification"]["n_irregular"] == 12
    assert res_adds["classification"]["n_regular"] == 19
    assert (
        res_adds["classification"]["after_resample_diagnostic"]["n_datasets"]
        == 12
    )
    assert (
        res_adds["classification"]["after_resample_diagnostic"]["n_irregular"]
        == 12
    )
    assert res_adds["classification"]["after_resample_diagnostic"][
        "tabularizer_pre_resample_followup"
    ]
    splits = res_adds["classification"]["candidates"]["+bolt-small"]["splits"]
    assert set(splits["by_irregularity"]) == {"irregular", "regular_tie"}
    assert splits["by_irregularity"]["irregular"]["n_datasets"] == 12
    assert splits["by_irregularity"]["regular_tie"]["n_datasets"] == 19
    assert set(splits["by_channels"]) == {"1", "2-4", "5+"}
    assert set(splits["by_length"]) == {"<64", "64-255", ">=256"}
    bench._time_combinations_summary.print_summary(res_adds)
    stdout = capsys.readouterr().out
    assert "irregular=12" in stdout
    assert "pre_vs_post_resample (irregular): n=12" in stdout

    # 2. Only classical adds -> propose_stats_plus_classical_default.
    p_cls = tmp_path / "cls_win.csv"
    pd.DataFrame(_cls_rows(bench, cand_deltas={"+minirocket": 0.03})).to_csv(
        p_cls, index=False
    )
    _write_manifest(p_cls)
    res_cls = bench.summarize([p_cls, p_reg_ok], n_boot=500, seed=0)
    assert res_cls["next_step"] == "propose_stats_plus_classical_default"
    assert res_cls["winners"] == ["+minirocket"]

    # 3. Missing TabICL -> undecided even with huge positive primary gain.
    p_notab = tmp_path / "notab.csv"
    pd.DataFrame(
        _cls_rows(bench, cand_deltas={"+mantis": 0.05}, include_tabicl=False)
    ).to_csv(p_notab, index=False)
    _write_manifest(p_notab)
    res_notab = bench.summarize([p_notab, p_reg_ok], n_boot=500, seed=0)
    cand_m = res_notab["classification"]["candidates"]["+mantis"]
    assert cand_m["verdict"] == "undecided"
    assert any("tabicl check missing" in r for r in cand_m["reasons"])

    # 4. Tiny-test outlier drives gain -> n_test>=30 fails -> undecided.
    p_tiny = tmp_path / "tiny.csv"
    pd.DataFrame(
        _cls_rows(
            bench,
            cand_deltas={"+chronos-2": 0.0},
            tiny_ds_boost={"+chronos-2": 0.4},
        )
    ).to_csv(p_tiny, index=False)
    _write_manifest(p_tiny)
    res_tiny = bench.summarize([p_tiny, p_reg_ok], n_boot=500, seed=0)
    assert (
        res_tiny["classification"]["candidates"]["+chronos-2"]["verdict"]
        == "undecided"
    )

    # 5. All 6 do not add -> propose_statistics_default (with complete reg).
    p_none = tmp_path / "none.csv"
    pd.DataFrame(_cls_rows(bench, cand_deltas={})).to_csv(p_none, index=False)
    _write_manifest(p_none)
    res_none = bench.summarize([p_none, p_reg_ok], n_boot=500, seed=0)
    assert res_none["next_step"] == "propose_statistics_default"

    # 6. Regression disagrees (fev-bench cluster CI upper < 0 vs does_not_add).
    p_reg_dis = tmp_path / "reg_dis.csv"
    pd.DataFrame(_reg_rows(bench, fev_crps_mult={"+bolt-small": 0.8})).to_csv(
        p_reg_dis, index=False
    )
    _write_manifest(p_reg_dis)
    res_dis = bench.summarize([p_none, p_reg_dis], n_boot=500, seed=0)
    assert res_dis["regression_disagrees"] is True
    assert res_dis["next_step"] == "defer_to_maintainer_regression_disagreement"

    # 7. Mixed manifests refused.
    p_bad = tmp_path / "bad.csv"
    pd.DataFrame(_cls_rows(bench, cand_deltas={})).to_csv(p_bad, index=False)
    _write_manifest(p_bad, settings={"reducer": "pls"})
    with pytest.raises(ValueError, match="mixed settings"):
        bench.summarize([p_none, p_bad], n_boot=100, seed=0)


def test_summary_completeness_requirements_and_plasticc_rule(
    bench: Any, tmp_path: pathlib.Path
) -> None:
    p_reg_ok = tmp_path / "reg_ok.csv"
    pd.DataFrame(_reg_rows(bench)).to_csv(p_reg_ok, index=False)
    _write_manifest(p_reg_ok)

    def _run(
        cls_rows: list[dict[str, Any]],
        reg_path: pathlib.Path | None = p_reg_ok,
        tag: str = "case",
    ) -> dict[str, Any]:
        p_cls = tmp_path / f"{tag}.csv"
        pd.DataFrame(cls_rows).to_csv(p_cls, index=False)
        _write_manifest(p_cls)
        paths = [p_cls] if reg_path is None else [p_cls, reg_path]
        return bench.summarize(paths, n_boot=300, seed=0)

    # Row 1: 6 of 31 datasets -> undecided, missing datasets named.
    r1 = _run(
        _cls_rows(
            bench,
            dataset_names=bench.PYRREGULAR_DATASETS[:6],
            cand_deltas={"+mantis": 0.03},
        ),
        tag="r1_6ds",
    )
    m1 = r1["classification"]["candidates"]["+mantis"]
    assert m1["verdict"] == "undecided"
    assert len(m1["completeness"]["missing_datasets"]) == 25
    assert any("missing 25 dataset(s)" in s for s in m1["reasons"])
    assert r1["next_step"] == "undecided"

    # Row 2: 1 seed of 3 -> undecided.
    r2 = _run(
        _cls_rows(bench, seeds=(0,), cand_deltas={"+mantis": 0.03}),
        tag="r2_1seed",
    )
    m2 = r2["classification"]["candidates"]["+mantis"]
    assert m2["verdict"] == "undecided"
    assert m2["completeness"]["missing_seeds"] == [1, 2]
    assert r2["next_step"] == "undecided"

    # Row 3: 8 datasets where both +mantis and stats failed -> undecided.
    rows3 = _cls_rows(bench, cand_deltas={"+mantis": 0.03})
    fail8 = set(bench.PYRREGULAR_DATASETS[:8])
    for row in rows3:
        if (
            row["backend"] == "tabpfn"
            and row["dataset"] in fail8
            and row["arm"] in ("+mantis", "stats")
        ):
            row["status"] = "error"
            row["brier"] = None
            row["error"] = "boom"
    r3 = _run(rows3, tag="r3_both_failed")
    m3 = r3["classification"]["candidates"]["+mantis"]
    assert m3["verdict"] == "undecided"
    assert set(m3["completeness"]["failed_both_datasets"]) == fail8
    assert any("both failed on 8 dataset(s)" in s for s in m3["reasons"])
    assert r3["next_step"] == "undecided"

    # Row 4: 8 datasets missing no_series class frequencies row -> undecided.
    rows4 = [
        row
        for row in _cls_rows(bench, cand_deltas={"+mantis": 0.03})
        if not (row["arm"] == "no_series" and row["dataset"] in fail8)
    ]
    r4 = _run(rows4, tag="r4_no_baseline")
    m4 = r4["classification"]["candidates"]["+mantis"]
    assert m4["verdict"] == "undecided"
    assert set(m4["completeness"]["missing_baselines"]) == fail8
    assert any("missing no_series baseline" in s for s in m4["reasons"])
    assert r4["next_step"] == "undecided"

    # Row 5: TabICL on 1 dataset only -> undecided.
    only_one = bench.PYRREGULAR_DATASETS[0]
    rows5 = [
        row
        for row in _cls_rows(bench, cand_deltas={"+mantis": 0.03})
        if not (row["backend"] == "tabicl" and row["dataset"] != only_one)
    ]
    r5 = _run(rows5, tag="r5_tabicl_1ds")
    m5 = r5["classification"]["candidates"]["+mantis"]
    assert m5["verdict"] == "undecided"
    assert m5["tabicl_check"]["complete"] is False
    assert len(m5["tabicl_check"]["missing_datasets"]) == 30
    assert any("tabicl incomplete" in s for s in m5["reasons"])
    assert r5["next_step"] == "undecided"

    # Row 6: TabICL +mantis failed on 20 datasets -> undecided.
    fail20 = set(bench.PYRREGULAR_DATASETS[:20])
    rows6 = _cls_rows(bench, cand_deltas={"+mantis": 0.03})
    for row in rows6:
        if (
            row["backend"] == "tabicl"
            and row["dataset"] in fail20
            and row["arm"] == "+mantis"
        ):
            row["status"] = "error"
            row["brier"] = None
            row["error"] = "oom"
    r6 = _run(rows6, tag="r6_tabicl_fail20")
    m6 = r6["classification"]["candidates"]["+mantis"]
    assert m6["verdict"] == "undecided"
    assert m6["tabicl_check"]["complete"] is False
    assert set(m6["tabicl_check"]["incomplete_datasets"]) == fail20
    assert any("tabicl incomplete" in s for s in m6["reasons"])
    assert r6["next_step"] == "undecided"

    # Row 7: No regression results -> no next_step (both adds and all-no cases).
    r7_add = _run(
        _cls_rows(bench, cand_deltas={"+mantis": 0.03}),
        reg_path=None,
        tag="r7_noreg_add",
    )
    assert (
        r7_add["classification"]["candidates"]["+mantis"]["verdict"] == "adds"
    )
    assert r7_add["next_step"] == "undecided"
    assert r7_add["next_step_reasons"]

    r7_none = _run(
        _cls_rows(bench, cand_deltas={}), reg_path=None, tag="r7_noreg_none"
    )
    assert r7_none["next_step"] == "undecided"
    assert r7_none["next_step_reasons"]

    # Partial regression: missing PLAsTiCC or 1 fev-bench task -> undecided;
    # cleanly excluded fev-bench tasks still count as complete.
    p_cls_add = tmp_path / "cls_bolt_add.csv"
    pd.DataFrame(_cls_rows(bench, cand_deltas={"+bolt-small": 0.03})).to_csv(
        p_cls_add, index=False
    )
    _write_manifest(p_cls_add)

    p_no_pl = tmp_path / "reg_no_pl.csv"
    pd.DataFrame(_reg_rows(bench, drop_plasticc=True)).to_csv(
        p_no_pl, index=False
    )
    _write_manifest(p_no_pl)
    assert (
        bench.summarize([p_cls_add, p_no_pl], n_boot=200, seed=0)["next_step"]
        == "undecided"
    )

    p_miss_fev = tmp_path / "reg_miss_fev.csv"
    pd.DataFrame(_reg_rows(bench, drop_fev={bench.FEV_DATASETS[0]})).to_csv(
        p_miss_fev, index=False
    )
    _write_manifest(p_miss_fev)
    res_mf = bench.summarize([p_cls_add, p_miss_fev], n_boot=200, seed=0)
    assert res_mf["next_step"] == "undecided"
    assert res_mf["regression"]["complete"] is False

    p_excl_fev = tmp_path / "reg_excl_fev.csv"
    pd.DataFrame(
        _reg_rows(bench, excluded_fev=set(bench.FEV_DATASETS[:2]))
    ).to_csv(p_excl_fev, index=False)
    _write_manifest(p_excl_fev)
    res_ef = bench.summarize([p_cls_add, p_excl_fev], n_boot=200, seed=0)
    assert res_ef["regression"]["complete"] is True
    assert res_ef["next_step"] == "run_layers_and_pooling_for_winning_networks"

    # PLAsTiCC 2% / all-3-seeds disagreement rule.
    p_cls_none = tmp_path / "cls_none_pl.csv"
    pd.DataFrame(_cls_rows(bench, cand_deltas={})).to_csv(
        p_cls_none, index=False
    )
    _write_manifest(p_cls_none)

    p_pl_up3 = tmp_path / "reg_pl_up3.csv"
    pd.DataFrame(
        _reg_rows(bench, plasticc_crps_mult={"+bolt-small": 1.03})
    ).to_csv(p_pl_up3, index=False)
    _write_manifest(p_pl_up3)
    res_up3 = bench.summarize([p_cls_add, p_pl_up3], n_boot=200, seed=0)
    assert res_up3["regression_disagrees"] is True
    assert res_up3["next_step"] == "defer_to_maintainer_regression_disagreement"
    assert any("PLAsTiCC" in r for r in res_up3["disagreement_reasons"])

    p_pl_dn3 = tmp_path / "reg_pl_dn3.csv"
    pd.DataFrame(
        _reg_rows(bench, plasticc_crps_mult={"+bolt-small": 0.97})
    ).to_csv(p_pl_dn3, index=False)
    _write_manifest(p_pl_dn3)
    res_dn3 = bench.summarize([p_cls_none, p_pl_dn3], n_boot=200, seed=0)
    assert res_dn3["regression_disagrees"] is True
    assert res_dn3["next_step"] == "defer_to_maintainer_regression_disagreement"

    p_pl_mix = tmp_path / "reg_pl_mix.csv"
    pd.DataFrame(
        _reg_rows(
            bench,
            plasticc_crps_mult={"+bolt-small": {0: 1.03, 1: 1.03, 2: 1.01}},
        )
    ).to_csv(p_pl_mix, index=False)
    _write_manifest(p_pl_mix)
    res_mix = bench.summarize([p_cls_add, p_pl_mix], n_boot=200, seed=0)
    assert res_mix["regression_disagrees"] is False
    assert res_mix["next_step"] == "run_layers_and_pooling_for_winning_networks"

    p_pl_small = tmp_path / "reg_pl_small.csv"
    pd.DataFrame(
        _reg_rows(bench, plasticc_crps_mult={"+bolt-small": 1.015})
    ).to_csv(p_pl_small, index=False)
    _write_manifest(p_pl_small)
    res_small = bench.summarize([p_cls_add, p_pl_small], n_boot=200, seed=0)
    assert res_small["regression_disagrees"] is False
    assert (
        res_small["next_step"] == "run_layers_and_pooling_for_winning_networks"
    )


def test_as_bool_numbers_strings_and_unknown_values(
    bench: Any, tmp_path: pathlib.Path
) -> None:
    as_bool = bench._time_combinations_summary._as_bool
    for truthy in (
        True,
        np.bool_(True),
        1,
        np.int64(1),
        1.0,
        np.float64(1.0),
        "true",
        " True ",
        "1",
        "1.0",
        "yes",
        "YES",
    ):
        assert as_bool(truthy) is True
    for falsy in (
        False,
        np.bool_(False),
        0,
        np.int64(0),
        0.0,
        -0.0,
        np.float64(0.0),
        "false",
        " False ",
        "0",
        "0.0",
        "no",
        "NO",
    ):
        assert as_bool(falsy) is False
    for invalid in (
        None,
        float("nan"),
        np.nan,
        float("inf"),
        -float("inf"),
        2,
        -1,
        0.5,
        1.5,
        "",
        "maybe",
        "2",
        "nan",
        object(),
    ):
        with pytest.raises(ValueError, match="invalid boolean value"):
            as_bool(invalid)

    p_reg_ok = tmp_path / "reg_ok.csv"
    pd.DataFrame(_reg_rows(bench)).to_csv(p_reg_ok, index=False)
    _write_manifest(p_reg_ok)

    num_rows = _cls_rows(
        bench,
        cand_deltas={"+bolt-small": 0.04},
        after_resample_drop=0.025,
    )
    for row in num_rows:
        row["is_irregular"] = 1.0 if row["is_irregular"] else 0.0
    p_num = tmp_path / "num_irr.csv"
    pd.DataFrame(num_rows).to_csv(p_num, index=False)
    _write_manifest(p_num)
    res_num = bench.summarize([p_num, p_reg_ok], n_boot=300, seed=0)
    assert res_num["classification"]["n_irregular"] == 12
    assert (
        res_num["classification"]["after_resample_diagnostic"]["n_datasets"]
        == 12
    )
    assert res_num["classification"]["after_resample_diagnostic"][
        "tabularizer_pre_resample_followup"
    ]

    bad_str_rows = _cls_rows(bench, cand_deltas={})
    for row in bad_str_rows:
        if row["status"] == "ok" and row["backend"] == "tabpfn":
            row["is_irregular"] = "maybe"
            break
    p_bad_str = tmp_path / "bad_str.csv"
    pd.DataFrame(bad_str_rows).to_csv(p_bad_str, index=False)
    _write_manifest(p_bad_str)
    with pytest.raises(ValueError, match="invalid boolean value"):
        bench.summarize([p_bad_str, p_reg_ok], n_boot=100, seed=0)

    bad_na_rows = _cls_rows(bench, cand_deltas={})
    for row in bad_na_rows:
        if row["status"] == "ok" and row["backend"] == "tabpfn":
            row["is_irregular"] = None
            break
    p_bad_na = tmp_path / "bad_na.csv"
    pd.DataFrame(bad_na_rows).to_csv(p_bad_na, index=False)
    _write_manifest(p_bad_na)
    with pytest.raises(ValueError, match="invalid boolean value"):
        bench.summarize([p_bad_na, p_reg_ok], n_boot=100, seed=0)
