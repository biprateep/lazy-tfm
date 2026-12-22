# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for ``benchmarks/pyrregular.py`` using real HDF5 files."""

import dataclasses
import hashlib
import importlib.util
import json
import pathlib

from fakes import encoders as fake_encoders
import h5py
import huggingface_hub
import numpy as np
import pandas as pd
import pytest
import tiny_classifiers

import lazy
from lazy import _pyrregular
from lazy import datasets

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "benchmarks"
SCRIPT = BENCHMARKS / "pyrregular.py"
EXPECTED_TOTAL_BYTES = 1_599_599_511


@pytest.fixture(name="benchmark")
def _benchmark(monkeypatch):
    """Loads ``benchmarks/pyrregular.py`` as an isolated module."""
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    spec = importlib.util.spec_from_file_location(
        "pyrregular_benchmark", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_h5_payload(
    path: pathlib.Path,
    *,
    irregular: bool,
    n_train: int = 18,
    n_test: int = 12,
    n_channels: int = 2,
    n_classes: int = 3,
    long_test_series: bool = False,
    target_name: str = "class_default",
    split_name: str = "split_default",
    seed: int = 0,
) -> bytes:
    """Writes a PYRREGULAR-layout HDF5 file for offline loader tests."""
    rng = np.random.default_rng(seed)
    n_ts = n_train + n_test
    max_steps = 12
    time_vals = (
        np.array(
            [
                0.0,
                0.3,
                0.9,
                1.1,
                2.5,
                2.7,
                4.0,
                4.4,
                5.9,
                6.2,
                7.8,
                9.0,
                30000.0,
            ]
        )
        if irregular
        else np.arange(max_steps, dtype=np.float64)
    )
    ts_idx: list[int] = []
    sig_idx: list[int] = []
    t_idx: list[int] = []
    data: list[float] = []
    for i in range(n_ts):
        length = 6 + (i % 4)
        chosen_times = (
            sorted(rng.choice(12, size=length, replace=False).tolist())
            if irregular
            else list(range(length))
        )
        if long_test_series and i == n_train:
            chosen_times = [0, 1, 12]
        for ch in range(n_channels):
            for ti in chosen_times:
                ts_idx.append(i)
                sig_idx.append(ch)
                t_idx.append(ti)
                data.append(float(rng.normal() + 0.5 * (i % n_classes)))
    if not long_test_series and irregular:
        time_vals = time_vals[:12]
    coords = np.array([ts_idx, sig_idx, t_idx], dtype=np.int64)
    target_vals = np.array([i % n_classes for i in range(n_ts)], dtype=np.int64)
    split_vals = np.array(["train"] * n_train + ["test"] * n_test)
    signal_ids = np.array([f"c{c}" for c in range(n_channels)])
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
            ("signal_id", signal_ids),
            ("time_id", time_vals),
            (target_name, target_vals),
            (split_name, split_vals),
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


def _install_hub_payloads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    payloads: dict[str, bytes],
) -> None:
    """Installs fake Hub downloads serving verified local HDF5 payloads."""
    by_hub_path: dict[str, bytes] = {}
    for name, payload in payloads.items():
        table = _pyrregular.DATASETS[name]
        digest = hashlib.sha256(payload).hexdigest()
        patched = dataclasses.replace(table, sha256=digest)
        monkeypatch.setitem(_pyrregular.DATASETS, name, patched)
        key = f"{_pyrregular.PREFIX}{name}"
        monkeypatch.setitem(
            datasets._REGISTRY,
            key,
            dataclasses.replace(datasets._REGISTRY[key], pyrregular=patched),
        )
        by_hub_path[table.hub_path] = payload

    def _download(**kwargs: object) -> str:
        rel = str(kwargs["filename"])
        dest = pathlib.Path(str(kwargs["local_dir"])) / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(by_hub_path[rel])
        return str(dest)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _download)
    monkeypatch.setenv("LAZY_DATA_HOME", str(tmp_path / "home"))


def _install_strict_tabpfn(monkeypatch, tmp_path):
    """Installs tiny real TabPFN v3.5 classifier + encoder fakes."""
    tabpfn_dir = tmp_path / "tabpfn"
    tabpfn_dir.mkdir(exist_ok=True)
    tiny_classifiers.install_tabpfn(monkeypatch, tabpfn_dir)
    fake_encoders.install(monkeypatch, tmp_path / "weights")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(lazy, "is_cached", lambda *a, **kw: True)


def _write_controlled_csv(
    path: pathlib.Path,
    *,
    brier_no_series: float = 0.80,
    brier_bin: float = 0.60,
    brier_linear: list[float],
    rt_bin: list[float] | float = 1.0,
    rt_linear: list[float] | float = 1.2,
    gpu_bin: float = 100.0,
    gpu_linear: float = 120.0,
    network: str = "chronos-t5-tiny",
    columns: tuple[str, ...],
) -> None:
    """Writes a controlled multi-dataset CSV for summarization tests."""
    rows = []
    for idx, lin_brier in enumerate(brier_linear):
        ds = f"ds_{idx:02d}"
        rb = rt_bin[idx] if isinstance(rt_bin, list) else rt_bin
        rl = rt_linear[idx] if isinstance(rt_linear, list) else rt_linear
        base = {
            "dataset": ds,
            "backend": "tabpfn",
            "version": "v3.5",
            "params": "{}",
            "n_columns": 120,
            "seed": 0,
            "n_train": 40,
            "n_test": 20,
            "n_channels": 2,
            "status": "ok",
            "log_loss": 0.5,
            "accuracy": 0.7,
            "balanced_accuracy": 0.7,
            "ece": 0.05,
            "n_classes": 3,
            "n_features": 10,
            "peak_rss_mib": 200.0,
            "peak_gpu_reserved_mib": gpu_bin * 1.2,
            "run": "r0",
            "error": "",
        }
        rows.append(
            base
            | {
                "arm": "no_series",
                "arm_group": "no_series",
                "method": "",
                "network": "",
                "backend": "analytical",
                "version": "",
                "brier": brier_no_series,
                "fit_seconds": 0.0,
                "score_seconds": 0.0,
                "peak_gpu_mib": np.nan,
            }
        )
        rows.append(
            base
            | {
                "arm": f"resample_bin:{network}",
                "arm_group": "resample",
                "method": "bin",
                "network": network,
                "brier": brier_bin,
                "fit_seconds": rb * 0.8,
                "score_seconds": rb * 0.2,
                "peak_gpu_mib": gpu_bin,
            }
        )
        rows.append(
            base
            | {
                "arm": f"resample_linear:{network}",
                "arm_group": "resample",
                "method": "linear",
                "network": network,
                "brier": lin_brier,
                "fit_seconds": rl * 0.8,
                "score_seconds": rl * 0.2,
                "peak_gpu_mib": gpu_linear,
            }
        )
    pd.DataFrame(rows, columns=list(columns)).to_csv(path, index=False)


def test_pyrregular_registry_sizes_and_dry_run_offline(
    benchmark, monkeypatch, capsys
):
    sizes = [tbl.size_bytes for tbl in _pyrregular.DATASETS.values()]
    assert len(sizes) == 34
    assert sum(sizes) == EXPECTED_TOTAL_BYTES

    def _forbid(*args, **kwargs):
        raise AssertionError("dry-run must never load or download data")

    monkeypatch.setattr(datasets, "load_dataset", _forbid)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _forbid)
    monkeypatch.setattr(_pyrregular, "load", _forbid)

    benchmark.main(["--dry-run"])
    out = capsys.readouterr().out
    for name in _pyrregular.DATASETS:
        assert name in out
    assert "1,599,599,511 bytes / 1.600 GB / 1.490 GiB" in out
    assert "Post-cap channel-series:" in out
    assert "Max raw float64 table:" in out
    assert "Suggested first GPU run:" in out
    assert "pamap2" in out and "insect_wingbeat" in out


def test_real_hdf5_end_to_end_analytical_baseline_cache_off_and_order(
    benchmark, monkeypatch, tmp_path
):
    _install_strict_tabpfn(monkeypatch, tmp_path)
    # Confirm real TabPFN rejects a single constant column (motivates baseline).
    clf = lazy.LazyClassifier(
        "tabpfn", version="v3.5", device="cpu", n_estimators=1, progress=False
    )
    with pytest.raises(Exception, match="constant"):
        clf.fit(pd.DataFrame({"z": np.zeros(6)}), np.array([0, 1, 0, 1, 0, 1]))

    payload = _write_h5_payload(tmp_path / "src" / "abf.h5", irregular=True)
    _install_hub_payloads(monkeypatch, tmp_path, {"abf": payload})

    cache_flags: list[bool | str] = []
    real_pretrained_fit = lazy.time.Pretrained.fit

    def _spy_pretrained_fit(self, X, y=None):
        cache_flags.append(self.cache)
        return real_pretrained_fit(self, X, y)

    monkeypatch.setattr(lazy.time.Pretrained, "fit", _spy_pretrained_fit)

    clears = 0
    real_clear = lazy.clear_model_cache

    def _spy_clear():
        nonlocal clears
        clears += 1
        return real_clear()

    monkeypatch.setattr(lazy, "clear_model_cache", _spy_clear)

    out = tmp_path / "abf.csv"
    secret_home = tmp_path / "secret_home"
    benchmark.main(
        [
            "--out",
            str(out),
            "--datasets",
            "abf",
            "--data-home",
            str(secret_home),
            "--arms",
            "no_series",
            "resample",
            "--networks",
            "chronos-t5-tiny",
            "--seeds",
            "0",
            "1",
            "--n-columns",
            "6",
            "--param",
            "tabpfn.device=cpu",
            "--param",
            "tabpfn.n_estimators=2",
            "--param",
            "tabpfn.progress=false",
        ]
    )
    rows = pd.read_csv(out)
    assert list(rows.columns) == list(benchmark.COLUMNS)
    assert (rows["status"] == "ok").all(), rows[["arm", "status", "error"]]
    assert cache_flags and all(flag is False for flag in cache_flags)
    # 2 seeds * 2 methods = 4 timed resample arms -> >= 4 cache clears.
    assert clears >= 4
    # Method execution order alternates across seeds.
    res = rows.loc[rows["arm_group"] == "resample"]
    s0 = res.loc[res["seed"] == 0, "method"].tolist()
    s1 = res.loc[res["seed"] == 1, "method"].tolist()
    assert s0 == ["bin", "linear"] and s1 == ["linear", "bin"]
    base_row = rows.loc[rows["arm"] == "no_series"].iloc[0]
    assert base_row["backend"] == "analytical"
    assert np.isfinite(float(base_row["brier"]))

    manifest = json.loads(
        out.with_name(out.name + ".manifest.json").read_text()
    )
    run = manifest["runs"][0]
    assert "command" in run and "param" in run
    assert run["data_home_set"] is True
    assert "secret_home" not in json.dumps(run)


def test_ties_exclusions_and_cross_channel_cap(
    benchmark, monkeypatch, tmp_path
):
    _install_strict_tabpfn(monkeypatch, tmp_path)
    p_step = _write_h5_payload(
        tmp_path / "src" / "step.h5", irregular=False, n_channels=1
    )
    p_irr = _write_h5_payload(
        tmp_path / "src" / "irr.h5", irregular=True, n_channels=2
    )
    gar_tbl = _pyrregular.DATASETS["garment"]
    p_long = _write_h5_payload(
        tmp_path / "src" / "long.h5",
        irregular=True,
        n_channels=2,
        long_test_series=True,
        target_name=gar_tbl.target,
        split_name=gar_tbl.split,
    )
    _install_hub_payloads(
        monkeypatch,
        tmp_path,
        {"abf": p_step, "animals": p_irr, "garment": p_long},
    )

    out = tmp_path / "mix.csv"
    benchmark.main(
        [
            "--out",
            str(out),
            "--datasets",
            "abf",
            "animals",
            "garment",
            "--arms",
            "no_series",
            "classical",
            "resample",
            "--networks",
            "chronos-t5-tiny",
            "--seeds",
            "0",
            "--max-cross-channel",
            "1",
            "--n-columns",
            "6",
            "--param",
            "tabpfn.device=cpu",
            "--param",
            "tabpfn.n_estimators=2",
            "--param",
            "tabpfn.progress=false",
        ]
    )
    rows = pd.read_csv(out)
    # Step-index abf is a tie -> both rows status="tie", linear time is NaN.
    abf_res = rows.loc[
        (rows["dataset"] == "abf") & (rows["arm_group"] == "resample")
    ]
    assert set(abf_res["status"]) == {"tie"}
    assert pd.isna(
        abf_res.loc[abf_res["method"] == "linear", "fit_seconds"].iloc[0]
    )
    # Long test series in garment excludes resample before arms run.
    gar_res = rows.loc[
        (rows["dataset"] == "garment") & (rows["arm_group"] == "resample")
    ]
    assert set(gar_res["status"]) == {"excluded"}
    # CrossChannel skipped for 1-ch abf and 2-ch (> cap=1) animals.
    cc = rows.loc[rows["arm"] == "classical_cross_channel"]
    assert (cc["status"] == "skipped").all()

    summary = benchmark.summarize(out, n_boot=200, seed=0)
    (grp,) = summary["groups"].values()
    assert grp["tie_datasets"] == ["abf"]
    assert grp["excluded_datasets"] == ["garment"]
    assert grp["n_differing"] == 1
    assert grp["recommendation"] == "no_conclusion"


def test_preflight_stops_before_loading_dataset(
    benchmark, monkeypatch, tmp_path
):
    def _forbid_load(*args, **kwargs):
        raise AssertionError("dataset must not load before preflight passes")

    monkeypatch.setattr(datasets, "load_dataset", _forbid_load)

    def _missing_fit(self, X, y=None):
        del X, y
        raise ImportError("missing tirex")

    monkeypatch.setattr(lazy.time.Pretrained, "fit", _missing_fit)
    with pytest.raises(RuntimeError, match="uv sync --extra tirex"):
        benchmark.main(
            [
                "--out",
                str(tmp_path / "pf.csv"),
                "--datasets",
                "abf",
                "--networks",
                "tirex",
            ]
        )


def test_strict_resume_retry_and_version_separation(
    benchmark, monkeypatch, tmp_path
):
    _install_strict_tabpfn(monkeypatch, tmp_path)
    payload = _write_h5_payload(tmp_path / "src" / "abf.h5", irregular=True)
    _install_hub_payloads(monkeypatch, tmp_path, {"abf": payload})

    out = tmp_path / "resume.csv"
    base_argv = [
        "--out",
        str(out),
        "--datasets",
        "abf",
        "--arms",
        "no_series",
        "resample",
        "--networks",
        "chronos-t5-tiny",
        "--seeds",
        "0",
        "--n-columns",
        "6",
        "--models",
        "tabpfn:v3",
        "tabpfn:v3.5",
        "--param",
        "tabpfn.device=cpu",
        "--param",
        "tabpfn.n_estimators=2",
        "--param",
        "tabpfn.progress=false",
    ]
    benchmark.main(base_argv)
    rows1 = pd.read_csv(out)
    assert len(rows1) == 1 + 2 * 2
    assert set(rows1.loc[rows1["arm_group"] == "resample", "version"]) == {
        "v3",
        "v3.5",
    }

    # Identical resume appends zero rows.
    benchmark.main(base_argv)
    assert len(pd.read_csv(out)) == len(rows1)

    # Changed setting refuses to append.
    idx = base_argv.index("--n-columns") + 1
    with pytest.raises(ValueError, match="n_columns"):
        benchmark.main([*base_argv[:idx], "8", *base_argv[idx + 1 :]])

    summary = benchmark.summarize(out, n_boot=200, seed=0)
    assert {k.split(" ")[0] for k in summary["groups"]} == {
        "tabpfn:v3",
        "tabpfn:v3.5",
    }

    # Prior error row is skipped with --no-retry-errors, retried by default.
    err_df = pd.read_csv(out)
    err_row = (
        err_df.loc[err_df["arm"] == "resample_bin:chronos-t5-tiny"]
        .iloc[0]
        .copy()
    )
    err_row["status"] = "error"
    err_row["error"] = "RuntimeError: transient"
    err_out = tmp_path / "err_resume.csv"
    err_out.write_text("", encoding="utf-8")
    pd.DataFrame([err_df.iloc[0], err_row]).to_csv(err_out, index=False)
    err_manifest = err_out.with_name(err_out.name + ".manifest.json")
    err_manifest.write_text(
        out.with_name(out.name + ".manifest.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    one_argv = [
        "--out",
        str(err_out),
        "--datasets",
        "abf",
        "--arms",
        "no_series",
        "resample",
        "--networks",
        "chronos-t5-tiny",
        "--seeds",
        "0",
        "--n-columns",
        "6",
        "--models",
        "tabpfn:v3",
        "--param",
        "tabpfn.device=cpu",
        "--param",
        "tabpfn.n_estimators=2",
        "--param",
        "tabpfn.progress=false",
    ]
    benchmark.main([*one_argv, "--no-retry-errors"])
    after_skip = pd.read_csv(err_out)
    assert (
        after_skip.loc[
            after_skip["arm"] == "resample_bin:chronos-t5-tiny", "status"
        ]
        == "error"
    ).all()
    benchmark.main(one_argv)
    after_retry = pd.read_csv(err_out)
    retried_bin = after_retry.loc[
        after_retry["arm"] == "resample_bin:chronos-t5-tiny"
    ]
    assert len(retried_bin) == 2 and retried_bin.iloc[-1]["status"] == "ok"


def test_summarize_geom_mean_outliers_unpaired_and_exit_codes(
    benchmark, tmp_path, capsys
):
    # Outlier slow dataset must not mask 5x slower on 9 of 10 datasets.
    win_slow = tmp_path / "slow_geom.csv"
    lin_briers = [0.40] * 10
    rt_bin = [1.0] * 9 + [1000.0]
    rt_lin = [5.0] * 9 + [1000.0]
    _write_controlled_csv(
        win_slow,
        brier_linear=lin_briers,
        rt_bin=rt_bin,
        rt_linear=rt_lin,
        columns=benchmark.COLUMNS,
    )
    s_slow = benchmark.summarize(win_slow, n_boot=500, seed=0)
    (g_slow,) = s_slow["groups"].values()
    assert g_slow["pooled"]["runtime_ratio"] == pytest.approx(
        5.0**0.9, rel=1e-6
    )
    assert g_slow["checks"]["runtime_ratio_lt_2.0"] is False
    assert g_slow["recommendation"] == "bin"

    # Full win -> linear.
    win_csv = tmp_path / "win.csv"
    _write_controlled_csv(
        win_csv,
        brier_linear=[0.40, 0.42, 0.38, 0.44, 0.41, 0.39],
        rt_linear=1.2,
        gpu_linear=120.0,
        columns=benchmark.COLUMNS,
    )
    s_win = benchmark.summarize(win_csv, n_boot=1_000, seed=0)
    (g_win,) = s_win["groups"].values()
    assert g_win["recommendation"] == "linear"
    assert len(g_win["top_contributions"]) == 3
    assert np.isfinite(g_win["pooled"]["median_dbss"])
    assert np.isfinite(g_win["pooled"]["loo_mean_dbss"])

    # Unmeasured GPU -> no_conclusion and exit code 2.
    cpu_csv = tmp_path / "cpu.csv"
    _write_controlled_csv(
        cpu_csv,
        brier_linear=[0.40, 0.42, 0.38, 0.44, 0.41, 0.39],
        gpu_bin=float("nan"),
        gpu_linear=float("nan"),
        columns=benchmark.COLUMNS,
    )
    s_cpu = benchmark.summarize(cpu_csv, n_boot=1_000, seed=0)
    (g_cpu,) = s_cpu["groups"].values()
    assert g_cpu["checks"]["gpu_status"] == "no conclusion"
    assert g_cpu["recommendation"] == "no_conclusion"
    with pytest.raises(SystemExit) as exc:
        benchmark.main(["--summarize", str(cpu_csv)])
    assert exc.value.code == 2
    assert "no conclusion" in capsys.readouterr().out

    # One-sided failure forces no_conclusion even if remaining pairs win.
    fail_csv = tmp_path / "fail.csv"
    df_fail = pd.read_csv(win_csv)
    df_fail["error"] = df_fail["error"].astype(object)
    mask = (df_fail["dataset"] == "ds_00") & (df_fail["method"] == "linear")
    df_fail.loc[mask, "status"] = "error"
    df_fail.loc[mask, "error"] = "RuntimeError: OOM"
    df_fail.to_csv(fail_csv, index=False)
    s_fail = benchmark.summarize(fail_csv, n_boot=500, seed=0)
    (g_fail,) = s_fail["groups"].values()
    assert len(g_fail["unpaired_pairs"]) == 1
    assert g_fail["recommendation"] == "no_conclusion"

    # Baseline exclusion counts unique datasets, not rows.
    base_csv = tmp_path / "base_excl.csv"
    df_base = pd.read_csv(win_csv)
    df_base = df_base.loc[
        ~((df_base["dataset"] == "ds_00") & (df_base["arm"] == "no_series"))
    ]
    df_base.to_csv(base_csv, index=False)
    s_base = benchmark.summarize(base_csv, n_boot=500, seed=0)
    (g_base,) = s_base["groups"].values()
    assert g_base["baseline_excluded_datasets"] == ["ds_00"]

    # Load-error dataset is listed by name and forces no_conclusion + exit 2.
    load_csv = tmp_path / "load_err.csv"
    df_load = pd.read_csv(win_csv)
    df_load["error"] = df_load["error"].astype(object)
    load_row = df_load.loc[df_load["arm"] != "no_series"].iloc[0].copy()
    load_row["dataset"] = "ds_load_fail"
    load_row["arm"] = "load_dataset"
    load_row["arm_group"] = "load_error"
    load_row["status"] = "error"
    load_row["n_train"] = np.nan
    load_row["n_test"] = np.nan
    load_row["error"] = "OSError: download failed"
    pd.concat([df_load, pd.DataFrame([load_row])], ignore_index=True).to_csv(
        load_csv, index=False
    )
    s_load = benchmark.summarize(load_csv, n_boot=500, seed=0)
    (g_load,) = s_load["groups"].values()
    assert g_load["load_error_datasets"] == ["ds_load_fail"]
    assert g_load["checks"]["no_load_errors"] is False
    assert g_load["recommendation"] == "no_conclusion"
    with pytest.raises(SystemExit) as exc_load:
        benchmark.main(["--summarize", str(load_csv)])
    assert exc_load.value.code == 2
    assert "ds_load_fail" in capsys.readouterr().out

    # Both-sides failure is listed with both errors, excluded, non-blocking.
    both_csv = tmp_path / "both_fail.csv"
    df_both = pd.read_csv(win_csv)
    df_both["error"] = df_both["error"].astype(object)
    mask_b = (df_both["dataset"] == "ds_00") & (df_both["method"] == "bin")
    mask_l = (df_both["dataset"] == "ds_00") & (df_both["method"] == "linear")
    df_both.loc[mask_b, "status"] = "error"
    df_both.loc[mask_b, "error"] = "ValueError: bin failed"
    df_both.loc[mask_l, "status"] = "error"
    df_both.loc[mask_l, "error"] = "ValueError: linear failed"
    df_both.to_csv(both_csv, index=False)
    s_both = benchmark.summarize(both_csv, n_boot=1_000, seed=0)
    (g_both,) = s_both["groups"].values()
    assert g_both["unpaired_pairs"] == []
    assert len(g_both["both_failed_pairs"]) == 1
    bf = g_both["both_failed_pairs"][0]
    assert bf["dataset"] == "ds_00"
    assert "bin failed" in bf["bin_error"]
    assert "linear failed" in bf["linear_error"]
    assert g_both["n_differing"] == 5
    assert g_both["recommendation"] == "linear"
    benchmark.main(["--summarize", str(both_csv)])
    out_both = capsys.readouterr().out
    assert "bin failed" in out_both and "linear failed" in out_both
