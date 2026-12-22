# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for ``benchmarks/pyrregular.py`` offline with fakes and stand-ins."""

import importlib.util
import json
import pathlib
import re

from fakes import encoders as fake_encoders
import huggingface_hub
import numpy as np
import pandas as pd
import pytest

from lazy import _pyrregular
from lazy import datasets

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "benchmarks"
SCRIPT = BENCHMARKS / "pyrregular.py"
TEST_FILE = pathlib.Path(__file__).resolve()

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


def _write_controlled_csv(
    path: pathlib.Path,
    *,
    brier_no_series: float = 0.80,
    brier_bin: float = 0.60,
    brier_linear: list[float],
    rt_bin: float = 1.0,
    rt_linear: float = 1.2,
    gpu_bin: float = 100.0,
    gpu_linear: float = 120.0,
    network: str = "chronos-t5-tiny",
    columns: tuple[str, ...],
) -> None:
    """Writes a controlled multi-dataset CSV for summarization tests."""
    rows = []
    for idx, lin_brier in enumerate(brier_linear):
        ds = f"ds_{idx:02d}"
        base = {
            "dataset": ds,
            "backend": "tabpfn",
            "version": "v0",
            "params": "{}",
            "n_columns": 120,
            "seed": 0,
            "n_train": 40,
            "n_test": 20,
            "n_channels": 2,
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
                "brier": brier_no_series,
                "fit_seconds": 0.5,
                "score_seconds": 0.5,
                "peak_gpu_mib": gpu_bin,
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
                "fit_seconds": rt_bin * 0.8,
                "score_seconds": rt_bin * 0.2,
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
                "fit_seconds": rt_linear * 0.8,
                "score_seconds": rt_linear * 0.2,
                "peak_gpu_mib": gpu_linear,
            }
        )
    pd.DataFrame(rows, columns=list(columns)).to_csv(path, index=False)


def test_metadata_sizes_match_pyrregular_registry(benchmark):
    assert set(benchmark.DOWNLOAD_SIZES_BYTES) == set(_pyrregular.DATASETS)
    assert len(benchmark.DOWNLOAD_SIZES_BYTES) == 34
    assert sum(benchmark.DOWNLOAD_SIZES_BYTES.values()) == EXPECTED_TOTAL_BYTES


def test_dry_run_prints_all_datasets_and_never_downloads(
    benchmark, monkeypatch, capsys
):
    def _forbid(*args, **kwargs):
        raise AssertionError("dry-run must never load or download data")

    monkeypatch.setattr(datasets, "load_dataset", _forbid)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _forbid)
    monkeypatch.setattr(_pyrregular, "load", _forbid)

    benchmark.main(["--dry-run"])
    out = capsys.readouterr().out
    for name in _pyrregular.DATASETS:
        assert name in out
    assert "1,599,599,511 bytes" in out
    assert "1.600 GB" in out
    assert "1.490 GiB" in out
    assert "pamap2" in out
    assert "insect_wingbeat" in out
    assert "taxi" in out
    assert "geolife_supervised" in out
    assert "unknown" in out

    benchmark.main(["--dry-run", "--datasets", "abf", "garment"])
    filtered = capsys.readouterr().out
    subset_total = (
        benchmark.DOWNLOAD_SIZES_BYTES["abf"]
        + benchmark.DOWNLOAD_SIZES_BYTES["garment"]
    )
    assert "abf" in filtered and "garment" in filtered
    assert "pamap2" in filtered  # Only in notes footnote, not as a table row.
    assert f"Total (2 datasets): {subset_total:,} bytes" in filtered


def test_synthetic_runs_all_arms_and_resumes_without_duplicates(
    benchmark, tmp_path
):
    out = tmp_path / "syn.csv"
    argv = ["--synthetic", "--out", str(out), "--n-columns", "8"]
    benchmark.main(argv)

    rows = pd.read_csv(out)
    assert list(rows.columns) == list(benchmark.COLUMNS)
    expected_arms = (
        {"no_series", *benchmark.CLASSICAL_ARMS}
        | {f"resample_bin:{net}" for net in benchmark.PRETRAINED_NETWORKS}
        | {f"resample_linear:{net}" for net in benchmark.PRETRAINED_NETWORKS}
    )
    assert len(benchmark.PRETRAINED_NETWORKS) == 10
    assert len(expected_arms) == 24
    assert set(rows["dataset"]) == set(benchmark.SYNTHETIC_DATASETS)
    assert len(rows) == 24 * 2
    for ds in benchmark.SYNTHETIC_DATASETS:
        assert set(rows.loc[rows["dataset"] == ds, "arm"]) == expected_arms

    # Optional extras absent in this environment must record an error cleanly.
    tirex_installed = fake_encoders.installed("tirex")
    score_cols = [
        "brier",
        "log_loss",
        "accuracy",
        "balanced_accuracy",
        "ece",
        "fit_seconds",
        "score_seconds",
        "n_features",
    ]
    for _, row in rows.iterrows():
        err_text = "" if pd.isna(row["error"]) else str(row["error"])
        if row["network"] == "tirex" and not tirex_installed:
            assert "ImportError" in err_text
        elif row["arm"] == "classical_cross_channel" and err_text:
            assert row["dataset"] == "synthetic_unich"
        else:
            assert err_text == "", (
                f"unexpected error for {row['arm']}: {err_text}"
            )
            assert np.isfinite(row[score_cols].to_numpy(dtype=float)).all()
            assert int(row["n_classes"]) == 3

    manifest_path = out.with_name(out.name + ".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    (run_entry,) = manifest["runs"]
    assert run_entry["synthetic"] is True
    assert run_entry["ended"] is not None
    assert set(run_entry["datasets"]) == set(benchmark.SYNTHETIC_DATASETS)

    # Re-running the same command must append 0 duplicate rows.
    benchmark.main(argv)
    rows_after = pd.read_csv(out)
    assert len(rows_after) == len(rows)
    assert not rows_after.duplicated(subset=list(benchmark.KEY_COLUMNS)).any()


def test_failed_arm_records_error_continues_and_retry_errors_recovers(
    benchmark, monkeypatch, tmp_path
):
    real_builder = benchmark._build_arm_pipeline

    def _failing_builder(arm_spec, classifier, *, n_columns, seed):
        if arm_spec["arm"] == "classical_statistics":
            raise RuntimeError("injected statistics failure")
        return real_builder(
            arm_spec, classifier, n_columns=n_columns, seed=seed
        )

    monkeypatch.setattr(benchmark, "_build_arm_pipeline", _failing_builder)
    out = tmp_path / "err.csv"
    argv = [
        "--synthetic",
        "--out",
        str(out),
        "--datasets",
        "synthetic_multich",
        "--arms",
        "no_series",
        "classical",
        "--n-columns",
        "8",
    ]
    benchmark.main(argv)
    rows = pd.read_csv(out)
    assert len(rows) == 4
    failed = rows.loc[rows["arm"] == "classical_statistics"].iloc[0]
    assert str(failed["error"]).startswith(
        "RuntimeError: injected statistics failure"
    )
    passed = rows.loc[rows["arm"] != "classical_statistics"]
    assert passed["error"].isna().all()
    assert np.isfinite(passed["brier"].to_numpy(dtype=float)).all()

    # Without --retry-errors, nothing is re-run.
    benchmark.main(argv)
    assert len(pd.read_csv(out)) == 4

    # With --retry-errors, only the failed arm is retried.
    monkeypatch.setattr(benchmark, "_build_arm_pipeline", real_builder)
    benchmark.main([*argv, "--retry-errors"])
    retried = pd.read_csv(out)
    assert len(retried) == 5
    latest_stats = retried.loc[retried["arm"] == "classical_statistics"].iloc[
        -1
    ]
    assert pd.isna(latest_stats["error"])
    assert np.isfinite(float(latest_stats["brier"]))

    summary = benchmark.summarize(out, n_boot=500, seed=0)
    stats_row = next(
        row for row in summary["arms"] if row["arm"] == "classical_statistics"
    )
    assert stats_row["n_errors"] == 0
    assert stats_row["n_datasets"] == 1


def test_summarize_computes_bss_dbss_ci_and_both_recommendations(
    benchmark, tmp_path, capsys
):
    # Case 1: linear wins on all 6 datasets, fast runtime, low GPU memory.
    win_csv = tmp_path / "win.csv"
    lin_briers = [0.40, 0.42, 0.38, 0.44, 0.41, 0.39]
    _write_controlled_csv(
        win_csv,
        brier_no_series=0.80,
        brier_bin=0.60,
        brier_linear=lin_briers,
        rt_bin=1.0,
        rt_linear=1.3,
        gpu_bin=100.0,
        gpu_linear=120.0,
        columns=benchmark.COLUMNS,
    )
    win = benchmark.summarize(win_csv, n_boot=2_000, seed=0)
    expected_bss_bin = 1.0 - 0.60 / 0.80
    expected_dbss = float(
        np.mean([(1.0 - b / 0.80) - expected_bss_bin for b in lin_briers])
    )
    assert win["pooled"]["mean_dbss"] == pytest.approx(expected_dbss, abs=1e-12)
    assert win["pooled"]["dbss_ci_low"] > 0.0
    assert win["pooled"]["win_frac"] == pytest.approx(1.0)
    assert win["pooled"]["runtime_ratio"] == pytest.approx(1.3)
    assert win["pooled"]["gpu_ratio"] == pytest.approx(1.2)
    assert win["recommendation"] == "linear"

    # CLI --summarize works without --out.
    capsys.readouterr()
    benchmark.main(["--summarize", str(win_csv)])
    cli_out = capsys.readouterr().out
    assert "Resample(method='linear')" in cli_out
    assert "POOLED" in cli_out

    # Case 2: ties/mixed -> keep bin.
    tie_csv = tmp_path / "tie.csv"
    _write_controlled_csv(
        tie_csv,
        brier_linear=[0.55, 0.65, 0.58, 0.62, 0.60, 0.60],
        columns=benchmark.COLUMNS,
    )
    assert (
        benchmark.summarize(tie_csv, n_boot=2_000, seed=0)["recommendation"]
        == "bin"
    )

    # Case 3: accuracy wins, runtime >= 2x -> keep bin.
    slow_csv = tmp_path / "slow.csv"
    _write_controlled_csv(
        slow_csv,
        brier_linear=lin_briers,
        rt_bin=1.0,
        rt_linear=2.1,
        columns=benchmark.COLUMNS,
    )
    slow = benchmark.summarize(slow_csv, n_boot=2_000, seed=0)
    assert slow["checks"]["runtime_ratio_lt_2.0"] is False
    assert slow["recommendation"] == "bin"

    # Case 4: accuracy wins, GPU memory >= 1.5x -> keep bin.
    gpu_csv = tmp_path / "gpu.csv"
    _write_controlled_csv(
        gpu_csv,
        brier_linear=lin_briers,
        gpu_bin=100.0,
        gpu_linear=155.0,
        columns=benchmark.COLUMNS,
    )
    heavy = benchmark.summarize(gpu_csv, n_boot=2_000, seed=0)
    assert heavy["checks"]["gpu_ratio_lt_1.5"] is False
    assert heavy["recommendation"] == "bin"

    # Case 5: GPU memory unmeasured (CPU-only NaN) -> keep bin.
    cpu_csv = tmp_path / "cpu.csv"
    _write_controlled_csv(
        cpu_csv,
        brier_linear=lin_briers,
        gpu_bin=float("nan"),
        gpu_linear=float("nan"),
        columns=benchmark.COLUMNS,
    )
    cpu = benchmark.summarize(cpu_csv, n_boot=2_000, seed=0)
    assert cpu["checks"]["gpu_ratio_lt_1.5"] is False
    assert cpu["recommendation"] == "bin"


def test_real_loader_uses_official_split_and_refuses_bad_header(
    benchmark, monkeypatch, tmp_path
):
    seen = {}

    def _fake_load_dataset(name, *, split, data_home):
        seen["call"] = (name, split, data_home)
        X_tr, y_tr, X_te, y_te, mods, _ = benchmark._make_synthetic_dataset(
            "synthetic_multich"
        )
        tr = datasets.Dataset(
            name=name,
            X=X_tr,
            y=y_tr,
            target="class_default",
            description="fake",
            source="fake",
            license="CC-BY-4.0",
            url="https://example.invalid",
            modalities=mods,
            task="classification",
        )
        te = datasets.Dataset(
            name=name,
            X=X_te,
            y=y_te,
            target="class_default",
            description="fake",
            source="fake",
            license="CC-BY-4.0",
            url="https://example.invalid",
            modalities=mods,
            task="classification",
        )
        return tr, te

    monkeypatch.setattr(datasets, "load_dataset", _fake_load_dataset)
    X_tr, y_tr, X_te, y_te, mods, n_ch = benchmark._load_dataset(
        "abf", "/cache/dir", synthetic=False
    )
    assert seen["call"] == ("pyrregular/abf", True, "/cache/dir")
    assert mods == {"series": "time"}
    assert n_ch == _pyrregular.DATASETS["abf"].n_channels
    c1 = benchmark._cap_split(X_tr, y_tr, X_te, y_te, 12, 6)
    c2 = benchmark._cap_split(X_tr, y_tr, X_te, y_te, 12, 6)
    np.testing.assert_array_equal(c1[4], c2[4])
    np.testing.assert_array_equal(c1[5], c2[5])
    assert len(c1[1]) == 12 and len(c1[3]) == 6

    bad = tmp_path / "bad.csv"
    bad.write_text("dataset,brier\n", encoding="utf-8")
    with pytest.raises(ValueError, match="write the results to a new file"):
        benchmark.main(["--synthetic", "--out", str(bad)])


def test_source_style_hygiene():
    local_path_pat = re.compile("/" + "(?:home|Users|mnt)" + "/")
    for path in (SCRIPT, TEST_FILE):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em-dash found in {path}"
        assert local_path_pat.search(text) is None, f"local path in {path}"
