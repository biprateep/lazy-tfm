# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Unit tests for the offline ``fev-bench`` benchmark script."""

import dataclasses
import importlib.util
import json
import pathlib
import sys

import huggingface_hub
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import lazy

BENCHMARKS = pathlib.Path(__file__).resolve().parents[2] / "benchmarks"


@pytest.fixture(name="bench")
def _bench(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    spec = importlib.util.spec_from_file_location(
        "fev_bench_module", BENCHMARKS / "fev_bench.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def test_dry_run_lists_all_35_tasks_and_exact_unique_bytes_offline(
    bench, monkeypatch, capsys
):
    def forbid_download(*args, **kwargs):
        raise AssertionError("dry-run must never call hf_hub_download")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", forbid_download)
    bench.main(["--dry-run"])
    out = capsys.readouterr().out
    assert len(bench.TASKS) == 35
    for task in bench.TASKS:
        assert task.task_id in out
    assert "Unique dataset configs: 31" in out
    assert "50,267,995 bytes / 50.27 MB / 47.94 MiB" in out
    assert "other (research only; refer to upstream source:" in out


def test_table_split_causality_and_leakage_guard_pass_on_clean_task(bench):
    task, entities = bench.make_synthetic_task("clean", seed=7)
    table = bench.verify_no_future_leakage(
        task, entities, context_length=48, n_train=20
    )
    assert len(table.X_train) == 20
    assert len(table.X_test) == task.n_series * task.num_windows
    assert table.modalities == {"series": "time"}
    assert "entity_id" in table.X_train.columns
    assert "site_factor" in table.X_train.columns
    assert "known_target__known_driver" in table.X_train.columns
    assert "origin_hour_sin" in table.X_train.columns
    assert "target_hour_sin" in table.X_train.columns
    for e_idx in range(task.n_series):
        tr_mask = table.train_entity_idx == e_idx
        te_mask = table.test_entity_idx == e_idx
        assert np.max(table.train_target_idx[tr_mask]) <= np.min(
            table.test_origins[te_mask]
        )
    for item in table.X_test["series"]:
        assert item.ndim == 2
        assert item.dtype == np.float64
        assert item.shape[1] == task.n_channels
        assert item.shape[0] <= 48
    for col in task.targets:
        scale, method = table.scales[col]
        assert np.isfinite(scale) and scale > 0.0
        assert method == "seasonal_naive"


def test_leakage_guard_catches_future_value_in_series(bench):
    task, entities = bench.make_synthetic_task("leak_series", seed=11)

    def leaky_builder(t, ents, **kwargs):
        table = bench.build_task_table(t, ents, **kwargs)
        first_e = int(table.test_entity_idx[0])
        first_t0 = int(table.test_origins[0])
        leaked = table.X_test["series"].iloc[0].copy()
        leaked[-1, 0] = ents[first_e].values[t.targets[0]][first_t0 + 1]
        X_test = table.X_test.copy()
        series_items = list(X_test["series"])
        series_items[0] = leaked
        X_test["series"] = pd.Series(
            series_items, index=X_test.index, dtype=object
        )
        return dataclasses.replace(table, X_test=X_test)

    with pytest.raises(
        RuntimeError, match="future leakage detected in 'series'"
    ):
        bench.verify_no_future_leakage(
            task, entities, context_length=32, n_train=16, builder=leaky_builder
        )


def test_leakage_guard_catches_future_value_in_tabular_column(bench):
    task, entities = bench.make_synthetic_task("leak_tab", seed=13)

    def leaky_builder(t, ents, **kwargs):
        table = bench.build_task_table(t, ents, **kwargs)
        first_e = int(table.test_entity_idx[0])
        first_t0 = int(table.test_origins[0])
        X_test = table.X_test.copy()
        col = "known_target__known_driver"
        X_test.iloc[0, X_test.columns.get_loc(col)] = ents[first_e].values[
            "known_driver"
        ][first_t0 + t.horizon + 1]
        return dataclasses.replace(table, X_test=X_test)

    with pytest.raises(
        RuntimeError,
        match="future leakage detected in column 'known_target__known_driver'",
    ):
        bench.verify_no_future_leakage(
            task, entities, context_length=32, n_train=16, builder=leaky_builder
        )


def test_leakage_guard_catches_split_overlap(bench):
    task, entities = bench.make_synthetic_task("leak_split", seed=17)

    def overlapping_builder(t, ents, **kwargs):
        table = bench.build_task_table(t, ents, **kwargs)
        bad_target = table.train_target_idx.copy()
        bad_target[-1] = int(np.min(table.test_origins)) + 1
        return dataclasses.replace(table, train_target_idx=bad_target)

    with pytest.raises(RuntimeError, match="chronological split leakage"):
        bench.verify_no_future_leakage(
            task,
            entities,
            context_length=32,
            n_train=16,
            builder=overlapping_builder,
        )


def test_load_fev_task_reads_local_parquet_offline(
    bench, monkeypatch, tmp_path
):
    task = bench.TaskSpec(
        task_id="local_parquet_task",
        dataset_config="local_parquet_task",
        parquet_path="local/train.parquet",
        download_bytes=0,
        dataset_bytes=0,
        n_series=2,
        targets=("y_a", "y_b"),
        known_dynamic_columns=("k_0",),
        past_dynamic_columns=("p_0",),
        static_columns=("site",),
        horizon=2,
        num_windows=2,
        seasonality=2,
        eval_metric="SQL",
        source_url="synthetic://local",
    )
    ts = [pd.Timestamp(f"2024-01-01 0{i}:00:00") for i in range(6)]
    arrow_table = pa.table(
        {
            "id": ["s0", "s1"],
            "timestamp": [ts, ts],
            "y_a": [[1.0, 2.0, None, 4.0, 5.0, 6.0], [2.0] * 6],
            "y_b": [[10.0] * 6, [20.0] * 6],
            "p_0": [[0.1] * 6, [0.2] * 6],
            "k_0": [[1.1] * 6, [1.2] * 6],
            "site": [0.5, 1.5],
        }
    )
    parquet_file = tmp_path / "train.parquet"
    pq.write_table(arrow_table, parquet_file)
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda **kwargs: str(parquet_file),
    )
    entities = bench.load_fev_task(task)
    assert len(entities) == 2
    assert entities[0].entity_id == "s0"
    assert np.isnan(entities[0].values["y_a"][2])
    assert entities[0].static == {"site": 0.5}
    assert len(entities[0].timestamps) == 6


def test_training_scale_fallbacks(bench):
    scale_s, method_s = bench._training_scale(
        [np.array([0.0, 2.0, 0.0, 2.0, 0.0, 2.0])], seasonality=1
    )
    assert method_s == "seasonal_naive" and np.isclose(scale_s, 2.0)

    # Zero seasonal difference (period-2 repeating) falls back to MAD.
    scale_m, method_m = bench._training_scale(
        [np.array([1.0, 3.0, 1.0, 3.0])], seasonality=2
    )
    assert method_m == "mad" and np.isclose(scale_m, 1.4826)

    # Values with 0 MAD (more than half equal to median) fall back to IQR.
    scale_i, method_i = bench._training_scale(
        [np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 4.0])], seasonality=8
    )
    assert method_i == "iqr" and np.isclose(scale_i, 1.0)

    scale_u, method_u = bench._training_scale(
        [np.array([5.0, 5.0, 5.0, 5.0])], seasonality=1
    )
    assert method_u == "unavailable" and np.isnan(scale_u)


def test_synthetic_runs_all_arms_and_resumes_with_zero_duplicates(
    bench, tmp_path, capsys
):
    pytest.importorskip("torch")
    out = tmp_path / "fev_synth.csv"
    argv = [
        "--synthetic",
        "--datasets",
        "synth_one",
        "--max-targets",
        "2",
        "--context-length",
        "32",
        "--n-train",
        "16",
        "--n-columns",
        "6",
        "--out",
        str(out),
    ]
    bench.main(argv)
    rows = pd.read_csv(out)
    expected_arms = set(bench.DEFAULT_ARMS)
    expected_recipes = set(lazy.time.Pretrained.recipes)
    assert "t0-gamma" in expected_recipes
    assert len(expected_recipes) == 10
    assert set(rows["arm"]) == expected_arms
    assert "pretrained:t0-gamma" in set(rows["arm"])
    for recipe in expected_recipes:
        assert f"pretrained:{recipe}" in set(rows["arm"])
    assert {"tabular", *bench.CLASSICAL_ARMS} <= set(rows["arm"])
    assert len(rows) == 2 * len(expected_arms)
    assert rows["error"].isna().all(), rows["error"].dropna().tolist()
    assert np.isfinite(rows["scaled_crps"].to_numpy()).all()
    assert np.isfinite(rows["fit_seconds"].to_numpy()).all()
    assert np.isfinite(rows["score_seconds"].to_numpy()).all()
    manifest = json.loads(
        out.with_name(out.name + ".manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["runs"][0]["synthetic"] is True
    assert manifest["runs"][0]["ended"] is not None

    bench.main(argv)
    rows_after = pd.read_csv(out)
    assert len(rows_after) == len(rows)
    resumed_out = capsys.readouterr().out
    assert f"wrote 0 row(s), skipped {len(rows)} completed row(s)" in (
        resumed_out
    )

    bench.main(["--summarize", str(out)])
    summary_out = capsys.readouterr().out
    assert "n_boot=10000" in summary_out
    assert "pretrained:t0-gamma" in summary_out


def test_failed_arm_records_error_and_retry_errors_reruns_only_failed(
    bench, monkeypatch, tmp_path
):
    pytest.importorskip("torch")
    out = tmp_path / "fev_err.csv"
    real_make_encoder = bench._make_encoder
    should_fail = {"flag": True}

    def flaky_encoder(arm, *, cache=True):
        if arm == "classical_power_spectrum" and should_fail["flag"]:
            raise RuntimeError("injected arm failure")
        return real_make_encoder(arm, cache=cache)

    monkeypatch.setattr(bench, "_make_encoder", flaky_encoder)
    argv = [
        "--synthetic",
        "--datasets",
        "synth_err",
        "--arms",
        "tabular",
        "classical_statistics",
        "classical_power_spectrum",
        "--max-targets",
        "1",
        "--context-length",
        "24",
        "--n-train",
        "12",
        "--n-columns",
        "4",
        "--out",
        str(out),
    ]
    bench.main(argv)
    rows = pd.read_csv(out)
    assert len(rows) == 3
    bad = rows.loc[rows["arm"] == "classical_power_spectrum"].iloc[0]
    assert "RuntimeError: injected arm failure" in bad["error"]
    good = rows.loc[rows["arm"] != "classical_power_spectrum"]
    assert good["error"].isna().all()
    assert np.isfinite(good["crps"].to_numpy()).all()

    should_fail["flag"] = False
    bench.main([*argv, "--retry-errors"])
    retried = pd.read_csv(out)
    assert len(retried) == 4
    recovered = retried.loc[
        (retried["arm"] == "classical_power_spectrum") & retried["error"].isna()
    ]
    assert len(recovered) == 1
    assert np.isfinite(recovered["crps"].iloc[0])


def test_summarize_is_invariant_to_target_unit_rescaling(bench):
    records = []
    specs = [
        ("task_a", "t0", 1.0, 0.50, 0.40, 0.30),
        ("task_a", "t1", 10.0, 0.80, 0.60, 0.45),
        ("task_b", "t0", 0.01, 1.20, 1.00, 0.70),
        ("task_b", "t1", 50.0, 0.90, 0.85, 0.55),
        ("task_c", "t0", 5.0, 0.70, 0.65, 0.40),
        ("task_c", "t1", 2.0, 1.10, 0.95, 0.60),
    ]
    for dataset, target, scale, crps_ref, crps_base, crps_new in specs:
        for arm, crps in (
            ("classical_statistics", crps_ref),
            ("pretrained:chronos-t5-tiny", crps_base),
            ("pretrained:t0-gamma", crps_new),
        ):
            records.append(
                {
                    "dataset": dataset,
                    "target": target,
                    "arm": arm,
                    "backend": "standin",
                    "seed": 0,
                    "scale": scale,
                    "crps": crps,
                    "scaled_crps": crps / scale,
                    "fit_seconds": 0.1,
                    "score_seconds": 0.01,
                    "peak_gpu_mib": np.nan,
                    "peak_rss_mib": 100.0,
                    "error": np.nan,
                }
            )
    df = pd.DataFrame(records)
    df_scaled = df.copy()
    mask = df_scaled["target"] == "t1"
    df_scaled.loc[mask, "scale"] *= 1000.0
    df_scaled.loc[mask, "crps"] *= 1000.0
    df_scaled["scaled_crps"] = df_scaled["crps"] / df_scaled["scale"]

    s1 = bench.summarize_results(df, n_boot=500, seed=42)
    s2 = bench.summarize_results(df_scaled, n_boot=500, seed=42)
    rows1 = {row["arm"]: row for row in s1["backends"]["standin"]}
    rows2 = {row["arm"]: row for row in s2["backends"]["standin"]}
    for arm in rows1:
        for field in (
            "mean_scaled_crps",
            "mean_skill_vs_ref",
            "skill_ci_low",
            "skill_ci_high",
            "win_rate_vs_ref",
            "mean_skill_gain_vs_baseline",
            "baseline_ci_low",
            "baseline_ci_high",
            "win_rate_vs_baseline",
        ):
            assert np.isclose(
                rows1[arm][field], rows2[arm][field], rtol=0.0, atol=1e-12
            )
    assert rows1["pretrained:t0-gamma"]["win_rate_vs_ref"] == 1.0
    assert rows1["pretrained:t0-gamma"]["skill_ci_low"] > 0.0
    assert rows1["pretrained:t0-gamma"]["promote"] is True


def test_repo_files_have_no_em_dashes_or_local_paths():
    forbidden = ("/" + "home/", "/" + "mnt/")
    for path in (
        BENCHMARKS / "fev_bench.py",
        pathlib.Path(__file__),
    ):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text
        for prefix in forbidden:
            assert prefix not in text
