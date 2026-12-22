# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline unit tests for ``benchmarks/fev_bench.py``."""

import dataclasses
import hashlib
import importlib.util
import pathlib
import sys

import fakes
from fakes import encoders as fake_encoders
import huggingface_hub
import numpy as np
import pandas as pd
import pytest

import lazy

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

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


def _make_clean_task_entities(bench, *, seed: int = 7):
    """Builds synthetic entities whose values encode (entity, channel, t)."""
    del seed
    task = bench.TaskSpec(
        name="leak_test",
        task_id="leak_test",
        suite="fev_bench",
        source="synth",
        repo_id=bench.FEV_DATASETS_REPO,
        revision=bench.FEV_DATASETS_REVISION,
        parquet_path="leak.parquet",
        sha256="0" * 64,
        size_bytes=0,
        n_series=2,
        targets=("y0", "y1"),
        known_dynamic_columns=("k0",),
        past_dynamic_columns=("p0",),
        static_columns=("site",),
        horizon=3,
        num_windows=2,
        seasonality=4,
        source_url="synthetic://local",
    )
    ents = []
    for ei, length in enumerate((40, 34)):
        ts = pd.date_range("2024-01-01", periods=length, freq="h")
        t = np.arange(length, dtype=np.float64)
        vals = {
            "y0": 1000.0 * ei + 10.0 + t + 0.1 * np.sin(t),
            "y1": 1000.0 * ei + 100.0 + 2.0 * t + 0.2 * np.cos(t),
            "p0": 1000.0 * ei + 200.0 + t,
            "k0": 1000.0 * ei + 300.0 + t,
        }
        ents.append(bench.EntitySeries(f"e{ei}", ts, vals, {"site": float(ei)}))
    return task, ents


def _poison_after_cutoff(bench, ents, cutoff_ts):
    """Corrupts every timestamp strictly after ``cutoff_ts`` with huge noise."""
    poisoned = []
    for e in ents:
        assert e.timestamps is not None
        mask = e.timestamps > cutoff_ts
        new_vals = {}
        for col, arr in e.values.items():
            copy = arr.copy()
            copy[mask] = 1e9 + copy[mask]
            new_vals[col] = copy
        poisoned.append(
            bench.EntitySeries(e.entity_id, e.timestamps, new_vals, e.static)
        )
    return poisoned


def _verify_no_leakage(
    bench, task, ents, *, context_length=24, n_train=14, builder=None
):
    """Extended leakage check covering series, table, lags, y_train, scales."""
    build = builder or bench.build_task_table
    clean = build(task, ents, context_length=context_length, n_train=n_train)
    bench._check_split_causality(clean, ents)
    # Every test row must match a rebuild poisoned strictly after t0 (or t0+H
    # for known future target covariates).
    for ri in range(len(clean.X_test)):
        ei = int(clean.test_entity_idx[ri])
        t0 = int(clean.test_origins[ri])
        ts_t0 = ents[ei].timestamps[t0]
        ts_tgt = ents[ei].timestamps[t0 + task.horizon]
        p_t0 = _poison_after_cutoff(bench, ents, ts_t0)
        p_tgt = _poison_after_cutoff(bench, ents, ts_tgt)
        re_t0 = build(
            task, p_t0, context_length=context_length, n_train=n_train
        )
        re_tgt = build(
            task, p_tgt, context_length=context_length, n_train=n_train
        )
        np.testing.assert_allclose(
            clean.X_test["series"].iloc[ri],
            re_t0.X_test["series"].iloc[ri],
            equal_nan=True,
            err_msg="future leakage detected in 'series'",
        )
        for col in task.targets:
            assert np.isclose(
                clean.target_last_test[col][ri],
                re_t0.target_last_test[col][ri],
                equal_nan=True,
            ), f"future leakage in target_last_test[{col}]"
            assert np.isclose(
                clean.target_lag_test[col][ri],
                re_t0.target_lag_test[col][ri],
                equal_nan=True,
            ), f"future leakage in target_lag_test[{col}]"
        for col in clean.X_test.columns:
            if col == "series":
                continue
            ref = re_tgt if col.startswith("known_target__") else re_t0
            v1, v2 = clean.X_test[col].iloc[ri], ref.X_test[col].iloc[ri]
            if isinstance(v1, (float, np.floating)):
                assert np.isclose(v1, v2, equal_nan=True), (
                    f"future leakage detected in column {col!r}"
                )
            else:
                assert v1 == v2, f"future leakage detected in column {col!r}"
    # Training targets, scales, and every training row must be invariant to
    # poisoning strictly after the global cutoff timestamp.
    global_cutoff = min(
        ents[int(clean.test_entity_idx[ri])].timestamps[
            int(clean.test_origins[ri])
        ]
        for ri in range(len(clean.X_test))
    )
    p_global = _poison_after_cutoff(bench, ents, global_cutoff)
    re_g = build(task, p_global, context_length=context_length, n_train=n_train)
    for col in task.targets:
        assert np.isclose(
            clean.scales[col][0], re_g.scales[col][0], equal_nan=True
        ), f"future leakage detected in scales[{col!r}]"
        np.testing.assert_allclose(
            clean.y_train[col],
            re_g.y_train[col],
            equal_nan=True,
            err_msg=f"future leakage detected in y_train[{col!r}]",
        )
    for ri in range(len(clean.X_train)):
        np.testing.assert_allclose(
            clean.X_train["series"].iloc[ri],
            re_g.X_train["series"].iloc[ri],
            equal_nan=True,
            err_msg=f"future leakage detected in X_train['series'] row {ri}",
        )
    return clean


def test_dry_run_loads_json_prints_licence_once_and_never_downloads(
    bench, monkeypatch, capsys
):
    def forbid_download(*args, **kwargs):
        raise AssertionError("dry-run must never call hf_hub_download")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", forbid_download)
    bench.main(["--dry-run"])
    out = capsys.readouterr().out
    assert len(bench.TASKS) == 35
    assert len(set(bench.SOURCE_MAP.values())) == 8
    for task in bench.TASKS:
        assert task.task_id in out
    assert "Unique dataset configs: 31" in out
    assert "50,267,995 bytes / 50.27 MB / 47.94 MiB" in out
    assert out.count("Licence note: other (research only;") == 1
    assert "Total model fits:" in out
    assert "Max raw float64 table:" in out
    assert "ETT_1W" in out


def test_extended_leakage_harness_catches_all_injected_leaks(bench):
    task, ents = _make_clean_task_entities(bench)
    _verify_no_leakage(bench, task, ents)

    def leak_series(t, e, **kw):
        tbl = bench.build_task_table(t, e, **kw)
        ei, t0 = int(tbl.test_entity_idx[0]), int(tbl.test_origins[0])
        X_te = tbl.X_test.copy()
        arr = X_te["series"].iloc[0].copy()
        arr[-1, 0] = e[ei].values["y0"][t0 + 1]
        items = list(X_te["series"])
        items[0] = arr
        X_te["series"] = pd.Series(items, index=X_te.index, dtype=object)
        return dataclasses.replace(tbl, X_test=X_te)

    with pytest.raises(AssertionError, match="series"):
        _verify_no_leakage(bench, task, ents, builder=leak_series)

    def leak_tab(t, e, **kw):
        tbl = bench.build_task_table(t, e, **kw)
        ei, t0 = int(tbl.test_entity_idx[0]), int(tbl.test_origins[0])
        X_te = tbl.X_test.copy()
        X_te.loc[X_te.index[0], "known_target__k0"] = e[ei].values["k0"][
            t0 + t.horizon + 1
        ]
        return dataclasses.replace(tbl, X_test=X_te)

    with pytest.raises(AssertionError, match="known_target__k0"):
        _verify_no_leakage(bench, task, ents, builder=leak_tab)

    def leak_last(t, e, **kw):
        tbl = bench.build_task_table(t, e, **kw)
        ei, t0 = int(tbl.test_entity_idx[0]), int(tbl.test_origins[0])
        last = dict(tbl.target_last_test)
        arr = last["y0"].copy()
        arr[0] = e[ei].values["y0"][t0 + 1]
        last["y0"] = arr
        return dataclasses.replace(tbl, target_last_test=last)

    with pytest.raises(AssertionError, match="target_last_test"):
        _verify_no_leakage(bench, task, ents, builder=leak_last)

    def leak_y_train(t, e, **kw):
        tbl = bench.build_task_table(t, e, **kw)
        ys = dict(tbl.y_train)
        arr = ys["y0"].copy()
        arr[-1] = e[int(tbl.train_entity_idx[-1])].values["y0"][-1]
        ys["y0"] = arr
        return dataclasses.replace(tbl, y_train=ys)

    with pytest.raises(AssertionError, match="y_train"):
        _verify_no_leakage(bench, task, ents, builder=leak_y_train)

    def leak_scale(t, e, **kw):
        tbl = bench.build_task_table(t, e, **kw)
        sc = dict(tbl.scales)
        full_mae = float(np.mean(np.abs(np.diff(e[0].values["y0"]))))
        sc["y0"] = (full_mae, "leaked")
        return dataclasses.replace(tbl, scales=sc)

    with pytest.raises(AssertionError, match="scales"):
        _verify_no_leakage(bench, task, ents, builder=leak_scale)

    def leak_one_in_seven(t, e, **kw):
        tbl = bench.build_task_table(t, e, **kw)
        X_tr = tbl.X_train.copy()
        items = list(X_tr["series"])
        bad = items[6].copy()
        bad[-1, 0] = e[0].values["y0"][-1]
        items[6] = bad
        X_tr["series"] = pd.Series(items, index=X_tr.index, dtype=object)
        return dataclasses.replace(tbl, X_train=X_tr)

    with pytest.raises(AssertionError, match="X_train"):
        _verify_no_leakage(bench, task, ents, builder=leak_one_in_seven)

    def leak_split(t, e, **kw):
        tbl = bench.build_task_table(t, e, **kw)
        bad_idx = tbl.train_target_idx.copy()
        bad_idx[-1] = int(np.min(tbl.test_origins)) + 1
        return dataclasses.replace(tbl, train_target_idx=bad_idx)

    with pytest.raises(RuntimeError, match="chronological split leakage"):
        _verify_no_leakage(bench, task, ents, builder=leak_split)


def test_load_fev_task_parquet_edge_cases_and_entity_skip(
    bench, monkeypatch, tmp_path
):
    ts_long = [
        pd.Timestamp("2024-01-01 00:00:00+00:00") + pd.Timedelta(hours=i)
        for i in range(20)
    ]
    ts_late = [
        pd.Timestamp("2024-01-01 15:00:00+00:00") + pd.Timedelta(hours=i)
        for i in range(6)
    ]
    # Length 3 satisfies horizon + 1 <= length < 2 * horizon (kept, no train),
    # ending with ts_long so it does not pull the global cutoff to t=0.
    ts_one_win = [
        pd.Timestamp("2024-01-01 17:00:00+00:00") + pd.Timedelta(hours=i)
        for i in range(3)
    ]
    # Length 2 == horizon must be skipped (min_len = horizon + 1 = 3).
    ts_short = [
        pd.Timestamp("2024-01-01 00:00:00+00:00") + pd.Timedelta(hours=i)
        for i in range(2)
    ]
    y_gap = [float(i) for i in range(20)]
    y_gap[3] = None
    pfile = tmp_path / "edge.parquet"
    pq.write_table(
        pa.table(
            {
                # Duplicate entity ID "dup" must not crash pd.Categorical.
                "id": ["dup", "dup", "late", "one_win", "short"],
                "timestamp": [ts_long, ts_long, ts_late, ts_one_win, ts_short],
                "y_ok": [
                    y_gap,
                    [float(i * 2) for i in range(20)],
                    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                    [10.0, 20.0, 30.0],
                    [1.0, 2.0],
                ],
                "y_const": [
                    [5.0] * 20,
                    [5.0] * 20,
                    [5.0] * 6,
                    [5.0] * 3,
                    [5.0] * 2,
                ],
                "y_empty": [
                    [None] * 20,
                    [None] * 20,
                    [None] * 6,
                    [None] * 3,
                    [None] * 2,
                ],
                "k0": [[0.5] * 20, [1.5] * 20, [0.5] * 6, [0.5] * 3, [0.5] * 2],
                "site": [0.0, 1.0, 2.0, 3.0, 4.0],
            }
        ),
        pfile,
    )
    digest = hashlib.sha256(pfile.read_bytes()).hexdigest()
    task = bench.TaskSpec(
        name="edge_task",
        task_id="edge_task",
        suite="fev_bench",
        source="synth",
        repo_id=bench.FEV_DATASETS_REPO,
        revision=bench.FEV_DATASETS_REVISION,
        parquet_path="edge.parquet",
        sha256=digest,
        size_bytes=pfile.stat().st_size,
        n_series=5,
        targets=("y_ok", "y_const", "y_empty"),
        known_dynamic_columns=("k0",),
        past_dynamic_columns=(),
        static_columns=("site",),
        horizon=2,
        num_windows=2,
        seasonality=4,
        source_url="synthetic://local",
    )
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda **kw: str(pfile)
    )
    ents = bench.load_fev_task(task, str(tmp_path / "cache"))
    assert all(e.timestamps.tz is None for e in ents)
    tbl = bench.build_task_table(task, ents, context_length=12, n_train=10)
    assert "short" in tbl.skipped_entities
    assert "late" in tbl.no_train_entities
    assert "one_win" in tbl.no_train_entities
    assert "one_win" not in tbl.skipped_entities
    one_mask = tbl.X_test["entity_id"] == "one_win"
    assert int(one_mask.sum()) == 1
    assert int(tbl.test_origins[one_mask][0]) == 0
    assert int(tbl.test_target_idx[one_mask][0]) == 2
    assert "y_const" in tbl.excluded_targets
    assert "y_empty" in tbl.excluded_targets
    assert "y_ok" not in tbl.excluded_targets
    X_tr_t, _ = bench._target_features(tbl, "y_ok")
    assert "target_last_value" in X_tr_t.columns
    assert "target_seasonal_lag" in X_tr_t.columns


def test_entity_test_origins_matches_upstream_fev_slicing_and_short_series(
    bench,
):
    # Direct copy of autogluon/fev's slicing rule (y[:cutoff] past,
    # y[cutoff : cutoff + horizon] future, last target at cutoff + horizon - 1).
    cases = [
        (100, 10, 2),
        (100, 10, 20),
        (36, 2, 2),
        (104, 13, 5),
        (15, 7, 1),
        (11, 10, 2),
        (15, 10, 3),
        (19, 10, 5),
    ]
    for length, horizon, num_windows in cases:
        y = np.arange(length, dtype=np.float64)
        max_w = (length - 1) // horizon
        n_w = min(num_windows, max_w)
        initial_cutoff = -n_w * horizon
        expected_origins = []
        expected_targets = []
        for w in range(n_w):
            cutoff = initial_cutoff + w * horizon
            past = y[:cutoff]
            future = (
                y[cutoff : cutoff + horizon]
                if cutoff + horizon != 0
                else y[cutoff:]
            )
            expected_origins.append(len(past) - 1)
            expected_targets.append(float(future[-1]))
        got = bench._entity_test_origins(length, horizon, num_windows)
        np.testing.assert_array_equal(got, expected_origins)
        np.testing.assert_array_equal(y[got + horizon], expected_targets)
        assert int(got[-1] + horizon) == length - 1

    # Short series with horizon + 1 <= length < 2 * horizon yields 1 window.
    short_task = bench.TaskSpec(
        name="short_test",
        task_id="short_test",
        suite="fev_bench",
        source="synth",
        repo_id=bench.FEV_DATASETS_REPO,
        revision=bench.FEV_DATASETS_REVISION,
        parquet_path="short.parquet",
        sha256="0" * 64,
        size_bytes=0,
        n_series=3,
        targets=("y0",),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=10,
        num_windows=3,
        seasonality=1,
        source_url="synthetic://local",
    )
    ents = [
        bench.EntitySeries(
            "long",
            pd.date_range("2024-01-01", periods=50, freq="D"),
            {"y0": np.arange(50, dtype=np.float64)},
            {},
        ),
        bench.EntitySeries(
            "short_ok",
            pd.date_range("2024-02-05", periods=15, freq="D"),
            {"y0": np.arange(15, dtype=np.float64)},
            {},
        ),
        bench.EntitySeries(
            "too_short",
            pd.date_range("2024-01-01", periods=10, freq="D"),
            {"y0": np.arange(10, dtype=np.float64)},
            {},
        ),
    ]
    tbl = bench.build_task_table(
        short_task, ents, context_length=32, n_train=10
    )
    assert tbl.skipped_entities == ("too_short",)
    assert tbl.no_train_entities == ("short_ok",)
    short_mask = tbl.X_test["entity_id"] == "short_ok"
    assert int(short_mask.sum()) == 1
    assert int(tbl.test_origins[short_mask][0]) == 4
    assert int(tbl.test_target_idx[short_mask][0]) == 14
    assert float(tbl.y_test["y0"][short_mask][0]) == 14.0

    with pytest.raises(ValueError, match="horizon \\+ 1"):
        bench._entity_test_origins(10, 10, 1)
    with pytest.raises(ValueError, match="horizon"):
        bench._entity_test_origins(10, 0, 1)
    with pytest.raises(ValueError, match="num_windows"):
        bench._entity_test_origins(10, 2, 0)


def test_single_encode_cache_off_clear_cache_and_synthetic_run(
    bench, monkeypatch, tmp_path
):
    pytest.importorskip("torch")
    fakes.install("tabpfn", monkeypatch)
    fake_encoders.install(monkeypatch, tmp_path / "weights")
    monkeypatch.setattr(lazy, "is_cached", lambda *a, **kw: True)

    t100 = bench.TaskSpec(
        name="t100",
        task_id="t100",
        suite="fev_bench",
        source="boom",
        repo_id=bench.FEV_DATASETS_REPO,
        revision=bench.FEV_DATASETS_REVISION,
        parquet_path="t.parquet",
        sha256="0" * 64,
        size_bytes=0,
        n_series=1,
        targets=tuple(f"c{i}" for i in range(11)),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=2,
        num_windows=2,
        seasonality=2,
        source_url="synthetic://local",
    )
    assert bench.select_targets(t100, 5) == ("c0", "c2", "c5", "c7", "c10")

    enc_calls = 0
    cache_flags: list[bool | str] = []
    real_enc = bench._make_encoder

    def _spy_make(arm):
        enc = real_enc(arm)
        if arm == "pretrained:chronos-t5-tiny":
            cache_flags.append(enc.cache)
            orig_ft = enc.fit_transform

            def _counting_ft(X, y=None):
                nonlocal enc_calls
                enc_calls += 1
                return orig_ft(X, y)

            enc.fit_transform = _counting_ft
        return enc

    monkeypatch.setattr(bench, "_make_encoder", _spy_make)
    clears = 0
    real_clear = lazy.clear_model_cache

    def _spy_clear():
        nonlocal clears
        clears += 1
        return real_clear()

    monkeypatch.setattr(lazy, "clear_model_cache", _spy_clear)

    out = tmp_path / "syn.csv"
    argv = [
        "--synthetic",
        "--out",
        str(out),
        "--arms",
        "seasonal_naive",
        "tabular",
        "classical_statistics",
        "pretrained:chronos-t5-tiny",
        "--seeds",
        "0",
        "1",
        "--n-columns",
        "4",
        "--param",
        "tabpfn.device=cpu",
        "--param",
        "tabpfn.n_estimators=2",
        "--param",
        "tabpfn.progress=false",
    ]
    bench.main(argv)
    rows = pd.read_csv(out)
    assert list(rows.columns) == list(bench.COLUMNS)
    # Encoded ONCE per (task, arm) across 2 seeds.
    assert enc_calls == 1
    assert cache_flags == [False]
    assert clears >= 2
    assert set(rows.loc[rows["status"] == "excluded", "target"]) == {
        "y_const",
        "y_empty",
    }
    sn = rows.loc[rows["arm"] == "seasonal_naive"]
    assert len(sn) == 1 and np.isfinite(float(sn["crps"].iloc[0]))

    # Identical resume writes 0 new rows.
    bench.main(argv)
    assert len(pd.read_csv(out)) == len(rows)

    # Changed context length refuses to append.
    with pytest.raises(ValueError, match="context_length"):
        bench.main([*argv, "--context-length", "24"])

    # Prior error row skipped with --no-retry-errors, retried by default.
    err_out = tmp_path / "err.csv"
    err_df = rows.copy()
    mask = (err_df["arm"] == "tabular") & (err_df["seed"] == 0)
    err_df.loc[mask, "status"] = "error"
    err_df.loc[mask, "error"] = "RuntimeError: transient"
    err_df.to_csv(err_out, index=False)
    err_out.with_name(err_out.name + ".manifest.json").write_text(
        out.with_name(out.name + ".manifest.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    bench.main(
        [
            *argv[: argv.index("--out") + 1],
            str(err_out),
            *argv[argv.index("--out") + 2 :],
            "--no-retry-errors",
        ]
    )
    assert (
        pd.read_csv(err_out).loc[
            (pd.read_csv(err_out)["arm"] == "tabular")
            & (pd.read_csv(err_out)["seed"] == 0),
            "status",
        ]
        == "error"
    ).all()
    bench.main(
        [
            *argv[: argv.index("--out") + 1],
            str(err_out),
            *argv[argv.index("--out") + 2 :],
        ]
    )
    retried = pd.read_csv(err_out)
    tab_s0 = retried.loc[(retried["arm"] == "tabular") & (retried["seed"] == 0)]
    assert len(tab_s0) == 2 and tab_s0.iloc[-1]["status"] == "ok"


def test_preflight_stops_before_loading_first_task(
    bench, monkeypatch, tmp_path
):
    def _forbid(*args, **kwargs):
        raise AssertionError("must not load parquet before preflight")

    monkeypatch.setattr(bench._forecasting, "load_split", _forbid)

    def _missing_fit(self, X, y=None):
        del X, y
        raise ImportError("missing tirex")

    monkeypatch.setattr(lazy.time.Pretrained, "fit", _missing_fit)
    with pytest.raises(RuntimeError, match="uv sync --extra tirex"):
        bench.main(
            [
                "--out",
                str(tmp_path / "pf.csv"),
                "--datasets",
                "ETT_1W",
                "--arms",
                "pretrained:tirex",
            ]
        )


def test_summarize_log_ratio_invariance_bootstrap_and_failure_refusals(bench):
    # Build 4 sources x 2 targets with unit-invariance check.
    source_map = {f"t{i}": f"src_{i}" for i in range(4)}
    rows = []
    for ti in range(4):
        for tgt, mult in (("a", 1.0), ("b", 10.0)):
            for sd in (0, 1):
                for arm, c in (
                    ("classical_statistics", 1.0 * mult),
                    ("pretrained:chronos-t5-tiny", 0.9 * mult),
                    ("pretrained:t0-gamma", 0.6 * mult),
                    ("tabular", 0.5 * mult),
                ):
                    rows.append(
                        {
                            "dataset": f"t{ti}",
                            "target": tgt,
                            "arm": arm,
                            "backend": "tabpfn",
                            "version": "v3.5",
                            "params": "{}",
                            "seed": sd,
                            "scale": mult,
                            "status": "ok",
                            "crps": c,
                            "encode_seconds": 0.1,
                            "fit_seconds": 0.2,
                            "encode_peak_gpu_mib": np.nan,
                            "peak_gpu_mib": np.nan,
                            "error": "",
                        }
                    )
    df = pd.DataFrame(rows)
    df_scaled = df.copy()
    mask_b = df_scaled["target"] == "b"
    df_scaled.loc[mask_b, "crps"] *= 1000.0
    df_scaled.loc[mask_b, "scale"] *= 1000.0

    fbs = bench._fev_bench_summary

    s1 = fbs.summarize_results(
        df, source_map, n_boot=500, seed=0, min_sources=4
    )
    s2 = fbs.summarize_results(
        df_scaled, source_map, n_boot=500, seed=0, min_sources=4
    )
    g1 = {r["arm"]: r for r in s1["groups"]["tabpfn:v3.5"]}
    g2 = {r["arm"]: r for r in s2["groups"]["tabpfn:v3.5"]}
    assert np.isclose(
        g1["pretrained:t0-gamma"]["vs_ref"]["gmr"], 0.6, atol=1e-12
    )
    assert np.isclose(
        g1["pretrained:t0-gamma"]["vs_ref"]["gmr"],
        g2["pretrained:t0-gamma"]["vs_ref"]["gmr"],
        atol=1e-12,
    )
    assert g1["pretrained:t0-gamma"]["candidate_default"] is True
    # Non-pretrained arm must never be promoted.
    assert g1["tabular"]["candidate_default"] is False
    # Failure case 1: missing hard target.
    d_miss_tgt = df.loc[
        ~(
            (df["arm"] == "pretrained:t0-gamma")
            & (df["dataset"] == "t0")
            & (df["target"] == "b")
        )
    ]
    g_mt = {
        r["arm"]: r
        for r in fbs.summarize_results(
            d_miss_tgt, source_map, n_boot=200, seed=0, min_sources=4
        )["groups"]["tabpfn:v3.5"]
    }
    assert g_mt["pretrained:t0-gamma"]["candidate_default"] is False
    assert g_mt["pretrained:t0-gamma"]["missing_keys"] > 0
    # Failure case 2: missing seed.
    d_miss_sd = df.loc[
        ~((df["arm"] == "pretrained:t0-gamma") & (df["seed"] == 1))
    ]
    g_ms = {
        r["arm"]: r
        for r in fbs.summarize_results(
            d_miss_sd, source_map, n_boot=200, seed=0, min_sources=4
        )["groups"]["tabpfn:v3.5"]
    }
    assert g_ms["pretrained:t0-gamma"]["candidate_default"] is False
    # Failure case 3: missing baseline chronos-t5-tiny.
    d_no_base = df.loc[df["arm"] != "pretrained:chronos-t5-tiny"]
    g_nb = {
        r["arm"]: r
        for r in fbs.summarize_results(
            d_no_base, source_map, n_boot=200, seed=0, min_sources=4
        )["groups"]["tabpfn:v3.5"]
    }
    assert g_nb["pretrained:t0-gamma"]["candidate_default"] is False
    # Failure case 4: too few sources (1 task / 1 source).
    d_one = df.loc[df["dataset"] == "t0"]
    g_one = {
        r["arm"]: r
        for r in fbs.summarize_results(
            d_one, source_map, n_boot=200, seed=0, min_sources=4
        )["groups"]["tabpfn:v3.5"]
    }
    assert g_one["pretrained:t0-gamma"]["candidate_default"] is False
    # Failure case 5: version separation keeps v2 and v3.5 distinct.
    df_v = df.copy()
    df_v.loc[df_v["dataset"] == "t3", "version"] = "v2"
    sv = fbs.summarize_results(
        df_v, source_map, n_boot=200, seed=0, min_sources=4
    )
    assert set(sv["groups"]) == {"tabpfn:v2", "tabpfn:v3.5"}


def test_source_weighted_gmr_seasonal_naive_row_and_unit_free_floor(bench):
    fbs = bench._fev_bench_summary
    # Imbalanced sources: 15 tasks in "boom" (0.5x better) vs 4 other sources
    # (1 task each, 1.05x worse). Equal source weight must keep GMR inside CI!
    src_map = {f"boom_{i}": "boom" for i in range(15)}
    src_map |= {f"other_{i}": f"s{i}" for i in range(4)}
    rows = []
    for ds, src in src_map.items():
        ratio = 0.5 if src == "boom" else 1.05
        for arm, crps in (
            ("classical_statistics", 1.0),
            ("pretrained:chronos-t5-tiny", 0.95),
            ("pretrained:t0-gamma", ratio),
        ):
            rows.append(
                {
                    "dataset": ds,
                    "target": "y",
                    "arm": arm,
                    "backend": "tabpfn",
                    "version": "v3.5",
                    "params": "{}",
                    "seed": 0,
                    "scale": 1.0,
                    "status": "ok",
                    "crps": crps,
                    "encode_seconds": 0.1,
                    "fit_seconds": 0.2,
                    "encode_peak_gpu_mib": np.nan,
                    "peak_gpu_mib": np.nan,
                    "error": "",
                }
            )
        # Add seasonal_naive with huge raw scale on one task (must not dominate
        # as a log-ratio row against classical_statistics).
        rows.append(
            {
                "dataset": ds,
                "target": "y",
                "arm": "seasonal_naive",
                "backend": "analytical",
                "version": "",
                "params": "{}",
                "seed": 0,
                "scale": 1.0,
                "status": "ok",
                "crps": 1.2,
                "encode_seconds": 0.0,
                "fit_seconds": 0.0,
                "encode_peak_gpu_mib": np.nan,
                "peak_gpu_mib": np.nan,
                "error": "",
            }
        )
    df = pd.DataFrame(rows)
    res = fbs.summarize_results(
        df, src_map, n_boot=1_000, seed=0, min_sources=4
    )
    assert "seasonal_naive_mean_crps" not in res
    grp = {r["arm"]: r for r in res["groups"]["tabpfn:v3.5"]}
    vr = grp["pretrained:t0-gamma"]["vs_ref"]
    expected_src = np.exp(np.mean([np.log(0.5), *([np.log(1.05)] * 4)]))
    expected_task = np.exp(
        np.mean([*([np.log(0.5)] * 15), *([np.log(1.05)] * 4)])
    )
    assert np.isclose(vr["gmr"], expected_src, atol=1e-12)
    assert np.isclose(vr["task_gmr"], expected_task, atol=1e-12)
    assert vr["ci_low"] <= vr["gmr"] <= vr["ci_high"]
    # seasonal_naive appears as a log-ratio row in the group table.
    assert "seasonal_naive" in grp
    assert np.isclose(grp["seasonal_naive"]["vs_ref"]["gmr"], 1.2, atol=1e-12)
    assert grp["seasonal_naive"]["candidate_default"] is False

    # Format summary shows taskGMR and seasonal_naive row cleanly.
    txt = fbs.format_summary(res)
    assert "seasonal_naive" in txt and "taskGMR" in txt

    # Load error row is listed and blocks candidate_default.
    df_le = pd.concat(
        [
            df,
            pd.DataFrame(
                [
                    {
                        "dataset": "boom_bad",
                        "target": "",
                        "arm": "load_error",
                        "backend": "tabpfn",
                        "version": "v3.5",
                        "params": "{}",
                        "seed": 0,
                        "scale": np.nan,
                        "status": "error",
                        "crps": np.nan,
                        "encode_seconds": np.nan,
                        "fit_seconds": np.nan,
                        "encode_peak_gpu_mib": np.nan,
                        "peak_gpu_mib": np.nan,
                        "error": "OSError: hub failed",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    # Force all winning so only load_error blocks candidate_default.
    df_le.loc[df_le["arm"] == "pretrained:t0-gamma", "crps"] = 0.5
    res_le = fbs.summarize_results(
        df_le, src_map, n_boot=500, seed=0, min_sources=4
    )
    assert res_le["load_error_datasets"] == ["boom_bad"]
    g_le = {r["arm"]: r for r in res_le["groups"]["tabpfn:v3.5"]}
    assert g_le["pretrained:t0-gamma"]["candidate_default"] is False
    assert "boom_bad" in fbs.format_summary(res_le)

    # Unit-invariant constant-target exclusion (1e-9 scaling gives same result).
    task, ents = _make_clean_task_entities(bench)
    ents_small = [
        bench.EntitySeries(
            e.entity_id,
            e.timestamps,
            {k: v * 1e-9 for k, v in e.values.items()},
            e.static,
        )
        for e in ents
    ]
    tbl_ref = bench.build_task_table(task, ents, context_length=24, n_train=14)
    tbl_tiny = bench.build_task_table(
        task, ents_small, context_length=24, n_train=14
    )
    assert tbl_ref.excluded_targets == tbl_tiny.excluded_targets == {}
    # Also verify _valid_ok retains tiny-unit CRPS (1e-9 scale, 1e-9 crps).
    df_tiny = pd.DataFrame(
        [
            {
                "status": "ok",
                "crps": 1e-9,
                "scale": 1e-9,
            }
        ]
    )
    assert len(fbs._valid_ok(df_tiny)) == 1


def test_load_error_continues_to_next_task(bench, monkeypatch, tmp_path):
    pytest.importorskip("torch")
    fakes.install("tabpfn", monkeypatch)
    fake_encoders.install(monkeypatch, tmp_path / "weights")
    monkeypatch.setattr(lazy, "is_cached", lambda *a, **kw: True)
    monkeypatch.setattr(
        bench._forecasting,
        "load_split",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            OSError("simulated hub failure")
        ),
    )
    out = tmp_path / "load_err.csv"
    bench.main(
        [
            "--out",
            str(out),
            "--datasets",
            "ETT_1W",
            "--arms",
            "tabular",
            "--param",
            "tabpfn.device=cpu",
            "--param",
            "tabpfn.n_estimators=2",
            "--param",
            "tabpfn.progress=false",
        ]
    )
    rows = pd.read_csv(out)
    assert len(rows) == 1
    assert rows.iloc[0]["arm"] == "load_error"
    assert rows.iloc[0]["status"] == "error"
    assert "simulated hub failure" in rows.iloc[0]["error"]
    summary = bench._fev_bench_summary.summarize_csv(out, bench.SOURCE_MAP)
    assert summary["load_error_datasets"] == ["ETT_1W"]
