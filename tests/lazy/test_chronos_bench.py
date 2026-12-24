# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for Chronos Benchmark II and vectorized Parquet loading."""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import pathlib
import re
import sys

import numpy as np
import pandas as pd
import pytest

from lazy import _chronos_bench
from lazy import _fev_bench
from lazy import _forecasting
from lazy import _gift_eval
from lazy import datasets

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _write_parquet(
    path: pathlib.Path, columns: dict[str, object]
) -> tuple[str, int]:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(columns)
    pq.write_table(table, path)
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def test_registry_metadata_and_invariants():
    assert len(_chronos_bench.TASKS) == 27
    names = [t.name for t in _chronos_bench.TASKS]
    assert len(set(names)) == 27
    assert list(_chronos_bench.DATASETS) == names
    assert len(set(t.task_id for t in _chronos_bench.TASKS)) == 27
    assert sum(t.n_series for t in _chronos_bench.TASKS) == 190_674

    chronos_bytes = sum(
        t.total_size_bytes
        for t in _chronos_bench.TASKS
        if t.name not in ("etth", "ettm")
    )
    assert chronos_bytes == 359_579_118

    listing = datasets.list_datasets()
    for task in _chronos_bench.TASKS:
        assert task.suite == "chronos"
        assert task.file_format == "parquet"
        assert task.num_windows == 1
        assert task.targets == ("target",)
        assert task.default_n_features == 18
        assert task.offset is not None and task.offset <= -task.horizon
        assert task.license
        assert task.source_url
        assert task.training_overlap_note
        resolved = task.resolved_files
        assert len(resolved) == 1
        assert _SHA256_RE.match(resolved[0].sha256)
        assert resolved[0].size_bytes > 0

        full_name = f"{_chronos_bench.PREFIX}{task.name}"
        assert full_name in listing.index
        row = listing.loc[full_name]
        assert int(row["n_rows"]) == task.default_n_rows
        assert int(row["n_features"]) == task.default_n_features
        assert row["license"] == task.license
        assert bool(datasets._REGISTRY[full_name].has_split) is True
        assert row["task"] == "regression"

    ettm = _chronos_bench.DATASETS["ettm"]
    assert ettm.offset == -96
    assert ettm.horizon == 24
    assert ettm.unroll_columns == _chronos_bench.ETT_UNROLL_COLUMNS
    assert ettm.resolved_files == _fev_bench.DATASETS["ett_15t"].resolved_files

    etth = _chronos_bench.DATASETS["etth"]
    assert etth.offset == -24
    assert etth.horizon == 24
    assert etth.unroll_columns == _chronos_bench.ETT_UNROLL_COLUMNS
    assert etth.resolved_files == _fev_bench.DATASETS["ett_1h"].resolved_files


def test_overlap_symmetry_with_gift_eval_and_fev_bench():
    for c_name, c_task in _chronos_bench.DATASETS.items():
        c_full = f"{_chronos_bench.PREFIX}{c_name}"
        for f_full in c_task.overlaps_fev_bench:
            assert f_full.startswith(_fev_bench.PREFIX)
            assert f_full.removeprefix(_fev_bench.PREFIX) in _fev_bench.DATASETS
        for g_full in c_task.overlaps_benchmarks:
            assert g_full.startswith(_gift_eval.PREFIX)
            g_name = g_full.removeprefix(_gift_eval.PREFIX)
            assert g_name in _gift_eval.DATASETS
            assert c_full in _gift_eval.DATASETS[g_name].overlaps_benchmarks

    for g_name, g_task in _gift_eval.DATASETS.items():
        g_full = f"{_gift_eval.PREFIX}{g_name}"
        for c_full in g_task.overlaps_benchmarks:
            assert c_full.startswith(_chronos_bench.PREFIX)
            c_name = c_full.removeprefix(_chronos_bench.PREFIX)
            assert c_name in _chronos_bench.DATASETS
            assert g_full in _chronos_bench.DATASETS[c_name].overlaps_benchmarks


def test_read_parquet_nulls_tz_grid_cache_and_mismatched_lengths(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    est = datetime.timezone(datetime.timedelta(hours=-5))
    ts0 = pa.array(
        [
            datetime.datetime(2024, 1, 1, 0, 0, tzinfo=est),
            datetime.datetime(2024, 1, 2, 0, 0, tzinfo=est),
            datetime.datetime(2024, 1, 5, 0, 0, tzinfo=est),
        ],
        type=pa.timestamp("us", tz="UTC"),
    )
    # Same endpoints and length as ts0, different interior timestamp.
    ts1 = pa.array(
        [
            datetime.datetime(2024, 1, 1, 0, 0, tzinfo=est),
            datetime.datetime(2024, 1, 3, 0, 0, tzinfo=est),
            datetime.datetime(2024, 1, 5, 0, 0, tzinfo=est),
        ],
        type=pa.timestamp("us", tz="UTC"),
    )
    # Same full timestamp grid as ts0 (cache hit).
    ts2 = ts0
    p_ok = tmp_path / "ok.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["a", "b", "c"],
                "target": pa.array(
                    [[1.0, None, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
                    type=pa.list_(pa.float64()),
                ),
                "timestamp": pa.array(
                    [ts0.to_pylist(), ts1.to_pylist(), ts2.to_pylist()],
                    type=pa.list_(pa.timestamp("us", tz="UTC")),
                ),
            }
        ),
        p_ok,
    )
    task = _forecasting.ForecastTask(
        name="syn",
        task_id="syn",
        suite="chronos",
        source="syn",
        repo_id="local/syn",
        revision="0" * 40,
        n_series=3,
        targets=("target",),
        horizon=1,
        num_windows=1,
        seasonality=1,
        file_format="parquet",
    )
    entities = _forecasting._read_parquet_entities(task, [p_ok], pa, pq)
    assert [e.entity_id for e in entities] == ["a", "b", "c"]
    assert np.isnan(entities[0].values["target"][1])
    assert entities[0].values["target"][0] == 1.0
    assert entities[0].timestamps is not None
    assert entities[0].timestamps.tz is None
    assert entities[1].timestamps is not None
    assert entities[2].timestamps is not None
    assert entities[0].timestamps[1] == pd.Timestamp("2024-01-02 05:00:00")
    assert entities[1].timestamps[1] == pd.Timestamp("2024-01-03 05:00:00")
    assert entities[0].timestamps.equals(entities[2].timestamps)
    assert not entities[0].timestamps.equals(entities[1].timestamps)

    p_bad = tmp_path / "bad_len.parquet"
    _write_parquet(
        p_bad,
        {
            "id": ["a"],
            "target": [[1.0, 2.0]],
            "timestamp": [[datetime.datetime(2024, 1, 1)]],
        },
    )
    with pytest.raises(ValueError, match="timestamp length mismatch"):
        _forecasting._read_parquet_entities(task, [p_bad], pa, pq)


def test_unroll_columns_ett_and_ettm_offset_semantics(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    length = 140
    ts_list = [
        datetime.datetime(2020, 1, 1) + datetime.timedelta(minutes=15 * i)
        for i in range(length)
    ]
    cols: dict[str, object] = {
        "id": ["ETTm1", "ETTm2"],
        "timestamp": [ts_list, ts_list],
    }
    for ci, name in enumerate(_chronos_bench.ETT_UNROLL_COLUMNS):
        cols[name] = [
            [float(ci * 1000 + i) for i in range(length)],
            [float(ci * 1000 + 500 + i) for i in range(length)],
        ]
    p_ett = tmp_path / "ett.parquet"
    _write_parquet(p_ett, cols)

    ettm_task = _chronos_bench.DATASETS["ettm"]
    entities = _forecasting._read_parquet_entities(ettm_task, [p_ett], pa, pq)
    assert len(entities) == 14
    assert entities[0].entity_id == "ETTm1__HUFL"
    assert entities[-1].entity_id == "ETTm2__OT"

    split_m = _forecasting.build_split(
        ettm_task, entities, context_length=32, n_train=20, n_test=None
    )
    assert np.all(split_m.test_origins == length - 97)
    assert np.all(split_m.test_target_idx == length - 73)

    etth_task = _chronos_bench.DATASETS["etth"]
    split_h = _forecasting.build_split(
        etth_task, entities, context_length=32, n_train=20, n_test=None
    )
    assert np.all(split_h.test_origins == length - 25)
    assert np.all(split_h.test_target_idx == length - 1)

    bad_task = dataclasses.replace(ettm_task, targets=("a", "b"))
    with pytest.raises(ValueError, match="unroll_columns requires exactly one"):
        _forecasting._read_parquet_entities(bad_task, [p_ett], pa, pq)


def test_calendar_features_outside_nanosecond_range(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    years = list(range(1811, 2267))
    ts_list = [datetime.datetime(y, 12, 31, 12, 0, 0) for y in years]
    p_yr = tmp_path / "yearly.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["s0"],
                "timestamp": pa.array(
                    [ts_list], type=pa.list_(pa.timestamp("us"))
                ),
                "target": [[float(i) for i in range(len(years))]],
            }
        ),
        p_yr,
    )
    task = _forecasting.ForecastTask(
        name="yr",
        task_id="yr",
        suite="chronos",
        source="yr",
        repo_id="local/yr",
        revision="0" * 40,
        n_series=1,
        targets=("target",),
        horizon=6,
        num_windows=1,
        seasonality=1,
        offset=-6,
        file_format="parquet",
    )
    entities = _forecasting._read_parquet_entities(task, [p_yr], pa, pq)
    split = _forecasting.build_split(
        task, entities, context_length=16, n_train=10, n_test=None
    )
    X_tr, X_te, _, _ = split.select_target("target")
    assert np.all(np.isfinite(X_tr["origin_elapsed_days"]))
    assert np.all(np.isfinite(X_te["target_elapsed_days"]))
    expected_last = (
        datetime.datetime(2266, 12, 31, 12, 0, 0)
        - datetime.datetime(1970, 1, 1)
    ).total_seconds() / 86400.0
    assert X_te["target_elapsed_days"].iloc[0] == pytest.approx(
        expected_last, rel=0.0, abs=1e-9
    )

    ts_ns = pd.Timestamp("2020-01-01 00:00:00.000001500")
    feats = _forecasting._calendar_features(ts_ns, "t")
    expected_ns = (
        datetime.datetime(2020, 1, 1, 0, 0, 0, 1)
        - datetime.datetime(1970, 1, 1)
    ).total_seconds() / 86400.0 + 500.0 / 86_400_000_000_000.0
    assert feats["t_elapsed_days"] == pytest.approx(
        expected_ns, rel=0.0, abs=1e-12
    )


def test_load_dataset_sha256_causality_and_missing_pyarrow(
    tmp_path, monkeypatch
):
    pytest.importorskip("pyarrow")
    root = tmp_path / "cache"
    rel_path = "syn_chronos/train-00000-of-00001.parquet"
    rev = "a" * 40
    target_path = root / "chronos" / rev / rel_path
    length = 40
    ts_list = [
        datetime.datetime(2022, 1, 1) + datetime.timedelta(days=i)
        for i in range(length)
    ]
    base_vals = [float(i) for i in range(length)]
    sha, size = _write_parquet(
        target_path,
        {
            "id": ["s0", "s1"],
            "timestamp": [ts_list, ts_list],
            "target": [base_vals, [v + 100.0 for v in base_vals]],
        },
    )
    task = _forecasting.ForecastTask(
        name="syn_chronos",
        task_id="syn_chronos",
        suite="chronos",
        source="syn",
        repo_id="local/syn",
        revision=rev,
        n_series=2,
        targets=("target",),
        horizon=4,
        num_windows=1,
        seasonality=1,
        offset=-4,
        default_n_rows=34,
        default_n_features=18,
        files=(_forecasting.ForecastFile(rel_path, sha, size),),
        file_format="parquet",
    )
    monkeypatch.setattr(datasets, "data_home", lambda _root=None: root)
    entry = datasets._Entry(
        data_id=None,
        target="target",
        n_rows=34,
        n_features=18,
        description="synthetic chronos test",
        license="MIT",
        citation="test",
        forecast=task,
        options=frozenset({"target", "context_length", "n_train", "n_test"}),
        has_split=True,
        task="regression",
    )
    monkeypatch.setitem(datasets._REGISTRY, "chronos/_syn_test", entry)

    tr, te = datasets.load_dataset(
        "chronos/_syn_test", split=True, context_length=8, n_train=16
    )
    assert tr.X.shape[1] == 18
    assert len(te.X) == 2

    # Poison post-cutoff values (indices >= length - 4 = 36) and confirm
    # train features/targets and test features are bit-for-bit identical.
    poison_vals = base_vals[:36] + [1e9, -1e9, 9e9, -9e9]
    p_sha, p_size = _write_parquet(
        target_path,
        {
            "id": ["s0", "s1"],
            "timestamp": [ts_list, ts_list],
            "target": [poison_vals, [v + 100.0 for v in poison_vals]],
        },
    )
    poison_task = dataclasses.replace(
        task, files=(_forecasting.ForecastFile(rel_path, p_sha, p_size),)
    )
    monkeypatch.setitem(
        datasets._REGISTRY,
        "chronos/_syn_test",
        dataclasses.replace(entry, forecast=poison_task),
    )
    tr_p, te_p = datasets.load_dataset(
        "chronos/_syn_test", split=True, context_length=8, n_train=16
    )
    np.testing.assert_array_equal(tr_p.y, tr.y)
    for col in tr.X.columns:
        if col == _forecasting.SERIES_COLUMN:
            for a, b in zip(tr_p.X[col], tr.X[col], strict=True):
                np.testing.assert_array_equal(a, b)
            for a, b in zip(te_p.X[col], te.X[col], strict=True):
                np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_array_equal(
                tr_p.X[col].to_numpy(), tr.X[col].to_numpy()
            )
            np.testing.assert_array_equal(
                te_p.X[col].to_numpy(), te.X[col].to_numpy()
            )

    # Corrupted SHA-256 fails via OSError.
    bad_task = dataclasses.replace(
        task, files=(_forecasting.ForecastFile(rel_path, "0" * 64, p_size),)
    )
    with pytest.raises(OSError, match="SHA-256|checksum"):
        _forecasting.load_entities(bad_task, root)

    # Bad downloaded file inside folder is unlinked on checksum mismatch.
    dl_root = tmp_path / "dl_cache"
    dl_folder = (dl_root / "chronos" / rev).resolve()
    bad_dl = dl_folder / rel_path
    bad_dl.parent.mkdir(parents=True, exist_ok=True)
    bad_dl.write_bytes(b"corrupt")
    saved = bad_dl.read_bytes()
    bad_dl.unlink()

    def _fake_fetch(_t, _fn, folder):
        p = folder / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(saved)
        return p

    monkeypatch.setattr(_forecasting, "_fetch", _fake_fetch)
    with pytest.raises(OSError, match="SHA-256|checksum"):
        _forecasting.load_entities(bad_task, dl_root)
    assert not bad_dl.exists()

    # Missing pyarrow raises ImportError mentioning multabench.
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(ImportError, match="multabench"):
        _forecasting.load_entities(task, root)
