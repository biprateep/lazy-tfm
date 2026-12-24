# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for the 97-task GIFT-Eval Arrow IPC loader.

Uses synthetic Arrow IPC stream shards so every registry invariant, horizon
oracle, multi-shard load, causality check, and SHA-256 refusal runs offline
without downloading data from Hugging Face Hub.
"""

from __future__ import annotations

import dataclasses
import hashlib
import pathlib
import re

import numpy as np
import pandas as pd
import pytest

from lazy import _checksum
from lazy import _fev_bench
from lazy import _forecasting
from lazy import _gift_eval
from lazy import datasets

pa = pytest.importorskip("pyarrow")

_M4_BASE = {"A": 6, "Q": 8, "M": 18, "W": 13, "D": 14, "H": 48}
_STD_BASE = {"M": 12, "W": 8, "D": 30, "H": 48, "T": 48, "S": 60}
_MULT = {"short": 1, "medium": 10, "long": 15}
_EXPECTED_SEASON = {
    "10S": 360,
    "5T": 288,
    "10T": 144,
    "15T": 96,
    "H": 24,
    "D": 1,
    "W": 1,
    "W-SUN": 1,
    "W-TUE": 1,
    "W-WED": 1,
    "W-THU": 1,
    "W-FRI": 1,
    "M": 12,
    "Q": 4,
    "Q-DEC": 4,
    "A": 1,
    "A-DEC": 1,
}
_EXPECTED_TASK_IDS = {
    "bitbrains_fast_storage/5T/long",
    "bitbrains_fast_storage/5T/medium",
    "bitbrains_fast_storage/5T/short",
    "bitbrains_fast_storage/H/short",
    "bitbrains_rnd/5T/long",
    "bitbrains_rnd/5T/medium",
    "bitbrains_rnd/5T/short",
    "bitbrains_rnd/H/short",
    "bizitobs_application/10S/long",
    "bizitobs_application/10S/medium",
    "bizitobs_application/10S/short",
    "bizitobs_l2c/5T/long",
    "bizitobs_l2c/5T/medium",
    "bizitobs_l2c/5T/short",
    "bizitobs_l2c/H/long",
    "bizitobs_l2c/H/medium",
    "bizitobs_l2c/H/short",
    "bizitobs_service/10S/long",
    "bizitobs_service/10S/medium",
    "bizitobs_service/10S/short",
    "car_parts/M/short",
    "covid_deaths/D/short",
    "electricity/15T/long",
    "electricity/15T/medium",
    "electricity/15T/short",
    "electricity/D/short",
    "electricity/H/long",
    "electricity/H/medium",
    "electricity/H/short",
    "electricity/W/short",
    "ett1/15T/long",
    "ett1/15T/medium",
    "ett1/15T/short",
    "ett1/D/short",
    "ett1/H/long",
    "ett1/H/medium",
    "ett1/H/short",
    "ett1/W/short",
    "ett2/15T/long",
    "ett2/15T/medium",
    "ett2/15T/short",
    "ett2/D/short",
    "ett2/H/long",
    "ett2/H/medium",
    "ett2/H/short",
    "ett2/W/short",
    "hierarchical_sales/D/short",
    "hierarchical_sales/W/short",
    "hospital/M/short",
    "jena_weather/10T/long",
    "jena_weather/10T/medium",
    "jena_weather/10T/short",
    "jena_weather/D/short",
    "jena_weather/H/long",
    "jena_weather/H/medium",
    "jena_weather/H/short",
    "kdd_cup_2018/D/short",
    "kdd_cup_2018/H/long",
    "kdd_cup_2018/H/medium",
    "kdd_cup_2018/H/short",
    "loop_seattle/5T/long",
    "loop_seattle/5T/medium",
    "loop_seattle/5T/short",
    "loop_seattle/D/short",
    "loop_seattle/H/long",
    "loop_seattle/H/medium",
    "loop_seattle/H/short",
    "m4_daily/D/short",
    "m4_hourly/H/short",
    "m4_monthly/M/short",
    "m4_quarterly/Q/short",
    "m4_weekly/W/short",
    "m4_yearly/A/short",
    "m_dense/D/short",
    "m_dense/H/long",
    "m_dense/H/medium",
    "m_dense/H/short",
    "restaurant/D/short",
    "saugeen/D/short",
    "saugeen/M/short",
    "saugeen/W/short",
    "solar/10T/long",
    "solar/10T/medium",
    "solar/10T/short",
    "solar/D/short",
    "solar/H/long",
    "solar/H/medium",
    "solar/H/short",
    "solar/W/short",
    "sz_taxi/15T/long",
    "sz_taxi/15T/medium",
    "sz_taxi/15T/short",
    "sz_taxi/H/short",
    "temperature_rain/D/short",
    "us_births/D/short",
    "us_births/M/short",
    "us_births/W/short",
}


def _write_arrow(path: pathlib.Path, table: object) -> bytes:
    """Writes an Arrow IPC stream table and returns its raw bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with pa.OSFile(str(path), "wb") as sink:
        with pa.ipc.new_stream(sink, table.schema) as writer:  # type: ignore[attr-defined]
            writer.write_table(table)
    return path.read_bytes()


def _install_fake_shards(
    monkeypatch: pytest.MonkeyPatch,
    task: _forecasting.ForecastTask,
    payloads: dict[str, bytes],
) -> tuple[_forecasting.ForecastTask, list[dict[str, object]]]:
    """Replaces ``hf_hub_download`` and binds synthetic shard checksums."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    files = tuple(
        _forecasting.ForecastFile(
            spec.path,
            hashlib.sha256(payloads[spec.path]).hexdigest(),
            len(payloads[spec.path]),
        )
        for spec in task.resolved_files
    )
    patched = dataclasses.replace(task, files=files)
    calls: list[dict[str, object]] = []

    def hf_hub_download(**kwargs: object) -> str:
        calls.append(kwargs)
        name = str(kwargs["filename"])
        dest = pathlib.Path(str(kwargs["local_dir"])) / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payloads[name])
        return str(dest)

    monkeypatch.setattr(
        huggingface_hub, "try_to_load_from_cache", lambda **kwargs: None
    )
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(_checksum, "CHECKED", set())
    monkeypatch.setattr(_checksum, "SETTLED_NS", 0)
    return patched, calls


def test_gift_eval_registry_invariants_and_registered():
    assert len(_gift_eval.TASKS) == 97
    assert len(_gift_eval.DATASETS) == 97
    assert len(_gift_eval.TASKS_BY_ID) == 97
    assert len(_gift_eval.DEFAULT_COUNTS) == 97
    assert set(_gift_eval.TASKS_BY_ID) == _EXPECTED_TASK_IDS
    assert len(_gift_eval.REVISION) == 40
    assert len(_gift_eval.UPSTREAM_COMMIT) == 40
    assert _gift_eval.DATASETS["hierarchical_sales_w_short"].freq == "W-WED"
    assert _gift_eval.DATASETS["electricity_w_short"].freq == "W-FRI"
    assert _gift_eval.DATASETS["restaurant_d_short"].n_series == 807
    elec15t = _gift_eval.DATASETS["electricity_15t_short"]
    assert len(elec15t.resolved_files) == 1
    assert "cache-" not in elec15t.resolved_files[0].path

    unique_shards: dict[str, tuple[str, int]] = {}
    unique_configs: dict[tuple[str, ...], int] = {}
    source_meta: dict[str, tuple[str, str]] = {}
    verified_labels = {
        "CC BY 4.0",
        "CC BY-ND 4.0",
        "CC BY-NC 3.0",
        "CDLA-Sharing-1.0",
        "not verified",
    }
    n_fev_ov = 0
    n_chr_ov = 0
    n_m4 = 0
    for task in _gift_eval.TASKS:
        assert task.name == task.name.lower()
        assert task.suite == "gift_eval"
        assert task.file_format == "arrow_ipc"
        assert task.n_series > 0
        assert task.freq in _EXPECTED_SEASON
        assert task.seasonality == _EXPECTED_SEASON[task.freq]
        exp_rows, exp_feats, exp_w = _gift_eval.DEFAULT_COUNTS[task.name]
        assert task.default_n_rows == exp_rows > 0
        assert task.default_n_features == exp_feats > 0
        assert exp_w >= 1
        assert not task.license.startswith("other (")
        assert task.license in verified_labels or task.license in (
            f"not stated ({task.source_url})",
            f"research only ({task.source_url})",
        )
        prev = source_meta.get(task.source)
        cur = (task.source_url, task.license)
        if prev is None:
            source_meta[task.source] = cur
        else:
            assert prev == cur
        assert "not verified" in task.training_overlap_note
        assert "arXiv:2403.07815" in task.training_overlap_note
        src, freq_lbl, term = task.task_id.split("/")
        base = freq_lbl[-1]
        is_m4 = src.startswith("m4_")
        expected_h = (_M4_BASE[base] if is_m4 else _STD_BASE[base]) * _MULT[
            term
        ]
        assert task.horizon == expected_h
        if is_m4:
            n_m4 += 1
            assert task.num_windows == 1
        else:
            assert task.num_windows is None
        cfg_key = tuple(spec.path for spec in task.resolved_files)
        unique_configs[cfg_key] = task.n_series
        for spec in task.resolved_files:
            assert spec.path.endswith(".arrow")
            assert "cache-" not in spec.path
            assert re.fullmatch(r"[0-9a-f]{64}", spec.sha256)
            assert spec.size_bytes > 0
            unique_shards[spec.path] = (spec.sha256, spec.size_bytes)
        if task.overlaps_fev_bench:
            n_fev_ov += 1
            for name in task.overlaps_fev_bench:
                slug = name.removeprefix(_fev_bench.PREFIX)
                assert slug in _fev_bench.DATASETS
        if task.overlaps_benchmarks:
            n_chr_ov += 1
            assert all(
                name.startswith("chronos/") for name in task.overlaps_benchmarks
            )

    assert n_m4 == 6
    assert n_fev_ov == 29
    assert n_chr_ov == 21
    assert len(unique_configs) == 55
    assert len(unique_shards) == 55
    assert sum(unique_configs.values()) == 144_246
    assert sum(sz for _, sz in unique_shards.values()) == 1_175_107_096

    assert len(source_meta) == 28
    assert _gift_eval.DATASETS["m4_yearly_a_short"].license == "CC BY 4.0"
    assert _gift_eval.DATASETS["electricity_h_short"].license == "CC BY 4.0"
    assert _gift_eval.DATASETS["jena_weather_h_short"].license == "CC BY 4.0"
    assert _gift_eval.DATASETS["ett1_h_short"].license == "CC BY-ND 4.0"
    assert (
        _gift_eval.DATASETS["hierarchical_sales_d_short"].license
        == "CC BY-NC 3.0"
    )
    assert (
        _gift_eval.DATASETS["bizitobs_l2c_h_short"].license
        == "CDLA-Sharing-1.0"
    )
    assert (
        _gift_eval.DATASETS["loop_seattle_h_short"].license
        == "research only (https://github.com/zhiyongc/Seattle-Loop-Data)"
    )
    assert _gift_eval.DATASETS["solar_h_short"].license == (
        "not stated (https://github.com/laiguokun/multivariate-time-series-data)"
    )
    assert (
        _gift_eval.DATASETS["sz_taxi_h_short"].license
        == "not stated (https://github.com/lehaifeng/T-GCN)"
    )
    assert (
        _gift_eval.DATASETS["m_dense_h_short"].license
        == "not stated (https://github.com/rdemedrano/crann_traffic)"
    )
    assert _gift_eval.DATASETS["bitbrains_fast_storage_h_short"].license == (
        "not stated (https://atlarge-research.com/gwa-t-12/)"
    )
    assert _gift_eval.DATASETS["restaurant_d_short"].license == "not verified"

    listing = datasets.list_datasets()
    ge_rows = listing.loc[
        [name for name in listing.index if name.startswith(_gift_eval.PREFIX)]
    ]
    assert len(ge_rows) == 97
    assert (ge_rows["n_rows"] > 0).all()
    assert (ge_rows["n_features"] > 0).all()
    assert (ge_rows["source"] == f"Hugging Face {_gift_eval.REPO_ID}").all()
    expected_idx = [f"{_gift_eval.PREFIX}{t.name}" for t in _gift_eval.TASKS]
    assert ge_rows.loc[expected_idx, "license"].tolist() == [
        t.license for t in _gift_eval.TASKS
    ]
    assert (listing["n_rows"] > 0).all()


def test_gift_eval_univariate_m4_and_multivariate_with_past_covariates(
    monkeypatch, tmp_path
):
    m4_task = _gift_eval.DATASETS["m4_yearly_a_short"]
    m4_table = pa.table(
        {
            "item_id": ["y0", "y1"],
            "start": [
                pd.Timestamp("1990-01-01"),
                pd.Timestamp("1992-01-01"),
            ],
            "freq": ["A", "A"],
            "target": [
                [float(i) for i in range(20)],
                [float(100 + i) for i in range(22)],
            ],
        }
    )
    m4_bytes = _write_arrow(tmp_path / "src" / "m4.arrow", m4_table)
    m4_patched, _ = _install_fake_shards(
        monkeypatch, m4_task, {m4_task.resolved_files[0].path: m4_bytes}
    )
    ents = _forecasting.load_entities(m4_patched, tmp_path / "cache")
    assert len(ents) == 2
    assert ents[0].timestamps is not None
    assert ents[0].timestamps[0] == pd.Timestamp("1990-12-31")
    assert ents[0].timestamps[1] == pd.Timestamp("1991-12-31")
    parts, mods = _forecasting.load(
        m4_patched, tmp_path / "cache", n_train=20, n_test=None
    )
    assert mods == {"series": "time"}
    assert len(parts[1][1]) == 2  # W=1 per series for M4.
    assert parts[0][0]["series"].iloc[0].ndim == 1

    biz_task = _gift_eval.DATASETS["bizitobs_l2c_h_short"]
    n_steps = 200
    t = np.arange(n_steps, dtype=np.float64)
    biz_table = pa.table(
        {
            "item_id": ["b0"],
            "start": [pd.Timestamp("2022-01-01 00:00:00")],
            "freq": ["H"],
            "target": [[(ci * 10.0 + t).tolist() for ci in range(7)]],
            "past_feat_dynamic_real": [
                [(100.0 + pi + t).tolist() for pi in range(2)]
            ],
        }
    )
    biz_bytes = _write_arrow(tmp_path / "src" / "biz.arrow", biz_table)
    biz_patched, _ = _install_fake_shards(
        monkeypatch, biz_task, {biz_task.resolved_files[0].path: biz_bytes}
    )
    sp = _forecasting.load_split(
        biz_patched, tmp_path / "cache", context_length=32, n_train=40
    )
    X_tr, X_te, y_tr, y_te = sp.select_target("target_3")
    assert X_tr["series"].iloc[0].shape[1] == 9
    assert len(y_te) == 1  # ceil(0.1 * 200 / 48) == 1.
    np.testing.assert_allclose(y_te[0], 30.0 + (n_steps - 1))
    assert np.isfinite(y_tr).all() and len(X_te) == 1

    md_task = _gift_eval.DATASETS["m_dense_h_short"]
    md_table = pa.table(
        {
            "item_id": ["m0"],
            "start": [pd.Timestamp("2022-01-01 00:00:00")],
            "freq": ["H"],
            "target": [t.tolist()],
            "past_feat_dynamic_real": [
                [(50.0 + pi + t).tolist() for pi in range(7)]
            ],
        }
    )
    md_bytes = _write_arrow(tmp_path / "src" / "md.arrow", md_table)
    md_patched, _ = _install_fake_shards(
        monkeypatch, md_task, {md_task.resolved_files[0].path: md_bytes}
    )
    md_sp = _forecasting.load_split(
        md_patched, tmp_path / "cache", context_length=16, n_train=20
    )
    assert md_sp.X_train["series"].iloc[0].shape[1] == 8


def test_gift_eval_three_shard_shared_cache_causality_and_sha_rejection(
    monkeypatch, tmp_path
):
    base_short = _gift_eval.DATASETS["electricity_15t_short"]
    med_task = _gift_eval.DATASETS["electricity_15t_medium"]
    long_task = _gift_eval.DATASETS["electricity_15t_long"]
    assert (base_short.horizon, med_task.horizon, long_task.horizon) == (
        48,
        480,
        720,
    )
    assert len(base_short.resolved_files) == 1
    synth_files = tuple(
        _forecasting.ForecastFile(
            f"electricity/15T/part-{si}-of-00003.arrow", "a" * 64, 1
        )
        for si in range(3)
    )
    short_task = dataclasses.replace(base_short, files=synth_files)

    n_steps = 1600
    t = np.arange(n_steps, dtype=np.float64)
    payloads: dict[str, bytes] = {}
    for si, spec in enumerate(short_task.resolved_files):
        tbl = pa.table(
            {
                "item_id": [f"e{si}"],
                "start": [pd.Timestamp("2020-01-01 00:00:00")],
                "freq": ["15T"],
                "target": [(si * 1000.0 + t + np.sin(t / 10.0)).tolist()],
            }
        )
        payloads[spec.path] = _write_arrow(
            tmp_path / "src" / f"shard_{si}.arrow", tbl
        )

    patched_short, calls = _install_fake_shards(
        monkeypatch, short_task, payloads
    )
    patched_med = dataclasses.replace(med_task, files=patched_short.files)
    patched_long = dataclasses.replace(long_task, files=patched_short.files)
    cache = tmp_path / "cache"

    sp_s = _forecasting.load_split(patched_short, cache, n_train=64)
    assert len(calls) == 3
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    sp_m = _forecasting.load_split(patched_med, cache, n_train=64)
    sp_l = _forecasting.load_split(patched_long, cache, n_train=64)
    assert len(calls) == 3  # All 3 terms share the same 3 cached shards.
    assert len(sp_s.X_test) == 3 * 4
    assert len(sp_m.X_test) == 3 * 1
    assert len(sp_l.X_test) == 3 * 1

    # Causality poison check on short split.
    ents = _forecasting.load_entities(patched_short, cache)
    cutoff = min(
        e.timestamps[int(sp_s.test_origins[sp_s.test_entity_idx == ei][0])]  # type: ignore[index]
        for ei, e in enumerate(ents)
    )
    poisoned = []
    for e in ents:
        assert e.timestamps is not None
        arr = e.values["target"].copy()
        arr[e.timestamps > cutoff] = 1e9
        poisoned.append(
            _forecasting.EntitySeries(
                e.entity_id, e.timestamps, {"target": arr}, e.static
            )
        )
    sp_p = _forecasting.build_split(patched_short, poisoned, n_train=64)
    c_tr, _, cy_tr, _ = sp_s.select_target("target")
    p_tr, _, py_tr, _ = sp_p.select_target("target")
    np.testing.assert_array_equal(cy_tr, py_tr)
    pd.testing.assert_frame_equal(
        c_tr.drop(columns=["series"]), p_tr.drop(columns=["series"])
    )
    for a, b in zip(c_tr["series"], p_tr["series"], strict=True):
        np.testing.assert_array_equal(a, b)

    # Corrupted shard rejected and unlinked.
    corrupt_files = (
        dataclasses.replace(patched_short.files[0], sha256="0" * 64),
        patched_short.files[1],
        patched_short.files[2],
    )
    corrupt_task = dataclasses.replace(patched_short, files=corrupt_files)
    bad_cache = tmp_path / "bad_cache"
    with pytest.raises(OSError, match="SHA-256"):
        _forecasting.load_entities(corrupt_task, bad_cache)
    assert not (
        bad_cache
        / "gift_eval"
        / _gift_eval.REVISION
        / patched_short.files[0].path
    ).exists()


def test_gift_eval_trusts_arrow_row_count_over_metadata(monkeypatch, tmp_path):
    base = _gift_eval.DATASETS["restaurant_d_short"]
    assert base.n_series == 807
    n_rows = 7
    tbl = pa.table(
        {
            "item_id": [f"r{i}" for i in range(n_rows)],
            "start": [pd.Timestamp("2020-01-01")] * n_rows,
            "freq": ["D"] * n_rows,
            "target": [
                (np.arange(90, dtype=np.float64) + i).tolist()
                for i in range(n_rows)
            ],
        }
    )
    spec = base.resolved_files[0]
    payload = _write_arrow(tmp_path / "src" / "restaurant.arrow", tbl)
    # Pretend task metadata claimed 9 rows while the Arrow file holds 7.
    mismatched = dataclasses.replace(base, n_series=9)
    patched, _ = _install_fake_shards(
        monkeypatch, mismatched, {spec.path: payload}
    )
    ents = _forecasting.load_entities(patched, tmp_path / "cache")
    assert len(ents) == n_rows
    split = _forecasting.build_split(patched, ents, n_train=20)
    assert len(split.X_test) == n_rows


def test_select_train_pairs_binary_search_matches_lexsort_oracle(monkeypatch):
    rng = np.random.default_rng(123)
    base_ts = pd.Timestamp("2020-01-01")
    entities = []
    # Mix of shared grids, shifted starts, duplicate timestamps, and lengths.
    specs = [
        (0, 60, 0),
        (1, 60, 0),
        (2, 45, 5),
        (3, 55, 2),
        (4, 60, 0),
    ]
    for ei, length, shift in specs:
        ts = pd.date_range(
            base_ts + pd.Timedelta(days=shift), periods=length, freq="D"
        )
        if ei == 3:
            # Inject duplicate timestamp ties while keeping monotonic order.
            arr = ts.to_numpy().copy()
            arr[12] = arr[11]
            arr[25] = arr[24]
            ts = pd.DatetimeIndex(arr)
        vals = {"target": rng.normal(size=length).astype(np.float64)}
        entities.append(_forecasting.EntitySeries(f"e{ei}", ts, vals, {}))

    task = _forecasting.ForecastTask(
        name="oracle",
        task_id="oracle",
        suite="gift_eval",
        source="synth",
        repo_id="org/repo",
        revision="0" * 40,
        n_series=len(entities),
        targets=("target",),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=4,
        num_windows=2,
        seasonality=1,
        source_url="https://example.org/",
        default_n_rows=1,
        default_n_features=1,
        file_format="arrow_ipc",
    )
    for cap in (1, 17, 50, 10_000):
        monkeypatch.setattr(_forecasting, "_BINARY_SELECT_THRESHOLD", 10**9)
        sp_lex = _forecasting.build_split(
            task, entities, context_length=8, n_train=cap
        )
        monkeypatch.setattr(_forecasting, "_BINARY_SELECT_THRESHOLD", 0)
        sp_bin = _forecasting.build_split(
            task, entities, context_length=8, n_train=cap
        )
        np.testing.assert_array_equal(
            sp_bin.train_entity_idx, sp_lex.train_entity_idx
        )
        np.testing.assert_array_equal(
            sp_bin.train_origins, sp_lex.train_origins
        )
        np.testing.assert_array_equal(
            sp_bin.train_target_idx, sp_lex.train_target_idx
        )


def test_cached_files_reuses_hf_cache_offline_without_deleting_on_mismatch(
    monkeypatch, tmp_path
):
    huggingface_hub = pytest.importorskip("huggingface_hub")

    task = _gift_eval.DATASETS["restaurant_d_short"]
    spec = task.resolved_files[0]
    ext_file = tmp_path / "hf_hub_cache" / "restaurant.arrow"
    ext_file.parent.mkdir(parents=True)
    payload = b"synthetic-arrow-payload"
    ext_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda **kwargs: str(ext_file),
    )

    def fail_download(**kwargs):
        raise AssertionError("hf_hub_download must not be called on cache hit")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fail_download)

    good_task = dataclasses.replace(
        task,
        files=(dataclasses.replace(spec, sha256=digest),),
    )
    local_dir = tmp_path / "lazy_data_home"
    paths = _forecasting._cached_files(good_task, local_dir)
    assert paths == [ext_file]

    bad_task = dataclasses.replace(
        task,
        files=(dataclasses.replace(spec, sha256="0" * 64),),
    )
    with pytest.raises(OSError, match="SHA-256"):
        _forecasting._cached_files(bad_task, local_dir)
    # External shared HF cache file must NEVER be unlinked on mismatch.
    assert ext_file.is_file()


def test_arrow_ipc_preserves_anchored_weekly_freq(tmp_path):
    base = _gift_eval.DATASETS["electricity_w_short"]
    assert base.freq == "W-FRI"
    # Generic task.freq="W" must not override Arrow row freq="W-FRI".
    generic = dataclasses.replace(base, freq="W")
    tbl = pa.table(
        {
            "item_id": ["s0"],
            "start": [pd.Timestamp("2020-01-03")],  # Friday
            "freq": ["W-FRI"],
            "target": [np.arange(16, dtype=np.float64).tolist()],
        }
    )
    arrow_path = tmp_path / "weekly.arrow"
    _write_arrow(arrow_path, tbl)
    ents = _forecasting._read_arrow_ipc_entities(generic, [arrow_path], pa)
    assert len(ents) == 1
    ts = ents[0].timestamps
    assert ts is not None
    assert (ts.day_of_week == 4).all()
