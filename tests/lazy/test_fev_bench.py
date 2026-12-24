# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for ``fev_bench/<name>`` datasets and ``lazy._forecasting``.

A fake Hugging Face Hub writes small synthetic parquet files matching the
``autogluon/fev_datasets`` layout so every loader, option, checksum, and
causality test runs offline without network access.
"""

import dataclasses
import hashlib
import importlib.util
import math
import pathlib
import re
import subprocess
import sys

import fakes
import numpy as np
import pandas as pd
import pytest

import lazy
from lazy import _checksum
from lazy import _fev_bench
from lazy import _forecasting
from lazy import datasets

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

BENCHMARKS = pathlib.Path(__file__).resolve().parents[2] / "benchmarks"
LIST_COLUMNS = [
    "n_rows",
    "n_features",
    "target",
    "task",
    "description",
    "source",
    "license",
    "url",
]


def _write_parquet(
    path: pathlib.Path,
    *,
    ids: list[str],
    timestamps: list[list[pd.Timestamp]] | None,
    columns: dict[str, list[list[float | None]]],
    static: dict[str, list[object]] | None = None,
) -> bytes:
    """Writes a synthetic parquet file in ``fev_datasets`` layout."""
    data: dict[str, object] = {"id": ids}
    if timestamps is not None:
        data["timestamp"] = timestamps
    data.update(columns)
    if static is not None:
        data.update(static)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(data), path)
    return path.read_bytes()


def _install_fake_hub(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    payload: bytes,
    task: _forecasting.ForecastTask,
    *,
    override_sha256: str | None = None,
) -> list[dict[str, object]]:
    """Patches ``hf_hub_download`` and binds ``task`` in registry tables."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    digest = (
        override_sha256
        if override_sha256 is not None
        else hashlib.sha256(payload).hexdigest()
    )
    patched = dataclasses.replace(task, sha256=digest, size_bytes=len(payload))
    monkeypatch.setitem(_fev_bench.DATASETS, task.name, patched)
    monkeypatch.setitem(_fev_bench.TASKS_BY_ID, task.task_id, patched)
    entry_key = f"{_fev_bench.PREFIX}{task.name}"
    if entry_key in datasets._REGISTRY:
        monkeypatch.setitem(
            datasets._REGISTRY,
            entry_key,
            dataclasses.replace(
                datasets._REGISTRY[entry_key], forecast=patched
            ),
        )
    calls: list[dict[str, object]] = []

    def hf_hub_download(**kwargs: object) -> str:
        calls.append(kwargs)
        dest = pathlib.Path(str(kwargs["local_dir"])) / str(kwargs["filename"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        return str(dest)

    monkeypatch.setattr(
        huggingface_hub, "try_to_load_from_cache", lambda **kwargs: None
    )
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setenv("LAZY_DATA_HOME", str(tmp_path / "home"))
    return calls


def _ett_1w_payload(tmp_path: pathlib.Path) -> bytes:
    """Synthetic two-entity parquet matching ``ETT_1W`` columns and length."""
    n = 104
    ts = [pd.Timestamp("2016-07-01") + pd.Timedelta(weeks=i) for i in range(n)]
    t = np.arange(n, dtype=np.float64)
    cols: dict[str, list[list[float | None]]] = {}
    for ci, name in enumerate(_fev_bench.DATASETS["ett_1w"].targets):
        s0 = (10.0 * ci + t + 0.25 * np.sin(t)).tolist()
        s1 = (1000.0 + 10.0 * ci + 1.5 * t + 0.5 * np.cos(t)).tolist()
        if ci == 0:
            s0[40] = None
            s1[90] = None
        cols[name] = [s0, s1]
    return _write_parquet(
        tmp_path / "src" / "ett_1w.parquet",
        ids=["ETTh1", "ETTh2"],
        timestamps=[ts, ts],
        columns=cols,
    )


def _poison_after_cutoff(
    entities: list[_forecasting.EntitySeries], cutoff_ts: pd.Timestamp
) -> list[_forecasting.EntitySeries]:
    """Corrupts every observation strictly after ``cutoff_ts``."""
    out = []
    for e in entities:
        assert e.timestamps is not None
        mask = e.timestamps > cutoff_ts
        vals = {}
        for col, arr in e.values.items():
            copy = arr.copy()
            copy[mask] = 1e9 + copy[mask]
            vals[col] = copy
        out.append(
            _forecasting.EntitySeries(e.entity_id, e.timestamps, vals, e.static)
        )
    return out


def test_every_fev_bench_dataset_is_listed_with_pinned_hash_and_license():
    listing = datasets.list_datasets()
    assert list(listing.columns) == LIST_COLUMNS
    names = [
        name for name in listing.index if name.startswith(_fev_bench.PREFIX)
    ]
    assert len(names) == 35
    assert len(_fev_bench.REVISION) == 40
    unique_files: dict[str, tuple[str, int]] = {}
    for name in names:
        slug = name.removeprefix(_fev_bench.PREFIX)
        assert slug == slug.lower()
        task = _fev_bench.DATASETS[slug]
        row = listing.loc[name]
        assert task.parquet_path.endswith(".parquet")
        assert re.fullmatch(r"[0-9a-f]{64}", task.sha256)
        assert task.size_bytes > 0
        assert row["n_rows"] == task.default_n_rows > 0
        assert row["n_features"] == task.default_n_features > 0
        assert row["target"] == task.targets[0]
        assert row["task"] == "regression"
        assert row["source"] == f"Hugging Face {_fev_bench.REPO_ID}"
        assert row["license"] == (
            f"other (research only; source: {task.source_url})"
        )
        assert row["url"] == (
            f"https://huggingface.co/datasets/{_fev_bench.REPO_ID}/blob/"
            f"{_fev_bench.REVISION}/{task.parquet_path}"
        )
        assert name not in datasets._SHA256
        assert name not in datasets._SIZES
        unique_files[task.parquet_path] = (task.sha256, task.size_bytes)
    assert len(unique_files) == 31
    assert sum(sz for _, sz in unique_files.values()) == 50_267_995


def test_fake_hub_options_offline_flag_caching_and_return_shapes(
    monkeypatch, tmp_path
):
    task = _fev_bench.DATASETS["ett_1w"]
    payload = _ett_1w_payload(tmp_path)
    calls = _install_fake_hub(monkeypatch, tmp_path, payload, task)
    monkeypatch.setattr(_checksum, "CHECKED", set())
    monkeypatch.setattr(_checksum, "SETTLED_NS", 0)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    train, test = datasets.load_dataset("fev_bench/ett_1w", split=True)
    assert len(calls) == 1
    assert calls[0]["repo_id"] == _fev_bench.REPO_ID
    assert calls[0]["filename"] == task.parquet_path
    assert calls[0]["repo_type"] == "dataset"
    assert calls[0]["revision"] == _fev_bench.REVISION
    assert calls[0]["local_files_only"] is True
    assert train.modalities == test.modalities == {"series": "time"}
    assert train.target == test.target == task.targets[0] == "HUFL"
    assert np.isfinite(train.y).all() and np.isfinite(test.y).all()
    assert train.X.shape[1] == test.X.shape[1] == task.default_n_features
    assert train.X["series"].iloc[0].ndim == 2
    assert train.X["series"].iloc[0].shape[1] == task.n_channels
    assert train.X["series"].iloc[0].dtype == np.float64

    # Second load reads from cache without calling hf_hub_download again.
    X_tr, X_te, y_tr, y_te = datasets.load_dataset(
        "fev_bench/ett_1w",
        split=True,
        return_X_y=True,
        target="OT",
        context_length=16,
        n_train=12,
        n_test=4,
    )
    assert len(calls) == 1
    assert len(X_tr) == len(y_tr) == 12
    assert len(X_te) == len(y_te) == 4
    assert max(len(arr) for arr in X_tr["series"]) <= 16
    assert max(len(arr) for arr in X_te["series"]) <= 16

    # split=False concatenates train and test in order with identical columns.
    whole = datasets.load_dataset(
        "fev_bench/ett_1w",
        split=False,
        target="OT",
        context_length=None,
        n_train=None,
        n_test=None,
    )
    X_full_tr, X_full_te, y_full_tr, y_full_te = datasets.load_dataset(
        "fev_bench/ett_1w",
        split=True,
        return_X_y=True,
        target="OT",
        context_length=None,
        n_train=None,
        n_test=None,
    )
    assert whole.target == "OT"
    assert list(whole.X.columns) == list(X_full_tr.columns)
    assert len(whole) == len(y_full_tr) + len(y_full_te)
    np.testing.assert_array_equal(
        whole.y, np.concatenate([y_full_tr, y_full_te])
    )
    # Explicit HF_HUB_OFFLINE=0 passes local_files_only=False on fresh cache.
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    datasets.load_dataset("fev_bench/ett_1w", data_home=tmp_path / "home2")
    assert len(calls) == 2
    assert calls[1]["local_files_only"] is False


def test_option_validation_and_forbidden_keywords_before_download(monkeypatch):
    def no_download(**kwargs: object) -> str:
        raise AssertionError("hf_hub_download must not be called")

    huggingface_hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", no_download)
    with pytest.raises(TypeError, match="unexpected keywords.*horizon"):
        datasets.load_dataset("fev_bench/ett_1w", horizon=5)
    with pytest.raises(TypeError, match="unexpected keywords.*num_windows"):
        datasets.load_dataset("fev_bench/ett_1w", num_windows=2)
    with pytest.raises(ValueError, match="unknown target 'nope'.*HUFL.*OT"):
        datasets.load_dataset("fev_bench/ett_1w", target="nope")
    for opt in ("context_length", "n_train", "n_test"):
        for bad in (0, -3, True, 1.5, "4"):
            with pytest.raises(ValueError, match=opt):
                datasets.load_dataset("fev_bench/ett_1w", **{opt: bad})


def test_wrong_checksum_unlinks_download_and_refuses_corrupt_cache(
    monkeypatch, tmp_path
):
    task = _fev_bench.DATASETS["ett_1w"]
    payload = _ett_1w_payload(tmp_path)
    huggingface_hub = pytest.importorskip("huggingface_hub")
    written: list[pathlib.Path] = []

    def hf_hub_download(**kwargs: object) -> str:
        dest = pathlib.Path(str(kwargs["local_dir"])) / str(kwargs["filename"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        written.append(dest)
        return str(dest)

    monkeypatch.setattr(
        huggingface_hub, "try_to_load_from_cache", lambda **kwargs: None
    )
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setenv("LAZY_DATA_HOME", str(tmp_path / "home"))
    with pytest.raises(OSError, match=r"ETT/1W/.*expected SHA-256"):
        datasets.load_dataset("fev_bench/ett_1w")
    assert len(written) == 1
    assert not written[0].exists()

    cached = (
        tmp_path
        / "home"
        / "fev_bench"
        / _fev_bench.REVISION
        / task.parquet_path
    )
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(b"corrupted cached parquet")

    def forbid(**kwargs: object) -> str:
        raise AssertionError("must not call hf_hub_download for cached file")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", forbid)
    with pytest.raises(OSError, match=r"expected SHA-256.*Delete"):
        datasets.load_dataset("fev_bench/ett_1w")


def test_missing_pyarrow_names_multabench_extra_before_download():
    code = (
        "import importlib.abc, sys\n"
        "import huggingface_hub\n"
        "def forbid(**kwargs):\n"
        "    raise AssertionError('hf_hub_download must not be called')\n"
        "huggingface_hub.hf_hub_download = forbid\n"
        "class Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] == 'pyarrow':\n"
        "            raise ModuleNotFoundError(\n"
        "                f'No module named {fullname!r}', name=fullname\n"
        "            )\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "from lazy import datasets\n"
        "try:\n"
        "    datasets.load_dataset('fev_bench/ett_1w', split=True)\n"
        "except ImportError as exc:\n"
        "    msg = str(exc)\n"
        "    assert \"pip install 'lazy-tfm[multabench]'\" in msg, msg\n"
        "else:\n"
        "    raise AssertionError('expected ImportError')\n"
        "class BrokenTransitive(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'pyarrow.parquet':\n"
        "            raise ImportError('broken transitive', name='other_dep')\n"
        "sys.meta_path[0] = BrokenTransitive()\n"
        "try:\n"
        "    datasets.load_dataset('fev_bench/ett_1w', split=True)\n"
        "except ImportError as exc:\n"
        "    assert exc.name == 'other_dep'\n"
        "    assert 'lazy-tfm[multabench]' not in str(exc)\n"
        "else:\n"
        "    raise AssertionError('expected ImportError')\n"
    )
    subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )


def test_nonfinite_targets_dropped_and_tabularizer_fits_and_scores(
    monkeypatch, tmp_path
):
    pytest.importorskip("torch")
    fakes.install("tabpfn", monkeypatch)

    task = _fev_bench.DATASETS["ett_1w"]
    payload = _ett_1w_payload(tmp_path)
    _install_fake_hub(monkeypatch, tmp_path, payload, task)
    train, test = datasets.load_dataset("fev_bench/ett_1w", split=True)
    # Row 90 of ETTh2 is None and lands inside the final test window.
    assert np.isfinite(train.y).all()
    assert np.isfinite(test.y).all()
    assert len(test) == 9

    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {col: lazy.time.Statistics() for col in train.modalities},
            n_columns=None,
        ),
        lazy.LazyModel(device="cpu", n_estimators=2, progress=False),
    )
    model.fit(train.X, train.y)
    preds = model.predict(test.X)
    score = model.score(test.X, test.y)
    assert preds.shape == (len(test),)
    assert np.isfinite(preds).all()
    assert np.isfinite(score)

    # training_histories returns causal copies isolated from internal state.
    split = _forecasting.load_split(
        _fev_bench.DATASETS["ett_1w"], tmp_path / "home"
    )
    assert not hasattr(split, "scales")
    assert not hasattr(split, "excluded_targets")
    hists = split.training_histories("HUFL")
    assert len(hists) == 2
    orig = hists[0][0]
    hists[0][0] = -99999.0
    assert split.training_histories("HUFL")[0][0] == orig
    with pytest.raises(ValueError, match="unknown target"):
        split.training_histories("missing")
    desc = datasets.list_datasets().loc["fev_bench/ett_1w", "description"]
    assert "horizon " in desc
    assert " windows, season " in desc
    assert "H=" not in desc and "W=" not in desc and "S=" not in desc


def test_hand_computed_values_for_every_column_and_inf_target(
    monkeypatch, tmp_path
):
    task = _forecasting.ForecastTask(
        name="hand_check",
        task_id="hand_check",
        suite="fev_bench",
        source="synth",
        repo_id=_fev_bench.REPO_ID,
        revision=_fev_bench.REVISION,
        parquet_path="hand_check.parquet",
        sha256="0" * 64,
        size_bytes=0,
        n_series=1,
        targets=("y0",),
        known_dynamic_columns=("k0",),
        past_dynamic_columns=("p0",),
        static_columns=("site",),
        horizon=2,
        num_windows=3,
        seasonality=4,
        source_url="https://example.invalid",
    )
    ts = [
        pd.Timestamp("2024-03-01 22:00:00+00:00") + pd.Timedelta(hours=i)
        for i in range(14)
    ]
    y0: list[float | None] = [
        10.0,
        11.0,
        12.0,
        13.0,
        14.0,
        float("nan"),
        16.0,
        17.0,
        18.0,
        19.0,
        20.0,
        21.0,
        22.0,
        float("inf"),
    ]
    k0: list[float | None] = [100.0 + t for t in range(14)]
    p0: list[float | None] = [200.0 + t for t in range(14)]
    payload = _write_parquet(
        tmp_path / "src" / "hand_check.parquet",
        ids=["e0"],
        timestamps=[ts],
        columns={"y0": [y0], "k0": [k0], "p0": [p0]},
        static={"site": ["alpha"]},
    )
    entry_key = "fev_bench/hand_check"
    monkeypatch.setitem(
        datasets._REGISTRY,
        entry_key,
        datasets._Entry(
            data_id=None,
            target="y0",
            n_rows=0,
            n_features=19,
            description="synthetic hand check",
            license="other",
            citation="test",
            forecast=task,
            options=frozenset(
                {"target", "context_length", "n_train", "n_test"}
            ),
            has_split=True,
            task="regression",
        ),
    )
    _install_fake_hub(monkeypatch, tmp_path, payload, task)
    train, test = datasets.load_dataset(
        entry_key,
        split=True,
        target="y0",
        context_length=4,
        n_train=None,
        n_test=None,
    )
    expected_cols = [
        "site",
        "origin_hour_sin",
        "origin_hour_cos",
        "origin_dow_sin",
        "origin_dow_cos",
        "origin_doy_sin",
        "origin_doy_cos",
        "origin_elapsed_days",
        "target_hour_sin",
        "target_hour_cos",
        "target_dow_sin",
        "target_dow_cos",
        "target_doy_sin",
        "target_doy_cos",
        "target_elapsed_days",
        "known_target__k0",
        "target_last_value",
        "target_seasonal_lag",
        "series",
    ]
    assert list(train.X.columns) == expected_cols
    assert list(test.X.columns) == expected_cols
    # Train t0=3 (tt=5) is NaN and dropped; test t0=11 (tt=13) is +inf.
    tr_origins = [0, 1, 2, 4, 5]
    te_origins = [7, 9]
    np.testing.assert_array_equal(train.y, [12.0, 13.0, 14.0, 16.0, 17.0])
    np.testing.assert_array_equal(test.y, [19.0, 21.0])

    def check_part(
        frame: pd.DataFrame,
        origins: list[int],
        expected_last: list[float],
        expected_lag: list[float],
    ) -> None:
        assert len(frame) == len(origins)
        for row_idx, t0 in enumerate(origins):
            tt = t0 + 2
            row = frame.iloc[row_idx]
            assert row["site"] == "alpha"
            for prefix, step in (("origin", t0), ("target", tt)):
                naive = ts[step].tz_convert("UTC").tz_localize(None)
                hour = float(naive.hour)
                dow = float(naive.day_of_week)
                doy = float(naive.day_of_year - 1)
                elapsed = (naive - pd.Timestamp(0)) / pd.Timedelta(days=1)
                expected_cal = {
                    f"{prefix}_hour_sin": math.sin(2.0 * math.pi * hour / 24.0),
                    f"{prefix}_hour_cos": math.cos(2.0 * math.pi * hour / 24.0),
                    f"{prefix}_dow_sin": math.sin(2.0 * math.pi * dow / 7.0),
                    f"{prefix}_dow_cos": math.cos(2.0 * math.pi * dow / 7.0),
                    f"{prefix}_doy_sin": math.sin(2.0 * math.pi * doy / 365.25),
                    f"{prefix}_doy_cos": math.cos(2.0 * math.pi * doy / 365.25),
                    f"{prefix}_elapsed_days": float(elapsed),
                }
                for col, val in expected_cal.items():
                    np.testing.assert_allclose(
                        row[col], val, rtol=0, atol=1e-12
                    )
            assert row["known_target__k0"] == 100.0 + tt
            np.testing.assert_allclose(
                row["target_last_value"],
                expected_last[row_idx],
                rtol=0,
                atol=0,
                equal_nan=True,
            )
            np.testing.assert_allclose(
                row["target_seasonal_lag"],
                expected_lag[row_idx],
                rtol=0,
                atol=0,
                equal_nan=True,
            )
            start = max(0, t0 - 3)
            expected_series = np.array(
                [[y0[t], p0[t], k0[t]] for t in range(start, t0 + 1)],
                dtype=np.float64,
            )
            actual_series = row["series"]
            assert actual_series.dtype == np.float64
            np.testing.assert_array_equal(actual_series, expected_series)

    check_part(
        train.X,
        tr_origins,
        [10.0, 11.0, 12.0, 14.0, 14.0],
        [float("nan"), float("nan"), 10.0, 12.0, 13.0],
    )
    check_part(
        test.X,
        te_origins,
        [17.0, 19.0],
        [float("nan"), 17.0],
    )


def test_empty_finite_split_raises_value_error(monkeypatch, tmp_path):
    task = _forecasting.ForecastTask(
        name="empty_check",
        task_id="empty_check",
        suite="fev_bench",
        source="synth",
        repo_id=_fev_bench.REPO_ID,
        revision=_fev_bench.REVISION,
        parquet_path="empty_check.parquet",
        sha256="0" * 64,
        size_bytes=0,
        n_series=1,
        targets=("y0",),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=2,
        num_windows=2,
        seasonality=4,
        source_url="https://example.invalid",
    )
    ts = [pd.Timestamp("2024-01-01") + pd.Timedelta(hours=i) for i in range(12)]
    # min_orig=1 (n_channels=1, max_tr=5): train t0=1 (tt=3) is NaN;
    # test t0=7 (tt=9) is +inf.
    y0: list[float | None] = [
        1.0,
        2.0,
        3.0,
        float("nan"),
        5.0,
        6.0,
        7.0,
        8.0,
        9.0,
        float("inf"),
        11.0,
        12.0,
    ]
    payload = _write_parquet(
        tmp_path / "src" / "empty_check.parquet",
        ids=["e0"],
        timestamps=[ts],
        columns={"y0": [y0]},
    )
    entry_key = "fev_bench/empty_check"
    monkeypatch.setitem(
        datasets._REGISTRY,
        entry_key,
        datasets._Entry(
            data_id=None,
            target="y0",
            n_rows=0,
            n_features=16,
            description="synthetic empty finite check",
            license="other",
            citation="test",
            forecast=task,
            options=frozenset(
                {"target", "context_length", "n_train", "n_test"}
            ),
            has_split=True,
            task="regression",
        ),
    )
    _install_fake_hub(monkeypatch, tmp_path, payload, task)
    with pytest.raises(ValueError, match="n_train"):
        datasets.load_dataset(entry_key, split=True, n_train=1)
    with pytest.raises(ValueError, match="n_test"):
        datasets.load_dataset(entry_key, split=True, n_test=1)


def test_univariate_series_is_1d_and_multivariate_is_2d():
    n = 30
    ts = pd.date_range("2024-01-01", periods=n, freq="h")
    uni_task = _forecasting.ForecastTask(
        name="uni",
        task_id="uni",
        suite="synth",
        source="synth",
        repo_id="org/repo",
        revision="0" * 40,
        parquet_path="uni.parquet",
        sha256="0" * 64,
        size_bytes=0,
        n_series=1,
        targets=("y",),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=2,
        num_windows=2,
        seasonality=4,
        source_url="https://example.invalid",
    )
    ent_uni = [
        _forecasting.EntitySeries(
            "s0", ts, {"y": np.arange(n, dtype=np.float64)}, {}
        )
    ]
    sp_uni = _forecasting.build_split(uni_task, ent_uni, context_length=8)
    X_tr, X_te, _, _ = sp_uni.select_target("y")
    assert X_tr["series"].iloc[0].ndim == 1
    assert X_te["series"].iloc[0].shape == (8,)
    assert X_tr["series"].iloc[0].dtype == np.float64

    tab = lazy.Tabularizer({"series": lazy.time.Statistics()}, n_columns=None)
    feats = tab.fit_transform(X_tr)
    assert feats.shape[0] == len(X_tr)

    multi_task = dataclasses.replace(uni_task, past_dynamic_columns=("p0",))
    ent_multi = [
        _forecasting.EntitySeries(
            "s0",
            ts,
            {
                "y": np.arange(n, dtype=np.float64),
                "p0": np.arange(n, dtype=np.float64) * 2.0,
            },
            {},
        )
    ]
    sp_multi = _forecasting.build_split(multi_task, ent_multi, context_length=8)
    Xm_tr, _, _, _ = sp_multi.select_target("y")
    assert Xm_tr["series"].iloc[0].ndim == 2
    assert Xm_tr["series"].iloc[0].shape[1] == 2


def test_poison_causality_on_load_dataset_and_mutation_detection(
    monkeypatch, tmp_path
):
    task = _fev_bench.DATASETS["uci_air_quality_1d"]
    n = 400
    ts = [pd.Timestamp("2004-03-10") + pd.Timedelta(days=i) for i in range(n)]
    t = np.arange(n, dtype=np.float64)
    cols = {
        c: [(10.0 * idx + t + 0.1 * np.sin(t)).tolist()]
        for idx, c in enumerate(task.series_columns)
    }
    clean_bytes = _write_parquet(
        tmp_path / "clean.parquet",
        ids=["sensor0"],
        timestamps=[ts],
        columns=cols,
    )
    _install_fake_hub(monkeypatch, tmp_path, clean_bytes, task)
    task = _fev_bench.DATASETS["uci_air_quality_1d"]
    clean_sp = _forecasting.load_split(task, tmp_path / "home")
    c_tr, c_te, cy_tr, cy_te = datasets.load_dataset(
        "fev_bench/uci_air_quality_1d", split=True, return_X_y=True
    )
    ents = _forecasting.load_entities(task, tmp_path / "home")

    # Verify load_dataset outputs match poisoning after t0 / t0+H / global cut.
    for ri in range(len(c_te)):
        ei = int(clean_sp.test_entity_idx[ri])
        t0 = int(clean_sp.test_origins[ri])
        ts_t0 = ents[ei].timestamps[t0]
        ts_tgt = ents[ei].timestamps[t0 + task.horizon]
        sp_t0 = _forecasting.build_split(
            task, _poison_after_cutoff(ents, ts_t0)
        )
        sp_tgt = _forecasting.build_split(
            task, _poison_after_cutoff(ents, ts_tgt)
        )
        _, p_te_t0, _, _ = sp_t0.select_target(task.targets[0])
        _, p_te_tgt, _, _ = sp_tgt.select_target(task.targets[0])
        np.testing.assert_allclose(
            c_te["series"].iloc[ri], p_te_t0["series"].iloc[ri], equal_nan=True
        )
        for col in c_te.columns:
            if col == "series":
                continue
            ref = p_te_tgt if col.startswith("known_target__") else p_te_t0
            np.testing.assert_allclose(
                c_te[col].iloc[ri], ref[col].iloc[ri], equal_nan=True
            )

    cutoff = min(
        ents[int(ei)].timestamps[int(oi)]
        for ei, oi in zip(
            clean_sp.test_entity_idx, clean_sp.test_origins, strict=True
        )
    )
    sp_g = _forecasting.build_split(task, _poison_after_cutoff(ents, cutoff))
    p_tr_g, _, py_tr_g, _ = sp_g.select_target(task.targets[0])
    np.testing.assert_allclose(cy_tr, py_tr_g, equal_nan=True)
    for ri in range(len(c_tr)):
        np.testing.assert_allclose(
            c_tr["series"].iloc[ri], p_tr_g["series"].iloc[ri], equal_nan=True
        )

    # Confirm causality check catches injected leaks on selected frames.
    def check_against_poison(X_tr_m, X_te_m, y_tr_m):
        np.testing.assert_allclose(y_tr_m, py_tr_g, equal_nan=True)
        for ri in range(len(X_te_m)):
            ei = int(clean_sp.test_entity_idx[ri])
            t0 = int(clean_sp.test_origins[ri])
            ts_t0 = ents[ei].timestamps[t0]
            ts_tgt = ents[ei].timestamps[t0 + task.horizon]
            _, r0, _, _ = _forecasting.build_split(
                task, _poison_after_cutoff(ents, ts_t0)
            ).select_target(task.targets[0])
            _, rt, _, _ = _forecasting.build_split(
                task, _poison_after_cutoff(ents, ts_tgt)
            ).select_target(task.targets[0])
            np.testing.assert_allclose(
                X_te_m["series"].iloc[ri], r0["series"].iloc[ri], equal_nan=True
            )
            for col in X_te_m.columns:
                if col == "series":
                    continue
                ref = rt if col.startswith("known_target__") else r0
                np.testing.assert_allclose(
                    X_te_m[col].iloc[ri], ref[col].iloc[ri], equal_nan=True
                )

    bad_series = c_te.copy()
    arr0 = bad_series["series"].iloc[0].copy()
    arr0[-1, 0] = 999999.0
    bad_series.iat[0, bad_series.columns.get_loc("series")] = arr0
    with pytest.raises(AssertionError):
        check_against_poison(c_tr, bad_series, cy_tr)

    for leak_col in (
        "known_target__T",
        "target_last_value",
        "target_seasonal_lag",
    ):
        bad_df = c_te.copy()
        bad_df.loc[bad_df.index[0], leak_col] = 999999.0
        with pytest.raises(AssertionError):
            check_against_poison(c_tr, bad_df, cy_tr)

    bad_y = cy_tr.copy()
    bad_y[-1] = 999999.0
    with pytest.raises(AssertionError):
        check_against_poison(c_tr, c_te, bad_y)


def test_load_dataset_parity_with_benchmark_script(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    spec = importlib.util.spec_from_file_location(
        "fev_bench_parity", BENCHMARKS / "fev_bench.py"
    )
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bench
    try:
        spec.loader.exec_module(bench)
        task = _fev_bench.DATASETS["ett_1w"]
        payload = _ett_1w_payload(tmp_path)
        _install_fake_hub(monkeypatch, tmp_path, payload, task)
        patched = _fev_bench.DATASETS["ett_1w"]
        ents = bench.load_fev_task(patched, str(tmp_path / "home"))
        tbl = bench.build_task_table(
            patched, ents, context_length=512, n_train=512, n_test=None
        )
        for tgt in patched.targets:
            ds_tr, ds_te = datasets.load_dataset(
                "fev_bench/ett_1w", split=True, target=tgt
            )
            assert ds_tr.target == tgt
            assert ds_te.target == tgt
            b_tr, b_te = bench._target_features(tbl, tgt)
            fin_tr = np.isfinite(tbl.y_train[tgt])
            fin_te = np.isfinite(tbl.y_test[tgt])
            pd.testing.assert_frame_equal(
                ds_tr.X.drop(columns=["series"]),
                b_tr.iloc[fin_tr].reset_index(drop=True),
            )
            pd.testing.assert_frame_equal(
                ds_te.X.drop(columns=["series"]),
                b_te.iloc[fin_te].reset_index(drop=True),
            )
            np.testing.assert_array_equal(ds_tr.y, tbl.y_train[tgt][fin_tr])
            np.testing.assert_array_equal(ds_te.y, tbl.y_test[tgt][fin_te])
            for a, b in zip(
                ds_tr.X["series"],
                tbl.X_train["series"].iloc[fin_tr],
                strict=True,
            ):
                np.testing.assert_array_equal(a, b)
            for a, b in zip(
                ds_te.X["series"],
                tbl.X_test["series"].iloc[fin_te],
                strict=True,
            ):
                np.testing.assert_array_equal(a, b)
    finally:
        sys.modules.pop(spec.name, None)


def _write_arrow_stream(path: pathlib.Path, table: object) -> bytes:
    """Writes a synthetic Arrow IPC stream file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with pa.OSFile(str(path), "wb") as sink:
        with pa.ipc.new_stream(sink, table.schema) as writer:  # type: ignore[attr-defined]
            writer.write_table(table)
    return path.read_bytes()


def test_forecast_task_multifile_properties_and_empty_error(tmp_path):
    legacy = _forecasting.ForecastTask(
        "pos",
        "pos_id",
        "fev_bench",
        "synth",
        "org/repo",
        "0" * 40,
        "a/train.parquet",
        "a" * 64,
        123,
        1,
        ("y",),
        (),
        (),
        (),
        2,
        3,
        1,
        "https://example.invalid",
    )
    assert legacy.resolved_files == (
        _forecasting.ForecastFile("a/train.parquet", "a" * 64, 123),
    )
    assert legacy.total_size_bytes == 123
    assert legacy.url.endswith("/a/train.parquet")

    multi = _forecasting.ForecastTask(
        name="multi",
        task_id="multi_id",
        suite="gift_eval",
        source="synth",
        repo_id="org/repo",
        revision="1" * 40,
        files=(
            _forecasting.ForecastFile("d/s0.arrow", "b" * 64, 100),
            _forecasting.ForecastFile("d/s1.arrow", "c" * 64, 250),
        ),
        file_format="arrow_ipc",
        targets=("target",),
    )
    assert multi.total_size_bytes == 350
    assert multi.url.endswith("/d/s0.arrow")

    empty = dataclasses.replace(multi, files=(), parquet_path="")
    assert empty.resolved_files == ()
    with pytest.raises(ValueError, match="defines no files"):
        _forecasting.load_entities(empty, tmp_path)

    bad_fmt = dataclasses.replace(multi, file_format="csv")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported file_format"):
        _forecasting.load_entities(bad_fmt, tmp_path)


def test_arrow_ipc_multishard_packed_targets_and_freq_normalization(
    monkeypatch, tmp_path
):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    assert _forecasting._normalize_freq("15T") == "15min"
    assert _forecasting._normalize_freq("10S") == "10s"
    assert _forecasting._normalize_freq("H") == "h"
    assert _forecasting._normalize_freq("M") == "ME"
    assert _forecasting._normalize_freq("Q") == "QE"
    assert _forecasting._normalize_freq("A") == "YE"
    assert _forecasting._normalize_freq("A-DEC") == "YE-DEC"
    assert _forecasting._normalize_freq("W-WED") == "W-WED"

    t0 = pa.table(
        {
            "item_id": ["s0"],
            "start": [pd.Timestamp("2024-01-01 02:00:00+02:00")],
            "freq": ["15T"],
            "target": [
                [
                    [1.0, 2.0, None, 4.0, 5.0, 6.0],
                    [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
                ]
            ],
            "past_feat_dynamic_real": [
                [[100.0, 101.0, 102.0, 103.0, 104.0, 105.0]]
            ],
        }
    )
    t1 = pa.table(
        {
            "item_id": ["s1"],
            "start": [pd.Timestamp("2024-01-01 00:00:00+00:00")],
            "freq": ["15T"],
            "target": [
                [
                    [7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
                    [70.0, 80.0, 90.0, 100.0, 110.0, 120.0],
                ]
            ],
            "past_feat_dynamic_real": [
                [[200.0, 201.0, 202.0, 203.0, 204.0, 205.0]]
            ],
        }
    )
    b0 = _write_arrow_stream(tmp_path / "src" / "s0.arrow", t0)
    b1 = _write_arrow_stream(tmp_path / "src" / "s1.arrow", t1)
    payloads = {"d/s0.arrow": b0, "d/s1.arrow": b1}
    task = _forecasting.ForecastTask(
        name="packed_demo",
        task_id="packed_demo",
        suite="gift_eval",
        source="synth",
        repo_id="org/repo",
        revision="2" * 40,
        n_series=2,
        targets=("c0", "c1"),
        past_dynamic_columns=("p0",),
        horizon=2,
        num_windows=1,
        seasonality=4,
        files=(
            _forecasting.ForecastFile(
                "d/s0.arrow", hashlib.sha256(b0).hexdigest(), len(b0)
            ),
            _forecasting.ForecastFile(
                "d/s1.arrow", hashlib.sha256(b1).hexdigest(), len(b1)
            ),
        ),
        file_format="arrow_ipc",
        freq="15T",
    )

    def hf_hub_download(**kwargs: object) -> str:
        name = str(kwargs["filename"])
        dest = pathlib.Path(str(kwargs["local_dir"])) / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payloads[name])
        return str(dest)

    monkeypatch.setattr(
        huggingface_hub, "try_to_load_from_cache", lambda **kwargs: None
    )
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    entities = _forecasting.load_entities(task, tmp_path / "cache")
    assert [e.entity_id for e in entities] == ["s0", "s1"]
    assert entities[0].timestamps is not None
    assert entities[0].timestamps.tz is None
    assert entities[0].timestamps[0] == pd.Timestamp("2024-01-01 00:00:00")
    assert entities[0].timestamps[1] == pd.Timestamp("2024-01-01 00:15:00")
    assert np.isnan(entities[0].values["c0"][2])
    np.testing.assert_array_equal(
        entities[1].values["p0"],
        np.array([200.0, 201.0, 202.0, 203.0, 204.0, 205.0]),
    )

    bad_task = dataclasses.replace(
        task,
        files=(
            _forecasting.ForecastFile("d/s0.arrow", "0" * 64, len(b0)),
            task.files[1],
        ),
    )
    with pytest.raises(OSError, match="SHA-256"):
        _forecasting.load_entities(bad_task, tmp_path / "bad_cache")
    assert not (
        tmp_path / "bad_cache" / "gift_eval" / ("2" * 40) / "d/s0.arrow"
    ).exists()


def test_dynamic_num_windows_and_explicit_offset_oracles():
    assert _forecasting._dynamic_num_windows(100, 10) == 1
    assert _forecasting._dynamic_num_windows(101, 10) == 2
    assert _forecasting._dynamic_num_windows(5000, 5) == 20

    np.testing.assert_array_equal(
        _forecasting._entity_test_origins(100, 10, 3, offset=-30),
        np.array([69, 79, 89]),
    )
    np.testing.assert_array_equal(
        _forecasting._entity_test_origins(100, 10, None, offset=60),
        np.array([59, 69, 79, 89]),
    )
    with pytest.raises(ValueError, match="no past observations"):
        _forecasting._entity_test_origins(10, 2, 1, offset=-10)
    with pytest.raises(ValueError, match="no horizon=5 test window"):
        _forecasting._entity_test_origins(10, 5, 1, offset=-3)

    task = _forecasting.ForecastTask(
        name="dyn",
        task_id="dyn",
        suite="gift_eval",
        source="synth",
        repo_id="org/repo",
        revision="3" * 40,
        n_series=1,
        targets=("target",),
        horizon=5,
        num_windows=None,
        seasonality=1,
    )
    ent = _forecasting.EntitySeries(
        "s0",
        pd.date_range("2024-01-01", periods=105, freq="D"),
        {"target": np.arange(105, dtype=np.float64)},
        {},
    )
    sp = _forecasting.build_split(task, [ent], context_length=16, n_train=None)
    # ceil(0.1 * 105 / 5) == 3 windows ending at index 104.
    np.testing.assert_array_equal(sp.test_origins, np.array([89, 94, 99]))
    np.testing.assert_array_equal(sp.test_target_idx, np.array([94, 99, 104]))
