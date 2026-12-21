# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""PYRREGULAR datasets loaded offline through lazy.datasets.

A fake Hugging Face Hub writes small HDF5 files in the sparse xarray layout
described by ``fspinna/pyrregular``'s ``io_utils.py`` so every loader test
runs offline without downloading real benchmark files.
"""

import dataclasses
import hashlib
import os
import pathlib
import re
import warnings

import h5py
import numpy as np
import pandas as pd
import pytest

import lazy
from lazy import _checksum
from lazy import _inputs
from lazy import _pyrregular
from lazy import datasets


def _write_pyrregular_h5(
    path: pathlib.Path,
    *,
    data: np.ndarray,
    coords: np.ndarray,
    shape: tuple[int, int, int],
    dims: tuple[str, str, str],
    ts_ids: np.ndarray,
    signal_ids: np.ndarray,
    time_ids: np.ndarray,
    target_name: str,
    target_vals: np.ndarray,
    split_name: str,
    split_vals: np.ndarray,
    write_time_unit: bool = True,
    write_time_type: bool = True,
) -> bytes:
    """Writes a synthetic HDF5 file matching pyrregular's layout."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("data", data=np.asarray(data, dtype=np.float64))
        handle.create_dataset("coords", data=np.asarray(coords, dtype=np.int64))
        handle.attrs["__shape"] = np.asarray(shape, dtype=np.int64)
        handle.create_dataset("dims", data=np.asarray(dims, dtype="S"))

        coord_map = {
            "ts_id": (("ts_id",), ts_ids),
            "signal_id": (("signal_id",), signal_ids),
            "time_id": (("time_id",), time_ids),
            target_name: (("ts_id",), target_vals),
            split_name: (("ts_id",), split_vals),
        }
        for name, (coord_dims, raw_values) in coord_map.items():
            values = np.asarray(raw_values)
            if values.dtype.kind == "M":
                if write_time_unit:
                    unit = np.datetime_data(values.dtype)[0]
                    handle.attrs[f"__{name}/unit"] = unit
                if write_time_type:
                    handle.attrs[f"__{name}/type"] = "M"
                stored = values.astype("int64")
            elif values.dtype.kind == "U":
                handle.attrs[f"__{name}/type"] = "U"
                stored = values.astype("S")
            else:
                if name != "time_id" or write_time_type:
                    handle.attrs[f"__{name}/type"] = values.dtype.kind
                stored = values
            handle.create_dataset(f"coords_xarray/{name}", data=stored)
            handle.create_dataset(
                f"coords_xarray_dims/{name}",
                data=np.asarray(coord_dims, dtype="S"),
            )
    return path.read_bytes()


def _install_fake_hub(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    payload: bytes,
    table: _pyrregular.Table,
) -> list[dict[str, object]]:
    """Patches huggingface_hub.hf_hub_download and pins table.sha256."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    digest = hashlib.sha256(payload).hexdigest()
    patched = _pyrregular.Table(
        **{
            **{
                field.name: getattr(table, field.name)
                for field in table.__dataclass_fields__.values()
            },
            "sha256": digest,
        }
    )
    monkeypatch.setitem(_pyrregular.DATASETS, table.name, patched)
    entry_key = f"{_pyrregular.PREFIX}{table.name}"
    monkeypatch.setitem(
        datasets._REGISTRY,
        entry_key,
        dataclasses.replace(datasets._REGISTRY[entry_key], pyrregular=patched),
    )
    calls: list[dict[str, object]] = []

    def hf_hub_download(**kwargs: object) -> str:
        calls.append(kwargs)
        dest = pathlib.Path(str(kwargs["local_dir"])) / str(kwargs["filename"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        return str(dest)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setenv("LAZY_DATA_HOME", str(tmp_path / "home"))
    return calls


def test_every_pyrregular_dataset_is_listed_with_pinned_hash_and_license():
    listing = datasets.list_datasets()
    names = [
        name for name in listing.index if name.startswith(_pyrregular.PREFIX)
    ]
    assert len(names) == 34
    assert len(_pyrregular.REVISION) == 40
    for name in names:
        key = name.removeprefix(_pyrregular.PREFIX)
        table = _pyrregular.DATASETS[key]
        row = listing.loc[name]
        assert table.filename.endswith(".h5")
        assert re.fullmatch(r"[0-9a-f]{64}", table.sha256)
        assert row["n_rows"] == table.n_rows > 0
        assert row["n_features"] == 1
        assert row["task"] == "classification"
        assert row["target"] == table.target
        assert row["license"] == table.license and len(row["license"]) > 0
        assert row["source"] == f"Hugging Face {_pyrregular.REPO_ID}"
        assert _pyrregular.REVISION in row["url"]
        assert row["url"].endswith(f"/data_final/{table.filename}")
        assert name not in datasets._SHA256
        assert name not in datasets._SIZES


def test_loads_datetime_dataset_as_long_frames_and_passes_to_lazy_time(
    monkeypatch, tmp_path
):
    table = _pyrregular.DATASETS["garment"]
    times = np.array(
        [
            "2023-01-01T00:00:00",
            "2023-01-01T01:00:00",
            "2023-01-01T03:30:00",
            "2023-01-02T00:00:00",
        ],
        dtype="datetime64[ns]",
    )
    # 5 series (index 2 intentionally empty -> None), 2 channels, 4 timestamps.
    # Indices: (ts_idx, signal_idx, time_idx).
    coords = np.array(
        [
            [0, 0, 0, 1, 1, 3, 3, 4, 4],
            [0, 0, 1, 0, 1, 0, 1, 0, 0],
            [0, 2, 1, 0, 3, 1, 2, 0, 2],
        ],
        dtype=np.int64,
    )
    data = np.array(
        [1.0, 2.5, 10.0, 3.0, 12.0, 4.0, 14.0, 5.0, 6.0], dtype=np.float64
    )
    payload = _write_pyrregular_h5(
        tmp_path / "src" / table.filename,
        data=data,
        coords=coords,
        shape=(5, 2, 4),
        dims=("ts_id", "signal_id", "time_id"),
        ts_ids=np.array(["s0", "s1", "s2", "s3", "s4"]),
        signal_ids=np.array(["temp", "flow"]),
        time_ids=times,
        target_name=table.target,
        target_vals=np.array([0, 1, 0, 1, 0], dtype=np.int64),
        split_name=table.split,
        split_vals=np.array(["train", "train", "train", "test", "test"]),
    )
    calls = _install_fake_hub(monkeypatch, tmp_path, payload, table)

    ds = datasets.load_dataset("pyrregular/garment")
    assert len(calls) == 1
    assert calls[0]["repo_id"] == _pyrregular.REPO_ID
    assert calls[0]["filename"] == f"data_final/{table.filename}"
    assert calls[0]["repo_type"] == "dataset"
    assert calls[0]["revision"] == _pyrregular.REVISION

    assert ds.modalities == {"series": "time"}
    assert list(ds.X.columns) == ["series"]
    assert ds.X["series"].dtype == object
    assert len(ds.X) == 5
    assert ds.X["series"].iloc[2] is None
    first = ds.X["series"].iloc[0]
    assert isinstance(first, pd.DataFrame)
    assert list(first.columns) == ["time", "channel", "value"]
    assert first["time"].dtype == np.dtype("datetime64[ns]")
    assert isinstance(first["channel"].dtype, pd.CategoricalDtype)
    assert first["channel"].tolist() == ["temp", "flow", "temp"]
    np.testing.assert_array_equal(first["value"].to_numpy(), [1.0, 10.0, 2.5])

    assert isinstance(ds.y, pd.Categorical)
    assert not ds.y.ordered
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _inputs.resolve_task("auto", ds.y) == "classification"
    assert not caught

    train, test = datasets.load_dataset("pyrregular/garment", split=True)
    assert train.X.index.tolist() == [0, 1, 2]
    assert test.X.index.tolist() == [3, 4]
    assert train.modalities == test.modalities == {"series": "time"}
    X_tr, X_te, y_tr, y_te = datasets.load_dataset(
        "pyrregular/garment", split=True, return_X_y=True
    )
    assert len(X_tr) == len(y_tr) == 3
    assert len(X_te) == len(y_te) == 2

    for encoder in (
        lazy.time.Statistics(),
        lazy.time.PowerSpectrum(n_octaves=2),
        lazy.time.CrossChannel(),
    ):
        tab = lazy.Tabularizer(
            {col: encoder for col in train.modalities},
            n_columns=None,
        )
        train_feats = tab.fit_transform(train.X, train.y)
        test_feats = tab.transform(test.X)
        assert train_feats.shape[0] == 3
        assert test_feats.shape[0] == 2
        assert np.isfinite(train_feats.iloc[0].to_numpy()).any()
        assert np.isnan(train_feats.iloc[2].to_numpy()).all()
        assert np.isfinite(test_feats.to_numpy()).any(axis=1).all()


def test_loads_numeric_timestamp_dataset_and_non_default_dim_order(
    monkeypatch, tmp_path
):
    table = _pyrregular.DATASETS["abf"]
    # Permuted dim order: (time_id, ts_id, signal_id).
    coords = np.array(
        [
            [2, 0, 1, 0, 2],
            [0, 0, 1, 1, 1],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    data = np.array([3.0, 1.0, 5.0, 4.0, 6.0], dtype=np.float64)
    payload = _write_pyrregular_h5(
        tmp_path / "src" / table.filename,
        data=data,
        coords=coords,
        shape=(3, 2, 1),
        dims=("time_id", "ts_id", "signal_id"),
        ts_ids=np.array([0, 1], dtype=np.int64),
        signal_ids=np.array(["x"]),
        time_ids=np.array([0.0, 1.5, 4.0], dtype=np.float64),
        target_name=table.target,
        target_vals=np.array([0, 1], dtype=np.int64),
        split_name=table.split,
        split_vals=np.array(["train", "test"]),
    )
    _install_fake_hub(monkeypatch, tmp_path, payload, table)

    ds = datasets.load_dataset("pyrregular/abf")
    s0 = ds.X["series"].iloc[0]
    s1 = ds.X["series"].iloc[1]
    np.testing.assert_array_equal(s0["time"].to_numpy(), [0.0, 4.0])
    np.testing.assert_array_equal(s0["value"].to_numpy(), [1.0, 3.0])
    np.testing.assert_array_equal(s1["time"].to_numpy(), [0.0, 1.5, 4.0])
    np.testing.assert_array_equal(s1["value"].to_numpy(), [4.0, 5.0, 6.0])

    assert "non-commercial research only" in (
        _pyrregular.DATASETS["geolife_supervised"].license
    )
    assert "unconfirmed" in _pyrregular.DATASETS["plaid"].license


def test_split_false_orders_train_before_test_and_split_match_is_exact(
    monkeypatch, tmp_path
):
    table = _pyrregular.DATASETS["abf"]
    # Interleaved splits, plus uppercase "TEST" which must stay in train.
    payload = _write_pyrregular_h5(
        tmp_path / "src" / table.filename,
        data=np.array([10.0, 20.0, 30.0, 40.0]),
        coords=np.array([[0, 1, 2, 3], [0, 0, 0, 0], [0, 0, 0, 0]]),
        shape=(4, 1, 1),
        dims=("ts_id", "signal_id", "time_id"),
        ts_ids=np.array([0, 1, 2, 3]),
        signal_ids=np.array(["s"]),
        time_ids=np.array([0], dtype=np.int64),
        target_name=table.target,
        target_vals=np.array([1, 2, 3, 4], dtype=np.int64),
        split_name=table.split,
        split_vals=np.array(["test", "train", "TEST", "train"]),
        write_time_type=False,
    )
    _install_fake_hub(monkeypatch, tmp_path, payload, table)
    whole = datasets.load_dataset("pyrregular/abf", split=False)
    assert list(whole.y) == [2, 3, 4, 1]
    assert [float(cell["value"].iloc[0]) for cell in whole.X["series"]] == [
        20.0,
        30.0,
        40.0,
        10.0,
    ]
    assert whole.X["series"].iloc[0]["time"].dtype == np.dtype("int64")


def test_missing_time_unit_attr_defaults_datetime_to_ns(monkeypatch, tmp_path):
    table = _pyrregular.DATASETS["garment"]
    times = np.array(
        ["2023-01-01T00:00:00", "2023-01-01T02:00:00"],
        dtype="datetime64[ns]",
    )
    payload = _write_pyrregular_h5(
        tmp_path / "src" / table.filename,
        data=np.array([1.0, 2.0]),
        coords=np.array([[0, 1], [0, 0], [0, 1]]),
        shape=(2, 1, 2),
        dims=("ts_id", "signal_id", "time_id"),
        ts_ids=np.array(["s0", "s1"]),
        signal_ids=np.array(["c0"]),
        time_ids=times,
        target_name=table.target,
        target_vals=np.array([0, 1]),
        split_name=table.split,
        split_vals=np.array(["train", "test"]),
        write_time_unit=False,
    )
    _install_fake_hub(monkeypatch, tmp_path, payload, table)
    ds = datasets.load_dataset("pyrregular/garment")
    np.testing.assert_array_equal(
        ds.X["series"].iloc[0]["time"].to_numpy(), times[:1]
    )
    np.testing.assert_array_equal(
        ds.X["series"].iloc[1]["time"].to_numpy(), times[1:]
    )


def test_second_load_reads_cache_without_downloading(monkeypatch, tmp_path):
    table = _pyrregular.DATASETS["abf"]
    payload = _write_pyrregular_h5(
        tmp_path / "src" / table.filename,
        data=np.array([1.0, 2.0]),
        coords=np.array([[0, 1], [0, 0], [0, 1]]),
        shape=(2, 1, 2),
        dims=("ts_id", "signal_id", "time_id"),
        ts_ids=np.array([0, 1]),
        signal_ids=np.array(["s"]),
        time_ids=np.array([0.0, 1.0]),
        target_name=table.target,
        target_vals=np.array([0, 1]),
        split_name=table.split,
        split_vals=np.array(["train", "test"]),
    )
    calls = _install_fake_hub(monkeypatch, tmp_path, payload, table)
    monkeypatch.setattr(_checksum, "CHECKED", set())
    monkeypatch.setattr(_checksum, "SETTLED_NS", 0)
    digest_calls = 0
    real_digest = hashlib.file_digest

    def counting_digest(stream, alg):
        nonlocal digest_calls
        digest_calls += 1
        return real_digest(stream, alg)

    monkeypatch.setattr(hashlib, "file_digest", counting_digest)
    datasets.load_dataset("pyrregular/abf")
    datasets.load_dataset("pyrregular/abf")
    assert len(calls) == 1
    assert digest_calls == 1

    # Replacing the cached file changes its identity and triggers re-hashing.
    cached = (
        tmp_path
        / "home"
        / "pyrregular"
        / _pyrregular.REVISION
        / "data_final"
        / table.filename
    )
    cached.write_bytes(b"replaced bytes")
    with pytest.raises(OSError, match=r"Delete .* and load it again"):
        datasets.load_dataset("pyrregular/abf")
    assert digest_calls == 2


def test_wrong_checksum_from_download_raises_naming_file_and_cleans_up(
    monkeypatch, tmp_path
):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    written: list[pathlib.Path] = []

    def hf_hub_download(**kwargs: object) -> str:
        dest = pathlib.Path(str(kwargs["local_dir"])) / str(kwargs["filename"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"corrupted bytes")
        written.append(dest)
        return str(dest)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setenv("LAZY_DATA_HOME", str(tmp_path / "home"))
    with pytest.raises(OSError, match=r"Garment\.h5.*expected SHA-256"):
        datasets.load_dataset("pyrregular/garment")
    assert len(written) == 1
    assert not written[0].exists()


def test_corrupted_cached_file_raises_naming_file(monkeypatch, tmp_path):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    table = _pyrregular.DATASETS["garment"]
    cached = (
        tmp_path
        / "home"
        / "pyrregular"
        / _pyrregular.REVISION
        / "data_final"
        / table.filename
    )
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(b"tampered cache")

    def no_call(**kwargs: object) -> str:
        raise AssertionError("Hub download must not be called for cached file")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", no_call)
    monkeypatch.setenv("LAZY_DATA_HOME", str(tmp_path / "home"))
    with pytest.raises(
        OSError, match=rf"{re.escape(str(cached))}.*Garment\.h5.*Delete"
    ):
        datasets.load_dataset("pyrregular/garment")


def test_unexpected_options_are_refused_before_download(monkeypatch):
    def no_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("loader must not run")

    monkeypatch.setattr(_pyrregular, "load", no_load)
    with pytest.raises(TypeError, match="unexpected keywords .'fold'"):
        datasets.load_dataset("pyrregular/garment", fold=0)


def test_malformed_hdf5_missing_dims_or_split_raises(monkeypatch, tmp_path):
    table = _pyrregular.DATASETS["garment"]
    bad_path = tmp_path / "bad.h5"
    with h5py.File(bad_path, "w") as handle:
        handle.create_dataset("data", data=np.array([1.0]))
        handle.create_dataset("coords", data=np.array([[0], [0], [0]]))
        handle.attrs["__shape"] = np.array([1, 1, 1])
    payload = bad_path.read_bytes()
    _install_fake_hub(monkeypatch, tmp_path, payload, table)
    with pytest.raises(
        OSError, match="Garment\\.h5.*missing HDF5 dataset 'dims'"
    ):
        datasets.load_dataset("pyrregular/garment")

    missing_split = _write_pyrregular_h5(
        tmp_path / "missing_split.h5",
        data=np.array([1.0]),
        coords=np.array([[0], [0], [0]]),
        shape=(1, 1, 1),
        dims=("ts_id", "signal_id", "time_id"),
        ts_ids=np.array(["s0"]),
        signal_ids=np.array(["c0"]),
        time_ids=np.array([0.0]),
        target_name=table.target,
        target_vals=np.array([0]),
        split_name="wrong_split",
        split_vals=np.array(["train"]),
    )
    _install_fake_hub(monkeypatch, tmp_path, missing_split, table)
    with pytest.raises(
        OSError, match="Garment\\.h5.*missing coordinate 'split'"
    ):
        datasets.load_dataset(
            "pyrregular/garment", data_home=tmp_path / "home2"
        )


@pytest.mark.skipif(
    os.environ.get("LAZY_RUN_NETWORK_TESTS") != "1",
    reason="set LAZY_RUN_NETWORK_TESTS=1 to run tests that download data",
)
def test_real_pyrregular_garment_loads():
    train, test = datasets.load_dataset("pyrregular/garment", split=True)
    assert train.modalities == test.modalities == {"series": "time"}
    assert len(train) + len(test) == _pyrregular.DATASETS["garment"].n_rows
