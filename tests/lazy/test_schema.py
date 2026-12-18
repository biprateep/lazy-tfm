# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for the read-only fitted schema summary on Tabularizer."""

from __future__ import annotations

import copy
import dataclasses
import pickle
import subprocess
import sys

import fakes as backend_fakes
import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import decomposition
from sklearn import exceptions
from sklearn import preprocessing
import torch

import lazy
from lazy.encoders import _base
from lazy.encoders import _schema
from lazy.encoders import tabularizer

N_ROWS = 40


class _SimpleTextEncoder(_base.BaseEncoder):
    """Unregistered custom text encoder for schema class-name checks."""

    modality = "text"

    def __init__(self, *, batch_size: int = 32, cache: bool = False):
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        return 2

    def _encode(self, items):
        return np.array(
            [
                [float(len(str(item))), float(sum(map(ord, str(item))))]
                for item in items
            ],
            dtype=np.float64,
        )


class _AudioEncoder(_base.BaseEncoder):
    """Custom encoder with a modality outside MODALITIES."""

    modality = "audio"

    def __init__(self, *, batch_size: int = 32, cache: bool = False):
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        return 2

    def _encode(self, items):
        return np.array(
            [[float(np.mean(item)), float(np.std(item))] for item in items],
            dtype=np.float64,
        )


def _sample_table(
    n_rows: int = N_ROWS,
    *,
    constant: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Builds a small mixed-type table with item and scalar columns."""
    rng = np.random.default_rng(0)
    y = rng.normal(size=n_rows)
    mag = 2.0 * y + 0.05 * rng.normal(size=n_rows)
    if constant:
        mag = np.full(n_rows, 3.0)
    levels = pd.Categorical(
        ["low", "mid", "high"] * (n_rows // 3) + ["low"] * (n_rows % 3),
        categories=["low", "mid", "high"],
        ordered=True,
    )
    frame = pd.DataFrame(
        {
            "notes": [f"doc {idx % 5}" for idx in range(n_rows)],
            "custom": [f"item {idx % 4}" for idx in range(n_rows)],
            "mag": mag,
            "flag": [bool(idx % 2) for idx in range(n_rows)],
            "color": pd.Categorical(["r", "g"] * (n_rows // 2)),
            "grade": levels,
        }
    )
    return frame, y


def test_schema_resolves_scalar_dtypes_including_datetime_and_object():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "notes": [f"row {idx}" for idx in range(N_ROWS)],
            "num": rng.normal(size=N_ROWS),
            "flag": [bool(idx % 2) for idx in range(N_ROWS)],
            "cat": pd.Categorical(["a", "b"] * (N_ROWS // 2)),
            "ord": pd.Categorical(
                ["s", "l"] * (N_ROWS // 2),
                categories=["s", "l"],
                ordered=True,
            ),
            "when": pd.date_range("2025-01-01", periods=N_ROWS, freq="D"),
            "obj_num": pd.Series(
                [float(idx) for idx in range(N_ROWS)], dtype=object
            ),
        }
    )
    tab = lazy.Tabularizer(
        {"notes": _SimpleTextEncoder()},
        n_columns=None,
        table="reduce",
        statistics=False,
    ).fit(frame)
    schema = tab.schema_

    assert isinstance(schema, lazy.Schema)
    assert schema["num"].role == "numeric"
    assert schema["flag"].role == "boolean"
    assert schema["cat"].role == "categorical"
    assert schema["ord"].role == "ordered_categorical"
    assert schema["when"].role == "categorical"
    assert schema["obj_num"].role == "categorical"
    for name in ("num", "flag", "cat", "ord", "when", "obj_num"):
        assert not schema[name].declared
        assert not schema[name].dropped
        assert schema[name].encoder is None


def test_schema_records_registered_and_custom_encoder_names():
    frame, _ = _sample_table()
    tab = lazy.Tabularizer(
        {"notes": "text_hashing", "custom": _SimpleTextEncoder()},
        n_columns=None,
        statistics=False,
    ).fit(frame)
    schema = tab.schema_

    assert schema.names == ("notes", "custom", "mag", "flag", "color", "grade")
    assert schema.item_columns == ("notes", "custom")
    assert schema.table_columns == ("mag", "flag", "color", "grade")
    assert schema.dropped_columns == ()
    assert schema["notes"].role == "text"
    assert schema["notes"].declared is True
    assert schema["notes"].dropped is False
    assert schema["notes"].encoder == "text_hashing"
    assert schema["custom"].encoder == "_SimpleTextEncoder"


def test_custom_encoder_with_unlisted_modality_fits_and_records_modality():
    frame = pd.DataFrame(
        {
            "curve": [np.ones(4, dtype=np.float32) for _ in range(30)],
            "mag": np.arange(30, dtype=float),
        }
    )
    tab = lazy.Tabularizer(
        {"curve": _AudioEncoder()}, n_columns=None, statistics=False
    )
    out = tab.fit_transform(frame)

    assert out.shape == (30, 3)
    col = tab.schema_["curve"]
    assert col.role == "audio"
    assert col.declared is True
    assert col.dropped is False
    assert col.encoder == "_AudioEncoder"
    assert tab.schema_.item_columns == ("curve",)
    assert tab.schema_.table_columns == ("mag",)


def test_schema_traces_embedding_and_statistics_outputs_to_item_column():
    rng = np.random.default_rng(10)
    frame = pd.DataFrame(
        {
            "curve": [
                rng.uniform(size=(2, 2, 2)).astype(np.float32)
                for _ in range(N_ROWS)
            ],
            "mag": np.arange(N_ROWS, dtype=float),
        }
    )
    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=2)},
        n_columns=None,
        statistics=True,
        remainder="drop",
    ).fit(frame)
    names = tuple(str(name) for name in tab.get_feature_names_out())

    assert any(name.startswith("curve__statistics__") for name in names)
    assert tab.schema_.output_columns_for("curve") == names


def test_schema_traces_reduced_and_constant_table_columns_to_components():
    frame = pd.DataFrame(
        {
            "notes": [
                f"{'x' * ((idx % 5) + 1)} {idx}" for idx in range(N_ROWS)
            ],
            "mag": np.arange(N_ROWS, dtype=float),
            "temp": np.cos(np.arange(N_ROWS, dtype=float)),
            "flat": np.full(N_ROWS, 5.0),
        }
    )
    tab = lazy.Tabularizer(
        {"notes": _SimpleTextEncoder()},
        n_columns=2,
        table="reduce",
        statistics=False,
    ).fit(frame)
    names = tuple(str(name) for name in tab.get_feature_names_out())
    table_outs = tuple(name for name in names if name.startswith("table__"))

    assert table_outs
    assert tab.schema_.output_columns_for("mag") == table_outs
    assert tab.schema_.output_columns_for("temp") == table_outs
    assert tab.schema_.output_columns_for("flat") == table_outs
    assert tab.schema_.dropped_columns == ()


def test_schema_traces_kept_table_columns_one_to_one():
    frame, _ = _sample_table()
    tab = lazy.Tabularizer(
        {"notes": _SimpleTextEncoder()},
        n_columns=3,
        table="keep",
        statistics=False,
    ).fit(frame)
    schema = tab.schema_

    for name in ("mag", "flag", "color", "grade"):
        assert schema.output_columns_for(name) == (f"remainder__{name}",)
        assert not schema[name].dropped
    assert schema.table_columns == ("custom", "mag", "flag", "color", "grade")


def test_schema_traces_corr_keeps_predictive_column_and_marks_unselected():
    rng = np.random.default_rng(2)
    y = rng.normal(size=N_ROWS)
    frame = pd.DataFrame(
        {
            "notes": [f"doc {idx % 3}" for idx in range(N_ROWS)],
            "mag": 3.0 * y + 0.01 * rng.normal(size=N_ROWS),
            "flat": np.full(N_ROWS, 1.0),
        }
    )
    tab = lazy.Tabularizer(
        {"notes": _SimpleTextEncoder()},
        n_columns=3,
        table=lazy.Source(method="corr"),
        statistics=False,
    ).fit(frame, y)
    schema = tab.schema_

    assert schema.output_columns_for("mag") == ("remainder__mag",)
    assert schema.output_columns_for("flat") == ()
    assert not schema["flat"].declared
    assert not schema["flat"].dropped
    assert "flat" in schema.table_columns
    assert schema.dropped_columns == ()


def test_schema_remainder_drop_keeps_dtype_role_and_sets_dropped_flag():
    frame, _ = _sample_table()
    tab = lazy.Tabularizer(
        {"notes": _SimpleTextEncoder(), "custom": _SimpleTextEncoder()},
        n_columns=None,
        remainder="drop",
        statistics=False,
    ).fit(frame)
    schema = tab.schema_

    assert schema.table_columns == ()
    assert schema.dropped_columns == ("mag", "flag", "color", "grade")
    assert schema["mag"].role == "numeric"
    assert schema["flag"].role == "boolean"
    assert schema["color"].role == "categorical"
    assert schema["grade"].role == "ordered_categorical"
    for name in schema.dropped_columns:
        assert not schema[name].declared
        assert schema[name].dropped is True
        assert schema[name].encoder is None
        assert schema[name].output_columns == ()


def test_schema_traces_one_to_one_and_pca_remainder_transformers():
    frame, _ = _sample_table()
    cols = ["notes", "mag", "flag"]
    scaled = lazy.Tabularizer(
        {"notes": _SimpleTextEncoder()},
        n_columns=None,
        remainder=preprocessing.StandardScaler(),
        statistics=False,
    ).fit(frame[cols])
    assert scaled.schema_.output_columns_for("mag") == ("remainder__mag",)
    assert scaled.schema_.output_columns_for("flag") == ("remainder__flag",)

    pca = lazy.Tabularizer(
        {"notes": _SimpleTextEncoder()},
        n_columns=None,
        remainder=decomposition.PCA(n_components=1),
        statistics=False,
    ).fit(frame[cols])
    rem = tuple(
        str(name)
        for name in pca.get_feature_names_out()
        if str(name).startswith("remainder__")
    )
    assert pca.schema_.output_columns_for("mag") == rem
    assert pca.schema_.output_columns_for("flag") == rem


def test_schema_uses_integer_positions_for_unnamed_array():
    array = np.array(
        [[f"doc {idx % 3}", float(idx), idx * 2.0] for idx in range(N_ROWS)],
        dtype=object,
    )
    tab = lazy.Tabularizer(
        {0: _SimpleTextEncoder()},
        n_columns=None,
        statistics=False,
    ).fit(array)

    assert tab.schema_.names == (0, 1, 2)
    assert tab.schema_.item_columns == (0,)
    assert tab.schema_[1].role == "numeric"
    assert tab.schema_.output_columns_for(2) == ("remainder__2",)


@pytest.mark.parametrize("table_setting", ["reduce", "keep"])
def test_schema_traces_adaptive_mixing_module_outputs(
    monkeypatch, table_setting
):
    backend = backend_fakes.Backend("limix", monkeypatch)
    rng = np.random.default_rng(3)
    y = rng.normal(size=N_ROWS)
    frame = pd.DataFrame(
        {
            "notes": [
                f"{'w' * ((idx % 5) + 1)} {idx}" for idx in range(N_ROWS)
            ],
            "mag": rng.normal(size=N_ROWS),
            "temp": rng.normal(size=N_ROWS),
        }
    )
    width = 3 if table_setting == "keep" else 5
    reducer = lazy.encoders.AdaptiveReducer(
        network=torch.nn.Linear(width, 2),
        n_steps=2,
        random_state=0,
    )
    tab = lazy.Tabularizer(
        {"notes": _SimpleTextEncoder()},
        n_columns=4,
        table=table_setting,
        reducer=reducer,
        statistics=False,
    )
    pipe = lazy.make_pipeline(tab, backend())
    pipe.fit(frame, y)

    fitted = pipe[0]
    assert fitted.kept_ == "network"
    names = tuple(str(name) for name in fitted.get_feature_names_out())
    mod_outs = tuple(
        name for name in names if not name.startswith("remainder__")
    )
    assert len(mod_outs) == 2
    assert fitted.schema_.output_columns_for("notes") == mod_outs
    if table_setting == "keep":
        assert fitted.schema_.output_columns_for("mag") == ("remainder__mag",)
        assert fitted.schema_.output_columns_for("temp") == ("remainder__temp",)
    else:
        assert fitted.schema_.output_columns_for("mag") == mod_outs
        assert fitted.schema_.output_columns_for("temp") == mod_outs


def test_schema_is_frozen_hashable_picklable_and_lifecycle_consistent():
    frame, _ = _sample_table()
    tab = lazy.Tabularizer(
        {"notes": _SimpleTextEncoder(), "custom": _SimpleTextEncoder()},
        n_columns=4,
        table="reduce",
        statistics=False,
    )
    with pytest.raises(exceptions.NotFittedError):
        _ = tab.schema_

    tab.fit(frame[["notes", "custom", "mag"]])
    first = tab.schema_

    with pytest.raises(dataclasses.FrozenInstanceError):
        first.columns = ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        first["notes"].role = "image"
    with pytest.raises(AttributeError):
        tab.schema_ = first

    assert hash(first)
    assert len({first, copy.copy(first), copy.deepcopy(first)}) == 1
    restored = pickle.loads(pickle.dumps(first))
    assert restored == first
    assert restored["notes"] == first["notes"]
    assert "mag" in restored

    with pytest.raises(exceptions.NotFittedError):
        _ = sklearn_base.clone(tab).schema_

    tab.fit(frame[["notes", "custom", "flag"]])
    second = tab.schema_
    assert "flag" in second
    assert "mag" not in second

    with pytest.raises(ValueError, match="not a column"):
        tab.fit(frame[["mag"]])
    with pytest.raises(exceptions.NotFittedError):
        _ = tab.schema_


def test_schema_distinguishes_bool_and_np_bool_from_integers_and_missing():
    distinct = lazy.Schema(
        columns=(
            lazy.ColumnSchema(0, "numeric", declared=False),
            lazy.ColumnSchema(False, "boolean", declared=False),
            lazy.ColumnSchema(1, "numeric", declared=False),
            lazy.ColumnSchema(True, "boolean", declared=False),
        )
    )
    assert distinct[0].role == "numeric"
    assert distinct[False].role == "boolean"
    assert distinct[np.False_].role == "boolean"
    assert distinct[1].role == "numeric"
    assert distinct[True].role == "boolean"
    assert distinct[np.True_].role == "boolean"

    int_only = lazy.Schema(
        columns=(lazy.ColumnSchema(1, "numeric", declared=False),)
    )
    assert 1 in int_only
    assert True not in int_only
    assert np.True_ not in int_only
    assert ["unhashable"] not in int_only
    with pytest.raises(KeyError):
        _ = int_only[np.True_]
    with pytest.raises(KeyError):
        _ = int_only.output_columns_for("missing")
    with pytest.raises(KeyError):
        _ = int_only[["unhashable"]]


@pytest.mark.parametrize("remainder", ["passthrough", "drop"])
def test_schema_backfills_legacy_pickle_without_stored_dtypes(remainder):
    frame, _ = _sample_table()
    tab = lazy.Tabularizer(
        {"notes": _SimpleTextEncoder()},
        n_columns=None,
        remainder=remainder,
        statistics=False,
    ).fit(frame[["notes", "mag", "flag"]])
    expected_outs = {
        name: tab.schema_.output_columns_for(name) for name in tab.schema_.names
    }
    state = dict(tab.__dict__)
    del state["_input_dtypes"]
    del state["_rest_columns"]
    legacy = tabularizer.Tabularizer.__new__(tabularizer.Tabularizer)
    legacy.__setstate__(state)

    restored = legacy.schema_
    assert restored.names == ("notes", "mag", "flag")
    assert restored["notes"].role == "text"
    assert restored["notes"].declared is True
    assert restored["mag"].role is None
    assert restored["flag"].role is None
    assert restored["mag"].declared is False
    assert restored["mag"].dropped is (remainder == "drop")
    for name, outs in expected_outs.items():
        assert restored.output_columns_for(name) == outs


def test_schema_backfills_legacy_pickle_for_unnamed_array():
    array = np.array(
        [[f"doc {idx % 3}", float(idx)] for idx in range(N_ROWS)],
        dtype=object,
    )
    tab = lazy.Tabularizer(
        {0: _SimpleTextEncoder()}, n_columns=None, statistics=False
    ).fit(array)
    expected = tab.schema_.output_columns_for(1)
    state = dict(tab.__dict__)
    del state["_input_dtypes"]
    del state["_rest_columns"]
    legacy = tabularizer.Tabularizer.__new__(tabularizer.Tabularizer)
    legacy.__setstate__(state)

    assert legacy.schema_.names == (0, 1)
    assert legacy.schema_[0].role == "text"
    assert legacy.schema_[1].role is None
    assert legacy.schema_.output_columns_for(1) == expected


def test_column_schema_rejects_empty_role_and_numeric_positions_matches():
    with pytest.raises(ValueError, match="non-empty string"):
        lazy.ColumnSchema("a", "", declared=False)

    frame = pd.DataFrame(
        {
            "num": [1.0, 2.0],
            "flag": [True, False],
            "when": pd.date_range("2025-01-01", periods=2),
            "obj": pd.Series(["x", "y"], dtype=object),
        }
    )
    assert tabularizer._numeric_positions(frame) == [0, 1]
    assert _schema.scalar_role(frame["when"].dtype) == "categorical"
    assert _schema.scalar_role(frame["obj"].dtype) == "categorical"


def test_encoders_schema_module_imports_cleanly_in_fresh_process():
    subprocess.run(
        [sys.executable, "-c", "import lazy.encoders._schema"],
        check=True,
    )
