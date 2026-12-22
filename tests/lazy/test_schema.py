# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for the read-only fitted schema summary on Tabularizer."""

from __future__ import annotations

import copy
import dataclasses
import pathlib
import pickle
import subprocess
import sys
import warnings

import fakes as backend_fakes
import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import decomposition
from sklearn import exceptions
from sklearn import preprocessing
import standins
import torch

import lazy
from lazy import interp
from lazy.encoders import _base
from lazy.encoders import _reading
from lazy.encoders import _schema
from lazy.encoders import registry as enc_registry
from lazy.encoders import tabularizer
from lazy.models import _hub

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


class _FakePILImage:
    """Duck-typed PIL-like image stub without importing Pillow."""

    __module__ = "PIL.Image"

    def __init__(self, size=(8, 8), mode="RGB"):
        self.size = size
        self.mode = mode


class _StubImageEncoder(_base.BaseEncoder):
    """Offline fake image encoder for inferred-column Tabularizer tests."""

    modality = "image"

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


def test_infer_schema_imports_no_optional_heavy_libraries_or_weights():
    code = (
        "import sys, pandas as pd, lazy\n"
        "heavy = {'torch', 'transformers', 'PIL', 'timm'}\n"
        "before = heavy & set(sys.modules)\n"
        "assert not ({'torch', 'transformers', 'timm'} & before)\n"
        "df = pd.DataFrame({'num': [1.0, 2.0], "
        "'prose': ['a long enough sentence describing a galaxy', "
        "'another descriptive sentence about a star']})\n"
        "s = lazy.infer_schema(df)\n"
        "assert s['prose'].role == 'text'\n"
        "assert (heavy & set(sys.modules)) == before\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_infer_schema_recognizes_scalars_items_and_warns_without_downloads(
    monkeypatch,
):
    monkeypatch.setattr(_hub.Checkpoint, "download", backend_fakes.no_download)
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            "num": rng.normal(size=12),
            "flag": [bool(i % 2) for i in range(12)],
            "cat": pd.Categorical(["a", "b"] * 6),
            "ord": pd.Categorical(
                ["lo", "hi"] * 6, categories=["lo", "hi"], ordered=True
            ),
            "label": ["alpha", "beta"] * 6,
            "prose": [
                f"this is descriptive free text entry number {i}"
                for i in range(12)
            ],
            "img_arr": [rng.uniform(size=(8, 8, 3)) for _ in range(12)],
            "img_pil": [_FakePILImage() for _ in range(12)],
        }
    )
    schema = lazy.infer_schema(frame)

    assert isinstance(schema, lazy.Schema)
    assert schema["num"].role == "numeric"
    assert schema["flag"].role == "boolean"
    assert schema["cat"].role == "categorical"
    assert schema["ord"].role == "ordered_categorical"
    assert schema["label"].role == "categorical"
    assert schema["prose"].role == "text"
    assert schema["prose"].encoder == "text_pretrained"
    assert schema["img_arr"].role == "image"
    assert schema["img_arr"].encoder == "image_pretrained"
    assert schema["img_pil"].role == "image"
    assert schema["img_pil"].encoder == "image_pretrained"
    assert all(not entry.declared for entry in schema)
    assert len(schema.warnings) == 3
    assert hash(schema)


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ([np.zeros((6, 6)), np.ones((6, 6))], "2-D array"),
        ([np.zeros((3, 16, 16)), np.ones((3, 16, 16))], "ambiguous 3-D"),
        ([np.zeros((3, 3, 3)), np.ones((3, 3, 3))], "ambiguous 3-D"),
        ([np.zeros((8, 8, 5)), np.ones((8, 8, 5))], "ambiguous 3-D"),
        ([np.zeros(10), np.ones(10)], "1-D numeric arrays"),
        ([np.zeros(5), np.ones(9)], "1-D numeric arrays"),
        ([[[1.0, 2.0], [3.0]], [[4.0]]], "ragged"),
        ([np.zeros((2, 2, 2, 2)), np.ones((2, 2, 2, 2))], "4-D"),
        ([np.zeros(4), np.zeros((4, 4))], "different ranks"),
        ([np.zeros(4), "not_an_array"], "mixes array"),
        ([_FakePILImage(), "not_an_image"], "mixes PIL"),
        ([np.array(["a", "b"]), np.array(["c", "d"])], "non-numeric array"),
    ],
)
def test_infer_schema_rejects_ambiguous_or_mixed_items(values, match):
    frame = pd.DataFrame({"x": values})
    with pytest.raises(ValueError, match=match):
        lazy.infer_schema(frame)


def test_infer_schema_keeps_path_objects_categorical_without_opening(
    tmp_path, monkeypatch
):
    target = tmp_path / "cutout.png"
    target.write_bytes(b"not an image")

    def _forbid_open(*_args, **_kwargs):
        raise AssertionError("infer_schema must not open files")

    monkeypatch.setattr("builtins.open", _forbid_open)
    frame = pd.DataFrame({"path": [target, target]})
    schema = lazy.infer_schema(frame)
    assert schema["path"].role == "categorical"
    assert schema["path"].encoder is None
    assert any("path objects" in w for w in schema.warnings)

    tab = lazy.Tabularizer(columns=None, n_columns=None)
    with pytest.warns(lazy.LazyWarning, match="path objects"):
        tab.fit(frame)
    assert tab.schema_["path"].role == "categorical"


def test_infer_schema_never_opens_path_or_url_strings(tmp_path, monkeypatch):
    target = tmp_path / "cutout.png"
    target.write_bytes(b"not an image")

    def _forbid_open(*_args, **_kwargs):
        raise AssertionError("infer_schema must not open files")

    monkeypatch.setattr("builtins.open", _forbid_open)
    frame = pd.DataFrame(
        {
            "file_str": [str(target), str(tmp_path / "other.fits")],
            "url_str": [
                "https://example.org/a.png",
                "http://example.org/b.png",
            ],
        }
    )
    schema = lazy.infer_schema(frame)
    for col in ("file_str", "url_str"):
        assert schema[col].role == "categorical"
        assert schema[col].encoder is None
    assert len(schema.warnings) == 2


def test_infer_schema_flags_numeric_strings_ids_and_object_scalars():
    frame = pd.DataFrame(
        {
            "num_str": ["1.5", "2.0", "3.5", "4.0"],
            "obj_num": pd.Series([1, 2, 3, 4], dtype=object),
            "mixed": pd.Series([1, "two", 3.0, "four"], dtype=object),
            "all_na": pd.Series([None, None, None, None], dtype=object),
        }
    )
    schema = lazy.infer_schema(frame)
    assert schema["num_str"].role == "categorical"
    assert schema["obj_num"].role == "categorical"
    assert schema["mixed"].role == "categorical"
    assert schema["all_na"].role == "categorical"
    assert any("finite numbers" in w for w in schema.warnings)
    assert any(
        "mixed scalar" in w or "non-string" in w for w in schema.warnings
    )
    assert any("all values are missing" in w for w in schema.warnings)

    hi_df = pd.DataFrame({"ids": [f"ID_{i}" for i in range(12)]})
    hi_schema = lazy.infer_schema(hi_df)
    assert hi_schema["ids"].role == "categorical"
    assert any("identifiers" in w for w in hi_schema.warnings)


def test_explicit_columns_dict_skips_inference_and_warnings(tmp_path):
    rng = np.random.default_rng(5)
    labels = [
        "Spiral galaxy with a bar" if i % 2 == 0 else "Elliptical, no bar"
        for i in range(20)
    ]
    frame = pd.DataFrame(
        {
            "lc": [rng.normal(size=12) for _ in range(20)],
            "labels": labels,
            "typed_labels": pd.Series(labels, dtype="string"),
            "paths": [
                pathlib.Path(tmp_path / f"img_{i}.png") for i in range(20)
            ],
            "prose": [
                f"distinct sentence describing galaxy sample {i}"
                for i in range(20)
            ],
        }
    )
    preview = lazy.infer_schema(
        frame, columns={"lc": "time_statistics"}, remainder="passthrough"
    )
    assert preview.warnings == ()
    for col in ("labels", "typed_labels", "paths", "prose"):
        assert preview[col].role == "categorical"
        assert preview[col].encoder is None
        assert preview[col].declared is False

    dropped = lazy.infer_schema(
        frame, columns={"lc": "time_statistics"}, remainder="drop"
    )
    assert dropped.dropped_columns == (
        "labels",
        "typed_labels",
        "paths",
        "prose",
    )

    tab = lazy.Tabularizer(
        {"lc": "time_statistics"},
        remainder="passthrough",
        n_columns=None,
        statistics=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = tab.fit_transform(frame)
    assert not [w for w in caught if issubclass(w.category, lazy.LazyWarning)]
    assert tab.schema_["labels"].role == "categorical"
    assert tab.schema_["typed_labels"].role == "categorical"
    assert tab.schema_["paths"].role == "categorical"
    assert tab.schema_["prose"].role == "categorical"
    assert tab.schema_.warnings == ()
    assert out.shape[0] == 20


def test_prose_cardinality_gate_keeps_repeated_labels_categorical():
    frame = pd.DataFrame(
        {
            "repeated": [
                "Spiral galaxy with a bar"
                if i % 2 == 0
                else "Elliptical galaxy, no bar"
                for i in range(20)
            ],
            "unique_prose": [
                f"this observation records galaxy morphology index {i}"
                for i in range(20)
            ],
        }
    )
    schema = lazy.infer_schema(frame)
    assert schema["repeated"].role == "categorical"
    assert schema["repeated"].encoder is None
    assert schema["unique_prose"].role == "text"
    assert schema["unique_prose"].encoder == "text_pretrained"


def test_tabularizer_columns_with_remainder_infer_and_scalar_override(
    monkeypatch,
):
    monkeypatch.setattr(enc_registry, "ENCODERS", dict(enc_registry.ENCODERS))
    monkeypatch.setattr(
        enc_registry, "DEFAULT_ENCODERS", dict(enc_registry.DEFAULT_ENCODERS)
    )
    enc_registry.ENCODERS["stub_img"] = _StubImageEncoder
    enc_registry.DEFAULT_ENCODERS["image"] = "stub_img"
    enc_registry.ENCODERS["stub_txt"] = _SimpleTextEncoder
    enc_registry.DEFAULT_ENCODERS["text"] = "stub_txt"

    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "mag": rng.normal(size=N_ROWS),
            "prose_as_cat": [
                f"unique long descriptive label entry number {i}"
                for i in range(N_ROWS)
            ],
            "cutout": [rng.uniform(size=(8, 8, 3)) for _ in range(N_ROWS)],
            "notes": [f"short note {i % 4}" for i in range(N_ROWS)],
        }
    )
    declared = {
        "prose_as_cat": "categorical",
        "notes": _SimpleTextEncoder(),
    }
    preview = lazy.infer_schema(frame, columns=declared, remainder="infer")
    tab = lazy.Tabularizer(
        columns=declared,
        remainder="infer",
        n_columns=None,
        statistics=False,
    )
    with pytest.warns(lazy.LazyWarning, match="inferred item columns"):
        out = tab.fit_transform(frame)

    schema = tab.schema_
    assert tab.remainder_ == "passthrough"
    assert [c.role for c in schema] == [c.role for c in preview]
    assert [c.declared for c in schema] == [c.declared for c in preview]
    assert schema["notes"].declared is True
    assert schema["notes"].role == "text"
    assert schema["prose_as_cat"].declared is True
    assert schema["prose_as_cat"].role == "categorical"
    assert schema["prose_as_cat"].encoder is None
    assert schema["cutout"].declared is False
    assert schema["cutout"].role == "image"
    assert schema["cutout"].encoder == "stub_img"
    assert schema["mag"].declared is False
    assert schema["mag"].role == "numeric"
    assert schema.warnings
    assert out.shape[0] == N_ROWS

    # Reordered named queries produce identical output.
    reversed_frame = frame[list(reversed(frame.columns))]
    pd.testing.assert_frame_equal(tab.transform(reversed_frame), out)

    # Clone and pickle round-trip cleanly.
    cloned = sklearn_base.clone(tab)
    assert not hasattr(cloned, "_resolved_columns")
    restored = pickle.loads(pickle.dumps(tab))
    pd.testing.assert_frame_equal(restored.transform(reversed_frame), out)

    # Reading helpers preserve resolved item columns and normalize remainder.
    assert set(_reading.new_encoders(tab)) == {"notes", "cutout"}
    subset_reader = _reading.reading(tab, {"notes": ("notes__0", "notes__1")})
    assert set(subset_reader.columns) == {"notes", "cutout", "prose_as_cat"}
    assert subset_reader.remainder == "passthrough"

    # Removed overrides= keyword is rejected.
    with pytest.raises(TypeError, match="overrides"):
        lazy.infer_schema(frame, overrides={"mag": "numeric"})
    with pytest.raises(TypeError, match="overrides"):
        lazy.Tabularizer(overrides={"mag": "numeric"})


def test_tabularizer_and_infer_schema_mirror_remainder_modes(monkeypatch):
    from sklearn import preprocessing  # noqa: PLC0415

    monkeypatch.setattr(enc_registry, "ENCODERS", dict(enc_registry.ENCODERS))
    monkeypatch.setattr(
        enc_registry, "DEFAULT_ENCODERS", dict(enc_registry.DEFAULT_ENCODERS)
    )
    enc_registry.ENCODERS["stub_img"] = _StubImageEncoder
    enc_registry.DEFAULT_ENCODERS["image"] = "stub_img"
    enc_registry.ENCODERS["stub_txt"] = _SimpleTextEncoder
    enc_registry.DEFAULT_ENCODERS["text"] = "stub_txt"

    rng = np.random.default_rng(9)
    frame = pd.DataFrame(
        {
            "cutout": [rng.uniform(size=(8, 8, 3)) for _ in range(N_ROWS)],
            "prose": [
                f"distinct long sentence describing row {i} carefully"
                for i in range(N_ROWS)
            ],
            "mag": rng.normal(size=N_ROWS),
        }
    )

    # Default remainder="infer" infers every column when columns=None and
    # infers undeclared columns when columns= is a dict.
    p_default = lazy.infer_schema(frame)
    p_infer = lazy.infer_schema(frame, remainder="infer")
    assert p_default == p_infer
    assert p_infer["cutout"].role == "image"
    assert p_infer["prose"].role == "text"
    tab_default = lazy.Tabularizer(n_columns=None, statistics=False)
    tab_infer = lazy.Tabularizer(
        columns=None, remainder="infer", n_columns=None, statistics=False
    )
    with pytest.warns(lazy.LazyWarning, match="inferred item columns"):
        tab_default.fit(frame)
    with pytest.warns(lazy.LazyWarning, match="inferred item columns"):
        tab_infer.fit(frame)
    assert tab_default.schema_ == tab_infer.schema_
    assert tab_infer.remainder_ == "passthrough"

    # Dict without remainder= now infers undeclared columns.
    p_partial = lazy.infer_schema(frame, columns={"cutout": "image"})
    assert p_partial["cutout"].declared is True
    assert p_partial["prose"].declared is False
    assert p_partial["prose"].role == "text"
    assert p_partial.warnings
    tab_partial = lazy.Tabularizer(
        columns={"cutout": "image"}, n_columns=None, statistics=False
    )
    with pytest.warns(lazy.LazyWarning, match="inferred item columns"):
        tab_partial.fit(frame)
    assert tab_partial.schema_["prose"].role == "text"
    assert tab_partial.schema_["prose"].declared is False
    assert tab_partial.remainder_ == "passthrough"

    # Explicit remainder="passthrough" or "drop" disables inference.
    p_pass = lazy.infer_schema(
        frame, columns={"cutout": "image"}, remainder="passthrough"
    )
    assert p_pass["prose"].role == "categorical"
    assert p_pass["prose"].encoder is None
    assert p_pass.warnings == ()
    tab_pass = lazy.Tabularizer(
        columns={"cutout": "image"},
        remainder="passthrough",
        n_columns=None,
        statistics=False,
    ).fit(frame)
    assert tab_pass.schema_["prose"].role == "categorical"
    assert tab_pass.schema_.warnings == ()

    # columns=None with remainder="passthrough" keeps every column as table.
    p_all_table = lazy.infer_schema(frame, remainder="passthrough")
    assert p_all_table["cutout"].role == "categorical"
    assert p_all_table["prose"].role == "categorical"
    assert p_all_table.warnings == ()
    tab_all_table = lazy.Tabularizer(
        columns=None,
        remainder="passthrough",
        n_columns=None,
        statistics=False,
    ).fit(frame)
    assert tab_all_table.schema_.item_columns == ()
    assert tab_all_table.schema_.warnings == ()

    p_drop = lazy.infer_schema(
        frame, columns={"cutout": "image"}, remainder="drop"
    )
    assert p_drop["prose"].dropped is True
    assert p_drop["mag"].dropped is True
    assert p_drop.warnings == ()

    # columns=None with a transformer treats every column as table input.
    num_only = frame[["mag"]]
    tab_scaled = lazy.Tabularizer(
        remainder=preprocessing.StandardScaler(),
        n_columns=None,
        statistics=False,
    )
    p_scaled = lazy.infer_schema(
        num_only,
        remainder=preprocessing.StandardScaler(),
    )
    assert p_scaled["mag"].role == "numeric"
    assert p_scaled.warnings == ()
    tab_scaled.fit(num_only)
    assert tab_scaled.schema_["mag"].output_columns == ("remainder__mag",)

    # Invalid remainder, columns=None with drop, and empty dict fail cleanly.
    with pytest.raises(ValueError, match="cannot drop every column"):
        lazy.infer_schema(frame, remainder="drop")
    with pytest.raises(ValueError, match="cannot drop every column"):
        lazy.Tabularizer(remainder="drop").fit(frame)
    with pytest.raises(ValueError, match="remainder"):
        lazy.infer_schema(frame, remainder="keep")
    with pytest.raises(ValueError, match="remainder"):
        lazy.Tabularizer(remainder="keep").fit(frame)
    with pytest.raises(ValueError, match="at least one column"):
        lazy.infer_schema(frame, columns={})
    with pytest.raises(ValueError, match="at least one column"):
        lazy.Tabularizer(columns={}).fit(frame)


def test_tabularizer_remainder_infer_works_with_interp_loco_and_stages(
    monkeypatch,
):
    monkeypatch.setattr(
        enc_registry, "DEFAULT_ENCODERS", dict(enc_registry.DEFAULT_ENCODERS)
    )
    enc_registry.DEFAULT_ENCODERS["image"] = "image_statistics"

    rng = np.random.default_rng(14)
    n_total = 32
    images = [
        rng.uniform(size=(6, 6, 3)).astype(np.float32) for _ in range(n_total)
    ]
    y = np.array([float(np.mean(img)) for img in images])
    frame = pd.DataFrame({"cutout": images, "mag": rng.normal(size=n_total)})
    X_ctx, y_ctx = frame.iloc[:24], y[:24]
    X_q, y_q = frame.iloc[24:], y[24:]
    grid = lazy.Grid.linear(y.min(), y.max(), 21)

    pipe = lazy.LazyPipeline(
        [
            (
                "tab",
                lazy.Tabularizer(
                    columns={"mag": "numeric"},
                    remainder="infer",
                    n_columns=None,
                    statistics=False,
                ),
            ),
            ("model", standins.HistogramStandIn()),
        ]
    ).fit(X_ctx, y_ctx)
    assert "tab['cutout']" in interp.stages(pipe)
    assert "tab['mag']" not in interp.stages(pipe)
    loco = interp.explain(
        pipe,
        X_q,
        y_q,
        X_ctx,
        y_ctx,
        method="loco",
        at="tab['cutout']",
        exact=True,
        y_grid=grid,
    )
    assert set(loco.feature_names) == {"cutout", "mag"}
    assert np.isfinite(loco.values).all()


def test_interp_supports_inferred_item_columns_and_scalar_overrides(
    monkeypatch,
):
    monkeypatch.setattr(
        enc_registry, "DEFAULT_ENCODERS", dict(enc_registry.DEFAULT_ENCODERS)
    )
    enc_registry.DEFAULT_ENCODERS["image"] = "image_statistics"

    rng = np.random.default_rng(12)
    n_total = 32
    images = [
        rng.uniform(size=(6, 6, 3)).astype(np.float32) for _ in range(n_total)
    ]
    y = np.array([float(np.mean(img)) for img in images])
    frame = pd.DataFrame({"cutout": images, "mag": rng.normal(size=n_total)})
    X_ctx, y_ctx = frame.iloc[:24], y[:24]
    X_q, y_q = frame.iloc[24:], y[24:]
    grid = lazy.Grid.linear(y.min(), y.max(), 21)

    unfitted_tab = lazy.Tabularizer(n_columns=None, statistics=False)
    pipe_empty = lazy.LazyPipeline(
        [("tab", unfitted_tab), ("model", standins.HistogramStandIn())]
    )
    assert interp.stages(pipe_empty) == ("input", "tab")

    override_tab = lazy.Tabularizer(
        columns={"mag": "numeric"},
        remainder="infer",
        n_columns=None,
        statistics=False,
    )
    pipe_override = lazy.LazyPipeline(
        [("tab", override_tab), ("model", standins.HistogramStandIn())]
    )
    assert "tab['mag']" not in interp.stages(pipe_override)

    pipe = lazy.LazyPipeline(
        [
            ("tab", lazy.Tabularizer(n_columns=None, statistics=False)),
            ("model", standins.HistogramStandIn()),
        ]
    )
    fitted = sklearn_base.clone(pipe).fit(X_ctx, y_ctx)
    stages = interp.stages(fitted)
    assert "tab['cutout']" in stages
    assert "tab['mag']" not in stages

    perm = interp.explain(
        fitted, X_q, y_q, method="permutation", at="tab['cutout']", y_grid=grid
    )
    assert perm.stage == "tab['cutout']"
    assert set(perm.feature_names) == {"cutout", "mag"}
    assert perm.values.shape == (
        len(perm.metrics),
        len(X_q),
        len(perm.feature_names),
    )
    assert np.isfinite(perm.values).all()

    loco = interp.explain(
        fitted,
        X_q,
        y_q,
        X_ctx,
        y_ctx,
        method="loco",
        at="tab['cutout']",
        exact=True,
        y_grid=grid,
    )
    assert loco.stage == "tab['cutout']"
    assert set(loco.feature_names) == {"cutout", "mag"}
    assert loco.values.shape == (
        len(loco.metrics),
        len(X_q),
        len(loco.feature_names),
    )
    assert np.isfinite(loco.values).all()

    fresh = sklearn_base.clone(fitted.named_steps["tab"])
    embedded = _reading.fit_embed(fresh, ["cutout"], X_ctx, y_ctx)
    assert embedded.shape[0] == len(X_ctx)


def test_tabularizer_columns_none_infers_pure_scalar_table_and_aligns():
    frame, _ = _sample_table()
    scalar_only = frame[["mag", "flag", "color", "grade"]]
    tab = lazy.Tabularizer(n_columns=None)
    out = tab.fit_transform(scalar_only)

    assert tab.schema_.item_columns == ()
    assert tab.schema_.table_columns == ("mag", "flag", "color", "grade")
    assert all(not entry.declared for entry in tab.schema_)
    pd.testing.assert_frame_equal(
        tab.transform(scalar_only[["grade", "color", "flag", "mag"]]), out
    )
    with pytest.raises(ValueError, match="feature names"):
        tab.transform(scalar_only.rename(columns={"mag": "flux"}))


def test_tabularizer_keeps_declared_scalars_and_validates_roles_with_drop():
    rng = np.random.default_rng(13)
    frame = pd.DataFrame(
        {
            "lc": [rng.normal(size=12) for _ in range(12)],
            "mag": np.linspace(1.0, 2.0, 12),
            "noise": np.arange(12, dtype=np.float64),
            "notes": [f"note_{i}" for i in range(12)],
        }
    )
    with pytest.raises(ValueError, match="cannot drop every column"):
        lazy.Tabularizer(remainder="drop").fit(frame)

    # Declared scalar column survives remainder="drop" alongside an item col.
    spec = {"lc": "time_statistics", "mag": "numeric"}
    preview = lazy.infer_schema(frame, columns=spec, remainder="drop")
    tab = lazy.Tabularizer(spec, n_columns=None, remainder="drop")
    out = tab.fit_transform(frame)
    assert "remainder__mag" in out.columns
    assert not any("noise" in col or "notes" in col for col in out.columns)
    assert preview["mag"].declared and not preview["mag"].dropped
    assert preview["noise"].dropped
    assert preview["notes"].dropped
    assert tab.schema_["mag"].declared and not tab.schema_["mag"].dropped
    assert tab.schema_["mag"].output_columns == ("remainder__mag",)
    assert tab.schema_["noise"].dropped
    assert tab.schema_["noise"].output_columns == ()
    assert tab.schema_.table_columns == ("mag",)
    assert tab.schema_.dropped_columns == ("noise", "notes")
    perturbed = frame.copy()
    perturbed["noise"] = perturbed["noise"] * 100.0 + 999.0
    pd.testing.assert_frame_equal(tab.transform(perturbed), out)

    # Scalar-only columns= with remainder="drop" keeps mag and drops noise.
    scalar_spec = {"mag": "numeric"}
    scalar_preview = lazy.infer_schema(
        frame[["mag", "noise"]], columns=scalar_spec, remainder="drop"
    )
    scalar_tab = lazy.Tabularizer(scalar_spec, n_columns=None, remainder="drop")
    scalar_out = scalar_tab.fit_transform(frame[["mag", "noise"]])
    assert list(scalar_out.columns) == ["remainder__mag"]
    assert scalar_preview["mag"].declared and not scalar_preview["mag"].dropped
    assert scalar_preview["noise"].dropped
    assert scalar_tab.schema_["mag"].output_columns == ("remainder__mag",)
    assert scalar_tab.schema_["noise"].output_columns == ()

    # Pipeline explain works when declared scalars survive remainder="drop".
    y = np.linspace(0.2, 1.5, 12)
    grid = lazy.Grid.linear(-1.0, 3.0, 20)
    pipe = lazy.pipeline.LazyPipeline(
        [
            ("tab", lazy.Tabularizer(spec, n_columns=None, remainder="drop")),
            ("model", standins.HistogramStandIn()),
        ]
    ).fit(frame, y)
    exp = interp.explain(
        pipe,
        frame.iloc[:4],
        y[:4],
        frame,
        y,
        method="loco",
        exact=True,
        y_grid=grid,
    )
    assert np.isfinite(exp.values).all()
    assert set(exp.feature_names) == {"lc", "mag", "noise", "notes"}

    scalars = frame[["mag", "notes"]]
    with pytest.raises(ValueError, match="declares 'numeric'"):
        lazy.infer_schema(scalars, columns={"notes": "numeric"})
    with pytest.raises(ValueError, match="declares 'boolean'"):
        lazy.infer_schema(scalars, columns={"mag": "boolean"})
    with pytest.raises(ValueError, match="ordered_categorical"):
        lazy.infer_schema(
            pd.DataFrame({"c": pd.Categorical(["a", "b"])}),
            columns={"c": "ordered_categorical"},
        )
    with pytest.raises(ValueError, match="declares 'categorical'"):
        lazy.infer_schema(
            scalars, columns={"mag": "categorical"}, remainder="infer"
        )
    with pytest.raises(ValueError, match="declares 'categorical'"):
        lazy.infer_schema(
            pd.DataFrame({"b": [True, False]}),
            columns={"b": "categorical"},
            remainder="infer",
        )
    with pytest.raises(ValueError, match="declares 'categorical'"):
        lazy.infer_schema(
            pd.DataFrame(
                {
                    "o": pd.Categorical(
                        ["a", "b"], categories=["a", "b"], ordered=True
                    )
                }
            ),
            columns={"o": "categorical"},
            remainder="infer",
        )
    with pytest.raises(ValueError, match="non-scalar item"):
        lazy.infer_schema(
            pd.DataFrame({"arr": [np.zeros(4), np.ones(4)]}),
            columns={"arr": "categorical"},
        )


def test_tabularizer_failed_fit_clears_schema_state():
    frame = pd.DataFrame(
        {"mag": [1.0, 2.0, 3.0, 4.0], "ambig": [np.zeros(3)] * 4}
    )
    tab = lazy.Tabularizer(n_columns=None)
    with pytest.raises(ValueError, match="1-D numeric arrays"):
        tab.fit(frame)
    assert not hasattr(tab, "_resolved_columns")
    assert not hasattr(tab, "encoders_")


def test_infer_schema_checks_every_cell_for_mixed_types_and_ndarray_shapes():
    images = [np.zeros((8, 8, 3), dtype=np.float32) for _ in range(600)]
    images[1] = np.zeros((8, 8, 5), dtype=np.float32)
    with pytest.raises(
        ValueError, match=r"ambiguous 3-D array shapes.*\(8, 8, 5\)"
    ):
        lazy.infer_schema(pd.DataFrame({"img": images}))

    mixed = [f"label_{idx % 5}" for idx in range(600)]
    mixed[1] = np.zeros(4)
    with pytest.raises(
        ValueError, match="mixes array items with non-array values"
    ):
        lazy.infer_schema(pd.DataFrame({"x": mixed}))

    paths = [f"label_{idx % 5}" for idx in range(600)]
    paths[1] = pathlib.Path("sample.png")
    schema = lazy.infer_schema(pd.DataFrame({"p": paths}))
    assert schema["p"].role == "categorical"
    assert any("path objects" in msg for msg in schema.warnings)


def test_infer_schema_error_messages_name_columns_and_single_brace():
    frame_2d = pd.DataFrame({"grid": [np.zeros((6, 6)), np.ones((6, 6))]})
    with pytest.raises(ValueError, match="ambiguous 2-D array items") as err:
        lazy.infer_schema(frame_2d)
    assert "}}" not in str(err.value)
    assert "'spectrum'}" in str(err.value)

    frame = pd.DataFrame({"x": ["a", "b"], "img": [np.zeros((6, 6, 3))] * 2})
    with pytest.raises(ValueError, match=r"columns\['x'\]"):
        lazy.infer_schema(frame, columns={"x": []}, remainder="infer")
    with pytest.raises(
        TypeError,
        match=(
            r"columns\['x'\].*scalar role.*'boolean'.*'categorical'."
            r"*'numeric'.*'ordered_categorical'.*modality.*encoder name.*"
            r"BaseEncoder.*Source.*augmentations"
        ),
    ):
        lazy.infer_schema(frame, columns={"x": 123}, remainder="infer")
    with pytest.raises(
        TypeError,
        match=(
            r"columns\['x'\].*scalar role.*modality.*encoder name.*"
            r"BaseEncoder.*Source.*augmentations"
        ),
    ):
        lazy.Tabularizer({"x": 123}).fit(frame)
    with pytest.raises(TypeError, match=r"columns\['x'\]"):
        lazy.infer_schema(
            frame, columns={"x": lazy.encoders.Source()}, remainder="infer"
        )

    source_schema = lazy.infer_schema(
        frame,
        columns={"img": lazy.encoders.Source("image_pixels")},
        remainder="infer",
    )
    assert source_schema["img"].role == "image"
    assert source_schema["img"].encoder == "image_pixels"


def _grouped_light_curve_frame(n_rows: int = N_ROWS) -> pd.DataFrame:
    """Builds a table with three separate 1-D light-curve band columns."""
    rng = np.random.default_rng(21)
    return pd.DataFrame(
        {
            "g": [rng.normal(size=12) for _ in range(n_rows)],
            "r": [rng.normal(size=12) for _ in range(n_rows)],
            "i": [rng.normal(size=12) for _ in range(n_rows)],
            "mag": rng.normal(size=n_rows),
        }
    )


def test_schema_resolves_grouped_tuple_columns_and_traces_outputs():
    frame = _grouped_light_curve_frame()
    preview = lazy.infer_schema(
        frame,
        columns={("g", "r", "i"): "time_cross_channel"},
        remainder="passthrough",
    )
    assert preview.groups == (("g", "r", "i"),)
    for band in ("g", "r", "i"):
        assert preview[band].role == "time"
        assert preview[band].declared is True
        assert preview[band].dropped is False
        assert preview[band].encoder == "time_cross_channel"
        assert preview[band].group == ("g", "r", "i")

    tab = lazy.Tabularizer(
        {("g", "r", "i"): "time_cross_channel"},
        n_columns=None,
        statistics=False,
        remainder="passthrough",
    ).fit(frame)
    names = tuple(str(name) for name in tab.get_feature_names_out())
    group_outs = tuple(name for name in names if name.startswith("g+r+i__"))
    assert len(group_outs) == 27
    assert tab.schema_.groups == (("g", "r", "i"),)
    for band in ("g", "r", "i"):
        assert tab.schema_[band].group == ("g", "r", "i")
        assert tab.schema_.output_columns_for(band) == group_outs
    assert ("items", ("g", "r", "i")) in tab.methods_
    assert tab.sources_[:27] == [("items", ("g", "r", "i"))] * 27
    assert tab.origins_[:27] == [("items", ("g", "r", "i"))] * 27

    restored = pickle.loads(pickle.dumps(tab))
    assert restored.schema_.groups == (("g", "r", "i"),)
    assert restored.schema_["r"].group == ("g", "r", "i")


def test_schema_supports_grouped_tuple_of_unnamed_array_positions():
    rng = np.random.default_rng(22)
    arr = np.empty((24, 3), dtype=object)
    for idx in range(24):
        arr[idx, 0] = rng.normal(size=8)
        arr[idx, 1] = rng.normal(size=8)
        arr[idx, 2] = float(idx)
    tab = lazy.Tabularizer(
        {(0, 1): "time_statistics"}, n_columns=None, statistics=False
    ).fit(arr)
    names = tuple(str(name) for name in tab.get_feature_names_out())
    outs = tuple(name for name in names if name.startswith("0+1__"))
    assert len(outs) == 26
    assert tab.schema_.groups == ((0, 1),)
    assert tab.schema_.output_columns_for(0) == outs
    assert tab.schema_.output_columns_for(1) == outs
    assert tab.schema_.output_columns_for(2) == ("remainder__2",)


def test_grouped_time_columns_fill_missing_member_with_nan():
    rng = np.random.default_rng(23)
    lc = pd.DataFrame(
        {
            "g": [None, None, *[rng.normal(size=8) for _ in range(4)]],
            "r": [
                rng.normal(size=8),
                None,
                *[rng.normal(size=8) for _ in range(4)],
            ],
        }
    )
    with pytest.warns(lazy.LazyWarning, match="unobserved channel"):
        tab_lc = lazy.Tabularizer(
            {("g", "r"): "time_statistics"},
            n_columns=None,
            statistics=False,
            remainder="drop",
        ).fit(lc)
    with pytest.warns(lazy.LazyWarning, match="unobserved channel"):
        out_lc = tab_lc.transform(lc)
    assert out_lc.iloc[0, :13].isna().all()
    assert np.isfinite(out_lc.iloc[0, 13:]).all()
    assert out_lc.iloc[1].isna().all()

    cloned = sklearn_base.clone(tab_lc)
    with pytest.warns(lazy.LazyWarning, match="unobserved channel"):
        cloned.fit(lc)
    with pytest.warns(lazy.LazyWarning, match="unobserved channel"):
        pd.testing.assert_frame_equal(cloned.transform(lc), out_lc)


def test_grouped_image_columns_stack_preserve_uint8_and_reject_partial():
    rng = np.random.default_rng(24)
    imgs = pd.DataFrame(
        {
            "u": [rng.uniform(size=(4, 4)) for _ in range(6)],
            "g": [rng.uniform(size=(4, 4)) for _ in range(6)],
        }
    )
    tab_img = lazy.Tabularizer(
        {("u", "g"): lazy.image.Pixels(size=2)},
        n_columns=None,
        statistics=False,
        remainder="drop",
    ).fit(imgs)
    out_img = tab_img.transform(imgs)
    assert out_img.shape == (6, 8)
    assert tab_img.schema_.groups == (("u", "g"),)
    assert all(name.startswith("u+g__") for name in out_img.columns)

    u8_frame = pd.DataFrame(
        {
            "u": [
                rng.integers(0, 256, size=(4, 4), dtype=np.uint8)
                for _ in range(4)
            ],
            "g": [
                rng.integers(0, 256, size=(4, 4), dtype=np.uint8)
                for _ in range(4)
            ],
        }
    )
    extracted = tabularizer._extract_items(
        u8_frame, (0, 1), ("u", "g"), lazy.image.Pixels(size=2)
    )
    assert all(cell.dtype == np.uint8 for cell in extracted)

    partial = imgs.copy()
    partial.at[0, "u"] = None
    with pytest.raises(ValueError, match="missing channel"):
        lazy.Tabularizer(
            {("u", "g"): lazy.image.Pixels(size=2)},
            n_columns=None,
            statistics=False,
        ).fit(partial)

    nan_img = imgs.copy()
    bad_patch = imgs.at[0, "u"].copy()
    bad_patch[1, 2] = np.nan
    nan_img.at[0, "u"] = bad_patch
    with pytest.raises(ValueError, match="non-finite values"):
        lazy.Tabularizer(
            {("u", "g"): lazy.image.Pixels(size=2)},
            n_columns=None,
            statistics=False,
        ).fit(nan_img)

    mixed_u8 = imgs.copy()
    mixed_u8.at[0, "u"] = rng.integers(0, 256, size=(4, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="mixes uint8 and non-uint8"):
        lazy.Tabularizer(
            {("u", "g"): lazy.image.Pixels(size=2)},
            n_columns=None,
            statistics=False,
        ).fit(mixed_u8)


def test_literal_multiindex_tuple_column_is_not_treated_as_group():
    rng = np.random.default_rng(25)
    cols = pd.MultiIndex.from_tuples(
        [("obs", "g"), ("obs", "r"), ("meta", "mag")]
    )
    frame = pd.DataFrame(
        {
            ("obs", "g"): [rng.normal(size=8) for _ in range(12)],
            ("obs", "r"): [rng.normal(size=8) for _ in range(12)],
            ("meta", "mag"): rng.normal(size=12),
        },
        columns=cols,
    )
    preview = lazy.infer_schema(
        frame, columns={("obs", "g"): "time_statistics"}, remainder="drop"
    )
    assert preview.groups == ()
    assert preview[("obs", "g")].group is None

    tab = lazy.Tabularizer(
        {("obs", "g"): "time_statistics"},
        n_columns=None,
        statistics=False,
        remainder="drop",
    ).fit(frame)
    assert tab.schema_.groups == ()
    assert tab.schema_[("obs", "g")].group is None
    assert all(
        str(name).startswith("('obs', 'g')__")
        for name in tab.get_feature_names_out()
    )

    dropped = frame.drop(columns=[("obs", "g")])
    reader = _reading.reading(tab, {})
    out = reader.fit_transform(dropped)
    assert list(out.columns) == ["noise"]
    assert reader.schema_ is not None

    # Partial coalition schema_ on a genuine group also works without KeyError.
    grp_df = _grouped_light_curve_frame(n_rows=12)
    grp_tab = lazy.Tabularizer(
        {("g", "r"): "time_statistics"}, n_columns=None, statistics=False
    ).fit(grp_df[["g", "r", "mag"]])
    grp_reader = _reading.reading(grp_tab, {})
    grp_reader.fit_transform(grp_df[["g", "mag"]])
    assert grp_reader.schema_.groups == (("g", "r"),)


def test_grouped_columns_reject_label_collision_and_complex_values():
    rng = np.random.default_rng(26)
    df = pd.DataFrame(
        {
            "a": [rng.normal(size=8) for _ in range(6)],
            "b": [rng.normal(size=8) for _ in range(6)],
            "a+b": ["hello"] * 6,
        }
    )
    with pytest.raises(ValueError, match="both map to source label 'a\\+b'"):
        lazy.Tabularizer(
            {("a", "b"): "time_statistics", "a+b": "text_statistics"},
            n_columns=None,
            statistics=False,
        ).fit(df)

    cplx = pd.DataFrame(
        {
            "g": [np.ones(4, dtype=np.complex128) for _ in range(4)],
            "r": [np.ones(4, dtype=np.float64) for _ in range(4)],
        }
    )
    with pytest.raises(ValueError, match="real-valued"):
        lazy.Tabularizer(
            {("g", "r"): "time_statistics"}, n_columns=None, statistics=False
        ).fit(cplx)


@pytest.mark.parametrize(
    ("mapping", "pattern"),
    [
        ({(): "time"}, "at least two"),
        ({("g",): "time"}, "pass 'g' directly"),
        ({("g", "g"): "time"}, "repeats column 'g'"),
        ({("g", "missing"): "time"}, "not a column"),
        ({"g": "time", ("g", "r"): "time"}, "more than once"),
        ({("g", "r"): "numeric"}, "not scalar role"),
        ({("g", "r"): "text_statistics"}, "not supported by .*text"),
        ({("g", "r"): "spectrum_statistics"}, "not supported by .*spectrum"),
    ],
)
def test_schema_rejects_invalid_grouped_tuple_column_specs(mapping, pattern):
    frame = _grouped_light_curve_frame(n_rows=4)
    with pytest.raises(ValueError, match=pattern):
        lazy.infer_schema(frame, columns=mapping, remainder="passthrough")


def test_tabularizer_rejects_grouped_members_with_mismatched_shape_or_rank():
    bad_len = pd.DataFrame(
        {"g": [np.ones(4), np.ones(4)], "r": [np.ones(6), np.ones(6)]}
    )
    with pytest.raises(ValueError, match="expected \\(4,\\)"):
        lazy.Tabularizer({("g", "r"): "time_statistics"}).fit(bad_len)

    bad_rank = pd.DataFrame(
        {"g": [np.ones((4, 2)), np.ones((4, 2))], "r": [np.ones(4), np.ones(4)]}
    )
    with pytest.raises(ValueError, match="must be 1-D"):
        lazy.Tabularizer({("g", "r"): "time_statistics"}).fit(bad_rank)

    irregular = pd.DataFrame(
        {
            "g": [
                pd.DataFrame(
                    {"time": [0.0, 1.0], "channel": ["g", "g"], "value": [1, 2]}
                )
            ]
            * 2,
            "r": [np.ones(2), np.ones(2)],
        }
    )
    with pytest.raises(ValueError, match="must be 1-D|could not be read"):
        lazy.Tabularizer({("g", "r"): "time_statistics"}).fit(irregular)


def test_grouped_time_channels_follow_tuple_order():
    rng = np.random.default_rng(31)
    n = 6
    frame = pd.DataFrame(
        {
            "g": [rng.normal(loc=1.0, size=10) for _ in range(n)],
            "r": [rng.normal(loc=10.0, size=10) for _ in range(n)],
            "i": [rng.normal(loc=100.0, size=10) for _ in range(n)],
        }
    )
    tab_gri = lazy.Tabularizer(
        {("g", "r", "i"): "time_statistics"},
        n_columns=None,
        statistics=False,
        remainder="drop",
    ).fit(frame)
    tab_igr = lazy.Tabularizer(
        {("i", "g", "r"): "time_statistics"},
        n_columns=None,
        statistics=False,
        remainder="drop",
    ).fit(frame)
    out_gri = tab_gri.transform(frame)
    out_igr = tab_igr.transform(frame)
    np.testing.assert_allclose(
        out_igr["i+g+r__time_statistics_channel0_mean"],
        out_gri["g+r+i__time_statistics_channel2_mean"],
    )
    np.testing.assert_allclose(
        out_igr["i+g+r__time_statistics_channel1_mean"],
        out_gri["g+r+i__time_statistics_channel0_mean"],
    )
    np.testing.assert_allclose(
        out_igr["i+g+r__time_statistics_channel2_mean"],
        out_gri["g+r+i__time_statistics_channel1_mean"],
    )


def test_network_encoder_exposes_channel_group_attributes():
    torch = pytest.importorskip("torch")
    module = torch.nn.Identity()
    net_time = lazy.encoders.Network(module, modality="time")
    assert net_time.group_member_ndim == 1
    assert net_time.group_allows_missing_channel is True
    assert net_time.group_preserves_uint8 is False

    net_image = lazy.encoders.Network(module, modality="image")
    assert net_image.group_member_ndim == 2
    assert net_image.group_allows_missing_channel is False
    assert net_image.group_preserves_uint8 is True

    net_spec = lazy.encoders.Network(module, modality="spectrum")
    assert net_spec.group_member_ndim is None
    assert net_spec.group_allows_missing_channel is False
    assert net_spec.group_preserves_uint8 is False

    assert lazy.image.Pretrained.group_member_ndim == 2
    assert lazy.image.Pretrained.group_preserves_uint8 is True
