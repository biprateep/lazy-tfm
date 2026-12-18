# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Fitted schema tracking on Tabularizer (#737 Row 4)."""

from __future__ import annotations

import dataclasses
import pickle
import types

import fakes as backend_fakes
import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import decomposition
from sklearn import exceptions
from sklearn import preprocessing

import lazy
from lazy.encoders import _base

N_ROWS = 40


class _SimpleTextEncoder(_base.BaseEncoder):
    """Unregistered custom text encoder for schema class-name checks."""

    modality = "text"

    def __init__(self, *, batch_size: int = 64, cache: bool = False) -> None:
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        return 2

    def _encode(self, items: list[object]) -> np.ndarray:
        return np.array(
            [
                [0.0, 0.0]
                if item is None
                else [float(len(str(item))), float(len(str(item).split()))]
                for item in items
            ],
            dtype=np.float64,
        )


def _sample_table() -> pd.DataFrame:
    """Mixed DataFrame covering numeric, bool, categories, time, and text."""
    rng = np.random.default_rng(7)
    grades = pd.Categorical(
        (["low", "mid", "high"] * (N_ROWS // 3 + 1))[:N_ROWS],
        categories=["low", "mid", "high"],
        ordered=True,
    )
    bands = pd.Categorical((["g", "r", "i"] * (N_ROWS // 3 + 1))[:N_ROWS])
    words = ["alpha", "beta", "gamma", "delta"]
    return pd.DataFrame(
        {
            "mag": rng.normal(20.0, 1.0, N_ROWS),
            "flag": (np.arange(N_ROWS) % 2) == 0,
            "band": bands,
            "grade": grades,
            "curve": [
                rng.normal(size=12 + (k % 5)).cumsum() for k in range(N_ROWS)
            ],
            "notes": [
                " ".join(rng.choice(words, size=1 + (k % 3)))
                for k in range(N_ROWS)
            ],
            "cutout": [rng.uniform(size=(6, 6, 3)) for _ in range(N_ROWS)],
        }
    )


def test_fitted_schema_records_scalar_item_and_custom_encoder_roles():
    table = _sample_table()
    tab = lazy.Tabularizer(
        {
            "curve": "time_statistics",
            "notes": _SimpleTextEncoder(),
            "cutout": "image_statistics",
        },
        n_columns=None,
    ).fit(table)

    schema = tab.schema_
    assert isinstance(schema, lazy.Schema)
    assert schema is tab.schema_
    assert schema.names == tuple(table.columns)
    assert len(schema) == len(table.columns)
    assert list(schema.groups) == []
    assert isinstance(schema.groups, types.MappingProxyType)
    assert "curve" in schema and "missing" not in schema

    assert schema["mag"].role == "numeric"
    assert schema["mag"].source == "inferred"
    assert schema["mag"].encoder is None
    assert schema["flag"].role == "boolean"
    assert schema["flag"].source == "inferred"
    assert schema["band"].role == "categorical"
    assert schema["grade"].role == "ordered_categorical"

    assert schema["curve"].role == "time"
    assert schema["curve"].source == "explicit"
    assert schema["curve"].encoder == "time_statistics"
    assert schema["notes"].role == "text"
    assert schema["notes"].source == "explicit"
    assert schema["notes"].encoder == "_SimpleTextEncoder"
    assert schema["cutout"].role == "image"
    assert schema["cutout"].encoder == "image_statistics"

    assert schema.item_columns == ("curve", "notes", "cutout")
    assert schema.table_columns == ("mag", "flag", "band", "grade")
    assert schema.dropped_columns == ()
    assert schema["mag"].output_columns == ("remainder__mag",)
    assert schema["flag"].output_columns == ("remainder__flag",)
    assert schema["band"].output_columns == ("remainder__band",)
    assert schema["grade"].output_columns == ("remainder__grade",)
    assert all(
        c.startswith("curve__") for c in schema.output_columns_for("curve")
    )
    assert list(schema.output_columns_for("notes")) == [
        "notes__text__simpletextencoder_0",
        "notes__text__simpletextencoder_1",
    ]


def test_fitted_schema_traces_statistics_reduced_table_and_kept_table():
    table = _sample_table()[["mag", "flag", "curve", "cutout"]]
    reduced = lazy.Tabularizer(
        {"curve": "time_statistics", "cutout": "image_statistics"},
        n_columns=6,
        table="reduce",
    ).fit(table)
    out_names = list(reduced.get_feature_names_out())
    table_outs = tuple(n for n in out_names if n.startswith("table__"))
    assert table_outs
    assert reduced.schema_.output_columns_for("mag") == table_outs
    assert reduced.schema_.output_columns_for("flag") == table_outs
    assert all(
        n.startswith("curve__")
        for n in reduced.schema_.output_columns_for("curve")
    )

    kept = lazy.Tabularizer(
        {"curve": "time_statistics"},
        n_columns=2,
        table="keep",
    ).fit(table[["mag", "flag", "curve"]])
    assert kept.schema_.output_columns_for("curve") == (
        "curve__pc0",
        "curve__pc1",
    )
    assert kept.schema_.output_columns_for("mag") == ("remainder__mag",)
    assert kept.schema_.output_columns_for("flag") == ("remainder__flag",)


def test_fitted_schema_traces_corr_selection_and_remainder_variants():
    rng = np.random.default_rng(11)
    curves = [rng.normal(size=16) for _ in range(N_ROWS)]
    signal = rng.normal(size=N_ROWS)
    noise = rng.normal(size=N_ROWS)
    y = 3.0 * signal + rng.normal(0.0, 0.01, N_ROWS)
    frame = pd.DataFrame({"signal": signal, "noise": noise, "curve": curves})

    selected = lazy.Tabularizer(
        {"curve": "time_statistics"},
        n_columns=2,
        table=lazy.Source(method="corr", columns=1),
    ).fit(frame, y)
    assert selected.schema_["signal"].output_columns == ("remainder__signal",)
    assert selected.schema_["noise"].output_columns == ()

    dropped = lazy.Tabularizer(
        {"curve": "time_statistics"},
        n_columns=2,
        remainder="drop",
    ).fit(frame, y)
    assert dropped.schema_.dropped_columns == ("signal", "noise")
    assert dropped.schema_.table_columns == ()
    for col in ("signal", "noise"):
        assert dropped.schema_[col].role == "dropped"
        assert dropped.schema_[col].source == "explicit"
        assert dropped.schema_[col].output_columns == ()


def test_fitted_schema_handles_remainder_transformers_and_unnamed_arrays():
    table = _sample_table()[["mag", "flag", "notes"]]
    scaled = lazy.Tabularizer(
        {"notes": "text_hashing"},
        n_columns=None,
        remainder=preprocessing.StandardScaler(),
    ).fit(table)
    assert scaled.schema_["mag"].output_columns == ("remainder__mag",)
    assert scaled.schema_["flag"].output_columns == ("remainder__flag",)

    mixed_rem = lazy.Tabularizer(
        {"notes": "text_hashing"},
        n_columns=None,
        remainder=decomposition.PCA(n_components=1),
    ).fit(table)
    assert mixed_rem.schema_["mag"].output_columns == ("remainder__pca0",)
    assert mixed_rem.schema_["flag"].output_columns == ("remainder__pca0",)

    arr = np.column_stack(
        [np.arange(12, dtype=float), ["alpha beta"] * 12, np.ones(12)]
    )
    arr_obj = arr.astype(object)
    unnamed = lazy.Tabularizer({1: "text_hashing"}, n_columns=None).fit(arr_obj)
    assert unnamed.schema_.names == (0, 1, 2)
    assert unnamed.schema_[1].role == "text"
    assert unnamed.schema_[0].output_columns == ("remainder__0",)
    assert unnamed.schema_[2].output_columns == ("remainder__2",)


def test_fitted_schema_updates_when_adaptive_module_is_kept(monkeypatch):
    torch = pytest.importorskip("torch")
    backend_fakes.install("limix", monkeypatch)
    table = _sample_table()[["mag", "notes"]]
    y = np.linspace(0.2, 1.5, len(table))
    model = lazy.LazyModel(
        "limix", n_estimators=2, device="cpu", progress=False
    )

    tab_reduce = lazy.Tabularizer(
        {"notes": "text_hashing"},
        n_columns=2,
        reducer=torch.nn.Linear(129 + 1 + 1, 2).double(),
        table="reduce",
    )
    pipe_reduce = lazy.make_pipeline(tab_reduce, model).fit(table, y)
    fitted_reduce = pipe_reduce[0]
    assert fitted_reduce.schema_["notes"].output_columns == (
        "embedding__z0",
        "embedding__z1",
    )
    assert fitted_reduce.schema_["mag"].output_columns == (
        "embedding__z0",
        "embedding__z1",
    )

    tab_keep = lazy.Tabularizer(
        {"notes": "text_hashing"},
        n_columns=2,
        reducer=torch.nn.Linear(129 + 0 + 1, 2).double(),
        table="keep",
    )
    pipe_keep = lazy.make_pipeline(
        tab_keep,
        lazy.LazyModel("limix", n_estimators=2, device="cpu", progress=False),
    ).fit(table, y)
    fitted_keep = pipe_keep[0]
    assert fitted_keep.schema_["notes"].output_columns == (
        "embedding__z0",
        "embedding__z1",
    )
    assert fitted_keep.schema_["mag"].output_columns == ("remainder__mag",)


def test_fitted_schema_is_immutable_pickles_and_clears_on_failed_refit():
    table = _sample_table()[["mag", "curve"]]
    tab = lazy.Tabularizer({"curve": "time_statistics"}, n_columns=2).fit(table)
    schema = tab.schema_

    with pytest.raises(dataclasses.FrozenInstanceError):
        schema.warnings = ("edited",)  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        schema["mag"].role = "text"  # type: ignore[misc]
    with pytest.raises(TypeError):
        schema.groups["x"] = ("mag",)  # type: ignore[index]
    with pytest.raises(KeyError):
        schema.output_columns_for_group("missing")

    restored = pickle.loads(pickle.dumps(tab))
    assert restored.schema_ == schema
    assert isinstance(restored.schema_.groups, types.MappingProxyType)
    assert not hasattr(sklearn_base.clone(tab), "schema_")

    with pytest.raises(ValueError, match="at least one column"):
        tab.set_params(columns={}).fit(table)
    assert not hasattr(tab, "schema_")
    with pytest.raises(exceptions.NotFittedError):
        tab.transform(table)

    distinct = lazy.Schema(
        columns=(
            lazy.ColumnSchema(0, "numeric", "inferred"),
            lazy.ColumnSchema(False, "boolean", "inferred"),
        )
    )
    assert distinct[0].role == "numeric"
    assert distinct[False].role == "boolean"
    assert 0 in distinct and False in distinct and True not in distinct
