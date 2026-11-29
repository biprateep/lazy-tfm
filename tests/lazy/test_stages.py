# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""lazy.interp.stages, and the removal methods at every stage."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import compose
from sklearn import decomposition
from sklearn import preprocessing
import standins

import lazy
from lazy import _stages
from lazy import interp

N_CONTEXT, N_ROWS = 40, 9
CUTOUT = (
    "cutout__image_pixels_y0x0c0",
    "cutout__image_pixels_y0x1c0",
    "cutout__image_pixels_y1x0c0",
    "cutout__image_pixels_y1x1c0",
)
"""The columns of the embedding of a 4 by 4 image by Pixels(size=2)."""


@pytest.fixture(name="items")
def _items():
    """A number, an image, a text and a series per row.

    The image sets the target.
    """
    rng = np.random.default_rng(4)
    n = N_CONTEXT + N_ROWS
    cutouts = [rng.uniform(size=(4, 4, 1)) for _ in range(n)]
    words = np.array(["red", "green", "blue", "dark"])
    X = pd.DataFrame(
        {
            "number": rng.normal(size=n),
            "cutout": cutouts,
            "notes": [" ".join(rng.choice(words, 3)) for _ in range(n)],
            "curve": [rng.normal(size=8) for _ in range(n)],
        }
    )
    y = np.array([c.mean() for c in cutouts]) * 4 + 0.05 * rng.normal(size=n)
    return X[:N_CONTEXT], y[:N_CONTEXT], X[N_CONTEXT:], y[N_CONTEXT:]


def _tab(**options):
    """A Tabularizer of the image, the text and the series of ``items``."""
    columns = {
        "cutout": lazy.image.Pixels(size=2, n_channels=1),
        "notes": lazy.text.Hashing(n_features=4),
        "curve": lazy.time.Statistics(),
    }
    return lazy.Tabularizer(columns, **{"n_columns": 4} | options)


def _standin():
    return standins.HistogramStandIn(n_estimators=2, progress=False)


def _pipeline(**options):
    """The user's own step, the Tabularizer, a scaling and the model."""
    return lazy.LazyPipeline(
        [
            ("mine", preprocessing.FunctionTransformer()),
            ("tab", _tab(**options)),
            ("scale", preprocessing.StandardScaler()),
            ("model", _standin()),
        ]
    )


def _grid(items):
    X_context, y_context, X, y = items
    return lazy.base.default_grid(
        min(y.min(), y_context.min()), max(y.max(), y_context.max())
    )


def _explain(model, items, method, **options):
    """``method`` on ``items``; permutation fits ``model`` first.

    The removal methods refit the whole, unfitted model.
    """
    X_context, y_context, X, y = items
    if method == "permutation":
        model = sklearn_base.clone(model).fit(X_context, y_context)
        return interp.explain(model, X, y, method=method, **options)
    if method in ("shapley", "loco"):
        options.setdefault("exact", True)
    if method == "shapley":
        options.setdefault("n_permutations", 2)
    return interp.explain(
        model, X, y, X_context, y_context, method=method, **options
    )


EMBEDDINGS = ("tab['cutout']", "tab['notes']", "tab['curve']", "tab[*]")


def test_stages_list_the_input_every_step_and_each_embedding():
    assert interp.stages(_standin()) == ("input",)
    assert interp.stages(_pipeline()) == (
        "input",
        "mine",
        *EMBEDDINGS,
        "tab",
        "scale",
    )
    nested = lazy.LazyPipeline([("tab", _tab()), ("inner", _pipeline()[2:])])
    assert interp.stages(nested)[-2:] == ("tab", "inner__scale")
    # An ensemble has the stages that all its members have, and up to
    # which they are alike: the same steps, with the same parameters but
    # their seeds.
    seeded = lazy.LazyPipeline(
        [
            ("mine", preprocessing.FunctionTransformer()),
            ("tab", _tab()),
            ("scale", preprocessing.StandardScaler()),
            ("model", standins.HistogramStandIn(random_state=7)),
        ]
    )
    pooled = lazy.LazyEnsembleModel([_pipeline(), seeded])
    assert interp.stages(pooled) == interp.stages(_pipeline())
    fewer = lazy.LazyEnsembleModel([_pipeline(), _pipeline(n_columns=2)])
    assert interp.stages(fewer) == ("input", "mine", *EMBEDDINGS)
    shorter = lazy.make_pipeline(_tab(), _standin())
    assert interp.stages(lazy.LazyEnsembleModel([_pipeline(), shorter])) == (
        "input",
    )


def test_an_unknown_stage_is_refused_with_the_models_stages(items):
    with pytest.raises(ValueError, match=r"stages\(model\), \['input'\]"):
        _explain(_standin(), items, "loco", at="scale")
    with pytest.raises(ValueError, match=r"\"tab\['cutout'\]\", \"tab\["):
        _explain(_pipeline(), items, "loco", at="tab['image']")


@pytest.mark.parametrize("method", ["shapley", "loco", "permutation"])
def test_every_removal_method_starts_at_every_stage_from_one_model(
    items, method
):
    # The whole model is the same at every stage, so its statistics are.
    model = _pipeline()
    explanations = {
        at: _explain(model, items, method, at=at, y_grid=_grid(items))
        for at in interp.stages(model)
    }
    # Each source column is one feature at every stage, the user's own
    # step's and the scaling's included; after the Tabularizer, the
    # table's reduced column, which mixes the tabular ones, is one too,
    # under the stage's name for it.
    items = dict.fromkeys(["cutout", "notes", "curve"], "column")
    tables = {"tab": {"table__pc0": "mixed"}, "scale": {"x3": "mixed"}}
    for at, explanation in explanations.items():
        table = tables.get(at, {"number": "column"})
        assert (
            dict(zip(explanation.feature_names, explanation.levels))
            == items | table
        )
    for at, explanation in explanations.items():
        assert explanation.stage == (None if at == "input" else at)
        np.testing.assert_allclose(
            explanation.full_values,
            explanations["input"].full_values,
            rtol=1e-9,
        )
        assert np.isfinite(explanation.values).all()
        if method == "shapley":
            np.testing.assert_allclose(explanation.sum_error, 0.0, atol=1e-9)


@pytest.mark.parametrize("method", ["shapley", "loco", "permutation"])
@pytest.mark.parametrize("remainder", ["passthrough", "drop"])
def test_a_columns_embedding_taken_as_one_feature_is_the_column(
    items, method, remainder
):
    # Removing or shuffling every column of an embedding removes or
    # shuffles the items, with the same draws.
    model = _pipeline(remainder=remainder)
    grid = _grid(items)
    raw = _explain(model, items, method, y_grid=grid, n_permutations=None)
    for at in ("tab['cutout']", "tab['curve']", "tab[*]"):
        embedded = _explain(
            model, items, method, at=at, y_grid=grid, n_permutations=None
        )
        assert embedded.feature_names == raw.feature_names
        np.testing.assert_allclose(embedded.values, raw.values, atol=1e-9)


def test_an_embedding_with_no_items_left_reduces_the_table_or_is_noise():
    X = pd.DataFrame({"number": np.arange(5.0)})
    kept = _stages.Embedded(_tab(), {"cutout": CUTOUT}).fit_transform(X)
    pd.testing.assert_frame_equal(kept, X.add_prefix("remainder__"))
    # A table wider than n_columns is reduced as the Tabularizer reduces
    # it: its principal components, of the standardized columns.
    wide = pd.DataFrame(
        np.random.default_rng(0).normal(size=(20, 3)), columns=["a", "b", "c"]
    )
    reduced = _stages.Embedded(_tab(n_columns=2)).fit_transform(wide)
    assert list(reduced.columns) == ["table__pc0", "table__pc1"]
    expected = decomposition.PCA(2, svd_solver="full").fit_transform(
        preprocessing.StandardScaler().fit_transform(wide)
    )
    np.testing.assert_allclose(reduced, expected, atol=1e-12)
    dropped = _stages.Embedded(_tab(remainder="drop"), {"cutout": CUTOUT})
    noise = dropped.fit_transform(X)
    assert list(noise.columns) == ["noise"]
    # The rows to predict get draws of their own, not the context's.
    assert not np.allclose(dropped.transform(X), noise)
    # A transformer that leaves no column leaves noise too.
    empty = compose.ColumnTransformer([], remainder="drop")
    none = _stages.Embedded(_tab(remainder=empty), {"cutout": CUTOUT})
    assert list(none.fit_transform(X).columns) == ["noise"]
    assert list(none.transform(X).columns) == ["noise"]


@pytest.mark.filterwarnings("ignore::lazy.EnsembleSizeWarning")
@pytest.mark.parametrize("method", ["loco", "permutation"])
def test_an_ensemble_explains_at_the_stages_up_to_which_its_members_agree(
    items, method
):
    members = [_pipeline(), _pipeline(n_columns=2)]
    model = lazy.LazyEnsembleModel(members, pooling="linear")
    grid = _grid(items)
    raw = _explain(model, items, method, y_grid=grid)
    for at in ("tab['cutout']", "tab[*]"):
        explanation = _explain(model, items, method, at=at, y_grid=grid)
        # A column of every member is one feature.
        assert explanation.feature_names == raw.feature_names
        np.testing.assert_allclose(
            explanation.full_values, raw.full_values, rtol=1e-9
        )
        opened = _explain(
            model,
            items,
            method,
            at=at,
            y_grid=grid,
            expand={"cutout": "embedding"},
        )
        assert opened.feature_names[1:5] == CUTOUT
        assert opened.n_members == opened.columns.n_members == 2
    with pytest.raises(ValueError, match="tab.n_columns is 4 and 2"):
        _explain(model, items, method, at="tab", y_grid=grid)
