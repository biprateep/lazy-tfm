# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""TabPOINTQuantile: what the uniform conformance suite does not cover.

The engine that runs upstream's code is tested in test_tabpoint_engine.py.
"""

import importlib

import fakes
import numpy as np
import pandas as pd
import pytest
import sources
import tiny_classifiers

import lazy
from lazy.models import _hub
from lazy.models import _tabpoint_source
from lazy.models import tabpoint

needs_tabpoint = pytest.mark.skipif(
    not sources.present(_tabpoint_source.SOURCE),
    reason="needs TabPOINT's source ($LAZY_TABPOINT_SRC)",
)


@pytest.fixture(scope="module")
def data():
    """A context, its targets and queries, as a tuple (X, y, X_test)."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(100, 4))
    y = 2.0 + np.sin(2.0 * X[:, 0]) + 0.1 * rng.normal(size=100)
    return X[:80], y[:80], X[80:]


@pytest.fixture
def backend(monkeypatch):
    """The backend on its fake engine."""
    return fakes.Backend("tabpoint", monkeypatch)


def _contexts(model):
    """What each member group's engine was handed."""
    return [handle.context for handle in model.handles_]


@needs_tabpoint
def test_the_pinned_recipe_is_upstreams():
    upstream = _tabpoint_source.SOURCE.load()
    alias = _tabpoint_source._ALIAS
    runtime = importlib.import_module(f"{alias}._runtime")
    predict = importlib.import_module(f"{alias}.predict")
    recipe = tabpoint._RECIPES["v1"]
    assert recipe["transforms"] == predict.VIEW_TRANSFORMS
    assert str(recipe["depth"]) == runtime.SETTINGS["POINT_EVAL_DEPTH"]
    assert upstream.distribution.LEVELS.size == tabpoint._N_QUANTILES
    assert upstream.distribution.MAX_ROWS == tabpoint._MAX_REGRESSION_ROWS


@pytest.mark.parametrize(
    ("params", "views", "transforms"),
    [
        (
            {"n_estimators": 5},
            [(0, 1, 2, 3, 4)],
            [("identity", "power", "robust", "rank", "identity")],
        ),
        # A member that runs on its own keeps its place in the cycle.
        (
            {"n_estimators": 3, "bag_size": 40},
            [(0,), (1,), (2,)],
            [("identity",), ("power",), ("robust",)],
        ),
        # lazy applies its own "robust", and upstream then transforms nothing.
        (
            {"n_estimators": 4, "transforms": ("none", "robust")},
            [(0, 2), (1, 3)],
            [("identity", "identity")] * 2,
        ),
    ],
)
def test_the_members_are_upstreams_views_in_turn(
    backend, data, params, views, transforms
):
    X, y, _ = data
    model = backend(**params).fit(X, y)
    assert [c.views for c in _contexts(model)] == views
    assert [c.transforms for c in _contexts(model)] == transforms
    groups = model.provenance_["tabpoint"]["groups"]
    assert [tuple(group["transforms"]) for group in groups] == transforms
    assert {(group["shape"], group["scale"]) for group in groups} == {
        ("atoms", 1.0)
    }


@pytest.mark.parametrize(
    ("params", "threshold"),
    [
        ({}, 4.0),
        ({"outlier_threshold": None}, None),
        ({"outlier_threshold": 2.5}, 2.5),
        ({"transforms": "none"}, None),
    ],
)
def test_upstreams_clip_follows_the_outlier_threshold(
    backend, data, params, threshold
):
    X, y, _ = data
    model = backend(**params).fit(X, y)
    assert [c.outlier_threshold for c in _contexts(model)] == [threshold]
    assert model.clippers_ == [None]  # lazy does not clip too.


def test_the_categorical_columns_follow_a_members_columns(backend, data):
    X, y, _ = data
    kinds = pd.Categorical(np.where(X[:, 0] > 0, "a", "b"))
    table = pd.DataFrame(X, columns=list("wxyz")).assign(x=kinds, z=kinds)
    model = backend(n_estimators=4, max_features=3, feature_shuffle=False)
    model.fit(table, y)
    drawn = [group.columns for group in model.member_groups_]
    assert len({tuple(columns) for columns in drawn}) > 1
    for context, columns in zip(_contexts(model), drawn, strict=True):
        assert context.categorical.tolist() == [c in (1, 3) for c in columns]


def test_the_model_says_that_it_keeps_no_caches(backend, data):
    X, y, _ = data
    for target in (y, y > 2.0):
        model = backend(kv_cache=True).fit(X, target)
        assert model.kv_cache_ is False
        assert model.provenance_["kv_cache"] is False


def test_a_class_that_the_bag_lacks_has_probability_zero(backend, data):
    X, _, X_test = data
    labels = np.array(list("abcdef"))[np.arange(len(X)) % 6]
    model = backend(n_estimators=1, bag_size=4)
    with pytest.warns(lazy.LazyWarning, match="only 4 context row"):
        model.fit(X, labels)
    (group,) = model.member_groups_
    present = np.isin(model.classes_, labels[group.rows])
    assert present.sum() == 4
    probabilities = model.predict_proba(X_test)
    assert (probabilities[:, ~present] == 0).all()
    assert (probabilities[:, present] > 0).all()


def test_a_regression_beyond_upstreams_limit_names_the_bag_size(
    monkeypatch, backend, data
):
    X, y, X_test = data
    monkeypatch.setattr(tabpoint, "_MAX_REGRESSION_ROWS", 60)
    with pytest.raises(ValueError, match="bag_size=60 with n_estimators >= 2"):
        backend().fit(X, y)
    with pytest.raises(ValueError, match="at most 60 .* read 72"):
        backend(bag_size=0.9).fit(X, y)
    assert backend(bag_size=60).fit(X, y).bag_rows_ == 60
    # A classification holds no weight for every pair of rows, and a constant
    # target runs no network.
    assert backend().fit(X, y > 2.0).n_context_ == 80
    assert (backend().fit(X, np.full(80, 2.0)).predict(X_test) == 2.0).all()


def test_mps_is_ruled_out():
    model = lazy.TabPOINTQuantile()
    assert "float64" in model._device_problem("mps")
    assert model._device_problem("cpu") is None
    assert model._device_problem("cuda:0") is None


@pytest.mark.parametrize("n_classes", [10, 11])
def test_the_provenance_says_when_upstreams_codes_run(backend, data, n_classes):
    X, _, _ = data
    labels = np.array(list("abcdefghijk"))[np.arange(len(X)) % n_classes]
    model = backend().fit(X, labels)
    assert model.provenance_["tabpoint"]["ecoc"] is (n_classes == 11)


@needs_tabpoint
def test_the_quantiles_follow_the_units_of_the_target(
    monkeypatch, tmp_path, data
):
    tiny_classifiers.install_tabpoint(monkeypatch, tmp_path)
    X, y, X_test = data
    model = lazy.TabPOINTQuantile(n_estimators=2, device="cpu", progress=False)
    locs = model.fit(X, y).predict_distribution(X_test).locs
    assert locs.shape == (len(X_test), 999)
    assert (np.diff(locs, axis=1) >= 0).all()
    np.testing.assert_allclose(
        model.fit(X, 40.0 * y - 7.0).predict_distribution(X_test).locs,
        40.0 * locs - 7.0,
        rtol=1e-5,
    )


@needs_tabpoint
@pytest.mark.checkpoint
def test_the_pinned_weights_predict_as_upstreams_estimators(monkeypatch, data):
    X, y, X_test = data
    codes = np.digitize(y, np.quantile(y, [1 / 3, 2 / 3]))
    model = lazy.TabPOINTQuantile(device="cpu", progress=False)
    labels = np.array(list("abc"))[codes]
    probabilities = model.fit(X, labels).predict_proba(X_test)
    tensors = model._network()._network.state_dict().values()
    assert sum(tensor.numel() for tensor in tensors) == (
        _hub.get_checkpoint("tabpoint").parameters
    )
    predict = tiny_classifiers.upstream_tabpoint(
        monkeypatch, model.checkpoint_, seed=model.handles_[0].context.seed
    )
    context, queries = pd.DataFrame(X), pd.DataFrame(X_test)
    np.testing.assert_allclose(
        probabilities,
        predict(context, codes, queries, "classification"),
        rtol=0,
        atol=1e-4,
    )
    (handle,) = model.fit(X, y).handles_
    theirs = _tabpoint_source.SOURCE.load().distribution.calibrate(
        tiny_classifiers.UpstreamTabPOINT(predict), context, handle.context.y
    )
    ours = handle.calibration
    assert (ours.shape, ours.scale) == (theirs["shape"], theirs["scale"])
    np.testing.assert_allclose(
        ours.residuals, theirs["residuals"], rtol=0, atol=1e-4
    )
