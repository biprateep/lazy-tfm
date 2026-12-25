# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""EXAONEQuantile: what the uniform conformance suite does not cover.

The engine that runs upstream's code is tested in test_exaone_engine.py, and
the classifier against upstream's in test_upstream_classifiers.py.
"""

import importlib
import pickle
import sys
import types
import warnings

import fakes
import numpy as np
import pandas as pd
import pytest
import sources
import tiny_classifiers

import lazy
from lazy.models import _device
from lazy.models import _exaone_source
from lazy.models import _hub
from lazy.models import exaone

needs_exaone = pytest.mark.skipif(
    not sources.present(_exaone_source.SOURCE),
    reason="needs EXAONE Tabular's source ($LAZY_EXAONE_SRC)",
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
    return fakes.Backend("exaone", monkeypatch)


def _contexts(model):
    """What each member group's engine was handed."""
    return [handle.context for handle in model.handles_]


# -- the source --------------------------------------------------------------


@needs_exaone
def test_the_pinned_recipes_are_upstreams_presets():
    upstream = _exaone_source.SOURCE.load()
    ensemble = importlib.import_module("exaonetabular._inference.ensemble")
    for recipe in exaone._RECIPES.values():
        assert recipe["outlier_threshold"] == (
            upstream.operations.SIGMA_THRESHOLD
        )
        assert recipe["max_columns"] == upstream.pipeline.COLUMN_CAP
    base = [
        getattr(upstream.pipeline, name.upper())
        for name in exaone._RECIPES["v1.5"]["transforms"]
    ]
    assert tuple(base) == ensemble._options(4)


def test_another_copy_of_the_package_is_refused(monkeypatch, tmp_path):
    """Its modules name one another, so a process can hold one copy."""
    theirs, ours = tmp_path / "theirs", tmp_path / "ours"
    theirs.mkdir()
    ours.mkdir()
    monkeypatch.setitem(
        sys.modules,
        "exaonetabular",
        types.SimpleNamespace(__path__=[str(theirs)]),
    )
    with pytest.raises(ImportError, match="Restart Python") as raised:
        _exaone_source._import_modules({"exaonetabular": ours})
    assert str(theirs) in str(raised.value)
    assert str(ours) in str(raised.value)


# -- what each member is asked to do -----------------------------------------


@pytest.mark.parametrize(
    ("params", "transforms"),
    [
        (
            {"n_estimators": 5},
            [("power", "identity", "robust", "robust", "power")],
        ),
        ({"version": "v1.5-fast", "n_estimators": 3}, [("robust",) * 3]),
        # A member that runs on its own keeps its place in the cycle.
        (
            {"n_estimators": 3, "bag_size": 40},
            [("power",), ("identity",), ("robust",)],
        ),
        # lazy applies its own "robust", and upstream then transforms nothing.
        (
            {"n_estimators": 4, "transforms": ("none", "robust")},
            [("identity", "identity")] * 2,
        ),
    ],
)
def test_the_members_cycle_through_the_versions_transforms(
    backend, data, params, transforms
):
    X, y, _ = data
    model = backend(**params).fit(X, y)
    assert [c.transforms for c in _contexts(model)] == transforms
    groups = model.provenance_["exaone"]["groups"]
    assert [tuple(group["transforms"]) for group in groups] == transforms
    assert [group["seed"] for group in groups] == [
        c.seed for c in _contexts(model)
    ]


@pytest.mark.parametrize(
    ("params", "threshold"),
    [
        ({}, 4.0),
        ({"outlier_threshold": None}, None),
        ({"outlier_threshold": 2.5}, 2.5),
        ({"transforms": "none"}, None),
        ({"transforms": "none", "outlier_threshold": 2.5}, 2.5),
    ],
)
def test_upstreams_clip_follows_the_outlier_threshold(
    backend, data, params, threshold
):
    X, y, _ = data
    model = backend(**params).fit(X, y)
    assert [c.outlier_threshold for c in _contexts(model)] == [threshold]
    assert model.clippers_ == [None]  # lazy does not clip too.


@pytest.mark.parametrize("params", [{}, {"bag_size": 40}, {"max_features": 2}])
@pytest.mark.parametrize("shuffle", [True, False])
def test_upstream_shuffles_the_columns_of_every_member(
    backend, data, params, shuffle
):
    """Also of one that runs on its own, whose columns lazy leaves in order."""
    X, y, _ = data
    model = backend(feature_shuffle=shuffle, **params).fit(X, y)
    assert {c.feature_shuffle for c in _contexts(model)} == {shuffle}
    for group in model.member_groups_:
        assert group.permutation is None


def test_the_categorical_columns_follow_a_members_columns(backend, data):
    X, y, _ = data
    kinds = pd.Categorical(np.where(X[:, 0] > 0, "a", "b"))
    table = pd.DataFrame(X, columns=list("wxyz")).assign(x=kinds, z=kinds)
    model = backend(n_estimators=4, max_features=3).fit(table, y)
    drawn = [group.columns for group in model.member_groups_]
    assert len({tuple(columns) for columns in drawn}) > 1
    for context, columns in zip(_contexts(model), drawn, strict=True):
        assert context.categorical.tolist() == [c in (1, 3) for c in columns]


def test_the_quantiles_are_in_the_units_of_the_target(backend, data):
    X, y, X_test = data
    plain = backend().fit(X, y).predict_distribution(X_test).locs
    other = backend().fit(X, 40.0 * y - 7.0).predict_distribution(X_test).locs
    np.testing.assert_allclose(other, 40.0 * plain - 7.0)


# -- classes -----------------------------------------------------------------


@pytest.mark.parametrize("shuffle", [True, False])
def test_upstream_shuffles_the_classes_as_asked(backend, data, shuffle):
    X, y, _ = data
    model = backend(class_shuffle=shuffle).fit(X, y > 2.0)
    assert [c.class_shuffle for c in _contexts(model)] == [shuffle]


# A bag holds as many classes as it has rows; one class needs no network.
@pytest.mark.parametrize("bag_size", [1, 4])
def test_a_class_that_the_bag_lacks_has_probability_zero(
    backend, data, bag_size
):
    X, _, X_test = data
    labels = np.array(list("abcdef"))[np.arange(len(X)) % 6]
    model = backend(n_estimators=1, bag_size=bag_size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)  # A small bag.
        model.fit(X, labels)
    (group,) = model.member_groups_
    present = np.isin(model.classes_, labels[group.rows])
    assert present.sum() == bag_size
    probabilities = model.predict_proba(X_test)
    assert (probabilities[:, ~present] == 0).all()
    assert (probabilities[:, present] > 0).all()


# The head has ten classes; "ecoc" asks for lazy's own codes.
@pytest.mark.parametrize(
    ("n_classes", "extension", "upstreams"),
    [(10, "auto", False), (11, "auto", True), (11, "ecoc", False)],
)
def test_the_provenance_says_whether_upstreams_class_codes_ran(
    backend, data, n_classes, extension, upstreams
):
    X, _, _ = data
    labels = np.arange(len(X)) % n_classes
    model = backend(task="classification", class_extension=extension)
    model.fit(X, labels)
    assert model.provenance_["exaone"]["ecoc"] is upstreams


def test_each_task_runs_its_own_weights_with_the_caches(backend, data):
    X, y, _ = data
    targets = {"regressor": y, "classifier": np.where(y > 2.0, "high", "low")}
    for task, target in targets.items():
        model = backend(version="v1.5-fast").fit(X, target)
        assert model._network().checkpoint.name == (
            f"exaone-tabular-{task}-v1.5_fast.safetensors"
        )
        assert all(handle.fitted.cached for handle in model.handles_)


# -- the caches --------------------------------------------------------------


def _no_memory(monkeypatch, model):
    """Leaves no host memory for the caches of ``model``'s engine."""
    monkeypatch.setattr(
        type(model._network()), "free_bytes", lambda engine: 100
    )


def test_caches_that_do_not_fit_are_left_out_for_every_member(
    monkeypatch, backend, data
):
    X, y, X_test = data
    cached = backend(n_estimators=3, bag_size=40).fit(X, y)
    assert all(handle.fitted.cached for handle in cached.handles_)
    _no_memory(monkeypatch, cached)
    # Each of the three takes 40 of the 80 bytes that upstream's rule allows.
    with pytest.warns(lazy.PerformanceWarning, match="without the key/value"):
        model = backend(n_estimators=3, bag_size=40).fit(X, y)
    assert model.kv_cache_ is False
    assert model.provenance_["kv_cache"] is False
    assert not any(handle.fitted.cached for handle in model.handles_)
    np.testing.assert_array_equal(
        model.predict_proba(X_test), cached.predict_proba(X_test)
    )


def test_memory_that_pytorch_holds_unused_makes_room_for_the_caches(
    monkeypatch, backend, data
):
    X, y, _ = data
    free = [100]
    engine = type(backend().fit(X, y)._network())
    monkeypatch.setattr(engine, "free_bytes", lambda engine: free[-1])
    monkeypatch.setattr(
        _device, "release_host_memory", lambda device: free.append(1_000)
    )
    model = backend(n_estimators=3, bag_size=40).fit(X, y)
    assert model.kv_cache_ is True


def test_an_unpickled_model_caches_only_if_its_caches_fit_there(
    monkeypatch, backend, data
):
    X, y, X_test = data
    model = backend(n_estimators=3, bag_size=40).fit(X, y)
    expected = model.predict_proba(X_test)
    restored = pickle.loads(pickle.dumps(model))
    _no_memory(monkeypatch, model)
    with pytest.warns(lazy.PerformanceWarning, match="without the key/value"):
        np.testing.assert_array_equal(restored.predict_proba(X_test), expected)
    assert restored.kv_cache_ is False
    assert model.kv_cache_ is True


# -- where and how precisely it runs -----------------------------------------


@pytest.mark.parametrize("flash", [True, False])
def test_a_gpu_without_flash_attention_runs_in_float32(
    monkeypatch, backend, data, flash
):
    X, y, _ = data
    monkeypatch.setattr(_device, "resolve_device", lambda device: "cuda:0")
    monkeypatch.setattr(_device, "has_flash_attention", lambda device: flash)
    model = backend(device="cuda:0")
    if flash:
        model.fit(X, y)
    else:
        with pytest.warns(lazy.PerformanceWarning, match="FlashAttention"):
            model.fit(X, y)
    assert model.mixed_precision_ is flash
    assert model._network().mixed_precision is flash
    assert model.provenance_["exaone"]["precision"] == (
        "float16" if flash else "float32"
    )


def test_float32_on_a_gpu_asks_nothing_of_flash_attention(
    monkeypatch, backend, data
):
    X, y, _ = data
    monkeypatch.setattr(_device, "resolve_device", lambda device: "cuda:0")
    monkeypatch.setattr(
        _device, "has_flash_attention", lambda device: pytest.fail("asked")
    )
    model = backend(device="cuda:0", mixed_precision=False).fit(X, y)
    assert model._network().mixed_precision is False


def test_mps_is_ruled_out_whatever_the_version():
    for version in lazy.list_versions("exaone"):
        model = lazy.EXAONEQuantile(version=version)
        assert "float64" in model._device_problem("mps")
        assert model._device_problem("cpu") is None
        assert model._device_problem("cuda:0") is None


# -- upstream's weights ------------------------------------------------------


@needs_exaone
@pytest.mark.checkpoint
@pytest.mark.parametrize("task", ["regression", "classification"])
@pytest.mark.parametrize("version", lazy.list_versions("exaone"))
def test_every_pinned_version_loads_and_answers(version, task, data):
    X, y, X_test = data
    target = y if task == "regression" else np.where(y > 2.0, "high", "low")
    model = lazy.EXAONEQuantile(
        version=version, n_estimators=1, device="cpu", progress=False
    ).fit(X, target)
    rising = np.sin(2.0 * X_test[:, 0])
    if task == "regression":
        locs = model.predict_distribution(X_test).locs
        assert locs.shape == (len(X_test), exaone._N_QUANTILES)
        assert (np.diff(locs, axis=1) >= 0).all()
        assert np.corrcoef(locs.mean(axis=1), rising)[0, 1] > 0.95
    else:
        high = model.predict_proba(X_test)[:, 0]
        assert np.corrcoef(high, rising)[0, 1] > 0.8
    key = version if task == "regression" else f"{version}:classifier"
    bundle = model._network()._owner.bundle
    assert sum(bundle.tensor(role).numel() for role in bundle.roles) == (
        _hub.get_checkpoint("exaone", key).parameters
    )


@needs_exaone
@pytest.mark.checkpoint
def test_four_members_are_upstreams_base_preset_of_four(monkeypatch, data):
    """Upstream predicts the average of the quantiles."""
    X, y, X_test = data
    # Upstream reads the numbers in float32.
    X, X_test = X.astype(np.float32), X_test.astype(np.float32)
    model = lazy.EXAONEQuantile(
        n_estimators=4, device="cpu", progress=False
    ).fit(X, y)
    (group,) = model.member_groups_
    upstream = tiny_classifiers.upstream_exaone(
        monkeypatch, model._network(), seed=group.seed
    )
    upstream.fit(X, y, np.zeros(X.shape[1], dtype=bool))
    np.testing.assert_allclose(
        model.predict_distribution(X_test).locs.mean(axis=1),
        upstream.predict(X_test),
        rtol=0,
        atol=1e-5 * y.std(),
    )
