# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""EXAONE Tabular's engine against upstream's own predictor.

Upstream's code runs on a small random network and on a CPU, so these tests
need EXAONE Tabular's source and torch, but neither weights nor a GPU.
"""

import os
import types

import numpy as np
import pytest
import sources
import tiny_classifiers

from lazy.models import _device
from lazy.models import _exaone_engine
from lazy.models import _exaone_source

pytestmark = pytest.mark.skipif(
    not sources.present(_exaone_source.SOURCE),
    reason="needs EXAONE Tabular's source ($LAZY_EXAONE_SRC)",
)

N_CONTEXT = 120
CATEGORICAL = np.array([False, False, False, True, True])
SEED = 5


@pytest.fixture
def make_engine(monkeypatch, tmp_path):
    """Makes an engine of either task, on a small random network."""
    paths = tiny_classifiers.install_exaone(monkeypatch, tmp_path)

    def make(*, classifies=False):
        task = "classification" if classifies else "regression"
        return _exaone_engine.Engine(
            paths[task], "cpu", classifies=classifies, mixed_precision=False
        )

    return make


@pytest.fixture(scope="module")
def table():
    """Heavy-tailed numbers and two columns of codes, with gaps.

    The last column has more than 50 categories in the context, so upstream
    counts them, and the queries hold some that the context lacks.
    """
    rng = np.random.default_rng(0)
    X = rng.standard_t(2, size=(N_CONTEXT + 30, 5))
    X[:, 3] = rng.integers(0, 4, len(X))
    X[:, 4] = rng.integers(0, 70, len(X))
    X[rng.random(X.shape) < 0.05] = np.nan
    context, queries = X[:N_CONTEXT, 4], X[N_CONTEXT:, 4]
    assert np.unique(context[~np.isnan(context)]).size > 50
    assert not np.isin(queries[~np.isnan(queries)], context).all()
    # Upstream reads the numbers in float32.
    return X.astype(np.float32).astype(np.float64)


@pytest.fixture(scope="module")
def targets(table):
    """Targets of the context rows, on a scale of their own."""
    return 7.0 + 3.0 * np.sin(np.nan_to_num(table[:N_CONTEXT, 0]))


def _context(table, y, **changes):
    """The first rows of ``table`` as the context of upstream's four members."""
    return _exaone_engine.Context(
        **{
            "X": table[:N_CONTEXT],
            "y": y,
            "classifies": False,
            "categorical": CATEGORICAL,
            "transforms": ("power", "identity", "robust", "robust"),
            "outlier_threshold": 4.0,
            "max_columns": 500,
            "feature_shuffle": True,
            "class_shuffle": True,
            "seed": SEED,
            **changes,
        }
    )


def _standardized(y):
    return (y - y.mean()) / y.std()


@pytest.mark.skipif(
    not hasattr(os, "preadv"), reason="upstream's reader needs os.preadv"
)
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_the_weights_are_those_that_upstreams_reader_gives(
    monkeypatch, tmp_path, task
):
    path = tiny_classifiers.install_exaone(monkeypatch, tmp_path)[task]
    ours = _exaone_engine._read_weights(path, task == "classification")
    reader = _exaone_source.SOURCE.load().checkpoint
    theirs = reader.load_host_weights(path, task=task).weights
    assert ours.description == theirs.description
    assert ours.tensors.keys() == theirs.tensors.keys()
    for role, tensor in ours.tensors.items():
        np.testing.assert_array_equal(tensor, theirs.tensors[role])


def _upstreams_prediction(monkeypatch, engine, table, y):
    """What upstream's own ensemble gives for the queries."""
    predictor = tiny_classifiers.upstream_exaone(monkeypatch, engine, seed=SEED)
    predictor.fit(table[:N_CONTEXT], y, CATEGORICAL)
    return predictor.predict(table[N_CONTEXT:])


def test_the_mean_of_the_quantiles_is_upstreams_prediction(
    monkeypatch, make_engine, table, targets
):
    engine = make_engine()
    fitted = engine.fit(_context(table, _standardized(targets)))
    quantiles = engine.predict(fitted, table[N_CONTEXT:])
    assert quantiles.shape == (30, 999)
    assert (np.diff(quantiles) >= 0).all()
    np.testing.assert_allclose(
        quantiles.mean(axis=1) * targets.std() + targets.mean(),
        _upstreams_prediction(monkeypatch, engine, table, targets),
        rtol=0,
        atol=1e-9,
    )


# Past 10 classes, upstream runs error-correcting output codes.
@pytest.mark.parametrize("n_classes", [3, 14])
def test_the_logits_give_upstreams_class_probabilities(
    monkeypatch, make_engine, table, n_classes
):
    codes = np.random.default_rng(1).permutation(N_CONTEXT) % n_classes
    engine = make_engine(classifies=True)
    fitted = engine.fit(_context(table, codes, classifies=True))
    logits = engine.predict(fitted, table[N_CONTEXT:])
    assert logits.shape == (30, n_classes)
    odds = np.exp(logits - logits.max(axis=1, keepdims=True))
    np.testing.assert_allclose(
        odds / odds.sum(axis=1, keepdims=True),
        _upstreams_prediction(monkeypatch, engine, table, codes),
        rtol=0,
        atol=1e-6,
    )


@pytest.mark.parametrize("classifies", [False, True])
def test_the_caches_keep_the_answer_within_the_memory_promised(
    make_engine, table, targets, classifies
):
    y = np.arange(N_CONTEXT) % 14 if classifies else _standardized(targets)
    engine = make_engine(classifies=classifies)
    fitted = engine.fit(_context(table, y, classifies=classifies))
    whole = engine.predict(fitted, table[N_CONTEXT:])
    engine.record(fitted)
    held = sum(record.nbytes for record in fitted.records.values())
    assert 0 < held <= engine.cache_bytes(fitted)
    np.testing.assert_allclose(
        engine.predict(fitted, table[N_CONTEXT:]), whole, rtol=0, atol=1e-5
    )


def test_without_a_shuffle_every_member_reads_the_tables_order(
    make_engine, table, targets
):
    engine = make_engine()
    fitted = engine.fit(
        _context(table, _standardized(targets), feature_shuffle=False)
    )
    # The numbers, the counts of the last column, then the categories.
    order = [0, 1, 2, 4, 3, 4]
    for view in fitted.views:
        assert [origin.column for origin in view.origins] == order
    # The context as queries: its columns come in the same order.
    encoded = _exaone_engine._encode(
        table[:N_CONTEXT], CATEGORICAL, "cpu", fitted.category_state
    )
    for view, rows in zip(
        fitted.views, fitted.pipeline.transform(encoded), strict=True
    ):
        np.testing.assert_allclose(rows, view.features, rtol=1e-6)


def test_without_a_class_shuffle_every_member_numbers_the_classes_alike(
    make_engine, table
):
    codes = np.arange(N_CONTEXT) % 3
    engine = make_engine(classifies=True)
    fitted = engine.fit(
        _context(table, codes, classifies=True, class_shuffle=False)
    )
    for view in fitted.views:
        np.testing.assert_array_equal(view.labels, codes)
        np.testing.assert_array_equal(view.classes, [0, 1, 2])


def test_the_clip_starts_at_the_threshold_and_upstreams_comes_back(
    make_engine, table, targets
):
    engine = make_engine()
    operations = _exaone_source.SOURCE.load().operations

    def largest(threshold):
        """The largest number a member reads, in standard deviations."""
        fitted = engine.fit(
            _context(
                table,
                _standardized(targets),
                transforms=("identity",),
                outlier_threshold=threshold,
            )
        )
        (view,) = fitted.views
        numbers = np.asarray(view.features)[:, ~np.asarray(view.categorical)]
        return np.nanmax(np.abs(numbers))

    numbers = table[:N_CONTEXT, :3]
    scores = (numbers - np.nanmean(numbers, axis=0)) / np.nanstd(
        numbers, axis=0
    )
    assert largest(None) == pytest.approx(np.nanmax(np.abs(scores)), rel=1e-4)
    assert largest(None) > largest(4.0) > largest(1.0) > 1.0
    assert operations.SIGMA_THRESHOLD == 4.0


def test_a_context_of_constant_columns_is_refused(make_engine, targets):
    context = _context(np.ones((N_CONTEXT, 5)), targets)
    with pytest.raises(ValueError, match="every column is constant"):
        make_engine().fit(context)


def test_a_category_the_context_lacks_is_a_missing_one(
    make_engine, table, targets
):
    engine = make_engine()
    fitted = engine.fit(_context(table, _standardized(targets)))
    context = table[:N_CONTEXT, 4]
    # A code between those of the context, one past them all, and a gap.
    absent = np.setdiff1d(np.arange(np.nanmax(context)), context)[0]
    queries = np.repeat(table[N_CONTEXT : N_CONTEXT + 1], 3, axis=0)
    queries[:, 4] = [absent, 99.0, np.nan]
    between, past, missing = engine.predict(fitted, queries)
    np.testing.assert_allclose(between, missing, rtol=0, atol=1e-5)
    np.testing.assert_allclose(past, missing, rtol=0, atol=1e-5)


def test_upstream_plans_for_the_memory_that_lazy_finds_on_an_integrated_gpu(
    monkeypatch,
):
    budgets = _exaone_source.SOURCE.load().budget
    # Of 30 bytes that PyTorch holds, 20 are unused.
    budget = budgets.MemoryBudget(
        1_000, lambda: budgets.Reading(5, 30, 10, 1_000), margin=0
    )
    owner = types.SimpleNamespace(_live_budget=lambda: budget)
    _exaone_engine._plan_for_shared_memory(owner, "cuda:0")
    monkeypatch.setattr(_device, "free_memory", lambda device: 120)
    assert budget.read() == budgets.Reading(100, 30, 10, 1_000)
    assert budget.with_margin(0).usable() == 100
    # Never less than upstream's own figure.
    monkeypatch.setattr(_device, "free_memory", lambda device: 22)
    assert budget.read().free == 5
