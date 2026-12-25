# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""TabPOINT's engine against upstream's own predictions.

Upstream's code runs on a small random network and on a CPU, so these tests
need TabPOINT's source and torch, but neither weights nor a GPU.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import special
import sources
import tiny_classifiers

from lazy.models import _tabpoint_engine
from lazy.models import _tabpoint_source

pytestmark = pytest.mark.skipif(
    not sources.present(_tabpoint_source.SOURCE),
    reason="needs TabPOINT's source ($LAZY_TABPOINT_SRC)",
)

N_CONTEXT = 110
# Upstream rounds the numbers to float32 once more than the engine does. On
# this table that moves an answer by up to 4e-6.
ROUNDING = 2e-5
CATEGORICAL = np.array([False, False, False, True, True])


@pytest.fixture
def folder(monkeypatch, tmp_path):
    """The checkpoint of a small random network."""
    return tiny_classifiers.install_tabpoint(monkeypatch, tmp_path)


@pytest.fixture
def engine(folder):
    """The engine on that network."""
    return _tabpoint_engine.Engine(
        folder, "cpu", mixed_precision=False, depth=48
    )


@pytest.fixture(scope="module")
def table():
    """Skewed numbers and two columns of codes, with gaps.

    The last column has more than 50 categories in the context, so upstream
    counts them, and the queries hold some that the context lacks.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(N_CONTEXT + 30, 5))
    X[:, 1] = np.exp(2.0 * X[:, 1])
    X[:, 3] = rng.integers(0, 4, len(X))
    X[:, 4] = rng.integers(0, 90, len(X))
    X[rng.random(X.shape) < 0.04] = np.nan
    context, queries = X[:N_CONTEXT, 4], X[N_CONTEXT:, 4]
    assert np.unique(context[~np.isnan(context)]).size > 50
    assert not np.isin(queries[~np.isnan(queries)], context).all()
    return X


@pytest.fixture(scope="module")
def frame(table):
    """The table as upstream takes it: its categories are strings."""
    frame = pd.DataFrame(table, columns=list("abcde"))
    for name in "de":
        frame[name] = [
            None if np.isnan(code) else f"{int(code):02d}"
            for code in frame[name]
        ]
        frame[name] = frame[name].astype(object)
    return frame


@pytest.fixture(scope="module")
def targets(table):
    """Standardized targets of the context rows."""
    noise = np.random.default_rng(1).normal(size=N_CONTEXT)
    y = np.sin(2.0 * np.nan_to_num(table[:N_CONTEXT, 0])) + 0.2 * noise
    return (y - y.mean()) / y.std()


def _context(table, y, **changes):
    """The first rows of ``table`` as the context of upstream's 8 views."""
    return _tabpoint_engine.Context(
        **{
            "X": table[:N_CONTEXT],
            "y": y,
            "n_classes": None,
            "categorical": CATEGORICAL,
            "views": tuple(range(8)),
            "transforms": ("identity", "power", "robust", "rank") * 2,
            "outlier_threshold": 4.0,
            "class_shuffle": True,
            "seed": 0,
            **changes,
        }
    )


@pytest.mark.parametrize("seed", [0, 7])
def test_the_quantiles_are_upstreams(
    monkeypatch, folder, engine, table, frame, targets, seed
):
    context = _context(table, targets, seed=seed)
    calibration = engine.calibrate(context)
    quantiles = engine.quantiles(context, calibration, table[N_CONTEXT:])
    predict = tiny_classifiers.upstream_tabpoint(monkeypatch, folder, seed=seed)
    upstream = _tabpoint_source.SOURCE.load().distribution
    regressor = tiny_classifiers.UpstreamTabPOINT(predict)
    rows, queries = frame[:N_CONTEXT], frame[N_CONTEXT:]
    _, weights, _ = upstream._read(regressor, rows, targets, queries)
    np.testing.assert_allclose(
        engine._weights(context, table[N_CONTEXT:]),
        np.stack(weights),
        rtol=0,
        atol=ROUNDING,
    )
    theirs = upstream.calibrate(regressor, rows, targets)
    assert calibration.shape == theirs["shape"]
    assert calibration.scale == theirs["scale"] != 1.0
    np.testing.assert_allclose(
        calibration.residuals, theirs["residuals"], rtol=0, atol=ROUNDING
    )
    # A quantile is one of the context's targets, so where rounding moves a
    # weight past its level, it moves to the next target; where that is the
    # median, the scale moves the whole row.
    expected = upstream.quantiles(regressor, rows, targets, queries, theirs)
    quantiles = np.maximum.accumulate(quantiles, axis=1)
    assert np.isclose(quantiles, expected, rtol=0, atol=ROUNDING).mean() > 0.95


@pytest.mark.parametrize(("n_classes", "seed"), [(3, 0), (3, 7), (14, 7)])
def test_the_probabilities_are_upstreams(
    monkeypatch, folder, engine, table, frame, n_classes, seed
):
    codes = np.arange(N_CONTEXT) % n_classes
    context = _context(table, codes, n_classes=n_classes, seed=seed)
    logs = engine.log_probabilities(context, table[N_CONTEXT:])
    predict = tiny_classifiers.upstream_tabpoint(monkeypatch, folder, seed=seed)
    np.testing.assert_allclose(
        special.softmax(logs, axis=1),
        predict(frame[:N_CONTEXT], codes, frame[N_CONTEXT:], "classification"),
        rtol=0,
        atol=ROUNDING,
    )


def test_a_query_weights_the_context_alone_as_among_others(
    engine, table, targets
):
    context, queries = _context(table, targets), table[N_CONTEXT:]
    np.testing.assert_allclose(
        engine._weights(context, queries[4:5]),
        engine._weights(context, queries)[:, 4:5],
        rtol=0,
        atol=1e-6,
    )


def test_a_table_read_in_pieces_weights_the_context_as_a_whole_one(
    monkeypatch, folder, engine, table, targets
):
    context = _context(table, targets)
    whole = engine._weights(context, table[N_CONTEXT:])
    monkeypatch.setattr(_tabpoint_engine, "_PIECE_CELLS", 300)
    pieces = _tabpoint_engine.Engine(
        folder, "cpu", mixed_precision=False, depth=48
    )
    cells = []
    pieces._network.blocks[0].mlp.register_forward_pre_hook(
        lambda _, args: cells.append(args[0][..., 0].numel())
    )
    np.testing.assert_allclose(
        pieces._weights(context, table[N_CONTEXT:]),
        whole,
        rtol=0,
        atol=ROUNDING,
    )
    assert max(cells) <= 300


def test_weights_turned_into_quantiles_in_blocks_give_the_same(
    monkeypatch, engine, table, targets
):
    context = _context(table, targets)
    whole = engine.calibrate(context)
    expected = engine.quantiles(context, whole, table[N_CONTEXT:])
    monkeypatch.setattr(_tabpoint_engine, "_WEIGHTS_AT_ONCE", 7 * 8 * N_CONTEXT)
    blocks = engine.calibrate(context)
    assert (blocks.shape, blocks.scale) == (whole.shape, whole.scale)
    np.testing.assert_allclose(
        engine.quantiles(context, blocks, table[N_CONTEXT:]),
        expected,
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize("n_rows", [1, 9])
def test_a_context_too_small_to_split_keeps_its_targets(
    engine, table, targets, n_rows
):
    context = _context(table, targets[:n_rows], X=table[:n_rows])
    calibration = engine.calibrate(context)
    assert (calibration.shape, calibration.scale) == ("atoms", 1.0)
    quantiles = engine.quantiles(context, calibration, table[N_CONTEXT:])
    distance = np.abs(quantiles[:, :, np.newaxis] - context.y).min(axis=2)
    assert distance.max() < 1e-12


def test_no_clip_leaves_an_outlier_where_it_is(engine, table, targets):
    """Of the identity member, whose columns are only standardized."""
    table = table.copy()
    table[0, 0] = 40.0
    values = [
        engine._values(
            _context(table, targets, outlier_threshold=threshold),
            0,
            table,
            targets,
        )[0]
        for threshold in (None, 4.0)
    ]
    x = table[:N_CONTEXT, 0]
    z = (x[0] - np.nanmean(x)) / np.nanstd(x)
    assert values[0][0, 0] == pytest.approx(z, rel=1e-5)
    assert values[1][0, 0] < values[0][0, 0] - 1.0
