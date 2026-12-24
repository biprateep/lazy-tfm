# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for low-memory wide-embedding Tabularizer PCA and projection (#970)."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pandas as pd
import pytest

from lazy.encoders import _base
from lazy.encoders import tabularizer


class _ArrayEncoder(_base.BaseEncoder):
    """Returns pre-computed embedding rows unchanged (including NaNs)."""

    modality = "time"
    precision = np.float32

    def __init__(self, width: int, batch_size: int = 32, cache: bool = False):
        self.width = width
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        return self.width

    def _encode(self, items: list[object]) -> np.ndarray:
        return np.stack(list(items)).astype(np.float64)

    def fit(self, items, y=None):
        del items, y
        self._n_features_out = self.width
        return self

    def transform(self, items):
        return np.stack(list(items)).astype(np.float64)

    def get_feature_names_out(self, input_features=None):
        del input_features
        return np.array([f"e{i}" for i in range(self.width)], dtype=object)


def _table_from_block(block: np.ndarray, extra: np.ndarray | None = None):
    data: dict[str, object] = {"emb": [row for row in block]}
    if extra is not None:
        for j in range(extra.shape[1]):
            data[f"x{j}"] = extra[:, j]
    return pd.DataFrame(data)


def test_chunked_finite_moments_match_unchunked_with_missing_and_constants(
    monkeypatch,
):
    rng = np.random.default_rng(9701)
    base = rng.normal(size=(35, 13))
    base[:, 0] = 5.0  # constant
    base[:, 1] = np.nan  # all missing
    base[3, 2] = np.nan
    base[7, 2] = np.inf
    base[11, 3] = -np.inf
    base[0:30, 4] = 2.0
    base[30:, 4] = 2.0 + 1e-12
    eps = float(np.finfo(np.float32).eps)

    for order in ("C", "F"):
        values = np.array(base, order=order, copy=True)
        monkeypatch.setattr(
            tabularizer, "_MOMENT_CHUNK_BYTES", 32 * 1024 * 1024
        )
        want_mean, want_scale, want_varies = tabularizer._finite_moments(
            values, eps
        )
        # step = 4 and step = 2 both leave 13 % step == 1 trailing column.
        for tile_cols in (4, 2):
            monkeypatch.setattr(
                tabularizer, "_MOMENT_CHUNK_BYTES", 8 * len(values) * tile_cols
            )
            got_mean, got_scale, got_varies = tabularizer._finite_moments(
                values, eps
            )
            np.testing.assert_array_equal(got_mean, want_mean)
            np.testing.assert_array_equal(got_scale, want_scale)
            np.testing.assert_array_equal(got_varies, want_varies)


def test_in_place_standardization_preserves_inputs_and_matches_reference(
    monkeypatch,
):
    rng = np.random.default_rng(9702)
    eps = float(np.finfo(np.float64).eps)
    monkeypatch.setattr(tabularizer, "_MOMENT_CHUNK_BYTES", 8 * 10 * 4)

    # No-missing source.
    clean = rng.normal(size=(24, 10))
    clean_orig = clean.copy()
    rows_all = np.ones(len(clean), dtype=bool)
    mean, scale, _ = tabularizer._finite_moments(clean, eps)
    got, obs = tabularizer._standardize_source(clean, rows_all, mean, scale)
    want = (clean_orig - mean) / scale
    assert obs is None
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(clean, clean_orig)

    # Partly missing source with an all-NaN row excluded by `rows`.
    gappy = rng.normal(size=(24, 10))
    gappy[2, :] = np.nan
    gappy[5, 3] = np.nan
    gappy[14, 0] = np.nan
    gappy_orig = gappy.copy()
    rows_present = ~np.isnan(gappy).all(axis=1)
    mean_g, scale_g, _ = tabularizer._finite_moments(gappy, eps)
    got_g, obs_g = tabularizer._standardize_source(
        gappy, rows_present, mean_g, scale_g
    )
    block_rows = gappy_orig[rows_present]
    want_obs = ~np.isnan(block_rows)
    safe = np.where(want_obs, block_rows, 0.0)
    want_g = np.where(want_obs, (safe - mean_g) / scale_g, 0.0)
    np.testing.assert_array_equal(obs_g, want_obs)
    np.testing.assert_array_equal(got_g, want_g)
    np.testing.assert_array_equal(gappy, gappy_orig)

    # Table branch with non-finite entry.
    table = rng.normal(size=(24, 10))
    table[4, 2] = np.inf
    table[9, 7] = np.nan
    table_orig = table.copy()
    t_mean, t_scale, _ = tabularizer._finite_moments(table, eps)
    got_t = tabularizer._standardize_table(table, t_mean, t_scale)
    want_t_raw = (table_orig - t_mean) / t_scale
    want_t = np.where(np.isfinite(want_t_raw), want_t_raw, 0.0)
    np.testing.assert_array_equal(got_t, want_t)
    np.testing.assert_array_equal(table, table_orig)


def test_fit_reduction_keeps_input_blocks_unmutated_and_matches_reference(
    monkeypatch,
):
    rng = np.random.default_rng(9703)
    block = rng.normal(size=(30, 18))
    block[7, 4] = np.nan
    extra = rng.normal(size=(30, 3))
    frame = _table_from_block(block, extra)
    block_copy = block.copy()

    tab_ref = tabularizer.Tabularizer(
        {"emb": _ArrayEncoder(block.shape[1])},
        n_columns=6,
        statistics=False,
        noise_floor=True,
        remainder="passthrough",
    )
    out_ref = tab_ref.fit_transform(frame)

    monkeypatch.setattr(tabularizer, "_MOMENT_CHUNK_BYTES", 8 * 18 * 5)
    monkeypatch.setattr(tabularizer, "_LARGE_TABLE_BYTES", 0)
    monkeypatch.setattr(tabularizer, "_PROJECT_CHUNK_BYTES", 8 * 21 * 4)
    monkeypatch.setattr(tabularizer, "_PROJECT_MIN_ROWS", 4)
    monkeypatch.setattr(tabularizer, "_VAR_CHUNK_BYTES", 8 * 18 * 3)

    tab_got = tabularizer.Tabularizer(
        {"emb": _ArrayEncoder(block.shape[1])},
        n_columns=6,
        statistics=False,
        noise_floor=True,
        remainder="passthrough",
    )
    out_got = tab_got.fit_transform(frame)
    query_ref = tab_ref.transform(frame.iloc[:11])
    query_got = tab_got.transform(frame.iloc[:11])

    np.testing.assert_array_equal(block, block_copy)
    np.testing.assert_allclose(
        out_got.to_numpy(), out_ref.to_numpy(), rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        query_got.to_numpy(), query_ref.to_numpy(), rtol=1e-13, atol=1e-13
    )
    assert tab_got.noise_floor_ == tab_ref.noise_floor_


def test_blocked_projection_single_block_empty_spans_torch_and_module(
    monkeypatch,
):
    rng = np.random.default_rng(9704)
    block = rng.normal(size=(20, 12))
    others = rng.normal(size=(20, 2))
    copied = tabularizer._side_by_side([block], others)
    assert copied is not block
    assert not np.shares_memory(copied, block)
    np.testing.assert_array_equal(copied, block)

    passthrough = tabularizer._Passthrough(feature_names=[], feature_sources=[])
    passed_out = passthrough.reduce(
        [block],
        others,
        (np.zeros(12), np.ones(12), np.zeros(2), np.ones(2)),
    )
    assert not np.shares_memory(passed_out, block)
    np.testing.assert_array_equal(passed_out, block)

    # _standardized skips _side_by_side for a single block without mutating it.
    block_orig = block.copy()
    std_moments = (
        rng.normal(size=12),
        np.abs(rng.normal(size=12)) + 0.5,
        rng.normal(size=2),
        np.abs(rng.normal(size=2)) + 0.5,
    )
    want_joined, _ = tabularizer._standardized(
        [block[:, :6], block[:, 6:]], others, *std_moments
    )
    want_absent = np.all(np.isnan(block), axis=1, keepdims=True)

    def _no_side_by_side(*args, **kwargs):
        raise AssertionError("_side_by_side should not be called")

    monkeypatch.setattr(tabularizer, "_side_by_side", _no_side_by_side)
    got_joined, got_absent = tabularizer._standardized(
        [block], others, *std_moments
    )
    np.testing.assert_array_equal(got_joined, want_joined)
    np.testing.assert_array_equal(got_absent, want_absent)
    np.testing.assert_array_equal(block, block_orig)
    monkeypatch.undo()

    # Empty spans skip _standardized completely.
    empty = tabularizer._Components(
        components=np.zeros((0, 12)),
        offset=np.zeros(0),
        blocks=np.zeros(0, dtype=int),
        starts=np.array([0, 12]),
        raw=(0,),
        raw_names=("a",),
    )
    moments = (np.zeros(12), np.ones(12), np.zeros(0), np.ones(0))

    def _boom(*args, **kwargs):
        raise AssertionError("_standardized should not be called")

    monkeypatch.setattr(tabularizer, "_standardized", _boom)
    passed = empty.reduce([block], others[:, :0], moments)
    np.testing.assert_array_equal(passed, block)
    monkeypatch.undo()

    # Non-rowwise _Module stays unblocked; torch tensors bypass chunking.
    torch = pytest.importorskip("torch")
    calls = []
    orig_std = tabularizer._standardized

    def _spy(*args, **kwargs):
        calls.append(args[0][0].shape[0])
        return orig_std(*args, **kwargs)

    monkeypatch.setattr(tabularizer, "_standardized", _spy)
    monkeypatch.setattr(tabularizer, "_LARGE_TABLE_BYTES", 0)
    monkeypatch.setattr(tabularizer, "_PROJECT_CHUNK_BYTES", 8 * 14 * 3)
    monkeypatch.setattr(tabularizer, "_PROJECT_MIN_ROWS", 3)

    mod = tabularizer._Module(
        network=torch.nn.Linear(15, 2, dtype=torch.float64), width=2
    )
    mod.reduce(
        [block],
        others,
        (np.zeros(12), np.ones(12), np.zeros(2), np.ones(2)),
    )
    assert calls == [20]

    calls.clear()
    comp = tabularizer._Components(
        components=rng.normal(size=(3, 14)),
        offset=rng.normal(size=3),
        blocks=np.zeros(3, dtype=int),
        starts=np.array([0, 14]),
    )
    t_block = torch.tensor(block, dtype=torch.float64, requires_grad=True)
    t_others = torch.tensor(others, dtype=torch.float64)
    out = comp.reduce(
        [t_block],
        t_others,
        (np.zeros(12), np.ones(12), np.zeros(2), np.ones(2)),
    )
    assert calls == [20]
    loss = out.sum()
    loss.backward()
    assert t_block.grad is not None and torch.isfinite(t_block.grad).all()


def test_chunked_helpers_keep_peak_allocation_small(monkeypatch):
    rng = np.random.default_rng(9705)
    block = rng.normal(size=(64, 4000))
    one_copy = block.nbytes
    eps = float(np.finfo(np.float32).eps)
    rows = np.ones(len(block), dtype=bool)
    monkeypatch.setattr(tabularizer, "_MOMENT_CHUNK_BYTES", 256 * 1024)
    monkeypatch.setattr(tabularizer, "_LARGE_TABLE_BYTES", 0)
    monkeypatch.setattr(tabularizer, "_PROJECT_CHUNK_BYTES", 256 * 1024)
    monkeypatch.setattr(tabularizer, "_PROJECT_MIN_ROWS", 4)

    tracemalloc.start()
    mean, scale, _ = tabularizer._finite_moments(block, eps)
    _, peak_moments = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    std_block, obs = tabularizer._standardize_source(block, rows, mean, scale)
    _, peak_std = tracemalloc.get_traced_memory()
    assert obs is None
    del std_block
    comp = tabularizer._Components(
        components=rng.normal(size=(4, 4000)),
        offset=np.zeros(4),
        blocks=np.zeros(4, dtype=int),
        starts=np.array([0, 4000]),
    )
    cur_before_proj, _ = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    comp.reduce([block], block[:, :0], (mean, scale, np.zeros(0), np.ones(0)))
    _, peak_proj = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak_moments < 0.5 * one_copy
    assert peak_std < 1.3 * one_copy
    assert peak_proj - cur_before_proj < 0.7 * one_copy


def test_projection_below_large_table_threshold_uses_single_call(monkeypatch):
    assert tabularizer._LARGE_TABLE_BYTES == 256 * 1024 * 1024
    assert 8 * 900 * 4661 < tabularizer._LARGE_TABLE_BYTES

    rng = np.random.default_rng(9713)
    block = rng.normal(size=(20, 12))
    others = rng.normal(size=(20, 2))
    joined_bytes = 8 * 20 * 14
    moments = (np.zeros(12), np.ones(12), np.zeros(2), np.ones(2))
    comp = tabularizer._Components(
        components=rng.normal(size=(3, 14)),
        offset=rng.normal(size=3),
        blocks=np.zeros(3, dtype=int),
        starts=np.array([0, 14]),
    )
    calls: list[int] = []
    orig_std = tabularizer._standardized

    def _spy(*args, **kwargs):
        calls.append(args[0][0].shape[0])
        return orig_std(*args, **kwargs)

    monkeypatch.setattr(tabularizer, "_standardized", _spy)
    monkeypatch.setattr(tabularizer, "_PROJECT_CHUNK_BYTES", 8 * 14 * 4)
    monkeypatch.setattr(tabularizer, "_PROJECT_MIN_ROWS", 4)

    want = comp.reduce([block], others, moments)
    assert calls == [20]

    calls.clear()
    monkeypatch.setattr(tabularizer, "_LARGE_TABLE_BYTES", joined_bytes + 1)
    below = comp.reduce([block], others, moments)
    assert calls == [20]
    np.testing.assert_array_equal(below, want)

    calls.clear()
    monkeypatch.setattr(tabularizer, "_LARGE_TABLE_BYTES", joined_bytes)
    blocked = comp.reduce([block], others, moments)
    assert calls == [4, 4, 4, 4, 4]
    np.testing.assert_allclose(blocked, want, rtol=1e-13, atol=1e-13)
