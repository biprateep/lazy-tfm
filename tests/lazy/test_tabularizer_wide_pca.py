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
        arr = np.stack(list(items))
        return arr if arr.dtype == np.float64 else arr.astype(np.float64)

    def fit(self, items, y=None):
        del items, y
        self._n_features_out = self.width
        return self

    def transform(self, items):
        arr = np.stack(list(items))
        return arr if arr.dtype == np.float64 else arr.astype(np.float64)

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


def _planted_wide_matrix(
    seed: int, n_rows: int, n_cols: int, spectrum: np.ndarray
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u, _ = np.linalg.qr(rng.normal(size=(n_rows, len(spectrum))))
    v, _ = np.linalg.qr(rng.normal(size=(n_cols, len(spectrum))))
    u = u - u.mean(axis=0, keepdims=True)
    return (u * spectrum) @ v.T


def test_gram_pca_matches_full_svd_on_wide_well_conditioned_matrix(monkeypatch):
    monkeypatch.setattr(tabularizer, "_GRAM_TILE_BYTES", 8 * 32 * 50)
    spectrum = np.geomspace(10.0, 0.5, 10)
    rows = _planted_wide_matrix(9706, 32, 256, spectrum)
    eps = float(np.finfo(np.float32).eps)

    want_mean, want_vt, want_var = tabularizer._principal_components_svd(
        rows, 8, eps
    )
    got = tabularizer._principal_components_gram(rows, 8, eps)
    assert got is not None
    got_mean, got_vt, got_var = got

    np.testing.assert_array_equal(got_mean, want_mean)
    np.testing.assert_allclose(got_var, want_var, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(got_vt, want_vt, rtol=1e-10, atol=1e-10)
    gram_vt = got_vt @ got_vt.T
    np.testing.assert_allclose(gram_vt, np.eye(8), rtol=1e-11, atol=1e-11)


def test_gram_pca_falls_back_on_ill_conditioned_float64():
    eps = float(np.finfo(np.float64).eps)
    good = _planted_wide_matrix(9707, 32, 256, np.geomspace(1.0, 1e-2, 8))
    assert tabularizer._principal_components_gram(good, 8, eps) is not None

    bad = _planted_wide_matrix(9708, 32, 256, np.array([1.0, 0.5, 0.2, 1e-9]))
    assert tabularizer._principal_components_gram(bad, 4, eps) is None

    want_mean, want_vt, want_var = tabularizer._principal_components_svd(
        bad, 4, eps
    )
    got_mean, got_vt, got_var = tabularizer._principal_components(bad, 4, eps)
    np.testing.assert_array_equal(got_mean, want_mean)
    np.testing.assert_array_equal(got_vt, want_vt)
    np.testing.assert_array_equal(got_var, want_var)


def test_gram_pca_rank_boundary_falls_back_for_float64_near_noise_floor():
    eps = float(np.finfo(np.float64).eps)
    # 4th singular value (1e-8) is above p * eps_64 (~5.7e-14) but below
    # 100 * sqrt(p * u) (~1.7e-5), so Gram must decline and defer to SVD.
    rows = _planted_wide_matrix(9709, 32, 256, np.array([1.0, 0.5, 0.1, 1e-8]))
    assert tabularizer._principal_components_gram(rows, 8, eps) is None
    want = tabularizer._principal_components_svd(rows, 8, eps)
    got = tabularizer._principal_components(rows, 8, eps)
    assert got[1].shape == want[1].shape


def test_gram_pca_handles_constant_source_and_eigh_failure_fallback(
    monkeypatch,
):
    eps = float(np.finfo(np.float32).eps)
    zeros = np.zeros((16, 128), dtype=np.float64)
    got_zero = tabularizer._principal_components_gram(zeros, 4, eps)
    assert got_zero is not None
    _, vt_zero, var_zero = got_zero
    assert vt_zero.shape == (1, 128)
    np.testing.assert_allclose(np.linalg.norm(vt_zero, axis=1), [1.0])
    np.testing.assert_array_equal(var_zero, [0.0])

    rows = _planted_wide_matrix(9710, 32, 256, np.geomspace(10.0, 1.0, 6))

    def _eigh_fails(*args, **kwargs):
        del args, kwargs
        raise np.linalg.LinAlgError("eigh did not converge")

    monkeypatch.setattr(tabularizer.linalg, "eigh", _eigh_fails)
    assert tabularizer._principal_components_gram(rows, 5, eps) is None
    monkeypatch.setattr(tabularizer, "_LARGE_TABLE_BYTES", 0)
    want = tabularizer._principal_components_svd(rows, 5, eps)
    got = tabularizer._principal_components(rows, 5, eps)
    np.testing.assert_array_equal(got[1], want[1])


def test_gram_pca_switch_threshold_requires_aspect_and_256_mib_floor(
    monkeypatch,
):
    calls: list[str] = []
    orig_gram = tabularizer._principal_components_gram
    orig_svd = tabularizer._principal_components_svd

    def _spy_gram(*args, **kwargs):
        calls.append("gram")
        return orig_gram(*args, **kwargs)

    def _spy_svd(*args, **kwargs):
        calls.append("svd")
        return orig_svd(*args, **kwargs)

    monkeypatch.setattr(tabularizer, "_principal_components_gram", _spy_gram)
    monkeypatch.setattr(tabularizer, "_principal_components_svd", _spy_svd)

    eps = float(np.finfo(np.float32).eps)
    # Ordinary and < 256 MiB shapes stay on SVD under default thresholds.
    rng = np.random.default_rng(9711)
    for shape in ((16, 8), (32, 127), (32, 128)):
        calls.clear()
        tabularizer._principal_components(rng.normal(size=shape), 4, eps)
        assert calls == ["svd"]

    # Verify default byte floor is strictly 256 MiB (so 512 x 60,000 stays SVD).
    assert tabularizer._LARGE_TABLE_BYTES == 256 * 1024 * 1024
    assert 8 * 512 * 60_000 < tabularizer._LARGE_TABLE_BYTES
    assert 8 * 512 * 614_600 >= tabularizer._LARGE_TABLE_BYTES

    # Lower only the byte floor to verify the p >= 4 * n boundary directly.
    monkeypatch.setattr(tabularizer, "_LARGE_TABLE_BYTES", 0)
    calls.clear()
    tabularizer._principal_components(rng.normal(size=(32, 127)), 4, eps)
    assert calls == ["svd"]
    calls.clear()
    tabularizer._principal_components(rng.normal(size=(32, 128)), 4, eps)
    assert calls == ["gram"]


def test_gram_pca_end_to_end_fit_caps_peak_allocation(monkeypatch):
    rng = np.random.default_rng(9712)
    block = rng.normal(size=(64, 4000))
    one_copy = block.nbytes
    frame = _table_from_block(block)
    monkeypatch.setattr(tabularizer, "_MOMENT_CHUNK_BYTES", 128 * 1024)
    monkeypatch.setattr(tabularizer, "_PROJECT_CHUNK_BYTES", 128 * 1024)
    monkeypatch.setattr(tabularizer, "_PROJECT_MIN_ROWS", 4)
    monkeypatch.setattr(tabularizer, "_VAR_CHUNK_BYTES", 128 * 1024)
    monkeypatch.setattr(tabularizer, "_LARGE_TABLE_BYTES", 0)
    monkeypatch.setattr(tabularizer, "_GRAM_TILE_BYTES", 128 * 1024)

    tab = tabularizer.Tabularizer(
        {"emb": _ArrayEncoder(block.shape[1])},
        n_columns=4,
        statistics=False,
        noise_floor=True,
        remainder="drop",
    )
    peaks: dict[str, int] = {}
    orig_fit_reduction = tabularizer.Tabularizer._fit_reduction
    orig_reduced = tabularizer.Tabularizer._reduced

    def _wrap_fit_reduction(self, *args, **kwargs):
        c0, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        result = orig_fit_reduction(self, *args, **kwargs)
        _, peak = tracemalloc.get_traced_memory()
        peaks["fit_reduction"] = peak - c0
        return result

    def _wrap_reduced(self, *args, **kwargs):
        c0, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        result = orig_reduced(self, *args, **kwargs)
        _, peak = tracemalloc.get_traced_memory()
        peaks["reduced"] = peak - c0
        return result

    monkeypatch.setattr(
        tabularizer.Tabularizer, "_fit_reduction", _wrap_fit_reduction
    )
    monkeypatch.setattr(tabularizer.Tabularizer, "_reduced", _wrap_reduced)

    # Measure stage peaks relative to the already-materialized embedding block.
    tracemalloc.start()
    try:
        tab.fit_transform(frame)
    finally:
        tracemalloc.stop()

    assert set(peaks) == {"fit_reduction", "reduced"}
    assert peaks["fit_reduction"] < 1.6 * one_copy
    assert peaks["reduced"] < 0.5 * one_copy
    assert tab.components_ is not None
    assert 1 <= tab.components_.shape[0] <= 4
    assert tab.components_.shape[1] == 4000
