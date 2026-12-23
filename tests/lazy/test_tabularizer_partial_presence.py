# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for per-column presence in ``Tabularizer`` reductions (#853)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import lazy
from lazy import _warnings as lazy_warnings
from lazy import time as lazy_time
from lazy.encoders import _base
from lazy.encoders import _reading
from lazy.encoders import tabularizer


class _PartialEncoder(_base.BaseEncoder):
    """Minimal numeric-vector encoder that preserves cell-level ``NaN``."""

    modality = "time"
    gradient_kind = "differentiable"
    element_ndim = 1

    def __init__(
        self,
        n_cols: int = 4,
        *,
        batch_size: int = 64,
        cache: bool = False,
    ) -> None:
        self.n_cols = n_cols
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        return self.n_cols

    def _encode(self, items: list[object]) -> np.ndarray:
        return np.stack([np.asarray(item, dtype=np.float64) for item in items])

    def transform(self, X: object) -> np.ndarray:  # noqa: GS030 - sklearn X.
        items = _base._as_items(X)
        cleaned: list[object] = []
        masks: list[tuple[int, np.ndarray]] = []
        for idx, item in enumerate(items):
            if _base._is_missing(item):
                cleaned.append(None)
                continue
            arr = np.asarray(item, dtype=np.float64)
            mask = np.isnan(arr)
            if bool(mask.any()):
                masks.append((idx, mask))
                cleaned.append(np.where(mask, 0.0, arr))
            else:
                cleaned.append(arr)
        rows = super().transform(cleaned)
        for idx, mask in masks:
            rows[idx, mask] = np.nan
        return rows


def _make_multichannel_frame(
    seed: int = 853, n_rows: int = 30
) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    items: list[object] = []
    for i in range(n_rows):
        arr = rng.normal(size=(20, 2))
        if i < 10:
            arr[:, 1] = np.nan
        items.append(arr)
    items[-1] = None
    frame = pd.DataFrame({"lc": items, "x": rng.normal(size=n_rows)})
    y = rng.normal(size=n_rows)
    return frame, y


@pytest.mark.parametrize(
    "enc_cls",
    [
        lazy_time.Statistics,
        lambda: lazy_time.PowerSpectrum(n_octaves=4),
        lambda: lazy_time.CrossChannel(n_octaves=4),
    ],
)
def test_multichannel_partly_unobserved_rows_keep_defined_columns(enc_cls):
    frame, y = _make_multichannel_frame()
    enc = enc_cls()
    tab = lazy.Tabularizer({"lc": enc}, n_columns=4, remainder="drop")
    with pytest.warns(lazy_warnings.LazyWarning, match="unobserved channel"):
        tab.fit(frame, y)
    with pytest.warns(lazy_warnings.LazyWarning, match="unobserved channel"):
        out = tab.transform(frame)
    # Partly missing rows (0..9) stay finite; completely missing row stays NaN.
    assert np.isfinite(out.iloc[:10].to_numpy(float)).all()
    assert np.isfinite(out.iloc[10:-1].to_numpy(float)).all()
    assert out.iloc[-1].isna().all()


def test_grouped_tuple_and_alternating_unobserved_channels_fit():
    rng = np.random.default_rng(854)
    n_rows = 30
    g_col = [
        rng.normal(size=20) if i < n_rows - 1 else None for i in range(n_rows)
    ]
    r_col = [
        None if (i < 10 or i == n_rows - 1) else rng.normal(size=20)
        for i in range(n_rows)
    ]
    gframe = pd.DataFrame({"g": g_col, "r": r_col})
    tab = lazy.Tabularizer(
        {("g", "r"): "time_statistics"}, n_columns=4, remainder="drop"
    )
    with pytest.warns(lazy_warnings.LazyWarning, match="unobserved channel"):
        out = tab.fit_transform(gframe)
    assert np.isfinite(out.iloc[:10].to_numpy(float)).all()
    assert out.iloc[-1].isna().all()

    # Only 1 complete row (29 rows miss an alternating channel) now fits.
    alt_items: list[np.ndarray] = []
    for i in range(n_rows):
        arr = rng.normal(size=(20, 2))
        if i > 0:
            arr[:, i % 2] = np.nan
        alt_items.append(arr)
    alt_frame = pd.DataFrame({"lc": alt_items})
    alt_tab = lazy.Tabularizer(
        {"lc": lazy_time.Statistics()}, n_columns=4, remainder="drop"
    )
    with pytest.warns(lazy_warnings.LazyWarning, match="unobserved channel"):
        alt_out = alt_tab.fit_transform(alt_frame)
    assert np.isfinite(alt_out.to_numpy(float)).all()


@pytest.mark.parametrize("method", ["pca", "random", "qr", "leverage", "pls"])
def test_partly_missing_item_blocks_reduce_to_finite_projections_or_raw_nans(
    method,
):
    rng = np.random.default_rng(855)
    n_rows = 40
    mat = rng.normal(size=(n_rows, 5))
    y = 2.0 * mat[:, 0] - 1.5 * mat[:, 1] + 0.1 * rng.normal(size=n_rows)
    # Remove cells across every column so qr/leverage select partial columns.
    for col in range(5):
        mat[col, col] = np.nan
    mat[:12, 4] = np.nan
    mat[12:18, 3] = np.nan
    mat[-1, :] = np.nan
    frame = pd.DataFrame({"emb": list(mat)})
    src = lazy.Source(_PartialEncoder(n_cols=5), method=method)
    tab = lazy.Tabularizer({"emb": src}, n_columns=2, remainder="drop")
    tab.fit(frame, y)
    out = tab.transform(frame)
    # Independent moment oracle via numpy nanmean/nanstd (ddof=0).
    obs_fit = ~np.isnan(mat[:-1])
    mean_oracle = np.nanmean(mat[:-1], axis=0)
    scale_oracle = np.nanstd(mat[:-1], axis=0, ddof=0)
    np.testing.assert_allclose(tab.mean_, mean_oracle, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(tab.scale_, scale_oracle, rtol=1e-12, atol=1e-12)

    assert out.iloc[-1].isna().all()
    if method in ("qr", "leverage"):
        selected = [int(c.rsplit("_", 1)[1]) for c in out.columns]
        expected = mat[:, selected]
        assert np.isnan(expected[:-1]).any()
        np.testing.assert_allclose(
            out.to_numpy(float),
            expected,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        return

    assert np.isfinite(out.iloc[:-1].to_numpy(float)).all()
    scaled_fit = np.where(
        obs_fit,
        (np.where(obs_fit, mat[:-1], 0.0) - mean_oracle) / scale_oracle,
        0.0,
    )
    if method == "pca":
        centred = scaled_fit - scaled_fit.mean(axis=0)
        u_mat, s_vals, _ = np.linalg.svd(centred, full_matrices=False)
        oracle = u_mat[:, :2] * s_vals[:2]
        got = out.iloc[:-1].to_numpy(float)
        signs = np.where((got * oracle).sum(axis=0) < 0, -1.0, 1.0)
        np.testing.assert_allclose(got, oracle * signs, rtol=1e-12, atol=1e-12)
    elif method == "random":
        expected = scaled_fit @ tab.components_.T - tab.offset_
        np.testing.assert_allclose(
            out.iloc[:-1].to_numpy(float), expected, rtol=1e-12, atol=1e-12
        )


def test_corr_regression_and_classification_fit_on_observed_rows_only():
    rng = np.random.default_rng(856)
    n_rows = 40
    mat = rng.normal(size=(n_rows, 4))
    y_reg = np.linspace(-2.0, 2.0, n_rows)
    # Col 0: exact monotone with y on its 12 observed rows (missing elsewhere).
    mat[:, 0] = np.nan
    mat[:12, 0] = y_reg[:12] * 3.0
    # Col 1: strong correlation on all 40 rows.
    mat[:, 1] = y_reg + rng.normal(scale=0.5, size=n_rows)
    # Col 2: pure noise on all 40 rows.
    # Col 3: only 2 observed rows -> inf p-value.
    mat[:, 3] = np.nan
    mat[:2, 3] = [1.0, 2.0]

    obs = ~np.isnan(mat)
    log_p = tabularizer._association(
        np.where(obs, mat, 0.0),
        np.arange(4),
        set(),
        y_reg,
        4,
        np.array([True, True, True, True]),
        observed=obs,
    )
    # Compare col 0 directly with scipy Spearman on its 12 observed rows.
    rho0 = stats.spearmanr(mat[:12, 0], y_reg[:12]).statistic
    expected0 = tabularizer._log_t_tail(rho0**2, 10)
    np.testing.assert_allclose(log_p[0], expected0, rtol=0, atol=1e-12)
    assert np.isinf(log_p[3])
    # Through Tabularizer corr selection, cols 0 and 1 are kept.
    frame = pd.DataFrame({"emb": list(mat)})
    tab = lazy.Tabularizer(
        {"emb": lazy.Source(_PartialEncoder(n_cols=4), method="corr")},
        n_columns=2,
        remainder="drop",
    ).fit(frame, y_reg)
    out = tab.transform(frame)
    # Selected col 0 keeps its NaNs on rows 12..39, finite on rows 0..11.
    col0 = [c for c in out.columns if c.endswith("_0")]
    assert col0
    assert np.isfinite(out.iloc[:12][col0].to_numpy(float)).all()
    assert out.iloc[12:][col0].isna().all(axis=None)

    # Classification Kruskal-Wallis uses per-column observed rows & classes.
    y_cls = (np.arange(n_rows) % 2).astype(np.intp)
    mat_c = rng.normal(size=(n_rows, 3))
    mat_c[:, 0] = np.nan
    mat_c[:16, 0] = y_cls[:16] * 5.0 + rng.normal(scale=0.1, size=16)
    # Col 2 observed only inside class 0 -> < 2 classes -> inf.
    mat_c[:, 2] = np.nan
    mat_c[[0, 2, 4, 6], 2] = [1.0, 2.0, 3.0, 4.0]
    obs_c = ~np.isnan(mat_c)
    log_pc = tabularizer._association(
        np.where(obs_c, mat_c, 0.0),
        np.arange(3),
        set(),
        y_cls,
        3,
        np.array([True, True, True]),
        observed=obs_c,
    )
    kw = stats.kruskal(
        mat_c[:16, 0][y_cls[:16] == 0], mat_c[:16, 0][y_cls[:16] == 1]
    )
    np.testing.assert_allclose(log_pc[0], np.log(kw.pvalue), rtol=0, atol=1e-10)
    assert np.isinf(log_pc[2])


def test_pls_fold_local_scaling_matches_manual_zero_imputed_nipals():
    rng = np.random.default_rng(857)
    n_rows = 25
    raw = rng.normal(size=(n_rows, 4))
    y = rng.normal(size=n_rows)
    raw[:6, 0] = np.nan
    raw[6:10, 1] = np.nan
    obs = ~np.isnan(raw)
    eps = float(np.finfo(np.float64).eps)
    held = np.array([0, 1, 2, 6, 7], dtype=np.intp)
    others = np.ones(n_rows, dtype=bool)
    others[held] = False
    train = np.flatnonzero(others)

    fold = tabularizer._Fold.of(
        np.where(obs, raw, 0.0), y, train, held, eps, observed=obs
    )
    # Fold moments use only training-fold observed values (no leakage).
    train_raw = np.where(obs[others], raw[others], np.nan)
    mean = np.nanmean(train_raw, axis=0)
    scale = np.nanstd(train_raw, axis=0, ddof=0)
    expected_held = np.where(
        obs[held], (np.where(obs[held], raw[held], 0.0) - mean) / scale, 0.0
    )
    np.testing.assert_allclose(fold.held, expected_held, rtol=0, atol=1e-13)
    # Perturbing held-out rows leaves the fold's first NIPALS step unchanged.
    raw_pert = raw.copy()
    raw_pert[held] += 100.0
    fold_pert = tabularizer._Fold.of(
        np.where(obs, raw_pert, 0.0), y, train, held, eps, observed=obs
    )
    step_a = next(fold.steps)
    step_b = next(fold_pert.steps)
    for arr_a, arr_b in zip(step_a, step_b, strict=True):
        np.testing.assert_array_equal(arr_a, arr_b)


def test_standardized_forward_parity_and_zero_nan_gradient_leakage():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(858)
    block_np = rng.normal(size=(6, 4))
    block_np[0, 1] = np.nan
    block_np[1, 0] = np.nan
    block_np[1, 3] = np.nan
    block_np[2, :] = np.nan  # completely missing row
    others_np = rng.normal(size=(6, 1))
    mean, scale, _ = tabularizer._finite_moments(block_np, 1e-15)
    t_mean, t_scale, _ = tabularizer._finite_moments(others_np, 1e-15)

    j_np, a_np = tabularizer._standardized(
        [block_np], others_np, mean, scale, t_mean, t_scale
    )
    assert a_np[:, 0].tolist() == [False, False, True, False, False, False]
    assert j_np[0, 1] == 0.0 and j_np[1, 0] == 0.0 and j_np[1, 3] == 0.0
    assert (j_np[2, :4] == 0.0).all()

    block_t = torch.tensor(block_np, dtype=torch.float64, requires_grad=True)
    others_t = torch.tensor(others_np, dtype=torch.float64)
    j_t, a_t = tabularizer._standardized(
        [block_t], others_t, mean, scale, t_mean, t_scale
    )
    np.testing.assert_array_equal(a_t.numpy(), a_np)
    np.testing.assert_allclose(j_t.detach().numpy(), j_np, rtol=0, atol=1e-14)
    # Sum finite entries and verify zero gradient on NaN entries.
    j_t.sum().backward()
    grad = block_t.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert grad[0, 1] == 0.0
    assert grad[1, 0] == 0.0 and grad[1, 3] == 0.0
    assert (grad[2] == 0.0).all()
    np.testing.assert_allclose(grad[0, 0].item(), 1.0 / scale[0], rtol=1e-12)


def test_reading_packed_and_embedding_keep_partly_missing_rows():
    rng = np.random.default_rng(859)
    n_rows = 12
    mat = rng.normal(size=(n_rows, 4))
    mat[0, 2] = np.nan
    mat[1, :] = np.nan
    frame = pd.DataFrame(
        {f"lc__f{j}": mat[:, j] for j in range(4)}
        | {"z": rng.normal(size=n_rows)}
    )
    embedded = {"lc": [f"lc__f{j}" for j in range(4)]}
    packed, _, _ = _reading._packed(embedded, frame)
    assert packed["lc"].iloc[0] is not None
    assert packed["lc"].iloc[1] is None

    emb = _reading._Embedding(names=("f0", "f1", "f2", "f3")).fit(packed["lc"])
    out = emb.transform(packed["lc"])
    assert np.isfinite(out[0, [0, 1, 3]]).all()
    assert np.isnan(out[0, 2])
    assert np.isnan(out[1]).all()

    # End-to-end Reading stage refit keeps row 0 finite and row 1 NaN.
    y = rng.normal(size=n_rows)
    stage_tab = lazy.Tabularizer(
        {"lc": lazy_time.Statistics()}, n_columns=2, remainder="drop"
    )
    reader = _reading.reading(stage_tab, embedded, input_columns=frame.columns)
    stage_out = reader.fit_transform(frame, y)
    lc_cols = [c for c in stage_out.columns if c.startswith("lc__")]
    assert lc_cols
    assert np.isfinite(stage_out.iloc[0][lc_cols].to_numpy(float)).all()
    assert stage_out.iloc[1][lc_cols].isna().all()


def test_components_forward_matches_transform_with_zero_nan_gradients():
    torch = pytest.importorskip("torch")
    from lazy.encoders import _adaptive  # noqa: PLC0415

    rng = np.random.default_rng(860)
    n_rows = 24
    mat = rng.normal(size=(n_rows, 5))
    mat[0, 2] = np.nan
    mat[1, 0] = np.nan
    mat[1, 4] = np.nan
    mat[2, :] = np.nan
    frame = pd.DataFrame({"emb": list(mat)})
    tab = lazy.Tabularizer(
        {"emb": _PartialEncoder(n_cols=5)}, n_columns=2, remainder="drop"
    ).fit(frame)
    expected = tab.transform(frame).to_numpy(float)
    assert np.isfinite(expected[[0, 1]]).all()
    assert np.isnan(expected[2]).all()

    block_t = torch.tensor(mat, dtype=torch.float64, requires_grad=True)
    others_t = torch.empty((n_rows, 0), dtype=torch.float64)
    got_t = tab._reduced([block_t], others_t)
    np.testing.assert_allclose(
        got_t.detach().numpy(), expected, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    # Check finite-difference Jacobian on partly missing row 0, col 1.
    h = 1e-6
    grad = torch.autograd.grad(got_t[0, 0], block_t, retain_graph=True)[0]
    assert torch.isfinite(grad).all()
    assert grad[0, 2] == 0.0
    assert (grad[2] == 0.0).all()
    for j in (0, 1, 3, 4):
        mp = mat.copy()
        mm = mat.copy()
        mp[0, j] += h
        mm[0, j] -= h
        fd = (
            tab._reduced([mp], np.empty((n_rows, 0)))[0, 0]
            - tab._reduced([mm], np.empty((n_rows, 0)))[0, 0]
        ) / (2.0 * h)
        np.testing.assert_allclose(grad[0, j].item(), fd, rtol=1e-5, atol=1e-6)

    # _adaptive.initial and _adaptive.forward stay finite on partly missing row.
    joined, absent = tabularizer._standardized(
        [mat], np.empty((n_rows, 0)), *tab._moments()
    )
    assert absent[0, 0] is np.bool_(False)
    assert absent[2, 0] is np.bool_(True)
    net = _adaptive.initial(
        "separate", joined, absent, [0, 5], (2,), 4, np.random.default_rng(1)
    )
    out_net = _adaptive.forward(net, "separate", joined, absent, [0, 5], (2,))
    assert np.isfinite(out_net[[0, 1]]).all()


@pytest.mark.parametrize("method", ["pca", "pls", "corr"])
def test_all_nan_column_inside_partial_block_has_zero_loading_and_inf_corr(
    method,
):
    rng = np.random.default_rng(861)
    n_rows = 30
    mat = rng.normal(size=(n_rows, 5))
    y = 2.0 * mat[:, 0] - mat[:, 1] + 0.1 * rng.normal(size=n_rows)
    mat[:10, 3] = np.nan
    mat[:, 4] = np.nan
    mat[-1, :] = np.nan
    frame = pd.DataFrame({"emb": list(mat)})
    src = lazy.Source(_PartialEncoder(n_cols=5), method=method)
    tab = lazy.Tabularizer({"emb": src}, n_columns=2, remainder="drop")
    tab.fit(frame, y)
    assert tab.mean_[4] == 0.0
    assert tab.scale_[4] == 1.0
    if method in ("pca", "pls"):
        assert np.all(tab.components_[:, 4] == 0.0)
        out = tab.transform(frame)
        assert np.isfinite(out.iloc[:-1].to_numpy(float)).all()
        assert out.iloc[-1].isna().all()
    else:
        obs = ~np.isnan(mat[:-1])
        eps = float(np.finfo(np.float64).eps)
        _, _, varies = tabularizer._finite_moments(mat[:-1], eps)
        assert not bool(varies[4])
        log_p = tabularizer._association(
            np.where(obs, mat[:-1], 0.0),
            np.arange(5),
            set(),
            y[:-1],
            5,
            varies,
            observed=obs,
        )
        assert np.isinf(log_p[4])
        out = tab.transform(frame)
        assert not any(c.endswith("_4") for c in out.columns)
        assert out.iloc[-1].isna().all()


def test_reduction_requires_at_least_two_rows_with_any_defined_cell():
    one_defined = pd.DataFrame(
        {
            "emb": [
                np.array([1.0, np.nan, 3.0, np.nan]),
                np.full(4, np.nan),
                np.full(4, np.nan),
                np.full(4, np.nan),
                np.full(4, np.nan),
            ]
        }
    )
    tab_one = lazy.Tabularizer(
        {"emb": _PartialEncoder(n_cols=4)}, n_columns=2, remainder="drop"
    )
    with pytest.raises(
        ValueError,
        match=(
            "has 1 rows with an item that is not missing; it needs at least 2"
        ),
    ):
        tab_one.fit(one_defined)

    two_defined = pd.DataFrame(
        {
            "emb": [
                np.array([1.0, np.nan, 3.0, 4.0]),
                np.array([2.0, 5.0, np.nan, 6.0]),
                np.full(4, np.nan),
                np.full(4, np.nan),
                np.full(4, np.nan),
            ]
        }
    )
    tab_two = lazy.Tabularizer(
        {"emb": _PartialEncoder(n_cols=4)}, n_columns=2, remainder="drop"
    )
    out = tab_two.fit_transform(two_defined)
    assert np.isfinite(out.iloc[:2].to_numpy(float)).all()
    assert out.iloc[2:].isna().all(axis=None)
