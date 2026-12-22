# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for irregular long-DataFrame support in ``lazy.time.Statistics``."""

from __future__ import annotations

import math
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import exceptions

import lazy
from lazy import _warnings as lazy_warnings
from lazy import time as lazy_time


def _irr_frame(
    rows: list[tuple[float, object, float]],
) -> pd.DataFrame:
    """Builds a numeric irregular long-format DataFrame."""
    return pd.DataFrame(rows, columns=["time", "channel", "value"])


def _naive_structure_function(
    times: np.ndarray,
    values: np.ndarray,
    lag_edges: np.ndarray,
) -> np.ndarray:
    """Brute-force ``O(n^2)`` oracle for the normalized structure function."""
    n = times.size
    std = float(values.std())
    is_const = bool(values.min() == values.max())
    edges = np.array([0.0, *lag_edges.tolist(), np.inf], dtype=np.float64)
    n_bins = edges.size - 1
    sums = np.zeros(n_bins, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)
    for i in range(n):
        for j in range(i + 1, n):
            dt = times[j] - times[i]
            if dt <= 0.0:
                continue
            for b in range(n_bins):
                if edges[b] < dt <= edges[b + 1]:
                    diff = values[j] - values[i]
                    sums[b] += diff * diff
                    counts[b] += 1
                    break
    out = np.full(n_bins, np.nan, dtype=np.float64)
    for b in range(n_bins):
        if counts[b] == 0:
            continue
        out[b] = 0.0 if is_const else sums[b] / (2.0 * std * std * counts[b])
    return out


def _sample_irregular_items() -> list[pd.DataFrame]:
    """Two-channel irregular frames with uneven gaps and duplicates."""
    item0 = _irr_frame(
        [
            (0.0, "g", 1.0),
            (0.5, "g", 3.0),
            (2.0, "g", 2.0),
            (5.0, "g", 6.0),
            (1.0, "r", 10.0),
            (2.0, "r", 14.0),
            (4.0, "r", 12.0),
            (7.0, "r", 18.0),
        ]
    )
    item1 = _irr_frame(
        [
            (10.0, "g", -1.0),
            (10.0, "g", 3.0),
            (11.5, "g", 2.5),
            (14.0, "g", 5.0),
            (10.5, "r", 4.0),
            (12.5, "r", 7.0),
            (15.5, "r", 6.0),
            (18.0, "r", 11.0),
        ]
    )
    return [item0, item1]


def test_irregular_statistics_matches_closed_form_and_naive_sf_oracle():
    items = _sample_irregular_items()
    enc = lazy_time.Statistics(n_lags=4, lag_range=(0.75, 3.0)).fit(items)
    assert enc.channels_ == ("g", "r")
    assert enc.n_channels_ == 2
    assert enc.time_unit_ == "numeric"
    np.testing.assert_allclose(
        enc.lag_edges_, np.geomspace(0.75, 3.0, 3), rtol=0, atol=1e-14
    )
    per_ch_names = (
        *lazy_time.STATISTICS[:10],
        *(f"structure_function{b}" for b in range(4)),
        "roughness",
        "length",
    )
    expected_names = []
    for c in range(2):
        for name in per_ch_names:
            expected_names.append(f"time_statistics_channel{c}_{name}")
    expected_names.append("time_statistics_span")
    assert list(enc.get_feature_names_out()) == expected_names
    out = enc.transform(items)
    assert out.shape == (2, 16 * 2 + 1)

    # Check item0 channel 'g' against explicit hand/naive calculations.
    t_g = np.array([0.0, 0.5, 2.0, 5.0])
    x_g = np.array([1.0, 3.0, 2.0, 6.0])
    dt = t_g - t_g.mean()
    expected_slope = float((dt @ (x_g - x_g.mean())) / (dt @ dt))
    expected_rough = float(np.mean(np.abs(np.diff(x_g)) / np.diff(t_g)))
    expected_sf = _naive_structure_function(t_g, x_g, enc.lag_edges_)
    np.testing.assert_allclose(out[0, 9], expected_slope, rtol=1e-13, atol=0)
    np.testing.assert_allclose(out[0, 10:14], expected_sf, rtol=1e-13, atol=0)
    np.testing.assert_allclose(out[0, 14], expected_rough, rtol=1e-13, atol=0)
    assert out[0, 15] == 4.0
    assert out[0, -1] == pytest.approx(7.0)
    assert out[1, -1] == pytest.approx(8.0)


def test_irregular_statistics_collapses_duplicates_order_invariantly():
    base = _irr_frame(
        [
            (0.0, "a", 1.0),
            (0.0, "a", 3.0),
            (2.0, "a", 6.0),
            (4.0, "a", 2.0),
        ]
    )
    shuffled = base.iloc[[3, 1, 2, 0]].reset_index(drop=True)
    enc = lazy_time.Statistics(n_lags=3, lag_range=(1.0, 3.0)).fit([base])
    r0 = enc.transform([base])[0]
    r1 = enc.transform([shuffled])[0]
    np.testing.assert_allclose(r0, r1, rtol=0, atol=1e-14, equal_nan=True)
    # Collapsed: (0.0, 2.0), (2.0, 6.0), (4.0, 2.0) -> |diff|/dt = [2, 2].
    assert r0[13] == pytest.approx(2.0)
    assert r0[14] == 4.0
    # Slope uses all 4 raw observations.
    t = np.array([0.0, 0.0, 2.0, 4.0])
    x = np.array([1.0, 3.0, 6.0, 2.0])
    dt = t - t.mean()
    expected_slope = float((dt @ (x - x.mean())) / (dt @ dt))
    assert r0[9] == pytest.approx(expected_slope)


def test_irregular_statistics_handles_large_time_and_value_offsets():
    t_base = np.array([0.0, 0.4, 1.1, 2.3, 4.0])
    x_base = np.array([1.2, -0.4, 2.5, 0.8, 3.1])
    raw = _irr_frame([(t, "a", x) for t, x in zip(t_base, x_base, strict=True)])
    shifted = _irr_frame(
        [(1e9 + t, "a", 1e9 + x) for t, x in zip(t_base, x_base, strict=True)]
    )
    enc = lazy_time.Statistics(n_lags=4, lag_range=(0.5, 2.5)).fit([raw])
    out_raw = enc.transform([raw])[0]
    out_shifted = enc.transform([shifted])[0]
    # Location columns shift by 1e9; scale/shape/slope/SF/roughness match.
    np.testing.assert_allclose(out_shifted[0], out_raw[0] + 1e9, rtol=1e-12)
    np.testing.assert_allclose(out_shifted[1], out_raw[1], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        out_shifted[9:], out_raw[9:], rtol=1e-6, atol=1e-6, equal_nan=True
    )
    expected_sf = _naive_structure_function(t_base, x_base, enc.lag_edges_)
    np.testing.assert_allclose(
        out_raw[10:14], expected_sf, rtol=1e-13, atol=0, equal_nan=True
    )


def test_irregular_statistics_matches_regular_on_unit_spaced_grid():
    rng = np.random.default_rng(851)
    y = rng.normal(size=12)
    reg_enc = lazy_time.Statistics().fit([y])
    reg = reg_enc.transform([y])[0]
    irr = _irr_frame([(float(i), "a", float(v)) for i, v in enumerate(y)])
    irr_enc = lazy_time.Statistics(n_lags=4, lag_range=(0.5, 5.0)).fit([irr])
    out = irr_enc.transform([irr])[0]
    # Columns 0..9 (mean..slope) and length match regular identically.
    np.testing.assert_allclose(out[:10], reg[:10], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(out[14], reg[11], rtol=1e-13, atol=1e-13)
    assert out[15] == reg[12]
    assert out[16] == pytest.approx(11.0)


def test_undefined_features_return_nan_while_constant_defined_returns_zero():
    # Constant series with populated lag bins (1, 2) and empty bins (0, 3).
    const_item = _irr_frame([(0.0, "a", 5.0), (1.0, "a", 5.0), (2.0, "a", 5.0)])
    # Single timestamp observation (duplicate values at t=0).
    single_t = _irr_frame([(0.0, "a", 2.0), (0.0, "a", 4.0)])
    # Single observation.
    single_pt = _irr_frame([(3.0, "a", 7.0)])
    enc = lazy_time.Statistics(n_lags=4, lag_range=(0.5, 1.5)).fit([const_item])
    out = enc.transform([const_item, single_t, single_pt, None])

    # Constant: std/skew/kurt/slope/roughness == 0; empty SF NaN; filled SF 0.
    assert out[0, 0] == 5.0
    assert out[0, 1] == 0.0
    assert out[0, 7] == 0.0
    assert out[0, 8] == 0.0
    assert out[0, 9] == 0.0
    assert np.isnan(out[0, 10])  # (0, 0.5] empty
    # Edges are [0.5, sqrt(0.75) ~ 0.866, 1.5], so lag 1 is bin 2, lag 2 is 3.
    assert np.isnan(out[0, 11])
    assert out[0, 12] == 0.0
    assert out[0, 13] == 0.0
    assert out[0, 14] == 0.0
    assert out[0, 15] == 3.0
    assert out[0, 16] == 2.0

    # Duplicate timestamps only (r < 2): slope, roughness, and all SF are NaN.
    assert out[1, 0] == 3.0
    assert out[1, 1] == 1.0
    assert np.isnan(out[1, 9])
    assert np.isnan(out[1, 10:14]).all()
    assert np.isnan(out[1, 14])
    assert out[1, 15] == 2.0
    assert out[1, 16] == 0.0

    # Single point: slope, roughness, and all SF are NaN; length=1, span=0.
    assert out[2, 0] == 7.0
    assert out[2, 1] == 0.0
    assert np.isnan(out[2, 9:15]).all()
    assert out[2, 15] == 1.0
    assert out[2, 16] == 0.0

    # Missing item: entire row NaN.
    assert np.isnan(out[3]).all()


def test_unobserved_channel_warns_once_and_keeps_item_span():
    items = _sample_irregular_items()
    only_g = _irr_frame([(0.0, "g", 1.0), (2.0, "g", 5.0), (4.0, "g", 3.0)])
    only_r = _irr_frame([(1.0, "r", 2.0), (5.0, "r", 6.0)])
    enc = lazy_time.Statistics(n_lags=2, lag_range=(1.0, 3.0)).fit(items)
    with pytest.warns(lazy_warnings.LazyWarning, match="unobserved channel"):
        out = enc.transform([only_g, only_r])
    per_ch = 14
    assert np.isnan(out[0, per_ch : 2 * per_ch]).all()
    assert np.isfinite(out[0, 0]) and out[0, -1] == pytest.approx(4.0)
    assert np.isnan(out[1, :per_ch]).all()
    assert np.isfinite(out[1, per_ch]) and out[1, -1] == pytest.approx(4.0)


@pytest.mark.parametrize("n_lags", [1, 2, 3, 4])
def test_irregular_statistics_supports_various_n_lags_and_fallback(n_lags):
    items = _sample_irregular_items()
    enc = lazy_time.Statistics(n_lags=n_lags).fit(items)
    assert enc.lag_edges_.shape == (n_lags - 1,)
    if n_lags > 1:
        assert np.all(np.diff(enc.lag_edges_) > 0.0)
    out = enc.transform(items)
    assert out.shape == (2, (12 + n_lags) * 2 + 1)

    # tau_hi <= tau_lo fallback (two observations per channel -> span == gap).
    two_pt = _irr_frame([(0.0, "a", 1.0), (2.0, "a", 3.0)])
    enc_fb = lazy_time.Statistics(n_lags=n_lags).fit([two_pt])
    expected_fallback = {
        1: [],
        2: [2.0],
        3: [2.0, 4.0],
        4: [2.0, 4.0, 8.0],
    }[n_lags]
    np.testing.assert_allclose(
        enc_fb.lag_edges_, expected_fallback, rtol=0, atol=1e-14
    )


def test_default_lag_edges_octave_floor_prevents_collapsed_bins():
    # Pooled gaps = [2, 2, 2, 3] (median 2.0); spans = [4.0, 5.0] (median 4.5)
    # -> tau_lo = 2.0, tau_hi = 2.25.
    # For n_lags >= 3, tau_hi < 2.0 * 2**(n_lags - 2) triggers octave fallback.
    short_items = [
        _irr_frame([(0.0, "a", 1.0), (2.0, "a", 2.0), (4.0, "a", 4.0)]),
        _irr_frame([(0.0, "a", 1.0), (2.0, "a", 2.0), (5.0, "a", 4.0)]),
    ]
    enc4 = lazy_time.Statistics(n_lags=4).fit(short_items)
    np.testing.assert_allclose(enc4.lag_edges_, [2.0, 4.0, 8.0], atol=1e-14)
    enc3 = lazy_time.Statistics(n_lags=3).fit(short_items)
    np.testing.assert_allclose(enc3.lag_edges_, [2.0, 4.0], atol=1e-14)
    # n_lags=2 has tau_hi = 2.25 > tau_lo = 2.0, so it keeps sqrt(lo * hi).
    enc2 = lazy_time.Statistics(n_lags=2).fit(short_items)
    np.testing.assert_allclose(
        enc2.lag_edges_, [math.sqrt(2.0 * 2.25)], atol=1e-14
    )

    # Median gap = 2.0, median span = 20.0 -> tau_hi = 10.0 >= 8.0 keeps geom.
    wide_rows = [(float(2 * i), "a", float(i)) for i in range(11)]
    wide_item = _irr_frame(wide_rows)
    enc_wide = lazy_time.Statistics(n_lags=4).fit([wide_item])
    np.testing.assert_allclose(
        enc_wide.lag_edges_, [2.0, math.sqrt(20.0), 10.0], atol=1e-14
    )


def test_structure_function_is_shift_invariant_on_cadenced_data():
    rng = np.random.default_rng(2026)
    t0 = np.arange(25, dtype=np.float64) * 0.1
    vals = rng.normal(size=25)
    base = _irr_frame([(float(t), "a", float(v)) for t, v in zip(t0, vals)])
    enc = lazy_time.Statistics().fit([base])
    ref = enc.transform([base])[0, 10:14]

    offsets = (0.0, 0.7, 1e3, 1000.3, 1e6, 1e6 + 0.1)
    for offset in offsets:
        shifted = _irr_frame(
            [(float(t + offset), "a", float(v)) for t, v in zip(t0, vals)]
        )
        got = enc.transform([shifted])[0, 10:14]
        np.testing.assert_allclose(
            got, ref, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # Fit on the 1e6 + 0.1 shifted item and transform both shifted & unshifted.
    shifted_hi = _irr_frame(
        [(float(t + 1e6 + 0.1), "a", float(v)) for t, v in zip(t0, vals)]
    )
    enc_hi = lazy_time.Statistics().fit([shifted_hi])
    np.testing.assert_allclose(
        enc_hi.transform([shifted_hi])[0, 10:14],
        ref,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        enc_hi.transform([base])[0, 10:14],
        ref,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    # Distinct lags separated by 1e-3 stay in distinct bins around edge 1.0.
    sep = _irr_frame([(0.0, "a", 0.0), (1.0, "a", 1.0), (2.001, "a", 4.0)])
    enc_sep = lazy_time.Statistics(n_lags=2, lag_range=(0.5, 2.0)).fit([sep])
    assert enc_sep.lag_edges_[0] == pytest.approx(1.0)
    out_sep = enc_sep.transform([sep])[0]
    assert np.isfinite(out_sep[10]) and np.isfinite(out_sep[11])
    assert out_sep[10] != pytest.approx(out_sep[11])

    # forward() also matches on shifted relative timestamps.
    torch = pytest.importorskip("torch")
    batch = lazy._time_irregular.stack_irregular(
        [shifted_hi], channels=enc.channels_
    )
    vt, tt, mt = batch.as_tensors(dtype=torch.float64)
    np.testing.assert_allclose(
        enc.forward(vt, tt, mt)[0, 10:14].detach().numpy(),
        ref,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_overflow_in_sparse_and_unobserved_rows_raises():
    items = _sample_irregular_items()
    enc = lazy_time.Statistics(n_lags=4, lag_range=(0.5, 5.0)).fit(items)
    # (a) Empty SF bins with 1e200 values in channel 'g'.
    empty_sf = _irr_frame(
        [
            (0.0, "g", 1e200),
            (1.0, "g", -1e200),
            (0.0, "r", 1.0),
            (1.0, "r", 2.0),
            (2.0, "r", 3.0),
        ]
    )
    # (b) Duplicate single timestamp (r < 2) with 1e200 values.
    single_t = _irr_frame(
        [
            (0.0, "g", 1e200),
            (0.0, "g", -1e200),
            (0.0, "r", 1.0),
            (1.0, "r", 2.0),
            (2.0, "r", 3.0),
        ]
    )
    # (c) Unobserved channel 'r' with 1e200 values in channel 'g'.
    unobs = _irr_frame([(0.0, "g", 1e200), (1.0, "g", -1e200)])
    for bad in (empty_sf, single_t):
        with pytest.raises(ValueError, match="not finite"):
            enc.transform([bad])
    with pytest.raises(ValueError, match="not finite"):
        enc.transform([unobs])


def test_set_params_n_lags_without_refit_uses_fitted_edges():
    items = _sample_irregular_items()
    enc = lazy_time.Statistics(n_lags=4, lag_range=(0.75, 3.0)).fit(items)
    names_before = list(enc.get_feature_names_out())
    enc.set_params(n_lags=2)
    names_after = list(enc.get_feature_names_out())
    assert names_after == names_before
    assert len(names_after) == 33
    assert enc.transform(items).shape == (2, 33)


def test_datetime_units_and_lag_range_validation():
    dt_item = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [
                    "2026-01-01 00:00:00",
                    "2026-01-01 00:00:02",
                    "2026-01-01 00:00:06",
                ]
            ),
            "channel": ["a", "a", "a"],
            "value": [1.0, 2.0, 5.0],
        }
    )
    enc = lazy_time.Statistics(
        n_lags=3,
        lag_range=(pd.Timedelta("1s"), pd.Timedelta("4s")),
    ).fit([dt_item])
    assert enc.time_unit_ == "seconds"
    np.testing.assert_allclose(enc.lag_edges_, [1.0, 4.0])
    out = enc.transform([dt_item])
    assert out[0, -1] == pytest.approx(6.0)

    with pytest.raises(ValueError, match="timedelta lag_range"):
        lazy_time.Statistics(lag_range=(1.0, 4.0)).fit([dt_item])
    with pytest.raises(ValueError, match="timedelta lag_range"):
        lazy_time.Statistics(
            lag_range=(pd.Timedelta("1s"), pd.Timedelta("4s"))
        ).fit(_sample_irregular_items())
    with pytest.raises(ValueError, match="lag_range"):
        lazy_time.Statistics(lag_range=(4.0, 1.0)).fit(
            _sample_irregular_items()
        )
    dt_item_g = dt_item.assign(channel="g")
    with pytest.raises(ValueError, match="time unit"):
        lazy_time.Statistics(lag_range=(1.0, 4.0)).fit(
            _sample_irregular_items()
        ).transform([dt_item_g])


def test_fit_layout_guards_all_missing_and_failed_refit():
    items = _sample_irregular_items()
    reg = [np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])]

    with pytest.raises(ValueError, match="single irregular DataFrame"):
        lazy_time.Statistics().fit(items[0])
    with pytest.raises(ValueError, match="cannot mix regular arrays"):
        lazy_time.Statistics().fit([reg[0], items[0]])
    with pytest.raises(ValueError, match="cannot mix regular arrays"):
        empty_irr = _irr_frame([])
        lazy_time.Statistics().fit([reg[0], empty_irr])
    with pytest.raises(ValueError, match="only to irregular"):
        lazy_time.Statistics(n_lags=2).fit(reg)
    with pytest.raises(ValueError, match="only to irregular"):
        lazy_time.Statistics(lag_range=(0.5, 2.0)).fit(reg)

    # Regular all-missing context remains regular.
    reg_miss = lazy_time.Statistics().fit([None, None])
    assert reg_miss.gradient_kind == "differentiable"
    assert reg_miss.n_channels_ == 1
    assert reg_miss.transform([reg[0]]).shape == (1, 13)

    # Irregular all-missing context requires lag_range.
    with pytest.raises(ValueError, match="pass lag_range explicitly"):
        lazy_time.Statistics().fit([_irr_frame([])])
    irr_miss = lazy_time.Statistics(lag_range=(1.0, 3.0)).fit([None])
    assert irr_miss.gradient_kind == "barrier"
    assert irr_miss.time_unit_ == "numeric"
    assert irr_miss.channels_ == (0,)
    assert irr_miss.transform([None]).shape == (1, 17)
    with pytest.raises(ValueError, match="unknown channel"):
        irr_miss.transform([_irr_frame([(0.0, "g", 1.0), (1.0, "g", 2.0)])])
    ch0_out = irr_miss.transform([_irr_frame([(0.0, 0, 1.0), (1.0, 0, 2.0)])])
    assert ch0_out.shape == (1, 17)

    # Layout locks.
    enc_irr = lazy_time.Statistics().fit(items)
    with pytest.raises(ValueError, match="fitted on irregular"):
        enc_irr.transform([np.ones((4, 2))])
    with pytest.raises(ValueError, match="single irregular DataFrame"):
        enc_irr.transform(items[0])
    enc_reg = lazy_time.Statistics().fit(reg)
    with pytest.raises(ValueError, match="fitted on regular"):
        enc_reg.transform(items)

    # Failed refit clears fitted state.
    with pytest.raises(ValueError, match="n_channels=5"):
        enc_irr.set_params(n_channels=5).fit(items)
    for attr in ("channels_", "n_channels_", "time_unit_", "lag_edges_"):
        assert not hasattr(enc_irr, attr)
    with pytest.raises(exceptions.NotFittedError):
        enc_irr.transform(items)


def test_clone_pickle_legacy_unpickle_and_cache_isolation(tmp_path):
    items = _sample_irregular_items()
    enc = lazy_time.Statistics(
        n_lags=3, lag_range=(1.0, 3.0), cache=tmp_path
    ).fit(items)
    cloned = sklearn_base.clone(enc)
    assert not hasattr(cloned, "lag_edges_")
    restored = pickle.loads(pickle.dumps(enc))
    np.testing.assert_array_equal(
        restored.transform(items), enc.transform(items)
    )

    # Legacy 0.9 regular Statistics pickle lacking the new attributes.
    reg = [np.array([1.0, 2.0, 3.0, 4.0])]
    reg_enc = lazy_time.Statistics().fit(reg)
    state = dict(reg_enc.__dict__)
    for key in ("n_lags", "lag_range", "_from_regular"):
        state.pop(key, None)
    legacy = lazy_time.Statistics.__new__(lazy_time.Statistics)
    legacy.__setstate__(state)
    assert legacy.n_lags == 4
    assert legacy.lag_range is None
    assert legacy.gradient_kind == "differentiable"
    np.testing.assert_array_equal(legacy.transform(reg), reg_enc.transform(reg))

    # Cache hit and isolation across distinct lag ranges and timestamps.
    enc_b = lazy_time.Statistics(
        n_lags=3, lag_range=(0.5, 4.0), cache=tmp_path
    ).fit(items)
    assert enc._cache_identity() != enc_b._cache_identity()
    calls = 0
    orig_encode = enc_b._encode

    def _counting_encode(batch):
        nonlocal calls
        calls += 1
        return orig_encode(batch)

    enc_b._encode = _counting_encode
    try:
        first = enc_b.transform(items)
        assert calls == 1
        second = enc_b.transform(items)
        assert calls == 1
        np.testing.assert_array_equal(first, second)

        # Changing times with identical values must yield a different key.
        shifted_gap = _irr_frame(
            [
                (0.0, "g", 1.0),
                (1.5, "g", 3.0),
                (2.0, "g", 2.0),
                (5.0, "g", 6.0),
                (1.0, "r", 10.0),
                (2.0, "r", 14.0),
                (4.0, "r", 12.0),
                (7.0, "r", 18.0),
            ]
        )
        s0 = lazy._time_irregular.parse_irregular(
            items[0], channels=enc_b.channels_
        )
        s1 = lazy._time_irregular.parse_irregular(
            shifted_gap, channels=enc_b.channels_
        )
        assert enc_b._item_bytes(s0) != enc_b._item_bytes(s1)

        # Sparse/unobserved item caches finite placeholders and hits cache.
        single_pt = _irr_frame([(0.0, "g", 1.0)])
        with pytest.warns(lazy_warnings.LazyWarning, match="unobserved"):
            partial = enc_b.transform([single_pt])
        assert calls == 2
        assert np.isnan(partial[0, 9:14]).all()
        assert np.isnan(partial[0, 15:30]).all()
        with pytest.warns(lazy_warnings.LazyWarning, match="unobserved"):
            partial_hit = enc_b.transform([single_pt])
        assert calls == 2
        np.testing.assert_array_equal(partial_hit, partial)
    finally:
        enc_b._encode = orig_encode

    # Datetime lag_range caches cleanly (pd.Timedelta excluded from JSON).
    dt_item = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [
                    "2026-01-01 00:00:00",
                    "2026-01-01 00:00:02",
                    "2026-01-01 00:00:06",
                ]
            ),
            "channel": ["a", "a", "a"],
            "value": [1.0, 2.0, 5.0],
        }
    )
    dt_enc = lazy_time.Statistics(
        n_lags=3,
        lag_range=(pd.Timedelta("1s"), pd.Timedelta("4s")),
        cache=tmp_path,
    ).fit([dt_item])
    dt_out = dt_enc.transform([dt_item])
    np.testing.assert_allclose(dt_enc.transform([dt_item]), dt_out)


def test_irregular_statistics_in_tabularizer_and_resample_unchanged():
    items = _sample_irregular_items()
    frame = pd.DataFrame({"lc": items, "z": [1.0, 2.0]})
    y = np.array([0.0, 1.0])
    tab = lazy.Tabularizer(
        {"lc": lazy_time.Statistics(n_lags=3, lag_range=(1.0, 3.0))},
        n_columns=None,
        table="keep",
    ).fit(frame, y)
    encoded = tab.transform(frame)
    expected = lazy_time.Statistics(
        n_lags=3, lag_range=(1.0, 3.0)
    ).fit_transform(items)
    lc_cols = [c for c in encoded.columns if c.startswith("lc__")]
    np.testing.assert_array_equal(encoded[lc_cols].to_numpy(float), expected)

    # Use n_lags=2, lag_range=(2.0, 3.0) so all lag bins are populated when
    # Tabularizer reduces the block (empty NaN bins currently make Tabularizer
    # treat a row as absent during PCA/PLS reduction).
    tab_red = lazy.Tabularizer(
        {"lc": lazy_time.Statistics(n_lags=2, lag_range=(2.0, 3.0))},
        n_columns=4,
        table="keep",
    ).fit(frame, y)
    assert tab_red.transform(frame).shape[0] == 2

    # [Resample(), Statistics()] stays on the regular path (13 cols/channel).
    res_tab = lazy.Tabularizer(
        {"lc": [lazy_time.Resample(method="linear"), lazy_time.Statistics()]},
        n_columns=None,
        remainder="drop",
    ).fit(frame, y)
    assert res_tab.transform(frame).shape == (2, 26)


def test_forward_matches_transform_and_jacobian_matches_finite_diff():
    torch = pytest.importorskip("torch")
    items = _sample_irregular_items()
    enc = lazy_time.Statistics(n_lags=4, lag_range=(0.75, 3.0)).fit(items)
    assert enc.gradient_kind == "barrier"
    assert "(values, times, mask)" in enc.barrier_reason

    batch = lazy._time_irregular.stack_irregular(items, channels=enc.channels_)
    values_t, times_t, mask_t = batch.as_tensors(dtype=torch.float64)
    # Shuffle order and unshift timestamps to confirm invariance.
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    values_p = values_t[:, :, perm].clone()
    times_p = times_t[:, :, perm] + 123.5
    mask_p = mask_t[:, :, perm]

    expected = enc.transform(items)
    got = enc.forward(values_p, times_p, mask_p)
    np.testing.assert_allclose(
        got.detach().numpy(), expected, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # float32 values with float64 times match within float32 rounding.
    got_f32 = enc.forward(values_p.float(), times_p, mask_p)
    assert got_f32.dtype == torch.float32
    np.testing.assert_allclose(
        got_f32.detach().numpy(),
        expected,
        rtol=1e-5,
        atol=1e-5,
        equal_nan=True,
    )

    # Empty, all-missing, and partially unobserved channel batches.
    empty = enc.forward(
        torch.empty((0, 2, 4), dtype=torch.float64),
        torch.empty((0, 2, 4), dtype=torch.float64),
        torch.empty((0, 2, 4), dtype=torch.bool),
    )
    assert empty.shape == (0, enc._n_features_out)
    all_miss = enc.forward(
        torch.full((1, 2, 3), float("nan"), dtype=torch.float64),
        torch.full((1, 2, 3), float("nan"), dtype=torch.float64),
        torch.zeros((1, 2, 3), dtype=torch.bool),
    )
    assert torch.isnan(all_miss).all()

    # Finite-difference Jacobian check on item 1 (includes duplicate times).
    # Use non-tied values so quartiles and roughness are strictly smooth.
    v = torch.tensor(
        [
            [
                [0.8, 3.1, 2.2, 5.7, 9.9],
                [10.0, 14.3, 12.1, 18.4, 9.9],
            ]
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    t = torch.tensor(
        [
            [
                [0.0, 0.0, 1.5, 4.0, 99.0],
                [0.5, 2.5, 5.5, 8.0, 99.0],
            ]
        ],
        dtype=torch.float64,
    )
    m = torch.tensor(
        [
            [
                [True, True, True, True, False],
                [True, True, True, True, False],
            ]
        ],
        dtype=torch.bool,
    )
    # Mark masked entry as NaN to verify zero NaN gradient leakage.
    with torch.no_grad():
        v_nan = v.detach().clone()
        v_nan[0, 0, 4] = float("nan")
        v_nan[0, 1, 4] = float("inf")
    v_nan.requires_grad_(True)
    y = enc.forward(v_nan, t, m)[0]
    h = 1e-6
    for col in range(y.numel()):
        if not torch.isfinite(y[col]):
            continue
        grad = torch.autograd.grad(y[col], v_nan, retain_graph=True)[0]
        assert torch.isfinite(grad).all(), f"non-finite grad at col {col}"
        # Masked entries always have exact zero gradient.
        assert grad[0, 0, 4] == 0.0
        assert grad[0, 1, 4] == 0.0
        # Length (15, 31) and span (32) always have zero gradient.
        if col in (15, 31, 32):
            assert (grad == 0.0).all()
            continue
        for ch in range(2):
            for idx in range(4):
                vp = v_nan.detach().clone()
                vm = v_nan.detach().clone()
                vp[0, ch, idx] += h
                vm[0, ch, idx] -= h
                fd = (
                    enc.forward(vp, t, m)[0, col]
                    - enc.forward(vm, t, m)[0, col]
                ) / (2.0 * h)
                np.testing.assert_allclose(
                    grad[0, ch, idx].item(),
                    fd.item(),
                    rtol=1e-5,
                    atol=1e-6,
                )

    # Regular fit rejects times/mask; irregular fit requires them.
    reg_enc = lazy_time.Statistics().fit([np.array([1.0, 2.0, 3.0])])
    with pytest.raises(ValueError, match="fitted on regular"):
        reg_enc.forward(v_nan, t, m)
    with pytest.raises(ValueError, match="requires times and mask"):
        enc.forward(v_nan)


def test_constant_channel_and_empty_bin_gradients_are_zero_and_finite():
    torch = pytest.importorskip("torch")
    item = _irr_frame([(0.0, "a", 5.0), (1.0, "a", 5.0), (2.0, "a", 5.0)])
    enc = lazy_time.Statistics(n_lags=4, lag_range=(0.5, 1.5)).fit([item])
    v = torch.tensor(
        [[[5.0, 5.0, 5.0]]], dtype=torch.float64, requires_grad=True
    )
    t = torch.tensor([[[0.0, 1.0, 2.0]]], dtype=torch.float64)
    m = torch.tensor([[[True, True, True]]], dtype=torch.bool)
    out = enc.forward(v, t, m)[0]
    assert torch.isnan(out[10]) and torch.isnan(out[11])
    for col in range(out.numel()):
        if not torch.isfinite(out[col]):
            continue
        grad = torch.autograd.grad(out[col], v, retain_graph=True)[0]
        assert torch.isfinite(grad).all()
        if col in (12, 13, 14, 15, 16):
            assert (grad == 0.0).all()

    # Non-constant series with empty bin 0: populated bins finite, empty NaN.
    v2 = torch.tensor(
        [[[1.0, 2.0, 4.0]]], dtype=torch.float64, requires_grad=True
    )
    out2 = enc.forward(v2, t, m)[0]
    assert torch.isnan(out2[10]) and torch.isnan(out2[11])
    # Summing only finite entries gives finite gradients with no NaN leakage.
    loss = out2[torch.isfinite(out2)].sum()
    loss.backward()
    assert torch.isfinite(v2.grad).all()


def test_statistics_drops_unknown_channels_once_with_invariant_outputs():
    train = _sample_irregular_items()
    clean_a = _irr_frame(
        [
            (10.0, "g", 1.0),
            (12.0, "g", 3.0),
            (14.0, "g", 2.0),
            (11.0, "r", 5.0),
            (15.0, "r", 7.0),
        ]
    )
    mixed_a = _irr_frame(
        [
            (0.0, "Capillary refill rate", 99.0),
            (10.0, "g", 1.0),
            (12.0, "g", 3.0),
            (14.0, "g", 2.0),
            (11.0, "r", 5.0),
            (15.0, "r", 7.0),
            (40.0, "Capillary refill rate", 100.0),
        ]
    )
    clean_b = _irr_frame(
        [(5.0, "g", 2.0), (6.0, "g", 4.0), (7.0, "r", 1.0), (9.0, "r", 3.0)]
    )
    mixed_b = _irr_frame(
        [
            (-4.0, "extra", 50.0),
            (5.0, "g", 2.0),
            (6.0, "g", 4.0),
            (7.0, "r", 1.0),
            (9.0, "r", 3.0),
            (25.0, "extra", -50.0),
        ]
    )
    all_nan_unknown = _irr_frame(
        [(0.0, "Capillary refill rate", np.nan), (1.0, "g", np.nan)]
    )
    empty = _irr_frame([])

    enc = lazy_time.Statistics().fit(train)
    expected = enc.transform([clean_a, clean_b, None, empty, all_nan_unknown])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = enc.transform([mixed_a, mixed_b, None, empty, all_nan_unknown])

    assert len(caught) == 1
    assert caught[0].category is lazy.LazyWarning
    assert caught[0].filename == __file__
    msg = str(caught[0].message)
    assert "Capillary refill rate" in msg
    assert "extra" in msg
    assert "2 of 5" in msg
    np.testing.assert_array_equal(got, expected)
    assert np.isnan(got[2:]).all()

    only_unknown = _irr_frame(
        [(0.0, "g", np.nan), (1.0, "Capillary refill rate", 2.0)]
    )
    with warnings.catch_warnings(record=True) as caught_err:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="unknown channel"):
            enc.transform([mixed_a, only_unknown])
    assert not caught_err

    # Regular wide DataFrame channel-count mismatch still raises ValueError.
    wide_one = pd.DataFrame({"g": [1.0, 2.0, 3.0, 4.0]})
    wide_two = pd.DataFrame(
        {"g": [1.0, 2.0, 3.0, 4.0], "r": [4.0, 3.0, 2.0, 1.0]}
    )
    reg_enc = lazy_time.Statistics().fit([wide_one])
    with warnings.catch_warnings(record=True) as caught_reg:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="n_channels=1"):
            reg_enc.transform([wide_two])
    assert not caught_reg
