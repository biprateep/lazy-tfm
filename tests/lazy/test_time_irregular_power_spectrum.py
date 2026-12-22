# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for irregular GLS support in ``lazy.time.PowerSpectrum``."""

from __future__ import annotations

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


def _sample_irregular_items() -> list[pd.DataFrame]:
    """Two-channel irregular frames with uneven gaps and duplicates."""
    rng = np.random.default_rng(8512)
    t0_g = np.sort(rng.uniform(0.0, 12.0, size=24))
    t0_r = np.sort(rng.uniform(0.5, 13.0, size=20))
    t1_g = np.sort(np.append(rng.uniform(5.0, 17.0, size=22), 5.0))
    t1_r = np.sort(rng.uniform(6.0, 18.0, size=18))
    rows0: list[tuple[float, object, float]] = []
    for t in t0_g:
        rows0.append((float(t), "g", float(np.sin(2.0 * np.pi * 0.4 * t))))
    for t in t0_r:
        rows0.append((float(t), "r", float(np.cos(2.0 * np.pi * 0.25 * t))))
    rows1: list[tuple[float, object, float]] = []
    for t in t1_g:
        rows1.append(
            (float(t), "g", float(2.0 * np.sin(2.0 * np.pi * 0.3 * t) + 1.0))
        )
    for t in t1_r:
        rows1.append(
            (float(t), "r", float(0.5 * np.sin(2.0 * np.pi * 0.15 * t) - 2.0))
        )
    return [_irr_frame(rows0), _irr_frame(rows1)]


def test_pure_sinusoid_gls_peak_is_exact_and_shift_scale_invariant():
    rng = np.random.default_rng(42)
    t = np.sort(rng.uniform(0.0, 10.0, size=32))
    f0 = 0.7
    y = 3.5 + 2.2 * np.cos(2.0 * np.pi * f0 * t + 1.1)
    # Direct GLS power at f0 is identically 1.0.
    centred = y - y.mean()
    yy = float(centred @ centred)
    power, active = lazy_time._gls_power_np(
        t, centred, yy, np.array([f0], dtype=np.float64)
    )
    assert bool(active[0])
    np.testing.assert_allclose(power[0], 1.0, rtol=0, atol=1e-12)

    # Shifted time, affine rescaling, and row shuffling keep shares and peak.
    raw = _irr_frame([(float(ti), "a", float(yi)) for ti, yi in zip(t, y)])
    shifted = _irr_frame(
        [(float(1e9 + ti), "a", float(7.0 - 4.0 * yi)) for ti, yi in zip(t, y)]
    )
    shuffled = raw.sample(frac=1.0, random_state=3).reset_index(drop=True)
    # Grid containing exact f0.
    enc = lazy_time.PowerSpectrum(
        n_octaves=4, frequency_range=(0.1, 1.3), oversampling=10
    ).fit([raw])
    idx_f0 = int(np.argmin(np.abs(enc.frequencies_ - f0)))
    assert abs(enc.frequencies_[idx_f0] - f0) < 0.01
    out_raw = enc.transform([raw])[0]
    out_shuf = enc.transform([shuffled])[0]
    out_shift = enc.transform([shifted])[0]
    np.testing.assert_allclose(out_raw, out_shuf, rtol=0, atol=1e-13)
    np.testing.assert_allclose(out_shift[:5], out_raw[:5], rtol=1e-5, atol=1e-5)
    assert out_raw[4] == pytest.approx(f0, abs=0.01)
    np.testing.assert_allclose(out_raw[:4].sum(), 1.0, rtol=0, atol=1e-12)
    assert out_raw[-1] == pytest.approx(t[-1] - t[0])


@pytest.mark.parametrize("length", [15, 16])
def test_regular_grid_gls_matches_power_spectrum_dft_shares(length):
    rng = np.random.default_rng(100 + length)
    y = rng.normal(size=length)
    reg_enc = lazy_time.PowerSpectrum(n_octaves=4).fit([y])
    reg = reg_enc.transform([y])[0]
    dft_freqs = np.fft.rfftfreq(length)[1:]
    t = np.arange(length, dtype=np.float64)
    # Test raw GLS power ratios against DFT power (including Nyquist 1/2).
    centred = y - y.mean()
    gls_p, active = lazy_time._gls_power_np(
        t, centred, float(centred @ centred), dft_freqs
    )
    assert bool(active.all())
    dft_p = np.abs(np.fft.rfft(centred)[1:]) ** 2
    if length % 2 == 0:
        dft_p[-1] /= 2.0
    np.testing.assert_allclose(
        gls_p,
        2.0 * dft_p / (length * float(centred @ centred)),
        rtol=1e-12,
        atol=0,
    )
    # Same exact DFT frequencies inside irregular PowerSpectrum match DFT.
    out, undef = lazy_time._irregular_channel_power_spectrum(
        t, y, dft_freqs, 0.5, 4
    )
    expected_bins = lazy_time._octave_bins(length, 4)
    populated = np.bincount(expected_bins, minlength=4) > 0
    np.testing.assert_allclose(
        out[:4][populated], reg[:4][populated], rtol=1e-12, atol=1e-12
    )
    assert np.array_equal(undef[:4], ~populated)
    assert (out[:4][~populated] == 0.0).all()
    assert not bool(undef[4:].any())
    assert (reg[:4][~populated] == 0.0).all()
    np.testing.assert_allclose(out[4:], reg[4:], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("length", [16, 64])
def test_public_api_matches_regular_power_spectrum_for_even_dft_grid(length):
    rng = np.random.default_rng(200 + length)
    y = rng.normal(size=length)
    reg = lazy_time.PowerSpectrum(n_octaves=4).fit_transform([y])[0]
    irr = _irr_frame([(float(i), "a", float(v)) for i, v in enumerate(y)])
    enc = lazy_time.PowerSpectrum(
        n_octaves=4, frequency_range=(1.0 / length, 0.5), oversampling=1
    ).fit([irr])
    out = enc.transform([irr])[0]
    np.testing.assert_allclose(out[:-1], reg, rtol=1e-12, atol=1e-12)
    assert out[-1] == pytest.approx(float(length - 1))


def test_grid_size_and_octave_edges_are_shift_invariant():
    offsets = (0.0, 0.7, 1e3, 1e6 + 0.1)
    for n in (11, 15, 21, 33, 101):
        for step in (1.0, 0.1, 0.3, 1.0 / 3.0, 0.01):
            t0 = np.arange(n, dtype=np.float64) * step
            y = np.sin(2.0 * np.pi * t0 / (4.0 * step)) + 0.3 * np.cos(
                2.0 * np.pi * t0 / (7.0 * step)
            )
            base_df = _irr_frame(
                [(float(t), "a", float(v)) for t, v in zip(t0, y)]
            )
            base_enc = lazy_time.PowerSpectrum(n_octaves=4).fit([base_df])
            base_out = base_enc.transform([base_df])[0]
            if n == 15 and step == 1.0:
                assert base_enc.frequencies_.size == 31
            for off in offsets:
                shifted_df = _irr_frame(
                    [(float(t + off), "a", float(v)) for t, v in zip(t0, y)]
                )
                enc = lazy_time.PowerSpectrum(n_octaves=4).fit([shifted_df])
                assert enc.frequencies_.size == base_enc.frequencies_.size
                np.testing.assert_allclose(
                    enc.frequencies_, base_enc.frequencies_, rtol=1e-8, atol=0
                )
                got = enc.transform([shifted_df])[0]
                np.testing.assert_allclose(
                    got, base_out, rtol=1e-7, atol=1e-7, equal_nan=True
                )

    # Exact edge frequencies land in (f_max * 2^{-j-1}, f_max * 2^{-j}].
    edge_freqs = np.array(
        [0.5, 0.25 + 1e-15, 0.25, 0.25 - 1e-15, 0.125 + 1e-15, 0.125],
        dtype=np.float64,
    )
    assert lazy_time._irregular_octave_bins(edge_freqs, 0.5, 4).tolist() == [
        0,
        1,
        1,
        1,
        2,
        2,
    ]


def test_gls_matches_astropy_lomb_scargle():
    timeseries = pytest.importorskip("astropy.timeseries")
    rng = np.random.default_rng(854)
    freqs = np.linspace(0.05, 1.5, 120, dtype=np.float64)
    for _ in range(20):
        n = int(rng.integers(8, 80))
        t = np.sort(rng.uniform(0.0, 15.0, size=n))
        if n >= 10:
            t[3] = t[2]
        y = rng.normal(loc=2.5, scale=1.7, size=n)
        centred = y - y.mean()
        gls, active = lazy_time._gls_power_np(
            t, centred, float(centred @ centred), freqs
        )
        assert bool(active.all())
        ls_power = timeseries.LombScargle(
            t, y, fit_mean=True, center_data=True
        ).power(freqs, normalization="standard")
        np.testing.assert_allclose(gls, ls_power, rtol=0, atol=1e-12)


def test_rank_one_nyquist_alias_and_chunked_gls_parity():
    t = np.arange(16, dtype=np.float64)
    alt = np.where(np.arange(16) % 2 == 0, 1.0, -1.0)
    # Nyquist f=0.5 is rank-1 (sin identically 0); alias f=1.0 is rank-0.
    p, act = lazy_time._gls_power_np(
        t, alt, float(alt @ alt), np.array([0.5, 1.0], dtype=np.float64)
    )
    assert act.tolist() == [True, False]
    np.testing.assert_allclose(p, [1.0, 0.0], rtol=0, atol=1e-12)

    # Chunked vs unchunked parity on larger grid.
    rng = np.random.default_rng(17)
    t_big = np.sort(rng.uniform(0.0, 20.0, size=60))
    y_big = rng.normal(size=60)
    freqs = np.linspace(0.05, 2.0, 300)
    centred = y_big - y_big.mean()
    yy = float(centred @ centred)
    p_full, a_full = lazy_time._gls_power_np(t_big, centred, yy, freqs)
    old_cap = lazy_time._GLS_MAX_BLOCK_ELEMENTS
    try:
        lazy_time._GLS_MAX_BLOCK_ELEMENTS = 1000
        p_chunk, a_chunk = lazy_time._gls_power_np(t_big, centred, yy, freqs)
    finally:
        lazy_time._GLS_MAX_BLOCK_ELEMENTS = old_cap
    np.testing.assert_array_equal(a_chunk, a_full)
    np.testing.assert_allclose(p_chunk, p_full, rtol=0, atol=1e-14)


def test_undefined_and_constant_entries_return_nan():
    # Six rows at only three distinct timestamps -> < 4 distinct times -> NaN.
    three_t = _irr_frame(
        [
            (0.0, "a", 1.0),
            (0.0, "a", 3.0),
            (1.0, "a", 2.0),
            (1.0, "a", 4.0),
            (2.0, "a", 5.0),
            (2.0, "a", 7.0),
        ]
    )
    const_4 = _irr_frame(
        [(0.0, "a", 5.0), (1.0, "a", 5.0), (2.0, "a", 5.0), (3.0, "a", 5.0)]
    )
    const_3 = _irr_frame([(0.0, "a", 5.0), (1.0, "a", 5.0), (2.0, "a", 5.0)])
    # Frequency range (0.4, 0.5) leaves octaves 1..3 empty with n_octaves=4.
    enc = lazy_time.PowerSpectrum(n_octaves=4, frequency_range=(0.4, 0.5)).fit(
        [const_4]
    )
    out = enc.transform([three_t, const_4, const_3, None])

    # < 4 distinct times (non-constant and constant): octaves+peak NaN.
    assert np.isnan(out[0, :5]).all()
    assert out[0, 5] == pytest.approx(3.6666666666666665)
    assert out[0, 6] == pytest.approx(np.std([1, 3, 2, 4, 5, 7]))
    assert out[0, 7] == pytest.approx(2.0)
    assert np.isnan(out[2, :5]).all()
    assert out[2, 5] == 5.0 and out[2, 6] == 0.0

    # Constant with >= 4 distinct times: 0/0 shares and peak are NaN.
    assert np.isnan(out[1, :5]).all()
    assert out[1, 5] == 5.0 and out[1, 6] == 0.0
    assert out[1, 7] == 3.0
    assert np.isnan(out[3]).all()

    # Fully aliased grid (integer multiples of 1.0 on integer times) -> NaN.
    alias_enc = lazy_time.PowerSpectrum(
        n_octaves=2, frequency_range=(1.0, 2.0), oversampling=1
    ).fit([const_4])
    alias_enc.frequencies_ = np.array([1.0, 2.0], dtype=np.float64)
    y_var = _irr_frame(
        [(0.0, "a", 1.0), (1.0, "a", 3.0), (2.0, "a", 2.0), (3.0, "a", 4.0)]
    )
    alias_out = alias_enc.transform([y_var])[0]
    assert np.isnan(alias_out[:3]).all()
    assert alias_out[3] == pytest.approx(2.5)
    assert alias_out[4] == pytest.approx(np.std([1.0, 3.0, 2.0, 4.0]))


def test_unobserved_channel_warns_once_and_keeps_item_span():
    items = _sample_irregular_items()
    enc = lazy_time.PowerSpectrum(n_octaves=3).fit(items)
    only_g = items[0][items[0]["channel"] == "g"].reset_index(drop=True)
    with pytest.warns(lazy_warnings.LazyWarning, match="unobserved channel"):
        out = enc.transform([only_g])
    per_ch = 6
    assert np.isfinite(out[0, :per_ch]).all()
    assert np.isnan(out[0, per_ch : 2 * per_ch]).all()
    span_g = float(only_g["time"].max() - only_g["time"].min())
    assert out[0, -1] == pytest.approx(span_g)


def test_grid_inference_cap_datetime_and_validation_guards():
    items = _sample_irregular_items()
    enc = lazy_time.PowerSpectrum(n_octaves=4, oversampling=3).fit(items)
    assert enc.channels_ == ("g", "r")
    assert enc.n_channels_ == 2
    assert enc.time_unit_ == "numeric"
    assert 0.0 < enc.f_min_ < enc.f_max_
    assert enc.frequencies_.size <= 4096

    # max_frequencies cap.
    capped = lazy_time.PowerSpectrum(
        n_octaves=3, oversampling=50, max_frequencies=64
    ).fit(items)
    assert capped.frequencies_.size == 64

    # Two-point series clamps f_min <= 0.5 * f_max.
    two_pt = _irr_frame([(0.0, "a", 1.0), (2.0, "a", 3.0)])
    enc_two = lazy_time.PowerSpectrum(n_octaves=2).fit([two_pt])
    assert enc_two.f_min_ == pytest.approx(0.5 * enc_two.f_max_)

    # Datetime units.
    dt_item = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [
                    "2026-01-01 00:00:00",
                    "2026-01-01 00:00:01",
                    "2026-01-01 00:00:03",
                    "2026-01-01 00:00:06",
                ]
            ),
            "channel": ["g", "g", "g", "g"],
            "value": [1.0, 3.0, 2.0, 5.0],
        }
    )
    dt_enc = lazy_time.PowerSpectrum(
        n_octaves=2, frequency_range=(0.1, 0.5)
    ).fit([dt_item])
    assert dt_enc.time_unit_ == "seconds"
    assert dt_enc.transform([dt_item])[0, -1] == pytest.approx(6.0)
    with pytest.raises(ValueError, match="time unit"):
        enc.transform([dt_item])

    # Invalid frequency_range / oversampling / max_frequencies.
    for bad_range in ((0.0, 1.0), (2.0, 1.0), (1.0,), "ab", (True, 2.0)):
        with pytest.raises(ValueError, match="frequency_range"):
            lazy_time.PowerSpectrum(frequency_range=bad_range).fit(items)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="oversampling"):
        lazy_time.PowerSpectrum(oversampling=0).fit(items)
    with pytest.raises(ValueError, match="max_frequencies"):
        lazy_time.PowerSpectrum(max_frequencies=0).fit(items)

    # Regular fit rejects non-default irregular-only parameters.
    reg = [np.linspace(0.0, 1.0, 10)]
    for kwargs in (
        {"frequency_range": (0.1, 0.5)},
        {"oversampling": 4},
        {"max_frequencies": 128},
    ):
        with pytest.raises(ValueError, match="only to irregular"):
            lazy_time.PowerSpectrum(**kwargs).fit(reg)

    # All-missing regular vs irregular fits.
    reg_miss = lazy_time.PowerSpectrum().fit([None, None])
    assert reg_miss.gradient_kind == "differentiable"
    assert reg_miss.transform(reg).shape == (1, 11)
    with pytest.raises(ValueError, match="pass frequency_range explicitly"):
        lazy_time.PowerSpectrum().fit([_irr_frame([])])
    irr_miss = lazy_time.PowerSpectrum(
        n_octaves=2, frequency_range=(0.1, 1.0)
    ).fit([None])
    assert irr_miss.gradient_kind == "barrier"
    assert irr_miss.time_unit_ == "numeric"
    assert irr_miss.channels_ == (0,)
    assert irr_miss.transform([None]).shape == (1, 6)
    with pytest.raises(ValueError, match="unknown channel"):
        irr_miss.transform([_irr_frame([(0.0, "g", 1.0), (1.0, "g", 2.0)])])
    ch0_out = irr_miss.transform([_irr_frame([(0.0, 0, 1.0), (1.0, 0, 2.0)])])
    assert ch0_out.shape == (1, 6)

    # Layout locks, bare single DataFrame, mixed layout, failed refit.
    with pytest.raises(ValueError, match="single irregular DataFrame"):
        lazy_time.PowerSpectrum().fit(items[0])
    with pytest.raises(ValueError, match="cannot mix regular arrays"):
        lazy_time.PowerSpectrum().fit([reg[0], items[0]])
    with pytest.raises(ValueError, match="cannot mix regular arrays"):
        lazy_time.PowerSpectrum().fit([reg[0], _irr_frame([])])
    with pytest.raises(ValueError, match="fitted on irregular"):
        enc.transform([np.ones((8, 2))])
    with pytest.raises(ValueError, match="single irregular DataFrame"):
        enc.transform(items[0])
    enc_reg = lazy_time.PowerSpectrum().fit(reg)
    with pytest.raises(ValueError, match="fitted on regular"):
        enc_reg.transform(items)
    with pytest.raises(ValueError, match="n_channels=5"):
        enc.set_params(n_channels=5).fit(items)
    for attr in ("channels_", "n_channels_", "time_unit_", "frequencies_"):
        assert not hasattr(enc, attr)
    with pytest.raises(exceptions.NotFittedError):
        enc.transform(items)


def test_clone_pickle_alias_legacy_cache_and_tabularizer(tmp_path):
    items = _sample_irregular_items()
    enc = lazy_time.PowerSpectrum(
        n_octaves=3, frequency_range=(0.1, 0.8), cache=tmp_path
    ).fit(items)
    names = list(enc.get_feature_names_out())
    expected_names = [
        "time_powerspectrum_channel0_octave0",
        "time_powerspectrum_channel0_octave1",
        "time_powerspectrum_channel0_octave2",
        "time_powerspectrum_channel0_peak",
        "time_powerspectrum_channel0_mean",
        "time_powerspectrum_channel0_scale",
        "time_powerspectrum_channel1_octave0",
        "time_powerspectrum_channel1_octave1",
        "time_powerspectrum_channel1_octave2",
        "time_powerspectrum_channel1_peak",
        "time_powerspectrum_channel1_mean",
        "time_powerspectrum_channel1_scale",
        "time_powerspectrum_span",
    ]
    assert names == expected_names
    assert not hasattr(sklearn_base.clone(enc), "frequencies_")
    restored = pickle.loads(pickle.dumps(enc))
    out = enc.transform(items)
    np.testing.assert_array_equal(restored.transform(items), out)
    # Cache hit spy on fresh enc_b verifies cold -> warm for full and sparse.
    enc_b = lazy_time.PowerSpectrum(
        n_octaves=3, frequency_range=(0.2, 0.9), cache=tmp_path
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
        out_b = enc_b.transform(items)
        assert calls == 1
        np.testing.assert_array_equal(enc_b.transform(items), out_b)
        assert calls == 1

        sparse = _irr_frame([(0.0, "g", 1.0), (1.0, "g", 2.0)])
        with pytest.warns(lazy_warnings.LazyWarning, match="unobserved"):
            sp_out = enc_b.transform([sparse])
        assert calls == 2
        assert np.isnan(sp_out[0, :4]).all()
        assert np.isnan(sp_out[0, 6:12]).all()
        with pytest.warns(lazy_warnings.LazyWarning, match="unobserved"):
            sp_hit = enc_b.transform([sparse])
        assert calls == 2
        np.testing.assert_array_equal(sp_hit, sp_out)
        # Constant channel caches finite placeholders and stays NaN on hit.
        const_ch = _irr_frame(
            [
                (0.0, "g", 5.0),
                (1.0, "g", 5.0),
                (2.0, "g", 5.0),
                (3.0, "g", 5.0),
            ]
        )
        with pytest.warns(lazy_warnings.LazyWarning, match="unobserved"):
            cc_out = enc_b.transform([const_ch])
        assert calls == 3
        assert np.isnan(cc_out[0, :4]).all()
        assert cc_out[0, 4] == 5.0 and cc_out[0, 5] == 0.0
        with pytest.warns(lazy_warnings.LazyWarning, match="unobserved"):
            cc_hit = enc_b.transform([const_ch])
        assert calls == 3
        np.testing.assert_array_equal(cc_hit, cc_out)
    finally:
        enc_b._encode = orig_encode

    # Deprecated Spectrum alias forwards irregular parameters.
    with pytest.warns(FutureWarning, match="PowerSpectrum"):
        alias = lazy_time.Spectrum(n_octaves=3, frequency_range=(0.1, 0.8))
    np.testing.assert_allclose(alias.fit_transform(items), out)

    # Legacy 0.9 regular PowerSpectrum pickle lacking new attributes.
    reg = [np.linspace(0.0, 1.0, 12)]
    reg_enc = lazy_time.PowerSpectrum(n_octaves=3).fit(reg)
    state = dict(reg_enc.__dict__)
    for key in (
        "frequency_range",
        "oversampling",
        "max_frequencies",
        "_from_regular",
    ):
        state.pop(key, None)
    legacy = lazy_time.PowerSpectrum.__new__(lazy_time.PowerSpectrum)
    legacy.__setstate__(state)
    assert legacy.oversampling == 5
    assert legacy.max_frequencies == 4096
    assert legacy.gradient_kind == "differentiable"
    np.testing.assert_array_equal(legacy.transform(reg), reg_enc.transform(reg))

    # Tabularizer passthrough, PCA reduction, and [Resample(), PowerSpectrum()].
    frame = pd.DataFrame({"lc": items, "z": [1.0, 2.0]})
    y = np.array([0.0, 1.0])
    tab_pass = lazy.Tabularizer(
        {
            "lc": lazy_time.PowerSpectrum(
                n_octaves=3, frequency_range=(0.1, 0.8)
            )
        },
        n_columns=None,
        table="keep",
    ).fit(frame, y)
    lc_cols = [c for c in tab_pass.transform(frame).columns if "lc__" in c]
    np.testing.assert_array_equal(
        tab_pass.transform(frame)[lc_cols].to_numpy(float), out
    )
    assert np.isfinite(out).all()
    tab_red = lazy.Tabularizer(
        {
            "lc": lazy_time.PowerSpectrum(
                n_octaves=3, frequency_range=(0.1, 0.8)
            )
        },
        n_columns=4,
        table="keep",
    ).fit(frame, y)
    assert tab_red.transform(frame).shape[0] == 2
    res_tab = lazy.Tabularizer(
        {
            "lc": [
                lazy_time.Resample(method="linear"),
                lazy_time.PowerSpectrum(n_octaves=3),
            ]
        },
        n_columns=None,
        remainder="drop",
    ).fit(frame, y)
    assert res_tab.transform(frame).shape == (2, 12)


def test_forward_matches_transform_and_jacobian_matches_finite_diff():
    torch = pytest.importorskip("torch")
    items = _sample_irregular_items()
    enc = lazy_time.PowerSpectrum(
        n_octaves=3, frequency_range=(0.1, 0.8), oversampling=3
    ).fit(items)
    assert enc.gradient_kind == "barrier"
    assert "(values, times, mask)" in enc.barrier_reason

    batch = lazy._time_irregular.stack_irregular(items, channels=enc.channels_)
    values_t, times_t, mask_t = batch.as_tensors(dtype=torch.float64)
    perm = torch.arange(values_t.shape[2] - 1, -1, -1)
    values_p = values_t[:, :, perm].clone()
    times_p = times_t[:, :, perm] + 55.0
    mask_p = mask_t[:, :, perm]

    expected = enc.transform(items)
    got = enc.forward(values_p, times_p, mask_p)
    np.testing.assert_allclose(
        got.detach().numpy(), expected, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    got_f32 = enc.forward(values_p.float(), times_p, mask_p)
    assert got_f32.dtype == torch.float32
    np.testing.assert_allclose(
        got_f32.detach().numpy(),
        expected,
        rtol=1e-5,
        atol=1e-5,
        equal_nan=True,
    )

    # Empty and all-missing batches.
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

    # Finite-difference Jacobian check with masked NaN/Inf padding.
    v = torch.tensor(
        [
            [
                [0.4, 1.9, -0.7, 2.3, 0.2, float("nan")],
                [3.1, 1.5, 4.2, 2.0, 0.9, float("inf")],
            ]
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    t = torch.tensor(
        [
            [
                [0.0, 0.7, 1.9, 3.1, 4.6, 99.0],
                [0.2, 1.1, 2.8, 3.9, 5.2, 99.0],
            ]
        ],
        dtype=torch.float64,
    )
    m = torch.tensor(
        [
            [
                [True, True, True, True, True, False],
                [True, True, True, True, True, False],
            ]
        ],
        dtype=torch.bool,
    )
    y = enc.forward(v, t, m)[0]
    h = 1e-6
    for col in range(y.numel()):
        grad = torch.autograd.grad(y[col], v, retain_graph=True)[0]
        assert torch.isfinite(grad).all(), f"non-finite grad at col {col}"
        assert grad[0, 0, 5] == 0.0 and grad[0, 1, 5] == 0.0
        # peak (3, 9) and span (12) carry exact zero gradient.
        if col in (3, 9, 12):
            assert (grad == 0.0).all()
            continue
        for ch in range(2):
            for idx in range(5):
                vp = v.detach().clone()
                vm = v.detach().clone()
                vp[0, ch, idx] += h
                vm[0, ch, idx] -= h
                fd = (
                    enc.forward(vp, t, m)[0, col]
                    - enc.forward(vm, t, m)[0, col]
                ) / (2.0 * h)
                np.testing.assert_allclose(
                    grad[0, ch, idx].item(), fd.item(), rtol=1e-5, atol=1e-6
                )

    # Constant, < 4 distinct times, and empty-octave gradients stay finite.
    enc_empty = lazy_time.PowerSpectrum(
        n_octaves=3, frequency_range=(0.45, 0.5)
    ).fit(items)
    vc = torch.tensor(
        [[[5.0, 5.0, 5.0, 5.0], [1.0, 2.0, 3.0, 4.0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    tc = torch.tensor(
        [[[0.0, 1.0, 2.0, 3.0], [0.0, 0.0, 1.0, 2.0]]],
        dtype=torch.float64,
    )
    mc = torch.ones((1, 2, 4), dtype=torch.bool)
    yc = enc_empty.forward(vc, tc, mc)[0]
    assert torch.isnan(yc[:4]).all()
    assert yc[4] == 5.0 and yc[5] == 0.0
    assert torch.isnan(yc[6:10]).all()
    yc[torch.isfinite(yc)].sum().backward()
    assert torch.isfinite(vc.grad).all()

    reg_enc = lazy_time.PowerSpectrum().fit([np.array([1.0, 2.0, 3.0])])
    with pytest.raises(ValueError, match="fitted on regular"):
        reg_enc.forward(v, t, m)
    with pytest.raises(ValueError, match="requires times and mask"):
        enc.forward(v)


def test_overflow_in_sparse_and_unobserved_rows_raises():
    items = _sample_irregular_items()
    enc = lazy_time.PowerSpectrum(n_octaves=3, frequency_range=(0.45, 0.5)).fit(
        items
    )
    # (a) Fewer than 4 distinct times with 1e200 values.
    short = _irr_frame(
        [
            (0.0, "g", 1e200),
            (1.0, "g", -1e200),
            (0.0, "r", 1.0),
            (1.0, "r", 2.0),
            (2.0, "r", 3.0),
            (3.0, "r", 4.0),
        ]
    )
    # (b) Empty octave bin (only octave 0 populated by [0.45, 0.5]).
    empty_oct = _irr_frame(
        [
            (0.0, "g", 1e200),
            (1.0, "g", -1e200),
            (2.0, "g", 1e200),
            (3.0, "g", -1e200),
            (0.0, "r", 1.0),
            (1.0, "r", 2.0),
            (2.0, "r", 3.0),
            (3.0, "r", 4.0),
        ]
    )
    # (c) Unobserved channel 'r' with 1e200 values in channel 'g'.
    unobs = _irr_frame(
        [
            (0.0, "g", 1e200),
            (1.0, "g", -1e200),
            (2.0, "g", 1e200),
            (3.0, "g", -1e200),
        ]
    )
    for bad in (short, empty_oct, unobs):
        with pytest.raises(ValueError, match="not finite"):
            enc.transform([bad])


def test_set_params_n_octaves_without_refit_uses_fitted_width():
    items = _sample_irregular_items()
    enc = lazy_time.PowerSpectrum(n_octaves=3, frequency_range=(0.1, 0.8)).fit(
        items
    )
    names_before = list(enc.get_feature_names_out())
    enc.set_params(n_octaves=5)
    assert list(enc.get_feature_names_out()) == names_before
    assert len(names_before) == 13
    assert enc.transform(items).shape == (2, 13)


def test_power_spectrum_drops_unknown_channels_once_with_invariant_outputs():
    train = _sample_irregular_items()
    clean_a = _irr_frame(
        [
            (10.0, "g", 1.0),
            (11.0, "g", 3.0),
            (12.0, "g", 2.0),
            (13.0, "g", 5.0),
            (14.0, "g", 4.0),
            (10.5, "r", 2.0),
            (11.5, "r", 1.0),
            (12.5, "r", 4.0),
            (13.5, "r", 3.0),
            (14.5, "r", 6.0),
        ]
    )
    mixed_a = _irr_frame(
        [
            (0.0, "Capillary refill rate", 99.0),
            *clean_a.itertuples(index=False, name=None),
            (50.0, "Capillary refill rate", 100.0),
        ]
    )
    clean_b = _irr_frame(
        [
            (5.0, "g", 2.0),
            (6.0, "g", 4.0),
            (7.0, "g", 1.0),
            (8.0, "g", 3.0),
            (5.5, "r", 3.0),
            (6.5, "r", 1.0),
            (7.5, "r", 5.0),
            (8.5, "r", 2.0),
        ]
    )
    mixed_b = _irr_frame(
        [
            (-5.0, "extra", 12.0),
            *clean_b.itertuples(index=False, name=None),
            (30.0, "extra", -12.0),
        ]
    )
    all_nan_unknown = _irr_frame(
        [(0.0, "Capillary refill rate", np.nan), (1.0, "g", np.nan)]
    )
    empty = _irr_frame([])

    enc = lazy_time.PowerSpectrum().fit(train)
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
    wide_one = pd.DataFrame({"g": [1.0, 2.0, 3.0, 4.0, 5.0]})
    wide_two = pd.DataFrame(
        {
            "g": [1.0, 2.0, 3.0, 4.0, 5.0],
            "r": [5.0, 4.0, 3.0, 2.0, 1.0],
        }
    )
    reg_enc = lazy_time.PowerSpectrum().fit([wide_one])
    with warnings.catch_warnings(record=True) as caught_reg:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="n_channels=1"):
            reg_enc.transform([wide_two])
    assert not caught_reg
