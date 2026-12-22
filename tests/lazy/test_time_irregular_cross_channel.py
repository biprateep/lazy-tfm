# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for irregular long-DataFrame support in ``lazy.time.CrossChannel``."""

from __future__ import annotations

import copy
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import exceptions
from sklearn import pipeline

import lazy
from lazy import _warnings as lazy_warnings
from lazy import time as lazy_time


def _make_frame(
    times: list[float] | np.ndarray,
    channels: list[object],
    values: list[float] | np.ndarray,
) -> pd.DataFrame:
    return pd.DataFrame({"time": times, "channel": channels, "value": values})


def _brute_force_dcf(
    t_a: np.ndarray,
    v_a: np.ndarray,
    t_b: np.ndarray,
    v_b: np.ndarray,
    lag_step: float,
    n_steps: int,
    lag_edges: np.ndarray,
    min_pairs: int,
) -> np.ndarray:
    """Direct O(n_a * n_b) Edelson-Krolik (1988) DCF oracle."""
    n_lags = lag_edges.size - 1
    out = np.full(2 * n_lags + 3, np.nan, dtype=np.float64)
    if v_a.size < 2 or v_b.size < 2:
        return out
    sa = float(v_a.std())
    sb = float(v_b.std())
    if sa <= 0.0 or sb <= 0.0:
        return out
    za = (v_a - float(v_a.mean())) / sa
    zb = (v_b - float(v_b.mean())) / sb
    dt = t_b[None, :] - t_a[:, None]
    prod = za[:, None] * zb[None, :]
    eps = float(np.finfo(np.float64).eps)
    rtol = 1e-8

    def _mask_le(edge: float) -> np.ndarray:
        tol = rtol * edge + 8.0 * eps * np.maximum(
            np.abs(t_a[:, None]), np.abs(t_a[:, None] + edge)
        )
        return t_b[None, :] <= t_a[:, None] + edge + tol

    def _mask_ge(edge: float) -> np.ndarray:
        tol = rtol * edge + 8.0 * eps * np.maximum(
            np.abs(t_a[:, None]), np.abs(t_a[:, None] - edge)
        )
        return t_b[None, :] >= t_a[:, None] - edge - tol

    lin_edges = (np.arange(n_steps + 1, dtype=np.float64) + 0.5) * lag_step
    pos_le = [_mask_le(float(e)) for e in lin_edges]
    neg_ge = [_mask_ge(float(e)) for e in lin_edges]
    ordered: list[tuple[np.ndarray, float]] = [(pos_le[0] & neg_ge[0], 0.0)]
    for k in range(1, n_steps + 1):
        ordered.append((pos_le[k] & ~pos_le[k - 1], k * lag_step))
        ordered.append((neg_ge[k] & ~neg_ge[k - 1], -k * lag_step))

    m0 = ordered[0][0]
    if int(m0.sum()) >= min_pairs:
        out[0] = float(prod[m0].mean())

    best_abs = -1.0
    for mask_k, lag_k in ordered:
        if int(mask_k.sum()) < min_pairs:
            continue
        val = float(prod[mask_k].mean())
        if abs(val) > best_abs:
            best_abs = abs(val)
            out[1] = val
            out[2] = lag_k

    prof_pos = [_mask_le(float(e)) for e in lag_edges]
    prof_neg = [_mask_ge(float(e)) for e in lag_edges]
    for j in range(n_lags):
        mn = prof_neg[j + 1] & ~prof_neg[j]
        if int(mn.sum()) >= min_pairs:
            out[3 + j] = float(prod[mn].mean())
        mp = prof_pos[j + 1] & ~prof_pos[j]
        if int(mp.sum()) >= min_pairs:
            out[3 + n_lags + j] = float(prod[mp].mean())
    del dt
    return out


def test_irregular_dcf_matches_brute_force_oracle_and_allows_unclipped():
    rng = np.random.default_rng(856)
    items = []
    for _ in range(3):
        t0 = np.sort(rng.uniform(0.0, 20.0, size=24))
        t1 = np.sort(rng.uniform(0.0, 20.0, size=22))
        t2 = np.sort(rng.uniform(0.0, 20.0, size=19))
        # Inject duplicate timestamps in channel 0 and unsorted rows overall.
        t0[5] = t0[4]
        v0 = np.sin(0.5 * t0) + 0.1 * rng.normal(size=t0.size)
        v1 = np.sin(0.5 * (t1 - 2.0)) + 0.1 * rng.normal(size=t1.size)
        v2 = np.cos(0.3 * t2) + 0.2 * rng.normal(size=t2.size)
        times = np.concatenate([t0, t1, t2])
        chs = ["a"] * t0.size + ["b"] * t1.size + ["c"] * t2.size
        vals = np.concatenate([v0, v1, v2])
        perm = rng.permutation(times.size)
        items.append(
            _make_frame(times[perm], [chs[i] for i in perm], vals[perm])
        )

    # Construct an item whose global-normalized DCF exceeds 1.0 in magnitude.
    spike = _make_frame(
        [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0],
        ["a", "a", "a", "a", "b", "b", "b", "b"],
        [10.0, 10.0, -1.0, -1.0, 10.0, 10.0, -1.0, -1.0],
    )
    items.append(spike)
    enc = lazy_time.CrossChannel(n_lags=4, min_pairs=2).fit(items)
    assert enc.channels_ == ("a", "b", "c")
    assert enc.n_channels_ == 3
    assert enc.time_unit_ == "numeric"
    assert enc.gradient_kind == "barrier"
    assert "forward(values, times, mask)" in enc.barrier_reason
    names = list(enc.get_feature_names_out())
    assert len(names) == (2 * 4 + 3) * 3 + 2 * 3 + 1
    assert names[-1] == "time_crosschannel_span"
    with pytest.warns(lazy_warnings.LazyWarning, match="unobserved"):
        got = enc.transform(items)
    n_steps = enc.lag_grid_.size // 2
    per_pair = 2 * 4 + 3
    for row_idx, frame in enumerate(items[:3]):
        parsed = lazy._time_irregular.parse_irregular(
            frame, channels=enc.channels_
        )
        for p_idx, (a, b) in enumerate([(0, 1), (0, 2), (1, 2)]):
            ma, mb = parsed.mask[a], parsed.mask[b]
            expected = _brute_force_dcf(
                parsed.times[a, ma],
                parsed.values[a, ma],
                parsed.times[b, mb],
                parsed.values[b, mb],
                enc.lag_step_,
                n_steps,
                enc.lag_edges_,
                2,
            )
            np.testing.assert_allclose(
                got[row_idx, p_idx * per_pair : (p_idx + 1) * per_pair],
                expected,
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )
        assert got[row_idx, -1] == pytest.approx(parsed.span)

    # Confirm unclipped global DCF can exceed [-1, 1] when variance clusters.
    unclipped = _make_frame(
        [0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        ["a"] * 5 + ["b"] * 5,
        [4.0, 4.0, -2.0, -2.0, -2.0, 4.0, 4.0, -2.0, -2.0, -2.0],
    )
    enc_u = lazy_time.CrossChannel(
        n_lags=2, lag_range=(0.5, 3.0), min_pairs=2
    ).fit([unclipped])
    row_u = enc_u.transform([unclipped])[0]
    assert row_u[0] > 1.0


def test_staggered_delay_recovery_and_tie_breaking():
    # Zero shared timestamps between channel g and channel r; localized pulses
    # recover +2.0 and -2.0 cleanly without periodic aliasing.
    t_g = np.linspace(0.0, 30.0, 61)
    t_r = np.linspace(0.25, 30.25, 61)
    pulse_g = np.exp(-0.5 * ((t_g - 15.0) / 1.5) ** 2)
    f_pos = _make_frame(
        np.concatenate([t_g, t_r]),
        ["g"] * t_g.size + ["r"] * t_r.size,
        np.concatenate([pulse_g, np.exp(-0.5 * ((t_r - 17.0) / 1.5) ** 2)]),
    )
    f_neg = _make_frame(
        np.concatenate([t_g, t_r]),
        ["g"] * t_g.size + ["r"] * t_r.size,
        np.concatenate([pulse_g, np.exp(-0.5 * ((t_r - 13.0) / 1.5) ** 2)]),
    )
    enc = lazy_time.CrossChannel(lag_range=(0.5, 5.0)).fit([f_pos, f_neg])
    out = enc.transform([f_pos, f_neg])
    names = list(enc.get_feature_names_out())
    lag_col = names.index("time_crosschannel_pair0_1_xcorr_lag")
    peak_col = names.index("time_crosschannel_pair0_1_xcorr_peak")
    assert out[0, lag_col] == pytest.approx(2.0)
    assert out[0, peak_col] > 0.9
    assert out[1, lag_col] == pytest.approx(-2.0)
    assert out[1, peak_col] > 0.9

    # Exact symmetric tie between +1.0 and -1.0 breaks to positive lag.
    tie = _make_frame(
        [0.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 4.0],
        ["g"] * 4 + ["r"] * 4,
        [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
    )
    enc_t = lazy_time.CrossChannel(
        n_lags=2, lag_range=(1.0, 2.0), min_pairs=2
    ).fit([tie])
    row_t = enc_t.transform([tie])[0]
    assert row_t[2] > 0.0


def test_swap_symmetry_including_exact_edge_ties():
    t_a = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    t_b = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
    v_a = np.array([1.0, -2.0, 0.5, 3.0, -1.0, 0.2])
    v_b = np.array([-0.5, 1.2, 2.1, -1.3, 0.7, -0.9])
    ab = _make_frame(
        np.concatenate([t_a, t_b]),
        ["a"] * 6 + ["b"] * 6,
        np.concatenate([v_a, v_b]),
    )
    ba = _make_frame(
        np.concatenate([t_a, t_b]),
        ["b"] * 6 + ["a"] * 6,
        np.concatenate([v_a, v_b]),
    )
    enc = lazy_time.CrossChannel(
        n_lags=3, lag_range=(1.0, 4.0), min_pairs=2
    ).fit([ab])
    out_ab = enc.transform([ab])[0]
    out_ba = enc.transform([ba])[0]
    # corr0 and xcorr_peak match; xcorr_lag negates; dcf_neg <-> dcf_pos swap.
    np.testing.assert_allclose(out_ab[0], out_ba[0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(out_ab[1], out_ba[1], rtol=0, atol=1e-14)
    assert out_ab[2] == -out_ba[2]
    np.testing.assert_allclose(out_ab[3:6], out_ba[6:9], rtol=0, atol=1e-14)
    np.testing.assert_allclose(out_ab[6:9], out_ba[3:6], rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    ("n", "step"),
    [(11, 1.0), (15, 0.3), (21, 1.0 / 3.0), (33, 0.1)],
)
def test_grid_sizes_and_outputs_are_shift_invariant(n, step):
    rng = np.random.default_rng(100 + n)
    base_t = np.arange(n, dtype=np.float64) * step
    v0 = rng.normal(size=n)
    v1 = rng.normal(size=n)
    ref_enc = None
    ref_out = None
    for offset in (0.0, 0.7, 1e3, 1e6 + 0.1):
        t = base_t + offset
        frame = _make_frame(
            np.concatenate([t, t]),
            ["a"] * n + ["b"] * n,
            np.concatenate([v0, v1]),
        )
        enc = lazy_time.CrossChannel().fit([frame])
        out = enc.transform([frame])
        if ref_enc is None:
            ref_enc = enc
            ref_out = out
        else:
            assert enc.lag_grid_.shape == ref_enc.lag_grid_.shape
            np.testing.assert_allclose(
                enc.lag_step_, ref_enc.lag_step_, rtol=1e-9, atol=0
            )
            np.testing.assert_allclose(
                enc.lag_edges_, ref_enc.lag_edges_, rtol=1e-9, atol=0
            )
            np.testing.assert_allclose(
                out, ref_out, rtol=1e-9, atol=1e-9, equal_nan=True
            )


def test_regular_grid_corr0_parity_and_resample_pipeline_unchanged():
    rng = np.random.default_rng(857)
    arr = rng.normal(size=(24, 2))
    t = np.arange(24, dtype=np.float64)
    irr = _make_frame(
        np.concatenate([t, t]),
        ["a"] * 24 + ["b"] * 24,
        np.concatenate([arr[:, 0], arr[:, 1]]),
    )
    reg_enc = lazy_time.CrossChannel().fit([arr])
    irr_enc = lazy_time.CrossChannel().fit([irr])
    reg_out = reg_enc.transform([arr])[0]
    irr_out = irr_enc.transform([irr])[0]
    reg_names = list(reg_enc.get_feature_names_out())
    irr_names = list(irr_enc.get_feature_names_out())
    np.testing.assert_allclose(
        irr_out[irr_names.index("time_crosschannel_pair0_1_corr0")],
        reg_out[reg_names.index("time_crosschannel_pair0_1_corr0")],
        rtol=0,
        atol=1e-13,
    )
    for ch in (0, 1):
        for stat in ("mean", "scale"):
            col = f"time_crosschannel_channel{ch}_{stat}"
            np.testing.assert_allclose(
                irr_out[irr_names.index(col)],
                reg_out[reg_names.index(col)],
                rtol=0,
                atol=1e-13,
            )
    assert reg_enc.gradient_kind == "differentiable"
    assert reg_enc.barrier_reason == ""

    pipe = pipeline.make_pipeline(
        lazy_time.Resample(step=1.0), lazy_time.CrossChannel()
    )
    pipe_out = pipe.fit_transform([irr])
    assert pipe_out.shape == (1, len(reg_names))
    assert np.isfinite(pipe_out).all()


def test_undefined_entries_constant_channels_and_single_channel_warning():
    rng = np.random.default_rng(858)
    t_a = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    v_a = rng.normal(size=5)
    # Channel b constant -> pair NaN, b mean/scale finite (scale=0).
    const_item = _make_frame(
        np.concatenate([t_a, t_a]),
        ["a"] * 5 + ["b"] * 5,
        np.concatenate([v_a, np.full(5, 3.0)]),
    )
    # Channel b 1-point -> pair NaN, b mean finite, scale=0.
    one_pt = _make_frame(
        np.concatenate([t_a, [2.0]]),
        ["a"] * 5 + ["b"],
        np.concatenate([v_a, [7.0]]),
    )
    # Channel b unobserved -> LazyWarning, pair + b stats NaN.
    unobs = _make_frame(t_a, ["a"] * 5, v_a)
    # Zero overlap inside lag grid with min_pairs=2 -> corr0/peak/lag/bins NaN.
    sparse_pair = _make_frame(
        [0.0, 1.0, 100.0, 101.0],
        ["a", "a", "b", "b"],
        [1.0, 2.0, 3.0, 5.0],
    )
    # Defined zero correlation stays 0.0 (not NaN).
    zero_corr = _make_frame(
        [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0],
        ["a"] * 4 + ["b"] * 4,
        [1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
    )
    enc = lazy_time.CrossChannel(
        n_lags=2, lag_range=(1.0, 3.0), min_pairs=2
    ).fit([const_item, one_pt, unobs, sparse_pair, zero_corr])
    with pytest.warns(lazy_warnings.LazyWarning, match="unobserved"):
        out = enc.transform([const_item, one_pt, unobs, sparse_pair, zero_corr])
    per_pair = 2 * 2 + 3
    # Constant channel pair NaN, mean/scale finite.
    assert np.isnan(out[0, :per_pair]).all()
    assert np.isfinite(out[0, per_pair:]).all()
    assert out[0, per_pair + 2] == 3.0 and out[0, per_pair + 3] == 0.0
    # 1-point channel pair NaN, mean=7, scale=0.
    assert np.isnan(out[1, :per_pair]).all()
    assert out[1, per_pair + 2] == 7.0 and out[1, per_pair + 3] == 0.0
    # Unobserved channel pair + stats NaN, channel a finite.
    assert np.isnan(out[2, :per_pair]).all()
    assert np.isfinite(out[2, per_pair : per_pair + 2]).all()
    assert np.isnan(out[2, per_pair + 2 : per_pair + 4]).all()
    # Disjoint series -> all pair entries NaN, stats finite.
    assert np.isnan(out[3, :per_pair]).all()
    assert np.isfinite(out[3, per_pair:]).all()
    # Exact zero correlation stays 0.0.
    assert out[4, 0] == pytest.approx(0.0, abs=1e-14)

    # Single-channel irregular fit warns and yields [mean, scale, span].
    single = _make_frame([0.0, 1.0, 3.0], ["x", "x", "x"], [1.0, 2.0, 4.0])
    with pytest.warns(lazy_warnings.LazyWarning, match="n_channels=1"):
        enc_1 = lazy_time.CrossChannel().fit([single])
    assert list(enc_1.get_feature_names_out()) == [
        "time_crosschannel_mean",
        "time_crosschannel_scale",
        "time_crosschannel_span",
    ]
    out_1 = enc_1.transform([single])
    assert out_1.shape == (1, 3)
    assert out_1[0, 2] == pytest.approx(3.0)

    # All-missing irregular context requires lag_range and sets channels_=(0,).
    with pytest.raises(ValueError, match="pass lag_range explicitly"):
        lazy_time.CrossChannel().fit([None, _make_frame([], [], [])])
    with pytest.warns(lazy_warnings.LazyWarning, match="n_channels=1"):
        enc_empty = lazy_time.CrossChannel(lag_range=(1.0, 4.0)).fit([None])
    assert enc_empty.channels_ == (0,)
    assert enc_empty.time_unit_ == "numeric"


def test_validation_guards_datetime_units_and_set_params_without_refit():
    irr = _make_frame(
        [0.0, 1.0, 2.0, 0.5, 1.5, 2.5],
        ["a"] * 3 + ["b"] * 3,
        [1.0, 2.0, 3.0, 2.0, 1.0, 4.0],
    )
    reg = np.ones((8, 2))
    empty_irr = _make_frame([], [], [])

    # Regular rejects irregular-only parameters; irregular rejects n_octaves.
    for kwargs in (
        {"n_lags": 2},
        {"lag_range": (1.0, 2.0)},
        {"max_lag_bins": 16},
        {"min_pairs": 3},
    ):
        with pytest.raises(ValueError, match="apply only to irregular"):
            lazy_time.CrossChannel(**kwargs).fit([reg])
    with pytest.raises(ValueError, match="n_octaves applies only to regular"):
        lazy_time.CrossChannel(n_octaves=2).fit([irr])

    # Mixed layouts (including empty irregular frames) and bare DataFrame fail.
    for bad in ([reg, irr], [reg, empty_irr], irr):
        with pytest.raises(ValueError):
            lazy_time.CrossChannel().fit(bad)

    # Layout lock on transform and forward.
    enc_i = lazy_time.CrossChannel().fit([irr])
    with pytest.raises(ValueError, match="cannot transform a regular"):
        enc_i.transform([reg])
    enc_r = lazy_time.CrossChannel().fit([reg])
    with pytest.raises(ValueError, match="cannot transform irregular"):
        enc_r.transform([irr])

    # Datetime timestamps accept timedelta lag_range and reject numeric.
    base = pd.Timestamp("2024-01-01")
    dt_irr = _make_frame(
        [base + pd.Timedelta(seconds=s) for s in (0, 2, 4, 1, 3, 5)],
        ["a"] * 3 + ["b"] * 3,
        [1.0, 3.0, 2.0, 2.0, 1.0, 4.0],
    )
    with pytest.raises(ValueError, match="timedelta"):
        lazy_time.CrossChannel(lag_range=(1.0, 4.0)).fit([dt_irr])
    enc_dt = lazy_time.CrossChannel(
        lag_range=(pd.Timedelta("1s"), pd.Timedelta("4s"))
    ).fit([dt_irr])
    assert enc_dt.time_unit_ == "seconds"
    assert enc_dt.transform([dt_irr]).shape == (1, 16)
    with pytest.raises(ValueError, match="time unit"):
        enc_dt.transform([irr])

    # set_params(n_lags=...) / min_pairs=... without refit stays safe.
    names_before = list(enc_i.get_feature_names_out())
    out_before = enc_i.transform([irr])
    enc_i.set_params(n_lags=2, min_pairs=99)
    assert list(enc_i.get_feature_names_out()) == names_before
    np.testing.assert_array_equal(enc_i.transform([irr]), out_before)


def test_clone_pickle_legacy_unpickle_cache_overflow_and_tabularizer(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(859)
    items = []
    for _ in range(4):
        t = np.linspace(0.0, 10.0, 12)
        items.append(
            _make_frame(
                np.concatenate([t, t + 0.2]),
                ["a"] * 12 + ["b"] * 12,
                rng.normal(size=24),
            )
        )
    # Sparse + constant + unobserved items for cache-hit mask verification.
    const = _make_frame(
        [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        ["a"] * 3 + ["b"] * 3,
        [1.0, 2.0, 3.0, 5.0, 5.0, 5.0],
    )
    unobs = _make_frame([0.0, 1.0, 2.0], ["a"] * 3, [1.0, 2.0, 3.0])
    cache_dir = tmp_path / "cache"
    enc = lazy_time.CrossChannel(cache=cache_dir).fit(items)
    restored = pickle.loads(pickle.dumps(enc))
    cloned = sklearn_base.clone(enc)
    assert not hasattr(cloned, "channels_")

    calls = 0
    orig_encode = lazy_time.CrossChannel._encode

    def _spy(self, batch):
        nonlocal calls
        calls += 1
        return orig_encode(self, batch)

    monkeypatch.setattr(lazy_time.CrossChannel, "_encode", _spy)
    query = [*items[:2], const, unobs]
    with pytest.warns(lazy_warnings.LazyWarning, match="unobserved"):
        cold = enc.transform(query)
    assert calls >= 1
    calls_after_cold = calls
    with pytest.warns(lazy_warnings.LazyWarning, match="unobserved"):
        warm = restored.transform(query)
    assert calls == calls_after_cold
    np.testing.assert_array_equal(warm, cold)

    # Legacy 0.9 regular pickle without _from_regular still works.
    reg = np.arange(16, dtype=np.float64).reshape(8, 2)
    reg_enc = lazy_time.CrossChannel().fit([reg])
    legacy = copy.deepcopy(reg_enc)
    for attr in ("_from_regular", "_n_octaves_", "_n_lags_", "_min_pairs_"):
        legacy.__dict__.pop(attr, None)
    assert legacy.gradient_kind == "differentiable"
    np.testing.assert_array_equal(
        legacy.transform([reg]), reg_enc.transform([reg])
    )

    # Overflowing 1e308 inside constant/unobserved rows raises in _checked.
    overflow_const = _make_frame(
        [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        ["a"] * 3 + ["b"] * 3,
        [1e308, 1e308, 1e308, 1.0, 2.0, 3.0],
    )
    overflow_unobs = _make_frame(
        [0.0, 1.0, 2.0], ["a"] * 3, [1e308, 1e308, 1e308]
    )
    for bad in (overflow_const, overflow_unobs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", lazy_warnings.LazyWarning)
            with pytest.raises(ValueError):
                enc.transform([bad])

    # Tabularizer integration (passthrough and reduction).
    frame = pd.DataFrame({"lc": items, "z": rng.normal(size=len(items))})
    tab_pass = lazy.Tabularizer(
        {"lc": lazy_time.CrossChannel()}, n_columns=None, remainder="drop"
    )
    out_pass = tab_pass.fit_transform(frame)
    assert out_pass.shape == (4, 16)
    tab_red = lazy.Tabularizer(
        {"lc": lazy_time.CrossChannel()}, n_columns=3, remainder="drop"
    )
    out_red = tab_red.fit_transform(frame)
    assert out_red.shape == (4, 3)

    # Unfitted forward raises NotFittedError.
    torch = pytest.importorskip("torch")
    with pytest.raises(exceptions.NotFittedError):
        lazy_time.CrossChannel().forward(
            torch.zeros((1, 2, 4)),
            torch.zeros((1, 2, 4)),
            torch.ones((1, 2, 4), dtype=torch.bool),
        )


def test_forward_matches_transform_jacobians_and_zero_nan_gradients():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(860)
    # Row 0: active shifted channels with offset; row 1: constant channel 1.
    t0_a = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]) + 1e4
    t0_b = np.array([0.4, 1.4, 2.4, 3.4, 4.4, 5.4]) + 1e4
    v0_a = rng.normal(size=6)
    v0_b = np.roll(v0_a, 1) + 0.2 * rng.normal(size=6)
    t1 = np.array([0.0, 1.0, 2.0, 3.0, np.nan, np.nan])
    v1_a = np.array([1.0, 2.0, 4.0, 3.0, np.nan, np.nan])
    v1_b = np.array([5.0, 5.0, 5.0, 5.0, np.nan, np.nan])
    f0 = _make_frame(
        np.concatenate([t0_a, t0_b]),
        ["a"] * 6 + ["b"] * 6,
        np.concatenate([v0_a, v0_b]),
    )
    f1 = _make_frame(
        np.concatenate([t1[:4], t1[:4]]),
        ["a"] * 4 + ["b"] * 4,
        np.concatenate([v1_a[:4], v1_b[:4]]),
    )
    enc = lazy_time.CrossChannel(
        n_lags=2, lag_range=(0.5, 4.0), min_pairs=2
    ).fit([f0, f1])
    expected = enc.transform([f0, f1])

    vals = np.stack([np.stack([v0_a, v0_b]), np.stack([v1_a, v1_b])])
    times = np.stack([np.stack([t0_a, t0_b]), np.stack([t1, t1])])
    mask = np.isfinite(vals)
    v_t = torch.tensor(vals, dtype=torch.float64, requires_grad=True)
    t_t = torch.tensor(times, dtype=torch.float64, requires_grad=True)
    m_t = torch.tensor(mask, dtype=torch.bool)
    got_t = enc.forward(v_t, t_t, m_t)
    np.testing.assert_allclose(
        got_t.detach().numpy(), expected, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # Zero gradient on times, xcorr_lag (col 2), span (last col), and masked.
    for col in (2, expected.shape[1] - 1):
        grad_v, grad_t = torch.autograd.grad(
            got_t[0, col], (v_t, t_t), retain_graph=True, allow_unused=True
        )
        assert grad_v is None or (grad_v == 0.0).all()
        assert grad_t is None

    # Central finite-difference Jacobian on every finite differentiable col.
    h = 1e-6
    for col in range(expected.shape[1]):
        if col in (2, expected.shape[1] - 1) or not np.isfinite(
            expected[0, col]
        ):
            continue
        grad_v = torch.autograd.grad(got_t[0, col], v_t, retain_graph=True)[0]
        assert torch.isfinite(grad_v).all()
        for ch in (0, 1):
            for idx in (0, 3):
                vp = vals.copy()
                vm = vals.copy()
                vp[0, ch, idx] += h
                vm[0, ch, idx] -= h
                with torch.no_grad():
                    fp = enc.forward(
                        torch.tensor(vp, dtype=torch.float64),
                        t_t.detach(),
                        m_t,
                    )[0, col].item()
                    fm = enc.forward(
                        torch.tensor(vm, dtype=torch.float64),
                        t_t.detach(),
                        m_t,
                    )[0, col].item()
                fd = (fp - fm) / (2.0 * h)
                np.testing.assert_allclose(
                    grad_v[0, ch, idx].item(), fd, rtol=1e-5, atol=1e-6
                )

    # Constant-channel row has finite zero grads on NaN pairs and masked cells.
    finite_sum = torch.where(torch.isfinite(got_t[1]), got_t[1], 0.0).sum()
    grad_c = torch.autograd.grad(finite_sum, v_t)[0]
    assert torch.isfinite(grad_c).all()
    assert (grad_c[1, :, 4:] == 0.0).all()
    assert (grad_c[1, 1, :4] == 0.25).all()


def test_cross_channel_drops_unknown_channels_once_with_invariant_outputs():
    clean_a = _make_frame(
        [10.0, 11.0, 12.0, 13.0, 10.2, 11.2, 12.2, 13.2],
        ["a"] * 4 + ["b"] * 4,
        [1.0, 3.0, 2.0, 5.0, 2.0, 4.0, 1.0, 6.0],
    )
    mixed_a = _make_frame(
        [0.0, 10.0, 11.0, 12.0, 13.0, 10.2, 11.2, 12.2, 13.2, 50.0],
        ["Capillary refill rate"]
        + ["a"] * 4
        + ["b"] * 4
        + ["Capillary refill rate"],
        [99.0, 1.0, 3.0, 2.0, 5.0, 2.0, 4.0, 1.0, 6.0, 100.0],
    )
    clean_b = _make_frame(
        [5.0, 6.0, 7.0, 8.0, 5.5, 6.5, 7.5, 8.5],
        ["a"] * 4 + ["b"] * 4,
        [2.0, 1.0, 4.0, 3.0, 1.0, 5.0, 2.0, 4.0],
    )
    mixed_b = _make_frame(
        [-3.0, 5.0, 6.0, 7.0, 8.0, 5.5, 6.5, 7.5, 8.5, 30.0],
        ["extra"] + ["a"] * 4 + ["b"] * 4 + ["extra"],
        [7.0, 2.0, 1.0, 4.0, 3.0, 1.0, 5.0, 2.0, 4.0, -7.0],
    )
    all_nan_unknown = _make_frame(
        [0.0, 1.0], ["Capillary refill rate", "a"], [np.nan, np.nan]
    )
    empty = _make_frame([], [], [])

    enc = lazy_time.CrossChannel().fit([clean_a, clean_b])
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

    only_unknown = _make_frame(
        [0.0, 1.0], ["a", "Capillary refill rate"], [np.nan, 2.0]
    )
    with warnings.catch_warnings(record=True) as caught_err:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="unknown channel"):
            enc.transform([mixed_a, only_unknown])
    assert not caught_err

    # Regular wide DataFrame channel-count mismatch still raises ValueError.
    wide_two = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0, 4.0], "b": [4.0, 3.0, 2.0, 1.0]}
    )
    wide_three = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [4.0, 3.0, 2.0, 1.0],
            "c": [1.0, 1.0, 2.0, 2.0],
        }
    )
    reg_enc = lazy_time.CrossChannel().fit([wide_two])
    with warnings.catch_warnings(record=True) as caught_reg:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="n_channels=2"):
            reg_enc.transform([wide_three])
    assert not caught_reg
