# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for :class:`lazy.time.Resample`."""

import datetime
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import exceptions as sklearn_exceptions

import lazy
from lazy import _time_irregular as irr
from lazy import augment
from lazy import time as lazy_time


def _frame(rows):
    return pd.DataFrame(rows, columns=["time", "channel", "value"])


def _central_jacobian(func, values, torch_mod, eps=1e-4):
    flat = values.detach().numpy().copy()
    out0 = func(values).detach().numpy()
    jac = np.zeros((out0.size, flat.size), dtype=np.float64)
    for idx in range(flat.size):
        plus = flat.copy()
        minus = flat.copy()
        plus.flat[idx] += eps
        minus.flat[idx] -= eps
        y_plus = func(torch_mod.tensor(plus, dtype=torch_mod.float64))
        y_minus = func(torch_mod.tensor(minus, dtype=torch_mod.float64))
        jac[:, idx] = (y_plus - y_minus).detach().numpy().reshape(-1) / (
            2.0 * eps
        )
    return jac


def test_resample_bin_averages_nearest_grid_points_and_keeps_empty_bins_nan():
    # t0 = 10.0; relative times are [0.0, 0.2, 0.5, 2.0] ("g") and [1.0] ("r").
    item = _frame(
        [
            (10.0, "g", 1.0),
            (10.2, "g", 3.0),
            (10.5, "g", 5.0),
            (12.0, "g", 9.0),
            (11.0, "r", 7.0),
        ]
    )
    resampler = lazy_time.Resample(method="bin", step=1.0).fit([item])
    assert resampler.channels_ == ("g", "r")
    assert resampler.n_channels_ == 2
    assert resampler.step_ == 1.0
    assert resampler.time_unit_ == "numeric"
    [out] = resampler.transform([item])
    assert out.shape == (3, 2)
    np.testing.assert_allclose(out[:, 0], [2.0, 5.0, 9.0], atol=1e-14)
    assert np.isnan(out[0, 1])
    assert out[1, 1] == pytest.approx(7.0, abs=1e-14)
    assert np.isnan(out[2, 1])


def test_resample_bin_leaves_empty_interior_bins_nan():
    gapped = _frame([(0.0, "g", 2.0), (3.0, "g", 8.0)])
    [gap_out] = lazy_time.Resample(method="bin", step=1.0).fit_transform(
        [gapped]
    )
    assert gap_out.shape == (4, 1)
    assert gap_out[0, 0] == pytest.approx(2.0)
    assert np.isnan(gap_out[1:3, 0]).all()
    assert gap_out[3, 0] == pytest.approx(8.0)


def test_resample_linear_handles_float_endpoint_and_no_extrapolation():
    # 0.3 / 0.1 = 2.9999999999999996 in float64; endpoint 0.3 must be kept.
    item = _frame(
        [
            (0.0, "g", 0.0),
            (0.3, "g", 3.0),
            (0.1, "r", 4.0),
            (0.2, "r", 6.0),
        ]
    )
    [out] = lazy_time.Resample(method="linear", step=0.1).fit_transform([item])
    assert out.shape == (4, 2)
    np.testing.assert_allclose(out[:, 0], [0.0, 1.0, 2.0, 3.0], atol=1e-13)
    assert np.isnan(out[0, 1])
    np.testing.assert_allclose(out[1:3, 1], [4.0, 6.0], atol=1e-13)
    assert np.isnan(out[3, 1])


def test_resample_linear_collapses_duplicate_times_and_single_point_channel():
    item = _frame(
        [
            (0.0, "a", 2.0),
            (0.0, "a", 4.0),
            (2.0, "a", 7.0),
            (1.0, "b", 5.0),
            (1.5, "c", 9.0),
        ]
    )
    resampler = lazy_time.Resample(method="linear", step=1.0).fit([item])
    [out] = resampler.transform([item])
    assert out.shape == (3, 3)
    np.testing.assert_allclose(out[:, 0], [3.0, 5.0, 7.0], atol=1e-14)
    assert np.isnan(out[0, 1])
    assert out[1, 1] == pytest.approx(5.0, abs=1e-14)
    assert np.isnan(out[2, 1])
    assert np.isnan(out[:, 2]).all()


def test_resample_default_step_uses_pooled_distinct_context_gaps():
    # Series 1 distinct times: [0, 1, 3] -> gaps [1.0, 2.0]
    # Series 2 distinct times: [0, 4, 8] -> gaps [4.0, 4.0] -> median 3.0.
    s1 = _frame(
        [
            (0.0, "g", 1.0),
            (1.0, "r", 2.0),
            (1.0, "g", 3.0),
            (3.0, "g", 4.0),
        ]
    )
    s2 = _frame([(10.0, "g", 5.0), (14.0, "r", 6.0), (18.0, "g", 7.0)])
    resampler = lazy_time.Resample(method="linear").fit([s1, None, s2])
    assert resampler.step_ == pytest.approx(3.0)

    q1 = _frame([(0.0, "g", 0.0), (6.0, "g", 6.0)])
    q2 = _frame([(0.0, "g", 10.0), (30.0, "g", 40.0)])
    [alone] = resampler.transform([q1])
    [batched, _] = resampler.transform([q1, q2])
    np.testing.assert_array_equal(alone, batched)


def test_resample_accepts_regular_arrays_and_wide_dataframes():
    arr_1d = np.array([np.nan, 10.0, 20.0, 30.0])
    arr_2d = np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
    wide_df = pd.DataFrame({"r": [7.0, 9.0], "g": [8.0, 10.0]})

    r1 = lazy_time.Resample(method="linear").fit([arr_1d])
    [out_1d] = r1.transform([arr_1d])
    np.testing.assert_allclose(out_1d, [[10.0], [20.0], [30.0]], atol=1e-14)

    r2 = lazy_time.Resample(method="linear").fit([arr_2d, wide_df])
    assert r2.channels_ == (0, 1)
    out_arr, out_wide = r2.transform([arr_2d, wide_df])
    np.testing.assert_allclose(out_arr, arr_2d, atol=1e-14)
    np.testing.assert_allclose(
        out_wide, wide_df.to_numpy(dtype=np.float64), atol=1e-14
    )


@pytest.mark.parametrize(
    "step",
    [
        pd.Timedelta(seconds=2),
        datetime.timedelta(seconds=2),
        np.timedelta64(2, "s"),
    ],
)
def test_resample_supports_datetime_and_timedelta_with_timedelta_step(step):
    base = pd.Timestamp("2026-01-01T00:00:00Z")
    dt_item = pd.DataFrame(
        {
            "time": pd.DatetimeIndex(
                [base, base + pd.Timedelta(seconds=4)]
            ).tz_convert("US/Eastern"),
            "channel": ["g", "g"],
            "value": [0.0, 4.0],
        }
    )
    td_item = pd.DataFrame(
        {
            "time": pd.to_timedelta([0, 4], unit="s"),
            "channel": ["g", "g"],
            "value": [2.0, 6.0],
        }
    )
    resampler = lazy_time.Resample(method="linear", step=step).fit(
        [dt_item, td_item]
    )
    assert resampler.time_unit_ == "seconds"
    assert resampler.step_ == pytest.approx(2.0)
    out_dt, out_td = resampler.transform([dt_item, td_item])
    np.testing.assert_allclose(out_dt[:, 0], [0.0, 2.0, 4.0], atol=1e-14)
    np.testing.assert_allclose(out_td[:, 0], [2.0, 4.0, 6.0], atol=1e-14)


def test_resample_infers_default_step_on_datetime_series():
    base = pd.Timestamp("2026-01-01T00:00:00Z")
    dt_item = pd.DataFrame(
        {
            "time": pd.DatetimeIndex(
                [
                    base,
                    base + pd.Timedelta(seconds=2),
                    base + pd.Timedelta(seconds=6),
                ]
            ),
            "channel": ["g", "g", "g"],
            "value": [0.0, 2.0, 6.0],
        }
    )
    resampler = lazy_time.Resample(method="bin").fit([dt_item])
    assert resampler.time_unit_ == "seconds"
    assert resampler.step_ == pytest.approx(3.0)
    [out] = resampler.transform([dt_item])
    np.testing.assert_allclose(out[:, 0], [0.0, 2.0, 6.0], atol=1e-14)


def test_resample_rejects_time_unit_mismatches():
    num_item = _frame([(0.0, "g", 1.0), (2.0, "g", 3.0)])
    dt_item = pd.DataFrame(
        {
            "time": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "channel": ["g", "g"],
            "value": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="timedelta step requires"):
        lazy_time.Resample(step=pd.Timedelta(seconds=1)).fit([num_item])
    with pytest.raises(ValueError, match="require a timedelta step"):
        lazy_time.Resample(step=1.0).fit([dt_item])
    with pytest.raises(ValueError, match="cannot mix"):
        lazy_time.Resample(step=1.0).fit([num_item, dt_item])

    fitted_num = lazy_time.Resample(step=1.0).fit([num_item])
    with pytest.raises(ValueError, match="does not match fitted"):
        fitted_num.transform([dt_item])

    fitted_sec = lazy_time.Resample(step=pd.Timedelta(days=1)).fit([dt_item])
    with pytest.raises(ValueError, match="does not match fitted"):
        fitted_sec.transform([num_item])


def test_an_all_missing_context_requires_an_explicit_step():
    missing_items = [None, _frame([]), np.full(3, np.nan)]
    with pytest.raises(ValueError, match="cannot infer resampling step"):
        lazy_time.Resample().fit(missing_items)

    all_missing_num = lazy_time.Resample(step=1.0).fit(missing_items)
    assert all_missing_num.channels_ == (0,)
    assert all_missing_num.step_ == 1.0
    assert all_missing_num.time_unit_ == "numeric"
    assert all_missing_num.transform([None, _frame([])]) == [None, None]

    all_missing_sec = lazy_time.Resample(step=pd.Timedelta("2s")).fit(
        missing_items
    )
    assert all_missing_sec.channels_ == (0,)
    assert all_missing_sec.step_ == 2.0
    assert all_missing_sec.time_unit_ == "seconds"
    assert all_missing_sec.transform([None, _frame([])]) == [None, None]


def test_fit_rejects_mixing_regular_arrays_and_irregular_frames():
    reg_arr = np.array([1.0, 2.0, 3.0])
    wide_df = pd.DataFrame({0: [1.0, 2.0, 3.0]})
    irr_df = _frame([(0.0, 0, 1.0), (2.0, 0, 3.0)])
    with pytest.raises(ValueError, match="cannot mix regular arrays"):
        lazy_time.Resample().fit([reg_arr, irr_df])
    with pytest.raises(ValueError, match="cannot mix regular arrays"):
        lazy_time.Resample(step=1.0).fit([reg_arr, irr_df])
    with pytest.raises(ValueError, match="cannot mix regular arrays"):
        lazy_time.Resample(step=1.0).fit([wide_df, irr_df])


def test_resample_zero_span_fit_rejected_and_transform_allowed():
    zero_span = _frame([(5.0, "g", 4.0), (5.0, "g", 6.0)])
    with pytest.raises(ValueError, match="two distinct timestamps"):
        lazy_time.Resample().fit([zero_span])

    multi = _frame([(0.0, "g", 1.0), (2.0, "g", 3.0), (1.0, "r", 5.0)])
    fitted = lazy_time.Resample(method="bin", step=1.0).fit([multi])
    [zero_out, missing_out] = fitted.transform([zero_span, None])
    assert missing_out is None
    assert zero_out.shape == (1, 2)
    assert zero_out[0, 0] == pytest.approx(5.0)
    assert np.isnan(zero_out[0, 1])


def test_resample_fit_rejects_mismatched_regular_channel_counts():
    one_ch = np.array([1.0, 2.0, 3.0])
    two_ch = np.array([[1.0, 4.0], [2.0, 5.0]])
    with pytest.raises(ValueError, match="expected channels.*got positional"):
        lazy_time.Resample(step=1.0).fit([one_ch, two_ch])

    fitted = lazy_time.Resample(step=1.0).fit([one_ch])
    with pytest.raises(
        ValueError,
        match=r"expected channels \(0,\), got positional \(0, 1\)",
    ):
        fitted.transform([two_ch])


def test_resample_transform_rejects_unknown_channel():
    fit_item = _frame([(0.0, "g", 1.0), (2.0, "g", 3.0)])
    query = _frame([(0.0, "r", 1.0)])
    fitted = lazy_time.Resample(step=1.0).fit([fit_item])
    with pytest.raises(ValueError, match="unknown channel"):
        fitted.transform([query])


def test_resample_enforces_max_length_exact_boundaries():
    bin_ok = _frame([(0.0, "g", 1.0), (9.4, "g", 2.0)])
    bin_bad = _frame([(0.0, "g", 1.0), (9.5, "g", 2.0)])
    bin_est = lazy_time.Resample(method="bin", step=1.0, max_length=10).fit(
        [bin_ok]
    )
    assert bin_est.transform([bin_ok])[0].shape == (10, 1)
    with pytest.raises(ValueError, match="max_length=10"):
        bin_est.transform([bin_bad])

    lin_ok = _frame([(0.0, "g", 1.0), (9.0, "g", 2.0)])
    lin_bad = _frame([(0.0, "g", 1.0), (10.0, "g", 2.0)])
    overflow = _frame([(0.0, "g", 1.0), (1e300, "g", 2.0)])
    lin_est = lazy_time.Resample(method="linear", step=1.0, max_length=10).fit(
        [lin_ok]
    )
    assert lin_est.transform([lin_ok])[0].shape == (10, 1)
    with pytest.raises(ValueError, match="max_length=10"):
        lazy_time.Resample(method="linear", step=1.0, max_length=10).fit(
            [lin_bad]
        )
    with pytest.raises(ValueError, match="max_length=10"):
        lin_est.transform([lin_bad])
    with pytest.raises(ValueError, match="max_length=10"):
        lin_est.transform([overflow])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "cubic"},
        {"step": 0.0},
        {"step": -1.0},
        {"step": np.nan},
        {"step": np.inf},
        {"step": 10**400},
        {"step": True},
        {"step": pd.NaT},
        {"step": pd.Timedelta(0)},
        {"step": pd.Timedelta("-1s")},
        {"step": "1s"},
        {"max_length": 0},
        {"max_length": True},
    ],
)
def test_resample_invalid_params_raise_value_error(kwargs):
    item = _frame([(0.0, "g", 1.0), (2.0, "g", 3.0)])
    with pytest.raises(ValueError):
        lazy_time.Resample(**kwargs).fit([item])


def test_resample_for_modality_rejects_non_time():
    with pytest.raises(ValueError, match="not 'image'"):
        lazy_time.Resample()._for_modality("image")


def test_resample_rejects_single_irregular_dataframe():
    item = _frame([(0.0, "g", 1.0), (2.0, "g", 3.0)])
    with pytest.raises(ValueError, match="single irregular DataFrame"):
        lazy_time.Resample().fit(item)
    fitted = lazy_time.Resample(step=1.0).fit([item])
    with pytest.raises(ValueError, match="single irregular DataFrame"):
        fitted.transform(item)


def test_a_failed_refit_leaves_the_resampler_unfitted():
    item = _frame([(0.0, "g", 1.0), (2.0, "g", 3.0)])
    fitted = lazy_time.Resample(method="linear", step=1.0).fit([item])
    with pytest.raises(ValueError, match="max_length"):
        fitted.set_params(max_length=1).fit([item])
    for attr in (
        "step_",
        "channels_",
        "n_channels_",
        "time_unit_",
        "_from_regular",
    ):
        assert not hasattr(fitted, attr)
    with pytest.raises(sklearn_exceptions.NotFittedError):
        fitted.transform([item])

    fitted = lazy_time.Resample(method="linear", step=1.0).fit([item])
    with pytest.raises(ValueError, match="method must be one of"):
        fitted.set_params(method="cubic").fit([item])
    for attr in (
        "step_",
        "channels_",
        "n_channels_",
        "time_unit_",
        "_from_regular",
    ):
        assert not hasattr(fitted, attr)


def test_clone_drops_fitted_state_and_pickle_preserves_transform_output():
    item = _frame([(0.0, "g", 1.0), (2.0, "g", 3.0)])
    fitted = lazy_time.Resample(method="linear", step=1.0).fit([item])
    cloned = sklearn_base.clone(fitted)
    assert cloned.get_params() == fitted.get_params()
    assert not hasattr(cloned, "step_")

    restored = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_array_equal(
        restored.transform([item])[0], fitted.transform([item])[0]
    )


@pytest.mark.parametrize("method", ["bin", "linear"])
def test_extreme_finite_values_stay_finite_without_overflow_in_transform(
    method,
):
    item = _frame([(0.0, "g", 1e308), (0.0, "g", 1e308), (1.0, "g", 1e308)])
    [out] = lazy_time.Resample(method=method, step=1.0).fit_transform([item])
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[:, 0], [1e308, 1e308], rtol=1e-14)


def test_resample_integrates_with_tabularizer_encoders_and_mask():
    rng = np.random.default_rng(7)
    series = []
    for i in range(6):
        t_g = np.sort(rng.uniform(0.0, 10.0, size=12))
        t_r = np.sort(rng.uniform(0.0, 10.0, size=10))
        series.append(
            pd.DataFrame(
                {
                    "time": np.concatenate([t_g, t_r]),
                    "channel": ["g"] * len(t_g) + ["r"] * len(t_r),
                    "value": np.concatenate(
                        [
                            np.sin(t_g + i * 0.2),
                            np.cos(t_r - i * 0.1),
                        ]
                    ),
                }
            )
        )
    frame = pd.DataFrame({"lc": series, "x": np.linspace(0.0, 1.0, 6)})
    y = np.linspace(1.0, 6.0, 6)

    cases = (
        ([lazy_time.Resample(), lazy_time.Statistics()], 26, False),
        (
            [lazy_time.Resample(method="linear"), lazy_time.CrossChannel()],
            11,
            False,
        ),
        (
            [
                lazy_time.Resample(method="linear"),
                augment.Mask(fraction=0.1, random_state=0),
                lazy_time.PowerSpectrum(n_octaves=3),
            ],
            12,
            True,
        ),
    )
    for steps, expected_width, with_mask in cases:
        tab = lazy.Tabularizer(
            columns={"lc": steps}, n_columns=None, table="keep"
        ).fit(frame, y)
        encoded = tab.transform(frame)
        lc_cols = [col for col in encoded.columns if col.startswith("lc__")]
        lc_block = encoded[lc_cols].to_numpy(dtype=np.float64)
        assert lc_block.shape == (6, expected_width)
        assert np.isfinite(lc_block).all()

        direct_items = sklearn_base.clone(steps[0]).fit_transform(frame["lc"])
        if with_mask:
            direct_items = (
                augment.Mask(fraction=0.1, random_state=0, modality="time")
                .fit(direct_items)
                .transform(direct_items)
            )
        direct_out = np.asarray(
            sklearn_base.clone(steps[-1]).fit_transform(direct_items),
            dtype=np.float64,
        )
        np.testing.assert_allclose(lc_block, direct_out, rtol=1e-12, atol=1e-12)


def test_resample_forward_enforces_max_length_and_overflow():
    torch = pytest.importorskip("torch")
    lin_est = lazy_time.Resample(method="linear", step=1.0, max_length=10).fit(
        [_frame([(0.0, "g", 1.0), (9.0, "g", 2.0)])]
    )
    vals = torch.tensor([[[1.0, 2.0]]], dtype=torch.float64)
    times = torch.tensor([[[0.0, 10.0]]], dtype=torch.float64)
    mask = torch.ones_like(vals, dtype=torch.bool)
    with pytest.raises(ValueError, match="max_length=10"):
        lin_est.forward(vals, times, mask)

    small_step = lazy_time.Resample(
        method="bin", step=1e-100, max_length=10
    ).fit([_frame([(0.0, "g", 1.0), (1e-100, "g", 2.0)])])
    bad_times = torch.tensor([[[0.0, 1e300]]], dtype=torch.float64)
    with pytest.raises(ValueError, match="max_length=10"):
        small_step.forward(vals, bad_times, mask)

    overflow_times = torch.tensor([[[-1e308, 1e308]]], dtype=torch.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="overflows float64"):
            lin_est.forward(vals, overflow_times, mask)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


@pytest.mark.parametrize("method", ["bin", "linear"])
def test_resample_forward_matches_transform_and_right_pads(method):
    torch = pytest.importorskip("torch")
    items = [
        _frame(
            [
                (10.0, "g", 1.0),
                (10.0, "g", 3.0),
                (10.3, "g", 5.0),
                (10.1, "r", 7.0),
            ]
        ),
        _frame([(0.0, "g", 2.0), (0.6, "g", 8.0)]),
        None,
    ]
    resampler = lazy_time.Resample(method=method, step=0.1).fit(items)
    expected = resampler.transform(items)
    max_len = max(arr.shape[0] for arr in expected if arr is not None)

    batch = irr.stack_irregular(items, channels=resampler.channels_)
    vals, times, mask = batch.as_tensors(dtype=torch.float64)
    got = resampler.forward(vals, times, mask)
    assert got.dtype == torch.float64
    assert got.shape == (3, max_len, 2)

    for row, exp in enumerate(expected):
        if exp is None:
            assert torch.isnan(got[row]).all()
            continue
        length = exp.shape[0]
        np.testing.assert_allclose(
            got[row, :length].numpy(), exp, atol=1e-13, equal_nan=True
        )
        assert torch.isnan(got[row, length:]).all()


def test_resample_forward_float32_values_with_float64_times_keeps_endpoint():
    torch = pytest.importorskip("torch")
    # float32(0.7) / 0.1 drops below 7.0 - 1e-12; float64 times keeps it.
    item = _frame([(0.0, "g", 0.0), (0.7, "g", 7.0)])
    resampler = lazy_time.Resample(method="linear", step=0.1).fit([item])
    [expected] = resampler.transform([item])
    batch = irr.stack_irregular([item], channels=resampler.channels_)
    vals32 = torch.as_tensor(batch.values, dtype=torch.float32)
    times64 = torch.as_tensor(batch.times, dtype=torch.float64)
    mask = torch.as_tensor(batch.mask, dtype=torch.bool)
    got32 = resampler.forward(vals32, times64, mask)
    assert got32.dtype == torch.float32
    assert got32.shape == (1, 8, 1)
    np.testing.assert_allclose(got32[0].numpy(), expected, atol=1e-6)


@pytest.mark.parametrize("method", ["bin", "linear"])
def test_forward_accumulates_low_precision_and_extreme_values_without_overflow(
    method,
):
    torch = pytest.importorskip("torch")
    resampler = lazy_time.Resample(method=method, step=1.0).fit(
        [_frame([(0.0, "g", 0.0), (1.0, "g", 1.0)])]
    )

    vals16 = torch.tensor([[[4e4, 4e4]]], dtype=torch.float16)
    times16 = torch.tensor([[[0.0, 0.0]]], dtype=torch.float64)
    mask16 = torch.ones_like(vals16, dtype=torch.bool)
    out16 = resampler.forward(vals16, times16, mask16)
    assert out16.dtype == torch.float16
    assert torch.isfinite(out16).all()
    assert out16.item() == pytest.approx(4e4, rel=1e-3)

    vals_bf16 = torch.ones((1, 1, 300), dtype=torch.bfloat16)
    times_bf16 = torch.zeros((1, 1, 300), dtype=torch.float64)
    mask_bf16 = torch.ones((1, 1, 300), dtype=torch.bool)
    out_bf16 = resampler.forward(vals_bf16, times_bf16, mask_bf16)
    assert out_bf16.dtype == torch.bfloat16
    assert out_bf16.item() == pytest.approx(1.0, abs=1e-6)

    vals64 = torch.tensor([[[1e308, 1e308, 1e308]]], dtype=torch.float64)
    times64 = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=torch.float64)
    mask64 = torch.ones_like(vals64, dtype=torch.bool)
    out64 = resampler.forward(vals64, times64, mask64)
    assert torch.isfinite(out64).all()
    np.testing.assert_allclose(out64[0, :, 0].numpy(), [1e308, 1e308])


@pytest.mark.parametrize("method", ["bin", "linear"])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_resample_forward_ignores_non_finite_values_when_mask_true(
    method, bad_val
):
    torch = pytest.importorskip("torch")
    item = _frame([(0.0, "g", 1.0), (1.0, "g", bad_val), (2.0, "g", 3.0)])
    resampler = lazy_time.Resample(method=method, step=1.0).fit([item])
    [expected] = resampler.transform([item])

    vals = torch.tensor(
        [[[1.0, bad_val, 3.0]]], dtype=torch.float64, requires_grad=True
    )
    times = torch.tensor([[[0.0, 1.0, 2.0]]], dtype=torch.float64)
    mask = torch.ones_like(vals, dtype=torch.bool)
    got = resampler.forward(vals, times, mask)
    np.testing.assert_allclose(
        got[0].detach().numpy(), expected, atol=1e-13, equal_nan=True
    )
    torch.nan_to_num(got, nan=0.0).sum().backward()
    assert torch.isfinite(vals.grad).all()
    assert vals.grad[0, 0, 1].item() == 0.0


def test_bin_midpoint_ties_follow_floating_point_division():
    torch = pytest.importorskip("torch")
    item_exact = _frame([(0.0, "g", 2.0), (0.5, "g", 5.0)])
    resampler = lazy_time.Resample(method="bin", step=1.0).fit([item_exact])
    [np_out] = resampler.transform([item_exact])
    np.testing.assert_allclose(np_out[:, 0], [2.0, 5.0], atol=1e-14)
    vals = torch.tensor([[[2.0, 5.0]]], dtype=torch.float64)
    times = torch.tensor([[[0.0, 0.5]]], dtype=torch.float64)
    mask = torch.ones_like(vals, dtype=torch.bool)
    got = resampler.forward(vals, times, mask)
    np.testing.assert_allclose(got[0, :, 0].numpy(), [2.0, 5.0], atol=1e-14)

    # 0.15 / 0.1 = 1.4999999999999998 in float64, so floor(t / step + 0.5) = 1.
    item_float = _frame([(0.0, "g", 2.0), (0.15, "g", 5.0)])
    r_float = lazy_time.Resample(method="bin", step=0.1).fit([item_float])
    [np_float] = r_float.transform([item_float])
    np.testing.assert_allclose(np_float[:, 0], [2.0, 5.0], atol=1e-14)
    got_float = r_float.forward(
        vals, torch.tensor([[[0.0, 0.15]]], dtype=torch.float64), mask
    )
    np.testing.assert_allclose(
        got_float[0, :, 0].numpy(), [2.0, 5.0], atol=1e-14
    )


def test_resample_forward_linear_single_point_off_grid_is_nan():
    torch = pytest.importorskip("torch")
    item = _frame([(0.0, "g", 1.0), (2.0, "g", 3.0), (1.5, "r", 9.0)])
    resampler = lazy_time.Resample(method="linear", step=1.0).fit([item])
    batch = irr.stack_irregular([item], channels=resampler.channels_)
    got = resampler.forward(*batch.as_tensors(dtype=torch.float64))
    assert torch.isnan(got[0, :, 1]).all()
    np.testing.assert_allclose(got[0, :, 0].numpy(), [1.0, 2.0, 3.0])


def test_resample_forward_unsorted_and_unshifted_matches_sorted():
    torch = pytest.importorskip("torch")
    resampler = lazy_time.Resample(method="linear", step=1.0).fit(
        [_frame([(0.0, "g", 0.0), (2.0, "g", 2.0)])]
    )
    vals_u = torch.tensor([[[4.0, 0.0, 2.0]]], dtype=torch.float64)
    times_u = torch.tensor([[[12.0, 10.0, 11.0]]], dtype=torch.float64)
    mask = torch.ones_like(vals_u, dtype=torch.bool)
    vals_s = torch.tensor([[[0.0, 2.0, 4.0]]], dtype=torch.float64)
    times_s = torch.tensor([[[0.0, 1.0, 2.0]]], dtype=torch.float64)
    np.testing.assert_array_equal(
        resampler.forward(vals_u, times_u, mask).numpy(),
        resampler.forward(vals_s, times_s, mask).numpy(),
    )


def test_forward_returns_zero_length_grids_for_empty_and_all_missing_batches():
    torch = pytest.importorskip("torch")
    resampler = lazy_time.Resample(method="linear", step=1.0).fit(
        [_frame([(0.0, "g", 0.0), (2.0, "g", 2.0)])]
    )
    empty = resampler.forward(
        torch.empty((0, 1, 3), dtype=torch.float64),
        torch.empty((0, 1, 3), dtype=torch.float64),
        torch.empty((0, 1, 3), dtype=torch.bool),
    )
    assert empty.shape == (0, 0, 1)

    all_missing = resampler.forward(
        torch.full((2, 1, 3), float("nan"), dtype=torch.float64),
        torch.full((2, 1, 3), float("nan"), dtype=torch.float64),
        torch.zeros((2, 1, 3), dtype=torch.bool),
    )
    assert all_missing.shape == (2, 0, 1)


def test_resample_forward_regular_2d_and_3d_match_transform():
    torch = pytest.importorskip("torch")
    r1 = lazy_time.Resample(method="linear", step=1.0).fit(
        [np.array([1.0, 2.0, 3.0])]
    )
    reg2d = torch.tensor([[float("nan"), 1.0, 3.0]], dtype=torch.float64)
    got2d = r1.forward(reg2d)
    [exp2d] = r1.transform([reg2d[0].numpy()])
    np.testing.assert_allclose(got2d[0].numpy(), exp2d, atol=1e-13)

    arr3d = np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
    r2 = lazy_time.Resample(method="linear", step=0.5).fit([arr3d])
    got3d = r2.forward(torch.tensor(arr3d[np.newaxis], dtype=torch.float64))
    [exp3d] = r2.transform([arr3d])
    np.testing.assert_allclose(got3d[0].numpy(), exp3d, atol=1e-13)


@pytest.mark.parametrize("method", ["bin", "linear"])
def test_resample_forward_irregular_jacobian_matches_finite_diff(method):
    torch = pytest.importorskip("torch")
    resampler = lazy_time.Resample(method=method, step=1.0).fit(
        [
            _frame(
                [
                    (0.0, "g", 0.0),
                    (2.0, "g", 2.0),
                    (0.4, "r", 1.0),
                    (2.0, "r", 3.0),
                ]
            )
        ]
    )
    vals = torch.tensor(
        [
            [
                [1.0, 2.0, 5.0, float("nan")],
                [3.0, 7.0, float("nan"), float("nan")],
            ]
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    times = torch.tensor(
        [
            [
                [0.0, 0.0, 2.0, float("nan")],
                [0.4, 2.0, float("nan"), float("nan")],
            ]
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    mask = torch.tensor(
        [[[True, True, True, False], [True, True, False, False]]],
        dtype=torch.bool,
    )

    out = resampler.forward(vals, times, mask)
    finite_idx = torch.isfinite(out)
    jac_ad = []
    for flat_idx in torch.nonzero(finite_idx.reshape(-1), as_tuple=True)[
        0
    ].tolist():
        vals.grad = None
        times.grad = None
        out_run = resampler.forward(vals, times, mask).reshape(-1)
        out_run[flat_idx].backward()
        assert times.grad is None
        assert torch.isfinite(vals.grad).all()
        assert (vals.grad[~mask] == 0.0).all()
        jac_ad.append(vals.grad.detach().numpy().reshape(-1).copy())
    jac_ad = np.asarray(jac_ad)

    def _masked_finite(v):
        return resampler.forward(v, times.detach(), mask).reshape(-1)[
            finite_idx.reshape(-1)
        ]

    jac_fd = _central_jacobian(_masked_finite, vals.detach(), torch, eps=1e-4)
    np.testing.assert_allclose(jac_ad, jac_fd, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("method", ["bin", "linear"])
def test_resample_forward_regular_2d_and_3d_jacobian_matches_finite_diff(
    method,
):
    torch = pytest.importorskip("torch")
    r2d = lazy_time.Resample(method=method, step=0.5).fit(
        [np.array([1.0, 2.0, 3.0])]
    )
    x2d = torch.tensor([[1.0, 2.5, 4.0]], dtype=torch.float64)
    out2d = r2d.forward(x2d)
    fin2d = torch.isfinite(out2d).reshape(-1)
    jac_ad_2d = []
    for flat_idx in torch.nonzero(fin2d, as_tuple=True)[0].tolist():
        x_var = x2d.clone().requires_grad_(True)
        r2d.forward(x_var).reshape(-1)[flat_idx].backward()
        jac_ad_2d.append(x_var.grad.detach().numpy().reshape(-1))
    jac_fd_2d = _central_jacobian(
        lambda v: r2d.forward(v).reshape(-1)[fin2d], x2d, torch, eps=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(jac_ad_2d), jac_fd_2d, atol=1e-10, rtol=1e-10
    )

    arr3d = np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
    r3d = lazy_time.Resample(method=method, step=0.5).fit([arr3d])
    x3d = torch.tensor(arr3d[np.newaxis], dtype=torch.float64)
    out3d = r3d.forward(x3d)
    fin3d = torch.isfinite(out3d).reshape(-1)
    jac_ad_3d = []
    for flat_idx in torch.nonzero(fin3d, as_tuple=True)[0].tolist():
        x_var = x3d.clone().requires_grad_(True)
        r3d.forward(x_var).reshape(-1)[flat_idx].backward()
        jac_ad_3d.append(x_var.grad.detach().numpy().reshape(-1))
    jac_fd_3d = _central_jacobian(
        lambda v: r3d.forward(v).reshape(-1)[fin3d], x3d, torch, eps=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(jac_ad_3d), jac_fd_3d, atol=1e-10, rtol=1e-10
    )


def test_forward_rejects_invalid_tensor_types_shapes_channels_and_units():
    torch = pytest.importorskip("torch")
    resampler = lazy_time.Resample(method="linear", step=1.0).fit(
        [_frame([(0.0, "g", 0.0), (2.0, "g", 2.0)])]
    )
    vals = torch.tensor([[[0.0, 1.0]]], dtype=torch.float64)
    times = torch.tensor([[[0.0, 1.0]]], dtype=torch.float64)
    mask = torch.ones_like(vals, dtype=torch.bool)

    with pytest.raises(ValueError, match="torch tensor"):
        resampler.forward(np.zeros((1, 2)))
    with pytest.raises(ValueError, match="int64"):
        resampler.forward(torch.zeros((1, 2), dtype=torch.int64))
    with pytest.raises(ValueError, match="both times and mask"):
        resampler.forward(vals, times, None)
    with pytest.raises(ValueError, match="list"):
        resampler.forward(vals, [0.0, 1.0], mask)
    with pytest.raises(ValueError, match="list"):
        resampler.forward(vals, times, [True, True])
    with pytest.raises(ValueError, match="int64"):
        resampler.forward(vals, times.to(torch.int64), mask)
    with pytest.raises(ValueError, match="float64"):
        resampler.forward(vals, times, mask.to(torch.float64))
    with pytest.raises(ValueError, match="shape"):
        resampler.forward(torch.zeros((2,), dtype=torch.float64))
    with pytest.raises(ValueError, match="shape"):
        resampler.forward(
            torch.zeros((1, 2), dtype=torch.float64),
            torch.zeros((1, 2), dtype=torch.float64),
            torch.ones((1, 2), dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="matching shapes"):
        resampler.forward(vals, times[:, :, :1], mask)
    with pytest.raises(ValueError, match="expected 1 channel"):
        resampler.forward(torch.zeros((1, 3, 2), dtype=torch.float64))
    with pytest.raises(ValueError, match="expected 1 channel"):
        resampler.forward(
            torch.zeros((1, 2, 2), dtype=torch.float64),
            torch.zeros((1, 2, 2), dtype=torch.float64),
            torch.ones((1, 2, 2), dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="must be finite"):
        resampler.forward(
            vals,
            torch.tensor([[[0.0, float("inf")]]], dtype=torch.float64),
            mask,
        )

    dt_item = pd.DataFrame(
        {
            "time": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "channel": ["g", "g"],
            "value": [1.0, 2.0],
        }
    )
    dt_resampler = lazy_time.Resample(step=pd.Timedelta(days=1)).fit([dt_item])
    with pytest.raises(ValueError, match="does not match fitted"):
        dt_resampler.forward(torch.tensor([[1.0, 2.0]], dtype=torch.float64))


def test_regular_resample_statistics_forward_matches_finite_diff():
    torch = pytest.importorskip("torch")
    reg_rows = [np.array([1.0, 2.5, 3.0, 5.0]) + i for i in range(6)]
    reg_frame = pd.DataFrame({"lc": reg_rows})
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    reg_tab = lazy.Tabularizer(
        columns={
            "lc": [lazy_time.Resample(method="linear"), lazy_time.Statistics()]
        }
    ).fit(reg_frame, y)
    resampler, stats = reg_tab.augmentations_["lc"][0], reg_tab.encoders_["lc"]
    x = torch.tensor(np.stack(reg_rows[0:1]), dtype=torch.float64)
    out = stats.forward(resampler.forward(x)).reshape(-1)
    jac_ad = []
    for idx in range(out.numel()):
        x_var = x.clone().requires_grad_(True)
        stats.forward(resampler.forward(x_var)).reshape(-1)[idx].backward()
        jac_ad.append(x_var.grad.detach().numpy().reshape(-1))
    jac_fd = _central_jacobian(
        lambda v: stats.forward(resampler.forward(v)).reshape(-1),
        x,
        torch,
        eps=1e-6,
    )
    np.testing.assert_allclose(np.asarray(jac_ad), jac_fd, atol=1e-7, rtol=1e-7)


def test_regular_fitted_resample_refuses_irregular_in_transform_and_forward():
    torch = pytest.importorskip("torch")
    reg = np.array([1.0, 2.0, 3.0])
    irr = _frame([(0.0, 0, 1.0), (1.0, 0, 2.0)])
    unfitted = lazy_time.Resample(step=1.0)
    assert unfitted.gradient_kind == "differentiable"
    assert unfitted.barrier_reason == ""

    fitted = unfitted.fit([reg])
    assert fitted.gradient_kind == "differentiable"
    assert fitted.barrier_reason == ""
    [ok, missing, empty] = fitted.transform(
        [reg, None, pd.DataFrame(columns=["time", "channel", "value"])]
    )
    np.testing.assert_array_equal(ok, [[1.0], [2.0], [3.0]])
    assert missing is None
    assert empty is None

    with pytest.raises(ValueError, match="fitted on regular time series"):
        fitted.transform([irr])
    # All-NaN irregular frame is a missing series under the unified rule.
    assert fitted.transform(
        [pd.DataFrame({"time": [0.0], "channel": ["g"], "value": [np.nan]})]
    ) == [None]
    with pytest.raises(ValueError, match="fitted on regular time series"):
        fitted.forward(
            torch.tensor([[[1.0, 2.0]]], dtype=torch.float64),
            torch.tensor([[[0.0, 1.0]]], dtype=torch.float64),
            torch.ones((1, 1, 2), dtype=torch.bool),
        )


def test_irregular_fitted_resample_refuses_regular_in_transform_and_forward():
    torch = pytest.importorskip("torch")
    irr = _frame([(0.0, 0, 1.0), (1.0, 0, 2.0)])
    reg = np.array([1.0, 2.0, 3.0])
    wide = pd.DataFrame({0: [1.0, 2.0, 3.0]})

    fitted = lazy_time.Resample(step=1.0).fit([irr])
    assert fitted.gradient_kind == "barrier"
    for term in ("(values, times, mask)", "loco", "permutation", "shapley"):
        assert term in fitted.barrier_reason
    [ok, missing, nan_arr] = fitted.transform(
        [irr, None, np.array([np.nan, np.nan])]
    )
    np.testing.assert_array_equal(ok, [[1.0], [2.0]])
    assert missing is None
    assert nan_arr is None

    with pytest.raises(ValueError, match="fitted on irregular long DataFrames"):
        fitted.transform([reg])
    with pytest.raises(ValueError, match="fitted on irregular long DataFrames"):
        fitted.transform([wide])
    with pytest.raises(ValueError, match="fitted on irregular long DataFrames"):
        fitted.forward(torch.tensor([[1.0, 2.0]], dtype=torch.float64))


def test_all_missing_explicit_step_fit_accepts_regular_and_irregular():
    torch = pytest.importorskip("torch")
    fitted = lazy_time.Resample(step=1.0).fit([None, np.array([np.nan])])
    assert fitted.gradient_kind == "differentiable"
    assert fitted.barrier_reason == ""
    [reg_out] = fitted.transform([np.array([1.0, 2.0])])
    [irr_out] = fitted.transform([_frame([(0.0, 0, 1.0), (1.0, 0, 2.0)])])
    np.testing.assert_array_equal(reg_out, irr_out)
    fwd_reg = fitted.forward(torch.tensor([[1.0, 2.0]], dtype=torch.float64))
    fwd_irr = fitted.forward(
        torch.tensor([[[1.0, 2.0]]], dtype=torch.float64),
        torch.tensor([[[0.0, 1.0]]], dtype=torch.float64),
        torch.ones((1, 1, 2), dtype=torch.bool),
    )
    np.testing.assert_array_equal(fwd_reg.numpy(), fwd_irr.numpy())


@pytest.mark.parametrize("method", ["bin", "linear"])
def test_resample_drops_unknown_channels_once_without_shifting_t0_or_span(
    method,
):
    train = [
        _frame([(0.0, "g", 1.0), (2.0, "g", 3.0), (1.0, "r", 5.0)]),
        _frame([(0.0, "g", 2.0), (1.0, "r", 4.0), (3.0, "r", 6.0)]),
    ]
    clean_a = _frame([(10.0, "g", 2.0), (12.0, "g", 6.0), (14.0, "r", 8.0)])
    mixed_a = _frame(
        [
            (0.0, "Capillary refill rate", 99.0),
            (10.0, "g", 2.0),
            (12.0, "g", 6.0),
            (14.0, "r", 8.0),
            (30.0, "Capillary refill rate", 100.0),
        ]
    )
    clean_b = _frame([(5.0, "g", 1.0), (8.0, "r", 5.0)])
    mixed_b = _frame(
        [
            (-2.0, "extra", 42.0),
            (5.0, "g", 1.0),
            (8.0, "r", 5.0),
            (19.0, "extra", 43.0),
        ]
    )
    all_nan_unknown = _frame(
        [(0.0, "Capillary refill rate", np.nan), (1.0, "g", np.nan)]
    )
    empty = _frame([])
    fitted = lazy_time.Resample(method=method, step=1.0).fit(train)

    expected_out, expected_spans = fitted._transform_with_spans(
        [clean_a, clean_b, None, empty, all_nan_unknown]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got_out, got_spans = fitted._transform_with_spans(
            [mixed_a, mixed_b, None, empty, all_nan_unknown]
        )

    assert len(caught) == 1
    assert caught[0].category is lazy.LazyWarning
    assert caught[0].filename == __file__
    msg = str(caught[0].message)
    assert "Capillary refill rate" in msg
    assert "extra" in msg
    assert "2 of 5" in msg
    assert got_out[2] is None and got_out[3] is None and got_out[4] is None
    np.testing.assert_array_equal(got_spans, expected_spans)
    for got_row, exp_row in zip(got_out[:2], expected_out[:2], strict=True):
        np.testing.assert_array_equal(got_row, exp_row)

    # Known channel present only with NaN + unknown finite raises ValueError.
    only_unknown = _frame(
        [(0.0, "g", np.nan), (1.0, "Capillary refill rate", 2.0)]
    )
    with warnings.catch_warnings(record=True) as caught_err:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="unknown channel"):
            fitted.transform([mixed_a, only_unknown])
    assert not caught_err

    # Datetime timestamps keep t0 and span invariant in seconds.
    base = pd.Timestamp("2026-01-01T00:00:00Z")
    dt_clean = pd.DataFrame(
        {
            "time": [
                base + pd.Timedelta(seconds=10),
                base + pd.Timedelta(seconds=12),
            ],
            "channel": ["g", "g"],
            "value": [1.0, 3.0],
        }
    )
    dt_mixed = pd.DataFrame(
        {
            "time": [
                base,
                base + pd.Timedelta(seconds=10),
                base + pd.Timedelta(seconds=12),
                base + pd.Timedelta(seconds=40),
            ],
            "channel": [
                "Capillary refill rate",
                "g",
                "g",
                "Capillary refill rate",
            ],
            "value": [9.0, 1.0, 3.0, 9.0],
        }
    )
    dt_fit = lazy_time.Resample(method=method, step=pd.Timedelta("1s")).fit(
        [dt_clean]
    )
    dt_exp, dt_exp_spans = dt_fit._transform_with_spans([dt_clean])
    with pytest.warns(lazy.LazyWarning, match="Capillary refill rate"):
        dt_got, dt_got_spans = dt_fit._transform_with_spans([dt_mixed])
    np.testing.assert_array_equal(dt_got_spans, dt_exp_spans)
    np.testing.assert_array_equal(dt_got[0], dt_exp[0])

    # Regular wide DataFrame channel-count mismatch still raises ValueError.
    wide_one = pd.DataFrame({"g": [1.0, 2.0, 3.0]})
    wide_two = pd.DataFrame({"g": [1.0, 2.0, 3.0], "r": [4.0, 5.0, 6.0]})
    wide_fit = lazy_time.Resample(method=method, step=1.0).fit([wide_one])
    with warnings.catch_warnings(record=True) as caught_wide:
        warnings.simplefilter("always")
        with pytest.raises(
            ValueError,
            match=r"expected channels \(0,\), got positional \(0, 1\)",
        ):
            wide_fit.transform([wide_two])
    assert not caught_wide
