# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for internal irregular long-DataFrame time-series representation."""

import warnings

import numpy as np
import pandas as pd
import pytest

import lazy
from lazy import _time_irregular as irr


def _numeric_frame(rows):
    return pd.DataFrame(rows, columns=["time", "channel", "value"])


def test_parse_irregular_sorts_each_channel_and_computes_span():
    frame = _numeric_frame(
        [
            (10.0, "r", 3.0),
            (2.0, "g", 1.0),
            (4.0, "g", 2.0),
            (4.0, "g", 2.5),
        ]
    )
    series = irr.parse_irregular(frame)
    assert series.channels == ("g", "r")
    assert series.time_unit == "numeric"
    assert series.span == pytest.approx(8.0)
    assert series.values.shape == (2, 3)
    assert series.times.shape == (2, 3)
    assert series.mask.tolist() == [
        [True, True, True],
        [True, False, False],
    ]
    np.testing.assert_allclose(series.times[0], [0.0, 2.0, 2.0])
    np.testing.assert_allclose(series.values[0], [1.0, 2.0, 2.5])
    assert series.times[1, 0] == pytest.approx(8.0)
    assert series.values[1, 0] == pytest.approx(3.0)
    assert np.isnan(series.values[1, 1:]).all()
    assert np.isnan(series.times[1, 1:]).all()


def test_parse_irregular_does_not_mutate_input_dataframe():
    frame = pd.DataFrame(
        {
            "time": [3.0, 1.0, 2.0],
            "channel": pd.Categorical(
                ["r", "g", "g"], categories=["g", "r", "i"]
            ),
            "value": [30.0, 10.0, 20.0],
        }
    )
    snap = frame.copy(deep=True)
    series = irr.parse_irregular(frame)
    series.values[0, 0] = -999.0
    assert frame.equals(snap)


def test_parse_irregular_drops_non_finite_values_and_sets_t0():
    frame = _numeric_frame(
        [
            (0.0, "g", np.nan),
            (1.0, "r", np.inf),
            (1.5, "r", -np.inf),
            (2.0, "g", 10.0),
            (6.0, "r", 20.0),
        ]
    )
    series = irr.parse_irregular(frame)
    assert series.span == pytest.approx(4.0)
    assert series.times[0, 0] == pytest.approx(0.0)
    assert series.values[0, 0] == pytest.approx(10.0)
    assert series.times[1, 0] == pytest.approx(4.0)
    assert series.values[1, 0] == pytest.approx(20.0)


def test_parse_irregular_preserves_input_order_for_duplicate_timestamps():
    times = [5.0] + [1.0] * 20 + [0.0]
    vals = np.arange(22, dtype=float)
    expected = np.concatenate([[21.0], np.arange(1.0, 21.0), [0.0]])
    frame = pd.DataFrame({"time": times, "channel": ["g"] * 22, "value": vals})
    series_num = irr.parse_irregular(frame)
    assert series_num.time_unit == "numeric"
    np.testing.assert_array_equal(series_num.values[0], expected)
    np.testing.assert_array_equal(
        series_num.times[0], np.array([0.0] + [1.0] * 20 + [5.0])
    )

    base = pd.Timestamp("2026-01-01T00:00:00Z")
    dt_times = [base + pd.Timedelta(seconds=t) for t in times]
    dt_frame = pd.DataFrame(
        {"time": dt_times, "channel": ["g"] * 22, "value": vals}
    )
    series_dt = irr.parse_irregular(dt_frame)
    assert series_dt.time_unit == "seconds"
    np.testing.assert_array_equal(series_dt.values[0], expected)
    np.testing.assert_allclose(
        series_dt.times[0], np.array([0.0] + [1.0] * 20 + [5.0]), atol=1e-12
    )


def test_parse_irregular_converts_tz_aware_datetimes_to_utc_seconds():
    t0 = pd.Timestamp("2026-06-01T12:00:00.000000100Z")
    t1 = pd.Timestamp("2026-06-01T12:00:00.000000350Z")
    t2 = pd.Timestamp("2026-06-01T12:00:01.000000100Z")
    frame = pd.DataFrame(
        {
            "time": pd.DatetimeIndex([t1, t0, t2]).tz_convert("US/Eastern"),
            "channel": ["g", "g", "r"],
            "value": [2.0, 1.0, 3.0],
        }
    )
    series = irr.parse_irregular(frame)
    assert series.time_unit == "seconds"
    assert series.times[0, 0] == 0.0
    assert series.times[0, 1] == pytest.approx(2.5e-7, rel=1e-12, abs=1e-15)
    assert series.times[1, 0] == pytest.approx(1.0, rel=1e-12, abs=1e-15)
    assert series.span == pytest.approx(1.0, rel=1e-12, abs=1e-15)


def test_parse_irregular_sorts_sub_ulp_datetime_offsets_accurately():
    base = pd.Timestamp("2026-01-01T00:00:00Z").as_unit("ns")
    frame = pd.DataFrame(
        {
            "time": pd.DatetimeIndex(
                [
                    base,
                    base + pd.Timedelta(days=110, nanoseconds=2),
                    base + pd.Timedelta(days=110, nanoseconds=1),
                ]
            ).as_unit("ns"),
            "channel": ["g", "g", "g"],
            "value": [0.0, 2.0, 1.0],
        }
    )
    np.testing.assert_allclose(
        irr.parse_irregular(frame).values[0], [0.0, 1.0, 2.0]
    )


def test_parse_irregular_preserves_large_int64_offsets():
    int_df = pd.DataFrame(
        {
            "time": pd.Series(
                [1_700_000_000_000_000_100, 1_700_000_000_000_000_000],
                dtype=np.int64,
            ),
            "channel": ["g", "g"],
            "value": [2.0, 1.0],
        }
    )
    series = irr.parse_irregular(int_df)
    np.testing.assert_array_equal(series.times[0], [0.0, 100.0])
    np.testing.assert_array_equal(series.values[0], [1.0, 2.0])
    assert series.span == 100.0


def test_parse_irregular_rejects_datetime_ns_span_overflow():
    frame = pd.DataFrame(
        {
            "time": pd.to_datetime(["1700-01-01", "2200-01-01"]).as_unit("ns"),
            "channel": ["g", "g"],
            "value": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="time.*overflows int64"):
        irr.parse_irregular(frame)


def test_parse_irregular_rejects_float64_span_overflow():
    frame = _numeric_frame([(-1e308, "g", 1.0), (1e308, "g", 2.0)])
    with pytest.raises(ValueError, match="time.*overflows float64"):
        irr.parse_irregular(frame)


def test_parse_irregular_rejects_int64_span_overflow():
    frame = pd.DataFrame(
        {
            "time": pd.Series(
                [np.iinfo(np.int64).min + 10, np.iinfo(np.int64).max - 10],
                dtype=np.int64,
            ),
            "channel": ["g", "g"],
            "value": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="time.*overflows int64"):
        irr.parse_irregular(frame)


def test_parse_irregular_reads_uint64_times_as_float64():
    frame = pd.DataFrame(
        {
            "time": pd.Series([0, 2**63], dtype=np.uint64),
            "channel": ["g", "g"],
            "value": [1.0, 2.0],
        }
    )
    series = irr.parse_irregular(frame)
    assert series.times.dtype == np.float64
    np.testing.assert_array_equal(series.times[0], [0.0, float(2**63)])
    assert series.span == float(2**63)


def test_parse_irregular_rejects_mixed_timezone_object_times():
    frame = pd.DataFrame(
        {
            "time": pd.Series(
                [
                    pd.Timestamp("2026-01-01T00:00:00Z"),
                    pd.Timestamp("2026-01-01T00:00:00-05:00"),
                ],
                dtype=object,
            ),
            "channel": ["g", "g"],
            "value": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="one time zone"):
        irr.parse_irregular(frame)


def test_parse_irregular_converts_timedelta_times_to_relative_seconds():
    frame = pd.DataFrame(
        {
            "time": pd.to_timedelta([2500, 500, 1500], unit="ms"),
            "channel": ["r", "g", "g"],
            "value": [3.0, 1.0, 2.0],
        }
    )
    series = irr.parse_irregular(frame)
    assert series.time_unit == "seconds"
    assert series.span == pytest.approx(2.0)
    np.testing.assert_allclose(series.times[0], [0.0, 1.0])
    assert series.times[1, 0] == pytest.approx(2.0)
    np.testing.assert_allclose(series.values[0], [1.0, 2.0])
    assert series.values[1, 0] == pytest.approx(3.0)


def test_parse_irregular_handles_single_observation_with_zero_span():
    series = irr.parse_irregular(_numeric_frame([(5.0, "r", 4.0)]))
    assert series.span == 0.0
    assert series.channels == ("r",)
    assert series.values.shape == (1, 1)
    assert series.times[0, 0] == 0.0


def test_parse_irregular_pads_missing_channels_from_explicit_vocabulary():
    frame = _numeric_frame([(5.0, "r", 4.0)])
    expanded = irr.parse_irregular(frame, channels=["g", "r", "i"])
    assert expanded.channels == ("g", "r", "i")
    assert expanded.values.shape == (3, 1)
    assert expanded.mask.tolist() == [[False], [True], [False]]
    assert np.isnan(expanded.values[0, 0])
    assert expanded.values[1, 0] == 4.0


def test_parse_irregular_supports_nullable_pandas_dtypes():
    nullable = pd.DataFrame(
        {
            "time": pd.Series([10, 12, 11], dtype="Int64"),
            "channel": pd.Series(["g", "g", "r"], dtype="string"),
            "value": pd.Series([1.0, pd.NA, 3.0], dtype="Float64"),
        }
    )
    series = irr.parse_irregular(nullable)
    assert series.channels == ("g", "r")
    assert series.span == 1.0
    all_na = nullable.assign(value=pd.Series([pd.NA] * 3, dtype="Float64"))
    assert irr.is_missing_series(all_na) is True


def test_parse_irregular_rejects_unknown_channel_against_vocabulary():
    frame = _numeric_frame([(5.0, "r", 4.0)])
    with pytest.raises(ValueError, match="channel.*'r'"):
        irr.parse_irregular(frame, channels=["g", "i"])


@pytest.mark.parametrize(
    ("bad_channels", "pattern"),
    [
        ([], "empty"),
        (["g", "g"], "duplicate.*'g'"),
        ("gr", "str"),
        ([np.nan, np.nan], "missing"),
    ],
)
def test_parse_irregular_rejects_invalid_channel_vocabulary(
    bad_channels, pattern
):
    frame = _numeric_frame([(5.0, "r", 4.0)])
    with pytest.raises(ValueError, match=pattern):
        irr.parse_irregular(frame, channels=bad_channels)


@pytest.mark.parametrize(
    ("bad_frame", "pattern"),
    [
        (pd.DataFrame({"time": [1.0], "value": [2.0]}), "missing.*'channel'"),
        (
            pd.DataFrame(
                {
                    "time": [1.0],
                    "channel": ["g"],
                    "value": [2.0],
                    "error": [0.1],
                }
            ),
            "unexpected.*'error'",
        ),
        (
            pd.DataFrame([[1.0, 2.0, 3.0]], columns=["time", "time", "value"]),
            "duplicate.*'time'",
        ),
    ],
)
def test_validate_irregular_frame_rejects_bad_columns(bad_frame, pattern):
    with pytest.raises(ValueError, match=pattern):
        irr.validate_irregular_frame(bad_frame)


def test_is_missing_series_detects_empty_and_all_nan_irregular_frames():
    assert irr.is_missing_series(_numeric_frame([])) is True
    assert (
        irr.is_missing_series(
            _numeric_frame([(1.0, "g", np.nan), (2.0, "r", np.inf)])
        )
        is True
    )
    assert irr.is_missing_series(_numeric_frame([(1.0, "g", 2.0)])) is False


def test_is_missing_series_rejects_malformed_empty_irregular_frames():
    bad_empty_time = pd.DataFrame(
        {
            "time": pd.Series([], dtype=bool),
            "channel": pd.Series([], dtype="string"),
            "value": pd.Series([], dtype=np.float64),
        }
    )
    with pytest.raises(ValueError, match="time.*boolean"):
        irr.is_missing_series(bad_empty_time)

    bad_empty_value = pd.DataFrame(
        {
            "time": pd.Series([], dtype=np.float64),
            "channel": pd.Series([], dtype="string"),
            "value": pd.Series([], dtype="string"),
        }
    )
    with pytest.raises(ValueError, match="value"):
        irr.is_missing_series(bad_empty_value)


@pytest.mark.parametrize(
    ("column", "bad_series", "pattern"),
    [
        ("time", pd.Series([True, False], dtype=bool), "time.*boolean"),
        ("time", pd.Series([1.0, np.nan]), "time.*finite"),
        ("time", pd.Series([1.0, np.inf]), "time.*finite"),
        ("time", pd.Series([pd.Timestamp("2026-01-01"), pd.NaT]), "time.*NaT"),
        ("time", pd.Series([pd.Timedelta("1s"), pd.NaT]), "time.*NaT"),
        ("time", pd.Series(["a", "b"], dtype=object), "time.*real numbers"),
        ("time", pd.Series([1.0, True], dtype=object), "time.*real numbers"),
        ("time", pd.Series([1 + 2j, 3 + 4j]), "time.*complex"),
        ("value", pd.Series([True, False], dtype=bool), "value.*boolean"),
        ("value", pd.Series(["x", "y"], dtype=object), "value.*real numbers"),
        (
            "value",
            pd.Series([1.0, False], dtype=object),
            "value.*real numbers",
        ),
        (
            "value",
            pd.Series([1.0, np.array([1.0, 2.0])], dtype=object),
            "value.*real numbers",
        ),
        ("value", pd.Series([1 + 2j, 3 + 4j]), "value.*complex"),
        ("channel", pd.Series(["g", None], dtype=object), "channel.*missing"),
        (
            "channel",
            pd.Series([["g"], ["r"]], dtype=object),
            "channel.*hashable",
        ),
    ],
)
def test_malformed_irregular_column_raises_error_naming_column(
    column, bad_series, pattern
):
    data = {
        "time": pd.Series([1.0, 2.0]),
        "channel": pd.Series(["g", "r"]),
        "value": pd.Series([np.nan, np.nan]),
    }
    data[column] = bad_series
    with pytest.raises(ValueError, match=pattern):
        irr.is_missing_series(pd.DataFrame(data))


def test_parse_irregular_rejects_incomparable_channel_labels():
    mixed = _numeric_frame([(1.0, "g", 1.0), (2.0, 1, 2.0)])
    with pytest.raises(ValueError, match="channel.*comparable"):
        irr.parse_irregular(mixed)


def test_irregular_predicates_ignore_wide_dataframes():
    wide_multi = pd.DataFrame({"g": [1.0, 2.0], "r": [3.0, 4.0]})
    wide_single = pd.DataFrame({"value": [1.0, 2.0]})
    assert not irr.looks_like_irregular_frame(wide_multi)
    assert not irr.looks_like_irregular_frame(wide_single)
    assert irr.looks_like_irregular_frame(
        pd.DataFrame({"time": [1.0], "value": [2.0]})
    )


def test_from_regular_converts_1d_array_with_leading_nans():
    one_d = np.array([np.nan, 2.0, np.nan, 4.0, np.nan])
    series = irr.from_regular(one_d)
    assert series.channels == (0,)
    assert series.time_unit == "numeric"
    assert series.span == pytest.approx(2.0)
    assert series.mask.tolist() == [[False, True, False, True, False]]
    np.testing.assert_allclose(series.times[0, [1, 3]], [0.0, 2.0])
    np.testing.assert_allclose(series.values[0, [1, 3]], [2.0, 4.0])
    assert np.isnan(series.times[0, [0, 2, 4]]).all()


def test_from_regular_converts_2d_array_with_positional_channels():
    two_d = np.array([[1.0, 4.0], [2.0, np.nan], [3.0, 6.0]])
    series = irr.from_regular(two_d)
    assert series.channels == (0, 1)
    np.testing.assert_allclose(series.values[0], [1.0, 2.0, 3.0])


def test_from_regular_keeps_wide_dataframe_positional_order():
    wide = pd.DataFrame({"r": [1.0, 2.0, 3.0], "g": [4.0, np.nan, 6.0]})
    series = irr.from_regular(wide)
    assert series.channels == (0, 1)
    assert series.span == pytest.approx(2.0)
    np.testing.assert_allclose(series.values[0], [1.0, 2.0, 3.0])
    assert series.values[1, 0] == pytest.approx(4.0)
    assert not series.mask[1, 1]


def test_from_regular_rejects_all_nan_series():
    with pytest.raises(ValueError, match="no finite value"):
        irr.from_regular(np.full(4, np.nan))


def test_from_regular_rejects_3d_array():
    with pytest.raises(ValueError, match="shape"):
        irr.from_regular(np.zeros((2, 2, 2)))


@pytest.mark.parametrize(
    "bad_channels",
    [
        ("r", "g"),
        (0, 1, 2),
        (1, 0),
        (False, True),
    ],
)
def test_from_regular_rejects_named_or_mismatched_channels(bad_channels):
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="expected channels.*got positional"):
        irr.from_regular(arr, channels=bad_channels)


def test_infer_channels_returns_sorted_union_across_items():
    item_a = _numeric_frame([(1.0, "r", 1.0)])
    item_b = _numeric_frame([(2.0, "g", 2.0), (3.0, "i", 3.0)])
    assert irr.infer_channels([item_a, None, item_b]) == ("g", "i", "r")


def test_infer_channels_returns_zero_channel_when_all_items_missing():
    assert irr.infer_channels([None, _numeric_frame([])]) == (0,)
    assert irr.infer_channels(
        [pd.DataFrame({"r": [np.nan], "g": [np.nan]})]
    ) == (0,)


def test_stack_irregular_gives_identical_rows_alone_and_in_a_batch():
    item_a = _numeric_frame([(1.0, "r", 5.0), (3.0, "g", 2.0)])
    item_b = _numeric_frame(
        [(0.0, "g", 1.0), (1.0, "g", 2.0), (2.0, "g", 3.0), (4.0, "i", 9.0)]
    )
    vocab = ("g", "r", "i")
    alone = irr.stack_irregular([item_a], channels=vocab)
    batched = irr.stack_irregular([item_a, item_b, None], channels=vocab)

    assert alone.channels == vocab
    assert batched.channels == vocab
    assert alone.values.shape == (1, 3, 1)
    assert batched.values.shape == (3, 3, 3)

    np.testing.assert_array_equal(batched.values[0, :, :1], alone.values[0])
    np.testing.assert_array_equal(batched.times[0, :, :1], alone.times[0])
    np.testing.assert_array_equal(batched.mask[0, :, :1], alone.mask[0])
    assert batched.spans[0] == alone.spans[0]
    assert not batched.mask[0, :, 1:].any()
    assert not batched.mask[2].any()
    assert np.isnan(batched.values[2]).all()
    assert np.isnan(batched.times[2]).all()
    assert np.isnan(batched.spans[2])


def test_stack_irregular_mixes_arrays_and_wide_frames_in_positional_order():
    arr = np.array([[1.0, 4.0], [2.0, 5.0]])
    wide_rg = pd.DataFrame({"r": [10.0, 20.0], "g": [100.0, 200.0]})
    batch = irr.stack_irregular([arr, wide_rg], channels=(0, 1))
    assert batch.channels == (0, 1)
    np.testing.assert_array_equal(batch.values[0, 0], [1.0, 2.0])
    np.testing.assert_array_equal(batch.values[0, 1], [4.0, 5.0])
    np.testing.assert_array_equal(batch.values[1, 0], [10.0, 20.0])
    np.testing.assert_array_equal(batch.values[1, 1], [100.0, 200.0])


def test_stack_irregular_returns_zero_row_batch_for_empty_items():
    empty = irr.stack_irregular([], channels=("g", "r"))
    assert empty.values.shape == (0, 2, 0)
    assert empty.mask.shape == (0, 2, 0)
    assert empty.spans.shape == (0,)
    assert empty.time_unit == "numeric"


def test_stack_irregular_returns_all_missing_batch_with_nan_spans():
    missing = irr.stack_irregular([None, _numeric_frame([])], channels=("g",))
    assert missing.values.shape == (2, 1, 0)
    assert missing.mask.shape == (2, 1, 0)
    assert np.isnan(missing.spans).all()


def test_stack_irregular_validates_malformed_items_alongside_missing_items():
    item_a = _numeric_frame([(1.0, "g", 1.0)])
    malformed = pd.DataFrame({"time": [1.0], "value": [2.0]})
    with pytest.raises(ValueError, match="missing.*'channel'"):
        irr.stack_irregular([None, malformed], channels=("g",))

    dt_item = pd.DataFrame(
        {
            "time": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "channel": ["g", "g"],
            "value": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="time"):
        irr.stack_irregular([item_a, None, dt_item], channels=("g",))
    with pytest.raises(ValueError, match="unknown channel"):
        irr.stack_irregular([item_a, None], channels=("r",))


def test_irregular_batch_as_tensors_returns_float64_and_bool_tensors():
    torch = pytest.importorskip("torch")
    item_a = _numeric_frame([(1.0, "g", 1.0), (3.0, "r", 2.0)])
    batch = irr.stack_irregular([item_a], channels=("g", "r"))
    values_t, times_t, mask_t = batch.as_tensors()
    assert values_t.shape == (1, 2, 1)
    assert times_t.shape == (1, 2, 1)
    assert mask_t.shape == (1, 2, 1)
    assert values_t.dtype == torch.float64
    assert times_t.dtype == torch.float64
    assert mask_t.dtype == torch.bool

    for bad_dtype in (torch.int64, torch.bool, torch.complex128):
        with pytest.raises(ValueError, match="floating-point"):
            batch.as_tensors(dtype=bad_dtype)


def test_parse_irregular_drops_unknown_channels_before_t0_and_span():
    clean = _numeric_frame(
        [(10.0, "g", 1.0), (12.0, "g", 2.0), (16.0, "i", 4.0)]
    )
    mixed = _numeric_frame(
        [
            (-1e308, "Capillary refill rate", 9.0),
            (10.0, "g", 1.0),
            (12.0, "g", 2.0),
            (16.0, "i", 4.0),
            (1e308, "extra", -3.0),
        ]
    )
    expected = irr.parse_irregular(clean, channels=("g", "i"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = irr.parse_irregular(mixed, channels=("g", "i"))

    assert len(caught) == 1
    assert caught[0].category is lazy.LazyWarning
    assert caught[0].filename == __file__
    msg = str(caught[0].message)
    assert "Capillary refill rate" in msg
    assert "extra" in msg
    assert "1 of 1" in msg
    assert got.channels == expected.channels
    assert got.span == expected.span == pytest.approx(6.0)
    np.testing.assert_array_equal(got.values, expected.values)
    np.testing.assert_array_equal(got.times, expected.times)
    np.testing.assert_array_equal(got.mask, expected.mask)


def test_parse_irregular_errors_when_only_unknown_channels_are_finite():
    known_nan_only = _numeric_frame(
        [
            (0.0, "g", np.nan),
            (1.0, "i", np.inf),
            (2.0, "Capillary refill rate", 1.5),
        ]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="Capillary refill rate"):
            irr.parse_irregular(known_nan_only, channels=("g", "i"))
    assert not caught


def test_parse_irregular_ignores_nan_in_unknown_channel_without_warning():
    frame = _numeric_frame(
        [(0.0, "Capillary refill rate", np.nan), (5.0, "g", 2.0)]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        series = irr.parse_irregular(frame, channels=("g", "i"))
    assert not caught
    assert series.span == 0.0
    assert series.times[0, 0] == 0.0
    assert series.values[0, 0] == 2.0


def test_parse_optional_item_collects_unknown_without_warning():
    frame = _numeric_frame(
        [(-5.0, "extra", 1.0), (2.0, "g", 3.0), (4.0, "g", 5.0)]
    )
    collected: list[tuple[str, ...]] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        series = irr.parse_optional_item(
            frame, channels=("g",), dropped_unknown=collected
        )
    assert not caught
    assert collected == [("'extra'",)]
    assert series is not None
    assert series.span == pytest.approx(2.0)

    with pytest.warns(lazy.LazyWarning, match="extra"):
        direct = irr.parse_optional_item(frame, channels=("g",))
    assert direct is not None
    np.testing.assert_array_equal(direct.values, series.values)


def test_stack_irregular_warns_once_and_preserves_missing_and_errors():
    clean_a = _numeric_frame([(10.0, "g", 1.0), (14.0, "r", 3.0)])
    mixed_a = _numeric_frame(
        [
            (0.0, "Capillary refill rate", 7.0),
            (10.0, "g", 1.0),
            (14.0, "r", 3.0),
            (50.0, "Capillary refill rate", 8.0),
        ]
    )
    clean_b = _numeric_frame([(2.0, "g", 4.0), (5.0, "g", 6.0)])
    mixed_b = _numeric_frame(
        [(-3.0, "extra", 9.0), (2.0, "g", 4.0), (5.0, "g", 6.0)]
    )
    all_nan_unknown = _numeric_frame(
        [(1.0, "Capillary refill rate", np.nan), (2.0, "g", np.nan)]
    )
    empty = _numeric_frame([])

    expected = irr.stack_irregular(
        [clean_a, clean_b, None, empty, all_nan_unknown], channels=("g", "r")
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = irr.stack_irregular(
            [mixed_a, mixed_b, None, empty, all_nan_unknown],
            channels=("g", "r"),
        )
    assert len(caught) == 1
    assert caught[0].category is lazy.LazyWarning
    assert caught[0].filename == __file__
    msg = str(caught[0].message)
    assert "Capillary refill rate" in msg
    assert "extra" in msg
    assert "2 of 5" in msg
    np.testing.assert_array_equal(got.values, expected.values)
    np.testing.assert_array_equal(got.times, expected.times)
    np.testing.assert_array_equal(got.mask, expected.mask)
    np.testing.assert_array_equal(got.spans, expected.spans)

    # All-missing items with unknown channels stay missing without warning.
    with warnings.catch_warnings(record=True) as caught_miss:
        warnings.simplefilter("always")
        missing_batch = irr.stack_irregular(
            [None, empty, all_nan_unknown], channels=("g", "r")
        )
    assert not caught_miss
    assert not missing_batch.mask.any()
    assert np.isnan(missing_batch.spans).all()

    # No premature warning if a later row fails validation (time unit or ch).
    dt_item = pd.DataFrame(
        {
            "time": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "channel": ["g", "g"],
            "value": [1.0, 2.0],
        }
    )
    with warnings.catch_warnings(record=True) as caught_err:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="time"):
            irr.stack_irregular([mixed_a, dt_item], channels=("g", "r"))
    assert not caught_err

    only_unknown = _numeric_frame(
        [(0.0, "g", np.nan), (1.0, "Capillary refill rate", 2.0)]
    )
    with warnings.catch_warnings(record=True) as caught_err2:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="unknown channel"):
            irr.stack_irregular([mixed_a, only_unknown], channels=("g", "r"))
    assert not caught_err2

    # Wide DataFrame / regular array mismatch still raises ValueError.
    wide_two = pd.DataFrame({"g": [1.0, 2.0], "r": [3.0, 4.0]})
    with warnings.catch_warnings(record=True) as caught_reg:
        warnings.simplefilter("always")
        with pytest.raises(
            ValueError, match=r"expected channels \(0,\), got positional"
        ):
            irr.stack_irregular([wide_two], channels=(0,))
    assert not caught_reg
