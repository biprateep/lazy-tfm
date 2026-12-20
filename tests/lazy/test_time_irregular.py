# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for internal irregular long-DataFrame time-series representation."""

import warnings

import numpy as np
import pandas as pd
import pytest

from lazy import _time_irregular as irr


def _numeric_frame(rows):
    return pd.DataFrame(rows, columns=["time", "channel", "value"])


def test_parse_irregular_numeric_sorts_channels_and_computes_span():
    frame = _numeric_frame(
        [
            (10.0, "r", 3.0),
            (2.0, "g", 1.0),
            (4.0, "g", 2.0),
            (4.0, "g", 2.5),
            (1.0, "r", np.nan),
            (6.0, "r", np.inf),
        ]
    )
    snap = frame.copy(deep=True)
    series = irr.parse_irregular(frame)
    assert frame.equals(snap)
    series.values[0, 0] = -999.0
    assert frame.equals(snap)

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


def test_parse_irregular_datetime_precision_units_and_long_spans():
    t0 = pd.Timestamp("2026-06-01T12:00:00.000000100Z")
    t1 = pd.Timestamp("2026-06-01T12:00:00.000000350Z")
    t2 = pd.Timestamp("2026-06-01T12:00:01.000000100Z")
    tz_frame = pd.DataFrame(
        {
            "time": pd.DatetimeIndex([t1, t0, t2]).tz_convert("US/Eastern"),
            "channel": ["g", "g", "r"],
            "value": [2.0, 1.0, 3.0],
        }
    )
    tz_series = irr.parse_irregular(tz_frame)
    assert tz_series.time_unit == "seconds"
    assert tz_series.times[0, 0] == 0.0
    assert tz_series.times[0, 1] == pytest.approx(2.5e-7, rel=1e-12, abs=1e-15)
    assert tz_series.times[1, 0] == pytest.approx(1.0, rel=1e-12, abs=1e-15)
    assert tz_series.span == pytest.approx(1.0, rel=1e-12, abs=1e-15)

    # Signed int64 ns spans > 292 yr do not wrap.
    wide_ns = pd.DataFrame(
        {
            "time": pd.to_datetime(
                ["1677-09-22", "1970-01-01", "2262-04-10"]
            ).as_unit("ns"),
            "channel": ["g", "g", "g"],
            "value": [1.0, 2.0, 3.0],
        }
    )
    s_wide = irr.parse_irregular(wide_ns)
    expected_span = (
        pd.Timestamp("2262-04-10") - pd.Timestamp("1677-09-22")
    ).total_seconds()
    np.testing.assert_allclose(s_wide.values[0], [1.0, 2.0, 3.0])
    assert (s_wide.times[0] >= 0.0).all()
    assert s_wide.span == pytest.approx(expected_span, rel=1e-12)

    # Non-ns datetime units stay outside the 1677-2262 ns ceiling.
    far_sec = pd.DataFrame(
        {
            "time": pd.Series(
                np.array(["1600-01-01", "2300-01-01"], dtype="datetime64[s]")
            ),
            "channel": ["g", "g"],
            "value": [1.0, 2.0],
        }
    )
    s_sec = irr.parse_irregular(far_sec)
    expected_far = float(
        (np.datetime64("2300-01-01", "s") - np.datetime64("1600-01-01", "s"))
        / np.timedelta64(1, "s")
    )
    assert s_sec.span == pytest.approx(expected_far, rel=1e-12)

    # Sub-ULP datetime ties past 104 days sort on exact integer offsets.
    base = pd.Timestamp("2026-01-01T00:00:00Z").as_unit("ns")
    sub_ulp = pd.DataFrame(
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
        irr.parse_irregular(sub_ulp).values[0], [0.0, 1.0, 2.0]
    )


def test_parse_irregular_duplicate_timestamps_preserve_input_order():
    # Unsorted channel with >20 tied timestamps (where quicksort reorders).
    times = [5.0] + [1.0] * 20 + [0.0]
    vals = np.arange(22, dtype=float)
    frame = pd.DataFrame({"time": times, "channel": ["g"] * 22, "value": vals})
    series = irr.parse_irregular(frame)
    expected = np.concatenate([[21.0], np.arange(1.0, 21.0), [0.0]])
    np.testing.assert_array_equal(series.values[0], expected)

    base = pd.Timestamp("2026-01-01T00:00:00Z")
    dt_times = [base + pd.Timedelta(seconds=t) for t in times]
    dt_frame = pd.DataFrame(
        {"time": dt_times, "channel": ["g"] * 22, "value": vals}
    )
    np.testing.assert_array_equal(
        irr.parse_irregular(dt_frame).values[0], expected
    )


def test_parse_irregular_large_integers_and_float_overflow():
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
    s_int = irr.parse_irregular(int_df)
    np.testing.assert_array_equal(s_int.times[0], [0.0, 100.0])
    np.testing.assert_array_equal(s_int.values[0], [1.0, 2.0])
    assert s_int.span == 100.0

    uint_df = pd.DataFrame(
        {
            "time": pd.Series([10**19 + 512, 10**19], dtype=np.uint64),
            "channel": ["g", "g"],
            "value": [2.0, 1.0],
        }
    )
    assert irr.parse_irregular(uint_df).span == 512.0

    obj_int_df = pd.DataFrame(
        {
            "time": pd.Series([10**18 + 10, 10**18], dtype=object),
            "channel": ["g", "g"],
            "value": [2.0, 1.0],
        }
    )
    s_obj = irr.parse_irregular(obj_int_df)
    np.testing.assert_array_equal(s_obj.values[0], [1.0, 2.0])
    assert s_obj.span == 10.0

    huge_offset_df = pd.DataFrame(
        {
            "time": pd.Series([10**400 + 5, 10**400], dtype=object),
            "channel": ["g", "g"],
            "value": [2.0, 1.0],
        }
    )
    s_huge = irr.parse_irregular(huge_offset_df)
    np.testing.assert_array_equal(s_huge.values[0], [1.0, 2.0])
    assert s_huge.span == 5.0

    overflow_df = _numeric_frame([(-1e308, "g", 1.0), (1e308, "g", 2.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="time.*overflows"):
            irr.parse_irregular(overflow_df)


def test_parse_irregular_single_observation_and_explicit_channels():
    frame = _numeric_frame([(5.0, "r", 4.0)])
    single = irr.parse_irregular(frame)
    assert single.span == 0.0
    assert single.channels == ("r",)
    assert single.values.shape == (1, 1)

    expanded = irr.parse_irregular(frame, channels=["g", "r", "i"])
    assert expanded.channels == ("g", "r", "i")
    assert expanded.values.shape == (3, 1)
    assert expanded.mask.tolist() == [[False], [True], [False]]
    assert np.isnan(expanded.values[0, 0])
    assert expanded.values[1, 0] == 4.0

    with pytest.raises(ValueError, match="channel.*'r'"):
        irr.parse_irregular(frame, channels=["g", "i"])
    with pytest.raises(ValueError, match="empty"):
        irr.parse_irregular(frame, channels=[])
    with pytest.raises(ValueError, match="duplicate.*'g'"):
        irr.parse_irregular(frame, channels=["g", "g"])
    with pytest.raises(ValueError, match="str"):
        irr.parse_irregular(frame, channels="gr")
    with pytest.raises(ValueError, match="missing"):
        irr.parse_irregular(frame, channels=[np.nan, np.nan])


def test_validate_irregular_frame_reports_missing_extra_and_duplicates():
    with pytest.raises(ValueError, match="missing.*'channel'"):
        irr.validate_irregular_frame(
            pd.DataFrame({"time": [1.0], "value": [2.0]})
        )
    with pytest.raises(ValueError, match="unexpected.*'error'"):
        irr.validate_irregular_frame(
            pd.DataFrame(
                {
                    "time": [1.0],
                    "channel": ["g"],
                    "value": [2.0],
                    "error": [0.1],
                }
            )
        )
    dup = pd.DataFrame([[1.0, 2.0, 3.0]], columns=["time", "time", "value"])
    with pytest.raises(ValueError, match="duplicate.*'time'"):
        irr.validate_irregular_frame(dup)


def test_is_missing_irregular_validates_zero_row_and_all_nan_frames():
    empty = _numeric_frame([])
    all_nan = _numeric_frame([(1.0, "g", np.nan), (2.0, "r", np.inf)])
    assert irr.is_missing_irregular(empty) is True
    assert irr.is_missing_irregular(all_nan) is True
    assert irr.is_missing_irregular(_numeric_frame([(1.0, "g", 2.0)])) is False

    bad_empty_time = pd.DataFrame(
        {
            "time": pd.Series([], dtype=bool),
            "channel": pd.Series([], dtype="string"),
            "value": pd.Series([], dtype=np.float64),
        }
    )
    with pytest.raises(ValueError, match="time.*boolean"):
        irr.is_missing_irregular(bad_empty_time)

    bad_empty_value = pd.DataFrame(
        {
            "time": pd.Series([], dtype=np.float64),
            "channel": pd.Series([], dtype="string"),
            "value": pd.Series([], dtype="string"),
        }
    )
    with pytest.raises(ValueError, match="value"):
        irr.is_missing_irregular(bad_empty_value)


@pytest.mark.parametrize(
    ("column", "bad_series", "pattern"),
    [
        ("time", pd.Series([True, False], dtype=bool), "time.*boolean"),
        ("time", pd.Series([1.0, np.nan]), "time.*finite"),
        ("time", pd.Series([1.0, np.inf]), "time.*finite"),
        ("time", pd.Series([pd.Timestamp("2026-01-01"), pd.NaT]), "time.*NaT"),
        ("time", pd.Series(["a", "b"], dtype=object), "time.*real numbers"),
        ("time", pd.Series([1.0, True], dtype=object), "time.*real numbers"),
        ("time", pd.Series([10**400, 1], dtype=object), "time.*overflows"),
        ("time", pd.Series([1 + 2j, 3 + 4j]), "time.*complex"),
        ("value", pd.Series([True, False], dtype=bool), "value.*boolean"),
        ("value", pd.Series(["x", "y"], dtype=object), "value.*real numbers"),
        ("value", pd.Series([1.0, False], dtype=object), "value.*real numbers"),
        (
            "value",
            pd.Series([1.0, np.array([1.0, 2.0])], dtype=object),
            "value.*scalar",
        ),
        ("value", pd.Series([10**400, 1.0], dtype=object), "value.*overflows"),
        ("channel", pd.Series(["g", None], dtype=object), "channel.*missing"),
        (
            "channel",
            pd.Series([["g"], ["r"]], dtype=object),
            "channel.*hashable",
        ),
    ],
)
def test_bad_irregular_column_raises_naming_column(column, bad_series, pattern):
    data = {
        "time": pd.Series([1.0, 2.0]),
        "channel": pd.Series(["g", "r"]),
        "value": pd.Series([np.nan, np.nan]),
    }
    data[column] = bad_series
    with pytest.raises(ValueError, match=pattern):
        irr.is_missing_irregular(pd.DataFrame(data))


def test_nullable_dtypes_and_bool_int_channel_collisions():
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
    assert irr.is_missing_irregular(all_na) is True

    bool_num = _numeric_frame([(0.0, True, 1.0), (1.0, 1, 2.0)])
    with pytest.raises(ValueError, match="cannot mix boolean and numeric"):
        irr.parse_irregular(bool_num)
    with pytest.raises(ValueError, match="cannot mix boolean and numeric"):
        irr.parse_irregular(
            _numeric_frame([(0.0, "g", 1.0)]), channels=[True, 1]
        )

    bool_df = _numeric_frame([(0.0, False, 1.0), (1.0, True, 2.0)])
    s_bool = irr.parse_irregular(bool_df)
    with pytest.raises(ValueError, match="unknown channel"):
        irr.as_irregular(s_bool, channels=[0, 1])

    mixed_ch = _numeric_frame([(1.0, "g", 1.0), (2.0, 1, 2.0)])
    with pytest.raises(ValueError, match="channel"):
        irr.parse_irregular(mixed_ch)


def test_predicates_leave_wide_dataframes_untouched():
    wide_multi = pd.DataFrame({"g": [1.0, 2.0], "r": [3.0, 4.0]})
    wide_single = pd.DataFrame({"value": [1.0, 2.0]})
    unhashable_cols = pd.DataFrame([[1.0, 2.0]], columns=["a", "b"])
    unhashable_cols.columns = pd.Index([["a"], ["b"]], dtype=object)
    assert not irr.is_irregular_frame(wide_multi)
    assert not irr.looks_like_irregular_frame(wide_multi)
    assert not irr.looks_like_irregular_frame(wide_single)
    assert not irr.looks_like_irregular_frame(unhashable_cols)
    assert irr.is_irregular_frame(_numeric_frame([(1.0, "g", 2.0)]))
    assert irr.looks_like_irregular_frame(
        pd.DataFrame({"time": [1.0], "value": [2.0]})
    )


def test_from_regular_matches_1d_2d_and_wide_dataframe():
    one_d = np.array([np.nan, 2.0, np.nan, 4.0, np.nan])
    one_d_series = irr.from_regular(one_d)
    assert one_d_series.channels == (0,)
    assert one_d_series.time_unit == "numeric"
    assert one_d_series.span == pytest.approx(2.0)
    assert one_d_series.mask.tolist() == [[False, True, False, True, False]]
    np.testing.assert_allclose(one_d_series.times[0, [1, 3]], [0.0, 2.0])
    np.testing.assert_allclose(one_d_series.values[0, [1, 3]], [2.0, 4.0])
    assert np.isnan(one_d_series.times[0, [0, 2, 4]]).all()

    two_d = np.array([[1.0, 4.0], [2.0, np.nan], [3.0, 6.0]])
    two_d_series = irr.from_regular(two_d)
    assert two_d_series.channels == (0, 1)
    assert two_d_series.values.shape == (2, 3)
    np.testing.assert_allclose(two_d_series.values[0], [1.0, 2.0, 3.0])

    wide = pd.DataFrame({"g": [1.0, 2.0, 3.0], "r": [4.0, np.nan, 6.0]})
    wide_series = irr.from_regular(wide)
    assert wide_series.channels == ("g", "r")
    assert wide_series.values.shape == (2, 3)
    assert wide_series.span == pytest.approx(2.0)
    np.testing.assert_allclose(wide_series.values[0], [1.0, 2.0, 3.0])
    assert not wide_series.mask[1, 1]

    # Duplicate wide column names are rejected.
    wide_dup = pd.DataFrame([[1.0, 2.0]], columns=["g", "g"])
    with pytest.raises(ValueError, match="duplicate"):
        irr.from_regular(wide_dup)

    with pytest.raises(ValueError, match="no finite value"):
        irr.from_regular(np.full(4, np.nan))
    with pytest.raises(ValueError, match="expected 3"):
        irr.from_regular(wide, expected_channels=3)
    with pytest.raises(ValueError, match="shape"):
        irr.from_regular(np.zeros((2, 2, 2)))


def test_stack_irregular_aligns_wide_columns_and_validates_with_none():
    # Unsorted wide DataFrames align by column name, never positionally.
    wide_rg = pd.DataFrame({"r": [1.0, 2.0], "g": [10.0, 20.0]})
    wide_gr = pd.DataFrame({"g": [100.0, 200.0], "r": [3.0, 4.0]})
    batch_wide = irr.stack_irregular([wide_rg, wide_gr])
    assert batch_wide is not None
    assert batch_wide.channels == ("g", "r")
    np.testing.assert_array_equal(batch_wide.values[0, 0], [10.0, 20.0])
    np.testing.assert_array_equal(batch_wide.values[0, 1], [1.0, 2.0])
    np.testing.assert_array_equal(batch_wide.values[1, 0], [100.0, 200.0])
    np.testing.assert_array_equal(batch_wide.values[1, 1], [3.0, 4.0])

    # Explicit channels name unnamed arrays positionally while aligning wide.
    unnamed = np.array([[1.0, 4.0], [2.0, 5.0]])
    mixed_batch = irr.stack_irregular([unnamed, wide_rg], channels=["g", "r"])
    assert mixed_batch is not None
    assert mixed_batch.channels == ("g", "r")
    np.testing.assert_array_equal(mixed_batch.values[0, 0], [1.0, 2.0])
    np.testing.assert_array_equal(mixed_batch.values[0, 1], [4.0, 5.0])
    np.testing.assert_array_equal(mixed_batch.values[1, 0], [10.0, 20.0])
    np.testing.assert_array_equal(mixed_batch.values[1, 1], [1.0, 2.0])
    with pytest.raises(ValueError, match="expected 2"):
        irr.stack_irregular([np.array([1.0, 2.0])], channels=["g", "r"])

    item_a = _numeric_frame([(1.0, "g", 1.0), (3.0, "g", 2.0), (2.0, "r", 5.0)])
    item_b = _numeric_frame([(10.0, "i", 7.0)])
    batch = irr.stack_irregular([item_a, item_b])
    assert batch is not None
    assert batch.channels == ("g", "i", "r")
    assert batch.values.shape == (2, 3, 2)
    np.testing.assert_allclose(batch.spans, [2.0, 0.0])
    assert batch.mask[0].tolist() == [
        [True, True],
        [False, False],
        [True, False],
    ]
    assert batch.mask[1].tolist() == [
        [False, False],
        [True, False],
        [False, False],
    ]

    assert irr.stack_irregular([]) is None
    assert irr.stack_irregular([item_a, None]) is None
    assert irr.stack_irregular([item_a, _numeric_frame([])]) is None
    assert irr.infer_channels(
        [pd.DataFrame({"g": [np.nan], "r": [np.nan]})]
    ) == (0,)

    # Validation still runs alongside None.
    malformed = pd.DataFrame({"time": [1.0], "value": [2.0]})
    with pytest.raises(ValueError, match="missing.*'channel'"):
        irr.stack_irregular([None, malformed])
    dt_item = pd.DataFrame(
        {
            "time": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "channel": ["g", "g"],
            "value": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="time"):
        irr.stack_irregular([item_a, None, dt_item])
    with pytest.raises(ValueError, match="unknown channel"):
        irr.stack_irregular([item_a, None], channels=["g"])
    with pytest.raises(ValueError, match="expected 99"):
        irr.stack_irregular([item_a, None], expected_channels=99)


def test_stack_irregular_as_tensors_validates_float_dtype():
    torch = pytest.importorskip("torch")
    item_a = _numeric_frame([(1.0, "g", 1.0), (3.0, "r", 2.0)])
    batch = irr.stack_irregular([item_a])
    assert batch is not None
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


def test_as_irregular_reindexes_and_casts_to_float64():
    raw = _numeric_frame([(0.0, "r", 2.0), (1.0, "g", 3.0)])
    series = irr.as_irregular(raw)
    f32 = irr.IrregularSeries(
        values=series.values.astype(np.float32),
        times=series.times.astype(np.float32),
        mask=series.mask,
        channels=series.channels,
        span=series.span,
        time_unit=series.time_unit,
    )
    assert irr.as_irregular(f32).values.dtype == np.float64
    assert irr.as_irregular(f32, channels=["g", "r"]).times.dtype == np.float64

    reindexed = irr.as_irregular(series, channels=["i", "g", "r"])
    assert reindexed.channels == ("i", "g", "r")
    assert reindexed.mask.tolist() == [[False], [True], [True]]
    with pytest.raises(ValueError, match="unknown channel"):
        irr.as_irregular(series, channels=["i"])
