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
    np.testing.assert_array_equal(
        irr.parse_irregular(frame).values[0], expected
    )

    base = pd.Timestamp("2026-01-01T00:00:00Z")
    dt_times = [base + pd.Timedelta(seconds=t) for t in times]
    dt_frame = pd.DataFrame(
        {"time": dt_times, "channel": ["g"] * 22, "value": vals}
    )
    np.testing.assert_array_equal(
        irr.parse_irregular(dt_frame).values[0], expected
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


def test_parse_irregular_preserves_sub_microsecond_datetime_and_int64_offsets():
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


def test_parse_irregular_rejects_unknown_or_invalid_channel_vocabularies():
    frame = _numeric_frame([(5.0, "r", 4.0)])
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


def test_validate_irregular_frame_reports_missing_extra_and_duplicate_columns():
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
        ("value", pd.Series([1.0, False], dtype=object), "value.*real numbers"),
        (
            "value",
            pd.Series([1.0, np.array([1.0, 2.0])], dtype=object),
            "value.*scalar",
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


def test_parse_irregular_rejects_float_span_overflow_without_runtime_warning():
    overflow_df = _numeric_frame([(-1e308, "g", 1.0), (1e308, "g", 2.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="time.*overflows"):
            irr.parse_irregular(overflow_df)


def test_irregular_predicates_ignore_wide_dataframes():
    wide_multi = pd.DataFrame({"g": [1.0, 2.0], "r": [3.0, 4.0]})
    wide_single = pd.DataFrame({"value": [1.0, 2.0]})
    assert not irr.is_irregular_frame(wide_multi)
    assert not irr.looks_like_irregular_frame(wide_multi)
    assert not irr.looks_like_irregular_frame(wide_single)
    assert irr.is_irregular_frame(_numeric_frame([(1.0, "g", 2.0)]))
    assert irr.looks_like_irregular_frame(
        pd.DataFrame({"time": [1.0], "value": [2.0]})
    )


def test_from_regular_reads_1d_2d_and_wide_dataframes_in_positional_order():
    one_d = np.array([np.nan, 2.0, np.nan, 4.0, np.nan])
    s_1d = irr.from_regular(one_d)
    assert s_1d.channels == (0,)
    assert s_1d.time_unit == "numeric"
    assert s_1d.span == pytest.approx(2.0)
    assert s_1d.mask.tolist() == [[False, True, False, True, False]]
    np.testing.assert_allclose(s_1d.times[0, [1, 3]], [0.0, 2.0])
    np.testing.assert_allclose(s_1d.values[0, [1, 3]], [2.0, 4.0])
    assert np.isnan(s_1d.times[0, [0, 2, 4]]).all()

    two_d = np.array([[1.0, 4.0], [2.0, np.nan], [3.0, 6.0]])
    s_2d = irr.from_regular(two_d)
    assert s_2d.channels == (0, 1)
    np.testing.assert_allclose(s_2d.values[0], [1.0, 2.0, 3.0])

    # Wide DataFrames keep column position order instead of sorting by name.
    wide = pd.DataFrame({"r": [1.0, 2.0, 3.0], "g": [4.0, np.nan, 6.0]})
    s_wide = irr.from_regular(wide)
    assert s_wide.channels == (0, 1)
    assert s_wide.span == pytest.approx(2.0)
    np.testing.assert_allclose(s_wide.values[0], [1.0, 2.0, 3.0])
    assert s_wide.values[1, 0] == pytest.approx(4.0)
    assert not s_wide.mask[1, 1]


def test_from_regular_rejects_invalid_rank_empty_or_channel_count_mismatch():
    with pytest.raises(ValueError, match="no finite value"):
        irr.from_regular(np.full(4, np.nan))
    with pytest.raises(ValueError, match="expected 3"):
        irr.from_regular(
            np.array([[1.0, 2.0], [3.0, 4.0]]), channels=["g", "r", "i"]
        )
    with pytest.raises(ValueError, match="shape"):
        irr.from_regular(np.zeros((2, 2, 2)))


def test_infer_channels_returns_sorted_union_or_default():
    item_a = _numeric_frame([(1.0, "r", 1.0)])
    item_b = _numeric_frame([(2.0, "g", 2.0), (3.0, "i", 3.0)])
    assert irr.infer_channels([item_a, None, item_b]) == ("g", "i", "r")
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


def test_stack_irregular_mixes_arrays_and_wide_dataframes_in_positional_order():
    arr = np.array([[1.0, 4.0], [2.0, 5.0]])
    wide_rg = pd.DataFrame({"r": [10.0, 20.0], "g": [100.0, 200.0]})
    batch = irr.stack_irregular([arr, wide_rg], channels=(0, 1))
    assert batch.channels == (0, 1)
    np.testing.assert_array_equal(batch.values[0, 0], [1.0, 2.0])
    np.testing.assert_array_equal(batch.values[0, 1], [4.0, 5.0])
    np.testing.assert_array_equal(batch.values[1, 0], [10.0, 20.0])
    np.testing.assert_array_equal(batch.values[1, 1], [100.0, 200.0])


def test_stack_irregular_handles_empty_and_all_missing_batches():
    empty = irr.stack_irregular([], channels=("g", "r"))
    assert empty.values.shape == (0, 2, 0)
    assert empty.mask.shape == (0, 2, 0)
    assert empty.spans.shape == (0,)
    assert empty.time_unit == "numeric"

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
