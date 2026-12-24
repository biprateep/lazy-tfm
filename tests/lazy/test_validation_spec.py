# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
import inspect
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn import model_selection

from lazy import _validation


def _features(n_rows):
    return np.zeros((n_rows, 2))


def test_resolve_splits_signature():
    sig = inspect.signature(_validation.resolve_splits)
    assert "ordered" not in sig.parameters
    assert "n_rows" not in sig.parameters
    assert "X" in sig.parameters
    assert "classifier" in sig.parameters


def test_kfold_int_full_coverage_disjoint_and_deterministic():
    X = _features(25)
    first = _validation.resolve_splits(5, X, random_state=42)
    second = _validation.resolve_splits(5, X, random_state=42)
    other = _validation.resolve_splits(5, X, random_state=7)

    prov = first.provenance
    assert prov.kind == "kfold"
    assert prov.n_rows == 25
    assert prov.n_splits == 5
    assert prov.splitter_name == "KFold"
    assert not prov.grouped
    assert not prov.chronological
    assert prov.random_state == 42
    assert first.external is None
    np.testing.assert_array_equal(prov.covered_rows, np.arange(25))
    assert prov.uncovered_rows.size == 0

    seen_val = []
    for (tr1, va1), (tr2, va2) in zip(first.folds, second.folds, strict=True):
        np.testing.assert_array_equal(tr1, tr2)
        np.testing.assert_array_equal(va1, va2)
        assert np.intersect1d(tr1, va1).size == 0
        seen_val.append(va1)
    concat = np.concatenate(seen_val)
    assert np.unique(concat).size == 25
    assert any(
        not np.array_equal(a[1], b[1])
        for a, b in zip(first.folds, other.folds, strict=True)
    )


def test_int_with_groups_uses_group_kfold():
    groups = np.repeat(np.arange(6), 4)
    resolved = _validation.resolve_splits(
        3, _features(len(groups)), groups=groups
    )

    prov = resolved.provenance
    assert prov.kind == "kfold"
    assert prov.splitter_name == "GroupKFold"
    assert prov.grouped
    assert not prov.chronological
    assert prov.random_state is None
    np.testing.assert_array_equal(prov.covered_rows, np.arange(len(groups)))
    assert prov.uncovered_rows.size == 0
    for train, val in resolved.folds:
        assert not (set(groups[train]) & set(groups[val]))


def test_classifier_int_folds_stratify_across_200_seeds():
    X = _features(60)
    y = np.array([0] * 57 + [1] * 3)
    unstratified_failures = 0

    for seed in range(200):
        strat = _validation.resolve_splits(
            3, X, y=y, classifier=True, random_state=seed
        )
        assert strat.provenance.kind == "kfold"
        assert strat.provenance.splitter_name == "StratifiedKFold"
        assert not strat.provenance.grouped
        assert strat.provenance.random_state == seed
        for train, val in strat.folds:
            assert set(y[train]) == {0, 1}
            assert set(y[val]) == {0, 1}

        plain = _validation.resolve_splits(
            3, X, y=y, classifier=False, random_state=seed
        )
        if any(
            set(y[train]) != {0, 1} or set(y[val]) != {0, 1}
            for train, val in plain.folds
        ):
            unstratified_failures += 1

    assert unstratified_failures > 50


def test_classifier_int_folds_with_groups_and_missing_y():
    groups = np.repeat(np.arange(6), 4)
    y = np.tile([0, 1], 12)
    X = _features(len(groups))

    resolved = _validation.resolve_splits(
        3, X, y=y, groups=groups, classifier=True, random_state=17
    )
    prov = resolved.provenance
    assert prov.kind == "kfold"
    assert prov.splitter_name == "StratifiedGroupKFold"
    assert prov.grouped
    assert prov.random_state == 17
    for train, val in resolved.folds:
        assert not (set(groups[train]) & set(groups[val]))
        assert set(y[train]) == {0, 1}
        assert set(y[val]) == {0, 1}

    with pytest.raises(ValueError, match="y is required"):
        _validation.resolve_splits(3, X, classifier=True)


def test_custom_splitter_receives_real_x():
    class _DateThresholdSplitter:
        def __init__(self, cutoff):
            self.cutoff = cutoff

        def split(self, X, y=None, groups=None):
            dates = X["date"].to_numpy()
            yield (
                np.flatnonzero(dates < self.cutoff),
                np.flatnonzero(dates >= self.cutoff),
            )

    df = pd.DataFrame({"date": np.arange(10), "feat": np.linspace(0, 1, 10)})
    resolved = _validation.resolve_splits(_DateThresholdSplitter(7), df)
    prov = resolved.provenance
    assert prov.kind == "splitter"
    assert prov.splitter_name == "_DateThresholdSplitter"
    assert prov.n_rows == 10
    assert prov.n_splits == 1
    assert prov.chronological
    np.testing.assert_array_equal(resolved.folds[0][0], np.arange(7))
    np.testing.assert_array_equal(resolved.folds[0][1], np.arange(7, 10))


@pytest.mark.parametrize(
    "splitter_factory",
    [
        lambda: model_selection.GroupKFold(n_splits=3),
        lambda: model_selection.StratifiedGroupKFold(n_splits=3),
    ],
)
def test_group_splitters_have_zero_group_overlap(splitter_factory):
    groups = np.repeat(np.arange(6), 4)
    y = np.tile([0, 1], 12)
    resolved = _validation.resolve_splits(
        splitter_factory(), _features(len(groups)), y=y, groups=groups
    )

    prov = resolved.provenance
    assert prov.kind == "splitter"
    assert prov.grouped
    assert prov.n_splits == 3
    np.testing.assert_array_equal(prov.covered_rows, np.arange(len(groups)))
    assert prov.uncovered_rows.size == 0
    for train, val in resolved.folds:
        assert not (set(groups[train]) & set(groups[val]))


def test_time_series_split_is_chronological_with_uncovered_window():
    splitter = model_selection.TimeSeriesSplit(n_splits=3, test_size=4)
    resolved = _validation.resolve_splits(splitter, _features(20))

    prov = resolved.provenance
    assert prov.kind == "splitter"
    assert prov.splitter_name == "TimeSeriesSplit"
    assert prov.chronological
    assert not prov.grouped
    assert prov.n_splits == 3
    np.testing.assert_array_equal(prov.uncovered_rows, np.arange(8))
    np.testing.assert_array_equal(prov.covered_rows, np.arange(8, 20))
    for train, val in resolved.folds:
        assert int(train.max()) < int(val.min())


def test_predefined_split_reports_train_only_uncovered_rows():
    test_fold = np.array([-1, -1, 0, 0, 1, 1])
    splitter = model_selection.PredefinedSplit(test_fold)
    resolved = _validation.resolve_splits(splitter, _features(len(test_fold)))

    prov = resolved.provenance
    assert prov.kind == "splitter"
    assert prov.splitter_name == "PredefinedSplit"
    assert prov.n_splits == 2
    np.testing.assert_array_equal(prov.uncovered_rows, np.array([0, 1]))
    np.testing.assert_array_equal(prov.covered_rows, np.array([2, 3, 4, 5]))
    np.testing.assert_array_equal(resolved.folds[0][0], np.array([0, 1, 4, 5]))
    np.testing.assert_array_equal(resolved.folds[0][1], np.array([2, 3]))
    np.testing.assert_array_equal(resolved.folds[1][0], np.array([0, 1, 2, 3]))
    np.testing.assert_array_equal(resolved.folds[1][1], np.array([4, 5]))


def test_predefined_split_single_chronological_fold_detected():
    splitter = model_selection.PredefinedSplit([-1, -1, -1, 0, 0])
    resolved = _validation.resolve_splits(splitter, _features(5))
    assert resolved.provenance.chronological

    non_chrono = model_selection.PredefinedSplit([0, 0, 1, 1])
    non_chrono_res = _validation.resolve_splits(non_chrono, _features(4))
    assert not non_chrono_res.provenance.chronological


def test_splitter_random_state_and_overlapping_folds_recorded():
    splitter = model_selection.KFold(n_splits=3, shuffle=True, random_state=12)
    resolved = _validation.resolve_splits(splitter, _features(9))
    assert resolved.provenance.random_state == 12
    assert not resolved.provenance.chronological

    shuffle_split = model_selection.ShuffleSplit(
        n_splits=3, test_size=2, random_state=5
    )
    ss = _validation.resolve_splits(shuffle_split, _features(6))
    assert ss.provenance.n_splits == 3
    assert ss.provenance.random_state == 5
    total = ss.provenance.covered_rows.size + ss.provenance.uncovered_rows.size
    assert total == 6


def test_chronological_flag_for_explicit_folds_and_holdouts():
    ordered_pairs = [
        (np.arange(10), np.arange(10, 15)),
        (np.arange(15), np.arange(15, 20)),
    ]
    assert _validation.resolve_splits(
        ordered_pairs, _features(20)
    ).provenance.chronological
    assert not _validation.resolve_splits(
        list(reversed(ordered_pairs)), _features(20)
    ).provenance.chronological

    unordered_pairs = [
        (np.arange(5), np.arange(5, 10)),
        (np.arange(5, 10), np.arange(5)),
    ]
    assert not _validation.resolve_splits(
        unordered_pairs, _features(10)
    ).provenance.chronological

    assert _validation.resolve_splits(
        [7, 8, 9], _features(10)
    ).provenance.chronological
    assert not _validation.resolve_splits(
        [2, 4], _features(6)
    ).provenance.chronological
    assert not _validation.resolve_splits(
        [0, 1, 2], _features(6)
    ).provenance.chronological


def test_explicit_folds_accepted_and_leaky_groups_rejected():
    folds = [([0, 1, 2], [3, 4]), ([2, 3, 4], [0, 1])]
    groups = np.array(["a", "a", "b", "c", "c"])
    ok = _validation.resolve_splits(folds, _features(5), groups=groups)
    assert ok.provenance.kind == "folds"
    assert ok.provenance.grouped
    assert ok.provenance.n_splits == 2
    np.testing.assert_array_equal(ok.provenance.covered_rows, [0, 1, 3, 4])
    np.testing.assert_array_equal(ok.provenance.uncovered_rows, [2])

    leaky_groups = np.array(["a", "b", "b", "b", "c"])
    with pytest.raises(ValueError, match="leaks groups"):
        _validation.resolve_splits(folds, _features(5), groups=leaky_groups)


def test_generator_of_fold_pairs_accepted_and_empty_rejected():
    X = _features(9)
    gen = model_selection.KFold(n_splits=3).split(X)
    resolved = _validation.resolve_splits(gen, X)
    prov = resolved.provenance
    assert prov.kind == "folds"
    assert prov.splitter_name is None
    assert prov.n_splits == 3
    assert prov.random_state is None
    np.testing.assert_array_equal(prov.covered_rows, np.arange(9))
    assert prov.uncovered_rows.size == 0

    with pytest.raises(ValueError, match="at least one fold"):
        _validation.resolve_splits((pair for pair in ()), X)


def test_explicit_tuple_of_fold_pairs_not_confused_with_separate():
    folds = (([0, 1], [2, 3]), ([2, 3], [0, 1]))
    resolved = _validation.resolve_splits(folds, _features(4))
    assert resolved.provenance.kind == "folds"
    assert resolved.provenance.n_splits == 2


def test_unwrapped_pair_list_separate_and_malformed_generator_messages():
    X = _features(6)
    X_val = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    y_val = pd.Series([0.5, 1.5])
    bad_inputs = [
        ([0, 1, 2], [3, 4]),
        ([0, 1], [2, 3]),
        [X_val, y_val],
        [np.ones((2, 2)), np.ones(2)],
        [[[1.0, 2.0], [3.0, 4.0]], [0.5, 1.5]],
        (item for item in [(1, 2, 3)]),
        (item for item in [42]),
        iter(["ab"]),
    ]
    for bad in bad_inputs:
        with pytest.raises(ValueError) as exc_info:
            _validation.resolve_splits(bad, X)
        msg = str(exc_info.value)
        assert "validation" in msg
        assert "setting an array element with a sequence" not in msg
        assert "int >= 2" in msg
        assert "CV splitter" in msg
        assert "index pairs" in msg
        assert "holdout" in msg
        assert "(X_val, y_val)" in msg


def test_holdout_integer_indices_and_boolean_mask():
    by_idx = _validation.resolve_splits([2, 4], _features(6))
    by_mask = _validation.resolve_splits(
        np.array([False, False, True, False, True, False]), _features(6)
    )

    for resolved in (by_idx, by_mask):
        prov = resolved.provenance
        assert prov.kind == "holdout"
        assert prov.n_splits == 1
        assert prov.splitter_name is None
        np.testing.assert_array_equal(resolved.folds[0][0], [0, 1, 3, 5])
        np.testing.assert_array_equal(resolved.folds[0][1], [2, 4])
        np.testing.assert_array_equal(prov.covered_rows, [2, 4])
        np.testing.assert_array_equal(prov.uncovered_rows, [0, 1, 3, 5])


def test_separate_dataframe_and_ndarray_pairs():
    X_df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    y_ser = pd.Series([0.5, 1.5, 2.5])
    res_df = _validation.resolve_splits(
        (X_df, y_ser), _features(1), groups=np.array([0])
    )
    assert res_df.provenance.kind == "separate"
    assert res_df.provenance.n_splits == 0
    assert not res_df.folds and isinstance(res_df.folds, tuple)
    assert res_df.external is not None
    assert res_df.external[0] is X_df
    assert res_df.external[1] is y_ser
    assert res_df.provenance.covered_rows.size == 0
    assert res_df.provenance.uncovered_rows.size == 0

    X_arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_arr = np.array([10.0, 20.0])
    res_arr = _validation.resolve_splits((X_arr, y_arr), _features(10))
    assert res_arr.provenance.kind == "separate"
    assert not res_arr.folds and isinstance(res_arr.folds, tuple)
    assert res_arr.external is not None
    assert res_arr.external[0] is X_arr
    assert res_arr.external[1] is y_arr
    assert res_arr.provenance.uncovered_rows.size == 0

    res_nested = _validation.resolve_splits(
        ([[1.0, 2.0], [3.0, 4.0]], [0.5, 1.5]), _features(4)
    )
    assert res_nested.provenance.kind == "separate"


def test_separate_list_rows_with_text_labels():
    X_rows = [[1.0, 2.0], [3.0, 4.0]]
    y_labels = ["cat", "dog"]
    resolved = _validation.resolve_splits((X_rows, y_labels), _features(4))
    assert resolved.provenance.kind == "separate"
    assert resolved.provenance.n_splits == 0
    assert not resolved.folds and isinstance(resolved.folds, tuple)
    assert resolved.external is not None
    assert resolved.external[0] is X_rows
    assert resolved.external[1] is y_labels


def test_arrays_are_readonly_and_survive_pickle_roundtrip():
    resolved = _validation.resolve_splits(
        model_selection.TimeSeriesSplit(n_splits=2, test_size=3), _features(12)
    )
    loaded = pickle.loads(pickle.dumps(resolved))

    for obj in (resolved, loaded):
        assert not obj.provenance.covered_rows.flags.writeable
        assert not obj.provenance.uncovered_rows.flags.writeable
        for train, val in obj.folds:
            assert not train.flags.writeable
            assert not val.flags.writeable
            assert train.dtype == np.intp
            assert val.dtype == np.intp
    with pytest.raises(ValueError):
        loaded.folds[0][0][0] = 99
    with pytest.raises(ValueError):
        loaded.provenance.covered_rows[0] = 99


@pytest.mark.parametrize(
    ("validation", "X", "groups"),
    [
        (1, _features(10), None),
        (0, _features(10), None),
        (-2, _features(10), None),
        (True, _features(10), None),
        (False, _features(10), None),
        (2, _features(1), None),
        (2, _features(0), None),
        (2, [], None),
        (2, pd.DataFrame(), None),
        (2, "abc", None),
        (2, b"abc", None),
        (2, 5, None),
        (2, True, None),
        (2, None, None),
        (2, np.array(5), None),
        (2, np.int64(5), None),
        (2, {"a": [1, 2]}, None),
        ("kfold", _features(10), None),
        ([], _features(10), None),
        ([([0, 1, 2], [2, 3])], _features(5), None),
        ([([-1, 0], [1, 2])], _features(5), None),
        ([([0, 5], [1, 2])], _features(5), None),
        ([([0, 0, 1], [2, 3])], _features(5), None),
        ([([0.0, 1.0], [2, 3])], _features(5), None),
        ([([0, True], [2, 3])], _features(5), None),
        ([([], [1, 2])], _features(5), None),
        ([([0, 1], [])], _features(5), None),
        ([0, 1, 2, 3, 4], _features(5), None),
        ([False, False, False, False, False], _features(5), None),
        ([True, True, False], _features(5), None),
        ([0, 1, 1], _features(5), None),
        ([0.5, 1.5], _features(5), None),
        ([True, 0], _features(5), None),
        (2, _features(6), np.arange(5)),
        (2, _features(6), np.array([0.0, 1.0, np.nan, 2.0, 3.0, 4.0])),
        ((pd.DataFrame({"a": [1, 2]}), np.array([0])), _features(5), None),
        ((np.ones((2, 2)), np.ones((2, 1))), _features(5), None),
        ((np.ones((2, 2)), "ab"), _features(5), None),
        ((np.ones((2, 2)), None), _features(5), None),
        ((np.ones((0, 2)), np.ones(0)), _features(5), None),
        ((np.array([1.0, 2.0]), np.array([0.0, 1.0])), _features(5), None),
        (([1.0, 2.0], [0.0, 1.0]), _features(5), None),
        (None, _features(5), None),
        ({"a": 1}, _features(5), None),
    ],
)
def test_invalid_inputs_raise_value_error(validation, X, groups):
    with pytest.raises(ValueError):
        _validation.resolve_splits(validation, X, groups=groups)


def test_invalid_random_state_and_empty_splitter_rejected():
    class _EmptySplitter:
        def split(self, X, y=None, groups=None):
            return iter(())

    with pytest.raises(ValueError):
        _validation.resolve_splits(2, _features(6), random_state=True)
    with pytest.raises(ValueError, match="at least one fold"):
        _validation.resolve_splits(_EmptySplitter(), _features(6))
