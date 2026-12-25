# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Native classification: targets, labels, distributions, scores, models.

The stand-ins' class head (a k-nearest-neighbour vote) runs the shared path
end to end, and any version without a pinned classifier is checked to refuse a
target of classes before any weights load.
"""

import inspect
import pickle
from typing import Any
import unittest
import warnings

import fakes
import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import metrics as sklearn_metrics
from sklearn import model_selection
from sklearn import preprocessing
import standins

import lazy
from lazy import _inputs
from lazy import distributions
from lazy import metrics
from lazy import testing
from lazy.models import _ensemble
from lazy.models import _hub
from lazy.models import _members
from lazy.models import registry
from lazy.models import tabpfn


@pytest.fixture
def labelled():
    """Two features, and three string classes set by the first."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(240, 2))
    labels = np.where(
        X[:, 0] > 0.4, "hi", np.where(X[:, 0] < -0.4, "lo", "mid")
    )
    return X[:180], labels[:180], X[180:], labels[180:]


def _refuse(self):
    """Stands for a method that loads weights, in a fit that must not."""
    raise AssertionError("loaded weights")


def _model(**params):
    return standins.HistogramStandIn(
        **{"n_estimators": 3, "device": "cpu", "progress": False, **params}
    )


# -- reading the target ----------------------------------------------------


@pytest.mark.parametrize(
    "y",
    [
        np.array(["a", "b", "a"]),
        np.array([b"a", b"b", b"a"]),
        pd.Series(["x", "y", "x"], dtype="category"),
        np.array(["a", 1, 2.5], dtype=object),
        pd.Series([True, False, True]),
    ],
    ids=["str", "bytes", "categorical", "mixed-object", "bool"],
)
def test_auto_reads_explicit_classes_as_classification(y):
    assert _inputs.resolve_task("auto", y) == "classification"


@pytest.mark.parametrize(
    "y",
    [np.arange(100) % 3, np.linspace(0, 1, 50), np.array([1.0, 2.0, 1.0])],
    ids=["integers", "floats", "integral-floats"],
)
def test_auto_keeps_numbers_as_regression(y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        assert _inputs.resolve_task("auto", y) == "regression"


@pytest.mark.parametrize(
    "y",
    [
        np.array(["1.5", "2", "-3e2"]),
        np.array([b"1.5", b"2", b"-3e2"]),
        np.array(["1.5", 2.0, "-3e2"], dtype=object),
    ],
    ids=["str", "bytes", "mixed"],
)
def test_text_of_numbers_stays_a_regression_with_a_warning(y):
    with pytest.warns(lazy.LazyWarning, match="task='classification'"):
        assert _inputs.resolve_task("auto", y) == "regression"


def test_text_of_numbers_fits_as_the_numbers_it_holds(labelled):
    X, _, X_test, _ = labelled
    z = np.round(X[:, 0], 3)
    with pytest.warns(lazy.LazyWarning, match="parses as numbers"):
        text = _model().fit(X, z.astype(str))
    numbers = _model().fit(X, z)
    assert text.task_ == "regression"
    np.testing.assert_array_equal(
        text.predict_proba(X_test), numbers.predict_proba(X_test)
    )


def test_text_with_a_word_or_a_nan_is_classes():
    assert _inputs.resolve_task("auto", np.array(["1", "x"])) == (
        "classification"
    )
    assert _inputs.resolve_task("auto", np.array(["1", "nan"])) == (
        "classification"
    )


def test_a_categorical_of_numbers_is_classes():
    y = pd.Series([1.5, 2.0, 1.5], dtype="category")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _inputs.resolve_task("auto", y) == "classification"


def test_the_warnings_advise_a_cast_to_a_model_without_task():
    with pytest.warns(lazy.LazyWarning, match="Cast y to float") as caught:
        _inputs.resolve_task("auto", np.arange(400) % 4, takes_task=False)
    assert "task=" not in str(caught[0].message)
    with pytest.warns(lazy.LazyWarning, match="Cast y to float"):
        _inputs.resolve_task("auto", np.array(["1", "2"]), takes_task=False)


def test_a_model_without_task_is_advised_to_cast_a_boolean(monkeypatch):
    monkeypatch.setattr(
        lazy.BaseDensityRegressor, "_takes_task", lambda self: False
    )
    X = np.random.default_rng(0).normal(size=(40, 2))
    with pytest.warns(FutureWarning, match="Cast y to float") as caught:
        _model().fit(X, X[:, 0] > 0)
    assert "task=" not in str(caught[0].message)


def test_integers_with_few_values_warn_and_stay_regression():
    with pytest.warns(lazy.LazyWarning, match="task='classification'"):
        assert _inputs.resolve_task("auto", np.arange(400) % 4) == "regression"


def test_integers_with_many_values_or_dense_rows_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # 21 values: past CLASS_LIKE_VALUES.
        _inputs.resolve_task("auto", np.arange(2_100) % 21)
        # 3 values in 40 rows: 7.5% of them, past CLASS_LIKE_FRACTION.
        _inputs.resolve_task("auto", np.arange(40) % 3)


@pytest.mark.parametrize(
    ("y", "expected"),
    [
        (np.array([True, False]), True),
        (pd.Series([True, None, False], dtype=object), True),
        (np.array([1, 0]), False),
        (np.array(["True", "False"]), False),
    ],
    ids=["bool", "object-bool", "integers", "strings"],
)
def test_is_boolean_reads_bools_of_either_dtype(y, expected):
    assert _inputs.is_boolean(y) is expected


def test_booleans_are_classes_with_a_future_warning_on_a_classifier(
    labelled,
):
    X, _, X_test, _ = labelled
    with pytest.warns(FutureWarning, match="read as two classes"):
        model = _model().fit(X, X[:, 0] > 0)
    assert model.task_ == "classification"
    np.testing.assert_array_equal(model.classes_, [False, True])
    assert model.predict(X_test).dtype == bool


def test_booleans_regress_as_before_on_a_backend_that_cannot_classify(
    monkeypatch,
):
    pytest.importorskip("torch")
    monkeypatch.delitem(tabpfn._CLASS_RECIPES, "v3")
    fakes.install("tabpfn", monkeypatch)
    rng = np.random.default_rng(2)
    X, X_test = rng.normal(size=(120, 2)), rng.normal(size=(20, 2))
    settings = {
        **fakes.settings("tabpfn"),
        "version": "v3",
        "device": "cpu",
        "progress": False,
    }
    cls = registry.ESTIMATORS["tabpfn"]
    with pytest.warns(FutureWarning, match="supports classification"):
        model = cls(**settings).fit(X, X[:, 0] > 0)
    assert model.task_ == "regression"
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        numbers = cls(**settings, task="regression").fit(
            X, (X[:, 0] > 0).astype(float)
        )
    np.testing.assert_array_equal(
        model.predict_proba(X_test), numbers.predict_proba(X_test)
    )


def test_lazy_model_regresses_on_booleans_its_backend_cannot_classify(
    monkeypatch,
):
    pytest.importorskip("torch")
    monkeypatch.delitem(tabpfn._CLASS_RECIPES, "v3")
    fakes.install("tabpfn", monkeypatch)
    X = np.random.default_rng(2).normal(size=(120, 2))
    params = {
        **fakes.settings("tabpfn"),
        "version": "v3",
        "device": "cpu",
        "progress": False,
    }
    with pytest.warns(FutureWarning) as caught:
        model = lazy.LazyModel("tabpfn", **params).fit(X, X[:, 0] > 0)
    assert model.task_ == "regression"
    assert model.estimator_.task_ == "regression"
    # One warning, from the wrapper: the backend is handed numbers.
    assert sum("y is boolean" in str(w.message) for w in caught) == 1


def test_an_explicit_task_is_taken_as_given_and_an_unknown_one_raises():
    y = np.array(["a", "b"])
    assert _inputs.resolve_task("regression", y) == "regression"
    assert _inputs.resolve_task("classification", np.arange(4.0)) == (
        "classification"
    )
    with pytest.raises(ValueError, match="task must be one of"):
        _inputs.resolve_task("ranking", y)


def test_labels_are_encoded_sorted_with_codes_in_that_order():
    target = _inputs.encode_classes(np.array(["b", "c", "a", "b"]), 4)
    assert list(target.classes) == ["a", "b", "c"]
    np.testing.assert_array_equal(target.codes, [1, 2, 0, 1])
    assert not target.ordered


def test_a_categorical_keeps_its_category_order_and_drops_unused_ones():
    y = pd.Categorical(
        ["lo", "hi", "lo"], categories=["hi", "mid", "lo"], ordered=True
    )
    target = _inputs.encode_classes(y, 3)
    assert list(target.classes) == ["hi", "lo"]
    np.testing.assert_array_equal(target.codes, [1, 0, 1])
    assert target.ordered


@pytest.mark.parametrize("missing", [None, np.nan], ids=["None", "NaN"])
def test_a_missing_label_is_refused_at_fit_and_at_scoring(labelled, missing):
    X, y, X_test, y_test = labelled
    broken = y.astype(object)
    broken[0] = missing
    with pytest.raises(ValueError, match="missing classes"):
        _model().fit(X, broken)
    model = _model().fit(X, y)
    broken = y_test.astype(object)
    broken[0] = missing
    for unseen in ("raise", "floor"):
        with pytest.raises(ValueError, match="missing labels"):
            model.evaluate(X_test, broken, unseen=unseen)


def test_an_unseen_label_makes_the_rps_nan_under_floor(labelled):
    X, y, X_test, y_test = labelled
    order = pd.Categorical(y, categories=["lo", "mid", "hi"], ordered=True)
    model = _model().fit(X, order)
    y_test = y_test.astype(object)
    y_test[0] = "new"
    with pytest.warns(lazy.LazyWarning, match="outside the classes"):
        table = model.evaluate(X_test, y_test, unseen="floor")
    assert np.isnan(table["rps"].iloc[0])
    assert np.isfinite(table["cde_loss"].iloc[0])


def test_a_missing_label_raises():
    with pytest.raises(ValueError, match="missing classes"):
        _inputs.encode_classes(np.array(["a", None], dtype=object), 2)


def test_the_tabularizer_reads_classes_through_the_shared_rule():
    from lazy.encoders import tabularizer  # noqa: PLC0415 - only here.

    assert not hasattr(tabularizer, "_are_classes")
    assert _inputs.are_classes(pd.Series(["a", "b"]))
    assert not _inputs.are_classes(np.arange(3))


# -- the categorical distribution ------------------------------------------


@pytest.fixture
def categorical():
    p = np.array([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3], [0.0, 0.0, 1.0]])
    return distributions.CategoricalDistribution(
        p, np.array(["a", "b", "c"], dtype=object), ordered=True
    )


def test_the_mode_is_the_most_probable_class(categorical):
    np.testing.assert_array_equal(categorical.mode(), ["b", "a", "c"])


def test_log_prob_is_the_log_of_each_rows_label(categorical):
    np.testing.assert_allclose(
        categorical.log_prob(["a", "a", "c"]),
        np.log([0.2, 0.6, 1.0]),
        rtol=0,
        atol=1e-15,
    )


def test_an_unknown_label_raises(categorical):
    with pytest.raises(ValueError, match="not among the classes"):
        categorical.codes(["z"])


def test_sampling_follows_the_probabilities_and_the_generator(categorical):
    draws = categorical.rvs(20_000, random_state=np.random.default_rng(1))
    again = categorical.rvs(20_000, random_state=np.random.default_rng(1))
    np.testing.assert_array_equal(draws, again)
    share = (draws[0] == "b").mean()
    # Four binomial standard errors of 0.5 in 20,000 draws.
    assert abs(share - 0.5) < 4 * np.sqrt(0.25 / 20_000)
    assert set(draws[2]) == {"c"}


def test_the_credible_set_takes_the_most_probable_classes_to_coverage(
    categorical,
):
    np.testing.assert_array_equal(
        categorical.credible_set(0.55),
        [[False, True, True], [True, False, False], [False, False, True]],
    )


def _categorical(rows, n_classes=None):
    rows = np.atleast_2d(np.asarray(rows, dtype=float))
    return distributions.CategoricalDistribution(
        rows, np.arange(rows.shape[1] if n_classes is None else n_classes)
    )


def test_a_class_exactly_at_the_coverage_is_left_out_of_the_set():
    dist = _categorical([0.90, 0.06, 0.04])
    np.testing.assert_array_equal(
        dist.credible_set(0.90), [[True, False, False]]
    )
    np.testing.assert_array_equal(
        dist.credible_set(np.nextafter(0.90, 1.0)), [[True, True, False]]
    )


def test_tied_classes_enter_the_set_in_column_order():
    dist = _categorical([0.5, 0.5, 0.0])
    np.testing.assert_array_equal(
        dist.credible_set(0.5), [[True, False, False]]
    )
    np.testing.assert_array_equal(
        dist.credible_set(np.nextafter(0.5, 1.0)), [[True, True, False]]
    )


@pytest.mark.parametrize(
    ("row", "coverage", "expected"),
    [
        ([1.0, 0.0, 0.0], 0.9, [True, False, False]),
        ([0.6, 0.4, 0.0], 0.5, [True, False, False]),
        ([0.6, 0.4, 0.0], 0.9, [True, True, False]),
    ],
)
def test_a_class_without_mass_is_never_in_the_set(row, coverage, expected):
    np.testing.assert_array_equal(
        _categorical(row).credible_set(coverage), [expected]
    )


def test_the_credible_set_of_no_rows_and_of_one_class():
    assert _categorical(np.zeros((0, 3)), n_classes=3).credible_set(
        0.5
    ).shape == (0, 3)
    np.testing.assert_array_equal(
        _categorical([[1.0]]).credible_set(0.5), [[True]]
    )


def test_class_probabilities_of_overflowing_weights_are_their_shares():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        huge = _categorical([[1e308, 1e308], [0.2, 0.8], [1e308, 0.0]])
    np.testing.assert_array_equal(
        huge.probabilities, [[0.5, 0.5], [0.2, 0.8], [1.0, 0.0]]
    )
    ordinary = _categorical([[1.0, 1.0], [0.2, 0.8], [1.0, 0.0]])
    np.testing.assert_array_equal(huge.probabilities, ordinary.probabilities)
    with pytest.raises(ValueError, match="positive total"):
        _categorical([[1e308, 1e308], [0.0, 0.0]])


def test_the_class_scores_of_overflowing_weights_are_those_of_their_shares():
    y = np.array([0, 1, 0, 1])
    huge = np.array([[1e308, 1e308], [1e308, 1e308], [0.2, 0.8], [0.3, 0.7]])
    shares = np.array([[1.0, 1.0], [1.0, 1.0], [0.2, 0.8], [0.3, 0.7]])
    before = huge.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for score in (
            metrics.class_cde_loss,
            metrics.brier_score,
            metrics.log_loss,
            metrics.ranked_probability_score,
            metrics.accuracy,
            metrics.balanced_accuracy,
            metrics.expected_calibration_error,
        ):
            assert score(y, huge) == score(y, shares), score.__name__
        pd.testing.assert_frame_equal(
            metrics.summarize_classes(y, huge, ordered=True),
            metrics.summarize_classes(y, shares, ordered=True),
        )
    assert metrics.brier_score([0], [[1e308, 1e308]]) == 0.5
    np.testing.assert_array_equal(huge, before)


def test_an_ordinal_cdf_and_ppf_invert_each_other(categorical):
    np.testing.assert_allclose(
        categorical.cdf(["a", "b"]),
        [[0.2, 0.7], [0.6, 0.7], [0.0, 0.0]],
        rtol=0,
        atol=1e-15,
    )
    np.testing.assert_array_equal(
        categorical.ppf([0.5, 0.65]), [["b", "b"], ["a", "b"], ["c", "c"]]
    )
    np.testing.assert_array_equal(categorical.median(), ["b", "a", "c"])
    np.testing.assert_array_equal(
        categorical.interval(0.5),
        categorical.ppf([0.25, 0.75]),
    )


def test_an_unordered_distribution_refuses_ordinal_methods():
    dist = distributions.CategoricalDistribution(
        np.array([[0.5, 0.5]]), np.array(["a", "b"])
    )
    for method, arg in (
        ("cdf", ["a"]),
        ("ppf", 0.5),
        ("interval", 0.8),
        ("pit", ["a"]),
    ):
        with pytest.raises(TypeError, match="ordered"):
            getattr(dist, method)(arg)


def test_the_randomized_pit_of_draws_is_uniform():
    rng = np.random.default_rng(5)
    p = rng.dirichlet(np.ones(4), size=4_000)
    dist = distributions.CategoricalDistribution(p, np.arange(4), ordered=True)
    draws = np.array([rng.choice(4, p=row) for row in p])
    pit = dist.pit(draws, random_state=np.random.default_rng(6))
    # Kolmogorov-Smirnov at the 0.1% level for n = 4,000.
    grid = np.sort(pit)
    ks = np.max(np.abs(grid - np.arange(1, grid.size + 1) / grid.size))
    assert ks < 1.95 / np.sqrt(grid.size)


def test_categorical_distributions_concatenate_by_rows(categorical):
    both = distributions.concatenate([categorical[:1], categorical[1:]])
    np.testing.assert_array_equal(both.probabilities, categorical.probabilities)


# -- class scores ----------------------------------------------------------


@pytest.fixture
def scored():
    rng = np.random.default_rng(11)
    p = rng.dirichlet(np.ones(4), size=500)
    classes = np.array(["w", "x", "y", "z"])
    y = classes[rng.integers(0, 4, 500)]
    return y, p, classes


def test_the_class_cde_loss_is_the_brier_score_minus_one(scored):
    y, p, classes = scored
    assert (
        abs(
            metrics.class_cde_loss(y, p, classes)
            - (metrics.brier_score(y, p, classes) - 1)
        )
        <= 1e-10
    )


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        (
            metrics.brier_score,
            lambda y, p, c: sklearn_metrics.brier_score_loss(
                y, p, labels=c, scale_by_half=False
            ),
        ),
        (
            metrics.log_loss,
            lambda y, p, c: sklearn_metrics.log_loss(y, p, labels=c),
        ),
        (
            metrics.accuracy,
            lambda y, p, c: sklearn_metrics.accuracy_score(
                y, c[p.argmax(axis=1)]
            ),
        ),
        (
            metrics.balanced_accuracy,
            lambda y, p, c: sklearn_metrics.balanced_accuracy_score(
                y, c[p.argmax(axis=1)]
            ),
        ),
    ],
    ids=["brier", "log_loss", "accuracy", "balanced_accuracy"],
)
def test_each_class_score_matches_scikit_learn(scored, ours, theirs, request):
    if request.node.callspec.id == "brier" and "labels" not in (
        inspect.signature(sklearn_metrics.brier_score_loss).parameters
    ):
        pytest.skip("scikit-learn's multiclass Brier score needs 1.7 or later")
    y, p, classes = scored
    assert abs(ours(y, p, classes) - theirs(y, p, classes)) <= 1e-10


def test_the_brier_score_matches_its_definition(scored):
    y, p, classes = scored
    onehot = np.eye(len(classes))[np.searchsorted(classes, y)]
    expected = np.mean(np.sum((p - onehot) ** 2, axis=1))
    assert abs(metrics.brier_score(y, p, classes) - expected) <= 1e-10


def test_the_ranked_probability_score_matches_its_definition(scored):
    y, p, classes = scored
    codes = np.searchsorted(classes, y)
    onehot = np.eye(4)[codes]
    expected = np.mean(
        np.sum((np.cumsum(p, 1) - np.cumsum(onehot, 1)) ** 2, axis=1)
    )
    assert abs(metrics.ranked_probability_score(y, p, classes) - expected) <= (
        1e-10
    )


def test_the_calibration_error_keeps_ties_in_one_bin():
    p = np.array([[0.6, 0.4]] * 4)
    first = metrics.expected_calibration_error([0, 0, 1, 1], p, n_bins=2)
    second = metrics.expected_calibration_error([0, 1, 0, 1], p, n_bins=2)
    # One bin of confidence 0.6 and accuracy 0.5.
    assert abs(first - 0.1) <= 1e-12 and abs(second - 0.1) <= 1e-12


def test_the_calibration_error_does_not_depend_on_the_row_order(scored):
    y, p, classes = scored
    # Rounded, so that many rows tie.
    p = np.round(p, 1) + 1e-3
    rng = np.random.default_rng(4)
    expected = metrics.expected_calibration_error(y, p, classes)
    for _ in range(5):
        order = rng.permutation(len(y))
        assert (
            abs(
                metrics.expected_calibration_error(y[order], p[order], classes)
                - expected
            )
            <= 1e-12
        )


def test_a_perfect_calibration_has_no_calibration_error():
    p = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    assert metrics.expected_calibration_error([0, 1, 0], p) == 0.0


def _direct_ece(y_true, probabilities, classes=None, *, n_bins=15):
    """Independent copy of the pre-refactor equal-count ECE formula."""
    p = np.array(probabilities, dtype=np.float64)
    with np.errstate(over="ignore"):
        totals = p.sum(axis=1, keepdims=True)
    overflow = ~np.isfinite(totals)
    if overflow.any():
        peak = p.max(axis=1, keepdims=True)
        p = p / np.where(overflow, peak, 1.0)
        totals = p.sum(axis=1, keepdims=True)
    p = p / totals
    labels = np.arange(p.shape[1]) if classes is None else np.asarray(classes)
    codes = pd.Index(labels, dtype=object).get_indexer(
        pd.Index(np.asarray(y_true), dtype=object)
    )
    top = np.argmax(p, axis=1)
    confidence = p[np.arange(len(top)), top]
    correct = (top == codes).astype(np.float64)
    order = np.argsort(confidence, kind="stable")
    ranked = confidence[order]
    n_rows = len(order)
    size, extra = divmod(n_rows, min(n_bins, n_rows))
    edges = np.arange(1, min(n_bins, n_rows)) * size + np.minimum(
        np.arange(1, min(n_bins, n_rows)), extra
    )
    edges = np.unique(np.searchsorted(ranked, ranked[edges], side="left"))
    error = 0.0
    for rows in np.split(order, edges[edges > 0]):
        error += len(rows) * abs(correct[rows].mean() - confidence[rows].mean())
    return float(error / n_rows)


def test_reliability_returns_the_expected_schema_and_keeps_ties():
    p = np.array([[0.6, 0.4]] * 4 + [[0.9, 0.1]] * 2)
    y = np.array([0, 0, 1, 1, 0, 0])
    table = metrics.reliability(y, p, n_bins=3)
    assert list(table.columns) == ["n", "confidence", "accuracy"]
    assert list(table.index) == list(range(len(table)))
    assert table.dtypes.to_dict() == {
        "n": np.dtype("int64"),
        "confidence": np.dtype("float64"),
        "accuracy": np.dtype("float64"),
    }
    assert table["n"].tolist() == [4, 2]
    assert int(table["n"].sum()) == len(y)
    np.testing.assert_allclose(table["confidence"], [0.6, 0.9], rtol=0, atol=0)
    np.testing.assert_allclose(table["accuracy"], [0.5, 1.0], rtol=0, atol=0)
    weighted = sum(
        int(n) * abs(float(a) - float(c))
        for n, a, c in zip(
            table["n"], table["accuracy"], table["confidence"], strict=True
        )
    ) / len(y)
    ece = metrics.expected_calibration_error(y, p, n_bins=3)
    assert abs(ece - weighted) <= 1e-15


def test_reliability_is_invariant_to_row_order_and_matches_direct_ece(scored):
    y, p, classes = scored
    rounded = np.round(p, 1) + 1e-3
    base = metrics.reliability(y, rounded, classes, n_bins=10)
    order = np.random.default_rng(17).permutation(len(y))
    shuffled = metrics.reliability(y[order], rounded[order], classes, n_bins=10)
    pd.testing.assert_frame_equal(shuffled, base)
    # Permuted classes keep the same table when row sums are invariant.
    perm = np.array([2, 0, 3, 1])
    exact = np.array(
        [
            [0.5, 0.25, 0.125, 0.125],
            [0.125, 0.5, 0.25, 0.125],
            [0.25, 0.125, 0.5, 0.125],
            [0.125, 0.125, 0.125, 0.625],
        ]
    )
    y_exact = classes[[0, 1, 2, 3]]
    pd.testing.assert_frame_equal(
        metrics.reliability(y_exact, exact[:, perm], classes[perm], n_bins=2),
        metrics.reliability(y_exact, exact, classes, n_bins=2),
    )

    rng = np.random.default_rng(23)
    for trial in range(50):
        n_rows = int(rng.choice([1, 2, 5, 14, 15, 16, 40, 120]))
        n_classes = int(rng.integers(2, 6))
        n_bins = int(rng.choice([1, 3, 7, 15, 30]))
        probs = rng.dirichlet(np.ones(n_classes), size=n_rows)
        if trial % 5 == 0:
            probs = np.round(probs, 1) + 1e-2
        if trial % 7 == 0:
            probs[:] = probs[0]
        labels = rng.integers(0, n_classes, size=n_rows)
        cls = np.arange(n_classes)
        if trial % 3 == 0:
            col_perm = rng.permutation(n_classes)
            probs = probs[:, col_perm]
            cls = cls[col_perm]
        got = metrics.expected_calibration_error(
            labels, probs, cls, n_bins=n_bins
        )
        ref = _direct_ece(labels, probs, cls, n_bins=n_bins)
        assert got == ref
        table = metrics.reliability(labels, probs, cls, n_bins=n_bins)
        assert int(table["n"].sum()) == n_rows
        table_ece = float(
            (table["n"] * (table["accuracy"] - table["confidence"]).abs()).sum()
            / n_rows
        )
        assert table_ece == pytest.approx(got, rel=0.0, abs=1e-15)


def test_reliability_handles_overflowing_weights_and_unseen_labels():
    shares = np.array([[0.7, 0.3], [0.2, 0.8], [0.6, 0.4]])
    huge = shares * 1e308
    y = np.array([0, 1, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pd.testing.assert_frame_equal(
            metrics.reliability(y, huge, n_bins=2),
            metrics.reliability(y, shares, n_bins=2),
        )
    assert metrics.expected_calibration_error(y, huge, n_bins=2) == _direct_ece(
        y, shares, n_bins=2
    )

    y_unseen = np.array(["a", "b", "c"])
    classes = np.array(["a", "b"])
    with pytest.raises(ValueError, match="unseen='floor'"):
        metrics.reliability(y_unseen, shares, classes)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = metrics.reliability(
            y_unseen, shares, classes, n_bins=2, unseen="floor"
        )
    assert len(caught) == 1
    assert issubclass(caught[0].category, lazy.LazyWarning)
    assert int(table["n"].sum()) == 3
    with warnings.catch_warnings(record=True) as caught_ece:
        warnings.simplefilter("always")
        ece = metrics.expected_calibration_error(
            y_unseen, shares, classes, n_bins=2, unseen="floor"
        )
    assert len(caught_ece) == 1
    assert issubclass(caught_ece[0].category, lazy.LazyWarning)
    assert ece == _direct_ece(y_unseen, shares, classes, n_bins=2)
    with warnings.catch_warnings(record=True) as caught_summary:
        warnings.simplefilter("always")
        summary = metrics.summarize_classes(
            y_unseen, shares, classes, unseen="floor"
        )
    assert len(caught_summary) == 1
    assert issubclass(caught_summary[0].category, lazy.LazyWarning)
    assert summary["ece"].iloc[0] == _direct_ece(y_unseen, shares, classes)


@pytest.mark.parametrize("bad_bins", [True, False, 1.5, 0, -1])
def test_reliability_and_ece_refuse_invalid_n_bins(bad_bins):
    p = np.array([[0.6, 0.4], [0.3, 0.7]])
    for fn in (metrics.reliability, metrics.expected_calibration_error):
        with pytest.raises(ValueError, match="n_bins must be a positive int"):
            fn([0, 1], p, n_bins=bad_bins)


@pytest.mark.parametrize(
    ("y", "p", "match"),
    [
        ([], np.empty((0, 2)), "must be non-empty"),
        ([0, 1], np.empty((2, 0)), "positive sum"),
        ([], np.empty((0, 0)), "must be non-empty"),
    ],
)
def test_reliability_and_ece_refuse_empty_probabilities(y, p, match):
    for fn in (metrics.reliability, metrics.expected_calibration_error):
        with pytest.raises(ValueError, match=match):
            fn(y, p)


def test_an_unseen_label_raises_unless_floored(scored):
    _, p, classes = scored
    y = np.array(["w"] * 499 + ["q"])
    with pytest.raises(ValueError, match="unseen='floor'"):
        metrics.class_cde_loss(y, p, classes)
    with pytest.warns(lazy.LazyWarning):
        floored = metrics.per_object_class_scores(y, p, classes, unseen="floor")
    # A class of probability 0: its Brier term is sum(p^2) + 1.
    assert abs(floored["brier"][-1] - (np.sum(p[-1] ** 2) + 1)) <= 1e-12
    assert abs(floored["log_loss"][-1] + np.log(metrics.NLL_DENSITY_FLOOR)) <= (
        1e-12
    )


def test_the_torch_categorical_matches_the_numpy_scores(scored):
    torch = pytest.importorskip("torch")
    from lazy.models import _differentiable  # noqa: PLC0415 - as torch.

    y, p, classes = scored
    codes = np.searchsorted(classes, y)
    density = _differentiable.TorchCategorical(torch.tensor(np.log(p)))
    np.testing.assert_allclose(
        density.probabilities().numpy(), p, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        density.log_prob(torch.tensor(codes)).numpy(),
        np.log(p[np.arange(len(p)), codes]),
        rtol=0,
        atol=1e-12,
    )
    assert (
        abs(
            float(density.brier(torch.tensor(codes)).mean())
            - metrics.brier_score(y, p, classes)
        )
        <= 1e-10
    )


# -- stratified bags -------------------------------------------------------


def test_stratum_counts_give_every_class_one_row_then_share_by_size():
    rng = np.random.default_rng(0)
    np.testing.assert_array_equal(
        _members.stratum_counts(np.array([90, 9, 1]), 10, rng), [8, 1, 1]
    )
    np.testing.assert_array_equal(
        _members.stratum_counts(np.array([150, 40, 10]), 20, rng), [15, 4, 1]
    )


def test_a_small_bag_takes_the_largest_classes_ties_at_random():
    sizes = np.array([1, 1, 1, 97])
    picked = set()
    rng = np.random.default_rng(1)
    for _ in range(50):
        counts = _members.stratum_counts(sizes, 3, rng)
        assert counts.sum() == 3 and (counts <= 1).all()
        assert counts[3] == 1
        picked.add(tuple(counts[:3]))
    # Each pair of the three ties is drawn.
    assert picked == {(0, 1, 1), (1, 0, 1), (1, 1, 0)}


def test_stratum_counts_hold_as_many_classes_as_fit_within_sizes():
    rng = np.random.default_rng(2)
    for _ in range(2_000):
        sizes = rng.integers(1, 30, rng.integers(1, 8))
        bag_rows = int(rng.integers(1, sizes.sum() + 1))
        counts = _members.stratum_counts(sizes, bag_rows, rng)
        assert counts.sum() == bag_rows
        assert ((counts >= 0) & (counts <= sizes)).all()
        assert (counts > 0).sum() >= min(bag_rows, sizes.size)


def test_stratified_bags_hold_every_class_in_proportion():
    strata = np.repeat([0, 1, 2], [150, 40, 10])
    bags = _members.draw_bags(6, 20, 200, 0, strata=strata)
    for bag in bags:
        np.testing.assert_array_equal(
            np.bincount(strata[bag], minlength=3), [15, 4, 1]
        )


# -- the model -------------------------------------------------------------


def test_string_labels_fit_and_predict_labels(labelled):
    X, y, X_test, y_test = labelled
    model = _model().fit(X, y)
    assert model.task_ == "classification"
    assert list(model.classes_) == ["hi", "lo", "mid"]
    predicted = model.predict(X_test)
    assert set(predicted) <= set(model.classes_)
    assert (predicted == y_test).mean() > 0.8


def test_predict_proba_is_in_the_order_of_classes(labelled):
    X, y, X_test, _ = labelled
    model = _model().fit(X, y)
    p = model.predict_proba(X_test)
    assert p.shape == (len(X_test), 3)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(
        model.predict(X_test), model.classes_[p.argmax(axis=1)]
    )
    np.testing.assert_allclose(
        np.exp(model.predict_log_proba(X_test)), p, rtol=1e-12
    )


def test_predict_proba_is_exactly_the_distributions_probabilities():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(300, 3))
    y = np.array([f"c{k}" for k in range(10)])[np.arange(300) % 10]
    model = _model(n_estimators=5, bag_size=0.7).fit(X, y)
    X_test = rng.normal(size=(200, 3))
    np.testing.assert_array_equal(
        model.predict_proba(X_test),
        model.predict_distribution(X_test).probabilities,
    )


def test_predict_set_matches_the_distributions_credible_set(labelled):
    X, y, X_test, _ = labelled
    model = _model().fit(X, y)
    np.testing.assert_array_equal(
        model.predict_set(X_test, 0.8),
        model.predict_distribution(X_test).credible_set(0.8),
    )


def test_score_is_minus_the_task_proper_score(labelled):
    X, y, X_test, y_test = labelled
    model = _model().fit(X, y)
    expected = -metrics.brier_score(
        y_test, model.predict_proba(X_test), model.classes_
    )
    assert abs(model.score(X_test, y_test) - expected) <= 1e-12


def test_evaluate_gives_the_class_scores(labelled):
    X, y, X_test, y_test = labelled
    table = _model().fit(X, y).evaluate(X_test, y_test)
    for column in ("cde_loss", "brier", "log_loss", "accuracy", "ece"):
        assert column in table.columns


def test_score_floors_an_unseen_label_only_when_asked(labelled):
    X, y, X_test, y_test = labelled
    model = _model().fit(X, y)
    y_test = y_test.copy()
    y_test[0] = "new"
    with pytest.raises(ValueError, match="unseen='floor'"):
        model.score(X_test, y_test)
    with pytest.warns(lazy.LazyWarning):
        assert np.isfinite(model.score(X_test, y_test, unseen="floor"))


def test_a_classifier_refuses_the_density_methods(labelled):
    X, y, X_test, y_test = labelled
    model = _model().fit(X, y)
    for call in (
        lambda: model.predict_quantiles(X_test, [0.5]),
        lambda: model.predict_interval(X_test, 0.8),
        lambda: model.predict_cdf(X_test),
        lambda: model.predict_pit(X_test, y_test),
        lambda: model.predict_pdf(X_test),
    ):
        with pytest.raises(TypeError):
            call()
    with pytest.raises(ValueError, match="'mode'"):
        model.predict(X_test, method="median")


def test_an_ordinal_classifier_supports_quantiles_interval_cdf_pit_and_median(
    labelled,
):
    from sklearn import preprocessing  # noqa: PLC0415 - only here.

    X, y, X_test, y_test = labelled
    cats = ["lo", "mid", "hi"]
    y_ord = pd.Categorical(y, categories=cats, ordered=True)
    y_test_ord = pd.Categorical(y_test, categories=cats, ordered=True)
    model = _model().fit(X, y_ord)
    dist = model.predict_distribution(X_test)
    assert model.ordered_ is True
    assert list(model.classes_) == cats

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        np.testing.assert_array_equal(model.predict(X_test), dist.mode())
    np.testing.assert_array_equal(
        model.predict(X_test, method="median"), dist.median()
    )
    with pytest.raises(ValueError, match="'mode' or 'median'"):
        model.predict(X_test, method="mean")

    np.testing.assert_array_equal(
        model.predict_quantiles(X_test, [0.16, 0.5, 0.84]),
        dist.ppf([0.16, 0.5, 0.84]),
    )
    np.testing.assert_array_equal(
        model.predict_interval(X_test, 0.8), dist.interval(0.8)
    )
    np.testing.assert_array_equal(
        model.predict_cdf(X_test), dist.cdf(model.classes_)
    )
    with pytest.raises(ValueError, match="not on a grid"):
        model.predict_cdf(X_test, [0.0, 1.0])

    pit = model.predict_pit(X_test, y_test_ord, random_state=7)
    assert pit.shape == (len(X_test),)
    assert np.all((pit >= 0.0) & (pit <= 1.0))
    np.testing.assert_array_equal(pit, dist.pit(y_test_ord, random_state=7))
    assert not np.array_equal(
        pit, model.predict_pit(X_test, y_test_ord, random_state=8)
    )

    piped = lazy.make_pipeline(preprocessing.StandardScaler(), _model())
    piped.fit(X, y_ord)
    np.testing.assert_array_equal(
        piped.predict(X_test, method="median"),
        piped.predict_distribution(X_test).median(),
    )
    np.testing.assert_array_equal(
        piped.predict_quantiles(X_test, [0.25, 0.75]),
        piped.predict_interval(X_test, 0.5),
    )
    np.testing.assert_array_equal(
        piped.predict_cdf(X_test),
        piped.predict_distribution(X_test).cdf(piped.classes_),
    )
    np.testing.assert_array_equal(
        piped.predict_pit(X_test, y_test_ord, random_state=11),
        piped.predict_distribution(X_test).pit(y_test_ord, random_state=11),
    )


def test_a_pickled_classifier_predicts_the_same(labelled):
    X, y, X_test, _ = labelled
    model = _model(bag_size=0.5).fit(X, y)
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(
        again.predict_proba(X_test), model.predict_proba(X_test)
    )
    np.testing.assert_array_equal(again.classes_, model.classes_)


def test_an_old_pickle_without_the_class_parameters_unpickles(labelled):
    X, y, X_test, _ = labelled
    model = _model().fit(X, np.where(y == "hi", 1.0, 0.0))
    state = model.__getstate__()
    for key in (
        "task",
        "class_shuffle",
        "class_prior",
        "class_extension",
        "task_",
    ):
        state.pop(key)
    old = standins.HistogramStandIn.__new__(standins.HistogramStandIn)
    old.__setstate__(state)
    assert old.task == "auto"
    assert old.class_shuffle is True
    assert old.class_prior == "context"
    assert old.class_extension == "auto"
    assert old.task_ == "regression"
    np.testing.assert_array_equal(
        old.predict_proba(X_test), model.predict_proba(X_test)
    )


def test_class_shuffle_changes_the_members_and_is_recorded(labelled):
    X, y, X_test, _ = labelled
    shuffled = _model().fit(X, y)
    fixed = _model(class_shuffle=False).fit(X, y)
    assert shuffled.provenance_["class_shuffle"] is True
    assert fixed.provenance_["class_shuffle"] is False
    assert not np.array_equal(
        shuffled.predict_proba(X_test), fixed.predict_proba(X_test)
    )


def test_bags_of_a_classifier_are_stratified(labelled):
    X, y, _, _ = labelled
    model = _model(n_estimators=4, bag_size=0.2).fit(X, y)
    codes = np.searchsorted(model.classes_, y)
    for group in model.member_groups_:
        for rows in group.member_rows or (group.rows,):
            assert np.unique(codes[rows]).size == 3


def test_chunked_predictions_match_one_pass(labelled):
    X, y, X_test, _ = labelled
    whole = _model(chunk_size=0).fit(X, y).predict_proba(X_test)
    chunked = _model(chunk_size=7).fit(X, y).predict_proba(X_test)
    np.testing.assert_allclose(chunked, whole, rtol=0, atol=1e-12)


def test_a_single_class_answers_it_with_certainty_and_loads_nothing(
    labelled, monkeypatch
):
    X, _, X_test, _ = labelled

    monkeypatch.setattr(standins.HistogramStandIn, "_load_checkpoint", _refuse)
    model = _model().fit(X, ["only"] * len(X))
    np.testing.assert_array_equal(
        model.predict_proba(X_test), np.ones((len(X_test), 1))
    )
    assert (model.predict(X_test) == "only").all()


def test_too_many_classes_fail_before_loading_naming_the_limit(
    labelled, monkeypatch
):
    X, _, _, _ = labelled

    monkeypatch.setattr(standins.HistogramStandIn, "_load_checkpoint", _refuse)
    with pytest.raises(ValueError, match=r"at most 12 classes.*tabpfn"):
        _model(task="classification").fit(X, np.arange(len(X)) % 13)


def test_the_limit_names_the_backends_that_go_further():
    message = _ensemble._class_alternatives(40, "tabfm", "v1.1")
    assert "causilo (ECOC)" in message
    assert "kumo (ECOC)" in message
    assert "tabicl (hierarchical)" in message
    assert "tabpfn at v3 or v3.5 or v3.5-fast (up to 160)" in message
    assert "tabfm" not in message
    assert "limix" not in message
    assert "These will too" not in message


def test_the_limit_names_the_backends_own_other_versions():
    X = np.random.default_rng(0).normal(size=(220, 2))
    with pytest.raises(ValueError) as caught:
        lazy.TabPFNBarDistribution(
            version="v2.5", device="cpu", task="classification"
        ).fit(X, np.arange(220) % 11)
    assert "tabpfn at v3 or v3.5 or v3.5-fast (up to 160)" in str(caught.value)


def test_an_unconfirmed_limit_says_so(monkeypatch):
    monkeypatch.setattr(
        tabpfn.TabPFNBarDistribution,
        "unconfirmed_classes",
        frozenset({"v2.5"}),
    )
    X = np.random.default_rng(0).normal(size=(220, 2))
    with pytest.raises(ValueError, match="at most 10 classes .unconfirmed"):
        lazy.TabPFNBarDistribution(
            version="v2.5", device="cpu", task="classification"
        ).fit(X, np.arange(220) % 11)


def test_the_limit_names_a_backend_that_classifies_apart(monkeypatch):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    planned_cls = type(
        "FutureModel",
        (standins.HistogramStandIn,),
        {
            "max_classes": {"v0": 20},
            "_has_class_head": lambda self: False,
        },
    )
    monkeypatch.setitem(registry.ESTIMATORS, "planned", planned_cls)
    message = _ensemble._class_alternatives(11, "tabfm", "v1.1")
    ready, planned = message.split("once their classifiers")
    assert "standin at v0 (up to 12)" in ready
    assert "tabpfn at v3 or v3.5 or v3.5-fast (up to 160)" in ready
    assert "kumo (ECOC)" in ready
    assert "planned at v0 (up to 20)" in planned


def test_a_version_without_a_class_head_refuses_classes_before_loading(
    monkeypatch,
):
    monkeypatch.delitem(tabpfn._CLASS_RECIPES, "v3")
    cls = registry.ESTIMATORS["tabpfn"]
    monkeypatch.setattr(cls, "_load_checkpoint", _refuse)
    monkeypatch.setattr(cls, "_import_backend", _refuse)
    X = np.random.default_rng(0).normal(size=(30, 2))
    with pytest.raises(NotImplementedError, match="guide/classification.html"):
        cls(version="v3").fit(X, np.array(["a", "b", "c"] * 10))
    with pytest.raises(NotImplementedError, match="guide/classification.html"):
        cls(version="v3", task="classification").fit(X, np.arange(30) % 2 == 0)


@pytest.mark.parametrize("name", sorted(registry.ESTIMATORS))
def test_every_backend_takes_task_and_class_shuffle(name):
    params = registry.ESTIMATORS[name]().get_params()
    assert params["task"] == "auto"
    assert params["class_shuffle"] is True
    assert params["class_prior"] == "context"
    assert params["class_extension"] == "auto"


def test_task_regression_fits_labels_that_are_numbers_as_numbers(labelled):
    X, _, _, _ = labelled
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        model = _model(task="regression").fit(X, X[:, 0] > 0)
    assert model.task_ == "regression"
    assert not hasattr(model, "classes_")


def test_a_regression_is_unchanged_by_the_class_parameters(labelled):
    X, _, X_test, _ = labelled
    z = X[:, 0] + 0.1 * X[:, 1]
    default = _model().fit(X, z).predict_proba(X_test)
    other = _model(
        class_shuffle=False, class_extension="ecoc", task="regression"
    ).fit(X, z)
    np.testing.assert_array_equal(other.predict_proba(X_test), default)


def test_a_pipeline_forwards_the_class_methods(labelled):
    from sklearn import preprocessing  # noqa: PLC0415 - only here.

    X, y, X_test, y_test = labelled
    piped = lazy.make_pipeline(preprocessing.StandardScaler(), _model())
    piped.fit(X, y)
    scaler, model = piped.steps[0][1], piped.steps[-1][1]
    scaled = scaler.transform(X_test)
    np.testing.assert_array_equal(
        piped.predict_set(X_test, 0.8), model.predict_set(scaled, 0.8)
    )
    np.testing.assert_array_equal(
        piped.predict_log_proba(X_test), model.predict_log_proba(scaled)
    )
    assert piped.score(X_test, y_test) == model.score(scaled, y_test)
    assert np.array_equal(piped.classes_, model.classes_)


# -- LazyClassifier --------------------------------------------------------


def test_lazy_classifier_prints_its_own_name_without_its_task():
    assert repr(lazy.LazyClassifier("tabicl", n_estimators=4)) == (
        "LazyClassifier('tabicl', n_estimators=4)"
    )
    assert "task='classification'" in repr(
        lazy.LazyModel("tabicl", task="classification")
    )


def test_lazy_classifier_is_a_classifier_before_it_is_fitted():
    model = lazy.LazyClassifier("tabpfn")
    assert sklearn_base.is_classifier(model)
    assert not sklearn_base.is_regressor(model)
    assert model.get_params()["task"] == "classification"
    assert sklearn_base.clone(model).get_params() == model.get_params()


def test_lazy_classifier_refuses_another_task(labelled):
    X, y, _, _ = labelled
    with pytest.raises(ValueError, match="must be 'classification'"):
        lazy.LazyClassifier("tabpfn", task="regression").fit(X, y)


def test_lazy_classifier_delegates_to_the_backend(labelled, monkeypatch):
    X, y, X_test, _ = labelled
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    model = lazy.LazyClassifier("standin", n_estimators=3, progress=False)
    model.fit(X, y)
    direct = _model(task="classification").fit(X, y)
    np.testing.assert_array_equal(
        model.predict_proba(X_test), direct.predict_proba(X_test)
    )
    np.testing.assert_array_equal(model.classes_, direct.classes_)
    assert (
        abs(
            model.score(X_test, y[: len(X_test)])
            - direct.score(X_test, y[: len(X_test)])
        )
        <= 1e-12
    )


def test_cross_val_score_splits_a_lazy_classifier_by_class(
    labelled, monkeypatch
):
    X, y, _, _ = labelled
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    seen = []
    original = standins.HistogramStandIn._fit_class_group

    def record(self, X, codes, group):
        seen.append(np.bincount(codes, minlength=3))
        return original(self, X, codes, group)

    monkeypatch.setattr(standins.HistogramStandIn, "_fit_class_group", record)
    model = lazy.LazyClassifier("standin", n_estimators=1, progress=False)
    scores = model_selection.cross_val_score(model, X, y, cv=3)
    assert np.isfinite(scores).all()
    counts = np.bincount(np.searchsorted(["hi", "lo", "mid"], y))
    for fold in seen:
        np.testing.assert_allclose(fold, counts * 2 / 3, atol=1)


def _ordered_classification_data(
    categories: list[Any], *, as_series: bool = False
) -> tuple[np.ndarray, Any]:
    """Builds 3-class features and an ordered categorical in category order."""
    rng = np.random.default_rng(0)
    features = np.vstack(
        [
            rng.normal(-3.0, 0.5, (20, 2)),
            rng.normal(0.0, 0.5, (20, 2)),
            rng.normal(3.0, 0.5, (20, 2)),
        ]
    )
    raw: list[Any] = []
    for label in categories:
        raw.extend([label] * 20)
    target: Any = pd.Categorical(raw, categories=categories, ordered=True)
    if as_series:
        target = pd.Series(target)
    return features, target


def _direct_nll(estimator: Any, features: np.ndarray, target: Any) -> float:
    """Mean log probability at the true labels' columns in ``classes_``."""
    proba = estimator.predict_proba(features)
    cols = _inputs.label_codes(target, estimator.classes_, n_rows=len(features))
    picked = proba[np.arange(len(features)), cols]
    floored = np.maximum(picked, metrics.NLL_DENSITY_FLOOR)
    return float(np.mean(np.log(floored)))


@pytest.mark.parametrize("categories", [["c", "b", "a"], [3, 1, 2]])
@pytest.mark.parametrize("as_series", [False, True])
def test_density_scorer_nll_matches_indexed_log_probs_on_ordered_folds(
    categories, as_series, monkeypatch
):
    from sklearn import preprocessing  # noqa: PLC0415 - only here.

    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    X, y = _ordered_classification_data(categories, as_series=as_series)
    scorer = metrics.density_scorer("nll")

    for estimator in (
        lazy.LazyClassifier("standin", n_estimators=1, progress=False),
        lazy.make_pipeline(
            preprocessing.StandardScaler(),
            lazy.LazyClassifier("standin", n_estimators=1, progress=False),
        ),
    ):
        fitted = sklearn_base.clone(estimator).fit(X, y)
        assert list(fitted.classes_) == categories
        final = fitted[-1] if hasattr(fitted, "__getitem__") else fitted
        assert final.ordered_ is True
        expected = _direct_nll(fitted, X, y)
        np.testing.assert_allclose(
            scorer(fitted, X, y), expected, rtol=1e-12, atol=1e-12
        )
        order = np.argsort(fitted.classes_)
        reordered = -sklearn_metrics.log_loss(
            y,
            fitted.predict_proba(X)[:, order],
            labels=fitted.classes_[order],
        )
        np.testing.assert_allclose(reordered, expected, rtol=1e-12, atol=1e-12)

        cv = model_selection.StratifiedKFold(
            n_splits=3, shuffle=True, random_state=0
        )
        fold_scores = model_selection.cross_val_score(
            estimator, X, y, cv=cv, scoring=scorer
        )
        expected_folds = []
        for train_idx, test_idx in cv.split(X, y):
            y_train = y.iloc[train_idx] if as_series else y[train_idx]
            y_test = y.iloc[test_idx] if as_series else y[test_idx]
            fold_est = sklearn_base.clone(estimator).fit(X[train_idx], y_train)
            assert list(fold_est.classes_) == categories
            expected_folds.append(_direct_nll(fold_est, X[test_idx], y_test))
        np.testing.assert_allclose(
            fold_scores, expected_folds, rtol=1e-12, atol=1e-12
        )


class _FixedClassDummy(lazy.base.BaseDensityRegressor):
    """Returns fixed class probabilities for closed-form scorer checks."""

    def __init__(self, probabilities, y_grid=None):
        self.probabilities = probabilities
        self.y_grid = y_grid

    def _fit(self, X, y):
        del X, y
        raise AssertionError("expected classification")

    def _predict_pdf(self, X, grid):
        del X, grid
        raise AssertionError("expected classification")

    def _fit_classes(self, X, y):
        del X, y

    def _predict_class_proba(self, X):
        return np.asarray(self.probabilities, dtype=np.float64)[: len(X)]


@pytest.mark.parametrize("categories", [["a", "b"], ["b", "a"]])
def test_density_scorer_brier_matches_twice_sklearn_binary_loss(categories):
    X = np.zeros((4, 2))
    y = pd.Categorical(
        [categories[0], categories[1], categories[0], categories[1]],
        categories=categories,
        ordered=False,
    )
    proba = np.array([[0.8, 0.2], [0.3, 0.7], [0.4, 0.6], [0.1, 0.9]])
    model = _FixedClassDummy(proba).fit(X, y)
    expected = -2.0 * sklearn_metrics.brier_score_loss(
        y, proba[:, 1], pos_label=model.classes_[1]
    )
    actual = metrics.density_scorer("brier")(model, X, y)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_brier_and_log_loss_ignore_class_order_while_rps_follows_it():
    X = np.zeros((3, 2))
    y_values = ["a", "b", "c"]
    order_1 = ["a", "b", "c"]
    order_2 = ["c", "a", "b"]
    perm = [2, 0, 1]
    proba_1 = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.05, 0.25, 0.7]])
    proba_2 = proba_1[:, perm]
    y_1 = pd.Categorical(y_values, categories=order_1, ordered=True)
    y_2 = pd.Categorical(y_values, categories=order_2, ordered=True)
    model_1 = _FixedClassDummy(proba_1).fit(X, y_1)
    model_2 = _FixedClassDummy(proba_2).fit(X, y_2)

    for name in ("brier", "log_loss"):
        scorer = metrics.density_scorer(name)
        np.testing.assert_allclose(
            scorer(model_1, X, y_1),
            scorer(model_2, X, y_2),
            rtol=1e-12,
            atol=1e-12,
        )
    expected_log_loss = -sklearn_metrics.log_loss(y_1, proba_1, labels=order_1)
    log_loss_score = metrics.density_scorer("log_loss")(model_1, X, y_1)
    np.testing.assert_allclose(
        log_loss_score, expected_log_loss, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        log_loss_score,
        metrics.density_scorer("nll")(model_1, X, y_1),
        rtol=1e-12,
        atol=1e-12,
    )
    rps = metrics.density_scorer("rps")
    assert rps(model_1, X, y_1) != pytest.approx(rps(model_2, X, y_2))


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize(
    ("forecast_class", "expected_brier", "expected_rps"),
    [(1, -2.0, -1.0), (2, -2.0, -2.0)],
)
def test_three_class_closed_form_brier_rps_and_auto_oracles(
    ordered, forecast_class, expected_brier, expected_rps
):
    categories = [0, 1, 2]
    X = np.zeros((3, 2))
    y_fit = pd.Categorical(categories, categories=categories, ordered=ordered)
    proba = np.zeros((3, 3))
    proba[:, forecast_class] = 1.0
    model = _FixedClassDummy(proba).fit(X, y_fit)
    y_eval = np.array([0])
    X_eval = X[:1]

    brier = metrics.density_scorer("brier")(model, X_eval, y_eval)
    auto = pickle.loads(pickle.dumps(metrics.density_scorer()))(
        model, X_eval, y_eval
    )
    assert brier == pytest.approx(expected_brier, abs=1e-12)
    if ordered:
        rps = metrics.density_scorer("rps")(model, X_eval, y_eval)
        crps = metrics.density_scorer("crps")(model, X_eval, y_eval)
        assert rps == pytest.approx(expected_rps, abs=1e-12)
        assert crps == pytest.approx(expected_rps, abs=1e-12)
        assert auto == pytest.approx(expected_rps, abs=1e-12)
    else:
        assert auto == pytest.approx(expected_brier, abs=1e-12)


@pytest.mark.parametrize(
    ("score", "expected_terms"),
    [("rps", ("rps", "nominal")), ("crps", ("crps", "rps", "nominal"))],
)
def test_nominal_classifier_refuses_rps_and_crps_scorers(score, expected_terms):
    X = np.zeros((3, 2))
    y = pd.Categorical(["a", "b", "c"], categories=["a", "b", "c"])
    model = _FixedClassDummy(np.full((3, 3), 1.0 / 3.0)).fit(X, y)
    scorer = metrics.density_scorer(score)
    pattern = "".join(f"(?=.*{term})" for term in expected_terms)
    with pytest.raises(ValueError, match=pattern):
        scorer(model, X, y)


@pytest.mark.parametrize("ordered", [False, True])
def test_default_density_scorer_works_with_pipeline_and_calibrated_classifier(
    ordered, monkeypatch
):
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    y = pd.Categorical(
        ["c", "a", "b"], categories=["c", "a", "b"], ordered=ordered
    )
    proba = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]])
    pipe = lazy.make_pipeline(
        preprocessing.StandardScaler(), _FixedClassDummy(proba)
    ).fit(X, y)
    cal = lazy.calibration.CalibratedClassifier.from_fitted(
        pipe, method=None, conformal=None
    )
    expected_name = "rps" if ordered else "brier"
    asked = []
    class_terms = metrics._class_terms

    def recorded(
        probabilities, codes, names, *, floor=metrics.NLL_DENSITY_FLOOR
    ):
        asked.append(tuple(names))
        return class_terms(probabilities, codes, names, floor=floor)

    monkeypatch.setattr(metrics, "_class_terms", recorded)
    auto = pickle.loads(pickle.dumps(metrics.density_scorer()))
    explicit = metrics.density_scorer(expected_name)
    for estimator in (pipe, cal):
        assert auto(estimator, X, y) == explicit(estimator, X, y)
    assert set(asked) == {(expected_name,)}


# -- checkpoints -----------------------------------------------------------


def test_every_pinned_checkpoint_keeps_its_key_and_task():
    both = {
        "limix:v2",
        "tabfm:v1.0",
        "tabfm:v1.1",
        "tabpfn:v3.5",
        "tabpfn:v3.5-fast",
        "tabpoint:v1",
    }
    for key, spec in _hub.CHECKPOINTS.items():
        assert spec.key == key
        if spec.task == "classification":
            assert key.endswith(":classifier")
            assert f"{spec.backend}:{spec.version}" in _hub.CHECKPOINTS
        else:
            assert spec.task == ("both" if key in both else "regression")
            assert key == f"{spec.backend}:{spec.version}"


def test_a_classifier_checkpoint_is_filed_apart_from_its_regressor():
    spec = _hub.get_checkpoint("tabpfn")
    import dataclasses  # noqa: PLC0415 - only here.

    classifier = dataclasses.replace(spec, task="classification")
    assert classifier.key == f"{spec.key}:classifier"
    assert dataclasses.replace(spec, task="both").key == spec.key


# -- the exported checks ---------------------------------------------------


CLASS_CHECKS = (
    "class_api",
    "the_class_limit_is_checked_before_loading",
    "a_single_class_loads_no_weights",
)


@pytest.mark.parametrize("label", CLASS_CHECKS)
def test_the_class_checks_pass_on_the_stand_in(label, monkeypatch):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    testing.backend_checks("standin", n_estimators=2)[label]()


# The fakes have no classifier, so a backend whose default version
# classifies (TabICL, TabPFN) runs class_api on upstream's code, on small
# random networks, in test_upstream_classifiers.py, which also checks refusal
# on a version patched to lack a classifier.
_FAKE_CLASS_CHECKS = []
for _name, _cls in sorted(registry.ESTIMATORS.items()):
    _skipped = {"class_api"} if _cls()._has_class_head() else set()
    _FAKE_CLASS_CHECKS.extend(
        (_name, label) for label in CLASS_CHECKS if label not in _skipped
    )


@pytest.mark.parametrize(("name", "label"), _FAKE_CLASS_CHECKS)
def test_the_class_checks_pass_on_every_backend_without_a_class_head(
    name, label, monkeypatch
):
    pytest.importorskip("torch")
    fakes.install(name, monkeypatch)
    try:
        testing.backend_checks(name, **fakes.settings(name))[label]()
    except unittest.SkipTest:
        # Only a limit the version's package goes past is skipped.
        assert label == "the_class_limit_is_checked_before_loading"
        cls = registry.ESTIMATORS[name]
        assert cls(**fakes.settings(name)).version in cls.many_classes


def test_the_class_api_check_fails_a_backend_that_ignores_class_shuffle(
    monkeypatch,
):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    original = _ensemble.ContextEnsembleEstimator._fit_classes

    def forget(self, X, y):
        original(self, X, y)
        self.provenance_.pop("class_shuffle")

    monkeypatch.setattr(standins.HistogramStandIn, "_fit_classes", forget)
    with pytest.raises(AssertionError, match="class_shuffle"):
        testing.backend_checks("standin", n_estimators=2)["class_api"]()


@pytest.mark.parametrize("ordered", [False, True], ids=["unordered", "ordered"])
def test_categorical_order_and_task_overrides_agree_across_entry_points(
    ordered, monkeypatch
):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    rng = np.random.default_rng(11)
    X_np = rng.normal(size=(75, 2))
    X_df = pd.DataFrame(
        {"a": X_np[:, 0], "b": X_np[:, 1], "c": np.ones(len(X_np))}
    )
    labels = np.array(["c", "b", "a"] * 25)
    y_cat = pd.Categorical(
        labels, categories=["c", "unused", "b", "a"], ordered=ordered
    )

    direct = _model(n_estimators=2).fit(X_df, y_cat)
    expected_proba = direct.predict_proba(X_df.iloc[:6])
    expected_classes = ["c", "b", "a"]
    assert list(direct.classes_) == expected_classes
    assert direct.ordered_ is ordered

    entry_points = [
        lazy.LazyModel("standin", n_estimators=2, progress=False),
        lazy.LazyClassifier("standin", n_estimators=2, progress=False),
        lazy.LazyEnsembleModel(
            [lazy.LazyModel("standin", n_estimators=2, progress=False)],
            pooling="linear",
        ),
        lazy.make_pipeline(
            preprocessing.FunctionTransformer(),
            lazy.LazyModel("standin", n_estimators=2, progress=False),
        ),
        lazy.CalibratedClassifier(
            lazy.LazyModel("standin", n_estimators=2, progress=False),
            method=None,
            conformal=None,
        ),
    ]
    for est in entry_points:
        fitted = est.fit(X_df, y_cat)
        final = fitted[-1] if hasattr(fitted, "__getitem__") else fitted
        assert list(fitted.classes_) == expected_classes
        assert final.ordered_ is ordered
        assert final.task_ == "classification"
        np.testing.assert_allclose(
            fitted.predict_proba(X_df.iloc[:6]),
            expected_proba,
            rtol=1e-12,
            atol=1e-12,
        )

    X_tab = X_df.assign(
        notes=rng.choice(["red", "blue", "green"], size=len(X_df))
    )
    tab_pipe = lazy.make_pipeline(
        lazy.Tabularizer(
            {"notes": lazy.Source("text_hashing", columns=1)},
            n_columns=2,
            table="corr",
        ),
        lazy.LazyModel("standin", n_estimators=2, progress=False),
    ).fit(X_tab, y_cat)
    assert list(tab_pipe.classes_) == expected_classes
    assert tab_pipe[-1].ordered_ is ordered
    assert tab_pipe[-1].task_ == "classification"
    tab_probs = tab_pipe.predict_proba(X_tab.iloc[:6])
    assert tab_probs.shape == (6, 3)
    np.testing.assert_allclose(tab_probs.sum(axis=1), 1.0, atol=1e-12)

    # Explicit overrides agree on integers, floats, booleans, and numeric text.
    y_int = np.tile([0, 1, 2], 25)
    y_flt = y_int.astype(float) + 0.5
    clf_int = lazy.LazyClassifier("standin", n_estimators=2, progress=False)
    clf_int.fit(X_df, y_int)
    model_cls = lazy.LazyModel(
        "standin", task="classification", n_estimators=2, progress=False
    ).fit(X_df, y_int)
    ens_cls = lazy.LazyEnsembleModel(
        ["standin"], task="classification", pooling="linear"
    )
    ens_cls.set_params(standin__n_estimators=2, standin__progress=False)
    ens_cls.fit(X_df, y_int)
    pipe_cls = lazy.make_pipeline(
        lazy.Tabularizer(
            {"notes": lazy.Source("text_hashing", columns=1)},
            n_columns=2,
            table="corr",
        ),
        lazy.LazyClassifier("standin", n_estimators=2, progress=False),
    ).fit(X_tab, y_int)
    for est in (clf_int, model_cls, ens_cls, pipe_cls):
        final = est[-1] if hasattr(est, "__getitem__") else est
        assert final.task_ == "classification"
        np.testing.assert_array_equal(est.classes_, [0, 1, 2])
    clf_flt = lazy.LazyClassifier(
        "standin", n_estimators=2, progress=False
    ).fit(X_df, y_flt)
    np.testing.assert_allclose(clf_flt.classes_, [0.5, 1.5, 2.5])

    y_bool = X_np[:, 0] > 0
    y_num_text = np.round(X_np[:, 0], 2).astype(str)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", lazy.LazyWarning)
        reg_model = lazy.LazyModel(
            "standin", task="regression", n_estimators=2, progress=False
        ).fit(X_df, y_bool)
        reg_ens = lazy.LazyEnsembleModel(["standin"], task="regression").fit(
            X_df, y_bool
        )
        reg_pipe = lazy.make_pipeline(
            lazy.Tabularizer(
                {"notes": lazy.Source("text_hashing", columns=1)},
                n_columns=2,
                table="corr",
            ),
            lazy.LazyModel(
                "standin", task="regression", n_estimators=2, progress=False
            ),
        ).fit(X_tab, y_num_text)
    assert reg_model.task_ == "regression"
    assert reg_ens.task_ == "regression"
    assert reg_pipe[-1].task_ == "regression"


@pytest.mark.parametrize("ordered", [False, True])
def test_classifier_and_pipeline_keep_mode_default_without_warning(
    labelled, ordered
):
    from sklearn import preprocessing  # noqa: PLC0415 - only here.

    X, y, X_test, y_test = labelled
    if ordered:
        cats = ["lo", "mid", "hi"]
        y = pd.Categorical(y, categories=cats, ordered=True)
        y_test = pd.Categorical(y_test, categories=cats, ordered=True)
    for template in (
        standins.HistogramStandIn(n_estimators=2, progress=False),
        lazy.make_pipeline(
            preprocessing.StandardScaler(),
            standins.HistogramStandIn(n_estimators=2, progress=False),
        ),
    ):
        est = template.fit(X, y)
        dist = est.predict_distribution(X_test)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            pred = est.predict(X_test)
            table = est.evaluate(X_test, y_test)
        np.testing.assert_array_equal(pred, dist.mode())
        np.testing.assert_array_equal(pred, est.predict(X_test, method="mode"))
        assert "cde_loss" in table.columns
        with pytest.raises(ValueError, match="'mode'"):
            est.evaluate(X_test, y_test, method="median")
