# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for the single-column missing-value docs recipe."""

import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest
import standins

_SNIPPET_PATH = (
    pathlib.Path(__file__).resolve().parents[2]
    / "docs"
    / "snippets"
    / "missing_values.py"
)


def _load_snippet():
    spec = importlib.util.spec_from_file_location(
        "docs_snippet_missing_values", _SNIPPET_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_pair(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n_train, n_query = 40, 5
    x0_tr = rng.normal(size=n_train)
    x1_tr = rng.normal(size=n_train)
    mass_tr = 1.0 + 2.0 * x0_tr + 0.2 * rng.normal(size=n_train)
    mass_tr[:3] = np.nan
    grade_vals_tr = np.where(
        x0_tr < -0.3, "low", np.where(x0_tr > 0.3, "high", "mid")
    )
    grade_obj_tr = grade_vals_tr.astype(object)
    grade_obj_tr[:3] = np.nan
    grade_tr = pd.Categorical(
        grade_obj_tr,
        categories=["low", "mid", "high"],
        ordered=False,
    )
    train = pd.DataFrame(
        {
            "x0": x0_tr,
            "x1": x1_tr,
            "mass": mass_tr,
            "derived": mass_tr * 10.0,
            "grade": grade_tr,
        }
    )

    x0_q = rng.normal(size=n_query)
    x1_q = rng.normal(size=n_query)
    mass_q = np.array([10.0, np.nan, 20.0, np.nan, 30.0])
    grade_q = pd.Categorical(
        ["high", np.nan, "low", "mid", np.nan],
        categories=["low", "mid", "high"],
        ordered=False,
    )
    query = pd.DataFrame(
        {
            "x0": x0_q,
            "x1": x1_q,
            "mass": mass_q,
            "derived": mass_q * 10.0,
            "grade": grade_q,
        },
        index=["a", "a", "b", "c", "c"],
    )
    return train, query


def test_numeric_and_categorical_preserve_duplicates_and_observed():
    recipe = _load_snippet()
    train, query = _make_pair()
    train_before = train.copy(deep=True)
    query_before = query.copy(deep=True)
    estimator = standins.HistogramStandIn(
        n_estimators=2, random_state=0, progress=False
    )

    reg = recipe.predict_missing_column(
        train,
        query,
        "mass",
        task="regression",
        estimator=estimator,
        drop=("derived",),
    )
    np.testing.assert_array_equal(reg.positions, [1, 3])
    assert list(reg.index) == ["a", "c"]
    assert reg.categories is None
    one_reg = reg.for_position(1)
    assert np.isfinite(one_reg.median()[0])
    lo, hi = one_reg.interval(0.9)[0]
    assert lo <= hi
    with pytest.raises(KeyError, match="0"):
        reg.for_position(0)

    filled_reg = recipe.fill_missing_column(query, reg)
    np.testing.assert_array_equal(
        filled_reg["mass"].to_numpy()[[0, 2, 4]], [10.0, 20.0, 30.0]
    )
    np.testing.assert_allclose(
        filled_reg["mass"].to_numpy()[[1, 3]], reg.distribution.median()
    )

    clf = recipe.predict_missing_column(
        train,
        query,
        "grade",
        task="classification",
        estimator=estimator,
        drop=("derived",),
    )
    np.testing.assert_array_equal(clf.positions, [1, 4])
    assert list(clf.index) == ["a", "c"]
    assert list(clf.categories) == ["low", "mid", "high"]
    assert clf.ordered is False
    one_clf = clf.for_position(4)
    np.testing.assert_allclose(one_clf.probabilities.sum(axis=1), [1.0])

    filled_clf = recipe.fill_missing_column(query, clf)
    assert list(filled_clf["grade"].cat.categories) == ["low", "mid", "high"]
    assert filled_clf["grade"].cat.ordered is False
    assert filled_clf["grade"].iloc[[0, 2, 3]].tolist() == [
        "high",
        "low",
        "mid",
    ]
    assert filled_clf["grade"].iloc[[1, 4]].tolist() == list(
        clf.distribution.mode()
    )

    pd.testing.assert_frame_equal(train, train_before)
    pd.testing.assert_frame_equal(query, query_before)


def test_no_missing_query_entries_skips_prediction():
    recipe = _load_snippet()
    train, query = _make_pair()
    complete = query.copy(deep=True)
    complete["mass"] = [1.0, 2.0, 3.0, 4.0, 5.0]
    calls: list[int] = []

    class _CountingStandIn(standins.HistogramStandIn):
        def predict_distribution(self, X, *args, **kwargs):
            calls.append(len(X))
            return super().predict_distribution(X, *args, **kwargs)

    estimator = _CountingStandIn(n_estimators=2, random_state=0, progress=False)
    pred = recipe.predict_missing_column(
        train,
        complete,
        "mass",
        task="regression",
        estimator=estimator,
        drop=("derived",),
    )
    assert pred.distribution is None
    assert len(pred.positions) == 0
    assert calls == []
    filled = recipe.fill_missing_column(complete, pred)
    pd.testing.assert_frame_equal(filled, complete)


def test_no_observed_training_targets_raises_identifying_the_column():
    recipe = _load_snippet()
    train, query = _make_pair()
    train["mass"] = np.nan
    estimator = standins.HistogramStandIn(
        n_estimators=2, random_state=0, progress=False
    )
    with pytest.raises(ValueError, match="mass"):
        recipe.predict_missing_column(
            train,
            query,
            "mass",
            task="regression",
            estimator=estimator,
            drop=("derived",),
        )


def test_changing_held_out_truths_cannot_alter_fit_or_predictions():
    recipe = _load_snippet()
    train, query = _make_pair()
    mutated_mass = query.copy(deep=True)
    mutated_mass["mass"] = np.where(mutated_mass["mass"].notna(), 1e6, np.nan)
    mutated_mass["derived"] = -1e9

    mutated_grade = query.copy(deep=True)
    mutated_grade_vals = np.asarray(mutated_grade["grade"], dtype=object)
    mutated_grade_vals[mutated_grade["grade"].notna().to_numpy()] = "high"
    mutated_grade["grade"] = pd.Categorical(
        mutated_grade_vals,
        categories=["low", "mid", "high"],
        ordered=False,
    )
    mutated_grade["derived"] = -1e9
    estimator = standins.HistogramStandIn(
        n_estimators=2, random_state=0, progress=False
    )

    reg_a = recipe.predict_missing_column(
        train,
        query,
        "mass",
        task="regression",
        estimator=estimator,
        drop=("derived",),
    )
    reg_b = recipe.predict_missing_column(
        train,
        mutated_mass,
        "mass",
        task="regression",
        estimator=estimator,
        drop=("derived",),
    )
    np.testing.assert_array_equal(
        reg_a.distribution.median(), reg_b.distribution.median()
    )

    clf_a = recipe.predict_missing_column(
        train,
        query,
        "grade",
        task="classification",
        estimator=estimator,
        drop=("derived",),
    )
    clf_b = recipe.predict_missing_column(
        train,
        mutated_grade,
        "grade",
        task="classification",
        estimator=estimator,
        drop=("derived",),
    )
    np.testing.assert_array_equal(
        clf_a.distribution.probabilities, clf_b.distribution.probabilities
    )
