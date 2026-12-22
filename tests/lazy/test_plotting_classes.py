# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for classifier calibration and per-object probability plots."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn import datasets
from sklearn import linear_model
from sklearn import model_selection

from lazy import metrics
from lazy import plotting


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _texts_overlap(fig, texts):
    """Checks whether any two visible axis texts overlap in display pixels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [
        txt.get_window_extent(renderer=renderer)
        for txt in texts
        if txt.get_visible() and txt.get_text().strip()
    ]
    for i, left in enumerate(boxes):
        for right in boxes[i + 1 :]:
            if left.overlaps(right):
                return True
    return False


def _diagonal_line(ax):
    return next(
        line for line in ax.lines if line.get_gid() == "lazy_one_to_one"
    )


def test_plot_reliability_matches_metrics_table_and_marks():
    y_true = np.array(["a", "b", "a", "a", "b", "b", "a", "b"])
    probs = np.array(
        [
            [0.95, 0.05],
            [0.10, 0.90],
            [0.80, 0.20],
            [0.40, 0.60],
            [0.55, 0.45],
            [0.15, 0.85],
            [0.70, 0.30],
            [0.35, 0.65],
        ]
    )
    table = metrics.reliability(y_true, probs, classes=["a", "b"], n_bins=3)
    fig, ax = plt.subplots()
    returned = plotting.plot_reliability(
        table, ax=ax, label="model", alpha=0.7, linewidth=1.5
    )
    assert returned is ax

    diag = _diagonal_line(ax)
    assert diag.get_xdata()[0] == 0.0
    assert diag.get_xdata()[-1] == 1.0
    np.testing.assert_array_equal(diag.get_xdata(), diag.get_ydata())

    data_lines = [line for line in ax.lines if line.get_label() == "model"]
    assert len(data_lines) == 1
    line = data_lines[0]
    order = np.argsort(table["confidence"].to_numpy(), kind="mergesort")
    np.testing.assert_allclose(
        line.get_xdata(),
        table["confidence"].to_numpy()[order],
        rtol=0.0,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        line.get_ydata(),
        table["accuracy"].to_numpy()[order],
        rtol=0.0,
        atol=1e-15,
    )
    assert line.get_alpha() == pytest.approx(0.7)
    assert line.get_linewidth() == pytest.approx(1.5)

    points = ax.collections[0]
    np.testing.assert_allclose(
        points.get_offsets(),
        np.column_stack(
            [
                table["confidence"].to_numpy()[order],
                table["accuracy"].to_numpy()[order],
            ]
        ),
        rtol=0.0,
        atol=1e-15,
    )
    sizes = points.get_sizes()
    assert np.all((sizes >= 16.0) & (sizes <= 90.0))
    assert not _texts_overlap(fig, ax.texts)
    assert len(ax.texts) == 1
    assert ax.texts[0].get_parse_math() is False
    assert "n =" in ax.texts[0].get_text()
    assert "per bin" in ax.texts[0].get_text()
    assert ax.get_xlabel()
    assert ax.get_ylabel()


def test_plot_reliability_two_models_share_axes_without_overlap():
    first = pd.DataFrame(
        {
            "n": [10, 40, 20],
            "confidence": [0.2, 0.5, 0.9],
            "accuracy": [0.25, 0.5, 0.85],
        }
    )
    second = pd.DataFrame(
        {
            "n": [30, 30, 30],
            "confidence": [0.25, 0.55, 0.85],
            "accuracy": [0.3, 0.6, 0.9],
        }
    )
    fig, ax = plt.subplots()
    plotting.plot_reliability(first, ax=ax, label="A", lw=1.2)
    plotting.plot_reliability(second, ax=ax, label="B")

    diagonals = [ln for ln in ax.lines if ln.get_gid() == "lazy_one_to_one"]
    assert len(diagonals) == 1
    curve_a = next(ln for ln in ax.lines if ln.get_label() == "A")
    curve_b = next(ln for ln in ax.lines if ln.get_label() == "B")
    assert curve_a.get_color() != curve_b.get_color()
    assert curve_a.get_linewidth() == pytest.approx(1.2)

    sizes_a = ax.collections[0].get_sizes()
    assert sizes_a[1] > sizes_a[2] > sizes_a[0]
    assert np.allclose(ax.collections[1].get_sizes(), 90.0)
    assert not _texts_overlap(fig, ax.texts)
    count_text = ax.texts[0].get_text()
    assert "A: n = 10 to 40 per bin" in count_text
    assert "B: n = 30 per bin" in count_text


def test_plot_reliability_digits_has_visible_points_and_no_text_overlap():
    digits = datasets.load_digits()
    X_tr, X_te, y_tr, y_te = model_selection.train_test_split(
        digits.data, digits.target, test_size=0.5, random_state=0
    )
    clf = linear_model.LogisticRegression(max_iter=2000).fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)
    table = metrics.reliability(y_te, probs, classes=clf.classes_, n_bins=15)

    ax = plotting.plot_reliability(table, label="logreg")
    sizes = ax.collections[0].get_sizes()
    assert sizes.size == len(table)
    assert np.all(np.isfinite(sizes) & (sizes >= 16.0))
    assert not _texts_overlap(ax.figure, ax.texts)
    assert "n =" in ax.texts[0].get_text()


def test_plot_reliability_many_bins_ties_and_validation_errors():
    n_bins = 12
    table = pd.DataFrame(
        {
            "n": np.arange(1, n_bins + 1),
            "confidence": np.linspace(0.05, 0.95, n_bins),
            "accuracy": np.linspace(0.0, 1.0, n_bins),
        }
    )
    ax = plotting.plot_reliability(table)
    assert len(ax.texts) == 1
    assert ax.collections[0].get_sizes().size == n_bins
    assert not _texts_overlap(ax.figure, ax.texts)

    tied = pd.DataFrame(
        {"n": [5, 5], "confidence": [0.7, 0.7], "accuracy": [0.6, 0.8]}
    )
    tied_ax = plotting.plot_reliability(tied)
    np.testing.assert_allclose(
        tied_ax.collections[0].get_offsets(), [[0.7, 0.6], [0.7, 0.8]]
    )
    tied_ax.figure.canvas.draw()

    with pytest.raises(ValueError, match="DataFrame"):
        plotting.plot_reliability([1, 2, 3])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing required columns"):
        plotting.plot_reliability(pd.DataFrame({"n": [1], "confidence": [0.5]}))
    with pytest.raises(ValueError, match="non-empty"):
        plotting.plot_reliability(
            pd.DataFrame({"n": [], "confidence": [], "accuracy": []})
        )
    with pytest.raises(ValueError, match="non-negative integers"):
        plotting.plot_reliability(
            pd.DataFrame({"n": [1.5], "confidence": [0.5], "accuracy": [0.5]})
        )
    with pytest.raises(ValueError, match="within \\[0, 1\\]"):
        plotting.plot_reliability(
            pd.DataFrame({"n": [1], "confidence": [1.2], "accuracy": [0.5]})
        )
    with pytest.raises(ValueError, match="within \\[0, 1\\]"):
        plotting.plot_reliability(
            pd.DataFrame({"n": [1], "confidence": [0.5], "accuracy": [-0.1]})
        )


@pytest.mark.parametrize(
    "classes",
    [["high", "low", "mid"], [2, 0, 1]],
    ids=["permuted-str", "permuted-int"],
)
def test_plot_class_probabilities_preserves_class_order_and_truth(classes):
    probs = np.array([[2.0, 5.0, 3.0], [1.0, 0.0, 3.0]])
    normed = probs / probs.sum(axis=1, keepdims=True)
    axes = plotting.plot_class_probabilities(
        probs, classes, indices=[1, 0], y_true=[classes[0], classes[2]]
    )
    assert axes.shape == (2,)
    assert axes[0].figure.get_layout_engine() is not None
    expected_truth = [2, 0]
    for ax, row, pos in zip(axes, [1, 0], expected_truth, strict=True):
        bars = ax.containers[0]
        np.testing.assert_allclose(
            [bar.get_height() for bar in bars],
            normed[row],
            rtol=0.0,
            atol=1e-15,
        )
        assert [t.get_text() for t in ax.get_xticklabels()] == [
            str(c) for c in classes
        ]
        assert not [ln for ln in ax.lines if ln.get_label() == "CDF"]
        truth_lines = [ln for ln in ax.lines if ln.get_label() == "truth"]
        assert len(truth_lines) == 1
        np.testing.assert_array_equal(truth_lines[0].get_xdata(), [pos, pos])
        assert ax.get_xlabel()
        assert ax.get_ylabel()
        assert ax.get_legend() is None
    assert len(axes[0].figure.legends) == 1
    axes[0].figure.canvas.draw()


def test_plot_class_probabilities_literal_ticks_dates_and_overflow():
    labels = ["$5-$10", r"$\foo$"]
    axes = plotting.plot_class_probabilities(
        [[1e308, 1e308]], labels, indices=[0]
    )
    ax = axes[0]
    ax.figure.canvas.draw()
    ticks = ax.get_xticklabels()
    assert [t.get_text() for t in ticks] == labels
    assert all(t.get_parse_math() is False for t in ticks)
    np.testing.assert_allclose(
        [bar.get_height() for bar in ax.containers[0]],
        [0.5, 0.5],
        rtol=0.0,
        atol=1e-15,
    )
    assert not [ln for ln in ax.lines if ln.get_label() == "truth"]
    assert ax.get_legend() is None

    dates = np.array([np.datetime64("2024-01-01"), np.datetime64("2024-02-02")])
    date_ax = plotting.plot_class_probabilities([[0.4, 0.6]], dates)[0]
    assert [t.get_text() for t in date_ax.get_xticklabels()] == [
        "2024-01-01",
        "2024-02-02",
    ]
    ts_ax = plotting.plot_class_probabilities(
        [[0.4, 0.6]], [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-02")]
    )[0]
    assert [t.get_text() for t in ts_ax.get_xticklabels()] == [
        "2024-01-01",
        "2024-02-02",
    ]


def test_plot_class_probabilities_ordered_cdf_and_single_row_input():
    probs = np.array([0.2, 0.5, 0.3])
    classes = ["low", "mid", "high"]
    axes = plotting.plot_class_probabilities(
        probs, classes, ordered=True, y_true="mid"
    )
    assert axes.shape == (1,)
    ax = axes[0]
    cdf_line = next(line for line in ax.lines if line.get_label() == "CDF")
    np.testing.assert_array_equal(cdf_line.get_xdata(), [0, 1, 2])
    np.testing.assert_allclose(
        cdf_line.get_ydata(), np.cumsum(probs), rtol=0.0, atol=1e-15
    )
    assert cdf_line.get_color() != ax.containers[0][0].get_facecolor()
    assert cdf_line.get_drawstyle() == "steps-mid"
    truth_line = next(line for line in ax.lines if line.get_label() == "truth")
    np.testing.assert_array_equal(truth_line.get_xdata(), [1, 1])
    assert ax.get_legend() is None
    assert len(ax.figure.legends) == 1
    assert ax.get_xlabel()
    assert ax.get_ylabel()
    ax.figure.canvas.draw()


def test_plot_class_probabilities_random_draw_negative_index_and_errors():
    probs = np.array(
        [
            [0.8, 0.2],
            [0.4, 0.6],
            [0.3, 0.7],
            [0.1, 0.9],
            [0.5, 0.5],
        ]
    )
    classes = ["neg", "pos"]
    first = plotting.plot_class_probabilities(
        probs, classes, n_objects=4, random_state=7
    )
    second = plotting.plot_class_probabilities(
        probs, classes, n_objects=4, random_state=7
    )
    third = plotting.plot_class_probabilities(
        probs, classes, n_objects=4, random_state=19
    )
    assert first.size == 6
    assert sum(bool(ax.get_visible()) for ax in first) == 4
    first_rows = [
        [bar.get_height() for bar in ax.containers[0]] for ax in first[:4]
    ]
    second_rows = [
        [bar.get_height() for bar in ax.containers[0]] for ax in second[:4]
    ]
    third_rows = [
        [bar.get_height() for bar in ax.containers[0]] for ax in third[:4]
    ]
    np.testing.assert_array_equal(first_rows, second_rows)
    assert not np.array_equal(first_rows, third_rows)

    neg_ax = plotting.plot_class_probabilities(
        probs, classes, indices=[-1], y_true=["neg", "neg", "neg", "neg", "pos"]
    )[0]
    np.testing.assert_allclose(
        [bar.get_height() for bar in neg_ax.containers[0]], probs[-1]
    )
    truth_line = next(ln for ln in neg_ax.lines if ln.get_label() == "truth")
    np.testing.assert_array_equal(truth_line.get_xdata(), [1, 1])

    fig, grid = plt.subplots(2, 2)
    supplied = plotting.plot_class_probabilities(
        probs,
        classes,
        indices=[0, 2, 4],
        y_true=["neg", "neg", "pos", "pos", "pos"],
        axes=grid,
    )
    assert supplied.shape == (4,)
    assert sum(bool(ax.get_visible()) for ax in supplied) == 3
    assert not fig.legends
    assert supplied[0].get_legend() is not None
    assert all(ax.get_legend() is None for ax in supplied[1:])
    fig.canvas.draw()

    with pytest.raises(ValueError, match="1-D with length"):
        plotting.plot_class_probabilities(probs, ["only_one"])
    with pytest.raises(ValueError, match="distinct"):
        plotting.plot_class_probabilities(probs, ["dup", "dup"])
    with pytest.raises(ValueError, match="indices"):
        plotting.plot_class_probabilities(probs, classes, indices=[])
    with pytest.raises(ValueError, match="indices"):
        plotting.plot_class_probabilities(probs, classes, indices=[99])
    with pytest.raises(ValueError, match="non-negative"):
        plotting.plot_class_probabilities([[np.nan, 1.0]], classes)
    with pytest.raises(ValueError, match="at least 3"):
        plotting.plot_class_probabilities(
            probs, classes, indices=[0, 1, 2], axes=plt.subplots(1, 2)[1]
        )
    with pytest.raises(ValueError, match="non-negative"):
        plotting.plot_class_probabilities([[-0.1, 1.1]], classes)
    with pytest.raises(ValueError, match="positive sum"):
        plotting.plot_class_probabilities([[0.0, 0.0]], classes)
    with pytest.raises(ValueError, match="y_true"):
        plotting.plot_class_probabilities(probs, classes, y_true=["neg"])
    with pytest.raises(ValueError, match="outside classes"):
        plotting.plot_class_probabilities([[0.5, 0.5]], ["0", "1"], y_true=[0])
    with pytest.raises(ValueError, match="outside classes"):
        plotting.plot_class_probabilities([[0.5, 0.5]], [0, 1], y_true=[False])
    with pytest.raises(ValueError, match="missing labels"):
        plotting.plot_class_probabilities([[0.5, 0.5]], classes, y_true=[None])
    with pytest.raises(ValueError, match="outside classes"):
        plotting.plot_class_probabilities(
            [[0.5, 0.5]], classes, y_true=["unknown"]
        )
