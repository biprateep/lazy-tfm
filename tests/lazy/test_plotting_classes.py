# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for classifier calibration and per-object probability plots."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from lazy import metrics
from lazy import plotting


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_plot_reliability_matches_metrics_table_and_labels_counts():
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
    returned = plotting.plot_reliability(table, ax=ax, label="model")
    assert returned is ax

    bars = ax.containers[0]
    np.testing.assert_array_equal(
        [bar.get_height() for bar in bars], table["accuracy"].to_numpy()
    )
    np.testing.assert_allclose(
        [bar.get_x() + 0.5 * bar.get_width() for bar in bars],
        table["confidence"].to_numpy(),
        rtol=0.0,
        atol=1e-15,
    )
    text_labels = [txt.get_text() for txt in ax.texts]
    assert text_labels == [f"n={int(c)}" for c in table["n"]]
    assert ax.get_xlabel()
    assert ax.get_ylabel()
    fig.canvas.draw()


def test_plot_reliability_many_bins_and_validation_errors():
    n_bins = 12
    table = pd.DataFrame(
        {
            "n": np.arange(1, n_bins + 1),
            "confidence": np.linspace(0.05, 0.95, n_bins),
            "accuracy": np.linspace(0.0, 1.0, n_bins),
        }
    )
    ax = plotting.plot_reliability(table)
    assert len(ax.texts) == n_bins
    assert all(txt.get_rotation() == 90.0 for txt in ax.texts)
    ax.figure.canvas.draw()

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


def test_plot_reliability_identical_confidences_stays_finite():
    table = pd.DataFrame(
        {"n": [5, 5], "confidence": [0.7, 0.7], "accuracy": [0.6, 0.8]}
    )
    ax = plotting.plot_reliability(table)
    assert all(bar.get_width() > 0.0 for bar in ax.containers[0])
    ax.figure.canvas.draw()


@pytest.mark.parametrize(
    "classes",
    [["high", "low", "mid"], [2, 0, 1]],
    ids=["permuted-str", "permuted-int"],
)
def test_plot_class_probabilities_preserves_class_order_and_ticks(classes):
    probs = np.array([[2.0, 5.0, 3.0], [1.0, 0.0, 3.0]])
    normed = probs / probs.sum(axis=1, keepdims=True)
    axes = plotting.plot_class_probabilities(
        probs, classes, indices=[1, 0], y_true=[classes[0], classes[2]]
    )
    assert axes.shape == (2,)
    for ax, row in zip(axes, [1, 0], strict=True):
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
        assert ax.get_xlabel()
        assert ax.get_ylabel()
        assert ax.get_legend() is not None
    axes[0].figure.canvas.draw()


def test_plot_class_probabilities_ordered_cdf_and_single_row_input():
    probs = np.array([0.2, 0.5, 0.3])
    classes = ["low", "mid", "high"]
    axes = plotting.plot_class_probabilities(
        probs, classes, ordered=True, y_true="mid"
    )
    assert axes.shape == (1,)
    ax = axes[0]
    cdf_line = next(line for line in ax.lines if line.get_label() == "CDF")
    np.testing.assert_allclose(
        cdf_line.get_ydata(), np.cumsum(probs), rtol=0.0, atol=1e-15
    )
    assert ax.get_legend() is not None
    assert ax.get_xlabel()
    assert ax.get_ylabel()
    ax.figure.canvas.draw()


def test_plot_class_probabilities_random_draw_supplied_axes_and_errors():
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
    assert first.size == 6
    assert sum(bool(ax.get_visible()) for ax in first) == 4
    for a, b in zip(first[:4], second[:4], strict=True):
        np.testing.assert_array_equal(
            [bar.get_height() for bar in a.containers[0]],
            [bar.get_height() for bar in b.containers[0]],
        )

    fig, grid = plt.subplots(2, 2)
    supplied = plotting.plot_class_probabilities(
        probs, classes, indices=[0, 2, 4], axes=grid
    )
    assert supplied.shape == (4,)
    assert sum(bool(ax.get_visible()) for ax in supplied) == 3
    fig.canvas.draw()

    with pytest.raises(ValueError, match="1-D with length"):
        plotting.plot_class_probabilities(probs, ["only_one"])
    with pytest.raises(ValueError, match="distinct"):
        plotting.plot_class_probabilities(probs, ["dup", "dup"])
    with pytest.raises(ValueError, match="indices"):
        plotting.plot_class_probabilities(probs, classes, indices=[])
    with pytest.raises(ValueError, match="indices"):
        plotting.plot_class_probabilities(probs, classes, indices=[99])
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
    assert mpl.get_backend().lower() in {"agg", mpl.get_backend().lower()}
