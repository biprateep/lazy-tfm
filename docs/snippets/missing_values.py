# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Single-column missing-value prediction with full predictive distributions."""

from collections.abc import Sequence
import dataclasses
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn import base as sklearn_base

import lazy
from lazy import metrics

Task = Literal["regression", "classification"]


# [recipe-start]
@dataclasses.dataclass(frozen=True)
class ColumnPrediction:
    """Predictive distributions for the missing entries of one column.

    Attributes:
        column: Name of the predicted target column.
        task: Explicit task, ``"regression"`` or ``"classification"``.
        positions: Zero-based integer row positions of the missing entries in
            ``query``, shape ``(n_missing,)``.
        index: Row labels ``query.index[positions]``, preserving duplicates.
        distribution: Output of ``predict_distribution`` on the missing rows,
            or ``None`` when ``query`` has no missing entries in ``column``.
        categories: Original pandas category order when ``column`` is
            categorical, or ``None`` otherwise.
        ordered: Whether the original pandas categorical dtype is ordered.
    """

    column: str
    task: Task
    positions: np.ndarray
    index: pd.Index
    distribution: Any | None
    categories: pd.Index | None = None
    ordered: bool = False

    def for_position(self, row_position: int) -> Any:
        """Return the single-row distribution for a missing row position.

        Args:
            row_position: Zero-based integer row position in ``query``.

        Returns:
            The one-row distribution object for that missing cell.

        Raises:
            KeyError: If ``row_position`` is not a missing row in this result.
        """
        matches = np.flatnonzero(self.positions == row_position)
        if self.distribution is None or len(matches) == 0:
            raise KeyError(
                f"Row position {row_position} is not missing in"
                f" {self.column!r}."
            )
        return self.distribution[int(matches[0])]


def _clone_with_task(estimator: Any, task: Task) -> Any:
    """Clone ``estimator`` and set ``task`` on it or a pipeline's final step."""
    model = sklearn_base.clone(estimator)
    if "task" in model.get_params(deep=False):
        return model.set_params(task=task)
    if hasattr(model, "steps"):
        final = model.steps[-1][1]
        if "task" in final.get_params(deep=False):
            final.set_params(task=task)
            return model
    raise ValueError(
        "estimator must accept a 'task' parameter directly or on its final "
        "pipeline step."
    )


def predict_missing_column(
    train: pd.DataFrame,
    query: pd.DataFrame,
    column: str,
    *,
    task: Task,
    estimator: Any,
    drop: Sequence[str] = (),
) -> ColumnPrediction:
    """Predict distributions for missing entries in one table column.

    Fits a cloned ``estimator`` only on ``train`` rows where ``column`` is
    observed, drops ``column`` and any derived columns listed in ``drop`` from
    both feature tables, and calls ``predict_distribution`` only on ``query``
    rows missing ``column``.

    Args:
        train: Training table containing ``column`` and predictor columns.
        query: Query table with the same predictor schema and ``column``.
        column: Name of the partially observed target column.
        task: Explicit task, ``"regression"`` or ``"classification"``.
        estimator: Unfitted lazy estimator or ``LazyPipeline``.
        drop: Additional columns derived from ``column`` to exclude from both
            feature matrices.

    Returns:
        A :class:`ColumnPrediction` retaining distributions, integer row
        positions, index labels, and category order.

    Raises:
        ValueError: If ``task`` is invalid, ``column`` is missing from either
            table, or ``train[column]`` has no observed values.
    """
    if task not in ("regression", "classification"):
        raise ValueError(
            f"task must be 'regression' or 'classification', got {task!r}."
        )
    if column not in train.columns:
        raise ValueError(f"Column {column!r} is missing from train.")
    if column not in query.columns:
        raise ValueError(f"Column {column!r} is missing from query.")

    observed = train[column].notna().to_numpy()
    if not observed.any():
        raise ValueError(
            f"Column {column!r} has no observed targets in the training table."
        )

    excluded = [column, *(name for name in drop if name != column)]
    X_train = train.drop(columns=excluded, errors="raise")
    X_query = query.drop(columns=excluded, errors="raise")

    dtype = train[column].dtype
    if isinstance(dtype, pd.CategoricalDtype):
        categories: pd.Index | None = dtype.categories
        ordered = bool(dtype.ordered)
    else:
        categories = None
        ordered = False

    model = _clone_with_task(estimator, task)
    model.fit(X_train.iloc[observed], train[column].iloc[observed])

    missing_positions = np.flatnonzero(query[column].isna().to_numpy())
    row_index = query.index[missing_positions]
    if len(missing_positions) == 0:
        return ColumnPrediction(
            column=column,
            task=task,
            positions=missing_positions,
            index=row_index,
            distribution=None,
            categories=categories,
            ordered=ordered,
        )

    distribution = model.predict_distribution(X_query.iloc[missing_positions])
    return ColumnPrediction(
        column=column,
        task=task,
        positions=missing_positions,
        index=row_index,
        distribution=distribution,
        categories=categories,
        ordered=ordered,
    )


def fill_missing_column(
    query: pd.DataFrame, prediction: ColumnPrediction
) -> pd.DataFrame:
    """Return a copy of ``query`` with missing entries filled from predictions.

    Regression fills missing cells with each row's predictive median, and
    classification fills them with the most probable class label. Observed
    cells and ``query`` itself are left untouched. Assignment uses integer
    positions so duplicate index labels never overwrite observed rows.

    Args:
        query: Query table passed to :func:`predict_missing_column`.
        prediction: Output of :func:`predict_missing_column`.

    Returns:
        A deep copy of ``query`` with only ``prediction.positions`` filled in
        ``prediction.column``.
    """
    filled = query.copy(deep=True)
    if prediction.distribution is None or len(prediction.positions) == 0:
        return filled

    if prediction.task == "regression":
        points = prediction.distribution.median()
    else:
        points = prediction.distribution.mode()

    if prediction.categories is not None:
        values = np.asarray(filled[prediction.column], dtype=object)
        values[prediction.positions] = points
        filled[prediction.column] = pd.Categorical(
            values,
            categories=prediction.categories,
            ordered=prediction.ordered,
        )
    elif prediction.task == "regression":
        values = filled[prediction.column].to_numpy(
            dtype=float, na_value=np.nan, copy=True
        )
        values[prediction.positions] = points
        filled[prediction.column] = values
    else:
        values = filled[prediction.column].to_numpy(dtype=object, copy=True)
        values[prediction.positions] = points
        filled[prediction.column] = values
    return filled


# [recipe-end]


# [example-start]
def _make_tables(n_rows: int, seed: int, index_prefix: str) -> pd.DataFrame:
    """Generate a synthetic table with numeric and categorical gaps."""
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n_rows)
    x1 = 0.7 * x0 + 0.7 * rng.normal(size=n_rows)
    x2 = rng.normal(size=n_rows)
    region = pd.Categorical(
        rng.choice(["north", "south", "east"], size=n_rows),
        categories=["north", "south", "east"],
        ordered=False,
    )
    mass = 2.0 + 1.5 * x0 - 0.8 * x1 + 0.4 * rng.normal(size=n_rows)
    grade_score = x0 + 0.5 * x2 + 0.5 * rng.normal(size=n_rows)
    grade_labels = np.where(
        grade_score < -0.4, "low", np.where(grade_score > 0.4, "high", "mid")
    )
    grade = pd.Categorical(
        grade_labels, categories=["low", "mid", "high"], ordered=False
    )

    # Leave gaps in predictors and target columns.
    x1[rng.random(n_rows) < 0.08] = np.nan
    mass[rng.random(n_rows) < 0.15] = np.nan
    grade_values = np.asarray(grade, dtype=object)
    grade_values[rng.random(n_rows) < 0.15] = np.nan
    grade = pd.Categorical(
        grade_values,
        categories=["low", "mid", "high"],
        ordered=False,
    )

    labels = [f"{index_prefix}_{i}" for i in range(n_rows)]
    if n_rows >= 2:
        # Repeat one label to verify positional mapping.
        labels[1] = labels[0]
    return pd.DataFrame(
        {
            "x0": x0,
            "x1": x1,
            "x2": x2,
            "region": region,
            "mass": mass,
            "mass_plus_x0": mass + x0,
            "grade": grade,
        },
        index=labels,
    )


def main() -> None:
    """Run the single-column regression, classification, and masking demo."""
    train = _make_tables(120, seed=0, index_prefix="train")
    query = _make_tables(40, seed=1, index_prefix="obs")
    # Ensure row 0 is observed and row 1 (same label "obs_0") is missing.
    if pd.isna(query.iloc[0]["mass"]):
        query.iloc[0, query.columns.get_loc("mass")] = 2.0
    query.iloc[1, query.columns.get_loc("mass")] = np.nan

    # v3.5-fast runs on CPU and supports both regression and classification.
    estimator = lazy.LazyModel(
        "tabpfn",
        version="v3.5-fast",
        n_estimators=2,
        random_state=0,
        progress=False,
    )

    reg_pred = predict_missing_column(
        train,
        query,
        "mass",
        task="regression",
        estimator=estimator,
        drop=("mass_plus_x0",),
    )
    first_pos = int(reg_pred.positions[0])
    row_dist = reg_pred.for_position(first_pos)
    lo, hi = row_dist.interval(0.9)[0]
    print(
        f"mass missing rows: {len(reg_pred.positions)}; pos={first_pos} "
        f"(label={query.index[first_pos]!r}): "
        f"median={float(row_dist.median()[0]):.2f}, "
        f"90% interval=[{lo:.2f}, {hi:.2f}]"
    )
    query_mass_filled = fill_missing_column(query, reg_pred)
    print(
        f"observed row 0 unchanged: "
        f"{query_mass_filled.iloc[0]['mass'] == query.iloc[0]['mass']}"
    )

    clf_pred = predict_missing_column(
        train,
        query,
        "grade",
        task="classification",
        estimator=estimator,
        drop=("mass_plus_x0",),
    )
    cat_pos = int(clf_pred.positions[0])
    cat_dist = clf_pred.for_position(cat_pos)
    probs = dict(
        zip(
            cat_dist.classes.tolist(),
            np.round(cat_dist.probabilities[0], 3).tolist(),
            strict=True,
        )
    )
    credible = cat_dist.classes[cat_dist.credible_set(0.9)[0]].tolist()
    query_grade_filled = fill_missing_column(query, clf_pred)
    print(
        f"grade missing rows: {len(clf_pred.positions)}; pos={cat_pos}: "
        f"probs={probs}, 90% credible set={credible}, "
        f"categories={list(query_grade_filled['grade'].cat.categories)}"
    )

    # Artificial random masking on held-out observed rows.
    eval_base = _make_tables(60, seed=2, index_prefix="eval")
    mass_obs = eval_base["mass"].notna().to_numpy()
    eval_mass_masked = eval_base.copy(deep=True)
    eval_mass_masked.loc[mass_obs, "mass"] = np.nan
    eval_reg = predict_missing_column(
        train,
        eval_mass_masked,
        "mass",
        task="regression",
        estimator=estimator,
        drop=("mass_plus_x0",),
    )
    masked_mass = np.isin(eval_reg.positions, np.flatnonzero(mass_obs))
    mass_truth = (
        eval_base["mass"]
        .iloc[eval_reg.positions[masked_mass]]
        .to_numpy(dtype=float)
    )
    grid = lazy.Grid.linear(
        float(np.nanmin(train["mass"])) - 1.0,
        float(np.nanmax(train["mass"])) + 1.0,
        200,
        normalization="trapezoid",
    )
    model_pdfs = eval_reg.distribution.on_grid(grid)[masked_mass]
    train_mass = train["mass"].dropna().to_numpy(dtype=float)
    hist, _ = np.histogram(train_mass, bins=grid.edges, density=True)
    baseline_pdfs = np.broadcast_to(
        hist / np.trapezoid(hist, grid.centers), model_pdfs.shape
    )
    model_crps = metrics.crps(mass_truth, grid, model_pdfs)
    base_crps = metrics.crps(mass_truth, grid, baseline_pdfs)
    print(
        f"masked mass CRPS: model={model_crps:.3f} "
        f"vs empirical baseline={base_crps:.3f}"
    )

    grade_obs = eval_base["grade"].notna().to_numpy()
    eval_grade_masked = eval_base.copy(deep=True)
    eval_grade_masked.loc[grade_obs, "grade"] = np.nan
    eval_clf = predict_missing_column(
        train,
        eval_grade_masked,
        "grade",
        task="classification",
        estimator=estimator,
        drop=("mass_plus_x0",),
    )
    masked_grade = np.isin(eval_clf.positions, np.flatnonzero(grade_obs))
    grade_truth = (
        eval_base["grade"].iloc[eval_clf.positions[masked_grade]].to_numpy()
    )
    model_probs = eval_clf.distribution.probabilities[masked_grade]
    classes = eval_clf.distribution.classes
    counts = np.array(
        [(train["grade"] == label).sum() for label in classes], dtype=float
    )
    prior_probs = np.broadcast_to(counts / counts.sum(), model_probs.shape)
    print(
        "masked grade log-loss: "
        f"model={metrics.log_loss(grade_truth, model_probs, classes):.3f} "
        f"vs prior={metrics.log_loss(grade_truth, prior_probs, classes):.3f}"
    )
    print(
        "masked grade Brier: "
        f"model={metrics.brier_score(grade_truth, model_probs, classes):.3f} "
        f"vs prior={metrics.brier_score(grade_truth, prior_probs, classes):.3f}"
    )


if __name__ == "__main__":
    main()
# [example-end]
