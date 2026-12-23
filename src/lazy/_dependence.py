# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Distributional partial dependence and individual conditional expectation.

:func:`dependence` varies one feature over a grid while holding every other
feature fixed at each evaluated row's observed values, calling
``model.predict_distribution`` in chunks. For regression, the partial
dependence median and each central interval's lower and upper endpoints are
the averages across rows of each row's predicted median and interval endpoints
(not the median or interval of the averaged mixture distribution). For
classification, the partial dependence probability of each class is the
average across rows of each row's predicted probability, aligned to the
model's ``classes_`` order.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import math
import numbers
import typing
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy import _paths
from lazy import _typing
from lazy import _warnings
from lazy import distributions

if typing.TYPE_CHECKING:
    from matplotlib import axes as mpl_axes

    from lazy import plotting

__all__ = ["Dependence", "dependence"]

_CORRELATION_THRESHOLD = 0.5


def _freeze_array(
    array: npt.NDArray[Any], *, dtype: Any = None
) -> npt.NDArray[Any]:
    """Returns a read-only copy of ``array``."""
    out = np.array(array, dtype=dtype, copy=True)
    out.flags.writeable = False
    return out


def _freeze_mapping(
    mapping: dict[float, _typing.FloatArray] | None,
) -> dict[float, _typing.FloatArray] | None:
    """Returns a dict copy whose float64 array values are read-only."""
    if mapping is None:
        return None
    return {
        float(level): _freeze_array(values, dtype=np.float64)
        for level, values in mapping.items()
    }


def _final_model(model: Any) -> Any:
    """Unwraps any outer explicit or auto-built ``LazyPipeline``."""
    while (pipe := _paths.pipeline_of(model)) is not None:
        model = pipe.steps[-1][1]
    return model


def _is_bool_scalar(value: Any) -> bool:
    """Whether ``value`` is a Python or NumPy boolean."""
    return isinstance(value, (bool, np.bool_))


def _is_numeric_non_bool(dtype: Any) -> bool:
    """Whether a pandas or NumPy dtype is numeric and not boolean."""
    return bool(
        pd.api.types.is_numeric_dtype(dtype)
        and not pd.api.types.is_bool_dtype(dtype)
    )


def _check_positive_int(value: Any, name: str) -> int:
    """Validates a strictly positive integer argument (rejecting bool)."""
    if (
        not isinstance(value, numbers.Integral)
        or _is_bool_scalar(value)
        or int(value) < 1
    ):
        raise ValueError(f"{name} must be a positive integer: {value!r}")
    return int(value)


def _check_levels(levels: Sequence[float]) -> tuple[float, ...]:
    """Validates a non-empty sequence of distinct coverage levels in (0, 1)."""
    if isinstance(levels, (str, bytes)) or not isinstance(levels, Sequence):
        raise ValueError(
            f"levels must be a non-empty sequence in (0, 1): {levels!r}"
        )
    if not levels:
        raise ValueError("levels must be non-empty")
    checked: list[float] = []
    seen: set[float] = set()
    for raw in levels:
        if _is_bool_scalar(raw) or not isinstance(raw, numbers.Real):
            raise ValueError(
                f"each level must be a float strictly in (0, 1): {raw!r}"
            )
        level = float(raw)
        if not math.isfinite(level) or not 0.0 < level < 1.0:
            raise ValueError(f"each level must be strictly in (0, 1): {raw!r}")
        if level in seen:
            raise ValueError(f"levels contains duplicate value: {level!r}")
        seen.add(level)
        checked.append(level)
    return tuple(checked)


def _to_dataframe(X: pd.DataFrame | npt.ArrayLike) -> pd.DataFrame:
    """Converts a DataFrame or non-empty 2-D array-like into a DataFrame."""
    if isinstance(X, pd.DataFrame):
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError(f"X must be non-empty: got shape {X.shape}")
        return X
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"X must be 2-D: got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"X must be non-empty: got shape {arr.shape}")
    return pd.DataFrame(arr)


def _resolve_feature(
    frame: pd.DataFrame, feature: str | int
) -> tuple[int, Any, str]:
    """Resolves ``feature`` by column name or non-negative integer position.

    Args:
        frame: Input table.
        feature: Column label or integer position.

    Returns:
        Tuple ``(col_pos, col_name, feature_label)``.

    Raises:
        ValueError: If ``feature`` is boolean, matches duplicate columns, or
            is an out-of-range integer position.
        KeyError: If a non-integer label is missing from ``frame.columns``.
    """
    if _is_bool_scalar(feature):
        raise ValueError(f"feature must be a column name or int: {feature!r}")
    if feature in frame.columns:
        loc = frame.columns.get_loc(feature)
        if not isinstance(loc, (int, np.integer)):
            raise ValueError(
                f"feature {feature!r} matches multiple columns in X"
            )
        pos = int(loc)
        name = frame.columns[pos]
        return pos, name, str(name)
    if isinstance(feature, (int, np.integer)):
        idx = int(feature)
        if idx < 0 or idx >= frame.shape[1]:
            raise ValueError(
                f"feature index {idx} is out of range for X with "
                f"{frame.shape[1]} columns"
            )
        name = frame.columns[idx]
        return idx, name, str(name)
    raise KeyError(
        f"feature {feature!r} not found in X columns {list(frame.columns)}"
    )


def _select_rows(
    n_total: int,
    rows: int | npt.ArrayLike | None,
    random_state: int,
) -> _typing.IntArray:
    """Returns 1-D integer row positions in ``[0, n_total)``."""
    if rows is None:
        return np.arange(n_total, dtype=np.intp)
    if _is_bool_scalar(rows):
        raise ValueError(
            f"rows must be None, a positive int, or ints: {rows!r}"
        )
    if isinstance(rows, numbers.Integral):
        n_select = int(rows)
        if n_select <= 0:
            raise ValueError(f"rows must be a positive integer: {rows!r}")
        if n_select >= n_total:
            return np.arange(n_total, dtype=np.intp)
        rng = np.random.default_rng(random_state)
        chosen = rng.choice(n_total, size=n_select, replace=False)
        return np.sort(chosen).astype(np.intp)
    raw = np.asarray(rows)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(
            f"rows must be a non-empty 1-D sequence of integers: {rows!r}"
        )
    if raw.dtype == np.bool_:
        raise ValueError("rows must contain integer positions, not booleans")
    if raw.dtype == object:
        parsed: list[int] = []
        for item in raw:
            if _is_bool_scalar(item) or not isinstance(item, numbers.Integral):
                raise ValueError(
                    "rows must contain integer positions without booleans: "
                    f"got {item!r}"
                )
            parsed.append(int(item))
        indices = np.asarray(parsed, dtype=np.intp)
    elif np.issubdtype(raw.dtype, np.integer):
        indices = raw.astype(np.intp)
    else:
        raise ValueError(
            f"rows must contain integer positions, got dtype {raw.dtype}"
        )
    if (indices < 0).any() or (indices >= n_total).any():
        raise ValueError(
            f"rows indices must lie in [0, {n_total - 1}], got "
            f"[{int(indices.min())}, {int(indices.max())}]"
        )
    return indices


def _categorical_index_contains(
    categories: pd.Index, values: Sequence[Any]
) -> list[Any]:
    """Returns values from ``values`` absent from ``categories``."""
    cat_values = pd.Index(categories, dtype=object).tolist()
    missing: list[Any] = []
    for value in values:
        found = False
        is_bool = _is_bool_scalar(value)
        for candidate in cat_values:
            if _is_bool_scalar(candidate) != is_bool:
                continue
            if candidate == value:
                found = True
                break
        if not found:
            missing.append(value)
    return missing


def _build_grid(
    col: pd.Series,
    feature_label: str,
    grid: Sequence[Any] | npt.ArrayLike | None,
    n_grid: int,
) -> tuple[npt.NDArray[Any], bool, pd.CategoricalDtype | None]:
    """Constructs the evaluation grid and category metadata for one column."""
    cat_dtype: pd.CategoricalDtype | None = (
        col.dtype if isinstance(col.dtype, pd.CategoricalDtype) else None
    )
    is_numeric = _is_numeric_non_bool(col.dtype)
    is_categorical = not is_numeric

    if grid is not None:
        if isinstance(grid, (str, bytes)) or not isinstance(
            grid, (Sequence, np.ndarray, pd.Index, pd.Series)
        ):
            raise ValueError(
                f"grid must be a non-empty 1-D sequence of values: {grid!r}"
            )
        if isinstance(grid, np.ndarray) and grid.ndim != 1:
            raise ValueError(f"grid must be 1-D: got shape {grid.shape}")
        grid_values = list(grid)
        if not grid_values:
            raise ValueError("grid must be non-empty")
        if cat_dtype is not None:
            missing = _categorical_index_contains(
                cat_dtype.categories, grid_values
            )
            if missing:
                raise ValueError(
                    f"grid values {missing} are not in declared categories "
                    f"{list(cat_dtype.categories)} for feature "
                    f"{feature_label!r}"
                )
            return np.array(grid_values, dtype=object), True, cat_dtype
        if is_categorical:
            return np.array(grid_values, dtype=object), True, None
        try:
            numeric_grid = np.array(grid_values, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"grid values for numeric feature {feature_label!r} must be "
                "convertible to float"
            ) from exc
        return numeric_grid, False, None

    if cat_dtype is not None:
        categories = cat_dtype.categories.tolist()
        if not categories:
            raise ValueError(
                f"categorical feature {feature_label!r} has no declared "
                "categories"
            )
        return np.array(categories, dtype=object), True, cat_dtype

    if is_categorical:
        unique_vals = pd.unique(col.dropna()).tolist()
        if not unique_vals:
            raise ValueError(
                f"feature {feature_label!r} has no non-null values"
            )
        return np.array(unique_vals, dtype=object), True, None

    values = col.to_numpy(dtype=np.float64, na_value=np.nan)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError(f"feature {feature_label!r} has no finite values")
    unique_finite = np.unique(finite)
    if unique_finite.size <= n_grid:
        return unique_finite.astype(np.float64, copy=True), False, None
    quantiles = np.quantile(finite, np.linspace(0.0, 1.0, n_grid))
    return np.unique(quantiles).astype(np.float64, copy=True), False, None


def _correlated_features(
    frame: pd.DataFrame, col_pos: int, feature_label: str
) -> tuple[tuple[str, float], ...]:
    """Finds non-bool numeric columns with pairwise-finite ``|r| > 0.5``."""
    col = frame.iloc[:, col_pos]
    if not _is_numeric_non_bool(col.dtype):
        return ()
    x_vals = col.to_numpy(dtype=np.float64, na_value=np.nan)
    x_fin = np.isfinite(x_vals)
    found: list[tuple[str, float]] = []
    for j in range(frame.shape[1]):
        if j == col_pos:
            continue
        other = frame.iloc[:, j]
        if not _is_numeric_non_bool(other.dtype):
            continue
        y_vals = other.to_numpy(dtype=np.float64, na_value=np.nan)
        mask = x_fin & np.isfinite(y_vals)
        if int(mask.sum()) < 2:
            continue
        xs = x_vals[mask]
        ys = y_vals[mask]
        xc = xs - xs.mean()
        yc = ys - ys.mean()
        x_scale = float(np.max(np.abs(xc)))
        y_scale = float(np.max(np.abs(yc)))
        if x_scale == 0.0 or y_scale == 0.0:
            continue
        xn = xc / x_scale
        yn = yc / y_scale
        denom = math.sqrt(float(np.dot(xn, xn)) * float(np.dot(yn, yn)))
        if denom == 0.0 or not math.isfinite(denom):
            continue
        r = max(-1.0, min(1.0, float(np.dot(xn, yn)) / denom))
        if abs(r) > _CORRELATION_THRESHOLD:
            found.append((str(frame.columns[j]), r))
    found.sort(key=lambda pair: (-abs(pair[1]), pair[0]))
    if found:
        summary = ", ".join(f"{name} (r={r:+.2f})" for name, r in found)
        _warnings.warn(
            f"feature {feature_label!r} is correlated with {summary}; "
            "some rows evaluated on the plot may not occur in practice",
            _warnings.LazyWarning,
        )
    return tuple(found)


def _align_class_probabilities(
    distribution: distributions.CategoricalDistribution,
    classes: npt.NDArray[Any],
) -> _typing.FloatArray:
    """Aligns ``distribution.probabilities`` to ``classes``.

    Zero-fills any class absent from ``distribution.classes`` and raises
    ``ValueError`` if predicted classes contain unknown labels.
    """
    probs = np.asarray(distribution.probabilities, dtype=np.float64)
    if np.array_equal(distribution.classes, classes):
        return probs
    aligned = np.zeros((distribution.npdf, classes.size), dtype=np.float64)
    index = pd.Index(classes, dtype=object).get_indexer(
        pd.Index(distribution.classes, dtype=object)
    )
    if (index < 0).any():
        extra = list(dict.fromkeys(distribution.classes[index < 0]))
        raise ValueError(
            f"predicted classes {extra} are not among {list(classes)}"
        )
    aligned[:, index] = probs
    return aligned


def _resolve_classes(
    model: Any, distribution: distributions.CategoricalDistribution
) -> npt.NDArray[Any]:
    """Resolves canonical class order from ``model.classes_`` or fallback."""
    end = _final_model(model)
    classes = getattr(end, "classes_", None)
    if classes is None:
        classes = getattr(model, "classes_", None)
    if classes is None:
        classes = distribution.classes
    out = np.array(classes, copy=True)
    if out.ndim != 1 or out.size == 0:
        raise ValueError(
            f"model classes_ must be a non-empty 1-D array, got {out.shape}"
        )
    return out


def _make_chunk(
    base_rows: pd.DataFrame,
    col_pos: int,
    grid_values: npt.NDArray[Any],
    g_idx: _typing.IntArray,
    r_idx: _typing.IntArray,
    *,
    is_categorical: bool,
    cat_dtype: pd.CategoricalDtype | None,
) -> pd.DataFrame:
    """Builds one evaluation chunk with original dtypes preserved."""
    chunk = base_rows.iloc[r_idx].copy()
    selected = grid_values[g_idx]
    values: Any
    if cat_dtype is not None:
        values = pd.Categorical(
            selected.tolist(),
            categories=cat_dtype.categories,
            ordered=cat_dtype.ordered,
        )
    elif is_categorical:
        values = selected.tolist()
    else:
        values = np.asarray(selected, dtype=np.float64)
    chunk.isetitem(col_pos, values)
    return chunk


@dataclasses.dataclass(frozen=True, eq=False)
class Dependence:
    """Result of :func:`dependence` for one feature.

    For regression, ``median``, ``lower[c]``, and ``upper[c]`` are the averages
    across ``row_indices`` of each row's predicted median and central-interval
    endpoints (not the median or interval of the averaged mixture
    distribution). For classification, ``probabilities`` is the average across
    ``row_indices`` of each row's class probabilities in ``classes`` order.

    Attributes:
        feature: Feature name as a string.
        grid: Evaluation grid values, shape ``(n_grid,)``, read-only.
        is_categorical: Whether the feature is treated as categorical.
        task: Either ``"regression"`` or ``"classification"``.
        row_indices: Integer row positions from ``X`` that were evaluated,
            shape ``(n_rows,)``, dtype ``np.intp``, read-only.
        correlated_features: Other non-bool numeric columns with pairwise-finite
            ``|r| > 0.5`` against ``feature`` in the full ``X``, sorted by
            descending ``|r|`` (ties by column name).
        levels: Central interval coverage levels for regression, or ``()`` for
            classification.
        median: Average across rows of each row's predicted median, shape
            ``(n_grid,)``, float64, read-only; ``None`` for classification.
        lower: Map from level ``c`` to average across rows of the
            ``(1 - c) / 2`` quantile, shape ``(n_grid,)``, float64, read-only;
            ``None`` for classification.
        upper: Map from level ``c`` to average across rows of the
            ``(1 + c) / 2`` quantile, shape ``(n_grid,)``, float64, read-only;
            ``None`` for classification.
        ice_median: Per-row predicted medians, shape ``(n_grid, n_rows)``,
            float64, read-only; ``None`` for classification.
        ice_lower: Map from level ``c`` to per-row ``(1 - c) / 2`` quantiles,
            shape ``(n_grid, n_rows)``, float64, read-only; ``None`` for
            classification.
        ice_upper: Map from level ``c`` to per-row ``(1 + c) / 2`` quantiles,
            shape ``(n_grid, n_rows)``, float64, read-only; ``None`` for
            classification.
        classes: Class labels in ``classes_`` order, shape ``(n_classes,)``,
            read-only; ``None`` for regression.
        probabilities: Average across rows of predicted class probabilities,
            shape ``(n_grid, n_classes)``, float64, read-only; ``None`` for
            regression.
        ice_probabilities: Per-row predicted class probabilities, shape
            ``(n_grid, n_rows, n_classes)``, float64, read-only; ``None`` for
            regression.
    """

    feature: str
    grid: npt.NDArray[Any]
    is_categorical: bool
    task: Literal["regression", "classification"]
    row_indices: _typing.IntArray
    correlated_features: tuple[tuple[str, float], ...]
    levels: tuple[float, ...]
    median: _typing.FloatArray | None = None
    lower: dict[float, _typing.FloatArray] | None = None
    upper: dict[float, _typing.FloatArray] | None = None
    ice_median: _typing.FloatArray | None = None
    ice_lower: dict[float, _typing.FloatArray] | None = None
    ice_upper: dict[float, _typing.FloatArray] | None = None
    classes: npt.NDArray[Any] | None = None
    probabilities: _typing.FloatArray | None = None
    ice_probabilities: _typing.FloatArray | None = None
    _categories: tuple[Any, ...] | None = dataclasses.field(
        default=None, repr=False
    )
    _ordered: bool = dataclasses.field(default=False, repr=False)

    def __post_init__(self) -> None:
        if self.task not in ("regression", "classification"):
            raise ValueError(
                "task must be 'regression' or 'classification': "
                f"got {self.task!r}"
            )
        object.__setattr__(self, "grid", _freeze_array(self.grid))
        object.__setattr__(self, "is_categorical", bool(self.is_categorical))
        object.__setattr__(
            self, "row_indices", _freeze_array(self.row_indices, dtype=np.intp)
        )
        object.__setattr__(
            self,
            "correlated_features",
            tuple((str(k), float(v)) for k, v in self.correlated_features),
        )
        object.__setattr__(self, "levels", tuple(float(c) for c in self.levels))
        if self.median is not None:
            object.__setattr__(
                self, "median", _freeze_array(self.median, dtype=np.float64)
            )
        object.__setattr__(self, "lower", _freeze_mapping(self.lower))
        object.__setattr__(self, "upper", _freeze_mapping(self.upper))
        if self.ice_median is not None:
            object.__setattr__(
                self,
                "ice_median",
                _freeze_array(self.ice_median, dtype=np.float64),
            )
        object.__setattr__(self, "ice_lower", _freeze_mapping(self.ice_lower))
        object.__setattr__(self, "ice_upper", _freeze_mapping(self.ice_upper))
        if self.classes is not None:
            object.__setattr__(self, "classes", _freeze_array(self.classes))
        if self.probabilities is not None:
            object.__setattr__(
                self,
                "probabilities",
                _freeze_array(self.probabilities, dtype=np.float64),
            )
        if self.ice_probabilities is not None:
            object.__setattr__(
                self,
                "ice_probabilities",
                _freeze_array(self.ice_probabilities, dtype=np.float64),
            )
        if self._categories is not None:
            object.__setattr__(self, "_categories", tuple(self._categories))
        object.__setattr__(self, "_ordered", bool(self._ordered))

    def __setstate__(self, state: dict[str, Any]) -> None:
        for key, value in state.items():
            object.__setattr__(self, key, value)
        self.__post_init__()

    def table(self) -> pd.DataFrame:
        """Returns one row per grid point summarizing the dependence.

        For regression, columns are ``[feature, "median", "lower_<c>",
        "upper_<c>", ...]`` for each level ``c`` in :attr:`levels`. For
        classification, columns are ``[feature, "p_<label>", ...]`` in
        :attr:`classes` order. When the source feature had a
        ``pd.CategoricalDtype``, the feature column preserves that dtype and
        declared category order.

        Returns:
            Summary DataFrame with one row per grid point.
        """
        if self._categories is not None:
            feat_col: Any = pd.Categorical(
                self.grid.tolist(),
                categories=list(self._categories),
                ordered=self._ordered,
            )
        elif self.is_categorical:
            feat_col = self.grid.tolist()
        else:
            feat_col = self.grid.copy()

        columns: dict[str, Any] = {}
        if self.task == "regression":
            if self.median is None or self.lower is None or self.upper is None:
                raise ValueError("regression Dependence is missing arrays")
            columns["median"] = self.median.copy()
            for level in self.levels:
                columns[f"lower_{level}"] = self.lower[level].copy()
                columns[f"upper_{level}"] = self.upper[level].copy()
        else:
            if self.classes is None or self.probabilities is None:
                raise ValueError("classification Dependence is missing arrays")
            for k, label in enumerate(self.classes):
                columns[f"p_{label}"] = self.probabilities[:, k].copy()

        frame = pd.DataFrame(columns)
        frame.insert(0, self.feature, feat_col, allow_duplicates=True)
        return frame

    def plot(
        self,
        *,
        ax: mpl_axes.Axes | None = None,
        ice: bool = False,
        level: float | Sequence[float] | None = None,
        max_ice: int = 50,
        classes: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> plotting.DependencePlot:
        """Plots this dependence via :func:`lazy.plotting.plot_dependence`.

        Args:
            ax: Axes to draw into; a new figure if ``None``.
            ice: Whether to overlay individual conditional expectation curves.
            level: Coverage level or sequence of levels for regression bands;
                ``None`` draws all stored levels.
            max_ice: Maximum number of ICE curves drawn when ``ice=True``.
            classes: Subset of class labels to plot for classification;
                ``None`` plots all classes in ``classes_`` order.
            **kwargs: Forwarded to :func:`lazy.plotting.plot_dependence`.

        Returns:
            A :class:`lazy.plotting.DependencePlot` holding the figure, axes,
            plotted table, and caption.
        """
        # Matplotlib is optional and slow to import.
        from lazy import plotting  # noqa: PLC0415 - see above.

        return plotting.plot_dependence(
            self,
            ax=ax,
            ice=ice,
            level=level,
            max_ice=max_ice,
            classes=classes,
            **kwargs,
        )


def dependence(
    model: Any,
    X: pd.DataFrame | npt.ArrayLike,
    feature: str | int,
    *,
    grid: Sequence[Any] | npt.ArrayLike | None = None,
    n_grid: int = 25,
    levels: Sequence[float] = (0.68, 0.95),
    rows: int | npt.ArrayLike | None = None,
    random_state: int = 0,
    chunk_size: int = 256,
) -> Dependence:
    """Computes distributional partial dependence and ICE curves.

    For each grid value ``v`` and selected row ``i``, evaluates
    ``model.predict_distribution`` on a copy of row ``i`` with ``feature`` set
    to ``v`` while keeping every other column at row ``i``'s observed value
    and preserving ``pd.CategoricalDtype`` and other column dtypes.

    For regression, the partial dependence ``median`` and each interval's
    ``lower[c]`` and ``upper[c]`` are the **average across rows of each row's
    predicted median and each row's lower/upper interval endpoints** (with
    quantile levels ``(1 - c) / 2`` and ``(1 + c) / 2``), not the median or
    interval of the averaged mixture distribution. For classification,
    ``probabilities`` is the average across rows of each row's predicted class
    probabilities aligned to ``model.classes_`` order.

    When ``feature`` is non-bool numeric, computes pairwise-finite Pearson
    correlations against every other non-bool numeric column in the full ``X``
    and emits exactly one :class:`lazy._warnings.LazyWarning` if any column has
    ``|r| > 0.5``, warning that some rows evaluated on the plot may not occur
    in practice.

    Args:
        model: Fitted estimator implementing ``predict_distribution(X)``.
        X: Feature table, shape ``(n_total, n_features)``, as a pandas
            DataFrame or 2-D array-like. Non-DataFrames are converted to a
            DataFrame with integer column names ``0, ..., n_features - 1``.
        feature: Column label or non-negative integer position in ``X``.
        grid: Optional explicit grid values whose exact order is preserved.
            When ``None``, ``pd.Categorical`` columns use declared
            ``cat.categories`` order, string/object/bool columns use unique
            non-null appearance order, and numeric columns use sorted unique
            finite values when at most ``n_grid`` exist or unique quantiles on
            ``np.linspace(0.0, 1.0, n_grid)`` otherwise.
        n_grid: Maximum number of automatic numeric grid points (positive int).
        levels: Central interval coverage levels strictly in ``(0, 1)`` for
            regression. Validated even for classification models.
        rows: ``None`` to evaluate all rows, a positive int to sample
            ``min(rows, n_total)`` rows without replacement (sorted) via
            ``np.random.default_rng(random_state)``, or a 1-D sequence of
            integer row positions.
        random_state: Seed for row subsampling when ``rows`` is an int.
        chunk_size: Maximum number of ``(grid_point, row)`` pairs passed to
            ``model.predict_distribution`` per call (positive int).

    Returns:
        Frozen :class:`Dependence` containing summary curves, per-row ICE
        curves, grid values, row indices, and correlated-feature metadata.

    Raises:
        ValueError: If inputs fail validation, a numeric feature has no finite
            values, a categorical grid includes undeclared categories, a
            chunk mixes regression and classification outputs, or predicted
            classes contain labels absent from ``classes_``.
        KeyError: If a non-integer ``feature`` label is missing from ``X``.
        TypeError: If ``model.predict_distribution`` returns inconsistent
            distribution types across chunks.
    """
    n_grid_int = _check_positive_int(n_grid, "n_grid")
    checked_levels = _check_levels(levels)
    chunk_int = _check_positive_int(chunk_size, "chunk_size")
    frame = _to_dataframe(X)
    col_pos, _col_name, feature_label = _resolve_feature(frame, feature)
    row_indices = _select_rows(len(frame), rows, random_state)
    col = frame.iloc[:, col_pos]
    grid_arr, is_categorical, cat_dtype = _build_grid(
        col, feature_label, grid, n_grid_int
    )
    correlated = _correlated_features(frame, col_pos, feature_label)

    base_rows = frame.iloc[row_indices]
    n_rows = int(row_indices.size)
    n_pts = int(grid_arr.size)
    total = n_pts * n_rows

    task: Literal["regression", "classification"] | None = None
    classes: npt.NDArray[Any] | None = None
    ice_probs: _typing.FloatArray | None = None
    ice_median: _typing.FloatArray | None = None
    ice_lower: dict[float, _typing.FloatArray] | None = None
    ice_upper: dict[float, _typing.FloatArray] | None = None
    q_levels = np.array(
        [
            0.5,
            *((1.0 - c) / 2.0 for c in checked_levels),
            *((1.0 + c) / 2.0 for c in checked_levels),
        ],
        dtype=np.float64,
    )
    n_levels = len(checked_levels)

    for start in range(0, total, chunk_int):
        stop = min(start + chunk_int, total)
        flat = np.arange(start, stop, dtype=np.intp)
        g_idx = flat // n_rows
        r_idx = flat % n_rows
        chunk = _make_chunk(
            base_rows,
            col_pos,
            grid_arr,
            g_idx,
            r_idx,
            is_categorical=is_categorical,
            cat_dtype=cat_dtype,
        )
        dist = model.predict_distribution(chunk)
        is_class_dist = isinstance(dist, distributions.CategoricalDistribution)

        if task is None:
            if is_class_dist:
                task = "classification"
                classes = _resolve_classes(model, dist)
                ice_probs = np.empty(
                    (n_pts, n_rows, classes.size), dtype=np.float64
                )
            else:
                task = "regression"
                ice_median = np.empty((n_pts, n_rows), dtype=np.float64)
                ice_lower = {
                    c: np.empty((n_pts, n_rows), dtype=np.float64)
                    for c in checked_levels
                }
                ice_upper = {
                    c: np.empty((n_pts, n_rows), dtype=np.float64)
                    for c in checked_levels
                }
        elif (task == "classification") != is_class_dist:
            raise TypeError(
                "model.predict_distribution returned inconsistent distribution "
                "types across chunks"
            )

        if task == "classification":
            assert classes is not None and ice_probs is not None
            aligned = _align_class_probabilities(dist, classes)
            if aligned.shape != (stop - start, classes.size):
                raise ValueError(
                    "predicted probability array has shape "
                    f"{aligned.shape}, expected {(stop - start, classes.size)}"
                )
            ice_probs[g_idx, r_idx, :] = aligned
        else:
            assert (
                ice_median is not None
                and ice_lower is not None
                and ice_upper is not None
            )
            q_vals = np.asarray(dist.ppf(q_levels), dtype=np.float64)
            expected_shape = (stop - start, q_levels.size)
            if q_vals.shape != expected_shape:
                raise ValueError(
                    f"dist.ppf returned shape {q_vals.shape}, "
                    f"expected {expected_shape}"
                )
            ice_median[g_idx, r_idx] = q_vals[:, 0]
            for idx, level in enumerate(checked_levels):
                ice_lower[level][g_idx, r_idx] = q_vals[:, 1 + idx]
                ice_upper[level][g_idx, r_idx] = q_vals[:, 1 + n_levels + idx]

    categories = (
        tuple(cat_dtype.categories.tolist()) if cat_dtype is not None else None
    )
    ordered = bool(cat_dtype.ordered) if cat_dtype is not None else False

    if task == "classification":
        assert classes is not None and ice_probs is not None
        return Dependence(
            feature=feature_label,
            grid=grid_arr,
            is_categorical=is_categorical,
            task="classification",
            row_indices=row_indices,
            correlated_features=correlated,
            levels=(),
            classes=classes,
            probabilities=np.mean(ice_probs, axis=1, dtype=np.float64),
            ice_probabilities=ice_probs,
            _categories=categories,
            _ordered=ordered,
        )

    assert (
        ice_median is not None
        and ice_lower is not None
        and ice_upper is not None
    )
    return Dependence(
        feature=feature_label,
        grid=grid_arr,
        is_categorical=is_categorical,
        task="regression",
        row_indices=row_indices,
        correlated_features=correlated,
        levels=checked_levels,
        median=np.mean(ice_median, axis=1, dtype=np.float64),
        lower={
            c: np.mean(ice_lower[c], axis=1, dtype=np.float64)
            for c in checked_levels
        },
        upper={
            c: np.mean(ice_upper[c], axis=1, dtype=np.float64)
            for c in checked_levels
        },
        ice_median=ice_median,
        ice_lower=ice_lower,
        ice_upper=ice_upper,
        _categories=categories,
        _ordered=ordered,
    )
