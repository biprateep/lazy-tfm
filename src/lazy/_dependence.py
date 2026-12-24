# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Distributional partial dependence and individual conditional expectation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import math
import numbers
import pathlib
import typing
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from PIL import Image

from lazy import _paths
from lazy import _typing
from lazy import _warnings
from lazy import distributions

if typing.TYPE_CHECKING:
    from matplotlib import axes as mpl_axes

    from lazy import plotting

__all__ = ["Dependence", "dependence"]

_FLOAT_FIELDS = frozenset(
    {"median", "ice_median", "probabilities", "ice_probabilities"}
)
_DICT_FIELDS = frozenset({"lower", "upper", "ice_lower", "ice_upper"})
_ITEM_TYPES = (np.ndarray, list, dict, set, Image.Image, pathlib.PurePath)


def _freeze(array: npt.NDArray[Any], dtype: Any = None) -> npt.NDArray[Any]:
    out = np.array(array, dtype=dtype, copy=True)
    out.flags.writeable = False
    return out


def _is_bool(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _is_numeric(dtype: Any) -> bool:
    return bool(
        pd.api.types.is_numeric_dtype(dtype)
        and not pd.api.types.is_bool_dtype(dtype)
    )


def _check_positive_int(value: Any, name: str) -> int:
    if (
        not isinstance(value, numbers.Integral)
        or _is_bool(value)
        or int(value) < 1
    ):
        raise ValueError(f"{name} must be a positive integer: {value!r}")
    return int(value)


def _check_levels(levels: Sequence[float]) -> tuple[float, ...]:
    if (
        isinstance(levels, (str, bytes))
        or not isinstance(levels, Sequence)
        or not levels
    ):
        raise ValueError(f"levels must be a non-empty sequence: {levels!r}")
    out: list[float] = []
    for raw in levels:
        if _is_bool(raw) or not isinstance(raw, numbers.Real):
            raise ValueError(f"each level must be in (0, 1): {raw!r}")
        val = float(raw)
        if not math.isfinite(val) or not 0.0 < val < 1.0:
            raise ValueError(f"each level must be strictly in (0, 1): {raw!r}")
        if val in out:
            raise ValueError(f"levels contains duplicate value: {val!r}")
        out.append(val)
    return tuple(out)


def _to_dataframe(X: pd.DataFrame | npt.ArrayLike) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        if X.empty:
            raise ValueError(f"X must be non-empty: got shape {X.shape}")
        return X
    arr = np.asarray(X)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"X must be non-empty 2-D: got shape {arr.shape}")
    return pd.DataFrame(arr)


def _resolve_feature(
    frame: pd.DataFrame, feature: str | int
) -> tuple[int, str]:
    if _is_bool(feature):
        raise ValueError(f"feature must be a name or int: {feature!r}")
    if feature in frame.columns:
        loc = frame.columns.get_loc(feature)
        if not isinstance(loc, (int, np.integer)):
            raise ValueError(f"feature {feature!r} matches multiple columns")
        return int(loc), str(frame.columns[int(loc)])
    if (
        isinstance(feature, (int, np.integer))
        and 0 <= int(feature) < frame.shape[1]
    ):
        return int(feature), str(frame.columns[int(feature)])
    if isinstance(feature, (int, np.integer)):
        raise ValueError(f"feature index {int(feature)} out of range")
    raise KeyError(
        f"feature {feature!r} not found in X columns {list(frame.columns)}"
    )


def _final_model(model: Any) -> Any:
    while (pipe := _paths.pipeline_of(model)) is not None:
        model = pipe.steps[-1][1]
    return model


def _is_item(value: Any) -> bool:
    if isinstance(value, _ITEM_TYPES):
        return True
    try:
        if pd.isna(value):
            return False
        hash(value)
    except (TypeError, ValueError):
        return True
    return False


def _check_not_items(
    model: Any, col: pd.Series, col_name: Any, label: str
) -> None:
    msg = (
        f"feature {label!r} holds items; "
        "dependence needs a column of numbers or categories"
    )
    stack: list[Any] = [model]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if (pipe := _paths.pipeline_of(cur)) is not None:
            for _, step in pipe.steps:
                encoders = getattr(step, "encoders_", None)
                if isinstance(encoders, Mapping) and col_name in encoders:
                    raise ValueError(msg)
            stack.append(pipe.steps[-1][1])
            continue
        estimators = getattr(cur, "estimators_", None)
        if isinstance(estimators, Sequence) and not isinstance(
            estimators, (str, bytes)
        ):
            stack.extend(estimators)
        elif hasattr(cur, "models") and isinstance(
            getattr(cur, "models", None), Sequence
        ):
            stack.extend(member for _, member in _paths._members(cur))  # noqa: SLF001 - shared path traversal.
    if (
        isinstance(col.dtype, pd.CategoricalDtype)
        or _is_numeric(col.dtype)
        or pd.api.types.is_bool_dtype(col.dtype)
    ):
        return
    if any(_is_item(v) for v in col):
        raise ValueError(msg)


def _select_rows(
    n_total: int, rows: int | npt.ArrayLike | None, random_state: int
) -> _typing.IntArray:
    if rows is None:
        return np.arange(n_total, dtype=np.intp)
    if _is_bool(rows):
        raise ValueError(f"rows must be None, positive int, or ints: {rows!r}")
    if isinstance(rows, numbers.Integral):
        n_sel = int(rows)
        if n_sel <= 0:
            raise ValueError(f"rows must be a positive integer: {rows!r}")
        if n_sel >= n_total:
            return np.arange(n_total, dtype=np.intp)
        chosen = np.random.default_rng(random_state).choice(
            n_total, size=n_sel, replace=False
        )
        return np.sort(chosen).astype(np.intp)
    raw = np.asarray(rows)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(f"rows must be non-empty 1-D integers: {rows!r}")
    if raw.dtype == np.bool_:
        raise ValueError("rows must contain integers without booleans")
    if raw.dtype == object:
        if any(_is_bool(v) or not isinstance(v, numbers.Integral) for v in raw):
            raise ValueError("rows must contain integers without booleans")
        idx = np.asarray([int(v) for v in raw], dtype=np.intp)
    elif np.issubdtype(raw.dtype, np.integer):
        idx = raw.astype(np.intp)
    else:
        raise ValueError(f"rows must contain integers, got {raw.dtype}")
    if (idx < 0).any() or (idx >= n_total).any():
        raise ValueError(f"rows indices must lie in [0, {n_total - 1}]")
    return idx


def _build_grid(
    col: pd.Series,
    label: str,
    grid: Sequence[Any] | npt.ArrayLike | None,
    n_grid: int,
) -> tuple[npt.NDArray[Any], bool, bool, pd.CategoricalDtype | None]:
    cat_dtype: pd.CategoricalDtype | None = (
        col.dtype if isinstance(col.dtype, pd.CategoricalDtype) else None
    )
    is_num = _is_numeric(col.dtype)
    ordered = bool(cat_dtype.ordered) if cat_dtype is not None else is_num
    if grid is not None:
        if isinstance(grid, (str, bytes)) or not isinstance(
            grid, (Sequence, np.ndarray, pd.Index, pd.Series)
        ):
            raise ValueError(f"grid must be a 1-D sequence: {grid!r}")
        if isinstance(grid, np.ndarray) and grid.ndim != 1:
            raise ValueError(f"grid must be 1-D: got shape {grid.shape}")
        vals = list(grid)
        if not vals:
            raise ValueError("grid must be non-empty")
        if cat_dtype is not None:
            allowed = pd.Index(cat_dtype.categories, dtype=object).tolist()
            missing = [
                v
                for v in vals
                if bool(pd.isna(v))
                or not any(
                    not bool(pd.isna(c))
                    and _is_bool(c) == _is_bool(v)
                    and c == v
                    for c in allowed
                )
            ]
            if missing:
                raise ValueError(
                    f"grid {missing} not in declared categories "
                    f"{list(cat_dtype.categories)} for {label!r}"
                )
        if not is_num:
            return np.array(vals, dtype=object), True, ordered, cat_dtype
        try:
            return np.array(vals, dtype=np.float64), False, True, None
        except (TypeError, ValueError) as exc:
            raise ValueError(f"numeric grid required for {label!r}") from exc
    if cat_dtype is not None:
        cats = cat_dtype.categories.tolist()
        if not cats:
            raise ValueError(f"feature {label!r} has no declared categories")
        return np.array(cats, dtype=object), True, ordered, cat_dtype
    if not is_num:
        uniq_cat = pd.unique(col.dropna()).tolist()
        if not uniq_cat:
            raise ValueError(f"feature {label!r} has no non-null values")
        return np.array(uniq_cat, dtype=object), True, False, None
    raw = col.to_numpy(dtype=np.float64, na_value=np.nan)
    finite = raw[np.isfinite(raw)]
    if finite.size == 0:
        raise ValueError(f"feature {label!r} has no finite values")
    uniq = np.unique(finite)
    pts = (
        uniq
        if uniq.size <= n_grid
        else np.unique(np.quantile(finite, np.linspace(0.0, 1.0, n_grid)))
    )
    return pts.astype(np.float64, copy=True), False, True, None


def _correlated_features(
    frame: pd.DataFrame, col_pos: int, label: str
) -> tuple[tuple[str, float], ...]:
    if not _is_numeric(frame.iloc[:, col_pos].dtype):
        return ()
    x = frame.iloc[:, col_pos].to_numpy(dtype=np.float64, na_value=np.nan)
    x_fin = np.isfinite(x)
    found: list[tuple[str, float]] = []
    for j in range(frame.shape[1]):
        if j == col_pos or not _is_numeric(frame.iloc[:, j].dtype):
            continue
        y = frame.iloc[:, j].to_numpy(dtype=np.float64, na_value=np.nan)
        mask = x_fin & np.isfinite(y)
        if int(mask.sum()) < 2:
            continue
        xc, yc = x[mask] - x[mask].mean(), y[mask] - y[mask].mean()
        xs, ys = float(np.max(np.abs(xc))), float(np.max(np.abs(yc)))
        if xs == 0.0 or ys == 0.0:
            continue
        xn, yn = xc / xs, yc / ys
        denom = math.sqrt(float(np.dot(xn, xn)) * float(np.dot(yn, yn)))
        if denom == 0.0 or not math.isfinite(denom):
            continue
        r = max(-1.0, min(1.0, float(np.dot(xn, yn)) / denom))
        if abs(r) > 0.5:
            found.append((str(frame.columns[j]), r))
    found.sort(key=lambda pair: (-abs(pair[1]), pair[0]))
    if found:
        names = ", ".join(f"{name} (r={r:+.2f})" for name, r in found)
        _warnings.warn(
            f"feature {label!r} is correlated with {names}; "
            "some rows evaluated on the plot may not occur in practice",
            _warnings.LazyWarning,
        )
    return tuple(found)


def _align_probs(
    dist: distributions.CategoricalDistribution, classes: npt.NDArray[Any]
) -> _typing.FloatArray:
    probs = np.asarray(dist.probabilities, dtype=np.float64)
    if np.array_equal(dist.classes, classes):
        return probs
    idx = pd.Index(classes, dtype=object).get_indexer(
        pd.Index(dist.classes, dtype=object)
    )
    if (idx < 0).any():
        extra = list(dict.fromkeys(dist.classes[idx < 0]))
        raise ValueError(f"predicted classes {extra} not among {list(classes)}")
    aligned = np.zeros((dist.npdf, classes.size), dtype=np.float64)
    aligned[:, idx] = probs
    return aligned


@dataclasses.dataclass(frozen=True, eq=False)
class Dependence:
    """Result of :func:`dependence` for one feature.

    For regression, ``median``, ``lower[c]``, and ``upper[c]`` are averages
    across ``row_indices`` of each row's predicted median and central-interval
    endpoints (not the median or interval of the averaged mixture
    distribution). For classification, ``probabilities`` averages predicted
    class probabilities in ``classes`` order.

    Attributes:
        feature: Feature name.
        grid: Evaluation grid values, shape ``(n_grid,)``, read-only.
        is_categorical: Whether the feature is categorical.
        ordered: ``True`` for numeric and ordered ``pd.Categorical`` columns.
        task: ``"regression"`` or ``"classification"``.
        row_indices: Evaluated row positions, shape ``(n_rows,)``, ``np.intp``.
        correlated_features: ``(name, r)`` pairs with ``|r| > 0.5`` on full
            ``X``, sorted by descending ``|r|``.
        levels: Regression coverage levels, or ``()`` for classification.
        median: Average row median ``(n_grid,)``, float64.
        lower: Level to average ``(1 - c) / 2`` quantile ``(n_grid,)``.
        upper: Level to average ``(1 + c) / 2`` quantile ``(n_grid,)``.
        ice_median: Per-row medians ``(n_grid, n_rows)``, float64.
        ice_lower: Level to per-row ``(1 - c) / 2`` quantiles.
        ice_upper: Level to per-row ``(1 + c) / 2`` quantiles.
        classes: Class labels in ``classes_`` order ``(n_classes,)``.
        probabilities: Average class probabilities ``(n_grid, n_classes)``.
        ice_probabilities: Per-row probabilities ``(n_grid, n_rows, n_cls)``.
    """

    feature: str
    grid: npt.NDArray[Any]
    is_categorical: bool
    ordered: bool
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

    def __post_init__(self) -> None:
        if self.task not in ("regression", "classification"):
            raise ValueError(f"invalid task: {self.task!r}")
        for field in dataclasses.fields(self):
            name, val = field.name, getattr(self, field.name)
            if val is None or name in ("feature", "task"):
                continue
            if name in _DICT_FIELDS:
                frozen: Any = {
                    float(k): _freeze(v, np.float64) for k, v in val.items()
                }
            elif name in _FLOAT_FIELDS:
                frozen = _freeze(val, np.float64)
            elif name == "row_indices":
                frozen = _freeze(val, np.intp)
            elif name in ("grid", "classes"):
                frozen = _freeze(val)
            elif name in ("is_categorical", "ordered"):
                frozen = bool(val)
            elif name == "correlated_features":
                frozen = tuple((str(k), float(v)) for k, v in val)
            else:
                frozen = (
                    tuple(float(c) for c in val)
                    if name == "levels"
                    else tuple(val)
                )
            object.__setattr__(self, name, frozen)

    def __setstate__(self, state: dict[str, Any]) -> None:
        for key, value in state.items():
            object.__setattr__(self, key, value)
        self.__post_init__()

    def table(self) -> pd.DataFrame:
        """Returns one row per grid point, preserving ``pd.Categorical`` order.

        Returns:
            DataFrame with ``[feature, "median", "lower_<c>", "upper_<c>",
            ...]`` for regression or ``[feature, "p_<label>", ...]`` in
            ``classes_`` order for classification.
        """
        feat: Any = (
            pd.Categorical(
                self.grid.tolist(), list(self._categories), self.ordered
            )
            if self._categories is not None
            else (
                self.grid.tolist() if self.is_categorical else self.grid.copy()
            )
        )
        cols: dict[str, Any] = {}
        if self.task == "regression":
            assert (
                self.median is not None
                and self.lower is not None
                and self.upper is not None
            )
            cols["median"] = self.median.copy()
            for lvl in self.levels:
                cols[f"lower_{lvl}"], cols[f"upper_{lvl}"] = (
                    self.lower[lvl].copy(),
                    self.upper[lvl].copy(),
                )
        else:
            assert self.classes is not None and self.probabilities is not None
            for k, label in enumerate(self.classes):
                cols[f"p_{label}"] = self.probabilities[:, k].copy()
        frame = pd.DataFrame(cols)
        frame.insert(0, self.feature, feat, allow_duplicates=True)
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
        """Plots this dependence via :func:`lazy.plotting.plot_dependence`."""
        from lazy import plotting  # noqa: PLC0415 - matplotlib is optional.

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

    Evaluates ``model.predict_distribution`` in chunks of at most
    ``chunk_size`` pairs, keeping other columns fixed and preserving
    ``pd.CategoricalDtype`` and untouched dtypes. For regression, ``median``,
    ``lower[c]``, and ``upper[c]`` average each row's predicted median and
    ``(1 - c) / 2``, ``(1 + c) / 2`` quantiles (not the median or interval of
    the averaged mixture distribution). For classification, probabilities are
    averaged in ``classes_`` order. Emits one
    :class:`lazy._warnings.LazyWarning` when any other numeric non-bool column
    has pairwise-finite ``|r| > 0.5``.

    Args:
        model: Fitted estimator implementing ``predict_distribution(X)``.
        X: Feature table, shape ``(n_total, n_features)``.
        feature: Column label or non-negative integer position.
        grid: Optional explicit 1-D grid preserving exact order.
        n_grid: Maximum automatic numeric grid points (positive int).
        levels: Distinct coverage levels strictly in ``(0, 1)``.
        rows: ``None``, positive int sample count, or 1-D integer positions.
        random_state: Seed when ``rows`` is an int.
        chunk_size: Maximum rows per ``predict_distribution`` call.

    Returns:
        Frozen :class:`Dependence`.

    Raises:
        ValueError: On invalid inputs, item columns, non-finite numeric
            features, undeclared categories, or unknown predicted classes.
        KeyError: If a non-integer ``feature`` label is missing from ``X``.
        TypeError: If distribution types vary across chunks.
    """
    n_grid_i = _check_positive_int(n_grid, "n_grid")
    checked_levels = _check_levels(levels)
    chunk_i = _check_positive_int(chunk_size, "chunk_size")
    frame = _to_dataframe(X)
    col_pos, label = _resolve_feature(frame, feature)
    col = frame.iloc[:, col_pos]
    _check_not_items(model, col, frame.columns[col_pos], label)
    row_indices = _select_rows(len(frame), rows, random_state)
    grid_arr, is_cat, ordered, cat_dtype = _build_grid(
        col, label, grid, n_grid_i
    )
    correlated = _correlated_features(frame, col_pos, label)
    base_rows = frame.iloc[row_indices]
    n_rows, n_pts, n_lvl = (
        int(row_indices.size),
        int(grid_arr.size),
        len(checked_levels),
    )
    q_levels = np.array(
        [
            0.5,
            *((1 - c) / 2 for c in checked_levels),
            *((1 + c) / 2 for c in checked_levels),
        ],
        dtype=np.float64,
    )
    task: Literal["regression", "classification"] | None = None
    classes: npt.NDArray[Any] | None = None
    ice_probs: _typing.FloatArray | None = None
    ice_med: _typing.FloatArray | None = None
    ice_lo: dict[float, _typing.FloatArray] | None = None
    ice_hi: dict[float, _typing.FloatArray] | None = None

    for start in range(0, n_pts * n_rows, chunk_i):
        stop = min(start + chunk_i, n_pts * n_rows)
        flat = np.arange(start, stop, dtype=np.intp)
        g_idx, r_idx = flat // n_rows, flat % n_rows
        chunk = base_rows.iloc[r_idx].copy()
        sel = grid_arr[g_idx]
        vals: Any = (
            pd.Categorical(
                sel.tolist(), cat_dtype.categories, cat_dtype.ordered
            )
            if cat_dtype is not None
            else (sel.tolist() if is_cat else np.asarray(sel, dtype=np.float64))
        )
        chunk.isetitem(col_pos, vals)
        dist = model.predict_distribution(chunk)
        is_cls = isinstance(dist, distributions.CategoricalDistribution)
        if task is None:
            task = "classification" if is_cls else "regression"
            if is_cls:
                raw_cls = getattr(_final_model(model), "classes_", None)
                classes = np.array(
                    getattr(model, "classes_", dist.classes)
                    if raw_cls is None
                    else raw_cls,
                    copy=True,
                )
                if classes.ndim != 1 or classes.size == 0:
                    raise ValueError(f"invalid classes_ shape {classes.shape}")
                ice_probs = np.empty((n_pts, n_rows, classes.size), np.float64)
            else:
                ice_med = np.empty((n_pts, n_rows), np.float64)
                ice_lo = {
                    c: np.empty((n_pts, n_rows), np.float64)
                    for c in checked_levels
                }
                ice_hi = {
                    c: np.empty((n_pts, n_rows), np.float64)
                    for c in checked_levels
                }
        elif (task == "classification") != is_cls:
            raise TypeError("predict_distribution changed type across chunks")
        if task == "classification":
            assert classes is not None and ice_probs is not None
            aligned = _align_probs(dist, classes)
            if aligned.shape != (stop - start, classes.size):
                raise ValueError(
                    f"unexpected probability shape {aligned.shape}"
                )
            ice_probs[g_idx, r_idx, :] = aligned
        else:
            assert (
                ice_med is not None
                and ice_lo is not None
                and ice_hi is not None
            )
            q_vals = np.asarray(dist.ppf(q_levels), dtype=np.float64)
            if q_vals.shape != (stop - start, q_levels.size):
                raise ValueError(f"unexpected dist.ppf shape {q_vals.shape}")
            ice_med[g_idx, r_idx] = q_vals[:, 0]
            for idx, lvl in enumerate(checked_levels):
                ice_lo[lvl][g_idx, r_idx] = q_vals[:, 1 + idx]
                ice_hi[lvl][g_idx, r_idx] = q_vals[:, 1 + n_lvl + idx]

    common: dict[str, Any] = {
        "feature": label,
        "grid": grid_arr,
        "is_categorical": is_cat,
        "ordered": ordered,
        "task": task,
        "row_indices": row_indices,
        "correlated_features": correlated,
        "_categories": tuple(cat_dtype.categories.tolist())
        if cat_dtype is not None
        else None,
    }
    if task == "classification":
        assert ice_probs is not None
        return Dependence(
            **common,
            levels=(),
            classes=classes,
            probabilities=np.mean(ice_probs, axis=1, dtype=np.float64),
            ice_probabilities=ice_probs,
        )
    assert ice_med is not None and ice_lo is not None and ice_hi is not None
    return Dependence(
        **common,
        levels=checked_levels,
        median=np.mean(ice_med, axis=1, dtype=np.float64),
        lower={
            c: np.mean(ice_lo[c], axis=1, dtype=np.float64)
            for c in checked_levels
        },
        upper={
            c: np.mean(ice_hi[c], axis=1, dtype=np.float64)
            for c in checked_levels
        },
        ice_median=ice_med,
        ice_lower=ice_lo,
        ice_upper=ice_hi,
    )
