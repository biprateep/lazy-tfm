# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Shared validation split resolution and provenance records."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import dataclasses
import numbers
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn import model_selection

from lazy import _calibration
from lazy import _typing

__all__ = ["ResolvedSplits", "SplitProvenance", "resolve_splits"]
SplitKind = Literal["kfold", "splitter", "folds", "holdout", "separate"]
_ARRAYS = (np.ndarray, pd.Series, pd.Index)
_ACCEPTED = (
    "validation must be an int >= 2, a scikit-learn CV splitter, an iterable "
    "of (train, val) index pairs, 1-D holdout indices or boolean mask, or "
    "an (X_val, y_val) 2-tuple"
)


def _freeze(values: Any) -> _typing.IntArray:
    arr = np.array(values, dtype=np.intp, copy=True)
    arr.setflags(write=False)
    return arr


def _restore(obj: Any, state: dict[str, Any]) -> None:
    for key, val in state.items():
        object.__setattr__(obj, key, val)
    obj.__post_init__()


@dataclasses.dataclass(frozen=True)
class SplitProvenance:
    """Immutable metadata describing a resolved validation split.

    Attributes:
        kind: ``"kfold"``, ``"splitter"``, ``"folds"``, ``"holdout"``, or
            ``"separate"``.
        n_rows: Number of training rows indexed by the split.
        n_splits: Number of internal folds (``0`` for ``"separate"``).
        splitter_name: Splitter class name, or ``None``.
        grouped: Whether group separation was applied via ``groups``.
        chronological: Whether train precedes val and val blocks increase.
        covered_rows: Read-only sorted unique held-out indices.
        uncovered_rows: Read-only sorted indices never held out.
        random_state: Integer seed used by the split, or ``None``.
    """

    kind: SplitKind
    n_rows: int
    n_splits: int
    splitter_name: str | None
    grouped: bool
    chronological: bool
    covered_rows: _typing.IntArray
    uncovered_rows: _typing.IntArray
    random_state: int | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "covered_rows", _freeze(self.covered_rows))
        object.__setattr__(self, "uncovered_rows", _freeze(self.uncovered_rows))

    def __setstate__(self, state: dict[str, Any]) -> None:
        _restore(self, state)


@dataclasses.dataclass(frozen=True)
class ResolvedSplits:
    """Immutable resolved folds or external holdout pair with provenance.

    Attributes:
        folds: Read-only 1-D ``intp`` ``(train, val)`` pairs, or ``()``.
        provenance: :class:`SplitProvenance` for this split.
        external: ``(X_val, y_val)`` for ``kind="separate"``, else ``None``.
    """

    folds: tuple[tuple[_typing.IntArray, _typing.IntArray], ...]
    provenance: SplitProvenance
    external: tuple[Any, Any] | None = None

    def __post_init__(self) -> None:
        pairs = tuple((_freeze(t), _freeze(v)) for t, v in self.folds)
        object.__setattr__(self, "folds", pairs)

    def __setstate__(self, state: dict[str, Any]) -> None:
        _restore(self, state)


def _is_seq(obj: Any) -> bool:
    return isinstance(obj, Sequence) and not isinstance(obj, str | bytes)


def _is_scalar(obj: Any) -> bool:
    return isinstance(obj, numbers.Number | np.generic)


def _is_side(obj: Any) -> bool:
    return isinstance(obj, _ARRAYS) or _is_seq(obj)


def _is_pair(obj: Any) -> bool:
    return (
        _is_seq(obj)
        and not isinstance(obj, _ARRAYS)
        and len(obj) == 2
        and _is_side(obj[0])
        and _is_side(obj[1])
    )


def _is_separate(xv: Any, yv: Any) -> bool:
    if isinstance(xv, pd.DataFrame) or (
        isinstance(xv, np.ndarray) and xv.ndim == 2
    ):
        return True
    rows_ok = (
        _is_seq(xv)
        and not isinstance(xv, _ARRAYS)
        and bool(xv)
        and all(_is_seq(r) or isinstance(r, np.ndarray) for r in xv)
    )
    y_ok = (isinstance(yv, _ARRAYS) and yv.ndim == 1) or (
        _is_seq(yv)
        and not isinstance(yv, _ARRAYS)
        and all(_is_scalar(v) or isinstance(v, str) for v in yv)
    )
    return rows_ok and y_ok


def _check_idx(raw: Any, n_rows: int, name: str) -> _typing.IntArray:
    n_bool = (
        sum(isinstance(x, bool | np.bool_) for x in raw)
        if _is_seq(raw) and not isinstance(raw, _ARRAYS)
        else 0
    )
    if not _is_side(raw) or (0 < n_bool < len(raw)):
        raise ValueError(f"{name} must be a 1-D integer index array")
    arr = np.asarray(raw)
    if arr.ndim != 1 or arr.size == 0 or arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"{name} must be a non-empty 1-D integer index array")
    if int(arr.min()) < 0 or int(arr.max()) >= n_rows:
        raise ValueError(f"{name} indices must lie in [0, {n_rows})")
    idx = _freeze(arr)
    if np.unique(idx).size != idx.size:
        raise ValueError(f"{name} must not contain duplicate indices")
    return idx


def _finalize(
    raw: Sequence[tuple[Any, Any]],
    n_rows: int,
    kind: SplitKind,
    name: str | None,
    groups: Any,
    seed: int | None = None,
) -> ResolvedSplits:
    if not raw:
        raise ValueError("validation must produce at least one fold")
    folds: list[tuple[_typing.IntArray, _typing.IntArray]] = []
    for i, pair in enumerate(raw):
        if not _is_pair(pair):
            raise ValueError(_ACCEPTED)
        tr = _check_idx(pair[0], n_rows, f"folds[{i}][0]")
        va = _check_idx(pair[1], n_rows, f"folds[{i}][1]")
        seen = np.zeros(n_rows, dtype=bool)
        seen[tr] = True
        if np.any(seen[va]):
            raise ValueError(f"fold {i} has overlapping train and val indices")
        if groups is not None and (set(groups[tr]) & set(groups[va])):
            raise ValueError(f"fold {i} leaks groups between train and val")
        folds.append((tr, va))
    cov = np.unique(np.concatenate([v for _, v in folds]))
    mask = np.zeros(n_rows, dtype=bool)
    mask[cov] = True
    chrono = all(int(t.max()) < int(v.min()) for t, v in folds) and all(
        int(a[1].max()) < int(b[1].min())
        for a, b in zip(folds, folds[1:], strict=False)
    )
    prov = SplitProvenance(
        kind,
        n_rows,
        len(folds),
        name,
        groups is not None,
        chrono,
        cov,
        np.flatnonzero(~mask),
        seed,
    )
    return ResolvedSplits(tuple(folds), prov)


def _run_cv(
    spec: Any,
    X: Any,
    n: int,
    kind: SplitKind,
    y: Any,
    grp: Any,  # noqa: GS030
) -> ResolvedSplits:
    cv = model_selection.check_cv(spec)
    try:
        raw = list(cv.split(X, y, grp))
    except (TypeError, ValueError) as exc:
        if kind != "folds":
            raise
        raise ValueError(_ACCEPTED) from exc
    rs = getattr(cv, "random_state", None)
    ok_rs = kind != "folds" and not isinstance(rs, bool | np.bool_)
    seed = int(rs) if ok_rs and isinstance(rs, numbers.Integral) else None
    name = None if kind == "folds" else type(cv).__name__
    return _finalize(raw, n, kind, name, grp, seed)


def _resolve_separate(xv: Any, yv: Any, n_rows: int) -> ResolvedSplits:
    if isinstance(xv, pd.DataFrame):
        nv = len(xv)
    else:
        xa = np.asarray(xv)
        if xa.ndim != 2:
            raise ValueError("X_val must be 2-D or a DataFrame")
        nv = int(xa.shape[0])
    if yv is None or isinstance(yv, str | bytes | Mapping | pd.DataFrame):
        raise ValueError("y_val must be a 1-D array-like")
    ya = np.asarray(yv)
    if ya.ndim != 1 or nv < 1 or ya.shape[0] != nv:
        raise ValueError("X_val and y_val must match and be non-empty")
    e = np.empty(0, dtype=np.intp)
    prov = SplitProvenance(
        "separate", n_rows, 0, None, False, False, e, e, None
    )
    return ResolvedSplits((), prov, (xv, yv))


def _resolve_holdout(
    validation: Any, n_rows: int, groups: Any
) -> ResolvedSplits:
    arr = np.asarray(validation)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{_ACCEPTED}; got {type(validation).__name__}")
    if arr.dtype.kind == "b":
        if arr.shape[0] != n_rows:
            raise ValueError(f"boolean holdout mask needs length {n_rows}")
        val, train = np.flatnonzero(arr), np.flatnonzero(~arr)
    elif arr.dtype.kind in ("i", "u"):
        val = _check_idx(validation, n_rows, "validation")
        mask = np.zeros(n_rows, dtype=bool)
        mask[val] = True
        train = np.flatnonzero(~mask)
    else:
        raise ValueError(f"{_ACCEPTED}; got dtype {arr.dtype}")
    if train.size == 0 or val.size == 0:
        raise ValueError("holdout split must leave non-empty train and val")
    return _finalize([(train, val)], n_rows, "holdout", None, groups)


def resolve_splits(
    validation: Any,
    X: Any,  # noqa: GS030 - scikit-learn's X.
    *,
    y: Any = None,  # noqa: GS030 - scikit-learn's y.
    groups: Any = None,
    classifier: bool = False,
    random_state: int | None = 0,
) -> ResolvedSplits:
    """Resolves a validation spec into immutable folds or an external pair.

    Args:
        validation: ``int >= 2``, CV splitter, iterable of ``(train, val)``
            pairs, 1-D holdout indices/mask, or ``(X_val, y_val)`` 2-tuple.
        X: Training features passed verbatim to splitters.
        y: Target for splitters; required for int with ``classifier=True``.
        groups: Optional 1-D group labels checked for zero fold leakage.
        classifier: If ``True``, stratify integer folds on ``y``.
        random_state: Optional integer seed for shuffled K-fold splitters.

    Returns:
        :class:`ResolvedSplits` with read-only ``intp`` arrays and provenance.

    Raises:
        ValueError: If inputs are invalid or any fold leaks rows or groups.
    """
    seed = _calibration.check_random_state(random_state)
    shape = getattr(X, "shape", None)
    bad_x = isinstance(X, str | bytes | Mapping) or (
        shape is not None and not shape
    )
    if bad_x:
        raise ValueError(f"X must be a 1-D or 2-D array-like: {type(X)}")
    try:
        n = int(shape[0]) if shape is not None else len(X)
    except TypeError as exc:
        raise ValueError(f"X must be array-like: {type(X)}") from exc
    if n < 1:
        raise ValueError(f"X must have at least 1 row: {n=}")
    if isinstance(validation, tuple) and len(validation) == 2:
        xv, yv = validation
        if _is_separate(xv, yv):
            return _resolve_separate(xv, yv, n)
    if n < 2:
        raise ValueError(f"X must have at least 2 rows: {n=}")
    grp = None
    if groups is not None:
        if isinstance(groups, str | bytes | Mapping):
            raise ValueError("groups must be a 1-D array-like")
        grp = np.asarray(groups)
        if grp.ndim != 1 or grp.shape[0] != n or bool(np.any(pd.isna(grp))):
            raise ValueError(f"groups must be 1-D of length {n}, no NaNs")
    if isinstance(validation, bool | np.bool_):
        raise ValueError(f"{_ACCEPTED}; got bool")
    if isinstance(validation, numbers.Integral):
        k = int(validation)
        if k < 2:
            raise ValueError(f"{_ACCEPTED}; got {k=}")
        if classifier and y is None:
            raise ValueError("y is required when classifier=True")
        if grp is not None and not classifier:
            return _run_cv(
                model_selection.GroupKFold(n_splits=k), X, n, "kfold", y, grp
            )
        cls: Any = (
            model_selection.StratifiedGroupKFold
            if classifier and grp is not None
            else model_selection.StratifiedKFold
            if classifier
            else model_selection.KFold
        )
        cv = cls(n_splits=k, shuffle=True, random_state=seed)
        return _run_cv(cv, X, n, "kfold", y, grp)
    if not isinstance(validation, str | bytes) and callable(
        getattr(validation, "split", None)
    ):
        return _run_cv(validation, X, n, "splitter", y, grp)
    if (isinstance(validation, _ARRAYS) and validation.ndim == 1) or (
        _is_seq(validation)
        and bool(validation)
        and all(map(_is_scalar, validation))
    ):
        return _resolve_holdout(validation, n, grp)
    if isinstance(validation, Iterator):
        return _run_cv(validation, X, n, "folds", y, grp)
    if _is_seq(validation) and not isinstance(validation, _ARRAYS):
        if not validation:
            raise ValueError("validation must produce at least one fold")
        if all(map(_is_pair, validation)):
            return _run_cv(validation, X, n, "folds", y, grp)
    raise ValueError(f"{_ACCEPTED}; got {type(validation).__name__}")
