# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Shared validation split resolution and provenance records.

Normalizes fold counts, scikit-learn splitters, explicit fold pairs, holdout
indices or masks, and ``(X_val, y_val)`` pairs into an immutable
:class:`ResolvedSplits` record without importing :mod:`lazy.base`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import numbers
from typing import Any, Literal, TypeGuard

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import model_selection

from lazy import _calibration
from lazy import _typing

__all__ = ["ResolvedSplits", "SplitProvenance", "resolve_splits"]

SplitKind = Literal["kfold", "splitter", "folds", "holdout", "separate"]
_ARRAY_TYPES = (np.ndarray, pd.Series, pd.Index)


def _freeze_int(values: npt.ArrayLike) -> _typing.IntArray:
    """Returns a read-only ``np.intp`` copy of ``values``."""
    array = np.array(values, dtype=np.intp, copy=True)
    array.setflags(write=False)
    return array


@dataclasses.dataclass(frozen=True)
class SplitProvenance:
    """Immutable metadata describing a resolved validation split.

    Attributes:
        kind: One of ``"kfold"``, ``"splitter"``, ``"folds"``, ``"holdout"``,
            or ``"separate"``.
        n_rows: Number of training rows indexed by the split.
        n_splits: Number of internal folds (``0`` for ``"separate"``).
        splitter_name: Splitter class name, or ``None`` if unused.
        grouped: Whether group separation applied via ``groups`` or a grouped
            splitter name.
        chronological: Whether training precedes validation in every fold and
            validation blocks strictly increase in row index.
        covered_rows: Read-only sorted unique held-out row indices, shape
            ``(n_covered,)``.
        uncovered_rows: Read-only sorted indices in ``[0, n_rows)`` never held
            out, shape ``(n_uncovered,)``; empty for ``"separate"``.
        random_state: Integer seed used by the split, or ``None`` if unused.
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
        for name in ("covered_rows", "uncovered_rows"):
            object.__setattr__(self, name, _freeze_int(getattr(self, name)))

    def __setstate__(self, state: dict[str, Any]) -> None:
        for key, value in state.items():
            object.__setattr__(self, key, value)
        self.__post_init__()


@dataclasses.dataclass(frozen=True)
class ResolvedSplits:
    """Immutable resolved folds or external holdout pair with provenance.

    Attributes:
        folds: Tuple of ``(train_idx, val_idx)`` pairs of read-only 1-D
            ``np.intp`` arrays, or ``()`` for ``kind="separate"``.
        provenance: :class:`SplitProvenance` for this split.
        external: ``(X_val, y_val)`` for ``kind="separate"``, else ``None``.
    """

    folds: tuple[tuple[_typing.IntArray, _typing.IntArray], ...]
    provenance: SplitProvenance
    external: tuple[Any, Any] | None = None

    def __post_init__(self) -> None:
        frozen = tuple(
            (_freeze_int(train), _freeze_int(val)) for train, val in self.folds
        )
        object.__setattr__(self, "folds", frozen)

    def __setstate__(self, state: dict[str, Any]) -> None:
        for key, value in state.items():
            object.__setattr__(self, key, value)
        self.__post_init__()


def _is_seq(obj: Any) -> bool:
    return isinstance(obj, Sequence) and not isinstance(obj, str | bytes)


def _is_int(value: Any) -> TypeGuard[int | np.integer[Any]]:
    return not isinstance(value, bool | np.bool_) and isinstance(
        value, numbers.Integral
    )


def _has_mixed_bool(raw: Any) -> bool:
    if not _is_seq(raw) or isinstance(raw, _ARRAY_TYPES):
        return False
    flags = [isinstance(item, bool | np.bool_) for item in raw]
    return any(flags) and not all(flags)


def _is_fold_pair(obj: Any) -> bool:
    if not _is_seq(obj) or isinstance(obj, _ARRAY_TYPES) or len(obj) != 2:
        return False
    for side in obj:
        if isinstance(side, _ARRAY_TYPES):
            if side.ndim != 1:
                return False
        elif not _is_seq(side) or any(
            _is_seq(item) or isinstance(item, np.ndarray) for item in side
        ):
            return False
    return True


def _is_separate_pair(pair: tuple[Any, Any]) -> bool:
    X_val, y_val = pair
    if isinstance(X_val, pd.DataFrame):
        return True
    if isinstance(X_val, np.ndarray):
        return X_val.ndim == 2
    if (
        isinstance(X_val, str | bytes | Mapping)
        or not _is_seq(X_val)
        or (_is_fold_pair(X_val) and _is_fold_pair(y_val))
    ):
        return False
    try:
        return np.asarray(X_val).ndim == 2
    except ValueError:
        return False


def _check_groups(groups: Any, n_rows: int) -> npt.NDArray[Any] | None:
    if groups is None:
        return None
    if isinstance(groups, str | bytes | Mapping):
        raise ValueError("groups must be a 1-D array-like")
    arr = np.asarray(groups)
    if arr.ndim != 1 or arr.shape[0] != n_rows:
        raise ValueError(f"groups must be 1-D of length {n_rows}")
    if bool(np.any(pd.isna(arr))):
        raise ValueError("groups must not contain missing values")
    return arr


def _validate_indices(raw: Any, n_rows: int, name: str) -> _typing.IntArray:
    if isinstance(raw, str | bytes | Mapping) or _has_mixed_bool(raw):
        raise ValueError(f"{name} must be a 1-D integer index array")
    arr = np.asarray(raw)
    if arr.ndim != 1 or arr.size == 0 or arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"{name} must be a non-empty 1-D integer index array")
    if int(arr.min()) < 0 or int(arr.max()) >= n_rows:
        raise ValueError(f"{name} indices must lie in [0, {n_rows})")
    idx = _freeze_int(arr)
    if np.unique(idx).size != idx.size:
        raise ValueError(f"{name} must not contain duplicate indices")
    return idx


def _is_chronological(
    folds: Sequence[tuple[_typing.IntArray, _typing.IntArray]],
) -> bool:
    if not all(int(tr.max()) < int(va.min()) for tr, va in folds):
        return False
    return all(
        int(prev[1].max()) < int(curr[1].min())
        for prev, curr in zip(folds, folds[1:], strict=False)
    )


def _finalize_folds(
    raw_folds: Sequence[tuple[Any, Any]],
    n_rows: int,
    *,
    kind: SplitKind,
    splitter_name: str | None,
    groups: npt.NDArray[Any] | None,
    grouped: bool,
    chronological: bool = False,
    random_state: int | None = None,
) -> ResolvedSplits:
    if not raw_folds:
        raise ValueError("validation must produce at least one fold")
    folds: list[tuple[_typing.IntArray, _typing.IntArray]] = []
    for i, pair in enumerate(raw_folds):
        if not _is_seq(pair) or len(pair) != 2:
            raise ValueError(f"fold {i} must be a (train_idx, val_idx) pair")
        tr = _validate_indices(pair[0], n_rows, f"folds[{i}][0]")
        va = _validate_indices(pair[1], n_rows, f"folds[{i}][1]")
        seen = np.zeros(n_rows, dtype=bool)
        seen[tr] = True
        if np.any(seen[va]):
            raise ValueError(f"fold {i} has overlapping train and val indices")
        if groups is not None and (
            set(groups[tr].tolist()) & set(groups[va].tolist())
        ):
            raise ValueError(f"fold {i} leaks groups between train and val")
        folds.append((tr, va))
    covered = np.unique(np.concatenate([va for _, va in folds]))
    mask = np.zeros(n_rows, dtype=bool)
    mask[covered] = True
    prov = SplitProvenance(
        kind=kind,
        n_rows=n_rows,
        n_splits=len(folds),
        splitter_name=splitter_name,
        grouped=grouped,
        chronological=chronological,
        covered_rows=covered,
        uncovered_rows=np.flatnonzero(~mask),
        random_state=random_state,
    )
    return ResolvedSplits(folds=tuple(folds), provenance=prov)


def _resolve_separate(pair: tuple[Any, Any], n_rows: int) -> ResolvedSplits:
    X_val, y_val = pair
    if isinstance(X_val, pd.DataFrame):
        n_val = len(X_val)
    else:
        X_arr = np.asarray(X_val)
        if X_arr.ndim != 2:
            raise ValueError("X_val must be a 2-D array-like or DataFrame")
        n_val = int(X_arr.shape[0])
    if y_val is None or isinstance(y_val, str | bytes | Mapping | pd.DataFrame):
        raise ValueError("y_val must be a 1-D array-like")
    y_arr = np.asarray(y_val)
    if y_arr.ndim != 1 or n_val < 1 or y_arr.shape[0] != n_val:
        raise ValueError("X_val and y_val must be non-empty, matched, 1-D y")
    empty = np.empty(0, dtype=np.intp)
    prov = SplitProvenance(
        kind="separate",
        n_rows=n_rows,
        n_splits=0,
        splitter_name=None,
        grouped=False,
        chronological=False,
        covered_rows=empty,
        uncovered_rows=empty,
        random_state=None,
    )
    return ResolvedSplits(folds=(), provenance=prov, external=(X_val, y_val))


def _resolve_splitter(
    splitter: Any,
    n_rows: int,
    *,
    kind: SplitKind,
    y: Any,  # noqa: GS030 - scikit-learn's y.
    groups: npt.NDArray[Any] | None,
    random_state: int | None,
) -> ResolvedSplits:
    raw = list(splitter.split(np.zeros((n_rows, 1)), y, groups))
    name = type(splitter).__name__
    grouped = groups is not None or (kind == "splitter" and "Group" in name)
    res = _finalize_folds(
        raw,
        n_rows,
        kind=kind,
        splitter_name=name,
        groups=groups,
        grouped=grouped,
        random_state=random_state,
    )
    if kind != "splitter":
        return res
    raw_seed = getattr(splitter, "random_state", None)
    is_chrono = isinstance(
        splitter, model_selection.TimeSeriesSplit
    ) or _is_chronological(res.folds)
    prov = dataclasses.replace(
        res.provenance,
        chronological=is_chrono,
        random_state=int(raw_seed) if _is_int(raw_seed) else None,
    )
    return ResolvedSplits(folds=res.folds, provenance=prov)


def _resolve_holdout(
    validation: Any, n_rows: int, groups: npt.NDArray[Any] | None
) -> ResolvedSplits:
    if isinstance(validation, str | bytes | Mapping) or _has_mixed_bool(
        validation
    ):
        raise ValueError(f"unsupported validation: {validation!r}")
    arr = np.asarray(validation)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"unsupported validation: {validation!r}")
    if arr.dtype.kind == "b":
        if arr.shape[0] != n_rows:
            raise ValueError(f"boolean holdout mask must have length {n_rows}")
        val, train = np.flatnonzero(arr), np.flatnonzero(~arr)
    elif arr.dtype.kind in ("i", "u"):
        val = _validate_indices(validation, n_rows, "validation")
        mask = np.zeros(n_rows, dtype=bool)
        mask[val] = True
        train = np.flatnonzero(~mask)
    else:
        raise ValueError(f"unsupported holdout dtype: {arr.dtype}")
    if train.size == 0 or val.size == 0:
        raise ValueError("holdout split must leave non-empty train and val")
    return _finalize_folds(
        [(train, val)],
        n_rows,
        kind="holdout",
        splitter_name=None,
        groups=groups,
        grouped=groups is not None,
    )


def resolve_splits(
    validation: Any,
    n_rows: int,
    *,
    y: Any = None,  # noqa: GS030 - scikit-learn's y.
    groups: Any = None,
    random_state: int | None = 0,
) -> ResolvedSplits:
    """Resolves a validation spec into immutable folds or an external pair.

    Supported ``validation`` inputs:
      1. ``int >= 2`` (not ``bool``): ``GroupKFold`` when ``groups`` is given,
         else shuffled ``KFold`` seeded by ``random_state``.
      2. scikit-learn CV splitter (object with callable ``.split``). Time
         order is requested through splitters such as ``TimeSeriesSplit``.
      3. Non-empty sequence of ``(train_idx, val_idx)`` 1-D integer pairs.
      4. Holdout 1-D integer indices or boolean mask of length ``n_rows``.
      5. Independent ``(X_val, y_val)`` 2-tuple (2-D DataFrame/array-like and
         matching 1-D target of length ``>= 1``); bypasses ``groups``.

    Args:
        validation: Validation specification in one of the five forms above.
        n_rows: Number of training rows (``>= 1`` for ``"separate"``, else
            ``>= 2``).
        y: Optional target array forwarded to CV splitters.
        groups: Optional 1-D group labels of length ``n_rows`` checked for
            zero train/val overlap on every internal fold.
        random_state: Optional integer seed for shuffled ``KFold``.

    Returns:
        :class:`ResolvedSplits` with read-only ``intp`` index arrays (or
        ``external=(X_val, y_val)``) and :class:`SplitProvenance`.

    Raises:
        ValueError: If inputs are invalid or any fold leaks rows or groups.
    """
    seed = _calibration.check_random_state(random_state)
    if not _is_int(n_rows) or int(n_rows) < 1:
        raise ValueError(f"n_rows must be an integer >= 1: {n_rows=}")
    count = int(n_rows)
    if (
        isinstance(validation, tuple)
        and len(validation) == 2
        and _is_separate_pair(validation)
    ):
        return _resolve_separate(validation, count)
    if count < 2:
        raise ValueError(f"n_rows must be an integer >= 2: {count=}")
    grp = _check_groups(groups, count)
    if isinstance(validation, bool | np.bool_):
        raise ValueError("validation must not be a boolean scalar")
    if isinstance(validation, numbers.Integral):
        k = int(validation)
        if k < 2:
            raise ValueError(f"integer validation must be >= 2: {k=}")
        splitter: Any = (
            model_selection.GroupKFold(n_splits=k)
            if grp is not None
            else model_selection.KFold(
                n_splits=k, shuffle=True, random_state=seed
            )
        )
        return _resolve_splitter(
            splitter,
            count,
            kind="kfold",
            y=y,
            groups=grp,
            random_state=None if grp is not None else seed,
        )
    if not isinstance(validation, str | bytes) and callable(
        getattr(validation, "split", None)
    ):
        return _resolve_splitter(
            validation,
            count,
            kind="splitter",
            y=y,
            groups=grp,
            random_state=None,
        )
    if (
        _is_seq(validation)
        and not isinstance(validation, _ARRAY_TYPES)
        and validation
        and all(_is_fold_pair(item) for item in validation)
    ):
        return _finalize_folds(
            validation,
            count,
            kind="folds",
            splitter_name=None,
            groups=grp,
            grouped=grp is not None,
        )
    return _resolve_holdout(validation, count, grp)
