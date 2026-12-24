# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""A Tabularizer that reads the columns it is given, for attributions.

:mod:`lazy.interp` explains a model at a stage inside a
:class:`~lazy.encoders.Tabularizer`, where some columns of items are their
embeddings' columns (:func:`embed`), and refits it on tables with some
columns left out. :class:`Reading` is the Tabularizer of such a model:
:func:`reading` makes one to refit and :func:`fitted_reading` one from a
fitted Tabularizer. None of this is public API.
"""

from __future__ import annotations

from collections.abc import (
    Callable,
    Container,
    Hashable,
    Iterable,
    Mapping,
    Sequence,
)
import itertools
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import base as sklearn_base
from sklearn.utils import validation

from lazy import _inputs
from lazy import _typing
from lazy.encoders import _base
from lazy.encoders import _schema
from lazy.encoders import tabularizer

__all__ = [
    "Reading",
    "embed",
    "fit_embed",
    "fitted_reading",
    "item_positions",
    "new_encoders",
    "new_steps",
    "reading",
]


class Reading(tabularizer.Tabularizer):
    """A Tabularizer that reads only the columns it is given.

    Each column of items of ``embedded`` is given as some of its
    embedding's columns, as :func:`embed` gives them, and read as they are.
    A column of ``columns`` that a table lacks is left out of the fit, with
    its weight. With no column to read, or none kept, the table is a
    column of standard normal noise, ``"noise"``, drawn afresh for each
    table from a generator that each fit seeds with 0. Each augmentation is
    seeded as the Tabularizer seeds it, by its column's place in
    ``columns``.

    Attributes:
        embedded: Columns of items -> the columns of their embeddings,
            ``<column>__<name>``, in order; empty for none.
    """

    def __init__(
        self,
        columns: Mapping[Hashable, Any] | None,
        *,
        n_columns: int | None,
        table: str | tabularizer.Source,
        statistics: Any,
        weights: str | Sequence[float] | None,
        reducer: Any,
        noise_floor: bool,
        remainder: Any,
        categorical_encoder: Any,
        random_state: int | None,
        embedded: Mapping[Hashable, Sequence[str]],
        groups: tuple[tuple[Hashable, ...], ...] | None = None,
        validation: Any = None,
    ) -> None:
        super().__init__(
            columns,
            n_columns=n_columns,
            table=table,
            statistics=statistics,
            weights=weights,
            reducer=reducer,
            noise_floor=noise_floor,
            remainder=remainder,
            categorical_encoder=categorical_encoder,
            random_state=random_state,
            validation=validation,
        )
        self.embedded = embedded
        self.groups = groups
        self._orig_rest_names: tuple[Hashable, ...] | None = None
        self._packed_labels: dict[Hashable, Hashable] = {}

    def _is_declared_group(self, frame: pd.DataFrame, column: Hashable) -> bool:
        """Whether ``column`` is a grouped multi-channel tuple key."""
        if self.groups is not None:
            return column in self.groups
        return _schema.is_column_group(frame, column)

    def _rest_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Restores original remainder labels for fitted sub-steps."""
        rest = super()._rest_frame(frame)
        if self._orig_rest_names is not None:
            return rest.set_axis(self._orig_rest_names, axis=1)
        return rest

    @property
    def _idle(self) -> bool:
        """Whether the fit had no column to read, and reads none."""
        return (
            not self.encoders_
            and not self._table_positions
            and _drops(self.remainder_)
        )

    def _fit_table(  # noqa: GS030 - scikit-learn's X, y.
        self, X: Any, y: Any, groups: Any = None
    ) -> pd.DataFrame:
        """Fits on the columns it is given; noise if there is none.

        Args:
            X: The table, as :func:`embed` gives it.
            y: The targets, as the Tabularizer's ``_fit_table`` takes them.
            groups: Optional group labels forwarded to the Tabularizer.

        Returns:
            The table as :meth:`transform` returns it.

        Raises:
            TypeError: As :meth:`fit` raises it.
            UnknownNameError: As :meth:`fit` raises it.
            ValueError: As :meth:`fit` raises it.
        """
        frame = tabularizer._frame(X)  # noqa: SLF001 - the Tabularizer's reading of a table.
        declared_scalars = (
            col
            for col, spec in (self.columns or {}).items()
            if isinstance(spec, str) and spec in _schema.SCALAR_ROLES
        )
        item_names: list[Hashable] = []
        for col in self._item_columns():
            item_names.append(col)
            if isinstance(col, tuple) and self._is_declared_group(frame, col):
                item_names.extend(col)
        names = itertools.chain(
            item_names,
            declared_scalars,
            *self.embedded.values(),
        )
        if not frame.shape[1] or (
            _drops(self.remainder)
            and not any(_has_single_column(frame, name) for name in names)
        ):
            self._reset()
            self._check_parameters()
            self.encoders_: dict[Hashable, _base.BaseEncoder] = {}
            self._groups: dict[Hashable, tuple[Hashable, ...]] = {}
            self.remainder_ = "drop"
            self.n_features_in_ = frame.shape[1]
            self._input_dtypes = tuple(
                zip(frame.columns, frame.dtypes, strict=True)
            )
            self._rest_columns = ()
            self._rest_names = []
            self._table_positions = None
            table = frame.iloc[:, :0]
        else:
            table = super()._fit_table(X, y, groups=groups)
        self._noise_rng = np.random.default_rng(0)
        return self._noise_if_empty(table)

    def transform(self, X: Any) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X.
        """The Tabularizer's table, or noise if it has no column.

        Args:
            X: A table with the columns of the one given to ``fit``.

        Returns:
            The table, with the index of ``X``.

        Raises:
            sklearn.exceptions.NotFittedError: If it is not fitted.
            ValueError: If the columns of ``X`` are not those of ``fit``.
        """
        validation.check_is_fitted(self, "encoders_")
        if self._idle:
            return self._noise_if_empty(tabularizer._frame(X).iloc[:, :0])  # noqa: SLF001 - as in _fit_table.
        return self._noise_if_empty(super().transform(X))

    def _fit_through(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: Any,
        y: Any,
        later: Sequence[tuple[str, Any]],
        model: tuple[str, Any],
        params_for: Callable[[str | None, _typing.IntArray], dict[str, Any]],
    ) -> pd.DataFrame:
        """Trains as the Tabularizer does, unless it reads no column.

        Args:
            X: The context, as the Tabularizer's ``_fit_through`` takes it.
            y: Its finite targets, shape (n_rows,).
            later: The fitted ``(name, step)`` pairs between this one and the
                model.
            model: The pipeline's ``(name, model)`` pair.
            params_for: Callable returning fit parameters for a step or model
                name sliced to the given row positions.

        Returns:
            The trained step's table of ``X``.
        """
        if self._idle:
            return self.transform(X)
        return super()._fit_through(X, y, later, model, params_for)

    def _noise_if_empty(self, table: pd.DataFrame) -> pd.DataFrame:
        """A table, or a column of noise with its index if it has none."""
        if table.shape[1]:
            return table
        return _inputs.noise(self._noise_rng, table.index)

    def _reset(self) -> None:
        """Removes what a fit set, the generator of noise too."""
        super()._reset()
        self.__dict__.pop("_noise_rng", None)
        self._orig_rest_names = None
        self._packed_labels = {}

    def _column_positions(
        self, frame: pd.DataFrame, column: Hashable
    ) -> int | tuple[int | None, ...]:
        """Allows partially present grouped columns in removal coalitions."""
        if column in self._packed_labels and _has_single_column(
            frame, self._packed_labels[column]
        ):
            return tabularizer._position(  # noqa: SLF001 - shared lookup.
                frame, self._packed_labels[column]
            )
        return tabularizer._positions_of(  # noqa: SLF001 - shared lookup.
            frame, column, allow_missing=True
        )

    def _given(self, X: Any) -> tuple[Any, list[tuple[int, Hashable, Any]]]:  # noqa: GS030 - scikit-learn's X.
        """The packed table, and the columns of items that it has.

        Args:
            X: The table, as :func:`embed` gives it.

        Returns:
            A tuple (table, given), as the Tabularizer's ``_given`` gives
            it: a column given as embedding columns is read by an encoder
            that passes them on.
        """
        packed, present, packed_labels = _packed(self.embedded, X)
        self._packed_labels = packed_labels
        packed_frame = tabularizer._frame(packed)  # noqa: SLF001 - as in _fit_table.
        # Relies on reading() / fitted_reading() supplying resolved item
        # columns; Reading does not infer on its own.
        item_columns = self._item_columns()
        self._declared_roles = {
            _schema.column_key(col): spec
            for col, spec in (self.columns or {}).items()
            if isinstance(spec, str)
            and spec in _schema.SCALAR_ROLES
            and _has_single_column(packed_frame, col)
        }
        return packed, [
            (
                index,
                column,
                _embedding(
                    column,
                    present[column],
                    grouped=self._is_declared_group(packed_frame, column),
                )
                if column in present
                else spec,
            )
            for index, (column, spec) in enumerate(item_columns.items())
            if column in present
            or _has_single_column(packed_frame, column)
            or (
                isinstance(column, tuple)
                and self._is_declared_group(packed_frame, column)
                and any(
                    _has_single_column(packed_frame, member)
                    for member in column
                )
            )
        ]

    def _packed(self, X: Any) -> Any:  # noqa: GS030 - scikit-learn's X.
        """A table with each embedding's columns as one column of vectors.

        Args:
            X: A table, as :func:`embed` gives it.

        Returns:
            The table, as :func:`_packed` gives it.
        """
        return _packed(
            self.embedded,
            X,
            known_labels=self._packed_labels,
        )[0]

    def _weights_of(
        self, given: Sequence[tuple[int, Hashable, Any]]
    ) -> str | Sequence[float] | None:
        """``weights`` of the columns of items read, and of the table.

        Args:
            given: The columns read, as :meth:`_given` gives them.

        Returns:
            ``weights`` itself, unless it is a list: then the weights of the
            columns read, in order, and the table's, last.
        """
        weights = self.weights
        if weights is None or isinstance(weights, str):
            return weights
        read = {column for _, column, _ in given}
        item_columns = self._item_columns()
        return [
            *(
                weight
                for column, weight in zip(item_columns, weights, strict=False)
                if column in read
            ),
            *list(weights)[len(item_columns) :],
        ]

    def _reads_items(self, column: Hashable) -> bool:
        """Whether a column is given as its items, not its embedding.

        Args:
            column: A column of items.

        Returns:
            Whether ``column`` is not in ``embedded``.
        """
        return column not in self.embedded


class _Embedding(_base.BaseEncoder):
    """An encoder of items that are embeddings already: vectors of floats.

    It passes each vector on as it is.

    Attributes:
        names: The name of each element of a vector, without the column's
            prefix, as :meth:`get_feature_names_out` gives them.
    """

    modality = "embedding"

    def __init__(
        self,
        names: tuple[str, ...] = (),
        *,
        batch_size: int = _base.BASE_DEFAULTS["batch_size"],
        cache: bool = False,
    ) -> None:
        self.names = names
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        """The length of each vector."""
        return len(self.names)

    def _encode(self, items: list[Any]) -> _typing.FloatArray:
        """The vectors, stacked."""
        return np.stack([np.asarray(item, dtype=np.float64) for item in items])

    def transform(self, X: Any) -> _typing.FloatArray:  # noqa: GS030 - sklearn X.
        """Passes embedding vectors through, preserving cell-level ``NaN``.

        Args:
            X: One column of embedding vectors or missing items.

        Returns:
            The vectors, shape ``(n_items, n_features_out)``, with cell-level
            ``NaN`` entries restored after ``BaseEncoder`` validation.
        """
        validation.check_is_fitted(self, "_n_features_out")
        items = _base._as_items(X)  # noqa: SLF001 - shared item extraction.
        cleaned: list[Any] = []
        nan_masks: list[tuple[int, npt.NDArray[np.bool_]]] = []
        for idx, item in enumerate(items):
            if _base._is_missing(item):  # noqa: SLF001 - shared missing check.
                cleaned.append(None)
                continue
            arr = np.asarray(item, dtype=np.float64)
            mask = np.isnan(arr)
            if bool(mask.any()):
                nan_masks.append((idx, mask))
                cleaned.append(np.where(mask, 0.0, arr))
            else:
                cleaned.append(arr)
        rows = super().transform(cleaned)
        for idx, mask in nan_masks:
            rows[idx, mask] = np.nan
        return rows

    def get_feature_names_out(
        self, input_features: npt.ArrayLike | None = None
    ) -> npt.NDArray[np.object_]:
        """The names of the output columns: ``names``.

        Args:
            input_features: Ignored; scikit-learn passes it.

        Returns:
            ``names``, shape (n_features_out,).
        """
        del input_features  # Unused: the names are given.
        validation.check_is_fitted(self, "_n_features_out")
        return np.array(self.names, dtype=object)


def _has_single_column(frame: pd.DataFrame, name: Hashable) -> bool:
    """Whether ``name`` selects one exact column (not a MultiIndex level)."""
    try:
        loc = frame.columns.get_loc(name)
    except (KeyError, TypeError):
        return False
    return isinstance(loc, int)


def _embedding(
    column: Hashable, names: Sequence[str], *, grouped: bool = True
) -> _Embedding:
    """The encoder of some of a column's embedding columns.

    Args:
        column: The column of items.
        names: Its embedding columns, ``<column>__<name>``.
        grouped: Whether ``column`` is a grouped multi-channel tuple key.

    Returns:
        An unfitted :class:`_Embedding` of them.
    """
    prefix = f"{_schema.source_label(column, grouped=grouped)}__"
    return _Embedding(tuple(name.removeprefix(prefix) for name in names))


def _drops(remainder: Any) -> bool:
    """Whether ``remainder`` is ``"drop"``."""
    return isinstance(remainder, str) and remainder == "drop"


def _unique_name(base: str, used: Container[str]) -> str:
    """Returns ``base`` or ``f'{base}_{k}'`` not present in ``used``."""
    name = base
    suffix = 0
    while name in used:
        suffix += 1
        name = f"{base}_{suffix}"
    return name


def _alias_of(
    aliases: Mapping[tuple[bool, Hashable], str], column: Hashable
) -> Hashable:
    """Looks up ``column`` in ``aliases`` using ``_schema.column_key``."""
    return aliases.get(_schema.column_key(column), column)


def _stage_aliases(
    columns: Sequence[Hashable], reserved: Iterable[str]
) -> dict[tuple[bool, Hashable], str]:
    """Maps non-string column labels to unique string names for mixed stages."""
    if all(isinstance(col, str) for col in columns):
        return {}
    used = set(reserved) | {col for col in columns if isinstance(col, str)}
    aliases: dict[tuple[bool, Hashable], str] = {}
    for col in columns:
        key = _schema.column_key(col)
        if isinstance(col, str) or key in aliases:
            continue
        name = _unique_name(str(col), used)
        aliases[key] = name
        used.add(name)
    return aliases


def _orig_columns(tab: tabularizer.Tabularizer) -> list[Hashable] | None:
    """Original input column labels of ``tab``, or ``None`` if unfitted."""
    if not hasattr(tab, "encoders_"):
        return None
    if hasattr(tab, "feature_names_in_"):
        return list(tab.feature_names_in_)
    # Legacy pickles saved before _input_dtypes was stored fall back below.
    input_dtypes = getattr(tab, "_input_dtypes", None)
    if input_dtypes is not None:
        return [col for col, _ in input_dtypes]
    if hasattr(tab, "n_features_in_"):
        return list(range(tab.n_features_in_))
    return None


def _remaining_columns(
    tab: tabularizer.Tabularizer,
    embedded_cols: Iterable[Hashable],
    *,
    orig_cols: Sequence[Hashable] | None = None,
) -> list[Hashable]:
    """Input columns of ``tab`` not replaced by ``embedded_cols``."""
    orig = _orig_columns(tab)
    if orig is None:
        orig = list(orig_cols) if orig_cols is not None else None
    if orig is None:
        return []
    embedded_keys = {_schema.column_key(col) for col in embedded_cols}
    if hasattr(tab, "encoders_") and hasattr(tab, "_positions"):
        replaced: set[int] = set()
        pos_by_key = {
            _schema.column_key(col): pos
            for col, pos in zip(tab.encoders_, tab._positions, strict=True)  # noqa: SLF001 - fitted positions.
        }
        for key in embedded_keys:
            pos = pos_by_key.get(key)
            if isinstance(pos, tuple):
                replaced.update(p for p in pos if p is not None)
            elif isinstance(pos, int):
                replaced.add(pos)
        return [col for idx, col in enumerate(orig) if idx not in replaced]
    groups = getattr(tab, "_groups", {})
    group_by_key = {_schema.column_key(col): g for col, g in groups.items()}
    excluded_keys: set[tuple[bool, Hashable]] = set()
    for key in embedded_keys:
        if key in group_by_key:
            excluded_keys.update(
                _schema.column_key(member) for member in group_by_key[key]
            )
        else:
            excluded_keys.add(key)
    return [col for col in orig if _schema.column_key(col) not in excluded_keys]


def _packed_label(
    column: Hashable,
    remaining: Sequence[Hashable],
    *,
    prefer_str: bool = False,
) -> Hashable:
    """Column label for a packed embedding matching ``remaining`` types."""
    if isinstance(column, str):
        return column
    used_keys = {_schema.column_key(name) for name in remaining}
    used_strs = {name for name in remaining if isinstance(name, str)}
    if prefer_str:
        return _unique_name(
            _schema.source_label(column, grouped=isinstance(column, tuple)),
            used_strs,
        )
    if not isinstance(column, tuple):
        return column
    if (remaining and all(type(name) is int for name in remaining)) or (
        not remaining and all(type(member) is int for member in column)
    ):
        candidate = 0
        while _schema.column_key(candidate) in used_keys:
            candidate += 1
        return candidate
    if remaining and all(isinstance(name, tuple) for name in remaining):
        return column
    return _unique_name(_schema.source_label(column, grouped=True), used_strs)


def _packed(
    embedded: Mapping[Hashable, Sequence[str]],
    X: Any,
    *,
    known_labels: Mapping[Hashable, Hashable] | None = None,
) -> tuple[Any, dict[Hashable, tuple[str, ...]], dict[Hashable, Hashable]]:  # noqa: GS030 - scikit-learn's X.
    """A table with each embedding's columns as one column of vectors.

    The columns of each column of items that the table has of its
    embedding are replaced, where the first of them was, by that column of
    items: the vector of their values in each row, or ``None`` for a row
    where every column is ``NaN``, which the encoders read as a missing item.

    Args:
        embedded: Columns of items -> the columns of their embeddings.
        X: The table.
        known_labels: Optional precomputed column labels from fit time.

    Returns:
        A tuple (table, present, packed_labels): the table, ``X`` itself when
        no column is replaced; the columns of each column of items that it has
        of its embedding, in order, for each that has any; and the column
        label inserted for each packed column.
    """
    frame = X
    present: dict[Hashable, tuple[str, ...]] = {}
    packed_labels: dict[Hashable, Hashable] = {}
    all_embedded: set[str] = set()
    for names in embedded.values():
        all_embedded.update(names)
    present_keys = [
        column
        for column, names in embedded.items()
        if any(name in frame.columns for name in names)
    ]
    if not present_keys:
        return frame, present, packed_labels
    remaining_cols = [col for col in frame.columns if col not in all_embedded]
    prefer_str = any(isinstance(col, str) for col in remaining_cols) or any(
        isinstance(col, str) for col in present_keys
    )
    final_labels: list[Hashable] = list(remaining_cols)
    if not prefer_str:
        final_labels.extend(
            col for col in present_keys if not isinstance(col, tuple)
        )
    for column, names in embedded.items():
        kept = tuple(name for name in names if name in frame.columns)
        if not kept:
            continue
        present[column] = kept
        values = frame[list(kept)].to_numpy(dtype=np.float64)
        col_list = list(frame.columns)
        position = min(col_list.index(name) for name in kept)
        frame = frame.drop(columns=list(kept))
        if known_labels and column in known_labels:
            col_label = known_labels[column]
        else:
            col_label = _packed_label(
                column, final_labels, prefer_str=prefer_str
            )
        if prefer_str or isinstance(column, tuple):
            final_labels.append(col_label)
        packed_labels[column] = col_label
        frame.insert(
            position,
            col_label,
            pd.Series(
                [
                    None if missing else row
                    for row, missing in zip(
                        values, np.isnan(values).all(axis=1), strict=True
                    )
                ],
                index=X.index,
                dtype=object,
            ),
        )
    return frame, present, packed_labels


def reading(
    tab: tabularizer.Tabularizer,
    embedded: Mapping[Hashable, Sequence[str]],
    *,
    fitted: tabularizer.Tabularizer | None = None,
    input_columns: Sequence[Hashable] | None = None,
) -> Reading:
    """An unfitted clone of a Tabularizer that reads the columns it is given.

    The first step of a model cut at a stage, which a removal method of
    :mod:`lazy.interp` refits on tables with some columns left out.

    Args:
        tab: The Tabularizer to copy parameters from.
        embedded: Columns of items -> the columns of their embeddings,
            ``<column>__<name>``, in order; empty for none.
        fitted: Optional fitted Tabularizer carrying resolved schema and
            original column labels when ``tab`` itself is unfitted.
        input_columns: Optional original input column labels when ``fitted``
            was only partially fitted via :func:`fit_embed`.

    Returns:
        The clone, with ``tab``'s parameters, cloned, and ``embedded``.
    """
    schema_tab = (
        tab
        if tab.__dict__.get("_resolved_columns") is not None or fitted is None
        else fitted
    )
    resolved = schema_tab.__dict__.get("_resolved_columns")
    params = sklearn_base.clone(tab).get_params(deep=False)
    if resolved is not None:
        carried = dict(resolved)
        declared_roles = schema_tab.__dict__.get("_declared_roles") or {}
        if declared_roles and isinstance(schema_tab.columns, Mapping):
            for col, spec in schema_tab.columns.items():
                if _schema.column_key(col) in declared_roles:
                    carried[col] = spec
        inferred_cats = schema_tab.__dict__.get("_inferred_categoricals") or {}
        for key, col in inferred_cats.items():
            if key not in declared_roles:
                carried[col] = "categorical"
        params["columns"] = carried or None
        if (
            isinstance(params["remainder"], str)
            and params["remainder"] == "infer"
        ):
            params["remainder"] = "passthrough"
    params["embedded"] = {
        column: tuple(names) for column, names in embedded.items()
    }
    orig_cols = _orig_columns(schema_tab)
    if orig_cols is None and input_columns is not None:
        orig_cols = list(input_columns)
    orig_keys = (
        {_schema.column_key(c) for c in orig_cols}
        if orig_cols is not None
        else set()
    )
    aliases = (
        _stage_aliases(
            _remaining_columns(schema_tab, embedded, orig_cols=orig_cols),
            itertools.chain.from_iterable(embedded.values()),
        )
        if embedded
        else {}
    )
    tab_groups = getattr(schema_tab, "_groups", {})
    # Pass None when tab_groups is empty so _is_declared_group infers tuple
    # keys from the frame when schema_tab has not been fitted yet.
    groups_out: tuple[tuple[Hashable, ...], ...] | None = (
        tuple(tab_groups) if tab_groups else None
    )
    if aliases and isinstance(params.get("columns"), Mapping):
        remapped_cols: dict[Hashable, Any] = {}
        remapped_groups: list[tuple[Hashable, ...]] = []
        for col, spec in params["columns"].items():
            is_group = isinstance(col, tuple) and (
                col in tab_groups
                or (
                    orig_cols is not None
                    and _schema.column_key(col) not in orig_keys
                )
            )
            if col in embedded:
                remapped_cols[col] = spec
                if is_group:
                    remapped_groups.append(col)
            elif is_group:
                new_col = tuple(_alias_of(aliases, m) for m in col)
                remapped_cols[new_col] = spec
                remapped_groups.append(new_col)
            else:
                remapped_cols[_alias_of(aliases, col)] = spec
        params["columns"] = remapped_cols
        if remapped_groups:
            groups_out = tuple(remapped_groups)
    if groups_out is not None:
        params["groups"] = groups_out
    return Reading(**params)


def fitted_reading(
    tab: tabularizer.Tabularizer, columns: Sequence[Hashable]
) -> Reading:
    """A fitted copy that reads some columns of items as embeddings.

    The copy takes tables as :func:`embed` gives them for ``columns``, and
    gives the Tabularizer's own output for them.

    Args:
        tab: A fitted Tabularizer.
        columns: Columns of items of it.

    Returns:
        The copy, which shares the fitted state.

    Raises:
        sklearn.exceptions.NotFittedError: If ``tab`` is not fitted.
    """
    validation.check_is_fitted(tab, "encoders_")
    params = tab.get_params(deep=False)
    embedded = {
        column: tuple(tab.embedding_names_[column]) for column in columns
    }
    pos_by_col = dict(zip(tab.encoders_, tab._positions, strict=True))  # noqa: SLF001 - fitted positions.
    tab_groups = dict(getattr(tab, "_groups", {}))
    copied = Reading(
        **(params | {"embedded": embedded, "groups": tuple(tab_groups)})
    )
    copied.__dict__.update(
        {name: value for name, value in vars(tab).items() if name not in params}
    )
    copied._groups = tab_groups  # noqa: SLF001 - copy fitted group record.
    copied.encoders_ = {
        **tab.encoders_,
        **{
            column: _embedding(column, names, grouped=column in tab_groups).fit(
                []
            )
            for column, names in embedded.items()
        },
    }
    copied.augmentations_ = {
        **tab.augmentations_,
        **{column: [] for column in columns},
    }
    # The embedding read holds the block of statistics.
    copied.statistics_ = {
        column: encoder
        for column, encoder in tab.statistics_.items()
        if column not in embedded
    }
    has_grouped = any(column in tab_groups for column in columns)
    orig_cols = _orig_columns(tab) or []
    aliases = (
        _stage_aliases(
            _remaining_columns(tab, columns),
            itertools.chain.from_iterable(embedded.values()),
        )
        if columns
        else {}
    )
    has_names = hasattr(tab, "feature_names_in_")
    if aliases and not has_names:
        tab_table_positions = tab._table_positions  # noqa: SLF001 - fitted positions.
        if tab_table_positions is not None:
            orig_rest = [orig_cols[p] for p in tab_table_positions]
        else:
            item_pos = set(item_positions(tab))
            orig_rest = [
                col for idx, col in enumerate(orig_cols) if idx not in item_pos
            ]
        copied._orig_rest_names = tuple(orig_rest)  # noqa: SLF001 - fitted Reading attribute.
    else:
        copied._orig_rest_names = None  # noqa: SLF001 - fitted Reading attribute.
    if has_grouped or aliases:
        prefer_str = has_names or bool(aliases)
        slots: list[tuple[str, Any]] = [
            ("orig", idx) for idx in range(tab.n_features_in_)
        ]
        labels: list[Hashable] = [_alias_of(aliases, col) for col in orig_cols]
        packed_labels: dict[Hashable, Hashable] = {}
        for col in columns:
            if col in tab_groups:
                members = pos_by_col[col]
                if not isinstance(members, tuple):
                    continue
                member_set = set(members)
                idxs = [
                    idx
                    for idx, (kind, val) in enumerate(slots)
                    if kind == "orig" and val in member_set
                ]
                drop_set = set(idxs)
                slots = [
                    s for idx, s in enumerate(slots) if idx not in drop_set
                ]
                labels = [
                    lb for idx, lb in enumerate(labels) if idx not in drop_set
                ]
                packed_label = _packed_label(col, labels, prefer_str=prefer_str)
                insert_at = min(*idxs, len(slots))
                slots.insert(insert_at, ("group", col))
                labels.insert(insert_at, packed_label)
                packed_labels[col] = packed_label
            elif prefer_str and not isinstance(col, str):
                orig_idx = pos_by_col.get(col)
                if not isinstance(orig_idx, int):
                    continue
                slot_idx = next(
                    idx
                    for idx, (kind, val) in enumerate(slots)
                    if kind == "orig" and val == orig_idx
                )
                other_labels = [
                    lb for idx, lb in enumerate(labels) if idx != slot_idx
                ]
                packed_label = _packed_label(col, other_labels, prefer_str=True)
                labels[slot_idx] = packed_label
                packed_labels[col] = packed_label
        orig_to_new = {
            val: idx for idx, (kind, val) in enumerate(slots) if kind == "orig"
        }
        group_to_new = {
            val: idx for idx, (kind, val) in enumerate(slots) if kind == "group"
        }
        copied.n_features_in_ = len(slots)
        if has_names or all(isinstance(lb, str) for lb in labels):
            copied.feature_names_in_ = np.asarray(labels, dtype=object)
        copied._positions = [  # noqa: SLF001 - remapped for packed groups.
            group_to_new[col]
            if col in group_to_new
            else (
                tuple(None if p is None else orig_to_new[p] for p in pos)
                if isinstance(pos, tuple)
                else orig_to_new[pos]
            )
            for col, pos in zip(tab.encoders_, tab._positions, strict=True)  # noqa: SLF001 - fitted positions.
        ]
        table_positions = tab._table_positions  # noqa: SLF001 - fitted positions.
        if table_positions is not None:
            copied._table_positions = [  # noqa: SLF001 - remapped positions.
                orig_to_new[p] for p in table_positions
            ]
        copied._packed_labels = packed_labels  # noqa: SLF001 - fitted Reading attribute.
    return copied


def item_positions(tab: tabularizer.Tabularizer) -> list[int]:
    """The input position of each column of items of a fitted Tabularizer.

    Args:
        tab: A fitted Tabularizer.

    Returns:
        Each column of items' position in the table it was fitted on, in
        the order of ``encoders_``.
    """
    return tabularizer._flat_positions(tab._positions)  # noqa: SLF001 - the Tabularizer's own record.


def new_encoders(
    tab: tabularizer.Tabularizer,
) -> dict[Hashable, _base.BaseEncoder]:
    """A new, unfitted encoder of each column of items, by its name.

    Args:
        tab: A Tabularizer, fitted or not.

    Returns:
        The encoders, in the order of ``columns``.

    Raises:
        TypeError: As the Tabularizer's fit raises it.
        UnknownNameError: As the Tabularizer's fit raises it.
        ValueError: As the Tabularizer's fit raises it.
    """
    return {
        column: encoder
        for column, (_, encoder) in new_steps(tab, tab._item_columns()).items()  # noqa: SLF001 - resolved item columns.
    }


def new_steps(
    tab: tabularizer.Tabularizer, columns: Iterable[Hashable]
) -> dict[Hashable, tuple[list[Any], _base.BaseEncoder]]:
    """New, unfitted augmentations and encoder of some columns of items.

    Args:
        tab: A Tabularizer, fitted or not.
        columns: Names of its ``columns``; others are skipped.

    Returns:
        ``{column: (augmentations, encoder)}``, in the order of
        ``columns`` of the Tabularizer.

    Raises:
        TypeError: As the Tabularizer's fit raises it.
        UnknownNameError: As the Tabularizer's fit raises it.
        ValueError: As the Tabularizer's fit raises it.
    """
    wanted = set(columns)
    return {
        column: tabularizer._steps_of(column, spec, None, 0)  # noqa: SLF001 - the Tabularizer's reading of a spec.
        for column, spec in tab._item_columns().items()  # noqa: SLF001 - resolved item columns.
        if column in wanted
    }


def embed(
    tab: tabularizer.Tabularizer, columns: Sequence[Hashable], X: Any
) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X.
    """A table with some columns of items replaced by their embeddings.

    The table of the stage ``<step>[<column>]`` of :mod:`lazy.interp`.

    Args:
        tab: A fitted Tabularizer, or one that :func:`fit_embed` fitted.
        columns: Columns of items, which its encoders fitted.
        X: A table with the columns of the one given to ``fit``.

    Returns:
        ``X`` as a DataFrame, with each column's embedding, its columns
        named as ``embedding_names_`` names them, where its items were.

    Raises:
        sklearn.exceptions.NotFittedError: If ``tab`` is not fitted.
    """
    validation.check_is_fitted(tab, "encoders_")
    frame = tabularizer._frame(X)  # noqa: SLF001 - as in Reading._fit_table.
    blocks = [
        tab._encoding(  # noqa: SLF001 - the fitted encoders.
            column,
            tabularizer._extract_items(  # noqa: SLF001 - shared extraction.
                frame,
                tabularizer._positions_of(frame, column),  # noqa: SLF001 - shared lookup.
                column,
                tab.encoders_[column],
            ),
        )
        for column in columns
    ]
    return _spread(tab, frame, columns, blocks)


def fit_embed(
    tab: tabularizer.Tabularizer,
    columns: Sequence[Hashable],
    X: Any,
    y: Any,
) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X, y.
    """Fits some columns' augmentations and encoders, then embeds them.

    Each item is encoded once. ``tab`` is then fitted for :func:`embed` of
    ``columns`` alone: it has ``encoders_``, ``augmentations_``,
    ``statistics_``, ``embedding_names_``, ``n_features_in_``,
    ``_input_dtypes`` and ``_positions`` for those columns.

    Args:
        tab: A Tabularizer, which is fitted in place.
        columns: Columns of items of its ``columns``.
        X: The table, as the Tabularizer's fit takes it.
        y: Its targets, as the Tabularizer's fit takes them, or ``None``.

    Returns:
        The table as :func:`embed` gives it.

    Raises:
        TypeError: As the Tabularizer's fit raises it.
        UnknownNameError: As the Tabularizer's fit raises it.
        ValueError: As the Tabularizer's fit raises it.
    """
    resolved = tab.__dict__.get("_resolved_columns")
    tab._reset()  # noqa: SLF001 - fitted here, as fit would.
    frame = tabularizer._frame(X)  # noqa: SLF001 - as in Reading._fit_table.
    if resolved is None:
        tab._resolve_schema(frame)  # noqa: SLF001 - resolve inferred columns on fresh clones.
    else:
        tab._resolved_columns = dict(resolved)  # noqa: SLF001 - preserve resolved columns.
    item_columns = tab._item_columns()  # noqa: SLF001 - resolved item columns.
    order = list(item_columns)
    given = [
        (order.index(column), column, item_columns[column])
        for column in columns
    ]
    positions = [
        tabularizer._positions_of(frame, column)  # noqa: SLF001 - shared lookup.
        for column in columns
    ]
    fitted, blocks = tab._fit_items(frame, given, positions, y)  # noqa: SLF001 - as above.
    tab.__dict__.update(fitted)
    tab._input_dtypes = tuple(  # noqa: SLF001 - fitted input layout.
        zip(frame.columns, frame.dtypes, strict=True)
    )
    tab._positions = list(positions)  # noqa: SLF001 - fitted positions of embedded columns.
    tab.n_features_in_ = frame.shape[1]
    return _spread(tab, frame, columns, blocks)


def _spread(
    tab: tabularizer.Tabularizer,
    frame: pd.DataFrame,
    columns: Sequence[Hashable],
    blocks: Sequence[_typing.FloatArray],
) -> pd.DataFrame:
    """A table with each column's embeddings where its items were.

    Args:
        tab: The Tabularizer whose ``embedding_names_`` name them.
        frame: The table.
        columns: Columns of items of it.
        blocks: Their embeddings, in order, of shape (n_rows, width).

    Returns:
        The table, as :func:`embed` gives it.
    """
    groups = getattr(tab, "_groups", {})
    for column, block in zip(columns, blocks, strict=True):
        members = groups.get(column)
        if members is not None:
            first_pos = min(_position(frame, member) for member in members)
            first_col = frame.columns[first_pos]
            dropped = frame.drop(
                columns=[member for member in members if member != first_col]
            )
            frame = _inputs.spread(
                dropped,
                _position(dropped, first_col),
                tab.embedding_names_[column],
                block,
            )
        else:
            frame = _inputs.spread(
                frame,
                _position(frame, column),
                tab.embedding_names_[column],
                block,
            )
    embedded_set: set[str] = set()
    for column in columns:
        embedded_set.update(tab.embedding_names_[column])
    remaining_cols = [col for col in frame.columns if col not in embedded_set]
    aliases = _stage_aliases(remaining_cols, embedded_set)
    if aliases:
        frame = frame.set_axis(
            [_alias_of(aliases, col) for col in frame.columns], axis=1
        )
    return frame


def _position(frame: pd.DataFrame, column: Hashable) -> int:
    """The position of a column of a table, as the Tabularizer finds it."""
    return tabularizer._position(frame, column)  # noqa: SLF001 - as above.
