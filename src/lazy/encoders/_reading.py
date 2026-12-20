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

from collections.abc import Hashable, Iterable, Mapping, Sequence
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
        group_keys: tuple[Hashable, ...] | None = None,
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
        )
        self.embedded = embedded
        self.group_keys = group_keys

    def _is_group_key(self, frame: pd.DataFrame, column: Hashable) -> bool:
        """Whether ``column`` is a grouped multi-channel tuple key."""
        if self.group_keys is not None:
            return column in self.group_keys
        return _schema.is_column_group(frame, column)

    @property
    def _idle(self) -> bool:
        """Whether the fit had no column to read, and reads none."""
        return (
            not self.encoders_
            and not getattr(self, "_table_positions", None)
            and _drops(self.remainder_)
        )

    def _fit_table(self, X: Any, y: Any) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X, y.
        """Fits on the columns it is given; noise if there is none.

        Args:
            X: The table, as :func:`embed` gives it.
            y: The targets, as the Tabularizer's ``_fit_table`` takes them.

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
            if isinstance(col, tuple) and self._is_group_key(frame, col):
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
            self.remainder_ = "drop"
            self.n_features_in_ = frame.shape[1]
            self._input_dtypes = tuple(
                zip(frame.columns, frame.dtypes, strict=True)
            )
            self._rest_columns = ()
            self._rest_names = []
            table = frame.iloc[:, :0]
        else:
            table = super()._fit_table(X, y)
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
        self, X: Any, y: Any, later: Sequence[Any], model: Any
    ) -> pd.DataFrame:
        """Trains as the Tabularizer does, unless it reads no column.

        Args:
            X: The context, as the Tabularizer's ``_fit_through`` takes it.
            y: Its finite targets, shape (n_rows,).
            later: The fitted steps between this one and the model.
            model: The pipeline's model.

        Returns:
            The trained step's table of ``X``.
        """
        if self._idle:
            return self.transform(X)
        return super()._fit_through(X, y, later, model)

    def _noise_if_empty(self, table: pd.DataFrame) -> pd.DataFrame:
        """A table, or a column of noise with its index if it has none."""
        if table.shape[1]:
            return table
        return _inputs.noise(self._noise_rng, table.index)

    def _reset(self) -> None:
        """Removes what a fit set, the generator of noise too."""
        super()._reset()
        self.__dict__.pop("_noise_rng", None)
        self.__dict__.pop("_packed_labels", None)

    def _column_positions(
        self, frame: pd.DataFrame, column: Hashable
    ) -> int | tuple[int | None, ...]:
        """Allows partially present grouped columns in removal coalitions."""
        packed_labels = getattr(self, "_packed_labels", {})
        if column in packed_labels and packed_labels[column] in frame.columns:
            return tabularizer._position(  # noqa: SLF001 - shared lookup.
                frame, packed_labels[column]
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
                    grouped=self._is_group_key(packed_frame, column),
                )
                if column in present
                else spec,
            )
            for index, (column, spec) in enumerate(item_columns.items())
            if column in present
            or _has_single_column(packed_frame, column)
            or (
                isinstance(column, tuple)
                and self._is_group_key(packed_frame, column)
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
        use_str = (
            hasattr(self, "feature_names_in_")
            if hasattr(self, "encoders_")
            else None
        )
        return _packed(self.embedded, X, use_str_labels=use_str)[0]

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


def _packed_column_name(
    column: Hashable, remaining: pd.Index, *, use_str: bool
) -> Hashable:
    """Column label for a packed embedding avoiding str/tuple mixes."""
    if not isinstance(column, tuple) or not use_str:
        return column
    base = f"\0lazy_packed:{_schema.source_label(column, grouped=True)}"
    candidate = base
    suffix = 0
    while candidate in remaining:
        suffix += 1
        candidate = f"{base}:{suffix}"
    return candidate


def _packed(
    embedded: Mapping[Hashable, Sequence[str]],
    X: Any,
    *,
    use_str_labels: bool | None = None,
) -> tuple[Any, dict[Hashable, tuple[str, ...]], dict[Hashable, Hashable]]:  # noqa: GS030 - scikit-learn's X.
    """A table with each embedding's columns as one column of vectors.

    The columns of each column of items that the table has of its
    embedding are replaced, where the first of them was, by that column of
    items: the vector of their values in each row, or ``None`` for a row
    that lacks one, which the encoders read as a missing item.

    Args:
        embedded: Columns of items -> the columns of their embeddings.
        X: The table.
        use_str_labels: Optional override deciding whether packed tuple
            columns take string placeholder labels. When ``None``, determined
            once from the final column set after packing.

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
    if use_str_labels is not None:
        use_str = use_str_labels
    else:
        surviving = [col for col in frame.columns if col not in all_embedded]
        final_non_tuple = surviving + [
            col for col in present_keys if not isinstance(col, tuple)
        ]
        if final_non_tuple:
            use_str = all(isinstance(col, str) for col in final_non_tuple)
        else:
            use_str = False
            for col in present_keys:
                if isinstance(col, tuple) and any(
                    isinstance(member, str) for member in col
                ):
                    use_str = True
                    break
    for column, names in embedded.items():
        kept = tuple(name for name in names if name in frame.columns)
        if not kept:
            continue
        present[column] = kept
        values = frame[list(kept)].to_numpy(dtype=np.float64)
        col_list = list(frame.columns)
        position = min(col_list.index(name) for name in kept)
        frame = frame.drop(columns=list(kept))
        col_label = _packed_column_name(column, frame.columns, use_str=use_str)
        packed_labels[column] = col_label
        frame.insert(
            position,
            col_label,
            pd.Series(
                [
                    None if missing else row
                    for row, missing in zip(
                        values, np.isnan(values).any(axis=1), strict=True
                    )
                ],
                index=X.index,
                dtype=object,
            ),
        )
    return frame, present, packed_labels


def reading(
    tab: tabularizer.Tabularizer, embedded: Mapping[Hashable, Sequence[str]]
) -> Reading:
    """An unfitted clone of a Tabularizer that reads the columns it is given.

    The first step of a model cut at a stage, which a removal method of
    :mod:`lazy.interp` refits on tables with some columns left out.

    Args:
        tab: The Tabularizer.
        embedded: Columns of items -> the columns of their embeddings,
            ``<column>__<name>``, in order; empty for none.

    Returns:
        The clone, with ``tab``'s parameters, cloned, and ``embedded``.
    """
    resolved = tab.__dict__.get("_resolved_columns")
    params = sklearn_base.clone(tab).get_params(deep=False)
    if resolved is not None:
        carried = dict(resolved)
        declared_roles = tab.__dict__.get("_declared_roles") or {}
        if declared_roles and isinstance(tab.columns, Mapping):
            for col, spec in tab.columns.items():
                if _schema.column_key(col) in declared_roles:
                    carried[col] = spec
        inferred_cats = tab.__dict__.get("_inferred_categoricals") or {}
        for key, col in inferred_cats.items():
            if key not in declared_roles:
                carried[col] = "categorical"
        params["columns"] = carried
        if (
            isinstance(params["remainder"], str)
            and params["remainder"] == "infer"
        ):
            params["remainder"] = "passthrough"
    params["embedded"] = {
        column: tuple(names) for column, names in embedded.items()
    }
    if hasattr(tab, "_positions") and hasattr(tab, "encoders_"):
        params["group_keys"] = tuple(
            col
            for col, pos in zip(tab.encoders_, tab._positions, strict=True)  # noqa: SLF001 - fitted positions.
            if isinstance(pos, tuple)
        )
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
    group_keys = tuple(
        col for col, pos in pos_by_col.items() if isinstance(pos, tuple)
    )
    copied = Reading(
        **(params | {"embedded": embedded, "group_keys": group_keys})
    )
    copied.__dict__.update(
        {name: value for name, value in vars(tab).items() if name not in params}
    )
    copied.encoders_ = {
        **tab.encoders_,
        **{
            column: _embedding(
                column, names, grouped=isinstance(pos_by_col[column], tuple)
            ).fit([])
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
    grouped = [
        column for column in columns if isinstance(pos_by_col[column], tuple)
    ]
    if grouped:
        use_str = hasattr(tab, "feature_names_in_")
        slots: list[tuple[str, Any]] = [
            ("orig", idx) for idx in range(tab.n_features_in_)
        ]
        labels: list[Hashable] = (
            list(tab.feature_names_in_)
            if use_str
            else list(range(tab.n_features_in_))
        )
        packed_labels: dict[Hashable, Hashable] = {}
        for col in grouped:
            members = pos_by_col[col]
            assert isinstance(members, tuple)
            member_set = set(members)
            idxs = [
                idx
                for idx, (kind, val) in enumerate(slots)
                if kind == "orig" and val in member_set
            ]
            first_idx = min(idxs)
            drop_set = set(idxs)
            slots = [
                slot for idx, slot in enumerate(slots) if idx not in drop_set
            ]
            labels = [
                lbl for idx, lbl in enumerate(labels) if idx not in drop_set
            ]
            packed_label = _packed_column_name(
                col, pd.Index(labels), use_str=use_str
            )
            insert_at = min(first_idx, len(slots))
            slots.insert(insert_at, ("group", col))
            labels.insert(insert_at, packed_label)
            packed_labels[col] = packed_label
        orig_to_new = {
            val: idx for idx, (kind, val) in enumerate(slots) if kind == "orig"
        }
        group_to_new = {
            val: idx for idx, (kind, val) in enumerate(slots) if kind == "group"
        }
        copied.n_features_in_ = len(slots)
        if use_str:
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
        table_positions = getattr(tab, "_table_positions", None)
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
                tab.encoders_[column].modality,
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
    ``statistics_`` and ``embedding_names_`` of those columns, and nothing
    else.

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
    for column, block in zip(columns, blocks, strict=True):
        if _schema.is_column_group(frame, column):
            assert isinstance(column, tuple)
            first_pos = min(_position(frame, member) for member in column)
            drop_cols = list(column)
            names_out = tab.embedding_names_[column]
            block_df = pd.DataFrame(block, index=frame.index, columns=names_out)
            kept_frame = frame.drop(columns=drop_cols)
            insert_at = min(first_pos, kept_frame.shape[1])
            frame = pd.concat(
                [
                    kept_frame.iloc[:, :insert_at],
                    block_df,
                    kept_frame.iloc[:, insert_at:],
                ],
                axis=1,
            )
        else:
            frame = _inputs.spread(
                frame,
                _position(frame, column),
                tab.embedding_names_[column],
                block,
            )
    return frame


def _position(frame: pd.DataFrame, column: Hashable) -> int:
    """The position of a column of a table, as the Tabularizer finds it."""
    return tabularizer._position(frame, column)  # noqa: SLF001 - as above.
