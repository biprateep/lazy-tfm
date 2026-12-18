# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Fitted schema summary of what a :class:`~lazy.encoders.Tabularizer` sees.

:class:`Schema` and :class:`ColumnSchema` record each input column's resolved
role (``"numeric"``, ``"boolean"``, ``"categorical"``,
``"ordered_categorical"``, or an item modality), whether it was declared in
``columns=``, whether ``remainder="drop"`` dropped it, which encoder ran on
it, and which output columns trace back to it.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping, Sequence
import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from sklearn import base as sklearn_base

from lazy.encoders import _base
from lazy.encoders import registry

__all__ = [
    "SCALAR_ROLES",
    "ColumnSchema",
    "Schema",
    "build_fitted",
    "encoder_name",
    "scalar_role",
]

SCALAR_ROLES = frozenset(
    {
        "numeric",
        "boolean",
        "categorical",
        "ordered_categorical",
    }
)


def column_key(name: Hashable) -> tuple[bool, Hashable]:
    """Hashable lookup key distinguishing bool and ``np.bool_`` from ints."""
    return (isinstance(name, (bool, np.bool_)), name)


@dataclasses.dataclass(frozen=True)
class ColumnSchema:
    """Resolved role, origin, encoder, and outputs of one input column.

    Attributes:
        name: The input column label, or integer position for an unnamed
            array.
        role: Resolved role: ``"numeric"``, ``"boolean"``,
            ``"categorical"``, ``"ordered_categorical"``, an item modality
            such as ``"image"``, ``"spectrum"``, ``"text"``, or
            ``"time"`` (custom encoders may record any non-empty modality
            string), or ``None`` for table or dropped columns restored from a
            pickle saved before input dtypes were stored.
        declared: Whether the column was explicitly declared in ``columns=``
            (``True`` for item columns, ``False`` for inferred table columns
            and columns dropped by ``remainder="drop"``).
        dropped: Whether ``remainder="drop"`` dropped the column before
            outputting or reducing.
        encoder: Canonical registered encoder name or class name for item
            columns; ``None`` otherwise.
        output_columns: Every output column name produced by ``Tabularizer``
            that reads this input column, in output order.
    """

    name: Hashable
    role: str | None
    declared: bool
    dropped: bool = False
    encoder: str | None = None
    output_columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validates fields and freezes ``output_columns`` as a tuple."""
        if self.role is not None and (
            not isinstance(self.role, str) or not self.role
        ):
            raise ValueError(
                "column role must be a non-empty string or None; got"
                f" {self.role!r}"
            )
        object.__setattr__(self, "declared", bool(self.declared))
        object.__setattr__(self, "dropped", bool(self.dropped))
        object.__setattr__(self, "output_columns", tuple(self.output_columns))


@dataclasses.dataclass(frozen=True)
class Schema:
    """Read-only summary of all input columns seen by a fitted Tabularizer.

    Attributes:
        columns: One :class:`ColumnSchema` per input column, in input order.
    """

    columns: tuple[ColumnSchema, ...]
    _index: dict[tuple[bool, Hashable], ColumnSchema] = dataclasses.field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        """Freezes ``columns`` as a tuple and indexes columns by key."""
        frozen = tuple(self.columns)
        object.__setattr__(self, "columns", frozen)
        index = {column_key(column.name): column for column in frozen}
        object.__setattr__(self, "_index", index)

    def __getitem__(self, name: Hashable) -> ColumnSchema:
        """Returns the :class:`ColumnSchema` for one input column.

        Args:
            name: Input column label or integer position.

        Returns:
            The matching :class:`ColumnSchema`.

        Raises:
            KeyError: If ``name`` is not a column in this schema.
        """
        try:
            return self._index[column_key(name)]
        except (KeyError, TypeError):
            raise KeyError(name) from None

    def __contains__(self, name: object) -> bool:
        """Whether ``name`` is a column in this schema."""
        if not isinstance(name, Hashable):
            return False
        try:
            return column_key(name) in self._index
        except TypeError:
            return False

    def __len__(self) -> int:
        """Number of input columns recorded."""
        return len(self.columns)

    def __iter__(self) -> Iterator[ColumnSchema]:
        """Iterates over column records in input order."""
        return iter(self.columns)

    @property
    def names(self) -> tuple[Hashable, ...]:
        """Input column labels in input order."""
        return tuple(column.name for column in self.columns)

    @property
    def item_columns(self) -> tuple[Hashable, ...]:
        """Names of columns resolved with an item encoder."""
        return tuple(
            column.name
            for column in self.columns
            if column.encoder is not None and not column.dropped
        )

    @property
    def table_columns(self) -> tuple[Hashable, ...]:
        """Names of non-dropped columns passed or reduced as tabular data."""
        return tuple(
            column.name
            for column in self.columns
            if column.encoder is None and not column.dropped
        )

    @property
    def dropped_columns(self) -> tuple[Hashable, ...]:
        """Names of columns dropped by ``remainder='drop'``."""
        return tuple(column.name for column in self.columns if column.dropped)

    def output_columns_for(self, name: Hashable) -> tuple[str, ...]:
        """Returns the output column names traced to input column ``name``.

        Args:
            name: Input column label or integer position.

        Returns:
            Tuple of output column names reading ``name``, in output order.

        Raises:
            KeyError: If ``name`` is not a column in this schema.
        """
        return self[name].output_columns


def encoder_name(encoder: _base.BaseEncoder) -> str:
    """Returns the canonical registered name for ``encoder``, or class name.

    Args:
        encoder: Fitted item encoder instance.

    Returns:
        Registered name in :data:`~lazy.encoders.registry.ENCODERS`, or
        ``type(encoder).__name__`` for an unregistered custom encoder.
    """
    encoder_type = type(encoder)
    for name, registered in registry.ENCODERS.items():
        if encoder_type is registered:
            return name
    return encoder_type.__name__


def scalar_role(dtype: Any) -> str:
    """Maps a pandas column dtype to its concrete tabular role.

    Booleans resolve to ``"boolean"`` and numeric dtypes to ``"numeric"``
    (matching the tabular path that passes them as numbers). Ordered
    pandas categoricals resolve to ``"ordered_categorical"``; all remaining
    dtypes -- unordered categoricals, strings, objects, and datetimes --
    resolve to ``"categorical"``, matching the categorical encoder path.

    Args:
        dtype: A pandas or numpy column dtype.

    Returns:
        One of :data:`SCALAR_ROLES`.
    """
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_numeric_dtype(dtype):
        return "numeric"
    if isinstance(dtype, pd.CategoricalDtype) and dtype.ordered:
        return "ordered_categorical"
    return "categorical"


def _one_to_one_lookup(
    remainder: Any,
    rest_columns: Sequence[Hashable],
    rest_names: Sequence[Any],
) -> dict[tuple[bool, Hashable], Hashable] | None:
    """Maps output table labels back to input table columns when 1-to-1."""
    if isinstance(remainder, str) and remainder == "passthrough":
        return {column_key(column): column for column in rest_columns}
    is_one_to_one = isinstance(
        remainder, sklearn_base.OneToOneFeatureMixin
    ) and len(rest_names) == len(rest_columns)
    if not is_one_to_one:
        return None
    return {
        column_key(out_name): column
        for out_name, column in zip(rest_names, rest_columns, strict=True)
    }


def _trace_outputs(
    column_names: Sequence[Hashable],
    item_columns: Sequence[Hashable],
    rest_columns: Sequence[Hashable],
    remainder: Any,
    rest_names: Sequence[Any],
    output_names: Sequence[str],
    sources: Sequence[tuple[str | None, Any]],
) -> dict[tuple[bool, Hashable], tuple[str, ...]]:
    """Traces each output column back to the input column(s) it reads."""
    buckets: dict[tuple[bool, Hashable], list[str]] = {
        column_key(name): [] for name in column_names
    }
    item_keys = {column_key(col): col for col in item_columns}
    rest_keys = [column_key(col) for col in rest_columns]
    table_dropped = isinstance(remainder, str) and remainder == "drop"
    table_passes = any(of == "table" and col is not None for of, col in sources)
    one_to_one = _one_to_one_lookup(remainder, rest_columns, rest_names)

    for out_name, (of, col) in zip(output_names, sources, strict=True):
        if of == "items" and col is not None and column_key(col) in item_keys:
            buckets[column_key(col)].append(out_name)
        elif of == "table" and col is not None:
            if one_to_one is not None and column_key(col) in one_to_one:
                target = one_to_one[column_key(col)]
                buckets[column_key(target)].append(out_name)
            elif not table_dropped:
                for key in rest_keys:
                    buckets[key].append(out_name)
        elif of == "table" and col is None and not table_dropped:
            for key in rest_keys:
                buckets[key].append(out_name)
        elif of is None and col is None:
            for key in item_keys:
                buckets[key].append(out_name)
            if not table_passes and not table_dropped:
                for key in rest_keys:
                    buckets[key].append(out_name)
    return {key: tuple(names) for key, names in buckets.items()}


def build_fitted(
    input_dtypes: Sequence[tuple[Hashable, Any]],
    encoders: Mapping[Hashable, _base.BaseEncoder],
    remainder: Any,
    rest_columns: Sequence[Hashable],
    rest_names: Sequence[Any],
    output_names: Sequence[str],
    sources: Sequence[tuple[str | None, Any]],
) -> Schema:
    """Builds the read-only :class:`Schema` from a fitted Tabularizer's state.

    Args:
        input_dtypes: Sequence of ``(column_name, dtype)`` in input order,
            where ``dtype`` may be ``None`` for legacy pickles saved before
            input dtypes were recorded.
        encoders: Fitted item encoders keyed by input column name.
        remainder: Fitted ``remainder_`` setting or transformer.
        rest_columns: Non-item column names in input order.
        rest_names: Column labels emitted by ``remainder_`` before prefixing.
        output_names: Names returned by ``get_feature_names_out()``.
        sources: Pairs returned by ``sources_``.

    Returns:
        Frozen :class:`Schema` with per-column roles, declaration flags,
        drop markers, encoders, and output column mappings.
    """
    column_names = [name for name, _ in input_dtypes]
    encoders_by_key = {
        column_key(col): encoder for col, encoder in encoders.items()
    }
    table_dropped = isinstance(remainder, str) and remainder == "drop"
    outputs = _trace_outputs(
        column_names,
        list(encoders),
        rest_columns,
        remainder,
        rest_names,
        output_names,
        sources,
    )
    records = []
    for name, dtype in input_dtypes:
        key = column_key(name)
        if key in encoders_by_key:
            encoder = encoders_by_key[key]
            role: str | None = encoder.modality
            declared = True
            dropped = False
            enc_label: str | None = encoder_name(encoder)
        elif table_dropped:
            role = None if dtype is None else scalar_role(dtype)
            declared = False
            dropped = True
            enc_label = None
        else:
            role = None if dtype is None else scalar_role(dtype)
            declared = False
            dropped = False
            enc_label = None
        records.append(
            ColumnSchema(
                name=name,
                role=role,
                declared=declared,
                dropped=dropped,
                encoder=enc_label,
                output_columns=outputs[key],
            )
        )
    return Schema(columns=tuple(records))
