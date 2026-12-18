# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Fitted schema summary of what a :class:`~lazy.encoders.Tabularizer` sees.

:class:`Schema` and :class:`ColumnSchema` record each input column's resolved
role (``"numeric"``, ``"boolean"``, ``"categorical"``,
``"ordered_categorical"``, an item modality or ``"dropped"``), whether it came
from an explicit ``columns=`` entry or was inferred from the table, which
encoder ran on it, and which output columns trace back to it.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping, Sequence
import dataclasses
import types
from typing import Any

import pandas as pd
from sklearn import base as sklearn_base

from lazy.encoders import _base
from lazy.encoders import registry

__all__ = ["ColumnSchema", "Schema", "build_fitted", "encoder_name"]

_ROLES = frozenset(
    {
        "numeric",
        "boolean",
        "categorical",
        "ordered_categorical",
        "image",
        "spectrum",
        "text",
        "time",
        "embedding",
        "dropped",
    }
)
_ITEM_ROLES = frozenset({"image", "spectrum", "text", "time", "embedding"})
_SOURCES = frozenset({"explicit", "inferred"})


def _column_key(name: Hashable) -> tuple[bool, Hashable]:
    """Hashable lookup key distinguishing bool labels from ints 0 and 1."""
    return (type(name) is bool, name)


@dataclasses.dataclass(frozen=True)
class ColumnSchema:
    """Resolved role, encoder, group memberships, and outputs of one column.

    Attributes:
        name: The input column label, or integer position for an unnamed
            array.
        role: Resolved role, such as ``"numeric"``, ``"boolean"``,
            ``"categorical"``, ``"ordered_categorical"``, an item modality
            (``"image"``, ``"spectrum"``, ``"text"``, ``"time"``), or
            ``"dropped"``.
        source: ``"explicit"`` for declared item columns or dropped columns,
            or ``"inferred"`` for columns left to the table.
        encoder: Canonical registered encoder name or class name for item
            columns; ``None`` otherwise.
        groups: Names of any source groups containing this column.
        output_columns: Output column names produced by ``Tabularizer`` that
            read this input column, in output order.
    """

    name: Hashable
    role: str
    source: str
    encoder: str | None = None
    groups: tuple[str, ...] = ()
    output_columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Checks valid roles and sources and freezes tuple fields."""
        if self.role not in _ROLES:
            raise ValueError(f"unknown column role: {self.role!r}")
        if self.source not in _SOURCES:
            raise ValueError(f"unknown schema source: {self.source!r}")
        object.__setattr__(self, "groups", tuple(self.groups))
        object.__setattr__(self, "output_columns", tuple(self.output_columns))


@dataclasses.dataclass(frozen=True)
class Schema:
    """Read-only summary of all input columns seen by a fitted Tabularizer.

    Attributes:
        columns: One :class:`ColumnSchema` per input column, in input order.
        groups: Read-only mapping from source group names to member column
            names.
        warnings: Schema-level diagnostic warnings emitted during resolution.
    """

    columns: tuple[ColumnSchema, ...]
    groups: Mapping[str, tuple[Hashable, ...]] = dataclasses.field(
        default_factory=lambda: types.MappingProxyType({})
    )
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Freezes tuples and wraps ``groups`` in a read-only mapping."""
        object.__setattr__(self, "columns", tuple(self.columns))
        frozen_groups = {
            str(group): tuple(members) for group, members in self.groups.items()
        }
        object.__setattr__(
            self, "groups", types.MappingProxyType(frozen_groups)
        )
        object.__setattr__(self, "warnings", tuple(self.warnings))

    def __getstate__(self) -> tuple[Any, ...]:
        """Serializes the mapping proxy as plain pairs for pickle."""
        return (
            self.columns,
            tuple(self.groups.items()),
            self.warnings,
        )

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        """Restores a frozen, read-only :class:`Schema` after unpickling."""
        columns, group_items, schema_warnings = state
        object.__setattr__(self, "columns", tuple(columns))
        object.__setattr__(
            self,
            "groups",
            types.MappingProxyType(dict(group_items)),
        )
        object.__setattr__(self, "warnings", tuple(schema_warnings))

    def _by_key(self) -> dict[tuple[bool, Hashable], ColumnSchema]:
        """Maps typed column keys to their :class:`ColumnSchema`."""
        return {_column_key(column.name): column for column in self.columns}

    def __getitem__(self, name: Hashable) -> ColumnSchema:
        """Returns the :class:`ColumnSchema` for ``name``."""
        try:
            return self._by_key()[_column_key(name)]
        except (KeyError, TypeError):
            raise KeyError(name) from None

    def __contains__(self, name: object) -> bool:
        """Whether ``name`` is a column in this schema."""
        try:
            return _column_key(name) in self._by_key()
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
        """Names of columns resolved as item modalities."""
        return tuple(
            column.name for column in self.columns if column.role in _ITEM_ROLES
        )

    @property
    def table_columns(self) -> tuple[Hashable, ...]:
        """Names of non-dropped columns passed or reduced as tabular data."""
        return tuple(
            column.name
            for column in self.columns
            if column.role not in _ITEM_ROLES and column.role != "dropped"
        )

    @property
    def dropped_columns(self) -> tuple[Hashable, ...]:
        """Names of columns dropped by ``remainder='drop'``."""
        return tuple(
            column.name for column in self.columns if column.role == "dropped"
        )

    def output_columns_for(self, name: Hashable) -> tuple[str, ...]:
        """Returns the output column names traced to input column ``name``."""
        return self[name].output_columns

    def output_columns_for_group(self, group: str) -> tuple[str, ...]:
        """Returns deduplicated output column names traced to ``group``."""
        if group not in self.groups:
            raise KeyError(group)
        seen: dict[str, None] = {}
        for member in self.groups[group]:
            for out_name in self[member].output_columns:
                seen[out_name] = None
        return tuple(seen)


def encoder_name(encoder: _base.BaseEncoder) -> str:
    """Returns the canonical registered name for ``encoder``, or class name."""
    encoder_type = type(encoder)
    for name, registered in registry.ENCODERS.items():
        if encoder_type is registered:
            return name
    return encoder_type.__name__


def _scalar_role(dtype: Any) -> str:
    """Maps a pandas column dtype to its concrete tabular role."""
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
        return {_column_key(column): column for column in rest_columns}
    is_one_to_one = isinstance(
        remainder, sklearn_base.OneToOneFeatureMixin
    ) and len(rest_names) == len(rest_columns)
    if not is_one_to_one:
        return None
    mapping = {
        _column_key(out_name): column
        for out_name, column in zip(rest_names, rest_columns, strict=True)
    }
    str_names = [str(column) for column in rest_columns]
    if len(set(str_names)) == len(rest_columns):
        for out_name, column in zip(rest_names, rest_columns, strict=True):
            mapping.setdefault(_column_key(str(out_name)), column)
    return mapping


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
        _column_key(name): [] for name in column_names
    }
    item_keys = {_column_key(col): col for col in item_columns}
    rest_keys = [_column_key(col) for col in rest_columns]
    table_dropped = isinstance(remainder, str) and remainder == "drop"
    table_passes = any(of == "table" and col is not None for of, col in sources)
    one_to_one = _one_to_one_lookup(remainder, rest_columns, rest_names)

    for out_name, (of, col) in zip(output_names, sources, strict=True):
        if of == "items" and col is not None and _column_key(col) in item_keys:
            buckets[_column_key(col)].append(out_name)
        elif of == "table" and col is not None:
            if one_to_one is not None and _column_key(col) in one_to_one:
                target = one_to_one[_column_key(col)]
                buckets[_column_key(target)].append(out_name)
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
        input_dtypes: Sequence of ``(column_name, dtype)`` in input order.
        encoders: Fitted item encoders keyed by input column name.
        remainder: Fitted ``remainder_`` setting or transformer.
        rest_columns: Non-item column names in input order.
        rest_names: Column labels emitted by ``remainder_`` before prefixing.
        output_names: Names returned by ``get_feature_names_out()``.
        sources: Pairs returned by ``sources_``.

    Returns:
        Frozen :class:`Schema` with per-column roles, sources, encoders, and
        output column mappings.
    """
    column_names = [name for name, _ in input_dtypes]
    encoders_by_key = {
        _column_key(col): encoder for col, encoder in encoders.items()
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
        key = _column_key(name)
        if key in encoders_by_key:
            role = encoders_by_key[key].modality
            source = "explicit"
            enc_label: str | None = encoder_name(encoders_by_key[key])
        elif table_dropped:
            role = "dropped"
            source = "explicit"
            enc_label = None
        else:
            role = _scalar_role(dtype)
            source = "inferred"
            enc_label = None
        records.append(
            ColumnSchema(
                name=name,
                role=role,
                source=source,
                encoder=enc_label,
                groups=(),
                output_columns=outputs[key],
            )
        )
    return Schema(columns=tuple(records))
