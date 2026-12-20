# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Schema preview and fitted summary for :class:`~lazy.encoders.Tabularizer`.

:class:`Schema` and :class:`ColumnSchema` record each input column's resolved
role (``"numeric"``, ``"boolean"``, ``"categorical"``,
``"ordered_categorical"``, or an item modality), whether it was declared in
``columns=``, whether ``remainder="drop"`` dropped it, which encoder ran on
it, and which output columns trace back to it. :func:`infer_schema` previews
a table's resolved schema without loading weights, importing optional heavy
libraries, or opening paths or URLs.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping, Sequence
import dataclasses
import math
import os
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn import base as sklearn_base

from lazy import _inputs
from lazy.encoders import _base
from lazy.encoders import registry

__all__ = [
    "SCALAR_ROLES",
    "ColumnSchema",
    "Schema",
    "build_fitted",
    "encoder_name",
    "infer_schema",
    "is_column_group",
    "scalar_role",
    "source_label",
]

_PROSE_MIN_UNIQUE_RATIO = 0.5
_INFER_SAMPLE_SIZE = 256


SCALAR_ROLES = frozenset(
    {
        "numeric",
        "boolean",
        "categorical",
        "ordered_categorical",
    }
)

_URL_PREFIXES = ("http://", "https://", "s3://", "file://")
_FILE_EXTENSIONS = frozenset(
    {
        ".bmp",
        ".csv",
        ".fits",
        ".jpeg",
        ".jpg",
        ".npy",
        ".npz",
        ".parquet",
        ".png",
        ".tif",
        ".tiff",
        ".webp",
    }
)
_WHITESPACE = re.compile(r"\s")
_IMAGE_CHANNELS = frozenset({1, 3, 4})
_MIN_IMAGE_SIDE = 5
_HIGH_CARDINALITY_MIN_ROWS = 10
_HIGH_CARDINALITY_RATIO = 0.9


def column_key(name: Hashable) -> tuple[bool, Hashable]:
    """Hashable lookup key distinguishing bool and ``np.bool_`` from ints."""
    return (isinstance(name, (bool, np.bool_)), name)


def source_label(column: Hashable, *, grouped: bool = True) -> str:
    """Returns ``'a+b'`` for a grouped tuple key, else ``str(column)``."""
    if grouped and isinstance(column, tuple):
        return "+".join(map(str, column))
    return str(column)


def is_column_group(frame: pd.DataFrame, key: Hashable) -> bool:
    """Whether ``key`` is a tuple grouping multiple columns of ``frame``."""
    if not isinstance(key, tuple):
        return False
    try:
        frame.columns.get_loc(key)
    except (KeyError, TypeError):
        return True
    return False


def check_group_encoder(group: Hashable, encoder: _base.BaseEncoder) -> None:
    """Validates that ``encoder`` accepts grouped multi-channel columns."""
    if encoder.group_member_ndim is None:
        raise ValueError(
            f"grouped column key {group!r} is not supported by "
            f"{type(encoder).__name__} (modality {encoder.modality!r})"
        )


def as_frame(X: Any) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X.
    """Returns ``X`` as a DataFrame; unnamed arrays use integer labels."""
    if isinstance(X, pd.DataFrame):
        return X
    return pd.DataFrame(np.asarray(X)).infer_objects()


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
            (``False`` for inferred columns and columns dropped by
            ``remainder="drop"``).
        dropped: Whether ``remainder="drop"`` dropped the column before
            outputting or reducing.
        encoder: Canonical registered encoder name or class name for item
            columns; ``None`` otherwise.
        output_columns: Every output column name produced by ``Tabularizer``
            that reads this input column, in output order.
        group: Grouped tuple of member input columns when this column is
            combined into one multi-channel item; ``None`` otherwise.
    """

    name: Hashable
    role: str | None
    declared: bool
    dropped: bool = False
    encoder: str | None = None
    output_columns: tuple[str, ...] = ()
    group: tuple[Hashable, ...] | None = None

    def __post_init__(self) -> None:
        """Validates fields and freezes tuple attributes."""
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
        if self.group is not None:
            object.__setattr__(self, "group", tuple(self.group))


@dataclasses.dataclass(frozen=True)
class Schema:
    """Read-only summary of all input columns in a table or fitted Tabularizer.

    Attributes:
        columns: One :class:`ColumnSchema` per input column, in input order.
        warnings: Human-readable notices emitted while inferring column roles
            (for example inferred item modalities, skipped path/URL opening,
            numeric strings, or high-cardinality identifiers).
    """

    columns: tuple[ColumnSchema, ...]
    warnings: tuple[str, ...] = ()
    _index: dict[tuple[bool, Hashable], ColumnSchema] = dataclasses.field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        """Freezes ``columns`` and ``warnings`` and indexes columns by key."""
        frozen = tuple(self.columns)
        object.__setattr__(self, "columns", frozen)
        object.__setattr__(self, "warnings", tuple(self.warnings))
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

    @property
    def groups(self) -> tuple[tuple[Hashable, ...], ...]:
        """Unique grouped multi-channel column tuples in first-seen order."""
        seen: dict[tuple[Hashable, ...], None] = {}
        for column in self.columns:
            if column.group is not None:
                seen.setdefault(column.group, None)
        return tuple(seen)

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
        encoder: Item encoder instance.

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


def _is_missing(value: Any) -> bool:
    """Checks missingness safely without calling ``pd.isna`` on arrays."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(math.isnan(value))
    return False


def _is_pil_image(value: Any) -> bool:
    """Duck-types a Pillow image without importing ``PIL``."""
    module = getattr(type(value), "__module__", "")
    return (
        module.startswith("PIL.")
        and hasattr(value, "size")
        and hasattr(value, "mode")
    )


def _is_array_item(value: Any) -> bool:
    """Whether ``value`` is a non-mapping sequence, array, or DataFrame."""
    return isinstance(value, (np.ndarray, list, tuple, pd.DataFrame))


def _is_path_or_url(text: str) -> bool:
    """Detects URL-like or file-path-like strings without accessing I/O."""
    stripped = text.strip()
    if not stripped or _WHITESPACE.search(stripped):
        return False
    lower = stripped.lower()
    if lower.startswith(_URL_PREFIXES):
        return True
    tail = lower.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    _, dot, ext = tail.rpartition(".")
    if dot and f".{ext}" in _FILE_EXTENSIONS:
        return True
    return (
        ("/" in stripped or "\\" in stripped)
        and bool(dot)
        and ext.isalnum()
        and 1 <= len(ext) <= 6
    )


def _is_numeric_string(text: str) -> bool:
    """Whether ``text`` parses cleanly to a finite floating-point number."""
    stripped = text.strip()
    if not stripped:
        return False
    try:
        return math.isfinite(float(stripped))
    except ValueError:
        return False


def _validate_scalar_override(
    column: Hashable,
    role: str,
    series: pd.Series | None,
    *,
    role_source: str = "columns",
) -> None:
    """Validates an explicit scalar role override without converting types."""
    if series is None:
        return
    dtype = series.dtype
    if role == "boolean" and not pd.api.types.is_bool_dtype(dtype):
        raise ValueError(
            f"{role_source}[{column!r}] declares 'boolean', but column dtype is"
            f" {dtype!r}; convert the column explicitly instead of relying on"
            " silent coercion"
        )
    if role == "numeric" and (
        not pd.api.types.is_numeric_dtype(dtype)
        or pd.api.types.is_bool_dtype(dtype)
    ):
        raise ValueError(
            f"{role_source}[{column!r}] declares 'numeric', but column dtype is"
            f" {dtype!r}; convert the column explicitly instead of relying on"
            " silent coercion"
        )
    if role == "ordered_categorical" and not (
        isinstance(dtype, pd.CategoricalDtype) and dtype.ordered
    ):
        raise ValueError(
            f"{role_source}[{column!r}] declares 'ordered_categorical', but"
            f" column dtype is {dtype!r}; supply an ordered pandas"
            " CategoricalDtype"
        )
    if role == "categorical":
        if scalar_role(dtype) != "categorical":
            raise ValueError(
                f"{role_source}[{column!r}] declares 'categorical', but column"
                f" dtype is {dtype!r}; cast to an unordered categorical or"
                " string dtype explicitly instead of relying on silent coercion"
            )
        for value in series:
            if _is_missing(value):
                continue
            if (
                _is_pil_image(value)
                or _is_array_item(value)
                or isinstance(value, os.PathLike)
            ):
                raise ValueError(
                    f"{role_source}[{column!r}] declares 'categorical', but"
                    f" contains non-scalar item values of type"
                    f" {type(value).__name__}"
                )


def resolve_encoder(
    column: Hashable,
    spec: object,
    *,
    clone: bool = False,
    role_source: str = "columns",
) -> _base.BaseEncoder:
    """Resolves an encoder instance or registered name for one item column."""
    if isinstance(spec, _base.BaseEncoder):
        return sklearn_base.clone(spec) if clone else spec
    if not isinstance(spec, str):
        raise TypeError(
            f"{role_source}[{column!r}] must be a modality, an encoder name or"
            f" an encoder; got {type(spec).__name__}"
        )
    return registry.get_encoder(spec)


def parse_item_spec(
    column: Hashable,
    spec: object,
    *,
    clone: bool = False,
    role_source: str = "columns",
    allow_scalar: bool = False,
) -> tuple[list[Any], _base.BaseEncoder]:
    """Parses one item column spec into ``(augmentations, encoder)``."""
    from lazy.encoders import (  # noqa: PLC0415 - avoids circular import.
        tabularizer,
    )

    if allow_scalar and not isinstance(
        spec, (str, _base.BaseEncoder, tabularizer.Source, list, tuple)
    ):
        roles = ", ".join(repr(role) for role in sorted(SCALAR_ROLES))
        raise TypeError(
            f"{role_source}[{column!r}] must be a scalar role ({roles}), a"
            " modality, an encoder name, a BaseEncoder, a Source, or a list of"
            f" augmentations ending in an encoder; got {type(spec).__name__}"
        )
    target = spec
    if isinstance(spec, tabularizer.Source):
        if spec.encoder is None:
            raise TypeError(
                f"{role_source}[{column!r}] is a Source without an encoder;"
                " give it one, such as Source('image')"
            )
        target = spec.encoder
    if not isinstance(target, (list, tuple)):
        return [], resolve_encoder(
            column, target, clone=clone, role_source=role_source
        )
    if not target:
        raise ValueError(f"{role_source}[{column!r}] must not be an empty list")
    for given in target[:-1]:
        if not hasattr(given, "fit_transform"):
            raise TypeError(
                f"{role_source}[{column!r}] must list augmentations, then what"
                f" encodes the column; got {type(given).__name__} first"
            )
    return list(target[:-1]), resolve_encoder(
        column, target[-1], clone=clone, role_source=role_source
    )


def _resolve_column_spec(
    column: Hashable,
    spec: object,
    series: pd.Series | None = None,
    *,
    role_source: str = "columns",
) -> tuple[str, str, str | None]:
    """Resolves one explicit column entry without loading weights."""
    if isinstance(spec, str) and spec in SCALAR_ROLES:
        _validate_scalar_override(column, spec, series, role_source=role_source)
        return ("scalar", spec, None)
    _, encoder = parse_item_spec(
        column, spec, role_source=role_source, allow_scalar=True
    )
    return ("item", encoder.modality, encoder_name(encoder))


def _infer_array_column(
    column: Hashable, values: Sequence[Any]
) -> tuple[str, str, str, str]:
    """Infers an item role for a column whose non-missing cells are arrays."""
    ndarrays: list[np.ndarray] = []
    other: list[Any] = []
    for value in values:
        if isinstance(value, np.ndarray):
            ndarrays.append(value)
        else:
            other.append(value)
    if len(other) > _INFER_SAMPLE_SIZE:
        indices = np.linspace(0, len(other) - 1, _INFER_SAMPLE_SIZE, dtype=int)
        sampled_other = [other[idx] for idx in indices]
    else:
        sampled_other = other
    arrays: list[np.ndarray] = list(ndarrays)
    for value in sampled_other:
        if isinstance(value, pd.DataFrame):
            arrays.append(value.to_numpy())
        else:
            try:
                arrays.append(np.asarray(value))
            except ValueError:
                raise ValueError(
                    f"column {column!r} holds ragged array items; declare"
                    f" columns={{{column!r}: ...}} explicitly"
                ) from None
    ndims: set[int] = set()
    shapes: list[tuple[int, ...]] = []
    for arr in arrays:
        if arr.dtype == object or not (
            np.issubdtype(arr.dtype, np.number)
            or np.issubdtype(arr.dtype, np.bool_)
        ):
            raise ValueError(
                f"column {column!r} holds non-numeric array items (dtype"
                f" {arr.dtype!r}); declare columns={{{column!r}: ...}}"
                " explicitly"
            )
        ndims.add(arr.ndim)
        shapes.append(arr.shape)
    if len(ndims) != 1:
        raise ValueError(
            f"column {column!r} mixes arrays of different ranks"
            f" {sorted(ndims)}; declare columns={{{column!r}: ...}}"
            " explicitly"
        )
    (ndim,) = ndims
    if ndim == 3:
        bad_shape = next(
            (
                shape
                for shape in shapes
                if not (
                    shape[0] >= _MIN_IMAGE_SIDE
                    and shape[1] >= _MIN_IMAGE_SIDE
                    and shape[2] in _IMAGE_CHANNELS
                )
            ),
            None,
        )
        if bad_shape is None:
            enc = registry.DEFAULT_ENCODERS["image"]
            return (
                "image",
                enc,
                f"column {column!r}: inferred 'image' ({enc}) from 3-D"
                " (H, W, C) arrays; pass columns= to override",
                "inferred",
            )
        raise ValueError(
            f"column {column!r} has ambiguous 3-D array shapes"
            f" (sample {bad_shape!r}); pass"
            f" columns={{{column!r}: 'image'}} explicitly (expected"
            " channels-last (H, W, C) with H>=5, W>=5, C in (1, 3, 4))"
        )
    if ndim == 2:
        raise ValueError(
            f"column {column!r} has ambiguous 2-D array items (sample"
            f" {shapes[0]!r}); specify columns={{{column!r}: 'image' | 'time'"
            " | 'spectrum'} explicitly"
        )
    if ndim == 1:
        lengths = sorted({shape[0] for shape in shapes})
        detail = (
            f"length {lengths[0]}"
            if len(lengths) == 1
            else f"varying lengths {lengths[0]}..{lengths[-1]}"
        )
        raise ValueError(
            f"column {column!r} holds 1-D numeric arrays ({detail}); specify"
            f" columns={{{column!r}: 'time' | 'spectrum'}} explicitly"
        )
    raise ValueError(
        f"column {column!r} holds {ndim}-D array items (sample"
        f" {shapes[0]!r}); declare columns={{{column!r}: ...}} explicitly"
    )


def _infer_string_column(
    column: Hashable, strings: Sequence[str]
) -> tuple[str, str | None, str | None, str | None]:
    """Infers categorical vs text role for string cells without I/O."""
    if any(_is_path_or_url(text) for text in strings):
        return (
            "categorical",
            None,
            f"column {column!r}: string values look like file paths or URLs;"
            " leaving as 'categorical' without opening them (pass"
            f" columns={{{column!r}: 'image'}} explicitly)",
            "path",
        )
    if all(_is_numeric_string(text) for text in strings):
        return (
            "categorical",
            None,
            f"column {column!r}: all strings parse as finite numbers; schema"
            " records 'categorical' (convert to a numeric dtype explicitly if"
            " numeric values are intended)",
            "numeric_string",
        )
    n_rows = len(strings)
    n_unique = len(set(strings))
    lengths = np.array([len(text) for text in strings], dtype=np.float64)
    has_space = np.mean([bool(_WHITESPACE.search(text)) for text in strings])
    median_len = float(np.median(lengths))
    is_prose = (has_space >= 0.5 and median_len >= 20) or (
        median_len >= 40 and has_space >= 0.25
    )
    if is_prose and (
        n_rows == 1 or n_unique / n_rows > _PROSE_MIN_UNIQUE_RATIO
    ):
        enc = registry.DEFAULT_ENCODERS["text"]
        return (
            "text",
            enc,
            f"column {column!r}: inferred 'text' ({enc}) from prose strings;"
            f" pass columns={{{column!r}: 'categorical'}} to override",
            "inferred",
        )
    if (
        n_rows >= _HIGH_CARDINALITY_MIN_ROWS
        and n_unique / n_rows >= _HIGH_CARDINALITY_RATIO
    ):
        return (
            "categorical",
            None,
            f"column {column!r}: high-cardinality short strings look like"
            " identifiers; keeping as 'categorical'",
            "high_cardinality",
        )
    return ("categorical", None, None, None)


def _infer_object_column(
    column: Hashable, series: pd.Series
) -> tuple[str, str | None, str | None, str | None]:
    """Infers a column's role from non-missing object/string cells."""
    present = [value for value in series if not _is_missing(value)]
    if not present:
        return (
            "categorical",
            None,
            f"column {column!r}: all values are missing; keeping as"
            " 'categorical'",
            "all_missing",
        )
    if any(isinstance(value, os.PathLike) for value in present):
        return (
            "categorical",
            None,
            f"column {column!r}: values include path objects; leaving as"
            " 'categorical' without opening them (pass"
            f" columns={{{column!r}: 'image'}} explicitly)",
            "path",
        )
    pil_flags = [_is_pil_image(value) for value in present]
    if any(pil_flags):
        if not all(pil_flags):
            raise ValueError(
                f"column {column!r} mixes PIL images with non-image values;"
                f" declare columns={{{column!r}: ...}} explicitly"
            )
        enc = registry.DEFAULT_ENCODERS["image"]
        return (
            "image",
            enc,
            f"column {column!r}: inferred 'image' ({enc}) from PIL images;"
            " pass columns= to override",
            "inferred",
        )
    array_flags = [_is_array_item(value) for value in present]
    if any(array_flags):
        if not all(array_flags):
            raise ValueError(
                f"column {column!r} mixes array items with non-array values;"
                f" declare columns={{{column!r}: ...}} explicitly"
            )
        return _infer_array_column(column, present)
    if all(isinstance(value, (str, np.str_)) for value in present):
        return _infer_string_column(column, [str(value) for value in present])
    return (
        "categorical",
        None,
        f"column {column!r}: object column holds non-string scalars or mixed"
        " scalar types; keeping as 'categorical' without coercing types",
        "mixed_scalar",
    )


def _index_explicit_mapping(
    frame: pd.DataFrame,
    mapping: Mapping[Hashable, Any],
    *,
    source_name: str,
) -> dict[
    tuple[bool, Hashable], tuple[Hashable, Any, tuple[Hashable, ...] | None]
]:
    """Validates and indexes an explicit ``columns`` mapping."""
    if not isinstance(mapping, Mapping):
        raise TypeError(
            f"{source_name} must map a column to a role, modality, encoder"
            f" name or encoder; got {type(mapping).__name__}"
        )
    indexed: dict[
        tuple[bool, Hashable],
        tuple[Hashable, Any, tuple[Hashable, ...] | None],
    ] = {}

    def _locate(
        col_name: Hashable, *, group: tuple[Hashable, ...] | None = None
    ) -> tuple[bool, Hashable]:
        try:
            loc = frame.columns.get_loc(col_name)
        except (KeyError, TypeError):
            labels = list(frame.columns)
            if group is not None:
                raise ValueError(
                    f"{source_name} group {group!r} names {col_name!r}, "
                    "which is not a column of X "
                    f"(columns are {labels}; keys are column labels)"
                ) from None
            raise ValueError(
                f"{source_name} names {col_name!r}, which is not a column of X "
                f"(columns are {labels}; keys are column labels)"
            ) from None
        if not isinstance(loc, int):
            raise ValueError(f"X has several columns named {col_name!r}")
        key = column_key(frame.columns[loc])
        if key in indexed:
            raise ValueError(
                f"{source_name} assigns column {col_name!r} more than once"
            )
        return key

    for col, spec in mapping.items():
        if isinstance(col, tuple) and is_column_group(frame, col):
            if not col:
                raise ValueError(
                    f"{source_name} group {col!r} must name at least two "
                    "columns"
                )
            if len(col) == 1:
                raise ValueError(
                    f"{source_name} group {col!r} has only one column; "
                    f"pass {col[0]!r} directly"
                )
            if isinstance(spec, str) and spec in SCALAR_ROLES:
                raise ValueError(
                    f"{source_name} group {col!r} requires an item encoder, "
                    f"not scalar role {spec!r}"
                )
            seen_members: set[tuple[bool, Hashable]] = set()
            member_keys: list[tuple[bool, Hashable]] = []
            for member in col:
                key = _locate(member, group=col)
                if key in seen_members:
                    raise ValueError(
                        f"{source_name} group {col!r} repeats column {member!r}"
                    )
                seen_members.add(key)
                member_keys.append(key)
            for key in member_keys:
                indexed[key] = (col, spec, col)
            continue
        key = _locate(col)
        indexed[key] = (col, spec, None)
    return indexed


def _infer_with_kinds(
    X: Any,  # noqa: GS030 - scikit-learn's X.
    *,
    columns: Mapping[Hashable, Any] | None = None,
    remainder: Any = "infer",
) -> tuple[Schema, tuple[tuple[tuple[bool, Hashable], str | None, str], ...]]:
    """Resolves a table's schema together with structured notice kinds."""
    plain = isinstance(remainder, str) and remainder in (
        "passthrough",
        "drop",
        "infer",
    )
    if not plain and not hasattr(remainder, "fit_transform"):
        raise ValueError(
            "remainder must be 'passthrough', 'drop', 'infer' or a"
            f" transformer: {remainder=}"
        )
    frame = as_frame(X)
    if isinstance(X, pd.DataFrame):
        _inputs._all_strings(frame.columns)  # noqa: SLF001 - shared column-name validation.
    drops = isinstance(remainder, str) and remainder == "drop"
    if drops and columns is None:
        raise ValueError(
            "cannot drop every column when columns=None and remainder='drop';"
            " pass explicit columns= or set remainder='passthrough' or 'infer'"
        )
    explicit = (
        _index_explicit_mapping(frame, columns, source_name="columns")
        if columns is not None
        else {}
    )

    group_cache: dict[tuple[Hashable, ...], tuple[str, str, str | None]] = {}

    def _resolved_explicit(
        declared_name: Hashable,
        spec: Any,
        series: pd.Series,
        group: tuple[Hashable, ...] | None,
    ) -> tuple[str, str, str | None]:
        if group is not None:
            if group not in group_cache:
                _, encoder = parse_item_spec(
                    declared_name,
                    spec,
                    role_source="columns",
                    allow_scalar=True,
                )
                check_group_encoder(group, encoder)
                group_cache[group] = (
                    "item",
                    encoder.modality,
                    encoder_name(encoder),
                )
            return group_cache[group]
        return _resolve_column_spec(
            declared_name, spec, series, role_source="columns"
        )

    infer_rest = isinstance(remainder, str) and remainder == "infer"
    if not infer_rest:
        records: list[ColumnSchema] = []
        for position, name in enumerate(frame.columns):
            key = column_key(name)
            series = frame.iloc[:, position]
            if key in explicit:
                declared_name, spec, group = explicit[key]
                _, role, enc_label = _resolved_explicit(
                    declared_name, spec, series, group
                )
                records.append(
                    ColumnSchema(
                        name=name,
                        role=role,
                        declared=True,
                        dropped=False,
                        encoder=enc_label,
                        group=group,
                    )
                )
            else:
                records.append(
                    ColumnSchema(
                        name=name,
                        role=scalar_role(series.dtype),
                        declared=False,
                        dropped=drops,
                        encoder=None,
                    )
                )
        return Schema(columns=tuple(records)), ()

    records = []
    notices: list[tuple[tuple[bool, Hashable], str | None, str]] = []
    for position, name in enumerate(frame.columns):
        key = column_key(name)
        series = frame.iloc[:, position]
        if key in explicit:
            declared_name, spec, group = explicit[key]
            _, role, enc_label = _resolved_explicit(
                declared_name, spec, series, group
            )
            records.append(
                ColumnSchema(
                    name=name,
                    role=role,
                    declared=True,
                    dropped=False,
                    encoder=enc_label,
                    group=group,
                )
            )
            continue
        dtype = series.dtype
        if _inputs.is_scalar_dtype(dtype):
            records.append(
                ColumnSchema(
                    name=name,
                    role=scalar_role(dtype),
                    declared=False,
                    dropped=False,
                    encoder=None,
                )
            )
            continue
        role_i, enc_i, notice, notice_kind = _infer_object_column(name, series)
        if notice is not None:
            notices.append((key, notice_kind, notice))
        records.append(
            ColumnSchema(
                name=name,
                role=role_i,
                declared=False,
                dropped=False,
                encoder=enc_i,
            )
        )
    return (
        Schema(
            columns=tuple(records),
            warnings=tuple(msg for _, _, msg in notices),
        ),
        tuple(notices),
    )


def infer_schema(
    X: Any,  # noqa: GS030 - scikit-learn's X.
    columns: Mapping[Hashable, Any] | None = None,
    remainder: Any = "infer",
) -> Schema:
    """Previews the resolved :class:`Schema` of a table without loading weights.

    Mirrors :class:`~lazy.encoders.Tabularizer`:

    * ``infer_schema(X)`` (``columns=None, remainder="infer"``) infers every
      column without importing optional heavy libraries, downloading weights,
      or opening file paths or URLs.
    * ``infer_schema(X, columns={"cutout": "image"})`` applies ``columns``
      first and infers every undeclared column.
    * ``infer_schema(X, columns={"cutout": "image"}, remainder="passthrough")``
      keeps undeclared columns as tabular columns with no item inference and
      no inference warnings (or drops or transforms them when ``remainder`` is
      ``"drop"`` or a transformer).

    Args:
        X: A pandas DataFrame or array-like table (an unnamed array's columns
            are labeled by integer position).
        columns: Optional explicit mapping from input column label to a scalar
            role, modality, encoder name, encoder instance, ``Source``, or
            augmentation list ending in an encoder. ``None`` declares no
            columns explicitly (equivalent to an empty mapping, so ``remainder``
            governs every column).
        remainder: ``"infer"`` (default), ``"passthrough"``, ``"drop"``, or a
            transformer matching :class:`~lazy.encoders.Tabularizer`.
            ``"infer"`` infers undeclared columns instead of passing them
            through unchanged; ``columns=None`` with
            ``remainder="passthrough"`` treats every column as a table column,
            and ``columns=None`` with ``remainder="drop"`` raises
            ``ValueError``.

    Returns:
        Frozen :class:`Schema` with one :class:`ColumnSchema` per input
        column and any inference warnings in ``schema.warnings``.

    Raises:
        TypeError: If ``columns`` is not a mapping or holds an invalid spec.
        UnknownNameError: If a string spec names no role, modality, or
            encoder.
        ValueError: If ``columns`` is an empty mapping, a column is missing or
            duplicated in ``X``, ``remainder`` is invalid,
            ``columns=None`` is combined with ``remainder="drop"``, a declared
            role conflicts with its column's dtype, or an inferred column holds
            ambiguous axes or mixed item types.
    """
    if columns is not None and isinstance(columns, Mapping) and not columns:
        raise ValueError("columns must name at least one column")
    schema, _ = _infer_with_kinds(X, columns=columns, remainder=remainder)
    return schema


def _one_to_one_lookup(
    remainder: Any,
    rest_columns: Sequence[Hashable],
    rest_names: Sequence[Any],
) -> dict[tuple[bool, Hashable], Hashable] | None:
    """Maps output table labels back to input table columns when 1-to-1."""
    if isinstance(remainder, str) and remainder in ("passthrough", "drop"):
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
    *,
    groups: Mapping[Hashable, tuple[Hashable, ...]] | None = None,
) -> dict[tuple[bool, Hashable], tuple[str, ...]]:
    """Traces each output column back to the input column(s) it reads."""
    name_keys = {column_key(name) for name in column_names}
    buckets: dict[tuple[bool, Hashable], list[str]] = {
        key: [] for key in name_keys
    }
    member_keys: dict[
        tuple[bool, Hashable], tuple[tuple[bool, Hashable], ...]
    ] = {}
    all_item_keys: list[tuple[bool, Hashable]] = []
    for col in item_columns:
        key = column_key(col)
        if groups is not None:
            raw_members = groups.get(col)
        elif isinstance(col, tuple) and key not in name_keys:
            raw_members = col
        else:
            raw_members = None
        if raw_members is not None:
            members = tuple(
                mkey
                for member in raw_members
                if (mkey := column_key(member)) in name_keys
            )
            member_keys[key] = members
            all_item_keys.extend(members)
        else:
            member_keys[key] = (key,)
            all_item_keys.append(key)
    rest_keys = [column_key(col) for col in rest_columns]
    table_dropped = (
        isinstance(remainder, str) and remainder == "drop" and not rest_columns
    )
    table_passes = any(of == "table" and col is not None for of, col in sources)
    one_to_one = _one_to_one_lookup(remainder, rest_columns, rest_names)

    for out_name, (of, col) in zip(output_names, sources, strict=True):
        if of == "items" and col is not None and column_key(col) in member_keys:
            for target_key in member_keys[column_key(col)]:
                buckets[target_key].append(out_name)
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
            for key in all_item_keys:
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
    *,
    declared_columns: frozenset[tuple[bool, Hashable]] | None = None,
    declared_roles: Mapping[tuple[bool, Hashable], str] | None = None,
    groups: Mapping[Hashable, tuple[Hashable, ...]] | None = None,
    warnings: Sequence[str] = (),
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
        declared_columns: Optional set of :func:`column_key` labels explicitly
            named in ``columns=``. When ``None``, item columns are treated as
            declared (matching older pickles).
        declared_roles: Optional mapping of :func:`column_key` to explicit
            scalar role override.
        groups: Optional fitted mapping from grouped tuple key to member
            column tuple. When ``None``, falls back to checking tuple keys
            absent from ``input_dtypes`` (for legacy pickles).
        warnings: Inference warnings collected during ``fit``.

    Returns:
        Frozen :class:`Schema` with per-column roles, declaration flags,
        drop markers, encoders, output column mappings, and warnings.
    """
    column_names = [name for name, _ in input_dtypes]
    name_keys = {column_key(name) for name in column_names}
    encoders_by_key: dict[
        tuple[bool, Hashable],
        tuple[_base.BaseEncoder, tuple[Hashable, ...] | None],
    ] = {}
    for col, encoder in encoders.items():
        key = column_key(col)
        if groups is not None:
            raw_members = groups.get(col)
        elif isinstance(col, tuple) and key not in name_keys:
            raw_members = col
        else:
            raw_members = None
        if raw_members is not None:
            for member in raw_members:
                if (mkey := column_key(member)) in name_keys:
                    encoders_by_key[mkey] = (encoder, raw_members)
        else:
            encoders_by_key[key] = (encoder, None)
    is_drop = isinstance(remainder, str) and remainder == "drop"
    rest_key_set = {column_key(col) for col in rest_columns}
    outputs = _trace_outputs(
        column_names,
        list(encoders),
        rest_columns,
        remainder,
        rest_names,
        output_names,
        sources,
        groups=groups,
    )
    records = []
    for name, dtype in input_dtypes:
        key = column_key(name)
        if key in encoders_by_key:
            encoder, group = encoders_by_key[key]
            role: str | None = encoder.modality
            declared = (
                key in declared_columns
                if declared_columns is not None
                else True
            )
            dropped = False
            enc_label: str | None = encoder_name(encoder)
        else:
            group = None
            role = (
                declared_roles[key]
                if declared_roles and key in declared_roles
                else (None if dtype is None else scalar_role(dtype))
            )
            declared = (
                key in declared_columns
                if declared_columns is not None
                else False
            )
            dropped = is_drop and key not in rest_key_set
            enc_label = None
        records.append(
            ColumnSchema(
                name=name,
                role=role,
                declared=declared,
                dropped=dropped,
                encoder=enc_label,
                output_columns=outputs[key],
                group=group,
            )
        )
    return Schema(columns=tuple(records), warnings=tuple(warnings))
