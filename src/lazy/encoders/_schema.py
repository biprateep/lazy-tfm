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

from lazy.encoders import _base
from lazy.encoders import registry

__all__ = [
    "SCALAR_ROLES",
    "ColumnSchema",
    "Schema",
    "as_frame",
    "build_fitted",
    "column_key",
    "encoder_name",
    "infer_schema",
    "resolve_column_spec",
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
    column: Hashable, role: str, series: pd.Series | None
) -> None:
    """Validates an explicit scalar role override without converting types."""
    if series is None:
        return
    dtype = series.dtype
    if role == "boolean" and not pd.api.types.is_bool_dtype(dtype):
        raise ValueError(
            f"columns[{column!r}] declares 'boolean', but column dtype is"
            f" {dtype!r}; convert the column explicitly instead of relying on"
            " silent coercion"
        )
    if role == "numeric" and (
        not pd.api.types.is_numeric_dtype(dtype)
        or pd.api.types.is_bool_dtype(dtype)
    ):
        raise ValueError(
            f"columns[{column!r}] declares 'numeric', but column dtype is"
            f" {dtype!r}; convert the column explicitly instead of relying on"
            " silent coercion"
        )
    if role == "ordered_categorical" and not (
        isinstance(dtype, pd.CategoricalDtype) and dtype.ordered
    ):
        raise ValueError(
            f"columns[{column!r}] declares 'ordered_categorical', but column"
            f" dtype is {dtype!r}; supply an ordered pandas CategoricalDtype"
        )
    if role == "categorical":
        for value in series:
            if _is_missing(value):
                continue
            if (
                _is_pil_image(value)
                or _is_array_item(value)
                or isinstance(value, os.PathLike)
            ):
                raise ValueError(
                    f"columns[{column!r}] declares 'categorical', but contains"
                    f" non-scalar item values of type {type(value).__name__}"
                )


def resolve_column_spec(
    column: Hashable,
    spec: object,
    series: pd.Series | None = None,
) -> tuple[str, str, str | None]:
    """Resolves one explicit ``columns=`` entry without loading weights.

    Args:
        column: Input column label, used in error messages.
        spec: Scalar role name (in :data:`SCALAR_ROLES`), modality name,
            registered encoder name, :class:`~lazy.encoders.BaseEncoder`,
            ``Source``-like object with an ``encoder`` attribute, or sequence
            of augmentations ending with an encoder spec.
        series: Optional input column series used to verify scalar overrides
            do not conflict with the column's dtype or cell types.

    Returns:
        Tuple ``(kind, role, encoder_label)`` where ``kind`` is ``"scalar"``
        or ``"item"``.

    Raises:
        TypeError: If ``spec`` is not a valid role, encoder, or pipeline list.
        UnknownNameError: If a string spec names no role, modality, or
            encoder.
        ValueError: If a sequence is empty or a scalar override conflicts with
            ``series``.
    """
    if isinstance(spec, str) and spec in SCALAR_ROLES:
        _validate_scalar_override(column, spec, series)
        return ("scalar", spec, None)
    target = spec
    if hasattr(spec, "encoder") and not isinstance(spec, _base.BaseEncoder):
        source_encoder = getattr(spec, "encoder")
        if source_encoder is None:
            raise TypeError(
                f"columns[{column!r}] is a Source without an encoder; give"
                " it one, such as Source('image')"
            )
        target = source_encoder
    if isinstance(target, (list, tuple)):
        if not target:
            raise ValueError(f"columns[{column!r}] must not be an empty list")
        for given in target[:-1]:
            if not hasattr(given, "fit_transform"):
                raise TypeError(
                    f"columns[{column!r}] must list augmentations, then what"
                    f" encodes the column; got {type(given).__name__} first"
                )
        target = target[-1]
    if isinstance(target, _base.BaseEncoder):
        return ("item", target.modality, encoder_name(target))
    if not isinstance(target, str):
        raise TypeError(
            f"columns[{column!r}] must be a modality, an encoder name or an"
            f" encoder; got {type(target).__name__}"
        )
    encoder = registry.get_encoder(target)
    return ("item", encoder.modality, encoder_name(encoder))


def _infer_array_column(
    column: Hashable, values: Sequence[Any]
) -> tuple[str, str, str]:
    """Infers an item role for a column whose non-missing cells are arrays."""
    ndims: set[int] = set()
    shapes: list[tuple[int, ...]] = []
    for value in values:
        if isinstance(value, pd.DataFrame):
            arr = value.to_numpy()
        else:
            try:
                arr = np.asarray(value)
            except ValueError:
                raise ValueError(
                    f"column {column!r} holds ragged array items; declare"
                    f" columns={{{column!r}: ...}} explicitly"
                ) from None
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
        unambiguous = all(
            height >= _MIN_IMAGE_SIDE
            and width >= _MIN_IMAGE_SIDE
            and channels in _IMAGE_CHANNELS
            for height, width, channels in shapes
        )
        if unambiguous:
            enc = registry.DEFAULT_ENCODERS["image"]
            return (
                "image",
                enc,
                f"column {column!r}: inferred 'image' ({enc}) from 3-D"
                " (H, W, C) arrays; pass columns= to override",
            )
        raise ValueError(
            f"column {column!r} has ambiguous 3-D array shapes"
            f" (sample {shapes[0]!r}); pass"
            f" columns={{{column!r}: 'image'}} explicitly (expected"
            " channels-last (H, W, C) with H>=5, W>=5, C in (1, 3, 4))"
        )
    if ndim == 2:
        raise ValueError(
            f"column {column!r} has ambiguous 2-D array items (sample"
            f" {shapes[0]!r}); specify columns={{{column!r}: 'image' | 'time'"
            " | 'spectrum'}}"
        )
    if ndim == 1:
        lengths = {shape[0] for shape in shapes}
        if len(lengths) >= 2:
            enc = registry.DEFAULT_ENCODERS["time"]
            return (
                "time",
                enc,
                f"column {column!r}: inferred 'time' ({enc}) from"
                " variable-length 1-D sequences; pass"
                f" columns={{{column!r}: 'spectrum'}} if spectral",
            )
        (width,) = lengths
        raise ValueError(
            f"column {column!r} holds fixed-length 1-D numeric arrays of"
            f" length {width}; specify columns={{{column!r}: 'time' |"
            " 'spectrum'}} explicitly"
        )
    raise ValueError(
        f"column {column!r} holds {ndim}-D array items (sample"
        f" {shapes[0]!r}); declare columns={{{column!r}: ...}} explicitly"
    )


def _infer_string_column(
    column: Hashable, strings: Sequence[str]
) -> tuple[str, str | None, str | None]:
    """Infers categorical vs text role for string cells without I/O."""
    if any(_is_path_or_url(text) for text in strings):
        return (
            "categorical",
            None,
            f"column {column!r}: string values look like file paths or URLs;"
            " leaving as 'categorical' without opening them (pass"
            f" columns={{{column!r}: 'image'}} or another modality"
            " explicitly)",
        )
    if all(_is_numeric_string(text) for text in strings):
        return (
            "categorical",
            None,
            f"column {column!r}: all strings parse as finite numbers; keeping"
            " as 'categorical' without coercing types",
        )
    lengths = np.array([len(text) for text in strings], dtype=np.float64)
    has_space = np.mean([bool(_WHITESPACE.search(text)) for text in strings])
    median_len = float(np.median(lengths))
    if (has_space >= 0.5 and median_len >= 20) or (
        median_len >= 40 and has_space >= 0.25
    ):
        enc = registry.DEFAULT_ENCODERS["text"]
        return (
            "text",
            enc,
            f"column {column!r}: inferred 'text' ({enc}) from prose strings;"
            f" pass columns={{{column!r}: 'categorical'}} to override",
        )
    n_rows = len(strings)
    if (
        n_rows >= _HIGH_CARDINALITY_MIN_ROWS
        and len(set(strings)) / n_rows >= _HIGH_CARDINALITY_RATIO
    ):
        return (
            "categorical",
            None,
            f"column {column!r}: high-cardinality short strings look like"
            " identifiers; keeping as 'categorical'",
        )
    return ("categorical", None, None)


def _infer_object_column(
    column: Hashable, series: pd.Series
) -> tuple[str, str | None, str | None]:
    """Infers a column's role from non-missing object/string cells."""
    present = [value for value in series if not _is_missing(value)]
    if not present:
        return (
            "categorical",
            None,
            f"column {column!r}: all values are missing; keeping as"
            " 'categorical'",
        )
    if any(isinstance(value, os.PathLike) for value in present):
        raise ValueError(
            f"column {column!r} holds path objects; inferred paths are never"
            f" opened automatically. Pass columns={{{column!r}: 'image'}} or"
            " another modality explicitly"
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
    )


def infer_schema(
    X: Any,  # noqa: GS030 - scikit-learn's X.
    *,
    columns: Mapping[Hashable, Any] | None = None,
) -> Schema:
    """Previews the resolved :class:`Schema` of a table without loading weights.

    Applies explicit ``columns=`` overrides first, then inspects undeclared
    columns without importing optional heavy libraries, downloading weights,
    or opening file paths or URLs.

    Args:
        X: A pandas DataFrame or array-like table (an unnamed array's columns
            are labeled by integer position).
        columns: Optional mapping from input column label to an explicit role
            (``"numeric"``, ``"boolean"``, ``"categorical"``,
            ``"ordered_categorical"``), modality, encoder name, encoder
            instance, ``Source``, or augmentation list ending in an encoder.

    Returns:
        Frozen :class:`Schema` with one :class:`ColumnSchema` per input
        column and any inference warnings in ``schema.warnings``.

    Raises:
        TypeError: If ``columns`` is not a mapping or holds an invalid spec.
        UnknownNameError: If a string spec names no role, modality, or
            encoder.
        ValueError: If a column in ``columns`` is missing or duplicated in
            ``X``, an override conflicts with its column's dtype, or an
            undeclared column holds ambiguous axes, path objects, or mixed item
            types.
    """
    frame = as_frame(X)
    overrides: dict[tuple[bool, Hashable], tuple[Hashable, Any]] = {}
    if columns is not None:
        if not isinstance(columns, Mapping):
            raise TypeError(
                "columns must map a column to a role, modality, encoder name"
                f" or encoder; got {type(columns).__name__}"
            )
        for col, spec in columns.items():
            try:
                loc = frame.columns.get_loc(col)
            except (KeyError, TypeError):
                raise ValueError(
                    f"columns names {col!r}, which is not a column of X"
                ) from None
            if not isinstance(loc, int):
                raise ValueError(f"X has several columns named {col!r}")
            overrides[column_key(frame.columns[loc])] = (col, spec)

    records: list[ColumnSchema] = []
    notices: list[str] = []
    for position, name in enumerate(frame.columns):
        key = column_key(name)
        series = frame.iloc[:, position]
        if key in overrides:
            declared_name, spec = overrides[key]
            _, role, enc_label = resolve_column_spec(
                declared_name, spec, series
            )
            records.append(
                ColumnSchema(
                    name=name,
                    role=role,
                    declared=True,
                    dropped=False,
                    encoder=enc_label,
                )
            )
            continue
        dtype = series.dtype
        if (
            pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_numeric_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_datetime64_any_dtype(dtype)
            or pd.api.types.is_timedelta64_dtype(dtype)
        ):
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
        role_i, enc_i, notice = _infer_object_column(name, series)
        if notice is not None:
            notices.append(notice)
        records.append(
            ColumnSchema(
                name=name,
                role=role_i,
                declared=False,
                dropped=False,
                encoder=enc_i,
            )
        )
    return Schema(columns=tuple(records), warnings=tuple(notices))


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
    *,
    declared_columns: frozenset[tuple[bool, Hashable]] | None = None,
    declared_roles: Mapping[tuple[bool, Hashable], str] | None = None,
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
        warnings: Inference warnings collected during ``fit``.

    Returns:
        Frozen :class:`Schema` with per-column roles, declaration flags,
        drop markers, encoders, output column mappings, and warnings.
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
            declared = (
                key in declared_columns
                if declared_columns is not None
                else True
            )
            dropped = False
            enc_label: str | None = encoder_name(encoder)
        elif table_dropped:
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
            dropped = True
            enc_label = None
        else:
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
    return Schema(columns=tuple(records), warnings=tuple(warnings))
