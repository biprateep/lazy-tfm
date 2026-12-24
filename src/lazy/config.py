# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Portable RFC 8259 JSON configuration export for unfitted estimators.

:func:`to_config` converts an estimator's constructor parameters into a plain,
JSON-safe dictionary tagged with ``schema_version``, ``lazy_version``, and
:func:`from_config` reconstructs an unfitted estimator using a static allowlist
of concrete public :mod:`lazy` and scikit-learn estimators and concrete public
:mod:`sklearn.model_selection` CV splitters without dynamic imports.

Fitted state, context rows, weights, callables, kernel objects, RNG
instances, and ``joblib.Memory`` objects are never exported. Non-finite floats
(``NaN``, ``inf``, ``-inf``) are encoded with a tagged object so strict RFC
8259 JSON (``allow_nan=False``) round-trips them cleanly; ``Grid`` edges must
remain finite. Local ``cache`` and ``memory`` paths are refused unless
``include_paths=True``.

Typical usage example::

    import json
    import lazy

    cfg = lazy.to_config(model)
    with open("model_config.json", "w", encoding="utf-8") as handle:
        json.dump(cfg, handle, allow_nan=False)
    with open("model_config.json", encoding="utf-8") as handle:
        restored = lazy.from_config(json.load(handle))
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import functools
import inspect
import math
import os
import re
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn import base as sklearn_base

from lazy import _validation
from lazy import grid as grid_lib
from lazy.encoders import _adaptive
from lazy.encoders import _training
from lazy.encoders import tabularizer

__all__ = [
    "SCHEMA_VERSION",
    "from_config",
    "to_config",
]

SCHEMA_VERSION = 1
"""Current version of the configuration JSON envelope."""

_TYPE_TAG = "__lazy_type__"
_PATH_PARAMS = frozenset({"cache", "memory"})
_ENVELOPE_KEYS = frozenset(
    {"schema_version", "lazy_version", "sklearn_version", "estimator"}
)
_ESTIMATOR_KEYS = frozenset({"class", "params"})
_TAGGED_ESTIMATOR_KEYS = frozenset({_TYPE_TAG, "class", "params"})
_CV_SPLITTER_KEYS = frozenset({_TYPE_TAG, "class", "params"})
_TUPLE_KEYS = frozenset({_TYPE_TAG, "items"})
_FLOAT_KEYS = frozenset({_TYPE_TAG, "value"})
_GRID_KEYS = frozenset({_TYPE_TAG, "edges", "normalization"})
_TIMEDELTA_KEYS = frozenset({_TYPE_TAG, "value"})
_NDARRAY_KEYS = frozenset({_TYPE_TAG, "dtype", "shape", "values"})
_DTYPE_KEYS = frozenset({_TYPE_TAG, "name"})
_MAPPING_KEYS = frozenset({_TYPE_TAG, "entries"})
_NONFINITE_FLOATS: dict[str, float] = {
    "nan": math.nan,
    "inf": math.inf,
    "-inf": -math.inf,
}
_SOURCE_FIELDS = tuple(f.name for f in dataclasses.fields(tabularizer.Source))
_SOURCE_KEYS = frozenset({_TYPE_TAG, *_SOURCE_FIELDS})
_SUPERVISED_FIELDS = tuple(
    f.name for f in dataclasses.fields(_training.Supervised)
)
_SUPERVISED_KEYS = frozenset({_TYPE_TAG, *_SUPERVISED_FIELDS})
_SCALAR_DTYPE_CLASSES: dict[str, type[Any]] = {
    "bool": np.bool_,
    "int8": np.int8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "uint8": np.uint8,
    "uint16": np.uint16,
    "uint32": np.uint32,
    "uint64": np.uint64,
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
}
_SCALAR_DTYPE_NAMES: dict[type[Any], str] = {
    cls: name for name, cls in _SCALAR_DTYPE_CLASSES.items()
}
_UNICODE_DTYPE_RE = re.compile(r"^[<>=]?U([0-9]+)$")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _collect_estimators(
    module: Any,
    by_path: dict[str, type[sklearn_base.BaseEstimator]],
    paths_by_class: dict[type[sklearn_base.BaseEstimator], list[str]],
) -> None:
    """Adds concrete public ``BaseEstimator`` subclasses owned by ``module``."""
    mod_name = module.__name__
    mod_prefix = f"{mod_name}."
    names = getattr(module, "__all__", None)
    if names is not None:
        candidates = (
            (name, getattr(module, name, None))
            for name in names
            if not name.startswith("_")
        )
    else:
        candidates = (
            (name, obj)
            for name, obj in inspect.getmembers(module, inspect.isclass)
            if not name.startswith("_")
        )
    for name, obj in candidates:
        if not inspect.isclass(obj):
            continue
        if not issubclass(obj, sklearn_base.BaseEstimator):
            continue
        if obj is sklearn_base.BaseEstimator or inspect.isabstract(obj):
            continue
        owner = obj.__module__
        if owner != mod_name and not owner.startswith(mod_prefix):
            continue
        public_path = f"{mod_name}.{name}"
        by_path[public_path] = obj
        paths_by_class.setdefault(obj, []).append(public_path)


@functools.cache
def _registry() -> tuple[
    dict[str, type[sklearn_base.BaseEstimator]],
    dict[type[sklearn_base.BaseEstimator], str],
]:
    """Builds public allowlist and canonical path maps without dynamic imports.

    Imports the public :mod:`lazy` and scikit-learn estimator modules
    explicitly rather than calling :func:`sklearn.utils.all_estimators`, which
    walks ``sklearn.externals.array_api_compat.torch`` and eagerly imports
    ``torch``.
    """
    # Deferred so importing lazy stays fast and avoids loading all of sklearn
    # until config serialization or deserialization is requested.
    from sklearn import calibration as sk_calibration  # noqa: PLC0415
    from sklearn import cluster as sk_cluster  # noqa: PLC0415
    from sklearn import compose as sk_compose  # noqa: PLC0415
    from sklearn import covariance as sk_covariance  # noqa: PLC0415
    from sklearn import cross_decomposition as sk_xdecomp  # noqa: PLC0415
    from sklearn import decomposition as sk_decomposition  # noqa: PLC0415
    from sklearn import discriminant_analysis as sk_da  # noqa: PLC0415
    from sklearn import dummy as sk_dummy  # noqa: PLC0415
    from sklearn import ensemble as sk_ensemble  # noqa: PLC0415
    from sklearn import feature_extraction as sk_fe  # noqa: PLC0415
    from sklearn import feature_selection as sk_fs  # noqa: PLC0415
    from sklearn import frozen as sk_frozen  # noqa: PLC0415
    from sklearn import gaussian_process as sk_gp  # noqa: PLC0415
    from sklearn import impute as sk_impute  # noqa: PLC0415
    from sklearn import isotonic as sk_isotonic  # noqa: PLC0415
    from sklearn import kernel_approximation as sk_ka  # noqa: PLC0415
    from sklearn import kernel_ridge as sk_kr  # noqa: PLC0415
    from sklearn import linear_model as sk_linear  # noqa: PLC0415
    from sklearn import manifold as sk_manifold  # noqa: PLC0415
    from sklearn import mixture as sk_mixture  # noqa: PLC0415
    from sklearn import model_selection as sk_ms  # noqa: PLC0415
    from sklearn import multiclass as sk_multiclass  # noqa: PLC0415
    from sklearn import multioutput as sk_multioutput  # noqa: PLC0415
    from sklearn import naive_bayes as sk_nb  # noqa: PLC0415
    from sklearn import neighbors as sk_neighbors  # noqa: PLC0415
    from sklearn import neural_network as sk_nn  # noqa: PLC0415
    from sklearn import pipeline as sk_pipeline  # noqa: PLC0415
    from sklearn import preprocessing as sk_preprocessing  # noqa: PLC0415
    from sklearn import random_projection as sk_rp  # noqa: PLC0415
    from sklearn import semi_supervised as sk_semi  # noqa: PLC0415
    from sklearn import svm as sk_svm  # noqa: PLC0415
    from sklearn import tree as sk_tree  # noqa: PLC0415
    from sklearn.feature_extraction import image as sk_fe_image  # noqa: PLC0415
    from sklearn.feature_extraction import text as sk_fe_text  # noqa: PLC0415

    import lazy  # noqa: PLC0415
    from lazy import augment  # noqa: PLC0415
    from lazy import calibration  # noqa: PLC0415
    from lazy import encoders  # noqa: PLC0415
    from lazy import image  # noqa: PLC0415
    from lazy import models  # noqa: PLC0415
    from lazy import pipeline  # noqa: PLC0415
    from lazy import spectrum  # noqa: PLC0415
    from lazy import text  # noqa: PLC0415
    from lazy import time as lazy_time  # noqa: PLC0415

    by_path: dict[str, type[sklearn_base.BaseEstimator]] = {}
    paths_by_class: dict[type[sklearn_base.BaseEstimator], list[str]] = {}
    lazy_modules = (
        lazy,
        augment,
        calibration,
        encoders,
        image,
        models,
        pipeline,
        spectrum,
        text,
        lazy_time,
    )
    for mod in lazy_modules:
        _collect_estimators(mod, by_path, paths_by_class)

    sklearn_modules = (
        sk_calibration,
        sk_cluster,
        sk_compose,
        sk_covariance,
        sk_xdecomp,
        sk_decomposition,
        sk_da,
        sk_dummy,
        sk_ensemble,
        sk_fe,
        sk_fe_image,
        sk_fe_text,
        sk_fs,
        sk_frozen,
        sk_gp,
        sk_impute,
        sk_isotonic,
        sk_ka,
        sk_kr,
        sk_linear,
        sk_manifold,
        sk_mixture,
        sk_ms,
        sk_multiclass,
        sk_multioutput,
        sk_nb,
        sk_neighbors,
        sk_nn,
        sk_pipeline,
        sk_preprocessing,
        sk_rp,
        sk_semi,
        sk_svm,
        sk_tree,
    )
    for mod in sklearn_modules:
        _collect_estimators(mod, by_path, paths_by_class)

    canonical = {
        cls: min(paths, key=lambda path: (path.count("."), path))
        for cls, paths in paths_by_class.items()
    }
    return by_path, canonical


def _allowlist() -> dict[str, type[sklearn_base.BaseEstimator]]:
    """Returns the static mapping from public class path to estimator class."""
    return _registry()[0]


def _canonical_paths() -> dict[type[sklearn_base.BaseEstimator], str]:
    """Returns the canonical shortest public path for each allowed class."""
    return _registry()[1]


@functools.cache
def _splitter_registry() -> tuple[
    dict[str, type[Any]],
    dict[type[Any], str],
    dict[type[Any], tuple[str, ...]],
    frozenset[type[Any]],
]:
    """Builds the static allowlist of concrete public CV splitters."""
    # Deferred so importing lazy stays fast and avoids loading model_selection
    # until a CV splitter is serialized or deserialized.
    from sklearn import model_selection as sk_ms  # noqa: PLC0415

    specs: tuple[tuple[str, type[Any], tuple[str, ...]], ...] = (
        ("KFold", sk_ms.KFold, ("n_splits", "shuffle", "random_state")),
        (
            "StratifiedKFold",
            sk_ms.StratifiedKFold,
            ("n_splits", "shuffle", "random_state"),
        ),
        (
            "GroupKFold",
            sk_ms.GroupKFold,
            ("n_splits", "shuffle", "random_state"),
        ),
        (
            "StratifiedGroupKFold",
            sk_ms.StratifiedGroupKFold,
            ("n_splits", "shuffle", "random_state"),
        ),
        (
            "TimeSeriesSplit",
            sk_ms.TimeSeriesSplit,
            ("n_splits", "max_train_size", "test_size", "gap"),
        ),
        ("PredefinedSplit", sk_ms.PredefinedSplit, ("test_fold",)),
        ("LeaveOneOut", sk_ms.LeaveOneOut, ()),
        ("LeavePOut", sk_ms.LeavePOut, ("p",)),
        ("LeaveOneGroupOut", sk_ms.LeaveOneGroupOut, ()),
        ("LeavePGroupsOut", sk_ms.LeavePGroupsOut, ("n_groups",)),
        (
            "ShuffleSplit",
            sk_ms.ShuffleSplit,
            ("n_splits", "test_size", "train_size", "random_state"),
        ),
        (
            "GroupShuffleSplit",
            sk_ms.GroupShuffleSplit,
            ("n_splits", "test_size", "train_size", "random_state"),
        ),
        (
            "StratifiedShuffleSplit",
            sk_ms.StratifiedShuffleSplit,
            ("n_splits", "test_size", "train_size", "random_state"),
        ),
        (
            "RepeatedKFold",
            sk_ms.RepeatedKFold,
            ("n_splits", "n_repeats", "random_state"),
        ),
        (
            "RepeatedStratifiedKFold",
            sk_ms.RepeatedStratifiedKFold,
            ("n_splits", "n_repeats", "random_state"),
        ),
    )
    by_path: dict[str, type[Any]] = {}
    canonical: dict[type[Any], str] = {}
    params_by_class: dict[type[Any], tuple[str, ...]] = {}
    for name, cls, param_names in specs:
        public_path = f"sklearn.model_selection.{name}"
        by_path[public_path] = cls
        canonical[cls] = public_path
        params_by_class[cls] = param_names
    repeated_classes = frozenset(
        {sk_ms.RepeatedKFold, sk_ms.RepeatedStratifiedKFold}
    )
    return by_path, canonical, params_by_class, repeated_classes


def _splitter_allowlist() -> dict[str, type[Any]]:
    """Returns the static mapping from public path to CV splitter class."""
    return _splitter_registry()[0]


def _splitter_canonical_paths() -> dict[type[Any], str]:
    """Returns the canonical public path for each allowlisted CV splitter."""
    return _splitter_registry()[1]


def _is_torch_module(value: object) -> bool:
    """Whether ``value`` is a ``torch.nn.Module`` without importing torch."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        nn_mod = getattr(torch_mod, "nn", None)
        module_cls = getattr(nn_mod, "Module", None)
        if isinstance(module_cls, type) and isinstance(value, module_cls):
            return True
    return _adaptive.is_module(value)


def _child_key_path(path: str, key: object) -> str:
    """Formats a dotted or bracketed parameter path for a mapping entry."""
    if isinstance(key, str) and _IDENT_RE.match(key):
        return f"{path}.{key}"
    return f"{path}[{key!r}]"


def _encode_float_scalar(value: float) -> float | dict[str, str]:
    """Encodes a Python float, tagging non-finite values for RFC 8259 JSON."""
    if math.isnan(value):
        return {_TYPE_TAG: "float", "value": "nan"}
    if math.isinf(value):
        return {_TYPE_TAG: "float", "value": "inf" if value > 0 else "-inf"}
    return value


def _encode_ndarray_floats(values: Any) -> Any:
    """Recursively tags non-finite floats inside ``ndarray.tolist()`` output."""
    if isinstance(values, list):
        return [_encode_ndarray_floats(item) for item in values]
    if isinstance(values, float):
        return _encode_float_scalar(values)
    return values


def _encode_ndarray(value: np.ndarray[Any, Any], path: str) -> dict[str, Any]:
    """Encodes a numeric, boolean, or Unicode NumPy array as tagged JSON.

    Args:
        value: Array of any shape with a supported scalar dtype.
        path: Full parameter path for error reporting.

    Returns:
        Tagged dictionary holding ``dtype``, ``shape``, and nested ``values``.
        Non-finite entries in floating-point arrays are encoded using the
        ``"float"`` tag.

    Raises:
        TypeError: If ``value`` has a structured, object, complex, bytes, or
            other unsupported dtype.
    """
    dt = value.dtype
    if dt.names is not None or dt.subdtype is not None:
        raise TypeError(
            f"{path}: ndarray dtype {dt!r} is not supported in config JSON"
        )
    if dt.kind == "f" and dt.name in _SCALAR_DTYPE_CLASSES:
        dtype_name = dt.name
        encoded_values: Any = _encode_ndarray_floats(value.tolist())
    elif dt.kind in ("b", "i", "u") and dt.name in _SCALAR_DTYPE_CLASSES:
        dtype_name = dt.name
        encoded_values = value.tolist()
    elif dt.kind == "U":
        dtype_name = f"U{dt.itemsize // 4}"
        encoded_values = value.tolist()
    else:
        raise TypeError(
            f"{path}: ndarray dtype {dt!r} is not supported in config JSON"
        )
    return {
        _TYPE_TAG: "ndarray",
        "dtype": dtype_name,
        "shape": [int(dim) for dim in value.shape],
        "values": encoded_values,
    }


def _encode_estimator(
    estimator: sklearn_base.BaseEstimator,
    path: str,
    *,
    include_paths: bool,
    seen: set[int],
    tagged: bool,
) -> dict[str, Any]:
    """Encodes an allowlisted estimator's unfitted constructor parameters."""
    cls = type(estimator)
    class_name = _canonical_paths().get(cls)
    if class_name is None:
        fallback = f"{cls.__module__}.{cls.__qualname__}"
        raise ValueError(
            f"{path}: estimator class {fallback!r} is not in the static "
            "estimator allowlist"
        )
    obj_id = id(estimator)
    if obj_id in seen:
        raise ValueError(f"{path}: cyclic reference detected during export")
    seen.add(obj_id)
    try:
        raw_params = estimator.get_params(deep=False)
        params_path = f"{path}.params"
        encoded_params = {
            name: _encode_value(
                val,
                _child_key_path(params_path, name),
                include_paths=include_paths,
                seen=seen,
                param_name=name,
            )
            for name, val in raw_params.items()
        }
    finally:
        seen.remove(obj_id)
    payload: dict[str, Any] = {"class": class_name, "params": encoded_params}
    if tagged:
        return {_TYPE_TAG: "estimator", **payload}
    return payload


def _encode_splitter(
    splitter: Any,
    class_name: str,
    path: str,
    *,
    include_paths: bool,
    seen: set[int],
) -> dict[str, Any]:
    """Encodes an allowlisted scikit-learn CV splitter by parameter name."""
    _, _, params_by_class, repeated_classes = _splitter_registry()
    cls = type(splitter)
    obj_id = id(splitter)
    if obj_id in seen:
        raise ValueError(f"{path}: cyclic reference detected during export")
    seen.add(obj_id)
    try:
        is_repeated = cls in repeated_classes
        params_path = f"{path}.params"
        encoded_params: dict[str, Any] = {}
        for name in params_by_class[cls]:
            raw_val = (
                splitter.cvargs[name]
                if is_repeated and name in splitter.cvargs
                else getattr(splitter, name)
            )
            encoded_params[name] = _encode_value(
                raw_val,
                _child_key_path(params_path, name),
                include_paths=include_paths,
                seen=seen,
                param_name=name,
            )
    finally:
        seen.remove(obj_id)
    return {
        _TYPE_TAG: "cv_splitter",
        "class": class_name,
        "params": encoded_params,
    }


def _encode_value(
    value: Any,
    path: str,
    *,
    include_paths: bool,
    seen: set[int],
    param_name: str | None = None,
) -> Any:
    """Recursively converts a constructor parameter value to strict JSON."""
    if param_name in _PATH_PARAMS:
        if isinstance(value, os.PathLike):
            raw_path = os.fspath(value)
            if not isinstance(raw_path, str):
                raise TypeError(
                    f"{path}: path-like value must resolve to str, got "
                    f"{type(raw_path).__name__}"
                )
            if not include_paths:
                raise ValueError(
                    f"{path}: local path {raw_path!r} is omitted when "
                    "include_paths=False; pass include_paths=True to export it"
                )
            return raw_path
        if isinstance(value, str) and value != "":
            if not include_paths:
                raise ValueError(
                    f"{path}: local path {value!r} is omitted when "
                    "include_paths=False; pass include_paths=True to export it"
                )
            return value

    if (
        param_name == "validation"
        and _validation._is_seq(value)  # noqa: SLF001 - shared validation contract.
        and not isinstance(
            value, (np.ndarray, pd.Series, pd.Index, pd.DataFrame)
        )
        and len(value) == 2
        and (
            _validation._is_separate(value[0], value[1])  # noqa: SLF001 - shared validation contract.
            or (
                _validation._is_seq(value[0])  # noqa: SLF001 - shared validation contract.
                and not isinstance(
                    value[0], (np.ndarray, pd.Series, pd.Index, pd.DataFrame)
                )
                and bool(value[0])
                and all(
                    _validation._is_seq(r) or isinstance(r, np.ndarray)  # noqa: SLF001 - shared validation contract.
                    for r in value[0]
                )
                and _validation._is_seq(value[1])  # noqa: SLF001 - shared validation contract.
                and not isinstance(
                    value[1], (np.ndarray, pd.Series, pd.Index, pd.DataFrame)
                )
                and all(isinstance(v, str) for v in value[1])
            )
        )
    ):
        raise ValueError(
            f"{path}: separate (X_val, y_val) validation data is not "
            "serializable to config JSON"
        )

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return _encode_float_scalar(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return _encode_float_scalar(float(value))
    if isinstance(value, joblib.Memory):
        raise TypeError(
            f"{path}: joblib.Memory is not serializable to portable config "
            "JSON; use None or a path string with include_paths=True"
        )
    if _is_torch_module(value):
        raise TypeError(
            f"{path}: torch.nn.Module ({type(value).__name__}) is not "
            "serializable to config JSON"
        )
    if isinstance(value, (np.random.Generator, np.random.RandomState)):
        raise TypeError(
            f"{path}: RNG instance ({type(value).__name__}) is not "
            "serializable to config JSON; pass an integer seed instead"
        )
    if isinstance(value, os.PathLike):
        raise ValueError(
            f"{path}: local path {os.fspath(value)!r} is not allowed under "
            "this parameter"
        )
    if isinstance(value, grid_lib.Grid):
        if not np.isfinite(value.edges).all():
            raise ValueError(
                f"{path}: Grid edges must be finite for RFC 8259 JSON"
            )
        return {
            _TYPE_TAG: "grid",
            "edges": [float(edge) for edge in value.edges],
            "normalization": value.normalization,
        }
    if isinstance(value, pd.Timedelta):
        if bool(pd.isna(value)):
            raise ValueError(
                f"{path}: NaT timedelta is not valid RFC 8259 JSON"
            )
        return {_TYPE_TAG: "timedelta", "value": value.isoformat()}
    if isinstance(value, np.ndarray):
        return _encode_ndarray(value, path)
    if isinstance(value, sklearn_base.BaseEstimator):
        return _encode_estimator(
            value,
            path,
            include_paths=include_paths,
            seen=seen,
            tagged=True,
        )
    if isinstance(value, tabularizer.Source):
        return _encode_dataclass(
            value,
            "source",
            _SOURCE_FIELDS,
            path,
            include_paths=include_paths,
            seen=seen,
        )
    if isinstance(value, _training.Supervised):
        return _encode_dataclass(
            value,
            "supervised",
            _SUPERVISED_FIELDS,
            path,
            include_paths=include_paths,
            seen=seen,
        )
    value_cls = type(value)
    if value_cls.__module__.startswith("sklearn.model_selection"):
        splitter_path = _splitter_canonical_paths().get(value_cls)
        if splitter_path is not None:
            return _encode_splitter(
                value,
                splitter_path,
                path,
                include_paths=include_paths,
                seen=seen,
            )
    if isinstance(value, type) and value in _SCALAR_DTYPE_NAMES:
        return {_TYPE_TAG: "dtype", "name": _SCALAR_DTYPE_NAMES[value]}
    if callable(value):
        kind = "class" if isinstance(value, type) else "callable"
        raise TypeError(
            f"{path}: {kind} {value!r} is not serializable to config JSON"
        )
    if isinstance(value, list):
        return _encode_sequence(
            value, path, include_paths=include_paths, seen=seen, as_tuple=False
        )
    if isinstance(value, tuple):
        return _encode_sequence(
            value, path, include_paths=include_paths, seen=seen, as_tuple=True
        )
    if isinstance(value, Mapping):
        return _encode_mapping(
            value, path, include_paths=include_paths, seen=seen
        )
    raise TypeError(
        f"{path}: unsupported type {type(value).__name__} is not serializable "
        "to config JSON"
    )


def _encode_dataclass(
    value: Any,
    tag: str,
    fields: tuple[str, ...],
    path: str,
    *,
    include_paths: bool,
    seen: set[int],
) -> dict[str, Any]:
    """Encodes a frozen configuration dataclass under ``tag``."""
    obj_id = id(value)
    if obj_id in seen:
        raise ValueError(f"{path}: cyclic reference detected during export")
    seen.add(obj_id)
    try:
        encoded: dict[str, Any] = {_TYPE_TAG: tag}
        for name in fields:
            encoded[name] = _encode_value(
                getattr(value, name),
                f"{path}.{name}",
                include_paths=include_paths,
                seen=seen,
            )
        return encoded
    finally:
        seen.remove(obj_id)


def _encode_sequence(
    value: list[Any] | tuple[Any, ...],
    path: str,
    *,
    include_paths: bool,
    seen: set[int],
    as_tuple: bool,
) -> list[Any] | dict[str, Any]:
    """Encodes a list or tuple while preserving tuple identity."""
    obj_id = id(value)
    if obj_id in seen:
        raise ValueError(f"{path}: cyclic reference detected during export")
    seen.add(obj_id)
    try:
        items = [
            _encode_value(
                item,
                f"{path}[{index}]",
                include_paths=include_paths,
                seen=seen,
            )
            for index, item in enumerate(value)
        ]
    finally:
        seen.remove(obj_id)
    if as_tuple:
        return {_TYPE_TAG: "tuple", "items": items}
    return items


def _encode_mapping(
    value: Mapping[Any, Any],
    path: str,
    *,
    include_paths: bool,
    seen: set[int],
) -> dict[str, Any]:
    """Encodes a mapping, tagging non-string or reserved-tag keys."""
    obj_id = id(value)
    if obj_id in seen:
        raise ValueError(f"{path}: cyclic reference detected during export")
    seen.add(obj_id)
    try:
        needs_tag = any(
            not isinstance(key, str) or key == _TYPE_TAG for key in value
        )
        if needs_tag:
            entries = [
                [
                    _encode_value(
                        key,
                        f"{path}[{key!r}].<key>",
                        include_paths=include_paths,
                        seen=seen,
                    ),
                    _encode_value(
                        val,
                        _child_key_path(path, key),
                        include_paths=include_paths,
                        seen=seen,
                    ),
                ]
                for key, val in value.items()
            ]
            return {_TYPE_TAG: "mapping", "entries": entries}
        return {
            str(key): _encode_value(
                val,
                _child_key_path(path, key),
                include_paths=include_paths,
                seen=seen,
            )
            for key, val in value.items()
        }
    finally:
        seen.remove(obj_id)


def _require_exact_keys(
    mapping: Mapping[Any, Any], expected: frozenset[str], path: str
) -> None:
    """Validates that ``mapping`` has exactly the keys in ``expected``."""
    actual = set(mapping)
    missing = sorted(expected - actual, key=repr)
    extra = sorted(actual - expected, key=repr)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing {missing}")
        if extra:
            parts.append(f"unexpected {extra}")
        raise ValueError(
            f"{path}: malformed config object ({', '.join(parts)})"
        )


def _decode_nonfinite_float(payload: Mapping[Any, Any], path: str) -> float:
    """Decodes a tagged non-finite float (``nan``, ``inf``, or ``-inf``)."""
    _require_exact_keys(payload, _FLOAT_KEYS, path)
    raw = payload["value"]
    if not isinstance(raw, str) or raw not in _NONFINITE_FLOATS:
        raise ValueError(
            f"{path}.value: expected one of {sorted(_NONFINITE_FLOATS)}, "
            f"got {raw!r}"
        )
    return _NONFINITE_FLOATS[raw]


def _decode_ndarray_values(
    values: Any, shape: tuple[int, ...], kind: str, path: str
) -> Any:
    """Validates nested JSON ``values`` and decodes tagged non-finite floats."""
    if not shape:
        if kind == "f":
            if isinstance(values, Mapping) and _TYPE_TAG in values:
                tag = values[_TYPE_TAG]
                if tag != "float":
                    raise ValueError(
                        f"{path}: unexpected {_TYPE_TAG!r} tag {tag!r} in "
                        "float ndarray"
                    )
                return _decode_nonfinite_float(values, path)
            if isinstance(values, (int, float)) and not isinstance(
                values, bool
            ):
                if not math.isfinite(float(values)):
                    raise ValueError(
                        f"{path}: non-finite float {values!r} is not valid "
                        "RFC 8259 JSON"
                    )
                return values
            raise ValueError(
                f"{path}: ndarray element {values!r} does not match dtype kind "
                f"{kind!r}"
            )
        if kind == "b":
            valid = isinstance(values, bool)
        elif kind in ("i", "u"):
            valid = isinstance(values, int) and not isinstance(values, bool)
        else:
            valid = isinstance(values, str)
        if not valid:
            raise ValueError(
                f"{path}: ndarray element {values!r} does not match dtype kind "
                f"{kind!r}"
            )
        return values
    if not isinstance(values, list):
        raise ValueError(
            f"{path}: expected list for ndarray axis of length {shape[0]}, "
            f"got {type(values).__name__}"
        )
    if len(values) != shape[0]:
        raise ValueError(
            f"{path}: ndarray axis length {len(values)} does not match "
            f"shape {shape}"
        )
    rest = shape[1:]
    return [
        _decode_ndarray_values(item, rest, kind, f"{path}[{index}]")
        for index, item in enumerate(values)
    ]


def _decode_ndarray(
    payload: Mapping[Any, Any], path: str
) -> np.ndarray[Any, Any]:
    """Decodes a tagged NumPy array with strict dtype and shape validation."""
    _require_exact_keys(payload, _NDARRAY_KEYS, path)
    dtype_name = payload["dtype"]
    if not isinstance(dtype_name, str):
        raise ValueError(f"{path}.dtype: expected str")
    unicode_match = _UNICODE_DTYPE_RE.match(dtype_name)
    if dtype_name in _SCALAR_DTYPE_CLASSES:
        dt = np.dtype(_SCALAR_DTYPE_CLASSES[dtype_name])
    elif unicode_match is not None:
        dt = np.dtype(f"U{unicode_match.group(1)}")
    else:
        raise ValueError(
            f"{path}.dtype: unsupported ndarray dtype {dtype_name!r}"
        )
    raw_shape = payload["shape"]
    if not isinstance(raw_shape, list) or not all(
        isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0
        for dim in raw_shape
    ):
        raise ValueError(
            f"{path}.shape: expected list of non-negative integers"
        )
    shape = tuple(raw_shape)
    decoded_values = _decode_ndarray_values(
        payload["values"], shape, dt.kind, f"{path}.values"
    )
    if 0 in shape:
        return np.empty(shape, dtype=dt)
    arr = np.asarray(decoded_values, dtype=dt)
    if arr.shape != shape:
        raise ValueError(
            f"{path}.values: decoded shape {arr.shape} does not match {shape}"
        )
    return arr


def _decode_grid(payload: Mapping[Any, Any], path: str) -> grid_lib.Grid:
    """Decodes a tagged :class:`lazy.grid.Grid`."""
    _require_exact_keys(payload, _GRID_KEYS, path)
    raw_edges = payload["edges"]
    if not isinstance(raw_edges, list):
        raise ValueError(f"{path}.edges: expected list of finite numbers")
    edges: list[float] = []
    for index, edge in enumerate(raw_edges):
        if (
            not isinstance(edge, (int, float))
            or isinstance(edge, bool)
            or not math.isfinite(float(edge))
        ):
            raise ValueError(
                f"{path}.edges[{index}]: expected finite real number, got "
                f"{edge!r}"
            )
        edges.append(float(edge))
    normalization = payload["normalization"]
    if not isinstance(normalization, str):
        raise ValueError(f"{path}.normalization: expected str")
    try:
        return grid_lib.Grid(
            np.asarray(edges, dtype=np.float64),
            normalization=normalization,  # type: ignore[arg-type]
        )
    except ValueError as err:
        raise ValueError(f"{path}: invalid Grid: {err}") from err


def _decode_timedelta(payload: Mapping[Any, Any], path: str) -> pd.Timedelta:
    """Decodes a tagged :class:`pandas.Timedelta`."""
    _require_exact_keys(payload, _TIMEDELTA_KEYS, path)
    raw_value = payload["value"]
    if not isinstance(raw_value, str) or not raw_value:
        raise ValueError(f"{path}.value: expected non-empty ISO duration str")
    try:
        parsed = pd.Timedelta(raw_value)
    except ValueError as err:
        raise ValueError(
            f"{path}.value: invalid timedelta {raw_value!r}: {err}"
        ) from err
    if bool(pd.isna(parsed)):
        raise ValueError(f"{path}.value: NaT timedelta is not valid JSON")
    return parsed


def _decode_source(
    payload: Mapping[Any, Any],
    path: str,
    allowlist: Mapping[str, type[sklearn_base.BaseEstimator]],
    version_note: str = "",
) -> tabularizer.Source:
    """Decodes a tagged :class:`lazy.encoders.Source`."""
    _require_exact_keys(payload, _SOURCE_KEYS, path)
    kwargs = {
        name: _decode_value(
            payload[name], f"{path}.{name}", allowlist, version_note
        )
        for name in _SOURCE_FIELDS
    }
    try:
        return tabularizer.Source(**kwargs)
    except (TypeError, ValueError) as err:
        raise type(err)(f"{path}: invalid Source: {err}") from err


def _decode_supervised(
    payload: Mapping[Any, Any],
    path: str,
    allowlist: Mapping[str, type[sklearn_base.BaseEstimator]],
    version_note: str = "",
) -> _training.Supervised:
    """Decodes a tagged :class:`lazy.encoders.Supervised`."""
    _require_exact_keys(payload, _SUPERVISED_KEYS, path)
    kwargs = {
        name: _decode_value(
            payload[name], f"{path}.{name}", allowlist, version_note
        )
        for name in _SUPERVISED_FIELDS
    }
    try:
        return _training.Supervised(**kwargs)
    except (TypeError, ValueError) as err:
        raise type(err)(f"{path}: invalid Supervised: {err}") from err


def _decode_mapping(
    payload: Mapping[Any, Any],
    path: str,
    allowlist: Mapping[str, type[sklearn_base.BaseEstimator]],
    version_note: str = "",
) -> dict[Any, Any]:
    """Decodes a tagged mapping with arbitrary hashable keys."""
    _require_exact_keys(payload, _MAPPING_KEYS, path)
    entries = payload["entries"]
    if not isinstance(entries, list):
        raise ValueError(f"{path}.entries: expected list of [key, value] pairs")
    result: dict[Any, Any] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError(
                f"{path}.entries[{index}]: expected [key, value] list of "
                "length 2"
            )
        key = _decode_value(
            entry[0], f"{path}.entries[{index}][0]", allowlist, version_note
        )
        val = _decode_value(
            entry[1], f"{path}.entries[{index}][1]", allowlist, version_note
        )
        try:
            hash(key)
        except TypeError as err:
            raise ValueError(
                f"{path}.entries[{index}][0]: mapping key of type "
                f"{type(key).__name__} is not hashable"
            ) from err
        if key in result:
            raise ValueError(
                f"{path}.entries[{index}][0]: duplicate mapping key {key!r}"
            )
        result[key] = val
    return result


def _decode_estimator(
    payload: Any,
    path: str,
    allowlist: Mapping[str, type[sklearn_base.BaseEstimator]],
    *,
    tagged: bool,
    version_note: str = "",
) -> sklearn_base.BaseEstimator:
    """Decodes an estimator strictly through the static ``allowlist``."""
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"{path}: expected mapping for estimator, got "
            f"{type(payload).__name__}"
        )
    expected = _TAGGED_ESTIMATOR_KEYS if tagged else _ESTIMATOR_KEYS
    _require_exact_keys(payload, expected, path)
    class_name = payload["class"]
    if not isinstance(class_name, str):
        raise ValueError(f"{path}.class: expected str")
    cls = allowlist.get(class_name)
    if cls is None:
        raise ValueError(
            f"{path}.class: {class_name!r} is not in the static estimator "
            "allowlist"
        )
    raw_params = payload["params"]
    if not isinstance(raw_params, Mapping):
        raise ValueError(f"{path}.params: expected mapping")
    params_path = f"{path}.params"
    decoded_params: dict[str, Any] = {}
    for name, val in raw_params.items():
        if not isinstance(name, str):
            raise ValueError(
                f"{params_path}: parameter name must be str, got "
                f"{type(name).__name__}"
            )
        decoded_params[name] = _decode_value(
            val, _child_key_path(params_path, name), allowlist, version_note
        )
    try:
        return cls(**decoded_params)
    except (TypeError, ValueError) as err:
        raise type(err)(
            f"{path}: failed to construct {class_name}: {err}{version_note}"
        ) from err


def _decode_splitter(
    payload: Mapping[Any, Any],
    path: str,
    allowlist: Mapping[str, type[sklearn_base.BaseEstimator]],
    version_note: str = "",
) -> Any:
    """Decodes a tagged CV splitter strictly through the static allowlist."""
    _require_exact_keys(payload, _CV_SPLITTER_KEYS, path)
    class_name = payload["class"]
    if not isinstance(class_name, str):
        raise ValueError(f"{path}.class: expected str")
    cls = _splitter_allowlist().get(class_name)
    if cls is None:
        raise ValueError(
            f"{path}.class: {class_name!r} is not in the static CV splitter "
            "allowlist"
        )
    raw_params = payload["params"]
    if not isinstance(raw_params, Mapping):
        raise ValueError(f"{path}.params: expected mapping")
    params_path = f"{path}.params"
    decoded_params: dict[str, Any] = {}
    for name, val in raw_params.items():
        if not isinstance(name, str):
            raise ValueError(
                f"{params_path}: parameter name must be str, got "
                f"{type(name).__name__}"
            )
        decoded_params[name] = _decode_value(
            val, _child_key_path(params_path, name), allowlist, version_note
        )
    try:
        return cls(**decoded_params)
    except (TypeError, ValueError) as err:
        raise type(err)(
            f"{path}: failed to construct {class_name}: {err}{version_note}"
        ) from err


def _decode_value(
    value: Any,
    path: str,
    allowlist: Mapping[str, type[sklearn_base.BaseEstimator]],
    version_note: str = "",
) -> Any:
    """Recursively decodes a strict RFC 8259 JSON value."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"{path}: non-finite float {value!r} is not valid RFC 8259 JSON"
            )
        return value
    if isinstance(value, list):
        return [
            _decode_value(item, f"{path}[{index}]", allowlist, version_note)
            for index, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        if _TYPE_TAG in value:
            tag = value[_TYPE_TAG]
            if not isinstance(tag, str):
                raise ValueError(f"{path}.{_TYPE_TAG}: expected str")
            if tag == "tuple":
                _require_exact_keys(value, _TUPLE_KEYS, path)
                items = value["items"]
                if not isinstance(items, list):
                    raise ValueError(f"{path}.items: expected list")
                return tuple(
                    _decode_value(
                        item, f"{path}.items[{index}]", allowlist, version_note
                    )
                    for index, item in enumerate(items)
                )
            if tag == "float":
                return _decode_nonfinite_float(value, path)
            if tag == "grid":
                return _decode_grid(value, path)
            if tag == "source":
                return _decode_source(value, path, allowlist, version_note)
            if tag == "supervised":
                return _decode_supervised(value, path, allowlist, version_note)
            if tag == "timedelta":
                return _decode_timedelta(value, path)
            if tag == "ndarray":
                return _decode_ndarray(value, path)
            if tag == "dtype":
                _require_exact_keys(value, _DTYPE_KEYS, path)
                name = value["name"]
                if (
                    not isinstance(name, str)
                    or name not in _SCALAR_DTYPE_CLASSES
                ):
                    raise ValueError(
                        f"{path}.name: unsupported scalar dtype class {name!r}"
                    )
                return _SCALAR_DTYPE_CLASSES[name]
            if tag == "mapping":
                return _decode_mapping(value, path, allowlist, version_note)
            if tag == "estimator":
                return _decode_estimator(
                    value,
                    path,
                    allowlist,
                    tagged=True,
                    version_note=version_note,
                )
            if tag == "cv_splitter":
                return _decode_splitter(value, path, allowlist, version_note)
            raise ValueError(f"{path}: unknown {_TYPE_TAG!r} tag {tag!r}")
        decoded: dict[str, Any] = {}
        for key, val in value.items():
            if not isinstance(key, str):
                raise ValueError(
                    f"{path}: JSON object key must be str, got "
                    f"{type(key).__name__}"
                )
            decoded[key] = _decode_value(
                val, _child_key_path(path, key), allowlist, version_note
            )
        return decoded
    raise TypeError(
        f"{path}: unsupported JSON value type {type(value).__name__}"
    )


def to_config(
    estimator: sklearn_base.BaseEstimator, *, include_paths: bool = False
) -> dict[str, Any]:
    """Exports an estimator's unfitted constructor settings as JSON data.

    Only constructor parameters returned by ``get_params(deep=False)`` are
    exported recursively, even when ``estimator`` is fitted. No fitted
    attributes, context rows, weights, callables, kernel objects, RNG
    instances, or ``joblib.Memory`` objects are included. Class names are
    written using canonical public paths (never private ``_`` modules).
    Non-finite floats (``NaN``, ``inf``, ``-inf``) are tagged so the returned
    dictionary is strict RFC 8259 JSON (passing
    ``json.dumps(cfg, allow_nan=False)``).

    Args:
        estimator: Concrete allowlisted :mod:`lazy` or scikit-learn
            estimator (fitted or unfitted). Parameters may include concrete
            public :mod:`sklearn.model_selection` CV splitters.
        include_paths: Whether to export non-empty string or path-like values
            for ``cache`` and ``memory`` parameters. Defaults to ``False``.

    Returns:
        Versioned configuration dictionary with keys ``schema_version``,
        ``lazy_version``, ``sklearn_version``, and ``estimator``.

    Raises:
        TypeError: If ``estimator`` is not a ``BaseEstimator`` or any
            parameter contains an unserializable object such as a
            ``torch.nn.Module``, callable, kernel object, ``joblib.Memory``,
            RNG instance, or unsupported NumPy dtype.
        ValueError: If ``estimator`` (or a nested estimator) is outside the
            static allowlist, ``Grid`` edges are non-finite, a reference cycle
            is present, or a local ``cache``/``memory`` path is found while
            ``include_paths=False``.
    """
    if not isinstance(estimator, sklearn_base.BaseEstimator):
        raise TypeError(
            "estimator must be a scikit-learn BaseEstimator, got "
            f"{type(estimator).__name__}"
        )
    import lazy  # noqa: PLC0415 - read runtime version without init cycle.

    seen: set[int] = set()
    encoded = _encode_estimator(
        estimator,
        "estimator",
        include_paths=include_paths,
        seen=seen,
        tagged=False,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "lazy_version": lazy.__version__,
        "sklearn_version": sklearn.__version__,
        "estimator": encoded,
    }


def from_config(config: Mapping[str, Any]) -> sklearn_base.BaseEstimator:
    """Reconstructs an unfitted estimator from a :func:`to_config` dictionary.

    Instantiates classes exclusively from a static allowlist of canonical
    public :mod:`lazy` and scikit-learn estimator paths and concrete public
    :mod:`sklearn.model_selection` CV splitters (private ``_`` module paths
    are refused). Never imports modules from class names stored in
    ``config``.

    Args:
        config: Versioned RFC 8259 JSON-compatible dictionary produced by
            :func:`to_config`.

    Returns:
        Fresh unfitted estimator matching the recorded class and constructor
        parameters.

    Raises:
        TypeError: If ``config`` is not a mapping or contains a non-JSON value
            type.
        ValueError: If ``schema_version`` is missing or unsupported, the
            envelope or a tagged value is malformed, a bare non-finite float is
            encountered, or a class name is not in the static allowlist.
    """
    if not isinstance(config, Mapping):
        raise TypeError(
            f"config must be a mapping, got {type(config).__name__}"
        )
    if "schema_version" not in config:
        raise ValueError("config: missing required key 'schema_version'")
    version = config["schema_version"]
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version != SCHEMA_VERSION
    ):
        raise ValueError(
            f"config.schema_version: unsupported schema_version {version!r}; "
            f"expected {SCHEMA_VERSION}"
        )
    extra = sorted(set(config) - _ENVELOPE_KEYS, key=repr)
    if extra:
        raise ValueError(f"config: unexpected envelope keys {extra}")
    for meta_key in ("lazy_version", "sklearn_version"):
        if meta_key in config and not isinstance(config[meta_key], str):
            raise ValueError(
                f"config.{meta_key}: expected str, got "
                f"{type(config[meta_key]).__name__}"
            )
    if "estimator" not in config:
        raise ValueError("config: missing required key 'estimator'")
    import lazy  # noqa: PLC0415 - read runtime version without init cycle.

    mismatches: list[str] = []
    for meta_key, installed in (
        ("lazy_version", lazy.__version__),
        ("sklearn_version", sklearn.__version__),
    ):
        recorded = config.get(meta_key)
        if isinstance(recorded, str) and recorded != installed:
            mismatches.append(
                f"{meta_key}={recorded!r} (installed {installed!r})"
            )
    version_note = (
        f"; config recorded {', '.join(mismatches)}" if mismatches else ""
    )
    allowlist = _allowlist()
    return _decode_estimator(
        config["estimator"],
        "estimator",
        allowlist,
        tagged=False,
        version_note=version_note,
    )
