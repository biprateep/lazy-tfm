# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Frozen backend capability metadata resolved without loading weights."""

from __future__ import annotations

import dataclasses
from typing import Any

from lazy.models import _conformance
from lazy.models import _hub

__all__ = ["ModelCapabilities", "capabilities"]


@dataclasses.dataclass(frozen=True)
class ModelCapabilities:
    """Read-only capability record for one backend and checkpoint version.

    Constructed via :func:`capabilities` from registered backend classes and
    pinned checkpoint metadata without importing optional upstream packages
    or downloading or loading model weights.

    Attributes:
        requested_name: Raw ``name`` argument passed to :func:`capabilities`.
        requested_version: Raw ``version`` argument passed to
            :func:`capabilities`, or ``None`` if omitted.
        name: Canonical registered backend name.
        version: Resolved pinned version string.
        default_version: Default version for this backend.
        versions: All registered version strings for this backend, sorted.
        display_name: Human-readable backend name.
        extra: Optional pip extra installing this backend, or ``""``.
        plugin: External plugin distributor or module name, or ``None`` for
            built-in backends.
        builtin: Whether the backend belongs to lazy's built-in backends.
        checkpoint: Primary (regression or ``"both"``) pinned
            :class:`~lazy.models.Checkpoint` for ``(name, version)``.
        classifier_checkpoint: Dedicated classifier
            :class:`~lazy.models.Checkpoint` if one exists separately, else
            ``None``.
        tasks: Supported tasks, such as ``("regression",)`` or
            ``("regression", "classification")``.
        max_classes: Native maximum class count for ``version``, or ``None``
            when classification is unsupported.
        many_classes: Overflow multi-class strategy (``"ecoc"`` or
            ``"hierarchical"``), or ``None``.
        unconfirmed_classes: Whether ``max_classes`` is provisional pending
            separate classifier checkpoint pinning.
        recommended_max_context: Suggested context-row ceiling before warning
            about degradation or pretraining limits, or ``None``.
        gpu: GPU requirement label (``"yes"``, ``"recommended"``,
            ``"optional"``, or ``""``).
        cpu: CPU usability label (``"yes"``, ``"no"``, or row-limit note).
        cpu_friendly: Whether this ``(name, version)`` runs interactively on a
            CPU without a slow-CPU warning.
        native_output: Native density family (``"histogram"`` or
            ``"quantiles"``).
        member_combination: Pooling rule across members (``"mixture"``,
            ``"quantile_average"``, or ``"quantile_trimmed_average"``).
        supports_native_bagging: Whether members can run heterogeneous bags in
            one forward call.
        kv_cache_modes: Accepted values for the ``kv_cache`` parameter.
        chunks_queries: Whether the base wrapper chunks large query batches.
        native_categorical: Whether the model encodes non-ordered categoricals
            natively (``True``), reads codes numerically (``False``), or is
            unset (``None``).
        native_outlier_clipping: Whether the upstream package clips outliers
            internally under ``transforms="auto"``.
        native_feature_shuffle: Whether the upstream package shuffles features
            for isolated members under ``feature_shuffle=True``.
        has_softmax: Whether ``softmax_temperature`` affects output logits.
        native_transforms: Accepted native transform tokens, sorted.
        mixed_precision_dtype: Reduced-precision dtype used on CUDA.
        differentiable: Whether at least one task supports a differentiable
            forward pass for this version.
        differentiable_tasks: Tasks supporting a differentiable forward pass
            (subset of ``("regression", "classification")``).
        differentiable_missing: Whether the differentiable pass handles ``NaN``
            inputs directly with zero gradient.
        smoothed_ranks: Whether ``ranking_versions`` requires rank smoothing
            during differentiable passes for ``version``.
    """

    requested_name: str
    requested_version: str | None
    name: str
    version: str
    default_version: str
    versions: tuple[str, ...]
    display_name: str
    extra: str
    plugin: str | None
    builtin: bool
    checkpoint: _hub.Checkpoint
    classifier_checkpoint: _hub.Checkpoint | None
    tasks: tuple[str, ...]
    max_classes: int | None
    many_classes: str | None
    unconfirmed_classes: bool
    recommended_max_context: int | None
    gpu: str
    cpu: str
    cpu_friendly: bool
    native_output: str
    member_combination: str
    supports_native_bagging: bool
    kv_cache_modes: tuple[bool | str, ...]
    chunks_queries: bool
    native_categorical: bool | None
    native_outlier_clipping: bool
    native_feature_shuffle: bool
    has_softmax: bool
    native_transforms: tuple[str, ...]
    mixed_precision_dtype: str
    differentiable: bool
    differentiable_tasks: tuple[str, ...]
    differentiable_missing: bool
    smoothed_ranks: bool


def _differentiable_tasks(
    cls: type[Any],
    version: str,
    tasks: tuple[str, ...],
) -> tuple[str, ...]:
    """Determines which tasks expose a differentiable forward pass."""
    versions = cls.differentiable_versions
    if versions is not None and version not in versions:
        return ()
    if cls.member_combination == "quantile_trimmed_average":
        reg_diff = _conformance.overrides(cls, "_forward_members")
    else:
        reg_diff = _conformance.overrides(cls, "_forward_group")
    cls_diff = "classification" in tasks and _conformance.overrides(
        cls, "_forward_class_group"
    )
    supported = []
    if reg_diff:
        supported.append("regression")
    if cls_diff:
        supported.append("classification")
    return tuple(supported)


def capabilities(name: str, version: str | None = None) -> ModelCapabilities:
    """Returns a frozen :class:`ModelCapabilities` record for a backend.

    Accepts either a bare backend name (``"tabpfn"``) or ``"backend:version"``
    shorthand (``"tabpfn:v3.5-fast"``). An explicit ``version`` argument takes
    precedence over a version spelled into ``name``. No checkpoints are
    downloaded or loaded, and optional upstream packages are not imported.

    Args:
        name: Registered backend name, optionally qualified with ``:version``.
        version: Model version string, or ``None`` to use any version in
            ``name`` or the backend's default version.

    Returns:
        Frozen, hashable :class:`ModelCapabilities` describing the resolved
        backend and version.

    Raises:
        UnknownNameError: If the backend is not registered or has no pinned
            checkpoint for ``version``.
    """
    from lazy.models import registry  # noqa: PLC0415 - avoids registry cycle.

    requested_name = name
    requested_version = version
    base_name, sep, spelled = name.partition(":")
    resolved_version: str | None = (
        version if version is not None else (spelled if sep else None)
    )

    if base_name not in registry.ESTIMATORS:
        raise _hub.unknown_name(
            "backend", base_name, registry.list_estimators()
        )
    cls = registry.ESTIMATORS[base_name]
    pins, default_version = _conformance.pins(cls, base_name)
    if default_version is None or not pins:
        raise _hub.unknown_name(
            "backend", base_name, registry.list_estimators()
        )
    if resolved_version is None:
        resolved_version = default_version
    if resolved_version not in pins:
        raise _hub.unknown_name(
            "version", resolved_version, sorted(pins), backend=base_name
        )

    checkpoint = _hub.CHECKPOINTS.get(
        pins[resolved_version].key, pins[resolved_version]
    )
    classifier_checkpoint = _hub.CHECKPOINTS.get(
        f"{base_name}:{resolved_version}:classifier"
    )
    has_classify = (
        _conformance.overrides(cls, "_fit_class_group")
        and _conformance.overrides(cls, "_predict_class_group")
        and resolved_version in cls.max_classes
    )
    tasks: tuple[str, ...] = (
        ("regression", "classification") if has_classify else ("regression",)
    )
    diff_tasks = _differentiable_tasks(cls, resolved_version, tasks)
    differentiable = bool(diff_tasks)

    return ModelCapabilities(
        requested_name=requested_name,
        requested_version=requested_version,
        name=base_name,
        version=resolved_version,
        default_version=default_version,
        versions=tuple(sorted(pins)),
        display_name=cls.display_name,
        extra=checkpoint.extra or cls.extra,
        plugin=checkpoint.plugin,
        builtin=base_name in registry.BUILTIN,
        checkpoint=checkpoint,
        classifier_checkpoint=classifier_checkpoint,
        tasks=tasks,
        max_classes=(
            cls.max_classes.get(resolved_version) if has_classify else None
        ),
        many_classes=(
            cls.many_classes.get(resolved_version) if has_classify else None
        ),
        unconfirmed_classes=(
            has_classify and resolved_version in cls.unconfirmed_classes
        ),
        recommended_max_context=cls.recommended_max_context,
        gpu=checkpoint.gpu,
        cpu=checkpoint.cpu,
        cpu_friendly=bool(
            cls.cpu_friendly or resolved_version in cls.cpu_friendly_versions
        ),
        native_output=cls.native_output,
        member_combination=cls.member_combination,
        supports_native_bagging=cls.supports_native_bagging,
        kv_cache_modes=tuple(cls.kv_cache_modes),
        chunks_queries=cls.chunks_queries,
        native_categorical=cls.native_categorical,
        native_outlier_clipping=cls.native_outlier_clipping,
        native_feature_shuffle=cls.native_feature_shuffle,
        has_softmax=cls.has_softmax,
        native_transforms=tuple(sorted(cls.native_transforms)),
        mixed_precision_dtype=cls.mixed_precision_dtype,
        differentiable=differentiable,
        differentiable_tasks=diff_tasks,
        differentiable_missing=bool(
            cls.differentiable_missing and differentiable
        ),
        smoothed_ranks=bool(
            differentiable and resolved_version in cls.ranking_versions
        ),
    )
