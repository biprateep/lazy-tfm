# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Frozen backend capability metadata resolved without loading weights."""

from __future__ import annotations

import dataclasses

from lazy.models import _conformance
from lazy.models import _hub
from lazy.models import registry

__all__ = ["ModelCapabilities", "capabilities"]


@dataclasses.dataclass(frozen=True)
class ModelCapabilities:
    """Read-only capability record for one backend and checkpoint version.

    Constructed via :func:`capabilities` from registered backend classes and
    pinned checkpoint metadata without importing optional upstream packages
    or downloading or loading model weights. Every registered backend accepts
    ``NaN`` missing values in ``fit`` and ``predict``; use
    ``differentiable_missing`` to check direct ``NaN`` support on the
    differentiable pass.

    Attributes:
        name: Canonical registered backend name.
        version: Resolved pinned version string.
        default_version: Default version for this backend.
        versions: All registered version strings for this backend, sorted.
        plugin: External plugin distributor or module name, or ``None`` for
            built-in backends.
        checkpoint: Primary (regression or ``"both"``) pinned
            :class:`~lazy.models.Checkpoint` for ``(name, version)``. Its
            ``gpu`` and ``cpu`` attributes are free-text hardware guidance
            notes (for example ``"≤1,000 rows"``), not enum tokens, and
            ``extra`` names the optional pip extra.
        classifier_checkpoint: Dedicated classifier
            :class:`~lazy.models.Checkpoint` if one exists separately, else
            ``None``.
        tasks: Supported tasks, such as ``("regression",)`` or
            ``("regression", "classification")``.
        max_classes: Native maximum class count for ``version``, or ``None``
            when classification is unsupported.
        many_classes: Native multi-class extension strategy of the model's own
            package (``"ecoc"`` or ``"hierarchical"``), or ``None``. Lazy's
            own ``class_extension="ecoc"`` is available for every classifying
            backend independently of this field.
        unconfirmed_classes: Whether ``max_classes`` is provisional pending
            separate classifier checkpoint pinning.
        recommended_max_context: Suggested context-row ceiling before warning
            about degradation or pretraining limits, or ``None``.
        cpu_friendly: Whether this ``(name, version)`` runs interactively on a
            CPU without a slow-CPU warning.
        native_categorical: Whether the model encodes non-ordered categoricals
            natively (``True``), reads codes numerically (``False``), or is
            unset (``None``).
        differentiable: Whether at least one task supports a differentiable
            forward pass for this version.
        differentiable_tasks: Tasks supporting a differentiable forward pass
            (subset of ``("regression", "classification")``). Classification
            applies to native classification heads; lazy's opt-in ECOC
            (``class_extension="ecoc"`` beyond ``max_classes``) does not yet
            have a differentiable pass (``#695``).
        differentiable_missing: Whether the differentiable pass handles ``NaN``
            inputs directly with zero gradient.
        smoothed_ranks: Whether ``ranking_versions`` requires rank smoothing
            during differentiable passes for ``version``.
    """

    name: str
    version: str
    default_version: str
    versions: tuple[str, ...]
    plugin: str | None
    checkpoint: _hub.Checkpoint
    classifier_checkpoint: _hub.Checkpoint | None
    tasks: tuple[str, ...]
    max_classes: int | None
    many_classes: str | None
    unconfirmed_classes: bool
    recommended_max_context: int | None
    cpu_friendly: bool
    native_categorical: bool | None
    differentiable: bool
    differentiable_tasks: tuple[str, ...]
    differentiable_missing: bool
    smoothed_ranks: bool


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
        TypeError: If ``name`` is not a string or ``version`` is neither a
            string nor ``None``.
        UnknownNameError: If the backend is not registered or has no pinned
            checkpoint for ``version``.
    """
    if not isinstance(name, str):
        raise TypeError(f"name must be a str; got {type(name).__name__}")
    if version is not None and not isinstance(version, str):
        raise TypeError(
            f"version must be a str or None; got {type(version).__name__}"
        )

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
    has_classify = bool(cls._supports_classification(resolved_version))
    tasks: tuple[str, ...] = (
        ("regression", "classification") if has_classify else ("regression",)
    )
    diff_tasks = tuple(
        cls._differentiable_tasks(resolved_version, classifies=has_classify)
    )
    differentiable = bool(diff_tasks)

    return ModelCapabilities(
        name=base_name,
        version=resolved_version,
        default_version=default_version,
        versions=tuple(sorted(pins)),
        plugin=checkpoint.plugin,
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
        cpu_friendly=bool(cls._is_cpu_friendly(resolved_version)),
        native_categorical=cls.native_categorical,
        differentiable=differentiable,
        differentiable_tasks=diff_tasks,
        differentiable_missing=bool(
            differentiable and cls.differentiable_missing
        ),
        smoothed_ranks=bool(
            differentiable and resolved_version in cls.ranking_versions
        ),
    )
