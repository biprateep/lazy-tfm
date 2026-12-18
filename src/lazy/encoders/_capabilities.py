# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Frozen encoder capability metadata resolved without loading weights."""

from __future__ import annotations

import dataclasses

from lazy.encoders import _base
from lazy.encoders import _pretrained
from lazy.encoders import registry
from lazy.models import _hub

__all__ = ["EncoderCapabilities", "capabilities"]


@dataclasses.dataclass(frozen=True)
class EncoderCapabilities:
    """Read-only capability record for a registered encoder configuration.

    Constructed via :func:`capabilities` from registered encoder classes and
    pinned checkpoint metadata without downloading or loading weights or
    importing optional upstream packages.

    Attributes:
        name: Canonical registered encoder name.
        modality: Modality read by this encoder (``"image"``, ``"spectrum"``,
            ``"text"``, or ``"time"``).
        pretrained: Whether this encoder loads a pretrained checkpoint.
        model: Resolved checkpoint model name for pretrained encoders, else
            ``None``.
        default_model: Default checkpoint model name for pretrained encoders,
            else ``None``.
        models: All pinned model names for pretrained encoders, sorted, else
            ``()``.
        checkpoint: Pinned :class:`~lazy.models.Checkpoint` for
            ``(modality, model)``, carrying optional ``extra`` and free-text
            ``gpu`` and ``cpu`` notes for pretrained encoders, or ``None`` for
            classical encoders.
        gradient_kind: Gradient behavior (``"differentiable"`` or
            ``"barrier"``) for this configuration.
        differentiable: Whether this configuration propagates gradients.
        barrier_reason: Human-readable explanation when
            ``gradient_kind == "barrier"``, else ``""``.
        pads_items: Padding direction across variable-length batches (``""``,
            ``"left"``, or ``"right"``).
        element_ndim: Number of trailing axes belonging to one input element.
        precision: Floating-point precision name (such as ``"float32"`` or
            ``"float64"``).
    """

    name: str
    modality: str
    pretrained: bool
    model: str | None
    default_model: str | None
    models: tuple[str, ...]
    checkpoint: _hub.Checkpoint | None
    gradient_kind: str
    differentiable: bool
    barrier_reason: str
    pads_items: str
    element_ndim: int
    precision: str


def capabilities(name: str, model: str | None = None) -> EncoderCapabilities:
    """Returns a frozen :class:`EncoderCapabilities` record for an encoder.

    Accepts a registered encoder name (``"text_hashing"``,
    ``"image_pretrained"``), a modality (``"image"``, ``"spectrum"``,
    ``"text"``, ``"time"`` resolving via :data:`DEFAULT_ENCODERS`), or
    ``"<name_or_modality>:<model>"`` shorthand. An explicit ``model`` argument
    takes precedence over a model spelled into ``name``. No weights are
    downloaded or loaded.

    Args:
        name: Registered encoder name or modality, optionally qualified with
            ``:model``.
        model: Pretrained model name, or ``None`` to use any model in ``name``
            or the modality default.

    Returns:
        Frozen, hashable :class:`EncoderCapabilities` describing the resolved
        encoder configuration.

    Raises:
        TypeError: If ``name`` is not a string or ``model`` is neither a
            string nor ``None``.
        UnknownNameError: If the encoder name, modality, or pretrained model
            is unknown.
        ValueError: If a non-``None`` ``model`` is supplied for a non-pretrained
            encoder.
    """
    if not isinstance(name, str):
        raise TypeError(f"name must be a str; got {type(name).__name__}")
    if model is not None and not isinstance(model, str):
        raise TypeError(
            f"model must be a str or None; got {type(model).__name__}"
        )

    base_name, sep, spelled = name.partition(":")
    resolved_model: str | None = (
        model if model is not None else (spelled if sep else None)
    )
    canonical, cls = registry._resolve(base_name)  # noqa: SLF001 - shared resolution.

    is_pretrained = issubclass(cls, _pretrained.PretrainedEncoder)
    if is_pretrained:
        models = tuple(sorted(cls.recipes))
        default_model = _hub.DEFAULT_ENCODER_MODELS.get(cls.modality)
        target_model = (
            default_model if resolved_model is None else resolved_model
        )
        if target_model is None or target_model not in cls.recipes:
            raise _hub.unknown_name(
                "model", target_model, models, backend=cls.modality
            )
        checkpoint: _hub.Checkpoint | None = _hub.get_checkpoint(
            cls.modality, target_model
        )
        instance: _base.BaseEncoder = cls(model=target_model)
    else:
        if resolved_model is not None:
            raise ValueError(
                f"encoder {canonical!r} is not pretrained and takes no model"
                f"; got model={resolved_model!r}"
            )
        models = ()
        default_model = None
        target_model = None
        checkpoint = None
        instance = cls()

    gradient_kind = str(instance.gradient_kind)
    differentiable = gradient_kind == "differentiable"
    barrier_reason = "" if differentiable else str(instance.barrier_reason)

    return EncoderCapabilities(
        name=canonical,
        modality=cls.modality,
        pretrained=is_pretrained,
        model=target_model,
        default_model=default_model,
        models=models,
        checkpoint=checkpoint,
        gradient_kind=gradient_kind,
        differentiable=differentiable,
        barrier_reason=barrier_reason,
        pads_items=cls.pads_items,
        element_ndim=cls.element_ndim,
        precision=cls.precision.__name__,
    )
