# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The backend registry: which estimators exist and what they are called.

Kept in its own module so that :class:`lazy.models.lazy_model.LazyModel` can
look a backend up without :mod:`lazy.models` having to import it first.

Adding a backend means writing a
:class:`lazy.models.ContextEnsembleEstimator` subclass, pinning its
checkpoint in :mod:`lazy.models._hub` and its recipe for every version
(``recipes``), and calling :func:`register`, which refuses a class
that does not support the uniform features
(:mod:`lazy.models._conformance`). Registering is what puts it in
:class:`~lazy.models.lazy_model.LazyModel`,
:class:`~lazy.models.ensemble.LazyEnsembleModel`, :func:`list_estimators`
and the conformance tests. What else it needs (a pip extra, a docs page,
golden densities, test fakes) is listed for every registered backend by
tests/lazy/test_backend_completeness.py, which fails until each one is
there.
"""

from __future__ import annotations

from typing import Any

from lazy import base
from lazy.models import _conformance
from lazy.models import _hub
from lazy.models import causilo
from lazy.models import kumo
from lazy.models import limix
from lazy.models import seldon
from lazy.models import tabfm
from lazy.models import tabicl
from lazy.models import tabpfn

__all__ = ["ESTIMATORS", "get_estimator", "list_estimators", "register"]

ESTIMATORS: dict[str, type[base.BaseDensityRegressor]] = {}
"""Short name -> estimator class.

These names are what :class:`~lazy.models.LazyModel` and :func:`get_estimator`
accept, and what the benchmark tables record. Filled only through
:func:`register`.
"""


def register(name: str, cls: type[base.BaseDensityRegressor]) -> None:
    """Adds a backend to the registry, once it meets the backend contract.

    Args:
        name: The short name :class:`~lazy.models.LazyModel` will know it by.
        cls: The backend class.

    Raises:
        TypeError: If the class does not support the uniform features; the
            message lists every problem.
        ValueError: If ``name`` is a modality of the encoders.
    """
    if name in _hub.DEFAULT_ENCODER_MODELS:
        raise ValueError(
            f"{name!r} is a modality of the encoders, whose checkpoints it"
            " names: register the backend under another name"
        )
    _conformance.check_static(cls, name)
    ESTIMATORS[name] = cls


register("causilo", causilo.CausiloQuantile)
register("kumo", kumo.KumoQuantile)
register("limix", limix.LimiXBarDistribution)
register("seldon", seldon.SeldonQuantile)
register("tabfm", tabfm.TabFMHistogram)
register("tabicl", tabicl.TabICLQuantile)
register("tabpfn", tabpfn.TabPFNBarDistribution)


def list_estimators() -> list[str]:
    """Returns the backend names, sorted.

    Examples:
        >>> list_estimators()
        ['causilo', 'kumo', 'limix', 'seldon', 'tabfm', 'tabicl', 'tabpfn']
    """
    return sorted(ESTIMATORS)


def get_estimator(name: str, **params: Any) -> base.BaseDensityRegressor:
    """Constructs the *concrete* backend class registered under ``name``.

    Prefer :class:`lazy.models.lazy_model.LazyModel`, which is the same lookup
    with the common API wrapped around it. This is the lower-level door, for
    when you want the backend object itself.

    Args:
        name: A backend name; one of :func:`list_estimators`.
        **params: Passed to the backend's constructor.

    Returns:
        The unfitted backend estimator.

    Raises:
        UnknownNameError: If no backend is registered under ``name``.

    Examples:
        >>> get_estimator("tabicl", n_estimators=16)
        TabICLQuantile(n_estimators=16)
    """
    try:
        cls = ESTIMATORS[name]
    except KeyError:
        raise _hub.unknown_name("backend", name, list_estimators()) from None
    return cls(**params)
