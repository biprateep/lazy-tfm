# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""EXAONE Tabular without its source, network or torch.

The backend's own code runs, its caches and pickling included; what is faked
is EXAONE Tabular's source (not on PyPI) and the engine that runs it. Needs
nothing beyond the package, so it runs everywhere. The engine itself is
tested against upstream's code in tests/lazy/test_exaone_engine.py.

It replaces the private lazy names in ``LAZY_SEAMS``; it provides no upstream
names, since the source is faked whole.
"""

import types

import numpy as np

import fakes
from lazy.models import _pinned_source
from lazy.models import exaone

LAZY_SEAMS = (
    "lazy.models._exaone_engine.Engine",
    "lazy.models._exaone_source.SOURCE.load",
    "lazy.models.exaone._N_QUANTILES",
)
"""The private lazy names that :func:`install` replaces."""

SETTINGS = {"n_estimators": 2}
"""Small enough for the behavioral suite."""

SPREAD = np.linspace(-1.5, 1.5, 9)
"""Where the fake's quantiles sit, in standardized units of the target."""


class Fitted:
    """What the engine learns from a context.

    Attributes:
        context: The context, a :class:`lazy.models._exaone_engine.Context`.
        means: The mean response of each class's rows, None in a regression.
        cached: Whether the engine recorded its key/value caches.
    """

    def __init__(self, context):
        self.context = context
        self.means = None
        self.cached = False
        if context.classifies:
            signal = fakes.response(context.X, context.X)
            self.means = np.array(
                [signal[context.y == k].mean() for k in np.unique(context.y)]
            )


class Engine:
    """Stands in for :class:`lazy.models._exaone_engine.Engine`.

    Its answers are the same with the caches and without.
    """

    recorder = None
    """Set by :func:`install`."""

    def __init__(self, checkpoint, device, *, classifies, mixed_precision):
        self.checkpoint = checkpoint
        self.classifies = classifies
        self.mixed_precision = mixed_precision
        self.recorder.loads.append(device)

    def fit(self, context):
        assert context.classifies == self.classifies, "another task's network"
        self.recorder.add(
            context.seed, rows=fakes.row_ids(context.X), y=np.array(context.y)
        )
        return Fitted(context)

    def record(self, fitted):
        fitted.cached = True

    def cache_bytes(self, fitted):
        return fitted.context.X.shape[0] * len(fitted.context.transforms)

    def free_bytes(self):
        return 10**9

    def predict(self, fitted, X):
        signal = fakes.response(X, fitted.context.X)[:, None]
        if self.classifies:
            return -4.0 * (signal - fitted.means) ** 2
        return signal + SPREAD


_SOURCE = types.SimpleNamespace(
    source=_pinned_source.Source(
        "EXAONE Tabular", fakes.FAKES_DIR, "0" * 40, "tests/lazy/fakes"
    )
)


def install(monkeypatch, recorder):
    """Installs the fake; see the module docstring.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        recorder: Records each group's rows and standardized targets, keyed
            by its seed.

    Returns:
        :class:`lazy.models.exaone.EXAONEQuantile`.
    """
    monkeypatch.setattr(Engine, "recorder", recorder)
    fakes.patch(
        monkeypatch,
        LAZY_SEAMS,
        {
            "lazy.models._exaone_engine.Engine": Engine,
            "lazy.models._exaone_source.SOURCE.load": lambda: _SOURCE,
            "lazy.models.exaone._N_QUANTILES": SPREAD.size,
        },
    )
    return exaone.EXAONEQuantile
