# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""TabPOINT without its source, network or torch.

The backend's own code runs; what is faked is TabPOINT's source (not on PyPI)
and the engine that runs it. Needs nothing beyond the package, so it runs
everywhere. The engine itself is tested against upstream's code in
tests/lazy/test_tabpoint_engine.py.

It replaces the private lazy names in ``LAZY_SEAMS``; it provides no upstream
names, since the source is faked whole.
"""

import types

import numpy as np

import fakes
from lazy.models import _pinned_source
from lazy.models import _tabpoint_engine
from lazy.models import tabpoint

LAZY_SEAMS = (
    "lazy.models._tabpoint_engine.Engine",
    "lazy.models._tabpoint_source.SOURCE.load",
    "lazy.models.tabpoint._N_QUANTILES",
)
"""The private lazy names that :func:`install` replaces."""

SETTINGS = {"n_estimators": 2}
"""Small enough for the behavioral suite."""

SPREAD = np.repeat(np.linspace(-1.5, 1.5, 5), [1, 2, 3, 2, 1])
"""Where the fake's quantiles sit, in standardized units of the target. They
repeat values, as the quantiles of weighted targets do."""


class Engine:
    """Stands in for :class:`lazy.models._tabpoint_engine.Engine`."""

    recorder = None
    """Set by :func:`install`."""

    def __init__(self, folder, device, *, mixed_precision, depth):
        del folder, mixed_precision, depth  # The fake runs no network.
        self.recorder.loads.append(device)

    def calibrate(self, context):
        self.recorder.add(
            context.seed, rows=fakes.row_ids(context.X), y=np.array(context.y)
        )
        return _tabpoint_engine.Calibration(
            residuals=np.zeros(len(context.y)), shape="atoms", scale=1.0
        )

    def quantiles(self, context, calibration, X):
        del calibration  # The same for every context.
        return fakes.response(X, context.X)[:, None] + SPREAD

    def log_probabilities(self, context, X):
        return fakes.class_logits(X, context.X, context.y)


_SOURCE = types.SimpleNamespace(
    source=_pinned_source.Source(
        "TabPOINT", fakes.FAKES_DIR, "0" * 40, "tests/lazy/fakes"
    )
)


def install(monkeypatch, recorder):
    """Installs the fake; see the module docstring.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        recorder: Records each group's rows and standardized targets, keyed
            by its seed.

    Returns:
        :class:`lazy.models.tabpoint.TabPOINTQuantile`.
    """
    monkeypatch.setattr(Engine, "recorder", recorder)
    fakes.patch(
        monkeypatch,
        LAZY_SEAMS,
        {
            "lazy.models._tabpoint_engine.Engine": Engine,
            "lazy.models._tabpoint_source.SOURCE.load": lambda: _SOURCE,
            "lazy.models.tabpoint._N_QUANTILES": SPREAD.size,
        },
    )
    return tabpoint.TabPOINTQuantile
