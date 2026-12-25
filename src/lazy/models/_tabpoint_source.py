# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""TabPOINT's source, and the parts of it the backend runs.

The authors publish the code of TabPOINT as the package ``tabpoint``, in a
repository and not on PyPI. lazy runs its subpackage ``_impl``, which holds the
network, the scaling of its inputs and the shapes of its distributions, and
not its estimators. The modules of ``_impl`` import one another relatively, so
:data:`SOURCE` loads them under a private alias, and an installed ``tabpoint``
keeps its own copy and its own settings.

Typical usage example:

  tabpoint = _tabpoint_source.SOURCE.load()
  network, _ = tabpoint.loading.load_model(folder, device="cpu")
"""

from __future__ import annotations

from collections.abc import Mapping
import importlib
import pathlib
import types

from lazy.models import _pinned_source

__all__ = ["SOURCE"]

_ALIAS = "lazy.models._tabpoint_ext"

_MODULES = (
    "context",
    "distribution",
    "inputs",
    "loading",
    "power",
    "protocol",
    "quantile",
)
"""The modules of ``tabpoint._impl`` that the backend uses."""


def _import_modules(
    packages: Mapping[str, pathlib.Path],
) -> types.SimpleNamespace:
    """Imports the modules of :data:`_MODULES` under the private alias.

    Args:
        packages: The directory of ``tabpoint._impl``.

    Returns:
        A namespace with each module.
    """
    _pinned_source.import_package(_ALIAS, packages["_impl"])
    return types.SimpleNamespace(
        **{
            name: importlib.import_module(f"{_ALIAS}.{name}")
            for name in _MODULES
        }
    )


SOURCE = _pinned_source.PinnedSource(
    name="TabPOINT",
    backend="tabpoint",
    repository="https://github.com/rgklab/tabpoint",
    commit="272160629f4f39196173ca1d03516de9d164d53c",
    manifest="551824e1336d07b1888f012dcf16aef344ea0b7f26732a76edd783bce2de92b1",
    layouts=(
        {"_impl": "src/tabpoint/_impl"},
        # An installed distribution.
        {"_impl": "tabpoint/_impl"},
    ),
    # Earlier releases give a point prediction alone.
    marker="distribution.py",
    importer=_import_modules,
    env_vars=("LAZY_TABPOINT_SRC",),
    license_note=(
        "The RGK Lab of the University of Toronto releases it under the "
        "PolyForm Noncommercial License 1.0.0, which allows any noncommercial "
        "purpose; commercial use needs a separate license. Read it at "
        "https://github.com/rgklab/tabpoint before use."
    ),
    distributions=("tabpoint",),
    dependencies=frozenset({"safetensors", "torch"}),
)
"""TabPOINT's code at the commit the backend was validated on."""
