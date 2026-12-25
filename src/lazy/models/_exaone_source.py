# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""EXAONE Tabular's source, and the parts of it the backend runs.

LG AI Research publishes the code of EXAONE Tabular 1.5 as the package
``exaonetabular``, on the branch ``v1.5`` of a repository and not on PyPI. Its
modules import one another by that name, so :data:`SOURCE` loads it under its
own name, and a process can hold one copy of it.

Typical usage example:

  exaone = _exaone_source.SOURCE.load()
  weights = exaone.checkpoint.load_host_weights(path, task="regression")
"""

from __future__ import annotations

from collections.abc import Mapping
import importlib
import pathlib
import sys
import types

from lazy.models import _pinned_source

__all__ = ["SOURCE"]

_PACKAGE = "exaonetabular"

_MODULES = {
    "budget": "planning.budget",
    "checkpoint": "checkpoint",
    "codes": "data.codes",
    "common": "common",
    "operations": "data._pipeline_ops",
    "pipeline": "data.pipeline",
    "plan": "planning.plan",
    "predictor": "predictor",
    "preprocessing": "planning.preprocessing",
    "regression": "data.regression",
    "runner": "model.runner",
    "table": "data.table",
}
"""The modules the backend uses, under ``exaonetabular._inference``, by the name
that :meth:`SOURCE.load` gives them.
"""


def _import_modules(
    packages: Mapping[str, pathlib.Path],
) -> types.SimpleNamespace:
    """Imports the modules of :data:`_MODULES`.

    Args:
        packages: The directory of ``exaonetabular``.

    Returns:
        A namespace with each module.

    Raises:
        ImportError: If the process has imported another copy of the package,
            which Python would use in place of this one.
    """
    directory = packages[_PACKAGE]
    loaded = sys.modules.get(_PACKAGE)
    if loaded is not None and not pathlib.Path(loaded.__path__[0]).samefile(
        directory
    ):
        raise ImportError(
            f"this process has imported {_PACKAGE} from {loaded.__path__[0]}, "
            f"and lazy would run the copy in {directory}. Restart Python "
            "without importing it, or set LAZY_EXAONE_SRC to its checkout."
        )
    _pinned_source.import_package(_PACKAGE, directory)
    return types.SimpleNamespace(
        **{
            name: importlib.import_module(f"{_PACKAGE}._inference.{module}")
            for name, module in _MODULES.items()
        }
    )


SOURCE = _pinned_source.PinnedSource(
    name="EXAONE Tabular",
    backend="exaone",
    repository="https://github.com/LGAI-Research/EXAONE-Tabular",
    branch="v1.5",
    commit="4e9b5fba73cf1bd3832cb93a9552b46a3448921a",
    manifest="d366c15eeb9fb892719066a61c0fbb933fdc6e33f45668dc2d9420df5833ecfa",
    layouts=(
        {_PACKAGE: "src/exaonetabular"},
        # An installed distribution.
        {_PACKAGE: "exaonetabular"},
    ),
    # Version 1.0 of the package has no such directory.
    marker="_inference/__init__.py",
    importer=_import_modules,
    env_vars=("LAZY_EXAONE_SRC",),
    distributions=(_PACKAGE,),
    dependencies=frozenset({"torch", "psutil"}),
)
"""EXAONE Tabular's code at the commit the backend was validated on."""
