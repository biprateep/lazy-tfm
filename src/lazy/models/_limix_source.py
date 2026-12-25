# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""LimiX's source, and the parts of it the backend runs.

LimiX's code is a research repository. From commit 6ca65de on, it installs as
the package ``ldm_limix`` (``ldm-limix`` on PyPI), whose ``__init__`` imports
the whole predictor; before it, it installed as the top-level packages
``model``, ``inference``, ``utils`` and ``config`` -- names that collide with
anything else so generic. So nothing here imports it by name. Two
self-contained subtrees are loaded from wherever :data:`SOURCE` finds it,
under private aliases:

* ``ldm_limix/model/v2_0`` (the network) as ``lazy.models._limix_ext.model``;
* ``ldm_limix/inference/v2_0`` (its preprocessing steps) as
  ``lazy.models._limix_ext.inference``.

A source from before commit 6ca65de holds them at the top level, as
``model/v2_0`` and ``inference/v2_0``.

No ``sys.path`` edits, no copies of LimiX's code in this package, and the
generic names never reach the environment.

Typical usage example:

  limix = _limix_source.SOURCE.load()
  network, config = limix.loading.load_from_checkpoint(state)
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import contextlib
import functools
import importlib
from importlib import util
import pathlib
import sys
import types
from typing import NoReturn

from lazy import _compat
from lazy.models import _pinned_source

__all__ = ["SOURCE", "LimiXSourceWarning", "has_triton"]

_ALIAS = "lazy.models._limix_ext"


class LimiXSourceWarning(_pinned_source.SourceWarning):
    """The LimiX source is not the commit the backend was validated on."""


def _import_subtrees(
    packages: Mapping[str, pathlib.Path],
) -> types.SimpleNamespace:
    """Imports LimiX's network and preprocessing under private aliases.

    Args:
        packages: The directories of ``model`` and ``inference``.

    Returns:
        A namespace with ``loading`` (``model.v2_0.loading``) and
        ``preprocess`` (``inference.v2_0.preprocess``).
    """
    if _ALIAS not in sys.modules:
        parent = types.ModuleType(_ALIAS)
        parent.__path__ = []
        sys.modules[_ALIAS] = parent
    with _triton():
        for name, directory in packages.items():
            _pinned_source.import_package(f"{_ALIAS}.{name}", directory)
        namespace = types.SimpleNamespace(
            loading=importlib.import_module(f"{_ALIAS}.model.loading"),
            preprocess=importlib.import_module(
                f"{_ALIAS}.inference.preprocess"
            ),
        )
    _compat.patch_quantile_transformers(namespace.preprocess)
    return namespace


SOURCE = _pinned_source.PinnedSource(
    name="LimiX",
    backend="limix",
    repository="https://github.com/limix-ldm-ai/LimiX",
    commit="2fb28fb727859f3f3e558e6632c068491e9097b8",
    manifest="0c480c41f70d6d39a7670d7f533e0e89e9bd35a3911b6edaa887ae0a76da7b24",
    # Under ldm_limix/ from commit 6ca65de on, at the top level before it.
    layouts=(
        {
            "model": "ldm_limix/model/v2_0",
            "inference": "ldm_limix/inference/v2_0",
        },
        {"model": "model/v2_0", "inference": "inference/v2_0"},
    ),
    importer=_import_subtrees,
    env_vars=("LAZY_LIMIX_SRC", "LIMIX_SRC"),
    # ldm-limix from commit 6ca65de on.
    distributions=("ldm-limix", "LimiX"),
    # triton, which the subtrees import too, has a stand-in (_triton).
    dependencies=frozenset({"torch", "einops", "kditransform", "nvtx"}),
    warning=LimiXSourceWarning,
)
"""LimiX's code at the commit the backend was validated on."""


@functools.cache
def has_triton() -> bool:
    """Whether triton is installed.

    Without it, LimiX's network runs on any device but CUDA, as
    :func:`_triton` explains. The answer is kept for the process, as LimiX's
    code is imported once, with triton or with the stand-in: a triton
    installed later would not reach it.

    Returns:
        Whether Python can find the ``triton`` package.
    """
    return util.find_spec("triton") is not None


@contextlib.contextmanager
def _triton() -> Iterator[None]:
    """Lets LimiX's network import triton, which PyTorch installs on Linux only.

    LimiX's triton modules use only ``triton.jit``, as a decorator, and
    ``triton.language.constexpr``, in signatures, when they are imported.
    They launch their kernels only on CUDA tensors, and call PyTorch's
    ``rms_norm`` on any other device. So when triton is not installed, a
    stand-in takes its place in ``sys.modules`` while LimiX's modules
    import, after torch, and only then. Its ``jit`` returns the function
    unchanged; any other name raises :class:`AttributeError`.

    Yields:
        Nothing; while it runs, triton or its stand-in can be imported.
    """
    if has_triton():
        yield
        return
    # torch probes for triton, so it must not import under the stand-in.
    # Without torch, LimiX's own import of it says what is missing.
    if util.find_spec("torch") is not None:
        importlib.import_module("torch")
    stand_in = types.ModuleType("triton")
    vars(stand_in).update(
        jit=lambda kernel: kernel,
        constexpr=object,
        language=stand_in,  # One module serves as both.
        __getattr__=_missing_triton,
    )
    names = ("triton", "triton.language")
    saved = {name: sys.modules[name] for name in names if name in sys.modules}
    sys.modules.update(dict.fromkeys(names, stand_in))
    try:
        yield
    finally:
        for name in names:
            if name in saved:
                sys.modules[name] = saved[name]
            else:
                del sys.modules[name]


def _missing_triton(attribute: str) -> NoReturn:
    """The triton stand-in's ``__getattr__`` (PEP 562), for names it lacks."""
    raise AttributeError(
        f"triton.{attribute} is needed, but triton is not installed. LimiX "
        "runs its triton kernels on a CUDA device only; on another device it "
        "needs none."
    )
