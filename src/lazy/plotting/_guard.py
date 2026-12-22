# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Checks that the optional ``plotting`` dependency is installed."""

try:
    import matplotlib as mpl  # noqa: F401 - presence check for lazy.plotting.
except ImportError as error:
    if (error.name or "").partition(".")[0] != "matplotlib":
        raise
    raise ImportError(
        "lazy.plotting needs matplotlib: pip install 'lazy-tfm[plotting]'"
    ) from error
