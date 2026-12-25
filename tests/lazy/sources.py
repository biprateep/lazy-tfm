# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Whether a backend's pinned source is at hand, for the tests that need it."""

from importlib import util


def present(source):
    """Whether a pinned source and its dependencies are here.

    Checked without downloading. A source cached by ``lazy setup`` in an
    environment without the backend's extra cannot import, so it counts as
    absent. Not cached: a test that runs earlier may download the source.

    Args:
        source: The :class:`lazy.models._pinned_source.PinnedSource`.

    Returns:
        True when ``source.locate`` finds it and every package in
        ``source.dependencies`` is installed.
    """
    if any(util.find_spec(name) is None for name in source.dependencies):
        return False
    try:
        source.locate(download=False)
    except ImportError:
        return False
    return True
