# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Root pytest hooks for parallel test execution."""

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Pre-imports ``lazy`` in an xdist controller before workers connect.

    ``pytest-xdist`` unserializes worker warnings on concurrent ``execnet``
    receiver threads. Importing ``lazy`` once on the main thread avoids a
    two-thread import race between ``lazy`` and ``lazy.models``.
    """
    if getattr(config.option, "numprocesses", None) and not hasattr(
        config, "workerinput"
    ):
        import lazy  # noqa: F401, PLC0415 - xdist controller only.
