# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Checks of pyproject.toml against uv.lock, run from a repository checkout.

The source distribution leaves this module out, since it does not ship
uv.lock: distributors run the other packaging tests from the sdist.
"""

import pathlib
import tomllib

from packaging import requirements
from packaging import specifiers
from packaging import utils
from packaging import version

from lazy.models import _hub

PYPROJECT = tomllib.loads(
    (pathlib.Path(__file__).parents[2] / "pyproject.toml").read_text()
)

OTHER_PACKAGES = frozenset(
    {
        "einops",
        "lazy-tfm",
        "matplotlib",
        "nvtx",
        "psutil",
        "pyarrow",
        "qp-prob",
        "safetensors",
        "torch",
        "torchvision",
    }
)
"""The packages of the extras that compute no prediction, left without a cap.

Every other package of an extra computes one, and requires its locked release.
"""

PREDICTION_PACKAGES = frozenset(
    spec.package for spec in _hub.CHECKPOINTS.values()
)
"""Backend distribution names whose base or extra pin tracks uv.lock."""


def test_each_prediction_package_requires_its_locked_minor_release():
    """An install runs the release that CI and the golden files use."""
    lock = pathlib.Path(__file__).parents[2] / "uv.lock"
    locked = {
        package["name"]: version.Version(package["version"])
        for package in tomllib.loads(lock.read_text())["package"]
    }
    all_lines = []
    for line in PYPROJECT["project"]["dependencies"]:
        name = utils.canonicalize_name(requirements.Requirement(line).name)
        if name in PREDICTION_PACKAGES:
            all_lines.append(line)
    for lines in PYPROJECT["project"]["optional-dependencies"].values():
        all_lines.extend(lines)
    for line in all_lines:
        requirement = requirements.Requirement(line)
        name = utils.canonicalize_name(requirement.name)
        if name in OTHER_PACKAGES:
            continue
        lower = locked[name]
        expected = specifiers.SpecifierSet(
            f">={lower},<{lower.major}.{lower.minor + 1}"
        )
        assert requirement.specifier == expected, line
