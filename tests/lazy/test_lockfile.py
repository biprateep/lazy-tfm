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

PYPROJECT = tomllib.loads(
    (pathlib.Path(__file__).parents[2] / "pyproject.toml").read_text()
)

OTHER_PACKAGES = frozenset(
    {
        "einops",
        "lazy-tfm",
        "nvtx",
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


def test_each_prediction_package_requires_its_locked_minor_release():
    """An install runs the release that CI and the golden files use."""
    lock = pathlib.Path(__file__).parents[2] / "uv.lock"
    locked = {
        package["name"]: version.Version(package["version"])
        for package in tomllib.loads(lock.read_text())["package"]
    }
    for lines in PYPROJECT["project"]["optional-dependencies"].values():
        for line in lines:
            requirement = requirements.Requirement(line)
            name = utils.canonicalize_name(requirement.name)
            if name in OTHER_PACKAGES:
                continue
            lower = locked[name]
            expected = specifiers.SpecifierSet(
                f">={lower},<{lower.major}.{lower.minor + 1}"
            )
            assert requirement.specifier == expected, line
