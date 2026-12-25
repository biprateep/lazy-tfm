# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey

import pathlib
import subprocess
import sys
import tomllib

from packaging import requirements
from packaging import utils
import pytest

import lazy
from lazy.models import kumo
from lazy.models import tabfm

PYPROJECT = tomllib.loads(
    (pathlib.Path(__file__).parents[2] / "pyproject.toml").read_text()
)


def test_importing_lazy_loads_the_dataset_modules_on_first_access():
    """``lazy.datasets`` and ``lazy.selection`` load when first accessed."""
    code = (
        "import sys, lazy\n"
        "heavy = {'h5py', 'lazy.datasets', 'lazy.selection', "
        "'sklearn.datasets'}\n"
        "print(sorted(heavy & set(sys.modules)))\n"
        "print(lazy.datasets.data_home.__name__, lazy.selection.__name__)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split("\n")[:2] == ["[]", "data_home lazy.selection"]


def test_an_unknown_attribute_of_lazy_raises_attribute_error():
    with pytest.raises(AttributeError, match="no_such_name"):
        lazy.no_such_name  # noqa: B018 - the access is the test.


def test_public_api_is_importable():
    """Every name in __all__ actually resolves."""
    for name in lazy.__all__:
        assert hasattr(lazy, name), name


NOT_IN_ALL = {
    "tabpoint": "its code's licence restricts commercial use",
    "tirex": "its package's own licence restricts commercial use",
}
"""The extras that ``all`` leaves out, with the reason for each."""


def test_the_all_extra_installs_every_other_extra():
    """Every extra but those in :data:`NOT_IN_ALL`."""
    extras = PYPROJECT["project"]["optional-dependencies"]
    (requirement,) = extras["all"]
    named = requirement.partition("[")[2].rstrip("]").split(",")
    assert sorted(named) == sorted(set(extras) - {"all", *NOT_IN_ALL})


def test_lazy_setup_installs_the_tabfm_commit_uv_pins():
    """``lazy setup`` and a uv checkout get the same TabFM build."""
    pyproject = pathlib.Path(__file__).parents[2] / "pyproject.toml"
    config = tomllib.loads(pyproject.read_text())
    source = config["tool"]["uv"]["sources"]["tabfm"]
    assert tabfm.REPOSITORY_BUILD.endswith(
        f"git+{source['git']}@{source['rev']}"
    )
    assert config["project"]["scripts"]["lazy"] == "lazy._cli:main"


def test_the_published_requirements_hold_no_direct_url():
    """PyPI refuses an upload whose metadata has a direct URL in it.

    The wheel's Requires-Dist lines are exactly these requirements; the
    dependency groups and [tool.uv.sources] are never published.
    """
    project = PYPROJECT["project"]
    published = list(project["dependencies"])
    for extra in project["optional-dependencies"].values():
        published.extend(extra)
    for line in published:
        assert requirements.Requirement(line).url is None, line


def test_lazy_setup_kumo_installs_a_release_the_kumo_extra_allows():
    """The deprecated command and the extra agree on Kumo's package."""
    (line,) = PYPROJECT["project"]["optional-dependencies"]["kumo"]
    (pin,) = requirements.Requirement(kumo._VALIDATED_RELEASE).specifier
    assert requirements.Requirement(line).specifier.contains(pin.version)


def _requirement_names(lines):
    return {
        utils.canonicalize_name(requirements.Requirement(line).name)
        for line in lines
    }


def test_base_dependencies_include_tabpfn_and_leave_plotting_optional():
    project = PYPROJECT["project"]
    base = _requirement_names(project["dependencies"])
    extras = project["optional-dependencies"]
    assert "tabpfn" in base
    assert "matplotlib" not in base
    assert "tabpfn" in extras
    assert "matplotlib" in _requirement_names(extras["plotting"])


def test_importing_lazy_does_not_import_matplotlib_or_tabpfn():
    code = (
        "import sys, lazy\n"
        "deferred = {'matplotlib', 'lazy.plotting', 'tabpfn', 'torch'}\n"
        "print(sorted(deferred & set(sys.modules)))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


def test_plotting_import_without_matplotlib_names_the_plotting_extra():
    code = (
        "import importlib.abc, sys\n"
        "class Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] == 'matplotlib':\n"
        "            raise ModuleNotFoundError(\n"
        "                f'No module named {fullname!r}', name=fullname\n"
        "            )\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import lazy\n"
        "for mod in ('lazy.plotting', 'lazy.plotting.diagnostics', "
        "'lazy.plotting.classes', 'lazy.plotting.display'):\n"
        "    try:\n"
        "        __import__(mod)\n"
        "    except ImportError as exc:\n"
        "        msg = str(exc)\n"
        "        assert \"pip install 'lazy-tfm[plotting]'\" in msg, msg\n"
        "    else:\n"
        "        raise AssertionError(f'{mod} imported without matplotlib')\n"
        "class BrokenTransitive(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'matplotlib':\n"
        "            raise ImportError('broken transitive', name='other_dep')\n"
        "sys.meta_path[0] = BrokenTransitive()\n"
        "try:\n"
        "    from lazy import plotting\n"
        "except ImportError as exc:\n"
        "    assert exc.name == 'other_dep'\n"
        "    assert 'lazy-tfm[plotting]' not in str(exc)\n"
        "else:\n"
        "    raise AssertionError('expected ImportError')\n"
    )
    subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )


def test_legacy_readme_logo_files_exist_for_released_pypi_pages():
    """Released READMEs and PyPI 0.8.0 load these two names from ``main``."""
    static_dir = pathlib.Path(__file__).parents[2] / "docs" / "_static"
    for name in ("lazy-logo.svg", "lazy-logo-white.svg"):
        path = static_dir / name
        assert path.is_file(), name
        assert "<svg" in path.read_text(encoding="utf-8"), name
