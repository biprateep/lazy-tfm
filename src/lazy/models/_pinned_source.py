# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Source code that a backend runs and that is not on PyPI.

PyPI refuses a package whose metadata names a Git URL, so the code of a model
that is only in a repository cannot come with an extra of lazy-tfm. A
:class:`PinnedSource` names the commit of that repository which the backend
was validated on, finds the code and loads it, once per process. A backend
declares its own as ``pinned_source``
(:class:`lazy.models.ContextEnsembleEstimator`).

The source is found, in order, from an environment variable, an installed
distribution (``pip install "<distribution> @ git+<repository>@<commit>"``),
or :meth:`PinnedSource.cache_dir`. When none of them has it, the archive of
the commit is downloaded from GitHub into the cache, once, like a checkpoint:
nothing is installed, so no name reaches the environment. That cached copy may
be shared, so its files are checked against the source's manifest before any
of them runs, and the code runs from a private copy. The commit of any other
source is checked against the pinned one, and a :class:`SourceWarning` says
so when they differ.

Typical usage example:

  source = PinnedSource(
      name="LimiX",
      backend="limix",
      ...,
  )
  modules = source.load()
"""

from __future__ import annotations

import atexit
from collections.abc import Callable, Mapping
import dataclasses
import hashlib
from importlib import metadata
from importlib import util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import types
import urllib.request

from lazy import _home
from lazy import _warnings
from lazy.models import _hub

__all__ = [
    "CACHE_ORIGIN",
    "PinnedSource",
    "Source",
    "SourceWarning",
    "import_package",
    "manifest_of",
]

CACHE_ORIGIN = "lazy's cache"
"""The :attr:`Source.origin` of a source in lazy's cache."""


class SourceWarning(_warnings.LazyWarning):
    """A model's source is not the commit its backend was validated on."""


@dataclasses.dataclass(frozen=True)
class Source:
    """Where a model's source was found.

    Attributes:
        name: What the code is called, such as ``"LimiX"``.
        root: The directory that holds its packages.
        commit: Its git commit, or None when it cannot be told.
        origin: How it was found: an environment variable's name,
            ``"installed <distribution> <version>"``, or
            :data:`CACHE_ORIGIN`.
    """

    name: str
    root: pathlib.Path
    commit: str | None
    origin: str

    @property
    def package(self) -> str:
        """The ``"package"`` label of a provenance: where the code came from.

        ``"<distribution> <version>"`` for an installed source, such as
        ``"ldm-limix 2.0.0"``, ``"LimiX (source checkout at <commit>)"`` for
        a checkout an environment variable names, and ``"LimiX (source
        archive at <commit>)"`` for the cache.
        """
        if self.origin.startswith("installed "):
            return self.origin.removeprefix("installed ")
        kind = "archive" if self.origin == CACHE_ORIGIN else "checkout"
        commit = self.commit or "unknown commit"
        return f"{self.name} (source {kind} at {commit})"

    def provenance(self) -> dict[str, str | None]:
        """What a fitted model's ``provenance_`` records of the source."""
        return {
            "source_commit": self.commit,
            "package": self.package,
            "source_origin": self.origin,
        }


@dataclasses.dataclass(kw_only=True, eq=False)
class PinnedSource:
    """A model's source code, at the commit its backend was validated on.

    Attributes:
        name: What messages and a provenance call the code, ``"LimiX"``.
        backend: The backend that runs it, ``"limix"``, which names its pip
            extra and its folder in lazy's data directory.
        repository: The GitHub repository that publishes it.
        commit: The commit the backend was validated on.
        manifest: The hash of the packages at ``commit`` (:func:`manifest_of`
            of :meth:`files`).
        layouts: Where a source holds the packages that the backend runs:
            each layout maps a package's name to its directory under the
            source's root. The first layout that has every package counts.
        marker: The file, relative to its directory, that shows that a
            package is there, so that a release without it is refused.
        importer: Imports the packages, given each one's directory by name
            (:func:`import_package`), and returns the modules that the
            backend uses.
        env_vars: Environment variables that name a checkout, in the order
            they are read.
        distributions: The names the code's distribution has had.
        dependencies: The top-level modules that the packages import and
            the extra installs.
        branch: The branch that ``commit`` is on, which the check of the
            upstream releases follows; None for the default branch.
        license_note: The license of the code, where it limits what a user
            may do. Every download issues it as a
            :class:`~lazy.models.LicenseWarning`, and ``lazy setup`` skips
            the source unless its command line names the backend.
        warning: The class of the warning about another commit.
    """

    name: str
    backend: str
    repository: str
    commit: str
    manifest: str
    layouts: tuple[Mapping[str, str], ...]
    importer: Callable[[Mapping[str, pathlib.Path]], types.SimpleNamespace]
    env_vars: tuple[str, ...]
    distributions: tuple[str, ...]
    dependencies: frozenset[str]
    marker: str = "__init__.py"
    branch: str | None = None
    license_note: str = ""
    warning: type[SourceWarning] = SourceWarning
    # What load() returned: loading twice would give two copies of every
    # class, which breaks isinstance checks inside the model's own code.
    _loaded: types.SimpleNamespace | None = dataclasses.field(
        default=None, init=False
    )
    # The checked copy that load() imports from. A load that failed is tried
    # again on it: Python keeps the packages it had imported from there.
    _copy: pathlib.Path | None = dataclasses.field(default=None, init=False)
    # Roots an environment variable named after the load, already warned of.
    _ignored: set[pathlib.Path] = dataclasses.field(
        default_factory=set, init=False
    )
    # Held through load(): two threads loading at once would load it twice.
    _lock: threading.Lock = dataclasses.field(
        default_factory=threading.Lock, init=False
    )

    @property
    def archive(self) -> str:
        """GitHub's archive of ``commit``, which :meth:`fetch` downloads."""
        return f"{self.repository}/archive/{self.commit}.tar.gz"

    def locate(self, *, download: bool = True) -> Source:
        """Finds the source, without importing any of it.

        Args:
            download: Download the source into :meth:`cache_dir` when
                nothing else has it. Off, or with ``$HF_HUB_OFFLINE`` set, a
                source that is not already there is an error.

        Returns:
            Where it is, and at which commit.

        Raises:
            ImportError: If no source is found or can be downloaded, or an
                environment variable or an installed distribution names one
                without the packages.
        """
        for variable in self.env_vars:
            value = os.environ.get(variable)
            if value:
                root = pathlib.Path(value).expanduser().resolve()
                if not self.packages(root):
                    raise ImportError(
                        f"${variable}={value} does not hold {self.name}'s "
                        f"{self._layout_note()}. {self._hint()}"
                    )
                return self._source(root, _git_commit(root), f"${variable}")
        distribution = self._installed()
        if distribution is None:
            root = self.cache_dir()
            if not self.packages(root):
                if not download or _offline():
                    raise ImportError(
                        f"{self.name}'s source is not in {root}, and "
                        f"downloading it is off. {self._hint()}"
                    )
                self.fetch()
            return self._source(root, self.commit, CACHE_ORIGIN)
        root = pathlib.Path(str(distribution.locate_file("")))
        if not self.packages(root):
            raise ImportError(
                f"the installed {distribution.metadata['Name']} "
                f"{distribution.version} at {root} lacks {self.name}'s "
                f"{self._layout_note()}. Uninstall it, and lazy finds the "
                f"source elsewhere. {self._hint()}"
            )
        return self._source(
            root,
            _installed_commit(distribution),
            f"installed {distribution.metadata['Name']} {distribution.version}",
        )

    def cache_dir(self) -> pathlib.Path:
        """Where :meth:`fetch` unpacks the source.

        ``<backend>/<commit>`` under :func:`lazy.datasets.data_home`, so
        ``$LAZY_DATA_HOME`` moves it with the catalogs.

        Returns:
            The directory, which holds the source once :meth:`fetch` has
            run.
        """
        return _home.data_home() / self.backend / self.commit

    def fetch(self) -> pathlib.Path:
        """Downloads the source at ``commit`` into the cache.

        A no-op when it is already there. The archive is unpacked next to
        :meth:`cache_dir` and moved into place whole, so an interrupted
        download never leaves a half-written source behind.

        Returns:
            :meth:`cache_dir`.

        Raises:
            ImportError: If the download fails, or the archive does not hold
                the packages of ``commit``.
        """
        root = self.cache_dir()
        if self.packages(root):
            return root
        if self.license_note:
            _warnings.warn(
                f"Downloading {self.name}'s code. {self.license_note} Using "
                "it accepts that license.",
                _hub.LicenseWarning,
            )
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as scratch:
            archive = pathlib.Path(scratch) / "source.tar.gz"
            try:
                with (
                    urllib.request.urlopen(
                        self.archive, timeout=60
                    ) as response,
                    archive.open("wb") as f,
                ):
                    shutil.copyfileobj(response, f)
            except OSError as error:  # urllib's URLError is an OSError.
                raise ImportError(
                    f"could not download {self.name}'s source from "
                    f"{self.archive}: {error}. {self._hint()}"
                ) from error
            unpacked = pathlib.Path(scratch) / "unpacked"
            with tarfile.open(archive) as tar:
                tar.extractall(unpacked, filter="data")
            # GitHub's archive holds one directory, <repository>-<commit>.
            tops = list(unpacked.iterdir())
            if len(tops) != 1 or not self.packages(tops[0]):
                raise ImportError(
                    f"the archive {self.archive} does not hold {self.name}'s "
                    f"{self._layout_note()}."
                )
            if manifest_of(self.files(tops[0])) != self.manifest:
                raise ImportError(
                    f"the archive {self.archive} does not hold the "
                    f"{self.name} code lazy was validated on: its files "
                    f"differ from commit {self.commit}."
                )
            try:
                tops[0].rename(root)
            except OSError:
                if not self.packages(root):  # Not another process's download.
                    raise
        return root

    def load(self) -> types.SimpleNamespace:
        """Loads the packages, and keeps them for the rest of the process.

        Later calls return them without looking for the source again, and
        warn if an environment variable has since come to name another
        checkout.

        Returns:
            What ``importer`` returned, with ``source`` (a :class:`Source`).

        Raises:
            ImportError: If one of ``dependencies`` is missing, or the
                source cannot be found.
        """
        with self._lock:
            if self._loaded is not None:
                self._warn_if_redirected(self._loaded.source)
                return self._loaded
            missing = self.missing()
            if missing:
                raise ImportError(
                    f"the {self.backend} backend needs {missing[0]!r}, one of "
                    f"{self.name}'s dependencies, which is not installed. "
                    "Install them with pip install "
                    f"'lazy-tfm[{self.backend}]'.",
                    name=missing[0],
                )
            source = self.locate()
            if source.commit != self.commit:
                _warnings.warn(
                    f"{self.name} source at {source.root} ({source.origin}) is "
                    f"at commit {source.commit or 'unknown'}; lazy was "
                    f"validated on {self.commit}. Results may differ.",
                    self.warning,
                )
            # lazy's own cache may be shared, so its code runs only once
            # checked, and from a private copy: Python would also run a
            # bytecode file planted beside the sources.
            root = (
                self._checked_copy(source.root)
                if source.origin == CACHE_ORIGIN
                else source.root
            )
            loaded = self.importer(self.packages(root))
            loaded.source = source
            self._loaded = loaded
            return loaded

    def setup(self, *, dry_run: bool) -> bool:
        """Downloads the source into the cache, if nothing else has it.

        A model otherwise downloads it on first use; ``lazy setup`` runs it
        ahead, which warms the cache before going offline.

        Args:
            dry_run: Say what would be downloaded, and download nothing.

        Returns:
            Whether the source is there, or would be after a dry run; True
            when the extra is not installed.
        """
        if self.missing():
            print(
                f"{self.name}: not installed, skipped "
                f"('lazy-tfm[{self.backend}]' adds it)."
            )
            return True
        try:
            source = self.locate(download=False)
        except ImportError:
            print(f"{self.name}: downloading its source from {self.archive}")
            if dry_run:
                return True
            try:
                source = self.locate()
            except ImportError as error:
                print(f"{self.name}: {error}")
                return False
        print(f"{self.name}: source at {source.root} ({source.origin}).")
        return True

    def missing(self) -> list[str]:
        """The ``dependencies`` that are not installed, sorted."""
        return [
            module
            for module in sorted(self.dependencies)
            if util.find_spec(module) is None
        ]

    def packages(self, root: pathlib.Path) -> dict[str, pathlib.Path]:
        """The packages that the backend runs, under ``root``.

        Returns:
            Each package's directory, by its name in ``layouts``, in the
            first layout that has them all; empty when none does.
        """
        for layout in self.layouts:
            found = {name: root / path for name, path in layout.items()}
            if all((path / self.marker).is_file() for path in found.values()):
                return found
        return {}

    def files(self, root: pathlib.Path) -> list[tuple[str, bytes]]:
        """The packages' files under ``root``, without bytecode caches.

        Returns:
            ``(path, contents)`` pairs, the path relative to ``root`` with
            ``/`` separators, sorted by path.
        """
        found = []
        for directory in self.packages(root).values():
            for path in directory.rglob("*"):
                name = path.relative_to(root)
                if path.is_file() and "__pycache__" not in name.parts:
                    found.append((name.as_posix(), path.read_bytes()))
        return sorted(found)

    def _source(
        self, root: pathlib.Path, commit: str | None, origin: str
    ) -> Source:
        """The :class:`Source` found at ``root``."""
        return Source(self.name, root, commit, origin)

    def _installed(self) -> metadata.Distribution | None:
        """The installed distribution, under any of its names."""
        for name in self.distributions:
            try:
                return metadata.distribution(name)
            except metadata.PackageNotFoundError:
                continue
        return None

    def _layout_note(self) -> str:
        """The files that show a source is whole, for the error messages."""
        return ", or ".join(
            " and ".join(f"{path}/{self.marker}" for path in layout.values())
            for layout in self.layouts
        )

    def _hint(self) -> str:
        """How to get the source, for the error messages."""
        return (
            f"The {self.backend} backend needs {self.name}'s source. lazy "
            f"downloads it from {self.archive} on first use; on a machine "
            "without a network, run "
            f'lazy.download_checkpoint("{self.backend}") on one with a '
            f"network first, or point ${self.env_vars[0]} at a checkout. Its "
            f"dependencies come with pip install 'lazy-tfm[{self.backend}]'."
        )

    def _warn_if_redirected(self, source: Source) -> None:
        """Warns, once per root, when the environment names another source."""
        for variable in self.env_vars:
            value = os.environ.get(variable)
            if not value:
                continue
            root = pathlib.Path(value).expanduser().resolve()
            if root != source.root and root not in self._ignored:
                self._ignored.add(root)
                _warnings.warn(
                    f"${variable}={value} names another {self.name} source "
                    f"than the one this process loaded, {source.root} "
                    f"({source.origin}); {self.name}'s code cannot be loaded "
                    "twice, so it keeps using that one. Restart Python to "
                    "switch.",
                    self.warning,
                )
            return

    def _checked_copy(self, root: pathlib.Path) -> pathlib.Path:
        """Copies the cached packages into a private directory, once checked.

        The copy is written from the bytes that were hashed, and removed
        when the process exits; tracebacks into the model's code point into
        it. The process makes it once.

        Args:
            root: lazy's cached source.

        Returns:
            The private copy, which holds the packages.

        Raises:
            ImportError: If the cached files are not those of ``commit``.
        """
        if self._copy is not None:
            return self._copy
        again = (
            f"Delete {root} and run "
            f'lazy.download_checkpoint("{self.backend}") again.'
        )
        try:
            files = self.files(root)
        except OSError as error:
            raise ImportError(
                f"cannot read {self.name}'s source in {root}: {error}. {again}"
            ) from error
        if manifest_of(files) != self.manifest:
            raise ImportError(
                f"{self.name}'s source in {root} is not the code of commit "
                f"{self.commit}: its files were changed after download. "
                f"{again}"
            )
        copy = pathlib.Path(tempfile.mkdtemp(prefix=f"lazy-{self.backend}-"))
        owner = os.getpid()

        def remove() -> None:
            """Removes the copy, but not from a forked child exiting first."""
            if os.getpid() == owner:
                shutil.rmtree(copy, ignore_errors=True)

        atexit.register(remove)
        for name, data in files:
            path = copy / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self._copy = copy
        return copy


def manifest_of(files: list[tuple[str, bytes]]) -> str:
    """The hash that pins a source's code.

    Args:
        files: What :meth:`PinnedSource.files` returned.

    Returns:
        The SHA-256 of one line per file: its path, a tab and the SHA-256
        of its contents.
    """
    lines = "".join(
        f"{name}\t{hashlib.sha256(data).hexdigest()}\n" for name, data in files
    )
    return hashlib.sha256(lines.encode()).hexdigest()


def import_package(name: str, directory: pathlib.Path) -> None:
    """Imports ``directory`` as the package ``name``, with no ``sys.path`` edit.

    Args:
        name: The dotted name to import it under; its parent, if it has one,
            must be in ``sys.modules``.
        directory: The package's directory, which holds its ``__init__.py``.

    Raises:
        ImportError: If Python cannot load it.
    """
    if name in sys.modules:
        return
    spec = util.spec_from_file_location(
        name,
        directory / "__init__.py",
        submodule_search_locations=[str(directory)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {directory} as {name}")
    module = util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise


def _offline() -> bool:
    """Whether ``$HF_HUB_OFFLINE`` asks for no downloads, as for weights."""
    value = os.environ.get("HF_HUB_OFFLINE", "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _git_commit(root: pathlib.Path) -> str | None:
    """The checkout's HEAD commit, or None outside a git repository."""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _installed_commit(distribution: metadata.Distribution) -> str | None:
    """The commit a ``pip install git+...`` recorded, or None."""
    text = distribution.read_text("direct_url.json")
    if not text:
        return None
    try:
        record = json.loads(text)
    except json.JSONDecodeError:
        return None
    commit = record.get("vcs_info", {}).get("commit_id")
    return commit if isinstance(commit, str) else None
