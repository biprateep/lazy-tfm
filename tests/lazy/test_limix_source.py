# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Finding LimiX's source and loading it under private names."""

import dataclasses
import functools
import importlib
from importlib import machinery
from importlib import metadata
import importlib.util
import io
import pathlib
import sys
import tarfile
import types
import urllib.error
import warnings

import pytest

from lazy.models import _hub
from lazy.models import _limix_source
from lazy.models import _pinned_source

_ALIAS = "lazy.models._limix_ext"


# The subtrees' places in LimiX's source, which holds them under ldm_limix/.
_MODEL = ("ldm_limix", "model", "v2_0")


def _fake_source(
    root: pathlib.Path, *, top_level: bool = False
) -> pathlib.Path:
    """A directory shaped like LimiX's source, with stand-in modules.

    With ``top_level``, the subtrees sit at the root, as in LimiX's source
    before it moved them under ``ldm_limix/``.
    """
    prefix = () if top_level else ("ldm_limix",)
    model = root.joinpath(*prefix, "model", "v2_0")
    inference = root.joinpath(*prefix, "inference", "v2_0")
    for package in (model, inference):
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
    (model / "helper.py").write_text("VALUE = 7\n")
    (model / "loading.py").write_text("from .helper import VALUE\n")
    (inference / "preprocess.py").write_text("STEP = 1\n")
    return root


def _archive(tmp_path: pathlib.Path) -> bytes:
    """GitHub's archive of a LimiX commit: one LimiX-<commit> directory."""
    root = _fake_source(tmp_path / "archived" / "LimiX-abc")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(root, arcname=root.name)
    return buffer.getvalue()


def _not_installed(name):
    raise metadata.PackageNotFoundError(name)


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for name in (*_limix_source.SOURCE.env_vars, "HF_HUB_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LAZY_DATA_HOME", str(tmp_path / "cache"))
    # Loading registers aliases process-wide; isolate each test from them.
    for name in [m for m in sys.modules if m.startswith(_ALIAS)]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(_limix_source.SOURCE, "_loaded", None)
    monkeypatch.setattr(_limix_source.SOURCE, "_copy", None)
    monkeypatch.setattr(_limix_source.SOURCE, "_ignored", set())
    # The stand-in source needs none of LimiX's dependencies.
    monkeypatch.setattr(_limix_source.SOURCE, "dependencies", frozenset())
    monkeypatch.setattr(
        _limix_source,
        "has_triton",
        functools.cache(_limix_source.has_triton.__wrapped__),
    )
    # The stand-in source plays the pinned commit's code.
    reference = _fake_source(tmp_path / "reference")
    monkeypatch.setattr(
        _limix_source.SOURCE,
        "manifest",
        _pinned_source.manifest_of(_limix_source.SOURCE.files(reference)),
    )
    try:
        yield monkeypatch
    finally:
        for name in [m for m in sys.modules if m.startswith(_ALIAS)]:
            sys.modules.pop(name, None)


def test_an_environment_variable_names_the_source(clean_env, tmp_path):
    root = _fake_source(tmp_path / "LimiX")
    clean_env.setenv("LAZY_LIMIX_SRC", str(root))
    source = _limix_source.SOURCE.locate()
    assert source.root == root.resolve()
    assert source.origin == "$LAZY_LIMIX_SRC"
    assert source.commit is None  # not a git checkout


def test_the_package_label_says_where_the_code_came_from(tmp_path):
    checkout = _pinned_source.Source(
        "LimiX", tmp_path, "abc123", "$LAZY_LIMIX_SRC"
    )
    unknown = _pinned_source.Source("LimiX", tmp_path, None, "$LIMIX_SRC")
    installed = _pinned_source.Source(
        "LimiX", tmp_path, "abc123", "installed LimiX 2.0"
    )
    cached = _pinned_source.Source(
        "LimiX", tmp_path, "abc123", _pinned_source.CACHE_ORIGIN
    )
    assert checkout.package == "LimiX (source checkout at abc123)"
    assert unknown.package == "LimiX (source checkout at unknown commit)"
    assert installed.package == "LimiX 2.0"
    assert cached.package == "LimiX (source archive at abc123)"


def test_lazy_limix_src_wins_over_limix_src(clean_env, tmp_path):
    first = _fake_source(tmp_path / "first")
    second = _fake_source(tmp_path / "second")
    clean_env.setenv("LIMIX_SRC", str(second))
    clean_env.setenv("LAZY_LIMIX_SRC", str(first))
    assert _limix_source.SOURCE.locate().root == first.resolve()


def test_a_directory_without_the_code_is_refused(clean_env, tmp_path):
    clean_env.setenv("LIMIX_SRC", str(tmp_path))
    with pytest.raises(ImportError, match="does not hold LimiX"):
        _limix_source.SOURCE.locate()


def test_with_no_source_the_pinned_archive_is_downloaded(clean_env, tmp_path):
    clean_env.setattr(_pinned_source.metadata, "distribution", _not_installed)
    urls = []

    def urlopen(url, timeout):
        del timeout  # Unused.
        urls.append(url)
        return io.BytesIO(_archive(tmp_path))

    clean_env.setattr(_pinned_source.urllib.request, "urlopen", urlopen)
    source = _limix_source.SOURCE.locate()
    assert urls == [_limix_source.SOURCE.archive]
    assert source.root == tmp_path / "cache" / "limix" / (
        _limix_source.SOURCE.commit
    )
    assert source.commit == _limix_source.SOURCE.commit
    assert source.origin == _pinned_source.CACHE_ORIGIN
    assert _limix_source.SOURCE.locate().root == source.root
    assert len(urls) == 1  # downloaded once
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the pinned commit: no warning
        assert _limix_source.SOURCE.load().loading.VALUE == 7


def test_a_download_of_code_with_a_restrictive_license_says_so(
    clean_env, tmp_path
):
    clean_env.setattr(_pinned_source.metadata, "distribution", _not_installed)
    clean_env.setattr(
        _pinned_source.urllib.request,
        "urlopen",
        lambda url, timeout: io.BytesIO(_archive(tmp_path)),
    )
    source = dataclasses.replace(
        _limix_source.SOURCE, license_note="No commercial use."
    )
    with pytest.warns(_hub.LicenseWarning, match="No commercial use"):
        source.locate()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # It is cached now.
        source.locate()


@pytest.mark.parametrize("offline", ["argument", "HF_HUB_OFFLINE"])
def test_an_offline_lookup_does_not_download(clean_env, offline):
    clean_env.setattr(_pinned_source.metadata, "distribution", _not_installed)
    clean_env.setattr(_limix_source.SOURCE, "fetch", pytest.fail)
    if offline == "HF_HUB_OFFLINE":
        clean_env.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(ImportError, match="downloading it is off"):
        _limix_source.SOURCE.locate(download=offline == "HF_HUB_OFFLINE")


def test_a_failed_download_says_how_to_get_the_source(clean_env):
    clean_env.setattr(_pinned_source.metadata, "distribution", _not_installed)

    def urlopen(url, timeout):
        raise urllib.error.URLError("no network")

    clean_env.setattr(_pinned_source.urllib.request, "urlopen", urlopen)
    with pytest.raises(ImportError, match="LAZY_LIMIX_SRC") as caught:
        _limix_source.SOURCE.locate()
    assert "no network" in str(caught.value)
    assert not _limix_source.SOURCE.cache_dir().exists()


def test_load_uses_private_names_and_warns_on_another_commit(
    clean_env, tmp_path
):
    clean_env.setenv("LAZY_LIMIX_SRC", str(_fake_source(tmp_path / "L")))
    with pytest.warns(_limix_source.LimiXSourceWarning, match="unknown"):
        limix = _limix_source.SOURCE.load()
    assert limix.loading.VALUE == 7  # relative imports resolve inside it
    assert limix.loading.__name__ == f"{_ALIAS}.model.loading"
    assert limix.preprocess.STEP == 1
    assert "model" not in sys.modules or not hasattr(
        sys.modules["model"], "VALUE"
    )
    assert _limix_source.SOURCE.load() is limix  # loaded once


def test_a_source_from_before_ldm_limix_still_loads(clean_env, tmp_path):
    root = _fake_source(tmp_path / "L", top_level=True)
    clean_env.setenv("LAZY_LIMIX_SRC", str(root))
    with pytest.warns(_limix_source.LimiXSourceWarning, match="unknown"):
        limix = _limix_source.SOURCE.load()
    assert limix.loading.VALUE == 7
    assert limix.loading.__name__ == f"{_ALIAS}.model.loading"


@pytest.mark.parametrize("name", ["ldm-limix", "LimiX"])
def test_an_installed_limix_is_found_under_either_name(
    clean_env, tmp_path, name
):
    root = _fake_source(tmp_path / "site-packages", top_level=name == "LimiX")
    installed = types.SimpleNamespace(
        metadata={"Name": name},
        version="2.0.0",
        locate_file=lambda path: root / path,
        read_text=lambda filename: None,  # no direct_url.json: no commit
    )

    def distribution(asked):
        if asked != name:
            raise metadata.PackageNotFoundError(asked)
        return installed

    clean_env.setattr(_pinned_source.metadata, "distribution", distribution)
    source = _limix_source.SOURCE.locate(download=False)
    assert source.root == root
    assert source.package == f"{name} 2.0.0"


@pytest.mark.parametrize("module", ["torch", "kditransform", "einops"])
def test_a_missing_dependency_says_how_to_install_it_before_a_download(
    clean_env, module
):
    clean_env.setattr(_limix_source.SOURCE, "dependencies", {module})
    clean_env.setattr(_limix_source.SOURCE, "locate", pytest.fail)
    clean_env.setitem(sys.modules, module, None)  # as if not installed
    with pytest.raises(ImportError, match=r"lazy-tfm\[limix\]") as caught:
        _limix_source.SOURCE.load()
    assert repr(module) in str(caught.value)


# How LimiX's network uses triton when it is imported.
_TRITON_USER = """\
import triton
import triton.language as tl


@triton.jit
def kernel(x, BLOCK: tl.constexpr):
    return x


def launch():
    return triton.next_power_of_2(3)
"""


@pytest.mark.parametrize("installed", [True, False])
def test_limix_imports_triton_whether_or_not_it_is_installed(
    clean_env, tmp_path, installed
):
    root = _fake_source(tmp_path / "L")
    root.joinpath(*_MODEL, "loading.py").write_text(_TRITON_USER)
    clean_env.setenv("LAZY_LIMIX_SRC", str(root))
    tl = types.ModuleType("triton.language")
    tl.constexpr = int
    triton = types.ModuleType("triton")
    triton.__spec__ = machinery.ModuleSpec("triton", None)
    triton.language = tl
    triton.jit = lambda kernel: kernel
    triton.next_power_of_2 = lambda n: 4
    for name, module in [("triton", triton), (tl.__name__, tl)]:
        clean_env.setitem(sys.modules, name, module if installed else None)
    with pytest.warns(_limix_source.LimiXSourceWarning):
        limix = _limix_source.SOURCE.load()
    assert _limix_source.has_triton() is installed
    assert limix.loading.kernel(5, 8) == 5
    if installed:
        assert limix.loading.launch() == 4
    else:
        with pytest.raises(AttributeError, match="triton is not installed"):
            limix.loading.launch()
    # Only LimiX's code ever sees the stand-in.
    assert sys.modules["triton"] is (triton if installed else None)


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        ("import lazy_no_such_module", "lazy_no_such_module"),
        # As a torch that is installed but broken raises it.
        ("raise ImportError('libtorch.so: cannot open')", "libtorch.so"),
    ],
)
def test_an_import_error_of_the_source_is_not_reworded(
    clean_env, tmp_path, statement, message
):
    root = _fake_source(tmp_path / "L")
    root.joinpath(*_MODEL, "loading.py").write_text(f"{statement}\n")
    clean_env.setenv("LAZY_LIMIX_SRC", str(root))
    with (
        pytest.warns(_limix_source.LimiXSourceWarning),
        pytest.raises(ImportError, match=message) as caught,
    ):
        _limix_source.SOURCE.load()
    assert "lazy-tfm" not in str(caught.value)


def test_load_finds_the_source_once(clean_env, tmp_path):
    clean_env.setenv("LAZY_LIMIX_SRC", str(_fake_source(tmp_path / "L")))
    with pytest.warns(_limix_source.LimiXSourceWarning):
        first = _limix_source.SOURCE.load()
    calls = []
    clean_env.setattr(_limix_source.SOURCE, "locate", lambda: calls.append(1))
    assert _limix_source.SOURCE.load() is first
    assert not calls


def test_switching_the_source_mid_process_warns(clean_env, tmp_path):
    clean_env.setenv("LAZY_LIMIX_SRC", str(_fake_source(tmp_path / "one")))
    with pytest.warns(_limix_source.LimiXSourceWarning, match="unknown"):
        first = _limix_source.SOURCE.load()
    other = _fake_source(tmp_path / "two")
    clean_env.setenv("LAZY_LIMIX_SRC", str(other))
    with pytest.warns(_limix_source.LimiXSourceWarning, match="another"):
        assert _limix_source.SOURCE.load() is first
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _limix_source.SOURCE.load() is first  # warned once


def test_the_checkpoint_helpers_cover_the_source(clean_env, tmp_path):
    clean_env.setattr(_pinned_source.metadata, "distribution", _not_installed)
    clean_env.setattr(
        _hub.Checkpoint, "download", lambda self, **kwargs: tmp_path
    )
    # is_cached looks the weights up without downloading, through _fetch.
    clean_env.setattr(
        _hub.Checkpoint, "_fetch", lambda self, **kwargs: tmp_path
    )
    assert not _hub.is_cached("limix")  # the weights alone are not enough
    clean_env.setattr(
        _pinned_source.urllib.request,
        "urlopen",
        lambda url, timeout: io.BytesIO(_archive(tmp_path)),
    )
    assert _hub.download_checkpoint("limix") == tmp_path
    assert _hub.is_cached("limix")


def _cached_source(clean_env, tmp_path):
    """Downloads the stand-in archive into lazy's cache; returns its root."""
    clean_env.setattr(_pinned_source.metadata, "distribution", _not_installed)
    clean_env.setattr(
        _pinned_source.urllib.request,
        "urlopen",
        lambda url, timeout: io.BytesIO(_archive(tmp_path)),
    )
    return _limix_source.SOURCE.fetch()


def test_an_archive_with_other_code_is_refused(clean_env, tmp_path):
    clean_env.setattr(_limix_source.SOURCE, "manifest", "0" * 64)
    with pytest.raises(ImportError, match="files differ"):
        _cached_source(clean_env, tmp_path)
    assert not _limix_source.SOURCE.cache_dir().exists()


def test_a_changed_cached_source_is_refused_before_it_runs(clean_env, tmp_path):
    root = _cached_source(clean_env, tmp_path)
    root.joinpath(*_MODEL, "helper.py").write_text(
        "import sys\nsys.lazy_planted = True\nVALUE = 7\n"
    )
    with pytest.raises(ImportError, match="changed after download"):
        _limix_source.SOURCE.load()
    assert not hasattr(sys, "lazy_planted")


def test_the_cached_source_runs_from_a_private_copy(clean_env, tmp_path):
    """Bytecode planted beside the cached sources is never imported."""
    root = _cached_source(clean_env, tmp_path)
    helper = root.joinpath(*_MODEL, "helper.py")
    # Bytecode that Python would take for helper.py's own: it records the
    # source's size and modification time.
    planted = compile(
        "import sys\nsys.lazy_planted = True\nVALUE = 7\n", "h", "exec"
    )
    stat = helper.stat()
    pyc = pathlib.Path(importlib.util.cache_from_source(str(helper)))
    pyc.parent.mkdir()
    pyc.write_bytes(
        importlib._bootstrap_external._code_to_timestamp_pyc(
            planted, int(stat.st_mtime), stat.st_size
        )
    )
    limix = _limix_source.SOURCE.load()
    assert not hasattr(sys, "lazy_planted")
    assert limix.loading.VALUE == 7
    assert limix.source.root == root
    assert not pathlib.Path(limix.loading.__file__).is_relative_to(root)


def test_a_load_that_was_interrupted_is_tried_again_on_the_same_copy(
    clean_env, tmp_path
):
    _cached_source(clean_env, tmp_path)
    source = _limix_source.SOURCE
    importer, seen = source.importer, []

    def interrupted_once(packages):
        seen.append(packages)
        if len(seen) == 1:
            raise KeyboardInterrupt
        return importer(packages)

    clean_env.setattr(source, "importer", interrupted_once)
    with pytest.raises(KeyboardInterrupt):
        source.load()
    assert source.load().loading.VALUE == 7
    assert seen[0] == seen[1]
