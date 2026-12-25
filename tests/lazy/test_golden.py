# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Every backend reproduces the densities recorded in tests/lazy/golden.

Needs the checkpoints (LAZY_RUN_CHECKPOINT_TESTS=1). The tolerances allow
only float rounding, so a refactor that moves a prediction fails here.
"""

from collections.abc import Mapping
import json
from typing import Any

import golden_data
import numpy as np
import pytest

import lazy

RTOL = {
    "causilo": 1e-3,
    "exaone": 1e-3,
    "kumo": 1e-3,
    "tabpfn": 1e-4,
    "tabpoint": 1e-3,
    "tabicl": 1e-3,
    "tabfm": 1e-4,
    "limix": 1e-4,
}
"""Relative tolerance per backend. Another machine's BLAS may round float32
differently, which the narrowly spaced quantiles of TabICL, Kumo and EXAONE
Tabular amplify most. LimiX moves by 4e-6 with the thread count alone.

TabPFN has a file per CPU vendor (``golden_data.PER_VENDOR``), each recorded
by the checkpoint workflow on a GitHub runner of that vendor.
"""

ATOL = {
    "causilo": 3e-6,
    "exaone": 3e-6,
    "kumo": 3e-6,
    "tabpfn": 1e-5,
    "tabpoint": 3e-6,
    "tabicl": 3e-6,
    "tabfm": 2.5e-5,
    "limix": 1e-6,
}
"""Absolute tolerance per backend, as a fraction of the peak density. TabPFN's
1e-5 is twice the largest difference measured between runners of one vendor:
4.8e-6, between AMD's EPYC 7763 and its 9V74 and 9V45. TabFM's file, in
float32, differed by up to 6.1e-6 of the peak between the runner (AVX2) that
recorded it and a 4-core AVX-512 machine, so 2.5e-5 leaves a margin of four.
Kumo's and TabICL's far-tail bins move by more than their relative tolerance
on another CPU: by up to 7.1e-7 and 2.4e-7 of the peak on a 4-core x86 machine
(TabICL's at one thread and at four), so 3e-6 leaves a margin of four. EXAONE
Tabular's file, recorded on an AMD runner, differs from an Arm CPU by up to
9.8e-7 of the peak beyond its relative tolerance, a margin of three.
"""


def _skip_unless_installed(name):
    try:
        lazy.ESTIMATORS[name]()._import_backend()
    except ImportError as error:
        pytest.skip(f"{name} is not installed: {error}")


@pytest.mark.checkpoint
@pytest.mark.parametrize("name", sorted(golden_data.RECORDED_PARAMS))
def test_the_default_path_reproduces_the_golden_densities(name):
    _skip_unless_installed(name)
    vendor = golden_data.cpu_vendor()
    if name in golden_data.PER_VENDOR and vendor not in golden_data.VENDORS:
        pytest.skip(
            f"{name} has no golden file for this processor (vendor {vendor});"
            f" it has one for each of {', '.join(golden_data.VENDORS)}"
        )
    reference = np.load(golden_data.path(name, vendor))
    _, _, X_test = golden_data.problem()
    with golden_data.pinned_threads():
        pdfs = golden_data.fit(name).predict_proba(X_test, golden_data.GRID)
    np.testing.assert_array_equal(reference["edges"], golden_data.GRID.edges)
    np.testing.assert_allclose(
        pdfs,
        reference["pdfs"],
        rtol=RTOL[name],
        atol=ATOL[name] * reference["pdfs"].max(),
        err_msg=_platforms(reference),
    )


def _platforms(reference: Mapping[str, Any]) -> str:
    """What a file was recorded with (:func:`golden_data.numerics`), and here.

    Args:
        reference: A golden file, as ``np.load`` opens it.

    Returns:
        The CPU, torch and BLAS of the recording and of this machine, or ""
        for a file without provenance.
    """
    if "provenance" not in reference:
        return ""
    provenance = json.loads(str(reference["provenance"]))
    here = golden_data.numerics()
    recorded = " ".join(
        f"{key}={provenance.get(key, 'unrecorded')}" for key in here
    )
    current = " ".join(f"{key}={value}" for key, value in here.items())
    return f"recorded with {recorded}; this machine has {current}"


def test_a_failed_comparison_names_the_recorded_and_current_blas():
    pytest.importorskip("torch")
    provenance = {"cpu_vendor": "GenuineIntel", "blas": "MKL 2024.2"}
    message = _platforms({"provenance": np.array(json.dumps(provenance))})
    recorded, current = message.split("; ")
    assert "cpu_vendor=GenuineIntel" in recorded
    assert "blas=MKL 2024.2" in recorded
    assert "torch=unrecorded" in recorded
    assert f"blas={golden_data.numerics()['blas']}" in current


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (
            "  - Intel(R) oneAPI Math Kernel Library Version 2026.2-Product"
            " Build 20260412 for Intel(R) 64 architecture applications\n"
            "  - Build settings: BLAS_INFO=mkl, LAPACK_INFO=mkl",
            "MKL 2026.2",
        ),
        ("  - Build settings: BLAS_INFO=accelerate, USE_MKL=OFF", "accelerate"),
        ("PyTorch built with:\n  - GCC 13.3", None),
    ],
)
def test_blas_reads_mkl_s_version_or_else_the_build_s_blas(config, expected):
    assert golden_data.blas(config) == expected


MPS_GAP = {"tabpfn": 0.1}
"""Largest change of a row's 5%, 50% and 95% quantiles from the CPU to MPS,
as a fraction of its 5% to 95% range; 1e-3 for the others, which moved by
under 2e-5 on an Apple M3 Ultra, and 0.1 for TabPFN (measured with upstream's
fingerprint feature enabled; lazy disables that feature in its pinned recipes).
"""


@pytest.mark.checkpoint
@pytest.mark.parametrize("name", sorted(golden_data.RECORDED_PARAMS))
def test_auto_on_an_apple_gpu_answers_as_the_cpu_does(name):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("no Apple GPU (MPS) here")
    _skip_unless_installed(name)
    X_train, z, X_test = golden_data.problem()
    levels = [0.05, 0.5, 0.95]
    answers = {}
    for device in ("cpu", "auto"):
        params = {**golden_data.RECORDED_PARAMS[name], "device": device}
        with golden_data.pinned_threads():
            model = lazy.LazyModel(name, **params).fit(X_train, z)
            answers[device] = model.predict_quantiles(X_test, quantiles=levels)
    cpu = answers["cpu"]
    gap = np.abs(answers["auto"] - cpu).max(axis=1) / (cpu[:, 2] - cpu[:, 0])
    assert gap.max() < MPS_GAP.get(name, 1e-3)
