# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The ``device`` parameter, resolved without touching a GPU."""

import contextlib
import os
import pathlib
import types

import pytest

from lazy.models import _device

torch = pytest.importorskip("torch")


@pytest.fixture
def no_accelerator(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)


@pytest.fixture
def two_gpus(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)


def test_auto_falls_back_to_the_cpu(no_accelerator):
    assert _device.resolve_device("auto") == "cpu"


def test_auto_prefers_cuda(two_gpus):
    assert _device.resolve_device("auto") == "cuda"


def test_auto_takes_mps_when_cuda_is_missing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert _device.resolve_device("auto") == "mps"


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("cpu", "cpu"),
        ("CPU", "cpu"),
        ("CUDA", "cuda"),
        ("cuda:1", "cuda:1"),
        (torch.device("cuda", 1), "cuda:1"),
        (torch.device("cpu"), "cpu"),
    ],
)
def test_strings_and_torch_devices_are_accepted(two_gpus, device, expected):
    assert _device.resolve_device(device) == expected


@pytest.mark.parametrize("device", [None, True, "gpu", "cuda1", "tpu", 0])
def test_an_unknown_device_is_named_in_a_value_error(device):
    with pytest.raises(ValueError, match="'auto', 'cpu', 'cuda'"):
        _device.resolve_device(device)


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "mps"])
def test_a_missing_accelerator_is_an_error(no_accelerator, device):
    with pytest.raises(RuntimeError, match="unavailable"):
        _device.resolve_device(device)


def test_a_cuda_index_beyond_the_visible_devices_is_an_error(two_gpus):
    with pytest.raises(RuntimeError, match="only 2 CUDA"):
        _device.resolve_device("cuda:2")


def test_release_memory_empties_the_cache_of_the_devices_kind(monkeypatch):
    emptied = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(0))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: emptied.append(1))
    for device in ("cpu", "mps", torch.device("cuda", 1)):
        _device.release_memory(device)
    assert emptied == [1, 0]


def test_free_memory_on_mps_is_metals_share_less_what_torch_holds(
    monkeypatch,
):
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 10)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 3)
    assert _device.free_memory("mps") == 7
    assert _device.free_memory("cpu") is None


def _cuda_memory(monkeypatch, *, free, total, fraction, reserved, allocated):
    """Makes torch.cuda report the given memory, in bytes, on any device.

    The device has memory of its own, unless :func:`_props` says otherwise
    after this call.

    Returns:
        The device indices each call was given, in order, as a list of
        (name, index) pairs.
    """
    calls = []

    def answer(name, value):
        def call(index):
            calls.append((name, index))
            return value

        return call

    monkeypatch.setattr(
        torch.cuda, "device", lambda index: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", answer("mem_get_info", (free, total))
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_per_process_memory_fraction",
        answer("fraction", fraction),
    )
    monkeypatch.setattr(
        torch.cuda, "memory_reserved", answer("reserved", reserved)
    )
    monkeypatch.setattr(
        torch.cuda, "memory_allocated", answer("allocated", allocated)
    )
    _props(monkeypatch, is_integrated=False)
    return calls


def test_free_memory_on_cuda_reads_the_device_it_is_given(monkeypatch):
    calls = _cuda_memory(
        monkeypatch,
        free=60,
        total=100,
        fraction=1.0,
        reserved=30,
        allocated=30,
    )
    _device.free_memory("cuda:1")
    assert {index for _, index in calls} == {1}
    assert len(calls) == 4
    calls.clear()
    _device.free_memory("cuda")
    assert {index for _, index in calls} == {None}


def test_free_memory_on_cuda_without_a_cap_is_the_devices_free_memory(
    monkeypatch,
):
    _cuda_memory(
        monkeypatch,
        free=60,
        total=100,
        fraction=1.0,
        reserved=30,
        allocated=30,
    )
    assert _device.free_memory("cuda:0") == 60
    assert _device.free_memory("cuda") == 60


def test_free_memory_on_cuda_is_bounded_by_the_per_process_cap(monkeypatch):
    # The cap is 25 of 100 bytes and torch has reserved 10 of them, so 15
    # more can be allocated although the device has 80 free.
    _cuda_memory(
        monkeypatch,
        free=80,
        total=100,
        fraction=0.25,
        reserved=10,
        allocated=10,
    )
    assert _device.free_memory("cuda:0") == 15


def test_free_memory_on_cuda_counts_memory_torch_holds_unused(monkeypatch):
    # Torch reserves 40 bytes and uses 10; its allocator reuses the other
    # 30, which the device counts as taken.
    _cuda_memory(
        monkeypatch,
        free=20,
        total=100,
        fraction=1.0,
        reserved=40,
        allocated=10,
    )
    assert _device.free_memory("cuda:0") == 50
    # Under a cap of 30 bytes, only 20 more can be allocated.
    _cuda_memory(
        monkeypatch,
        free=20,
        total=100,
        fraction=0.3,
        reserved=40,
        allocated=10,
    )
    assert _device.free_memory("cuda:0") == 20


def test_free_memory_on_cuda_is_never_negative_past_the_cap(monkeypatch):
    # A cap lowered after torch allocated beyond it leaves nothing free.
    _cuda_memory(
        monkeypatch,
        free=50,
        total=100,
        fraction=0.2,
        reserved=40,
        allocated=40,
    )
    assert _device.free_memory("cuda:0") == 0


def test_free_memory_on_an_integrated_gpu_counts_what_the_system_gives_up(
    monkeypatch,
):
    _cuda_memory(
        monkeypatch,
        free=20,
        total=100,
        fraction=1.0,
        reserved=10,
        allocated=5,
    )
    monkeypatch.setattr(_device, "_available_memory", lambda: 70)
    assert _device.free_memory("cuda:0") == 25
    # A GPU whose properties do not say may have memory of its own.
    _props(monkeypatch)
    assert _device.free_memory("cuda:0") == 25
    _props(monkeypatch, is_integrated=True)
    assert _device.free_memory("cuda:0") == 75


@pytest.mark.skipif(
    not pathlib.Path("/proc/meminfo").exists(), reason="reads Linux's file"
)
def test_the_systems_available_memory_is_in_bytes():
    total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    assert total / 1_000 < _device._available_memory() <= total


def test_only_the_device_modules_call_torch_cuda():
    # A backend that frees or measures memory through torch.cuda does
    # nothing, or fails, on MPS; _device dispatches on the device's kind.
    package = pathlib.Path(_device.__file__).parents[1]
    allowed = {"_device.py", "_weights.py"}
    callers = sorted(
        str(path.relative_to(package))
        for path in package.rglob("*.py")
        if path.name not in allowed and "torch.cuda." in path.read_text()
    )
    assert callers == []


def test_memory_allowance_on_cuda_is_the_process_cap_whatever_is_free(
    monkeypatch,
):
    for free, allocated in ((80, 10), (5, 90)):
        _cuda_memory(
            monkeypatch,
            free=free,
            total=100,
            fraction=0.25,
            reserved=allocated,
            allocated=allocated,
        )
        assert _device.memory_allowance("cuda:0") == 25


def test_memory_allowance_is_metals_share_on_mps_and_none_on_a_cpu(
    monkeypatch,
):
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 10)
    assert _device.memory_allowance("mps") == 10
    assert _device.memory_allowance("cpu") is None


def _host_cache(monkeypatch, *, available, fails=False):
    """Records calls to torch's ``empty_host_cache``.

    Returns:
        A list that gains an item per call.
    """
    emptied = []

    def empty_host_cache():
        emptied.append(1)
        if fails:
            raise RuntimeError(
                "Cannot access accelerator device when none is available."
            )

    monkeypatch.setattr(
        torch.accelerator, "empty_host_cache", empty_host_cache, raising=False
    )
    monkeypatch.setattr(
        torch.accelerator, "is_available", lambda: available, raising=False
    )
    return emptied


def test_release_host_memory_empties_pinned_memory_only_beside_a_gpu(
    monkeypatch,
):
    emptied = _host_cache(monkeypatch, available=True)
    _device.release_host_memory("cpu")
    assert not emptied
    _device.release_host_memory("cuda:1")
    _device.release_host_memory(torch.device("mps"))
    assert emptied == [1, 1]


def test_release_host_memory_skips_a_gpu_device_with_no_accelerator_here(
    monkeypatch,
):
    # As a test that fakes a CUDA device on a machine without one.
    emptied = _host_cache(monkeypatch, available=False)
    _device.release_host_memory("cuda:0")
    assert not emptied


def test_release_host_memory_survives_a_release_that_fails(monkeypatch):
    emptied = _host_cache(monkeypatch, available=True, fails=True)
    _device.release_host_memory("cuda:0")
    assert emptied == [1]


def test_release_host_memory_does_nothing_on_a_torch_without_the_call(
    monkeypatch,
):
    monkeypatch.delattr(torch.accelerator, "empty_host_cache", raising=False)
    _device.release_host_memory("cuda:0")


def _props(monkeypatch, **flags):
    """Makes torch.cuda report device properties with the given flags."""
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: types.SimpleNamespace(**flags),
    )


def test_only_a_discrete_cuda_gpu_has_memory_of_its_own(monkeypatch):
    _props(monkeypatch, is_integrated=False)
    assert _device.has_dedicated_memory("cuda:0")
    assert _device.has_dedicated_memory("cuda")
    assert not _device.has_dedicated_memory("cpu")
    assert not _device.has_dedicated_memory("mps")
    _props(monkeypatch, is_integrated=True)
    assert not _device.has_dedicated_memory("cuda:0")
    # A device whose properties do not say shares the system's memory.
    _props(monkeypatch)
    assert not _device.has_dedicated_memory("cuda:0")


def test_dedicated_memory_left_ignores_what_other_processes_hold(monkeypatch):
    _props(monkeypatch, is_integrated=False)
    for free in (80, 5):
        _cuda_memory(
            monkeypatch,
            free=free,
            total=100,
            fraction=0.5,
            reserved=20,
            allocated=10,
        )
        assert _device.dedicated_memory_left("cuda:0") == 40
    assert _device.dedicated_memory_left("cpu") is None
    _props(monkeypatch, is_integrated=True)
    assert _device.dedicated_memory_left("cuda:0") is None


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("cpu", torch.float64),
        ("CPU", torch.float64),
        ("cuda", torch.float64),
        ("cuda:1", torch.float64),
        (torch.device("cpu"), torch.float64),
        (torch.device("cuda", 0), torch.float64),
        ("mps", torch.float32),
        ("MPS", torch.float32),
        (torch.device("mps"), torch.float32),
        (types.SimpleNamespace(type="mps"), torch.float32),
    ],
)
def test_widest_float_returns_float32_only_on_mps(device, expected):
    assert _device.widest_float(device) is expected


def test_widest_float_raises_for_an_invalid_device_string():
    with pytest.raises(RuntimeError):
        _device.widest_float("not-a-device")


def test_series_spread_follows_widest_float_for_faked_mps(monkeypatch):
    from lazy.encoders import _pretrained  # noqa: PLC0415

    rows = torch.tensor([[1.0, 2.0, 3.0], [4.0, 4.0, 4.0]], dtype=torch.float64)
    monkeypatch.setattr(_device, "widest_float", lambda _dev: torch.float32)
    f32_2d = _pretrained.series_spread(rows)
    f32_seq = _pretrained.series_spread([rows[0], rows[1]])
    assert f32_2d.dtype is torch.float32
    assert f32_seq.dtype is torch.float32

    monkeypatch.setattr(_device, "widest_float", lambda _dev: torch.float64)
    f64_2d = _pretrained.series_spread(rows)
    f64_seq = _pretrained.series_spread([rows[0], rows[1]])
    assert f64_2d.dtype is torch.float64
    assert f64_seq.dtype is torch.float64


def test_tabpfn_bucket_masses_moves_logits_to_cpu_when_widest_float_is_float32(
    monkeypatch,
):
    from lazy.models import tabpfn  # noqa: PLC0415

    moved = []

    class _FakeLogits:
        device = torch.device("cpu")

        def detach(self):
            return self

        def cpu(self):
            moved.append(True)
            return torch.tensor([[0.0, 1.0]], dtype=torch.float32)

    class _FakeCriterion:
        borders = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32)

    monkeypatch.setattr(_device, "widest_float", lambda _dev: torch.float32)
    borders, masses = tabpfn.bucket_masses(
        {"logits": _FakeLogits(), "criterion": _FakeCriterion()}
    )
    assert moved == [True]
    assert borders.shape == (3,)
    assert masses.dtype.name == "float64"


def test_kumo_tensors_and_recipe_gate_follow_widest_float_on_faked_mps(
    monkeypatch,
):
    import numpy as np  # noqa: PLC0415

    from lazy.models import kumo  # noqa: PLC0415

    est = kumo.KumoQuantile(device="cpu")
    est.device_ = "cpu"
    f64 = np.array([[1.0, 2.0]], dtype=np.float64)
    f32 = np.array([3.0], dtype=np.float32)
    i64 = np.array([1, 2], dtype=np.int64)

    monkeypatch.setattr(_device, "widest_float", lambda _dev: torch.float32)
    t64, t32, ti = est._tensors(f64, f32, i64)
    assert t64.dtype is torch.float32
    assert t32.dtype is torch.float32
    assert ti.dtype is torch.float32
    assert est._differentiates_own_recipe() is False

    monkeypatch.setattr(_device, "widest_float", lambda _dev: torch.float64)
    t64, t32, ti = est._tensors(f64, f32, i64)
    assert t64.dtype is torch.float64
    assert t32.dtype is torch.float32
    assert ti.dtype is torch.int64
    assert est._differentiates_own_recipe() is True


def test_image_embed_moves_to_cpu_when_widest_float_is_float32(monkeypatch):
    import numpy as np  # noqa: PLC0415

    from lazy import image  # noqa: PLC0415

    seen = []

    class _FakeRecipe:
        def pixels(self, stretched, framing):
            del framing
            seen.append((stretched.device.type, stretched.dtype))
            return torch.zeros((len(stretched), 3, 2, 2), dtype=torch.float32)

        def embedding_width(self, layer):
            del layer
            return 2

    class _FakeNetwork:
        device = types.SimpleNamespace(type="mps")

    enc = image.Pretrained()
    enc._recipe = _FakeRecipe
    enc._fitted_bands = lambda: 1
    enc._check_bands = lambda n_bands: None
    enc._passes = lambda network, tensor: torch.zeros(
        (len(tensor), 2), dtype=torch.float32
    )
    monkeypatch.setattr(_device, "widest_float", lambda _dev: torch.float32)
    enc._embed(_FakeNetwork(), [np.zeros((4, 4, 3), dtype=np.uint8)])
    assert seen == [("cpu", torch.float64)]


def test_time_resample_channel_uses_widest_float_on_faked_mps(monkeypatch):
    import numpy as np  # noqa: PLC0415

    from lazy import time as lazy_time  # noqa: PLC0415

    values = torch.tensor([1.0, 3.0], dtype=torch.float32)
    times = np.array([0.0, 2.0], dtype=np.float64)

    monkeypatch.setattr(_device, "widest_float", lambda _dev: torch.float32)
    f32_out = lazy_time._resample_channel(
        values,
        times,
        length=3,
        max_grid_len=3,
        step=1.0,
        method="linear",
    )
    assert f32_out.dtype is torch.float32
    assert torch.allclose(f32_out, torch.tensor([1.0, 2.0, 3.0]))

    # Even with float64 input, faked float32 widest_float selects float32 work.
    values_f64 = torch.tensor([1.0, 3.0], dtype=torch.float64)
    seen = []

    def _spy(dev):
        seen.append(dev)
        return torch.float32

    monkeypatch.setattr(_device, "widest_float", _spy)
    lazy_time._resample_channel(
        values_f64,
        times,
        length=3,
        max_grid_len=3,
        step=1.0,
        method="bin",
    )
    assert seen == [values_f64.device]


def test_time_pool_observed_uses_widest_float_on_faked_mps(monkeypatch):
    import numpy as np  # noqa: PLC0415

    from lazy import time as lazy_time  # noqa: PLC0415

    states = torch.ones((2, 3, 4), dtype=torch.float64)
    observed = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]], dtype=np.float64)

    monkeypatch.setattr(_device, "widest_float", lambda _dev: torch.float32)
    out_f32 = lazy_time._pool_observed(
        states, observed, pooling="mean", n_bins=2, n_groups=2
    )
    assert out_f32.dtype is torch.float32

    monkeypatch.setattr(_device, "widest_float", lambda _dev: torch.float64)
    out_f64 = lazy_time._pool_observed(
        states, observed, pooling="mean", n_bins=2, n_groups=2
    )
    assert out_f64.dtype is torch.float64


def test_tirex_load_uses_widest_float_on_faked_mps(monkeypatch, tmp_path):
    import sys  # noqa: PLC0415

    from lazy import time as lazy_time  # noqa: PLC0415

    seen = []
    cell = types.SimpleNamespace(_impl_forward_torch=None)

    class _FakeNetwork:
        blocks = (
            types.SimpleNamespace(
                slstm_layer=types.SimpleNamespace(slstm_cell=cell)
            ),
        )

        def to(self, dtype):
            seen.append(dtype)
            return self

        def eval(self):
            return self

    fake_tirex_zero = types.SimpleNamespace(
        from_pretrained=lambda ckpt, backend, device: _FakeNetwork()
    )
    monkeypatch.setitem(
        sys.modules, "tirex", types.SimpleNamespace(TiRexZero=fake_tirex_zero)
    )
    recipe = lazy_time._TiRex(12 * 512, 32, 2048)
    monkeypatch.setattr(_device, "widest_float", lambda _dev: torch.float32)
    recipe.load(tmp_path, "cpu")
    assert seen == [torch.float32]
    # The recurrence sums its products in the same type.
    assert cell._impl_forward_torch.args == (torch.float32,)

    seen.clear()
    monkeypatch.setattr(_device, "widest_float", lambda _dev: torch.float64)
    recipe.load(tmp_path, "cpu")
    assert seen == [torch.float64]
    # The recurrence sums its products in the same type.
    assert cell._impl_forward_torch.args == (torch.float64,)
