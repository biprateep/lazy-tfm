# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for the t0-gamma time-series encoder recipe."""

from importlib import metadata
import json

import numpy as np
import pytest

t0 = pytest.importorskip("t0")
torch = pytest.importorskip("torch")

from safetensors import torch as safetensors_torch  # noqa: E402
from t0 import config as t0_config  # noqa: E402
from t0 import data as t0_data  # noqa: E402
from t0 import scaler as t0_scaler  # noqa: E402
from t0 import types as t0_types  # noqa: E402

import lazy  # noqa: E402
from lazy import time as lazy_time  # noqa: E402


def _tiny_forecaster(*, use_arcsinh=True):
    cfg = t0_config.T0Config(
        embed_dim=16,
        num_layers=2,
        num_heads=2,
        mlp_hidden_dim=32,
        patch_size=4,
        group_every_n=2,
        dropout=0.0,
        quantile_levels=(0.1, 0.5, 0.9),
        scaler_use_arcsinh=use_arcsinh,
        scaler_eps=0.01,
        scaler_eps_mode="std_clamp",
        scaler_zero_no_value=False,
        xpos_scale_layout="halves",
    )
    torch.manual_seed(0)
    return t0.T0Forecaster.from_config(cfg).eval()


def _upstream_pooled_groups(network, groups, *, context):
    """Direct upstream reference using TimeSeries, scaler, and forward."""
    # Pre-scale each trailing non-constant window by its float64 population SD
    # without subtracting the mean, matching _T0.pooled_groups.
    scaled_groups = []
    for group in groups:
        item_rows = []
        for values in group:
            arr = np.asarray(values, dtype=np.float64)[-context:]
            finite = np.isfinite(arr)
            if finite.any():
                obs = arr[finite]
                if obs.max() != obs.min():
                    arr = arr / float(np.std(obs, ddof=0))
            item_rows.append(arr.astype(np.float32))
        scaled_groups.append(item_rows)

    captured = {}

    def hook(_module, args, output):
        captured["states"] = output
        captured["mask"] = args[3]

    handle = network.transformer.register_forward_hook(hook)
    try:
        rows = []
        for item_rows in scaled_groups:
            arr = np.stack(item_rows, axis=0)
            series = t0_data.TimeSeries.from_array(
                torch.from_numpy(arr[None]),
                group_ids=torch.zeros(arr.shape[0], dtype=torch.int64),
            )
            scaled, _ = network.scaler.scale_input(series)
            with torch.no_grad():
                network.forward(scaled)
            observed = (captured["mask"] == int(t0_types.MaskType.VALID)).any(
                dim=-1
            )
            for i in range(captured["states"].shape[0]):
                flags = observed[i]
                if not bool(flags.any()):
                    rows.append(torch.zeros(captured["states"].shape[-1]))
                else:
                    rows.append(captured["states"][i][flags].mean(dim=0))
        return torch.stack(rows)
    finally:
        handle.remove()


@pytest.mark.parametrize("use_arcsinh", [True, False])
def test_t0_scale_input_matches_upstream_forward(use_arcsinh):
    scaler = t0_scaler.CausalScaler(
        use_arcsinh=use_arcsinh,
        eps=0.05,
        eps_mode="std_clamp",
        zero_no_value=False,
    )
    variates = torch.tensor(
        [
            [0.0, 0.0, 3.0, 3.0, float("nan"), 6.0, 9.0, 9.0],
            [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor(
        [
            [
                t0_types.MaskType.PAD,
                t0_types.MaskType.PAD,
                t0_types.MaskType.VALID,
                t0_types.MaskType.VALID,
                t0_types.MaskType.MISSING,
                t0_types.MaskType.VALID,
                t0_types.MaskType.VALID,
                t0_types.MaskType.VALID,
            ],
            [t0_types.MaskType.VALID] * 8,
        ],
        dtype=torch.int8,
    )
    group_ids = torch.tensor(
        [[-1, -1, 0, 0, 0, 0, 0, 0], [1] * 8], dtype=torch.int64
    )
    vtype = torch.tensor(
        [
            [
                -1,
                -1,
                t0_types.VariateType.TARGET,
                t0_types.VariateType.TARGET,
                t0_types.VariateType.TARGET,
                t0_types.VariateType.TARGET,
                t0_types.VariateType.TARGET,
                t0_types.VariateType.TARGET,
            ],
            [t0_types.VariateType.TARGET] * 8,
        ],
        dtype=torch.int64,
    )
    series = t0_data.TimeSeries(
        variates=variates,
        mask=mask,
        group_ids=group_ids,
        variate_type=vtype,
    )
    expected, _ = scaler.scale_input(series)
    actual, _ = lazy_time._t0_scale_input(scaler, series)
    torch.testing.assert_close(
        actual.variates, expected.variates, rtol=1e-6, atol=1e-6
    )


def test_t0_recipe_matches_upstream_on_tiny_forecaster():
    assert lazy_time.Pretrained.recipes["t0-gamma"] == lazy_time._T0(
        1024, 32, 8192, joint_channels=True
    )
    network = _tiny_forecaster()
    context = 12
    recipe = lazy_time._T0(16, 4, context, joint_channels=True)
    rng = np.random.default_rng(19)
    gap = rng.normal(loc=2.0, scale=0.5, size=10)
    gap[[2, 7]] = np.nan
    long_prefix = np.concatenate(
        [np.full(10, 50.0), rng.normal(loc=-1.0, scale=0.3, size=context)]
    )
    groups = [
        [torch.tensor(gap, dtype=torch.float32)],
        [
            torch.tensor(rng.normal(size=7), dtype=torch.float32),
            torch.tensor(rng.normal(loc=1.5, size=7), dtype=torch.float32),
            torch.full((7,), 4.0, dtype=torch.float32),
        ],
        [torch.tensor(long_prefix, dtype=torch.float32)],
    ]
    with torch.no_grad():
        got = recipe.pooled_groups(network, groups)
    ref = _upstream_pooled_groups(network, groups, context=context)
    assert got.shape == ref.shape == (5, 16)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def test_t0_recipe_batch_independence_with_halves_xpos():
    rng = np.random.default_rng(23)
    short = torch.tensor(rng.normal(size=70).cumsum(), dtype=torch.float64)
    long = torch.tensor(rng.normal(size=1500).cumsum(), dtype=torch.float64)
    recipe = lazy_time._T0(16, 4, 2048, joint_channels=True)

    network = _tiny_forecaster()
    with torch.no_grad():
        alone = recipe.pooled(network, [short])
        together = recipe.pooled(network, [short, long])[:1]
    torch.testing.assert_close(together, alone, rtol=1e-5, atol=1e-5)

    long2 = torch.tensor(rng.normal(size=300).cumsum(), dtype=torch.float64)
    with torch.no_grad():
        mid = recipe.pooled(network, [short, long2])[:1]
    torch.testing.assert_close(mid, alone, rtol=1e-6, atol=1e-6)


def test_t0_recipe_scale_invariance_and_large_values():
    network = _tiny_forecaster()
    recipe = lazy_time._T0(16, 4, 64, joint_channels=True)
    rng = np.random.default_rng(31)
    base = rng.normal(loc=1.5, scale=2.0, size=(2, 20))
    base[0, 5] = np.nan
    groups_base = [
        [torch.tensor(base[c], dtype=torch.float64) for c in range(2)]
    ]
    with torch.no_grad():
        ref = recipe.pooled_groups(network, groups_base)
    # Derive tolerance from the float32 round-trip perturbation of scaling.
    perturbs = []
    for factor in (1e-6, 1e6, 1e37):
        scaled_g = [
            [
                torch.tensor(base[c] * factor, dtype=torch.float64)
                for c in range(2)
            ]
        ]
        with torch.no_grad():
            got = recipe.pooled_groups(network, scaled_g)
        assert torch.isfinite(got).all()
        perturbs.append((factor, got))
    # Plain float32 rounding tolerance across the scaled forward pass.
    for _, got in perturbs:
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)

    const = torch.full((8,), 3.0, dtype=torch.float64, requires_grad=True)
    const_out = recipe.pooled(network, [const])
    assert torch.isfinite(const_out).all()
    (const_grad,) = torch.autograd.grad(const_out.sum(), const)
    assert torch.isfinite(const_grad).all()


def test_t0_recipe_inexact_constant_windows_stay_unscaled():
    network = _tiny_forecaster()
    recipe = lazy_time._T0(16, 4, 1024, joint_channels=True)
    ref_series = torch.full((1000,), 7.0, dtype=torch.float64)
    with torch.no_grad():
        ref = recipe.pooled(network, [ref_series])
        for value in (0.1, 3.3, 1e8, 0.0, -7.0):
            got = recipe.pooled(
                network, [torch.full((1000,), value, dtype=torch.float64)]
            )
            torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-6)
        ref_nan = torch.full((100,), 7.0, dtype=torch.float64)
        ref_nan[10:15] = float("nan")
        nan_ref = recipe.pooled(network, [ref_nan])
        for value in (0.1, 3.3, 1e8, 0.0, -7.0):
            arr = torch.full((100,), value, dtype=torch.float64)
            arr[10:15] = float("nan")
            got = recipe.pooled(network, [arr])
            torch.testing.assert_close(got, nan_ref, rtol=1e-6, atol=1e-6)

    inexact_nan = torch.full((100,), 0.1, dtype=torch.float64)
    inexact_nan[10:15] = float("nan")
    inexact_nan.requires_grad_(True)
    nan_out = recipe.pooled(network, [inexact_nan])
    assert torch.isfinite(nan_out).all()
    (nan_grad,) = torch.autograd.grad(nan_out.sum(), inexact_nan)
    assert torch.isfinite(nan_grad).all()

    inexact = torch.full((1000,), 0.1, dtype=torch.float64, requires_grad=True)
    out = recipe.pooled(network, [inexact])
    assert torch.isfinite(out).all()
    (grad,) = torch.autograd.grad(out.sum(), inexact)
    assert torch.isfinite(grad).all()


def test_t0_recipe_preserves_small_variation_on_large_offset():
    network = _tiny_forecaster()
    recipe = lazy_time._T0(16, 4, 128, joint_channels=True)
    rng = np.random.default_rng(37)
    base = torch.tensor(rng.normal(size=40), dtype=torch.float64)
    with torch.no_grad():
        ref = recipe.pooled(network, [base])
        for offset in (1e6, 1e8):
            got = recipe.pooled(network, [base + offset])
            assert torch.isfinite(got).all()
            torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    shifted = (base + 1e6).clone().requires_grad_(True)
    out = recipe.pooled(network, [shifted])
    assert torch.isfinite(out).all()
    (grad,) = torch.autograd.grad(out.sum(), shifted)
    assert torch.isfinite(grad).all()


def test_t0_recipe_multichannel_group_isolation_and_spatial_pooling():
    network = _tiny_forecaster()
    recipe = lazy_time._T0(16, 4, 32, joint_channels=True)
    rng = np.random.default_rng(7)
    item0 = [
        torch.tensor(rng.normal(size=10), dtype=torch.float32),
        torch.tensor(rng.normal(size=10), dtype=torch.float32),
        torch.tensor(rng.normal(size=10), dtype=torch.float32),
    ]
    item1 = [
        torch.tensor(rng.normal(size=7), dtype=torch.float32),
        torch.tensor(rng.normal(size=7), dtype=torch.float32),
        torch.tensor(rng.normal(size=7), dtype=torch.float32),
    ]
    base = recipe.pooled_groups(network, [item0, item1])
    assert base.shape == (6, 16)
    assert torch.isfinite(base).all()

    changed_peer = [
        item0[0],
        torch.sin(torch.arange(10, dtype=torch.float32) * 1.3),
        item0[2],
    ]
    moved_peer = recipe.pooled_groups(network, [changed_peer, item1])
    assert not torch.allclose(moved_peer[0], base[0])
    torch.testing.assert_close(moved_peer[3:], base[3:], rtol=1e-6, atol=1e-6)

    item1_shifted = [ch + 10.0 for ch in item1]
    moved_other = recipe.pooled_groups(network, [item0, item1_shifted])
    torch.testing.assert_close(moved_other[:3], base[:3], rtol=1e-6, atol=1e-6)

    spatial = recipe.pooled_groups(
        network, [item0], pooling="spatial", n_bins=2, n_groups=4
    )
    assert spatial.shape == (3, 8)
    assert torch.isfinite(spatial).all()

    unobserved = [
        item0[0],
        torch.full((10,), float("nan"), dtype=torch.float32),
        item0[2],
    ]
    with_missing_ch = recipe.pooled_groups(network, [unobserved])
    assert torch.isfinite(with_missing_ch).all()
    assert torch.all(with_missing_ch[1] == 0.0)


def test_t0_recipe_gradients_are_finite_and_match_finite_diff():
    network = _tiny_forecaster()
    recipe = lazy_time._T0(16, 4, 32, joint_channels=True)
    base_vals = torch.tensor(
        [1.0, 1.0, 2.5, float("nan"), 4.0, 3.2, 5.1, 4.8],
        dtype=torch.float64,
    )
    x = base_vals.clone().requires_grad_(True)
    weights = torch.linspace(-1.0, 1.0, 16, dtype=torch.float64)

    out = recipe.pooled(network, [x])[0].to(torch.float64)
    loss = (out * weights).sum()
    (grad,) = torch.autograd.grad(loss, x)
    assert torch.isfinite(grad).all()
    assert grad[3] == 0.0

    eps = 1e-4
    for idx in (0, 2, 5):
        plus = base_vals.clone()
        minus = base_vals.clone()
        plus[idx] += eps
        minus[idx] -= eps
        with torch.no_grad():
            f_plus = (
                recipe.pooled(network, [plus])[0].to(torch.float64) * weights
            ).sum()
            f_minus = (
                recipe.pooled(network, [minus])[0].to(torch.float64) * weights
            ).sum()
        fd = (f_plus - f_minus) / (2.0 * eps)
        np.testing.assert_allclose(
            float(grad[idx]), float(fd), rtol=5e-2, atol=5e-3
        )


def test_t0_load_is_strict_quiet_and_preserves_rng(tmp_path, capsys):
    network = _tiny_forecaster()
    model_dir = tmp_path / "tiny_t0"
    network.save_pretrained(model_dir)
    recipe = lazy_time._T0(16, 4, 32, joint_channels=True)

    torch.manual_seed(42)
    before = torch.get_rng_state()
    loaded = recipe.load(model_dir, "cpu")
    after = torch.get_rng_state()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert torch.equal(before, after)
    assert loaded is not None

    weights_path = model_dir / "model.safetensors"
    tensors = safetensors_torch.load_file(weights_path)
    drop_key = next(iter(tensors))
    tensors.pop(drop_key)
    safetensors_torch.save_file(tensors, weights_path)
    with pytest.raises(RuntimeError):
        recipe.load(model_dir, "cpu")


@pytest.mark.checkpoint
def test_t0_gamma_checkpoint_matches_upstream_and_load_hygiene(capsys):
    enc = lazy_time.Pretrained(model="t0-gamma", device="cpu", cache=False)
    path = enc._checkpoint().download()
    recipe = enc._recipe()
    torch.manual_seed(123)
    rng_before = torch.get_rng_state()
    network = recipe.load(path, "cpu")
    assert capsys.readouterr().out == ""
    assert torch.equal(rng_before, torch.get_rng_state())

    rng = np.random.default_rng(17)
    gap = rng.normal(size=100)
    gap[20:25] = np.nan
    groups = [
        [torch.tensor(rng.normal(size=64), dtype=torch.float32)],
        [
            torch.tensor(rng.normal(size=80), dtype=torch.float32),
            torch.tensor(rng.normal(loc=2.0, size=80), dtype=torch.float32),
            torch.full((80,), 3.0, dtype=torch.float32),
        ],
        [torch.tensor(gap, dtype=torch.float32)],
    ]
    with torch.no_grad():
        got = recipe.pooled_groups(network, groups)
    ref = _upstream_pooled_groups(network, groups, context=recipe.context)
    assert got.shape == (5, 1024)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def test_t0_gamma_pretrained_with_fake_encoder(monkeypatch, tmp_path):
    from fakes import encoders as fake_encoders  # noqa: PLC0415

    loads = fake_encoders.install(monkeypatch, tmp_path)
    lazy.clear_model_cache()
    try:
        rng = np.random.default_rng(11)
        series = [rng.normal(size=(40, 2)), rng.normal(size=(28, 2))]
        enc = lazy_time.Pretrained(
            model="t0-gamma", device="cpu", cache=False
        ).fit(series)
        out = enc.transform(series)
        assert loads == {"time:t0-gamma": 1}
        assert out.shape == (2, 2 * (1024 + 2))
        assert np.isfinite(out).all()
    finally:
        lazy.clear_model_cache()


def test_t0_gamma_hub_pin_and_cache_identity():
    """Checks the pinned Hugging Face metadata and cache key for t0-gamma."""
    from lazy.models import _hub  # noqa: PLC0415

    spec = _hub.get_checkpoint("time", "t0-gamma")
    assert spec.revision == "fef67abad3eed4f227c7b536a6e8ee4e9ab1080d"
    assert len(spec.revision) == 40
    assert spec.size_bytes == 1_022_493_452
    assert spec.parameters == 255_614_293
    assert spec.license_name == "Apache-2.0"
    assert spec.commercial_use is True

    identity = json.loads(
        lazy_time.Pretrained(model="t0-gamma", cache=False)._cache_identity()
    )
    assert metadata.version("rotary-embedding-torch") in identity
