# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for the t0-gamma time-series encoder recipe."""

import os

import numpy as np
import pytest

t0 = pytest.importorskip("t0")
torch = pytest.importorskip("torch")

from t0 import config as t0_config  # noqa: E402
from t0 import data as t0_data  # noqa: E402
from t0 import scaler as t0_scaler  # noqa: E402
from t0 import types as t0_types  # noqa: E402

from lazy import time as lazy_time  # noqa: E402


def _tiny_forecaster(eps_mode="std_clamp", use_arcsinh=True):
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
        scaler_eps_mode=eps_mode,
        scaler_zero_no_value=False,
    )
    torch.manual_seed(0)
    return t0.T0Forecaster.from_config(cfg).eval()


@pytest.mark.parametrize("eps_mode", ["variance_offset", "std_clamp"])
@pytest.mark.parametrize("use_arcsinh", [True, False])
@pytest.mark.parametrize("zero_no_value", [True, False])
def test_t0_scale_input_matches_upstream_forward(
    eps_mode, use_arcsinh, zero_no_value
):
    scaler = t0_scaler.CausalScaler(
        use_arcsinh=use_arcsinh,
        eps=0.05,
        eps_mode=eps_mode,
        zero_no_value=zero_no_value,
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


@pytest.mark.parametrize("eps_mode", ["variance_offset", "std_clamp"])
def test_t0_recipe_gradients_are_finite_and_match_finite_diff(eps_mode):
    network = _tiny_forecaster(eps_mode=eps_mode)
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

    const = torch.full((8,), 3.0, dtype=torch.float32, requires_grad=True)
    const_out = recipe.pooled(network, [const]).sum()
    (const_grad,) = torch.autograd.grad(const_out, const)
    assert torch.isfinite(const_grad).all()


@pytest.mark.skipif(
    os.environ.get("LAZY_RUN_CHECKPOINT_TESTS") != "1",
    reason="requires LAZY_RUN_CHECKPOINT_TESTS=1 and real t0-gamma weights",
)
def test_t0_gamma_checkpoint_loads_and_matches_shape():
    enc = lazy_time.Pretrained(model="t0-gamma").fit(
        [np.linspace(0.0, 1.0, 64)]
    )
    out = enc.transform([np.linspace(0.0, 1.0, 64)])
    assert out.shape == (1, 1024 + 2)
    assert np.isfinite(out).all()


def test_t0_gamma_pretrained_with_fake_encoder(monkeypatch, tmp_path):
    from fakes import encoders as fake_encoders  # noqa: PLC0415

    loads = fake_encoders.install(monkeypatch, tmp_path)
    rng = np.random.default_rng(11)
    series = [rng.normal(size=(40, 2)), rng.normal(size=(28, 2))]
    enc = lazy_time.Pretrained(model="t0-gamma").fit(series)
    out = enc.transform(series)
    assert loads == {"time:t0-gamma": 1}
    assert out.shape == (2, 2 * (1024 + 2))
    assert np.isfinite(out).all()


def test_t0_gamma_hub_pin_is_verified():
    """Checks the pinned Hugging Face metadata for t0-gamma."""
    from lazy.models import _hub  # noqa: PLC0415

    spec = _hub.get_checkpoint("time", "t0-gamma")
    assert spec.revision == "fef67abad3eed4f227c7b536a6e8ee4e9ab1080d"
    assert len(spec.revision) == 40
    assert spec.size_bytes == 1_022_493_452
    assert spec.parameters == 255_614_293
    assert spec.license_name == "Apache-2.0"
    assert spec.commercial_use is True
