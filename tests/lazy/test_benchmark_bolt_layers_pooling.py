# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for ``benchmarks/bolt_layers_pooling.py`` and its summary."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from lazy import time as lazy_time

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "benchmarks"


def _load_modules(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    """Loads the benchmark and summary modules cleanly."""
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    for name in ("_bolt_layers_pooling_summary", "bolt_layers_pooling"):
        sys.modules.pop(name, None)
    spec_s = importlib.util.spec_from_file_location(
        "_bolt_layers_pooling_summary",
        BENCHMARKS / "_bolt_layers_pooling_summary.py",
    )
    assert spec_s is not None and spec_s.loader is not None
    mod_s = importlib.util.module_from_spec(spec_s)
    sys.modules[spec_s.name] = mod_s
    spec_s.loader.exec_module(mod_s)

    spec_b = importlib.util.spec_from_file_location(
        "bolt_layers_pooling", BENCHMARKS / "bolt_layers_pooling.py"
    )
    assert spec_b is not None and spec_b.loader is not None
    mod_b = importlib.util.module_from_spec(spec_b)
    sys.modules[spec_b.name] = mod_b
    spec_b.loader.exec_module(mod_b)
    return mod_b, mod_s


@pytest.fixture(name="blp_mods")
def _blp_mods(monkeypatch: pytest.MonkeyPatch) -> Any:
    mod_b, mod_s = _load_modules(monkeypatch)
    try:
        yield mod_b, mod_s
    finally:
        sys.modules.pop("bolt_layers_pooling", None)
        sys.modules.pop("_bolt_layers_pooling_summary", None)


def test_split_and_family_integrity(blp_mods: Any) -> None:
    _, s_mod = blp_mods
    sel = set(s_mod.SELECTION_DATASETS)
    conf = set(s_mod.CONFIRMATION_DATASETS)
    assert len(s_mod.SELECTION_FAMILIES) == 6
    assert len(sel) == 12
    assert len(s_mod.CONFIRMATION_FAMILIES) == 13
    assert len(conf) == 19
    assert sel.isdisjoint(conf)
    assert len(sel | conf) == 31
    assert len(s_mod.CONFIRMATION_FAMILIES_LARGE) == 11
    large_ds: set[str] = set()
    for items in s_mod.CONFIRMATION_FAMILIES_LARGE.values():
        large_ds.update(items)
    assert large_ds == conf - {"garment", "mimic3"}


def test_parse_arm_validation(blp_mods: Any) -> None:
    b_mod, _ = blp_mods
    spec = b_mod.parse_arm("L3+L6-spatial_only")
    assert spec.layers == (3, 6)
    assert spec.pooling == "spatial"
    assert spec.only is True
    for bad in ("L1-mean", "L5-mean", "L3+L3-mean", "L6-max", "stats"):
        with pytest.raises(ValueError):
            b_mod.parse_arm(bad)


def _make_cls_rows(
    s_mod: Any,
    families: dict[str, tuple[str, ...]],
    arm_deltas: dict[str, float],
    *,
    backend: str = "tabpfn",
    seeds: tuple[int, ...] = (0, 1, 2),
    family_override: dict[str, dict[str, float]] | None = None,
    include_no_series: bool = True,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base_brier = 0.5
    ref_bss = 0.6
    for fi, (fam, members) in enumerate(families.items()):
        for ds in members:
            if include_no_series and backend == "tabpfn":
                rows.append(
                    {
                        "suite": "pyrregular",
                        "family": fam,
                        "dataset": ds,
                        "target": "",
                        "arm": "no_series",
                        "backend": "analytical",
                        "version": "",
                        "params": "{}",
                        "seed": 0,
                        "status": "ok",
                        "brier": base_brier,
                    }
                )
            for arm, base_delta in arm_deltas.items():
                delta = base_delta
                if family_override and fam in family_override:
                    delta = family_override[fam].get(arm, delta)
                jitter = 0.0005 * ((fi % 3) - 1)
                for sd in seeds:
                    bss = ref_bss + delta + jitter + 0.0001 * (sd - 1)
                    rows.append(
                        {
                            "suite": "pyrregular",
                            "family": fam,
                            "dataset": ds,
                            "target": "",
                            "arm": arm,
                            "backend": backend,
                            "version": "v1",
                            "params": "{}",
                            "seed": sd,
                            "status": "ok",
                            "brier": base_brier * (1.0 - bss),
                        }
                    )
    return rows


def _make_reg_rows(
    *,
    combo_fev_mult: float = 0.99,
    only_fev_mult: float = 0.99,
    combo_pl_mult: float = 1.0,
    only_pl_mult: float = 1.0,
    winner: str = "L3-mean",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    arms = (
        ("L6-mean", 1.0, 1.0),
        (winner, combo_fev_mult, combo_pl_mult),
        ("L6-mean_only", 1.0, 1.0),
        (f"{winner}_only", only_fev_mult, only_pl_mult),
    )
    for sd in (0, 1, 2):
        for arm, _, pl_m in arms:
            rows.append(
                {
                    "suite": "regression",
                    "family": "plasticc_ddf",
                    "dataset": "plasticc_ddf",
                    "source": "plasticc_ddf",
                    "target": "true_z",
                    "arm": arm,
                    "backend": "tabpfn",
                    "version": "v1",
                    "params": "{}",
                    "seed": sd,
                    "status": "ok",
                    "crps": 0.04 * pl_m,
                }
            )
    for idx in range(35):
        src = f"src_{idx % 8}"
        ds = f"fev_bench/task_{idx:02d}"
        for sd in (0, 1, 2):
            for arm, fev_m, _ in arms:
                rows.append(
                    {
                        "suite": "regression",
                        "family": src,
                        "dataset": ds,
                        "source": src,
                        "target": "y",
                        "arm": arm,
                        "backend": "tabpfn",
                        "version": "v1",
                        "params": "{}",
                        "seed": sd,
                        "status": "ok",
                        "crps": 1.0 * fev_m * (1.0 + 0.002 * (idx % 5)),
                    }
                )
    return rows


def test_stage1_stop_early_tie_breaks_and_interaction(blp_mods: Any) -> None:
    _, s_mod = blp_mods
    # Stop early when max gain < +0.005.
    early = s_mod.select_stage1_winner(
        pd.DataFrame(
            _make_cls_rows(
                s_mod,
                s_mod.SELECTION_FAMILIES,
                {"L6-mean": 0.0, "L3-mean": 0.004, "L6-stats": 0.003},
            )
        ),
        n_boot=200,
    )
    assert early["status"] == "stop_early"
    assert early["winner"] == "L3-mean"
    assert early["recommended_interaction"] == "L3-stats"

    # Prefer zero-new-API L6-spatial within 0.002 tie tolerance.
    tie_sp = s_mod.select_stage1_winner(
        pd.DataFrame(
            _make_cls_rows(
                s_mod,
                s_mod.SELECTION_FAMILIES,
                {"L6-mean": 0.0, "L3+L6-mean": 0.021, "L6-spatial": 0.020},
            )
        ),
        n_boot=200,
    )
    assert tie_sp["status"] == "advance"
    assert tie_sp["winner"] == "L6-spatial"

    # Prefer single-layer over multi-layer within 0.002 tie tolerance.
    tie_sl = s_mod.select_stage1_winner(
        pd.DataFrame(
            _make_cls_rows(
                s_mod,
                s_mod.SELECTION_FAMILIES,
                {"L6-mean": 0.0, "L3+L6-mean": 0.021, "L3-mean": 0.020},
            )
        ),
        n_boot=200,
    )
    assert tie_sl["winner"] == "L3-mean"


def test_family_weighting_prevents_wiimote_dominance(blp_mods: Any) -> None:
    _, s_mod = blp_mods
    # 5 wiimote datasets gain +0.20 while 12 other families gain 0.0.
    rows = _make_cls_rows(
        s_mod,
        s_mod.CONFIRMATION_FAMILIES,
        {"L6-mean": 0.0, "L3-mean": 0.0, "stats": -0.02},
        family_override={"wiimote": {"L3-mean": 0.20}},
    )
    rows.extend(
        _make_cls_rows(
            s_mod,
            s_mod.CONFIRMATION_FAMILIES,
            {"L6-mean": 0.0, "L3-mean": 0.02},
            backend="tabicl",
            include_no_series=False,
        )
    )
    rows.extend(_make_reg_rows())
    res = s_mod.summarize_frames(
        pd.DataFrame(rows), winner="L3-mean", n_boot=300
    )
    p13 = res["confirmation"]["pfn_13"]
    assert p13["mean"] == pytest.approx(0.20 / 13.0, abs=1e-3)
    assert p13["family_wins"] == 1
    assert res["verdict"] != "improves"


def test_stage2_verdict_branches(blp_mods: Any) -> None:
    _, s_mod = blp_mods

    def _full(
        pfn_delta: float = 0.02,
        icl_delta: float = 0.015,
        override: dict[str, dict[str, float]] | None = None,
        reg_kwargs: dict[str, Any] | None = None,
        drop_icl: bool = False,
    ) -> dict[str, Any]:
        rows = _make_cls_rows(
            s_mod,
            s_mod.CONFIRMATION_FAMILIES,
            {"L6-mean": 0.0, "L3-mean": pfn_delta, "stats": -0.02},
            family_override=override,
        )
        if not drop_icl:
            rows.extend(
                _make_cls_rows(
                    s_mod,
                    s_mod.CONFIRMATION_FAMILIES,
                    {"L6-mean": 0.0, "L3-mean": icl_delta},
                    backend="tabicl",
                    include_no_series=False,
                )
            )
        rows.extend(_make_reg_rows(**(reg_kwargs or {})))
        return s_mod.summarize_frames(
            pd.DataFrame(rows), winner="L3-mean", n_boot=300
        )

    assert _full()["verdict"] == "improves"
    assert _full(pfn_delta=0.002)["verdict"] == "does_not_improve"
    assert _full(icl_delta=-0.005)["verdict"] == "undecided"
    assert _full(drop_icl=True)["verdict"] == "undecided"
    assert (
        _full(reg_kwargs={"combo_fev_mult": 1.03})["verdict"]
        == "regression_disagrees"
    )
    assert (
        _full(reg_kwargs={"only_pl_mult": 1.03})["verdict"]
        == "regression_disagrees"
    )
    text = s_mod.format_summary(_full())
    assert "Verdict: improves" in text
    assert "13 fam" in text


def test_t5_stack_final_layer_norm_and_pretrained_parity(
    blp_mods: Any,
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    b_mod, _ = blp_mods
    modeling_t5 = transformers.models.t5.modeling_t5

    # 1. Confirm real T5Stack applies final_layer_norm only to L6.
    torch.manual_seed(0)
    cfg = modeling_t5.T5Config(
        num_layers=6,
        d_model=16,
        d_kv=4,
        d_ff=32,
        num_heads=2,
        vocab_size=32,
        dropout_rate=0.0,
        is_decoder=False,
        use_cache=False,
    )
    stack = modeling_t5.T5Stack(cfg)
    with torch.no_grad():
        stack.final_layer_norm.weight.fill_(3.5)
    stack.eval()
    captured: dict[int, Any] = {}
    hooks = [
        stack.block[i].register_forward_hook(
            lambda _m, _i, o, idx=i + 1: captured.__setitem__(
                idx, o[0].detach().clone()
            )
        )
        for i in range(6)
    ]
    with torch.no_grad():
        out = stack(
            inputs_embeds=torch.randn(2, 5, 16),
            attention_mask=torch.ones(2, 5),
            output_hidden_states=True,
            use_cache=False,
        )
    for h in hooks:
        h.remove()
    assert torch.allclose(out.hidden_states[3], captured[3], atol=1e-6)
    assert not torch.allclose(out.hidden_states[3], out.last_hidden_state)
    assert torch.allclose(
        out.last_hidden_state,
        stack.final_layer_norm(captured[6]),
        atol=1e-6,
    )

    # 2. Verify exact parity of hooked L6-mean / L6-spatial with Pretrained.
    pipe = b_mod._make_fake_pipeline(d_model=16)
    rng = np.random.default_rng(7)
    series = [
        rng.normal(size=(48, 2)),
        np.full((48, 2), np.nan),
        rng.normal(size=(12, 2)),  # Single-patch series for stats edge case.
    ]
    series[2][:, 1] = np.nan  # One unobserved peer channel.
    specs = [
        b_mod.parse_arm(name)
        for name in (
            "L2-mean",
            "L3-mean",
            "L4-mean",
            "L3+L6-mean",
            "L6-mean",
            "L6-spatial",
            "L6-stats",
            "L6-reg",
        )
    ]
    feats = b_mod.extract_bolt_features(
        series, specs, n_channels=2, pipeline=pipe, batch_size=2
    )
    assert np.isnan(feats["L6-mean"][1]).all()
    assert np.isfinite(feats["L6-stats"][0]).all()
    assert np.isfinite(feats["L6-stats"][2, :66]).all()
    assert np.isnan(feats["L6-stats"][2, 66:]).all()
    assert np.isfinite(feats["L6-reg"][0]).all()
    assert np.isfinite(feats["L6-reg"][2, :18]).all()
    assert np.isnan(feats["L6-reg"][2, 18:]).all()
    # Unobserved peer channel matches Pretrained (NaN).
    assert np.isnan(feats["L6-mean"][2, 18:]).all()
    # Compare L6-mean and L6-spatial directly against lazy.time.Pretrained.
    small_recipe = lazy_time._Chronos(16, 16, 2048)
    for pool in ("mean", "spatial"):
        enc = lazy_time.Pretrained(
            model="chronos-bolt-small", pooling=pool, cache=False, batch_size=2
        )
        with (
            mock.patch.dict(
                lazy_time.Pretrained.recipes,
                {"chronos-bolt-small": small_recipe},
            ),
            mock.patch.object(enc, "_network", return_value=pipe),
        ):
            ref = enc.fit_transform(series)
        got = feats[f"L6-{pool}"]
        assert np.allclose(got, ref, atol=1e-6, equal_nan=True)
    # Verify L3+L6-mean stacks normed L3 and L6 (matched RMS scale).
    l3_block = feats["L3-mean"][0, :16]
    l6_block = feats["L6-mean"][0, :16]
    cat_block = feats["L3+L6-mean"][0, :32]
    assert np.allclose(cat_block[:16], l3_block, atol=1e-6)
    assert np.allclose(cat_block[16:], l6_block, atol=1e-6)
    assert 0.5 < np.std(l3_block) / np.std(l6_block) < 2.0


def test_dry_run_all_stages(
    blp_mods: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("torch")
    b_mod, _ = blp_mods
    b_mod.main(["--dry-run", "--stage", "selection"])
    assert "6" in capsys.readouterr().out
    b_mod.main(["--dry-run", "--stage", "confirm", "--winner", "L3-mean"])
    assert "13" in capsys.readouterr().out
    b_mod.main(["--dry-run", "--stage", "regression", "--winner", "L3-mean"])
    assert "L3-mean_only" in capsys.readouterr().out
