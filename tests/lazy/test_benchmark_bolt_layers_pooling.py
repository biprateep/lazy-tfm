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


def _make_stage1_rows(
    s_mod: Any,
    *,
    winner: str = "L3-mean",
    win_delta: float = 0.02,
) -> list[dict[str, Any]]:
    deltas = {arm: -0.002 for arm in s_mod.BASE_CANDIDATE_ARMS}
    deltas[s_mod.REFERENCE_ARM] = 0.0
    deltas[winner] = win_delta
    return _make_cls_rows(s_mod, s_mod.SELECTION_FAMILIES, deltas)


def test_stage2_verdict_branches(blp_mods: Any) -> None:
    _, s_mod = blp_mods

    def _full(
        pfn_delta: float = 0.02,
        icl_delta: float = 0.015,
        override: dict[str, dict[str, float]] | None = None,
        reg_kwargs: dict[str, Any] | None = None,
        drop_icl: bool = False,
        stage1_winner: str | None = "L3-mean",
        stage1_gain: float = 0.02,
    ) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        if stage1_winner is not None:
            rows.extend(
                _make_stage1_rows(
                    s_mod, winner=stage1_winner, win_delta=stage1_gain
                )
            )
        rows.extend(
            _make_cls_rows(
                s_mod,
                s_mod.CONFIRMATION_FAMILIES,
                {"L6-mean": 0.0, "L3-mean": pfn_delta, "stats": -0.02},
                family_override=override,
            )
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
    # Stage 1 enforcement: --winner cannot bypass Stage 1.
    mismatch = _full(stage1_winner="L4-mean")
    assert mismatch["verdict"] == "undecided"
    assert any("disagrees with --winner" in r for r in mismatch["reasons"])
    early = _full(stage1_gain=0.002)
    assert early["verdict"] == "undecided"
    assert any("stopped early" in r for r in early["reasons"])
    no_s1 = _full(stage1_winner=None)
    assert no_s1["verdict"] == "undecided"
    assert "no complete Stage 1 selection rows" in no_s1["reasons"]
    text = s_mod.format_summary(_full())
    assert "Verdict: improves" in text
    assert "13 fam" in text


def test_interaction_ignores_incomplete_arms(blp_mods: Any) -> None:
    _, s_mod = blp_mods
    rows = _make_cls_rows(
        s_mod,
        s_mod.SELECTION_FAMILIES,
        {"L6-mean": 0.0, "L3-mean": 0.02, "L6-stats": 0.02},
    )
    # Drop one seed of L3-mean so it is incomplete.
    dropped = False
    filtered: list[dict[str, Any]] = []
    for row in rows:
        if not dropped and row["arm"] == "L3-mean" and row["seed"] == 2:
            dropped = True
            continue
        filtered.append(row)
    res = s_mod.select_stage1_winner(pd.DataFrame(filtered), n_boot=200)
    assert res["arms"]["L3-mean"]["complete"] is False
    assert res["recommended_interaction"] is None


def test_multi_col_pca_matches_time_combinations(blp_mods: Any) -> None:
    pytest.importorskip("torch")
    b_mod, _ = blp_mods
    tc = b_mod.tc
    rng = np.random.default_rng(123)
    n_tr, n_te = 40, 12
    X_tr = pd.DataFrame(
        {
            "meta": rng.normal(size=n_tr),
            "band_a": [rng.normal(size=(24, 1)) for _ in range(n_tr)],
            "band_b": [rng.normal(size=(24, 1)) for _ in range(n_tr)],
        }
    )
    X_te = pd.DataFrame(
        {
            "meta": rng.normal(size=n_te),
            "band_a": [rng.normal(size=(24, 1)) for _ in range(n_te)],
            "band_b": [rng.normal(size=(24, 1)) for _ in range(n_te)],
        }
    )
    time_cols = ("band_a", "band_b")
    stats_tr, stats_te = b_mod._extract_stats_raw(X_tr, X_te, time_cols)
    bolt_tr = {
        "band_a": rng.normal(size=(n_tr, 18)),
        "band_b": rng.normal(size=(n_tr, 18)),
    }
    bolt_te = {
        "band_a": rng.normal(size=(n_te, 18)),
        "band_b": rng.normal(size=(n_te, 18)),
    }
    got_tr, got_te = b_mod._build_table_features(
        X_tr,
        X_te,
        time_cols,
        stats_tr,
        stats_te,
        bolt_tr,
        bolt_te,
        candidate_columns=7,
        seed=0,
    )

    class _FixedBolt(b_mod._PrecomputedEncoder):
        def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
            return super()._encode(items)

    def _build_tc() -> tuple[pd.DataFrame, pd.DataFrame]:
        pipe, suffixes = tc._build_pipeline(
            "+bolt-small",
            time_cols,
            needs_resample=False,
            n_channels=1,
            model_spec="tabpfn:v3.5",
            params={},
            task="regression",
            seed=0,
            reducer="pca",
            candidate_columns=7,
            standalone_columns=120,
            max_stats_columns=None,
            mantis_pooling="mean",
            minirocket_kernels=168,
            max_cross_channel=20,
            dry_run=True,
        )
        tab = pipe.steps[0][1]
        cols_map = dict(tab.columns)
        for col in time_cols:
            cols_map[f"{col}__cand"] = tc.lazy.Source(
                _FixedBolt({"tr": bolt_tr[col], "te": bolt_te[col]}),
                columns="share",
                method="pca",
            )
        tab = tc.lazy.Tabularizer(
            cols_map,
            n_columns=tab.n_columns,
            table=tab.table,
            random_state=tab.random_state,
        )
        tr_idx = pd.DataFrame({"meta": X_tr["meta"]})
        te_idx = pd.DataFrame({"meta": X_te["meta"]})
        for col in time_cols:
            tr_idx[f"{col}__raw"] = X_tr[col]
            te_idx[f"{col}__raw"] = X_te[col]
            tr_idx[f"{col}__cand"] = [("tr", i) for i in range(n_tr)]
            te_idx[f"{col}__cand"] = [("te", i) for i in range(n_te)]
        del suffixes
        return (
            tab.fit_transform(tr_idx).reset_index(drop=True),
            tab.transform(te_idx).reset_index(drop=True),
        )

    ref_tr, ref_te = _build_tc()
    got_cand = [c for c in got_tr.columns if "__cand__" in c]
    ref_cand = [c for c in ref_tr.columns if "__cand__" in c]
    assert got_cand == ref_cand
    assert len(got_cand) == 7
    assert got_tr.shape == ref_tr.shape
    assert np.allclose(
        got_tr.to_numpy(dtype=float), ref_tr.to_numpy(dtype=float), atol=1e-12
    )
    assert np.allclose(
        got_te.to_numpy(dtype=float), ref_te.to_numpy(dtype=float), atol=1e-12
    )


def test_extraction_error_records_rows_and_continues(
    blp_mods: Any, tmp_path: pathlib.Path
) -> None:
    pytest.importorskip("torch")
    b_mod, _ = blp_mods
    tc = b_mod.tc
    rng = np.random.default_rng(5)

    def _split(name: str) -> dict[str, Any]:
        return {
            "task": "classification",
            "source": name,
            "target": "",
            "X_tr": pd.DataFrame(
                {"series": [rng.normal(size=(24, 1)) for _ in range(12)]}
            ),
            "y_tr": pd.Categorical([i % 2 for i in range(12)], [0, 1]),
            "X_te": pd.DataFrame(
                {"series": [rng.normal(size=(24, 1)) for _ in range(6)]}
            ),
            "y_te": pd.Categorical([i % 2 for i in range(6)], [0, 1]),
            "tr_pos": np.arange(12),
            "te_pos": np.arange(6),
            "time_cols": ("series",),
            "n_channels": 1,
            "is_irregular": False,
            "median_length": 24.0,
            "needs_resample": False,
            "scale": None,
            "scale_method": "",
            "excluded_reason": None,
        }

    calls: list[str] = []

    def _fake_bolt(
        tr_rs: Any,
        te_rs: Any,
        time_cols: Any,
        bolt_specs: Any,
        **_kwargs: Any,
    ) -> Any:
        del tr_rs, te_rs, time_cols
        calls.append("bolt")
        if len(calls) == 1:
            raise RuntimeError("simulated OOM")
        return (
            {s.name: {"series": rng.normal(size=(12, 6))} for s in bolt_specs},
            {s.name: {"series": rng.normal(size=(6, 6))} for s in bolt_specs},
        )

    args = b_mod._parser().parse_args(
        ["--stage", "selection", "--seeds", "0", "--models", "tabpfn:v3.5"]
    )
    out = tmp_path / "err_test.csv"
    mpath = tmp_path / "err_test.csv.manifest.json"
    manifest: dict[str, Any] = {"run": "r0", "datasets": {}}
    done: set[tuple[Any, ...]] = set()
    with (
        mock.patch.object(
            b_mod, "_load_split_data", side_effect=lambda _s, n, _a: _split(n)
        ),
        mock.patch.object(b_mod, "_extract_bolt_by_col", _fake_bolt),
        mock.patch.object(
            b_mod._common,
            "make_model",
            lambda *_a, **_k: tc._DryRunClassifier(),
        ),
    ):
        for ds in ("animals", "ldfpa"):
            b_mod._run_dataset_arms(
                "selection",
                "pyrregular",
                ds,
                ["L6-mean", "L3-mean"],
                args,
                {},
                out,
                done,
                manifest,
                mpath,
                "r0",
            )
    df = pd.read_csv(out)
    a_rows = df.loc[(df["dataset"] == "animals") & (df["arm"] != "no_series")]
    assert not a_rows.empty
    assert (a_rows["status"] == "error").all()
    assert a_rows["error"].str.contains("simulated OOM").all()
    l_rows = df.loc[(df["dataset"] == "ldfpa") & (df["arm"] != "no_series")]
    assert not l_rows.empty
    assert (l_rows["status"] == "ok").all()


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


def test_precomputed_encoder_allows_partial_nan_rejects_inf(
    blp_mods: Any,
) -> None:
    b_mod, _ = blp_mods
    rng = np.random.default_rng(19)
    n_tr, n_te = 16, 6
    stats_tr = {"s": rng.normal(size=(n_tr, 4))}
    stats_te = {"s": rng.normal(size=(n_te, 4))}
    stats_tr["s"][2, 1] = np.nan
    stats_te["s"][1, 3] = np.nan
    bolt_tr = {"s": rng.normal(size=(n_tr, 10))}
    bolt_te = {"s": rng.normal(size=(n_te, 10))}
    bolt_tr["s"][4, 0] = np.nan
    bolt_te["s"][0, 5] = np.nan
    X_tr = pd.DataFrame(
        {
            "meta": rng.normal(size=n_tr),
            "s": [np.zeros((8, 1)) for _ in range(n_tr)],
        }
    )
    X_te = pd.DataFrame(
        {
            "meta": rng.normal(size=n_te),
            "s": [np.zeros((8, 1)) for _ in range(n_te)],
        }
    )
    got_tr, got_te = b_mod._build_table_features(
        X_tr,
        X_te,
        ("s",),
        stats_tr,
        stats_te,
        bolt_tr,
        bolt_te,
        candidate_columns=4,
        seed=0,
    )
    raw_cols = [c for c in got_tr.columns if "__raw__" in c]
    cand_cols = [c for c in got_tr.columns if "__cand__" in c]
    assert len(raw_cols) == 4
    assert len(cand_cols) == 4
    assert got_tr.shape == (n_tr, 1 + 4 + 4)
    assert got_te.shape == (n_te, 1 + 4 + 4)
    assert np.isnan(got_tr[raw_cols].iloc[2, 1])
    assert np.isnan(got_te[raw_cols].iloc[1, 3])

    enc = b_mod._PrecomputedEncoder({"tr": stats_tr["s"]})
    with pytest.raises(ValueError, match="infinite"):
        enc._checked(np.array([[1.0, np.inf]]), 1, 2)
    with pytest.raises(ValueError, match="infinite"):
        enc._checked(np.array([[1.0, -np.inf]]), 1, 2)
    with pytest.raises(ValueError, match="expected"):
        enc._checked(np.array([[1.0, 2.0, 3.0]]), 1, 2)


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
