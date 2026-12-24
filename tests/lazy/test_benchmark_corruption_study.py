# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for the #574 fresh query corruption study."""

from __future__ import annotations

import math
import pathlib
import sys
import tracemalloc
from typing import Any

import numpy as np
import pandas as pd
import pytest

import lazy
from lazy import encoders

_BENCH_DIR = str(pathlib.Path(__file__).resolve().parents[2] / "benchmarks")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import _corruption_study_summary as summary_mod  # noqa: E402
import _fresh_corruption as fc  # noqa: E402
import corruption_study as study  # noqa: E402
import reducer_study  # noqa: E402


class _CachingTextEncoder(encoders.BaseEncoder):
    """Lightweight deterministic text encoder tracking cache writes."""

    modality = "text"

    def __init__(
        self,
        *,
        width: int = 8,
        batch_size: int = 64,
        cache: bool | str | pathlib.Path = False,
    ) -> None:
        self.width = width
        self.batch_size = batch_size
        self.cache = cache
        self.seen_cache_flags: list[Any] = []

    def _width(self) -> int:
        return self.width

    def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
        self.seen_cache_flags.append(self.cache)
        out = np.zeros((len(items), self.width), dtype=np.float32)
        for i, item in enumerate(items):
            s = str(item)
            out[i, 0] = float(len(s)) / 10.0
            out[i, 1] = float(sum(ord(ch) for ch in s) % 97) / 97.0
        return out


class _ImageStatEncoder(encoders.BaseEncoder):
    """Lightweight deterministic image encoder tracking cache flags."""

    modality = "image"

    def __init__(
        self,
        *,
        width: int = 8,
        batch_size: int = 64,
        cache: bool | str | pathlib.Path = False,
    ) -> None:
        self.width = width
        self.batch_size = batch_size
        self.cache = cache
        self.seen_cache_flags: list[Any] = []

    def _width(self) -> int:
        return self.width

    def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
        self.seen_cache_flags.append(self.cache)
        out = np.zeros((len(items), self.width), dtype=np.float32)
        for i, item in enumerate(items):
            arr = np.asarray(item, dtype=np.float32)
            out[i, 0] = float(np.mean(arr)) / 255.0
            out[i, 1] = float(np.std(arr)) / 255.0
        return out


def _mixed_frame(
    n: int = 44, seed: int = 574
) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "txt": [f"alpha{i} beta{i} gamma{i}" for i in range(n)],
            "img": [
                rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
                for _ in range(n)
            ],
            "num": rng.normal(size=n),
        }
    )
    y = X["num"].to_numpy() * 0.8 + rng.normal(0.0, 0.2, size=n)
    return X, y


def test_check1_clean_support_and_unmutated_input(monkeypatch):
    torch = pytest.importorskip("torch")

    from lazy.models import _differentiable as differentiable  # noqa: PLC0415

    X, y = _mixed_frame(44, seed=574)
    txt_before = list(X["txt"])
    img0_before = X["img"].iloc[0].copy()
    num_before = X["num"].to_numpy().copy()

    # Corrupt query frame directly and verify non-mutation + actual change.
    corr = fc.corrupt_query_frame(
        X,
        {"txt": "text", "img": "image"},
        fc.FreshCorruptionConfig(),
        step_seed=7,
    )
    assert list(X["txt"]) == txt_before
    np.testing.assert_array_equal(X["img"].iloc[0], img0_before)
    np.testing.assert_array_equal(X["num"].to_numpy(), num_before)
    assert corr["img"].iloc[0] is None or corr["img"].iloc[0].dtype == np.uint8
    assert not np.array_equal(corr["num"].to_numpy(dtype=float), num_before)

    orig_density = differentiable.density
    seen_queries: list[np.ndarray[Any, Any]] = []
    seen_contexts: list[np.ndarray[Any, Any]] = []

    def _capture_density(
        model: Any,
        label: str,
        query: Any,
        context: Any,
        y_context: Any,
        **kwargs: Any,
    ) -> Any:
        if torch.is_grad_enabled() and getattr(query, "requires_grad", False):
            seen_queries.append(query.detach().cpu().numpy().copy())
            seen_contexts.append(context.detach().cpu().numpy().copy())
        return orig_density(model, label, query, context, y_context, **kwargs)

    monkeypatch.setattr(differentiable, "density", _capture_density)

    cols = {"txt": _CachingTextEncoder(), "img": _ImageStatEncoder()}
    red = encoders.AdaptiveReducer(
        resample_queries=True,
        block_dropout=0.0,
        n_steps=4,
        validate_first=0,
        patience=None,
        random_state=574,
    )
    red_none = encoders.AdaptiveReducer(
        resample_queries=True,
        block_dropout=0.0,
        n_steps=4,
        validate_first=0,
        patience=None,
        random_state=574,
    )
    tab = fc.CorruptingTabularizer(
        cols,
        reducer=red,
        corruption=fc.FreshCorruptionConfig(),
        corruption_seed=574,
        modalities={"txt": "text", "img": "image"},
        record_diagnostics=True,
        random_state=574,
    )
    tab_clean = fc.CorruptingTabularizer(
        {"txt": _CachingTextEncoder(), "img": _ImageStatEncoder()},
        reducer=red_none,
        corruption=fc.FreshCorruptionConfig.none(),
        corruption_seed=574,
        modalities={"txt": "text", "img": "image"},
        record_diagnostics=False,
        random_state=574,
    )
    est = lazy.make_pipeline(
        tab, reducer_study._DryRunDiffModel(device="cpu")
    ).fit(X, y)
    corr_queries = list(seen_queries)
    corr_contexts = list(seen_contexts)
    seen_queries.clear()
    seen_contexts.clear()
    lazy.make_pipeline(
        tab_clean, reducer_study._DryRunDiffModel(device="cpu")
    ).fit(X, y)
    clean_queries = list(seen_queries)
    clean_contexts = list(seen_contexts)

    assert len(est[0].support_clean_checks_) == 5
    assert est[0].corruption_steps_ == 5
    assert all(est[0].support_clean_checks_)
    assert len(corr_queries) == 5
    assert len(clean_queries) == 5
    np.testing.assert_array_equal(corr_contexts[0], clean_contexts[0])
    assert any(
        not np.array_equal(q_c, q_0)
        for q_c, q_0 in zip(corr_queries, clean_queries, strict=True)
    )
    assert list(X["txt"]) == txt_before
    np.testing.assert_array_equal(X["img"].iloc[0], img0_before)


def test_check2_bounded_memory_and_no_cache_writes(tmp_path):
    pytest.importorskip("torch")
    X, y = _mixed_frame(40, seed=11)
    peaks: list[int] = []
    for n_steps in (6, 24):
        cache_dir = tmp_path / f"cache_{n_steps}"
        cache_dir.mkdir()
        txt_enc = _CachingTextEncoder(cache=cache_dir)
        img_enc = _ImageStatEncoder(cache=cache_dir)
        red = encoders.AdaptiveReducer(
            resample_queries=True,
            n_steps=n_steps,
            validate_first=n_steps + 1,
            patience=None,
            random_state=11,
        )
        tab = fc.CorruptingTabularizer(
            {"txt": txt_enc, "img": img_enc},
            reducer=red,
            corruption=fc.FreshCorruptionConfig(),
            corruption_seed=11,
            modalities={"txt": "text", "img": "image"},
            record_diagnostics=False,
            random_state=11,
        )
        tracemalloc.start()
        est = lazy.make_pipeline(
            tab, reducer_study._DryRunDiffModel(device="cpu")
        ).fit(X, y)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks.append(peak)
        fitted_txt = est[0].encoders_["txt"]
        fitted_img = est[0].encoders_["img"]
        # Initial fit encodes once with cache_dir; every step runs uncached.
        assert fitted_txt.seen_cache_flags[0] == cache_dir
        assert len(fitted_txt.seen_cache_flags) >= n_steps + 2
        assert all(f is False for f in fitted_txt.seen_cache_flags[1:])
        assert fitted_txt.cache == cache_dir
        assert fitted_img.seen_cache_flags[0] == cache_dir
        assert len(fitted_img.seen_cache_flags) >= n_steps + 2
        assert all(f is False for f in fitted_img.seen_cache_flags[1:])
        assert fitted_img.cache == cache_dir
        assert est[0].statistics_["img"].cache == cache_dir
        n_before_only = len([f for f in cache_dir.rglob("*") if f.is_file()])
        assert n_before_only > 0
        if n_steps == 6:
            first_cache_count = n_before_only
        else:
            # 4x as many steps must not write extra corrupted cache files.
            assert n_before_only == first_cache_count
    # 4x steps must not inflate peak memory linearly.
    assert peaks[1] <= 2.0 * peaks[0] + 512 * 1024


@pytest.mark.parametrize("block_dropout", [0.0, 0.1])
def test_check3_zero_corruption_matches_455_2(block_dropout: float):
    pytest.importorskip("torch")
    X, y = _mixed_frame(44, seed=23)
    X_tr, y_tr = X.iloc[:36].reset_index(drop=True), y[:36]
    X_te = X.iloc[36:].reset_index(drop=True)
    cols_a = {"txt": _CachingTextEncoder(), "img": _ImageStatEncoder()}
    cols_b = {"txt": _CachingTextEncoder(), "img": _ImageStatEncoder()}
    red_a = encoders.AdaptiveReducer(
        resample_queries=True,
        block_dropout=block_dropout,
        n_steps=4,
        validate_first=0,
        patience=None,
        random_state=23,
    )
    red_b = encoders.AdaptiveReducer(
        resample_queries=True,
        block_dropout=block_dropout,
        n_steps=4,
        validate_first=0,
        patience=None,
        random_state=23,
    )
    est_a = lazy.make_pipeline(
        lazy.Tabularizer(cols_a, reducer=red_a, random_state=23),
        reducer_study._DryRunDiffModel(device="cpu"),
    ).fit(X_tr, y_tr)
    est_b = lazy.make_pipeline(
        fc.CorruptingTabularizer(
            cols_b,
            reducer=red_b,
            corruption=fc.FreshCorruptionConfig.none(),
            corruption_seed=23,
            modalities={"txt": "text", "img": "image"},
            random_state=23,
        ),
        reducer_study._DryRunDiffModel(device="cpu"),
    ).fit(X_tr, y_tr)
    np.testing.assert_allclose(
        est_a[0].history_.to_numpy(),
        est_b[0].history_.to_numpy(),
        rtol=1e-10,
        atol=1e-10,
    )
    assert est_a[0].best_step_ == est_b[0].best_step_
    assert est_a[0].kept_ == est_b[0].kept_
    np.testing.assert_allclose(
        est_a[0].transform(X_te).to_numpy(),
        est_b[0].transform(X_te).to_numpy(),
        rtol=1e-10,
        atol=1e-10,
    )


def test_corrupt_query_frame_table_column_types():
    rng = np.random.default_rng(574)
    n = 120
    X = pd.DataFrame(
        {
            "txt": [f"word{i} tok{i}" for i in range(n)],
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], size=n)),
            "flag_int": rng.integers(0, 2, size=n, dtype=np.int64),
            "year_int": rng.integers(1950, 2025, size=n, dtype=np.int64),
            "flag_bool": rng.choice([False, True], size=n),
            "flag_flt": rng.choice([0.0, 1.0], size=n).astype(np.float64),
            "cont_flt": rng.normal(size=n).astype(np.float64),
        }
    )
    cat_before = X["cat"].copy()
    fi_before = X["flag_int"].to_numpy().copy()
    yi_before = X["year_int"].to_numpy().copy()
    fb_before = X["flag_bool"].to_numpy().copy()
    ff_before = X["flag_flt"].to_numpy().copy()
    cf_before = X["cont_flt"].to_numpy().copy()

    cfg = fc.FreshCorruptionConfig(
        item_drop_rate=0.0,
        text_dropout_fraction=0.0,
        table_mask_rate=0.25,
        table_noise_scale=0.5,
    )
    out = fc.corrupt_query_frame(X, {"txt": "text"}, cfg, step_seed=77)
    # Input frame must stay completely unmutated.
    assert out["cat"].dtype == X["cat"].dtype
    assert list(X["cat"]) == list(cat_before)
    np.testing.assert_array_equal(X["flag_int"].to_numpy(), fi_before)
    np.testing.assert_array_equal(X["year_int"].to_numpy(), yi_before)
    np.testing.assert_array_equal(X["flag_bool"].to_numpy(), fb_before)
    np.testing.assert_array_equal(X["flag_flt"].to_numpy(), ff_before)
    np.testing.assert_array_equal(X["cont_flt"].to_numpy(), cf_before)

    # Every non-continuous column is masked ONLY (never noised).
    assert int(out["cat"].isna().sum()) > 0
    for col, orig in (
        ("flag_int", fi_before),
        ("year_int", yi_before),
        ("flag_bool", fb_before),
        ("flag_flt", ff_before),
    ):
        vals = out[col].to_numpy(dtype=np.float64)
        missing = np.isnan(vals)
        assert bool(missing.any()), col
        np.testing.assert_array_equal(
            vals[~missing], orig[~missing].astype(float)
        )

    # Continuous float column with >2 distinct values gets BOTH noise and mask.
    cf_out = out["cont_flt"].to_numpy(dtype=np.float64)
    cf_miss = np.isnan(cf_out)
    assert bool(cf_miss.any())
    assert not np.array_equal(cf_out[~cf_miss], cf_before[~cf_miss])

    # mango_mass-shaped frame: 1 item column + 2 categorical table columns.
    X_mango = pd.DataFrame(
        {
            "photo": [
                rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
                for _ in range(n)
            ],
            "color": pd.Categorical(rng.choice(["yellow", "green"], size=n)),
            "grade": pd.Categorical(rng.choice(["A", "B", "C"], size=n)),
        }
    )
    out_m = fc.corrupt_query_frame(
        X_mango, {"photo": "image"}, cfg, step_seed=91
    )
    assert int(out_m["color"].isna().sum()) > 0
    assert int(out_m["grade"].isna().sum()) > 0
    assert isinstance(out_m["color"].dtype, pd.CategoricalDtype)
    assert isinstance(out_m["grade"].dtype, pd.CategoricalDtype)


def test_remove_items_attributions_and_reducer_arm():
    pytest.importorskip("torch")
    X, y = _mixed_frame(44, seed=31)
    mods = {"txt": "text", "img": "image"}
    X_0 = fc.remove_test_items(X, mods, 0.0, seed=1)
    assert X_0["txt"].notna().all()
    X_25 = fc.remove_test_items(X, mods, 0.25, seed=1)
    assert int(X_25["txt"].isna().sum()) == round(0.25 * 44)
    assert int(X_25["img"].isna().sum()) == round(0.25 * 44)
    X_50 = fc.remove_test_items(X, mods, 0.50, seed=1)
    assert int(X_50["txt"].isna().sum()) == round(0.50 * 44)

    # Single-item-column removal still works cleanly.
    X_one = fc.remove_test_items(X[["txt"]], {"txt": "text"}, 0.25, seed=1)
    assert int(X_one["txt"].isna().sum()) == round(0.25 * 44)

    # Verify reducer_study arm hook preserves existing DESIGN_ARMS cap.
    assert len(reducer_study.DESIGN_ARMS) == reducer_study.MAX_DESIGN_ARMS
    assert reducer_study.CORRUPTION_ARM not in reducer_study.DESIGN_GRID
    built = reducer_study.build_estimator(
        reducer_study.CORRUPTION_ARM,
        {"txt": _CachingTextEncoder()},
        reducer_study._DryRunDiffModel(device="cpu"),
        seed=3,
    )
    assert isinstance(built[0], fc.CorruptingTabularizer)

    # Compare removal attributions with real lazy.interp.explain permutation.
    from scipy import stats  # noqa: PLC0415

    class _FeatureSensitiveDiffModel(reducer_study._DryRunDiffModel):
        def _clean(self, X_in: Any) -> np.ndarray[Any, Any]:
            arr = np.asarray(X_in, dtype=np.float64)
            return np.where(np.isfinite(arr), arr, 0.0)

        def _fit(self, X_in: pd.DataFrame, y_in: Any) -> None:
            super()._fit(X_in, y_in)
            arr = self._clean(X_in)
            y_arr = np.asarray(y_in, dtype=np.float64)
            design = np.column_stack([arr, np.ones(len(arr))])
            gram = design.T @ design + 1e-2 * np.eye(design.shape[1])
            coef = np.linalg.solve(gram, design.T @ y_arr)
            self._w_ = coef[:-1]
            self._b_ = float(coef[-1])

        def _predict_distribution(
            self, X_in: pd.DataFrame
        ) -> lazy.distributions.HistogramDistribution:
            edges = self.native_grid_.edges
            loc = self._clean(X_in) @ self._w_ + self._b_
            cdf = stats.norm.cdf(edges[None, :], loc[:, None], self._scale_)
            masses = np.diff(cdf, axis=1)
            return lazy.distributions.HistogramDistribution(edges, masses)

    cols = {"txt": _CachingTextEncoder(), "img": _ImageStatEncoder()}
    rng_a = np.random.default_rng(31)
    X_attr = X.copy()
    X_attr["cat"] = pd.Categorical(
        rng_a.choice(["low", "mid", "high"], size=len(X_attr))
    )
    X_attr["flag"] = rng_a.integers(0, 2, size=len(X_attr), dtype=np.int64)
    y_attr = (
        y
        + 0.7 * X_attr["flag"].to_numpy(dtype=np.float64)
        + 0.5 * (X_attr["cat"].astype(str) == "high").to_numpy(dtype=np.float64)
    )
    est_a = lazy.make_pipeline(
        lazy.Tabularizer(
            cols,
            reducer=encoders.AdaptiveReducer(
                resample_queries=True,
                n_steps=1,
                validate_first=0,
                patience=None,
            ),
        ),
        _FeatureSensitiveDiffModel(device="cpu"),
    ).fit(X_attr.iloc[:32], y_attr[:32])
    attr = fc.compare_removal_attributions(
        est_a,
        est_a,
        X_attr.iloc[32:],
        y_attr[32:],
        modalities=mods,
        seed=31,
        n_rows=12,
        n_repeats=2,
    )
    assert attr["n_rows_explained"] == 12
    assert math.isfinite(attr["spearman_rank_corr"])
    assert math.isclose(
        attr["spearman_rank_corr"], 1.0, rel_tol=1e-9, abs_tol=1e-9
    )
    assert math.isfinite(attr["item_share_clean"])
    assert math.isfinite(attr["mean_table_importance_clean"])
    per_col = attr["per_column"]
    assert len(per_col) == X_attr.shape[1]
    for entry in per_col:
        assert math.isfinite(entry["removal_delta_crps_clean"])
        assert math.isfinite(entry["removal_delta_crps_corrupt"])
        assert math.isfinite(entry["perm_importance_clean"])
        assert math.isfinite(entry["perm_importance_corrupt"])
    assert math.isfinite(attr["removal_spearman_rank_corr"])
    assert math.isclose(
        attr["removal_spearman_rank_corr"], 1.0, rel_tol=1e-9, abs_tol=1e-9
    )


def _synth_corr_table(
    *,
    complete_mult: float,
    rem25_mult: float,
    rem50_mult: float,
) -> tuple[pd.DataFrame, set[tuple[object, ...]]]:
    rows: list[dict[str, object]] = []
    expected: set[tuple[object, ...]] = set()
    rng = np.random.default_rng(574)
    for table in study.TABLES:
        jitter = float(rng.normal(0.0, 0.0005))
        for rate, mult in (
            (0.0, complete_mult),
            (0.25, rem25_mult),
            (0.50, rem50_mult),
        ):
            for arm, crps in (
                (summary_mod.BASELINE_ARM, 1.0),
                (summary_mod.CORRUPT_ARM, mult * math.exp(jitter)),
            ):
                expected.add((table, 0, 4096, "tabpfn", 0, 0, arm, rate))
                rows.append(
                    {
                        "dataset": table,
                        "fold": 0,
                        "context_size": 4096,
                        "backend": "tabpfn",
                        "version": "v3.5",
                        "seed": 0,
                        "refit": 0,
                        "arm": arm,
                        "removal_rate": rate,
                        "n_train": 100,
                        "n_test": 50,
                        "n_features": 10,
                        "kept": "network",
                        "used_fallback": 0.0,
                        "best_step": 10.0,
                        "crps": crps,
                        "cde_loss": -1.0,
                        "nll": 0.5,
                        "rmse": 1.0,
                        "fit_seconds": 1.0,
                        "score_seconds": 0.1,
                        "peak_rss_mib": 100.0,
                        "peak_gpu_mib": 200.0,
                        "peak_gpu_reserved_mib": 300.0,
                        "status": "ok",
                        "error": "",
                    }
                )
    return pd.DataFrame(rows), expected


def test_summary_rules_resume_and_oom():
    assert study.DEFAULT_N_REFITS == 3
    df_go, exp_go = _synth_corr_table(
        complete_mult=1.001, rem25_mult=0.98, rem50_mult=0.97
    )
    res_go = summary_mod.summarize_results(
        df_go, expected_slots=exp_go, n_boot=200
    )
    assert res_go["verdict"] == "proceed_574_1"
    assert "proceed_574_1" in summary_mod.format_report(res_go)
    assert res_go["fallback_refits"] == {
        "n_matched_refits": len(study.TABLES),
        "both_fallback": 0,
        "one_fallback": 0,
        "baseline_only_fallback": 0,
        "corrupt_only_fallback": 0,
        "no_fallback": len(study.TABLES),
    }

    # Matched-refit fallback counts deduplicate across the 3 removal rates.
    df_fb = df_go.copy()
    t0, t1, t2 = study.TABLES[0], study.TABLES[1], study.TABLES[2]
    df_fb.loc[df_fb["dataset"] == t0, ["kept", "used_fallback"]] = [
        "default",
        1.0,
    ]
    df_fb.loc[
        (df_fb["dataset"] == t1) & (df_fb["arm"] == summary_mod.BASELINE_ARM),
        ["kept", "used_fallback"],
    ] = ["default", 1.0]
    df_fb.loc[
        (df_fb["dataset"] == t2) & (df_fb["arm"] == summary_mod.CORRUPT_ARM),
        ["kept", "used_fallback"],
    ] = ["default", 1.0]
    attr_df = pd.DataFrame(
        [
            {
                "mean_item_importance_clean": 0.2,
                "mean_item_importance_corrupt": 0.3,
                "spearman_rank_corr": 0.8,
                "removal_mean_item_delta_clean": 0.15,
                "removal_mean_item_delta_corrupt": 0.25,
                "removal_spearman_rank_corr": 0.9,
                "removal_vs_perm_spearman_clean": 0.7,
                "removal_vs_perm_spearman_corrupt": 0.85,
            }
        ]
    )
    res_fb = summary_mod.summarize_results(
        df_fb, expected_slots=exp_go, attributions_df=attr_df, n_boot=200
    )
    assert res_fb["fallback_refits"] == {
        "n_matched_refits": len(study.TABLES),
        "both_fallback": 1,
        "one_fallback": 2,
        "baseline_only_fallback": 1,
        "corrupt_only_fallback": 1,
        "no_fallback": len(study.TABLES) - 3,
    }
    assert math.isclose(
        res_fb["attribution_summary"]["removal_spearman_rank_corr"], 0.9
    )
    assert math.isclose(
        res_fb["attribution_summary"]["spearman_rank_corr"], 0.8
    )
    assert (
        f"fallback_refits (n={len(study.TABLES)}): both=1, one=2"
        in summary_mod.format_report(res_fb)
    )

    # < 1% gain on removed items -> stop_no_gain.
    df_small, exp_small = _synth_corr_table(
        complete_mult=1.0, rem25_mult=0.995, rem50_mult=0.995
    )
    assert (
        summary_mod.summarize_results(
            df_small, expected_slots=exp_small, n_boot=200
        )["verdict"]
        == "stop_no_gain"
    )

    # Complete rows regress > 0.5% -> stop_no_gain.
    df_reg, exp_reg = _synth_corr_table(
        complete_mult=1.01, rem25_mult=0.97, rem50_mult=0.96
    )
    assert (
        summary_mod.summarize_results(
            df_reg, expected_slots=exp_reg, n_boot=200
        )["verdict"]
        == "stop_no_gain"
    )

    # Missing & non-OOM error -> undecided; retry superseding error -> ok.
    assert (
        summary_mod.summarize_results(
            df_go.iloc[:-1], expected_slots=exp_go, n_boot=200
        )["verdict"]
        == "undecided"
    )
    df_err = df_go.copy()
    df_err.loc[0, "status"] = "error"
    assert (
        summary_mod.summarize_results(
            df_err, expected_slots=exp_go, n_boot=200
        )["verdict"]
        == "undecided"
    )
    df_retry = pd.concat([df_err, df_go.iloc[[0]]], ignore_index=True)
    assert (
        summary_mod.summarize_results(
            df_retry, expected_slots=exp_go, n_boot=200
        )["verdict"]
        == "proceed_574_1"
    )

    # OOM excludes both arms (all 6 rows) of that refit and lists it.
    df_oom = df_go.copy()
    df_oom.loc[0, "status"] = "oom"
    df_oom.loc[0, "error"] = "CUDA out of memory"
    res_oom = summary_mod.summarize_results(
        df_oom, expected_slots=exp_go, n_boot=200
    )
    assert res_oom["verdict"] == "proceed_574_1"
    assert res_oom["n_oom_excluded_cases"] == 1
    assert res_oom["n_oom_excluded_slots"] == 6
    assert "oom_excluded_cases (1):" in summary_mod.format_report(res_oom)

    # S1-consistency: ok row with NaN or <= 0 crps -> undecided, naming row.
    for bad_val in (float("nan"), 0.0, -0.2):
        df_bad = df_go.copy()
        df_bad.loc[0, "crps"] = bad_val
        res_bad = summary_mod.summarize_results(
            df_bad, expected_slots=exp_go, n_boot=200
        )
        assert res_bad["verdict"] == "undecided"
        assert str(df_bad.loc[0, "dataset"]) in res_bad["reason"]
        assert res_bad["invalid_score_rows"]

    # S4: 2/8 tables OOM -> 6/8 (75%) -> undecided; 1/8 -> 7/8 (87.5%) -> ok.
    df_oom2 = df_go.copy()
    mask2 = (
        df_oom2["dataset"].isin(list(study.TABLES[:2]))
        & (df_oom2["arm"] == summary_mod.BASELINE_ARM)
        & (df_oom2["removal_rate"] == 0.0)
    )
    df_oom2.loc[mask2, ["status", "crps", "error"]] = [
        "oom",
        float("nan"),
        "CUDA out of memory",
    ]
    res_oom2 = summary_mod.summarize_results(
        df_oom2, expected_slots=exp_go, n_boot=200
    )
    assert res_oom2["verdict"] == "undecided"
    assert "6/8 tables" in res_oom2["reason"]


def test_dry_run_offline(monkeypatch):
    pytest.importorskip("torch")
    X_stub, y_stub = _mixed_frame(44, seed=574)
    monkeypatch.setattr(
        study.budget_study,
        "_load_multabench_cached",
        lambda _name, _home, images=True: (
            X_stub,
            y_stub,
            {"txt": "text", "img": "image"},
        ),
    )
    assert study.main(["--dry-run"]) == 0


def test_smoke_cached():
    pytest.importorskip("torch")
    pytest.importorskip("causilo")
    if not lazy.is_cached("causilo", "v1.0"):
        pytest.skip("causilo:v1.0 not cached")
    try:
        study.budget_study._load_multabench_cached(
            "letterboxd_movies", None, images=True
        )
    except (FileNotFoundError, RuntimeError):
        pytest.skip("letterboxd_movies not cached")
    assert study.main(["--smoke"]) == 0
