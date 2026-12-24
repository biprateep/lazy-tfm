# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for the #751 ensemble-weight shrinkage study."""

from __future__ import annotations

import math
import pathlib
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import lazy
from lazy import base
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics as metrics_lib
from lazy.models import ensemble

_BENCH_DIR = str(pathlib.Path(__file__).resolve().parents[2] / "benchmarks")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import _common  # noqa: E402
import _shrinkage_study_summary as summary_mod  # noqa: E402
import shrinkage_study as study  # noqa: E402


def _hist_probs(
    edges: np.ndarray, means: np.ndarray, scale: float
) -> np.ndarray:
    cdf = stats.norm.cdf(edges[None, :], means[:, None], scale)
    return np.diff(cdf, axis=1)


class _CountingRegressor(base.BaseDensityRegressor):
    def __init__(
        self, offset: float, scale: float, counter: list[str], name: str
    ):
        self.offset = offset
        self.scale = scale
        self.counter = counter
        self.name = name

    def _fit(self, X, y):
        del X
        self.counter.append(self.name)
        arr = np.asarray(y, dtype=float)
        self.native_grid_ = grid_lib.Grid.linear(
            float(arr.min()) - 4.0,
            float(arr.max()) + 4.0,
            64,
            normalization="histogram",
        )

    def _predict_distribution(self, X):
        x0 = X["x0"].to_numpy(dtype=float)
        return distributions.HistogramDistribution(
            self.native_grid_.edges,
            _hist_probs(self.native_grid_.edges, x0 + self.offset, self.scale),
        )

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)

    def _default_grid(self):
        return self.native_grid_


class _CountingQuantileRegressor(base.BaseDensityRegressor):
    def __init__(self, offset: float, spread: float):
        self.offset = offset
        self.spread = spread

    def _fit(self, X, y):
        del X
        arr = np.asarray(y, dtype=float)
        self.native_grid_ = grid_lib.Grid.linear(
            float(arr.min()) - 4.0,
            float(arr.max()) + 4.0,
            64,
            normalization="histogram",
        )

    def _predict_distribution(self, X):
        x0 = X["x0"].to_numpy(dtype=float)
        q = np.array([0.1, 0.25, 0.5, 0.75, 0.9], dtype=np.float64)
        offsets = np.array([-1.28, -0.67, 0.0, 0.67, 1.28]) * self.spread
        return distributions.QuantileDistribution(
            q, (x0 + self.offset)[:, None] + offsets[None, :]
        )

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)

    def _default_grid(self):
        return self.native_grid_


class _CountingClassifier(base.BaseDensityRegressor):
    def __init__(self, sharp: float, counter: list[str], name: str):
        self.sharp = sharp
        self.counter = counter
        self.name = name

    def _fit(self, X, y):
        raise NotImplementedError

    def _predict_pdf(self, X, grid):
        raise NotImplementedError

    def _fit_classes(self, X, y):
        del X, y
        self.counter.append(self.name)

    def _predict_class_proba(self, X):
        z = X["x0"].to_numpy(dtype=float) * self.sharp
        p1 = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        return np.column_stack([1.0 - p1, p1])


def test_common_encode_text_and_oom_helpers():
    tr = pd.DataFrame(
        {
            "num": [1.0, 2.0, 3.0],
            "cat": pd.Categorical(["x", "y", "x"]),
            "text_cat": ["alpha", None, "beta"],
            "range_str": ["40-50 years", "f 50 - 99", "40-50 years"],
            "date_str": ["2013-01-11", "2013-01-12", None],
            "dt": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
        }
    )
    te = pd.DataFrame(
        {
            "num": [4.0],
            "cat": pd.Categorical(["y"], categories=["x", "y"]),
            "text_cat": ["unseen_label"],
            "range_str": ["other"],
            "date_str": ["2013-01-13"],
            "dt": pd.to_datetime(["2020-01-04"]),
        }
    )
    tr_out, te_out = _common.encode_text_columns(tr, te)
    assert tr_out["num"].tolist() == [1.0, 2.0, 3.0]
    assert isinstance(tr_out["cat"].dtype, pd.CategoricalDtype)
    assert isinstance(tr_out["text_cat"].dtype, pd.CategoricalDtype)
    assert list(tr_out["text_cat"].cat.categories) == ["alpha", "beta"]
    assert pd.isna(tr_out["text_cat"].iloc[1])
    assert pd.isna(te_out["text_cat"].iloc[0])
    # Non-date strings containing '-' must stay categorical.
    assert isinstance(tr_out["range_str"].dtype, pd.CategoricalDtype)
    assert pd.isna(te_out["range_str"].iloc[0])
    # Date strings become float64 UTC days since 1970.
    assert pd.api.types.is_float_dtype(tr_out["date_str"].dtype)
    assert tr_out["date_str"].iloc[1] - tr_out["date_str"].iloc[0] == 1.0
    assert pd.isna(tr_out["date_str"].iloc[2])
    assert te_out["date_str"].iloc[0] - tr_out["date_str"].iloc[1] == 1.0
    assert pd.api.types.is_float_dtype(tr_out["dt"].dtype)

    class OutOfMemoryError(RuntimeError):
        pass

    assert _common.is_oom_error(MemoryError("boom"))
    assert _common.is_oom_error(OutOfMemoryError("alloc failed"))
    assert _common.is_oom_error("CUDA out of memory. Tried to allocate 2 GiB")
    assert _common.is_oom_error("CUBLAS_STATUS_ALLOC_FAILED")
    chained = RuntimeError("wrapper")
    chained.__cause__ = RuntimeError("cannot allocate memory")
    assert _common.is_oom_error(chained)
    assert not _common.is_oom_error(ValueError("room full"))
    assert not _common.is_oom_error("invalid feature dtype")


def test_dataset_halves_and_eligible_val_sizes():
    halves = study.dataset_halves()
    assert halves == study.dataset_halves()
    ctr = [k for k in halves if k.startswith("ctr23_")]
    tab = [k for k in halves if k.startswith("tabarena_")]
    assert len(ctr) == 35
    assert sum(halves[k] == "selection" for k in ctr) == 17
    assert sum(halves[k] == "confirmation" for k in ctr) == 18
    assert len(tab) == 38
    assert sum(halves[k] == "selection" for k in tab) == 19
    assert sum(halves[k] == "confirmation" for k in tab) == 19
    assert study.eligible_val_sizes(260) == [50]
    assert study.eligible_val_sizes(400) == [50, 200]
    assert study.eligible_val_sizes(1200) == [50, 200, 1000]


def test_per_member_cache_sharing_and_native_parity(tmp_path):
    rng = np.random.default_rng(751)
    n_fit, n_val, n_test = 30, 25, 20
    X_all = pd.DataFrame({"x0": rng.normal(size=n_fit + n_val + n_test)})
    y_all = X_all["x0"].to_numpy() + rng.normal(0.0, 0.35, size=len(X_all))
    X_fit, y_fit = X_all.iloc[:n_fit], y_all[:n_fit]
    X_val, y_val = (
        X_all.iloc[n_fit : n_fit + n_val],
        y_all[n_fit : n_fit + n_val],
    )
    X_test, y_test = X_all.iloc[n_fit + n_val :], y_all[n_fit + n_val :]

    # diverse and one_weak share tabpfn, tabicl, causilo -> 5 total fits, not 8.
    fitted: list[str] = []

    def _factory(mid: str):
        offsets = {
            "tabpfn": (0.0, 0.4),
            "tabicl": (0.4, 0.8),
            "causilo": (-0.3, 0.7),
            "kumo_small": (0.9, 1.2),
            "tabpfn_weak": (1.5, 1.8),
        }
        off, sc = offsets[mid]
        return _CountingRegressor(off, sc, fitted, mid)

    b_div = study.load_member_set_bundle(
        tmp_path,
        dataset="syn",
        fold=0,
        task="regression",
        member_ids=study.MEMBER_SET_MEMBERS["diverse"],
        X_fit=X_fit,
        y_fit=y_fit,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        commit="test-commit",
        seed=751,
        max_val=n_val,
        max_fit_rows=n_fit,
        max_test=n_test,
        make_member=_factory,
        dry_run=True,
    )
    assert len(fitted) == 4
    b_weak = study.load_member_set_bundle(
        tmp_path,
        dataset="syn",
        fold=0,
        task="regression",
        member_ids=study.MEMBER_SET_MEMBERS["one_weak"],
        X_fit=X_fit,
        y_fit=y_fit,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        commit="test-commit",
        seed=751,
        max_val=n_val,
        max_fit_rows=n_fit,
        max_test=n_test,
        make_member=_factory,
        dry_run=True,
    )
    assert len(fitted) == 5
    assert fitted.count("tabpfn") == 1
    assert fitted.count("tabicl") == 1
    assert fitted.count("causilo") == 1
    assert b_weak["member_names"] == list(study.MEMBER_SET_MEMBERS["one_weak"])

    # Native Quantile + Histogram parity against LazyEnsembleModel.
    q_m0 = _CountingQuantileRegressor(0.0, 0.6)
    q_m1 = _CountingRegressor(0.6, 1.1, [], "h1")
    w_cmp = np.array([0.35, 0.65], dtype=np.float64)
    for pooling in study.POOLINGS:
        ens = ensemble.LazyEnsembleModel(
            [q_m0, q_m1], pooling=pooling, weights=w_cmp
        )
        ens.fit(X_fit, y_fit)
        expected_loss = -float(ens.score(X_test, y_test))
        d0 = ens.estimators_[0].predict_distribution(X_test)
        d1 = ens.estimators_[1].predict_distribution(X_test)
        got_loss = study._score_pool(
            "regression",
            [d0, d1],
            y_test,
            w_cmp,
            pooling=pooling,
            pool_grid=ens.native_grid_,
        )
        assert math.isclose(
            got_loss, expected_loss, rel_tol=1e-12, abs_tol=1e-12
        )

    # Outer test poison check and both poolings scored.
    for pooling in study.POOLINGS:
        rows_clean = study.score_saved_forecasts(
            b_div,
            dataset="syn",
            suite="ctr23",
            half="selection",
            fold=0,
            member_set="diverse",
            n_val=20,
            n_fit=n_fit,
            pooling=pooling,
            seed=751,
            fixed_grid=(0.1, 1.0),
        )
        poison = dict(b_div, y_test=y_test + 1e6)
        rows_poison = study.score_saved_forecasts(
            poison,
            dataset="syn",
            suite="ctr23",
            half="selection",
            fold=0,
            member_set="diverse",
            n_val=20,
            n_fit=n_fit,
            pooling=pooling,
            seed=751,
            fixed_grid=(0.1, 1.0),
        )
        for rc, rp in zip(rows_clean, rows_poison, strict=True):
            assert rc["pooling"] == pooling
            assert rc["weights_json"] == rp["weights_json"]
            assert rc["selected_shrinkage"] == rp["selected_shrinkage"]

    # Classification parity: positive loss == full Brier score == -ens.score.
    clf_calls: list[str] = []
    y_clf = pd.Categorical(
        np.where(X_all["x0"].to_numpy() > 0, "pos", "neg"),
        categories=["neg", "pos"],
    )
    b_clf = study.load_member_set_bundle(
        tmp_path / "clf",
        dataset="syn_clf",
        fold=0,
        task="classification",
        member_ids=("c0", "c1"),
        X_fit=X_fit,
        y_fit=y_clf[:n_fit],
        X_val=X_val,
        y_val=y_clf[n_fit : n_fit + n_val],
        X_test=X_test,
        y_test=y_clf[n_fit + n_val :],
        commit="test-commit",
        seed=751,
        max_val=n_val,
        max_fit_rows=n_fit,
        max_test=n_test,
        make_member=lambda mid: _CountingClassifier(
            2.5 if mid == "c0" else 0.1, clf_calls, mid
        ),
        dry_run=True,
    )
    assert len(clf_calls) == 2
    for pooling in study.POOLINGS:
        c_rows = study.score_saved_forecasts(
            b_clf,
            dataset="syn_clf",
            suite="tabarena",
            half="confirmation",
            fold=0,
            member_set="diverse",
            n_val=20,
            n_fit=n_fit,
            pooling=pooling,
            seed=751,
            fixed_grid=(0.1, 1.0),
        )
        assert len(c_rows) == 5
        eq_row = c_rows[0]
        ens_c = ensemble.LazyEnsembleModel(
            [
                _CountingClassifier(2.5, [], "c0"),
                _CountingClassifier(0.1, [], "c1"),
            ],
            pooling=pooling,
            weights=[0.5, 0.5],
        ).fit(X_fit, y_clf[:n_fit])
        ref_brier = -float(ens_c.score(X_test, y_clf[n_fit + n_val :]))
        assert math.isclose(
            float(eq_row["score"]), ref_brier, rel_tol=1e-12, abs_tol=1e-12
        )
        probs = ensemble._pool_classes(
            b_clf["test_dists"],
            np.array([0.5, 0.5]),
            pooling,
            b_clf["classes"],
            ordered=False,
        )
        assert math.isclose(
            float(eq_row["score"]),
            float(
                metrics_lib.brier_score(
                    y_clf[n_fit + n_val :], probs, classes=b_clf["classes"]
                )
            ),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )


def test_dry_run_and_smoke(tmp_path):
    assert study.main(["--dry-run"]) == 0
    if not lazy.is_cached("causilo", "v1.0"):
        pytest.skip("causilo:v1.0 not cached")
    assert study._run_smoke(tmp_path / "smoke") == 0


def test_forecast_cache_provenance_checks(tmp_path):
    rng = np.random.default_rng(751)
    n_fit, n_val, n_test = 30, 25, 20
    X_all = pd.DataFrame({"x0": rng.normal(size=n_fit + n_val + n_test)})
    y_all = X_all["x0"].to_numpy() + rng.normal(0.0, 0.35, size=len(X_all))
    X_fit, y_fit = X_all.iloc[:n_fit], y_all[:n_fit]
    X_val = X_all.iloc[n_fit : n_fit + n_val]
    X_test = X_all.iloc[n_fit + n_val :]
    cache = tmp_path / "syn__f0__tabpfn.joblib"
    calls: list[str] = []

    base_settings = study._forecast_settings(
        dataset="syn",
        fold=0,
        member_id="tabpfn",
        seed=751,
        max_val=25,
        max_fit_rows=4000,
        max_test=20,
        n_fit=n_fit,
        n_val=n_val,
        n_test=n_test,
    )
    study._save_or_load_member(
        cache,
        member_id="tabpfn",
        task="regression",
        X_fit=X_fit,
        y_fit=y_fit,
        X_val=X_val,
        X_test=X_test,
        commit="commit_a",
        forecast_settings=base_settings,
        estimator_factory=lambda: _CountingRegressor(0.0, 0.5, calls, "tabpfn"),
        dry_run=True,
    )
    assert len(calls) == 1

    # Matching commit and settings reuse cache without refitting.
    study._save_or_load_member(
        cache,
        member_id="tabpfn",
        task="regression",
        X_fit=X_fit,
        y_fit=y_fit,
        X_val=X_val,
        X_test=X_test,
        commit="commit_a",
        forecast_settings=base_settings,
        estimator_factory=lambda: (_ for _ in ()).throw(
            AssertionError("must reuse cache")
        ),
        dry_run=True,
    )
    assert len(calls) == 1

    with pytest.raises(ValueError, match="commit"):
        study._save_or_load_member(
            cache,
            member_id="tabpfn",
            task="regression",
            X_fit=X_fit,
            y_fit=y_fit,
            X_val=X_val,
            X_test=X_test,
            commit="commit_b",
            forecast_settings=base_settings,
            load_only=True,
            dry_run=True,
        )

    for key, bad_val in (
        ("seed", 752),
        ("max_fit_rows", 2000),
        ("max_val", 50),
        ("max_test", 10),
    ):
        altered = {**base_settings, key: bad_val}
        with pytest.raises(ValueError, match=key):
            study._save_or_load_member(
                cache,
                member_id="tabpfn",
                task="regression",
                X_fit=X_fit,
                y_fit=y_fit,
                X_val=X_val,
                X_test=X_test,
                commit="commit_a",
                forecast_settings=altered,
                load_only=True,
                dry_run=True,
            )

    legacy = tmp_path / "legacy.joblib"
    joblib.dump({"member_id": "tabpfn", "task": "regression"}, legacy)
    with pytest.raises(ValueError, match="provenance metadata"):
        study._save_or_load_member(
            legacy,
            member_id="tabpfn",
            task="regression",
            X_fit=X_fit,
            y_fit=y_fit,
            X_val=X_val,
            X_test=X_test,
            commit="commit_a",
            forecast_settings=base_settings,
            load_only=True,
            dry_run=True,
        )


def test_stage_forecasts_and_scores_separation(tmp_path, monkeypatch):
    class _Split:
        def __init__(self, X, y):
            self.X = X
            self.y = y

    rng = np.random.default_rng(751)
    X_tr = pd.DataFrame({"x0": rng.normal(size=260)})
    y_tr = X_tr["x0"].to_numpy() + rng.normal(0.0, 0.35, size=260)
    X_te = pd.DataFrame({"x0": rng.normal(size=20)})
    y_te = X_te["x0"].to_numpy() + rng.normal(0.0, 0.35, size=20)
    tr_split = _Split(X_tr, y_tr)
    te_split = _Split(X_te, y_te)

    def _fake_load(name, split=True, fold=0):
        del name, split, fold
        return tr_split, te_split

    monkeypatch.setattr(study.datasets, "load_dataset", _fake_load)
    monkeypatch.setattr(
        study, "dataset_halves", lambda seed=751: {"syn_a": "selection"}
    )
    monkeypatch.setattr(
        study, "_suite_and_task", lambda name: ("ctr23", "regression")
    )
    monkeypatch.setattr(study, "_git_state", lambda root: ("abc123", False))

    fitted: list[str] = []
    offsets = {
        "tabpfn": (0.0, 0.4),
        "tabicl": (0.4, 0.8),
        "causilo": (-0.3, 0.7),
        "kumo_small": (0.9, 1.2),
        "tabpfn_weak": (1.5, 1.8),
    }

    def _fake_build(mid, *, seed, device):
        del seed, device
        off, sc = offsets[mid]
        return _CountingRegressor(off, sc, fitted, mid)

    monkeypatch.setattr(study, "_build_member", _fake_build)
    orig_score = study.score_saved_forecasts
    monkeypatch.setattr(study, "FIXED_CANDIDATES", ("fixed@0.1", "fixed@1"))
    monkeypatch.setattr(
        study,
        "ALL_CANDIDATES",
        ("equal", "free", "fixed@0.1", "fixed@1", "automatic"),
    )
    monkeypatch.setattr(
        study,
        "score_saved_forecasts",
        lambda *a, **kw: orig_score(*a, fixed_grid=(0.1, 1.0), **kw),
    )

    fdir = tmp_path / "forecasts"
    out_csv = tmp_path / "scores.csv"
    base_args = [
        "--datasets",
        "syn_a",
        "--member-sets",
        "diverse",
        "one_weak",
        "--val-sizes",
        "50",
        "--forecast-dir",
        str(fdir),
        "--out",
        str(out_csv),
        "--max-fit-rows",
        "200",
        "--max-test",
        "20",
        "--seed",
        "751",
    ]
    assert study.main(["--stage", "forecasts", *base_args]) == 0
    assert not out_csv.exists()
    assert len(fitted) == 5
    for mid in ("tabpfn", "tabicl", "causilo", "kumo_small", "tabpfn_weak"):
        path = fdir / f"syn_a__f0__{mid}.joblib"
        assert path.is_file()
        saved = joblib.load(path)
        assert saved["commit"] == "abc123"
        assert saved["forecast_settings"]["seed"] == 751
        assert saved["forecast_settings"]["max_fit_rows"] == 200

    # Scores stage must never fit a model.
    monkeypatch.setattr(
        study,
        "_build_member",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("scores stage must never fit a model")
        ),
    )
    assert study.main(["--stage", "scores", *base_args]) == 0
    df = pd.read_csv(out_csv)
    assert set(df["pooling"]) == {"geometric", "linear"}
    assert set(df["member_set"]) == {"diverse", "one_weak"}
    assert (df["status"] == "ok").all()
    assert len(df) == 2 * 2 * len(study.ALL_CANDIDATES)

    # Mismatched seed during scores fails loudly.
    bad_seed_args = [
        "--datasets",
        "syn_a",
        "--member-sets",
        "diverse",
        "--val-sizes",
        "50",
        "--forecast-dir",
        str(fdir),
        "--out",
        str(tmp_path / "bad_seed.csv"),
        "--max-fit-rows",
        "200",
        "--max-test",
        "20",
        "--seed",
        "999",
    ]
    with pytest.raises(ValueError, match="seed"):
        study.main(["--stage", "scores", *bad_seed_args])

    # Missing forecast is reported as missing (exit 2) and never refitted.
    (fdir / "syn_a__f0__kumo_small.joblib").unlink()
    out_missing = tmp_path / "missing.csv"
    missing_args = [
        "--datasets",
        "syn_a",
        "--member-sets",
        "diverse",
        "one_weak",
        "--val-sizes",
        "50",
        "--forecast-dir",
        str(fdir),
        "--out",
        str(out_missing),
        "--max-fit-rows",
        "200",
        "--max-test",
        "20",
        "--seed",
        "751",
    ]
    assert study.main(["--stage", "scores", *missing_args]) == 2
    df_miss = pd.read_csv(out_missing)
    assert set(df_miss["member_set"]) == {"one_weak"}
    expected: set[tuple[str, int, str, int, str, str]] = set()
    for mset in ("diverse", "one_weak"):
        for pol in study.POOLINGS:
            for cand in study.ALL_CANDIDATES:
                expected.add(("syn_a", 0, mset, 50, pol, cand))
    res_miss = summary_mod.summarize_results(
        df_miss,
        expected_slots=expected,
        fixed_candidates=study.FIXED_CANDIDATES,
        n_boot=50,
    )
    assert res_miss["verdict"] == "undecided"
    assert res_miss["n_missing"] == 2 * len(study.ALL_CANDIDATES)
    assert res_miss["n_failed"] == 0

    # OOM during forecasts persists sentinel and propagates to scores stage.
    fdir_oom = tmp_path / "forecasts_oom"
    out_oom = tmp_path / "scores_oom.csv"

    def _oom_build(mid, *, seed, device):
        del seed, device
        if mid == "tabpfn_weak":
            raise MemoryError("CUDA out of memory")
        off, sc = offsets[mid]
        return _CountingRegressor(off, sc, [], mid)

    monkeypatch.setattr(study, "_build_member", _oom_build)
    oom_args = [
        "--datasets",
        "syn_a",
        "--member-sets",
        "diverse",
        "one_weak",
        "--val-sizes",
        "50",
        "--forecast-dir",
        str(fdir_oom),
        "--out",
        str(out_oom),
        "--max-fit-rows",
        "200",
        "--max-test",
        "20",
        "--seed",
        "751",
    ]
    assert study.main(["--stage", "forecasts", *oom_args]) == 0
    monkeypatch.setattr(
        study,
        "_build_member",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("scores stage must never fit a model")
        ),
    )
    assert study.main(["--stage", "scores", *oom_args]) == 0
    df_oom = pd.read_csv(out_oom)
    assert (df_oom[df_oom["member_set"] == "diverse"]["status"] == "ok").all()
    assert (df_oom[df_oom["member_set"] == "one_weak"]["status"] == "oom").all()


def _synth_table(
    *,
    geom_mults: dict[str, float],
    lin_mults: dict[str, float] | None = None,
    conf_fixed_50_mult: float | None = None,
) -> tuple[pd.DataFrame, set[tuple[str, int, str, int, str, str]]]:
    fixed_cands = ("fixed@0.1", "fixed@1")
    all_cands = ("equal", "free", *fixed_cands, "automatic")
    lin = geom_mults if lin_mults is None else lin_mults
    rows: list[dict[str, object]] = []
    expected: set[tuple[str, int, str, int, str, str]] = set()
    rng = np.random.default_rng(751)
    for pooling, mults in (("geometric", geom_mults), ("linear", lin)):
        for half in ("selection", "confirmation"):
            for di in range(10):
                ds = f"{half}_{di}"
                jitter = float(rng.normal(0.0, 0.0005))
                for n_val in (50, 200):
                    eq = 1.0
                    for cand in all_cands:
                        expected.add((ds, 0, "diverse", n_val, pooling, cand))
                        if cand == "equal":
                            mult = 1.0
                        elif half == "selection":
                            if cand == "fixed@1":
                                mult = mults["sel_fixed"]
                            elif cand == "fixed@0.1":
                                mult = mults["sel_fixed"] * 1.03
                            elif cand == "automatic":
                                mult = mults["sel_auto"]
                            else:
                                mult = 1.0
                        else:
                            if cand == "free":
                                mult = mults["conf_free"]
                            elif cand == "fixed@1":
                                mult = (
                                    conf_fixed_50_mult
                                    if (
                                        pooling == "geometric"
                                        and n_val == 50
                                        and conf_fixed_50_mult is not None
                                    )
                                    else mults["conf_fixed"]
                                )
                            elif cand == "fixed@0.1":
                                mult = mults["conf_fixed"] * 1.03
                            else:
                                mult = mults["conf_auto"]
                        sc = max(
                            1e-6,
                            eq
                            * mult
                            * math.exp(jitter if cand != "equal" else 0.0),
                        )
                        rows.append(
                            {
                                "dataset": ds,
                                "suite": "ctr23",
                                "task": "regression",
                                "half": half,
                                "fold": 0,
                                "member_set": "diverse",
                                "n_val": n_val,
                                "pooling": pooling,
                                "n_fit": 300,
                                "n_test": 100,
                                "candidate": cand,
                                "shrinkage": cand,
                                "selected_shrinkage": "1",
                                "score": sc,
                                "equal_score": eq,
                                "log_ratio": math.log(sc / eq),
                                "weights_json": "[0.5, 0.5]",
                                "max_weight": 0.5,
                                "eff_n_members": 2.0,
                                "forecast_seconds": 0.1,
                                "opt_seconds": 0.01,
                                "peak_rss_mib": 100.0,
                                "peak_gpu_mib": float("nan"),
                                "status": "ok",
                                "error": "",
                            }
                        )
    return pd.DataFrame(rows), expected


def test_load_done_keep_last_retries_error(tmp_path):
    csv_path = tmp_path / "study.csv"
    base_row = {
        "dataset": "ds",
        "suite": "ctr23",
        "task": "regression",
        "half": "selection",
        "fold": 0,
        "member_set": "diverse",
        "n_val": 50,
        "pooling": "geometric",
        "n_fit": 200,
        "n_test": 50,
        "shrinkage": "1",
        "selected_shrinkage": "1",
        "score": 1.0,
        "equal_score": 1.0,
        "log_ratio": 0.0,
        "weights_json": "[0.5, 0.5]",
        "max_weight": 0.5,
        "eff_n_members": 2.0,
        "forecast_seconds": 0.1,
        "opt_seconds": 0.01,
        "peak_rss_mib": 10.0,
        "peak_gpu_mib": float("nan"),
        "error": "",
    }
    rows = [
        {**base_row, "candidate": "a", "status": "error", "error": "boom"},
        {**base_row, "candidate": "b", "status": "error", "error": "boom"},
        {**base_row, "candidate": "b", "status": "ok"},
        {
            **base_row,
            "candidate": "c",
            "status": "oom",
            "error": "out of memory",
        },
    ]
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    done = study._load_done(csv_path)
    assert ("ds", 0, "diverse", 50, "geometric", "a") not in done
    assert ("ds", 0, "diverse", 50, "geometric", "b") in done
    assert ("ds", 0, "diverse", 50, "geometric", "c") in done


def test_summary_rules_oom_exclusion_and_dual_pooling():
    fixed = ("fixed@0.1", "fixed@1")
    geom_fixed = {
        "sel_fixed": 0.9505,
        "sel_auto": 0.9500,
        "conf_free": 0.98,
        "conf_fixed": 0.95,
        "conf_auto": 0.96,
    }
    lin_free = {
        "sel_fixed": 0.95,
        "sel_auto": 0.96,
        "conf_free": 0.94,
        "conf_fixed": 0.97,
        "conf_auto": 0.97,
    }
    df, exp = _synth_table(geom_mults=geom_fixed, lin_mults=lin_free)

    # Primary verdict follows geometric; linear verdict reported beside it.
    res_dual = summary_mod.summarize_results(
        df, expected_slots=exp, fixed_candidates=fixed, n_boot=200
    )
    assert res_dual["primary_pooling"] == "geometric"
    assert res_dual["rule1_winner"] == "fixed@1"
    assert res_dual["verdict"] == "default_fixed"
    assert res_dual["linear"]["verdict"] == "default_free"
    report = summary_mod.format_report(res_dual)
    assert "[geometric] verdict: default_fixed" in report
    assert "[linear] verdict: default_free" in report

    # Missing slot -> undecided.
    res_miss = summary_mod.summarize_results(
        df.iloc[:-1], expected_slots=exp, fixed_candidates=fixed, n_boot=200
    )
    assert res_miss["verdict"] == "undecided"
    assert res_miss["n_missing"] == 1

    # Non-OOM failed row -> undecided, unless superseded by later ok row.
    df_fail = df.copy()
    df_fail.loc[0, "status"] = "error"
    res_fail = summary_mod.summarize_results(
        df_fail, expected_slots=exp, fixed_candidates=fixed, n_boot=200
    )
    assert res_fail["verdict"] == "undecided"
    assert res_fail["n_failed"] == 1

    df_retried = pd.concat([df_fail, df.iloc[[0]]], ignore_index=True)
    res_retried = summary_mod.summarize_results(
        df_retried, expected_slots=exp, fixed_candidates=fixed, n_boot=200
    )
    assert res_retried["verdict"] == "default_fixed"

    # OOM row excludes its full (dataset, fold, member_set, n_val, pooling).
    df_oom = df.copy()
    df_oom.loc[0, "status"] = "oom"
    df_oom.loc[0, "error"] = "CUDA out of memory"
    res_oom = summary_mod.summarize_results(
        df_oom, expected_slots=exp, fixed_candidates=fixed, n_boot=200
    )
    assert res_oom["verdict"] == "default_fixed"
    assert res_oom["n_oom_excluded_cases"] == 1
    assert res_oom["n_oom_excluded_slots"] == 5
    oom_report = summary_mod.format_report(res_oom)
    assert "oom_excluded_cases (1):" in oom_report
    assert "selection_0" in oom_report

    # Rule 1 automatic win + Rule 2b small-val tie + Rule 4 equal unbeaten.
    df_auto, exp_auto = _synth_table(
        geom_mults={
            "sel_fixed": 0.96,
            "sel_auto": 0.94,
            "conf_free": 0.98,
            "conf_fixed": 0.97,
            "conf_auto": 0.94,
        }
    )
    res_auto = summary_mod.summarize_results(
        df_auto, expected_slots=exp_auto, fixed_candidates=fixed, n_boot=200
    )
    assert res_auto["rule1_winner"] == "automatic"
    assert res_auto["verdict"] == "default_automatic"

    df_50, exp_50 = _synth_table(
        geom_mults={
            "sel_fixed": 0.95,
            "sel_auto": 0.96,
            "conf_free": 0.98,
            "conf_fixed": 0.99,
            "conf_auto": 0.99,
        },
        conf_fixed_50_mult=0.97,
    )
    res_50 = summary_mod.summarize_results(
        df_50, expected_slots=exp_50, fixed_candidates=fixed, n_boot=200
    )
    assert res_50["verdict"] == "default_fixed"

    df_eq, exp_eq = _synth_table(
        geom_mults={
            "sel_fixed": 0.99,
            "sel_auto": 0.99,
            "conf_free": 1.02,
            "conf_fixed": 1.01,
            "conf_auto": 1.01,
        }
    )
    res_eq = summary_mod.summarize_results(
        df_eq, expected_slots=exp_eq, fixed_candidates=fixed, n_boot=200
    )
    assert res_eq["guide_note_equal_unbeaten"] is True
    eq_report = summary_mod.format_report(res_eq)
    assert "rule4:" in eq_report
    assert "equal weights were not beaten by any learned candidate" in eq_report


def test_summary_rejects_invalid_ok_scores_and_under_80pct_oom_per_half():
    fixed = ("fixed@0.1", "fixed@1")
    geom = {
        "sel_fixed": 0.9505,
        "sel_auto": 0.9500,
        "conf_free": 0.98,
        "conf_fixed": 0.95,
        "conf_auto": 0.96,
    }
    df, exp = _synth_table(geom_mults=geom)

    # S2: single ok row with NaN or <= 0 score -> undecided, naming row.
    for half in ("selection", "confirmation"):
        for bad_val in (float("nan"), 0.0, -1.0):
            df_bad = df.copy()
            idx = df_bad[
                (df_bad["half"] == half)
                & (df_bad["pooling"] == "geometric")
                & (df_bad["candidate"] == "fixed@1")
            ].index[0]
            df_bad.loc[idx, "score"] = bad_val
            res_bad = summary_mod.summarize_results(
                df_bad, expected_slots=exp, fixed_candidates=fixed, n_boot=200
            )
            assert res_bad["verdict"] == "undecided"
            assert str(df_bad.loc[idx, "dataset"]) in res_bad["reason"]
            assert res_bad["invalid_score_rows"]

    # S2: all n_val rows NaN for one dataset -> undecided (not fallthrough).
    for ds_name in ("selection_0", "confirmation_0"):
        df_ds = df.copy()
        m_ds = (
            (df_ds["dataset"] == ds_name)
            & (df_ds["pooling"] == "geometric")
            & (df_ds["candidate"] == "fixed@1")
        )
        df_ds.loc[m_ds, "score"] = float("nan")
        res_ds = summary_mod.summarize_results(
            df_ds, expected_slots=exp, fixed_candidates=fixed, n_boot=200
        )
        assert res_ds["verdict"] == "undecided"
        assert ds_name in res_ds["reason"]

    # S4: 3/10 OOM tables in selection -> 7/10 (70%) -> undecided.
    df_s_oom = df.copy()
    m_sel = (
        (
            df_s_oom["dataset"].isin(
                ["selection_0", "selection_1", "selection_2"]
            )
        )
        & (df_s_oom["pooling"] == "geometric")
        & (df_s_oom["candidate"] == "fixed@1")
    )
    df_s_oom.loc[m_sel, ["status", "score", "error"]] = [
        "oom",
        float("nan"),
        "CUDA out of memory",
    ]
    res_s_oom = summary_mod.summarize_results(
        df_s_oom, expected_slots=exp, fixed_candidates=fixed, n_boot=200
    )
    assert res_s_oom["verdict"] == "undecided"
    assert "7/10 selection tables" in res_s_oom["reason"]

    # S4: 3/10 OOM tables in confirmation -> 7/10 (70%) -> undecided.
    df_c_oom = df.copy()
    m_conf = (
        (
            df_c_oom["dataset"].isin(
                ["confirmation_0", "confirmation_1", "confirmation_2"]
            )
        )
        & (df_c_oom["pooling"] == "geometric")
        & (df_c_oom["candidate"] == "fixed@1")
    )
    df_c_oom.loc[m_conf, ["status", "score", "error"]] = [
        "oom",
        float("nan"),
        "CUDA out of memory",
    ]
    res_c_oom = summary_mod.summarize_results(
        df_c_oom, expected_slots=exp, fixed_candidates=fixed, n_boot=200
    )
    assert res_c_oom["verdict"] == "undecided"
    assert "7/10 confirmation tables" in res_c_oom["reason"]

    # S4: 2/10 OOM tables in each half -> 8/10 (80%) -> default_fixed.
    df_ok8 = df.copy()
    m_ok8 = (
        (
            df_ok8["dataset"].isin(
                [
                    "selection_0",
                    "selection_1",
                    "confirmation_0",
                    "confirmation_1",
                ]
            )
        )
        & (df_ok8["pooling"] == "geometric")
        & (df_ok8["candidate"] == "fixed@1")
    )
    df_ok8.loc[m_ok8, ["status", "score", "error"]] = [
        "oom",
        float("nan"),
        "CUDA out of memory",
    ]
    res_ok8 = summary_mod.summarize_results(
        df_ok8, expected_slots=exp, fixed_candidates=fixed, n_boot=200
    )
    assert res_ok8["verdict"] == "default_fixed"
