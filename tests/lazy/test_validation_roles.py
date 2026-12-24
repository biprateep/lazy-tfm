# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Row-membership tracing harness and pre-split validation-role isolation."""

from __future__ import annotations

import dataclasses
from typing import Any

import fakes
import numpy as np
import pandas as pd
import pytest
from sklearn import model_selection
from sklearn import preprocessing

import lazy
from lazy import encoders
from lazy import metrics
from lazy.encoders import _adaptive
from lazy.encoders import _training
from lazy.encoders import tabularizer

torch = pytest.importorskip("torch")

DIFFERENTIABLE = {"transforms": ("none",), "outlier_threshold": None}


@dataclasses.dataclass
class RoleTrace:
    """Exact row-ID sets recorded across nested CV and adaptive training."""

    pipeline_fit_rows: list[frozenset[int]] = dataclasses.field(
        default_factory=list
    )
    model_fit_rows: list[frozenset[int]] = dataclasses.field(
        default_factory=list
    )
    score_rows: list[frozenset[int]] = dataclasses.field(default_factory=list)
    scaling_rows: list[frozenset[int]] = dataclasses.field(default_factory=list)
    floor_scaling_rows: list[frozenset[int]] = dataclasses.field(
        default_factory=list
    )
    initial_rows: list[frozenset[int]] = dataclasses.field(default_factory=list)
    later_fit_rows: list[frozenset[int]] = dataclasses.field(
        default_factory=list
    )
    floor_later_fit_rows: list[frozenset[int]] = dataclasses.field(
        default_factory=list
    )
    split_parts: list[
        tuple[frozenset[int], frozenset[int], frozenset[int], frozenset[int]]
    ] = dataclasses.field(default_factory=list)


def _make_dataset(
    n_rows: int = 80, seed: int = 0
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Builds a deterministic dataset with unique per-row image IDs."""
    rng = np.random.default_rng(seed)
    curves = rng.normal(size=(n_rows, 4))
    # Channel 0 stores a unique float64 tag per row so spies can map arrays
    # back to exact row IDs without altering the modeling columns.
    curves[:, 0] = np.arange(n_rows, dtype=np.float64) * 0.01 + 0.1
    x1 = rng.normal(size=n_rows)
    x2 = rng.normal(size=n_rows)
    images = [row.reshape(1, 1, 4) for row in curves]
    X = pd.DataFrame(
        {"curve": images, "x1": x1, "x2": x2},
        index=pd.Index(np.arange(n_rows), name="row_id"),
    )
    y = (
        np.sin(curves[:, 1])
        + 0.5 * curves[:, 2] ** 2
        + 0.3 * x1
        - 0.2 * x2
        + 0.05 * rng.normal(size=n_rows)
    )
    groups = np.arange(n_rows) % 6
    return X, y, groups


def _row_id_lookup(X: pd.DataFrame) -> dict[float, int]:
    """Maps each row's unique channel-0 value to its integer row ID."""
    return {
        float(img.ravel()[0]): int(idx)
        for idx, img in zip(X.index, X["curve"], strict=True)
    }


def _install_role_tracer(
    monkeypatch: pytest.MonkeyPatch,
    id_lookup: dict[float, int],
) -> RoleTrace:
    """Instruments Tabularizer, AdaptiveReducer, StandardScaler, and model."""
    trace = RoleTrace()
    state: dict[str, Any] = {
        "in_fit_through": False,
        "in_floor": False,
        "full_row_ids": None,
        "last_joined": None,
    }

    orig_pipeline_fit = lazy.LazyPipeline.fit
    orig_fit_through = tabularizer.Tabularizer._fit_through
    orig_floor = tabularizer.Tabularizer._floor
    orig_fit_moments = tabularizer.Tabularizer._fit_moments
    orig_standardized = tabularizer._standardized
    orig_initial = _adaptive.initial
    orig_split = _adaptive.AdaptiveReducer.split
    orig_scaler_fit = preprocessing.StandardScaler.fit
    orig_model_fit = lazy.LazyModel.fit

    def traced_pipeline_fit(self, X, y=None, **params):
        if hasattr(X, "index"):
            trace.pipeline_fit_rows.append(frozenset(int(i) for i in X.index))
        return orig_pipeline_fit(self, X, y, **params)

    def traced_fit_through(self, X, y, later, model, params_for):
        row_ids = [int(i) for i in X.index]
        state["in_fit_through"] = True
        state["full_row_ids"] = row_ids
        state["last_joined"] = None
        try:
            return orig_fit_through(self, X, y, later, model, params_for)
        finally:
            state["in_fit_through"] = False
            state["full_row_ids"] = None
            state["last_joined"] = None

    def traced_split(self, n_rows, rng, *, stratify=None):
        parts = orig_split(self, n_rows, rng, stratify=stratify)
        row_ids = state["full_row_ids"]
        if state["in_fit_through"] and row_ids is not None:
            support, queries, choosing, deciding = parts
            trace.split_parts.append(
                (
                    frozenset(row_ids[int(pos)] for pos in support),
                    frozenset(row_ids[int(pos)] for pos in queries),
                    frozenset(row_ids[int(pos)] for pos in choosing),
                    frozenset(row_ids[int(pos)] for pos in deciding),
                )
            )
        return parts

    def traced_floor(self, *args, **kwargs):
        state["in_floor"] = True
        try:
            return orig_floor(self, *args, **kwargs)
        finally:
            state["in_floor"] = False

    def traced_fit_moments(self, blocks, others, weights, plan):
        if state["in_fit_through"] and blocks:
            rows = frozenset(id_lookup[float(v)] for v in blocks[0][:, 0])
            target = (
                trace.floor_scaling_rows
                if state["in_floor"]
                else trace.scaling_rows
            )
            target.append(rows)
        return orig_fit_moments(self, blocks, others, weights, plan)

    def traced_standardized(
        blocks, others, mean, scale, table_mean, table_scale
    ):
        joined, absent = orig_standardized(
            blocks, others, mean, scale, table_mean, table_scale
        )
        if state["in_fit_through"]:
            state["last_joined"] = (
                joined.detach().numpy()
                if hasattr(joined, "detach")
                else np.asarray(joined)
            )
        return joined, absent

    def traced_initial(
        architecture, inputs, absent, starts, shares, hidden, rng
    ):
        row_ids = state["full_row_ids"]
        joined = state["last_joined"]
        if (
            state["in_fit_through"]
            and row_ids is not None
            and joined is not None
        ):
            # Source 0 occupies columns starts[0]:starts[1] and shares a single
            # positive scale factor, so its per-column ratio uniquely identifies
            # each row passed to _adaptive.initial.
            s0 = slice(starts[0], starts[1])
            src0 = joined[:, s0]
            # Infer the positive source-0 scale from the row-0 ratio against
            # every candidate row, picking the row with constant ratio across
            # all non-zero columns in source 0.
            matches: list[int] = []
            for row in inputs[:, s0]:
                nonzero = np.abs(src0) > 1e-12
                safe = np.where(nonzero, src0, 1.0)
                ratios = np.where(nonzero, row[None, :] / safe, np.nan)
                valid_counts = nonzero.sum(axis=1)
                spread = np.where(
                    valid_counts >= 2,
                    np.nanmax(ratios, axis=1) - np.nanmin(ratios, axis=1),
                    np.inf,
                )
                best = int(np.argmin(spread))
                assert spread[best] < 1e-12
                matches.append(row_ids[best])
            trace.initial_rows.append(frozenset(matches))
        return orig_initial(
            architecture, inputs, absent, starts, shares, hidden, rng
        )

    def traced_scaler_fit(self, X, y=None, sample_weight=None):
        if state["in_fit_through"] and hasattr(X, "index"):
            rows = frozenset(int(i) for i in X.index)
            target = (
                trace.floor_later_fit_rows
                if state["in_floor"]
                else trace.later_fit_rows
            )
            target.append(rows)
        return orig_scaler_fit(self, X, y, sample_weight=sample_weight)

    def traced_model_fit(self, X, y, **kwargs):
        if hasattr(X, "index"):
            trace.model_fit_rows.append(frozenset(int(i) for i in X.index))
        return orig_model_fit(self, X, y, **kwargs)

    monkeypatch.setattr(lazy.LazyPipeline, "fit", traced_pipeline_fit)
    monkeypatch.setattr(
        tabularizer.Tabularizer, "_fit_through", traced_fit_through
    )
    monkeypatch.setattr(tabularizer.Tabularizer, "_floor", traced_floor)
    monkeypatch.setattr(
        tabularizer.Tabularizer, "_fit_moments", traced_fit_moments
    )
    monkeypatch.setattr(tabularizer, "_standardized", traced_standardized)
    monkeypatch.setattr(_adaptive, "initial", traced_initial)
    monkeypatch.setattr(_adaptive.AdaptiveReducer, "split", traced_split)
    monkeypatch.setattr(preprocessing.StandardScaler, "fit", traced_scaler_fit)
    monkeypatch.setattr(lazy.LazyModel, "fit", traced_model_fit)
    return trace


def _make_pipeline(
    *,
    table: Any = "reduce",
    n_columns: int = 3,
    architecture: str = "separate",
    hidden: int = 8,
    n_steps: int = 2,
    validate_first: int = 2,
    random_state: int = 0,
    with_scaler: bool = True,
    columns: Any = None,
    reducer: Any = None,
) -> lazy.LazyPipeline:
    """Creates a CPU-only fake-TabPFN pipeline starting with Tabularizer."""
    if columns is None:
        columns = {"curve": lazy.image.Pixels(size=1, n_channels=4)}
    if reducer is None:
        reducer = encoders.AdaptiveReducer(
            architecture=architecture,
            hidden=hidden,
            n_steps=n_steps,
            learning_rate=1e-2,
            validate_first=validate_first,
            validate_every=1,
            patience=None,
            random_state=random_state,
        )
    tab = lazy.Tabularizer(
        columns,
        n_columns=n_columns,
        table=table,
        statistics=False,
        reducer=reducer,
    )
    model = lazy.LazyModel(
        "tabpfn", n_estimators=2, device="cpu", progress=False, **DIFFERENTIABLE
    )
    if with_scaler:
        scaler = preprocessing.StandardScaler().set_output(transform="pandas")
        return lazy.make_pipeline(tab, scaler, model)
    return lazy.make_pipeline(tab, model)


@pytest.mark.parametrize("splitter_kind", ["kfold", "groupkfold", "timeseries"])
def test_nested_grid_search_isolates_validation_roles(
    monkeypatch: pytest.MonkeyPatch, splitter_kind: str
) -> None:
    """Nested GridSearchCV never leaks outer test or inner val into fitting."""
    fakes.install("tabpfn", monkeypatch)
    n_rows = 240 if splitter_kind == "timeseries" else 84
    X, y, groups = _make_dataset(n_rows=n_rows, seed=1)
    id_lookup = _row_id_lookup(X)
    trace = _install_role_tracer(monkeypatch, id_lookup)

    if splitter_kind == "kfold":
        outer = model_selection.KFold(n_splits=3, shuffle=True, random_state=0)
        inner = model_selection.KFold(n_splits=2, shuffle=True, random_state=1)
        splits = list(outer.split(X, y))
    elif splitter_kind == "groupkfold":
        outer = model_selection.GroupKFold(n_splits=3)
        inner = model_selection.GroupKFold(n_splits=2)
        splits = list(outer.split(X, y, groups=groups))
    else:
        outer = model_selection.TimeSeriesSplit(n_splits=3)
        inner = model_selection.TimeSeriesSplit(n_splits=2)
        splits = list(outer.split(X, y))

    base_scorer = metrics.density_scorer("auto")

    def recording_scorer(estimator, X_val, y_val):
        trace.score_rows.append(frozenset(int(i) for i in X_val.index))
        return base_scorer(estimator, X_val, y_val)

    for outer_train, outer_test in splits:
        trace.pipeline_fit_rows.clear()
        trace.model_fit_rows.clear()
        trace.score_rows.clear()
        trace.scaling_rows.clear()
        trace.floor_scaling_rows.clear()
        trace.initial_rows.clear()
        trace.later_fit_rows.clear()
        trace.floor_later_fit_rows.clear()
        trace.split_parts.clear()

        outer_train_set = frozenset(int(i) for i in outer_train)
        outer_test_set = frozenset(int(i) for i in outer_test)

        pipe = _make_pipeline(n_steps=1, validate_first=1, hidden=8)
        search = model_selection.GridSearchCV(
            pipe,
            param_grid={"tabularizer__reducer__hidden": [6, 8]},
            cv=inner,
            scoring=recording_scorer,
            refit=True,
        )
        fit_kwargs = (
            {"groups": groups[outer_train]}
            if splitter_kind == "groupkfold"
            else {}
        )
        search.fit(X.iloc[outer_train], y[outer_train], **fit_kwargs)

        # Verify scorer ran against outer_train splits during inner CV.
        inner_splits = list(
            inner.split(
                X.iloc[outer_train],
                y[outer_train],
                groups=groups[outer_train]
                if splitter_kind == "groupkfold"
                else None,
            )
        )
        expected_inner_vals = [
            frozenset(int(outer_train[i]) for i in val_pos)
            for _, val_pos in inner_splits
        ]
        assert len(trace.split_parts) == 2 * len(inner_splits) + 1
        assert len(trace.score_rows) == 2 * len(inner_splits)

        assert len(trace.pipeline_fit_rows) == len(trace.split_parts)
        assert len(trace.model_fit_rows) >= len(trace.split_parts)
        for fitted in [*trace.pipeline_fit_rows, *trace.model_fit_rows]:
            assert (fitted & outer_test_set) == set()
            assert fitted <= outer_train_set

        # Every _fit_through call must exclude choosing and deciding from
        # standardization moments, layer init, and downstream later fits.
        assert (
            len(trace.scaling_rows)
            == len(trace.floor_scaling_rows)
            == len(trace.initial_rows)
            == len(trace.later_fit_rows)
            == len(trace.floor_later_fit_rows)
            == len(trace.split_parts)
        )
        for (
            scaling,
            floor_scaling,
            init_rows,
            later_rows,
            floor_later_rows,
            parts,
        ) in zip(
            trace.scaling_rows,
            trace.floor_scaling_rows,
            trace.initial_rows,
            trace.later_fit_rows,
            trace.floor_later_fit_rows,
            trace.split_parts,
            strict=True,
        ):
            support, queries, choosing, deciding = parts
            fitting = support | queries
            held = choosing | deciding
            assert scaling == fitting
            assert floor_scaling == fitting
            assert init_rows == fitting
            assert later_rows == fitting
            assert floor_later_rows == fitting
            assert (scaling & held) == set()
            assert (floor_scaling & held) == set()
            assert (init_rows & held) == set()
            assert (later_rows & held) == set()
            assert (floor_later_rows & held) == set()
            assert (fitting & outer_test_set) == set()

        # Inner CV fit/val disjointness across every candidate and fold.
        for idx, parts in enumerate(trace.split_parts[:-1]):
            inner_fit = frozenset().union(*parts)
            inner_val = trace.score_rows[idx]
            assert (inner_fit & inner_val) == set()
            assert inner_val == expected_inner_vals[idx % len(inner_splits)]

        # Scoring the refitted estimator touches outer_test only.
        val_score = base_scorer(
            search.best_estimator_, X.iloc[outer_test], y[outer_test]
        )
        assert np.isfinite(val_score)


@pytest.mark.parametrize("table", ["reduce", "corr", "keep"])
def test_adaptive_fit_through_excludes_validation_queries(
    monkeypatch: pytest.MonkeyPatch, table: str
) -> None:
    """Standardization, init, and later fits exclude choosing and deciding."""
    fakes.install("tabpfn", monkeypatch)
    X, y, _ = _make_dataset(n_rows=60, seed=2)
    id_lookup = _row_id_lookup(X)
    trace = _install_role_tracer(monkeypatch, id_lookup)

    pipe = _make_pipeline(table=table, n_steps=1, validate_first=1)
    pipe.fit(X, y)

    assert len(trace.split_parts) == 1
    support, queries, choosing, deciding = trace.split_parts[0]
    fitting = support | queries
    held = choosing | deciding

    assert trace.scaling_rows == [fitting]
    assert trace.floor_scaling_rows == [fitting]
    assert trace.initial_rows == [fitting]
    assert trace.later_fit_rows == [fitting]
    assert trace.floor_later_fit_rows == [fitting]
    assert (trace.scaling_rows[0] & held) == set()
    assert (trace.floor_scaling_rows[0] & held) == set()
    assert (trace.later_fit_rows[0] & held) == set()
    assert (trace.floor_later_fit_rows[0] & held) == set()


def test_custom_module_fit_through_excludes_validation_queries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom torch.nn.Module also fits moments and later steps on fitting."""
    fakes.install("tabpfn", monkeypatch)
    X, y, _ = _make_dataset(n_rows=60, seed=3)
    id_lookup = _row_id_lookup(X)
    trace = _install_role_tracer(monkeypatch, id_lookup)

    # Input width: 4 image channels + 2 table columns + 1 item-presence mask.
    module = torch.nn.Linear(7, 3)
    reducer = encoders.AdaptiveReducer(
        network=module,
        n_steps=1,
        learning_rate=1e-2,
        validate_first=1,
        patience=None,
        random_state=0,
    )
    pipe = _make_pipeline(table="reduce", reducer=reducer)
    pipe.fit(X, y)

    assert len(trace.split_parts) == 1
    support, queries, choosing, deciding = trace.split_parts[0]
    fitting = support | queries
    held = choosing | deciding
    assert trace.scaling_rows == [fitting]
    assert trace.floor_scaling_rows == []
    assert trace.later_fit_rows == [fitting]
    assert trace.floor_later_fit_rows == []
    assert (trace.scaling_rows[0] & held) == set()
    assert (trace.later_fit_rows[0] & held) == set()
    assert deciding == set()


def test_deciding_perturbation_leaves_training_bit_identical(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Perturbing deciding rows leaves step-0 loss, grads, val, best_step."""
    fakes.install("tabpfn", monkeypatch)
    X, y, _ = _make_dataset(n_rows=60, seed=4)
    # Fixed per-source budgets keep default column shares invariant to the
    # full-context default fit while testing both table="reduce" and "corr".
    columns = {
        "curve": lazy.Source(lazy.image.Pixels(size=1, n_channels=4), columns=2)
    }
    cases = [
        ("separate", lazy.Source(columns=1, method="pca"), True),
        ("joint", lazy.Source(columns=1, method="corr"), True),
        ("separate", "keep", False),
    ]

    def run_once(
        frame: pd.DataFrame,
        *,
        architecture: str,
        table: Any,
        seed: int,
        with_scaler: bool,
    ) -> tuple[lazy.LazyPipeline, list[np.ndarray]]:
        grads: list[np.ndarray] = []
        orig_adamw_step = torch.optim.AdamW.step
        orig_adam_step = torch.optim.Adam.step

        def capture_grads(opt: Any) -> None:
            if not grads:
                for group in opt.param_groups:
                    for param in group["params"]:
                        assert param.grad is not None
                        grads.append(param.grad.detach().numpy().copy())

        def wrapped_adamw_step(self, closure=None):
            capture_grads(self)
            return orig_adamw_step(self, closure=closure)

        def wrapped_adam_step(self, closure=None):
            capture_grads(self)
            return orig_adam_step(self, closure=closure)

        monkeypatch.setattr(torch.optim.AdamW, "step", wrapped_adamw_step)
        monkeypatch.setattr(torch.optim.Adam, "step", wrapped_adam_step)
        try:
            pipe = _make_pipeline(
                table=table,
                columns=columns,
                architecture=architecture,
                n_steps=2,
                validate_first=2,
                random_state=seed,
                with_scaler=with_scaler,
            )
            pipe.fit(frame, y)
        finally:
            monkeypatch.setattr(torch.optim.AdamW, "step", orig_adamw_step)
            monkeypatch.setattr(torch.optim.Adam, "step", orig_adam_step)
        return pipe, grads

    for architecture, table, with_scaler in cases:
        seed = 7
        probe = encoders.AdaptiveReducer(random_state=seed)
        _, _, _, deciding = probe.split(len(y), np.random.default_rng(seed))
        assert deciding.size >= 2

        X_perturbed = X.copy()
        X_perturbed.loc[X_perturbed.index[deciding], "x2"] = 1e6
        perturbed_curves = list(X_perturbed["curve"])
        for pos in deciding:
            perturbed_curves[int(pos)] = np.full((1, 1, 4), 1e6)
        X_perturbed["curve"] = perturbed_curves

        clean_pipe, clean_grads = run_once(
            X,
            architecture=architecture,
            table=table,
            seed=seed,
            with_scaler=with_scaler,
        )
        moved_pipe, moved_grads = run_once(
            X_perturbed,
            architecture=architecture,
            table=table,
            seed=seed,
            with_scaler=with_scaler,
        )

        clean_tab = clean_pipe[0]
        moved_tab = moved_pipe[0]

        np.testing.assert_array_equal(
            clean_tab.history_["train_nll"].to_numpy(),
            moved_tab.history_["train_nll"].to_numpy(),
        )
        np.testing.assert_array_equal(
            clean_tab.history_["validation_nll"].to_numpy(),
            moved_tab.history_["validation_nll"].to_numpy(),
        )
        assert clean_tab.best_step_ == moved_tab.best_step_
        assert len(clean_grads) == len(moved_grads) > 0
        for g_clean, g_moved in zip(clean_grads, moved_grads, strict=True):
            assert float(np.max(np.abs(g_clean - g_moved))) == 0.0


def test_kept_network_transform_matches_fit_through_and_default_keeps_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kept network transform matches _fit_through; default keeps full stats."""
    fakes.install("tabpfn", monkeypatch)
    X, y, _ = _make_dataset(n_rows=60, seed=5)

    captured: list[pd.DataFrame] = []
    orig_fit_through = tabularizer.Tabularizer._fit_through

    def capture_fit_through(self, X_in, y_in, later, model, params_for):
        out = orig_fit_through(self, X_in, y_in, later, model, params_for)
        captured.append(out)
        return out

    monkeypatch.setattr(
        tabularizer.Tabularizer, "_fit_through", capture_fit_through
    )

    # Kept network path.
    monkeypatch.setattr(_adaptive, "improves", lambda losses, floor: True)
    net_pipe = _make_pipeline(n_steps=2, validate_first=2, random_state=0)
    net_pipe.fit(X, y)
    net_tab = net_pipe[0]
    assert net_tab.kept_ == "network"
    assert len(captured) == 1
    out_fit = captured[0]
    out_tx = net_tab.transform(X)
    assert list(out_fit.columns) == list(out_tx.columns)
    max_diff = float(np.max(np.abs(out_fit.to_numpy() - out_tx.to_numpy())))
    # Torch and NumPy float64 BLAS matmul differ by at most a few ULPs.
    assert max_diff <= 1e-12

    # Moments stored on kept network match fitting-only subset (not full X).
    probe = encoders.AdaptiveReducer(random_state=0)
    _, _, choosing, deciding = probe.split(len(y), np.random.default_rng(0))
    fitting = np.setdiff1d(
        np.arange(len(y)), np.concatenate([choosing, deciding])
    )
    expected_rem_mean = np.mean(X[["x1", "x2"]].to_numpy()[fitting], axis=0)
    np.testing.assert_allclose(
        net_tab.remainder_mean_, expected_rem_mean, rtol=0.0, atol=0.0
    )

    # Kept default path preserves full-context moments and matches pca output.
    monkeypatch.setattr(_adaptive, "improves", lambda losses, floor: False)
    def_pipe = _make_pipeline(n_steps=2, validate_first=2, random_state=0)
    def_pipe.fit(X, y)
    def_tab = def_pipe[0]
    assert def_tab.kept_ == "default"
    pca_tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=4)},
        n_columns=3,
        table="reduce",
        statistics=False,
        reducer="pca",
    ).fit(X, y)
    np.testing.assert_array_equal(def_tab.mean_, pca_tab.mean_)
    np.testing.assert_array_equal(def_tab.scale_, pca_tab.scale_)
    np.testing.assert_array_equal(
        def_tab.remainder_mean_, pca_tab.remainder_mean_
    )
    np.testing.assert_array_equal(
        def_tab.remainder_scale_, pca_tab.remainder_scale_
    )
    np.testing.assert_array_equal(def_tab.weights_, pca_tab.weights_)
    pd.testing.assert_frame_equal(def_tab.transform(X), pca_tab.transform(X))


def test_supervised_regression_bin_edges_ignore_held_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Supervised computes quantile bin edges on fit_rows only."""
    rng_data = np.random.default_rng(9)
    n_items = 25
    items = [
        rng_data.normal(size=(4,)).astype(np.float64) for _ in range(n_items)
    ]
    y = np.linspace(-2.0, 2.0, n_items)

    seed = 11
    order = np.random.default_rng(seed).permutation(n_items)
    n_held = int(round(0.2 * n_items))
    held_rows = order[:n_held]
    fit_rows = order[n_held:]

    y_perturbed = y.copy()
    y_perturbed[held_rows] = 1e6

    orig_quantile = np.quantile
    orig_groups_init = _training._Groups.__init__

    def run_trainer(
        targets: np.ndarray, validation_fraction: float
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        quantile_inputs: list[np.ndarray] = []
        recorded_labels: list[np.ndarray] = []

        def spy_quantile(a, q, *args, **kwargs):
            arr = np.asarray(a, dtype=np.float64)
            quantile_inputs.append(arr.copy())
            return orig_quantile(a, q, *args, **kwargs)

        def spy_groups_init(self, items_in, labels, rows, weight):
            recorded_labels.append(labels[rows].copy())
            return orig_groups_init(self, items_in, labels, rows, weight)

        class _TinyNet(torch.nn.Module):  # type: ignore[name-defined]
            width = 3

            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(4, 3)

            def forward(self, batch: Any) -> Any:
                return self.linear(batch)

        monkeypatch.setattr(np, "quantile", spy_quantile)
        monkeypatch.setattr(_training._Groups, "__init__", spy_groups_init)
        try:
            trainer = _training.Supervised(
                n_bins=5,
                epochs=1,
                batch_size=8,
                validation_fraction=validation_fraction,
                patience=1,
            )
            net = _TinyNet()
            with torch.no_grad():
                net.linear.weight.fill_(0.1)
                net.linear.bias.zero_()
            trainer(net, items, targets, seed)
        finally:
            monkeypatch.setattr(np, "quantile", orig_quantile)
            monkeypatch.setattr(_training._Groups, "__init__", orig_groups_init)
        return quantile_inputs, recorded_labels

    q_clean, labels_clean = run_trainer(y, 0.2)
    q_moved, labels_moved = run_trainer(y_perturbed, 0.2)

    assert len(q_clean) == len(q_moved) == 1
    np.testing.assert_array_equal(q_clean[0], y[fit_rows])
    np.testing.assert_array_equal(q_moved[0], y_perturbed[fit_rows])
    np.testing.assert_array_equal(q_clean[0], q_moved[0])
    # Index 0 is held_rows, index 1 is fit_rows.
    np.testing.assert_array_equal(labels_clean[1], labels_moved[1])

    # With validation_fraction=0.0, fit_rows spans all items.
    q_all, _ = run_trainer(y, 0.0)
    assert len(q_all) == 1
    np.testing.assert_array_equal(np.sort(q_all[0]), np.sort(y))
