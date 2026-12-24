# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Row-membership tracing harness and pre-split validation-role isolation."""

from __future__ import annotations

import dataclasses
import pickle
from typing import Any

import fakes
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn import base as sklearn_base
from sklearn import linear_model
from sklearn import model_selection
from sklearn import pipeline as sklearn_pipeline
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
        "in_resolve_split": False,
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
    orig_resolve_split = _adaptive.AdaptiveReducer.resolve_split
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
        if (
            state["in_fit_through"]
            and not state["in_resolve_split"]
            and row_ids is not None
        ):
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

    def traced_resolve_split(
        self,
        X,
        y,
        rng,
        *,
        groups=None,
        stratify=None,
        validation=None,
    ):
        state["in_resolve_split"] = True
        try:
            result = orig_resolve_split(
                self,
                X,
                y,
                rng,
                groups=groups,
                stratify=stratify,
                validation=validation,
            )
        finally:
            state["in_resolve_split"] = False
        row_ids = state["full_row_ids"]
        if state["in_fit_through"] and row_ids is not None:
            support, queries, choosing, deciding = result[0]
            trace.split_parts.append(
                (
                    frozenset(row_ids[int(pos)] for pos in support),
                    frozenset(row_ids[int(pos)] for pos in queries),
                    frozenset(row_ids[int(pos)] for pos in choosing),
                    frozenset(row_ids[int(pos)] for pos in deciding),
                )
            )
        return result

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
    monkeypatch.setattr(
        _adaptive.AdaptiveReducer, "resolve_split", traced_resolve_split
    )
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
    validation: Any = None,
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
        validation=validation,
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


@pytest.mark.parametrize("route_mode", ["prefix", "metadata_routing"])
def test_grouped_nested_cv_adaptive_reducer_has_zero_group_overlap(
    monkeypatch: pytest.MonkeyPatch, route_mode: str
) -> None:
    fakes.install("tabpfn", monkeypatch)
    X, y, _ = _make_dataset(n_rows=120, seed=12)
    groups = np.arange(len(y)) % 12
    trace = _install_role_tracer(monkeypatch, _row_id_lookup(X))

    outer = model_selection.GroupKFold(n_splits=3)
    inner = model_selection.GroupKFold(n_splits=2)
    internal = model_selection.GroupKFold(n_splits=2)
    base_scorer = metrics.density_scorer("auto")

    for outer_train, outer_test in outer.split(X, y, groups=groups):
        trace.split_parts.clear()
        outer_test_set = frozenset(int(i) for i in outer_test)
        pipe = _make_pipeline(
            n_steps=1, validate_first=1, hidden=8, validation=internal
        )
        if route_mode == "metadata_routing":
            with sklearn.config_context(enable_metadata_routing=True):
                search = model_selection.GridSearchCV(
                    pipe,
                    param_grid={"tabularizer__reducer__hidden": [6, 8]},
                    cv=inner,
                    scoring=base_scorer,
                    refit=True,
                )
                search.fit(
                    X.iloc[outer_train],
                    y[outer_train],
                    groups=groups[outer_train],
                )
        else:
            search = model_selection.GridSearchCV(
                pipe,
                param_grid={"tabularizer__reducer__hidden": [6, 8]},
                cv=inner,
                scoring=base_scorer,
                refit=True,
            )
            search.fit(
                X.iloc[outer_train],
                y[outer_train],
                groups=groups[outer_train],
                tabularizer__groups=groups[outer_train],
            )
        assert len(trace.split_parts) == 2 * inner.n_splits + 1
        for parts in trace.split_parts:
            part_groups = [
                frozenset(int(groups[i]) for i in part) for part in parts
            ]
            for i in range(4):
                assert parts[i]
                assert (parts[i] & outer_test_set) == set()
                for j in range(i + 1, 4):
                    assert (part_groups[i] & part_groups[j]) == set()
        prov = search.best_estimator_[0].split_provenance_
        assert prov is not None
        assert prov.grouped is True
        assert prov.splitter_name == "GroupKFold"


def test_temporal_nested_cv_adaptive_reducer_is_strictly_chronological(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes.install("tabpfn", monkeypatch)
    X, y, _ = _make_dataset(n_rows=240, seed=13)
    trace = _install_role_tracer(monkeypatch, _row_id_lookup(X))

    outer = model_selection.TimeSeriesSplit(n_splits=3)
    inner = model_selection.TimeSeriesSplit(n_splits=2)
    internal = model_selection.TimeSeriesSplit(n_splits=3)
    base_scorer = metrics.density_scorer("auto")

    for outer_train, outer_test in outer.split(X, y):
        trace.split_parts.clear()
        trace.scaling_rows.clear()
        trace.later_fit_rows.clear()
        outer_test_set = frozenset(int(i) for i in outer_test)
        pipe = _make_pipeline(
            n_steps=1, validate_first=1, hidden=8, validation=internal
        )
        search = model_selection.GridSearchCV(
            pipe,
            param_grid={"tabularizer__reducer__hidden": [6, 8]},
            cv=inner,
            scoring=base_scorer,
            refit=True,
        )
        search.fit(X.iloc[outer_train], y[outer_train])
        assert len(trace.split_parts) == 2 * inner.n_splits + 1
        for parts, scaling, later_rows in zip(
            trace.split_parts,
            trace.scaling_rows,
            trace.later_fit_rows,
            strict=True,
        ):
            support, queries, choosing, deciding = parts
            assert max(support) < min(queries)
            assert max(queries) < min(choosing)
            assert max(choosing) < min(deciding)
            fitting = support | queries
            assert scaling == fitting
            assert later_rows == fitting
            assert (fitting & outer_test_set) == set()
        prov = search.best_estimator_[0].split_provenance_
        assert prov is not None
        assert prov.chronological is True
        assert prov.splitter_name == "TimeSeriesSplit"


def test_pls_respects_grouped_and_temporal_splits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X, y, groups = _make_dataset(n_rows=60, seed=14)
    seen: list[tuple[np.ndarray, np.ndarray]] = []
    orig_of = tabularizer._Fold.of

    def spy_of(centred, target, train, held, eps, *, observed=None):
        seen.append((np.asarray(train).copy(), np.asarray(held).copy()))
        return orig_of(centred, target, train, held, eps, observed=observed)

    monkeypatch.setattr(tabularizer._Fold, "of", spy_of)

    def make_tab(validation):
        return lazy.Tabularizer(
            {"curve": lazy.image.Pixels(size=1, n_channels=4)},
            n_columns=2,
            table="reduce",
            reducer="pls",
            statistics=False,
            validation=validation,
        )

    # Explicit GroupKFold(3).
    seen.clear()
    tab_gkf = make_tab(model_selection.GroupKFold(n_splits=3))
    tab_gkf.fit(X, y, groups=groups)
    assert len(seen) >= 3
    for train, held in seen:
        assert not (set(groups[train]) & set(groups[held]))
    assert tab_gkf.split_provenance_ is not None
    assert tab_gkf.split_provenance_.grouped is True
    assert tab_gkf.split_provenance_.n_splits == 3

    # Default validation=None with groups still enforces zero group overlap.
    seen.clear()
    tab_grp = make_tab(None)
    tab_grp.fit(X, y, groups=groups)
    assert len(seen) >= 5
    for train, held in seen:
        assert not (set(groups[train]) & set(groups[held]))
    assert tab_grp.split_provenance_ is not None
    assert tab_grp.split_provenance_.grouped is True

    # TimeSeriesSplit(3) enforces strict chronology on every fold.
    seen.clear()
    tab_ts = make_tab(model_selection.TimeSeriesSplit(n_splits=3))
    tab_ts.fit(X, y)
    assert len(seen) >= 3
    for train, held in seen:
        assert int(train.max()) < int(held.min())
    assert tab_ts.split_provenance_ is not None
    assert tab_ts.split_provenance_.chronological is True
    assert tab_ts.split_provenance_.n_splits == 3


def test_pls_fold_y_scaling_ignores_held_out_targets() -> None:
    rng = np.random.default_rng(15)
    rows = rng.normal(size=(30, 5))
    centred = rows - rows.mean(axis=0)
    y = rows[:, 0] * 2.0 - rows[:, 1] + 0.1 * rng.normal(size=30)
    eps = float(np.finfo(np.float64).eps)
    train = np.arange(0, 20, dtype=np.intp)
    held = np.arange(20, 30, dtype=np.intp)
    y_pert = y.copy()
    y_pert[held] += 1e6

    fold_clean = tabularizer._Fold.of(centred, y, train, held, eps)
    fold_pert = tabularizer._Fold.of(centred, y_pert, train, held, eps)
    assert fold_clean.y_scale == fold_pert.y_scale
    np.testing.assert_array_equal(fold_clean.guess, fold_pert.guess)

    steps_clean = list(fold_clean.steps)
    steps_pert = list(fold_pert.steps)
    assert len(steps_clean) == len(steps_pert) > 0
    for (w_a, l_a, c_a), (w_b, l_b, c_b) in zip(
        steps_clean, steps_pert, strict=True
    ):
        assert float(np.max(np.abs(w_a - w_b))) == 0.0
        assert float(np.max(np.abs(l_a - l_b))) == 0.0
        assert c_a == c_b

    # Stepping both folds keeps guess bit-identical.
    fold_a = tabularizer._Fold.of(centred, y, train, held, eps)
    fold_b = tabularizer._Fold.of(centred, y_pert, train, held, eps)
    while fold_a.step():
        assert fold_b.step()
        np.testing.assert_array_equal(fold_a.guess, fold_b.guess)


def test_validation_backward_compat_errors_clone_and_pickle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes.install("tabpfn", monkeypatch)
    X, y, _ = _make_dataset(n_rows=40, seed=16)

    # Default AdaptiveReducer.resolve_split matches split() bit-for-bit.
    red = encoders.AdaptiveReducer(random_state=3)
    parts_legacy = red.split(len(y), np.random.default_rng(3))
    parts_new, pool, prov = red.resolve_split(X, y, np.random.default_rng(3))
    for old_p, new_p in zip(parts_legacy, parts_new, strict=True):
        np.testing.assert_array_equal(old_p, new_p)
    np.testing.assert_array_equal(
        pool, np.setdiff1d(np.arange(len(y)), np.concatenate(parts_legacy[1:]))
    )
    assert prov.grouped is False and prov.kind == "holdout"

    # Separate (X_val, y_val) is refused by adaptive reducers and pls.
    sep = (X.iloc[:5], y[:5])
    with pytest.raises(ValueError, match="does not support separate"):
        _make_pipeline(validation=sep, n_steps=1).fit(X, y)
    tab_sep = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=4)},
        n_columns=2,
        table="reduce",
        reducer="pls",
        statistics=False,
        validation=sep,
    )
    with pytest.raises(ValueError, match="does not support separate"):
        tab_sep.fit(X, y)

    # Single-fold holdout is refused by pls.
    one_fold = [(np.arange(30), np.arange(30, 40))]
    tab_one = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=4)},
        n_columns=2,
        table="reduce",
        reducer="pls",
        statistics=False,
        validation=one_fold,
    )
    with pytest.raises(ValueError, match="at least 2 internal folds"):
        tab_one.fit(X, y)

    # validation lives on Tabularizer alone.
    assert "validation" not in encoders.AdaptiveReducer().get_params()

    tab_v = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=4)},
        n_columns=2,
        table="reduce",
        reducer="pls",
        statistics=False,
        validation=3,
    )
    assert sklearn_base.clone(tab_v).get_params()["validation"] == 3
    tab_v.set_params(validation=4).fit(X, y)
    assert tab_v.split_provenance_ is not None
    assert tab_v.split_provenance_.n_splits == 4

    # Pickle round-trip preserves validation and split_provenance_.
    restored = pickle.loads(pickle.dumps(tab_v))
    assert restored.validation == 4
    assert restored.split_provenance_ is not None
    rp, tp = restored.split_provenance_, tab_v.split_provenance_
    assert (
        rp.kind,
        rp.n_rows,
        rp.n_splits,
        rp.splitter_name,
        rp.grouped,
        rp.chronological,
        rp.random_state,
    ) == (
        tp.kind,
        tp.n_rows,
        tp.n_splits,
        tp.splitter_name,
        tp.grouped,
        tp.chronological,
        tp.random_state,
    )
    np.testing.assert_array_equal(rp.covered_rows, tp.covered_rows)
    np.testing.assert_array_equal(rp.uncovered_rows, tp.uncovered_rows)

    # Legacy __setstate__ lacking validation restores validation=None.
    tab_state = dict(tab_v.__getstate__())
    tab_state.pop("validation", None)
    old_tab = tabularizer.Tabularizer.__new__(tabularizer.Tabularizer)
    old_tab.__setstate__(tab_state)
    assert old_tab.validation is None


def test_default_groups_metadata_routing_and_pls_full_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X, y, groups = _make_dataset(n_rows=60, seed=17)
    # Plain sklearn grouped and ungrouped searches work with no set_fit_request.
    with sklearn.config_context(enable_metadata_routing=True):
        plain = sklearn_pipeline.make_pipeline(
            lazy.Tabularizer(
                {"curve": lazy.image.Pixels(size=1, n_channels=4)},
                n_columns=2,
                statistics=False,
            ),
            linear_model.Ridge(),
        )
        model_selection.GridSearchCV(
            plain,
            {"ridge__alpha": [1.0]},
            cv=model_selection.GroupKFold(n_splits=3),
        ).fit(X, y, groups=groups)
        model_selection.GridSearchCV(plain, {"ridge__alpha": [1.0]}, cv=3).fit(
            X, y
        )

        # Grouped PLS search propagates groups automatically with zero overlap.
        seen_pls: list[tuple[np.ndarray, np.ndarray]] = []
        orig_of = tabularizer._Fold.of

        def spy_of(centred, target, train, held, eps, *, observed=None):
            seen_pls.append((np.asarray(train).copy(), np.asarray(held).copy()))
            return orig_of(centred, target, train, held, eps, observed=observed)

        monkeypatch.setattr(tabularizer._Fold, "of", spy_of)
        pls_pipe = sklearn_pipeline.make_pipeline(
            lazy.Tabularizer(
                {"curve": lazy.image.Pixels(size=1, n_channels=4)},
                n_columns=2,
                table="reduce",
                reducer="pls",
                statistics=False,
            ),
            linear_model.Ridge(),
        )
        search = model_selection.GridSearchCV(
            pls_pipe,
            {"ridge__alpha": [1.0]},
            cv=model_selection.GroupKFold(n_splits=3),
            refit=True,
        )
        search.fit(X, y, groups=groups)
        assert seen_pls
        assert search.best_estimator_[0].split_provenance_.grouped is True

    # Missing-row source resolves pls folds once on the full table.
    X_miss = X.copy()
    X_miss.iloc[[0, 1], X_miss.columns.get_loc("curve")] = None
    calls = 0
    orig_resolve = tabularizer._validation.resolve_splits

    def spy_resolve(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_resolve(*args, **kwargs)

    seen_pls.clear()
    monkeypatch.setattr(tabularizer._validation, "resolve_splits", spy_resolve)
    tab_miss = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=4)},
        n_columns=2,
        table="reduce",
        reducer="pls",
        statistics=False,
        validation=model_selection.GroupKFold(n_splits=3),
    ).fit(X_miss, y, groups=groups)
    assert calls == 1
    assert tab_miss.split_provenance_ is not None
    assert tab_miss.split_provenance_.grouped is True
    present = np.flatnonzero(X_miss["curve"].notna().to_numpy())
    assert len(present) == 58
    seen_miss = seen_full = 0
    for train, held in seen_pls:
        total = len(train) + len(held)
        if total == len(present):
            seen_miss += 1
            row_map = present
        else:
            assert total == len(X_miss)
            seen_full += 1
            row_map = np.arange(len(X_miss))
        assert not (set(groups[row_map[train]]) & set(groups[row_map[held]]))
    assert seen_miss == 3 and seen_full == 3


def test_skewed_group_stays_in_support_not_deciding() -> None:
    X, y, _ = _make_dataset(n_rows=60, seed=18)
    groups = np.array([0] * 45 + list(range(1, 16)))
    reducer = encoders.AdaptiveReducer(random_state=0)
    for seed in range(5):
        (support, queries, choosing, deciding), _, prov = reducer.resolve_split(
            X, y, np.random.default_rng(seed), groups=groups
        )
        assert prov.grouped is True
        assert 0 in set(groups[support].tolist())
        assert 0 not in set(groups[choosing].tolist())
        assert 0 not in set(groups[deciding].tolist())
        assert len(deciding) >= 2
        part_groups = [
            set(groups[p].tolist())
            for p in (support, queries, choosing, deciding)
        ]
        for i in range(4):
            for j in range(i + 1, 4):
                assert not (part_groups[i] & part_groups[j])


@pytest.mark.parametrize("with_classes", [False, True])
def test_grouped_resolve_split_succeeds_across_400_feasible_draws(
    with_classes: bool,
) -> None:
    rng = np.random.default_rng(2026 + int(with_classes))
    reducer = encoders.AdaptiveReducer(random_state=0)
    fixed_sizes = [20, 15, 1, 1, 1]
    for draw in range(400):
        if draw < 20:
            sizes = fixed_sizes
        else:
            n_g = int(rng.integers(5, 13))
            raw = rng.dirichlet(np.full(n_g, 0.5)) * float(rng.integers(24, 90))
            sizes = [max(1, int(round(s))) for s in raw]
            while sum(sizes) < 6:
                sizes[0] += 1
        groups = np.repeat(np.arange(len(sizes)), sizes)
        n_rows = len(groups)
        X = np.zeros((n_rows, 2), dtype=np.float64)
        y = np.arange(n_rows, dtype=np.float64)
        codes = np.arange(n_rows, dtype=np.intp) % 2 if with_classes else None
        (support, queries, choosing, deciding), _, prov = reducer.resolve_split(
            X, y, np.random.default_rng(draw), groups=groups, stratify=codes
        )
        assert prov.grouped is True
        assert len(support) >= 1 and len(queries) >= 1
        assert len(choosing) >= 1 and len(deciding) >= 2
        if codes is not None:
            assert {0, 1} <= set(codes[support].tolist())
        part_groups = [
            set(groups[p].tolist())
            for p in (support, queries, choosing, deciding)
        ]
        for i in range(4):
            for j in range(i + 1, 4):
                assert not (part_groups[i] & part_groups[j])


def test_group_shortage_errors_name_counts_and_opt_out() -> None:
    X, y, _ = _make_dataset(n_rows=40, seed=19)
    two_groups = np.repeat([0, 1], 20)
    with sklearn.config_context(enable_metadata_routing=True):
        tab = lazy.Tabularizer(
            {"curve": lazy.image.Pixels(size=1, n_channels=4)},
            n_columns=2,
            table="reduce",
            reducer="pls",
            statistics=False,
        )
        pipe = sklearn_pipeline.make_pipeline(tab, linear_model.Ridge())
        with pytest.raises(ValueError) as exc_info:
            model_selection.GridSearchCV(
                pipe,
                {"ridge__alpha": [1.0]},
                cv=model_selection.GroupKFold(n_splits=2),
                error_score="raise",
            ).fit(X, y, groups=two_groups)
        msg = str(exc_info.value)
        assert "at least 2 distinct groups" in msg
        assert "got 1" in msg
        assert "set_fit_request(groups=False)" in msg

        tab_off = lazy.Tabularizer(
            {"curve": lazy.image.Pixels(size=1, n_channels=4)},
            n_columns=2,
            table="reduce",
            reducer="pls",
            statistics=False,
        ).set_fit_request(groups=False)
        pipe_off = sklearn_pipeline.make_pipeline(tab_off, linear_model.Ridge())
        model_selection.GridSearchCV(
            pipe_off,
            {"ridge__alpha": [1.0]},
            cv=model_selection.GroupKFold(n_splits=2),
            error_score="raise",
        ).fit(X, y, groups=two_groups)

    three_groups = np.arange(len(y)) % 3
    reducer = encoders.AdaptiveReducer(random_state=0)
    with pytest.raises(ValueError) as red_exc:
        reducer.resolve_split(
            X, y, np.random.default_rng(0), groups=three_groups
        )
    red_msg = str(red_exc.value)
    assert "got 3 distinct group(s)" in red_msg
    assert "at least 4" in red_msg
    assert "set_fit_request(groups=False)" in red_msg


class _CountingPreStep(
    sklearn_base.TransformerMixin, sklearn_base.BaseEstimator
):
    """Returns a fresh DataFrame copy and counts fit_transform/transform."""

    def __init__(self) -> None:
        self.fit_transform_calls = 0
        self.transform_calls = 0

    def fit(self, X: pd.DataFrame, y: Any = None) -> _CountingPreStep:
        del y
        self.fitted_ = True
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        self.fit_transform_calls += 1
        self.fitted_ = True
        out = X.copy()
        out["x1"] = out["x1"] * 2.0
        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self.transform_calls += 1
        out = X.copy()
        out["x1"] = out["x1"] * 2.0
        return out


@pytest.mark.parametrize("routing", [False, True])
@pytest.mark.parametrize("validation_kind", ["gkf", "int", "iterator"])
def test_prestep_preserves_groups_and_validation_without_retransform(
    monkeypatch: pytest.MonkeyPatch, routing: bool, validation_kind: str
) -> None:
    """Pre-step output is reused verbatim by _fit_through for groups and val."""
    fakes.install("tabpfn", monkeypatch)
    X, y, _ = _make_dataset(n_rows=80, seed=20)
    groups = np.arange(len(y)) % 8
    trace = _install_role_tracer(monkeypatch, _row_id_lookup(X))

    if validation_kind == "gkf":
        val_spec: Any = model_selection.GroupKFold(n_splits=2)
    elif validation_kind == "int":
        val_spec = 2
    else:
        val_spec = iter(
            list(model_selection.GroupKFold(n_splits=2).split(X, y, groups))
        )

    pre = _CountingPreStep()
    inner_pipe = _make_pipeline(
        n_steps=1, validate_first=1, hidden=8, validation=val_spec
    )
    pipe = lazy.make_pipeline(pre, *(step for _, step in inner_pipe.steps))
    if routing:
        with sklearn.config_context(enable_metadata_routing=True):
            pipe.fit(X, y, groups=groups)
    else:
        pipe.fit(X, y, tabularizer__groups=groups)

    assert pipe[0].fit_transform_calls == 1
    assert pipe[0].transform_calls == 0
    assert len(trace.split_parts) == 1
    part_groups = [
        frozenset(int(groups[i]) for i in part) for part in trace.split_parts[0]
    ]
    for i in range(4):
        assert part_groups[i]
        for j in range(i + 1, 4):
            assert (part_groups[i] & part_groups[j]) == set()
    prov = pipe[1].split_provenance_
    assert prov is not None
    assert prov.grouped is True

    # Without a pre-step, training directly on the pre-step output matches
    # history and transformed columns bit-for-bit (when validation is reusable).
    if validation_kind != "iterator":
        X_pre = _CountingPreStep().fit_transform(X, y)
        direct = _make_pipeline(
            n_steps=1, validate_first=1, hidden=8, validation=val_spec
        )
        if routing:
            with sklearn.config_context(enable_metadata_routing=True):
                direct.fit(X_pre, y, groups=groups)
        else:
            direct.fit(X_pre, y, tabularizer__groups=groups)
        pd.testing.assert_frame_equal(pipe[1].history_, direct[0].history_)
        pd.testing.assert_frame_equal(
            pipe[1].transform(X_pre), direct[0].transform(X_pre)
        )


def test_prestep_inside_grouped_grid_search_preserves_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GridSearchCV with a pre-step keeps groups and never re-transforms."""
    fakes.install("tabpfn", monkeypatch)
    X, y, _ = _make_dataset(n_rows=120, seed=21)
    groups = np.arange(len(y)) % 12
    trace = _install_role_tracer(monkeypatch, _row_id_lookup(X))

    pre = _CountingPreStep()
    inner_pipe = _make_pipeline(
        n_steps=1,
        validate_first=1,
        hidden=8,
        validation=model_selection.GroupKFold(n_splits=2),
    )
    pipe = lazy.make_pipeline(pre, *(step for _, step in inner_pipe.steps))
    inner = model_selection.GroupKFold(n_splits=2)
    with sklearn.config_context(enable_metadata_routing=True):
        search = model_selection.GridSearchCV(
            pipe,
            param_grid={"tabularizer__reducer__hidden": [6, 8]},
            cv=inner,
            scoring=metrics.density_scorer("auto"),
            refit=True,
        )
        search.fit(X, y, groups=groups)

    assert search.best_estimator_[0].fit_transform_calls == 1
    assert search.best_estimator_[0].transform_calls == 0
    assert len(trace.split_parts) == 2 * inner.n_splits + 1
    for parts in trace.split_parts:
        part_groups = [
            frozenset(int(groups[i]) for i in part) for part in parts
        ]
        for i in range(4):
            assert part_groups[i]
            for j in range(i + 1, 4):
                assert (part_groups[i] & part_groups[j]) == set()
    prov = search.best_estimator_[1].split_provenance_
    assert prov is not None
    assert prov.grouped is True
    assert prov.splitter_name == "GroupKFold"


def test_resolve_split_clears_chronological_when_groups_interleave() -> None:
    """Chronological provenance reflects realized ordering across all parts."""
    n_rows = 40
    X = np.zeros((n_rows, 2), dtype=np.float64)
    y = np.arange(n_rows, dtype=np.float64)
    ts = model_selection.TimeSeriesSplit(n_splits=2)
    reducer = encoders.AdaptiveReducer(random_state=0)

    # Interleaved groups aligned with TimeSeriesSplit(n_splits=2) cuts
    # (fold 0: 0..13 | 14..26, fold 1: 0..26 | 27..39).
    interleaved = np.array(
        [
            i % 4 if i < 14 else 4 + (i % 4) if i < 27 else 8 + (i % 4)
            for i in range(n_rows)
        ]
    )
    (s_i, q_i, c_i, d_i), _, prov_i = reducer.resolve_split(
        X, y, np.random.default_rng(0), groups=interleaved, validation=ts
    )
    assert prov_i.grouped is True
    assert prov_i.chronological is False
    assert int(s_i.max()) >= int(q_i.min()) or int(c_i.max()) >= int(d_i.min())

    # Contiguous chronological groups aligned with TimeSeriesSplit(n_splits=2).
    contiguous = np.array(
        [0] * 7 + [1] * 7 + [2] * 7 + [3] * 6 + [4] * 6 + [5] * 7
    )
    (s_c, q_c, c_c, d_c), _, prov_c = reducer.resolve_split(
        X, y, np.random.default_rng(0), groups=contiguous, validation=ts
    )
    assert prov_c.grouped is True
    assert int(s_c.max()) < int(q_c.min())
    assert int(q_c.max()) < int(c_c.min())
    assert int(c_c.max()) < int(d_c.min())
    assert prov_c.chronological is True

    # Custom module (empty deciding) handles both interleaved and ordered cases.
    mod_reducer = encoders.AdaptiveReducer(
        network=torch.nn.Linear(2, 2), random_state=0
    )
    _, _, prov_mi = mod_reducer.resolve_split(
        X, y, np.random.default_rng(0), groups=interleaved, validation=ts
    )
    assert prov_mi.chronological is False
    (s_mc, q_mc, c_mc, d_mc), _, prov_mc = mod_reducer.resolve_split(
        X, y, np.random.default_rng(0), groups=contiguous, validation=ts
    )
    assert d_mc.size == 0
    assert int(s_mc.max()) < int(q_mc.min())
    assert int(q_mc.max()) < int(c_mc.min())
    assert prov_mc.chronological is True


@pytest.mark.parametrize("with_pre_step", [False, True])
@pytest.mark.parametrize("routing", [False, True])
def test_pipeline_memory_cache_hit_preserves_groups(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    with_pre_step: bool,
    routing: bool,
) -> None:
    """A joblib cache hit drops _context yet keeps groups via params_for."""
    fakes.install("tabpfn", monkeypatch)
    X, y, _ = _make_dataset(n_rows=60, seed=31)
    groups = np.arange(len(y)) % 10
    trace = _install_role_tracer(monkeypatch, _row_id_lookup(X))

    inner_pipe = _make_pipeline(n_steps=1, validate_first=1, hidden=8)
    steps = (
        [("pre", _CountingPreStep()), *inner_pipe.steps]
        if with_pre_step
        else list(inner_pipe.steps)
    )
    pipe = lazy.LazyPipeline(steps, memory=str(tmp_path))
    tab_name = "tabularizer"
    fit_kwargs = (
        {"groups": groups} if routing else {f"{tab_name}__groups": groups}
    )

    provenances = []
    # Run 3 fits: with a pre-step, joblib hits the pre-step cache on run 2
    # (re-fitting the Tabularizer on the unpickled frame) and hits the
    # Tabularizer cache without _context on run 3.
    for _ in range(3):
        with sklearn.config_context(enable_metadata_routing=routing):
            pipe.fit(X, y, **fit_kwargs)
        prov = pipe[tab_name].split_provenance_
        assert prov is not None
        assert prov.grouped is True
        provenances.append(prov)

    assert len(trace.split_parts) == 3
    for parts in trace.split_parts:
        part_groups = [
            frozenset(int(groups[i]) for i in part) for part in parts
        ]
        for i in range(4):
            assert part_groups[i]
            for j in range(i + 1, 4):
                assert (part_groups[i] & part_groups[j]) == set()
    assert trace.split_parts[1] == trace.split_parts[0]
    assert trace.split_parts[2] == trace.split_parts[0]
    for prov in provenances[1:]:
        assert prov.kind == provenances[0].kind
        assert prov.n_rows == provenances[0].n_rows
        assert prov.n_splits == provenances[0].n_splits
        assert prov.splitter_name == provenances[0].splitter_name
        assert prov.grouped == provenances[0].grouped
        assert prov.chronological == provenances[0].chronological
        assert prov.random_state == provenances[0].random_state


@pytest.mark.parametrize("cv_kind", ["kfold", "timeseries"])
def test_ensemble_adaptive_pipeline_role_isolation(
    monkeypatch: pytest.MonkeyPatch, cv_kind: str
) -> None:
    fakes.install("tabpfn", monkeypatch)
    X, y, _ = _make_dataset(n_rows=100, seed=23)
    outer_train = np.arange(80)
    outer_test = np.arange(80, 100)
    outer_test_set = frozenset(int(i) for i in outer_test)
    trace = _install_role_tracer(monkeypatch, _row_id_lookup(X))

    cv: Any = (
        model_selection.KFold(n_splits=2, shuffle=False)
        if cv_kind == "kfold"
        else model_selection.TimeSeriesSplit(n_splits=2)
    )
    expected_folds = [
        frozenset(int(i) for i in tr)
        for tr, _ in cv.split(X.iloc[outer_train], y[outer_train])
    ]
    full_train_set = frozenset(int(i) for i in outer_train)

    pipe_a = _make_pipeline(
        n_steps=1,
        validate_first=1,
        hidden=6,
        random_state=0,
        validation=model_selection.KFold(n_splits=2, shuffle=False),
    )
    pipe_b = _make_pipeline(
        n_steps=1,
        validate_first=1,
        hidden=8,
        random_state=1,
        validation=model_selection.KFold(n_splits=2, shuffle=False),
    )
    ens = lazy.LazyEnsembleModel(
        [pipe_a, pipe_b],
        pooling="linear",
        weights="auto",
        validation=cv,
    )
    ens.fit(X.iloc[outer_train], y[outer_train])

    # 2 full fits + 2 members * 2 folds = 6 adaptive fits.
    assert len(trace.split_parts) == 6
    seen_full = 0
    seen_folds = 0
    for parts in trace.split_parts:
        union = frozenset().union(*parts)
        assert (union & outer_test_set) == set()
        for i in range(4):
            assert parts[i]
            for j in range(i + 1, 4):
                assert (parts[i] & parts[j]) == set()
        if union == full_train_set:
            seen_full += 1
        else:
            assert union in expected_folds
            seen_folds += 1
    assert seen_full == 2
    assert seen_folds == 4
    meta = ens.provenance_["weight_learning"]["split"]
    if cv_kind == "timeseries":
        assert meta["chronological"] is True
        assert meta["n_uncovered"] > 0


@pytest.mark.parametrize("via_grid", [False, True])
def test_ensemble_grouped_adaptive_pipeline_zero_group_overlap(
    monkeypatch: pytest.MonkeyPatch, via_grid: bool
) -> None:
    fakes.install("tabpfn", monkeypatch)
    # 20 distinct groups of 8 rows so 3 nested 2-way GroupKFold splits still
    # leave >= 4 distinct groups for AdaptiveReducer's 4-way split.
    X, y, _ = _make_dataset(n_rows=160, seed=29)
    groups = np.repeat(np.arange(20), 8)
    trace = _install_role_tracer(monkeypatch, _row_id_lookup(X))

    internal = model_selection.GroupKFold(n_splits=2)
    ens_cv = model_selection.GroupKFold(n_splits=2)
    pipe_a = _make_pipeline(
        n_steps=1,
        validate_first=1,
        hidden=6,
        random_state=0,
        validation=internal,
    )
    pipe_b = _make_pipeline(
        n_steps=1,
        validate_first=1,
        hidden=8,
        random_state=1,
        validation=internal,
    )
    ens = lazy.LazyEnsembleModel(
        [pipe_a, pipe_b],
        pooling="linear",
        weights="auto",
        validation=ens_cv,
    )

    if via_grid:
        outer_train = np.arange(128)
        outer_test_set = frozenset(range(128, 160))
        with sklearn.config_context(enable_metadata_routing=True):
            search = model_selection.GridSearchCV(
                ens,
                param_grid={"pooling": ["linear"]},
                cv=model_selection.GroupKFold(n_splits=2),
                scoring=metrics.density_scorer("auto"),
                refit=True,
            )
            search.fit(
                X.iloc[outer_train],
                y[outer_train],
                groups=groups[outer_train],
            )
        fitted = search.best_estimator_
        assert len(trace.split_parts) == 3 * 6
        for parts in trace.split_parts:
            assert (frozenset().union(*parts) & outer_test_set) == set()
    else:
        ens.fit(X, y, groups=groups)
        fitted = ens
        assert len(trace.split_parts) == 6

    for parts in trace.split_parts:
        part_groups = [
            frozenset(int(groups[i]) for i in part) for part in parts
        ]
        for i in range(4):
            assert parts[i]
            for j in range(i + 1, 4):
                assert (part_groups[i] & part_groups[j]) == set()
    assert fitted.provenance_["weight_learning"]["split"]["grouped"] is True
    for est in fitted.estimators_:
        prov = est[0].split_provenance_
        assert prov is not None
        assert prov.grouped is True
        assert prov.splitter_name == "GroupKFold"
