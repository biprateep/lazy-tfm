# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The exported checks of lazy.testing, on a backend that meets the contract."""

import functools
import types
import unittest

import fakes
from fakes import causilo as fake_causilo
import numpy as np
import pandas as pd
import pytest

import lazy
from lazy import testing
from lazy.encoders import _base as encoder_base
from lazy.encoders import registry as encoder_registry
from lazy.models import _differentiable
from lazy.models import _hub
from lazy.models import registry

# The fake LimiX needs no upstream package, and its densities, unlike the
# fake quantile backends', move with the features.
LABELS = list(testing.backend_checks("limix"))


@pytest.mark.parametrize("label", LABELS)
def test_every_check_passes_on_a_backend_that_meets_the_contract(
    label, monkeypatch
):
    pytest.importorskip("torch")
    fakes.install("limix", monkeypatch)
    testing.backend_checks("limix", **fakes.settings("limix"))[label]()


def test_the_gradient_checks_skip_a_backend_without_the_pass(monkeypatch):
    monkeypatch.delattr(lazy.LimiXBarDistribution, "_forward_group")
    for label in (
        "the_gradient_pass_matches_predict",
        "explain_gives_gradients",
    ):
        with pytest.raises(unittest.SkipTest, match="no differentiable"):
            testing.backend_checks("limix")[label]()


def test_the_gradient_checks_fit_none_where_the_own_recipe_has_no_pass(
    monkeypatch,
):
    pytest.importorskip("torch")
    fakes.install("limix", monkeypatch)
    settings = {**fakes.settings("limix"), "transforms": "auto"}
    # LimiX's pass runs its own recipe; here it stands for one that does not.
    assert testing._differentiable_fit("limix", settings).transforms == "auto"
    monkeypatch.setattr(
        lazy.LimiXBarDistribution, "_differentiates_own_recipe", lambda _: False
    )
    model = testing._differentiable_fit("limix", settings)
    assert not model._differentiates_own_recipe()
    assert model.transforms == ("none",)
    assert model.outlier_threshold is None
    testing.backend_checks("limix", **settings)[
        "the_gradient_pass_matches_predict"
    ]()


def test_an_unknown_backend_is_named(monkeypatch):
    with pytest.raises(lazy.UnknownNameError, match="mymodel"):
        testing.backend_checks("mymodel")
    assert "mymodel" not in registry.ESTIMATORS


# Each fake whose differentiable pass predicts as its predict, with what
# its fake installs and the settings over its own: the fake TabICL's
# predict reads upstream's member views only with from_views, and its own
# recipe has "power" members.
MOVING = {
    "limix": ({}, {}),
    "tabpfn": ({}, {}),
    "tabicl": ({"from_views": True}, {}),
    "tabicl-auto": ({"from_views": True}, {"transforms": "auto"}),
    "tabfm": ({}, {}),
    "kumo": ({}, {}),
}


@pytest.mark.parametrize("case", sorted(MOVING))
def test_each_backends_pass_on_a_moved_context_predicts_as_a_fit_on_it(
    case, monkeypatch
):
    pytest.importorskip("torch")
    name = case.removesuffix("-auto")
    options, settings = MOVING[case]
    fakes.install(name, monkeypatch, **options)
    testing.backend_checks(name, **fakes.settings(name), **settings)[
        "the_gradient_pass_follows_a_context_that_moves"
    ]()


@pytest.mark.parametrize(
    "name", ["tabpfn", "tabicl", "limix", "kumo", "tabfm", "causilo"]
)
def test_each_backends_pass_runs_the_members_it_is_given(
    name, monkeypatch, tmp_path
):
    pytest.importorskip("torch")
    settings = fakes.settings(name)
    if name == "causilo":
        # Upstream's own pass, on a random network of Causilo 1.5.
        fake_causilo.install_random_network(monkeypatch, tmp_path, "v1.5")
        settings = {"version": "v1.5"}
    else:
        fakes.install(name, monkeypatch)
    testing.backend_checks(name, **settings)[
        "the_gradient_pass_runs_the_members_it_is_given"
    ]()


def test_the_members_check_fails_a_pass_that_runs_every_member(monkeypatch):
    pytest.importorskip("torch")
    fakes.install("limix", monkeypatch)
    forward = lazy.LimiXBarDistribution._forward_group

    def every_member(self, handle, X, y, query, group, **kwargs):
        """LimiX's pass, run on every member whatever it is given."""
        kwargs.pop("members", None)
        return forward(self, handle, X, y, query, group, **kwargs)

    monkeypatch.setattr(
        lazy.LimiXBarDistribution, "_forward_group", every_member
    )
    check = testing.backend_checks("limix", **fakes.settings("limix"))[
        "the_gradient_pass_runs_the_members_it_is_given"
    ]
    with pytest.raises(AssertionError, match="give the same pass"):
        check()


def test_the_moved_context_check_fails_a_pass_that_keeps_the_fits_steps(
    monkeypatch,
):
    pytest.importorskip("torch")
    from lazy.models import tabicl  # noqa: PLC0415 - only for this test.

    fakes.install("tabicl", monkeypatch, from_views=True)
    real = tabicl._members_features
    monkeypatch.setattr(
        tabicl,
        "_members_features",
        lambda regressor, X, query, moves: real(regressor, X, query, False),
    )
    check = testing.backend_checks(
        "tabicl", **fakes.settings("tabicl"), transforms="auto"
    )["the_gradient_pass_follows_a_context_that_moves"]
    with pytest.raises(AssertionError, match="not the prediction of a fit"):
        check()


def _without_context_moves(monkeypatch):
    """LimiX's pass as a backend wrote it before ``context_moves``.

    Both hooks a backend may override: ``_forward_group`` and
    ``_differentiable_density``.
    """
    forward = lazy.LimiXBarDistribution._forward_group
    density = lazy.LimiXBarDistribution._differentiable_density

    def old_forward(self, handle, X, y, query, group):
        return forward(self, handle, X, y, query, group)

    def old_density(self, query, X, y):
        return density(self, query, X, y)

    monkeypatch.setattr(
        lazy.LimiXBarDistribution, "_forward_group", old_forward
    )
    monkeypatch.setattr(
        lazy.LimiXBarDistribution, "_differentiable_density", old_density
    )


def test_a_pass_written_before_context_moves_still_serves_a_fixed_context(
    monkeypatch,
):
    pytest.importorskip("torch")
    fakes.install("limix", monkeypatch)
    _without_context_moves(monkeypatch)
    checks = testing.backend_checks("limix", **fakes.settings("limix"))
    checks["the_gradient_pass_matches_predict"]()
    checks["explain_gives_gradients"]()
    X, y, X_test, y_test = testing._data()
    model = testing._differentiable_fit("limix", fakes.settings("limix"))
    for method in ("gradient", "integrated_gradients"):
        values = lazy.interp.explain(
            model, X_test, y_test, X, y, method=method
        ).values
        assert np.isfinite(np.asarray(values)).all()
    with pytest.raises(TypeError, match="context_moves"):
        checks["the_gradient_pass_follows_a_context_that_moves"]()


def _fit_behind_a_reducer(**reducer):
    """Fits LimiX's fake, of 2 members, behind an adaptive reducer."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"curve": [rng.normal(size=(1, 1, 4)) for _ in range(60)]})
    pipeline = lazy.make_pipeline(
        lazy.Tabularizer(
            {"curve": lazy.image.Pixels(size=1, n_channels=4)},
            n_columns=2,
            reducer=lazy.encoders.AdaptiveReducer(n_steps=1, **reducer),
        ),
        lazy.LazyModel(
            "limix",
            **fakes.settings("limix"),
            device="cpu",
            progress=False,
            transforms=("none",),
            outlier_threshold=None,
        ),
    )
    return pipeline.fit(X, rng.normal(size=60))


def test_an_adaptive_reducer_refuses_a_pass_that_takes_no_context_moves(
    monkeypatch,
):
    pytest.importorskip("torch")
    fakes.install("limix", monkeypatch)
    _without_context_moves(monkeypatch)
    with pytest.raises(
        ValueError, match="_forward_group takes no context_moves"
    ):
        _fit_behind_a_reducer()


def test_a_reducer_runs_some_members_only_of_a_pass_that_takes_members(
    monkeypatch,
):
    pytest.importorskip("torch")
    fakes.install("limix", monkeypatch)
    forward = lazy.LimiXBarDistribution._forward_group

    def without_members(
        self, handle, X, y, query, group, *, context_moves=False
    ):
        """LimiX's pass as a backend wrote it before ``members``."""
        return forward(
            self, handle, X, y, query, group, context_moves=context_moves
        )

    monkeypatch.setattr(
        lazy.LimiXBarDistribution, "_forward_group", without_members
    )
    floor = lazy.Tabularizer._floor
    with monkeypatch.context() as patch:
        # Refused before the default's loss is computed.
        patch.setattr(
            lazy.Tabularizer,
            "_floor",
            lambda *args: pytest.fail("the default's loss was computed"),
        )
        with pytest.raises(ValueError, match="_forward_group takes no members"):
            _fit_behind_a_reducer()
    assert lazy.Tabularizer._floor is floor
    _fit_behind_a_reducer(members_per_step=None)


@pytest.mark.parametrize(
    ("sizes", "per_step", "refused"),
    [
        ((2,), 1, True),
        ((1, 2), 1, True),
        # A group of one member is never handed members.
        ((1, 1), 1, False),
        # Every member runs.
        ((2,), None, False),
        ((2,), 2, False),
    ],
)
def test_a_pass_without_members_is_refused_only_if_a_group_runs_some(
    monkeypatch, sizes, per_step, refused
):
    pytest.importorskip("torch")
    fakes.install("limix", monkeypatch)
    forward = lazy.LimiXBarDistribution._forward_group

    def without_members(
        self, handle, X, y, query, group, *, context_moves=False
    ):
        """LimiX's pass as a backend wrote it before ``members``."""
        return forward(
            self, handle, X, y, query, group, context_moves=context_moves
        )

    monkeypatch.setattr(
        lazy.LimiXBarDistribution, "_forward_group", without_members
    )
    model = lazy.LimiXBarDistribution(**fakes.settings("limix"))
    model.member_groups_ = [types.SimpleNamespace(n_members=n) for n in sizes]
    check = functools.partial(
        _differentiable.check_member_choice, model, "a reducer", per_step
    )
    if refused:
        with pytest.raises(ValueError, match="takes no members"):
            check()
    else:
        check()


class _CustomFrozenEncoder(encoder_base.BaseEncoder):
    """Minimal frozen text encoder for testing ``encoder_checks``."""

    modality = "text"
    gradient_kind = "barrier"
    barrier_reason = "character counts are discrete"

    def __init__(self, *, batch_size=64, cache=False):
        self.batch_size = batch_size
        self.cache = cache

    def _width(self):
        return 2

    def _names(self):
        return ["chars", "words"]

    def _encode(self, items):
        return np.array(
            [[float(len(s)), float(len(s.split()))] for s in items],
            dtype=np.float64,
        )


class _CustomDiffEncoder(encoder_base.BaseEncoder):
    """Minimal differentiable time encoder for testing ``encoder_checks``."""

    modality = "time"
    gradient_kind = "differentiable"

    def __init__(self, *, batch_size=64, cache=False):
        self.batch_size = batch_size
        self.cache = cache

    def _width(self):
        return 2

    def _names(self):
        return ["mean", "energy"]

    def _encode(self, items):
        rows = []
        for item in items:
            arr = np.asarray(item, dtype=np.float64)
            rows.append([float(arr.mean()), float((arr * arr).mean())])
        return np.asarray(rows, dtype=np.float64)

    def _array(self, item):
        arr = np.asarray(item, dtype=np.float64)
        if arr.ndim != 1 or not np.isfinite(arr).all():
            return None
        return arr

    def forward(self, items):
        import torch  # noqa: PLC0415

        if items.ndim != 2 or not bool(items.isfinite().all()):
            raise lazy._steps.BarrierError("requires finite 2-D series")
        return torch.stack(
            [items.mean(dim=1), items.square().mean(dim=1)], dim=1
        )


class _CoupledEncoder(_CustomDiffEncoder):
    """Encoder whose rows depend on the batch mean (breaks row alignment)."""

    def _encode(self, items):
        mat = np.stack([np.asarray(item, dtype=np.float64) for item in items])
        return np.column_stack(
            [mat.mean(axis=1) - mat.mean(), (mat * mat).mean(axis=1)]
        )


class _BadWidthEncoder(_CustomFrozenEncoder):
    """Encoder returning wrong output width and ignoring missing items."""

    def _encode(self, items):
        return np.zeros((len(items), 3), dtype=np.float64)


class _BadFitTransformEncoder(_CustomFrozenEncoder):
    """Encoder overriding ``fit_transform`` directly."""

    def fit_transform(self, X, y=None):
        return super().fit_transform(X, y)


class _NoForwardDiffEncoder(_CustomFrozenEncoder):
    """Encoder declaring ``differentiable`` without implementing ``forward``."""

    gradient_kind = "differentiable"


class _BadOverrideBackend(testing._ValidationStandIn):
    """Backend overriding ``predict``."""

    backend = "bad_override_ext"
    has_softmax = False
    native_categorical = False
    checkpoints = (
        _hub.Checkpoint(
            backend="bad_override_ext",
            version="v1",
            repo_id="example/bad-override",
            package="math",
            commercial_use=True,
            revision="0" * 40,
        ),
    )

    def __init__(
        self,
        *,
        version="v1",
        n_estimators=8,
        transforms="auto",
        feature_shuffle=True,
        max_features=None,
        bag_size=None,
        kv_cache=True,
        y_grid=None,
        categorical_features="from_dtype",
        device="auto",
        random_state=0,
        chunk_size=8_192,
        softmax_temperature="auto",
        mixed_precision=True,
        outlier_threshold="auto",
        progress="auto",
        verbose=False,
        task="auto",
        class_shuffle=True,
        class_prior="context",
        class_extension="auto",
    ):
        super().__init__(
            version=version,
            n_estimators=n_estimators,
            transforms=transforms,
            feature_shuffle=feature_shuffle,
            max_features=max_features,
            bag_size=bag_size,
            kv_cache=kv_cache,
            y_grid=y_grid,
            categorical_features=categorical_features,
            device=device,
            random_state=random_state,
            chunk_size=chunk_size,
            softmax_temperature=softmax_temperature,
            mixed_precision=mixed_precision,
            outlier_threshold=outlier_threshold,
            progress=progress,
            verbose=verbose,
            task=task,
            class_shuffle=class_shuffle,
            class_prior=class_prior,
            class_extension=class_extension,
        )

    def predict(self, X, method="median"):
        return super().predict(X, method=method)


def test_registering_a_backend_with_an_unsupported_override_warns(monkeypatch):
    monkeypatch.setattr(_hub, "CHECKPOINTS", dict(_hub.CHECKPOINTS))
    monkeypatch.setattr(_hub, "DEFAULT_VERSIONS", dict(_hub.DEFAULT_VERSIONS))
    monkeypatch.setattr(registry, "ESTIMATORS", dict(registry.ESTIMATORS))
    with pytest.warns(lazy.LazyWarning, match="overrides predict"):
        registry.register("bad_override_ext", _BadOverrideBackend)
    with pytest.raises(AssertionError, match="unsupported overrides"):
        testing.backend_checks("bad_override_ext")["no_unsupported_overrides"]()


def test_registering_an_encoder_with_bad_override_or_no_forward_warns(
    monkeypatch,
):
    monkeypatch.setattr(
        encoder_registry, "ENCODERS", dict(encoder_registry.ENCODERS)
    )
    with pytest.warns(lazy.LazyWarning, match="overrides fit_transform"):
        encoder_registry.register("bad_ft", _BadFitTransformEncoder)
    with pytest.warns(lazy.LazyWarning, match="without forward"):
        encoder_registry.register("bad_grad", _NoForwardDiffEncoder)


def test_encoder_checks_pass_on_a_custom_frozen_and_differentiable_encoder(
    monkeypatch,
):
    pytest.importorskip("torch")
    monkeypatch.setattr(
        encoder_registry, "ENCODERS", dict(encoder_registry.ENCODERS)
    )
    encoder_registry.register("custom_frozen", _CustomFrozenEncoder)
    encoder_registry.register("custom_diff", _CustomDiffEncoder)
    for target in (
        "custom_frozen",
        "custom_diff",
        "time_statistics",
        "text_statistics",
    ):
        for check in testing.encoder_checks(target).values():
            check()


def test_encoder_checks_catch_row_coupling_and_missing_nan_handling():
    with pytest.raises(AssertionError):
        testing.encoder_checks(_CoupledEncoder)["row_alignment"]()
    with pytest.raises(ValueError, match="expected"):
        testing.encoder_checks(_BadWidthEncoder)["common_api"]()


def test_reducer_checks_pass_on_a_custom_torch_module_and_builtin_reducers():
    torch = pytest.importorskip("torch")
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        module = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 3))
    targets = [
        module,
        lazy.encoders.AdaptiveReducer(network=module, n_steps=4),
        "mlp",
        "pca",
    ]
    for target in targets:
        for name, check in testing.reducer_checks(
            target, n_inputs=6, n_columns=3
        ).items():
            if (
                target == "pca"
                and name == "adapter_gradients_below_detached_encoder"
            ):
                with pytest.raises(
                    unittest.SkipTest, match="trains no adapter"
                ):
                    check()
            else:
                check()


def test_reducer_checks_catch_row_coupling_and_detached_adapter_modules():
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class _RowCoupled(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(6, 3)

        def forward(self, x):
            return self.linear(x - x.mean(dim=0, keepdim=True))

    class _Detached(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(6, 3))

        def forward(self, x):
            return torch.zeros((x.shape[0], 3), dtype=x.dtype, device=x.device)

    with pytest.raises(AssertionError):
        testing.reducer_checks(_RowCoupled(), n_inputs=6, n_columns=3)[
            "row_alignment"
        ]()
    with pytest.raises(RuntimeError, match="does not require grad"):
        testing.reducer_checks(_Detached(), n_inputs=6, n_columns=3)[
            "adapter_gradients_below_detached_encoder"
        ]()
