# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Attributions through pipelines and ensembles, and at any stage."""

import warnings

import fakes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import compose
from sklearn import preprocessing
import standins

import lazy
from lazy import _steps
from lazy import interp
from lazy import plotting

torch = pytest.importorskip("torch")

N_CONTEXT, N_ROWS = 40, 9
CUTOUT = (
    "cutout__image_pixels_y0x0c0",
    "cutout__image_pixels_y0x1c0",
    "cutout__image_pixels_y1x0c0",
    "cutout__image_pixels_y1x1c0",
)
"""The columns of the embedding of a 4 by 4 image by Pixels(size=2)."""


@pytest.fixture(name="backend")
def _backend(monkeypatch):
    """A maker of TabPFN's fake, with a differentiable pass."""
    monkeypatch.setattr(interp, "_QUERY_BUDGET", 16)
    cls = fakes.install("tabpfn", monkeypatch)

    def make(**params):
        return cls(
            n_estimators=2,
            device="cpu",
            progress=False,
            transforms=("none",),
            outlier_threshold=None,
            **params,
        )

    return make


@pytest.fixture(name="numbers")
def _numbers():
    """Three skewed columns; the target follows the first."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame(
        rng.lognormal(size=(N_CONTEXT + N_ROWS, 3)), columns=["a", "b", "c"]
    )
    y = np.log(X["a"].to_numpy()) + 0.1 * rng.normal(size=len(X))
    return X[:N_CONTEXT], y[:N_CONTEXT], X[N_CONTEXT:], y[N_CONTEXT:]


@pytest.fixture(name="items")
def _items():
    """A number, an image and a text per row; the image sets the target."""
    rng = np.random.default_rng(4)
    n = N_CONTEXT + N_ROWS
    cutouts = [rng.uniform(size=(4, 4, 1)) for _ in range(n)]
    words = np.array(["red", "green", "blue", "dark"])
    X = pd.DataFrame(
        {
            "number": rng.normal(size=n),
            "cutout": cutouts,
            "notes": [" ".join(rng.choice(words, 3)) for _ in range(n)],
        }
    )
    y = np.array([c.mean() for c in cutouts]) * 4 + 0.05 * rng.normal(size=n)
    return X[:N_CONTEXT], y[:N_CONTEXT], X[N_CONTEXT:], y[N_CONTEXT:]


@pytest.fixture(name="images")
def _images(items):
    """The number and the image of each row of ``items``."""
    X_context, y_context, X, y = items
    return (
        X_context.drop(columns="notes"),
        y_context,
        X.drop(columns="notes"),
        y,
    )


def _explain(model, data, **options):
    X_context, y_context, X, y = data
    return interp.explain(model, X, y, X_context, y_context, **options)


def _integrated(model, data, **options):
    """Integrated gradients, checked to sum to what the features add.

    A right Riemann sum of 256 steps is within 2% of the largest gain.
    """
    explanation = _explain(
        model, data, method="integrated_gradients", n_steps=256, **options
    )
    gained = explanation.full_values - explanation.base_values
    np.testing.assert_allclose(
        explanation.values.sum(axis=-1),
        gained,
        atol=0.02 * np.abs(gained).max(),
    )
    return explanation


def test_integrated_gradients_pass_a_pipelines_steps_to_the_raw_columns(
    backend, numbers
):
    model = lazy.make_pipeline(
        preprocessing.FunctionTransformer(np.log1p),
        preprocessing.StandardScaler(),
        backend(),
    ).fit(*numbers[:2])
    explanation = _integrated(model, numbers)
    assert explanation.feature_names == ("a", "b", "c")
    assert explanation.stage is None and explanation.barriers == ()
    assert explanation.importance()["crps"].idxmax() == "a"


def test_a_linear_steps_gradient_is_the_stages_gradient(backend, numbers):
    # Scaling is linear, so gradient times input is the same in the raw
    # columns and in the scaled ones, each of which keeps its source.
    model = lazy.make_pipeline(preprocessing.StandardScaler(), backend())
    model.fit(*numbers[:2])
    raw = _explain(model, numbers, method="gradient")
    staged = _explain(model, numbers, method="gradient", at="standardscaler")
    assert staged.stage == "standardscaler"
    assert staged.feature_names == ("a", "b", "c")
    np.testing.assert_allclose(raw.values, staged.values, atol=1e-9)
    np.testing.assert_allclose(raw.full_values, staged.full_values)


def test_a_barrier_ends_the_attribution_and_is_reported(backend, numbers):
    model = lazy.make_pipeline(
        preprocessing.MinMaxScaler(),
        preprocessing.FunctionTransformer(lambda X: X + 1.0),
        preprocessing.StandardScaler(),
        backend(),
    ).fit(*numbers[:2])
    with pytest.warns(lazy.LazyWarning, match="'functiontransformer', a barr"):
        explanation = _explain(model, numbers, method="gradient")
    assert explanation.stage == "functiontransformer"
    (barrier,) = explanation.barriers
    assert barrier.step == "functiontransformer"
    assert "np.log1p" in barrier.reason
    # A stage named after the barrier warns of nothing; one before it has
    # the barrier in its way.
    staged = _explain(model, numbers, method="gradient", at="standardscaler")
    assert staged.barriers == ()
    with pytest.raises(ValueError, match="does not cross the later step"):
        _explain(model, numbers, method="gradient", at="minmaxscaler")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            {"at": "scaler"},
            r"one of interp.stages\(model\), \['input', 'standardscaler'\]",
        ),
        ({"at": "standardscaler", "baseline": [0.0]}, "of shape .3,."),
    ],
)
def test_a_bad_stage_or_baseline_is_refused_by_name(
    backend, numbers, options, message
):
    model = lazy.make_pipeline(preprocessing.StandardScaler(), backend())
    model.fit(*numbers[:2])
    with pytest.raises(ValueError, match=message):
        _explain(model, numbers, method="gradient", **options)
    with pytest.raises(ValueError, match=r"stages\(model\), \['input'\]"):
        _explain(model[-1], numbers, method="gradient", at="standardscaler")


def _tabularized(backend, **options):
    columns = {"cutout": lazy.image.Pixels(size=2, n_channels=1)}
    columns |= options.pop("more", {})
    return lazy.make_pipeline(lazy.Tabularizer(columns, **options), backend())


@pytest.mark.parametrize("table", ["reduce", "keep"])
@pytest.mark.parametrize("reducer", ["pca", "pls", "random"])
def test_gradients_reach_the_pixels_through_the_tabularizer(
    backend, images, reducer, table
):
    model = _tabularized(backend, n_columns=3, reducer=reducer, table=table)
    model.fit(*images[:2])
    explanation = _integrated(model, images)
    assert explanation.feature_names == ("cutout", "number")
    pixels = explanation.item_values["cutout"]
    assert pixels.shape == (1, N_ROWS, 4, 4, 1)
    np.testing.assert_allclose(
        pixels.sum(axis=(2, 3, 4)), explanation.values[..., 0]
    )


@pytest.mark.parametrize("n_columns", [3, None])
@pytest.mark.parametrize("table", ["reduce", "corr"])
def test_gradients_reach_the_pixels_through_a_block_of_statistics(
    backend, images, n_columns, table
):
    model = _tabularized(
        backend,
        n_columns=n_columns,
        table=table,
        statistics=lazy.image.Statistics(n_channels=1),
    )
    model.fit(*images[:2])
    assert ("statistics", "cutout") in model[0].methods_
    reduced = n_columns is not None and table == "reduce"
    for at in interp.stages(model):
        explanation = _integrated(model, images, at=at)
        assert explanation.feature_names == (
            "cutout",
            "table__pc0" if at == "tabularizer" and reduced else "number",
        )
    explanation = _integrated(model, images)
    pixels = explanation.item_values["cutout"]
    np.testing.assert_allclose(
        pixels.sum(axis=(2, 3, 4)), explanation.values[..., 0]
    )


@pytest.mark.parametrize("n_columns", [3, None])
def test_a_missing_item_or_number_gets_zero_through_the_tabularizer(
    backend, images, n_columns
):
    # A missing image in a third of the rows, the context's and the
    # explained ones', and a missing number in some others.
    parts = [part.copy() for part in images]
    for X in parts[0::2]:
        X["cutout"] = X["cutout"].astype(object)
        X.loc[X.index[::3], "cutout"] = None
        X.loc[X.index[1::4], "number"] = np.nan
    # TabPFN v3, which does not rank: on v3.5 the filled values tie a
    # third of the context rows at the baseline, where smoothed ranks
    # depart from the exact ones whatever n_steps.
    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {"cutout": lazy.image.Pixels(size=2, n_channels=1)},
            n_columns=n_columns,
        ),
        backend(version="v3"),
    ).fit(*parts[:2])
    # A missing image makes the items of different shapes, a barrier.
    with pytest.warns(lazy.LazyWarning, match="barrier"):
        explanation = _integrated(model, parts)
    assert explanation.feature_names == ("cutout", "number")
    X = parts[2]
    gone = np.column_stack([X["cutout"].isna(), X["number"].isna()])
    assert np.isfinite(explanation.values).all()
    assert gone.any(axis=0).all() and (explanation.values[:, gone] == 0).all()
    context = interp.explain_context(model, X, parts[3], *parts[:2])
    assert np.isfinite(context.values).all()


def test_an_exact_refit_gives_a_pls_reducer_its_targets(backend, items):
    model = _tabularized(
        backend,
        n_columns=2,
        reducer="pls",
        more={"notes": lazy.text.Hashing(n_features=4)},
    )
    model.fit(*items[:2])
    explanation = _explain(model, items, method="loco", exact=True)
    assert explanation.exact is True
    assert np.isfinite(explanation.values).all()


@pytest.mark.filterwarnings(
    "ignore:reducer='pls' keeps no column:lazy.LazyWarning"
)
def test_opening_a_column_of_which_the_reducer_kept_none_says_so(backend):
    rng = np.random.default_rng(0)
    signal, noise = rng.normal(size=(60, 4)), rng.normal(size=(60, 30))
    y = signal[:, 0] + 0.3 * rng.normal(size=60)
    X = pd.DataFrame(
        {
            "signal": [row.reshape(1, 1, 4) for row in signal],
            "noise": [row.reshape(1, 1, 30) for row in noise],
        }
    )
    columns = {
        "signal": lazy.image.Pixels(size=1, n_channels=4),
        "noise": lazy.image.Pixels(size=1, n_channels=30),
    }
    tab = lazy.Tabularizer(columns, n_columns=3, reducer="pls")
    model = lazy.make_pipeline(tab, backend()).fit(X[:40], y[:40])
    assert not any(
        name.startswith("noise") for name in model[0].get_feature_names_out()
    )
    with pytest.raises(
        ValueError,
        match=r"expand names \['noise'\], of which the step 'tabularizer',"
        r" with reducer='pls', keeps no column",
    ):
        interp.explain(
            model,
            X[40:],
            y[40:],
            X[:40],
            y[:40],
            method="loco",
            at="tabularizer",
            expand={"noise": "components"},
        )


def test_gradients_reach_the_pixels_through_a_users_network(backend, images):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    cnn = torch.nn.Sequential(
        torch.nn.Conv2d(1, 2, 3, padding=1),
        torch.nn.Tanh(),
        torch.nn.Flatten(),
        torch.nn.Linear(32, 3),
    )
    columns = {"cutout": lazy.encoders.Network(cnn, device="cpu")}
    model = lazy.make_pipeline(lazy.Tabularizer(columns), backend())
    explanation = _integrated(model.fit(*images[:2]), images)
    pixels = explanation.item_values["cutout"]
    assert pixels.shape == (1, N_ROWS, 4, 4, 1)
    np.testing.assert_allclose(
        pixels.sum(axis=(2, 3, 4)), explanation.values[..., 0]
    )


@pytest.mark.parametrize("method", ["gradient", "integrated_gradients"])
def test_a_table_of_items_alone_is_attributed_to_its_pixels(
    backend, images, method
):
    X_context, y_context, X, y = images
    only = [frame[["cutout"]] for frame in (X_context, X)]
    model = _tabularized(backend, n_columns=3).fit(only[0], y_context)
    explanation = interp.explain(
        model, only[1], y, only[0], y_context, method=method
    )
    assert explanation.feature_names == ("cutout",)
    assert explanation.item_values["cutout"].shape == (1, N_ROWS, 4, 4, 1)


def test_an_encoder_that_is_a_barrier_gives_its_columns_as_features(
    backend, items
):
    model = _tabularized(
        backend,
        more={"notes": lazy.text.Hashing(n_features=4)},
        n_columns=None,
    ).fit(*items[:2])
    with pytest.warns(lazy.LazyWarning, match=r"tabularizer\['notes'\]"):
        explanation = _explain(model, items, method="gradient")
    # The text's embedding is one feature, the text, unless opened.
    assert explanation.feature_names == ("cutout", "notes", "number")
    assert [b.step for b in explanation.barriers] == ["tabularizer['notes']"]
    assert "characters" in explanation.barriers[0].reason
    with pytest.warns(lazy.LazyWarning, match=r"tabularizer\['notes'\]"):
        opened = _explain(
            model, items, method="gradient", expand={"notes": "embedding"}
        )
    assert opened.feature_names == (
        "cutout",
        *(f"notes__text_hashing_{i}" for i in range(4)),
        "notes__text_hashing_norm",
        "number",
    )
    np.testing.assert_allclose(
        opened.values[..., 1:6].sum(axis=-1), explanation.values[..., 1]
    )
    # At the Tabularizer's output, its columns keep their sources.
    staged = _explain(model, items, method="gradient", at="tabularizer")
    assert staged.feature_names == ("cutout", "notes", "number")
    assert staged.item_values is None


def test_images_of_several_sizes_are_attributed_at_their_embedding(
    backend, images
):
    X_context, y_context, X, y = images
    X = X.assign(cutout=[np.ones((3, 5, 1)) * i for i in range(len(X))])
    model = _tabularized(backend, n_columns=None).fit(X_context, y_context)
    with pytest.warns(lazy.LazyWarning, match="do not all have one shape"):
        explanation = interp.explain(
            model, X, y, X_context, y_context, method="gradient"
        )
    assert explanation.feature_names == ("cutout", "number")


@pytest.mark.parametrize("pooling", ["geometric", "linear"])
def test_an_ensembles_gradients_are_those_of_its_pooled_density(
    backend, numbers, pooling
):
    members = [
        lazy.make_pipeline(preprocessing.StandardScaler(), backend()),
        backend(random_state=5),
    ]
    model = lazy.LazyEnsembleModel(members, pooling=pooling)
    model.fit(*numbers[:2])
    explanation = _integrated(model, numbers)
    assert explanation.feature_names == ("a", "b", "c")
    # The pass pools as predict does: its metrics, unsmoothed, are
    # predict's.
    _, _, X, y = numbers
    expected = interp._metric_values(
        model, X, y, True, model.grid_, explanation.metrics, None
    )
    np.testing.assert_allclose(
        explanation.full_values - explanation.smoothing_gap,
        expected,
        rtol=1e-4,
    )


def test_an_ensemble_of_one_member_explains_as_the_member(backend, numbers):
    member = lazy.make_pipeline(preprocessing.StandardScaler(), backend())
    model = lazy.LazyEnsembleModel([member], pooling="linear")
    model.fit(*numbers[:2])
    X_context, y_context, X, y = numbers
    grid = model.native_grid_
    pooled = _explain(model, numbers, method="gradient", y_grid=grid)
    alone = _explain(
        model.estimators_[0], numbers, method="gradient", y_grid=grid
    )
    # The pool restricts the member to the pooling grid, which holds all
    # but a sliver of its mass.
    np.testing.assert_allclose(pooled.values, alone.values, atol=5e-3)


def test_an_ensemble_reports_each_members_barriers_and_refuses_quantiles(
    backend, numbers
):
    blocked = lazy.make_pipeline(
        preprocessing.KBinsDiscretizer(4, encode="ordinal"), backend()
    )
    model = lazy.LazyEnsembleModel([blocked, backend()])
    model.fit(*numbers[:2])
    with pytest.warns(lazy.LazyWarning, match="tabpfn__kbinsdiscretizer"):
        explanation = _explain(model, numbers, method="gradient")
    assert explanation.barriers[0].step == "tabpfn__kbinsdiscretizer"
    # The first member's stage columns, named after it and the column
    # that each bins, then the second's raw columns.
    assert explanation.feature_names == (
        "tabpfn__a",
        "tabpfn__b",
        "tabpfn__c",
        "a",
        "b",
        "c",
    )
    quantile = lazy.LazyEnsembleModel([backend()], pooling="quantile")
    quantile.fit(*numbers[:2])
    with pytest.raises(ValueError, match="pooling='geometric' or 'linear'"):
        _explain(quantile, numbers, method="gradient")


def test_a_removal_method_at_a_stage_is_that_method_on_the_rest(items):
    X_context, y_context, X, y = items
    tab = lazy.Tabularizer(
        {"cutout": lazy.image.Pixels(size=2, n_channels=1)},
        n_columns=2,
        remainder="drop",
        table="reduce",
        statistics=False,
    )
    model = lazy.make_pipeline(
        tab, standins.HistogramStandIn(n_estimators=2, progress=False)
    ).fit(X_context, y_context)
    grid = lazy.base.default_grid(
        float(y_context.min()), float(y_context.max())
    )
    components = {"cutout": "components"}
    staged = interp.explain(
        model,
        X,
        y,
        method="permutation",
        at="tabularizer",
        y_grid=grid,
        expand=components,
    )
    assert staged.stage == "tabularizer"
    assert staged.feature_names == ("cutout__pc0", "cutout__pc1")
    assert staged.levels == ("component", "component")
    direct = interp.explain(
        model[-1], model[0].transform(X), y, method="permutation", y_grid=grid
    )
    np.testing.assert_allclose(staged.values, direct.values)
    refit = interp.explain(
        model,
        X,
        y,
        X_context,
        y_context,
        method="loco",
        at="tabularizer",
        expand=components,
    )
    direct = interp.explain(
        model[-1],
        model[0].transform(X),
        y,
        model[0].transform(X_context),
        y_context,
        method="loco",
    )
    np.testing.assert_allclose(refit.values, direct.values)
    assert refit.feature_names == staged.feature_names


def test_context_gradients_stop_at_the_embeddings_unless_asked(backend, images):
    # The pixel encoder is linear and nothing is reduced, so a context
    # row's gradient times input is the same in its pixels and in its
    # embedding.
    X_context, y_context, X, y = images
    model = _tabularized(
        backend, n_columns=None, table="reduce", statistics=False
    ).fit(X_context, y_context)
    args = (model, X[:3], y[:3], X_context, y_context)
    at_embeddings = interp.explain_context(*args)
    at_pixels = interp.explain_context(*args, through_encoders=True)
    assert at_embeddings.values.shape == (1, 3, N_CONTEXT)
    np.testing.assert_allclose(
        at_embeddings.values, at_pixels.values, atol=1e-9
    )
    staged = interp.explain_context(*args, at="tabularizer")
    np.testing.assert_allclose(staged.values, at_embeddings.values, atol=1e-9)
    with pytest.raises(ValueError, match="at does not apply to method='loo'"):
        interp.explain_context(*args, method="loo", at="tabularizer")


def test_a_context_explanation_keeps_the_modalities_of_the_columns(
    backend, images
):
    X_context, y_context, X, y = images
    model = _tabularized(backend, n_columns=None).fit(X_context, y_context)
    # Behind the fitted steps, the model refitted is the pipeline's end.
    context = interp.explain_context(
        model, X[:2], y[:2], X_context, y_context, method="loo", exact=False
    )
    assert context.modalities == {"cutout": "image"}


def test_an_index_map_carries_the_gradient_back_to_the_pixels(backend, images):
    # The quarter turn moves each pixel, so its attribution moves back
    # with it: the image's top-left pixel gets what the encoder's cell at
    # the turned position got.
    X_context, y_context, X, y = images
    columns = lazy.image.Pixels(size=4, n_channels=1)
    plain = lazy.make_pipeline(
        lazy.Tabularizer({"cutout": columns}, n_columns=None), backend()
    ).fit(X_context, y_context)
    turned = lazy.make_pipeline(
        lazy.Tabularizer(
            {"cutout": [lazy.augment.Dihedral("rotate_90"), columns]},
            n_columns=None,
        ),
        backend(),
    ).fit(X_context, y_context)
    explanations = [
        interp.explain(model, X, y, X_context, y_context, method="gradient")
        for model in (plain, turned)
    ]
    assert explanations[1].feature_names == ("cutout", "number")
    # The fake reads the mean of its columns, which a turn leaves as it
    # is, so both models attribute alike, pixel by pixel.
    np.testing.assert_allclose(
        explanations[1].item_values["cutout"],
        explanations[0].item_values["cutout"],
        atol=1e-6,
    )


def test_a_remainder_that_is_a_barrier_ends_the_attribution_there(
    backend, images
):
    X_context, y_context, X, y = images
    tab = lazy.Tabularizer(
        {"cutout": lazy.image.Pixels(size=2, n_channels=1)},
        n_columns=None,
        remainder=preprocessing.KBinsDiscretizer(3, encode="ordinal"),
    )
    model = lazy.make_pipeline(tab, backend()).fit(X_context, y_context)
    with pytest.warns(lazy.LazyWarning, match=r"tabularizer\[remainder\]"):
        explanation = interp.explain(
            model, X, y, X_context, y_context, method="gradient"
        )
    assert explanation.feature_names == ("cutout", "remainder__number")
    assert explanation.barriers[0].step == "tabularizer[remainder]"


def test_linear_pooling_has_a_finite_gradient_where_no_member_has_mass():
    torch = pytest.importorskip("torch")
    from lazy import _paths  # noqa: PLC0415 - beside torch.
    from lazy.models import _differentiable  # noqa: PLC0415 - as above.

    levels = np.linspace(0.0, 1.0, 5)
    locs = torch.tensor([[3.0, 4.0, 4.5, 5.0, 6.0]], requires_grad=True)
    parts = [_differentiable.TorchQuantiles(levels, locs) for _ in range(2)]
    grid = lazy.Grid.from_edges(
        np.linspace(0.0, 10.0, 21), normalization="trapezoid"
    )
    pooled = _paths._pool(parts, np.array([0.5, 0.5]), "linear", grid)
    (gradient,) = torch.autograd.grad(pooled.mean().sum(), locs)
    assert torch.isfinite(gradient).all() and bool(gradient.abs().sum() > 0)


@pytest.mark.parametrize("pooling", ["geometric", "linear"])
def test_the_pass_pools_members_with_mass_off_the_grid_as_predict_does(
    pooling,
):
    from lazy import _paths  # noqa: PLC0415 - beside torch.
    from lazy.models import _differentiable  # noqa: PLC0415 - as above.
    from lazy.models import ensemble  # noqa: PLC0415 - as above.

    edges = np.linspace(-10.0, 20.0, 31)
    generator = np.random.default_rng(0)
    # The second member puts far more of its mass beyond the pooling
    # grid than the first, so renormalizing each member first would move
    # the pool.
    masses = [generator.random((3, 30)) for _ in range(2)]
    masses[1][:, 20:] *= 20.0
    grid = lazy.Grid.linear(0.0, 10.0, 20, normalization="histogram")
    weights = np.array([0.3, 0.7])
    pooled = _paths._pool(
        [
            _differentiable.TorchHistogram(edges, torch.log(torch.tensor(m)))
            for m in masses
        ],
        weights,
        pooling,
        grid,
    )
    expected = ensemble._pool(
        [lazy.distributions.HistogramDistribution(edges, m) for m in masses],
        weights,
        pooling,
        grid,
    )
    if pooling == "linear":
        assert isinstance(pooled, _differentiable.TorchMixture)
        np.testing.assert_allclose(
            pooled.on_grid(grid).detach().numpy(),
            expected.on_grid(grid),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            pooled.mean().detach().numpy(), expected.mean(), rtol=1e-12
        )
        y_probe = np.array([-5.0, 2.5, 15.0])
        normed = _paths._pool(
            [
                _differentiable.TorchHistogram(
                    edges,
                    torch.log(torch.tensor(m / m.sum(axis=1, keepdims=True))),
                )
                for m in masses
            ],
            weights,
            pooling,
            grid,
        )
        np.testing.assert_allclose(
            normed.log_prob(y_probe).detach().numpy(),
            np.log(np.diag(expected.pdf(y_probe))),
            rtol=1e-12,
            atol=1e-12,
        )
    else:
        np.testing.assert_allclose(
            pooled._probabilities().numpy(), expected.probabilities, rtol=1e-12
        )


def test_an_ensemble_of_backends_takes_a_baseline_of_the_tables_columns(
    backend, numbers
):
    model = lazy.LazyEnsembleModel([backend(), backend(random_state=5)])
    model.fit(*numbers[:2])
    explanation = _explain(
        model, numbers, method="integrated_gradients", baseline=[1.0, 1.0, 1.0]
    )
    assert explanation.feature_names == ("a", "b", "c")
    assert np.isfinite(explanation.values).all()


def test_a_pipelines_gradient_reads_named_columns_as_predict_does(
    backend, numbers
):
    X_context, y_context, X, y = numbers
    # A ColumnTransformer picks its columns by name, as predict does.
    scaled = compose.ColumnTransformer(
        [("s", preprocessing.StandardScaler(), ["c", "a"])],
        remainder="passthrough",
    )
    model = lazy.make_pipeline(scaled, backend()).fit(X_context, y_context)
    straight = _explain(model, numbers, method="gradient")
    swapped = ["c", "a", "b"]
    moved = interp.explain(
        model, X[swapped], y, X_context[swapped], y_context, method="gradient"
    )
    assert moved.feature_names == ("c", "a", "b")
    np.testing.assert_allclose(
        moved.values, straight.values[..., [2, 0, 1]], rtol=1e-9, atol=1e-12
    )


def test_a_missing_value_before_an_imputer_gets_zero_at_the_raw_columns(
    backend, numbers
):
    from sklearn import impute  # noqa: PLC0415 - used here alone.

    X_context, y_context, X, y = numbers
    holed, X = X_context.copy(), X.copy()
    holed.iloc[0, 1] = np.nan
    X.iloc[2, 0] = np.nan
    model = lazy.make_pipeline(impute.SimpleImputer(), backend())
    model.fit(holed, y_context)
    # The imputer fills the row's missing value before the model, so at
    # the raw columns it has no gradient, and at the imputer's output the
    # filled value is a value like any other.
    raw = interp.explain(model, X, y, holed, y_context, method="gradient")
    staged = interp.explain(
        model, X, y, holed, y_context, method="gradient", at="simpleimputer"
    )
    assert np.isfinite(raw.values).all() and np.isfinite(staged.values).all()
    assert raw.values[0, 2, 0] == 0
    assert np.abs(raw.values[0, 2, 1:]).sum() > 0


def test_only_the_barrier_that_ends_the_attribution_is_reported(
    backend, images
):
    X_context, y_context, X, y = images
    model = lazy.LazyPipeline(
        [
            (
                "tab",
                lazy.Tabularizer(
                    {"cutout": lazy.image.Pixels(size=2, n_channels=1)},
                    n_columns=2,
                ),
            ),
            ("bins", preprocessing.KBinsDiscretizer(3, encode="ordinal")),
            ("model", backend()),
        ]
    ).fit(X_context, y_context)
    with pytest.warns(lazy.LazyWarning) as caught:
        explanation = interp.explain(
            model, X, y, X_context, y_context, method="gradient"
        )
    assert [b.step for b in explanation.barriers] == ["bins"]
    assert not any("'tab'" in str(w.message) for w in caught)


def test_a_wrong_groups_is_refused_before_any_pass(
    backend, numbers, monkeypatch
):
    model = backend().fit(*numbers[:2])

    def no_pass(*args, **kwargs):
        raise AssertionError("a pass ran before groups was checked")

    monkeypatch.setattr(interp._paths.differentiable, "density", no_pass)
    with pytest.raises(ValueError, match="zz"):
        _explain(model, numbers, method="gradient", groups={"g": ["zz"]})


def _three_items(backend, **options):
    """The image, the text and a series of ``items``, and a fake model."""
    columns = {
        "cutout": lazy.image.Pixels(size=2, n_channels=1),
        "notes": lazy.text.Hashing(n_features=4),
        "curve": lazy.time.Statistics(),
    }
    return lazy.make_pipeline(lazy.Tabularizer(columns, **options), backend())


@pytest.fixture(name="series")
def _series(items):
    """``items`` with a series of eight values per row."""
    rng = np.random.default_rng(6)
    return tuple(
        part.assign(curve=[rng.normal(size=8) for _ in range(len(part))])
        if isinstance(part, pd.DataFrame)
        else part
        for part in items
    )


@pytest.mark.filterwarnings("ignore:.*a barrier to gradients:lazy.LazyWarning")
def test_a_series_of_nan_is_explained_as_a_missing_item(backend, series):
    X_context, y_context, X, y = series
    model = _three_items(backend).fit(X_context, y_context)
    explanations = []
    for gone in (None, np.full(8, np.nan)):
        curves = [gone, *X["curve"].iloc[1:]]
        explanations.append(
            interp.explain(
                model,
                X.assign(curve=curves),
                y,
                X_context,
                y_context,
                method="gradient",
            )
        )
    missing, nan = explanations
    # The series' values get no attribution: it stops at the embedding.
    assert "tabularizer['curve']" in [b.step for b in nan.barriers]
    assert nan.barriers == missing.barriers
    np.testing.assert_array_equal(nan.values, missing.values)


@pytest.mark.filterwarnings("ignore:.*a barrier to gradients:lazy.LazyWarning")
@pytest.mark.parametrize("n_columns", [None, 4])
def test_integrated_gradients_start_at_every_stage_and_sum_to_the_gain(
    backend, series, n_columns
):
    model = _three_items(
        backend, n_columns=n_columns, table="reduce", statistics=False
    ).fit(*series[:2])
    for at in interp.stages(model):
        if at == "input":
            with pytest.raises(
                ValueError, match=r"tabularizer\['notes'\].*at=None"
            ):
                _integrated(model, series, at=at)
            explanation = _integrated(model, series, at=None)
        else:
            explanation = _integrated(model, series, at=at)
        # Each source column is one feature at every stage, but the
        # number, which the table's reduced column mixes at the output.
        reduced = at == "tabularizer" and n_columns is not None
        assert explanation.feature_names == (
            "cutout",
            "notes",
            "curve",
            "table__pc0" if reduced else "number",
        )
        if at == "tabularizer['cutout']":
            # The image at its embedding, the series at its values, and
            # the text, a barrier, at its embedding.
            assert explanation.stage == at
            assert list(explanation.item_values) == ["curve"]
            assert explanation.barriers[0].step == "tabularizer['notes']"
        if at == "tabularizer['notes']":
            assert explanation.barriers == ()


def test_a_linear_encoders_embedding_gets_what_its_pixels_get(backend, images):
    # Pixels averages areas, a linear map, and the baselines are means, so
    # gradient times input is the same in the pixels and in the embedding.
    X_context, y_context, X, y = images
    model = _tabularized(
        backend, n_columns=3, table="reduce", statistics=False
    ).fit(X_context, y_context)
    args = (model, X, y, X_context, y_context)
    pixels = interp.explain(*args, method="gradient")
    for at in ("tabularizer['cutout']", "tabularizer[*]"):
        embedded = interp.explain(*args, method="gradient", at=at)
        np.testing.assert_allclose(embedded.values, pixels.values, atol=1e-9)
        opened = interp.explain(
            *args, method="gradient", at=at, expand={"cutout": "embedding"}
        )
        assert opened.feature_names == (*CUTOUT, "number")
        np.testing.assert_allclose(
            opened.values[..., :4].sum(axis=-1),
            pixels.values[..., 0],
            atol=1e-9,
        )
    context = interp.explain_context(
        *args, at="tabularizer['cutout']", through_encoders=True
    )
    np.testing.assert_allclose(
        context.values, interp.explain_context(*args).values, atol=1e-9
    )


@pytest.mark.filterwarnings("ignore::lazy.EnsembleSizeWarning")
def test_an_ensemble_attributes_at_its_members_embedding(backend, images):
    members = [
        _tabularized(backend, n_columns=3, table="reduce", statistics=False),
        _tabularized(backend, n_columns=None, table="reduce", statistics=False),
    ]
    model = lazy.LazyEnsembleModel(members).fit(*images[:2])
    # The members are alike up to the embedding, whose columns are then
    # the same in both, and each is one feature over the members.
    explanation = _explain(
        model,
        images,
        method="gradient",
        at="tabularizer['cutout']",
        expand={"cutout": "embedding"},
    )
    assert explanation.stage == "tabularizer['cutout']"
    assert explanation.feature_names == (*CUTOUT, "number")
    with pytest.raises(ValueError, match="tabularizer.n_columns is 3 and No"):
        _explain(model, images, method="gradient", at="tabularizer")


@pytest.mark.parametrize("method", ["loco", "permutation"])
def test_the_trained_reducers_embedding_taken_as_one_feature_is_the_column(
    backend, images, method
):
    X_context, y_context, X, y = images
    tab = lazy.Tabularizer(
        {"cutout": lazy.image.Pixels(size=2, n_channels=1)},
        n_columns=2,
        reducer=lazy.encoders.AdaptiveReducer(n_steps=2),
    )
    model = lazy.make_pipeline(tab, backend()).fit(X_context, y_context)
    assert "tabularizer['cutout']" in interp.stages(model)
    grid = lazy.base.default_grid(
        min(y.min(), y_context.min()), max(y.max(), y_context.max())
    )
    options = {"method": method, "y_grid": grid}
    if method == "loco":
        # The whole model refits at the input, as at the embedding.
        options |= {"X_context": X_context, "y_context": y_context}
        options["exact"] = True
    raw = interp.explain(model, X, y, **options)
    embedded = interp.explain(
        model, X, y, at="tabularizer['cutout']", **options
    )
    np.testing.assert_allclose(embedded.values, raw.values, atol=1e-9)
    np.testing.assert_allclose(embedded.full_values, raw.full_values)


def test_an_ensemble_refuses_stages_after_each_members_own_trained_reducer(
    backend,
):
    tab = lazy.Tabularizer(
        {"cutout": lazy.image.Pixels(size=2, n_channels=1)},
        n_columns=2,
        reducer=lazy.encoders.AdaptiveReducer(n_steps=2),
    )
    pipe = lazy.make_pipeline(tab, backend())
    model = lazy.LazyEnsembleModel([pipe, pipe])
    # Each member trains its own reducer, whose columns are then
    # unrelated; the embedding before it is shared.
    assert "tabularizer['cutout']" in interp.stages(model)
    assert "tabularizer" not in interp.stages(model)


@pytest.mark.parametrize("reducer", ["pca", "mlp"])
def test_a_frozen_shapley_run_never_fits_the_tabularizer(
    backend, images, monkeypatch, reducer
):
    X_context, y_context, X, y = images
    if reducer == "mlp":
        reducer = lazy.encoders.AdaptiveReducer(n_steps=2)
    model = _tabularized(backend, n_columns=2, reducer=reducer)
    model.fit(X_context, y_context)
    network = model[0].network_
    fits = []
    for name in ("fit", "fit_transform", "_fit_through"):
        monkeypatch.setattr(
            lazy.Tabularizer, name, lambda *args, _name=name: fits.append(_name)
        )
    explanation = _explain(model, images, method="shapley")
    assert explanation.exact is False
    assert not fits
    assert model[0].network_ is network


def test_the_whole_context_behind_a_trained_network_is_refused_naming_its_rows(
    backend, images, beaten
):
    X_context, y_context, X, y = images
    reducer = lazy.encoders.AdaptiveReducer(architecture="joint", n_steps=2)
    model = _tabularized(backend, n_columns=2, reducer=reducer)
    model.fit(X_context, y_context)
    assert model[0].best_step_ > 0
    # The model was fitted on the rows of context_rows_, not on every row.
    with pytest.raises(ValueError, match="rows of its context_rows_"):
        _explain(model, images, method="loco", exact=False)


def test_a_network_kept_at_step_0_suggests_no_rows(backend, images, beaten):
    X_context, y_context, _, _ = images
    reducer = lazy.encoders.AdaptiveReducer(architecture="joint", n_steps=0)
    model = _tabularized(backend, n_columns=2, reducer=reducer)
    model.fit(X_context, y_context)
    # The network read no target, so the model read every row.
    assert model[0].kept_ == "network" and model[0].best_step_ == 0
    assert len(model[0].context_rows_) == len(y_context)
    assert interp._rows_remedy(model) == ""


@pytest.mark.parametrize("seeds", [(0, 0), (0, 1)])
def test_an_ensembles_members_of_other_rows_are_told_no_context_is_theirs(
    backend, images, beaten, seeds
):
    X_context, y_context, _, _ = images
    members = [
        _tabularized(
            backend,
            n_columns=2,
            reducer=lazy.encoders.AdaptiveReducer(
                architecture="joint", n_steps=2, random_state=seed
            ),
        )
        for seed in seeds
    ]
    model = lazy.LazyEnsembleModel(members).fit(X_context, y_context)
    rows = [member[0].context_rows_ for member in model.estimators_]
    assert any(len(one) < len(y_context) for one in rows)
    remedy = interp._rows_remedy(model)
    if seeds[0] == seeds[1]:
        # One split: the members' rows are one context.
        np.testing.assert_array_equal(*rows)
        assert "rows of its context_rows_" in remedy
    else:
        assert not np.array_equal(*rows)
        assert "no one X_context is every member's" in remedy
        assert "same random_state" in remedy


def test_a_mixing_reducers_absent_column_goes_in_as_missing(
    backend, images, beaten
):
    X_context, y_context, X, y = images
    reducer = lazy.encoders.AdaptiveReducer(architecture="joint", n_steps=2)
    model = _tabularized(backend, n_columns=2, reducer=reducer)
    model.fit(X_context, y_context)
    # The model reads every row but the network's training queries.
    rows = model[0].context_rows_
    X_context, y_context = X_context.iloc[rows], np.asarray(y_context)[rows]
    explanation = _explain(model, (X_context, y_context, X, y), method="loco")
    assert explanation.feature_names == ("number", "cutout")
    tab = model[0]

    def without(table, column):
        """The table with ``column`` missing: no items, or NaN."""
        missing = np.nan if column == "number" else [None] * len(table)
        return tab.transform(table.assign(**{column: missing}))

    for position, column in enumerate(explanation.feature_names):
        clone = sklearn_base.clone(model[-1]).fit(
            without(X_context, column), y_context
        )
        expected = interp._metric_values(
            clone,
            without(X, column),
            y,
            True,
            model[-1].grid_,
            explanation.metrics,
            None,
        )
        np.testing.assert_allclose(
            explanation.values[..., position],
            explanation.full_values - expected,
        )


def test_a_refit_after_a_trained_reducer_takes_the_whole_context(
    backend, images, beaten
):
    X_context, y_context, X, y = images
    reducer = lazy.encoders.AdaptiveReducer(architecture="joint", n_steps=2)
    model = _tabularized(backend, n_columns=2, reducer=reducer)
    model.fit(X_context, y_context)
    # The refit trains the reducer again on the whole context, and fits
    # the rest on the rows that its network leaves the model.
    explanation = _explain(
        model, images, method="loco", at="tabularizer", exact=True
    )
    assert explanation.exact is True
    assert np.isfinite(explanation.values).all()


def test_a_mixing_reducer_finds_its_sources_without_column_names(
    backend, images, beaten
):
    X_context, y_context, X, y = (
        frame.rename(columns={"number": 7, "cutout": 9})
        if isinstance(frame, pd.DataFrame)
        else frame
        for frame in images
    )
    tab = lazy.Tabularizer(
        {9: lazy.image.Pixels(size=2, n_channels=1)},
        n_columns=2,
        reducer=lazy.encoders.AdaptiveReducer(architecture="joint", n_steps=2),
    )
    model = lazy.make_pipeline(tab, backend()).fit(X_context, y_context)
    rows = model[0].context_rows_
    explanation = interp.explain(
        model,
        X,
        y,
        X_context.iloc[rows],
        np.asarray(y_context)[rows],
        method="loco",
    )
    # Each column, named x0 and x1, is set missing when it is left out.
    assert explanation.exact is False
    assert (np.abs(explanation.values) > 0).any(axis=(0, 1)).all()


def test_a_frozen_fit_keeps_the_columns_of_a_source_still_present(
    backend, images, monkeypatch
):
    # Pixels(size=2) averages each 2 by 2 patch into a column. Without a
    # patch, its pixels take their mean, so its column is the same in
    # every row; but the image is still present, so the column stays.
    X_context, y_context, X, y = images
    model = _tabularized(
        backend, n_columns=None, table="reduce", statistics=False
    ).fit(X_context, y_context)
    widths = []
    fit = type(model[-1]).fit

    def counted(self, X, *args, **kwargs):
        """The fake's fit, counting the columns that it is given."""
        widths.append(np.shape(X)[1])
        return fit(self, X, *args, **kwargs)

    monkeypatch.setattr(type(model[-1]), "fit", counted)
    explanation = _explain(
        model, images, method="loco", expand={"cutout": ("elements", 2)}
    )
    assert explanation.exact is False
    assert len(explanation.feature_names) == 5
    # Of the run of the patches and the number, before the column level's:
    # every coalition but the one without the number has every column.
    assert sorted(widths[:6]) == [4, *[5] * 5]


def _builds_up_from_shapleys_ends(model, data, **options):
    """A row's build-up, checked against the ends of its Shapley values."""
    X_context, y_context, X, y = data
    arguments = (model, X, y, X_context, y_context)
    explanation = interp.explain(*arguments, method="shapley", **options)
    built = interp.buildup(
        *arguments, row=2, explanation=explanation, **options
    )
    assert built.feature_names == explanation.feature_names
    assert built.levels == explanation.levels
    np.testing.assert_allclose(
        built.scores[:, 0], explanation.base_values[:, 2]
    )
    np.testing.assert_allclose(
        built.scores[:, -1], explanation.full_values[:, 2]
    )
    return built


def test_a_buildup_by_modality_adds_each_group_whole(backend, series):
    model = _three_items(backend).fit(*series[:2])
    groups = interp.groups_by(model, series[2])
    built = _builds_up_from_shapleys_ends(model, series, groups=groups)
    assert set(built.feature_names) == {"tabular", "image", "text", "time"}
    assert len(built.steps) == 5
    drawn = built.plot()
    plt.close(drawn.figure)
    assert "by modality group" in drawn.caption


def test_a_buildup_at_an_embedding_adds_its_dimensions(backend, images):
    model = _tabularized(
        backend, n_columns=3, table="reduce", statistics=False
    ).fit(*images[:2])
    built = _builds_up_from_shapleys_ends(
        model, images, at="tabularizer[*]", expand={"cutout": "embedding"}
    )
    assert built.feature_names == ("number", *CUTOUT)
    assert built.exact is True
    drawn = built.plot()
    plt.close(drawn.figure)
    assert "by column and embedding dimension of cutout" in drawn.caption


@pytest.mark.parametrize(
    "table", [{"remainder": "drop"}, {"table": "keep"}], ids=["drop", "keep"]
)
@pytest.mark.parametrize(
    ("reducer", "label"),
    [("pca", "pc 0"), ("pls", "pls 0"), ("random", "rp 0")],
)
def test_an_opened_reduced_column_is_labelled_by_its_reducer(
    images, reducer, label, table
):
    X_context, y_context, X, y = images
    tab = lazy.Tabularizer(
        {"cutout": lazy.image.Pixels(size=2, n_channels=1)},
        n_columns=2,
        reducer=reducer,
        **table,
    )
    model = lazy.make_pipeline(
        tab, standins.HistogramStandIn(n_estimators=2, progress=False)
    ).fit(X_context, y_context)
    explanation = interp.explain(
        model,
        X,
        y,
        method="permutation",
        at="tabularizer",
        y_grid=lazy.base.default_grid(
            float(y_context.min()), float(y_context.max())
        ),
        expand={"cutout": "components"},
    )
    drawn = lazy.plotting.plot_importance(explanation)
    plt.close(drawn.figure)
    labels = [t.get_text() for t in drawn.figure.axes[-1].get_yticklabels()]
    assert label in labels


def test_a_buildup_after_a_trained_reducer_adds_its_mixed_columns(
    backend, images, beaten
):
    reducer = lazy.encoders.AdaptiveReducer(architecture="joint", n_steps=2)
    model = _tabularized(backend, n_columns=2, reducer=reducer)
    model.fit(*images[:2])
    built = _builds_up_from_shapleys_ends(model, images, at="tabularizer")
    assert set(built.levels) == {"mixed"}
    drawn = built.plot()
    plt.close(drawn.figure)
    labels = [t.get_text() for t in drawn.axes[0].get_yticklabels()]
    assert all(label.endswith("(mixed)") for label in labels[1:])
    assert "by mixed reduced column" in drawn.caption


def test_a_frozen_coalition_drops_the_columns_its_absences_make_constant(
    backend, series, monkeypatch
):
    model = _three_items(backend, n_columns=4).fit(*series[:2])
    end = type(model.steps[-1][1])
    fit = end.fit

    def strict(self, X, y):
        # TabPFN fails on a table whose every column is constant.
        table = np.asarray(X, dtype=float)
        if len(table) > 1 and np.ptp(table, axis=0).max() == 0:
            raise ValueError("every column is constant")
        return fit(self, X, y)

    monkeypatch.setattr(end, "fit", strict)
    groups = interp.groups_by(model, series[2])
    explanation = interp.explain(
        *(model, series[2], series[3], *series[:2]),
        method="shapley",
        groups=groups,
        exact=False,
    )
    assert np.isfinite(explanation.values).all()


def _needs_targets(network, items, y, random_state):
    """A trainer that trains nothing, and fails without the targets."""
    assert y is not None and len(y) == len(items)


def test_refitting_a_stage_passes_the_targets_to_a_network_that_trains(
    backend, images
):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    cnn = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(16, 3))
    columns = {
        "cutout": lazy.encoders.Network(cnn, device="cpu", train=_needs_targets)
    }
    model = lazy.make_pipeline(lazy.Tabularizer(columns), backend())
    # The embedding of a column refits that column's encoder on the context.
    at = "tabularizer['cutout']"
    explanation = _explain(model.fit(*images[:2]), images, method="loco", at=at)
    assert explanation.stage == at


def _selecting(images, method):
    """The images beside a wider table, behind a Tabularizer that selects.

    The image's embedding of four columns and the table of four keep
    two of each by ``method``.
    """
    rng = np.random.default_rng(5)
    parts = list(images)
    for k in (0, 2):
        parts[k] = parts[k].assign(
            **{name: rng.normal(size=len(parts[k])) for name in ("p", "q", "r")}
        )
    tab = lazy.Tabularizer(
        {
            "cutout": lazy.Source(
                lazy.image.Pixels(size=2, n_channels=1),
                method=method,
                columns=2,
            )
        },
        n_columns=4,
        table=method,
        statistics=False,
    )
    return tab, parts


@pytest.mark.parametrize("method", ["corr", "qr", "leverage"])
@pytest.mark.parametrize("at", [None, "tabularizer", "tabularizer[*]"])
@pytest.mark.parametrize(
    "options",
    [
        {"method": "loco", "exact": True},
        {"method": "shapley", "exact": True},
        {"method": "gradient"},
    ],
    ids=["loco", "shapley", "gradient"],
)
def test_attributions_run_through_selected_sources_at_every_stage(
    backend, images, method, at, options
):
    tab, parts = _selecting(images, method)
    model = lazy.make_pipeline(tab, backend()).fit(*parts[:2])
    assert model[0].methods_ == {
        ("items", "cutout"): (method, 2),
        ("table", None): (method, 2),
    }
    explanation = _explain(model, parts, at=at, **options)
    assert np.isfinite(explanation.values).all()
    if at is None:
        assert set(explanation.feature_names) == {"cutout", *"pqr", "number"}
    if at == "tabularizer":
        # The embedding's columns are the cutout's, and each column of the
        # table selected is its own.
        table = model[0].selected_["table", None]
        assert set(explanation.feature_names) == {
            "cutout",
            *(name.removeprefix("remainder__") for name in table),
        }


def test_micro_batched_encoder_vjp_matches_single_pass_reference(
    backend, images, monkeypatch
):
    X_context, y_context, X, y = images
    X_sub, y_sub = X.iloc[:3], y[:3]
    pipe = _tabularized(
        lambda: backend(random_state=0), n_columns=3, statistics=False
    ).fit(X_context, y_context)
    pipe_two = _tabularized(
        lambda: backend(random_state=1), n_columns=3, statistics=False
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.EnsembleSizeWarning)
        ens = lazy.LazyEnsembleModel([pipe, pipe_two], pooling="linear").fit(
            X_context, y_context
        )

    image_leaf = _steps.Leaf(
        ("cutout",), np.zeros((2, 4, 4, 1)), None, per_column=False
    )
    series_leaf = _steps.Leaf(
        ("curve",), np.zeros((2, 10)), None, per_column=False
    )
    table_leaf = _steps.Leaf(("x",), np.zeros((2, 3)), None, per_column=True)
    assert interp._item_sub_batch([image_leaf, table_leaf]) == 4
    assert interp._item_sub_batch([series_leaf, table_leaf]) == 8
    assert interp._item_sub_batch([table_leaf]) is None

    encoder = pipe[0].encoders_["cutout"]
    orig_forward = encoder.forward
    call_sizes = []

    def spy_forward(items):
        call_sizes.append(len(items))
        return orig_forward(items)

    data_sub = (X_context, y_context, X_sub, y_sub)
    options = {
        "method": "integrated_gradients",
        "n_steps": 4,
        "metric": ["nll", "mean"],
    }
    for index, model in enumerate((pipe, ens)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", lazy.LazyWarning)
            monkeypatch.setattr(
                interp, "_item_sub_batch", lambda _leaves, **_kw: None
            )
            ref = _explain(model, data_sub, **options)
            call_sizes.clear()
            if index == 0:
                monkeypatch.setattr(encoder, "forward", spy_forward)
            monkeypatch.setattr(
                interp, "_item_sub_batch", lambda _leaves, **_kw: 2
            )
            batched = _explain(model, data_sub, **options)
            if index == 0:
                monkeypatch.setattr(encoder, "forward", orig_forward)
                # Initial entry checks context rows (size 3); subsequent loop
                # micro-batches path points (15 forward, 12 backward non-
                # baseline) in sizes <= 2.
                path_calls = call_sizes[1:]
                assert len(path_calls) >= 14
                assert max(path_calls) <= 2
        np.testing.assert_allclose(
            batched.values, ref.values, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            batched.item_values["cutout"],
            ref.item_values["cutout"],
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            batched.full_values, ref.full_values, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            batched.base_values, ref.base_values, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            batched.draws, ref.draws, rtol=1e-5, atol=1e-6
        )


def test_categorical_remainder_gradient_error_explains_discrete_barrier(
    backend, images
):
    X_context, y_context, X, y = images
    kinds = pd.Categorical(
        np.array(["a", "b", "c"])[np.arange(len(X_context) + len(X)) % 3]
    )
    X_cat_ctx = X_context.assign(kind=kinds[: len(X_context)])
    X_cat = X.assign(kind=kinds[len(X_context) :])
    passthrough = _tabularized(
        lambda: backend(random_state=0), table="reduce"
    ).fit(X_cat_ctx, y_context)
    with pytest.raises(
        ValueError,
        match=(
            r"(?s)pass through 'tabularizer' unchanged"
            r".*remainder=.*n_columns="
        ),
    ):
        interp.explain(
            passthrough, X_cat, y, X_cat_ctx, y_context, method="gradient"
        )
    reduced = _tabularized(
        lambda: backend(random_state=0), n_columns=3, table="reduce"
    ).fit(X_cat_ctx, y_context)
    with pytest.raises(
        ValueError,
        match=r"(?s)categorical_encoder.*at='tabularizer'.*remainder=",
    ):
        interp.explain(
            reduced, X_cat, y, X_cat_ctx, y_context, method="gradient"
        )
    after = interp.explain(
        reduced,
        X_cat,
        y,
        X_cat_ctx,
        y_context,
        method="gradient",
        at="tabularizer",
    )
    assert "cutout" in after.feature_names


def _multichannel_light_curve_data(layout: str):
    """Builds a 3-channel light curve table where channel 0 drives ``y``."""
    rng = np.random.default_rng(17)
    n = N_CONTEXT + N_ROWS
    curves = rng.normal(size=(n, 16, 3))
    y = 2.0 * curves[:, :, 0].mean(axis=1) + 0.05 * rng.normal(size=n)
    mag = rng.normal(size=n)
    noise = rng.normal(size=n)
    if layout == "array":
        X = pd.DataFrame(
            {
                "lc": [curves[i] for i in range(n)],
                "mag": mag,
                "noise": noise,
            }
        )
    else:
        X = pd.DataFrame(
            {
                "g": [curves[i, :, 0] for i in range(n)],
                "r": [curves[i, :, 1] for i in range(n)],
                "i": [curves[i, :, 2] for i in range(n)],
                "mag": mag,
                "noise": noise,
            }
        )
    return X[:N_CONTEXT], y[:N_CONTEXT], X[N_CONTEXT:], y[N_CONTEXT:]


@pytest.mark.parametrize("layout", ["array", "tuple"])
@pytest.mark.parametrize("reducer", ["pca", "pls"])
def test_grouped_light_curve_keeps_group_through_reduction_and_removal(
    backend, layout, reducer
):
    data = _multichannel_light_curve_data(layout)
    X_ctx, y_ctx, X, _ = data
    key = "lc" if layout == "array" else ("g", "r", "i")
    members = ("lc",) if layout == "array" else ("g", "r", "i")
    prefix = "lc" if layout == "array" else "g+r+i"

    preview = lazy.infer_schema(
        X_ctx, columns={key: "time_cross_channel"}, remainder="passthrough"
    )
    for member in members:
        assert preview[member].role == "time"
        assert preview[member].declared is True
        assert preview[member].encoder == "time_cross_channel"

    tab = lazy.Tabularizer(
        {key: lazy.Source("time_cross_channel", statistics=True)},
        n_columns=6,
        reducer=reducer,
        table="keep",
    )
    model = lazy.make_pipeline(tab, backend()).fit(X_ctx, y_ctx)
    fitted = model[0]
    names = tuple(str(name) for name in fitted.get_feature_names_out())
    lc_outs = tuple(name for name in names if name.startswith(f"{prefix}__"))
    assert any(name.startswith(f"{prefix}__statistics__") for name in lc_outs)
    for member in members:
        assert fitted.schema_.output_columns_for(member) == lc_outs
    assert ("items", key) in fitted.methods_
    assert ("statistics", key) in fitted.methods_

    groups = interp.groups_by(model, X)
    assert groups["time"] == list(members)
    assert set(groups["tabular"]) == {"mag", "noise"}
    by_enc = interp.groups_by(model, X, by="encoder")
    enc_key = next(k for k in by_enc if k.startswith("time:"))
    assert by_enc[enc_key] == list(members)

    for exact in (False, True):
        loco = _explain(model, data, method="loco", exact=exact, groups=groups)
        assert set(loco.feature_names) == {"time", "tabular"}
        assert np.isfinite(loco.values).all()
    _builds_up_from_shapleys_ends(model, data, groups=groups)


@pytest.mark.parametrize("layout", ["array", "tuple"])
def test_grouped_multichannel_light_curve_gradients_and_ig_completeness(
    backend, layout
):
    data = _multichannel_light_curve_data(layout)
    X_ctx, y_ctx, _, _ = data
    key = "lc" if layout == "array" else ("g", "r", "i")
    members = ("lc",) if layout == "array" else ("g", "r", "i")

    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {key: lazy.Source("time_cross_channel", statistics=True)},
            n_columns=6,
            reducer="pca",
            table="keep",
        ),
        backend(),
    ).fit(X_ctx, y_ctx)

    # CrossChannel detaches argmax for xcorr_lag and sign-flips xcorr_peak, so
    # path completeness does not hold; verify finite non-zero attributions and
    # per-channel sum identities instead.
    ig = _explain(model, data, method="integrated_gradients", n_steps=32)
    assert ig.barriers == ()
    assert np.isfinite(ig.values).all()
    assert np.abs(ig.values).sum() > 0
    if layout == "array":
        assert ig.item_values["lc"].shape == (1, N_ROWS, 16, 3)
        lc_idx = ig.feature_names.index("lc")
        np.testing.assert_allclose(
            ig.item_values["lc"].sum(axis=(2, 3)), ig.values[..., lc_idx]
        )
    else:
        for member in members:
            assert ig.item_values[member].shape == (1, N_ROWS, 16)
            m_idx = ig.feature_names.index(member)
            np.testing.assert_allclose(
                ig.item_values[member].sum(axis=2), ig.values[..., m_idx]
            )

    stat_model = lazy.make_pipeline(
        lazy.Tabularizer(
            {key: "time_statistics"}, n_columns=6, reducer="pca", table="keep"
        ),
        backend(),
    ).fit(X_ctx, y_ctx)
    _integrated(stat_model, data)

    custom_groups = {"photometry": [*members, "mag"], "other": ["noise"]}
    plain_grad = _explain(model, data, method="gradient")
    grouped_grad = _explain(
        model, data, method="gradient", groups=custom_groups
    )
    photo_indices = [
        plain_grad.feature_names.index(col) for col in (*members, "mag")
    ]
    np.testing.assert_allclose(
        grouped_grad.values[
            ..., grouped_grad.feature_names.index("photometry")
        ],
        plain_grad.values[..., photo_indices].sum(axis=-1),
        atol=1e-12,
    )


def test_grouped_light_curve_uses_joined_source_name_across_stages(backend):
    data = _multichannel_light_curve_data("tuple")
    X_ctx, y_ctx, _, _ = data
    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {
                ("g", "r", "i"): lazy.Source(
                    "time_cross_channel", statistics=True
                )
            },
            n_columns=6,
            reducer="pca",
            table="keep",
        ),
        backend(),
    ).fit(X_ctx, y_ctx)

    for method in ("loco", "gradient"):
        input_exp = _explain(
            model,
            data,
            method=method,
            exact=False if method == "loco" else None,
        )
        assert np.isfinite(input_exp.values).all()
        if method == "loco":
            assert input_exp.feature_names == ("g+r+i", "mag", "noise")
            assert input_exp.sources == ("g+r+i", "mag", "noise")
        else:
            assert input_exp.feature_names == ("g", "r", "i", "mag", "noise")
            assert input_exp.sources == ("g", "r", "i", "mag", "noise")

    for stage in (
        "tabularizer",
        "tabularizer[('g', 'r', 'i')]",
        "tabularizer[*]",
    ):
        staged_loco = _explain(model, data, method="loco", at=stage)
        assert np.isfinite(staged_loco.values).all()
        assert "('g', 'r', 'i')" not in staged_loco.sources
        assert "g+r+i" in staged_loco.sources
        staged_grad = _explain(model, data, method="gradient", at=stage)
        assert np.isfinite(staged_grad.values).all()
        assert "('g', 'r', 'i')" not in staged_grad.sources
        assert "g+r+i" in staged_grad.sources


def test_grouped_light_curve_refuses_element_expansion(backend):
    data = _multichannel_light_curve_data("tuple")
    X_ctx, y_ctx, _, _ = data
    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {
                ("g", "r", "i"): lazy.Source(
                    "time_cross_channel", statistics=True
                )
            },
            n_columns=6,
            reducer="pca",
            table="keep",
        ),
        backend(),
    ).fit(X_ctx, y_ctx)
    with pytest.raises(ValueError, match="elements"):
        _explain(model, data, method="gradient", expand={"g": "elements"})


@pytest.mark.parametrize("method", ["loco", "shapley"])
@pytest.mark.parametrize("n_columns", [6, None])
def test_default_removal_merges_grouped_light_curve_into_one_feature(
    backend, method, n_columns
):
    data = _multichannel_light_curve_data("tuple")
    X_ctx, y_ctx, X, y = data
    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {
                ("g", "r", "i"): lazy.Source(
                    "time_cross_channel", statistics=True
                )
            },
            n_columns=n_columns,
            reducer="pca",
            table="keep",
        ),
        backend(),
    ).fit(X_ctx, y_ctx)
    kwargs = {"n_permutations": 4} if method == "shapley" else {}
    default_exp = interp.explain(
        model, X, y, X_ctx, y_ctx, method=method, **kwargs
    )
    explicit_exp = interp.explain(
        model,
        X,
        y,
        X_ctx,
        y_ctx,
        method=method,
        groups={"g+r+i": ["g", "r", "i"]},
        **kwargs,
    )
    assert default_exp.feature_names == ("g+r+i", "mag", "noise")
    assert default_exp.sources == ("g+r+i", "mag", "noise")
    assert np.isfinite(default_exp.values).all()
    assert default_exp.columns is None
    np.testing.assert_allclose(default_exp.values, explicit_exp.values)

    with pytest.raises(ValueError, match="exact=False cannot split"):
        interp.explain(
            model,
            X,
            y,
            X_ctx,
            y_ctx,
            method=method,
            groups={"pair": ["g", "r"], "other": ["i", "mag", "noise"]},
            **kwargs,
        )

    exact_exp = interp.explain(
        model, X, y, X_ctx, y_ctx, method=method, exact=True, **kwargs
    )
    assert exact_exp.feature_names == ("g", "r", "i", "mag", "noise")
    assert np.isfinite(exact_exp.values).all()


def test_grouped_removal_separates_embedding_and_statistics_origins(backend):
    rng = np.random.default_rng(18)
    n = N_CONTEXT + N_ROWS
    X = pd.DataFrame(
        {
            "lc": [rng.normal(size=(16, 3)) for _ in range(n)],
            "spec": [rng.uniform(0.5, 2.0, size=32) for _ in range(n)],
            "mag": rng.normal(size=n),
        }
    )
    y = np.array([c[:, 0].mean() for c in X["lc"]]) + 0.05 * rng.normal(size=n)
    data = (X[:N_CONTEXT], y[:N_CONTEXT], X[N_CONTEXT:], y[N_CONTEXT:])
    tab = lazy.Tabularizer(
        {
            "lc": lazy.Source("time_power_spectrum", statistics=True),
            "spec": "spectrum_statistics",
        },
        n_columns=6,
        table="keep",
    )
    model = lazy.make_pipeline(tab, backend()).fit(*data[:2])
    fitted = model[0]
    origins = set(fitted.origins_)
    assert ("items", "lc") in origins
    assert ("statistics", "lc") in origins

    whole = _explain(model, data, method="loco", at="tabularizer")
    assert "lc" in whole.feature_names
    assert np.isfinite(whole.values).all()

    split_groups = {
        "lc_embed": [
            name
            for name, origin in zip(
                fitted.get_feature_names_out(), fitted.origins_, strict=True
            )
            if origin == ("items", "lc")
        ],
        "lc_stats": [
            name
            for name, origin in zip(
                fitted.get_feature_names_out(), fitted.origins_, strict=True
            )
            if origin == ("statistics", "lc")
        ],
    }
    split_groups = {k: v for k, v in split_groups.items() if v}
    assert set(split_groups) == {"lc_embed", "lc_stats"}
    transformed_ctx = fitted.transform(data[0])
    transformed_q = fitted.transform(data[2])
    split_groups["other"] = [
        col
        for col in transformed_ctx.columns
        if col not in split_groups["lc_embed"]
        and col not in split_groups["lc_stats"]
    ]
    split_exp = interp.explain(
        model[-1],
        transformed_q,
        data[3],
        transformed_ctx,
        data[1],
        method="loco",
        groups=split_groups,
    )
    assert set(split_exp.feature_names) == {"lc_embed", "lc_stats", "other"}
    assert np.isfinite(split_exp.values).all()


@pytest.mark.filterwarnings("ignore:.*unobserved channel:lazy.LazyWarning")
@pytest.mark.filterwarnings("ignore:.*a barrier to gradients:lazy.LazyWarning")
@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
def test_masked_light_curves_stay_finite_in_removal_and_gradient(backend):
    rng = np.random.default_rng(19)
    n = N_CONTEXT + N_ROWS
    curves = rng.normal(size=(n, 16, 2))
    curves[:, 4, 0] = np.nan
    curves[N_CONTEXT, :, 1] = np.nan
    y = np.nanmean(curves[:, :, 0], axis=1) + 0.05 * rng.normal(size=n)
    X_arr = pd.DataFrame(
        {"lc": [curves[i] for i in range(n)], "mag": rng.normal(size=n)}
    )
    data_arr = (
        X_arr[:N_CONTEXT],
        y[:N_CONTEXT],
        X_arr[N_CONTEXT:],
        y[N_CONTEXT:],
    )
    model_arr = lazy.make_pipeline(
        lazy.Tabularizer({"lc": "time_statistics"}, n_columns=4, table="keep"),
        backend(),
    ).fit(*data_arr[:2])
    assert np.isfinite(
        _explain(model_arr, data_arr, method="loco").values
    ).all()
    grad_arr = _explain(model_arr, data_arr, method="gradient")
    assert np.isfinite(grad_arr.values).all()
    assert grad_arr.barriers

    # Tuple-grouped reduced time group supports exact=True ungrouped removal
    # and rejects ungrouped exact=False splitting across features.
    X_tup = pd.DataFrame(
        {
            "g": [curves[i, :, 0] for i in range(n)],
            "r": [curves[i, :, 1] for i in range(n)],
            "mag": X_arr["mag"].to_numpy(),
        }
    )
    data_tup = (
        X_tup[:N_CONTEXT],
        y[:N_CONTEXT],
        X_tup[N_CONTEXT:],
        y[N_CONTEXT:],
    )
    model_tup = lazy.make_pipeline(
        lazy.Tabularizer(
            {("g", "r"): "time_statistics"}, n_columns=4, table="keep"
        ),
        backend(),
    ).fit(*data_tup[:2])
    default_tup = _explain(model_tup, data_tup, method="loco", exact=False)
    assert default_tup.feature_names == ("g+r", "mag")
    assert np.isfinite(default_tup.values).all()
    with pytest.raises(ValueError, match="exact=False cannot split grouped"):
        _explain(
            model_tup,
            data_tup,
            method="loco",
            exact=False,
            groups={"first": ["g"]},
        )
    loco_tup = _explain(model_tup, data_tup, method="loco", exact=True)
    assert np.isfinite(loco_tup.values).all()
    grouped_tup = _explain(
        model_tup,
        data_tup,
        method="loco",
        exact=False,
        groups=interp.groups_by(model_tup, data_tup[2]),
    )
    assert np.isfinite(grouped_tup.values).all()


def test_network_interpolate_keeps_masked_positions_at_zero_gradient(backend):
    rng = np.random.default_rng(19)
    n = N_CONTEXT + N_ROWS
    torch.manual_seed(0)
    spectra = rng.uniform(0.5, 2.0, size=(n, 16))
    spectra[:, 5] = np.nan
    lc2 = rng.normal(size=(n, 16, 2))
    lc2[:, 7, 0] = np.nan
    X_net = pd.DataFrame(
        {
            "spec": [spectra[i] for i in range(n)],
            "lc": [lc2[i] for i in range(n)],
        }
    )
    y_net = np.nanmean(spectra, axis=1) + np.nanmean(lc2[:, :, 0], axis=1)
    data_net = (
        X_net[:N_CONTEXT],
        y_net[:N_CONTEXT],
        X_net[N_CONTEXT:],
        y_net[N_CONTEXT:],
    )
    spec_net = torch.nn.Sequential(torch.nn.Linear(16, 2))
    lc_net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(32, 2))
    model_net = lazy.make_pipeline(
        lazy.Tabularizer(
            {
                "spec": lazy.encoders.Network(
                    spec_net,
                    modality="spectrum",
                    missing="interpolate",
                    device="cpu",
                ),
                "lc": lazy.encoders.Network(
                    lc_net,
                    modality="time",
                    missing="interpolate",
                    device="cpu",
                ),
            },
            n_columns=None,
            statistics=False,
        ),
        backend(),
    ).fit(*data_net[:2])
    for method in ("gradient", "integrated_gradients"):
        kwargs = {"method": method}
        if method == "integrated_gradients":
            kwargs["n_steps"] = 16
        exp = _explain(model_net, data_net, **kwargs)
        spec_vals = exp.item_values["spec"]
        lc_vals = exp.item_values["lc"]
        assert np.isfinite(spec_vals).all() and np.isfinite(lc_vals).all()
        assert (spec_vals[:, :, 5] == 0.0).all()
        assert (lc_vals[:, :, 7, 0] == 0.0).all()
        assert np.abs(spec_vals[:, :, 4]).sum() > 0.0
        assert np.abs(lc_vals[:, :, 6, 0]).sum() > 0.0


@pytest.mark.filterwarnings("ignore:.*unobserved channel:lazy.LazyWarning")
@pytest.mark.filterwarnings("ignore:.*a barrier to gradients:lazy.LazyWarning")
@pytest.mark.filterwarnings(
    "ignore:.*smooths the model's ranks:lazy.LazyWarning"
)
def test_reordering_query_columns_preserves_predictions_and_attributions(
    backend,
):
    rng = np.random.default_rng(20)
    n = N_CONTEXT + N_ROWS
    curves = rng.normal(size=(n, 16, 3))
    spectra = rng.uniform(0.5, 2.0, size=(n, 32))
    mag = rng.normal(size=n)
    y = curves[:, :, 0].mean(axis=1) + 0.05 * rng.normal(size=n)
    X = pd.DataFrame(
        {
            "g": [curves[i, :, 0] for i in range(n)],
            "r": [curves[i, :, 1] for i in range(n)],
            "i": [curves[i, :, 2] for i in range(n)],
            "spec": [spectra[i] for i in range(n)],
            "mag": mag,
        }
    )
    X_ctx, y_ctx, X_q, y_q = (
        X[:N_CONTEXT],
        y[:N_CONTEXT],
        X[N_CONTEXT:],
        y[N_CONTEXT:],
    )
    tab = lazy.Tabularizer(
        {("g", "r", "i"): "time_statistics", "spec": "spectrum_statistics"},
        n_columns=None,
        statistics=False,
    )
    model = lazy.make_pipeline(tab, backend()).fit(X_ctx, y_ctx)
    perm = ["mag", "spec", "i", "r", "g"]
    pd.testing.assert_frame_equal(
        model[0].transform(X_q[perm]), model[0].transform(X_q)
    )
    np.testing.assert_allclose(
        model.predict_distribution(X_q[perm]).mean(),
        model.predict_distribution(X_q).mean(),
    )
    loco_orig = interp.explain(model, X_q, y_q, X_ctx, y_ctx, method="loco")
    loco_perm = interp.explain(
        model, X_q[perm], y_q, X_ctx[perm], y_ctx, method="loco"
    )
    assert set(loco_orig.feature_names) == set(loco_perm.feature_names)
    for col in loco_orig.feature_names:
        np.testing.assert_allclose(
            loco_perm.values[..., loco_perm.feature_names.index(col)],
            loco_orig.values[..., loco_orig.feature_names.index(col)],
        )
    grad_orig = interp.explain(model, X_q, y_q, X_ctx, y_ctx, method="gradient")
    grad_perm = interp.explain(
        model, X_q[perm], y_q, X_ctx[perm], y_ctx, method="gradient"
    )
    for band in ("g", "r", "i"):
        np.testing.assert_allclose(
            grad_perm.item_values[band], grad_orig.item_values[band]
        )


@pytest.mark.filterwarnings(
    "ignore:.*smooths the model's ranks:lazy.LazyWarning"
)
def test_swapping_multichannel_axes_permutes_item_values(backend):
    rng = np.random.default_rng(20)
    n = N_CONTEXT + N_ROWS
    curves = rng.normal(size=(n, 16, 3))
    mag = rng.normal(size=n)
    y = curves[:, :, 0].mean(axis=1) + 0.05 * rng.normal(size=n)
    y_ctx, y_q = y[:N_CONTEXT], y[N_CONTEXT:]
    swapped_order = [2, 0, 1]
    X_swap = pd.DataFrame({"lc": [curves[i] for i in range(n)], "mag": mag})
    X_swapped = pd.DataFrame(
        {"lc": [curves[i][:, swapped_order] for i in range(n)], "mag": mag}
    )
    swap_model = lazy.make_pipeline(
        lazy.Tabularizer({"lc": "time_statistics"}, n_columns=None), backend()
    ).fit(X_swap[:N_CONTEXT], y_ctx)
    swapped_model = lazy.make_pipeline(
        lazy.Tabularizer({"lc": "time_statistics"}, n_columns=None), backend()
    ).fit(X_swapped[:N_CONTEXT], y_ctx)
    g_base = interp.explain(
        swap_model,
        X_swap[N_CONTEXT:],
        y_q,
        X_swap[:N_CONTEXT],
        y_ctx,
        method="gradient",
    )
    g_swap = interp.explain(
        swapped_model,
        X_swapped[N_CONTEXT:],
        y_q,
        X_swapped[:N_CONTEXT],
        y_ctx,
        method="gradient",
    )
    np.testing.assert_allclose(
        g_swap.item_values["lc"],
        g_base.item_values["lc"][..., swapped_order],
        atol=1e-6,
    )


def test_spectrum_statistics_masked_bins_keep_original_grid_positions():
    base_spec = np.ones(64, dtype=np.float64)
    base_spec[45] = 10.0
    nan_spec = base_spec.copy()
    nan_spec[:16] = np.nan
    inf_spec = base_spec.copy()
    inf_spec[:16] = np.inf
    enc = lazy.spectrum.Statistics().fit([base_spec])
    names = list(enc.get_feature_names_out())
    peak_col = names.index("spectrum_statistics_peak0_position")
    feats = enc.transform([base_spec, nan_spec, inf_spec])
    np.testing.assert_allclose(feats[:, peak_col], 45.0 / 63.0)
    np.testing.assert_array_equal(feats[1], feats[2])


def test_unnamed_array_tuple_group_works_at_embedding_star_stage(backend):
    rng = np.random.default_rng(27)
    n = N_CONTEXT + N_ROWS
    arr = np.empty((n, 3), dtype=object)
    for i in range(n):
        arr[i, 0] = rng.normal(size=16)
        arr[i, 1] = rng.normal(size=16)
        arr[i, 2] = rng.uniform(0.5, 2.0, size=24)
    y = np.array([arr[i, 0].mean() for i in range(n)]) + 0.05 * rng.normal(
        size=n
    )
    data = (arr[:N_CONTEXT], y[:N_CONTEXT], arr[N_CONTEXT:], y[N_CONTEXT:])
    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {(0, 1): "time_statistics", 2: "spectrum_statistics"},
            n_columns=6,
            table="keep",
        ),
        backend(),
    ).fit(*data[:2])
    grad = _explain(model, data, method="gradient", at="tabularizer[*]")
    assert np.isfinite(grad.values).all()
    loco_exact = _explain(
        model, data, method="loco", exact=True, at="tabularizer[*]"
    )
    assert np.isfinite(loco_exact.values).all()
    groups = {"time": ["x0", "x1"], "spec": ["x2"]}
    loco_frozen = _explain(
        model, data, method="loco", exact=False, groups=groups
    )
    assert np.isfinite(loco_frozen.values).all()


def test_grouped_image_preserves_group_across_removal_gradients_and_crops(
    backend, monkeypatch
):
    rng = np.random.default_rng(28)
    n = N_CONTEXT + N_ROWS
    imgs = rng.uniform(size=(n, 4, 6, 2))
    X = pd.DataFrame(
        {
            "u": [imgs[i, :, :, 0] for i in range(n)],
            "g": [imgs[i, :, :, 1] for i in range(n)],
            "mag": rng.normal(size=n),
        }
    )
    y = imgs[:, :, :, 0].mean(axis=(1, 2)) + 0.05 * rng.normal(size=n)
    data = (X[:N_CONTEXT], y[:N_CONTEXT], X[N_CONTEXT:], y[N_CONTEXT:])
    monkeypatch.setattr(
        lazy.image.Pixels,
        "_crop",
        lambda self, shape: ((1, shape[0] - 1), (1, shape[1] - 1)),
    )
    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {("u", "g"): lazy.image.Pixels(size=2)},
            n_columns=4,
            statistics=False,
            table="keep",
        ),
        backend(),
    ).fit(*data[:2])
    default_loco = _explain(model, data, method="loco", exact=False)
    assert default_loco.feature_names == ("u+g", "mag")
    assert default_loco.sources == ("u+g", "mag")
    assert np.isfinite(default_loco.values).all()
    default_shapley = _explain(
        model, data, method="shapley", exact=False, n_permutations=4
    )
    assert default_shapley.feature_names == ("u+g", "mag")
    assert np.isfinite(default_shapley.values).all()
    with pytest.raises(ValueError, match="exact=False cannot split grouped"):
        _explain(model, data, method="loco", exact=False, groups={"u_g": ["u"]})
    exact_loco = _explain(model, data, method="loco", exact=True)
    assert exact_loco.feature_names == ("u", "g", "mag")
    assert np.isfinite(exact_loco.values).all()
    assert np.isfinite(
        _explain(
            model,
            data,
            method="loco",
            exact=False,
            groups=interp.groups_by(model, data[2]),
        ).values
    ).all()
    grad = _explain(model, data, method="gradient")
    assert grad.item_values["u"].shape == (1, N_ROWS, 4, 6)
    assert grad.item_values["g"].shape == (1, N_ROWS, 4, 6)
    assert grad.crops == {"u": ((1, 3), (1, 5)), "g": ((1, 3), (1, 5))}


@pytest.mark.filterwarnings("ignore::lazy.EnsembleSizeWarning")
def test_ensemble_apart_separates_grouped_and_single_image_leaves(backend):
    rng = np.random.default_rng(29)
    n = N_CONTEXT + N_ROWS
    imgs = rng.uniform(size=(n, 4, 6, 2))
    X = pd.DataFrame(
        {
            "u": [imgs[i, :, :, 0] for i in range(n)],
            "g": [imgs[i, :, :, 1] for i in range(n)],
        }
    )
    y = imgs[:, :, :, 0].mean(axis=(1, 2)) + 0.05 * rng.normal(size=n)
    data = (X[:N_CONTEXT], y[:N_CONTEXT], X[N_CONTEXT:], y[N_CONTEXT:])
    member_grouped = lazy.make_pipeline(
        lazy.Tabularizer(
            {("u", "g"): lazy.image.Pixels(size=2)},
            n_columns=None,
            statistics=False,
        ),
        backend(),
    ).fit(*data[:2])
    member_single = lazy.make_pipeline(
        lazy.Tabularizer(
            {
                "u": lazy.image.Pixels(size=2),
                "g": lazy.image.Pixels(size=2),
            },
            n_columns=None,
            statistics=False,
        ),
        backend(),
    ).fit(*data[:2])
    ens = lazy.LazyEnsembleModel(
        [member_grouped, member_single], pooling="linear"
    ).fit(*data[:2])
    grad = _explain(ens, data, method="gradient")
    assert np.isfinite(grad.values).all()
    u_keys = [key for key in grad.item_values if key.endswith("__u")]
    assert len(u_keys) == 2
    assert {grad.item_values[key].shape for key in u_keys} == {
        (1, N_ROWS, 4, 6),
        (1, N_ROWS, 4, 6, 1),
    }


def test_literal_multiindex_tuple_column_in_groups_by_and_gradient(backend):
    rng = np.random.default_rng(30)
    n = N_CONTEXT + N_ROWS
    cols = pd.MultiIndex.from_tuples([("obs", "g"), ("meta", "mag")])
    X = pd.DataFrame(
        {
            ("obs", "g"): [rng.normal(size=12) for _ in range(n)],
            ("meta", "mag"): rng.normal(size=n),
        },
        columns=cols,
    )
    y = np.array([c.mean() for c in X[("obs", "g")]]) + 0.05 * rng.normal(
        size=n
    )
    data = (X[:N_CONTEXT], y[:N_CONTEXT], X[N_CONTEXT:], y[N_CONTEXT:])
    pipe = lazy.make_pipeline(
        lazy.Tabularizer(
            {("obs", "g"): "time_statistics"},
            n_columns=None,
            statistics=False,
            table="keep",
        ),
        backend(),
    )
    unfitted_groups = interp.groups_by(pipe, data[2])
    assert unfitted_groups == {
        "time": ["('obs', 'g')"],
        "tabular": ["('meta', 'mag')"],
    }
    pipe.fit(*data[:2])
    fitted_groups = interp.groups_by(pipe, data[2])
    assert fitted_groups == {
        "time": ["('obs', 'g')"],
        "tabular": ["('meta', 'mag')"],
    }
    grad = _explain(pipe, data, method="gradient")
    assert "('obs', 'g')" in grad.item_values
    assert np.isfinite(grad.values).all()


def test_permutation_shuffles_grouped_light_curve_members_together(backend):
    rng = np.random.default_rng(31)
    n = N_CONTEXT + N_ROWS
    lengths = [12 if i % 2 == 0 else 16 for i in range(n)]
    curves = [rng.normal(size=(length, 3)) for length in lengths]
    X = pd.DataFrame(
        {
            "g": [c[:, 0] for c in curves],
            "r": [c[:, 1] for c in curves],
            "i": [c[:, 2] for c in curves],
            "mag": rng.normal(size=n),
            "noise": rng.normal(size=n),
        }
    )
    y = np.array([c[:, 0].mean() for c in curves]) + 0.05 * rng.normal(size=n)
    data = (X[:N_CONTEXT], y[:N_CONTEXT], X[N_CONTEXT:], y[N_CONTEXT:])
    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {("g", "r", "i"): "time_cross_channel"},
            n_columns=6,
            statistics=False,
            table="keep",
        ),
        backend(),
    ).fit(*data[:2])
    perm = _explain(model, data, method="permutation", n_repeats=3)
    assert perm.feature_names == ("g+r+i", "mag", "noise")
    assert perm.sources == ("g+r+i", "mag", "noise")
    assert perm.columns is None
    assert np.isfinite(perm.values).all()


def _integer_time_data(seed, cols, *, layout="single", explicit_index=False):
    rng = np.random.default_rng(seed)
    n = N_CONTEXT + N_ROWS
    series = [rng.normal(size=(16, 2)) for _ in range(n)]
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = x1 + 0.1 * rng.normal(size=n)
    if layout == "grouped":
        df = pd.DataFrame(
            {
                cols[0]: [s[:, 0] for s in series],
                cols[1]: [s[:, 1] for s in series],
                cols[2]: x2,
            }
        )
    elif layout == "two_items":
        df = pd.DataFrame(
            {
                cols[0]: [s[:, 0] for s in series],
                cols[1]: series,
                cols[2]: x2,
            }
        )
    else:
        df = pd.DataFrame({cols[0]: series, cols[1]: x1, cols[2]: x2})
    if explicit_index:
        df.columns = pd.Index(cols)
    return df[:N_CONTEXT], y[:N_CONTEXT], df[N_CONTEXT:], y[N_CONTEXT:]


def _as_string_data(data):
    x_ctx, y_ctx, x_q, y_q = data
    return (
        x_ctx.rename(columns=str),
        y_ctx,
        x_q.rename(columns=str),
        y_q,
    )


def _feature_name_warnings(caught):
    return [
        str(w.message)
        for w in caught
        if "fitted without feature names" in str(w.message)
        or "has feature names" in str(w.message)
    ]


def _assert_matches_string_explanation(int_exp, str_exp):
    assert int_exp.feature_names == str_exp.feature_names
    assert int_exp.sources == str_exp.sources
    np.testing.assert_allclose(
        int_exp.values, str_exp.values, atol=1e-12, rtol=1e-12
    )


def test_explain_matches_string_columns_on_integer_labeled_dataframes(backend):
    data = _integer_time_data(41, [10, 20, 30], explicit_index=True)
    str_data = _as_string_data(data)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = lazy.make_pipeline(
            lazy.Tabularizer({10: "time_cross_channel"}, n_columns=4),
            backend(),
        ).fit(*data[:2])
        str_model = lazy.make_pipeline(
            lazy.Tabularizer({"10": "time_cross_channel"}, n_columns=4),
            backend(),
        ).fit(*str_data[:2])
        cases = (
            {"method": "loco", "exact": False},
            {"method": "loco", "exact": True},
            {"method": "shapley", "exact": False, "n_permutations": 4},
            {"method": "permutation", "n_repeats": 2},
            {"method": "gradient"},
            {"method": "loco", "exact": True, "at": "tabularizer"},
            {"method": "loco", "exact": True, "at": "tabularizer[*]"},
            {"method": "permutation", "n_repeats": 2, "at": "tabularizer[*]"},
            {"method": "gradient", "at": "tabularizer[*]"},
            {"method": "loco", "exact": True, "at": "tabularizer[10]"},
            {"method": "permutation", "n_repeats": 2, "at": "tabularizer[10]"},
            {"method": "gradient", "at": "tabularizer[10]"},
            {
                "method": "loco",
                "exact": True,
                "at": "tabularizer[*]",
                "expand": {"10": "embedding"},
            },
        )
        for kw in cases:
            str_kw = (
                {**kw, "at": kw["at"].replace("[10]", "['10']")}
                if "at" in kw
                else kw
            )
            _assert_matches_string_explanation(
                _explain(model, data, **kw),
                _explain(str_model, str_data, **str_kw),
            )
    assert not _feature_name_warnings(caught)


def test_explain_preserves_noncontiguous_and_reordered_integer_column_labels(
    backend,
):
    for cols in ([10, 20, 30], [1, 0, 2]):
        data = _integer_time_data(42 + cols[0], cols)
        str_data = _as_string_data(data)
        item_col = cols[0]
        expected_names = tuple(str(c) for c in cols)
        model = lazy.make_pipeline(
            lazy.Tabularizer({item_col: "time_cross_channel"}, n_columns=4),
            backend(),
        ).fit(*data[:2])
        str_model = lazy.make_pipeline(
            lazy.Tabularizer(
                {str(item_col): "time_cross_channel"}, n_columns=4
            ),
            backend(),
        ).fit(*str_data[:2])
        for kw in (
            {"method": "loco", "exact": False},
            {"method": "loco", "exact": True},
            {"method": "permutation", "n_repeats": 2},
            {"method": "gradient"},
            {"method": "loco", "exact": True, "at": "tabularizer[*]"},
            {"method": "permutation", "n_repeats": 2, "at": "tabularizer[*]"},
            {"method": "gradient", "at": "tabularizer[*]"},
        ):
            int_exp = _explain(model, data, **kw)
            str_exp = _explain(str_model, str_data, **kw)
            assert int_exp.feature_names == expected_names
            _assert_matches_string_explanation(int_exp, str_exp)


def test_unfitted_pipelines_and_partial_stages_match_string_labels(backend):
    data = _integer_time_data(43, [10, 20, 30], explicit_index=True)
    str_data = _as_string_data(data)
    unfitted_int = lazy.make_pipeline(
        lazy.Tabularizer({10: "time_cross_channel"}, n_columns=4),
        backend(),
    )
    unfitted_str = lazy.make_pipeline(
        lazy.Tabularizer({"10": "time_cross_channel"}, n_columns=4),
        backend(),
    )
    _assert_matches_string_explanation(
        _explain(
            unfitted_int, data, method="loco", exact=True, at="tabularizer[*]"
        ),
        _explain(
            unfitted_str,
            str_data,
            method="loco",
            exact=True,
            at="tabularizer[*]",
        ),
    )

    two_data = _integer_time_data(
        44, [10, 20, 30], layout="two_items", explicit_index=True
    )
    two_str = _as_string_data(two_data)
    two_model = lazy.make_pipeline(
        lazy.Tabularizer(
            {10: "time_statistics", 20: "time_cross_channel"}, n_columns=4
        ),
        backend(),
    ).fit(*two_data[:2])
    two_str_model = lazy.make_pipeline(
        lazy.Tabularizer(
            {"10": "time_statistics", "20": "time_cross_channel"}, n_columns=4
        ),
        backend(),
    ).fit(*two_str[:2])
    for kw in (
        {"method": "loco", "exact": True, "at": "tabularizer[10]"},
        {"method": "permutation", "n_repeats": 2, "at": "tabularizer[10]"},
        {"method": "gradient", "at": "tabularizer[10]"},
    ):
        int_exp = _explain(two_model, two_data, **kw)
        assert int_exp.feature_names == ("10", "20", "30")
        str_kw = {**kw, "at": kw["at"].replace("[10]", "['10']")}
        _assert_matches_string_explanation(
            int_exp, _explain(two_str_model, two_str, **str_kw)
        )

    grp_data = _integer_time_data(
        45, [10, 20, 30], layout="grouped", explicit_index=True
    )
    grp_ctx_two = grp_data[0].copy()
    grp_ctx_two[30] = grp_data[0][10]
    grp_q_two = grp_data[2].copy()
    grp_q_two[30] = grp_data[2][10]
    grp_data_two = (grp_ctx_two, grp_data[1], grp_q_two, grp_data[3])
    grp_str_two = _as_string_data(grp_data_two)
    grp_unfitted = lazy.make_pipeline(
        lazy.Tabularizer(
            {(10, 20): "time_cross_channel", 30: "time_statistics"}
        ),
        backend(),
    )
    grp_str_unfitted = lazy.make_pipeline(
        lazy.Tabularizer(
            {("10", "20"): "time_cross_channel", "30": "time_statistics"}
        ),
        backend(),
    )
    _assert_matches_string_explanation(
        _explain(
            grp_unfitted,
            grp_data_two,
            method="loco",
            exact=True,
            at="tabularizer[30]",
        ),
        _explain(
            grp_str_unfitted,
            grp_str_two,
            method="loco",
            exact=True,
            at="tabularizer['30']",
        ),
    )


def test_grouped_integer_keys_and_elements_expansion_match_string_labels(
    backend,
):
    grp_data = _integer_time_data(
        46, [10, 20, 30], layout="grouped", explicit_index=True
    )
    grp_str = _as_string_data(grp_data)
    grp_model = lazy.make_pipeline(
        lazy.Tabularizer({(10, 20): "time_cross_channel"}, n_columns=4),
        backend(),
    ).fit(*grp_data[:2])
    grp_str_model = lazy.make_pipeline(
        lazy.Tabularizer({("10", "20"): "time_cross_channel"}, n_columns=4),
        backend(),
    ).fit(*grp_str[:2])
    grp_frozen = _explain(grp_model, grp_data, method="loco", exact=False)
    assert grp_frozen.feature_names == ("10+20", "30")
    _assert_matches_string_explanation(
        grp_frozen, _explain(grp_str_model, grp_str, method="loco", exact=False)
    )
    for kw in (
        {"method": "loco", "exact": True},
        {"method": "permutation", "n_repeats": 2},
        {"method": "gradient"},
        {"method": "loco", "exact": True, "at": "tabularizer[*]"},
        {"method": "permutation", "n_repeats": 2, "at": "tabularizer[*]"},
        {"method": "gradient", "at": "tabularizer[*]"},
    ):
        _assert_matches_string_explanation(
            _explain(grp_model, grp_data, **kw),
            _explain(grp_str_model, grp_str, **kw),
        )

    elem_data = _integer_time_data(47, [10, 20, 30], explicit_index=True)
    elem_str = _as_string_data(elem_data)
    elem_model = lazy.make_pipeline(
        lazy.Tabularizer({10: "time_cross_channel"}, n_columns=4),
        backend(),
    ).fit(*elem_data[:2])
    elem_str_model = lazy.make_pipeline(
        lazy.Tabularizer({"10": "time_cross_channel"}, n_columns=4),
        backend(),
    ).fit(*elem_str[:2])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for kw in (
            {"method": "loco", "exact": False, "expand": {"10": "elements"}},
            {"method": "loco", "exact": True, "expand": {"10": "elements"}},
            {
                "method": "shapley",
                "exact": True,
                "n_permutations": 2,
                "expand": {"10": "elements"},
            },
            {
                "method": "permutation",
                "n_repeats": 2,
                "expand": {"10": "elements"},
            },
        ):
            _assert_matches_string_explanation(
                _explain(elem_model, elem_data, **kw),
                _explain(elem_str_model, elem_str, **kw),
            )
    assert not _feature_name_warnings(caught)


def test_remainder_drop_scaler_and_categorical_integers_match_string_labels(
    backend,
):
    data = _integer_time_data(48, [10, 20, 30], explicit_index=True)
    str_data = _as_string_data(data)
    drop_model = lazy.make_pipeline(
        lazy.Tabularizer(
            {10: "time_cross_channel", 20: "numeric"},
            remainder="drop",
            n_columns=4,
        ),
        backend(),
    ).fit(*data[:2])
    drop_str = lazy.make_pipeline(
        lazy.Tabularizer(
            {"10": "time_cross_channel", "20": "numeric"},
            remainder="drop",
            n_columns=4,
        ),
        backend(),
    ).fit(*str_data[:2])
    _assert_matches_string_explanation(
        _explain(drop_model, data, method="loco", exact=False),
        _explain(drop_str, str_data, method="loco", exact=False),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scaled_model = lazy.make_pipeline(
            lazy.Tabularizer(
                {10: "time_statistics"},
                remainder=preprocessing.StandardScaler(),
                n_columns=4,
            ),
            backend(),
        ).fit(*data[:2])
        scaled_str = lazy.make_pipeline(
            lazy.Tabularizer(
                {"10": "time_statistics"},
                remainder=preprocessing.StandardScaler(),
                n_columns=4,
            ),
            backend(),
        ).fit(*str_data[:2])
        with pytest.raises(ValueError, match="not known to keep each column"):
            _explain(scaled_model, data, method="loco", exact=False)
        for kw in (
            {"method": "loco", "exact": True},
            {"method": "permutation", "n_repeats": 2, "at": "tabularizer[*]"},
            {"method": "gradient", "at": "tabularizer[*]"},
        ):
            _assert_matches_string_explanation(
                _explain(scaled_model, data, **kw),
                _explain(scaled_str, str_data, **kw),
            )
    assert not _feature_name_warnings(caught)
    scaled_tab = scaled_model.named_steps["tabularizer"]
    scaled_desc = lazy._granularity.describe([scaled_tab], ["10", "20", "30"])
    rem_sources = [
        one.source for one in scaled_desc if one.name.startswith("remainder__")
    ]
    assert rem_sources == ["20", "30"]

    cat_ctx = data[0].copy()
    cat_ctx[20] = pd.Categorical([("a", "b")[i % 2] for i in range(N_CONTEXT)])
    cat_q = data[2].copy()
    cat_q[20] = pd.Categorical([("a", "b")[i % 2] for i in range(N_ROWS)])
    cat_data = (cat_ctx, data[1], cat_q, data[3])
    with warnings.catch_warnings(record=True) as cat_caught:
        warnings.simplefilter("always")
        cat_model = lazy.make_pipeline(
            lazy.Tabularizer({10: "time_statistics"}, n_columns=4),
            backend(),
        ).fit(*cat_data[:2])
        exp_cat = _explain(
            cat_model,
            cat_data,
            method="permutation",
            n_repeats=2,
            at="tabularizer[*]",
        )
    assert exp_cat.feature_names == ("10", "20", "30")
    assert np.isfinite(exp_cat.values).all()
    assert not _feature_name_warnings(cat_caught)


def test_stage_refit_keeps_declared_scalar_under_remainder_drop(backend):
    rng = np.random.default_rng(52)
    n = N_CONTEXT + N_ROWS
    series = [rng.normal(size=(16, 2)) for _ in range(n)]
    number = np.linspace(-2.0, 2.0, n)
    noise = rng.normal(size=n)
    y = 3.0 * number + 0.05 * rng.normal(size=n)
    str_df = pd.DataFrame({"lc": series, "number": number, "x2": noise})
    int_df = pd.DataFrame({10: series, 20: number, 30: noise})
    int_df.columns = pd.Index([10, 20, 30])

    for df, item_col, num_col, stages in (
        (
            str_df,
            "lc",
            "number",
            ("tabularizer[*]", "tabularizer['lc']"),
        ),
        (int_df, 10, 20, ("tabularizer[*]", "tabularizer[10]")),
    ):
        x_ctx, y_ctx = df[:N_CONTEXT], y[:N_CONTEXT]
        x_q, y_q = df[N_CONTEXT:], y[N_CONTEXT:]
        model = lazy.make_pipeline(
            lazy.Tabularizer(
                {item_col: "time_cross_channel", num_col: "numeric"},
                remainder="drop",
                n_columns=4,
            ),
            backend(),
        ).fit(x_ctx, y_ctx)
        # Direct oracle: without the declared numeric column, the pipeline
        # keeps only the time embedding.
        without_num = lazy.make_pipeline(
            lazy.Tabularizer({item_col: "time_cross_channel"}, n_columns=4),
            backend(),
        ).fit(x_ctx[[item_col]], y_ctx)
        full_pred = model.predict_distribution(x_q)
        drop_pred = without_num.predict_distribution(x_q[[item_col]])
        grid = lazy.grid.Grid.linear(-8.0, 8.0, 200)
        expected_num = (
            lazy.metrics._row_terms(
                y_q, grid, drop_pred.on_grid(grid), ("crps",)
            )[1]["crps"]
            - lazy.metrics._row_terms(
                y_q, grid, full_pred.on_grid(grid), ("crps",)
            )[1]["crps"]
        )
        for stage in stages:
            exp = interp.explain(
                model,
                x_q,
                y_q,
                x_ctx,
                y_ctx,
                method="loco",
                exact=True,
                at=stage,
                metric="crps",
                y_grid=grid,
            )
            idx = exp.feature_names.index(str(num_col))
            num_attr = exp.values[0, :, idx]
            assert np.abs(num_attr).mean() > 0.05
            np.testing.assert_allclose(
                num_attr, expected_num, atol=1e-12, rtol=1e-12
            )


def test_explain_rejects_mismatched_or_reordered_integer_context_columns(
    backend,
):
    data = _integer_time_data(49, [10, 20, 30])
    x_ctx, y_ctx, x_q, y_q = data
    model = lazy.make_pipeline(
        lazy.Tabularizer({10: "time_cross_channel"}, n_columns=4),
        backend(),
    ).fit(x_ctx, y_ctx)
    for bad_q in (x_q[[20, 10, 30]], x_q.set_axis([0, 1, 2], axis=1)):
        with pytest.raises(ValueError, match="X_context must have the columns"):
            interp.explain(model, bad_q, y_q, x_ctx, y_ctx, method="loco")
        for stage in ("tabularizer[*]", "tabularizer"):
            with pytest.raises(
                ValueError, match="X_context must have the columns"
            ):
                interp.explain(
                    model,
                    bad_q,
                    y_q,
                    x_ctx,
                    y_ctx,
                    method="loco",
                    at=stage,
                )
        with pytest.raises(ValueError, match="X_context must have the columns"):
            interp.explain_context(
                model, bad_q, y_q, x_ctx, y_ctx, method="loo"
            )

    rng = np.random.default_rng(57)
    arr = rng.normal(size=(N_CONTEXT + N_ROWS, 2))
    y_plain = arr[:, 0] + 0.1 * rng.normal(size=len(arr))
    plain_ctx = pd.DataFrame(arr[:N_CONTEXT], columns=[5, 7])
    plain_q = pd.DataFrame(arr[N_CONTEXT:], columns=[7, 5])
    plain_model = backend().fit(plain_ctx, y_plain[:N_CONTEXT])
    with pytest.raises(ValueError, match="X_context must have the columns"):
        interp.explain(
            plain_model,
            plain_q,
            y_plain[N_CONTEXT:],
            plain_ctx,
            y_plain[:N_CONTEXT],
            method="loco",
        )
    with pytest.raises(ValueError, match="X_context must have the columns"):
        interp.explain_context(
            plain_model,
            plain_q,
            y_plain[N_CONTEXT:],
            plain_ctx,
            y_plain[:N_CONTEXT],
            method="loo",
        )


def test_explain_context_matches_string_columns_on_integer_labeled_dataframes(
    backend,
):
    data = _integer_time_data(50, [10, 20, 30])
    str_data = _as_string_data(data)
    model = lazy.make_pipeline(
        lazy.Tabularizer({10: "time_cross_channel"}, n_columns=4),
        backend(),
    ).fit(*data[:2])
    str_model = lazy.make_pipeline(
        lazy.Tabularizer({"10": "time_cross_channel"}, n_columns=4),
        backend(),
    ).fit(*str_data[:2])
    for kw in (
        {"method": "loo", "exact": False, "rows": 2},
        {"method": "loo", "exact": True, "rows": 2},
        {"method": "gradient"},
    ):
        int_exp = interp.explain_context(
            model, data[2], data[3], data[0], data[1], **kw
        )
        str_exp = interp.explain_context(
            str_model, str_data[2], str_data[3], str_data[0], str_data[1], **kw
        )
        np.testing.assert_allclose(
            int_exp.values, str_exp.values, atol=1e-12, rtol=1e-12
        )


def test_unnamed_array_and_dataframe_pairs_succeed_without_tabularizer(
    backend,
):
    rng = np.random.default_rng(53)
    n = N_CONTEXT + N_ROWS
    arr = rng.normal(size=(n, 3))
    y = 2.0 * arr[:, 1] + 0.1 * rng.normal(size=n)
    x_ctx, y_ctx = arr[:N_CONTEXT], y[:N_CONTEXT]
    x_q, y_q = arr[N_CONTEXT:], y[N_CONTEXT:]
    model = backend().fit(x_ctx, y_ctx)
    baseline = interp.explain(model, x_q, y_q, x_ctx, y_ctx, method="loco")
    baseline_ctx = interp.explain_context(
        model, x_q, y_q, x_ctx, y_ctx, method="loo", rows=2
    )
    pairs = (
        (pd.DataFrame(x_q), x_ctx),
        (x_q, pd.DataFrame(x_ctx, columns=[10, 20, 30])),
        (pd.DataFrame(x_q, columns=[10, 20, 30]), x_ctx),
    )
    for q_pair, ctx_pair in pairs:
        exp = interp.explain(model, q_pair, y_q, ctx_pair, y_ctx, method="loco")
        np.testing.assert_allclose(
            exp.values, baseline.values, atol=1e-12, rtol=1e-12
        )
        ctx_exp = interp.explain_context(
            model, q_pair, y_q, ctx_pair, y_ctx, method="loo", rows=2
        )
        np.testing.assert_allclose(
            ctx_exp.values, baseline_ctx.values, atol=1e-12, rtol=1e-12
        )


def test_unnamed_object_arrays_refuse_exact_refit_and_keep_x_names(backend):
    rng = np.random.default_rng(51)
    n = N_CONTEXT + N_ROWS
    s0 = [rng.normal(size=16) for _ in range(n)]
    x0 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 2.0 * x0 + 0.1 * rng.normal(size=n)
    arr = np.empty((n, 3), dtype=object)
    for i in range(n):
        arr[i, 0] = x0[i]
        arr[i, 1] = s0[i]
        arr[i, 2] = x2[i]
    df_str = pd.DataFrame({"x0": x0, "x1": s0, "x2": x2})
    arr_data = (arr[:N_CONTEXT], y[:N_CONTEXT], arr[N_CONTEXT:], y[N_CONTEXT:])
    str_data = (
        df_str[:N_CONTEXT],
        y[:N_CONTEXT],
        df_str[N_CONTEXT:],
        y[N_CONTEXT:],
    )
    arr_model = lazy.make_pipeline(
        lazy.Tabularizer({1: "time_statistics"}, n_columns=4),
        backend(),
    ).fit(*arr_data[:2])
    str_model = lazy.make_pipeline(
        lazy.Tabularizer({"x1": "time_statistics"}, n_columns=4),
        backend(),
    ).fit(*str_data[:2])
    with pytest.raises(ValueError, match="DataFrame"):
        _explain(arr_model, arr_data, method="loco", exact=True)
    for kw in (
        {"method": "loco", "exact": False},
        {"method": "permutation", "n_repeats": 2},
        {"method": "gradient"},
        {"method": "loco", "exact": True, "at": "tabularizer[*]"},
        {"method": "permutation", "n_repeats": 2, "at": "tabularizer[*]"},
        {"method": "gradient", "at": "tabularizer[*]"},
    ):
        arr_exp = _explain(arr_model, arr_data, **kw)
        str_exp = _explain(str_model, str_data, **kw)
        expected = (
            ("x1", "x0", "x2")
            if kw["method"] == "gradient"
            else ("x0", "x1", "x2")
        )
        assert arr_exp.feature_names == expected
        assert arr_exp.sources == expected
        assert arr_exp.feature_names == str_exp.feature_names
        np.testing.assert_allclose(
            arr_exp.values, str_exp.values, atol=1e-12, rtol=1e-12
        )


def test_stage_aliases_disambiguate_bool_and_int_labels_from_reserved_names():
    aliases = lazy.encoders._reading._stage_aliases(
        [False, 0, True, 1, "0"], reserved=["1"]
    )
    assert aliases[(True, False)] == "False"
    assert aliases[(False, 0)] == "0_1"
    assert aliases[(True, True)] == "True"
    assert aliases[(False, 1)] == "1_1"


def test_mixed_string_and_integer_columns_raise_type_error():
    frame = pd.DataFrame({"lc": [np.ones(4), np.ones(4)], 1: [1.0, 2.0]})
    with pytest.raises(TypeError, match="Feature names must all be strings"):
        lazy.infer_schema(frame, columns={"lc": "time_statistics"})
    with pytest.raises(TypeError, match="Feature names must all be strings"):
        lazy.Tabularizer({"lc": "time_statistics"}).fit(frame)


def test_default_range_index_keeps_x_names_while_non_default_labels_use_str(
    backend,
):
    rng = np.random.default_rng(54)
    n = N_CONTEXT + N_ROWS
    arr = rng.normal(size=(n, 3))
    y = 2.0 * arr[:, 1] + 0.1 * rng.normal(size=n)

    # Default RangeIndex on a plain backend keeps x0, x1, x2 everywhere.
    plain_df = pd.DataFrame(arr)
    plain_model = backend().fit(plain_df[:N_CONTEXT], y[:N_CONTEXT])
    for kw in ({"method": "loco"}, {"method": "gradient"}):
        exp = _explain(
            plain_model,
            (
                plain_df[:N_CONTEXT],
                y[:N_CONTEXT],
                plain_df[N_CONTEXT:],
                y[N_CONTEXT:],
            ),
            **kw,
        )
        assert exp.feature_names == ("x0", "x1", "x2")
    ctx_exp = interp.explain_context(
        plain_model,
        plain_df[N_CONTEXT:],
        y[N_CONTEXT:],
        plain_df[:N_CONTEXT],
        y[:N_CONTEXT],
        method="loo",
        rows=2,
    )
    drawn = plotting.plot_neighbors(
        ctx_exp, 0, X=plain_df[N_CONTEXT:], X_context=plain_df[:N_CONTEXT]
    )
    assert list(drawn.table.columns[-3:]) == ["x0", "x1", "x2"]

    # Default RangeIndex with a Tabularizer keeps x0, x1, x2 and matches its
    # string twin.
    range_data = _integer_time_data(55, [0, 1, 2], explicit_index=False)
    x_str = (
        range_data[0].set_axis(["x0", "x1", "x2"], axis=1),
        range_data[1],
        range_data[2].set_axis(["x0", "x1", "x2"], axis=1),
        range_data[3],
    )
    range_model = lazy.make_pipeline(
        lazy.Tabularizer({0: "time_cross_channel"}, n_columns=4), backend()
    ).fit(*range_data[:2])
    str_model = lazy.make_pipeline(
        lazy.Tabularizer({"x0": "time_cross_channel"}, n_columns=4), backend()
    ).fit(*x_str[:2])
    assert interp.groups_by(range_model, range_data[2]) == {
        "time": ["x0"],
        "tabular": ["x1", "x2"],
    }
    for kw in (
        {"method": "loco", "exact": False},
        {"method": "loco", "exact": True},
        {"method": "permutation", "n_repeats": 2},
        {"method": "gradient"},
        {"method": "loco", "exact": True, "at": "tabularizer"},
        {"method": "loco", "exact": True, "at": "tabularizer[*]"},
        {"method": "loco", "exact": False, "expand": {"x0": "elements"}},
    ):
        r_exp = _explain(range_model, range_data, **kw)
        s_exp = _explain(str_model, x_str, **kw)
        _assert_matches_string_explanation(r_exp, s_exp)

    # Non-default non-string labels use str(label) across explain, groups_by,
    # and plot_neighbors.
    explicit_int_df = pd.DataFrame(arr, columns=pd.Index([0, 1, 2]))
    explicit_int_model = backend().fit(
        explicit_int_df[:N_CONTEXT], y[:N_CONTEXT]
    )
    assert _explain(
        explicit_int_model,
        (
            explicit_int_df[:N_CONTEXT],
            y[:N_CONTEXT],
            explicit_int_df[N_CONTEXT:],
            y[N_CONTEXT:],
        ),
        method="loco",
    ).feature_names == ("x0", "x1", "x2")
    for cols, expected in (
        ([1, 0, 2], ("1", "0", "2")),
        ([10, 20, 30], ("10", "20", "30")),
        (pd.RangeIndex(1, 4), ("1", "2", "3")),
    ):
        labeled_df = pd.DataFrame(arr, columns=cols)
        labeled_model = backend().fit(labeled_df[:N_CONTEXT], y[:N_CONTEXT])
        for kw in ({"method": "loco"}, {"method": "gradient"}):
            exp = _explain(
                labeled_model,
                (
                    labeled_df[:N_CONTEXT],
                    y[:N_CONTEXT],
                    labeled_df[N_CONTEXT:],
                    y[N_CONTEXT:],
                ),
                **kw,
            )
            assert exp.feature_names == expected
        ctx_labeled = interp.explain_context(
            labeled_model,
            labeled_df[N_CONTEXT:],
            y[N_CONTEXT:],
            labeled_df[:N_CONTEXT],
            y[:N_CONTEXT],
            method="loo",
            rows=2,
        )
        drawn_labeled = plotting.plot_neighbors(
            ctx_labeled,
            0,
            X=labeled_df[N_CONTEXT:],
            X_context=labeled_df[:N_CONTEXT],
        )
        assert list(drawn_labeled.table.columns[-3:]) == list(expected)
        labeled_data = _integer_time_data(56, list(cols), explicit_index=True)
        tab_model = lazy.make_pipeline(
            lazy.Tabularizer({cols[0]: "time_cross_channel"}, n_columns=4),
            backend(),
        ).fit(*labeled_data[:2])
        assert interp.groups_by(tab_model, labeled_data[2]) == {
            "time": [expected[0]],
            "tabular": list(expected[1:]),
        }
        tab_exp = _explain(
            tab_model,
            labeled_data,
            method="loco",
            exact=True,
            at="tabularizer[*]",
        )
        assert tab_exp.feature_names == expected


def test_stage_refit_passthrough_and_grouped_match_direct_refit_oracles(
    backend,
):
    rng = np.random.default_rng(58)
    n = N_CONTEXT + N_ROWS
    series = [rng.normal(size=(16, 2)) for _ in range(n)]
    number = np.linspace(-2.0, 2.0, n)
    noise = rng.normal(size=n)
    y = 3.0 * number + 0.05 * rng.normal(size=n)
    df = pd.DataFrame({10: series, 20: number, 30: noise})
    x_ctx, y_ctx = df[:N_CONTEXT], y[:N_CONTEXT]
    x_q, y_q = df[N_CONTEXT:], y[N_CONTEXT:]
    grid = lazy.grid.Grid.linear(-8.0, 8.0, 200)

    def _crps_diff(full_model, drop_model, drop_cols):
        full_pred = full_model.predict_distribution(x_q)
        drop_pred = drop_model.predict_distribution(drop_cols)
        return (
            lazy.metrics._row_terms(
                y_q, grid, drop_pred.on_grid(grid), ("crps",)
            )[1]["crps"]
            - lazy.metrics._row_terms(
                y_q, grid, full_pred.on_grid(grid), ("crps",)
            )[1]["crps"]
        )

    pass_model = lazy.make_pipeline(
        lazy.Tabularizer(
            {10: "time_cross_channel"}, remainder="passthrough", n_columns=4
        ),
        backend(),
    ).fit(x_ctx, y_ctx)
    without_num = lazy.make_pipeline(
        lazy.Tabularizer(
            {10: "time_cross_channel"}, remainder="passthrough", n_columns=4
        ),
        backend(),
    ).fit(x_ctx[[10, 30]], y_ctx)
    expected_num = _crps_diff(pass_model, without_num, x_q[[10, 30]])
    for stage in (None, "tabularizer[*]"):
        exp = interp.explain(
            pass_model,
            x_q,
            y_q,
            x_ctx,
            y_ctx,
            method="loco",
            exact=True,
            at=stage,
            metric="crps",
            y_grid=grid,
        )
        idx = exp.feature_names.index("20")
        attr = exp.values[0, :, idx]
        assert np.abs(attr).mean() > 0.05
        np.testing.assert_allclose(attr, expected_num, rtol=1e-12, atol=1e-12)

    grp_df = pd.DataFrame(
        {
            10: [s[:, 0] for s in series],
            20: [s[:, 1] for s in series],
            30: number,
        }
    )
    gx_ctx, gx_q = grp_df[:N_CONTEXT], grp_df[N_CONTEXT:]
    grp_model = lazy.make_pipeline(
        lazy.Tabularizer(
            {(10, 20): "time_cross_channel"},
            remainder="passthrough",
            n_columns=4,
        ),
        backend(),
    ).fit(gx_ctx, y_ctx)
    without_grp = backend().fit(gx_ctx[[30]], y_ctx)
    full_pred = grp_model.predict_distribution(gx_q)
    drop_pred = without_grp.predict_distribution(gx_q[[30]])
    expected_grp = (
        lazy.metrics._row_terms(y_q, grid, drop_pred.on_grid(grid), ("crps",))[
            1
        ]["crps"]
        - lazy.metrics._row_terms(
            y_q, grid, full_pred.on_grid(grid), ("crps",)
        )[1]["crps"]
    )
    without_30 = lazy.make_pipeline(
        lazy.Tabularizer(
            {(10, 20): "time_cross_channel"},
            remainder="passthrough",
            n_columns=4,
        ),
        backend(),
    ).fit(gx_ctx[[10, 20]], y_ctx)
    full_g = grp_model.predict_distribution(gx_q)
    drop_30 = without_30.predict_distribution(gx_q[[10, 20]])
    expected_30 = (
        lazy.metrics._row_terms(y_q, grid, drop_30.on_grid(grid), ("crps",))[1][
            "crps"
        ]
        - lazy.metrics._row_terms(y_q, grid, full_g.on_grid(grid), ("crps",))[
            1
        ]["crps"]
    )
    for stage in (None, "tabularizer[*]"):
        exp = interp.explain(
            grp_model,
            gx_q,
            y_q,
            gx_ctx,
            y_ctx,
            method="loco",
            exact=True,
            at=stage,
            metric="crps",
            y_grid=grid,
        )
        idx_30 = exp.feature_names.index("30")
        assert np.abs(exp.values[0, :, idx_30]).mean() > 0.05
        np.testing.assert_allclose(
            exp.values[0, :, idx_30], expected_30, rtol=1e-12, atol=1e-12
        )
        if stage == "tabularizer[*]":
            grp_idx = exp.feature_names.index("10+20")
            np.testing.assert_allclose(
                exp.values[0, :, grp_idx], expected_grp, rtol=1e-12, atol=1e-12
            )


@pytest.mark.filterwarnings("ignore::lazy.EnsembleSizeWarning")
@pytest.mark.parametrize(
    ("cols", "expected", "layout"),
    [
        ([0, 1, 2], ("x0", "x1", "x2"), "single"),
        ([10, 11, 12], ("10", "11", "12"), "single"),
        ([1, 0, 2], ("1", "0", "2"), "single"),
        ([10, 11, 12], ("10", "11", "12"), "grouped"),
    ],
)
def test_ensemble_with_tabularizer_explains_integer_dataframes_as_string_twins(
    backend, cols, expected, layout
):
    data = _integer_time_data(
        59 + cols[0], cols, layout=layout, explicit_index=True
    )
    str_data = _as_string_data(data)
    int_key = (cols[0], cols[1]) if layout == "grouped" else cols[0]
    str_key = (
        (str(cols[0]), str(cols[1])) if layout == "grouped" else str(cols[0])
    )
    int_ens = lazy.LazyEnsembleModel(
        [
            lazy.make_pipeline(
                lazy.Tabularizer({int_key: "time_cross_channel"}, n_columns=4),
                backend(),
            ),
            lazy.make_pipeline(
                lazy.Tabularizer({int_key: "time_cross_channel"}, n_columns=4),
                backend(random_state=5),
            ),
        ]
    ).fit(*data[:2])
    str_ens = lazy.LazyEnsembleModel(
        [
            lazy.make_pipeline(
                lazy.Tabularizer({str_key: "time_cross_channel"}, n_columns=4),
                backend(),
            ),
            lazy.make_pipeline(
                lazy.Tabularizer({str_key: "time_cross_channel"}, n_columns=4),
                backend(random_state=5),
            ),
        ]
    ).fit(*str_data[:2])

    for kw in (
        {"method": "loco", "exact": True},
        {"method": "shapley", "exact": True, "n_permutations": 2},
        {"method": "permutation", "n_repeats": 2},
        {"method": "gradient"},
        {"method": "loco", "exact": True, "at": "tabularizer"},
        {"method": "loco", "exact": True, "at": "tabularizer[*]"},
    ):
        int_exp = _explain(int_ens, data, **kw)
        str_exp = _explain(str_ens, str_data, **kw)
        if kw.get("at") is None and kw["method"] != "gradient":
            assert int_exp.feature_names == expected
        if cols == [0, 1, 2]:
            if kw.get("at") != "tabularizer":
                assert int_exp.feature_names == ("x0", "x1", "x2")
            np.testing.assert_allclose(
                int_exp.values, str_exp.values, rtol=1e-12, atol=1e-12
            )
        else:
            _assert_matches_string_explanation(int_exp, str_exp)

    int_ctx = interp.explain_context(
        int_ens, data[2], data[3], data[0], data[1], method="loo", rows=2
    )
    str_ctx = interp.explain_context(
        str_ens,
        str_data[2],
        str_data[3],
        str_data[0],
        str_data[1],
        method="loo",
        rows=2,
    )
    np.testing.assert_allclose(
        int_ctx.values, str_ctx.values, rtol=1e-12, atol=1e-12
    )


@pytest.mark.filterwarnings("ignore::lazy.EnsembleSizeWarning")
def test_plain_ensemble_gradient_keeps_integer_dataframe_labels(backend):
    rng = np.random.default_rng(61)
    n = N_CONTEXT + N_ROWS
    arr = rng.normal(size=(n, 3))
    y = 2.0 * arr[:, 1] + 0.1 * rng.normal(size=n)
    int_df = pd.DataFrame(arr, columns=[10, 11, 12])
    str_df = int_df.rename(columns=str)
    int_data = (
        int_df[:N_CONTEXT],
        y[:N_CONTEXT],
        int_df[N_CONTEXT:],
        y[N_CONTEXT:],
    )
    str_data = (
        str_df[:N_CONTEXT],
        y[:N_CONTEXT],
        str_df[N_CONTEXT:],
        y[N_CONTEXT:],
    )
    int_ens = lazy.LazyEnsembleModel([backend(), backend(random_state=5)]).fit(
        *int_data[:2]
    )
    str_ens = lazy.LazyEnsembleModel([backend(), backend(random_state=5)]).fit(
        *str_data[:2]
    )
    int_exp = _explain(int_ens, int_data, method="gradient")
    str_exp = _explain(str_ens, str_data, method="gradient")
    assert int_exp.feature_names == ("10", "11", "12")
    _assert_matches_string_explanation(int_exp, str_exp)


@pytest.mark.filterwarnings("ignore::lazy.EnsembleSizeWarning")
@pytest.mark.parametrize("cols", [[0, 1, 2], [10, 11, 12]])
def test_ensemble_with_tabularizer_integer_loco_matches_direct_refit_oracle(
    backend, cols
):
    data = _integer_time_data(62 + cols[0], cols, explicit_index=True)
    x_ctx, y_ctx, x_q, y_q = data
    grid = lazy.grid.Grid.linear(-8.0, 8.0, 200)

    def _make_ens():
        return lazy.LazyEnsembleModel(
            [
                lazy.make_pipeline(
                    lazy.Tabularizer(
                        {cols[0]: "time_cross_channel"}, n_columns=4
                    ),
                    backend(),
                ),
                lazy.make_pipeline(
                    lazy.Tabularizer(
                        {cols[0]: "time_cross_channel"}, n_columns=4
                    ),
                    backend(random_state=5),
                ),
            ]
        )

    full = _make_ens().fit(x_ctx, y_ctx)
    full_crps = lazy.metrics._row_terms(
        y_q, grid, full.predict_distribution(x_q).on_grid(grid), ("crps",)
    )[1]["crps"]
    exp = interp.explain(
        full,
        x_q,
        y_q,
        x_ctx,
        y_ctx,
        method="loco",
        exact=True,
        metric="crps",
        y_grid=grid,
    )
    for drop_idx, keep_cols in (
        (0, [cols[1], cols[2]]),
        (1, [cols[0], cols[2]]),
    ):
        oracle_ens = (
            lazy.LazyEnsembleModel([backend(), backend(random_state=5)])
            if drop_idx == 0
            else _make_ens()
        )
        dropped = oracle_ens.fit(x_ctx[keep_cols], y_ctx)
        drop_crps = lazy.metrics._row_terms(
            y_q,
            grid,
            dropped.predict_distribution(x_q[keep_cols]).on_grid(grid),
            ("crps",),
        )[1]["crps"]
        np.testing.assert_allclose(
            exp.values[0, :, drop_idx],
            drop_crps - full_crps,
            rtol=1e-12,
            atol=1e-12,
        )


@pytest.mark.filterwarnings("ignore::lazy.EnsembleSizeWarning")
def test_ensemble_with_tabularizer_still_refuses_exact_input_on_unnamed_array(
    backend,
):
    rng = np.random.default_rng(63)
    n = N_CONTEXT + N_ROWS
    arr = np.empty((n, 3), dtype=object)
    for i in range(n):
        arr[i, 0] = rng.normal(size=(16, 2))
        arr[i, 1] = float(rng.normal())
        arr[i, 2] = float(rng.normal())
    y = np.array([row[1] for row in arr], dtype=float)
    data = (arr[:N_CONTEXT], y[:N_CONTEXT], arr[N_CONTEXT:], y[N_CONTEXT:])
    ens = lazy.LazyEnsembleModel(
        [
            lazy.make_pipeline(
                lazy.Tabularizer({0: "time_cross_channel"}, n_columns=4),
                backend(),
            ),
            lazy.make_pipeline(
                lazy.Tabularizer({0: "time_cross_channel"}, n_columns=4),
                backend(random_state=5),
            ),
        ]
    ).fit(*data[:2])
    with pytest.raises(ValueError, match="DataFrame"):
        _explain(ens, data, method="loco", exact=True)


def test_integer_fitted_pipeline_uses_x_names_when_explained_with_array(
    backend,
):
    for cols in ([10, 20, 30], [1, 0, 2]):
        data = _integer_time_data(60 + cols[0], cols, explicit_index=True)
        str_data = _as_string_data(data)
        item_col = cols[0]
        model = lazy.make_pipeline(
            lazy.Tabularizer({item_col: "time_cross_channel"}, n_columns=4),
            backend(),
        ).fit(*data[:2])
        str_model = lazy.make_pipeline(
            lazy.Tabularizer(
                {str(item_col): "time_cross_channel"}, n_columns=4
            ),
            backend(),
        ).fit(*str_data[:2])
        arr_ctx = data[0].to_numpy(dtype=object)
        arr_q = data[2].to_numpy(dtype=object)
        arr_data = (arr_ctx, data[1], arr_q, data[3])
        for kw in ({"method": "gradient"}, {"method": "loco", "exact": False}):
            int_exp = _explain(model, arr_data, **kw)
            str_exp = _explain(str_model, arr_data, **kw)
            assert int_exp.feature_names == ("x0", "x1", "x2")
            assert np.isfinite(int_exp.values).all()
            np.testing.assert_allclose(
                int_exp.values, str_exp.values, rtol=1e-12, atol=1e-12
            )


class _BarrierStep(sklearn_base.TransformerMixin, sklearn_base.BaseEstimator):
    """Identity transformer with no registered differentiable forward."""

    def fit(self, X, y=None):  # noqa: GS030 - sklearn API.
        return self

    def transform(self, X):  # noqa: GS030 - sklearn API.
        return X


def test_explicit_input_raises_on_step_barrier_while_none_warns(
    backend, numbers
):
    X_context, y_context, X, y = numbers
    pipe = lazy.LazyPipeline(
        [("barrier", _BarrierStep()), ("model", backend())]
    ).fit(X_context, y_context)
    with pytest.raises(
        ValueError,
        match=(
            r"cannot start at at='input'.*'barrier'.*"
            r"at=None.*'permutation', 'loco', or 'shapley'"
        ),
    ):
        interp.explain(
            pipe,
            X,
            y,
            X_context,
            y_context,
            method="gradient",
            at="input",
        )
    with pytest.warns(lazy.LazyWarning, match="barrier to gradients"):
        stopped = interp.explain(
            pipe, X, y, X_context, y_context, method="gradient", at=None
        )
    assert stopped.stage == "barrier"
    assert [b.step for b in stopped.barriers] == ["barrier"]
    # Removal methods still treat at="input" as the raw input.
    for method in ("permutation", "loco", "shapley"):
        kwargs = (
            {"X_context": X_context, "y_context": y_context}
            if method != "permutation"
            else {}
        )
        removal = interp.explain(
            pipe, X, y, method=method, at="input", **kwargs
        )
        assert removal.stage is None
    with pytest.raises(ValueError, match=r"'barrier'"):
        interp.explain_context(
            pipe,
            X[:2],
            y[:2],
            X_context,
            y_context,
            method="gradient",
            at="input",
        )


def test_explicit_input_raises_on_tabularizer_after_step_zero(backend, images):
    X_context, y_context, X, y = images
    pipe = lazy.LazyPipeline(
        [
            ("identity", _BarrierStep()),
            (
                "tabularizer",
                lazy.Tabularizer(
                    {"cutout": lazy.image.Pixels(size=2, n_channels=1)}
                ),
            ),
            ("model", backend()),
        ]
    ).fit(X_context, y_context)
    with pytest.raises(
        ValueError,
        match=r"'identity'.*'tabularizer'.*at=None",
    ):
        interp.explain(
            pipe,
            X,
            y,
            X_context,
            y_context,
            method="gradient",
            at="input",
        )

    # Even when step 0 is differentiable, a Tabularizer at step 1 is a barrier.
    num_pipe = lazy.LazyPipeline(
        [
            (
                "pass_num",
                compose.ColumnTransformer(
                    [("scale", preprocessing.StandardScaler(), ["number"])],
                    remainder="passthrough",
                    verbose_feature_names_out=False,
                ).set_output(transform="pandas"),
            ),
            (
                "tabularizer",
                lazy.Tabularizer(
                    {"cutout": lazy.image.Pixels(size=2, n_channels=1)}
                ),
            ),
            ("model", backend()),
        ]
    ).fit(X_context, y_context)
    with pytest.raises(ValueError, match=r"'tabularizer'.*at=None"):
        interp.explain(
            num_pipe,
            X,
            y,
            X_context,
            y_context,
            method="gradient",
            at="input",
        )


def test_explicit_input_raises_on_step_zero_tabularizer_internal_barriers(
    backend, series, images
):
    X_context, y_context, X, y = series
    pipe = _three_items(backend, statistics=False).fit(X_context, y_context)
    with pytest.raises(ValueError, match=r"tabularizer\['notes'\].*at=None"):
        interp.explain(
            pipe,
            X,
            y,
            X_context,
            y_context,
            method="gradient",
            at="input",
        )
    with pytest.raises(ValueError, match=r"tabularizer\['notes'\].*at=None"):
        interp.explain_context(
            pipe,
            X.iloc[:2],
            y[:2],
            X_context,
            y_context,
            method="gradient",
            at="input",
            through_encoders=True,
        )

    img_ctx, img_y_ctx, img_x, img_y = images
    rem_pipe = lazy.make_pipeline(
        lazy.Tabularizer(
            {"cutout": lazy.image.Pixels(size=2, n_channels=1)},
            remainder=_BarrierStep(),
        ),
        backend(),
    ).fit(img_ctx, img_y_ctx)
    with pytest.raises(ValueError, match=r"tabularizer\[remainder\].*at=None"):
        interp.explain(
            rem_pipe,
            img_x,
            img_y,
            img_ctx,
            img_y_ctx,
            method="gradient",
            at="input",
        )


@pytest.mark.filterwarnings("ignore::lazy.EnsembleSizeWarning")
def test_explicit_input_raises_naming_member_on_partial_barrier_ensemble(
    backend, numbers
):
    X_context, y_context, X, y = numbers
    clean = lazy.LazyPipeline(
        [("scale", preprocessing.StandardScaler()), ("model", backend())]
    )
    blocked = lazy.LazyPipeline(
        [("barrier", _BarrierStep()), ("model", backend(random_state=1))]
    )
    ens = lazy.LazyEnsembleModel([clean, blocked]).fit(X_context, y_context)
    blocked_name = list(ens.named_estimators_)[1]
    with pytest.raises(
        ValueError,
        match=rf"{blocked_name}__barrier.*at=None",
    ) as err:
        interp.explain(
            ens,
            X,
            y,
            X_context,
            y_context,
            method="gradient",
            at="input",
        )
    assert str(err.value).count(blocked_name) == 1
    with pytest.warns(lazy.LazyWarning, match="barrier to gradients"):
        stopped = interp.explain(
            ens, X, y, X_context, y_context, method="gradient", at=None
        )
    assert [b.step for b in stopped.barriers] == [f"{blocked_name}__barrier"]


def test_explicit_input_succeeds_on_barrier_free_pipelines(backend, images):
    X_context, y_context, X, y = images
    num_ctx, num_q = X_context[["number"]], X[["number"]]
    scaled = lazy.LazyPipeline(
        [("scale", preprocessing.StandardScaler()), ("model", backend())]
    ).fit(num_ctx, y_context)
    exp = interp.explain(
        scaled,
        num_q,
        y,
        num_ctx,
        y_context,
        method="gradient",
        at="input",
    )
    assert exp.stage is None
    assert exp.barriers == ()

    tab_pipe = _tabularized(backend, statistics=False).fit(X_context, y_context)
    tab_exp = interp.explain(
        tab_pipe,
        X,
        y,
        X_context,
        y_context,
        method="gradient",
        at="input",
    )
    assert tab_exp.stage is None
    assert tab_exp.barriers == ()


def test_explain_context_explicit_input_through_encoders_rules(
    backend, series, images
):
    X_context, y_context, X, y = series
    barrier_pipe = _three_items(backend, statistics=False).fit(
        X_context, y_context
    )
    for setting in (None, True):
        with pytest.raises(ValueError, match=r"tabularizer\['notes'\]"):
            interp.explain_context(
                barrier_pipe,
                X.iloc[:2],
                y[:2],
                X_context,
                y_context,
                method="gradient",
                at="input",
                through_encoders=setting,
            )
    with pytest.raises(ValueError, match=r"at='input'.*through_encoders=False"):
        interp.explain_context(
            barrier_pipe,
            X.iloc[:2],
            y[:2],
            X_context,
            y_context,
            method="gradient",
            at="input",
            through_encoders=False,
        )
    for setting in (None, False):
        stopped = interp.explain_context(
            barrier_pipe,
            X.iloc[:2],
            y[:2],
            X_context,
            y_context,
            method="gradient",
            at=None,
            through_encoders=setting,
        )
        assert np.isfinite(stopped.values).all()
    with pytest.warns(lazy.LazyWarning, match=r"tabularizer\['notes'\]"):
        warned = interp.explain_context(
            barrier_pipe,
            X.iloc[:2],
            y[:2],
            X_context,
            y_context,
            method="gradient",
            at=None,
            through_encoders=True,
        )
        assert np.isfinite(warned.values).all()

    # Irregular PowerSpectrum also raises with default through_encoders=None.
    rng = np.random.default_rng(7)
    lcs = [
        pd.DataFrame(
            {
                "time": np.sort(rng.uniform(0.0, 10.0, size=12)),
                "channel": ["g"] * 12,
                "value": rng.normal(size=12),
            }
        )
        for _ in range(12)
    ]
    irr_X = pd.DataFrame({"lc": lcs, "x": rng.normal(size=12)})
    irr_y = rng.normal(size=12)
    irr_pipe = lazy.LazyPipeline(
        [
            (
                "tab",
                lazy.Tabularizer({"lc": lazy.time.PowerSpectrum(n_octaves=3)}),
            ),
            ("model", backend()),
        ]
    ).fit(irr_X, irr_y)
    with pytest.raises(ValueError, match=r"tab\['lc'\]"):
        interp.explain_context(
            irr_pipe,
            irr_X.iloc[:2],
            irr_y[:2],
            irr_X,
            irr_y,
            method="gradient",
            at="input",
        )

    # Differentiable encoder: at="input" with None matches True.
    img_ctx, img_y_ctx, img_x, img_y = images
    diff_pipe = _tabularized(backend, statistics=False).fit(img_ctx, img_y_ctx)
    args = (diff_pipe, img_x.iloc[:2], img_y[:2], img_ctx, img_y_ctx)
    default_input = interp.explain_context(
        *args, method="gradient", at="input", through_encoders=None
    )
    explicit_true = interp.explain_context(
        *args, method="gradient", at="input", through_encoders=True
    )
    np.testing.assert_array_equal(default_input.values, explicit_true.values)
    with pytest.raises(ValueError, match=r"at='input'.*through_encoders=False"):
        interp.explain_context(
            *args, method="gradient", at="input", through_encoders=False
        )
    at_none_default = interp.explain_context(
        *args, method="gradient", at=None, through_encoders=None
    )
    at_none_false = interp.explain_context(
        *args, method="gradient", at=None, through_encoders=False
    )
    np.testing.assert_array_equal(at_none_default.values, at_none_false.values)


@pytest.mark.filterwarnings("ignore::lazy.EnsembleSizeWarning")
def test_ensemble_mixed_stages_reports_all_barriers_and_title(backend, numbers):
    X_context, y_context, X, y = numbers
    m1 = lazy.LazyPipeline([("b1", _BarrierStep()), ("model", backend())])
    m2 = lazy.LazyPipeline(
        [("b2", _BarrierStep()), ("model", backend(random_state=1))]
    )
    ens = lazy.LazyEnsembleModel([m1, m2]).fit(X_context, y_context)
    n1, n2 = list(ens.named_estimators_)
    with pytest.raises(ValueError) as err:
        interp.explain(
            ens, X, y, X_context, y_context, method="gradient", at="input"
        )
    message = str(err.value)
    assert f"{n1}__b1" in message
    assert f"{n2}__b2" in message
    assert message.count(f"{n1}__b1") == 1
    assert message.count(f"{n2}__b2") == 1
    assert "in member" not in message

    with pytest.warns(lazy.LazyWarning, match="barrier to gradients"):
        stopped = interp.explain(
            ens, X, y, X_context, y_context, method="gradient", at=None
        )
    assert stopped.stage == f"{n1}__b1, {n2}__b2"
    imp_plot = stopped.plot()
    row_plot = stopped.plot_row(0)
    try:
        imp_title = imp_plot.figure._suptitle.get_text()
        row_title = row_plot.figure._suptitle.get_text()
        assert "at the input" not in imp_title
        assert "at the input" not in row_title
        assert "b1" in imp_title and "b2" in imp_title
        assert "b1" in row_title and "b2" in row_title
    finally:
        plt.close(imp_plot.figure)
        plt.close(row_plot.figure)

    clean = lazy.LazyPipeline(
        [
            ("scale", preprocessing.StandardScaler()),
            ("model", backend(random_state=1)),
        ]
    )
    mixed = lazy.LazyEnsembleModel([m1, clean]).fit(X_context, y_context)
    mn1, mn2 = list(mixed.named_estimators_)
    with pytest.warns(lazy.LazyWarning, match="barrier to gradients"):
        mixed_stopped = interp.explain(
            mixed, X, y, X_context, y_context, method="gradient", at=None
        )
    assert mixed_stopped.stage == f"{mn1}__b1, {mn2}__input"
    mixed_plot = mixed_stopped.plot()
    try:
        assert "at the input" not in mixed_plot.figure._suptitle.get_text()
        mixed_attrs = mixed_stopped.importance().attrs
        assert [b.step for b in mixed_attrs["barriers"]] == [f"{mn1}__b1"]
        assert f"{mn1}__b1" in mixed_plot.caption
    finally:
        plt.close(mixed_plot.figure)


def test_linear_pool_path_drops_zero_weight_flattens_and_matches_ensemble():
    from lazy import _paths  # noqa: PLC0415 - beside torch.
    from lazy.models import _differentiable  # noqa: PLC0415 - as above.
    from lazy.models import ensemble  # noqa: PLC0415 - as above.

    edges_a = np.array([0.0, 2.0, 4.0])
    edges_b = np.array([1.0, 3.0, 6.0])
    edges_c = np.array([2.0, 5.0, 8.0])
    masses_a = np.array([[0.3, 0.7], [0.8, 0.2]])
    masses_b = np.array([[0.4, 0.6], [0.1, 0.9]])
    masses_c = np.array([[0.9, 0.1], [0.5, 0.5]])
    grid = lazy.Grid.linear(0.0, 8.0, 16, normalization="histogram")

    ha = _differentiable.TorchHistogram(
        edges_a, torch.log(torch.tensor(masses_a))
    )
    hb = _differentiable.TorchHistogram(
        edges_b, torch.log(torch.tensor(masses_b))
    )
    hc = _differentiable.TorchHistogram(
        edges_c, torch.log(torch.tensor(masses_c))
    )
    nested = _differentiable.TorchMixture((hb, hc), np.array([0.25, 0.75]))
    zero = _differentiable.TorchHistogram(
        np.array([10.0, 12.0, 14.0]),
        torch.log(torch.tensor([[0.5, 0.5], [0.5, 0.5]])),
    )
    weights = np.array([0.4, 0.6, 0.0])
    pooled = _paths._pool((ha, nested, zero), weights, "linear", grid)
    assert isinstance(pooled, _differentiable.TorchMixture)
    assert len(pooled.parts) == 3
    assert all(
        not isinstance(p, _differentiable.TorchMixture) for p in pooled.parts
    )
    np.testing.assert_allclose(pooled.weights, [0.4, 0.15, 0.45], rtol=1e-12)

    da = lazy.distributions.HistogramDistribution(edges_a, masses_a)
    db = lazy.distributions.HistogramDistribution(edges_b, masses_b)
    dc = lazy.distributions.HistogramDistribution(edges_c, masses_c)
    d_nested = lazy.distributions.MixtureDistribution(
        (db, dc), np.array([0.25, 0.75])
    )
    d_zero = lazy.distributions.HistogramDistribution(
        np.array([10.0, 12.0, 14.0]), np.array([[0.5, 0.5], [0.5, 0.5]])
    )
    expected = ensemble._pool((da, d_nested, d_zero), weights, "linear", grid)
    np.testing.assert_allclose(
        pooled.mean().detach().numpy(), expected.mean(), rtol=1e-12, atol=1e-12
    )
    y = np.array([1.5, 3.5])
    np.testing.assert_allclose(
        pooled.log_prob(y).detach().numpy(),
        np.log(np.diag(expected.pdf(y))),
        rtol=1e-12,
        atol=1e-12,
    )


def test_torch_mixture_log_prob_gradients_partial_and_all_zero_density():
    from lazy.models import _differentiable  # noqa: PLC0415 - beside torch.

    # Histograms: row 0 hits both, row 1 hits only first, row 2 hits neither.
    edges_a = np.array([0.0, 2.0, 4.0])
    edges_b = np.array([2.0, 4.0, 6.0])
    log_a = torch.log(
        torch.tensor([[0.4, 0.6], [0.7, 0.3], [0.5, 0.5]], dtype=torch.float64)
    ).requires_grad_(True)
    log_b = torch.log(
        torch.tensor([[0.2, 0.8], [0.3, 0.7], [0.5, 0.5]], dtype=torch.float64)
    ).requires_grad_(True)
    y = np.array([3.0, 1.0, 9.0])
    weights = np.array([0.3, 0.7])
    mix_h = _differentiable.TorchMixture(
        (
            _differentiable.TorchHistogram(edges_a, log_a),
            _differentiable.TorchHistogram(edges_b, log_b),
        ),
        weights,
    )
    lp = mix_h.log_prob(y)
    assert torch.isfinite(lp[:2]).all()
    assert lp[2] == -np.inf
    grad_a, grad_b = torch.autograd.grad(lp.sum(), (log_a, log_b))
    assert torch.isfinite(grad_a).all() and torch.isfinite(grad_b).all()
    assert torch.all(grad_b[1] == 0.0)
    assert torch.all(grad_a[2] == 0.0) and torch.all(grad_b[2] == 0.0)

    eps = 1e-6
    for row in (0, 1):
        for col in range(2):
            for idx, (param, grad) in enumerate(
                ((log_a, grad_a), (log_b, grad_b))
            ):
                plus = param.detach().clone()
                minus = param.detach().clone()
                plus[row, col] += eps
                minus[row, col] -= eps
                pair_plus = (
                    (plus, log_b.detach())
                    if idx == 0
                    else (log_a.detach(), plus)
                )
                pair_minus = (
                    (minus, log_b.detach())
                    if idx == 0
                    else (log_a.detach(), minus)
                )
                with torch.no_grad():
                    f_plus = _differentiable.TorchMixture(
                        (
                            _differentiable.TorchHistogram(
                                edges_a, pair_plus[0]
                            ),
                            _differentiable.TorchHistogram(
                                edges_b, pair_plus[1]
                            ),
                        ),
                        weights,
                    ).log_prob(y)[row]
                    f_minus = _differentiable.TorchMixture(
                        (
                            _differentiable.TorchHistogram(
                                edges_a, pair_minus[0]
                            ),
                            _differentiable.TorchHistogram(
                                edges_b, pair_minus[1]
                            ),
                        ),
                        weights,
                    ).log_prob(y)[row]
                fd = (f_plus - f_minus) / (2.0 * eps)
                np.testing.assert_allclose(
                    float(grad[row, col]), float(fd), rtol=1e-6, atol=1e-7
                )

    # Quantiles: row 0 hits both, row 1 hits only first, row 2 hits neither.
    levels = np.array([0.0, 0.5, 1.0])
    qa = torch.tensor(
        [[0.0, 2.0, 4.0], [0.0, 2.0, 4.0], [0.0, 2.0, 4.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    qb = torch.tensor(
        [[1.0, 3.0, 5.0], [2.5, 4.0, 6.0], [2.0, 4.0, 6.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    yq = np.array([2.5, 1.0, 9.0])
    mix_q = _differentiable.TorchMixture(
        (
            _differentiable.TorchQuantiles(levels, qa),
            _differentiable.TorchQuantiles(levels, qb),
        ),
        weights,
    )
    lpq = mix_q.log_prob(yq)
    assert torch.isfinite(lpq[:2]).all()
    assert lpq[2] == -np.inf
    gqa, gqb = torch.autograd.grad(lpq.sum(), (qa, qb))
    assert torch.isfinite(gqa).all() and torch.isfinite(gqb).all()
    assert torch.all(gqb[1] == 0.0)
    assert torch.all(gqa[2] == 0.0) and torch.all(gqb[2] == 0.0)

    for row in (0, 1):
        for col in range(3):
            for idx, (param, grad) in enumerate(((qa, gqa), (qb, gqb))):
                plus = param.detach().clone()
                minus = param.detach().clone()
                plus[row, col] += eps
                minus[row, col] -= eps
                pair_plus = (
                    (plus, qb.detach()) if idx == 0 else (qa.detach(), plus)
                )
                pair_minus = (
                    (minus, qb.detach()) if idx == 0 else (qa.detach(), minus)
                )
                with torch.no_grad():
                    fq_plus = _differentiable.TorchMixture(
                        (
                            _differentiable.TorchQuantiles(
                                levels, pair_plus[0]
                            ),
                            _differentiable.TorchQuantiles(
                                levels, pair_plus[1]
                            ),
                        ),
                        weights,
                    ).log_prob(yq)[row]
                    fq_minus = _differentiable.TorchMixture(
                        (
                            _differentiable.TorchQuantiles(
                                levels, pair_minus[0]
                            ),
                            _differentiable.TorchQuantiles(
                                levels, pair_minus[1]
                            ),
                        ),
                        weights,
                    ).log_prob(yq)[row]
                fd = (fq_plus - fq_minus) / (2.0 * eps)
                np.testing.assert_allclose(
                    float(grad[row, col]), float(fd), rtol=1e-6, atol=1e-7
                )


def test_explain_gradient_linear_pool_with_zero_weight_member(backend, numbers):
    ens = lazy.LazyEnsembleModel(
        [
            backend(random_state=0),
            backend(random_state=1),
            backend(random_state=2),
        ],
        weights=[0.3, 0.7, 0.0],
        pooling="linear",
    ).fit(*numbers[:2])
    grad = _explain(ens, numbers, method="gradient")
    assert np.isfinite(grad.values).all()


def test_importance_attrs_and_caption_record_barriers_sum_error_and_gap(
    backend, numbers
):
    X_context, y_context, X, y = numbers
    model = lazy.LazyPipeline(
        [("barrier", _BarrierStep()), ("model", backend())]
    ).fit(X_context, y_context)
    with pytest.warns(lazy.LazyWarning, match="barrier to gradients"):
        ig = interp.explain(
            model,
            X,
            y,
            X_context,
            y_context,
            metric=["cde_loss", "nll"],
            method="integrated_gradients",
            n_steps=4,
            at=None,
        )
    imp = ig.importance(metric="nll")
    assert [b.step for b in imp.attrs["barriers"]] == ["barrier"]
    expected_se = float(np.nanmax(np.abs(ig.sum_error[1])))
    assert imp.attrs["sum_error"] == {"nll": expected_se}
    drawn = ig.plot(metric="nll")
    try:
        assert (
            "The gradient stops at the step barrier, so the bars are for the"
            " columns that enter the model after it." in drawn.caption
        )
        assert (
            "On any row, the attributions miss the change of the metric by at"
            f" most {expected_se:.2g} (NLL)." in drawn.caption
        )
        assert "sum_error" not in drawn.caption
        assert "smoothing_gap" not in drawn.caption
    finally:
        plt.close(drawn.figure)

    removal = interp.explain(
        model, X, y, X_context, y_context, metric="nll", method="permutation"
    )
    rem_imp = removal.importance()
    assert rem_imp.attrs["barriers"] == ()
    assert rem_imp.attrs["sum_error"] is None
    assert rem_imp.attrs["smoothing_gap"] is None
    rem_plot = removal.plot()
    try:
        assert "barrier" not in rem_plot.caption
        assert "sum_error" not in rem_plot.caption
        assert "smoothing_gap" not in rem_plot.caption
    finally:
        plt.close(rem_plot.figure)

    synthetic = interp.Explanation(
        "gradient",
        ig.metrics,
        ig.feature_names,
        ig.values,
        ig.full_values,
        None,
        None,
        levels=ig.levels,
        barriers=(
            interp.Barrier("b_step", "no gradient"),
            interp.Barrier("c_step", "no gradient"),
        ),
        smoothing_gap=np.array([[0.1, -0.25], [0.05, 0.0]]),
    )
    syn_imp = synthetic.importance(metric="cde_loss")
    assert syn_imp.attrs["smoothing_gap"] == {"cde_loss": 0.25}
    syn_plot = synthetic.plot(metric="cde_loss", kind="violin")
    try:
        title = " ".join(syn_plot.figure._suptitle.get_text().split())
        assert "at different steps" in title
        assert (
            "The gradient stops at the steps b_step, c_step, so the violins"
            " are for the columns that enter the model after each barrier."
            in syn_plot.caption
        )
        assert (
            "Smoothing the model's ranks moves the metric by at most 0.25"
            " (CDE loss)." in syn_plot.caption
        )
        assert "smoothing_gap" not in syn_plot.caption
        assert "cde_loss" not in syn_plot.caption
    finally:
        plt.close(syn_plot.figure)

    bee_plot = synthetic.plot(metric="cde_loss", kind="beeswarm")
    try:
        assert "so the dots are for the columns" in bee_plot.caption
    finally:
        plt.close(bee_plot.figure)
