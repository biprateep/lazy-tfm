# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The differentiable forward pass that every backend may offer.

Each backend's own pass is tested beside it (``test_tabpfn.py``); here are
the base class's checks and the torch densities.
"""

import functools
import itertools
import math
import types

import fakes
from fakes import causilo as fake_causilo
import numpy as np
import pytest
from scipy import optimize
from scipy import special
from scipy import stats
import standins

from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics
from lazy.models import _differentiable
from lazy.models import _transforms
from lazy.models import registry

torch = pytest.importorskip("torch")


def test_a_torch_histogram_has_the_log_density_of_its_numpy_twin():
    # Zero-width buckets inside and at the end: the last edge closes the
    # last bucket of non-zero width.
    edges = np.array([0.0, 1.0, 1.0, 3.0, 4.0, 4.0])
    masses = np.array([[0.2, 0.0, 0.5, 0.3, 0.0], [0.1, 0.0, 0.1, 0.8, 0.0]])
    twin = distributions.HistogramDistribution(edges, masses)
    histogram = _differentiable.TorchHistogram(
        edges, torch.log(torch.tensor(masses))
    )
    for y in ([0.5, 4.0], [1.0, 3.5], [-1.0, 4.5], [3.0, 0.0]):
        with np.errstate(divide="ignore"):  # A density of 0 logs to -inf.
            expected = np.log(np.diag(twin.pdf(y)))
        np.testing.assert_allclose(histogram.log_prob(y).numpy(), expected)


def test_the_mean_fill_is_scikit_learns_imputer_with_no_gradient_in_a_gap():
    impute = pytest.importorskip("sklearn.impute")
    nan = np.nan
    # The last column has no value in the context.
    context = np.array(
        [[1.0, nan, nan], [3.0, 2.0, nan], [nan, 4.0, nan], [5.0, 6.0, nan]]
    )
    query = np.array([[nan, 1.0, 7.0], [2.0, nan, nan]])
    imputer = impute.SimpleImputer(keep_empty_features=True).fit(context)
    context_t = torch.tensor(context, requires_grad=True)
    query_t = torch.tensor(query, requires_grad=True)
    filled = _differentiable.mean_filled(context_t, query_t)
    for got, part in zip(filled, (context, query), strict=True):
        np.testing.assert_array_equal(
            got.detach().numpy(), imputer.transform(part)
        )
    sum(part.sum() for part in filled).backward()
    # A missing cell reads nothing. A present context cell counts once
    # itself, and 1/3 for each of the two cells its column's mean fills.
    np.testing.assert_array_equal(query_t.grad.numpy(), ~np.isnan(query))
    np.testing.assert_allclose(
        context_t.grad.numpy(),
        np.where(np.isnan(context), 0.0, [[1 + 2 / 3, 1 + 2 / 3, 0.0]]),
        rtol=1e-15,
    )


def test_the_yeo_johnson_transform_is_scipys():
    x = np.linspace(-5.0, 5.0, 41)
    # Each branch: a power of 0 for the positive values, of 2 for the
    # negative, and others.
    lmbda = np.array([0.0, 0.7, 2.0, -1.3])
    got = _differentiable.yeo_johnson(
        torch.tensor(np.tile(x[:, None], (1, 4))), torch.tensor(lmbda)
    )
    for column, power in enumerate(lmbda):
        np.testing.assert_allclose(
            got[:, column].numpy(),
            stats.yeojohnson(x, power),
            rtol=1e-14,
            atol=1e-15,
        )


def test_the_yeo_johnson_power_has_the_gradient_of_its_refit():
    rng = np.random.default_rng(4)
    # A skewed column; one with values at exactly 0, where sign(x) has no
    # derivative; and one near 1e100, whose powered variance near 1e200
    # would overflow the square that autograd of its log forms.
    zeros = rng.normal(size=50)
    zeros[[0, 17]] = 0.0
    scales = np.array([1.0, 1.0, 1.0, 1e100])
    # A finite difference across 0 errs by its step times the jump in
    # psi's third derivative there, so that column takes a smaller step.
    steps = np.array([1e-4, 1e-4, 1e-6, 1e-4]) * scales
    x = (
        np.column_stack(
            [
                rng.normal(size=50),
                np.exp(rng.normal(size=50)),
                zeros,
                rng.normal(size=50),
            ]
        )
        * scales
    )
    fitted = np.array([stats.yeojohnson_normmax(column) for column in x.T])
    assert not _differentiable.yeo_johnson_lambda(
        torch.tensor(x), fitted
    ).requires_grad
    context = torch.tensor(x, requires_grad=True)
    lmbda = _differentiable.yeo_johnson_lambda(context, fitted)
    np.testing.assert_array_equal(lmbda.detach().numpy(), fitted)

    def maximum(values):
        """Where the log-likelihood's slope is 0, to float64 precision.

        The slope in closed form, -n/2 dvar/dlmbda / var + sum(sign(x)
        log1p|x|), each value's dpsi/dlmbda that of (expm1(p a) / p) in
        its power p, lmbda or 2 - lmbda, where a = log1p|x|: brent's
        maximum, scipy's, stops at about 1e-8, too coarse for a finite
        difference.
        """
        log1p = np.log1p(np.abs(values))
        sign = np.where(values >= 0, 1.0, -1.0)

        def slope(power):
            p = np.where(values >= 0, power, 2 - power)
            psi = sign * np.expm1(p * log1p) / p
            dpsi = (p * log1p * np.exp(p * log1p) - np.expm1(p * log1p)) / p**2
            centered = psi - psi.mean()
            dvar = 2 * (centered * dpsi).mean()
            return (
                -len(values) / 2 * dvar / (centered**2).mean()
                + (np.sign(values) * log1p).sum()
            )

        start = stats.yeojohnson_normmax(values)
        return optimize.brentq(slope, start - 0.5, start + 0.5, xtol=1e-15)

    for column, step in enumerate(steps):
        (gradient,) = torch.autograd.grad(
            lmbda[column], context, retain_graph=True
        )
        # Another column's values do not move this column's power.
        others = np.arange(len(scales)) != column
        assert (gradient[:, others] == 0).all()
        for row in (0, 17, 33):
            up, down = x[:, column].copy(), x[:, column].copy()
            up[row] += step
            down[row] -= step
            difference = (maximum(up) - maximum(down)) / (2 * step)
            # Measured within 1.6e-7 of the finite difference, and within
            # 6e-6 near 1e100, where brent's maximum is coarser.
            np.testing.assert_allclose(
                gradient[row, column].item(), difference, rtol=1e-5
            )


def test_a_power_off_its_maximum_or_of_a_constant_column_takes_no_gradient():
    rng = np.random.default_rng(4)
    x = np.column_stack([np.exp(rng.normal(size=50)), np.full(50, 0.3)])
    # The first power is not the first column's maximum, so the implicit
    # function theorem does not hold there; the second column is constant.
    fitted = np.array([stats.yeojohnson_normmax(x[:, 0]) + 0.5, 1.0])
    context = torch.tensor(x, requires_grad=True)
    lmbda = _differentiable.yeo_johnson_lambda(context, fitted)
    np.testing.assert_array_equal(lmbda.detach().numpy(), fitted)
    lmbda.sum().backward()
    np.testing.assert_array_equal(context.grad.numpy(), 0.0)


def test_standardizing_skips_a_gap_and_gives_it_no_gradient():
    nan = np.nan
    # The last column has no value in the context.
    context = np.array(
        [[1.0, nan, nan], [3.0, 2.0, nan], [nan, 4.0, nan], [5.0, 6.0, nan]]
    )
    query = np.array([[nan, 1.0, 7.0], [2.0, nan, nan]])
    eps = 1e-6
    with np.errstate(all="ignore"):
        mean = np.nan_to_num(np.nanmean(context, axis=0))
        std = np.nan_to_num(np.nanstd(context, axis=0)) + eps
    context_t = torch.tensor(context, requires_grad=True)
    query_t = torch.tensor(query, requires_grad=True)
    scaled = _differentiable.standardized(context_t, query_t, eps)
    for got, part in zip(scaled, (context, query), strict=True):
        np.testing.assert_allclose(
            got.detach().numpy(), (part - mean) / std, rtol=1e-14
        )

    def total(context, query, columns=slice(None)):
        """The sum of the present z-scores of ``columns``."""
        parts = _differentiable.standardized(context, query, eps)
        return sum(part[:, columns].nansum() for part in parts)

    total(context_t, query_t).backward()
    # A query cell counts 1/std; a missing cell nothing.
    np.testing.assert_allclose(
        query_t.grad.numpy(),
        np.where(np.isnan(query), 0.0, 1 / std),
        rtol=1e-14,
    )
    fakes.assert_no_gradient_in_gaps(context_t.grad, context)
    # A present context cell's gradient is the central difference. The
    # empty last column, scaled by eps alone, reads no other column, and its
    # 7e6 would round the difference away.
    step = 1e-6
    for cell in zip(*np.nonzero(~np.isnan(context)), strict=True):
        shifted = [context.copy(), context.copy()]
        shifted[0][cell] += step
        shifted[1][cell] -= step
        up, down = (
            float(total(torch.tensor(part), torch.tensor(query), slice(2)))
            for part in shifted
        )
        np.testing.assert_allclose(
            context_t.grad.numpy()[cell], (up - down) / (2 * step), atol=1e-6
        )


def test_a_backend_without_a_rule_for_missing_values_refuses_them(
    monkeypatch,
):
    model, X, y, queries = _fake(
        "tabpfn", monkeypatch, transforms=("none",), outlier_threshold=None
    )
    monkeypatch.setattr(type(model), "differentiable_missing", False)
    context = torch.tensor(X)
    context[0, 1] = float("nan")
    with pytest.raises(ValueError, match="no rule for a missing value"):
        model._differentiable_density(torch.tensor(queries), context, y)


def test_a_value_in_an_empty_bucket_leaves_finite_gradients():
    log_masses = torch.log(torch.tensor([[0.5, 0.0, 0.5]])).requires_grad_()
    histogram = _differentiable.TorchHistogram(
        np.array([0.0, 1.0, 2.0, 3.0]), log_masses
    )
    mixture = _differentiable.TorchMixture((histogram,), np.array([1.0]))
    log_density = mixture.log_prob([1.5])
    log_density.sum().backward()
    assert log_density.item() == -np.inf
    assert log_masses.grad.isfinite().all()


def test_a_torch_mixture_weights_its_parts():
    edges = np.array([0.0, 1.0, 2.0])
    parts = tuple(
        _differentiable.TorchHistogram(
            edges, torch.log(torch.tensor(m, dtype=torch.float64))
        )
        for m in ([[0.5, 0.5]], [[0.9, 0.1]])
    )
    mixture = _differentiable.TorchMixture(parts, np.array([0.25, 0.75]))
    expected = np.log(0.25 * 0.5 + 0.75 * 0.9)
    np.testing.assert_allclose(mixture.log_prob([0.5]).numpy(), [expected])


def test_a_backend_without_the_pass_says_so():
    X = np.random.default_rng(0).normal(size=(30, 2))
    model = standins.HistogramStandIn(n_estimators=2, progress=False)
    model.fit(X, X[:, 0])
    tensor = torch.tensor(X)
    with pytest.raises(NotImplementedError, match="no differentiable"):
        model._differentiable_density(tensor, tensor, X[:, 0])


def _fake(name, monkeypatch, **params):
    """A backend's fake fitted on 40 rows, with 20 more as queries."""
    rng = np.random.default_rng(1)
    X = rng.lognormal(size=(60, 3))
    y = X[:, 0] + 0.1 * rng.normal(size=60)
    model = fakes.install(name, monkeypatch)(
        n_estimators=4, device="cpu", progress=False, **params
    ).fit(X[:40], y[:40])
    return model, X[:40], y[:40], X[40:]


def _scale(y):
    """The targets' scale, as explain's context check measures it.

    A mean near 0 differs from predict's by float32 rounding of values at
    this scale, so a tolerance relative to the mean alone is too tight.
    """
    return np.std(y) + np.abs(np.mean(y))


@pytest.mark.parametrize(
    "params",
    [
        {"version": "v3", "transforms": "auto"},
        {"version": "v2.5", "transforms": "auto"},
        {"transforms": ("none+original",)},
    ],
)
def test_a_transform_of_the_models_own_package_is_refused(monkeypatch, params):
    model, X, y, queries = _fake("tabpfn", monkeypatch, **params)
    with pytest.raises(ValueError, match="TabPFN.s own package applies"):
        model._differentiable_density(torch.tensor(queries), torch.tensor(X), y)


@pytest.mark.parametrize(
    "params",
    [
        {"transforms": "auto"},
        {"transforms": ("none",), "outlier_threshold": 3.0},
    ],
)
def test_tabpfns_default_recipe_and_soft_clip_run_as_predict_runs_them(
    monkeypatch, params
):
    model, X, y, queries = _fake("tabpfn", monkeypatch, **params)
    queries[0, 1] = 50.0  # Beyond the clip's bounds.
    query = torch.tensor(queries, requires_grad=True)
    density = model._differentiable_density(query, torch.tensor(X), y)
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        model.predict_distribution(queries).mean(),
        rtol=1e-5,
        atol=1e-6 * _scale(y),
    )
    density.mean().sum().backward()
    assert query.grad.isfinite().all() and query.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "transforms",
    [
        ("power",),
        ("quantile", "quantile_uniform+original"),
        ("robust", "quantile_rtdl", "none"),
    ],
)
def test_the_pass_runs_through_the_transforms_that_lazy_applies(
    monkeypatch, transforms
):
    model, X, y, queries = _fake(
        "tabpfn", monkeypatch, transforms=transforms, outlier_threshold=None
    )
    assert any(t is not None for t in model.transformers_)
    query = torch.tensor(queries, requires_grad=True)
    density = model._differentiable_density(query, torch.tensor(X), y)
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        model.predict_distribution(queries).mean(),
        rtol=1e-4,
        atol=1e-6 * _scale(y),
    )
    density.mean().sum().backward()
    assert query.grad.isfinite().all() and query.grad.abs().sum() > 0


def test_the_soft_clip_gives_a_tensor_what_it_gives_an_array():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    X[:, 2] = np.nan  # No standard deviation: the column passes through.
    queries = np.array([[0.0, 40.0, 1.0], [-30.0, 0.5, -7.0]])
    clip = _transforms.SoftClip(2.0).fit(X)
    point = torch.tensor(queries, requires_grad=True)
    clipped = clip.transform(point)
    np.testing.assert_allclose(
        clipped.detach().numpy(), clip.transform(queries)
    )
    clipped.sum().backward()
    # Beyond a bound, the slope is that of the logarithm of the magnitude.
    assert point.grad[0, 1].item() == pytest.approx(1 / 41)
    assert point.grad[1, 0].item() == pytest.approx(1 / 31)
    assert point.grad[:, 2].tolist() == [1.0, 1.0]


def test_a_context_of_another_size_is_refused(monkeypatch):
    model, X, y, X_test = _fake(
        "tabpfn",
        monkeypatch,
        version="v3",
        transforms=("none",),
        outlier_threshold=None,
    )
    with pytest.raises(ValueError, match="n_context_"):
        model._differentiable_density(
            torch.tensor(X_test), torch.tensor(X[:10]), y[:10]
        )


def test_torch_quantiles_have_the_log_density_of_their_numpy_twin():
    levels = np.array([0.1, 0.3, 0.5, 0.9])
    # Rows: plain; a tie inside; a tie at each end, so a tail takes the
    # nearest non-zero spacing; values out of order, made monotone.
    locs = np.array(
        [
            [0.0, 1.0, 2.0, 4.0],
            [0.0, 1.0, 1.0, 4.0],
            [1.0, 1.0, 2.0, 2.0],
            [0.0, 2.0, 1.0, 4.0],
        ]
    )
    twin = distributions.QuantileDistribution(levels, locs)
    quantiles = _differentiable.TorchQuantiles(
        levels, torch.tensor(locs, dtype=torch.float64)
    )
    for y in (
        [-0.5, -0.9, 0.5, 2.5],
        [1.0, 1.0, 2.0, 6.5],
        [4.5, 5.0, 2.9, -2.1],
    ):
        with np.errstate(divide="ignore"):  # A density of 0 logs to -inf.
            expected = np.log(np.diag(twin.pdf(y)))
        np.testing.assert_allclose(quantiles.log_prob(y).numpy(), expected)


def test_torch_quantiles_average_as_their_numpy_twins():
    levels = np.array([0.25, 0.5, 0.75])
    parts = [np.array([[0.0, 1.0, 2.0]]), np.array([[1.0, 3.0, 4.0]])]
    expected = distributions.QuantileDistribution.average(
        [distributions.QuantileDistribution(levels, p) for p in parts],
        [0.25, 0.75],
    )
    average = _differentiable.TorchQuantiles.average(
        [
            _differentiable.TorchQuantiles(levels, torch.tensor(p))
            for p in parts
        ],
        np.array([0.25, 0.75]),
    )
    np.testing.assert_allclose(average.locs.numpy(), expected.locs)


def test_torch_quantiles_at_other_levels_are_not_averaged():
    parts = [
        _differentiable.TorchQuantiles(levels, torch.zeros(1, 2))
        for levels in (np.array([0.25, 0.75]), np.array([0.2, 0.8]))
    ]
    with pytest.raises(ValueError, match="same levels"):
        _differentiable.TorchQuantiles.average(parts, np.array([0.5, 0.5]))


def test_torch_quantiles_trim_as_their_numpy_twins():
    levels = np.array([0.25, 0.5, 0.75])
    parts = [np.array([[v, v + 1.0, v + 3.0]]) for v in (0.0, 1.0, 9.0, -4.0)]
    expected = distributions.QuantileDistribution.trimmed_average(
        [distributions.QuantileDistribution(levels, p) for p in parts], 0.3
    )
    trimmed = _differentiable.TorchQuantiles.trimmed_average(
        [
            _differentiable.TorchQuantiles(levels, torch.tensor(p))
            for p in parts
        ],
        0.3,
    )
    np.testing.assert_allclose(trimmed.locs.numpy(), expected.locs)


def _twins():
    """Torch densities and their numpy twins, from leaves with gradients.

    A histogram with zero-width buckets, inside and at the end; quantiles
    with ties, a row of equal values and values out of order; a mixture of
    a histogram with buckets of its own and one on the grid's own edges.
    """
    edges = np.array([0.0, 1.0, 1.0, 3.0, 4.0, 4.0])
    masses = np.array([[0.2, 0.1, 0.4, 0.3, 0.0], [0.1, 0.0, 0.1, 0.7, 0.1]])
    log_masses = torch.log(torch.tensor(masses)).requires_grad_()
    probabilities = torch.exp(log_masses).detach().numpy()
    yield (
        _differentiable.TorchHistogram(edges, log_masses),
        distributions.HistogramDistribution(edges, probabilities),
        [log_masses],
    )
    levels = np.array([0.1, 0.3, 0.5, 0.9])
    locs = np.array(
        [[0.0, 1.0, 1.0, 4.0], [2.0, 2.0, 2.0, 2.0], [0.5, 2.0, 1.0, 3.5]]
    )
    leaf = torch.tensor(locs, requires_grad=True)
    yield (
        _differentiable.TorchQuantiles(levels, leaf),
        distributions.QuantileDistribution(levels, locs),
        [leaf],
    )
    own = np.linspace(-1.0, 5.0, 7)
    parts = [(edges, masses), (own, np.full((2, 6), 1.0 / 6.0))]
    leaves = [torch.log(torch.tensor(m)).requires_grad_() for _, m in parts]
    weights = np.array([0.25, 0.75])
    yield (
        _differentiable.TorchMixture(
            tuple(
                _differentiable.TorchHistogram(e, leaf)
                for (e, _), leaf in zip(parts, leaves, strict=True)
            ),
            weights,
        ),
        distributions.MixtureDistribution(
            tuple(
                distributions.HistogramDistribution(
                    e, torch.exp(leaf).detach().numpy()
                )
                for (e, _), leaf in zip(parts, leaves, strict=True)
            ),
            weights,
        ),
        leaves,
    )


_GRIDS = [
    grid_lib.Grid.linear(-1.0, 5.0, 6, normalization="trapezoid"),
    grid_lib.Grid.linear(-1.0, 5.0, 6, normalization="histogram"),
    grid_lib.Grid.linear(0.5, 3.0, 9, normalization="trapezoid"),
]


@pytest.mark.parametrize("grid", _GRIDS, ids=["trapezoid", "own", "inner"])
def test_torch_densities_have_the_grid_statistics_of_their_numpy_twins(grid):
    for density, twin, _ in _twins():
        y = np.linspace(-2.0, 6.0, density.mean().shape[0])
        on_grid = density.on_grid(grid)
        pit, terms = metrics._row_terms(
            y, grid, on_grid, metrics.DENSITY_SCORES
        )
        expected = twin.on_grid(grid)
        cde, twin_pit, crps, nll = metrics.per_object_metrics(y, grid, expected)
        np.testing.assert_allclose(on_grid.detach().numpy(), expected)
        np.testing.assert_allclose(density.mean().detach().numpy(), twin.mean())
        for ours, twin_terms in [
            (terms["cde_loss"], cde),
            (pit, twin_pit),
            (terms["crps"], crps),
            (terms["nll"], nll),
        ]:
            np.testing.assert_allclose(
                ours.detach().numpy(), twin_terms, atol=1e-12
            )


@pytest.mark.parametrize("grid", _GRIDS, ids=["trapezoid", "own", "inner"])
def test_the_grid_statistics_of_torch_densities_have_gradients(grid):
    for density, _, leaves in _twins():
        y = np.linspace(0.7, 2.8, density.mean().shape[0])
        _, terms = metrics._row_terms(
            y, grid, density.on_grid(grid), metrics.DENSITY_SCORES
        )
        for statistic in (
            terms["cde_loss"],
            terms["crps"],
            terms["nll"],
            density.mean(),
        ):
            gradients = torch.autograd.grad(
                statistic.sum(), leaves, retain_graph=True, allow_unused=True
            )
            flat = torch.cat([g.ravel() for g in gradients if g is not None])
            assert torch.isfinite(flat).all()
            assert flat.abs().sum() > 0


def test_a_context_that_moves_refuses_a_transform_fitted_on_the_context(
    monkeypatch,
):
    model, X, y, queries = _fake(
        "tabpfn", monkeypatch, transforms=("quantile",), outlier_threshold=None
    )
    tensors = torch.tensor(queries), torch.tensor(X)
    model._differentiable_density(*tensors, y)
    with pytest.raises(ValueError, match="would not follow a context that"):
        model._differentiable_density(*tensors, y, context_moves=True)


def _ranked_context():
    """Two columns' edges, as upstream summarizes a context of five rows.

    Column 0 holds 0, 1, 1, 2, 4, its edges 0, 1, 1, 2, 4, 4 (upstream
    repeats an edge when it has more edges than distinct values); column 1
    holds 3 five times. Returns the edges, the rows below and at most at
    each edge, all of shape (1, 2, 6), and column 0's distinct values with
    their multiplicities.
    """
    edges = torch.tensor(
        [[[0.0, 1, 1, 2, 4, 4], [3.0] * 6]], dtype=torch.float64
    )
    below = torch.tensor(
        [[[0.0, 1, 1, 3, 4, 4], [0.0] * 6]], dtype=torch.float64
    )
    at_most = torch.tensor(
        [[[1.0, 3, 3, 4, 5, 5], [5.0] * 6]], dtype=torch.float64
    )
    return (
        (edges, below, at_most),
        np.array([0.0, 1, 2, 4]),
        np.array([1, 2, 1, 1]),
    )


# Column 0 of _ranked_context has 4 distinct values and gaps 1, 1, 2, so its
# bandwidth is min(1/2, 4 / (2 m)) median gaps of 1, m = max(1, n_points -
# 1), or half the largest step of the query's path if more.
_SIX = [-1.0, 0.0, 0.7, 1.0, 3.0, 5.0]


@pytest.mark.parametrize(
    ("values", "n_points", "bandwidth"),
    [
        (_SIX, 1, [0.5] * 6),
        # 3 paths: -1 to 1, 0 to 3 and 0.7 to 5.
        (_SIX, 2, [1.0, 1.5, 2.15] * 2),
        # One path, whose largest step is 2.
        (_SIX, 6, [1.0] * 6),
        # One path of 8 steps of 1/4: min(1/2, 4 / 16) = 1/4 is more.
        (np.arange(9) / 4 - 0.5, 9, [0.25] * 9),
    ],
)
def test_soft_ranks_are_a_normal_cdf_at_each_distinct_context_value(
    values, n_points, bandwidth
):
    (edges, below, at_most), distinct, counts = _ranked_context()
    values = np.asarray(values)
    queries = torch.tensor(np.stack([values, values])[None])
    offsets = _differentiable.soft_rank_offsets(
        queries, edges, below, at_most, n_points
    ).numpy()[0]
    exact = ((values[:, None] > distinct) * counts).sum(1) + 0.5 * (
        (values[:, None] == distinct) * counts
    ).sum(1)
    z = (values[:, None] - distinct) / np.array(bandwidth)[:, None]
    soft = (stats.norm.cdf(z) * counts).sum(1)
    np.testing.assert_allclose(exact + offsets[0], soft, atol=1e-12)
    # Column 1 has one value, no gap to scale by: it stays exact.
    np.testing.assert_array_equal(offsets[1], 0.0)


def test_soft_ranks_have_the_gradient_of_their_values(monkeypatch):
    ranked, _, _ = _ranked_context()
    values = torch.tensor(
        [[[-0.3, 0.2, 0.9, 1.6, 3.1, 3.6], [2.0, 3.0, 3.5, 4.0, 9.0, 9.5]]],
        dtype=torch.float64,
        requires_grad=True,
    )

    def offsets(queries, n_points=1):
        return _differentiable.soft_rank_offsets(queries, *ranked, n_points)

    # The bandwidth of a path of several points moves with its values, and
    # is held constant: gradcheck takes paths of one point.
    assert torch.autograd.gradcheck(offsets, (values,))
    # 3 paths of 2 points per column, each with its own bandwidth.
    whole = offsets(values, 2)
    (gradient,) = torch.autograd.grad(whole.sum(), values)
    # One query value at a time, in the forward and the backward pass.
    monkeypatch.setattr(_differentiable, "_SOFT_RANK_BUDGET", 1)
    chunked = offsets(values, 2)
    np.testing.assert_array_equal(chunked.detach(), whole.detach())
    np.testing.assert_array_equal(
        torch.autograd.grad(chunked.sum(), values)[0], gradient
    )


def test_a_loaded_network_keeps_no_gradient_on_its_weights():
    torch = pytest.importorskip("torch")
    network = torch.nn.Linear(2, 1)
    members = [torch.nn.Linear(2, 1), torch.nn.Linear(2, 1)]
    pipeline = types.SimpleNamespace(model=torch.nn.Linear(2, 1))
    for loaded in (
        network,
        ("a config", network),
        (members, "a config"),
        pipeline,
    ):
        assert _differentiable.frozen_on_load(loaded) is loaded
    for module in (network, *members, pipeline.model):
        assert not any(p.requires_grad for p in module.parameters())


_BACKENDS = ("tabpfn", "tabicl", "limix", "kumo", "causilo", "tabfm")

_MIXTURE_ATOL = {"tabpfn": 1e-6, "limix": 1e-12, "tabfm": 1e-12}
"""How closely a mixture of single members' log-densities is the pass of
them together: TabPFN's members' log-probabilities are float32, upstream's
and its fake's alike, about 6e-8 of each, and their mean then rounds
otherwise than each alone's."""


def _backend(name, monkeypatch, tmp_path):
    """A backend's class on its fake, called with its fake's settings.

    Causilo's pass runs upstream's own code, on a small random network of
    Causilo 1.5.
    """
    if name != "causilo":
        return fakes.Backend(name, monkeypatch)
    fake_causilo.install_random_network(monkeypatch, tmp_path, "v1.5")
    return functools.partial(
        registry.ESTIMATORS["causilo"],
        version="v1.5",
        device="cpu",
        progress=False,
    )


def _two_groups(name, monkeypatch, tmp_path, transforms=("quantile", "none")):
    """A backend of 4 members in two groups, and a pass's arguments.

    Members 0 and 2 read a quantile transform that lazy applies, and members
    1 and 3 the backend's "none", so that the groups' members differ.

    Returns:
        A tuple (model, args, y): the fitted model, the pass's query,
        context and context targets, and the queries' targets.
    """
    rng = np.random.default_rng(1)
    X = rng.lognormal(size=(60, 3))
    y = X[:, 0] + 0.1 * rng.normal(size=60)
    model = _backend(name, monkeypatch, tmp_path)(
        n_estimators=4, transforms=transforms, outlier_threshold=None
    ).fit(X[:40], y[:40])
    args = (torch.tensor(X[40:]), torch.tensor(X[:40]), y[:40])
    return model, args, torch.tensor(y[40:])


def _values(density, y):
    """What a pass gives: its quantiles, or its log-density at ``y``."""
    if hasattr(density, "locs"):
        return density.locs.detach().numpy()
    return density.log_prob(y).detach().numpy()


@pytest.mark.parametrize("name", _BACKENDS)
def test_a_pass_that_names_every_member_is_the_pass_of_every_member(
    name, monkeypatch, tmp_path
):
    model, args, y = _two_groups(name, monkeypatch, tmp_path)
    every = model._differentiable_density(*args)
    named = model._differentiable_density(*args, members=[3, 0, 1, 2])
    np.testing.assert_array_equal(_values(named, y), _values(every, y))


@pytest.mark.parametrize(
    ("name", "members"),
    # One member of each group; and two of one group, but for TabFM, which
    # averages a group's members' logits, not their densities.
    [(name, [0, 1]) for name in _BACKENDS]
    + [(name, [0, 1, 3]) for name in _BACKENDS if name != "tabfm"],
)
def test_a_pass_of_some_members_is_the_ensemble_of_those_members(
    name, members, monkeypatch, tmp_path
):
    model, args, y = _two_groups(name, monkeypatch, tmp_path)
    some = _values(model._differentiable_density(*args, members=members), y)
    singles = np.array(
        [
            _values(model._differentiable_density(*args, members=[m]), y)
            for m in members
        ]
    )
    # The groups' members differ, so the test tells them apart.
    assert not np.allclose(singles[0], singles[1])
    if model.member_combination == "mixture":
        expected = np.logaddexp.reduce(singles, axis=0) - np.log(len(members))
        np.testing.assert_allclose(
            some, expected, rtol=0, atol=_MIXTURE_ATOL[name]
        )
        return
    if model.member_combination == "quantile_trimmed_average":
        cut = int(model._member_trim_fraction() * len(members))
        singles = np.sort(singles, axis=0)[cut : len(members) - cut]
    # TabICL averages a group's members in float32, as upstream does.
    np.testing.assert_allclose(
        some,
        singles.mean(axis=0),
        rtol=0,
        atol=1e-6 * np.abs(singles).max(),
    )


@pytest.mark.parametrize(
    "members", [[], [0, 99], [-1], [0, 0], [0.5], [True], [np.int64(4)]]
)
def test_a_pass_refuses_members_that_are_not_distinct_indices(
    members, monkeypatch, tmp_path
):
    model, args, _ = _two_groups("limix", monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="distinct indices"):
        model._differentiable_density(*args, members=members)


def test_a_pass_takes_numpys_integers_as_members(monkeypatch, tmp_path):
    model, args, y = _two_groups("limix", monkeypatch, tmp_path)
    np.testing.assert_array_equal(
        _values(model._differentiable_density(*args, members=[0, 2]), y),
        _values(
            model._differentiable_density(*args, members=np.array([0, 2])), y
        ),
    )


def _one_group(name, monkeypatch, tmp_path):
    """A backend of 4 members in one group, and a pass's arguments.

    On the backend's own recipe and 4 columns, where every backend runs 4
    members of its package that differ: on fewer columns, TabICL plans
    fewer orders of the columns than members, and under "none" Causilo
    runs one member for all.

    Returns:
        A tuple (model, args, y), as :func:`_two_groups`.
    """
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 4))
    y = X[:, 0] + np.sin(X[:, 1]) + 0.1 * rng.normal(size=60)
    model = _backend(name, monkeypatch, tmp_path)(
        n_estimators=4, transforms="auto", outlier_threshold=None
    ).fit(X[:40], y[:40])
    assert [group.n_members for group in model.member_groups_] == [4]
    args = (torch.tensor(X[40:]), torch.tensor(X[:40]), y[:40])
    return model, args, torch.tensor(y[40:])


def _histogram(density):
    """The histogram of a pass of one group, which may come as a mixture."""
    if isinstance(density, _differentiable.TorchMixture):
        (density,) = density.parts
    return density


@pytest.mark.parametrize("name", _BACKENDS)
def test_each_member_of_a_group_gives_a_pass_of_its_own(
    name, monkeypatch, tmp_path
):
    # A pass handed some members of a group runs those, and not the
    # group's first ones nor every one.
    model, args, y = _one_group(name, monkeypatch, tmp_path)
    singles = [
        _values(model._differentiable_density(*args, members=[m]), y)
        for m in range(4)
    ]
    for first, second in itertools.combinations(singles, 2):
        assert not np.allclose(first, second)


def _logit_average(model, singles):
    """TabFM's pass of members together, from their single passes.

    A member's density is a coarse level's softmax times a fine level's,
    each of its logits; members together average each level's logits. A
    member's log-masses give each level's log-softmax, which is its logits
    less a constant, so each level's mean of them is the mean logits less a
    constant, which a softmax drops.

    Args:
        model: The fitted TabFM, of one dither.
        singles: Each member's pass, a ``TorchHistogram``.

    Returns:
        The log-masses of the members together, shape (n_queries,
        n_buckets).
    """
    assert model.n_dither == 1
    _, _, fine = model._edges(model.y_context_, model._shifts()[0])
    bounds = np.cumsum([0, *(edges.size - 1 for edges in fine)])
    blocks = list(zip(bounds[:-1], bounds[1:], strict=True))
    masses = [
        _histogram(single).log_masses.detach().numpy() for single in singles
    ]
    coarse = [
        np.stack(
            [special.logsumexp(m[:, a:b], axis=1) for a, b in blocks], axis=1
        )
        for m in masses
    ]

    def log_softmax(logits):
        return logits - special.logsumexp(logits, axis=1, keepdims=True)

    levels = log_softmax(np.mean(coarse, axis=0))
    return np.concatenate(
        [
            log_softmax(
                np.mean(
                    [m[:, a:b] - c[:, [j]] for m, c in zip(masses, coarse)],
                    axis=0,
                )
            )
            + levels[:, [j]]
            for j, (a, b) in enumerate(blocks)
        ],
        axis=1,
    )


@pytest.mark.parametrize("name", _BACKENDS)
def test_a_pass_of_two_members_of_a_group_is_their_ensemble(
    name, monkeypatch, tmp_path
):
    model, args, y = _one_group(name, monkeypatch, tmp_path)
    pair = model._differentiable_density(*args, members=[1, 3])
    singles = [
        model._differentiable_density(*args, members=[m]) for m in (1, 3)
    ]
    if name == "tabfm":
        # TabFM's members average their logits, level by level.
        np.testing.assert_allclose(
            _histogram(pair).log_masses.detach().numpy(),
            _logit_average(model, singles),
            rtol=0,
            atol=1e-6,
        )
    elif model.member_combination == "mixture":
        expected = np.logaddexp(
            *(
                _histogram(single).log_masses.detach().numpy()
                for single in singles
            )
        ) - np.log(2)
        np.testing.assert_allclose(
            _histogram(pair).log_masses.detach().numpy(),
            expected,
            rtol=0,
            atol=_MIXTURE_ATOL[name],
        )
    else:
        # Two members trim none (Causilo's k // 4, and Kumo's fraction of
        # 2); TabICL averages its members in float32, as upstream does.
        locs = np.array([single.locs.detach().numpy() for single in singles])
        np.testing.assert_allclose(
            pair.locs.detach().numpy(),
            locs.mean(axis=0),
            rtol=0,
            atol=1e-6 * np.abs(locs).max(),
        )


@pytest.mark.parametrize("name", ["tabpfn", "limix", "kumo", "tabfm"])
def test_the_graph_of_a_pass_grows_by_one_members_share_per_member(
    name, monkeypatch, tmp_path
):
    # The bytes that autograd saves for the backward pass, of one group of
    # 4 members. TabICL's fake network saves too little per member to show
    # it, and Causilo's pass recomputes each member's activations in the
    # backward pass.
    model, (query, *rest), y = _two_groups(
        name, monkeypatch, tmp_path, transforms=("none",)
    )
    saved = []

    def pack(tensor):
        """Counts a tensor that autograd saves, and saves it."""
        saved[-1] += tensor.numel() * tensor.element_size()
        return tensor

    for k in range(1, 5):
        saved.append(0)
        query = query.detach().requires_grad_()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            model._differentiable_density(
                query, *rest, members=list(range(k))
            ).log_prob(y).sum()
    growth = np.diff(saved)
    assert growth[0] > 0 and (growth == growth[0]).all()


def _central_fd(fn, x, step=1e-6):
    """Central finite difference of scalar-valued ``fn`` at array ``x``."""
    x = np.asarray(x, dtype=np.float64)
    grad = np.empty_like(x)
    for idx in np.ndindex(x.shape):
        up, down = x.copy(), x.copy()
        up[idx] += step
        down[idx] -= step
        grad[idx] = (fn(up) - fn(down)) / (2.0 * step)
    return grad


def _distribution_fixtures():
    """Histogram (with empty row), quantile (with tie), and mixed fixtures."""
    rng = np.random.default_rng(7)
    bins = np.concatenate([[0.0], np.cumsum(rng.uniform(0.01, 0.2, 30))])
    masses = rng.gamma(0.7, size=(6, 30))
    masses[2, :] = 0.0
    hist = distributions.HistogramDistribution(bins, masses)

    rng_q = np.random.default_rng(8)
    quants = np.linspace(0.02, 0.98, 25)
    locs = np.sort(rng_q.normal(1.0, 0.3, (5, 25)), axis=1)
    locs[1, 5:9] = locs[1, 5]
    quant = distributions.QuantileDistribution(quants, locs)
    return hist, quant


def test_var_helpers_are_bit_identical_to_main_formulas():
    hist, quant = _distribution_fixtures()
    probs = hist.probabilities
    centres = 0.5 * (hist.bins[:-1] + hist.bins[1:])
    offset = centres - hist.mean()[:, None]
    offset **= 2
    expected_hist = np.einsum("ij,ij->i", probs, offset) + probs @ (
        hist.widths**2 / 12.0
    )
    np.testing.assert_array_equal(hist.var(), expected_hist)

    levels, knots = distributions._knots(quant.quants, quant.locs)
    shifted = knots - quant.mean()[:, None]
    low, high = shifted[:, :-1], shifted[:, 1:]
    expected_quant = (
        np.diff(levels) * (low**2 + low * high + high**2) / 3.0
    ).sum(axis=1)
    np.testing.assert_array_equal(quant.var(), expected_quant)

    offset_hist = distributions.HistogramDistribution(
        np.array([1e8, 1e8 + 1.0]), np.array([[1.0]])
    )
    np.testing.assert_array_equal(offset_hist.var(), [1.0 / 12.0])
    zero_bucket = distributions.HistogramDistribution(
        np.array([0.0, 1.0, 1.0, 3.0]), np.array([[0.25, 0.25, 0.5]])
    )
    zb_probs = zero_bucket.probabilities
    zb_centres = 0.5 * (zero_bucket.bins[:-1] + zero_bucket.bins[1:])
    zb_off = zb_centres - zero_bucket.mean()[:, None]
    zb_off **= 2
    np.testing.assert_array_equal(
        zero_bucket.var(),
        np.einsum("ij,ij->i", zb_probs, zb_off)
        + zb_probs @ (zero_bucket.widths**2 / 12.0),
    )


def test_torch_density_ops_match_closed_form_oracles_and_numpy_twins():
    # One-bucket histogram U(a, b): var = w^2 / 12, linear CDF.
    a, b = 1.5, 4.5
    width = b - a
    h_edges = np.array([a, b])
    h_logm = torch.log(torch.tensor([[2.0]], dtype=torch.float64))
    h_t = _differentiable.TorchHistogram(h_edges, h_logm)
    h_np = distributions.HistogramDistribution(h_edges, [[2.0]])
    probe = np.array([1.0, 1.5, 2.25, 3.0, 4.5, 5.0])
    levels = np.array([0.0, 0.2, 0.5, 0.84, 1.0])
    np.testing.assert_allclose(h_t.var().numpy(), [width**2 / 12.0], rtol=1e-12)
    np.testing.assert_allclose(
        h_t.std().numpy(), [width / np.sqrt(12.0)], rtol=1e-12
    )
    expected_cdf = np.clip((probe - a) / width, 0.0, 1.0)[None, :]
    np.testing.assert_allclose(h_t.cdf(probe).numpy(), expected_cdf, atol=1e-12)
    np.testing.assert_allclose(
        h_t.sf(probe).numpy(), 1.0 - expected_cdf, atol=1e-12
    )
    np.testing.assert_array_equal(h_t.ppf(levels).numpy(), h_np.ppf(levels))
    np.testing.assert_allclose(
        h_t.ppf(levels).numpy(), (a + width * levels)[None, :], atol=1e-12
    )
    np.testing.assert_array_equal(h_t.median().numpy(), h_np.median())
    np.testing.assert_array_equal(
        h_t.interval(0.68).numpy(), h_np.interval(0.68)
    )

    # Two-point quantile law with quants=[0.25, 0.75]: var = 7/12 * (b - a)^2.
    q_levels = np.array([0.25, 0.75])
    q_locs = np.array([[1.0, 3.0]])
    q_t = _differentiable.TorchQuantiles(q_levels, torch.tensor(q_locs))
    q_np = distributions.QuantileDistribution(q_levels, q_locs)
    dw = 2.0
    np.testing.assert_allclose(
        q_t.var().numpy(), [7.0 / 12.0 * dw**2], rtol=1e-12
    )
    np.testing.assert_allclose(
        q_t.std().numpy(), [np.sqrt(7.0 / 12.0) * dw], rtol=1e-12
    )
    q_probe = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    np.testing.assert_allclose(
        q_t.cdf(q_probe).numpy(), q_np.cdf(q_probe), atol=1e-12
    )
    np.testing.assert_allclose(
        q_t.sf(q_probe).numpy(), q_np.sf(q_probe), atol=1e-12
    )
    q_eval = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    np.testing.assert_array_equal(q_t.ppf(q_eval).numpy(), q_np.ppf(q_eval))
    np.testing.assert_array_equal(q_t.median().numpy(), q_np.median())
    np.testing.assert_array_equal(q_t.interval(0.5).numpy(), q_np.interval(0.5))

    # Two-part mixtures (hist+hist and hist+quantile) and nested mixture.
    h2_edges = np.array([2.0, 6.0])
    h2_t = _differentiable.TorchHistogram(
        h2_edges, torch.log(torch.tensor([[1.0]], dtype=torch.float64))
    )
    h2_np = distributions.HistogramDistribution(h2_edges, [[1.0]])
    weights = np.array([0.3, 0.7])
    for part2_t, part2_np in ((h2_t, h2_np), (q_t, q_np)):
        mix_t = _differentiable.TorchMixture((h_t, part2_t), weights)
        mix_np = distributions.MixtureDistribution((h_np, part2_np), weights)
        mu1, mu2 = h_np.mean(), part2_np.mean()
        mu = weights[0] * mu1 + weights[1] * mu2
        expected_var = weights[0] * (h_np.var() + (mu1 - mu) ** 2) + weights[
            1
        ] * (part2_np.var() + (mu2 - mu) ** 2)
        np.testing.assert_allclose(
            mix_t.var().numpy(), expected_var, rtol=1e-12
        )
        np.testing.assert_allclose(
            mix_t.std().numpy(), np.sqrt(expected_var), rtol=1e-12
        )
        np.testing.assert_allclose(
            mix_t.cdf(q_probe).numpy(), mix_np.cdf(q_probe), atol=1e-12
        )
        np.testing.assert_allclose(
            mix_t.sf(q_probe).numpy(), mix_np.sf(q_probe), atol=1e-12
        )
        np.testing.assert_array_equal(
            mix_t.ppf(q_eval).numpy(), mix_np.ppf(q_eval)
        )
        np.testing.assert_array_equal(mix_t.median().numpy(), mix_np.median())
        np.testing.assert_array_equal(
            mix_t.interval(0.5).numpy(), mix_np.interval(0.5)
        )

    nested_t = _differentiable.TorchMixture(
        (_differentiable.TorchMixture((h_t, h2_t), np.array([0.4, 0.6])), q_t),
        np.array([0.5, 0.5]),
    )
    nested_np = distributions.MixtureDistribution(
        (
            distributions.MixtureDistribution(
                (h_np, h2_np), np.array([0.4, 0.6])
            ),
            q_np,
        ),
        np.array([0.5, 0.5]),
    )
    np.testing.assert_allclose(
        nested_t.var().numpy(), nested_np.var(), rtol=1e-12
    )
    np.testing.assert_array_equal(
        nested_t.ppf(q_eval).numpy(), nested_np.ppf(q_eval)
    )


def test_torch_density_ops_match_multirow_fixtures():
    hist, quant = _distribution_fixtures()
    with np.errstate(divide="ignore"):
        log_masses = torch.tensor(np.log(hist.masses), dtype=torch.float64)
    hist_t = _differentiable.TorchHistogram(hist.bins, log_masses)
    probe = np.linspace(-0.5, hist.bins[-1] + 0.5, 11)
    np.testing.assert_allclose(hist_t.var().numpy(), hist.var(), rtol=1e-12)
    np.testing.assert_allclose(hist_t.std().numpy(), hist.std(), rtol=1e-12)
    np.testing.assert_allclose(
        hist_t.cdf(probe).numpy(), hist.cdf(probe), atol=1e-12
    )
    np.testing.assert_allclose(
        hist_t.sf(probe).numpy(), hist.sf(probe), atol=1e-12
    )
    levels = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    np.testing.assert_array_equal(
        hist_t.ppf(levels).numpy(), hist_t._detached().ppf(levels)
    )
    np.testing.assert_allclose(
        hist_t.ppf(levels).numpy(), hist.ppf(levels), rtol=1e-12, atol=1e-12
    )

    quant_t = _differentiable.TorchQuantiles(
        quant.quants, torch.tensor(quant.locs, dtype=torch.float64)
    )
    q_probe = np.linspace(-0.5, 2.5, 11)
    np.testing.assert_allclose(quant_t.var().numpy(), quant.var(), rtol=1e-12)
    np.testing.assert_allclose(quant_t.std().numpy(), quant.std(), rtol=1e-12)
    np.testing.assert_allclose(
        quant_t.cdf(q_probe).numpy(), quant.cdf(q_probe), atol=1e-12
    )
    np.testing.assert_allclose(
        quant_t.sf(q_probe).numpy(), quant.sf(q_probe), atol=1e-12
    )
    # Row 1 of this fixture has tied quantiles at 0.22..0.34; ppf still
    # matches numpy bit for bit without raising.
    np.testing.assert_array_equal(
        quant_t.ppf(levels).numpy(), quant.ppf(levels)
    )


def test_torch_histogram_ppf_and_moment_gradients_match_oracles():
    edges = np.array([0.0, 1.0, 3.0, 4.0])
    masses_np = np.array([[0.2, 0.5, 0.3], [0.5, 0.2, 0.3]])
    log_masses = torch.tensor(
        np.log(masses_np), dtype=torch.float64, requires_grad=True
    )
    hist_t = _differentiable.TorchHistogram(edges, log_masses)
    hist_np = distributions.HistogramDistribution(edges, masses_np)
    levels = np.array([0.1, 0.45, 0.85])
    got = hist_t.ppf(levels)
    np.testing.assert_array_equal(got.detach().numpy(), hist_np.ppf(levels))

    # Closed form for interior level in bucket b on row r:
    # q = e_b + w_b * (level - sum_{j<b} p_j) / p_b, and
    # dp_j/d(log_m_k) = p_j (delta_jk - p_k).
    widths = np.diff(edges)
    for row in range(2):
        p = masses_np[row]
        for col, q_level in enumerate(levels):
            (grad_t,) = torch.autograd.grad(
                got[row, col], log_masses, retain_graph=True
            )
            fd = _central_fd(
                lambda lm, r=row, lv=q_level: (
                    distributions.HistogramDistribution(edges, np.exp(lm)).ppf(
                        [lv]
                    )[r, 0]
                ),
                np.log(masses_np),
            )
            np.testing.assert_allclose(
                grad_t.numpy(), fd, rtol=1e-6, atol=1e-12
            )
            cum = np.cumsum(p)
            bucket = int(np.searchsorted(cum, q_level, side="left"))
            below = float(cum[bucket] - p[bucket])
            # dF(q0)/dp_k = 1 for k < bucket, fraction for k == bucket, 0 after.
            fraction = (q_level - below) / p[bucket]
            df_dp = np.array(
                [
                    1.0 if k < bucket else (fraction if k == bucket else 0.0)
                    for k in range(p.size)
                ]
            )
            df_dlm = p * (df_dp - float(df_dp @ p))
            closed = -df_dlm / (p[bucket] / widths[bucket])
            np.testing.assert_allclose(
                grad_t[row].numpy(), closed, rtol=1e-6, atol=1e-12
            )

    # Empty bucket (-inf log_mass) keeps finite gradients elsewhere.
    with np.errstate(divide="ignore"):
        lm_empty = torch.tensor(
            np.log([[0.4, 0.0, 0.6]]), dtype=torch.float64, requires_grad=True
        )
    h_empty = _differentiable.TorchHistogram(
        np.array([0.0, 1.0, 2.0, 3.0]), lm_empty
    )
    q_empty = h_empty.ppf([0.2, 0.8])
    q_empty.sum().backward()
    assert torch.isfinite(lm_empty.grad).all()

    # Moment, CDF, and SF gradients match central finite differences.
    probe = np.array([0.5, 2.0, 3.5])
    for name, fn_t, fn_np in (
        ("var", lambda h: h.var()[0], lambda h: h.var()[0]),
        ("std", lambda h: h.std()[0], lambda h: h.std()[0]),
        ("cdf", lambda h: h.cdf(probe)[0, 1], lambda h: h.cdf(probe)[0, 1]),
        ("sf", lambda h: h.sf(probe)[0, 1], lambda h: h.sf(probe)[0, 1]),
    ):
        (grad_t,) = torch.autograd.grad(
            fn_t(hist_t), log_masses, retain_graph=True
        )
        fd = _central_fd(
            lambda lm, f=fn_np: f(
                distributions.HistogramDistribution(edges, np.exp(lm))
            ),
            np.log(masses_np),
        )
        np.testing.assert_allclose(
            grad_t.numpy(), fd, rtol=1e-6, atol=1e-12, err_msg=name
        )


def test_torch_quantiles_ppf_gradients_include_knots_and_endpoints():
    quants = np.array([0.25, 0.75])
    locs_np = np.array([[1.0, 3.0]])
    locs = torch.tensor(locs_np, dtype=torch.float64, requires_grad=True)
    q_t = _differentiable.TorchQuantiles(quants, locs)
    q_np = distributions.QuantileDistribution(quants, locs_np)
    # Include lower tail, endpoints (0, 1), interior, and knots (0.25, 0.75).
    levels = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    got = q_t.ppf(levels)
    np.testing.assert_array_equal(got.detach().numpy(), q_np.ppf(levels))
    # Closed-form slopes of piecewise-linear inverse of [2a-b, a, b, 2b-a].
    closed_grads = {
        0.0: np.array([[2.0, -1.0]]),
        0.1: np.array([[1.6, -0.6]]),
        0.25: np.array([[1.0, 0.0]]),
        0.5: np.array([[0.5, 0.5]]),
        0.75: np.array([[0.0, 1.0]]),
        0.9: np.array([[-0.6, 1.6]]),
        1.0: np.array([[-1.0, 2.0]]),
    }
    for col, level in enumerate(levels):
        (grad_t,) = torch.autograd.grad(got[0, col], locs, retain_graph=True)
        np.testing.assert_allclose(
            grad_t.numpy(), closed_grads[float(level)], rtol=1e-6, atol=1e-12
        )
        fd = _central_fd(
            lambda l_arr, lv=level: distributions.QuantileDistribution(
                quants, l_arr
            ).ppf([lv])[0, 0],
            locs_np,
        )
        np.testing.assert_allclose(grad_t.numpy(), fd, rtol=1e-6, atol=1e-12)

    # median and interval match ppf.
    np.testing.assert_array_equal(
        q_t.median().detach().numpy(), got[:, 3].detach().numpy()
    )
    (med_grad,) = torch.autograd.grad(q_t.median()[0], locs, retain_graph=True)
    np.testing.assert_allclose(med_grad.numpy(), [[0.5, 0.5]], rtol=1e-6)
    interval = q_t.interval(0.5)
    np.testing.assert_array_equal(
        interval.detach().numpy(), got[:, [2, 4]].detach().numpy()
    )

    # Moment, CDF, and SF gradients match central finite differences.
    probe = np.array([2.2])
    for name, fn_t, fn_np in (
        ("var", lambda d: d.var()[0], lambda d: d.var()[0]),
        ("std", lambda d: d.std()[0], lambda d: d.std()[0]),
        ("cdf", lambda d: d.cdf(probe)[0, 0], lambda d: d.cdf(probe)[0, 0]),
        ("sf", lambda d: d.sf(probe)[0, 0], lambda d: d.sf(probe)[0, 0]),
    ):
        (grad_t,) = torch.autograd.grad(fn_t(q_t), locs, retain_graph=True)
        fd = _central_fd(
            lambda l_arr, f=fn_np: f(
                distributions.QuantileDistribution(quants, l_arr)
            ),
            locs_np,
        )
        np.testing.assert_allclose(
            grad_t.numpy(), fd, rtol=1e-6, atol=1e-12, err_msg=name
        )


def test_torch_mixture_ppf_gradients_match_finite_differences():
    edges = np.array([0.0, 1.5, 4.0])
    log_masses_np = np.log(np.array([[0.4, 0.6]]))
    quants = np.array([0.25, 0.75])
    locs_np = np.array([[0.5, 2.5]])
    weights = np.array([0.35, 0.65])
    zero_edges = np.array([10.0, 11.0])
    zero_lm = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)

    log_masses = torch.tensor(
        log_masses_np, dtype=torch.float64, requires_grad=True
    )
    locs = torch.tensor(locs_np, dtype=torch.float64, requires_grad=True)
    mix_t = _differentiable.TorchMixture(
        (
            _differentiable.TorchHistogram(edges, log_masses),
            _differentiable.TorchQuantiles(quants, locs),
            _differentiable.TorchHistogram(zero_edges, zero_lm),
        ),
        np.array([weights[0], weights[1], 0.0]),
    )

    def make_np(lm_arr, loc_arr):
        return distributions.MixtureDistribution(
            (
                distributions.HistogramDistribution(edges, np.exp(lm_arr)),
                distributions.QuantileDistribution(quants, loc_arr),
                distributions.HistogramDistribution(zero_edges, [[1.0]]),
            ),
            np.array([weights[0], weights[1], 0.0]),
        )

    levels = np.array([0.2, 0.5, 0.8])
    got = mix_t.ppf(levels)
    np.testing.assert_array_equal(
        got.detach().numpy(), make_np(log_masses_np, locs_np).ppf(levels)
    )
    for col, level in enumerate(levels):
        g_lm, g_loc, g_zero = torch.autograd.grad(
            got[0, col], (log_masses, locs, zero_lm), retain_graph=True
        )
        fd_lm = _central_fd(
            lambda a, lv=level: make_np(a, locs_np).ppf([lv])[0, 0],
            log_masses_np,
        )
        fd_loc = _central_fd(
            lambda a, lv=level: make_np(log_masses_np, a).ppf([lv])[0, 0],
            locs_np,
        )
        np.testing.assert_allclose(g_lm.numpy(), fd_lm, rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(g_loc.numpy(), fd_loc, rtol=1e-6, atol=1e-12)
        np.testing.assert_array_equal(g_zero.numpy(), 0.0)


def test_zero_variance_std_has_finite_zero_gradient():
    lm = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)
    h_point = _differentiable.TorchHistogram(np.array([1.0, 1.0]), lm)
    h_std = h_point.std()
    h_std.sum().backward()
    np.testing.assert_array_equal(h_std.detach().numpy(), [0.0])
    assert torch.isfinite(lm.grad).all()
    np.testing.assert_array_equal(lm.grad.numpy(), [[0.0]])

    locs = torch.tensor([[2.0, 2.0]], dtype=torch.float64, requires_grad=True)
    q_point = _differentiable.TorchQuantiles(np.array([0.25, 0.75]), locs)
    q_std = q_point.std()
    q_std.sum().backward()
    np.testing.assert_array_equal(q_std.detach().numpy(), [0.0])
    assert torch.isfinite(locs.grad).all()
    np.testing.assert_array_equal(locs.grad.numpy(), [[0.0, 0.0]])


def test_ppf_raises_naming_row_and_level_only_at_zero_density():
    # Histogram zero-density gap at level 0.5 on row 0.
    lm_gap = torch.log(
        torch.tensor([[0.5, 0.0, 0.5]], dtype=torch.float64)
    ).requires_grad_()
    h_gap = _differentiable.TorchHistogram(
        np.array([0.0, 1.0, 2.0, 3.0]), lm_gap
    )
    with pytest.raises(
        ValueError,
        match=r"row 0, level 0\.5 \(value 1\.0\): zero density",
    ):
        h_gap.ppf([0.5])

    # Atom bordering an empty gap: level 0.7 equals the CDF at the atom
    # (not strictly inside it) and sits at the left edge of the zero-density
    # gap, so it raises with a plain float (not np.float64(...)).
    lm_edge = torch.log(
        torch.tensor([[0.2, 0.5, 0.0, 0.3]], dtype=torch.float64)
    ).requires_grad_()
    h_edge = _differentiable.TorchHistogram(
        np.array([0.0, 1.0, 1.0, 2.0, 3.0]), lm_edge
    )
    with pytest.raises(ValueError) as exc_info:
        h_edge.ppf([0.7])
    assert "row 0, level 0.7 (value 1.0): zero density" in str(exc_info.value)
    assert "np.float64" not in str(exc_info.value)

    # Disjoint mixture gap at level 0.5.
    left = _differentiable.TorchHistogram(
        np.array([0.0, 1.0]), torch.tensor([[0.0]], dtype=torch.float64)
    )
    right = _differentiable.TorchHistogram(
        np.array([2.0, 3.0]), torch.tensor([[0.0]], dtype=torch.float64)
    )
    mix_gap = _differentiable.TorchMixture((left, right), np.array([0.5, 0.5]))
    with pytest.raises(ValueError, match=r"row 0.*level 0\.5.*zero density"):
        mix_gap.ppf([0.5])

    # Disjoint quantile mixture gap at level 0.5.
    q_left = _differentiable.TorchQuantiles(
        np.array([0.25, 0.75]),
        torch.tensor([[0.25, 0.75]], dtype=torch.float64),
    )
    q_right = _differentiable.TorchQuantiles(
        np.array([0.25, 0.75]),
        torch.tensor([[2.25, 2.75]], dtype=torch.float64),
    )
    q_mix_gap = _differentiable.TorchMixture(
        (q_left, q_right), np.array([0.5, 0.5])
    )
    with pytest.raises(ValueError, match=r"row 0.*level 0\.5.*zero density"):
        q_mix_gap.ppf([0.5])

    with pytest.raises(ValueError, match="levels"):
        left.ppf([-0.1])
    with pytest.raises(ValueError, match="confidence"):
        left.interval(1.2)


def test_torch_quantile_ppf_handles_crossing_ties_and_single_tied_row():
    # Crossing quantiles: cummax ties levels 0.3, 0.5, 0.7 at 1.2 (index 1).
    locs_cross = torch.tensor(
        [[0.0, 1.2, 1.1, 1.0, 2.0]], dtype=torch.float64, requires_grad=True
    )
    q_cross = _differentiable.TorchQuantiles(
        np.array([0.1, 0.3, 0.5, 0.7, 0.9]), locs_cross
    )
    med_cross = q_cross.median()
    np.testing.assert_array_equal(med_cross.detach().numpy(), [1.2])
    (g_cross,) = torch.autograd.grad(med_cross[0], locs_cross)
    np.testing.assert_array_equal(g_cross.numpy(), [[0.0, 1.0, 0.0, 0.0, 0.0]])

    # Several knots tied at zero: matches torch.cummax subgradient.
    locs_zero = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 2.0]], dtype=torch.float64, requires_grad=True
    )
    q_zero = _differentiable.TorchQuantiles(
        np.array([0.1, 0.3, 0.5, 0.7, 0.9]), locs_zero
    )
    med_zero = q_zero.median()
    np.testing.assert_array_equal(med_zero.detach().numpy(), [0.0])
    (g_zero,) = torch.autograd.grad(med_zero[0], locs_zero)
    assert torch.isfinite(g_zero).all()
    assert g_zero.sum().item() == pytest.approx(1.0)
    # Matches PyTorch's cummax subgradient at the exact tie.
    ref = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 2.0]], dtype=torch.float64, requires_grad=True
    )
    (g_ref,) = torch.autograd.grad(torch.cummax(ref, dim=1).values[0, 2], ref)
    np.testing.assert_array_equal(g_zero.numpy(), g_ref.numpy())

    # Batch where only row 1 has a tie: neither row raises.
    locs_batch = torch.tensor(
        [[0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0, 2.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    q_batch = _differentiable.TorchQuantiles(
        np.array([0.1, 0.3, 0.5, 0.7, 0.9]), locs_batch
    )
    med_batch = q_batch.median()
    np.testing.assert_array_equal(med_batch.detach().numpy(), [2.0, 0.0])
    (g_batch,) = torch.autograd.grad(med_batch.sum(), locs_batch)
    np.testing.assert_array_equal(g_batch[0].numpy(), [0.0, 0.0, 1.0, 0.0, 0.0])
    np.testing.assert_array_equal(g_batch[1].numpy(), g_ref.numpy()[0])


def test_torch_histogram_atom_median_and_cdf():
    lm_np = np.log(np.array([[0.2, 0.5, 0.3]]))
    lm = torch.tensor(lm_np, dtype=torch.float64, requires_grad=True)
    h = _differentiable.TorchHistogram(np.array([0.0, 1.0, 1.0, 2.0]), lm)

    # Strictly inside the point mass at 1.0: value 1.0, gradient [0, 0, 0].
    med = h.median()
    np.testing.assert_array_equal(med.detach().numpy(), [1.0])
    (g_med,) = torch.autograd.grad(med[0], lm, retain_graph=True)
    np.testing.assert_array_equal(g_med.numpy(), [[0.0, 0.0, 0.0]])

    # Right-continuous CDF at the atom is 0.2 + 0.5 = 0.7, not left limit 0.2.
    c = h.cdf([1.0])
    np.testing.assert_allclose(c.detach().numpy(), [[0.7]], atol=1e-12)
    (g_cdf,) = torch.autograd.grad(c[0, 0], lm)
    fd_cdf = _central_fd(
        lambda a: distributions.HistogramDistribution(
            np.array([0.0, 1.0, 1.0, 2.0]), np.exp(a)
        ).cdf([1.0])[0, 0],
        lm_np,
    )
    np.testing.assert_allclose(g_cdf.numpy(), fd_cdf, rtol=1e-6, atol=1e-12)


def test_torch_mixture_atom_ppf_gradients():
    # (a) Histogram atom (weight 0.6, mass 1.0 at 1.0) + smooth quantile (0.4).
    lm_a = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)
    h_atom = _differentiable.TorchHistogram(np.array([1.0, 1.0]), lm_a)
    locs_s = torch.tensor([[0.0, 2.0]], dtype=torch.float64, requires_grad=True)
    q_smooth = _differentiable.TorchQuantiles(np.array([0.25, 0.75]), locs_s)
    mix_a = _differentiable.TorchMixture(
        (h_atom, q_smooth), np.array([0.6, 0.4])
    )
    med_a = mix_a.median()
    np.testing.assert_array_equal(med_a.detach().numpy(), [1.0])
    g_lm, g_locs = torch.autograd.grad(med_a[0], (lm_a, locs_s))
    np.testing.assert_array_equal(g_lm.numpy(), [[0.0]])
    np.testing.assert_array_equal(g_locs.numpy(), [[0.0, 0.0]])

    # (b) Quantile tie atom (weight 0.7) + smooth histogram (weight 0.3).
    locs_b_np = np.array([[0.0, 1.0, 1.0, 2.0]])
    locs_b = torch.tensor(locs_b_np, dtype=torch.float64, requires_grad=True)
    q_atom = _differentiable.TorchQuantiles(
        np.array([0.1, 0.2, 0.8, 0.9]), locs_b
    )
    lm_b_np = np.log(np.array([[0.5, 0.5]]))
    lm_b = torch.tensor(lm_b_np, dtype=torch.float64, requires_grad=True)
    h_smooth = _differentiable.TorchHistogram(np.array([0.0, 1.0, 2.0]), lm_b)
    mix_b = _differentiable.TorchMixture(
        (q_atom, h_smooth), np.array([0.7, 0.3])
    )
    med_b = mix_b.median()
    np.testing.assert_array_equal(med_b.detach().numpy(), [1.0])
    g_loc_b, g_lm_b = torch.autograd.grad(med_b[0], (locs_b, lm_b))
    # One-sided finite differences along the tie-preserving direction match
    # PyTorch's cummax subgradient [0, 1, 0, 0] (perturbing locs[0, 1] by +eps
    # shifts the tied atom; perturbing locs[0, 2] by -eps leaves it fixed).
    eps = 1e-6

    def eval_mix_b(a):
        return distributions.MixtureDistribution(
            (
                distributions.QuantileDistribution(
                    np.array([0.1, 0.2, 0.8, 0.9]), a
                ),
                distributions.HistogramDistribution(
                    np.array([0.0, 1.0, 2.0]), np.exp(lm_b_np)
                ),
            ),
            np.array([0.7, 0.3]),
        ).median()[0]

    base_b = eval_mix_b(locs_b_np)
    fd_one_sided = np.array(
        [
            [
                (
                    eval_mix_b(locs_b_np + np.array([[eps, 0.0, 0.0, 0.0]]))
                    - base_b
                )
                / eps,
                (
                    eval_mix_b(locs_b_np + np.array([[0.0, eps, 0.0, 0.0]]))
                    - base_b
                )
                / eps,
                (
                    base_b
                    - eval_mix_b(locs_b_np - np.array([[0.0, 0.0, eps, 0.0]]))
                )
                / eps,
                (
                    eval_mix_b(locs_b_np + np.array([[0.0, 0.0, 0.0, eps]]))
                    - base_b
                )
                / eps,
            ]
        ]
    )
    np.testing.assert_allclose(
        g_loc_b.numpy(), fd_one_sided, rtol=1e-6, atol=1e-12
    )
    np.testing.assert_array_equal(g_loc_b.numpy(), [[0.0, 1.0, 0.0, 0.0]])
    np.testing.assert_array_equal(g_lm_b.numpy(), [[0.0, 0.0]])

    # (c) Histogram atom (weight 0.4, mass 1.0) + quantile tie (weight 0.6,
    # jump 0.6 at 1.0): jump-weighted mean gradient is (0.6*0.6)/(0.4+0.36).
    lm_c = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)
    locs_c = torch.tensor(
        [[0.0, 1.0, 1.0, 2.0]], dtype=torch.float64, requires_grad=True
    )
    mix_c = _differentiable.TorchMixture(
        (
            _differentiable.TorchHistogram(np.array([1.0, 1.0]), lm_c),
            _differentiable.TorchQuantiles(
                np.array([0.1, 0.2, 0.8, 0.9]), locs_c
            ),
        ),
        np.array([0.4, 0.6]),
    )
    med_c = mix_c.median()
    np.testing.assert_array_equal(med_c.detach().numpy(), [1.0])
    g_lm_c, g_loc_c = torch.autograd.grad(med_c[0], (lm_c, locs_c))
    np.testing.assert_array_equal(g_lm_c.numpy(), [[0.0]])
    expected_frac = (0.6 * 0.6) / (0.4 * 1.0 + 0.6 * 0.6)
    np.testing.assert_allclose(g_loc_c.numpy().sum(), expected_frac, rtol=1e-12)

    # (d) Two quantile ties at the same location (weights 0.3, 0.7; jumps
    # 0.6 and 0.8): jump-weighted mean gradient weights 0.18 and 0.56.
    l1 = torch.tensor(
        [[0.0, 1.0, 1.0, 2.0]], dtype=torch.float64, requires_grad=True
    )
    l2 = torch.tensor(
        [[0.0, 1.0, 1.0, 2.0]], dtype=torch.float64, requires_grad=True
    )
    mix_d = _differentiable.TorchMixture(
        (
            _differentiable.TorchQuantiles(np.array([0.1, 0.2, 0.8, 0.9]), l1),
            _differentiable.TorchQuantiles(
                np.array([0.05, 0.1, 0.9, 0.95]), l2
            ),
        ),
        np.array([0.3, 0.7]),
    )
    med_d = mix_d.median()
    g1, g2 = torch.autograd.grad(med_d[0], (l1, l2))
    total_jump = 0.3 * 0.6 + 0.7 * 0.8
    np.testing.assert_allclose(
        g1.numpy().sum(), (0.3 * 0.6) / total_jump, rtol=1e-12
    )
    np.testing.assert_allclose(
        g2.numpy().sum(), (0.7 * 0.8) / total_jump, rtol=1e-12
    )


def test_torch_ppf_one_with_empty_last_bucket():
    lm = torch.where(
        torch.tensor([[True, True, False]]),
        torch.log(torch.tensor([[0.4, 0.6, 1.0]], dtype=torch.float64)),
        torch.tensor([[-math.inf, -math.inf, -math.inf]], dtype=torch.float64),
    ).requires_grad_()
    h = _differentiable.TorchHistogram(np.array([0.0, 1.0, 2.0, 3.0]), lm)
    q1 = h.ppf([1.0])
    np.testing.assert_array_equal(q1.detach().numpy(), [[2.0]])
    (g1,) = torch.autograd.grad(q1[0, 0], lm)
    np.testing.assert_array_equal(g1.numpy(), [[0.0, 0.0, 0.0]])

    # Mixture with a shorter quantile ([0.0, 0.5] has tail width 0.5, so its
    # support ends at 1.0 < 2.0).
    locs_short = torch.tensor(
        [[0.0, 0.5]], dtype=torch.float64, requires_grad=True
    )
    q_short = _differentiable.TorchQuantiles(np.array([0.25, 0.75]), locs_short)
    mix_short = _differentiable.TorchMixture((h, q_short), np.array([0.5, 0.5]))
    q1_short = mix_short.ppf([1.0])
    np.testing.assert_array_equal(q1_short.detach().numpy(), [[2.0]])
    g_h, g_q = torch.autograd.grad(q1_short[0, 0], (lm, locs_short))
    np.testing.assert_array_equal(g_h.numpy(), [[0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(g_q.numpy(), [[0.0, 0.0]])

    # Mixture with a longer quantile ([0.0, 2.0] has tail width 2.0, so its
    # support ends at 4.0 > 2.0).
    locs_long_np = np.array([[0.0, 2.0]])
    locs_long = torch.tensor(
        locs_long_np, dtype=torch.float64, requires_grad=True
    )
    q_long = _differentiable.TorchQuantiles(np.array([0.25, 0.75]), locs_long)
    mix_long = _differentiable.TorchMixture((h, q_long), np.array([0.5, 0.5]))
    q1_long = mix_long.ppf([1.0])
    np.testing.assert_array_equal(q1_long.detach().numpy(), [[4.0]])
    (_, g_q_long) = torch.autograd.grad(q1_long[0, 0], (lm, locs_long))
    assert float(g_q_long.abs().sum()) > 0.0
    fd_q_long = _central_fd(
        lambda a: distributions.MixtureDistribution(
            (
                distributions.HistogramDistribution(
                    np.array([0.0, 1.0, 2.0, 3.0]), np.array([[0.4, 0.6, 0.0]])
                ),
                distributions.QuantileDistribution(np.array([0.25, 0.75]), a),
            ),
            np.array([0.5, 0.5]),
        ).ppf([1.0])[0, 0],
        locs_long_np,
    )
    np.testing.assert_allclose(g_q_long.numpy(), fd_q_long, rtol=1e-6)


def test_torch_nan_preservation_across_ops():
    q = _differentiable.TorchQuantiles(
        np.array([0.25, 0.5, 0.75]),
        torch.tensor([[0.0, 1.0, 2.0]], dtype=torch.float64),
    )
    assert torch.isnan(q.cdf([math.nan])).all()
    assert torch.isnan(q.sf([math.nan])).all()

    q_nan = _differentiable.TorchQuantiles(
        np.array([0.25, 0.75]),
        torch.tensor([[math.nan, 1.0]], dtype=torch.float64),
    )
    assert torch.isnan(q_nan.var()).all()
    assert torch.isnan(q_nan.std()).all()
    assert torch.isnan(q_nan.cdf([0.5])).all()
    assert torch.isnan(q_nan.sf([0.5])).all()
    assert torch.isnan(q_nan.ppf([0.5])).all()

    h_atom_last = _differentiable.TorchHistogram(
        np.array([0.0, 1.0, 1.0]),
        torch.log(torch.tensor([[0.4, 0.6]], dtype=torch.float64)),
    )
    assert torch.isnan(h_atom_last.cdf([math.nan])).all()


def test_torch_quantile_ppf_subnormal_spacing():
    locs = torch.tensor(
        [[0.0, 1e-310]], dtype=torch.float64, requires_grad=True
    )
    q = _differentiable.TorchQuantiles(np.array([0.25, 0.75]), locs)
    med = q.median()
    np.testing.assert_allclose(med.detach().numpy(), [5e-311], rtol=1e-12)
    assert torch.isfinite(med).all()
    (grad,) = torch.autograd.grad(med[0], locs)
    np.testing.assert_allclose(grad.numpy(), [[0.5, 0.5]], rtol=1e-12)


def test_unclipped_cdf_keeps_ppf_gradient_when_cdf_rounds_above_one():
    # Find a 10-bucket histogram whose unclipped cumulative sum at 1 - 1e-16
    # rounds above 1.0; clipping _cdf_and_density_rows to [0, 1] fails the
    # strict assertion below and zeroes the gradient on the clipped region.
    rng = np.random.default_rng(0)
    h_over = None
    lm_over = None
    cdf_u = None
    for _ in range(20):
        p = rng.uniform(size=(1, 10))
        lm = torch.tensor(np.log(p), dtype=torch.float64, requires_grad=True)
        h = _differentiable.TorchHistogram(np.linspace(0.0, 1.0, 11), lm)
        c, _ = h._cdf_and_density_rows(
            np.array([[1.0 - 1e-16]]), np.array([False])
        )
        if float(c.detach()) > 1.0:
            h_over, lm_over, cdf_u = h, lm, c
            break
    assert h_over is not None and lm_over is not None and cdf_u is not None
    assert float(cdf_u.detach()) > 1.0
    (grad,) = torch.autograd.grad(cdf_u[0, 0], lm_over)
    assert float(grad.abs().sum()) > 0.0
