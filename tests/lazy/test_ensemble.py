# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""LazyEnsembleModel: the pools, the members, the scikit-learn contract.

The pools are checked against analytic Gaussians, and everything else on the
k-nearest-neighbour stand-ins registered under backend names, so the suite
runs on a CPU with nothing downloaded. One test pools two real checkpoints,
and runs only with ``LAZY_RUN_CHECKPOINT_TESTS=1``.
"""

import pickle
import warnings

import fakes
from fakes import tabpfn as fake_tabpfn
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn import base as sklearn_base
from sklearn import exceptions
from sklearn import model_selection
from sklearn.utils import estimator_checks
import standins

import lazy
from lazy import base
from lazy import distributions
from lazy import grid as grid_lib
from lazy.models import _ensemble
from lazy.models import _members
from lazy.models import ensemble
from lazy.models import tabpfn

# Every test but the warning's own fits on fewer rows than the warning's
# threshold.
pytestmark = pytest.mark.filterwarnings("ignore::lazy.EnsembleSizeWarning")


class Gaussian(base.BaseDensityRegressor):
    """N(offset + x0, scale**2) per row, binned finely and exactly."""

    def __init__(
        self,
        offset=0.0,
        scale=1.0,
        *,
        y_grid=None,
        random_state=0,
        device="auto",
    ):
        self.offset = offset
        self.scale = scale
        self.y_grid = y_grid
        self.random_state = random_state
        self.device = device

    def _fit(self, X, y):
        self.native_grid_ = grid_lib.Grid.linear(
            -12.0, 12.0, 20_000, normalization="histogram"
        )

    def means(self, X):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return self.offset + frame.iloc[:, 0].to_numpy(dtype=float)

    def _predict_distribution(self, X):
        edges = self.native_grid_.edges
        cdf = stats.norm.cdf(edges[None, :], self.means(X)[:, None], self.scale)
        return distributions.HistogramDistribution(edges, np.diff(cdf, axis=1))

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)

    def _default_grid(self):
        if self.y_grid is None:
            return self.native_grid_
        return super()._default_grid()


class _Coarse(Gaussian):
    """A Gaussian binned on 300 bins rather than 20,000."""

    def _fit(self, X, y):
        self.native_grid_ = grid_lib.Grid.linear(
            -12.0, 12.0, 300, normalization="histogram"
        )


@pytest.fixture
def gaussian_data():
    """One feature, the member means' offset; targets within [-3, 3]."""
    X = np.linspace(-0.5, 0.5, 50)[:, None]
    y = np.linspace(-3.0, 3.0, 50)
    query = np.array([[-0.3], [0.0], [0.2]])
    return X, y, query


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y = X[:, 0] + 0.3 * X[:, 1] ** 2 + rng.normal(0.0, 0.2, 120)
    return X, y


def _fit_gaussians(pooling, gaussian_data, **params):
    X, y, _ = gaussian_data
    members = [Gaussian(0.0, 0.5), Gaussian(0.4, 0.8)]
    return lazy.LazyEnsembleModel(members, pooling=pooling, **params).fit(X, y)


# -- the pools ---------------------------------------------------------------


def test_the_geometric_pool_of_two_gaussians_is_their_product(gaussian_data):
    model = _fit_gaussians("geometric", gaussian_data)
    query = gaussian_data[2]
    dist = model.predict_distribution(query)
    mean_a, mean_b = query[:, 0], query[:, 0] + 0.4
    precision_a, precision_b = 1 / 0.5**2, 1 / 0.8**2
    mean = (precision_a * mean_a + precision_b * mean_b) / (
        precision_a + precision_b
    )
    variance = 2.0 / (precision_a + precision_b)
    np.testing.assert_allclose(dist.mean(), mean, atol=1e-6)
    np.testing.assert_allclose(dist.var(), variance, rtol=1e-5)


def test_the_linear_pool_of_two_gaussians_is_their_mixture(gaussian_data):
    model = _fit_gaussians("linear", gaussian_data)
    query = gaussian_data[2]
    dist = model.predict_distribution(query)
    means = np.stack([query[:, 0], query[:, 0] + 0.4])
    variances = np.array([[0.5**2], [0.8**2]])
    mean = means.mean(axis=0)
    variance = (variances + means**2).mean(axis=0) - mean**2
    # The mixture is cut at the grid's ends, 4.9 and 6.4 sd from the wider
    # member's mean, which moves it by about 1e-6.
    np.testing.assert_allclose(dist.mean(), mean, atol=1e-5)
    np.testing.assert_allclose(dist.var(), variance, rtol=1e-5)


def test_the_quantile_pool_of_two_gaussians_averages_mean_and_sd(
    gaussian_data,
):
    model = _fit_gaussians("quantile", gaussian_data)
    query = gaussian_data[2]
    dist = model.predict_distribution(query)
    assert isinstance(dist, distributions.QuantileDistribution)
    levels = np.array([0.01, 0.16, 0.5, 0.84, 0.99])
    expected = stats.norm.ppf(
        levels[None, :], (query + 0.2), np.mean([0.5, 0.8])
    )
    np.testing.assert_allclose(dist.ppf(levels), expected, atol=1e-5)
    # The ends are in the grid, so the pool has no point masses.
    grid = model.native_grid_
    ends = dist.ppf([0.0, 1.0])
    assert np.all((ends >= grid.y_min) & (ends <= grid.y_max))


def test_weights_pool_two_gaussians_as_their_direct_formulas(gaussian_data):
    """Weights 1 and 3 against each pool's closed form for two Gaussians."""
    query = gaussian_data[2]
    w_a, w_b = 0.25, 0.75
    mean_a, mean_b = query[:, 0], query[:, 0] + 0.4

    def fit(pooling):
        model = _fit_gaussians(pooling, gaussian_data, weights=[1, 3])
        np.testing.assert_array_equal(model.weights_, [w_a, w_b])
        return model.predict_distribution(query)

    # The geometric pool: a Gaussian of the weighted precisions.
    precision_a, precision_b = w_a / 0.5**2, w_b / 0.8**2
    mean = (precision_a * mean_a + precision_b * mean_b) / (
        precision_a + precision_b
    )
    dist = fit("geometric")
    # The log floor, raised to the narrow member's weight of 1/4, suppresses
    # its tails by only 1e-10**0.25, which moves the mean by 2e-6 and the
    # variance by 2e-5 of itself (both vanish with a floor of 1e-40).
    np.testing.assert_allclose(dist.mean(), mean, atol=1e-5)
    np.testing.assert_allclose(
        dist.var(), 1 / (precision_a + precision_b), rtol=1e-4
    )
    # The linear pool: the mixture of weights 1/4 and 3/4.
    dist = fit("linear")
    mean = w_a * mean_a + w_b * mean_b
    second = w_a * (0.5**2 + mean_a**2) + w_b * (0.8**2 + mean_b**2)
    np.testing.assert_allclose(dist.mean(), mean, atol=1e-5)
    # The grid cuts the wider member 4.9 sd from its mean; at weight 3/4,
    # that narrows the mixture by up to 1.2e-5 of its variance.
    np.testing.assert_allclose(dist.var(), second - mean**2, rtol=1e-4)
    # The quantile pool: a Gaussian of the weighted means and sds.
    levels = np.array([0.01, 0.16, 0.5, 0.84, 0.99])
    expected = stats.norm.ppf(
        levels[None, :], mean[:, None], w_a * 0.5 + w_b * 0.8
    )
    np.testing.assert_allclose(fit("quantile").ppf(levels), expected, atol=1e-5)


@pytest.mark.parametrize("pooling", ensemble.POOLINGS)
def test_a_member_of_weight_zero_leaves_the_pool_unchanged(
    gaussian_data, pooling
):
    X, y, query = gaussian_data
    # The member of weight zero bins far more finely, so it would also
    # change the pooling grid if it counted.
    pair = lazy.LazyEnsembleModel(
        [_Coarse(0.0, 0.5), Gaussian(0.4, 0.8)],
        pooling=pooling,
        weights=[2.0, 0.0],
    ).fit(X, y)
    alone = lazy.LazyEnsembleModel([_Coarse(0.0, 0.5)], pooling=pooling)
    alone.fit(X, y)
    assert np.array_equal(pair.predict_proba(query), alone.predict_proba(query))


def test_a_pickle_from_before_weights_loads_with_equal_weights(
    gaussian_data,
):
    state = _fit_gaussians("linear", gaussian_data).__getstate__()
    del state["weights"]
    model = ensemble.LazyEnsembleModel.__new__(ensemble.LazyEnsembleModel)
    model.__setstate__(state)
    assert model.get_params()["weights"] is None
    sklearn_base.clone(model)


def test_the_geometric_pool_follows_the_product_bin_by_bin(gaussian_data):
    """The product of the densities, on the grid, not only its moments."""
    model = _fit_gaussians("geometric", gaussian_data)
    query = gaussian_data[2]
    grid = model.native_grid_
    pooled = model.predict_proba(query)
    mean_a, mean_b = query[:, 0], query[:, 0] + 0.4
    product = np.sqrt(
        stats.norm.pdf(grid.centers, mean_a[:, None], 0.5)
        * stats.norm.pdf(grid.centers, mean_b[:, None], 0.8)
    )
    product /= (product * grid.widths).sum(axis=1, keepdims=True)
    # Far in the tails, the log floor (1e-10 of the uniform density) props
    # the pool up, by at most 1e-7.
    np.testing.assert_allclose(pooled, product, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("pooling", ["geometric", "linear"])
def test_one_member_is_that_member(standin_backends, data, pooling):
    X, y = data
    model = lazy.LazyEnsembleModel(["tabpfn"], pooling=pooling).fit(X, y)
    member = lazy.LazyModel("tabpfn").fit(X, y)
    np.testing.assert_allclose(
        model.predict_proba(X[:10], "native"),
        member.predict_proba(X[:10], model.native_grid_),
        rtol=1e-8,
        atol=1e-9,
    )


def test_one_quantile_member_is_that_member(standin_backends, data):
    X, y = data
    model = lazy.LazyEnsembleModel(["tabicl"], pooling="quantile").fit(X, y)
    member = lazy.LazyModel("tabicl").fit(X, y)
    values = np.linspace(y.min(), y.max(), 50)
    np.testing.assert_allclose(
        model.predict_distribution(X[:10]).cdf(values),
        member.predict_distribution(X[:10]).cdf(values),
        atol=1e-12,
    )


@pytest.mark.parametrize("pooling", ensemble.POOLINGS)
def test_predictions_have_the_documented_shapes(
    standin_backends, data, pooling
):
    X, y = data
    model = lazy.LazyEnsembleModel(["tabpfn", "tabicl"], pooling=pooling)
    model.fit(X, y)
    grid = model.native_grid_
    pdfs = model.predict_proba(X[:7])
    assert pdfs.shape == (7, grid.n_bins)
    np.testing.assert_allclose((pdfs * grid.widths).sum(axis=1), 1.0)
    trapezoid = lazy.Grid.linear(-4.0, 4.0, 300, normalization="trapezoid")
    on_grid = model.predict_proba(X[:7], trapezoid)
    np.testing.assert_allclose(
        np.trapezoid(on_grid, trapezoid.centers, axis=1), 1.0
    )
    assert model.predict(X[:7], method="mode").shape == (7,)
    assert model.predict_quantiles(X[:7]).shape == (7, 3)
    assert model.predict_interval(X[:7], 0.68).shape == (7, 2)
    pit = model.predict_pit(X[:7], y[:7])
    assert pit.shape == (7,)
    assert np.all((pit >= 0) & (pit <= 1))
    assert np.isfinite(model.score(X, y))
    table = model.evaluate(X, y, method="mode")
    assert table["model"].iloc[0] == model.name_
    assert model.name_ == f"{pooling}(tabpfn:v0, tabicl:v0)"


def test_chunking_changes_nothing(standin_backends, data):
    X, y = data
    whole = lazy.LazyEnsembleModel(["tabpfn", "limix"], chunk_size=0)
    chunked = sklearn_base.clone(whole).set_params(chunk_size=7)
    np.testing.assert_allclose(
        whole.fit(X, y).predict_proba(X),
        chunked.fit(X, y).predict_proba(X),
    )


def test_quantiles_reduce_one_pooled_chunk_at_a_time(
    standin_backends, data, monkeypatch
):
    X, y = data
    model = lazy.LazyEnsembleModel(["tabpfn", "limix"], chunk_size=7)
    expected = model.fit(X, y).predict_distribution(X).ppf([0.1, 0.9])

    monkeypatch.setattr(
        lazy.LazyEnsembleModel,
        "_predict_distribution",
        standins.refuse_every_row,
    )
    # Equal up to rounding: numpy's reductions over one chunk's masses and
    # over every row's can differ in the last bit (one row here, 9e-15).
    np.testing.assert_allclose(
        model.predict_quantiles(X, [0.1, 0.9]), expected, rtol=1e-12
    )


# -- the pooling grid --------------------------------------------------------


def test_the_pooling_grid_covers_the_targets_with_a_margin(gaussian_data):
    model = _fit_gaussians("geometric", gaussian_data)
    grid = model.native_grid_
    assert grid.normalization == "histogram"
    assert grid.y_min == pytest.approx(-3.0 - 0.25 * 6.0)
    assert grid.y_max == pytest.approx(3.0 + 0.25 * 6.0)
    # As fine as the members' 0.0012-wide buckets.
    assert grid.widths[0] <= 24.0 / 20_000 + 1e-12
    assert model.provenance_["pool_grid"]["n_bins"] == grid.n_bins


def test_the_pooling_grid_stops_where_every_member_does(gaussian_data):
    X, y, _ = gaussian_data
    member = Gaussian(
        0.0,
        0.5,
        y_grid=lazy.Grid.linear(-3.2, 3.2, 100, normalization="trapezoid"),
    )
    member.fit(X, y)
    # A member without a native grid answers on its default grid.
    del member.native_grid_
    grid = ensemble._pool_grid((-3.0, 3.0), [member.grid_], None)
    assert (grid.y_min, grid.y_max) == pytest.approx((-3.2, 3.2))
    assert grid.n_bins == ensemble.MIN_POOL_BINS


@pytest.mark.parametrize("pooling", ["linear", "geometric", "quantile"])
def test_pooling_matches_a_plain_weighted_sum_to_the_bit(pooling):
    grid = grid_lib.Grid.linear(0.0, 1.0, 40, normalization="histogram")
    rng = np.random.default_rng(5)
    parts = [
        distributions.HistogramDistribution(
            np.linspace(-0.5, 1.5, n + 1), rng.gamma(0.5, size=(6, n))
        )
        for n in (30, 70)
    ]
    weights = np.array([0.3, 0.7])
    pooled = ensemble._pool(iter(parts), weights, pooling, grid)
    pairs = list(zip(weights, parts, strict=True))
    if pooling == "quantile":
        expected = sum(w * ensemble._quantiles(p, grid) for w, p in pairs)
        assert pooled.locs.tobytes() == expected.tobytes()
        return
    edges = grid.edges
    if pooling == "linear":
        expected = sum(w * p.histogramize(edges).masses for w, p in pairs)
    else:
        floor = ensemble.LOG_FLOOR / (grid.y_max - grid.y_min)
        log_pool = sum(
            w * np.log(p.histogramize(edges).masses / grid.widths + floor)
            for w, p in pairs
        )
        expected = np.exp(log_pool - log_pool.max(axis=1, keepdims=True))
        expected = expected * grid.widths
    assert pooled.masses.tobytes() == expected.tobytes()


def test_a_member_on_the_pooling_grid_keeps_a_tiny_bins_mass():
    grid = grid_lib.Grid.linear(0.0, 1.0, 4, normalization="histogram")
    # The last bin's mass is lost in the CDF's cumulative sums, 1 - (1 - e).
    masses = np.array([[0.5, 0.25, 0.25, 1e-20], [0.0, 0.0, 0.0, 0.0]])
    part = distributions.HistogramDistribution(grid.edges, masses)
    pooled = ensemble._masses(part, grid.edges)
    np.testing.assert_array_equal(pooled, part.probabilities)
    assert pooled[0, -1] > 0


def test_a_pooled_sum_of_negative_zeros_is_zero_as_with_sum():
    weights = np.array([0.3, 0.7])
    terms = [np.array([-0.0, -0.0, 1.0]), np.array([-0.0, 2.0, -0.0])]
    expected = sum(w * term for w, term in zip(weights, terms))
    pooled = ensemble._pooled_sum(weights, iter(terms))
    assert pooled.tobytes() == expected.tobytes()
    assert not np.signbit(pooled[0])


def test_pool_bins_sets_the_resolution(gaussian_data):
    model = _fit_gaussians("linear", gaussian_data, pool_bins=300)
    assert model.native_grid_.n_bins == 300
    assert model.predict_proba(gaussian_data[2]).shape == (3, 300)


def test_y_grid_is_the_default_output_grid(standin_backends, data):
    X, y = data
    grid = lazy.Grid.linear(-5.0, 5.0, 80, normalization="trapezoid")
    model = lazy.LazyEnsembleModel(["tabpfn", "tabicl"], y_grid=grid)
    model.fit(X, y)
    assert model.grid_ == grid
    assert model.predict_proba(X[:3]).shape == (3, 80)
    assert model.predict_proba(X[:3], "native").shape[1] == (
        model.native_grid_.n_bins
    )
    other = lazy.Grid.linear(-5.0, 5.0, 40, normalization="trapezoid")
    assert model.predict_proba(X[:3], other).shape == (3, 40)


# -- the members -------------------------------------------------------------


def test_members_are_named_after_their_backend(standin_backends, data):
    X, y = data
    model = lazy.LazyEnsembleModel(
        [
            "tabpfn",
            lazy.LazyModel("tabpfn", n_estimators=2),
            standins.QuantileStandIn(),
            "tabpfn",
        ]
    )
    model.fit(X, y)
    assert list(model.named_estimators_) == [
        "tabpfn",
        "tabpfn_2",
        "quantilestandin",
        "tabpfn_3",
    ]
    assert model.named_estimators_.tabpfn_2.n_estimators == 2
    assert model.estimators_[2] is model.named_estimators_["quantilestandin"]
    np.testing.assert_allclose(model.weights_, 0.25)
    assert set(model.provenance_["members"]) == set(model.named_estimators_)
    assert model.provenance_["pooling"] == "geometric"


def test_members_are_clones(standin_backends, data):
    X, y = data
    given = lazy.LazyModel("tabpfn", n_estimators=2)
    model = lazy.LazyEnsembleModel([given, "tabicl"]).fit(X, y)
    assert model.estimators_[0] is not given
    assert not hasattr(given, "estimator_")


def test_random_state_and_device_reach_members_at_their_default(
    standin_backends, data
):
    X, y = data
    model = lazy.LazyEnsembleModel(
        ["tabpfn", lazy.LazyModel("tabicl", random_state=7)],
        random_state=3,
        device="cpu",
    )
    model.fit(X, y)
    tabpfn, tabicl = model.estimators_
    assert tabpfn.random_state == 3
    assert tabicl.random_state == 7
    assert tabpfn.device == tabicl.device == "cpu"
    assert tabpfn.estimator_.random_state_ == 3


def test_a_member_explicit_value_wins():
    member = lazy.LazyModel("tabicl", device="cuda:1", random_state=5)
    configured = ensemble._configure(member, 3, "cpu", 0)
    assert configured.device == "cuda:1"
    assert configured.random_state == 5
    assert member is not configured
    plain = ensemble._configure(Gaussian(), 3, "cpu", 0)
    assert (plain.random_state, plain.device) == (3, "cpu")


def test_get_params_lists_the_members_parameters(standin_backends):
    model = lazy.LazyEnsembleModel(["tabpfn", "tabicl"])
    params = model.get_params()
    assert params["tabpfn__n_estimators"] == 8
    assert isinstance(params["tabicl"], lazy.LazyModel)
    assert "tabpfn__n_estimators" not in model.get_params(deep=False)


def test_set_params_reaches_members_without_touching_the_list(
    standin_backends,
):
    given = ["tabpfn", "tabicl"]
    model = lazy.LazyEnsembleModel(given)
    model.set_params(tabpfn__n_estimators=2, pooling="linear")
    assert given == ["tabpfn", "tabicl"]
    assert model.models[0].get_params()["n_estimators"] == 2
    assert model.pooling == "linear"
    model.set_params(tabicl=lazy.LazyModel("tabicl", n_estimators=3))
    assert model.models[1].n_estimators == 3
    with pytest.raises(ValueError, match="invalid parameter"):
        model.set_params(tabfm__n_estimators=2)
    with pytest.raises(ValueError, match="does_not_exist"):
        model.set_params(tabpfn__does_not_exist=2)


def test_clone_keeps_every_parameter(standin_backends):
    model = lazy.LazyEnsembleModel(
        ["tabpfn", lazy.LazyModel("tabicl", n_estimators=3)],
        pooling="quantile",
        pool_bins=400,
        weights=[1.0, 2.0],
    )
    copy = sklearn_base.clone(model)
    assert copy.get_params()["tabicl__n_estimators"] == 3
    assert copy.pooling == "quantile"
    assert copy.weights == [1.0, 2.0]
    assert copy.models[1] is not model.models[1]


def test_grid_search_tunes_a_member(standin_backends, data):
    X, y = data
    search = model_selection.GridSearchCV(
        lazy.LazyEnsembleModel(["tabpfn", "tabicl"]),
        {"tabpfn__n_estimators": [1, 2]},
        cv=2,
    )
    search.fit(X, y)
    assert search.best_params_["tabpfn__n_estimators"] in (1, 2)
    assert len(search.cv_results_["mean_test_score"]) == 2
    best = search.best_estimator_
    assert (
        best.estimators_[0].n_estimators
        == (search.best_params_["tabpfn__n_estimators"])
    )


@pytest.mark.parametrize(
    "check",
    [
        estimator_checks.check_no_attributes_set_in_init,
        estimator_checks.check_get_params_invariance,
        estimator_checks.check_parameters_default_constructible,
        estimator_checks.check_set_params,
    ],
    ids=lambda c: c.__name__,
)
def test_sklearn_contract(check):
    model = lazy.LazyEnsembleModel(["tabpfn", "tabicl"])
    check(type(model).__name__, model)


# -- validation --------------------------------------------------------------


@pytest.mark.parametrize(
    ("params", "error", "match"),
    [
        ({"models": ["tabpfn"], "pooling": "max"}, ValueError, "pooling"),
        ({"models": "tabpfn"}, ValueError, "non-empty list"),
        ({"models": []}, ValueError, "non-empty list"),
        ({"models": ["tabdpt"]}, lazy.UnknownNameError, "unknown backend"),
        ({"models": [3]}, TypeError, "int"),
        ({"models": ["tabpfn"], "pool_bins": 1}, ValueError, "pool_bins"),
        ({"models": ["tabpfn"], "chunk_size": -1}, ValueError, "chunk_size"),
        ({"models": ["tabpfn"], "weights": [1, 2]}, ValueError, "weights"),
        ({"models": ["tabpfn"], "weights": [[1]]}, ValueError, "weights"),
        ({"models": ["tabpfn"], "weights": [-1]}, ValueError, "weights"),
        ({"models": ["tabpfn"], "weights": [0]}, ValueError, "weights"),
        ({"models": ["tabpfn"], "weights": [np.nan]}, ValueError, "weights"),
        ({"models": ["tabpfn"], "weights": ["a"]}, ValueError, "weights"),
    ],
)
def test_invalid_parameters_fail_at_fit(
    standin_backends, data, params, error, match
):
    X, y = data
    model = lazy.LazyEnsembleModel(**params)  # Construction checks nothing.
    with pytest.raises(error, match=match):
        model.fit(X, y)


def test_a_small_context_warns_with_several_members(standin_backends, data):
    X, y = data
    with pytest.warns(lazy.EnsembleSizeWarning, match="fewer members"):
        lazy.LazyEnsembleModel(["tabpfn", "tabicl"]).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", lazy.EnsembleSizeWarning)
        lazy.LazyEnsembleModel(["tabpfn"]).fit(X, y)


def test_a_large_context_does_not_warn(gaussian_data):
    X = np.linspace(-0.5, 0.5, ensemble.SMALL_CONTEXT_ROWS)[:, None]
    y = np.linspace(-3.0, 3.0, ensemble.SMALL_CONTEXT_ROWS)
    with warnings.catch_warnings():
        warnings.simplefilter("error", lazy.EnsembleSizeWarning)
        lazy.LazyEnsembleModel([Gaussian(), Gaussian(0.1)]).fit(X, y)


def test_a_failed_refit_leaves_the_ensemble_unfitted(standin_backends, data):
    X, y = data
    model = lazy.LazyEnsembleModel(["tabpfn", "tabicl"]).fit(X, y)
    wider = np.column_stack([X, X[:, :2]])
    # The first member refits, the second refuses its parameters.
    model.set_params(tabicl__n_estimators=0)
    with pytest.raises(ValueError, match="positive int"):
        model.fit(wider, y)
    assert not [name for name in vars(model) if name.endswith("_")]
    for features in (X, wider):
        with pytest.raises(exceptions.NotFittedError):
            model.predict(features)


# -- features and persistence ------------------------------------------------


def test_feature_names_reach_the_members(standin_backends, data):
    X, y = data
    frame = pd.DataFrame(X, columns=["a", "b", "c"])
    model = lazy.LazyEnsembleModel(["tabpfn", "tabicl"]).fit(frame, y)
    for member in model.estimators_:
        assert list(member.feature_names_in_) == ["a", "b", "c"]
    np.testing.assert_allclose(
        model.predict_proba(frame[["c", "a", "b"]].iloc[:5]),
        model.predict_proba(frame.iloc[:5]),
    )
    with pytest.raises(ValueError, match="feature names"):
        model.predict_proba(frame.rename(columns={"a": "z"}))


def test_unnamed_features_stay_unnamed(standin_backends, data):
    X, y = data
    model = lazy.LazyEnsembleModel(["tabpfn", "tabicl"]).fit(X, y)
    assert not hasattr(model, "feature_names_in_")
    assert not hasattr(model.estimators_[0].estimator_, "feature_names_in_")
    with pytest.warns(UserWarning, match="has feature names"):
        model.predict_proba(pd.DataFrame(X[:3], columns=["a", "b", "c"]))


def test_a_fitted_ensemble_pickles(standin_backends, data):
    X, y = data
    model = lazy.LazyEnsembleModel(["tabpfn", "tabicl"]).fit(X, y)
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(
        again.predict_proba(X[:5]), model.predict_proba(X[:5])
    )


def test_an_unpickled_ensemble_reports_its_members_new_provenance(
    standin_backends, data
):
    X, y = data
    model = lazy.LazyEnsembleModel(["tabpfn", "tabicl"]).fit(X, y)
    # As if its members were fitted on a GPU under device="auto".
    for member in model.estimators_:
        backend = member.estimator_
        backend.device_ = "cuda:7"
        # In place: the ensemble's provenance holds this same dict.
        backend.provenance_["device"] = "cuda:7"
    again = pickle.loads(pickle.dumps(model))
    for name, member in again.named_estimators_.items():
        assert member.provenance_["device"] != "cuda:7"
        assert again.provenance_["members"][name] == member.provenance_


# -- real checkpoints ----------------------------------------------------------


@pytest.mark.checkpoint
def test_tabpfn_fast_and_tabicl_pool_on_a_cpu():
    pytest.importorskip("tabpfn")
    pytest.importorskip("tabicl")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0.0, 0.1, 300)
    members = [lazy.LazyModel("tabpfn", version="v3.5-fast"), "tabicl"]
    scores = {}
    for pooling in ensemble.POOLINGS:
        model = lazy.LazyEnsembleModel(
            members, pooling=pooling, device="cpu"
        ).fit(X[:200], y[:200])
        pdfs = model.predict_proba(X[200:])
        grid = model.native_grid_
        np.testing.assert_allclose((pdfs * grid.widths).sum(axis=1), 1.0)
        assert model.estimators_[0].device == "cpu"
        scores[pooling] = model.score(X[200:], y[200:])
    singles = [
        lazy.LazyModel(name, device="cpu", **params)
        .fit(X[:200], y[:200])
        .score(X[200:], y[200:])
        for name, params in [
            ("tabpfn", {"version": "v3.5-fast"}),
            ("tabicl", {}),
        ]
    ]
    # Pooling two good models should not fall below the worse of them.
    assert scores["geometric"] > min(singles)


# -- pipelines as members ----------------------------------------------------


@pytest.fixture
def items(data):
    """A table with a text column, a categorical column and numbers."""
    X, y = data
    words = np.array(["red", "green", "blue", "dark", "light"])
    rng = np.random.default_rng(1)
    notes = [" ".join(rng.choice(words, 4)) for _ in range(len(y))]
    frame = pd.DataFrame(X, columns=["a", "b", "c"]).assign(
        notes=notes,
        kind=pd.Categorical(np.array(["p", "q", "r"])[np.arange(len(y)) % 3]),
    )
    return frame, y


def _encoded(n_columns):
    """TabPFN's stand-in behind a classical text encoder."""
    tab = lazy.Tabularizer({"notes": "text_hashing"}, n_columns=n_columns)
    return lazy.make_pipeline(tab, lazy.LazyModel("tabpfn"))


def test_pipelines_pool_the_items_each_encodes(standin_backends, items):
    frame, y = items
    model = lazy.LazyEnsembleModel([_encoded(2), _encoded(4)])
    model.fit(frame, y)
    assert list(model.named_estimators_) == ["tabpfn", "tabpfn_2"]
    label = model.estimators_[0][-1].name_
    assert model.name_ == f"geometric(tabularizer+{label}, tabularizer+{label})"
    # n_columns is the whole context, the table's columns included.
    widths = [m[-1].n_features_in_ for m in model.estimators_[:2]]
    assert widths == [2, 4]
    tabpfn = model.provenance_["members"]["tabpfn"]
    assert tabpfn["steps"] == ["tabularizer"]
    assert tabpfn["model"] == model.estimators_[0][-1].provenance_
    assert model.predict_proba(frame.iloc[:5]).shape[0] == 5


def test_each_member_pipeline_gets_a_seed_of_its_own_for_its_steps(
    standin_backends, items
):
    frame, y = items
    member = lazy.make_pipeline(
        lazy.Tabularizer(
            {"notes": [lazy.augment.TokenDropout(0.3), "text_hashing"]},
            n_columns=2,
        ),
        lazy.augment.Noise(0.01),
        lazy.LazyModel("tabpfn"),
    )
    assert member[1].random_state == 0
    kept = sklearn_base.clone(member).set_params(noise__random_state=11)
    model = lazy.LazyEnsembleModel([member, member, kept], random_state=7)
    model.fit(frame, y)
    seeds = [
        [_members.member_seed(7, index, step) for step in range(2)]
        for index in range(3)
    ]
    fitted = model.estimators_
    # Copies of one pipeline differ in their augmentations' seeds, and so
    # do the steps of one copy; a seed that was given stays; the model
    # takes the ensemble's seed as it is.
    assert [m[0].random_state for m in fitted] == [s[0] for s in seeds]
    assert [m[1].random_state for m in fitted] == [seeds[0][1], seeds[1][1], 11]
    assert seeds[0][0] != seeds[0][1]
    assert [m[-1].random_state for m in fitted] == [7, 7, 7]
    dropped = [m[0].augmentations_["notes"][0].random_state for m in fitted[:2]]
    assert dropped[0] != dropped[1]
    assert member[1].random_state == 0


def test_a_pipeline_that_ends_in_no_density_model_is_refused(items):
    frame, y = items
    member = lazy.make_pipeline(
        lazy.Tabularizer({"notes": "text_hashing"}), "passthrough"
    )
    with pytest.raises(TypeError, match="LazyPipelines that end in one"):
        lazy.LazyEnsembleModel([member]).fit(frame, y)


def test_a_pipelines_model_gets_the_shared_settings(standin_backends, items):
    frame, y = items
    model = lazy.LazyEnsembleModel([_encoded(2)], random_state=7)
    model.fit(frame, y)
    assert model.estimators_[0][-1].random_state == 7
    assert model.models[0][-1].random_state == 0
    assert model.get_params()["tabpfn__tabularizer__n_columns"] == 2


def test_a_pipelines_model_marks_the_columns_its_steps_make(
    standin_backends, items
):
    frame, y = items
    # With no reduction, the table's category reaches the model as one.
    model = lazy.LazyEnsembleModel([_encoded(None)], categorical_features=["a"])
    model.fit(frame, y)
    member = model.estimators_[0][-1]
    assert member.categorical_features == "from_dtype"
    assert list(member.is_categorical_)[-1]
    assert sum(member.is_categorical_) == 1


def test_a_model_member_is_fitted_on_codes_beside_a_pipeline(
    standin_backends, items
):
    """As before pipelines, so that a pickled member reads codes."""
    frame, y = items
    with pytest.raises(ValueError, match="'notes'"):
        lazy.LazyEnsembleModel([_encoded(2), "tabpfn"]).fit(frame, y)
    unencoded = lazy.make_pipeline("passthrough", lazy.LazyModel("tabpfn"))
    model = lazy.LazyEnsembleModel([unencoded, "tabpfn"])
    model.fit(frame.drop(columns="notes"), y)
    np.testing.assert_array_equal(
        model.estimators_[1].categories_[-1], [0.0, 1.0, 2.0]
    )
    assert list(model.estimators_[0][-1].categories_[-1]) == ["p", "q", "r"]


def _int_label_members(item_col):
    return [
        lazy.make_pipeline(
            lazy.Tabularizer({item_col: "text_hashing"}, n_columns=3),
            lazy.LazyModel("tabpfn"),
        ),
        lazy.make_pipeline(
            lazy.Tabularizer({item_col: "text_hashing"}, n_columns=4),
            lazy.LazyModel("tabicl"),
        ),
    ]


@pytest.mark.parametrize(
    ("cols", "task"),
    [
        ([10, 11, 12], "regression"),
        ([1, 0, 2], "regression"),
        ([10, 11, 12], "classification"),
    ],
)
def test_ensemble_of_tabularizer_pipelines_matches_string_twin_on_int_labels(
    standin_backends, cols, task
):
    rng = np.random.default_rng(100 + cols[0])
    n = 24
    notes = [
        " ".join(rng.choice(["red", "green", "blue"], 3)) for _ in range(n)
    ]
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = (
        np.where(x1 > 0, "pos", "neg")
        if task == "classification"
        else 2.0 * x1 + 0.1 * rng.normal(size=n)
    )
    int_df = pd.DataFrame({cols[0]: notes, cols[1]: x1, cols[2]: x2})
    str_df = int_df.rename(columns=str)

    int_ens = lazy.LazyEnsembleModel(
        _int_label_members(cols[0]), task=task
    ).fit(int_df[:18], y[:18])
    str_ens = lazy.LazyEnsembleModel(
        _int_label_members(str(cols[0])), task=task
    ).fit(str_df[:18], y[:18])
    assert not hasattr(int_ens, "feature_names_in_")
    for member in int_ens.estimators_:
        assert not hasattr(member[0], "feature_names_in_")

    int_q, str_q = int_df[18:], str_df[18:]
    np.testing.assert_array_equal(
        int_ens.predict_proba(int_q), str_ens.predict_proba(str_q)
    )
    np.testing.assert_array_equal(
        int_ens.predict(int_q), str_ens.predict(str_q)
    )
    if task == "regression":
        np.testing.assert_allclose(
            int_ens.predict_distribution(int_q).mean(),
            str_ens.predict_distribution(str_q).mean(),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            int_ens.predict_quantiles(int_q, [0.1, 0.5, 0.9]),
            str_ens.predict_quantiles(str_q, [0.1, 0.5, 0.9]),
            rtol=1e-12,
            atol=1e-12,
        )


def test_ensemble_pipeline_keys_are_labels_and_duplicates_are_refused(
    standin_backends,
):
    rng = np.random.default_rng(109)
    n = 24
    arr = rng.normal(size=(n, 3))
    y = 3.0 * arr[:, 0] + 0.05 * rng.normal(size=n)
    permuted = pd.DataFrame(arr, columns=[2, 0, 1])
    str_perm = permuted.rename(columns=str)

    int_ens = lazy.LazyEnsembleModel(
        [
            lazy.make_pipeline(
                lazy.Tabularizer({2: "numeric"}, remainder="drop"),
                lazy.LazyModel("tabpfn"),
            ),
            lazy.make_pipeline(
                lazy.Tabularizer({2: "numeric"}, remainder="drop"),
                lazy.LazyModel("tabicl"),
            ),
        ]
    ).fit(permuted[:18], y[:18])
    str_ens = lazy.LazyEnsembleModel(
        [
            lazy.make_pipeline(
                lazy.Tabularizer({"2": "numeric"}, remainder="drop"),
                lazy.LazyModel("tabpfn"),
            ),
            lazy.make_pipeline(
                lazy.Tabularizer({"2": "numeric"}, remainder="drop"),
                lazy.LazyModel("tabicl"),
            ),
        ]
    ).fit(str_perm[:18], y[:18])
    np.testing.assert_array_equal(
        int_ens.predict_proba(permuted[18:]),
        str_ens.predict_proba(str_perm[18:]),
    )

    labelled = pd.DataFrame(arr, columns=[10, 11, 12])
    with pytest.raises(
        ValueError,
        match=(
            r"names 0.*not a column of X.*\[10, 11, 12\].*"
            r"keys are column labels"
        ),
    ):
        lazy.LazyEnsembleModel(_int_label_members(0)).fit(labelled[:18], y[:18])

    duplicated = pd.DataFrame(arr, columns=[0, 0, 1])
    with pytest.raises(
        ValueError, match=r"X has duplicate column labels \[0\].*unique label"
    ):
        lazy.LazyEnsembleModel(["tabpfn", "tabicl"]).fit(
            duplicated[:18], y[:18]
        )


def test_mixed_ensemble_on_integer_labels_matches_string_twin_and_warns_once(
    standin_backends,
):
    rng = np.random.default_rng(108)
    n = 24
    arr = rng.normal(size=(n, 3))
    y = 2.0 * arr[:, 1] + 0.1 * rng.normal(size=n)
    int_df = pd.DataFrame(arr, columns=[10, 11, 12])
    str_df = int_df.rename(columns=str)

    int_ens = lazy.LazyEnsembleModel(
        [
            lazy.make_pipeline(
                lazy.Tabularizer({10: "numeric"}, n_columns=None),
                lazy.LazyModel("tabpfn"),
            ),
            "tabicl",
        ]
    ).fit(int_df[:18], y[:18])
    str_ens = lazy.LazyEnsembleModel(
        [
            lazy.make_pipeline(
                lazy.Tabularizer({"10": "numeric"}, n_columns=None),
                lazy.LazyModel("tabpfn"),
            ),
            "tabicl",
        ]
    ).fit(str_df[:18], y[:18])

    assert not hasattr(int_ens, "feature_names_in_")
    assert not hasattr(int_ens.estimators_[0][0], "feature_names_in_")
    assert not hasattr(int_ens.estimators_[1].estimator_, "feature_names_in_")
    np.testing.assert_array_equal(
        int_ens.predict_proba(int_df[18:]), str_ens.predict_proba(str_df[18:])
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        int_ens.predict_proba(str_df[18:])
    name_warnings = [
        str(w.message) for w in caught if "has feature names" in str(w.message)
    ]
    assert len(name_warnings) == 1


def test_a_backend_fits_and_predicts_outside_the_callers_autocast(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    seen = []

    def recorded(method):
        """The fake's method, recording the autocast it runs under."""

        def run(self, *args, **kwargs):
            seen.append(
                (
                    torch.is_autocast_enabled("cpu"),
                    torch.get_autocast_dtype("cpu"),
                    torch.get_autocast_dtype("cuda"),
                )
            )
            return method(self, *args, **kwargs)

        return run

    for name in ("fit", "predict"):
        method = getattr(fake_tabpfn.Regressor, name)
        monkeypatch.setattr(fake_tabpfn.Regressor, name, recorded(method))
    X = np.random.default_rng(0).normal(size=(40, 3))
    est = fakes.install("tabpfn", monkeypatch)(
        n_estimators=1, device="cpu", progress=False
    )
    with torch.autocast("cpu", dtype=torch.float16):
        est.fit(X, X[:, 0]).predict_proba(X)
        assert torch.is_autocast_enabled("cpu")
        assert torch.get_autocast_dtype("cpu") == torch.float16
    # Inside, torch's defaults, as outside any autocast.
    assert seen == [(False, torch.bfloat16, torch.float16)] * 2


def test_own_precision_gives_each_device_torchs_default_type():
    torch = pytest.importorskip("torch")
    defaults = {
        device: str(torch.get_autocast_dtype(device)).removeprefix("torch.")
        for device in _ensemble._TORCH_AUTOCAST_TYPES
    }
    assert defaults == _ensemble._TORCH_AUTOCAST_TYPES


# -- classification pools ----------------------------------------------------


@pytest.fixture
def class_data():
    rng = np.random.default_rng(14)
    X = rng.normal(size=(150, 3))
    y = np.where(
        X[:, 0] > 0.45, "high", np.where(X[:, 0] < -0.45, "low", "mid")
    )
    return X[:120], y[:120], X[120:], y[120:]


def test_class_pools_match_closed_form_weights():
    classes = np.array(["a", "b", "c"], dtype=object)
    p1 = np.array([[0.2, 0.5, 0.3], [0.7, 0.2, 0.1]])
    p2 = np.array([[0.6, 0.1, 0.3], [0.2, 0.5, 0.3]])
    parts = [
        distributions.CategoricalDistribution(p1, classes),
        distributions.CategoricalDistribution(p2, classes),
    ]
    weights = np.array([0.25, 0.75])

    linear = ensemble._pool_classes(parts, weights, "linear", classes, False)
    np.testing.assert_allclose(
        linear, 0.25 * p1 + 0.75 * p2, rtol=0, atol=1e-14
    )

    geom = ensemble._pool_classes(parts, weights, "geometric", classes, False)
    expected = (p1**0.25) * (p2**0.75)
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(geom, expected, rtol=0, atol=1e-14)

    zero_p1 = np.array([[0.0, 0.8, 0.2]])
    zero_p2 = np.array([[0.5, 0.5, 0.0]])
    floored = ensemble._pool_classes(
        [
            distributions.CategoricalDistribution(zero_p1, classes),
            distributions.CategoricalDistribution(zero_p2, classes),
        ],
        np.array([0.5, 0.5]),
        "geometric",
        classes,
        False,
    )
    assert np.isfinite(floored).all()
    assert floored.shape == (1, 3)
    np.testing.assert_allclose(floored.sum(axis=1), 1.0, rtol=0, atol=1e-14)


@pytest.mark.parametrize("pooling", ["geometric", "linear"])
def test_ensemble_classifies_and_records_provenance(
    standin_backends, class_data, pooling
):
    X_train, y_train, X_test, y_test = class_data
    model = lazy.LazyEnsembleModel(
        ["tabpfn", "tabicl"], pooling=pooling, chunk_size=7
    ).fit(X_train, y_train)
    assert model.task_ == "classification"
    assert model.n_classes_ == 3
    assert list(model.classes_) == ["high", "low", "mid"]
    probs = model.predict_proba(X_test)
    assert probs.shape == (len(X_test), 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    dist = model.predict_distribution(X_test)
    assert isinstance(dist, distributions.CategoricalDistribution)
    whole = lazy.LazyEnsembleModel(
        ["tabpfn", "tabicl"], pooling=pooling, chunk_size=0
    ).fit(X_train, y_train)
    np.testing.assert_allclose(
        probs, whole.predict_proba(X_test), rtol=0, atol=1e-14
    )
    assert np.isfinite(model.score(X_test, y_test))
    table = model.evaluate(X_test, y_test)
    assert table["model"].iloc[0] == model.name_
    assert model.provenance_["task"] == "classification"
    assert model.provenance_["pooling"] == pooling
    assert "pool_grid" not in model.provenance_
    if pooling == "geometric":
        assert model.provenance_["log_floor"] == ensemble.LOG_FLOOR
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(again.predict_proba(X_test), probs)


def test_ensemble_refuses_quantile_pooling_for_classes(
    standin_backends, class_data
):
    X_train, y_train, _, _ = class_data
    model = lazy.LazyEnsembleModel(["tabpfn", "tabicl"], pooling="quantile")
    with pytest.raises(
        ValueError, match="use pooling='geometric' or pooling='linear'"
    ):
        model.fit(X_train, y_train)
    ordered = pd.Categorical(
        y_train, categories=["low", "mid", "high"], ordered=True
    )
    with pytest.raises(ValueError, match="equals pooling='linear'"):
        model.fit(X_train, ordered)

    linear_ord = lazy.LazyEnsembleModel(
        ["tabpfn", "tabicl"], pooling="linear"
    ).fit(X_train, ordered)
    assert linear_ord.ordered_ is True
    assert linear_ord.predict_quantiles(X_train[:5], [0.5]).shape == (5, 1)


def test_ensemble_handles_single_class_without_loading(
    standin_backends, class_data, monkeypatch
):
    X_train, _, X_test, _ = class_data

    def fail_load(self):
        raise AssertionError("checkpoint loaded")

    monkeypatch.setattr(standins._KNNStandIn, "_load_checkpoint", fail_load)
    model = lazy.LazyEnsembleModel(["tabpfn", "tabicl"]).fit(
        X_train, ["only"] * len(X_train)
    )
    assert model.n_classes_ == 1
    np.testing.assert_array_equal(
        model.predict_proba(X_test), np.ones((len(X_test), 1))
    )
    assert (model.predict(X_test) == "only").all()


def test_ensemble_propagates_and_checks_member_tasks(
    standin_backends, class_data, data
):
    X_train, y_train, _, _ = class_data
    y_int = np.searchsorted(["high", "low", "mid"], y_train)
    clf_pool = lazy.LazyEnsembleModel(
        ["tabpfn", "tabicl"], task="classification"
    ).fit(X_train, y_int)
    assert clf_pool.task_ == "classification"
    assert [m.task_ for m in clf_pool.estimators_] == ["classification"] * 2

    with pytest.raises(ValueError, match="conflicts with classification"):
        lazy.LazyEnsembleModel(
            [lazy.LazyModel("tabpfn", task="regression"), "tabicl"]
        ).fit(X_train, y_train)

    X_reg, y_reg = data
    with pytest.raises(ValueError, match="conflicts with regression"):
        lazy.LazyEnsembleModel([lazy.LazyClassifier("tabpfn"), "tabicl"]).fit(
            X_reg, y_reg
        )

    assert (
        lazy.LazyEnsembleModel([standins.HistogramStandIn()])._has_class_head()
        is True
    )
    assert (
        lazy.LazyEnsembleModel(
            [standins.GaussianDummy(), standins.HistogramStandIn()]
        )._has_class_head()
        is False
    )


def test_real_ensemble_detects_missing_member_class_head(monkeypatch):
    assert (
        lazy.LazyEnsembleModel(["tabpfn", "tabicl"])._has_class_head() is True
    )
    pool = lazy.LazyEnsembleModel(
        [lazy.LazyModel("tabpfn", version="v3"), "tabicl"]
    )
    assert pool._has_class_head() is True
    monkeypatch.delitem(tabpfn._CLASS_RECIPES, "v3")
    assert pool._has_class_head() is False


def test_ensemble_pools_classifying_pipelines(standin_backends, items):
    frame, y_reg = items
    y_cls = np.where(y_reg > np.median(y_reg), "above", "below")
    model = lazy.LazyEnsembleModel([_encoded(2), _encoded(4)]).fit(frame, y_cls)
    assert model.task_ == "classification"
    probs = model.predict_proba(frame.iloc[:5])
    assert probs.shape == (5, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=0, atol=1e-12)


def test_an_old_ensemble_pickle_loads_with_auto_task(gaussian_data):
    state = _fit_gaussians("linear", gaussian_data).__getstate__()
    state.pop("task", None)
    state.pop("task_", None)
    old = ensemble.LazyEnsembleModel.__new__(ensemble.LazyEnsembleModel)
    old.__setstate__(state)
    assert old.task == "auto"
    assert old.task_ == "regression"


def test_ensemble_rejects_member_limit_and_missing_head_before_fitting(
    monkeypatch,
):
    fit_calls = 0
    original_fit = Gaussian.fit

    def tracking_fit(self, X, y=None):
        nonlocal fit_calls
        fit_calls += 1
        return original_fit(self, X, y)

    monkeypatch.setattr(Gaussian, "fit", tracking_fit)

    def fail_download(self):
        raise AssertionError("checkpoint loaded")

    monkeypatch.setattr(
        _ensemble.ContextEnsembleEstimator, "_load_checkpoint", fail_download
    )
    X = np.random.default_rng(17).normal(size=(36, 2))
    y_12 = np.array([f"c{i}" for i in range(12)] * 3)
    y_3 = np.array(["a", "b", "c"] * 12)

    class _TrackingStandIn(standins.HistogramStandIn):
        def fit(self, X, y=None):
            nonlocal fit_calls
            fit_calls += 1
            return super().fit(X, y)

    with pytest.raises(ValueError, match="at most 10 classes"):
        lazy.LazyEnsembleModel(
            [_TrackingStandIn(n_estimators=1, progress=False), "tabfm"],
            pooling="linear",
        ).fit(X, y_12)
    assert fit_calls == 0

    with pytest.raises(NotImplementedError, match="does not classify"):
        lazy.LazyEnsembleModel(
            [_TrackingStandIn(n_estimators=1, progress=False), Gaussian()],
            pooling="linear",
        ).fit(X, y_3)
    assert fit_calls == 0


class _AtomMember(base.BaseDensityRegressor):
    """Member producing a point mass at 0 plus Uniform(0, 1) on grid None."""

    def __init__(self, mass_at_zero=0.5, y_grid=None):
        self.mass_at_zero = mass_at_zero
        self.y_grid = y_grid

    def _fit(self, X, y):
        self.y_range_ = (0.0, 1.0)

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)

    def _predict_distribution(self, X):
        probs = np.tile(
            [self.mass_at_zero, 1.0 - self.mass_at_zero], (len(X), 1)
        )
        return distributions.HistogramDistribution(
            np.array([0.0, 0.0, 1.0]), probs
        )


@pytest.mark.parametrize("pooling", ["linear", "quantile", "geometric"])
def test_pooled_predict_and_evaluate_match_native_distribution(
    standin_backends, data, pooling, monkeypatch
):
    X, y = data
    unchunked = lazy.LazyEnsembleModel(
        ["tabpfn", "tabicl"], pooling=pooling, chunk_size=0
    ).fit(X, y)
    unchunked_dist = unchunked.predict_distribution(X)
    np.testing.assert_array_equal(unchunked.predict(X), unchunked_dist.median())
    np.testing.assert_array_equal(
        unchunked.predict(X, method="mean"), unchunked_dist.mean()
    )

    template = lazy.LazyEnsembleModel(
        ["tabpfn", "tabicl"], pooling=pooling, chunk_size=7
    )
    cv = model_selection.KFold(n_splits=2, shuffle=True, random_state=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        cv_pred = model_selection.cross_val_predict(template, X, y, cv=cv)
    expected_cv = np.empty(len(y), dtype=np.float64)
    for train_idx, test_idx in cv.split(X, y):
        fold = sklearn_base.clone(template).fit(X[train_idx], y[train_idx])
        expected_cv[test_idx] = fold.predict_distribution(X[test_idx]).median()
    np.testing.assert_allclose(cv_pred, expected_cv, rtol=1e-12)

    model = template.fit(X, y)
    dist = model.predict_distribution(X)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        omitted = model.predict(X)
        explicit_med = model.predict(X, method="median")
        mean_pred = model.predict(X, method="mean")
        mode_pred = model.predict(X, method="mode")
        table = model.evaluate(X, y)
    np.testing.assert_array_equal(omitted, explicit_med)
    # Chunked BLAS reductions can differ from whole-array sums in the last bit.
    np.testing.assert_allclose(omitted, dist.median(), rtol=1e-12)
    np.testing.assert_allclose(mean_pred, dist.mean(), rtol=1e-12)
    np.testing.assert_array_equal(
        mode_pred,
        lazy.metrics.grid_point_estimate(
            model.grid_, model.predict_proba(X), "mode"
        ),
    )
    assert table["cde_loss"].iloc[0] == -model.score(X, y)
    assert table["point_estimate"].iloc[0] == "median"
    assert table["bias"].iloc[0] == pytest.approx(float(np.median(omitted - y)))

    monkeypatch.setattr(
        lazy.LazyEnsembleModel,
        "_predict_distribution",
        standins.refuse_every_row,
    )
    monkeypatch.setattr(
        lazy.base, "_BLOCK_BYTES", 7 * 8 * model.native_grid_.n_bins
    )
    calls = 0
    original = lazy.LazyEnsembleModel._distribution_chunks

    def counting(self, features):
        nonlocal calls
        calls += 1
        yield from original(self, features)

    monkeypatch.setattr(
        lazy.LazyEnsembleModel, "_distribution_chunks", counting
    )
    np.testing.assert_allclose(model.predict(X), dist.median(), rtol=1e-12)
    chunked_table = model.evaluate(X, y)
    assert calls == 1 + len(range(0, len(X), 7))
    pd.testing.assert_frame_equal(chunked_table, table)


@pytest.mark.parametrize("pooling", ["linear", "quantile"])
def test_pooled_atom_mixtures_preserve_native_median_and_mean(data, pooling):
    X, y = data
    pool = lazy.LazyEnsembleModel(
        [_AtomMember(0.8), _AtomMember(0.2)], pooling=pooling
    ).fit(X, y)
    dist = pool.predict_distribution(X[:4])
    np.testing.assert_array_equal(pool.predict(X[:4]), dist.median())
    np.testing.assert_array_equal(
        pool.predict(X[:4], method="mean"), dist.mean()
    )
    np.testing.assert_array_equal(
        pool.predict(X[:4], method="mode"),
        lazy.metrics.grid_point_estimate(
            pool.grid_, pool.predict_proba(X[:4]), "mode"
        ),
    )


class _MixedMixtureMember(lazy.base.BaseDensityRegressor):
    """Returns a heterogeneous MixtureDistribution for every row."""

    def __init__(self, y_grid=None):
        self.y_grid = y_grid

    def _fit(self, X, y):
        return self

    def _predict_distribution(self, X):
        n = len(X)
        hist = distributions.HistogramDistribution(
            [0.0, 1.0, 2.0], np.tile([0.4, 0.6], (n, 1))
        )
        quant = distributions.QuantileDistribution(
            [0.2, 0.5, 0.8], np.tile([-0.5, 0.8, 1.8], (n, 1))
        )
        return distributions.MixtureDistribution((hist, quant), [0.5, 0.5])

    def _predict_pdf(self, X, grid):
        return self._predict_distribution(X).on_grid(grid)


@pytest.mark.parametrize("max_edges", [100_000, 1])
def test_quantile_pool_handles_mixed_mixture_member(
    data, monkeypatch, max_edges
):
    X, y = data
    monkeypatch.setattr(ensemble, "_EXACT_PPF_MAX_EDGES", max_edges)
    pool = lazy.LazyEnsembleModel(
        [_MixedMixtureMember(), standins.HistogramStandIn(progress=False)],
        pooling="quantile",
    ).fit(X, y)
    dist = pool.predict_distribution(X[:5])
    assert np.isfinite(dist.ppf([0.1, 0.5, 0.9])).all()


def test_bagged_histogram_mixture_rejects_quantile_component():
    hist = distributions.HistogramDistribution([0.0, 1.0], [[1.0]])
    quant = distributions.QuantileDistribution([0.25, 0.75], [[0.0, 1.0]])
    mixed = distributions.MixtureDistribution((hist, quant), [0.5, 0.5])
    with pytest.raises(
        TypeError,
        match="bagged histogram pooling requires HistogramDistribution",
    ):
        _ensemble._mixture([mixed], np.array([1.0]))
    with pytest.raises(
        TypeError,
        match="bagged histogram pooling requires HistogramDistribution",
    ):
        _ensemble._mixture([quant], np.array([1.0]))
