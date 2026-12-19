# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""LimiX's member preprocessing: upstream's seeds, fitted on context only."""

import ast
import importlib
import inspect
import json
import pickle
import random

import limix_skip
import numpy as np
import pytest

from lazy.models import _limix_preprocess
from lazy.models import _limix_source
from lazy.models import _transforms

needs_limix = pytest.mark.skipif(
    not limix_skip.source_present(),
    reason="needs LimiX's source ($LAZY_LIMIX_SRC)",
)


@pytest.fixture(scope="module")
def features():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(300, 5))
    values[::7, 2] = np.nan
    values[:, 4] = 3.0  # constant: carries nothing
    return values


def test_member_seeds_are_upstreams_draws():
    """Upstream: random.seed(seed); draws of randint(0, 10000), ten each."""
    state = random.getstate()
    try:
        random.seed(5)
        draws = [random.randint(0, 10_000) for _ in range(30)]
    finally:
        random.setstate(state)
    assert _limix_preprocess.member_seeds(5, 3) == [
        (draws[10 * i + 1], draws[10 * i + 2], draws[10 * i + 3])
        for i in range(3)
    ]


def test_member_seeds_leave_the_global_generator_alone():
    state = random.getstate()
    _limix_preprocess.member_seeds(5, 3)
    assert random.getstate() == state


def test_the_recipe_and_the_native_names_are_pipelines():
    assert set(_limix_preprocess.RECIPE.block) <= set(
        _limix_preprocess.PIPELINES
    )
    assert set(_limix_preprocess.NATIVE_TRANSFORMS) == {
        "none",
        "none+original",
        "quantile_uniform",
    }
    assert set(_limix_preprocess.NATIVE_TRANSFORMS) <= set(
        _limix_preprocess.PIPELINES
    )


@needs_limix
def test_the_pinned_recipe_is_upstreams_config():
    # LimiX-2's first regression recipe, which commit 8f03878 kept under
    # this name when it made another one the default.
    root = _limix_source.locate().root
    package = _limix_source._subtrees(root)["model"].parents[1]
    config = package / "config" / "reg_default_noretrieval_v2_lagacy.json"
    if not config.exists():
        pytest.skip("this LimiX source has no ldm_limix/config/")
    pipelines = json.loads(config.read_text())["pipelines"]
    recipe = _limix_preprocess.RECIPE
    assert len(pipelines) == len(recipe.block)
    for token, pipeline in zip(recipe.block, pipelines, strict=True):
        assert pipeline["RebalanceFeatureDistribution"] == dict(
            recipe.pipelines[token]
        )
        assert pipeline["CategoricalFeatureEncoder"] == dict(
            recipe.categorical_encoders[token]
        )
        assert pipeline["FeatureShuffler"] == {"mode": "shuffle"}
        assert set(pipeline) <= {
            "RebalanceFeatureDistribution",
            "CategoricalFeatureEncoder",
            "FeatureShuffler",
            "retrieval_config",
        }
        assert not pipeline["retrieval_config"]["use_retrieval"]
    preprocess = _limix_source.load().preprocess
    default = (
        inspect.signature(preprocess.CategoricalFeatureEncoder.__init__)
        .parameters["onehot_size_fallback"]
        .default
    )
    assert default == recipe.onehot_size_fallback


def _upstream_predictor_defaults(root):
    """LimiXPredictor's keyword defaults and ``self.x = constant`` lines."""
    inference = _limix_source._subtrees(root)["inference"]
    source = (inference / "predictor.py").read_text()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ClassDef) and node.name == "LimiXPredictor":
            init = next(
                item
                for item in node.body
                if isinstance(item, ast.FunctionDef) and item.name == "__init__"
            )
            break
    arguments = init.args.args[-len(init.args.defaults) :]
    values = {
        argument.arg: ast.literal_eval(default)
        for argument, default in zip(arguments, init.args.defaults, strict=True)
        if isinstance(default, ast.Constant)
    }
    for statement in ast.walk(init):
        if (
            isinstance(statement, ast.Assign)
            and isinstance(statement.targets[0], ast.Attribute)
            and isinstance(statement.value, ast.Constant)
        ):
            values[f"self.{statement.targets[0].attr}"] = statement.value.value
    return values


@needs_limix
def test_the_pinned_predictor_settings_are_upstreams():
    defaults = _upstream_predictor_defaults(_limix_source.locate().root)
    recipe = _limix_preprocess.RECIPE
    assert defaults["softmax_temperature"] == recipe.softmax_temperature
    assert defaults["self.preprocess_num"] == recipe.seeds_per_member


def test_whole_blocks_of_the_recipe_are_upstreams():
    block = _limix_preprocess.RECIPE.block
    for blocks in (1, 2, 4):
        assert _limix_preprocess.auto_tokens(8 * blocks) == block * blocks


@pytest.mark.parametrize("n_members", [*range(1, 8), 9, 13, 21, 39])
def test_a_partial_block_keeps_the_recipes_mix(n_members):
    tokens = _limix_preprocess.auto_tokens(n_members)
    blocks, rest = divmod(n_members, 8)
    assert len(tokens) == n_members
    assert tokens[: 8 * blocks] == _limix_preprocess.RECIPE.block * blocks
    remainder = tokens[8 * blocks :]
    n_quantile = remainder.count("auto_quantile")
    assert n_quantile == (rest + 1) // 2
    assert remainder == ("auto_quantile",) * n_quantile + ("auto_power",) * (
        rest - n_quantile
    )


def test_an_unknown_token_is_refused():
    with pytest.raises(ValueError, match="unknown LimiX pipeline"):
        _limix_preprocess.MemberPipeline("nope", (1, 2, 3), shuffle=True)


@needs_limix
@pytest.mark.parametrize("token", sorted(_limix_preprocess.PIPELINES))
def test_a_row_is_transformed_alone(token, features):
    pipeline = _limix_preprocess.MemberPipeline(
        token, (11, 12, 13), shuffle=True
    ).fit(features[:200])
    together = pipeline.transform(features)
    apart = np.vstack(
        [pipeline.transform(features[:200]), pipeline.transform(features[200:])]
    )
    np.testing.assert_array_equal(together, apart)
    assert together.shape[1] == pipeline.n_features_out_


@needs_limix
@pytest.mark.parametrize("n_rows", [3, 37, 300])
@pytest.mark.parametrize("name", sorted(_limix_preprocess.NATIVE_TRANSFORMS))
def test_a_native_transform_is_the_vocabularys(name, n_rows):
    """LimiX's own step equals the scaffold followed by the "none" step."""
    rng = np.random.default_rng(n_rows)
    values = rng.normal(size=(n_rows + 20, 4))
    values[:, 1] = np.exp(2 * values[:, 1])
    values[::3, 0] = np.nan
    values[:, 3] = 2.0  # constant: dropped either way
    context, queries = values[:n_rows], values[n_rows:]
    native = _limix_preprocess.MemberPipeline(
        _limix_preprocess.NATIVE_TRANSFORMS[name], (1, 2, 3), shuffle=True
    ).fit(context)
    (spec,) = _transforms.parse(name)
    scaffold = _transforms.ScaffoldTransform(spec, 0).fit(context)
    plain = _limix_preprocess.MemberPipeline(
        "none", (1, 2, 3), shuffle=True
    ).fit(scaffold.transform(context))
    np.testing.assert_array_equal(
        native.transform(queries), plain.transform(scaffold.transform(queries))
    )


@needs_limix
def test_constant_and_missing_columns_are_dropped(features):
    values = features.copy()
    values[:200, 1] = np.nan  # missing throughout the context
    pipeline = _limix_preprocess.MemberPipeline(
        "none", (1, 2, 3), shuffle=False
    ).fit(values[:200])
    assert pipeline.keep_.tolist() == [True, False, True, True, False]
    np.testing.assert_array_equal(
        pipeline.transform(values[200:]), values[200:, [0, 2, 3]]
    )


def _edge_tables():
    """Contexts and queries with each case a view must get right, by name.

    Returns:
        A dict of tuples (context, query): ties, a column constant on the
        context but not on the queries, gaps, an outlier on each side,
        values beyond the context, and contexts of two and three rows.
    """
    rng = np.random.default_rng(3)
    context = rng.lognormal(size=(40, 4))
    context[:, 1] = np.round(3 * context[:, 1])  # ties
    context[0, 0], context[1, 2] = 60.0, -30.0  # outliers
    context[:, 3] = 2.0  # constant: dropped
    context[::6, 2] = np.nan
    query = rng.lognormal(size=(9, 4)) * 1.5
    query[0] = [1e3, -5.0, np.nan, 7.0]  # beyond the context, and a gap
    query[1] = context[3]  # on the context's values
    # Constant to float64 once powered, so the power transform keeps it.
    near = np.c_[context[:, 0], 1e8 + 1e-7 * rng.normal(size=40)]
    near[::5, 1] = np.nan
    # scipy cannot fit this column's power, but its standardization holds.
    failed = rng.normal(size=(40, 2)) * [1.0, 1e150]
    failed[::7, 1] = np.nan
    return {
        "edges": (context, query),
        "two rows": (context[:2, :3], query[:, :3]),
        "three rows": (context[:3, :3], query[:, :3]),
        "near constant": (near, np.array([[0.3, 1e8 + 2e-7], [0.1, np.nan]])),
        "failed power": (
            failed,
            np.array([[0.2, -3e149], [-0.4, 2e150], [0.1, 0.0], [0.0, np.nan]]),
        ),
    }


@needs_limix
@pytest.mark.filterwarnings("ignore:Degrees of freedom:RuntimeWarning")
@pytest.mark.parametrize(
    "case",
    ["edges", "two rows", "three rows", "near constant", "failed power"],
)
@pytest.mark.parametrize("token", sorted(_limix_preprocess.PIPELINES))
def test_a_views_graph_has_upstreams_values(token, case):
    torch = pytest.importorskip("torch")
    context, query = _edge_tables()[case]
    pipeline = _limix_preprocess.MemberPipeline(
        token, (11, 12, 13), shuffle=True
    ).fit(context)
    tables = tuple(
        torch.tensor(table, requires_grad=True) for table in (context, query)
    )
    views = pipeline.forward(*tables)
    for got, table in zip(views, tables, strict=True):
        np.testing.assert_array_equal(
            got.detach().numpy(), pipeline.transform(table.detach().numpy())
        )
    sum(view.nan_to_num().sum() for view in views).backward()
    for table in tables:
        assert table.grad.isfinite().all()
        np.testing.assert_array_equal(table.grad[table.isnan()].numpy(), 0.0)
    tables = tuple(table.detach() for table in tables)
    # The graph behind the values computes them too, to float64 rounding:
    # its sums run in another order, and torch's SVD is not ARPACK's.
    keep = torch.as_tensor(pipeline.keep_)
    graphs = _limix_preprocess._rebalanced(
        pipeline._rebalance, *(table[:, keep] for table in tables), False
    )
    order = pipeline._shuffler.feature_indices
    for graph, table in zip(graphs, tables, strict=True):
        expected = pipeline.transform(table.numpy())
        np.testing.assert_allclose(
            graph[:, order].numpy(),
            expected,
            rtol=1e-12,
            atol=1e-12 * np.nanmax(np.abs(expected)),
        )


@needs_limix
@pytest.mark.parametrize("token", sorted(_limix_preprocess.PIPELINES))
def test_a_views_gradient_is_that_of_upstreams_refit(token):
    """The gradient of each view, against upstream's own pipeline refitted.

    A finite difference of the power view fits the powers again, by
    scipy's Brent search, to about 1.5e-8 of the power: a noise of that
    over the step. A step of 1e-3 keeps it near 1e-5.
    """
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(5)
    context = rng.lognormal(size=(23, 3))
    context[0, 1] = 40.0
    query = rng.lognormal(size=(7, 3)) * 1.5
    query[0, 0] = 100.0  # beyond the context
    gaps = torch.from_numpy(rng.random((30, 3)) < 0.1)

    def views(context, query):
        """Both views, refitted on the context, a missing value as 0."""
        both = torch.where(gaps, torch.nan, torch.cat([context, query]))
        pipeline = _limix_preprocess.MemberPipeline(
            token, (11, 12, 13), shuffle=True
        ).fit(both[:23].detach().numpy())
        return tuple(
            view.nan_to_num() for view in pipeline.forward(both[:23], both[23:])
        )

    tolerances = {"eps": 1e-3, "atol": 1e-4} if token == "auto_power" else {}
    tables = (
        torch.tensor(context, requires_grad=True),
        torch.tensor(query, requires_grad=True),
    )
    assert torch.autograd.gradcheck(views, tables, **tolerances)
    sum(view.sum() for view in views(*tables)).backward()
    gradient = torch.cat([table.grad for table in tables])
    assert gradient.isfinite().all()
    np.testing.assert_array_equal(gradient[gaps].numpy(), 0.0)


@needs_limix
@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # upstream overflows
def test_a_query_that_overflows_the_power_is_clipped_on_the_graph_too():
    """Upstream then clips every query value to the context's range."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(6)
    context = 10 - rng.lognormal(size=(50, 2))  # powers above 1
    query = np.vstack([[1e300, 1.5], np.median(context, axis=0)])
    pipeline = _limix_preprocess.MemberPipeline(
        "auto_power", (3, 4, 5), shuffle=False
    ).fit(context)
    tables = (torch.tensor(context), torch.tensor(query, requires_grad=True))
    before = _limix_preprocess._clip_count(pipeline._rebalance)
    with pytest.warns(RuntimeWarning, match="clipped"):
        view = pipeline.forward(*tables)[1]
    assert _limix_preprocess._clip_count(pipeline._rebalance) == before + 1
    np.testing.assert_array_equal(
        view.detach().numpy(), pipeline.transform(query)
    )
    view.sum().backward()
    outside = (query < context.min(axis=0)) | (query > context.max(axis=0))
    assert outside[0].all() and not outside[1].any()
    assert (tables[1].grad[0] == 0).all() and (tables[1].grad[1] != 0).all()


@needs_limix
@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # upstream overflows
def test_a_column_upstream_cannot_power_is_constant_on_the_graph():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(6)
    context = rng.normal(size=(50, 2))
    context[:, 1] *= 1e200  # its variance overflows: upstream fills it
    query = rng.normal(size=(4, 2))
    pipeline = _limix_preprocess.MemberPipeline(
        "auto_power", (3, 4, 5), shuffle=False
    ).fit(context)
    tables = tuple(
        torch.tensor(table, requires_grad=True) for table in (context, query)
    )
    views = pipeline.forward(*tables)
    for view, table in zip(views, tables, strict=True):
        np.testing.assert_array_equal(
            view.detach().numpy(), pipeline.transform(table.detach().numpy())
        )
    sum(view.sum() for view in views).backward()
    for table in tables:
        assert table.grad.isfinite().all()
        assert (table.grad[:, 1] == 0).all() and (table.grad[:, 0] != 0).any()


def _powered_pipeline(context):
    """Upstream's power pipeline, fitted on the context, unshuffled."""
    return _limix_preprocess.MemberPipeline(
        "auto_power", (3, 4, 5), shuffle=False
    ).fit(context)


def _central_difference(statistic, tables, index, row):
    """The statistic's slope in one value of column 1 of a table.

    The step is 1e-5 of the value, which suits any scale.
    """
    moved = [table.copy() for table in tables]
    step = 1e-5 * abs(moved[index][row, 1])
    moved[index][row, 1] += step
    up = statistic(*moved)
    moved[index][row, 1] -= 2 * step
    return (up - statistic(*moved)) / (2 * step)


@needs_limix
def test_a_column_whose_power_scipy_cannot_fit_has_upstreams_gradient():
    """Under sklearn 1.9, upstream powers it by scipy's ``NaN`` branch.

    It makes a value of 0 or more missing, and a negative one ``-log1p(-x)``;
    sklearn up to 1.8 keeps the column as it is instead. Either way the
    view moves with the column, and the gradient is that of a central
    difference of upstream's pipeline refitted: the power stays ``NaN``, so
    no fit adds noise.
    """
    torch = pytest.importorskip("torch")
    tables = _edge_tables()["failed power"]
    power = _powered_pipeline(tables[0])._rebalance.worker.named_transformers_[
        "feat_transform_power"
    ]["power_transformer"]
    assert np.isnan(power.lambdas_[1])
    assert np.isfinite(power._scaler.scale_[1])
    weights = np.random.default_rng(7).normal(size=2)

    def statistic(context, query):
        """A weighted sum of the views."""
        pipeline = _powered_pipeline(context)
        return sum(
            float((pipeline.transform(table) @ weights).sum())
            for table in (context, query)
        )

    graph = tuple(torch.tensor(table, requires_grad=True) for table in tables)
    views = _powered_pipeline(tables[0]).forward(*graph)
    sum((view @ torch.tensor(weights)).sum() for view in views).backward()
    # Nonzero values of each sign: the context's rows 1 to 4, the queries'
    # first two.
    for index, rows in ((0, range(1, 5)), (1, range(2))):
        assert {-1.0, 1.0} <= set(np.sign(tables[index][rows, 1]))
        for row in rows:
            np.testing.assert_allclose(
                graph[index].grad[row, 1].item(),
                _central_difference(statistic, tables, index, row),
                rtol=1e-6,
            )
    assert (graph[0].grad[:, 1] != 0).any()


@needs_limix
def test_a_context_with_nothing_to_learn_from_is_refused():
    with pytest.raises(ValueError, match="constant or missing"):
        _limix_preprocess.MemberPipeline("none", (1, 2, 3), shuffle=True).fit(
            np.ones((10, 3))
        )


@needs_limix
def test_a_column_constant_apart_from_missing_values_is_dropped():
    """Else a query's input to the network depends on its chunk.

    The network fills a missing value with the context mean, so the column is
    constant on the context. Before LimiX's commit a917fa0, its
    ``ValidFeatureEncoder`` decides which columns are valid over the context
    and queries together and rescales them by how many are, so a query (and
    the cached context) would see other queries in the chunk.
    """
    torch = pytest.importorskip("torch")
    _limix_source.load()
    encoders = importlib.import_module("lazy.models._limix_ext.model.encoders")
    rng = np.random.default_rng(0)
    context = np.c_[rng.normal(size=50), np.full(50, 5.0)]
    context[7, 1] = np.nan
    queries = np.array([[0.1, 5.0], [0.2, 7.0]])
    pipeline = _limix_preprocess.MemberPipeline(
        "none", (1, 2, 3), shuffle=False
    ).fit(context)
    group = 4  # the network's features per group, padded with zeros
    network_input = encoders.PreprocessPipeline(
        num_features=group,
        nan_handling_enabled=True,
        normalize_on_train_only=True,
        normalize_x=True,
        remove_outliers=False,
        normalize_by_used_features=True,
    )

    def encode(rows):
        x = pipeline.transform(np.concatenate([context, rows]))
        x = np.pad(x, ((0, 0), (0, group - x.shape[1])))
        data = torch.tensor(x, dtype=torch.float32).reshape(1, len(x), 1, -1)
        out = network_input({"data": data, "eval_pos": len(context)})
        return out["data"][0, :, 0].numpy()

    alone, together = encode(queries[:1]), encode(queries)
    np.testing.assert_array_equal(alone, together[: len(alone)])
    np.testing.assert_array_equal(encode(queries[:0]), together[: len(context)])
    assert pipeline.keep_.tolist() == [True, False]


@needs_limix
def test_the_shuffle_is_seeded(features):
    def columns(seed):
        pipeline = _limix_preprocess.MemberPipeline(
            "none", (1, 2, seed), shuffle=True
        ).fit(features[:200, :4])
        return pipeline.transform(np.eye(4))

    np.testing.assert_array_equal(columns(3), columns(3))
    assert not all(
        np.array_equal(columns(3), columns(seed)) for seed in range(4, 10)
    )


@needs_limix
def test_the_pinned_manifest_is_that_of_the_pinned_commit():
    source = _limix_source.locate(download=False)
    if source.commit != _limix_source.LIMIX_COMMIT:
        pytest.skip(f"the LimiX source is at {source.commit}")
    files = _limix_source._files(source.root)
    assert _limix_source._manifest(files) == _limix_source.LIMIX_MANIFEST


def _categorical_table(n_ctx=80, n_q=10, *, seed=0):
    """Mixed numeric + binary + 3-level categorical table with NaNs/unseen."""
    rng = np.random.default_rng(seed)
    ctx, query = (
        np.column_stack(
            [
                rng.normal(size=n),
                rng.integers(0, 2, size=n).astype(float),
                rng.integers(0, 3, size=n).astype(float),
                rng.normal(size=n),
            ]
        )
        for n in (n_ctx, n_q)
    )
    # Unseen category and NaN in query.
    query[0, 2] = 9.0
    query[1, 2] = np.nan
    query[2, 1] = 5.0
    return ctx, query, np.array([False, True, True, False])


@needs_limix
def test_auto_quantile_encodes_common_categories_as_upstream():
    ctx, query, cat = _categorical_table(n_ctx=80, n_q=10, seed=1)
    seeds = (11, 22, 33)
    pipe = _limix_preprocess.MemberPipeline(
        "auto_quantile", seeds, shuffle=False
    ).fit(ctx, categorical=cat)
    # Upstream fits on combined context+query using len(y) as context size.
    preprocess = _limix_source.load().preprocess
    reb = preprocess.RebalanceFeatureDistribution(
        **_limix_preprocess.PIPELINES["auto_quantile"], enable_parallel=False
    )
    reb.fit(ctx, [1, 2], seeds[0])
    reb_ctx, dis_ix = reb.transform(ctx)
    reb_q, _ = reb.transform(query)
    enc = preprocess.CategoricalFeatureEncoder(
        **_limix_preprocess.CATEGORICAL_ENCODERS["auto_quantile"],
        onehot_size_fallback=_limix_preprocess.RECIPE.onehot_size_fallback,
    )
    both, _ = enc.fit_transform(
        np.vstack([reb_ctx, reb_q]), dis_ix, seeds[1], y=np.zeros(len(ctx))
    )
    np.testing.assert_array_equal(pipe.transform(ctx), both[: len(ctx)])
    out_q = pipe.transform(query)
    np.testing.assert_array_equal(out_q, both[len(ctx) :])
    # Row-by-row query transforms match batched transforms (TruncatedSVD
    # matmul rounds by ~1e-15 across batch sizes).
    apart = np.vstack(
        [pipe.transform(query[i : i + 1]) for i in range(len(query))]
    )
    np.testing.assert_allclose(
        out_q, apart, rtol=1e-14, atol=1e-14, equal_nan=True
    )
    # Unseen/missing categories in query become NaN in ordinal_strict columns.
    assert np.isnan(out_q[0]).any()
    assert np.isnan(out_q[1]).any()


@needs_limix
def test_auto_quantile_low_count_categories_obey_strict_threshold():
    ctx, query, cat = _categorical_table(n_ctx=20, n_q=5, seed=2)
    pipe = _limix_preprocess.MemberPipeline(
        "auto_quantile", (11, 22, 33), shuffle=False
    ).fit(ctx, categorical=cat)
    out = pipe.transform(query)
    assert out.shape == (len(query), pipe.n_features_out_)
    # Strict threshold requires min_count >= 10 and unique < n // 10 (20//10=2).
    assert pipe._categorical.transformer is not None
    assert not pipe._categorical.category_mappings


@needs_limix
@pytest.mark.parametrize(
    "token", ["auto_power", "none", "none+original", "quantile_uniform"]
)
def test_onehot_tokens_encode_categories_row_independently(token):
    ctx, query, cat = _categorical_table(n_ctx=60, n_q=8, seed=3)
    pipe = _limix_preprocess.MemberPipeline(
        token, (7, 8, 9), shuffle=False
    ).fit(ctx, categorical=cat)
    # Binary drops to 1 col; 3-level expands to 3 cols -> 4 encoded cols.
    out_ctx = pipe.transform(ctx)
    out_q = pipe.transform(query)
    expected_width = 8 if token == "none+original" else 6
    assert out_ctx.shape[1] == pipe.n_features_out_ == expected_width
    assert np.isfinite(out_ctx).all()
    assert np.isfinite(out_q).all()
    preprocess = _limix_source.load().preprocess
    reb = preprocess.RebalanceFeatureDistribution(
        **_limix_preprocess.PIPELINES[token], enable_parallel=False
    )
    reb.fit(ctx, [1, 2], 7)
    reb_ctx, dis_ix = reb.transform(ctx)
    reb_q, _ = reb.transform(query)
    enc = preprocess.CategoricalFeatureEncoder(
        **_limix_preprocess.CATEGORICAL_ENCODERS[token],
        onehot_size_fallback=_limix_preprocess.RECIPE.onehot_size_fallback,
    )
    both, _ = enc.fit_transform(
        np.vstack([reb_ctx, reb_q]), dis_ix, 8, y=np.zeros(len(ctx))
    )
    np.testing.assert_array_equal(out_ctx, both[: len(ctx)])
    np.testing.assert_array_equal(out_q, both[len(ctx) :])
    # Each query row transforms identically alone or in a batch.
    apart = np.vstack(
        [pipe.transform(query[i : i + 1]) for i in range(len(query))]
    )
    np.testing.assert_array_equal(out_q, apart)
    # Unseen/NaN query rows produce all-zero one-hot blocks.
    assert np.all(out_q[0, 1:4] == 0.0)
    assert np.all(out_q[1, 1:4] == 0.0)
    assert out_q[2, 0] == 0.0
    if token == "auto_power":
        power_cols = pipe._rebalance.worker.transformers_[1][2]
        assert power_cols == [0, 3]


@needs_limix
def test_onehot_size_fallback_returns_rebalanced_features_unchanged():
    rng = np.random.default_rng(17)
    n_ctx, n_q = 2000, 12
    ctx = np.column_stack(
        [rng.normal(size=n_ctx), rng.integers(0, 600, size=n_ctx).astype(float)]
    )
    query = np.column_stack(
        [rng.normal(size=n_q), rng.integers(0, 600, size=n_q).astype(float)]
    )
    pipe = _limix_preprocess.MemberPipeline(
        "auto_power", (1, 2, 3), shuffle=False
    ).fit(ctx, categorical=np.array([False, True]))
    assert pipe._categorical.onehot_fallback_triggered is True
    assert pipe._categorical.transformer is None
    np.testing.assert_array_equal(
        pipe.transform(query), pipe._rebalance.transform(query)[0]
    )


@needs_limix
def test_legacy_two_tuple_seeds_fit_numeric_and_refuse_categorical(features):
    ctx, query = features[:80], features[80:90]
    modern = _limix_preprocess.MemberPipeline(
        "auto_power", (11, 22, 33), shuffle=True
    ).fit(ctx)
    legacy = _limix_preprocess.MemberPipeline(
        "auto_power", (11, 33), shuffle=True
    ).fit(ctx)
    np.testing.assert_array_equal(
        legacy.transform(query), modern.transform(query)
    )
    with pytest.raises(ValueError, match="legacy 2-tuple"):
        _limix_preprocess.MemberPipeline(
            "auto_power", (11, 33), shuffle=True
        ).fit(ctx, categorical=np.array([True] + [False] * (ctx.shape[1] - 1)))


@needs_limix
def test_dropped_categorical_column_shifts_remaining_indices():
    ctx, query, cat = _categorical_table(n_ctx=60, n_q=6, seed=4)
    ctx[:, 1] = 1.0  # constant categorical -> dropped by keep_
    pipe = _limix_preprocess.MemberPipeline(
        "auto_power", (1, 2, 3), shuffle=False
    ).fit(ctx, categorical=cat)
    assert pipe.keep_.tolist() == [True, False, True, True]
    assert pipe._rebalance.dis_ix == [0]
    out = pipe.transform(query)
    assert out.shape == (6, 5)  # 3 (one-hot) + 2 (numeric)
    assert np.isfinite(out).all()


@needs_limix
@pytest.mark.parametrize("token", sorted(_limix_preprocess.PIPELINES))
def test_all_categorical_and_single_categorical_columns(token):
    rng = np.random.default_rng(5)
    all_cat = np.column_stack(
        [rng.integers(0, 2, size=80), rng.integers(0, 3, size=80)]
    ).astype(float)
    for table in (all_cat, all_cat[:, 1:2]):
        pipe = _limix_preprocess.MemberPipeline(
            token, (3, 4, 5), shuffle=False
        ).fit(table, categorical=np.ones(table.shape[1], dtype=bool))
        out = pipe.transform(table[:5])
        assert out.shape == (5, pipe.n_features_out_)
        assert np.isfinite(out).all()


@needs_limix
def test_all_numeric_matches_none_and_skips_categorical_encoder(features):
    ctx, query = features[:120], features[120:135]
    p_none = _limix_preprocess.MemberPipeline(
        "auto_power", (1, 2, 3), shuffle=True
    ).fit(ctx)
    p_false = _limix_preprocess.MemberPipeline(
        "auto_power", (1, 2, 3), shuffle=True
    ).fit(ctx, categorical=np.zeros(ctx.shape[1], dtype=bool))
    assert p_none._categorical is None
    assert p_false._categorical is None
    np.testing.assert_array_equal(
        p_none.transform(query), p_false.transform(query)
    )


@needs_limix
def test_legacy_unpickled_pipeline_without_categorical_transforms_numeric(
    features,
):
    ctx, query = features[:100], features[100:110]
    pipe = _limix_preprocess.MemberPipeline(
        "none", (1, 2, 3), shuffle=False
    ).fit(ctx)
    expected = pipe.transform(query)
    restored = pickle.loads(pickle.dumps(pipe))
    del restored._categorical
    np.testing.assert_array_equal(restored.transform(query), expected)


@needs_limix
def test_mismatched_categorical_mask_and_forward_are_refused():
    torch = pytest.importorskip("torch")
    ctx, query, cat = _categorical_table(n_ctx=60, n_q=5, seed=6)
    with pytest.raises(ValueError, match="categorical mask shape"):
        _limix_preprocess.MemberPipeline(
            "auto_power", (1, 2, 3), shuffle=False
        ).fit(ctx, categorical=np.array([True, False]))
    pipe = _limix_preprocess.MemberPipeline(
        "auto_power", (1, 2, 3), shuffle=False
    ).fit(ctx, categorical=cat)
    with pytest.raises(ValueError, match="categorical columns"):
        pipe.forward(torch.tensor(ctx), torch.tensor(query))
