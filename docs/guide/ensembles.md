# Ensembles of models

Different foundation models make different errors, so the densities they
predict for the same row differ, and a combination of them can be better than
any one of them. {class}`~lazy.models.ensemble.LazyEnsembleModel` fits several
models on the same context and combines (pools) their predicted distributions
into one. The pooled model has the interface of a single model (see
{doc}`interface`), so `predict_proba`, `predict_quantiles`, `predict_pit`,
`score` and `evaluate` work unchanged:

```python
import lazy

model = lazy.LazyEnsembleModel(
    [
        "tabpfn",
        lazy.LazyModel("limix", bag_size=20_000, n_estimators=32),
        "tabfm",
    ]
)
model.fit(X_train, y_train)
pdfs = model.predict_proba(X_test)
```

Each member is given as a backend name, which builds `LazyModel(name)` at its
defaults, or as a configured {class}`~lazy.models.lazy_model.LazyModel`. A
member is named after its backend, with `_2`, `_3`, etc. appended to repeats,
and its parameters are reachable as `<name>__<parameter>` (e.g.,
`tabfm__n_estimators`), as in scikit-learn's `VotingRegressor`, so `clone` and
the search objects work. The ensemble's `random_state` and `device` are passed
to every member whose own value is still the default (0 and `"auto"`), while a
member given another value keeps it. The fitted members are in `estimators_`
and `named_estimators_`, and `provenance_` holds each member's own provenance
together with the pooling, the weights and the pooling grid.

## Members that see different views

A member can also be a {class}`~lazy.pipeline.LazyPipeline` that ends in a
model, so that members see different views of the same table, such as two
encoders of the same column of items (see {doc}`encoders`):

```python
classical = {"notes": "text_hashing", "cutout": "image_statistics"}
pretrained = {"notes": "text", "cutout": "image"}
model = lazy.LazyEnsembleModel(
    [
        lazy.make_pipeline(lazy.Tabularizer(classical), lazy.LazyModel()),
        lazy.make_pipeline(lazy.Tabularizer(pretrained), lazy.LazyModel()),
    ]
)
model.fit(X_train, y_train)  # the raw table, items included
```

By default each column of images gets a block of statistics beside its
embedding, so the pretrained member also reads the image's statistics, which
are the classical member's view of it; the classical member gets no second
block, as its encoder is already the statistics. For members whose views of
the image share nothing, give the pretrained Tabularizer `statistics=False`.

A pipeline gets the table as it was given, while every other member gets it
as numbers, as before, so a pool that mixes them fails on a column of items
before any member fits. A pipeline is named after the model at its end, and labeled with its
steps (`tabularizer+tabpfn:v3.5`). The ensemble's `random_state` and `device`
reach only that model, and its `categorical_features` does not reach it: the
model marks the columns its steps make, by their type. Each other step of a
pipeline whose `random_state` is still its default gets a seed of its
own, from the member's position and the step's, so copies of one pipeline with an augmentation differ in the view they
see (see {doc}`augmentation`). A pipeline's entry in
`provenance_` holds the names of its steps and its model's provenance.

## Three ways to pool

The members are weighted equally by default, and `weights` gives each member
a weight of its own, in the order of `models`. The weights used, which sum to
one, are recorded in `weights_` and in `provenance_`. For $K$ members with densities $p_k$,
quantile functions $Q_k$ and weights $w_k$ that sum to one ($w_k = 1/K$ by
default), the table defines each pool and when we would use it:

| `pooling`     | Pooled distribution                                                 | When to use it                                                                   |
| ------------- | ------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| `"geometric"` | $\prod_k p_k^{w_k}$, renormalized (also called a log pool).         | The default. Sharper where the members agree, and drops a mode only one predicts. |
| `"linear"`    | $\sum_k w_k p_k$, the mixture of the members.                       | Members that each miss part of the distribution; keeps every mode, but is wider.  |
| `"quantile"`  | $\sum_k w_k Q_k$, the average quantile function (Vincentization).   | Members that agree on the shape and differ in location or width.                 |

```python
model = lazy.LazyEnsembleModel(["tabpfn", "limix", "tabfm"], weights=[2, 1, 1])
```

A member of weight zero has no influence on the pool or its grid, but is still fitted and
evaluated. To inspect each member's prediction before pooling (including
zero-weight members), call `predict_members`:

```python
member_dists = model.predict_members(X_test)  # dict in named_estimators_ order
```

For regression ensembles, {class}`~lazy.plotting.DiagnosticDisplay` also adds
a `"disagreement"` panel that calls `predict_members` one `chunk_size` chunk at
a time (pooling and summarizing each chunk before releasing member
distributions), and plots each member's centered median and central interval
against the `±std(medians)` envelope across all rows sorted by spread.

For classifiers, `predict_members(X_test)` returns member distributions
aligned to `classes_`, before the pool's `class_prior`: when the pool's
`class_prior` is not `"context"`, `predict_proba` and `predict_distribution`
reweight the pooled result by Bayes' rule (a member with its own `class_prior`
still applies it).

```{figure} ../figures/figs/pooling.svg
:class: lazy-figure
:alt: Three panels showing the linear, geometric and quantile pools of two member densities, one with two peaks and one with a single peak.
:width: 100%

**Figure 1.** The three pools of two members, only the first of which predicts
a second mode, drawn from the definitions in the table above. The linear pool
keeps both modes and is the widest, the
geometric pool drops the second mode and is the sharpest, and the quantile
pool keeps the second mode but moves it toward the second member.
```

The members are first evaluated exactly, each on its own native distribution.
For the linear pool (`pooling="linear"`), regression returns a native
{class}`~lazy.distributions.MixtureDistribution` of the positive-weight
members (nested mixtures are flattened, and zero-weight members are dropped),
so its CDF, quantiles, mean, variance, PIT, and CRPS are computed exactly on
the union of the members' knots rather than restricted to `native_grid_`.
Densities evaluated on `native_grid_` still average the components' bin
masses before renormalizing. Gradient attributions through a linear pool
explain the same exact mixture density that `predict_distribution` predicts.

For the geometric pool (`pooling="geometric"`), we compute the probability that
each member places in every bin of one fine grid of equal bins (the
`native_grid_` of the pooled model), pool these bin by bin and renormalize, so
that the pooled model answers with a histogram on that grid. The grid spans the
range of the training targets padded by 25% on each side (cut to the union of
the members' own grids where that is narrower), so the pool does not cut off
the mass that the members place beyond the targets. Its bins are as narrow as
the median bin of the finest member within that range, with between 200 and
10,000 bins, and `pool_bins` sets their number by hand.

Before taking
logarithms, the geometric pool adds a floor of $10^{-10}$ times the uniform
density over the grid to every member's density, so that a bin which one member
$k$ rules out completely is suppressed by a factor of about $10^{-10 w_k}$
($10^{-10/K}$ for equal weights) rather than excluded.

The quantile pool
averages the members' quantiles at the 1,001 levels 0, 0.001, ..., 1, each
clipped to the pooling grid (since the ends of a
bar distribution reach far into the tails), and answers with a
{class}`~lazy.distributions.QuantileDistribution` that lies within the grid.

On classes (`task="classification"` or class targets), members must agree on
the set of class labels and on whether they are ordered (`ordered_`). For
nominal classes, every member's probability columns are aligned by label to
match the ensemble's declared `classes_` from `fit` (including in gradient
attributions). For ordered classes, every member must share the exact declared
order of `classes_`; a mismatch raises `ValueError` naming the member and both
orders. No pooling
grid is used: `"geometric"` pools normalized class probabilities in log space
(floored at $10^{-10} / K$) and `"linear"` averages them on the simplex, while
`"quantile"` is refused (for ordered classes, averaging CDFs equals
`"linear"`). `class_prior` applies post-pooling by Bayes' rule.

## Learning member weights

Equal weights (`weights=None`) stay the default, and no benchmark yet shows
on which data learned weights win over equal weights. Learned weights are
strictly opt-in, either inside {class}`~lazy.models.ensemble.LazyEnsembleModel`
or standalone via {func}`~lazy.optimize_weights`:

```python
# Out-of-fold learned weights (default validation=5 runs 5-fold validation)
model = lazy.LazyEnsembleModel(
    ["tabpfn", "tabfm"],
    pooling="linear",
    weights="auto",
    validation=5,
)
model.fit(X_train, y_train)

# Standalone optimization on already-computed validation distributions
forecasts = model.predict_members(X_val)
result = lazy.optimize_weights(forecasts, y_val, pooling="linear")
```

You can also pass `weights=fn`, a callable receiving `(forecasts, y_eval)` and
returning non-negative weights (normalized to sum to one). Use `groups` to keep
grouped rows together in validation splits and `validation=(X_val, y_val)` to
score an independent holdout set.

With `weight_objective="auto"`, the optimizer minimizes the task's proper score
for the chosen pool:

| `pooling` | Regression default | Nominal classes default | Ordered classes default |
| --- | --- | --- | --- |
| `"geometric"` | NLL (`"nll"`) | log loss (`"log_loss"`) | log loss (`"log_loss"`) |
| `"linear"` | CRPS (`"crps"`) | Brier score (`"brier"`) | RPS (`"rps"`) |
| `"quantile"` | CRPS (`"crps"`) | refused | refused |

All default formulations and linear/quantile combinations are convex in the
simplex weights. Overriding a geometric pool with CRPS, Brier score, or RPS is
non-convex (`convex=False`); multi-start optimization searches from several
starts but may settle in a local minimum.

To shrink learned weights toward equal weights $u = 1 / M$, pass `shrinkage` to
`optimize_weights` or `weight_shrinkage` to
{class}`~lazy.models.ensemble.LazyEnsembleModel`. This adds the scale-aware
quadratic penalty $\lambda \cdot s \cdot \|w - u\|_2^2$ inside the objective,
where $s$ is the equal-pool validation CRPS for `"crps"` (so weights do not
depend on target units) and $1$ for unitless scores (`"nll"`, `"log_loss"`,
`"brier"`, `"rps"`). The default `0.0` turns the penalty off, and `math.inf`
returns equal weights directly; reported `loss` and `equal_loss` are always
unpenalized proper scores. Both `shrinkage` and `weight_shrinkage` are new, off
by default (`0.0`), and have not yet been compared with equal or unpenalized
learned weights ([#751](https://github.com/biprateep/lazy-tfm/issues/751)); a
later release may change or remove them.

When members contain an {class}`~lazy.encoders.AdaptiveReducer`,
weight-learning validation rows remain isolated from each fold's fit and from
the reducer's own `choosing`/`deciding` pools. After fitting,
`weight_provenance_` exposes a
{class}`~lazy.models.ensemble.WeightProvenance` record holding `mode`,
`objective`, `pooling`, `convex`, `split`, read-only `folds`,
`member_losses`, `fold_member_losses`, `learned_loss`, `equal_loss`,
`member_fits`, `refits`, `n_rows`, `n_iter`, `converged`, `skipped`, and
`shrinkage`. Here `member_losses` (and per-fold `fold_member_losses`) holds
each member's loss under the chosen pooling objective (using the same grid,
floor, and quantile clipping as the optimizer), and `skipped` is set to
`"single_member"` or `"constant_target"` when optimization is skipped without
running cross-validation. For `weights="auto"` and callable weights,
`provenance_["weight_learning"]` stores a concise JSON-serializable summary
(encoding `math.inf` shrinkage as `"inf"`); fixed and equal weights omit that
key.

When nesting an ensemble with learned weights inside scikit-learn searches such
as `GridSearchCV` or `cross_validate`, keep three caveats in mind: a one-shot
generator passed to `validation=` cannot be cloned or refitted across search
splits; forwarding `groups` into internal ensemble or `Tabularizer` splits
requires `sklearn.set_config(enable_metadata_routing=True)`; and explicit
positional holdout indices or fold pairs in `validation=` index each inner
search fold positionally rather than the outer dataset (pass an integer fold
count or a CV splitter instead).

## Results on DC1

Runs on the DC1 photometric redshift benchmark show that pooling different
models helps, while pooling the members of one model does not. On a
random subset of 50,000 test galaxies with a context of 43,486 galaxies, scored
on a grid of 0.001 in redshift, the equal geometric pool of TabPFN-3.5, bagged
LimiX-2 (32 members on random bags of 20,000 rows) and TabFM lowered the CDE
loss by 0.277 ± 0.024 relative to TabPFN-3.5, and it was the best calibrated of
the estimators compared (a Kolmogorov-Smirnov distance of its PIT values from
uniform of 0.0092 vs. 0.0100 for TabPFN-3.5).

On the biased training set, the
same pool lowered the CDE loss by 0.301 ± 0.033 relative to LimiX-2, the best
single model there. The cheaper pair of TabPFN-3.5 and TabFM lowered it by
0.308 ± 0.022 on DC1, but only by 0.214 on the biased training set, so we
recommend the three models together as the configuration that holds up in both
regimes.

In contrast, pooling the eight members of TabPFN-3.5 geometrically,
instead of averaging them, lowered the CDE loss on its native grid by only
0.0075.

The models ran the paper's settings, not lazy's defaults: TabPFN-3.5
with `kv_cache="int8"`, TabFM with 4 members, 3 dithers and 10 by 10 bins, and
LimiX-2 with 32 bags of 20,000 rows (one GB10 GPU, lazy-tfm 0.1.0.dev0,
tabpfn 9.0.0).

The pools need a large enough context. The equal geometric pool of the three
models beat the best single model at every context size from 5,000 rows in both
regimes. However, on 1,000 rows of DC1, where TabFM is far behind the other two
models (by 1.38 in CDE loss), the pool gained only 0.06 over the best single
model, and the pair of TabPFN-3.5 and TabFM lost 0.07 (with LimiX-2's bags
half the context, on a grid of 0.01), since an equal pool is dragged down by
its weakest member. Therefore, `fit` warns with an
{class}`~lazy.models.ensemble.EnsembleSizeWarning` when a pool of two or more
members gets fewer than 3,000 context rows, and we suggest fewer members, or
the best single model, at those sizes.

## Cost

Every member is a full model, so a pool costs about the sum of its members in
time and memory, and the members run one after another. LimiX-2 (bagged, and
without its cache, which fell back for lack of memory) and TabFM each took
about 50 times the wall-clock time of TabPFN-3.5 on the 50,000 test galaxies
(4,000 s vs. 80 s), so at those settings the pool of the three models
cost about 50 to 100 times as much as TabPFN-3.5 alone. The pool predicts `chunk_size` rows at a time (8,192 by default), calling each
member once per chunk. For geometric and quantile pools, the members'
distributions of one chunk set the peak memory. For a linear pool, the returned
{class}`~lazy.distributions.MixtureDistribution` retains every positive-weight
member's distribution across all rows, as `predict_members(X)` does (which holds
every member's distribution for every row of `X` in memory at once).

Inverting a linear pool's mixture CDF row by row makes default median
`predict` and `predict_quantiles` about 4 to 6 times slower when a quantile
member is present, and slower still with many bagged members (for example,
about 37 ms per row with one quantile member and one member of 32 bags). Use
`predict_proba` or `dist.histogramize(model.native_grid_.edges)` when speed
matters more than exact off-grid quantiles.

Equal weights remain the default even though learned weights are available
via `weights="auto"`. Learning weights requires additional fits: `K * M + M`
member fits for `K`-fold out-of-fold validation (`6 * M` at the default
`K=5`, i.e., `K` fold fits plus one full-data refit per member), `M` fits and
`0` refits for an independent holdout `validation=(X_val, y_val)`, and `0`
model fits for standalone {func}`~lazy.optimize_weights` on retained
distributions. In the DC1 runs above, fitted exponents lowered the
CDE loss of the geometric pool by 0.378 ± 0.025 relative to TabPFN-3.5, but
they also made its densities too sharp: 12 var(PIT), which is 1 for
calibrated densities, was 1.057 against 0.977 for the equal pool, and the
fitted pool lost 0.154 in CDE loss at z > 1.5.
