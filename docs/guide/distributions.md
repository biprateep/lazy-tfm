# From model output to distribution

The estimators in lazy follow scikit-learn's API, with one difference. The
natural output of these models is a distribution, so
{meth}`~lazy.base.BaseDensityRegressor.predict_proba` returns a density on a
grid of the target rather than class probabilities, and `predict` is a
documented reduction of it. This page describes how each model's answer
becomes a distribution, how it is put on a grid and reduced to a number, and
how lazy scores it. The table lists every method of an estimator and what it
returns:

| Method                              | Returns                                                     |
| ----------------------------------- | ----------------------------------------------------------- |
| `fit(X, y)`                         | The model. Stores the labeled context; no weights change.   |
| `predict_proba(X, y_grid)`          | `(n_samples, n_bins)` densities on `y_grid`.                |
| `predict_pdf(X, y_grid)`            | The same; an alias for when "pdf" reads better.             |
| `predict_cdf(X, y_grid)`            | `(n_samples, n_bins)` CDF values at the bin centers, exact. |
| `predict_distribution(X)`           | The model's own distributions, before any grid (see below). |
| `predict_quantiles(X, quantiles)`   | `(n_samples, n_quantiles)` values, exact.                   |
| `predict_interval(X, coverage)`     | `(n_samples, 2)` bounds of the central interval, exact.     |
| `predict_pit(X, y)`                 | `(n_samples,)` PIT values (randomized at atoms), exact.     |
| `predict(X, method="median")`       | One value per row: `median`, `mean`, `mode` or `peak_mean`. |
| `score(X, y)`                       | Minus the task's proper score (native CRPS for regression). |
| `evaluate(X, y)`                    | A one-row table of every diagnostic metric (or `Evaluation(summary, rows)` with `rows=True`). |

## Each model's native output

TabPFN and LimiX-2 predict the probability of each of several thousand buckets,
TabICL, Kumo Tabular, Causilo and EXAONE Tabular predict 999 quantiles, and
TabFM predicts the probability of equal-mass bins, averaged over shifted copies
of them. TabPOINT predicts a weight for each context row, and its creators'
code turns the weights into quantiles at the same 999 levels. lazy keeps each
of these as one of three kinds of distribution:
{class}`~lazy.distributions.HistogramDistribution` (bucket masses, for TabPFN
and LimiX), {class}`~lazy.distributions.QuantileDistribution` (for TabICL, Kumo
Tabular, Causilo, EXAONE Tabular and TabPOINT) and
{class}`~lazy.distributions.MixtureDistribution` (weighted mixtures of
histograms, quantiles, or nested mixtures flattened on construction, as from
bagging or TabFM's shifted bins). Every operation is exact on the
piecewise-linear CDF that the model implies. For a mixture that includes a
{class}`~lazy.distributions.QuantileDistribution`, `bins`, `to_histogram()`,
and `to_qp()` raise `TypeError` because knots can vary by row; call
`histogramize(bins)` with explicit edges instead.

`predict_distribution` returns this answer as it is, as a
{mod}`lazy.distributions` object whose methods follow scipy.stats and LSST
DESC's [qp](https://github.com/LSSTDESC/qp):

```python
dist = model.predict_distribution(X_test)   # one per row
dist.pdf(y)            # densities at any values of y
dist.cdf(y)            # cumulative probabilities
dist.pit(y_true)       # each row's PIT (randomized at atoms)
dist.crps(y_true)      # each row's CRPS, exact
dist.ppf([0.16, 0.5, 0.84])                # quantiles, exact
dist.mean(), dist.median(), dist.mode(), dist.std()
dist.interval(0.68)    # central credible interval
dist.rvs(100, random_state=0)              # samples
dist[:10]              # the first ten rows
ensemble = dist.to_qp()   # a qp.Ensemble, for RAIL (the qp extra)
```

Since the operations are exact, `predict_quantiles(X, q)` equals
`predict_distribution(X).ppf(q)`, up to float rounding, and never goes through
a grid, and
`predict_interval(X, coverage)` gives the bounds of the central interval in the
same way. The `pdf` and `cdf` methods evaluate every row at every value, so
`dist.cdf(y_true)` has shape `(n, n)`. The `pit` method instead evaluates each
row at its own value: $F_i(y_i)$ where there is no point mass (matching the
diagonal of `dist.cdf(y_true)`), and a uniform draw on $[F_i(y_i-), F_i(y_i)]$
at any atom, using `random_state`; `predict_pit(X, y, random_state=...)`
delegates to it in the same way.
The `crps` method returns each row's exact continuous ranked probability score
directly from the native distribution, without a grid.

For RAIL and other qp users, `to_qp` converts any of the three kinds to a
`qp.Ensemble`, and {func}`~lazy.distributions.from_qp` converts a histogram or
quantile ensemble back (both need the `qp` extra, see {doc}`../installation`).

### Operations by distribution kind

The table below lists the operations on the five
distribution kinds: {class}`~lazy.distributions.HistogramDistribution` (Hist),
{class}`~lazy.distributions.QuantileDistribution` (Quant),
{class}`~lazy.distributions.MixtureDistribution` (Mix), nominal
{class}`~lazy.distributions.CategoricalDistribution` (Nom), and ordered
{class}`~lazy.distributions.CategoricalDistribution` (Ord). Cells say whether
an operation is **Exact**, **Approx**, or what exception it raises.

| Operation | Hist | Quant | Mix | Nom | Ord |
| --- | --- | --- | --- | --- | --- |
| `npdf`, `len(dist)` | Exact | Exact | Exact | Exact | Exact |
| `dist[rows]`, `concatenate` | Exact | Exact | Exact (same components and weights) | Exact | Exact |
| `pdf(values)` | Exact | Exact | Exact | `AttributeError` (use `pmf`) | `AttributeError` (use `pmf`) |
| `pmf(values)` / `pmf(labels)` | Exact (atom masses) | Exact (atom masses) | Exact (atom masses) | Exact (`ValueError` unknown label) | Exact (`ValueError` unknown label) |
| `cdf(values)` / `cdf(labels)` | Exact | Exact | Exact | `TypeError` | Exact |
| `sf(values)` | Exact | Exact | Exact | `AttributeError` | `AttributeError` |
| `ppf(levels)` | Exact | Exact | Exact | `TypeError` | Exact |
| `quantiles(levels)` | Exact (alias of `ppf`) | Exact (alias of `ppf`) | Exact (alias of `ppf`) | `AttributeError` | `AttributeError` |
| `median()` | Exact | Exact | Exact | `TypeError` | Exact |
| `interval(coverage)` | Exact (central) | Exact (central) | Exact (central) | `TypeError` (use `credible_set`) | Exact (equal-tailed) |
| `credible_set(coverage)` | `AttributeError` (use `interval`) | `AttributeError` (use `interval`) | `AttributeError` (use `interval`) | Exact | Exact |
| `mean()` | Exact | Exact | Exact | `AttributeError` | `AttributeError` |
| `var()`, `std()` | Exact | Exact | Exact | `AttributeError` | `AttributeError` |
| `mode()` | Exact (densest bucket) | Exact (densest segment) | Exact (densest union interval) | Exact (first peak class) | Exact (first peak class) |
| `pit(values, random_state=0)` | Exact; randomized at atoms | Exact; randomized at atoms | Exact; randomized at atoms | `TypeError` | Exact (randomized) |
| `crps(values)` | Exact | Exact | Exact | `AttributeError` | `AttributeError` (use `metrics.ranked_probability_score`) |
| `log_prob(y)` | `AttributeError` | `AttributeError` | `AttributeError` | Exact (`ValueError` unknown label) | Exact (`ValueError` unknown label) |
| `entropy()` | `AttributeError` | `AttributeError` | `AttributeError` | Exact (nats) | Exact (nats) |
| `codes(labels)`, `n_classes` | `AttributeError` | `AttributeError` | `AttributeError` | Exact (`ValueError` unknown label) | Exact (`ValueError` unknown label) |
| `rvs(size, random_state=None)` | Exact | Exact | Exact | Exact | Exact |
| `histogramize(bins)` | Exact (truncates outside) | Exact (truncates outside) | Exact (truncates outside) | `AttributeError` | `AttributeError` |
| `on_grid(grid)` | Exact masses, grid norm | Exact masses, grid norm | Exact masses, grid norm | `AttributeError` | `AttributeError` |
| `bins` | Exact | `AttributeError` | Exact (hist-only); `TypeError` if any Quant | `AttributeError` | `AttributeError` |
| `to_histogram()` | `AttributeError` | `AttributeError` | Exact (hist-only); `TypeError` if any Quant | `AttributeError` | `AttributeError` |
| `to_qp()` | Exact; `ValueError` pure atom | Approx between knots (exact at knots) | Exact (hist-only); `TypeError` if any Quant; `ValueError` pure atom | `AttributeError` | `AttributeError` |

Class-specific factories include `QuantileDistribution.average`,
`QuantileDistribution.trimmed_average`, `MixtureDistribution.equal`, and
{func}`~lazy.distributions.from_qp` (all `to_qp` and `from_qp` calls raise
`ImportError` if the `qp` extra is not installed). On `MixtureDistribution`,
`mode()` ignores weight-zero components, skips union intervals at most 16 ULPs
wide unless an active component has a positive-mass bucket that narrow covering
the interval, and returns the center of the first eligible interval within
relative `1e-12` of the row's peak density.

### Conventions

- **Bucket edges:** Positive-width buckets are half-open
  `[bins[j], bins[j + 1])` with constant density `mass / width`, and `pdf` is
  `0` outside support. Zero-width buckets `[x, x]` store point masses
  reported by `pmf(values)` (never `pdf(values)`), and `cdf` is
  right-continuous ($F(y) = P(Y \le y)$).
- **The last edge:** `bins[-1]` belongs to the last positive-width bucket,
  matching `np.histogram`, and the outermost knots and tail endpoints of a
  `QuantileDistribution` belong to the segments or tails they end. `ppf(0)`
  and `ppf(1)` remain inside the exact support even when trailing buckets are
  empty or cumulative sums round slightly below `1`.
- **Tails (`QuantileDistribution`):** Mass below `quants[0]` and above
  `quants[-1]` is spread uniformly over one adjacent quantile spacing
  (`[l_1 - (l_2 - l_1), l_1]` and `[l_n, l_n + (l_n - l_{n-1})]`). When
  outermost knots are tied, the tail borrows the nearest positive spacing in
  the row; only an all-equal row stays a pure point mass.
- **Atoms on edges:** In `histogramize(bins)`, a zero-width target bucket
  `[x, x]` receives the point mass at `x` (repeated `[x, x]` buckets after the
  first receive `0`), while positive-width buckets carry continuous mass only.
  On strictly increasing edges such as a {class}`~lazy.grid.Grid`, a point mass
  on an interior edge enters the bin above it and one on the upper edge enters
  the last bin. In `pit`, atom-free rows return exact `F(y)` for every seed,
  while atom rows draw uniformly inside `[F(y-), F(y)]`.
- **Explicit conversions:** `histogramize(bins)` and `on_grid(grid)` drop
  mass outside the target range and renormalize each row (with `on_grid`
  applying the grid's `"histogram"` or `"trapezoid"` normalization). On
  mixtures containing a `QuantileDistribution`, `bins`, `to_histogram()`, and
  `to_qp()` raise `TypeError`; call `histogramize(bins)` with explicit edges
  instead. `HistogramDistribution.to_qp()` merges zero-width buckets into the
  adjacent positive-width bin above (or the last bin at the upper edge).
  `QuantileDistribution.to_qp()` exports the extrapolated knot endpoints so
  `qp` matches at the knots, though `qp.quant` interpolates differently
  between knots; export `histogramize(bins).to_qp()` for an exact copy.

## The grid belongs to the prediction

Fitting does not depend on the output binning. The models place their
internal bins according to the distribution of the *context* targets, and a
grid only enters at the final, exact integration of the distribution over its
bins. Therefore, one fitted model can answer on any number of grids without
being refitted:

```python
import numpy as np
from lazy import Grid
from lazy.datasets import DC1_GRID

model.predict_proba(X_test)                     # the model's native grid
model.predict_proba(X_test, Grid.linear(0.0, 3.0, 300))  # histogram grid
model.predict_proba(
    X_test, Grid.linear(0.0, 3.0, 300, normalization="trapezoid")
)
model.predict_proba(X_test, DC1_GRID)           # the Data Challenge's grid
model.predict_proba(X_test, np.linspace(0.005, 2.995, 300))   # bin centers
```

A grid given at call time takes precedence. The constructor's `y_grid`
(`model.grid_`) is the default for `predict_proba`, `predict_pdf`,
`predict_cdf`, and grid-based point estimates (`method="mode"` or `"peak_mean"`
in `predict` and `evaluate`). By contrast, `predict` (default `"median"`, or
`"mean"`), `score`, and `evaluate`'s distributional metrics (`crps`, `nll`,
`cde_loss`, PIT, and intervals) ignore the constructor's `y_grid` when
`y_grid=None` and evaluate on the native distribution unless an explicit
`y_grid` (such as `model.grid_`) is passed at call time (use
`density_scorer("crps", grid)` in a search).
When both are `None`, a foundation model answers on its **native grid**,
`model.native_grid_`, which loses no information. The table lists the native
grid of each backend:

| Backend  | Native grid                                                         |
| -------- | ------------------------------------------------------------------- |
| `tabpfn` | The bar distribution's buckets, in full (5,000 on v3).               |
| `limix`  | LimiX-2's 5,000 buckets, mapped with the context's mean and spread. |
| `tabicl` | 1,500 equal bins over the context targets, padded by 25% each side. |
| `tabfm`  | The union of every shifted copy's bin edges.                        |
| `kumo`   | 1,500 equal bins over the context targets, padded by 25% each side. |
| `causilo` | 1,500 equal bins over the context targets, padded by 25% each side. |
| `exaone` | 1,500 equal bins over the context targets, padded by 25% each side. |
| `tabpoint` | 1,500 equal bins over the context targets, padded by 25% each side. |

The native bucket grids reach far into both tails, including below zero.
Passing a grid restricts the range, and `"native"` asks for the native grid
explicitly. A plain
{class}`~lazy.base.BaseDensityRegressor` subclass, which has no native grid,
defaults to 200 equal bins over the range of the training targets, padded by
5% on each side. Probability outside the grid is dropped and each density is
renormalized, so a grid should cover the targets (see {doc}`limits`).

On any grid, `predict_proba(X, grid)` is
`predict_distribution(X).on_grid(grid)`. Each bin receives the exact
probability that the distribution places inside it, divided by the bin width,
and each row is then renormalized by the grid's normalization (see below).
Therefore, the densities differ from the bin averages of `dist.pdf` when part
of the distribution lies outside the grid (e.g., the native buckets below zero
on {data}`~lazy.datasets.DC1_GRID`), and on a trapezoid grid, whose rule gives
the first and last bins only half their width. The probability in each bin
before the renormalization is `dist.histogramize(grid.edges).masses`.

## Two normalizations

A density on a grid can be normalized in two ways, and a
{class}`~lazy.grid.Grid` records which one it uses. Under
**`"histogram"`** (the default of `Grid`, `Grid.linear` and `Grid.from_edges`),
the density is constant across each bin, `(pdf * grid.widths).sum() == 1`. Native
grids and non-uniform binnings require this normalization, because the trapezoid
rule misplaces mass when bin widths vary and gives end bins only half the weight
of adjacent interior spacings.

Under **`"trapezoid"`**, unit mass is integrated
over the bin centers by the trapezoid rule, `np.trapezoid(pdf, grid.centers) == 1`.
This is the DC1 and `qp` convention: `Grid.from_centers`, bare bin-center
arrays passed via `y_grid`, {func}`~lazy.base.default_grid`, and
{data}`~lazy.datasets.DC1_GRID` keep `"trapezoid"`, and passing
`normalization="trapezoid"` explicitly selects it on `Grid`, `Grid.linear`, and
`Grid.from_edges` so numbers remain directly comparable with the Data
Challenge. On a histogram grid, multiplying by `grid.widths` gives the exact
probability mass in each bin (and approximates it on a uniform trapezoid grid).

### Migrating from 0.7 (`trapezoid` to `histogram`)

In lazy 0.7, `Grid`, `Grid.linear` and `Grid.from_edges` defaulted to
`"trapezoid"` with a `FutureWarning`. From 0.8.0 onward, those constructors
default to `"histogram"` with no warning, while `Grid.from_centers`, array
`y_grid` inputs, {func}`~lazy.base.default_grid`, and {data}`~lazy.datasets.DC1_GRID`
stay `"trapezoid"`. Pass `normalization="trapezoid"` explicitly where Data
Challenge / `qp` trapezoidal normalization is required:

```python
from lazy import Grid

hist_grid = Grid.linear(0.0, 2.0, 200)                           # "histogram"
dc1_style = Grid.linear(0.0, 2.0, 200, normalization="trapezoid")  # 0.7 / DC1
```

## Point estimates

`predict` and `evaluate` default to the predictive `median` for regression
and the most probable class (`mode`) for classification, with no
`FutureWarning`. On a regressor without an explicit `y_grid`, `"median"` and
`"mean"` are derived directly from each row's native distribution
(`predict_distribution`) rather than discretized onto a grid first, matching
`dist.median()` and `dist.mean()` verbatim. Explicit `method="mode"`,
`method="peak_mean"`, or any explicit `y_grid` (including `y_grid=model.grid_`)
evaluates and reduces tabulated densities on that grid instead.

Note that
`"median"` and `"mean"` are native in `predict` and `evaluate` (when
`y_grid=None`), whereas {func}`~lazy.metrics.summarize`,
{func}`~lazy.metrics.evaluate_grid_pdfs` and {func}`~lazy.plotting.diagnostic_panel`
compute point summaries on the grid PDFs passed to them. The four definitions
disagree when a distribution is skewed or multimodal: `mode` is the highest
peak (DC1's `z_PEAK`), `peak_mean` is the probability-weighted mean over the
contiguous main peak within 5% of that peak (DC1's `z_WEIGHT`), `mean` lands
between separated peaks where probability may be low, and `median` splits
probability mass in half.

To obtain several grid-based definitions at once,
call `predict_proba` once and pass the result to
{meth}`~lazy.base.BaseDensityRegressor.point_estimates` or
{func}`lazy.metrics.grid_point_estimates` rather than rerunning the model.
For exact native quantiles including the median, `predict_quantiles(X, [0.5])`
and `predict(X)` both evaluate on the native forecast without a grid.

### Migrating from 0.7 (`mode` to `median`)

In lazy 0.7, omitting `method=` in `predict` / `evaluate` or `point=` in
{func}`~lazy.metrics.evaluate_grid_pdfs`, {func}`~lazy.metrics.summarize` and
{func}`~lazy.plotting.diagnostic_panel` returned the grid `"mode"` with a
`FutureWarning`. From 0.8.0 onward:

- Omitting `method` / `point` defaults to `"median"` with no warning.
- Passing `method="mode"` (with `y_grid=None`) or `point="mode"` keeps the 0.7
  default-grid mode unchanged, matching 0.7's warning promise.
- Explicit `method="median"` or `method="mean"` with `y_grid=None` now also
  compute native summaries from `predict_distribution` rather than the grid
  (pass `y_grid=model.grid_` to recover the default-grid `"median"` or
  `"mean"`):

```python
from lazy import metrics, plotting

# 0.8.0 default: native median, equal to model.predict_distribution(X).median()
y_median = model.predict(X_test)
table_median = model.evaluate(X_test, y_test)

# Explicit 0.7 behavior: default-grid mode (pass y_grid=model.grid_ for grid density scores too)
y_mode = model.predict(X_test, method="mode")
table_mode = model.evaluate(X_test, y_test, method="mode", y_grid=model.grid_)
summary = metrics.summarize(y_test, grid, pdfs, point="mode", label="TabPFN")
fig = plotting.diagnostic_panel(y_test, grid, pdfs, point="mode")

# Grid-based median/mean matching metrics.summarize(y_test, model.grid_, pdfs):
y_grid_median = model.predict(X_test, method="median", y_grid=model.grid_)
```

```{figure} ../figures/figs/point_estimates.svg
:class: lazy-figure
:alt: A density with a tall skewed peak and a lower second peak, with vertical lines at its mode, peak mean, mean and median.
:width: 100%

**Figure 1.** The four point estimates of one bimodal density, from
{func}`~lazy.metrics.grid_point_estimates`. The mode and the peak mean lie on
the main peak, the median on its flank, and the mean between the two peaks,
where the density is low.
```

## Metrics

{mod}`lazy.metrics` implements the metrics of the LSST DESC PZ Data Challenge,
read off the challenge's own scripts rather than paraphrased, so that the
numbers are directly comparable with those of Schmidt et al. (2020). Each
metric takes the {class}`~lazy.grid.Grid` that the densities are on and scores
them according to the grid's own normalization. On a model's
histogram-normalized native grid it scores them exactly, bin by bin, and on
grids such as {data}`~lazy.datasets.DC1_GRID` it uses the Data Challenge's
trapezoid rule, so that the numbers are the challenge's, byte for byte. Bin
centers alone also work, and are read as a trapezoid grid. To score
densities that are constant across each bin on edges `e`, pass
`lazy.Grid.from_edges(e)` (histogram-normalized by default).

The PDF metrics apply to any target. `score` returns minus the task's proper
score (higher is better): minus the CRPS (in target units) for regression,
minus the full (unhalved) Brier score (twice scikit-learn's binary
`brier_score_loss`, dimensionless) for nominal classes, and minus the ranked
probability score (RPS, dimensionless) for ordered classes. All three share
the energy-score form
$\mathbb{E}\,d(U, y) - \tfrac{1}{2}\mathbb{E}\,d(U, V)$ for independent draws
$U, V$ from the forecast, with $d(u, v) = |u - v|$ for CRPS, rank distance
for RPS, and $d(u, v) = 0$ if $u = v$ else $2$ for the full Brier score.

To
keep the pre-0.10 CDE loss ranking in scikit-learn tools, pass
`scoring=metrics.density_scorer("cde_loss", "native")` for regression (or a
fixed `grid` in place of `"native"`) and
`scoring=metrics.density_scorer("cde_loss")` for classification. For a direct
call, use `metrics.density_scorer("cde_loss", "native")(model, X, y)` or
`metrics.density_scorer("cde_loss")(clf, X, y)`.

The conditional density estimate (CDE)
loss, {func}`~lazy.metrics.cde_loss`, is the mean over objects of the integral
of $p^2$ minus twice the density at the true value, which is the L2 distance
between the estimated and true conditional densities up to a constant that
does not depend on the estimator, so it ranks methods without knowing the true
density (lower is better; it needs a grid or an atom-free native density).
Similarly, negative log likelihood (log loss) needs a probability floor and
shared support.

The probability
integral transform (PIT) of an object is its predicted CDF at the true value,
and the PIT values of a well-calibrated set of densities are uniform on [0,
1]. The metrics compute it from the densities on a grid, while
`predict_pit` and `dist.pit(values, random_state=0)` compute it directly from
the native distribution (randomized uniformly within `[F(y-), F(y)]` at any
point mass/atom, and equal to `F(y)` everywhere else; `dist.pmf(values)`
returns the atom masses while `dist.pdf(values)` leaves point masses out and
returns the continuous density at or immediately to the right of `values`).

With
`y_grid=None`, `evaluate` and {func}`~lazy.metrics.density_scorer` also score
regression models (`crps`, `nll`, `cde_loss`, and PIT values) directly on the
native distribution rather than on the default grid; pass an explicit `y_grid`
(such as `model.grid_`) to keep grid scoring. Histograms on their native
buckets change only by rounding, while quantile models can shift slightly in
`crps`, `nll`, and PIT and can change magnitude and sign in `cde_loss` when
adjacent quantiles sit close together (close non-tied quantiles stay valid with
large positive `cde_loss`).

On rows with a point mass (atom), `nll` is
undefined only when the atom lies at the true value, while `cde_loss` is
undefined whenever the distribution has an atom anywhere (its squared-density
integral diverges): requesting an undefined score by name raises `ValueError`,
and `evaluate` sets it to `NaN` with one `LazyWarning`. On zero-heavy or
point-mass targets (where quantile models can tie at zero and native
`cde_loss` becomes `NaN`), use `crps` or pass an explicit `y_grid` (such as
`model.grid_`).

{func}`~lazy.metrics.pit_statistics` measures their departure from
uniformity in the ways DC1 quotes, each sensitive to a different departure:
the Kolmogorov-Smirnov statistic (and its p-value), the Cramér-von Mises
statistic, DC1's Anderson-Darling statistic on two cuts, (0.05, 0.95) and
(0.01, 0.99), the RMS difference from the uniform quantiles, the KL divergence
of the binned PIT histogram from uniform, and the fraction of PIT values
within 1e-4 of 0 or 1, which marks catastrophic failures.

{func}`~lazy.metrics.pit_coverage` computes the empirical coverage of central
credible intervals at requested nominal levels `q` in `[0, 1]` as the fraction
of finite PIT values with `|pit - 0.5| <= 0.5 * q`, and
{func}`~lazy.plotting.plot_coverage` plots that curve after dropping non-finite
PIT values.

Three further scores also apply to any target. The continuous ranked
probability score, {func}`~lazy.metrics.crps`, is the integral of the squared
difference between the predicted CDF and the step function at the true value;
`dist.crps(y_true)` computes each row's score directly from the native
distribution, without a grid. The negative log likelihood,
{func}`~lazy.metrics.nll`, is the mean of minus the logarithm of the density
at the true value. The pinball loss, {func}`~lazy.metrics.pinball_loss`, scores
a predicted quantile at level $\tau$ by $\tau$ times the residual when the
truth lies above it and $1 - \tau$ times it when the truth lies below. Lower is
better for all three.

The point metrics measure plain residuals, `y_pred - y_true`, in the units of
the target: the bias (their median), $\sigma_{\rm IQR}$ (the interquartile
range divided by 1.349), $\sigma_{\rm MAD}$, the outlier rate beyond
`max(0.06, 3 * sigma_IQR)`, the rate beyond a fixed 0.15, the median absolute
error, the mean absolute error (`mae`), and the root mean squared error
(`rmse`). The outlier thresholds are therefore in the units of the target too.
For photometric redshifts, whose errors grow with `1 + z`, passing `scale="1+y"`
to `summarize` or `evaluate` divides each residual by `1 + y_true`, as the Data
Challenge did, which is needed to reproduce its published numbers.

{func}`~lazy.metrics.evaluate` scores a retained continuous or class
distribution without another model pass, and returns a one-row summary table
with `mae`, `rmse`, `coverage_<level>`, and `width_<level>` (default levels
`(0.68, 0.95)`) alongside the point, density, and PIT metrics.

Pass `rows=True`
to receive `Evaluation(summary, rows)`, where `rows` aligns per-object values
(`y_true`, `y_pred`, `residual`, `abs_error`, `pit`, per-row scores,
`coverage_<level>`, and `width_<level>`) to the pandas index of `y_true` (or
`X` on `model.evaluate`, falling back to `y.index` when `X` has no pandas
index). `metrics.metric_info()` lists every summary and per-row column with its
label, units, task, and direction (`"nominal"` for continuous
`coverage_<level>`). `random_state` seeds the randomized PIT at atoms using one draw vector for
all rows so randomized PIT draws are identical across chunk sizes while other
metrics agree to floating-point rounding.

{func}`~lazy.metrics.summarize` scores densities that the user already has,
from any method, and returns the legacy one-row table, with `crps` and `nll`
columns beside the CDE loss and the PIT statistics. For one fitted model,
`model.evaluate(X, y)` streams native distribution chunks through the same row
builder as `metrics.evaluate` alongside the native `median` point summary
(pass `y_grid=model.grid_` to evaluate tabulated densities on a grid, which
differs for quantile models). When `y_grid=None`, `model.evaluate(X, y,
method="mode")` computes the mode on the model's default grid (matching
`predict(..., method="mode")`), whereas `metrics.evaluate(y, dist,
point="mode")` computes `dist.mode()` natively:

```python
import pandas as pd
from lazy import metrics
from lazy.metrics import summarize

dist = model.predict_distribution(X_test)
ev = metrics.evaluate(y_true, dist, rows=True, label="TabPFN")
info = metrics.metric_info()

table = pd.concat([
    summarize(y_true, grid, pdfs_a, label="TabPFN"),
    summarize(y_true, grid, pdfs_b, label="TabICL"),
])
```

{mod}`lazy.plotting` draws the standard diagnostics (accuracy, calibration and
the sample distribution) identically for every method, so that
comparisons between methods hold up by eye:

```python
from lazy.plotting import diagnostic_panel

fig = diagnostic_panel(y_true, grid, pdfs, label="TabPFN")
fig = diagnostic_panel(y_true, grid, pdfs, point="mode", scale="1+y")
```

Pass four distinct axes from one figure via `axes=` to place those four panels
in row-major order inside an existing layout; `diagnostic_panel` then skips
`fig.tight_layout()` and leaves any caller figure title untouched, returning
that root figure.

Two additional helpers inspect uncertainty sharpness and
subgroup behavior:
{func}`~lazy.plotting.plot_width_vs_error` bins finite, non-negative interval
widths by equal-count quantiles (keeping tied values in the same bin, so a tie
that fills a bin gets its own point bin) and plots the median absolute error
with its 16th-84th percentile band, while
{func}`~lazy.plotting.plot_slices` draws a bar chart of per-group means computed
with pandas `groupby` (preserving declared `pd.Categorical` order), labels each
bar with its finite sample count (`n=...`), and adds a dashed line at zero when
group means cross zero:

```python
from lazy.plotting import plot_width_vs_error

dist = model.predict_distribution(X_test)
width = dist.ppf(0.84) - dist.ppf(0.16)
error = dist.median() - y_test
plot_width_vs_error(width, error)
```

For a full single-pass diagnostic report over a fitted estimator or a retained
distribution, use {class}`~lazy.plotting.DiagnosticDisplay`. It computes
`evaluation_` once (with `rows=True`) without mutating the forecast, defers
drawing until `.plot()`, and draws any subset of `actual_vs_predicted`,
`residuals`, `pit`, `pit_qq`, `coverage`, `width_vs_error` (unscaled
`|y_pred - y_true|` against the first level's interval width), `laws` (on a
grid fitted to the drawn row), `stacked` (on a grid over the central 99% of
predictive quantiles when no `grid` is supplied), `slices` (when `groups` is
supplied), and `disagreement` (for a regression
{class}`~lazy.models.ensemble.LazyEnsembleModel` or when `members` is supplied):

```python
from lazy.plotting import DiagnosticDisplay

display = DiagnosticDisplay.from_estimator(model, X_test, y_test, groups=grp)
display.plot()  # Full report; or display.plot(["pit_qq", "coverage"])
```
