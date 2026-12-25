# Limits and pitfalls

A tabular foundation model answers from its context and from the prior it was
pretrained on, and nothing else (see {doc}`tfm`). This page collects the cases
in which that answer, or the way lazy scores it, should not be taken at face
value.

## Extrapolation

None of the models extrapolated a trend beyond the range of the context. We
trained every model (TabPFN-3.5, TabPFN-3.5-fast, LimiX-2, TabICL and TabFM)
on the noisy chirp without gaps,
{func}`load_dataset("chirp", n_gaps=0) <lazy.datasets.load_dataset>`,
restricted to x < 8 or x < 7, and predicted beyond that range. Every model
reverted toward a flat mean, with an interval that did not cover the curve.
Against the noise-free curve, the mean of each density had an rms error of 1.8
to 2.5, and the 68% interval a coverage of 21% to 55% (see [Measurement
setup](scaling.md#measurement-setup)). Therefore, the width of the predicted
distribution is not a reliable warning of extrapolation, and we recommend
identifying queries outside the range of the context before they are
predicted.

## Values outside the fitted context

At prediction time, lazy emits one combined {class}`~lazy.LazyWarning` per
public call when query features fall outside the context seen at `fit`.
Unseen nominal categories, interior ordered levels, and undeclared levels stay
missing (`NaN`), while declared ordered levels beyond the fitted ends keep
their place one step past that end:

- **Unseen nominal categories:** Non-missing values absent from the context's
  categories (unordered pandas `category` columns or columns marked via
  `categorical_features`) are read as missing (`NaN`). The warning names each
  affected column, up to five sorted unseen values (plus `(+N more)`), and the
  affected row count.
- **Ordered categorical levels absent from the context:** For an ordered pandas
  `category` column (not marked nominal via `categorical_features`), a declared
  level absent from the fitted context receives code `-1` when it lies below
  the lowest known level and code `k` when it lies above the highest of the `k`
  known levels. Several new levels past the same end share that code (`-1` or
  `k`). Known levels keep their codes `0` to `k - 1`, so rows without a new
  level keep identical predictions. A declared level between two known levels
  (interior) stays missing (`NaN`). This rule applies to both regression and
  classification so one rule holds everywhere. Every case emits a
  {class}`~lazy.LazyWarning` stating whether the value was read as one step
  past the end or as missing, and ordered columns are not also checked as
  far-outside numbers. There is no new parameter; to read an end level as
  missing instead, set it to missing (`NaN`) in the data before predicting.

  In our benchmark across 3,996 fits (six backends for regression, four for
  classification; three seeds; 512 context rows), end-level coding lowered
  regression CRPS on 8 datasets by 11.3% (95% bootstrap interval 2.0% to 24.3%
  lower; 6 of 6 models improved; 90% interval coverage moved from 79.9% to
  86.9%). Much of that gain comes from `diamonds`: without `diamonds`, the mean
  CRPS was 4.5% lower (1.1% to 8.4% lower), with all 6 of 6 models still
  improving. Interior levels lowered CRPS by 1.0% (7.1% lower to 3.9% higher;
  4 of 6 models; 90% coverage 88.2% to 88.4%), failing the adoption rule, so
  interior levels remain missing. On 5 classification datasets (four backends),
  end-level coding gave no clear gain (log loss 0.3% higher, Brier score 0.6%
  lower), and was adopted for both tasks so regression and classification
  follow one rule.

  When a {class}`~lazy.Tabularizer` encodes and reduces the table itself (for
  example with `table="reduce"`), categorical columns go through its
  categorical encoder (one-hot encoding by default) rather than the model's
  ordinal coding, so the `-1` and `k` codes do not apply there. Unseen nominal
  categories and absent or undeclared ordered levels are ignored by that table
  encoding and still emit a {class}`~lazy.LazyWarning` stating they were
  ignored.

  Do not use an ordered `category` type when the order carries no monotonic
  trend, such as cyclic columns like months or days of the week, or U-shaped
  relationships (where end coding raised CRPS by 14.5% and reduced 90%
  coverage from 71% to 57%), or when a level is a sentinel code such as
  `"not applicable"` (for example, on an airline rating task, level 0 may be
  such a code, and end coding worsened log loss from 1.60 to 2.19 across all
  four models).
- **Ordered categorical levels outside the declared order:** Non-missing values
  not present in the fit-time declared category order have no position in that
  order, so they are read as missing (`NaN`) and reported in the same column
  entry when both ordered cases occur together.
- **Numeric values far outside the context:** Numeric columns are checked
  against `[min - 5 * span, max + 5 * span]`, where `span = max - min` in the
  fitted context. This range-span threshold was calibrated across the 81 cached
  OpenML-CTR23 and TabArena fold-0 splits with varying numeric columns against
  a row-level budget (at most 0.1% of query rows on average with 1,000 or more
  context rows), warning on 0.010% of rows (6.2% of datasets) at full context,
  0.040% at 1,000 rows, and 0.148% at 200 rows, while catching 85% of columns
  under a 10x unit error at full context. Columns that are constant in the
  context (`span == 0`) or all-`NaN` are skipped, and `NaN` query values never
  warn. Infinities (`±inf`) continue to raise `ValueError`.

Wrappers that call members or pipelines internally (such as
{class}`~lazy.models.ensemble.LazyEnsembleModel`, auto-pipeline
{class}`~lazy.LazyModel`, and {class}`~lazy.calibration.CalibratedClassifier`)
warn once on the raw input table and never on reduced or embedding columns.
Internal reference and perturbation predictions inside {mod}`lazy.interp`
suppress these warnings, while direct `predict*`, `score`, and `evaluate` calls
warn once per call (including on constant-target fits).

## Context and feature limits

Each model was pretrained on contexts and tables up to a maximum size, beyond
which its performance is not guaranteed. TabPFN enforces the limits stored in
each checkpoint (see [Versions](../models/tabpfn.md#versions)) unless
`ignore_pretraining_limits=True`, on the context each member sees, which under
bagging is its bag (see {doc}`scaling`).

LimiX-2 states no maximum context size, but on DC1 photometry its accuracy
degrades above about 20,000 context rows (see {doc}`../models/limix`). On any
data, lazy warns when a member's context is larger, and bagging with a smaller
`bag_size` keeps every member within it (see {doc}`scaling`). lazy also warns
above 60,000 rows on Kumo Tabular, the largest tables it was pretrained on,
and above 100,000 on EXAONE Tabular, to which its own package cuts a larger
context. A TabPOINT regression raises an error where a member would read more
than 10,000 rows, which `bag_size=10_000` avoids, and a TabPOINT classification
warns above 100,000.

Under `transforms="auto"`, TabFM gives each member a random subset of 500
columns when a table has more, and an explicit `transforms` turns that cap off. At the other end, TabFM sizes its
bins to the context, with about five context rows per bin below 500 rows, so a
small context gives it a coarser histogram rather than an overconfident one.
The model pages under {doc}`../models/index` give each model's limits in
full.

On a CPU, TabPFN also refuses contexts above 1,000 rows (v2 to v2.6) or 5,000
rows (v3 and later). In that case we recommend a GPU, TabICLv2, or bags of at
most 5,000 rows (`bag_size=5_000`, with enough members to cover the context;
see {doc}`choosing`).

## Probability outside the grid

Probability outside the grid is dropped and each density is renormalized. A
grid that ends inside the support of a distribution therefore moves its mass
inward and makes it look narrower than it is, and a true value outside the
grid has no density to score. If the targets reach beyond a grid, pass one
that covers them, or use the native grid, which reaches far into both tails
(see {doc}`distributions`). When TabFM takes its bins from a constructor
`y_grid` (`n_coarse_bins="grid"`, see {doc}`../models/tabfm`), a bin of that
grid with no context rows gets zero probability, and a true value in it has
zero density. Such a grid should therefore have context rows in every bin.

```{figure} ../figures/figs/grid_cutoff.svg
:class: lazy-figure
:alt: One skewed density on a grid that covers it and on a grid that ends at 1.5; the short grid's density is higher, and a true value at 2.2 lies beyond it.
:width: 100%

**Figure 1.** One distribution on a grid that covers it (blue) and on a grid
that ends inside it (orange), from
{meth}`~lazy.distributions.HistogramDistribution.on_grid`. The short grid
drops the probability beyond 1.5 and renormalizes the rest, so its density is
higher, and it gives the true value at 2.2 no density.
```

## Discrete targets and the PIT

The PIT statistics assume a continuous target. When the target takes only a
few distinct values (counts, classes stored as numbers, or values rounded to a
coarse precision), the predicted CDF at the true value is not expected to be
uniform even for a well-calibrated model. The PIT histogram and the statistics
computed from it will then flag a miscalibration that may not be there.

## A constant target

When every training target has the same value, every model answers each row
with a point mass at that value, as scikit-learn's regressors do, and runs no
network. Its quantiles, intervals and point estimates are the value, and
{meth}`~lazy.base.BaseDensityRegressor.predict_proba` puts all of the
probability in the grid bin that holds it. The native grid then has three
bins, the middle one centred on the value, spanning 1% of the value on each
side and at least 0.01. The PIT of a target equal to the value is drawn uniformly on [0, 1] using
`random_state`. In
`provenance_`, `constant_target` records the value. A context of one row is
a constant target. A {class}`~lazy.models.ensemble.LazyEnsembleModel` gives
the same point mass, under every pooling, and its pooling grid is that grid.

## Ties at flat-topped peaks

The `mode` is the center of the highest bin, and when several adjacent bins
share the highest density, the first of them is taken. This happens most often
on TabFM, whose histograms are built from equal-mass bins and can have flat
tops several bins wide. On such a row the mode sits at the low edge of the
plateau rather than at a location the model prefers, so `peak_mean` or the
`median` is the better point estimate there (see {doc}`distributions`).

## Very fine output grids

The densities of TabPFN and LimiX-2 come from buckets and those of TabFM from a
histogram, so each model has a resolution of its own, the width of its buckets
or bins. On a much finer grid, the densities of neighboring bins can jitter
around the shape the model predicts, and counting the peaks of a density or
taking its mode can find peaks that are not there. On the
insurance dataset, for example, a grid of 25 USD bins gave 24 rows with two
peaks, while a grid of 100 USD bins gave 3 to 4. Therefore, wherever the peaks
matter, we recommend a grid no finer than the native resolution of the model,
which its native grid (`native_grid_`) shows.

## Categorical columns

A column is categorical only when `categorical_features` marks it: by default, a
column of pandas' `category` type that is not ordered (see {doc}`interface`). An
ordered one is read as the codes of its categories, as numbers in their order.
None of the models guesses that a numeric column with few distinct values is a
category, as some of them do upstream. TabPFN, Kumo Tabular, Causilo, EXAONE
Tabular, TabPOINT and LimiX-2 encode a categorical column as they
were trained to. On LimiX-2, one-hot encoding can widen the table considerably
for a marked column with many categories (up to the 10^6-cell fallback guard),
which increases fit and prediction time and memory. TabICL and TabFM
read its codes, 0 to k - 1 in the order of its categories, as an ordered
quantity. TabPFN up to v3 reads a categorical column of more than 30 categories
as numbers, as its checkpoints are configured to.

## Biased training sets

In-context learning assumes that the context and the queries come from the
same population. When the training set is biased, for example because only
the brightest or easiest objects were labeled, the predicted distributions
inherit the distribution of the context targets, and this mismatch, rather
than the estimator, is usually what limits the accuracy. On DC1,
LimiX-2 performs best in this regime (see {doc}`choosing`).
{func}`~lazy.datasets.fetch_dc1_biased` provides such a training set, with a
representative calibration sample and a representative test set, and
{func}`~lazy.selection.grid_selection` applies the same selection to any
photometry (see {doc}`datasets`). For predicting missing entries in one
partially observed column under the same selection caveat, see
{doc}`missing_values`.
