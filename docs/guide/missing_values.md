# Predicting missing values in one column

Reading an incomplete feature vector and predicting missing entries in a target
column are different operations. When a predictor cell is `NaN`, a model reads
it as an unknown input (see {doc}`interface`). When you want a distribution for
the missing entries of one partially observed column, treat that column as the
target of an ordinary supervised problem using the remaining columns as
features.

Because the model fits only on training rows where the target column is
observed ($R = 1$), it learns the conditional $P(Y \mid X, R = 1)$. That
matches $P(Y \mid X)$ when missingness depends only on the observed predictors
$X$ (missing at random), but selection into the observed subset can bias
predictions when missingness depends on the unobserved value itself (missing
not at random; see {doc}`limits`).

## Single-column recipe

Work from the original table throughout and follow five steps:

1. **Choose one column and its `task` explicitly.** Remove that column from
   both feature matrices, and pass any columns derived from it in `drop` so
   withheld values cannot leak back as predictors.
2. **Fit only on training rows with an observed target.** Choose a backend that
   accepts `NaN` predictors, or place preprocessing inside a
   {class}`~lazy.pipeline.LazyPipeline` so it fits on the training subset
   alone. If no training row observes the column, raise an error naming the
   column.
3. **Call `predict_distribution` only on missing query rows.** If the query
   table has no missing entries in that column, skip prediction altogether.
   Keep the column name, task, original zero-based integer positions, row index
   labels (safe even with duplicate labels), and pandas category order together
   in one result object.
4. **Recover uncertainty or fill a copy.** Read a specific missing cell by
   integer position (for example, its median and 90% interval for regression,
   or its class probabilities and 90% credible set for classification). When
   filling point estimates into a table, work on a deep copy and assign by
   integer position so observed cells, duplicate index labels, and category
   order stay intact.
5. **Evaluate by masking known held-out values.** Report a proper
   distributional score against a simple training baseline on the same rows
   (see [Evaluating under artificial masking](#evaluating-under-artificial-masking)).

The runnable snippet `docs/snippets/missing_values.py` implements this recipe
and exercises it with `tabpfn` (`v3.5-fast`, which runs on CPU for both
regression and classification):

```{literalinclude} ../snippets/missing_values.py
:language: python
:start-after: "# [recipe-start]"
:end-before: "# [recipe-end]"
```

## Worked example

The example builds synthetic training and query tables with gaps in predictors
and in two target columns: numeric `mass` (with a derived column
`mass_plus_x0` excluded via `drop`) and categorical `grade` (with explicit
category order `["low", "mid", "high"]`). Rows 0 and 1 of `query` intentionally
share the label `"obs_0"`, with row 0 observed and row 1 missing in `mass`, to
confirm that positional assignment leaves the observed row unchanged.

```{literalinclude} ../snippets/missing_values.py
:language: python
:start-after: "# [example-start]"
:end-before: "# [example-end]"
```

Run the full script from a checkout with the `tabpfn` extra installed:

```bash
python docs/snippets/missing_values.py
```

The `docs-checks` workflow executes `docs/snippets/*.py` on CPU to keep this
example working against the pinned `tabpfn` `v3.5-fast` checkpoint.

## Evaluating under artificial masking

To check how well the model predicts a column, mask known entries in a
held-out table, run `predict_missing_column`, and compare proper scoring rules
against a simple baseline estimated from the observed training targets:

- **Regression:** {func}`~lazy.metrics.crps` on a shared `Grid`, comparing the
  predicted densities against the empirical training histogram.
- **Classification:** {func}`~lazy.metrics.log_loss` and
  {func}`~lazy.metrics.brier_score`, comparing the predicted class
  probabilities against the observed training class prior.

Artificial random masking corresponds to missing completely at random (MCAR).
Strong scores under artificial masking do not guarantee calibrated predictions
if real gaps depend on the observed covariates or on the missing values
themselves.

## Separate column predictions are not multiple imputation

Fitting one model per partially observed column produces marginal conditionals
for each column given the observed predictors, not a joint distribution across
columns. Separate fits ignore dependence between entries that are missing in
the same row, so drawing independently from each column does not constitute a
joint draw or guarantee valid multiple imputation (for example, Rubin's rules
for downstream variance estimation). Always fit from the original table rather
than previously filled columns so imputation errors do not compound. A public
`LazyImputer` interface is left for separate post-1.0 evaluation.
