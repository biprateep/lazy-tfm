# Using scikit-learn

Every model in lazy is a scikit-learn estimator: a regressor, or a classifier
for a target of classes. Its tags declare that it
accepts `NaN` features and requires a target. Four methods differ from those
of a usual estimator:

| Method          | A usual scikit-learn estimator      | A lazy model                                                                                       |
| --------------- | ----------------------------------- | -------------------------------------------------------------------------------------------------- |
| `fit`           | Trains the model.                   | Stores the context and, by default, trains no weights (see [the FAQ](faq.md#what-does-fit-do)).                |
| `predict`       | The prediction.                     | The median of each row's forecast by default, derived from the native distribution when `y_grid=None`. `method=` picks another point estimate. |
| `predict_proba` | A classifier's class probabilities. | Densities on a grid, shape `(n_samples, n_bins)`.                                                  |
| `score`         | R² for a regressor.                 | Minus the task's proper score (higher is better): CRPS for regression, full Brier score for nominal classes, RPS for ordered classes. |

{doc}`distributions` lists every method and what it returns.

## Parameters

As in scikit-learn, the constructor only stores its arguments. `fit`
validates them and loads the checkpoint; TabFM loads its checkpoint at the
first prediction instead. `get_params`, `set_params` and
{func}`sklearn.base.clone` behave as scikit-learn's do, and a clone of a
fitted model is unfitted. `LazyModel` flattens the parameters of its backend
into its own, so `LazyModel("tabpfn").set_params(n_estimators=4)` and
`GridSearchCV(model, {"n_estimators": [4, 8]})` need no prefix. A pool
names the parameters of its members `<name>__<parameter>` (see
{doc}`ensembles`).

## scikit-learn tools

The table lists what each tool does with a lazy model.

| Tool | Result | Notes |
| ---- | ------ | ----- |
| {func}`~sklearn.base.clone` | Works | Copies the parameters; the copy is unfitted. |
| {class}`~sklearn.pipeline.Pipeline` | Works, with a caveat | `fit`, `predict`, `predict_proba` and `score` pass through. A pipeline has none of a model's other methods, takes `y_grid` and `method` by name only, and its `score` drops `y_grid`. Use {class}`~lazy.pipeline.LazyPipeline` instead (see [Pipelines](#pipelines)). |
| {class}`~sklearn.compose.ColumnTransformer` | Works | As a pipeline step before the model. |
| {class}`~sklearn.model_selection.GridSearchCV`, {func}`~sklearn.model_selection.cross_val_score`, default scoring | Works | They maximize `score` (minus CRPS for regression, minus full Brier for nominal classes, minus RPS for ordered classes; at most 0). Regression scores on the native distribution and ignores any constructor `y_grid`. |
| The same, with `scoring=` | Works, with a caveat | A point scorer, such as `"neg_mean_absolute_error"`, scores `predict`, which defaults to the median. {func}`~lazy.metrics.density_scorer` scores the densities instead and indexes classifier probabilities by `classes_` (see [Scorers](#scorers) and [classification](classification.md#with-scikit-learn)). |
| The same, with metadata routing | Works, with a caveat | `y_grid` is an option, not metadata, so routing never passes it on: a grid passed through a router raises `TypeError`, and `score` ignores any constructor `y_grid`. Pass `scoring=metrics.density_scorer("crps", grid)` to search on a fixed grid. `predict`'s `method` can still be requested with `set_predict_request`. |
| The same, with `n_jobs` | Works | Each job runs in a process of its own (see [Parallel jobs](scaling.md#parallel-jobs)). |
| {func}`~sklearn.model_selection.cross_val_predict` | Works, with a caveat | `method="predict"` returns the medians by default. `method="predict_proba"` does not work: scikit-learn treats it as a classifier's method and raises `AttributeError`. Loop over the folds instead. |
| {class}`~sklearn.compose.TransformedTargetRegressor` | Works, with a caveat | Only `predict` is transformed back. It has no `predict_proba`. |
| {class}`~sklearn.ensemble.StackingRegressor`, {class}`~sklearn.ensemble.VotingRegressor`, {class}`~sklearn.ensemble.BaggingRegressor` | Works, with a caveat | They combine `predict`, the medians by default, not the densities. {doc}`ensembles` pools densities. |
| {func}`~sklearn.inspection.partial_dependence` | Works | On `predict`. |
| {func}`~sklearn.utils.estimator_checks.check_estimator` | Fails two checks on purpose | `check_regressors_no_decision_function` fails because `predict_proba` returns densities. `check_dtype_object` fails because a non-numeric cell raises `ValueError`, not `TypeError`. Pass both in `expected_failed_checks`. `regressor_tags.poor_score` is set to `True` because `score` returns minus CRPS (`<= 0`) rather than R², so `check_regressors_train` skips only its `score > 0.5` assertion. The checks fit the model, so a real backend loads its checkpoint. |
| {mod}`pickle`, `joblib` | Works | See {doc}`saving`. |

## Pipelines

{class}`~lazy.pipeline.LazyPipeline` is a scikit-learn
{class}`~sklearn.pipeline.Pipeline` whose last step is a lazy model. It has
every prediction method of the model, with the model's own arguments. Each
one transforms the features with the earlier steps and calls the model on the
result. The model's attributes stay on the model, so the default grid of
`model` below is `model[-1].grid_`. {func}`~lazy.pipeline.make_pipeline` names the steps, as
scikit-learn's `make_pipeline` does:

```python
from sklearn import preprocessing

import lazy

model = lazy.make_pipeline(preprocessing.StandardScaler(), lazy.LazyModel())
model.fit(X_train, y_train)
low, median, high = model.predict_quantiles(X_test, [0.16, 0.5, 0.84]).T
```

A search names a parameter of the model `<step>__<parameter>`, here
`lazymodel__n_estimators`. A step that needs metadata, such as
`sample_weight`, in `transform` at prediction needs scikit-learn's own
`Pipeline`.

## Validation splits

Pass `validation` on {class}`~lazy.Tabularizer` for `reducer="pls"` (or
`table="pls"`) and adaptive reducers ({class}`~lazy.encoders.AdaptiveReducer`).
`pls` cross-validates across every resolved fold; an adaptive reducer uses
**only the last fold** and trains once, so `validation=5` still trains one
network, not five. Five forms are accepted:

- An integer `k >= 2`: K-fold cross-validation (`StratifiedKFold` when
  classifying, `GroupKFold` or `StratifiedGroupKFold` when `groups` is given,
  or `KFold` otherwise), shuffled from `random_state` where applicable.
- A scikit-learn CV splitter (any object with a callable `split` method, such
  as `GroupKFold` or `TimeSeriesSplit`).
- An iterable or generator of `(train, val)` integer index pairs.
- A 1-D array of holdout indices or a boolean holdout mask (accepted by
  adaptive reducers; `pls` cross-validation requires at least 2 folds).
- A separate `(X_val, y_val)` 2-tuple, which is rejected with `ValueError` by
  internal-only consumers (adaptive reducers and `pls`).

`Tabularizer` requests `groups` by default under scikit-learn metadata
routing (`__metadata_request__fit = {"groups": True}`), so grouped searches
with metadata routing enabled propagate `groups` automatically without
calling `set_fit_request(groups=True)`. Explicit step prefixing
(`pipe.fit(X, y, tabularizer__groups=groups)`) also works. After fitting,
`tab.split_provenance_` records the immutable `SplitProvenance` describing the
resolved split (`kind`, `n_rows`, `n_splits`, `splitter_name`, `grouped`,
`chronological`, `covered_rows`, `uncovered_rows`, and `random_state`).

Changing the fold count changes cost linearly for `pls`, which fits NIPALS
once per fold per source it reduces; an adaptive reducer partitions only the
final resolved fold once with no extra outer refit. Leaving `validation=None`
and `groups=None` keeps the default random splits and `random_state` seeding.
When `validation` is passed as a splitter with its own `random_state`, that
splitter's seed governs its folds while the estimator's `random_state`
continues to seed sub-splits, dropout, and network initialization.

## Scorers

scikit-learn's named scorers score `predict`, one number per row.
{func}`~lazy.metrics.density_scorer` returns a scorer for the predicted
distributions, negated so that higher is better. It defaults to
`score="auto"`, which picks CRPS for regression, the full (unhalved) Brier
score for nominal classification, and the ranked probability score (RPS) for
ordered classification.

{data}`~lazy.metrics.SCORER_NAMES` lists all seven accepted names:

| Name | Regression | Nominal classifier | Ordered classifier |
| ---- | ---------- | ------------------ | ------------------ |
| `"auto"` (default) | `-crps` | `-brier` | `-rps` |
| `"crps"` | `-crps` | `ValueError` | `-rps` |
| `"cde_loss"` | `-cde_loss` | `-class_cde_loss` | `-class_cde_loss` |
| `"nll"` | `-nll` | `-log_loss` | `-log_loss` |
| `"brier"` | `ValueError` | `-brier` | `-brier` |
| `"log_loss"` | `ValueError` | `-log_loss` | `-log_loss` |
| `"rps"` | `ValueError` | `ValueError` | `-rps` |

The scorer works wherever scikit-learn takes `scoring=`, on a lazy model, a
`LazyPipeline`, or a `CalibratedClassifier`, and computes only the score it
returns. It does not work on a scikit-learn `Pipeline` or a search object:

```python
from sklearn import inspection

from lazy import metrics

result = inspection.permutation_importance(
    model, X_test, y_test, scoring=metrics.density_scorer()
)
```

Without a grid, each regression estimator is scored on its native distribution
(pass one grid, `metrics.density_scorer("crps", grid)`, to score on a shared
grid instead).

## Proper scores and sign conventions

Every `score` and {func}`~lazy.metrics.density_scorer` value is negated so
that **higher is better**, matching scikit-learn. CRPS is reported in the
target's units; the full Brier score and RPS are dimensionless (no units).

The default scores are all instances of the energy score,
$\mathbb{E}\,d(U, y) - \tfrac{1}{2}\mathbb{E}\,d(U, V)$, where $U$ and $V$
are independent draws from the predicted distribution:

- **CRPS (regression):** $d(u, v) = |u - v|$.
- **RPS (ordered classification):** rank distance between ordered classes.
- **Full Brier score (nominal classification):** $d(u, v) = 0$ if $u = v$
  else $2$, which equals twice scikit-learn's binary
  {func}`sklearn.metrics.brier_score_loss` (the unhalved sum over all classes).

By contrast, the CDE loss is an $L^2$ distance between densities that needs a
grid (or an atom-free native density, where it diverges if any atom is present),
and log loss (NLL) needs a probability floor and shared support.

To recover the pre-0.10 CDE loss ranking, pass
`scoring=metrics.density_scorer("cde_loss", "native")` for regression (or an
explicit `grid` in place of `"native"`), and
`scoring=metrics.density_scorer("cde_loss")` for classification (nominal or
ordered). For a direct call, invoke
`metrics.density_scorer("cde_loss", "native")(model, X, y)` on a regressor or
`metrics.density_scorer("cde_loss")(clf, X, y)` on a classifier:

```{literalinclude} ../snippets/scoring.py
:language: python
```

On a classifier, `density_scorer` indexes by `classes_`; for ordered
categoricals, see [With scikit-learn](classification.md#with-scikit-learn).
