# Classification

A model that predicts a distribution over numbers can also predict one over
classes: the class probabilities. lazy reads a target as classes when its
values say so, and every model then answers with the probability of each class
instead of a density. All seven backends (and all six TabPFN versions)
classify.

## Which models classify

Each backend that classifies runs its upstream classifier at upstream's own
recipe (or, for LimiX-2, lazy's 8-member LimiX preprocessing recipe after
upstream's context `MinMaxScaler`), so that its probabilities match upstream's
with the same members, seed and rows.

| Model | Versions | Classes | Members combined | Classes per member |
| ----- | -------- | ------- | ---------------- | ------------------ |
| TabICL | v2 | 10, and more by upstream's hierarchy | Logits averaged, then a softmax at temperature 0.9 | Shifted cyclically |
| TabPFN | v2, v2.5, v2.6 | 10 | Probabilities averaged, each a softmax at temperature 0.9 | Permuted at random |
| TabPFN | v3, v3.5, v3.5-fast | 160 | Probabilities averaged, each a softmax at temperature 0.9 (v3) or 1 (v3.5) | Permuted at random |
| TabFM | v1.0, v1.1 | 10 | Logits averaged, then a softmax at temperature 0.9 | Shifted cyclically |
| Causilo | v1.0, v1.5 | 10, and more by upstream ECOC | Logits averaged, then softmax (v1.0/v1.5 native), or ECOC probabilities | Permuted or shifted per member |
| Kumo Tabular | v1-small, v1-medium, v1-large | 10, and more by upstream ECOC | Logits (native) or log-probabilities (ECOC) averaged, then softmax | Shifted cyclically |
| EXAONE Tabular | v1.5, v1.5-fast | 10, and more by upstream ECOC | Logits (native) or log-probabilities (ECOC) averaged, then softmax | Shifted cyclically |
| TabPOINT | v1 | 10, and more by upstream ECOC | Log-probabilities averaged, then softmax | Permuted at random |
| LimiX-2 | v2 | 10 | Softmaxes at temperature 0.9 averaged | Balanced permutations |

TabPFN v2 to v3, TabICL, Causilo, Kumo Tabular and EXAONE Tabular classify with
separate weights of their own (listed as `<version>:classifier` in
`lazy models`, and fetched beside the regressor by `lazy download`; see
{doc}`../installation`). TabPFN v3.5 and v3.5-fast, TabFM, LimiX-2 and TabPOINT
classify with the same checkpoint file they use for regression, so no second
file downloads. LimiX-2 applies upstream's context-fitted `MinMaxScaler`,
balanced class permutations, and softmax averaging at temperature 0.9 over
lazy's 8-member LimiX preprocessing recipe rather than upstream's 32-member
classification configurations (see {doc}`../models/limix`).

Past ten classes, TabICL predicts with upstream's hierarchy of classifiers
(without the key/value cache; `provenance_["tabicl"]["hierarchical"]` records
it), while Causilo, Kumo Tabular, EXAONE Tabular and TabPOINT switch to
upstream error-correcting output codes (`ECOC`, recorded in
`provenance_["causilo"]["ecoc"]`, `provenance_["kumo"]["ecoc"]`,
`provenance_["exaone"]["ecoc"]` and `provenance_["tabpoint"]["ecoc"]`).
`softmax_temperature` sets the softmax temperature on TabICL, TabPFN, TabFM and
LimiX-2; Causilo, Kumo, EXAONE Tabular and TabPOINT have no logit temperature
and refuse values other than `"auto"`. Upstream's `balance_probabilities` on
TabPFN stays off.

`class_shuffle=False` turns off each member's class permutation or shift across
all eight classifying backends. An ensemble of groups, bagged or of several
transforms, averages the groups' probabilities, weighted by their members, as
it averages densities.

## When a target is read as classes

The `task` parameter, which every model takes, decides. `"regression"` and
`"classification"` are taken as given. The default, `"auto"`, reads classes
only from a target whose type says so:

| Target | Read as |
| ------ | ------- |
| Strings or bytes, a pandas categorical (of numbers too), or an `object` array of anything but numbers | Classes, sorted (a categorical keeps its own order) |
| Strings or bytes that all parse as finite numbers, such as `"1.5"` | Those numbers, with a warning that suggests `task="classification"` |
| An ordered pandas categorical | Ordered classes (ordinal), in the categories' order |
| Booleans | Two classes, with a `FutureWarning` that lazy 0.7 read them as the regression on 0 and 1; a backend of your own that does not classify keeps that regression, with a `FutureWarning` that it will change |
| Integers | Numbers. With at most 20 distinct values in at least 20 times as many rows, a warning suggests `task="classification"` |
| Floats | Numbers |

Integers stay numbers because a count, an age in years or a redshift bin is
as often a quantity as a label; the warning names the classifier for the
cases that are labels. A label missing from the target (`None`, `NaN`)
raises.

## What a classifier returns

After `fit`, `classes_` holds the labels in the order of every array of
probabilities, and `task_` the task that was read.

| Method | Returns |
| ------ | ------- |
| `predict` | Each row's most probable label. |
| `predict_proba` | Each class's probability, shape `(n_samples, n_classes)`, in the order of `classes_`. |
| `predict_log_proba` | Their logarithms. |
| `predict_distribution` | A {class}`~lazy.distributions.CategoricalDistribution`: the probabilities with their labels, the mode, the entropy, sampling and credible sets; an ordinal one adds the CDF, quantiles and the PIT. |
| `predict_set` | Each row's credible set, the most probable classes until their probability reaches `coverage`, as a boolean mask of shape `(n_samples, n_classes)`. |
| `score` | Minus the task's proper score (higher is better): full Brier score ({func}`~lazy.metrics.brier_score`) for nominal classes, RPS ({func}`~lazy.metrics.ranked_probability_score`) for ordered classes. |
| `evaluate` | A one-row table of the class scores below plus `entropy` and per-level credible-set columns (`set_size_<level>`, `set_coverage_<level>`), with optional `rows=True` returning `Evaluation(summary, rows)`. |

The methods that need numbers (`predict_pdf`, `predict_cdf`,
`predict_quantiles`, `predict_interval`, `predict_pit`) raise `TypeError` on
a nominal classifier. On an **ordered** classifier (fitted on an ordered pandas
categorical, `ordered_ is True`), `predict(method="median")`,
`predict_quantiles`, `predict_interval`, `predict_cdf`, and seeded
`predict_pit(..., random_state=...)` are defined directly from the ordered
cumulative probabilities.

A context of one class needs no model: every row is that class with
probability 1, and no weights load. A model takes a limited number of
classes, which each backend lists, by version, in its `max_classes`; by
default (`class_extension="auto"`), a backend in `many_classes` extends past
that limit with its upstream method and any other fails before preprocessing
or weights load, naming backends that take as many. Pass
`class_extension="ecoc"` to override with lazy's shared base-`M`
error-correcting output codes for any classifying backend
(`provenance_["lazy_ecoc"]` records `max_classes` and `n_tasks`).
`LazyModel`, `LazyClassifier`, `LazyEnsembleModel`, `LazyPipeline`, and
`CalibratedClassifier` validate task compatibility and class limits before
running preprocessing steps or loading checkpoints.

## Scores

The class CDE loss is the CDE loss (see {doc}`distributions`) under the
counting measure: $\sum_k p_k^2 - 2 p_y$, which is the Brier score less 1. It
is the score that ranks models in the same way the density CDE loss does.
{mod}`lazy.metrics` has its companions, each lower
being better except the accuracies:

| Score | Function | Notes |
| ----- | -------- | ----- |
| Class CDE loss | {func}`~lazy.metrics.class_cde_loss` | Brier minus 1. |
| Brier score | {func}`~lazy.metrics.brier_score` | $\sum_k (p_k - [k = y])^2$, scikit-learn's with `scale_by_half=False`. |
| Log loss | {func}`~lazy.metrics.log_loss` | The NLL's counterpart, the probability floored at `1e-12`. |
| Ranked probability score | {func}`~lazy.metrics.ranked_probability_score` | The CRPS's counterpart, for ordered classes only. |
| Accuracy | {func}`~lazy.metrics.accuracy` | Of the most probable class. |
| Balanced accuracy | {func}`~lazy.metrics.balanced_accuracy` | The mean of each true class's recall. |
| Expected calibration error | {func}`~lazy.metrics.expected_calibration_error` | Of the top class, in 15 bins of equal counts. |
| Shannon entropy | {meth}`~lazy.distributions.CategoricalDistribution.entropy` | $-\sum_k p_k \log p_k$, in nats (mean in `evaluate`). |
| Credible-set size | {func}`~lazy.metrics.evaluate` | `set_size_<level>`: mean number of classes in the smallest set holding `level` probability. |
| Credible-set coverage | {func}`~lazy.metrics.evaluate` | `set_coverage_<level>`: share of rows covered; a lower bound for a calibrated forecast because discrete sets include whole classes. |

{func}`~lazy.metrics.reliability` returns the per-bin table behind
{func}`~lazy.metrics.expected_calibration_error`: one row per
tie-preserving equal-count bin of the top class, with columns `n`,
`confidence`, and `accuracy` (`n_bins` defaults to 15). Its count-weighted
mean of `|accuracy - confidence|` equals the expected calibration error.

{func}`~lazy.plotting.plot_reliability` plots that table as count-sized points
joined by a thin line with the bin-count range stated once in the axes,
and {func}`~lazy.plotting.plot_class_probabilities` plots individual objects'
probabilities in the exact order of `classes` (overlaying the cumulative
distribution when `ordered=True`). {class}`~lazy.plotting.DiagnosticDisplay`
combines those plots with `ConfusionMatrixDisplay` (and `pit`/`coverage` for
ordered classes, plus `slices` when `groups` is supplied) from a single
`predict_distribution` call:

```python
from lazy.plotting import DiagnosticDisplay

display = DiagnosticDisplay.from_predictions(y_test, dist, groups=grp)
display.plot()
```

{func}`~lazy.metrics.evaluate` scores a retained
{class}`~lazy.distributions.CategoricalDistribution` without refitting and adds
mean Shannon `entropy` plus per-level credible-set columns
(`set_size_<level>`, `set_coverage_<level>`, defaulting to `levels=(0.68, 0.95)`).
Because discrete credible sets include whole classes, `set_coverage_<level>` is
a lower bound for a calibrated forecast (direction `"at_least"` in
{func}`~lazy.metrics.metric_info`).

Pass `rows=True` to receive an {class}`~lazy.metrics.Evaluation` named tuple
`(summary, rows)` containing one row per object (including the randomized `pit`
for ordered classes, seeded by `random_state`).
{func}`~lazy.metrics.metric_info` returns a metadata table listing each
column's label, units, task, and direction. A classifier's `evaluate` method
delegates to {func}`~lazy.metrics.evaluate` in a single forward pass, and
appends `n_unseen` as the last summary column under `unseen="floor"`.

{func}`~lazy.metrics.summarize_classes` remains available for raw probability
arrays, and {func}`~lazy.metrics.density_scorer` scores a classifier with any
name in {data}`~lazy.metrics.SCORER_NAMES`: `"auto"` (the default: the full
Brier score for nominal classes and RPS for ordered classes), `"brier"`,
`"cde_loss"`, `"log_loss"`, `"nll"` (mapped to `"log_loss"`), and `"rps"` or
`"crps"` (mapped to `"rps"`, ordered classes only). For
{func}`~lazy.metrics.evaluate`, {func}`~lazy.metrics.summarize_classes`, and
the class score functions, a test label that the context never held raises,
unless `unseen="floor"` scores it as a class of probability 0, with a warning;
{func}`~lazy.metrics.density_scorer` always raises on unseen test labels.

## With scikit-learn

{class}`~lazy.models.lazy_model.LazyClassifier` is
{class}`~lazy.models.lazy_model.LazyModel` with `task="classification"`,
tagged as a classifier before it is fitted. scikit-learn's tools then treat
it as one: {func}`~sklearn.model_selection.cross_val_score` splits it in
stratified folds, and the meta-estimators that need a classifier take it.
Its `score` is minus the full Brier score for nominal classes or minus the RPS
for ordered classes, not the accuracy of scikit-learn's classifiers; pass
`scoring="accuracy"` for that.

```python
from sklearn import model_selection

import lazy
from lazy import metrics

model = lazy.LazyClassifier("tabpfn", n_estimators=4)
scores = model_selection.cross_val_score(
    model, X, y, scoring=metrics.density_scorer("nll")
)
```

`classes_` and the columns of `predict_proba` keep a pandas categorical's
category order, including ordinal targets such as `["c", "b", "a"]` or
`[3, 1, 2]`. scikit-learn's `"neg_log_loss"` scorer and
{func}`sklearn.metrics.log_loss` assume columns follow sorted label order
(even passing `labels=model.classes_` warns in scikit-learn and still
scores columns in sorted order), so they score non-sorted categories against
the wrong columns.

Use `metrics.density_scorer()` (or `"brier"`,
`"log_loss"`, `"nll"`, `"cde_loss"`, and `"rps"` or `"crps"` for ordered
classes) in cross-validation and grid search, call
`metrics.log_loss(y, proba, classes=model.classes_)`, or reorder columns with
`order = np.argsort(model.classes_)` (`proba[:, order]`,
`labels=model.classes_[order]`) when passing probabilities to external
metrics.

## Ensembles of classifiers

A model's ensemble averages its members' probabilities, weighted as it
weights their densities. A bagged member (`bag_size`) draws its rows
stratified by class: every bag holds as many classes as it has room for, the
largest first, and otherwise the classes' shares of the context. Like a model's columns, its classes can be presented in a
different order to each member: `class_shuffle=True`, the default, lets
each backend permute the classes per member as its own classifier does, and
`provenance_` records the setting.

A pool of models, {class}`~lazy.models.ensemble.LazyEnsembleModel`, also
classifies (`task="auto"`, `"classification"`, or wrapping class-capable
members). `"geometric"` (the default) pools member probabilities directly in
log space and `"linear"` averages them on the class simplex without any
grid; `"quantile"` is refused (for ordered classes, averaging class CDFs
equals `"linear"`).

`LazyPipeline` preserves classification end-to-end,
forwarding `random_state` in `predict_pit`, resolving the final model's task
before {class}`~lazy.Tabularizer` feature selection (preserving class labels,
ordered categories, and integer targets under `task="classification"`, while
converting numeric-text targets to numbers under regression or `task="auto"`),
training adaptive reducers
({class}`~lazy.encoders.AdaptiveReducer`) through classifiers with stratified
splits and `"log_loss"`, `"brier"`, or ordinal `"rps"` objectives, and
supporting {class}`~lazy.encoders.Network` trainers such as
{class}`~lazy.encoders.Supervised` directly on class targets.

## Prior adjustment, recalibration and conformal sets

By default, every classifier predicts under the class frequencies of its
training context (`class_prior="context"`). Every backend, `LazyModel`,
`LazyClassifier`, and `LazyEnsembleModel` accepts `class_prior`: `"uniform"`, a
mapping `{label: weight}`, or a sequence of weights matching `classes_` applies
Bayes' rule $p'(k \mid x) \propto p(k \mid x)\, w_k / p_{\text{context}}(k)$
at prediction time with no refitting.

{mod}`lazy.calibration` provides post-fit logit recalibration, unsupervised
label-shift adaptation ([#300](https://github.com/biprateep/lazy-tfm/issues/300)),
and split-conformal prediction sets:

* {class}`~lazy.calibration.CalibratedClassifier` (or
  {meth}`~lazy.calibration.CalibratedClassifier.from_fitted`) wraps a
  classifier (keep `class_prior="context"` on the wrapped estimator so
  recalibration precedes prior reweighting).
* `calibrate(X_scale, y_scale, X_conformal=X_conf, y_conformal=y_conf)` fits
  temperature scaling (`"temperature"`), bias-corrected temperature scaling
  (`"bcts"`), or diagonal vector scaling (`"vector"`) by convex cross-entropy
  on `(X_scale, y_scale)`, and evaluates split-conformal nonconformity scores
  (`"aps"` or `"lac"`) on the separate labeled holdout
  `(X_conformal, y_conformal)`. The conformal rows must be disjoint from
  `(X_scale, y_scale)` and exchangeable with the test rows so the fitted
  recalibrator does not overfit the conformal quantiles; keeping those splits
  disjoint is the caller's responsibility because overlap cannot be detected.
  Two-argument `calibrate(X_cal, y_cal)` is allowed only when scaling is off
  (`method=None`, scoring fixed unlearned probabilities) or conformal sets are
  off (`conformal=None`, scaling only).
* `adapt(X_target)` runs Saerens-Latinne-Decaestecker MLLS EM on calibrated
  source posteriors to store fixed per-class Bayes weights, keeping later
  row predictions independent of query chunking, and reweights any stored
  conformal scores.
* `predict_set(X_test, coverage=0.95)` computes finite-sample split-conformal
  sets (`conformal_threshold`, `conformal_set`) when calibrated, or falls back
  to model credible sets otherwise. Before `adapt()`, unweighted conformal
  sets rely on exchangeability between `(X_conformal, y_conformal)` and
  `X_test`. After `adapt()`, weighted split-conformal sets instead assume pure
  label shift $P_{\text{target}}(X \mid Y) = P_{\text{source}}(X \mid Y)$ and
  rely on the EM-estimated prior weights rather than exact unweighted
  exchangeability.

## Interpretability for classifiers

{func}`lazy.interp.explain`, {func}`~lazy.interp.buildup`, and
{func}`~lazy.interp.explain_context` support classifiers across removal,
permutation, and gradient methods (`"shapley"`, `"loco"`, `"permutation"`,
`"gradient"`, `"integrated_gradients"`, and context `"loo"` and `"gradient"`),
using {data}`~lazy.interp.CLASS_METRICS` (`"cde_loss"`, `"brier"`,
`"log_loss"`, `"rps"`, plus {data}`~lazy.interp.CLASS_PREDICTIONS`:
`"p_true"`, `"entropy"`), with `"p:<label>"` accepted alongside
{data}`~lazy.interp.CLASS_PREDICTIONS`.

Gradient attributions work across every classifying backend that has a
differentiable pass (each but EXAONE Tabular and TabPOINT), Kumo upstream ECOC,
lazy's opt-in `class_extension="ecoc"` past `max_classes`, `LazyClassifier`
(including `class_prior`), `LazyEnsembleModel` (`"linear"` and `"geometric"`
pooling), and `LazyPipeline`.

Two upstream multi-class extensions raise `NotImplementedError`
(tracked in [#788](https://github.com/biprateep/lazy-tfm/issues/788)): TabICL
hierarchical classification (past 10 classes) and Causilo upstream ECOC (past
10 classes); their errors suggest refitting with `class_extension="ecoc"`
for a differentiable multi-class pass or using `"permutation"`, `"loco"`, and
`"shapley"`. Plots of continuous densities on a grid
({func}`~lazy.plotting.plot_buildup`,
{func}`~lazy.plotting.plot_context_density`) still raise `TypeError`.
