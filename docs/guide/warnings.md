# Warnings

lazy's own warnings are subclasses of {class}`lazy.LazyWarning`, which is a
`UserWarning`. Each points at the first line outside lazy's code that led to
it: the caller's line, or a line of scikit-learn when a scikit-learn tool
calls the model. `ImportNameWarning`, issued during the import, is the
exception. Deprecations are `FutureWarning`s, and each names
the version in which the deprecated behavior ends, where one is set.

## lazy's warning classes

Every class below can be imported from `lazy`.

| Class | Base | Issued when |
| ----- | ---- | ----------- |
| {class}`~lazy.LazyWarning` | `UserWarning` | Base class for lazy's own warnings; also issued directly for the conditions listed under [Direct `LazyWarning` conditions](#direct-lazywarning-conditions) below. |
| {class}`ContextSizeWarning <lazy.models.ContextSizeWarning>` | `LazyWarning` | At `fit`, a member's context is larger than the model handles well: 20,000 rows for LimiX-2, 60,000 for Kumo Tabular and 100,000 for EXAONE Tabular and for a TabPOINT classification (see {doc}`scaling`). |
| {class}`PerformanceWarning <lazy.models.PerformanceWarning>` | `LazyWarning` | At `fit`, `device="auto"` finds no GPU for a model that is slow on a CPU, or finds a GPU that the model cannot use with its settings and runs it on the CPU, such as TabPFN's `kv_cache="fp8"` on an Apple GPU (see {doc}`hardware`). LimiX-2 predicts its members without their key/value caches, because the caches do not all fit within 0.6 of the memory the process may still allocate or the checkpoint does not support them. EXAONE Tabular predicts without its caches, because together they need more than 0.8 of the free host memory, or in float32, because the GPU lacks FlashAttention (see {doc}`../models/exaone`). On a CUDA GPU with memory of its own, at `fit` or `predict`, TabICL's key/value caches alone take more than 0.6 of the memory the process may still allocate, or a member's column embeddings do not fit beside them and wait in host memory; TabICL's plan leaves its chunks less room than upstream's smallest chunk needs; a chunk of a TabICL stage ran out of GPU memory, and upstream ran the stage again in smaller chunks (see {doc}`../models/tabicl`). |
| {class}`~lazy.models.tabfm.TabFMPerformanceWarning` | `PerformanceWarning` | At `fit`, the installed `tabfm` lacks the API of TabFM's streaming path, so every chunk of queries processes the context again (see {doc}`../installation`). `kv_cache=False` asks for that path and silences it. |
| {class}`GridCoverageWarning <lazy.models.GridCoverageWarning>` | `LazyWarning` | On the native grid of an unbagged TabICL, Kumo Tabular, Causilo, EXAONE Tabular or TabPOINT model, rows put more than 1% of their probability outside the grid, and their densities are renormalized. A wider `y_grid` avoids it (see {doc}`limits`). |
| {class}`~lazy.models.ensemble.EnsembleSizeWarning` | `LazyWarning` | At `fit`, a pool of two or more members gets fewer than 3,000 context rows (see {doc}`ensembles`). |
| {class}`LicenseWarning <lazy.models.LicenseWarning>` | `LazyWarning` | Before lazy first downloads the weights of a model or of an encoder's network, or the code of a model when its license limits how it may be used. It names the license, which using them accepts, and for weights the model's page, which lists the works to cite as well as lazy. |
| {class}`SourceWarning <lazy.models.SourceWarning>` | `LazyWarning` | The source code of a model that is not on PyPI is not at the commit that lazy was validated on, or an environment variable names another source than the one the process loaded. |
| {class}`LimiXSourceWarning <lazy.models.LimiXSourceWarning>` | `SourceWarning` | The same for LimiX's source, which `LAZY_LIMIX_SRC` names. |
| {class}`~lazy.ImportNameWarning` | `LazyWarning` | At `import lazy`, the unrelated PyPI package `lazy` is installed in the same environment, and the two overwrite each other's files. |

lazy also issues warnings of other classes:

| Class | Issued when |
| ----- | ----------- |
| `FutureWarning` | A deprecated name, argument or input is used: a boolean target under `task="auto"` (read as two classes on a classifier, or as a regression on 0 and 1 until a model supports classification), {class}`lazy.time.Spectrum` (renamed to {class}`lazy.time.PowerSpectrum`, removed in lazy 0.13), or deprecated encoder aliases such as `"time_spectrum"` (removed in lazy 0.13). |
| `RuntimeWarning` | A cached checkpoint, loaded with downloads disabled, cannot be confirmed complete. The embedding cache of an encoder cannot be written, so the embeddings are computed without it. {func}`~lazy.models.tabpfn.bucket_masses` gets no regressor and some float32 bucket borders coincide. |
| {class}`sklearn.exceptions.DataConversionWarning` | The target has shape `(n_samples, 1)` and is flattened, as in scikit-learn. |

The upstream packages issue warnings of their own, which lazy does not
filter.

## Direct `LazyWarning` conditions

The warnings below are issued directly as {class}`~lazy.LazyWarning`.

### Inputs

- Prediction features have column names and the fit's did not, or the reverse, so
  the columns are used by position.
- Prediction features hold unseen nominal categories (read as missing),
  declared-but-absent levels of an ordered pandas `category` column (read as
  one step past the end beyond the known levels, or as missing between known
  levels), or undeclared levels of an ordered `category` column (read as
  missing); when a {class}`~lazy.Tabularizer` encodes and reduces the table
  itself (such as `table="reduce"`), unseen nominal and absent or undeclared
  ordered levels warn that they were ignored by the table encoding, or numeric
  values lie far outside the fitted context range (`min - 5 * span` to
  `max + 5 * span`, with constant columns skipped; see
  [Values outside the fitted context](limits.md#values-outside-the-fitted-context)).
  These input checks emit one combined warning per public call, suppress
  duplicates inside wrappers and internal {mod}`lazy.interp` calls, and never
  warn on missing values (`NaN`).
- Under `task="auto"`, a text target `y` that all parses as finite numbers is
  read as a regression target on those numbers (see
  [When a target is read as classes](classification.md#when-a-target-is-read-as-classes)).
- Under `task="auto"`, an integer target `y` with few distinct values relative
  to its row count stays a regression target (see
  [When a target is read as classes](classification.md#when-a-target-is-read-as-classes)).
- {class}`~lazy.LazyModel` infers string or object categorical columns and casts
  them to pandas `'category'` dtype (see
  [Categorical columns](limits.md#categorical-columns)).
- {class}`~lazy.LazyModel` keeps inferred prose text columns as categorical
  because the `encoders` extra (`lazy-tfm[encoders]`) is not installed (see
  [Pretrained encoders](encoders.md#pretrained-encoders)).
- {class}`~lazy.LazyModel` auto-routes inferred text columns to a text encoder
  (see
  [Inspecting and inferring schemas](encoders.md#inspecting-and-inferring-schemas)).
- TabFM's context targets lie outside the range of its `y_grid` and are clipped
  to its ends.
- A cached benchmark file has the wrong size and is fetched again.

### Context size

- A `bag_size` gives each member fewer than 10 context rows. (See also
  {class}`ContextSizeWarning <lazy.models.ContextSizeWarning>` and
  {class}`~lazy.models.ensemble.EnsembleSizeWarning` in the table above.)

### Encoders

- A {class}`~lazy.Tabularizer` infers item column roles or flags a column
  that looks like it holds file paths when `columns=` is not declared
  explicitly (see
  [Inspecting and inferring schemas](encoders.md#inspecting-and-inferring-schemas)).
- A {class}`~lazy.Tabularizer` skips a non-numeric column of the table that has
  no non-missing value in `fit`, giving it zero encoded columns.
- A `transform` of {class}`lazy.time.Pretrained` or
  {class}`lazy.text.Pretrained` cuts some items to the part its network reads,
  a series' last values or a text's first tokens (see
  [Pretrained encoders](encoders.md#pretrained-encoders)).
- {class}`lazy.text.Pretrained` cannot load its tokenizer to count text tokens
  before truncation (see
  [Pretrained encoders](encoders.md#pretrained-encoders)).
- A `transform` of {class}`lazy.image.Pretrained` at `bands="auto"` has images
  with neither 1 nor 3 bands, and embeds each of their bands alone (see
  [Images that are not RGB](encoders.md#images-that-are-not-rgb)).
- A `transform` of {class}`lazy.encoders.Network` at `missing="interpolate"`
  gives a row of `NaN` to series with a channel of no finite value, as missing
  items (see [Your own network](encoders.md#your-own-network)).
- A time-series encoder fitted on 2-D regular series where every non-missing
  item has more channels than time steps (`n_channels > length`), suggesting
  the series may be transposed (see [Time series](encoders.md#time-series)).
- An irregular long time-series DataFrame passed to `transform` has unknown
  channels alongside at least one known channel with a finite observation, so
  those unknown channels are dropped before computing `t0` and `span` (see
  [Time series](encoders.md#time-series)).
- {class}`lazy.time.CrossChannel` is fitted on a single-channel series, or a
  multi-channel time series has an unobserved channel alongside observed ones
  and its columns are set to `NaN` (see [Time series](encoders.md#time-series)).

### Reducer

- A {class}`~lazy.Tabularizer`'s sources span fewer directions in the context
  than `n_columns`, as it has too few rows or a source's columns are linearly
  dependent, so it keeps fewer columns.
- Under `"pls"`, a source keeps no column, as no direction of it predicts the
  target in cross-validation by more than one standard error or it has fewer
  than 20 rows; if it keeps no column of any source it reduces, those sources
  are reduced by PCA instead.
- A source of `"corr"` is fitted without targets, so it is reduced by PCA
  instead.
- No step of an adaptive reducer has a finite validation loss, so the reducer
  keeps the default reduction, or, for a module, stays as it started.
- An adaptive reducer keeps the last of its `n_steps` steps, so its validation
  loss was still falling and its training may not have converged.
- The default reduction of `reducer="mlp"` cannot be fitted again on the rows
  that are not validation queries, as when they hold a single item of a column,
  so the network is not trained and the default is kept.

### Interpretation

- {func}`~lazy.interp.explain` would fit the model more than 2,048 times.
- A gradient method of {mod}`lazy.interp` stops at a barrier, a step that the
  gradient cannot cross (see
  [How far a gradient reaches](interpretability.md#how-far-a-gradient-reaches)).
- {func}`~lazy.interp.explain`'s gradient methods smooth the ranks of a model
  that ranks its inputs, such as TabPFN v3.5 or Causilo v1.5, and one value
  fills at least a tenth of the context rows of a column of the model's input.
- {func}`~lazy.interp.explain_context`'s gradient goes through such a model's
  exact ranks, and misses what they carry.
- {func}`~lazy.interp.explain`, {func}`~lazy.interp.explain_context`, or
  {func}`~lazy.interp.buildup` returns `NaN` for `"entropy"` on rows with no
  probability mass on `y_grid` (see {doc}`interpretability`).
- In an ensemble whose members have trained adaptive reducers leaving different
  context rows, {mod}`lazy.interp` refits on the rows that every member leaves.

### Metrics

- `evaluate` sets undefined native `nll` (on rows with a point mass at the true
  value) or `cde_loss` (on rows with a point mass anywhere) to `NaN` (see
  {doc}`distributions`).
- A classifier's `evaluate`, `score`, or class score function receives unseen
  test labels under `unseen="floor"` (see {doc}`classification`).

### Plots

- {func}`~lazy.plotting.style.verify_style` finds that the serif font fell back
  to DejaVu.
- {meth}`~lazy.plotting.display.DiagnosticDisplay.plot` omits unusable panels
  from a default report (see {doc}`distributions`).

### Plugins

- A third-party backend plugin entry point fails to import or register and is
  left out (see
  [A backend in its own package](../adding_a_backend.md#a-backend-in-its-own-package)).

## Filtering warnings

{func}`warnings.filterwarnings` selects warnings by class, and a filter on a
class also selects its subclasses:

```python
import warnings

import lazy

# One class.
warnings.filterwarnings("ignore", category=lazy.LicenseWarning)

# PerformanceWarning, and TabFMPerformanceWarning with it.
warnings.filterwarnings("ignore", category=lazy.PerformanceWarning)

# Every warning class of lazy's own, but not FutureWarning or RuntimeWarning.
warnings.filterwarnings("ignore", category=lazy.LazyWarning)

# Raise an error instead, for example in a test suite.
warnings.filterwarnings("error", category=lazy.ContextSizeWarning)
```

To filter warnings in one block of code only, put the filter inside
{class}`warnings.catch_warnings`. `ImportNameWarning` is issued during
`import lazy`, so its filter must come before the import, and select the
warning by its message:

```python
warnings.filterwarnings("ignore", message="The PyPI package 'lazy'")
import lazy
```
