# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: T4
#     provenance: []
#   gallery:
#     description: Gradients for median, spread, quantiles and barriers.
#   jupytext:
#     formats: ipynb,py:percent
#     notebook_metadata_filter: accelerator,colab,gallery
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Gradient attributions of distribution targets
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/biprateep/lazy-tfm/blob/tutorials/gradient_attributions.ipynb)
# [![View on GitHub](https://img.shields.io/badge/View%20on-GitHub-181717?logo=github)](https://github.com/biprateep/lazy-tfm/blob/tutorials/gradient_attributions.ipynb)
#
# In the [Feature importance](feature_importance.ipynb) tutorial, we scored
# each feature against a true target `y`. Many questions instead ask what
# drives the predicted distribution itself: which feature shifts the median,
# which controls the spread, and which moves an upper tail quantile. Because
# those targets depend only on the predicted distribution, `lazy.interp.explain`
# can compute them without held-out targets `y`.
#
# In this tutorial, we build a synthetic heteroscedastic dataset with known
# ground-truth drivers, attribute `"median"`, `"std"`, and `"quantile:0.9"`
# with both `method="gradient"` and `method="integrated_gradients"`, and
# inspect how a non-differentiable pipeline step triggers a gradient barrier
# and a barrier caption. The
# [Interpretability](https://lazy-tfm.readthedocs.io/en/latest/guide/interpretability.html)
# guide gives the mathematical definitions of every method and target.

# %% [markdown]
# ## Setup
#
# On Google Colab, the cell below installs the package with the TabICL
# backend. Elsewhere, install it first with `pip install 'lazy-tfm[tabicl]'`.

# %%
import sys

if "google.colab" in sys.modules:
    # %pip install -q 'lazy-tfm[tabicl]'
    pass

# %%
import matplotlib.pyplot as plt  # Plotting
import numpy as np  # Arrays
import pandas as pd  # Tables
from sklearn import model_selection  # Train/test split
from sklearn import preprocessing  # Differentiable and barrier steps

import lazy  # The topic of this tutorial
from lazy import interp
from lazy import plotting

SEED = 299792458  # One seed for the data, split and model
METRICS = ["median", "std", "quantile:0.9"]  # Distribution prediction targets

plotting.use_style()
plt.rcParams["figure.dpi"] = 110  # Readable in a notebook

# %% [markdown]
# ## Synthetic heteroscedastic data
#
# Using a synthetic dataset lets us compare the attributions against the true
# data-generating process. We draw 400 rows of five independent standard normal
# features and define:
#
# $$
# \sigma = 0.25 + 0.65 \bigl(1 + \tanh(1.5\,x_{\mathrm{spread}})\bigr),
# \qquad
# y = 2\,x_{\mathrm{linear}} + x_{\mathrm{curved}}^2 + \sigma\,\varepsilon,
# $$
#
# where $\varepsilon \sim \mathcal{N}(0, 1)$. The true drivers separate cleanly:
#
# - `"median"` depends only on `location_linear` and `location_curved`.
# - `"std"` depends only on `spread`.
# - `"quantile:0.9"` ($\text{median} + 1.2816\,\sigma$) depends on all three.
# - `noise_a` and `noise_b` have zero true effect on any target.

# %%
rng = np.random.default_rng(SEED)
n_rows = 400
columns = [
    "location_linear",
    "location_curved",
    "spread",
    "noise_a",
    "noise_b",
]
X = pd.DataFrame(rng.normal(size=(n_rows, len(columns))), columns=columns)
sigma = 0.25 + 0.65 * (1.0 + np.tanh(1.5 * X["spread"].to_numpy()))
y = (
    2.0 * X["location_linear"].to_numpy()
    + X["location_curved"].to_numpy() ** 2
    + sigma * rng.normal(size=n_rows)
)

X_train, X_test, y_train, y_test, _, sigma_test = (
    model_selection.train_test_split(
        X, y, sigma, test_size=0.2, random_state=SEED
    )
)
print(f"{len(X_train):,} context rows, {len(X_test):,} test rows")

# %% [markdown]
# We fit TabICL on the context split and check its held-out CRPS and central
# 68% interval coverage before inspecting the attributions.

# %%
model = lazy.LazyModel("tabicl", random_state=SEED, progress=False)
model.fit(X_train, y_train)

dist = model.predict_distribution(X_test)
low, high = dist.interval(0.68).T
pred_std = dist.std()
std_corr = float(np.corrcoef(pred_std, sigma_test)[0, 1])
coverage = np.mean((y_test >= low) & (y_test <= high))
crps = -model.score(X_test, y_test)
print(f"CRPS: {crps:.3f}")
print(f"68% interval coverage: {coverage:.0%}")
print(f"Median 68% interval width: {np.median(high - low):.2f}")
print(f"Correlation of predicted std with true sigma: {std_corr:.2f}")

# %% [markdown]
# ## Gradient vs integrated gradients
#
# Both gradient methods keep the fitted model and differentiate through its
# forward pass with respect to the query features. Because `"median"`, `"std"`,
# and `"quantile:0.9"` depend only on the predicted distribution, we omit `y`
# and pass only the fitted context (`X_context` and `y_context`).
#
# `method="gradient"` computes gradient times input at each test row in one
# forward pass and one backward pass for each metric.
# `method="integrated_gradients"` averages the gradient along the straight path
# from the baseline (by default the context mean) to each row over `n_steps`
# steps (128 by default).

# %%
grad = interp.explain(
    model,
    X_test,
    X_context=X_train,
    y_context=y_train,
    metric=METRICS,
    method="gradient",
)
ig = interp.explain(
    model,
    X_test,
    X_context=X_train,
    y_context=y_train,
    metric=METRICS,
    method="integrated_gradients",
)

# Check completeness: each row's integrated gradients should sum to the
# change from the baseline prediction up to the Riemann-sum error.
ig_imp = ig.importance(signed=False)
print("Max |sum_error| per metric:", ig_imp.attrs["sum_error"])

# %% [markdown]
# Plotting the mean absolute integrated gradients puts the three distribution
# targets side by side. The caption summarizes the quadrature error and any
# smoothing gap automatically.

# %% tags=["thumbnail"]
drawn = ig.plot(METRICS, signed=False)
plt.show()
print(drawn.caption)

# %% [markdown]
# Comparing `method="gradient"` and `method="integrated_gradients"` side by
# side shows how the two methods separate the five features:
# `integrated_gradients` puts `location_linear` and `location_curved` on top
# for `"median"`, `spread` on top for `"std"`, all three active for
# `"quantile:0.9"`, and keeps both noise columns small. Local
# `method="gradient"` agrees on `"median"` and `"quantile:0.9"`, but on
# `"std"` it ranks both `location_curved` and `location_linear` above
# `spread`.

# %%
comparison = pd.concat(
    {
        "gradient": grad.importance(signed=False),
        "integrated_gradients": ig.importance(signed=False),
    },
    axis=1,
)
comparison.round(3)

# %% [markdown]
# Notice that `integrated_gradients` also gives nonzero attribution to
# `location_curved` and `location_linear` on `"std"`, even though their true
# effect on $\sigma$ is zero. An attribution explains the fitted model's
# prediction rather than the data-generating process, and with 320 context
# rows the model's predicted spread is only an estimate of the true $\sigma$
# (as the test correlation printed above shows).

# %% [markdown]
# Where the two methods differ most is on the curved term. For a pure quadratic
# $f(x) = x^2$ from baseline $b = 0$, local gradient times input gives
# $x \cdot f'(x) = 2x^2$, twice the true change from baseline, whereas
# integrated gradients integrates $f'$ along the path and recovers $x^2$.
# Plotting each test row's attribution for `location_curved` on `"median"`
# shows this divergence directly as $|x|$ grows.

# %%
x_curved = X_test["location_curved"].to_numpy()
fig, ax = plt.subplots(figsize=(5.4, 3.8), layout="constrained")
ax.scatter(
    x_curved,
    grad.table("median")["location_curved"],
    s=18,
    alpha=0.8,
    label="gradient",
)
ax.scatter(
    x_curved,
    ig.table("median")["location_curved"],
    s=18,
    alpha=0.8,
    label="integrated_gradients",
)
order = np.argsort(x_curved)
ax.plot(
    x_curved[order],
    x_curved[order] ** 2,
    color="k",
    lw=1.0,
    label=r"$x^2$ (true shift from 0)",
)
ax.set_xlabel("location_curved")
ax.set_ylabel("Attribution to median")
ax.legend()
plt.show()

# %% [markdown]
# ## Gradient barriers and captions
#
# In a `LazyPipeline`, gradients flow back through every step that exposes a
# differentiable forward pass, such as `StandardScaler`. When a step has no
# differentiable forward, such as `KBinsDiscretizer`, it acts as a *barrier*:
# by default (`at=None`), `interp.explain` stops at the barrier's output with
# a warning and attributes the metrics to the columns leaving that step.
#
# First, confirm that a `StandardScaler` pipeline has no barrier and reaches
# the raw input (`stage` is `None`).

# %%
scaled_model = lazy.make_pipeline(
    preprocessing.StandardScaler(),
    lazy.LazyModel("tabicl", random_state=SEED, progress=False),
).fit(X_train, y_train)
scaled_exp = interp.explain(
    scaled_model,
    X_test,
    X_context=X_train,
    y_context=y_train,
    metric=METRICS,
    method="gradient",
)
print("StandardScaler barriers:", scaled_exp.barriers)
print("StandardScaler stage:", scaled_exp.stage)

# %% [markdown]
# Next, replace the scaler with `KBinsDiscretizer`, which maps each column to
# discrete bin indices and blocks gradients. Using
# `set_output(transform="pandas")` keeps the column names readable after the
# step. We call `interp.explain` with `at=None` and inspect `barriers`,
# `stage`, and the figure caption.

# %%
discretizer = preprocessing.KBinsDiscretizer(
    n_bins=6, encode="ordinal", strategy="quantile"
).set_output(transform="pandas")
barrier_model = lazy.make_pipeline(
    discretizer,
    lazy.LazyModel("tabicl", random_state=SEED, progress=False),
).fit(X_train, y_train)
barrier_exp = interp.explain(
    barrier_model,
    X_test,
    X_context=X_train,
    y_context=y_train,
    metric=METRICS,
    method="gradient",
)
print("KBinsDiscretizer barriers:", barrier_exp.barriers)
print("KBinsDiscretizer stage:", barrier_exp.stage)

# %%
barrier_drawn = barrier_exp.plot(METRICS, signed=False)
plt.show()
print(barrier_drawn.caption)

# %% [markdown]
# Notice that `barrier_drawn.caption` names the blocking step directly
# (`"The gradient stops at the step ..."`), reminding readers that the bars
# describe the discretized columns entering the model rather than the raw
# inputs. If you ask explicitly for `at="input"`, `interp.explain` refuses
# instead of stopping early and names the barrier step and reason.

# %%
try:
    interp.explain(
        barrier_model,
        X_test,
        X_context=X_train,
        y_context=y_train,
        metric=METRICS,
        method="gradient",
        at="input",
    )
except ValueError as exc:
    print(exc)

# %% [markdown]
# ## Summary
#
# Prediction targets (`"median"`, `"std"`, `"quantile:0.9"`) let
# `interp.explain` separate location drivers from spread drivers without test
# targets `y`. Use `method="gradient"` for a quick look (it ranks both
# location features above `spread` on `"std"` here), and use
# `method="integrated_gradients"` to rank drivers of the spread, correct for
# curvature along the path from the baseline, and check `sum_error`.
# In pipelines, differentiable steps such as `StandardScaler` let gradients
# reach the raw inputs, whereas non-differentiable steps such as
# `KBinsDiscretizer` record a `Barrier`, stop there by default with a warning
# and caption, and raise an actionable error if `at="input"` is requested.
