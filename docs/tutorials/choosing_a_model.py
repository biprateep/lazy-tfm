# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: T4
#     provenance: []
#   gallery:
#     description: Run every backend with the same code and compare them.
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
# # Choosing a model
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/biprateep/lazy-tfm/blob/tutorials/choosing_a_model.ipynb)
# [![View on GitHub](https://img.shields.io/badge/View%20on-GitHub-181717?logo=github)](https://github.com/biprateep/lazy-tfm/blob/tutorials/choosing_a_model.ipynb)
#
# Every model in `lazy` takes the same parameters and gives the same outputs,
# so comparing them takes a loop over names. In this tutorial, we run
# TabPFN-3.5, TabPFN-3.5-fast, TabICLv2, LimiX-2, TabFM and Kumo Tabular (Large
# and Small) on four regression benchmarks from the literature on
# probabilistic deep learning, and compare their cost and the quality of their
# predicted distributions. We then show
# how a model fits into scikit-learn's tools, and how a run is made
# reproducible.

# %% [markdown]
# ## Setup
#
# On Google Colab, the cell below installs the package with the five backends
# compared here (lazy has six backends in all, including
# [Causilo](https://lazy-tfm.readthedocs.io/en/latest/models/causilo.html),
# which installs with the `causilo` extra). LimiX's source and TabFM's
# streaming repository build are not on PyPI, so `lazy setup` (commented out on
# the second line) installs them, while Kumo Tabular's `structured-data-models`
# package installs from PyPI with its extra (see
# [Installation](https://lazy-tfm.readthedocs.io/en/latest/installation.html)).
# Without `lazy setup`, LimiX's source downloads on first use and TabFM runs
# slowly from its PyPI release; the loop below skips any model whose package is
# missing with a printed note.
#
# The licenses of the weights differ between the models. TabICLv2 is
# BSD-licensed and those of Kumo Tabular are under the OpenMDW License, which
# permits commercial use, while the weights of TabPFN-3.5, TabPFN-3.5-fast,
# LimiX-2 and TabFM are for non-commercial use only (see
# [Supported models](https://lazy-tfm.readthedocs.io/en/latest/models/index.html)).

# %%
import sys

if "google.colab" in sys.modules:
    # %pip install -q 'lazy-tfm[tabpfn,tabicl,tabfm,limix,kumo]'
    # !lazy setup
    pass

# %%
import time  # Timing

import matplotlib.pyplot as plt  # Plotting
import numpy as np  # Arrays
import pandas as pd  # Tables
from sklearn import base as sklearn_base  # clone
from sklearn import model_selection  # Splits and searches

import lazy  # The topic of this tutorial
from lazy import datasets
from lazy import metrics
from lazy import plotting

SEED = 299792458  # One seed for splits and models

plotting.use_style()
plt.rcParams["figure.dpi"] = 110  # Readable in a notebook

# %% [markdown]
# ## The data
#
# We use four of the UCI regression datasets that have become the standard
# benchmark for predictive uncertainty, which `datasets.load_dataset` loads by
# name (see
# [Demo datasets](https://lazy-tfm.readthedocs.io/en/latest/guide/datasets.html)).
# In that literature, these datasets are scored with the negative log
# likelihood of the truth (e.g., the deep ensembles of
# [Lakshminarayanan et al. 2017](https://arxiv.org/abs/1612.01474)), which we
# report below together with the CRPS. To keep the runtime modest, we take at
# most 2,000 random rows of each dataset, which affects only `kin8nm` (8,192
# rows). The larger `protein` (45,730 rows) is left out, and can be added to
# `NAMES` at the cost of a longer run. Each dataset is then split once, at
# random, into 90% context and 10% test rows.

# %%
NAMES = ["yacht", "energy", "concrete", "kin8nm"]
MAX_ROWS = 2_000

rng = np.random.default_rng(SEED)
splits = {}
for name in NAMES:
    data = datasets.load_dataset(name)
    rows = rng.permutation(len(data))[:MAX_ROWS]
    splits[name] = model_selection.train_test_split(
        data.X.iloc[rows], data.y[rows], test_size=0.1, random_state=SEED
    )
    X_train, X_test = splits[name][:2]
    print(f"{name:>8}: {len(X_train):>5,} context, {len(X_test):>3,} test rows")

# %% [markdown]
# ## The models
#
# The seven models below differ only in the arguments to `lazy.LazyModel`.
# TabFM is by far the slowest of them, so we give it 4 ensemble members
# instead of the default 8, which the other models keep. This should save
# roughly half of its time, at the cost of a small disadvantage in accuracy.

# %%
MODELS = [
    lazy.LazyModel("tabpfn", random_state=SEED),
    lazy.LazyModel("tabpfn", version="v3.5-fast", random_state=SEED),
    lazy.LazyModel("tabicl", random_state=SEED),
    lazy.LazyModel("limix", random_state=SEED),
    lazy.LazyModel("tabfm", n_estimators=4, random_state=SEED),
    lazy.LazyModel("kumo", random_state=SEED),
    lazy.LazyModel("kumo", version="v1-small", random_state=SEED),
]

# %% [markdown]
# For each dataset and model, we time `fit` and `predict_proba` and score the
# densities on a common grid of 1,000 bins that spans the target with a margin
# on either side. We report the CRPS, which is in the units of the target, and
# the NLL (lower is better for both), together with the fraction of test rows
# whose truth falls inside the central 68% interval. The truth falls inside
# that interval exactly when its PIT (the predicted CDF at the truth) lies
# between 0.16 and 0.84, so we compute the coverage from the PIT values. Each
# model loads its weights (and downloads them on first use) within these
# calls, so the times include that loading.

# %%
records = []
skipped = set()
for name, (X_train, X_test, y_train, y_test) in splits.items():
    pad = 0.2 * np.ptp(y_train)
    grid = lazy.Grid.linear(
        y_train.min() - pad,
        y_train.max() + pad,
        1000,
        normalization="trapezoid",
    )
    for template in MODELS:
        if template.name_ in skipped:
            continue
        model = sklearn_base.clone(template)
        start = time.perf_counter()
        try:
            model.fit(X_train, y_train)
        except ImportError as error:
            print(f"Skipping {model.name_}: {error}")
            skipped.add(model.name_)
            continue
        fitted = time.perf_counter()
        pdfs = model.predict_proba(X_test, grid)
        predicted = time.perf_counter()
        _, pit = metrics.per_object_scores(y_test, grid, pdfs)
        records.append(
            {
                "dataset": name,
                "model": model.name_,
                "fit [s]": fitted - start,
                "predict [s]": predicted - fitted,
                "CRPS": metrics.crps(y_test, grid, pdfs),
                "NLL": metrics.nll(y_test, grid, pdfs),
                "68% coverage": np.mean((pit >= 0.16) & (pit <= 0.84)),
            }
        )

results = pd.DataFrame(records)
results.set_index(["dataset", "model"]).round(3)

# %% [markdown]
# The table above lists the scores of every model on every dataset. The
# figure below shows the CRPS of each model divided by the best CRPS on the
# same dataset, so that the best model sits at 1 and the datasets, whose
# targets have different units, share one axis.

# %% tags=["thumbnail"]
results["CRPS / best"] = results["CRPS"] / results.groupby("dataset")[
    "CRPS"
].transform("min")
table = results.pivot(index="dataset", columns="model", values="CRPS / best")
table = table.loc[NAMES, results["model"].unique()]

fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
width = 0.8 / table.shape[1]
for i, label in enumerate(table.columns):
    x = np.arange(len(table)) + (i - (table.shape[1] - 1) / 2) * width
    ax.bar(x, table[label], width, label=label)
ax.axhline(1, color="k", lw=0.8)
ax.set_xticks(np.arange(len(table)), table.index)
ax.set_ylim(0.9, None)
ax.set_xlabel("Dataset")
ax.set_ylabel("CRPS / best CRPS")
ax.legend(ncols=2, fontsize="small")
plt.show()

# %% [markdown]
# The figure shows that no model is the best on every dataset. Since these
# numbers come from a single random split and a few hundred test rows at most,
# the comparison is indicative only. Kumo Tabular Large has the lowest CRPS on
# `concrete` (1.171 vs. 1.204 for TabPFN-3.5) and on `kin8nm`, and it ties
# with Kumo Tabular Small for the lowest on `yacht`, where LimiX-2 is within
# 0.002 of both. LimiX-2 has the lowest CRPS on `energy`, where the margin is
# also the largest, and the other six models have between 1.6 and 2.2 times
# its CRPS there (0.175 for Kumo Tabular Large, the closest of them, against
# 0.112). On `concrete`, all of the models lie within about 10% of the best
# except TabFM, and on `kin8nm` within about 17%. Kumo Tabular Large also has
# the lowest NLL on every dataset but `energy`. TabFM is the worst on the three
# smaller datasets, and the most so on `yacht`, where its CRPS of 0.517 is
# about three times the best. TabFM picks the number of its bins from the size
# of the context, aiming at about five context rows per bin with at most 10 by
# 10 bins, which gives 7 by 7 on the 277 rows of `yacht` and 10 by 10 on the
# other datasets. Part of its gap might be because it runs with half as many
# members as the others. The 68% coverage lies between 0.620 and 0.903 across
# the table. With 31 to 200 test rows per dataset, these fractions are
# uncertain by several percentage points, and only LimiX-2 on `energy` (0.857
# on 77 rows) differs clearly from 0.68, with Kumo Tabular Small on `yacht`
# (0.903 on 31 rows) less clearly so.
#
# The times are from this run, on an otherwise idle GPU, and they differ by
# more than an order of magnitude between the models. TabICLv2,
# TabPFN-3.5-fast and Kumo Tabular Small are the fastest, and Kumo Tabular
# Large takes about as long as TabPFN-3.5. LimiX-2 takes longer than
# TabPFN-3.5 in `predict_proba` on every dataset and in `fit` on all but
# `yacht`, where TabPFN-3.5 is the first model to run and its time likely
# includes the start-up of the GPU, as Kumo Tabular Large's first fit likely
# includes loading its network. TabFM does all of its work in
# `predict_proba`, where it takes the longest of all (between 10.0 and
# 12.8 s). A choice for real work should rest on several splits of the data at
# hand, and
# [Choosing a model](https://lazy-tfm.readthedocs.io/en/latest/guide/choosing.html)
# gives our recommendations.

# %% [markdown]
# ## Working with scikit-learn
#
# A `LazyModel` is a scikit-learn estimator. `get_params` lists the
# parameters of its backend next to `model` itself, so `clone` (used in the
# loop above) and the search objects work without prefixes.

# %%
params = MODELS[0].get_params()
{key: params[key] for key in ["model", "version", "n_estimators", "bag_size"]}

# %% [markdown]
# `score` returns minus the native CRPS, so that higher is better (at most 0),
# as scikit-learn's searches assume. We therefore run a small `GridSearchCV`
# over the number of ensemble members of TabPFN-3.5, with 3-fold
# cross-validation on the context rows of `yacht`, our smallest dataset.

# %%
X_train, X_test, y_train, y_test = splits["yacht"]
search = model_selection.GridSearchCV(
    lazy.LazyModel("tabpfn", random_state=SEED),
    {"n_estimators": [4, 8]},
    cv=model_selection.KFold(3, shuffle=True, random_state=SEED),
)
search.fit(X_train, y_train)
pd.DataFrame(search.cv_results_)[
    ["param_n_estimators", "mean_test_score", "std_test_score"]
]

# %% [markdown]
# On 277 rows, compare the two settings' mean scores against their spreads
# across the three folds (negative CRPS, closer to 0 is better). The search
# keeps the setting with the higher mean score and refits that model on all of
# the context rows.

# %% [markdown]
# ## Reproducibility
#
# Every model takes `random_state`, the seed of its ensemble, and records
# what answered in `provenance_` after `fit`: the pinned checkpoint and its
# revision, the versions of the packages and the ensemble recipe (see
# [Reproducibility and provenance](https://lazy-tfm.readthedocs.io/en/latest/guide/reproducibility.html)).
# We refit the best model of the search with the same seed and check that its
# score on the test rows of `yacht` does not change.

# %%
best = search.best_estimator_
again = sklearn_base.clone(best).fit(X_train, y_train)
print(best.score(X_test, y_test), again.score(X_test, y_test))
keys = ["backend", "version", "revision", "package", "n_estimators"]
{key: again.provenance_[key] for key in keys + ["random_state"]}

# %% [markdown]
# The two scores are identical, since the refit uses the same seed, context
# and checkpoint. The cell shows only a few of the entries of
# `provenance_`, which also holds the full ensemble recipe and the upstream
# configuration that TabPFN ran with. It is a plain dictionary without local
# paths, so it can be written out beside the numbers it produced.
#
# For the next steps, we suggest the following pages:
#
# - [Choosing a model](https://lazy-tfm.readthedocs.io/en/latest/guide/choosing.html):
#   which model to choose, and what hardware it needs.
# - [Supported models](https://lazy-tfm.readthedocs.io/en/latest/models/index.html):
#   the size and license of each model.
# - [Scaling and performance](https://lazy-tfm.readthedocs.io/en/latest/guide/scaling.html):
#   the measured cost of each model on larger contexts.
