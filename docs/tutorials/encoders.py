# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: T4
#     provenance: []
#   gallery:
#     description: Encode images and text beside tabular features and compare.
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
# # Encoders: images and text beside tabular features
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/biprateep/lazy-tfm/blob/tutorials/encoders.ipynb)
# [![View on GitHub](https://img.shields.io/badge/View%20on-GitHub-181717?logo=github)](https://github.com/biprateep/lazy-tfm/blob/tutorials/encoders.ipynb)
#
# > **TL;DR:** `lazy.Tabularizer` turns image and text columns into numeric
# > features that sit beside your tabular columns inside a single pipeline. We
# > compare a tabular-only baseline, `Tabularizer` with its defaults, and a
# > classical image encoder on the exact same movie-rating split, then run
# > `interp.explain` to inspect what each column contributes.

# %% [markdown]
# ## Setup
#
# On Google Colab, the cell below installs `lazy-tfm` with the TabPFN,
# pretrained encoder, and MulTaBench extras. Elsewhere, install them first
# with `pip install 'lazy-tfm[tabpfn,encoders,multabench]'`. On Colab, choose
# *Runtime → Change runtime type → T4 GPU*.

# %%
import sys

if "google.colab" in sys.modules:
    # %pip install -q 'lazy-tfm[tabpfn,encoders,multabench]'
    pass

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import model_selection

import lazy
from lazy import datasets
from lazy import encoders
from lazy import interp
from lazy import plotting

SEED = 42  # One seed for subsampling, splitting, reducers, and models
N_TOTAL = 1_400
N_TEST = 400
ITEM_COLS = ["poster", "tagline", "themes"]

plotting.use_style()
plt.rcParams["figure.dpi"] = 110  # Readable in a notebook

# %% [markdown]
# ## The data
#
# We use `multabench_letterboxd_movies` from MulTaBench (pinned repository
# `multabench/core-img-reg-letterboxd-movies` at commit
# `19ddc49ea2df0176bee4fb05de4ef7a822925a3f`; original source:
# [Kaggle Letterboxd](https://www.kaggle.com/datasets/gsimonx37/letterboxd);
# licence: as its Kaggle source states). Each row describes one movie with a
# `poster` image, text fields (`tagline` and `themes`), numeric and genre
# indicator columns, and a continuous `rating` target.
#
# To keep this walkthrough fast on a single T4 GPU while ensuring every row
# has both a poster and a tagline, we keep rows where `tagline` is present,
# subsample 1,400 movies, and hold out 400 for testing. The `themes` column
# still has missing entries (`NaN`), which lets us see how frozen encoders pass
# missing items through as `NaN` rows without failing.

# %%
dataset = datasets.load_dataset("multabench_letterboxd_movies")
X_all, y_all = dataset.X, np.asarray(dataset.y, dtype=np.float64)

has_tagline = X_all["tagline"].notna().to_numpy()
rng = np.random.default_rng(SEED)
chosen = rng.choice(np.flatnonzero(has_tagline), size=N_TOTAL, replace=False)

X_sub = X_all.iloc[chosen].reset_index(drop=True)
y_sub = y_all[chosen]
X_train, X_test, y_train, y_test = model_selection.train_test_split(
    X_sub, y_sub, test_size=N_TEST, random_state=SEED
)
X_train = X_train.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)

print(f"{len(X_train):,} context rows, {len(X_test):,} test rows")
print("Missing fractions in context:")
print(X_train[ITEM_COLS].isna().mean().round(3).to_string())

# %% [markdown]
# We use the exact same `(X_train, X_test, y_train, y_test)` split for every
# model below so differences in the scores come from the features rather than
# the sample.

# %% [markdown]
# ## 1. Tabular columns alone
#
# First we drop the image and text columns (`poster`, `tagline`, and `themes`)
# and fit the default model (`lazy.LazyModel`, TabPFN-3.5) on the numeric and
# categorical columns only. This gives us our baseline.

# %%
X_train_tab = X_train.drop(columns=ITEM_COLS)
X_test_tab = X_test.drop(columns=ITEM_COLS)

tab_model = lazy.LazyModel(random_state=SEED)
tab_model.fit(X_train_tab, y_train)
tab_eval = tab_model.evaluate(X_test_tab, y_test, method="mode")
tab_score = tab_model.score(X_test_tab, y_test)
print(f"Tabular-only score (-CRPS): {tab_score:.4f}")

# %% [markdown]
# ## 2. `Tabularizer` with today's defaults
#
# Before running any weights, `encoders.infer_schema` previews the role and
# encoder `Tabularizer` picks automatically under `remainder="infer"`. Prose
# strings (`tagline`, `themes`) are detected as `"text"` and routed to the
# default text encoder, while file-path strings (`poster`) are deliberately
# left as `"categorical"` with a warning so `lazy` never opens local files or
# URLs unless you ask for it.

# %%
print("Default encoders by modality:", encoders.DEFAULT_ENCODERS)
print("Default pretrained models:", encoders.DEFAULT_MODELS)
print()
preview_auto = encoders.infer_schema(X_train)
for col in preview_auto.columns:
    if col.name in ITEM_COLS:
        print(f"  {col.name:10s} -> role={col.role!r}, encoder={col.encoder!r}")
print("Warnings:")
for note in preview_auto.warnings:
    print(" ", note)

# %% [markdown]
# Passing `columns={"poster": "image"}` tells `Tabularizer` to open and encode
# the posters while keeping automatic inference for the text and tabular
# columns. With today's defaults:
#
# - `"image"` resolves to `lazy.image.Pretrained()` (`clip-vit-base-patch16`,
#   `framing="pad"`, `stretch="item"`, MIT-licensed) plus an automatic
#   `lazy.image.Statistics` block (`statistics=True`), which preserves 24
#   per-channel colour, brightness, and gradient summaries removed by per-item
#   stretching.
# - `"text"` resolves to `lazy.text.Pretrained()` (`e5-small-v2`, compact
#   384-dimensional MIT-licensed embeddings).
# - `n_columns=120`, `reducer="pca"`, `table="corr"`, and `weights="equal"`
#   keep the combined table compact for the tabular model.

# %%
preview_default = encoders.infer_schema(X_train, columns={"poster": "image"})
for col in preview_default.columns:
    if col.name in ITEM_COLS:
        print(
            f"  {col.name:10s} -> role={col.role!r}, "
            f"encoder={col.encoder!r}, declared={col.declared}"
        )

pipe_default = lazy.make_pipeline(
    lazy.Tabularizer({"poster": "image"}, random_state=SEED),
    lazy.LazyModel(random_state=SEED),
)
pipe_default.fit(X_train, y_train)
default_eval = pipe_default.evaluate(X_test, y_test, method="mode")
default_score = pipe_default.score(X_test, y_test)
print(f"Default Tabularizer score (-CRPS): {default_score:.4f}")

# %% [markdown]
# ## 3. Classical vs. pretrained encoder for one column
#
# Sometimes you want to test whether a pretrained network actually pays for its
# extra compute on a given column. Here we swap only `poster` from the default
# pretrained CLIP encoder to the classical `"image_statistics"` encoder (24
# per-channel colour, brightness, and gradient features, zero weights, CPU
# fast), leaving the inferred text encoders and tabular columns unchanged.

# %%
pipe_classical = lazy.make_pipeline(
    lazy.Tabularizer({"poster": "image_statistics"}, random_state=SEED),
    lazy.LazyModel(random_state=SEED),
)
pipe_classical.fit(X_train, y_train)
classical_eval = pipe_classical.evaluate(X_test, y_test, method="mode")
classical_score = pipe_classical.score(X_test, y_test)
print(f"Classical image + default text score (-CRPS): {classical_score:.4f}")

# %% [markdown]
# ## 4. Comparing scores
#
# We collect `score` (minus native CRPS, higher is better) and the `evaluate`
# metrics (lower is better for CRPS, NLL, MAE, and RMSE) across all three arms
# on the shared 400-movie test set. The final column shows each multimodal
# arm's relative change in CRPS compared with the tabular-only baseline (values
# below 0% indicate lower CRPS).

# %%
rows = [
    ("Tabular only", tab_score, tab_eval),
    ("Default Tabularizer (CLIP + E5)", default_score, default_eval),
    ("Classical image + default text", classical_score, classical_eval),
]
base_crps = float(tab_eval["crps"].iloc[0])
summary = pd.DataFrame(
    [
        {
            "arm": name,
            "score (-CRPS)": float(sc),
            "CRPS": float(ev["crps"].iloc[0]),
            "NLL": float(ev["nll"].iloc[0]),
            "MAE": float(ev["mae"].iloc[0]),
            "RMSE": float(ev["rmse"].iloc[0]),
            "CRPS vs tabular [%]": (
                100.0 * (float(ev["crps"].iloc[0]) / base_crps - 1.0)
            ),
        }
        for name, sc, ev in rows
    ]
).set_index("arm")
print(summary.round(4).to_string())

# %% [markdown]
# The bar chart below compares test CRPS across the three arms directly from
# the table above (shorter bars indicate better calibrated and sharper
# predictive distributions).

# %% tags=["thumbnail"]
fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
y_pos = np.arange(len(summary))
crps_vals = summary["CRPS"].to_numpy()
bars = ax.barh(y_pos, crps_vals, height=0.58)
ax.set_yticks(y_pos, summary.index)
ax.invert_yaxis()
ax.set_xlabel("test CRPS [rating units, lower is better]")
ax.set_title("Letterboxd rating: comparing encoder arms on the same split")
pad = 0.015 * float(np.max(crps_vals))
ax.set_xlim(0.0, float(np.max(crps_vals)) * 1.18)
for bar, val in zip(bars, crps_vals, strict=True):
    ax.text(
        val + pad, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center"
    )
plt.show()

# %% [markdown]
# ## 5. What the item columns add
#
# Aggregate scores tell us whether adding images and text moves test CRPS, but
# not which input column drives the predictions. We run leave-one-covariate-out
# (`method="loco"`) attributions at the source-column level on 40 test rows
# using `pipe_default`. By default (`exact=False`), `interp.explain` reuses the
# frozen encoder outputs rather than re-embedding images and text for each
# removed column.

# %%
exp = interp.explain(
    pipe_default,
    X_test.iloc[:40],
    y_test[:40],
    X_train,
    y_train,
    method="loco",
    metric="crps",
    random_state=SEED,
)
importance = exp.importance()
top_importance = importance.sort_values("crps", ascending=False).head(10)
print(top_importance.round(4).to_string())

# %% [markdown]
# Reading the column plot: positive bars on minus CRPS mean removing that
# source column hurts test CRPS (the column helps the model), while values
# near zero mean removing it leaves predictions nearly unchanged.

# %%
drawn = exp.plot(max_features=10)
plt.show()

# %% [markdown]
# ## Next steps
#
# - [Encoders guide](https://lazy-tfm.readthedocs.io/en/latest/guide/encoders.html):
#   full encoder table, normalization rules, and per-source budgets.
# - [Feature importance](https://lazy-tfm.readthedocs.io/en/latest/tutorials/feature_importance.html):
#   interpreting LOCO and Shapley attributions across pipelines.
# - [Choosing a model](https://lazy-tfm.readthedocs.io/en/latest/tutorials/choosing_a_model.html):
#   swapping the tabular backend behind the same `Tabularizer`.
