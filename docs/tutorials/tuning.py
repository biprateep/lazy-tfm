# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: T4
#     provenance: []
#   gallery:
#     description: What each ensemble setting does, measured on one dataset.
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
# # Tuning the ensemble
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/biprateep/lazy-tfm/blob/tutorials/tuning.ipynb)
# [![View on GitHub](https://img.shields.io/badge/View%20on-GitHub-181717?logo=github)](https://github.com/biprateep/lazy-tfm/blob/tutorials/tuning.ipynb)
#
# Every model in `lazy` runs as an ensemble, and a few shared parameters set
# how many members it has, what each member sees and how sharp the combined
# distribution is. Since the defaults are already good, we do not argue here
# that they need tuning. Instead, we change one setting at a time on a single
# dataset and measure its effect on the accuracy, calibration and cost of the
# predicted distributions.

# %% [markdown]
# ## Setup
#
# On Google Colab, the cell below installs the package with the TabPFN and
# TabFM backends. Elsewhere, install it first with
# `pip install 'lazy-tfm[tabpfn,tabfm]'`. TabFM is used only in the last
# section, which is skipped when it is not installed.

# %%
import sys

if "google.colab" in sys.modules:
    # %pip install -q 'lazy-tfm[tabpfn,tabfm]'
    pass

# %%
import importlib.util  # To check for the optional TabFM backend
import time  # Wall-clock timing
import warnings  # Suppressing repeated warnings

import matplotlib.pyplot as plt  # Plotting
import numpy as np  # Arrays
import pandas as pd  # Tables

import lazy
from lazy import datasets
from lazy import metrics
from lazy import plotting

SEED = 0  # One seed for the split and for every ensemble

plotting.use_style()
plt.rcParams["figure.dpi"] = 110  # Readable in a notebook

# %% [markdown]
# ## The data
#
# We use `kin8nm`, the simulated forward kinematics of an eight-link robot arm,
# which has 8,192 rows and eight features (the joint angles). The target is the
# distance of the end of the arm from a fixed point. We make one random split,
# keeping 2,000 rows as the context and another 2,000 as the test set, so that
# each of the many fits below takes seconds. The full dataset (about 6,000
# context rows) would make each fit a few times slower.

# %%
data = datasets.load_dataset("kin8nm")
X, y = data.X, data.y

rng = np.random.default_rng(SEED)
order = rng.permutation(len(y))
context, test = order[:2_000], order[2_000:4_000]
X_context, y_context = X.iloc[context], y[context]
X_test, y_test = X.iloc[test], y[test]

print(f"{len(context):,} context rows, {len(test):,} test rows")
X.head()

# %% [markdown]
# ## Measuring a setting
#
# The function below fits one model, predicts the native distribution of
# every test row and times both steps together. From the distribution, we
# compute the CRPS and the NLL (the mean negative log density at the truth)
# on a fine grid (lower is better for both), and the fraction of true values
# inside the exact central 68% interval, which should be 68% for calibrated
# distributions. It also returns the PIT values (the CDF of each prediction
# at its true value), which we plot later. The metrics are described in
# [From model output to distribution](https://lazy-tfm.readthedocs.io/en/latest/guide/distributions.html).

# %%
GRID = lazy.Grid.linear(
    y.min() - 0.3, y.max() + 0.3, 600, normalization="trapezoid"
)


def measure(
    label: str,
    X_query: pd.DataFrame = X_test,
    y_query: np.ndarray = y_test,
    n_context: int = len(y_context),
    repeats: int = 1,
    **params: object,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Fits a model with ``params`` and scores its predictions.

    The model is TabPFN-3.5 unless ``params`` names another ``backend``, and
    its context is the first ``n_context`` context rows. The time is the
    shortest of ``repeats`` identical runs. Returns a one-row table of scores,
    and the PIT values of the query rows.
    """
    backend = params.pop("backend", "tabpfn")
    seconds = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        model = lazy.LazyModel(
            backend, random_state=SEED, progress=False, **params
        )
        model.fit(X_context.iloc[:n_context], y_context[:n_context])
        dist = model.predict_distribution(X_query)
        seconds = min(seconds, time.perf_counter() - start)
    pdfs = dist.on_grid(GRID)
    lower, upper = dist.interval(0.68).T
    _, pit = metrics.per_object_scores(y_query, GRID, pdfs)
    row = {
        "setting": label,
        "crps": metrics.crps(y_query, GRID, pdfs),
        "nll": metrics.nll(y_query, GRID, pdfs),
        "coverage_68": np.mean((lower <= y_query) & (y_query <= upper)),
        "time [s]": seconds,
    }
    return pd.DataFrame([row]), pit


def show(rows: list[pd.DataFrame]) -> pd.DataFrame:
    """Joins the rows of ``measure`` into one rounded table."""
    return pd.concat(rows).set_index("setting").round(4)


# %% [markdown]
# The first fit loads the checkpoint onto the device, and `lazy` keeps that
# network cached in memory for later fits in the same process (see
# [Reusing loaded weights](https://lazy-tfm.readthedocs.io/en/latest/guide/scaling.html#reusing-loaded-weights)).
# We first run one throwaway fit to exclude the download, the weight load and
# GPU start-up from the times below. Wall-clock times depend on the hardware
# and load, so they are only indicative. For the comparison of ensemble sizes,
# where the time is the point, we take the shortest of three runs of each.

# %%
_ = measure("warm-up", n_estimators=1)

# %% [markdown]
# ## The number of members
#
# `n_estimators` sets exactly how many members run. Each member is a full
# forward pass of the model through the context with its own view of the
# features, so the cost of the ensemble itself grows in proportion to the
# number of members. For TabPFN, LimiX-2 and TabFM, each member predicts a
# histogram and the members are combined as an equally weighted mixture of
# their histograms. For TabICL, which predicts quantiles, the quantiles of the
# members are averaged instead (see
# [One interface for every model](https://lazy-tfm.readthedocs.io/en/latest/guide/interface.html)).

# %%
members = [1, 2, 4, 8, 16]
runs = {
    n: measure(f"n_estimators={n}", n_estimators=n, repeats=3) for n in members
}
by_members = show([table for table, _ in runs.values()])
unrounded = pd.concat([table for table, _ in runs.values()])  # For the plot

# The default model (8 members) is the reference of every later comparison.
default, pit_default = runs[8]
default["setting"] = "default"
by_members

# %%
fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
axes[0].plot(members, unrounded["crps"], "o-")
axes[0].set_ylabel("CRPS [target units]")
axes[1].plot(members, unrounded["time [s]"], "o-")
axes[1].set_ylabel("fit + predict time [s]")
for ax in axes:
    ax.set_xscale("log", base=2)
    ax.set_xticks(members, [str(n) for n in members])
    ax.set_xlabel("n_estimators")

# %% [markdown]
# The left panel shows the CRPS against the number of members, and the right
# panel shows the time each run took. We see that, on this dataset, the CRPS
# improves by about 1% from one member to 4 and changes little after
# that. The NLL and the coverage in the table also improve with the number
# of members and approach their best values by 8 members, the default. The
# time grows too, though more slowly than the number of members (16 members
# take about three times as long as one), since at this small size the fixed
# costs of a fit take a share of it.

# %% [markdown]
# ## Feature transforms
#
# `transforms` names what each member does to the features before the model
# sees them, and the members take the names in round-robin order. The default,
# `"auto"`, is the tuned recipe of the model, which for TabPFN-3.5 includes its
# target transforms and a 12-sigma outlier clip. An
# explicit recipe is all the members see. With `("none", "quantile")`, half of
# the members see the raw features and half see them mapped to a normal
# distribution. An explicit recipe also turns off the extras of `"auto"`, the
# outlier clip included, since `outlier_threshold="auto"` then means no clip.
# The guide lists every
# [transform](https://lazy-tfm.readthedocs.io/en/latest/guide/interface.html#transforms).

# %%
recipes = [("none",), ("quantile",), ("none", "quantile"), ("power",)]
by_transforms = show(
    [default] + [measure(f"transforms={r}", transforms=r)[0] for r in recipes]
)
by_transforms

# %% [markdown]
# The table shows that `("none",)` and `("power",)` match the default in CRPS
# and stay within about 0.001 in NLL and coverage (0.6735 and 0.6720 vs.
# 0.6725). Every recipe with the quantile transform scores worse in both CRPS
# and NLL. Since the joint angles of `kin8nm` are spread evenly over their
# range, a power transform has little to straighten out, and mapping them to a
# normal distribution may discard some of the information in their spacing.
# The quantile and power recipes take slightly longer than the default, and the
# mixed recipe takes roughly twice as long. TabPFN runs only `none` natively,
# so `lazy` applies the other transforms itself, and the mixed recipe needs two
# calls of the model, one for each transform.

# %% [markdown]
# ## Feature shuffling
#
# With `feature_shuffle=True` (the default), each member sees the feature
# columns in a different order. Since the answer of a model depends slightly on
# the column order, shuffling adds diversity among the members at no extra
# cost.

# %%
by_shuffle = show(
    [default, measure("feature_shuffle=False", feature_shuffle=False)[0]]
)
by_shuffle

# %% [markdown]
# Without shuffling, the CRPS and the NLL are slightly worse and the 68%
# interval covers fewer of the true values, which suggests that the members
# then agree too closely and their mixture is too narrow.

# %% [markdown]
# ## Softmax temperature
#
# TabPFN predicts logits over the buckets of its bar distribution, and
# `softmax_temperature` divides them before the softmax. A temperature below
# one sharpens the distribution of each member and a temperature above one
# widens it. `"auto"` is the calibrated value of the checkpoint, which is 1.0
# for TabPFN-3.5 (and 0.9 for TabPFN's other versions, LimiX-2 and TabFM).
# TabICL's regressor has no softmax, so it accepts only `"auto"`, and Kumo
# Tabular and Causilo are the same.

# %%
temperatures = [0.7, 0.9, 1.1, 1.3]
runs = [measure(f"T={t}", softmax_temperature=t) for t in temperatures]
by_temperature = show([default] + [table for table, _ in runs])
by_temperature

# %% tags=["thumbnail"]
fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
for t, (_, pit) in zip(temperatures, runs, strict=True):
    if t in (0.7, 1.3):
        plotting.plot_pit(pit, ax=ax, n_bins=10, label=f"T = {t}")
plotting.plot_pit(
    pit_default, ax=ax, n_bins=10, label='"auto" (T = 1.0)', color="k"
)
ax.set_xlabel("PIT")
ax.set_ylabel("density")
ax.legend(loc="lower center")

# %% [markdown]
# The figure shows the PIT histograms of the default temperature and of the two
# extremes, with the dashed line marking the flat histogram of calibrated
# distributions. We see that the lowest temperature piles PIT values near 0 and
# 1, the signature of distributions that are too narrow, and the highest one
# piles them in the middle, the signature of distributions that are too wide.
# The coverage column of the table agrees, rising steadily with the temperature
# from 59.2% at T = 0.7 to 73.7% at T = 1.3, while the default stays close to
# 68% (67.3%). The CRPS changes much less than the coverage, and the NLL is
# best at the default.

# %% [markdown]
# ## Outlier clipping
#
# `outlier_threshold` soft-clips each feature at that many standard deviations
# of the context. Values beyond the bound keep their order but lose their
# leverage. Under `transforms="auto"`, `"auto"` is the model's own clip (12
# standard deviations for TabPFN-3.5), and `None` turns clipping off. The
# angles of `kin8nm` lie within $\pm\pi/2$, so no feature in the data is near a
# bound. We therefore set the first angle of 200 test rows to 20 radians, more
# than 20 standard deviations from its mean, and score only those rows with and
# without the clip.

# %%
X_bad = X_test.iloc[:200].copy()
X_bad.iloc[:, 0] = 20.0
y_bad = y_test[:200]

clean_row = measure("clean rows", X_test.iloc[:200], y_bad)[0]
auto_row = measure("corrupted, auto clip", X_bad, y_bad)[0]
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message="Input values outside the fitted context",
        category=lazy.LazyWarning,
    )
    no_clip_row = measure(
        "corrupted, no clip", X_bad, y_bad, outlier_threshold=None
    )[0]
    clip4_row = measure(
        "corrupted, clip at 4", X_bad, y_bad, outlier_threshold=4.0
    )[0]
by_outliers = show([clean_row, auto_row, no_clip_row, clip4_row])
by_outliers

# %% [markdown]
# The table compares the same 200 rows scored clean and corrupted. The first
# corrupted call emits a `LazyWarning` reporting that `theta1` lies far outside
# the fitted context range; we silence that repeated warning for the other two
# settings. A corrupted angle carries no information about the arm, so the
# corrupted rows score far worse than the clean ones with any setting. The clip
# changes
# the scores only modestly, and no setting is best on every metric: the clip
# at 4 standard deviations gives the lowest CRPS, while no clip gives the
# lowest NLL and the best coverage. Since the clean angles lie far inside
# every bound, we expect the clip to change little on clean data like that
# of `kin8nm`.

# %% [markdown]
# ## Precision and device
#
# `mixed_precision=True` (the default) runs each model's reduced-precision
# path on a GPU (float16 autocast for TabPFN, bfloat16 for TabFM), which
# saves memory and time, while a CPU always runs in float32. `device="auto"`
# picks the first CUDA GPU when there is one and the CPU otherwise, and
# `"cuda:1"` or `"cpu"` choose one explicitly.

# %% [markdown]
# ## TabFM's own settings
#
# TabFM builds a density from in-context classifiers over equal-mass bins of
# the target: `n_coarse_bins` classes at the first level and `n_fine_bins`
# within each, which default to `"auto"` and size to the context (giving 10 by
# 10, or 100 bins, once the context has at least 500 rows), setting the
# resolution of the histogram. `n_dither` repeats the whole hierarchy with
# its bin edges shifted by a fraction of a bin and mixes the copies, which
# smooths the steps of the histogram at a proportional cost. Since TabFM
# runs eleven classifiers per hierarchy, it is much slower than TabPFN, so we
# give it only the first 1,000 context rows and 4 members, and score 300 test
# rows.

# %%
if importlib.util.find_spec("tabfm") is None:
    print("TabFM is not installed; skipping this section.")
else:
    by_dither = show(
        [
            measure(
                f"TabFM, n_dither={n}",
                X_test.iloc[:300],
                y_test[:300],
                n_context=1_000,
                backend="tabfm",
                n_estimators=4,
                n_dither=n,
            )[0]
            for n in (1, 3)
        ]
    )
    display(by_dither)  # noqa: F821 - a notebook builtin.

# %% [markdown]
# The table shows that three dithers improve the CRPS slightly and the NLL
# more clearly, since the mixture of shifted histograms is smoother. Because
# the first call (`n_dither=1`) includes the weight load and GPU start-up, both
# wall-clock times look similar here (~70–80 s); once the model is loaded,
# three dithers cost proportionally more than one. With only 1,000 context rows
# and 4 members, these scores are not comparable with those of TabPFN above.

# %% [markdown]
# ## Next steps
#
# Every setting above is a constructor parameter of `LazyModel`, so
# `GridSearchCV` can search over any of them with no prefix, as the
# [Choosing a model](https://lazy-tfm.readthedocs.io/en/latest/tutorials/choosing_a_model.html)
# tutorial does. For the full list of
# shared parameters and how each model implements them, see
# [One interface for every model](https://lazy-tfm.readthedocs.io/en/latest/guide/interface.html),
# and for how the seed and the recipe are recorded, see
# [Reproducibility and provenance](https://lazy-tfm.readthedocs.io/en/latest/guide/reproducibility.html).
