# EXAONE Tabular

EXAONE Tabular, from LG AI Research, is a tabular foundation model. It reads
the training rows as context and predicts the new rows in a forward pass,
without training on them. For regression it predicts 999 quantiles of the
target, at levels 0.001 to 0.999, and lazy builds the distribution from them.

lazy wraps release 1.5, a network of 217 million parameters with two sets of
weights, and loads each set as a version. The default, `v1.5`, holds the
weights of the creators' Base preset, an ensemble of 32 members. `v1.5-fast`
holds those of their Fast preset, a single member. The weights of both are
released under a license that allows only research and education, so commercial
use of the model or of its outputs needs a separate license from LG AI
Research.

```python
model = lazy.LazyModel("exaone")                       # the Base weights
model = lazy.LazyModel("exaone", version="v1.5-fast")  # the Fast weights
```

**Paper:** [EXAONE Tabular 1.0: Technical
Report](https://arxiv.org/abs/2608.25774) (Eo et al. 2026), on the earlier
release 1.0, a network of another design with 21 million parameters (there is
no paper on 1.5 yet). **Code:**
[LGAI-Research/EXAONE-Tabular](https://github.com/LGAI-Research/EXAONE-Tabular/tree/v1.5),
under the BSD-3-Clause-LG AI Research License, which lazy downloads.
**Weights:** [LG-AI-Research/EXAONE-Tabular on Hugging
Face](https://huggingface.co/LG-AI-Research/EXAONE-Tabular), under the EXAONE
AI Model License Agreement 1.2 - NC, which also requires a publication to cite
the model's name and version.

## Installation

The extra installs what the creators' code needs, which is PyTorch and
`psutil`:

```console
pip install 'lazy-tfm[exaone]'
```

The code itself is not on PyPI, so lazy downloads it (~3 MB) on first use, or
when you run `lazy setup`, and checks it against a hash before running it (see
{doc}`../installation`). lazy was validated on release 1.5.0, at commit
[4e9b5fb](https://github.com/LGAI-Research/EXAONE-Tabular/commit/4e9b5fba73cf1bd3832cb93a9552b46a3448921a).
To use a checkout of your own instead, set `LAZY_EXAONE_SRC` to it.

## Classification

EXAONE Tabular classifies with separate weights, pinned as
`exaone:v1.5:classifier` and `exaone:v1.5-fast:classifier` (~865 MB each) under
the same license. Up to 10 classes run through the classification head, and the
members' logits are averaged before the softmax. More than 10 classes switch
automatically to upstream error-correcting output codes (`ECOC`, recorded in
`provenance_["exaone"]["ecoc"]`), in which each member draws a code of its own.

`softmax_temperature` stays `"auto"`, and `class_shuffle=False` gives every
member the classes in the order of `classes_`.

## Defaults

The table lists the creators' defaults in their `EXAONETabularRegressor`, next
to lazy's.

| Setting | Creators' default | lazy default |
| ------- | ----------------- | ------------ |
| Model version | 1.5, with the weights of the Base preset | `version="v1.5"` |
| Ensemble members | 32 (Base), 1 (Fast) | `n_estimators=8`, for both versions |
| Feature preprocessing | Base: a power transform (a quarter of the members), none (a quarter) and a robust scaling with a soft clip at 3 (half); Fast: the robust scaling | the same (`transforms="auto"`) |
| Feature shuffling | Latin-square permutations | the same (`feature_shuffle=True`) |
| Softmax temperature | none (the output is quantiles) | none (`softmax_temperature="auto"`) |
| Outlier clipping | two-pass soft clip at 4 standard deviations | the same (`outlier_threshold="auto"`) |
| Combining the members | mean of the quantiles, over the levels too | mean of the quantiles at each level |
| Categorical columns | guessed from the type of a column, or from at most 3 distinct values in more than 150 rows, and encoded as ordinal codes, with a log-count column for a column of more than 50 categories | the same encoding, for the columns `categorical_features` marks (pandas `category` columns by default) |
| Key/value cache | on (`keep_context=True`) | on (`kv_cache=True`) |
| Mixed precision | float16 on a GPU | the same on a CUDA GPU with FlashAttention, float32 otherwise (`mixed_precision=True`) |
| Random seed | 0 | `random_state=0` |
| Row subsampling | 100,000 random rows per member of a larger context | none (`bag_size=None`), with a warning above 100,000 rows |
| Differentiable pass | not applicable | none |

## Built-in standardizations

EXAONE Tabular z-scores the target on the context, flips its sign at random
for each member, and maps the predicted quantiles back to the original units.

The features are preprocessed in double precision before they reach the
network. The code first drops the columns that are constant in the context,
then z-scores every other column on the context and clips it at 100 standard
deviations. Next, each member applies its own transform and soft-clips outliers
at 4 standard deviations. It then flips the sign of each numerical column with
probability one half and shuffles the columns, of which it keeps at most 500.
There is no imputation step, since the network embeds a missing value itself.
lazy keeps all of these.

## Where lazy differs

The creators' `predict` returns one number per row, the mean of the quantiles
over the levels and the members, while lazy keeps the distribution. We sort the
quantiles of each member, since the network can return them slightly out of
order, and average them over the members at each level. Neither step changes
their mean, which is `model.predict_distribution(X).locs.mean(axis=1)`. We
compared it with the prediction of the creators' code for the same members and
random draws, on the GPU of an NVIDIA GB10 (8 members of `v1.5`, 600 context
rows and 100 queries of 6 columns, rounded to single precision). The two agreed
to float64 rounding, with the network in float16 and in float32. The mean that
`predict(method="mean")` returns is not exactly this one, because it also
counts the tails beyond the outermost quantiles.

We run 8 members for both versions, the default of every model in lazy. The
members take the creators' transforms in turn (power, none, robust, robust), so
8 members mix them in the proportions of the creators' 32. With `v1.5-fast`
every member uses the robust scaling, and the members differ in the order of
their columns and in the random signs. To run a single member, like its
creators, pass `n_estimators=1`. When it classifies with `v1.5`, the package
averages the logits within two groups of 16 members and then the probabilities
of the two groups, while lazy runs its members as one group.

We draw the column orders and the signs on a CPU, so that a CPU and a GPU give
the same ensemble for one seed. The package draws them on the GPU, so the same
seed gives another ensemble there. We also pass the features to the
preprocessing in double precision, while the package rounds them to single
precision first. In single precision a Julian date, for example, is resolved
only to a quarter of a day.

The creators support EXAONE Tabular 1.5 on NVIDIA GPUs only. lazy runs the same
network on a CPU too, in float32, where it is slow. With 8 members and 12
columns, on an NVIDIA GB10 with the network already loaded (torch 2.16.0), 1,000
context rows and 1,000 queries took 37 s on the 20-core Arm CPU and 0.5 s on the
GPU. On the GPU, 10,000 context rows and 10,000 queries took 5.9 s, at a peak
of 5.2 GB of GPU memory.

The code computes in double precision in places, which an Apple GPU cannot do.
On a Mac, `device="auto"` therefore runs EXAONE Tabular on the CPU with a
warning, and `device="mps"` raises an error. The float16 pass needs
FlashAttention, which PyTorch has for NVIDIA GPUs since the Ampere generation,
and on an older GPU lazy warns and runs in float32.

The key/value caches stay in the memory of the host, and their size depends on
the number of columns. With 1,000 context rows, in float16, they took 0.12 MB
per row and member for 12 columns, 0.26 MB for 100 and 0.90 MB for 500, and
twice as much in float32. Recording them needs two to three times their size, by
the estimate of the creators' code. When that is more than 80% of the free
memory, lazy keeps the cache of no member, warns, and processes the context
again for every chunk of queries. A larger `chunk_size` then processes it fewer
times. The creators' code splits each chunk further to fit the free memory of
the GPU, so a small GPU does not need a smaller `chunk_size`.

When the context has more than 100,000 rows, the package gives each member
100,000 of them at random, without a warning. lazy gives every member all the
rows and warns. To draw 100,000 rows for each member in lazy too, pass
`bag_size=100_000`.

We measured how much an answer depends on the cache, on the other queries, on
the device and on the seed. The context was the first 300 rows of
`california_housing` and the queries were the next 50, on the same GB10, and we
give each difference as a fraction of a row's 5% to 95% range. The cached and
uncached quantiles were the same to the bit on the CPU and on the GPU in
float16, and differed by up to $4.6\times 10^{-6}$ on the GPU in float32. A
query predicted on its own differed from the same query among the 50 by up to
$5.1\times 10^{-6}$ in float32, and by up to $5.4\times 10^{-3}$ in float16. An
answer in float16 can therefore change when another program takes memory on the
GPU, because the creators' code then splits the queries differently. At
the 5%, 50% and 95% quantiles, the CPU and the GPU differed by up to
$2.8\times 10^{-6}$ in float32, while the seeds 0 and 1 differed by up to 0.04.

The distribution is the piecewise-linear cumulative distribution through the
999 quantiles. The 0.1% of probability beyond each outermost quantile is spread
evenly over one quantile spacing past it. The native grid is 1,500 equal bins
over the range of the context targets, padded by 25% on each side.

EXAONE Tabular has no differentiable forward pass in lazy, so the gradient
methods of {func}`lazy.interp.explain` and {func}`lazy.interp.explain_context`
and the adaptive reducer raise an error. The methods that only refit and
predict work as on every other model.
