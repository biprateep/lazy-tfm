# TabPOINT

TabPOINT, from the RGK Lab at the University of Toronto, is a tabular
foundation model that reads the training rows as context. For each new row, the
network gives every context row a weight, and the prediction is the weighted
mean of the context targets. lazy uses the same row weights, with the code of
the model's creators, to build the distribution as 999 quantiles at levels
0.001 to 0.999.

One network with 22 million parameters serves regression and classification.
Its creators do not number the released weights, so lazy calls them version
`v1`.

**NOTE:** You need the creators' permission to download the network's weights.
Both the weights and the code are released for noncommercial use only, and
commercial use of either needs a separate license from the RGK Lab.

```python
model = lazy.LazyModel("tabpoint")
```

**Paper:** none yet. **Code:**
[rgklab/tabpoint](https://github.com/rgklab/tabpoint), under the PolyForm
Noncommercial License 1.0.0, which lazy downloads. **Weights:**
[kingofabs/tabpoint on Hugging
Face](https://huggingface.co/kingofabs/tabpoint), under CC BY-NC 4.0.

## Installation

First, ask for access on the [model's Hugging Face
page](https://huggingface.co/kingofabs/tabpoint) while logged in. The creators
approve each request by hand. Once they have, log in on the machine that will
run the model with `hf auth login`, or set `HF_TOKEN` to a token of your
account. Then install the extra, which brings PyTorch and `safetensors`:

```console
pip install 'lazy-tfm[tabpoint]'
```

The extra `all` leaves TabPOINT out because of the license of its code. The code
is not on PyPI, so lazy downloads release 0.4.1 (commit
[2721606](https://github.com/rgklab/tabpoint/commit/272160629f4f39196173ca1d03516de9d164d53c))
on first use, or when you run `lazy setup tabpoint`. A warning states the
license before the download, and lazy checks the files against a hash before
running them (see {doc}`../installation`). To use a checkout of your own
instead, set `LAZY_TABPOINT_SRC` to it.

## From row weights to a distribution

The row weights of one query add up to one. If we give each context target the
weight of its row, we already have a distribution of the target. The creators'
code compares this rule with nine others for turning row weights into
quantiles. Four of them first make the weights sharper, so that the rows with
the largest weights count more. One averages the quantiles of the members of the
ensemble, which read the same table after different transforms. Another adds to
the prediction the errors that the model makes on the context, weighted in the
same way. The last three average the quantiles of that rule with those of the
weighted targets.

To choose a rule, the code uses the context alone. It splits the context rows
into five parts and predicts each part from the other four, which is called
five-fold cross-validation. These predictions also give the errors on the
context. The code keeps the rule with the lowest continuous ranked probability
score (CRPS) on them, and then scales the spread about the median by the factor,
between 0.2 and 2, that lowers the CRPS the most.

lazy does this once, in the `fit` of a regression, which therefore runs the
network over the context five times. The rule and the factor are recorded in
`provenance_["tabpoint"]["groups"]`, as `shape` and `scale`. A context of fewer
than 10 rows is too small to split, and keeps the weighted targets.

All ten rules give a distribution made of separate values, with a probability
for each. Neighboring quantiles can therefore be equal, and on a fine grid the
density can be a row of narrow spikes. The median, the intervals and the CRPS do
not depend on a grid. For a smoother density, pass a coarser `y_grid`.

## Classification

The row weights of each class add up to its probability, and lazy averages the
log-probabilities of the members before the softmax. The network classifies into
at most 10 classes. For more, the creators' code splits the problem into several
problems of at most 10 labels each and combines their answers. These are called
error-correcting output codes (`ECOC`, recorded in
`provenance_["tabpoint"]["ecoc"]`), and all members share one code.

`softmax_temperature` stays `"auto"`, and `class_shuffle=False` gives every
member the classes in the order of `classes_`.

## Defaults

The table lists the creators' defaults in their `TabPOINTRegressor`, next to
lazy's.

| Setting | Creators' default | lazy default |
| ------- | ----------------- | ------------ |
| Model version | the one released set of weights | `version="v1"` |
| Ensemble members | 8, or 4 for a table of at least 4,000,000 cells, or of at least 30,000 rows and 1,000,000 cells | `n_estimators=8`, for every table |
| Feature preprocessing | none, a power transform, a robust scaling with a soft clip at 3, and a rank transform to a normal distribution, in turn | the same (`transforms="auto"`) |
| Feature shuffling | none (the network treats every order of the columns alike) | on, with no effect beyond the draw of the signs (`feature_shuffle=True`) |
| Softmax temperature | none | none (`softmax_temperature="auto"`) |
| Outlier clipping | two-pass soft clip at 4 standard deviations | the same (`outlier_threshold="auto"`) |
| Combining the members | mean of the row weights, or of the quantiles under one of the ten rules | the same |
| Categorical columns | text, `category` and object columns, as codes the network knows to be categories, with a log-count column for a column of more than 50 categories | the same encoding, for the columns `categorical_features` marks (pandas `category` columns by default) |
| Blocks of the network | 48, or 40 for a large table | 48 |
| Key/value cache | none | none (`kv_cache` has no effect) |
| Mixed precision | bfloat16 on a GPU | the same (`mixed_precision=True`) |
| Random seed | 0 | `random_state=0` |
| Row subsampling | subsets of the rows above 4,000,000 cells or 100,000 rows | none (`bag_size=None`) |
| Differentiable pass | not applicable | none |

## Built-in standardizations

TabPOINT z-scores the target on the context. Every second member reads minus the
target, and lazy maps the answers back to the original units.

The features are preprocessed in double precision. Every column is z-scored on
the context and clipped at 100 standard deviations. Next, each member applies
its own transform and soft-clips outliers at 4 standard deviations. Every member
but the first then flips the sign of each numerical column with probability one
half, and reads the codes of each categorical column in a random order. There is
no imputation step, since the network embeds a missing value itself. lazy keeps
all of these.

## Where lazy differs

lazy plans the members of the ensemble itself and runs the creators' network on
them. We do not have the released weights yet, so we compared the two codes on
small networks with random weights. On a CPU the row weights, the class
probabilities and the errors on the context agreed to $2\times 10^{-5}$, for a
regression and for 3 and 14 classes, and both codes chose the same rule and the
same scale. On the GPU of an NVIDIA GB10, where both run in bfloat16, a row
weight differed by up to 0.02.

These differences come from the creators' code rounding its inputs to single
precision once more than lazy does. When we gave the two codes the same inputs,
the row weights agreed to $8\times 10^{-8}$ on the CPU and on the GPU. Where the
rounding moves a weight past the level of a quantile, that quantile becomes the
neighboring context target.

The creators' code computes quantiles for at most 10,000 context rows, because
it keeps a weight for every pair of them, although its point predictions take
more. In lazy this limit holds for each member of a regression, and a larger
context raises an error. To give each member 10,000 of its rows, pass
`bag_size=10_000`. Each member then chooses a rule on its own rows, and lazy
averages the quantiles of the members. Classification has no such limit, and
warns above 100,000 rows.

The creators' code reads a table of more than 4,000,000 cells in subsets of its
rows, and one of more than 500 columns and 2,000,000 cells in subsets of 500
columns. lazy gives every member the whole table. To draw 500 columns for each
member in lazy too, pass `max_features=500`.

TabPOINT is slow without a GPU, and with one it takes minutes for 10,000 context
rows. We timed it with 8 members and 12 columns on an NVIDIA GB10 (torch
2.16.0), with a network of the released size and random weights, which takes the
same computation. A classification only stores the context in `fit`, so the
table leaves that out.

| Device | Context rows | Queries | Regression, `fit` | Regression, `predict` | Classification, `predict_proba` |
| ------ | ------------ | ------- | ----------------- | --------------------- | ------------------------------- |
| GPU | 1,000 | 1,000 | 23 s | 10 s | 10 s |
| GPU | 10,000 | 10,000 | 294 s | 182 s | 173 s |
| 20-core Arm CPU | 1,000 | 1,000 | 529 s | 174 s | 174 s |

The GPU memory reached 5.3 GB with 10,000 context rows and 10,000 queries. It
grows with the number of cells that one pass reads, which is the context rows
plus the queries of a chunk, times the columns. Above 250,000 cells the network
works through the table in pieces, so that the memory grows more slowly. The
creators' code does the same, but only above 3,000,000 cells. With 4,000 context
rows, 4,000 queries and 100 columns, the pieces reduced the memory from 17.8 GB
to 5.7 GB and took 11% more time. They changed a class probability by up to
0.004, since bfloat16 rounds differently in pieces. With 2,000 context rows,
2,000 queries and 400 columns the memory was 7.8 GB.

If a table still does not fit on your GPU, lower `chunk_size`, or give each
member fewer columns with `max_features`.

The creators' code computes in double precision in places, which an Apple GPU
cannot do. On a Mac, `device="auto"` therefore runs TabPOINT on the CPU with a
warning, and `device="mps"` raises an error.

The network has no key/value cache, so it processes the context again for every
chunk of queries. A larger `chunk_size` then processes it fewer times. In a
regression a chunk takes four bytes of host memory for each query, context row
and member, which is 2.6 GB for the default chunk of 8,192 queries, 10,000
context rows and 8 members.

The native grid is 1,500 equal bins over the range of the context targets,
padded by 25% on each side.

TabPOINT has no differentiable forward pass in lazy, so the gradient methods of
{func}`lazy.interp.explain` and {func}`lazy.interp.explain_context` and the
adaptive reducer raise an error. The methods that only refit and predict work as
on every other model.
