# Adaptive reducer

{class}`lazy.Tabularizer` reduces its embeddings to a few columns by principal
component analysis (PCA), which is fitted without the target. An *adaptive
reducer* is a small network in its place, trained for the frozen model's own
likelihood: it starts at the principal components and learns which directions
of the embeddings the model needs.

It trains weights, the network's and never the model's, so it is opt-in (see
{doc}`philosophy`). Whether it beats PCA on the benchmarks is an open research
question, [#331](https://github.com/biprateep/lazy-tfm/issues/331).

```python
import lazy

model = lazy.make_pipeline(
    lazy.Tabularizer({"notes": "text"}, n_columns=8, reducer="mlp"),
    lazy.LazyModel("tabpfn", transforms=("none",), outlier_threshold=None),
)
model.fit(X_train, y_train)
model.predict_proba(X_test)
model[0].history_   # the training and validation NLL at each step
```

`reducer="mlp"` uses the default settings.
{class}`lazy.encoders.AdaptiveReducer` holds them, and is given as `reducer`
to change one: `reducer=AdaptiveReducer(n_steps=500)`. A search reaches them
as `tabularizer__reducer__n_steps`.

A scikit-learn step is fitted before the model and never sees it. So the
training is part of {meth}`LazyPipeline.fit <lazy.pipeline.LazyPipeline.fit>`:
it fits every step but the model, trains the reducer through the model, then
fits the later steps again and the model on the trained reducer's columns. A
Tabularizer fitted on its own, outside a `LazyPipeline`, keeps the network as
it starts, which is PCA.

## The network

Let $z$ be the standardized embeddings of a row, side by side, and $t$ the
row's columns of the table, those that `remainder` gives, standardized with
the mean and standard deviation of the context's finite values
(`remainder_mean_` and `remainder_scale_`), a missing or infinite value set
to 0, the mean. Let $h = W [z, t] - c$ be the $k$ components that the Tabularizer keeps
(`n_columns`), of the embeddings and of the table, as {doc}`encoders` defines
them. Let $m$ be the row's mask: one entry per column of items, 1 if the row
has that item and 0 if it is missing. The network reads $x = [z, t, m]$ and
gives every column the model reads, $k$ in all:

$$
f(z, t, m) = h + B \tanh\bigl(A\,x + a\bigr) + b,
$$

where $A$, $a$, $B$ and $b$ are the weights of a multilayer perceptron (MLP)
with one hidden layer of `hidden` units, added to $h$ as a residual. The
columns keep the names of the components, with `z` in place of `pc`:
`notes__z0` for a column of items, `table__z0` for the table.

Each row of $W$ is zero outside one source, an embedding or the table, at
step 0 and through training. Where a row's item is missing, its entries of
$z$ and $h$ are 0 inside the network, the mask says so, and its own
components are `NaN` for the model, as without a network.

At step 0, $W$ holds the principal components kept, and $B$ and $b$ are zero,
so that $f = h$: PCA. $A$ and $a$ are drawn uniformly within
$1 / \sqrt{d + r + K}$ of zero, for $d$ embedding columns, $r$ columns of the
table and $K$ columns of items. The standardizations stay as fitted.

`AdaptiveReducer(network=module)`, or a `torch.nn.Module` given as `reducer`,
trains that module in place of the network above. It maps $x$, of shape
(rows, $d + r + K$), to every column the model reads, at most `n_columns`,
named `embedding__z0` onwards, and it starts as it is given. A copy of the module is trained, and
the one given is left as it is.

## Training

`fit` sets aside the validation queries $V$ (`validation_fraction` of the
rows), with `random_state`. Training is episodic, as a network is trained in
mini-batches: each step draws its own support rows $S$ (`support_size`, 1024 by
default) and training queries $Q$ (`query_size`, 256 by default), apart from
each other, from the other rows. The loss of a step is the mean negative
log-likelihood (NLL) of its training queries under the model given its support
rows, both mapped by the network:

$$
L_Q(\theta) = -\frac{1}{|Q|} \sum_{q \in Q}
\log p\bigl(y_q \mid f_\theta(z_q), \{(f_\theta(z_s), y_s)\}_{s \in S}\bigr),
$$

where $\theta = (W, A, a, B, b)$ and $p$ is the model's predicted density.
Each step sets the network a new task, so it cannot fit one split, and the
memory of a step follows $|S| + |Q|$ rather than the size of the context.

Each size is capped by the rows: $|Q|$ by `query_fraction` of them, and $|S|$
by the rest of those that are not validation queries; `None` sets no other
cap. A context of fewer than about 1,600 rows therefore trains on all of them
at every step, and a step differs from another only in which rows are queries.
The training queries are, where enough are, rows whose target is inside the
buckets of the model fitted for the training. A step whose loss is still
infinite, since each support moves the buckets a little, makes no update.
The gradient of $L_Q$ passes through the forward of each step between the
Tabularizer and the model, and through the model's differentiable forward
pass, which {doc}`interpretability` also uses, to $\theta$ alone. Each of the
`n_steps` steps of Adam, at `learning_rate`, updates $\theta$.

So that the network learns to map a row that lacks an item, each step treats
each item of each row as missing with the probability `block_dropout` (0.1 by
default); a row that would lose every item it has loses none. A missing or dropped item's own
columns are 0 during training, since the model's differentiable pass takes no
`NaN`; at prediction they are `NaN`. The validation NLL drops nothing. It reads
one support of $|S|$ rows, the first episode's, on which the model is fitted
for the training, and the validation queries in chunks of $|S| + |Q|$ rows.

The reducer keeps the step with the lowest validation NLL $L_V(\theta_t)$,
over $t = 0, \ldots,$ `n_steps`. Step 0 is a candidate, so the reducer falls
back to PCA when training does not help. `history_` holds $L_Q$ and $L_V$ at
each step, and `best_step_` the step kept.

## Cost and limits

- Each step runs the model's forward pass twice: on the training queries, with
  the autograd graph of the support rows and the queries held in memory, and
  on the validation queries, without one. The graph's memory grows with the
  rows of a step, the columns and the model's members: with TabPFN v3.5 in
  float32, about 40 kB for each row, column and member, so a step of the
  default sizes at 120 columns and 2 members needs about 12 GB. Lower
  `support_size` and `query_size`, as one lowers a batch size, to fit a smaller
  device. `fit` also fits the model twice: on
  the support rows, for the forward pass, and on the whole context, mapped by
  the kept network. Given parameters, as metadata routing passes them, it
  also fits the model with them on the whole context before the training.
- The items are encoded once, and the network trains on their embeddings, in
  float64 on the CPU. The model's pass runs on the model's device.
- The model needs a differentiable forward pass, and every step between the
  Tabularizer and the model a forward ({doc}`interpretability` lists them).
  The model must also apply no transform or clip fitted on the context, such
  as `"quantile"`: its fitted parameters would not follow the columns that the
  network changes at each step. `transforms=("none",)` and
  `outlier_threshold=None` qualify.
- The columns of the table must be numeric. A missing or infinite value is
  read as its column's mean, and an item may be missing.
- A query whose target falls outside the model's buckets has an infinite NLL.
  A step whose validation NLL is infinite is never kept.
- The model's own limits hold for the new columns too. TabPFN, for example,
  refuses a differentiable pass over more columns than it reads per member.
- TabPFN v3.5 also reads each value's rank among the support rows' values of
  its column, whose gradient is zero ({doc}`interpretability`, "Models that
  rank their inputs"). Training runs on the exact ranks, so the network
  learns only through the values themselves, not through their ranks.
- Parameters given to `fit` for a step reach the first fit of each step only.
