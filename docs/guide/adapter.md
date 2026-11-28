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

Let $z$ be the standardized embeddings of a row, side by side, and $h = W z -
c$ the components that the Tabularizer keeps ({doc}`encoders` defines them).
Let $t$ be the row's tabular columns, those that `remainder` gives,
standardized with the mean and standard deviation of the context's finite
values (`remainder_mean_` and `remainder_scale_`), and $\tilde t$ the same
with a missing value set to 0, the mean. Let $m$ be the row's mask: one entry
per column of items, 1 if the row has that item and 0 if it is missing. The
network reads $x = [z, \tilde t, m]$ and gives every column the model reads,
$k$ components (`n_columns`) and then the $r$ tabular columns:

$$
f(z, t, m) = [h, t] + B \tanh\bigl(A\,x + a\bigr) + b,
$$

where $A$, $a$, $B$ and $b$ are the weights of a multilayer perceptron (MLP)
with one hidden layer of `hidden` units, added to $[h, t]$ as a residual. The
tabular columns keep their names, `remainder__<column>`, and must be
numeric.

Each row of $W$ is zero outside one embedding, at step 0 and through
training. Where a row's item is missing, its entries of $z$ and $h$ are 0
inside the network, the mask says so, and its own components are `NaN` for
the model, as without a network. A missing tabular value stays `NaN` in its
own output column.

At step 0, $W$ holds the principal components kept, and $B$ and $b$ are zero,
so that $f = [h, t]$: PCA beside the standardized tabular columns, a rescaling
of each tabular column. $A$ and $a$ are drawn uniformly within
$1 / \sqrt{d + r + K}$ of zero, for $d$ embedding columns and $K$ columns of
items. The standardizations stay as fitted.

`AdaptiveReducer(network=module)`, or a `torch.nn.Module` given as `reducer`,
trains that module in place of the network above. It maps $x$, of shape
(rows, $d + r + K$), to every column the model reads, named `embedding__z0`
onwards, and it starts as it is given. A copy of the module is trained, and
the one given is left as it is.

## Training

`fit` splits the context once, with `random_state`, into three parts: the
validation queries $V$ (`validation_fraction` of the rows), the training
queries $Q$ (`query_fraction`) and the support rows $S$ (the rest). The loss is
the mean negative log-likelihood (NLL) of the training queries under the model
given the support rows, both mapped by the network:

$$
L_Q(\theta) = -\frac{1}{|Q|} \sum_{q \in Q}
\log p\bigl(y_q \mid f_\theta(z_q), \{(f_\theta(z_s), y_s)\}_{s \in S}\bigr),
$$

where $\theta = (W, A, a, B, b)$ and $p$ is the model's predicted density.
The gradient of $L_Q$ passes through the forward of each step between the
Tabularizer and the model, and through the model's differentiable forward
pass, which {doc}`interpretability` also uses, to $\theta$ alone. Each of the
`n_steps` steps of Adam, at `learning_rate`, updates $\theta$.

So that the network learns to map a row that lacks an item, each step treats
each item of each row as missing with the probability `block_dropout` (0.1 by
default); a row that would lose every item it has loses none. A missing or dropped item's own
columns are 0 during training, since the model's differentiable pass takes no
`NaN`; at prediction they are `NaN`. The validation NLL drops nothing.

The reducer keeps the step with the lowest validation NLL $L_V(\theta_t)$,
over $t = 0, \ldots,$ `n_steps`. Step 0 is a candidate, so the reducer falls
back to PCA when training does not help. `history_` holds $L_Q$ and $L_V$ at
each step, and `best_step_` the step kept.

## Cost and limits

- Each step runs the model's forward pass twice: on the training queries, with
  the autograd graph of the support rows and the queries held in memory, and
  on the validation queries, without one. `fit` also fits the model twice: on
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
- The tabular columns must be numeric, and for training no value of them may
  be missing. An item may be missing.
- A query whose target falls outside the model's buckets has an infinite NLL.
  A step whose validation NLL is infinite is never kept.
- The model's own limits hold for the new columns too. TabPFN, for example,
  refuses a differentiable pass over more columns than it reads per member.
- TabPFN v3.5 also reads each value's rank among the support rows' values of
  its column, whose gradient is zero ({doc}`interpretability`, "Models that
  rank their inputs"). Training runs on the exact ranks, so the network
  learns only through the values themselves, not through their ranks.
- Parameters given to `fit` for a step reach the first fit of each step only.
