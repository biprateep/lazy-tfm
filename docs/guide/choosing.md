# Choosing a model

All models take the same parameters and give the same outputs (see
{doc}`interface`), so the choice comes down to accuracy, cost, hardware, the
size and nature of the training set, and the license of the weights.
{doc}`../models/index` lists each model's size, license and hardware needs, and
{doc}`scaling` gives the measured cost of each.

## With a GPU

With a GPU, the default TabPFN-3.5 is close to the most accurate model at a
fraction of the cost (LimiX-2 edges it at 10,000 context rows for about three
times the time and five times the memory). For large contexts, TabPFN-3 and
later were pretrained on contexts up to a million rows, while TabPFN-2 and 2.5
were pretrained on at most 10,000 and 50,000 rows, respectively.

LimiX-2 performs best when the training set is biased (i.e.,
unrepresentative of the test set). On the 35,011 rows of the biased DC1 set,
scored on a hold-out of 19,383, bagged LimiX-2 had a CDE loss of −14.372,
against −14.19 for TabPFN-3.5 and −14.01 for TabFM (one GB10 GPU, lazy
commit 0774d1d, LimiX-2 weights de07b67). However, LimiX-2
degrades above about 20,000 context rows, so a larger training set needs
bagging, with `bag_size=20_000` (so that each member sees at most 20,000 rows)
and enough members, as in those runs:

```python
model = lazy.LazyModel("limix", bag_size=20_000, n_estimators=32)
```

On the four small regression benchmarks of
{doc}`../tutorials/choosing_a_model`, the large size of Kumo Tabular (the
default, `version="v1-large"`) had the lowest CRPS on `concrete` and `kin8nm`
(1.182 vs. 1.184 for TabPFN-3.5 on `concrete`), while its small size had the
lowest on `yacht` (0.167, vs. 0.171 for the large size), running in a few
seconds per dataset on a GPU. Since
these numbers come from a single split of a few hundred rows, and we have not
tested Kumo Tabular on contexts as large as those of our own
photometric-redshift experiments, we recommend it beside TabPFN-3.5 and not in
its place. NVIDIA pretrained it on tables of up to 60,000 rows, beyond which
`lazy` warns. Of the models in `lazy`, its weights are the only ones above 100
million parameters that allow commercial use.

When TabPFN-3.5 is too slow, we recommend the Fast weights of EXAONE Tabular
with a single member, for research and education (the only uses that their
license allows):

```python
model = lazy.LazyModel("exaone", version="v1.5-fast", n_estimators=1)
```

LG AI Research runs these weights with one member. With the 8 members that
`lazy` runs by default, they take as long as the default Base weights. To fit
on 10,000 random rows of DC1 and predict 10,000 others, the single member took
0.85 s, against 10.9 s for TabPFN-3.5 with its 8 members and 4.5 s with one.
Its CRPS was the same as that of TabPFN-3.5 with 8 members on average over six
datasets with 10,000 context rows (the ratio was between 0.98 and 1.02 on
each). On 12 datasets with at most 1,024 context rows, it was lower on eight
and at most 1% higher on the other four (three random splits of each dataset,
one GB10 GPU, lazy commit da5c278).

On a GPU, EXAONE Tabular runs in float16 by default, which rounds its quantiles
so that many neighboring quantiles become equal. The density is computed from
the gaps between them, so the NLL of the single member was on average 0.70
higher (worse) than that of TabPFN-3.5 on the six larger datasets. When the
density itself matters, we recommend passing `mixed_precision=False` too, with
which the NLL was 0.09 higher and the DC1 run took 3.8 s.

Kumo Tabular Large, whose weights allow commercial use, took 1.4 s on DC1 with
a single member. Its CRPS at 10,000 context rows was on average 1% lower than
that of TabPFN-3.5, and its NLL was 0.79 higher, mostly for the same reason.

## On a CPU

On a CPU, TabPFN-3.5 is slow, and TabPFN itself refuses CPU contexts larger
than 5,000 rows (1,000 for the v2 family) unless
`ignore_pretraining_limits=True` is passed, so `lazy` warns when it finds no
GPU. On a laptop or a CPU, or when permissive licensing is needed, TabICLv2 is
the model to use, since it is small, BSD-licensed and fast on a CPU (7 s
for 1,000 context rows and 1,000 queries, see {doc}`scaling`), at some cost
in accuracy. For a TabPFN on a CPU, TabPFN-3.5-fast is a separate, faster
model at under half the size of TabPFN-3.5. It is more than twice as fast
on a CPU (within the 5,000-row CPU limit of TabPFN), somewhat faster on a GPU,
and less accurate than TabPFN-3.5 (see the table in {doc}`scaling`), and
`lazy` does not warn when it runs on a CPU.

Kumo Tabular Small (`version="v1-small"`, 28 M parameters) is also usable on a
CPU, and its weights allow commercial use. On the 20-core Arm CPU of an
NVIDIA GB10, eight of its members took 9 s for 1,000 context rows and 1,000
queries (vs. 28 s and 33 s for the medium and large sizes). Causilo 1.0
(`version="v1.0"`, 37 M parameters) also runs on a CPU without a warning; its
weights allow only research, testing and evaluation.

## Licenses

For commercial use, only TabICLv2, TabPFN-2 and Kumo Tabular have weights
that allow it (see [Can I use it
commercially?](faq.md#can-i-use-it-commercially)).
