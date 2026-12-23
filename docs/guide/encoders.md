# Encoders

A model takes a table of numbers. An *encoder* turns a column of items that
are not numbers (time series, spectra, images, texts) into numeric columns, one row
per item, which the model takes as features. {class}`lazy.Tabularizer` puts
the encoders in front of the model: it names the encoder of each column of
items, and reduces the embeddings and the other columns, which must be
numeric, together.

```python
import lazy

tab = lazy.Tabularizer({"light_curve": "time", "notes": "text"})
model = lazy.make_pipeline(tab, lazy.LazyModel())
model.fit(table, y)
low, median, high = model.predict_quantiles(new_table, [0.16, 0.5, 0.84]).T
```

An encoder is frozen: an item's row does not depend on the items that the
encoder was fitted on, and `fit` only checks its input, unless a parameter
asks otherwise, as `stretch="context"` of {class}`lazy.image.Pretrained` and
`train` of {class}`lazy.encoders.Network` do ([Your own
network](#your-own-network)).
A missing item gets a row of `NaN`, which the models read as missing features.
An item is missing if it is `None`, `NaN` or `pd.NA`, or an array, list or
tuple of any shape that is empty or has no finite value, such as a time series
or an image of `NaN`. An item with some finite values follows its encoder's
rules: a series reads its gaps ({class}`lazy.encoders.Network` fills them
by interpolation), and an image with a `NaN` pixel is refused. A string, even
an empty one, is a text.

An encoder that scales an item by the item's own statistics gives that scale
as columns of its own, so that the model still reads what the scaling
removes: {class}`lazy.time.Pretrained`, {class}`lazy.spectrum.Pretrained` and
{class}`lazy.time.PowerSpectrum` give a series' or spectrum's `mean` and `scale`,
{class}`lazy.image.Pretrained` the bounds of the stretch of an image ([Images that are not
8-bit](#images-that-are-not-8-bit)), and {class}`lazy.text.Hashing` the
`norm` of a text's n-grams. A network's own normalization of its output,
such as the unit length of a text network's embedding, is part of the
embedding as its authors define it, and stays.

{func}`lazy.encoders.list_encoders` lists the encoders by name,
{func}`lazy.encoders.get_encoder` builds one from its name, and
{func}`lazy.encoders.capabilities` returns a frozen
{class}`~lazy.encoders.EncoderCapabilities` record describing the modality,
pretrained checkpoint metadata (`None` for classical encoders), and gradient
support (`gradient_kind`, `barrier_reason`) without downloading or loading
weights.

Each modality has a *pretrained* encoder, a frozen network whose weights are
pinned to a commit on the Hugging Face Hub, and *classical* encoders, fixed
computations with no weights and no download. A modality's name picks its
pretrained encoder, as `LazyModel()` picks TabPFN.

| Name | Class | Columns |
| ---- | ----- | ------- |
| `"text_pretrained"` (`"text"`) | {class}`lazy.text.Pretrained` | by `model` |
| `"image_pretrained"` (`"image"`) | {class}`lazy.image.Pretrained` | by `model` and `layer`, and 6 at `stretch="item"` |
| `"spectrum_pretrained"` (`"spectrum"`) | {class}`lazy.spectrum.Pretrained` | by `model` and `pooling` (1026) |
| `"time_pretrained"` (`"time"`) | {class}`lazy.time.Pretrained` | by `model`, `pooling` and `n_channels`, plus 1 (`span`) on irregular fits |
| `"spectrum_statistics"` | {class}`lazy.spectrum.Statistics` | `13 + 2 * n_bins + 3 * (n_peaks + n_troughs)` (60) |
| `"time_statistics"` | {class}`lazy.time.Statistics` | `13 * n_channels` (13 for regular 1-D); `(12 + n_lags) * n_channels + 1` (17 for irregular 1-D) |
| `"time_power_spectrum"` | {class}`lazy.time.PowerSpectrum` | `(n_octaves + 3) * n_channels` (11 for regular 1-D); `(n_octaves + 3) * n_channels + 1` (12 for irregular 1-D) |
| `"time_cross_channel"` | {class}`lazy.time.CrossChannel` | `(n_octaves + 3) * n_channels * (n_channels - 1) / 2 + 2 * n_channels` (2 for regular 1-D, 27 for 3-channel); `(2 * n_lags + 3) * n_channels * (n_channels - 1) / 2 + 2 * n_channels + 1` (3 for irregular 1-D, 40 for 3-channel) |
| `"image_statistics"` | {class}`lazy.image.Statistics` | `8 * n_channels` (24 for RGB) |
| `"image_pixels"` | {class}`lazy.image.Pixels` | `size**2 * n_channels` (192 for RGB) |
| `"text_statistics"` | {class}`lazy.text.Statistics` | 8 |
| `"text_hashing"` | {class}`lazy.text.Hashing` | `n_features + 1` (129) |

The count in parentheses is that of the default parameters. An image whose
bands are not read as RGB multiplies the network's columns by its number of
bands ([Images that are not RGB](#images-that-are-not-rgb)). The models read
at most a few hundred features well ({doc}`limits`), so keep the total small.

## What normalization removes and retains

Each encoder normalizes or compresses items differently before producing
features. Scale and shape information not listed as retained below is dropped
unless you add it explicitly (for example as a separate statistics block or
tabular column):

| Encoder | What normalization or framing removes | Retained scale or summary columns |
| ------- | ------------------------------------- | --------------------------------- |
| {class}`lazy.image.Pretrained` | `stretch="item"` removes brightness and colour across images; `stretch="context"` clips bright cores; framing drops raw dimensions and aspect ratio | Per-band `low*`/`high*` (`"item"`), or `mean*`/`std*`/`clipped*` (`"context"`); beside a statistics block, stretch stats move to `stretch_*` |
| {class}`lazy.image.Pixels` | Cell averaging removes fine spatial detail and raw pixel dimensions | Spatial cell means per channel (overall brightness and colour stay) |
| {class}`lazy.image.Statistics` | Drops spatial layout, orientation, and raw pixel dimensions | Per-channel `mean`, `std`, `min`, `q25`, `median`, `q75`, `max`, `gradient` |
| {class}`lazy.time.Pretrained` | Per-window/channel normalization, TiRex layer norm, TimesFM cumulative/first-patch normalization, and trailing context cutoff drop raw amplitude, leading/trailing `NaN`s, prefix outside the context window, raw length, and irregular timestamps | `mean` and `scale` of the window actually read (per channel), plus trailing `span` on irregular fits |
| {class}`lazy.time.PowerSpectrum` | Variance shares remove DC offset and amplitude, phase, raw length, and regular gap positions; keeps timestamps on irregular long DataFrames | `mean` and `scale` per channel, plus trailing `span` on irregular fits |
| {class}`lazy.time.CrossChannel` | Zero-mean unit-variance cross-correlation and Welch coherence remove per-channel amplitude; regular pairwise features compress `NaN` gaps across jointly finite pairs, while irregular long DataFrames keep timestamps via the discrete correlation function | Per-channel `mean` and `scale` (`channel{c}_mean`, `channel{c}_scale` when `n_channels > 1`), plus trailing `span` on irregular fits |
| {class}`lazy.time.Statistics` | Drops gap positions and phase on regular series; keeps timestamps on irregular long DataFrames | Per-channel `mean`, `std`, `min`, `q25`, `median`, `q75`, `max`, `skewness`, `kurtosis`, `slope`, `autocorrelation` (or `structure_function0..` on irregular fits), `roughness`, `length`, plus trailing `span` on irregular fits |
| {class}`lazy.spectrum.Pretrained` | Linear gap fill, resampling to 512 bins, and standardization remove raw length, mask coverage, and fine spectral resolution | `mean` and `scale` of finite entries ({class}`lazy.Tabularizer` also adds {class}`lazy.spectrum.Statistics` by default via `statistics=True`) |
| {class}`lazy.spectrum.Statistics` | Normalizes regional `bin{i}_mean`/`bin{i}_std` by global `median` and `max(iqr, std)`, and normalizes continuum-subtracted peak/trough heights and prominences by `max(1.4826 * MAD(residual), 0.05 * max(iqr, std))` | Global `valid_frac`, `valid_span`, `mean`, `std`, `median`, `iqr`, `dynamic_range`, `skewness`, `kurtosis`, `log_rms`, `slope`, `curvature`, `roughness` on the original grid |
| {class}`lazy.text.Pretrained` | Unit-norm pooled embedding and token truncation drop exact length, character/word counts, and truncated tail | None automatically (opt in via `statistics="all"` or {class}`lazy.Source` with `statistics=True`) |
| {class}`lazy.text.Statistics` | Drops token order and vocabulary | 8 length and character-class ratios |
| {class}`lazy.text.Hashing` | L2 unit-norm scaling, lowercasing, and hashing drop token order and create hash collisions | `norm` (pre-normalization n-gram vector length) |

{class}`lazy.Tabularizer` also standardizes every source column over the
context before applying `"pca"`, `"pls"`, `"random"`, `"qr"`, `"leverage"`,
`"mlp"`, or a custom PyTorch module reducer. Appended scale columns reduced
inside a wide embedding's PCA can lose variance to embedding dimensions; use a
separate statistics block (see [A block of statistics](#a-block-of-statistics))
or a tabular column to keep them explicit.

## Pretrained encoders

The pretrained encoders need the `encoders` extra, which installs PyTorch,
`torchvision`, Hugging Face `transformers`, `safetensors`, `chronos-forecasting`,
`timm` and `timesfm`:

```console
pip install 'lazy-tfm[encoders]'
```

TiRex needs the `tirex` extra as well, which adds `tirex-ts`. Its code, not
only its weights, is under the NXAI Community License, so neither `encoders`
nor `all` installs it:

```console
pip install 'lazy-tfm[tirex]'
```

`t0-gamma` needs the `tfc-t0` extra (Apache-2.0, included in `all`), which
adds `tfc-t0[torch]`:

```console
pip install 'lazy-tfm[tfc-t0]'
```

Each modality's pretrained encoder runs one of several frozen networks, which
its `model` parameter names, as a backend's `version` does:

```python
lazy.text.Pretrained()  # e5-small-v2
lazy.text.Pretrained(model="gte-modernbert-base")  # a larger network
lazy.image.Pretrained()  # clip-vit-base-patch16, framing="pad"
lazy.Tabularizer(
    {"cutout": lazy.image.Pretrained(model="dinov2-with-registers-small")}
)
```

Each network's weights are pinned to a commit on the Hugging Face Hub
({data}`lazy.encoders.CHECKPOINTS`), and its recipe (pooling, prompt, context)
is pinned in the encoder's class. Installing `lazy` downloads no weights. An
encoder downloads its network on first use, with a {class}`~lazy.LicenseWarning`
that names the network and its licence, and loads it once per process.
{func}`lazy.download_checkpoint` fetches one ahead of time, as for a model, by
modality and network: `lazy.download_checkpoint("text")` for the default,
`lazy.download_checkpoint("image:dinov2-large")` for another. So does the
command `lazy download text image:dinov2-large`, and `lazy models` lists them
all. Every network runs on a CPU, and takes `device` as the models do.

Each network's weights carry their own licence, which the table below names.
As with the models, some licences restrict commercial use: TimesFM-3.0's is
non-commercial, and TiRex's requires a commercial licence from NXAI for a
commercial product of a company with an annual revenue above €100 million.
The first download of such a network asks you to read its licence before use.
The default network of each modality allows commercial use.

```{include} _encoders.md
```

A row depends on its own item alone, up to float rounding: a batch pads its
items to one shape, and the items are batched in order of length. A batch of
texts whose padded tokens would exceed `max_batch_tokens` (4,096 by default for
`Qwen3-Embedding-0.6B` to fit 16 GB GPUs, and 32,768 for all other networks;
pass a positive integer explicitly to override it) is split into passes, so
that a few long texts do not exhaust a GPU's memory. The pretrained encoders
cache their embeddings by default (see [The cache](#the-cache)).

A network of time series or of text reads a bounded part of each item: a
series' last values, from 512 for Chronos-T5 to 16,384 for TimesFM-2.5, or
a text's first tokens, from 256 for all-MiniLM-L6-v2 to 8,192 for
GTE-ModernBERT-base and Qwen3-Embedding-0.6B. An item longer than that is
cut, and its embedding, the mean and the scale of a series included, is of
the part read.

Each `transform` that cuts an item, served by the cache or
not, issues one {class}`~lazy.LazyWarning`, which counts the items cut and
gives the largest share of one that is dropped. The part dropped gets no
attribution in {mod}`lazy.interp`: its gradient is 0 because the network
does not read it, not because it does not matter. To read each item whole,
resample or bin the series, or shorten the texts, to fit, or choose a
network with a longer context.

To count a text's tokens, the encoder loads a
tokenizer of its own, even when the cache serves every embedding, but never
the network: it fetches only the tokenizer's files if they are not cached.
If it cannot load the tokenizer, such as offline without those files, it
returns the embeddings with a warning that it could not count the tokens.

### How the networks were chosen

The networks were chosen from published evaluations of frozen embeddings as
features, and of embeddings fed to tabular foundation models (TFMs). The
default network of images and the networks of text were then measured in
lazy's own pipeline, which predicts a distribution, on the MulTaBench
benchmark. Those of time series were measured on irregular-series classification in
PYRREGULAR (see
[Choosing an encoder for irregular series](#choosing-an-encoder-for-irregular-series)),
on PLAsTiCC (where `Statistics` also scored better than every pretrained
network tried, for both the redshift and the class), and on multi-target
forecasting in fev-bench (see
[Forecasting regular series](#forecasting-regular-series)). Those of spectra were
measured on 5,000 DESI galaxies
([#582](https://github.com/biprateep/lazy-tfm/issues/582)), where
`moment-1-small` pooled by region had a CRPS for the redshift of 0.0029,
against 0.0151 when averaged over the whole spectrum; a PCA of the flux on a
common wavelength grid did better still, at 0.0011.

- **Text.** On tables, a text encoder's rank on the MTEB leaderboard predicts
  its value poorly: on MulTaBench text regression and on STRABLE, TF-IDF
  features match or beat sentence encoders. In lazy's own pipeline on 20
  tables of text from MulTaBench (version 0.7, TabPFN), E5-small-v2 lowered
  the median CRPS by 21.0% against the tabular columns alone, and text hashing
  by 19.3%. The default, E5-small-v2, is the
  text encoder of MulTaBench and of the TabPFN-3.5 report, so results compare
  directly with theirs. BGE-small-en-v1.5 scores higher on MTEB at the same
  size, and GTE-ModernBERT-base is the strongest MTEB model near 150 million
  parameters and reads 8,192 tokens. Qwen3-Embedding-0.6B scores 70.70 on
  MTEB English v2 and 64.33 on MTEB multilingual (the mean over tasks, as its
  card reports), the highest of the models under a billion parameters that
  its card compares. It reads 8,192 tokens, with no instruction, as its card
  embeds a document: an instruction names a task, which an encoder of a
  column does not know.
- **Images.** In the comparison that picked CLIP ViT-B/16 over DINOv2-small
  with registers, both at `framing="crop"`, CLIP gave a lower CRPS on each of
  the four tables of images of MulTaBench it was compared on. The setup: MulTaBench's
  split `10k`, fold 0, at most 5,000 training and 2,000 test rows; TabPFN v3.5
  and TabICL v2 at their defaults; the embeddings reduced by PCA to 120
  columns; seeds 42, 43 and 44; an RTX 5080 GPU. The mean change in CRPS,
  paired by seed:

  | Table | Encoder of its text | TabPFN | TabICL |
  | ----- | ------------------- | -----: | -----: |
  | amazon_bestseller | no text | -18.5% | -19.0% |
  | mango_mass | no text | -15.2% | -12.6% |
  | letterboxd_movies | E5-small-v2 | -5.1% | -5.5% |
  | painting_price | E5-small-v2 | -3.7% | -3.4% |

  CLIP's CRPS was the lower for each of the 24 pairs of table, model and seed,
  by 2.5% to 19.1%. These tables hold photographs, posters and paintings; no
  astronomical images were measured. CLIP has 86 million parameters in the
  vision tower that lazy loads, against DINOv2-small's 22 million, and its
  download, which holds the text tower too, is 0.60 GB against 0.09 GB.

  DINOv2-small with registers matches DINOv3-small, the MulTaBench encoder, on
  ImageNet (87.3 against 87.0 ImageNet-ReaL linear accuracy); DINOv3 requires
  a sign-up to download. SigLIP 2 base is the strongest frozen network of its
  size there. CLIP ViT-B/16 is also the strongest general network in a study
  of galaxy redshifts from images (R² 0.43 on HSC and 0.47 on JWST, against
  0.38 and 0.44 for DINOv3-base).

  A network trained on galaxies does better
  still. Zoobot ConvNeXt-Nano is one: it learned to
  answer every Galaxy Zoo question at once, from 820,000 images of galaxies
  and over 100 million volunteer answers, and is the network that Zoobot's
  authors suggest starting with. It reads the central square of an image, of
  1/1.2 of its shorter side, at 224 by 224 pixels, with values in [0, 1] and
  no other normalization, as Zoobot's own evaluation reads a galaxy.
- **Time series.** On light curves of variable stars from ZTF, Chronos-T5
  embeddings beat Chronos-Bolt's on every classification metric, though
  features made for light curves beat every pretrained network. Chronos-T5
  reads one value per token. Chronos-2 has the best zero-shot forecasts of
  the public pretrained networks on GIFT-Eval and fev-bench, as its card
  reports, and reads the last 8,192 values in patches of 16.

  TimesFM, from Google, is a network of another family, a decoder trained on
  other data: TimesFM-2.5-200M on GIFT-Eval's pretraining set, Wikipedia page
  views, Google Trends and synthetic series, as its card lists. It reads the
  last 16,384 values in patches of 32. TimesFM-2.0-500M, its larger
  predecessor, reads the last 2,048, with the frequency indicator that its
  card recommends for data up to daily ("high frequency"). Both read a
  missing value filled in by linear interpolation, as their own forecasts
  fill it. Their embedding is the mean of their states over the patches that
  hold an observed value, since they have no summary token.

  TimesFM-3.0, the
  newest, ranks first among the foundation models on fev-bench, TIME and
  GIFT-Eval, as its repository reports, and its weights are non-commercial.
  It reads the last 15,360 values, and detrends a series that a line fits
  closely, as its forecast does.

  TiRex, from NXAI, is a recurrent network (an xLSTM) that led GIFT-Eval and
  Chronos-ZS at its release, ahead of TimesFM 2.0 and Chronos-Bolt, as its
  paper reports. It reads the last 2,048 values in patches of 32, and masks
  a missing value. Its embedding is the one its authors measured for
  classifying series: each layer's mean state over the observed patches,
  scaled to unit length, the 12 layers joined and standardized together
  (6,144 columns). On the univariate datasets of the UCR archive, it gave
  TiRex a mean accuracy of 0.80 with a random forest, the highest of the
  forecasting networks they compared (0.79 for TimesFM 2.0, 0.77 for
  Chronos-Bolt), against 0.75 for the last layer alone.

  No general network
  reads observation times or uncertainties, so the encoder reads an irregular
  light curve as evenly sampled after auto-resampling and appends one trailing
  `span` column (`t_max - t_min` across observed entries). By default
  (`pooling="mean"`), it averages observed token states over time (`states + 2`
  columns per channel, including `mean` and `scale`). With `pooling="spatial"`,
  it pools observed tokens into `n_bins` (16) sequence regions and `n_groups`
  (64) channel groups (`1026` columns per channel at defaults).

  `t0-gamma` (from The Forecasting Company, Apache-2.0, installed via the
  `tfc-t0` extra, which `all` includes) is a 256M-parameter decoder patch
  transformer with alternating causal time attention and cross-channel group
  attention. It reads the last 8,192 values in patches of 32 (matching the
  8,192-step training window of the t0 paper), masks missing values without
  filling them, and attends jointly across observed channels of a multi-channel
  item.

  Before upstream's causal scaling (`eps=0.01`, which would erase shape
  on small-amplitude series), lazy divides each non-constant window (maximum
  unequal to minimum among finite values) by its population standard deviation
  in float64 on the CPU without subtracting the mean, and runs the causal
  scaling in float64 on the CPU before converting to float32 for the network
  (keeping missing cells at zero, preserving small variations on large offsets,
  and preventing float32 overflow); a constant window is left unscaled.

  On the
  model card's reported leaderboards,
  `t0-gamma` scores 49.4 skill score on fev-bench, 0.4503 CRPS / 0.658 MASE on
  GIFT-Eval, and 0.534 CRPS / 0.637 MASE on TIME. On a CPU with 6 threads, it
  takes about 18 ms per 512-step series, 140 ms per 4,096-step series, and
  about 0.31 to 0.38 s per 8,192-step series.
- **Spectra.** `lazy.spectrum.Pretrained` runs `moment-1-small` (the default) or
  `mantis-v2` directly in PyTorch from pinned `safetensors` weights. Neither
  model needs extra wrapper packages. Each spectrum has missing values filled
  linearly across gaps, held flat at the endpoints, and resampled to 512
  channels, with `mean` and `scale` appended. By default (`pooling="spatial"`),
  patch tokens are pooled into `n_bins` (16) spectral regions and `n_groups`
  (64) channel groups (`1026` total columns); `pooling="mean"` averages all
  tokens instead (`514` columns for `moment-1-small`, `258` for `mantis-v2`).

Issue [#344](https://github.com/biprateep/lazy-tfm/issues/344) gives the
sources and the figures of the published evaluations, and issue
[#608](https://github.com/biprateep/lazy-tfm/issues/608) the measurements on
MulTaBench.

### Images that are not 8-bit

The image networks read 8-bit RGB. An image of another type, such as a cutout
of fluxes, is stretched band by band first. With $a$ and $b$ the bounds of a
band's values $v$,

$$
x = \frac{v - a}{b - a}, \qquad
u = \min\!\left(1, \max\!\left(0,
    \frac{\operatorname{asinh}(s x)}{\operatorname{asinh}(s)}\right)\right),
$$

and the network reads $255\,u$. This is the stretch that studies of galaxy
images with general networks use, with the softening $s = 20$
(`stretch_softening`) and the bounds at the 1st and 99th percentiles
(`stretch_percentiles=(1, 99)`). `stretch` sets where the percentiles are
taken, and so what the stretch keeps:

| `stretch` | Bounds $a$, $b$ | The network reads | Columns appended by default |
| --------- | --------------- | ----------------- | --------------------------- |
| `"item"` (default) | the percentiles of the image's own band | each image's contrast, but not its brightness or its colour | the bounds `low0`, `low1`, `low2`, `high0`, `high1`, `high2` |
| `"context"` | the percentiles of all the band's pixels in the images that `fit` gets | brightness and colour, on one scale for every image, up to the clip at $b$ | `mean0` to `mean2`, `std0` to `std2`, `clipped0` to `clipped2` |

The appended columns keep what the stretch removes. A Tabularizer that
reduces them with the embedding may keep little of them: on mango_mass,
#669 found a separate source of statistics much better (see
[A block of statistics](#a-block-of-statistics)). They are statistics of
each band of the image before the stretch, one column per band; a grey
image's band is repeated as RGB's three. `append` chooses them, in order,
from:

- `"low"` and `"high"`: the bounds $a$ and $b$. With `"item"`, an image twice
  as bright has twice the bounds, and a redder one a higher ratio of the red
  band's bounds to the others.
- `"mean"` and `"std"`: the mean and the standard deviation of the band's
  pixels.
- `"clipped"`: the fraction of the band's flux above $a$ that lies above $b$,
  $\sum_p \max(v_p - b, 0) / \sum_p \max(v_p - a, 0)$, which the stretch
  saturates. With `"context"`, the cores of compact sources often lie above
  $b$; this column, the mean and the standard deviation carry the brightness
  that the clip removes.

An 8-bit image is not stretched: its bounds are 0 and 255, and nothing is
clipped. With `"context"`, `fit` reads every image and holds its pixels in
memory, and the images that are not 8-bit must all have one number of
bands. After
`fit`, `bounds_` holds the bounds and `clipped_` the fraction of each band's
flux in those images that the stretch saturates. Several single-band columns
of one object, each with an encoder of its own, keep the ratios between them
under either stretch: through the bounds with `"item"`, and through a fixed
scale per column with `"context"`. When fluxes span orders of magnitude, use `"item"` to keep faint contrast.
When shared brightness or colour across images carries signal, use `"context"`.

```python
encoder = lazy.image.Pretrained(
    stretch="context", stretch_percentiles=(1, 99.9)
)
encoder.fit(images).clipped_  # the fraction of each band's flux saturated
```

### Images that are not RGB

The networks read RGB, and `bands` sets how an image's bands reach them:

| `bands` | An image of 3 bands | An image of 1 band | Any other band count |
| ------- | ------------------- | ------------------ | -------------------- |
| `"auto"` (default) | read as RGB | embedded as grey | each band embedded alone, with a warning |
| `"each"` | each band embedded alone | embedded as grey | each band embedded alone |
| `"rgb"` | read as RGB | refused | refused |

A band embedded alone is a grey image, which the network reads as RGB of
that band repeated. The embeddings of an image's bands are joined in band
order, so a cutout of 4 bands gives 4 times the network's columns, named
`band0_0`, `band0_1`, ... `band3_<width - 1>`, and its appended statistics
one column per band. A grey image, of one band, is so read as RGB of its
band. Each band is stretched on its own, as above, and has its own
gradient: an attribution of a band's embedding reaches that band alone.

Under `"auto"`, `transform` warns once per call when some images have
neither one nor three bands, and names `bands`: setting it, to either value,
silences the warning. lazy never chooses which bands become red, green and blue. To read
a cutout of 5 bands as colour, build a 3-band image from the bands you
choose, in the order red, green, blue, and pass `bands="rgb"` to refuse any
other.

```python
encoder = lazy.image.Pretrained(bands="each")  # griz: 4 embeddings per image
```

Every image of a column gives one number of columns: images of one band and
of 3 read as RGB give the network's width, and may share a column; any other
number must be that of the first image that `fit` gets.

### How a network reads an image

lazy prepares the square of pixels that a network reads in torch, with the
settings of the processor saved with its weights, pinned in each network's
recipe ({class}`lazy.image.Pretrained`'s `recipes`). A recipe resizes an
image for its shorter side to have a set number of pixels and cuts the central
square, as DINOv2's and CLIP's processors do; resizes the whole image, as
SigLIP 2's does; or resizes the central square of a set share of the shorter
side, as Zoobot's preprocessing does. Its filter is bilinear or bicubic.

That is `framing="crop"`, which cuts the edges of an image that is not
square. By default, lazy uses `framing="pad"` for every network (including
Zoobot, which pads with mid-grey `0.5`, because it has no normalization),
keeping the whole image: it resizes the longer side to the network's square,
224 pixels, keeps the aspect ratio, and pads the shorter side evenly on both
ends with the network's mean colour, which normalizes to 0.

`framing="native"` pads nothing: it resizes the shorter side to 224 pixels
(less if the longer side would then pass 896 pixels, four squares) and each
side to the nearest multiple of the network's patch (14 pixels for DINOv2, 16
for SigLIP 2 and CLIP, 32 for Zoobot's total stride), and the network reads
that size with its position embeddings interpolated. A network trained on
squares may read other sizes less well, so compare the framings on your own
data.

On the 16 cached MulTaBench regression tables (fold 0, TabPFN v3.5, E5-small-v2
text encoder, PCA to 120 columns, RTX 5080), the framing effect differs
between DINOv2-small with registers and CLIP ViT-B/16:

| Network | Comparison | CRPS (W / T / L) | NLL (W / T / L) | RMSE (W / T / L) | Warm time (s) |
| --- | --- | :---: | :---: | :---: | :---: |
| DINOv2-small w/ reg | `"pad"` vs `"crop"` | `13 / 0 / 3` | `13 / 0 / 3` | `11 / 0 / 5` | `493.0` (`pad`) vs `545.1` (`native`) |
| DINOv2-small w/ reg | `"native"` vs `"pad"` | `9 / 2 / 5` | `10 / 2 / 4` | `8 / 2 / 6` | `+10.6%` (`native` vs `pad`) |
| CLIP ViT-B/16 | `"pad"` vs `"crop"` | `4 / 2 / 10` | `7 / 2 / 7` | `6 / 2 / 8` | `469.8` (`pad`) vs `474.9` (`crop`) |

On CLIP ViT-B/16, `"pad"` trades a small loss against `"crop"` (mean rank
`1.69` vs `1.31` CRPS; median `+0.20%`, mean `+1.05%`), with the largest
losses on `khaadi_clothes` (`+8.48%` CRPS, `+27.23%` RMSE),
`amazon_bestseller` (`+3.76%`), `painting_price` (`+2.17%`), `mango_mass`
(`+1.72%`), and `goias_houses` (`+1.63%`); `dvm_car` and `hnm_fashion` tie
exactly, and `pad` wins on `mkphoto_bots` (`-1.36%`), `kamernet_size`
(`-0.72%`), `letterboxd_movies` (`-0.22%`), and `watch_tier` (`-0.14%`).

Cross-checking the two networks on the same 16 tables at fold 0 by CRPS, CLIP
ViT-B/16 stays the default: at `"pad"`, CLIP beats DINOv2-small with
registers on 12 of 16 tables (DINOv2 wins on `khaadi_clothes`, `mango_mass`,
`watch_tier`, and `hnm_fashion`), and CLIP at `"crop"` beats DINOv2 at `"pad"`
on 11 of 16 tables. `framing="pad"` is the single default across every network
for simplicity; pass `framing="crop"` to cut the central square, as the
network's own preprocessing does:

```python
lazy.image.Pretrained(framing="crop")
```

Each axis is resampled with the weights of Pillow's resampling. The span
$[a, b)$ of an axis of $n$ pixels becomes $m$ pixels of width
$s = (b - a) / m$, centred at $c_i = a + (i + \tfrac12) s$, and

$$
y_i = \frac{\sum_{j=0}^{n-1} K\big((j + \tfrac12 - c_i) / \max(s, 1)\big)
    \, x_j}{\sum_{j=0}^{n-1} K\big((j + \tfrac12 - c_i) / \max(s, 1)\big)},
$$

where $K$ is the bilinear (triangle) or the bicubic kernel, so that the kernel
widens and smooths as it shrinks an image. The rows are resampled, then the
columns, each pass clipped to $[0, 255]$, as Pillow clips it. Unlike Pillow,
lazy does not round the values to 8 bits between the passes. Last, the values
are divided by 255 and normalized by the processor's mean and standard
deviation of each channel. Each step is differentiable, so a gradient method
of {doc}`interpretability` reaches each pixel of an 8-bit image. For an image
that is not 8-bit, it reaches the raw values, such as fluxes, through the
stretch.

By default (`layer="last"`), {class}`lazy.image.Pretrained` returns the final
embedding. Set `layer="mid"` for the middle block, or `layer="concat_mid_last"`
to join both.

### Rotated and flipped views

The networks are not invariant to a rotation or a flip of an image.
{class}`lazy.augment.Dihedral` shows a network one of the eight views of a
square, and an ensemble of pipelines with seeds of their own averages the
predictions over them; {doc}`augmentation` shows how.

### Citing

If you use a pretrained encoder, cite its network as well as lazy:

- E5: Wang, L., et al. (2022). Text Embeddings by Weakly-Supervised
  Contrastive Pre-training. arXiv:2212.03533.
- BGE: Xiao, S., et al. (2024). C-Pack: Packed Resources for General Chinese
  Embeddings. SIGIR.
- all-MiniLM-L6-v2: Wang, W., et al. (2020). MiniLM. NeurIPS. Reimers, N.,
  and Gurevych, I. (2019). Sentence-BERT. EMNLP.
- GTE-ModernBERT: Li, Z., et al. (2023). Towards General Text Embeddings with
  Multi-stage Contrastive Learning. arXiv:2308.03281.
- Qwen3-Embedding: Zhang, Y., et al. (2025). Qwen3 Embedding: Advancing Text
  Embedding and Reranking Through Foundation Models. arXiv:2506.05176.
- DINOv2: Oquab, M., et al. (2024). DINOv2: Learning Robust Visual Features
  without Supervision. TMLR. Darcet, T., et al. (2024). Vision Transformers
  Need Registers. ICLR.
- SigLIP 2: Tschannen, M., et al. (2025). SigLIP 2. arXiv:2502.14786.
- CLIP: Radford, A., et al. (2021). Learning Transferable Visual Models From
  Natural Language Supervision. ICML.
- Zoobot: Walmsley, M., et al. (2023). Zoobot: Adaptable Deep Learning Models
  for Galaxy Morphology. JOSS, 8(85), 5312. Walmsley, M., et al. (2024).
  Scaling Laws for Galaxy Images. arXiv:2404.02973.
- Chronos: Ansari, A. F., et al. (2024). Chronos: Learning the Language of
  Time Series. TMLR.
- Chronos-2: Ansari, A. F., et al. (2025). Chronos-2: From Univariate to
  Universal Forecasting. arXiv:2510.15821.
- TimesFM: Das, A., Kong, W., Sen, R., and Zhou, Y. (2024). A Decoder-only
  Foundation Model for Time-series Forecasting. ICML.
- TiRex: Auer, A., et al. (2025). TiRex: Zero-Shot Forecasting Across Long
  and Short Horizons with Enhanced In-Context Learning. NeurIPS. Auer, A.,
  et al. (2025). Pre-trained Forecasting Models: Strong Zero-Shot Feature
  Extractors for Time Series Classification. arXiv:2510.26777. TiRex's
  licence asks a product that uses it to display "Built with technology
  from NXAI".
- t0: Meyer, L., et al. (2026). t0: A Time-Series Foundation Model for
  Forecasting with Context. arXiv:2609.24559 (presents t0-alpha and t0-beta;
  cited for t0-gamma per its model card).
- MOMENT: Goswami, M., et al. (2024). MOMENT: A Family of Open Time-series
  Foundation Models. ICML.
- MantisV2: Feofanov, V., et al. (2026). MantisV2: Closing the Zero-Shot Gap in
  Time Series Classification with Synthetic Data and Test-Time Strategies.
  arXiv:2602.17868.

## The Tabularizer

{class}`lazy.Tabularizer` takes a map from a column to its encoder:

- a modality, `"image"`, `"spectrum"`, `"text"` or `"time"`, for the default
  encoder of that modality ({data}`lazy.encoders.DEFAULT_ENCODERS`);
- the name of an encoder, such as `"time_power_spectrum"`;
- an encoder, such as `lazy.text.Hashing(n_features=32)`.

An embedding can have many columns, such as the 192 of `image_pixels`, and a
table can have several columns of items. The Tabularizer gives its output one
budget of `n_columns` columns (default 120), whatever the number of columns of
items, so that the model's width does not grow with them.

The budget is shared by the *sources*: each embedding, each block of
statistics, and *the table*, the other columns as `remainder` gives them
([The default workflow](#the-default-workflow) lists them). Let source $k$
have the columns
$e_k \in \mathbb{R}^{w_k}$ of a row. Each column $j$ of each source is
standardized with its mean $\mu_{kj}$ and standard deviation $\sigma_{kj}$
over the context, $z_k = (e_k - \mu_k) / \sigma_k$.

Source $k$ is computed
in a precision of machine epsilon $\epsilon_k$: float32's, $2^{-23}$, for the
pretrained encoders, whose networks compute in float32, and float64's,
$2^{-52}$, for the classical encoders and the table. A column whose
values in the context are all equal is constant, as is one with
$\sigma_{kj} \le 10\,\epsilon_k |\mu_{kj}|$, up to rounding; either
gets $\sigma_{kj} = 1$. Each source then gets
principal components of its own: component $i$ of source $k$ has the loadings
$c_{ki}$ and explains the variance $\lambda_{ki}$ of $z_k$ in the context.

All the components of all the sources are ranked together by their weighted
variance,

$$
s_{ki} = f_k^2\,\lambda_{ki}, \qquad f_k^2 = \frac{v_k}{m_k},
$$

where $m_k$ is the number of columns of $e_k$ that vary in the context, so
that source $k$ counts for a total variance of $v_k$. The $n$ components with
the largest $s_{ki}$ are kept (`n_columns`), after the first component of
every source, which is always kept if there is room. The output column of a
kept component is its score, $h_{ki} = c_{ki}^\top z_k$. `weights` sets
$v_k$:

| `weights` | $v_k$ | Effect |
|---|---|---|
| `"equal"` (default) | 1 | Every source counts the same, whatever its width. |
| `None` | $m_k$ | Every standardized column counts the same, so a wider source takes more of the budget. |
| a list | its entry $k$ | Each source counts as given: one entry per column of items, in the order of `columns`, then one for the table. |

Each reduced column of an embedding belongs to one column of items, and is
named after it, as `notes__pc0`. So a missing item (every column of its block
`NaN`) is `NaN` in its own columns alone: the model reads those as missing, and
the row keeps what its other items say. A completely missing item is left out
of the fit of its embedding.

When only some columns of an item block are `NaN`
(for example, a multi-channel time series with one unobserved channel),
`"pca"`, `"pls"`, `"random"`, and `"mlp"` impute only those missing cells to
`0` (their column mean) after per-column standardization while keeping the
item's defined cells. With `"corr"`, `"qr"`, and `"leverage"`, the selected
columns pass through as they are, so a missing cell stays `NaN` in the output
for the model to read as missing. Scaling, `"pls"` (per fold), and `"corr"` fit
each column on its present entries, `"qr"` and `"leverage"` select from the
standardized block with missing cells set to `0`, and stage explanations
(`lazy.interp.explain(..., at=...)`) apply the same rule.

A source keeps only the components that its $n_k$ rows in the context span.
These are at most $n_k - 1$, and only those whose singular value
$\sqrt{(n_k - 1)\lambda_{ki}}$ exceeds

$$
\sqrt{(n_k - 1)\lambda_{k1}}\;w_k\;\epsilon_k,
$$

the threshold of {func}`numpy.linalg.matrix_rank` at that precision, with
the width $w_k$ in place of $\max(n_k, w_k)$: with $n_k$, a large context
would drop real directions, such as those of a float32 embedding below
about $10^{-4}$ of the leading variance at 100,000 rows. A
component below it holds only rounding, as would a column constant up to
rounding if it were scaled to unit variance. A model that ranks its inputs,
such as TabPFN v3.5, would read that rounding as signal. When the sources
have fewer components in all than `n_columns`, they keep them all, and fewer
columns, with a warning. With `noise_floor=True`, an embedding reduced by
PCA also leaves out its components below the noise of its width and rows
([The noise floor](#the-noise-floor)).

A table that a projection reduces, as with `table="reduce"`, gives columns
named `table__pc0` onwards, so a column of items named `table` is refused at
`fit` when the table is reduced. Each mixes the table's columns, so no output
column is one tabular column's alone.

A column of the table that is not numeric, such as a category, joins the table
through `categorical_encoder`: by default
{class}`~sklearn.preprocessing.OneHotEncoder`, fitted per column, which
groups the categories of less than 1% of the rows, and unseen ones, as one.
A category of `k` columns would weigh `k` times a numeric column once each
is standardized, so each of its columns is then scaled by $1/\sqrt{k-1}$,
and the category counts as one column. `categorical_encoder` takes any other
encoder, such as {class}`~sklearn.preprocessing.OrdinalEncoder`, of which a
copy is fitted per column; a transformer given as `remainder` encodes the
columns before they reach the table.

A column of the table is standardized with the mean and standard deviation
of its finite values in the context, a constant column or one with no finite
value with a standard deviation of 1. A missing or infinite value is read as
its column's mean, 0 once standardized, in the fit and at prediction.
`remainder="drop"` leaves no table.

The price of components that belong to one source is that a direction which
two sources share takes a column in each.

The standardization and the components are fitted on the rows given to
`fit`, the context, as the model is. Sources with no more than `n_columns`
columns between them pass unchanged: the embeddings with their encoders'
names, and the table's columns as `remainder` gives them, named
`remainder__<column>`, each keeping its type: a category reaches the model
as a category, for its own handling of them. `n_columns=None` keeps every
column of every source likewise.

`table="keep"` is a shortcut that takes the table out of the budget: it is
`table=lazy.Source(columns=None)`, described in
[Sources](#sources-budgets-methods-and-weights) below. The
embeddings alone are the sources, and share the `n_columns` columns as above;
a list of `weights` still ends with an entry for the table, which is then
ignored. The table's columns follow the reduced columns unchanged, as
`remainder` gives them and named `remainder__<column>`, each keeping its
type: a category reaches the model as a category, and a missing value as
`NaN`, as they would without a Tabularizer. The model's width is then at most
`n_columns` and the table's columns, so a wide table makes a wide context.

`table="reduce"` makes the table a source that `reducer` projects. On two of
MulTaBench's tables with images, texts and a table (fold 0, 5,000 training and
2,000 test rows, seeds 42 to 44, the default encoders, `n_columns=120`, an RTX
5080), `table="keep"` lowered the CRPS against `table="reduce"` on every seed:
by 4.5% to 8.8% with TabPFN v3.5 and 3.1%
to 5.8% with TabICL v2 on painting_price, whose table has 245 columns, and by
1.3% to 2.6% with either on letterboxd_movies, whose table has 23.

The budget only shrinks: sources with fewer columns than it are never
widened. The default, 120, is not yet measured on full data. The published
pipelines (MulTaBench, TabPFN's own text features, STRABLE) keep 30
components for one column of items; STRABLE measured 15 as worse than 30, and
60 or 120 as no better and slower, for one column. A pilot on a CPU, on ten of
MulTaBench's text tables at 512 training rows with TabPFN v3.5-fast, found
budgets of 30, 60 and 120 within 1% of each other in median CRPS, and 300
much worse on one table. These measurements predate the table's share of the
budget, when the tabular columns passed unreduced beside it.

The output is a DataFrame with the index of the input, and its columns carry
the names of `get_feature_names_out`, such as `notes__pc0` for a reduced
column or `remainder__price` for a column of the table that is selected raw,
so the model after it knows each column by name. The reduced columns are
float64. A search tunes the Tabularizer as any step, for example over
`tabularizer__n_columns`.

For another reduction, or a search over an encoder's own parameters, build a
{class}`~sklearn.compose.ColumnTransformer` of encoders and any other steps:
an encoder is a scikit-learn transformer on its own, and
{func}`~lazy.encoders.get_encoder` builds the default encoder of a modality,
as in `get_encoder("text")`.

### The default workflow

`lazy.Tabularizer(columns)` turns a table with columns of items into at most
`n_columns` columns (120 by default). This section says what it does by
default, and which setting changes each part; the sections around it give the
equations.

**Sources.** The budget of `n_columns` columns is shared among the
*sources*:

- the embedding of each column of items, by the column's encoder;
- the block of statistics of each column of images ({class}`lazy.image.Statistics`)
  and spectra ({class}`lazy.spectrum.Statistics`), beside its embedding (see
  [A block of statistics](#a-block-of-statistics));
- the table: the other columns, as `remainder` gives them.

A column of text or of time series has no block by default unless its `Source`,
`Tabularizer(statistics="all")`, or an explicit modality-matched `statistics`
setting asks for one. Columns already using `"image_statistics"` or
`"spectrum_statistics"` never receive a duplicate block. The block reads each
image as a file, a Pillow image or an array of shape (height, width) or (height,
width, channels); a column of other items, such as arrays with the channels
first, raises a `ValueError` at `fit` unless its block is off.

**Settings.** Each source has four settings, which a {class}`lazy.Source`
sets (see [Sources](#sources-budgets-methods-and-weights)). Their defaults:

| Setting | What it sets | Embedding | Block of statistics | Table |
|---|---|---|---|---|
| `method` | how the source is cut to its share | `reducer`, `"pca"` | `reducer`, `"pca"` | `"corr"` |
| `columns` | its budget: `"share"`, a share of `n_columns`; an integer, a budget of its own; `None`, the source unchanged outside `n_columns` | `"share"` | `"share"` | `"share"` |
| `weight` | its claim on the shared budget, its total variance | its column's entry of `weights` | its column's `Source`'s `weight` if set, else its column's entry of `weights` | its entry of `weights`, the last |
| `statistics` | a block of statistics beside the embedding | the Tabularizer's `statistics`: `True` for images and spectra, `"all"` for every registered modality, or `False` | none | none |

With `weights="equal"`, the default, every source's total variance is 1,
whatever its width.

**Methods.** A method comes from one of three families:

- **Project** makes new columns that mix the source's own: `"pca"`, the
  principal components; `"pls"`, the partial least squares directions, which
  read the targets; and `"random"`, random directions.
- **Select** keeps some of the source's own columns, raw. `"corr"` keeps
  those most associated with the ranks of the targets: by Spearman's test for
  a number, and by the Kruskal-Wallis test for a category of the table, whose
  statistic is $(n - 1)\,\eta^2$ with $\eta^2$ the correlation ratio of the
  ranks. Targets that are classes, given as strings, booleans or a pandas
  categorical, are read as classes: a number by the Kruskal-Wallis test of
  its ranks over the classes, a category by the chi-squared test of
  independence. Integers are numbers; pass classes of integers as a
  categorical, `pd.Series(y, dtype="category")`. `"qr"` and `"leverage"` keep the columns that span the source best,
  without the targets.
- **Pass** (`columns=None`) leaves the source unchanged, outside
  `n_columns`.

Selection suits the table, whose columns mean something alone; projection
suits an embedding, whose columns do not. `table` takes a `Source` or a
shortcut for one:

| Shortcut | Source | The table |
|---|---|---|
| `"corr"` (the default) | `Source(method="corr")` | selected by its association with the targets |
| `"reduce"` | `Source()` | projected by `reducer` |
| `"pca"`, `"pls"`, `"random"`, `"qr"`, `"leverage"` | `Source(method=...)` | cut by that method |
| `"keep"` | `Source(columns=None)` | passed unchanged, outside `n_columns` |

**Steps.** The Tabularizer fits the sources step by step:

1. **Encode** each column of items with its encoder. A column of images or
   spectra is also read by the statistics encoder of its block. Both read
   the items after the column's augmentations.
2. **Weight** each source: standardize each of its columns over the context,
   and scale the source to its total variance, 1 for every source with
   `weights="equal"`, whatever its width. A source's own `weight` replaces its
   entry of `weights`, so `weights=[1, 1, 1]` beside
   `"poster": lazy.Source("image", weight=3)` weighs the poster's embedding
   3. A weight of 0 ranks every component of the source, its first included,
   after every other source's. A weight only ranks components within the
   shared budget, so a `Source` with a budget of its own, or `columns=None`,
   refuses one.
3. **Allocate** the budget.
   - When the sources fit in `n_columns` together, each passes unchanged.
   - Otherwise the sources with a budget of their own take it first: an
     integer `columns` takes that many columns of `n_columns`, or the
     source's width if it is narrower, and `None` takes none, as it is
     outside the budget.
   - The other sources share what is left. Their weighted principal
     components are ranked together, and the top ones kept, at least the
     first of each source if there is room. A source's share $k$ is how many
     of its components are kept. A selection takes its share from its
     principal components' variance, so it counts as `"pca"` here.
   - When every source that shares is of one method, its components are
     ranked by that method's own score: the weighted variance for `"pca"`,
     the weighted gain out of fold for `"pls"`, and the weight by highest
     averages for `"random"`. When they are of
     several methods, as `reducer="pls"` beside `table="corr"`, every source
     is ranked by its principal components' variance, so that the scores
     share one unit, and each share is then cut by the source's own method.
     `"pls"` may keep fewer columns than its share; the rest go to no other
     source, and a warning says so.
   - By default every source counts as `"pca"`, so the shares follow the
     weighted variance of each source's principal components.
4. **Reduce** each source to $k$ columns by its method: by default, an
   embedding or a block to its first $k$ principal components, and the table
   to the $k$ columns of the smallest p-values by `"corr"`. A selected source
   whose $k$ covers its columns, the table's counted as `remainder` gives them
   before `categorical_encoder` widens a category, passes whole. The columns
   of its share that it does not use return to the sources still sharing,
   which are ranked again, until no selected source covers its columns. A
   projection whose $k$ covers its width keeps every component.
5. **Output** the reduced columns first, then the sources that pass whole,
   then the table's columns that pass or are selected. Selected columns keep
   the names they pass with, `remainder__<column>` for the table and the
   encoder's for an embedding, in the source's order. `origins_` says which
   source each output column comes from, `methods_` the method and $k$ of
   each source, `selected_` the columns that each selection keeps, from
   the first chosen, and `schema_` the resolved input columns and traced
   outputs.

`"corr"` reads the targets, which a pipeline gives the Tabularizer. In a
{class}`~lazy.pipeline.LazyPipeline`, the final model's task is resolved before
preprocessing so numeric targets passed as text or booleans under regression
reach `"corr"` and `"pls"` as numbers, while class targets (including integer
labels under `task="classification"`) reach `"corr"` as classes. A `fit`
without them, outside a pipeline, reduces those sources by `"pca"` instead,
with a warning that names `table='corr'` and the ways out: pass `y`, or set
`table="reduce"`.

With `reducer="mlp"`, the trained reducer reads every source whole, the table
included, whether the default selects some of its columns or all of them, and
the defaults above set its floor: the default reduction it must beat, whose
width its output takes. Only a source passed by `columns=None`, as with
`table="keep"`, goes beside the network (see {doc}`adapter`). A torch module
as `reducer` has no floor, so it takes `table="reduce"` or `table="keep"`.

**Changing it.** Each part has a setting:

```python
columns = {"poster": "image", "synopsis": "text"}

# Every source projected by PCA, with no block of statistics.
lazy.Tabularizer(columns, table="reduce", statistics=False)

# The table's columns unchanged, outside the budget.
lazy.Tabularizer(columns, table="keep")

# No block for any column of images, or none for one column.
lazy.Tabularizer(columns, statistics=False)
lazy.Tabularizer(
    {"poster": lazy.Source("image", statistics=False), "synopsis": "text"}
)

# A block for a column of text too.
lazy.Tabularizer(
    {"poster": "image", "synopsis": lazy.Source("text", statistics=True)}
)

# The poster's block selected by "corr", with 10 columns of its own.
lazy.Tabularizer(
    {
        "poster": lazy.Source(
            "image", statistics=lazy.Source(method="corr", columns=10)
        ),
        "synopsis": "text",
    }
)

# The embeddings and the block by partial least squares; the table by "corr".
lazy.Tabularizer(columns, reducer="pls")

# The poster with 30 columns of its own, and the table weighing 2.
lazy.Tabularizer(
    {"poster": lazy.Source("image", columns=30), "synopsis": "text"},
    table=lazy.Source(method="corr", weight=2.0),
)

# Only the principal components above the noise floor.
lazy.Tabularizer(columns, noise_floor=True)
```

**Evidence.** [#685](https://github.com/biprateep/lazy-tfm/issues/685)
chose the defaults on 8 of MulTaBench's regression tables: fold 0, at most
5,000 training and 2,000 test rows, seeds 42 to 44, TabPFN v3.5 and TabICL v2,
CLIP ViT-B/16 and E5-small-v2, `n_columns=120` and equal weights. Against
`table="reduce", statistics=False`, the change in mean CRPS, averaged over the
16 pairs of a table and a model, was:

| Setting | Change |
|---|---|
| `table="corr"` | -1.3% |
| `statistics=True` | -4.5% |
| both, the block selected by `"corr"` | -5.3% |

On the 4 tables with images, over their 8 pairs, both settings with the block
selected by `"corr"` lowered it by 10.4%, and with the block reduced by PCA,
the default, by 11.1%. The block reduced by PCA did better than the block
selected by `"corr"` by 0.8% on average, and in 18 of 24 paired runs.

- **The block** had its largest effect on mango_mass, -31% to -39%; on the
  other tables with images it changed the CRPS by at most 0.4%.
- **`"corr"`** gained most on painting_price, -9.0% with TabPFN and -6.0%
  with TabICL. Its one loss beyond 1% was on wine_vivino_spain with TabICL,
  +1.6%, where `table="keep"` was +1.6% too: the loss comes from the table's
  raw columns rather than from the selection.
- **No setting was best everywhere.** On mango_mass with TabPFN, the block
  beside `table="reduce"` was 3 percentage points better than the
  default.

### The noise floor

On a small context, most of a wide embedding's principal components are
noise, yet each is ranked against the table's. At 200 rows of galaxies, a
512-column CLIP embedding took 94 to 96 of the 120 columns on three splits,
and `"corr"` kept 11 of the 13 columns of photometry
([#696](https://github.com/biprateep/lazy-tfm/issues/696)).
`noise_floor=True`, off by default, cuts each embedding's components at an
edge that the Marchenko-Pastur law sets for white noise of its width and
rows. It is a heuristic for sharing the budget of a small context, not a
test against noise (see *What the edge is* below).

For $m_k$ independent columns over $n_k$ rows, the eigenvalues of their
sample correlation matrix fill, as both grow, the Marchenko-Pastur interval,
whose upper edge is

$$
\lambda_{+,k} = \left(1 + \sqrt{\frac{m_k}{n_k - 1}}\right)^2,
$$

with the $n_k - 1$ degrees of freedom that the rows keep once centred. It is
6.8 for 512 columns at 200 rows, 2.9 at 1,000 and 1.5 at 10,000. Component
$i$ of source $k$ is kept only if

$$
\frac{\lambda_{ki}}{\bar\sigma_k^2} > \lambda_{+,k}, \qquad
\bar\sigma_k^2 = \frac{1}{m_k} \sum_j \operatorname{var}(z_{kj}),
$$

the variance it explains in units of the mean variance of the source's
columns that vary, which makes it an eigenvalue of their correlation matrix;
the first is always kept. A source of fewer than 2 rows, or with no column
that varies, keeps every component. The components below the edge leave the
ranking, so their columns go to the other sources that share the budget: a
selected table whose share then covers its columns passes whole. When the
sources have fewer components above the floor than the budget, they keep
them all, and fewer columns. That shortfall does not warn, as it is what the
floor is for: `noise_floor_` gives, for each embedding the floor cut, the
number of its components above its edge and the edge, and `methods_` the
columns it kept. A budget that its sources would leave short without the
floor, from too few rows or linearly dependent columns, still warns.

#### What the edge is

The edge would separate signal from noise if a source were a few strong
directions over white noise whose variance is the columns' mean. Neither
holds for real embeddings:

- **The edge's unit is the mean variance, not the noise's.** When a few
  directions carry much of the variance, the noise's own variance is
  smaller, so the edge is too high and cuts real directions. With 200 rows
  of 512 columns, one dominant direction and a weaker one whose eigenvalue,
  6.6 in units of the mean variance, is twice the noise's largest, 3.3, the
  edge of 6.8 cuts the weaker one.
- **An embedding's spectrum has no bulk of noise.** CLIP's eigenvalues on
  the MMU galaxies fall smoothly, as about $i^{-1.5}$, so the number of
  components above an edge depends on how the noise variance is estimated,
  not on a gap between signal and noise. At 200 rows the mean variance keeps
  12 components, the median of the spectrum against the Marchenko-Pastur
  median 57, and an estimate of the noise renewed after each component kept
  every one, 199.
- **The components it cuts are reproducible.** On two disjoint sets of 200
  galaxies, CLIP's 50th component lies 66% in the other set's first 100,
  against 19% by chance, though the floor keeps only the first 12.

So the floor gives a small context fewer of an embedding's weak directions,
and the other sources the columns freed. Whether that helps is a question
of the model and the table, not of noise.

#### When to use it

Try it when a small context shares the budget between a wide embedding and
narrower sources that carry the signal. On eight MulTaBench regression
tables, scored by TabPFN on one split, `noise_floor=True` changed the CRPS
on 256 training rows by:

- **Better** on four tables, over four fits each: mango_mass by 8.9%,
  wine_vivino_spain by 6.0%, letterboxd_movies by 5.1% and
  chocolate_bar_ratings by 1.8%. Each change is beyond twice its standard
  error.
- **Worse** on amazon_bestseller, by 5.1% over four fits, where it cut the
  embedding of the product photo from 103 columns to 18. Its weak
  directions carry information that the other sources do not.
- **Within 1%** on the other three, in a single fit each.

On the full training sets, five of the eight tables were unchanged: their
sources fit the budget, or the floor cut nothing they would keep.
mango_mass, with 364 rows, improved by 15%. The floor helped in two ways:

- **mango_mass and letterboxd_movies:** the columns it freed went to
  narrower sources, the image statistics and the table.
- **wine_vivino_spain and chocolate_bar_ratings:** the tables already passed
  whole, so the floor only made the output narrower, from 120 columns to 47
  and 66. The model's context had fewer weak directions of text embeddings.

Neither shows that the columns cut were noise. amazon_bestseller lost with
the same kind of cut, so the floor is off by default. When wide embeddings
(512 or more columns) overwhelm narrower sources on small contexts, try
`noise_floor=True`. When weak embedding directions carry signal, leave it
`False`.

The floor applies only to the embeddings of the columns of items that share
the budget and are reduced by `"pca"`, a `"pls"` that falls back to PCA
included, and so to the default reduction of `reducer="mlp"` and its
network's width. Every other source is ranked as without it:

- **The table**, under any `table`: selected, as by the default `"corr"`,
  reduced by `"pca"` or `table="reduce"`, or by PCA when `"corr"` gets no
  targets. Its columns are made by hand, narrow and often correlated, such
  as photometry, so it has few components above its edge though each column
  is informative: the floor would cut it by its own correlations. So the
  table never loses columns to the noise of an embedding, and keeps its own
  share. A one-hot category or a missing value read as its column's mean
  would also make its variances other than a correlation matrix's.
- **A block of statistics**, columns made by hand likewise.
- **A source with a budget of its own** (`columns=k`): no other source
  could take the columns that the floor would free.
- **`"pls"`** keeps only the directions whose cross-validated $Q^2$ is above
  0, its own test against noise.
- **`"random"`** draws its directions, so they have no spectrum to cut.

The floor acts only when the sources overflow the budget: sources that fit
in `n_columns` together, or `n_columns=None`, pass whole, as without it. So
the output can jump at the budget: an embedding of 60 columns of noise
passes whole with `n_columns=60`, and is cut to its first component with
`n_columns=59`.

### Sources: budgets, methods and weights

Each source, the embedding of a column of items, a block of statistics or
the table, can be given its own settings with {class}`lazy.Source`. A value of `columns` is a
`Source` or, for every default, the bare encoder; `table` is a `Source` or a
shortcut for one:

```python
lazy.Tabularizer(
    {
        "poster": lazy.Source("image", method="pca", columns=30),
        "synopsis": "text",  # every default
    },
    table=lazy.Source(method="corr"),  # or the shortcut table="corr"
    n_columns=120,
)
```

A `Source` has the four settings that [The default
workflow](#the-default-workflow) lists, with each source's default.

The methods of each family, in detail:

- **Project** makes new columns that mix the source's: `"pca"`, `"pls"` and
  `"random"`, as `reducer` makes them (see
  [Partial least squares and random directions](#partial-least-squares-and-random-directions)).
- **Select** keeps some of the source's own columns, raw, as `table="keep"`
  passes them. A category of the table counts as one column: it is selected
  whole, and reaches the model as a category.
  - `"corr"` keeps the columns whose association with the ranks of the
    targets given to `fit` has the smallest p-value, so that columns of any
    number of values compare on one scale. For a number of Spearman
    correlation $\rho$ over $n$ rows, it is the two-sided p-value of
    $t = \rho \sqrt{(n - 2) / (1 - \rho^2)}$ under Student's $t$ with
    $n - 2$ degrees of freedom, as `scipy.stats.spearmanr` gives it. For a
    category of $g$ values, it is the p-value of the Kruskal-Wallis test of
    the targets' ranks over its values, $H = (n - 1)\,\eta^2$ with
    $\eta^2$ the share of the ranks' variance between its values (corrected
    for ties), under $\chi^2$ with $g - 1$ degrees of freedom, as `scipy.stats.kruskal` gives it.

    For targets that are classes, $c$ of them, a number takes the p-value of
    the Kruskal-Wallis test of its own ranks over the classes, under
    $\chi^2$ with $c - 1$ degrees of freedom, and a category the p-value of
    Pearson's $\chi^2$ test of independence of its values and the classes,
    under $\chi^2$ with $(g - 1)(c - 1)$, as
    `scipy.stats.chi2_contingency(..., correction=False)` gives it. The log of each
    is ranked, so that a p-value below the smallest float64 still ranks: a
    continued fraction for the incomplete beta or gamma function gives it
    where scipy's log rounds to $-\infty$. Ties go in the columns' order,
    and a column that standardizing reads as constant comes last.

    A
    category of two values has $H = (n - 1)\rho^2$ of its 0/1 column, under
    $\chi^2$ with 1 degree of freedom rather than $t$; the two p-values
    meet as $n$ grows. At $n = 80$ the category's is 1.01 times the
    number's at $p = 0.05$, 1.33 times at $p = 10^{-3}$ and 4.6 times at
    $p = 10^{-6}$. A squared correlation ratio would not compare: for a
    category of 60 values that is noise it is about $59 / (n - 1)$, more
    than a number of $\rho = 0.15$ has.
  - `"qr"` keeps the columns that a column-pivoted QR of the standardized
    source picks first, each new one the farthest from the span of those
    before it. Residual norms within a relative $10^{-9}$ of each other
    tie, and the first column wins, so the first pick of a source whose
    standardized columns all have one norm is its first column.
  - `"leverage"` keeps those of the largest rank-$k$ leverage, the sum of a
    column's squared loadings on the source's first $k$ principal
    directions.
  - Beside a category, `"qr"` and `"leverage"` read each category as one
    unit: an orthonormal basis of its columns, of $g - 1$ dimensions at unit
    variance each, so that neither its number of values nor its scale sets
    its weight. `"qr"` then picks, at each step, the column or category
    whose residual has the largest squared norm per dimension, and
    `"leverage"` scores a category by its leverage per dimension. A table of
    numbers alone is read as it is. A category of many values that is
    noise has a leverage per dimension close to the mean, and is kept less
    often than a single column of noise.
- **Pass**, `columns=None`, leaves the source unchanged and outside
  `n_columns`. `table="keep"` is this.

`"pls"` with no targets raises an error.

With `reducer="mlp"`, each source's method and budget cut the default
reduction that the network must beat, and the network gives as many columns
as that default (see {doc}`adapter`). A block of statistics is one more
source of the network, as of the default. Neither a column of items nor a
block can pass unchanged beside it. A module reads every source together, so it takes no source's
method or budget but the table's `columns=None`.

When to select or project the table: the measurements of
[#608](https://github.com/biprateep/lazy-tfm/issues/608) compared, on
MulTaBench's 8 tables, a prototype of `"corr"`, `"qr"` and `"leverage"`
with `table="pca"` and `table="keep"`. Each of the 8 tables
has tabular columns beside its columns of items: images in 4
(amazon_bestseller, letterboxd_movies, mango_mass, painting_price), texts in
6, both in 2 (letterboxd_movies, painting_price). The setup was fold 0, seeds
42 to 44, at most 5,000 training and 2,000 test rows (364 to 5,000 training
rows), TabPFN v3.5 and TabICL v2, the embeddings of DINOv2-small with
registers and of E5-small-v2 reduced by PCA, `n_columns=120`, equal
weights, and an RTX 5080.

The prototype's `"corr"` scored each column read as
numbers by its absolute Spearman correlation, a category by its columns'
largest, and left unused the share of a table that passed whole, so that it
gave 97 to 111 columns on three tables. The change in CRPS against
`table="pca"`, the mean over the seeds, was:

| Table | `"corr"`, TabPFN | `"corr"`, TabICL | `"keep"`, TabPFN | `"keep"`, TabICL |
|---|---|---|---|---|
| painting_price | -6.7% | -5.2% | | |
| amazon_bestseller | -3.3% | -0.6% | -3.5% | -0.9% |
| letterboxd_movies | -1.6% | -1.5% | | |
| chocolate_bar_ratings | +0.1% | -1.5% | -0.2% | -1.5% |
| book_price | -0.5% | -0.2% | -0.3% | -0.3% |
| mango_mass | -0.5% | -0.4% | -1.1% | 0.0% |
| rotten_tomatoes | +0.2% | 0.0% | +0.2% | -0.5% |
| wine_vivino_spain | +0.3% | +0.9% | +0.2% | +1.6% |

On the six tables where both were measured, `"corr"` came within 0.8
percentage points of `"keep"`, within the budget. `"qr"` and `"leverage"`,
measured on painting_price and letterboxd_movies alone, were much worse on
painting_price: +10.8% and +17.7% with TabPFN, +9.8% and +16.1% with TabICL;
on letterboxd_movies, -1.4% with TabPFN and -1.2% with TabICL, each. On
each seed's training rows, this release's `"corr"`, which ranks by
p-values, keeps the same columns of the table as the prototype on
painting_price and letterboxd_movies, at the table's share of the budget
there (68 to 71 columns, and 21), in the same order on painting_price; the
other six tables were not checked again.

So `"corr"` suits a wide table that predicts the target through some of
its columns, when the targets are known at `fit`; `"keep"` passes every
column when the budget can hold them; and a projection keeps the table's
variance when no few columns carry it.

### A block of statistics

A column of items can have a block of statistics beside its embedding, a source
of its own. `statistics` sets it on the column's `Source` or on the Tabularizer,
whose default is `True`:

```python
lazy.Tabularizer(
    {
        "poster": "image",  # Tabularizer's statistics=True: image_statistics
        "spec": "spectrum",  # Tabularizer's statistics=True: spectrum_statistics
        "cover": lazy.Source("image", statistics=False),  # opt out
        "curve": lazy.Source("time", statistics=True),  # opt in
    },
    n_columns=120,
)
```

`statistics` accepts:

- `False`: no block on a column unless its own `Source` asks for one.
- `True` (default): {class}`lazy.image.Statistics` for each `"image"` column and
  {class}`lazy.spectrum.Statistics` for each `"spectrum"` column.
- `"all"` (`Tabularizer` only): the default statistics encoder for every
  registered modality (`image`, `spectrum`, `text`, `time`).
- An encoder or encoder name: scopes the `Tabularizer` block to columns of that
  encoder's modality alone, dropping defaults on other modalities and opting in
  matching `"text"` or `"time"` columns.
- A `Source` of the block: sets the block's `method`, `columns`, `weight`, and
  optional `encoder` (`None` keeps `"image"` and `"spectrum"` defaults; a
  non-`None` encoder scopes the block to that encoder's modality alone).

The block reads the column's items after the column's augmentations, once
for both encoders, and it is reduced as every source is: standardized,
weighted, given a share of `n_columns` and cut to it. Its method is its
`Source`'s, or else `reducer`, as an embedding's is, whatever the table's
method: by default, its principal components. Its weight is its `Source`'s, or else, if the block shares the
budget, the column's `Source`'s `weight`, or else the column's entry of
`weights`: a column's weight, given either way, weighs both its embedding
and its block.

Its columns are
named `<column>__statistics__<name>`, as `poster__statistics__mean0`, or
`poster__statistics__pc0` onwards when projected, and reach the output
where step 5 of [The default workflow](#the-default-workflow) puts a
source's; `embedding_names_` lists them after
the embedding's. `methods_` and `origins_` key the block `("statistics",
column)` beside the embedding's `("items", column)`; `statistics_` holds
its fitted encoder; `sources_` gives `("items", column)` for both, so that
removing the column at the Tabularizer's output removes both blocks.
Groups of the names, or of `origins_`, separate them (see
{doc}`interpretability`).

The default block of a column of images reads as many channels as the
column's encoder, if it has `n_channels`, or else as the first image that
is not missing has: 1 for an array of two dimensions or a grey image file,
the length of the last axis for an array of three, and 3 for any other
image file, which reads as RGB.

Beside a block, {class}`lazy.image.Pretrained` with `append=None` (its
default) keeps none of its appended statistics in the embedding. What the
stretch removes and {class}`lazy.image.Statistics` does not hold joins the
block, first: the bounds under `stretch="item"`, named `stretch_low0` to
`stretch_low2` and `stretch_high0` to `stretch_high2` for RGB, and the
fraction clipped under `"context"`, `stretch_clipped0` to
`stretch_clipped2`, one column per band of an image whose bands are
embedded alone. The
mean and the standard deviation are the block's own. The embedding then
holds the network's columns alone. An `append` given is kept in the
embedding, and the encoder used alone appends as above.

[#669](https://github.com/biprateep/lazy-tfm/issues/669) measured the idea
before the block existed, with two columns of items: on one fold of
mango_mass, 182 test rows, giving the image a second source of statistics
(`image.Pretrained` beside an `image_statistics` column of the same images)
lowered CRPS by 29% to 44% (29.0%, 34.3%, 38.5% and 43.5% in the four
rows of its table) against `append=("mean", "std")` reduced with the
embedding. [The default workflow](#the-default-workflow) gives the
measurements of the block itself.

### Partial least squares and random directions

`reducer="pls"` and `reducer="random"` keep other directions of each
standardized source $z_k$ in place of its principal components. The rest
holds as above: the output column of a kept direction $c_{ki}$ is its score
$h_{ki} = c_{ki}^\top z_k$, `components_` holds the directions, a missing item
is `NaN` in its own columns alone, the forward pass of the gradient methods
gives the columns that `transform` gives, and sources with no more than
`n_columns` columns between them pass unchanged. Neither trains a network.
Their columns are named `notes__pls0` and `notes__rp0` onwards.

PCA keeps the directions of largest variance in a source, which need not be
those that predict the target: a frozen encoder's leading components can
describe what a picture or a text is about rather than the quantity to
predict. Partial least squares (`"pls"`) keeps the directions whose scores
covary most with the targets $y$ given to `fit`, as PLS1 by NIPALS. On the
source's $n_k$ rows of $z_k$, centred, $Z^{(1)}$, and their targets, centred,
$\tilde y$,

$$
w_{ki} = \frac{Z^{(i)\top} \tilde y}{\lVert Z^{(i)\top} \tilde y \rVert},
\quad t_{ki} = Z^{(i)} w_{ki},
\quad p_{ki} = \frac{Z^{(i)\top} t_{ki}}{t_{ki}^\top t_{ki}},
\quad Z^{(i+1)} = Z^{(i)} - t_{ki} p_{ki}^\top,
$$

each weight $w_{ki}$ with its largest element positive. The output columns
are the scores $t_{ki}$, the products of the rows with the rotations, the
columns of $C_k = W_k (P_k^\top W_k)^{-1}$: scikit-learn's
`PLSRegression(scale=False).x_rotations_` on $z_k$. The targets are first
divided by their largest absolute value, and again once centred, which
changes neither the directions nor what follows, and keeps every product
within float64's range.

A share of the targets' variance that a score explains in the context would
reward fitting the context: $w_k$ columns of noise explain a share of about
$w_k / (n_k + w_k)$ of any target on $n_k$ rows. So the components are
judged out of fold instead. The source's rows are shuffled into $K = 5$
folds, from `SeedSequence([random_state, k])` with $k$ the source's place in
`columns` (`random_state=None` as 0). Each fold is predicted by PLS1 fitted
on the other folds, with $a$ components; those rows are standardized on their
own means and standard deviations, and the held-out rows with them, as the
fit on all the rows is standardized on all of them. Then

$$
Q^2_{ka} = 1 - \frac{\mathrm{PRESS}_{ka}}{\mathrm{PRESS}_{k0}},
\qquad
\sigma_{ka} = \frac{n_k}{\mathrm{PRESS}_{k0}}
\frac{\operatorname{sd}_f\!\left(\mathrm{PRESS}_{kaf} / n_f\right)}{\sqrt{K}},
$$

where $\mathrm{PRESS}_{kaf}$ sums the squared errors of fold $f$'s $n_f$
predictions, $\mathrm{PRESS}_{ka}$ those of all the folds, and
$\mathrm{PRESS}_{k0}$ those of the other folds' mean target; $\sigma_{ka}$
is the standard error of $Q^2_{ka}$, from the spread of the folds' mean
squared errors.

A source keeps its components $1$ to $a^*_k$, fitted on all
its rows, by the one-standard-error rule: with $\hat a_k$ the $a$ of the
largest $Q^2_{ka}$, $a^*_k$ is the fewest components with
$Q^2_{ka} \ge Q^2_{k\hat a} - \sigma_{k\hat a}$, and the source keeps none
unless $Q^2_{ka^*} > \sigma_{ka^*}$. Two
components whose $Q^2$ differ by less than the folds can tell apart count as
one, so the choice rarely follows the shuffle or a single row, and a source
whose components predict by less than one standard error keeps nothing.

Each
component's gain $g_{ki}$ is the slope of the least concave majorant of the
points $(0, 0)$ and $(a, Q^2_{ka})$ for $a \le a^*_k$, over the component's
step: the gains are positive, do not increase, add up to $Q^2_{ka^*}$, and a
component that predicts nothing alone but sets up the next one that does
shares its slope. All the components are ranked together by

$$
s_{ki} = v_k \, g_{ki},
$$

with the total variance $v_k$ that `weights` gives, and the first component
of every source is kept, if there is room, as for PCA. A source with fewer
than $4K = 20$ rows, too few to tell the folds' errors apart, is not
cross-validated and keeps no column. A source that keeps no column is named
in a warning, with the reason. If no source that `"pls"` reduces keeps
one, those sources are reduced by `"pca"` instead, and the warning says so,
whatever passes, is kept or is selected beside them: their share of the
budget is never left empty. So `"pls"` often keeps fewer than `n_columns`
columns.

The PLS1 of a source, on all its rows and in each fold, stops when the
columns left are rounding, $\lVert Z^{(i)} \rVert_F \le \lVert Z^{(1)}
\rVert_F \, w_k \, \epsilon_k$, the threshold of the principal components
with the Frobenius norm in place of the largest singular value; or at a
weight whose covariance is within the rounding of the values,

$$
\lVert Z^{(i)\top} \tilde y \rVert \le
\lVert Z^{(1)} \rVert_F \, \lVert \tilde y \rVert \, \epsilon_k,
$$

the most that a relative error of $\epsilon_k$ in each value can move it; and
at $\min(w_k, n_k - 1, n)$ components. The cross-validation costs $K$ more
fits of PLS1, each up to that stop. An embedding is fitted on its rows that
have an item and their targets, the table on every row. `fit` without `y`,
or with a target that is not finite, raises an error when PLS reduces. The
context's columns still come from directions fitted to the context's
targets, as for an encoder trained on the context.

With few columns, PLS1 can need more than one component for a direction that
predicts: its first weight is the columns' covariance with the targets, which
a direction of large variance pulls on whenever it covaries with them at all
in the sample.

A random projection (`"random"`) keeps orthonormal directions of each source
drawn uniformly at random: the Q of the QR decomposition of
$\min(w_k, n)$ rows of standard normal draws, from
`SeedSequence([random_state, k])` with $k$ the source's place in `columns`
(the table's after them; `random_state=None` draws as 0). Direction $i$
depends on the first $i$ rows drawn alone, so a smaller budget keeps the first
directions of a larger one, and a source's directions do not depend on the
other sources. Each direction has unit length, so its column has a variance
of $m_k / w_k$ on average over the draws. With no variance to rank them by,
the sources share the budget in proportion to their $v_k$, by Sainte-Laguë's
highest averages, which rank direction $i$ of source $k$ by

$$
s_{ki} = \frac{v_k}{2i - 1}
$$

after the first of every source. A source narrower than its share keeps all
its columns, and the rest go to the others; a source with no column that
varies has $v_k = 0$.

### Inspecting and inferring schemas

Call {func}`lazy.infer_schema` before fitting to preview how a table's columns
resolve without downloading or loading weights, importing optional heavy
libraries, or opening paths or URLs:

```python
schema = lazy.infer_schema(X_train, columns={"cutout": "image"})
schema.warnings
```

On {class}`~lazy.Tabularizer`, `columns` defaults to `None` and `remainder`
defaults to `"infer"`, using scikit-learn's `remainder=` vocabulary with no
special case for `columns=None`:

```python
Tabularizer()  # infer every column
Tabularizer(columns={"cutout": "image"})  # infer the rest
Tabularizer(
    columns={"cutout": "image"}, remainder="passthrough"
)  # keep undeclared columns as table
```

With `remainder="infer"` (the default), declared entries are honored and
undeclared columns are inferred (inferred scalar columns pass through as
`remainder_ = "passthrough"`). With `remainder="passthrough"` or
`remainder="drop"`, undeclared columns stay tabular or are dropped with no item
inference and no inference warnings (so `columns=None, remainder="passthrough"`
keeps every column as a table column, and `columns=None, remainder="drop"`
raises `ValueError`).

Explicit scalar role declarations (`"numeric"`,
`"boolean"`, `"categorical"`, `"ordered_categorical"`) require matching pandas
dtypes without silently coercing types (`"categorical"` rejects numeric,
boolean, and ordered categorical dtypes as well as array, PIL image, and
`os.PathLike` cells). When `remainder="drop"`, undeclared columns are marked dropped without
inference, explicitly declared columns (including scalar roles) are kept, and
`columns=None` raises `ValueError`.

Undeclared `object` and string columns under `remainder="infer"` follow
conservative rules (sampling up to 256 evenly spaced non-missing items on large
columns for type and shape checks):

- `os.PathLike` objects and strings that look like file paths or URLs are never
  opened; both stay `"categorical"` and emit a warning suggesting an explicit
  `columns=` entry.
- All-numeric strings stay `"categorical"` in the schema with a warning
  (convert to a numeric dtype explicitly if numeric values are intended).
  High-cardinality short strings stay `"categorical"` with a warning.
- Distinct prose strings (unique ratio above `0.5`, or a single row) infer
  `"text"` (`text_pretrained`) with a warning; repeated multi-word labels stay
  `"categorical"`.
- Duck-typed PIL images and unambiguous 3-D `(H, W, C)` numeric arrays
  (`H >= 5`, `W >= 5`, `C in (1, 3, 4)`) infer `"image"` (`image_pretrained`)
  with a warning.
- Ambiguous axes (2-D arrays, channels-first `(C, H, W)`, tiny 3-D arrays,
  multi-band 3-D arrays with `C not in (1, 3, 4)`, all 1-D numeric arrays
  whether fixed-length or variable-length, ragged arrays, 0-D or 4-D+ arrays,
  mixed item types, and mixed array ranks) raise `ValueError` naming the
  explicit `columns=` entry to supply.

{class}`~lazy.LazyModel` and {class}`~lazy.LazyClassifier` reuse
`Tabularizer`'s column inference ({func}`lazy.infer_schema`) when `fit`
receives a table with undeclared item columns (such as unambiguous `(H, W, C)`
arrays, PIL images, or prose text) or undeclared string or object columns
inferred as categorical, inserting `Tabularizer(...)` automatically when item
encoders are needed and exposing `pipeline_`, `tabularizer_`, and `schema_` on
the fitted model. A table of scalar columns goes straight to the backend.

For
inferred prose text, the `encoders` extra routes the column to the default text
encoder (`text_pretrained`) with a {class}`~lazy.LazyWarning` naming the
column, network, one-time download (for pretrained encoders), and opt-out;
without the extra, prose stays categorical with a {class}`~lazy.LazyWarning`
naming `lazy-tfm[encoders]` (or raises `ImportError` when
`categorical_features=None`). Under `categorical_features="from_dtype"`,
undeclared string or object columns inferred as categorical are cast to pandas
`category` dtype with a {class}`~lazy.LazyWarning` carrying any schema notices
for those columns. Inferred image or array columns without the `encoders` extra
raise `ImportError` hinting `pip install 'lazy-tfm[encoders]'`.

Opt out by
casting the column to pandas `category` dtype (`.astype("category")`), passing
`categorical_features=None` or an explicit column list/mask (which disables
automatic string-to-categorical casting for unlisted columns), or passing an
explicit `make_pipeline(Tabularizer(...), ...)`. A {class}`~lazy.Tabularizer`
that passes a column declared `"categorical"`, or an undeclared string or object
column inferred as categorical under `remainder="infer"`, through unchanged
emits it with pandas `category` dtype, turning values `fit` never saw into
missing values in `transform` output (a lazy model reads them as missing in
either case).

When transforming a named {class}`pandas.DataFrame` whose columns match
`feature_names_in_` as a set (with no duplicates) in a different order,
`Tabularizer.transform` reorders the query columns to match the fit order;
missing, extra, renamed, or duplicate columns still raise `ValueError`.

To combine several table columns into one multi-channel `"time"` or `"image"`
item (for example separate passband light-curve columns), pass a tuple key in
`columns=`:

```python
tab = lazy.Tabularizer({("g", "r", "i"): "time_cross_channel"})
```

Each tuple must name at least two distinct columns of `X` and use an encoder
that accepts grouped channels: `"time"` encoders (1-D member arrays stacked to
`(length, n_channels)`) and `"image"` encoders (2-D member arrays stacked to
`(height, width, n_channels)`), including {class}`lazy.encoders.Network` for
those modalities. All present members of a row must share the same shape;
unequal lengths raise `ValueError` rather than padding silently (pad shorter
series with `NaN` to a common length before grouping). Member cells must be
plain 1-D or 2-D arrays; irregular long-format DataFrames (`time`, `channel`,
`value`) are not accepted as tuple members and raise `ValueError`.

Missing
cells in one member of a partially observed row become `NaN` channels for
encoders with `group_allows_missing_channel=True` (`"time"`), while `"image"`
encoders require all channels of an observed row to be present, finite, and
either all `uint8` or all non-`uint8` numeric. A row where every member is
missing is treated as a missing item.

Output columns are prefixed with
`<c0>+<c1>+...__` (for example `g+r+i__time_crosschannel_pair0_1_corr0`, or
`g+r+i__pc0` when reduced), `ColumnSchema.group` records the tuple on each
member column, and `Schema.groups` lists all unique grouped tuples. Grouping is
preserved through reduction, `interp.groups_by`, and stage attributions (all
reporting `<c0>+<c1>+...`). At the input stage, `method="permutation"` shuffles
grouped members together as one feature `<c0>+<c1>+...`, and default removal
(`exact=False`) merges every grouped source (reduced or unreduced) into one
feature `<c0>+<c1>+...`; explicitly splitting a group under `exact=False`
raises `ValueError`. Passing `exact=True` or using gradient methods reports
per-member attributions (with `item_values[member]` slices).

After fitting, `tab.schema_` returns a read-only {class}`~lazy.Schema`
containing one {class}`~lazy.ColumnSchema` per input column in input order
(indexable by column name or integer position, iterating in input order, and
supporting `in`, `len`, and hashing), plus a `warnings` tuple holding any
inference notices recorded at fit time. Each {class}`~lazy.ColumnSchema`
records six attributes:

- `role`: the item encoder's `modality` string for item columns, the declared
  scalar override, or the scalar tabular role resolved from the column's dtype
  (`"numeric"`, `"boolean"`, `"categorical"`, or `"ordered_categorical"`). Both
  `datetime64` and `object` columns resolve to `"categorical"`, matching the
  categorical encoder path; tabular and dropped columns restored from older
  pickles without stored dtypes carry `role=None`.
- `declared`: `True` for columns listed in `columns=`, and `False` for
  inferred columns (including columns dropped by `remainder="drop"`).
- `dropped`: `True` when `remainder="drop"` discards the column, and `False`
  otherwise (even when a selector such as `"corr"` drops a column during
  reduction). Dropped columns keep their dtype `role`.
- `encoder`: the canonical registered name (or class name for an unregistered
  encoder) for item columns, and `None` for table or dropped columns.
- `output_columns`: a tuple holding every output column name (in
  {meth}`~lazy.encoders.tabularizer.Tabularizer.get_feature_names_out` order)
  that reads this input column.
- `group`: the tuple of member column names when this column is grouped into
  one multi-channel item, and `None` otherwise.

Because `output_columns` lists every output derived from an input column,
1-to-1 columns (pass-through table columns, columns kept by `"corr"`, or
`OneToOneFeatureMixin` remainders) list their single output name, whereas
each column entering a reduced table (`table="reduce"` or a `PCA` remainder)
lists every `table__*` or `remainder__*` component, and each column feeding a
mixing module or `"mlp"` lists every module output; dropped and unselected
columns hold `()`. On {class}`~lazy.Schema`, `.names`, `.item_columns`,
`.table_columns`, and `.dropped_columns` return the column names in each
group, and `.output_columns_for(name)` returns the output column tuple for
`name`.

## Classical encoders

The classical encoders are baselines that need no download, and work offline.

### Time series

A time series is a 1-D sequence of numbers of any length, or a 2-D array or
{class}`pandas.DataFrame` of shape `(length, n_channels)` whose columns are
channels sampled on the same grid. Set `n_channels` explicitly, or leave
`n_channels=None` (the default) to take the channel count from the first
non-missing series in `fit` (`1` for 1-D series or when all fit items are
missing).

Non-finite values are dropped per channel, and the rest is read as evenly
sampled. A series with no finite value in any channel is missing, as `None`
is, and gives a row of `NaN`. When some channels of a multi-channel series
are observed and another channel has no finite value, `transform` warns once
and sets only the unobserved channel's columns to `NaN`, keeping the observed
channels. When `n_channels == 1`, column names are unchanged (`mean`,
`octave0`, ...). When `n_channels > 1`, each encoder outputs every channel's
columns in order under `channel{j}_<name>` (for example `channel0_mean`), and
`forward()` accepts `(n, length, n_channels)` tensors.

For
{class}`lazy.time.Pretrained`, `"chronos-2"`, `"timesfm-3.0"` and `"t0-gamma"`
read all observed channels of an item jointly and keep cross-channel gradients
in `forward()`, while still emitting one embedding per channel in channel
order;
if a longer peer channel leaves another channel completely unobserved inside
the trailing context window, that channel's pooled state is zero and its
`mean` and `scale` fall back to its full observed span. The other pretrained
time models encode each channel independently.

Inside {class}`~lazy.encoders.Tabularizer`, {class}`lazy.augment.Crop` and
{class}`lazy.augment.Mask` detect the `"time"` modality and augment only axis 0
across all channels together (for standalone 2-D arrays or
{class}`pandas.DataFrame` items, pass `modality="time"`). We write
$x_1, \dots, x_n$ for the finite values that remain in one channel, $m$ for
their mean and $s$ for their standard deviation.

{class}`lazy.time.Statistics` gives 13 columns per channel:

| Column | Value |
| ------ | ----- |
| `mean`, `std` | $m$ and $s$ |
| `min`, `q25`, `median`, `q75`, `max` | the quartiles |
| `skewness` | the mean of $((x_t - m)/s)^3$ |
| `kurtosis` | the mean of $((x_t - m)/s)^4$, minus 3 |
| `slope` | the least-squares slope of $x_t$ on $t$, per sample |
| `autocorrelation` | $\sum_t (x_t - m)(x_{t+1} - m) \,/\, \sum_t (x_t - m)^2$ |
| `roughness` | the mean of $\lvert x_{t+1} - x_t \rvert$ |
| `length` | $n$ |

A statistic that a series does not define, such as the skewness of a constant
series, is 0.

{class}`lazy.time.PowerSpectrum` (formerly `lazy.time.Spectrum`, retained as
a deprecated alias emitting `FutureWarning`) describes the periodic content.
The discrete
Fourier transform $\hat x_k$ of the series, less its mean, splits its variance
among the frequencies $f_k = k/n$ cycles per sample, for $0 < f_k \le 1/2$:

$$
s^2 = \sum_{0 < f_k \le 1/2} P_k, \qquad
P_k = \frac{w_k \lvert \hat x_k \rvert^2}{n^2},
$$

with $w_k = 2$, except $w_k = 1$ at $f_k = 1/2$. Octave $j$ holds the
frequencies

$$
2^{-j-2} < f_k \le 2^{-j-1},
$$

and the last octave holds every frequency below. The columns are each octave's
share of the variance, from `octave0` (the fastest variations) downwards;
`peak`, the frequency of the largest $P_k$; and `mean` and `scale`, $m$ and
$s$, which the shares leave out. The octaves do not depend on $n$, so series
of different lengths compare. A constant series gives zeros but for its
`mean`.

{class}`lazy.time.CrossChannel` (registered as `"time_cross_channel"`, default
`n_octaves=4`) summarizes how pairs of channels vary together while keeping
each channel's mean and standard deviation. Total width is
$(n_\text{octaves} + 3)\,C(C - 1) / 2 + 2C$ for $C$ channels (to help size
`n_columns`; for example, $C = 10$ with `n_octaves=4` yields 335 columns). For
each unordered channel pair $(a, b)$ with $a < b$, restricted to timestamps
finite in both channels (let $\tilde x_t = x_t - m_x$, $\tilde y_t = y_t - m_y$,
and $D = \sqrt{(\sum_t \tilde x_t^2)(\sum_t \tilde y_t^2)}$), it emits the
following pairwise columns, followed by each channel's `mean` and `scale`
(`channel{c}_mean` and `channel{c}_scale` when $C > 1$, or `mean` and `scale`
when $C = 1$):

| Column | Value |
| ------ | ----- |
| `pair{a}_{b}_corr0` | $\sum_t \tilde x_t \tilde y_t / D$ |
| `pair{a}_{b}_xcorr_peak` | signed peak of the biased (full-length) normalized linear cross-correlation $\rho(\tau) = \sum_t \tilde x_t \tilde y_{t+\tau} / D$, which damps large lags |
| `pair{a}_{b}_xcorr_lag` | sample lag $\tau$ at that peak (positive when channel $b$ lags channel $a$; ties break toward smaller $\lvert \tau \rvert$, positive before negative; computed on the compressed jointly-finite series when `NaN` gaps are dropped) |
| `pair{a}_{b}_coherence_octave{j}` | average over octave $j$ of the Welch magnitude-squared coherence, computed from Hann-windowed, 50%-overlapping, mean-detrended segments of length $\max(4, n // 4)$ (matching `scipy.signal.coherence`) |
| `channel{c}_mean`, `channel{c}_scale` | per-channel mean $m_c$ and standard deviation $s_c$ removed by normalization (`mean`, `scale` for $C = 1$) |

With segment length $\max(4, n // 4)$ and 50% overlap, every series of length
$n \ge 16$ averages 7 segments, giving a length-independent baseline coherence
of about 0.15 for independent white noise across populated octaves. Octaves
with no frequency bin at the Welch segment resolution (for example, octaves 2
and 3 at $n = 16$), and series shorter than 6 samples (fewer than two
segments), return `0` for coherence.

Fitting on a single-channel series emits a {class}`~lazy.LazyWarning` and
returns only `mean` and `scale`. When some channel has no finite values while
another is observed, `transform` warns once and sets pairs involving that
channel (and that channel's `mean` and `scale`) to `NaN`. Its `forward()` runs
on `torch.fft` and keeps gradients for `corr0`, `xcorr_peak`,
`coherence_octave{j}`, `mean`, and `scale`; `xcorr_lag` comes from detached
`argmax` indices and has zero gradient.

#### Resampling

{class}`lazy.time.Resample` maps irregular long DataFrames with columns
`('time', 'channel', 'value')`, as well as regular 1-D/2-D arrays and wide
DataFrames, onto a per-series evenly spaced grid $g_k = k\,\Delta t$ starting
at each item's earliest observed timestamp $t_0$ (with sample index as time for
regular inputs). For `step=None` (the default), `fit` sets `step_` ($\Delta t$)
to the median gap between consecutive distinct observed timestamps pooled across
all channels over the non-missing context series. Pass a positive finite number
for numeric times or a positive timedelta for datetime/timedelta times; an
all-missing context raises `ValueError` unless `step` is passed explicitly.

Mixing regular arrays with irregular DataFrames, or numeric times with
datetime/timedelta times, is rejected in `fit`. Once fitted on regular or
irregular items, `transform` and `forward` reject the opposite layout (missing
items are skipped in `transform`; an all-missing context fitted with an
explicit `step` accepts either layout).

For irregular long DataFrames passed
to `transform` (in `Resample`, `Pretrained`, `Statistics`, `PowerSpectrum`, or
`CrossChannel`), unknown channels appearing alongside at least one known
channel with a finite observation are dropped before computing $t_0$ and `span`,
with one {class}`~lazy.LazyWarning` per call naming the dropped channels and
affected row count; an item whose finite observations lie only in unknown
channels raises `ValueError`. Missing, empty, and all-`NaN` items stay missing
without warning or error, and regular array or wide DataFrame channel-count
mismatches still raise `ValueError`.

With `method="bin"` (the default), each grid point averages the observed values
in its nearest bin,

$$
y_k = \frac{1}{\lvert B_k \rvert} \sum_{i \in B_k} v_i,
\qquad
B_k = \left\{\, i : -\frac{\Delta t}{2} \le t_i - k\,\Delta t < \frac{\Delta t}{2} \,\right\},
$$

with midpoint ties following floating-point division
$\lfloor t_i / \Delta t + 1/2 \rfloor$ (so bin 0 spans $[0, \Delta t / 2)$) and
empty bins left as `NaN`. `method="bin"` is the default, confirmed on the
PYRREGULAR irregular-series benchmark (32 of 34 classification datasets,
TabPFN v3.5, up to 1,000 train and 1,000 test rows, 3 seeds, 10 pretrained
networks). On those datasets, `"bin"` and `"linear"` produced identical
resampled arrays on 19 datasets and differed on 12 (`geolife_supervised`
exceeded `max_length`). Across the 12 differing datasets, the paired Brier
skill difference (`"linear"` minus `"bin"`) was `+0.006` (95% bootstrap
interval `[-0.017, +0.028]`; `-0.001 [-0.023, +0.020]` without 6-test-row
`garment`), with essentially identical runtime (`1.02x`) and GPU memory
(`1.00x`). No network favored `"linear"` beyond noise, while `chronos-2` and
`timesfm-2.5-200m` leaned slightly toward `"bin"`. Because `"bin"` keeps empty
bins as `NaN` rather than interpolating across gaps, `"bin"` stays the default;
pass `[lazy.time.Resample(method="linear"), "time"]` to use linear
interpolation.

With `method="linear"`, duplicate timestamps within each channel are averaged
first to $(\tilde t_j, \tilde v_j)$ with $\tilde t_0 < \dots < \tilde t_{r-1}$.
For each grid point inside $[\tilde t_0, \tilde t_{r-1}]$ (within a tolerance
of $10^{-12}$ steps, relative above one step, with points inside the endpoint
tolerance band clamped to the endpoint values) with
$\tilde t_j \le g_k \le \tilde t_{j+1}$,

$$
y_k = (1 - \alpha)\,\tilde v_j + \alpha\,\tilde v_{j+1},
\qquad
\alpha = \frac{g_k - \tilde t_j}{\tilde t_{j+1} - \tilde t_j},
$$

and points outside $[\tilde t_0, \tilde t_{r-1}]$ stay `NaN` (no
extrapolation). `max_length` (default `16_384`) caps each series' grid length
and raises `ValueError` if exceeded. Series with a long time span at a fine
median gap (such as `geolife_supervised`) can exceed this
cap; pass a coarser `step`, raise `max_length` (keeping pretrained context
windows in mind), or use a classical irregular encoder (`Statistics`,
`PowerSpectrum`, `CrossChannel`), which reads timestamps directly without
building a grid. Both methods are linear in the values, so
`forward()` keeps gradients through the values while timestamps and masks are
detached. When unfitted or fitted on regular (or all-missing) inputs,
`gradient_kind` is `"differentiable"` and `barrier_reason` is `""`. When fitted
on irregular long DataFrames, `gradient_kind` becomes `"barrier"` with a
`barrier_reason` directing pipeline explanations to `forward(values, times,
mask)` directly or perturbation explanations (`loco`, `permutation`, `shapley`).

Passing irregular long DataFrames directly to `"time"` or
{class}`lazy.time.Pretrained` automatically fits and applies a default
`Resample()` instance stored on `resampler_`. Irregular fits append one
trailing item-level `span` column (`time_pretrained_span`, computed as
$t_{\max} - t_{\min}$ across all channels' finite observations, in seconds
for datetime or timedelta timestamps, `0.0` for one observation, and `NaN`
for missing items). Because `span` is appended after the cache lookup,
irregular fits still share the embedding cache with
`[lazy.time.Resample(), lazy.time.Pretrained()]`, which omits `span` just
like regular fits.

Irregular fits reject the opposite layout in `transform` and reject a bare
single irregular DataFrame in `fit` or `transform`. They expose
`forward(values, times, mask)` for tensors of shape `(n, n_channels_, length)`
with zero gradient through `span` and report `gradient_kind == "barrier"`
with a reason pointing to `forward(values, times, mask)` or perturbation
explanations. `chronos-t5-*` keeps `gradient_kind == "barrier"` with its
tokenization reason in every mode, while unfitted and regular-fitted
differentiable models remain `"differentiable"` with `barrier_reason == ""`.

#### Choosing an encoder for irregular series

On the 31 PYRREGULAR classification datasets where `Statistics` and all ten
networks ran with TabPFN v3.5, {class}`lazy.time.Statistics` alone (median 17
columns, no weights download, and no `max_length` limit) achieved the highest
mean Brier skill (`0.677`), beating every pretrained network on 21 of 31
datasets. Against the best pretrained network (`chronos-bolt-small`, `0.593`),
`Statistics` raised mean Brier skill by `+0.085` (95% bootstrap interval
`[+0.029, +0.148]`), scoring higher on 23 of 31 datasets. For classifying
irregular time series, start with {class}`lazy.time.Statistics`.
{class}`lazy.time.CrossChannel` (for 2 to 20 correlated channels) and
{class}`lazy.time.PowerSpectrum` (for oscillatory signals) each scored below
`Statistics` on average, and higher on 6 of 14 and 6 of 32 datasets
respectively, so they are worth a try beside it. When using
{class}`lazy.time.Pretrained` on resampled irregular series,
`model="chronos-bolt-small"` scored highest among the ten networks (`0.593`
mean Brier skill vs `0.531` for `chronos-t5-tiny`, `+0.062 [+0.027, +0.095]`
across 23 of 31 datasets, and `0.386` for `timesfm-3.0`), while keeping runtime
low (unlike `tirex` on high-channel tables). These runs compared each encoder
alone on classification rather than combined with statistics or on regression
or forecasting tasks (see
[Forecasting regular series](#forecasting-regular-series) for multi-target
forecasting).

{class}`lazy.time.Statistics` reads irregular long DataFrames with columns
`('time', 'channel', 'value')` directly, without resampling (including via
`Tabularizer(..., statistics="all")`). Fitting on irregular items locks the
layout to irregular frames, infers sorted `channels_`, `n_channels_`,
`time_unit_` (`"numeric"` or `"seconds"`), and interior lag bin cutoffs
`lag_edges_` of length `n_lags - 1` (`n_lags=4` by default). For each channel,
let $(t_1, x_1), \dots, (t_n, x_n)$ be its finite observations sorted by
ascending relative time $t_1 \le \dots \le t_n$, with mean $m$ and population
standard deviation $s$.

The location, spread, quartile, skewness, kurtosis, and `length` columns match
the regular definitions above. The time-aware columns replace
`autocorrelation` with `n_lags` normalized structure-function bins
(`structure_function0` to `structure_function{n_lags - 1}`), and one unprefixed
`span` column ($t_{\max} - t_{\min}$ across all observed entries of the item)
closes the row:

$$
\text{slope} =
\frac{\sum_{i=1}^n (t_i - \bar t)(x_i - m)}{\sum_{i=1}^n (t_i - \bar t)^2},
\qquad
\text{roughness} =
\frac{1}{r - 1} \sum_{j=0}^{r-2}
\frac{\lvert \tilde x_{j+1} - \tilde x_j \rvert}{\tilde t_{j+1} - \tilde t_j},
$$

where $(\tilde t_0, \tilde x_0), \dots, (\tilde t_{r-1}, \tilde x_{r-1})$ with
$\tilde t_0 < \dots < \tilde t_{r-1}$ collapses exact duplicate timestamps in
the channel by averaging their values (matching `Resample(method="linear")`).
For lag bins $(0, e_1], (e_1, e_2], \dots, (e_{B-1}, \infty)$ partitioning all
positive-lag pairs $P_b = \{(i, j) : t_j > t_i,\; t_j - t_i \in I_b\}$, the
normalized structure function is:

$$
\tilde D_b =
\frac{1}{2 s^2 \lvert P_b \rvert}
\sum_{(i, j) \in P_b} (x_j - x_i)^2 = 1 - \hat\rho(\tau_b).
$$

Positive interior cutoffs $e_k$ compare against $t_i + e_k + \text{tol}$ with
$\text{tol} = 10^{-8} e_k + 8\varepsilon_{\text{f64}} \lvert t_i \rvert$ so
that pairs whose lag equals an edge stay in the lower bin across constant time
shifts, while exact duplicate timestamps ($t_j = t_i$) remain excluded.

With `lag_range=None`, interior cutoffs $e_1, \dots, e_{B-1}$ are geometrically
spaced from $\tau_{\text{lo}}$ (the context median consecutive distinct
within-channel gap, falling back to pooled distinct gaps) to
$\tau_{\text{hi}} = 0.5 \cdot \text{median positive within-channel span}$. When
`n_lags >= 3` and $\tau_{\text{hi}} < \tau_{\text{lo}}\,2^{B-2}$ (or `n_lags=2`
and $\tau_{\text{hi}} \le \tau_{\text{lo}}$), cutoffs fall back to octave
multiples $\tau_{\text{lo}}\,2^{k-1}$ so middle bins do not collapse.

Pass
`lag_range=(low, high)` (numeric or timedelta matching `time_unit_`) to set
the interior bounds explicitly; with `n_lags=2`, the single interior edge sits
at $\sqrt{\text{low} \cdot \text{high}}$ (or
$\sqrt{\tau_{\text{lo}}\,\tau_{\text{hi}}}$ when inferred), so neither bound
is itself an edge. An all-missing irregular context requires `lag_range` and
sets `channels_=(0,)`, matching `Resample`, so later irregular frames must use
channel `0`.

Undefined entries are `NaN`: empty structure-function bins ($P_b = \emptyset$,
even for constant values), `slope` and `roughness` when a channel has fewer
than two distinct timestamps, and all columns of an unobserved channel (with
one {class}`~lazy.LazyWarning` per call). Finite placeholders pass through
`_encode` first so caching and finiteness checks inspect every non-missing
row, then undefined cells are masked to `NaN`. Quantities that are defined and
zero, such as `slope`, `roughness`, and populated structure-function bins of a
constant series, remain `0`.

Regular fits keep
`gradient_kind == "differentiable"` and reject non-default `n_lags` or
`lag_range`. Irregular fits report `gradient_kind == "barrier"` while
`forward(values, times, mask)` of shape `(n, n_channels_, length)` keeps
gradients in `values` only (with zero gradient on `length`, `span`, empty bins,
and masked entries).

{class}`lazy.time.PowerSpectrum` (and its deprecated alias
{class}`lazy.time.Spectrum`) also reads irregular long DataFrames with columns
`('time', 'channel', 'value')` directly, without resampling. Fitting on
irregular items locks the layout to irregular frames, infers sorted
`channels_`, `n_channels_`, and `time_unit_`, and fits one fixed linear
frequency grid `frequencies_` (cycles per unit time) over `[f_min_, f_max_]`
so columns compare across items.

With `frequency_range=None`, `f_max_` is $1 / (2\tau_{\text{lo}})$ (from the
context median consecutive distinct within-channel gap, falling back to pooled
distinct gaps), `f_min_` is $\min(1 / T_{\text{ref}},\, f_{\max}/2)$ (where
$T_{\text{ref}}$ is the median positive within-channel context span), and the
spacing is $\Delta f = 1 / (\text{oversampling} \cdot T_{\text{ref}})$
(`oversampling=5`), with step count
$\max(1, \lceil (f_{\max} - f_{\min}) / \Delta f - 10^{-9}\max(1, r) \rceil)$
where $r = (f_{\max} - f_{\min}) / \Delta f$, capped at `max_frequencies=4096`
grid points. Subtracting the relative tolerance keeps evenly sampled series
from shifting grid size under floating-point offset rounding.

Pass
`frequency_range=(f_min, f_max)` (numeric cycles per time unit) to override
the bounds; an all-missing irregular context requires `frequency_range` and
sets `channels_=(0,)` and `time_unit_="numeric"`, matching `Resample`, so later
irregular frames must use channel `0`.

For each channel with at least four distinct timestamps, let $y_i = x_i - m$
and at each frequency $f$ ($\omega = 2\pi f$) define the centered
trigonometric basis $c_i = \cos(\omega t_i) - \bar c$,
$s_i = \sin(\omega t_i) - \bar s$ with Gram entries
$CC = \sum_i c_i^2$, $SS = \sum_i s_i^2$, and $CS = \sum_i c_i s_i$. Rotating
by $\theta = \frac{1}{2}\operatorname{atan2}(2\,CS,\, CC - SS)$ gives
orthogonal basis vectors
$e_{1,i} = c_i \cos\theta + s_i \sin\theta$ and
$e_{2,i} = -c_i \sin\theta + s_i \cos\theta$ with squared norms
$\lambda_k = \sum_i e_{k,i}^2$. The floating-mean generalized Lomb-Scargle
(GLS) power drops degenerate directions ($\lambda_k \le \epsilon n$,
$\epsilon = 10^{-12}$):

$$
P_{\text{GLS}}(f) =
\frac{1}{\sum_i y_i^2}
\sum_{k : \lambda_k > \epsilon n}
\frac{\bigl(\sum_i y_i e_{k,i}\bigr)^2}{\lambda_k}.
$$

This rank-aware diagonalization prevents division by zero at Nyquist or alias
frequencies; near an alias, the $\epsilon n$ threshold drops a degenerate
direction within roughly $10^{-8}$ in relative frequency. Through the public
API, irregular `PowerSpectrum` matches regular `PowerSpectrum` variance
shares (including the Nyquist $1/2$ weight) for an evenly spaced unit-step
series of even length $n$ with `frequency_range=(1/n, 0.5)` and
`oversampling=1` (the default context-fitted grid differs from the DFT bins).

Octave $j$ ($0 \le j < K - 1$) holds frequencies in
$(f_{\max} 2^{-j-1},\, f_{\max} 2^{-j}]$ (with $f_{\max}$ in octave 0 and,
for example, $f_{\max} / 2$ in octave 1), and octave $K - 1$ holds all
frequencies at or below $f_{\max} 2^{-(K-1)}$, using a $10^{-9}$ tolerance
inside $\lfloor -\log_2(f / f_{\max}) + 10^{-9} \rfloor$ so exact edge
frequencies keep the lower octave under float rounding. Each `octave{j}`
column is its share of $\sum_{f \in \text{frequencies\_}} P_{\text{GLS}}(f)$,
followed by `peak` (the frequency with largest active $P_{\text{GLS}}(f)$),
`mean`, `scale`, and one trailing unprefixed item-level `span`.

Empty octaves, constant channels, channels with fewer than four distinct
timestamps, fully aliased grids (no active frequency), and unobserved channels
(one {class}`~lazy.LazyWarning` per call) are `NaN` for octave shares and
`peak` while keeping `mean` and `scale` for observed channels. (Regular
`PowerSpectrum` keeps `0` for a constant series.) Finite placeholders pass
through `_encode` first so caching and finiteness checks inspect every
non-missing row, then undefined cells are masked to `NaN`. One irregular
transform costs $O(n_{\text{obs}} \cdot n_{\text{freqs}})$ per channel.

Regular fits keep `gradient_kind == "differentiable"` and reject non-default
`frequency_range`, `oversampling`, or `max_frequencies`. Irregular fits report
`gradient_kind == "barrier"` while `forward(values, times, mask)` keeps
gradients in `values` only (with zero gradient on `peak`, `span`, empty
octaves, constant channels, `< 4` distinct-time channels, and masked entries).
Pass `float64` `times` to `forward` to preserve offset precision before
subtracting each item's earliest timestamp.

{class}`lazy.time.CrossChannel` reads irregular long DataFrames with columns
`('time', 'channel', 'value')` directly, without resampling. Fitting on
irregular items locks the layout to irregular frames, infers sorted
`channels_`, `n_channels_`, and `time_unit_` (`"numeric"` or `"seconds"`), and
computes the global unclipped Edelson and Krolik (1988) discrete correlation
function (DCF) directly from observation pairs.

For each unordered channel pair $(a, b)$ with $0 \le a < b < C$, let channel
$a$ have finite observations $(t_{a,i}, x_i)_{i=1}^{n_a}$ with mean $m_a$ and
population standard deviation $s_a$, and channel $b$ have
$(t_{b,j}, y_j)_{j=1}^{n_b}$ with $(m_b, s_b)$, standardized as
$z_{a,i} = (x_i - m_a) / s_a$ and $z_{b,j} = (y_j - m_b) / s_b$. The lag sign
convention matches regular `CrossChannel`: $\Delta t_{ij} = t_{b,j} - t_{a,i}$
is positive when channel $b$ lags channel $a$. For any lag bin $I_k$ with pair
set $P_k = \{(i, j) : \Delta t_{ij} \in I_k\}$ and count
$M_k = \lvert P_k \rvert \ge \text{min\_pairs}$ (`min_pairs=2` by default):

$$
\mathrm{DCF}_k =
\frac{1}{M_k} \sum_{(i, j) \in P_k} z_{a,i}\,z_{b,j}.
$$

Because each channel is normalized globally by its full-series $(m, s)$ and
bins are unclipped, a DCF bin value can fall outside $[-1, 1]$. Duplicate
timestamps within a channel are retained without collapsing. On evenly spaced
grids, bin 0 (`corr0`) matches regular `CrossChannel` as long as `lag_step_`
stays below twice the sampling step (up to `n = 512` evenly spaced samples at
the default `max_lag_bins=128`; above that, the cap widens bin 0 so `corr0`
averages lags up to `lag_step_ / 2`). Nonzero linear bins are unbiased averages
over overlapping pairs rather than biased $1/n$ FFT correlations.

With `lag_range=None`, $\tau_{\text{lo}}$ is the context median consecutive
distinct within-channel gap (falling back to pooled distinct gaps), and
$\tau_{\max} = \max(\tau_{\text{lo}},\, 0.5 \cdot T_{\text{ref}})$ where
$T_{\text{ref}}$ is the median positive within-channel context span. Pass
`lag_range=(low, high)` (numeric or timedeltas matching `time_unit_`) to
override these bounds; an all-missing irregular context requires `lag_range`
and sets `channels_=(0,)`, matching `Resample` and `Statistics`.

`CrossChannel` fits two symmetric grids around lag 0:

1. A fine linear grid (`lag_step_`, `lag_grid_`) with centers
   $\tau_k = k\,\Delta\tau$ for $k = -K, \dots, 0, \dots, +K$ and half-edges
   $e_k = (k + 0.5)\Delta\tau$, where
   $K = \max(1, \min(\text{max\_lag\_bins}, \lfloor r + 10^{-9}\max(1, r) \rfloor))$
   ($r = \tau_{\max} / \tau_{\text{lo}}$, `max_lag_bins=128`, widening
   $\Delta\tau = \tau_{\max} / \text{max\_lag\_bins}$ if capped). The central
   bin gives `corr0`, while `xcorr_peak` and `xcorr_lag` pick the signed bin
   maximizing $\lvert \mathrm{DCF}_k \rvert$ (ties break toward smaller
   $\lvert \tau_k \rvert$, positive before negative; an exact tie between $+k$
   and $-k$ therefore picks $+k$, so `xcorr_lag` is not mirrored under channel
   swap at exact ties even though bin counts and DCF values are).
2. `n_lags` signed geometric profile bins per side (`lag_edges_` of length
   `n_lags + 1`, `n_lags=4` by default) from $e_0 = \Delta\tau / 2$ up to
   $\tau_{\max}$ (starting the geometric spacing at $1.5\,\Delta\tau$ when
   $\tau_{\max} > 1.5\,\Delta\tau$, so `dcf_pos0` and `dcf_neg0` overlap the
   linear bins at $+\Delta\tau$ and $-\Delta\tau$), yielding
   `dcf_neg0..{n_lags - 1}` and `dcf_pos0..{n_lags - 1}` ordered outward from
   lag 0. Unlike `Statistics`'s open last bin, these profile bins stop at half
   the median span because few pairs remain beyond that lag and the estimate
   becomes noisy.

For every positive edge $e > 0$, positive and negative bin boundaries compare
with swap-symmetric tolerances
$\text{tol}_+(e, t_a) = 10^{-8} e + 8\varepsilon_{\text{f64}}\max(\lvert t_a \rvert, \lvert t_a + e \rvert)$
and
$\text{tol}_-(e, t_a) = 10^{-8} e + 8\varepsilon_{\text{f64}}\max(\lvert t_a \rvert, \lvert t_a - e \rvert)$
so exact edge ties stay in the same bin across constant time shifts and under
channel swap $(a, b) \leftrightarrow (b, a)$. Central bin 0 is closed
$[-e_0, +e_0]$, positive bins are $(e_{k-1}, e_k]$, and negative bins are
$[-e_k, -e_{k-1})$. Columns are emitted per pair, followed by per-channel
`mean` and `scale` (unprefixed when $C = 1$), then one trailing unprefixed
item-level `span` column; total width is
$(2 n_{\text{lags}} + 3)\,C(C - 1) / 2 + 2C + 1$.

Unobserved channels (with one {class}`~lazy.LazyWarning` per call), constant
or single-point channels (for pairs only, because the unbinned DCF is $0/0$;
regular `CrossChannel` keeps `0`), and bins with fewer than `min_pairs` pairs
are `NaN`; if no linear bin meets `min_pairs`, `xcorr_peak` and `xcorr_lag` are
`NaN`. Populated bins with true zero correlation stay `0`. Every non-missing
row is cached and checked for overflow before undefined cells become `NaN`.
Single-channel irregular fits emit a {class}`~lazy.LazyWarning` and return only
`mean`, `scale`, and `span`. One irregular transform costs
$O(C^2 (K + n_{\text{lags}})\,n \log n)$ time per item and
$O((K + n_{\text{lags}})\,n_a)$ memory per pair (bounded and linear in $n$,
not $O(n^2)$).

Regular fits keep
`gradient_kind == "differentiable"` and reject non-default `n_lags`,
`lag_range`, `max_lag_bins`, or `min_pairs`; irregular fits reject non-default
`n_octaves` and report `gradient_kind == "barrier"` while
`forward(values, times, mask)` keeps gradients in `values` only (with zero
gradient on `xcorr_lag`, `span`, empty bins, constant channels, and masked
entries). Pass `float64` `times` to `forward` to preserve offset precision
before subtracting each item's earliest timestamp.

After `Resample(method="bin")`, downstream classical encoders (including
`Statistics`, `PowerSpectrum`, and `CrossChannel` in
`[Resample(), ...]`) drop or compress non-finite entries in `transform`, so
the time-based columns of regular `Statistics` (`slope`, `autocorrelation`,
and `roughness`) are computed over observed bins with empty bins removed. In
`forward()`, regular classical encoders raise `BarrierError` on non-finite
values, while {class}`lazy.time.Pretrained` accepts interior `NaN` gaps and
trims trailing `NaN` right-padding per channel.

#### Forecasting regular series

For a forecasting task, first give the table the target's last observed value
and a seasonal lag alongside calendar and known covariates before adding a
time-series encoder. On the 35 multi-target tasks of `fev-bench` (8 sources,
161 targets, TabPFN v3.5, 512 time steps of history, up to 512 training rows,
1 seed, scoring the last step of each horizon, with each encoder reduced by
PCA to at most 120 columns;
[#515](https://github.com/biprateep/lazy-tfm/issues/515)), no encoder clearly
improved CRPS over that plain lag table (`tabular`). Reporting source-weighted
CRPS ratios against `tabular` (below 1 is better, with 95% source-cluster
bootstrap intervals):

- The strongest pretrained networks were `timesfm-3.0` (`0.969 [0.925, 1.015]`),
  `tirex` (`0.974 [0.916, 1.035]`), `timesfm-2.5-200m`
  (`0.976 [0.905, 1.057]`), `t0-gamma` (`0.990 [0.925, 1.057]`), and
  `chronos-bolt-small` (`0.998 [0.919, 1.078]`), while `chronos-2`
  (`1.007 [0.931, 1.088]`), `chronos-t5-tiny` (`1.019 [0.929, 1.115]`), and
  `timesfm-2.0-500m` (`1.089 [0.971, 1.246]`) sat at or above `tabular`.
- Adding a classical encoder on top of the lag table worsened CRPS:
  {class}`lazy.time.Statistics` gave `1.254 [1.053, 1.507]` (worse on the 7
  tasks with fewer than 250 training rows, `1.50`, than on the rest, `1.22`),
  {class}`lazy.time.PowerSpectrum` gave `1.158 [1.018, 1.347]`, and
  {class}`lazy.time.CrossChannel` gave `1.204 [1.057, 1.407]`. Against
  `Statistics`, 9 of 10 pretrained networks scored `0.773` to `0.812` (with
  intervals below 1) and `tabular` scored `0.798 [0.663, 0.950]`, so the
  networks' apparent gain over `Statistics` came mainly from `Statistics`'s
  extra columns hurting the lag table.
- Pretrained networks that attend jointly across channels showed no consistent
  gain over per-channel networks after PCA (`timesfm-3.0` against
  `timesfm-2.5-200m`: `0.993 [0.947, 1.033]`).

Because `Statistics` beat every network on PYRREGULAR irregular classification
([#516](https://github.com/biprateep/lazy-tfm/issues/516)) but hurt on
`fev-bench` forecasting, one encoder choice does not suit both kinds of task.

### Spectra

A spectrum is a 1D numeric array of intensities along a fixed wavelength,
frequency or bin axis. Non-finite entries (`NaN` or `inf`) mark masked channels
without trimming or shifting grid indices. An item with no finite entry is
missing (`NaN` row).

{class}`lazy.spectrum.Statistics` extracts 60 domain-agnostic summary features by
default (`n_bins=16`, `n_peaks=3`, `n_troughs=2`). It computes 13 global
coverage, distribution, polynomial continuum trend and roughness features. It
also adds `mean` and `std` relative to the global median and scale within
`n_bins` equal-index regions, plus continuum-subtracted `position`, amplitude
and `prominence` of the top local peaks and troughs. For frozen foundation
embeddings of spectra, see [Pretrained encoders](#pretrained-encoders)
({class}`lazy.spectrum.Pretrained`).

### Images

An image is an array of shape (height, width) or (height, width, channels),
the path of an image file, or a Pillow image. An array keeps its values and
may have any number of channels. A file is read as 8-bit values with 1 (grey),
3 (RGB) or 4 (RGBA) channels, except a file of one channel of more than 8
bits, such as a 16-bit or floating-point TIFF, which keeps its values and is
read with one channel. Every image of a column has `n_channels` channels, and
every pixel is finite, except in an image with no finite pixel, which is a
missing item.

By default, `n_channels=None`, each image is read with its own
channels, as {class}`lazy.image.Pretrained` reads it: an 8-bit file or
Pillow image as RGB, grey included, a file of one channel of more than 8
bits as one channel, and an array as it is, 1 channel for two dimensions and
the length of the last axis for three. `fit` takes the number of the first
image that is not missing, and an image of another number is refused. Set
`n_channels` to read every file in one mode, such as `n_channels=1` for grey.

{class}`lazy.image.Statistics` gives 8 columns per channel: the mean, the
standard deviation, the minimum, the three quartiles and the maximum of the
channel's values, and `gradient`, the mean absolute difference between
neighbouring pixels. It ignores where things are in the image.

{class}`lazy.image.Pixels` keeps where things are. It cuts the image into
`size` by `size` equal cells, and gives the mean of each channel over each
cell. A pixel that straddles two cells counts in each by the area inside it,
so images of different sizes give the same columns, and the mean of the image
is kept.

### Text

A text is one `str`.

{class}`lazy.text.Statistics` gives 8 columns: the numbers of `characters` and
of `words`, the mean `word_length`, the share of the words that are
`distinct`, and the shares of the characters that are `digits`, `uppercase`,
`punctuation` (ASCII's) and `whitespace`. A word is a run of characters
between whitespace.

{class}`lazy.text.Hashing` is scikit-learn's
{class}`~sklearn.feature_extraction.text.HashingVectorizer`. Each n-gram of a
lower-cased text adds or subtracts 1 in the column that its hash names, and
each row is scaled to unit length. A last column, `norm`, keeps the length
the row had, which grows with the text's number of n-grams. By default the n-grams are of 2 to 4
characters inside each word, which suits short texts and tolerates spelling
variants; `analyzer="word"` hashes words. Hashing keeps no vocabulary, so the
encoder stays frozen. A method that learns its vocabulary from the data, such
as TF-IDF, is not an encoder; use scikit-learn's transformer as a pipeline
step for that.

## Your own network

{class}`lazy.encoders.Network` makes an encoder of any `torch.nn.Module`, such
as a network trained elsewhere on images like yours, without a subclass. It
runs the module frozen, in evaluation mode, and gives its output on each item
as the embedding.

```python
encoder = lazy.encoders.Network(cnn)  # cnn: (n, bands, height, width) -> (n, d)
lazy.Tabularizer({"cutout": encoder})
```

- **Items.** `modality` says what the module reads: `"image"` (the default),
  `"spectrum"`, `"time"` or `"text"`. An image is read as its array, with any number of
  bands, such as five bands of fluxes, with no stretch and no resizing.
  `preprocess` maps a batch to the module's input, and `output` picks the
  embedding from its output; the class's reference gives their defaults.
- **Gaps.** A value of a series that is not finite is a gap. With
  `missing="interpolate"`, the default, the module reads the series with
  each gap filled linearly between the nearest finite values before and after
  it in its channel, and with an end held at the nearest finite value, as
  {func}`numpy.interp` fills it. Training and the gradient read the same
  filled series: a filled value is a fixed linear function of its finite
  neighbours, so its attribution goes to them.

  A series of which a channel
  has no finite value, such as a light curve with no observation in one
  passband, has nothing to fill that channel from: it is a missing item,
  with a row of `NaN`, which `fit` and training pass over, and `transform`
  warns once of how many it found. `missing="refuse"` raises an error at
  any gap instead. An image must have finite pixels, whatever `missing`
  says, since a fill along one axis would depend on the image's
  orientation.
- **Gradients.** If `preprocess`, the module and `output` are written in
  torch, a gradient reaches the pixels or the values of a series, and
  {func}`lazy.interp.explain` attributes them. Otherwise the encoder is a
  barrier.
- **Cache.** The key holds a digest of the module: each submodule's path,
  class, `extra_repr()` and simple attributes (numbers, strings, tensors, arrays,
  torch types, enums, tuples and lists of these, classes and functions of a module), and
  every weight and buffer; and the names of `preprocess` and `output`, which
  must then be functions of a module. Forward hooks and other attributes, such
  as config objects, are not keyed. With a cache, a submodule class defined in
  a function, or a `forward` set on an instance, raises `TypeError` at the first `transform`; pass
  `cache=False` for such a module. An edit of a class or function that keeps
  its name keeps the key, so `cache` is off by default.

### Training it on the context

By default `Network` does not train the module. With `train`, `fit` first
trains its copy of the module on the items and targets it gets, then freezes
it. In a pipeline, the {class}`~lazy.Tabularizer` passes the context's targets
to each encoder's `fit`; augmentations do not get them. {class}`lazy.encoders.Supervised` is the trainer that
lazy provides: a temporary linear head predicts the bin of each target, among
`n_bins` bins of equal count, and is dropped after training. AdamW trains the
module and the head together, and early stopping on a held-out share of the
context keeps the best weights. When `fit` receives class targets (strings,
booleans, pandas categoricals, or targets from a pipeline ending in a
classifier), `Supervised` classifies those classes directly instead of binning,
with a stratified validation split.

```python
encoder = lazy.encoders.Network(
    cnn, train=lazy.encoders.Supervised(epochs=50), random_state=0
)
```

- **In-sample features.** The context's embeddings come from a network trained
  on those same rows, so they fit the context better than a query's embeddings
  do. The held-out share limits this, but does not remove it. On photometric
  redshifts from galaxy images, features of a network trained on the context
  itself kept almost all of the gain of a network trained on other galaxies
  ([#578](https://github.com/biprateep/lazy-tfm/issues/578)).
- **Your own trainer.** `train` is any function `train(network, items, y,
  random_state)` that changes the weights in place. `network` is a torch module
  that maps a batch (a tensor of items of one shape, or a list of texts) to
  their embeddings on the autograd graph; its parameters are those of the copy.
  The class's reference gives the details.
- **Seeds.** `random_state` seeds the trainer. A Tabularizer with a seed sets it
  when it is `None`. Dropout, batch normalization and some GPU operations are
  not seeded by it, so two fits can still differ.
- **Frozen parts.** A parameter whose `requires_grad` is `False` in the module
  you pass stays as it is, so you can freeze a pretrained backbone and train
  only the last layers.
- **Without targets.** `fit` without `y` calls `train` with `y=None`, for a
  trainer that needs no target. `Supervised` needs them.
- **Cache.** The digest of the trained weights keys the embeddings. A network
  trained again, on other rows or with another seed, has other weights, so the
  cache saves work only within one fit.

## The cache

Every encoder takes `cache`. With `cache=True`, the row of each item is filed
on disk and never computed twice ({doc}`../adding_an_encoder` describes the
files). The pretrained encoders default to `cache=True`, so a cross-validation
or a second session runs each network once per item. The classical encoders
default to `cache=False`: computing a row costs less than reading its file.
`image.Pretrained` caches every statistic of each band with the network's
embedding, and `append` chooses among them after the cache, so a change of
`append` runs no network again.
