# Installation

`lazy-tfm` needs Python 3.12 or newer. A plain install includes the grid,
metrics, datasets and the default TabPFN backend (on PyTorch), while
`matplotlib` plotting helpers and the other foundation-model backends and
encoders are optional extras:

```console
pip install lazy-tfm               # grid, metrics, datasets and the default TabPFN backend
pip install 'lazy-tfm[plotting]'   # + matplotlib for diagnostic and attribution figures
pip install 'lazy-tfm[tabicl]'     # + the TabICLv2 backend
pip install 'lazy-tfm[tabfm]'      # + the TabFM backend
pip install 'lazy-tfm[limix]'      # + the LimiX-2 backend's dependencies
pip install 'lazy-tfm[kumo]'       # + the Kumo Tabular backend's dependencies
pip install 'lazy-tfm[causilo]'    # + the Causilo backend
pip install 'lazy-tfm[exaone]'     # + the EXAONE Tabular backend's dependencies
pip install 'lazy-tfm[tabpoint]'   # + the TabPOINT backend's dependencies (noncommercial license)
pip install 'lazy-tfm[encoders]'   # + the pretrained encoders of images, spectra, text and time series
pip install 'lazy-tfm[tirex]'      # + the encoders and TiRex, whose package's licence restricts commercial use
pip install 'lazy-tfm[tfc-t0]'     # + the encoders and t0-gamma (Apache-2.0)
pip install 'lazy-tfm[multabench]' # + MulTaBench's datasets of text and images
pip install 'lazy-tfm[qp]'         # + qp interoperability (to_qp / from_qp, for RAIL)
pip install 'lazy-tfm[all]'        # + everything above but tirex and tabpoint (includes tfc-t0)
```

`[tabpfn]` remains as an empty compatibility alias (`pip install 'lazy-tfm[tabpfn]'`
still resolves without error). With [uv](https://docs.astral.sh/uv/), use
`uv add lazy-tfm` in a project or `uv pip install` in an environment. The
wheel is pure Python, so it installs the same way on Linux, macOS and Windows.

:::{note}
The package is installed as `lazy-tfm` and imported as `lazy`. An unrelated
PyPI package, [`lazy`](https://pypi.org/project/lazy/), also installs a
top-level `lazy`, and the one installed last overwrites the files of the
other, so keep it out of the environment. If both were installed, run
`pip uninstall lazy lazy-tfm` and then `pip install lazy-tfm`.
:::

## PyTorch and GPUs

The default installation pulls PyTorch through `tabpfn`. On Linux, the default
PyPI PyTorch wheel includes CUDA libraries (several GB) and suits most
machines with an NVIDIA GPU; on CPU-only Linux machines you can install
CPU-only PyTorch instead:

```console
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install lazy-tfm
```

Or with `uv`:

```console
uv pip install --torch-backend cpu lazy-tfm
```

Make sure to check the compatibility of the PyTorch version with your system
before installing.

The `encoders` extra installs torchvision too, which transformers' image
networks import. Each torchvision release is built for one torch release:

| torch | torchvision |
| ----- | ----------- |
| 2.9.1 | 0.24.1 |
| 2.10 | 0.25 |
| 2.14, 2.16 | 0.29 |

A torchvision built for another torch cannot load its C++ operators, and
`lazy.image.Pretrained` then raises an `ImportError` that names both
versions. Install the two as a pair: if you install torch from another
index, such as PyTorch's own for a CUDA version, install torchvision from
it in the same command. torchvision 0.29.2 declares `torch>=2.14.0` and loads with the tested torch
2.14 and 2.16 releases (torch 2.16.0 is locked in `uv.lock`); if a later torch
release breaks torchvision's C++ operators, pin torch and torchvision to a
matching pair.

Every model chooses its device when it is fitted (`device="auto"` selects
CUDA if it is available, then an Apple silicon GPU (`"mps"`), and the CPU
otherwise), and passing `device="cuda"` explicitly on a machine without CUDA
raises an error. On a Mac, PyTorch's wheel from PyPI already supports the
Apple GPU; {doc}`guide/hardware` states what runs there and on AMD GPUs.

## Specific backend installation notes

PyPI cannot install everything four of the backends need. After installing
their extras, `lazy setup` completes TabFM, LimiX-2 and EXAONE Tabular, and is
safe to run again:

```console
lazy setup
```

- **TabFM.** The extra installs TabFM's PyPI release, which has no KV-cache
  API. `lazy setup`
  replaces it with the repository build, at the commit `lazy` was validated
  on. Without it, `fit` warns with a `TabFMPerformanceWarning`. When the
  environment is a uv project's own (its `.venv`), `uv sync` would put the
  release back, so add the build to the project instead, in the same command
  as `lazy-tfm`; `lazy setup` is then not needed for TabFM:

  ```console
  uv add 'lazy-tfm[tabfm]' 'tabfm[pytorch] @ git+https://github.com/google-research/tabfm@e546c6c5305ca589091d3836947e2a8508b4b0ee'
  ```

  In the environment of a uv project that already has `lazy-tfm`,
  `lazy setup` prints the `uv add` command to run rather than installing a
  build `uv sync` would undo, and it exits with an error until the command
  is run. In any other environment, including one used from inside a uv
  project's directory, it installs the build.
- **LimiX-2.** `lazy` downloads the code of LimiX (~10 MB) at the
  validated commit on first use, into its cache, without installing it.
  `lazy setup` or `lazy.download_checkpoint("limix")` does this ahead of
  time, for a machine without a network (see
  {doc}`guide/clusters`). `lazy` checks the cached code against a hash of
  that commit before running it. To use your own checkout instead, set
  `LAZY_LIMIX_SRC` to it; `lazy` runs a checkout as it is. On a CUDA
  device, LimiX needs `triton`, which PyTorch installs on Linux only; on a
  CPU it runs on Linux, macOS and Windows.
- **Kumo Tabular.** The extra installs NVIDIA's `structured-data-models`
  package from PyPI; see {doc}`models/kumo`.
- **Causilo.** The extra installs Nums AI's `causilo` package from PyPI.
  lazy fetches the weights from the pinned revisions itself; see
  {doc}`models/causilo`.
- **EXAONE Tabular.** `lazy` downloads the creators' code (~3 MB) as it does
  LimiX's, on first use or ahead of time with `lazy setup` or
  `lazy.download_checkpoint("exaone")`, and checks it against a hash. To use
  your own checkout instead, set `LAZY_EXAONE_SRC` to it. The code uses
  `triton` on an NVIDIA GPU where it is installed, and runs without it
  otherwise; see {doc}`models/exaone`.
- **TabPOINT.** `lazy` downloads the creators' code on first use, after a
  warning that states its noncommercial license. To download it ahead of time,
  run `lazy setup tabpoint`, since `lazy setup` alone skips code under such a
  license. `LAZY_TABPOINT_SRC` names a checkout of your own. The creators
  approve each request for the weights, so ask for access and log in to Hugging
  Face first; see {doc}`models/tabpoint`.

## Listing and downloading checkpoints

`lazy models` lists every pinned checkpoint, marks each backend's default
version, and says whether the weights are in the local cache. It uses no
network. `lazy download` fetches the weights of the checkpoints named, as
{func}`lazy.download_checkpoint` does, and prints any license notice. It exits
with status 2, and downloads nothing, when a name or version is unknown:

```console
lazy models
lazy download tabpfn:v2.5 tabicl
```

TabPFN v2 to v3, TabICL, Causilo, Kumo Tabular and EXAONE Tabular classify with
separate weights of their own, pinned with `:classifier` keys
(`tabpfn:v2:classifier`, `tabpfn:v2.5:classifier`, `tabpfn:v2.6:classifier`,
`tabpfn:v3:classifier`, `tabicl:v2:classifier`, `causilo:v1.0:classifier`,
`causilo:v1.5:classifier`, `kumo:v1-small:classifier`,
`kumo:v1-medium:classifier`, `kumo:v1-large:classifier`,
`exaone:v1.5:classifier`, `exaone:v1.5-fast:classifier`), which `lazy models`
lists right after each version. `lazy download <name>` fetches both the
regressor's and classifier's weights together so a compute node with no network
can run either task; in Python, call {func}`lazy.download_checkpoint` with both
keys if both tasks are needed. TabPFN v3.5 and v3.5-fast, TabFM, LimiX-2
and TabPOINT classify with the same checkpoint file they use for regression.

## Installation from source

```console
git clone https://github.com/biprateep/lazy-tfm
cd lazy-tfm
uv sync --extra all
```

This installs the package in editable mode with every dependency pinned by
`uv.lock`, including the repository build of TabFM. See {doc}`contributing`
for the development workflow.
