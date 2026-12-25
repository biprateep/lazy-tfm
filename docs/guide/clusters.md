# Clusters, caches and offline use

No cache location is fixed in the package and the device is chosen at run
time, so a laptop and a cluster node run the same code. The table lists the
default cache of each kind of file and the environment variables that override
it:

| What                 | Default location                                        | Override                             |
| -------------------- | ------------------------------------------------------- | ------------------------------------ |
| Pretrained weights   | `~/.cache/huggingface/hub`                              | `HF_HOME`                            |
| Benchmark catalogs   | `$XDG_CACHE_HOME/lazy-tfm`, else `%LOCALAPPDATA%\lazy-tfm` on Windows and `~/.cache/lazy-tfm` elsewhere | `LAZY_DATA_HOME`, else `XDG_CACHE_HOME` |
| LimiX's source       | `limix/` in the catalogs' directory                     | `LAZY_LIMIX_SRC` (a checkout), else as the catalogs |
| EXAONE Tabular's source | `exaone/` in the catalogs' directory                | `LAZY_EXAONE_SRC` (a checkout), else as the catalogs |
| TabPOINT's source    | `tabpoint/` in the catalogs' directory                  | `LAZY_TABPOINT_SRC` (a checkout), else as the catalogs |
| Encoder embeddings   | `embeddings/v1/` in the catalogs' directory             | an encoder's `cache=` directory, else as the catalogs |

Compute nodes often have no outbound network access. We recommend warming the
caches on a login node and then running with downloads disabled, so that a
missing file raises an immediate error rather than a hang:

```python
from lazy import download_checkpoint, is_cached
from lazy.datasets import fetch_dc1, fetch_hsc_grid

download_checkpoint("tabpfn", "v3.5")   # on the login node
fetch_dc1()
fetch_hsc_grid()                        # only for fetch_dc1_biased

is_cached("tabpfn", "v3.5")             # on the compute node: True
fetch_dc1(download_if_missing=False)
```

For LimiX-2, EXAONE Tabular and TabPOINT, `download_checkpoint` also fetches
the model's source, which is not on PyPI, and `is_cached` checks for both.
Setting `HF_HUB_OFFLINE=1` on the compute node has the same effect for the
weights and also stops the source from being downloaded. The checkpoint that a
model loads is exactly the one {func}`~lazy.models.download_checkpoint` fetches
(see {doc}`reproducibility`), so warming the cache cannot prefetch the wrong
file.

For Kumo Tabular, `download_checkpoint("kumo")` fetches only the weights:
NVIDIA's `structured-data-models` package comes with the `kumo` extra, so
install it on a node with a network, like any other package.
