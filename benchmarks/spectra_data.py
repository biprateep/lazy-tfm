# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Reproducible dataset builder for the #582 SDSS and DESI spectra benchmark.

Builds the exact 5,000-galaxy SDSS and DESI datasets consumed by
``benchmarks/spectra_study.py`` from pinned Hugging Face Hub revisions,
without downloading Legacy Surveys image cutouts for DESI. Building
``--survey desi`` from Hugging Face requires
``pip install lsdb==0.12.0 hats==0.12.0`` because cross-match ordering
depends on those exact versions. Every build finishes by checking row
identifiers, array shapes, dtypes, byte SHA-256 digests, and column sums
against the pinned reference fingerprints and exiting non-zero on any
mismatch.

Usage::

    python benchmarks/spectra_data.py --survey sdss --out sdss_data
    python benchmarks/spectra_data.py --survey desi --out desi_data
    python benchmarks/spectra_data.py --survey sdss --out sdss --verify-only
    python benchmarks/spectra_data.py --survey desi --out desi --verify-only
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import concurrent.futures as cf
import datetime
import hashlib
import json
import math
import pathlib
import platform
from typing import Any

import numpy as np
import pandas as pd

SDSS_REPO = "UniverseTBD/mmu_sdss_sdss"
SDSS_REVISION = "da175ca9bb931f4301ab950431922ba9f99089ba"
SDSS_SUBDIR = "mmu_sdss_sdss/dataset"
SDSS_SEED = 582
SDSS_N_PATCHES = 25
SDSS_PER_PATCH = 200
SDSS_MAX_BYTES = 850_000_000
SDSS_MIN_PATCH_ROWS = 300
SDSS_MAX_PATCH_ROWS = 1200
SDSS_SPEC_FIELDS: tuple[str, ...] = ("flux", "ivar", "lambda", "mask")
SDSS_SCALAR_COLS: tuple[str, ...] = (
    "object_id",
    "ra",
    "dec",
    "Z",
    "Z_ERR",
    "ZWARNING",
    "VDISP",
    "VDISP_ERR",
    "SPECTROFLUX_U",
    "SPECTROFLUX_G",
    "SPECTROFLUX_R",
    "SPECTROFLUX_I",
    "SPECTROFLUX_Z",
    "SPECTROFLUX_IVAR_U",
    "SPECTROFLUX_IVAR_G",
    "SPECTROFLUX_IVAR_R",
    "SPECTROFLUX_IVAR_I",
    "SPECTROFLUX_IVAR_Z",
)
SDSS_PATCH_PATHS: tuple[str, ...] = (
    "Norder=4/Dir=0/Npix=322.parquet",
    "Norder=4/Dir=0/Npix=1960.parquet",
    "Norder=4/Dir=0/Npix=288.parquet",
    "Norder=4/Dir=0/Npix=1178.parquet",
    "Norder=4/Dir=0/Npix=32.parquet",
    "Norder=4/Dir=0/Npix=2297.parquet",
    "Norder=4/Dir=0/Npix=265.parquet",
    "Norder=4/Dir=0/Npix=1756.parquet",
    "Norder=4/Dir=0/Npix=1076.parquet",
    "Norder=4/Dir=0/Npix=583.parquet",
    "Norder=4/Dir=0/Npix=275.parquet",
    "Norder=4/Dir=0/Npix=1213.parquet",
    "Norder=4/Dir=0/Npix=1720.parquet",
    "Norder=4/Dir=0/Npix=341.parquet",
    "Norder=4/Dir=0/Npix=1773.parquet",
    "Norder=4/Dir=0/Npix=1216.parquet",
    "Norder=4/Dir=0/Npix=1175.parquet",
    "Norder=4/Dir=0/Npix=636.parquet",
    "Norder=4/Dir=0/Npix=2299.parquet",
    "Norder=4/Dir=0/Npix=380.parquet",
    "Norder=4/Dir=0/Npix=1195.parquet",
    "Norder=4/Dir=0/Npix=711.parquet",
    "Norder=4/Dir=0/Npix=1738.parquet",
    "Norder=4/Dir=0/Npix=298.parquet",
    "Norder=4/Dir=0/Npix=1077.parquet",
)
SDSS_EXPECTED: dict[str, Any] = {
    "n_parts": 25,
    "n_rows": 5000,
    "total_pixels": 19310400,
    "ids_sha256": (
        "bed74048fcae238476735a3ae3cf0b5aac1a30a06610d625bd5f8cae7a2d2897"
    ),
    "sums": {
        "Z": 724.2075298400596,
        "VDISP": 757368.6694355011,
        "VDISP_ERR": 90134.76373291016,
        "flux": 253751010.1781285,
        "ivar": 31410225.155922547,
        "lambda": 117890907166.92383,
    },
    "mask_sum": 1702138,
}

DESI_REPOS: dict[str, tuple[str, str]] = {
    "legacysurvey": (
        "hugging-science/mmu_legacysurvey_dr10_south_21",
        "mmu_legacysurvey_dr10_south_21",
    ),
    "desi": ("UniverseTBD/mmu_desi_edr_sv3", "mmu_desi_edr_sv3"),
    "provabgs": ("UniverseTBD/mmu_desi_provabgs", "mmu_desi_provabgs"),
}
DESI_REVISIONS: dict[str, str] = {
    "legacysurvey": "982f321784d8daf2a5f983eb3ec560f31b90d667",
    "desi": "9fd88ba48233cb9857701ce802a7eade2d4c4a88",
    "provabgs": "a50ea5c2baacfea8d88c48baf78bd9c507c2f525",
}
DESI_TARGET = 5000
DESI_SEED = 42
DESI_FACTOR = 6.0
DESI_SLACK = 0.06
DESI_RADIUS_ARCSEC = 1.0
DESI_Z_RANGE: tuple[float, float] = (0.01, 0.6)
DESI_MIN_GOOD_SPEC = 0.8
DESI_IMG_COLS: tuple[str, ...] = (
    "object_id",
    "image.flux",
    "image.mask",
    "image.band",
    "image.psf_fwhm",
    "image.scale",
)
DESI_SPEC_COLS: tuple[str, ...] = (
    "object_id",
    "spectrum.flux",
    "spectrum.ivar",
    "spectrum.mask",
    "spectrum.lambda",
)
DESI_LS_COLS: tuple[str, ...] = (
    "ra",
    "dec",
    "object_id",
    "EBV",
    "FLUX_G",
    "FLUX_R",
    "FLUX_I",
    "FLUX_Z",
    "FLUX_W1",
    "FLUX_W2",
    "FLUX_W3",
    "FLUX_W4",
    "SHAPE_R",
    "SHAPE_E1",
    "SHAPE_E2",
)
DESI_CATALOG_COLS: tuple[str, ...] = (
    "ra",
    "dec",
    "object_id",
    "Z",
    "ZERR",
    "ZWARN",
    "EBV",
    "FLUX_G",
    "FLUX_R",
    "FLUX_Z",
    "FLUX_IVAR_G",
    "FLUX_IVAR_R",
    "FLUX_IVAR_Z",
    "FIBERFLUX_G",
    "FIBERFLUX_R",
    "FIBERFLUX_Z",
)
DESI_PV_COLS: tuple[str, ...] = (
    "ra",
    "dec",
    "object_id",
    "LOG_MSTAR",
    "AVG_SFR",
    "Z_HP",
    "Z_MW",
    "TAGE_MW",
    "ZERR",
    "TSNR2_BGS",
    "MAG_G",
    "MAG_R",
    "MAG_Z",
    "MAG_W1",
    "FIBMAG_R",
    "PROVABGS_Z_MAX",
    "PROVABGS_W_ZFAIL",
    "PROVABGS_W_FIBASSIGN",
)
DESI_STUDY_CATALOG_COLS: tuple[str, ...] = (
    "_healpix_29",
    "Z_desi",
    "LOG_MSTAR_pv",
    "AVG_SFR_pv",
    "FLUX_G_ls",
    "FLUX_R_ls",
    "FLUX_I_ls",
    "FLUX_Z_ls",
    "FLUX_W1_ls",
    "FLUX_W2_ls",
    "FLUX_G_desi",
    "FLUX_R_desi",
    "FLUX_Z_desi",
    "FLUX_IVAR_G_desi",
    "FLUX_IVAR_R_desi",
    "FLUX_IVAR_Z_desi",
    "SHAPE_R_ls",
    "SHAPE_E1_ls",
    "SHAPE_E2_ls",
    "EBV_ls",
)
# Pinned ``object_id_desi`` rows excluded by the central-96 px Legacy Surveys
# image-coverage cut in the original multimodal build. Pinning them lets this
# spectra-only builder reproduce the exact 5,000-galaxy DESI benchmark sample
# without downloading ~8.3 GB of image cutouts.
DESI_IMAGE_CUT_EXCLUDED_IDS: tuple[str, ...] = (
    "39627781708976876",
    "39627781708976899",
    "39627781708977202",
    "39627781713166431",
    "39627781713166685",
    "39627781713166792",
    "39627781713167224",
    "39627781713167253",
    "39627781713167721",
    "39627781713167734",
    "39627781713167771",
    "39627781713168190",
    "39627781713169015",
    "39627781713170056",
    "39627781713170604",
    "39627781713170651",
    "39627781713170957",
    "39627781713170964",
    "39627781713171024",
    "39627781713171092",
    "39627781713171154",
    "39627781713171726",
    "39627781717360873",
    "39627781717361062",
    "39627781721555271",
    "39627781721555806",
    "39627781721556782",
    "39627781721557262",
    "39627781721557357",
    "39627781721557528",
    "39627781721557952",
    "39627781721557959",
    "39627781721558088",
    "39627781721558692",
    "39627787748771251",
    "39627787748771613",
    "39627787748771931",
    "39627787748772170",
    "39627787748773029",
    "39627787748773120",
    "39627787748773171",
    "39627787748773394",
    "39627787748773466",
    "39627787748773738",
    "39627787748774045",
    "39627787748774842",
    "39627787748775015",
    "39627787748775466",
    "39627787752965250",
    "39627787752965650",
    "39627787752965997",
    "39627787757159013",
    "39627787757159926",
    "39627787757160817",
    "39627788310810173",
    "39627793792767729",
    "39627794350606368",
    "39627794350607327",
    "39627794350608214",
    "39627794354799131",
    "39627794354801452",
    "39627794354801563",
    "39627794354801604",
    "39627794354801620",
    "39627794354801853",
    "39627794354802017",
    "39627794354802611",
    "39627794354804157",
    "39627794354804192",
    "39627794358993666",
    "39627799887090284",
    "39627799887090489",
    "39627799899672901",
    "39627799899673433",
    "39627800390405081",
    "39627800394596851",
    "39627805373238369",
    "39627805373239839",
    "39627805373240462",
    "39627805931080584",
    "39627811408843691",
    "39627811413034426",
    "39627811413034959",
    "39627896913924461",
    "39627896913925006",
    "39627896913925199",
    "39627896913925239",
    "39627896913925594",
    "39627896922311921",
    "39627896922311940",
    "39627902932748408",
    "39627902932748635",
    "39627902932748847",
    "39627902932749066",
    "39627902932751182",
    "39627902936941343",
    "39627902936942304",
    "39627902936942306",
    "39627902936942648",
    "39627902936943297",
    "39627902936943480",
    "39627902936943557",
    "39627902936943582",
    "39627902936943883",
    "39627902936943968",
    "39627902936945953",
    "39627902941135003",
    "39627902941135071",
    "39627902941135277",
    "39627902941135464",
    "39627902941136832",
    "39627902941136984",
    "39627908959961458",
    "39627908959962880",
    "39627908959964394",
    "39628340553844346",
    "39628346094520367",
    "39628346094520369",
    "39628346098714697",
    "39628346098716886",
    "39628346098716916",
    "39628351626807996",
    "39628351626808888",
    "39628351626808925",
    "39628351631002411",
    "39628351631002453",
    "39628351635194874",
    "39628351635195835",
    "39628357154900475",
    "39628357163287878",
    "39628357163289864",
    "39628362662019730",
    "39628362662020880",
    "39628362662022602",
    "39628362662022731",
    "39628362666217969",
    "39628362666218014",
    "39628362670410169",
    "39628368160754343",
    "39628368160754375",
    "39628368164950241",
    "39628368164950304",
    "39628368164950496",
    "39628411760544370",
    "39628411760544926",
    "39628411760545973",
    "39628411760546422",
    "39628411764736177",
    "39628411764737113",
    "39628411764737319",
    "39628411764737598",
    "39628411764738089",
    "39628411764738202",
    "39628411764738246",
    "39628411764738762",
    "39628411764739559",
    "39628411764740002",
    "39628417158613958",
    "39628417158613976",
    "39628417158614194",
    "39628417158614309",
    "39628417158614338",
    "39628417158614368",
    "39628417158615439",
    "39628417162805790",
    "39628417162806171",
    "39628417162808831",
    "39628417162809872",
    "39628417162810522",
    "39628417167000688",
    "39628417167000745",
    "39628417167001725",
    "39628417167003961",
    "39628417167004073",
    "39628422548292568",
    "39628422548292573",
    "39628422548294634",
    "39628422548294678",
    "39628422548294768",
    "39628422552486266",
    "39628422552486790",
    "39628422552487694",
    "39628422552488154",
    "39628422552490383",
    "39628422556680886",
    "39628422556682232",
    "39628427921197326",
    "39628427921197615",
    "39628427925389980",
    "39628427925390868",
    "39628427925393436",
    "39628427925393437",
    "39628427925393657",
    "39628427925394014",
    "39628438591508924",
    "39628438595699744",
    "39628443926662275",
    "39628443926662489",
    "39628443926662991",
    "39628443926663017",
    "39628443930855208",
    "39628443935049611",
    "39628449249234306",
    "39628449249234608",
    "39628449249234637",
    "39628449249234805",
    "39628449249235150",
    "39628449249235725",
    "39628449253429901",
    "39628449257619956",
    "39628449257620357",
    "39628449257620386",
    "39628449257621651",
    "39628449257623513",
    "39628454567609078",
    "39628454567609259",
    "39628454567611155",
    "39628454567612812",
    "39628454571803075",
    "39628454571803497",
    "39628454571803547",
    "39628454571804687",
    "39628454571804804",
    "39628454571804879",
    "39628454571806810",
    "39628454571807173",
    "39628459865015525",
    "39628459865015568",
    "39628459865017217",
    "39628459865017822",
    "39628459865019813",
    "39628465145643953",
    "39628465145646349",
    "39628465145647378",
    "39628465145647869",
    "39628470417885687",
    "39628470417886043",
    "39628470417888304",
)
DESI_EXPECTED: dict[str, Any] = {
    "n_rows": 5000,
    "ids_sha256": (
        "1353eddaed4ad7080cdad107c279d4272acceda7b44cfae1f6a0650d1ce6bec5"
    ),
    "ls_ids_sha256": (
        "1b304a7381166bb5903ccc027e253578fa21d7f5d8535ab0b4b14a59e80e5e97"
    ),
    "arrays": {
        "spectra_flux.npy": {
            "shape": [5000, 7781],
            "dtype": "float32",
            "bytes_sha256": (
                "7e45266dfda3710973fa50a20bf5a2dc"
                "57763f26110339615c4e2196044cca08"
            ),
            "sum": 107683303.83537082,
        },
        "spectra_ivar.npy": {
            "shape": [5000, 7781],
            "dtype": "float32",
            "bytes_sha256": (
                "322686f485b6fe92d74db0b7f59f77f4"
                "7c706dce954f7aec88152f46e2a58069"
            ),
            "sum": 156163872.04015833,
        },
        "spectra_mask.npy": {
            "shape": [5000, 7781],
            "dtype": "bool",
            "bytes_sha256": (
                "2d873b0892fa09b41226134869fac059"
                "0ccab1121cb9dcba1b5a6b496eb8bbc0"
            ),
            "sum": 47237,
        },
        "spectra_wave.npy": {
            "shape": [7781],
            "dtype": "float64",
            "bytes_sha256": (
                "b2e5fffd8ea000c0dc7839d38f4919b4"
                "20158c86344164c1e777db95e219c986"
            ),
            "sum": 52226072.0,
        },
    },
    "catalog_sums": {
        "_healpix_29": 7.765040933749033e21,
        "Z_desi": 1183.9536215979606,
        "LOG_MSTAR_pv": 53395.65571451187,
        "AVG_SFR_pv": 16056.116772031177,
        "FLUX_G_ls": 81417.40941011906,
        "FLUX_R_ls": 190077.9980738163,
        "FLUX_I_ls": 273776.3686671257,
        "FLUX_Z_ls": 345932.88329410553,
        "FLUX_W1_ls": 347857.62201714516,
        "FLUX_W2_ls": 244855.54659745097,
        "FLUX_G_desi": 81900.84718000889,
        "FLUX_R_desi": 191109.6337852478,
        "FLUX_Z_desi": 348026.60378170013,
        "FLUX_IVAR_G_desi": 1793691.5843930244,
        "FLUX_IVAR_R_desi": 527634.229603827,
        "FLUX_IVAR_Z_desi": 148966.68214601278,
        "SHAPE_R_ls": 7295.639939412475,
        "SHAPE_E1_ls": 46.979305706187915,
        "SHAPE_E2_ls": -20.5054669247329,
        "EBV_ls": 100.6957706832327,
    },
}

_SUM_RTOL = 1e-9
_SUM_ATOL = 1e-6


def _sha256_lines(values: Sequence[str]) -> str:
    """Computes SHA-256 hex digest of newline-joined string identifiers."""
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def _array_fingerprint(arr: np.ndarray[Any, Any]) -> dict[str, Any]:
    """Computes format-independent shape, dtype, byte SHA-256, and sum."""
    contig = np.ascontiguousarray(arr)
    digest = hashlib.sha256(contig.tobytes()).hexdigest()
    total: int | float = (
        int(contig.sum())
        if contig.dtype == np.bool_
        else float(contig.astype(np.float64).sum())
    )
    return {
        "shape": [int(dim) for dim in contig.shape],
        "dtype": str(contig.dtype),
        "bytes_sha256": digest,
        "sum": total,
    }


def _check_close(
    label: str,
    actual: float,
    expected: float,
    errors: list[str],
    *,
    rtol: float = _SUM_RTOL,
    atol: float = _SUM_ATOL,
) -> None:
    if not (
        math.isfinite(actual)
        and math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol)
    ):
        errors.append(f"{label}: expected {expected!r}, got {actual!r}")


def _hf_dataset_fs() -> Any:
    """Returns an anonymous ``HfFileSystem`` instance."""
    import huggingface_hub  # noqa: PLC0415

    return huggingface_hub.HfFileSystem(token=False)


def _open_desi_catalog(key: str, **kwargs: Any) -> Any:
    """Opens a pinned DESI/LS/PROVABGS HATS catalog via ``lsdb``."""
    try:
        import hats as _hats  # noqa: F401, PLC0415
        import lsdb  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "Building the DESI survey from Hugging Face requires optional "
            "packages 'lsdb' and 'hats' (match order depends on these "
            "versions). Install them with: "
            "pip install lsdb==0.12.0 hats==0.12.0"
        ) from exc
    repo, _ = DESI_REPOS[key]
    rev = DESI_REVISIONS[key]
    return lsdb.open_catalog(f"hf://datasets/{repo}@{rev}", **kwargs)


def _desi_root(key: str) -> str:
    """Returns the ``HfFileSystem`` root path for one pinned DESI catalog."""
    repo, name = DESI_REPOS[key]
    return f"datasets/{repo}@{DESI_REVISIONS[key]}/{name}"


def _desi_pixel_path(key: str, order: int, pixel: int) -> str:
    """Returns the ``HfFileSystem`` path to one HATS parquet partition."""
    bucket = (int(pixel) // 10_000) * 10_000
    return (
        f"{_desi_root(key)}/dataset/"
        f"Norder={int(order)}/Dir={bucket}/Npix={int(pixel)}.parquet"
    )


def _to_dense(arr: Any, shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    """Converts a fixed-shape nested PyArrow list array to ``(n, *shape)``."""
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.compute as pc  # noqa: PLC0415

    vals = arr
    while pa.types.is_list(vals.type) or pa.types.is_large_list(vals.type):
        vals = pc.list_flatten(vals)
    return vals.to_numpy(zero_copy_only=False).reshape((len(arr), *shape))


def _chunk_bytes(md: Any, rg: int, columns: Sequence[str]) -> int:
    """Returns compressed bytes for ``columns`` inside one parquet group."""
    row_group = md.row_group(rg)
    total = 0
    for col_idx in range(row_group.num_columns):
        col = row_group.column(col_idx)
        top = col.path_in_schema.split(".list.")[0]
        if any(top == name or top.startswith(name + ".") for name in columns):
            total += int(col.total_compressed_size)
    return total


def _partition_of(
    ra: Any, dec: Any, pixels: set[tuple[int, int]]
) -> np.ndarray[Any, Any]:
    """Maps ``(ra, dec)`` degrees to matching ``(order, pixel)`` rows."""
    from hats.pixel_math import compute_spatial_index  # noqa: PLC0415

    hp29 = compute_spatial_index(np.asarray(ra), np.asarray(dec))
    out = np.full((len(hp29), 2), -1, dtype=np.int64)
    for order in sorted({item[0] for item in pixels}):
        pk = hp29 >> (2 * (29 - order))
        hit = np.fromiter(
            ((order, int(val)) in pixels for val in pk),
            dtype=bool,
            count=len(pk),
        )
        out[hit, 0] = order
        out[hit, 1] = pk[hit]
    return out


# ---------------------------------------------------------------------- SDSS


def select_sdss_patches(
    metadata: Any,
    *,
    seed: int = SDSS_SEED,
    n_patches: int = SDSS_N_PATCHES,
    min_rows: int = SDSS_MIN_PATCH_ROWS,
    max_rows: int = SDSS_MAX_PATCH_ROWS,
    max_bytes: int = SDSS_MAX_BYTES,
) -> tuple[list[tuple[str, int, int]], int]:
    """Selects SDSS sky patches deterministically from parquet ``_metadata``.

    Args:
        metadata: PyArrow ``FileMetaData`` from the catalog ``_metadata`` file.
        seed: Explicit NumPy RNG seed (default ``582``).
        n_patches: Number of sky patches to pick (default ``25``).
        min_rows: Inclusive minimum row count per eligible patch.
        max_rows: Inclusive maximum row count per eligible patch.
        max_bytes: Exclusive upper bound on planned compressed bytes.

    Returns:
        ``(picked, planned_bytes)`` where each entry of ``picked`` is
        ``(relative_path, num_rows, compressed_bytes)``.

    Raises:
        ValueError: If fewer than ``n_patches`` eligible patches exist or the
            planned compressed size reaches ``max_bytes``.
    """
    eligible: list[tuple[str, int, int]] = []
    scalar_set = set(SDSS_SCALAR_COLS)
    spec_set = set(SDSS_SPEC_FIELDS)
    for idx in range(metadata.num_row_groups):
        rg = metadata.row_group(idx)
        if min_rows <= rg.num_rows <= max_rows:
            nbytes = 0
            for col_idx in range(rg.num_columns):
                col = rg.column(col_idx)
                parts = col.path_in_schema.split(".")
                if parts[0] in scalar_set or (
                    parts[0] == "spectrum"
                    and len(parts) > 1
                    and parts[1] in spec_set
                ):
                    nbytes += int(col.total_compressed_size)
            eligible.append(
                (str(rg.column(0).file_path), int(rg.num_rows), nbytes)
            )
    if len(eligible) < n_patches:
        raise ValueError(
            f"need at least {n_patches} eligible SDSS patches, "
            f"found {len(eligible)}"
        )
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(eligible))[:n_patches]
    picked = [eligible[int(i)] for i in order]
    planned_bytes = sum(item[2] for item in picked)
    if planned_bytes >= max_bytes:
        raise ValueError(
            f"planned SDSS download {planned_bytes} bytes exceeds "
            f"cap {max_bytes}"
        )
    return picked, planned_bytes


def sample_sdss_patch(
    parquet_file: Any,
    *,
    patch_index: int,
    seed: int = SDSS_SEED,
    per_patch: int = SDSS_PER_PATCH,
) -> tuple[Any, dict[str, Any]]:
    """Filters and samples up to ``per_patch`` galaxies from one SDSS file.

    Args:
        parquet_file: Open ``pyarrow.parquet.ParquetFile`` handle.
        patch_index: Zero-based patch index used with ``seed``.
        seed: Base RNG seed (default ``582``).
        per_patch: Maximum rows sampled per patch (default ``200``).

    Returns:
        ``(table, info)`` containing the sampled PyArrow table (with
        ``spectrum`` struct columns) and patch metadata summary.
    """
    import pyarrow as pa  # noqa: PLC0415

    scalars = parquet_file.read(columns=list(SDSS_SCALAR_COLS))
    z_arr = scalars["Z"].to_numpy(zero_copy_only=False).astype(np.float64)
    zwarn = scalars["ZWARNING"].to_numpy(zero_copy_only=False).astype(bool)
    vdisp = scalars["VDISP"].to_numpy(zero_copy_only=False).astype(np.float64)
    vdisp_err = (
        scalars["VDISP_ERR"].to_numpy(zero_copy_only=False).astype(np.float64)
    )
    ok = (
        (~zwarn)
        & (z_arr > 0.01)
        & (z_arr < 1.0)
        & (vdisp > 0.0)
        & (vdisp_err > 0.0)
    )
    ok_idx = np.flatnonzero(ok)
    rng = np.random.default_rng([int(seed), int(patch_index)])
    chosen = np.sort(rng.permutation(ok_idx)[:per_patch])
    take_idx = pa.array(chosen)
    spec = parquet_file.read(
        columns=[f"spectrum.{field}" for field in SDSS_SPEC_FIELDS]
    ).take(take_idx)
    out_table = scalars.take(take_idx)
    for col_name in spec.column_names:
        out_table = out_table.append_column(col_name, spec[col_name])
    info = {
        "rows": int(scalars.num_rows),
        "warned": float(zwarn.mean()) if zwarn.size else math.nan,
        "ok": int(ok_idx.size),
        "z_med": float(np.median(z_arr[ok])) if ok_idx.size else None,
        "kept": int(chosen.size),
    }
    return out_table, info


def build_sdss(
    out_dir: pathlib.Path,
    *,
    open_file: Callable[[str], Any] | None = None,
    metadata_path: pathlib.Path | str | None = None,
    seed: int = SDSS_SEED,
    n_patches: int = SDSS_N_PATCHES,
    per_patch: int = SDSS_PER_PATCH,
    min_rows: int = SDSS_MIN_PATCH_ROWS,
    max_rows: int = SDSS_MAX_PATCH_ROWS,
    max_bytes: int = SDSS_MAX_BYTES,
    workers: int = 4,
    verify: bool = True,
    expected: Mapping[str, Any] = SDSS_EXPECTED,
) -> dict[str, Any]:
    """Builds the SDSS spectra benchmark directory and optionally verifies it.

    Args:
        out_dir: Destination directory; writes ``parts/XX.parquet`` and
            ``manifest.json``.
        open_file: Optional callable returning a binary file-like object for a
            relative patch path (defaults to anonymous ``HfFileSystem``).
        metadata_path: Optional path to a parquet ``_metadata`` file (defaults
            to the pinned Hugging Face Hub ``_metadata`` path).
        seed: Sampling seed (default ``582``).
        n_patches: Number of sky patches (default ``25``).
        per_patch: Galaxies kept per patch (default ``200``).
        min_rows: Minimum rows for patch eligibility.
        max_rows: Maximum rows for patch eligibility.
        max_bytes: Compressed-byte safety cap.
        workers: Parallel worker count for reading patch files.
        verify: If ``True``, run :func:`verify_sdss` after writing.
        expected: Reference fingerprint mapping passed to :func:`verify_sdss`.

    Returns:
        Written manifest dictionary.
    """
    import pyarrow.parquet as pq  # noqa: PLC0415

    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    fs = (
        None
        if open_file is not None and metadata_path is not None
        else _hf_dataset_fs()
    )

    if metadata_path is not None:
        metadata = pq.read_metadata(metadata_path)
    else:
        assert fs is not None
        hf_meta = (
            f"datasets/{SDSS_REPO}@{SDSS_REVISION}/{SDSS_SUBDIR}/_metadata"
        )
        with fs.open(hf_meta, "rb") as stream:
            metadata = pq.read_metadata(stream)

    picked, planned_bytes = select_sdss_patches(
        metadata,
        seed=seed,
        n_patches=n_patches,
        min_rows=min_rows,
        max_rows=max_rows,
        max_bytes=max_bytes,
    )

    def _open(rel_path: str) -> Any:
        if open_file is not None:
            return open_file(rel_path)
        assert fs is not None
        hf_path = (
            f"datasets/{SDSS_REPO}@{SDSS_REVISION}/{SDSS_SUBDIR}/{rel_path}"
        )
        return fs.open(hf_path, "rb", cache_type="none")

    def _fetch_one(idx: int) -> dict[str, Any]:
        rel_path = picked[idx][0]
        dst = parts_dir / f"{idx:02d}.parquet"
        with _open(rel_path) as handle:
            pf = pq.ParquetFile(handle, pre_buffer=True)
            table, info = sample_sdss_patch(
                pf, patch_index=idx, seed=seed, per_patch=per_patch
            )
        pq.write_table(table, dst)
        return {"path": rel_path, **info}

    if workers > 1:
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            part_infos = list(ex.map(_fetch_one, range(len(picked))))
    else:
        part_infos = [_fetch_one(idx) for idx in range(len(picked))]

    manifest = {
        "created": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "repo": SDSS_REPO,
        "revision": SDSS_REVISION,
        "seed": int(seed),
        "n_patches": int(n_patches),
        "per_patch": int(per_patch),
        "planned_bytes": int(planned_bytes),
        "parts": part_infos,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    if verify:
        verify_sdss(out_dir, expected=expected)
    return manifest


def verify_sdss(
    data_dir: pathlib.Path,
    *,
    expected: Mapping[str, Any] = SDSS_EXPECTED,
) -> None:
    """Validates an SDSS data directory against pinned fingerprints.

    Raises:
        RuntimeError: If any file count, row count, pixel count, identifier
            digest, or numeric sum disagrees with ``expected``.
    """
    import pyarrow.parquet as pq  # noqa: PLC0415

    parts = sorted((data_dir / "parts").glob("*.parquet"))
    errors: list[str] = []
    if len(parts) != int(expected["n_parts"]):
        raise RuntimeError(
            f"SDSS verification failed: expected {expected['n_parts']} "
            f"parquet parts in {data_dir / 'parts'}, found {len(parts)}"
        )

    ids: list[str] = []
    total_rows = 0
    total_pixels = 0
    z_sum = 0.0
    vdisp_sum = 0.0
    vdisp_err_sum = 0.0
    flux_sum = 0.0
    ivar_sum = 0.0
    lam_sum = 0.0
    mask_sum = 0
    for path in parts:
        table = pq.read_table(
            path,
            columns=["object_id", "Z", "VDISP", "VDISP_ERR", "spectrum"],
        )
        total_rows += int(table.num_rows)
        ids.extend(str(val) for val in table["object_id"].to_pylist())
        z_sum += float(
            np.asarray(
                table["Z"].to_numpy(zero_copy_only=False), dtype=np.float64
            ).sum()
        )
        vdisp_sum += float(
            np.asarray(
                table["VDISP"].to_numpy(zero_copy_only=False), dtype=np.float64
            ).sum()
        )
        vdisp_err_sum += float(
            np.asarray(
                table["VDISP_ERR"].to_numpy(zero_copy_only=False),
                dtype=np.float64,
            ).sum()
        )
        spec = table["spectrum"].combine_chunks()
        flux_col = spec.field("flux")
        ivar_col = spec.field("ivar")
        lam_col = spec.field("lambda")
        mask_col = spec.field("mask")
        for row_idx in range(table.num_rows):
            fl = np.asarray(flux_col[row_idx].as_py(), dtype=np.float64)
            iv = np.asarray(ivar_col[row_idx].as_py(), dtype=np.float64)
            la = np.asarray(lam_col[row_idx].as_py(), dtype=np.float64)
            mk = np.asarray(mask_col[row_idx].as_py(), dtype=np.int64)
            flux_sum += float(fl.sum())
            ivar_sum += float(iv.sum())
            lam_sum += float(la.sum())
            mask_sum += int(mk.sum())
            total_pixels += int(fl.size)

    if total_rows != int(expected["n_rows"]):
        errors.append(
            f"n_rows: expected {expected['n_rows']}, got {total_rows}"
        )
    if total_pixels != int(expected["total_pixels"]):
        errors.append(
            f"total_pixels: expected {expected['total_pixels']}, "
            f"got {total_pixels}"
        )
    ids_sha = _sha256_lines(ids)
    if ids_sha != expected["ids_sha256"]:
        errors.append(
            f"ids_sha256: expected {expected['ids_sha256']}, got {ids_sha}"
        )
    if mask_sum != int(expected["mask_sum"]):
        errors.append(
            f"mask_sum: expected {expected['mask_sum']}, got {mask_sum}"
        )
    exp_sums = expected["sums"]
    for label, actual in (
        ("Z", z_sum),
        ("VDISP", vdisp_sum),
        ("VDISP_ERR", vdisp_err_sum),
        ("flux", flux_sum),
        ("ivar", ivar_sum),
        ("lambda", lam_sum),
    ):
        _check_close(f"sum[{label}]", actual, float(exp_sums[label]), errors)
    if errors:
        raise RuntimeError(
            "SDSS verification failed:\n  " + "\n  ".join(errors)
        )


# ---------------------------------------------------------------------- DESI


def apply_desi_catalog_cuts(df: pd.DataFrame) -> pd.DataFrame:
    """Applies the scalar quality cuts matching the #582 DESI catalog."""
    same = df["object_id_pv"].astype(str) == df["object_id_desi"].astype(str)
    out = df[same]
    out = out[~out["ZWARN_desi"].astype(bool)]
    z = out["Z_desi"]
    out = out[(z > DESI_Z_RANGE[0]) & (z < DESI_Z_RANGE[1])]
    ok_pv = (
        np.isfinite(out["LOG_MSTAR_pv"])
        & (out["LOG_MSTAR_pv"] > 0.0)
        & np.isfinite(out["AVG_SFR_pv"])
        & (out["AVG_SFR_pv"] > 0.0)
    )
    out = out[ok_pv]
    ok_phot = np.ones(len(out), dtype=bool)
    for band in "GRZ":
        ok_phot &= np.isfinite(out[f"FLUX_{band}_desi"]) & (
            out[f"FLUX_IVAR_{band}_desi"] > 0.0
        )
    for band in "GRIZ":
        ok_phot &= np.isfinite(out[f"FLUX_{band}_ls"])
    return out[ok_phot].reset_index(drop=True)


def extract_desi_spectra(
    df: pd.DataFrame,
    partition_opener: Callable[[int, int], Any],
    part_rows: np.ndarray[Any, Any],
) -> tuple[
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
]:
    """Reads DESI spectra for ``df`` in row order without loading images.

    Args:
        df: Cross-matched catalog frame containing ``object_id_desi``.
        partition_opener: Callable ``(order, pixel) -> ParquetFile``.
        part_rows: Array of shape ``(len(df), 2)`` giving DESI
            ``(order, pixel)`` partition keys per row.

    Returns:
        ``(flux, ivar, mask, wave)`` with shapes ``(n, n_pix)``,
        ``(n, n_pix)``, ``(n, n_pix)``, and ``(n_pix,)`` and dtypes
        ``float32``, ``float32``, ``bool``, and ``float64``.
    """
    import pyarrow as pa  # noqa: PLC0415

    n_rows = len(df)
    flux: np.ndarray[Any, Any] | None = None
    ivar: np.ndarray[Any, Any] | None = None
    mask: np.ndarray[Any, Any] | None = None
    wave: np.ndarray[Any, Any] | None = None
    part_df = pd.DataFrame(part_rows, columns=["order", "pixel"])
    for (order, pixel), idx in part_df.groupby(
        ["order", "pixel"], sort=True
    ).groups.items():
        with partition_opener(int(order), int(pixel)) as pf:
            table = pf.read(columns=list(DESI_SPEC_COLS))
        where = {
            str(obj_id): pos
            for pos, obj_id in enumerate(table.column("object_id").to_pylist())
        }
        rows = [where[str(obj_id)] for obj_id in df.loc[idx, "object_id_desi"]]
        spec = table.take(pa.array(rows)).column("spectrum").combine_chunks()
        n_pix = len(spec.field("flux")[0])
        if flux is None or ivar is None or mask is None or wave is None:
            flux = np.full((n_rows, n_pix), np.nan, dtype=np.float32)
            ivar = np.zeros((n_rows, n_pix), dtype=np.float32)
            mask = np.ones((n_rows, n_pix), dtype=bool)
            wave = _to_dense(spec.field("lambda")[:1], (n_pix,))[0].astype(
                np.float64
            )
        lam = _to_dense(spec.field("lambda"), (n_pix,))
        if not np.allclose(lam, wave[None], atol=1e-3):
            raise ValueError(
                f"wavelength grid mismatch in DESI partition {order}/{pixel}"
            )
        arr_idx = np.asarray(idx)
        flux[arr_idx] = _to_dense(spec.field("flux"), (n_pix,))
        ivar[arr_idx] = _to_dense(spec.field("ivar"), (n_pix,))
        mask[arr_idx] = _to_dense(spec.field("mask"), (n_pix,))
    if flux is None or ivar is None or mask is None or wave is None:
        raise ValueError("no DESI spectra extracted")
    return flux, ivar, mask, wave


def select_desi_rows(
    df: pd.DataFrame,
    ivar: np.ndarray[Any, Any],
    mask: np.ndarray[Any, Any],
    *,
    target: int = DESI_TARGET,
    seed: int = DESI_SEED,
    min_good_spec: float = DESI_MIN_GOOD_SPEC,
    excluded_ids: Sequence[str] = DESI_IMAGE_CUT_EXCLUDED_IDS,
) -> np.ndarray[Any, Any]:
    """Selects final DESI row indices matching the #582 5,000-galaxy sample.

    Args:
        df: Candidate frame sorted by ``_healpix_29``.
        ivar: Inverse-variance array of shape ``(len(df), n_pix)``.
        mask: Boolean mask array of shape ``(len(df), n_pix)``.
        target: Final galaxy count (default ``5000``).
        seed: Trimming RNG seed (default ``42``).
        min_good_spec: Minimum fraction of pixels with ``ivar > 0`` and
            ``~mask``.
        excluded_ids: ``object_id_desi`` strings removed by the original
            image-coverage cut.

    Returns:
        Sorted 1-D integer index array of length ``min(target, n_kept)``.
    """
    excluded = set(excluded_ids)
    keep_img = ~df["object_id_desi"].astype(str).isin(excluded).to_numpy()
    good_spec = ((ivar > 0.0) & (~mask)).mean(axis=1)
    keep = keep_img & (good_spec >= min_good_spec)
    idx = np.flatnonzero(keep)
    if len(idx) > target:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, target, replace=False))
    return idx


def write_desi_outputs(
    out_dir: pathlib.Path,
    catalog: pd.DataFrame,
    flux: np.ndarray[Any, Any],
    ivar: np.ndarray[Any, Any],
    mask: np.ndarray[Any, Any],
    wave: np.ndarray[Any, Any],
    manifest: Mapping[str, Any],
) -> None:
    """Writes only the files consumed by ``benchmarks/spectra_study.py``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "spectra_flux.npy", np.asarray(flux, dtype=np.float32))
    np.save(out_dir / "spectra_ivar.npy", np.asarray(ivar, dtype=np.float32))
    np.save(out_dir / "spectra_mask.npy", np.asarray(mask, dtype=bool))
    np.save(out_dir / "spectra_wave.npy", np.asarray(wave, dtype=np.float64))
    out_cat = catalog.reset_index(drop=True).copy()
    out_cat["row"] = np.arange(len(out_cat), dtype=np.int64)
    out_cat.to_parquet(out_dir / "catalog.parquet", index=False)
    (out_dir / "manifest.json").write_text(json.dumps(dict(manifest), indent=1))


def _desi_plan(fs: Any, target: int, factor: float) -> pd.DataFrame:
    """Ranks Legacy Surveys partitions by PROVABGS share using footers only."""
    pos = _open_desi_catalog(
        "provabgs", columns=["ra", "dec", "object_id"]
    ).compute()
    ls_cat = _open_desi_catalog("legacysurvey")
    ls_pix = {(int(p.order), int(p.pixel)) for p in ls_cat.get_healpix_pixels()}
    part = _partition_of(pos["ra"].values, pos["dec"].values, ls_pix)
    pos["ls_order"], pos["ls_pix"] = part[:, 0], part[:, 1]
    inside = pos[pos["ls_order"] >= 0]
    grouped = (
        inside.groupby(["ls_order", "ls_pix"])
        .size()
        .rename("n_pv")
        .reset_index()
    )

    def _n_rows(pair: tuple[int, int]) -> int:
        import pyarrow.parquet as pq  # noqa: PLC0415

        with fs.open(_desi_pixel_path("legacysurvey", *pair), "rb") as stream:
            return int(pq.ParquetFile(stream).metadata.num_rows)

    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(
            ex.map(
                _n_rows,
                zip(grouped["ls_order"], grouped["ls_pix"], strict=True),
            )
        )
    grouped["num_rows"] = rows
    grouped["yield"] = np.minimum(grouped["n_pv"], grouped["num_rows"])
    grouped["frac"] = grouped["yield"] / grouped["num_rows"]
    grouped = grouped.sort_values(
        ["frac", "yield"], ascending=False
    ).reset_index(drop=True)
    keep = (
        int(np.searchsorted(grouped["yield"].cumsum().values, factor * target))
        + 1
    )
    return grouped.iloc[:keep]


def _desi_xmatch(chosen: pd.DataFrame) -> pd.DataFrame:
    """Cross-matches PROVABGS, DESI EDR SV3, and DR10-south scalars."""
    from hats.pixel_math import HealpixPixel  # noqa: PLC0415
    import lsdb  # noqa: PLC0415
    import pyarrow as pa  # noqa: PLC0415

    pixels = [
        HealpixPixel(int(o), int(p))
        for o, p in zip(chosen["ls_order"], chosen["ls_pix"], strict=True)
    ]
    pv = _open_desi_catalog(
        "provabgs",
        columns=list(DESI_PV_COLS),
        search_filter=lsdb.PixelSearch(pixels, fine=True),
    )
    desi = _open_desi_catalog(
        "desi",
        columns=list(DESI_CATALOG_COLS),
        search_filter=lsdb.PixelSearch(pixels),
    )
    ls_cat = _open_desi_catalog(
        "legacysurvey",
        columns=list(DESI_LS_COLS),
        search_filter=lsdb.PixelSearch(pixels),
    )
    xm = pv.crossmatch(
        desi,
        n_neighbors=1,
        radius_arcsec=DESI_RADIUS_ARCSEC,
        suffixes=("_pv", "_desi"),
    )
    xm = xm.rename({"_dist_arcsec": "dist_pv_desi_arcsec"})
    xm = xm.crossmatch(
        ls_cat,
        n_neighbors=1,
        radius_arcsec=DESI_RADIUS_ARCSEC,
        suffixes=("", "_ls"),
    )
    df = xm.compute().rename(columns={"_dist_arcsec": "dist_desi_ls_arcsec"})
    df = df.reset_index()
    return pa.Table.from_pandas(df, preserve_index=False).to_pandas()


def _desi_select_row_groups(
    fs: Any,
    df: pd.DataFrame,
    *,
    target: int,
    slack: float,
) -> pd.DataFrame:
    """Matches the original greedy row-group selection using footers only."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    ls_cat = _open_desi_catalog("legacysurvey")
    ls_pix = {(int(p.order), int(p.pixel)) for p in ls_cat.get_healpix_pixels()}
    part = _partition_of(df["ra_ls"].values, df["dec_ls"].values, ls_pix)
    work = df.copy()
    work["ls_order"], work["ls_pix"] = part[:, 0], part[:, 1]
    work["ls_row"] = -1
    work["ls_rg"] = -1
    rg_bytes: dict[tuple[int, int, int], int] = {}
    for (order, pixel), idx in work.groupby(
        ["ls_order", "ls_pix"]
    ).groups.items():
        with fs.open(
            _desi_pixel_path("legacysurvey", order, pixel), "rb"
        ) as stream:
            pf = pq.ParquetFile(stream)
            ids = pf.read(columns=["object_id"]).column(0).to_pylist()
            md = pf.metadata
        where = {str(obj_id): pos for pos, obj_id in enumerate(ids)}
        rows = np.array(
            [
                where.get(str(obj_id), -1)
                for obj_id in work.loc[idx, "object_id_ls"]
            ]
        )
        starts = np.cumsum(
            [0] + [md.row_group(i).num_rows for i in range(md.num_row_groups)]
        )
        work.loc[idx, "ls_row"] = rows
        work.loc[idx, "ls_rg"] = np.searchsorted(starts, rows, side="right") - 1
        for rg_idx in range(md.num_row_groups):
            rg_bytes[(int(order), int(pixel), rg_idx)] = _chunk_bytes(
                md, rg_idx, DESI_IMG_COLS
            )
    work = work[work["ls_row"] >= 0].copy()

    desi_cat = _open_desi_catalog("desi")
    desi_pix = {
        (int(p.order), int(p.pixel)) for p in desi_cat.get_healpix_pixels()
    }
    dpart = _partition_of(
        work["ra_desi"].values, work["dec_desi"].values, desi_pix
    )
    work["desi_part"] = [(int(o), int(p)) for o, p in dpart]
    spec_bytes: dict[tuple[int, int], int] = {}
    for order, pixel in set(work["desi_part"]):
        with fs.open(_desi_pixel_path("desi", order, pixel), "rb") as stream:
            md = pq.ParquetFile(stream).metadata
        spec_bytes[(order, pixel)] = sum(
            _chunk_bytes(md, i, DESI_SPEC_COLS)
            for i in range(md.num_row_groups)
        )
    key_cols = ["ls_order", "ls_pix", "ls_rg"]
    cand: dict[tuple[int, int, int], tuple[int, int, set[tuple[int, int]]]] = {}
    for key, sub in work.groupby(key_cols):
        kt = (int(key[0]), int(key[1]), int(key[2]))
        cand[kt] = (len(sub), rg_bytes[kt], set(sub["desi_part"]))
    need = int(np.ceil(target * (1.0 + slack)))
    paid: set[tuple[int, int]] = set()
    picked: set[tuple[int, int, int]] = set()
    total = 0
    while total < need and cand:

        def _ratio(
            k: tuple[int, int, int],
            paid_parts: set[tuple[int, int]] = paid,
        ) -> float:
            n_obj, img_b, parts = cand[k]
            extra = sum(spec_bytes[q] for q in parts - paid_parts)
            return n_obj / (img_b + extra)

        best = max(cand, key=_ratio)
        n_obj, _, parts = cand.pop(best)
        paid |= parts
        picked.add(best)
        total += n_obj
    selected_idx = pd.MultiIndex.from_frame(work[key_cols]).isin(picked)
    return (
        work.loc[selected_idx]
        .drop(columns="desi_part")
        .sort_values("_healpix_29", kind="mergesort")
        .reset_index(drop=True)
    )


def build_desi(
    out_dir: pathlib.Path,
    *,
    target: int = DESI_TARGET,
    seed: int = DESI_SEED,
    factor: float = DESI_FACTOR,
    slack: float = DESI_SLACK,
    verify: bool = True,
    expected: Mapping[str, Any] = DESI_EXPECTED,
) -> dict[str, Any]:
    """Builds the spectra-only DESI dataset from pinned Hub revisions.

    Reads only scalar columns, parquet footers, and DESI spectra—never Legacy
    Surveys image cutouts or PROVABGS posterior sample arrays.

    Args:
        out_dir: Destination directory; writes ``catalog.parquet``,
            ``spectra_flux.npy``, ``spectra_ivar.npy``, ``spectra_mask.npy``,
            ``spectra_wave.npy``, and ``manifest.json``.
        target: Final galaxy count (default ``5000``).
        seed: Trimming RNG seed (default ``42``).
        factor: Partition planning multiplier matching the original build.
        slack: Extra fraction of rows kept before the array cuts.
        verify: If ``True``, run :func:`verify_desi` after writing.
        expected: Reference fingerprint mapping passed to :func:`verify_desi`.

    Returns:
        Written manifest dictionary.
    """
    import pyarrow.parquet as pq  # noqa: PLC0415

    fs = _hf_dataset_fs()
    chosen = _desi_plan(fs, target, factor)
    df = _desi_xmatch(chosen)
    df = apply_desi_catalog_cuts(df)
    df = _desi_select_row_groups(fs, df, target=target, slack=slack)

    desi_cat = _open_desi_catalog("desi")
    desi_pix = {
        (int(p.order), int(p.pixel)) for p in desi_cat.get_healpix_pixels()
    }
    part_rows = _partition_of(
        df["ra_desi"].values, df["dec_desi"].values, desi_pix
    )

    def _open_part(order: int, pixel: int) -> Any:
        stream = fs.open(
            _desi_pixel_path("desi", order, pixel),
            "rb",
            block_size=8 * 2**20,
        )
        return _ClosingParquetFile(pq.ParquetFile(stream), stream)

    flux, ivar, mask, wave = extract_desi_spectra(df, _open_part, part_rows)
    keep_idx = select_desi_rows(df, ivar, mask, target=target, seed=seed)
    cat = df.iloc[keep_idx].reset_index(drop=True)
    manifest: dict[str, Any] = {
        "created": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "catalogs": {
            key: {"repo": DESI_REPOS[key][0], "revision": DESI_REVISIONS[key]}
            for key in DESI_REPOS
        },
        "seed": int(seed),
        "target": int(target),
        "n_rows": int(len(cat)),
        "images_downloaded": False,
        "python": platform.python_version(),
    }
    write_desi_outputs(
        out_dir,
        cat,
        flux[keep_idx],
        ivar[keep_idx],
        mask[keep_idx],
        wave,
        manifest,
    )
    if verify:
        verify_desi(out_dir, expected=expected)
    return manifest


class _ClosingParquetFile:
    """Context manager yielding a ``ParquetFile`` and closing its stream."""

    def __init__(self, pf: Any, stream: Any) -> None:
        self._pf = pf
        self._stream = stream

    def __enter__(self) -> Any:
        return self._pf

    def __exit__(self, *_: object) -> None:
        self._stream.close()


def verify_desi(
    data_dir: pathlib.Path,
    *,
    expected: Mapping[str, Any] = DESI_EXPECTED,
) -> None:
    """Validates a DESI data directory against pinned fingerprints.

    Raises:
        RuntimeError: If any file is missing or any identifier digest, array
            shape/dtype/SHA-256/sum, or catalog column sum mismatches.
    """
    errors: list[str] = []
    required = ("catalog.parquet", *expected["arrays"].keys())
    for name in required:
        if not (data_dir / name).is_file():
            errors.append(f"missing required file: {name}")
    if errors:
        raise RuntimeError(
            "DESI verification failed:\n  " + "\n  ".join(errors)
        )

    cat = pd.read_parquet(data_dir / "catalog.parquet")
    if len(cat) != int(expected["n_rows"]):
        errors.append(f"n_rows: expected {expected['n_rows']}, got {len(cat)}")

    desi_sha = _sha256_lines(cat["object_id_desi"].astype(str).tolist())
    if desi_sha != expected["ids_sha256"]:
        errors.append(
            f"ids_sha256: expected {expected['ids_sha256']}, got {desi_sha}"
        )
    ls_sha = _sha256_lines(cat["object_id_ls"].astype(str).tolist())
    if ls_sha != expected["ls_ids_sha256"]:
        errors.append(
            f"ls_ids_sha256: expected {expected['ls_ids_sha256']}, got {ls_sha}"
        )

    for arr_name, spec in expected["arrays"].items():
        fp = _array_fingerprint(np.load(data_dir / arr_name))
        if fp["shape"] != spec["shape"]:
            errors.append(
                f"{arr_name} shape: expected {spec['shape']}, got {fp['shape']}"
            )
        if fp["dtype"] != spec["dtype"]:
            errors.append(
                f"{arr_name} dtype: expected {spec['dtype']}, got {fp['dtype']}"
            )
        if fp["bytes_sha256"] != spec["bytes_sha256"]:
            errors.append(
                f"{arr_name} bytes_sha256: expected {spec['bytes_sha256']}, "
                f"got {fp['bytes_sha256']}"
            )
        if spec["dtype"] == "bool":
            if fp["sum"] != int(spec["sum"]):
                errors.append(
                    f"{arr_name} sum: expected {spec['sum']}, got {fp['sum']}"
                )
        else:
            _check_close(
                f"{arr_name} sum", float(fp["sum"]), float(spec["sum"]), errors
            )

    for col, exp_sum in expected["catalog_sums"].items():
        if col not in cat.columns:
            errors.append(f"catalog missing column: {col}")
            continue
        vals = cat[col].to_numpy(dtype=np.float64)
        if np.isnan(vals).any():
            errors.append(f"catalog column {col} contains NaN")
            continue
        _check_close(
            f"catalog[{col}] sum", float(vals.sum()), float(exp_sum), errors
        )

    if errors:
        raise RuntimeError(
            "DESI verification failed:\n  " + "\n  ".join(errors)
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build or verify the #582 SDSS and DESI spectra benchmark datasets "
            "from pinned Hugging Face Hub revisions (no image downloads)."
        )
    )
    parser.add_argument(
        "--survey",
        choices=("sdss", "desi"),
        required=True,
        help="Survey dataset to build or verify.",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
        help="Target directory for dataset files and manifest.json.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip downloading/building and verify an existing directory.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel reader count for SDSS patch downloads (default: 4).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for building or verifying #582 spectra datasets."""
    args = _build_parser().parse_args(argv)
    if args.verify_only:
        if args.survey == "sdss":
            verify_sdss(args.out)
        else:
            verify_desi(args.out)
        print(f"OK verified {args.survey} dataset in {args.out}")
        return 0
    if args.survey == "sdss":
        build_sdss(args.out, workers=args.workers, verify=True)
    else:
        build_desi(args.out, verify=True)
    print(f"OK built and verified {args.survey} dataset in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
