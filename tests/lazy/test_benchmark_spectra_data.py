# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline unit tests for ``benchmarks/spectra_data.py`` (#582)."""

from __future__ import annotations

import pathlib
import re
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

BENCH_DIR = pathlib.Path(__file__).resolve().parents[2] / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import spectra_data  # noqa: E402
import spectra_study  # noqa: E402


def _make_sdss_parquet(
    path: pathlib.Path,
    *,
    patch_tag: str,
    n_rows: int = 32,
    n_pix: int = 16,
    seed: int = 0,
) -> None:
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    wave = np.linspace(3800.0, 9200.0, n_pix, dtype=np.float32)
    z_vals = rng.uniform(0.05, 0.5, size=n_rows).astype(np.float32)
    zwarn = np.zeros(n_rows, dtype=bool)
    zwarn[0] = True  # filtered out by (~ZWARNING)
    vdisp = rng.uniform(90.0, 300.0, size=n_rows).astype(np.float32)
    vdisp_err = rng.uniform(5.0, 20.0, size=n_rows).astype(np.float32)
    flux_list = [
        rng.uniform(1.0, 5.0, size=n_pix).astype(np.float32).tolist()
        for _ in range(n_rows)
    ]
    ivar_list = [
        rng.uniform(0.5, 2.0, size=n_pix).astype(np.float32).tolist()
        for _ in range(n_rows)
    ]
    lam_list = [wave.tolist() for _ in range(n_rows)]
    mask_list = [(rng.random(n_pix) < 0.1).tolist() for _ in range(n_rows)]
    spec_arr = pa.StructArray.from_arrays(
        [
            pa.array(flux_list, type=pa.list_(pa.float32())),
            pa.array(ivar_list, type=pa.list_(pa.float32())),
            pa.array(lam_list, type=pa.list_(pa.float32())),
            pa.array(mask_list, type=pa.list_(pa.bool_())),
        ],
        names=["flux", "ivar", "lambda", "mask"],
    )
    cols: dict[str, Any] = {
        "object_id": pa.array([f"{patch_tag}_{i}" for i in range(n_rows)]),
        "ra": pa.array(rng.uniform(100.0, 200.0, size=n_rows)),
        "dec": pa.array(rng.uniform(0.0, 30.0, size=n_rows)),
        "Z": pa.array(z_vals),
        "Z_ERR": pa.array(np.full(n_rows, 1e-4, dtype=np.float32)),
        "ZWARNING": pa.array(zwarn),
        "VDISP": pa.array(vdisp),
        "VDISP_ERR": pa.array(vdisp_err),
        "spectrum": spec_arr,
    }
    for suffix in ("", "_IVAR"):
        for band in "UGRIZ":
            cols[f"SPECTROFLUX{suffix}_{band}"] = pa.array(
                rng.uniform(0.5, 10.0, size=n_rows).astype(np.float32)
            )
    pq.write_table(pa.table(cols), path)


def _sdss_expected_from_dir(data_dir: pathlib.Path) -> dict[str, Any]:
    import pyarrow.parquet as pq  # noqa: PLC0415

    parts = sorted((data_dir / "parts").glob("*.parquet"))
    ids: list[str] = []
    n_rows = 0
    total_pixels = 0
    sums = {
        "Z": 0.0,
        "VDISP": 0.0,
        "VDISP_ERR": 0.0,
        "flux": 0.0,
        "ivar": 0.0,
        "lambda": 0.0,
    }
    mask_sum = 0
    for path in parts:
        table = pq.read_table(path)
        n_rows += int(table.num_rows)
        ids.extend(str(v) for v in table["object_id"].to_pylist())
        for col in ("Z", "VDISP", "VDISP_ERR"):
            sums[col] += float(
                np.asarray(
                    table[col].to_numpy(zero_copy_only=False), dtype=np.float64
                ).sum()
            )
        spec = table["spectrum"].combine_chunks()
        for row_idx in range(table.num_rows):
            fl = np.asarray(
                spec.field("flux")[row_idx].as_py(), dtype=np.float64
            )
            iv = np.asarray(
                spec.field("ivar")[row_idx].as_py(), dtype=np.float64
            )
            la = np.asarray(
                spec.field("lambda")[row_idx].as_py(), dtype=np.float64
            )
            mk = np.asarray(spec.field("mask")[row_idx].as_py(), dtype=np.int64)
            sums["flux"] += float(fl.sum())
            sums["ivar"] += float(iv.sum())
            sums["lambda"] += float(la.sum())
            mask_sum += int(mk.sum())
            total_pixels += int(fl.size)
    return {
        "n_parts": len(parts),
        "n_rows": n_rows,
        "total_pixels": total_pixels,
        "ids_sha256": spectra_data._sha256_lines(ids),
        "sums": sums,
        "mask_sum": mask_sum,
    }


def _make_desi_partition(
    path: pathlib.Path,
    obj_ids: list[str],
    *,
    wave: np.ndarray[Any, Any],
    seed: int = 0,
    bad_row_id: str | None = None,
) -> None:
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    n_rows = len(obj_ids)
    n_pix = len(wave)
    flux_list: list[list[float]] = []
    ivar_list: list[list[float]] = []
    mask_list: list[list[bool]] = []
    for oid in obj_ids:
        fl = rng.uniform(1.0, 4.0, size=n_pix).astype(np.float32)
        iv = rng.uniform(0.5, 2.0, size=n_pix).astype(np.float32)
        mk = np.zeros(n_pix, dtype=bool)
        if oid == bad_row_id:
            iv[:] = 0.0
            mk[:] = True
        flux_list.append(fl.tolist())
        ivar_list.append(iv.tolist())
        mask_list.append(mk.tolist())
    spec_arr = pa.StructArray.from_arrays(
        [
            pa.array(flux_list, type=pa.list_(pa.float32())),
            pa.array(ivar_list, type=pa.list_(pa.float32())),
            pa.array(mask_list, type=pa.list_(pa.bool_())),
            pa.array(
                [wave.astype(np.float64).tolist() for _ in range(n_rows)],
                type=pa.list_(pa.float64()),
            ),
        ],
        names=["flux", "ivar", "mask", "lambda"],
    )
    table = pa.table({"object_id": pa.array(obj_ids), "spectrum": spec_arr})
    pq.write_table(table, path)


def test_pinned_revisions_and_excluded_ids_are_valid() -> None:
    sha_re = re.compile(r"^[0-9a-f]{40}$")
    assert sha_re.match(spectra_data.SDSS_REVISION)
    assert len(spectra_data.SDSS_PATCH_PATHS) == 25
    assert len(set(spectra_data.SDSS_PATCH_PATHS)) == 25
    for key, rev in spectra_data.DESI_REVISIONS.items():
        assert key in spectra_data.DESI_REPOS
        assert sha_re.match(rev)
    assert len(spectra_data.DESI_IMAGE_CUT_EXCLUDED_IDS) == 238
    assert len(set(spectra_data.DESI_IMAGE_CUT_EXCLUDED_IDS)) == 238


def test_cli_parser_accepts_expected_flags(tmp_path: pathlib.Path) -> None:
    args = spectra_data._build_parser().parse_args(
        ["--survey", "sdss", "--out", str(tmp_path), "--verify-only"]
    )
    assert args.survey == "sdss"
    assert args.out == tmp_path
    assert args.verify_only is True
    assert args.workers == 4


def test_sdss_synthetic_build_load_and_verify_catches_tampering(
    tmp_path: pathlib.Path,
) -> None:
    pq = pytest.importorskip("pyarrow.parquet")

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    metas: list[Any] = []
    for idx in range(3):
        rel = f"Norder=4/Dir=0/Npix={100 + idx}.parquet"
        pfile = src_dir / rel
        pfile.parent.mkdir(parents=True, exist_ok=True)
        _make_sdss_parquet(pfile, patch_tag=f"p{idx}", n_rows=20, seed=10 + idx)
        md = pq.read_metadata(pfile)
        md.set_file_path(rel)
        metas.append(md)
    merged = metas[0]
    for md in metas[1:]:
        merged.append_row_groups(md)
    meta_path = src_dir / "_metadata"
    merged.write_metadata_file(meta_path)

    out_dir = tmp_path / "out_sdss"
    manifest = spectra_data.build_sdss(
        out_dir,
        open_file=lambda rel: (src_dir / rel).open("rb"),
        metadata_path=meta_path,
        seed=582,
        n_patches=2,
        per_patch=8,
        min_rows=10,
        max_rows=50,
        max_bytes=100_000_000,
        workers=1,
        verify=False,
    )
    assert manifest["repo"] == spectra_data.SDSS_REPO
    assert manifest["revision"] == spectra_data.SDSS_REVISION
    assert len(manifest["parts"]) == 2
    expected = _sdss_expected_from_dir(out_dir)
    spectra_data.verify_sdss(out_dir, expected=expected)

    loaded = spectra_study._load_sdss(
        out_dir,
        mask_mode="unmasked",
        n_folds=2,
        vdisp_min=70.0,
        vdisp_max=420.0,
        vdisp_max_rel_err=0.2,
    )
    assert len(loaded["X"]) == 16

    # Tamper with Z sum and confirm verify_sdss fails loudly.
    bad_expected = {
        **expected,
        "sums": {**expected["sums"], "Z": expected["sums"]["Z"] + 1.0},
    }
    with pytest.raises(RuntimeError, match=r"sum\[Z\]"):
        spectra_data.verify_sdss(out_dir, expected=bad_expected)

    # Tamper with object_id hash and confirm verify_sdss fails loudly.
    bad_id = {**expected, "ids_sha256": "0" * 64}
    with pytest.raises(RuntimeError, match="ids_sha256"):
        spectra_data.verify_sdss(out_dir, expected=bad_id)


def test_desi_synthetic_pipeline_load_and_verify_catches_tampering(
    tmp_path: pathlib.Path,
) -> None:
    pq = pytest.importorskip("pyarrow.parquet")

    wave = np.linspace(3600.0, 9800.0, 20, dtype=np.float64)
    part_dir = tmp_path / "parts"
    part_dir.mkdir()
    p0_ids = ["d0", "d1", "d2", "d3"]
    p1_ids = ["d4", "d5", "d6"]
    _make_desi_partition(part_dir / "p0.parquet", p0_ids, wave=wave, seed=1)
    _make_desi_partition(
        part_dir / "p1.parquet",
        p1_ids,
        wave=wave,
        seed=2,
        bad_row_id="d6",
    )

    all_ids = p0_ids + p1_ids
    rng = np.random.default_rng(7)
    n_all = len(all_ids)
    raw = pd.DataFrame(
        {
            "_healpix_29": np.arange(n_all, dtype=np.int64) << (2 * (29 - 10)),
            "object_id_pv": all_ids,
            "object_id_desi": all_ids,
            "object_id_ls": [f"ls_{i}" for i in range(n_all)],
            "ZWARN_desi": [0, 0, 0, 0, 0, 1, 0],  # d5 dropped by catalog cut
            "Z_desi": np.linspace(0.1, 0.4, n_all),
            "LOG_MSTAR_pv": np.linspace(9.5, 11.0, n_all),
            "AVG_SFR_pv": np.linspace(0.5, 3.0, n_all),
            "FLUX_G_ls": rng.uniform(1.0, 5.0, size=n_all),
            "FLUX_R_ls": rng.uniform(1.0, 5.0, size=n_all),
            "FLUX_I_ls": rng.uniform(1.0, 5.0, size=n_all),
            "FLUX_Z_ls": rng.uniform(1.0, 5.0, size=n_all),
            "FLUX_W1_ls": rng.uniform(1.0, 5.0, size=n_all),
            "FLUX_W2_ls": rng.uniform(1.0, 5.0, size=n_all),
            "FLUX_G_desi": rng.uniform(1.0, 5.0, size=n_all),
            "FLUX_R_desi": rng.uniform(1.0, 5.0, size=n_all),
            "FLUX_Z_desi": rng.uniform(1.0, 5.0, size=n_all),
            "FLUX_IVAR_G_desi": rng.uniform(1.0, 5.0, size=n_all),
            "FLUX_IVAR_R_desi": rng.uniform(1.0, 5.0, size=n_all),
            "FLUX_IVAR_Z_desi": rng.uniform(1.0, 5.0, size=n_all),
            "SHAPE_R_ls": rng.uniform(0.5, 2.0, size=n_all),
            "SHAPE_E1_ls": rng.uniform(-0.2, 0.2, size=n_all),
            "SHAPE_E2_ls": rng.uniform(-0.2, 0.2, size=n_all),
            "EBV_ls": rng.uniform(0.01, 0.05, size=n_all),
        }
    )
    filtered = spectra_data.apply_desi_catalog_cuts(raw)
    assert filtered["object_id_desi"].tolist() == [
        "d0",
        "d1",
        "d2",
        "d3",
        "d4",
        "d6",
    ]
    part_rows = np.array([[10, 0], [10, 0], [10, 0], [10, 0], [10, 1], [10, 1]])

    class _LocalPF:
        def __init__(self, path: pathlib.Path) -> None:
            self._pf = pq.ParquetFile(path)

        def __enter__(self) -> Any:
            return self._pf

        def __exit__(self, *_: object) -> None:
            return None

    def _open_part(_order: int, pixel: int) -> Any:
        return _LocalPF(part_dir / f"p{pixel}.parquet")

    flux, ivar, mask, out_wave = spectra_data.extract_desi_spectra(
        filtered, _open_part, part_rows
    )
    # Exclude d1 (standing in for image cut) and d6 (fails spectrum cut).
    keep_idx = spectra_data.select_desi_rows(
        filtered,
        ivar,
        mask,
        target=3,
        seed=42,
        excluded_ids=("d1",),
    )
    kept_cat = filtered.iloc[keep_idx].reset_index(drop=True)
    assert len(kept_cat) == 3
    assert "d1" not in kept_cat["object_id_desi"].tolist()
    assert "d6" not in kept_cat["object_id_desi"].tolist()

    out_dir = tmp_path / "out_desi"
    spectra_data.write_desi_outputs(
        out_dir,
        kept_cat,
        flux[keep_idx],
        ivar[keep_idx],
        mask[keep_idx],
        out_wave,
        {"images_downloaded": False},
    )
    assert not (out_dir / "images.npy").exists()

    loaded = spectra_study._load_desi(out_dir, n_folds=2, healpix_order=10)
    assert len(loaded["X"]) == 3

    expected = {
        "n_rows": len(kept_cat),
        "ids_sha256": spectra_data._sha256_lines(
            kept_cat["object_id_desi"].astype(str).tolist()
        ),
        "ls_ids_sha256": spectra_data._sha256_lines(
            kept_cat["object_id_ls"].astype(str).tolist()
        ),
        "arrays": {
            name: spectra_data._array_fingerprint(np.load(out_dir / name))
            for name in (
                "spectra_flux.npy",
                "spectra_ivar.npy",
                "spectra_mask.npy",
                "spectra_wave.npy",
            )
        },
        "catalog_sums": {
            col: float(kept_cat[col].to_numpy(dtype=np.float64).sum())
            for col in spectra_data.DESI_STUDY_CATALOG_COLS
        },
    }
    spectra_data.verify_desi(out_dir, expected=expected)

    # Perturb spectra_flux.npy and confirm verify_desi catches mismatch.
    tampered = np.load(out_dir / "spectra_flux.npy").copy()
    tampered[0, 0] += np.float32(0.5)
    np.save(out_dir / "spectra_flux.npy", tampered)
    with pytest.raises(RuntimeError, match="spectra_flux.npy bytes_sha256"):
        spectra_data.verify_desi(out_dir, expected=expected)
