# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for ``benchmarks/spectra_study.py`` and its summary."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
from typing import Any

import fakes
from fakes import encoders as fake_encoders
import numpy as np
import pandas as pd
import pytest

import lazy

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "benchmarks"


@pytest.fixture(name="study")
def _study(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Loads ``benchmarks/spectra_study.py`` as an isolated module."""
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    spec = importlib.util.spec_from_file_location(
        "spectra_study_module", BENCHMARKS / "spectra_study.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def _write_sdss_dir(
    root: pathlib.Path,
    *,
    n_patches: int = 5,
    per_patch: int = 6,
    length_base: int = 50,
    seed: int = 0,
) -> pathlib.Path:
    """Writes synthetic SDSS sky-patch parquets matching the real schema."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rng = np.random.default_rng(seed)
    parts = root / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for pi in range(n_patches):
        fluxes: list[list[float]] = []
        ivars: list[list[float]] = []
        waves: list[list[float]] = []
        masks: list[list[bool]] = []
        z_vals: list[float] = []
        v_vals: list[float] = []
        ve_vals: list[float] = []
        sflux: list[float] = []
        for ri in range(per_patch):
            length = length_base + (ri % 3) * 4
            wave = 10.0 ** (3.58 + 1e-4 * np.arange(length))
            flux = np.abs(rng.normal(2.0, 0.5, size=length)) + 0.2
            ivar = np.ones(length, dtype=np.float32)
            mask = np.zeros(length, dtype=bool)
            if ri == 0:
                ivar[3] = 0.0
                flux[3] = 999.0
                mask[5] = True
                flux[5] = -555.0
            wave_p = np.concatenate([wave, [-1.0, -1.0]]).astype(np.float32)
            flux_p = np.concatenate([flux, [123.0, 123.0]]).astype(np.float32)
            ivar_p = np.concatenate([ivar, [0.0, 0.0]]).astype(np.float32)
            mask_p = np.concatenate([mask, [True, True]])
            fluxes.append(flux_p.tolist())
            ivars.append(ivar_p.tolist())
            waves.append(wave_p.tolist())
            masks.append(mask_p.tolist())
            z_vals.append(float(0.05 + 0.02 * pi + 0.004 * ri))
            # Make row 0 fail VDISP_ERR/VDISP >= 0.2 and row 1 fail VDISP < 70.
            if ri == 0:
                v_vals.append(150.0)
                ve_vals.append(45.0)
            elif ri == 1:
                v_vals.append(50.0)
                ve_vals.append(2.0)
            else:
                v_vals.append(160.0 + 10.0 * pi)
                ve_vals.append(12.0)
            sflux.append(float(10.0 + ri))
        spec_arr = pa.StructArray.from_arrays(
            [
                pa.array(fluxes, type=pa.list_(pa.float32())),
                pa.array(ivars, type=pa.list_(pa.float32())),
                pa.array(waves, type=pa.list_(pa.float32())),
                pa.array(masks, type=pa.list_(pa.bool_())),
            ],
            names=["flux", "ivar", "lambda", "mask"],
        )
        table = pa.table(
            {
                "object_id": [f"s_{pi}_{ri}" for ri in range(per_patch)],
                "Z": pa.array(z_vals, type=pa.float32()),
                "VDISP": pa.array(v_vals, type=pa.float32()),
                "VDISP_ERR": pa.array(ve_vals, type=pa.float32()),
                "SPECTROFLUX_R": pa.array(sflux, type=pa.float32()),
                "spectrum": spec_arr,
            }
        )
        pq.write_table(table, parts / f"{pi:02d}.parquet")
    return root


def _write_desi_dir(
    root: pathlib.Path,
    *,
    n_patches: int = 5,
    per_patch: int = 6,
    length: int = 64,
    seed: int = 1,
) -> pathlib.Path:
    """Writes synthetic DESI catalog and spectrum arrays."""
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    n_rows = n_patches * per_patch
    shift = 2 * (29 - 6)
    hp = np.array(
        [(i // per_patch) << shift for i in range(n_rows)], dtype=np.int64
    )
    cat = pd.DataFrame(
        {
            "_healpix_29": hp,
            "Z_desi": rng.uniform(0.05, 0.4, size=n_rows),
            "LOG_MSTAR_pv": rng.uniform(9.0, 11.5, size=n_rows),
            "AVG_SFR_pv": rng.uniform(0.1, 10.0, size=n_rows),
            "FLUX_G_ls": rng.uniform(1.0, 5.0, size=n_rows),
            "FLUX_R_ls": rng.uniform(1.0, 5.0, size=n_rows),
            "FLUX_I_ls": rng.uniform(1.0, 5.0, size=n_rows),
            "FLUX_Z_ls": rng.uniform(1.0, 5.0, size=n_rows),
            "FLUX_W1_ls": rng.uniform(1.0, 5.0, size=n_rows),
            "FLUX_W2_ls": rng.uniform(1.0, 5.0, size=n_rows),
            "FLUX_G_desi": rng.uniform(1.0, 5.0, size=n_rows),
            "FLUX_R_desi": rng.uniform(1.0, 5.0, size=n_rows),
            "FLUX_Z_desi": rng.uniform(1.0, 5.0, size=n_rows),
            "FLUX_IVAR_G_desi": np.full(n_rows, 4.0),
            "FLUX_IVAR_R_desi": np.full(n_rows, 4.0),
            "FLUX_IVAR_Z_desi": np.full(n_rows, 4.0),
            "SHAPE_R_ls": rng.uniform(0.2, 2.0, size=n_rows),
            "SHAPE_E1_ls": rng.normal(0.0, 0.1, size=n_rows),
            "SHAPE_E2_ls": rng.normal(0.0, 0.1, size=n_rows),
            "EBV_ls": rng.uniform(0.01, 0.08, size=n_rows),
        }
    )
    cat.to_parquet(root / "catalog.parquet", index=False)
    flux = (np.abs(rng.normal(2.0, 0.4, size=(n_rows, length))) + 0.2).astype(
        np.float32
    )
    ivar = np.ones((n_rows, length), dtype=np.float32)
    mask = np.zeros((n_rows, length), dtype=bool)
    ivar[0, 5] = 0.0
    mask[1, 7] = True
    wave = np.linspace(3600.0, 9824.0, length, dtype=np.float32)
    np.save(root / "spectra_flux.npy", flux)
    np.save(root / "spectra_ivar.npy", ivar)
    np.save(root / "spectra_mask.npy", mask)
    np.save(root / "spectra_wave.npy", wave)
    return root


def _write_manifest(
    csv_path: pathlib.Path,
    *,
    commit: str = "abc1234",
    dirty: bool = False,
    expected_patches: dict[str, list[str]] | None = None,
    settings: dict[str, Any] | None = None,
) -> None:
    cfg = {
        "n_columns": 120,
        "n_folds": 5,
        "desi_healpix_order": 6,
        "vdisp_min": 70.0,
        "vdisp_max": 420.0,
        "vdisp_max_rel_err": 0.2,
        "split_seed": 582,
    }
    if settings:
        cfg.update(settings)
    payload = {
        "runs": [
            {
                "run": "r0",
                "commit": commit,
                "dirty": dirty,
                "expected_patches": expected_patches or {},
                "comparison_settings": cfg,
            }
        ]
    }
    csv_path.with_name(csv_path.name + ".manifest.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def _synth_summary_rows(
    study: Any,
    *,
    sdss_patches: int = 25,
    desi_patches: int = 12,
    seeds: tuple[int, ...] = (0, 1, 2),
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
    crps_map: dict[tuple[str, str, str], float] | None = None,
    time_map: dict[str, float] | None = None,
    encode_time_map: dict[str, float] | None = None,
    tabicl_crps_map: dict[tuple[str, str, str], float] | None = None,
    include_tabicl: bool = True,
    include_desi: bool = True,
    include_stage2: bool = False,
    masked_mult: dict[tuple[str, str], float] | None = None,
    tabicl_sdss_patches: int | None = None,
) -> list[dict[str, Any]]:
    """Constructs synthetic per-patch CSV rows with known CRPS values."""
    if crps_map is None:
        crps_map = {}
    if time_map is None:
        time_map = {}
    if encode_time_map is None:
        encode_time_map = {}
    if tabicl_crps_map is None:
        tabicl_crps_map = crps_map
    if masked_mult is None:
        masked_mult = {}
    rows: list[dict[str, Any]] = []
    targets = [
        ("sdss", "z", sdss_patches),
        ("sdss", "veldisp", sdss_patches),
    ]
    if include_desi:
        targets.extend(
            [
                ("desi", "z", desi_patches),
                ("desi", "log_mstar", desi_patches),
                ("desi", "log_sfr", desi_patches),
            ]
        )
    backends = [("tabpfn", "v3.5")]
    if include_tabicl:
        backends.append(("tabicl", "v2"))
    for survey, target, n_p in targets:
        for bk, ver in backends:
            p_lim = (
                tabicl_sdss_patches
                if (
                    bk == "tabicl"
                    and survey == "sdss"
                    and tabicl_sdss_patches is not None
                )
                else n_p
            )
            patch_names = (
                [f"{i:02d}" for i in range(p_lim)]
                if survey == "sdss"
                else [f"hp6_{i}" for i in range(p_lim)]
            )
            for arm in study.STAGE1_ARMS:
                base_val = (
                    tabicl_crps_map if bk == "tabicl" else crps_map
                ).get((survey, target, arm), 1.0)
                sec = time_map.get(arm, 5.0)
                enc_sec = encode_time_map.get(arm, 0.0)
                for pi, pname in enumerate(patch_names):
                    fold = folds[pi % len(folds)]
                    jitter = 1.0 + 0.002 * ((pi % 5) - 2)
                    for sd in seeds:
                        row = {col: None for col in study.COLUMNS}
                        row.update(
                            {
                                "survey": survey,
                                "target": target,
                                "feature_set": "spectrum_only",
                                "mask_mode": "stored",
                                "arm": arm,
                                "backend": bk,
                                "version": ver,
                                "params": "{}",
                                "n_columns": 120,
                                "seed": sd,
                                "fold": fold,
                                "patch": pname,
                                "n_train": 4000,
                                "n_test": 200,
                                "crps": base_val * jitter,
                                "fit_seconds": sec,
                                "score_seconds": 1.0,
                                "encode_seconds": enc_sec,
                                "status": "ok",
                                "run": "r0",
                            }
                        )
                        rows.append(row)
                        if (
                            include_stage2
                            and survey == "sdss"
                            and arm in study.STAGE2_ARMS
                        ):
                            mult = masked_mult.get((arm, target), 1.0)
                            rows.append(
                                {
                                    **row,
                                    "mask_mode": "masked",
                                    "crps": base_val * jitter * mult,
                                }
                            )
    return rows


def test_registry_and_dry_run(
    study: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    assert len(study.STAGE1_ARMS) == 12
    assert len(study._spectra_study_summary.SHIPPED_ARMS) == 8
    assert len(study._spectra_study_summary.PRIMARY_TARGETS) == 5
    assert study.main(["--dry-run", "--surveys", "all", "--stage", "all"]) == 0
    out = capsys.readouterr().out
    assert "spectra_study dry-run: 28 ok, 0 failed" in out


def test_flux_grid_alignment_normalization_512_and_zero_leakage(
    study: Any,
) -> None:
    # Exact log10(lambda) 1e-4 alignment with zero interpolation & pad strip.
    w0 = 10.0 ** (3.58 + 1e-4 * np.arange(10))
    f0 = np.full(10, 2.0, dtype=np.float64)
    f0[4] = 6.0
    w1 = 10.0 ** (3.58 + 1e-4 * np.arange(2, 12))
    f1 = np.full(10, 4.0, dtype=np.float64)
    # Median <= 0 falls back to RMS; all-zero falls back to 1.0.
    f_neg = np.array([-3.0, -3.0, -3.0, 3.0], dtype=np.float64)
    assert np.isclose(study._spectrum_scale(f_neg), 3.0, atol=1e-12)
    assert study._spectrum_scale(np.zeros(5, dtype=np.float64)) == 1.0

    # Train rows only; test row shifts outside grid without changing fit.
    tr_items = [np.column_stack((f0, w0)), np.column_stack((f1, w1))]
    enc = study._FluxGridEncoder(resample_512=False)
    Z_tr_a = enc.fit_transform(tr_items)
    log_min_a, grid_len_a = enc._log_min_, enc._grid_len_
    assert grid_len_a == 12
    # Row 0 leaves trailing 2 slots NaN; row 1 leaves leading 2 slots NaN.
    assert np.isnan(Z_tr_a[0, 10:]).all()
    assert np.isnan(Z_tr_a[1, :2]).all()
    np.testing.assert_allclose(Z_tr_a[0, 4], 3.0, atol=1e-12)

    w_out = 10.0 ** (3.58 + 1e-4 * np.arange(-5, 25))
    f_out = np.full(30, 5.0, dtype=np.float64)
    Z_te = enc.transform([np.column_stack((f_out, w_out))])
    assert enc._log_min_ == log_min_a and enc._grid_len_ == grid_len_a
    np.testing.assert_array_equal(Z_tr_a, enc.transform(tr_items))
    assert Z_te.shape == (1, 12) and np.isfinite(Z_te).all()

    # Parity of resample_512 with torch F.interpolate(align_corners=False).
    rng = np.random.default_rng(19)
    sig = rng.normal(size=137)
    got = study._resample_linear_512(sig)
    ref = (
        torch.nn.functional.interpolate(
            torch.tensor(sig, dtype=torch.float64).view(1, 1, -1),
            size=512,
            mode="linear",
            align_corners=False,
        )
        .view(-1)
        .numpy()
    )
    np.testing.assert_allclose(got, ref, atol=1e-6)


def test_sdss_veldisp_cut_masking_and_desi_photometry_loading(
    study: Any, tmp_path: pathlib.Path
) -> None:
    sdss_dir = _write_sdss_dir(tmp_path / "sdss")
    stored = study._load_sdss(
        sdss_dir,
        mask_mode="stored",
        n_folds=5,
        vdisp_min=70.0,
        vdisp_max=420.0,
        vdisp_max_rel_err=0.2,
    )
    masked = study._load_sdss(
        sdss_dir,
        mask_mode="masked",
        n_folds=5,
        vdisp_min=70.0,
        vdisp_max=420.0,
        vdisp_max_rel_err=0.2,
    )
    assert "SPECTROFLUX_R" not in stored["X"].columns
    assert stored["photometry_cols"] == ()
    _, keep_v = stored["targets"]["veldisp"]
    _, keep_all = stored["targets"]["veldisp_all"]
    assert int(keep_v.sum()) == 20  # 2 of 6 rows dropped per patch x 5 patches.
    assert int(keep_all.sum()) == 30
    # lambda <= 0 pad stripped on every row; bad pixels NaN only when masked.
    assert len(stored["X"]["spectrum"].iloc[0]) == 50
    assert np.isfinite(stored["X"]["spectrum"].iloc[0][3])
    assert np.isfinite(stored["X"]["spectrum"].iloc[0][5])
    assert np.isnan(masked["X"]["spectrum"].iloc[0][3])
    assert np.isnan(masked["X"]["spectrum"].iloc[0][5])
    np.testing.assert_array_equal(stored["fold_ids"], masked["fold_ids"])

    desi_dir = _write_desi_dir(tmp_path / "desi")
    desi = study._load_desi(desi_dir, n_folds=5, healpix_order=6)
    assert len(desi["expected_patches"]) == 5
    assert set(desi["photometry_cols"]) == set(study.DESI_PHOTOMETRY)
    assert np.isnan(desi["X"]["spectrum"].iloc[0][5])
    assert np.isnan(desi["X"]["spectrum"].iloc[1][7])
    assert set(desi["targets"]) == {"z", "log_mstar", "log_sfr"}


def test_end_to_end_pipeline_budgets_and_resume(
    study: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    # Exact oracle check for empirical training-target CRPS.
    rng = np.random.default_rng(7)
    y_tr_o = rng.normal(1.2, 0.7, size=19)
    y_te_o = rng.normal(1.0, 0.9, size=11)
    got_crps = study._empirical_crps(y_tr_o, y_te_o)
    term2 = float(np.mean(np.abs(y_tr_o[:, None] - y_tr_o[None, :])))
    ref_crps = np.mean(np.abs(y_tr_o[None, :] - y_te_o[:, None]), axis=1) - (
        0.5 * term2
    )
    np.testing.assert_allclose(got_crps, ref_crps, atol=1e-12)

    fakes.install("tabpfn", monkeypatch)
    fake_encoders.install(monkeypatch, tmp_path / "weights")
    monkeypatch.setattr(lazy, "is_cached", lambda *a, **kw: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    sdss_dir = _write_sdss_dir(
        tmp_path / "sdss", n_patches=4, per_patch=4, length_base=28
    )
    desi_dir = _write_desi_dir(
        tmp_path / "desi", n_patches=4, per_patch=4, length=32
    )
    out_csv = tmp_path / "out.csv"
    argv = [
        "--out",
        str(out_csv),
        "--sdss-dir",
        str(sdss_dir),
        "--targets",
        "z",
        "--surveys",
        "sdss",
        "--arms",
        "default",
        "stats",
        "flux_pca",
        "moment",
        "moment+stats",
        "chronos2",
        "none",
        "--seeds",
        "0",
        "--n-columns",
        "12",
        "--n-folds",
        "2",
        "--stage",
        "1",
    ]
    assert study.main(argv) == 0
    df = pd.read_csv(out_csv)
    assert list(df.columns) == list(study.COLUMNS)
    assert (df["status"] == "ok").all()
    assert np.isfinite(df["crps"]).all()
    sdss_s1 = df.loc[(df["survey"] == "sdss") & (df["mask_mode"] == "stored")]
    assert (
        int(sdss_s1.loc[sdss_s1["arm"] == "default", "n_features"].iloc[0])
        <= 12
    )
    assert (
        int(sdss_s1.loc[sdss_s1["arm"] == "stats", "n_features"].iloc[0]) == 60
    )
    fp_nf = int(sdss_s1.loc[sdss_s1["arm"] == "flux_pca", "n_features"].iloc[0])
    assert 1 <= fp_nf <= 12
    assert (
        int(sdss_s1.loc[sdss_s1["arm"] == "moment+stats", "n_features"].iloc[0])
        > 60
    )
    # Spectrum-only none uses empirical floor (0 features, 0 encode time).
    none_rows = sdss_s1.loc[sdss_s1["arm"] == "none"]
    assert (none_rows["n_features"] == 0).all()
    assert (none_rows["encode_seconds"] == 0.0).all()
    assert (none_rows["fit_seconds"] == 0.0).all()
    assert (none_rows["crps"] > 0.0).all()
    # Pretrained arms share one uncached encode timing per survey/mask_mode.
    for arm in ("default", "moment", "chronos2"):
        assert (
            sdss_s1.loc[sdss_s1["arm"] == arm, "encode_seconds"] > 0.0
        ).all()
    for arm in ("stats", "flux_pca"):
        assert (
            sdss_s1.loc[sdss_s1["arm"] == arm, "encode_seconds"] == 0.0
        ).all()
    enc_def = float(
        sdss_s1.loc[sdss_s1["arm"] == "default", "encode_seconds"].iloc[0]
    )
    enc_mom = float(
        sdss_s1.loc[sdss_s1["arm"] == "moment", "encode_seconds"].iloc[0]
    )
    enc_ms = float(
        sdss_s1.loc[sdss_s1["arm"] == "moment+stats", "encode_seconds"].iloc[0]
    )
    assert enc_def == enc_mom == enc_ms

    # Verify spectrum-only none never invokes the tabular model.
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("model should not be called for empty none")

    with monkeypatch.context() as mp:
        mp.setattr(study._common, "make_model", _boom)
        X_empty = pd.DataFrame(index=range(6))
        pp, meta = study._run_fold_arm(
            "none",
            X_empty.iloc[:4],
            np.array([0.1, 0.2, 0.3, 0.4]),
            X_empty.iloc[4:],
            np.array([0.25, 0.35]),
            np.array(["00", "01"]),
            n_columns=12,
            model_spec="tabpfn:v3.5",
            params={},
            seed=0,
        )
    assert meta["n_features"] == 0 and meta["encode_seconds"] == 0.0
    assert set(pp) == {"00", "01"}

    out_desi = tmp_path / "desi.csv"
    assert (
        study.main(
            [
                "--out",
                str(out_desi),
                "--desi-dir",
                str(desi_dir),
                "--surveys",
                "desi",
                "--targets",
                "z",
                "--feature-set",
                "spectrum_phot",
                "--arms",
                "none",
                "--seeds",
                "0",
                "--n-columns",
                "12",
                "--n-folds",
                "2",
            ]
        )
        == 0
    )
    df_desi = pd.read_csv(out_desi)
    assert (df_desi.loc[df_desi["arm"] == "none", "n_features"] == 13).all()

    # Manifest does not leak full local directory paths.
    manifest_text = out_csv.with_name(
        out_csv.name + ".manifest.json"
    ).read_text(encoding="utf-8")
    assert str(tmp_path) not in manifest_text
    # Refuses existing --out without --resume; --resume skips completed keys.
    n_before = len(df)
    with pytest.raises(ValueError, match="--resume"):
        study.main(argv)
    assert study.main([*argv, "--resume"]) == 0
    assert len(pd.read_csv(out_csv)) == n_before


def test_summary_all_rules_stage2_and_completeness(
    study: Any, tmp_path: pathlib.Path
) -> None:
    def _run(
        rows: list[dict[str, Any]], tag: str, **man_kw: Any
    ) -> dict[str, Any]:
        path = tmp_path / f"{tag}.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        _write_manifest(path, **man_kw)
        return study.summarize(path, n_boot=100, seed=0)

    # Positive triggers across Rules 1-6 + Stage 2.
    crps_pos: dict[tuple[str, str, str], float] = {}
    for s, t in study._spectra_study_summary.PRIMARY_TARGETS:
        crps_pos[(s, t, "none")] = 2.0
        crps_pos[(s, t, "default")] = 1.0
        crps_pos[(s, t, "stats")] = 0.90  # 10% better than default -> Rule 5.
        crps_pos[(s, t, "moment")] = 1.0
        crps_pos[(s, t, "mantis")] = 0.92 if s == "sdss" else 1.0  # Rule 2.
        crps_pos[(s, t, "moment_mean")] = (
            0.90 if (s, t) == ("sdss", "z") else 1.0
        )  # Rule 3.
        crps_pos[(s, t, "flux_pca_512")] = 1.0
        crps_pos[(s, t, "flux_pca")] = (
            0.70  # >10% better than shipped & 512 -> Rules 1 & 4.
        )
        crps_pos[(s, t, "flux_pca+stats")] = (
            0.695  # within 2% of flux_pca -> Rule 6 tie-break.
        )
    times = {"flux_pca": 10.0, "flux_pca+stats": 50.0}
    res_pos = _run(
        _synth_summary_rows(
            study,
            crps_map=crps_pos,
            time_map=times,
            include_stage2=True,
            masked_mult={("flux_pca", "z"): 0.95},
        ),
        "pos",
    )
    rules = res_pos["rules"]
    assert rules["rule1_flux_pca"]["verdict"] == "recommend_flux_pca_encoder"
    assert (
        rules["rule2_default_network"]["verdict"]
        == "change_default_network_to_mantis"
    )
    assert (
        rules["rule3_spatial_pooling"]["verdict"]
        == "reconsider_spatial_pooling"
    )
    assert (
        rules["rule4_resolution_512"]["verdict"] == "name_512_resolution_limit"
    )
    assert (
        rules["rule5_statistics_default"]["verdict"]
        == "propose_statistics_default"
    )
    assert rules["rule6_ranking"]["complete"] is True
    # flux_pca+stats is 0.7% lower (<=2%) but 5x slower -> flux_pca first.
    assert rules["rule6_ranking"]["ranking"][0]["arm"] == "flux_pca"
    assert (
        rules["stage2_masking"]["verdict"] == "open_masking_input_contract_task"
    )

    # Rule 6 includes uncached encode_seconds in the 2% tie-break cost.
    res_enc_tie = _run(
        _synth_summary_rows(
            study,
            crps_map=crps_pos,
            time_map={"flux_pca": 10.0, "flux_pca+stats": 10.0},
            encode_time_map={"flux_pca": 100.0, "flux_pca+stats": 1.0},
        ),
        "enc_tie",
    )
    assert res_enc_tie["rules"]["rule6_ranking"]["complete"] is True
    assert (
        res_enc_tie["rules"]["rule6_ranking"]["ranking"][0]["arm"]
        == "flux_pca+stats"
    )

    # Rule 1 via veldisp + z <= 2% worse.
    crps_vdisp: dict[tuple[str, str, str], float] = {}
    for s, t in study._spectra_study_summary.PRIMARY_TARGETS:
        crps_vdisp[(s, t, "none")] = 2.0
        crps_vdisp[(s, t, "flux_pca")] = (
            0.80 if (s, t) == ("sdss", "veldisp") else 1.01
        )
    res_v = _run(_synth_summary_rows(study, crps_map=crps_vdisp), "r1_vdisp")
    assert (
        res_v["rules"]["rule1_flux_pca"]["verdict"]
        == "recommend_flux_pca_encoder"
    )

    # Completeness failures -> undecided.
    r_10p = _run(
        _synth_summary_rows(study, sdss_patches=10, crps_map=crps_pos),
        "miss_patches",
    )
    assert r_10p["rules"]["rule2_default_network"]["verdict"] == "undecided"
    assert r_10p["rules"]["rule4_resolution_512"]["verdict"] == "undecided"

    r_1s = _run(
        _synth_summary_rows(study, seeds=(0,), crps_map=crps_pos), "one_seed"
    )
    assert r_1s["rules"]["rule5_statistics_default"]["verdict"] == "undecided"

    r_4f = _run(
        _synth_summary_rows(study, folds=(0, 1, 2, 3), crps_map=crps_pos),
        "miss_fold",
    )
    assert r_4f["rules"]["rule2_default_network"]["verdict"] == "undecided"

    r_notab = _run(
        _synth_summary_rows(study, include_tabicl=False, crps_map=crps_pos),
        "no_tabicl",
    )
    assert r_notab["rules"]["rule1_flux_pca"]["verdict"] == "undecided"
    assert r_notab["rules"]["rule2_default_network"]["verdict"] == "undecided"

    r_part_tab = _run(
        _synth_summary_rows(study, tabicl_sdss_patches=10, crps_map=crps_pos),
        "partial_tabicl",
    )
    assert r_part_tab["rules"]["rule4_resolution_512"]["verdict"] == "undecided"

    r_nodesi = _run(
        _synth_summary_rows(study, include_desi=False, crps_map=crps_pos),
        "no_desi",
    )
    assert r_nodesi["rules"]["rule1_flux_pca"]["verdict"] == "undecided"
    assert (
        r_nodesi["rules"]["rule5_statistics_default"]["verdict"] == "undecided"
    )
    assert r_nodesi["rules"]["rule6_ranking"]["complete"] is False

    # Mixed manifests refused.
    p_a = tmp_path / "pos.csv"
    p_b = tmp_path / "bad_man.csv"
    pd.DataFrame(_synth_summary_rows(study)).to_csv(p_b, index=False)
    _write_manifest(p_b, settings={"n_columns": 64})
    with pytest.raises(ValueError, match="mixed settings"):
        study.summarize([p_a, p_b], n_boot=100, seed=0)
