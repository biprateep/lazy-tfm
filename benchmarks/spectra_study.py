# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Galaxy-spectrum encoder benchmark for the issue #582 protocol.

Compares 12 encoder configurations across SDSS (redshift and velocity
dispersion across 25 sky patches) and DESI (redshift, log stellar mass, and
log star formation rate across HEALPix sky patches) with 5-fold GroupKFold
splits, whole-patch CRPS bootstrap intervals, and an optional Stage 2
SDSS bad-pixel masking comparison.

Run offline checks or GPU sweeps (never downloads weights unless asked)::

    python benchmarks/spectra_study.py --dry-run --surveys all
    python benchmarks/spectra_study.py --out s582_tabpfn.csv \
        --sdss-dir <sdss_dir> --desi-dir <desi_dir>
    python benchmarks/spectra_study.py --out s582_tabicl.csv \
        --sdss-dir <sdss_dir> --desi-dir <desi_dir> --models tabicl:v2
    python benchmarks/spectra_study.py --out s582_stage2.csv \
        --sdss-dir <sdss_dir> --surveys sdss --stage 2
    python benchmarks/spectra_study.py --summarize \
        s582_tabpfn.csv s582_tabicl.csv s582_stage2.csv
"""

from __future__ import annotations

import argparse
from collections.abc import Hashable, Mapping, Sequence
import gc
import math
import pathlib
import sys
import time
import traceback
from typing import Any
import uuid

import _common
import _spectra_study_summary
import numpy as np
import pandas as pd
from sklearn import base as sklearn_base
from sklearn import model_selection

import lazy
from lazy import spectrum as lazy_spectrum
from lazy import time as lazy_time
from lazy.encoders import _base

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPLIT_SEED = 582
SDSS_LOG_STEP = 1e-4
VDISP_MIN = 70.0
VDISP_MAX = 420.0
VDISP_MAX_REL_ERR = 0.2
STAGE1_ARMS = _spectra_study_summary.STAGE1_ARMS
STAGE2_ARMS = _spectra_study_summary.STAGE2_ARMS
DESI_PHOTOMETRY: tuple[str, ...] = (
    "mag_g",
    "mag_r",
    "mag_i",
    "mag_z",
    "mag_w1",
    "mag_w2",
    "mag_err_g",
    "mag_err_r",
    "mag_err_z",
    "shape_r",
    "shape_e1",
    "shape_e2",
    "ebv",
)
COLUMNS: tuple[str, ...] = (
    "survey",
    "target",
    "feature_set",
    "mask_mode",
    "arm",
    "backend",
    "version",
    "params",
    "n_columns",
    "seed",
    "fold",
    "patch",
    "n_train",
    "n_test",
    "crps",
    "nll",
    "rmse",
    "fit_seconds",
    "score_seconds",
    "encode_seconds",
    "n_features",
    "peak_rss_mib",
    "peak_gpu_mib",
    "peak_gpu_reserved_mib",
    "status",
    "run",
    "error",
)
_PRETRAINED_ENCODER_SPEC: dict[str, tuple[str, str, str]] = {
    "default": ("spectrum", "moment-1-small", "spatial"),
    "moment": ("spectrum", "moment-1-small", "spatial"),
    "moment+stats": ("spectrum", "moment-1-small", "spatial"),
    "mantis": ("spectrum", "mantis-v2", "spatial"),
    "mantis+stats": ("spectrum", "mantis-v2", "spatial"),
    "moment_mean": ("spectrum", "moment-1-small", "mean"),
    "chronos2": ("time", "chronos-2", "spatial"),
}


def summarize(
    csv_paths: pathlib.Path | Sequence[pathlib.Path],
    *,
    n_boot: int = _spectra_study_summary.BOOTSTRAP_RESAMPLES,
    seed: int = _spectra_study_summary.BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Delegates to :func:`_spectra_study_summary.summarize`."""
    return _spectra_study_summary.summarize(csv_paths, n_boot=n_boot, seed=seed)


def _spectrum_scale(flux: np.ndarray[Any, Any]) -> float:
    """Computes median scale, falling back to RMS when median <= 0."""
    finite = flux[np.isfinite(flux)]
    if finite.size == 0:
        return 1.0
    med = float(np.median(finite))
    if math.isfinite(med) and med > 0.0:
        return med
    rms = math.sqrt(float(np.mean(finite * finite)))
    return rms if math.isfinite(rms) and rms > 0.0 else 1.0


def _resample_linear_512(values: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Interpolates gaps and resamples 1-D values to 512 points.

    Matches PyTorch ``F.interpolate(..., size=512, mode='linear',
    align_corners=False)``.
    """
    arr = np.asarray(values, dtype=np.float64)
    length = arr.size
    if length == 0:
        return np.zeros(512, dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.full(512, np.nan, dtype=np.float64)
    if not finite.all():
        idx = np.arange(length, dtype=np.float64)
        good = np.flatnonzero(finite)
        arr = np.interp(idx, good.astype(np.float64), arr[good])
    if length == 1:
        return np.full(512, float(arr[0]), dtype=np.float64)
    pos = np.clip(
        (np.arange(512, dtype=np.float64) + 0.5) * (float(length) / 512.0)
        - 0.5,
        0.0,
        float(length - 1),
    )
    return np.interp(pos, np.arange(length, dtype=np.float64), arr)


def _extract_sdss_item(
    flux: np.ndarray[Any, Any],
    wave: np.ndarray[Any, Any],
    ivar: np.ndarray[Any, Any],
    mask: np.ndarray[Any, Any],
    *,
    mask_mode: str,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Strips ``lambda <= 0`` pad pixels and optionally masks bad pixels."""
    valid_lam = np.isfinite(wave) & (wave > 0.0)
    f_pos = np.asarray(flux[valid_lam], dtype=np.float64).copy()
    w_pos = np.asarray(wave[valid_lam], dtype=np.float64).copy()
    if mask_mode == "masked":
        iv_pos = np.asarray(ivar[valid_lam], dtype=np.float64)
        mk_pos = np.asarray(mask[valid_lam], dtype=bool)
        bad = (iv_pos <= 0.0) | mk_pos | (~np.isfinite(iv_pos))
        f_pos[bad] = np.nan
    return f_pos, w_pos


class _FluxGridEncoder(_base.BaseEncoder):
    """Leak-free common-grid normalized flux encoder for ``Tabularizer``.

    Accepts either 1-D aligned flux arrays (DESI) or 2-D ``(L, 2)``
    ``[flux, wavelength]`` arrays (SDSS, stripped of ``lambda <= 0`` padding).
    Fits the common wavelength grid strictly on training rows without
    interpolation; uncovered pixels stay ``NaN``. Each spectrum is divided by
    its positive median, falling back to RMS when median <= 0.
    """

    modality = "spectrum"
    barrier_reason = "common-grid flux alignment selects discrete grid slots"

    def __init__(
        self,
        *,
        resample_512: bool = False,
        log_step: float = SDSS_LOG_STEP,
        batch_size: int = 1024,
        cache: bool = False,
    ) -> None:
        self.resample_512 = resample_512
        self.log_step = log_step
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        return int(self._width_)

    def fit(  # noqa: GS030 - scikit-learn's X, y.
        self, X: Any, y: Any = None
    ) -> _FluxGridEncoder:
        del y
        items = _base._as_items(X)  # noqa: SLF001 - shared parser.
        valid = [it for it in items if not _base._is_missing(it)]  # noqa: SLF001
        if not valid:
            raise ValueError("_FluxGridEncoder requires at least one item")
        first = np.asarray(valid[0], dtype=np.float64)
        if first.ndim == 1:
            self._mode_ = "fixed"
            self._grid_len_ = int(first.size)
            self._log_min_ = 0.0
            self._log_step_ = float(self.log_step)
            for it in valid[1:]:
                arr = np.asarray(it, dtype=np.float64)
                if arr.ndim != 1 or arr.size != self._grid_len_:
                    raise ValueError(
                        "1-D spectra must share a common length; pass"
                        " (L, 2) [flux, wave] arrays for variable grids"
                    )
        elif first.ndim == 2 and first.shape[1] == 2:
            self._mode_ = "log_wave"
            step = float(self.log_step)
            log_min = math.inf
            log_max = -math.inf
            for it in valid:
                arr = np.asarray(it, dtype=np.float64)
                if arr.ndim != 2 or arr.shape[1] != 2:
                    raise ValueError(
                        f"expected (L, 2) [flux, wave] array, got {arr.shape}"
                    )
                wave = arr[:, 1]
                pos = wave[np.isfinite(wave) & (wave > 0.0)]
                if pos.size == 0:
                    continue
                log_w = np.log10(pos)
                log_min = min(log_min, float(log_w.min()))
                log_max = max(log_max, float(log_w.max()))
            if not math.isfinite(log_min):
                raise ValueError("no positive wavelengths found during fit")
            # Snap grid origin to an integer multiple of log_step.
            snapped_min = math.floor(log_min / step + 1e-6) * step
            n_bins = int(round((log_max - snapped_min) / step)) + 1
            self._log_min_ = float(snapped_min)
            self._log_step_ = step
            self._grid_len_ = max(n_bins, 1)
        else:
            raise ValueError(
                "expected 1-D flux or 2-D (L, 2) [flux, wave], "
                f"got {first.shape}"
            )
        self._width_ = 512 if self.resample_512 else self._grid_len_
        self._n_features_out = self._width_
        return self

    def _align_one(self, item: Any) -> np.ndarray[Any, Any]:
        arr = np.asarray(item, dtype=np.float64)
        if self._mode_ == "fixed":
            flux = arr.copy()
            scale = _spectrum_scale(flux)
            normed = flux / scale
            return _resample_linear_512(normed) if self.resample_512 else normed
        flux_raw = arr[:, 0]
        wave_raw = arr[:, 1]
        pos = np.isfinite(wave_raw) & (wave_raw > 0.0)
        flux = flux_raw[pos]
        wave = wave_raw[pos]
        grid = np.full(self._grid_len_, np.nan, dtype=np.float64)
        if wave.size > 0:
            scale = _spectrum_scale(flux)
            idx = np.rint(
                (np.log10(wave) - self._log_min_) / self._log_step_
            ).astype(np.intp)
            in_bounds = (idx >= 0) & (idx < self._grid_len_)
            grid[idx[in_bounds]] = flux[in_bounds] / scale
        return _resample_linear_512(grid) if self.resample_512 else grid

    def _checked(
        self, rows: Any, n_items: int, width: int
    ) -> np.ndarray[Any, Any]:
        """Allows NaN for uncovered/masked pixels while rejecting inf."""
        arr = np.asarray(rows, dtype=np.float64)
        expected = (n_items, width)
        if arr.shape != expected:
            raise ValueError(
                f"{type(self).__name__}._encode returned shape {arr.shape}"
                f" for {n_items} items; expected {expected}"
            )
        if np.isinf(arr).any():
            raise ValueError(
                f"{type(self).__name__}._encode returned infinite values"
            )
        return arr

    def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
        out = np.empty((len(items), self._width_), dtype=np.float64)
        for row_idx, item in enumerate(items):
            out[row_idx] = self._align_one(item)
        return out


class _DryRunSpectrumEncoder(_base.BaseEncoder):
    """Deterministic offline stand-in for pretrained spectral encoders."""

    modality = "spectrum"

    def __init__(
        self,
        *,
        width: int = 128,
        seed: int = 0,
        batch_size: int = 64,
        cache: bool = False,
    ) -> None:
        self.width = width
        self.seed = seed
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        return int(self.width)

    def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
        rng = np.random.default_rng(int(self.seed))
        out = np.zeros((len(items), int(self.width)), dtype=np.float64)
        for idx, item in enumerate(items):
            arr = np.asarray(item, dtype=np.float64).ravel()
            finite = arr[np.isfinite(arr)]
            mean = float(finite.mean()) if finite.size else 0.0
            std = float(finite.std()) if finite.size else 1.0
            out[idx] = mean + std * rng.normal(size=int(self.width))
        return out


class _DryRunRegressor(sklearn_base.BaseEstimator):
    """Minimal offline regressor stand-in returning a Gaussian Histogram."""

    def fit(self, X: Any, y: Any) -> _DryRunRegressor:
        y_arr = np.asarray(y, dtype=np.float64)
        self.mean_ = float(np.mean(y_arr))
        self.std_ = max(float(np.std(y_arr)), 1e-3)
        self.n_features_in_ = int(np.asarray(X).shape[1])
        self.grid_ = lazy.Grid.linear(
            self.mean_ - 4.0 * self.std_,
            self.mean_ + 4.0 * self.std_,
            32,
            normalization="histogram",
        )
        return self

    def predict_proba(self, X: Any, y_grid: Any = None) -> np.ndarray[Any, Any]:
        del y_grid
        n_rows = len(X)
        centers = self.grid_.centers
        widths = self.grid_.widths
        pdf = np.exp(-0.5 * ((centers - self.mean_) / self.std_) ** 2)
        pdf = pdf / float(np.sum(pdf * widths))
        return np.tile(pdf, (n_rows, 1))


def _load_sdss(
    sdss_dir: pathlib.Path,
    *,
    mask_mode: str,
    n_folds: int,
    vdisp_min: float,
    vdisp_max: float,
    vdisp_max_rel_err: float,
) -> dict[str, Any]:
    """Loads local SDSS sky-patch parquets without using ``SPECTROFLUX_*``."""
    import pyarrow.parquet as pq  # noqa: PLC0415 - optional dependency.

    parts = sorted((sdss_dir / "parts").glob("*.parquet"))
    if not parts:
        raise FileNotFoundError(
            f"no parquet files found in {sdss_dir / 'parts'}"
        )
    spectra: list[np.ndarray[Any, Any]] = []
    grid_items: list[np.ndarray[Any, Any]] = []
    scales: list[float] = []
    patches: list[str] = []
    z_vals: list[float] = []
    vdisp_vals: list[float] = []
    vdisp_err_vals: list[float] = []
    for path in parts:
        patch_name = path.stem
        table = pq.read_table(
            path, columns=["Z", "VDISP", "VDISP_ERR", "spectrum"]
        )
        z_arr = table["Z"].to_numpy(zero_copy_only=False).astype(np.float64)
        v_arr = table["VDISP"].to_numpy(zero_copy_only=False).astype(np.float64)
        ve_arr = (
            table["VDISP_ERR"].to_numpy(zero_copy_only=False).astype(np.float64)
        )
        spec_col = table["spectrum"].combine_chunks()
        fluxes = spec_col.field("flux")
        ivars = spec_col.field("ivar")
        waves = spec_col.field("lambda")
        masks = spec_col.field("mask")
        for row_idx in range(table.num_rows):
            f_pos, w_pos = _extract_sdss_item(
                np.asarray(fluxes[row_idx].as_py(), dtype=np.float64),
                np.asarray(waves[row_idx].as_py(), dtype=np.float64),
                np.asarray(ivars[row_idx].as_py(), dtype=np.float64),
                np.asarray(masks[row_idx].as_py(), dtype=bool),
                mask_mode=mask_mode,
            )
            spectra.append(f_pos)
            grid_items.append(np.column_stack((f_pos, w_pos)))
            scales.append(_spectrum_scale(f_pos))
            patches.append(patch_name)
            z_vals.append(float(z_arr[row_idx]))
            vdisp_vals.append(float(v_arr[row_idx]))
            vdisp_err_vals.append(float(ve_arr[row_idx]))
    patch_arr = np.asarray(patches, dtype=object)
    gkf = model_selection.GroupKFold(n_splits=n_folds)
    fold_ids = np.full(len(patch_arr), -1, dtype=np.int64)
    for fold_idx, (_, te_idx) in enumerate(
        gkf.split(np.zeros(len(patch_arr)), groups=patch_arr)
    ):
        fold_ids[te_idx] = fold_idx
    frame = pd.DataFrame(
        {
            "spectrum": pd.Series(spectra, dtype=object),
            "spectrum_grid": pd.Series(grid_items, dtype=object),
            "flux_scale": np.asarray(scales, dtype=np.float64),
        }
    )
    v_np = np.asarray(vdisp_vals, dtype=np.float64)
    ve_np = np.asarray(vdisp_err_vals, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        clean = (
            np.isfinite(v_np)
            & np.isfinite(ve_np)
            & (v_np >= vdisp_min)
            & (v_np <= vdisp_max)
            & ((ve_np / v_np) < vdisp_max_rel_err)
        )
    return {
        "survey": "sdss",
        "X": frame,
        "patches": patch_arr,
        "fold_ids": fold_ids,
        "expected_patches": sorted({str(p) for p in patch_arr}),
        "photometry_cols": (),
        "targets": {
            "z": (
                np.asarray(z_vals, dtype=np.float64),
                np.ones(len(patch_arr), dtype=bool),
            ),
            "veldisp": (v_np, clean),
            "veldisp_all": (v_np, np.isfinite(v_np)),
        },
    }


def _ab_mag(flux: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Converts nanomaggies to AB magnitudes, leaving non-positive as NaN."""
    arr = np.asarray(flux, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(arr > 0.0, 22.5 - 2.5 * np.log10(arr), np.nan)


def _load_desi(
    desi_dir: pathlib.Path,
    *,
    n_folds: int,
    healpix_order: int,
) -> dict[str, Any]:
    """Loads local DESI spectra, targets, HEALPix patches, and photometry."""
    cat = pd.read_parquet(desi_dir / "catalog.parquet")
    flux = np.load(desi_dir / "spectra_flux.npy", mmap_mode="r")
    ivar = np.load(desi_dir / "spectra_ivar.npy", mmap_mode="r")
    mask = np.load(desi_dir / "spectra_mask.npy", mmap_mode="r")
    _ = np.load(desi_dir / "spectra_wave.npy")
    n_rows = len(cat)
    spectra: list[np.ndarray[Any, Any]] = []
    scales: list[float] = []
    for row_idx in range(n_rows):
        f_row = np.asarray(flux[row_idx], dtype=np.float64).copy()
        iv_row = np.asarray(ivar[row_idx], dtype=np.float64)
        mk_row = np.asarray(mask[row_idx], dtype=bool)
        bad = (iv_row <= 0.0) | mk_row | (~np.isfinite(iv_row))
        f_row[bad] = np.nan
        spectra.append(f_row)
        scales.append(_spectrum_scale(f_row))
    hp = cat["_healpix_29"].to_numpy(dtype=np.int64) >> (
        2 * (29 - healpix_order)
    )
    patch_arr = np.asarray(
        [f"hp{healpix_order}_{int(p)}" for p in hp], dtype=object
    )
    gkf = model_selection.GroupKFold(n_splits=n_folds)
    fold_ids = np.full(n_rows, -1, dtype=np.int64)
    for fold_idx, (_, te_idx) in enumerate(
        gkf.split(np.zeros(n_rows), groups=patch_arr)
    ):
        fold_ids[te_idx] = fold_idx
    data: dict[str, Any] = {
        "spectrum": pd.Series(spectra, dtype=object),
        "spectrum_grid": pd.Series(spectra, dtype=object),
        "flux_scale": np.asarray(scales, dtype=np.float64),
    }
    for band in ("g", "r", "i", "z", "w1", "w2"):
        data[f"mag_{band}"] = _ab_mag(
            cat[f"FLUX_{band.upper()}_ls"].to_numpy(dtype=np.float64)
        )
    for band in ("g", "r", "z"):
        f_d = cat[f"FLUX_{band.upper()}_desi"].to_numpy(dtype=np.float64)
        iv_d = cat[f"FLUX_IVAR_{band.upper()}_desi"].to_numpy(dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            err = np.where(
                (f_d > 0.0) & (iv_d > 0.0),
                1.0857 / (f_d * np.sqrt(iv_d)),
                np.nan,
            )
        data[f"mag_err_{band}"] = err
    data["shape_r"] = cat["SHAPE_R_ls"].to_numpy(dtype=np.float64)
    data["shape_e1"] = cat["SHAPE_E1_ls"].to_numpy(dtype=np.float64)
    data["shape_e2"] = cat["SHAPE_E2_ls"].to_numpy(dtype=np.float64)
    data["ebv"] = cat["EBV_ls"].to_numpy(dtype=np.float64)
    z_arr = cat["Z_desi"].to_numpy(dtype=np.float64)
    lm_arr = cat["LOG_MSTAR_pv"].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        sfr_raw = cat["AVG_SFR_pv"].to_numpy(dtype=np.float64)
        lsfr_arr = np.where(sfr_raw > 0.0, np.log10(sfr_raw), np.nan)
    return {
        "survey": "desi",
        "X": pd.DataFrame(data),
        "patches": patch_arr,
        "fold_ids": fold_ids,
        "expected_patches": sorted({str(p) for p in patch_arr}),
        "photometry_cols": DESI_PHOTOMETRY,
        "targets": {
            "z": (z_arr, np.isfinite(z_arr)),
            "log_mstar": (lm_arr, np.isfinite(lm_arr)),
            "log_sfr": (lsfr_arr, np.isfinite(lsfr_arr)),
        },
    }


def _prepare_arm_frame(
    X: pd.DataFrame,
    arm: str,
    *,
    feature_set: str,
    photometry_cols: Sequence[str],
) -> pd.DataFrame:
    """Selects columns exposed to ``arm`` (never ``SPECTROFLUX_*``)."""
    keep_phot = list(photometry_cols) if feature_set == "spectrum_phot" else []
    if arm == "none":
        if keep_phot:
            return X[keep_phot].copy()
        return pd.DataFrame(index=X.index)
    if arm == "flux_pca" or arm == "flux_pca_512":
        return X[["spectrum_grid", "flux_scale", *keep_phot]].copy()
    if arm == "flux_pca+stats":
        return X[["spectrum_grid", "spectrum", "flux_scale", *keep_phot]].copy()
    return X[["spectrum", *keep_phot]].copy()


def _build_pipeline(
    arm: str,
    *,
    n_columns: int,
    model_spec: str,
    params: Mapping[str, Mapping[str, Any]],
    seed: int,
    dry_run: bool = False,
) -> Any:
    """Builds an unfitted ``Tabularizer + estimator`` pipeline for ``arm``."""
    est: Any = (
        _DryRunRegressor()
        if dry_run
        else _common.make_model(model_spec, params, seed, task="regression")
    )
    if arm == "none":
        return est
    stats_full = lazy.Source(lazy_spectrum.Statistics(), columns=None)
    stats_block = lazy.Source(columns=None)
    if arm in ("flux_pca", "flux_pca_512", "flux_pca+stats"):
        grid_enc = _FluxGridEncoder(resample_512=(arm == "flux_pca_512"))
        cols_spec: dict[Hashable, Any] = {
            "spectrum_grid": lazy.Source(
                grid_enc, columns="share", method="pca"
            )
        }
        if arm == "flux_pca+stats":
            cols_spec["spectrum"] = stats_full
        tab = lazy.Tabularizer(
            cols_spec,
            n_columns=max(n_columns - 1, 1),
            statistics=False,
            table="keep",
            random_state=seed,
        )
        return lazy.make_pipeline(tab, est)
    if arm == "default":
        spec: Any = (
            _DryRunSpectrumEncoder(width=max(n_columns + 8, 128), seed=seed + 7)
            if dry_run
            else "spectrum"
        )
        tab = lazy.Tabularizer(
            {"spectrum": spec},
            n_columns=n_columns,
            statistics=True,
            table="keep",
            random_state=seed,
        )
        return lazy.make_pipeline(tab, est)
    if arm == "stats":
        tab = lazy.Tabularizer(
            {"spectrum": stats_full},
            n_columns=n_columns,
            statistics=False,
            table="keep",
            random_state=seed,
        )
        return lazy.make_pipeline(tab, est)
    width = max(n_columns + 8, 128)
    if arm in ("moment", "moment+stats"):
        enc: Any = (
            _DryRunSpectrumEncoder(width=width, seed=seed)
            if dry_run
            else lazy_spectrum.Pretrained(
                model="moment-1-small", pooling="spatial", cache=True
            )
        )
        stat_opt: Any = stats_block if arm == "moment+stats" else False
    elif arm in ("mantis", "mantis+stats"):
        enc = (
            _DryRunSpectrumEncoder(width=width, seed=seed + 17)
            if dry_run
            else lazy_spectrum.Pretrained(
                model="mantis-v2", pooling="spatial", cache=True
            )
        )
        stat_opt = stats_block if arm == "mantis+stats" else False
    elif arm == "moment_mean":
        enc = (
            _DryRunSpectrumEncoder(width=width, seed=seed + 31)
            if dry_run
            else lazy_spectrum.Pretrained(
                model="moment-1-small", pooling="mean", cache=True
            )
        )
        stat_opt = False
    elif arm == "chronos2":
        enc = (
            _DryRunSpectrumEncoder(width=width, seed=seed + 47)
            if dry_run
            else lazy_time.Pretrained(
                model="chronos-2", pooling="spatial", cache=True
            )
        )
        stat_opt = False
    else:
        raise ValueError(f"unknown arm: {arm!r}")
    tab = lazy.Tabularizer(
        {"spectrum": lazy.Source(enc, columns="share", method="pca")},
        n_columns=n_columns,
        statistics=stat_opt,
        table="keep",
        random_state=seed,
    )
    return lazy.make_pipeline(tab, est)


def _emit(
    out: pathlib.Path,
    done: set[tuple[str, str, str, str, str, str, str, str, int, int, str]],
    key: tuple[str, str, str, str, str, str, str, str, int, int, str] | None,
    base_row: Mapping[str, Any],
    **overrides: Any,
) -> None:
    """Appends one result row to ``out`` and updates ``done``."""
    row: dict[str, Any] = {col: None for col in COLUMNS}
    row.update(base_row)
    row.update(overrides)
    _common.append(row, out)
    if key is not None:
        done.add(key)


def _load_done_keys(
    out: pathlib.Path,
) -> set[tuple[str, str, str, str, str, str, str, str, int, int, str]]:
    """Loads completed result keys from an existing CSV for ``--resume``."""
    if not out.exists():
        return set()
    df = pd.read_csv(out, dtype={"patch": str})
    done: set[tuple[str, str, str, str, str, str, str, str, int, int, str]] = (
        set()
    )
    for rec in df.to_dict(orient="records"):
        if str(rec.get("status", "")) == "ok":
            done.add(
                (
                    str(rec["survey"]),
                    str(rec["target"]),
                    str(rec["feature_set"]),
                    str(rec["mask_mode"]),
                    str(rec["arm"]),
                    str(rec["backend"]),
                    str(rec["version"]),
                    str(rec["params"]),
                    int(rec["seed"]),
                    int(rec["fold"]),
                    str(rec["patch"]),
                )
            )
    return done


def _score_by_patch(
    model: Any,
    X_te: pd.DataFrame,
    y_te: np.ndarray[Any, Any],
    patches_te: np.ndarray[Any, Any],
) -> dict[str, dict[str, float]]:
    """Scores one fitted fold model and aggregates metrics per sky patch."""
    grid = getattr(model, "_final_estimator", model).grid_
    pdfs = model.predict_proba(X_te)
    _, _, crps, nll = lazy.metrics.per_object_metrics(y_te, grid, pdfs)
    mean = lazy.metrics.grid_point_estimate(grid, pdfs, "mean")
    out: dict[str, dict[str, float]] = {}
    for patch in sorted({str(p) for p in patches_te}):
        mask = patches_te == patch
        out[patch] = {
            "n_test": int(mask.sum()),
            "crps": float(np.mean(crps[mask])),
            "nll": float(np.mean(nll[mask])),
            "rmse": float(np.sqrt(np.mean((mean[mask] - y_te[mask]) ** 2))),
        }
    return out


def _empirical_crps(
    y_tr: np.ndarray[Any, Any], y_te: np.ndarray[Any, Any]
) -> np.ndarray[Any, Any]:
    """Computes exact CRPS of the empirical training target distribution."""
    s = np.sort(np.asarray(y_tr, dtype=np.float64))
    m = s.size
    cs = np.concatenate(([0.0], np.cumsum(s)))
    idx = np.arange(m, dtype=np.float64)
    half_spread = float(np.dot(2.0 * idx - float(m - 1), s)) / float(m * m)
    y = np.asarray(y_te, dtype=np.float64)
    k = np.searchsorted(s, y, side="right")
    return ((2.0 * k - float(m)) * y + cs[m] - 2.0 * cs[k]) / float(
        m
    ) - half_spread


def _score_empirical_floor(
    y_tr: np.ndarray[Any, Any],
    y_te: np.ndarray[Any, Any],
    patches_te: np.ndarray[Any, Any],
) -> dict[str, dict[str, float]]:
    """Scores the empirical training target distribution per sky patch."""
    crps = _empirical_crps(y_tr, y_te)
    mean_tr = float(np.mean(np.asarray(y_tr, dtype=np.float64)))
    y_arr = np.asarray(y_te, dtype=np.float64)
    out: dict[str, dict[str, float]] = {}
    for patch in sorted({str(p) for p in patches_te}):
        mask = patches_te == patch
        out[patch] = {
            "n_test": int(mask.sum()),
            "crps": float(np.mean(crps[mask])),
            "nll": float("nan"),
            "rmse": float(np.sqrt(np.mean((mean_tr - y_arr[mask]) ** 2))),
        }
    return out


def _sync_cuda() -> None:
    """Synchronizes CUDA when torch is loaded and a GPU is available."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()


def _measure_encode_seconds(
    arm: str,
    spectra: pd.Series,
    *,
    dry_run: bool = False,
) -> float:
    """Times one uncached pretrained encoder pass across ``spectra``."""
    spec = _PRETRAINED_ENCODER_SPEC.get(arm)
    if spec is None:
        return 0.0
    kind, model_name, pooling = spec
    if dry_run:
        enc: Any = _DryRunSpectrumEncoder(width=128, seed=0, cache=False)
    elif kind == "spectrum":
        enc = lazy_spectrum.Pretrained(
            model=model_name, pooling=pooling, cache=False
        )
    else:
        enc = lazy_time.Pretrained(
            model=model_name, pooling=pooling, cache=False
        )
    if dry_run:
        t0 = time.perf_counter()
        enc.fit_transform(spectra)
        elapsed = time.perf_counter() - t0
        del enc
        return float(elapsed)
    _sync_cuda()
    t0 = time.perf_counter()
    enc.fit_transform(spectra)
    _sync_cuda()
    elapsed = time.perf_counter() - t0
    del enc
    gc.collect()
    return float(elapsed)


def _run_fold_arm(
    arm: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray[Any, Any],
    X_te: pd.DataFrame,
    y_te: np.ndarray[Any, Any],
    patches_te: np.ndarray[Any, Any],
    *,
    n_columns: int,
    model_spec: str,
    params: Mapping[str, Mapping[str, Any]],
    seed: int,
    encode_seconds: float = 0.0,
    dry_run: bool = False,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Fits one arm on one fold and returns per-patch metrics and cost stats."""
    if arm == "none" and X_tr.shape[1] == 0:
        with _common.peak_memory() as floor_mem:
            t0 = time.perf_counter()
            per_patch = _score_empirical_floor(y_tr, y_te, patches_te)
            score_s = time.perf_counter() - t0
        return per_patch, {
            "fit_seconds": 0.0,
            "score_seconds": score_s,
            "encode_seconds": 0.0,
            "n_features": 0,
            "peak_rss_mib": floor_mem["peak_rss_mib"],
            "peak_gpu_mib": floor_mem["peak_gpu_mib"],
            "peak_gpu_reserved_mib": floor_mem["peak_gpu_reserved_mib"],
            "status": "ok",
            "error": "",
        }
    pipe = _build_pipeline(
        arm,
        n_columns=n_columns,
        model_spec=model_spec,
        params=params,
        seed=seed,
        dry_run=dry_run,
    )
    if dry_run:
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        per_patch = _score_by_patch(pipe, X_te, y_te, patches_te)
        score_s = time.perf_counter() - t1
        mem: dict[str, float] = {
            "peak_rss_mib": float("nan"),
            "peak_gpu_mib": float("nan"),
            "peak_gpu_reserved_mib": float("nan"),
        }
    else:
        with _common.peak_memory() as mem:
            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            per_patch = _score_by_patch(pipe, X_te, y_te, patches_te)
            score_s = time.perf_counter() - t1
    if arm == "none":
        n_feat = int(X_tr.shape[1])
    else:
        n_feat = int(pipe.steps[0][1].transform(X_tr.iloc[:1]).shape[1])
    meta = {
        "fit_seconds": fit_s,
        "score_seconds": score_s,
        "encode_seconds": float(encode_seconds),
        "n_features": n_feat,
        "peak_rss_mib": mem["peak_rss_mib"],
        "peak_gpu_mib": mem["peak_gpu_mib"],
        "peak_gpu_reserved_mib": mem["peak_gpu_reserved_mib"],
        "status": "ok",
        "error": "",
    }
    del pipe
    return per_patch, meta


def _make_dry_run_sdss(seed: int = 0) -> dict[str, Any]:
    """Builds a tiny synthetic SDSS dataset exercising all edge cases."""
    rng = np.random.default_rng(seed)
    n_patches, per_patch = 5, 6
    spectra: list[np.ndarray[Any, Any]] = []
    grid_items: list[np.ndarray[Any, Any]] = []
    scales: list[float] = []
    patches: list[str] = []
    z_vals: list[float] = []
    v_vals: list[float] = []
    ve_vals: list[float] = []
    for pi in range(n_patches):
        for ri in range(per_patch):
            length = 48 + (ri % 3) * 4
            wave = 10.0 ** (3.58 + SDSS_LOG_STEP * np.arange(length))
            flux = np.abs(rng.normal(2.0, 0.5, size=length)) + 0.1
            ivar = np.ones(length, dtype=np.float64)
            mask = np.zeros(length, dtype=bool)
            if ri == 0:
                ivar[3] = 0.0
                mask[5] = True
            if pi == 0 and ri == 1:
                flux = -np.abs(rng.normal(1.0, 0.2, size=length))
            wave_pad = np.concatenate([wave, [-1.0, -1.0]])
            flux_pad = np.concatenate([flux, [0.0, 0.0]])
            ivar_pad = np.concatenate([ivar, [0.0, 0.0]])
            mask_pad = np.concatenate([mask, [True, True]])
            f_pos, w_pos = _extract_sdss_item(
                flux_pad, wave_pad, ivar_pad, mask_pad, mask_mode="stored"
            )
            spectra.append(f_pos)
            grid_items.append(np.column_stack((f_pos, w_pos)))
            scales.append(_spectrum_scale(f_pos))
            patches.append(f"{pi:02d}")
            z_vals.append(0.05 + 0.02 * pi + 0.005 * ri)
            v_vals.append(150.0 + 15.0 * pi)
            ve_vals.append(10.0)
    patch_arr = np.asarray(patches, dtype=object)
    fold_ids = np.array([int(p) for p in patches], dtype=np.int64)
    return {
        "survey": "sdss",
        "X": pd.DataFrame(
            {
                "spectrum": pd.Series(spectra, dtype=object),
                "spectrum_grid": pd.Series(grid_items, dtype=object),
                "flux_scale": np.asarray(scales, dtype=np.float64),
            }
        ),
        "patches": patch_arr,
        "fold_ids": fold_ids,
        "expected_patches": sorted({str(p) for p in patch_arr}),
        "photometry_cols": (),
        "targets": {
            "z": (np.asarray(z_vals), np.ones(len(patch_arr), dtype=bool)),
            "veldisp": (
                np.asarray(v_vals),
                np.ones(len(patch_arr), dtype=bool),
            ),
        },
    }


def _make_dry_run_desi(seed: int = 1) -> dict[str, Any]:
    """Builds a synthetic DESI dataset with photometry and masked pixels."""
    rng = np.random.default_rng(seed)
    n_patches, per_patch, length = 5, 6, 64
    n_rows = n_patches * per_patch
    spectra: list[np.ndarray[Any, Any]] = []
    scales: list[float] = []
    for ri in range(n_rows):
        arr = np.abs(rng.normal(1.5, 0.4, size=length)) + 0.1
        if ri % 3 == 0:
            arr[4] = np.nan
        spectra.append(arr)
        scales.append(_spectrum_scale(arr))
    patches = np.asarray(
        [f"hp6_{i // per_patch}" for i in range(n_rows)], dtype=object
    )
    fold_ids = np.array([i // per_patch for i in range(n_rows)], dtype=np.int64)
    data: dict[str, Any] = {
        "spectrum": pd.Series(spectra, dtype=object),
        "spectrum_grid": pd.Series(spectra, dtype=object),
        "flux_scale": np.asarray(scales, dtype=np.float64),
    }
    for col in DESI_PHOTOMETRY:
        data[col] = rng.normal(size=n_rows)
    return {
        "survey": "desi",
        "X": pd.DataFrame(data),
        "patches": patches,
        "fold_ids": fold_ids,
        "expected_patches": sorted({str(p) for p in patches}),
        "photometry_cols": DESI_PHOTOMETRY,
        "targets": {
            "z": (
                rng.uniform(0.05, 0.4, size=n_rows),
                np.ones(n_rows, dtype=bool),
            ),
            "log_mstar": (
                rng.uniform(9.0, 11.5, size=n_rows),
                np.ones(n_rows, dtype=bool),
            ),
            "log_sfr": (
                rng.uniform(-1.5, 1.5, size=n_rows),
                np.ones(n_rows, dtype=bool),
            ),
        },
    }


def _dry_run(args: argparse.Namespace) -> int:
    """Runs one offline stand-in fit per arm across requested surveys/stages."""
    surveys = ["sdss", "desi"] if args.surveys == "all" else [args.surveys]
    n_ok = 0
    n_fail = 0
    cases: list[tuple[dict[str, Any], str, str, Sequence[str]]] = []
    if "sdss" in surveys:
        sdss = _make_dry_run_sdss()
        if args.stage in (1, "all"):
            cases.append(
                (sdss, "spectrum_only", "stored", args.arms or STAGE1_ARMS)
            )
        if args.stage in (2, "all"):
            cases.append((sdss, "spectrum_only", "masked", STAGE2_ARMS))
    if "desi" in surveys:
        desi = _make_dry_run_desi()
        arms = args.arms or STAGE1_ARMS
        fset = args.feature_set
        cases.append((desi, fset, "stored", arms))
        if fset == "spectrum_only" and args.stage == "all":
            cases.append(
                (desi, "spectrum_phot", "stored", ("flux_pca", "none"))
            )
    for bundle, fset, mask_mode, arms in cases:
        tname = next(iter(bundle["targets"]))
        y_all, keep = bundle["targets"][tname]
        tr = np.flatnonzero(keep & (bundle["fold_ids"] != 0))
        te = np.flatnonzero(keep & (bundle["fold_ids"] == 0))
        encode_times: dict[tuple[str, str, tuple[str, str, str]], float] = {}
        for arm in arms:
            try:
                enc_spec = _PRETRAINED_ENCODER_SPEC.get(arm)
                if enc_spec is None:
                    enc_s = 0.0
                else:
                    ek = (bundle["survey"], mask_mode, enc_spec)
                    if ek not in encode_times:
                        encode_times[ek] = _measure_encode_seconds(
                            arm, bundle["X"]["spectrum"], dry_run=True
                        )
                    enc_s = encode_times[ek]
                X_full = _prepare_arm_frame(
                    bundle["X"],
                    arm,
                    feature_set=fset,
                    photometry_cols=bundle["photometry_cols"],
                )
                _, meta = _run_fold_arm(
                    arm,
                    X_full.iloc[tr],
                    y_all[tr],
                    X_full.iloc[te],
                    y_all[te],
                    bundle["patches"][te],
                    n_columns=min(args.n_columns, 12),
                    model_spec="dry_run",
                    params={},
                    seed=0,
                    encode_seconds=enc_s,
                    dry_run=True,
                )
                print(
                    f"  [ok] {bundle['survey']}:{tname} {fset}/{mask_mode}"
                    f" {arm:14s} n_features={meta['n_features']}"
                )
                n_ok += 1
            except Exception as err:  # noqa: BLE001 - report all dry-run errors.
                print(
                    f"  [FAIL] {bundle['survey']}:{tname} {fset}/{mask_mode}"
                    f" {arm:14s}: {err}"
                )
                n_fail += 1
    print(f"spectra_study dry-run: {n_ok} ok, {n_fail} failed")
    return 0 if n_fail == 0 else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the issue #582 galaxy-spectrum encoder benchmark."
    )
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--sdss-dir", type=pathlib.Path, default=None)
    parser.add_argument("--desi-dir", type=pathlib.Path, default=None)
    parser.add_argument(
        "--surveys", choices=("sdss", "desi", "all"), default="all"
    )
    parser.add_argument("--targets", nargs="+", default=None)
    parser.add_argument("--arms", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=["tabpfn:v3.5"])
    parser.add_argument("--params", nargs="*", default=[])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--n-columns", type=int, default=120)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--desi-healpix-order", type=int, default=6)
    parser.add_argument("--vdisp-min", type=float, default=VDISP_MIN)
    parser.add_argument("--vdisp-max", type=float, default=VDISP_MAX)
    parser.add_argument(
        "--vdisp-max-rel-err", type=float, default=VDISP_MAX_REL_ERR
    )
    parser.add_argument(
        "--feature-set",
        choices=("spectrum_only", "spectrum_phot"),
        default="spectrum_only",
    )
    parser.add_argument("--stage", default="1", choices=("1", "2", "all"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--summarize", nargs="+", type=pathlib.Path, default=None
    )
    parser.add_argument("--n-boot", type=int, default=10_000)
    return parser


def _manifest_entry(
    args: argparse.Namespace,
    run_id: str,
    setup: Mapping[str, str],
    expected_patches: Mapping[str, list[str]],
) -> dict[str, Any]:
    commit_raw = str(setup.get("commit", ""))
    dirty = commit_raw.endswith("-dirty")
    commit = commit_raw.removesuffix("-dirty")
    return {
        "run": run_id,
        "created": _common.now(),
        "commit": commit,
        "dirty": dirty,
        "sdss_dir_name": args.sdss_dir.name if args.sdss_dir else None,
        "desi_dir_name": args.desi_dir.name if args.desi_dir else None,
        "expected_patches": dict(expected_patches),
        "comparison_settings": {
            "n_columns": args.n_columns,
            "n_folds": args.n_folds,
            "desi_healpix_order": args.desi_healpix_order,
            "vdisp_min": args.vdisp_min,
            "vdisp_max": args.vdisp_max,
            "vdisp_max_rel_err": args.vdisp_max_rel_err,
            "split_seed": SPLIT_SEED,
        },
        "setup": dict(setup),
    }


def _run_benchmark(args: argparse.Namespace) -> int:
    if args.out is None:
        raise ValueError(
            "--out is required unless --dry-run or --summarize is set"
        )
    out = args.out
    if out.exists() and not args.resume:
        raise ValueError(
            f"{out} already exists; pass --resume to continue "
            "or pick a new --out"
        )
    backends = [m.partition(":")[0] for m in args.models]
    parsed_params = [_common.parse_param(p) for p in args.params]
    params = _common.collect_params(parsed_params, backends)
    setup = _common.setup(*backends, root=ROOT)
    commit_raw = str(setup.get("commit", ""))
    dirty = commit_raw.endswith("-dirty")
    commit = commit_raw.removesuffix("-dirty")
    settings = {
        "n_columns": args.n_columns,
        "n_folds": args.n_folds,
        "desi_healpix_order": args.desi_healpix_order,
        "vdisp_min": args.vdisp_min,
        "vdisp_max": args.vdisp_max,
        "vdisp_max_rel_err": args.vdisp_max_rel_err,
        "split_seed": SPLIT_SEED,
    }
    if out.exists():
        _common.check_header(out, COLUMNS)
        _common.check_manifest_compatible(
            out, commit=commit, dirty=dirty, settings=settings
        )
    done = _load_done_keys(out) if args.resume else set()
    run_id = uuid.uuid4().hex[:12]
    surveys = ["sdss", "desi"] if args.surveys == "all" else [args.surveys]
    bundles: list[tuple[dict[str, Any], str, str, Sequence[str]]] = []
    expected_patches: dict[str, list[str]] = {}
    if "sdss" in surveys:
        if args.sdss_dir is None:
            raise ValueError("--sdss-dir is required for --surveys sdss/all")
        if args.stage in (1, "all"):
            sdss = _load_sdss(
                args.sdss_dir,
                mask_mode="stored",
                n_folds=args.n_folds,
                vdisp_min=args.vdisp_min,
                vdisp_max=args.vdisp_max,
                vdisp_max_rel_err=args.vdisp_max_rel_err,
            )
            expected_patches["sdss"] = sdss["expected_patches"]
            bundles.append(
                (sdss, "spectrum_only", "stored", args.arms or STAGE1_ARMS)
            )
        if args.stage in (2, "all"):
            sdss_m = _load_sdss(
                args.sdss_dir,
                mask_mode="masked",
                n_folds=args.n_folds,
                vdisp_min=args.vdisp_min,
                vdisp_max=args.vdisp_max,
                vdisp_max_rel_err=args.vdisp_max_rel_err,
            )
            expected_patches["sdss"] = sdss_m["expected_patches"]
            bundles.append(
                (sdss_m, "spectrum_only", "masked", args.arms or STAGE2_ARMS)
            )
    if "desi" in surveys:
        if args.desi_dir is None:
            raise ValueError("--desi-dir is required for --surveys desi/all")
        desi = _load_desi(
            args.desi_dir,
            n_folds=args.n_folds,
            healpix_order=args.desi_healpix_order,
        )
        expected_patches["desi"] = desi["expected_patches"]
        bundles.append(
            (desi, args.feature_set, "stored", args.arms or STAGE1_ARMS)
        )
    _common.save_manifest(
        _manifest_entry(args, run_id, setup, expected_patches),
        _common.manifest_path(out),
    )
    encode_times: dict[tuple[str, str, tuple[str, str, str]], float] = {}
    for bundle, fset, mask_mode, arms in bundles:
        survey = bundle["survey"]
        target_names = [
            t
            for t in bundle["targets"]
            if args.targets is None or t in args.targets
        ]
        for tname in target_names:
            y_all, keep = bundle["targets"][tname]
            for spec in args.models:
                bk, ver, pj = _common.model_identity(spec, params)
                for arm in arms:
                    X_full = _prepare_arm_frame(
                        bundle["X"],
                        arm,
                        feature_set=fset,
                        photometry_cols=bundle["photometry_cols"],
                    )
                    for sd in args.seeds:
                        for fold in range(args.n_folds):
                            tr = np.flatnonzero(
                                keep & (bundle["fold_ids"] != fold)
                            )
                            te = np.flatnonzero(
                                keep & (bundle["fold_ids"] == fold)
                            )
                            test_patches = sorted(
                                {str(p) for p in bundle["patches"][te]}
                            )
                            if all(
                                (
                                    survey,
                                    tname,
                                    fset,
                                    mask_mode,
                                    arm,
                                    bk,
                                    ver,
                                    pj,
                                    sd,
                                    fold,
                                    p,
                                )
                                in done
                                for p in test_patches
                            ):
                                continue
                            base_row = {
                                "survey": survey,
                                "target": tname,
                                "feature_set": fset,
                                "mask_mode": mask_mode,
                                "arm": arm,
                                "backend": bk,
                                "version": ver,
                                "params": pj,
                                "n_columns": args.n_columns,
                                "seed": sd,
                                "fold": fold,
                                "n_train": int(tr.size),
                                "run": run_id,
                            }
                            try:
                                enc_spec = _PRETRAINED_ENCODER_SPEC.get(arm)
                                if enc_spec is None:
                                    enc_s = 0.0
                                else:
                                    ek = (survey, mask_mode, enc_spec)
                                    if ek not in encode_times:
                                        encode_times[ek] = (
                                            _measure_encode_seconds(
                                                arm, bundle["X"]["spectrum"]
                                            )
                                        )
                                    enc_s = encode_times[ek]
                                per_patch, meta = _run_fold_arm(
                                    arm,
                                    X_full.iloc[tr],
                                    y_all[tr],
                                    X_full.iloc[te],
                                    y_all[te],
                                    bundle["patches"][te],
                                    n_columns=args.n_columns,
                                    model_spec=spec,
                                    params=params,
                                    seed=sd,
                                    encode_seconds=enc_s,
                                )
                                for patch, scores in per_patch.items():
                                    key = (
                                        survey,
                                        tname,
                                        fset,
                                        mask_mode,
                                        arm,
                                        bk,
                                        ver,
                                        pj,
                                        sd,
                                        fold,
                                        patch,
                                    )
                                    _emit(
                                        out,
                                        done,
                                        key,
                                        base_row,
                                        patch=patch,
                                        **scores,
                                        **meta,
                                    )
                            except Exception as err:  # noqa: BLE001 - record failed fold.
                                traceback.print_exc()
                                msg = _common.message(err)
                                for patch in test_patches:
                                    _emit(
                                        out,
                                        done,
                                        None,
                                        base_row,
                                        patch=patch,
                                        n_test=int(
                                            (
                                                bundle["patches"][te] == patch
                                            ).sum()
                                        ),
                                        status="error",
                                        error=msg,
                                    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the issue #582 spectrum benchmark."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    args.stage = "all" if args.stage == "all" else int(args.stage)
    if args.summarize is not None:
        result = summarize(args.summarize, n_boot=args.n_boot)
        _spectra_study_summary.print_summary(result)
        return 0
    if args.dry_run:
        return _dry_run(args)
    return _run_benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
