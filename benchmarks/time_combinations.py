# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
r"""Step 1 combination benchmark for issue #953 (``triage/953-protocol.md``).

Tests whether any candidate encoder placed beside unreduced
:class:`lazy.time.Statistics` improves over :class:`lazy.time.Statistics`
alone on the 31 PYRREGULAR classification datasets from #516, with a
regression check on ``plasticc_ddf`` (redshift) and the 35 ``fev-bench``
tasks (first target each).

Run on GPU (after installing optional extras and prefetching checkpoints)::

    python benchmarks/time_combinations.py --dry-run --suite pyrregular
    python benchmarks/time_combinations.py --out tc_tabpfn.csv \
        --suite pyrregular
    python benchmarks/time_combinations.py --out tc_tabicl.csv \
        --suite pyrregular --models tabicl:v2
    python benchmarks/time_combinations.py --out tc_reg.csv --suite regression
    python benchmarks/time_combinations.py --summarize tc_tabpfn.csv \
        tc_tabicl.csv tc_reg.csv
"""

from __future__ import annotations

import argparse
from collections.abc import Hashable, Mapping, Sequence
import gc
import itertools
import math
import os
import pathlib
import sys
import time
import traceback
from typing import Any
import uuid

import _common
import _time_combinations_summary
import numpy as np
import pandas as pd
from sklearn import base as sklearn_base
from sklearn import model_selection

import lazy
from lazy import _fev_bench
from lazy import _pyrregular
from lazy import datasets
from lazy import spectrum as lazy_spectrum
from lazy import time as lazy_time
from lazy.encoders import _base

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPLIT_SEED = 42
MIN_SCALE_REL_STD = 1e-6
GOLDEN_RATIO_CONJ = (math.sqrt(5.0) - 1.0) / 2.0
PYRREGULAR_EXCLUDED = frozenset(
    {"geolife_supervised", "insect_wingbeat", "pamap2"}
)
PYRREGULAR_DATASETS: tuple[str, ...] = tuple(
    sorted(set(_pyrregular.DATASETS) - PYRREGULAR_EXCLUDED)
)
FEV_DATASETS: tuple[str, ...] = tuple(sorted(_fev_bench.DATASETS))
REGRESSION_DATASETS: tuple[str, ...] = (
    "plasticc_ddf",
    *(f"fev_bench/{slug}" for slug in FEV_DATASETS),
)
TIME_NET_BY_ARM: dict[str, str] = {
    "+t5-tiny": "chronos-t5-tiny",
    "+bolt-small": "chronos-bolt-small",
    "+chronos-2": "chronos-2",
    "+bolt-small-after-resample": "chronos-bolt-small",
}
MANTIS_ARMS = frozenset({"+mantis", "mantis_only"})
ALL_ARMS: tuple[str, ...] = (
    "no_series",
    "stats",
    "stats_120",
    "+noise",
    "+classical",
    "+minirocket",
    "+t5-tiny",
    "+bolt-small",
    "+chronos-2",
    "+mantis",
    "mantis_only",
    "minirocket_only",
    "+bolt-small-after-resample",
)
_CLASS_SCORES = (
    "brier",
    "log_loss",
    "accuracy",
    "balanced_accuracy",
    "ece",
    "n_classes",
)
_REG_SCORES = ("crps", "cde_loss", "nll", "rmse")
COLUMNS = (
    "suite",
    "dataset",
    "source",
    "target",
    "arm",
    "arm_group",
    "backend",
    "version",
    "params",
    "reducer",
    "candidate_columns",
    "max_stats_columns",
    "seed",
    "n_train",
    "n_test",
    "n_channels",
    "is_irregular",
    "median_length",
    "status",
    "brier",
    "log_loss",
    "accuracy",
    "balanced_accuracy",
    "ece",
    "n_classes",
    "crps",
    "cde_loss",
    "nll",
    "rmse",
    "scale",
    "scale_method",
    "fit_seconds",
    "score_seconds",
    "n_features",
    "peak_rss_mib",
    "peak_gpu_mib",
    "peak_gpu_reserved_mib",
    "run",
    "error",
)


def summarize(
    csv_paths: pathlib.Path | Sequence[pathlib.Path],
    *,
    n_boot: int = _time_combinations_summary.BOOTSTRAP_RESAMPLES,
    seed: int = _time_combinations_summary.BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Delegates to :func:`_time_combinations_summary.summarize`."""
    return _time_combinations_summary.summarize(
        csv_paths, n_boot=n_boot, seed=seed
    )


def _canonical_minirocket_kernels() -> np.ndarray[Any, Any]:
    """Returns the 84 canonical length-9 MiniRocket kernels ``(84, 9)``."""
    kernels = np.full((84, 9), -1.0, dtype=np.float32)
    for row_idx, positions in enumerate(itertools.combinations(range(9), 3)):
        kernels[row_idx, list(positions)] = 2.0
    return kernels


def _fill_series_2d(
    item: Any,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Converts a 1-D/2-D series into float64 ``(filled, mask)``, ``(L, C)``."""
    arr = np.asarray(item, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(
            f"expected non-empty 1-D or 2-D series, got shape {arr.shape}"
        )
    mask = np.isfinite(arr)
    filled = np.zeros_like(arr, dtype=np.float64)
    positions = np.arange(arr.shape[0], dtype=np.float64)
    for ch in range(arr.shape[1]):
        col_mask = mask[:, ch]
        if col_mask.all():
            filled[:, ch] = arr[:, ch]
        elif col_mask.any():
            good = np.flatnonzero(col_mask)
            filled[:, ch] = np.interp(
                positions, good.astype(np.float64), arr[good, ch]
            )
    return filled, mask.astype(np.float64)


class _NoiseEncoder(_base.BaseEncoder):
    """Independent standard-normal control encoder with deterministic draws."""

    modality = "time"
    gradient_kind = "barrier"

    def __init__(
        self,
        *,
        n_features: int = 32,
        seed: int = 0,
        batch_size: int = 64,
        cache: bool | str | os.PathLike[str] = False,
    ) -> None:
        self.n_features = n_features
        self.seed = seed
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        return _base.positive_integer("n_features", self.n_features)

    def _names(self) -> list[str]:
        return [f"noise_{i}" for i in range(self.n_features)]

    def fit(  # noqa: GS030 - scikit-learn's X, y.
        self, X: Any, y: Any = None
    ) -> _NoiseEncoder:
        super().fit(X, y)
        self._draw_index_ = 0
        return self

    def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
        draw_idx = getattr(self, "_draw_index_", 0)
        self._draw_index_ = draw_idx + 1
        rng = np.random.default_rng([int(self.seed), int(draw_idx)])
        return rng.standard_normal((len(items), self.n_features)).astype(
            np.float64
        )


class _MultiChannelMantis(_base.BaseEncoder):
    """Applies pinned ``lazy.spectrum.Pretrained('mantis-v2')`` per channel."""

    modality = "time"
    gradient_kind = "barrier"

    def __init__(
        self,
        *,
        pooling: str = "mean",
        n_bins: int = 16,
        n_groups: int = 64,
        device: str = "auto",
        batch_size: int = 64,
        cache: bool | str | os.PathLike[str] = False,
    ) -> None:
        self.pooling = pooling
        self.n_bins = n_bins
        self.n_groups = n_groups
        self.device = device
        self.batch_size = batch_size
        self.cache = cache

    def _channel_width(self) -> int:
        if self.pooling == "mean":
            return 256 + 2
        if self.pooling == "spatial":
            return self.n_bins * self.n_groups + 2
        raise ValueError(
            f"pooling must be 'mean' or 'spatial'; got {self.pooling!r}"
        )

    def _width(self) -> int:
        return int(getattr(self, "n_channels_", 1)) * self._channel_width()

    def _build_backbone(self) -> lazy_spectrum.Pretrained:
        return lazy_spectrum.Pretrained(
            model="mantis-v2",
            pooling=self.pooling,
            n_bins=self.n_bins,
            n_groups=self.n_groups,
            device=self.device,
            batch_size=self.batch_size,
            cache=False,
        )

    def fit(  # noqa: GS030 - scikit-learn's X, y.
        self, X: Any, y: Any = None
    ) -> _MultiChannelMantis:
        del y
        items = _base._as_items(X)  # noqa: SLF001 - shared parser.
        n_channels: int | None = None
        for item in items:
            if _base._is_missing(item):  # noqa: SLF001 - shared check.
                continue
            arr = np.asarray(item, dtype=np.float64)
            cur = 1 if arr.ndim == 1 else int(arr.shape[1])
            if n_channels is None:
                n_channels = cur
            elif cur != n_channels:
                raise ValueError(
                    f"inconsistent channel count: expected {n_channels},"
                    f" got {cur}"
                )
        self.n_channels_ = 1 if n_channels is None else n_channels
        self._channel_width_ = self._channel_width()
        self._n_features_out = self._width()
        self._backbone_: lazy_spectrum.Pretrained | None = None
        return self

    def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
        backbone = getattr(self, "_backbone_", None)
        if backbone is None:
            backbone = self._build_backbone()
            self._backbone_ = backbone
        n_ch = int(self.n_channels_)
        ch_w = int(self._channel_width_)
        out = np.zeros((len(items), n_ch * ch_w), dtype=np.float64)
        series_2d: list[np.ndarray[Any, Any]] = []
        for item in items:
            arr = np.asarray(item, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, np.newaxis]
            if arr.shape[1] != n_ch:
                raise ValueError(
                    f"expected {n_ch} channel(s), got shape {arr.shape}"
                )
            series_2d.append(arr)
        for ch in range(n_ch):
            valid_idx: list[int] = []
            valid_items: list[np.ndarray[Any, Any]] = []
            for row_i, arr in enumerate(series_2d):
                col = arr[:, ch]
                if np.isfinite(col).any():
                    valid_idx.append(row_i)
                    valid_items.append(col)
            if not valid_items:
                continue
            emb = backbone.fit_transform(valid_items)
            emb = np.where(np.isfinite(emb), emb, 0.0)
            col_start = ch * ch_w
            out[valid_idx, col_start : col_start + ch_w] = emb
        return out


class _MiniRocketEncoder(_base.BaseEncoder):
    """Pure-NumPy/PyTorch multivariate MiniRocket (Dempster et al. 2021)."""

    modality = "time"
    gradient_kind = "barrier"

    def __init__(
        self,
        *,
        num_kernels: int = 10_000,
        max_dilations_per_kernel: int = 32,
        include_mask: bool = True,
        random_state: int = 0,
        batch_size: int = 64,
        cache: bool | str | os.PathLike[str] = False,
    ) -> None:
        self.num_kernels = num_kernels
        self.max_dilations_per_kernel = max_dilations_per_kernel
        self.include_mask = include_mask
        self.random_state = random_state
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        _base.positive_integer("num_kernels", self.num_kernels)
        _base.positive_integer(
            "max_dilations_per_kernel", self.max_dilations_per_kernel
        )
        return int(getattr(self, "_width_", 84))

    def _prepare_batch_inputs(
        self, items: Sequence[Any]
    ) -> tuple[list[np.ndarray[Any, Any]], int]:
        """Fills NaNs per channel and appends missingness mask when enabled."""
        arrays: list[np.ndarray[Any, Any]] = []
        n_ch = int(self.n_channels_)
        use_mask = bool(self.include_mask and self.has_missing_)
        for item in items:
            filled, mask = _fill_series_2d(item)
            if filled.shape[1] != n_ch:
                raise ValueError(
                    f"expected {n_ch} channel(s), got shape {filled.shape}"
                )
            joined = (
                np.concatenate([filled, mask], axis=1) if use_mask else filled
            )
            arrays.append(joined)
        return arrays, n_ch * (2 if use_mask else 1)

    def _convolve_group(
        self,
        batch_arrs: Sequence[np.ndarray[Any, Any]],
        dilation: int,
        ch_lists: Sequence[np.ndarray[Any, Any]],
        paddings: Sequence[bool],
    ) -> list[np.ndarray[Any, Any]]:
        """Computes dilated length-9 convolutions via channel linearity."""
        import torch  # noqa: PLC0415 - optional heavy import.

        min_len = 1 + 8 * dilation
        lengths = [arr.shape[0] for arr in batch_arrs]
        max_len = max(*lengths, min_len)
        c_eff = batch_arrs[0].shape[1]
        bsz = len(batch_arrs)
        padded = np.zeros((bsz, c_eff, max_len), dtype=np.float32)
        for bi, arr in enumerate(batch_arrs):
            padded[bi, :, : arr.shape[0]] = arr.T.astype(np.float32)
        tensor = torch.from_numpy(padded)
        kernels = torch.from_numpy(self.kernels_).unsqueeze(1)
        out = torch.zeros((bsz, 84, max_len), dtype=torch.float32)
        kernel_has_ch: list[list[int]] = []
        for ch in range(c_eff):
            members = [k_idx for k_idx in range(84) if ch in ch_lists[k_idx]]
            kernel_has_ch.append(members)
        with torch.no_grad():
            for ch in range(c_eff):
                members = kernel_has_ch[ch]
                if not members:
                    continue
                conv = torch.nn.functional.conv1d(
                    tensor[:, ch : ch + 1, :],
                    kernels[members],
                    dilation=dilation,
                    padding=4 * dilation,
                )
                out[:, members, :] += conv
        out_np = out.numpy()
        per_kernel: list[np.ndarray[Any, Any]] = []
        trim = 4 * dilation
        for k_idx in range(84):
            pieces: list[np.ndarray[Any, Any]] = []
            use_pad = paddings[k_idx]
            for bi, length in enumerate(lengths):
                eff_len = max(length, min_len)
                if use_pad:
                    pieces.append(out_np[bi, k_idx, :eff_len])
                else:
                    pieces.append(out_np[bi, k_idx, trim : eff_len - trim])
            per_kernel.append(np.concatenate(pieces))
        return per_kernel

    def _convolve_per_item(
        self,
        arrays: Sequence[np.ndarray[Any, Any]],
        dilation: int,
        ch_lists: Sequence[np.ndarray[Any, Any]],
        paddings: Sequence[bool],
        biases: Sequence[np.ndarray[Any, Any]],
    ) -> np.ndarray[Any, Any]:
        """Computes PPV features for all items at one dilation."""
        import torch  # noqa: PLC0415 - optional heavy import.

        n_items = len(arrays)
        c_eff = arrays[0].shape[1]
        min_len = 1 + 8 * dilation
        trim = 4 * dilation
        f_d = int(biases[0].size)
        out = np.zeros((n_items, 84 * f_d), dtype=np.float64)
        kernels = torch.from_numpy(self.kernels_).unsqueeze(1)
        kernel_has_ch: list[list[int]] = []
        for ch in range(c_eff):
            members = [k_idx for k_idx in range(84) if ch in ch_lists[k_idx]]
            kernel_has_ch.append(members)
        by_len: dict[int, list[int]] = {}
        for row_i, arr in enumerate(arrays):
            by_len.setdefault(arr.shape[0], []).append(row_i)
        with torch.no_grad():
            for length, row_idxs in by_len.items():
                eff_len = max(length, min_len)
                for start in range(0, len(row_idxs), max(1, self.batch_size)):
                    chunk_idxs = row_idxs[
                        start : start + max(1, self.batch_size)
                    ]
                    bsz = len(chunk_idxs)
                    buf = np.zeros((bsz, c_eff, eff_len), dtype=np.float32)
                    for bi, ri in enumerate(chunk_idxs):
                        buf[bi, :, :length] = arrays[ri].T.astype(np.float32)
                    tensor = torch.from_numpy(buf)
                    conv_sum = torch.zeros(
                        (bsz, 84, eff_len), dtype=torch.float32
                    )
                    for ch in range(c_eff):
                        members = kernel_has_ch[ch]
                        if not members:
                            continue
                        conv_sum[:, members, :] += torch.nn.functional.conv1d(
                            tensor[:, ch : ch + 1, :],
                            kernels[members],
                            dilation=dilation,
                            padding=trim,
                        )
                    conv_np = conv_sum.numpy()
                    for k_idx in range(84):
                        sl = (
                            conv_np[:, k_idx, :]
                            if paddings[k_idx]
                            else conv_np[:, k_idx, trim : eff_len - trim]
                        )
                        b_vec = biases[k_idx]
                        ppv = (
                            sl[:, :, np.newaxis]
                            > b_vec[np.newaxis, np.newaxis, :]
                        ).mean(axis=1, dtype=np.float64)
                        col0 = k_idx * f_d
                        out[chunk_idxs, col0 : col0 + f_d] = ppv
        return out

    def fit(  # noqa: GS030 - scikit-learn's X, y.
        self, X: Any, y: Any = None
    ) -> _MiniRocketEncoder:
        del y
        _base.positive_integer("num_kernels", self.num_kernels)
        _base.positive_integer(
            "max_dilations_per_kernel", self.max_dilations_per_kernel
        )
        items = _base._as_items(X)  # noqa: SLF001 - shared parser.
        valid = [
            it
            for it in items
            if not _base._is_missing(it)  # noqa: SLF001
        ]
        if not valid:
            raise ValueError("_MiniRocketEncoder requires at least one item")
        n_channels: int | None = None
        has_missing = False
        lengths: list[int] = []
        for it in valid:
            arr = np.asarray(it, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, np.newaxis]
            if n_channels is None:
                n_channels = int(arr.shape[1])
            elif arr.shape[1] != n_channels:
                raise ValueError(
                    f"inconsistent channel count: expected {n_channels},"
                    f" got {arr.shape[1]}"
                )
            lengths.append(int(arr.shape[0]))
            if not np.isfinite(arr).all():
                has_missing = True
        self.n_channels_ = 1 if n_channels is None else n_channels
        self.has_missing_ = has_missing
        self.kernels_ = _canonical_minirocket_kernels()
        train_arrays, c_eff = self._prepare_batch_inputs(valid)
        ref_len = max(9, int(np.median(lengths)))
        max_exp = math.log2(max(1.0, (ref_len - 1) / 8.0))
        n_grid = min(self.max_dilations_per_kernel, max(1, ref_len))
        if max_exp == 0.0:
            dilations = np.array([1], dtype=np.int64)
        else:
            raw = np.power(2.0, np.linspace(0.0, max_exp, n_grid))
            dilations = np.unique(np.maximum(1, np.rint(raw).astype(np.int64)))
        self.dilations_ = dilations
        target_per_kernel = max(1, self.num_kernels // 84)
        n_dil = len(dilations)
        base_f, rem_f = divmod(target_per_kernel, n_dil)
        if base_f == 0:
            dilations = dilations[:rem_f]
            self.dilations_ = dilations
            feat_counts = [1] * len(dilations)
        else:
            feat_counts = [
                base_f + (1 if i < rem_f else 0) for i in range(n_dil)
            ]
        self.features_per_dilation_ = feat_counts
        rng = np.random.default_rng(int(self.random_state))
        sample_n = min(len(train_arrays), 256)
        sample_idx = np.sort(
            rng.choice(len(train_arrays), size=sample_n, replace=False)
        )
        sample_arrs = [train_arrays[i] for i in sample_idx]
        max_ch = min(c_eff, 9)
        self.channel_lists_: list[list[np.ndarray[Any, Any]]] = []
        self.paddings_: list[list[bool]] = []
        self.biases_: list[list[np.ndarray[Any, Any]]] = []
        for d_idx, (dilation, f_d) in enumerate(
            zip(self.dilations_, self.features_per_dilation_, strict=True)
        ):
            ch_lists: list[np.ndarray[Any, Any]] = []
            paddings: list[bool] = []
            for k_idx in range(84):
                exp_v = rng.uniform(0.0, math.log2(max_ch + 1.0))
                n_sel = max(1, min(max_ch, int(2.0**exp_v)))
                chosen = rng.choice(c_eff, size=n_sel, replace=False).astype(
                    np.int64
                )
                ch_lists.append(chosen)
                paddings.append(((d_idx + k_idx) % 2) == 0)
            per_kernel = self._convolve_group(
                sample_arrs, int(dilation), ch_lists, paddings
            )
            quantiles = np.array(
                [((j + 1) * GOLDEN_RATIO_CONJ) % 1.0 for j in range(f_d)],
                dtype=np.float64,
            )
            biases = [
                np.quantile(vals.astype(np.float64), quantiles).astype(
                    np.float32
                )
                for vals in per_kernel
            ]
            self.channel_lists_.append(ch_lists)
            self.paddings_.append(paddings)
            self.biases_.append(biases)
        self._width_ = 84 * sum(self.features_per_dilation_)
        self._n_features_out = self._width_
        return self

    def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
        arrays, _ = self._prepare_batch_inputs(items)
        parts = [
            self._convolve_per_item(
                arrays,
                int(dilation),
                ch_lists,
                paddings,
                biases,
            )
            for dilation, ch_lists, paddings, biases in zip(
                self.dilations_,
                self.channel_lists_,
                self.paddings_,
                self.biases_,
                strict=True,
            )
        ]
        return np.concatenate(parts, axis=1)


def _cap_split(
    X_tr: pd.DataFrame,
    y_tr: Any,
    X_te: pd.DataFrame,
    y_te: Any,
    n_train: int | None,
    n_test: int | None,
) -> tuple[
    pd.DataFrame,
    Any,
    pd.DataFrame,
    Any,
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
]:
    """Applies stratified caps matching ``benchmarks/pyrregular.py``."""
    tr = _common.draw_classes(
        np.arange(len(y_tr)), np.asarray(y_tr), n_train, SPLIT_SEED
    )
    te = _common.draw_classes(
        np.arange(len(y_te)), np.asarray(y_te), n_test, SPLIT_SEED + 1
    )
    return (
        X_tr.iloc[tr].reset_index(drop=True),
        y_tr[tr],
        X_te.iloc[te].reset_index(drop=True),
        y_te[te],
        tr,
        te,
    )


def _arrays_equal(
    left: Sequence[np.ndarray[Any, Any] | None],
    right: Sequence[np.ndarray[Any, Any] | None],
) -> bool:
    """Checks exact equality (including NaNs and None) of resampled lists."""
    return len(left) == len(right) and all(
        (a is b)
        if (a is None or b is None)
        else np.array_equal(a, b, equal_nan=True)
        for a, b in zip(left, right, strict=True)
    )


def _precheck_irregular(
    X_tr: pd.DataFrame, X_te: pd.DataFrame
) -> tuple[bool, str | None]:
    """Returns ``(is_irregular, excl_reason)`` matching ``pyrregular.py``."""
    res: dict[str, tuple[list[Any], list[Any]]] = {}
    errs: dict[str, str] = {}
    for method in ("bin", "linear"):
        try:
            rs = lazy_time.Resample(method=method).fit(X_tr["series"])
            res[method] = (
                rs.transform(X_tr["series"]),
                rs.transform(X_te["series"]),
            )
        except Exception as err:  # noqa: BLE001 - record exclusion reason.
            errs[method] = _common.message(err)
    if len(errs) == 2:
        return False, errs["bin"]
    if errs:
        return True, None
    equal = _arrays_equal(res["bin"][0], res["linear"][0]) and _arrays_equal(
        res["bin"][1], res["linear"][1]
    )
    return (not equal), None


def _median_series_length(series_col: pd.Series[Any]) -> float:
    """Computes median observation count per training series."""
    lengths: list[int] = []
    for item in series_col:
        if item is None or (isinstance(item, float) and math.isnan(item)):
            continue
        if isinstance(item, pd.DataFrame):
            if "time" in item.columns:
                lengths.append(int(item["time"].nunique()))
            else:
                lengths.append(int(len(item)))
        else:
            arr = np.asarray(item)
            lengths.append(int(arr.shape[0]) if arr.ndim >= 1 else 0)
    return float(np.median(lengths)) if lengths else float("nan")


def _analytical_baseline(y_tr: Any, y_te: Any) -> dict[str, Any]:
    """Scores test labels with training class frequencies (no model or GPU)."""
    classes = (
        np.asarray(y_tr.categories)
        if isinstance(y_tr, pd.Categorical)
        else np.unique(np.asarray(y_tr))
    )
    cnt = (
        pd.Series(np.asarray(y_tr))
        .value_counts()
        .reindex(classes, fill_value=0)
        .to_numpy(dtype=np.float64)
    )
    p1 = (
        cnt / cnt.sum()
        if cnt.sum() > 0
        else np.full(len(classes), 1.0 / len(classes))
    )
    probs = np.broadcast_to(p1, (len(y_te), len(classes)))
    ordered = bool(getattr(getattr(y_te, "dtype", None), "ordered", False))
    tbl = lazy.metrics.summarize_classes(
        y_te, probs, classes, ordered=ordered, unseen="floor"
    )
    return {
        "brier": float(tbl["brier"].iloc[0]),
        "log_loss": float(tbl["log_loss"].iloc[0]),
        "accuracy": float(tbl["accuracy"].iloc[0]),
        "balanced_accuracy": float(tbl["balanced_accuracy"].iloc[0]),
        "ece": float(tbl["ece"].iloc[0]),
        "n_classes": int(tbl["n_classes"].iloc[0]),
        "fit_seconds": 0.0,
        "score_seconds": 0.0,
        "n_features": 0,
    }


def _training_scale(
    histories: Sequence[np.ndarray[Any, Any]], seasonality: int
) -> tuple[float, str, float]:
    """Computes training-only ``(scale, method, std_train)`` for fev-bench."""
    diffs: list[np.ndarray[Any, Any]] = []
    vals: list[np.ndarray[Any, Any]] = []
    for raw in histories:
        arr = np.asarray(raw, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size:
            vals.append(finite)
        if arr.size > seasonality:
            cur = arr[seasonality:] - arr[:-seasonality]
            cur = cur[np.isfinite(cur)]
            if cur.size:
                diffs.append(np.abs(cur))
    if not vals:
        return float("nan"), "empty", float("nan")
    joined = np.concatenate(vals)
    std_train = float(np.std(joined))
    if diffs:
        mae = float(np.mean(np.concatenate(diffs)))
        if math.isfinite(mae) and mae > 0.0:
            return mae, "seasonal_naive_mae", std_train
    mad = float(np.median(np.abs(joined - np.median(joined))))
    if math.isfinite(mad) and mad > 0.0:
        return mad, "mad", std_train
    iqr = float(np.percentile(joined, 75.0) - np.percentile(joined, 25.0))
    if math.isfinite(iqr) and iqr > 0.0:
        return iqr, "iqr", std_train
    return 0.0, "constant", std_train


def _prepare_views(
    X: pd.DataFrame,
    time_cols: Sequence[str],
    suffixes: Sequence[str],
) -> pd.DataFrame:
    """Duplicates time columns under ``<col>__<suffix>`` for dual views."""
    base = X.drop(columns=list(time_cols))
    extra: dict[str, Any] = {}
    for col in time_cols:
        series = X[col]
        for suf in suffixes:
            extra[f"{col}__{suf}"] = series
    return pd.concat([base, pd.DataFrame(extra, index=X.index)], axis=1)


def _stats_source(
    max_stats_columns: int | None,
) -> lazy.Source:
    """Builds the raw ``Statistics`` ``Source`` with an optional cap."""
    if max_stats_columns is None:
        return lazy.Source(lazy_time.Statistics(), columns=None)
    return lazy.Source(
        lazy_time.Statistics(), columns=max_stats_columns, method="pca"
    )


def _wrap_resample(encoder: Any, *, needs_resample: bool) -> Any:
    """Prepends ``Resample('bin')`` for irregular long-format series."""
    if needs_resample:
        return [lazy_time.Resample(method="bin"), encoder]
    return encoder


class _DryRunTimeEncoder(_base.BaseEncoder):
    """Deterministic random embeddings for offline ``--dry-run`` fits."""

    modality = "time"
    gradient_kind = "barrier"

    def __init__(
        self,
        *,
        width: int = 40,
        seed: int = 0,
        batch_size: int = 64,
        cache: bool | str | os.PathLike[str] = False,
    ) -> None:
        self.width = width
        self.seed = seed
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        return _base.positive_integer("width", self.width)

    def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
        rng = np.random.default_rng([int(self.seed), len(items)])
        return rng.standard_normal((len(items), self.width)).astype(np.float64)


class _DryRunClassifier(
    sklearn_base.ClassifierMixin, sklearn_base.BaseEstimator
):
    """Empirical class-frequency stand-in classifier for offline dry-runs."""

    def fit(  # noqa: GS030 - scikit-learn's X, y.
        self, X: Any, y: Any
    ) -> _DryRunClassifier:
        self.n_features_in_ = int(np.asarray(X).shape[1])
        self.classes_ = (
            np.asarray(y.categories)
            if isinstance(y, pd.Categorical)
            else np.unique(np.asarray(y))
        )
        counts = (
            pd.Series(np.asarray(y))
            .value_counts()
            .reindex(self.classes_, fill_value=0)
            .to_numpy(dtype=np.float64)
        )
        total = float(counts.sum())
        self.probs_ = (
            counts / total
            if total > 0.0
            else np.full(len(self.classes_), 1.0 / len(self.classes_))
        )
        return self

    def predict_proba(  # noqa: GS030 - scikit-learn's X.
        self, X: Any, y_grid: Any = None
    ) -> np.ndarray[Any, Any]:
        del y_grid
        n_rows = len(X)
        return np.broadcast_to(
            self.probs_[np.newaxis, :], (n_rows, len(self.classes_))
        ).copy()


class _DryRunRegressor(sklearn_base.BaseEstimator):
    """Gaussian stand-in density regressor for offline ``--dry-run`` fits."""

    def fit(  # noqa: GS030 - scikit-learn's X, y.
        self, X: Any, y: Any
    ) -> _DryRunRegressor:
        self.n_features_in_ = int(np.asarray(X).shape[1])
        y_arr = np.asarray(y, dtype=np.float64)
        lo, hi = float(np.min(y_arr)), float(np.max(y_arr))
        pad = max((hi - lo) * 0.5, 1.0)
        self.grid_ = lazy.grid.Grid.linear(
            lo - pad, hi + pad, 32, normalization="histogram"
        )
        mean = float(np.mean(y_arr))
        std = max(float(np.std(y_arr)), 1e-3)
        z = (self.grid_.centers - mean) / std
        pdf = np.exp(-0.5 * z * z)
        self.pdf_ = pdf / float(np.sum(pdf))
        return self

    def predict_proba(  # noqa: GS030 - scikit-learn's X.
        self, X: Any, y_grid: Any = None
    ) -> np.ndarray[Any, Any]:
        del y_grid
        return np.broadcast_to(
            self.pdf_[np.newaxis, :], (len(X), self.pdf_.size)
        ).copy()


def _build_pipeline(
    arm: str,
    time_cols: Sequence[str],
    *,
    needs_resample: bool,
    n_channels: int,
    model_spec: str,
    params: Mapping[str, Mapping[str, Any]],
    task: str,
    seed: int,
    reducer: str,
    candidate_columns: int,
    standalone_columns: int,
    max_stats_columns: int | None,
    mantis_pooling: str,
    minirocket_kernels: int,
    max_cross_channel: int,
    dry_run: bool = False,
) -> tuple[Any, tuple[str, ...]]:
    """Builds an unfitted ``Tabularizer + estimator`` pipeline and views."""
    est: Any = (
        (
            _DryRunClassifier()
            if task == "classification"
            else _DryRunRegressor()
        )
        if dry_run
        else _common.make_model(model_spec, params, seed, task=task)  # type: ignore[arg-type]
    )
    cols_spec: dict[Hashable, Any] = {}
    suffixes: tuple[str, ...]
    n_columns: int | None = None
    stats_src = _stats_source(max_stats_columns)
    dry_width = max(40, candidate_columns + 8)
    rocket_k = min(minirocket_kernels, 168) if dry_run else minirocket_kernels
    cand_total_budget = (
        candidate_columns
        if max_stats_columns is None
        else candidate_columns + max_stats_columns * len(time_cols)
    )
    if arm == "stats":
        suffixes = ("raw",)
        for col in time_cols:
            cols_spec[f"{col}__raw"] = stats_src
    elif arm == "stats_120":
        suffixes = ("raw",)
        for col in time_cols:
            cols_spec[f"{col}__raw"] = lazy.Source(
                lazy_time.Statistics(), columns="share", method="pca"
            )
        n_columns = standalone_columns
    elif arm == "+noise":
        suffixes = ("raw", "cand")
        for col_idx, col in enumerate(time_cols):
            cols_spec[f"{col}__raw"] = stats_src
            cols_spec[f"{col}__cand"] = lazy.Source(
                _NoiseEncoder(
                    n_features=candidate_columns, seed=seed + 1009 * col_idx
                ),
                columns="share",
                method="pca",
            )
        n_columns = cand_total_budget
    elif arm == "+classical":
        use_cc = len(time_cols) == 1 and 2 <= n_channels <= max_cross_channel
        suffixes = ("raw", "ps", "cc") if use_cc else ("raw", "ps")
        for col in time_cols:
            cols_spec[f"{col}__raw"] = stats_src
            cols_spec[f"{col}__ps"] = lazy.Source(
                lazy_time.PowerSpectrum(), columns="share", method=reducer
            )
            if use_cc:
                cols_spec[f"{col}__cc"] = lazy.Source(
                    lazy_time.CrossChannel(), columns="share", method=reducer
                )
        n_columns = cand_total_budget
    elif arm in (
        "+minirocket",
        "+t5-tiny",
        "+bolt-small",
        "+chronos-2",
        "+mantis",
    ):
        suffixes = ("raw", "cand")
        for col_idx, col in enumerate(time_cols):
            if arm == "+minirocket":
                enc: Any = _MiniRocketEncoder(
                    num_kernels=rocket_k,
                    random_state=seed + 1009 * col_idx,
                )
            elif dry_run:
                enc = _DryRunTimeEncoder(
                    width=dry_width, seed=seed + 1009 * col_idx
                )
            elif arm == "+mantis":
                enc = _MultiChannelMantis(pooling=mantis_pooling, cache=False)
            else:
                enc = lazy_time.Pretrained(
                    model=TIME_NET_BY_ARM[arm], cache=False
                )
            cols_spec[f"{col}__raw"] = stats_src
            cols_spec[f"{col}__cand"] = lazy.Source(
                _wrap_resample(enc, needs_resample=needs_resample),
                columns="share",
                method=reducer,
            )
        n_columns = cand_total_budget
    elif arm == "mantis_only":
        suffixes = ("cand",)
        for col_idx, col in enumerate(time_cols):
            m_enc: Any = (
                _DryRunTimeEncoder(
                    width=max(dry_width, standalone_columns),
                    seed=seed + 1009 * col_idx,
                )
                if dry_run
                else _MultiChannelMantis(pooling=mantis_pooling, cache=False)
            )
            cols_spec[f"{col}__cand"] = lazy.Source(
                _wrap_resample(m_enc, needs_resample=needs_resample),
                columns="share",
                method=reducer,
            )
        n_columns = standalone_columns
    elif arm == "minirocket_only":
        suffixes = ("cand",)
        for col_idx, col in enumerate(time_cols):
            cols_spec[f"{col}__cand"] = lazy.Source(
                _wrap_resample(
                    _MiniRocketEncoder(
                        num_kernels=rocket_k,
                        random_state=seed + 1009 * col_idx,
                    ),
                    needs_resample=needs_resample,
                ),
                columns="share",
                method=reducer,
            )
        n_columns = standalone_columns
    elif arm == "+bolt-small-after-resample":
        suffixes = ("cand",)
        stat_block = (
            lazy.Source(columns=None)
            if max_stats_columns is None
            else lazy.Source(columns=max_stats_columns, method="pca")
        )
        bolt_enc: Any = (
            _DryRunTimeEncoder(width=dry_width, seed=seed)
            if dry_run
            else lazy_time.Pretrained(model="chronos-bolt-small", cache=False)
        )
        for col in time_cols:
            cols_spec[f"{col}__cand"] = lazy.Source(
                [lazy_time.Resample(method="bin"), bolt_enc],
                columns="share",
                method=reducer,
                statistics=stat_block,
            )
        n_columns = cand_total_budget
    else:
        raise ValueError(f"unknown arm: {arm!r}")
    tab = lazy.Tabularizer(
        cols_spec,
        n_columns=n_columns,
        table="keep",
        random_state=seed,
    )
    return lazy.make_pipeline(tab, est), suffixes


def _emit(
    out: pathlib.Path,
    done: set[tuple[Any, ...]],
    key: tuple[Any, ...] | None,
    base: Mapping[str, Any],
    **fields: Any,
) -> None:
    """Appends one schema-aligned row and marks ``key`` completed."""
    row: dict[str, Any] = {col: None for col in COLUMNS}
    row.update(base)
    row.update(fields)
    _common.append({col: row.get(col) for col in COLUMNS}, out)
    if key is not None:
        done.add(key)


def _load_completed_keys(
    out: pathlib.Path, *, retry_errors: bool
) -> tuple[set[tuple[Any, ...]], int]:
    """Returns completed keys in ``out`` and prior error row count."""
    if not out.exists():
        return set(), 0
    done: set[tuple[Any, ...]] = set()
    n_err = 0
    for rec in pd.read_csv(out).to_dict(orient="records"):
        status = str(rec.get("status", ""))
        ver = "" if pd.isna(rec.get("version")) else str(rec.get("version"))
        pj = "{}" if pd.isna(rec.get("params")) else str(rec.get("params"))
        tgt = "" if pd.isna(rec.get("target")) else str(rec.get("target"))
        key = (
            str(rec.get("suite", "")),
            str(rec.get("dataset", "")),
            tgt,
            str(rec.get("arm", "")),
            str(rec.get("backend", "")),
            ver,
            pj,
            int(rec.get("seed", 0)),
        )
        if status == "error":
            n_err += 1
            if not retry_errors:
                done.add(key)
        elif status in ("ok", "skipped", "excluded"):
            done.add(key)
    return done, n_err


def _run_fitted_arm(
    arm: str,
    time_cols: Sequence[str],
    *,
    needs_resample: bool,
    n_channels: int,
    spec: str,
    params: Mapping[str, Mapping[str, Any]],
    task: str,
    seed: int,
    args: argparse.Namespace,
    split: tuple[pd.DataFrame, Any, pd.DataFrame, Any],
) -> dict[str, Any]:
    """Clears cache, fits and scores one arm, logging time/memory/errors."""
    X_tr, y_tr, X_te, y_te = split
    lazy.clear_model_cache()
    gc.collect()
    peaks: dict[str, float] = {}
    try:
        with _common.peak_memory() as peaks:
            pipe, suffixes = _build_pipeline(
                arm,
                time_cols,
                needs_resample=needs_resample,
                n_channels=n_channels,
                model_spec=spec,
                params=params,
                task=task,
                seed=seed,
                reducer=args.reducer,
                candidate_columns=args.candidate_columns,
                standalone_columns=args.standalone_columns,
                max_stats_columns=args.max_stats_columns,
                mantis_pooling=args.mantis_pooling,
                minirocket_kernels=args.minirocket_kernels,
                max_cross_channel=args.max_cross_channel,
            )
            Xv_tr = _prepare_views(X_tr, time_cols, suffixes)
            Xv_te = _prepare_views(X_te, time_cols, suffixes)
            t0 = time.perf_counter()
            pipe.fit(Xv_tr, y_tr)
            t1 = time.perf_counter()
            if task == "classification":
                raw_scores = _common.score_classes(pipe, Xv_te, y_te)
                scores = {k: raw_scores[k] for k in _CLASS_SCORES}
            else:
                raw_scores = _common.score(
                    pipe, Xv_te, np.asarray(y_te, dtype=np.float64)
                )
                scores = {k: raw_scores[k] for k in _REG_SCORES}
            t2 = time.perf_counter()
            n_feat = int(getattr(pipe, "_final_estimator", pipe).n_features_in_)
            del pipe
        return {
            "status": "ok",
            **scores,
            "fit_seconds": t1 - t0,
            "score_seconds": t2 - t1,
            "n_features": n_feat,
            **peaks,
        }
    except Exception as err:  # noqa: BLE001 - benchmark logs failures.
        traceback.print_exc()
        return {"status": "error", "error": _common.message(err), **peaks}


def _arm_group(arm: str) -> str:
    """Compact group tag for emitted CSV rows."""
    if arm == "no_series":
        return "baseline"
    if arm in ("stats", "stats_120"):
        return "reference"
    if arm == "+noise":
        return "control"
    if arm == "+bolt-small-after-resample":
        return "diagnostic"
    if arm in ("mantis_only", "minirocket_only"):
        return "standalone"
    return "candidate"


def _run_dataset_suite(
    suite: str,
    name: str,
    args: argparse.Namespace,
    params: Mapping[str, Mapping[str, Any]],
    out: pathlib.Path,
    done: set[tuple[Any, ...]],
    manifest: dict[str, Any],
    mpath: pathlib.Path,
    run_id: str,
) -> None:
    """Loads one dataset from ``suite`` and executes every configured arm."""
    task = "classification" if suite == "pyrregular" else "regression"
    source = name
    target = ""
    scale: float | None = None
    scale_method = ""
    is_irregular = False
    excl_reason: str | None = None
    try:
        if suite == "pyrregular":
            tr_ds, te_ds = datasets.load_dataset(
                f"pyrregular/{name}", split=True, data_home=args.data_home
            )
            X_tr, y_tr, X_te, y_te, tr_pos, te_pos = _cap_split(
                tr_ds.X, tr_ds.y, te_ds.X, te_ds.y, args.n_train, args.n_test
            )
            time_cols = tuple(tr_ds.modalities)
            n_ch = int(_pyrregular.DATASETS[name].n_channels)
            is_irregular, excl_reason = _precheck_irregular(X_tr, X_te)
            med_len = _median_series_length(X_tr[time_cols[0]])
            needs_resample = True
        elif name == "plasticc_ddf":
            ds = datasets.load_dataset("plasticc_ddf", data_home=args.data_home)
            splitter = model_selection.KFold(
                n_splits=3, shuffle=True, random_state=SPLIT_SEED
            )
            raw_tr, raw_te = next(splitter.split(ds.X))
            tr_sel = _common.draw(
                len(raw_tr), args.plasticc_n_train, SPLIT_SEED
            )
            te_sel = _common.draw(
                len(raw_te), args.plasticc_n_test, SPLIT_SEED + 1
            )
            tr_pos = raw_tr[tr_sel]
            te_pos = raw_te[te_sel]
            X_tr = _common.days(ds.X.iloc[tr_pos].reset_index(drop=True))
            X_te = _common.days(ds.X.iloc[te_pos].reset_index(drop=True))
            y_tr = np.asarray(ds.y, dtype=np.float64)[tr_pos]
            y_te = np.asarray(ds.y, dtype=np.float64)[te_pos]
            time_cols = tuple(
                col for col, mod in ds.modalities.items() if mod == "time"
            )
            n_ch = len(time_cols)
            target = "true_z"
            med_len = _median_series_length(X_tr[time_cols[0]])
            needs_resample = False
        else:
            slug = name.removeprefix("fev_bench/")
            ftask = _fev_bench.DATASETS[slug]
            source = ftask.source
            target = ftask.targets[0]
            tr_ds, te_ds = datasets.load_dataset(
                name,
                split=True,
                target=target,
                context_length=args.context_length,
                n_train=args.fev_n_train,
                n_test=None,
                data_home=args.data_home,
            )
            X_tr = _common.days(tr_ds.X.reset_index(drop=True))
            X_te = _common.days(te_ds.X.reset_index(drop=True))
            y_tr = np.asarray(tr_ds.y, dtype=np.float64)
            y_te = np.asarray(te_ds.y, dtype=np.float64)
            tr_pos = np.arange(len(y_tr), dtype=np.int64)
            te_pos = np.arange(len(y_te), dtype=np.int64)
            time_cols = tuple(
                col for col, mod in tr_ds.modalities.items() if mod == "time"
            )
            first_arr = np.asarray(X_tr[time_cols[0]].iloc[0])
            n_ch = 1 if first_arr.ndim == 1 else int(first_arr.shape[1])
            med_len = _median_series_length(X_tr[time_cols[0]])
            sc, sc_method, std_tr = _training_scale(
                X_tr[time_cols[0]].tolist(), ftask.seasonality
            )
            scale = sc
            scale_method = sc_method
            if (
                not math.isfinite(sc)
                or sc <= 0.0
                or not math.isfinite(std_tr)
                or sc < MIN_SCALE_REL_STD * std_tr
            ):
                excl_reason = f"constant/invalid target scale ({sc_method})"
            needs_resample = False
    except Exception as err:  # noqa: BLE001 - record load failure.
        traceback.print_exc()
        msg = _common.message(err)
        for spec in args.models:
            bk, ver, pj = _common.model_identity(spec, params)
            for sd in args.seeds:
                _emit(
                    out,
                    done,
                    None,
                    {
                        "suite": suite,
                        "dataset": name,
                        "source": source,
                        "target": target,
                        "arm": "load_dataset",
                        "arm_group": "load_error",
                        "backend": bk,
                        "version": ver,
                        "params": pj,
                        "reducer": args.reducer,
                        "candidate_columns": args.candidate_columns,
                        "max_stats_columns": args.max_stats_columns,
                        "seed": sd,
                        "run": run_id,
                    },
                    status="error",
                    error=msg,
                )
        return

    manifest["datasets"][f"{suite}:{name}"] = {
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "train_sha256": _common.digest(tr_pos),
        "test_sha256": _common.digest(te_pos),
        "n_channels": n_ch,
        "is_irregular": is_irregular,
        "median_length": med_len,
        "excluded_reason": excl_reason,
    }
    _common.save_manifest(manifest, mpath)

    ds_base = {
        "suite": suite,
        "dataset": name,
        "source": source,
        "target": target,
        "reducer": args.reducer,
        "candidate_columns": args.candidate_columns,
        "max_stats_columns": args.max_stats_columns,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "n_channels": n_ch,
        "is_irregular": is_irregular,
        "median_length": med_len,
        "scale": scale,
        "scale_method": scale_method,
        "run": run_id,
    }
    if "no_series" in args.arms and task == "classification":
        k0 = (suite, name, target, "no_series", "analytical", "", "{}", 0)
        if k0 not in done:
            _emit(
                out,
                done,
                k0,
                ds_base,
                arm="no_series",
                arm_group="baseline",
                backend="analytical",
                version="",
                params="{}",
                seed=0,
                status="ok",
                **_analytical_baseline(y_tr, y_te),
            )
    split = (X_tr, y_tr, X_te, y_te)
    for spec in args.models:
        bk, ver, pj = _common.model_identity(spec, params)
        for sd in args.seeds:
            sb = {
                **ds_base,
                "backend": bk,
                "version": ver,
                "params": pj,
                "seed": sd,
            }
            for arm in args.arms:
                if arm == "no_series":
                    continue
                key = (suite, name, target, arm, bk, ver, pj, sd)
                if key in done:
                    continue
                grp = _arm_group(arm)
                if excl_reason is not None:
                    _emit(
                        out,
                        done,
                        key,
                        sb,
                        arm=arm,
                        arm_group=grp,
                        status="excluded",
                        error=excl_reason,
                    )
                    continue
                if arm == "+bolt-small-after-resample" and not needs_resample:
                    _emit(
                        out,
                        done,
                        key,
                        sb,
                        arm=arm,
                        arm_group=grp,
                        status="skipped",
                        error="regular series (no Resample step)",
                    )
                    continue
                res = _run_fitted_arm(
                    arm,
                    time_cols,
                    needs_resample=needs_resample,
                    n_channels=n_ch,
                    spec=spec,
                    params=params,
                    task=task,
                    seed=sd,
                    args=args,
                    split=split,
                )
                _emit(out, done, key, sb, arm=arm, arm_group=grp, **res)


def _check_mantis(*, check_weights: bool, download_weights: bool) -> None:
    """Checks ``safetensors`` and cached ``mantis-v2`` weights on CPU."""
    try:
        import safetensors  # noqa: F401, PLC0415 - optional extra.
    except ImportError as err:
        raise RuntimeError(
            "Missing safetensors for mantis-v2;"
            " install with uv sync --extra encoders."
        ) from err
    if not check_weights:
        return
    if lazy.is_cached("spectrum", "mantis-v2"):
        return
    if download_weights:
        lazy.download_checkpoint("spectrum", "mantis-v2")
        return
    raise RuntimeError(
        "Uncached mantis-v2 weights. Prefetch with "
        'python -c \'import lazy; lazy.download_checkpoint("spectrum", '
        '"mantis-v2")\' or pass --download-weights.'
    )


def _selected_tasks(args: argparse.Namespace) -> list[tuple[str, str]]:
    """Resolves ``(suite, dataset_name)`` pairs from CLI options."""
    if args.datasets:
        out: list[tuple[str, str]] = []
        for name in args.datasets:
            if name == "plasticc_ddf" or name.startswith("fev_bench/"):
                out.append(("regression", name))
            else:
                slug = name.removeprefix("pyrregular/")
                if slug not in _pyrregular.DATASETS:
                    raise ValueError(f"unknown dataset: {name!r}")
                out.append(("pyrregular", slug))
        return out
    tasks: list[tuple[str, str]] = []
    if args.suite in ("pyrregular", "all"):
        tasks.extend(("pyrregular", name) for name in PYRREGULAR_DATASETS)
    if args.suite in ("regression", "all"):
        tasks.extend(("regression", name) for name in REGRESSION_DATASETS)
    return tasks


def _make_dry_run_irregular_split() -> tuple[
    pd.DataFrame, Any, pd.DataFrame, Any
]:
    """Constructs a tiny irregular 2-channel classification split."""
    rng = np.random.default_rng(0)
    grid = np.array(
        [
            0.0,
            0.2,
            0.9,
            1.1,
            2.8,
            3.0,
            4.5,
            4.9,
            6.2,
            6.8,
            8.4,
            9.1,
            10.5,
            12.0,
            13.2,
            15.7,
        ],
        dtype=np.float64,
    )
    n_tr, n_te = 18, 10
    rows: list[pd.DataFrame] = []
    labels: list[int] = []
    for i in range(n_tr + n_te):
        length = 8 + (i % 5)
        times = np.sort(rng.choice(grid, size=length, replace=False))
        cls = i % 3
        labels.append(cls)
        frames_t = np.concatenate([times, times])
        channels = pd.Categorical(
            ["c0"] * length + ["c1"] * length, categories=["c0", "c1"]
        )
        vals = rng.normal(loc=0.6 * cls, size=2 * length)
        rows.append(
            pd.DataFrame({"time": frames_t, "channel": channels, "value": vals})
        )
    X_all = pd.DataFrame({"series": rows})
    y_all = pd.Categorical(labels, categories=[0, 1, 2])
    return (
        X_all.iloc[:n_tr].reset_index(drop=True),
        y_all[:n_tr],
        X_all.iloc[n_tr:].reset_index(drop=True),
        y_all[n_tr:],
    )


def _make_dry_run_regular_split() -> tuple[
    pd.DataFrame, np.ndarray[Any, Any], pd.DataFrame, np.ndarray[Any, Any]
]:
    """Constructs a tiny regular 2-channel regression split."""
    rng = np.random.default_rng(1)
    n_tr, n_te = 18, 8
    total = n_tr + n_te
    X_all = pd.DataFrame(
        {
            "target_last_value": rng.normal(size=total),
            "series": [rng.normal(size=(24, 2)) for _ in range(total)],
        }
    )
    y_all = rng.normal(size=total).astype(np.float64)
    return (
        X_all.iloc[:n_tr].reset_index(drop=True),
        y_all[:n_tr],
        X_all.iloc[n_tr:].reset_index(drop=True),
        y_all[n_tr:],
    )


def _dry_run(args: argparse.Namespace) -> None:
    """Runs one real offline fit per arm on stand-ins (zero downloads)."""
    tasks = _selected_tasks(args)
    n_cls = sum(1 for suite, _ in tasks if suite == "pyrregular")
    n_reg = sum(1 for suite, _ in tasks if suite == "regression")
    print(
        f"time_combinations dry-run: {len(tasks)} dataset(s)"
        f" ({n_cls} pyrregular, {n_reg} regression)"
    )
    print(f"Arms ({len(args.arms)}): {', '.join(args.arms)}")
    print(
        f"Models: {', '.join(args.models)} | Seeds: {args.seeds}"
        f" | Reducer: {args.reducer}"
        f" | candidate_columns: {args.candidate_columns}"
        f" | max_stats_columns: {args.max_stats_columns}"
    )
    print(
        f"mantis pooling: {args.mantis_pooling}"
        f" | minirocket kernels: {args.minirocket_kernels}"
    )
    if n_cls:
        cls_names = ", ".join(n for s, n in tasks if s == "pyrregular")
        print(f"PYRREGULAR ({n_cls}): {cls_names}")
    if n_reg:
        reg_names = ", ".join(n for s, n in tasks if s == "regression")
        print(f"Regression ({n_reg}): {reg_names}")

    n_ok = 0
    n_total = 0
    failures: list[str] = []
    if n_cls:
        X_tr, y_tr, X_te, y_te = _make_dry_run_irregular_split()
        for arm in args.arms:
            n_total += 1
            try:
                if arm == "no_series":
                    scores = _analytical_baseline(y_tr, y_te)
                    brier = float(scores["brier"])
                    assert math.isfinite(brier)
                    print(
                        f"  [cls] {arm:28s} ok n_features=0 brier={brier:.4f}"
                    )
                else:
                    pipe, suffixes = _build_pipeline(
                        arm,
                        ("series",),
                        needs_resample=True,
                        n_channels=2,
                        model_spec=args.models[0],
                        params={},
                        task="classification",
                        seed=0,
                        reducer=args.reducer,
                        candidate_columns=args.candidate_columns,
                        standalone_columns=args.standalone_columns,
                        max_stats_columns=args.max_stats_columns,
                        mantis_pooling=args.mantis_pooling,
                        minirocket_kernels=args.minirocket_kernels,
                        max_cross_channel=args.max_cross_channel,
                        dry_run=True,
                    )
                    pipe.fit(_prepare_views(X_tr, ("series",), suffixes), y_tr)
                    scores = _common.score_classes(
                        pipe, _prepare_views(X_te, ("series",), suffixes), y_te
                    )
                    brier = float(scores["brier"])
                    n_feat = int(pipe._final_estimator.n_features_in_)  # noqa: SLF001
                    assert math.isfinite(brier)
                    print(
                        f"  [cls] {arm:28s} ok n_features={n_feat}"
                        f" brier={brier:.4f}"
                    )
                n_ok += 1
            except Exception as err:  # noqa: BLE001 - report all failures.
                failures.append(f"cls:{arm}: {_common.message(err)}")
    if n_reg:
        X_tr_r, y_tr_r, X_te_r, y_te_r = _make_dry_run_regular_split()
        for arm in args.arms:
            if arm == "no_series":
                continue
            n_total += 1
            if arm == "+bolt-small-after-resample":
                print(f"  [reg] {arm:28s} skipped (regular series)")
                n_ok += 1
                continue
            try:
                pipe, suffixes = _build_pipeline(
                    arm,
                    ("series",),
                    needs_resample=False,
                    n_channels=2,
                    model_spec=args.models[0],
                    params={},
                    task="regression",
                    seed=0,
                    reducer=args.reducer,
                    candidate_columns=args.candidate_columns,
                    standalone_columns=args.standalone_columns,
                    max_stats_columns=args.max_stats_columns,
                    mantis_pooling=args.mantis_pooling,
                    minirocket_kernels=args.minirocket_kernels,
                    max_cross_channel=args.max_cross_channel,
                    dry_run=True,
                )
                pipe.fit(_prepare_views(X_tr_r, ("series",), suffixes), y_tr_r)
                scores = _common.score(
                    pipe,
                    _prepare_views(X_te_r, ("series",), suffixes),
                    y_te_r,
                )
                crps = float(scores["crps"])
                n_feat = int(pipe._final_estimator.n_features_in_)  # noqa: SLF001
                assert math.isfinite(crps)
                print(
                    f"  [reg] {arm:28s} ok n_features={n_feat} crps={crps:.4f}"
                )
                n_ok += 1
            except Exception as err:  # noqa: BLE001 - report all failures.
                failures.append(f"reg:{arm}: {_common.message(err)}")
    print(f"dry-run fits: {n_ok}/{n_total} ok, {len(failures)} failed")
    if failures:
        raise RuntimeError("dry-run fit failures: " + "; ".join(failures))


def _redact_data_home(cmd: Sequence[str]) -> list[str]:
    """Replaces ``--data-home`` path values so manifests omit local paths."""
    redacted = list(cmd)
    for i, tok in enumerate(redacted):
        if tok == "--data-home" and i + 1 < len(redacted):
            redacted[i + 1] = "<redacted>"
        elif tok.startswith("--data-home="):
            redacted[i] = "--data-home=<redacted>"
    return redacted


def _run_benchmark(
    args: argparse.Namespace, argv: Sequence[str] | None
) -> None:
    """Runs preflight checks, validates manifest, and executes all tasks."""
    if args.out is None:
        raise ValueError(
            "--out is required unless --dry-run or --summarize is set"
        )
    out: pathlib.Path = args.out
    tasks = _selected_tasks(args)
    backends = [spec.partition(":")[0] for spec in args.models]
    params = _common.collect_params(args.param, backends)
    time_nets = sorted(
        {TIME_NET_BY_ARM[arm] for arm in args.arms if arm in TIME_NET_BY_ARM}
    )
    if time_nets:
        _common.check_time_networks(
            time_nets,
            check_weights=True,
            download_weights=args.download_weights,
        )
    if any(arm in MANTIS_ARMS for arm in args.arms):
        _check_mantis(
            check_weights=True, download_weights=args.download_weights
        )
    task_kinds = sorted(
        {
            "classification" if suite == "pyrregular" else "regression"
            for suite, _ in tasks
        }
    )
    for kind in task_kinds:
        _common.check_backends(
            args.models,
            params,
            task=kind,  # type: ignore[arg-type]
            check_weights=True,
            download_weights=args.download_weights,
        )
    _common.check_header(out, COLUMNS)
    _common.set_gpu_memory_limit(args.gpu_memory_gb)
    setup = _common.setup(*backends, root=ROOT)
    commit = setup["commit"].removesuffix("-dirty")
    dirty = setup["commit"].endswith("-dirty")
    cmp_settings = {
        "suite": args.suite,
        "reducer": args.reducer,
        "candidate_columns": args.candidate_columns,
        "standalone_columns": args.standalone_columns,
        "max_stats_columns": args.max_stats_columns,
        "mantis_pooling": args.mantis_pooling,
        "minirocket_kernels": args.minirocket_kernels,
        "max_cross_channel": args.max_cross_channel,
        "n_train": args.n_train,
        "n_test": args.n_test,
        "plasticc_n_train": args.plasticc_n_train,
        "plasticc_n_test": args.plasticc_n_test,
        "fev_n_train": args.fev_n_train,
        "context_length": args.context_length,
        "param": params,
        "gpu_memory_gb": args.gpu_memory_gb,
    }
    _common.check_manifest_compatible(
        out, commit=commit, dirty=dirty, settings=cmp_settings
    )
    if out.exists() and not args.resume:
        raise ValueError(
            f"{out} already exists; pass --resume to continue"
            " or write to a new --out"
        )
    retry = not args.no_retry_errors
    done, n_err = (
        _load_completed_keys(out, retry_errors=retry)
        if args.resume
        else (set(), 0)
    )
    print(
        f"Resume state: {len(done)} completed key(s),"
        f" {n_err} prior error row(s)",
        flush=True,
    )
    start = _common.now()
    run_id = f"{start}-{uuid.uuid4().hex[:8]}"
    raw_cmd = [sys.argv[0], *(sys.argv[1:] if argv is None else argv)]
    manifest: dict[str, Any] = {
        "run": run_id,
        "commit": commit,
        "dirty": dirty,
        "setup": setup,
        "command": _redact_data_home(raw_cmd),
        "param": params,
        "data_home_set": args.data_home is not None,
        "comparison_settings": cmp_settings,
        "datasets": {},
        "started": start,
        "ended": None,
    }
    mpath = _common.manifest_path(out)
    _common.save_manifest(manifest, mpath)
    for suite, name in tasks:
        _run_dataset_suite(
            suite, name, args, params, out, done, manifest, mpath, run_id
        )
    manifest["ended"] = _common.now()
    _common.save_manifest(manifest, mpath)


def _build_parser() -> argparse.ArgumentParser:
    """Constructs the CLI parser for ``benchmarks/time_combinations.py``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument(
        "--suite",
        choices=("pyrregular", "regression", "all"),
        default="pyrregular",
    )
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument(
        "--arms", nargs="+", choices=ALL_ARMS, default=list(ALL_ARMS)
    )
    parser.add_argument("--models", nargs="+", default=["tabpfn:v3.5"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--plasticc-n-train", type=int, default=2000)
    parser.add_argument("--plasticc-n-test", type=int, default=1000)
    parser.add_argument("--fev-n-train", type=int, default=512)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--reducer", choices=("pca", "pls"), default="pca")
    parser.add_argument("--candidate-columns", type=int, default=32)
    parser.add_argument("--standalone-columns", type=int, default=120)
    parser.add_argument(
        "--max-stats-columns", type=_common.parse_budget, default=None
    )
    parser.add_argument(
        "--mantis-pooling", choices=("mean", "spatial"), default="mean"
    )
    parser.add_argument("--minirocket-kernels", type=int, default=10_000)
    parser.add_argument("--max-cross-channel", type=int, default=20)
    parser.add_argument(
        "--param", type=_common.parse_param, action="append", default=[]
    )
    parser.add_argument("--data-home", type=pathlib.Path, default=None)
    parser.add_argument("--gpu-memory-gb", type=float, default=14.0)
    parser.add_argument("--download-weights", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-retry-errors", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--summarize", nargs="+", type=pathlib.Path, default=None
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running, dry-running, or summarizing."""
    args = _build_parser().parse_args(argv)
    if args.summarize is not None:
        result = summarize(args.summarize)
        _time_combinations_summary.print_summary(result)
        return 0
    if args.dry_run:
        _dry_run(args)
        return 0
    _run_benchmark(args, argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
