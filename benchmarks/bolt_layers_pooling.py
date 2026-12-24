# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Steps 2-3 benchmark for #953: layers and pooling on ``chronos-bolt-small``.

Extracts intermediate and final T5 encoder representations in one forward pass
per dataset, applying ``model.encoder.final_layer_norm`` to intermediate layers
(``L1..L5``) so their RMS scale matches ``L6`` (which ``T5Stack.forward``
normalizes before returning ``last_hidden_state``). Never modifies ``src/``.

Usage::

    python benchmarks/bolt_layers_pooling.py --dry-run --stage selection
    python benchmarks/bolt_layers_pooling.py --stage selection \
        --out blp_sel.csv
    python benchmarks/bolt_layers_pooling.py --stage confirm --winner L3-mean \
        --out blp_conf.csv
    python benchmarks/bolt_layers_pooling.py --stage regression \
        --winner L3-mean --out blp_reg.csv
    python benchmarks/bolt_layers_pooling.py --summarize blp_sel.csv \
        blp_conf.csv blp_reg.csv
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import dataclasses
import gc
import math
import pathlib
import re
import time
import traceback
from typing import Any
import uuid

import _bolt_layers_pooling_summary as blp_summary
import _common
import numpy as np
import pandas as pd
from sklearn import model_selection
import time_combinations as tc

import lazy
from lazy import _fev_bench
from lazy import _pyrregular
from lazy import datasets
from lazy import time as lazy_time
from lazy.encoders import _base
from lazy.encoders import _pretrained

ROOT = pathlib.Path(__file__).resolve().parent.parent
BOLT_MODEL_NAME = "chronos-bolt-small"
BOLT_CONTEXT = 2048
BOLT_PATCH = 16
BOLT_N_BINS = 16
BOLT_N_GROUPS = 64
BOLT_TOTAL_LAYERS = 6
ALLOWED_LAYERS = frozenset({2, 3, 4, 6})
ALLOWED_POOLINGS = frozenset({"mean", "spatial", "stats", "reg"})
_ARM_PATTERN = re.compile(
    r"^L(?P<layers>\d+(?:\+L?\d+)*)-(?P<pool>mean|spatial|stats|reg)"
    r"(?P<only>_only)?$"
)

COLUMNS = (
    "stage",
    "suite",
    "family",
    "dataset",
    "source",
    "target",
    "arm",
    "backend",
    "version",
    "params",
    "candidate_columns",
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


@dataclasses.dataclass(frozen=True)
class BoltArmSpec:
    """Parsed specification for one ``chronos-bolt-small`` layer/pool arm."""

    name: str
    layers: tuple[int, ...]
    pooling: str
    only: bool = False


def parse_arm(arm: str) -> BoltArmSpec:
    """Parses ``L<layers>-<pool>[_only]`` into a validated ``BoltArmSpec``."""
    match = _ARM_PATTERN.match(arm)
    if match is None:
        raise ValueError(f"invalid arm label: {arm!r}")
    layers = tuple(
        int(tok.removeprefix("L")) for tok in match.group("layers").split("+")
    )
    if len(set(layers)) != len(layers):
        raise ValueError(f"duplicate layer in arm label: {arm!r}")
    for layer in layers:
        if layer not in ALLOWED_LAYERS:
            raise ValueError(
                f"layer L{layer} not in {sorted(ALLOWED_LAYERS)} for {arm!r}"
            )
    pool = str(match.group("pool"))
    if pool not in ALLOWED_POOLINGS:
        raise ValueError(f"unsupported pooling {pool!r} for {arm!r}")
    return BoltArmSpec(
        name=arm,
        layers=layers,
        pooling=pool,
        only=bool(match.group("only")),
    )


def _pooled_width(pooling: str, d_model: int) -> int:
    """Returns per-layer pooled embedding width (excluding ``+2`` spread)."""
    if pooling in ("mean", "reg"):
        return d_model
    if pooling == "spatial":
        return BOLT_N_BINS * min(BOLT_N_GROUPS, d_model)
    if pooling == "stats":
        return 4 * d_model
    raise ValueError(f"unsupported pooling: {pooling!r}")


def _pool_layer_tokens(own: Any, pooling: str, d_model: int) -> Any:
    """Pools one series' observed token states (plus trailing ``[REG]``)."""
    import torch  # noqa: PLC0415 - optional heavy extra.

    if pooling == "mean":
        return own.mean(dim=0)
    if pooling == "spatial":
        return _pretrained.spatial_pool(own, BOLT_N_BINS, BOLT_N_GROUPS)
    if pooling == "reg":
        return own[-1]
    if pooling == "stats":
        patches = own[:-1] if len(own) > 1 else own
        std = (
            patches.std(dim=0, unbiased=False)
            if len(patches) > 1
            else torch.zeros(
                d_model, dtype=patches.dtype, device=patches.device
            )
        )
        return torch.cat(
            [
                patches.mean(dim=0),
                std,
                patches.max(dim=0).values,
                patches[-1],
            ],
            dim=0,
        )
    raise ValueError(f"unsupported pooling: {pooling!r}")


def _channel_matrix_from_items(
    items: Sequence[Any], n_channels: int
) -> tuple[list[Any], list[tuple[int, int]]]:
    """Extracts trimmed 1-D torch tensors per observed ``(row, ch)`` pair."""
    import torch  # noqa: PLC0415 - optional heavy extra.

    flat_series: list[Any] = []
    positions: list[tuple[int, int]] = []
    for row_i, item in enumerate(items):
        if _base._is_missing(item):  # noqa: SLF001 - shared check.
            continue
        arr = np.asarray(item, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        if arr.shape[1] != n_channels:
            raise ValueError(
                f"expected {n_channels} channel(s), got shape {arr.shape}"
            )
        for ch in range(n_channels):
            col = arr[:, ch]
            if not np.isfinite(col).any():
                continue
            flat_series.append(
                lazy_time._trimmed(  # noqa: SLF001 - exact Pretrained parity.
                    torch.as_tensor(col, dtype=torch.float32)
                )
            )
            positions.append((row_i, ch))
    return flat_series, positions


def extract_bolt_features(
    items: Sequence[Any],
    arm_specs: Sequence[BoltArmSpec],
    *,
    n_channels: int,
    pipeline: Any = None,
    batch_size: int = 64,
    device: str = "auto",
) -> dict[str, np.ndarray[Any, Any]]:
    """Extracts multiple ``chronos-bolt-small`` arms in one forward pass.

    Applies ``model.encoder.final_layer_norm`` to every intermediate layer
    (``L < 6``) while reading ``L6`` directly from ``model.encode(context)[0]``
    so RMS scale matches across layers and ``L6`` matches
    :class:`lazy.time.Pretrained` without double normalization.

    Args:
        items: Sequence of 1-D or 2-D regular time series arrays.
        arm_specs: Parsed arm specifications to extract jointly.
        n_channels: Expected channel count across items.
        pipeline: Optional pre-loaded Chronos-Bolt-like pipeline (used by
            offline tests and ``--dry-run``).
        batch_size: Number of 1-D channel series per forward pass.
        device: Device string when loading the cached checkpoint.

    Returns:
        Mapping from ``spec.name`` to float64 arrays of shape
        ``(len(items), n_channels * (sum_pooled_width + 2))`` with ``NaN``
        rows for all-missing items.
    """
    import torch  # noqa: PLC0415 - optional heavy extra.

    own_pipeline = pipeline is None
    if own_pipeline:
        enc = lazy_time.Pretrained(
            model=BOLT_MODEL_NAME,
            device=device,
            batch_size=batch_size,
            cache=False,
        )
        pipeline = enc._network()  # noqa: SLF001 - reuse lazy loader/norm fix.
    model = pipeline.model
    was_training = bool(model.training)
    model.eval()
    d_model = int(getattr(model.config, "d_model", 512))
    layer_set: set[int] = set()
    for spec in arm_specs:
        for layer in spec.layers:
            layer_set.add(layer)
    needed_layers = sorted(layer_set)
    mid_layers = [layer for layer in needed_layers if layer < BOLT_TOTAL_LAYERS]

    # Pre-allocate outputs per arm.
    n_items = len(items)
    out_arrays: dict[str, np.ndarray[Any, Any]] = {}
    ch_widths: dict[str, int] = {}
    for spec in arm_specs:
        ch_w = len(spec.layers) * _pooled_width(spec.pooling, d_model) + 2
        ch_widths[spec.name] = ch_w
        out_arrays[spec.name] = np.full(
            (n_items, n_channels * ch_w), np.nan, dtype=np.float64
        )

    flat_series, positions = _channel_matrix_from_items(items, n_channels)

    if flat_series:
        captured: dict[int, Any] = {}
        hooks: list[Any] = []
        for layer in mid_layers:
            block = model.encoder.block[layer - 1]

            def _make_hook(layer_id: int) -> Any:
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    del _mod, _inp  # Unused.
                    hidden = out[0] if isinstance(out, tuple) else out
                    captured[layer_id] = hidden

                return _hook

            hooks.append(block.register_forward_hook(_make_hook(layer)))

        # Per-arm flat buffer of shape (len(flat_series), ch_w).
        flat_bufs: dict[str, list[np.ndarray[Any, Any]]] = {
            spec.name: [] for spec in arm_specs
        }
        try:
            with torch.no_grad():
                for start in range(0, len(flat_series), max(1, batch_size)):
                    chunk = flat_series[start : start + max(1, batch_size)]
                    windows = [
                        lazy_time._steady(  # noqa: SLF001 - Pretrained parity.
                            val[-BOLT_CONTEXT:].float()
                        )
                        for val in chunk
                    ]
                    spread = torch.stack(
                        [
                            torch.stack(
                                lazy_time._spread(  # noqa: SLF001 - parity.
                                    val[-BOLT_CONTEXT:].float(), constant=0.0
                                )
                            )
                            for val in chunk
                        ]
                    ).double()
                    max_len = max(len(w) for w in windows)
                    context = lazy_time._left_padded(  # noqa: SLF001 - parity.
                        windows, max_len
                    ).to(model.device)
                    captured.clear()
                    final_states = model.encode(context=context)[0]
                    final_states = getattr(
                        final_states, "last_hidden_state", final_states
                    )
                    layer_states: dict[int, Any] = {}
                    for layer in needed_layers:
                        if layer == BOLT_TOTAL_LAYERS:
                            layer_states[layer] = final_states
                        else:
                            layer_states[layer] = (
                                model.encoder.final_layer_norm(captured[layer])
                            )
                    for spec in arm_specs:
                        rows: list[Any] = []
                        for idx, values in enumerate(windows):
                            flags = lazy_time._tokens(  # noqa: SLF001 - parity.
                                values.detach().cpu().numpy(), BOLT_PATCH
                            )
                            if not flags.any():
                                width = len(spec.layers) * _pooled_width(
                                    spec.pooling, d_model
                                )
                                rows.append(
                                    final_states.new_zeros(
                                        width, dtype=torch.float64
                                    )
                                )
                                continue
                            obs = torch.as_tensor(np.append(flags, True))
                            layer_vecs: list[Any] = []
                            for layer in spec.layers:
                                tokens = (
                                    layer_states[layer][idx]
                                    .float()
                                    .reshape(-1, d_model)
                                )
                                end = len(tokens)
                                own = tokens[end - len(obs) : end][
                                    obs.to(tokens.device)
                                ]
                                layer_vecs.append(
                                    _pool_layer_tokens(
                                        own, spec.pooling, d_model
                                    )
                                )
                            rows.append(torch.cat(layer_vecs, dim=0).double())
                        pooled = torch.stack(rows).to(spread)
                        joined = torch.cat([pooled, spread], dim=1)
                        flat_bufs[spec.name].append(
                            joined.detach().cpu().numpy()
                        )
        finally:
            for hook in hooks:
                hook.remove()
            if was_training:
                model.train()

        concat_bufs = {
            name: np.concatenate(parts, axis=0)
            for name, parts in flat_bufs.items()
        }
        for cursor, (row_i, ch) in enumerate(positions):
            for spec in arm_specs:
                ch_w = ch_widths[spec.name]
                start = ch * ch_w
                out_arrays[spec.name][row_i, start : start + ch_w] = (
                    concat_bufs[spec.name][cursor]
                )

    if own_pipeline:
        del pipeline
        lazy.clear_model_cache()
        gc.collect()
    return out_arrays


class _PrecomputedEncoder(_base.BaseEncoder):
    """Serves precomputed feature matrices into ``lazy.Tabularizer``."""

    modality = "time"
    gradient_kind = "barrier"

    def __init__(
        self,
        matrices: Mapping[str, np.ndarray[Any, Any]],
        *,
        batch_size: int = 64,
        cache: bool = False,
    ) -> None:
        self.matrices = matrices
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        first = next(iter(self.matrices.values()))
        return int(first.shape[1])

    def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
        width = self._width()
        out = np.empty((len(items), width), dtype=np.float64)
        for i, item in enumerate(items):
            split_key, row_idx = item
            out[i] = self.matrices[split_key][row_idx]
        return out

    def _checked(
        self, rows: Any, n_items: int, width: int
    ) -> np.ndarray[Any, Any]:
        """Checks shape and rejects infinities while preserving ``NaN``s."""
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


def _build_table_features(
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    time_cols: Sequence[str],
    stats_tr_by_col: Mapping[str, np.ndarray[Any, Any]] | None,
    stats_te_by_col: Mapping[str, np.ndarray[Any, Any]] | None,
    bolt_tr_by_col: Mapping[str, np.ndarray[Any, Any]] | None,
    bolt_te_by_col: Mapping[str, np.ndarray[Any, Any]] | None,
    *,
    candidate_columns: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combines tabular columns, raw stats, and shared-budget per-col PCA.

    Mirrors ``time_combinations._build_pipeline`` by passing one encoder per
    time column into a single :class:`lazy.Tabularizer` with
    ``columns="share", method="pca"`` on candidate columns and ``columns=None``
    on raw statistics.
    """
    tr_frame = X_tr.drop(columns=list(time_cols)).reset_index(drop=True)
    te_frame = X_te.drop(columns=list(time_cols)).reset_index(drop=True)
    n_tr = len(tr_frame)
    n_te = len(te_frame)
    cols_spec: dict[Any, Any] = {}
    extra_tr: dict[str, Any] = {}
    extra_te: dict[str, Any] = {}
    for col in time_cols:
        if stats_tr_by_col is not None and stats_te_by_col is not None:
            raw_key = f"{col}__raw"
            cols_spec[raw_key] = lazy.Source(
                _PrecomputedEncoder(
                    {"tr": stats_tr_by_col[col], "te": stats_te_by_col[col]}
                ),
                columns=None,
            )
            extra_tr[raw_key] = [("tr", i) for i in range(n_tr)]
            extra_te[raw_key] = [("te", i) for i in range(n_te)]
        if bolt_tr_by_col is not None and bolt_te_by_col is not None:
            cand_key = f"{col}__cand"
            cols_spec[cand_key] = lazy.Source(
                _PrecomputedEncoder(
                    {"tr": bolt_tr_by_col[col], "te": bolt_te_by_col[col]}
                ),
                columns="share",
                method="pca",
            )
            extra_tr[cand_key] = [("tr", i) for i in range(n_tr)]
            extra_te[cand_key] = [("te", i) for i in range(n_te)]
    tr_in = pd.concat([tr_frame, pd.DataFrame(extra_tr)], axis=1)
    te_in = pd.concat([te_frame, pd.DataFrame(extra_te)], axis=1)
    n_columns = candidate_columns if bolt_tr_by_col is not None else None
    tab = lazy.Tabularizer(
        cols_spec,
        n_columns=n_columns,
        table="keep",
        random_state=seed,
    )
    return (
        tab.fit_transform(tr_in).reset_index(drop=True),
        tab.transform(te_in).reset_index(drop=True),
    )


def _extract_stats_raw(
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    time_cols: Sequence[str],
) -> tuple[dict[str, np.ndarray[Any, Any]], dict[str, np.ndarray[Any, Any]]]:
    """Computes unreduced ``lazy.time.Statistics`` per raw series column."""
    tr_by_col: dict[str, np.ndarray[Any, Any]] = {}
    te_by_col: dict[str, np.ndarray[Any, Any]] = {}
    for col in time_cols:
        enc = lazy_time.Statistics()
        tr_by_col[col] = np.asarray(
            enc.fit_transform(X_tr[col]), dtype=np.float64
        )
        te_by_col[col] = np.asarray(enc.transform(X_te[col]), dtype=np.float64)
    return tr_by_col, te_by_col


def _resample_if_needed(
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    time_cols: Sequence[str],
    *,
    needs_resample: bool,
) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
    """Resamples irregular long-format series once for Bolt extraction."""
    tr_out: dict[str, list[Any]] = {}
    te_out: dict[str, list[Any]] = {}
    for col in time_cols:
        if needs_resample:
            rs = lazy_time.Resample(method="bin").fit(X_tr[col])
            tr_out[col] = list(rs.transform(X_tr[col]))
            te_out[col] = list(rs.transform(X_te[col]))
        else:
            tr_out[col] = list(X_tr[col])
            te_out[col] = list(X_te[col])
    return tr_out, te_out


def _resolve_stage_datasets(stage: str) -> list[tuple[str, str]]:
    """Returns ordered ``(suite, dataset)`` pairs for ``stage``."""
    if stage == "selection":
        return [("pyrregular", ds) for ds in blp_summary.SELECTION_DATASETS]
    if stage == "confirm":
        return [("pyrregular", ds) for ds in blp_summary.CONFIRMATION_DATASETS]
    if stage == "regression":
        return [("regression", ds) for ds in tc.REGRESSION_DATASETS]
    raise ValueError(f"unknown stage: {stage!r}")


def _resolve_stage_arms(
    stage: str,
    winner: str | None,
    override_arms: Sequence[str] | None,
) -> list[str]:
    """Returns ordered arm list for ``stage``."""
    if override_arms:
        return list(override_arms)
    if stage == "selection":
        return list(blp_summary.STAGE1_ARMS)
    if winner is None:
        raise SystemExit(f"--winner is required for --stage {stage}")
    parse_arm(winner)
    if stage == "confirm":
        return ["stats", blp_summary.REFERENCE_ARM, winner]
    if stage == "regression":
        return [
            blp_summary.REFERENCE_ARM,
            winner,
            blp_summary.REFERENCE_ONLY_ARM,
            f"{winner}_only",
        ]
    raise ValueError(f"unknown stage: {stage!r}")


def _make_fake_pipeline(d_model: int = 16) -> Any:
    """Builds a tiny synthetic 6-layer T5-like Chronos-Bolt pipeline."""
    import torch  # noqa: PLC0415 - optional heavy extra.

    class _FakeNorm(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((dim,), 3.0))

        def forward(self, x: Any) -> Any:
            rms = x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            return x / rms * self.weight

    class _FakeBlock(torch.nn.Module):
        def __init__(self, dim: int, scale: float) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(dim, dim, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(torch.eye(dim) * scale)

        def forward(self, x: Any) -> tuple[Any, None, None]:
            return torch.tanh(self.proj(x)) + x * 0.25, None, None

    class _FakeEncoder(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.block = torch.nn.ModuleList(
                [_FakeBlock(dim, 0.5 + 0.1 * i) for i in range(6)]
            )
            self.final_layer_norm = _FakeNorm(dim)

        def forward(self, x: Any) -> tuple[Any]:
            h = x
            for blk in self.block:
                h = blk(h)[0]
            return (self.final_layer_norm(h),)

    class _FakeConfig:
        def __init__(self, dim: int) -> None:
            self.d_model = dim

    class _FakeModel(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.config = _FakeConfig(dim)
            self.device = torch.device("cpu")
            self.proj = torch.nn.Linear(BOLT_PATCH * 2, dim, bias=False)
            torch.manual_seed(953)
            torch.nn.init.normal_(self.proj.weight, std=0.2)
            self.reg_token = torch.nn.Parameter(torch.linspace(-0.5, 0.5, dim))
            self.encoder = _FakeEncoder(dim)

        def encode(self, context: Any) -> tuple[Any, tuple[Any, Any]]:
            bsz, length = context.shape
            mask = torch.isnan(context).logical_not().float()
            clean = torch.nan_to_num(context, nan=0.0)
            mean = (clean * mask).sum(dim=-1, keepdim=True) / mask.sum(
                dim=-1, keepdim=True
            ).clamp(min=1.0)
            normed = (clean - mean) * mask
            pad = (-length) % BOLT_PATCH
            if pad:
                normed = torch.nn.functional.pad(normed, (pad, 0))
                mask = torch.nn.functional.pad(mask, (pad, 0))
            p_ctx = normed.reshape(bsz, -1, BOLT_PATCH)
            p_msk = mask.reshape(bsz, -1, BOLT_PATCH)
            emb = self.proj(torch.cat([p_ctx, p_msk], dim=-1))
            reg = self.reg_token.view(1, 1, -1).expand(bsz, 1, -1)
            emb = torch.cat([emb, reg], dim=1)
            out = self.encoder(emb)[0]
            return out, (mean, torch.ones_like(mean))

    class _FakePipe:
        def __init__(self, dim: int) -> None:
            self.model = _FakeModel(dim)

    return _FakePipe(d_model)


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
    """Loads completed keys from ``out`` using keep-last-row semantics."""
    if not out.exists():
        return set(), 0
    df = _common.keep_last_rows(pd.read_csv(out), blp_summary.KEY_COLUMNS)
    done: set[tuple[Any, ...]] = set()
    n_err = 0
    for rec in df.to_dict(orient="records"):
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
        elif status in ("ok", "excluded"):
            done.add(key)
    return done, n_err


def _load_split_data(
    suite: str, name: str, args: argparse.Namespace
) -> dict[str, Any]:
    """Loads one PYRREGULAR, PLAsTiCC, or fev-bench split."""
    if suite == "pyrregular":
        tr_ds, te_ds = datasets.load_dataset(
            f"pyrregular/{name}", split=True, data_home=args.data_home
        )
        X_tr, y_tr, X_te, y_te, tr_pos, te_pos = tc._cap_split(  # noqa: SLF001
            tr_ds.X, tr_ds.y, te_ds.X, te_ds.y, args.n_train, args.n_test
        )
        time_cols = tuple(tr_ds.modalities)
        n_ch = int(_pyrregular.DATASETS[name].n_channels)
        is_irr, excl = tc._precheck_irregular(X_tr, X_te)  # noqa: SLF001
        med_len = tc._median_series_length(X_tr[time_cols[0]])  # noqa: SLF001
        return {
            "task": "classification",
            "source": name,
            "target": "",
            "X_tr": X_tr,
            "y_tr": y_tr,
            "X_te": X_te,
            "y_te": y_te,
            "tr_pos": tr_pos,
            "te_pos": te_pos,
            "time_cols": time_cols,
            "n_channels": n_ch,
            "is_irregular": is_irr,
            "median_length": med_len,
            "needs_resample": True,
            "scale": None,
            "scale_method": "",
            "excluded_reason": excl,
        }
    if name == "plasticc_ddf":
        ds = datasets.load_dataset("plasticc_ddf", data_home=args.data_home)
        splitter = model_selection.KFold(
            n_splits=3, shuffle=True, random_state=tc.SPLIT_SEED
        )
        raw_tr, raw_te = next(splitter.split(ds.X))
        tr_sel = _common.draw(len(raw_tr), args.plasticc_n_train, tc.SPLIT_SEED)
        te_sel = _common.draw(
            len(raw_te), args.plasticc_n_test, tc.SPLIT_SEED + 1
        )
        tr_pos = raw_tr[tr_sel]
        te_pos = raw_te[te_sel]
        X_tr = _common.days(ds.X.iloc[tr_pos].reset_index(drop=True))
        X_te = _common.days(ds.X.iloc[te_pos].reset_index(drop=True))
        time_cols = tuple(
            col for col, mod in ds.modalities.items() if mod == "time"
        )
        return {
            "task": "regression",
            "source": "plasticc_ddf",
            "target": "true_z",
            "X_tr": X_tr,
            "y_tr": np.asarray(ds.y, dtype=np.float64)[tr_pos],
            "X_te": X_te,
            "y_te": np.asarray(ds.y, dtype=np.float64)[te_pos],
            "tr_pos": tr_pos,
            "te_pos": te_pos,
            "time_cols": time_cols,
            "n_channels": len(time_cols),
            "is_irregular": False,
            "median_length": tc._median_series_length(X_tr[time_cols[0]]),  # noqa: SLF001
            "needs_resample": False,
            "scale": None,
            "scale_method": "",
            "excluded_reason": None,
        }
    slug = name.removeprefix("fev_bench/")
    ftask = _fev_bench.DATASETS[slug]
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
    time_cols = tuple(
        col for col, mod in tr_ds.modalities.items() if mod == "time"
    )
    first_arr = np.asarray(X_tr[time_cols[0]].iloc[0])
    n_ch = 1 if first_arr.ndim == 1 else int(first_arr.shape[1])
    sc, sc_method, std_tr = tc._training_scale(  # noqa: SLF001
        X_tr[time_cols[0]].tolist(), ftask.seasonality
    )
    excl = None
    if (
        not math.isfinite(sc)
        or sc <= 0.0
        or not math.isfinite(std_tr)
        or sc < tc.MIN_SCALE_REL_STD * std_tr
    ):
        excl = f"constant/invalid target scale ({sc_method})"
    return {
        "task": "regression",
        "source": ftask.source,
        "target": target,
        "X_tr": X_tr,
        "y_tr": y_tr,
        "X_te": X_te,
        "y_te": y_te,
        "tr_pos": np.arange(len(y_tr), dtype=np.int64),
        "te_pos": np.arange(len(y_te), dtype=np.int64),
        "time_cols": time_cols,
        "n_channels": n_ch,
        "is_irregular": False,
        "median_length": tc._median_series_length(X_tr[time_cols[0]]),  # noqa: SLF001
        "needs_resample": False,
        "scale": sc,
        "scale_method": sc_method,
        "excluded_reason": excl,
    }


def _extract_bolt_by_col(
    tr_rs: Mapping[str, list[Any]],
    te_rs: Mapping[str, list[Any]],
    time_cols: Sequence[str],
    bolt_specs: Sequence[BoltArmSpec],
    *,
    batch_size: int,
    device: str,
) -> tuple[
    dict[str, dict[str, np.ndarray[Any, Any]]],
    dict[str, dict[str, np.ndarray[Any, Any]]],
]:
    """Extracts Bolt arrays per time column in one forward pass per column."""
    tr_by_arm: dict[str, dict[str, np.ndarray[Any, Any]]] = {
        s.name: {} for s in bolt_specs
    }
    te_by_arm: dict[str, dict[str, np.ndarray[Any, Any]]] = {
        s.name: {} for s in bolt_specs
    }
    for col in time_cols:
        first_valid = next(
            (x for x in tr_rs[col] if not _base._is_missing(x)),  # noqa: SLF001
            None,
        )
        n_ch = (
            1
            if first_valid is None or np.asarray(first_valid).ndim == 1
            else int(np.asarray(first_valid).shape[1])
        )
        n_tr = len(tr_rs[col])
        both = extract_bolt_features(
            [*tr_rs[col], *te_rs[col]],
            bolt_specs,
            n_channels=n_ch,
            batch_size=batch_size,
            device=device,
        )
        for spec in bolt_specs:
            tr_by_arm[spec.name][col] = both[spec.name][:n_tr]
            te_by_arm[spec.name][col] = both[spec.name][n_tr:]
    return tr_by_arm, te_by_arm


def _run_dataset_arms(
    stage: str,
    suite: str,
    name: str,
    arms: Sequence[str],
    args: argparse.Namespace,
    params: Mapping[str, Mapping[str, Any]],
    out: pathlib.Path,
    done: set[tuple[Any, ...]],
    manifest: dict[str, Any],
    mpath: pathlib.Path,
    run_id: str,
) -> None:
    """Runs all missing arms on one dataset with a single Bolt forward pass."""
    try:
        data = _load_split_data(suite, name, args)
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
                        "stage": stage,
                        "suite": suite,
                        "family": blp_summary.FAMILY_BY_DATASET.get(name, name),
                        "dataset": name,
                        "source": name,
                        "target": "",
                        "arm": "load_dataset",
                        "backend": bk,
                        "version": ver,
                        "params": pj,
                        "candidate_columns": args.candidate_columns,
                        "seed": sd,
                        "run": run_id,
                    },
                    status="error",
                    error=msg,
                )
        return

    task = data["task"]
    family = blp_summary.FAMILY_BY_DATASET.get(name, data["source"])
    ds_base = {
        "stage": stage,
        "suite": suite,
        "family": family,
        "dataset": name,
        "source": data["source"],
        "target": data["target"],
        "candidate_columns": args.candidate_columns,
        "n_train": int(len(data["y_tr"])),
        "n_test": int(len(data["y_te"])),
        "n_channels": int(data["n_channels"]),
        "is_irregular": bool(data["is_irregular"]),
        "median_length": float(data["median_length"]),
        "scale": data["scale"],
        "scale_method": data["scale_method"],
        "run": run_id,
    }
    manifest["datasets"][f"{suite}:{name}"] = {
        "family": family,
        "n_train": ds_base["n_train"],
        "n_test": ds_base["n_test"],
        "train_sha256": _common.digest(data["tr_pos"]),
        "test_sha256": _common.digest(data["te_pos"]),
        "excluded_reason": data["excluded_reason"],
    }
    _common.save_manifest(manifest, mpath)

    if task == "classification":
        k0 = (suite, name, "", "no_series", "analytical", "", "{}", 0)
        if k0 not in done:
            _emit(
                out,
                done,
                k0,
                ds_base,
                arm="no_series",
                backend="analytical",
                version="",
                params="{}",
                seed=0,
                status="ok",
                **tc._analytical_baseline(data["y_tr"], data["y_te"]),  # noqa: SLF001
            )

    needed_arms: list[str] = []
    for arm in arms:
        for spec in args.models:
            bk, ver, pj = _common.model_identity(spec, params)
            for sd in args.seeds:
                key = (suite, name, data["target"], arm, bk, ver, pj, sd)
                if key not in done:
                    needed_arms.append(arm)
                    break
    needed_arms = list(dict.fromkeys(needed_arms))
    if not needed_arms:
        return

    if data["excluded_reason"] is not None:
        for spec in args.models:
            bk, ver, pj = _common.model_identity(spec, params)
            for sd in args.seeds:
                for arm in needed_arms:
                    key = (suite, name, data["target"], arm, bk, ver, pj, sd)
                    if key not in done:
                        _emit(
                            out,
                            done,
                            key,
                            ds_base,
                            arm=arm,
                            backend=bk,
                            version=ver,
                            params=pj,
                            seed=sd,
                            status="excluded",
                            error=data["excluded_reason"],
                        )
        return

    bolt_specs = [parse_arm(arm) for arm in needed_arms if arm != "stats"]
    need_stats = any(
        arm == "stats" or not parse_arm(arm).only for arm in needed_arms
    )
    stats_tr: dict[str, np.ndarray[Any, Any]] | None = None
    stats_te: dict[str, np.ndarray[Any, Any]] | None = None
    stats_err: str | None = None
    stats_peaks: dict[str, float] = {}
    if need_stats:
        try:
            with _common.peak_memory() as stats_peaks:
                stats_tr, stats_te = _extract_stats_raw(
                    data["X_tr"], data["X_te"], data["time_cols"]
                )
        except Exception as err:  # noqa: BLE001 - record extraction failure.
            traceback.print_exc()
            stats_err = _common.message(err)
            lazy.clear_model_cache()
            gc.collect()

    bolt_tr: dict[str, dict[str, np.ndarray[Any, Any]]] = {}
    bolt_te: dict[str, dict[str, np.ndarray[Any, Any]]] = {}
    bolt_err: str | None = None
    bolt_peaks: dict[str, float] = {}
    if bolt_specs:
        try:
            with _common.peak_memory() as bolt_peaks:
                tr_rs, te_rs = _resample_if_needed(
                    data["X_tr"],
                    data["X_te"],
                    data["time_cols"],
                    needs_resample=data["needs_resample"],
                )
                bolt_tr, bolt_te = _extract_bolt_by_col(
                    tr_rs,
                    te_rs,
                    data["time_cols"],
                    bolt_specs,
                    batch_size=args.batch_size,
                    device=args.device,
                )
        except Exception as err:  # noqa: BLE001 - record extraction failure.
            traceback.print_exc()
            bolt_err = _common.message(err)
            lazy.clear_model_cache()
            gc.collect()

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
            for arm in needed_arms:
                key = (suite, name, data["target"], arm, bk, ver, pj, sd)
                if key in done:
                    continue
                is_stats_only = arm == "stats"
                parsed = None if is_stats_only else parse_arm(arm)
                use_stats = is_stats_only or (
                    parsed is not None and not parsed.only
                )
                if use_stats and stats_err is not None:
                    _emit(
                        out,
                        done,
                        key,
                        sb,
                        arm=arm,
                        status="error",
                        error=stats_err,
                        **stats_peaks,
                    )
                    continue
                if not is_stats_only and bolt_err is not None:
                    _emit(
                        out,
                        done,
                        key,
                        sb,
                        arm=arm,
                        status="error",
                        error=bolt_err,
                        **bolt_peaks,
                    )
                    continue
                lazy.clear_model_cache()
                gc.collect()
                peaks: dict[str, float] = {}
                try:
                    with _common.peak_memory() as peaks:
                        X_tr_f, X_te_f = _build_table_features(
                            data["X_tr"],
                            data["X_te"],
                            data["time_cols"],
                            stats_tr if use_stats else None,
                            stats_te if use_stats else None,
                            None if is_stats_only else bolt_tr[arm],
                            None if is_stats_only else bolt_te[arm],
                            candidate_columns=args.candidate_columns,
                            seed=sd,
                        )
                        model = _common.make_model(spec, params, sd, task=task)
                        t0 = time.perf_counter()
                        model.fit(X_tr_f, data["y_tr"])
                        t1 = time.perf_counter()
                        if task == "classification":
                            raw = _common.score_classes(
                                model, X_te_f, data["y_te"]
                            )
                            scores = {k: raw[k] for k in tc._CLASS_SCORES}  # noqa: SLF001
                        else:
                            raw = _common.score(
                                model,
                                X_te_f,
                                np.asarray(data["y_te"], dtype=np.float64),
                            )
                            scores = {k: raw[k] for k in tc._REG_SCORES}  # noqa: SLF001
                        t2 = time.perf_counter()
                        n_feat = int(model.n_features_in_)
                        del model
                    res: dict[str, Any] = {
                        "status": "ok",
                        **scores,
                        "fit_seconds": t1 - t0,
                        "score_seconds": t2 - t1,
                        "n_features": n_feat,
                        **peaks,
                    }
                except Exception as err:  # noqa: BLE001 - record failure.
                    traceback.print_exc()
                    res = {
                        "status": "error",
                        "error": _common.message(err),
                        **peaks,
                    }
                _emit(out, done, key, sb, arm=arm, **res)


def _dry_run(args: argparse.Namespace) -> None:
    """Prints the stage plan and runs an offline fake-model smoke check."""
    tasks = _resolve_stage_datasets(args.stage)
    arms = _resolve_stage_arms(args.stage, args.winner, args.arms)
    n_fits = len(tasks) * len(arms) * len(args.seeds) * len(args.models)
    print(
        f"bolt_layers_pooling dry-run (stage={args.stage}, "
        f"{len(tasks)} dataset(s), {len(arms)} arm(s), "
        f"{n_fits} total fits)"
    )
    print(f"Arms: {', '.join(arms)}")
    print(f"Models: {list(args.models)} | Seeds: {list(args.seeds)}")
    if args.stage == "selection":
        print(
            f"Selection families ({len(blp_summary.SELECTION_FAMILIES)}): "
            f"{', '.join(sorted(blp_summary.SELECTION_FAMILIES))}"
        )
    elif args.stage == "confirm":
        print(
            f"Confirmation families ({len(blp_summary.CONFIRMATION_FAMILIES)}):"
            f" {', '.join(sorted(blp_summary.CONFIRMATION_FAMILIES))}"
        )
    pipe = _make_fake_pipeline(d_model=16)
    rng = np.random.default_rng(953)
    sample = [rng.normal(size=(48, 2)) for _ in range(4)]
    specs = [parse_arm(a) for a in arms if a != "stats"]
    feats = extract_bolt_features(
        sample, specs, n_channels=2, pipeline=pipe, batch_size=2
    )
    for spec in specs:
        arr = feats[spec.name]
        if not np.isfinite(arr).all():
            raise RuntimeError(f"non-finite output in dry-run for {spec.name}")
        print(f"  [ok] {spec.name:16s} shape={arr.shape}")


def _parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--stage",
        choices=("selection", "confirm", "regression"),
        default="selection",
    )
    p.add_argument("--winner", default=None)
    p.add_argument("--arms", nargs="+", default=None)
    p.add_argument("--no-auto-interaction", action="store_true")
    p.add_argument("--out", type=pathlib.Path, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-retry-errors", action="store_true")
    p.add_argument("--summarize", nargs="+", type=pathlib.Path, default=None)
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument(
        "--param", action="append", type=_common.parse_param, default=[]
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--candidate-columns", type=int, default=32)
    p.add_argument("--n-train", type=int, default=1000)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--plasticc-n-train", type=int, default=2000)
    p.add_argument("--plasticc-n-test", type=int, default=1000)
    p.add_argument("--fev-n-train", type=int, default=512)
    p.add_argument("--context-length", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="auto")
    p.add_argument("--gpu-memory-gb", type=float, default=14.0)
    p.add_argument("--data-home", default=None)
    p.add_argument("--download-weights", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for dry-run, benchmark execution, and summarization."""
    args = _parser().parse_args(argv)
    if args.models is None:
        args.models = (
            ["tabpfn:v3.5", "tabicl:v2"]
            if args.stage == "confirm"
            else ["tabpfn:v3.5"]
        )
    if args.summarize is not None:
        summary = blp_summary.summarize(
            args.summarize, winner=args.winner, seeds=args.seeds
        )
        print(blp_summary.format_summary(summary))
        return
    if args.dry_run:
        _dry_run(args)
        return
    if args.out is None:
        raise SystemExit("--out is required unless --dry-run or --summarize")
    if args.out.exists() and not args.resume:
        raise SystemExit(
            f"{args.out} already exists; pass --resume or pick a new --out."
        )
    tasks = _resolve_stage_datasets(args.stage)
    arms = _resolve_stage_arms(args.stage, args.winner, args.arms)
    backends = [s.partition(":")[0] for s in args.models]
    params = _common.collect_params(args.param, backends)
    _common.check_time_networks(
        [BOLT_MODEL_NAME],
        check_weights=True,
        download_weights=args.download_weights,
    )
    _common.check_backends(
        args.models,
        params,
        task="regression" if args.stage == "regression" else "classification",
        check_weights=True,
        download_weights=args.download_weights,
    )
    _common.check_header(args.out, COLUMNS)
    _common.set_gpu_memory_limit(args.gpu_memory_gb)
    setup = _common.setup(*backends, root=ROOT)
    commit = setup["commit"].removesuffix("-dirty")
    dirty = setup["commit"].endswith("-dirty")
    cmp_settings = {
        "stage": args.stage,
        "arms": list(arms),
        "models": list(args.models),
        "seeds": list(args.seeds),
        "candidate_columns": args.candidate_columns,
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
        args.out, commit=commit, dirty=dirty, settings=cmp_settings
    )
    done, _ = _load_completed_keys(
        args.out, retry_errors=not args.no_retry_errors
    )
    start = _common.now()
    run_id = f"{start}-{uuid.uuid4().hex[:8]}"
    manifest: dict[str, Any] = {
        "run": run_id,
        "commit": commit,
        "dirty": dirty,
        "setup": setup,
        "comparison_settings": cmp_settings,
        "datasets": {},
        "started": start,
        "ended": None,
    }
    mpath = _common.manifest_path(args.out)
    _common.save_manifest(manifest, mpath)
    for suite, name in tasks:
        _run_dataset_arms(
            args.stage,
            suite,
            name,
            arms,
            args,
            params,
            args.out,
            done,
            manifest,
            mpath,
            run_id,
        )
    if (
        args.stage == "selection"
        and not args.no_auto_interaction
        and args.arms is None
    ):
        s1 = blp_summary.select_stage1_winner(
            pd.read_csv(args.out), seeds=args.seeds
        )
        inter = s1.get("recommended_interaction")
        if inter is not None:
            for suite, name in tasks:
                _run_dataset_arms(
                    args.stage,
                    suite,
                    name,
                    [inter],
                    args,
                    params,
                    args.out,
                    done,
                    manifest,
                    mpath,
                    run_id,
                )
    manifest["ended"] = _common.now()
    _common.save_manifest(manifest, mpath)


if __name__ == "__main__":
    main()
