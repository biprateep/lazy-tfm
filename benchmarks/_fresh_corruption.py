# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Study-only fresh query corruption prototype for issue #574.

Lives strictly under ``benchmarks/`` with no public option in ``src/lazy/``.
At each adaptive-reducer training step, only the training queries (at most 256
rows) are freshly corrupted (item drops, text token dropout, image/series
masking and noise, and numeric table noise/masking) and re-encoded through the
frozen encoders with encoder caching temporarily disabled; the support rows
stay clean and bit-for-bit identical to the clean support.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
import dataclasses
import math
import os
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

import lazy
from lazy import augment
from lazy import interp
from lazy.encoders import _adaptive
from lazy.encoders import _base
from lazy.encoders import tabularizer as tabularizer_lib
from lazy.models import _differentiable as differentiable


@dataclasses.dataclass(frozen=True)
class FreshCorruptionConfig:
    """Per-step query corruption strengths for the #574 prototype."""

    item_drop_rate: float = 0.25
    image_mask_fraction: float = 0.25
    image_mask_patch: int = 16
    image_noise_scale: float = 0.1
    text_dropout_fraction: float = 0.2
    table_mask_rate: float = 0.1
    table_noise_scale: float = 0.1

    def is_active(self) -> bool:
        """Returns whether any corruption rate or noise scale is positive."""
        return any(
            float(v) > 0.0
            for v in (
                self.item_drop_rate,
                self.image_mask_fraction,
                self.image_noise_scale,
                self.text_dropout_fraction,
                self.table_mask_rate,
                self.table_noise_scale,
            )
        )

    @classmethod
    def none(cls) -> FreshCorruptionConfig:
        """Returns a zero-corruption config for parity checks."""
        return cls(
            item_drop_rate=0.0,
            image_mask_fraction=0.0,
            image_noise_scale=0.0,
            text_dropout_fraction=0.0,
            table_mask_rate=0.0,
            table_noise_scale=0.0,
        )


def _corrupt_image(item: Any, config: FreshCorruptionConfig, seed: int) -> Any:
    if isinstance(item, (str, os.PathLike)):
        with Image.open(item) as img:
            arr = np.asarray(img).copy()
    elif isinstance(item, Image.Image):
        arr = np.asarray(item).copy()
    else:
        arr = np.asarray(item).copy()
    was_uint8 = arr.dtype == np.uint8
    cur: Any = arr
    if config.image_mask_fraction > 0.0:
        mask = augment.Mask(
            fraction=config.image_mask_fraction,
            patch=config.image_mask_patch,
            random_state=seed,
            modality="image",
        )
        cur = mask.fit([cur]).transform([cur])[0]
    if config.image_noise_scale > 0.0:
        noise = augment.Noise(
            scale=config.image_noise_scale,
            relative=True,
            random_state=seed + 1,
        )
        cur = noise.fit([cur]).transform([cur])[0]
    out_arr = np.asarray(cur)
    if was_uint8 and out_arr.dtype != np.uint8:
        out_arr = np.clip(np.rint(out_arr), 0.0, 255.0).astype(np.uint8)
    return out_arr


def _corrupt_series(
    item: Any, modality: str, config: FreshCorruptionConfig, seed: int
) -> Any:
    cur: Any = np.asarray(item, dtype=np.float64).copy()
    if config.image_mask_fraction > 0.0:
        mask = augment.Mask(
            fraction=config.image_mask_fraction,
            patch=config.image_mask_patch,
            random_state=seed,
            modality=modality,
        )
        cur = mask.fit([cur]).transform([cur])[0]
    if config.image_noise_scale > 0.0:
        noise = augment.Noise(
            scale=config.image_noise_scale,
            relative=True,
            random_state=seed + 1,
        )
        cur = noise.fit([cur]).transform([cur])[0]
    return np.asarray(cur, dtype=np.float64)


def _corrupt_text(item: Any, config: FreshCorruptionConfig, seed: int) -> Any:
    if config.text_dropout_fraction <= 0.0:
        return item
    drop = augment.TokenDropout(
        fraction=config.text_dropout_fraction, random_state=seed
    )
    return drop.fit([item]).transform([item])[0]


def corrupt_query_frame(
    X_query: pd.DataFrame,
    modalities: Mapping[str, str],
    config: FreshCorruptionConfig,
    *,
    step_seed: int,
    table_stds: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Applies fresh per-step corruptions to a copy of query rows."""
    out = X_query.copy()
    if not config.is_active() or out.empty:
        return out
    rng = np.random.default_rng(int(step_seed))
    item_cols = [col for col in out.columns if col in modalities]
    scalar_cols = [
        col
        for col in out.columns
        if col not in modalities
        and pd.api.types.is_numeric_dtype(out[col].dtype)
        and not pd.api.types.is_bool_dtype(out[col].dtype)
    ]

    # Store corrupted item columns as object lists so None/arrays fit cleanly.
    col_vals: dict[str, list[Any]] = {
        col: out[col].tolist() for col in item_cols
    }
    n_rows = len(out)
    if item_cols and config.item_drop_rate > 0.0:
        for row_i in range(n_rows):
            present = [
                col
                for col in item_cols
                if not _base._is_missing(col_vals[col][row_i])  # noqa: SLF001
            ]
            if not present:
                continue
            dropped = [
                col
                for col in present
                if float(rng.random()) < config.item_drop_rate
            ]
            # Preserve at least one item if there are no numeric table columns.
            if not scalar_cols and len(dropped) == len(present):
                keep_col = present[int(rng.integers(len(present)))]
                dropped.remove(keep_col)
            for col in dropped:
                col_vals[col][row_i] = None

    for col_idx, col in enumerate(item_cols):
        mod = modalities[col]
        vals = col_vals[col]
        for row_i in range(n_rows):
            item = vals[row_i]
            if _base._is_missing(item):  # noqa: SLF001
                continue
            item_seed = int(
                np.random.SeedSequence(
                    [int(step_seed), col_idx, row_i]
                ).generate_state(1)[0]
                % 2**31
            )
            if mod == "text":
                vals[row_i] = _corrupt_text(item, config, item_seed)
            elif mod == "image":
                vals[row_i] = _corrupt_image(item, config, item_seed)
            elif mod in ("time", "spectrum"):
                vals[row_i] = _corrupt_series(item, mod, config, item_seed)
        out[col] = pd.Series(vals, index=out.index, dtype=object)

    for col in scalar_cols:
        arr = out[col].to_numpy(dtype=np.float64, copy=True)
        finite = np.isfinite(arr)
        if config.table_noise_scale > 0.0 and bool(finite.any()):
            if table_stds is not None and col in table_stds:
                std = float(table_stds[col])
            else:
                std = float(np.std(arr[finite]))
                if not math.isfinite(std) or std <= 0.0:
                    std = 1.0
            noise = rng.normal(
                0.0, config.table_noise_scale * std, size=arr.shape
            )
            arr[finite] = arr[finite] + noise[finite]
        if config.table_mask_rate > 0.0:
            mask = rng.random(arr.shape) < config.table_mask_rate
            arr[mask] = np.nan
        out[col] = arr
    return out


def _compute_table_stds(
    X_fit: pd.DataFrame, modalities: Mapping[str, str]
) -> dict[str, float]:
    stds: dict[str, float] = {}
    for col in X_fit.columns:
        if col in modalities:
            continue
        if pd.api.types.is_numeric_dtype(
            X_fit[col].dtype
        ) and not pd.api.types.is_bool_dtype(X_fit[col].dtype):
            arr = X_fit[col].to_numpy(dtype=np.float64)
            finite = arr[np.isfinite(arr)]
            if finite.size >= 2:
                val = float(np.std(finite))
                stds[str(col)] = (
                    val if (math.isfinite(val) and val > 0.0) else 1.0
                )
            else:
                stds[str(col)] = 1.0
    return stds


class CorruptingTabularizer(lazy.Tabularizer):
    """Study-only ``Tabularizer`` corrupting adaptive training queries."""

    def __init__(
        self,
        columns: Any = None,
        *,
        corruption: FreshCorruptionConfig | None = None,
        corruption_seed: int = 0,
        modalities: Mapping[str, str] | None = None,
        record_diagnostics: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(columns, **kwargs)
        self.corruption = corruption
        self.corruption_seed = corruption_seed
        self.modalities = modalities
        self.record_diagnostics = record_diagnostics

    @contextlib.contextmanager
    def _uncached_encoders(self) -> Any:
        saved_enc = {col: enc.cache for col, enc in self.encoders_.items()}
        stats_map = getattr(self, "statistics_", {})
        saved_stat = {col: enc.cache for col, enc in stats_map.items()}
        for enc in self.encoders_.values():
            enc.cache = False
        for enc in stats_map.values():
            enc.cache = False
        try:
            yield
        finally:
            for col, prev in saved_enc.items():
                self.encoders_[col].cache = prev
            for col, prev in saved_stat.items():
                stats_map[col].cache = prev

    def _fit_through(  # noqa: GS030 - matches Tabularizer._fit_through.
        self,
        X: Any,
        y: Any,
        later: Sequence[tuple[str, Any]],
        model: tuple[str, Any],
        params_for: Any,
    ) -> pd.DataFrame:
        if later:
            raise NotImplementedError(
                "CorruptingTabularizer supports no intermediate steps"
                " between Tabularizer and the model"
            )
        import torch  # noqa: PLC0415

        cfg = (
            FreshCorruptionConfig()
            if self.corruption is None
            else self.corruption
        )
        reducer = self._settings()
        if reducer is None:
            return super()._fit_through(X, y, later, model, params_for)
        _, estimator = model
        fill = np.nan if differentiable.reads_missing(estimator) else 0.0
        X_packed = self._packed(X)
        saved_ctx = self.__dict__.get("_context")
        saved_groups = self.__dict__.get("_fit_groups")
        saved_val = self.__dict__.get("_fit_validation")
        if saved_ctx is not None and saved_ctx[0] is X:
            clean_blocks, clean_rest = saved_ctx[1:]
        else:
            clean_blocks, clean_rest = self._encoded(X_packed)
        clean_others = self._others(clean_rest, every=True)
        inferred_mods: dict[str, str] = (
            dict(self.modalities)
            if self.modalities is not None
            else {
                str(col): str(getattr(enc, "modality", "text"))
                for col, enc in self.encoders_.items()
            }
        )
        outside = (
            self._map.table_passes
            and getattr(self._map, "table_positions", None) is None
            and not self._reads_table_whole()
        )
        items = list(dict.fromkeys(col for _, col in self._item_keys()))
        column_of = [items.index(col) for _, col in self._item_keys()]
        n_blocks = len(clean_blocks)
        owner = np.concatenate(
            [
                tabularizer_lib._owners(clean_blocks),  # noqa: SLF001
                np.full(clean_others.shape[1], n_blocks),
            ]
        )
        drops = len(items) > 1 and reducer.block_dropout > 0

        # Replay Tabularizer's exact torch generator seed for zero-corruption
        # parity when block_dropout > 0.
        y_norm: Any
        stratify: np.ndarray[Any, Any] | None = None
        if lazy._inputs.are_classes(y) or (  # noqa: SLF001
            hasattr(estimator, "_requested_task")
            and estimator._requested_task() == "classification"  # noqa: SLF001
        ):
            enc_y = lazy._inputs.encode_classes(y, len(X), warn=False)  # noqa: SLF001
            stratify = enc_y.codes
            y_norm = pd.Categorical.from_codes(
                enc_y.codes,
                categories=pd.Index(enc_y.classes),
                ordered=enc_y.ordered,
            )
        else:
            y_norm = np.asarray(y, dtype=np.float64)
        eff_val = (
            saved_val
            if (saved_ctx is not None and saved_ctx[0] is X)
            else self.validation
        )
        rng_copy = np.random.default_rng(reducer.random_state)
        reducer.resolve_split(
            X,
            y_norm,
            rng_copy,
            groups=(
                saved_groups
                if (saved_ctx is not None and saved_ctx[0] is X)
                else None
            ),
            stratify=stratify,
            validation=eff_val,
        )
        gen_copy = torch.Generator().manual_seed(
            int(rng_copy.integers(2**31 - 1))
        )

        self.support_clean_checks_: list[bool] = []
        self.corruption_steps_ = 0
        fit_moments_box: list[Any] = [None]
        training_box: list[Any] = [None]
        last_episode: list[
            tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]] | None
        ] = [None]
        orig_fit_moments = self._fit_moments
        orig_network = self._network
        orig_episode = _adaptive._episode  # noqa: SLF001
        orig_train = _adaptive.train
        orig_map_trainable = getattr(self._map, "trainable", None)

        def cap_fit_moments(*args: Any, **kwargs: Any) -> Any:
            res = orig_fit_moments(*args, **kwargs)
            fit_moments_box[0] = res
            return res

        def cap_network(*args: Any, **kwargs: Any) -> Any:
            net = orig_network(*args, **kwargs)
            orig_tr = net.trainable

            def cap_trainable() -> Any:
                tr_obj, w_obj = orig_tr()
                training_box[0] = tr_obj
                return tr_obj, w_obj

            net.trainable = cap_trainable  # type: ignore[method-assign]
            return net

        def cap_map_trainable() -> Any:
            assert orig_map_trainable is not None
            tr_obj, w_obj = orig_map_trainable()
            training_box[0] = tr_obj
            return tr_obj, w_obj

        def cap_episode(*args: Any, **kwargs: Any) -> Any:
            ep = orig_episode(*args, **kwargs)
            last_episode[0] = ep
            return ep

        def wrapped_train(
            red: Any,
            weights: Any,
            orig_features: Any,
            y_arr: Any,
            parts: Any,
            backend: Any,
            snapshot: Any,
            rng: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            fm = fit_moments_box[0]
            training = training_box[0]
            assert fm is not None and training is not None
            sup_pool = kwargs.get("support_pool")
            supports = (
                np.setdiff1d(np.arange(len(y_arr)), np.concatenate(parts[1:]))
                if sup_pool is None
                else sup_pool
            )
            fitting = np.union1d(supports, parts[1])
            table_stds = _compute_table_stds(
                X_packed.iloc[fitting], inferred_mods
            )
            clean_joined, clean_native = tabularizer_lib._standardized(  # noqa: SLF001
                [torch.as_tensor(b) for b in clean_blocks],
                torch.as_tensor(clean_others),
                *fm.standardization,
            )
            clean_raw_missing = (
                training.cell_missing(
                    [torch.as_tensor(b) for b in clean_blocks],
                    torch.as_tensor(clean_others),
                )
                if isinstance(training, tabularizer_lib._Network)  # noqa: SLF001
                else None
            )
            clean_kept = self._kept(clean_rest) if outside else None
            clean_passed = (
                None
                if clean_kept is None or not clean_kept.shape[1]
                else torch.as_tensor(
                    tabularizer_lib._numeric_values(  # noqa: SLF001
                        clean_kept, self._passing_table()
                    )
                )
            )

            def _apply_map(
                inputs: Any,
                absent: Any,
                raw_missing: Any,
                passed: Any,
            ) -> Any:
                cols = (
                    training(inputs, absent, fill, cell_missing=raw_missing)
                    if raw_missing is not None
                    else training(inputs, absent, fill)
                )
                if passed is not None:
                    cols = torch.cat([cols, passed.to(cols.dtype)], dim=1)
                return cols

            def wrapped_features(drop: bool, rows: Any) -> Any:
                ep = last_episode[0]
                if not drop or ep is None:
                    return orig_features(drop, rows)
                step_sup, step_q = ep
                n_sup = len(step_sup)
                if len(rows) != n_sup + len(step_q) or not (
                    np.array_equal(rows[:n_sup], step_sup)
                    and np.array_equal(rows[n_sup:], step_q)
                ):
                    return orig_features(drop, rows)

                step_idx = self.corruption_steps_
                self.corruption_steps_ += 1
                step_seed = int(
                    np.random.SeedSequence(
                        [int(self.corruption_seed), step_idx]
                    ).generate_state(1)[0]
                    % 2**31
                )
                X_q_raw = X_packed.iloc[step_q].reset_index(drop=True)
                X_q_corr = corrupt_query_frame(
                    X_q_raw,
                    inferred_mods,
                    cfg,
                    step_seed=step_seed,
                    table_stds=table_stds,
                )
                with torch.no_grad(), self._uncached_encoders():
                    q_blocks, q_rest = self._encoded(X_q_corr)
                q_others = self._others(q_rest, every=True)
                q_inputs, q_absent = tabularizer_lib._standardized(  # noqa: SLF001
                    [torch.as_tensor(b) for b in q_blocks],
                    torch.as_tensor(q_others),
                    *fm.standardization,
                )
                q_raw_missing = (
                    training.cell_missing(
                        [torch.as_tensor(b) for b in q_blocks],
                        torch.as_tensor(q_others),
                    )
                    if isinstance(training, tabularizer_lib._Network)  # noqa: SLF001
                    else None
                )
                q_kept = self._kept(q_rest) if outside else None
                q_passed = (
                    None
                    if q_kept is None or not q_kept.shape[1]
                    else torch.as_tensor(
                        tabularizer_lib._numeric_values(  # noqa: SLF001
                            q_kept, self._passing_table()
                        )
                    )
                )

                if cfg.is_active():
                    sup_cols = orig_features(False, step_sup)
                    if self.record_diagnostics:
                        ref_sup = orig_features(False, step_sup)
                        self.support_clean_checks_.append(
                            bool(
                                torch.allclose(
                                    sup_cols.detach(),
                                    ref_sup.detach(),
                                    rtol=0.0,
                                    atol=0.0,
                                    equal_nan=True,
                                )
                            )
                        )
                    training.train(True)
                    q_cols = _apply_map(
                        q_inputs, q_absent, q_raw_missing, q_passed
                    )
                    return torch.cat([sup_cols, q_cols], dim=0)

                # Zero-corruption parity mode: match stock 455-2 exactly.
                sup_inputs = clean_joined[step_sup]
                sup_absent = clean_native[step_sup]
                sup_raw_m = (
                    None
                    if clean_raw_missing is None
                    else clean_raw_missing[step_sup]
                )
                sup_pass = (
                    None if clean_passed is None else clean_passed[step_sup]
                )
                if drops:
                    draws = torch.rand(
                        (len(y_arr), len(items)), generator=gen_copy
                    )
                    s_drop = (draws[step_sup] < red.block_dropout)[:, column_of]
                    s_drop[(s_drop | sup_absent).all(dim=1)] = False
                    sup_absent = sup_absent | s_drop
                    s_never = torch.zeros((n_sup, 1), dtype=torch.bool)
                    s_gone = torch.cat([s_drop, s_never], dim=1)[:, owner]
                    sup_inputs = torch.where(s_gone, 0.0, sup_inputs)

                    q_drop = (draws[step_q] < red.block_dropout)[:, column_of]
                    q_drop[(q_drop | q_absent).all(dim=1)] = False
                    q_absent = q_absent | q_drop
                    q_never = torch.zeros((len(step_q), 1), dtype=torch.bool)
                    q_gone = torch.cat([q_drop, q_never], dim=1)[:, owner]
                    q_inputs = torch.where(q_gone, 0.0, q_inputs)

                training.train(True)
                sup_cols = _apply_map(
                    sup_inputs, sup_absent, sup_raw_m, sup_pass
                )
                q_cols = _apply_map(q_inputs, q_absent, q_raw_missing, q_passed)
                return torch.cat([sup_cols, q_cols], dim=0)

            return orig_train(
                red,
                weights,
                wrapped_features,
                y_arr,
                parts,
                backend,
                snapshot,
                rng,
                *args,
                **kwargs,
            )

        self._fit_moments = cap_fit_moments  # type: ignore[method-assign]
        self._network = cap_network  # type: ignore[method-assign]
        if orig_map_trainable is not None and _adaptive.is_module(
            reducer.network
        ):
            self._map.trainable = cap_map_trainable
        _adaptive._episode = cap_episode  # noqa: SLF001
        _adaptive.train = wrapped_train  # type: ignore[assignment]
        try:
            return super()._fit_through(X, y, later, model, params_for)
        finally:
            self._fit_moments = orig_fit_moments  # type: ignore[method-assign]
            self._network = orig_network  # type: ignore[method-assign]
            if orig_map_trainable is not None and hasattr(
                self._map, "trainable"
            ):
                self._map.trainable = orig_map_trainable
            _adaptive._episode = orig_episode  # noqa: SLF001
            _adaptive.train = orig_train


def remove_test_items(
    X_test: pd.DataFrame,
    modalities: Mapping[str, str],
    rate: float,
    *,
    seed: int,
) -> pd.DataFrame:
    """Deterministically removes ``rate`` of present items in each column."""
    out = X_test.copy()
    if rate <= 0.0:
        return out
    rng = np.random.default_rng(int(seed))
    for col in sorted(modalities):
        if col not in out.columns:
            continue
        vals = out[col].tolist()
        present = [
            i
            for i, v in enumerate(vals)
            if not _base._is_missing(v)  # noqa: SLF001
        ]
        n_drop = min(len(present), int(round(float(rate) * len(present))))
        if n_drop <= 0:
            continue
        chosen = rng.choice(present, size=n_drop, replace=False)
        for idx in chosen:
            vals[int(idx)] = None
        out[col] = pd.Series(vals, index=out.index, dtype=object)
    return out


def compare_removal_attributions(
    est_clean: Any,
    est_corrupt: Any,
    X_test: pd.DataFrame,
    y_test: Any,
    *,
    modalities: Mapping[str, str],
    seed: int,
    n_rows: int = 32,
    n_repeats: int = 5,
) -> dict[str, Any]:
    """Compares permutation removal attributions with and without corruption."""
    k = min(int(n_rows), len(X_test))
    X_sub = X_test.iloc[:k].reset_index(drop=True)
    y_sub = np.asarray(y_test[:k], dtype=np.float64)
    exp_clean = interp.explain(
        est_clean,
        X_sub,
        y_sub,
        method="permutation",
        n_repeats=int(n_repeats),
        random_state=int(seed),
    )
    exp_corr = interp.explain(
        est_corrupt,
        X_sub,
        y_sub,
        method="permutation",
        n_repeats=int(n_repeats),
        random_state=int(seed),
    )
    imp_clean = exp_clean.importance().iloc[:, 0]
    imp_corr = exp_corr.importance().iloc[:, 0]
    common_cols = [c for c in imp_clean.index if c in imp_corr.index]
    v_clean = np.asarray(
        [float(imp_clean[c]) for c in common_cols], dtype=np.float64
    )
    v_corr = np.asarray(
        [float(imp_corr[c]) for c in common_cols], dtype=np.float64
    )
    item_mask = np.array([c in modalities for c in common_cols], dtype=bool)
    table_mask = ~item_mask
    clean_item = (
        float(np.mean(v_clean[item_mask])) if item_mask.any() else math.nan
    )
    corr_item = (
        float(np.mean(v_corr[item_mask])) if item_mask.any() else math.nan
    )
    clean_tab = (
        float(np.mean(v_clean[table_mask])) if table_mask.any() else math.nan
    )
    corr_tab = (
        float(np.mean(v_corr[table_mask])) if table_mask.any() else math.nan
    )
    abs_clean = float(np.sum(np.abs(v_clean)))
    abs_corr = float(np.sum(np.abs(v_corr)))
    share_clean = (
        float(np.sum(np.abs(v_clean[item_mask])) / abs_clean)
        if abs_clean > 0.0 and item_mask.any()
        else math.nan
    )
    share_corr = (
        float(np.sum(np.abs(v_corr[item_mask])) / abs_corr)
        if abs_corr > 0.0 and item_mask.any()
        else math.nan
    )
    rho = (
        float(stats.spearmanr(v_clean, v_corr).statistic)
        if len(common_cols) >= 2
        else math.nan
    )
    return {
        "n_rows_explained": int(k),
        "mean_item_importance_clean": clean_item,
        "mean_item_importance_corrupt": corr_item,
        "mean_table_importance_clean": clean_tab,
        "mean_table_importance_corrupt": corr_tab,
        "item_share_clean": share_clean,
        "item_share_corrupt": share_corr,
        "spearman_rank_corr": rho,
    }
