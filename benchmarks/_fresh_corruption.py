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

import _common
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


def _is_continuous_column(series: pd.Series) -> bool:
    """Returns whether a column is float-typed with >2 distinct values."""
    if not pd.api.types.is_float_dtype(series.dtype):
        return False
    return int(series.dropna().nunique()) > 2


def _mask_table_column(
    series: pd.Series, mask: np.ndarray[Any, Any]
) -> pd.Series:
    """Masks selected entries of any table column dtype on a copy."""
    dt = series.dtype
    if isinstance(dt, pd.CategoricalDtype):
        out = series.copy()
        if bool(mask.any()):
            out.iloc[np.flatnonzero(mask)] = np.nan
        return out
    if pd.api.types.is_float_dtype(dt):
        arr = series.to_numpy(dtype=np.float64, copy=True)
        arr[mask] = np.nan
        return pd.Series(arr, index=series.index)
    if pd.api.types.is_integer_dtype(dt) or pd.api.types.is_bool_dtype(dt):
        arr = series.to_numpy(dtype=np.float64, copy=True)
        arr[mask] = np.nan
        return pd.Series(arr, index=series.index)
    if pd.api.types.is_datetime64_any_dtype(dt):
        out = series.copy()
        if bool(mask.any()):
            out.iloc[np.flatnonzero(mask)] = pd.NaT
        return out
    out_obj = series.astype(object).copy()
    if bool(mask.any()):
        out_obj.iloc[np.flatnonzero(mask)] = None
    return out_obj


def corrupt_query_frame(
    X_query: pd.DataFrame,
    modalities: Mapping[str, str],
    config: FreshCorruptionConfig,
    *,
    step_seed: int,
    table_stds: Mapping[str, float] | None = None,
    continuous_cols: frozenset[str] | set[str] | None = None,
) -> pd.DataFrame:
    """Applies fresh per-step corruptions to a copy of query rows."""
    out = X_query.copy()
    if not config.is_active() or out.empty:
        return out
    rng = np.random.default_rng(int(step_seed))
    item_cols = [col for col in out.columns if col in modalities]
    table_cols = [col for col in out.columns if col not in modalities]
    eff_continuous: frozenset[str] = (
        frozenset(str(c) for c in continuous_cols)
        if continuous_cols is not None
        else frozenset(
            str(col) for col in table_cols if _is_continuous_column(out[col])
        )
    )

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
            # Preserve at least one item if there are no table columns.
            if not table_cols and len(dropped) == len(present):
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

    for col in table_cols:
        if str(col) in eff_continuous:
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
        elif config.table_mask_rate > 0.0:
            mask = rng.random(n_rows) < config.table_mask_rate
            if bool(mask.any()):
                out[col] = _mask_table_column(out[col], mask)
    return out


def _analyze_table_columns(
    X_fit: pd.DataFrame, modalities: Mapping[str, str]
) -> tuple[dict[str, float], frozenset[str]]:
    stds: dict[str, float] = {}
    continuous: set[str] = set()
    for col in X_fit.columns:
        if col in modalities:
            continue
        if _is_continuous_column(X_fit[col]):
            col_s = str(col)
            continuous.add(col_s)
            arr = X_fit[col].to_numpy(dtype=np.float64)
            finite = arr[np.isfinite(arr)]
            if finite.size >= 2:
                val = float(np.std(finite))
                stds[col_s] = val if (math.isfinite(val) and val > 0.0) else 1.0
            else:
                stds[col_s] = 1.0
    return stds, frozenset(continuous)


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
            table_stds, continuous_cols = _analyze_table_columns(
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
                    continuous_cols=continuous_cols,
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


def _drop_column_missing(
    X: pd.DataFrame,
    col: Any,
    modalities: Mapping[str, str],
    *,
    seed: int,
) -> pd.DataFrame:
    """Returns a copy of ``X`` with one column set missing in every row."""
    if col in modalities:
        return remove_test_items(
            X, {str(col): modalities[str(col)]}, 1.0, seed=seed
        )
    out = X.copy()
    out[col] = _mask_table_column(out[col], np.ones(len(out), dtype=bool))
    return out


def _safe_spearman(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
    """Computes Spearman rank correlation, returning NaN on constant inputs."""
    if (
        len(a) < 2
        or len(a) != len(b)
        or not bool(np.all(np.isfinite(a)))
        or not bool(np.all(np.isfinite(b)))
        or float(np.ptp(a)) == 0.0
        or float(np.ptp(b)) == 0.0
    ):
        return math.nan
    return float(stats.spearmanr(a, b).statistic)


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
    """Compares permutation and missing-removal attributions across arms."""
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
    rho = _safe_spearman(v_clean, v_corr)

    # Per-column missing-removal CRPS delta (rate=1.0) with both fits frozen.
    base_crps_clean = float(_common.score(est_clean, X_sub, y_sub)["crps"])
    base_crps_corrupt = float(_common.score(est_corrupt, X_sub, y_sub)["crps"])
    per_column: list[dict[str, Any]] = []
    rem_clean_vals: list[float] = []
    rem_corr_vals: list[float] = []
    perm_clean_aligned: list[float] = []
    perm_corr_aligned: list[float] = []
    rem_item_flags: list[bool] = []
    for col_i, col in enumerate(X_sub.columns):
        X_miss = _drop_column_missing(
            X_sub, col, modalities, seed=int(seed) + col_i
        )
        delta_clean = (
            float(_common.score(est_clean, X_miss, y_sub)["crps"])
            - base_crps_clean
        )
        delta_corr = (
            float(_common.score(est_corrupt, X_miss, y_sub)["crps"])
            - base_crps_corrupt
        )
        p_clean = float(imp_clean[col]) if col in imp_clean.index else math.nan
        p_corr = float(imp_corr[col]) if col in imp_corr.index else math.nan
        is_item = col in modalities
        rem_clean_vals.append(delta_clean)
        rem_corr_vals.append(delta_corr)
        perm_clean_aligned.append(p_clean)
        perm_corr_aligned.append(p_corr)
        rem_item_flags.append(is_item)
        per_column.append(
            {
                "column": str(col),
                "kind": "item" if is_item else "table",
                "modality": str(modalities[str(col)]) if is_item else "table",
                "removal_delta_crps_clean": delta_clean,
                "removal_delta_crps_corrupt": delta_corr,
                "perm_importance_clean": p_clean,
                "perm_importance_corrupt": p_corr,
            }
        )
    r_clean = np.asarray(rem_clean_vals, dtype=np.float64)
    r_corr = np.asarray(rem_corr_vals, dtype=np.float64)
    pa_clean = np.asarray(perm_clean_aligned, dtype=np.float64)
    pa_corr = np.asarray(perm_corr_aligned, dtype=np.float64)
    r_item = np.asarray(rem_item_flags, dtype=bool)
    r_tab = ~r_item
    rem_clean_item = (
        float(np.mean(r_clean[r_item])) if r_item.any() else math.nan
    )
    rem_corr_item = float(np.mean(r_corr[r_item])) if r_item.any() else math.nan
    rem_clean_tab = float(np.mean(r_clean[r_tab])) if r_tab.any() else math.nan
    rem_corr_tab = float(np.mean(r_corr[r_tab])) if r_tab.any() else math.nan
    rem_abs_clean = float(np.sum(np.abs(r_clean)))
    rem_abs_corr = float(np.sum(np.abs(r_corr)))
    rem_share_clean = (
        float(np.sum(np.abs(r_clean[r_item])) / rem_abs_clean)
        if rem_abs_clean > 0.0 and r_item.any()
        else math.nan
    )
    rem_share_corr = (
        float(np.sum(np.abs(r_corr[r_item])) / rem_abs_corr)
        if rem_abs_corr > 0.0 and r_item.any()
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
        "base_crps_clean": base_crps_clean,
        "base_crps_corrupt": base_crps_corrupt,
        "removal_mean_item_delta_clean": rem_clean_item,
        "removal_mean_item_delta_corrupt": rem_corr_item,
        "removal_mean_table_delta_clean": rem_clean_tab,
        "removal_mean_table_delta_corrupt": rem_corr_tab,
        "removal_item_share_clean": rem_share_clean,
        "removal_item_share_corrupt": rem_share_corr,
        "removal_spearman_rank_corr": _safe_spearman(r_clean, r_corr),
        "removal_vs_perm_spearman_clean": _safe_spearman(r_clean, pa_clean),
        "removal_vs_perm_spearman_corrupt": _safe_spearman(r_corr, pa_corr),
        "per_column": per_column,
    }
