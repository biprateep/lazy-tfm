# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Paired statistical summarization for ``benchmarks/ordinal_unseen.py``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import pathlib
from typing import Any

import _common
import numpy as np
import pandas as pd

TREATMENTS: tuple[str, ...] = ("missing", "rank", "insert")
POSITION_KINDS: tuple[str, ...] = ("end", "interior")
GROUPS: tuple[str, ...] = (
    "regression",
    "cyclic",
    "synthetic_monotonic",
    "synthetic_ushaped",
    "classification",
)
KEY_COLUMNS: tuple[str, ...] = (
    "dataset",
    "group",
    "column",
    "held_out_level",
    "position_kind",
    "treatment",
    "backend",
    "version",
    "params",
    "seed",
)
SLOT_COLUMNS: tuple[str, ...] = (
    "dataset",
    "group",
    "column",
    "held_out_level",
    "position_kind",
    "backend",
    "version",
    "params",
    "seed",
)

MIN_REGRESSION_DATASETS = 5
MIN_CRPS_IMPROVEMENT = 0.05
MAX_COV90_DEGRADATION = 0.05
RANK_PREFERENCE_MARGIN = 0.02
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0


def _safe_log_ratio(num: float, den: float) -> float:
    """Returns ``log(num / den)`` when both are finite and positive."""
    if math.isfinite(num) and math.isfinite(den) and num > 0.0 and den > 0.0:
        return math.log(num / den)
    return float("nan")


def _mean_finite(values: Sequence[float]) -> float:
    """Returns the float64 mean over finite entries, or NaN if none exist."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")


def _as_float(value: Any) -> float:
    """Converts a cell value to float, returning NaN when missing."""
    if value is None or pd.isna(value):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _check_csv_consistency(df: pd.DataFrame, path: pathlib.Path) -> None:
    """Rejects duplicate keys and mixed train/test sizes inside one CSV."""
    missing = [col for col in KEY_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing key columns: {missing}")
    dupes = df.duplicated(subset=list(KEY_COLUMNS), keep=False)
    if dupes.any():
        count = int(dupes.sum())
        raise ValueError(f"{path} contains {count} duplicate key rows")
    ok_rows = df.loc[df["status"] == "ok"]
    if ok_rows.empty:
        return
    group_cols = ["dataset", "group", "backend", "version", "params"]
    for key, grp in ok_rows.groupby(group_cols, dropna=False):
        if (
            grp["n_train"].nunique(dropna=False) > 1
            or grp["n_test"].nunique(dropna=False) > 1
        ):
            raise ValueError(f"{path} mixes n_train/n_test for {key}")


def _collect_triples(
    df: pd.DataFrame,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, str]],
]:
    """Pairs ``(missing, rank, insert)`` rows on each experiment slot."""
    slots: dict[tuple[str, ...], dict[str, dict[str, Any]]] = {}
    for rec in df.to_dict(orient="records"):
        slot = tuple(str(rec[col]) for col in SLOT_COLUMNS)
        slots.setdefault(slot, {})[str(rec["treatment"])] = rec

    ok_triples: list[dict[str, Any]] = []
    unpaired: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []
    all_failed: list[dict[str, str]] = []

    for slot, sides in sorted(slots.items()):
        ds, grp, col, lvl, pos, bk, ver, par, sd = slot
        meta = {
            "dataset": ds,
            "group": grp,
            "column": col,
            "held_out_level": lvl,
            "position_kind": pos,
            "backend": bk,
            "version": ver,
            "params": par,
            "seed": sd,
        }
        missing_tr = [t for t in TREATMENTS if t not in sides]
        if missing_tr:
            unpaired.append(
                {**meta, "reason": f"missing treatments: {missing_tr}"}
            )
            continue
        statuses = {t: str(sides[t]["status"]) for t in TREATMENTS}
        if all(st == "excluded" for st in statuses.values()):
            excluded.append({**meta, "reason": str(sides["missing"]["error"])})
            continue
        if all(st == "error" for st in statuses.values()):
            all_failed.append(
                {
                    **meta,
                    "reason": "; ".join(
                        f"{t}={sides[t].get('error', '')}" for t in TREATMENTS
                    ),
                }
            )
            continue
        if not all(st == "ok" for st in statuses.values()):
            unpaired.append(
                {
                    **meta,
                    "reason": "; ".join(
                        f"{t}={statuses[t]}:{sides[t].get('error', '')}"
                        for t in TREATMENTS
                    ),
                }
            )
            continue
        if grp == "classification":
            bad = [
                t
                for t in TREATMENTS
                if not (
                    math.isfinite(_as_float(sides[t].get("log_loss")))
                    and _as_float(sides[t].get("log_loss")) > 0.0
                    and math.isfinite(_as_float(sides[t].get("brier")))
                    and _as_float(sides[t].get("brier")) > 0.0
                )
            ]
            if bad:
                unpaired.append(
                    {**meta, "reason": f"non-positive/non-finite metric: {bad}"}
                )
                continue
        else:
            bad = [
                t
                for t in TREATMENTS
                if not (
                    math.isfinite(_as_float(sides[t].get("crps")))
                    and _as_float(sides[t].get("crps")) > 0.0
                )
            ]
            if bad:
                unpaired.append(
                    {**meta, "reason": f"non-positive/non-finite crps: {bad}"}
                )
                continue
        ok_triples.append({**meta, "sides": sides})

    return ok_triples, unpaired, excluded, all_failed


def _aggregate_hierarchy(
    triples: Sequence[dict[str, Any]],
    value_fn: Any,
) -> tuple[dict[str, float], dict[str, float], float]:
    """Averages ``seeds -> levels -> backends -> datasets``.

    Args:
        triples: Paired ``(missing, rank, insert)`` records for one
            ``(group, position_kind)``.
        value_fn: Callable mapping one triple dict to a float value.

    Returns:
        ``(by_backend, by_dataset, overall_mean)`` where each key in
        ``by_backend`` is ``"backend:version"`` (with params suffix when
        non-empty) and each dataset receives equal weight in ``overall_mean``.
    """
    level_seed_vals: dict[tuple[str, str, str, str], list[float]] = {}
    for triple in triples:
        val = float(value_fn(triple))
        if not math.isfinite(val):
            continue
        ver = triple["version"]
        par = triple["params"]
        bk_id = f"{triple['backend']}:{ver}" if ver else triple["backend"]
        if par and par != "{}":
            bk_id = f"{bk_id}({par})"
        key = (
            triple["dataset"],
            triple["column"],
            triple["held_out_level"],
            bk_id,
        )
        level_seed_vals.setdefault(key, []).append(val)

    ds_bk_vals: dict[tuple[str, str], list[float]] = {}
    for (ds, _col, _lvl, bk_id), vals in sorted(level_seed_vals.items()):
        ds_bk_vals.setdefault((ds, bk_id), []).append(_mean_finite(vals))

    bk_ds_means: dict[str, list[float]] = {}
    ds_bk_means: dict[str, list[float]] = {}
    for (ds, bk_id), vals in sorted(ds_bk_vals.items()):
        mean_val = _mean_finite(vals)
        bk_ds_means.setdefault(bk_id, []).append(mean_val)
        ds_bk_means.setdefault(ds, []).append(mean_val)

    by_backend = {
        bk_id: _mean_finite(vals) for bk_id, vals in sorted(bk_ds_means.items())
    }
    by_dataset = {
        ds: _mean_finite(vals) for ds, vals in sorted(ds_bk_means.items())
    }
    overall = _mean_finite(list(by_dataset.values()))
    return by_backend, by_dataset, overall


def _summarize_regression_slice(
    triples: Sequence[dict[str, Any]],
    unpaired_count: int,
    *,
    is_primary: bool,
    min_datasets: int,
) -> dict[str, Any]:
    """Summarizes one ``(group, position_kind)`` regression slice."""
    cov90_by_tr: dict[str, float] = {}
    cov95_by_tr: dict[str, float] = {}
    for tr in TREATMENTS:
        _, _, cov90_by_tr[tr] = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _as_float(rec["sides"][t].get("cov90")),
        )
        _, _, cov95_by_tr[tr] = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _as_float(rec["sides"][t].get("cov95")),
        )

    datasets_seen = sorted({rec["dataset"] for rec in triples})
    candidates: dict[str, dict[str, Any]] = {}
    for tr in ("insert", "rank"):
        by_bk, by_ds, mean_log = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _safe_log_ratio(
                _as_float(rec["sides"][t].get("crps")),
                _as_float(rec["sides"]["missing"].get("crps")),
            ),
        )
        _, _, known_mean_log = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _safe_log_ratio(
                _as_float(rec["sides"][t].get("known_crps")),
                _as_float(rec["sides"]["missing"].get("known_crps")),
            ),
        )
        _, _, width_mean_log = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _safe_log_ratio(
                _as_float(rec["sides"][t].get("width90")),
                _as_float(rec["sides"]["missing"].get("width90")),
            ),
        )
        _, _, rmse_mean_log = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _safe_log_ratio(
                _as_float(rec["sides"][t].get("rmse")),
                _as_float(rec["sides"]["missing"].get("rmse")),
            ),
        )
        ds_vals = np.asarray(
            [by_ds[ds] for ds in sorted(by_ds)], dtype=np.float64
        )
        ci_lo, ci_hi = _common.paired_bootstrap_ci(
            ds_vals,
            n_boot=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        geom_ratio = (
            float(math.exp(mean_log))
            if math.isfinite(mean_log)
            else float("nan")
        )
        improvement = (
            1.0 - geom_ratio if math.isfinite(geom_ratio) else float("nan")
        )
        cov90_t = cov90_by_tr[tr]
        cov90_m = cov90_by_tr["missing"]
        cov90_deg = (
            abs(cov90_t - 0.90) - abs(cov90_m - 0.90)
            if math.isfinite(cov90_t) and math.isfinite(cov90_m)
            else float("nan")
        )
        no_backend_worse = bool(by_bk) and all(
            math.isfinite(v) and v <= 0.0 for v in by_bk.values()
        )
        ci_wholly_improves = math.isfinite(ci_hi) and ci_hi < 0.0
        cov90_ok = (
            math.isfinite(cov90_deg) and cov90_deg <= MAX_COV90_DEGRADATION
        )
        crps_ok = (
            math.isfinite(geom_ratio)
            and geom_ratio <= 1.0 - MIN_CRPS_IMPROVEMENT
        )
        passes = bool(
            crps_ok and ci_wholly_improves and no_backend_worse and cov90_ok
        )
        candidates[tr] = {
            "mean_log_ratio": mean_log,
            "geom_ratio": geom_ratio,
            "improvement": improvement,
            "ci_log_lo": ci_lo,
            "ci_log_hi": ci_hi,
            "by_backend": by_bk,
            "by_dataset": by_ds,
            "known_crps_geom_ratio": (
                float(math.exp(known_mean_log))
                if math.isfinite(known_mean_log)
                else float("nan")
            ),
            "width90_geom_ratio": (
                float(math.exp(width_mean_log))
                if math.isfinite(width_mean_log)
                else float("nan")
            ),
            "rmse_geom_ratio": (
                float(math.exp(rmse_mean_log))
                if math.isfinite(rmse_mean_log)
                else float("nan")
            ),
            "cov90": cov90_t,
            "cov95": cov95_by_tr[tr],
            "cov90_degradation": cov90_deg,
            "crps_ok": crps_ok,
            "ci_wholly_improves": ci_wholly_improves,
            "no_backend_worse": no_backend_worse,
            "cov90_ok": cov90_ok,
            "passes": passes,
        }

    result: dict[str, Any] = {
        "n_triples": len(triples),
        "n_datasets": len(datasets_seen),
        "datasets": datasets_seen,
        "unpaired_count": unpaired_count,
        "missing_cov90": cov90_by_tr["missing"],
        "missing_cov95": cov95_by_tr["missing"],
        "candidates": candidates,
    }
    if not is_primary:
        return result

    insufficient = len(datasets_seen) < min_datasets
    result["insufficient_datasets"] = insufficient
    if unpaired_count > 0:
        result["decision"] = "no_conclusion"
    elif insufficient:
        result["decision"] = "keep_missing"
    else:
        ins = candidates["insert"]
        rnk = candidates["rank"]
        if ins["passes"] and rnk["passes"]:
            if (ins["geom_ratio"] - rnk["geom_ratio"]) >= (
                RANK_PREFERENCE_MARGIN
            ):
                result["decision"] = "adopt_rank"
            else:
                result["decision"] = "adopt_insert"
        elif ins["passes"]:
            result["decision"] = "adopt_insert"
        elif rnk["passes"]:
            result["decision"] = "adopt_rank"
        else:
            result["decision"] = "keep_missing"
    return result


def _summarize_classification_slice(
    triples: Sequence[dict[str, Any]],
    unpaired_count: int,
) -> dict[str, Any]:
    """Summarizes one classification ``position_kind`` slice."""
    datasets_seen = sorted({rec["dataset"] for rec in triples})
    candidates: dict[str, dict[str, Any]] = {}
    for tr in ("insert", "rank"):
        by_bk_ll, by_ds_ll, mean_ll = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _safe_log_ratio(
                _as_float(rec["sides"][t].get("log_loss")),
                _as_float(rec["sides"]["missing"].get("log_loss")),
            ),
        )
        _, _, mean_br = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: _safe_log_ratio(
                _as_float(rec["sides"][t].get("brier")),
                _as_float(rec["sides"]["missing"].get("brier")),
            ),
        )
        _, _, mean_acc = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: (
                _as_float(rec["sides"][t].get("accuracy"))
                - _as_float(rec["sides"]["missing"].get("accuracy"))
            ),
        )
        _, _, mean_ece = _aggregate_hierarchy(
            triples,
            lambda rec, t=tr: (
                _as_float(rec["sides"][t].get("ece"))
                - _as_float(rec["sides"]["missing"].get("ece"))
            ),
        )
        ds_vals = np.asarray(
            [by_ds_ll[ds] for ds in sorted(by_ds_ll)], dtype=np.float64
        )
        ci_lo, ci_hi = _common.paired_bootstrap_ci(
            ds_vals,
            n_boot=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        candidates[tr] = {
            "log_loss_geom_ratio": (
                float(math.exp(mean_ll))
                if math.isfinite(mean_ll)
                else float("nan")
            ),
            "log_loss_ci_log_lo": ci_lo,
            "log_loss_ci_log_hi": ci_hi,
            "log_loss_by_backend": by_bk_ll,
            "log_loss_by_dataset": by_ds_ll,
            "brier_geom_ratio": (
                float(math.exp(mean_br))
                if math.isfinite(mean_br)
                else float("nan")
            ),
            "accuracy_diff": mean_acc,
            "ece_diff": mean_ece,
        }
    return {
        "n_triples": len(triples),
        "n_datasets": len(datasets_seen),
        "datasets": datasets_seen,
        "unpaired_count": unpaired_count,
        "candidates": candidates,
    }


def summarize(
    csv_path: pathlib.Path,
    *,
    min_datasets: int = MIN_REGRESSION_DATASETS,
    require_manifest: bool = False,
) -> dict[str, Any]:
    """Summarizes an ordinal unseen-level study CSV under the R2 rules.

    Args:
        csv_path: Path to the study results CSV.
        min_datasets: Minimum number of paired real regression datasets
            required before adopting a treatment.
        require_manifest: If ``True``, raises when the paired manifest file
            does not exist.

    Returns:
        Structured summary with separate ``primary`` decisions (for ``end``
        and ``interior`` on ``group == "regression"``) and separate
        diagnostic summaries for cyclic, synthetic, and classification groups.

    Raises:
        ValueError: If manifest checks fail, keys are duplicated, or
            train/test counts conflict within a group.
    """
    mpath = _common.manifest_path(csv_path)
    if require_manifest and not mpath.exists():
        raise ValueError(f"{csv_path} is missing required manifest {mpath}")
    if mpath.exists():
        _common.check_manifest_consistent(csv_path)
    df = pd.read_csv(csv_path)
    _check_csv_consistency(df, csv_path)
    ok_triples, unpaired, excluded, all_failed = _collect_triples(df)

    primary: dict[str, dict[str, Any]] = {}
    diagnostics: dict[str, dict[str, dict[str, Any]]] = {}
    for pos in POSITION_KINDS:
        reg_triples = [
            rec
            for rec in ok_triples
            if rec["group"] == "regression" and rec["position_kind"] == pos
        ]
        reg_unpaired = sum(
            1
            for rec in unpaired
            if rec["group"] == "regression" and rec["position_kind"] == pos
        )
        primary[pos] = _summarize_regression_slice(
            reg_triples,
            reg_unpaired,
            is_primary=True,
            min_datasets=min_datasets,
        )

    for grp in GROUPS:
        if grp == "regression":
            continue
        diagnostics[grp] = {}
        for pos in POSITION_KINDS:
            grp_triples = [
                rec
                for rec in ok_triples
                if rec["group"] == grp and rec["position_kind"] == pos
            ]
            grp_unpaired = sum(
                1
                for rec in unpaired
                if rec["group"] == grp and rec["position_kind"] == pos
            )
            if grp == "classification":
                diagnostics[grp][pos] = _summarize_classification_slice(
                    grp_triples, grp_unpaired
                )
            else:
                diagnostics[grp][pos] = _summarize_regression_slice(
                    grp_triples,
                    grp_unpaired,
                    is_primary=False,
                    min_datasets=min_datasets,
                )

    return {
        "csv": str(csv_path),
        "primary": primary,
        "diagnostics": diagnostics,
        "n_ok_triples": len(ok_triples),
        "unpaired": unpaired,
        "excluded": excluded,
        "all_failed": all_failed,
    }


def _fmt_ratio(value: float) -> str:
    """Formats a geometric ratio as ``x.xxx`` or ``nan``."""
    return f"{value:.4f}" if math.isfinite(value) else "nan"


def _fmt_pct(value: float) -> str:
    """Formats a fractional improvement as a signed percentage or ``nan``."""
    return f"{100.0 * value:+.2f}%" if math.isfinite(value) else "nan"


def format_summary(summary: Mapping[str, Any]) -> str:
    """Formats the structured summary dictionary as plain text."""
    lines: list[str] = [
        f"Ordinal unseen-level study summary: {summary['csv']}",
        (
            f"Paired triples: {summary['n_ok_triples']} | "
            f"unpaired: {len(summary['unpaired'])} | "
            f"excluded: {len(summary['excluded'])} | "
            f"all_failed: {len(summary['all_failed'])}"
        ),
    ]
    for pos in POSITION_KINDS:
        sec = summary["primary"][pos]
        suffix = (
            " (insufficient datasets)"
            if sec.get("insufficient_datasets")
            else ""
        )
        lines.append(
            f"\n[PRIMARY regression / {pos}] decision={sec['decision']}"
            f"{suffix} (n_datasets={sec['n_datasets']}, "
            f"n_triples={sec['n_triples']}, unpaired={sec['unpaired_count']}, "
            f"missing_cov90={sec['missing_cov90']:.3f})"
        )
        for tr in ("insert", "rank"):
            cand = sec["candidates"][tr]
            lines.append(
                f"  {tr:6s}: crps_ratio={_fmt_ratio(cand['geom_ratio'])} "
                f"({_fmt_pct(cand['improvement'])}) "
                f"95%CI_log=[{cand['ci_log_lo']:.4f}, {cand['ci_log_hi']:.4f}] "
                f"cov90={cand['cov90']:.3f} "
                f"deg={cand['cov90_degradation']:+.3f} "
                f"known_ratio={_fmt_ratio(cand['known_crps_geom_ratio'])} "
                f"flags(crps={cand['crps_ok']}, "
                f"ci={cand['ci_wholly_improves']}, "
                f"bk={cand['no_backend_worse']}, cov={cand['cov90_ok']}) "
                f"pass={cand['passes']}"
            )
    for grp in GROUPS:
        if grp == "regression":
            continue
        for pos in POSITION_KINDS:
            sec = summary["diagnostics"][grp][pos]
            if sec["n_triples"] == 0 and sec["unpaired_count"] == 0:
                continue
            lines.append(
                f"\n[DIAGNOSTIC {grp} / {pos}] "
                f"(n_datasets={sec['n_datasets']}, "
                f"n_triples={sec['n_triples']}, "
                f"unpaired={sec['unpaired_count']})"
            )
            for tr in ("insert", "rank"):
                cand = sec["candidates"][tr]
                if grp == "classification":
                    lines.append(
                        f"  {tr:6s}: "
                        f"ll_ratio={_fmt_ratio(cand['log_loss_geom_ratio'])} "
                        f"brier_ratio={_fmt_ratio(cand['brier_geom_ratio'])} "
                        f"acc_diff={cand['accuracy_diff']:+.4f} "
                        f"ece_diff={cand['ece_diff']:+.4f}"
                    )
                else:
                    lines.append(
                        f"  {tr:6s}: "
                        f"crps_ratio={_fmt_ratio(cand['geom_ratio'])} "
                        f"({_fmt_pct(cand['improvement'])}) "
                        f"cov90={cand['cov90']:.3f} "
                        f"known_ratio={_fmt_ratio(cand['known_crps_geom_ratio'])}"
                    )
    return "\n".join(lines)
