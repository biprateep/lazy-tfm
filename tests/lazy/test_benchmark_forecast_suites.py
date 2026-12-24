# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Offline tests for ``benchmarks/forecast_suites.py`` and its summary."""

from __future__ import annotations

import importlib
import importlib.util
import pathlib
import re
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

from lazy.encoders import _base

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "benchmarks"


def _load_bench(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    """Loads ``forecast_suites`` and ``_forecast_suites_summary`` cleanly."""
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    for name in ("_forecast_suites_summary", "forecast_suites"):
        sys.modules.pop(name, None)
    spec_sum = importlib.util.spec_from_file_location(
        "_forecast_suites_summary",
        BENCHMARKS / "_forecast_suites_summary.py",
    )
    assert spec_sum is not None and spec_sum.loader is not None
    mod_sum = importlib.util.module_from_spec(spec_sum)
    sys.modules[spec_sum.name] = mod_sum
    spec_sum.loader.exec_module(mod_sum)

    spec = importlib.util.spec_from_file_location(
        "forecast_suites", BENCHMARKS / "forecast_suites.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod, mod_sum


@pytest.fixture(name="suite_mods")
def _suite_mods(monkeypatch: pytest.MonkeyPatch) -> Any:
    mod, mod_sum = _load_bench(monkeypatch)
    try:
        yield mod, mod_sum
    finally:
        sys.modules.pop("forecast_suites", None)
        sys.modules.pop("_forecast_suites_summary", None)


def test_canonical_source_counts_match_914_protocol(suite_mods: Any) -> None:
    bench, summary_mod = suite_mods
    cat = bench.CATALOG
    assert len(cat) == 124
    assert sum(1 for st in cat if st.suite == "gift_eval") == 97
    assert sum(1 for st in cat if st.suite == "chronos") == 27
    assert sum(1 for st in cat if st.term == "short") == 82
    assert sum(1 for st in cat if st.term == "medium") == 21
    assert sum(1 for st in cat if st.term == "long") == 21

    gift_src = {st.canonical_source for st in cat if st.suite == "gift_eval"}
    chron_src = {st.canonical_source for st in cat if st.suite == "chronos"}
    assert len(gift_src) == 19
    assert len(chron_src) == 18
    assert len(gift_src & chron_src) == 5
    assert len(gift_src | chron_src) == 32

    non_fev = (gift_src | chron_src) - summary_mod.FEV_OVERLAP_SOURCES
    assert len(non_fev) == 28

    clean_chronos_v1 = {
        st.canonical_source
        for st in cat
        if summary_mod.task_overlap_status(
            "pretrained:chronos-bolt-small",
            st.suite,
            st.task.source,
            st.canonical_source,
        )
        == "clean"
    }
    assert len(clean_chronos_v1) == 25


def test_networks_flag_has_no_default_and_rejects_tirex(
    suite_mods: Any, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bench, _ = suite_mods
    with pytest.raises(SystemExit):
        bench.main(["--out", str(tmp_path / "x.csv")])
    with pytest.raises(SystemExit):
        bench.main(
            [
                "--dry-run",
                "--networks",
                "tirex",
                "chronos-bolt-small",
            ]
        )
    bench.main(["--dry-run"])
    out = capsys.readouterr().out
    assert "Open arms pending" in out
    assert "82 tasks" in out
    n_files, n_bytes = bench._unique_suite_files(
        [st for st in bench.CATALOG if st.term == "short"]
    )
    assert n_files >= 80
    assert n_bytes > 1_000_000_000


class _WideFakeEncoder(_base.BaseEncoder):
    modality = "time"

    def __init__(self, width: int) -> None:
        self.width = width
        self.batch_size = 64
        self.cache = False

    def _width(self) -> int:
        return self.width

    def _encode(self, items: list[Any]) -> np.ndarray[Any, Any]:
        rng = np.random.default_rng(123 + self.width)
        return rng.standard_normal((len(items), self.width))


def test_stats_and_noise_never_truncated_while_networks_reduce(
    suite_mods: Any,
) -> None:
    pytest.importorskip("torch")
    bench, _ = suite_mods
    X_tr = pd.Series([np.arange(10, dtype=float) for _ in range(20)])
    X_te = pd.Series([np.arange(10, dtype=float) for _ in range(5)])
    make_stats = lambda: _WideFakeEncoder(15)  # noqa: E731
    make_net = lambda _net: _WideFakeEncoder(20)  # noqa: E731

    raw_s, _ = bench._encode_arm_features(
        "stats",
        X_tr,
        X_te,
        [0],
        n_columns=4,
        make_stats=make_stats,
        make_pretrained=make_net,
    )
    assert raw_s[0][0].shape[1] == 15

    raw_sn, _ = bench._encode_arm_features(
        "stats+noise",
        X_tr,
        X_te,
        [0],
        n_columns=4,
        make_stats=make_stats,
        make_pretrained=make_net,
    )
    assert raw_sn[0][0].shape[1] == 15 + bench.NOISE_DIM

    pca_s, _ = bench._encode_arm_features(
        "classical_statistics_pca120",
        X_tr,
        X_te,
        [0],
        n_columns=4,
        make_stats=make_stats,
        make_pretrained=make_net,
    )
    assert pca_s[0][0].shape[1] == 4

    pca_net, _ = bench._encode_arm_features(
        "pretrained:chronos-bolt-small",
        X_tr,
        X_te,
        [0],
        n_columns=4,
        make_stats=make_stats,
        make_pretrained=make_net,
    )
    assert pca_net[0][0].shape[1] == 4

    combo, _ = bench._encode_arm_features(
        "stats+chronos-bolt-small",
        X_tr,
        X_te,
        [0],
        n_columns=4,
        make_stats=make_stats,
        make_pretrained=make_net,
    )
    assert combo[0][0].shape[1] == 15 + 4


def test_smoke_resume_keep_last_row_and_summarize(
    suite_mods: Any, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("torch")
    bench, summary_mod = suite_mods
    csv_path = tmp_path / "smoke.csv"
    bench.main(["--smoke", "--out", str(csv_path), "--seeds", "0"])
    first = pd.read_csv(csv_path)
    assert not first.empty
    assert (first["status"] == "ok").all()
    assert set(first["suite"]) == {"gift_eval", "chronos"}

    # Refuses running over existing file without --resume.
    with pytest.raises(SystemExit):
        bench.main(["--smoke", "--out", str(csv_path), "--seeds", "0"])

    # Duplicate an existing row with a worse CRPS, then overwrite with a last
    # row to verify keep-last-row deduplication.
    last_row = first.iloc[[-1]].copy()
    bad_row = last_row.copy()
    bad_row["crps"] = 999.0
    pd.concat([bad_row, last_row], ignore_index=True).to_csv(
        csv_path, mode="a", header=False, index=False
    )
    bench.main(["--smoke", "--resume", "--out", str(csv_path), "--seeds", "0"])
    summary = summary_mod.summarize_csv(csv_path)
    assert summary["arms"]["stats+smoke-combo"]["verdict"] == (
        "descriptive_only"
    )
    bench.main(["--summarize", str(csv_path)])
    assert "forecast_suites summary" in capsys.readouterr().out


def test_multi_alone_networks_and_dry_run(
    suite_mods: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    bench, _ = suite_mods
    for bad_args in (
        ["--dry-run", "--networks", "chronos-bolt-small"],
        [
            "--dry-run",
            "--networks",
            "chronos-bolt-small",
            "chronos-2",
            "tirex",
        ],
        [
            "--dry-run",
            "--networks",
            "chronos-bolt-small",
            "chronos-2",
            "unknown-net",
        ],
        [
            "--dry-run",
            "--networks",
            "chronos-bolt-small",
            "chronos-2",
            "chronos-2",
        ],
        [
            "--dry-run",
            "--networks",
            "chronos-bolt-small",
            "chronos-t5-tiny",
        ],
    ):
        with pytest.raises(SystemExit):
            bench.main(bad_args)

    parsed = bench.validate_networks(
        ("chronos-bolt-small", "chronos-bolt-small", "chronos-2"),
        allow_missing=False,
    )
    arms = bench.resolve_arms(parsed)
    assert len(arms) == 9
    assert len(set(arms)) == 9
    assert arms[-3:] == (
        "stats+chronos-bolt-small",
        "pretrained:chronos-bolt-small",
        "pretrained:chronos-2",
    )

    bench.main(
        [
            "--dry-run",
            "--networks",
            "chronos-bolt-small",
            "chronos-bolt-small",
            "chronos-2",
        ]
    )
    out = capsys.readouterr().out
    assert "Open arms pending" not in out
    assert "Arms (9):" in out
    assert (
        "stats+chronos-bolt-small: 25 verified clean canonical source(s)" in out
    )
    assert (
        "pretrained:chronos-bolt-small: 25 verified clean canonical source(s)"
        in out
    )
    assert "pretrained:chronos-2: 16 verified clean canonical source(s)" in out


def _make_planted_frame(
    *,
    combo_gift_ratio: float = 0.95,
    combo_chronos_ratio: float = 0.95,
    alone_gift_ratio: float = 0.95,
    alone_chronos_ratio: float = 0.95,
    noise_ratio: float = 1.00,
    icl_ratio: float = 0.96,
    add_load_error: bool = False,
    drop_key: bool = False,
    oom_sources: int = 0,
    combo_net: str = "chronos-bolt-small",
    alone_net: str = "chronos-t5-small",
    extra_alone_nets: tuple[str, ...] = (),
    extra_alone_ratio: float = 0.94,
) -> pd.DataFrame:
    """Builds a 10-clean-source synthetic CSV covering both suites."""
    rows: list[dict[str, Any]] = []
    gift_sources = [f"g_src_{i}" for i in range(5)]
    chron_sources = [f"c_src_{i}" for i in range(5)]
    all_sources = [("gift_eval", s, "Energy") for s in gift_sources] + [
        ("chronos", s, "chronos") for s in chron_sources
    ]
    # Add 1 fev_overlap and 1 Chronos in-domain source that must be gated out.
    all_sources.append(("gift_eval", "ett1", "Energy"))
    all_sources.append(("gift_eval", "electricity", "Energy"))

    combo_arm = f"stats+{combo_net}"
    alone_arm = f"pretrained:{alone_net}"
    extra_arms = tuple(f"pretrained:{n}" for n in extra_alone_nets)
    arms = (
        "stats",
        "stats+noise",
        "pretrained:chronos-t5-tiny",
        combo_arm,
        alone_arm,
        *extra_arms,
    )
    for idx, (suite, raw_src, domain) in enumerate(all_sources):
        canon = "ett" if raw_src == "ett1" else raw_src
        is_oom = idx < oom_sources
        for backend in ("tabpfn", "tabicl"):
            for sd in (0, 1, 2):
                for arm in arms:
                    if (
                        drop_key
                        and idx == 0
                        and backend == "tabpfn"
                        and sd == 2
                        and arm == combo_arm
                    ):
                        continue
                    jitter = 1.0 + 0.005 * ((idx % 3) - 1)
                    if arm == "stats":
                        crps = 1.0
                    elif arm == "stats+noise":
                        crps = noise_ratio * jitter
                    elif arm == "pretrained:chronos-t5-tiny":
                        crps = 1.02 * jitter
                    elif arm == combo_arm:
                        base_r = (
                            combo_gift_ratio
                            if suite == "gift_eval"
                            else combo_chronos_ratio
                        )
                        crps = (
                            icl_ratio if backend == "tabicl" else base_r
                        ) * jitter
                    elif arm == alone_arm:
                        base_r = (
                            alone_gift_ratio
                            if suite == "gift_eval"
                            else alone_chronos_ratio
                        )
                        crps = (
                            icl_ratio if backend == "tabicl" else base_r
                        ) * jitter
                    else:
                        crps = (
                            icl_ratio
                            if backend == "tabicl"
                            else extra_alone_ratio
                        ) * jitter
                    status = "oom" if (is_oom and arm == combo_arm) else "ok"
                    rows.append(
                        {
                            "suite": suite,
                            "term": "short",
                            "domain": domain,
                            "dataset": f"{suite}/{raw_src}",
                            "source": raw_src,
                            "canonical_source": canon,
                            "n_targets": 1,
                            "is_multivariate": False,
                            "target": "y",
                            "arm": arm,
                            "backend": backend,
                            "version": "v1",
                            "params": "{}",
                            "seed": sd,
                            "scale": 1.0,
                            "status": status,
                            "crps": np.nan if status == "oom" else crps,
                            "error": "CUDA out of memory"
                            if status == "oom"
                            else "",
                        }
                    )
    if add_load_error:
        rows.append(
            {
                "suite": "gift_eval",
                "term": "short",
                "domain": "Energy",
                "dataset": "gift_eval/broken",
                "source": "broken",
                "canonical_source": "broken",
                "n_targets": 1,
                "is_multivariate": False,
                "target": "",
                "arm": "load_error",
                "backend": "tabpfn",
                "version": "v1",
                "params": "{}",
                "seed": 0,
                "scale": np.nan,
                "status": "error",
                "crps": np.nan,
                "error": "FileNotFoundError: missing",
            }
        )
    return pd.DataFrame(rows)


def test_decision_rule_reaches_all_four_branches(suite_mods: Any) -> None:
    _, s_mod = suite_mods

    # 1. Replicates
    rep = s_mod.summarize_results(_make_planted_frame(), n_boot=500)
    c_rep = rep["arms"]["stats+chronos-bolt-small"]
    assert c_rep["verdict"] == "replicates"
    assert not c_rep["blocks_default_change"]
    assert c_rep["n_clean_sources"] == 10

    # 2. Does not replicate (pooled Bonferroni CI wholly > 1.0)
    bad = s_mod.summarize_results(
        _make_planted_frame(combo_gift_ratio=1.08, combo_chronos_ratio=1.08),
        n_boot=500,
    )
    c_bad = bad["arms"]["stats+chronos-bolt-small"]
    assert c_bad["verdict"] == "does_not_replicate"
    assert c_bad["blocks_default_change"]

    # 3a. Mixed (suite-split: GIFT improves strongly, Chronos CI > 1.0 blocks)
    split = s_mod.summarize_results(
        _make_planted_frame(combo_gift_ratio=0.80, combo_chronos_ratio=1.08),
        n_boot=500,
    )
    c_split = split["arms"]["stats+chronos-bolt-small"]
    assert c_split["verdict"] == "mixed"
    assert c_split["blocks_default_change"]

    # 3b. Mixed (TabICL disagrees in sign)
    icl_dis = s_mod.summarize_results(
        _make_planted_frame(icl_ratio=1.05), n_boot=500
    )
    assert icl_dis["arms"]["stats+chronos-bolt-small"]["verdict"] == "mixed"
    assert not icl_dis["arms"]["stats+chronos-bolt-small"][
        "blocks_default_change"
    ]

    # 3c. Mixed (gain smaller than 1% threshold)
    small = s_mod.summarize_results(
        _make_planted_frame(combo_gift_ratio=0.996, combo_chronos_ratio=0.996),
        n_boot=500,
    )
    assert small["arms"]["stats+chronos-bolt-small"]["verdict"] == "mixed"

    # 3d. Mixed (fails to beat stats+noise control)
    ctrl_fail = s_mod.summarize_results(
        _make_planted_frame(noise_ratio=0.90), n_boot=500
    )
    assert ctrl_fail["arms"]["stats+chronos-bolt-small"]["verdict"] == "mixed"

    # 4a. Descriptive only (unverified network -> 0 verified clean sources)
    unver = s_mod.summarize_results(
        _make_planted_frame(combo_net="timesfm-2.5-200m"), n_boot=500
    )
    assert (
        unver["arms"]["stats+timesfm-2.5-200m"]["verdict"] == "descriptive_only"
    )

    # 4b. Descriptive only (load_error dataset present)
    le = s_mod.summarize_results(
        _make_planted_frame(add_load_error=True), n_boot=500
    )
    assert le["arms"]["stats+chronos-bolt-small"]["verdict"] == (
        "descriptive_only"
    )

    # 4c. Descriptive only (missing non-OOM key)
    miss = s_mod.summarize_results(
        _make_planted_frame(drop_key=True), n_boot=500
    )
    assert miss["arms"]["stats+chronos-bolt-small"]["verdict"] == (
        "descriptive_only"
    )

    # 4d. Descriptive only (>= 5% OOM-excluded clean sources)
    oom = s_mod.summarize_results(
        _make_planted_frame(oom_sources=1), n_boot=500
    )
    assert oom["arms"]["stats+chronos-bolt-small"]["verdict"] == (
        "descriptive_only"
    )


def test_combo_vs_alone_and_bonferroni_scaling(suite_mods: Any) -> None:
    _, s_mod = suite_mods

    # Default frame (combo != alone) leaves combo_vs_alone empty.
    default_sum = s_mod.summarize_results(_make_planted_frame(), n_boot=200)
    assert default_sum["combo_vs_alone"] == {}
    assert default_sum["bonferroni_alpha"] == pytest.approx(0.05 / 3)
    assert default_sum["arms"]["stats+chronos-bolt-small"]["vs_alone"] is None

    # Planted 3-open-arm frame where stats+bolt is worse than bolt alone.
    worse = s_mod.summarize_results(
        _make_planted_frame(
            combo_gift_ratio=1.02,
            combo_chronos_ratio=1.02,
            alone_gift_ratio=0.95,
            alone_chronos_ratio=0.95,
            alone_net="chronos-bolt-small",
            extra_alone_nets=("chronos-2",),
        ),
        n_boot=300,
    )
    assert len(worse["network_arms"]) == 4
    assert worse["bonferroni_alpha"] == pytest.approx(0.05 / 4)
    pair_w = worse["combo_vs_alone"]["chronos-bolt-small"]
    assert worse["arms"]["stats+chronos-bolt-small"]["vs_alone"] is pair_w
    assert pair_w["pooled"]["gmr"] == pytest.approx(1.02 / 0.95, rel=1e-6)
    assert pair_w["pooled"]["ci_low"] > 1.0
    assert pair_w["suites"]["gift_eval"]["gmr"] == pytest.approx(
        1.02 / 0.95, rel=1e-6
    )
    assert pair_w["suites"]["chronos"]["gmr"] == pytest.approx(
        1.02 / 0.95, rel=1e-6
    )
    assert pair_w["tabicl_pooled"] is not None
    assert pair_w["tabicl_pooled"]["gmr"] == pytest.approx(1.0, abs=1e-12)
    text = s_mod.format_summary(worse)
    assert "Combo vs alone" in text
    assert "chronos-bolt-small" in text

    # Planted frame where stats+bolt beats bolt alone.
    better = s_mod.summarize_results(
        _make_planted_frame(
            combo_gift_ratio=0.92,
            combo_chronos_ratio=0.92,
            alone_gift_ratio=0.98,
            alone_chronos_ratio=0.98,
            alone_net="chronos-bolt-small",
            extra_alone_nets=("chronos-2",),
        ),
        n_boot=300,
    )
    pair_b = better["combo_vs_alone"]["chronos-bolt-small"]
    assert pair_b["pooled"]["gmr"] == pytest.approx(0.92 / 0.98, rel=1e-6)
    assert pair_b["pooled"]["ci_high"] < 1.0


def test_smoke_three_open_network_arms(
    suite_mods: Any, tmp_path: pathlib.Path
) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("torch")
    bench, s_mod = suite_mods
    csv_path = tmp_path / "smoke_3open.csv"
    bench.main(
        [
            "--smoke",
            "--out",
            str(csv_path),
            "--seeds",
            "0",
            "--networks",
            "chronos-bolt-small",
            "chronos-bolt-small",
            "chronos-2",
        ]
    )
    df = pd.read_csv(csv_path)
    assert (df["status"] == "ok").all()
    assert len(set(df["arm"])) == 9
    assert {
        "stats+chronos-bolt-small",
        "pretrained:chronos-bolt-small",
        "pretrained:chronos-2",
    }.issubset(set(df["arm"]))
    summary = s_mod.summarize_csv(csv_path, n_boot=100)
    assert len(summary["network_arms"]) == 4
    assert summary["bonferroni_alpha"] == pytest.approx(0.05 / 4)
    assert "chronos-bolt-small" in summary["combo_vs_alone"]


def test_common_setup_records_full_40_hex_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    common: Any = importlib.import_module("_common")
    commit = common.setup(root=ROOT)["commit"]
    assert re.search(r"[0-9a-f]{40}", commit) is not None
