# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""fev-bench multi-target forecasting benchmark for time encoders (P10-06).

Table mapping (how a ``fev-bench`` multi-target task becomes ``lazy``'s table):

* **One row:** One ``(entity_id, origin_index t0)`` forecasting window,
  evaluated separately for each target channel ``c``. Each target channel is
  fitted and scored as its own scalar regression so targets with different
  physical units are never mixed into one ``y`` column, while the multi-channel
  ``"series"`` item gives all channels to the encoder together.
* **Item series (``"series"``, modality ``"time"``):** 2-D ``float64`` array
  of shape ``(window_len, n_channels)`` containing all ``C`` target channels,
  ``P`` ``past_dynamic_columns``, and ``K`` ``known_dynamic_columns`` (in that
  column order) strictly at indices ``<= t0``, using the lookback window
  ``[max(0, t0 - context_length + 1) .. t0]`` (default ``context_length=512``).
* **Target ``y``:** Scalar ``target_c[t0 + H]`` at forecast horizon ``H``. Rows
  with non-finite ``y`` are dropped for that channel only.
* **Columns known at prediction time (``t0``):** ``static_columns`` (if any),
  ``entity_id`` (if more than one entity, as a categorical column with fixed
  categories), calendar features of ``timestamp[t0]`` and ``timestamp[t0 + H]``
  (hour, day-of-week, and day-of-year sin/cos plus elapsed days since the Unix
  epoch; or integer indices when timestamps are absent), and values of
  ``known_dynamic_columns`` at ``t0 + H`` only. Neither ``targets`` nor
  ``past_dynamic_columns`` at any index ``> t0``, nor ``known_dynamic_columns``
  at any index ``> t0 + H``, may enter any feature.
* **Chronological split:** Test origins are the last ``W`` (``num_windows``)
  rolling cutoffs per entity, spaced by step ``H`` (shrinking the step down
  toward ``1`` when a series is too short to fit ``W`` spaced windows while
  leaving training origins). Training origins strictly satisfy
  ``t_train + H <= min(t_test)`` per entity (and globally on timestamps when
  timestamps are present), so ``max(train_target_idx) <= min(test_origin_idx)``
  and no training target enters the test period.

Pre-committed comparison rule (stated before any benchmark result exists):

* **Primary score:** Native CRPS (:func:`lazy.metrics.crps`, lower is better),
  scaled per ``(task, target_channel)`` by the strictly causal training-history
  seasonal-naive MAE ``mean(|y_t - y_{t - s}|)`` (falling back to training MAD
  ``1.4826 * median(|y - median(y)|)``, then training IQR ``Q75 - Q25``, when
  the seasonal difference is zero or the training history is shorter than
  ``s + 1``). Within each task, ``scaled_crps`` is averaged across scored
  target channels so the **unit of comparison is the task** (``N = 35`` tasks,
  equal weight per task regardless of channel count or physical units).
  Unscaled scores are never averaged across different units. Results are
  summarized as the **CRPS skill score** against the ``classical_statistics``
  reference arm:
  ``skill(task, arm) = 1 - task_scaled_crps(task, arm) /
  task_scaled_crps(task, classical_statistics)``
  (higher is better; ``> 0`` beats ``classical_statistics``).
* **Secondary scores:** ``scaled_crps``, ``crps``, ``cde_loss``, ``nll``,
  ``rmse``, ``scaled_rmse``, ``fit_seconds``, ``score_seconds``,
  ``peak_rss_mib``, ``peak_gpu_mib``, and ``peak_gpu_reserved_mib``.
* **Uncertainty:** 10,000-resample paired bootstrap 95% percentile CI over
  tasks, computed by ``--summarize <csv>``.
* **Default-change criterion:** Promote a pretrained network to default
  multi-channel ``"time"`` encoder only if its mean per-task CRPS skill gain
  over the current default (``pretrained:chronos-t5-tiny``) and over
  ``classical_statistics`` has a 95% paired bootstrap CI strictly ``> 0``, wins
  on ``> 50%`` of tasks, and fits within GPU memory and runtime budgets.

Metadata snapshot provenance: 35 multi-target tasks from
``autogluon/fev@fd7e21d`` backed by 31 unique configs in
``autogluon/fev_datasets@d3e7e720f4158eab03ebcb021f1cce779cd92acc``
(50,267,995 bytes / 50.27 MB / 47.94 MiB total unique download).

Usage examples::

    python benchmarks/fev_bench.py --dry-run
    python benchmarks/fev_bench.py --synthetic --out /tmp/fev_synth.csv
    python benchmarks/fev_bench.py --summarize /tmp/fev_synth.csv
    python benchmarks/fev_bench.py --datasets ETT_1W --out fev_results.csv
"""

import argparse
from collections.abc import Callable, Sequence
import dataclasses
import datetime
import hashlib
import importlib
import importlib.machinery
import json
import os
import pathlib
import sys
import tempfile
import time
import traceback
import types
from typing import Any
import uuid
import warnings

import _common
import numpy as np
import pandas as pd

import lazy
from lazy import encoders
from lazy import time as lazy_time

ROOT = pathlib.Path(__file__).resolve().parent.parent
"""Repository checkout root, recorded in the manifest."""

FEV_REPO = "autogluon/fev"
FEV_COMMIT = "fd7e21d"
FEV_DATASETS_REPO = "autogluon/fev_datasets"
FEV_DATASETS_REVISION = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"

CLASSICAL_ARMS: dict[str, str] = {
    "classical_statistics": "time_statistics",
    "classical_power_spectrum": "time_power_spectrum",
    "classical_cross_channel": "time_cross_channel",
}
"""Classical time encoder arms mapped to their registered encoder names."""

PRETRAINED_NETWORKS: tuple[str, ...] = tuple(
    sorted(lazy_time.Pretrained.recipes)
)
"""Every pinned pretrained time-series network registered in ``lazy``."""

if "t0-gamma" not in PRETRAINED_NETWORKS:
    raise RuntimeError(
        "expected 't0-gamma' in lazy.time.Pretrained.recipes; "
        f"found {PRETRAINED_NETWORKS}"
    )

DEFAULT_ARMS: tuple[str, ...] = (
    "tabular",
    *CLASSICAL_ARMS,
    *(f"pretrained:{net}" for net in PRETRAINED_NETWORKS),
)
"""Default benchmark arms: tabular, 3 classical, and all pretrained recipes."""

REFERENCE_ARM = "classical_statistics"
"""Reference arm for CRPS skill scores."""

BASELINE_ARM = "pretrained:chronos-t5-tiny"
"""Current default pretrained time encoder arm."""

SPLIT_DESCRIPTION = (
    "Per-entity chronological rolling cutoffs: test origins are the last "
    "num_windows cutoffs spaced by horizon (shrunk toward 1 if short); "
    "training origins satisfy t_train + horizon <= min(t_test) per entity "
    "and globally on timestamps when present. When --n-train caps training "
    "rows, evenly spaced origins ending at the latest causal origin are kept."
)
"""Description of the chronological split recorded in the manifest."""

COLUMNS: tuple[str, ...] = (
    "dataset",
    "dataset_config",
    "target",
    "target_index",
    "arm",
    "encoder",
    "model",
    "backend",
    "version",
    "params",
    "n_columns",
    "context_length",
    "horizon",
    "seasonality",
    "n_series",
    "n_channels",
    "n_targets_total",
    "n_targets_scored",
    "seed",
    "n_train",
    "n_test",
    "scale",
    "scale_method",
    "crps",
    "scaled_crps",
    "cde_loss",
    "nll",
    "rmse",
    "scaled_rmse",
    "fit_seconds",
    "score_seconds",
    "n_features",
    "peak_rss_mib",
    "peak_gpu_mib",
    "peak_gpu_reserved_mib",
    "run",
    "error",
)
"""CSV output schema, in column order."""

_RESUME_KEY_COLUMNS = ("dataset", "target", "arm", "backend", "seed")

_AUTO_BUDGET = object()

_CALENDAR_SUFFIXES = (
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "elapsed_days",
)


def _targets(count: int) -> tuple[str, ...]:
    """Returns ``('target_0', ..., f'target_{count - 1}')``."""
    return tuple(f"target_{idx}" for idx in range(count))


@dataclasses.dataclass(frozen=True)
class TaskSpec:
    """Offline metadata for one ``fev-bench`` multi-target forecasting task."""

    task_id: str
    dataset_config: str
    parquet_path: str
    download_bytes: int
    dataset_bytes: int
    n_series: int
    targets: tuple[str, ...]
    known_dynamic_columns: tuple[str, ...]
    past_dynamic_columns: tuple[str, ...]
    static_columns: tuple[str, ...]
    horizon: int
    num_windows: int
    seasonality: int
    eval_metric: str
    source_url: str

    @property
    def license(self) -> str:
        """Research-only disclaimer pointing to the upstream dataset source."""
        return (
            "other (research only; refer to upstream source: "
            f"{self.source_url})"
        )

    @property
    def series_columns(self) -> tuple[str, ...]:
        """Channel order inside each ``(window_len, n_channels)`` series."""
        return (
            *self.targets,
            *self.past_dynamic_columns,
            *self.known_dynamic_columns,
        )

    @property
    def n_channels(self) -> int:
        """Total channels in the multi-channel ``'series'`` item."""
        return len(self.series_columns)


_ETT_TARGETS = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")
_COVID_NEW_TARGETS = ("new_cases", "new_deaths", "new_admissions")
_COVID_CUM_TARGETS = (
    "cumulative_cases",
    "cumulative_deaths",
    "cumulative_admissions",
)
_COVID_NEW_PAST = (
    "new_vaccinated_1",
    "new_vaccinated_2",
    "new_vaccinated_3",
    "hospital_cases",
    "icu_ventilator_occupancy",
)
_COVID_CUM_PAST = (
    "cumulative_vaccinated_1",
    "cumulative_vaccinated_2",
    "cumulative_vaccinated_3",
    "hospital_cases",
    "icu_ventilator_occupancy",
)
_FRED_T3_TARGETS = ("PAYEMS", "CPIAUCSL", "FEDFUNDS")
_FRED_T3_PAST = ("PPICMM", "NONBORRES", "TOTRESNS", "M2REAL")
_FRED_T51_TARGETS = (
    "INDPRO",
    "IPFINAL",
    "IPCONGD",
    "IPDCONGD",
    "IPNCONGD",
    "IPBUSEQ",
    "IPMAT",
    "IPDMAT",
    "IPNMAT",
    "IPMANSICS",
    "CUMFNS",
    "UNRATE",
    "UEMPMEAN",
    "UEMPLT5",
    "UEMP5TO14",
    "UEMP15T26",
    "UEMP27OV",
    "PAYEMS",
    "USGOOD",
    "USCONS",
    "MANEMP",
    "DMANEMP",
    "NDMANEMP",
    "SRVPRD",
    "USTPU",
    "USTRADE",
    "USFIRE",
    "USGOVT",
    "AWHMAN",
    "HOUST",
    "PERMIT",
    "BUSINVx",
    "M2REAL",
    "TOTRESNS",
    "NONBORRES",
    "S&P 500",
    "FEDFUNDS",
    "TB3MS",
    "TB6MS",
    "GS1",
    "GS5",
    "GS10",
    "AAA",
    "BAA",
    "EXUSUKx",
    "PPICMM",
    "CPIAUCSL",
    "CPIMEDSL",
    "UMCSENTx",
    "INVEST",
    "VIXCLSx",
)

_URL_UCI_AIR = "https://archive.ics.uci.edu/dataset/360/air+quality"
_URL_ETT = "https://github.com/zhouhaoyi/ETDataset"
_URL_GIFTEVAL = "https://huggingface.co/datasets/Salesforce/GiftEval"
_URL_UK_COVID = (
    "https://www.kaggle.com/datasets/happyadam73/"
    "uk-covid19-dashboard-data-sqlite-compressed"
)
_URL_BOOM = "https://huggingface.co/datasets/Datadog/BOOM"
_URL_FRED = (
    "https://www.stlouisfed.org/research/economists/mccracken/fred-databases"
)
_URL_GVAR = "https://data.mendeley.com/datasets/kfp5fhgkvf/1"

TASKS: tuple[TaskSpec, ...] = (
    TaskSpec(
        task_id="uci_air_quality_1H",
        dataset_config="uci_air_quality_1H",
        parquet_path="uci_air_quality/1H/train-00000-of-00001.parquet",
        download_bytes=287093,
        dataset_bytes=561481,
        n_series=1,
        targets=("CO(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)"),
        known_dynamic_columns=("T", "RH", "AH"),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=168,
        num_windows=20,
        seasonality=24,
        eval_metric="SQL",
        source_url=_URL_UCI_AIR,
    ),
    TaskSpec(
        task_id="uci_air_quality_1D",
        dataset_config="uci_air_quality_1D",
        parquet_path="uci_air_quality/1D/train-00000-of-00001.parquet",
        download_bytes=34684,
        dataset_bytes=23401,
        n_series=1,
        targets=("CO(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)"),
        known_dynamic_columns=("T", "RH", "AH"),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=28,
        num_windows=11,
        seasonality=7,
        eval_metric="SQL",
        source_url=_URL_UCI_AIR,
    ),
    TaskSpec(
        task_id="ETT_1W",
        dataset_config="ETT_1W",
        parquet_path="ETT/1W/train-00000-of-00001.parquet",
        download_bytes=13243,
        dataset_bytes=7498,
        n_series=2,
        targets=_ETT_TARGETS,
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=13,
        num_windows=5,
        seasonality=1,
        eval_metric="SQL",
        source_url=_URL_ETT,
    ),
    TaskSpec(
        task_id="ETT_1D",
        dataset_config="ETT_1D",
        parquet_path="ETT/1D/train-00000-of-00001.parquet",
        download_bytes=63138,
        dataset_bytes=52210,
        n_series=2,
        targets=_ETT_TARGETS,
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=28,
        num_windows=20,
        seasonality=7,
        eval_metric="SQL",
        source_url=_URL_ETT,
    ),
    TaskSpec(
        task_id="ETT_1H",
        dataset_config="ETT_1H",
        parquet_path="ETT/1H/train-00000-of-00001.parquet",
        download_bytes=531145,
        dataset_bytes=1254322,
        n_series=2,
        targets=_ETT_TARGETS,
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=168,
        num_windows=20,
        seasonality=24,
        eval_metric="SQL",
        source_url=_URL_ETT,
    ),
    TaskSpec(
        task_id="ETT_15T",
        dataset_config="ETT_15T",
        parquet_path="ETT/15T/train-00000-of-00001.parquet",
        download_bytes=1964373,
        dataset_bytes=5017042,
        n_series=2,
        targets=_ETT_TARGETS,
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=96,
        num_windows=20,
        seasonality=96,
        eval_metric="SQL",
        source_url=_URL_ETT,
    ),
    TaskSpec(
        task_id="jena_weather_10T",
        dataset_config="jena_weather_10T",
        parquet_path="jena_weather/10T/train-00000-of-00001.parquet",
        download_bytes=2342073,
        dataset_bytes=4848866,
        n_series=1,
        targets=_targets(21),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=144,
        num_windows=20,
        seasonality=144,
        eval_metric="SQL",
        source_url=_URL_GIFTEVAL,
    ),
    TaskSpec(
        task_id="jena_weather_1D",
        dataset_config="jena_weather_1D",
        parquet_path="jena_weather/1D/train-00000-of-00001.parquet",
        download_bytes=53472,
        dataset_bytes=33770,
        n_series=1,
        targets=_targets(21),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=28,
        num_windows=11,
        seasonality=1,
        eval_metric="SQL",
        source_url=_URL_GIFTEVAL,
    ),
    TaskSpec(
        task_id="jena_weather_1H",
        dataset_config="jena_weather_1H",
        parquet_path="jena_weather/1H/train-00000-of-00001.parquet",
        download_bytes=765995,
        dataset_bytes=808226,
        n_series=1,
        targets=_targets(21),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=24,
        num_windows=20,
        seasonality=24,
        eval_metric="SQL",
        source_url=_URL_GIFTEVAL,
    ),
    TaskSpec(
        task_id="bizitobs_l2c_1H",
        dataset_config="bizitobs_l2c_1H",
        parquet_path="bizitobs_l2c/1H/train-00000-of-00001.parquet",
        download_bytes=60364,
        dataset_bytes=95943,
        n_series=1,
        targets=_targets(7),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=24,
        num_windows=20,
        seasonality=24,
        eval_metric="SQL",
        source_url=_URL_GIFTEVAL,
    ),
    TaskSpec(
        task_id="bizitobs_l2c_5T",
        dataset_config="bizitobs_l2c_5T",
        parquet_path="bizitobs_l2c/5T/train-00000-of-00001.parquet",
        download_bytes=339869,
        dataset_bytes=1150887,
        n_series=1,
        targets=_targets(7),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=288,
        num_windows=20,
        seasonality=288,
        eval_metric="SQL",
        source_url=_URL_GIFTEVAL,
    ),
    TaskSpec(
        task_id="uk_covid_nation_1D__new",
        dataset_config="uk_covid_nation_1D",
        parquet_path="uk_covid_nation/1D/train-00000-of-00001.parquet",
        download_bytes=143361,
        dataset_bytes=188708,
        n_series=4,
        targets=_COVID_NEW_TARGETS,
        known_dynamic_columns=(),
        past_dynamic_columns=_COVID_NEW_PAST,
        static_columns=(),
        horizon=28,
        num_windows=20,
        seasonality=7,
        eval_metric="SQL",
        source_url=_URL_UK_COVID,
    ),
    TaskSpec(
        task_id="uk_covid_nation_1D__cumulative",
        dataset_config="uk_covid_nation_1D",
        parquet_path="uk_covid_nation/1D/train-00000-of-00001.parquet",
        download_bytes=143361,
        dataset_bytes=188708,
        n_series=4,
        targets=_COVID_CUM_TARGETS,
        known_dynamic_columns=(),
        past_dynamic_columns=_COVID_CUM_PAST,
        static_columns=(),
        horizon=28,
        num_windows=20,
        seasonality=1,
        eval_metric="SQL",
        source_url=_URL_UK_COVID,
    ),
    TaskSpec(
        task_id="uk_covid_nation_1W__new",
        dataset_config="uk_covid_nation_1W",
        parquet_path="uk_covid_nation/1W/train-00000-of-00001.parquet",
        download_bytes=32714,
        dataset_bytes=27428,
        n_series=4,
        targets=_COVID_NEW_TARGETS,
        known_dynamic_columns=(),
        past_dynamic_columns=_COVID_NEW_PAST,
        static_columns=(),
        horizon=8,
        num_windows=4,
        seasonality=1,
        eval_metric="SQL",
        source_url=_URL_UK_COVID,
    ),
    TaskSpec(
        task_id="uk_covid_nation_1W__cumulative",
        dataset_config="uk_covid_nation_1W",
        parquet_path="uk_covid_nation/1W/train-00000-of-00001.parquet",
        download_bytes=32714,
        dataset_bytes=27428,
        n_series=4,
        targets=_COVID_CUM_TARGETS,
        known_dynamic_columns=(),
        past_dynamic_columns=_COVID_CUM_PAST,
        static_columns=(),
        horizon=8,
        num_windows=4,
        seasonality=1,
        eval_metric="SQL",
        source_url=_URL_UK_COVID,
    ),
    TaskSpec(
        task_id="boomlet_1062",
        dataset_config="boomlet_1062",
        parquet_path="boomlet/1062/train-00000-of-00001.parquet",
        download_bytes=591056,
        dataset_bytes=1507449,
        n_series=1,
        targets=_targets(21),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=288,
        num_windows=20,
        seasonality=288,
        eval_metric="SQL",
        source_url=_URL_BOOM,
    ),
    TaskSpec(
        task_id="boomlet_1209",
        dataset_config="boomlet_1209",
        parquet_path="boomlet/1209/train-00000-of-00001.parquet",
        download_bytes=736133,
        dataset_bytes=3604729,
        n_series=1,
        targets=_targets(53),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=288,
        num_windows=20,
        seasonality=288,
        eval_metric="SQL",
        source_url=_URL_BOOM,
    ),
    TaskSpec(
        task_id="boomlet_1225",
        dataset_config="boomlet_1225",
        parquet_path="boomlet/1225/train-00000-of-00001.parquet",
        download_bytes=4775569,
        dataset_bytes=3342569,
        n_series=1,
        targets=_targets(49),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=60,
        num_windows=20,
        seasonality=1440,
        eval_metric="SQL",
        source_url=_URL_BOOM,
    ),
    TaskSpec(
        task_id="boomlet_1230",
        dataset_config="boomlet_1230",
        parquet_path="boomlet/1230/train-00000-of-00001.parquet",
        download_bytes=2311388,
        dataset_bytes=1638529,
        n_series=1,
        targets=_targets(23),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=288,
        num_windows=20,
        seasonality=288,
        eval_metric="SQL",
        source_url=_URL_BOOM,
    ),
    TaskSpec(
        task_id="boomlet_1282",
        dataset_config="boomlet_1282",
        parquet_path="boomlet/1282/train-00000-of-00001.parquet",
        download_bytes=1385189,
        dataset_bytes=2425009,
        n_series=1,
        targets=_targets(35),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=60,
        num_windows=20,
        seasonality=1440,
        eval_metric="SQL",
        source_url=_URL_BOOM,
    ),
    TaskSpec(
        task_id="boomlet_1487",
        dataset_config="boomlet_1487",
        parquet_path="boomlet/1487/train-00000-of-00001.parquet",
        download_bytes=5251720,
        dataset_bytes=3670269,
        n_series=1,
        targets=_targets(54),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=288,
        num_windows=20,
        seasonality=288,
        eval_metric="SQL",
        source_url=_URL_BOOM,
    ),
    TaskSpec(
        task_id="boomlet_1631",
        dataset_config="boomlet_1631",
        parquet_path="boomlet/1631/train-00000-of-00001.parquet",
        download_bytes=2517230,
        dataset_bytes=1757981,
        n_series=1,
        targets=_targets(40),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=96,
        num_windows=20,
        seasonality=48,
        eval_metric="SQL",
        source_url=_URL_BOOM,
    ),
    TaskSpec(
        task_id="boomlet_1676",
        dataset_config="boomlet_1676",
        parquet_path="boomlet/1676/train-00000-of-00001.parquet",
        download_bytes=6130627,
        dataset_bytes=4269341,
        n_series=1,
        targets=_targets(100),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=96,
        num_windows=20,
        seasonality=48,
        eval_metric="SQL",
        source_url=_URL_BOOM,
    ),
    TaskSpec(
        task_id="boomlet_1855",
        dataset_config="boomlet_1855",
        parquet_path="boomlet/1855/train-00000-of-00001.parquet",
        download_bytes=1603654,
        dataset_bytes=1130141,
        n_series=1,
        targets=_targets(52),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=24,
        num_windows=20,
        seasonality=24,
        eval_metric="SQL",
        source_url=_URL_BOOM,
    ),
    TaskSpec(
        task_id="boomlet_1975",
        dataset_config="boomlet_1975",
        parquet_path="boomlet/1975/train-00000-of-00001.parquet",
        download_bytes=1974600,
        dataset_bytes=1611485,
        n_series=1,
        targets=_targets(75),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=24,
        num_windows=20,
        seasonality=24,
        eval_metric="SQL",
        source_url=_URL_BOOM,
    ),
    TaskSpec(
        task_id="boomlet_2187",
        dataset_config="boomlet_2187",
        parquet_path="boomlet/2187/train-00000-of-00001.parquet",
        download_bytes=3046324,
        dataset_bytes=2134685,
        n_series=1,
        targets=_targets(100),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=24,
        num_windows=20,
        seasonality=24,
        eval_metric="SQL",
        source_url=_URL_BOOM,
    ),
    TaskSpec(
        task_id="boomlet_285",
        dataset_config="boomlet_285",
        parquet_path="boomlet/285/train-00000-of-00001.parquet",
        download_bytes=2009678,
        dataset_bytes=5046608,
        n_series=1,
        targets=_targets(75),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=60,
        num_windows=20,
        seasonality=1440,
        eval_metric="SQL",
        source_url=_URL_BOOM,
    ),
    TaskSpec(
        task_id="boomlet_619",
        dataset_config="boomlet_619",
        parquet_path="boomlet/619/train-00000-of-00001.parquet",
        download_bytes=1288923,
        dataset_bytes=3539188,
        n_series=1,
        targets=_targets(52),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=60,
        num_windows=20,
        seasonality=1440,
        eval_metric="SQL",
        source_url=_URL_BOOM,
    ),
    TaskSpec(
        task_id="boomlet_772",
        dataset_config="boomlet_772",
        parquet_path="boomlet/772/train-00000-of-00001.parquet",
        download_bytes=6441908,
        dataset_bytes=4522288,
        n_series=1,
        targets=_targets(67),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=60,
        num_windows=20,
        seasonality=1440,
        eval_metric="SQL",
        source_url=_URL_BOOM,
    ),
    TaskSpec(
        task_id="boomlet_963",
        dataset_config="boomlet_963",
        parquet_path="boomlet/963/train-00000-of-00001.parquet",
        download_bytes=2429520,
        dataset_bytes=1966228,
        n_series=1,
        targets=_targets(28),
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=60,
        num_windows=20,
        seasonality=1440,
        eval_metric="SQL",
        source_url=_URL_BOOM,
    ),
    TaskSpec(
        task_id="fred_md_2025__t3",
        dataset_config="fred_md_2025",
        parquet_path="fred_md_2025/train-00000-of-00001.parquet",
        download_bytes=517814,
        dataset_bytes=409103,
        n_series=1,
        targets=_FRED_T3_TARGETS,
        known_dynamic_columns=(),
        past_dynamic_columns=_FRED_T3_PAST,
        static_columns=(),
        horizon=12,
        num_windows=20,
        seasonality=1,
        eval_metric="SQL",
        source_url=_URL_FRED,
    ),
    TaskSpec(
        task_id="fred_qd_2025__t3",
        dataset_config="fred_qd_2025",
        parquet_path="fred_qd_2025/train-00000-of-00001.parquet",
        download_bytes=446720,
        dataset_bytes=263811,
        n_series=1,
        targets=_FRED_T3_TARGETS,
        known_dynamic_columns=(),
        past_dynamic_columns=_FRED_T3_PAST,
        static_columns=(),
        horizon=8,
        num_windows=20,
        seasonality=1,
        eval_metric="SQL",
        source_url=_URL_FRED,
    ),
    TaskSpec(
        task_id="fred_md_2025__t51",
        dataset_config="fred_md_2025",
        parquet_path="fred_md_2025/train-00000-of-00001.parquet",
        download_bytes=517814,
        dataset_bytes=409103,
        n_series=1,
        targets=_FRED_T51_TARGETS,
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=12,
        num_windows=20,
        seasonality=1,
        eval_metric="SQL",
        source_url=_URL_FRED,
    ),
    TaskSpec(
        task_id="fred_qd_2025__t51",
        dataset_config="fred_qd_2025",
        parquet_path="fred_qd_2025/train-00000-of-00001.parquet",
        download_bytes=446720,
        dataset_bytes=263811,
        n_series=1,
        targets=_FRED_T51_TARGETS,
        known_dynamic_columns=(),
        past_dynamic_columns=(),
        static_columns=(),
        horizon=8,
        num_windows=20,
        seasonality=1,
        eval_metric="SQL",
        source_url=_URL_FRED,
    ),
    TaskSpec(
        task_id="gvar",
        dataset_config="gvar",
        parquet_path="gvar/train-00000-of-00001.parquet",
        download_bytes=178418,
        dataset_bytes=260043,
        n_series=33,
        targets=("y", "Dp", "eq", "ep", "r", "lr"),
        known_dynamic_columns=(),
        past_dynamic_columns=("poil", "pmat", "pmetal"),
        static_columns=(),
        horizon=8,
        num_windows=10,
        seasonality=4,
        eval_metric="SQL",
        source_url=_URL_GVAR,
    ),
)
"""All 35 multi-target ``fev-bench`` tasks from the pinned snapshot."""

TASKS_BY_ID: dict[str, TaskSpec] = {task.task_id: task for task in TASKS}
"""Lookup table from ``task_id`` to :class:`TaskSpec`."""

DEFAULT_SYNTHETIC_IDS: tuple[str, ...] = (
    "synthetic_multiscale_a",
    "synthetic_multiscale_b",
)
"""Default synthetic task names used by ``--synthetic``."""


@dataclasses.dataclass(frozen=True)
class EntitySeries:
    """One entity's regular multivariate time series.

    Attributes:
        entity_id: Identifier for the entity.
        timestamps: Regular datetime index of length ``T``, or ``None`` if
            timestamps are unavailable.
        values: Mapping from column name to 1-D ``float64`` array of shape
            ``(T,)``.
        static: Mapping from static column name to scalar value known at all
            prediction origins.
    """

    entity_id: str
    timestamps: pd.DatetimeIndex | None
    values: dict[str, np.ndarray]
    static: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class TaskTable:
    """Causal forecasting table shared across every arm of one task.

    Attributes:
        X_train: Training features containing ``"series"`` and tabular columns.
        X_test: Test features containing ``"series"`` and tabular columns.
        y_train: Mapping from target name to ``float64`` array of shape
            ``(n_train,)``.
        y_test: Mapping from target name to ``float64`` array of shape
            ``(n_test,)``.
        train_entity_idx: Entity index of each training row, shape
            ``(n_train,)``.
        train_origins: Origin index ``t0`` of each training row, shape
            ``(n_train,)``.
        train_target_idx: Target index ``t0 + H`` of each training row, shape
            ``(n_train,)``.
        test_entity_idx: Entity index of each test row, shape ``(n_test,)``.
        test_origins: Origin index ``t0`` of each test row, shape ``(n_test,)``.
        test_target_idx: Target index ``t0 + H`` of each test row, shape
            ``(n_test,)``.
        scales: Mapping from target name to ``(scale, method)`` computed
            strictly from causal training history.
        modalities: Item modality mapping (``{"series": "time"}``).
    """

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: dict[str, np.ndarray]
    y_test: dict[str, np.ndarray]
    train_entity_idx: np.ndarray
    train_origins: np.ndarray
    train_target_idx: np.ndarray
    test_entity_idx: np.ndarray
    test_origins: np.ndarray
    test_target_idx: np.ndarray
    scales: dict[str, tuple[float, str]]
    modalities: dict[str, str]


def unique_download_bytes(tasks: Sequence[TaskSpec]) -> tuple[int, int]:
    """Counts unique dataset configs and deduplicated parquet download bytes.

    Args:
        tasks: Selected task specifications.

    Returns:
        Tuple ``(n_unique_configs, total_bytes)``.

    Raises:
        ValueError: If two tasks share ``dataset_config`` with conflicting
            ``parquet_path`` or ``download_bytes``.
    """
    seen: dict[str, tuple[str, int]] = {}
    for task in tasks:
        entry = (task.parquet_path, task.download_bytes)
        if task.dataset_config in seen and seen[task.dataset_config] != entry:
            raise ValueError(
                f"conflicting metadata for dataset_config "
                f"{task.dataset_config!r}: {seen[task.dataset_config]} vs "
                f"{entry}"
            )
        seen[task.dataset_config] = entry
    return len(seen), sum(size for _, size in seen.values())


def format_dry_run(tasks: Sequence[TaskSpec]) -> str:
    """Formats the offline ``--dry-run`` table and deduplicated total size.

    Args:
        tasks: Task specifications to display.

    Returns:
        Multi-line human-readable table with zero network access.
    """
    headers = (
        "task_id",
        "dataset_config",
        "licence",
        "series_rows",
        "channels",
        "targets",
        "horizon",
        "windows",
        "download_size",
    )
    rows: list[tuple[str, ...]] = []
    for task in tasks:
        mb = task.download_bytes / 1e6
        rows.append(
            (
                task.task_id,
                task.dataset_config,
                task.license,
                str(task.n_series),
                str(task.n_channels),
                str(len(task.targets)),
                str(task.horizon),
                str(task.num_windows),
                f"{task.download_bytes:,} B ({mb:.2f} MB)",
            )
        )
    widths = [
        max(len(header), *(len(row[col]) for row in rows))
        if rows
        else len(header)
        for col, header in enumerate(headers)
    ]

    def fmt(cells: Sequence[str]) -> str:
        return "  ".join(
            cell.ljust(width) for cell, width in zip(cells, widths, strict=True)
        )

    n_unique, total_bytes = unique_download_bytes(tasks)
    total_mb = total_bytes / 1e6
    total_mib = total_bytes / 2**20
    lines = [
        f"fev-bench snapshot: {FEV_REPO}@{FEV_COMMIT} | "
        f"{FEV_DATASETS_REPO}@{FEV_DATASETS_REVISION}",
        fmt(headers),
        fmt(["-" * width for width in widths]),
        *(fmt(row) for row in rows),
        "",
        f"Tasks selected: {len(tasks)} | Unique dataset configs: {n_unique}",
        f"Total unique download size: {total_bytes:,} bytes / "
        f"{total_mb:.2f} MB / {total_mib:.2f} MiB",
    ]
    return "\n".join(lines)


def _offline() -> bool:
    """Returns whether ``HF_HUB_OFFLINE`` disables network access."""
    value = os.environ.get("HF_HUB_OFFLINE", "").strip().lower()
    return value in ("1", "true", "yes")


def _to_float64_series(values: Any) -> np.ndarray:
    """Converts a parquet sequence column entry to 1-D ``float64``."""
    return np.fromiter(
        (np.nan if item is None else float(item) for item in values),
        dtype=np.float64,
        count=len(values),
    )


def load_fev_task(
    task: TaskSpec, data_home: str | None = None
) -> list[EntitySeries]:
    """Loads one ``fev-bench`` task parquet from Hugging Face Hub or cache.

    Args:
        task: Task specification describing parquet path and column roles.
        data_home: Optional cache directory forwarded to ``hf_hub_download``.

    Returns:
        List of :class:`EntitySeries`, one per row in the parquet file.

    Raises:
        ValueError: If required columns are missing or series lengths disagree.
    """
    import huggingface_hub  # noqa: PLC0415 - lazy import keeps dry-run fast.
    import pyarrow.parquet as pq  # noqa: PLC0415

    local_path = huggingface_hub.hf_hub_download(
        repo_id=FEV_DATASETS_REPO,
        filename=task.parquet_path,
        repo_type="dataset",
        revision=FEV_DATASETS_REVISION,
        cache_dir=data_home,
        local_files_only=_offline(),
    )
    table = pq.read_table(local_path)
    required = set(task.series_columns) | set(task.static_columns)
    missing = sorted(required - set(table.column_names))
    if missing:
        raise ValueError(
            f"task {task.task_id!r} parquet {task.parquet_path!r} is missing "
            f"columns: {missing}"
        )
    has_id = "id" in table.column_names
    has_item_id = "item_id" in table.column_names
    has_ts = "timestamp" in table.column_names
    entities: list[EntitySeries] = []
    for idx, row in enumerate(table.to_pylist()):
        if has_id:
            entity_id = str(row["id"])
        elif has_item_id:
            entity_id = str(row["item_id"])
        else:
            entity_id = f"series_{idx}"
        values = {
            col: _to_float64_series(row[col]) for col in task.series_columns
        }
        lengths = {col: len(arr) for col, arr in values.items()}
        unique_lengths = set(lengths.values())
        if len(unique_lengths) != 1:
            raise ValueError(
                f"task {task.task_id!r} entity {entity_id!r} has mismatched "
                f"series lengths: {lengths}"
            )
        length = next(iter(unique_lengths))
        timestamps: pd.DatetimeIndex | None = None
        if has_ts and row["timestamp"] is not None:
            parsed = pd.DatetimeIndex(pd.to_datetime(row["timestamp"]))
            if len(parsed) != length:
                raise ValueError(
                    f"task {task.task_id!r} entity {entity_id!r} has "
                    f"{len(parsed)} timestamps for length {length}"
                )
            timestamps = parsed
        static = {col: row[col] for col in task.static_columns}
        entities.append(
            EntitySeries(
                entity_id=entity_id,
                timestamps=timestamps,
                values=values,
                static=static,
            )
        )
    if not entities:
        raise ValueError(f"task {task.task_id!r} contains no series rows")
    return entities


def make_synthetic_task(
    task_id: str,
    seed: int,
    *,
    length: int = 160,
    n_series: int = 2,
    horizon: int = 4,
    num_windows: int = 4,
    seasonality: int = 8,
    scales: tuple[float, ...] = (1.0, 100.0, 0.01),
) -> tuple[TaskSpec, list[EntitySeries]]:
    """Builds a deterministic multi-channel synthetic task for offline checks.

    Targets have deliberately different physical scales so unit-invariant
    scaling is exercised end to end, alongside past dynamic, known dynamic,
    and static covariates across multiple entities.

    Args:
        task_id: Identifier assigned to the synthetic task.
        seed: Random seed for reproducible series generation.
        length: Number of time steps ``T`` per entity.
        n_series: Number of entities.
        horizon: Forecast horizon ``H`` in steps.
        num_windows: Number of rolling test windows per entity.
        seasonality: Seasonal lag ``s`` in steps for scaling.
        scales: Per-target multiplicative physical scales.

    Returns:
        Pair ``(task_spec, entities)``.
    """
    rng = np.random.default_rng(seed)
    targets = tuple(f"target_{idx}" for idx in range(len(scales)))
    task = TaskSpec(
        task_id=task_id,
        dataset_config=task_id,
        parquet_path=f"synthetic/{task_id}.parquet",
        download_bytes=0,
        dataset_bytes=0,
        n_series=n_series,
        targets=targets,
        known_dynamic_columns=("known_driver",),
        past_dynamic_columns=("past_sensor",),
        static_columns=("site_factor",),
        horizon=horizon,
        num_windows=num_windows,
        seasonality=seasonality,
        eval_metric="SQL",
        source_url="synthetic://offline",
    )
    start = pd.Timestamp("2024-01-01 00:00:00")
    timestamps = pd.date_range(start=start, periods=length, freq="h")
    t = np.arange(length, dtype=np.float64)
    entities: list[EntitySeries] = []
    for entity_idx in range(n_series):
        site_factor = 1.0 + 0.35 * entity_idx
        phase = 0.5 * entity_idx
        known = np.sin(2.0 * np.pi * t / 24.0 + phase) + 0.2 * rng.normal(
            size=length
        )
        past = np.cos(2.0 * np.pi * t / max(seasonality, 2) + phase)
        past = past + 0.25 * rng.normal(size=length)
        values: dict[str, np.ndarray] = {}
        for ch_idx, (col, scale) in enumerate(
            zip(targets, scales, strict=True)
        ):
            freq = max(seasonality, 2) * (ch_idx + 1) / 2.0
            signal = (
                site_factor * np.sin(2.0 * np.pi * t / freq + phase)
                + 0.4 * known
                + 0.25 * past
                + 0.002 * t
                + 0.15 * rng.normal(size=length)
            )
            values[col] = (scale * signal).astype(np.float64)
        values["past_sensor"] = past.astype(np.float64)
        values["known_driver"] = known.astype(np.float64)
        entities.append(
            EntitySeries(
                entity_id=f"entity_{entity_idx}",
                timestamps=timestamps,
                values=values,
                static={"site_factor": float(site_factor)},
            )
        )
    return task, entities


def _entity_test_origins(
    length: int, horizon: int, num_windows: int
) -> np.ndarray:
    """Computes strictly causal rolling test origin indices for one series.

    Requires at least one valid training origin ``t_train >= 0`` with
    ``t_train + horizon <= test_origins[0]``, i.e. ``test_origins[0] >=
    horizon``.

    Args:
        length: Series length ``T``.
        horizon: Forecast horizon ``H``.
        num_windows: Desired number of rolling test origins ``W``.

    Returns:
        Sorted 1-D ``int64`` array of test origin indices.

    Raises:
        ValueError: If the series is too short for a causal split.
    """
    test_end = length - 1 - horizon
    if test_end < horizon:
        raise ValueError(
            f"series length {length} is too short for horizon {horizon} "
            f"(need at least {2 * horizon + 1})"
        )
    if num_windows <= 1:
        return np.array([test_end], dtype=np.int64)
    ideal_start = test_end - (num_windows - 1) * horizon
    if ideal_start >= horizon:
        return np.arange(ideal_start, test_end + 1, horizon, dtype=np.int64)
    span = test_end - horizon
    min_train = min(16, max(1, span // 2))
    earliest = min(test_end, horizon + min_train - 1)
    available = test_end - earliest + 1
    if available >= num_windows:
        step = max(1, (test_end - earliest) // (num_windows - 1))
        start = test_end - (num_windows - 1) * step
        return np.arange(start, test_end + 1, step, dtype=np.int64)
    return np.arange(earliest, test_end + 1, dtype=np.int64)


def _calendar_features(ts: pd.Timestamp, prefix: str) -> dict[str, float]:
    """Extracts deterministic sin/cos calendar features and elapsed days."""
    hour = float(ts.hour) + float(ts.minute) / 60.0 + float(ts.second) / 3600.0
    dow = float(ts.day_of_week)
    doy = float(ts.day_of_year) - 1.0
    epoch_days = (ts - pd.Timestamp(0)) / pd.Timedelta(days=1)
    return {
        f"{prefix}_hour_sin": float(np.sin(2.0 * np.pi * hour / 24.0)),
        f"{prefix}_hour_cos": float(np.cos(2.0 * np.pi * hour / 24.0)),
        f"{prefix}_dow_sin": float(np.sin(2.0 * np.pi * dow / 7.0)),
        f"{prefix}_dow_cos": float(np.cos(2.0 * np.pi * dow / 7.0)),
        f"{prefix}_doy_sin": float(np.sin(2.0 * np.pi * doy / 365.25)),
        f"{prefix}_doy_cos": float(np.cos(2.0 * np.pi * doy / 365.25)),
        f"{prefix}_elapsed_days": float(epoch_days),
    }


def _build_row(
    task: TaskSpec,
    entity: EntitySeries,
    t0: int,
    context_length: int,
    *,
    include_entity_id: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Builds the strictly causal series item and tabular features at ``t0``.

    Returns:
        Tuple ``(series, tabular_row)`` where ``series`` has shape
        ``(window_len, n_channels)`` and dtype ``float64``.
    """
    start = max(0, t0 - context_length + 1)
    stop = t0 + 1
    series = np.column_stack(
        [entity.values[col][start:stop] for col in task.series_columns]
    ).astype(np.float64, copy=True)
    target_idx = t0 + task.horizon
    row: dict[str, Any] = {}
    for col in task.static_columns:
        row[col] = entity.static[col]
    if include_entity_id:
        row["entity_id"] = entity.entity_id
    if entity.timestamps is not None:
        row |= _calendar_features(entity.timestamps[t0], "origin")
        row |= _calendar_features(entity.timestamps[target_idx], "target")
    else:
        row["origin_index"] = float(t0)
        row["target_index"] = float(target_idx)
    for col in task.known_dynamic_columns:
        row[f"known_target__{col}"] = float(entity.values[col][target_idx])
    return series, row


def _training_scale(
    histories: Sequence[np.ndarray], seasonality: int
) -> tuple[float, str]:
    """Computes strictly causal scale for one target channel.

    Uses seasonal-naive MAE ``mean(|y_t - y_{t - s}|)`` across entities'
    training histories, falling back to MAD (``1.4826 * median(|y - med|)``)
    and then IQR (``Q75 - Q25``) if seasonal differences are zero or too short.

    Args:
        histories: Per-entity 1-D ``float64`` training-only target histories.
        seasonality: Seasonal lag ``s`` (positive integer).

    Returns:
        Pair ``(scale, method)`` where ``method`` is one of
        ``"seasonal_naive"``, ``"mad"``, ``"iqr"``, or ``"unavailable"``.
    """
    lag = max(1, int(seasonality))
    diff_parts: list[np.ndarray] = []
    for history in histories:
        if len(history) > lag:
            diffs = np.abs(history[lag:] - history[:-lag])
            finite = diffs[np.isfinite(diffs)]
            if len(finite) > 0:
                diff_parts.append(finite)
    if diff_parts:
        mae = float(np.mean(np.concatenate(diff_parts)))
        if np.isfinite(mae) and mae > 0.0:
            return mae, "seasonal_naive"
    pooled_parts = [h[np.isfinite(h)] for h in histories]
    pooled = (
        np.concatenate(pooled_parts)
        if pooled_parts
        else np.empty(0, dtype=np.float64)
    )
    if len(pooled) > 0:
        median = float(np.median(pooled))
        mad = float(1.4826 * np.median(np.abs(pooled - median)))
        if np.isfinite(mad) and mad > 0.0:
            return mad, "mad"
        q25, q75 = np.quantile(pooled, [0.25, 0.75])
        iqr = float(q75 - q25)
        if np.isfinite(iqr) and iqr > 0.0:
            return iqr, "iqr"
    return float("nan"), "unavailable"


def _subsample_pairs(
    pairs: list[tuple[Any, int, int]], cap: int | None
) -> list[tuple[Any, int, int]]:
    """Deterministically keeps at most ``cap`` sorted candidate rows."""
    if cap is None or len(pairs) <= cap:
        return pairs
    if cap <= 0:
        raise ValueError(f"row cap must be positive or None, got {cap}")
    positions = np.linspace(0, len(pairs) - 1, cap, dtype=np.int64)
    return [pairs[int(pos)] for pos in positions]


def _assemble_frame(
    series_list: list[np.ndarray],
    tab_rows: list[dict[str, Any]],
    *,
    include_entity_id: bool,
    entity_categories: list[str],
    has_timestamps: bool,
    task: TaskSpec,
) -> pd.DataFrame:
    """Packs series items and tabular dicts into one aligned DataFrame."""
    columns: dict[str, Any] = {}
    if tab_rows:
        for key in tab_rows[0]:
            values = [row[key] for row in tab_rows]
            if include_entity_id and key == "entity_id":
                columns[key] = pd.Categorical(
                    values, categories=entity_categories
                )
            else:
                columns[key] = values
    else:
        for col in task.static_columns:
            columns[col] = []
        if include_entity_id:
            columns["entity_id"] = pd.Categorical(
                [], categories=entity_categories
            )
        if has_timestamps:
            for prefix in ("origin", "target"):
                for suffix in _CALENDAR_SUFFIXES:
                    columns[f"{prefix}_{suffix}"] = []
        else:
            columns["origin_index"] = []
            columns["target_index"] = []
        for col in task.known_dynamic_columns:
            columns[f"known_target__{col}"] = []
    frame = pd.DataFrame(columns)
    frame["series"] = pd.Series(series_list, index=frame.index, dtype=object)
    return frame


def build_task_table(
    task: TaskSpec,
    entities: Sequence[EntitySeries],
    *,
    context_length: int = 512,
    n_train: int | None = None,
    n_test: int | None = None,
) -> TaskTable:
    """Converts a ``fev-bench`` task into a strictly causal :class:`TaskTable`.

    Args:
        task: Task specification describing channels, horizon, and windows.
        entities: Loaded entity series belonging to ``task``.
        context_length: Maximum lookback length included in each ``"series"``.
        n_train: Optional cap on training rows (evenly spaced across causal
            training origins, ending at the latest causal origin).
        n_test: Optional cap on test rows (evenly spaced across test origins).

    Returns:
        Causal :class:`TaskTable` shared by all benchmark arms.

    Raises:
        ValueError: If parameters are invalid or no causal split exists.
    """
    if context_length <= 0:
        raise ValueError(
            f"context_length must be positive, got {context_length}"
        )
    if not entities:
        raise ValueError(f"task {task.task_id!r} has no entities")
    has_ts = all(entity.timestamps is not None for entity in entities)
    if any(entity.timestamps is not None for entity in entities) and not has_ts:
        raise ValueError(
            f"task {task.task_id!r} mixes entities with and without timestamps"
        )
    test_by_entity = [
        _entity_test_origins(
            len(entity.values[task.targets[0]]),
            task.horizon,
            task.num_windows,
        )
        for entity in entities
    ]
    global_cutoff_ts: pd.Timestamp | None = None
    if has_ts:
        global_cutoff_ts = min(
            entity.timestamps[int(origins[0])]  # type: ignore[index]
            for entity, origins in zip(entities, test_by_entity, strict=True)
        )
    train_candidates: list[tuple[Any, int, int]] = []
    test_candidates: list[tuple[Any, int, int]] = []
    history_limits: list[int] = []
    for entity_idx, (entity, test_origins) in enumerate(
        zip(entities, test_by_entity, strict=True)
    ):
        earliest_test = int(test_origins[0])
        max_train_origin = earliest_test - task.horizon
        if has_ts and global_cutoff_ts is not None:
            ts = entity.timestamps
            assert ts is not None
            ts_limit = int(ts.searchsorted(global_cutoff_ts, side="right") - 1)
            hist_limit = min(earliest_test, ts_limit)
            max_train_origin = min(max_train_origin, ts_limit - task.horizon)
        else:
            hist_limit = earliest_test
        history_limits.append(hist_limit)
        min_origin = 0
        if max_train_origin >= 2 * task.n_channels:
            min_origin = min(task.n_channels, max_train_origin // 2)
        for t0 in range(min_origin, max_train_origin + 1):
            sort_key: Any = (
                entity.timestamps[t0 + task.horizon]
                if has_ts and entity.timestamps is not None
                else t0 + task.horizon
            )
            train_candidates.append((sort_key, entity_idx, t0))
        for t0 in test_origins:
            t0_int = int(t0)
            sort_key = (
                entity.timestamps[t0_int]
                if has_ts and entity.timestamps is not None
                else t0_int
            )
            test_candidates.append((sort_key, entity_idx, t0_int))
    if not train_candidates:
        raise ValueError(
            f"task {task.task_id!r} has no causal training origins"
        )
    train_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    test_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    train_pairs = _subsample_pairs(train_candidates, n_train)
    test_pairs = _subsample_pairs(test_candidates, n_test)
    include_entity_id = len(entities) > 1
    entity_categories = [entity.entity_id for entity in entities]

    def build_split(
        pairs: list[tuple[Any, int, int]],
    ) -> tuple[
        pd.DataFrame,
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        series_list: list[np.ndarray] = []
        tab_rows: list[dict[str, Any]] = []
        e_idx = np.empty(len(pairs), dtype=np.int64)
        origins = np.empty(len(pairs), dtype=np.int64)
        target_idx = np.empty(len(pairs), dtype=np.int64)
        ys = {
            col: np.empty(len(pairs), dtype=np.float64) for col in task.targets
        }
        for row_idx, (_, entity_idx, t0) in enumerate(pairs):
            entity = entities[entity_idx]
            series, row = _build_row(
                task,
                entity,
                t0,
                context_length,
                include_entity_id=include_entity_id,
            )
            series_list.append(series)
            tab_rows.append(row)
            t_target = t0 + task.horizon
            e_idx[row_idx] = entity_idx
            origins[row_idx] = t0
            target_idx[row_idx] = t_target
            for col in task.targets:
                ys[col][row_idx] = entity.values[col][t_target]
        frame = _assemble_frame(
            series_list,
            tab_rows,
            include_entity_id=include_entity_id,
            entity_categories=entity_categories,
            has_timestamps=has_ts,
            task=task,
        )
        return frame, ys, e_idx, origins, target_idx

    X_train, y_train, tr_e, tr_o, tr_t = build_split(train_pairs)
    X_test, y_test, te_e, te_o, te_t = build_split(test_pairs)
    scales: dict[str, tuple[float, str]] = {}
    for col in task.targets:
        histories = [
            entity.values[col][: limit + 1]
            for entity, limit in zip(entities, history_limits, strict=True)
            if limit >= 0
        ]
        scales[col] = _training_scale(histories, task.seasonality)
    return TaskTable(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        train_entity_idx=tr_e,
        train_origins=tr_o,
        train_target_idx=tr_t,
        test_entity_idx=te_e,
        test_origins=te_o,
        test_target_idx=te_t,
        scales=scales,
        modalities={"series": "time"},
    )


def _poison_entities(
    task: TaskSpec,
    entities: Sequence[EntitySeries],
    origin_cutoff: int,
    sentinel: float,
) -> list[EntitySeries]:
    """Copies entities and poisons values strictly after causal cutoffs."""
    past_only = (*task.targets, *task.past_dynamic_columns)
    poisoned: list[EntitySeries] = []
    for entity in entities:
        new_values: dict[str, np.ndarray] = {}
        for col, arr in entity.values.items():
            copy = arr.copy()
            if col in past_only:
                cutoff = origin_cutoff + 1
            elif col in task.known_dynamic_columns:
                cutoff = origin_cutoff + task.horizon + 1
            else:
                cutoff = len(copy)
            if cutoff < len(copy):
                tail = copy[cutoff:]
                copy[cutoff:] = np.where(tail == sentinel, -sentinel, sentinel)
            new_values[col] = copy
        poisoned.append(
            EntitySeries(
                entity_id=entity.entity_id,
                timestamps=entity.timestamps,
                values=new_values,
                static=dict(entity.static),
            )
        )
    return poisoned


def _assert_row_equal(
    clean_frame: pd.DataFrame,
    poisoned_frame: pd.DataFrame,
    row_idx: int,
    context: str,
) -> None:
    """Asserts bit-for-bit equality of one row's series and tabular columns."""
    clean_series = clean_frame["series"].iloc[row_idx]
    poisoned_series = poisoned_frame["series"].iloc[row_idx]
    if clean_series.shape != poisoned_series.shape or not np.array_equal(
        clean_series, poisoned_series, equal_nan=True
    ):
        raise RuntimeError(
            f"future leakage detected in 'series' ({context}, row {row_idx})"
        )
    for col in clean_frame.columns:
        if col == "series":
            continue
        clean_val = clean_frame[col].iloc[row_idx]
        poisoned_val = poisoned_frame[col].iloc[row_idx]
        if isinstance(clean_val, (float, np.floating)) or isinstance(
            poisoned_val, (float, np.floating)
        ):
            equal = bool(
                np.array_equal(
                    np.asarray([clean_val], dtype=np.float64),
                    np.asarray([poisoned_val], dtype=np.float64),
                    equal_nan=True,
                )
            )
        else:
            equal = bool(clean_val == poisoned_val)
        if not equal:
            raise RuntimeError(
                f"future leakage detected in column {col!r} "
                f"({context}, row {row_idx}): {clean_val!r} != {poisoned_val!r}"
            )


def _check_split_causality(
    task: TaskSpec, entities: Sequence[EntitySeries], table: TaskTable
) -> None:
    """Verifies ``max(train_target_idx) <= min(test_origin_idx)``."""
    for entity_idx in np.unique(table.train_entity_idx):
        tr_mask = table.train_entity_idx == entity_idx
        te_mask = table.test_entity_idx == entity_idx
        if not np.any(te_mask):
            continue
        max_tr_target = int(np.max(table.train_target_idx[tr_mask]))
        min_te_origin = int(np.min(table.test_origins[te_mask]))
        if max_tr_target > min_te_origin:
            raise RuntimeError(
                f"chronological split leakage on {task.task_id!r} entity "
                f"{entities[int(entity_idx)].entity_id!r}: "
                f"max(train_target_idx)={max_tr_target} > "
                f"min(test_origin_idx)={min_te_origin}"
            )
    if all(entity.timestamps is not None for entity in entities):
        max_tr_ts = max(
            entities[int(e_idx)].timestamps[int(t_idx)]  # type: ignore[index]
            for e_idx, t_idx in zip(
                table.train_entity_idx, table.train_target_idx, strict=True
            )
        )
        min_te_ts = min(
            entities[int(e_idx)].timestamps[int(o_idx)]  # type: ignore[index]
            for e_idx, o_idx in zip(
                table.test_entity_idx, table.test_origins, strict=True
            )
        )
        if max_tr_ts > min_te_ts:
            raise RuntimeError(
                f"cross-entity timestamp leakage on {task.task_id!r}: "
                f"max(train_target_ts)={max_tr_ts} > "
                f"min(test_origin_ts)={min_te_ts}"
            )


def verify_no_future_leakage(
    task: TaskSpec,
    entities: Sequence[EntitySeries],
    *,
    context_length: int = 512,
    n_train: int | None = None,
    n_test: int | None = None,
    sentinel: float = 1e9,
    builder: Callable[..., TaskTable] = build_task_table,
) -> TaskTable:
    """Builds a task table and asserts zero future leakage on every feature.

    Perturbs all ``targets`` and ``past_dynamic_columns`` strictly after
    ``t0`` and all ``known_dynamic_columns`` strictly after ``t0 + H`` with
    ``sentinel``, rebuilds features, and asserts bit-for-bit equality of
    ``"series"`` and every tabular column, plus split index causality
    ``max(train_target_idx) <= min(test_origin_idx)``.

    Args:
        task: Task specification.
        entities: Loaded entity series.
        context_length: Lookback window passed to ``builder``.
        n_train: Training row cap passed to ``builder``.
        n_test: Test row cap passed to ``builder``.
        sentinel: Large value injected into future indices.
        builder: Table builder function (injectable in tests to assert faults
            are caught).

    Returns:
        The verified :class:`TaskTable`.

    Raises:
        RuntimeError: If any split or feature leakage is detected.
    """
    clean = builder(
        task,
        entities,
        context_length=context_length,
        n_train=n_train,
        n_test=n_test,
    )
    _check_split_causality(task, entities, clean)
    test_origins_unique = sorted({int(o) for o in clean.test_origins})
    train_origins_unique = sorted({int(o) for o in clean.train_origins})
    check_origins: list[tuple[str, int]] = [
        ("test", o) for o in test_origins_unique
    ]
    if len(train_origins_unique) <= 8:
        check_origins.extend(("train", o) for o in train_origins_unique)
    else:
        picks = np.unique(
            np.linspace(0, len(train_origins_unique) - 1, 4, dtype=np.int64)
        )
        check_origins.extend(
            ("train", train_origins_unique[int(pos)]) for pos in picks
        )
    for split_name, cutoff in check_origins:
        poisoned_entities = _poison_entities(task, entities, cutoff, sentinel)
        rebuilt = builder(
            task,
            poisoned_entities,
            context_length=context_length,
            n_train=n_train,
            n_test=n_test,
        )
        frame_clean = clean.X_test if split_name == "test" else clean.X_train
        frame_rebuilt = (
            rebuilt.X_test if split_name == "test" else rebuilt.X_train
        )
        origins = (
            clean.test_origins if split_name == "test" else clean.train_origins
        )
        matching = np.flatnonzero(origins == cutoff)
        for row_idx in matching:
            _assert_row_equal(
                frame_clean,
                frame_rebuilt,
                int(row_idx),
                f"{task.task_id}/{split_name}/t0={cutoff}",
            )
    if builder is build_task_table:
        include_entity_id = len(entities) > 1
        for split_name, frame, e_arr, o_arr in (
            (
                "train",
                clean.X_train,
                clean.train_entity_idx,
                clean.train_origins,
            ),
            ("test", clean.X_test, clean.test_entity_idx, clean.test_origins),
        ):
            for pos in range(len(frame)):
                entity = entities[int(e_arr[pos])]
                t0 = int(o_arr[pos])
                poisoned_entity = _poison_entities(
                    task, [entity], t0, sentinel
                )[0]
                series_p, tab_p = _build_row(
                    task,
                    poisoned_entity,
                    t0,
                    context_length,
                    include_entity_id=include_entity_id,
                )
                series_c = frame["series"].iloc[pos]
                if series_c.shape != series_p.shape or not np.array_equal(
                    series_c, series_p, equal_nan=True
                ):
                    raise RuntimeError(
                        f"future leakage detected in 'series' "
                        f"({task.task_id}/{split_name}/t0={t0}, row {pos})"
                    )
                for col, poisoned_val in tab_p.items():
                    clean_val = frame[col].iloc[pos]
                    if isinstance(
                        clean_val, (float, np.floating)
                    ) or isinstance(poisoned_val, (float, np.floating)):
                        equal = bool(
                            np.array_equal(
                                np.asarray([clean_val], dtype=np.float64),
                                np.asarray([poisoned_val], dtype=np.float64),
                                equal_nan=True,
                            )
                        )
                    else:
                        equal = bool(clean_val == poisoned_val)
                    if not equal:
                        raise RuntimeError(
                            f"future leakage detected in column {col!r} "
                            f"({task.task_id}/{split_name}/t0={t0}, "
                            f"row {pos})"
                        )
    return clean


def _make_encoder(
    arm: str, *, cache: bool | str | os.PathLike[str] = True
) -> tuple[encoders.BaseEncoder | None, str, str | None]:
    """Constructs the encoder for ``arm`` and returns ``(enc, name, model)``."""
    if arm == "tabular":
        return None, "none", None
    if arm in CLASSICAL_ARMS:
        registered = CLASSICAL_ARMS[arm]
        return lazy.encoders.get_encoder(registered), registered, None
    if arm.startswith("pretrained:"):
        network = arm.partition(":")[2]
        if network not in PRETRAINED_NETWORKS:
            raise ValueError(
                f"unknown pretrained network {network!r}; expected one of "
                f"{', '.join(PRETRAINED_NETWORKS)}"
            )
        return (
            lazy_time.Pretrained(model=network, cache=cache),
            f"time_pretrained:{network}",
            network,
        )
    raise ValueError(
        f"unknown arm {arm!r}; expected one of {', '.join(DEFAULT_ARMS)}"
    )


def _install_synthetic_fakes(
    monkeypatch: Any, weights_dir: pathlib.Path
) -> tuple[type[Any], bool]:
    """Installs test encoder fakes and returns ``(standin_cls, tirex_stub)``."""
    import torch  # noqa: PLC0415

    tests_lazy = str(ROOT / "tests" / "lazy")
    monkeypatch.syspath_prepend(tests_lazy)
    fake_encoders: Any = importlib.import_module("fakes.encoders")
    standins: Any = importlib.import_module("standins")

    tirex_stub = False
    if not fake_encoders.installed("tirex"):
        stub = types.ModuleType("tirex")
        stub.__spec__ = importlib.machinery.ModuleSpec("tirex", None)
        stub.models = types.SimpleNamespace(  # type: ignore[attr-defined]
            patcher=types.SimpleNamespace(PatchedTokenizer=lambda _: object())
        )
        stub.TiRexZero = types.SimpleNamespace(  # type: ignore[attr-defined]
            from_pretrained=None
        )
        monkeypatch.setitem(sys.modules, "tirex", stub)
        tirex_stub = True
    fake_encoders.install(monkeypatch, weights_dir)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return standins.HistogramStandIn, tirex_stub


def _build_model(
    model_spec: str,
    seed: int,
    params_by_backend: dict[str, dict[str, Any]],
    standin_cls: type[Any] | None,
) -> tuple[Any, str, str | None, str]:
    """Builds one unfitted regressor for ``model_spec``."""
    backend, _, version = model_spec.partition(":")
    if standin_cls is not None:
        model = standin_cls(n_estimators=2, device="cpu", random_state=seed)
        return model, "standin", "v0", "{}"
    params = {"random_state": seed, **params_by_backend.get(backend, {})}
    if version:
        params["version"] = version
    model = lazy.LazyModel(backend, **params)
    resolved_version = model.get_params().get("version")
    params_json = json.dumps(params_by_backend.get(backend, {}), sort_keys=True)
    return model, backend, resolved_version, params_json


def _run_one(
    *,
    arm: str,
    model_spec: str,
    seed: int,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    scale: float,
    n_columns: int | None,
    params_by_backend: dict[str, dict[str, Any]],
    standin_cls: type[Any] | None,
    encoder_cache: bool | str | os.PathLike[str],
) -> dict[str, Any]:
    """Fits and scores one ``(task, target, arm, backend, seed)`` row."""
    found: dict[str, Any] = {}
    try:
        valid_train = np.isfinite(y_train)
        valid_test = np.isfinite(y_test)
        X_tr = X_train.iloc[valid_train]
        y_tr = y_train[valid_train]
        X_te = X_test.iloc[valid_test]
        y_te = y_test[valid_test]
        found["n_train"] = len(y_tr)
        found["n_test"] = len(y_te)
        if len(y_tr) == 0 or len(y_te) == 0:
            raise ValueError(
                f"insufficient finite targets (n_train={len(y_tr)}, "
                f"n_test={len(y_te)})"
            )
        encoder, encoder_name, model_name = _make_encoder(
            arm, cache=encoder_cache
        )
        found["encoder"] = encoder_name
        found["model"] = model_name
        base_model, backend, version, params_json = _build_model(
            model_spec, seed, params_by_backend, standin_cls
        )
        found["backend"] = backend
        found["version"] = version
        found["params"] = params_json
        if arm == "tabular":
            pipeline: Any = base_model
            X_tr_use = X_tr.drop(columns=["series"])
            X_te_use = X_te.drop(columns=["series"])
        else:
            assert encoder is not None
            tabularizer = lazy.Tabularizer(
                {"series": encoder},
                n_columns=n_columns,
                random_state=seed,
            )
            pipeline = lazy.make_pipeline(tabularizer, base_model)
            X_tr_use = X_tr
            X_te_use = X_te
        start = time.perf_counter()
        pipeline.fit(X_tr_use, y_tr)
        fitted = time.perf_counter()
        scores = _common.score(pipeline, X_te_use, y_te)
        scored = time.perf_counter()
        estimator = getattr(pipeline, "_final_estimator", pipeline)
        valid_scale = np.isfinite(scale) and scale > 0.0
        found |= scores
        found["scaled_crps"] = (
            scores["crps"] / scale if valid_scale else float("nan")
        )
        found["scaled_rmse"] = (
            scores["rmse"] / scale if valid_scale else float("nan")
        )
        found["fit_seconds"] = fitted - start
        found["score_seconds"] = scored - fitted
        found["n_features"] = estimator.n_features_in_
    except Exception as error:  # noqa: BLE001 - record failure and continue.
        traceback.print_exc()
        found["error"] = _message(error)
    return found


def _load_completed_keys(
    out: pathlib.Path, *, retry_errors: bool
) -> set[tuple[str, str, str, str, int]]:
    """Reads resume keys already saved in ``out``."""
    if not out.exists():
        return set()
    df = pd.read_csv(
        out,
        dtype={
            "dataset": str,
            "target": str,
            "arm": str,
            "backend": str,
        },
    )
    if df.empty:
        return set()
    completed: set[tuple[str, str, str, str, int]] = set()
    for _, row in df.iterrows():
        has_error = not pd.isna(row["error"]) and str(row["error"]) != ""
        if retry_errors and has_error:
            continue
        completed.add(
            (
                str(row["dataset"]),
                str(row["target"]),
                str(row["arm"]),
                str(row["backend"]),
                int(row["seed"]),
            )
        )
    return completed


def _save_manifest(manifest: dict[str, Any], path: pathlib.Path) -> None:
    """Atomically appends or updates this run's entry in the manifest file."""
    runs: list[dict[str, Any]] = []
    if path.exists():
        try:
            runs = json.loads(path.read_text(encoding="utf-8"))["runs"]
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise ValueError(
                f"{path} is not a manifest of this benchmark ({error!r}): "
                "move it away, or write the results to another --out"
            ) from error
    runs = [run for run in runs if run["run"] != manifest["run"]]
    text = json.dumps({"runs": [*runs, manifest]}, indent=1, default=str)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _digest(values: np.ndarray) -> str:
    """Returns the SHA-256 hex digest of an int64 array."""
    return hashlib.sha256(
        np.asarray(values, dtype=np.int64).tobytes()
    ).hexdigest()


def _paired_bootstrap_ci(
    values: np.ndarray, *, n_boot: int, seed: int
) -> tuple[float, float]:
    """Percentile 95% bootstrap CI over tasks with explicit RNG."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    if len(arr) == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def summarize_results(
    results: pd.DataFrame,
    *,
    reference_arm: str = REFERENCE_ARM,
    baseline_arm: str = BASELINE_ARM,
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Computes task-level scaled CRPS skill scores and paired bootstrap CIs.

    Args:
        results: DataFrame matching :data:`COLUMNS`.
        reference_arm: Reference arm for CRPS skill score (default
            ``"classical_statistics"``).
        baseline_arm: Current default encoder arm for promotion comparison
            (default ``"pretrained:chronos-t5-tiny"``).
        n_boot: Number of paired bootstrap resamples over tasks.
        seed: Random seed for the bootstrap RNG.

    Returns:
        Dictionary keyed by backend containing per-arm summary dicts and error
        counts.
    """
    error_mask = results["error"].notna() & results["error"].astype(str).ne("")
    n_error_rows = int(error_mask.sum())
    good = results.loc[~error_mask].copy()
    good["scaled_crps"] = pd.to_numeric(good["scaled_crps"], errors="coerce")
    good = good.loc[np.isfinite(good["scaled_crps"])]
    by_backend: dict[str, list[dict[str, Any]]] = {}
    if good.empty:
        return {
            "reference_arm": reference_arm,
            "baseline_arm": baseline_arm,
            "n_boot": n_boot,
            "n_error_rows": n_error_rows,
            "backends": by_backend,
        }
    for backend_val, frame in good.groupby("backend", sort=True):
        backend = str(backend_val)
        # Average seeds within (dataset, target, arm), then channels within
        # (dataset, arm) so every task receives equal weight.
        per_target = frame.groupby(
            ["dataset", "target", "arm"], as_index=False
        )["scaled_crps"].mean()
        per_task = per_target.groupby(["dataset", "arm"], as_index=False)[
            "scaled_crps"
        ].mean()
        pivoted = per_task.pivot(
            index="dataset", columns="arm", values="scaled_crps"
        )
        ref_series = (
            pivoted[reference_arm] if reference_arm in pivoted else None
        )
        base_skill: pd.Series | None = None
        if ref_series is not None and baseline_arm in pivoted:
            valid_base = (
                np.isfinite(ref_series)
                & (ref_series > 0.0)
                & np.isfinite(pivoted[baseline_arm])
            )
            base_skill = (
                1.0
                - pivoted.loc[valid_base, baseline_arm]
                / ref_series.loc[valid_base]
            )
        arm_rows: list[dict[str, Any]] = []
        for arm_val in sorted(pivoted.columns):
            arm = str(arm_val)
            arm_sub = frame.loc[frame["arm"] == arm]
            task_vals = pivoted[arm].dropna().to_numpy(dtype=np.float64)
            crps_low, crps_high = _paired_bootstrap_ci(
                task_vals, n_boot=n_boot, seed=seed
            )
            entry: dict[str, Any] = {
                "arm": arm,
                "n_tasks": int(len(task_vals)),
                "mean_scaled_crps": float(np.mean(task_vals))
                if len(task_vals)
                else float("nan"),
                "scaled_crps_ci_low": crps_low,
                "scaled_crps_ci_high": crps_high,
                "mean_skill_vs_ref": float("nan"),
                "skill_ci_low": float("nan"),
                "skill_ci_high": float("nan"),
                "win_rate_vs_ref": float("nan"),
                "mean_skill_gain_vs_baseline": float("nan"),
                "baseline_ci_low": float("nan"),
                "baseline_ci_high": float("nan"),
                "win_rate_vs_baseline": float("nan"),
                "mean_fit_seconds": float(
                    pd.to_numeric(
                        arm_sub["fit_seconds"], errors="coerce"
                    ).mean()
                ),
                "mean_score_seconds": float(
                    pd.to_numeric(
                        arm_sub["score_seconds"], errors="coerce"
                    ).mean()
                ),
                "max_peak_gpu_mib": float(
                    pd.to_numeric(
                        arm_sub["peak_gpu_mib"], errors="coerce"
                    ).max()
                ),
                "max_peak_rss_mib": float(
                    pd.to_numeric(
                        arm_sub["peak_rss_mib"], errors="coerce"
                    ).max()
                ),
                "promote": False,
            }
            if ref_series is not None:
                paired = (
                    np.isfinite(ref_series)
                    & (ref_series > 0.0)
                    & np.isfinite(pivoted[arm])
                )
                if paired.any():
                    skills = (
                        1.0 - pivoted.loc[paired, arm] / ref_series.loc[paired]
                    )
                    s_arr = skills.to_numpy(dtype=np.float64)
                    s_low, s_high = _paired_bootstrap_ci(
                        s_arr, n_boot=n_boot, seed=seed
                    )
                    entry["mean_skill_vs_ref"] = float(np.mean(s_arr))
                    entry["skill_ci_low"] = s_low
                    entry["skill_ci_high"] = s_high
                    entry["win_rate_vs_ref"] = float(np.mean(s_arr > 0.0))
                    if base_skill is not None:
                        common_idx = skills.index.intersection(base_skill.index)
                        if len(common_idx) > 0:
                            gains = (
                                skills.loc[common_idx]
                                - base_skill.loc[common_idx]
                            ).to_numpy(dtype=np.float64)
                            g_low, g_high = _paired_bootstrap_ci(
                                gains, n_boot=n_boot, seed=seed
                            )
                            entry["mean_skill_gain_vs_baseline"] = float(
                                np.mean(gains)
                            )
                            entry["baseline_ci_low"] = g_low
                            entry["baseline_ci_high"] = g_high
                            entry["win_rate_vs_baseline"] = float(
                                np.mean(gains > 0.0)
                            )
                            entry["promote"] = bool(
                                s_low > 0.0
                                and entry["win_rate_vs_ref"] > 0.5
                                and arm != baseline_arm
                                and g_low > 0.0
                                and entry["win_rate_vs_baseline"] > 0.5
                            )
                    else:
                        entry["promote"] = bool(
                            s_low > 0.0 and entry["win_rate_vs_ref"] > 0.5
                        )
            arm_rows.append(entry)
        arm_rows.sort(
            key=lambda row: (
                float("inf")
                if not np.isfinite(row["mean_scaled_crps"])
                else row["mean_scaled_crps"]
            )
        )
        by_backend[backend] = arm_rows
    return {
        "reference_arm": reference_arm,
        "baseline_arm": baseline_arm,
        "n_boot": n_boot,
        "n_error_rows": n_error_rows,
        "backends": by_backend,
    }


def format_summary(summary: dict[str, Any]) -> str:
    """Formats the output of :func:`summarize_results` as plain text."""
    lines = [
        f"Summary (reference={summary['reference_arm']}, "
        f"baseline={summary['baseline_arm']}, "
        f"n_boot={summary['n_boot']}, "
        f"error_rows={summary['n_error_rows']})",
    ]
    for backend, rows in summary["backends"].items():
        lines.append(f"\nBackend: {backend}")
        lines.append(
            "arm                               n_tasks  mean_sCRPS  "
            "skill_vs_ref [95% CI]          win_ref  "
            "gain_vs_base [95% CI]          win_base  fit_s   promote"
        )
        lines.append("-" * 140)
        for row in rows:
            lines.append(
                f"{row['arm']:32s}  {row['n_tasks']:7d}  "
                f"{row['mean_scaled_crps']:10.4f}  "
                f"{row['mean_skill_vs_ref']:+7.4f} "
                f"[{row['skill_ci_low']:+7.4f}, {row['skill_ci_high']:+7.4f}]  "
                f"{row['win_rate_vs_ref']:7.2%}  "
                f"{row['mean_skill_gain_vs_baseline']:+7.4f} "
                f"[{row['baseline_ci_low']:+7.4f}, "
                f"{row['baseline_ci_high']:+7.4f}]  "
                f"{row['win_rate_vs_baseline']:8.2%}  "
                f"{row['mean_fit_seconds']:6.2f}  "
                f"{'yes' if row['promote'] else 'no'}"
            )
    return "\n".join(lines)


def _param(text: str) -> tuple[str, str, Any]:
    """Parses ``--param backend.name=value`` as JSON where possible."""
    key, equals, value = text.partition("=")
    backend, dot, name = key.partition(".")
    if not (equals and dot and backend and name):
        raise argparse.ArgumentTypeError(f"{text!r} is not backend.name=value")
    if name == "random_state":
        raise argparse.ArgumentTypeError("--seeds sets random_state")
    try:
        return backend, name, json.loads(value)
    except json.JSONDecodeError:
        return backend, name, value


def _budget(text: str) -> int | None:
    """Parses ``--n-columns`` as ``none`` or a positive integer."""
    if text == "none":
        return None
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is neither a positive integer nor none"
        ) from None
    if value <= 0:
        raise argparse.ArgumentTypeError(
            f"--n-columns must be positive or none, got {value}"
        )
    return value


def _parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="output CSV path (required unless --dry-run or --summarize)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print offline metadata table and total unique download size",
    )
    parser.add_argument(
        "--summarize",
        type=pathlib.Path,
        default=None,
        help="summarize an existing results CSV with paired bootstrap CIs",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="run all arms offline on CPU using synthetic data and fakes",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="task IDs to run (default: all 35 tasks, or 2 synthetic tasks)",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=DEFAULT_ARMS,
        default=list(DEFAULT_ARMS),
        help="arms to evaluate (default: tabular, 3 classical, all pretrained)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["tabpfn"],
        help="backend or backend:version (ignored under --synthetic)",
    )
    parser.add_argument(
        "--param",
        action="append",
        type=_param,
        default=[],
        help="backend.name=value parameter override; may repeat",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0],
        help="random seeds evaluated for every arm and target",
    )
    parser.add_argument(
        "--max-targets",
        type=int,
        default=None,
        help="optional cap on targets scored per task (all remain in series)",
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=None,
        help="lookback length in steps (default: 512 real, 64 synthetic)",
    )
    parser.add_argument(
        "--n-train",
        type=int,
        default=None,
        help="training row cap (default: 512 real, 24 synthetic)",
    )
    parser.add_argument(
        "--n-test",
        type=int,
        default=None,
        help="optional test row cap (default: keep all rolling windows)",
    )
    parser.add_argument(
        "--n-columns",
        type=_budget,
        default=_AUTO_BUDGET,
        help="Tabularizer column budget or none (default: 120 real, 8 synth)",
    )
    parser.add_argument(
        "--gpu-memory-gb",
        type=float,
        default=14.0,
        help="maximum GPU memory torch may allocate, in GB (10^9 bytes)",
    )
    parser.add_argument(
        "--data-home",
        default=None,
        help="cache directory forwarded to hf_hub_download",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="retry keys whose existing CSV row recorded an error",
    )
    return parser


def _resolve_tasks(
    dataset_ids: Sequence[str] | None, *, synthetic: bool
) -> list[tuple[TaskSpec, list[EntitySeries] | None]]:
    """Resolves requested task IDs to specs (and data if synthetic)."""
    if synthetic:
        ids = (
            list(dataset_ids)
            if dataset_ids is not None
            else list(DEFAULT_SYNTHETIC_IDS)
        )
        return [
            make_synthetic_task(task_id, seed=100 + idx)
            for idx, task_id in enumerate(ids)
        ]
    ids = (
        list(dataset_ids)
        if dataset_ids is not None
        else [task.task_id for task in TASKS]
    )
    unknown = [task_id for task_id in ids if task_id not in TASKS_BY_ID]
    if unknown:
        raise ValueError(
            f"unknown task ID(s): {unknown}; expected a subset of "
            f"{sorted(TASKS_BY_ID)}"
        )
    return [(TASKS_BY_ID[task_id], None) for task_id in ids]


def _write(row: dict[str, Any], out: pathlib.Path) -> None:
    """Appends one row under :data:`COLUMNS` and prints a short status line."""
    _common.append({column: row.get(column) for column in COLUMNS}, out)
    if row.get("error"):
        status = f"ERROR={row['error']}"
    else:
        crps = row.get("crps", float("nan"))
        scrps = row.get("scaled_crps", float("nan"))
        fit_s = row.get("fit_seconds", float("nan"))
        score_s = row.get("score_seconds", float("nan"))
        gpu_mib = row.get("peak_gpu_mib", float("nan"))
        rss_mib = row.get("peak_rss_mib", float("nan"))
        status = (
            f"crps={crps:.4g} scaled_crps={scrps:.4g} "
            f"fit={fit_s:.3f}s score={score_s:.3f}s "
            f"peak_gpu={gpu_mib:.1f}MiB peak_rss={rss_mib:.1f}MiB"
        )
    print(
        f"[{row.get('arm')}] {row.get('dataset')}/{row.get('target')} "
        f"seed={row.get('seed')}: {status}",
        flush=True,
    )


def _now() -> str:
    """Current UTC timestamp formatted in ISO 8601 to the second."""
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def _message(error: Exception) -> str:
    """Formats an exception into a single short CSV cell."""
    return f"{type(error).__name__}: {error}"[:300]


def main(argv: Sequence[str] | None = None) -> None:
    """Runs dry-run, summary, synthetic, or real ``fev-bench`` evaluation.

    Args:
        argv: Command-line arguments without the program name, or ``None`` to
            read ``sys.argv[1:]``.
    """
    args = _parser().parse_args(argv)
    if args.dry_run:
        resolved = _resolve_tasks(args.datasets, synthetic=False)
        print(format_dry_run([task for task, _ in resolved]))
        return
    if args.summarize is not None:
        results = pd.read_csv(args.summarize)
        summary = summarize_results(results)
        print(format_summary(summary))
        return
    if args.out is None:
        raise SystemExit(
            "error: --out is required unless --dry-run or --summarize is set"
        )

    context_length = (
        args.context_length
        if args.context_length is not None
        else (64 if args.synthetic else 512)
    )
    n_train = (
        args.n_train
        if args.n_train is not None
        else (24 if args.synthetic else 512)
    )
    n_columns: int | None = (
        (8 if args.synthetic else 120)
        if args.n_columns is _AUTO_BUDGET
        else args.n_columns
    )
    if args.max_targets is not None and args.max_targets <= 0:
        raise ValueError(
            f"--max-targets must be positive, got {args.max_targets}"
        )

    _common.check_header(args.out, COLUMNS)
    completed = _load_completed_keys(args.out, retry_errors=args.retry_errors)

    import torch  # noqa: PLC0415 - deferred so dry-run/summarize stay fast.

    model_specs = ["standin"] if args.synthetic else list(args.models)
    backends = [spec.partition(":")[0] for spec in model_specs]
    params_by_backend: dict[str, dict[str, Any]] = {}
    for backend, name, value in args.param:
        if backend not in backends:
            warnings.warn(
                f"--param {backend}.{name} is ignored: --models does not run "
                f"{backend}",
                stacklevel=1,
            )
        params_by_backend.setdefault(backend, {})[name] = value

    if not args.synthetic and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = min(1.0, args.gpu_memory_gb * 1e9 / total)
        torch.cuda.set_per_process_memory_fraction(fraction)

    known_backends = [b for b in backends if b in lazy.ESTIMATORS]
    setup = _common.setup(*known_backends, root=ROOT)
    print(setup, flush=True)

    start = _now()
    run_id = f"{start}-{uuid.uuid4().hex[:8]}"
    resolved = _resolve_tasks(args.datasets, synthetic=args.synthetic)
    manifest_path = args.out.with_name(args.out.name + ".manifest.json")

    monkeypatch: Any = None
    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    standin_cls: type[Any] | None = None
    tirex_stub = False
    encoder_cache: bool | str | os.PathLike[str] = True
    try:
        if args.synthetic:
            import pytest  # noqa: PLC0415 - synthetic mode reuses test fakes.

            monkeypatch = pytest.MonkeyPatch()
            temp_dir = tempfile.TemporaryDirectory(prefix="fev_bench_synth_")
            temp_path = pathlib.Path(temp_dir.name)
            weights_dir = temp_path / "weights"
            encoder_cache = temp_path / "cache"
            standin_cls, tirex_stub = _install_synthetic_fakes(
                monkeypatch, weights_dir
            )
            if tirex_stub:
                print(
                    "Note: tirex-ts is not installed; installed minimal "
                    "synthetic 'tirex' stub so fake_encoders.TiRex can run.",
                    flush=True,
                )

        manifest: dict[str, Any] = {
            "run": run_id,
            "commit": setup["commit"].removesuffix("-dirty"),
            "dirty": setup["commit"].endswith("-dirty"),
            "setup": setup,
            "command": [
                sys.argv[0],
                *(sys.argv[1:] if argv is None else argv),
            ],
            "settings": {
                **{
                    k: str(v) if isinstance(v, pathlib.Path) else v
                    for k, v in vars(args).items()
                },
                "context_length": context_length,
                "n_train": n_train,
                "n_columns": n_columns,
            },
            "fev_repo": FEV_REPO,
            "fev_commit": FEV_COMMIT,
            "hf_repo": FEV_DATASETS_REPO,
            "hf_revision": FEV_DATASETS_REVISION,
            "split": SPLIT_DESCRIPTION,
            "synthetic": bool(args.synthetic),
            "tirex_stub": tirex_stub,
            "datasets": {},
            "started": start,
            "ended": None,
        }
        _save_manifest(manifest, manifest_path)

        skipped = 0
        written = 0
        for task, preloaded in resolved:
            base: dict[str, Any] = {
                "dataset": task.task_id,
                "dataset_config": task.dataset_config,
                "context_length": context_length,
                "horizon": task.horizon,
                "seasonality": task.seasonality,
                "n_series": task.n_series,
                "n_channels": task.n_channels,
                "n_targets_total": len(task.targets),
                "n_columns": n_columns,
                "run": run_id,
            }
            try:
                entities = (
                    preloaded
                    if preloaded is not None
                    else load_fev_task(task, data_home=args.data_home)
                )
                table = verify_no_future_leakage(
                    task,
                    entities,
                    context_length=context_length,
                    n_train=n_train,
                    n_test=args.n_test,
                )
            except Exception as error:  # noqa: BLE001 - record failure.
                traceback.print_exc()
                err_msg = _message(error)
                for target in task.targets[: args.max_targets]:
                    for model_spec in model_specs:
                        backend = model_spec.partition(":")[0]
                        for arm in args.arms:
                            for seed in args.seeds:
                                key = (
                                    task.task_id,
                                    target,
                                    arm,
                                    backend,
                                    int(seed),
                                )
                                if key in completed:
                                    skipped += 1
                                    continue
                                row = {
                                    **base,
                                    "target": target,
                                    "arm": arm,
                                    "backend": backend,
                                    "seed": int(seed),
                                    "error": err_msg,
                                }
                                _write(row, args.out)
                                completed.add(key)
                                written += 1
                continue

            scored_targets = (
                task.targets[: args.max_targets]
                if args.max_targets is not None
                else task.targets
            )
            base["n_targets_scored"] = len(scored_targets)
            manifest["datasets"][task.task_id] = {
                "dataset_config": task.dataset_config,
                "n_series": len(entities),
                "n_channels": task.n_channels,
                "n_targets_total": len(task.targets),
                "n_targets_scored": len(scored_targets),
                "n_train": int(len(table.X_train)),
                "n_test": int(len(table.X_test)),
                "train_origin_sha256": _digest(table.train_origins),
                "test_origin_sha256": _digest(table.test_origins),
                "max_train_target_idx": int(np.max(table.train_target_idx)),
                "min_test_origin_idx": int(np.min(table.test_origins)),
                "scale_methods": {
                    col: table.scales[col][1] for col in scored_targets
                },
            }
            _save_manifest(manifest, manifest_path)

            for model_spec in model_specs:
                lazy.clear_model_cache()
                backend = model_spec.partition(":")[0]
                for target_idx, target in enumerate(scored_targets):
                    scale, scale_method = table.scales[target]
                    y_tr = table.y_train[target]
                    y_te = table.y_test[target]
                    for arm in args.arms:
                        for seed in args.seeds:
                            key = (
                                task.task_id,
                                target,
                                arm,
                                backend,
                                int(seed),
                            )
                            if key in completed:
                                skipped += 1
                                continue
                            row = {
                                **base,
                                "target": target,
                                "target_index": target_idx,
                                "arm": arm,
                                "backend": backend,
                                "seed": int(seed),
                                "scale": scale,
                                "scale_method": scale_method,
                            }
                            arm_cache: bool | str | os.PathLike[str] = (
                                False
                                if (tirex_stub and arm == "pretrained:tirex")
                                else encoder_cache
                            )
                            with _common.peak_memory() as peaks:
                                row |= _run_one(
                                    arm=arm,
                                    model_spec=model_spec,
                                    seed=int(seed),
                                    X_train=table.X_train,
                                    y_train=y_tr,
                                    X_test=table.X_test,
                                    y_test=y_te,
                                    scale=scale,
                                    n_columns=n_columns,
                                    params_by_backend=params_by_backend,
                                    standin_cls=standin_cls,
                                    encoder_cache=arm_cache,
                                )
                            _write(row | peaks, args.out)
                            completed.add(key)
                            written += 1

        manifest["ended"] = _now()
        manifest["rows_written"] = written
        manifest["rows_skipped"] = skipped
        _save_manifest(manifest, manifest_path)
        print(
            f"Done: wrote {written} row(s), skipped {skipped} completed "
            f"row(s).",
            flush=True,
        )
    finally:
        if monkeypatch is not None:
            monkeypatch.undo()
        if temp_dir is not None:
            temp_dir.cleanup()


if __name__ == "__main__":
    main()
