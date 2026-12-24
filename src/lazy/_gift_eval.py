# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The 97 forecasting tasks of GIFT-Eval registered in ``lazy.datasets``.

Each task reads one or more Arrow IPC stream files from
``Salesforce/GiftEval`` on the Hugging Face Hub, pinned to :data:`REVISION`
and verified against pinned SHA-256 digests. Task configurations match
``SalesforceAIResearch/gift-eval`` at commit :data:`UPSTREAM_COMMIT`.

The 97 tasks share 55 Arrow IPC configs totaling 1.175 GB (144,246 series).
The duplicate top-level ``jena_weather/`` shard and stray Hugging Face cache
files under ``electricity/15T/`` are excluded. ``restaurant`` holds 807
series in its Arrow file although upstream ``dataset_info.json`` reports 809.
"""

from __future__ import annotations

import dataclasses

from lazy import _forecasting

REPO_ID = "Salesforce/GiftEval"
"""Hugging Face dataset repository holding the GIFT-Eval Arrow shards."""

REVISION = "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0"
"""Pinned commit hash of ``Salesforce/GiftEval``."""

UPSTREAM_REPO = "SalesforceAIResearch/gift-eval"
"""Upstream repository defining the GIFT-Eval task list and splits."""

UPSTREAM_COMMIT = "ba660bb5c2a51e4a823b1fce8ac4b413224f4c55"
"""Pinned commit hash of ``SalesforceAIResearch/gift-eval``."""

PREFIX = "gift_eval/"
"""Prefix reserved for GIFT-Eval names in ``lazy.datasets``."""

CITATION = (
    "Aksu et al. 2024, GIFT-Eval: A Benchmark For General Time Series"
    " Forecasting Model Evaluation, arXiv:2410.10393"
)
"""Citation for the GIFT-Eval benchmark."""

_M4_PRED_LENGTH: dict[str, int] = {
    "A": 6,
    "Q": 8,
    "M": 18,
    "W": 13,
    "D": 14,
    "H": 48,
}
_PRED_LENGTH: dict[str, int] = {
    "M": 12,
    "W": 8,
    "D": 30,
    "H": 48,
    "T": 48,
    "S": 60,
}
_TERM_MULT: dict[str, int] = {"short": 1, "medium": 10, "long": 15}
_SEASONALITY: dict[str, int] = {
    "10S": 360,
    "5T": 288,
    "10T": 144,
    "15T": 96,
    "H": 24,
    "D": 1,
    "W": 1,
    "W-WED": 1,
    "M": 12,
    "Q": 4,
    "A": 1,
}

_IN_DOMAIN_CHRONOS = frozenset(
    {
        "electricity",
        "kdd_cup_2018",
        "m4_daily",
        "m4_hourly",
        "m4_monthly",
        "m4_weekly",
        "temperature_rain",
    }
)
_ZERO_SHOT_CHRONOS = frozenset(
    {
        "ett1",
        "ett2",
        "m4_quarterly",
        "m4_yearly",
        "car_parts",
        "covid_deaths",
        "hospital",
    }
)
_OVERLAPS_FEV_BENCH: dict[tuple[str, str], tuple[str, ...]] = {
    ("ett1", "15T"): ("fev_bench/ett_15t",),
    ("ett1", "H"): ("fev_bench/ett_1h",),
    ("ett1", "D"): ("fev_bench/ett_1d",),
    ("ett1", "W"): ("fev_bench/ett_1w",),
    ("ett2", "15T"): ("fev_bench/ett_15t",),
    ("ett2", "H"): ("fev_bench/ett_1h",),
    ("ett2", "D"): ("fev_bench/ett_1d",),
    ("ett2", "W"): ("fev_bench/ett_1w",),
    ("jena_weather", "10T"): ("fev_bench/jena_weather_10t",),
    ("jena_weather", "H"): ("fev_bench/jena_weather_1h",),
    ("jena_weather", "D"): ("fev_bench/jena_weather_1d",),
    ("bizitobs_l2c", "5T"): ("fev_bench/bizitobs_l2c_5t",),
    ("bizitobs_l2c", "H"): ("fev_bench/bizitobs_l2c_1h",),
}
_OVERLAPS_CHRONOS: dict[tuple[str, str], tuple[str, ...]] = {
    ("ett1", "15T"): ("chronos/ettm",),
    ("ett1", "H"): ("chronos/etth",),
    ("ett1", "D"): ("chronos/etth", "chronos/ettm"),
    ("ett1", "W"): ("chronos/etth", "chronos/ettm"),
    ("ett2", "15T"): ("chronos/ettm",),
    ("ett2", "H"): ("chronos/etth",),
    ("ett2", "D"): ("chronos/etth", "chronos/ettm"),
    ("ett2", "W"): ("chronos/etth", "chronos/ettm"),
    ("m4_quarterly", "Q"): ("chronos/m4_quarterly",),
    ("m4_yearly", "A"): ("chronos/m4_yearly",),
    ("car_parts", "M"): ("chronos/monash_car_parts",),
    ("covid_deaths", "D"): ("chronos/monash_covid_deaths",),
    ("hospital", "M"): ("chronos/monash_hospital",),
}


@dataclasses.dataclass(frozen=True)
class _Config:
    source: str
    freq: str
    domain: str
    n_series: int
    num_variates: int
    n_past: int
    has_med_long: bool
    source_url: str
    license: str
    files: tuple[_forecasting.ForecastFile, ...]
    data_freq: str = ""


def _base_freq(freq: str) -> str:
    """Extracts the base frequency letter used by GIFT-Eval maps."""
    head = freq.split("-", 1)[0]
    return head[-1]


def _overlap_note(source: str) -> str:
    """Returns sourced encoder training-overlap note for ``source``."""
    if source in _IN_DOMAIN_CHRONOS:
        return (
            "Chronos-T5/Bolt: in-domain training corpus"
            " (arXiv:2403.07815, in-domain.yaml);"
            " Chronos-2, TimesFM, TiRex, t0-gamma: not verified"
        )
    if source in _ZERO_SHOT_CHRONOS:
        return (
            "Chronos-T5/Bolt: held-out zero-shot"
            " (arXiv:2403.07815, zero-shot.yaml);"
            " Chronos-2, TimesFM, TiRex, t0-gamma: not verified"
        )
    return (
        "Chronos-T5/Bolt: not in in-domain.yaml (arXiv:2403.07815);"
        " Chronos-2, TimesFM, TiRex, t0-gamma: not verified"
    )


DEFAULT_COUNTS: dict[str, tuple[int, int, int]] = {
    "m4_yearly_a_short": (23486, 18, 1),
    "m4_quarterly_q_short": (24512, 18, 1),
    "m4_monthly_m_short": (48512, 18, 1),
    "m4_weekly_w_short": (871, 18, 1),
    "m4_daily_d_short": (4739, 18, 1),
    "m4_hourly_h_short": (926, 18, 1),
    "electricity_15t_short": (7786, 18, 20),
    "electricity_15t_medium": (7810, 18, 20),
    "electricity_15t_long": (7809, 18, 20),
    "electricity_h_short": (7807, 18, 20),
    "electricity_h_medium": (3363, 18, 8),
    "electricity_h_long": (2257, 18, 5),
    "electricity_d_short": (2256, 18, 5),
    "electricity_w_short": (1514, 18, 3),
    "solar_10t_short": (3252, 18, 20),
    "solar_10t_medium": (2019, 18, 11),
    "solar_10t_long": (1608, 18, 8),
    "solar_h_short": (3115, 18, 19),
    "solar_h_medium": (786, 18, 2),
    "solar_h_long": (786, 18, 2),
    "solar_d_short": (786, 18, 2),
    "solar_w_short": (649, 18, 1),
    "hospital_m_short": (1279, 18, 1),
    "covid_deaths_d_short": (778, 18, 1),
    "us_births_d_short": (532, 17, 20),
    "us_births_m_short": (205, 17, 2),
    "us_births_w_short": (526, 17, 14),
    "saugeen_d_short": (532, 17, 20),
    "saugeen_m_short": (519, 17, 7),
    "saugeen_w_short": (532, 17, 20),
    "temperature_rain_d_short": (96684, 18, 3),
    "kdd_cup_2018_h_short": (5228, 18, 20),
    "kdd_cup_2018_h_medium": (849, 18, 2),
    "kdd_cup_2018_h_long": (872, 18, 2),
    "kdd_cup_2018_d_short": (930, 18, 2),
    "car_parts_m_short": (2995, 18, 1),
    "restaurant_d_short": (1238, 18, 1),
    "hierarchical_sales_d_short": (1211, 18, 7),
    "hierarchical_sales_w_short": (984, 18, 4),
    "loop_seattle_5t_short": (6972, 18, 20),
    "loop_seattle_5t_medium": (6972, 18, 20),
    "loop_seattle_5t_long": (5357, 18, 15),
    "loop_seattle_h_short": (6649, 18, 19),
    "loop_seattle_h_medium": (1158, 18, 2),
    "loop_seattle_h_long": (1158, 18, 2),
    "loop_seattle_d_short": (1158, 18, 2),
    "sz_taxi_15t_short": (1604, 18, 7),
    "sz_taxi_15t_medium": (668, 18, 1),
    "sz_taxi_15t_long": (668, 18, 1),
    "sz_taxi_h_short": (824, 18, 2),
    "m_dense_h_short": (1112, 18, 20),
    "m_dense_h_medium": (632, 18, 4),
    "m_dense_h_long": (602, 18, 3),
    "m_dense_d_short": (602, 18, 3),
    "ett1_15t_short": (532, 17, 20),
    "ett1_15t_medium": (527, 17, 15),
    "ett1_15t_long": (522, 17, 10),
    "ett1_h_short": (532, 17, 20),
    "ett1_h_medium": (516, 17, 4),
    "ett1_h_long": (515, 17, 3),
    "ett1_d_short": (515, 17, 3),
    "ett1_w_short": (74, 17, 2),
    "ett2_15t_short": (532, 17, 20),
    "ett2_15t_medium": (527, 17, 15),
    "ett2_15t_long": (522, 17, 10),
    "ett2_h_short": (532, 17, 20),
    "ett2_h_medium": (516, 17, 4),
    "ett2_h_long": (515, 17, 3),
    "ett2_d_short": (515, 17, 3),
    "ett2_w_short": (74, 17, 2),
    "jena_weather_10t_short": (532, 17, 20),
    "jena_weather_10t_medium": (523, 17, 11),
    "jena_weather_10t_long": (520, 17, 8),
    "jena_weather_h_short": (531, 17, 19),
    "jena_weather_h_medium": (514, 17, 2),
    "jena_weather_h_long": (514, 17, 2),
    "jena_weather_d_short": (257, 17, 2),
    "bitbrains_fast_storage_5t_short": (22379, 18, 18),
    "bitbrains_fast_storage_5t_medium": (2923, 18, 2),
    "bitbrains_fast_storage_5t_long": (2921, 18, 2),
    "bitbrains_fast_storage_h_short": (2930, 18, 2),
    "bitbrains_rnd_5t_short": (9285, 18, 18),
    "bitbrains_rnd_5t_medium": (1421, 18, 2),
    "bitbrains_rnd_5t_long": (1424, 18, 2),
    "bitbrains_rnd_h_short": (1435, 18, 2),
    "bizitobs_application_10s_short": (527, 17, 15),
    "bizitobs_application_10s_medium": (514, 17, 2),
    "bizitobs_application_10s_long": (513, 17, 1),
    "bizitobs_service_10s_short": (827, 18, 15),
    "bizitobs_service_10s_medium": (554, 18, 2),
    "bizitobs_service_10s_long": (533, 18, 1),
    "bizitobs_l2c_5t_short": (532, 17, 20),
    "bizitobs_l2c_5t_medium": (519, 17, 7),
    "bizitobs_l2c_5t_long": (517, 17, 5),
    "bizitobs_l2c_h_short": (518, 17, 6),
    "bizitobs_l2c_h_medium": (513, 17, 1),
    "bizitobs_l2c_h_long": (513, 17, 1),
}
"""Measured ``(default_n_rows, default_n_features, default_num_windows)``."""


def _expand(cfg: _Config) -> tuple[_forecasting.ForecastTask, ...]:
    """Expands one shared Arrow config into its benchmark term tasks."""
    terms = ("short", "medium", "long") if cfg.has_med_long else ("short",)
    freq_slug = cfg.freq.lower().replace("-", "_")
    base = _base_freq(cfg.freq)
    is_m4 = cfg.source.startswith("m4_")
    pred_base = _M4_PRED_LENGTH[base] if is_m4 else _PRED_LENGTH[base]
    targets = (
        ("target",)
        if cfg.num_variates == 1
        else tuple(f"target_{i}" for i in range(cfg.num_variates))
    )
    past_cols = tuple(f"past_{i}" for i in range(cfg.n_past))
    fev_ov = _OVERLAPS_FEV_BENCH.get((cfg.source, cfg.freq), ())
    chr_ov = _OVERLAPS_CHRONOS.get((cfg.source, cfg.freq), ())
    note = _overlap_note(cfg.source)
    eff_freq = cfg.data_freq or cfg.freq
    season = _SEASONALITY[cfg.freq]
    out: list[_forecasting.ForecastTask] = []
    for term in terms:
        out.append(
            _forecasting.ForecastTask(
                name=f"{cfg.source}_{freq_slug}_{term}",
                task_id=f"{cfg.source}/{cfg.freq}/{term}",
                suite="gift_eval",
                source=cfg.source,
                repo_id=REPO_ID,
                revision=REVISION,
                n_series=cfg.n_series,
                targets=targets,
                known_dynamic_columns=(),
                past_dynamic_columns=past_cols,
                static_columns=(),
                horizon=pred_base * _TERM_MULT[term],
                num_windows=1 if is_m4 else None,
                seasonality=season,
                source_url=cfg.source_url,
                default_n_rows=DEFAULT_COUNTS[
                    f"{cfg.source}_{freq_slug}_{term}"
                ][0],
                default_n_features=DEFAULT_COUNTS[
                    f"{cfg.source}_{freq_slug}_{term}"
                ][1],
                files=cfg.files,
                file_format="arrow_ipc",
                freq=eff_freq,
                license=cfg.license,
                overlaps_fev_bench=fev_ov,
                overlaps_benchmarks=chr_ov,
                training_overlap_note=note,
            )
        )
    return tuple(out)


# The 55 shared Arrow IPC configs in benchmark order (excluding the
# duplicate top-level ``jena_weather/`` directory in favor of
# ``jena_weather/10T/`` per upstream ``all_datasets.yaml``).
_CONFIGS: tuple[_Config, ...] = (
    _Config(
        source="m4_yearly",
        freq="A",
        domain="Econ/Fin",
        n_series=22974,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656379",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "m4_yearly/data-00000-of-00001.arrow",
                "8eeb5cb0ea6ab47ee442f57c74d31fcba2c2060afd7af3f15e89a5cf2931f1fe",
                4068256,
            ),
        ),
        data_freq="A-DEC",
    ),
    _Config(
        source="m4_quarterly",
        freq="Q",
        domain="Econ/Fin",
        n_series=24000,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656410",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "m4_quarterly/data-00000-of-00001.arrow",
                "e0daa4b4440478a1e127c5f5e4b9b9b411de60c272fb4123e95a0793ab5926f0",
                10343408,
            ),
        ),
        data_freq="Q-DEC",
    ),
    _Config(
        source="m4_monthly",
        freq="M",
        domain="Econ/Fin",
        n_series=48000,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656480",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "m4_monthly/data-00000-of-00001.arrow",
                "cc6e94232aa23146a89c5cf3e43d71f9e69c7040febeb9017d4d6a1dacb19b63",
                46242056,
            ),
        ),
    ),
    _Config(
        source="m4_weekly",
        freq="W",
        domain="Econ/Fin",
        n_series=359,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656522",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "m4_weekly/data-00000-of-00001.arrow",
                "eebf2b0a90f853dd487480b0a2af453e9948afbd9d55e6ff7f1eee95ff5f8c90",
                1497280,
            ),
        ),
        data_freq="W-SUN",
    ),
    _Config(
        source="m4_daily",
        freq="D",
        domain="Econ/Fin",
        n_series=4227,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656548",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "m4_daily/data-00000-of-00001.arrow",
                "bb82fc356772441f3354ba9d74aaa7288db2d7e589d5e62b43b8a87736bc47e2",
                40202512,
            ),
        ),
    ),
    _Config(
        source="m4_hourly",
        freq="H",
        domain="Econ/Fin",
        n_series=414,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656589",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "m4_hourly/data-00000-of-00001.arrow",
                "44f0f708d4ab5f8008fb7d656c02b6990752cf8009ea2655f97cb01fadde5bb2",
                1504344,
            ),
        ),
    ),
    _Config(
        source="electricity",
        freq="15T",
        domain="Energy",
        n_series=370,
        num_variates=1,
        n_past=0,
        has_med_long=True,
        source_url="https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "electricity/15T/data-00000-of-00001.arrow",
                "0ccc5977e36618e1c7c50824892ec25a2f35320609e5783e3b695e7a5c805bc5",
                207590640,
            ),
        ),
    ),
    _Config(
        source="electricity",
        freq="H",
        domain="Energy",
        n_series=370,
        num_variates=1,
        n_past=0,
        has_med_long=True,
        source_url="https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "electricity/H/data-00000-of-00001.arrow",
                "0d3146c6291665126efdf87d0fe92356027d911017afaf956c17627d109b628b",
                51905744,
            ),
        ),
    ),
    _Config(
        source="electricity",
        freq="D",
        domain="Energy",
        n_series=370,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "electricity/D/data-00000-of-00001.arrow",
                "0777d34b46e892157ff46ee0f0d9f3166b7ccd4579f20a55346a81430e942e43",
                2173304,
            ),
        ),
    ),
    _Config(
        source="electricity",
        freq="W",
        domain="Energy",
        n_series=370,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "electricity/W/data-00000-of-00001.arrow",
                "e8158126a2d15fc985d69290c68ca04940684c02bacb70bff421dd2bd947a2f8",
                320344,
            ),
        ),
        data_freq="W-FRI",
    ),
    _Config(
        source="solar",
        freq="10T",
        domain="Energy",
        n_series=137,
        num_variates=1,
        n_past=0,
        has_med_long=True,
        source_url="https://github.com/laiguokun/multivariate-time-series-data",
        license="not stated (https://github.com/laiguokun/multivariate-time-series-data)",
        files=(
            _forecasting.ForecastFile(
                "solar/10T/data-00000-of-00001.arrow",
                "0cc57e755664a1a2684907b1734e93961dc0ebc3d4a7ebc39fe75187d8a0ac5c",
                28808040,
            ),
        ),
    ),
    _Config(
        source="solar",
        freq="H",
        domain="Energy",
        n_series=137,
        num_variates=1,
        n_past=0,
        has_med_long=True,
        source_url="https://github.com/laiguokun/multivariate-time-series-data",
        license="not stated (https://github.com/laiguokun/multivariate-time-series-data)",
        files=(
            _forecasting.ForecastFile(
                "solar/H/data-00000-of-00001.arrow",
                "16d10540595200124ac0d8d3f46e6d27951ce53ca3d0782cb2453e1afbba86f8",
                4805368,
            ),
        ),
    ),
    _Config(
        source="solar",
        freq="D",
        domain="Energy",
        n_series=137,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://github.com/laiguokun/multivariate-time-series-data",
        license="not stated (https://github.com/laiguokun/multivariate-time-series-data)",
        files=(
            _forecasting.ForecastFile(
                "solar/D/data-00000-of-00001.arrow",
                "783d4671a159fb4150a0cc3105e192846dc759f3be204d8bad95aa13d428b578",
                204912,
            ),
        ),
    ),
    _Config(
        source="solar",
        freq="W",
        domain="Energy",
        n_series=137,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://github.com/laiguokun/multivariate-time-series-data",
        license="not stated (https://github.com/laiguokun/multivariate-time-series-data)",
        files=(
            _forecasting.ForecastFile(
                "solar/W/data-00000-of-00001.arrow",
                "66880fe5f2cbb0bc3af42cf96ba2a68faa631a45f41cf739f42908bfe84e90e8",
                33928,
            ),
        ),
        data_freq="W-FRI",
    ),
    _Config(
        source="hospital",
        freq="M",
        domain="Healthcare",
        n_series=767,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656014",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "hospital/data-00000-of-00001.arrow",
                "761494d348761856659fc901d9c509b6564af87fc9e1b165c703cec6086e332e",
                277792,
            ),
        ),
    ),
    _Config(
        source="covid_deaths",
        freq="D",
        domain="Healthcare",
        n_series=266,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656009",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "covid_deaths/data-00000-of-00001.arrow",
                "867d9fda8f2bead714a4a4878d80c7383164243c5be5c93bb8061cd2e60cfbd1",
                233144,
            ),
        ),
    ),
    _Config(
        source="us_births",
        freq="D",
        domain="Healthcare",
        n_series=1,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656049",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "us_births/D/data-00000-of-00001.arrow",
                "c72c9ec4a8840eb79d876aaec0dd4ca0ea57fd53d264039bd9cd4b0e5c667b13",
                30272,
            ),
        ),
    ),
    _Config(
        source="us_births",
        freq="M",
        domain="Healthcare",
        n_series=1,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656049",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "us_births/M/data-00000-of-00001.arrow",
                "5943dd99dc5140d75544236c21cccf775b38a3f9e9ce7bdc16a0bf1286231110",
                2008,
            ),
        ),
    ),
    _Config(
        source="us_births",
        freq="W",
        domain="Healthcare",
        n_series=1,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656049",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "us_births/W/data-00000-of-00001.arrow",
                "26fba0a8a5afe8773c9a749671859306d6ba5f2dfd922e98b645226a600884e2",
                5224,
            ),
        ),
        data_freq="W-TUE",
    ),
    _Config(
        source="saugeen",
        freq="D",
        domain="Nature",
        n_series=1,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656058",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "saugeenday/D/data-00000-of-00001.arrow",
                "94d1adf6571e606c8d22784253335b38cb23854983b9c374d04285a233f8d0e7",
                96016,
            ),
        ),
    ),
    _Config(
        source="saugeen",
        freq="M",
        domain="Nature",
        n_series=1,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656058",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "saugeenday/M/data-00000-of-00001.arrow",
                "a25eb381ac7e638947899d436fc493939d107e990517b6fa99a026bacd3f9007",
                4168,
            ),
        ),
    ),
    _Config(
        source="saugeen",
        freq="W",
        domain="Nature",
        n_series=1,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656058",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "saugeenday/W/data-00000-of-00001.arrow",
                "7dda283290f8788321a2142ac1642ddb7b75520f8f11a891e2d338e19889ef62",
                14616,
            ),
        ),
        data_freq="W-THU",
    ),
    _Config(
        source="temperature_rain",
        freq="D",
        domain="Nature",
        n_series=32072,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/5129073",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "temperature_rain_with_missing/data-00000-of-00001.arrow",
                "334ad5eb89f1995ca243bf00ef438d6edbef62ea9de5d2618e5ffecd9bf92dd0",
                93877208,
            ),
        ),
    ),
    _Config(
        source="kdd_cup_2018",
        freq="H",
        domain="Nature",
        n_series=270,
        num_variates=1,
        n_past=0,
        has_med_long=True,
        source_url="https://zenodo.org/records/4656719",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "kdd_cup_2018_with_missing/H/data-00000-of-00001.arrow",
                "31f66356ac72cf3cc9e9c018689c3f5a0859f71de2daa889e8d7da3a4344f4dd",
                11777128,
            ),
        ),
    ),
    _Config(
        source="kdd_cup_2018",
        freq="D",
        domain="Nature",
        n_series=270,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656719",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "kdd_cup_2018_with_missing/D/data-00000-of-00001.arrow",
                "62b886fc133acadb6c0691c2fd2fad13f43597b6d052bdc57a5a36193305fc43",
                498840,
            ),
        ),
    ),
    _Config(
        source="car_parts",
        freq="M",
        domain="Sales",
        n_series=2674,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://zenodo.org/records/4656022",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "car_parts_with_missing/data-00000-of-00001.arrow",
                "78ea2e9ed786061c2c2c723f265bd61dcba8b316a0a6b9d39366ccf1ca26245a",
                615736,
            ),
        ),
    ),
    _Config(
        source="restaurant",
        freq="D",
        domain="Sales",
        n_series=807,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://www.kaggle.com/competitions/recruit-restaurant-visitor-forecasting",
        license="not verified",
        files=(
            _forecasting.ForecastFile(
                "restaurant/data-00000-of-00001.arrow",
                "b53da5e2af5dc2ec61a3ddd9b828eb392b60f8068bd94961d206477f4409ac6d",
                1191320,
            ),
        ),
    ),
    _Config(
        source="hierarchical_sales",
        freq="D",
        domain="Sales",
        n_series=118,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://data.mendeley.com/datasets/njdkntcpc9/1",
        license="CC BY-NC 3.0",
        files=(
            _forecasting.ForecastFile(
                "hierarchical_sales/D/data-00000-of-00001.arrow",
                "62312a9c3a21f52682081a79ae702950f7f6ec984df4f385336329b9238ca156",
                865936,
            ),
        ),
    ),
    _Config(
        source="hierarchical_sales",
        freq="W",
        data_freq="W-WED",
        domain="Sales",
        n_series=118,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://data.mendeley.com/datasets/njdkntcpc9/1",
        license="CC BY-NC 3.0",
        files=(
            _forecasting.ForecastFile(
                "hierarchical_sales/W/data-00000-of-00001.arrow",
                "6a47cc27c6051ae83b0007d7439557032ecbf2840f4341c348e8e2c3bc78b564",
                127728,
            ),
        ),
    ),
    _Config(
        source="loop_seattle",
        freq="5T",
        domain="Transport",
        n_series=323,
        num_variates=1,
        n_past=0,
        has_med_long=True,
        source_url="https://github.com/zhiyongc/Seattle-Loop-Data",
        license="research only (https://github.com/zhiyongc/Seattle-Loop-Data)",
        files=(
            _forecasting.ForecastFile(
                "LOOP_SEATTLE/5T/data-00000-of-00001.arrow",
                "393f3aa3fb7fe37fea92599432a462b63b68734a977ee19efbd50cb9a8b9d928",
                135824024,
            ),
        ),
    ),
    _Config(
        source="loop_seattle",
        freq="H",
        domain="Transport",
        n_series=323,
        num_variates=1,
        n_past=0,
        has_med_long=True,
        source_url="https://github.com/zhiyongc/Seattle-Loop-Data",
        license="research only (https://github.com/zhiyongc/Seattle-Loop-Data)",
        files=(
            _forecasting.ForecastFile(
                "LOOP_SEATTLE/H/data-00000-of-00001.arrow",
                "d1a309c06fdc72accb27d6611e0cb7a05b6c05aebf416c3ecdcef7850195f93e",
                11326584,
            ),
        ),
    ),
    _Config(
        source="loop_seattle",
        freq="D",
        domain="Transport",
        n_series=323,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://github.com/zhiyongc/Seattle-Loop-Data",
        license="research only (https://github.com/zhiyongc/Seattle-Loop-Data)",
        files=(
            _forecasting.ForecastFile(
                "LOOP_SEATTLE/D/data-00000-of-00001.arrow",
                "221985fb0af982975cef73ed68108da4a375f41aa7e3c3ce5defa52774a073c0",
                480248,
            ),
        ),
    ),
    _Config(
        source="sz_taxi",
        freq="15T",
        domain="Transport",
        n_series=156,
        num_variates=1,
        n_past=0,
        has_med_long=True,
        source_url="https://github.com/lehaifeng/T-GCN",
        license="not stated (https://github.com/lehaifeng/T-GCN)",
        files=(
            _forecasting.ForecastFile(
                "SZ_TAXI/15T/data-00000-of-00001.arrow",
                "e7a1a1e04611e58299b678ce29f381481108462b02d05024d1f66778854f7f26",
                1862480,
            ),
        ),
    ),
    _Config(
        source="sz_taxi",
        freq="H",
        domain="Transport",
        n_series=156,
        num_variates=1,
        n_past=0,
        has_med_long=False,
        source_url="https://github.com/lehaifeng/T-GCN",
        license="not stated (https://github.com/lehaifeng/T-GCN)",
        files=(
            _forecasting.ForecastFile(
                "SZ_TAXI/H/data-00000-of-00001.arrow",
                "6b01d19f81f062849e93e6a42b6c10d7c4d3f344cd229fb14ac77e4d1defaec9",
                469400,
            ),
        ),
    ),
    _Config(
        source="m_dense",
        freq="H",
        domain="Transport",
        n_series=30,
        num_variates=1,
        n_past=7,
        has_med_long=True,
        source_url="https://github.com/rdemedrano/crann_traffic",
        license="not stated (https://github.com/rdemedrano/crann_traffic)",
        files=(
            _forecasting.ForecastFile(
                "M_DENSE/H/data-00000-of-00001.arrow",
                "85a9ae1708612a578e342838802325e250707e09ef60bf2050809a61602780f0",
                16822200,
            ),
        ),
    ),
    _Config(
        source="m_dense",
        freq="D",
        domain="Transport",
        n_series=30,
        num_variates=1,
        n_past=7,
        has_med_long=False,
        source_url="https://github.com/rdemedrano/crann_traffic",
        license="not stated (https://github.com/rdemedrano/crann_traffic)",
        files=(
            _forecasting.ForecastFile(
                "M_DENSE/D/data-00000-of-00001.arrow",
                "877e2bee9af3ec32d6cb8b05baf6e826f3ea1b764a21c2b691eee6214729f30b",
                703800,
            ),
        ),
    ),
    _Config(
        source="ett1",
        freq="15T",
        domain="Energy",
        n_series=1,
        num_variates=7,
        n_past=0,
        has_med_long=True,
        source_url="https://github.com/zhouhaoyi/ETDataset",
        license="CC BY-ND 4.0",
        files=(
            _forecasting.ForecastFile(
                "ett1/15T/data-00000-of-00001.arrow",
                "f9ef6b8777c61fe2efddc99ae54d7af6bf46a89147fe32aff7d3c44adbe30559",
                1952248,
            ),
        ),
    ),
    _Config(
        source="ett1",
        freq="H",
        domain="Energy",
        n_series=1,
        num_variates=7,
        n_past=0,
        has_med_long=True,
        source_url="https://github.com/zhouhaoyi/ETDataset",
        license="CC BY-ND 4.0",
        files=(
            _forecasting.ForecastFile(
                "ett1/H/data-00000-of-00001.arrow",
                "e4f9484726edb0c28581df4d03b255239bab9b2c0ea14acfdb1fea69d79dd325",
                488968,
            ),
        ),
    ),
    _Config(
        source="ett1",
        freq="D",
        domain="Energy",
        n_series=1,
        num_variates=7,
        n_past=0,
        has_med_long=False,
        source_url="https://github.com/zhouhaoyi/ETDataset",
        license="CC BY-ND 4.0",
        files=(
            _forecasting.ForecastFile(
                "ett1/D/data-00000-of-00001.arrow",
                "0c16c8197b5a7c343724be7a8e06f97f37538f42167a83e22ca9c9168a4872d0",
                21512,
            ),
        ),
    ),
    _Config(
        source="ett1",
        freq="W",
        domain="Energy",
        n_series=1,
        num_variates=7,
        n_past=0,
        has_med_long=False,
        source_url="https://github.com/zhouhaoyi/ETDataset",
        license="CC BY-ND 4.0",
        files=(
            _forecasting.ForecastFile(
                "ett1/W/data-00000-of-00001.arrow",
                "709b1006a163a518e191961998328f145fd94de1d8beb13cee75985f67152d67",
                4096,
            ),
        ),
        data_freq="W-THU",
    ),
    _Config(
        source="ett2",
        freq="15T",
        domain="Energy",
        n_series=1,
        num_variates=7,
        n_past=0,
        has_med_long=True,
        source_url="https://github.com/zhouhaoyi/ETDataset",
        license="CC BY-ND 4.0",
        files=(
            _forecasting.ForecastFile(
                "ett2/15T/data-00000-of-00001.arrow",
                "f4855128c18f5b4b41056ac28d922cca8fafb1078e44358f73dee79797ec0d7b",
                1952248,
            ),
        ),
    ),
    _Config(
        source="ett2",
        freq="H",
        domain="Energy",
        n_series=1,
        num_variates=7,
        n_past=0,
        has_med_long=True,
        source_url="https://github.com/zhouhaoyi/ETDataset",
        license="CC BY-ND 4.0",
        files=(
            _forecasting.ForecastFile(
                "ett2/H/data-00000-of-00001.arrow",
                "b299fc59b69787345a161c6e643e8c86b6c5b9f0e43afc51632a046e4cc6a3d1",
                488968,
            ),
        ),
    ),
    _Config(
        source="ett2",
        freq="D",
        domain="Energy",
        n_series=1,
        num_variates=7,
        n_past=0,
        has_med_long=False,
        source_url="https://github.com/zhouhaoyi/ETDataset",
        license="CC BY-ND 4.0",
        files=(
            _forecasting.ForecastFile(
                "ett2/D/data-00000-of-00001.arrow",
                "f390b9a99fea9d89ad8dfd716af215617e887d709648eaf706c2b30de800a10b",
                21512,
            ),
        ),
    ),
    _Config(
        source="ett2",
        freq="W",
        domain="Energy",
        n_series=1,
        num_variates=7,
        n_past=0,
        has_med_long=False,
        source_url="https://github.com/zhouhaoyi/ETDataset",
        license="CC BY-ND 4.0",
        files=(
            _forecasting.ForecastFile(
                "ett2/W/data-00000-of-00001.arrow",
                "969d5900e89f8d1bb6ec44782454c42b49db868171bc4906acb0e60c1df7fce1",
                4096,
            ),
        ),
        data_freq="W-THU",
    ),
    _Config(
        source="jena_weather",
        freq="10T",
        domain="Nature",
        n_series=1,
        num_variates=21,
        n_past=0,
        has_med_long=True,
        source_url="https://www.bgc-jena.mpg.de/wetter/weather_data.html",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "jena_weather/10T/data-00000-of-00001.arrow",
                "b2cc351f93268eea352a08cdd76d836711535c6cb157a7f3cf338d9b4db9c700",
                4428400,
            ),
        ),
    ),
    _Config(
        source="jena_weather",
        freq="H",
        domain="Nature",
        n_series=1,
        num_variates=21,
        n_past=0,
        has_med_long=True,
        source_url="https://www.bgc-jena.mpg.de/wetter/weather_data.html",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "jena_weather/H/data-00000-of-00001.arrow",
                "e05536806d1e723c9481c7a37d3897ed9561f92cfc7fb4b26e32657c3627ded7",
                739120,
            ),
        ),
    ),
    _Config(
        source="jena_weather",
        freq="D",
        domain="Nature",
        n_series=1,
        num_variates=21,
        n_past=0,
        has_med_long=False,
        source_url="https://www.bgc-jena.mpg.de/wetter/weather_data.html",
        license="CC BY 4.0",
        files=(
            _forecasting.ForecastFile(
                "jena_weather/D/data-00000-of-00001.arrow",
                "ffe8711480217b1d5133fa5dbfbd4a3184443d4c9a034efe0b9d7ff3a5bbb64e",
                32008,
            ),
        ),
    ),
    _Config(
        source="bitbrains_fast_storage",
        freq="5T",
        domain="Web/CloudOps",
        n_series=1250,
        num_variates=2,
        n_past=5,
        has_med_long=True,
        source_url="https://atlarge-research.com/gwa-t-12/",
        license="not stated (https://atlarge-research.com/gwa-t-12/)",
        files=(
            _forecasting.ForecastFile(
                "bitbrains_fast_storage/5T/data-00000-of-00001.arrow",
                "6100880c2d57ecbfa8bcfc4aa2578c2c98cc68dbe8249c4cbff4e3e291064ff6",
                302478560,
            ),
        ),
    ),
    _Config(
        source="bitbrains_fast_storage",
        freq="H",
        domain="Web/CloudOps",
        n_series=1250,
        num_variates=2,
        n_past=5,
        has_med_long=False,
        source_url="https://atlarge-research.com/gwa-t-12/",
        license="not stated (https://atlarge-research.com/gwa-t-12/)",
        files=(
            _forecasting.ForecastFile(
                "bitbrains_fast_storage/H/data-00000-of-00001.arrow",
                "e8dfb7ba774a767e6b5d97ac4a1522d5367de6601f584adabf4877dca395b75e",
                25312312,
            ),
        ),
    ),
    _Config(
        source="bitbrains_rnd",
        freq="5T",
        domain="Web/CloudOps",
        n_series=500,
        num_variates=2,
        n_past=5,
        has_med_long=True,
        source_url="https://atlarge-research.com/gwa-t-12/",
        license="not stated (https://atlarge-research.com/gwa-t-12/)",
        files=(
            _forecasting.ForecastFile(
                "bitbrains_rnd/5T/data-00000-of-00001.arrow",
                "7aa85eeb0be4086161e88ca3bcf0b2e3f66728bbb30fff203f21db945de96cb3",
                120987992,
            ),
        ),
    ),
    _Config(
        source="bitbrains_rnd",
        freq="H",
        domain="Web/CloudOps",
        n_series=500,
        num_variates=2,
        n_past=5,
        has_med_long=False,
        source_url="https://atlarge-research.com/gwa-t-12/",
        license="not stated (https://atlarge-research.com/gwa-t-12/)",
        files=(
            _forecasting.ForecastFile(
                "bitbrains_rnd/H/data-00000-of-00001.arrow",
                "e03df8db162068b011735209f57eb328499094056a98747290c5048e3ec6e220",
                10107496,
            ),
        ),
    ),
    _Config(
        source="bizitobs_application",
        freq="10S",
        domain="Web/CloudOps",
        n_series=1,
        num_variates=2,
        n_past=35,
        has_med_long=True,
        source_url="https://github.com/BizITObs/BizITObservabilityData",
        license="CDLA-Sharing-1.0",
        files=(
            _forecasting.ForecastFile(
                "bizitobs_application/data-00000-of-00001.arrow",
                "25da2b297f985e7b05351e78916b0094920414deecb48046aa8aa1434ef384f6",
                1309208,
            ),
        ),
    ),
    _Config(
        source="bizitobs_service",
        freq="10S",
        domain="Web/CloudOps",
        n_series=21,
        num_variates=2,
        n_past=34,
        has_med_long=True,
        source_url="https://github.com/BizITObs/BizITObservabilityData",
        license="CDLA-Sharing-1.0",
        files=(
            _forecasting.ForecastFile(
                "bizitobs_service/data-00000-of-00001.arrow",
                "efae4ed71ef351b9fa6a966ade7adbbdbe12b0e16f500e59bce9afe107ddadd4",
                26722280,
            ),
        ),
    ),
    _Config(
        source="bizitobs_l2c",
        freq="5T",
        domain="Web/CloudOps",
        n_series=1,
        num_variates=7,
        n_past=2,
        has_med_long=True,
        source_url="https://github.com/BizITObs/BizITObservabilityData",
        license="CDLA-Sharing-1.0",
        files=(
            _forecasting.ForecastFile(
                "bizitobs_l2c/5T/data-00000-of-00001.arrow",
                "c828c1935de30d897a9bd4ee38aff7853360d3243d2b368e5aab862e68c0e218",
                1152504,
            ),
        ),
    ),
    _Config(
        source="bizitobs_l2c",
        freq="H",
        domain="Web/CloudOps",
        n_series=1,
        num_variates=7,
        n_past=2,
        has_med_long=True,
        source_url="https://github.com/BizITObs/BizITObservabilityData",
        license="CDLA-Sharing-1.0",
        files=(
            _forecasting.ForecastFile(
                "bizitobs_l2c/H/data-00000-of-00001.arrow",
                "0fbdf78cd13228941dd873f3cf0443c8beb70bd40104c1de01582f4e401db2be",
                97560,
            ),
        ),
    ),
)

_tasks: list[_forecasting.ForecastTask] = []
_domain_map: dict[str, str] = {}
for _cfg in _CONFIGS:
    for _task in _expand(_cfg):
        _tasks.append(_task)
        _domain_map[_task.task_id] = _cfg.domain

TASKS: tuple[_forecasting.ForecastTask, ...] = tuple(_tasks)
"""All 97 pinned GIFT-Eval tasks across 55 shared Arrow IPC configs."""

DATASETS: dict[str, _forecasting.ForecastTask] = {
    task.name: task for task in TASKS
}
"""GIFT-Eval tasks keyed by lowercase slug."""

TASKS_BY_ID: dict[str, _forecasting.ForecastTask] = {
    task.task_id: task for task in TASKS
}
"""GIFT-Eval tasks keyed by upstream ``task_id``."""

DOMAIN_MAP: dict[str, str] = _domain_map
"""Mapping from upstream ``task_id`` to GIFT-Eval domain label."""
