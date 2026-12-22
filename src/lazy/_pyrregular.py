# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The 34 ICLR 2026 benchmark datasets of PYRREGULAR.

Each dataset is an HDF5 sparse xarray file hosted on the Hugging Face Hub at
``splandi/pyrregular``, pinned to the commit of ``data-v1`` and verified
against pinned SHA-256 checksums. This module downloads files exclusively
through :func:`huggingface_hub.hf_hub_download` (so ``HF_HUB_OFFLINE`` is
honored) and reads them with :mod:`h5py`, adding no dependencies.
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Any, Literal

import numpy as np
import pandas as pd

from lazy import _checksum
from lazy import _typing

REPO_ID = "splandi/pyrregular"
"""Hugging Face dataset repository holding the PYRREGULAR HDF5 files."""

REVISION = "f416b1b432f248a73323222f2378d0e8433ca6d2"
"""Commit hash of the ``data-v1`` tag on ``splandi/pyrregular``."""

PREFIX = "pyrregular/"
"""Prefix of every PYRREGULAR dataset name in ``load_dataset``."""

SERIES_COLUMN = "series"
"""Feature column holding each row's irregular long-format DataFrame."""

CITATION = (
    "Spinnato & Landi 2026, PYRREGULAR: A Unified Framework for Irregular"
    " Time Series, with Classification Benchmarks, ICLR, arXiv:2505.06047"
)
"""Citation for the PYRREGULAR benchmark."""

_REQUIRED_DIMS: frozenset[str] = frozenset({"ts_id", "signal_id", "time_id"})


@dataclasses.dataclass(frozen=True)
class Table:
    """One dataset from the PYRREGULAR ICLR 2026 benchmark.

    Attributes:
        name: Lowercase dataset key after ``"pyrregular/"``.
        filename: Exact ``.h5`` filename inside ``data_final/``.
        sha256: Pinned 64-character lowercase hex SHA-256 digest.
        n_rows: Number of time series (Table 6 of arXiv:2505.06047v2).
        n_channels: Number of channels (signals).
        n_classes: Number of target classes.
        license: License string from PYRREGULAR's metadata or source terms.
        target: ``ts_id`` coordinate holding the class labels.
        split: ``ts_id`` coordinate holding ``"train"`` / ``"test"`` labels.
        title: Human-readable dataset title (defaults to filename stem).
        task: Always ``"classification"`` for the default benchmark task.
        size_bytes: Exact ``.h5`` file size in bytes at :data:`REVISION`.
    """

    name: str
    filename: str
    sha256: str
    n_rows: int
    n_channels: int
    n_classes: int
    license: str
    target: str = "class_default"
    split: str = "split_default"
    title: str = ""
    task: Literal["classification"] = "classification"
    size_bytes: int = 0

    def __post_init__(self) -> None:
        if not self.title:
            object.__setattr__(self, "title", self.filename.removesuffix(".h5"))

    @property
    def hub_path(self) -> str:
        """Path of the ``.h5`` file inside the Hugging Face repository."""
        return f"data_final/{self.filename}"

    @property
    def url(self) -> str:
        """Pinned Hugging Face Hub page for the ``.h5`` file."""
        return (
            f"https://huggingface.co/datasets/{REPO_ID}/blob/{REVISION}/"
            f"{self.hub_path}"
        )


_UNKNOWN_TSC = "unknown (https://timeseriesclassification.com/)"
_MSRLA_GEOLIFE = (
    "Microsoft Research License Agreement (non-commercial research only;"
    " https://www.microsoft.com/en-us/download/details.aspx?id=52367)"
)
_PLAID_LIC = (
    "CC-BY-4.0 (unconfirmed; https://doi.org/10.6084/m9.figshare.11605074)"
)

_TABLES: tuple[Table, ...] = (
    Table(
        "abf",
        "Abf.h5",
        "a08bd1b162fd77bc9ab13ad6008b67f3bc5111709bf372da61de5da1cac5a9fc",
        930,
        1,
        3,
        "CC-BY-4.0",
        title="Alembics Bowls Flasks",
        size_bytes=2266597,
    ),
    Table(
        "all_gesture_wiimote_x",
        "AllGestureWiimoteX.h5",
        "20f971d855201d849f1e91982a1d9ef0a0935ddd1379cba75aff8022fd452e4b",
        1000,
        1,
        10,
        _UNKNOWN_TSC,
        size_bytes=308562,
    ),
    Table(
        "all_gesture_wiimote_y",
        "AllGestureWiimoteY.h5",
        "7e4347ee4b0f4a38a30782c6863926626c6538d628aa1674e2cbc3cdcd6e91ae",
        1000,
        1,
        10,
        _UNKNOWN_TSC,
        size_bytes=297980,
    ),
    Table(
        "all_gesture_wiimote_z",
        "AllGestureWiimoteZ.h5",
        "0d10d7e0c8d8bac43433b9a31b257e4878d826cda029760c6fbcbeb95bcd380c",
        1000,
        1,
        10,
        _UNKNOWN_TSC,
        size_bytes=306946,
    ),
    Table(
        "animals",
        "Animals.h5",
        "e63a8068c896e8f8305c4c9a72bacac8a5783d1957e07c12b2288912f2576e37",
        102,
        2,
        3,
        "other (https://research.fs.usda.gov/pnw/projects/starkeyproject)",
        size_bytes=144073,
    ),
    Table(
        "asphalt_obstacles_coordinates",
        "AsphaltObstaclesCoordinates.h5",
        "54fbaeafca78d4ddb0808f8fcd9707279e464bcf6ccf0b9eae87c7e49c7d7514",
        781,
        3,
        4,
        _UNKNOWN_TSC,
        size_bytes=5989421,
    ),
    Table(
        "asphalt_pavement_type_coordinates",
        "AsphaltPavementTypeCoordinates.h5",
        "87f43b0aec7e688eaeae9895ec871d9b6d888564246942294a30fe26892fde1a",
        2111,
        3,
        3,
        _UNKNOWN_TSC,
        size_bytes=21066710,
    ),
    Table(
        "asphalt_regularity_coordinates",
        "AsphaltRegularityCoordinates.h5",
        "140864e520c47b08e0b630baf025b19597804a14ffe2069e8d5700537415f999",
        1502,
        3,
        2,
        _UNKNOWN_TSC,
        size_bytes=14783827,
    ),
    Table(
        "character_trajectories",
        "CharacterTrajectories.h5",
        "02aa866760f9a5f3defbea1af8bf55c0768136b564841666c87e77c455fbc94a",
        2858,
        3,
        20,
        "CC-BY-4.0",
        size_bytes=8267325,
    ),
    Table(
        "dodger_loop_day",
        "DodgerLoopDay.h5",
        "eec49e568432628aeaebea221229bbab5bf890e266b3314ec42e269a1eaf22a2",
        158,
        1,
        7,
        "CC-BY-4.0",
        size_bytes=157780,
    ),
    Table(
        "dodger_loop_game",
        "DodgerLoopGame.h5",
        "01903b859f7b99137d56c0f191b5453d9f54628608f62da072ef73df11313b6c",
        158,
        1,
        2,
        "CC-BY-4.0",
        size_bytes=157719,
    ),
    Table(
        "dodger_loop_weekend",
        "DodgerLoopWeekend.h5",
        "64ab3d100f20ddc09d98f4bd31c32e36d6453b1686858908667355af13eeb37d",
        158,
        1,
        2,
        "CC-BY-4.0",
        size_bytes=157670,
    ),
    Table(
        "garment",
        "Garment.h5",
        "bb6dbe6a37691db23a2b2bb70bce1d341e4c84d905a98ed34513fea7a8cef5ca",
        24,
        9,
        2,
        "CC-BY-4.0",
        target="productivity_binary",
        split="split",
        title="Productivity Prediction of Garment Employees",
        size_bytes=40618,
    ),
    Table(
        "geolife_supervised",
        "GeolifeSupervised.h5",
        "eb11b2fbfc61d4aedfc027cac3e03887328e6163c7cb0cace8afdfcb331de3b8",
        5977,
        2,
        11,
        _MSRLA_GEOLIFE,
        title="Geolife Supervised",
        size_bytes=92618387,
    ),
    Table(
        "gesture_mid_air_d1",
        "GestureMidAirD1.h5",
        "cad097cd208b3b9faabefe85acbb827d9e95a8027b61650df7e54882540ba4f2",
        338,
        1,
        26,
        _UNKNOWN_TSC,
        size_bytes=395084,
    ),
    Table(
        "gesture_mid_air_d2",
        "GestureMidAirD2.h5",
        "02bcbab64a1ed20083f9df2e7013198d7e3ec361737304ff20a1f35fedc6366f",
        338,
        1,
        26,
        _UNKNOWN_TSC,
        size_bytes=316486,
    ),
    Table(
        "gesture_mid_air_d3",
        "GestureMidAirD3.h5",
        "5d247708b57be26af0d18ec64605a37715538a46690659b057c959a95fc90710",
        338,
        1,
        26,
        _UNKNOWN_TSC,
        size_bytes=404902,
    ),
    Table(
        "gesture_pebble_z1",
        "GesturePebbleZ1.h5",
        "46edec9299d6ec3fd89dc129fe97ac58f1d3e7c982aa876c579ee7957907520d",
        304,
        1,
        6,
        _UNKNOWN_TSC,
        size_bytes=305273,
    ),
    Table(
        "gesture_pebble_z2",
        "GesturePebbleZ2.h5",
        "27c280c5703066b42a189ee5c2fbdd386d44246b768e724362f9706a93cf98ab",
        304,
        1,
        6,
        _UNKNOWN_TSC,
        size_bytes=307375,
    ),
    Table(
        "insect_wingbeat",
        "InsectWingbeat.h5",
        "6f677dbfa53092271714eb8adb45ab2d05140e5e47ad88524b9aca58d9f2e768",
        50000,
        200,
        10,
        _UNKNOWN_TSC,
        size_bytes=387017571,
    ),
    Table(
        "japanese_vowels",
        "JapaneseVowels.h5",
        "20f1909acb5bba1b680f7ef32f1ea3990ef5d7b9dc54fd1357a23e09c8e3ed06",
        640,
        12,
        9,
        "CC-BY-4.0",
        size_bytes=959462,
    ),
    Table(
        "ldfpa",
        "Ldfpa.h5",
        "876fa3295ae08004de41b11d95a060d104a9966bd7ec90de1029398c03f583cc",
        273,
        12,
        11,
        "CC-BY-4.0",
        target="Activity",
        title="Localization Data for Person Activity",
        size_bytes=4277366,
    ),
    Table(
        "melbourne_pedestrian",
        "MelbournePedestrian.h5",
        "1dcaa1bcbf4349c9c79efb2e95798c2b676ebf92e2b4eb6d7de41107b9f44140",
        3633,
        1,
        10,
        "CC-BY-4.0",
        size_bytes=352308,
    ),
    Table(
        "mimic3",
        "Mimic3.h5",
        "2050a6b459af5c6eb0f4211e26b3a0ec525451d59dac6fc12ad52b1770714953",
        57,
        17,
        2,
        "ODbL-1.0",
        target="y_true",
        split="split",
        title="MIMIC-III Clinical Database Demo",
        size_bytes=264871,
    ),
    Table(
        "plaid",
        "PLAID.h5",
        "d277fd92f5352581cad7dc0248060f208138529d6a7fd1715c2e8f56fccd4541",
        1074,
        1,
        11,
        _PLAID_LIC,
        size_bytes=2748297,
    ),
    Table(
        "pamap2",
        "Pamap2.h5",
        "ea28c7682d51e9f43ce673d5b15375cff111e295f7370fcf315dd51be15cad27",
        124,
        52,
        16,
        "CC-BY-4.0",
        title="PAMAP2 Physical Activity Monitoring",
        size_bytes=889201664,
    ),
    Table(
        "physionet2012",
        "Physionet2012.h5",
        "3a236e007c0a296eac610c671d308b72a97aeed6865c7f7407537fb8f824107f",
        7990,
        37,
        2,
        "ODC-By-1.0",
        target="In-hospital_death",
        title="PhysioNet 2012",
        size_bytes=10894302,
    ),
    Table(
        "physionet2019",
        "Physionet2019.h5",
        "57210ee1da9c2ee6cca3f4bf183f5209e35035d55c3c62cc678f53c180e6f923",
        40334,
        34,
        2,
        "CC-BY-4.0",
        title="PhysioNet 2019",
        size_bytes=31620387,
    ),
    Table(
        "pickup_gesture_wiimote_z",
        "PickupGestureWiimoteZ.h5",
        "7c04ea0ddafcf8f0d1fd6d8103fd3b9e0e17b5764cbbea155d1d96a38a7313ee",
        100,
        1,
        10,
        _UNKNOWN_TSC,
        size_bytes=57980,
    ),
    Table(
        "seabirds",
        "Seabirds.h5",
        "6b9d9f82cf205c73efcb88b4164a2437c9503032c463f8b7a6fa0f12dc831348",
        108,
        4,
        3,
        "CC0-1.0",
        target="species",
        title="GPS Data of Seabirds",
        size_bytes=8542499,
    ),
    Table(
        "shake_gesture_wiimote_z",
        "ShakeGestureWiimoteZ.h5",
        "f0ae691ac3abaeea2087920a502100f00059de774c2f649318ef2598c0a269a6",
        100,
        1,
        10,
        _UNKNOWN_TSC,
        size_bytes=71971,
    ),
    Table(
        "spoken_arabic_digits",
        "SpokenArabicDigits.h5",
        "24535cddd385addfcd187957ef552ef2f570eab2316e3d5c60ede199c3b02167",
        8798,
        13,
        10,
        "CC-BY-4.0",
        size_bytes=24812033,
    ),
    Table(
        "taxi",
        "Taxi.h5",
        "21463a6c138a0ea45558849ba872784fed6d770c2cb941b920408c31e31d330a",
        121312,
        2,
        3,
        "CC-BY-4.0",
        size_bytes=87734232,
    ),
    Table(
        "vehicles",
        "Vehicles.h5",
        "d14c8f61784ed0a75d87fed31b60ef58e83f9f7b77155a242e576145ce225e5f",
        381,
        2,
        2,
        "unknown (https://dl.acm.org/doi/pdf/10.1145/3167132.3167225)",
        size_bytes=2751833,
    ),
)

DATASETS: dict[str, Table] = {table.name: table for table in _TABLES}
"""PYRREGULAR's 34 ICLR 2026 benchmark datasets, keyed by lowercase name."""


def load(
    table: Table, root: pathlib.Path
) -> tuple[pd.DataFrame, pd.Categorical, _typing.BoolArray, dict[str, str]]:
    """Downloads a PYRREGULAR dataset once, verifies SHA-256, and reads it.

    Args:
        table: The dataset entry from :data:`DATASETS`.
        root: Cache root directory (``data_home()``).

    Returns:
        Tuple ``(X, y, is_test, modalities)`` where ``X`` is a single-column
        DataFrame (column :data:`SERIES_COLUMN`, ``dtype=object``) whose
        non-missing cells are long-format DataFrames with columns
        ``("time", "channel", "value")`` (``"channel"`` is a
        :class:`pandas.Categorical`), ``y`` is an unordered
        :class:`pandas.Categorical`, ``is_test`` is a boolean array of shape
        ``(n_series,)``, and ``modalities`` is ``{SERIES_COLUMN: "time"}``.

    Raises:
        OSError: If downloading fails, a checksum mismatches, or the HDF5
            schema does not match the expected layout.
    """
    folder = (root / "pyrregular" / REVISION).resolve()
    path = _cached_file(table, folder)
    return _read_hdf5(path, table)


def _cached_file(table: Table, folder: pathlib.Path) -> pathlib.Path:
    """Returns a checksum-verified local path, downloading if absent."""
    target = folder / table.hub_path
    if target.is_file():
        _verify_sha256(target, table)
        return target
    fetched = _fetch(table, folder)
    try:
        _verify_sha256(fetched, table)
    except OSError:
        fetched.unlink(missing_ok=True)
        raise
    return fetched


def _fetch(table: Table, folder: pathlib.Path) -> pathlib.Path:
    """Downloads one HDF5 file at the pinned Hub commit."""
    import huggingface_hub  # noqa: PLC0415 - kept out of `import lazy`.

    return pathlib.Path(
        huggingface_hub.hf_hub_download(
            repo_id=REPO_ID,
            filename=table.hub_path,
            repo_type="dataset",
            revision=REVISION,
            local_dir=folder,
        )
    )


def _verify_sha256(path: pathlib.Path, table: Table) -> None:
    """Verifies that ``path`` matches ``table.sha256``, caching settled hits."""
    _checksum.verify_path(path, table.sha256, table.filename)


def _decode_attr(value: Any) -> str:
    """Decodes an HDF5 byte or Unicode attribute into a Python string."""
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


def _decode_strings(values: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Decodes byte-string elements to Unicode strings when needed."""
    if values.dtype.kind == "S":
        return np.char.decode(values, "utf-8")
    if values.dtype.kind == "O":
        return np.asarray(
            [
                item.decode("utf-8")
                if isinstance(item, (bytes, np.bytes_))
                else item
                for item in values.tolist()
            ],
            dtype=object,
        )
    return values


def _read_coord(handle: Any, name: str, filename: str) -> np.ndarray[Any, Any]:
    """Reads one ``coords_xarray/<name>`` array using upstream type tags."""
    key = f"coords_xarray/{name}"
    if key not in handle:
        raise OSError(f"{filename}: missing coordinate {name!r} ({key})")
    values = np.asarray(handle[key][:])
    kind = _decode_attr(handle.attrs.get(f"__{name}/type", ""))
    if kind == "M":
        unit = _decode_attr(handle.attrs.get(f"__{name}/unit", "ns"))
        return values.astype(f"datetime64[{unit}]").astype("datetime64[ns]")
    if kind in ("U", "O") or values.dtype.kind == "S":
        return _decode_strings(values)
    return values


def _read_hdf5(
    path: pathlib.Path, table: Table
) -> tuple[pd.DataFrame, pd.Categorical, _typing.BoolArray, dict[str, str]]:
    """Reads a sparse PYRREGULAR HDF5 file into irregular long DataFrames."""
    import h5py  # noqa: PLC0415 - kept out of `import lazy`.

    filename = table.filename
    with h5py.File(path, "r") as handle:
        for key in ("data", "coords", "dims"):
            if key not in handle:
                raise OSError(f"{filename}: missing HDF5 dataset {key!r}")
        if "__shape" not in handle.attrs:
            raise OSError(f"{filename}: missing HDF5 attribute '__shape'")
        data = np.asarray(handle["data"][:], dtype=np.float64)
        coords = np.asarray(handle["coords"][:], dtype=np.intp)
        shape = tuple(int(size) for size in handle.attrs["__shape"])
        dims = tuple(_decode_attr(dim) for dim in handle["dims"][:])
        if (
            len(dims) != 3
            or len(shape) != 3
            or set(dims) != _REQUIRED_DIMS
            or coords.ndim != 2
            or coords.shape[0] != 3
            or coords.shape[1] != data.shape[0]
        ):
            raise OSError(
                f"{filename}: unexpected sparse schema with dims={dims!r},"
                f" shape={shape!r}, coords.shape={coords.shape!r}"
            )
        dim_pos = {dim: pos for pos, dim in enumerate(dims)}
        n_ts = shape[dim_pos["ts_id"]]
        signal_vals = _read_coord(handle, "signal_id", filename)
        time_vals = _read_coord(handle, "time_id", filename)
        y_raw = _read_coord(handle, table.target, filename)
        split_raw = _read_coord(handle, table.split, filename)

    if len(y_raw) != n_ts:
        raise OSError(
            f"{filename}: target coordinate {table.target!r} has length"
            f" {len(y_raw)}, expected {n_ts}"
        )
    if len(split_raw) != n_ts:
        raise OSError(
            f"{filename}: split coordinate {table.split!r} has length"
            f" {len(split_raw)}, expected {n_ts}"
        )
    signal_index = pd.Index(signal_vals)
    if not signal_index.is_unique:
        raise OSError(f"{filename}: signal_id coordinate holds duplicate names")

    y = pd.Categorical(y_raw, ordered=False).remove_unused_categories()
    is_test = np.asarray(
        [_decode_attr(label).strip() == "test" for label in split_raw],
        dtype=bool,
    )

    ts_idx = coords[dim_pos["ts_id"]]
    sig_idx = coords[dim_pos["signal_id"]]
    time_idx = coords[dim_pos["time_id"]]
    order = np.lexsort((sig_idx, time_idx, ts_idx))
    ts_sorted = ts_idx[order]
    sig_cat = pd.Categorical.from_codes(sig_idx[order], categories=signal_index)
    time_sorted = time_vals[time_idx[order]]
    val_sorted = data[order]
    bounds = np.searchsorted(ts_sorted, np.arange(n_ts + 1))
    del coords, ts_idx, sig_idx, time_idx, order, data, ts_sorted

    frames: list[pd.DataFrame | None] = []
    for i in range(n_ts):
        lo = int(bounds[i])
        hi = int(bounds[i + 1])
        if lo == hi:
            frames.append(None)
        else:
            frames.append(
                pd.DataFrame(
                    {
                        "time": time_sorted[lo:hi],
                        "channel": sig_cat[lo:hi],
                        "value": val_sorted[lo:hi],
                    }
                )
            )
    features = pd.DataFrame({SERIES_COLUMN: pd.Series(frames, dtype=object)})
    return features, y, is_test, {SERIES_COLUMN: "time"}
