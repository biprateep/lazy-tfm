# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for RFC 8259 JSON config export and static-allowlist loading."""

import builtins
import importlib
import inspect
import json
import math
import os
import pathlib
import subprocess
import sys
import warnings

import fakes
import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn import base as sklearn_base
from sklearn import cluster
from sklearn import compose
from sklearn import gaussian_process
from sklearn import impute
from sklearn import linear_model
from sklearn import model_selection
from sklearn import pipeline as sk_pipeline
from sklearn import preprocessing
from sklearn import svm
from sklearn import utils as sk_utils
import tiny_classifiers

import lazy
from lazy import augment
from lazy import config as lazy_config
from lazy import encoders
from lazy import image
from lazy import models
from lazy import pipeline
from lazy import spectrum
from lazy import text
from lazy import time as lazy_time


def _json_roundtrip(estimator):
    cfg = lazy.to_config(estimator)
    dumped = json.dumps(cfg, allow_nan=False)
    loaded = json.loads(dumped)
    assert loaded == cfg
    return cfg, dumped, lazy.from_config(loaded)


def _assert_value_equal(actual, expected):
    if isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray)
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        np.testing.assert_array_equal(actual, expected)
        return
    if isinstance(expected, lazy.Grid):
        assert isinstance(actual, lazy.Grid)
        assert actual == expected
        assert actual.normalization == expected.normalization
        np.testing.assert_array_equal(actual.edges, expected.edges)
        return
    if isinstance(expected, pd.Timedelta):
        assert isinstance(actual, pd.Timedelta)
        assert actual == expected
        return
    if isinstance(expected, lazy.Source):
        assert isinstance(actual, lazy.Source)
        _assert_value_equal(actual.encoder, expected.encoder)
        assert actual.method == expected.method
        assert actual.columns == expected.columns
        assert actual.weight == expected.weight
        _assert_value_equal(actual.statistics, expected.statistics)
        return
    if isinstance(expected, encoders.Supervised):
        assert type(actual) is type(expected)
        assert actual == expected
        return
    if isinstance(expected, sklearn_base.BaseEstimator):
        _assert_estimator_equal(actual, expected)
        return
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _assert_value_equal(left, right)
        return
    if isinstance(expected, list):
        assert isinstance(actual, list)
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _assert_value_equal(left, right)
        return
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert list(actual.keys()) == list(expected.keys())
        for key in expected:
            _assert_value_equal(actual[key], expected[key])
        return
    if isinstance(expected, (bool, np.bool_)):
        assert type(actual) is bool
        assert actual == bool(expected)
        return
    if isinstance(expected, (int, np.integer)):
        assert type(actual) is int
        assert actual == int(expected)
        return
    if isinstance(expected, (float, np.floating)):
        assert type(actual) is float
        expected_float = float(expected)
        if math.isnan(expected_float):
            assert math.isnan(actual)
        else:
            assert actual == expected_float
        return
    assert type(actual) is type(expected)
    assert actual == expected


def _assert_estimator_equal(actual, expected):
    assert type(actual) is type(expected)
    actual_params = actual.get_params(deep=False)
    expected_params = expected.get_params(deep=False)
    assert set(actual_params) == set(expected_params)
    for key in expected_params:
        _assert_value_equal(actual_params[key], expected_params[key])


def test_public_exports_and_omissions():
    assert lazy.to_config is lazy_config.to_config
    assert lazy.from_config is lazy_config.from_config
    assert "to_config" in lazy.__all__
    assert "from_config" in lazy.__all__
    assert lazy_config.SCHEMA_VERSION == 1
    assert not hasattr(lazy, "save_config")
    assert not hasattr(lazy, "load_config")
    assert not hasattr(lazy_config, "save_config")
    assert not hasattr(lazy_config, "load_config")


def test_envelope_metadata_and_strict_json():
    est = lazy.LazyPipeline(
        [
            ("scale", preprocessing.StandardScaler()),
            ("model", lazy.LazyModel("tabpfn", n_estimators=4)),
        ]
    )
    cfg, _, restored = _json_roundtrip(est)
    assert set(cfg) == {
        "schema_version",
        "lazy_version",
        "sklearn_version",
        "estimator",
    }
    assert cfg["schema_version"] == 1
    assert cfg["lazy_version"] == lazy.__version__
    assert cfg["sklearn_version"] == sklearn.__version__
    assert cfg["estimator"]["class"] == "lazy.LazyPipeline"
    assert (
        cfg["estimator"]["params"]["steps"][0]["items"][1]["class"]
        == "sklearn.preprocessing.StandardScaler"
    )
    assert (
        cfg["estimator"]["params"]["steps"][1]["items"][1]["class"]
        == "lazy.LazyModel"
    )
    _assert_estimator_equal(restored, est)
    assert restored.transform_input == est.transform_input
    assert type(restored.transform_input) is type(est.transform_input)


@pytest.mark.parametrize(
    "grid",
    [
        lazy.Grid.linear(0.0, 3.0, 50),
        lazy.Grid.linear(0.0, 3.0, 50, normalization="trapezoid"),
        lazy.Grid.from_edges([0.0, 0.05, 0.2, 0.8, 2.5, 10.0]),
        lazy.Grid.from_edges(
            [0.0, 0.05, 0.2, 0.8, 2.5, 10.0], normalization="trapezoid"
        ),
    ],
    ids=[
        "linear-histogram",
        "linear-trapezoid",
        "nonuniform-histogram",
        "nonuniform-trapezoid",
    ],
)
def test_roundtrip_grids(grid):
    est = lazy.LazyModel("tabpfn", y_grid=grid, n_estimators=2)
    _, _, restored = _json_roundtrip(est)
    _assert_estimator_equal(restored, est)


def test_roundtrip_tuple_vs_list_and_encoder_defaults():
    img_enc = image.Pretrained(stretch_percentiles=(2.0, 98.0), cache=True)
    txt_enc = text.Hashing(ngram_range=(1, 3), cache=False)
    spec_enc = spectrum.Statistics(n_bins=8, cache=False)
    pipe = lazy.LazyPipeline(
        [
            ("img", img_enc),
            ("txt", txt_enc),
            ("spec", spec_enc),
            ("clf", lazy.LazyClassifier("tabpfn", n_estimators=2)),
        ],
        transform_input=("X_val",),
    )
    _, _, restored = _json_roundtrip(pipe)
    _assert_estimator_equal(restored, pipe)
    assert isinstance(restored.named_steps["img"].stretch_percentiles, tuple)
    assert isinstance(restored.named_steps["txt"].ngram_range, tuple)
    assert isinstance(restored.transform_input, tuple)

    with_list = lazy.LazyModel("tabpfn", categorical_features=["a", "b"])
    with_tuple = lazy.LazyModel("tabpfn", categorical_features=("a", "b"))
    _, _, r_list = _json_roundtrip(with_list)
    _, _, r_tuple = _json_roundtrip(with_tuple)
    assert isinstance(r_list.categorical_features, list)
    assert isinstance(r_tuple.categorical_features, tuple)


def test_roundtrip_timedeltas():
    resampler = lazy_time.Resample(
        method="bin", step=pd.Timedelta(123456789, unit="ns")
    )
    stats_enc = lazy_time.Statistics(
        n_lags=3,
        lag_range=(pd.Timedelta("-500ms"), pd.Timedelta("2D 3h 4min 5s")),
        cache=False,
    )
    pipe = lazy.LazyPipeline(
        [("resample", resampler), ("stats", stats_enc), ("m", lazy.LazyModel())]
    )
    _, _, restored = _json_roundtrip(pipe)
    _assert_estimator_equal(restored, pipe)


def test_roundtrip_tabularizer_sources_supervised_and_nonstring_keys():
    source = lazy.Source(
        encoder=[augment.Dihedral(), "image"],
        method="pca",
        columns="share",
        weight=2.5,
        statistics=lazy.Source(
            encoder=image.Statistics(n_channels=3, cache=False),
            method="qr",
            columns=8,
        ),
    )
    trainer = encoders.Supervised(
        n_bins=16,
        epochs=5,
        learning_rate=5e-4,
        weight_decay=1e-3,
        batch_size=32,
        validation_fraction=0.1,
        patience=4,
    )
    tab = lazy.Tabularizer(
        columns={
            ("g", "r", "i"): "time",
            "cutout": source,
            "notes": text.Hashing(ngram_range=(2, 4)),
            "custom": encoders.Network(module=None, train=trainer),
            "__lazy_type__": "numeric",
            0: "boolean",
        },
        n_columns=32,
        table=lazy.Source(method="corr", columns="share", weight=1.0),
        statistics=True,
        weights="equal",
        reducer=encoders.AdaptiveReducer(
            network="mlp",
            architecture="shared",
            hidden=16,
            n_steps=10,
            random_state=7,
        ),
        noise_floor=True,
        remainder="infer",
        categorical_encoder=preprocessing.OneHotEncoder(
            handle_unknown="ignore"
        ),
        random_state=11,
    )
    _, _, restored = _json_roundtrip(tab)
    _assert_estimator_equal(restored, tab)
    assert ("g", "r", "i") in restored.columns
    assert restored.columns["__lazy_type__"] == "numeric"
    assert restored.columns[0] == "boolean"
    assert isinstance(restored.columns["cutout"], lazy.Source)
    assert isinstance(restored.columns["custom"].train, encoders.Supervised)


def test_roundtrip_class_prior_and_ensemble():
    ens = lazy.LazyEnsembleModel(
        [
            "tabpfn",
            lazy.LazyModel("tabfm", n_estimators=2),
            lazy.make_pipeline(
                preprocessing.StandardScaler(),
                lazy.LazyClassifier("tabicl", n_estimators=2),
            ),
        ],
        pooling="geometric",
        weights=[0.2, 0.3, 0.5],
        class_prior={0: 0.2, 1: 0.8},
        task="classification",
        random_state=3,
    )
    _, _, restored = _json_roundtrip(ens)
    _assert_estimator_equal(restored, ens)
    assert restored.class_prior == {0: 0.2, 1: 0.8}
    assert all(isinstance(k, int) for k in restored.class_prior)

    cal = lazy.CalibratedClassifier(
        lazy.LazyClassifier("tabpfn", n_estimators=2),
        method="bcts",
        conformal="aps",
        class_prior={np.int64(0): 0.25, np.int64(1): 0.75},
        random_state=5,
    )
    _, _, restored_cal = _json_roundtrip(cal)
    assert restored_cal.class_prior == {0: 0.25, 1: 0.75}
    assert all(isinstance(k, int) for k in restored_cal.class_prior)
    _assert_estimator_equal(restored_cal.estimator, cal.estimator)

    str_prior = lazy.LazyClassifier(
        "tabpfn", class_prior={"a": 0.4, "b": 0.6}, n_estimators=2
    )
    _, _, restored_str = _json_roundtrip(str_prior)
    _assert_estimator_equal(restored_str, str_prior)


@pytest.mark.parametrize(
    "arr",
    [
        np.array([0.1, 0.2, 0.3], dtype=np.float64),
        np.array([0.1, 0.2], dtype=np.float32),
        np.array([1.0, -2.5], dtype=np.float16),
        np.array([[1, 2], [3, 4]], dtype=np.int32),
        np.array([0, 255], dtype=np.uint8),
        np.array([True, False, True], dtype=np.bool_),
        np.array(["alpha", "beta"], dtype="<U5"),
        np.array(3.5, dtype=np.float64),
        np.empty((0, 3), dtype=np.float64),
        np.empty((2, 0), dtype=np.int64),
        np.array([0.0, np.nan, np.inf, -np.inf], dtype=np.float64),
        np.array([[1.0, np.nan], [-np.inf, np.inf]], dtype=np.float32),
        np.array([np.nan, np.inf, -np.inf, 2.5], dtype=np.float16),
        np.array(np.nan, dtype=np.float64),
    ],
    ids=[
        "float64",
        "float32",
        "float16",
        "int32-2d",
        "uint8",
        "bool",
        "unicode",
        "scalar-0d",
        "empty-0x3",
        "empty-2x0",
        "float64-nonfinite",
        "float32-nonfinite",
        "float16-nonfinite",
        "scalar-0d-nan",
    ],
)
def test_roundtrip_ndarrays(arr):
    est = lazy.LazyModel("tabpfn", y_grid=arr)
    _, _, restored = _json_roundtrip(est)
    _assert_estimator_equal(restored, est)


def test_roundtrip_numpy_scalars():
    est = lazy.LazyModel(
        "tabpfn",
        n_estimators=np.int64(4),
        softmax_temperature=np.float64(0.75),
        feature_shuffle=np.bool_(False),
    )
    _, _, restored = _json_roundtrip(est)
    assert restored.n_estimators == 4
    assert type(restored.n_estimators) is int
    assert restored.softmax_temperature == 0.75
    assert type(restored.softmax_temperature) is float
    assert restored.feature_shuffle is False
    assert type(restored.feature_shuffle) is bool


def test_roundtrip_nonfinite_floats_and_estimators():
    for raw, tag_val in (
        (float("nan"), "nan"),
        (float("inf"), "inf"),
        (float("-inf"), "-inf"),
        (np.float64("nan"), "nan"),
        (np.float32("-inf"), "-inf"),
        (np.float16("inf"), "inf"),
    ):
        est = lazy.LazyModel("tabpfn", softmax_temperature=raw)
        cfg, _, restored = _json_roundtrip(est)
        assert cfg["estimator"]["params"]["softmax_temperature"] == {
            "__lazy_type__": "float",
            "value": tag_val,
        }
        expected = float(raw)
        actual = restored.softmax_temperature
        assert type(actual) is float
        if math.isnan(expected):
            assert math.isnan(actual)
        else:
            assert actual == expected

    nonfinite_estimators = [
        impute.SimpleImputer(),
        impute.KNNImputer(),
        impute.MissingIndicator(),
        preprocessing.OrdinalEncoder(),
        cluster.OPTICS(),
        linear_model.RANSACRegressor(),
        model_selection.GridSearchCV(
            preprocessing.StandardScaler(), {"with_mean": [True, False]}
        ),
    ]
    # IterativeImputer is experimental (raises ImportError from __getattr__
    # unless enabled) in older scikit-learn releases allowed by lazy.
    if "IterativeImputer" in vars(impute):
        nonfinite_estimators.append(impute.IterativeImputer())
    for est in nonfinite_estimators:
        _, _, restored = _json_roundtrip(est)
        _assert_estimator_equal(restored, est)


def test_roundtrip_sklearn_meta_estimators():
    meta_estimators = [
        sk_pipeline.Pipeline([("s", preprocessing.StandardScaler())]),
        compose.ColumnTransformer(
            [("num", preprocessing.StandardScaler(), [0, 1])]
        ),
        sk_pipeline.FeatureUnion([("s", preprocessing.StandardScaler())]),
        compose.TransformedTargetRegressor(
            regressor=linear_model.Ridge(alpha=2.0),
            transformer=preprocessing.StandardScaler(),
        ),
        model_selection.GridSearchCV(
            linear_model.Ridge(), param_grid={"alpha": [0.1, 1.0]}
        ),
        model_selection.RandomizedSearchCV(
            linear_model.Ridge(),
            param_distributions={"alpha": [0.1, 1.0, 10.0]},
            n_iter=2,
            random_state=0,
        ),
    ]
    for est in meta_estimators:
        _, _, restored = _json_roundtrip(est)
        _assert_estimator_equal(restored, est)


def test_allowlist_covers_sklearn_and_lazy_without_importing_torch():
    code = (
        "import sys, lazy; from lazy import config; "
        "allowed = config._allowlist(); "
        "canonical = config._canonical_paths(); "
        "assert 'torch' not in sys.modules; "
        "print(len(allowed), len(canonical))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    n_allowed, n_canonical = map(int, proc.stdout.strip().split())
    assert n_allowed >= n_canonical > 200

    allowed = lazy_config._allowlist()
    canonical = lazy_config._canonical_paths()
    for _, cls in sk_utils.all_estimators():
        assert cls in canonical
        assert allowed[canonical[cls]] is cls

    for name in (
        "Pipeline",
        "ColumnTransformer",
        "FeatureUnion",
        "TransformedTargetRegressor",
        "GridSearchCV",
        "RandomizedSearchCV",
    ):
        assert any(cls.__name__ == name for cls in allowed.values())

    for mod in (
        lazy,
        augment,
        lazy.calibration,
        encoders,
        image,
        models,
        pipeline,
        spectrum,
        text,
        lazy_time,
    ):
        for name in mod.__all__:
            obj = getattr(mod, name)
            if (
                inspect.isclass(obj)
                and issubclass(obj, sklearn_base.BaseEstimator)
                and not inspect.isabstract(obj)
            ):
                assert obj in canonical
                assert allowed[canonical[obj]] is obj


def test_canonical_public_paths_and_private_paths_refused():
    allowed = lazy_config._allowlist()
    canonical = lazy_config._canonical_paths()

    for path in allowed:
        assert not any(part.startswith("_") for part in path.split(".")), path
    for path in canonical.values():
        assert not any(part.startswith("_") for part in path.split(".")), path

    assert canonical[lazy.LazyModel] == "lazy.LazyModel"
    assert canonical[lazy.Tabularizer] == "lazy.Tabularizer"
    assert canonical[lazy.LazyPipeline] == "lazy.LazyPipeline"
    assert (
        canonical[preprocessing.StandardScaler]
        == "sklearn.preprocessing.StandardScaler"
    )
    assert canonical[svm.LinearSVC] == "sklearn.svm.LinearSVC"
    assert (
        canonical[encoders.AdaptiveReducer] == "lazy.encoders.AdaptiveReducer"
    )

    # Secondary public paths still reconstruct cleanly.
    for secondary, expected_cls in (
        ("lazy.models.LazyModel", lazy.LazyModel),
        ("lazy.encoders.Tabularizer", lazy.Tabularizer),
        ("lazy.pipeline.LazyPipeline", lazy.LazyPipeline),
    ):
        restored = lazy.from_config(
            {
                "schema_version": 1,
                "estimator": {"class": secondary, "params": {}},
            }
            if expected_cls is not lazy.LazyPipeline
            else {
                "schema_version": 1,
                "estimator": {
                    "class": secondary,
                    "params": {
                        "steps": [
                            {
                                "__lazy_type__": "tuple",
                                "items": [
                                    "m",
                                    {
                                        "__lazy_type__": "estimator",
                                        "class": "lazy.models.LazyModel",
                                        "params": {},
                                    },
                                ],
                            }
                        ]
                    },
                },
            }
        )
        assert type(restored) is expected_cls

    # Private module paths are never written and are refused on load.
    for private_path in (
        "sklearn.preprocessing._data.StandardScaler",
        "lazy.models.lazy_model.LazyModel",
        "lazy.encoders._adaptive.AdaptiveReducer",
    ):
        with pytest.raises(ValueError, match="not in the static estimator"):
            lazy.from_config(
                {
                    "schema_version": 1,
                    "estimator": {"class": private_path, "params": {}},
                }
            )


def test_all_default_estimators_roundtrip():
    canonical = lazy_config._canonical_paths()
    ok = 0
    no_default = 0
    refused: dict[str, str] = {}
    for cls, class_path in sorted(canonical.items(), key=lambda item: item[1]):
        if cls is lazy_time.Spectrum:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                est = cls()
                _, _, restored = _json_roundtrip(est)
            _assert_estimator_equal(restored, est)
            ok += 1
            continue
        try:
            est = cls()
        except TypeError:
            no_default += 1
            continue
        try:
            _, _, restored = _json_roundtrip(est)
        except TypeError as err:
            refused[cls.__name__] = str(err)
            continue
        _assert_estimator_equal(restored, est)
        ok += 1

    assert ok > 180
    assert no_default > 0
    assert set(refused) == {
        "FeatureAgglomeration",
        "GenericUnivariateSelect",
        "SelectFdr",
        "SelectFpr",
        "SelectFwe",
        "SelectKBest",
        "SelectPercentile",
    }
    for name, message in refused.items():
        assert "callable" in message, f"{name}: {message}"


def test_gaussian_process_kernel_refused():
    est = gaussian_process.GaussianProcessRegressor(
        kernel=gaussian_process.kernels.RBF()
    )
    with pytest.raises(TypeError, match=r"estimator\.params\.kernel"):
        lazy.to_config(est)


def test_bit_identical_cpu_predictions_after_roundtrip(monkeypatch, tmp_path):
    pytest.importorskip("tabpfn")
    fakes.install("tabpfn", monkeypatch)
    rng = np.random.default_rng(17)
    X_train = rng.normal(size=(40, 4))
    y_train = np.sin(X_train[:, 0]) + 0.1 * X_train[:, 1]
    X_test = rng.normal(size=(15, 4))

    settings = {**fakes.settings("tabpfn"), "device": "cpu", "progress": False}
    est = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        lazy.LazyModel("tabpfn", **settings),
    )
    _, _, restored = _json_roundtrip(est)

    est.fit(X_train, y_train)
    restored.fit(X_train, y_train)

    grid = lazy.Grid.linear(float(y_train.min()), float(y_train.max()), 32)
    np.testing.assert_array_equal(
        restored.predict_proba(X_test, grid),
        est.predict_proba(X_test, grid),
    )
    np.testing.assert_array_equal(
        restored.predict(X_test),
        est.predict(X_test),
    )

    tiny_classifiers.install_tabpfn(monkeypatch, tmp_path)
    y_cls = np.array(["cat" if val > 0 else "dog" for val in y_train])
    clf = lazy.LazyClassifier(
        "tabpfn",
        class_prior={"cat": 0.3, "dog": 0.7},
        **settings,
    )
    _, _, clf_restored = _json_roundtrip(clf)
    clf.fit(X_train, y_cls)
    clf_restored.fit(X_train, y_cls)
    np.testing.assert_array_equal(
        clf_restored.predict_proba(X_test),
        clf.predict_proba(X_test),
    )


def test_fitted_sentinel_never_leaks_into_config(monkeypatch, tmp_path):
    pytest.importorskip("tabpfn")
    tiny_classifiers.install_tabpfn(monkeypatch, tmp_path)
    sentinel = "SUPER_SECRET_SENTINEL_VALUE_753"
    rng = np.random.default_rng(23)
    X = pd.DataFrame(
        {
            f"{sentinel}_num": rng.normal(size=30),
            "other": rng.normal(size=30),
            f"{sentinel}_cat": pd.Categorical(
                [sentinel if i % 2 == 0 else "other_cls" for i in range(30)]
            ),
        }
    )
    y = np.array([sentinel if i % 2 == 0 else "alt" for i in range(30)])
    settings = {**fakes.settings("tabpfn"), "device": "cpu", "progress": False}
    pipe = lazy.LazyPipeline(
        [
            ("tab", lazy.Tabularizer(n_columns=6, remainder="passthrough")),
            ("clf", lazy.LazyClassifier("tabpfn", **settings)),
        ]
    )
    pipe.fit(X, y)
    dumped = json.dumps(lazy.to_config(pipe), allow_nan=False)
    assert sentinel not in dumped

    calibrated = lazy.CalibratedClassifier.from_fitted(pipe)
    dumped_cal = json.dumps(lazy.to_config(calibrated), allow_nan=False)
    assert sentinel not in dumped_cal


@pytest.mark.parametrize(
    "forged_class",
    [
        "subprocess.Popen",
        "os.system",
        "never_imported_sentinel_753.Payload",
    ],
)
def test_forged_class_refused_without_import(monkeypatch, forged_class):
    cfg = {
        "schema_version": 1,
        "lazy_version": lazy.__version__,
        "sklearn_version": sklearn.__version__,
        "estimator": {"class": forged_class, "params": {}},
    }
    real_import = builtins.__import__
    real_import_module = importlib.import_module
    # Warm allowlist so only from_config's lookup path is guarded.
    lazy_config._allowlist()

    def forbid_import_module(name, *args, **kwargs):
        raise AssertionError(f"dynamic import_module attempted: {name}")

    def forbid_dynamic_import(name, *args, **kwargs):
        if name.startswith(("subprocess", "never_imported_sentinel_753")):
            raise AssertionError(f"dynamic __import__ attempted: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", forbid_import_module)
    monkeypatch.setattr(builtins, "__import__", forbid_dynamic_import)
    with pytest.raises(ValueError, match="not in the static estimator"):
        lazy.from_config(cfg)
    monkeypatch.setattr(importlib, "import_module", real_import_module)
    assert "never_imported_sentinel_753" not in sys.modules


@pytest.mark.parametrize(
    "bad_cfg",
    [
        {"estimator": {"class": "lazy.LazyModel", "params": {}}},
        {
            "schema_version": 99,
            "estimator": {"class": "lazy.LazyModel", "params": {}},
        },
        {
            "schema_version": True,
            "estimator": {"class": "lazy.LazyModel", "params": {}},
        },
        {
            "schema_version": 1,
            "extra": "nope",
            "estimator": {"class": "lazy.LazyModel", "params": {}},
        },
        {
            "schema_version": 1,
            "lazy_version": 123,
            "estimator": {"class": "lazy.LazyModel", "params": {}},
        },
        {"schema_version": 1},
        {
            "schema_version": 1,
            "estimator": {
                "class": "lazy.LazyModel",
                "params": {"y_grid": {"__lazy_type__": "bogus"}},
            },
        },
    ],
)
def test_malformed_envelope_and_unknown_tag_refused(bad_cfg):
    with pytest.raises(ValueError):
        lazy.from_config(bad_cfg)


def test_unknown_param_with_version_mismatch_names_both_versions():
    # Matching versions omit the version-mismatch suffix.
    same_cfg = lazy.to_config(preprocessing.StandardScaler())
    same_cfg["estimator"]["params"]["future_param"] = 1
    with pytest.raises(TypeError, match="future_param") as same_exc:
        lazy.from_config(same_cfg)
    assert "config recorded" not in str(same_exc.value)

    # Top-level and nested scikit-learn version mismatch.
    sk_cfg = lazy.to_config(
        lazy.LazyPipeline([("scale", preprocessing.StandardScaler())])
    )
    sk_cfg["sklearn_version"] = "9.9.0"
    sk_cfg["estimator"]["params"]["steps"][0]["items"][1]["params"][
        "future_param"
    ] = 1
    with pytest.raises(TypeError) as sk_exc:
        lazy.from_config(sk_cfg)
    msg = str(sk_exc.value)
    assert "future_param" in msg
    assert "sklearn_version='9.9.0'" in msg
    assert f"installed {sklearn.__version__!r}" in msg

    # lazy version mismatch (use Tabularizer, which has no **kwargs).
    lazy_cfg = lazy.to_config(lazy.Tabularizer())
    lazy_cfg["lazy_version"] = "9.9.0"
    lazy_cfg["estimator"]["params"]["future_param"] = 1
    with pytest.raises(TypeError) as lazy_exc:
        lazy.from_config(lazy_cfg)
    lazy_msg = str(lazy_exc.value)
    assert "future_param" in lazy_msg
    assert "lazy_version='9.9.0'" in lazy_msg
    assert f"installed {lazy.__version__!r}" in lazy_msg


@pytest.mark.parametrize(
    "bad_value", [float("inf"), float("-inf"), float("nan")]
)
def test_bare_nonfinite_floats_refused_on_load(bad_value):
    cfg = {
        "schema_version": 1,
        "estimator": {
            "class": "lazy.LazyModel",
            "params": {"softmax_temperature": bad_value},
        },
    }
    with pytest.raises(
        ValueError, match=r"estimator\.params\.softmax_temperature"
    ):
        lazy.from_config(cfg)

    arr_cfg = {
        "schema_version": 1,
        "estimator": {
            "class": "lazy.LazyModel",
            "params": {
                "y_grid": {
                    "__lazy_type__": "ndarray",
                    "dtype": "float64",
                    "shape": [2],
                    "values": [0.0, bad_value],
                }
            },
        },
    }
    with pytest.raises(ValueError, match=r"estimator\.params\.y_grid\.values"):
        lazy.from_config(arr_cfg)

    grid_cfg = {
        "schema_version": 1,
        "estimator": {
            "class": "lazy.LazyModel",
            "params": {
                "y_grid": {
                    "__lazy_type__": "grid",
                    "edges": [0.0, bad_value, 2.0],
                    "normalization": "histogram",
                }
            },
        },
    }
    with pytest.raises(ValueError, match=r"estimator\.params\.y_grid\.edges"):
        lazy.from_config(grid_cfg)


def test_malformed_float_tag_and_nonfinite_grid_refused():
    for bad_tag in (
        {"__lazy_type__": "float", "value": "bogus"},
        {"__lazy_type__": "float", "value": "nan", "extra": 1},
        {"__lazy_type__": "float"},
    ):
        cfg = {
            "schema_version": 1,
            "estimator": {
                "class": "lazy.LazyModel",
                "params": {"softmax_temperature": bad_tag},
            },
        }
        with pytest.raises(
            ValueError, match=r"estimator\.params\.softmax_temperature"
        ):
            lazy.from_config(cfg)

    # Tagged non-finite float is rejected inside Grid edges and int ndarrays.
    for param_val in (
        {
            "__lazy_type__": "grid",
            "edges": [0.0, {"__lazy_type__": "float", "value": "nan"}, 2.0],
            "normalization": "histogram",
        },
        {
            "__lazy_type__": "ndarray",
            "dtype": "int64",
            "shape": [1],
            "values": [{"__lazy_type__": "float", "value": "nan"}],
        },
        {
            "__lazy_type__": "ndarray",
            "dtype": "float64",
            "shape": [1],
            "values": [{"__lazy_type__": "tuple", "items": [1.0]}],
        },
    ):
        cfg = {
            "schema_version": 1,
            "estimator": {
                "class": "lazy.LazyModel",
                "params": {"y_grid": param_val},
            },
        }
        with pytest.raises(ValueError, match=r"estimator\.params\.y_grid"):
            lazy.from_config(cfg)


def test_torch_module_refused_with_full_path_without_importing_torch():
    fake_base = type("Module", (), {"__module__": "torch.nn.modules.module"})
    fake_net = type("TinyNet", (fake_base,), {"__module__": "user_mod"})()
    pipe = lazy.LazyPipeline(
        [
            ("red", encoders.AdaptiveReducer(network=fake_net)),
            ("m", lazy.LazyModel("tabpfn")),
        ]
    )
    with pytest.raises(
        TypeError, match=r"estimator\.params\.steps\[0\]\[1\]\.params\.network"
    ):
        lazy.to_config(pipe)

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        real_net = torch_mod.nn.Linear(2, 2)
        pipe_real = lazy.LazyPipeline(
            [
                ("red", encoders.AdaptiveReducer(network=real_net)),
                ("m", lazy.LazyModel("tabpfn")),
            ]
        )
        with pytest.raises(
            TypeError,
            match=r"estimator\.params\.steps\[0\]\[1\]\.params\.network",
        ):
            lazy.to_config(pipe_real)


def test_callables_memory_and_rng_refused_with_full_path(tmp_path):
    def custom_preprocess(x):
        return x

    est_fn = encoders.Network(module=None, preprocess=custom_preprocess)
    with pytest.raises(TypeError, match=r"estimator\.params\.preprocess"):
        lazy.to_config(est_fn)

    est_cls = lazy.Tabularizer(categorical_encoder=preprocessing.OneHotEncoder)
    with pytest.raises(
        TypeError, match=r"estimator\.params\.categorical_encoder"
    ):
        lazy.to_config(est_cls)

    mem = joblib.Memory(location=str(tmp_path), verbose=0)
    pipe_mem = lazy.LazyPipeline(
        [("s", preprocessing.StandardScaler()), ("m", lazy.LazyModel())],
        memory=mem,
    )
    with pytest.raises(TypeError, match=r"estimator\.params\.memory"):
        lazy.to_config(pipe_mem, include_paths=True)

    for rng_obj in (np.random.default_rng(0), np.random.RandomState(0)):
        est_rng = lazy.LazyModel("tabpfn", random_state=rng_obj)
        with pytest.raises(TypeError, match=r"estimator\.params\.random_state"):
            lazy.to_config(est_rng)


@pytest.mark.parametrize(
    "bad_arr",
    [
        np.array([{"a": 1}], dtype=object),
        np.array([1 + 2j], dtype=np.complex128),
        np.array([b"abc"], dtype="S3"),
    ],
    ids=["object", "complex", "bytes"],
)
def test_unsupported_ndarray_dtypes_refused(bad_arr):
    est = lazy.LazyModel("tabpfn", y_grid=bad_arr)
    with pytest.raises(TypeError, match=r"estimator\.params\.y_grid"):
        lazy.to_config(est)


def test_forged_ndarray_and_mapping_errors_on_load():
    bad_dtype = {
        "schema_version": 1,
        "estimator": {
            "class": "lazy.LazyModel",
            "params": {
                "y_grid": {
                    "__lazy_type__": "ndarray",
                    "dtype": "object",
                    "shape": [1],
                    "values": [1],
                }
            },
        },
    }
    with pytest.raises(ValueError, match=r"unsupported ndarray dtype"):
        lazy.from_config(bad_dtype)

    bad_shape = {
        "schema_version": 1,
        "estimator": {
            "class": "lazy.LazyModel",
            "params": {
                "y_grid": {
                    "__lazy_type__": "ndarray",
                    "dtype": "float64",
                    "shape": [2],
                    "values": [1.0],
                }
            },
        },
    }
    with pytest.raises(ValueError, match=r"does not match shape"):
        lazy.from_config(bad_shape)

    dup_key = {
        "schema_version": 1,
        "estimator": {
            "class": "lazy.LazyModel",
            "params": {
                "class_prior": {
                    "__lazy_type__": "mapping",
                    "entries": [[1, 0.4], [True, 0.6]],
                }
            },
        },
    }
    with pytest.raises(ValueError, match=r"duplicate mapping key"):
        lazy.from_config(dup_key)

    unhashable_key = {
        "schema_version": 1,
        "estimator": {
            "class": "lazy.LazyModel",
            "params": {
                "class_prior": {
                    "__lazy_type__": "mapping",
                    "entries": [[[1, 2], 1.0]],
                }
            },
        },
    }
    with pytest.raises(ValueError, match=r"not hashable"):
        lazy.from_config(unhashable_key)

    bad_dtype_cls = {
        "schema_version": 1,
        "estimator": {
            "class": "lazy.LazyModel",
            "params": {"y_grid": {"__lazy_type__": "dtype", "name": "object"}},
        },
    }
    with pytest.raises(ValueError, match=r"unsupported scalar dtype class"):
        lazy.from_config(bad_dtype_cls)


def test_local_cache_and_memory_paths_gated_by_include_paths(tmp_path):
    cache_dir = tmp_path / "emb_cache"
    mem_dir = tmp_path / "pipe_mem"

    for cache_val in (str(cache_dir), pathlib.Path(cache_dir)):
        enc = image.Statistics(cache=cache_val)
        with pytest.raises(ValueError, match=r"estimator\.params\.cache"):
            lazy.to_config(enc)
        cfg = lazy.to_config(enc, include_paths=True)
        restored = lazy.from_config(json.loads(json.dumps(cfg)))
        assert restored.cache == str(cache_dir)

    for mem_val in (str(mem_dir), pathlib.Path(mem_dir)):
        pipe = lazy.LazyPipeline(
            [("s", preprocessing.StandardScaler()), ("m", lazy.LazyModel())],
            memory=mem_val,
        )
        with pytest.raises(ValueError, match=r"estimator\.params\.memory"):
            lazy.to_config(pipe)
        cfg = lazy.to_config(pipe, include_paths=True)
        restored = lazy.from_config(json.loads(json.dumps(cfg)))
        assert restored.memory == str(mem_dir)

    # Boolean, empty string, and None values remain allowed by default.
    assert (
        lazy.from_config(lazy.to_config(image.Statistics(cache=True))).cache
        is True
    )
    assert (
        lazy.from_config(lazy.to_config(image.Statistics(cache=False))).cache
        is False
    )
    assert (
        lazy.from_config(lazy.to_config(image.Statistics(cache=""))).cache == ""
    )
    assert (
        lazy.from_config(
            lazy.to_config(
                lazy.LazyPipeline([("m", lazy.LazyModel())], memory=None)
            )
        ).memory
        is None
    )


def test_cycle_and_custom_estimator_refused():
    shared = preprocessing.StandardScaler()
    pipe = lazy.LazyPipeline(
        [("a", shared), ("b", shared), ("m", lazy.LazyModel())]
    )
    _, _, restored = _json_roundtrip(pipe)
    _assert_estimator_equal(restored, pipe)

    cyclic_list = []
    cyclic_list.append(cyclic_list)
    est = lazy.LazyModel("tabpfn", categorical_features=cyclic_list)
    with pytest.raises(ValueError, match="cyclic reference"):
        lazy.to_config(est)

    class CustomEstimator(sklearn_base.BaseEstimator):
        def __init__(self, alpha=1.0):
            self.alpha = alpha

    with pytest.raises(ValueError, match="not in the static estimator"):
        lazy.to_config(CustomEstimator())


def _assert_splitter_equal(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, model_selection.PredefinedSplit):
        assert actual.test_fold.dtype == expected.test_fold.dtype
        assert actual.test_fold.shape == expected.test_fold.shape
        np.testing.assert_array_equal(actual.test_fold, expected.test_fold)
        np.testing.assert_array_equal(
            actual.unique_folds, expected.unique_folds
        )
        return
    if hasattr(expected, "cvargs"):
        assert actual.cvargs == expected.cvargs
        assert actual.n_repeats == expected.n_repeats
        assert actual.random_state == expected.random_state
        return
    for name, value in vars(expected).items():
        if not name.startswith("_"):
            _assert_value_equal(getattr(actual, name), value)


def _all_nondefault_splitters():
    return [
        model_selection.KFold(n_splits=4, shuffle=True, random_state=7),
        model_selection.StratifiedKFold(
            n_splits=4, shuffle=True, random_state=11
        ),
        model_selection.GroupKFold(n_splits=3, shuffle=True, random_state=13),
        model_selection.StratifiedGroupKFold(
            n_splits=3, shuffle=True, random_state=17
        ),
        model_selection.TimeSeriesSplit(
            n_splits=4, max_train_size=12, test_size=3, gap=2
        ),
        model_selection.PredefinedSplit(test_fold=[0, 0, -1, 1, 1, 2]),
        model_selection.LeaveOneOut(),
        model_selection.LeavePOut(p=2),
        model_selection.LeaveOneGroupOut(),
        model_selection.LeavePGroupsOut(n_groups=2),
        model_selection.ShuffleSplit(
            n_splits=4, test_size=0.25, train_size=0.5, random_state=19
        ),
        model_selection.GroupShuffleSplit(
            n_splits=3, test_size=2, train_size=3, random_state=23
        ),
        model_selection.StratifiedShuffleSplit(
            n_splits=3, test_size=0.2, train_size=0.6, random_state=29
        ),
        model_selection.RepeatedKFold(n_splits=3, n_repeats=4, random_state=31),
        model_selection.RepeatedStratifiedKFold(
            n_splits=3, n_repeats=2, random_state=37
        ),
    ]


def test_splitter_allowlist_covers_public_sklearn_without_torch():
    code = (
        "import sys; from lazy import config; "
        "allowed = config._splitter_allowlist(); "
        "canonical = config._splitter_canonical_paths(); "
        "assert 'torch' not in sys.modules; "
        "print(len(allowed), len(canonical))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    n_allowed, n_canonical = map(int, proc.stdout.strip().split())
    assert n_allowed == n_canonical == 15

    allowed = lazy_config._splitter_allowlist()
    canonical = lazy_config._splitter_canonical_paths()
    nondefault = _all_nondefault_splitters()
    assert {type(sp) for sp in nondefault} == set(canonical)
    for path, cls in allowed.items():
        assert not any(part.startswith("_") for part in path.split("."))
        assert canonical[cls] == path
    assert model_selection.BaseCrossValidator not in canonical
    assert model_selection.BaseShuffleSplit not in canonical


@pytest.mark.parametrize(
    "splitter",
    _all_nondefault_splitters(),
    ids=lambda sp: type(sp).__name__,
)
def test_roundtrip_all_allowlisted_cv_splitters(splitter):
    ens = lazy.LazyEnsembleModel(
        [lazy.LazyModel("tabpfn"), lazy.LazyModel("tabfm")],
        weights="auto",
        validation=splitter,
    )
    cfg_ens, _, restored_ens = _json_roundtrip(ens)
    val_node = cfg_ens["estimator"]["params"]["validation"]
    assert val_node["__lazy_type__"] == "cv_splitter"
    assert val_node["class"] == (
        f"sklearn.model_selection.{type(splitter).__name__}"
    )
    _assert_splitter_equal(restored_ens.validation, splitter)

    tab = lazy.Tabularizer(validation=splitter)
    cfg_tab, _, restored_tab = _json_roundtrip(tab)
    assert cfg_tab["estimator"]["params"]["validation"] == val_node
    _assert_splitter_equal(restored_tab.validation, splitter)


def test_cv_splitter_negative_cases():
    class CustomCV(model_selection.BaseCrossValidator):
        def get_n_splits(self, X=None, y=None, groups=None):
            return 2

        def split(self, X, y=None, groups=None):
            yield np.array([0]), np.array([1])

    class SubclassKFold(model_selection.KFold):
        pass

    for bad_cv in (CustomCV(), SubclassKFold(n_splits=3)):
        est = lazy.LazyEnsembleModel(
            [lazy.LazyModel("tabpfn"), lazy.LazyModel("tabfm")],
            weights="auto",
            validation=bad_cv,
        )
        expected_msg = (
            r"^estimator\.params\.validation: unsupported type "
            f"{type(bad_cv).__name__} is not serializable to config JSON$"
        )
        with pytest.raises(TypeError, match=expected_msg):
            lazy.to_config(est)

    for rng_splitter in (
        model_selection.KFold(
            n_splits=3, shuffle=True, random_state=np.random.RandomState(0)
        ),
        model_selection.RepeatedKFold(
            n_splits=3, n_repeats=2, random_state=np.random.RandomState(0)
        ),
    ):
        est = lazy.Tabularizer(validation=rng_splitter)
        with pytest.raises(
            TypeError,
            match=r"estimator\.params\.validation\.params\.random_state",
        ):
            lazy.to_config(est)

    class UnsupportedObj:
        pass

    with pytest.raises(
        TypeError,
        match=(
            r"^estimator\.params\.validation: unsupported type UnsupportedObj "
            r"is not serializable to config JSON$"
        ),
    ):
        lazy.to_config(lazy.Tabularizer(validation=UnsupportedObj()))

    for bad_class in (
        "sklearn.model_selection._split.KFold",
        "sklearn.model_selection.BaseShuffleSplit",
        "sklearn.model_selection.BaseCrossValidator",
        "sklearn.model_selection.GridSearchCV",
        "subprocess.Popen",
        "sklearn.model_selection.NoSuchSplitter",
    ):
        bad_cfg = {
            "schema_version": 1,
            "estimator": {
                "class": "lazy.Tabularizer",
                "params": {
                    "validation": {
                        "__lazy_type__": "cv_splitter",
                        "class": bad_class,
                        "params": {},
                    }
                },
            },
        }
        with pytest.raises(
            ValueError, match="not in the static CV splitter allowlist"
        ):
            lazy.from_config(bad_cfg)

    for bad_payload in (
        {
            "__lazy_type__": "cv_splitter",
            "class": "sklearn.model_selection.KFold",
        },
        {
            "__lazy_type__": "cv_splitter",
            "class": "sklearn.model_selection.KFold",
            "params": {},
            "extra": 1,
        },
        {
            "__lazy_type__": "cv_splitter",
            "class": "sklearn.model_selection.KFold",
            "params": [],
        },
        {
            "__lazy_type__": "cv_splitter",
            "class": 123,
            "params": {},
        },
    ):
        bad_cfg = {
            "schema_version": 1,
            "estimator": {
                "class": "lazy.Tabularizer",
                "params": {"validation": bad_payload},
            },
        }
        with pytest.raises(ValueError):
            lazy.from_config(bad_cfg)

    # Unexpected constructor parameter raises TypeError referencing class.
    bad_kw = {
        "schema_version": 1,
        "estimator": {
            "class": "lazy.Tabularizer",
            "params": {
                "validation": {
                    "__lazy_type__": "cv_splitter",
                    "class": "sklearn.model_selection.LeaveOneOut",
                    "params": {"n_splits": 3},
                }
            },
        },
    }
    with pytest.raises(TypeError, match="LeaveOneOut"):
        lazy.from_config(bad_kw)


def _make_splitter_regression_data(*, seed=19, n_rows=36):
    rng = np.random.default_rng(seed)
    X_train = pd.DataFrame(
        {
            "x0": rng.normal(size=n_rows),
            "x1": rng.normal(size=n_rows),
            "x2": rng.normal(size=n_rows),
        }
    )
    y_train = (
        np.sin(X_train["x0"].to_numpy())
        + 0.3 * X_train["x1"].to_numpy()
        + 0.1 * rng.normal(size=n_rows)
    )
    groups = np.arange(n_rows) % 6
    X_test = pd.DataFrame(
        {
            "x0": rng.normal(size=10),
            "x1": rng.normal(size=10),
            "x2": rng.normal(size=10),
        }
    )
    grid = lazy.Grid.linear(float(y_train.min()), float(y_train.max()), 24)
    return X_train, y_train, groups, X_test, grid


def _build_splitter_ensemble(splitter):
    settings = {**fakes.settings("tabpfn"), "device": "cpu", "progress": False}
    return lazy.LazyEnsembleModel(
        [
            lazy.LazyModel("tabpfn", **settings),
            lazy.make_pipeline(
                preprocessing.StandardScaler(),
                lazy.LazyModel("tabpfn", **settings),
            ),
        ],
        pooling="linear",
        weights="auto",
        validation=splitter,
    )


@pytest.mark.parametrize(
    ("splitter", "use_groups"),
    [
        (model_selection.GroupKFold(n_splits=3), True),
        (model_selection.TimeSeriesSplit(n_splits=3), False),
    ],
    ids=["group_kfold", "time_series_split"],
)
def test_fresh_process_config_roundtrip_refit_bit_identical(
    monkeypatch, tmp_path, splitter, use_groups
):
    """Exports config JSON, reloads in a fresh process, and matches refits."""
    pytest.importorskip("tabpfn")
    fakes.install("tabpfn", monkeypatch)

    X_train, y_train, groups, X_test, grid = _make_splitter_regression_data()
    est = _build_splitter_ensemble(splitter)

    config_path = tmp_path / "config.json"
    data_path = tmp_path / "data.npz"
    out_path = tmp_path / "fresh_out.npz"
    meta_path = tmp_path / "fresh_meta.json"

    cfg = lazy.to_config(est)
    config_path.write_text(json.dumps(cfg, allow_nan=False), encoding="utf-8")

    np.savez(
        data_path,
        X_train=X_train.to_numpy(),
        y_train=y_train,
        groups=groups,
        X_test=X_test.to_numpy(),
        edges=grid.edges,
    )

    if use_groups:
        est.fit(X_train, y_train, groups=groups)
    else:
        est.fit(X_train, y_train)

    expected_weights = np.asarray(est.weights_, dtype=np.float64)
    expected_pred = np.asarray(est.predict(X_test), dtype=np.float64)
    expected_proba = np.asarray(
        est.predict_proba(X_test, grid), dtype=np.float64
    )
    expected_split = est.provenance_["weight_learning"]["split"]

    tests_dir = pathlib.Path(__file__).resolve().parent
    child_code = f"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, {str(tests_dir)!r})
import fakes
import lazy

mp = pytest.MonkeyPatch()
try:
    fakes.install("tabpfn", mp)
    cfg = json.loads(Path({str(config_path)!r}).read_text(encoding="utf-8"))
    restored = lazy.from_config(cfg)
    data = np.load({str(data_path)!r})
    cols = ["x0", "x1", "x2"]
    X_tr = pd.DataFrame(data["X_train"], columns=cols)
    y_tr = data["y_train"]
    X_te = pd.DataFrame(data["X_test"], columns=cols)
    grid = lazy.Grid(data["edges"])
    if {use_groups!r}:
        restored.fit(X_tr, y_tr, groups=data["groups"])
    else:
        restored.fit(X_tr, y_tr)
    np.savez(
        {str(out_path)!r},
        weights=np.asarray(restored.weights_, dtype=np.float64),
        pred=np.asarray(restored.predict(X_te), dtype=np.float64),
        proba=np.asarray(restored.predict_proba(X_te, grid), dtype=np.float64),
    )
    meta = {{
        "splitter_class": type(restored.validation).__name__,
        "n_splits": restored.validation.n_splits,
        "split": restored.provenance_["weight_learning"]["split"],
    }}
    Path({str(meta_path)!r}).write_text(json.dumps(meta), encoding="utf-8")
finally:
    mp.undo()
"""
    env = dict(os.environ)
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
        }
    )
    subprocess.run(
        [sys.executable, "-c", child_code],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )

    fresh = np.load(out_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["splitter_class"] == type(splitter).__name__
    assert meta["n_splits"] == splitter.n_splits
    assert meta["split"] == expected_split
    np.testing.assert_array_equal(fresh["weights"], expected_weights)
    np.testing.assert_array_equal(fresh["pred"], expected_pred)
    np.testing.assert_array_equal(fresh["proba"], expected_proba)


@pytest.mark.parametrize(
    "val_pair",
    [
        (
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
            np.array([0.1, 0.2, 0.3]),
        ),
        (
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [0.1, 0.2, 0.3],
        ),
        (
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            ["a", "b", "a"],
        ),
        (
            np.array([["x", "y"], ["z", "w"]]),
            np.array(["a", "b"]),
        ),
        (
            pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}),
            pd.Series([0.5, 1.5]),
        ),
        (
            pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}),
            np.array([0.5, 1.5]),
        ),
    ],
    ids=[
        "ndarray_pair",
        "list_numeric_pair",
        "list_str_pair",
        "str_ndarray_pair",
        "dataframe_series_pair",
        "dataframe_ndarray_pair",
    ],
)
def test_to_config_refuses_separate_validation_data(val_pair):
    ens = lazy.LazyEnsembleModel(
        [
            lazy.LazyModel("tabpfn", device="cpu"),
            lazy.LazyModel("tabicl", device="cpu"),
        ],
        weights="auto",
        validation=val_pair,
    )
    tab = lazy.Tabularizer(validation=val_pair)
    pipe = lazy.make_pipeline(tab, lazy.LazyModel("tabpfn", device="cpu"))

    for est, path_fragment in (
        (ens, "estimator.params.validation"),
        (tab, "estimator.params.validation"),
        (pipe, "validation"),
    ):
        with pytest.raises(ValueError, match=path_fragment):
            lazy.to_config(est)


def test_to_config_refuses_separate_validation_on_fitted_ensemble(monkeypatch):
    fakes.install("tabpfn", monkeypatch)
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(30, 3))
    y_tr = X_tr[:, 0] + 0.1 * rng.normal(size=30)
    X_val = rng.normal(size=(10, 3))
    y_val = X_val[:, 0] + 0.01
    s = {**fakes.settings("tabpfn"), "device": "cpu", "progress": False}
    ens = lazy.LazyEnsembleModel(
        [lazy.LazyModel("tabpfn", **s), lazy.LazyModel("tabpfn", **s)],
        weights="auto",
        validation=(X_val, y_val),
    ).fit(X_tr, y_tr)
    with pytest.raises(ValueError, match=r"estimator\.params\.validation"):
        lazy.to_config(ens)


def test_to_config_still_exports_validation_index_pairs():
    idx_ndarray = (np.array([0, 1, 2]), np.array([3, 4]))
    idx_list = ([0, 1, 2], [3, 4])
    fold_pairs = [
        (np.array([0, 1]), np.array([2, 3])),
        (np.array([2, 3]), np.array([0, 1])),
    ]

    for val in (idx_ndarray, idx_list, fold_pairs):
        ens = lazy.LazyEnsembleModel(
            [
                lazy.LazyModel("tabpfn", device="cpu"),
                lazy.LazyModel("tabicl", device="cpu"),
            ],
            weights="auto",
            validation=val,
        )
        cfg = lazy.to_config(ens)
        raw = json.dumps(cfg, allow_nan=False)
        rebuilt = lazy.from_config(json.loads(raw))
        assert len(rebuilt.validation) == 2
        if isinstance(val, tuple):
            np.testing.assert_array_equal(rebuilt.validation[0], val[0])
            np.testing.assert_array_equal(rebuilt.validation[1], val[1])
        else:
            for (rt, rv), (et, ev) in zip(rebuilt.validation, val, strict=True):
                np.testing.assert_array_equal(rt, et)
                np.testing.assert_array_equal(rv, ev)
