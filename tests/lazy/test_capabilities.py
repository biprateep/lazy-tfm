# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for frozen backend and encoder capability inspection."""

from __future__ import annotations

import dataclasses
import importlib
import pickle
import subprocess
import sys

import fakes as backend_fakes
import pytest

import lazy
from lazy import testing
from lazy.encoders import _capabilities as enc_caps
from lazy.encoders import _pretrained
from lazy.encoders import registry as enc_registry
from lazy.models import _capabilities as model_caps
from lazy.models import _ensemble
from lazy.models import _hub
from lazy.models import _weights
from lazy.models import registry as model_registry


class _DummyPredictor(_ensemble.ContextEnsembleEstimator):
    """Minimal prediction-only external backend for capability tests."""

    backend = "dummy_ext"
    display_name = "Dummy External"
    upstream_package = "math"
    native_output = "quantiles"
    member_combination = "quantile_average"
    has_softmax = False
    native_categorical = False
    recommended_max_context = 512
    cpu_friendly = True
    recipes = {"v1": {"step": 1}}
    checkpoints = (
        _hub.Checkpoint(
            backend="dummy_ext",
            version="v1",
            repo_id="example/dummy-ext",
            package="math",
            commercial_use=True,
            revision="0" * 40,
            display_name="Dummy Ext v1",
            gpu="optional",
            cpu="yes",
        ),
    )
    default_version = "v1"

    def __init__(
        self,
        *,
        version: str = "v1",
        n_estimators: int = 8,
        transforms: str | tuple[str, ...] = "auto",
        feature_shuffle: bool = True,
        max_features: int | float | None = None,
        bag_size: int | float | None = None,
        kv_cache: bool | str = True,
        y_grid: object = None,
        categorical_features: str | None = "from_dtype",
        device: str = "auto",
        random_state: int | None = 0,
        chunk_size: int = 8192,
        softmax_temperature: float | str = "auto",
        mixed_precision: bool = True,
        outlier_threshold: float | str | None = "auto",
        progress: bool | str = "auto",
        verbose: bool = False,
        task: str = "auto",
        class_shuffle: bool = True,
        class_prior: str | None = "context",
        class_extension: str = "auto",
    ) -> None:
        self.version = version
        self.n_estimators = n_estimators
        self.transforms = transforms
        self.feature_shuffle = feature_shuffle
        self.max_features = max_features
        self.bag_size = bag_size
        self.kv_cache = kv_cache
        self.y_grid = y_grid
        self.categorical_features = categorical_features
        self.device = device
        self.random_state = random_state
        self.chunk_size = chunk_size
        self.softmax_temperature = softmax_temperature
        self.mixed_precision = mixed_precision
        self.outlier_threshold = outlier_threshold
        self.progress = progress
        self.verbose = verbose
        self.task = task
        self.class_shuffle = class_shuffle
        self.class_prior = class_prior
        self.class_extension = class_extension

    def _fit_group(self, X, y, group):
        return None

    def _predict_group(self, handle, X, group):
        raise NotImplementedError

    def _native_grid(self, y):
        return lazy.Grid.linear(0.0, 1.0, 3)


def test_model_capabilities_matches_instance_hooks_without_downloads(
    monkeypatch,
):
    monkeypatch.setattr(_hub.Checkpoint, "download", backend_fakes.no_download)
    loaded_before = dict(_weights._NETWORKS)

    for name in lazy.list_estimators():
        cls = model_registry.ESTIMATORS[name]
        for version in lazy.list_versions(name):
            cap = lazy.models.capabilities(name, version)
            has_classify = bool(
                cls(version=version)._has_class_head()
                and version in cls.max_classes
            )
            assert isinstance(cap, lazy.models.ModelCapabilities)
            assert cap.name == name
            assert cap.version == version
            assert version in cap.versions
            assert cap.checkpoint.plugin is None
            assert isinstance(cap.checkpoint, _hub.Checkpoint)
            assert ("classification" in cap.tasks) == has_classify
            assert cap.max_classes == (
                cls.max_classes.get(version) if has_classify else None
            )
            assert cap.differentiable_tasks == cls._differentiable_tasks(
                version, classifies=has_classify
            )
            assert cap.cpu_friendly == cls._is_cpu_friendly(version)
            assert hash(cap)
            assert pickle.loads(pickle.dumps(cap)) == cap
            with pytest.raises(dataclasses.FrozenInstanceError):
                cap.name = "other"

    assert dict(_weights._NETWORKS) == loaded_before


def test_model_capabilities_supports_shorthand_and_explicit_override():
    default_cap = lazy.models.capabilities("tabpfn")
    assert default_cap.version == default_cap.default_version

    shorthand = lazy.models.capabilities("tabpfn:v3.5-fast")
    assert shorthand.name == "tabpfn"
    assert shorthand.version == "v3.5-fast"
    assert shorthand.cpu_friendly is True

    overridden = lazy.models.capabilities("tabpfn:v2", version="v3.5")
    assert overridden.version == "v3.5"
    assert overridden.cpu_friendly is False
    assert overridden.classifier_checkpoint is None

    cls_ckpt_cap = lazy.models.capabilities("tabpfn", version="v3")
    assert cls_ckpt_cap.classifier_checkpoint is not None
    assert cls_ckpt_cap.classifier_checkpoint.task == "classification"


def test_model_capabilities_reflects_trimmed_kumo_and_limits():
    kumo_cap = lazy.models.capabilities("kumo", "v1-small")
    assert kumo_cap.differentiable_tasks == ("regression", "classification")
    assert bool(kumo_cap.differentiable_tasks) is True
    assert kumo_cap.cpu_friendly is True
    assert kumo_cap.many_classes == "ecoc"
    assert kumo_cap.max_classes == 10

    tabicl_cap = lazy.models.capabilities("tabicl", "v2")
    assert tabicl_cap.many_classes == "hierarchical"
    assert tabicl_cap.cpu_friendly is True
    assert tabicl_cap.differentiable_missing is True


def test_model_capabilities_supports_custom_backend_and_testing_check(
    monkeypatch,
):
    monkeypatch.setattr(
        model_registry, "ESTIMATORS", dict(model_registry.ESTIMATORS)
    )
    monkeypatch.setattr(_hub, "CHECKPOINTS", dict(_hub.CHECKPOINTS))
    monkeypatch.setattr(_hub, "DEFAULT_VERSIONS", dict(_hub.DEFAULT_VERSIONS))

    lazy.models.register("dummy_ext", _DummyPredictor)
    cap = lazy.models.capabilities("dummy_ext")

    assert cap.checkpoint.plugin == _DummyPredictor.__module__
    assert cap.tasks == ("regression",)
    assert cap.max_classes is None
    assert cap.many_classes is None
    assert cap.differentiable_tasks == ()
    assert cap.differentiable_missing is False
    assert cap.recommended_max_context == 512
    assert cap.cpu_friendly is True
    assert cap.classifier_checkpoint is None
    testing.backend_checks("dummy_ext")["capabilities"]()


def test_model_capabilities_guards_unimplemented_classification_and_ranks(
    monkeypatch,
):
    class _RegOnlyWithMetadata(_DummyPredictor):
        backend = "dummy_reg_only"
        checkpoints = (
            dataclasses.replace(
                _DummyPredictor.checkpoints[0], backend="dummy_reg_only"
            ),
        )
        max_classes = {"v1": 10}
        many_classes = {"v1": "ecoc"}
        unconfirmed_classes = frozenset({"v1"})
        ranking_versions = ("v1",)

    monkeypatch.setattr(
        model_registry, "ESTIMATORS", dict(model_registry.ESTIMATORS)
    )
    monkeypatch.setattr(_hub, "CHECKPOINTS", dict(_hub.CHECKPOINTS))
    monkeypatch.setattr(_hub, "DEFAULT_VERSIONS", dict(_hub.DEFAULT_VERSIONS))

    lazy.models.register("dummy_reg_only", _RegOnlyWithMetadata)
    cap = lazy.models.capabilities("dummy_reg_only")

    assert cap.tasks == ("regression",)
    assert cap.max_classes is None
    assert cap.many_classes is None
    assert cap.differentiable_tasks == ()
    assert cap.differentiable_missing is False


def test_capabilities_validate_argument_types_and_unknown_names():
    with pytest.raises(TypeError, match="name"):
        lazy.models.capabilities(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="version"):
        lazy.models.capabilities("tabpfn", version=1)  # type: ignore[arg-type]
    with pytest.raises(lazy.UnknownNameError, match="backend"):
        lazy.models.capabilities("unknown_backend")
    with pytest.raises(lazy.UnknownNameError, match="version"):
        lazy.models.capabilities("tabpfn", version="v999")

    with pytest.raises(TypeError, match="name"):
        lazy.encoders.capabilities(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="model"):
        lazy.encoders.capabilities("text", model=1)  # type: ignore[arg-type]
    with pytest.raises(lazy.UnknownNameError, match="encoder"):
        lazy.encoders.capabilities("unknown_encoder")
    with pytest.raises(lazy.UnknownNameError, match="model"):
        lazy.encoders.capabilities("image_pretrained", model="missing-model")
    with pytest.raises(ValueError, match="not pretrained"):
        lazy.encoders.capabilities("text_hashing", model="e5-small-v2")


def test_encoder_capabilities_covers_all_encoders_without_downloads(
    monkeypatch,
):
    monkeypatch.setattr(_hub.Checkpoint, "download", backend_fakes.no_download)
    loaded_before = dict(_weights._NETWORKS)

    for name in lazy.encoders.list_encoders():
        cls = enc_registry.ENCODERS[name]
        if issubclass(cls, _pretrained.PretrainedEncoder):
            for model in sorted(cls.recipes):
                cap = lazy.encoders.capabilities(name, model)
                assert isinstance(cap, lazy.encoders.EncoderCapabilities)
                assert cap.name == name
                assert cap.pretrained is True
                assert cap.model == model
                assert model in cap.models
                assert isinstance(cap.checkpoint, _hub.Checkpoint)
                assert hash(cap)
                assert pickle.loads(pickle.dumps(cap)) == cap
                with pytest.raises(dataclasses.FrozenInstanceError):
                    cap.name = "other"
        else:
            cap = lazy.encoders.capabilities(name)
            assert isinstance(cap, lazy.encoders.EncoderCapabilities)
            assert cap.name == name
            assert cap.pretrained is False
            assert cap.model is None
            assert cap.default_model is None
            assert cap.models == ()
            assert cap.checkpoint is None
            assert hash(cap)
            assert pickle.loads(pickle.dumps(cap)) == cap

    assert dict(_weights._NETWORKS) == loaded_before


def test_encoder_capabilities_resolves_modality_shorthand_and_gradients():
    text_default = lazy.encoders.capabilities("text")
    assert text_default.name == "text_pretrained"
    assert text_default.model == text_default.default_model
    assert text_default.gradient_kind == "differentiable"
    assert text_default.barrier_reason == ""

    t5_cap = lazy.encoders.capabilities("time:chronos-t5-tiny")
    assert t5_cap.name == "time_pretrained"
    assert t5_cap.gradient_kind == "barrier"
    assert "Chronos-T5" in t5_cap.barrier_reason

    c2_cap = lazy.encoders.capabilities("time_pretrained", model="chronos-2")
    assert c2_cap.gradient_kind == "differentiable"
    assert c2_cap.barrier_reason == ""

    with pytest.warns(FutureWarning, match="time_power_spectrum"):
        alias = lazy.encoders.capabilities("time_spectrum")
    assert alias.name == "time_power_spectrum"
    assert alias.gradient_kind == "differentiable"


def test_capability_records_expose_only_trimmed_public_fields():
    model_fields = {
        field.name for field in dataclasses.fields(model_caps.ModelCapabilities)
    }
    assert model_fields == {
        "name",
        "version",
        "default_version",
        "versions",
        "checkpoint",
        "classifier_checkpoint",
        "tasks",
        "max_classes",
        "many_classes",
        "recommended_max_context",
        "cpu_friendly",
        "native_categorical",
        "differentiable_tasks",
        "differentiable_missing",
    }
    encoder_fields = {
        field.name for field in dataclasses.fields(enc_caps.EncoderCapabilities)
    }
    assert encoder_fields == {
        "name",
        "modality",
        "pretrained",
        "model",
        "default_model",
        "models",
        "checkpoint",
        "gradient_kind",
        "barrier_reason",
    }


def test_capabilities_import_and_build_without_optional_heavy_packages():
    code = (
        "import sys, lazy\n"
        "for name in lazy.list_estimators():\n"
        "    for version in lazy.list_versions(name):\n"
        "        lazy.models.capabilities(name, version)\n"
        "for name in lazy.encoders.list_encoders():\n"
        "    cap = lazy.encoders.capabilities(name)\n"
        "    if cap.pretrained:\n"
        "        for model in cap.models:\n"
        "            lazy.encoders.capabilities(name, model)\n"
        "heavy = {\n"
        "    'torch', 'huggingface_hub', 'transformers',\n"
        "    'tabpfn', 'tabicl', 'structured_data_models',\n"
        "    'causilo', 'tabfm', 'exaonetabular',\n"
        "}\n"
        "loaded = heavy & set(sys.modules)\n"
        "assert not loaded, sorted(loaded)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    assert lazy.models.capabilities is model_caps.capabilities
    assert lazy.models.ModelCapabilities is model_caps.ModelCapabilities
    assert lazy.encoders.capabilities is enc_caps.capabilities
    assert lazy.encoders.EncoderCapabilities is enc_caps.EncoderCapabilities
    assert hasattr(importlib.import_module("lazy.models"), "capabilities")
