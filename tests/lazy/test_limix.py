# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""LimiXBarDistribution: what the uniform conformance suite does not cover."""

import builtins
import functools
import os
import pathlib
import pickle
import subprocess
import sys
import threading
import warnings

import fakes
import limix_skip
import numpy as np
import pytest
import threads

import lazy
from lazy.models import _device
from lazy.models import _differentiable
from lazy.models import _limix_preprocess
from lazy.models import _limix_source
from lazy.models import _limix_stream
from lazy.models import _members
from lazy.models import limix


@pytest.fixture(autouse=True)
def _skip_without_the_source(request: pytest.FixtureRequest) -> None:
    """Skips a checkpoint test when LimiX's source is not at hand."""
    if (
        request.node.get_closest_marker("checkpoint")
        and not limix_skip.source_present()
    ):
        pytest.skip("needs LimiX's source")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    z = rng.uniform(0.1, 1.5, 230)
    X = np.column_stack(
        [np.sin(z * k) + rng.normal(0, 0.05, z.size) for k in (1, 2, 3)]
    )
    X[::9, 1] = np.nan
    return X[:200], z[:200], X[200:]


def _model(**params):
    settings = {
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "chunk_size": 11,
    }
    return limix.LimiXBarDistribution(**{**settings, **params})


def test_constructing_needs_nothing_installed():
    est = limix.LimiXBarDistribution()
    assert est.get_params()["random_state"] == 0
    assert est.recommended_max_context == 20_000


def _missing_source():
    raise ImportError("LimiX not found: pip install 'lazy-tfm[limix]'")


def test_fitting_without_the_source_says_how_to_install_it(monkeypatch, data):
    monkeypatch.setattr(_limix_source, "locate", _missing_source)
    monkeypatch.setattr(_limix_source, "_loaded", {})
    X, z, _ = data
    with pytest.raises(ImportError, match=r"lazy-tfm\[limix\]"):
        _model().fit(X, z)


@pytest.mark.parametrize("unpickled", [False, True])
def test_without_triton_cuda_is_refused_before_the_network_loads(
    monkeypatch, data, unpickled
):
    X, z, _ = data
    backend = fakes.Backend("limix", monkeypatch)
    monkeypatch.setattr(_device, "resolve_device", lambda device: "cuda:0")
    monkeypatch.setattr(_limix_source, "has_triton", lambda: True)
    pickled = pickle.dumps(backend(device="cuda:0").fit(X, z))
    monkeypatch.setattr(_limix_source, "has_triton", lambda: False)
    with pytest.raises(ValueError, match="needs triton"):
        if unpickled:
            pickle.loads(pickled)
        else:
            backend(device="cuda:0").fit(X, z)


@pytest.mark.parametrize("triton", [False, True])
def test_only_cuda_without_triton_is_a_device_problem(monkeypatch, triton):
    monkeypatch.setattr(_limix_source, "has_triton", lambda: triton)
    model = limix.LimiXBarDistribution()
    assert (model._device_problem("cuda:0") is None) == triton
    assert model._device_problem("mps") is None


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"softmax_temperature": 0}, "softmax_temperature"),
        ({"softmax_temperature": "hot"}, "softmax_temperature"),
        ({"mixed_precision": "yes"}, "mixed_precision"),
    ],
)
def test_backend_parameters_are_checked(params, message):
    with pytest.raises(ValueError, match=message):
        _model(**params)._check_uniform_params()


def test_the_auto_settings_are_upstreams():
    model = limix.LimiXBarDistribution()
    assert model._auto_softmax_temperature() == 0.9
    assert model._auto_outlier_threshold() is None  # LimiX-2 clips nothing
    assert not model.native_outlier_clipping  # so a float is scaffolded


def test_standardisation_is_upstreams():
    y = np.array([1.0, 2.0, 4.0])
    assert limix._standardisation(y) == (y.mean(), y.std(ddof=1))
    assert limix._standardisation(np.ones(4)) == (1.0, 1.0)


@pytest.mark.checkpoint
def test_the_cache_matches_upstreams_forward_pass(data):
    X, z, X_test = data
    model = _model().fit(X, z)
    network = model._network()
    entry = model.handles_[0]["members"][0]
    queries = entry["pipeline"].transform(X_test)
    cached = _limix_stream.decode(
        network, entry["member"], entry["cache"], queries, mixed_precision=True
    )
    uncached = _limix_stream.forward(
        network, entry["member"], queries, mixed_precision=True
    )
    np.testing.assert_allclose(cached, uncached, atol=1e-4)


@pytest.mark.checkpoint
def test_upstreams_recipe_is_the_default(data):
    X, z, _ = data
    model = _model(n_estimators=8).fit(X, z)
    tokens = [entry["pipeline"].token for entry in model.handles_[0]["members"]]
    assert tokens == list(limix._limix_preprocess.RECIPE.block)
    assert model.provenance_["attribution"] == "Built with StableAI LimiX"
    assert model.provenance_["source_commit"] is not None


@pytest.mark.checkpoint
@pytest.mark.parametrize("bag_size", [None, 150])
def test_fewer_members_than_a_block_keep_the_recipes_mix(bag_size, data):
    X, z, _ = data
    model = _model(n_estimators=3, bag_size=bag_size).fit(X, z)
    tokens = []
    for handle in model.handles_:
        tokens += [entry["pipeline"].token for entry in handle["members"]]
    assert tokens == ["auto_quantile", "auto_quantile", "auto_power"]


def test_a_member_keeps_its_subset_in_order_and_shuffles_it_natively(
    monkeypatch, data
):
    """LimiX's shuffler, not lazy's permutation, orders a subset's columns."""
    X, z, X_test = data
    backend = fakes.Backend("limix", monkeypatch)
    views = []
    fit_group = backend.cls._fit_group

    def recording(self, X, y, group):
        views.append(X.copy())
        return fit_group(self, X, y, group)

    monkeypatch.setattr(backend.cls, "_fit_group", recording)
    model = backend(n_estimators=3, max_features=2)
    model.fit(X, z)
    for view, group in zip(views, model.member_groups_, strict=True):
        assert group.columns.size == 2
        assert group.permutation is None and group.feature_shuffle
        np.testing.assert_array_equal(view, X[:, group.columns])
    assert model.predict_proba(X_test).shape[0] == len(X_test)


@pytest.mark.checkpoint
def test_a_bagged_member_shuffles_every_column_as_upstream(data):
    """As the paper's bagged runs: upstream's shuffler, on all its output."""
    X, z, X_test = data
    model = _model(n_estimators=3, bag_size=150, random_state=5).fit(X, z)
    tokens = limix._limix_preprocess.auto_tokens(3)
    for index, (group, handle) in enumerate(
        zip(model.member_groups_, model.handles_, strict=True)
    ):
        assert group.permutation is None and group.feature_shuffle
        (entry,) = handle["members"]
        (seeds,) = limix._limix_preprocess.member_seeds(
            _members.member_seed(5, index), 1
        )
        upstream = limix._limix_preprocess.MemberPipeline(
            tokens[index], seeds, shuffle=True
        ).fit(X[group.rows])
        shuffled = entry["pipeline"]._shuffler.feature_indices
        assert shuffled.size == entry["pipeline"].n_features_out_
        np.testing.assert_array_equal(
            entry["pipeline"].transform(X_test), upstream.transform(X_test)
        )


@pytest.mark.checkpoint
def test_provenance_records_the_resolved_settings(data):
    X, z, _ = data
    default = _model(n_estimators=3).fit(X, z).provenance_
    assert default["softmax_temperature"] == 0.9
    assert default["mixed_precision"] is False  # on the CPU
    assert default["outlier_threshold"] is None
    assert default["chunk_size"] == 11
    assert default["limix_pipelines"] == [
        "auto_quantile",
        "auto_quantile",
        "auto_power",
    ]
    explicit = _model(
        softmax_temperature=1.2, outlier_threshold=4, transforms="power"
    ).fit(X, z)
    assert explicit.provenance_["softmax_temperature"] == 1.2
    assert explicit.provenance_["outlier_threshold"] == 4.0
    assert explicit.provenance_["limix_pipelines"] == ["none", "none"]


@pytest.mark.checkpoint
def test_an_outlier_threshold_clips_what_the_network_sees(data):
    X, z, X_test = data
    X = X.copy()
    X[3, 0] = 40.0  # far out: the clip pulls it in
    default = _model().fit(X, z)
    off = _model(outlier_threshold=None).fit(X, z)
    clipped = _model(outlier_threshold=4.0).fit(X, z)
    assert default.clippers_ == [None]
    np.testing.assert_array_equal(
        default.predict_proba(X_test), off.predict_proba(X_test)
    )
    (clip,) = clipped.clippers_
    assert clip.transform(X)[3, 0] < 10.0
    for seen, unclipped in zip(
        clipped.handles_[0]["members"], off.handles_[0]["members"], strict=True
    ):
        assert not np.array_equal(seen["member"].x, unclipped["member"].x)
    plain = _model(
        transforms="none", feature_shuffle=False, outlier_threshold=4.0
    ).fit(X, z)
    for entry in plain.handles_[0]["members"]:
        np.testing.assert_array_equal(entry["member"].x, clip.transform(X))
    assert not np.array_equal(
        clipped.predict_proba(X_test), off.predict_proba(X_test)
    )


@pytest.mark.checkpoint
def test_the_native_grid_holds_every_members_buckets(data):
    """Unbagged, the whole context's; bagged, each bag's, merged."""
    X, z, _ = data
    model = _model().fit(X, z)
    mean, std = z.mean(), z.std(ddof=1)
    np.testing.assert_allclose(
        model.native_grid_.edges,
        np.unique(model.borders_ * std + mean),
        rtol=1e-12,
    )
    assert model.n_buckets_ == 5000
    bagged = _model(bag_size=0.5).fit(X, z)
    expected = np.unique(
        np.concatenate(
            [
                bagged.borders_ * z[g.rows].std(ddof=1) + z[g.rows].mean()
                for g in bagged.member_groups_
            ]
        )
    )
    np.testing.assert_allclose(bagged.native_grid_.edges, expected, rtol=1e-12)


def test_a_model_whose_caches_do_not_fit_records_the_cache_as_off(
    monkeypatch, data
):
    X, z, _ = data
    fakes.install("limix", monkeypatch)
    monkeypatch.setattr(limix, "_free_device_memory", lambda network: 1)
    monkeypatch.setattr(_limix_stream, "cache_bytes", lambda *args: 1)
    # The warning also names the trade that would let more caches fit.
    with pytest.warns(
        lazy.PerformanceWarning, match="2 of its 2 members.*smaller bag_size"
    ):
        model = _model().fit(X, z)
    assert model.kv_cache_ is False
    assert model.provenance_["kv_cache"] is False


@pytest.mark.checkpoint
def test_a_cache_that_does_not_fit_falls_back(monkeypatch, data):
    X, z, X_test = data
    monkeypatch.setattr(limix, "_free_device_memory", lambda network: 1)
    with pytest.warns(
        lazy.PerformanceWarning, match="2 of its 2 members without"
    ):
        fallback = _model().fit(X, z)
    assert fallback.kv_cache_ is False
    for handle in fallback.handles_:
        assert all(entry["cache"] is None for entry in handle["members"])
    np.testing.assert_array_equal(
        fallback.predict_proba(X_test),
        _model(kv_cache=False).fit(X, z).predict_proba(X_test),
    )


@pytest.mark.checkpoint
def test_a_pickled_model_predicts_the_same(data):
    X, z, X_test = data
    model = _model().fit(X, z)
    before = model.predict_proba(X_test)
    restored = pickle.loads(pickle.dumps(model))
    assert "_network_cache" not in vars(restored)
    np.testing.assert_array_equal(restored.predict_proba(X_test), before)


@pytest.mark.checkpoint
def test_a_large_unbagged_context_warns(monkeypatch, data):
    X, z, _ = data
    monkeypatch.setattr(
        limix.LimiXBarDistribution, "recommended_max_context", 150
    )
    with pytest.warns(lazy.ContextSizeWarning, match="bag_size=150"):
        _model().fit(X, z)
    with warnings.catch_warnings():
        warnings.simplefilter("error", lazy.ContextSizeWarning)
        _model(bag_size=150).fit(X, z)


def test_an_unfitted_model_pickles_without_the_source(monkeypatch):
    monkeypatch.setattr(_limix_source, "load", _missing_source)
    restored = pickle.loads(pickle.dumps(_model(n_estimators=3)))
    assert restored.get_params()["n_estimators"] == 3


_UNPICKLE_AND_PREDICT = """
import pickle, sys
import numpy as np
with open(sys.argv[1], "rb") as f:
    model = pickle.load(f)
np.save(sys.argv[3], model.predict_proba(np.load(sys.argv[2])))
"""


@pytest.mark.checkpoint
def test_a_pickled_model_predicts_the_same_in_a_fresh_process(data, tmp_path):
    X, z, X_test = data
    model = _model().fit(X, z)
    with open(tmp_path / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    np.save(tmp_path / "X.npy", X_test)
    subprocess.run(
        [
            sys.executable,
            "-c",
            _UNPICKLE_AND_PREDICT,
            str(tmp_path / "model.pkl"),
            str(tmp_path / "X.npy"),
            str(tmp_path / "out.npy"),
        ],
        check=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    np.testing.assert_array_equal(
        np.load(tmp_path / "out.npy"), model.predict_proba(X_test)
    )


@pytest.mark.checkpoint
def test_an_unpickled_model_finds_its_device_and_checkpoint_afresh(
    monkeypatch, data
):
    X, z, X_test = data
    model = _model().fit(X, z)
    before = model.predict_proba(X_test)
    checkpoint = model.checkpoint_
    # As if fitted with device="auto" on another machine's GPU and cache.
    model.device = "auto"
    model.device_ = "cuda:7"
    model.checkpoint_ = pathlib.Path("/elsewhere/LimiX-2.ckpt")
    pickled = pickle.dumps(model)
    monkeypatch.setattr(_device, "resolve_device", lambda device: "cpu")
    restored = pickle.loads(pickled)
    assert restored.device_ == "cpu"
    assert restored.provenance_["device"] == "cpu"
    np.testing.assert_array_equal(restored.predict_proba(X_test), before)
    assert restored.checkpoint_ == checkpoint


def _simulated_gpu(monkeypatch, free_bytes, cache_bytes):
    """Fakes a GPU whose free memory shrinks as caches are made."""
    held = [0]
    calls = []

    def free(network):
        calls.append(held[0])
        return free_bytes - held[0]

    prefill = _limix_stream.prefill

    def counted_prefill(*args, **kwargs):
        held[0] += cache_bytes
        return prefill(*args, **kwargs)

    monkeypatch.setattr(limix, "_free_device_memory", free)
    monkeypatch.setattr(
        _limix_stream, "cache_bytes", lambda *args, **kwargs: cache_bytes
    )
    monkeypatch.setattr(_limix_stream, "prefill", counted_prefill)
    return held, calls


@pytest.mark.parametrize(
    ("free_bytes", "cached"),
    [(14, True), (13, False)],  # 0.6 of 13.4 holds the 8 caches of 1 each.
)
def test_the_members_are_cached_together_or_not_at_all(
    monkeypatch, data, free_bytes, cached
):
    # A member run uncached needs memory beside the caches held, so a
    # budget that holds 7 of the 8 caches holds none.
    X, z, _ = data
    fakes.install("limix", monkeypatch)
    held, calls = _simulated_gpu(monkeypatch, free_bytes, 1)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        model = _model(n_estimators=8).fit(X, z)
    assert calls == [0]  # measured once, before the first cache
    assert held[0] == (8 if cached else 0)
    assert model.kv_cache_ is cached
    uses = []
    for handle in model.handles_:
        uses.extend(entry["use_cache"] for entry in handle["members"])
    assert uses == [cached] * 8
    warned = [
        str(w.message)
        for w in record
        if issubclass(w.category, lazy.PerformanceWarning)
    ]
    assert len(warned) == (0 if cached else 1)
    assert all("8 of its 8 members without" in m for m in warned)


@pytest.mark.checkpoint
def test_an_uncached_model_predicts_as_one_without_the_cache(monkeypatch, data):
    X, z, X_test = data
    _simulated_gpu(monkeypatch, 10, 1)  # 0.6 of 10 holds 6 of 8 caches
    with pytest.warns(lazy.PerformanceWarning) as record:
        model = _model(n_estimators=8).fit(X, z)
    assert len(record) == 1
    assert "8 of its 8 members without" in str(record[0].message)
    assert record[0].filename == __file__
    assert model.kv_cache_ is False
    np.testing.assert_array_equal(
        model.predict_proba(X_test),
        _model(n_estimators=8, kv_cache=False).fit(X, z).predict_proba(X_test),
    )


@pytest.mark.checkpoint
def test_an_unpickled_model_rebuilds_its_caches_only_if_all_fit(
    monkeypatch, data
):
    X, z, X_test = data
    model = _model(n_estimators=4).fit(X, z)
    before = model.predict_proba(X_test)
    restored = pickle.loads(pickle.dumps(model))
    held, calls = _simulated_gpu(monkeypatch, 5, 1)  # room for 3 of 4
    with pytest.warns(lazy.PerformanceWarning, match="4 of its 4 members"):
        after = restored.predict_proba(X_test)
    assert calls == [0]
    assert held[0] == 0
    assert restored.kv_cache_ is False
    np.testing.assert_allclose(after, before, rtol=1e-4, atol=1e-7)


def test_a_failed_cache_rebuild_measures_memory_without_its_caches(
    monkeypatch, data
):
    X, z, X_test = data
    fakes.install("limix", monkeypatch)
    model = _model(n_estimators=4).fit(X, z)
    expected = model.predict_proba(X_test)
    restored = pickle.loads(pickle.dumps(model))
    members = restored.handles_[0]["members"]

    def free(network):
        # A GPU of 7 units, less the caches still held; each takes 1.
        del network  # Unused.
        return 7 - sum(entry["cache"] is not None for entry in members)

    prefill = _limix_stream.prefill
    calls = []

    def fails_third(*args, **kwargs):
        calls.append(True)
        if len(calls) == 3:
            raise RuntimeError("out of memory")
        return prefill(*args, **kwargs)

    monkeypatch.setattr(limix, "_free_device_memory", free)
    monkeypatch.setattr(_limix_stream, "cache_bytes", lambda *args: 1)
    monkeypatch.setattr(_limix_stream, "prefill", fails_third)
    with pytest.raises(RuntimeError, match="out of memory"):
        restored.predict_proba(X_test)
    # Without the first run's two caches, the budget holds all four.
    np.testing.assert_array_equal(restored.predict_proba(X_test), expected)
    assert all(entry["use_cache"] for entry in members)
    assert restored.kv_cache_ is True


def test_threads_predicting_on_an_unpickled_model_wait_for_its_caches(
    monkeypatch, data
):
    X, z, X_test = data
    fakes.install("limix", monkeypatch)
    model = _model(n_estimators=2).fit(X, z)
    expected = model.predict_proba(X_test)
    restored = pickle.loads(pickle.dumps(model))
    contended = threads.watch_contention(
        monkeypatch, lambda obj: obj is restored
    )
    # The first rebuild waits until the other thread finds the estimator's
    # lock held: without that lock, that thread decodes with no cache.
    monkeypatch.setattr(
        _limix_stream,
        "prefill",
        threads.held_until(contended, _limix_stream.prefill),
    )
    answers = []

    def predict():
        answers.append(restored.predict_proba(X_test))

    assert threads.run(predict, predict)
    for answer in answers:
        np.testing.assert_array_equal(answer, expected)


def test_overlapping_silenced_calls_give_stdout_back():
    stdout = sys.stdout
    first_in = threading.Event()
    second_in = threading.Event()
    first_out = threading.Event()

    def first():
        with _limix_stream._silenced():
            first_in.set()
            # Without the lock, the second call is inside by now and would
            # restore stdout to this call's buffer after it leaves.
            second_in.wait(0.2)
        first_out.set()

    def second():
        first_in.wait(threads.TIMEOUT)
        with _limix_stream._silenced():
            second_in.set()
            first_out.wait(threads.TIMEOUT)

    assert threads.run(first, second)
    assert sys.stdout is stdout


def test_fitting_without_torch_says_how_to_install_limix(monkeypatch, data):
    monkeypatch.setitem(sys.modules, "torch", None)  # as if not installed
    X, z, _ = data
    with pytest.raises(ImportError, match=r"lazy-tfm\[limix\]") as caught:
        _model().fit(X, z)
    assert "'torch'" in str(caught.value)


def test_a_spread_float64_cannot_resolve_is_refused():
    borders = np.linspace(-3.0, 3.0, 5001)
    np.testing.assert_allclose(
        limix._bucket_edges(borders, 1e10, 1e3), borders * 1e3 + 1e10
    )
    with pytest.raises(ValueError, match="Centre or rescale"):
        limix._bucket_edges(borders, 1e10, 1e-5)


@pytest.mark.checkpoint
def test_fitting_a_target_with_a_tiny_spread_says_to_centre_it(data):
    X, z, _ = data
    with pytest.raises(ValueError, match="Centre or rescale"):
        _model().fit(X, 1e10 + 1e-5 * z)


def test_a_broken_torch_install_is_not_reworded(monkeypatch, data):
    real_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("libtorch_cuda.so: cannot open", name="_C")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)
    X, z, _ = data
    with pytest.raises(ImportError, match="libtorch_cuda") as caught:
        _model().fit(X, z)
    assert "lazy-tfm" not in str(caught.value)


# -- the differentiable forward pass -----------------------------------------


def _fit_plain(model, X, z, **params):
    """A LimiX model fitted without a transform or a clip."""
    return model(
        **{"n_estimators": 2, "device": "cpu", "progress": False, **params},
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X, z)


@pytest.mark.parametrize("params", [{}, {"bag_size": 120, "n_estimators": 3}])
def test_the_differentiable_pass_matches_predict_and_has_gradients(
    monkeypatch, data, params
):
    torch = pytest.importorskip("torch")
    X, z, X_test = data
    model = _fit_plain(fakes.install("limix", monkeypatch), X, z, **params)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(query, context, z)
    log_density = density.log_prob(z[: len(X_test)])
    expected = np.diag(model.predict_distribution(X_test).pdf(z[: len(X_test)]))
    # The fake's logits are float32 on both paths.
    np.testing.assert_allclose(
        log_density.detach().numpy(), np.log(expected), rtol=1e-5
    )
    log_density.sum().backward()
    assert query.grad.abs().sum() > 0 and context.grad.abs().sum() > 0
    assert not model._network().requires_grad


@pytest.mark.checkpoint
@pytest.mark.parametrize("gaps", [True, False])
@pytest.mark.parametrize("params", [{}, {"bag_size": 120, "n_estimators": 3}])
def test_the_differentiable_pass_matches_predict_on_the_checkpoint(
    data, params, gaps
):
    torch = pytest.importorskip("torch")
    X, z, X_test = data
    if not gaps:
        X, X_test = np.nan_to_num(X), np.nan_to_num(X_test)
    model = _fit_plain(limix.LimiXBarDistribution, X, z, **params)
    values = z[: len(X_test)]
    expected = np.diag(model.predict_distribution(X_test).pdf(values))
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(query, context, z)
    log_density = density.log_prob(values)
    # The cache and the uncached pass round differently in float32.
    np.testing.assert_allclose(
        np.exp(log_density.detach().numpy()),
        expected,
        atol=1e-5 * expected.max(),
    )
    log_density.sum().backward()
    for tensor in (query, context):
        assert tensor.grad.isfinite().all() and tensor.grad.abs().sum() > 0


def _with_upstreams_pipelines(monkeypatch):
    """The fake LimiX, but with upstream's own member pipelines.

    Returns:
        The backend's class, whose network is the fake's.
    """
    pipeline, load = limix._limix_preprocess.MemberPipeline, _limix_source.load
    model = fakes.install("limix", monkeypatch)
    monkeypatch.setattr(limix._limix_preprocess, "MemberPipeline", pipeline)
    monkeypatch.setattr(_limix_source, "load", load)
    return model


@pytest.mark.skipif(
    not limix_skip.source_present(), reason="needs LimiX's source"
)
@pytest.mark.parametrize("context_moves", [False, True])
def test_the_pass_runs_upstreams_recipe_as_predict_does(
    monkeypatch, data, context_moves
):
    torch = pytest.importorskip("torch")
    X, z, X_test = data
    model = _with_upstreams_pipelines(monkeypatch)(
        n_estimators=8, device="cpu", progress=False
    ).fit(X, z)
    expected = model.predict_distribution(X_test)
    tokens = [entry["pipeline"].token for entry in model.handles_[0]["members"]]
    assert tokens == list(limix._limix_preprocess.RECIPE.block)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(
        query, context, z, context_moves=context_moves
    )
    values = z[: len(X_test)]
    log_density = density.log_prob(values)
    # The fake's logits are float32 on both paths.
    np.testing.assert_allclose(
        log_density.detach().numpy(),
        np.log(np.diag(expected.pdf(values))),
        rtol=1e-5,
    )
    log_density.sum().backward()
    fakes.assert_no_gradient_in_gaps(query.grad, X_test)
    fakes.assert_no_gradient_in_gaps(context.grad, X)
    # The pass changes nothing that predict reads.
    again = model.predict_distribution(X_test)
    np.testing.assert_array_equal(again.masses, expected.masses)


@pytest.mark.checkpoint
@pytest.mark.parametrize("gaps", [True, False])
def test_the_pass_of_upstreams_recipe_matches_predict_on_the_checkpoint(
    data, gaps
):
    torch = pytest.importorskip("torch")
    X, z, X_test = data
    if not gaps:
        X, X_test = np.nan_to_num(X), np.nan_to_num(X_test)
    model = _model(n_estimators=8).fit(X, z)
    values = z[: len(X_test)]
    expected = model.predict_distribution(X_test)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    log_density = model._differentiable_density(query, context, z).log_prob(
        values
    )
    # predict's cache and the pass's whole forward round apart in float32,
    # as under "none".
    np.testing.assert_allclose(
        np.exp(log_density.detach().numpy()),
        np.diag(expected.pdf(values)),
        atol=1e-5 * np.diag(expected.pdf(values)).max(),
    )
    log_density.sum().backward()
    for tensor, table in ((query, X_test), (context, X)):
        assert tensor.grad.isfinite().all() and tensor.grad.abs().sum() > 0
        np.testing.assert_array_equal(tensor.grad[np.isnan(table)], 0.0)
    again = model.predict_distribution(X_test)
    np.testing.assert_array_equal(again.masses, expected.masses)


def test_a_constant_context_takes_the_cached_pass_with_the_queries_graph(
    monkeypatch, data
):
    torch = pytest.importorskip("torch")
    X, z, X_test = data
    model = _fit_plain(fakes.install("limix", monkeypatch), X, z)
    args = (
        model,
        X,
        z,
        X_test,
        lambda density: density.log_prob(z[: len(X_test)]),
    )
    calls = []
    cached_pass = limix._limix_stream.forward_graph_cached
    monkeypatch.setattr(
        limix._limix_stream,
        "forward_graph_cached",
        lambda *args, **kwargs: calls.append(1) or cached_pass(*args, **kwargs),
    )
    whole = fakes.query_pass(*args, constant=False)
    assert not calls
    cached = fakes.query_pass(*args, constant=True)
    assert len(calls) == 2  # one per member
    torch.testing.assert_close(cached, whole)
    assert whole[1].abs().sum() > 0


def test_a_constant_context_reads_fits_caches_only_when_it_is_fits_context(
    monkeypatch, data
):
    pytest.importorskip("torch")
    X, z, X_test = data
    assert np.isnan(X).any()  # A gap equals itself here.
    model = _fit_plain(fakes.install("limix", monkeypatch), X, z)
    caches = []
    cached_pass = limix._limix_stream.forward_graph_cached

    def recording(*args, cache, **kwargs):
        caches.append(cache)
        return cached_pass(*args, cache=cache, **kwargs)

    monkeypatch.setattr(limix._limix_stream, "forward_graph_cached", recording)
    moved = X.copy()
    row, column = np.argwhere(np.isfinite(X))[0]
    moved[row, column] += 1.0
    retargeted = z.copy()
    retargeted[0] += 1.0
    for context, target in ((X, z), (moved, z), (X, retargeted)):
        fakes.query_pass(
            model,
            context,
            target,
            X_test,
            lambda density: density.log_prob(z[: len(X_test)]),
            constant=True,
        )
    # The fake's prefill returns "cache"; one entry per member.
    assert caches == ["cache", "cache", None, None, None, None]


def test_kv_cache_false_keeps_the_whole_pass_in_a_constant_context(
    monkeypatch, data
):
    pytest.importorskip("torch")
    X, z, X_test = data
    model = _fit_plain(
        fakes.install("limix", monkeypatch), X, z, kv_cache=False
    )
    monkeypatch.setattr(limix._limix_stream, "forward_graph_cached", _refuse)
    value, gradient = fakes.query_pass(
        model,
        X,
        z,
        X_test,
        lambda density: density.log_prob(z[: len(X_test)]),
        constant=True,
    )
    assert gradient.abs().sum() > 0


def _refuse(*args, **kwargs):
    raise AssertionError("the cached pass ran with kv_cache=False")


@pytest.mark.checkpoint
def test_limix_with_a_constant_context_gives_the_densities_of_a_whole_pass(
    data,
):
    torch = pytest.importorskip("torch")
    X, z, X_test = data
    X, X_test = np.nan_to_num(X), np.nan_to_num(X_test)
    whole, cached = _whole_and_cached(X, z, X_test)
    # The cache and the whole pass round differently in float32, as
    # predict's cache and forward do. In float64 the two gradients agree
    # to 3e-10; in float32 the whole pass alone, with its context rows in
    # another order, moves them by up to 4e-3 relative, and each pass is
    # up to 6e-3 from float64's (#641).
    torch.testing.assert_close(cached[0], whole[0], rtol=0, atol=1e-4)
    torch.testing.assert_close(cached[1], whole[1], rtol=1e-2, atol=1e-4)


@pytest.mark.checkpoint
def test_limix_with_a_constant_context_reads_a_gap_as_a_whole_pass_does(data):
    torch = pytest.importorskip("torch")
    X, z, X_test = data
    assert np.isnan(X).any()
    whole, cached = _whole_and_cached(X, z, X_test)
    torch.testing.assert_close(cached[0], whole[0], rtol=0, atol=1e-4)
    # float32 rounds each gradient in proportion to the largest: on a
    # 4-core x86 CPU, these data differ by 1.4e-4 of the largest gradient,
    # and by 6e-5 with each gap filled by its context column's mean (not
    # the zeros of the test above), so the gaps add rounding, not error.
    scale = float(whole[1].abs().max())
    torch.testing.assert_close(cached[1], whole[1], rtol=0, atol=1e-3 * scale)
    # The network fills a gap itself; the gap reads no gradient.
    fakes.assert_no_gradient_in_gaps(cached[1], X_test)


def _whole_and_cached(X, z, X_test):
    """The pass's log densities and their gradients, whole and cached."""
    model = _fit_plain(limix.LimiXBarDistribution, X, z)
    args = (
        model,
        X,
        z,
        X_test,
        lambda density: density.log_prob(z[: len(X_test)]),
    )
    return (
        fakes.query_pass(*args, constant=False),
        fakes.query_pass(*args, constant=True),
    )


def _classification_data(X):
    """A three-class target aligned with the rows of ``X``."""
    return (np.arange(len(X)) % 3).astype(np.int64)


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_uncached_fit_uses_temporary_cache_when_one_member_fits(
    monkeypatch, data, task
):
    """Uncached fits still build one temporary cache when one fits."""
    torch = pytest.importorskip("torch")
    X, z, X_test = data
    fakes.install("limix", monkeypatch)
    # 0.6 * 13 = 7.8: < 8 caches (fit leaves kv_cache_ = False), >= 1 cache.
    _simulated_gpu(monkeypatch, 13, 1)
    target = z if task == "regression" else _classification_data(X)
    with pytest.warns(lazy.PerformanceWarning):
        model = _fit_plain(
            limix.LimiXBarDistribution, X, target, n_estimators=8, task=task
        )
    assert model.kv_cache_ is False
    caches = []
    cached_pass = limix._limix_stream.forward_graph_cached

    def recording(*args, cache, **kwargs):
        caches.append(cache)
        return cached_pass(*args, cache=cache, **kwargs)

    monkeypatch.setattr(limix._limix_stream, "forward_graph_cached", recording)
    loss_target = target[: len(X_test)]
    args = (
        model,
        X,
        target,
        X_test,
        lambda density: density.log_prob(loss_target),
    )
    whole = fakes.query_pass(*args, constant=False)
    cached = fakes.query_pass(*args, constant=True)
    assert caches == [None] * 8
    torch.testing.assert_close(cached, whole)
    assert cached[1].abs().sum() > 0


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_uncached_fit_falls_back_to_whole_pass_when_one_cache_exceeds_budget(
    monkeypatch, data, task
):
    """Constant passes stay uncached if even one cache exceeds budget."""
    torch = pytest.importorskip("torch")
    X, z, X_test = data
    fakes.install("limix", monkeypatch)
    # 0.6 * 1 = 0.6 < 1.0, so even a single temporary member cache refuses.
    _simulated_gpu(monkeypatch, 1, 1)
    target = z if task == "regression" else _classification_data(X)
    with pytest.warns(lazy.PerformanceWarning):
        model = _fit_plain(
            limix.LimiXBarDistribution, X, target, n_estimators=2, task=task
        )
    assert model.kv_cache_ is False
    monkeypatch.setattr(limix._limix_stream, "forward_graph_cached", _refuse)
    loss_target = target[: len(X_test)]
    args = (
        model,
        X,
        target,
        X_test,
        lambda density: density.log_prob(loss_target),
    )
    whole = fakes.query_pass(*args, constant=False)
    cached = fakes.query_pass(*args, constant=True)
    torch.testing.assert_close(cached, whole)
    assert cached[1].abs().sum() > 0


def test_a_moved_constant_context_respects_the_memory_budget(monkeypatch, data):
    """Fit's cache still replays on fit's context; moved contexts check room."""
    torch = pytest.importorskip("torch")
    X, z, X_test = data
    fakes.install("limix", monkeypatch)
    _simulated_gpu(monkeypatch, 20, 1)
    model = _fit_plain(limix.LimiXBarDistribution, X, z)
    assert model.kv_cache_ is True
    # Leave room for 0.6 * 1 = 0.6 < 1.0 cache on a moved context.
    monkeypatch.setattr(limix, "_free_device_memory", lambda network: 1)
    caches = []
    cached_pass = limix._limix_stream.forward_graph_cached

    def recording(*args, cache, **kwargs):
        caches.append(cache)
        return cached_pass(*args, cache=cache, **kwargs)

    monkeypatch.setattr(limix._limix_stream, "forward_graph_cached", recording)
    moved = X.copy()
    row, column = np.argwhere(np.isfinite(X))[0]
    moved[row, column] += 1.0
    fit_out = fakes.query_pass(
        model,
        X,
        z,
        X_test,
        lambda d: d.log_prob(z[: len(X_test)]),
        constant=True,
    )
    moved_args = (
        model,
        moved,
        z,
        X_test,
        lambda d: d.log_prob(z[: len(X_test)]),
    )
    moved_whole = fakes.query_pass(*moved_args, constant=False)
    moved_const = fakes.query_pass(*moved_args, constant=True)
    assert caches == ["cache", "cache"]
    assert fit_out[1].abs().sum() > 0
    torch.testing.assert_close(moved_const, moved_whole)


def test_classification_constant_context_uses_fits_caches_only_on_fits_context(
    monkeypatch, data
):
    pytest.importorskip("torch")
    X, _, X_test = data
    y = _classification_data(X)
    pipeline_cls = fakes.install("limix", monkeypatch)
    del pipeline_cls
    model = _fit_plain(limix.LimiXBarDistribution, X, y, task="classification")
    fit_dtypes = []
    orig_fit = limix._limix_preprocess.MemberPipeline.fit

    def spy_fit(self, values):
        fit_dtypes.append(values.dtype)
        return orig_fit(self, values)

    monkeypatch.setattr(limix._limix_preprocess.MemberPipeline, "fit", spy_fit)
    caches = []
    cached_pass = limix._limix_stream.forward_graph_cached

    def recording(*args, cache, **kwargs):
        caches.append(cache)
        return cached_pass(*args, cache=cache, **kwargs)

    monkeypatch.setattr(limix._limix_stream, "forward_graph_cached", recording)
    moved = X.copy()
    row, column = np.argwhere(np.isfinite(X))[0]
    moved[row, column] += 1.0
    relabeled = y.copy()
    relabeled[0], relabeled[1] = relabeled[1], relabeled[0]
    assert not np.array_equal(relabeled, y)
    for context, target in ((X, y), (moved, y), (X, relabeled)):
        fakes.query_pass(
            model,
            context,
            target,
            X_test,
            lambda density: density.log_prob(y[: len(X_test)]),
            constant=True,
        )
    assert caches == ["cache", "cache", None, None, None, None]
    assert fit_dtypes and all(dt == np.float32 for dt in fit_dtypes)


@pytest.mark.parametrize("fit_dtype", [np.float32, np.float64])
def test_member_pipeline_forward_preserves_fit_input_dtype(
    monkeypatch, fit_dtype
):
    """MemberPipeline.forward transforms numpy copies in fit's input dtype."""
    torch = pytest.importorskip("torch")
    seen_dtypes = []

    class _Worker:
        def __init__(self, n_cols):
            self.transformers_ = [("original", None, list(range(n_cols)))]

    class _Rebalance:
        svd_n_comp = 0

        def __init__(self, **_kwargs):
            self.worker = None

        def fit(self, X, _y, _seed):
            seen_dtypes.append(("fit", X.dtype))
            self.worker = _Worker(X.shape[1])

        def transform(self, X):
            seen_dtypes.append(("transform", X.dtype))
            return X, None

    class _Shuffler:
        def __init__(self, **_kwargs):
            self.feature_indices = None

        def fit(self, X, _y, _seed):
            self.feature_indices = list(range(X.shape[1]))

        def transform(self, X):
            return X, None

    class _Preprocess:
        RebalanceFeatureDistribution = _Rebalance
        FeatureShuffler = _Shuffler

    class _Loaded:
        preprocess = _Preprocess()

    monkeypatch.setattr(_limix_source, "load", _Loaded)
    pipe = _limix_preprocess.MemberPipeline(
        "auto_quantile", (1, 2, 3), shuffle=False
    )
    rng = np.random.default_rng(3)
    X_fit = rng.normal(size=(12, 3)).astype(fit_dtype)
    pipe.fit(X_fit)
    ctx_t = torch.tensor(X_fit, dtype=torch.float64)
    q_t = torch.tensor(X_fit[:2], dtype=torch.float64, requires_grad=True)
    seen_dtypes.clear()
    out_c, out_q = pipe.forward(ctx_t, q_t)
    assert seen_dtypes == [("transform", fit_dtype), ("transform", fit_dtype)]
    assert out_c.dtype == torch.float64 and out_q.dtype == torch.float64


@pytest.mark.checkpoint
def test_classification_auto_constant_context_reuses_fits_caches_on_checkpoint(
    monkeypatch, data
):
    """Default auto classification reuses fit's caches only on fit's context."""
    pytest.importorskip("torch")
    X, _, X_test = data
    y = _classification_data(X)
    model = limix.LimiXBarDistribution(
        n_estimators=2, device="cpu", progress=False, task="classification"
    ).fit(X, y)
    caches = []
    cached_pass = _limix_stream.forward_graph_cached

    def recording(*args, cache, **kwargs):
        caches.append(cache is not None)
        return cached_pass(*args, cache=cache, **kwargs)

    monkeypatch.setattr(_limix_stream, "forward_graph_cached", recording)
    moved = X.copy()
    row, column = np.argwhere(np.isfinite(X))[0]
    moved[row, column] += 1.0
    relabeled = y.copy()
    relabeled[0], relabeled[1] = relabeled[1], relabeled[0]
    for context, target in ((X, y), (moved, y), (X, relabeled)):
        val, grad = fakes.query_pass(
            model,
            context,
            target,
            X_test,
            lambda density: density.log_prob(y[: len(X_test)]),
            constant=True,
        )
        assert np.isfinite(val.detach().numpy()).all()
        assert grad.abs().sum() > 0
    assert caches == [True, True, False, False, False, False]


@pytest.mark.checkpoint
def test_classification_constant_pass_log_prob_matches_predict_proba(
    data,
):
    """Classification constant pass matches log(predict_proba) in float32."""
    torch = pytest.importorskip("torch")
    X, _, X_test = data
    y = _classification_data(X)
    model = limix.LimiXBarDistribution(
        n_estimators=2, device="cpu", progress=False, task="classification"
    ).fit(X, y)
    expected = np.log(model.predict_proba(X_test))
    query = torch.tensor(X_test, dtype=torch.float64, requires_grad=True)
    context = torch.tensor(X, dtype=torch.float64)
    with _differentiable.constant_context():
        density = model._differentiable_density(query, context, y)
        log_probs = torch.stack(
            [
                density.log_prob(np.full(len(X_test), cls))
                for cls in range(expected.shape[1])
            ],
            dim=-1,
        )
    # Main's float64 path differed by ~1.5e-4 here; float32 parity is tight.
    np.testing.assert_allclose(
        log_probs.detach().numpy(), expected, rtol=0, atol=5e-5
    )
    log_probs[:, 0].sum().backward()
    assert query.grad.isfinite().all() and query.grad.abs().sum() > 0


def test_forward_graph_cached_avoids_redundant_context_encodings(monkeypatch):
    """Single-level checkpoints avoid duplicate encoder and layer passes."""
    torch = pytest.importorskip("torch")

    class _SeqAttn(torch.nn.Module):
        def __init__(self, width, on_call):
            super().__init__()
            self.proj = torch.nn.Linear(width, width)
            self._on_call = on_call

        def forward(self, *, x, x_kv, y_type):
            del y_type
            self._on_call()
            # Shape after transpose(1, 2): (B, n_tok, n_rows, D).
            kv = x_kv.mean(dim=-2, keepdim=True)
            return (self.proj(x + kv),)

    def call_sequence_attention():
        return None

    class _Layer(torch.nn.Module):
        def __init__(self, width, on_call):
            super().__init__()
            self.pre_norm = True
            self.all_norm = True
            self.seq_attn_isolated = False
            self.layer_steps = [
                functools.partial(call_sequence_attention, index=0)
            ]
            self.layer_norms = torch.nn.ModuleList([torch.nn.Identity()])
            self.output_layer_norms = torch.nn.ModuleList([torch.nn.Identity()])
            self.sequence_attentions = torch.nn.ModuleList(
                [_SeqAttn(width, on_call)]
            )

        def forward(self, *args, **kwargs):
            del args, kwargs

    class _Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_proj = torch.nn.Linear(3, 8)
            self.features_per_group = 1
            self.y_token_k = 1
            self.encoder_calls = 0
            self.layer_calls = 0
            layers = [_Layer(8, self._count_layer) for _ in range(2)]
            self.transformer_encoder = torch.nn.Module()
            self.transformer_encoder.layers = torch.nn.ModuleList(layers)
            self.transformer_encoder.reg_y_emb_layer = 1
            self.transformer_encoder.cls_only_start_layer = -1
            self.reg_y_encoder_out_norm = torch.nn.Identity()
            self.out_proj = torch.nn.Linear(8, 10)

        def _count_layer(self):
            self.layer_calls += 1

        def _encoder(
            self,
            features,
            targets,
            eval_pos,
            *unused,
        ):
            del targets, unused
            self.encoder_calls += 1
            x = features["data"]  # (1, n_rows, 3)
            emb = self.embed_proj(x)  # (1, n_rows, 8)
            # Produce 4 tokens: 3 feature + 1 target token.
            tokens = emb.unsqueeze(2).repeat(1, 1, 4, 1)
            # Slight context/query interaction in encoder using eval_pos only.
            ctx_bias = tokens[:, :eval_pos].mean(dim=1, keepdim=True)
            tokens = tokens + 0.1 * ctx_bias
            y_type = torch.ones((1, x.shape[1]), device=x.device)
            return tokens, None, y_type

        def flatten_y_tokens(self, target_tokens):
            return target_tokens.squeeze(2)

        def decoder_for_regression_task(self, target_tokens, *_unused):
            return {"reg_output": self.out_proj(target_tokens)[None]}

        def forward(
            self,
            *,
            x,
            y,
            eval_pos,
            task_type,
            feature_positional_embedding_generator,
        ):
            del task_type, feature_positional_embedding_generator
            tokens, feature_mask, y_type = self._encoder(
                {"data": x}, {"data": y}, eval_pos
            )
            ctx_cache = _limix_stream._context_cache(
                self,
                tokens[:, :eval_pos],
                None,
                y_type[:, :eval_pos],
            )
            hidden = _limix_stream._decoded(
                self,
                *_limix_stream._query_rows(
                    eval_pos, tokens, feature_mask, y_type
                ),
                cache=ctx_cache,
                checkpointed=False,
                task="regression",
            )
            return {"reg_output": hidden[None]}

    net = _Network().eval()
    for param in net.parameters():
        param.requires_grad_(False)
    rng = np.random.default_rng(1)
    x_ctx = torch.tensor(rng.normal(size=(8, 3)), dtype=torch.float32)
    y = rng.normal(size=8).astype(np.float32)
    x_q_np = rng.normal(size=(4, 3)).astype(np.float32)

    # Fit cache built once beforehand.
    member = _limix_stream.Member(x_ctx.numpy(), y, seed=0)
    fit_cache = _limix_stream.prefill(net, member, mixed_precision=False)

    # Whole pass reference.
    q_ref = torch.tensor(x_q_np, requires_grad=True)
    ref_out = _limix_stream.forward_graph(
        net, x_ctx, y, q_ref, seed=0, mixed_precision=False
    )
    ref_out.sum().backward()

    # 1) Provided fit cache: 2 encoder calls (1 fwd, 1 bwd) & 4 layer calls.
    net.encoder_calls = 0
    net.layer_calls = 0
    q_fit = torch.tensor(x_q_np, requires_grad=True)
    out_fit = _limix_stream.forward_graph_cached(
        net, x_ctx, y, q_fit, seed=0, mixed_precision=False, cache=fit_cache
    )
    assert net.encoder_calls == 1
    assert net.layer_calls == 2
    out_fit.sum().backward()
    assert net.encoder_calls == 2
    assert net.layer_calls == 4
    torch.testing.assert_close(out_fit, ref_out)
    torch.testing.assert_close(q_fit.grad, q_ref.grad)

    # 2) Temporary cache (cache=None): 1 encoder call in forward (reused for
    #    cache), 3 total after backward; supports retain_graph=True.
    drops = []
    real_drop = _limix_stream._LazyCache.drop

    def spy_drop(self):
        drops.append(self._layers is not None)
        return real_drop(self)

    monkeypatch.setattr(_limix_stream._LazyCache, "drop", spy_drop)
    net.encoder_calls = 0
    net.layer_calls = 0
    q_tmp = torch.tensor(x_q_np, requires_grad=True)
    out_tmp = _limix_stream.forward_graph_cached(
        net, x_ctx, y, q_tmp, seed=0, mixed_precision=False, cache=None
    )
    assert net.encoder_calls == 1
    assert net.layer_calls == 4  # 2 layers x (1 context cache + 1 decode)
    assert drops == [True]  # dropped at end of forward
    (out_tmp[0].sum()).backward(retain_graph=True)
    assert net.encoder_calls == 3  # +1 cache rebuild +1 query grad recompute
    assert True in drops[1:]  # dropped during backward after layer 0
    grad_first = q_tmp.grad.clone()
    q_tmp.grad.zero_()
    (out_tmp[1:].sum()).backward()
    torch.testing.assert_close(grad_first + q_tmp.grad, q_ref.grad)


def _mixed_table(n_rows=120, *, task="regression", seed=0):
    """Mixed numeric + unordered categorical DataFrame with missing values."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(seed)
    color = rng.choice(["red", "green", "blue"], size=n_rows)
    flag = rng.choice(["yes", "no"], size=n_rows)
    x1 = rng.normal(size=n_rows)
    x2 = rng.normal(size=n_rows)
    frame = pd.DataFrame(
        {
            "x1": x1,
            "color": pd.Categorical(color, categories=["red", "green", "blue"]),
            "flag": pd.Categorical(flag, categories=["yes", "no"]),
            "x2": x2,
        }
    )
    frame.loc[0, "x1"] = np.nan
    frame.loc[5, "color"] = np.nan
    if task == "classification":
        scores = x1 + 2.0 * (color == "red") - 1.5 * (color == "blue")
        y = (scores > 0.0).astype(int)
    else:
        y = (
            x1
            + 3.0 * (color == "green")
            - 2.0 * (color == "blue")
            + 1.0 * (flag == "yes")
            + rng.normal(0, 0.1, size=n_rows)
        )
    return frame, y


def test_limix_declares_native_categorical():
    assert limix.LimiXBarDistribution.native_categorical is True
    assert lazy.models.capabilities("limix").native_categorical is True


@pytest.mark.parametrize(
    ("params", "expected_len"),
    [
        ({"transforms": "auto"}, 4),
        ({"transforms": "none"}, 4),
        ({"transforms": "quantile+original"}, 8),
        ({"transforms": "auto", "max_features": 2}, 2),
        ({"transforms": "auto", "bag_size": 80}, 4),
        ({"transforms": "auto", "categorical_features": [1, 2]}, 4),
    ],
)
def test_categorical_mask_reaches_limix_pipeline_in_its_own_order(
    monkeypatch, params, expected_len
):
    frame, y = _mixed_table(n_rows=100, task="regression", seed=1)
    if "categorical_features" in params:
        X = frame.assign(
            color=frame["color"].cat.codes.astype(float),
            flag=frame["flag"].cat.codes.astype(float),
        ).to_numpy()
    else:
        X = frame
    fakes.install("limix", monkeypatch)
    model = _model(**params).fit(X, y)
    for group, handle in zip(model.member_groups_, model.handles_, strict=True):
        assert group.permutation is None
        expected = model._categorical_columns(group)
        assert expected.size == expected_len
        for entry in handle["members"]:
            np.testing.assert_array_equal(
                entry["pipeline"].categorical_, expected
            )


def test_categorical_mask_reaches_limix_classifier_pipeline(monkeypatch):
    frame, y = _mixed_table(n_rows=100, task="classification", seed=2)
    fakes.install("limix", monkeypatch)
    model = _model(task="classification").fit(frame, y)
    for group, handle in zip(model.member_groups_, model.handles_, strict=True):
        expected = model._categorical_columns(group)
        for entry in handle["members"]:
            np.testing.assert_array_equal(
                entry["pipeline"].categorical_, expected
            )


def test_limix_forward_refuses_categorical_columns(monkeypatch):
    pytest.importorskip("torch")
    frame, y = _mixed_table(n_rows=60, task="regression", seed=3)
    fakes.install("limix", monkeypatch)
    model = _model().fit(frame, y)
    with pytest.raises(ValueError, match="no categorical column"):
        model._check_differentiable(context_moves=False)


@pytest.mark.checkpoint
def test_numeric_densities_match_explicit_no_categorical(data):
    X, y, X_test = data
    default = _model(n_estimators=2).fit(X, y)
    none_cat = _model(n_estimators=2, categorical_features=None).fit(X, y)
    np.testing.assert_array_equal(
        default.predict_proba(X_test), none_cat.predict_proba(X_test)
    )
    y_cls = _classification_data(X)
    cls_default = _model(n_estimators=2, task="classification").fit(X, y_cls)
    cls_none = _model(
        n_estimators=2, task="classification", categorical_features=None
    ).fit(X, y_cls)
    np.testing.assert_array_equal(
        cls_default.predict_proba(X_test), cls_none.predict_proba(X_test)
    )


@pytest.mark.checkpoint
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_real_limix_encodes_categorical_columns_differently_from_codes(task):
    pytest.importorskip("pandas")
    frame, y = _mixed_table(n_rows=120, task=task, seed=4)
    train_X, query_X = frame.iloc[:100].copy(), frame.iloc[100:].copy()
    # Add an unseen category in the query frame to check handling.
    query_X = query_X.assign(
        color=query_X["color"].cat.add_categories(["purple"])
    )
    query_X.iloc[0, query_X.columns.get_loc("color")] = "purple"
    codes_train = train_X.assign(
        color=train_X["color"]
        .cat.codes.astype(float)
        .where(train_X["color"].notna()),
        flag=train_X["flag"]
        .cat.codes.astype(float)
        .where(train_X["flag"].notna()),
    )
    codes_query = query_X.assign(
        color=query_X["color"]
        .cat.codes.astype(float)
        .where(query_X["color"].notna()),
        flag=query_X["flag"]
        .cat.codes.astype(float)
        .where(query_X["flag"].notna()),
    )
    native = _model(n_estimators=2, task=task).fit(train_X, y[:100])
    codes = _model(n_estimators=2, task=task, categorical_features=None).fit(
        codes_train, y[:100]
    )
    p_native = native.predict_proba(query_X)
    p_codes = codes.predict_proba(codes_query)
    assert np.isfinite(p_native).all()
    assert not np.array_equal(p_native, p_codes)
