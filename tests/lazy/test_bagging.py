# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Bagging means the same on every backend: lazy's bags, fitted per bag.

Each backend's upstream model is replaced by its recording fake
(tests/lazy/fakes), so these run on a CPU with nothing downloaded: what is
checked is which rows, transforms and targets each member is handed, not
what a network makes of them. Every feature column is
``row + 1000 * column``, so a row's smallest value names it whatever order
its columns arrive in.
"""

import copy
import dataclasses
import pickle

import fakes
import numpy as np
import pytest

import lazy
from lazy import models
from lazy.models import _device
from lazy.models import _members
from lazy.models import _transforms
from lazy.models import limix
from lazy.models import tabfm
from lazy.models import tabpfn

N_ROWS, N_MEMBERS, BAG_ROWS, SEED = 60, 4, 25, 3

BACKENDS = sorted(lazy.ESTIMATORS)


@pytest.fixture
def data():
    """Features that name their rows, and targets, as a tuple (X, y)."""
    rows = np.arange(N_ROWS, dtype=float)[:, None]
    X = rows + 1000.0 * np.arange(3)
    y = np.random.default_rng(0).uniform(0.1, 1.5, N_ROWS)
    return X, y


def _bags(n_rows=N_ROWS):
    return _members.draw_bags(N_MEMBERS, BAG_ROWS, n_rows, SEED)


def _member_of(seed):
    """The member a group seed belongs to: a group's first member's."""
    seeds = {_members.member_seed(SEED, i): i for i in range(N_MEMBERS)}
    return seeds[seed]


def _fit(name, monkeypatch, X, y, **params):
    """A bagged fit (and, for TabFM, a prediction) on the fake backend."""
    recorder = fakes.Recorder()
    cls = fakes.install(name, monkeypatch, recorder)
    settings = {
        **fakes.settings(name),
        "n_estimators": N_MEMBERS,
        "bag_size": BAG_ROWS,
        "random_state": SEED,
        "device": "cpu",
        "progress": False,
        "kv_cache": name != "limix",
        **params,
    }
    est = cls(**settings).fit(X, y)
    # TabFM fits its classifiers when it predicts.
    est.predict_distribution(X[:3])
    return est, recorder


def _member_calls(recorder):
    """The rows each member was handed, from a seed-keyed recorder."""
    return {
        _member_of(seed): [call.rows for call in calls]
        for seed, calls in recorder.calls.items()
    }


# -- every member sees the same rows on every backend ------------------------


@pytest.mark.parametrize(
    "name",
    sorted(
        name
        for name, cls in lazy.ESTIMATORS.items()
        if not cls.supports_native_bagging
    ),
)
def test_each_member_is_handed_exactly_its_bag(name, monkeypatch, data):
    X, y = data
    _, recorder = _fit(name, monkeypatch, X, y)
    seen = _member_calls(recorder)
    assert sorted(seen) == list(range(N_MEMBERS))
    for member, bag in enumerate(_bags()):
        (rows,) = seen[member]
        np.testing.assert_array_equal(rows, bag)


@pytest.mark.parametrize("kv_cache", [True, False])
def test_tabfm_members_are_handed_their_bags_at_both_levels(
    monkeypatch, data, kv_cache
):
    """Coarse: bag i. Fine level j: the rows of bag i in coarse bin j."""
    X, y = data
    est, recorder = _fit("tabfm", monkeypatch, X, y, kv_cache=kv_cache)
    assert est.inference_ == ("stream" if kv_cache else "predict_proba")
    calls = recorder.calls["tabfm"]
    assert all(call.n_members == 1 for call in calls)
    bags = _bags()
    _, coarse_edges, _ = est._edges(est.y_context_, 0.0)
    coarse = tabfm._bin_labels(coarse_edges, est.y_context_)
    expected = [bag for bag in bags]
    for j in range(est.n_coarse_bins):
        level = np.flatnonzero(coarse == j)
        expected.extend(
            np.intersect1d(bag, level)
            for bag in bags
            if np.intersect1d(bag, level).size
        )
    assert len(calls) == len(expected)
    for call, rows in zip(calls, expected, strict=True):
        np.testing.assert_array_equal(call.rows, rows)


@pytest.mark.parametrize("name", BACKENDS)
def test_the_bags_are_the_plans_on_every_backend(name, monkeypatch, data):
    """And the plan's are draw_bags(m, k, n, seed), the paper's draw."""
    X, y = data
    est, _ = _fit(name, monkeypatch, X, y)
    planned = {}
    for group in est.member_groups_:
        rows = group.member_rows or (group.rows,)
        for member, member_rows in zip(group.members, rows, strict=True):
            planned[member.index] = member_rows
    for member, bag in enumerate(_bags()):
        np.testing.assert_array_equal(planned[member], bag)


# -- what is fitted on each member's bag -------------------------------------


@pytest.mark.parametrize("name", BACKENDS)
def test_a_scaffold_is_fitted_on_each_members_bag(name, monkeypatch, data):
    X, y = data
    est, _ = _fit(name, monkeypatch, X, y, transforms="robust")
    bags = _bags()
    assert len(est.member_groups_) == N_MEMBERS
    for group, fitted in zip(
        est.member_groups_, est.transformers_, strict=True
    ):
        (member,) = group.members
        np.testing.assert_array_equal(group.rows, bags[member.index])
        np.testing.assert_allclose(
            fitted._transformer.center_, np.median(X[group.rows], axis=0)
        )


def test_a_scaffolded_clip_is_fitted_on_each_members_bag(monkeypatch, data):
    """LimiX has no clip of its own, so lazy's SoftClip runs per bag."""
    X, y = data
    est, _ = _fit("limix", monkeypatch, X, y, outlier_threshold=2.0)
    for group, clipper in zip(est.member_groups_, est.clippers_, strict=True):
        reference = _transforms.SoftClip(2.0).fit(X[group.rows])
        probe = np.linspace(-5e3, 5e3, 7)[:, None] + np.zeros(3)
        np.testing.assert_array_equal(
            clipper.transform(probe), reference.transform(probe)
        )


def test_tabfm_members_refit_their_preprocessing_on_their_rows(
    monkeypatch, data
):
    """Standardisation, norm method and clip: on the member's own rows."""
    X, y = data
    _, recorder = _fit("tabfm", monkeypatch, X, y)
    for call in recorder.calls["tabfm"]:
        (mean,) = call.mean  # A member's view has one norm method.
        np.testing.assert_allclose(mean, call.features.mean(axis=0))
        np.testing.assert_array_equal(
            call.rows, np.unique(call.rows)
        )  # its own rows, each once


@pytest.mark.parametrize(
    "name", ["tabicl", "limix", "kumo", "exaone", "tabpoint"]
)
def test_the_target_is_standardised_on_each_members_bag(
    name, monkeypatch, data
):
    X, y = data
    _, recorder = _fit(name, monkeypatch, X, y)
    ddof = 1 if name == "limix" else 0
    for calls in recorder.calls.values():
        (call,) = calls
        np.testing.assert_allclose(call.y.mean(), 0.0, atol=1e-6)
        np.testing.assert_allclose(call.y.std(ddof=ddof), 1.0, rtol=1e-6)


def test_tabpfn_standardises_each_bag_itself(monkeypatch, data):
    """Each regressor is given its bag's raw targets, so scales on them."""
    X, y = data
    est, recorder = _fit("tabpfn", monkeypatch, X, y)
    for seed, (call,) in recorder.calls.items():
        bag = _bags()[_member_of(seed)]
        np.testing.assert_array_equal(call.y, y[bag])
        assert call.config["SUBSAMPLE_SAMPLES"] is None
    for handle in est.handles_:
        np.testing.assert_allclose(
            tabpfn._bucket_borders(handle),
            np.linspace(-3.0, 3.0, 11) * handle.y_train_std_
            + handle.y_train_mean_,
        )


# -- native grids under bagging ----------------------------------------------


@pytest.mark.parametrize("name", ["tabpfn", "limix"])
def test_the_native_grid_covers_every_members_buckets(name, monkeypatch, data):
    X, y = data
    est, _ = _fit(name, monkeypatch, X, y)
    edges = est.native_grid_.edges
    for handle in est.handles_:
        buckets = (
            tabpfn._bucket_borders(handle)
            if name == "tabpfn"
            else limix._bucket_edges(
                est.borders_, handle["mean"], handle["std"]
            )
        )
        assert np.isin(buckets, edges).all()


def test_tabicls_native_grid_spans_every_context_target(monkeypatch, data):
    """Not only the targets some bag drew."""
    X, y = data
    est, _ = _fit("tabicl", monkeypatch, X, y, bag_size=10)
    assert est._support == (y.min(), y.max())
    assert est.native_grid_.y_min < y.min() < y.max() < est.native_grid_.y_max


def test_tabfm_groups_share_the_whole_contexts_bins(monkeypatch, data):
    X, y = data
    est, _ = _fit("tabfm", monkeypatch, X, y, transforms=("none", "robust"))
    dist = est.predict_distribution(X[:2])
    np.testing.assert_array_equal(dist.bins, est.native_grid_.edges)


# -- TabPFN's memory and size limits -------------------------------------------


def test_tabpfns_bagged_members_share_one_network(monkeypatch, data):
    """One regressor per bag, but the network is loaded once, not per bag.

    Eight copies of TabPFN-3.5 made a bagged fit need more GPU memory than
    an unbagged one on four times the rows.
    """
    pytest.importorskip("tabpfn")

    X, y = data
    est, recorder = _fit("tabpfn", monkeypatch, X, y)
    assert len(est.handles_) == N_MEMBERS
    assert len(recorder.loads) == 1
    (network,) = est.handles_[0].models_
    assert all(handle.models_[0] is network for handle in est.handles_)
    # A fit may change the rest of a spec, so each regressor has its own.
    first, second = (h.configs_[0] for h in est.handles_[:2])
    assert first is not second
    est.fit(X, y)
    assert len(recorder.loads) == 1  # a refit reuses it (lazy._weights)
    assert est.handles_[0].models_[0] is network


# -- TabPFN's size limits ------------------------------------------------------


def test_tabpfn_takes_a_large_context_in_small_bags(monkeypatch, data):
    """Only the bag meets upstream's limit, so bagging is the way in."""
    X, y = data
    recorder = fakes.Recorder()
    cls = fakes.install("tabpfn", monkeypatch, recorder, limit=BAG_ROWS)
    est = cls(
        n_estimators=N_MEMBERS,
        bag_size=BAG_ROWS,
        device="cpu",
        random_state=SEED,
        progress=False,
    ).fit(X, y)
    assert len(est.handles_) == N_MEMBERS
    assert all(
        len(call.rows) == BAG_ROWS for (call,) in recorder.calls.values()
    )


@pytest.mark.parametrize(
    ("bag_size", "seen"),
    [(None, "the context has 60 rows"), (40, "each member's bag has 40")],
)
def test_tabpfn_says_bagging_below_its_limit_is_the_remedy(
    monkeypatch, data, bag_size, seen
):
    X, y = data
    cls = fakes.install("tabpfn", monkeypatch, limit=BAG_ROWS)
    est = cls(n_estimators=2, bag_size=bag_size, device="cpu", progress=False)
    with pytest.raises(ValueError, match="officially supported") as raised:
        est.fit(X, y)
    message = str(raised.value)
    assert seen in message
    assert f"bag_size={BAG_ROWS} (or fewer) with n_estimators >= 3" in message
    assert "ignore_pretraining_limits=True" in message
    assert "extrapolation" in message


def test_tabpfn_cpu_limit_error_gives_bagging_limit_and_gpu_remedies(
    monkeypatch, data
):
    X, y = data
    cls = fakes.install("tabpfn", monkeypatch)
    est = cls(n_estimators=2, bag_size=None, device="cpu", progress=False)
    est.n_context_ = len(X)
    est.bagging_ = False
    est.bag_rows_ = len(X)

    class _FakeConfig:
        MAX_CPU_SAMPLES = BAG_ROWS

    class _FakeReg:
        inference_config_ = _FakeConfig()

    err = RuntimeError("Running on CPU with more than 25 samples is disallowed")
    remedied = tabpfn._with_bagging_remedy(err, _FakeReg(), len(X), est)
    msg = str(remedied)
    assert f"bag_size={BAG_ROWS} (or fewer) with n_estimators >= 3" in msg
    assert "ignore_pretraining_limits=True" in msg
    assert "extrapolation" in msg
    assert "device='cuda'" in msg
    assert "device='mps'" not in msg


@pytest.mark.checkpoint
def test_tabpfn_bags_a_context_beyond_its_cpu_limit():
    """Upstream refuses over 5,000 rows on a CPU; bags of 1,000 run."""
    pytest.importorskip("tabpfn")
    generator = np.random.default_rng(0)
    X = generator.normal(size=(6_000, 3))
    y = X[:, 0] + generator.normal(0.0, 0.1, 6_000)
    params = {
        "version": "v3.5-fast",
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
    }
    with pytest.raises(RuntimeError, match="Bag the context below the limit"):
        tabpfn.TabPFNBarDistribution(**params, bag_size=5_500).fit(X, y)
    est = tabpfn.TabPFNBarDistribution(**params, bag_size=1_000).fit(X, y)
    networks = set()
    for handle in est.handles_:
        networks.update(map(id, handle.models_))
    assert len(est.handles_) == 2 and len(networks) == 1
    densities = est.predict_proba(X[:4])
    masses = densities * est.native_grid_.widths
    np.testing.assert_allclose(masses.sum(axis=1), 1.0, rtol=1e-6)


# -- seeds ---------------------------------------------------------------------


def test_member_seeds_of_neighbouring_seeds_do_not_overlap():
    """random_state + i gave member i at r the seed of member i - 1 at r + 1."""
    seeds = {
        r: {_members.member_seed(r, i) for i in range(64)} for r in range(32)
    }
    assert all(len(s) == 64 for s in seeds.values())
    for r in range(31):
        assert not seeds[r] & seeds[r + 1]


@pytest.mark.parametrize("bag_rows", [10, 20])
@pytest.mark.parametrize("native", [True, False])
def test_every_group_is_seeded_by_its_first_member(bag_rows, native):
    groups = _members.plan(
        n_estimators=6,
        transforms=_transforms.parse(("none", "robust")),
        native_transforms={"none": "none"},
        feature_shuffle=True,
        bag_rows=bag_rows,
        n_rows=20,
        n_features=3,
        random_state=SEED,
        supports_native_bagging=native,
    )
    for group in groups:
        assert group.seed == _members.member_seed(SEED, group.members[0].index)


def test_no_seed_draws_a_fresh_ensemble_each_fit(monkeypatch, data):
    X, y = data
    cls = fakes.install("tabicl", monkeypatch)
    params = {"n_estimators": 2, "random_state": None, "device": "cpu"}
    first = cls(**params).fit(X, y)
    second = cls(**params).fit(X, y)
    assert first.random_state_ != second.random_state_
    assert [g.seed for g in first.member_groups_] != [
        g.seed for g in second.member_groups_
    ]


@pytest.mark.parametrize("supports_native_bagging", [True, False])
@pytest.mark.parametrize("native_feature_shuffle", [True, False])
def test_a_model_that_shuffles_columns_itself_gets_no_permutation(
    supports_native_bagging, native_feature_shuffle
):
    groups = _members.plan(
        n_estimators=4,
        transforms=_transforms.parse(("none", "robust")),
        native_transforms={"none": "none"},
        feature_shuffle=True,
        bag_rows=10,
        n_rows=20,
        n_features=3,
        random_state=SEED,
        supports_native_bagging=supports_native_bagging,
        native_feature_shuffle=native_feature_shuffle,
    )
    lone = [group for group in groups if group.rows is not None]
    assert lone
    for group in lone:
        assert (group.permutation is None) == native_feature_shuffle
        assert group.feature_shuffle == native_feature_shuffle
    for group in groups:
        if group.rows is None:
            assert group.permutation is None
            assert group.feature_shuffle


# -- fitted ContextRecord and memory independence (#739) -----------------------


def test_fitted_context_record_tracks_policy_indices_coverage_and_weights(
    monkeypatch, data
):
    X, y = data
    fakes.install("limix", monkeypatch)

    # Full context: policy="full", every row seen once per member.
    full = lazy.LazyModel(
        "limix", n_estimators=N_MEMBERS, device="cpu", random_state=SEED
    ).fit(X, y)
    rec_full = full.context_
    assert isinstance(rec_full, models.ContextRecord)
    assert rec_full.policy == "full"
    assert rec_full.seed == SEED
    assert rec_full.n_context == N_ROWS
    assert rec_full.bag_rows == N_ROWS
    assert rec_full.stratified is False
    assert len(rec_full.indices) == N_MEMBERS
    for member_rows in rec_full.indices:
        np.testing.assert_array_equal(member_rows, np.arange(N_ROWS))
    np.testing.assert_array_equal(
        rec_full.inclusion_counts, np.full(N_ROWS, N_MEMBERS)
    )
    assert rec_full.coverage == 1.0
    assert rec_full.uncovered_rows.size == 0
    np.testing.assert_allclose(
        rec_full.member_weights, np.full(N_MEMBERS, 1.0 / N_MEMBERS)
    )

    # Independent bags with uncovered rows (2 bags of 10 out of 60 rows).
    bags = _members.draw_bags(2, 10, N_ROWS, SEED)
    bagged = lazy.LazyModel(
        "limix",
        n_estimators=2,
        bag_size=10,
        device="cpu",
        random_state=SEED,
    ).fit(X, y)
    rec_bag = bagged.context_
    assert rec_bag.policy == "independent_bags"
    assert rec_bag.seed == SEED
    assert rec_bag.n_context == N_ROWS
    assert rec_bag.bag_rows == 10
    assert rec_bag.stratified is False
    assert len(rec_bag.indices) == 2
    for got, expected in zip(rec_bag.indices, bags, strict=True):
        np.testing.assert_array_equal(got, expected)
    counts = np.bincount(np.concatenate(bags), minlength=N_ROWS)
    np.testing.assert_array_equal(rec_bag.inclusion_counts, counts)
    assert rec_bag.coverage == pytest.approx(np.count_nonzero(counts) / N_ROWS)
    np.testing.assert_array_equal(
        rec_bag.uncovered_rows, np.flatnonzero(counts == 0)
    )
    assert rec_bag.uncovered_rows.size > 0
    np.testing.assert_allclose(rec_bag.member_weights, [0.5, 0.5])

    # Stratified classification bags and single-class / constant-target fits.
    labels = np.arange(N_ROWS) % 3
    clf = lazy.LazyClassifier(
        "limix",
        n_estimators=N_MEMBERS,
        bag_size=BAG_ROWS,
        device="cpu",
        random_state=SEED,
    ).fit(X, labels)
    assert clf.context_.policy == "independent_bags"
    assert clf.context_.stratified is True
    assert clf.context_.bag_rows == BAG_ROWS

    const_reg = lazy.LazyModel(
        "limix", n_estimators=2, device="cpu", random_state=SEED
    ).fit(X, np.full(N_ROWS, 3.5))
    assert const_reg.context_.policy == "full"
    assert const_reg.context_.coverage == 1.0
    assert len(const_reg.context_.indices) == 2

    const_clf = lazy.LazyClassifier(
        "limix", n_estimators=2, device="cpu", random_state=SEED
    ).fit(X, np.zeros(N_ROWS, dtype=int))
    assert const_clf.context_.policy == "full"
    assert const_clf.context_.coverage == 1.0
    assert len(const_clf.context_.indices) == 2


def _assert_read_only_record(rec: models.ContextRecord) -> None:
    """Checks that every array field on ``rec`` rejects in-place writes."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        rec.coverage = 0.0  # type: ignore[misc]
    for arr in (*rec.indices, rec.inclusion_counts, rec.uncovered_rows):
        assert not arr.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            arr[:1] = 0
    assert not rec.member_weights.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        rec.member_weights[:1] = 1.0


def test_context_record_is_read_only_and_pickles(monkeypatch, data):
    X, y = data
    fakes.install("tabicl", monkeypatch)
    est = lazy.LazyModel(
        "tabicl", n_estimators=2, bag_size=10, device="cpu", random_state=SEED
    ).fit(X, y)
    rec = est.context_
    _assert_read_only_record(rec)
    with pytest.raises(TypeError, match="unhashable"):
        hash(rec)

    for restored_est in (
        pickle.loads(pickle.dumps(est)),
        copy.deepcopy(est),
    ):
        assert restored_est.context_ == rec
        _assert_read_only_record(restored_est.context_)
    for restored_rec in (
        pickle.loads(pickle.dumps(rec)),
        copy.deepcopy(rec),
    ):
        assert restored_rec == rec
        _assert_read_only_record(restored_rec)

    # Pre-PR pickles lack any stored context_ attribute and still resolve it.
    assert "context_" not in est.estimator_.__dict__
    other = lazy.LazyModel(
        "tabicl",
        n_estimators=2,
        bag_size=10,
        device="cpu",
        random_state=SEED + 1,
    ).fit(X, y)
    assert other.context_ != rec
    assert rec != "not a record"
    assert restored_rec.policy == rec.policy
    assert restored_rec.seed == rec.seed
    assert restored_rec.coverage == rec.coverage
    np.testing.assert_array_equal(
        restored_rec.inclusion_counts, rec.inclusion_counts
    )
    np.testing.assert_array_equal(
        restored_rec.uncovered_rows, rec.uncovered_rows
    )
    np.testing.assert_array_equal(
        restored_rec.member_weights, rec.member_weights
    )
    for r_idx, e_idx in zip(restored_rec.indices, rec.indices, strict=True):
        np.testing.assert_array_equal(r_idx, e_idx)

    # Constant target and single-class fits also backfill context_ after pickle.
    const_reg = lazy.LazyModel(
        "tabicl", n_estimators=2, device="cpu", random_state=SEED
    ).fit(X, np.full(N_ROWS, 3.5))
    const_clf = lazy.LazyClassifier(
        "tabicl", n_estimators=2, device="cpu", random_state=SEED
    ).fit(X, np.zeros(N_ROWS, dtype=int))
    for fit_est in (const_reg, const_clf):
        loaded = pickle.loads(pickle.dumps(fit_est))
        assert loaded.context_ == fit_est.context_
        _assert_read_only_record(loaded.context_)


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_member_indices_are_identical_across_two_device_memory_limits(
    monkeypatch, data, task
):
    X, y = data
    target = y if task == "regression" else (np.arange(N_ROWS) % 3)

    seen_calls = []
    contexts = []
    outputs = []
    for free_bytes, expected_cached in ((100, True), (1, False)):
        recorder = fakes.Recorder()
        cls = fakes.install("limix", monkeypatch, recorder)
        monkeypatch.setattr(
            limix, "_free_device_memory", lambda _n, limit=free_bytes: limit
        )
        for helper in (
            "free_memory",
            "memory_allowance",
            "dedicated_memory_left",
        ):
            monkeypatch.setattr(
                _device, helper, lambda _d="cpu", limit=free_bytes: limit
            )
        monkeypatch.setattr(
            limix._limix_stream, "cache_bytes", lambda *_a, **_kw: 1
        )
        cls_rows: list[np.ndarray] = []
        if task == "classification":
            orig_scaler = limix._fit_cls_scaler

            def record_scaler(
                features,
                _orig=orig_scaler,
                _out=cls_rows,
            ):
                _out.append(fakes.row_ids(features))
                return _orig(features)

            monkeypatch.setattr(limix, "_fit_cls_scaler", record_scaler)
        est = cls(
            n_estimators=N_MEMBERS,
            bag_size=BAG_ROWS,
            device="cpu",
            random_state=SEED,
            progress=False,
            task=task,
        )
        if expected_cached:
            est.fit(X, target)
        else:
            with pytest.warns(lazy.PerformanceWarning):
                est.fit(X, target)
        assert est.kv_cache_ is expected_cached
        if task == "regression":
            seen_calls.append(_member_calls(recorder))
        else:
            seen_calls.append({k: [rows] for k, rows in enumerate(cls_rows)})
        outputs.append(est.predict_proba(X[:8]))
        contexts.append(est.context_)

    high_calls, low_calls = seen_calls
    high_ctx, low_ctx = contexts
    np.testing.assert_array_equal(outputs[0], outputs[1])
    assert high_ctx == low_ctx
    assert high_ctx.policy == low_ctx.policy == "independent_bags"
    assert high_ctx.seed == low_ctx.seed == SEED
    assert high_ctx.coverage == low_ctx.coverage
    np.testing.assert_array_equal(
        high_ctx.inclusion_counts, low_ctx.inclusion_counts
    )
    np.testing.assert_array_equal(
        high_ctx.uncovered_rows, low_ctx.uncovered_rows
    )
    for k in range(N_MEMBERS):
        np.testing.assert_array_equal(high_ctx.indices[k], low_ctx.indices[k])
        np.testing.assert_array_equal(high_calls[k][0], low_calls[k][0])
        np.testing.assert_array_equal(high_calls[k][0], high_ctx.indices[k])
