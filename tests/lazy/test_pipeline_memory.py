# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Memory bounds, cache isolation, and continuous gradients across stages."""

from __future__ import annotations

import tracemalloc
import warnings

import fakes
import numpy as np
import pandas as pd
import pytest

import lazy
from lazy import _steps
from lazy import interp
from lazy.encoders import _base
from lazy.encoders import _cache
from lazy.models import _weights


def _make_fake_tabpfn(monkeypatch, **kwargs):
    cls = fakes.install("tabpfn", monkeypatch)
    return cls(n_estimators=1, device="cpu", progress=False, **kwargs)


def test_cold_and_warm_caches_match_predictions_and_bound_allocations(
    monkeypatch, tmp_path
):
    pytest.importorskip("torch")
    rng = np.random.default_rng(7410)
    n_ctx, n_q = 20, 6
    n = n_ctx + n_q
    imgs = [rng.uniform(0.0, 1.0, size=(16, 16, 3)) for _ in range(n)]
    seqs = [rng.normal(size=(48,)) for _ in range(n)]
    y = np.array(
        [
            img.mean() + 0.5 * seq.mean()
            for img, seq in zip(imgs, seqs, strict=True)
        ]
    )
    frame = pd.DataFrame({"img": imgs, "seq": seqs})
    x_ctx, y_ctx, x_q, y_q = frame[:n_ctx], y[:n_ctx], frame[n_ctx:], y[n_ctx:]
    grid = lazy.grid.Grid.linear(-3.0, 4.0, 128)
    img_cache = tmp_path / "img_cache"
    seq_cache = tmp_path / "seq_cache"

    def _build_pipe():
        return lazy.make_pipeline(
            lazy.Tabularizer(
                {
                    "img": lazy.image.Pixels(
                        size=2, batch_size=4, cache=img_cache
                    ),
                    "seq": lazy.time.Statistics(batch_size=6, cache=seq_cache),
                },
                n_columns=None,
                statistics=False,
            ),
            _make_fake_tabpfn(monkeypatch),
        )

    cold = _build_pipe().fit(x_ctx, y_ctx)
    cold_pred = cold.predict_distribution(x_q).on_grid(grid)
    cold_grad = interp.explain(
        cold, x_q, y_q, x_ctx, y_ctx, method="gradient", y_grid=grid
    )
    cold_ig = interp.explain(
        cold,
        x_q,
        y_q,
        x_ctx,
        y_ctx,
        method="integrated_gradients",
        n_steps=4,
        y_grid=grid,
    )
    assert any(img_cache.rglob("*.npy")) or any(img_cache.iterdir())
    assert any(seq_cache.rglob("*.npy")) or any(seq_cache.iterdir())

    # Warm run reads cached embeddings while keeping gradients live.
    warm = _build_pipe().fit(x_ctx, y_ctx)
    warm_pred = warm.predict_distribution(x_q).on_grid(grid)
    warm_grad = interp.explain(
        warm, x_q, y_q, x_ctx, y_ctx, method="gradient", y_grid=grid
    )
    warm_ig = interp.explain(
        warm,
        x_q,
        y_q,
        x_ctx,
        y_ctx,
        method="integrated_gradients",
        n_steps=4,
        y_grid=grid,
    )
    np.testing.assert_allclose(warm_pred, cold_pred, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        warm_grad.values, cold_grad.values, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        warm_ig.values, cold_ig.values, rtol=1e-12, atol=1e-12
    )
    assert np.isfinite(warm_grad.values).all()
    assert np.abs(warm_grad.item_values["img"]).sum() > 0.0
    assert np.abs(warm_grad.item_values["seq"]).sum() > 0.0

    # Peak Python allocation during IG does not explode as n_steps doubles.
    peaks = {}
    for steps in (4, 8):
        tracemalloc.start()
        interp.explain(
            warm,
            x_q[:2],
            y_q[:2],
            x_ctx,
            y_ctx,
            method="integrated_gradients",
            n_steps=steps,
            y_grid=grid,
        )
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks[steps] = peak
    assert peaks[8] <= 2.5 * peaks[4] + 2 * 1024 * 1024


def test_micro_batched_context_gradients_match_unchunked_and_cap_batches(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    seen_batches: list[int] = []

    class _SpyPixels(lazy.image.Pixels):
        def forward(self, items):
            seen_batches.append(len(items))
            return super().forward(items)

    rng = np.random.default_rng(7411)
    n_ctx, n_q = 18, 6
    n = n_ctx + n_q
    imgs = [rng.uniform(0.0, 1.0, size=(8, 8, 3)) for _ in range(n)]
    mag = rng.normal(size=n)
    y = np.array(
        [img.mean() + 0.3 * m for img, m in zip(imgs, mag, strict=True)]
    )
    frame = pd.DataFrame({"img": imgs, "mag": mag})
    x_ctx, y_ctx, x_q, y_q = frame[:n_ctx], y[:n_ctx], frame[n_ctx:], y[n_ctx:]
    grid = lazy.grid.Grid.linear(-3.0, 4.0, 128)

    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {"img": _SpyPixels(size=2, batch_size=3)},
            n_columns=None,
            statistics=False,
        ),
        _make_fake_tabpfn(monkeypatch),
    ).fit(x_ctx, y_ctx)

    monkeypatch.setattr(interp, "_QUERY_BUDGET", 4)
    seen_batches.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        chunked = interp.explain_context(
            model,
            x_q,
            y_q,
            x_ctx,
            y_ctx,
            method="gradient",
            through_encoders=True,
            y_grid=grid,
        )
    assert seen_batches
    assert max(seen_batches) <= 3

    monkeypatch.setattr(interp, "_item_sub_batch", lambda *a, **k: None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        unchunked = interp.explain_context(
            model,
            x_q,
            y_q,
            x_ctx,
            y_ctx,
            method="gradient",
            through_encoders=True,
            y_grid=grid,
        )
    np.testing.assert_allclose(
        chunked.values, unchunked.values, rtol=1e-11, atol=1e-11
    )
    assert np.isfinite(chunked.values).all()
    assert torch.isfinite(torch.as_tensor(chunked.full_values)).all()


def test_item_sub_batch_respects_encoder_batch_size_and_item_byte_footprint(
    monkeypatch,
):
    rng = np.random.default_rng(7412)
    tab_leaf = _steps.Leaf(
        ("x0", "x1"), np.zeros((4, 2)), np.zeros((4, 2)), per_column=True
    )
    seq_leaf = _steps.Leaf(
        ("s",), np.zeros((4, 32)), np.zeros((4, 32)), per_column=False
    )
    img_leaf = _steps.Leaf(
        ("i",),
        np.zeros((4, 16, 16, 3)),
        np.zeros((4, 16, 16, 3)),
        per_column=False,
    )
    assert interp._item_sub_batch([tab_leaf]) is None
    assert interp._item_sub_batch([seq_leaf]) == 8
    assert interp._item_sub_batch([img_leaf]) == 4

    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {"s": lazy.time.Statistics(batch_size=2)},
            n_columns=None,
            statistics=False,
        ),
        _make_fake_tabpfn(monkeypatch),
    ).fit(
        pd.DataFrame({"s": [rng.normal(size=16) for _ in range(8)]}),
        rng.normal(size=8),
    )
    assert interp._item_sub_batch([seq_leaf], model=model) == 2

    standalone = lazy.make_pipeline(
        lazy.time.Statistics(batch_size=3),
        _make_fake_tabpfn(monkeypatch),
    ).fit([rng.normal(size=16) for _ in range(8)], rng.normal(size=8))
    assert interp._item_sub_batch([seq_leaf], model=standalone) == 3

    item_bytes = int(img_leaf.queries[0].nbytes)
    monkeypatch.setattr(interp, "_ITEM_LEAF_BYTES_BUDGET", item_bytes * 2)
    assert interp._item_sub_batch([img_leaf]) == 2
    monkeypatch.setattr(interp, "_ITEM_LEAF_BYTES_BUDGET", item_bytes // 2)
    assert interp._item_sub_batch([img_leaf]) == 1

    # _pass_means respects sub_batch when checking ranked context predictions.
    import types  # noqa: PLC0415

    import torch  # noqa: PLC0415

    seen_chunks: list[int] = []

    class _DummyDist:
        def __init__(self, n):
            self._n = n

        def mean(self):
            return torch.zeros(self._n, dtype=torch.float64)

    dummy_path = types.SimpleNamespace(
        table=lambda ts: (seen_chunks.append(len(ts[0])), ts[0])[1],
        density=lambda q, _c: _DummyDist(len(q)),
    )
    means = interp._pass_means(
        dummy_path,
        torch.zeros((4, 2)),
        [np.zeros((10, 2))],
        sub_batch=3,
    )
    assert means.shape == (10,)
    assert seen_chunks == [3, 3, 3, 1]


def test_detached_embedding_raises_barrier_and_second_estimator_isolates(
    monkeypatch, tmp_path
):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("LAZY_DATA_HOME", str(tmp_path / "lazy_home"))
    monkeypatch.setattr(_weights, "_NETWORKS", {})

    class _DetachedEncoder(_base.BaseEncoder):
        modality = "time"
        gradient_kind = "differentiable"
        element_ndim = 0

        def __init__(self, *, batch_size=64, cache=False):
            self.batch_size = batch_size
            self.cache = cache

        def _identity_head(self):
            return ["test-detached"]

        def _width(self):
            return 2

        def _names(self):
            return ["m0", "m1"]

        def _array(self, item):
            return np.asarray(item, dtype=np.float64)

        def _encode(self, items):
            return np.array(
                [[float(np.mean(x)), float(np.std(x))] for x in items]
            )

        def forward(self, items):
            return torch.stack(
                [items.mean(dim=-1), items.std(dim=-1)], dim=-1
            ).detach()

    rng = np.random.default_rng(7413)
    items = [rng.normal(size=12) for _ in range(16)]
    det_enc = _DetachedEncoder(cache=tmp_path / "det_cache").fit(items)
    cached_vals = det_enc.transform(items)
    assert cached_vals.shape == (16, 2)
    tensor_in = torch.randn(4, 12, dtype=torch.float64, requires_grad=True)
    with pytest.raises(_steps.BarrierError):
        det_enc.forward(tensor_in)

    # Two live estimators with separate contexts and caches stay isolated.
    s1 = [rng.normal(0.0, 1.0, size=16) for _ in range(18)]
    s2 = [rng.normal(3.0, 2.0, size=16) for _ in range(18)]
    y1 = np.array([x.mean() for x in s1])
    y2 = np.array([-2.0 * x.mean() for x in s2])
    df1 = pd.DataFrame({"s": s1})
    df2 = pd.DataFrame({"s": s2})
    grid = lazy.grid.Grid.linear(-10.0, 10.0, 128)

    est1 = lazy.make_pipeline(
        lazy.Tabularizer(
            {"s": lazy.time.Statistics(cache=True)},
            n_columns=None,
            statistics=False,
        ),
        _make_fake_tabpfn(monkeypatch),
    ).fit(df1[:14], y1[:14])
    est2 = lazy.make_pipeline(
        lazy.Tabularizer(
            {"s": lazy.time.Statistics(cache=tmp_path / "c2")},
            n_columns=None,
            statistics=False,
        ),
        _make_fake_tabpfn(monkeypatch, random_state=3),
    ).fit(df2[:14], y2[:14])

    p1_before = est1.predict_distribution(df1[14:]).on_grid(grid)
    p2_before = est2.predict_distribution(df2[14:]).on_grid(grid)
    g1_before = interp.explain(
        est1,
        df1[14:],
        y1[14:],
        df1[:14],
        y1[:14],
        method="gradient",
        y_grid=grid,
    )
    _cache.clear_embedding_cache()
    _weights.clear_model_cache()
    p1_after = est1.predict_distribution(df1[14:]).on_grid(grid)
    p2_after = est2.predict_distribution(df2[14:]).on_grid(grid)
    g1_after = interp.explain(
        est1,
        df1[14:],
        y1[14:],
        df1[:14],
        y1[:14],
        method="gradient",
        y_grid=grid,
    )
    np.testing.assert_array_equal(p1_after, p1_before)
    np.testing.assert_array_equal(p2_after, p2_before)
    np.testing.assert_array_equal(g1_after.values, g1_before.values)


def test_discrete_boundaries_and_surrogate_gradients_are_reported(monkeypatch):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7414)
    n_ctx, n_q = 16, 4
    n = n_ctx + n_q
    curves = [rng.normal(size=(24, 2)) for _ in range(n)]
    notes = [
        " ".join(rng.choice(["red", "green", "blue"], 3)) for _ in range(n)
    ]
    cats = pd.Categorical(["a", "b", "c", "a"] * (n // 4))
    y = np.array([c[:, 0].mean() for c in curves]) + 0.1 * rng.normal(size=n)
    frame = pd.DataFrame({"lc": curves, "notes": notes, "kind": cats})
    x_ctx, y_ctx, x_q, y_q = frame[:n_ctx], y[:n_ctx], frame[n_ctx:], y[n_ctx:]

    from sklearn import preprocessing  # noqa: PLC0415

    # Text hashing and a discrete remainder transformer emit barrier warnings.
    barrier_model = lazy.make_pipeline(
        lazy.Tabularizer(
            {"lc": "time_cross_channel", "notes": "text_hashing"},
            n_columns=6,
            remainder=preprocessing.OneHotEncoder(sparse_output=False),
            statistics=False,
        ),
        _make_fake_tabpfn(monkeypatch),
    ).fit(x_ctx, y_ctx)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exp = interp.explain(
            barrier_model, x_q, y_q, x_ctx, y_ctx, method="gradient"
        )
    barrier_steps = {b.step for b in exp.barriers}
    assert any("notes" in s for s in barrier_steps)
    assert any("remainder" in s for s in barrier_steps)
    assert any("barrier" in str(w.message) for w in caught)
    assert np.isfinite(exp.values).all()

    unreduced_cat = lazy.make_pipeline(
        lazy.Tabularizer(
            {"lc": "time_cross_channel", "notes": "text_hashing"},
            n_columns=None,
            statistics=False,
        ),
        _make_fake_tabpfn(monkeypatch),
    ).fit(x_ctx, y_ctx)
    with pytest.raises(ValueError, match="to be numeric; these are not"):
        interp.explain(unreduced_cat, x_q, y_q, x_ctx, y_ctx, method="gradient")

    # CrossChannel xcorr_lag is piecewise-constant (zero gradient) while corr0
    # receives continuous gradients.
    cc = lazy.time.CrossChannel(n_octaves=2).fit([curves[0]])
    names = list(cc.get_feature_names_out())
    pair = torch.tensor(curves[0], dtype=torch.float64, requires_grad=True)
    out = cc.forward(pair[None])
    lag_idx = names.index("time_crosschannel_pair0_1_xcorr_lag")
    corr_idx = names.index("time_crosschannel_pair0_1_corr0")
    lag_grad = torch.autograd.grad(
        out[0, lag_idx], pair, retain_graph=True, allow_unused=True
    )[0]
    corr_grad = torch.autograd.grad(out[0, corr_idx], pair)[0]
    assert lag_grad is None or float(lag_grad.abs().max()) == 0.0
    assert float(corr_grad.abs().max()) > 0.0

    # Resample forward is continuous in observed values with fixed timestamps.
    resampler = lazy.time.Resample(step=1.0).fit(
        [
            pd.DataFrame(
                {
                    "time": [0.0, 1.0, 2.0],
                    "channel": ["g"] * 3,
                    "value": [1.0, 2.0, 3.0],
                }
            )
        ]
    )
    vals = torch.tensor(
        [1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True
    )
    times = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    mask = torch.ones(3, dtype=torch.bool)
    resampled = resampler.forward(
        vals[None, None, :], times[None, None, :], mask[None, None, :]
    )
    assert (
        float(torch.autograd.grad(resampled.sum(), vals)[0].abs().sum()) > 0.0
    )


@pytest.mark.checkpoint
def test_real_checkpoint_continuous_paths_match_finite_differences(
    monkeypatch, tmp_path
):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA checkpoint verification requires a GPU")
    from lazy import _paths  # noqa: PLC0415
    from lazy.models import _differentiable as differentiable  # noqa: PLC0415

    monkeypatch.setenv("LAZY_DATA_HOME", str(tmp_path / "lazy_home"))
    rng = np.random.default_rng(7415)
    n_ctx, n_q = 24, 2
    n = n_ctx + n_q
    grid = lazy.grid.Grid.linear(-2.0, 2.0, 128)

    def _v25_head():
        return lazy.TabPFNBarDistribution(
            version="v2.5",
            n_estimators=1,
            transforms=("none",),
            outlier_threshold=None,
            mixed_precision=False,
            device="cuda",
            progress=False,
        )

    # Case A1: Chronos-Bolt + non-ranking TabPFN v2.5 (float32).
    seqs = [rng.normal(size=48).astype(np.float64) for _ in range(n)]
    y_seq = np.array([s.mean() for s in seqs], dtype=np.float64)
    seq_frame = pd.DataFrame({"seq": seqs})
    x_ctx, y_ctx = seq_frame[:n_ctx], y_seq[:n_ctx]
    x_q, y_q = seq_frame[n_ctx:], y_seq[n_ctx:]
    seq_cache = tmp_path / "chronos_cache"

    def _seq_pipe():
        return lazy.make_pipeline(
            lazy.Tabularizer(
                {
                    "seq": lazy.time.Pretrained(
                        model="chronos-bolt-small",
                        device="cuda",
                        batch_size=4,
                        cache=seq_cache,
                    )
                },
                n_columns=4,
                statistics=False,
            ),
            _v25_head(),
        )

    cold_seq = _seq_pipe().fit(x_ctx, y_ctx)
    cold_seq_pred = cold_seq.predict_distribution(x_q).on_grid(grid)
    cold_seq_exp = interp.explain(
        cold_seq,
        x_q,
        y_q,
        x_ctx,
        y_ctx,
        method="gradient",
        metric="mean",
        y_grid=grid,
    )
    warm_seq = _seq_pipe().fit(x_ctx, y_ctx)
    warm_seq_pred = warm_seq.predict_distribution(x_q).on_grid(grid)
    np.testing.assert_allclose(
        warm_seq_pred, cold_seq_pred, rtol=1e-5, atol=1e-5
    )
    assert cold_seq_exp.smoothing_gap is None
    assert np.isfinite(cold_seq_exp.values).all()
    assert np.abs(cold_seq_exp.item_values["seq"]).sum() > 0.0

    # exp.values[0, 0, 0] is the directional derivative along (x - baseline).
    # Chronos-Bolt runs internally in float32, giving ~3e-5 error at h=1e-2.
    h_seq = 1e-2
    offset_seq = seqs[n_ctx] - np.mean(np.stack(seqs[:n_ctx]), axis=0)
    f_plus = float(
        cold_seq.predict_distribution(
            pd.DataFrame({"seq": [seqs[n_ctx] + h_seq * offset_seq]})
        ).mean()[0]
    )
    f_minus = float(
        cold_seq.predict_distribution(
            pd.DataFrame({"seq": [seqs[n_ctx] - h_seq * offset_seq]})
        ).mean()[0]
    )
    fd_seq = (f_plus - f_minus) / (2.0 * h_seq)
    np.testing.assert_allclose(
        float(cold_seq_exp.values[0, 0, 0]), fd_seq, rtol=5e-2, atol=1e-4
    )

    # Case A2: DINOv2 + non-ranking TabPFN v2.5 (float32).
    # Keep query pixels in [0.2, 0.8] inside [0.0, 1.0] context stretch bounds.
    imgs_ctx = [rng.uniform(0.0, 1.0, size=(64, 64, 3)) for _ in range(n_ctx)]
    imgs_q = [rng.uniform(0.2, 0.8, size=(64, 64, 3)) for _ in range(n_q)]
    imgs = imgs_ctx + imgs_q
    y_img = np.array([im.mean() for im in imgs], dtype=np.float64)
    img_frame = pd.DataFrame({"img": imgs})
    ix_ctx, iy_ctx = img_frame[:n_ctx], y_img[:n_ctx]
    ix_q, iy_q = img_frame[n_ctx:], y_img[n_ctx:]
    img_cache = tmp_path / "dino_cache"

    def _img_pipe():
        return lazy.make_pipeline(
            lazy.Tabularizer(
                {
                    "img": lazy.image.Pretrained(
                        model="dinov2-with-registers-small",
                        device="cuda",
                        batch_size=4,
                        cache=img_cache,
                    )
                },
                n_columns=4,
                statistics=False,
            ),
            _v25_head(),
        )

    cold_img = _img_pipe().fit(ix_ctx, iy_ctx)
    cold_img_pred = cold_img.predict_distribution(ix_q).on_grid(grid)
    cold_img_exp = interp.explain(
        cold_img,
        ix_q,
        iy_q,
        ix_ctx,
        iy_ctx,
        method="gradient",
        metric="mean",
        y_grid=grid,
    )
    warm_img = _img_pipe().fit(ix_ctx, iy_ctx)
    warm_img_pred = warm_img.predict_distribution(ix_q).on_grid(grid)
    np.testing.assert_allclose(
        warm_img_pred, cold_img_pred, rtol=1e-5, atol=1e-5
    )
    assert cold_img_exp.smoothing_gap is None
    assert np.isfinite(cold_img_exp.values).all()
    assert np.abs(cold_img_exp.item_values["img"]).sum() > 0.0

    # DINOv2 runs internally in float32, giving ~1.3e-5 error at h=1e-2.
    h_img = 1e-2
    offset_img = imgs_q[0] - np.mean(np.stack(imgs_ctx), axis=0)
    fi_plus = float(
        cold_img.predict_distribution(
            pd.DataFrame({"img": [imgs_q[0] + h_img * offset_img]})
        ).mean()[0]
    )
    fi_minus = float(
        cold_img.predict_distribution(
            pd.DataFrame({"img": [imgs_q[0] - h_img * offset_img]})
        ).mean()[0]
    )
    fd_img = (fi_plus - fi_minus) / (2.0 * h_img)
    np.testing.assert_allclose(
        float(cold_img_exp.values[0, 0, 0]), fd_img, rtol=5e-2, atol=1e-4
    )

    # Case B: Surrogate smoothed-rank path (Chronos-Bolt + TabPFN v3.5-fast).
    v35_model = lazy.make_pipeline(
        lazy.Tabularizer(
            {
                "seq": lazy.time.Pretrained(
                    model="chronos-bolt-small",
                    device="cuda",
                    batch_size=4,
                    cache=tmp_path / "chronos_v35_cache",
                )
            },
            n_columns=4,
            statistics=False,
        ),
        lazy.TabPFNBarDistribution(
            version="v3.5-fast",
            n_estimators=1,
            transforms=("none",),
            outlier_threshold=None,
            mixed_precision=False,
            device="cuda",
            progress=False,
        ),
    ).fit(x_ctx, y_ctx)
    v35_exp = interp.explain(
        v35_model,
        x_q,
        y_q,
        x_ctx,
        y_ctx,
        method="gradient",
        metric="mean",
        y_grid=grid,
    )
    assert v35_exp.smoothing_gap is not None
    assert np.isfinite(v35_exp.smoothing_gap).all()
    assert np.isfinite(v35_exp.values).all()
    path = _paths.build(
        v35_model, x_q, x_ctx, y_ctx, label="checkpoint", context_rows=False
    )
    h_v35 = 1e-3
    with torch.no_grad(), differentiable.smoothed_ranks(1):
        t_plus = torch.from_numpy((seqs[n_ctx] + h_v35 * offset_seq)[None])
        t_minus = torch.from_numpy((seqs[n_ctx] - h_v35 * offset_seq)[None])
        sv_plus = float(
            path.density(path.table([t_plus]), path.context).mean()[0]
        )
        sv_minus = float(
            path.density(path.table([t_minus]), path.context).mean()[0]
        )
    fd_v35 = (sv_plus - sv_minus) / (2.0 * h_v35)
    # Smoothed-rank surrogate derivative matches smoothed forward FD (~4e-5).
    np.testing.assert_allclose(
        float(v35_exp.values[0, 0, 0]), fd_v35, rtol=5e-2, atol=1e-4
    )

    # Case C: Discrete boundary: Chronos-T5 is reported as a barrier.
    t5_model = lazy.make_pipeline(
        lazy.Tabularizer(
            {
                "seq": lazy.time.Pretrained(
                    model="chronos-t5-tiny",
                    device="cuda",
                    batch_size=4,
                    cache=tmp_path / "t5_cache",
                )
            },
            n_columns=4,
            statistics=False,
        ),
        lazy.LazyModel("tabpfn", version="v3.5-fast", device="cuda"),
    ).fit(x_ctx, y_ctx)
    t5_exp = interp.explain(
        t5_model, x_q, y_q, x_ctx, y_ctx, method="gradient", y_grid=grid
    )
    assert any(
        "chronos" in b.reason.lower() or "seq" in b.step
        for b in t5_exp.barriers
    )
