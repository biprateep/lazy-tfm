# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Micro-batched item gradients and context gradients across pipeline stages."""

from __future__ import annotations

import gc
import types
import warnings
import weakref

import fakes
import numpy as np
import pandas as pd
import pytest

import lazy
from lazy import _steps
from lazy import interp


def _make_fake_tabpfn(monkeypatch, **kwargs):
    cls = fakes.install("tabpfn", monkeypatch)
    return cls(n_estimators=1, device="cpu", progress=False, **kwargs)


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


def test_chunked_context_gradients_drop_each_table_gradient_before_the_next(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7416)
    n_ctx, n_q = 12, 8
    n = n_ctx + n_q
    imgs = [rng.uniform(0.0, 1.0, size=(8, 8, 3)) for _ in range(n)]
    y = np.array([img.mean() for img in imgs])
    frame = pd.DataFrame({"img": imgs})
    x_ctx, y_ctx, x_q, y_q = frame[:n_ctx], y[:n_ctx], frame[n_ctx:], y[n_ctx:]
    grid = lazy.grid.Grid.linear(-3.0, 4.0, 128)

    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {"img": lazy.image.Pixels(size=2, batch_size=3)},
            n_columns=None,
            statistics=False,
        ),
        _make_fake_tabpfn(monkeypatch),
    ).fit(x_ctx, y_ctx)

    real_grad = torch.autograd.grad
    live_refs: list[weakref.ref[object]] = []
    density_calls = 0

    def _spy_grad(outputs, inputs, *args, **kwargs):
        nonlocal density_calls
        input_list = (
            list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
        )
        is_full_context_table = any(
            getattr(t, "shape", None) and t.shape[0] == n_ctx
            for t in input_list
        )
        if is_full_context_table:
            gc.collect()
            alive = sum(ref() is not None for ref in live_refs)
            assert alive == 0, (
                f"{alive} prior table gradient(s) stayed alive across steps"
            )
            density_calls += 1
        grads = real_grad(outputs, inputs, *args, **kwargs)
        if is_full_context_table:
            for g in grads:
                if g is not None:
                    live_refs.append(weakref.ref(g))
        return grads

    monkeypatch.setattr(torch.autograd, "grad", _spy_grad)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        result = interp.explain_context(
            model,
            x_q,
            y_q,
            x_ctx,
            y_ctx,
            method="gradient",
            metric=("cde_loss", "crps", "nll"),
            through_encoders=True,
            y_grid=grid,
        )
    assert density_calls == n_q * 3
    assert np.isfinite(result.values).all()


def test_grouped_reverse_context_gradients_bound_encoder_passes_and_free_groups(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    context_forwards = 0

    class _SpyPixels(lazy.image.Pixels):
        def forward(self, items):
            nonlocal context_forwards
            if len(items) <= 4:
                context_forwards += 1
            return super().forward(items)

    rng = np.random.default_rng(7417)
    n_ctx, n_q = 12, 6
    n = n_ctx + n_q
    imgs = [rng.uniform(0.0, 1.0, size=(8, 8, 3)) for _ in range(n)]
    y = np.array([img.mean() for img in imgs])
    frame = pd.DataFrame({"img": imgs})
    x_ctx, y_ctx, x_q, y_q = frame[:n_ctx], y[:n_ctx], frame[n_ctx:], y[n_ctx:]
    grid = lazy.grid.Grid.linear(-3.0, 4.0, 128)

    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {"img": _SpyPixels(size=2, batch_size=4)},
            n_columns=None,
            statistics=False,
        ),
        _make_fake_tabpfn(monkeypatch),
    ).fit(x_ctx, y_ctx)

    # 12 rows x 12 float64 features = 1152 bytes per table gradient.
    # A 4-gradient budget yields 3 groups for 6 queries x 2 metrics (12 values).
    one_grad_bytes = n_ctx * 12 * 8
    monkeypatch.setattr(interp, "_ITEM_LEAF_BYTES_BUDGET", one_grad_bytes * 4)
    monkeypatch.setattr(
        interp, "_encode_context_with_tangents", lambda *a, **k: (None, None)
    )

    real_grad = torch.autograd.grad
    density_calls = 0
    current_group_refs: list[weakref.ref[object]] = []

    def _spy_grad(outputs, inputs, *args, **kwargs):
        nonlocal density_calls
        input_list = (
            list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
        )
        is_full_context_table = any(
            getattr(t, "shape", None) and t.shape[0] == n_ctx
            for t in input_list
        )
        if is_full_context_table:
            if density_calls > 0 and density_calls % 4 == 0:
                gc.collect()
                alive = sum(ref() is not None for ref in current_group_refs)
                assert alive == 0, (
                    f"{alive} prior group gradient(s) stayed alive"
                )
                current_group_refs.clear()
            density_calls += 1
        grads = real_grad(outputs, inputs, *args, **kwargs)
        if is_full_context_table:
            for g in grads:
                if g is not None:
                    current_group_refs.append(weakref.ref(g))
        return grads

    monkeypatch.setattr(torch.autograd, "grad", _spy_grad)
    context_forwards = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        grouped = interp.explain_context(
            model,
            x_q,
            y_q,
            x_ctx,
            y_ctx,
            method="gradient",
            metric=("cde_loss", "nll"),
            through_encoders=True,
            y_grid=grid,
        )
    assert density_calls == n_q * 2
    # Budget 4608 B also caps sub_batch to 4608 // (8*8*3*8) = 3:
    # 4 context chunks for init + 2 query chunks + 3 groups x 4 context chunks.
    assert context_forwards == 4 + 2 + 3 * 4
    assert context_forwards < 4 + 2 + density_calls * 4

    with monkeypatch.context() as mp:
        mp.setattr(torch.autograd, "grad", real_grad)
        mp.setattr(interp, "_item_sub_batch", lambda *a, **k: None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", lazy.LazyWarning)
            unchunked = interp.explain_context(
                model,
                x_q,
                y_q,
                x_ctx,
                y_ctx,
                method="gradient",
                metric=("cde_loss", "nll"),
                through_encoders=True,
                y_grid=grid,
            )
    np.testing.assert_allclose(
        grouped.values, unchunked.values, rtol=1e-11, atol=1e-11
    )
    assert np.isfinite(grouped.values).all()


def test_item_sub_batch_respects_encoder_batch_size_and_item_byte_footprint(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7412)
    seq_leaf = _steps.Leaf(
        ("s",), np.zeros((4, 32)), np.zeros((4, 32)), per_column=False
    )
    img_leaf = _steps.Leaf(
        ("i",),
        np.zeros((4, 16, 16, 3)),
        np.zeros((4, 16, 16, 3)),
        per_column=False,
    )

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


@pytest.mark.checkpoint
def test_real_checkpoint_continuous_paths_match_finite_differences(
    monkeypatch, tmp_path
):
    torch = pytest.importorskip("torch")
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
            device="auto",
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
                        device="auto",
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
    # One float32 unit roundoff (2^-24 ~= 6.0e-8) in the predicted mean divided
    # by 2h (2e-3 at h=1e-3) adds ~3.0e-5 noise per ULP; measured diff is
    # 4.8e-6 (0.4%) CPU, 3.6e-5 (3.0%) CUDA.
    h_seq = 1e-3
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
        float(cold_seq_exp.values[0, 0, 0]), fd_seq, rtol=5e-2, atol=1e-5
    )

    # Micro-batched context gradient through Chronos-Bolt matches unchunked.
    ctx_x, ctx_y = seq_frame[:12], y_seq[:12]
    ctx_model = _seq_pipe().fit(ctx_x, ctx_y)
    chunked_ctx = interp.explain_context(
        ctx_model,
        x_q,
        y_q,
        ctx_x,
        ctx_y,
        method="gradient",
        metric="mean",
        through_encoders=True,
        y_grid=grid,
    )
    with monkeypatch.context() as mp:
        mp.setattr(interp, "_item_sub_batch", lambda *a, **k: None)
        unchunked_ctx = interp.explain_context(
            ctx_model,
            x_q,
            y_q,
            ctx_x,
            ctx_y,
            method="gradient",
            metric="mean",
            through_encoders=True,
            y_grid=grid,
        )
    np.testing.assert_allclose(
        chunked_ctx.values, unchunked_ctx.values, rtol=1e-5, atol=1e-5
    )
    assert np.isfinite(chunked_ctx.values).all()
    assert np.abs(chunked_ctx.values).sum() > 0.0

    # Case A2: DINOv2 + non-ranking TabPFN v2.5 (float32).
    # Keep query pixels in [0.2, 0.8] inside [0.0, 1.0] context stretch bounds.
    imgs_ctx = [rng.uniform(0.0, 1.0, size=(64, 64, 3)) for _ in range(n_ctx)]
    imgs_q = [rng.uniform(0.2, 0.8, size=(64, 64, 3)) for _ in range(n_q)]
    imgs = imgs_ctx + imgs_q
    y_img = np.array([5.0 * im.mean() for im in imgs], dtype=np.float64)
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
                        device="auto",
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

    # One float32 unit roundoff (2^-24 ~= 6.0e-8) in the predicted mean divided
    # by 2h (2e-3 at h=1e-3) adds ~3.0e-5 noise per ULP; measured diff with 5x
    # target scale is 2.9e-5 (2.8%) on CPU.
    h_img = 1e-3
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
        float(cold_img_exp.values[0, 0, 0]), fd_img, rtol=5e-2, atol=2e-5
    )

    # Case B: Surrogate smoothed-rank path (Chronos-Bolt + TabPFN v3.5-fast).
    v35_model = lazy.make_pipeline(
        lazy.Tabularizer(
            {
                "seq": lazy.time.Pretrained(
                    model="chronos-bolt-small",
                    device="auto",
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
            device="auto",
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
    # At h=1e-3, smoothed-rank forward FD matches autograd within float32
    # rounding + O(h^2): measured diff 1.3e-4 (1.1%) CPU, 4.3e-5 (0.4%) CUDA.
    fd_v35 = (sv_plus - sv_minus) / (2.0 * h_v35)
    np.testing.assert_allclose(
        float(v35_exp.values[0, 0, 0]), fd_v35, rtol=3e-2, atol=5e-5
    )

    # Case C: Discrete boundary: Chronos-T5 is reported as a barrier.
    t5_model = lazy.make_pipeline(
        lazy.Tabularizer(
            {
                "seq": lazy.time.Pretrained(
                    model="chronos-t5-tiny",
                    device="auto",
                    batch_size=4,
                    cache=tmp_path / "t5_cache",
                )
            },
            n_columns=4,
            statistics=False,
        ),
        lazy.LazyModel("tabpfn", version="v3.5-fast", device="auto"),
    ).fit(x_ctx, y_ctx)
    t5_exp = interp.explain(
        t5_model, x_q, y_q, x_ctx, y_ctx, method="gradient", y_grid=grid
    )
    assert any("chronos-t5" in b.reason.lower() for b in t5_exp.barriers)
