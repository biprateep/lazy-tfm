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


def test_detached_encoder_raises_barrier_error_in_chunked_context_gradients(
    monkeypatch,
):
    pytest.importorskip("torch")

    class _DetachedPixels(lazy.image.Pixels):
        def forward(self, items):
            return super().forward(items).detach()

    rng = np.random.default_rng(7417)
    n_ctx, n_q = 40, 4
    n = n_ctx + n_q
    imgs = [rng.uniform(0.0, 1.0, size=(8, 8, 3)) for _ in range(n)]
    num = rng.normal(size=n)
    y = np.array([im.mean() + 0.2 * x for im, x in zip(imgs, num, strict=True)])
    frame = pd.DataFrame({"img": imgs, "num": num})
    x_ctx, y_ctx, x_q, y_q = frame[:n_ctx], y[:n_ctx], frame[n_ctx:], y[n_ctx:]

    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {"img": _DetachedPixels(size=4, batch_size=4)},
            n_columns=None,
            statistics=False,
        ),
        _make_fake_tabpfn(monkeypatch),
    ).fit(x_ctx, y_ctx)

    with (
        warnings.catch_warnings(),
        pytest.raises(_steps.BarrierError, match="detached"),
    ):
        warnings.simplefilter("ignore", lazy.LazyWarning)
        interp.explain_context(
            model,
            x_q,
            y_q,
            x_ctx,
            y_ctx,
            method="gradient",
            through_encoders=True,
        )


def test_first_order_only_encoder_raises_barrier_error_in_context_gradients(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    from torch.autograd import function as autograd_function  # noqa: PLC0415
    from torch.nn import functional as nn_functional  # noqa: PLC0415

    class _OnceIdentity(torch.autograd.Function):
        @staticmethod  # noqa: GS011 - torch's autograd API.
        def forward(ctx, x):
            return x.clone()

        @staticmethod  # noqa: GS011 - torch's autograd API.
        @autograd_function.once_differentiable
        def backward(ctx, grad_output):
            return grad_output.clone()

    class _NumpyIdentity(torch.autograd.Function):
        @staticmethod  # noqa: GS011 - torch's autograd API.
        def forward(ctx, x):
            return x.clone()

        @staticmethod  # noqa: GS011 - torch's autograd API.
        def backward(ctx, grad_output):
            arr = grad_output.detach().cpu().numpy().copy()
            return torch.from_numpy(arr).to(
                grad_output.device, grad_output.dtype
            )

    class _OncePixels(lazy.image.Pixels):
        def forward(self, items):
            return _OnceIdentity.apply(super().forward(items))

    class _NumpyPixels(lazy.image.Pixels):
        def forward(self, items):
            return _NumpyIdentity.apply(super().forward(items))

    ctc_calls = 0

    class _CtcPixels(lazy.image.Pixels):
        def forward(self, items):
            nonlocal ctc_calls
            ctc_calls += 1
            out = super().forward(items)
            n_rows = len(out)
            log_probs = nn_functional.log_softmax(
                out.reshape(n_rows, 4, 3), dim=2
            ).transpose(0, 1)
            loss = nn_functional.ctc_loss(
                log_probs,
                torch.ones(n_rows, dtype=torch.long),
                torch.full((n_rows,), 4, dtype=torch.long),
                torch.ones(n_rows, dtype=torch.long),
            )
            return out + 0.01 * loss

    boom_calls = 0

    class _BoomPixels(lazy.image.Pixels):
        def forward(self, items):
            nonlocal boom_calls
            if torch.is_grad_enabled():
                boom_calls += 1
                raise RuntimeError("boom")
            return super().forward(items)

    rng = np.random.default_rng(7419)
    n_ctx, n_q = 24, 4
    n = n_ctx + n_q
    imgs = [rng.uniform(0.0, 1.0, size=(8, 8, 3)) for _ in range(n)]
    num = rng.normal(size=n)
    y = np.array([im.mean() + 0.2 * x for im, x in zip(imgs, num, strict=True)])
    frame = pd.DataFrame({"img": imgs, "num": num})
    x_ctx, y_ctx, x_q, y_q = frame[:n_ctx], y[:n_ctx], frame[n_ctx:], y[n_ctx:]

    def _fit(encoder, *, statistics: bool = False):
        return lazy.make_pipeline(
            lazy.Tabularizer(
                {"img": encoder}, n_columns=None, statistics=statistics
            ),
            _make_fake_tabpfn(monkeypatch),
        ).fit(x_ctx, y_ctx)

    for statistics in (False, True):
        model = _fit(_OncePixels(size=2, batch_size=4), statistics=statistics)
        with (
            warnings.catch_warnings(),
            pytest.raises(
                _steps.BarrierError,
                match=r"_OncePixels.*twice differentiable",
            ),
        ):
            warnings.simplefilter("ignore", lazy.LazyWarning)
            interp.explain_context(
                model,
                x_q,
                y_q,
                x_ctx,
                y_ctx,
                method="gradient",
                through_encoders=True,
            )

    numpy_model = _fit(_NumpyPixels(size=2, batch_size=4))
    with (
        warnings.catch_warnings(),
        pytest.raises(
            _steps.BarrierError,
            match=r"_NumpyPixels.*twice differentiable",
        ),
    ):
        warnings.simplefilter("ignore", lazy.LazyWarning)
        interp.explain_context(
            numpy_model,
            x_q,
            y_q,
            x_ctx,
            y_ctx,
            method="gradient",
            through_encoders=True,
        )

    ctc_model = _fit(_CtcPixels(size=2, batch_size=4))
    ctc_calls = 0
    with (
        warnings.catch_warnings(),
        pytest.raises(
            _steps.BarrierError,
            match=r"_CtcPixels.*twice differentiable.*_ctc_loss_backward",
        ),
    ):
        warnings.simplefilter("ignore", lazy.LazyWarning)
        interp.explain_context(
            ctc_model,
            x_q,
            y_q,
            x_ctx,
            y_ctx,
            method="gradient",
            through_encoders=True,
        )
    assert ctc_calls == 1

    boom_model = _fit(_BoomPixels(size=2, batch_size=4))
    boom_calls = 0
    with warnings.catch_warnings(), pytest.raises(RuntimeError, match="boom"):
        warnings.simplefilter("ignore", lazy.LazyWarning)
        interp.explain_context(
            boom_model,
            x_q,
            y_q,
            x_ctx,
            y_ctx,
            method="gradient",
            through_encoders=True,
        )
    assert boom_calls == 1

    class _FakeNode:
        next_functions = ()

        def __init__(self, node_name: str):
            self._name = node_name

        def name(self) -> str:
            return self._name

    for error_name in (
        "torch::autograd::Error",
        "struct torch::autograd::Error",
        "class torch::autograd::Error",
    ):
        assert interp._has_autograd_error(_FakeNode(error_name))
    assert not interp._has_autograd_error(_FakeNode("AddBackward0"))


def test_context_gradients_through_sparse_resize_and_sdpa_match_unchunked(
    monkeypatch, tmp_path
):
    torch = pytest.importorskip("torch")
    from fakes import encoders as fake_encoders  # noqa: PLC0415

    from lazy import _paths  # noqa: PLC0415

    cls = fakes.install("tabpfn", monkeypatch)
    fake_encoders.install(monkeypatch, tmp_path)
    rng = np.random.default_rng(7418)
    n_ctx, n_q = 12, 6
    n = n_ctx + n_q
    y = rng.normal(size=n)
    grid = lazy.grid.Grid.linear(-3.0, 4.0, 128)

    # DINOv2 exercises sparse resize (_sparse_addmm); MOMENT exercises CPU
    # flash-attention SDPA falling back to math SDPA for second derivatives.
    cases = [
        (
            "img",
            pd.DataFrame(
                {"img": [rng.uniform(0.0, 1.0, (32, 32, 3)) for _ in range(n)]}
            ),
            lazy.image.Pretrained(
                model="dinov2-with-registers-small", device="cpu", batch_size=4
            ),
            8,
        ),
        (
            "spec",
            pd.DataFrame({"spec": [rng.normal(size=64) for _ in range(n)]}),
            lazy.spectrum.Pretrained(
                model="moment-1-small", device="cpu", batch_size=4
            ),
            8,
        ),
    ]
    for col, frame, encoder, max_calls in cases:
        x_ctx, y_ctx = frame[:n_ctx], y[:n_ctx]
        x_q, y_q = frame[n_ctx:], y[n_ctx:]
        model = lazy.make_pipeline(
            lazy.Tabularizer({col: encoder}, n_columns=4, statistics=False),
            cls(
                version="v2.5",
                n_estimators=1,
                transforms=("none",),
                outlier_threshold=None,
                device="cpu",
                progress=False,
            ),
        ).fit(x_ctx, y_ctx)

        fitted_encoder = model[0].encoders_[col]
        orig_forward = fitted_encoder.forward
        calls = 0

        def _spy_forward(items, _orig=orig_forward):
            nonlocal calls
            calls += 1
            return _orig(items)

        with monkeypatch.context() as mp:
            mp.setattr(fitted_encoder, "forward", _spy_forward)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", lazy.LazyWarning)
                chunked = interp.explain_context(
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
        # Bounded to context chunks (primal+tangent) plus query chunks, never
        # scaling with queries * metrics (6 * 3 = 18 values).
        assert calls <= max_calls

        with monkeypatch.context() as mp:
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
                    metric=("cde_loss", "crps", "nll"),
                    through_encoders=True,
                    y_grid=grid,
                )
        np.testing.assert_allclose(
            chunked.values, unchunked.values, rtol=1e-4, atol=1e-5
        )
        assert np.isfinite(chunked.values).all()

        # Independent oracle: direct first-order autograd.grad of metric 0,
        # query 0 times (context - origin), without the chunked JVP path.
        path = _paths.build(
            model,
            interp._table(x_q, True, None),
            interp._table(x_ctx, True, None),
            y_ctx,
            label="method='gradient'",
            items=True,
        )
        origins = interp._origins(path.leaves, None, context=True)
        with torch.enable_grad():
            ctx_tensors = [
                _paths.tensor(leaf.context).requires_grad_()
                for leaf in path.leaves
            ]
            with torch.no_grad():
                q_table = path.table(
                    [_paths.tensor(leaf.queries[:1]) for leaf in path.leaves]
                )
            density = path.density(q_table, path.table(ctx_tensors))
            val = interp._distribution_metrics(
                density, y_q[:1], grid, interp._check_metric("cde_loss")
            )[0][0]
            grads = torch.autograd.grad(val, ctx_tensors, allow_unused=True)
            direct = np.zeros(n_ctx)
            for leaf, origin, grad in zip(
                path.leaves, origins, grads, strict=True
            ):
                if grad is None:
                    continue
                offset = torch.from_numpy(
                    np.nan_to_num(leaf.context - origin)
                ).to(grad.dtype)
                direct += (
                    (grad.detach() * offset)
                    .reshape(n_ctx, -1)
                    .sum(dim=1)
                    .cpu()
                    .numpy()
                )
        np.testing.assert_allclose(
            chunked.values[0, 0], direct, rtol=1e-4, atol=1e-5
        )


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
    # Keep Conv2d (DINOv2 patch embedding) in true float32 on CUDA so the FD
    # oracle is not corrupted by 10-bit cuDNN TF32 rounding (~1e-6 mean noise).
    if torch.backends.cudnn.is_available():
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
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
                        stretch="context",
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
    # by 2h (2e-3 at h=1e-3) adds ~3.0e-5 noise per ULP; measured diff with
    # stretch="context" and 5x target scale is 1.0e-6 (0.34%) on CPU.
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
