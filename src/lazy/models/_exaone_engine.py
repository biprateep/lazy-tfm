# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""EXAONE Tabular's network, run on the ensemble members that lazy plans.

Upstream's predictor (``exaonetabular._inference.predictor``) draws its own
ensemble, runs it on a CUDA GPU and returns one number per row, the mean of
its quantiles. lazy needs the quantiles, for the members and the seed of its
own plan, and on a CPU too. So :meth:`Engine.fit` hands lazy's members to
upstream's preprocessing, and :meth:`Engine.predict` runs upstream's loop
over the queries, which splits the queries and the members to fit the GPU's
memory, up to the point where it would reduce the quantiles to their mean.

Six things differ from upstream:

* A fit draws its shuffles and sign flips on a CPU generator, so they are the
  same on every device. The draws come in upstream's order.
* The numbers reach upstream's preprocessing, which computes in float64, as
  they are; upstream rounds them to float32 first.
* The quantiles of a member are sorted, since the network can return them
  slightly out of order. Sorting keeps their mean, upstream's prediction.
* On a CPU, which upstream does not support, the queries run in one piece and
  the members one at a time, in float32.
* On a GPU that shares the system's memory, a pass may also take the memory
  that holds copies of files, which the system gives up. Upstream refuses a
  pass that does not fit beside them.
* lazy reads the checkpoint file and hands its bytes to upstream's parser.
  Upstream's reader makes system calls that Windows lacks, and hashes the
  file, which the pinned revision makes needless.

This runs upstream's private code, from the commit that
:data:`lazy.models._exaone_source.SOURCE` pins.

Typical usage example:

  engine = Engine(checkpoint, "cuda", classifies=False, mixed_precision=True)
  fitted = engine.fit(context)
  engine.record(fitted)
  quantiles = engine.predict(fitted, X_query)
"""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
import dataclasses
import functools
import math
import pathlib
import sys
import threading
from typing import Any

import numpy as np
import numpy.typing as npt

from lazy import _typing
from lazy.models import _device
from lazy.models import _exaone_source
from lazy.models import _locks

__all__ = ["Context", "Engine"]

_HOST_TILE_ROWS = 4096
"""The query rows that attend to the context together on a CPU."""

_HOST_TILE_BYTES = 2**30
"""The workspace of the network's cell and column stages on a CPU."""

# Held while _clipping sets a constant of upstream's module.
_CLIP_LOCK = threading.Lock()


@dataclasses.dataclass(frozen=True, kw_only=True)
class Context:
    """The context of one group of members, and how they read it.

    Attributes:
        X: The features, shape (n_rows, n_columns), ``NaN`` where missing.
            A categorical column holds the codes 0, 1, ... of its categories.
        y: The standardized targets, or the codes 0, 1, ... of the classes,
            shape (n_rows,).
        classifies: Whether ``y`` holds classes.
        categorical: Which columns are categorical, shape (n_columns,).
        transforms: Each member's transform of the columns, by the name of
            upstream's option: ``"identity"``, ``"power"`` or ``"robust"``.
        outlier_threshold: Where the soft clip after the transform starts,
            in standard deviations, or None for no clip.
        max_columns: The most columns a member reads; each member draws its
            own from a wider table.
        feature_shuffle: Whether each member reads the columns in an order
            of its own.
        class_shuffle: Whether each member numbers the classes in an order
            of its own.
        seed: The seed of the members' draws.
    """

    X: _typing.FloatArray
    y: _typing.FloatArray | _typing.IntArray
    classifies: bool
    categorical: npt.NDArray[np.bool_]
    transforms: tuple[str, ...]
    outlier_threshold: float | None
    max_columns: int
    feature_shuffle: bool
    class_shuffle: bool
    seed: int


class Engine:
    """The network of one checkpoint on one device.

    Every fit of the checkpoint shares it, and what a fit learns stays in
    the state that :meth:`fit` returns. Calls from several threads take
    turns, since upstream plans each for the memory it finds free.
    """

    def __init__(
        self,
        checkpoint: pathlib.Path,
        device: str,
        *,
        classifies: bool,
        mixed_precision: bool,
    ) -> None:
        """Reads the weights and puts them on the device.

        Args:
            checkpoint: The checkpoint file, of the regressor or of the
                classifier.
            device: Where to run, such as ``"cuda"`` or ``"cpu"``.
            classifies: Whether the checkpoint is the classifier's.
            mixed_precision: Whether to run the network in float16 where
                upstream does, rather than in float32.
        """
        exaone = _exaone_source.SOURCE.load()
        config = exaone.predictor.PredictorConfig(
            high_precision=not mixed_precision
        )
        bundle = exaone.checkpoint.build_bundle(
            _read_weights(checkpoint, classifies), device, config.precision
        )
        # Never fitted: it holds the network for upstream's loop.
        self._owner = exaone.predictor.Predictor(bundle, device, config)
        if bundle.device.type == "cpu":
            _plan_for_a_cpu(self._owner, bundle)
        elif not _device.has_dedicated_memory(bundle.device):
            _plan_for_shared_memory(self._owner, bundle.device)

    def fit(self, context: Context) -> Any:
        """Fits upstream's preprocessing of every member on a context.

        Args:
            context: The context of the group.

        Returns:
            Upstream's fitted state: the members' views of the context and
            the preprocessing of the queries, with no key/value cache.

        Raises:
            ValueError: If every column is constant over the context.
        """
        import torch  # noqa: PLC0415 - torch comes with the extra.

        with _locks.network_lock(self), torch.no_grad():
            return _fit(self._owner, context)

    def record(self, fitted: Any) -> None:
        """Records the key/value caches of the members' contexts.

        They stay in host memory, and :meth:`predict` then runs the queries
        alone.

        Args:
            fitted: What :meth:`fit` returned.
        """
        import torch  # noqa: PLC0415 - torch comes with the extra.

        with _locks.network_lock(self), torch.no_grad():
            _run(self._owner, fitted, None)
            fitted.validate_records()
            _describe(self._owner, fitted)

    def cache_bytes(self, fitted: Any) -> int:
        """The host memory that :meth:`record` takes for a fitted state."""
        _, needed = fitted.providers.host_cache(
            fitted.context_size,
            len(fitted.members),
            fitted.width,
            fitted.code_words,
        )
        return int(needed)

    def free_bytes(self) -> int:
        """The host memory that this process may still take.

        Upstream's reading, which minds the limits that a control group or
        a batch scheduler sets.
        """
        return int(_exaone_source.SOURCE.load().budget.host_free_bytes())

    def predict(self, fitted: Any, X: _typing.FloatArray) -> _typing.FloatArray:
        """Runs the queries through every member.

        Args:
            fitted: What :meth:`fit` returned, with or without the caches
                of :meth:`record`.
            X: The queries, shape (n_queries, n_columns), encoded as the
                context is.

        Returns:
            The mean over the members, in float64: of their sorted
            quantiles, in units of the standardized target, shape
            (n_queries, 999); or of their logits of each class, shape
            (n_queries, n_classes).
        """
        import torch  # noqa: PLC0415 - torch comes with the extra.

        with _locks.network_lock(self), torch.no_grad():
            return np.concatenate(_run(self._owner, fitted, X))


def _read_weights(checkpoint: pathlib.Path, classifies: bool) -> Any:
    """Reads a checkpoint file into host memory.

    Args:
        checkpoint: The checkpoint file.
        classifies: Whether it is the classifier's.

    Returns:
        Upstream's ``HostWeights``.

    Raises:
        RuntimeError: If the file does not hold the network's tensors.
    """
    reader = _exaone_source.SOURCE.load().checkpoint
    content = np.fromfile(checkpoint, np.uint8)
    parsed = reader._deserialise(  # noqa: SLF001 - pinned.
        content, content.size
    )
    if classifies:
        classes, roles = 10, reader._ROLES  # noqa: SLF001 - pinned.
    else:
        classes, roles = 0, reader._REGRESSION_ROLES  # noqa: SLF001 - pinned.
    # What upstream takes for a file without settings, as the released ones.
    settings = reader.validate_settings(
        {"generation": "v2", "size": "large", "class_capacity": classes}
    )
    return reader.HostWeights(
        reader._host_base(parsed),  # noqa: SLF001 - pinned.
        reader._match_roles(  # noqa: SLF001 - pinned.
            parsed.entries, parsed.data_length, roles
        ),
        reader._describe(settings),  # noqa: SLF001 - pinned.
    )


def _plan_for_a_cpu(owner: Any, bundle: Any) -> None:
    """Readies upstream's predictor for a CPU.

    Upstream plans a pass for the memory and the multiprocessors of a CUDA
    device, and refuses any other device.

    Args:
        owner: Upstream's predictor.
        bundle: Its weights.
    """
    exaone = _exaone_source.SOURCE.load()
    budget = exaone.budget
    owner._budget_object = budget.MemoryBudget(  # noqa: SLF001 - pinned.
        sys.maxsize, lambda: budget.Reading(budget.host_free_bytes(), 0, 0)
    )
    owner._runner = exaone.runner.PassRunner(  # noqa: SLF001 - pinned.
        bundle,
        hardware=exaone.common.HardwareFacts(1, 0),
        work_tile_bytes=_HOST_TILE_BYTES,
    )


def _plan_for_shared_memory(owner: Any, device: Any) -> None:
    """Has upstream plan for all the memory that an integrated GPU can take.

    Upstream reads CUDA's figure, which leaves out the memory that the system
    would give up, and refuses a pass that does not fit in it.

    Args:
        owner: Upstream's predictor.
        device: Its device, a ``torch.device``.
    """
    budget = owner._live_budget()  # noqa: SLF001 - pinned.
    read = budget._source  # noqa: SLF001 - pinned.

    def read_shared() -> Any:
        """Upstream's reading, with lazy's figure of the free memory."""
        seen = read()
        # lazy counts what PyTorch holds unused; upstream adds it itself.
        unused = seen.reserved - seen.used
        free = max(seen.free, (_device.free_memory(device) or 0) - unused)
        return type(seen)(free, seen.reserved, seen.used, seen.limit)

    budget._source = read_shared  # noqa: SLF001 - pinned.


def _describe(owner: Any, fitted: Any) -> None:
    """Sets the sizes of a fitted state from which upstream plans a pass."""
    fitted.providers = owner._providers(  # noqa: SLF001 - pinned.
        fitted.columns, len(fitted.classes), fitted
    )


def _fit(owner: Any, context: Context) -> Any:
    """Fits every member on a context; :meth:`Engine.fit` describes it."""
    import torch  # noqa: PLC0415 - torch comes with the extra.

    exaone = _exaone_source.SOURCE.load()
    device = owner._device  # noqa: SLF001 - pinned.
    n_rows, n_columns = context.X.shape
    n_members = len(context.transforms)
    if context.classifies:
        classes = np.arange(int(context.y.max()) + 1)
        labels = torch.from_numpy(context.y.astype(np.int32))
        target = exaone.table.EncodedLabels(classes, labels.to(device))
    else:
        classes = np.arange(0)
        target = torch.from_numpy(context.y.astype(np.float32)).to(device)
    encoded = _encode(context.X, context.categorical, device)
    prepared = exaone.pipeline.prepare_pool(
        encoded, target, cap=context.max_columns
    )
    if not prepared.member_width:
        raise ValueError(
            "every column is constant over a member's context rows, and "
            "EXAONE Tabular drops such columns, so the member has none left"
        )
    generator = torch.Generator().manual_seed(context.seed)
    signs = (
        []
        if context.classifies
        else exaone.regression.draw_signs(
            n_members, generator.device, generator
        )
    )
    batches = exaone.preprocessing.plan_preprocessing(
        owner._live_budget(),  # noqa: SLF001 - pinned.
        n_rows,
        n_columns,
        int(context.categorical.sum()),
        n_members,
    )
    steps = exaone.pipeline.PreprocessingPipeline()
    with _clipping(context.outlier_threshold):
        views = steps.fit(
            encoded,
            target,
            members=n_members,
            generator=generator,
            cap=context.max_columns,
            options=[
                getattr(exaone.pipeline, t.upper()) for t in context.transforms
            ],
            prepared=prepared,
            columns_per_batch=batches.columns_per_batch,
            members_per_batch=batches.members_per_batch,
        )
    if not context.feature_shuffle:
        views = _in_table_order(steps, views)
    if not context.classifies:
        views = [
            view._replace(labels=view.labels * sign)
            for view, sign in zip(views, signs, strict=True)
        ]
    elif not context.class_shuffle:
        views = [
            view._replace(labels=labels, classes=classes) for view in views
        ]
    fitted = exaone.predictor._Fitted(  # noqa: SLF001 - pinned.
        cap=context.max_columns,
        context_size=n_rows,
        classes=classes,
        flags=context.categorical,
        category_state=encoded.categories,
        pipeline=steps,
        views=views,
        digests=(),
        # Each member's error-correcting code, for more than 10 classes.
        tables=[
            exaone.codes.draw_table(len(classes), generator.device, generator)
            if context.classifies
            else None
            for _ in range(n_members)
        ],
        target_transforms=[
            exaone.regression.TargetTransform(0.0, 1.0, sign) for sign in signs
        ],
    )
    _describe(owner, fitted)
    return fitted


def _encode(
    X: _typing.FloatArray,
    categorical: npt.NDArray[np.bool_],
    device: Any,
    categories: Any = None,
) -> Any:
    """Upstream's encoded table, from columns whose categories are codes.

    Args:
        X: The features, shape (n_rows, n_columns).
        categorical: Which columns are categorical, shape (n_columns,).
        device: The ``torch.device`` that runs upstream's preprocessing.
        categories: For queries, the context's own ``CategoryState``, by
            whose identity upstream finds its lookup tables again. None for
            a context, whose codes make one.

    Returns:
        An ``EncodedTable`` with its numbers in float64, and the code -1 for
        a category that is missing or that the context lacks.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    table = _exaone_source.SOURCE.load().table
    codes = np.nan_to_num(X[:, categorical], nan=-1).astype(np.int32)
    if categories is None:
        sizes = codes.max(axis=0, initial=-1) + 1
        categories = table.CategoryState([np.arange(size) for size in sizes])
    codes[codes >= np.array(categories.sizes)] = -1
    numbers = np.ascontiguousarray(X[:, ~categorical])
    return table.EncodedTable(
        torch.from_numpy(numbers).to(device),
        torch.from_numpy(codes).to(device),
        categorical,
        categories,
    )


@contextlib.contextmanager
def _clipping(threshold: float | None) -> Iterator[None]:
    """Sets where upstream's soft clip starts, a constant of its module.

    Upstream reads it only while it fits the bounds of the clip, so the
    queries of a fitted state are clipped as its context was.

    Args:
        threshold: Standard deviations, or None for no clip.

    Yields:
        Nothing; while it runs, a fit of upstream's preprocessing uses it.
    """
    operations = _exaone_source.SOURCE.load().operations
    with _CLIP_LOCK:
        pinned = operations.SIGMA_THRESHOLD
        operations.SIGMA_THRESHOLD = (
            math.inf if threshold is None else threshold
        )
        try:
            yield
        finally:
            operations.SIGMA_THRESHOLD = pinned


def _in_table_order(steps: Any, views: list[Any]) -> list[Any]:
    """Puts each member's columns back in the order of the table.

    Args:
        steps: Upstream's fitted preprocessing, whose shuffle of the
            queries' columns changes too.
        views: The members' views of the context.

    Returns:
        The views, their columns in the table's order: the numbers, the
        counts of the categories, then the categories.
    """
    state = steps._state  # noqa: SLF001 - pinned.
    ordered = []
    for member, view in enumerate(views):
        order = state.gather_index[member].argsort()
        for draws in (state.gather_index, state.gather_sign):
            draws[member] = draws[member][order]
        order = order.cpu()
        ordered.append(
            view._replace(
                features=view.features[:, order],
                categorical=view.categorical[order],
                origins=tuple(view.origins[i] for i in order.tolist()),
            )
        )
    return ordered


def _run(
    owner: Any, fitted: Any, X: _typing.FloatArray | None
) -> list[_typing.FloatArray]:
    """Runs upstream's loop over some queries, or over the context alone.

    Args:
        owner: Upstream's predictor, which holds the network.
        fitted: The fitted state.
        X: The queries, shape (n_queries, n_columns), or None to record the
            key/value caches in ``fitted``.

    Returns:
        The mean over the members for each chunk of queries that upstream
        planned, as :meth:`Engine.predict` returns it.
    """
    loop = _loop_class()(owner, fitted, X)
    rows, _, _, batches = loop.plan(1 if X is None else len(X), 0)
    loop.run(rows, batches)
    return loop.outputs


@functools.cache
def _loop_class() -> Any:
    """Upstream's loop over the queries, changed where lazy needs it.

    Made on first use, since its base class comes with the pinned source.

    Returns:
        A subclass of ``predictor._Loop``.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    exaone = _exaone_source.SOURCE.load()
    upstream: Any = exaone.predictor._Loop  # noqa: SLF001 - pinned.

    class Loop(upstream):
        """Reads arrays, runs on a CPU too, and keeps the quantiles."""

        def plan(self, rows: int, row_cap: int) -> tuple[int, int, int, Any]:
            """On a CPU, plans one chunk of queries and a member at a time."""
            if self.device.type == "cuda":
                return super().plan(rows, row_cap)
            self.chunks = [(0, rows)]
            self.chunk_sizes = [rows]
            self.outputs: list[Any] = [None]
            batches = exaone.plan.enumerate_unit_batches(
                1, 1, len(self.members), self.fitted.code_words
            )
            return rows, 1, 1, batches

        def tile_source(self, state: Any, *args: Any) -> Any:
            """On a CPU, lets a fixed number of queries attend together."""
            if self.device.type == "cuda":
                return super().tile_source(state, *args)

            def select(projected: Any) -> int:
                """Records the choice, as upstream's own function does."""
                del projected  # Unused: the choice is fixed.
                state.sub_batch = _HOST_TILE_ROWS
                return _HOST_TILE_ROWS

            return select

        def transform(self, chunk: int, start: int, stop: int) -> None:
            """Preprocesses a chunk of queries for every member."""
            fitted = self.fitted
            views = fitted.pipeline.transform(
                _encode(
                    self.frame[start:stop],
                    fitted.flags,
                    self.device,
                    fitted.category_state,
                )
            )
            self.query_rows[chunk] = [view.cpu() for view in views]
            self.pending[chunk] = len(views)

        def stage(
            self,
            chunk: int,
            start: int,
            rows: int,
            units: list[tuple[int, int]],
            scores: Any,
        ) -> None:
            """Adds up the members' quantiles, sorted on the device."""
            if not self.owner.is_regression:
                super().stage(chunk, start, rows, units, scores)
                return
            if chunk not in self.results:
                self.results[chunk] = torch.zeros(
                    (rows, scores.shape[-1]), dtype=torch.float64
                )
            for (member, _), quantiles in zip(units, scores, strict=True):
                # The quantiles of minus the target, which a member with a
                # flipped sign returns, are in order again once sorted.
                sign = self.fitted.target_transforms[member].sign
                ordered = (quantiles * sign).sort(dim=-1).values
                self.results[chunk] += ordered.cpu()
                self.complete_member(chunk, member)
            if self.pending[chunk] == 0:
                self.complete_chunk(chunk, start, rows)

        def complete_chunk(self, chunk: int, start: int, rows: int) -> None:
            """Averages the members' quantiles, or their logits, of a chunk."""
            del start, self.query_rows[chunk]
            total = self.results.pop(chunk)
            if not self.owner.is_regression:
                logits = total
                total = torch.zeros((rows, self.classes), dtype=torch.float64)
                for output, member in zip(logits, self.members, strict=True):
                    total[:, member.order] += output
            self.outputs[chunk] = total.div_(len(self.members)).numpy()

    return Loop
