# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""TabPOINT's network, run on the ensemble members that lazy plans.

TabPOINT predicts with weights: for each query, the network gives every
context row a weight, and the prediction is the weighted mean of the targets
of the context. Several members (upstream calls them views) read the same
table, each after a transform and random sign flips of its own. The same
weights, applied to the classes of the context rows, give class
probabilities, and :meth:`Engine.quantiles` turns them into a distribution
as upstream's ``predict_quantiles`` does.

That distribution starts from the context's targets, weighted as the query
weights them. :meth:`Engine.calibrate` predicts every context row from the
other four fifths of the context, and picks one of upstream's ten rules for
turning weights into quantiles, and a factor on their spread about the
median, by the lowest CRPS of those predictions.

Upstream's estimators keep the options of a prediction in the globals of
their modules, so this module calls the functions under them, from the commit
that :data:`lazy.models._tabpoint_source.SOURCE` pins. Five things differ
from the estimators:

* The members, their transforms and the seed come from lazy's own plan.
* The numbers are standardized once, in float64, where upstream also
  standardizes them in a first step and rounds them to float32.
* Every read of a table takes all of its rows and columns. Upstream reads a
  table of more than 4,000,000 cells in subsets.
* The network works through a table in pieces from 250,000 cells on, and
  upstream from 3,000,000, which takes several times the memory.
* A numeric column of zeros and ones is a number like any other. Upstream
  reads any other value of a query there as missing.

Typical usage example:

  engine = Engine(folder, "cuda", mixed_precision=True, depth=48)
  calibration = engine.calibrate(context)
  quantiles = engine.quantiles(context, calibration, X_query)
"""

from __future__ import annotations

from collections.abc import Iterator
import dataclasses
import functools
import pathlib
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import special
from scipy import stats

from lazy import _typing
from lazy.models import _ecoc
from lazy.models import _locks
from lazy.models import _tabpoint_source

__all__ = ["Calibration", "Context", "Engine"]

_TRIM = 0.2
"""The share of the members' means dropped at each end of a point estimate."""

_COUNTED_CATEGORIES = 50
"""A column of more categories than this gains a column of their counts."""

_CLASS_CAPACITY = 10
"""The classes of one task; more run as error-correcting output codes."""

_LEAST_PROBABILITY = 1e-12
"""The least probability of a class, before the members' logarithms are
averaged."""

_READOUT_ROWS = 1000
"""The most query rows whose weights are computed together."""

_PIECE_CELLS = 250_000
"""The most cells of a table that a block of the network computes together. A
cell takes about 22 kB of memory while it is computed and 2.6 kB otherwise.
"""

_WEIGHTS_AT_ONCE = 2**26
"""The most weights, over the members, turned into quantiles together."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class Context:
    """The context of one group of members, and how they read it.

    Attributes:
        X: The features, shape (n_rows, n_columns), ``NaN`` where missing.
            A categorical column holds the codes 0, 1, ... of its categories.
        y: The standardized targets, or the codes 0, 1, ... of the classes,
            shape (n_rows,).
        n_classes: How many classes ``y`` holds, or None in a regression.
        categorical: Which columns are categorical, shape (n_columns,).
        views: Each member's index in the ensemble. Member 0 reads the table
            without random draws, and an odd member minus the target.
        transforms: Each member's transform of the columns, by upstream's
            name: ``"identity"``, ``"power"``, ``"robust"`` or ``"rank"``.
        outlier_threshold: Where the soft clip after the transform starts,
            in standard deviations, or None for no clip.
        class_shuffle: Whether each member but member 0 numbers the classes
            in an order of its own.
        seed: The seed of the members' draws.
    """

    X: _typing.FloatArray
    y: _typing.FloatArray | _typing.IntArray
    n_classes: int | None
    categorical: npt.NDArray[np.bool_]
    views: tuple[int, ...]
    transforms: tuple[str, ...]
    outlier_threshold: float | None
    class_shuffle: bool
    seed: int

    @functools.cached_property
    def counted(self) -> frozenset[int]:
        """The categorical columns that gain a column of category counts."""
        return frozenset(
            int(column)
            for column in np.flatnonzero(self.categorical)
            if _n_categories(self.X[:, column]) > _COUNTED_CATEGORIES
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class Calibration:
    """How the weights of a context turn into quantiles.

    Attributes:
        residuals: Each context target minus its prediction from the other
            four fifths of the context, shape (n_rows,).
        shape: Upstream's name of the rule that was picked, such as
            ``"atoms"``, the weighted targets themselves.
        scale: The factor on the quantiles' distance to their median.
    """

    residuals: _typing.FloatArray
    shape: str
    scale: float


class Engine:
    """The network on one device.

    Every fit of the checkpoint shares it, and it keeps nothing of a fit.
    """

    def __init__(
        self,
        folder: pathlib.Path,
        device: str,
        *,
        mixed_precision: bool,
        depth: int,
    ) -> None:
        """Reads the weights and puts them on the device.

        Args:
            folder: The folder of ``config.json`` and ``model.safetensors``.
            device: Where to run, such as ``"cuda"`` or ``"cpu"``.
            mixed_precision: Whether to run the network in bfloat16, as
                upstream does on a GPU, rather than in float32.
            depth: How many blocks the network applies; it applies its own
                blocks again until it has reached that many.
        """
        import torch  # noqa: PLC0415 - torch comes with the extra.

        self._device = torch.device(device)
        self._mixed_precision = mixed_precision
        loading = _tabpoint_source.SOURCE.load().loading
        self._network, _ = loading.load_model(folder, device=self._device)
        self._network.eval_depth = depth
        block = type(self._network.blocks[0])
        block.LEAN_CELLS = block.PIECE_CELLS = _PIECE_CELLS

    def calibrate(self, context: Context) -> Calibration:
        """Picks how the weights turn into quantiles, on the context alone.

        It reads the context five times, each time without one fifth of its
        rows, and holds the weights of every pair of rows and member in host
        memory, four bytes each.

        Args:
            context: The context of a regression.

        Returns:
            The pick with the lowest CRPS on the rows left out. A context of
            fewer than ten rows keeps the weighted targets as they are.
        """
        distribution = _tabpoint_source.SOURCE.load().distribution
        n_rows = len(context.y)
        residuals = np.zeros(n_rows)
        if n_rows < 2 * distribution.FOLDS:
            return Calibration(residuals=residuals, shape="atoms", scale=1.0)
        draws = np.random.default_rng(_seeds(context, 43))
        fold = draws.permutation(n_rows) % distribution.FOLDS
        reads = []
        for k in range(distribution.FOLDS):
            rest = fold != k
            part = dataclasses.replace(
                context, X=context.X[rest], y=context.y[rest]
            )
            weights = self._weights(part, context.X[~rest])
            means = weights @ part.y.astype(np.float32)
            residuals[~rest] = context.y[~rest] - stats.trim_mean(
                means, _TRIM, axis=0
            )
            reads.append((rest, weights))
        # The CRPS of each rule, at each factor on its spread.
        levels = self._tensor(distribution.LEVELS)
        scales = self._tensor(np.reshape(distribution.SCALES, (-1, 1, 1)))
        totals: dict[str, Any] = {}
        for rest, weights in reads:
            targets = context.y[~rest]
            for rows, by_rule in self._quantiles_by_rule(
                weights, context.y[rest], residuals[rest]
            ):
                y = self._tensor(targets[rows])
                for rule, quantiles in by_rule.items():
                    scores = distribution._crps(  # noqa: SLF001 - pinned.
                        distribution._scaled(  # noqa: SLF001 - pinned.
                            quantiles, scales
                        ),
                        y,
                        levels,
                    )
                    totals[rule] = totals.get(rule, 0.0) + np.asarray(
                        scores.sum(1).cpu()
                    )
        unscaled = distribution.SCALES.index(1.0)
        shape = min(totals, key=lambda rule: totals[rule][unscaled])
        return Calibration(
            residuals=residuals,
            shape=shape,
            scale=distribution.SCALES[int(totals[shape].argmin())],
        )

    def quantiles(
        self,
        context: Context,
        calibration: Calibration,
        X: _typing.FloatArray,
    ) -> _typing.FloatArray:
        """Predicts the quantiles of each query.

        The weights of every query, context row and member are in host
        memory together, four bytes each.

        Args:
            context: The context of a regression.
            calibration: What :meth:`calibrate` returned for it.
            X: The queries, shape (n_queries, n_columns), encoded as the
                context is.

        Returns:
            The quantiles at the levels 0.001 to 0.999, in units of the
            standardized target, shape (n_queries, 999).
        """
        distribution = _tabpoint_source.SOURCE.load().distribution
        return np.concatenate(
            [
                distribution._scaled(  # noqa: SLF001 - pinned.
                    by_rule[calibration.shape], calibration.scale
                ).cpu()
                for _, by_rule in self._quantiles_by_rule(
                    self._weights(context, X), context.y, calibration.residuals
                )
            ]
        )

    def log_probabilities(
        self, context: Context, X: _typing.FloatArray
    ) -> _typing.FloatArray:
        """Predicts the classes of each query.

        Args:
            context: The context of a classification.
            X: The queries, shape (n_queries, n_columns), encoded as the
                context is.

        Returns:
            The mean over the members of the logarithm of each class's
            probability, shape (n_queries, n_classes), not normalized.
        """
        assert context.n_classes is not None
        n_classes = context.n_classes
        codebook = None
        if n_classes > _CLASS_CAPACITY:
            protocol = _tabpoint_source.SOURCE.load().protocol
            codebook = protocol.ecoc_codebook(
                n_classes, _CLASS_CAPACITY, seed=_seeds(context, 43)
            )
        total = np.zeros((len(X), n_classes))
        for member, view in enumerate(context.views):
            order = np.arange(n_classes)
            if view and context.class_shuffle:
                order = _view_draws(context, 47, view).permutation(n_classes)
            labels = order[context.y]
            if codebook is None:
                logs = self._class_logs(context, member, labels, n_classes, X)
            else:
                scores = _ecoc.decode(
                    codebook,
                    _CLASS_CAPACITY,
                    [
                        self._class_logs(
                            context,
                            member,
                            _ecoc.encode(codebook, labels, task),
                            _CLASS_CAPACITY,
                            X,
                        )
                        for task in range(len(codebook))
                    ],
                )
                logs = _normalized_logs(special.softmax(scores, axis=1))
            total += logs[:, order]
        return total / len(context.views)

    def _class_logs(
        self,
        context: Context,
        member: int,
        labels: _typing.IntArray,
        n_classes: int,
        X: _typing.FloatArray,
    ) -> _typing.FloatArray:
        """One member's logarithm of the probability of each label.

        Args:
            context: The context.
            member: The member's position in ``context.views``.
            labels: The context rows' labels as the member reads them,
                shape (n_rows,).
            n_classes: How many labels there can be.
            X: The queries, shape (n_queries, n_columns).

        Returns:
            The logarithms, shape (n_queries, n_classes).
        """
        one_hot = self._tensor(np.eye(n_classes)[labels]).float()
        out = np.zeros((len(X), n_classes))
        self._read(context, member, labels, X, out, onto=one_hot)
        return _normalized_logs(out)

    def _weights(
        self, context: Context, X: _typing.FloatArray
    ) -> npt.NDArray[np.float32]:
        """Every member's weights of the context rows, for some queries.

        Args:
            context: The context of a regression.
            X: The queries, shape (n_queries, n_columns).

        Returns:
            The weights, which add up to 1 over the context rows, shape
            (n_members, n_queries, n_rows).
        """
        weights = np.zeros(
            (len(context.views), len(X), len(context.y)), np.float32
        )
        for member, view in enumerate(context.views):
            targets = -context.y if view % 2 else context.y
            self._read(context, member, targets, X, weights[member])
        return weights

    def _quantiles_by_rule(
        self,
        weights: npt.NDArray[np.float32],
        y: _typing.FloatArray | _typing.IntArray,
        residuals: _typing.FloatArray,
    ) -> Iterator[tuple[slice, dict[str, Any]]]:
        """The quantiles by each of upstream's rules, a block at a time.

        Args:
            weights: What :meth:`_weights` returned.
            y: The context's targets, shape (n_rows,).
            residuals: Their :attr:`Calibration.residuals`, shape (n_rows,).

        Yields:
            Some of the queries, and by the name of each rule, their
            quantiles, a tensor of shape (n_block, n_levels).
        """
        distribution = _tabpoint_source.SOURCE.load().distribution
        n_members, n_queries, n_rows = weights.shape
        step = max(1, _WEIGHTS_AT_ONCE // (n_members * n_rows))
        levels = self._tensor(distribution.LEVELS)
        y, residuals = self._tensor(y), self._tensor(residuals)
        for start in range(0, n_queries, step):
            rows = slice(start, start + step)
            block = self._tensor(weights[:, rows])
            block /= block.sum(-1, keepdim=True)
            yield (
                rows,
                distribution._candidates(  # noqa: SLF001 - pinned.
                    list(block), y, residuals, levels
                ),
            )

    def _read(
        self,
        context: Context,
        member: int,
        labels: _typing.FloatArray | _typing.IntArray,
        X: _typing.FloatArray,
        out: npt.NDArray[Any],
        onto: Any = None,
    ) -> None:
        """Runs one member of the ensemble over some queries.

        Args:
            context: The context.
            member: The member's position in ``context.views``.
            labels: What the member reads as the target of each context row,
                shape (n_rows,): numbers, or the labels of classes.
            X: The queries, shape (n_queries, n_columns).
            out: Filled with the weights, shape (n_queries, n_rows), or with
                their product with ``onto``.
            onto: A float32 tensor of ``n_rows`` rows, or None.
        """
        import torch  # noqa: PLC0415 - torch comes with the extra.

        n_rows = len(labels)
        table = _columns(context, X, context.views[member])
        n_columns = table.shape[1]
        types = torch.zeros(1, n_columns + 1, dtype=torch.bool)
        types[0, np.flatnonzero(context.categorical)] = True

        def take(attention: Any, start: int, stop: int) -> None:
            """Keeps the weights of some queries, in float32."""
            with torch.autocast(self._device.type, enabled=False):
                weights = attention[0, -1, :, :n_rows].float()
                weights /= weights.sum(-1, keepdim=True).clamp_min(1e-30)
                if onto is not None:
                    weights = weights @ onto
            out[start:stop] = weights.cpu()

        with (
            _locks.network_lock(self),
            torch.no_grad(),
            torch.autocast(
                self._device.type,
                dtype=torch.bfloat16,
                enabled=self._mixed_precision,
            ),
        ):
            values, as_is = self._values(context, member, table, labels)
            _tabpoint_source.SOURCE.load().context.first_evaluation(
                self._network,
                values[None, :n_rows],
                as_is,
                values[None, n_rows:],
                readout=slice(n_columns, n_columns + 1),
                types=types.to(self._device),
                stream=(_READOUT_ROWS, take),
            )

    def _values(
        self,
        context: Context,
        member: int,
        table: _typing.FloatArray,
        labels: _typing.FloatArray | _typing.IntArray,
    ) -> tuple[Any, Any]:
        """What the network reads: the features and the target of each row.

        Everything is fitted on the context rows.

        Args:
            context: The context.
            member: The member's position in ``context.views``.
            table: The columns of the context rows and then of the queries,
                shape (n_rows + n_queries, n_columns).
            labels: The target of each context row, shape (n_rows,).

        Returns:
            A float32 tensor of shape (n_rows + n_queries, n_columns + 1),
            the target last, ``NaN`` for the queries, and which columns hold
            the labels of classes, a tensor of shape (1, n_columns + 1).
        """
        import torch  # noqa: PLC0415 - torch comes with the extra.

        tabpoint = _tabpoint_source.SOURCE.load()
        n_rows, n_columns = len(labels), table.shape[1]
        target = np.full(len(table), np.nan)
        target[:n_rows] = labels
        raw = self._tensor(np.column_stack([table, target]))[None]
        in_context = torch.arange(len(table), device=self._device) < n_rows
        # The labels of classes stay as they are.
        as_is = torch.zeros(1, n_columns + 1, dtype=torch.bool)
        as_is[0, -1] = context.n_classes is not None
        as_is = as_is.to(self._device)
        scaled = tabpoint.inputs.standardize_context(
            raw,
            as_is,
            torch.zeros_like(raw, dtype=torch.bool),
            in_context[None],
        )[0]
        x = _transformed(context.transforms[member], scaled[:, :-1], n_rows)
        if context.outlier_threshold is not None:
            fit = torch.isfinite(x) & in_context[:, None]
            x = tabpoint.inputs.clip_sigma(
                x[None], fit[None], context.outlier_threshold
            )[0]
        view = context.views[member]
        if view:
            draws = _view_draws(context, 43, view)
            signs = np.asarray(draws.choice([-1.0, 1.0], n_columns))
            # The counts of categories and the categories have no sign.
            n_plain = context.X.shape[1]
            signs[n_plain:] = 1.0
            signs[:n_plain][context.categorical] = 1.0
            x = x * self._tensor(signs)
        return torch.cat([x, scaled[:, -1:]], dim=1).float(), as_is

    def _tensor(self, values: npt.NDArray[Any]) -> Any:
        """The values as a float64 tensor, converted on the device."""
        import torch  # noqa: PLC0415 - torch comes with the extra.

        return torch.as_tensor(values, device=self._device).to(torch.float64)


def _seeds(context: Context, *base: int) -> list[int]:
    """The seeds of one of upstream's draws, for the context's seed.

    Args:
        context: The context, whose seed counts as upstream's
            ``random_state``.
        *base: The seeds that upstream uses with a ``random_state`` of 0.

    Returns:
        The seeds, as ``numpy.random.default_rng`` takes them.
    """
    return [*base, 1_000_003, context.seed] if context.seed else [*base]


def _view_draws(
    context: Context, kind: int, view: int, *more: int
) -> np.random.Generator:
    """The generator of one of the draws of a member.

    Args:
        context: The context.
        kind: Upstream's number of the draw: 43 for the signs, 47 for the
            order of the classes and 53 for the codes of a column.
        view: The member's index in the ensemble.
        *more: What else upstream seeds the draw with.

    Returns:
        The generator, which also depends on the size of the table.
    """
    n_rows, n_columns = context.X.shape
    n_columns += len(context.counted)
    seeds = _seeds(context, kind, n_rows, n_columns, view, *more)
    return np.random.default_rng(seeds)


def _n_categories(codes: _typing.FloatArray) -> int:
    """How many categories a column of the context holds."""
    return len(np.unique(codes[np.isfinite(codes)]))


def _columns(
    context: Context, X: _typing.FloatArray, view: int
) -> _typing.FloatArray:
    """The columns that a member reads, before they are standardized.

    A category becomes its rank among the categories of the context, or a
    place in a random order of them for every member but member 0, and a
    category that the context lacks becomes missing. A column of more than 50
    categories also gains one, at the end of the table, with the logarithm
    of one plus the count of each row's category in the context.

    Args:
        context: The context.
        X: The queries, shape (n_queries, n_columns).
        view: The member's index in the ensemble.

    Returns:
        The columns of the context rows and then of the queries, shape
        (n_rows + n_queries, n_columns + n_counted).
    """
    table = np.concatenate([context.X, X])
    n_rows = len(context.X)
    counts = []
    for column in np.flatnonzero(context.categorical):
        codes = table[:, column]
        seen = codes[:n_rows][np.isfinite(codes[:n_rows])]
        categories, sizes = np.unique(seen, return_counts=True)
        ranks = pd.Index(categories).get_indexer(pd.Index(codes))
        known = ranks >= 0
        places = np.arange(len(categories))
        if view:
            places = _view_draws(context, 53, view, int(column)).permutation(
                len(categories)
            )
        table[:, column] = np.nan
        table[known, column] = places[ranks[known]]
        if column in context.counted:
            n_missing = n_rows - len(seen)
            counts.append(np.log1p(np.where(known, sizes[ranks], n_missing)))
    return np.column_stack([table, *counts])


def _transformed(name: str, x: Any, n_rows: int) -> Any:
    """Applies one of upstream's transforms, fitted on the context rows.

    Args:
        name: ``"identity"``, ``"power"`` (Yeo-Johnson), ``"robust"`` (the
            median and the interquartile range, then a smooth squash to
            within 3) or ``"rank"`` (to a normal distribution).
        x: The standardized columns, a float64 tensor of shape
            (n_rows + n_queries, n_columns).
        n_rows: How many of the rows are the context's.

    Returns:
        The transformed columns, a float64 tensor of the same shape.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    if name == "identity":
        return x
    tabpoint = _tabpoint_source.SOURCE.load()
    context = x[:n_rows]
    if name == "power":
        return tabpoint.power.yeo_johnson(context, x)
    if name == "rank":
        # torch.searchsorted warns about tensors that are not contiguous.
        ranks = tabpoint.quantile.ColumnQuantiles(context.T.contiguous())
        return ranks.transform(x.T.contiguous()).T.to(x.dtype)
    levels = torch.tensor([0.25, 0.5, 0.75], dtype=x.dtype, device=x.device)
    # As many columns at a time as nanquantile takes.
    step = max(1, 8_000_000 // n_rows)
    low, median, high = torch.cat(
        [
            torch.nanquantile(columns, levels, dim=0)
            for columns in context.split(step, dim=1)
        ],
        dim=1,
    )
    spread = torch.where(low == high, torch.ones_like(high), high - low)
    x = (x - median) / spread
    return x / (1 + (x / 3.0).square()).sqrt()


def _normalized_logs(probabilities: _typing.FloatArray) -> _typing.FloatArray:
    """The logarithms of probabilities, clipped as upstream clips them.

    Args:
        probabilities: One row per query, shape (n_queries, n_classes).

    Returns:
        The logarithms after a clip at 1e-12 and a normalization of each
        row, shape (n_queries, n_classes).
    """
    clipped = np.clip(probabilities, _LEAST_PROBABILITY, None)
    return np.log(clipped / clipped.sum(axis=1, keepdims=True))
