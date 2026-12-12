# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""A reducer that is trained through the frozen model that follows it.

:class:`AdaptiveReducer` configures the reducer of a
:class:`~lazy.encoders.Tabularizer` that trains weights: a small network
that maps the standardized embeddings and table to the columns the model
reads, by the negative log-likelihood of the frozen model given
the mapped context. Unlike the rest of lazy, it trains weights (the
network's, never the model's), so it is opt-in::

    tab = lazy.Tabularizer({"notes": "text"}, n_columns=8, reducer="mlp")
    model = lazy.make_pipeline(
        tab, lazy.LazyModel("tabpfn", transforms=("none",),
                            outlier_threshold=None)
    )
    model.fit(table, y)
    model[0].history_  # The training and validation NLL at each step.

A scikit-learn step never sees the model after it, so
:meth:`lazy.pipeline.LazyPipeline.fit` trains the reducer, through the
forward of each step between the two (:mod:`lazy._steps`) and the model's
differentiable forward pass. The "Adaptive reducer" page of the
documentation (``docs/guide/adapter.md``) defines the network and the
loss.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
import numbers
from typing import Any

import numpy as np
from sklearn import base as sklearn_base
from sklearn.utils import validation

from lazy import _typing
from lazy.models import _differentiable as differentiable

__all__ = ["AdaptiveReducer"]

LABEL = "an adaptive reducer"
"""What the errors of training call the reducer."""


class AdaptiveReducer(sklearn_base.BaseEstimator):
    """The settings of a reducer that trains through the model.

    ``Tabularizer(reducer="mlp")`` is ``Tabularizer(reducer=
    AdaptiveReducer())``, and a torch module given as ``reducer`` is
    ``AdaptiveReducer(network=module)``.

    The context is split once into support rows, training queries and
    validation queries. Each step of Adam lowers the mean negative
    log-likelihood (NLL) of the training queries under the model given the
    support rows, both mapped by the network. The step with the lowest
    validation NLL is kept, step 0 included.

    The training is episodic, as a network is trained in mini-batches:
    each step draws its own support rows (``support_size``) and training
    queries (``query_size``), apart from each other, from the rows that are
    not validation queries. A step's memory then follows those two sizes,
    whatever the size of the context, and each step sets the network a new
    task. The model is fitted on, and the validation queries read, one
    support of the same size, drawn once. With both sizes ``None``, every
    step reads the one split instead.

    A model that ranks each value among the support rows' values of its
    column, as TabPFN v3.5 does, trains through its exact ranks, whose
    gradient is zero: the network learns through the values alone.

    Attributes:
        network: ``"mlp"``, the principal components kept, of the
            embeddings and the table, plus a residual multilayer
            perceptron (MLP) whose output layer starts at zero, so that
            the untrained network is principal component analysis (PCA);
            or a ``torch.nn.Module``. Either reads the standardized
            embeddings, side by side, then the standardized columns of
            the table, ``NaN`` as 0, then the mask of the items a row has,
            shape (n_rows, n_embedding_columns + n_tabular_columns +
            n_item_columns), and gives every column the model reads, at
            most ``n_columns`` of the Tabularizer.
        hidden: For ``"mlp"``, the units of the one hidden layer, which
            applies ``tanh``.
        n_steps: The steps of Adam; 0 keeps the network as it starts.
        learning_rate: Adam's learning rate.
        validation_fraction: The share of the context's rows held out as
            validation queries, in (0, 1).
        query_fraction: The share of them used as training queries, in
            (0, 1). The two fractions sum to less than 1; the other rows
            are the support rows.
        support_size: The most support rows of a step, a positive integer,
            or ``None`` for every row that the step's queries leave. Like
            a batch size, it sets the memory of a step, which grows with
            the rows of the step, the columns and the model's members.
        query_size: The most training queries of a step, a positive
            integer, or ``None`` for the number that ``query_fraction``
            gives, which also caps it. With both ``None``, every step
            reads the one split.
        block_dropout: The probability that a training step treats an
            item of a row as missing, in [0, 1), so that the network
            learns to map a row that lacks an item; a row that would lose
            every item it has loses none, so a table with one column of
            items drops none. The
            network reads a mask of the items a row has.
        random_state: The seed of the split, of the dropout and of the
            MLP's initial weights, a non-negative integer, or ``None`` for
            fresh entropy.
    """

    def __init__(
        self,
        network: Any = "mlp",
        *,
        hidden: int = 64,
        n_steps: int = 200,
        learning_rate: float = 1e-3,
        validation_fraction: float = 0.2,
        query_fraction: float = 0.2,
        support_size: int | None = 1024,
        query_size: int | None = 256,
        block_dropout: float = 0.1,
        random_state: int | None = 0,
    ) -> None:
        self.network = network
        self.hidden = hidden
        self.n_steps = n_steps
        self.learning_rate = learning_rate
        self.validation_fraction = validation_fraction
        self.query_fraction = query_fraction
        self.support_size = support_size
        self.query_size = query_size
        self.block_dropout = block_dropout
        self.random_state = random_state

    def check(self) -> None:
        """Refuses a setting that is not as the class documents it.

        Raises:
            ValueError: If a setting is out of its range, or ``network`` is
                neither ``"mlp"`` nor a module.
            TypeError: If a count is not an integer or a rate not a number.
        """
        if not (is_module(self.network) or self.network == "mlp"):
            raise ValueError(
                "network must be 'mlp' or a torch.nn.Module:"
                f" network={self.network!r}"
            )
        for name, low in (("hidden", 1), ("n_steps", 0)):
            validation.check_scalar(
                getattr(self, name), name, numbers.Integral, min_val=low
            )
        validation.check_scalar(
            self.learning_rate,
            "learning_rate",
            numbers.Real,
            min_val=0.0,
            include_boundaries="neither",
        )
        for name in ("validation_fraction", "query_fraction"):
            validation.check_scalar(
                getattr(self, name),
                name,
                numbers.Real,
                min_val=0.0,
                max_val=1.0,
                include_boundaries="neither",
            )
        for name in ("support_size", "query_size"):
            if getattr(self, name) is not None:
                validation.check_scalar(
                    getattr(self, name), name, numbers.Integral, min_val=1
                )
        validation.check_scalar(
            self.block_dropout,
            "block_dropout",
            numbers.Real,
            min_val=0.0,
            max_val=1.0,
            include_boundaries="left",
        )
        if self.random_state is not None:
            validation.check_scalar(
                self.random_state, "random_state", numbers.Integral, min_val=0
            )
        if self.validation_fraction + self.query_fraction >= 1:
            raise ValueError(
                "validation_fraction + query_fraction must be below 1, to"
                " leave support rows:"
                f" validation_fraction={self.validation_fraction},"
                f" query_fraction={self.query_fraction}"
            )

    def split(
        self, n_rows: int, rng: np.random.Generator
    ) -> tuple[_typing.IntArray, _typing.IntArray, _typing.IntArray]:
        """The rows of the support, the training and the validation queries.

        Args:
            n_rows: The rows of the context.
            rng: The generator that draws the split.

        Returns:
            A tuple (support, queries, held_out) of sorted row positions,
            which partition ``range(n_rows)``.

        Raises:
            ValueError: If a part would have no row.
        """
        n_held = round(self.validation_fraction * n_rows)
        n_queries = round(self.query_fraction * n_rows)
        n_support = n_rows - n_held - n_queries
        if min(n_held, n_queries, n_support) < 1:
            raise ValueError(
                f"X has {n_rows} rows, which validation_fraction and"
                f" query_fraction split into {n_support} support rows,"
                f" {n_queries} training queries and {n_held} validation"
                " queries; each part needs a row"
            )
        order = rng.permutation(n_rows)
        held_out, queries, support = np.split(
            order, [n_held, n_held + n_queries]
        )
        return np.sort(support), np.sort(queries), np.sort(held_out)

    def episodic(self) -> bool:
        """Whether each step draws its own support rows and queries."""
        return self.support_size is not None or self.query_size is not None

    def episode_sizes(
        self,
        parts: tuple[_typing.IntArray, _typing.IntArray, _typing.IntArray],
    ) -> tuple[int, int]:
        """The support rows and the training queries of each episode.

        Args:
            parts: What :meth:`split` gives.

        Returns:
            A tuple (n_support, n_queries): ``query_size``, at most the
            training queries of the split, and ``support_size``, at most
            the rest of the rows that are not validation queries.
        """
        support, queries, _ = parts
        n_queries = len(queries)
        if self.query_size is not None:
            n_queries = min(n_queries, self.query_size)
        n_support = len(support) + len(queries) - n_queries
        if self.support_size is not None:
            n_support = min(n_support, self.support_size)
        return n_support, n_queries

    def initial(
        self,
        components: _typing.FloatArray,
        n_inputs: int,
        rng: np.random.Generator,
    ) -> dict[str, _typing.FloatArray]:
        """The ``"mlp"`` network at step 0: the components, and an MLP.

        The hidden layer reads the network's inputs. Its weights and
        biases are drawn uniformly within ``1 / sqrt(n_inputs)`` of zero,
        as ``torch.nn.Linear`` draws them; the output layer is zero, so
        that the network is PCA.

        Args:
            components: The principal components kept, shape (n_columns,
                n_embedding_columns + n_tabular).
            n_inputs: The width of the network's inputs, n_embedding_columns
                + n_tabular + n_item_columns.
            rng: The generator that draws the hidden layer.

        Returns:
            The network as float64 arrays by name, which are
            ``components``, the hidden layer and the output layer, of
            n_columns outputs.
        """
        n_outputs = len(components)
        bound = 1.0 / math.sqrt(n_inputs)
        return {
            "components": components.copy(),
            "hidden_weight": rng.uniform(
                -bound, bound, (self.hidden, n_inputs)
            ),
            "hidden_bias": rng.uniform(-bound, bound, self.hidden),
            "output_weight": np.zeros((n_outputs, self.hidden)),
            "output_bias": np.zeros(n_outputs),
        }


def is_module(network: object) -> bool:
    """Whether ``network`` is a ``torch.nn.Module``, without importing torch."""
    return any(
        cls.__module__.startswith("torch.") and cls.__name__ == "Module"
        for cls in type(network).__mro__
    )


def residual(
    network: Mapping[str, Any], base: Any, inputs: Any, xp: Any
) -> Any:
    """The ``"mlp"`` network's columns, ``h + tanh(x A^T + a) B^T + b``.

    Args:
        network: The network's arrays, of the kind of ``base``.
        base: ``h``: the projection of some rows, 0 where an item is
            missing, a numpy array or a torch tensor of shape (n_rows,
            n_columns).
        inputs: ``x``: what the hidden layer reads, of that kind, shape
            (n_rows, n_inputs).
        xp: The array namespace of ``base``.

    Returns:
        The new columns, of the kind and shape of ``base``.
    """
    hidden = xp.tanh(
        inputs @ network["hidden_weight"].T + network["hidden_bias"]
    )
    return base + hidden @ network["output_weight"].T + network["output_bias"]


def draw(
    pool: _typing.IntArray,
    sizes: tuple[int, int],
    rng: np.random.Generator,
    eligible: _typing.IntArray | None = None,
) -> tuple[_typing.IntArray, _typing.IntArray]:
    """One episode: support rows and training queries, apart.

    Args:
        pool: The rows to draw from, row positions.
        sizes: What :meth:`episode_sizes` gives.
        rng: The generator that draws the episode.
        eligible: The rows of ``pool`` that may be queries, ``None``
            for all of them; fewer than the queries asked for are all
            queries.

    Returns:
        A tuple (support, queries) of sorted row positions of ``pool``:
        ``sizes[0]`` support rows and at most ``sizes[1]`` queries.
    """
    n_support, n_queries = sizes
    eligible = pool if eligible is None else eligible
    queries = rng.choice(eligible, min(n_queries, len(eligible)), replace=False)
    rest = np.setdiff1d(pool, queries)
    support = rng.choice(rest, n_support, replace=False)
    return np.sort(support), np.sort(queries)


def train(  # noqa: GS030 - scikit-learn's y.
    reducer: AdaptiveReducer,
    weights: list[Any],
    features: Callable[[bool, _typing.IntArray], Any],
    y: _typing.FloatArray,
    parts: tuple[_typing.IntArray, _typing.IntArray, _typing.IntArray],
    backend: Any,
    snapshot: Callable[[], Any],
    draw: Callable[[], tuple[_typing.IntArray, _typing.IntArray]] | None = None,
) -> tuple[Any, list[tuple[float, float]], int]:
    """Trains a network's weights by Adam, through a frozen backend.

    Each step maps its support rows and training queries alone, and then,
    for the validation NLL, the support rows of ``parts`` and the
    validation queries. The validation queries are read in chunks of as
    many rows as a step's training queries, since the model reads each
    query on its own given the support, so that their memory does not grow
    with the context either.

    Args:
        reducer: The settings.
        weights: The torch tensors to train, which require gradients.
        features: Gives some rows' features as the model reads them, a
            torch tensor of shape (n_rows, n_features) on the graph of
            ``weights`` at their current values; its arguments say
            whether to drop items at random, as a training step does, and
            which rows, an int array of positions.
        y: Every row's target, shape (n_rows,).
        parts: The rows of the support, the training and the validation
            queries.
        backend: A backend fitted on the support rows, with a
            differentiable forward pass.
        snapshot: Gives a copy of the network at its current weights.
        draw: Gives each step's support rows and training queries, as many
            support rows as the support of ``parts``; ``None`` keeps the
            support rows and training queries of ``parts`` at every step.

    Returns:
        A tuple (kept, history, step): the snapshot of the step with the
        lowest finite validation NLL, or of step 0 if none is finite; the
        (training, validation) NLL of each step; and the kept step.

    Raises:
        ValueError: If the backend refuses the pass, or torch's inference
            mode is on.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    label = LABEL
    differentiable.refuse_inference_mode(label)
    support, queries, held_out = parts

    def nll(
        columns: Any, context: _typing.IntArray, rows: _typing.IntArray
    ) -> Any:
        """The mean NLL of some rows, whose columns follow the context's."""
        # The network moves the context's columns at every step.
        n_context = len(context)
        density = differentiable.density(
            backend,
            label,
            columns[n_context:],
            columns[:n_context],
            y[context],
            context_moves=True,
        )
        return -density.log_prob(y[rows]).mean()

    def held_nll(checked: Any, chunk: int) -> float:
        """The mean NLL of the validation queries, ``chunk`` at a time."""
        n_support, total = len(support), 0.0
        for start in range(0, len(held_out), chunk):
            rows = slice(n_support + start, n_support + start + chunk)
            columns = torch.cat([checked[:n_support], checked[rows]])
            rows_held = held_out[start : start + chunk]
            total += len(rows_held) * float(nll(columns, support, rows_held))
        return total / len(held_out)

    optimizer = torch.optim.Adam(weights, lr=reducer.learning_rate)
    kept, best, best_step = snapshot(), math.inf, 0
    history = []
    checking = np.concatenate([support, held_out])
    # Inside torch.no_grad() too, which would build no graph.
    with torch.enable_grad():
        for step in range(reducer.n_steps + 1):
            episode = (support, queries) if draw is None else draw()
            columns = features(True, np.concatenate(episode))
            with torch.no_grad():
                checked = features(False, checking)
            if not bool(columns.isfinite().all() & checked.isfinite().all()):
                break
            loss = nll(columns, *episode)
            with torch.no_grad():
                held = held_nll(checked, max(len(episode[1]), 1))
            history.append((float(loss.detach()), held))
            if held < best:
                kept, best, best_step = snapshot(), held, step
            if step < reducer.n_steps:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
    return kept, history, best_step
