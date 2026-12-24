# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""A reducer that is trained through the frozen model that follows it.

:class:`AdaptiveReducer` configures the reducer of a
:class:`~lazy.encoders.Tabularizer` that trains weights: a small network
that maps the standardized embeddings and table, at their full width, to
the columns the model reads, by the loss of the frozen model given the
mapped context. It keeps the network only if the network beats the
Tabularizer's default reduction on held-out queries. Unlike the rest of
lazy, it trains weights (the network's, never the model's), so it is
opt-in::

    tab = lazy.Tabularizer({"notes": "text"}, n_columns=8, reducer="mlp")
    model = lazy.make_pipeline(tab, lazy.LazyModel("tabpfn"))
    model.fit(table, y)
    model[0].history_  # The training and validation loss at each step.
    model[0].kept_  # "network", or "default" if it did not beat it.

A scikit-learn step never sees the model after it, so
:meth:`lazy.pipeline.LazyPipeline.fit` trains the reducer, through the
forward of each step between the two (:mod:`lazy._steps`) and the model's
differentiable forward pass. The "Adaptive reducer" page of the
documentation (``docs/guide/adapter.md``) defines the networks and the
loss.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
import numbers
from typing import Any

import array_api_compat
import numpy as np
import pandas as pd
from sklearn import base as sklearn_base
from sklearn import model_selection
from sklearn.utils import validation

from lazy import _inputs
from lazy import _typing
from lazy import _validation
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics
from lazy.models import _differentiable as differentiable

__all__ = ["AdaptiveReducer"]

# The spread below which a unit is constant on the context.
_SPREAD = math.sqrt(np.finfo(np.float64).eps)

LABEL = "an adaptive reducer"
"""What the errors of training call the reducer."""

REGRESSION_OBJECTIVES = ("nll", "crps")
"""The objectives of a regressor (:attr:`AdaptiveReducer.objective`)."""

CLASS_OBJECTIVES = ("log_loss", "brier", "rps")
"""The objectives of a classifier (:attr:`AdaptiveReducer.objective`)."""

OBJECTIVES = ("auto", *REGRESSION_OBJECTIVES, *CLASS_OBJECTIVES)
"""The values of :attr:`AdaptiveReducer.objective`."""

_OBJECTIVE_LABELS = {
    "nll": "NLL",
    "crps": "CRPS",
    "log_loss": "log loss",
    "brier": "Brier score",
    "rps": "RPS",
}


def objective_label(objective: str) -> str:
    """The prose name of an adaptive reducer objective."""
    if objective not in _OBJECTIVE_LABELS:
        raise ValueError(f"unknown objective {objective!r}")
    return _OBJECTIVE_LABELS[objective]


ARCHITECTURES = ("separate", "shared", "joint", "linear")
"""The values of :attr:`AdaptiveReducer.architecture`."""

LR_SCHEDULES: tuple[str, ...] = ("constant", "cosine", "linear")
"""The values of :attr:`AdaptiveReducer.lr_schedule`."""

WEIGHT_DECAY = 1e-2
"""The weight decay of the ``"mlp"`` network when ``weight_decay=None``."""

FORMER_SETTINGS: dict[str, Any] = {
    "validate_first": 0,
    "validate_every": 1,
    "patience": None,
    "objective": "nll",
    "support_size": None,
    "query_size": None,
}
"""The settings that lazy 0.7.0 lacked, at the values of its training."""

LATER_SETTINGS: dict[str, Any] = {
    "architecture": "separate",
    "weight_decay": None,
}
"""The settings added with the networks of full width, at their defaults."""

MEMBER_SETTINGS: dict[str, Any] = {"members_per_step": None}
"""The setting added with steps through some members, at the value of the
training before it, which ran every member."""

EPISODE_SETTINGS: dict[str, Any] = {"resample_queries": False}
"""The setting added with fresh per-step episode draws, at its default."""

NETWORK_SETTINGS: dict[str, Any] = {
    "input_components": None,
    "read_passed_table": False,
    "residual": False,
}
"""The settings added for smaller, table-reading, and residual networks."""

SCHEDULE_SETTINGS: dict[str, Any] = {
    "lr_schedule": "constant",
    "warmup_steps": 0,
    "min_lr_ratio": 0.0,
    "min_delta": 0.0,
    "validation_objective": None,
}
"""The settings added for LR schedule, stopping, and validation objective."""


def _lr_factor(
    step: int,
    n_steps: int,
    schedule: str,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    """Learning-rate multiplier for optimization update ``step``."""
    if n_steps <= 0:
        return 1.0
    w = min(warmup_steps, n_steps)
    if w > 0 and step < w:
        return (step + 1) / w
    if schedule == "constant":
        return 1.0
    progress = (step - w) / (n_steps - w)
    if schedule == "linear":
        return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - progress)
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (
        1.0 + math.cos(math.pi * progress)
    )


def _resolve_objective(
    objective: str, backend: Any, param: str = "objective"
) -> str:
    """Resolves ``"auto"`` and validates ``objective`` against ``backend``."""
    estimator = getattr(backend, "estimator_", backend)
    classifies = getattr(backend, "task_", None) == "classification"
    if classifies:
        if objective == "auto":
            return "log_loss"
        if objective in REGRESSION_OBJECTIVES:
            raise ValueError(
                f"{param}={objective!r} is for regression, not classifiers;"
                f" choose from {('auto', *CLASS_OBJECTIVES)}"
            )
        if objective == "rps" and not getattr(backend, "ordered_", False):
            raise ValueError(
                f"{param}='rps' needs ordered classes; choose 'log_loss' or"
                " 'brier' for nominal classes"
            )
        return str(objective)
    if objective in CLASS_OBJECTIVES:
        raise ValueError(
            f"{param}={objective!r} is for classifiers, not regression;"
            f" choose from {('auto', *REGRESSION_OBJECTIVES)}"
        )
    if objective != "auto":
        return str(objective)
    return "crps" if estimator.native_output == "quantiles" else "nll"


class AdaptiveReducer(sklearn_base.BaseEstimator):
    """The settings of a reducer that trains through the model.

    ``Tabularizer(reducer="mlp")`` is ``Tabularizer(reducer=
    AdaptiveReducer())``, and a torch module given as ``reducer`` is
    ``AdaptiveReducer(network=module)``.

    The context is split once into support rows, training queries and
    validation queries, apart. Each step of Adam lowers the mean loss of the
    training queries under the model given the support rows, both mapped by
    the network: for regression, the negative log-likelihood (NLL), or the
    CRPS for a model that predicts quantiles; for classification, the log
    loss, or the Brier score or ranked probability score (RPS) via
    ``objective``. The step with the lowest validation loss, on half of the
    validation queries, is the network's best, step 0 included.

    The ``"mlp"`` network competes with the Tabularizer's default
    reduction: each source cut by its own method, as ``reducer="pca"``
    cuts it with the same :class:`~lazy.encoders.Source` settings, but
    that the sources sharing the budget are reduced even where their
    columns fit in it, which ``"pca"`` passes unchanged. The network
    removes no information before it reads it: the default's methods and
    budgets set its width, not its input, which holds every column of every
    source but a table that passes unchanged by ``columns=None``. The
    Tabularizer keeps the network's best step only if its loss is lower
    than the default's by more than one standard error of their difference
    over the other half of the validation queries, which did not choose the
    step; otherwise it keeps the default. The network's model reads the
    support rows, and the default's the support rows and a draw of the
    training queries, so that the default's context is as much larger
    than the network's as when they are deployed, where a kept default's
    model reads the training queries and a kept network's does not
    (:func:`lazy.encoders._adaptive.default_context`); the default is
    fitted again without the validation queries. A module starts
    as it is given, and its best step is kept, as step 0 is the module
    itself: every validation query chooses its step.

    The training is episodic, as a network is trained in mini-batches:
    each step draws its own training queries (``query_size``) from the
    training queries, and its support rows (at most ``support_size``) from
    the support rows. A training query is never a support row: the network
    fits a training query's columns to its target, and the model would
    trust such columns more than a new row's. The support is held as a
    constant: the gradient reaches the network through the queries alone,
    so the autograd graph of a step holds its queries only, and a model
    that can encode the support once without autograd does. A step's
    memory is then about a prediction's on the same context. The model is
    fitted on, and the validation queries read, one draw of support rows,
    the same at each validation. When the network of a step after 0 is
    kept, the pipeline's model reads the support rows and the validation
    queries as its context, not the training queries
    (:attr:`~lazy.encoders.tabularizer.Tabularizer.context_rows_`).

    Each step runs some of the model's members, drawn at random
    (``members_per_step``), by default one. The step then lowers the loss
    of that member's density, or of those members' ensemble, rather than
    of the model's whole ensemble, which combines every member; a step's
    memory and time grow with its members, not with the ensemble's. The
    validation loss, and so the best step and the comparison with the
    default, read every member.

    A model that ranks each value among the support rows' values of its
    column, as TabPFN v3.5 does, trains through its exact ranks, whose
    gradient is zero: the network learns through the values alone.

    The opt-in options ``resample_queries``, ``input_components``,
    ``read_passed_table``, ``residual``, ``lr_schedule``, ``warmup_steps``,
    ``min_lr_ratio``, ``min_delta``, and ``validation_objective`` are off by
    default (or at their backward-compatible defaults), have not yet been
    compared with the default reduction (issue ``#455``), and may change or
    be removed in a later release.

    Attributes:
        network: ``"mlp"``, a network of the design ``architecture``
            that reads every source at its full width, or a
            ``torch.nn.Module``. The ``"mlp"`` network reads the
            standardized embeddings, side by side, then the standardized
            columns of the table, ``NaN`` as 0, each source multiplied by
            its factor of ``weights_`` and all by one number, so that a
            column has a variance of 1 on average over the support rows and
            training queries (excluding validation queries); and,
            but for ``"separate"``, the mask of the items a row has. It
            gives as many columns as the default reduction does within
            ``n_columns``. A module reads the standardized sources without
            the factors, then the mask, one column per source of items (an
            embedding or a block of statistics), shape (n_rows,
            n_embedding_columns + n_tabular_columns + n_item_sources), and
            gives every column the model reads, at most ``n_columns`` of
            the Tabularizer.
        architecture: The design of the ``"mlp"`` network: ``"separate"``,
            one network per source, each giving the columns that the
            default reduction gives of that source, so that each column
            reads one source; ``"shared"``, an encoder per source, whose
            codes and the mask feed one output layer; ``"joint"``, one
            network over the sources side by side and the mask; or
            ``"linear"``, one linear map of them. Each network has one
            hidden layer, which applies ``tanh``. A module ignores it.
        hidden: The units of each hidden layer of the ``"mlp"`` network:
            of ``"joint"``'s one, and of each source's for ``"separate"``
            and ``"shared"``.
        input_components: Maximum number of leading principal components kept
            per item source as the network's frozen linear input projection,
            fitted on the fitting rows only, or ``None`` to read standardized
            embeddings at full width. Missing items map to 0.
        read_passed_table: Whether the ``"mlp"`` network also reads the
            standardized numeric table columns when the table passes
            unchanged beside it (``table="keep"`` or ``columns=None``).
            The raw table columns still pass unchanged.
        residual: Whether to zero-initialize the network's output layer(s)
            and add the fitting-only default reduction's output in float64,
            so step 0 matches the default reduction to floating-point
            precision while hidden layers remain randomly initialized. When
            the default passes a categorical table column directly (such as
            under ``table="corr"``), that output column comes from the
            network alone and every other column starts at the default.
        weight_decay: The decoupled weight decay of AdamW, a number of at
            least 0, which shrinks every weight by ``learning_rate *
            weight_decay`` of itself at each step; ``None`` for 0.01 for
            ``"mlp"`` and 0 for a module, which then trains by Adam as
            given.
        n_steps: The most steps of Adam; 0 keeps the network as it starts.
        learning_rate: Adam's learning rate.
        lr_schedule: Learning-rate decay schedule after warm-up:
            ``"constant"`` (default), ``"cosine"``, or ``"linear"``.
        warmup_steps: Number of initial updates ramping the learning rate
            linearly from ``learning_rate / warmup_steps`` to
            ``learning_rate``; early stopping never triggers before step
            ``max(validate_first, warmup_steps)``.
        min_lr_ratio: Floor multiplier on ``learning_rate`` that ``"cosine"``
            or ``"linear"`` decay moves towards, in ``[0, 1]``; the rate would
            reach ``learning_rate * min_lr_ratio`` one update after the last,
            so the final update still takes a non-zero step when this is 0.
        validate_first: The last of the first steps, which are each
            validated, a non-negative integer: steps 0 through
            ``validate_first`` are, so that a validation loss that is lowest
            at an early step, then rises, is seen. Training does not stop
            before this step.
        validate_every: The steps between two validations after
            ``validate_first``, a positive integer: each later step that is
            a multiple of it is validated. The last step is validated too,
            and only a validated step can be kept.
        patience: The validations in a row without a lower validation loss
            than the network's best after which training stops, at step
            ``validate_first`` at the earliest, a positive integer, or
            ``None`` to run every step. By default, a training whose
            validation loss never falls below step 0's stops at step 20.
        min_delta: Minimum finite improvement in validation loss required to
            reset early-stopping ``patience`` (non-negative finite float),
            in validation-objective units (nats per row for ``"nll"``, target
            units for ``"crps"``); the kept snapshot still tracks the strictly
            lowest validation loss.
        objective: The loss of the queries, a mean over them. For
            regression: ``"nll"``, the negative log-likelihood, in nats;
            ``"crps"``, the continuous ranked probability score of the density
            on the model's grid, in the target's units, as
            :func:`lazy.metrics.crps` gives it; or ``"auto"``, the CRPS for a
            model that predicts quantiles and the NLL otherwise. A quantile
            model's density is 0 beyond its tails, so a query there has an
            infinite NLL and would stop the step's update; its CRPS is finite
            everywhere. For classification: ``"log_loss"``, ``"brier"``,
            ``"rps"`` (ordered classes only), or ``"auto"`` (which selects
            ``"log_loss"``).
        validation_objective: Optional objective used for validation loss,
            early stopping, best-step selection, and default comparison;
            ``None`` matches ``objective``.
        validation_fraction: The share of the context's rows held out as
            validation queries, in (0, 1). For ``"mlp"``, half of them
            choose the best step and the other half decide whether it
            beats the default, so it needs 4 of them; every one chooses a
            module's step.
        query_fraction: The share of the context's rows that are training
            queries, in (0, 1), never support rows. The two fractions sum
            to less than 1; the other rows are the support rows.
        support_size: The most support rows of a step and of the
            validation, a positive integer, or ``None`` for every support
            row. A backend that can encode the support once holds a step's
            memory near a prediction's; another holds the support's
            autograd graph too, which grows with it, the columns and the
            model's members, so set a cap for it on a large context.
        query_size: The training queries of each step, the batch, drawn
            from the ``query_fraction`` of the rows, a positive integer, or
            ``None`` for every one of them. The autograd graph of a step
            grows with it.
        resample_queries: Whether each step draws disjoint support and query
            rows afresh from all training rows (excluding validation rows
            and any purged gaps), while respecting grouping and chronology.
            Defaults to ``False`` to preserve the fixed support/query split.
        members_per_step: The members of the model's ensemble that each
            training step runs, a positive integer, or ``None`` for every
            member. They are drawn anew at each step, without replacement,
            from the generator of ``random_state``, and combined as the
            model combines its members; a number of at least the model's
            members runs every member. The autograd graph of a step, and
            its time, grow with them.
        block_dropout: The probability that a training step treats an
            item of a row as missing, its embedding and its block of
            statistics together, in [0, 1), so that the network learns to
            map a row that lacks an item; a row that would lose every item
            it has loses none, so a table with one column of items drops
            none. The
            network reads a mask of the items a row has.
        random_state: The seed of the split, of the dropout and of the
            ``"mlp"`` network's initial weights, a non-negative integer, or
            ``None`` for fresh entropy.
    """

    def __init__(
        self,
        network: Any = "mlp",
        *,
        architecture: str = "separate",
        hidden: int = 32,
        input_components: int | None = None,
        read_passed_table: bool = False,
        residual: bool = False,
        weight_decay: float | None = None,
        n_steps: int = 200,
        learning_rate: float = 1e-3,
        lr_schedule: str = "constant",
        warmup_steps: int = 0,
        min_lr_ratio: float = 0.0,
        validate_first: int = 20,
        validate_every: int = 10,
        patience: int | None = 3,
        min_delta: float = 0.0,
        objective: str = "auto",
        validation_objective: str | None = None,
        validation_fraction: float = 0.2,
        query_fraction: float = 0.2,
        support_size: int | None = None,
        query_size: int | None = 256,
        resample_queries: bool = False,
        members_per_step: int | None = 1,
        block_dropout: float = 0.1,
        random_state: int | None = 0,
    ) -> None:
        self.network = network
        self.architecture = architecture
        self.hidden = hidden
        self.input_components = input_components
        self.read_passed_table = read_passed_table
        self.residual = residual
        self.weight_decay = weight_decay
        self.n_steps = n_steps
        self.learning_rate = learning_rate
        self.lr_schedule = lr_schedule
        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio
        self.validate_first = validate_first
        self.validate_every = validate_every
        self.patience = patience
        self.min_delta = min_delta
        self.objective = objective
        self.validation_objective = validation_objective
        self.validation_fraction = validation_fraction
        self.query_fraction = query_fraction
        self.support_size = support_size
        self.query_size = query_size
        self.resample_queries = resample_queries
        self.members_per_step = members_per_step
        self.block_dropout = block_dropout
        self.random_state = random_state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restores a pickle, one from before some settings were added.

        A setting that the pickle lacks gets the value of its training
        (:data:`FORMER_SETTINGS`): lazy 0.7.0 validated every step, never
        stopped early, trained by the NLL, and made every row that is not
        a validation query a support row or a training query. A pickle
        that lacks ``validate_first`` alone validated step 0, then each
        multiple of ``validate_every``, as ``validate_first=0`` does. A
        pickle from before ``architecture`` gets the defaults of
        :data:`LATER_SETTINGS`: its ``"mlp"`` network, a residual on the
        principal components, no longer trains, so a refit trains the
        default design. A module trains as before, by Adam without decay.
        A pickle from before ``members_per_step`` runs every member at
        each step (:data:`MEMBER_SETTINGS`), as it trained. Pickles from
        before ``resample_queries``, the smaller/residual network flags,
        or the LR schedule/stopping/validation-objective settings restore
        their defaults (:data:`EPISODE_SETTINGS`, :data:`NETWORK_SETTINGS`,
        :data:`SCHEDULE_SETTINGS`).

        Args:
            state: The pickled ``__dict__``.
        """
        for name, value in {
            **FORMER_SETTINGS,
            **LATER_SETTINGS,
            **MEMBER_SETTINGS,
            **EPISODE_SETTINGS,
            **NETWORK_SETTINGS,
            **SCHEDULE_SETTINGS,
        }.items():
            state.setdefault(name, value)
        super().__setstate__(state)

    def check(self) -> None:
        """Refuses a setting that is not as the class documents it.

        Raises:
            ValueError: If a setting is out of its range, ``network`` is
                neither ``"mlp"`` nor a module, ``architecture`` is not one
                of ``"separate"``, ``"shared"``, ``"joint"`` or
                ``"linear"``, or ``objective`` is not ``"auto"``,
                ``"nll"`` or ``"crps"``.
            TypeError: If a count is not an integer or a rate not a number.
        """
        if self.objective not in OBJECTIVES:
            raise ValueError(
                f"objective must be one of {OBJECTIVES}:"
                f" objective={self.objective!r}"
            )
        if (
            self.validation_objective is not None
            and self.validation_objective not in OBJECTIVES
        ):
            raise ValueError(
                f"validation_objective must be None or one of {OBJECTIVES}:"
                f" validation_objective={self.validation_objective!r}"
            )
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError(
                f"lr_schedule must be one of {LR_SCHEDULES}:"
                f" lr_schedule={self.lr_schedule!r}"
            )
        if isinstance(self.warmup_steps, (bool, np.bool_)):
            raise TypeError("warmup_steps must be a non-negative integer")
        validation.check_scalar(
            self.warmup_steps, "warmup_steps", numbers.Integral, min_val=0
        )
        if isinstance(self.min_lr_ratio, (bool, np.bool_)):
            raise TypeError("min_lr_ratio must be a number in [0, 1]")
        validation.check_scalar(
            self.min_lr_ratio,
            "min_lr_ratio",
            numbers.Real,
            min_val=0.0,
            max_val=1.0,
            include_boundaries="both",
        )
        if isinstance(self.min_delta, (bool, np.bool_)):
            raise TypeError("min_delta must be a non-negative finite number")
        validation.check_scalar(
            self.min_delta, "min_delta", numbers.Real, min_val=0.0
        )
        if not math.isfinite(float(self.min_delta)):
            raise ValueError("min_delta must be finite")
        if not (is_module(self.network) or self.network == "mlp"):
            raise ValueError(
                "network must be 'mlp' or a torch.nn.Module:"
                f" network={self.network!r}"
            )
        if self.architecture not in ARCHITECTURES:
            raise ValueError(
                f"architecture must be one of {ARCHITECTURES}:"
                f" architecture={self.architecture!r}"
            )
        for name, low in (
            ("hidden", 1),
            ("n_steps", 0),
            ("validate_first", 0),
            ("validate_every", 1),
        ):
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
        if self.weight_decay is not None:
            validation.check_scalar(
                self.weight_decay, "weight_decay", numbers.Real, min_val=0.0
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
        for name in (
            "support_size",
            "query_size",
            "patience",
            "members_per_step",
        ):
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
        if self.input_components is not None:
            if isinstance(self.input_components, (bool, np.bool_)):
                raise TypeError(
                    "input_components must be a positive integer or None"
                )
            validation.check_scalar(
                self.input_components,
                "input_components",
                numbers.Integral,
                min_val=1,
            )
        if not isinstance(self.read_passed_table, bool):
            raise TypeError("read_passed_table must be a bool")
        if not isinstance(self.residual, bool):
            raise TypeError("residual must be a bool")
        if is_module(self.network) and (
            self.input_components is not None
            or self.read_passed_table
            or self.residual
        ):
            raise ValueError(
                "input_components, read_passed_table, and residual are only"
                " supported for network='mlp', not a custom torch.nn.Module"
            )
        if not isinstance(self.resample_queries, bool):
            raise TypeError("resample_queries must be a bool")
        if self.validation_fraction + self.query_fraction >= 1:
            raise ValueError(
                "validation_fraction + query_fraction must be below 1, to"
                " leave support rows:"
                f" validation_fraction={self.validation_fraction},"
                f" query_fraction={self.query_fraction}"
            )

    def decay(self) -> float:
        """The weight decay that ``weight_decay`` gives the network."""
        if self.weight_decay is not None:
            return float(self.weight_decay)
        return 0.0 if is_module(self.network) else WEIGHT_DECAY

    def objective_for(self, backend: Any) -> str:
        """The objective that ``"auto"`` resolves to for a backend.

        Args:
            backend: The fitted model or backend, with ``task_``,
                ``ordered_``, and ``native_output``.

        Returns:
            Resolved regression or classification objective name.

        Raises:
            ValueError: If the configured objective is incompatible with the
                backend's task or class ordering.
        """
        return _resolve_objective(self.objective, backend, "objective")

    def validation_objective_for(self, backend: Any) -> str:
        """Resolves ``validation_objective``, defaulting to ``objective``."""
        if self.validation_objective is None:
            return self.objective_for(backend)
        return _resolve_objective(
            self.validation_objective, backend, "validation_objective"
        )

    def split(
        self,
        n_rows: int,
        rng: np.random.Generator,
        *,
        stratify: _typing.IntArray | None = None,
    ) -> tuple[
        _typing.IntArray, _typing.IntArray, _typing.IntArray, _typing.IntArray
    ]:
        """Splits the context's rows once, for the whole training.

        The training queries are ``query_fraction`` of the rows, the
        validation queries ``validation_fraction`` of them, and the support
        rows the rest. For ``"mlp"``, the validation queries are split in
        two halves, those that choose the best step and those that decide
        whether it beats the default; a module, which is compared with no
        default, has none that decide. No row is in two parts, so a row
        whose columns the training fits to its target is never a support
        row.

        Args:
            n_rows: The rows of the context.
            rng: The generator that draws the split.
            stratify: Optional integer class codes of length ``n_rows`` to
                stratify splits while placing at least one row of every
                class into ``support``.

        Returns:
            A tuple (support, queries, choosing, deciding) of sorted row
            positions, apart from each other: the support rows that the
            validation reads, at most ``support_size`` of them, which are
            as many as each step draws; every training query, of which
            each step draws ``query_size``; the validation queries that
            choose the network's best step, and those that decide whether
            it beats the default, the second half, smaller by one row if
            they are odd, or none for a module.

        Raises:
            ValueError: If a part would have no row, ``"mlp"`` would have
                fewer than 2 deciding queries, or ``support`` cannot cover
                every class in ``stratify``.
        """
        n_held = round(self.validation_fraction * n_rows)
        n_queries = round(self.query_fraction * n_rows)
        n_support = n_rows - n_held - n_queries
        module = is_module(self.network)
        n_deciding = 0 if module else n_held // 2
        if min(n_held, n_queries, n_support) < 1 or (
            not module and n_deciding < 2
        ):
            raise ValueError(
                f"X has {n_rows} rows, which validation_fraction and"
                f" query_fraction split into {n_support} support rows,"
                f" {n_queries} training queries and {n_held} validation"
                " queries; each part needs a row, and for network='mlp'"
                " the validation queries need 4, half of which decide"
                " whether the network beats the default by more than"
                " their standard error"
            )
        if self.support_size is not None:
            n_support = min(n_support, self.support_size)
        if stratify is None:
            order = rng.permutation(n_rows)
            choosing, deciding, queries, support = np.split(
                order, np.cumsum([n_held - n_deciding, n_deciding, n_queries])
            )
            return (
                np.sort(support[:n_support]),
                np.sort(queries),
                np.sort(choosing),
                np.sort(deciding),
            )
        codes = np.asarray(stratify)
        if codes.shape != (n_rows,):
            raise ValueError(
                f"stratify must have shape ({n_rows},), got {codes.shape}"
            )
        classes = np.unique(codes)
        n_classes = int(classes.size)
        if n_support < n_classes:
            raise ValueError(
                "classification training needs at least one support row per "
                f"class ({n_classes}), got {n_support} support rows"
            )
        buckets = [
            rng.permutation(np.flatnonzero(codes == code)).tolist()
            for code in classes
        ]
        guaranteed = [bucket.pop() for bucket in buckets]
        deciding = _stratified_take(buckets, n_deciding, rng)
        choosing = _stratified_take(buckets, n_held - n_deciding, rng)
        queries = _stratified_take(buckets, n_queries, rng)
        extra_support = _stratified_take(buckets, n_support - n_classes, rng)
        support = np.sort(
            np.concatenate(
                [np.asarray(guaranteed, dtype=np.intp), extra_support]
            )
        )
        return support, queries, choosing, deciding

    def resolve_split(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: Any,
        y: Any,
        rng: np.random.Generator,
        *,
        groups: Any = None,
        stratify: _typing.IntArray | None = None,
        validation: Any = None,
    ) -> tuple[
        tuple[
            _typing.IntArray,
            _typing.IntArray,
            _typing.IntArray,
            _typing.IntArray,
        ],
        _typing.IntArray,
        _validation.SplitProvenance,
    ]:
        """Resolves ``(support, queries, choosing, deciding)`` and provenance.

        When ``validation`` and ``groups`` are both ``None``, delegates
        directly to :meth:`split` so outputs remain bit-identical. When
        ``validation`` is given, uses only its last resolved fold.

        Args:
            X: Training features passed verbatim to CV splitters.
            y: Training targets, length ``n_rows``.
            rng: Generator used for unseeded splits and support caps.
            groups: Optional 1-D group labels of length ``n_rows`` with no
                missing values.
            stratify: Optional integer class codes of length ``n_rows``.
            validation: Optional validation specification resolved by
                :func:`lazy._validation.resolve_splits`.

        Returns:
            ``((support, queries, choosing, deciding), support_pool,
            provenance)``.

        Raises:
            ValueError: If ``validation`` is a separate ``(X_val, y_val)``
                pair, ``groups`` is invalid, or any required split part is
                too small or fails class coverage in ``support``.
        """
        n_rows = len(y)
        module = is_module(self.network)
        codes: _typing.IntArray | None = None
        if stratify is not None:
            codes = np.asarray(stratify)
            if codes.shape != (n_rows,):
                raise ValueError(
                    f"stratify must have shape ({n_rows},), got {codes.shape}"
                )
        if validation is None and groups is None:
            parts = self.split(n_rows, rng, stratify=codes)
            support_pool = np.setdiff1d(
                np.arange(n_rows), np.concatenate(parts[1:])
            )
            fitting = np.union1d(support_pool, parts[1])
            held = np.sort(np.concatenate(parts[2:]))
            chrono = bool(
                fitting.size
                and held.size
                and int(fitting.max()) < int(held.min())
            )
            prov = _validation.SplitProvenance(
                kind="holdout",
                n_rows=n_rows,
                n_splits=1,
                splitter_name=None,
                grouped=False,
                chronological=chrono,
                covered_rows=held,
                uncovered_rows=fitting,
                random_state=self.random_state,
            )
            return parts, support_pool, prov
        grp = None if groups is None else validate_groups(groups, n_rows)
        if validation is None:
            train_pool, held_pool = _split_two(
                np.arange(n_rows, dtype=np.intp),
                self.validation_fraction,
                rng,
                groups=grp,
                stratify=codes,
                min_first=(
                    2 if codes is None else max(2, len(np.unique(codes)))
                ),
                min_first_groups=2,
                min_second=(1 if module else 3),
                min_second_groups=(1 if module else 2),
            )
            is_chrono = False
            prov = _validation.SplitProvenance(
                kind="holdout",
                n_rows=n_rows,
                n_splits=1,
                splitter_name=None,
                grouped=True,
                chronological=bool(
                    train_pool.size
                    and held_pool.size
                    and int(train_pool.max()) < int(held_pool.min())
                ),
                covered_rows=held_pool,
                uncovered_rows=train_pool,
                random_state=self.random_state,
            )
        else:
            resolved = _validation.resolve_splits(
                validation,
                X,
                y=y,
                groups=grp,
                classifier=(codes is not None),
                random_state=self.random_state,
            )
            if resolved.provenance.kind == "separate":
                raise ValueError(
                    "AdaptiveReducer does not support separate (X_val, y_val)"
                    " validation; pass an internal splitter, fold count, fold"
                    " pairs, or holdout indices/mask"
                )
            train_pool, held_pool = resolved.folds[-1]
            is_chrono = resolved.provenance.chronological
            prov = resolved.provenance
        if module:
            choosing = np.sort(held_pool)
            deciding = np.empty(0, dtype=np.intp)
        else:
            held_frac = max(2, len(held_pool) // 2) / max(1, len(held_pool))
            choosing, deciding = _split_two(
                held_pool,
                held_frac,
                rng,
                groups=grp,
                stratify=(None if grp is not None else codes),
                chronological=is_chrono,
                min_second=2,
            )
        q_frac = self.query_fraction / (1.0 - self.validation_fraction)
        support_pool, queries = _split_two(
            train_pool,
            q_frac,
            rng,
            groups=grp,
            stratify=codes,
            chronological=is_chrono,
            min_second=1,
        )
        support = _cap_support(
            support_pool,
            self.support_size,
            codes,
            rng,
            chronological=is_chrono,
        )
        needed = [
            ("support", len(support), 1),
            ("queries", len(queries), 1),
            ("choosing", len(choosing), 1),
        ]
        if not module:
            needed.append(("deciding", len(deciding), 2))
        bad = [
            f"{name} ({got} < {req})" for name, got, req in needed if got < req
        ]
        if bad:
            extra = ""
            if grp is not None:
                n_groups = len(set(grp.tolist()))
                need_groups = 3 if module else 4
                extra = (
                    f" (got {n_groups} distinct group(s); grouped split needs"
                    f" at least {need_groups}; call"
                    " set_fit_request(groups=False) on Tabularizer to ignore"
                    " groups)"
                )
            raise ValueError(
                "cannot partition rows into valid adaptive reducer parts: "
                + ", ".join(bad)
                + extra
            )
        if codes is not None and not (
            set(np.unique(codes).tolist()) <= set(codes[support].tolist())
        ):
            raise ValueError(
                "support part does not cover every class in stratify"
            )
        if prov.chronological:
            train_all = np.concatenate((support, queries))
            held_all = np.concatenate((choosing, deciding))
            true_chrono = (
                (
                    not (support.size and queries.size)
                    or int(support.max()) < int(queries.min())
                )
                and (
                    not (choosing.size and deciding.size)
                    or int(choosing.max()) < int(deciding.min())
                )
                and (
                    not (train_all.size and held_all.size)
                    or int(train_all.max()) < int(held_all.min())
                )
            )
            prov = dataclasses.replace(prov, chronological=true_chrono)
        return (support, queries, choosing, deciding), support_pool, prov


def validate_groups(groups: Any, n_rows: int) -> np.ndarray[Any, Any]:
    """Validates 1-D group labels of length ``n_rows`` with no missing values.

    Args:
        groups: 1-D array-like of group labels.
        n_rows: Expected number of rows.

    Returns:
        Validated 1-D NumPy array of group labels.

    Raises:
        ValueError: If ``groups`` is not 1-D, has the wrong length, or contains
            missing values.
    """
    if isinstance(groups, str | bytes | Mapping):
        raise ValueError("groups must be a 1-D array-like")
    grp = np.asarray(groups)
    if grp.ndim != 1 or grp.shape[0] != n_rows or bool(np.any(pd.isna(grp))):
        raise ValueError(f"groups must be 1-D of length {n_rows}, no NaNs")
    return grp


@dataclasses.dataclass(frozen=True)
class _GroupIndex:
    """Precomputed integer group metadata over a sorted row pool."""

    pool: _typing.IntArray
    codes: _typing.IntArray
    n_groups: int
    sizes_tuple: tuple[int, ...]
    min_group_size: int
    group_classes: tuple[tuple[int, ...], ...] | None
    class_group_counts: tuple[int, ...] | None
    class_min_cut: int
    boundary_cuts: _typing.IntArray | None


def _build_group_index(
    pool: _typing.IntArray,
    groups: np.ndarray[Any, Any],
    stratify: _typing.IntArray | None,
    *,
    chronological: bool = False,
) -> _GroupIndex:
    """Encodes group codes, class memberships, and time cuts once."""
    ordered = np.sort(pool)
    codes_raw, uniques = pd.factorize(groups[ordered], sort=False)
    codes = np.asarray(codes_raw, dtype=np.intp)
    n_groups = len(uniques)
    sizes = np.bincount(codes, minlength=n_groups)
    sizes_tuple = tuple(int(s) for s in sizes)
    min_group_size = int(sizes.min()) if n_groups else 0
    if stratify is not None and len(ordered):
        _, cls_codes = np.unique(stratify[ordered], return_inverse=True)
        n_classes = int(cls_codes.max()) + 1
        pair_keys = codes.astype(np.int64) * n_classes + cls_codes.astype(
            np.int64
        )
        uniq_pairs = np.unique(pair_keys)
        pair_g = uniq_pairs // n_classes
        pair_c = uniq_pairs % n_classes
        class_group_counts: tuple[int, ...] | None = tuple(
            int(c) for c in np.bincount(pair_c, minlength=n_classes)
        )
        starts = np.searchsorted(pair_g, np.arange(n_groups))
        ends = np.searchsorted(pair_g, np.arange(n_groups), side="right")
        group_classes: tuple[tuple[int, ...], ...] | None = tuple(
            tuple(int(c) for c in pair_c[s:e])
            for s, e in zip(starts, ends, strict=True)
        )
        _, first_idx = np.unique(stratify[ordered], return_index=True)
        class_min_cut = int(first_idx.max()) + 1
    else:
        group_classes = None
        class_group_counts = None
        class_min_cut = 1
    if chronological and len(ordered) > 1:
        last_pos = np.full(n_groups, -1, dtype=np.intp)
        np.maximum.at(last_pos, codes, np.arange(len(ordered), dtype=np.intp))
        prefix_max_end = np.maximum.accumulate(last_pos[codes])
        boundary_cuts: _typing.IntArray | None = (
            np.flatnonzero(prefix_max_end[:-1] == np.arange(len(ordered) - 1))
            + 1
        )
    elif chronological:
        boundary_cuts = np.empty(0, dtype=np.intp)
    else:
        boundary_cuts = None
    return _GroupIndex(
        pool=ordered,
        codes=codes,
        n_groups=n_groups,
        sizes_tuple=sizes_tuple,
        min_group_size=min_group_size,
        group_classes=group_classes,
        class_group_counts=class_group_counts,
        class_min_cut=class_min_cut,
        boundary_cuts=boundary_cuts,
    )


def _split_groups(
    index: _GroupIndex,
    target_second: int,
    rng: np.random.Generator,
    *,
    min_first: int = 1,
    min_first_groups: int = 1,
    min_second: int = 1,
    min_second_groups: int = 1,
    require_classes_in_first: bool = True,
) -> tuple[_typing.IntArray, _typing.IntArray]:
    """Splits whole groups using NumPy alone, independent of sklearn."""
    n_total = len(index.pool)
    if (
        index.n_groups < min_first_groups + min_second_groups
        or n_total < min_first + min_second
    ):
        return index.pool, np.empty(0, dtype=np.intp)
    max_sec_rows = n_total - min_first
    max_sec_groups = index.n_groups - min_first_groups
    perm = rng.permutation(index.n_groups).tolist()
    perm_pos = {g: i for i, g in enumerate(perm)}
    rem = (
        list(index.class_group_counts)
        if (require_classes_in_first and index.class_group_counts is not None)
        else None
    )
    sec_groups: list[int] = []
    sec_set: set[int] = set()
    sec_rows = 0

    def _class_ok(g: int) -> bool:
        if rem is None:
            return True
        assert index.group_classes is not None
        return not any(rem[c] <= 1 for c in index.group_classes[g])

    def _take(g: int) -> None:
        nonlocal sec_rows
        if rem is not None:
            assert index.group_classes is not None
            for c in index.group_classes[g]:
                rem[c] -= 1
        sec_groups.append(g)
        sec_set.add(g)
        sec_rows += index.sizes_tuple[g]

    # Pass 1: random permutation capped at target_second keeps giant groups in
    # the first part.
    soft_cap = min(max_sec_rows, max(target_second, min_second))
    for g in perm:
        sz = index.sizes_tuple[g]
        if (
            sec_rows + sz > soft_cap
            or len(sec_groups) + 1 > max_sec_groups
            or not _class_ok(g)
        ):
            continue
        _take(g)
        if (
            sec_rows >= target_second and len(sec_groups) >= min_second_groups
        ) or (
            sec_rows >= min_second
            and len(sec_groups) >= min_second_groups
            and soft_cap - sec_rows < index.min_group_size
        ):
            break

    # Pass 2: fill shortages smallest-first (ties broken randomly by perm).
    if sec_rows < min_second or len(sec_groups) < min_second_groups:
        untaken = sorted(
            (g for g in perm if g not in sec_set),
            key=lambda g: (index.sizes_tuple[g], perm_pos[g]),
        )
        for g in untaken:
            sz = index.sizes_tuple[g]
            if (
                sec_rows + sz > max_sec_rows
                or len(sec_groups) + 1 > max_sec_groups
                or not _class_ok(g)
            ):
                continue
            _take(g)
            if sec_rows >= min_second and len(sec_groups) >= min_second_groups:
                break

    # Pass 3: if group cap blocked reaching min_second, swap a smaller selected
    # group for the smallest larger untaken group that fits.
    while sec_rows < min_second and sec_groups:
        swapped = False
        for s_out in sorted(sec_groups, key=lambda g: index.sizes_tuple[g]):
            out_sz = index.sizes_tuple[s_out]
            if rem is not None:
                assert index.group_classes is not None
                for c in index.group_classes[s_out]:
                    rem[c] += 1
            candidates = sorted(
                (
                    g
                    for g in perm
                    if g not in sec_set and index.sizes_tuple[g] > out_sz
                ),
                key=lambda g: (index.sizes_tuple[g], perm_pos[g]),
            )
            chosen: int | None = None
            for g_in in candidates:
                in_sz = index.sizes_tuple[g_in]
                if sec_rows - out_sz + in_sz <= max_sec_rows and _class_ok(
                    g_in
                ):
                    chosen = g_in
                    break
            if chosen is not None:
                sec_groups.remove(s_out)
                sec_set.remove(s_out)
                sec_rows -= out_sz
                _take(chosen)
                swapped = True
                break
            if rem is not None:
                assert index.group_classes is not None
                for c in index.group_classes[s_out]:
                    rem[c] -= 1
        if not swapped:
            break

    if sec_rows < min_second or len(sec_groups) < min_second_groups:
        return index.pool, np.empty(0, dtype=np.intp)
    is_sec = np.zeros(index.n_groups, dtype=bool)
    is_sec[sec_groups] = True
    mask = is_sec[index.codes]
    return index.pool[~mask], index.pool[mask]


def _split_two(
    pool: _typing.IntArray,
    second_fraction: float,
    rng: np.random.Generator,
    *,
    groups: np.ndarray[Any, Any] | None = None,
    stratify: _typing.IntArray | None = None,
    chronological: bool = False,
    min_first: int = 1,
    min_first_groups: int = 1,
    min_second: int = 1,
    min_second_groups: int = 1,
) -> tuple[_typing.IntArray, _typing.IntArray]:
    """Splits ``pool`` into two disjoint sorted arrays."""
    ordered = np.sort(pool)
    n = len(ordered)
    if n < 2:
        return ordered, np.empty(0, dtype=np.intp)
    target_second = max(min_second, min(n - 1, round(second_fraction * n)))
    all_classes = (
        None if stratify is None else set(np.unique(stratify[ordered]).tolist())
    )

    def score(
        first: _typing.IntArray, second: _typing.IntArray
    ) -> tuple[int, int, int, int, int]:
        missing = (
            0
            if (all_classes is None or stratify is None)
            else len(all_classes - set(stratify[first].tolist()))
        )
        short_groups = 0
        if groups is not None:
            n_fg = len(set(groups[first].tolist()))
            n_sg = len(set(groups[second].tolist()))
            short_groups = int(n_fg < min_first_groups) + int(
                n_sg < min_second_groups
            )
        short_rows = int(len(first) < min_first) + int(len(second) < min_second)
        return (
            short_groups,
            short_rows,
            missing,
            abs(len(second) - target_second),
            len(second),
        )

    if chronological:
        if groups is None:
            cut = max(1, n - target_second)
            return ordered[:cut], ordered[cut:]
        buckets: dict[Any, list[int]] = {}
        for pos in ordered.tolist():
            buckets.setdefault(groups[pos], []).append(pos)
        parts = [np.asarray(rows, dtype=np.intp) for rows in buckets.values()]
        if len(parts) < 2:
            return ordered, np.empty(0, dtype=np.intp)
        cands = [
            (
                np.sort(np.concatenate(parts[:cut])),
                np.sort(np.concatenate(parts[cut:])),
            )
            for cut in range(1, len(parts))
        ]
        return min(cands, key=lambda pair: score(*pair))
    if groups is not None:
        index = _build_group_index(
            ordered, groups, stratify, chronological=False
        )
        return _split_groups(
            index,
            target_second,
            rng,
            min_first=min_first,
            min_first_groups=min_first_groups,
            min_second=min_second,
            min_second_groups=min_second_groups,
            require_classes_in_first=(stratify is not None),
        )
    seed = int(rng.integers(2**31 - 1))
    strat_y: _typing.IntArray | None = None
    if stratify is not None and all_classes is not None:
        labels = stratify[ordered]
        _, counts = np.unique(labels, return_counts=True)
        n_cls = len(all_classes)
        if (
            n_cls >= 2
            and int(counts.min()) >= 2
            and target_second >= n_cls
            and n - target_second >= n_cls
        ):
            strat_y = labels
    first, second = model_selection.train_test_split(
        ordered,
        test_size=target_second,
        random_state=seed,
        stratify=strat_y,
    )
    return np.sort(first), np.sort(second)


def _cap_support(
    support_pool: _typing.IntArray,
    support_size: int | None,
    stratify: _typing.IntArray | None,
    rng: np.random.Generator,
    *,
    chronological: bool,
) -> _typing.IntArray:
    """Caps ``support_pool`` to ``support_size`` preserving invariants."""
    if support_size is None or len(support_pool) <= support_size:
        return np.sort(support_pool)
    if stratify is None:
        if chronological:
            return np.sort(support_pool[-support_size:])
        return np.sort(rng.permutation(support_pool)[:support_size])
    codes = stratify[support_pool]
    classes = np.unique(codes)
    if support_size < int(classes.size):
        raise ValueError(
            "classification training needs at least one support row per "
            f"class ({int(classes.size)}), got support_size={support_size}"
        )
    if chronological:
        picked: list[int] = []
        seen: set[int] = set()
        for pos in support_pool[::-1].tolist():
            cls = int(stratify[pos])
            if cls not in seen:
                picked.append(pos)
                seen.add(cls)
        for pos in support_pool[::-1].tolist():
            if len(picked) >= support_size:
                break
            if pos not in picked:
                picked.append(pos)
        return np.sort(np.asarray(picked, dtype=np.intp))
    cb = [
        support_pool[rng.permutation(np.flatnonzero(codes == code))].tolist()
        for code in classes
    ]
    guaranteed = [bucket.pop() for bucket in cb]
    extra = _stratified_take(cb, support_size - int(classes.size), rng)
    return np.sort(
        np.concatenate([np.asarray(guaranteed, dtype=np.intp), extra])
    )


def _stratified_take(
    buckets: list[list[int]],
    count: int,
    rng: np.random.Generator,
) -> _typing.IntArray:
    """Draws ``count`` indices proportionally from mutable class buckets."""
    if count <= 0:
        return np.empty(0, dtype=np.intp)
    sizes = np.array([len(bucket) for bucket in buckets], dtype=np.intp)
    total = int(sizes.sum())
    if count >= total:
        raw: list[int] = []
        for bucket in buckets:
            raw.extend(bucket)
            bucket.clear()
        return np.sort(np.asarray(raw, dtype=np.intp))
    exact = count * sizes / total
    takes = np.floor(exact).astype(np.intp)
    remainder = count - int(takes.sum())
    if remainder:
        frac = np.where(takes < sizes, exact - takes, -1.0)
        tie_break = rng.random(len(buckets))
        order = np.lexsort((tie_break, -frac))
        for idx in order[:remainder]:
            takes[idx] += 1
    chosen: list[int] = []
    for idx, take in enumerate(takes):
        k = int(take)
        if k > 0:
            chosen.extend(buckets[idx][:k])
            del buckets[idx][:k]
    return np.sort(np.asarray(chosen, dtype=np.intp))


def is_module(network: object) -> bool:
    """Whether ``network`` is a ``torch.nn.Module``, without importing torch."""
    return any(
        cls.__module__.startswith("torch.") and cls.__name__ == "Module"
        for cls in type(network).__mro__
    )


def residual(
    network: Mapping[str, Any], base: Any, inputs: Any, xp: Any
) -> Any:
    """The former ``"mlp"`` network's columns, ``h + tanh(x A^T + a) B^T + b``.

    A Tabularizer fitted before the networks of full width holds this
    network, a residual on its principal components, and transforms by it.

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


def _walk(
    architecture: str,
    inputs: Any,
    present: Any,
    starts: Sequence[int],
    shares: Sequence[int],
    layer: Callable[[str, Any, int | None, int | None], Any],
    *,
    table_context: bool = False,
) -> Any:
    """Runs a design of the ``"mlp"`` network, layer by layer.

    Args:
        architecture: One of ``"separate"``, ``"shared"``, ``"joint"`` or
            ``"linear"``.
        inputs: The scaled sources side by side, shape (n_rows, n_inputs).
        present: Which items each row has, as numbers of the kind of
            ``inputs``, shape (n_rows, n_items).
        starts: The first column of each source in ``inputs``, then their
            width, length n_sources + 1.
        shares: For ``"separate"``, the columns that each source gives,
            length n_sources; else one entry, the number of columns.
        layer: Gives a dense layer's output: its arguments are the layer's
            name, its input, its number of outputs (``None`` for a hidden
            layer) and the source whose rows it reads (``None`` for
            every row).
        table_context: When ``True`` with ``architecture="separate"``,
            concatenate the trailing passing table source onto each active
            item source's input.

    Returns:
        The columns, shape (n_rows, sum(shares)), each source's together
        for ``"separate"``, in the order of the sources.
    """
    xp = array_api_compat.array_namespace(inputs)
    sources = [
        inputs[:, starts[k] : starts[k + 1]] for k in range(len(starts) - 1)
    ]
    if architecture == "linear":
        both = xp.concat([inputs, present], axis=1)
        return layer("output", both, shares[0], None)
    if architecture == "joint":
        both = xp.concat([inputs, present], axis=1)
        codes = xp.tanh(layer("hidden", both, None, None))
        return layer("output", codes, shares[0], None)
    n_items = present.shape[1]
    if architecture == "shared":
        # Each source's codes, 0 where a row lacks the source.
        codes = [
            xp.tanh(layer(f"hidden{k}", source, None, k))
            * (present[:, k : k + 1] if k < n_items else 1.0)
            for k, source in enumerate(sources)
        ]
        both = xp.concat([*codes, present], axis=1)
        return layer("output", both, shares[0], None)
    context = sources[-1] if table_context else None
    return xp.concat(
        [
            layer(
                f"output{k}",
                xp.tanh(
                    layer(
                        f"hidden{k}",
                        xp.concat([source, context], axis=1)
                        if context is not None
                        else source,
                        None,
                        k,
                    )
                ),
                share,
                k,
            )
            for k, (source, share) in enumerate(
                zip(sources, shares, strict=True)
            )
            if share
        ],
        axis=1,
    )


def initial(
    architecture: str,
    inputs: _typing.FloatArray,
    absent: _typing.BoolArray,
    starts: Sequence[int],
    shares: Sequence[int],
    hidden: int,
    rng: np.random.Generator,
    *,
    zero_output: bool = False,
    table_context: bool = False,
) -> dict[str, _typing.FloatArray]:
    """The ``"mlp"`` network at step 0, drawn at random, scaled on ``inputs``.

    Each layer's weights are drawn from a normal distribution of variance
    ``1 / n_inputs``; then each unit is scaled and shifted so that its
    value before ``tanh`` (or the output) has mean 0 and variance 1 over
    the rows passed in ``inputs``, those that have the source for a
    source's own layers. So no unit starts saturated, and every output
    column starts standardized on those rows. When ``zero_output`` is
    ``True``, output layers start at zero while hidden layers keep their
    standardized random initialization.

    Args:
        architecture: One of ``"separate"``, ``"shared"``, ``"joint"`` or
            ``"linear"``.
        inputs: What the network reads of the context's rows, the scaled
            sources side by side, shape (n_rows, n_inputs).
        absent: Which items each row lacks, shape (n_rows, n_items); a
            source after the items, the table, is never absent.
        starts: As :func:`_walk` takes them.
        shares: Likewise.
        hidden: The units of each hidden layer.
        rng: The generator that draws the weights.
        zero_output: Whether to initialize output layer weights and biases
            to zero for residual mode.
        table_context: Passed through to :func:`_walk`.

    Returns:
        The network as float64 arrays by name, as :func:`forward` reads
        them.
    """
    present = ~absent
    every = np.ones(len(inputs), dtype=bool)
    network: dict[str, _typing.FloatArray] = {}

    def layer(
        name: str, x: _typing.FloatArray, width: int | None, source: int | None
    ) -> _typing.FloatArray:
        """Draws a dense layer, scaled on a source's rows, and gives its output.

        The rows are those that have the source, or every row if fewer
        than 2 do, or the source is the table or ``None``.
        """
        if zero_output and width is not None:
            network[f"{name}_weight"] = np.zeros(
                (width, x.shape[1]), dtype=np.float64
            )
            network[f"{name}_bias"] = np.zeros(width, dtype=np.float64)
            return np.zeros((len(x), width), dtype=np.float64)
        rows = every
        if (
            source is not None
            and source < present.shape[1]
            and present[:, source].sum() >= 2
        ):
            rows = present[:, source]
        n_out = hidden if width is None else width
        weight = rng.standard_normal((n_out, x.shape[1])) / math.sqrt(
            max(x.shape[1], 1)
        )
        before = x[rows] @ weight.T
        spread = before.std(axis=0)
        # A unit that is constant on the rows keeps its draw.
        spread = np.where(spread > _SPREAD, spread, 1.0)
        network[f"{name}_weight"] = weight / spread[:, None]
        network[f"{name}_bias"] = -before.mean(axis=0) / spread
        return x @ network[f"{name}_weight"].T + network[f"{name}_bias"]

    _walk(
        architecture,
        inputs,
        present.astype(np.float64),
        starts,
        shares,
        layer,
        table_context=table_context,
    )
    return network


def forward(
    network: Mapping[str, Any],
    architecture: str,
    inputs: Any,
    absent: Any,
    starts: Sequence[int],
    shares: Sequence[int],
    *,
    table_context: bool = False,
) -> Any:
    """The ``"mlp"`` network's columns, of the kind of ``inputs``.

    For ``"separate"``, a missing item's own columns are what its network
    gives of zeros; the Tabularizer sets them.

    Args:
        network: The network's arrays by name, of the kind of ``inputs``.
        architecture: One of ``"separate"``, ``"shared"``, ``"joint"`` or
            ``"linear"``.
        inputs: The scaled sources side by side, a numpy array or a torch
            tensor, which keeps its gradient, shape (n_rows, n_inputs).
        absent: Which items each row lacks, bool of that kind, shape
            (n_rows, n_items).
        starts: As :func:`_walk` takes them.
        shares: Likewise.
        table_context: Passed through to :func:`_walk`.

    Returns:
        The columns, as :func:`_walk` gives them.
    """
    xp = array_api_compat.array_namespace(inputs)

    def layer(name: str, x: Any, *_: Any) -> Any:
        """The network's dense layer of that name, applied to ``x``."""
        return x @ network[f"{name}_weight"].T + network[f"{name}_bias"]

    return _walk(
        architecture,
        inputs,
        xp.astype(~absent, inputs.dtype),
        starts,
        shares,
        layer,
        table_context=table_context,
    )


def default_context(
    support: _typing.IntArray,
    queries: _typing.IntArray,
    n_rows: int,
    random_state: int | None,
) -> _typing.IntArray:
    """The rows that the default's model reads when it is scored.

    Deployed, a kept default's model reads every row, and a kept trained
    network's every row but the training queries, a ratio of
    ``n_rows / (n_rows - n_queries)``. Scored, the network's model reads
    the support rows alone, which ``support_size`` may cap well below the
    other rows; so the default's reads the support rows and a draw of the
    training queries that keeps that ratio:
    ``round(n_support * n_queries / (n_rows - n_queries))`` of them, at
    most every one.

    Args:
        support: The support rows, as :meth:`AdaptiveReducer.split` gives
            them.
        queries: The training queries, likewise.
        n_rows: The rows of the context.
        random_state: The reducer's seed. The draw is from a generator
            spawned from it, apart from the training's, whose draws it
            leaves as they are.

    Returns:
        The rows, sorted.
    """
    n_queries = len(queries)
    n_drawn = min(
        n_queries, round(len(support) * n_queries / (n_rows - n_queries))
    )
    seeds = np.random.SeedSequence(random_state).spawn(1)[0]
    drawn = np.random.default_rng(seeds).choice(queries, n_drawn, replace=False)
    return np.union1d(support, drawn)


def improves(
    losses: _typing.FloatArray | None, floor: _typing.FloatArray
) -> bool:
    """Whether a network's validation losses beat the default's.

    They do if their mean is lower by more than one standard error of the
    mean of the differences, query by query. If a loss is not finite,
    the means are compared alone. With fewer than 2 queries there is no
    standard error, and the default is kept.

    Args:
        losses: The network's loss of each validation query, shape
            (n_queries,), or ``None`` if none was finite.
        floor: The default reduction's, of that shape.

    Returns:
        Whether to keep the network.
    """
    if losses is None or len(losses) < 2:
        return False
    difference = losses - floor
    if not np.isfinite(difference).all():
        return bool(np.mean(losses) < np.mean(floor))
    error = difference.std(ddof=1) / math.sqrt(len(difference))
    return bool(difference.mean() + error < 0)


# The rows of a distribution whose densities are read at once.
_CHUNK = 256


def scored(
    distribution: Any,
    y: Any,
    objective: str,
    grid: grid_lib.Grid | None,
) -> _typing.FloatArray:
    """Each row's loss under a model's prediction, as :func:`train` scores it.

    Args:
        distribution: The predicted distribution of each row, as
            ``predict_distribution`` gives it.
        y: Each row's target, shape (n_rows,).
        objective: Regression ``"nll"``/``"crps"`` or classification
            ``"log_loss"``/``"brier"``/``"rps"``.
        grid: The model's grid, on which the CRPS is computed, or ``None``.

    Returns:
        The losses, shape (n_rows,); an NLL or log loss is ``inf`` where the
        density or class probability is 0.
    """
    if isinstance(distribution, distributions.CategoricalDistribution):
        codes = _inputs.label_codes(y, distribution.classes, n_rows=len(y))
        if objective == "log_loss":
            p_true = distribution.probabilities[np.arange(len(codes)), codes]
            with np.errstate(divide="ignore"):
                return -np.log(p_true)
        if objective in ("brier", "rps"):
            return metrics._class_terms(  # noqa: SLF001 - shared class terms.
                distribution.probabilities, codes, [objective]
            )[objective]
        raise ValueError(f"unknown classifier objective {objective!r}")
    assert grid is not None
    if objective == "crps":
        return metrics.per_object_crps(y, grid, distribution.on_grid(grid))
    density = np.concatenate(
        [
            # Each row's density at every row's target of the chunk.
            np.diagonal(
                distribution[start : start + _CHUNK].pdf(
                    y[start : start + _CHUNK]
                )
            )
            for start in range(0, len(y), _CHUNK)
        ]
    )
    with np.errstate(divide="ignore"):
        return -np.log(density)


def _draw_queries(
    pool: _typing.IntArray,
    n_queries: int,
    rng: np.random.Generator,
    askable: _typing.BoolArray | None,
    stratify: _typing.IntArray | None,
) -> _typing.IntArray:
    """Draws up to ``n_queries`` sorted rows from ``pool``."""
    eligible = (
        pool[askable[pool]]
        if askable is not None and askable[pool].any()
        else pool
    )
    if n_queries >= len(eligible):
        return np.sort(eligible)
    if stratify is None:
        return np.sort(rng.permutation(eligible)[:n_queries])
    codes = stratify[eligible]
    buckets = [
        eligible[rng.permutation(np.flatnonzero(codes == code))].tolist()
        for code in np.unique(codes)
    ]
    return _stratified_take(buckets, n_queries, rng)


def _draw_grouped_episode(
    index: _GroupIndex,
    n_sup: int,
    n_q: int,
    rng: np.random.Generator,
    askable: _typing.BoolArray | None,
    stratify: _typing.IntArray | None,
    *,
    chronological: bool,
) -> tuple[_typing.IntArray, _typing.IntArray]:
    """Draws disjoint grouped ``(support, queries)`` via ``_split_groups``."""
    if chronological:
        assert index.boundary_cuts is not None
        min_cut = max(n_sup, index.class_min_cut)
        valid_cuts = index.boundary_cuts[index.boundary_cuts >= min_cut]
        if len(valid_cuts) == 0:
            raise ValueError(
                "cannot chronologically draw support covering every class"
                " while leaving at least 1 query row"
            )
        cut = int(valid_cuts[int(rng.integers(len(valid_cuts)))])
        step_sup = _cap_support(
            index.pool[:cut], n_sup, stratify, rng, chronological=False
        )
        step_q = _draw_queries(index.pool[cut:], n_q, rng, askable, stratify)
        return step_sup, step_q
    if index.n_groups < 2:
        raise ValueError(
            f"cannot draw grouped episode with {index.n_groups} group"
            " (need at least 2; use set_fit_request(groups=False) on"
            " Tabularizer to ignore groups)"
        )
    sup_pool, q_pool = _split_groups(
        index,
        n_q,
        rng,
        min_first=n_sup,
        min_first_groups=1,
        min_second=1,
        min_second_groups=1,
        require_classes_in_first=(stratify is not None),
    )
    if q_pool.size == 0:
        min_sup_floor = (
            len(index.class_group_counts)
            if index.class_group_counts is not None
            else 1
        )
        sup_pool, q_pool = _split_groups(
            index,
            1,
            rng,
            min_first=min_sup_floor,
            min_first_groups=1,
            min_second=1,
            min_second_groups=1,
            require_classes_in_first=(stratify is not None),
        )
        if q_pool.size == 0:
            raise ValueError(
                "cannot draw grouped support covering every class while"
                " leaving at least 1 query row (use"
                " set_fit_request(groups=False) on Tabularizer to ignore"
                " groups)"
            )
    step_sup = _cap_support(sup_pool, n_sup, stratify, rng, chronological=False)
    step_q = _draw_queries(q_pool, n_q, rng, askable, stratify)
    return step_sup, step_q


def _episode_fresh(
    train_pool: _typing.IntArray,
    n_support: int,
    n_queries: int,
    rng: np.random.Generator,
    askable: _typing.BoolArray | None,
    *,
    stratify: _typing.IntArray | None = None,
    groups: np.ndarray[Any, Any] | None = None,
    chronological: bool = False,
    _group_index: _GroupIndex | None = None,
) -> tuple[_typing.IntArray, _typing.IntArray]:
    """Draws disjoint ``(support, queries)`` afresh from ``train_pool``."""
    n_sup = min(n_support, len(train_pool) - 1)
    n_q = max(1, min(n_queries, len(train_pool) - n_sup))
    if _group_index is not None:
        return _draw_grouped_episode(
            _group_index,
            n_sup,
            n_q,
            rng,
            askable,
            stratify,
            chronological=chronological,
        )
    if groups is not None:
        index = _build_group_index(
            train_pool, groups, stratify, chronological=chronological
        )
        return _draw_grouped_episode(
            index,
            n_sup,
            n_q,
            rng,
            askable,
            stratify,
            chronological=chronological,
        )
    if chronological:
        ordered = np.sort(train_pool)
        if stratify is None:
            min_cut = n_sup
        else:
            _, first_idx = np.unique(stratify[ordered], return_index=True)
            min_cut = max(n_sup, int(first_idx.max()) + 1)
            if min_cut >= len(ordered):
                raise ValueError(
                    "cannot chronologically draw support covering every class"
                    " while leaving at least 1 query row"
                )
        cut = int(rng.integers(min_cut, len(ordered)))
        step_sup = _cap_support(
            ordered[:cut], n_sup, stratify, rng, chronological=False
        )
        step_q = _draw_queries(ordered[cut:], n_q, rng, askable, stratify)
        return step_sup, step_q
    step_sup = _cap_support(
        train_pool, n_sup, stratify, rng, chronological=False
    )
    rem = np.setdiff1d(train_pool, step_sup)
    step_q = _draw_queries(rem, n_q, rng, askable, stratify)
    return step_sup, step_q


def _episode(
    supports: _typing.IntArray,
    queries: _typing.IntArray,
    n_support: int,
    n_queries: int,
    rng: np.random.Generator,
    askable: _typing.BoolArray | None = None,
    *,
    stratify: _typing.IntArray | None = None,
    resample: bool = False,
    groups: np.ndarray[Any, Any] | None = None,
    chronological: bool = False,
    _group_index: _GroupIndex | None = None,
) -> tuple[_typing.IntArray, _typing.IntArray]:
    """Draws a step's support rows and training queries, each from its own.

    Args:
        supports: The support rows to draw from, row positions.
        queries: The training queries to draw from, row positions, apart
            from ``supports``.
        n_support: The support rows to draw.
        n_queries: The most training queries to draw.
        rng: The generator that draws them.
        askable: Whether each row is preferred as a query, shape
            (n_rows,): if any of ``queries`` is, only those are drawn, at
            most as many as there are; else ``n_queries`` of the others.
            ``None`` prefers every row.
        stratify: Optional integer class codes over all context rows.
        resample: If ``True``, pool ``supports`` and ``queries`` and draw
            disjoint roles afresh each step.
        groups: Optional 1-D group labels over all context rows.
        chronological: If ``True``, keep support rows earlier than queries.
        _group_index: Optional precomputed group index for ``train_pool``.

    Returns:
        A tuple (support, queries) of sorted row positions, of
        ``supports`` and ``queries``.
    """
    if resample:
        pool = (
            _group_index.pool
            if _group_index is not None
            else np.union1d(supports, queries)
        )
        return _episode_fresh(
            pool,
            n_support,
            n_queries,
            rng,
            askable,
            stratify=stratify,
            groups=groups,
            chronological=chronological,
            _group_index=_group_index,
        )
    if stratify is None:
        support = rng.permutation(supports)[:n_support]
        order = rng.permutation(queries)
        if askable is not None and askable[order].any():
            # Under the NLL, a query outside the buckets has an infinite loss,
            # which would stop the step's update.
            order = order[askable[order]]
        return np.sort(support), np.sort(order[:n_queries])
    support_codes = stratify[supports]
    support_classes = np.unique(support_codes)
    if n_support >= len(supports):
        support = np.sort(supports)
    elif n_support >= len(support_classes):
        buckets = [
            supports[
                rng.permutation(np.flatnonzero(support_codes == code))
            ].tolist()
            for code in support_classes
        ]
        guaranteed = [bucket.pop() for bucket in buckets]
        extra = _stratified_take(buckets, n_support - len(support_classes), rng)
        support = np.sort(
            np.concatenate([np.asarray(guaranteed, dtype=np.intp), extra])
        )
    else:
        buckets = [
            supports[
                rng.permutation(np.flatnonzero(support_codes == code))
            ].tolist()
            for code in support_classes
        ]
        support = _stratified_take(buckets, n_support, rng)
    pool = (
        queries[askable[queries]]
        if askable is not None and askable[queries].any()
        else queries
    )
    if n_queries >= len(pool):
        return support, np.sort(pool)
    query_codes = stratify[pool]
    query_buckets = [
        pool[rng.permutation(np.flatnonzero(query_codes == code))].tolist()
        for code in np.unique(query_codes)
    ]
    return support, _stratified_take(query_buckets, n_queries, rng)


def train(  # noqa: GS030 - scikit-learn's y.
    reducer: AdaptiveReducer,
    weights: list[Any],
    features: Callable[[bool, _typing.IntArray], Any],
    y: Any,
    parts: tuple[
        _typing.IntArray, _typing.IntArray, _typing.IntArray, _typing.IntArray
    ],
    backend: Any,
    snapshot: Callable[[], Any],
    rng: np.random.Generator,
    askable: _typing.BoolArray | None,
    objective: str,
    grid: grid_lib.Grid | None,
    takes_nan: bool,
    floor: _typing.FloatArray | None = None,
    support_pool: _typing.IntArray | None = None,
    *,
    groups: np.ndarray[Any, Any] | None = None,
    chronological: bool = False,
    val_objective: str | None = None,
) -> tuple[Any, list[tuple[float, float]], int]:
    """Trains a network's weights by Adam, through a frozen backend.

    Each step draws as many support rows as ``parts`` has from the rows
    that are neither training nor validation queries, and at most
    ``query_size`` training queries from those of ``parts``, and maps them
    alone; then, for the validation loss, the support rows of ``parts``
    and the validation queries, before the training pass holds its graph.
    The validation queries that choose give the validation loss, which
    picks the best step; the others, at that step, decide whether it
    beats ``floor``. With no ``floor``, every validation query chooses.
    The support's columns are constants of each pass, inside
    :func:`lazy.models._differentiable.constant_context`, so a backend
    that can encode them once without autograd does. Each step's training
    pass runs ``members_per_step`` of the backend's members, drawn from
    ``rng`` after the step's episode; each validation runs every member. A
    step whose training loss is not finite makes no update. Validation runs
    at every step through ``validate_first``, then at each multiple of
    ``validate_every``, and at the last. Training stops after
    ``patience`` validations in a row without a lower validation loss, at
    step ``validate_first`` at the earliest. The optimizer is AdamW with
    :meth:`AdaptiveReducer.decay`, or Adam if that is 0.

    Args:
        reducer: The settings.
        weights: The torch tensors to train, which require gradients.
        features: Gives some rows' features as the model reads them, a
            torch tensor of shape (n_rows, n_features) on the graph of
            ``weights`` at their current values; its arguments say
            whether to drop items at random, as a training step does, and
            which rows, an int array of positions.
        y: Every row's target, shape (n_rows,).
        parts: What :meth:`AdaptiveReducer.split` gives.
        backend: A backend fitted on the support rows, with a
            differentiable forward pass, whose hooks take ``members`` if
            some of its members run at each step
            (:func:`lazy.models._differentiable.check_member_choice`).
        snapshot: Gives a copy of the network at its current weights.
        rng: The generator that draws the episodes and the members of
            each step.
        askable: Whether each row is preferred as a training query, shape
            (n_rows,), or None for no preference: under the NLL, a row
            whose target is outside the model's buckets has no density
            there, and no gradient.
        objective: ``"nll"`` or ``"crps"``, as
            :meth:`AdaptiveReducer.objective_for` resolves it.
        grid: The model's grid, on which the CRPS is computed.
        takes_nan: Whether the features hold ``NaN`` for a missing item,
            which the model reads; if not, a ``NaN`` is a diverged network,
            as an infinite value is, and stops the training.
        floor: The default reduction's loss of each validation query that
            decides, shape (n_deciding,); the network is kept only if it
            :func:`improves` on them. ``None`` keeps the best step.
        support_pool: Optional uncapped support row positions to draw episode
            support rows from; defaults to every row not in ``parts[1:]``.
        groups: Optional 1-D group labels used when ``resample_queries=True``.
        chronological: If ``True``, keep fresh episodes chronological.
        val_objective: Optional validation objective used for stopping,
            best-step selection, and default comparison; defaults to
            ``objective``.

    Returns:
        A tuple (kept, history, step): the snapshot of the step with the
        lowest finite validation loss, or of step 0 if none is finite, or
        ``None`` if it does not improve on ``floor``; the (training,
        validation) loss of each step run, the training loss that of the
        step's members, the validation loss ``NaN`` where none ran; and
        that step.

    Raises:
        ValueError: If the backend refuses the pass, or torch's inference
            mode is on.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    label = LABEL
    differentiable.refuse_inference_mode(label)
    support, queries, choosing, deciding = parts
    if floor is None:
        choosing, deciding = np.concatenate([choosing, deciding]), deciding[:0]
    held_out = np.concatenate([choosing, deciding])
    # The rows that are never queries, of which each step draws its support.
    supports = (
        np.setdiff1d(np.arange(len(y)), np.concatenate(parts[1:]))
        if support_pool is None
        else support_pool
    )
    train_pool: _typing.IntArray | None = None
    if reducer.resample_queries:
        train_pool = np.union1d(supports, queries)
        q_cap = (
            len(queries) if reducer.query_size is None else reducer.query_size
        )
        sizes = (
            len(support),
            max(1, min(len(train_pool) - len(support), q_cap)),
        )
    else:
        sizes = (len(support), min(len(queries), reducer.query_size or len(y)))
    # A backend fitted on a constant target has no members, and refuses the
    # pass with its own error.
    inner = getattr(backend, "estimator_", backend)
    member_groups = getattr(inner, "member_groups_", None) or ()
    n_members = sum(group.n_members for group in member_groups)
    per_step = reducer.members_per_step
    if per_step is not None and per_step >= n_members:
        per_step = None

    classifies = getattr(backend, "task_", None) == "classification"
    codes = (
        _inputs.label_codes(y, backend.classes_, n_rows=len(y))
        if classifies
        else None
    )
    group_index = (
        _build_group_index(
            train_pool, groups, codes, chronological=chronological
        )
        if (train_pool is not None and groups is not None)
        else None
    )

    eval_objective = objective if val_objective is None else val_objective

    def losses(
        columns: Any,
        context: _typing.IntArray,
        rows: _typing.IntArray,
        members: list[int] | None = None,
        metric: str = objective,
    ) -> Any:
        """The loss of each of some rows, whose columns follow the context's.

        ``members`` are the indices of the model's members to run, or None
        for every member.
        """
        # The network moves the context's columns at every step; the
        # gradient reaches it through the queries' columns alone.
        n_context = len(context)
        density = differentiable.density(
            backend,
            label,
            columns[n_context:],
            columns[:n_context].detach(),
            y[context],
            context_moves=True,
            members=members,
        )
        if isinstance(density, differentiable.TorchCategorical):
            assert codes is not None
            if metric == "log_loss":
                return -density.log_prob(codes[rows])
            if metric == "brier":
                return density.brier(codes[rows])
            return density.rps(codes[rows])
        if metric == "crps":
            assert grid is not None
            return density.crps(y[rows], grid)
        return -density.log_prob(y[rows])

    def diverged(columns: Any) -> bool:
        """Whether some features hold a value that the model cannot read."""
        bad = columns.isinf() if takes_nan else ~columns.isfinite()
        return bool(bad.any())

    decay = reducer.decay()
    optimizer = (
        torch.optim.AdamW(weights, lr=reducer.learning_rate, weight_decay=decay)
        if decay
        else torch.optim.Adam(weights, lr=reducer.learning_rate)
    )
    kept, best, best_step = snapshot(), math.inf, 0
    stopping_best = math.inf
    min_stop_step = max(reducer.validate_first, reducer.warmup_steps)
    scheduled = reducer.lr_schedule != "constant" or reducer.warmup_steps > 0
    # The kept step's loss of each validation query that decides.
    kept_losses = None
    # The validations since the kept step's.
    waited = 0
    history = []
    checking = np.concatenate([support, held_out])
    # Inside torch.no_grad() too, which would build no graph.
    with torch.enable_grad(), differentiable.constant_context():
        for step in range(reducer.n_steps + 1):
            episode = _episode(
                supports,
                queries,
                *sizes,
                rng,
                askable,
                stratify=codes,
                resample=reducer.resample_queries,
                groups=groups,
                chronological=chronological,
                _group_index=group_index,
            )
            members = (
                None
                if per_step is None
                else sorted(
                    rng.choice(n_members, per_step, replace=False).tolist()
                )
            )
            columns = features(True, np.concatenate(episode))
            if diverged(columns):
                break
            held = math.nan
            validated = (
                step <= reducer.validate_first
                or step % reducer.validate_every == 0
                or step == reducer.n_steps
            )
            if validated:
                with torch.no_grad():
                    checked = features(False, checking)
                    if diverged(checked):
                        break
                    held_losses = losses(
                        checked, support, held_out, None, eval_objective
                    )
                    held = float(held_losses[: len(choosing)].mean())
            value = losses(columns, *episode, members, objective).mean()
            history.append((float(value.detach()), held))
            if held < best:
                kept, best, best_step = snapshot(), held, step
                kept_losses = held_losses[len(choosing) :].numpy()
            if math.isfinite(held) and (
                stopping_best == math.inf
                or held < stopping_best - reducer.min_delta
            ):
                stopping_best, waited = held, 0
            elif validated and step:
                # Step 0 is kept whether or not its loss is finite.
                waited += 1
            if (
                reducer.patience is not None
                and waited >= reducer.patience
                and step >= min_stop_step
            ):
                break
            if step < reducer.n_steps and bool(value.isfinite()):
                if scheduled:
                    step_lr = reducer.learning_rate * _lr_factor(
                        step,
                        reducer.n_steps,
                        reducer.lr_schedule,
                        reducer.warmup_steps,
                        reducer.min_lr_ratio,
                    )
                    for group in optimizer.param_groups:
                        group["lr"] = step_lr
                optimizer.zero_grad()
                value.backward()
                optimizer.step()
    if floor is not None and not improves(kept_losses, floor):
        kept = None
    return kept, history, best_step
