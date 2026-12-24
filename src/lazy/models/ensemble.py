# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Pools of different models: one density from several backends.

:class:`LazyEnsembleModel` fits several models on the same context and
combines their predicted distributions into one, with equal weights unless
``weights`` gives others::

    model = LazyEnsembleModel(["tabpfn", "limix", "tabfm"])
    model.fit(X_train, y_train)
    pdfs = model.predict_proba(X_test)  # the pooled densities

Three pools are available. ``"geometric"`` (the default) is the normalized
product of the members' densities, each raised to its weight (a log pool);
``"linear"`` is their mixture; ``"quantile"`` averages their quantile
functions (Vincentization). The members are evaluated exactly, each on its
own native distribution. For regression, ``"linear"`` returns a native
:class:`~lazy.distributions.MixtureDistribution` of the positive-weight
members directly, while ``"geometric"`` and ``"quantile"`` pool on one fine
internal grid (``native_grid_``) that covers the training targets with a margin
on either side, at least as finely as the finest member resolves them.

A member may also be a :class:`~lazy.pipeline.LazyPipeline` that ends in a
model, so that members see different views of the same table: a pipeline
gets the table as it was given, item columns included, and its steps encode
it for its model::

    model = LazyEnsembleModel([
        lazy.make_pipeline(lazy.Tabularizer(classical), LazyModel("tabpfn")),
        lazy.make_pipeline(lazy.Tabularizer(pretrained), LazyModel("tabpfn")),
    ])

Every member is a full model, so a pool costs about the sum of its members.
The pooled model is itself a :class:`~lazy.base.BaseDensityRegressor`, so it
answers ``predict_proba``, ``predict_quantiles``, ``predict_pit``, ``score``
and ``evaluate`` like any single model, and scikit-learn's ``clone`` and
search objects reach the members' parameters as ``<member>__<parameter>``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import dataclasses
import functools
import inspect
import math
from typing import Any, Literal, TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd
import sklearn
from sklearn import base as sklearn_base
from sklearn import utils as sklearn_utils
from sklearn.utils import validation

from lazy import _arrays
from lazy import _calibration
from lazy import _inputs
from lazy import _typing
from lazy import _unseen
from lazy import _validation
from lazy import _warnings
from lazy import base
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics as metrics_lib
from lazy import pipeline
from lazy.models import _ensemble
from lazy.models import _hub
from lazy.models import _members
from lazy.models import lazy_model
from lazy.models import registry

__all__ = [
    "LOG_FLOOR",
    "MAX_POOL_BINS",
    "MIN_POOL_BINS",
    "POOLINGS",
    "POOL_PADDING",
    "QUANTILE_LEVELS",
    "SMALL_CONTEXT_ROWS",
    "EnsembleSizeWarning",
    "LazyEnsembleModel",
    "WeightProvenance",
]

POOLINGS: tuple[str, ...] = ("geometric", "linear", "quantile")
"""The accepted values of ``pooling``."""

Pooling: TypeAlias = Literal["geometric", "linear", "quantile"]


@dataclasses.dataclass(frozen=True)
class WeightProvenance:
    """Provenance record for how a :class:`LazyEnsembleModel` set its weights.

    Attributes:
        mode: Weighting mode: ``"equal"``, ``"fixed"``, ``"auto"``, or
            ``"callable"``.
        objective: Resolved optimization objective (``"crps"``, ``"nll"``,
            ``"brier"``, ``"log_loss"``, or ``"rps"``), or ``None`` when no
            optimizer ran.
        pooling: Pool rule used by the ensemble.
        convex: Whether the optimization formulation is convex, or ``None``
            when no optimizer ran.
        split: :class:`~lazy._validation.SplitProvenance` for the validation
            scheme, or ``None`` for equal, fixed, or skipped fits.
        folds: Training and validation index pairs ``(train, val)`` used for
            out-of-fold learning; empty for fixed, separate-holdout, or
            skipped fits. Arrays are read-only copies.
        member_losses: Mapping from member name to its overall held-out loss
            under ``objective``, scored at each simplex basis vector using the
            optimizer's pooling evaluator (including pooling grid, floor, and
            quantile clipping).
        fold_member_losses: Per-fold mappings from member name to validation
            loss under ``objective`` for out-of-fold fits, scored with the
            same optimizer pooling evaluator as ``member_losses``.
        learned_loss: Objective value at the learned ``weights_``, or ``None``
            when no optimizer ran.
        equal_loss: Objective value at equal weights, or ``None`` when no
            optimizer ran.
        member_fits: Total member ``.fit()`` calls performed (``K * M + M``
            for ``K``-fold out-of-fold, ``M`` for fixed, holdout, or skipped
            fits).
        refits: Number of full-data member refits after out-of-fold learning
            (``M`` for ``K``-fold out-of-fold, ``0`` otherwise).
        n_rows: Number of validation rows used to determine weights (``0`` for
            equal, fixed, or skipped fits).
        n_iter: Optimizer iteration count, or ``None`` when no optimizer ran.
        converged: Whether the optimizer converged, or ``None`` when no
            optimizer ran.
        skipped: Reason optimization was skipped (e.g. ``"single_member"`` or
            ``"constant_target"``), or ``None``.
        shrinkage: Non-negative L2 shrinkage strength toward equal weights used
            when ``mode="auto"``, or ``None`` when no optimizer ran.
    """

    mode: Literal["equal", "fixed", "auto", "callable"]
    objective: str | None
    pooling: Pooling
    convex: bool | None
    split: _validation.SplitProvenance | None
    folds: tuple[tuple[_typing.IntArray, _typing.IntArray], ...]
    member_losses: dict[str, float]
    fold_member_losses: tuple[dict[str, float], ...]
    learned_loss: float | None
    equal_loss: float | None
    member_fits: int
    refits: int
    n_rows: int
    n_iter: int | None = None
    converged: bool | None = None
    skipped: str | None = None
    shrinkage: float | None = None

    def __post_init__(self) -> None:
        frozen_folds: list[tuple[_typing.IntArray, _typing.IntArray]] = []
        for tr, va in self.folds:
            tr_copy = np.array(tr, dtype=np.intp, copy=True)
            va_copy = np.array(va, dtype=np.intp, copy=True)
            tr_copy.flags.writeable = False
            va_copy.flags.writeable = False
            frozen_folds.append((tr_copy, va_copy))
        object.__setattr__(self, "folds", tuple(frozen_folds))
        object.__setattr__(self, "member_losses", dict(self.member_losses))
        object.__setattr__(
            self,
            "fold_member_losses",
            tuple(dict(entry) for entry in self.fold_member_losses),
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        for key, value in state.items():
            object.__setattr__(self, key, value)
        self.__post_init__()


Member: TypeAlias = str | base.BaseDensityRegressor | pipeline.LazyPipeline
"""What a member may be given as: a backend name, an estimator, or a
pipeline that ends in one."""

WeightStrategy: TypeAlias = Callable[
    [
        Mapping[
            str,
            distributions.Distribution | distributions.CategoricalDistribution,
        ],
        npt.NDArray[Any],
    ],
    npt.ArrayLike,
]
"""Callable mapping aligned member forecasts and targets to weights."""

_EXACT_UNION_MAX_BYTES = 128 * 2**20

POOL_PADDING = 0.25
"""How far the pooling grid extends past the training targets, as a fraction of
their range on each side; the native grid of TabICL is padded alike.
"""

MIN_POOL_BINS = 200
"""The fewest bins the automatic pooling grid has."""

MAX_POOL_BINS = 10_000
"""The most bins the automatic pooling grid has, which bounds the memory of a
pooled prediction at 80 kB per row in float64.
"""

LOG_FLOOR = 1e-10
"""The floor added to every member's density before the geometric pool takes its
logarithm, as a fraction of the uniform density over the pooling grid.
"""

QUANTILE_LEVELS: _typing.FloatArray = np.linspace(0.0, 1.0, 1001)
"""The cumulative levels the quantile pool averages the members at -- 0, 0.001,
..., 1, the ends included, so that the pool has no point masses.
"""

SMALL_CONTEXT_ROWS = 3_000
"""Contexts with fewer rows than this make a pool of several members warn."""

# A bagged member's mixture is inverted exactly on the union of its
# components' edges, unless there are more than this many; it is then read
# at the pooling grid's resolution, since the exact inverse costs time in
# proportion to the components times the union's edges, which grows as the
# square of the number of bags.
_EXACT_PPF_MAX_EDGES = 20_000

# The parameters the ensemble passes on to members that keep their default.
_SHARED_PARAMS = ("random_state", "device")


class EnsembleSizeWarning(_warnings.LazyWarning):
    """The context is small enough for one weak member to spoil the pool."""


class LazyEnsembleModel(base.BaseDensityRegressor):
    """Several models fitted on the same context, their densities pooled.

    Each member is cloned and fitted on the same rows at ``fit``, and
    every prediction pools the members' distributions, with equal weights
    unless ``weights`` gives others.
    Construction stores the arguments and nothing else, as scikit-learn
    requires; the members are checked and built at ``fit``.

    Members are named after their backend (``"tabpfn"``, ``"limix"``, ...),
    with ``_2``, ``_3``, ... appended to repeats, and a member that is not a
    registered backend after its class, in lower case. A pipeline is named
    after the model at its end. ``get_params`` lists
    every member's parameters as ``<name>__<parameter>``, as scikit-learn's
    ``VotingRegressor`` does, so ``clone`` works and a search can tune a
    member: ``GridSearchCV(model, {"tabpfn__n_estimators": [4, 8]})``.

    Args:
        models: The members, a list of backend names (one of
            :func:`lazy.list_estimators`, built as ``LazyModel(name)`` at
            its defaults), configured
            :class:`~lazy.models.lazy_model.LazyModel` instances, or other
            :class:`~lazy.base.BaseDensityRegressor` estimators, such as a
            concrete backend, or :class:`~lazy.pipeline.LazyPipeline`
            pipelines that end in one. A pipeline gets the features as
            ``fit`` and the predict methods receive them; every other
            member gets them as numbers, each categorical column as the
            codes of its categories.
        pooling: ``"geometric"``, the normalized product of the members'
            densities each raised to its weight (a log pool), on the pooling
            grid; ``"linear"``, their exact
            :class:`~lazy.distributions.MixtureDistribution` (dropping
            zero-weight members and flattening nested mixtures); or
            ``"quantile"``, the weighted average of their quantile functions
            at :data:`QUANTILE_LEVELS`, clipped to the pooling grid.
        weights: Each member's weight in the pool, in the order of
            ``models``: finite, non-negative numbers with a positive, finite
            sum, which ``fit`` divides by it; ``None`` weights the members
            equally (the default; no benchmark yet shows on which data learned
            weights win over equal weights); ``"auto"`` learns simplex weights
            via :func:`lazy.optimize_weights` on ``validation`` forecasts; or a
            callable ``(forecasts, y) -> weights`` returning one non-negative
            weight per member. A member of weight zero has no influence on the
            pool or its grid, but is still fitted and evaluated.
        validation: Validation scheme used when ``weights`` is ``"auto"`` or a
            callable: an ``int >= 2`` (K-fold, stratified on classes, grouped
            when ``groups`` is passed), a scikit-learn CV splitter, an
            iterable of disjoint ``(train, val)`` index pairs, 1-D holdout
            indices or boolean mask, or an ``(X_val, y_val)`` 2-tuple. With
            ``k`` internal folds, each member is fitted ``k + 1`` times
            (``k`` fold fits plus one full-data refit) and predicts every
            covered validation row once; an ``(X_val, y_val)`` 2-tuple fits
            each member once without refitting. Ignored for ``None`` or fixed
            numeric weights.
        weight_objective: Proper scoring objective passed to
            :func:`lazy.optimize_weights` when ``weights="auto"`` (default
            ``"auto"``).
        weight_shrinkage: Non-negative strength in ``[0.0, inf]`` of the
            scale-aware quadratic penalty toward equal weights passed to
            :func:`lazy.optimize_weights` when ``weights="auto"`` (default
            ``0.0`` disables the penalty; ``math.inf`` returns equal weights;
            scaled by equal-pool CRPS for ``"crps"`` and ``1.0`` otherwise).
            New and off by default; not yet compared with equal or unpenalized
            learned weights (issue ``#751``), and may change or be removed in
            a later release.
        pool_bins: The number of bins of the pooling grid, or ``None`` to
            choose it: as fine as the finest member's median bin width
            inside the grid's range, within :data:`MIN_POOL_BINS` and
            :data:`MAX_POOL_BINS`. For ``pooling="linear"``, this sets only
            the default output grid (``native_grid_``).
        chunk_size: Query rows pooled at a time, each member being called
            once per chunk (and chunking further by its own ``chunk_size``);
            0 pools every row at once. The members' distributions of one
            chunk are what bounds the memory of a prediction.
        y_grid: Default output grid, as for
            :class:`~lazy.models.lazy_model.LazyModel`: ``None`` is the
            pooling grid (``native_grid_``).
        categorical_features: Which columns are categorical, as for every
            model (:class:`~lazy.base.BaseDensityRegressor`). It decides for
            every member that takes the parameter, whatever its own value,
            except the model at the end of a pipeline, which sees the
            columns its steps make.
        random_state: The seed given to every member whose own
            ``random_state`` is still its default (0); a member given
            another value keeps it. A pipeline passes it to its model, and
            seeds step ``j`` of member ``i``, if its ``random_state`` is
            still its default, from ``SeedSequence([random_state, i, j])``
            (``None`` leaves each step its own seed, so copies of one
            pipeline then augment alike),
            so that members which are copies of one pipeline differ
            in their augmentations (:mod:`lazy.augment`).
        device: The device given to every member whose own ``device`` is
            still its default (``"auto"``); a member given another value
            keeps it. A pipeline passes it to its model only.
        task: What the pool predicts: ``"auto"`` (the default, from the
            target as :func:`lazy._inputs.resolve_task` reads it),
            ``"regression"``, or ``"classification"``. On classes,
            ``"geometric"`` and ``"linear"`` pool the members' class
            probabilities directly on the simplex, and ``"quantile"`` is
            refused. Member models with ``task="auto"`` are fitted with
            the pool's resolved classification task.
        class_prior: Target class prior for classifiers: ``"context"`` (the
            default), ``"uniform"``, a mapping ``{label: weight}``, or a 1-D
            sequence of weights matching ``classes_``. Applied post-pooling
            by Bayes' rule.

    Attributes:
        estimators_: The fitted members, a list, in the order of
            ``models``.
        named_estimators_: The same members by name, a
            :class:`sklearn.utils.Bunch`.
        weights_: Each member's weight in the pool, shape (n_members,),
            summing to one: ``weights`` over its sum, or ``1 / n_members``
            each.
        native_grid_: The pooling grid, a histogram-normalized
            :class:`~lazy.grid.Grid` of equal bins; for a constant target,
            the members' three bins about it.
        constant_target_: Set only when every training target is equal:
            the value, which every row then gets as a point mass, without
            pooling.
        provenance_: What answered: each member's own ``provenance_`` by
            name, and the pooling, weights and pooling grid. A pipeline's
            entry holds the names of its steps and its model's
            ``provenance_``. When weights are learned or computed by a
            callable, ``provenance_["weight_learning"]`` stores a concise
            summary.
        weight_provenance_: A :class:`WeightProvenance` record describing
            the weighting mode, validation folds, fit and refit counts, and
            per-member and equal-vs-learned losses.

    Examples:
        >>> model = LazyEnsembleModel(["tabpfn", "tabfm"])
        >>> model.name_
        'geometric(tabpfn:v3.5, tabfm:v1.0)'
        >>> model.get_params()["tabfm__n_estimators"]
        8
        >>> model.set_params(tabfm__n_estimators=4).models[1]
        LazyModel('tabfm', n_estimators=4)
    """

    # Each member checks its own features, so that a pipeline gets items.
    _numeric_features = False

    # Request groups by default so grouped searches with metadata routing
    # enabled succeed without calling set_fit_request(groups=True).
    __metadata_request__fit = {"groups": True}

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        models: Sequence[Member],
        *,
        pooling: Pooling = "geometric",
        weights: npt.ArrayLike | Literal["auto"] | WeightStrategy | None = None,
        pool_bins: int | None = None,
        chunk_size: int = _ensemble.UNIFORM_DEFAULTS["chunk_size"],
        y_grid: grid_lib.GridLike = None,
        categorical_features: Any = "from_dtype",
        random_state: int | None = 0,
        device: str = "auto",
        task: _inputs.Task = "auto",
        class_prior: Any = "context",
        validation: Any = 5,
        weight_objective: str = "auto",
        weight_shrinkage: float = 0.0,
    ):
        self.models = models
        self.pooling = pooling
        self.weights = weights
        self.pool_bins = pool_bins
        self.chunk_size = chunk_size
        self.y_grid = y_grid
        self.categorical_features = categorical_features
        self.random_state = random_state
        self.device = device
        self.task = task
        self.class_prior = class_prior
        self.validation = validation
        self.weight_objective = weight_objective
        self.weight_shrinkage = weight_shrinkage

    # -- naming ------------------------------------------------------------

    @property
    def name_(self) -> str:
        """The ``"<pooling>(<member>, ...)"`` label that ``evaluate`` uses."""
        items = _as_items(self.models)
        if not items:
            return type(self).__name__
        labels = ", ".join(_label(item) for item in items)
        return f"{self.pooling}({labels})"

    # -- scikit-learn parameter protocol -----------------------------------

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Returns this model's parameters and, if deep, its members'.

        Args:
            deep: Whether to add each member, by name, and its parameters as
                ``<name>__<parameter>``. A member given by name is listed as
                ``LazyModel(name)``.

        Returns:
            Parameter name to value.
        """
        params = super().get_params(deep=False)
        if not deep:
            return params
        for name, item in _named_items(self.models):
            member = _as_estimator(item)
            params[name] = member
            for key, value in member.get_params(deep=True).items():
                params[f"{name}__{key}"] = value
        return params

    def set_params(self, **params: Any) -> LazyEnsembleModel:
        """Sets this model's parameters, members' ones included.

        ``<name>=estimator`` replaces a member, and
        ``<name>__<parameter>=value`` sets one of its parameters; a member
        given by name becomes ``LazyModel(name)`` with that parameter set.
        ``models`` itself is replaced by a new list, never changed in place.

        Args:
            **params: New values, by the names :meth:`get_params` lists.

        Returns:
            This model.

        Raises:
            ValueError: If a name is not a parameter of this model or of a
                member.
        """
        own = super().get_params(deep=False)
        if "models" in params:
            self.models = params.pop("models")
        named = _named_items(self.models)
        names = [name for name, _ in named]
        items = [item for _, item in named]
        nested: dict[str, dict[str, Any]] = {}
        for key, value in params.items():
            name, _, sub = key.partition("__")
            if key in own:
                setattr(self, key, value)
            elif name in names and not sub:
                items[names.index(name)] = value
            elif name in names:
                nested.setdefault(name, {})[sub] = value
            else:
                raise ValueError(
                    f"invalid parameter {key!r} for {type(self).__name__}; "
                    f"valid parameters are {sorted(self.get_params(deep=True))}"
                )
        for name, sub_params in nested.items():
            index = names.index(name)
            items[index] = _as_estimator(items[index]).set_params(**sub_params)
        if any(
            new is not old for new, (_, old) in zip(items, named, strict=True)
        ):
            self.models = items
        return self

    # -- fitting -----------------------------------------------------------

    def _has_class_head(self) -> bool:
        """Whether every member in ``models`` classifies."""
        items = _as_items(self.models)
        if not items:
            return True
        for item in items:
            if isinstance(item, str):
                cls = registry.ESTIMATORS.get(item)
                if cls is None or not cls()._has_class_head():  # noqa: SLF001 - package-internal contract.
                    return False
                continue
            end = _model(item)
            if not isinstance(end, base.BaseDensityRegressor):
                return False
            if (
                isinstance(end, lazy_model.LazyModel)
                and end.model not in registry.ESTIMATORS
            ):
                return False
            if not end._has_class_head():  # noqa: SLF001 - package-internal contract.
                return False
        return True

    def _check_class_pooling(self, *, ordered: bool) -> Pooling:
        """Validates ``pooling`` for classification."""
        pooling = _check_pooling(self.pooling)
        if pooling == "quantile":
            note = (
                "; for ordered classes averaging the class CDFs equals "
                "pooling='linear'"
                if ordered
                else "; use pooling='geometric' or pooling='linear'"
            )
            raise ValueError(
                f"pooling='quantile' is not defined for classification{note}"
            )
        return pooling

    def _check_member_tasks(
        self,
        task: str,
        n_classes: int | None,
        members: Sequence[tuple[str, Any]],
        *,
        ordered: bool = False,
    ) -> None:
        """Validates member task, prior, and class-limit support."""
        for name, member in members:
            end = _model(member)
            if not isinstance(end, base.BaseDensityRegressor):
                continue
            requested = end._requested_task()  # noqa: SLF001 - package-internal contract.
            if task == "regression":
                if requested == "classification":
                    raise ValueError(
                        f"member {name!r} has task='classification', which "
                        "conflicts with regression; set task='classification' "
                        f"on {type(self).__name__} too"
                    )
                end._check_task_support(  # noqa: SLF001 - package-internal contract.
                    "regression", None, ordered=False
                )
                continue
            if requested == "regression":
                raise ValueError(
                    f"member {name!r} has task='regression', which conflicts "
                    "with classification"
                )
            if not _calibration.is_context_prior(
                self.class_prior
            ) and not _calibration.is_context_prior(
                getattr(end, "class_prior", "context")
            ):
                raise ValueError(
                    f"member {name!r} sets class_prior, which conflicts with "
                    f"pooling under {type(self).__name__}'s class_prior; keep "
                    "member class_prior='context'"
                )
            end._check_task_support(  # noqa: SLF001 - package-internal contract.
                "classification", n_classes, ordered=ordered
            )

    def _check_task_support(
        self,
        task: str,
        n_classes: int | None = None,
        *,
        ordered: bool = False,
    ) -> None:
        """Checks pooling, weights, and members before fitting."""
        is_class = task == "classification"
        if is_class:
            pooling = self._check_class_pooling(ordered=ordered)
        else:
            pooling = _check_pooling(self.pooling)
        named = _check_models(self.models)
        members = [(name, _as_estimator(item)) for name, item in named]
        self._check_member_tasks(task, n_classes, members, ordered=ordered)
        mode = _weights_mode(self.weights)
        if mode == "auto":
            _check_weight_objective(
                self.weight_objective,
                pooling,
                is_class=is_class,
                ordered=ordered,
            )
            _check_weight_shrinkage(self.weight_shrinkage)

    def fit(  # noqa: GS030 - scikit-learn's X, y.
        self, X: Any, y: npt.ArrayLike, groups: Any = None
    ) -> LazyEnsembleModel:
        """Fits each member and resolves or learns the pooling weights.

        Args:
            X: Features, shape (n_samples, n_features).
            y: Target values or class labels, shape (n_samples,).
            groups: Optional 1-D group labels used for grouped validation
                splits when learning weights and forwarded to pipeline steps
                or members that accept ``groups``.

        Returns:
            The fitted ensemble itself.
        """
        self._fit_groups = groups
        try:
            return self._fit_tabular(X, y)
        finally:
            self.__dict__.pop("_fit_groups", None)

    def _fit(self, X: pd.DataFrame, y: _typing.FloatArray) -> None:
        pooling = _check_pooling(self.pooling)
        _check_options(self.pool_bins, self.chunk_size)
        _calibration.check_class_prior_spec(self.class_prior)
        named = _check_models(self.models)
        mode = _weights_mode(self.weights)
        groups_raw = getattr(self, "_fit_groups", None)
        groups_arr = None if groups_raw is None else np.asarray(groups_raw)
        canon_obj: str | None = None
        resolved: _validation.ResolvedSplits | None = None
        fixed_weights: _typing.FloatArray | None = None
        sep_val: tuple[pd.DataFrame, _typing.FloatArray] | None = None
        if mode in ("equal", "fixed"):
            assert not isinstance(self.weights, str) and not callable(
                self.weights
            )
            fixed_weights = _arrays.normalized_weights(self.weights, len(named))
        elif mode == "auto":
            canon_obj = _check_weight_objective(
                self.weight_objective,
                pooling,
                is_class=False,
                ordered=False,
            )
            _check_weight_shrinkage(self.weight_shrinkage)
        members = [
            (name, _configure(item, self.random_state, self.device, index))
            for index, (name, item) in enumerate(named)
        ]
        self._check_member_tasks("regression", None, members)
        _check_unique_columns(X)
        skip_reason: str | None = None
        if mode == "auto" and len(named) == 1:
            skip_reason = "single_member"
        elif mode == "auto" and y.min() == y.max():
            skip_reason = "constant_target"
        if fixed_weights is None and skip_reason is None:
            resolved = _validation.resolve_splits(
                self.validation,
                X,
                y=y,
                groups=groups_raw,
                classifier=False,
                random_state=self.random_state,
            )
            if resolved.provenance.kind == "separate":
                assert resolved.external is not None
                x_val_raw, y_val_raw = resolved.external
                with _unseen.suppress():
                    x_val = self._check_features(x_val_raw)
                y_val = _inputs.check_target(y_val_raw, len(x_val))
                sep_val = (x_val, y_val)
            else:
                _check_disjoint_folds(resolved)
        if fixed_weights is not None:
            _warn_if_small(len(X), int(np.count_nonzero(fixed_weights)))
            # Before any member fits, so that a column that only a pipeline can
            # read fails at once.
            contexts = self._member_features(X, [m for _, m in members])
            for (_, member), context in zip(members, contexts, strict=True):
                self._prepare_member(member, is_class=False)
                _fit_member(member, context, y, groups_arr)
            weights = fixed_weights
            weight_meta: dict[str, Any] | None = None
            weight_prov = _fixed_weight_provenance(mode, pooling, len(members))
        elif skip_reason is not None:
            contexts = self._member_features(X, [m for _, m in members])
            for (_, member), context in zip(members, contexts, strict=True):
                self._prepare_member(member, is_class=False)
                _fit_member(member, context, y, groups_arr)
            weights, weight_meta, weight_prov = _skipped_weight_result(
                skip_reason=skip_reason,
                n_members=len(members),
                pooling=pooling,
                canon_obj=canon_obj,
                shrinkage=self.weight_shrinkage,
            )
            _warn_if_small(len(X), int(np.count_nonzero(weights)))
        else:
            assert resolved is not None
            contexts = self._member_features(X, [m for _, m in members])
            if sep_val is not None:
                val_contexts = self._member_features(
                    sep_val[0], [m for _, m in members]
                )
            for (_, member), context in zip(members, contexts, strict=True):
                self._prepare_member(member, is_class=False)
                _fit_member(member, context, y, groups_arr)
            if y.min() == y.max():
                all_pool_grid = _ensemble.constant_grid(float(y[0]))
            else:
                all_pool_grid = _pool_grid(
                    self.y_range_,
                    [_member_grid(_model(m)) for _, m in members],
                    self.pool_bins,
                )
            opt_grid = None if pooling == "linear" else all_pool_grid
            weights, weight_meta, weight_prov = self._learn_weights(
                named=named,
                members=members,
                contexts=contexts,
                y=y,
                groups=groups_arr,
                pooling=pooling,
                mode=mode,
                resolved=resolved,
                is_class=False,
                pool_grid=all_pool_grid,
                opt_grid=opt_grid,
                sep_val=sep_val,
                val_contexts=val_contexts if sep_val is not None else None,
            )
            _warn_if_small(len(X), int(np.count_nonzero(weights)))
        self.estimators_ = [member for _, member in members]
        self.named_estimators_ = sklearn_utils.Bunch(**dict(members))
        self.weights_ = weights
        self.pooling_ = pooling
        self.weight_provenance_ = weight_prov
        if y.min() == y.max():
            # A pool would smear the point mass across a pooling bin, so
            # the ensemble answers it directly, as each backend does.
            self.constant_target_ = float(y[0])
            self.native_grid_ = _ensemble.constant_grid(self.constant_target_)
        else:
            self.native_grid_ = _pool_grid(
                self.y_range_,
                [
                    _member_grid(_model(member))
                    for member, weight in zip(
                        self.estimators_, weights, strict=True
                    )
                    if weight > 0
                ],
                self.pool_bins,
            )
        self.provenance_ = self._provenance(members, weight_meta=weight_meta)

    def _fit_classes(self, X: pd.DataFrame, y: _typing.IntArray) -> None:
        pooling = self._check_class_pooling(ordered=self.ordered_)
        _check_options(self.pool_bins, self.chunk_size)
        named = _check_models(self.models)
        mode = _weights_mode(self.weights)
        groups_raw = getattr(self, "_fit_groups", None)
        groups_arr = None if groups_raw is None else np.asarray(groups_raw)
        canon_obj: str | None = None
        resolved: _validation.ResolvedSplits | None = None
        fixed_weights: _typing.FloatArray | None = None
        sep_val: tuple[pd.DataFrame, npt.NDArray[Any]] | None = None
        if mode in ("equal", "fixed"):
            assert not isinstance(self.weights, str) and not callable(
                self.weights
            )
            fixed_weights = _arrays.normalized_weights(self.weights, len(named))
        elif mode == "auto":
            canon_obj = _check_weight_objective(
                self.weight_objective,
                pooling,
                is_class=True,
                ordered=self.ordered_,
            )
            _check_weight_shrinkage(self.weight_shrinkage)
        members = [
            (name, _configure(item, self.random_state, self.device, index))
            for index, (name, item) in enumerate(named)
        ]
        self._check_member_tasks(
            "classification",
            self.n_classes_,
            members,
            ordered=self.ordered_,
        )
        for _, member in members:
            self._prepare_member(member, is_class=True)
        _check_unique_columns(X)
        skip_reason: str | None = (
            "single_member" if mode == "auto" and len(named) == 1 else None
        )
        if fixed_weights is None and skip_reason is None:
            resolved = _validation.resolve_splits(
                self.validation,
                X,
                y=y,
                groups=groups_raw,
                classifier=True,
                random_state=self.random_state,
            )
            if resolved.provenance.kind == "separate":
                assert resolved.external is not None
                x_val_raw, y_val_raw = resolved.external
                with _unseen.suppress():
                    x_val = self._check_features(x_val_raw)
                if self.ordered_:
                    cats: pd.Index[Any] | None = None
                    if isinstance(y_val_raw, pd.Categorical):
                        if y_val_raw.ordered:
                            cats = y_val_raw.categories
                    elif (
                        isinstance(y_val_raw, pd.Series)
                        and isinstance(y_val_raw.dtype, pd.CategoricalDtype)
                        and y_val_raw.dtype.ordered
                    ):
                        cats = y_val_raw.dtype.categories
                    if cats is not None and not np.array_equal(
                        np.asarray(cats), self.classes_
                    ):
                        raise ValueError(
                            "y_val ordered categories must match classes_ order"
                        )
                y_val = np.asarray(y_val_raw)
                if y_val.ndim != 1 or y_val.shape[0] != len(x_val):
                    raise ValueError(
                        "X_val and y_val must match and be non-empty"
                    )
                if mode == "auto":
                    uniform = np.full(
                        (len(x_val), self.n_classes_),
                        1.0 / self.n_classes_,
                        dtype=np.float64,
                    )
                    metrics_lib._class_rows(  # noqa: SLF001 - package-internal contract.
                        y_val,
                        uniform,
                        self.classes_,
                        "raise",
                        has_rps=(canon_obj == "rps"),
                        normalized=True,
                    )
                sep_val = (x_val, y_val)
            else:
                _check_disjoint_folds(resolved)
                _check_class_folds(resolved, y, self.classes_)
        contexts = self._member_features(X, [m for _, m in members])
        labels = pd.Categorical.from_codes(
            y, categories=pd.Index(self.classes_), ordered=self.ordered_
        )
        if fixed_weights is not None:
            _warn_if_small(len(X), int(np.count_nonzero(fixed_weights)))
            for (_, member), context in zip(members, contexts, strict=True):
                _fit_member(member, context, labels, groups_arr)
            self._align_fitted_classes(members)
            weights = fixed_weights
            weight_meta: dict[str, Any] | None = None
            weight_prov = _fixed_weight_provenance(mode, pooling, len(members))
        elif skip_reason is not None:
            for (_, member), context in zip(members, contexts, strict=True):
                _fit_member(member, context, labels, groups_arr)
            self._align_fitted_classes(members)
            weights, weight_meta, weight_prov = _skipped_weight_result(
                skip_reason=skip_reason,
                n_members=len(members),
                pooling=pooling,
                canon_obj=canon_obj,
                shrinkage=self.weight_shrinkage,
            )
            _warn_if_small(len(X), int(np.count_nonzero(weights)))
        else:
            assert resolved is not None
            if sep_val is not None:
                val_contexts = self._member_features(
                    sep_val[0], [m for _, m in members]
                )
            for (_, member), context in zip(members, contexts, strict=True):
                _fit_member(member, context, labels, groups_arr)
            self._align_fitted_classes(members)
            weights, weight_meta, weight_prov = self._learn_weights(
                named=named,
                members=members,
                contexts=contexts,
                y=labels,
                groups=groups_arr,
                pooling=pooling,
                mode=mode,
                resolved=resolved,
                is_class=True,
                pool_grid=None,
                opt_grid=None,
                sep_val=sep_val,
                val_contexts=val_contexts if sep_val is not None else None,
            )
            _warn_if_small(len(X), int(np.count_nonzero(weights)))
        self.estimators_ = [member for _, member in members]
        self.named_estimators_ = sklearn_utils.Bunch(**dict(members))
        self.weights_ = weights
        self.pooling_ = pooling
        self.weight_provenance_ = weight_prov
        self.provenance_ = self._provenance(members, weight_meta=weight_meta)

    def _prepare_member(self, member: Any, *, is_class: bool) -> None:
        """Applies task and categorical overrides to a cloned member."""
        if is_class:
            end = _model(member)
            if (
                end._requested_task() == "auto"  # noqa: SLF001 - package-internal contract.
                and "task" in end.get_params(deep=False)
            ):
                end.set_params(task="classification")
        if "categorical_features" in member.get_params(deep=False):
            member.set_params(categorical_features=self.is_categorical_)

    def _learn_weights(
        self,
        *,
        named: list[tuple[str, Member]],
        members: list[tuple[str, Any]],
        contexts: list[pd.DataFrame],
        y: Any,
        groups: npt.NDArray[Any] | None,
        pooling: Pooling,
        mode: str,
        resolved: _validation.ResolvedSplits,
        is_class: bool,
        pool_grid: grid_lib.Grid | None,
        opt_grid: grid_lib.Grid | None,
        sep_val: tuple[pd.DataFrame, Any] | None,
        val_contexts: list[pd.DataFrame] | None,
    ) -> tuple[_typing.FloatArray, dict[str, Any], WeightProvenance]:
        """Learns normalized simplex weights from separate or OOF forecasts."""
        prov = resolved.provenance
        n_members = len(members)
        fold_dists_by_member: dict[str, list[Any]] = {}
        if sep_val is not None:
            assert val_contexts is not None
            forecasts: dict[
                str,
                distributions.Distribution
                | distributions.CategoricalDistribution,
            ] = {}
            with _unseen.suppress():
                for (name, member), vctx in zip(
                    members, val_contexts, strict=True
                ):
                    dist = member.predict_distribution(vctx)
                    if is_class:
                        dist = _align_member_distribution(
                            dist, self.classes_, self.ordered_, member=name
                        )
                    forecasts[name] = dist
            y_eval = np.asarray(sep_val[1])
            folds_out: tuple[
                tuple[_typing.IntArray, _typing.IntArray], ...
            ] = ()
            member_fits, refits = n_members, 0
        else:
            all_va = np.concatenate([va for _, va in resolved.folds])
            order = np.argsort(all_va)
            forecasts = {}
            for index, ((name, item), ctx) in enumerate(
                zip(named, contexts, strict=True)
            ):
                fold_dists = []
                for tr, va in resolved.folds:
                    fold_member = _configure(
                        item, self.random_state, self.device, index
                    )
                    self._prepare_member(fold_member, is_class=is_class)
                    fold_groups = None if groups is None else groups[tr]
                    _fit_member(
                        fold_member,
                        ctx.iloc[tr],
                        _slice_target(y, tr),
                        fold_groups,
                    )
                    with _unseen.suppress():
                        dist = fold_member.predict_distribution(ctx.iloc[va])
                    if is_class:
                        dist = _align_member_distribution(
                            dist, self.classes_, self.ordered_, member=name
                        )
                    fold_dists.append(dist)
                fold_dists_by_member[name] = fold_dists
                forecasts[name] = _stitch_oof_member(
                    fold_dists, order, pool_grid=pool_grid
                )
            y_eval = np.asarray(_slice_target(y, prov.covered_rows))
            folds_out = tuple(
                (tr.copy(), va.copy()) for tr, va in resolved.folds
            )
            member_fits = len(resolved.folds) * n_members + n_members
            refits = n_members
        if mode == "callable":
            assert callable(self.weights)
            raw = self.weights(forecasts, y_eval)
            weights = _arrays.normalized_weights(raw, len(named))
            n_eval = int(y_eval.shape[0])
            wp = WeightProvenance(
                mode="callable",
                objective=None,
                pooling=pooling,
                convex=None,
                split=prov,
                folds=folds_out,
                member_losses={},
                fold_member_losses=(),
                learned_loss=None,
                equal_loss=None,
                member_fits=member_fits,
                refits=refits,
                n_rows=n_eval,
            )
            meta = {
                "mode": "callable",
                "n_rows": n_eval,
                "member_fits": member_fits,
                "refits": refits,
                "split": _split_summary(prov),
            }
            return weights, meta, wp
        from lazy.models import _pool_weights  # noqa: PLC0415 - avoid cycle.

        result = _pool_weights.optimize_weights(
            forecasts,
            y_eval,
            pooling=pooling,
            objective=self.weight_objective,
            y_grid=opt_grid,
            shrinkage=self.weight_shrinkage,
            ordered=self.ordered_ if is_class else False,
        )
        member_losses = _score_forecasts_at_vertices(
            _pool_weights,
            forecasts,
            y_eval,
            pooling=pooling,
            objective=result.objective,
            y_grid=opt_grid,
            ordered=self.ordered_ if is_class else False,
        )
        fold_losses: tuple[dict[str, float], ...] = ()
        if sep_val is None:
            fold_losses = tuple(
                _score_forecasts_at_vertices(
                    _pool_weights,
                    {
                        name: fold_dists_by_member[name][fi]
                        for name in forecasts
                    },
                    np.asarray(_slice_target(y, va)),
                    pooling=pooling,
                    objective=result.objective,
                    y_grid=opt_grid,
                    ordered=self.ordered_ if is_class else False,
                )
                for fi, (_, va) in enumerate(resolved.folds)
            )
        wp = WeightProvenance(
            mode="auto",
            objective=result.objective,
            pooling=pooling,
            convex=result.convex,
            split=prov,
            folds=folds_out,
            member_losses=member_losses,
            fold_member_losses=fold_losses,
            learned_loss=result.loss,
            equal_loss=result.equal_loss,
            member_fits=member_fits,
            refits=refits,
            n_rows=result.n_rows,
            n_iter=result.n_iter,
            converged=result.converged,
            shrinkage=result.shrinkage,
        )
        meta = {
            "mode": "auto",
            "objective": result.objective,
            "loss": result.loss,
            "equal_loss": result.equal_loss,
            "member_losses": dict(member_losses),
            "convex": result.convex,
            "n_rows": result.n_rows,
            "member_fits": member_fits,
            "refits": refits,
            "n_iter": result.n_iter,
            "converged": result.converged,
            "shrinkage": _json_shrinkage(result.shrinkage),
            "split": _split_summary(prov),
        }
        return result.weights.copy(), meta, wp

    def _align_fitted_classes(self, members: list[tuple[str, Any]]) -> None:
        """Validates member classes against ``self.classes_``."""
        for name, member in members:
            spec = _member_class_spec(member, self.ordered_)
            if spec is None:
                continue
            member_classes, member_ordered = spec
            if _check_class_order(
                member_classes,
                member_ordered,
                self.classes_,
                self.ordered_,
                member=name,
            ):
                continue
            _class_permutation(member_classes, self.classes_, member=name)

    def _provenance(
        self,
        members: list[tuple[str, Any]],
        *,
        weight_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """What answered, for ``provenance_``."""
        names = [name for name, _ in members]
        recipe: dict[str, Any] = {
            "pooling": self.pooling_,
            "weights": dict(zip(names, self.weights_.tolist(), strict=True)),
            "members": {
                name: getattr(member, "provenance_", None)
                for name, member in members
            },
        }
        if weight_meta is not None:
            recipe["weight_learning"] = weight_meta
        if self._classifies():
            recipe["task"] = "classification"
            recipe["n_classes"] = self.n_classes_
            recipe["ordered"] = self.ordered_
            recipe["class_prior"] = self.class_prior
            if self.n_classes_ == 1:
                label = self.classes_[0]
                recipe["constant_class"] = (
                    label.item() if isinstance(label, np.generic) else label
                )
            if self.pooling_ == "geometric" and self.n_classes_ > 1:
                recipe["log_floor"] = LOG_FLOOR
            return recipe
        grid = self.native_grid_
        recipe["pool_grid"] = {
            "y_min": grid.y_min,
            "y_max": grid.y_max,
            "n_bins": grid.n_bins,
            "bin_width": float(grid.widths[0]),
        }
        if hasattr(self, "constant_target_"):
            recipe["constant_target"] = self.constant_target_
        if self.pooling_ == "geometric":
            recipe["log_floor"] = LOG_FLOOR
        if self.pooling_ == "quantile":
            recipe["quantile_levels"] = int(QUANTILE_LEVELS.size)
        return recipe

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restores a pickle; the members' provenance is read again.

        A member unpickled under ``device="auto"`` records its new device in
        a new ``provenance_``, which the pickled copy here would miss.

        Args:
            state: The pickled ``__dict__``.
        """
        # Pickles from before ``weights`` existed hold equal weights.
        state.setdefault("weights", None)
        state.setdefault("validation", 5)
        state.setdefault("weight_objective", "auto")
        state.setdefault("weight_shrinkage", 0.0)
        state.setdefault("class_prior", "context")
        super().__setstate__(state)
        if "provenance_" in state:
            self.provenance_ = {
                **self.provenance_,
                "members": {
                    name: getattr(member, "provenance_", None)
                    for name, member in self.named_estimators_.items()
                },
            }

    def _default_grid(self) -> grid_lib.Grid:
        """The constructor's grid, else the pooling grid."""
        if self.y_grid is None:
            return self.native_grid
        return super()._default_grid()

    # -- predicting --------------------------------------------------------

    def predict_members(  # noqa: GS030 - scikit-learn's X.
        self, X: Any
    ) -> dict[
        str, distributions.Distribution | distributions.CategoricalDistribution
    ]:
        """Each member's predicted distribution, before pooling.

        Returns one entry per member in ``named_estimators_`` order, including
        members of weight zero. For classifiers, nominal member distributions
        are aligned by label to ``classes_``; ordered members must share the
        exact declared order of ``classes_``. Returned class distributions are
        un-reweighted before the pool's ``class_prior``: when the pool's
        ``class_prior`` is not ``"context"``,
        :meth:`~lazy.base.BaseDensityRegressor.predict_distribution` and
        :meth:`~lazy.base.BaseDensityRegressor.predict_proba` apply
        :func:`lazy._calibration.reweight_prior` after pooling (a member given
        its own ``class_prior`` still applies it).

        Every member's distribution for every row of ``X`` is held in memory at
        once (the sum of the members' distributions across all rows), unlike
        chunked geometric and quantile
        :meth:`~lazy.base.BaseDensityRegressor.predict_distribution` (for
        ``pooling="linear"``, the returned ``MixtureDistribution`` also
        retains every positive-weight member's distribution across all rows).

        Args:
            X: Features with the columns ``fit`` saw, shape
                (n_samples, n_features).

        Returns:
            Mapping from member name (``named_estimators_`` order) to that
            member's per-row distribution.

        Raises:
            sklearn.exceptions.NotFittedError: If the ensemble is not fitted.
            ValueError: If ``X`` has no rows or wrong columns, or if a
                classifying member disagrees on ``classes_`` or ``ordered_``.
            RuntimeError: If a classifying member does not return a
                :class:`~lazy.distributions.CategoricalDistribution`.
        """
        validation.check_is_fitted(self)
        checked = self._check_features(X)
        queries = self._member_features(checked, self.estimators_)
        classifies = self._classifies()
        result: dict[
            str,
            distributions.Distribution | distributions.CategoricalDistribution,
        ] = {}
        with _unseen.suppress():
            for name, member, query in zip(
                self.named_estimators_, self.estimators_, queries, strict=True
            ):
                dist = member.predict_distribution(query)
                if classifies:
                    dist = _align_member_distribution(
                        dist, self.classes_, self.ordered_, member=name
                    )
                result[name] = dist
        return result

    def _predict_class_proba(self, X: pd.DataFrame) -> _typing.FloatArray:
        size = int(self.chunk_size) or len(X)
        chunks = []
        with _unseen.suppress():
            for start in range(0, len(X), size):
                queries = self._member_features(
                    X.iloc[start : start + size], self.estimators_
                )
                parts = (
                    member.predict_distribution(query)
                    for member, query in zip(
                        self.estimators_, queries, strict=True
                    )
                )
                chunks.append(
                    _pool_classes(
                        parts,
                        self.weights_,
                        self.pooling_,
                        self.classes_,
                        self.ordered_,
                        names=list(self.named_estimators_),
                    )
                )
        return np.concatenate(chunks)

    def _predict_distribution(
        self, X: pd.DataFrame
    ) -> distributions.Distribution:
        return distributions.concatenate(list(self._distribution_chunks(X)))

    def _predict_pdf(
        self, X: pd.DataFrame, grid: grid_lib.Grid
    ) -> _typing.FloatArray:
        return _ensemble.tabulate(self._distribution_chunks(X), grid)

    def _distribution_chunks(
        self, X: pd.DataFrame
    ) -> Iterator[distributions.Distribution]:
        """The pooled distributions of validated features, chunk by chunk.

        Args:
            X: Validated features, shape (n_samples, n_features), with
                n_samples >= 1.

        Yields:
            One pooled distribution per chunk of rows, in order; for a
            constant target, the members' point mass at it, in one chunk.
        """
        constant = getattr(self, "constant_target_", None)
        if constant is not None:
            yield _ensemble.point_masses(constant, len(X))
            return
        size = int(self.chunk_size) or len(X)
        for start in range(0, len(X), size):
            queries = self._member_features(
                X.iloc[start : start + size], self.estimators_
            )
            # Through each member's public method, which checks features
            # against what the member was fitted on, one member at a time.
            # Geometric and quantile pools free each member's distribution
            # once pooled; a linear pool retains positive-weight members
            # inside the returned MixtureDistribution. Suppress only around
            # eager member evaluation + pooling so the context resets before
            # yielding to the caller.
            with _unseen.suppress():
                parts = (
                    member.predict_distribution(query)
                    for member, query in zip(
                        self.estimators_, queries, strict=True
                    )
                )
                pooled = _pool(
                    parts, self.weights_, self.pooling_, self.native_grid_
                )
            yield pooled

    def _member_features(
        self, X: pd.DataFrame, members: Sequence[Any]
    ) -> list[pd.DataFrame]:
        """The features each member gets, in the order of ``members``.

        A pipeline gets the table as :meth:`_align_to_fit` passed it
        (preserving non-string DataFrame labels, and positional ``0, 1, ...``
        when an unnamed ensemble predicts on a string-named frame), to encode
        its items. Every other member gets it as numbers, each categorical
        column as the codes of this ensemble's categories, so that a member
        fitted on codes keeps reading codes. Unnamed features reach the
        members unnamed while preserving non-string DataFrame labels for
        ``_paths._pooled``, as in ``LazyModel``.

        Args:
            X: The features as this ensemble read them, its columns in the
                order of ``fit``.
            members: The members.

        Returns:
            One table per member; members of one kind share one table.

        Raises:
            ValueError: If a member that is not a pipeline would get a column
                that is not numeric or categorical.
        """
        named = "feature_names_in_" in vars(self)
        if all(isinstance(m, pipeline.LazyPipeline) for m in members):
            return [X] * len(members)
        summary = getattr(self, "_unseen_summary_", None)
        numbers = _inputs.numeric_frame(
            X,
            named,
            self.categories_,
            ordered_categories=self._ordered_categories(summary),
        )
        if not named:
            numbers = numbers.set_axis(X.columns, axis=1)
        return [
            X if isinstance(m, pipeline.LazyPipeline) else numbers
            for m in members
        ]


def _check_unique_columns(X: pd.DataFrame) -> None:
    """Refuses duplicate column labels before passing frames to members."""
    if X.columns.has_duplicates:
        dups = list(dict.fromkeys(X.columns[X.columns.duplicated()]))
        raise ValueError(
            f"X has duplicate column labels {dups}; give every column a"
            " unique label before fitting"
        )


def _weights_mode(weights: Any) -> str:
    """Classifies ``weights`` into equal, fixed, auto, or callable."""
    if weights is None:
        return "equal"
    if isinstance(weights, str):
        if weights == "auto":
            return "auto"
        raise ValueError(
            "weights must be None, 'auto', a callable, or a sequence of "
            f"numbers, got {weights!r}"
        )
    if callable(weights):
        return "callable"
    return "fixed"


def _check_weight_objective(
    objective: str, pooling: Pooling, *, is_class: bool, ordered: bool
) -> str:
    """Validates ``weight_objective`` against task and pooling."""
    from lazy.models import _pool_weights  # noqa: PLC0415 - avoid cycle.

    canon, _ = _pool_weights._resolve_objective(  # noqa: SLF001 - package-internal contract.
        objective, pooling, is_class=is_class, ordered=ordered
    )
    return canon


def _check_weight_shrinkage(shrinkage: float) -> float:
    """Validates ``weight_shrinkage`` via the shared optimizer check."""
    from lazy.models import _pool_weights  # noqa: PLC0415 - avoid cycle.

    return _pool_weights._check_shrinkage(shrinkage)  # noqa: SLF001 - package-internal contract.


def _json_shrinkage(shrinkage: float) -> float | str:
    """Encodes ``shrinkage`` cleanly for strict RFC 8259 JSON metadata."""
    return "inf" if math.isinf(shrinkage) else shrinkage


def _check_disjoint_folds(resolved: _validation.ResolvedSplits) -> None:
    """Refuses overlapping validation rows across folds."""
    total_val = sum(int(va.size) for _, va in resolved.folds)
    if total_val != int(resolved.provenance.covered_rows.size):
        raise ValueError(
            "learned weights require disjoint validation folds without "
            "repeated validation rows"
        )


def _check_class_folds(
    resolved: _validation.ResolvedSplits,
    y_codes: _typing.IntArray,
    classes: npt.NDArray[Any],
) -> None:
    """Refuses folds whose training split omits any class."""
    total = np.bincount(y_codes, minlength=classes.size)
    for fold_idx, (tr, _) in enumerate(resolved.folds):
        counts = np.bincount(y_codes[tr], minlength=classes.size)
        missing = np.flatnonzero(counts == 0)
        if missing.size:
            parts = []
            for c in missing:
                raw = classes[c]
                label = raw.item() if isinstance(raw, np.generic) else raw
                unit = "row" if int(total[c]) == 1 else "rows"
                parts.append(f"{label!r} ({int(total[c])} {unit})")
            details = ", ".join(parts)
            raise ValueError(
                f"validation fold {fold_idx}'s training split is missing "
                f"class(es) {details}; merge or drop rare classes, pass "
                "validation=(X_val, y_val), or use fixed weights"
            )


def _accepts_groups(estimator: Any) -> bool:
    """Whether ``estimator.fit`` declares a ``groups`` parameter."""
    fit = getattr(estimator, "fit", None)
    if not callable(fit):
        return False
    try:
        return "groups" in inspect.signature(fit).parameters
    except (TypeError, ValueError):
        return False


def _fit_member(
    member: Any,
    X: pd.DataFrame,
    y: Any,
    groups: npt.NDArray[Any] | None,
) -> None:
    """Fits one member, forwarding ``groups`` when supported."""
    if groups is None:
        member.fit(X, y)
        return
    if sklearn.get_config()["enable_metadata_routing"]:
        routing = (
            member.get_metadata_routing()
            if hasattr(member, "get_metadata_routing")
            else None
        )
        if routing is not None and "groups" in routing.consumes(
            "fit", ["groups"]
        ):
            member.fit(X, y, groups=groups)
        else:
            member.fit(X, y)
        return
    if isinstance(member, pipeline.LazyPipeline):
        group_params = {
            f"{step_name}__groups": groups
            for step_name, step in member.steps
            if step is not None
            and step != "passthrough"
            and _accepts_groups(step)
        }
        member.fit(X, y, **group_params)
        return
    if _accepts_groups(member):
        member.fit(X, y, groups=groups)
        return
    member.fit(X, y)


def _slice_target(y: Any, idx: _typing.IntArray) -> Any:
    """Positional slice of an array or Categorical target."""
    if isinstance(y, pd.Categorical):
        return y[idx]
    return np.asarray(y)[idx]


def _fixed_weight_provenance(
    mode: str, pooling: Pooling, n_members: int
) -> WeightProvenance:
    """Provenance record for equal or user-supplied fixed weights."""
    fixed_mode: Literal["equal", "fixed"] = (
        "equal" if mode == "equal" else "fixed"
    )
    return WeightProvenance(
        mode=fixed_mode,
        objective=None,
        pooling=pooling,
        convex=None,
        split=None,
        folds=(),
        member_losses={},
        fold_member_losses=(),
        learned_loss=None,
        equal_loss=None,
        member_fits=n_members,
        refits=0,
        n_rows=0,
    )


def _skipped_weight_result(
    *,
    skip_reason: str,
    n_members: int,
    pooling: Pooling,
    canon_obj: str | None,
    shrinkage: float,
) -> tuple[_typing.FloatArray, dict[str, Any], WeightProvenance]:
    """Equal weights and provenance when optimization is skipped."""
    shrink = _check_weight_shrinkage(shrinkage)
    weights = np.full(n_members, 1.0 / n_members, dtype=np.float64)
    wp = WeightProvenance(
        mode="auto",
        objective=canon_obj,
        pooling=pooling,
        convex=None,
        split=None,
        folds=(),
        member_losses={},
        fold_member_losses=(),
        learned_loss=None,
        equal_loss=None,
        member_fits=n_members,
        refits=0,
        n_rows=0,
        skipped=skip_reason,
        shrinkage=shrink,
    )
    meta: dict[str, Any] = {
        "mode": "auto",
        "objective": canon_obj,
        "n_rows": 0,
        "member_fits": n_members,
        "refits": 0,
        "skipped": skip_reason,
        "shrinkage": _json_shrinkage(shrink),
    }
    return weights, meta, wp


def _score_forecasts_at_vertices(
    pool_weights: Any,
    forecasts: Mapping[
        str,
        distributions.Distribution | distributions.CategoricalDistribution,
    ],
    y_true: Any,
    *,
    pooling: Pooling,
    objective: str,
    y_grid: grid_lib.Grid | None,
    ordered: bool,
) -> dict[str, float]:
    """Scores each member at its simplex basis vector via the optimizer."""
    names, members, is_class = pool_weights._check_forecasts(forecasts)  # noqa: SLF001 - package-internal contract.
    if is_class:
        prob = pool_weights._build_class_problem(  # noqa: SLF001 - package-internal contract.
            names,
            members,
            y_true,
            pooling,
            objective,
            y_grid,
            ordered,
            "raise",
        )
    else:
        prob = pool_weights._build_reg_problem(  # noqa: SLF001 - package-internal contract.
            members,
            y_true,
            pooling,
            objective,
            y_grid,
            ordered,
            "raise",
        )
    eye = np.eye(prob.n_members, dtype=np.float64)
    return {
        str(name): float(prob.eval_fn(eye[idx], False)[0])
        for idx, name in enumerate(names)
    }


def _split_summary(prov: _validation.SplitProvenance) -> dict[str, Any]:
    """JSON-friendly summary of a ``SplitProvenance`` record."""
    return {
        "kind": prov.kind,
        "n_rows": prov.n_rows,
        "n_splits": prov.n_splits,
        "splitter_name": prov.splitter_name,
        "grouped": prov.grouped,
        "chronological": prov.chronological,
        "n_covered": int(prov.covered_rows.size),
        "n_uncovered": int(prov.uncovered_rows.size),
        "random_state": prov.random_state,
    }


def _union_edges(
    parts: Sequence[distributions.HistogramDistribution],
) -> _typing.FloatArray:
    """Sorted union of histogram bin edges preserving atom multiplicities."""
    counts: dict[float, int] = {}
    for part in parts:
        vals, cnts = np.unique(part.bins, return_counts=True)
        for val, cnt in zip(vals.tolist(), cnts.tolist(), strict=True):
            if cnt > counts.get(val, 0):
                counts[val] = cnt
    keys = sorted(counts)
    return np.repeat(
        np.asarray(keys, dtype=np.float64),
        np.asarray([counts[k] for k in keys], dtype=np.intp),
    )


def _stitch_oof_member(
    fold_dists: Sequence[
        distributions.Distribution | distributions.CategoricalDistribution
    ],
    order: _typing.IntArray,
    *,
    pool_grid: grid_lib.Grid | None,
) -> distributions.Distribution | distributions.CategoricalDistribution:
    """Concatenates fold distributions and reorders to sorted row order."""
    first = fold_dists[0]
    if isinstance(first, distributions.CategoricalDistribution):
        return distributions.concatenate(fold_dists)[order]  # type: ignore[arg-type]
    cont = list(fold_dists)
    if all(isinstance(d, distributions.HistogramDistribution) for d in cont):
        hists = [
            d
            for d in cont
            if isinstance(d, distributions.HistogramDistribution)
        ]
        if all(np.array_equal(h.bins, hists[0].bins) for h in hists[1:]):
            return distributions.concatenate(hists)[order]
        union = _union_edges(hists)
        n_total = sum(len(h) for h in hists)
        n_bins = max(int(union.size) - 1, 1)
        if (
            union.size <= _EXACT_PPF_MAX_EDGES
            and n_total * n_bins * 8 <= _EXACT_UNION_MAX_BYTES
        ):
            return distributions.concatenate(
                [h.histogramize(union) for h in hists]
            )[order]
        assert pool_grid is not None
        return distributions.concatenate(
            [h.histogramize(pool_grid.edges) for h in hists]
        )[order]
    if all(isinstance(d, distributions.QuantileDistribution) for d in cont):
        quants = [
            d for d in cont if isinstance(d, distributions.QuantileDistribution)
        ]
        if all(np.array_equal(q.quants, quants[0].quants) for q in quants[1:]):
            return distributions.concatenate(quants)[order]
        union_q = np.unique(np.concatenate([q.quants for q in quants]))
        n_total = sum(len(q) for q in quants)
        if (
            union_q.size <= _EXACT_PPF_MAX_EDGES
            and n_total * int(union_q.size) * 8 <= _EXACT_UNION_MAX_BYTES
        ):
            return distributions.concatenate(
                [
                    distributions.QuantileDistribution(union_q, q.ppf(union_q))
                    for q in quants
                ]
            )[order]
        assert pool_grid is not None
        return distributions.concatenate(
            [q.histogramize(pool_grid.edges) for q in quants]
        )[order]
    if all(isinstance(d, distributions.MixtureDistribution) for d in cont):
        mixes = [
            d for d in cont if isinstance(d, distributions.MixtureDistribution)
        ]
        try:
            return distributions.concatenate(mixes)[order]
        except (TypeError, ValueError):
            pass
    assert pool_grid is not None
    rebinned: list[distributions.Distribution] = [
        d.histogramize(pool_grid.edges)
        for d in cont
        if not isinstance(d, distributions.CategoricalDistribution)
    ]
    return distributions.concatenate(rebinned)[order]


def _as_items(models: object) -> list[Any]:
    """The members as a list, or an empty one if ``models`` is not a list."""
    if isinstance(models, list | tuple):
        return list(models)
    return []


def _model(member: Any) -> Any:
    """A member's model: the member itself, or the end of its pipeline."""
    while isinstance(member, pipeline.LazyPipeline):
        member = member[-1]
    return member


def _base_name(item: object) -> str:
    """A member's name before repeats are numbered."""
    item = _model(item)
    if isinstance(item, str):
        return item
    if isinstance(item, lazy_model.LazyModel):
        return str(item.model)
    backend = getattr(item, "backend", None)
    if isinstance(backend, str):
        return backend
    return type(item).__name__.lower()


def _named_items(models: object) -> list[tuple[str, Any]]:
    """Each member with its name, repeats numbered ``_2``, ``_3``, ...

    Args:
        models: The ``models`` parameter, which may not be a list yet.

    Returns:
        A list of tuples (name, item), in the order of ``models``.
    """
    seen: dict[str, int] = {}
    named = []
    for item in _as_items(models):
        name = _base_name(item)
        count = seen[name] = seen.get(name, 0) + 1
        named.append((name if count == 1 else f"{name}_{count}", item))
    return named


def _as_estimator(item: Any) -> Any:
    """A member as an estimator: a backend name becomes ``LazyModel(name)``."""
    return lazy_model.LazyModel(item) if isinstance(item, str) else item


def _label(item: object) -> str:
    """A member's label in :attr:`LazyEnsembleModel.name_`."""
    estimator = _as_estimator(item)
    if isinstance(_model(estimator), base.BaseDensityRegressor):
        return estimator.name_
    return repr(item)


def _check_pooling(pooling: object) -> Pooling:
    """Validates ``pooling``."""
    if pooling == "geometric" or pooling == "linear" or pooling == "quantile":
        return pooling
    raise ValueError(f"pooling must be one of {POOLINGS}: {pooling=}")


def _check_options(pool_bins: object, chunk_size: object) -> None:
    """Validates ``pool_bins`` and ``chunk_size``."""
    if pool_bins is not None and (
        not _ensemble.is_integer(pool_bins) or pool_bins < 2
    ):
        raise ValueError(f"pool_bins must be None or an int >= 2: {pool_bins=}")
    _ensemble.check_chunk_size(chunk_size)


def _check_models(models: object) -> list[tuple[str, Member]]:
    """Validates ``models``; returns its items with their names.

    Raises:
        TypeError: If an item is neither a name, a density regressor nor a
            pipeline that ends in one.
        ValueError: If ``models`` is not a non-empty list.
        UnknownNameError: If ``models`` names an unknown backend.
    """
    if not isinstance(models, list | tuple) or not models:
        raise ValueError(
            "models must be a non-empty list of backend names, estimators "
            "or pipelines: "
            f"{models=}"
        )
    for item in models:
        if isinstance(item, str):
            if item not in registry.ESTIMATORS:
                raise _hub.unknown_name(
                    "backend",
                    item,
                    registry.list_estimators(),
                    argument="models",
                )
        elif not isinstance(_model(item), base.BaseDensityRegressor):
            raise TypeError(
                "models must hold backend names, lazy estimators or "
                "LazyPipelines that end in one, not "
                f"{type(item).__name__}: {item!r}"
            )
    return _named_items(models)


def _configure(
    item: Member, random_state: int | None, device: str, index: int
) -> Any:
    """An unfitted copy of a member, with the ensemble's shared settings.

    ``random_state`` and ``device`` replace the member's own only where the
    member's value equals its default, which is how a member that was not
    given one is told apart from one that was (``clone`` writes every
    default out, so whether it was passed explicitly cannot be known). In
    a pipeline, they go to its model only; each other step of a pipeline
    whose ``random_state`` equals its default gets a seed of its own, from
    the member's position and the step's.

    Args:
        item: A backend name, an estimator or a pipeline.
        random_state: The ensemble's seed.
        device: The ensemble's device.
        index: The member's position in the ensemble.

    Returns:
        A new, unfitted estimator or pipeline.
    """
    member = (
        lazy_model.LazyModel(item)
        if isinstance(item, str)
        else sklearn_base.clone(item)
    )
    model = _model(member)
    current = model.get_params(deep=False)
    defaults = _default_params(model)
    shared = dict(zip(_SHARED_PARAMS, (random_state, device), strict=True))
    updates = {
        name: value
        for name, value in shared.items()
        if name in current
        and name in defaults
        and _members.same_value(current[name], defaults[name])
    }
    model.set_params(**updates)
    if isinstance(member, pipeline.LazyPipeline) and random_state is not None:
        for position, (_, step) in enumerate(member.steps[:-1]):
            _members.seed_if_default(
                step, _members.member_seed(random_state, index, position)
            )
    return member


def _default_params(member: base.BaseDensityRegressor) -> dict[str, Any]:
    """The constructor defaults of a member's parameters."""
    if isinstance(member, lazy_model.LazyModel):
        return lazy_model.LazyModel(member.model).get_params()
    return {
        name: parameter.default
        for name, parameter in inspect.signature(
            type(member).__init__
        ).parameters.items()
        if parameter.default is not parameter.empty
    }


def _warn_if_small(n_rows: int, n_members: int) -> None:
    """Warns when a small context meets a pool of several members."""
    if n_members < 2 or n_rows >= SMALL_CONTEXT_ROWS:
        return
    _warnings.warn(
        f"The context has {n_rows:,} rows. On small contexts a pool "
        "can be dragged down by one weak member, and do no better than the "
        "best single model, or worse; 'Ensembles of models' in the "
        "documentation gives the measurements. Consider fewer members, or "
        "the best single model.",
        EnsembleSizeWarning,
    )


def _member_grid(member: base.BaseDensityRegressor) -> grid_lib.Grid:
    """A fitted member's native grid, or its default grid if it has none."""
    native = getattr(member, "native_grid_", None)
    return native if isinstance(native, grid_lib.Grid) else member.grid_


def _pool_grid(
    y_range: tuple[float, float],
    member_grids: Sequence[grid_lib.Grid],
    pool_bins: int | None,
) -> grid_lib.Grid:
    """The equal-bin grid the members are pooled on.

    It spans the training targets padded by :data:`POOL_PADDING` of their
    range on each side, cut to the union of the members' grids where that
    is narrower, since no member places mass beyond its own grid.

    Args:
        y_range: The training targets' minimum and maximum.
        member_grids: Each member's native (or default) grid.
        pool_bins: The number of bins, or ``None`` to choose it.

    Returns:
        A histogram-normalized grid of equal bins.
    """
    low, high = y_range
    pad = POOL_PADDING * (high - low)
    start, stop = low - pad, high + pad
    union_start = min(grid.y_min for grid in member_grids)
    union_stop = max(grid.y_max for grid in member_grids)
    if max(start, union_start) < min(stop, union_stop):
        start, stop = max(start, union_start), min(stop, union_stop)
    if pool_bins is None:
        width = min(_median_width(grid, start, stop) for grid in member_grids)
        n_bins = MAX_POOL_BINS
        if math.isfinite(width):
            n_bins = math.ceil((stop - start) / width)
        pool_bins = min(max(n_bins, MIN_POOL_BINS), MAX_POOL_BINS)
    return grid_lib.Grid.linear(
        start, stop, pool_bins, normalization="histogram"
    )


def _median_width(grid: grid_lib.Grid, start: float, stop: float) -> float:
    """The median width of a grid's bins that overlap [start, stop]."""
    edges = grid.edges
    inside = (edges[1:] > start) & (edges[:-1] < stop)
    if not inside.any():
        return math.inf
    return float(np.median(grid.widths[inside]))


def _pool(
    parts: Iterable[distributions.Distribution],
    weights: _typing.FloatArray,
    pooling: Pooling,
    grid: grid_lib.Grid,
) -> distributions.Distribution:
    """The members' distributions of the same rows, pooled.

    Args:
        parts: One distribution per member, all with the same n_rows rows,
            in member order.
        weights: The members' weights, shape (n_members,), summing to one.
        pooling: ``"geometric"``, ``"linear"`` or ``"quantile"``.
        grid: The pooling grid.

    Returns:
        For ``"linear"``, a
        :class:`~lazy.distributions.MixtureDistribution` of the members with
        positive weight (nested mixtures flattened); for ``"geometric"``, a
        :class:`~lazy.distributions.HistogramDistribution` on the pooling
        grid; for ``"quantile"``, a
        :class:`~lazy.distributions.QuantileDistribution` at
        :data:`QUANTILE_LEVELS`.
    """
    if pooling == "linear":
        kept_parts: list[distributions.Distribution] = []
        kept_weights: list[float] = []
        for part, weight in zip(parts, weights, strict=True):
            if weight > 0.0:
                kept_parts.append(part)
                kept_weights.append(float(weight))
        return distributions.MixtureDistribution(
            tuple(kept_parts), np.asarray(kept_weights, dtype=np.float64)
        )
    # Through map, which holds no member's distribution once its term is
    # made, where a generator expression would hold the last one.
    if pooling == "quantile":
        quantiles = functools.partial(_quantiles, grid=grid)
        locs = _pooled_sum(weights, map(quantiles, parts))
        return distributions.QuantileDistribution(QUANTILE_LEVELS, locs)
    edges = grid.edges
    floor = LOG_FLOOR / (grid.y_max - grid.y_min)
    log_density = functools.partial(_log_density, grid=grid, floor=floor)
    log_pool = _pooled_sum(weights, map(log_density, parts))
    log_pool -= np.max(log_pool, axis=1, keepdims=True)
    pooled = np.exp(log_pool, out=log_pool)
    pooled *= grid.widths
    return distributions.HistogramDistribution(edges, pooled)


def _member_class_spec(
    member: Any, default_ordered: bool
) -> tuple[npt.NDArray[Any], bool] | None:
    """A fitted member's ``(classes_, ordered_)``, if it exposes classes."""
    classes = getattr(
        member, "classes_", getattr(_model(member), "classes_", None)
    )
    if classes is None:
        return None
    ordered = bool(
        getattr(
            member,
            "ordered_",
            getattr(_model(member), "ordered_", default_ordered),
        )
    )
    return np.asarray(classes), ordered


def _check_class_order(
    member_classes: npt.NDArray[Any],
    member_ordered: bool,
    classes: npt.NDArray[Any],
    ordered: bool,
    *,
    member: str | None = None,
) -> bool:
    """Checks ``ordered`` and order match; returns True if already aligned."""
    who = "" if member is None else f" (member {member!r})"
    if member_ordered != ordered:
        raise ValueError(
            f"every member of a classifying pool must share ordered_{who}: "
            f"{(list(member_classes), member_ordered)} "
            f"!= {(list(classes), ordered)}"
        )
    if np.array_equal(member_classes, classes):
        return True
    if ordered:
        raise ValueError(
            "every member of an ordered classifying pool must share the same "
            f"declared class order{who}: "
            f"{list(member_classes)} != {list(classes)}"
        )
    return False


def _class_permutation(
    source_classes: npt.NDArray[Any],
    target_classes: npt.NDArray[Any],
    *,
    member: str | None = None,
) -> npt.NDArray[np.intp]:
    """Index permutation aligning ``source_classes`` to ``target_classes``."""
    source = pd.Index(source_classes, dtype=object)
    target = pd.Index(target_classes, dtype=object)
    perm = (
        source.get_indexer(target)
        if source.is_unique and target.is_unique and source.size == target.size
        else None
    )
    if perm is None or (perm < 0).any():
        who = "" if member is None else f" (member {member!r})"
        raise ValueError(
            f"every member of a classifying pool must share the same classes_"
            f"{who}: {list(source_classes)} != {list(target_classes)}"
        )
    return perm.astype(np.intp)


def _align_member_distribution(
    part: Any,
    classes: npt.NDArray[Any],
    ordered: bool,
    *,
    member: str | None = None,
) -> distributions.CategoricalDistribution:
    """Checks one member's class distribution and aligns it to ``classes``."""
    if not isinstance(part, distributions.CategoricalDistribution):
        who = "" if member is None else f" (member {member!r})"
        raise RuntimeError(
            "a classifying pool expected CategoricalDistribution from every "
            f"member{who}, got {type(part).__name__}"
        )
    if _check_class_order(
        part.classes, part.ordered, classes, ordered, member=member
    ):
        return part
    perm = _class_permutation(part.classes, classes, member=member)
    return distributions.CategoricalDistribution(
        part.probabilities[:, perm], classes, False
    )


def _checked_member_proba(
    part: Any,
    classes: npt.NDArray[Any],
    ordered: bool,
    *,
    member: str | None = None,
) -> _typing.FloatArray:
    """Checks and aligns one member's class distribution."""
    return _align_member_distribution(
        part, classes, ordered, member=member
    ).probabilities


def _pool_classes(
    parts: Iterable[Any],
    weights: _typing.FloatArray,
    pooling: Pooling,
    classes: npt.NDArray[Any],
    ordered: bool,
    *,
    names: Sequence[str] | None = None,
) -> _typing.FloatArray:
    """Pools members' class probabilities on the K-simplex.

    Args:
        parts: One :class:`~lazy.distributions.CategoricalDistribution` per
            member; nominal classes are aligned by label to ``classes``, while
            ordered classes must share the exact declared order of ``classes``.
        weights: Member weights, shape (n_members,), summing to one.
        pooling: ``"geometric"`` (normalized weighted log-pool, floored at
            ``LOG_FLOOR / n_classes``) or ``"linear"`` (weighted mixture).
        classes: The pool's ``classes_``.
        ordered: Whether the pool's classes are ordered.
        names: Optional member names, matching ``parts``, for error messages.

    Returns:
        Pooled probabilities, shape (n_rows, n_classes).
    """

    def checked_iter() -> Iterator[_typing.FloatArray]:
        if names is None:
            for part in parts:
                yield _checked_member_proba(part, classes, ordered)
        else:
            for name, part in zip(names, parts, strict=True):
                yield _checked_member_proba(part, classes, ordered, member=name)

    if pooling == "linear":
        return _pooled_sum(weights, checked_iter())
    floor = LOG_FLOOR / classes.size

    def log_probs() -> Iterator[_typing.FloatArray]:
        for proba in checked_iter():
            yield np.log(np.maximum(proba, floor))

    log_pool = _pooled_sum(weights, log_probs())
    log_pool -= np.max(log_pool, axis=1, keepdims=True)
    pooled = np.exp(log_pool, out=log_pool)
    return pooled / pooled.sum(axis=1, keepdims=True)


def _pooled_sum(
    weights: _typing.FloatArray, terms: Iterable[_typing.FloatArray]
) -> _typing.FloatArray:
    """``sum(weight * term)`` over the members, as Python's ``sum`` gives it.

    ``sum`` starts from 0, which turns a sum of only -0.0 into 0.0; adding
    0.0 at the end does the same, so the bits match.
    """
    total = _arrays.weighted_sum(weights, terms)
    total += 0.0
    return total


def _masses(
    part: distributions.Distribution, edges: _typing.FloatArray
) -> _typing.FloatArray:
    """A member's masses in the pooling grid's bins, shape (n_rows, n_bins).

    A histogram on the pooling grid's own edges gives its renormalized
    masses directly, without the CDF's cumulative sums, which lose a small
    bin's precision.
    """
    if isinstance(part, distributions.HistogramDistribution) and np.array_equal(
        part.bins, edges
    ):
        return part.probabilities
    return part.histogramize(edges).masses


def _log_density(
    part: distributions.Distribution, grid: grid_lib.Grid, floor: float
) -> _typing.FloatArray:
    """A member's log density on the pooling grid, floored at ``floor``."""
    density = _masses(part, grid.edges) / grid.widths
    density += floor
    return np.log(density, out=density)


def _mixture_edge_count(part: distributions.MixtureDistribution) -> int:
    """Total knot count across a mixture's components without calling bins."""
    total = 0
    for component in part.components:
        if isinstance(component, distributions.HistogramDistribution):
            total += component.bins.size
        elif isinstance(component, distributions.QuantileDistribution):
            total += component.quants.size + 2
    return total


def _quantiles(
    part: distributions.Distribution, grid: grid_lib.Grid
) -> _typing.FloatArray:
    """A member's quantiles at :data:`QUANTILE_LEVELS`, shape (n_rows, k).

    Each is clipped to the pooling grid, where the levels 0 and 1 (the ends
    of a member's support, which reach far into the tails for a bar
    distribution) would otherwise stretch the pool's outermost thousandths
    across the whole range of the buckets. Exact within the grid, except for
    a mixture whose components' edges number more than
    ``_EXACT_PPF_MAX_EDGES`` (bagged buckets, each bag placing its own),
    which is read on the pooling grid's edges and its own outermost two.
    """
    if isinstance(part, distributions.MixtureDistribution):
        if all(
            isinstance(c, distributions.HistogramDistribution)
            for c in part.components
        ):
            if part.bins.size > _EXACT_PPF_MAX_EDGES:
                bins = part.bins
                edges = np.unique(np.concatenate([bins[[0, -1]], grid.edges]))
                part = part.histogramize(edges)
        elif _mixture_edge_count(part) > _EXACT_PPF_MAX_EDGES:
            lows: list[float] = []
            highs: list[float] = []
            for component in part.components:
                if isinstance(component, distributions.HistogramDistribution):
                    lows.append(float(component.bins[0]))
                    highs.append(float(component.bins[-1]))
                elif isinstance(component, distributions.QuantileDistribution):
                    _, q_knots = distributions._knots(  # noqa: SLF001 - same package.
                        component.quants, component.locs
                    )
                    lows.append(float(q_knots.min()))
                    highs.append(float(q_knots.max()))
            edges = np.unique(
                np.concatenate([[min(lows), max(highs)], grid.edges])
            )
            part = part.histogramize(edges)
    return np.clip(part.ppf(QUANTILE_LEVELS), grid.y_min, grid.y_max)
