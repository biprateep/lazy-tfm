# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Target distributions from the weights TabPOINT gives the context rows.

TabPOINT (RGK Lab, University of Toronto) is an in-context tabular foundation
model that predicts with weights: for each query row, the network gives every
context row a weight, and the prediction is the weighted mean of the context's
targets. Upstream turns the same weights into 999 quantiles, by the one of its
ten rules that fits the context best, and :class:`TabPOINTQuantile` returns
those, as a :class:`~lazy.distributions.QuantileDistribution`. One set of
weights serves regression and classification.

The code is not on PyPI. lazy finds or downloads it at a pinned commit
(:mod:`lazy.models._tabpoint_source`), and runs upstream's network on the
members that lazy plans (:mod:`lazy.models._tabpoint_engine`). The weights are
gated: their authors grant access on Hugging Face, by hand.

The uniform features map onto upstream's recipe: ``transforms="auto"`` cycles
the members through upstream's transforms, ``outlier_threshold`` is its soft
clip, ``class_shuffle`` its random order of the classes and
``mixed_precision`` the bfloat16 pass it runs on a GPU. Of the uniform
transforms only ``none`` is upstream's own; lazy applies the others.

What upstream always does to the features, under any ``transforms``: every
column is z-scored on the context and clipped at 100 standard deviations, and
each member but the first flips the sign of each numerical column with
probability one half. Every other member also reads minus the target. A missing
value stays missing up to the network, which embeds it.

The categorical columns (``categorical_features``) reach the network as codes
that it is told are categories, in the order of ``categories_`` for the first
member and in a random one for every other. A category that the context lacks
is missing. A column of more than 50 categories in the context gains a
numerical column of the log count of each row's category there.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import pathlib
from typing import Any

import numpy as np
import pandas as pd

from lazy import _typing
from lazy import distributions
from lazy import grid as grid_lib
from lazy.models import _ensemble
from lazy.models import _members
from lazy.models import _progress
from lazy.models import _quantile_head
from lazy.models import _tabpoint_engine
from lazy.models import _tabpoint_source

__all__ = ["TabPOINTQuantile"]

_MAX_REGRESSION_ROWS = 10_000
"""The most context rows of a member in a regression, as upstream allows: the
fit holds a weight for every pair of them.
"""

_N_QUANTILES = 999
"""The quantiles upstream computes per row."""

_RECIPES: dict[str, dict[str, Any]] = {
    "v1": {
        # The members' transforms, in turn.
        "transforms": ("identity", "power", "robust", "rank"),
        # The soft clip after the transform, in standard deviations.
        "outlier_threshold": 4.0,
        # How many blocks the network applies.
        "depth": 48,
    },
}
"""Upstream's settings that lazy hands it, by version, read from
``tabpoint._impl`` at the commit of
:data:`lazy.models._tabpoint_source.SOURCE`. The rest are constants of the code
at that commit, or of the engine where it replaces that code.
"""


class TabPOINTQuantile(
    _quantile_head.QuantileHead, _ensemble.ContextEnsembleEstimator
):
    """Target distributions from the weights TabPOINT gives the context rows.

    The parameters every backend shares mean what :doc:`/guide/interface`
    states; each entry below adds only what differs on TabPOINT.

    Args:
        version: Which weights to load. ``"v1"`` is lazy's name for the one
            released set, which upstream does not number.
        n_estimators: Ensemble members, upstream's views. It runs 8 too, or
            4 on a large table.
        transforms: Per-member feature transforms. ``"auto"`` is upstream's
            recipe with its 4-sigma clip: none, a power transform, a robust
            scaling and a rank transform to a normal distribution, in turn.
            Only ``none`` is upstream's own; lazy applies every other name,
            and upstream then runs with no transform of its own. The random
            signs of the columns and of the target stay under any
            ``transforms``.
        feature_shuffle: The network treats every order of the columns alike,
            so this changes only which random signs a column draws, for a
            member that runs on its own (bagged, or with ``max_features``).
        bag_size: Context rows per member. Scaffolded: each bag runs as an
            ensemble of one, with its preprocessing, target standardization
            and choice of the quantiles made on the bag. In a regression a
            member reads at most 10,000 rows, so a larger context needs
            ``bag_size=10_000`` or less.
        kv_cache: Accepted for the uniform interface; the network has no
            key/value caches, so ``kv_cache_`` is False.
        y_grid: Default output grid; the native grid has 1,500 equal bins
            across the training targets' range, extended by a quarter of
            that range on each side. The distribution can put probability on
            single values, the context's own targets, so its density on a
            fine grid can be a row of spikes.
        device: Where to run: a CUDA GPU or a CPU. On MPS, ``"auto"`` runs
            on the CPU with a warning and ``"mps"`` raises ValueError.
        random_state: The ensemble's seed. A group of members draws its
            signs, class orders and category orders from upstream's
            generators, seeded by its first member,
            ``SeedSequence([random_state, i])``.
        chunk_size: Query rows per pass. Each pass runs the context again, so
            a larger ``chunk_size`` is faster. In a regression a pass holds
            four bytes of host memory per query, context row and member.
        softmax_temperature: Only ``"auto"``: the weights are the output, so
            any other value raises ValueError. Recorded in ``provenance_`` as
            None.
        mixed_precision: On CUDA, the network in bfloat16, as upstream runs
            it.
        outlier_threshold: Upstream's soft clip of each member's transformed
            columns. ``"auto"`` is 4.0 under ``transforms="auto"``.
        progress: A progress bar over the query rows.
        verbose: Print log messages to stdout.
        task: ``"auto"``, ``"regression"`` or ``"classification"``.
        class_shuffle: Whether each member but the first numbers the classes
            in a random order of its own.
        class_prior: Target class prior for classifiers: ``"context"`` (the
            default), ``"uniform"``, a mapping ``{label: weight}``, or a
            sequence of weights matching ``classes_``.
        class_extension: How a target of more than 10 classes is classified.
            ``"auto"`` runs upstream's error-correcting output codes and
            ``"ecoc"`` lazy's.

    Attributes:
        grid_: The resolved default output grid.
        native_grid_: The native grid, histogram-normalized: 1,500 bins over
            the training targets' range (all of them, bagged or not) padded
            by a quarter of it on each side; for a constant target, the
            three bins that ``ContextEnsembleEstimator`` gives it.
        checkpoint_: The folder of the pinned checkpoint, a
            :class:`pathlib.Path`.
        provenance_: Which weights, code and ensemble answered, as a dict.
        handles_: Per member group, its context and how the weights turn into
            quantiles there.
        n_quantiles_: How many quantiles there are per row.
        n_context_: Context rows ``fit`` was given.

    Examples:
        >>> est = TabPOINTQuantile(n_estimators=4)
        >>> est.version, est.n_estimators
        ('v1', 4)
    """

    backend = "tabpoint"
    display_name = "TabPOINT"
    method_note = (
        "Quantiles of the context's targets, weighted by TabPOINT's attention "
        "to them and calibrated on the context."
    )
    extra = "tabpoint"
    pinned_source = _tabpoint_source.SOURCE
    native_output = "quantiles"
    # Upstream's power, robust and rank transforms are fitted on z-scored and
    # clipped columns and are not the uniform transforms of those names; lazy
    # applies those names itself.
    native_transforms = {"none": "identity"}
    supports_native_bagging = False
    member_combination = "quantile_average"
    # A group's members are combined before they become quantiles.
    members_pool_as_groups = False
    kv_cache_modes = (True, False)
    has_softmax = False
    native_outlier_clipping = True
    native_categorical = True
    mixed_precision_dtype = "bfloat16"
    recommended_max_context = 100_000
    context_limit_note = (
        "reads contexts of up to {limit:,} rows at once, and its own package "
        "splits a larger one"
    )
    recipes = _RECIPES
    # Beyond 10 classes, upstream runs error-correcting codes.
    max_classes = dict.fromkeys(_RECIPES, 10)
    many_classes = dict.fromkeys(_RECIPES, "ecoc")
    outlier_threshold_key = "outlier_threshold"

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        version: str = "v1",
        n_estimators: int = 8,
        transforms: str | tuple[str, ...] = "auto",
        feature_shuffle: bool = True,
        max_features: int | float | None = None,
        bag_size: int | float | None = None,
        kv_cache: bool = True,
        y_grid: grid_lib.GridLike = None,
        categorical_features: Any = "from_dtype",
        device: str = "auto",
        random_state: int | None = 0,
        chunk_size: int = 8_192,
        softmax_temperature: float | str = "auto",
        mixed_precision: bool = True,
        outlier_threshold: float | str | None = "auto",
        progress: _progress.Progress = "auto",
        verbose: bool = False,
        task: str = "auto",
        class_shuffle: bool = True,
        class_prior: Any = "context",
        class_extension: str = "auto",
    ):
        self.version = version
        self.n_estimators = n_estimators
        self.transforms = transforms
        self.feature_shuffle = feature_shuffle
        self.max_features = max_features
        self.bag_size = bag_size
        self.kv_cache = kv_cache
        self.y_grid = y_grid
        self.categorical_features = categorical_features
        self.device = device
        self.random_state = random_state
        self.chunk_size = chunk_size
        self.softmax_temperature = softmax_temperature
        self.mixed_precision = mixed_precision
        self.outlier_threshold = outlier_threshold
        self.progress = progress
        self.verbose = verbose
        self.task = task
        self.class_shuffle = class_shuffle
        self.class_prior = class_prior
        self.class_extension = class_extension

    def _device_problem(self, device: str) -> str | None:
        if device == "mps":
            return (
                "upstream's preprocessing computes in float64, which MPS lacks"
            )
        return None

    def _before_fit(self, X: pd.DataFrame, y: _typing.FloatArray) -> None:
        super()._before_fit(X, y)
        rows = _members.resolve_count(self.bag_size, len(y), "bag_size")
        # A constant target runs no network.
        if rows > _MAX_REGRESSION_ROWS and y.min() < y.max():
            needed = -(-len(y) // _MAX_REGRESSION_ROWS)
            raise ValueError(
                f"TabPOINT predicts distributions from at most "
                f"{_MAX_REGRESSION_ROWS:,} context rows per member, and each "
                f"would read {rows:,}: pass "
                f"bag_size={_MAX_REGRESSION_ROWS:_} with n_estimators >= "
                f"{needed} so the members together cover the context"
            )

    def _after_fit(self) -> None:
        if not self._classifies():
            self.n_quantiles_ = _N_QUANTILES

    def _fit_group(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray,
        group: _members.MemberGroup,
    ) -> _TabPOINTGroup:
        # Each group is standardized on its own rows, a bagged member on its
        # bag.
        offset, scale = _quantile_head.target_scaling(y)
        context = self._context(X, (y - offset) / scale, None, group)
        return _TabPOINTGroup(
            context=context,
            calibration=self._network().calibrate(context),
            offset=offset,
            scale=scale,
        )

    def _fit_class_group(
        self,
        X: _typing.FloatArray,
        y: _typing.IntArray,
        group: _members.MemberGroup,
    ) -> _TabPOINTGroup:
        present, codes = np.unique(y, return_inverse=True)
        return _TabPOINTGroup(
            context=self._context(X, codes, len(present), group),
            present=present,
        )

    def _context(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray | _typing.IntArray,
        n_classes: int | None,
        group: _members.MemberGroup,
    ) -> _tabpoint_engine.Context:
        """A group's context and members, as the engine takes them.

        Args:
            X: The group's features, shape (n_rows, n_view_columns).
            y: Its standardized targets, or the codes 0, 1, ... of its
                classes, shape (n_rows,).
            n_classes: How many classes it holds, or None in a regression.
            group: The members.

        Returns:
            The context.
        """
        # The network has no key/value caches.
        self.kv_cache_ = False
        cycle = self._pinned_recipe(self.version)["transforms"]
        views = tuple(member.index for member in group.members)
        return _tabpoint_engine.Context(
            X=X,
            y=y,
            n_classes=n_classes,
            categorical=self._categorical_columns(group),
            views=views,
            transforms=group.native_transforms
            or tuple(cycle[view % len(cycle)] for view in views),
            outlier_threshold=self.outlier_threshold_,
            class_shuffle=self.class_shuffle,
            seed=group.seed,
        )

    def _predict_group(
        self, handle: _TabPOINTGroup, X: _typing.FloatArray
    ) -> distributions.QuantileDistribution:
        assert handle.calibration is not None
        quantiles = self._network().quantiles(
            handle.context, handle.calibration, X
        )
        return distributions.QuantileDistribution(
            _quantile_head.quantile_levels(self.n_quantiles_),
            quantiles * handle.scale + handle.offset,
        )

    def _predict_class_group(
        self, handle: _TabPOINTGroup, X: _typing.FloatArray
    ) -> _typing.FloatArray:
        full = np.full((len(X), self._group_n_classes()), -np.inf)
        full[:, handle.present] = self._network().log_probabilities(
            handle.context, X
        )
        return full

    def _network_loader(self) -> tuple[str, Callable[..., Any]]:
        """The network's precision and its loader."""
        precision = (
            self.mixed_precision_dtype if self.mixed_precision_ else "float32"
        )
        return precision, _tabpoint_engine.Engine

    def _read_network(
        self, load: Callable[..., Any], checkpoint: pathlib.Path
    ) -> _tabpoint_engine.Engine:
        self._log(f"loading TabPOINT network from {checkpoint}")
        return load(
            checkpoint,
            self.device_,
            mixed_precision=self.mixed_precision_,
            depth=self._pinned_recipe(self.version)["depth"],
        )

    def _recipe(self) -> dict[str, Any]:
        extra = (
            {"ecoc": self._uses_upstream_extension()}
            if self._classifies()
            else {}
        )
        return {
            **super()._recipe(),
            "tabpoint": {
                **extra,
                "depth": self._pinned_recipe(self.version)["depth"],
                "groups": [handle.provenance() for handle in self.handles_],
            },
        }


@dataclasses.dataclass(frozen=True, kw_only=True)
class _TabPOINTGroup:
    """One member group's context, and what was fitted on it.

    Attributes:
        context: What the members read.
        calibration: How the weights turn into quantiles; None when
            classifying.
        offset: The mean the group's targets were standardized by.
        scale: Their standard deviation, or 1 for a constant target.
        present: The classes among the group's rows, in the order of the
            engine's answers, shape (n_present,); None in a regression.
    """

    context: _tabpoint_engine.Context
    calibration: _tabpoint_engine.Calibration | None = None
    offset: float = 0.0
    scale: float = 1.0
    present: _typing.IntArray | None = None

    def provenance(self) -> dict[str, Any]:
        """What ran, for ``provenance_``."""
        ran: dict[str, Any] = {
            "seed": int(self.context.seed),
            "members": len(self.context.views),
            "transforms": list(self.context.transforms),
        }
        if self.calibration is not None:
            ran["shape"] = self.calibration.shape
            ran["scale"] = float(self.calibration.scale)
        return ran
