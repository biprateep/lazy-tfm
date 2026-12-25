# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Target distributions from EXAONE Tabular's quantile regression head.

EXAONE Tabular 1.5 (LG AI Research) is an in-context tabular foundation model
whose regressor predicts 999 quantiles of the target per query row, at the
levels 0.001 to 0.999. Upstream's ``predict`` returns their mean alone;
:class:`EXAONEQuantile` returns the quantiles, as a
:class:`~lazy.distributions.QuantileDistribution`. The model comes with two
sets of weights, which are this backend's versions: those of upstream's Base
preset and those of its Fast preset.

The code is not on PyPI. lazy finds or downloads it at a pinned commit
(:mod:`lazy.models._exaone_source`), and runs upstream's preprocessing and
network on the members that lazy plans (:mod:`lazy.models._exaone_engine`).

The uniform features map onto upstream's recipe: ``transforms="auto"`` cycles
the members through upstream's transforms, ``feature_shuffle`` is its
Latin-square column shuffle, ``outlier_threshold`` its soft clip, ``kv_cache``
its cache of the context and ``mixed_precision`` the float16 pass it runs by
default. Of the uniform transforms only ``none`` is upstream's own; lazy
applies the others.

What upstream always does to the features, under any ``transforms``: columns
constant in the context are dropped, every column is z-scored on the context
and clipped at 100 standard deviations, each member flips the sign of each
numerical column with probability one half, and it keeps at most 500. The
target is z-scored and its sign flipped at random per member, and the answers
are mapped back. A missing value stays missing up to the network, which embeds
it.

The categorical columns (``categorical_features``) reach upstream as its own
integer codes, in the order of ``categories_``, with -1 for a missing
category or one that the context lacks. A column of more than 50 categories in
the context gains a numerical column of the log count of each row's category
there.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import pathlib
from typing import Any

import numpy as np

from lazy import _typing
from lazy import _warnings
from lazy import distributions
from lazy import grid as grid_lib
from lazy.models import _device
from lazy.models import _ensemble
from lazy.models import _exaone_engine
from lazy.models import _exaone_source
from lazy.models import _hub
from lazy.models import _members
from lazy.models import _progress
from lazy.models import _quantile_head

__all__ = ["EXAONEQuantile"]

_CACHE_MEMORY_FRACTION = 0.8
"""The largest share of the free host memory that the key/value caches may take,
as upstream allows.
"""

_N_QUANTILES = 999
"""The quantiles the regression head returns per row, for both versions."""

_PINNED_RECIPE: dict[str, Any] = {
    # The soft clip after the transform, in standard deviations.
    "outlier_threshold": 4.0,
    # A member of a wider table draws its columns.
    "max_columns": 500,
}

_RECIPES: dict[str, dict[str, Any]] = {
    # The Base preset's 1:1:2 mix of transforms.
    "v1.5": {
        "transforms": ("power", "identity", "robust", "robust"),
        **_PINNED_RECIPE,
    },
    # The Fast preset's one transform.
    "v1.5-fast": {"transforms": ("robust",), **_PINNED_RECIPE},
}
"""Upstream's settings that lazy hands it, by version, read from
``exaonetabular._estimator`` at the commit of
:data:`lazy.models._exaone_source.SOURCE`. The rest are constants of the code at
that commit.
"""


class EXAONEQuantile(
    _quantile_head.QuantileHead, _ensemble.ContextEnsembleEstimator
):
    """Target distributions from the quantiles EXAONE Tabular predicts.

    The parameters every backend shares mean what :doc:`/guide/interface`
    states; each entry below adds only what differs on EXAONE Tabular.

    Args:
        version: Which weights to load: ``"v1.5"``, which upstream runs as
            its Base preset, or ``"v1.5-fast"``, a network of the same size
            trained for its Fast preset.
        n_estimators: Ensemble members. Upstream runs 32 with ``"v1.5"`` and
            one with ``"v1.5-fast"``.
        transforms: Per-member feature transforms. ``"auto"`` is upstream's
            recipe with its 4-sigma clip: with ``"v1.5"``, a power
            transform, none, and twice a robust scaling, in turn; with
            ``"v1.5-fast"``, the robust scaling alone. Only ``none`` is
            upstream's own; lazy applies every other name, and upstream then
            runs with no transform of its own. The random sign flips of the
            columns and of the target stay under any ``transforms``.
        feature_shuffle: Upstream's Latin-square shuffle, also for a member
            that runs on its own, bagged or with a subset of the columns
            (``max_features``).
        bag_size: Context rows per member. Scaffolded: each bag runs as an
            ensemble of one, with its preprocessing and target
            standardization fitted on the bag.
        kv_cache: Run the context through the network once, at fit, and let
            each chunk of queries attend to the result. The caches stay in
            host memory. With 1,000 context rows they take 0.12 MB per row
            and member for 12 columns and 0.9 MB for 500, twice that in
            float32, and recording them needs two to three times their size.
            Unless that is at most 0.8 of the memory that is free at fit, no
            member is cached and the model warns.
        y_grid: Default output grid; the native grid has 1,500 equal bins
            across the training targets' range, extended by a quarter of
            that range on each side. Tabulating a row that puts more than 1%
            of its probability outside the native grid warns.
        device: Where to run: a CUDA GPU or a CPU. Upstream supports CUDA
            alone; lazy runs the same network on a CPU, which is slow. On
            MPS, ``"auto"`` runs on the CPU with a warning and ``"mps"``
            raises ValueError.
        random_state: The ensemble's seed. A group of members runs on a
            CPU ``torch.Generator`` seeded by its first member,
            ``SeedSequence([random_state, i])``, which draws the members'
            column shuffles and sign flips, so a fit draws them the same on
            every device.
        chunk_size: Query rows per call of upstream, which chunks them again
            by the GPU's memory.
        softmax_temperature: Only ``"auto"``: the quantile head has no
            softmax, so any other value raises ValueError. Recorded in
            ``provenance_`` as None.
        mixed_precision: On CUDA, the network in float16, as upstream runs
            it. That needs FlashAttention; a GPU without it runs in float32,
            with a warning.
        outlier_threshold: Upstream's soft clip of each member's transformed
            columns. ``"auto"`` is 4.0 under ``transforms="auto"``.
        progress: A progress bar over the query rows.
        verbose: Print log messages to stdout.
        task: ``"auto"``, ``"regression"`` or ``"classification"``.
        class_shuffle: Whether each member numbers the classes in an order
            of its own, a cyclic shift.
        class_prior: Target class prior for classifiers: ``"context"`` (the
            default), ``"uniform"``, a mapping ``{label: weight}``, or a
            sequence of weights matching ``classes_``.

    Attributes:
        grid_: The resolved default output grid.
        native_grid_: The native grid, histogram-normalized: 1,500 bins over
            the training targets' range (all of them, bagged or not) padded
            by a quarter of it on each side; for a constant target, the
            three bins that ``ContextEnsembleEstimator`` gives it.
        checkpoint_: The pinned checkpoint file, a :class:`pathlib.Path`.
        provenance_: Which weights, code and ensemble answered, as a dict.
        handles_: Per member group, its context and what is fitted on it.
        n_quantiles_: How many quantiles the backbone returns per row.
        n_context_: Context rows ``fit`` was given.

    Examples:
        >>> est = EXAONEQuantile(version="v1.5-fast", n_estimators=16)
        >>> est.version, est.n_estimators
        ('v1.5-fast', 16)
    """

    backend = "exaone"
    display_name = "EXAONE Tabular"
    method_note = (
        "Quantiles of EXAONE Tabular's regression head, averaged across "
        "members."
    )
    extra = "exaone"
    pinned_source = _exaone_source.SOURCE
    native_output = "quantiles"
    # Upstream's power and robust transforms are fitted on z-scored and
    # clipped columns and are not the uniform transforms of those names;
    # lazy applies those names itself.
    native_transforms = {"none": "identity"}
    # None: the recipe depends on the version, so _member_transforms picks
    # each auto member's transform by its index.
    auto_tokens = None
    supports_native_bagging = False
    member_combination = "quantile_average"
    kv_cache_modes = (True, False)
    # Float rounding: the cached rows batch differently. On an Arm and an AMD
    # CPU the checks' densities agree to 1e-5; on Intel Xeon and Windows
    # runners up to 11 of 8,000 differed, by at most 6.1e-5 relatively and
    # 3.3e-5 of the peak.
    kv_cache_rtol = 1e-4
    has_softmax = False
    native_outlier_clipping = True
    native_categorical = True
    # Upstream shuffles the columns it derives, a category's counts among
    # them, so a member that runs on its own shuffles there too.
    native_feature_shuffle = True
    recommended_max_context = 100_000
    context_limit_note = (
        "was released for contexts of up to {limit:,} rows, to which its own "
        "package cuts a larger one"
    )
    # Upstream's network runs outside autograd.
    differentiable_versions = ()
    recipes = _RECIPES
    # Beyond 10 classes, upstream runs error-correcting codes.
    max_classes = dict.fromkeys(_RECIPES, 10)
    many_classes = dict.fromkeys(_RECIPES, "ecoc")
    outlier_threshold_key = "outlier_threshold"

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        version: str = "v1.5",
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

    def _checkpoint_spec(self) -> _hub.Checkpoint:
        # The classifier's weights are a file of its own per version.
        if self._classifies():
            return _hub.get_checkpoint(
                self.backend or "", f"{self.version}:classifier"
            )
        return super()._checkpoint_spec()

    def _device_problem(self, device: str) -> str | None:
        if device == "mps":
            return (
                "upstream's network computes in float64 in places, which "
                "MPS lacks"
            )
        return None

    def _resolve_device(self) -> bool:
        fell_back = super()._resolve_device()
        if self.mixed_precision_ and not _device.has_flash_attention(
            self.device_
        ):
            _warnings.warn(
                f"{self.display_name} runs in float16 only with "
                "FlashAttention, which this GPU lacks, so it runs in "
                "float32, which is slower. Pass mixed_precision=False to do "
                "so without this warning.",
                _ensemble.PerformanceWarning,
            )
            self.mixed_precision_ = False
        return fell_back

    @_ensemble.own_precision()
    def _fit_classes(self, X: Any, y: _typing.IntArray) -> None:
        super()._fit_classes(X, y)
        if self.n_classes_ > 1:
            self._after_fit()

    def _after_fit(self) -> None:
        if not self._classifies():
            self.n_quantiles_ = _N_QUANTILES
        if self.kv_cache_:
            self._record_caches()

    def _fit_group(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray,
        group: _members.MemberGroup,
    ) -> _EXAONEGroup:
        # Each group is standardized on its own rows, a bagged member on its
        # bag.
        offset, scale = _quantile_head.target_scaling(y)
        context = self._context(X, (y - offset) / scale, group)
        return _EXAONEGroup(
            context=context,
            fitted=self._network().fit(context),
            offset=offset,
            scale=scale,
        )

    def _fit_class_group(
        self,
        X: _typing.FloatArray,
        y: _typing.IntArray,
        group: _members.MemberGroup,
    ) -> _EXAONEGroup:
        present, codes = np.unique(y, return_inverse=True)
        if present.size == 1:
            return _EXAONEGroup(present=present)
        context = self._context(X, codes, group)
        return _EXAONEGroup(
            context=context,
            fitted=self._network().fit(context),
            present=present,
        )

    def _context(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray | _typing.IntArray,
        group: _members.MemberGroup,
    ) -> _exaone_engine.Context:
        """A group's context and members, as the engine takes them.

        Args:
            X: The group's features, shape (n_rows, n_view_columns).
            y: Its standardized targets, or the codes 0, 1, ... of its
                classes, shape (n_rows,).
            group: The members.

        Returns:
            The context.
        """
        recipe = self._pinned_recipe(self.version)
        cycle = recipe["transforms"]
        return _exaone_engine.Context(
            X=X,
            y=y,
            classifies=self._classifies(),
            categorical=self._categorical_columns(group),
            transforms=group.native_transforms
            or tuple(cycle[m.index % len(cycle)] for m in group.members),
            outlier_threshold=self.outlier_threshold_,
            max_columns=recipe["max_columns"],
            feature_shuffle=group.feature_shuffle,
            class_shuffle=self.class_shuffle,
            seed=group.seed,
        )

    def _predict_group(
        self, handle: _EXAONEGroup, X: _typing.FloatArray
    ) -> distributions.QuantileDistribution:
        quantiles = self._network().predict(handle.fitted, X)
        return distributions.QuantileDistribution(
            _quantile_head.quantile_levels(self.n_quantiles_),
            quantiles * handle.scale + handle.offset,
        )

    def _predict_class_group(
        self, handle: _EXAONEGroup, X: _typing.FloatArray
    ) -> _typing.FloatArray:
        full = np.full((len(X), self._group_n_classes()), -np.inf)
        full[:, handle.present] = (
            0.0
            if handle.context is None
            else self._network().predict(handle.fitted, X)
        )
        return full

    # -- the network and its caches ------------------------------------------

    def _network_loader(self) -> tuple[str, Callable[..., Any]]:
        """The network's precision and task, and its loader."""
        task = ":classification" if self._classifies() else ""
        return self._precision() + task, _exaone_engine.Engine

    def _precision(self) -> str:
        """The type the network computes in."""
        if self.mixed_precision_:
            return self.mixed_precision_dtype
        return "float32"

    def _read_network(
        self, load: Callable[..., Any], checkpoint: pathlib.Path
    ) -> _exaone_engine.Engine:
        self._log(f"loading EXAONE Tabular network from {checkpoint}")
        return load(
            checkpoint,
            self.device_,
            classifies=self._classifies(),
            mixed_precision=self.mixed_precision_,
        )

    def _record_caches(self) -> None:
        """Records every group's key/value caches if all of them fit.

        The caches may take a share of the host memory that is free before
        the first of them.
        """
        engine = self._network()
        fitted = [h.fitted for h in self.handles_ if h.fitted is not None]
        needed = sum(map(engine.cache_bytes, fitted))
        free = engine.free_bytes()
        if needed > _CACHE_MEMORY_FRACTION * free:
            self._go_uncached(
                f"the caches need {needed / 1e9:.1f} GB and the process had "
                f"{free / 1e9:.1f} GB of host memory available"
            )
            return
        for state in fitted:
            engine.record(state)

    def _pickled_handle(self, handle: _EXAONEGroup) -> _EXAONEGroup:
        """A group's context, without what upstream fitted on it."""
        return dataclasses.replace(handle, fitted=None)

    def _rebuild_caches(self) -> None:
        """Fits every group on its context again, and records its caches."""
        engine = self._network()
        for handle in self.handles_:
            if handle.context is not None:
                handle.fitted = engine.fit(handle.context)
        if self.kv_cache_:
            self._record_caches()

    def _recipe(self) -> dict[str, Any]:
        extra = (
            {
                "ecoc": (
                    self.n_classes_ > self.max_classes[self.version]
                    and not self._uses_lazy_ecoc()
                )
            }
            if self._classifies()
            else {}
        )
        return {
            **super()._recipe(),
            "exaone": {
                "precision": self._precision(),
                **extra,
                "groups": [handle.provenance() for handle in self.handles_],
            },
        }

    def _relocated_provenance(self) -> dict[str, Any]:
        return {
            "exaone": {
                **self.provenance_["exaone"],
                "precision": self._precision(),
            }
        }


@dataclasses.dataclass(kw_only=True)
class _EXAONEGroup:
    """One member group's context, and what upstream fitted on it.

    Attributes:
        context: What the members read, or None for a context of one class,
            which needs no network.
        fitted: The state of :class:`lazy.models._exaone_engine.Engine`
            fitted on the context, with its key/value caches if they are
            on. A pickle leaves it out, and the first prediction fits it
            again.
        offset: The mean the group's targets were standardized by.
        scale: Their standard deviation, or 1 for a constant target.
        present: The classes among the group's rows, in the order of the
            network's logits, shape (n_present,); None in a regression.
    """

    context: _exaone_engine.Context | None = None
    fitted: Any = None
    offset: float = 0.0
    scale: float = 1.0
    present: _typing.IntArray | None = None

    def provenance(self) -> dict[str, Any]:
        """What ran, for ``provenance_``."""
        if self.context is None:
            return {"members": 0}
        return {
            "seed": int(self.context.seed),
            "members": len(self.context.transforms),
            "transforms": list(self.context.transforms),
        }
