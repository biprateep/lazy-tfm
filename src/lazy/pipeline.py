# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""A scikit-learn pipeline that keeps a model's density methods.

:class:`sklearn.pipeline.Pipeline` chains transformers before an estimator.
It has none of a model's methods beyond ``predict``, ``predict_proba`` and
``score``, takes their ``method`` and ``y_grid`` by name only, and its
``score`` drops ``y_grid``. :class:`LazyPipeline` defines every prediction
method of :class:`~lazy.base.BaseDensityRegressor` with the model's own
signature, so that a model behind preprocessing steps answers as it does
alone::

    model = lazy.make_pipeline(preprocessing.StandardScaler(), LazyModel())
    model.fit(X_train, y_train)

    lo, med, hi = model.predict_quantiles(X_test, [0.16, 0.5, 0.84]).T
    model.score(X_test, y_test, grid)

Each of these methods transforms ``X`` with every step but the last and
calls the last step, the model, on the result. Everything else is
scikit-learn's: ``clone``, ``get_params``, ``set_params``, slicing, caching
with ``memory``, and the ``<step>__<parameter>`` names a search uses.

``fit`` adds one thing to scikit-learn's. A step that must train through
the model after it, which a scikit-learn step never sees, declares
``trains_through_model`` and implements ``_fit_through(X, y, later, model,
params_for)``, where ``later`` holds ``(name, step)`` pairs, ``model`` is
``(name, estimator)``, and ``params_for(name, rows)`` returns fit parameters
sliced to ``rows``. The hook returns its table of every row of ``X`` and may
set ``context_rows_``, the positions of the rows that the model may read as
its context. :meth:`LazyPipeline.fit` fits the steps, calls the hook on the
context as the step takes it, then fits the later steps again and the model
on what the trained step gives of those rows. Unless ``fit`` routes parameters
to the model, the model is fitted only then, not also before the training.
The adaptive reducer of :class:`~lazy.encoders.Tabularizer` is such a
step.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import inspect
from typing import Any, Literal, overload
import warnings

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import base as sklearn_base
from sklearn import pipeline as sklearn_pipeline
from sklearn import utils as sklearn_utils
from sklearn.utils import metadata_routing
from sklearn.utils import metaestimators
from sklearn.utils import validation

from lazy import _inputs
from lazy import _typing
from lazy import _unseen
from lazy import _warnings
from lazy import base
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics as metrics_lib

__all__ = ["LazyPipeline", "make_pipeline"]

# The methods of a pipeline that predict; LazyPipeline routes no metadata
# through them.
_PREDICTING = (
    "decision_function",
    "predict",
    "predict_log_proba",
    "predict_proba",
    "score",
)

# What the steps accept as features is theirs to say: a table, or the raw
# items (images, text) that an encoder step turns into one.
_Features = Any


def _context_rows(
    steps: Sequence[Any], rows: _typing.IntArray
) -> _typing.IntArray:
    """The rows that a model after fitted steps reads as its context.

    A step that trains through the model may leave it some rows alone,
    those whose columns it did not fit to their own targets: the positions
    of its fit's rows in ``context_rows_``, as a ``Tabularizer`` that kept
    its network sets them.

    Args:
        steps: The fitted steps, each fitted on every row of the context.
        rows: The positions of the context's rows that are left so far.

    Returns:
        Those of ``rows`` that every step leaves, sorted.
    """
    for step in steps:
        rows = np.intersect1d(rows, getattr(step, "context_rows_", rows))
    return rows


def _slice_fit_params(
    step_name: str,
    step_params: Mapping[str, Any],
    rows: _typing.IntArray,
    n_total: int,
) -> dict[str, Any]:
    """Slices row-indexed fit parameters for ``step_name`` to ``rows``.

    Scalars and ``None`` pass through unchanged. Row-indexed values whose
    first dimension matches ``n_total`` (arrays, pandas objects, sparse
    matrices, array-likes, lists, and tuples) are indexed along axis 0 with
    :func:`sklearn.utils._safe_indexing`, preserving ``tuple`` inputs. Any
    other non-scalar value raises :class:`ValueError` naming
    ``f"{step_name}__{key}"``.

    Args:
        step_name: Name of the pipeline step, used in error messages.
        step_params: Keyword arguments routed to the step's fit method.
        rows: Positional row indices to keep, shape (n_kept,).
        n_total: Total number of context rows before slicing.

    Returns:
        A dict of fit parameters aligned with ``rows``.

    Raises:
        ValueError: If a parameter value cannot be sliced from ``n_total``
            rows to ``rows``.
    """
    if not step_params or (
        len(rows) == n_total and np.array_equal(rows, np.arange(n_total))
    ):
        return dict(step_params)
    sliced: dict[str, Any] = {}
    for key, val in step_params.items():
        if val is None or isinstance(
            val, (bool, int, float, str, bytes, np.generic)
        ):
            sliced[key] = val
            continue
        shape = getattr(val, "shape", None)
        is_row_array = (
            shape is not None and len(shape) >= 1 and shape[0] == n_total
        )
        is_row_seq = isinstance(val, (list, tuple)) and len(val) == n_total
        if is_row_array or is_row_seq:
            try:
                indexed = sklearn_utils._safe_indexing(val, rows)  # noqa: SLF001 - scikit-learn's row indexer.
            except (TypeError, ValueError, IndexError) as error:
                raise ValueError(
                    f"fit parameter {step_name}__{key} ({key!r}) cannot be"
                    f" sliced to {len(rows)} rows when a step trains through"
                    " the model"
                ) from error
            sliced[key] = tuple(indexed) if isinstance(val, tuple) else indexed
            continue
        raise ValueError(
            f"fit parameter {step_name}__{key} ({key!r}) cannot be sliced"
            f" to {len(rows)} rows when a step trains through the model"
        )
    return sliced


def _no_params(name: str, rows: _typing.IntArray) -> dict[str, Any]:
    """Returns empty fit parameters when ``fit`` received none."""
    del name, rows  # Unused.
    return {}


def _last_step_has(name: str) -> Callable[[LazyPipeline], bool]:
    """A check that a pipeline's last step has the method ``name``."""

    def check(pipe: LazyPipeline) -> bool:
        """Whether the last step of ``pipe`` has the method."""
        return hasattr(pipe.steps[-1][1], name)

    return check


def _fitted_feature_names(
    pipe: sklearn_pipeline.Pipeline,
) -> npt.NDArray[Any] | None:
    """Returns fit-time column names seen by the first active step, if any."""
    for _, step in pipe.steps:
        if step is None or (isinstance(step, str) and step == "passthrough"):
            continue
        if isinstance(step, sklearn_pipeline.Pipeline):
            return _fitted_feature_names(step)
        return getattr(step, "feature_names_in_", None)
    return None


class LazyPipeline(sklearn_pipeline.Pipeline):
    """A pipeline whose last step is a density model, with its methods.

    The parameters, attributes and fitting are those of
    :class:`sklearn.pipeline.Pipeline`. Every prediction method of
    :class:`~lazy.base.BaseDensityRegressor` is defined here with the
    model's own signature, and is the last step's method of the same name
    on the features that the earlier steps transformed. The last step may
    be any estimator with those methods, another ``LazyPipeline`` included;
    a method that the last step lacks is absent here too, as in
    scikit-learn. The model's attributes stay on the model,
    ``pipe[-1].grid_``, except two that describe the whole pipeline:
    :attr:`name_` and :attr:`provenance_`.

    Each of these methods raises :class:`sklearn.exceptions.NotFittedError`
    before ``fit``. Under scikit-learn's metadata routing they take no
    metadata (see :meth:`get_metadata_routing`).
    """

    def fit(self, X: _Features, y: Any = None, **params: Any) -> LazyPipeline:  # noqa: GS030 - scikit-learn's X, y.
        """Fits every step, then each step that trains through the model.

        When the final estimator is a density model, its task is resolved
        once before earlier steps fit so supervised preprocessing receives
        float64 targets for regression and class labels for classification.
        If a step trains through the model, ``y`` is checked first, and,
        unless ``params`` route arguments to the model, the model is fitted
        once, after the training, on what the trained step gives of the rows
        it leaves the
        model as its context (a Tabularizer's ``context_rows_``). A failed
        fit resets every step of the pipeline to unfitted so subsequent
        predictions raise :class:`sklearn.exceptions.NotFittedError`.

        Args:
            X: Features as the first step takes them, n_samples rows.
            y: The targets, shape (n_samples,).
            **params: Parameters of the steps' ``fit``, as
                :meth:`sklearn.pipeline.Pipeline.fit` takes them. When a step
                trains through the model, routed parameters are forwarded to
                the later steps' and the model's fits (including the training
                support fit and default comparison fit). Scalars and ``None``
                pass through unchanged, and row-indexed values matching
                ``n_samples`` along axis 0 are sliced to the rows seen by each
                fit.

        Returns:
            The pipeline itself.

        Raises:
            ValueError: If a step trains through the model and ``y`` is
                not finite target values, one per row; if a fit parameter
                forwarded to a refit cannot be sliced to the subset of rows;
                or as such a step raises it: a later step with no forward,
                say, or a model with no differentiable forward pass.
        """
        try:
            from lazy.models import lazy_model  # noqa: PLC0415 - avoid cycle.

            trained = [
                index
                for index, (_, step) in enumerate(self.steps[:-1])
                if getattr(step, "trains_through_model", False)
            ]
            fit_y, targets = _resolved_targets(
                self.steps[-1][1], X, y, require_valid=bool(trained)
            )
            if not trained:
                with lazy_model._suppress_auto_routing(self.steps[-1][1]):  # noqa: SLF001 - opt-out inside pipeline.
                    return super().fit(X, fit_y, **params)
            model = self.steps[-1]
            routed = (
                self._check_method_params(method="fit", props=params)
                if params
                else None
            )
            model_has_params = bool(
                routed and (routed.get(model[0]) or {}).get("fit")
            )
            if not model_has_params:
                # The model is fitted once, after the training. Metadata
                # routed to it needs it in place.
                self.steps[-1] = (model[0], "passthrough")
            inputs: dict[int, Any] = {}
            try:
                if trained == [0]:
                    # No pre-step: super().fit hands X straight to the step.
                    inputs[0] = X
                    super().fit(X, fit_y, **params)
                else:
                    inputs = self._fit_capturing_inputs(
                        X, fit_y, trained, routed, params, model_has_params
                    )
            finally:
                self.steps[-1] = model
            # The rows that the model reads as its context.
            rows = np.arange(len(targets))
            params_for = self._params_for(params, len(targets), routed=routed)
            for index in trained:
                step = self.steps[index][1]
                later = [
                    (name, inner)
                    for name, inner in self.steps[index + 1 : -1]
                    if inner is not None and inner != "passthrough"
                ]
                table = step._fit_through(  # noqa: SLF001 - the hook of such a step.
                    inputs[index], targets, later, model, params_for
                )
                rows = _context_rows([step], rows)
                table = sklearn_utils._safe_indexing(table, rows)  # noqa: SLF001 - scikit-learn's indexing of a table's rows.
                for name, inner in later:
                    table = inner.fit_transform(
                        table, targets[rows], **params_for(name, rows)
                    )
            with lazy_model._suppress_auto_routing(model[1]):  # noqa: SLF001 - opt-out inside pipeline.
                model[1].fit(table, targets[rows], **params_for(model[0], rows))
        except BaseException:
            # Any failed fit leaves the whole pipeline cleanly unfitted,
            # including nested composites such as FeatureUnion.
            self.steps[:] = [
                (name, sklearn_base.clone(inner))
                if hasattr(inner, "get_params")
                else (name, inner)
                for name, inner in self.steps
            ]
            raise
        return self

    def get_metadata_routing(self) -> metadata_routing.MetadataRouter:
        """scikit-learn's routing, without the methods that predict.

        A search or ``cross_validate`` therefore routes metadata to ``fit``
        alone.

        Returns:
            The routing of :class:`sklearn.pipeline.Pipeline`, in which
            ``predict``, ``predict_proba``, ``score`` and the other methods
            that predict route no metadata to any step.
        """
        inherited = super().get_metadata_routing()
        router = metadata_routing.MetadataRouter(owner=inherited.owner)
        for name, pair in inherited:
            mapping = metadata_routing.MethodMapping()
            for route in pair.mapping:
                if route.caller not in _PREDICTING:
                    mapping.add(caller=route.caller, callee=route.callee)
            router.add(method_mapping=mapping, **{name: pair.router})
        return router

    @property
    def name_(self) -> str:
        """The step names and the model's ``name_``, joined by ``+``.

        For example ``"tabularizer+tabpfn:v3.5"``.
        """
        return "+".join([*self._step_names(), self.steps[-1][1].name_])

    @property
    def provenance_(self) -> dict[str, Any]:
        """The step names and the model's ``provenance_``, as a dict.

        Its keys are ``"steps"`` and ``"model"``, and ``"trained"`` if a
        step was trained through the model: by its name, what it kept,
        such as a Tabularizer's ``kept_`` (``"network"`` or
        ``"default"``).

        Raises:
            AttributeError: If the model has no ``provenance_``, as before
                ``fit``.
        """
        found = {
            "steps": self._step_names(),
            "model": self.steps[-1][1].provenance_,
        }
        trained = {
            name: step.kept_
            for name, step in self.steps[:-1]
            if hasattr(step, "kept_")
        }
        if trained:
            found["trained"] = trained
        return found

    def _fit_capturing_inputs(
        self,
        X: _Features,  # noqa: GS030 - scikit-learn's X.
        y: Any,  # noqa: GS030 - scikit-learn's y.
        trained: Sequence[int],
        routed: Mapping[str, Any] | None,
        params: Mapping[str, Any],
        model_has_params: bool,
    ) -> dict[int, Any]:
        """Fits steps once, recording inputs handed to trained steps."""
        if (
            not metadata_routing._routing_enabled()  # noqa: SLF001 - mirrors sklearn Pipeline.fit.
            and self.transform_input
            and self.transform_input != ("X_val",)
        ):
            raise ValueError(
                "The `transform_input` parameter can only be used if metadata "
                "routing is enabled. You can enable metadata routing using "
                "`sklearn.set_config(enable_metadata_routing=True)`."
            )
        self.__dict__["steps"] = list(self.steps)
        self._validate_steps()
        memory = validation.check_memory(self.memory)
        fit_transform_one_cached = memory.cache(
            sklearn_pipeline._fit_transform_one  # noqa: SLF001 - sklearn pipeline helper.
        )
        trained_set = set(trained)
        inputs: dict[int, Any] = {}
        Xt = X
        for step_idx, name, transformer in self._iter(
            with_final=False, filter_passthrough=False
        ):
            if step_idx in trained_set:
                inputs[step_idx] = Xt
            if transformer is None or transformer == "passthrough":
                continue
            if hasattr(memory, "location") and memory.location is None:
                cloned = transformer
            else:
                cloned = sklearn_base.clone(transformer)
            step_params = (
                {}
                if routed is None
                else self._get_metadata_for_step(
                    step_idx=step_idx,
                    step_params=routed[name],
                    all_params=params,
                )
            )
            Xt, fitted = fit_transform_one_cached(
                cloned,
                Xt,
                y,
                weight=None,
                message_clsname="Pipeline",
                message=self._log_message(step_idx),
                params=step_params,
            )
            self.steps[step_idx] = (name, fitted)
        if model_has_params and routed is not None:
            model_name, final_estimator = self.steps[-1]
            last_step_params = self._get_metadata_for_step(
                step_idx=len(self.steps) - 1,
                step_params=routed[model_name],
                all_params=params,
            )
            final_estimator.fit(Xt, y, **last_step_params["fit"])
        return inputs

    def _params_for(
        self,
        params: Mapping[str, Any],
        n_total: int,
        *,
        routed: Mapping[str, Any] | None = None,
    ) -> Callable[[str, _typing.IntArray], dict[str, Any]]:
        """Builds a lookup returning fit parameters sliced to ``rows``."""
        if not params:
            return _no_params
        if routed is None:
            routed = self._check_method_params(method="fit", props=params)
        model_name = self.steps[-1][0]
        per_step: dict[str, dict[str, Any]] = {}
        for name, _ in self.steps:
            entry = routed.get(name)
            if not entry:
                continue
            if name == model_name:
                found = entry.get("fit") or {}
            else:
                found = entry.get("fit_transform") or entry.get("fit") or {}
            per_step[name] = dict(found)
        return lambda name, rows: _slice_fit_params(
            name, per_step.get(name, {}), rows, n_total
        )

    def _step_names(self) -> list[str]:
        """The names of the steps before the model."""
        return [name for name, _ in self.steps[:-1]]

    def _align_columns(self, X: _Features) -> _Features:  # noqa: GS030 - scikit-learn's X.
        """Reorders DataFrame query columns to fit order when permuted."""
        if not isinstance(X, pd.DataFrame):
            return X
        fitted = _fitted_feature_names(self)
        if fitted is None:
            return X
        names = np.asarray(X.columns, dtype=object)
        if (
            len(names) == len(fitted)
            and not np.array_equal(names, fitted)
            and len(set(names)) == len(fitted)
            and set(names) == set(fitted)
        ):
            return X[list(fitted)]
        return X

    def _features(self, X: _Features) -> _Features:  # noqa: GS030 - scikit-learn's X, y.
        """``X`` as the last step sees it, after every earlier step.

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        validation.check_is_fitted(self)
        if np.shape(X)[0] == 0:
            raise ValueError(
                f"Found array with 0 sample(s) (shape={np.shape(X)}) while a "
                f"minimum of 1 is required by {type(self).__name__}."
            )
        return self._through(self._align_columns(X), len(self.steps) - 1)

    def _through(self, X: _Features, stop: int) -> _Features:  # noqa: GS030 - scikit-learn's X.
        """``X`` after the first ``stop`` steps, the skipped ones aside."""
        for _, step in self.steps[:stop]:
            if step is not None and step != "passthrough":
                X = step.transform(X)
        return X

    @metaestimators.available_if(_last_step_has("predict"))
    def predict(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        method: str | None = None,
        y_grid: grid_lib.GridLike = None,
    ) -> npt.NDArray[Any]:
        """One value per row, reducing each prediction by ``method``.

        Args:
            X: Features as the first step takes them, n_samples rows.
            method: One of :data:`~lazy.base.POINT_ESTIMATORS`. ``None`` (the
                default) uses ``"median"`` for regression and ``"mode"`` for
                classification.
            y_grid: The grid to evaluate on; ``None`` reduces the native
                distribution for ``"median"`` and ``"mean"``, or uses the
                model's default grid for ``"mode"`` and ``"peak_mean"``.

        Returns:
            Point estimates, shape (n_samples,). A classifier returns labels
            of ``classes_``.

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        with _unseen.collect():
            return self.steps[-1][1].predict(self._features(X), method, y_grid)

    @metaestimators.available_if(_last_step_has("predict_proba"))
    def predict_proba(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, y_grid: grid_lib.GridLike = None
    ) -> _typing.FloatArray:
        """Conditional densities on ``y_grid``, or class probabilities.

        Args:
            X: Features as the first step takes them, n_samples rows.
            y_grid: The grid to evaluate on; ``None`` scores regression models
                on the native distribution (and uses native point estimates
                for ``"median"`` and ``"mean"``). Pass an explicit grid (such
                as ``model.grid_``) for grid scoring; classifiers refuse a
                grid. A classifier takes only ``None``.

        Returns:
            Normalized densities, shape (n_samples, n_bins); a
            classifier's class probabilities, shape (n_samples, n_classes).

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        with _unseen.collect():
            return self.steps[-1][1].predict_proba(self._features(X), y_grid)

    @metaestimators.available_if(_last_step_has("predict_log_proba"))
    def predict_log_proba(self, X: _Features) -> _typing.FloatArray:  # noqa: GS030 - scikit-learn's X, y.
        """A classifier's log class probabilities.

        Args:
            X: Features as the first step takes them, n_samples rows.

        Returns:
            The logarithms of ``predict_proba``, shape
            (n_samples, n_classes).

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        with _unseen.collect():
            return self.steps[-1][1].predict_log_proba(self._features(X))

    @metaestimators.available_if(_last_step_has("predict_set"))
    def predict_set(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, coverage: float = base.DEFAULT_COVERAGE
    ) -> _typing.BoolArray:
        """A classifier's credible set of classes for each row.

        Args:
            X: Features as the first step takes them, n_samples rows.
            coverage: The probability the set must reach, in (0, 1).

        Returns:
            Which classes are in each row's set, shape
            (n_samples, n_classes).

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        with _unseen.collect():
            return self.steps[-1][1].predict_set(self._features(X), coverage)

    @metaestimators.available_if(_last_step_has("predict_pdf"))
    def predict_pdf(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, y_grid: grid_lib.GridLike = None
    ) -> _typing.FloatArray:
        """Alias of ``predict_proba``: densities on ``y_grid``.

        Args:
            X: Features as the first step takes them, n_samples rows.
            y_grid: The grid to evaluate on; ``None`` scores regression models
                on the native distribution (and uses native point estimates
                for ``"median"`` and ``"mean"``). Pass an explicit grid (such
                as ``model.grid_``) for grid scoring; classifiers refuse a
                grid.

        Returns:
            Normalized densities, shape (n_samples, n_bins).

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        with _unseen.collect():
            return self.steps[-1][1].predict_pdf(self._features(X), y_grid)

    @metaestimators.available_if(_last_step_has("predict_cdf"))
    def predict_cdf(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, y_grid: grid_lib.GridLike = None
    ) -> _typing.FloatArray:
        """Each row's cumulative distribution at the centers of ``y_grid``.

        Args:
            X: Features as the first step takes them, n_samples rows.
            y_grid: The grid whose bin centers to evaluate at; ``None`` for
                the model's default.

        Returns:
            The probability below each bin center, shape (n_samples, n_bins).

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        with _unseen.collect():
            return self.steps[-1][1].predict_cdf(self._features(X), y_grid)

    @metaestimators.available_if(_last_step_has("predict_distribution"))
    def predict_distribution(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features
    ) -> distributions.Distribution | distributions.CategoricalDistribution:
        """The model's native per-row distributions, on no grid.

        Args:
            X: Features as the first step takes them, n_samples rows.

        Returns:
            One distribution per row of ``X``.

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        with _unseen.collect():
            return self.steps[-1][1].predict_distribution(self._features(X))

    @metaestimators.available_if(_last_step_has("predict_quantiles"))
    def predict_quantiles(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        quantiles: npt.ArrayLike = (0.16, 0.5, 0.84),
    ) -> npt.NDArray[Any]:
        """Quantiles of each row's native distribution.

        Args:
            X: Features as the first step takes them, n_samples rows.
            quantiles: Cumulative probabilities within [0, 1], a scalar or
                shape (k,).

        Returns:
            The value or label at each level, shape (n_samples, k).

        Raises:
            ValueError: If ``X`` has no rows, or ``quantiles`` is not a
                scalar or 1-D array within [0, 1]; no step has run.
        """
        validation.check_is_fitted(self)
        quantiles = _inputs.check_levels(quantiles, name="quantiles")
        with _unseen.collect():
            return self.steps[-1][1].predict_quantiles(
                self._features(X), quantiles
            )

    @metaestimators.available_if(_last_step_has("predict_interval"))
    def predict_interval(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, coverage: float = 0.95
    ) -> npt.NDArray[Any]:
        """The central interval holding ``coverage`` of each row's probability.

        Args:
            X: Features as the first step takes them, n_samples rows.
            coverage: The probability inside the interval, in (0, 1).

        Returns:
            The lower and upper bounds, shape (n_samples, 2).

        Raises:
            ValueError: If ``X`` has no rows, or ``coverage`` does not lie
                in (0, 1); no step has run.
        """
        validation.check_is_fitted(self)
        _inputs.check_coverage(coverage, name="coverage")
        with _unseen.collect():
            return self.steps[-1][1].predict_interval(
                self._features(X), coverage
            )

    @metaestimators.available_if(_last_step_has("predict_pit"))
    def predict_pit(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        *,
        random_state: int | np.random.Generator | None = 0,
    ) -> _typing.FloatArray:
        """Each row's probability integral transform, ``F_i(y_i)``.

        Args:
            X: Features as the first step takes them, n_samples rows.
            y: Finite target values or ordinal class labels, shape
                (n_samples,).
            random_state: Seed or NumPy generator for randomized PIT at atoms
                (continuous or ordinal).

        Returns:
            The PIT values, within [0, 1], shape (n_samples,).

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        last = self.steps[-1][1]
        with _unseen.collect():
            features = self._features(X)
            if isinstance(last, (base.BaseDensityRegressor, LazyPipeline)) or (
                "random_state" in inspect.signature(last.predict_pit).parameters
            ):
                return last.predict_pit(features, y, random_state=random_state)
            return last.predict_pit(features, y)

    @metaestimators.available_if(_last_step_has("evaluate"))
    @overload
    def evaluate(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        method: str | None = None,
        y_grid: grid_lib.GridLike = None,
        *,
        scale: metrics_lib.Scale = "none",
        unseen: metrics_lib.Unseen = "raise",
        metrics: str | Sequence[str] | None = None,
        levels: Sequence[float] = metrics_lib.DEFAULT_LEVELS,
        random_state: int | np.random.Generator | None = 0,
        rows: Literal[False] = False,
    ) -> pd.DataFrame: ...

    @metaestimators.available_if(_last_step_has("evaluate"))
    @overload
    def evaluate(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        method: str | None = None,
        y_grid: grid_lib.GridLike = None,
        *,
        scale: metrics_lib.Scale = "none",
        unseen: metrics_lib.Unseen = "raise",
        metrics: str | Sequence[str] | None = None,
        levels: Sequence[float] = metrics_lib.DEFAULT_LEVELS,
        random_state: int | np.random.Generator | None = 0,
        rows: Literal[True],
    ) -> metrics_lib.Evaluation: ...

    @metaestimators.available_if(_last_step_has("evaluate"))
    @overload
    def evaluate(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        method: str | None = None,
        y_grid: grid_lib.GridLike = None,
        *,
        scale: metrics_lib.Scale = "none",
        unseen: metrics_lib.Unseen = "raise",
        metrics: str | Sequence[str] | None = None,
        levels: Sequence[float] = metrics_lib.DEFAULT_LEVELS,
        random_state: int | np.random.Generator | None = 0,
        rows: bool,
    ) -> pd.DataFrame | metrics_lib.Evaluation: ...

    @metaestimators.available_if(_last_step_has("evaluate"))
    def evaluate(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        method: str | None = None,
        y_grid: grid_lib.GridLike = None,
        *,
        scale: metrics_lib.Scale = "none",
        unseen: metrics_lib.Unseen = "raise",
        metrics: str | Sequence[str] | None = None,
        levels: Sequence[float] = metrics_lib.DEFAULT_LEVELS,
        random_state: int | np.random.Generator | None = 0,
        rows: bool = False,
    ) -> pd.DataFrame | metrics_lib.Evaluation:
        """Scores predictions for ``X`` with the full diagnostic metric set.

        Args:
            X: Features as the first step takes them, n_samples rows.
            y: Finite true target values, shape (n_samples,).
            method: The point estimate to score, one of
                :data:`~lazy.base.POINT_ESTIMATORS`. ``None`` (the default)
                uses ``"median"`` for regression and ``"mode"`` for
                classification.
            y_grid: The grid to evaluate on; ``None`` scores regression models
                on the native distribution (and uses native point estimates
                for ``"median"`` and ``"mean"``). Pass an explicit grid (such
                as ``model.grid_``) for grid scoring; classifiers refuse a
                grid.
            scale: How the point metrics scale residuals; see
                :func:`lazy.metrics.point_metrics`.
            unseen: What a classifier does with a label outside its
                classes, one of :data:`lazy.metrics.UNSEEN`.
            metrics: Optional metric name or sequence of names (see
                :func:`lazy.metrics.evaluate`).
            levels: Coverage levels in ``(0, 1)`` for central intervals
                (regression) or credible sets (classification).
            random_state: Seed or NumPy Generator for the randomized PIT at
                continuous atoms and on ordered classes.
            rows: If ``True``, return :class:`lazy.metrics.Evaluation` with
                per-object rows (preserving ``X.index`` when ``X`` is a
                pandas object, else ``y.index`` when ``y`` is a pandas
                object). When both ``X`` and ``y`` carry a pandas index, rows
                are matched by position and ``rows`` takes the index of ``X``.

        Returns:
            The result of
            :meth:`BaseDensityRegressor.evaluate
            <lazy.base.BaseDensityRegressor.evaluate>`, labeled with the
            pipeline's ``name_``.

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        if isinstance(X, (pd.DataFrame, pd.Series)):
            row_index: pd.Index | None = X.index.copy()
        elif isinstance(y, (pd.Series, pd.DataFrame)):
            row_index = y.index.copy()
        elif isinstance(y, pd.Index):
            row_index = y.copy()
        else:
            row_index = None
        if (
            levels is not metrics_lib.DEFAULT_LEVELS
            and not isinstance(levels, (str, bytes, Sequence))
            and isinstance(levels, Iterable)
        ):
            levels = tuple(levels)
        extra: dict[str, Any] = {}
        if metrics is not None:
            extra["metrics"] = metrics
        if not metrics_lib._is_default_levels(levels):  # noqa: SLF001 - same package.
            extra["levels"] = levels
        if not metrics_lib._is_default_random_state(random_state):  # noqa: SLF001 - same package.
            extra["random_state"] = random_state
        if rows is not False:
            extra["rows"] = rows
        with _unseen.collect():
            result = self.steps[-1][1].evaluate(
                self._features(X),
                y,
                method,
                y_grid,
                scale=scale,
                unseen=unseen,
                **extra,
            )
        summary = result.summary if rows else result
        if (
            isinstance(summary, pd.DataFrame)
            and "model" in summary.columns
            and hasattr(self.steps[-1][1], "name_")
        ):
            summary["model"] = self.name_
        if rows:
            result.rows.index = (
                row_index
                if row_index is not None
                else pd.RangeIndex(len(result.rows))
            )
        return result

    @metaestimators.available_if(_last_step_has("score"))
    def score(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        y_grid: grid_lib.GridLike = None,
        *,
        unseen: metrics_lib.Unseen = "raise",
    ) -> float:
        """Minus the task's proper score; higher is better.

        Args:
            X: Features as the first step takes them, n_samples rows.
            y: Finite true target values, shape (n_samples,); a
                classifier's true labels.
            y_grid: The grid to score on; ``None`` scores regression models
                natively, ignoring any constructor ``y_grid``. Classifiers
                refuse a grid.
            unseen: What a classifier does with a label outside its
                classes, one of :data:`lazy.metrics.UNSEEN`. Under
                ``"floor"``, ordered classes return ``NaN`` because the RPS
                needs the label's rank.

        Returns:
            Minus :func:`lazy.metrics.crps` for regression, minus the full
            :func:`lazy.metrics.brier_score` for nominal classes, or minus
            :func:`lazy.metrics.ranked_probability_score` for ordered classes.

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        with _unseen.collect():
            return self.steps[-1][1].score(
                self._features(X), y, y_grid, unseen=unseen
            )

    @metaestimators.available_if(_last_step_has("_row_scores"))
    def _row_scores(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        y_grid: grid_lib.GridLike,
        names: Sequence[str],
        *,
        unseen: metrics_lib.Unseen = "raise",
    ) -> base.RowScores:
        """The model's per-row scores of ``X``, for ``density_scorer``."""
        with _unseen.collect():
            return self.steps[-1][1]._row_scores(  # noqa: SLF001 - delegate.
                self._features(X), y, y_grid, names, unseen=unseen
            )


def _final_model(estimator: Any) -> Any:
    """The final estimator behind any nested :class:`LazyPipeline`."""
    while isinstance(estimator, LazyPipeline):
        estimator = estimator.steps[-1][1]
    return estimator


def _resolve_model_task(
    end: base.BaseDensityRegressor,
    y: Any,  # noqa: GS030 - scikit-learn's X, y.
) -> tuple[str, bool]:
    """Resolves ``end``'s task on ``y`` and whether boolean regression warns.

    When ``task="auto"`` meets a boolean target on a model with a class
    head, the model itself keeps boolean targets and issues its
    ``FutureWarning``; without a class head, ``y`` becomes numeric before
    preprocessing, so the caller invokes ``end._boolean_task()`` once.
    """
    requested = end._requested_task()  # noqa: SLF001 - package contract.
    resolved = _inputs.resolve_task(
        requested,
        y,
        takes_task=end._takes_task(),  # noqa: SLF001 - package contract.
    )
    if requested == "auto" and _inputs.is_boolean(y):
        if end._has_class_head():  # noqa: SLF001 - package contract.
            return "classification", False
        return "regression", True
    return resolved, False


def _convert_targets(  # noqa: GS030 - scikit-learn's X, y.
    task: str, y: Any, n_rows: int, require_valid: bool
) -> tuple[Any, Any]:
    """Converts ``y`` to float64 for regression or class labels otherwise."""
    if task == "regression":
        targets = _inputs.check_target(y, n_rows)
        return targets, targets
    already_classes = _inputs.are_classes(y)
    # Keep original class targets in fit_y unless training through the model,
    # preserving dtypes, ordered categories, and single-source warnings.
    encoded = _inputs.encode_classes(
        y, n_rows, warn=require_valid or not already_classes
    )
    categorical = pd.Categorical.from_codes(
        encoded.codes,
        categories=pd.Index(encoded.classes),
        ordered=encoded.ordered,
    )
    fit_y = categorical if require_valid or not already_classes else y
    return fit_y, categorical


def _emit_caught(caught: Sequence[warnings.WarningMessage]) -> None:
    """Re-emits captured warnings under the caller's active filters."""
    for item in caught:
        _warnings.warn(str(item.message), item.category)


def _resolved_targets(  # noqa: GS030 - scikit-learn's X, y.
    estimator: Any, X: _Features, y: Any, *, require_valid: bool
) -> tuple[Any, Any]:
    """Resolves ``estimator``'s task once and aligns ``y`` for preprocessing.

    Args:
        estimator: The pipeline's final step.
        X: Features passed to ``fit``.
        y: Raw targets passed to ``fit``, or ``None``.
        require_valid: Whether invalid or missing targets must raise here, as
            when a step trains through the model.

    Returns:
        A pair ``(fit_y, model_y)``: ``fit_y`` for earlier steps and
        ``super().fit``, and ``model_y`` for ``_fit_through`` and the final
        model's ``fit``.
    """
    end = _final_model(estimator)
    if not isinstance(end, base.BaseDensityRegressor):
        if require_valid:
            targets = _inputs.check_target(y, len(X))
            return targets, targets
        return y, y
    if y is None:
        if require_valid:
            _inputs.check_target(y, len(X))
        return y, y
    try:
        n_rows = len(X)
    except TypeError:
        if require_valid:
            raise
        return y, y
    if n_rows == 0 and not require_valid:
        return y, y
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        task, boolean_regression = _resolve_model_task(end, y)
        try:
            fit_y, model_y = _convert_targets(task, y, n_rows, require_valid)
        except (ValueError, TypeError):
            if require_valid:
                if n_rows > 0:
                    _emit_caught(caught)
                raise
            return y, y
    if n_rows > 0:
        _emit_caught(caught)
        if boolean_regression:
            end._boolean_task()  # noqa: SLF001 - package contract.
        n_classes = (
            int(model_y.categories.size) if task == "classification" else None
        )
        ordered = bool(model_y.ordered) if task == "classification" else False
        end._check_task_support(  # noqa: SLF001 - package contract.
            task, n_classes, ordered=ordered
        )
    return fit_y, model_y


def make_pipeline(
    *steps: Any,
    memory: Any = None,
    transform_input: list[str] | None = None,
    verbose: bool = False,
) -> LazyPipeline:
    """A :class:`LazyPipeline` of ``steps``, each named after its class.

    The counterpart of :func:`sklearn.pipeline.make_pipeline`, which names
    the steps the same way.

    Args:
        *steps: The transformers, in order, and then the model.
        memory: Where to cache the fitted transformers; see
            :class:`sklearn.pipeline.Pipeline`.
        transform_input: Names of the ``fit`` metadata that the earlier
            steps transform before the model gets them; see
            :class:`sklearn.pipeline.Pipeline`.
        verbose: Whether to print the time each step takes to fit.

    Returns:
        The unfitted pipeline.
    """
    named = sklearn_pipeline.make_pipeline(*steps).steps
    return LazyPipeline(
        named, transform_input=transform_input, memory=memory, verbose=verbose
    )
