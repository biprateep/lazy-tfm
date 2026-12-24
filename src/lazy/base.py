# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The estimator protocol every :mod:`lazy` model implements.

The API is scikit-learn's, with one difference: the natural output of these
models is a conditional density of the target, not a number, so
:meth:`BaseDensityRegressor.predict_proba` is the primary method and
:meth:`BaseDensityRegressor.predict` is a documented reduction of it::

    model = LazyModel("tabfm", n_estimators=4)
    model.fit(X_train, y_train)

    pdfs = model.predict_proba(X_test, y_grid)  # (n_test, n_bins) densities
    y_pred = model.predict(X_test, method="median")  # (n_test,)
    model.score(X_test, y_test)  # minus native CRPS

``y_grid`` is an argument to the *prediction*, not to the constructor.
Nothing about fitting depends on the output binning -- these models place
their internal bins by the distribution of the context targets, and the grid
only enters at the final, exact rebinning step -- so one fitted model can
answer on as many grids as you like without refitting. The constructor still
accepts ``y_grid`` as a per-model default for when every call would pass the
same thing; a grid given at call time wins, and ``None`` at both levels means
the model's native grid (for an estimator that has none, a uniform grid over
the training targets' range).

Everything scikit-learn expects of an estimator holds: parameters are stored
verbatim by ``__init__`` and never validated there, all validation and all
real work happen in ``fit``, fitted attributes carry a trailing underscore,
and ``get_params`` / ``set_params`` / :func:`sklearn.base.clone` work
unmodified.

A subclass implements :meth:`_fit` and :meth:`_predict_pdf` and nothing else.
Both receive a :class:`pandas.DataFrame` with the columns ``fit`` was given,
and ``_predict_pdf`` is handed the :class:`~lazy.grid.Grid` to answer
on; the base class takes care of validation, grid resolution and
normalization.

A target of classes (``task``, :func:`lazy._inputs.resolve_task`) goes to
:meth:`_fit_classes` instead, with each row's class as a code, and a
subclass that classifies also implements :meth:`_predict_class_proba`; a
boolean target on a model that does not is still a regression on 0 and 1. The
base class keeps the labels: ``classes_``, the codes' order, label every
answer, so ``predict`` returns labels and ``predict_proba`` the
probability of each class, as scikit-learn's classifiers do.

Note on "fitting" an in-context model: none of the backends updates any
weights. ``fit`` stores the labeled rows that become the model's *context*,
and the cost of a prediction scales with how many there are. That is an
implementation detail of the backends, not of this interface -- a classical
estimator can implement the same protocol.
"""

from __future__ import annotations

import abc
from collections.abc import Iterator, Sequence
import contextlib
import numbers
from typing import Any, ClassVar, Literal, NamedTuple, overload, TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import base as sklearn_base
from sklearn.utils import metadata_routing
from sklearn.utils import validation

from lazy import _calibration
from lazy import _inputs
from lazy import _typing
from lazy import _unseen
from lazy import _warnings
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics as metrics_lib

__all__ = [
    "DEFAULT_COVERAGE",
    "DEFAULT_N_BINS",
    "DEFAULT_PADDING",
    "POINT_ESTIMATORS",
    "BaseDensityRegressor",
    "default_grid",
]

DEFAULT_N_BINS = 200
"""Bins of the default grid of a model without a native grid."""

_UNSET: Any = object()

DEFAULT_COVERAGE = 0.95
"""The probability that :meth:`BaseDensityRegressor.predict_interval` and
:meth:`BaseDensityRegressor.predict_set` hold by default."""

DEFAULT_PADDING = 0.05
"""How far that grid extends past the training targets, as a fraction of their
range on each side.
"""

POINT_ESTIMATORS = metrics_lib.POINT_ESTIMATORS
"""Reductions of a density to a single value.

The ``method`` argument of :meth:`BaseDensityRegressor.predict` accepts these.
``mode`` and ``peak_mean`` are the DC1 ``z_PEAK`` and ``z_WEIGHT`` definitions
(see :mod:`lazy.metrics`).
"""

# What the public methods accept as features: any table lazy._inputs reads
# (arrays, structured arrays, DataFrames, astropy Tables, to_pandas()
# objects). Tables from optional packages have no common type, hence Any.
_Features: TypeAlias = Any


class RowScores(NamedTuple):
    """Each row's scores of a model's densities, as ``_row_scores`` gives.

    Package-internal, so not in ``__all__``. Arrays have shape (n_samples,).

    Attributes:
        y: The checked true targets.
        point: The point estimates, or ``None`` if none was asked for.
        pit: The PIT values.
        terms: Each named score's terms, by name, lower is better.
    """

    y: _typing.FloatArray
    point: _typing.FloatArray | None
    pit: _typing.FloatArray
    terms: dict[str, _typing.FloatArray]


_CLASSIFICATION_GUIDE = (
    "https://lazy-tfm.readthedocs.io/en/latest/guide/classification.html"
)
"""Documentation for native classification, for errors when an estimator has
no class head."""

_NO_GRID = "a classifier answers on its classes, not on a grid: {}"
"""The error of a grid passed to a classifier."""

# predict, score and evaluate reduce each row's density as they go, a block
# of rows at a time, so that no more than about this many bytes of float64
# densities exist at once: all of DC1 on a 5,000-bin native grid would
# otherwise be one 15.6 GB array.
_BLOCK_BYTES = 256 * 2**20


class BaseDensityRegressor(
    sklearn_base.RegressorMixin, sklearn_base.BaseEstimator, abc.ABC
):
    """A regressor that predicts conditional densities, with a scikit-learn API.

    Subclasses must accept a ``y_grid`` parameter and pass it through
    unchanged; see the module docstring. lazy's models also take
    ``categorical_features``; a subclass without it reads pandas'
    ``category`` columns as categorical.

    Attributes:
        backend: The registered backend name (a key of
            :data:`lazy.ESTIMATORS`), set as a class attribute by each
            backend; ``None`` on a subclass that is not one.
        y_grid: The default output grid as passed to the constructor: a
            :class:`~lazy.grid.Grid`, bin centers, or ``None``.
        grid_: The resolved default output grid, set by :meth:`fit`.
        is_fitted_: ``True`` once :meth:`fit` has run.
        categorical_features: Which columns are categorical:
            ``"from_dtype"`` (the default), for the columns of pandas'
            ``category`` type that are not ordered; ``None``, for none; or
            column names, positions or a boolean mask. A categorical column
            reaches the model as the codes 0 to n_categories - 1 of its
            categories, with NaN for a missing value or a category that
            ``fit`` did not see. A column of pandas' ordered ``category``
            type that is not marked reaches it as codes ``0`` to ``k - 1``
            for its ``k`` levels seen in ``fit``; declared levels absent
            from ``fit`` reach it as ``-1`` below the lowest known level or
            ``k`` above the highest, while interior declared levels and
            undeclared values become ``NaN`` (with a
            :class:`~lazy.LazyWarning`). Integer or boolean columns stay
            numeric unless marked.
        is_categorical_: Which columns are categorical, a boolean array of
            shape (``n_features_in_``,).
        categories_: Each column's categories, in the order of its codes,
            for a column read as codes, or ``None`` for one read as it is.
        n_features_in_: Number of feature columns seen by :meth:`fit`.
        feature_names_in_: Their names, an object array of shape
            (``n_features_in_``,).
        task: What the model predicts: ``"auto"`` (the default), from the
            target as :func:`lazy._inputs.resolve_task` reads it,
            ``"regression"`` or ``"classification"``. A subclass without
            the parameter takes ``"auto"``.
        task_: The task ``fit`` ran, ``"regression"`` or
            ``"classification"``.
        classes_: The labels ``fit`` saw, in the order of the columns of
            :meth:`predict_proba`: sorted, or in category order for a
            pandas categorical. Classification only.
        n_classes_: Their number. Classification only.
        ordered_: Whether they are ordinal, from a pandas categorical with
            ordered categories. Classification only.
        context_prior_: Empirical class frequencies in the training context,
            shape ``(n_classes_,)``. Classification only.
        class_prior_weights_: Per-class prior reweighting factors applied
            at prediction time, shape ``(n_classes_,)``, or ``None``.
            Classification only.
    """

    backend: str | None = None

    # Whether fit and the predict methods hand _fit and _predict_* the
    # features as float64, categorical columns as their codes. A model
    # whose members check their own features sets it False, and gets them
    # as to_frame reads them (keeping the column labels that to_frame reads),
    # so that items (images, text) reach a member that encodes them.
    _numeric_features: ClassVar[bool] = True

    # ``y_grid`` is a call-time option, not per-sample metadata, so
    # scikit-learn's metadata routing never passes it on: a router would
    # split a grid as long as the data between folds.
    __metadata_request__predict: ClassVar[dict[str, str]] = {
        "y_grid": metadata_routing.UNUSED
    }
    __metadata_request__predict_proba: ClassVar[dict[str, str]] = {
        "y_grid": metadata_routing.UNUSED
    }
    __metadata_request__score: ClassVar[dict[str, str]] = {
        "y_grid": metadata_routing.UNUSED,
        "unseen": metadata_routing.UNUSED,
    }

    # Set by each subclass's __init__, which scikit-learn requires to store
    # its parameters verbatim; declared here for the type checker only.
    y_grid: grid_lib.GridLike

    def __sklearn_tags__(self) -> sklearn_base.Tags:
        """scikit-learn's tags: a regressor that accepts NaN features.

        Returns:
            A regressor's tags (which require a target), with ``allow_nan``
            and ``poor_score`` set because ``score`` returns minus CRPS
            (<= 0) rather than R^2.
        """
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        if tags.regressor_tags is not None:
            # score is -CRPS <= 0, not R^2, so check_regressors_train skips
            # its score > 0.5 assertion while keeping all other checks active.
            tags.regressor_tags.poor_score = True
        return tags

    # -- to be provided by subclasses --------------------------------------

    @abc.abstractmethod
    def _fit(self, X: pd.DataFrame, y: _typing.FloatArray) -> None:
        """Stores or fits whatever the backend needs; sets ``*_`` attributes.

        Args:
            X: Validated features, shape (n_samples, n_features).
            y: Finite target values, shape (n_samples,).
        """

    @abc.abstractmethod
    def _predict_pdf(
        self, X: pd.DataFrame, grid: grid_lib.Grid
    ) -> _typing.FloatArray:
        """Returns un-normalized densities on ``grid``, one row per row of X.

        Args:
            X: Validated features, with the columns ``fit`` saw, shape
                (n_samples, n_features).
            grid: The grid to answer on.

        Returns:
            Non-negative densities at the bin centers, shape
            (n_samples, grid.n_bins).
        """

    def _fit_classes(self, X: pd.DataFrame, y: _typing.IntArray) -> None:
        """Fits on a target of classes; sets ``*_`` attributes.

        ``classes_``, ``n_classes_`` and ``ordered_`` are set before it
        runs. A subclass that classifies overrides it, and
        :meth:`_predict_class_proba`.

        Args:
            X: Validated features, shape (n_samples, n_features).
            y: Each row's class, a code in [0, ``n_classes_``), shape
                (n_samples,).

        Raises:
            NotImplementedError: Unless the subclass classifies.
        """
        del X, y  # Unused: see the error.
        raise self._class_unsupported_error()

    def _class_unsupported_error(self) -> NotImplementedError:
        """Returns NotImplementedError for estimators without a class head."""
        return NotImplementedError(
            f"{type(self).__name__} does not classify; see the classification "
            f"guide ({_CLASSIFICATION_GUIDE})"
        )

    def _predict_class_proba(self, X: pd.DataFrame) -> _typing.FloatArray:
        """Returns each row's probability of each class.

        Called only after :meth:`_fit_classes`, with two classes or more.

        Args:
            X: Validated features, shape (n_samples, n_features).

        Returns:
            Non-negative probabilities, each row with a positive sum, in
            the order of the codes, shape (n_samples, ``n_classes_``).
        """
        del X  # Unused: a subclass that classifies implements this.
        raise NotImplementedError(
            f"{type(self).__name__} does not implement _predict_class_proba"
        )

    def _predict_distribution(
        self, X: pd.DataFrame
    ) -> distributions.Distribution:
        """Returns the native distributions of validated features.

        This default serves estimators that only produce densities on a
        grid: it tabulates them on the default grid as a histogram. Models
        with a native output override it.

        Args:
            X: Validated features, shape (n_samples, n_features).
        """
        grid = self.grid_
        density = grid.normalize(self._predict_pdf(X, grid))
        return distributions.HistogramDistribution(
            grid.edges, density * grid.widths
        )

    def _default_grid(self) -> grid_lib.Grid:
        """The grid to answer on when none is given; called after ``_fit``.

        The constructor's ``y_grid`` (``"native"`` meaning the model's own),
        else :data:`DEFAULT_N_BINS` bins over the training targets' range,
        widened by :data:`DEFAULT_PADDING` of it on each side. Models with a
        native grid override this to make it their default.
        """
        if isinstance(self.y_grid, str) and self.y_grid == grid_lib.NATIVE:
            return self.native_grid
        if self.y_grid is not None:
            return grid_lib.as_grid(self.y_grid)
        return default_grid(*self.y_range_)

    @property
    def native_grid(self) -> grid_lib.Grid:
        """The model's own output grid, available after ``fit``.

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted
                yet.
            AttributeError: If this estimator has no native grid.
        """
        validation.check_is_fitted(
            self,
            msg=(
                f"This {type(self).__name__} instance is not fitted yet, so "
                "it has no native grid; call 'fit' first"
            ),
        )
        native = getattr(self, "native_grid_", None)
        if native is None:
            raise AttributeError(
                f"{type(self).__name__} has no native grid; pass a grid"
            )
        return native

    # -- the public API ----------------------------------------------------

    def fit(self, X: _Features, y: npt.ArrayLike) -> BaseDensityRegressor:  # noqa: GS030 - scikit-learn's X, y.
        """Fits on labeled rows.

        A fit either succeeds or leaves the estimator unfitted: every fitted
        attribute of an earlier fit is dropped before this one starts, the
        inputs are validated in full before anything is recorded, and a fit
        that raises drops whatever it had set.

        Args:
            X: Features, shape (n_samples, n_features): a NumPy array, a
                structured or record array, a pandas DataFrame, an astropy
                Table, or anything with ``to_pandas()``. Missing values are
                NaN. Column names, when the input has them, are remembered
                and enforced at predict time. Categorical columns are those
                ``categorical_features`` names.
            y: Target values, shape (n_samples,), with n_samples >= 1:
                finite numbers for a regression, labels for a
                classification (``task``).

        Returns:
            The fitted estimator itself.

        Raises:
            ImportError: If the backend's package is not installed.
            ValueError: If a column is neither numeric nor categorical, a
                categorical column has no value, ``categorical_features``
                names a column that ``X`` does not have, ``task`` is not a
                task, or a label is missing.
            TypeError: If ``categorical_features`` is of no accepted form.
            NotImplementedError: If the target is classes and the model
                does not classify.

        Warns:
            FutureWarning: If ``task="auto"`` meets a boolean target: a
                model that classifies reads it as two classes, which lazy
                0.7 read as numbers; any other still reads it as numbers,
                until it classifies.
            LazyWarning: If ``task="auto"`` reads integers that look like
                classes as numbers.
        """
        return self._fit_tabular(X, y)

    def _fit_tabular(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        *,
        categorical_features: Any = _UNSET,
    ) -> BaseDensityRegressor:
        """Fits tabular inputs, optionally overriding ``categorical_features``.

        Args:
            X: Features as accepted by :meth:`fit`.
            y: Targets as accepted by :meth:`fit`.
            categorical_features: Override for ``self.categorical_features``;
                reads the estimator attribute when omitted.

        Returns:
            The fitted estimator itself.
        """
        self._clear_fitted()
        frame, named = _inputs.to_frame(X)
        self._check_not_empty(frame)
        requested = self._requested_task()
        task = _inputs.resolve_task(requested, y, takes_task=self._takes_task())
        if requested == "auto" and _inputs.is_boolean(y):
            task = self._boolean_task()
        target: _inputs.ClassTarget | None = None
        values: _typing.FloatArray | None = None
        if task == "classification":
            target = _inputs.encode_classes(y, len(frame))
        else:
            values = _inputs.check_target(y, len(frame))
        cat_spec = (
            getattr(self, "categorical_features", "from_dtype")
            if categorical_features is _UNSET
            else categorical_features
        )
        is_categorical = _inputs.categorical_mask(cat_spec, frame, named)
        categories = _inputs.fit_categories(frame, is_categorical)
        X = (
            _inputs.numeric_frame(frame, named, categories)
            if self._numeric_features
            else frame
        )
        unseen_summary = _unseen.fit_summary(
            frame,
            is_categorical,
            categories,
            named=named,
            numeric_values=(
                X.to_numpy(dtype=np.float64, copy=False)
                if self._numeric_features
                else None
            ),
        )
        try:
            self.is_categorical_ = is_categorical
            self.categories_ = categories
            self._unseen_summary_: _unseen.ContextSummary | None = (
                unseen_summary
            )
            self.n_features_in_ = int(X.shape[1])
            if named:
                self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            self.task_ = task
            if target is not None:
                self.classes_ = target.classes
                self.n_classes_ = int(target.classes.size)
                self.ordered_ = target.ordered
                counts = np.bincount(target.codes, minlength=self.n_classes_)
                context_prior = np.asarray(
                    counts / counts.sum(), dtype=np.float64
                )
                self.context_prior_ = context_prior
                prior = getattr(self, "class_prior", "context")
                _calibration.check_class_prior_spec(prior)
                self.class_prior_weights_ = (
                    None
                    if _calibration.is_context_prior(prior)
                    else _calibration.prior_weights(
                        context_prior, prior, self.classes_
                    )
                )
                self._fit_classes(X, target.codes)
            elif values is not None:
                self.y_range_ = (float(np.min(values)), float(np.max(values)))
                self._fit(X, values)
                # After _fit: a model's native grid is known only once it
                # has seen its context.
                self.grid_ = self._default_grid()
        except BaseException:
            self._clear_fitted()
            raise
        self.is_fitted_ = True
        return self

    def predict_proba(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, y_grid: grid_lib.GridLike = None
    ) -> _typing.FloatArray:
        """Conditional densities ``p(z | x)`` on ``y_grid``.

        Args:
            X: Features with the columns ``fit`` saw, shape
                (n_samples, n_features).
            y_grid: A :class:`~lazy.grid.Grid`, an array of at least two
                evenly spaced, increasing bin centers, ``"native"`` for the
                model's own grid, or ``None`` for this model's default.

        Returns:
            Densities, shape (n_samples, n_bins). These are **densities**,
            normalized by the grid's convention (the trapezoid rule over the
            bin centers, or ``sum(p * widths) == 1`` on a histogram grid),
            which is how every metric in :mod:`lazy.metrics` integrates
            them. Multiply by ``grid.widths`` for per-bin probability masses.
            Probability outside the grid is dropped before normalizing. For
            a model with a native distribution (every registered backend)
            this is ``predict_distribution(X).on_grid(grid)``.

            A classifier (``task_ == "classification"``) gives instead each
            row's probability of each class, in the order of ``classes_``,
            shape (n_samples, ``n_classes_``), as scikit-learn's
            classifiers do; it takes no ``y_grid``. For non-sorted categorical
            labels, see :doc:`/guide/classification`.

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            ValueError: If ``X`` has no rows, or a classifier is given a
                ``y_grid``.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            self._refuse_grid(y_grid)
            return self._checked_class_proba(self._check_features(X))
        grid = self._resolve_grid(y_grid)
        return self._densities(self._check_features(X), grid)

    def predict_log_proba(self, X: _Features) -> _typing.FloatArray:  # noqa: GS030 - scikit-learn's X, y.
        """The log of each row's probability of each class; classifiers only.

        Args:
            X: Features with the columns ``fit`` saw, shape
                (n_samples, n_features).

        Returns:
            ``log(predict_proba(X))``, ``-inf`` for a class of probability
            0, shape (n_samples, ``n_classes_``).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a regressor.
            ValueError: If ``X`` has no rows.
        """
        validation.check_is_fitted(self)
        self._require_classes("predict_log_proba", "predict_proba")
        probabilities = self._checked_class_proba(self._check_features(X))
        with np.errstate(divide="ignore"):
            return np.log(probabilities)

    def predict_set(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, coverage: float = DEFAULT_COVERAGE
    ) -> _typing.BoolArray:
        """Each row's smallest set of classes holding ``coverage``.

        The class counterpart of :meth:`predict_interval`: the classes are
        taken from the most probable down until their probability reaches
        ``coverage``, as
        :meth:`~lazy.distributions.CategoricalDistribution.credible_set`
        takes them. ``classes_[mask]`` lists a row's set.

        Args:
            X: Features with the columns ``fit`` saw, shape
                (n_samples, n_features).
            coverage: The probability each set holds, in (0, 1).

        Returns:
            Whether each class is in each row's set, in the order of
            ``classes_``, shape (n_samples, ``n_classes_``).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a regressor.
            ValueError: If ``X`` has no rows, or ``coverage`` is not in
                (0, 1).
        """
        validation.check_is_fitted(self)
        self._require_classes("predict_set", "predict_interval")
        _inputs.check_coverage(coverage, name="coverage")
        return self._class_distribution(X).credible_set(coverage)

    def predict_distribution(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features
    ) -> distributions.Distribution | distributions.CategoricalDistribution:
        """The model's native per-row distributions, on no grid at all.

        A bar-distribution model answers with a
        :class:`~lazy.distributions.HistogramDistribution` over its own
        buckets, a quantile model with a
        :class:`~lazy.distributions.QuantileDistribution`, bagged or dithered
        members with a :class:`~lazy.distributions.MixtureDistribution`. Each
        gives exact ``pdf``, ``cdf``, ``ppf``, ``rvs``, moments and
        ``to_qp()``. A classifier answers with a
        :class:`~lazy.distributions.CategoricalDistribution` over
        ``classes_``.

        Every row's distribution is held at once, ``8 * n_buckets`` bytes per
        row for a bar distribution. :meth:`predict_quantiles`,
        :meth:`predict_interval` and :meth:`predict_pit` hold one of the
        model's chunks of rows at a time instead.

        Args:
            X: Features with the columns ``fit`` saw, shape
                (n_samples, n_features).

        Returns:
            One distribution per row of ``X``.

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            ValueError: If ``X`` has no rows.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            return self._class_distribution(X)
        return self._predict_distribution(self._check_features(X))

    def predict_quantiles(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        quantiles: npt.ArrayLike = (0.16, 0.5, 0.84),
    ) -> npt.NDArray[Any]:
        """Quantiles of each row's distribution, exactly.

        Computed on the native distribution (:meth:`predict_distribution`),
        never on a grid, so they carry the model's full resolution.
        An ordinal classifier (ordered pandas categories) returns the
        discrete quantiles as labels of ``classes_``; nominal classes raise
        ``TypeError``.

        Args:
            X: Features with the columns ``fit`` saw, shape
                (n_samples, n_features).
            quantiles: Cumulative probabilities within [0, 1], a scalar or
                shape (k,).

        Returns:
            The value or label at each level, shape (n_samples, k).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a classifier on nominal classes.
            ValueError: If ``X`` has no rows, or ``quantiles`` is not a
                scalar or 1-D array within [0, 1]; the model has not run.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            self._require_ordered("predict_quantiles")
            quantiles = _inputs.check_levels(quantiles, name="quantiles")
            return self._class_distribution(X).ppf(quantiles)
        quantiles = _inputs.check_levels(quantiles, name="quantiles")
        return np.concatenate(
            [
                dist.ppf(quantiles)
                for dist in self._distribution_chunks(self._check_features(X))
            ]
        )

    def predict_interval(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, coverage: float = 0.95
    ) -> npt.NDArray[Any]:
        """The central interval holding ``coverage`` of each row's probability.

        The bounds are the quantiles at ``(1 - coverage) / 2`` and
        ``(1 + coverage) / 2``, computed exactly, as in
        :meth:`predict_quantiles`. An ordinal classifier returns class
        labels; nominal classes raise ``TypeError`` (use :meth:`predict_set`).

        Args:
            X: Features with the columns ``fit`` saw, shape
                (n_samples, n_features).
            coverage: The probability inside the interval, in (0, 1); 0.95
                gives the 2.5th and 97.5th percentiles.

        Returns:
            The lower and upper bounds, shape (n_samples, 2).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a classifier on nominal classes.
            ValueError: If ``X`` has no rows, or ``coverage`` is not in
                (0, 1).
        """
        validation.check_is_fitted(self)
        if self._classifies():
            self._require_ordered("predict_interval")
            _inputs.check_coverage(coverage, name="coverage")
            return self._class_distribution(X).interval(coverage)
        _inputs.check_coverage(coverage, name="coverage")
        return np.concatenate(
            [
                dist.interval(coverage)
                for dist in self._distribution_chunks(self._check_features(X))
            ]
        )

    def predict_pit(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        *,
        random_state: int | np.random.Generator | None = 0,
    ) -> _typing.FloatArray:
        """Each row's probability integral transform (PIT), exactly.

        The PIT of a row is its predicted CDF at its own target value,
        ``F_i(y_i)``, randomized uniformly inside ``[F_i(y_i-), F_i(y_i)]`` at
        any point mass (atom) using ``random_state``. Computed on the native
        distribution (:meth:`predict_distribution`), never on a grid, as in
        :meth:`predict_quantiles`; the PIT values of a well-calibrated
        model are uniform on [0, 1] (:func:`lazy.metrics.pit_statistics`).
        An ordinal classifier returns the randomized discrete PIT
        (Brockwell 2007) seeded by ``random_state``.

        Args:
            X: Features with the columns ``fit`` saw, shape
                (n_samples, n_features).
            y: Finite target values or ordinal class labels, one per row
                of ``X``, shape (n_samples,).
            random_state: Seed or NumPy generator for the randomized PIT at
                continuous atoms and on ordinal classes.

        Returns:
            The PIT values, within [0, 1], shape (n_samples,).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a classifier on nominal classes.
            ValueError: If ``X`` has no rows, or ``y`` holds labels outside
                ``classes_``.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            self._require_ordered("predict_pit")
            X = self._check_features(X)
            return self._categorical(X).pit(y, random_state=random_state)
        X = self._check_features(X)
        y = _inputs.check_target(y, len(X))
        rng = np.random.default_rng(random_state)
        pits, start = [], 0
        for dist in self._distribution_chunks(X):
            pits.append(
                dist.pit(y[start : start + len(dist)], random_state=rng)
            )
            start += len(dist)
        return np.concatenate(pits)

    def predict_pdf(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, y_grid: grid_lib.GridLike = None
    ) -> _typing.FloatArray:
        """Alias of :meth:`predict_proba`, for when "pdf" reads better.

        Args:
            X: Features, shape (n_samples, n_features).
            y_grid: The grid to evaluate on; ``None`` scores regression models
                on the native distribution (and uses native point estimates
                for ``"median"`` and ``"mean"``). Pass an explicit grid (such
                as ``model.grid_``) for grid scoring. Classifiers refuse a
                grid.

        Returns:
            Normalized densities, shape (n_samples, n_bins).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a classifier.
            ValueError: If ``X`` has no rows.
        """
        validation.check_is_fitted(self)
        self._require_numbers("predict_pdf")
        return self.predict_proba(X, y_grid)

    def predict_cdf(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, y_grid: grid_lib.GridLike = None
    ) -> _typing.FloatArray:
        """Each row's cumulative distribution at ``y_grid`` or ``classes_``.

        Computed on the native distribution (:meth:`predict_distribution`),
        never on a grid, as in :meth:`predict_quantiles`: column ``j`` of
        row ``i`` is ``F_i(y_grid.centers[j])``. It includes the probability
        below the grid, which :meth:`predict_proba` drops, so column 0
        need not be zero, nor the last column one. A model that predicts
        only densities answers from its default grid's histogram, so
        ``y_grid`` sets where the CDF is read, not its resolution.
        An ordinal classifier returns the cumulative class probabilities
        ``P(Y <= c_j | X)`` across ``classes_``, taking no ``y_grid``.

        Args:
            X: Features, shape (n_samples, n_features).
            y_grid: The grid whose bin centers to evaluate at; ``None`` for
                this model's default. An ordinal classifier takes none.

        Returns:
            The cumulative probabilities within [0, 1], shape
            (n_samples, n_bins) or (n_samples, ``n_classes_``).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a classifier on nominal classes.
            ValueError: If ``X`` has no rows, or an ordinal classifier is
                given a ``y_grid``.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            self._require_ordered("predict_cdf")
            self._refuse_grid(y_grid)
            return self._class_distribution(X).cdf(self.classes_)
        centers = self._resolve_grid(y_grid).centers
        return np.concatenate(
            [
                dist.cdf(centers)
                for dist in self._distribution_chunks(self._check_features(X))
            ]
        )

    def predict(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        method: str | None = None,
        y_grid: grid_lib.GridLike = None,
    ) -> npt.NDArray[Any]:
        """One value per row, reducing each prediction by ``method``.

        When ``y_grid`` is ``None`` and ``method`` is ``"median"`` (the
        regression default) or ``"mean"``, a regressor reduces its native
        distributions (:meth:`predict_distribution`) directly without
        project-to-grid discretization; explicit ``method="mode"`` stays on
        the default grid. When ``y_grid`` is given or ``method`` is
        ``"mode"`` or ``"peak_mean"``, it reduces densities on that grid
        instead. The four definitions disagree when a distribution is skewed
        or multimodal: ``mean`` lands between two peaks where there is little
        probability, while ``mode`` and ``peak_mean`` pick one peak and
        ``median`` splits probability mass in half. If you want several grid
        summaries, call :meth:`predict_proba` once and pass the result to
        :func:`lazy.metrics.grid_point_estimates` rather than re-running the
        model per definition.

        Rows are predicted and reduced a chunk or block at a time, so all
        predictions on ``X`` need not live in memory at once.

        Args:
            X: Features, shape (n_samples, n_features).
            method: One of :data:`POINT_ESTIMATORS`: ``"median"``,
                ``"mean"``, ``"mode"`` (the peak, DC1's ``z_PEAK``) or
                ``"peak_mean"`` (DC1's main-peak weighted mean). ``None`` (the
                default) uses ``"median"`` for regression and ``"mode"`` for
                classification.
            y_grid: The grid to evaluate on; ``None`` reduces the native
                distribution for ``"median"`` and ``"mean"``, or uses this
                model's default grid for ``"mode"`` and ``"peak_mean"``.

        Returns:
            Point estimates, shape (n_samples,). A classifier defaults to
            each row's most probable class (the first of a tie) under
            ``method="mode"``, or returns the median class under
            ``method="median"`` for ordinal classes; it takes no ``y_grid``.

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            ValueError: If ``X`` has no rows, or ``method`` is unknown or
                unsupported by a classifier.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            resolved = self._check_class_method(method, allow_median=True)
            self._refuse_grid(y_grid)
            dist = self._class_distribution(X)
            return dist.median() if resolved == "median" else dist.mode()
        resolved = _check_method("median" if method is None else method)
        checked = self._check_features(X)
        if y_grid is None and resolved in _NATIVE_POINT_ESTIMATORS:
            with _closing_chunks(self._distribution_chunks(checked)) as chunks:
                return np.concatenate(
                    [_native_point_estimate(part, resolved) for part in chunks]
                )
        grid = self._resolve_grid(y_grid)
        return np.concatenate(
            [
                metrics_lib.grid_point_estimate(grid, density, resolved)
                for _, density in self._density_blocks(checked, grid)
            ]
        )

    def score(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        y_grid: grid_lib.GridLike = None,
        *,
        unseen: metrics_lib.Unseen = "raise",
    ) -> float:
        """Minus the task's proper score -- higher is better.

        Negated so the scikit-learn convention (greater ``score`` is a better
        model) holds, which is what ``GridSearchCV`` and friends assume.
        Rows are predicted and scored a block at a time, as in
        :meth:`predict`. Regression uses the continuous ranked probability
        score (CRPS), nominal classification uses the full (unhalved) Brier
        score, and ordered classification uses the ranked probability score
        (RPS).

        Args:
            X: Features, shape (n_samples, n_features).
            y: Finite true target values, or a classifier's labels, shape
                (n_samples,).
            y_grid: The grid to evaluate on; ``None`` scores regression models
                on the native distribution, ignoring any constructor
                ``y_grid``. Pass an explicit grid (such as ``model.grid_``)
                for grid scoring. Classifiers refuse a grid.
            unseen: What a classifier does with a label outside
                ``classes_``: ``"raise"``, or ``"floor"`` to score it as a
                class of probability 0 (with a warning). On ordered classes,
                the RPS needs the label's rank among the classes, so an unseen
                label produces ``NaN`` and makes ``score`` return ``NaN``.

        Returns:
            Minus :func:`lazy.metrics.crps` for regression, minus the full
            :func:`lazy.metrics.brier_score` for nominal classification, or
            minus :func:`lazy.metrics.ranked_probability_score` for ordered
            classification.

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            ValueError: If ``X`` has no rows, or a classifier is given a
                ``y_grid`` or, under ``unseen="raise"``, a label outside
                ``classes_``.
        """
        validation.check_is_fitted(self)
        rows = self._row_scores(X, y, y_grid, ("auto",), unseen=unseen)
        return metrics_lib._negated_mean(rows.terms["auto"])  # noqa: SLF001 - the metric registry.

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
        """Scores predictions for ``X`` in blocks using :mod:`lazy.metrics`.

        Rows are predicted and scored a block at a time through the same row
        builder as :func:`lazy.metrics.evaluate`. When ``y_grid`` is ``None``
        for a regression model, ``crps``, ``nll``, ``cde_loss``, central
        intervals (``coverage_<level>``, ``width_<level>``), and PIT values
        are computed directly on the native distribution (with ``metrics=None``,
        rows with a point mass at the true value report ``NaN`` for ``nll``,
        and rows with a point mass anywhere report ``NaN`` for ``cde_loss``,
        with one ``LazyWarning``). Pass an explicit ``y_grid``
        (such as ``model.grid_``) to score on a grid. When ``y_grid`` is
        ``None`` and ``method`` is ``"median"`` (the regression default) or
        ``"mean"``, point estimates come from the same native forecasts;
        ``method="mode"`` uses the model's default grid (matching
        ``predict(..., method="mode")``), whereas
        :func:`lazy.metrics.evaluate` with ``point="mode"`` and
        ``y_grid=None`` uses ``dist.mode()`` natively.
        Classifiers delegate to :func:`lazy.metrics.evaluate` in one forward
        pass.

        Args:
            X: Features, shape (n_samples, n_features).
            y: Finite true target values, shape (n_samples,).
            method: The point estimate to score, one of
                :data:`POINT_ESTIMATORS`. ``None`` (the default) uses
                ``"median"`` for regression and ``"mode"`` for
                classification.
            y_grid: The grid to evaluate on; ``None`` scores regression models
                on the native distribution (and uses native point estimates
                for ``"median"`` and ``"mean"``). Pass an explicit grid (such
                as ``model.grid_``) for grid scoring. Classifiers refuse a
                grid.
            scale: How the point metrics (bias, scatter, MAE, RMSE, outlier
                rates) scale residuals. ``"none"``, the default, scores the
                plain ``prediction - y``, in the target's units, outlier
                thresholds included; ``"1+y"`` divides it by ``1 + y``, the
                photometric-redshift convention, which DC1's numbers need.
                See :func:`lazy.metrics.point_metrics`.
            unseen: What a classifier does with a label outside
                ``classes_``, as in :meth:`score`; ignored for regressors.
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
            A one-row table labeled with :attr:`name_`; its ``scale``
            column records the choice, and regression summaries include
            ``mae``, ``rmse``, ``coverage_<level>``, and ``width_<level>``
            alongside the point, density, and PIT metrics. A classifier gives
            the result of :func:`lazy.metrics.evaluate` (with ``rows=True``
            returning ``Evaluation(summary, rows)``); it takes only
            ``method=None`` or ``"mode"``, ``scale="none"`` and no ``y_grid``.

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If ``rows`` is not a bool.
            ValueError: If ``X`` has no rows, ``y`` disagrees with ``X`` or
                contains non-finite values, or any option is invalid for the
                fitted task.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            self._check_class_method(method)
            self._refuse_grid(y_grid)
            if scale != "none":
                raise ValueError(
                    "scale scales the residuals of a regression; a "
                    f"classifier has none: {scale=}"
                )
            metrics_lib._validate_class_evaluate_args(  # noqa: SLF001 - same package.
                metrics, levels, unseen, rows, ordered=self.ordered_
            )
            x_index = (
                X.index.copy()
                if isinstance(X, (pd.DataFrame, pd.Series))
                else None
            )
            X_checked = self._check_features(X)
            _inputs.class_values(y, n_rows=len(X_checked), warn=False)
            dist = self._categorical(X_checked)
            result = metrics_lib.evaluate(
                y,
                dist,
                metrics=metrics,
                levels=levels,
                unseen=unseen,
                random_state=random_state,
                rows=rows,
                label=self.name_,
            )
            if rows and x_index is not None:
                assert isinstance(result, metrics_lib.Evaluation)
                result.rows.index = x_index
            return result
        resolved, _, checked_levels, selected, rng = (
            metrics_lib._validate_continuous_evaluate_args(  # noqa: SLF001 - same package.
                method,
                y_grid,
                scale,
                metrics,
                levels,
                unseen,
                random_state,
                rows,
                has_default_grid=True,
                point_arg_name="method",
                allow_unseen=True,
            )
        )
        x_index = (
            X.index.copy() if isinstance(X, (pd.DataFrame, pd.Series)) else None
        )
        if isinstance(y, (pd.Series, pd.DataFrame)):
            y_index: pd.Index | None = y.index.copy()
        elif isinstance(y, pd.Index):
            y_index = y.copy()
        else:
            y_index = None
        row_index = x_index if x_index is not None else y_index
        X_checked = self._check_features(X)
        y_checked = _inputs.check_target(y, len(X_checked))
        if y_grid is None:
            point_grid = (
                self._resolve_grid(None)
                if resolved not in _NATIVE_POINT_ESTIMATORS
                else None
            )
            with _closing_chunks(
                self._distribution_chunks(X_checked)
            ) as chunks:
                return metrics_lib._evaluate_continuous_chunks(  # noqa: SLF001 - same package.
                    y_checked,
                    chunks,
                    point=resolved,
                    scale=scale,
                    checked_levels=checked_levels,
                    selected=selected,
                    metrics_requested=metrics,
                    rng=rng,
                    rows=rows,
                    label=self.name_,
                    row_index=row_index,
                    point_grid=point_grid,
                )
        grid = self._resolve_grid(y_grid)
        return metrics_lib._evaluate_grid_blocks(  # noqa: SLF001 - same package.
            y_checked,
            grid,
            self._density_blocks(X_checked, grid),
            point=resolved,
            scale=scale,
            checked_levels=checked_levels,
            selected=selected,
            rows=rows,
            label=self.name_,
            row_index=row_index,
        )

    # -- helpers -----------------------------------------------------------

    def _row_scores(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        y_grid: grid_lib.GridLike,
        names: Sequence[str],
        *,
        unseen: metrics_lib.Unseen = "raise",
    ) -> RowScores:
        """Each row's terms of the named scores, a block of rows at a time.

        :meth:`score` and :func:`lazy.metrics.density_scorer` score through
        this. When ``y_grid`` is ``None`` for a regression model, scores and
        PIT values are computed directly on the native distribution chunks; an
        explicit ``y_grid`` keeps grid scoring. ``"auto"`` resolves to
        ``"crps"`` for regression, ``"rps"`` for ordered classification, and
        ``"brier"`` for nominal classification. A classifier gives the codes
        of the labels as ``y`` and NaN as ``pit``, and ``terms`` stays keyed
        by the requested names.

        Args:
            X: Features, shape (n_samples, n_features).
            y: Finite true target values, shape (n_samples,).
            y_grid: The grid to score on; ``None`` for native regression
                scoring.
            names: Names of scores from :data:`lazy.metrics.SCORER_NAMES`.
            unseen: What a classifier does with a label outside
                ``classes_``, as in :meth:`score`.

        Returns:
            The rows' scores with ``point=None``.

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            ValueError: If ``X`` has no rows, a requested score does not
                apply to the fitted task, or native ``nll`` or ``cde_loss``
                meets an atom.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            return self._class_row_scores(X, y, y_grid, names, unseen)
        resolved = [_resolve_regression_score(name) for name in names]
        unique = tuple(dict.fromkeys(resolved))
        X = self._check_features(X)
        y = _inputs.check_target(y, len(X))
        if y_grid is None:
            pits, terms = [], []
            start = 0
            pit_rng = np.random.default_rng(0)
            with _closing_chunks(self._distribution_chunks(X)) as chunks:
                for dist in chunks:
                    stop = start + len(dist)
                    pit, block, _ = metrics_lib._native_row_terms(  # noqa: SLF001 - the metric registry.
                        y[start:stop],
                        dist,
                        unique,
                        allow_atom_nan=False,
                        random_state=pit_rng,
                    )
                    pits.append(pit)
                    terms.append(block)
                    start = stop
            joined = {
                target: np.concatenate([block[target] for block in terms])
                for target in unique
            }
            return RowScores(
                y=y,
                point=None,
                pit=np.concatenate(pits),
                terms={
                    name: joined[target]
                    for name, target in zip(names, resolved, strict=True)
                },
            )
        grid = self._resolve_grid(y_grid)
        pits, terms = [], []
        for rows, raw_pdfs in self._pdf_blocks(X, grid, self._block_size(grid)):
            density = self._checked_densities(
                raw_pdfs, rows.stop - rows.start, grid
            )
            pit, block = metrics_lib._row_terms(y[rows], grid, density, unique)  # noqa: SLF001 - the metric registry.
            pits.append(pit)
            terms.append(block)
        joined = {
            target: np.concatenate([block[target] for block in terms])
            for target in unique
        }
        return RowScores(
            y=y,
            point=None,
            pit=np.concatenate(pits),
            terms={
                name: joined[target]
                for name, target in zip(names, resolved, strict=True)
            },
        )

    def _class_row_scores(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        y_grid: grid_lib.GridLike,
        names: Sequence[str],
        unseen: metrics_lib.Unseen,
    ) -> RowScores:
        """:meth:`_row_scores` of a classifier, resolving scorer names.

        Raises:
            ValueError: If ``y_grid`` is given, a name does not apply to
                these classes (such as ``"rps"`` or ``"crps"`` on nominal
                classes), or a label is outside ``classes_`` under
                ``unseen="raise"``.
        """
        self._refuse_grid(y_grid)
        counterparts = [
            _resolve_class_score(name, ordered=self.ordered_) for name in names
        ]
        unique = tuple(dict.fromkeys(counterparts))
        X = self._check_features(X)
        probabilities = self._checked_class_proba(X)
        codes, _ = metrics_lib._class_rows(  # noqa: SLF001 - the class scores.
            y,
            probabilities,
            self.classes_,
            unseen,
            has_rps="rps" in unique,
        )
        terms = metrics_lib._class_terms(probabilities, codes, unique)  # noqa: SLF001 - the class scores.
        return RowScores(
            y=codes.astype(np.float64),
            point=None,
            pit=np.full(len(codes), np.nan),
            terms={
                name: terms[counterpart]
                for name, counterpart in zip(names, counterparts, strict=True)
            },
        )

    def _has_class_head(self) -> bool:
        """Whether this model classifies, as :meth:`_fit_classes` does."""
        fit_classes = type(self)._fit_classes  # noqa: SLF001 - its own hook.
        return fit_classes is not BaseDensityRegressor._fit_classes

    def _check_task_support(
        self,
        task: str,
        n_classes: int | None = None,
        *,
        ordered: bool = False,
    ) -> None:
        """Checks task and class-limit support before preprocessing or loading.

        Args:
            task: Resolved task, ``"regression"`` or ``"classification"``.
            n_classes: Number of distinct classes for classification, or
                ``None``.
            ordered: Whether the classification target has ordered categories.

        Raises:
            NotImplementedError: If ``task`` is ``"classification"`` and this
                estimator does not classify.
        """
        del n_classes, ordered
        if task == "classification" and not self._has_class_head():
            raise self._class_unsupported_error()

    def _boolean_task(self) -> Literal["regression", "classification"]:
        """The task of a boolean target under ``task="auto"``, with a warning.

        Two classes on a model that classifies; until then, the regression
        on 0 and 1 that lazy 0.7 ran.

        Returns:
            ``"classification"`` or ``"regression"``.
        """
        takes_task = self._takes_task()
        if self._has_class_head():
            advice = (
                "Pass task='regression' to keep that, or "
                "task='classification' to silence this warning."
                if takes_task
                else "Cast y to float to keep that."
            )
            _warnings.warn(
                "y is boolean, so it is read as two classes; lazy 0.7 read "
                f"it as a regression on 0 and 1. {advice}",
                FutureWarning,
            )
            return "classification"
        advice = (
            "Pass task='regression' to keep the regression without this "
            "warning."
            if takes_task
            else "Cast y to float to keep the regression without this warning."
        )
        _warnings.warn(
            f"y is boolean, so {type(self).__name__} reads it as a regression "
            "on 0 and 1 until this model supports classification "
            f"({_CLASSIFICATION_GUIDE}); it will then read it as two classes. "
            f"{advice}",
            FutureWarning,
        )
        return "regression"

    def _takes_task(self) -> bool:
        """Whether this model has a ``task`` parameter."""
        return "task" in self.get_params(deep=False)

    def _requested_task(self) -> str:
        """The ``task`` parameter, ``"auto"`` for a model without one."""
        return getattr(self, "task", "auto")

    def _classifies(self) -> bool:
        """Whether the fitted model is a classifier."""
        return getattr(self, "task_", "regression") == "classification"

    def _checked_class_proba(self, X: pd.DataFrame) -> _typing.FloatArray:
        """Each row's probability of each class, checked and normalized.

        Args:
            X: Validated features, shape (n_samples, n_features).

        Returns:
            The probabilities of :meth:`_categorical`, a writable copy,
            shape (n_samples, ``n_classes_``).
        """
        return self._categorical(X).probabilities.copy()

    def _categorical(
        self, X: pd.DataFrame
    ) -> distributions.CategoricalDistribution:
        """The class distributions of validated features, normalized once.

        A context of one class answers it with probability 1, and runs no
        model.

        Args:
            X: Validated features, shape (n_samples, n_features).

        Returns:
            The distributions, whose probabilities are float64 rows that
            sum to one, in the order of ``classes_``.

        Raises:
            RuntimeError: If the subclass answers with the wrong shape,
                or with probabilities that are negative, not finite or
                all 0 in a row.
        """
        if self.n_classes_ == 1:
            probabilities = np.ones((len(X), 1))
        else:
            probabilities = np.asarray(
                self._predict_class_proba(X), dtype=float
            )
        expected = (len(X), self.n_classes_)
        if probabilities.shape != expected:
            raise RuntimeError(
                f"{type(self).__name__} returned {probabilities.shape}, "
                f"expected {expected}"
            )
        if not (
            np.isfinite(probabilities).all()
            and (probabilities >= 0).all()
            and (probabilities.sum(axis=1) > 0).all()
        ):
            raise RuntimeError(
                f"{type(self).__name__} returned class probabilities that "
                "are negative, not finite, or 0 in every class of a row"
            )
        weights = getattr(self, "class_prior_weights_", None)
        if weights is not None and self.n_classes_ > 1:
            probabilities = _calibration.reweight_prior(probabilities, weights)
        return distributions.CategoricalDistribution(
            probabilities, self.classes_, self.ordered_
        )

    def _class_distribution(
        self, X: _Features
    ) -> distributions.CategoricalDistribution:
        """The class distributions of features, once they are checked."""
        return self._categorical(self._check_features(X))

    def _refuse_grid(self, y_grid: grid_lib.GridLike) -> None:
        """Refuses a grid passed to a classifier."""
        if y_grid is not None:
            raise ValueError(_NO_GRID.format(f"{y_grid=}"))

    def _check_class_method(
        self, method: str | None, *, allow_median: bool = False
    ) -> str:
        """Checks a classifier's point-estimate name."""
        if method is None:
            return "mode"
        if method == "mode" or (
            allow_median and self.ordered_ and method == "median"
        ):
            return method
        allowed = (
            "'mode' or 'median' (for ordered classes)"
            if allow_median and self.ordered_
            else "'mode'"
        )
        raise ValueError(
            f"a classifier predicts with method {allowed}, got {method!r}"
        )

    def _require_ordered(self, method: str) -> None:
        """Refuses ordinal methods on a classifier fitted on nominal classes.

        Raises:
            TypeError: If the fitted classifier's classes are not ordered.
        """
        if not self.ordered_:
            raise TypeError(
                f"{method} needs ordered classes, and this classifier was "
                "fitted on nominal classes; use predict_set instead"
            )

    def _require_classes(self, method: str, instead: str) -> None:
        """Refuses a method of classifiers on a fitted regressor.

        Args:
            method: The method called.
            instead: The regression method that stands for it.

        Raises:
            TypeError: If the model is a regressor.
        """
        if not self._classifies():
            raise TypeError(
                f"{method} is for classifiers, and this model was fitted as "
                f"a regressor; {instead} is its counterpart"
            )

    def _require_numbers(self, method: str) -> None:
        """Refuses a method of a continuous target on a fitted classifier.

        Args:
            method: The method called.

        Raises:
            TypeError: If the model is a classifier.
        """
        if self._classifies():
            ordinal = (
                "; for ordered classes, predict_cdf, predict_quantiles, "
                "predict_interval and predict_pit are available instead"
                if self.ordered_
                else ""
            )
            raise TypeError(
                f"{method} needs a continuous target, and this model was "
                "fitted as a classifier: use predict_proba, predict_set or "
                f"predict_distribution{ordinal}"
            )

    def _distribution_chunks(
        self, X: pd.DataFrame
    ) -> Iterator[distributions.Distribution]:
        """The native distributions of validated features, in chunks of rows.

        A model that predicts its queries a chunk at a time overrides this to
        yield each chunk's distributions as they are predicted, so that a
        caller reducing them holds one chunk at a time; this default yields
        every row's at once.

        Args:
            X: Validated features, shape (n_samples, n_features), with
                n_samples >= 1.

        Yields:
            The distributions of consecutive rows of ``X``, in order.
        """
        if (
            type(self)._predict_distribution  # noqa: SLF001 - checks subclass override.
            is BaseDensityRegressor._predict_distribution
        ):
            for _, density in self._density_blocks(X, self.grid_):
                yield distributions.HistogramDistribution(
                    self.grid_.edges, density * self.grid_.widths
                )
            return
        yield self._predict_distribution(X)

    def _block_size(self, grid: grid_lib.Grid) -> int:
        """Rows per density block for ``grid``, aligned to ``chunk_size``."""
        size = max(1, _BLOCK_BYTES // (8 * grid.n_bins))
        chunk = getattr(self, "chunk_size", None)
        if isinstance(chunk, numbers.Integral) and not isinstance(chunk, bool):
            chunk = int(chunk)
            if chunk > 0:
                size = max(chunk, size - size % chunk)
        return size

    def _density_blocks(
        self, X: pd.DataFrame, grid: grid_lib.Grid
    ) -> Iterator[tuple[slice, _typing.FloatArray]]:
        """Normalized densities of validated features, a block at a time.

        Blocks hold about ``_BLOCK_BYTES`` of densities. When the model
        chunks its own queries (a ``chunk_size`` parameter), a block is a
        whole number of those chunks, so that the backend sees exactly the
        chunks it would have seen without blocking.

        Args:
            X: Validated features, shape (n_samples, n_features).
            grid: The grid to answer on.

        Yields:
            Tuples (rows, density): the slice of ``X`` a block covers, and
            its densities, shape (rows, grid.n_bins).
        """
        size = self._block_size(grid)
        for rows, pdfs in self._pdf_blocks(X, grid, size):
            # Rebound, so that the raw block is freed while the caller works.
            pdfs = self._checked_densities(pdfs, rows.stop - rows.start, grid)
            yield rows, pdfs

    def _pdf_blocks(
        self, X: pd.DataFrame, grid: grid_lib.Grid, size: int
    ) -> Iterator[tuple[slice, _typing.FloatArray]]:
        """Un-normalized densities of validated features, a block at a time.

        This default calls :meth:`_predict_pdf` once per block. A model that
        predicts its queries a chunk at a time overrides it to answer every
        block from one pass over its chunks, under one progress bar.

        Args:
            X: Validated features, shape (n_samples, n_features), with
                n_samples >= 1.
            grid: The grid to answer on.
            size: Rows per block; the last block may hold fewer.

        Yields:
            Tuples (rows, pdfs): the slice of ``X`` a block covers, with an
            explicit start and stop, and its densities, shape
            (rows, grid.n_bins).
        """
        for start in range(0, len(X), size):
            rows = slice(start, min(start + size, len(X)))
            block = X.iloc[rows].reset_index(drop=True)
            yield rows, self._predict_pdf(block, grid)

    def _densities(
        self, X: pd.DataFrame, grid: grid_lib.Grid
    ) -> _typing.FloatArray:
        """Normalized densities of validated features on ``grid``.

        Args:
            X: Validated features, shape (n_samples, n_features).
            grid: The grid to answer on.

        Returns:
            Densities, shape (n_samples, grid.n_bins).

        Raises:
            RuntimeError: If the backend returns densities of the wrong
                shape.
        """
        return self._checked_densities(self._predict_pdf(X, grid), len(X), grid)

    def _checked_densities(
        self, pdfs: npt.ArrayLike, n_rows: int, grid: grid_lib.Grid
    ) -> _typing.FloatArray:
        """``pdfs`` normalized on ``grid``, once their shape is checked.

        Args:
            pdfs: Un-normalized densities from the backend.
            n_rows: The rows they answer.
            grid: The grid they are on.

        Returns:
            Densities, shape (n_rows, grid.n_bins).

        Raises:
            RuntimeError: If ``pdfs`` is not of shape (n_rows, grid.n_bins).
        """
        pdfs = np.asarray(pdfs, dtype=float)
        if pdfs.shape != (n_rows, grid.n_bins):
            raise RuntimeError(
                f"{type(self).__name__} returned {pdfs.shape}, expected"
                f" {(n_rows, grid.n_bins)}"
            )
        return grid.normalize(pdfs)

    @property
    def name_(self) -> str:
        """The label :meth:`evaluate` puts on its row.

        It reads ``"<backend>:<version>"``, or the class name for a subclass
        that is not a registered backend.

        The version is in the label on purpose: a foundation model's version
        is part of the method, so two rows both called ``tabpfn`` that came
        from different checkpoints would be a quietly wrong comparison.
        """
        if self.backend is None:
            return type(self).__name__
        version = getattr(self, "version", None)
        return f"{self.backend}:{version}" if version else self.backend

    def point_estimates(
        self, pdfs: npt.ArrayLike, y_grid: grid_lib.GridLike = None
    ) -> dict[str, _typing.FloatArray]:
        """Every supported reduction of already-computed densities.

        Cheaper than calling :meth:`predict` once per definition, which would
        re-run the model each time.

        Args:
            pdfs: Densities on ``y_grid``, shape (n_samples, n_bins).
            y_grid: The grid they are on; ``None`` for this model's default.

        Returns:
            A dict mapping each name in :data:`POINT_ESTIMATORS` to point
            values, shape (n_samples,).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a classifier.
        """
        validation.check_is_fitted(self)
        self._require_numbers("point_estimates")
        grid = self._resolve_grid(y_grid)
        return metrics_lib.grid_point_estimates(grid, pdfs)

    @property
    def grid(self) -> grid_lib.Grid:
        """This model's default output grid. Available only after ``fit``."""
        validation.check_is_fitted(self, "grid_")
        return self.grid_

    def _resolve_grid(self, y_grid: grid_lib.GridLike) -> grid_lib.Grid:
        """A call-time grid, else this model's default."""
        if isinstance(y_grid, str) and y_grid == grid_lib.NATIVE:
            return self.native_grid
        if y_grid is not None:
            return grid_lib.as_grid(y_grid)
        default = getattr(self, "grid_", None)
        return default if default is not None else self._default_grid()

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restores a pickle, one from before categorical columns included.

        Such a pickle lacks ``categorical_features``, which it gets at its
        default, and, if fitted, ``is_categorical_`` and ``categories_``,
        which it gets as every column numeric, as it was fitted. A pickle
        from before classification lacks ``task``, which it gets at
        ``"auto"``, and, if fitted, ``task_``, which it gets as
        ``"regression"``, as it was fitted.

        Args:
            state: The pickled ``__dict__``.
        """
        names = self._get_param_names()
        if "categorical_features" in names:
            state.setdefault("categorical_features", "from_dtype")
        if "task" in names:
            state.setdefault("task", "auto")
        if "class_prior" in names:
            state.setdefault("class_prior", "context")
        if "n_features_in_" in state:
            state.setdefault("task_", "regression")
        if "n_features_in_" in state and "categories_" not in state:
            n_features = state["n_features_in_"]
            state["is_categorical_"] = np.zeros(n_features, dtype=bool)
            state["categories_"] = [None] * n_features
        super().__setstate__(state)

    def _clear_fitted(self) -> None:
        """Drops every fitted attribute, leaving the estimator unfitted.

        Fitted attributes are those scikit-learn's ``check_is_fitted`` looks
        for: names ending in an underscore, not starting with two.
        """
        for name in [
            name
            for name in vars(self)
            if name.endswith("_") and not name.startswith("__")
        ]:
            delattr(self, name)

    def _ordered_categories(
        self, summary: _unseen.ContextSummary | None
    ) -> dict[int, pd.Index]:
        """Fit-time declared categories for non-nominal ordered columns."""
        if summary is None or not summary.ordered_categories:
            return {}
        return {
            pos: cats
            for pos, cats in summary.ordered_categories.items()
            if not bool(self.is_categorical_[pos])
        }

    def _check_features(self, X: _Features) -> pd.DataFrame:
        """Coerces features to a DataFrame, consistent with those of ``fit``.

        Feature names follow scikit-learn: a predict-time table with the
        same names in another order is reordered, and a named table meeting
        an unnamed fit (or the reverse) is used by position, with a warning.

        Args:
            X: Features, shape (n_samples, n_features), in any form
                :func:`lazy._inputs.to_frame` accepts.

        Returns:
            The features as a DataFrame with a fresh index, float64 with
            categorical columns as their codes unless ``_numeric_features``
            is ``False``. For models with ``_numeric_features = True`` (or
            fitted with feature names), columns are labeled and ordered as at
            fit time. For models with ``_numeric_features = False`` fitted
            without feature names, non-string predict-time labels are kept as
            given, and string-named frames are relabeled ``0, 1, ...`` after
            warning.

        Raises:
            ValueError: If ``X`` has no rows or the wrong number of features.
        """
        frame, named = _inputs.to_frame(X)
        if frame.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {frame.shape[1]} features, but "
                f"{type(self).__name__} is expecting {self.n_features_in_} "
                "features as input"
            )
        self._check_not_empty(frame)
        frame = self._align_to_fit(frame, named)
        summary = getattr(self, "_unseen_summary_", None)
        ordered_cats = self._ordered_categories(summary)
        if not self._numeric_features:
            if summary is not None and not _unseen.is_suppressed():
                _unseen.check_raw_frame(
                    frame,
                    self.categories_,
                    summary,
                    ordered_categories=ordered_cats,
                )
            return frame
        if summary is None or _unseen.is_suppressed():
            return _inputs.numeric_frame(
                frame,
                True,
                self.categories_,
                ordered_categories=ordered_cats,
            )
        unseen_cats: list[tuple[int, npt.NDArray[np.bool_]]] = []
        minmax: list[npt.NDArray[np.float64]] = []
        result = _inputs.numeric_frame(
            frame,
            True,
            self.categories_,
            ordered_categories=ordered_cats,
            unseen_out=unseen_cats,
            minmax_out=minmax,
        )
        _unseen.check_numeric_result(
            frame,
            result,
            summary,
            unseen_cats,
            minmax,
            categories=self.categories_,
            ordered_categories=ordered_cats,
        )
        return result

    def _check_not_empty(self, X: pd.DataFrame) -> None:
        """Refuses a table with no rows, as scikit-learn does.

        Args:
            X: Features as ``_inputs.to_frame`` returns them, shape
                (n_samples, n_features).
        """
        if X.empty:
            raise ValueError(
                f"Found array with 0 sample(s) (shape={X.shape}) while a "
                f"minimum of 1 is required by {type(self).__name__}."
            )

    def _align_to_fit(self, frame: pd.DataFrame, named: bool) -> pd.DataFrame:
        """Labels and orders predict-time columns against ``fit``.

        Reads ``feature_names_in_`` from this object only, never through a
        wrapper's attribute delegation. When ``feature_names_in_`` is unset,
        estimators with ``_numeric_features = True`` relabel columns to
        ``x0, x1, ...``; those with ``_numeric_features = False`` keep
        non-string predict-time labels as given and relabel string-named
        frames to ``0, 1, ...`` after warning.
        """
        fitted = vars(self).get("feature_names_in_")
        if fitted is None:
            if named:
                _warnings.warn(
                    f"X has feature names, but {type(self).__name__} was "
                    "fitted without feature names; using columns by position",
                    _warnings.LazyWarning,
                )
            if self._numeric_features:
                frame.columns = _inputs._default_names(frame.shape[1])  # noqa: SLF001 - shared placeholder names.
            elif named:
                frame = frame.set_axis(range(frame.shape[1]), axis=1)
            return frame
        if not named:
            _warnings.warn(
                "X does not have valid feature names, but "
                f"{type(self).__name__} was fitted with feature names; using "
                "columns by position",
                _warnings.LazyWarning,
            )
            frame.columns = list(fitted)
            return frame
        names = np.asarray(frame.columns, dtype=object)
        if np.array_equal(names, fitted):
            return frame
        if set(names) == set(fitted):
            return frame[list(fitted)]
        raise ValueError(
            "feature names differ from those seen during fit:\n"
            f"  fitted:    {list(fitted)}\n"
            f"  predicted: {list(names)}"
        )


def default_grid(low: float, high: float) -> grid_lib.Grid:
    """The grid of a model without one, for targets between two values.

    Args:
        low: The smallest target.
        high: The largest target.

    Returns:
        :data:`DEFAULT_N_BINS` uniform bins over ``[low, high]``, widened by
        :data:`DEFAULT_PADDING` of that range on each side.
    """
    pad = DEFAULT_PADDING * (high - low) or DEFAULT_PADDING
    return grid_lib.Grid.linear(
        low - pad, high + pad, DEFAULT_N_BINS, normalization="trapezoid"
    )


_NATIVE_POINT_ESTIMATORS = frozenset({"mean", "median"})


@contextlib.contextmanager
def _closing_chunks(
    chunks: Iterator[distributions.Distribution],
) -> Iterator[Iterator[distributions.Distribution]]:
    """Closes generator chunks on exit while accepting plain iterators."""
    try:
        yield chunks
    finally:
        close = getattr(chunks, "close", None)
        if callable(close):
            close()


def _native_point_estimate(
    dist: distributions.Distribution, method: str
) -> _typing.FloatArray:
    """One native point summary of ``dist``, matching ``grid=None`` predict."""
    return dist.median() if method == "median" else dist.mean()


def _resolve_regression_score(name: str) -> str:
    """Resolves a scorer name for a fitted regressor."""
    if name == "auto":
        return "crps"
    if name in metrics_lib.DENSITY_SCORES:
        return name
    if name in metrics_lib.CLASS_SCORES:
        raise ValueError(
            f"score {name!r} is for classification and does not apply to "
            "regression"
        )
    raise ValueError(
        f"score must be one of {metrics_lib.SCORER_NAMES}: score={name!r}"
    )


def _resolve_class_score(name: str, *, ordered: bool) -> str:
    """Resolves a scorer name for a fitted classifier."""
    if name == "auto":
        return "rps" if ordered else "brier"
    if name == "rps":
        if not ordered:
            raise ValueError(
                "score 'rps' needs ordered classes; this classifier has "
                "nominal classes"
            )
        return "rps"
    if name == "crps":
        if not ordered:
            raise ValueError(
                "score 'crps' maps to 'rps' for classification, which needs "
                "ordered classes; this classifier has nominal classes"
            )
        return "rps"
    if name in metrics_lib.CLASS_SCORES:
        return name
    if name in metrics_lib.CLASS_COUNTERPARTS:
        return metrics_lib.CLASS_COUNTERPARTS[name]
    raise ValueError(
        f"score must be one of {metrics_lib.SCORER_NAMES}: score={name!r}"
    )


def _check_method(method: str) -> str:
    """Validates a point-estimate name, naming the alternatives if wrong."""
    if method not in POINT_ESTIMATORS:
        raise ValueError(
            f"method must be one of {POINT_ESTIMATORS}, got {method!r}"
        )
    return method
