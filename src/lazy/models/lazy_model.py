# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""One entry point for every backend, chosen by name.

:class:`LazyModel` is the class most code should use. It takes the backend
name as its first argument and forwards everything else to that backend, so
switching between them is a string change rather than an import change::

    model = LazyModel("tabfm", n_estimators=4, n_dither=3)
    model = LazyModel("tabicl", n_estimators=8)
    model = LazyModel("tabpfn", n_estimators=8)
    model = LazyModel("limix", n_estimators=8)
    model = LazyModel("kumo", n_estimators=8)
    model = LazyModel("causilo", n_estimators=8)
    model = LazyModel("exaone", n_estimators=8)
    model = LazyModel("tabpoint", n_estimators=8)

    model.fit(X_train, y_train)
    pdfs = model.predict_proba(X_test, y_grid)
    y_pred = model.predict(X_test, method="median")

The concrete classes (:class:`lazy.models.tabfm.TabFMHistogram`,
:class:`lazy.models.tabicl.TabICLQuantile`,
:class:`lazy.models.tabpfn.TabPFNBarDistribution`,
:class:`lazy.models.limix.LimiXBarDistribution`,
:class:`lazy.models.kumo.KumoQuantile`,
:class:`lazy.models.causilo.CausiloQuantile`,
:class:`lazy.models.exaone.EXAONEQuantile`,
:class:`lazy.models.tabpoint.TabPOINTQuantile`) remain importable and behave
identically -- a fitted ``LazyModel`` holds one as ``estimator_`` and delegates
to it. Use the concrete class when you want its parameters documented at your
fingertips; use ``LazyModel`` when the backend is a configuration value, which
is the usual case in a benchmark loop or a config file.

Constructing a model does nothing but store its arguments, as scikit-learn
requires: no weights are downloaded, no GPU is touched, the backend package is
not imported and nothing is validated. The backend is built, and an unknown
backend name or a parameter it does not take is reported, at ``fit``.
"""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
import contextvars
import inspect
from typing import Any, ClassVar, NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
    from lazy.encoders import _schema

import numpy as np
import pandas as pd
from sklearn import base as sklearn_base

from lazy import _inputs
from lazy import _typing
from lazy import _unseen
from lazy import _warnings
from lazy import base
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics
from lazy.models import _hub
from lazy.models import registry

__all__ = ["LazyClassifier", "LazyModel"]

# Estimators currently being fitted as the final step of a LazyPipeline, where
# automatic Tabularizer routing must not run.
_SUPPRESSED_AUTO_ROUTING: contextvars.ContextVar[frozenset[int]] = (
    contextvars.ContextVar("_SUPPRESSED_AUTO_ROUTING", default=frozenset())
)


@contextlib.contextmanager
def _suppress_auto_routing(estimator: Any) -> Iterator[None]:
    """Disables automatic routing for ``estimator`` (by ``id``) here."""
    token = _SUPPRESSED_AUTO_ROUTING.set(
        _SUPPRESSED_AUTO_ROUTING.get() | {id(estimator)}
    )
    try:
        yield
    finally:
        _SUPPRESSED_AUTO_ROUTING.reset(token)


class LazyModel(base.BaseDensityRegressor):
    """A model addressed by backend name.

    On a table whose columns include inferred items (such as unambiguous
    ``(H, W, C)`` images, PIL images, or prose text), :meth:`fit` reuses
    ``Tabularizer`` inference and builds
    ``make_pipeline(Tabularizer(), delegate)`` automatically, exposing
    the fitted pipeline as ``pipeline_``, the transformer as ``tabularizer_``,
    and the resolved schema as :attr:`schema_`. A table of scalar columns goes
    straight to the backend. For inferred prose text, the ``encoders`` extra
    routes to the default text encoder (``text_pretrained``) with a
    :class:`~lazy.LazyWarning` (naming column, network, one-time download for
    pretrained encoders, and opt-out); without the extra, prose stays
    categorical with a :class:`~lazy.LazyWarning` naming
    ``lazy-tfm[encoders]`` (or raises ``ImportError`` when
    ``categorical_features=None``). Under
    ``categorical_features="from_dtype"``, undeclared string/object columns
    inferred as categorical are cast to pandas ``category`` dtype with a
    :class:`~lazy.LazyWarning` carrying any schema notices for those columns.
    Inferred image/array columns without the extra raise ``ImportError`` with
    the install hint. Opt out with pandas ``category`` dtype,
    ``categorical_features=None`` or an explicit list/mask, or an explicit
    :class:`~lazy.Tabularizer`.

    The backend's parameters are reachable by ordinary attribute access, and
    after ``fit`` so are its fitted attributes (``inference_``,
    ``regressor_``, ...), so ``model.n_estimators`` and ``model.inference_``
    work without reaching into ``estimator_`` yourself.

    ``get_params`` lists ``model``, ``y_grid`` and every parameter of the
    chosen backend, flattened, so :func:`sklearn.base.clone` and the search
    objects work with no prefix: ``GridSearchCV(model, {"n_dither": [1, 3]})``.

    Args:
        model: Which backend to use; one of :func:`lazy.list_estimators`,
            by default ``"tabpfn"`` (at its default version, TabPFN-3.5).
            Most backends want a GPU: on a machine where PyTorch sees no
            CUDA or MPS device, ``device="auto"`` falls back to the CPU and
            ``fit`` warns unless the backend is CPU-friendly (``"tabicl"``)
            or runs a CPU-friendly version (``"kumo"`` at
            ``version="v1-small"``, ``"tabpfn"`` at ``version="v3.5-fast"``,
            ``"causilo"`` at ``version="v1.0"``). ``"tabfm"`` builds the
            density from a hierarchy of in-context classifiers, ``"tabicl"``,
            ``"kumo"``, ``"causilo"`` and ``"exaone"`` from a quantile
            regression head, ``"tabpoint"`` from the weights it gives the
            context rows, ``"tabpfn"`` and ``"limix"`` from the bucket masses
            TabPFN and LimiX-2 predict natively.
        y_grid: Default output grid for this model: a
            :class:`lazy.grid.Grid`, an array of bin centers, or ``None``
            for the backend's native grid (its ``native_grid_`` after fit).
            Every prediction method takes a ``y_grid`` that overrides it
            per call.
        **params: Passed straight to the backend's constructor. See
            :class:`lazy.models.tabfm.TabFMHistogram`,
            :class:`lazy.models.tabicl.TabICLQuantile`,
            :class:`lazy.models.tabpfn.TabPFNBarDistribution`,
            :class:`lazy.models.limix.LimiXBarDistribution`,
            :class:`lazy.models.kumo.KumoQuantile`,
            :class:`lazy.models.causilo.CausiloQuantile`,
            :class:`lazy.models.exaone.EXAONEQuantile` and
            :class:`lazy.models.tabpoint.TabPOINTQuantile` for what each
            accepts; a name the backend does not take raises ``TypeError``
            at ``fit``, naming the class.

    Attributes:
        estimator_: The fitted backend every prediction is delegated to, a
            :class:`lazy.base.BaseDensityRegressor`.
        pipeline_: The fitted :class:`~lazy.pipeline.LazyPipeline` when
            :meth:`fit` automatically inserted a :class:`~lazy.Tabularizer`
            for inferred item columns; absent on purely tabular fits.
        tabularizer_: The fitted :class:`~lazy.Tabularizer` step of
            ``pipeline_``; absent on purely tabular fits.

    Examples:
        >>> model = LazyModel("tabfm", n_estimators=4, n_dither=3)
        >>> model.name_
        'tabfm:v1.0'
        >>> model.n_dither
        3
        >>> LazyModel("tabicl", n_estimators=16).get_params()["n_estimators"]
        16
        >>> LazyModel("tabpfn", version="v2.5").name_
        'tabpfn:v2.5'
    """

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        model: str = "tabpfn",
        *,
        y_grid: grid_lib.GridLike = None,
        **params: Any,
    ):
        self.model = model
        self.y_grid = y_grid
        # The backend's own parameters, exactly as given. They cannot be
        # attributes of their own: scikit-learn allows only names from this
        # signature, and which names a backend takes depends on `model`.
        self._params = params

    # -- naming ------------------------------------------------------------

    @property
    def name_(self) -> str:
        """The name asked for and its version, as ``"<backend>:<version>"``.

        Built from ``self.model`` rather than delegated, so the label is the
        name the caller used; the version is appended because a row saying
        only ``tabpfn`` would not say which model produced it. A backend with
        no ``version`` parameter is labeled by name alone.
        """
        version = self.get_params().get("version")
        return f"{self.model}:{version}" if version else str(self.model)

    # Parameters the repr leaves out at these values, beside the backend's
    # defaults.
    _repr_defaults: ClassVar[dict[str, Any]] = {}

    def __repr__(self) -> str:
        defaults = {
            **(_backend_defaults(self.model) or {}),
            **self._repr_defaults,
        }
        params = {
            k: v
            for k, v in sorted(self._params.items())
            if not _is_default(v, defaults, k)
        }
        if self.y_grid is not None:
            params = {"y_grid": self.y_grid, **params}
        inner = ", ".join(f"{k}={v!r}" for k, v in params.items())
        return (
            f"{type(self).__name__}({self.model!r}"
            f"{', ' + inner if inner else ''})"
        )

    # -- delegation --------------------------------------------------------

    def _inferred_items(  # noqa: GS030 - scikit-learn's X.
        self, X: Any
    ) -> _InferredColumns | None:
        """Returns inferred schema details, or ``None`` for scalar bypass.

        Returns ``None`` when automatic routing is suppressed (inside a
        :class:`~lazy.pipeline.LazyPipeline`), on purely scalar tables, and
        when inference finds no undeclared item or string-categorical columns.
        Never instantiates or imports an encoder so backend validation runs
        first.
        """
        if id(self) in _SUPPRESSED_AUTO_ROUTING.get():
            return None
        frame, named = _inputs.to_frame(X)
        if frame.empty:
            return None
        raw_cat = getattr(self, "categorical_features", "from_dtype")
        is_categorical = _inputs.categorical_mask(raw_cat, frame, named)
        dtypes = frame.dtypes
        if all(
            is_categorical[i] or _inputs.is_scalar_dtype(dtypes.iloc[i])
            for i in range(frame.shape[1])
        ):
            return None
        from lazy.encoders import _schema  # noqa: PLC0415 - defer.

        declared: dict[Any, str] = {}
        for i in range(frame.shape[1]):
            if is_categorical[i] and not _inputs.is_scalar_dtype(
                dtypes.iloc[i]
            ):
                declared[frame.columns[i]] = "categorical"
        schema, notices = _schema._infer_with_kinds(  # noqa: SLF001 - shared schema logic.
            frame, columns=declared or None
        )
        inferred_items: list[tuple[int, Any]] = []
        inferred_categoricals: list[tuple[int, Any]] = []
        from_dtype = _is_from_dtype(raw_cat)
        for pos, col in enumerate(schema.columns):
            if col.declared or col.dropped:
                continue
            if col.encoder is not None:
                inferred_items.append((pos, col))
            elif (
                from_dtype
                and col.role == "categorical"
                and not _inputs.is_scalar_dtype(dtypes.iloc[pos])
            ):
                inferred_categoricals.append((pos, col))
        if not inferred_items and not inferred_categoricals:
            return None
        cat_keys = {
            _schema.column_key(col.name) for _, col in inferred_categoricals
        }
        cat_warnings = tuple(msg for key, _, msg in notices if key in cat_keys)
        return _InferredColumns(
            frame,
            named,
            raw_cat,
            is_categorical,
            declared,
            inferred_items,
            inferred_categoricals,
            cat_warnings,
        )

    def fit(self, X: Any, y: Any) -> LazyModel:  # noqa: GS030 - scikit-learn's X, y.
        """Fits directly on tabular data, or via ``Tabularizer`` on items.

        Reuses :class:`~lazy.Tabularizer` schema inference on tables with
        undeclared item columns (such as unambiguous ``(H, W, C)`` images,
        PIL images, or prose text) or undeclared low-cardinality string
        columns. A table of scalar columns goes straight to the backend.
        Inferred prose text routes to ``text_pretrained`` with a
        :class:`~lazy.LazyWarning` when the ``encoders`` extra is installed,
        or stays categorical with a :class:`~lazy.LazyWarning` naming
        ``lazy-tfm[encoders]`` when absent; inferred image/array columns
        without the extra raise ``ImportError`` with the install hint. Opt out
        with pandas ``category`` dtype, explicit ``categorical_features``, or
        an explicit :class:`~lazy.Tabularizer`. Backend name, parameters, and
        ``task`` are validated before any encoder loads weights.

        Args:
            X: Features, shape (n_samples, n_features), as a table or array.
            y: Target values or class labels, shape (n_samples,).

        Returns:
            This fitted estimator.

        Raises:
            ImportError: If inferred non-text item columns require the
                ``lazy-tfm[encoders]`` extra and it is not installed.
        """
        self._clear_fitted()
        found = self._inferred_items(X)
        if found is None:
            super().fit(X, y)
            return self
        (
            frame,
            named,
            raw_cat,
            is_categorical,
            declared,
            inferred_items,
            inferred_categoricals,
            schema_warnings,
        ) = found
        try:
            # Validate backend name, params, and task before touching encoders.
            requested = self._requested_task()
            if not (isinstance(requested, str) and requested in _inputs.TASKS):
                raise ValueError(
                    f"task must be one of {_inputs.TASKS}: task={requested!r}"
                )
            self._build()
            plan = _build_auto_plan(inferred_items)
            if plan.unavailable_non_text:
                col_desc = ", ".join(
                    f"{col.name!r} ({col.role}, {col.encoder})"
                    for _, col, _ in plan.unavailable_non_text
                )
                first_err = plan.unavailable_non_text[0][2]
                raise ImportError(
                    f"inferred item column(s) {col_desc} require optional"
                    " encoder dependencies: install with"
                    " pip install 'lazy-tfm[encoders]', or pass an explicit"
                    " lazy.Tabularizer with a classical encoder"
                ) from first_err
            if plan.fallback_text and raw_cat is None:
                names = ", ".join(
                    repr(col.name) for _, col in plan.fallback_text
                )
                raise ImportError(
                    f"inferred prose text column(s) {names} require optional"
                    " package 'lazy-tfm[encoders]' (install with pip install"
                    " 'lazy-tfm[encoders]'); categorical_features=None"
                    " disables the categorical fallback"
                )
            cast_cols = [*inferred_categoricals]
            if inferred_categoricals:
                cat_names = ", ".join(
                    repr(col.name) for _, col in inferred_categoricals
                )
                notice_tail = (
                    f" ({'; '.join(schema_warnings)})"
                    if schema_warnings
                    else ""
                )
                _warnings.warn(
                    f"inferred categorical column(s) {cat_names} are cast to"
                    f" pandas 'category' dtype{notice_tail}. Opt out by"
                    " casting with .astype('category'), passing"
                    " categorical_features=None, or passing an explicit"
                    " categorical_features list/mask",
                    _warnings.LazyWarning,
                )
            if plan.fallback_text:
                names = ", ".join(
                    repr(col.name) for _, col in plan.fallback_text
                )
                _warnings.warn(
                    f"inferred prose text column(s) {names} stay categorical"
                    " because optional package 'lazy-tfm[encoders]' is not"
                    " installed (install with pip install 'lazy-tfm[encoders]'"
                    " to embed text). Opt out by casting with"
                    " .astype('category') or passing an explicit"
                    " lazy.Tabularizer",
                    _warnings.LazyWarning,
                )
                cast_cols.extend(plan.fallback_text)
            X_in: Any = X
            X_fit: pd.DataFrame | None = None
            raw_is_cat = is_categorical.copy() if cast_cols else is_categorical
            if cast_cols:
                X_fit = frame.copy()
                for pos, _ in cast_cols:
                    X_fit.isetitem(pos, pd.Categorical(X_fit.iloc[:, pos]))
                    raw_is_cat[pos] = True
                X_in = X_fit
            if not plan.available_non_text and not plan.available_text:
                # _inferred_items ruled out all-scalar tables, and neither
                # available_* list is set, so cast_cols (hence X_fit) is set.
                assert X_fit is not None
                if _is_explicit_cat(raw_cat):
                    self._fit_tabular(X_fit, y, categorical_features=raw_is_cat)
                else:
                    super().fit(X_fit, y)
                return self
            if plan.available_text:
                details = ", ".join(
                    f"{col.name!r} -> {col.encoder} (network {net!r})"
                    for _, col, net, _ in plan.available_text
                )
                download_note = (
                    "; weights undergo a one-time download if not cached"
                    if any(
                        is_pretrained
                        for _, _, _, is_pretrained in plan.available_text
                    )
                    else ""
                )
                _warnings.warn(
                    f"auto-routing inferred text column(s) {details}"
                    f"{download_note}. Opt out by casting with"
                    " .astype('category') or passing an explicit"
                    " lazy.make_pipeline(lazy.Tabularizer(...), ...)",
                    _warnings.LazyWarning,
                )
            from lazy import pipeline  # noqa: PLC0415 - defer import.
            from lazy.encoders import tabularizer  # noqa: PLC0415 - defer.

            tab_columns: dict[Any, str] = dict(declared)
            for pos, _ in cast_cols:
                tab_columns[frame.columns[pos]] = "categorical"
            delegate_params = dict(self._params)
            if _is_explicit_cat(raw_cat):
                encoded_positions = {
                    pos for pos, _ in plan.available_non_text
                } | {pos for pos, _, _, _ in plan.available_text}
                # Pass exact post-Tabularizer remainder names so unmarked
                # categoricals fail consistently and int/bool/ordered explicit
                # categoricals are preserved.
                if X_fit is None and not named:
                    X_in = frame
                delegate_params["categorical_features"] = [
                    f"remainder__{frame.columns[i]}"
                    for i in range(frame.shape[1])
                    if raw_is_cat[i] and i not in encoded_positions
                ]
            delegate = type(self)(
                self.model, y_grid=self.y_grid, **delegate_params
            )
            pipe = pipeline.make_pipeline(
                tabularizer.Tabularizer(columns=tab_columns or None), delegate
            )
            warning_ctx = (
                tabularizer._suppress_inferred_warning(  # noqa: SLF001 - single warning per text column.
                    [col.name for _, col, _, _ in plan.available_text]
                )
                if plan.available_text
                else contextlib.nullcontext()
            )
            with warning_ctx:
                pipe.fit(X_in, y)
            cat_frame = X_fit if X_fit is not None else frame
            categories = _inputs.fit_categories(cat_frame, raw_is_cat)
            self._unseen_summary_ = _unseen.fit_summary(
                cat_frame,
                raw_is_cat,
                categories,
                named=named,
                numeric_values=None,
            )
            self.pipeline_ = pipe
            self.tabularizer_ = pipe.steps[0][1]
            self.estimator_ = delegate.__dict__["estimator_"]
            self.n_features_in_ = int(frame.shape[1])
            if named:
                self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
            self.is_categorical_ = raw_is_cat
            self.categories_ = categories
            self.task_ = delegate.task_
            if self.task_ == "classification":
                for attr in (
                    "classes_",
                    "n_classes_",
                    "ordered_",
                    "context_prior_",
                    "class_prior_weights_",
                    "_fit_class_prior_",
                ):
                    if attr in vars(delegate):
                        setattr(self, attr, vars(delegate)[attr])
            else:
                self.y_range_ = delegate.y_range_
                self.grid_ = delegate.grid_
        except Exception:
            self._clear_fitted()
            raise
        self.is_fitted_ = True
        return self

    def _check_features(self, X: Any) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X.
        """Validates features, transforming through ``pipeline_`` when set."""
        state = vars(self)
        if "pipeline_" not in state:
            return super()._check_features(X)
        frame, named = _inputs.to_frame(X)
        self._check_not_empty(frame)
        summary = state.get("_unseen_summary_")
        if summary is not None and not _unseen.is_suppressed():
            aligned = self._align_to_fit(frame, named)
            _unseen.check_raw_frame(
                aligned,
                state["categories_"],
                summary,
                ordered_categories=self._ordered_categories(summary),
            )
        pipe = state["pipeline_"]
        with _unseen.suppress():
            transformed = pipe._features(X)  # noqa: SLF001 - match explicit pipeline.
            return pipe[-1]._check_features(transformed)  # noqa: SLF001 - delegate validation.

    @property
    def schema_(self) -> _schema.Schema:
        """The resolved :class:`~lazy.encoders.Schema` of an auto-built fit.

        Raises:
            AttributeError: If unfitted or fitted without an automatic
                :class:`~lazy.Tabularizer`.
        """
        state = self.__dict__
        if "tabularizer_" not in state:
            raise AttributeError(
                f"{type(self).__name__} has no schema_: fit on a table with"
                " inferred item columns to build a Tabularizer"
            )
        return state["tabularizer_"].schema_

    def _fit(self, X: pd.DataFrame, y: _typing.FloatArray) -> None:
        self._fit_backend(X, y, {})

    def _fit_classes(self, X: pd.DataFrame, y: _typing.IntArray) -> None:
        # The backend gets the codes, as classes whatever their type; this
        # wrapper keeps the labels and applies any non-"context" class_prior.
        params: dict[str, Any] = {"task": "classification"}
        if "class_prior" in self._build().get_params(deep=False):
            params["class_prior"] = "context"
        self._fit_class_prior_ = getattr(self, "class_prior", "context")
        self._fit_backend(X, y, params)

    @property
    def provenance_(self) -> dict[str, Any]:
        """The fitted backend's ``provenance_``, with wrapper overrides.

        On auto-built pipeline fits, adds a flat ``"steps"`` key listing the
        pipeline step names (unlike ``pipeline_.provenance_``, which nests
        ``"steps"`` and ``"model"``).

        Raises:
            AttributeError: If unfitted or the backend sets no
                ``provenance_``.
        """
        state = self.__dict__
        if "estimator_" not in state or not hasattr(
            state["estimator_"], "provenance_"
        ):
            raise AttributeError(
                f"neither {type(self).__name__} nor its backend has provenance_"
            )
        provenance = dict(state["estimator_"].provenance_)
        if "pipeline_" in state:
            provenance["steps"] = state["pipeline_"]._step_names()  # noqa: SLF001 - match pipeline provenance.
        if self._classifies():
            prior = state.get("_fit_class_prior_")
            if prior is None:
                prior = state.get("_fit_class_prior")
            if prior is None:
                prior = getattr(self, "class_prior", "context")
            provenance["class_prior"] = prior
        return provenance

    def _fit_backend(
        self,
        X: pd.DataFrame,
        y: _typing.FloatArray | _typing.IntArray,
        params: dict[str, Any],
    ) -> None:
        """Builds the backend, with ``params`` over this model's, and fits it.

        Args:
            X: Validated features, shape (n_samples, n_features).
            y: The targets, or the classes' codes, shape (n_samples,).
            params: Parameters to set on the backend before it fits.
        """
        estimator = self._build()
        # The backend gets this wrapper's codes, and which columns hold them.
        if "categorical_features" in estimator.get_params(deep=False):
            estimator.set_params(categorical_features=self.is_categorical_)
        estimator.set_params(**params)
        # Unnamed features reach the backend unnamed, so that its fitted
        # attributes (and hence this wrapper's) keep scikit-learn's meaning.
        named = "feature_names_in_" in vars(self)
        estimator.fit(X if named else X.to_numpy(), y)
        # Only once it is fitted, so that a failed fit never leaves an
        # unfitted backend to delegate to.
        self.estimator_ = estimator

    def _has_class_head(self) -> bool:
        """Whether the backend classifies."""
        return self._build()._has_class_head()  # noqa: SLF001 - its own hook.

    def _check_task_support(
        self,
        task: str,
        n_classes: int | None = None,
        *,
        ordered: bool = False,
    ) -> None:
        """Delegates pre-fit task and class-limit checks to the backend."""
        self._build()._check_task_support(  # noqa: SLF001 - delegate.
            task, n_classes, ordered=ordered
        )

    def _predict_class_proba(self, X: pd.DataFrame) -> _typing.FloatArray:
        return self.estimator_._predict_class_proba(X)  # noqa: SLF001 - delegate.

    def _predict_pdf(
        self, X: pd.DataFrame, grid: grid_lib.Grid
    ) -> _typing.FloatArray:
        # Validation already ran in this wrapper, so the backend's hook is
        # called directly rather than through its public method.
        return self.estimator_._predict_pdf(X, grid)  # noqa: SLF001 - delegate.

    def _density_blocks(
        self, X: pd.DataFrame, grid: grid_lib.Grid
    ) -> Iterator[tuple[slice, _typing.FloatArray]]:
        """The backend's densities a block at a time, under its one bar."""
        return self.estimator_._density_blocks(X, grid)  # noqa: SLF001 - delegate.

    def _predict_distribution(
        self, X: pd.DataFrame
    ) -> distributions.Distribution:
        return self.estimator_._predict_distribution(X)  # noqa: SLF001 - delegate.

    def _distribution_chunks(
        self, X: pd.DataFrame
    ) -> Iterator[distributions.Distribution]:
        return self.estimator_._distribution_chunks(X)  # noqa: SLF001 - delegate.

    def _default_grid(self) -> grid_lib.Grid:
        # The backend has already resolved its default (native or not).
        return self.estimator_.grid_

    def _build(self) -> base.BaseDensityRegressor:
        """Returns the unfitted backend these parameters describe, validated.

        Raises:
            UnknownNameError: If ``model`` is not a registered backend.
            TypeError: If the backend does not take one of the parameters.
        """
        if self.model not in registry.ESTIMATORS:
            raise _hub.unknown_name(
                "backend",
                self.model,
                registry.list_estimators(),
                argument="model",
            )
        cls = registry.ESTIMATORS[self.model]
        defaults = _constructor_defaults(cls)
        unknown = sorted(set(self._params) - set(defaults))
        if unknown:
            raise TypeError(
                f"{cls.__name__} does not take "
                f"{', '.join(map(repr, unknown))}; "
                f"its parameters are {sorted(defaults)}"
            )
        return cls(y_grid=self.y_grid, **self._params)

    def __getattr__(self, name: str) -> Any:
        """Exposes the backend's parameters and fitted attributes.

        Only reached for names this object does not define. Reads
        ``__dict__`` directly, so that a half-built object -- during
        unpickling, say -- raises ``AttributeError`` rather than recursing.

        Args:
            name: The attribute looked up.

        Returns:
            For a backend parameter, its value as last given (by the
            constructor or :meth:`set_params`), or its default -- even after
            ``fit``, so a parameter set since reads back as set. For
            anything else, the fitted backend's attribute.

        Raises:
            AttributeError: If neither this object nor its backend has it.
        """
        state = self.__dict__
        if (
            name.startswith("_")
            or "model" not in state
            or "_params" not in state
        ):
            raise AttributeError(name)
        if name in state["_params"]:
            return state["_params"][name]
        defaults = _backend_defaults(state["model"]) or {}
        if name in defaults:
            return defaults[name]
        if "estimator_" in state:
            try:
                return getattr(state["estimator_"], name)
            except AttributeError:
                pass
        backend = registry.ESTIMATORS.get(state["model"])
        if backend is None:
            raise AttributeError(f"LazyModel has no attribute {name!r}")
        raise AttributeError(
            f"neither LazyModel nor {backend.__name__} has attribute {name!r}"
        )

    # -- scikit-learn parameter protocol -----------------------------------
    #
    # `BaseEstimator` reads parameter names off `__init__`, which here ends in
    # `**params` and so would hide every backend parameter from `get_params`,
    # breaking `clone` and every search object. Both methods are therefore
    # implemented directly, flattening the backend's parameters into this
    # one's.

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Returns ``model`` and ``y_grid`` plus everything the backend takes.

        Args:
            deep: Accepted for scikit-learn compatibility and ignored: the
                backend's parameters are always flattened into this model's.

        Returns:
            Parameter name to value, the backend's defaults filled in.
        """
        del deep  # Unused; there are no nested estimators to descend into.
        params: dict[str, Any] = {"model": self.model}
        params.update(_backend_defaults(self.model) or {})
        params.update(self._params)
        params["y_grid"] = self.y_grid
        return params

    def set_params(self, **params: Any) -> LazyModel:
        """Sets parameters, carrying what it can over when ``model`` changes.

        Switching backend keeps every parameter set so far that the new
        backend also takes -- except ``version``, which names the old
        backend's weights -- and drops the rest; a value equal to the old
        backend's default is not carried either, so the new backend's own
        default applies. The other parameters of this call are then set
        on top. So a search over ``{"model": [...]}`` keeps the fixed
        settings it was given (``n_estimators``, ``device``, ...) for every
        backend it tries.

        Args:
            **params: New values for ``model``, ``y_grid`` or any parameter
                of the backend.

        Returns:
            This model.

        Raises:
            ValueError: If the backend does not take one of ``params``.
        """
        if "y_grid" in params:
            self.y_grid = params.pop("y_grid")
        model = params.pop("model", self.model)
        # `is` first, since == is elementwise for an array.
        if model is not self.model and not (
            isinstance(model, str) and model == self.model
        ):
            old_defaults = _backend_defaults(self.model) or {}
            new_defaults = _backend_defaults(model)
            kept = {
                name: value
                for name, value in self._params.items()
                if name != "version"
                and (new_defaults is None or name in new_defaults)
                and not _is_default(value, old_defaults, name)
            }
            self.model = model
            self._params = kept
        defaults = _backend_defaults(self.model)
        if defaults is not None:
            for name in params:
                if name not in defaults:
                    valid = sorted(["model", "y_grid", *defaults])
                    raise ValueError(
                        f"invalid parameter {name!r} for "
                        f"LazyModel({self.model!r}); "
                        f"valid parameters are {valid}"
                    )
        self._params = {**self._params, **params}
        return self


class _InferredColumns(NamedTuple):
    """Schema details returned by :meth:`LazyModel._inferred_items`."""

    frame: pd.DataFrame
    named: bool
    raw_cat: Any
    is_categorical: np.ndarray
    declared: dict[Any, str]
    inferred_items: list[tuple[int, Any]]
    inferred_categoricals: list[tuple[int, Any]]
    schema_warnings: tuple[str, ...]


class _AutoPlan(NamedTuple):
    """Inferred routing plan for :meth:`LazyModel.fit`."""

    unavailable_non_text: list[tuple[int, Any, ImportError]]
    available_text: list[tuple[int, Any, str, bool]]
    fallback_text: list[tuple[int, Any]]
    available_non_text: list[tuple[int, Any]]


def _is_from_dtype(raw_cat: Any) -> bool:
    """Whether ``categorical_features`` is the literal ``"from_dtype"``."""
    return isinstance(raw_cat, str) and raw_cat == "from_dtype"


def _is_explicit_cat(raw_cat: Any) -> bool:
    """Whether ``categorical_features`` is an explicit list, mask, or array."""
    return raw_cat is not None and not _is_from_dtype(raw_cat)


def _build_auto_plan(inferred_items: list[tuple[int, Any]]) -> _AutoPlan:
    """Partitions inferred item columns by role and extra availability."""
    unavailable_non_text: list[tuple[int, Any, ImportError]] = []
    available_text: list[tuple[int, Any, str, bool]] = []
    fallback_text: list[tuple[int, Any]] = []
    available_non_text: list[tuple[int, Any]] = []
    for pos, col in inferred_items:
        encoder_name = str(col.encoder)
        ok, err, network, is_pretrained = _check_encoder_available(encoder_name)
        if ok:
            if col.role == "text":
                available_text.append((pos, col, network, is_pretrained))
            else:
                available_non_text.append((pos, col))
        elif col.role == "text":
            fallback_text.append((pos, col))
        else:
            missing = err or ImportError(
                "install with: pip install 'lazy-tfm[encoders]'"
            )
            unavailable_non_text.append((pos, col, missing))
    return _AutoPlan(
        unavailable_non_text=unavailable_non_text,
        available_text=available_text,
        fallback_text=fallback_text,
        available_non_text=available_non_text,
    )


def _check_encoder_available(
    encoder_name: str,
) -> tuple[bool, ImportError | None, str, bool]:
    """Checks an encoder's optional extra without downloading weights."""
    from lazy.encoders import _capabilities  # noqa: PLC0415 - defer.
    from lazy.encoders import registry as enc_reg  # noqa: PLC0415 - defer.

    cap = _capabilities.capabilities(encoder_name)
    network_label = cap.model or cap.name
    if cap.pretrained:
        try:
            enc_reg.get_encoder(encoder_name)._import()  # noqa: SLF001 - check extra without loading weights.
        except ImportError as err:
            return (False, err, network_label, True)
    return (True, None, network_label, cap.pretrained)


def _is_default(value: Any, defaults: dict[str, Any], name: str) -> bool:
    """Whether ``value`` is the default of parameter ``name``, if it has one."""
    if name not in defaults:
        return False
    try:
        return bool(value == defaults[name])
    except (TypeError, ValueError):  # An array, say, with no single truth.
        return False


def _constructor_defaults(
    cls: type[base.BaseDensityRegressor],
) -> dict[str, Any]:
    """Returns ``{name: default}`` for ``cls``'s parameters but ``y_grid``."""
    return {
        name: parameter.default
        for name, parameter in inspect.signature(
            cls.__init__
        ).parameters.items()
        if name not in ("self", "y_grid")
        and parameter.kind
        not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
    }


def _backend_defaults(model: object) -> dict[str, Any] | None:
    """Returns ``{name: default}`` for a backend's parameters but ``y_grid``.

    Args:
        model: The backend name, which may not be registered.

    Returns:
        The defaults, or ``None`` for a name that is not a registered backend,
        which is not an error until :meth:`LazyModel.fit`.
    """
    cls = registry.ESTIMATORS.get(model) if isinstance(model, str) else None
    if cls is None:
        return None
    return _constructor_defaults(cls)


class LazyClassifier(sklearn_base.ClassifierMixin, LazyModel):
    """A model addressed by backend name, that classifies.

    On tables with inferred item columns, :meth:`LazyModel.fit` builds a
    :class:`~lazy.Tabularizer` pipeline automatically, as in
    :class:`LazyModel`.

    :class:`LazyModel` with ``task="classification"``, tagged as a
    classifier before it is fitted, so that scikit-learn's tools treat it
    as one: :func:`sklearn.base.is_classifier` is true,
    :func:`~sklearn.model_selection.cross_val_score` splits it with
    stratified folds, and the meta-estimators that need a classifier take
    it. Every label type fits: strings, booleans, integers, a pandas
    categorical. :meth:`~lazy.base.BaseDensityRegressor.predict` returns
    labels of ``classes_``,
    :meth:`~lazy.base.BaseDensityRegressor.predict_proba` each class's
    probability in that order, and :meth:`score` minus the full Brier score
    (nominal classes) or minus the RPS (ordered classes), not the accuracy of
    scikit-learn's classifiers. For
    non-sorted or ordinal categoricals, see :doc:`/guide/classification`.

    Args:
        model: Which backend to use, as in :class:`LazyModel`. Each
            backend states how many classes it takes, in its
            ``max_classes``; a target with more fails before any weights
            load.
        y_grid: Accepted as :class:`LazyModel` accepts it; a classifier
            answers on its classes, never on a grid.
        **params: Passed to the backend's constructor, as in
            :class:`LazyModel`. ``task`` is ``"classification"``, and may
            be no other.

    Attributes:
        estimator_: The fitted backend every prediction is delegated to.
        classes_: The labels ``fit`` saw, in the order of the columns of
            :meth:`~lazy.base.BaseDensityRegressor.predict_proba`.

    Examples:
        >>> from sklearn import base
        >>> base.is_classifier(LazyClassifier("tabicl"))
        True
        >>> LazyClassifier("tabicl").get_params()["task"]
        'classification'
    """

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        model: str = "tabpfn",
        *,
        y_grid: grid_lib.GridLike = None,
        **params: Any,
    ):
        super().__init__(
            model, y_grid=y_grid, **{"task": "classification", **params}
        )

    # The repr leaves out the task a classifier always has.
    _repr_defaults: ClassVar[dict[str, Any]] = {"task": "classification"}

    def __sklearn_tags__(self) -> sklearn_base.Tags:
        """scikit-learn's tags: a classifier that accepts NaN features.

        Returns:
            A classifier's tags, with ``allow_nan``.
        """
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        tags.classifier_tags = sklearn_base.ClassifierTags()
        tags.regressor_tags = None
        return tags

    def _requested_task(self) -> str:
        """``"classification"``, the only task a classifier takes.

        Raises:
            ValueError: If ``task`` is another.
        """
        task = super()._requested_task()
        if task != "classification":
            raise ValueError(
                "LazyClassifier classifies, so task must be 'classification'"
                f", got {task!r}; LazyModel takes the other tasks"
            )
        return task

    def score(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: Any,
        y: Any,
        y_grid: grid_lib.GridLike = None,
        *,
        unseen: metrics.Unseen = "raise",
    ) -> float:
        """Minus the task's proper score, in place of scikit-learn's accuracy.

        Args:
            X: Features, shape (n_samples, n_features).
            y: The true labels, shape (n_samples,).
            y_grid: Must be None: a classifier answers on its classes.
            unseen: What to do with a label outside ``classes_``, one of
                :data:`lazy.metrics.UNSEEN`. Under ``"floor"``, ordered
                classes return ``NaN`` because the RPS needs the label's rank.

        Returns:
            Minus the full :func:`lazy.metrics.brier_score` for nominal
            classes, or minus :func:`lazy.metrics.ranked_probability_score`
            for ordered classes; higher is better.
        """
        return LazyModel.score(self, X, y, y_grid, unseen=unseen)
