# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""From a table with columns of items to a table of numbers.

:class:`Tabularizer` encodes each column of a table that holds items
(images, texts, time series) with an encoder, and reduces all the
embeddings and the other columns together to a few columns. It is the
step before the model in a pipeline::

    tab = lazy.Tabularizer({"cutout": "image", "notes": "text"})
    model = lazy.make_pipeline(tab, lazy.LazyModel())
    model.fit(table, y)
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
import copy
import math
import numbers
from typing import Any

import array_api_compat
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import linalg
from scipy import sparse
from sklearn import base as sklearn_base
from sklearn import preprocessing
from sklearn.utils import extmath
from sklearn.utils import validation

from lazy import _steps
from lazy import _typing
from lazy import _warnings
from lazy.encoders import _adaptive
from lazy.encoders import _base
from lazy.encoders import registry
from lazy.models import _differentiable as differentiable
from lazy.models import _members

__all__ = ["Tabularizer"]

_FITTED = (
    "encoders_",
    "augmentations_",
    "remainder_",
    "table_encoders_",
    "table_numeric_",
    "mean_",
    "scale_",
    "remainder_mean_",
    "remainder_scale_",
    "components_",
    "offset_",
    "blocks_",
    "weights_",
    "network_",
    "history_",
    "best_step_",
    "modalities_",
    "embedding_names_",
    "table_block_",
    "_positions",
    "_rest_names",
    "_n_reduced",
    "_context",
    "n_features_in_",
    "feature_names_in_",
)


class Tabularizer(sklearn_base.TransformerMixin, sklearn_base.BaseEstimator):
    r"""Encodes the columns of items, and reduces them with the others.

    Each column named in ``columns`` is encoded by its encoder, which a
    modality (``"image"``, ``"text"`` or ``"time"``, through
    :data:`~lazy.encoders.DEFAULT_ENCODERS`), the name of a registered
    encoder, or an encoder object names. A list gives the steps of
    :mod:`lazy.augment` that transform the column's items first, then its
    encoder, as ``[augment.Dihedral(), "image"]``.

    The output has ``n_columns`` columns, whatever the number of columns
    of items. Its sources are each embedding and the table: the other
    columns, as ``remainder`` gives them, which must be numeric. Each
    column of each source is standardized, and each source gets principal
    components of its own. All the components are then ranked together,
    by the variance each explains times its source's weight
    (``weights``), and the best ``n_columns`` are kept; every source
    keeps at least its first, if there is room. :doc:`/guide/encoders`
    gives the equations. Sources that have no more than ``n_columns``
    columns between them pass unchanged: the embeddings with their
    encoders' names, and the table's columns as ``remainder`` gives them.

    Each reduced column of an embedding belongs to one column of items. A
    missing item is therefore ``NaN`` in its own columns alone, which the
    models read as missing features, and its row keeps what its other
    items say. It is left out of the fit of its embedding. A missing or
    infinite value of the table is read as its column's mean.

    The output is a DataFrame with the index of ``X`` and the names of
    :meth:`get_feature_names_out`. The reduced columns are float64, and a
    column of the table that passes unchanged keeps its type.
    ``set_output``, for example with ``transform="polars"``, converts it
    to another container.

    The encoders are frozen. The standardization and the principal
    components are fitted on the rows given to ``fit``, the context, and
    a row's output depends on that row alone.

    ``reducer="mlp"``, or a torch module, makes the reduction adaptive:
    a network that :meth:`lazy.pipeline.LazyPipeline.fit` trains through
    the frozen model that follows (:class:`~lazy.encoders.AdaptiveReducer`).
    It trains weights, so it is opt-in. Outside a ``LazyPipeline`` the
    network stays as it starts: PCA for ``"mlp"``, and the module as given.
    An adaptive network reads the standardized embeddings, the
    standardized columns of the table and the mask of the items a row
    has, and gives every output column: ``"mlp"`` gives the components
    kept, each plus a correction that reads all of them.

    Attributes:
        columns: Column name (or position, for an array) -> what encodes
            it: a modality, an encoder name or an encoder, or a list of
            augmentations that ends with one of those.
        n_columns: The most output columns, those of the embeddings and
            of the table together; ``None`` keeps every column of every
            source.
        weights: The share of each source in the budget: ``"equal"``
            ranks the components as if every source had the same total
            variance, 1, whatever its width; ``None`` leaves every
            standardized column at variance 1, so that a wider source
            takes more of the budget; a list gives each source its total
            variance: one entry per column of items, in the order of
            ``columns``, then one for the table, which is ignored when
            there is no table.
        reducer: What reduces the weighted sources: ``"pca"``, the
            principal components; ``"mlp"``, the components plus a
            residual network, trained through the model; a
            ``torch.nn.Module`` from the embeddings, the table and the
            mask to every output column, trained likewise; or an
            :class:`~lazy.encoders.AdaptiveReducer`, which also holds the
            settings of the training. An adaptive reducer always reduces,
            to at most ``n_columns`` columns.
        remainder: What becomes of the columns not in ``columns`` before
            they form the table: ``"passthrough"`` keeps them, ``"drop"``
            drops them, and a transformer transforms them, as in
            :class:`~sklearn.compose.ColumnTransformer`; a transformer
            such as ``OneHotEncoder`` encodes columns that are not
            numeric.
        categorical_encoder: The encoder of each column of the table that
            is not numeric, which the reduction reads in its place; a copy
            is fitted per column. ``None`` is
            ``OneHotEncoder(min_frequency=0.01,
            handle_unknown="infrequent_if_exist")``: a column per category,
            the categories of less than 1% of the rows, and unseen ones,
            as one. A column that it makes ``k > 1`` columns of counts as
            one column in the reduction: each of its columns is scaled by
            ``1 / sqrt(k - 1)`` after standardizing. With no reduction,
            such columns pass unchanged, for the model to read as
            categories.
        random_state: The seed of the columns' augmentations: augmentation
            ``j`` of column ``k`` whose own ``random_state`` is still its
            default is seeded from ``SeedSequence([random_state, k, j])``;
            one given another seed keeps it. ``None`` leaves each
            augmentation its own seed.
        encoders_: The fitted encoder of each column of items, by the
            column's name, in the order of ``columns``.
        augmentations_: The fitted augmentations of each column of items,
            a list in their order, by the column's name.
        mean_: The mean of each column of the embeddings, side by side,
            shape (n_embedding_columns,).
        scale_: The standard deviation of each of those columns, of that
            shape.
        remainder_mean_: The mean of the finite values of each column of
            the table, shape (n_tabular,).
        remainder_scale_: Their standard deviation, 1 for a column that
            is constant or has no finite value, of that shape.
        weights_: The factor of each source, the table last if there is
            one, whose square multiplies the variance of its components
            when they are ranked, shape (n_sources,).
        table_block_: The table's place among the sources, as
            ``weights_`` and ``blocks_`` number them: after the columns of
            items, ``len(encoders_)``.
        components_: The components kept, each zero outside its own
            source, over the embeddings side by side and then the table,
            shape (n_columns_kept, n_embedding_columns + n_tabular), or
            ``None`` when the sources pass unchanged.
        offset_: What is subtracted from the projection, shape
            (n_columns_kept,), or ``None``.
        blocks_: The source of each kept component, shape
            (n_columns_kept,): its column's position in ``columns``, or
            ``len(columns)`` for the table; ``None`` when the sources pass
            unchanged.
        network_: The adaptive reducer's network: for ``"mlp"``, float64
            arrays by name (``"components"``, ``"hidden_weight"``,
            ``"hidden_bias"``, ``"output_weight"`` and ``"output_bias"``);
            for a module, a trained copy of it; ``None`` for ``"pca"``.
        history_: Set when a pipeline trains the reducer: the mean NLL, in
            nats, of the training queries (``"train_nll"``) and of the
            validation queries (``"validation_nll"``) before each step's
            update, one row per step from 0.
        best_step_: Set with ``history_``: the kept step, the row of
            ``history_`` with the lowest ``"validation_nll"``; 0 if none
            is finite.
        remainder_: The fitted transformer of the other columns, or
            ``remainder`` itself for ``"passthrough"`` and ``"drop"``.
        modalities_: The modality of each column of items, such as
            ``"image"``, by the column's name, in the order of ``columns``.
        embedding_names_: The columns of each column's embedding,
            ``<column>__<name>`` with its encoder's names, a list by the
            column's name, in the order of ``columns``.

    A fitted Tabularizer also gives :attr:`sources_`, what each output
    column reads.
    """

    # Set by fit; declared for the type checker only.
    network_: Any

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        columns: Mapping[Hashable, Any],
        *,
        n_columns: int | None = 120,
        weights: str | Sequence[float] | None = "equal",
        reducer: Any = "pca",
        remainder: Any = "passthrough",
        categorical_encoder: Any = None,
        random_state: int | None = None,
    ) -> None:
        self.columns = columns
        self.n_columns = n_columns
        self.weights = weights
        self.reducer = reducer
        self.remainder = remainder
        self.categorical_encoder = categorical_encoder
        self.random_state = random_state

    # To a tensor of a table; a path of gradients starts inside, at the
    # leaves of :meth:`_leaves`.
    gradient_kind = "barrier"
    barrier_reason = "a Tabularizer takes a table of items, not their columns"

    @property
    def trains_through_model(self) -> bool:
        """Whether a pipeline trains this step through its model.

        :meth:`lazy.pipeline.LazyPipeline.fit` calls
        :meth:`_fit_through` on a step for which this is true.
        """
        return self._settings() is not None

    @property
    def keeps_sources(self) -> bool:
        """Whether attributions can keep this step as fitted.

        True unless ``remainder`` is a transformer, which may mix the
        tabular columns. Each reduced column then reads one column of
        items, and each kept tabular column is its input column; or,
        where :attr:`mixes_columns`, every output column reads every input
        column, which attributions handle as mixed.
        """
        return isinstance(self.remainder, str)

    @property
    def mixes_columns(self) -> bool:
        """Whether an output column can depend on several columns of items.

        True for an adaptive reducer, whose network reads every embedding
        and every column of the table; false for ``"pca"``, whose reduced
        columns each come from one column of items or from the table.
        """
        return self._settings() is not None

    def _settings(self) -> _adaptive.AdaptiveReducer | None:
        """The settings of an adaptive ``reducer``; ``None`` for ``"pca"``.

        Raises:
            ValueError: If ``reducer`` is none of the values documented.
        """
        reducer = self.reducer
        if isinstance(reducer, _adaptive.AdaptiveReducer):
            return reducer
        if _adaptive.is_module(reducer):
            return _adaptive.AdaptiveReducer(network=reducer)
        if isinstance(reducer, str) and reducer in ("pca", "mlp"):
            return _adaptive.AdaptiveReducer() if reducer == "mlp" else None
        raise ValueError(
            "reducer must be 'pca', 'mlp', a torch.nn.Module or an"
            f" AdaptiveReducer: {reducer=}"
        )

    @property
    def sources_(self) -> list[tuple[str | None, Any]]:
        """What each output column reads, a pair per column.

        The pairs are in the order of :meth:`get_feature_names_out`:
        ``("items", column)`` for one column of items, ``column`` as
        ``columns`` names it; ``("table", name)`` for a column of the table
        that passes unchanged, ``name`` as ``remainder`` gives it;
        ``("table", None)`` for a reduced column of the table, which reads
        all its columns; and ``(None, None)`` for a module's column, which
        reads every source.

        Raises:
            sklearn.exceptions.NotFittedError: If it is not fitted.
        """
        validation.check_is_fitted(self, "encoders_")
        if self.components_ is not None:
            columns = list(self.encoders_)
            return [
                ("table", None)
                if block == self.table_block_
                else ("items", columns[block])
                for block in self.blocks_
            ]
        if self.network_ is not None:
            return [(None, None)] * self._n_reduced
        found: list[tuple[str | None, Any]] = []
        for column, names in self.embedding_names_.items():
            found.extend([("items", column)] * len(names))
        return found + [("table", name) for name in self._rest_names]

    def fit(self, X: Any, y: Any = None) -> Tabularizer:  # noqa: GS030 - scikit-learn's X, y.
        """Builds the encoders, and fits the reduction on the context.

        Each item is encoded once; :meth:`fit_transform` does the same work
        and returns the table.

        Args:
            X: The table: a DataFrame, or an array whose columns are named
                by position.
            y: Ignored; scikit-learn passes it.

        Returns:
            The tabularizer itself.

        Raises:
            TypeError: If ``columns`` is not a mapping, or a value of it is
                neither text nor an encoder.
            UnknownNameError: If a text value is neither a modality nor a
                registered encoder.
            ValueError: If ``columns`` is empty, names a column that
                ``X`` does not have, or one named ``"table"`` beside a
                reduced table, ``n_columns`` is not a positive integer or
                ``None``,
                ``weights``, ``reducer``, ``remainder`` or
                ``categorical_encoder`` is not valid, or the embeddings to
                reduce have fewer than two rows with an item that is not
                missing.
        """
        self.fit_transform(X, y)
        # Only a pipeline's training uses it.
        self.__dict__.pop("_context", None)
        return self

    def fit_transform(self, X: Any, y: Any = None) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X, y.
        """Fits as :meth:`fit` does, and returns the table it encoded.

        If the step trains through the model, it keeps the embeddings of
        ``X`` for :meth:`_fit_through`, which takes them; a fit, a clone
        or a pickle drops them.

        Args:
            X: The table: a DataFrame, or an array whose columns are named
                by position.
            y: Ignored; scikit-learn passes it.

        Returns:
            The table as :meth:`transform` returns it.

        Raises:
            TypeError: As :meth:`fit` raises it.
            UnknownNameError: As :meth:`fit` raises it.
            ValueError: As :meth:`fit` raises it.
        """
        del y  # Unused: the steps are fitted without the target.
        self._reset()
        if not isinstance(self.columns, Mapping):
            raise TypeError(
                "columns must map a column to a modality, an encoder name or"
                f" an encoder; got {type(self.columns).__name__}"
            )
        if not self.columns:
            raise ValueError("columns must name at least one column")
        return self._fit_table(X)

    def _fit_table(self, X: Any) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X.
        """Fits as :meth:`fit_transform` does, on the columns it is given.

        The columns of items fitted are those of :meth:`_given`. With none,
        the table is the one source, reduced as it is beside embeddings.

        Args:
            X: The table, as :meth:`fit` takes it.

        Returns:
            The table as :meth:`transform` returns it.

        Raises:
            TypeError: As :meth:`fit` raises it.
            UnknownNameError: As :meth:`fit` raises it.
            ValueError: As :meth:`fit` raises it.
        """
        self._reset()
        self._check_parameters()
        packed, given = self._given(X)
        frame = _frame(packed)
        positions = [_position(frame, column) for _, column, _ in given]
        encoders, augmentations, blocks = self._fit_items(
            frame, given, positions
        )
        rest = frame.drop(columns=frame.columns[positions])
        remainder = self.remainder
        if not isinstance(remainder, str):
            # A transformer has nothing to fit when no column is left.
            remainder = (
                sklearn_base.clone(self.remainder).fit(rest)
                if rest.shape[1]
                else "drop"
            )
        validation.validate_data(self, packed, skip_check_array=True)
        self.encoders_ = encoders
        self.augmentations_ = augmentations
        self.modalities_ = {
            column: encoder.modality for column, encoder in encoders.items()
        }
        self.embedding_names_ = _embedding_names(encoders)
        self.remainder_ = remainder
        self._positions = positions
        try:
            kept = self._kept(rest)
            # A table that will pass unchanged is not read as numbers, so
            # a column the model reads but no encoder takes still passes.
            n_raw = 0 if kept is None else kept.shape[1]
            reducing = self._settings() is not None or (
                self.n_columns is not None
                and sum(block.shape[1] for block in blocks) + n_raw
                > self.n_columns
            )
            self.table_numeric_ = (
                _numeric_positions(kept)
                if reducing and kept is not None
                else []
            )
            self.table_encoders_ = (
                _table_encoders(kept, self.categorical_encoder)
                if reducing
                else []
            )
            others = (
                self._others(rest) if reducing else np.empty((len(rest), 0))
            )
            if others.shape[1] and "table" in map(str, encoders):
                raise ValueError(
                    "columns names a column of items 'table', which is the"
                    " name of the source of the other columns; rename it, or"
                    " set remainder='drop'"
                )
            self.__dict__.update(
                self._fit_reduction(blocks, others, self._weights_of(given))
            )
            self._rest_names = self._names_of(rest)
            reduced = self._reduced(blocks, others)
            self._n_reduced = int(reduced.shape[1])
            if self.n_columns is not None and self._n_reduced > self.n_columns:
                raise ValueError(
                    f"the reducer's module gives {self._n_reduced} columns,"
                    f" more than n_columns={self.n_columns}; set"
                    " n_columns=None, or a larger one"
                )
            table = self._table(reduced, rest)
        except Exception:
            self._reset()
            raise
        if self.trains_through_model:
            # For _fit_through, which then encodes no item of X again.
            self._context = (X, blocks, rest)
        return table

    def _check_parameters(self) -> None:
        """Checks the parameters that a fit reads before the columns.

        Raises:
            ValueError: If ``categorical_encoder``, ``n_columns``,
                ``random_state`` or ``remainder`` is not valid.
        """
        if self.categorical_encoder is not None and not (
            hasattr(self.categorical_encoder, "fit")
            and hasattr(self.categorical_encoder, "transform")
        ):
            raise ValueError(
                "categorical_encoder must be None or a transformer with fit"
                f" and transform: {self.categorical_encoder!r}"
            )
        if self.n_columns is not None:
            _base.positive_integer("n_columns", self.n_columns)
        if self.random_state is not None:
            validation.check_scalar(
                self.random_state, "random_state", numbers.Integral, min_val=0
            )
        plain = isinstance(self.remainder, str) and self.remainder in (
            "passthrough",
            "drop",
        )
        if not plain and not hasattr(self.remainder, "fit_transform"):
            raise ValueError(
                "remainder must be 'passthrough', 'drop' or a transformer:"
                f" {self.remainder=}"
            )

    def _given(self, X: Any) -> tuple[Any, list[tuple[int, Hashable, Any]]]:  # noqa: GS030 - scikit-learn's X.
        """The table that a fit reads, and the columns of items it fits.

        Args:
            X: The table, as :meth:`fit` takes it.

        Returns:
            A tuple (table, given): the table as :meth:`_packed` gives it;
            and each column of items to fit, as (its position in
            ``columns``, its name, what encodes it), in that order.
        """
        return self._packed(X), [
            (index, column, spec)
            for index, (column, spec) in enumerate(self.columns.items())
        ]

    def _packed(self, X: Any) -> Any:  # noqa: GS030 - scikit-learn's X.
        """A table as the encoders read it: here, ``X`` itself.

        Args:
            X: A table, as :meth:`fit` or :meth:`transform` takes it.

        Returns:
            ``X``.
        """
        return X

    def _fit_items(
        self,
        frame: pd.DataFrame,
        given: Sequence[tuple[int, Hashable, Any]],
        positions: Sequence[int],
    ) -> tuple[
        dict[Hashable, _base.BaseEncoder],
        dict[Hashable, list[Any]],
        list[_typing.FloatArray],
    ]:
        """Fits some columns' augmentations and encoders, and encodes them.

        Augmentation ``j`` of the entry at ``index`` of ``columns`` is
        seeded from ``SeedSequence([random_state, index, j])``, whichever
        columns are fitted.

        Args:
            frame: The table.
            given: The columns, each as (its position in ``columns``, its
                name, what encodes it).
            positions: Each column's position in ``frame``.

        Returns:
            A tuple (encoders, augmentations, blocks): the fitted encoder
            and the fitted augmentations of each column, by its name; and
            its embeddings of ``frame``'s rows, each of shape (n_rows,
            width), in the order of ``given``.
        """
        encoders, augmentations, blocks = {}, {}, []
        for (index, column, spec), position in zip(
            given, positions, strict=True
        ):
            steps, encoders[column] = _steps_of(
                column, spec, self.random_state, index
            )
            items = _read(encoders[column], steps, frame.iloc[:, position])
            for step in steps:
                items = step.fit_transform(items)
            augmentations[column] = steps
            blocks.append(encoders[column].fit_transform(items))
        return encoders, augmentations, blocks

    def _weights_of(
        self, given: Sequence[tuple[int, Hashable, Any]]
    ) -> str | Sequence[float] | None:
        """``weights`` of the columns of items fitted, and of the table.

        Args:
            given: The columns fitted, as :meth:`_given` gives them.

        Returns:
            ``weights``: every column of ``columns`` is fitted.
        """
        del given  # Unused: every column is fitted.
        return self.weights

    def _reads_items(self, column: Hashable) -> bool:
        """Whether a path of gradients can reach a column's items.

        Args:
            column: A column of items.

        Returns:
            True: :meth:`_leaves` then decides by its encoder and items.
        """
        del column  # Unused: every column holds items.
        return True

    def _reset(self) -> None:
        """Removes what a fit set: a failed fit leaves it unfitted."""
        for name in _FITTED:
            self.__dict__.pop(name, None)

    def __getstate__(self) -> dict[str, Any]:
        """The state to pickle, without the embeddings kept for training.

        Returns:
            The instance's attributes, but the context that
            :meth:`fit_transform` keeps for :meth:`_fit_through`.
        """
        state = dict(super().__getstate__())
        state.pop("_context", None)
        return state

    def _fit_reduction(
        self,
        blocks: list[_typing.FloatArray],
        others: _typing.FloatArray,
        weights: str | Sequence[float] | None,
    ) -> dict[str, Any]:
        """The fitted standardization, the components kept and the network.

        The sources are each embedding and the table. Each is standardized
        and gets principal components of its own, an embedding fitted on
        its rows that have an item, the table on every row with a value
        that is not finite at its column's mean. All the components are
        then ranked together by the variance they explain, times their
        source's weight, and the best ``n_columns`` are kept; a source
        keeps at least its first, if there is room.

        Args:
            blocks: Each column's embeddings of the context, shape
                (n_rows, width), a missing item's row all ``NaN``.
            others: The columns of the table, shape (n_rows, n_tabular).
            weights: ``weights``, of the columns of ``blocks``.

        Returns:
            The fitted attributes ``mean_``, ``scale_``,
            ``remainder_mean_``, ``remainder_scale_``, ``weights_``,
            ``table_block_``, ``components_``, ``offset_``, ``blocks_``
            and ``network_``, by name.

        Raises:
            ValueError: If ``weights`` or ``reducer`` is not valid, or an
                embedding to reduce has fewer than two rows with an item.
        """
        present = [~np.isnan(block).any(axis=1) for block in blocks]
        widths = [block.shape[1] for block in blocks]
        scalers = [
            preprocessing.StandardScaler().fit(block[rows])
            if rows.any()
            else None
            for block, rows in zip(blocks, present, strict=True)
        ]
        table_mean, table_scale, varies = _finite_moments(others)
        n_tabular = others.shape[1]
        table_scale = table_scale * self._spread(n_tabular)
        # An encoded category counts as one column, as its scale makes it.
        n_numeric = len(self.table_numeric_)
        table_varying = int(varies[:n_numeric].sum())
        start = n_numeric
        for _, _, width in self.table_encoders_:
            table_varying += int(varies[start : start + width].any())
            start += width
        # A column that is constant has no variance to share.
        varying = [
            0 if scaler is None else int((scaler.var_ > 0).sum())
            for scaler in scalers
        ]
        if n_tabular:
            varying.append(table_varying)
        factors = _factors(weights, varying, len(blocks))
        fitted: dict[str, Any] = {
            "mean_": np.concatenate(
                [
                    np.empty(0),
                    *(
                        np.zeros(width) if scaler is None else scaler.mean_
                        for scaler, width in zip(scalers, widths, strict=True)
                    ),
                ]
            ),
            "scale_": np.concatenate(
                [
                    np.ones(0),
                    *(
                        np.ones(width) if scaler is None else scaler.scale_
                        for scaler, width in zip(scalers, widths, strict=True)
                    ),
                ]
            ),
            "remainder_mean_": table_mean,
            "remainder_scale_": table_scale,
            "weights_": factors,
            "table_block_": len(blocks),
            "components_": None,
            "offset_": None,
            "blocks_": None,
            "network_": None,
        }
        adaptive = self._settings()
        if adaptive is not None:
            adaptive.check()
            if _adaptive.is_module(adaptive.network):
                fitted["network_"] = copy.deepcopy(adaptive.network).eval()
                return fitted
        total = sum(widths) + n_tabular
        target = total if self.n_columns is None else self.n_columns
        if adaptive is None and total <= target:
            return fitted
        sources = []
        for index, (block, rows) in enumerate(
            zip(blocks, present, strict=True)
        ):
            scaler = scalers[index]
            if scaler is None or rows.sum() < 2:
                raise ValueError(
                    f"an embedding to reduce has {rows.sum()} rows with an"
                    " item that is not missing; it needs at least 2"
                )
            sources.append(scaler.transform(block[rows]))
        if n_tabular:
            standardized = (others - table_mean) / table_scale
            sources.append(
                np.where(np.isfinite(standardized), standardized, 0.0)
            )
        starts = np.cumsum([0, *widths, n_tabular])
        fits: list[tuple[_typing.FloatArray, _typing.FloatArray]] = []
        scores: list[float] = []
        owners: list[int] = []
        numbers: list[int] = []
        for index, rows in enumerate(sources):
            mean, components, variances = _principal_components(
                rows,
                # The centred rows span one direction fewer than they are.
                # No source can keep more than all the columns asked.
                min(rows.shape[1], len(rows) - 1, target),
            )
            # A copy, which frees the rest of the decomposition.
            fits.append((mean, components.copy()))
            for number in range(len(components)):
                # A source's first component is kept before any other.
                first = (
                    number == 0
                    and target >= len(sources)
                    and varying[index] > 0
                )
                value = variances[number] * factors[index] ** 2
                scores.append(np.inf if first else value)
                owners.append(index)
                numbers.append(number)
        # Stable: components that tie keep their order.
        kept = np.sort(np.argsort(-np.array(scores), kind="stable")[:target])
        if len(kept) < min(target, total):
            _warnings.warn(
                f"the sources reduced to n_columns={target} have too few"
                f" rows for that many components, so they keep"
                f" {len(kept)} columns",
                _warnings.LazyWarning,
            )
        # Only the kept components get a row over all the sources.
        rows_of = np.zeros((len(kept), starts[-1]))
        offsets = np.empty(len(kept))
        blocks_kept = np.array(owners)[kept]
        for row, (index, number) in enumerate(
            zip(blocks_kept, np.array(numbers)[kept], strict=True)
        ):
            mean, components = fits[index]
            rows_of[row, starts[index] : starts[index + 1]] = components[number]
            offsets[row] = mean @ components[number]
        fitted["components_"] = rows_of
        fitted["offset_"] = offsets
        fitted["blocks_"] = blocks_kept
        if adaptive is not None:
            fitted["network_"] = adaptive.initial(
                fitted["components_"],
                starts[-1] + len(blocks),
                np.random.default_rng(adaptive.random_state),
            )
        return fitted

    def transform(self, X: Any) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X, y.
        """The reduced columns of the embeddings and the table.

        Args:
            X: A table with the columns of the one given to ``fit``.

        Returns:
            The table, shape (n_rows, n_features_out), with the index of
            ``X`` and the columns of :meth:`get_feature_names_out`.

        Raises:
            sklearn.exceptions.NotFittedError: If it is not fitted.
            ValueError: If the columns of ``X`` are not those of ``fit``.
        """
        validation.check_is_fitted(self, "encoders_")
        X = self._packed(X)
        validation.validate_data(self, X, reset=False, skip_check_array=True)
        blocks, rest = self._encoded(X)
        # Sources that pass unchanged read no table as numbers.
        others = (
            self._others(rest) if self._reduces() else np.empty((len(rest), 0))
        )
        return self._table(self._reduced(blocks, others), rest)

    def _encoded(self, X: Any) -> tuple[list[_typing.FloatArray], pd.DataFrame]:  # noqa: GS030 - scikit-learn's X.
        """Each column's embeddings of a table, and its other columns.

        Args:
            X: A table with the columns of the one given to ``fit``, as
                :meth:`_packed` gives it.

        Returns:
            A tuple (blocks, rest): the embeddings of each column of items,
            in the order of ``columns``, each of shape (n_rows, width); and
            the frame of the other columns, as given.
        """
        frame = _frame(X)
        blocks = [
            self.encoders_[column].transform(
                self._augmented(column, frame.iloc[:, position])
            )
            for column, position in zip(
                self.encoders_, self._positions, strict=True
            )
        ]
        return blocks, frame.drop(columns=frame.columns[self._positions])

    def _augmented(self, column: Hashable, items: Any) -> Any:
        """A column's items after its augmentations, in order."""
        steps = self.augmentations_[column]
        items = _read(self.encoders_[column], steps, items)
        for step in steps:
            items = step.transform(items)
        return items

    def _reduced(self, blocks: Sequence[Any], others: Any = None) -> Any:
        """The reduced columns of some rows' embeddings and table.

        One implementation for numpy arrays and for torch tensors, which
        keep their gradients. Each column of components belongs to one
        source, and a column of an embedding is ``NaN`` in a row whose
        item is missing there. An adaptive network reads the standardized
        embeddings, the standardized table and a mask of which items a
        row has.

        Args:
            blocks: Each column's embeddings, in the order of ``columns``,
                arrays of one kind and of shape (n_rows, width).
            others: The columns of the table, of that kind and of shape
                (n_rows, n_tabular), or ``None`` for none.

        Returns:
            The embeddings side by side if the sources pass unchanged,
            without the table, else the components, or what the fitted
            network makes of the sources, of that kind and shape (n_rows,
            n_reduced).
        """
        if others is None:
            others = blocks[0][:, :0]
        wide = _side_by_side(blocks, others)
        if self.components_ is None and self.network_ is None:
            return wide
        scaled, absent = self._scaled(blocks, wide)
        others = (others - _constant(self.remainder_mean_, wide)) / _constant(
            self.remainder_scale_, wide
        )
        return self._mapped(
            scaled, absent, others, _owners(blocks), self.network_
        )

    def _scaled(self, blocks: Sequence[Any], wide: Any) -> tuple[Any, Any]:
        """Some rows' embeddings less ``mean_`` and over ``scale_``.

        Args:
            blocks: As :meth:`_reduced` takes them.
            wide: The same embeddings side by side, shape (n_rows,
                n_embedding_columns).

        Returns:
            A tuple (scaled, absent): the scaled embeddings, of the kind
            and shape of ``wide``; and which items a row lacks, bool of
            that kind and of shape (n_rows, n_item_columns).
        """
        xp = array_api_compat.array_namespace(wide)
        absent = (
            xp.stack(
                [xp.any(xp.isnan(block), axis=1) for block in blocks], axis=1
            )
            if blocks
            else xp.isnan(wide[:, :0])
        )
        scaled = (wide - _constant(self.mean_, wide)) / _constant(
            self.scale_, wide
        )
        return scaled, absent

    def _mapped(
        self,
        scaled: Any,
        absent: Any,
        others: Any,
        owner: _typing.IntArray,
        network: Any,
        dropped: Any = None,
    ) -> Any:
        """The reduced columns of some rows' scaled sources.

        The part of :meth:`_reduced` after the scaling, which each step of
        training repeats on the context's sources, scaled once.

        Args:
            scaled: The embeddings side by side, less ``mean_`` and over
                ``scale_``, a numpy array or a torch tensor of shape
                (n_rows, n_embedding_columns).
            absent: Which items a row lacks, bool of that kind and of shape
                (n_rows, n_item_columns).
            others: The columns of the table less ``remainder_mean_`` and
                over ``remainder_scale_``, of that kind and of shape
                (n_rows, n_tabular); a value that is not finite is read as
                0, the mean.
            owner: The column of items of each embedding column, shape
                (n_embedding_columns,).
            network: The adaptive network to map with, of that kind, or
                ``None`` for the components alone.
            dropped: For training, which items to treat as missing, bool
                of shape (n_rows, n_item_columns). A missing item's
                columns are then 0, their mean, since a differentiable
                pass takes no ``NaN``; ``None`` leaves them ``NaN``.

        Returns:
            The components, or what the network makes of the sources, of
            the kind of ``scaled`` and of shape (n_rows, n_reduced). A
            missing or infinite value of ``others`` is 0, its mean, in the
            sources that the components and the network read.
        """
        xp = array_api_compat.array_namespace(scaled)
        if dropped is not None:
            absent = absent | dropped
        zero, one = (
            _constant(np.zeros(()), scaled),
            _constant(np.ones(()), scaled),
        )
        joined = xp.concat(
            [
                xp.where(absent[:, owner], zero, scaled),
                xp.where(xp.isfinite(others), others, zero),
            ],
            axis=1,
        )
        if network is not None:
            mask = xp.where(absent, zero, one)
            inputs = xp.concat([joined, mask], axis=1)
        if _adaptive.is_module(network):
            return _through_module(network, inputs)
        components = _constant(self.components_, scaled)
        if network is not None:
            # The trained loadings, each within its own source.
            support = _constant((self.components_ != 0).astype(float), scaled)
            components = _constant(network["components"], scaled) * support
        # The table, the source after the columns of items (table_block_),
        # is never missing.
        never = xp.zeros_like(joined[:, :1], dtype=xp.bool)
        gone = xp.concat([absent, never], axis=1)[:, self.blocks_]
        reduced = xp.where(
            gone, zero, joined @ components.T - _constant(self.offset_, scaled)
        )
        if network is not None:
            weights = {
                name: _constant(value, scaled)
                for name, value in network.items()
            }
            reduced = _adaptive.residual(weights, reduced, inputs, xp)
        fill = (
            _constant(np.full((), np.nan), scaled) if dropped is None else zero
        )
        return xp.where(gone, fill, reduced)

    def _fit_through(  # noqa: GS030 - scikit-learn's X, y.
        self, X: Any, y: Any, later: Sequence[Any], model: Any
    ) -> pd.DataFrame:
        """Trains the adaptive reducer through the model that follows.

        :meth:`lazy.pipeline.LazyPipeline.fit` calls it once this step and
        the later ones are fitted. If ``X`` is the table that
        :meth:`fit_transform` was given, its embeddings, which that kept,
        are taken and no item is encoded again; otherwise ``X`` is
        encoded. A clone of ``model`` is fitted on the support rows, and
        Adam lowers the NLL of the training queries through the forward of
        each later step and the clone's differentiable pass
        (:class:`~lazy.encoders.AdaptiveReducer`). It sets ``network_``,
        ``history_`` and ``best_step_``.

        Args:
            X: The context as this step takes it, with the columns of
                ``fit``.
            y: Its finite targets, shape (n_rows,).
            later: The fitted steps between this one and the model, in
                order; each needs a forward.
            model: The pipeline's model, which is cloned.

        Returns:
            The trained step's table of ``X``, on which the later steps
            and the model are fitted next.

        Raises:
            ValueError: If an embedding's feature is infinite, a later
                step is a barrier, the model has no differentiable forward
                pass, or a part of the split has no row.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        reducer = self._settings()
        if reducer is None:
            raise ValueError("reducer='pca' trains nothing")
        y = np.asarray(y, dtype=np.float64)
        context = self.__dict__.pop("_context", None)
        if context is not None and context[0] is X:
            blocks, rest = context[1:]
        else:
            blocks, rest = self._encoded(self._packed(X))
        del context
        tensors = [torch.as_tensor(block) for block in blocks]
        others = torch.as_tensor(
            (self._others(rest) - self.remainder_mean_) / self.remainder_scale_
        )
        # A missing value of the table reads as its mean, 0, as in fit.
        others = torch.where(torch.isfinite(others), others, 0.0)
        rng = np.random.default_rng(reducer.random_state)
        parts = reducer.split(len(y), rng)
        if _adaptive.is_module(self.network_):
            network = self.network_
            weights = list(network.parameters())

            def snapshot() -> Any:
                """A copy of the module's weights."""
                return copy.deepcopy(network.state_dict())

            def restore(kept_network: Any) -> None:
                """Sets the module's weights to a snapshot."""
                network.load_state_dict(kept_network)
        else:
            network = {
                name: torch.tensor(value, requires_grad=True)
                for name, value in self.network_.items()
            }
            weights = list(network.values())

            def snapshot() -> Any:
                """The network's weights, as float64 arrays."""
                return {
                    name: value.detach().numpy().copy()
                    for name, value in network.items()
                }

            def restore(kept_network: Any) -> None:
                """Keeps a snapshot as the fitted network."""
                self.network_ = kept_network

        generator = torch.Generator().manual_seed(int(rng.integers(2**31 - 1)))
        n_blocks = len(blocks)
        # Scaled once: a step changes only the dropped items and the network.
        scaled, native = self._scaled(tensors, _side_by_side(tensors, others))
        owner = _owners(blocks)
        del blocks, tensors
        drops = n_blocks > 1 and reducer.block_dropout > 0
        # Without dropout or a module, the plain features are the training
        # pass's, which train asks for next at the same weights.
        stochastic = drops or _adaptive.is_module(network)
        last: list[Any] = []

        def features(drop: bool) -> Any:
            """Every row's features as the model reads them, on the graph.

            With ``drop``, each item is treated as missing with the
            probability ``block_dropout``; a row that would lose every
            item it has loses none. A module is in training mode only
            then.
            """
            if last and not drop:
                return last.pop().detach()
            if _adaptive.is_module(network):
                network.train(drop)
            dropped = torch.zeros((len(y), n_blocks), dtype=torch.bool)
            if drop and drops:
                draws = torch.rand((len(y), n_blocks), generator=generator)
                dropped = draws < reducer.block_dropout
                dropped[(dropped | native).all(dim=1)] = False
            columns = self._mapped(
                scaled, native, others, owner, network, dropped
            )
            for step in later:
                columns = _steps.forward(step, columns)
            if drop and not stochastic:
                last[:] = [columns]
            return columns

        label = _adaptive.LABEL
        with torch.no_grad():
            start = features(False).numpy()
        if not np.isfinite(start).all():
            raise ValueError(
                f"{label} needs finite features, and the model's features"
                " at the start of training are not all finite"
            )
        support = parts[0]
        try:
            fitted = sklearn_base.clone(model).fit(start[support], y[support])
            kept_network, history, self.best_step_ = _adaptive.train(
                reducer,
                weights,
                features,
                y,
                parts,
                differentiable.backend(fitted, label),
                snapshot,
            )
        finally:
            if _adaptive.is_module(self.network_):
                self.network_.eval()
        restore(kept_network)
        self.history_ = pd.DataFrame(
            history, columns=["train_nll", "validation_nll"]
        ).rename_axis("step")
        if (
            reducer.n_steps
            and not np.isfinite(self.history_["validation_nll"]).any()
        ):
            _warnings.warn(
                "no step had a finite validation NLL, so the reducer stays"
                " as it started: a validation query's target is outside the"
                " model's buckets, which the support rows' targets set;"
                " another random_state splits the rows differently",
                _warnings.LazyWarning,
            )
        last.clear()
        with torch.no_grad():
            reduced = self._mapped(scaled, native, others, owner, self.network_)
        return self._table(reduced.numpy(), rest)

    def _leaves(  # noqa: GS030 - scikit-learn's X.
        self,
        X: Any,
        X_context: Any,
        items: bool,
        name: str,
        context_rows: bool = True,
    ) -> tuple[list[_steps.Leaf], list[bool], list[_steps.Barrier]]:
        """What a gradient method differentiates of two tables.

        For lazy's own use: :mod:`lazy._paths` starts a path of gradients
        here. A column of items is a leaf of its own: the items themselves
        if ``items`` is set, its encoder has a forward and the items have
        one shape, and its embedding otherwise. The other columns, which
        must be numeric, are one last leaf, unless ``remainder`` drops
        them.

        Args:
            X: The rows to explain, with the columns of ``fit``.
            X_context: The context rows, likewise.
            items: Whether to go through the encoders to the items.
            name: The name of this step in its pipeline, for the barriers.
            context_rows: Whether the context rows are differentiated too.
                If not, a leaf of items holds no context, and its baselines
                are those of the rows to explain.

        Returns:
            The leaves; whether each leaf goes through its encoder, in the
            order of ``columns``, and then whether the last leaf goes
            through the transformer of the other columns; and each encoder
            (if ``items`` is set) or transformer that the gradient cannot
            cross, with the reason; as a tuple (leaves, through, barriers).

        Raises:
            ValueError: If a column that passes through is not numeric.
        """
        frames = [_frame(self._packed(table)) for table in (X, X_context)]
        leaves, through, barriers = [], [], []
        for (column, encoder), position in zip(
            self.encoders_.items(), self._positions, strict=True
        ):
            given = [frame.iloc[:, position] for frame in frames]
            label = f"{name}[{column!r}]"
            found = _steps.barrier(label, encoder)
            for step in self.augmentations_[column]:
                found = found or _steps.barrier(label, step)
            reaches = items and self._reads_items(column)
            if reaches and found is None:
                leaf = self._item_leaf(column, given, context_rows)
                if isinstance(leaf, str):
                    found = _steps.Barrier(label, leaf)
                else:
                    through.append(True)
                    leaves.append(leaf)
                    continue
            through.append(False)
            if reaches and found is not None:
                barriers.append(found)
            leaves.append(
                _steps.Leaf(
                    tuple(self.embedding_names_[column]),
                    encoder.transform(self._augmented(column, given[0])),
                    encoder.transform(self._augmented(column, given[1])),
                )
            )
        if not (isinstance(self.remainder_, str) and self.remainder_ == "drop"):
            rest = [
                frame.drop(columns=frame.columns[self._positions])
                for frame in frames
            ]
            closed = _steps.barrier(f"{name}[remainder]", self.remainder_)
            # Whether the leaf goes through the remainder's transformer.
            through.append(closed is None)
            if closed is not None:
                # Attribution ends at what the transformer gives.
                barriers.append(closed)
                names = self._remainder_names()
                rest = [
                    pd.DataFrame(self.remainder_.transform(part)).set_axis(
                        names, axis=1
                    )
                    for part in rest
                ]
            leaves.append(
                _steps.Leaf(
                    tuple(str(column) for column in rest[0].columns),
                    _numeric_values(rest[0], "a gradient"),
                    rest[1].to_numpy(dtype=np.float64),
                )
            )
        return leaves, through, barriers

    def _item_leaf(
        self, column: Hashable, given: list[Any], context_rows: bool
    ) -> _steps.Leaf | str:
        """The leaf of a column of items, or why there is none.

        Args:
            column: The column, whose encoder has a forward.
            given: Its items in the rows to explain and in the context.
            context_rows: Whether the context rows are differentiated too;
                see :meth:`_leaves`.

        Returns:
            The leaf, or the reason the gradient stops at the embedding.
        """
        encoder = self.encoders_[column]
        parts: list[Any]
        if context_rows:
            # Stacked together, so that padded items share one length.
            both = encoder._stacked(pd.concat(given, ignore_index=True))  # noqa: SLF001 - the encoders' contract.
            parts = [None] if both is None else np.split(both, [len(given[0])])
        else:
            parts = [encoder._stacked(given[0]), None]  # noqa: SLF001 - the encoders' contract.
        if parts[0] is None:
            return "its items do not all have one shape"
        if self.augmentations_[column] and any(
            np.isnan(part).any() for part in parts if part is not None
        ):
            return (
                "its items are padded, or lack some elements, which its"
                " augmentations' forwards do not read"
            )
        # The items that a forward reads; the context's go through
        # transform when they take no gradient.
        read = pd.concat(given, ignore_index=True) if context_rows else given[0]
        if self.augmentations_[column] and not all(
            encoder._keeps_values(item)  # noqa: SLF001 - the encoders' contract.
            for item in self._augmented(column, read)
        ):
            return (
                "its encoder reads some of its augmented items through a"
                " function of all their values, such as a stretch, which its"
                " augmentations' forwards cannot come before"
            )
        side = 1 if context_rows else 0
        baselines = encoder._baseline(given[side], parts[side])  # noqa: SLF001 - the encoders' contract.
        if baselines is None and not context_rows:
            mean = _context_mean(encoder, given[1], parts[0].shape[1:])
            if mean is None:
                return "its items do not all have one shape"
            baselines = np.broadcast_to(mean, parts[0].shape)
        params = encoder.get_params(deep=False)
        return _steps.Leaf(
            (str(column),),
            parts[0],
            parts[1],
            per_column=False,
            padded=bool(encoder.pads_items),
            baselines=baselines,
            element_ndim=encoder.element_ndim,
            source=(
                type(encoder),
                {
                    key: value
                    for key, value in params.items()
                    if key not in encoder._UNKEYED  # noqa: SLF001 - the encoders' contract.
                },
            ),
        )

    def _forward_leaves(
        self, tensors: Sequence[Any], through: Sequence[bool]
    ) -> Any:
        """The output columns of some rows, from their leaves, on the graph.

        For lazy's own use, with :meth:`_leaves`.

        Args:
            tensors: One torch tensor per leaf of :meth:`_leaves`.
            through: Whether each leaf of a column of items goes through
                its encoder, as :meth:`_leaves` returns it.

        Returns:
            What :meth:`transform` gives for the same rows, to float
            rounding, a torch tensor of shape (n_rows, n_features_out).
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        blocks = []
        for column, tensor, crossed in zip(
            self.encoders_, tensors, through, strict=False
        ):
            if crossed:
                for step in self.augmentations_[column]:
                    tensor = _steps.forward(step, tensor)
                tensor = self.encoders_[column].forward(tensor)
            blocks.append(tensor)
        others = None
        if len(tensors) > len(blocks):
            kept = tensors[-1]
            others = (
                _steps.forward(self.remainder_, kept) if through[-1] else kept
            )
        reduced = self._reduced(blocks, others)
        if others is None or self._reduces():
            return reduced
        return torch.cat([reduced, others], dim=1)

    def _table(
        self, reduced: _typing.FloatArray, rest: pd.DataFrame
    ) -> pd.DataFrame:
        """The output table of some rows.

        Args:
            reduced: Their reduced columns, as :meth:`_reduced` gives them.
            rest: The other columns of the rows.

        Returns:
            The reduced columns, with the index of ``rest``; if the
            sources pass unchanged, the embeddings and then the columns of
            the table, as ``remainder`` gives them.
        """
        names = self.get_feature_names_out()
        table = pd.DataFrame(
            reduced, index=rest.index, columns=names[: reduced.shape[1]]
        )
        kept = None if self._reduces() else self._kept(rest)
        if kept is None:
            return table
        kept = kept.set_axis(names[reduced.shape[1] :], axis=1)
        return pd.concat([table, kept], axis=1)

    def _reduces(self) -> bool:
        """Whether the fitted sources are reduced, not passed unchanged."""
        return self.components_ is not None or self.network_ is not None

    def _others(self, rest: pd.DataFrame) -> _typing.FloatArray:
        """The columns of the table, as numbers, which the reduction reads.

        The numeric and bool columns that ``remainder`` gives come first,
        then the encoded columns of the others (``table_encoders_``). Those
        reach the output only where the sources are reduced; otherwise the
        table passes unchanged, its categories for the model to read.

        Args:
            rest: The columns that are not in ``columns``.

        Returns:
            The table as numbers, float64, shape (n_rows, n_tabular).
        """
        kept = self._kept(rest)
        if kept is None:
            return np.empty((len(rest), 0))
        # The columns as fit split them, by position, whatever their type
        # and names now.
        numeric = kept.iloc[:, self.table_numeric_].apply(
            pd.to_numeric, errors="coerce"
        )
        parts = [numeric.to_numpy(dtype=np.float64)]
        for position, encoder, width in self.table_encoders_:
            values = kept.iloc[:, [position]]
            missing = values.iloc[:, 0].isna().to_numpy()
            # A missing category is NaN in its columns, which then read
            # as their mean, as a missing number does.
            block = np.full((len(kept), width), np.nan)
            if (~missing).any():
                block[~missing] = _dense(encoder.transform(values[~missing]))
            parts.append(block)
        return np.hstack(parts)

    def _spread(self, n_tabular: int) -> _typing.FloatArray:
        """How much each column of the table is shrunk after standardizing.

        Args:
            n_tabular: The number of columns of the table, as numbers.

        Returns:
            1 for a numeric column, and ``sqrt(k - 1)`` for each of the
            ``k > 1`` columns that an encoder makes of one column, so that
            the column counts as one in the reduction; shape (n_tabular,).
        """
        spread = [
            np.full(width, math.sqrt(max(width - 1, 1)))
            for _, _, width in self.table_encoders_
        ]
        n_numeric = n_tabular - sum(map(len, spread))
        return np.concatenate([np.ones(n_numeric), *spread])

    def _kept(self, rest: pd.DataFrame) -> pd.DataFrame | None:
        """The other columns as ``remainder`` leaves them; ``None`` if none.

        Args:
            rest: The columns that are not in ``columns``.

        Returns:
            The frame of the columns kept, with the index of ``rest``.
        """
        if isinstance(self.remainder_, str):
            return rest if self.remainder_ == "passthrough" else None
        made = self.remainder_.transform(rest)
        if isinstance(made, pd.DataFrame):
            return made
        return pd.DataFrame(np.asarray(made), index=rest.index)

    def get_feature_names_out(
        self, input_features: npt.ArrayLike | None = None
    ) -> npt.NDArray[np.object_]:
        """The names of the output columns.

        Args:
            input_features: Ignored; scikit-learn passes it.

        Returns:
            ``<column>__pc0`` onwards for each column's components and
            ``table__pc0`` onwards for the table's (``__z0`` onwards from
            the ``"mlp"`` reducer). If the sources pass unchanged,
            ``<column>__<name>`` with each encoder's names
            (``notes__text_hashing_3``), then ``remainder__<column>`` for
            each column of the table. A module's columns are
            ``embedding__z0`` onwards.

        Raises:
            sklearn.exceptions.NotFittedError: If it is not fitted.
        """
        del input_features  # Unused: the fitted table names the columns.
        validation.check_is_fitted(self, "encoders_")
        if self.components_ is not None:
            kind = "pc" if self.network_ is None else "z"
            columns = [*map(str, self.encoders_), "table"]
            counts = dict.fromkeys(range(len(columns)), 0)
            names = []
            for block in self.blocks_:
                names.append(f"{columns[block]}__{kind}{counts[block]}")
                counts[block] += 1
            return np.array(names, dtype=object)
        if self.network_ is not None:
            return np.array(
                [f"embedding__z{i}" for i in range(self._n_reduced)],
                dtype=object,
            )
        names = []
        for kept in self.embedding_names_.values():
            names.extend(kept)
        return np.array([*names, *self._remainder_names()], dtype=object)

    def _remainder_names(self) -> list[str]:
        """``remainder__<column>`` for each column kept, in order."""
        return [f"remainder__{name}" for name in self._rest_names]

    def _names_of(self, rest: pd.DataFrame) -> list[Any]:
        """The names of the columns kept of the context's other columns.

        They are the columns' own labels if they pass through, the names
        the transformer gives if it has ``get_feature_names_out``, and
        else those of the frame it makes.
        """
        if hasattr(self.remainder_, "get_feature_names_out"):
            return list(self.remainder_.get_feature_names_out())
        kept = self._kept(rest)
        return [] if kept is None else list(kept.columns)


def _embedding_names(
    encoders: Mapping[Hashable, _base.BaseEncoder],
) -> dict[Hashable, list[str]]:
    """The columns of each column's embedding, as ``embedding_names_``.

    Args:
        encoders: The fitted encoder of each column of items, by its name.

    Returns:
        ``<column>__<name>`` with each encoder's names, by the column's
        name, in the order of ``encoders``.
    """
    return {
        column: _names(column, encoder) for column, encoder in encoders.items()
    }


def _names(column: Hashable, encoder: _base.BaseEncoder) -> list[str]:
    """The columns of a column's embedding, ``<column>__<name>``."""
    return [f"{column}__{name}" for name in encoder.get_feature_names_out()]


# How many context items :func:`_context_mean` stacks at once.
_MEAN_CHUNK = 256


def _context_mean(
    encoder: _base.BaseEncoder, items: Any, shape: tuple[int, ...]
) -> _typing.FloatArray | None:
    """The mean of a column's context items over the elements they have.

    It stacks the items a chunk at a time, so that the whole context is
    never in memory. An element that no item has takes the mean of all
    the elements that the items have.

    Args:
        encoder: The column's encoder, which has a forward.
        items: The context's items.
        shape: The trailing shape of the rows to explain. A padded item is
            aligned with them on its encoder's side and cut to their
            length; the elements it loses are beyond every row to explain.

    Returns:
        The mean, float64, of shape ``shape``; ``None`` if an item is
        missing or has no array, or the items do not stack with that
        shape.
    """
    total, count = np.zeros(shape), np.zeros(shape)
    for start in range(0, len(items), _MEAN_CHUNK):
        part = encoder._stacked(items.iloc[start : start + _MEAN_CHUNK])  # noqa: SLF001 - the encoders' contract.
        if part is None or part.shape[2:] != shape[1:]:
            return None
        if encoder.pads_items:
            length = min(part.shape[1], shape[0])
            aligned = np.full((len(part), *shape), np.nan)
            if encoder.pads_items == "left":
                aligned[:, shape[0] - length :] = part[
                    :, part.shape[1] - length :
                ]
            else:
                aligned[:, :length] = part[:, :length]
            part = aligned
        elif part.shape[1:] != shape:
            return None
        observed = np.isfinite(part)
        total += np.where(observed, part, 0.0).sum(axis=0)
        count += observed.sum(axis=0)
    fallback = total.sum() / max(count.sum(), 1)
    return np.where(count > 0, total / np.maximum(count, 1), fallback)


def _principal_components(
    standardized: _typing.FloatArray, n_components: int
) -> tuple[_typing.FloatArray, _typing.FloatArray, _typing.FloatArray]:
    """The leading principal components of standardized embedding rows.

    This is scikit-learn's ``PCA(svd_solver="full")``: the same SVD, sign
    convention and variances. LAPACK's default driver, ``gesdd``, fails to
    converge on some matrices and platforms; then the SVD runs again with the
    ``gesvd`` driver.

    Args:
        standardized: Standardized rows of one embedding, shape
            ``(n_rows, n_columns)``.
        n_components: Number of components to keep, at most
            ``min(n_rows - 1, n_columns)``.

    Returns:
        The column means, shape ``(n_columns,)``; the components, shape
        ``(n_components, n_columns)``; and the variance each explains, shape
        ``(n_components,)``.

    Raises:
        numpy.linalg.LinAlgError: If neither driver converges.
    """
    mean = standardized.mean(axis=0)
    centred = standardized - mean
    try:
        u, singular, vt = linalg.svd(centred, full_matrices=False)
    except np.linalg.LinAlgError:
        u, singular, vt = linalg.svd(
            centred, full_matrices=False, lapack_driver="gesvd"
        )
    _, vt = extmath.svd_flip(u, vt, u_based_decision=False)
    variances = singular**2 / (len(standardized) - 1)
    return mean, vt[:n_components], variances[:n_components]


def _factors(
    weights: object, varying: list[int], n_items: int
) -> _typing.FloatArray:
    """The factor that multiplies each standardized source.

    A standardized source has a total variance of its number of columns
    that vary, so the factor that gives it the total variance ``w`` is
    ``sqrt(w / n_varying)``.

    Args:
        weights: ``weights`` as given.
        varying: The number of columns of each source that vary in the
            context: each embedding's, then the table's if there is one.
        n_items: The number of columns of items.

    Returns:
        The factors, shape (len(varying),); 1 for a source with no column
        that varies.

    Raises:
        ValueError: If ``weights`` is not ``"equal"``, ``None`` or one
            positive finite number per column of items and one for the
            table.
    """
    counts = np.maximum(np.array(varying, dtype=float), 1.0)
    if weights is None:
        return np.ones(len(varying))
    if isinstance(weights, str):
        if weights != "equal":
            raise ValueError(
                "weights must be 'equal', None or a list of one number per"
                f" column of items and one for the table: {weights=}"
            )
        return 1.0 / np.sqrt(counts)
    try:
        totals = np.asarray(weights, dtype=np.float64)
    except (TypeError, ValueError):
        totals = np.empty(0)
    valid = totals.shape == (n_items + 1,) and bool(
        (np.isfinite(totals) & (totals > 0)).all()
    )
    if not valid:
        raise ValueError(
            "weights must be 'equal', None or a list of one positive number"
            " per column of items, in the order of columns, then one for"
            f" the table, last: {n_items + 1} numbers here; {weights=}"
        )
    return np.asarray(np.sqrt(totals[: len(varying)] / counts))


def _dense(values: Any) -> _typing.FloatArray:
    """An encoder's output as a dense float64 array, a sparse one too."""
    if sparse.issparse(values):
        values = values.toarray()
    return np.asarray(values, dtype=np.float64)


def _numeric_positions(frame: pd.DataFrame) -> list[int]:
    """The positions of a table's columns that are numbers or bools."""
    return [
        position
        for position, dtype in enumerate(frame.dtypes)
        if pd.api.types.is_numeric_dtype(dtype)
        or pd.api.types.is_bool_dtype(dtype)
    ]


def _table_encoders(
    kept: pd.DataFrame | None, spec: Any
) -> list[tuple[int, Any, int]]:
    """An encoder of each column of the table that is not numeric.

    Args:
        kept: The columns of the table, as ``remainder`` gives them, or
            ``None`` for none.
        spec: ``categorical_encoder``, of which each column gets a copy.

    Returns:
        A (position, fitted encoder, number of columns it makes) per
        column that is not numeric, in the table's order.
    """
    if kept is None:
        return []
    encoder = (
        preprocessing.OneHotEncoder(
            min_frequency=0.01,
            handle_unknown="infrequent_if_exist",
            sparse_output=False,
        )
        if spec is None
        else spec
    )
    found: list[tuple[int, Any, int]] = []
    numeric = set(_numeric_positions(kept))
    for position in (k for k in range(kept.shape[1]) if k not in numeric):
        # A missing category is no category; it reads as the mean.
        present = kept.iloc[:, [position]].dropna()
        fitted = sklearn_base.clone(encoder).fit(present)
        found.append((position, fitted, len(fitted.get_feature_names_out())))
    return found


def _numeric_values(frame: pd.DataFrame, label: str) -> _typing.FloatArray:
    """The values of the columns of the table, which must be numeric or bool.

    Args:
        frame: The columns of the table, as ``remainder`` gives them.
        label: What needs them numeric, to start the error.

    Returns:
        The values, float64, shape (n_rows, n_columns).

    Raises:
        ValueError: If a column is not numeric.
    """
    numeric = set(_numeric_positions(frame))
    other = [
        column
        for position, column in enumerate(frame.columns)
        if position not in numeric
    ]
    if other:
        raise ValueError(
            f"{label} needs the columns of the Tabularizer's table, those"
            f" not in columns, to be numeric; these are not: {list(other)}."
            " Encode them through remainder=, a transformer such as"
            " sklearn.preprocessing.OneHotEncoder"
        )
    return frame.to_numpy(dtype=np.float64)


def _finite_moments(
    values: _typing.FloatArray,
) -> tuple[_typing.FloatArray, _typing.FloatArray, npt.NDArray[np.bool_]]:
    """The mean and standard deviation of each column's finite values.

    Args:
        values: The columns of the table of the context, shape (n_rows,
            n_tabular).

    Returns:
        A tuple (mean, scale, varies), each of shape (n_tabular,): 0 and
        1 for a column with no finite value, and a scale of 1 for a
        constant one, a scale within rounding of zero included, as
        scikit-learn's ``StandardScaler`` does; and whether each column
        varies.
    """
    finite = np.isfinite(values)
    count = np.maximum(finite.sum(axis=0), 1)
    mean = np.where(finite, values, 0.0).sum(axis=0) / count
    variance = np.where(finite, values - mean, 0.0) ** 2
    scale = np.sqrt(variance.sum(axis=0) / count)
    # Rounding of the mean leaves a constant column a tiny scale, which
    # StandardScaler also reads as zero.
    tiny = 10 * np.finfo(np.float64).eps * np.maximum(np.abs(mean), 1.0)
    varying = scale > tiny
    return mean, np.where(varying, scale, 1.0), varying


def _frame(X: Any) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X, y.
    """A table as a DataFrame; an array's columns are named by position."""
    if isinstance(X, pd.DataFrame):
        return X
    return pd.DataFrame(np.asarray(X)).infer_objects()


def _position(frame: pd.DataFrame, column: Hashable) -> int:
    """The position of a column of a table, by its label.

    Raises:
        ValueError: If the table has no column, or several, of that name.
    """
    try:
        position = frame.columns.get_loc(column)
    except (KeyError, TypeError):
        raise ValueError(
            f"columns names {column!r}, which is not a column of X"
        ) from None
    if not isinstance(position, int):
        raise ValueError(f"X has several columns named {column!r}")
    return position


def _read(encoder: _base.BaseEncoder, steps: list[Any], items: Any) -> Any:
    """A column's items as its augmentations take them.

    The encoder reads each item first (``_read_item``), so that a file or
    a Pillow image reaches an augmentation as the array the encoder would
    read, in the encoder's own mode. A column without augmentations is
    left to the encoder.

    Args:
        encoder: The column's encoder.
        steps: The column's augmentations.
        items: The column, as given.

    Returns:
        ``items`` itself without augmentations, else a list of the items
        as read, a missing one as it is.
    """
    if not steps:
        return items
    return [
        item if _base._is_missing(item) else encoder._read_item(item)  # noqa: SLF001 - the encoders' contract.
        for item in _base._as_items(items)  # noqa: SLF001 - as above.
    ]


def _steps_of(
    column: Hashable, spec: object, random_state: int | None, index: int
) -> tuple[list[Any], _base.BaseEncoder]:
    """New augmentations and a new encoder for one entry of ``columns``.

    Args:
        column: The column's name, for the errors.
        spec: The entry: what names an encoder, or a list of augmentations
            that ends with it.
        random_state: The Tabularizer's seed, or ``None``.
        index: The position of the entry in ``columns``.

    Returns:
        A tuple (augmentations, encoder), all unfitted clones; augmentation
        ``j`` is seeded from ``member_seed(random_state, index, j)`` if
        ``random_state`` is given and its own seed is still its default.

    Raises:
        TypeError: If an entry of a list but the last is no transformer,
            or as :func:`_encoder` raises.
        UnknownNameError: As :func:`_encoder` raises.
        ValueError: If a list is empty.
    """
    if not isinstance(spec, (list, tuple)):
        return [], _encoder(column, spec)
    if not spec:
        raise ValueError(f"columns[{column!r}] must not be an empty list")
    steps = []
    for position, given in enumerate(spec[:-1]):
        if not hasattr(given, "fit_transform"):
            raise TypeError(
                f"columns[{column!r}] must list augmentations, then what"
                f" encodes the column; got {type(given).__name__} first"
            )
        step = sklearn_base.clone(given)
        if random_state is not None:
            _members.seed_if_default(
                step, _members.member_seed(random_state, index, position)
            )
        steps.append(step)
    return steps, _encoder(column, spec[-1])


def _encoder(column: Hashable, spec: object) -> _base.BaseEncoder:
    """A new encoder, unfitted, for one entry of ``columns``.

    Raises:
        TypeError: If ``spec`` is neither text nor an encoder.
        UnknownNameError: If ``spec`` names no modality and no encoder.
    """
    if isinstance(spec, _base.BaseEncoder):
        return sklearn_base.clone(spec)
    if not isinstance(spec, str):
        raise TypeError(
            f"columns[{column!r}] must be a modality, an encoder name or an"
            f" encoder; got {type(spec).__name__}"
        )
    return registry.get_encoder(spec)


def _constant(values: Any, like: Any) -> Any:
    """A fitted array, of the kind, type and device of ``like``.

    A torch tensor is returned as it is: a weight in training, which a copy
    would cut off the graph.
    """
    if array_api_compat.is_torch_array(values):
        return values
    xp = array_api_compat.array_namespace(like)
    return xp.asarray(
        values, dtype=like.dtype, device=array_api_compat.device(like)
    )


def _side_by_side(blocks: Sequence[Any], others: Any) -> Any:
    """Some rows' embeddings side by side, of the kind of ``others``.

    Args:
        blocks: Each column's embeddings, shape (n_rows, width).
        others: The rows' columns of the table, of that kind, for the
            number of rows when there is no column of items.

    Returns:
        The embeddings, shape (n_rows, n_embedding_columns).
    """
    if not blocks:
        return others[:, :0]
    xp = array_api_compat.array_namespace(*blocks)
    return xp.concat(list(blocks), axis=1)


def _owners(blocks: Sequence[Any]) -> _typing.IntArray:
    """The position of the block of each column of blocks side by side."""
    return np.repeat(
        np.arange(len(blocks)), [block.shape[1] for block in blocks]
    )


def _through_module(module: Any, standardized: Any) -> Any:
    """A torch module's output columns.

    Args:
        module: The module, which maps its input, of shape (n_rows,
            n_inputs), to the Tabularizer's output, (n_rows, n_columns).
        standardized: Its input: the standardized sources, the embeddings
            and the table, and the item mask, side by side; a numpy array
            or a torch tensor, which keeps its gradient.

    Returns:
        The module's output, of the kind and type of ``standardized``.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    weight = next(iter(module.parameters()), None)
    dtype = standardized.dtype if weight is None else weight.dtype
    if array_api_compat.is_torch_array(standardized):
        return module(standardized.to(dtype)).to(standardized.dtype)
    with torch.no_grad():
        out = module(torch.as_tensor(standardized, dtype=dtype))
    return out.double().numpy()
