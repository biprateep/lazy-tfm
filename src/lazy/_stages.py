# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""A model cut at a stage, for the removal methods of :mod:`lazy.interp`.

A removal method (Shapley values, leave one covariate out, permutation) at a
stage (:func:`lazy._paths.stages`) runs the model to the stage, removes or
permutes the stage's columns, and runs the rest. :func:`cut` splits a model
so:

* at the input, the rest is the model itself;
* at the output of a step of a pipeline, the steps up to it give the
  stage's table, and the rest is the later steps and the model;
* at the embeddings of some columns of items of a ``Tabularizer``, one
  (``<step>[<column>]``) or all (``<step>[*]``), the stage's table is the
  Tabularizer's input with the columns of each embedding,
  ``<column>__<name>``, in place of the items, and the rest starts with
  the Tabularizer reading the embeddings (:class:`Embedded`);
* at a stage of a :class:`~lazy.models.ensemble.LazyEnsembleModel`, whose
  members are alike up to it, the stage's table holds each member's, its
  columns named ``<member>__<column>``, and the rest is the ensemble of
  the members' rests, each of which reads its own columns.

:func:`cut` also describes each column of the stage's table
(:class:`lazy._granularity.Described`): its source column of the input,
its kind, and its name as a feature of its own, the same in every member.

For a method that refits, each ``Tabularizer`` of the rest reads only the
columns it is given (:class:`Embedded`), so that a coalition can leave out
a column of items.

Typical usage example:

  rest, X_stage, X_context_stage, described = _stages.cut(
      model, at, X, X_context, y_context, refit=True
  )
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
import copy
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import base as sklearn_base
from sklearn import utils as sklearn_utils
from sklearn.utils import validation

from lazy import _granularity
from lazy import _inputs
from lazy import _paths
from lazy import _typing
from lazy import pipeline
from lazy.encoders import _base
from lazy.encoders import tabularizer as tabularizer_lib
from lazy.models import ensemble

__all__ = ["Embedded", "cut"]


def cut(  # noqa: GS030 - scikit-learn's X, y.
    model: Any,
    at: str | None,
    X: Any,
    X_context: Any,
    y_context: Any,
    refit: bool,
) -> tuple[Any, Any, Any, list[_granularity.Described]]:
    """A model cut at a stage, for a removal method.

    Args:
        model: A backend, ``LazyModel``, ``LazyPipeline`` or
            ``LazyEnsembleModel``.
        at: One of the model's stages, checked, or ``None`` for the input.
        X: The rows to explain, as the model takes them.
        X_context: The context, in the same form, or ``None``.
        y_context: Its targets, or ``None``.
        refit: Whether the method refits: the steps up to the stage are
            then cloned and fitted on the context, and the rest is cloned.

    Returns:
        A tuple (rest, X, X_context, described): what predicts from the
        stage, fitted unless ``refit``; the rows and the context at the
        stage, the context ``None`` at a stage other than the input unless
        ``refit``; and each column of the stage's table, described.

    Raises:
        sklearn.exceptions.NotFittedError: If the model must be fitted and
            is not.
    """
    if isinstance(model, ensemble.LazyEnsembleModel):
        return _cut_members(model, at, X, X_context, y_context, refit)
    raw = _paths._columns(X)  # noqa: SLF001 - one naming of the columns.
    if at is None:
        described = [_granularity.Described(c, c, "column") for c in raw]
    if not isinstance(model, pipeline.LazyPipeline):
        return model, X, X_context, described
    steps, end = _paths._flattened(model)  # noqa: SLF001 - one reading of a pipeline's steps.
    last = (model.steps[-1][0], end)
    if at is None:
        opens = any(_paths._opens(step) for _, step in steps)  # noqa: SLF001 - one test of a step of items.
        if not (refit and opens):
            return model, X, X_context, described
        return _piped([*steps, last], refit), X, X_context, described
    if not refit:
        validation.check_is_fitted(model)
    index, columns = _paths.locate(steps, at)
    if columns is None:
        queries, context, head = _head(
            model, steps, index + 1, X, X_context, y_context, refit
        )
        described = _granularity.described_as(
            _granularity.describe(head, raw),
            _paths._columns(queries),  # noqa: SLF001 - as above.
        )
        rest = _piped([*steps[index + 1 :], last], refit)
        return rest, queries, context, described
    queries, context, head = _head(
        model, steps, index, X, X_context, y_context, refit
    )
    tab = steps[index][1]
    if refit:
        seeded = _seeded(tab)
        # The columns' own augmentations and encoders, fitted on the
        # context.
        tab = sklearn_base.clone(seeded).set_params(
            columns={column: seeded.columns[column] for column in columns},
            n_columns=None,
            weights=None,
            reducer="pca",
            remainder="drop",
        )
        tab.fit(context)
        embedded = {column: _names(tab, column) for column in columns}
        rest = Embedded(seeded, embedded)
        context = _embedding(tab, columns, context)
    else:
        rest = _fitted(tab, columns)
    later = [(steps[index][0], rest), *steps[index + 1 :], last]
    queries = _embedding(tab, columns, queries)
    sources, kinds = _granularity.inside_tabularizer(
        tab, _granularity.describe(head, raw), list(queries.columns), False
    )
    described = [
        _granularity.Described(str(name), source, kind)
        for name, source, kind in zip(
            queries.columns, sources, kinds, strict=True
        )
    ]
    return _piped(later, refit), queries, context, described


class Embedded(sklearn_base.TransformerMixin, sklearn_base.BaseEstimator):
    """A ``Tabularizer`` of the columns it is given, some as embeddings.

    It takes some of the input columns of ``tabularizer``, each column of
    items of ``embedded`` given as some of its embedding's columns in
    place of its items. ``fit`` fits a Tabularizer of the same settings
    on the columns of items that it gets, each of ``embedded`` read by an
    encoder that passes the embedding's columns on as they are, and keeps
    the weights of those columns and of the table if ``weights`` is a
    list. With no column of items, the other columns go on as
    ``remainder`` leaves them, and a column of standard normal noise
    stands in if none is left.

    A trained reducer is trained through the model as the Tabularizer's
    is (``trains_through_model``).

    Attributes:
        tabularizer: The Tabularizer's settings, every augmentation seeded.
        embedded: Each column of items given as its embedding -> the
            embedding's columns, ``<column>__<name>``, in order.
        tabularizer_: The fitted Tabularizer, or ``None`` with no column of
            items.
        remainder_: With no column of items, the fitted ``remainder``.
    """

    def __init__(
        self,
        tabularizer: tabularizer_lib.Tabularizer,
        embedded: Mapping[Hashable, Sequence[str]] | None = None,
    ) -> None:
        self.tabularizer = tabularizer
        self.embedded = embedded

    @property
    def trains_through_model(self) -> bool:
        """Whether a pipeline trains this step through its model."""
        return self.tabularizer.trains_through_model

    def fit(self, X: pd.DataFrame, y: Any = None) -> Embedded:  # noqa: GS030 - scikit-learn's X, y.
        """Fits as :meth:`fit_transform` does.

        Args:
            X: The columns, as the class docstring says.
            y: Ignored; scikit-learn passes it.

        Returns:
            The step itself.
        """
        self.fit_transform(X, y)
        # Only a pipeline's training uses it.
        self.__dict__.pop("_last", None)
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X, y.
        """Fits a Tabularizer on the columns given, and gives its table.

        Args:
            X: The columns, as the class docstring says.
            y: Ignored; scikit-learn passes it.

        Returns:
            The fitted Tabularizer's table of ``X``.
        """
        frame, present = self._packed(X)
        if self.trains_through_model:
            # For _fit_through, whose Tabularizer then encodes nothing.
            self._last = (X, frame)
        given = self.tabularizer.columns
        columns = {
            name: _Embedding(_stripped(name, present[name]))
            if name in present
            else spec
            for name, spec in given.items()
            if name in frame.columns
        }
        self._rng = np.random.default_rng(0)
        if not columns:
            self.tabularizer_ = None
            remainder = self.tabularizer.remainder
            self.remainder_ = (
                remainder
                if isinstance(remainder, str)
                else sklearn_base.clone(remainder).fit(frame)
            )
            return self._kept(frame)
        weights = self.tabularizer.weights
        if not (weights is None or isinstance(weights, str)):
            # The columns' weights that are given, then the table's.
            weights = [
                *(
                    weight
                    for name, weight in zip(given, weights, strict=False)
                    if name in columns
                ),
                *list(weights)[len(given) :],
            ]
        self.tabularizer_ = sklearn_base.clone(self.tabularizer).set_params(
            columns=columns, weights=weights
        )
        return self.tabularizer_.fit_transform(frame, y)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X, y.
        """The fitted Tabularizer's table of some rows.

        Args:
            X: The columns of ``fit``.

        Returns:
            The table.
        """
        validation.check_is_fitted(self, "tabularizer_")
        frame, _ = self._packed(X)
        if self.tabularizer_ is None:
            return self._kept(frame)
        return self.tabularizer_.transform(frame)

    def _fit_through(  # noqa: GS030 - scikit-learn's X, y.
        self, X: pd.DataFrame, y: Any, later: Sequence[Any], model: Any
    ) -> pd.DataFrame:
        """Trains the reducer as the Tabularizer's ``_fit_through`` does.

        The table that ``fit_transform`` was given is read as it read it,
        the same frame, so that the Tabularizer trains on the embeddings
        that its fit kept.
        """
        last = self.__dict__.pop("_last", None)
        if self.tabularizer_ is None:
            return self.transform(X)
        frame = last[1] if last is not None and last[0] is X else None
        if frame is None:
            frame, _ = self._packed(X)
        return self.tabularizer_._fit_through(frame, y, later, model)  # noqa: SLF001 - the hook of such a step.

    def _packed(  # noqa: GS030 - scikit-learn's X.
        self, X: pd.DataFrame
    ) -> tuple[pd.DataFrame, dict[Hashable, list[str]]]:
        """The table with each embedding's columns as a column of vectors.

        Args:
            X: The columns, as the class docstring says.

        Returns:
            A tuple (frame, present): the table with each embedding's
            columns that it has replaced, where the first of them was, by
            its column of items, of the vectors of their values, ``None``
            for a row that lacks one; and those columns' names, in order,
            by the column of items, for each that has any.
        """
        frame, present = X, {}
        for column, names in (self.embedded or {}).items():
            kept = [name for name in names if name in frame.columns]
            if not kept:
                continue
            present[column] = kept
            values = frame[kept].to_numpy(dtype=np.float64)
            position = list(frame.columns).index(kept[0])
            frame = frame.drop(columns=kept)
            frame.insert(
                position,
                column,
                pd.Series(
                    [
                        None if missing else row
                        for row, missing in zip(
                            values, np.isnan(values).any(axis=1), strict=True
                        )
                    ],
                    index=X.index,
                    dtype=object,
                ),
            )
        return frame, present

    def _kept(self, frame: pd.DataFrame) -> pd.DataFrame:
        """The columns as ``remainder_`` leaves them, or a column of noise."""
        if isinstance(self.remainder_, str):
            kept = (
                frame if self.remainder_ == "passthrough" else frame.iloc[:, :0]
            )
        else:
            kept = pd.DataFrame(
                np.asarray(self.remainder_.transform(frame)), index=frame.index
            )
        if kept.shape[1]:
            return kept
        return _noise(self._rng, frame.index)


class _Embedding(_base.BaseEncoder):
    """An encoder of items that are embeddings already: vectors of floats.

    It passes each vector on as it is, and names its columns ``names``.
    """

    modality = "embedding"

    def __init__(
        self,
        names: Sequence[str] = (),
        *,
        batch_size: int = _base.BASE_DEFAULTS["batch_size"],
        cache: bool = False,
    ) -> None:
        self.names = names
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        """The number of names."""
        return len(self.names)

    def _encode(self, items: list[Any]) -> _typing.FloatArray:
        """The vectors, stacked."""
        return np.stack([np.asarray(item, dtype=np.float64) for item in items])

    def get_feature_names_out(
        self, input_features: npt.ArrayLike | None = None
    ) -> npt.NDArray[np.object_]:
        """The names of the output columns, ``names`` as they are.

        Args:
            input_features: Ignored; scikit-learn passes it.

        Returns:
            The names, shape (n_features_out,).
        """
        del input_features  # Unused: the names are given.
        validation.check_is_fitted(self, "_n_features_out")
        return np.array(self.names, dtype=object)


class _Selected(sklearn_base.TransformerMixin, sklearn_base.BaseEstimator):
    """A member's own columns of a joined stage, without its prefix.

    The columns named ``<prefix><column>`` become ``<column>``. A table
    with none of them gives a column of standard normal noise.

    Attributes:
        prefix: The member's prefix, ``<member>__``.
    """

    def __init__(self, prefix: str = "") -> None:
        self.prefix = prefix

    def fit(self, X: Any = None, y: Any = None) -> _Selected:  # noqa: GS030 - scikit-learn's X, y.
        """Starts the noise; learns nothing.

        Args:
            X: Ignored.
            y: Ignored; scikit-learn passes it.

        Returns:
            The step itself.
        """
        del X, y  # Unused: the prefix is given.
        self.rng_ = np.random.default_rng(0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X, y.
        """The member's columns, or a column of noise.

        Args:
            X: The joined stage, or some of its columns.

        Returns:
            The member's columns under their own names.
        """
        validation.check_is_fitted(self, "rng_")
        own = [name for name in X.columns if str(name).startswith(self.prefix)]
        if not own:
            return _noise(self.rng_, X.index)
        return X[own].set_axis(
            [str(name)[len(self.prefix) :] for name in own], axis=1
        )


def _cut_members(  # noqa: GS030 - scikit-learn's X, y.
    model: ensemble.LazyEnsembleModel,
    at: str | None,
    X: Any,
    X_context: Any,
    y_context: Any,
    refit: bool,
) -> tuple[Any, Any, Any, list[_granularity.Described]]:
    """An ensemble cut at a stage that its members share; see :func:`cut`.

    Each column of the stage's table is described as its member describes
    it, so that the same column of every member is one feature.
    """
    if refit:
        members = [
            # As the ensemble's fit makes them, seeded.
            (
                name,
                ensemble._configure(  # noqa: SLF001 - one making of the members.
                    item, model.random_state, model.device, index
                ),
            )
            for index, (name, item) in enumerate(
                ensemble._named_items(model.models)  # noqa: SLF001 - as above.
            )
        ]
    else:
        validation.check_is_fitted(model)
        members = list(model.named_estimators_.items())
    parts = [
        cut(member, at, X, X_context, y_context, refit) for _, member in members
    ]
    if at is None:
        described = parts[0][3]
        if all(
            part[0] is member
            for (_, member), part in zip(members, parts, strict=True)
        ):
            return model, X, X_context, described
        rests = [part[0] for part in parts]
        rest = sklearn_base.clone(model).set_params(models=rests)
        return rest, X, X_context, described
    names = [name for name, _ in members]
    queries = _joined(names, [part[1] for part in parts])
    described = []
    for part in parts:
        described.extend(part[3])
    selected = []
    for name, part in zip(names, parts, strict=True):
        select = _Selected(f"{name}__")
        selected.append(
            _piped(
                [("stage", select if refit else select.fit()), *part[0].steps],
                refit,
            )
        )
    if refit:
        context = _joined(names, [part[2] for part in parts])
        rest = sklearn_base.clone(model).set_params(models=selected)
        return rest, queries, context, described
    rest = _pooled(model, names, selected, queries.columns)
    return rest, queries, None, described


def _pooled(
    model: ensemble.LazyEnsembleModel,
    names: list[str],
    members: list[Any],
    columns: pd.Index,
) -> ensemble.LazyEnsembleModel:
    """A copy of a fitted ensemble whose fitted members are replaced.

    Args:
        model: The fitted ensemble.
        names: Its members' names.
        members: The fitted members that take their place, in order.
        columns: The names of the columns that the members read.

    Returns:
        The copy, fitted on those columns.
    """
    pooled = copy.copy(model)
    pooled.models = members
    pooled.estimators_ = members
    pooled.named_estimators_ = sklearn_utils.Bunch(
        **dict(zip(names, members, strict=True))
    )
    pooled.feature_names_in_ = np.asarray(columns, dtype=object)
    pooled.n_features_in_ = len(columns)
    return pooled


def _head(  # noqa: GS030 - scikit-learn's X, y.
    model: pipeline.LazyPipeline,
    steps: list[tuple[str, Any]],
    stop: int,
    X: Any,
    X_context: Any,
    y_context: Any,
    refit: bool,
) -> tuple[Any, Any, list[Any]]:
    """The rows and the context after a pipeline's first steps.

    Args:
        model: The pipeline.
        steps: Its steps before its model, flattened.
        stop: How many of them run.
        X: The rows to explain.
        X_context: The context, or ``None``.
        y_context: Its targets, or ``None``.
        refit: Whether to fit clones of the steps on the context; if not,
            the fitted steps run and the context is ``None``.

    Returns:
        A tuple (X, X_context, head): the rows and the context after the
        steps, and the fitted steps.
    """
    head = [step for _, step in steps[:stop]]
    if not refit:
        return _through(head, X), None, head
    if any(getattr(step, "trains_through_model", False) for step in head):
        # Such a step is fitted through the model, by the whole pipeline.
        fitted = sklearn_base.clone(model).fit(X_context, y_context)
        head = [step for _, step in _paths._flattened(fitted)[0][:stop]]  # noqa: SLF001 - as cut reads them.
        return _through(head, X), _through(head, X_context), head
    context = X_context
    head = [sklearn_base.clone(step) for step in head]
    for step in head:
        context = step.fit_transform(context, y_context)
    return _through(head, X), context, head


def _through(steps: list[Any], table: Any) -> Any:
    """A table after fitted steps, in order."""
    for step in steps:
        table = step.transform(table)
    return table


def _piped(steps: list[tuple[str, Any]], refit: bool) -> pipeline.LazyPipeline:
    """Steps as a pipeline; unfitted if ``refit``, with each step cloned.

    A step of a pipeline inside a pipeline, named ``<pipeline>__<step>``,
    is renamed ``<pipeline>-<step>``, as a pipeline's names must be. For a
    refit, a ``Tabularizer`` becomes an :class:`Embedded` of no column,
    which reads only the columns it is given.
    """
    piped = pipeline.LazyPipeline(
        [
            (
                name.replace("__", "-"),
                Embedded(_seeded(step))
                if refit and _paths._opens(step)  # noqa: SLF001 - as above.
                else step,
            )
            for name, step in steps
        ]
    )
    return sklearn_base.clone(piped) if refit else piped


def _seeded(
    tab: tabularizer_lib.Tabularizer,
) -> tabularizer_lib.Tabularizer:
    """A clone of a Tabularizer, each augmentation seeded as its fit seeds it.

    A Tabularizer seeds an augmentation by the position of its column, so
    one fitted on some of the columns would seed others otherwise.
    """
    if not isinstance(tab.columns, Mapping):
        # Its fit says why.
        return sklearn_base.clone(tab)
    columns = {}
    for index, (column, spec) in enumerate(tab.columns.items()):
        steps, encoder = tabularizer_lib._steps_of(  # noqa: SLF001 - the Tabularizer's own seeding.
            column, spec, tab.random_state, index
        )
        columns[column] = [*steps, encoder] if steps else encoder
    return sklearn_base.clone(tab).set_params(columns=columns)


def _names(tab: tabularizer_lib.Tabularizer, column: Hashable) -> list[str]:
    """The columns of a column's embedding, ``<column>__<name>``."""
    return [
        f"{column}__{name}"
        for name in tab.encoders_[column].get_feature_names_out()
    ]


def _stripped(column: Hashable, names: Sequence[str]) -> tuple[str, ...]:
    """The encoder's own names of some of a column's embedding columns."""
    return tuple(name.removeprefix(f"{column}__") for name in names)


def _embedding(
    tab: tabularizer_lib.Tabularizer,
    columns: Sequence[Hashable],
    table: Any,
) -> pd.DataFrame:
    """A table with columns of items replaced by their embeddings' columns.

    Args:
        tab: A fitted Tabularizer that encodes ``columns``.
        columns: The columns of items.
        table: The Tabularizer's input.

    Returns:
        The table, each embedding's columns (:func:`_names`) where its
        items were.
    """
    frame = tabularizer_lib._frame(table)  # noqa: SLF001 - the Tabularizer's reading.
    for column in columns:
        position = tabularizer_lib._position(frame, column)  # noqa: SLF001 - as above.
        block = tab.encoders_[column].transform(
            tab._augmented(column, frame.iloc[:, position])  # noqa: SLF001 - as above.
        )
        frame = spread(frame, position, _names(tab, column), block)
    return frame


def _fitted(
    tab: tabularizer_lib.Tabularizer, columns: Sequence[Hashable]
) -> Embedded:
    """A fitted Tabularizer as an :class:`Embedded` of some columns.

    The copy reads each column's embedding with an encoder that passes it
    on, so that its table is the Tabularizer's own.
    """
    embedded = {column: _names(tab, column) for column in columns}
    step = Embedded(tab, embedded)
    inner = copy.copy(tab)
    inner.encoders_ = {
        **tab.encoders_,
        **{
            column: _Embedding(_stripped(column, names)).fit([])
            for column, names in embedded.items()
        },
    }
    inner.augmentations_ = {
        **tab.augmentations_,
        **dict.fromkeys(columns, []),
    }
    step.tabularizer_ = inner
    return step


def _joined(names: list[str], tables: list[Any]) -> pd.DataFrame:
    """Members' tables side by side, as ``<member>__<column>``.

    A table without names has its columns named ``x0`` onwards first.
    """
    frames = []
    for name, table in zip(names, tables, strict=True):
        frame, named = _inputs.to_frame(table)
        if not named:
            frame.columns = _inputs._default_names(frame.shape[1])  # noqa: SLF001 - the shared placeholder names.
        frames.append(frame.add_prefix(f"{name}__"))
    return pd.concat(frames, axis=1)


def _noise(rng: np.random.Generator, index: pd.Index) -> pd.DataFrame:
    """A column of standard normal noise, which stands in for no columns."""
    return pd.DataFrame({"noise": rng.standard_normal(len(index))}, index=index)


def spread(
    table: pd.DataFrame,
    position: int,
    names: Sequence[str],
    block: _typing.FloatArray,
) -> pd.DataFrame:
    """A table with one column replaced by a block of columns.

    Args:
        table: The table.
        position: The column's position.
        names: The block's columns' names.
        block: The block's values, shape (n_rows, len(names)).

    Returns:
        The table, the block's columns where the column was.
    """
    columns = pd.DataFrame(block, index=table.index, columns=list(names))
    return pd.concat(
        [table.iloc[:, :position], columns, table.iloc[:, position + 1 :]],
        axis=1,
    )
