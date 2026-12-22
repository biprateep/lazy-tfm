# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Warnings that point at the user's line, not at lazy's own code."""

import contextlib
import inspect
import os
import warnings

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep
# The name that contextlib's frames carry, which a relocated interpreter's
# compiled files may keep from their build rather than take from __file__.
_CONTEXTLIB_FILE = contextlib.ContextDecorator.__call__.__code__.co_filename
# The modules of scikit-learn whose code lazy's classes run as their own
# methods: the mixins' fit_transform, the wrapper of transform that
# set_output adds, and the Pipeline that LazyPipeline extends, which fits
# its steps through joblib's Memory. Told by name, which a relocated
# environment keeps.
_INHERITED = frozenset(
    {
        "joblib.memory",
        "sklearn.base",
        "sklearn.pipeline",
        "sklearn.utils._set_output",
    }
)


class LazyWarning(UserWarning):
    """The base of lazy's own warning classes.

    Deprecations stay ``FutureWarning``, and notices about the runtime state,
    such as an incomplete cached snapshot, stay ``RuntimeWarning``.
    """


def warn(message: str, category: type[Warning]) -> None:
    """Issues a warning attributed to the first caller outside lazy.

    The frames of ``contextlib`` are passed over too: a context manager or
    decorator that lazy wraps around its own methods, such as
    ``own_precision``, puts one between lazy's frames. So are those of the
    code that lazy's classes inherit from scikit-learn: the mixins'
    ``fit_transform``, the wrapper that ``set_output`` puts around a
    ``transform``, and ``Pipeline``'s methods, with the ``joblib.Memory``
    they fit the steps through.

    Args:
        message: The warning's text.
        category: Its class.
    """
    # On Python 3.12, skip_file_prefixes does not skip the "<string>" frame
    # of the __init__ that dataclasses generates (the warning then points at
    # "<string>"), so count the frames to pass. A "<string>" frame of any
    # other function, such as exec, is the caller's own code.
    frame = inspect.currentframe()
    level = 1
    while (
        frame is not None
        and frame.f_back is not None
        and (
            frame.f_code.co_filename.startswith(_PACKAGE_DIR)
            or frame.f_code.co_filename == _CONTEXTLIB_FILE
            or frame.f_globals.get("__name__") in _INHERITED
            or (
                frame.f_code.co_filename == "<string>"
                and frame.f_code.co_name == "__init__"
            )
        )
    ):
        frame = frame.f_back
        level += 1
    warnings.warn(message, category, stacklevel=level)
