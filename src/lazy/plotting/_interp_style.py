# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Colours, fonts and mark styles of :mod:`lazy.plotting.attribution`.

The figures keep the journal geometry of :mod:`lazy.plotting.style`, draw
their text with the fonts of :data:`RC_PARAMS`, whether or not
:func:`lazy.plotting.use_style` set the serif paper fonts, and take their
colours from here rather than from the property cycle, so a colour names
the same thing in every figure.
Each colour does one job:

- Categorical: eight hues in a fixed order, anchored on the University of
  Toronto blue of the logo. Slots 1 to 4 are the metrics, slots 5 to 8 the
  modalities, so a metric and a modality never share a colour. On white,
  every slot clears 3:1 contrast, adjacent slots stay apart under
  protanopia and deuteranopia (OKLab ΔE ≥ 13), and so does every pair
  within the metrics or within the modalities (ΔE ≥ 11).
- Diverging: :data:`DIVERGING`, a warm arm for an element that hurts
  (negative attribution), a blue arm for one that helps, and a neutral grey
  at zero, for signed attributions of pixels, tokens or time steps.
- Sequential: :data:`SEQUENTIAL`, one blue from light to the logo's
  navy, for a feature's value; its light end clears 2:1 on white, so a dot
  of the lowest value stays visible.
"""

from __future__ import annotations

from typing import Any

import matplotlib as mpl
from matplotlib import colors
from matplotlib import font_manager
from matplotlib import typing as mpl_typing

__all__ = [
    "BASELINE",
    "CATEGORICAL",
    "DIVERGING",
    "ERROR",
    "GRID",
    "INK",
    "INK_SECONDARY",
    "METRIC_COLORS",
    "MODALITY_COLORS",
    "RC_PARAMS",
    "SEQUENTIAL",
]

RC_PARAMS: dict[mpl_typing.RcKeyType, Any] = {
    **{
        key: mpl.rcParamsDefault[key]
        for key in (
            "font.size",
            "axes.titlesize",
            "axes.labelsize",
            "xtick.labelsize",
            "ytick.labelsize",
            "figure.titlesize",
            "mathtext.fontset",
        )
    },
    # Named families, which each text keeps, so that a figure drawn or
    # saved after the call keeps them; those not installed are left out,
    # with no warning from matplotlib's search.
    "font.family": [
        *(
            name
            for name in ("Inter", "Helvetica Neue", "Arial")
            if name in {font.name for font in font_manager.fontManager.ttflist}
        ),
        # Matplotlib ships it, so a family always resolves to a face.
        "DejaVu Sans",
    ],
}
"""The fonts of the figures: Inter where it is installed, then Helvetica
Neue, Arial and DejaVu Sans, at matplotlib's default sizes."""

CATEGORICAL = (
    "#3860ac",  # Blue, the logo's hue at a lightness that reads as a mark.
    "#dd7b2b",  # Orange.
    "#009e98",  # Teal.
    "#8b306a",  # Plum.
    "#b18c39",  # Ochre.
    "#5f439c",  # Violet.
    "#259cde",  # Sky.
    "#336627",  # Green.
)
"""The categorical hues, in their fixed order, for a white surface."""

METRIC_COLORS = dict(
    zip(("cde_loss", "crps", "nll", "mean"), CATEGORICAL[:4], strict=True)
)
"""The colour of each metric of :data:`lazy.interp.METRICS`."""

MODALITY_COLORS = dict(
    zip(("tabular", "image", "text", "time"), CATEGORICAL[4:], strict=True)
)
"""The colour of each modality an encoder reads, and of table columns."""

INK = "#191919"
"""Text that carries content: feature names and titles."""
INK_SECONDARY = "#666666"
"""Text that supports it: tick labels and axis labels."""
ERROR = "#191919"
"""Error bars: hairlines, so that they recede behind the bars."""
GRID = "#e7e7e7"
"""Gridlines, a hairline one step off the white surface."""
BASELINE = "#8c8c8c"
"""The zero line that bars grow from, and the axis."""

DIVERGING = colors.LinearSegmentedColormap.from_list(
    "lazy_attribution",
    [
        "#62210a",
        "#903210",
        "#bb4d2a",
        "#d87658",
        "#eaa48e",
        "#f3cec2",
        "#f0f0f0",
        "#c9d8f3",
        "#9db8e8",
        "#7095d9",
        "#4972c0",
        "#2e5297",
        "#1f3765",
    ],
)
"""Hurts (warm, low) to helps (blue, high), grey at the centre.

Both arms step through the same OKLCH lightness, 0.34 to 0.88, so equal
magnitudes look equally strong. Centre it on zero with
``matplotlib.colors.CenteredNorm``.
"""

SEQUENTIAL = colors.LinearSegmentedColormap.from_list(
    "lazy_value",
    ["#97b5eb", "#7499de", "#537ecd", "#3b64b0", "#2a4c8d", "#1f3765"],
)
"""A feature's value, low (light blue) to high (the logo's navy)."""
