# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # The lazy logo
#
# The wordmark is a booktabs table whose header row spells `l`, `a`, `z`, `y`
# in outlined Archivo (weight 800, width 112), so no file depends on a font.
# The row of column types underneath reads image, text, time series and
# distribution. The `y` column is the target: a vermilion block with a fill
# handle and predicted distributions in the rows below.
#
# Every mark is built from a single geometric scene representation in light and
# dark palettes. The same scene emits both compact SVG markup and antialiased
# PNG rasters at arbitrary resolution via Matplotlib and Pillow. Running this
# script deterministically writes every logo asset in `docs/_static/`:
#
#     uv run python docs/logo/make_logo.py
#
# Pass `--scale` to render assets at another resolution multiple and `--out` to
# target another directory.

# %%
import argparse
import dataclasses
import math
import pathlib
import re
from typing import Literal

import matplotlib as mpl

mpl.use("Agg")

from matplotlib import figure as mpl_figure
from matplotlib import lines as mpl_lines
from matplotlib import patches as mpl_patches
from matplotlib import path as mpl_path
from matplotlib.backends import backend_agg
from PIL import Image

Theme = Literal["light", "dark"]

OUT = pathlib.Path(__file__).resolve().parents[1] / "_static"
"""Default output directory for generated assets."""

PALETTES: dict[Theme, dict[str, str | None]] = {
    "light": {
        "bg": None,
        "surface": "#FFFFFF",
        "ink": "#14213D",
        "ink_secondary": "#4A5670",
        "accent": "#D8432A",
        "tint": "#F7D2C9",
        "on_accent": "#FFFFFF",
    },
    "dark": {
        "bg": "#0D1424",
        "surface": "#0D1424",
        "ink": "#E9EDF5",
        "ink_secondary": "#A3AEC4",
        "accent": "#FF6A4A",
        "tint": "#5A2A20",
        "on_accent": "#0D1424",
    },
}
"""Brand color tokens for light (transparent page) and dark (navy) marks."""

# Archivo 800, width 112 outlines for the wordmark header row.
GLYPHS: dict[str, str] = {
    "l": (
        "M9.25 14.28 H14.44 V29.55 C14.44 31.20 15.19 32.04 16.69 32.04 "
        "H18.49 V36.00 H15.73 C11.38 36.00 9.25 33.90 9.25 30.00 Z"
    ),
    "a": (
        "M35.08 36.36Q33.88 36.36 32.77 36.15Q31.66 35.94 30.805 35.43"
        "Q29.950000000000003 34.92 29.470000000000002 34.035"
        "Q28.990000000000002 33.15 28.990000000000002 31.8"
        "Q28.990000000000002 30.0 29.86 28.905"
        "Q30.73 27.810000000000002 32.335 27.255000000000003"
        "Q33.94 26.700000000000003 36.175 26.520000000000003"
        "Q38.41 26.34 41.14 26.34V25.560000000000002"
        "Q41.14 24.78 40.78 24.285Q40.42 23.79 39.730000000000004 23.535"
        "Q39.04 23.28 37.93 23.28Q37.06 23.28 36.34 23.445"
        "Q35.620000000000005 23.61 35.185 23.939999999999998"
        "Q34.75 24.27 34.75 24.78V25.02H29.560000000000002"
        "Q29.53 24.9 29.53 24.795Q29.53 24.69 29.53 24.54"
        "Q29.53 23.130000000000003 30.520000000000003 22.065"
        "Q31.51 21.0 33.43 20.415Q35.35 19.830000000000002 38.11 "
        "19.830000000000002Q40.66 19.830000000000002 42.504999999999995 "
        "20.355000000000004Q44.35 20.880000000000003 45.355000000000004 "
        "22.005000000000003Q46.36 23.130000000000003 46.36 25.02"
        "V31.560000000000002Q46.36 32.07 46.615 32.385000000000005"
        "Q46.870000000000005 32.7 47.35 32.7H48.67V35.82"
        "Q48.28 35.97 47.47 36.165Q46.66 36.36 45.64 36.36"
        "Q44.41 36.36 43.57 36.075Q42.730000000000004 35.79 42.265 35.31"
        "Q41.8 34.83 41.620000000000005 34.2H41.41Q40.69 34.83 39.76 35.325"
        "Q38.83 35.82 37.66 36.09Q36.49 36.36 35.08 36.36ZM36.79 32.91"
        "Q37.480000000000004 32.91 38.245000000000005 32.73"
        "Q39.010000000000005 32.55 39.67 32.19Q40.33 31.83 40.735 31.305"
        "Q41.14 30.78 41.14 30.09V29.1Q38.83 29.1 37.285 29.34"
        "Q35.74 29.58 34.96 30.075Q34.18 30.57 34.18 31.38"
        "Q34.18 31.95 34.54 32.295Q34.9 32.64 35.5 32.775"
        "Q36.1 32.91 36.79 32.91Z"
    ),
    "z": (
        "M59.17 36.0V34.14L67.33 23.85H59.65V20.19H75.16V21.96"
        "L66.91 32.34H75.49000000000001V36.0Z"
    ),
    "y": (
        "M95.965 42.03Q94.885 42.03 94.09 41.865Q93.295 41.7 92.785 "
        "41.519999999999996V38.34H95.065Q96.11500000000001 38.34 96.76 "
        "38.010000000000005Q97.405 37.68 97.81 37.14Q98.215 36.6 98.425 "
        "36.0L91.495 20.19H97.135L99.805 27.3Q100.015 27.78 100.255 28.515"
        "Q100.495 29.25 100.75 30.015Q101.005 30.78 101.185 31.38H101.425"
        "Q101.515 31.05 101.66499999999999 30.54Q101.815 30.03 "
        "102.00999999999999 29.43Q102.205 28.83 102.4 28.259999999999998"
        "Q102.595 27.689999999999998 102.745 27.27L105.145 20.19H110.485"
        "L104.395 35.01Q103.795 36.48 103.075 37.769999999999996"
        "Q102.355 39.06 101.41 40.019999999999996Q100.465 40.98 99.13 "
        "41.504999999999995Q97.795 42.03 95.965 42.03Z"
    ),
}

WORDMARK_SERIES: tuple[tuple[float, float], ...] = (
    (59.22, 59.21),
    (61.25, 56.31),
    (63.28, 57.14),
    (65.30, 60.95),
    (67.33, 64.36),
    (69.36, 64.34),
    (71.39, 60.90),
    (73.41, 57.11),
    (75.44, 56.33),
)

WORDMARK_DIST: tuple[tuple[float, float], ...] = (
    (89.74, 66.33),
    (90.34, 66.24),
    (90.93, 66.13),
    (91.53, 65.96),
    (92.12, 65.75),
    (92.72, 65.47),
    (93.32, 65.12),
    (93.91, 64.69),
    (94.51, 64.17),
    (95.11, 63.57),
    (95.70, 62.87),
    (96.30, 62.09),
    (96.89, 61.24),
    (97.49, 60.33),
    (98.09, 59.39),
    (98.68, 58.45),
    (99.28, 57.58),
    (99.87, 56.83),
    (100.47, 56.29),
    (101.07, 56.00),
    (101.66, 56.02),
    (102.26, 56.34),
    (102.86, 56.95),
    (103.45, 57.78),
    (104.05, 58.77),
    (104.64, 59.84),
    (105.24, 60.91),
    (105.84, 61.94),
    (106.43, 62.87),
    (107.03, 63.68),
    (107.62, 64.37),
    (108.22, 64.93),
    (108.82, 65.37),
    (109.41, 65.70),
    (110.01, 65.95),
    (110.61, 66.13),
    (111.20, 66.26),
    (111.80, 66.35),
    (112.39, 66.40),
    (112.99, 66.44),
)

WORDMARK_HIST_X: tuple[float, ...] = (
    87.3,
    91.5,
    95.7,
    99.9,
    104.1,
    108.2,
    112.4,
)
WORDMARK_HIST_ROWS: tuple[tuple[float, tuple[float, ...]], ...] = (
    (91.5, (3.7, 10.9, 16.0, 13.9, 9.4, 3.3, 1.2)),
    (113.5, (1.2, 3.0, 10.1, 15.5, 16.0, 9.7, 3.0)),
)

TYPED_SERIES: tuple[tuple[float, float], ...] = (
    (41.10, 26.91),
    (44.07, 23.13),
    (47.03, 27.31),
    (50.00, 33.26),
    (52.97, 32.15),
    (55.93, 25.64),
    (58.90, 23.36),
)

TYPED_DIST: tuple[tuple[float, float], ...] = (
    (68.00, 35.78),
    (68.51, 35.67),
    (69.03, 35.51),
    (69.54, 35.30),
    (70.05, 35.03),
    (70.56, 34.67),
    (71.08, 34.21),
    (71.59, 33.65),
    (72.10, 32.99),
    (72.62, 32.20),
    (73.13, 31.30),
    (73.64, 30.29),
    (74.15, 29.19),
    (74.67, 28.01),
    (75.18, 26.79),
    (75.69, 25.58),
    (76.21, 24.45),
    (76.72, 23.48),
    (77.23, 22.77),
    (77.74, 22.40),
    (78.26, 22.42),
    (78.77, 22.84),
    (79.28, 23.63),
    (79.79, 24.71),
    (80.31, 25.99),
    (80.82, 27.37),
    (81.33, 28.76),
    (81.85, 30.09),
    (82.36, 31.30),
    (82.87, 32.35),
    (83.38, 33.24),
    (83.90, 33.96),
    (84.41, 34.53),
    (84.92, 34.97),
    (85.44, 35.29),
    (85.95, 35.53),
    (86.46, 35.69),
    (86.97, 35.80),
    (87.49, 35.88),
    (88.00, 35.92),
)

TYPED_HIST: tuple[tuple[float, float], ...] = (
    (69.6, 2.1),
    (73.2, 12.3),
    (76.8, 22.0),
    (80.4, 8.6),
    (84.0, 1.2),
)


# %% [markdown]
# ## Scene primitives


# %%
@dataclasses.dataclass(frozen=True)
class Rect:
    """Axis-aligned rectangle, optionally with rounded corners."""

    x: float
    y: float
    width: float
    height: float
    rx: float = 0.0
    fill: str | None = None
    stroke: str | None = None
    stroke_width: float = 0.0


@dataclasses.dataclass(frozen=True)
class Ellipse:
    """Ellipse centered at ``(cx, cy)``, optionally rotated in degrees."""

    cx: float
    cy: float
    rx: float
    ry: float
    rotate_deg: float = 0.0
    fill: str | None = None


@dataclasses.dataclass(frozen=True)
class Circle:
    """Filled circle centered at ``(cx, cy)``."""

    cx: float
    cy: float
    r: float
    fill: str


@dataclasses.dataclass(frozen=True)
class Line:
    """Single line segment."""

    x1: float
    y1: float
    x2: float
    y2: float
    stroke: str
    stroke_width: float
    stroke_linecap: Literal["butt", "round"] = "butt"


@dataclasses.dataclass(frozen=True)
class PathShape:
    """Vector path defined using SVG path command syntax."""

    d: str
    fill: str | None = None
    stroke: str | None = None
    stroke_width: float = 0.0
    stroke_opacity: float = 1.0
    stroke_linejoin: Literal["miter", "round"] = "miter"
    stroke_linecap: Literal["butt", "round"] = "butt"


Primitive = Rect | Ellipse | Circle | Line | PathShape


@dataclasses.dataclass(frozen=True)
class Scene:
    """Complete vector mark description independent of output backend."""

    title: str
    view_box: tuple[float, float, float, float]
    svg_size: tuple[int, int] | None
    elements: tuple[Primitive, ...]


# %% [markdown]
# ## Mark builders


# %%
def _color(theme: Theme, token: str) -> str:
    """Returns the non-empty hex color for ``token`` in ``theme``."""
    value = PALETTES[theme][token]
    if value is None:
        raise ValueError(f"Color token {token!r} is unset for theme {theme!r}.")
    return value


def _polyline_d(points: tuple[tuple[float, float], ...]) -> str:
    """Formats a sequence of ``(x, y)`` coordinates as an SVG path string."""
    parts = [
        f"{'M' if i == 0 else 'L'}{x:.2f} {y:.2f}"
        for i, (x, y) in enumerate(points)
    ]
    return " ".join(parts)


def _header_elements(theme: Theme) -> list[Primitive]:
    """Builds the shared header band, outlined letters, and fill handle."""
    ink = _color(theme, "ink")
    accent = _color(theme, "accent")
    on_accent = _color(theme, "on_accent")
    return [
        Rect(82.99, 13.60, 36.00, 32.40, rx=3.0, fill=accent),
        PathShape(GLYPHS["l"], fill=ink),
        PathShape(GLYPHS["a"], fill=ink),
        PathShape(GLYPHS["z"], fill=ink),
        PathShape(GLYPHS["y"], fill=on_accent),
        Rect(4.0, 5.0, 117.99, 3.6, fill=ink),
    ]


def _fill_handle(theme: Theme) -> Rect:
    """Builds the target-column corner fill handle for wordmark and header."""
    return Rect(
        114.49,
        41.50,
        9.0,
        9.0,
        rx=1.4,
        fill=_color(theme, "accent"),
        stroke=_color(theme, "surface"),
        stroke_width=2.4,
    )


def build_wordmark(theme: Theme) -> Scene:
    """Builds the full booktabs table wordmark scene.

    Args:
        theme: Palette variant (``"light"`` or ``"dark"``).

    Returns:
        The wordmark :class:`Scene` ready for SVG or PNG rendering.
    """
    ink = _color(theme, "ink")
    secondary = _color(theme, "ink_secondary")
    accent = _color(theme, "accent")
    bg = PALETTES[theme]["bg"]
    view_box = (-6.0, -6.0, 137.99, 139.60)
    elements: list[Primitive] = []
    if bg is not None:
        elements.append(Rect(*view_box, fill=bg))
    elements.extend(_header_elements(theme))
    elements.extend(
        [
            # Type row: image, text, time series, and target distribution.
            Rect(
                8.65,
                55.28,
                10.44,
                10.44,
                rx=1.41,
                stroke=secondary,
                stroke_width=1.30,
            ),
            Ellipse(13.87, 60.50, 3.05, 1.64, rotate_deg=-30.0, fill=secondary),
            Line(28.45, 56.99, 49.20, 56.99, secondary, 1.43, "round"),
            Line(28.45, 60.50, 45.47, 60.50, secondary, 1.43, "round"),
            Line(28.45, 64.01, 39.87, 64.01, secondary, 1.43, "round"),
            PathShape(
                _polyline_d(WORDMARK_SERIES),
                stroke=secondary,
                stroke_width=1.04,
                stroke_opacity=0.55,
                stroke_linejoin="round",
            ),
            *(Circle(cx, cy, 1.30, secondary) for cx, cy in WORDMARK_SERIES),
            PathShape(
                _polyline_d(WORDMARK_DIST),
                stroke=accent,
                stroke_width=1.50,
                stroke_linejoin="round",
                stroke_linecap="round",
            ),
            Line(89.74, 66.50, 112.99, 66.50, accent, 0.9),
            Rect(4.0, 69.0, 117.99, 2.0, fill=ink),
        ]
    )
    row_pills = (
        (81.80, ((9.87, 8.0), (34.83, 8.0), (61.03, 12.6))),
        (103.80, ((9.87, 8.0), (31.56, 14.5), (63.25, 8.2))),
    )
    for (y_pill, pills), (baseline, heights) in zip(
        row_pills, WORDMARK_HIST_ROWS, strict=True
    ):
        for x_pill, width in pills:
            elements.append(Rect(x_pill, y_pill, width, 4.4, rx=2.2, fill=ink))
        for x_bar, height in zip(WORDMARK_HIST_X, heights, strict=True):
            elements.append(
                Rect(x_bar, baseline - height, 3.0, height, fill=accent)
            )
    elements.append(Rect(4.0, 120.00, 117.99, 3.6, fill=ink))
    elements.append(_fill_handle(theme))
    return Scene("lazy wordmark", view_box, (552, 558), tuple(elements))


def build_header(theme: Theme) -> Scene:
    """Builds the header-only lockup scene.

    Args:
        theme: Palette variant (``"light"`` or ``"dark"``).

    Returns:
        The header lockup :class:`Scene`.
    """
    bg = PALETTES[theme]["bg"]
    view_box = (-4.0, -4.0, 133.99, 66.60)
    elements: list[Primitive] = []
    if bg is not None:
        elements.append(Rect(*view_box, fill=bg))
    elements.extend(_header_elements(theme))
    elements.append(Rect(4.0, 51.0, 117.99, 3.6, fill=_color(theme, "ink")))
    elements.append(_fill_handle(theme))
    return Scene("lazy header lockup", view_box, (536, 266), tuple(elements))


def build_icon(theme: Theme) -> Scene:
    """Builds the main square table icon scene.

    Args:
        theme: Palette variant (``"light"`` or ``"dark"``).

    Returns:
        The square icon :class:`Scene`.
    """
    surface = _color(theme, "surface")
    ink = _color(theme, "ink")
    accent = _color(theme, "accent")
    tint = _color(theme, "tint")
    elements: tuple[Primitive, ...] = (
        Rect(8.0, 10.0, 78.0, 76.0, rx=8.0, fill=surface),
        PathShape(
            "M8 18 a8 8 0 0 1 8 -8 H78 a8 8 0 0 1 8 8 V25 H8 Z", fill=ink
        ),
        Rect(60.0, 25.0, 26.0, 20.3, fill=accent),
        Rect(62.6, 47.9, 20.8, 15.1, fill=tint),
        Rect(62.6, 68.2, 20.8, 15.2, fill=tint),
        Line(8.0, 45.3, 60.0, 45.3, ink, 2.0),
        Line(8.0, 65.6, 60.0, 65.6, ink, 2.0),
        Line(34.0, 25.0, 34.0, 86.0, ink, 2.0),
        Line(60.0, 25.0, 60.0, 86.0, ink, 2.0),
        Rect(8.0, 10.0, 78.0, 76.0, rx=8.0, stroke=ink, stroke_width=3.5),
        PathShape(
            "M60 25 H86 V86 H60 Z",
            stroke=accent,
            stroke_width=5.0,
            stroke_linejoin="round",
        ),
        Rect(
            79.5,
            79.5,
            15.0,
            15.0,
            rx=2.5,
            fill=accent,
            stroke=surface,
            stroke_width=3.5,
        ),
    )
    return Scene("lazy icon", (0.0, 0.0, 100.0, 100.0), None, elements)


def build_icon_typed(theme: Theme) -> Scene:
    """Builds the multimodal typed icon scene.

    Args:
        theme: Palette variant (``"light"`` or ``"dark"``).

    Returns:
        The multimodal typed icon :class:`Scene`.
    """
    surface = _color(theme, "surface")
    ink = _color(theme, "ink")
    secondary = _color(theme, "ink_secondary")
    accent = _color(theme, "accent")
    elements: list[Primitive] = [
        Rect(0.0, 0.0, 100.0, 100.0, rx=16.0, fill=surface),
        Rect(7.0, 9.0, 86.0, 4.5, fill=ink),
        Rect(
            14.10,
            19.10,
            17.80,
            17.80,
            rx=2.40,
            stroke=secondary,
            stroke_width=2.20,
        ),
        Ellipse(23.00, 28.00, 5.20, 2.80, rotate_deg=-30.0, fill=secondary),
        PathShape(
            _polyline_d(TYPED_SERIES),
            stroke=secondary,
            stroke_width=1.60,
            stroke_opacity=0.55,
            stroke_linejoin="round",
        ),
        *(Circle(cx, cy, 2.10, secondary) for cx, cy in TYPED_SERIES),
        PathShape(
            _polyline_d(TYPED_DIST),
            stroke=accent,
            stroke_width=2.40,
            stroke_linejoin="round",
            stroke_linecap="round",
        ),
        Line(68.00, 36.00, 88.00, 36.00, accent, 0.9),
        Rect(7.0, 42.0, 86.0, 2.8, fill=ink),
        Rect(12.0, 61.0, 22.0, 7.0, rx=3.5, fill=ink),
        Rect(41.0, 61.0, 16.0, 7.0, rx=3.5, fill=ink),
        Rect(65.0, 50.0, 26.0, 31.0, rx=2.0, fill=accent),
        *(Rect(x, 77.0 - h, 2.4, h, fill=surface) for x, h in TYPED_HIST),
        Rect(
            85.0,
            75.0,
            12.0,
            12.0,
            rx=2.0,
            fill=accent,
            stroke=surface,
            stroke_width=2.6,
        ),
        Rect(7.0, 86.0, 86.0, 4.5, fill=ink),
    ]
    return Scene("lazy icon", (0.0, 0.0, 100.0, 100.0), None, tuple(elements))


def build_favicon(theme: Theme) -> Scene:
    """Builds the simplified favicon scene tuned for 16 to 48 px.

    Args:
        theme: Palette variant (``"light"`` or ``"dark"``).

    Returns:
        The favicon :class:`Scene`.
    """
    surface = _color(theme, "surface")
    ink = _color(theme, "ink")
    accent = _color(theme, "accent")
    tint = _color(theme, "tint")
    elements: tuple[Primitive, ...] = (
        Rect(8.0, 10.0, 78.0, 76.0, rx=8.0, fill=surface),
        PathShape(
            "M8 18 a8 8 0 0 1 8 -8 H78 a8 8 0 0 1 8 8 V25 H8 Z", fill=ink
        ),
        Rect(60.0, 25.0, 26.0, 20.3, fill=accent),
        Rect(62.6, 47.9, 20.8, 15.1, fill=tint),
        Rect(62.6, 68.2, 20.8, 15.2, fill=tint),
        Line(40.0, 25.0, 40.0, 86.0, ink, 4.0),
        Rect(8.0, 10.0, 78.0, 76.0, rx=8.0, stroke=ink, stroke_width=4.5),
        PathShape(
            "M60 25 H86 V86 H60 Z",
            stroke=accent,
            stroke_width=6.0,
            stroke_linejoin="round",
        ),
        Rect(
            77.0,
            77.0,
            20.0,
            20.0,
            rx=2.5,
            fill=accent,
            stroke=surface,
            stroke_width=3.5,
        ),
    )
    return Scene("lazy icon", (0.0, 0.0, 100.0, 100.0), None, elements)


# %% [markdown]
# ## SVG writer


# %%
def _fmt(value: float) -> str:
    """Formats a coordinate concisely without trailing zeros."""
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def render_svg(scene: Scene, *, scale: float = 1.0) -> str:
    """Serializes ``scene`` as compact, deterministic SVG markup.

    Args:
        scene: Scene description to serialize.
        scale: Multiplier applied to explicit ``width``/``height`` attributes.

    Returns:
        The UTF-8 SVG document string.
    """
    vb_x, vb_y, vb_w, vb_h = scene.view_box
    size_attr = ""
    if scene.svg_size is not None:
        width = round(scene.svg_size[0] * scale)
        height = round(scene.svg_size[1] * scale)
        size_attr = f' width="{width}" height="{height}"'
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="{_fmt(vb_x)} {_fmt(vb_y)} {_fmt(vb_w)} {_fmt(vb_h)}"'
        f"{size_attr}>",
        f"<title>{scene.title}</title>",
    ]
    for elem in scene.elements:
        if isinstance(elem, Rect):
            attrs = [
                f'x="{_fmt(elem.x)}"',
                f'y="{_fmt(elem.y)}"',
                f'width="{_fmt(elem.width)}"',
                f'height="{_fmt(elem.height)}"',
            ]
            if elem.rx:
                attrs.append(f'rx="{_fmt(elem.rx)}"')
            attrs.append(f'fill="{elem.fill or "none"}"')
            if elem.stroke:
                attrs.append(f'stroke="{elem.stroke}"')
                attrs.append(f'stroke-width="{_fmt(elem.stroke_width)}"')
            parts.append(f"<rect {' '.join(attrs)}/>")
        elif isinstance(elem, Ellipse):
            attrs = [
                f'cx="{_fmt(elem.cx)}"',
                f'cy="{_fmt(elem.cy)}"',
                f'rx="{_fmt(elem.rx)}"',
                f'ry="{_fmt(elem.ry)}"',
            ]
            if elem.rotate_deg:
                attrs.append(
                    f'transform="rotate({_fmt(elem.rotate_deg)} '
                    f'{_fmt(elem.cx)} {_fmt(elem.cy)})"'
                )
            attrs.append(f'fill="{elem.fill or "none"}"')
            parts.append(f"<ellipse {' '.join(attrs)}/>")
        elif isinstance(elem, Circle):
            parts.append(
                f'<circle cx="{_fmt(elem.cx)}" cy="{_fmt(elem.cy)}" '
                f'r="{_fmt(elem.r)}" fill="{elem.fill}"/>'
            )
        elif isinstance(elem, Line):
            cap = (
                f' stroke-linecap="{elem.stroke_linecap}"'
                if elem.stroke_linecap != "butt"
                else ""
            )
            parts.append(
                f'<line x1="{_fmt(elem.x1)}" y1="{_fmt(elem.y1)}" '
                f'x2="{_fmt(elem.x2)}" y2="{_fmt(elem.y2)}" '
                f'stroke="{elem.stroke}" '
                f'stroke-width="{_fmt(elem.stroke_width)}"{cap}/>'
            )
        elif isinstance(elem, PathShape):
            attrs = [f'd="{elem.d}"', f'fill="{elem.fill or "none"}"']
            if elem.stroke:
                attrs.append(f'stroke="{elem.stroke}"')
                attrs.append(f'stroke-width="{_fmt(elem.stroke_width)}"')
                if elem.stroke_opacity != 1.0:
                    attrs.append(
                        f'stroke-opacity="{_fmt(elem.stroke_opacity)}"'
                    )
                if elem.stroke_linejoin != "miter":
                    attrs.append(f'stroke-linejoin="{elem.stroke_linejoin}"')
                if elem.stroke_linecap != "butt":
                    attrs.append(f'stroke-linecap="{elem.stroke_linecap}"')
            parts.append(f"<path {' '.join(attrs)}/>")
    parts.append("</svg>")
    return "".join(parts)


# %% [markdown]
# ## PNG rasterizer (Matplotlib + Pillow)

# %%
_TOKEN_RE = re.compile(
    r"[MLHVCQAZmlhvcqaz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
)


def _vector_angle(ux: float, uy: float, vx: float, vy: float) -> float:
    """Returns the signed angle in radians from ``(ux, uy)`` to ``(vx, vy)``."""
    dot = ux * vx + uy * vy
    mag = math.hypot(ux, uy) * math.hypot(vx, vy)
    cos_a = max(-1.0, min(1.0, dot / mag))
    ang = math.acos(cos_a)
    return -ang if ux * vy - uy * vx < 0.0 else ang


def _arc_to_cubics(
    x1: float,
    y1: float,
    rx: float,
    ry: float,
    phi_deg: float,
    large_arc: int,
    sweep: int,
    x2: float,
    y2: float,
) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
    """Converts an SVG elliptical arc to cubic Bezier segments (SVG F.6.5)."""
    if (x1, y1) == (x2, y2):
        return []
    rx, ry = abs(rx), abs(ry)
    if rx == 0.0 or ry == 0.0:
        return [((x1, y1), (x2, y2), (x2, y2))]
    phi = math.radians(phi_deg % 360.0)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dx, dy = (x1 - x2) / 2.0, (y1 - y2) / 2.0
    x1p = cos_p * dx + sin_p * dy
    y1p = -sin_p * dx + cos_p * dy

    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        root = math.sqrt(lam)
        rx *= root
        ry *= root

    rx2, ry2 = rx * rx, ry * ry
    x1p2, y1p2 = x1p * x1p, y1p * y1p
    num = max(0.0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2)
    den = rx2 * y1p2 + ry2 * x1p2
    factor = math.sqrt(num / den) if den else 0.0
    if large_arc == sweep:
        factor = -factor
    cxp = factor * (rx * y1p / ry)
    cyp = factor * (-ry * x1p / rx)
    cx = cos_p * cxp - sin_p * cyp + (x1 + x2) / 2.0
    cy = sin_p * cxp + cos_p * cyp + (y1 + y2) / 2.0

    theta1 = _vector_angle(1.0, 0.0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    delta = _vector_angle(
        (x1p - cxp) / rx,
        (y1p - cyp) / ry,
        (-x1p - cxp) / rx,
        (-y1p - cyp) / ry,
    )
    if sweep == 0 and delta > 0.0:
        delta -= 2.0 * math.pi
    elif sweep == 1 and delta < 0.0:
        delta += 2.0 * math.pi

    n_seg = max(1, math.ceil(abs(delta) / (math.pi / 2.0)))
    step = delta / n_seg
    alpha = (4.0 / 3.0) * math.tan(step / 4.0)

    def _point(theta: float) -> tuple[float, float]:
        ct, st = math.cos(theta), math.sin(theta)
        return (
            cx + cos_p * rx * ct - sin_p * ry * st,
            cy + sin_p * rx * ct + cos_p * ry * st,
        )

    def _deriv(theta: float) -> tuple[float, float]:
        ct, st = math.cos(theta), math.sin(theta)
        return (
            -cos_p * rx * st - sin_p * ry * ct,
            -sin_p * rx * st + cos_p * ry * ct,
        )

    segments = []
    for k in range(n_seg):
        t0 = theta1 + k * step
        t1 = t0 + step
        p0, d0 = _point(t0), _deriv(t0)
        p1, d1 = _point(t1), _deriv(t1)
        c1 = (p0[0] + alpha * d0[0], p0[1] + alpha * d0[1])
        c2 = (p1[0] - alpha * d1[0], p1[1] - alpha * d1[1])
        segments.append((c1, c2, p1))
    return segments


def parse_svg_path(d: str) -> mpl_path.Path:
    """Parses an SVG path string into a Matplotlib ``Path``.

    Args:
        d: SVG path data string (supports ``M``, ``L``, ``H``, ``V``, ``C``,
            ``Q``, ``A``, and ``Z`` commands, absolute or relative).

    Returns:
        The corresponding Matplotlib :class:`matplotlib.path.Path`.

    Raises:
        ValueError: If an unsupported SVG path command is encountered.
    """
    tokens = _TOKEN_RE.findall(d)
    vertices: list[tuple[float, float]] = []
    codes: list[int] = []
    idx = 0
    cmd = ""
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0

    def _num() -> float:
        nonlocal idx
        val = float(tokens[idx])
        idx += 1
        return val

    while idx < len(tokens):
        if tokens[idx].isalpha():
            cmd = tokens[idx]
            idx += 1
        is_rel = cmd.islower()
        op = cmd.upper()
        if op == "M":
            nx, ny = _num(), _num()
            if is_rel:
                nx, ny = cx + nx, cy + ny
            vertices.append((nx, ny))
            codes.append(mpl_path.Path.MOVETO)
            cx, cy, sx, sy = nx, ny, nx, ny
            cmd = "l" if is_rel else "L"
        elif op == "L":
            nx, ny = _num(), _num()
            if is_rel:
                nx, ny = cx + nx, cy + ny
            vertices.append((nx, ny))
            codes.append(mpl_path.Path.LINETO)
            cx, cy = nx, ny
        elif op == "H":
            nx = _num()
            if is_rel:
                nx += cx
            vertices.append((nx, cy))
            codes.append(mpl_path.Path.LINETO)
            cx = nx
        elif op == "V":
            ny = _num()
            if is_rel:
                ny += cy
            vertices.append((cx, ny))
            codes.append(mpl_path.Path.LINETO)
            cy = ny
        elif op == "C":
            x1, y1, x2, y2, nx, ny = (_num() for _ in range(6))
            if is_rel:
                x1, y1 = cx + x1, cy + y1
                x2, y2 = cx + x2, cy + y2
                nx, ny = cx + nx, cy + ny
            vertices.extend(((x1, y1), (x2, y2), (nx, ny)))
            codes.extend([mpl_path.Path.CURVE4] * 3)
            cx, cy = nx, ny
        elif op == "Q":
            x1, y1, nx, ny = (_num() for _ in range(4))
            if is_rel:
                x1, y1 = cx + x1, cy + y1
                nx, ny = cx + nx, cy + ny
            vertices.extend(((x1, y1), (nx, ny)))
            codes.extend([mpl_path.Path.CURVE3] * 2)
            cx, cy = nx, ny
        elif op == "A":
            rx, ry, rot = _num(), _num(), _num()
            large_arc, sweep = int(_num()), int(_num())
            nx, ny = _num(), _num()
            if is_rel:
                nx, ny = cx + nx, cy + ny
            for c1, c2, end in _arc_to_cubics(
                cx, cy, rx, ry, rot, large_arc, sweep, nx, ny
            ):
                vertices.extend((c1, c2, end))
                codes.extend([mpl_path.Path.CURVE4] * 3)
            cx, cy = nx, ny
        elif op == "Z":
            vertices.append((sx, sy))
            codes.append(mpl_path.Path.CLOSEPOLY)
            cx, cy = sx, sy
        else:
            raise ValueError(f"Unsupported SVG path command: {cmd!r}")
    return mpl_path.Path(vertices, codes)


def _rounded_rect_path(
    x: float, y: float, w: float, h: float, rx: float
) -> mpl_path.Path:
    """Builds an exact circular-arc rounded rectangle matching SVG ``rx``."""
    r = min(rx, w / 2.0, h / 2.0)
    d = (
        f"M{x + r} {y} H{x + w - r} "
        f"a{r} {r} 0 0 1 {r} {r} V{y + h - r} "
        f"a{r} {r} 0 0 1 {-r} {r} H{x + r} "
        f"a{r} {r} 0 0 1 {-r} {-r} V{y + r} "
        f"a{r} {r} 0 0 1 {r} {-r} Z"
    )
    return parse_svg_path(d)


def render_png(
    scene: Scene,
    width_px: int,
    height_px: int,
    *,
    oversample: int | None = None,
) -> Image.Image:
    """Rasterizes ``scene`` into an exact ``(width_px, height_px)`` RGBA image.

    Renders at ``oversample`` times the target size with Matplotlib Agg
    (``snap=False``) and downsamples in premultiplied alpha with an exact box
    filter to avoid Lanczos ringing on transparent edges and dark fills.

    Args:
        scene: Scene description to rasterize.
        width_px: Output image width in pixels.
        height_px: Output image height in pixels.
        oversample: Supersampling factor; defaults to 8 up to 256 px and 4
            above.

    Returns:
        The rasterized RGBA :class:`PIL.Image.Image`.
    """
    if oversample is None:
        oversample = 8 if max(width_px, height_px) <= 256 else 4
    vb_x, vb_y, vb_w, vb_h = scene.view_box
    w_hi = width_px * oversample
    h_hi = height_px * oversample
    dpi = 100.0
    fig = mpl_figure.Figure(figsize=(w_hi / dpi, h_hi / dpi), dpi=dpi)
    fig.patch.set_alpha(0.0)
    canvas = backend_agg.FigureCanvasAgg(fig)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_facecolor("none")
    ax.set_xlim(vb_x, vb_x + vb_w)
    ax.set_ylim(vb_y + vb_h, vb_y)
    ax.set_aspect("auto")
    ax.axis("off")

    pt_per_unit = (w_hi / vb_w) * (72.0 / dpi)
    for order, elem in enumerate(scene.elements, start=1):
        if isinstance(elem, Rect):
            face = elem.fill if elem.fill is not None else "none"
            edge = elem.stroke if elem.stroke is not None else "none"
            lw = elem.stroke_width * pt_per_unit if elem.stroke else 0.0
            if elem.rx > 0.0:
                patch: mpl_patches.Patch = mpl_patches.PathPatch(
                    _rounded_rect_path(
                        elem.x, elem.y, elem.width, elem.height, elem.rx
                    ),
                    facecolor=face,
                    edgecolor=edge,
                    linewidth=lw,
                    joinstyle="miter",
                    snap=False,
                    zorder=order,
                )
            else:
                patch = mpl_patches.Rectangle(
                    (elem.x, elem.y),
                    elem.width,
                    elem.height,
                    facecolor=face,
                    edgecolor=edge,
                    linewidth=lw,
                    joinstyle="miter",
                    snap=False,
                    zorder=order,
                )
            ax.add_patch(patch)
        elif isinstance(elem, Ellipse):
            patch = mpl_patches.Ellipse(
                (elem.cx, elem.cy),
                2.0 * elem.rx,
                2.0 * elem.ry,
                angle=elem.rotate_deg,
                facecolor=elem.fill if elem.fill is not None else "none",
                edgecolor="none",
                linewidth=0.0,
                snap=False,
                zorder=order,
            )
            ax.add_patch(patch)
        elif isinstance(elem, Circle):
            patch = mpl_patches.Circle(
                (elem.cx, elem.cy),
                elem.r,
                facecolor=elem.fill,
                edgecolor="none",
                linewidth=0.0,
                snap=False,
                zorder=order,
            )
            ax.add_patch(patch)
        elif isinstance(elem, Line):
            line = mpl_lines.Line2D(
                [elem.x1, elem.x2],
                [elem.y1, elem.y2],
                color=elem.stroke,
                linewidth=elem.stroke_width * pt_per_unit,
                solid_capstyle=elem.stroke_linecap,
                snap=False,
                zorder=order,
            )
            ax.add_line(line)
        elif isinstance(elem, PathShape):
            face = elem.fill if elem.fill is not None else "none"
            edge = elem.stroke if elem.stroke is not None else "none"
            lw = elem.stroke_width * pt_per_unit if elem.stroke else 0.0
            path_patch = mpl_patches.PathPatch(
                parse_svg_path(elem.d),
                facecolor=face,
                edgecolor=edge,
                linewidth=lw,
                joinstyle=elem.stroke_linejoin,
                capstyle=elem.stroke_linecap,
                snap=False,
                zorder=order,
            )
            if elem.stroke and elem.stroke_opacity != 1.0:
                # Set alpha on the stroke only; paths with opacity have no fill.
                path_patch.set_alpha(elem.stroke_opacity)
            ax.add_patch(path_patch)

    canvas.draw()
    image = Image.frombytes(
        "RGBA",
        canvas.get_width_height(),
        bytes(canvas.buffer_rgba()),
    )
    if oversample != 1:
        # Downsample in premultiplied alpha so transparent borders do not bleed.
        image = (
            image.convert("RGBa")
            .resize((width_px, height_px), Image.Resampling.BOX)
            .convert("RGBA")
        )
    return image


def _write_png(image: Image.Image, path: pathlib.Path) -> None:
    """Writes a deterministic RGBA PNG without metadata chunks."""
    image.save(path, format="PNG", optimize=False)


# %% [markdown]
# ## Asset generation


# %%
def generate_all(out_dir: pathlib.Path, *, scale: float = 1.0) -> list[str]:
    """Generates all approved SVG, PNG, and ICO brand marks into ``out_dir``.

    Args:
        out_dir: Target directory, created if missing.
        scale: Positive finite resolution multiplier applied to
            wordmark/header SVG dimensions and every raster width and height.

    Returns:
        Sorted list of written filenames relative to ``out_dir``.
    """
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale must be positive and finite, got {scale!r}.")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def _scaled(side: int) -> int:
        return max(1, round(side * scale))

    builders = {
        "lazy-wordmark": build_wordmark,
        "lazy-header": build_header,
        "lazy-icon": build_icon,
        "lazy-icon-typed": build_icon_typed,
        "lazy-favicon": build_favicon,
    }
    raster_specs: dict[str, tuple[tuple[str, int, int], ...]] = {
        "lazy-wordmark": (
            ("", 1200, 1213),
            ("-600", 600, 607),
        ),
        "lazy-header": (
            ("", 600, 298),
            ("-240", 240, 119),
        ),
        "lazy-icon": (
            ("-64", 64, 64),
            ("-128", 128, 128),
            ("-256", 256, 256),
            ("-512", 512, 512),
        ),
        "lazy-icon-typed": (
            ("-128", 128, 128),
            ("-256", 256, 256),
            ("-512", 512, 512),
        ),
        "lazy-favicon": (
            ("-16", 16, 16),
            ("-32", 32, 32),
            ("-48", 48, 48),
        ),
    }

    favicon_frames: list[Image.Image] = []
    themes: tuple[Theme, ...] = ("light", "dark")
    for base, builder in builders.items():
        for theme in themes:
            stem = base if theme == "light" else f"{base}-dark"
            scene = builder(theme)
            svg_name = f"{stem}.svg"
            svg_markup = render_svg(scene, scale=scale)
            (out_dir / svg_name).write_text(svg_markup, encoding="utf-8")
            written.append(svg_name)
            # Released READMEs (v0.6.3, v0.7.0, v0.8.0) and the immutable PyPI
            # 0.8.0 description load lazy-logo.svg and lazy-logo-white.svg from
            # main; keep both filenames permanently as wordmark copies.
            if base == "lazy-wordmark":
                legacy_name = (
                    "lazy-logo.svg"
                    if theme == "light"
                    else "lazy-logo-white.svg"
                )
                (out_dir / legacy_name).write_text(svg_markup, encoding="utf-8")
                written.append(legacy_name)
            for suffix, width, height in raster_specs[base]:
                image = render_png(scene, _scaled(width), _scaled(height))
                png_name = f"{stem}{suffix}.png"
                _write_png(image, out_dir / png_name)
                written.append(png_name)
                if base == "lazy-favicon" and theme == "light":
                    favicon_frames.append(image)

    # Composite onto an opaque white tile so iOS does not fill alpha with black.
    apple_raw = render_png(build_icon("light"), _scaled(180), _scaled(180))
    apple_bg = Image.new("RGBA", apple_raw.size, (255, 255, 255, 255))
    apple_icon = Image.alpha_composite(apple_bg, apple_raw)
    _write_png(apple_icon, out_dir / "apple-touch-icon.png")
    written.append("apple-touch-icon.png")

    # Save multi-size favicon.ico from the exact 16, 32, and 48 px frames.
    if scale == 1.0:
        ico_frames = favicon_frames
    else:
        fav_scene = build_favicon("light")
        ico_frames = [render_png(fav_scene, s, s) for s in (16, 32, 48)]
    ico_frames[-1].save(
        out_dir / "favicon.ico",
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48)],
        append_images=ico_frames[:-1],
    )
    written.append("favicon.ico")
    return sorted(written)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for regenerating the lazy logo suite.

    Args:
        argv: Optional command-line arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(
        description="Generate the lazy brand marks deterministically."
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="Output directory (defaults to docs/_static when --scale is 1).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Resolution scale factor applied to SVG sizes and PNG rasters.",
    )
    args = parser.parse_args(argv)
    if args.out is None and args.scale != 1.0:
        parser.error("--out is required when --scale is not 1")
    out_dir = OUT if args.out is None else args.out
    written = generate_all(out_dir, scale=args.scale)
    print(f"Wrote {len(written)} files to {out_dir}")


if __name__ == "__main__":
    main()
