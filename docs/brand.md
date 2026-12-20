# Brand

The name, the logo files, the colors and the typefaces of lazy.

## The name

lazy stands for "Lazy but Accurate Z\* for Yinz". It has two spellings across
three uses:

| Spelling | Use |
| --- | --- |
| lazy | The project, in prose (lower case). |
| `lazy-tfm` | The distribution: `pip install lazy-tfm`, PyPI, version numbers. |
| `lazy` | The import name and the `lazy` command, in code font. |

## The logo

The wordmark is a booktabs table. Its header row spells `l`, `a`, `z`, `y`.
The row of column types underneath reads image, text, time series and
distribution. The `y` column is the target: a vermilion block with a fill
handle, and predicted distributions in the rows below. Every letter is an
outline from Archivo (weight 800, width 112), so no file depends on a font.

`docs/logo/make_logo.py` generates every mark deterministically from one
geometric scene description into `docs/_static/`. Each mark has a light version
and a `-dark` version. Light marks have transparent backgrounds and are drawn
for white pages. Dark wordmarks and headers carry their `#0D1424` navy
background; `lazy-icon-typed-dark` carries a `#0D1424` rounded tile, while
`lazy-icon-dark` and `lazy-favicon-dark` fill only the table body and keep
transparent corners.

| File | Sizes / formats | Use |
| --- | --- | --- |
| `lazy-wordmark`, `lazy-wordmark-dark` | SVG (552 by 558), PNG (1200 by 1213, 600 by 607) | Full wordmark, 240 px wide and up: README hero, docs home page, slides, posters. |
| `lazy-header`, `lazy-header-dark` | SVG (536 by 266), PNG (600 by 298, 240 by 119) | Header-only lockup, 80 to 240 px wide: navigation bars, page headers, footers. |
| `lazy-icon`, `lazy-icon-dark` | SVG, PNG (64, 128, 256, 512 px) | Main icon: avatars, app tiles, stickers, 64 px and up. |
| `lazy-icon-typed`, `lazy-icon-typed-dark` | SVG, PNG (128, 256, 512 px) | Secondary icon for multimodal pages and MulTaBench results, 64 px and up. |
| `lazy-favicon`, `lazy-favicon-dark` | SVG, PNG (16, 32, 48 px) | Main icon drawn for 16 to 48 px. |
| `favicon.ico` | ICO (16, 32, 48 px) | Browser tab fallback where SVG is not read. |
| `apple-touch-icon.png` | PNG (180 px) | Home-screen icon on Apple devices (light icon on an opaque white tile). |
| `lazy-logo.svg`, `lazy-logo-white.svg` | SVG (552 by 558) | Permanent compatibility copies of `lazy-wordmark.svg` and `lazy-wordmark-dark.svg` for released READMEs (`v0.6.3`, `v0.7.0`, `v0.8.0`) and the immutable PyPI `0.8.0` page. |

Prefer the SVG files, which stay sharp at any size. The README uses
`<picture>` with `prefers-color-scheme: dark` to switch between
`lazy-wordmark.svg` and `lazy-wordmark-dark.svg`; the docs navbar switches
between `lazy-header.svg` and `lazy-header-dark.svg`.

## Colors

| Token | Light | Dark | Contrast on page | Use |
| --- | --- | --- | --- | --- |
| ink | `#14213D` | `#E9EDF5` | 15.97:1 / 15.66:1 | Text, rules, letters |
| secondary ink | `#4A5670` | `#A3AEC4` | 7.35:1 / 8.23:1 | Type row, secondary text |
| accent | `#D8432A` | `#FF6A4A` | 4.42:1 / 6.49:1 | Target column only (non-text graphic) |
| accent text | `#B8381F` | `#FF7A5C` | 5.80:1 / 7.17:1 | Links and accent text (4.5:1 or better on the page) |
| tint | `#F7D2C9` | `#5A2A20` | n/a | Predicted cells in the icon |
| page | `#FFFFFF` | `#0D1424` | n/a | Background |

## Type

Headings use Archivo (weight 800, width 112%). Body text uses Geist (400 and
up). Code uses Geist Mono (400 and up). All three are self-hosted as variable
WOFF2 files under `docs/_static/fonts/` with their SIL Open Font License 1.1
texts (`Archivo-OFL.txt`, `Geist-OFL.txt`, `GeistMono-OFL.txt`) and loaded by
`docs/_static/brand.css`, with no external font CDN requests.

## Rules

- The name is lazy, in lower case. The distribution stays `lazy-tfm`.
- The `l` carries a tail at the baseline, which separates it from `I` and `1`.
- Vermilion marks the target column in the logo and icons (and the darker/brighter `accent text` token marks links and accent UI text at 4.5:1 or better contrast).

## Regenerating the files

Edit `docs/logo/make_logo.py`, then run it from the repository root:

```bash
uv run python docs/logo/make_logo.py
```

The output is deterministic: a second run produces byte-for-byte identical
files. Pass `--scale N` together with `--out DIR` to render wordmark/header
SVGs and all PNGs at another resolution multiple into another directory (icon
SVGs remain `viewBox`-only vectors; `--out` is required whenever `--scale` is
not 1).
