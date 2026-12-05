# cellestial logo record (December 2026)

## Final mark

A C built from cells (`u2-full-halved`, kept as `final/source-mark.svg`). The wordmark
lockup uses the mark as the initial letter (`cellestial-logo-initial`). A full-word
lockup (`cellestial-logo`) exists but was not chosen: it reads as "Ccellestial".
The favicon is the full mark with every dot grown by 0.9 units, so all 75 dots survive at
16px (until December 2026 it was a separate nine-dot cut, which read as a different logo).

Recipe: 270 degree C of nearly constant thickness (27); main dot radii are quantiles of
a normal distribution (mean 4.5, sd 1.35, capped at 6.4); large dots are kept inside
the band and away from the tips; about 28% of each color zone borrows another color
(orange top, blue spine, ink bottom); small dots trace both edges, then half of them
are removed by farthest-point sampling. Seed 17. The cap bends the distribution:
37 main dots were placed, with a pile-up at the top size.

## How we got there

| Sheet | Tried | Feedback |
| --- | --- | --- |
| `sheet.png` | A orbit, B constellation, C star, D hex spots | D recalls the Cancer Research UK C; refine B and D |
| `refine.png` | growing, linked, rings, hex lattices, spots | lattice spots too amorphous |
| `regular.png` | symmetric arcs | wanted varied dot sizes |
| `packed.png` | packed dots, tapered | too much like a crescent |
| `even.png` | constant thickness | sizes only big or small, colors too localized |
| `graded.png` | graded sizes, spread colors | colors too homogeneous |
| `blend.png` | soft zones | too localized |
| `between.png` | fixed share of visiting colors | wanted normally distributed sizes |
| `normal.png` | normal size distribution | add small dots to smooth |
| `smooth.png` | small edge dots | big dots on edges look wrong |
| `inner.png` | big dots moved inward | too many small dots |
| `halved.png` | small dots halved | `u2-full-halved` chosen |

## Note for a re-design

A dotted C is close in idea to the Cancer Research UK logo. The layout and palette here
are our own; keep them distinct. Previous identity: animated blue scatter
(`assets/cellestial.anim.svg`, kept so older PyPI pages still render).

Scripts, in order: `make.py`, `refine.py`, `regular.py`, `packed.py`, `even.py`,
`graded.py`, `blend.py`, `between.py`, `normal.py`, `smooth.py`, `inner.py`, `halved.py`.

## Shared Datavil system

| Role | Light | Dark |
| --- | --- | --- |
| ink | `#1c1b19` | `#f7f5f0` |
| blue | `#0161bd` | `#047df1` |
| orange | `#ef6505` | `#ff772f` |
| background used on sheets | `#f7f5f0` | `#161513` |

Palette update (December 2026): orange and blue moved to the "p4 vivid cobalt" pair. The
old pair (`#e4572e` / `#2485f1` light, `#f26b43` / `#3e95fe` dark) had identical luminance
and hues 142 degrees apart in OKLCH, so neither color led. p4 keeps orange near hue 45 at
full chroma and makes blue clearly darker (OKLCH lightness 0.67 vs 0.50 on light pages).
The colors were swapped by hex code and the PNGs recolored pixel by pixel; the study is in
datavil.github.io `design/palette/`.

Wordmarks are Space Grotesk, weight 600, tracking -0.03em, the datavil.org wordmark
setting (until December 2026 they were custom monoline strokes). `final/bake.py` turns the
word into one path on the old grid (baseline y=90, x-height 40..90) and writes
`final/wordmark-*.svgfrag`, so no font is needed to view or rebuild the logos; rerun it
(`python -I bake.py SpaceGrotesk.ttf 600 <word>`, Space Grotesk is under the SIL OFL 1.1)
only to change the word. Every final SVG ships as auto (follows the system theme), `-light` and `-dark`.

## Regenerating

```bash
cd design/logo/final && python3 build.py
```

Concept scripts in `concepts/` write into the current folder. Previews were rendered on
macOS with `qlmanage -t -s 1200 -o . sheet.svg`. Layouts use seeded randomness.
