"""Bake a word in Space Grotesk to one SVG path, in the wordmark grid of the datavil logos.

The grid is the old monoline one: baseline at y=90, x-height 50 units (40..90), left edge
at x=0. Usage: python -I bake.py FONT WEIGHT WORD  (prints: width and path data)
"""
import sys
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

path, weight, word = sys.argv[1], float(sys.argv[2]), sys.argv[3]
TRACKING = -0.03  # em, as the datavil.org wordmark (.brand-word)
font = instantiateVariableFont(TTFont(path), {"wght": weight})
glyphs, cmap, em = font.getGlyphSet(), font.getBestCmap(), font["head"].unitsPerEm
x_height = font["OS/2"].sxHeight
scale = 50 / x_height

def layout(x_shift):
    advance = 0
    for letter in word:
        name = cmap[ord(letter)]
        yield advance + x_shift, glyphs[name]
        advance += glyphs[name].width + TRACKING * em

bounds = BoundsPen(glyphs)
for x, glyph in layout(0):
    glyph.draw(TransformPen(bounds, (1, 0, 0, 1, x, 0)))
left, _, right, _ = bounds.bounds
pen = SVGPathPen(glyphs, lambda v: f"{v:.2f}".rstrip("0").rstrip("."))
for x, glyph in layout(-left):
    glyph.draw(TransformPen(pen, (scale, 0, 0, -scale, x * scale, 90)))
print(f"{(right - left) * scale:.2f}")
print(pen.getCommands())
