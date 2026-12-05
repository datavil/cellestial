import math, re
from pathlib import Path
STYLE = ("<style>.ink{fill:#1c1b19}.line{stroke:#1c1b19}.py{fill:#0161bd}.accent{fill:#ef6505}"
         "@media (prefers-color-scheme: dark){.ink{fill:#f7f5f0}.line{stroke:#f7f5f0}"
         ".py{fill:#047df1}.accent{fill:#ff772f}}</style>")
THEMES = {"": None, "-light": ("#1c1b19", "#0161bd", "#ef6505"), "-dark": ("#f7f5f0", "#047df1", "#ff772f")}
CLASS = {"#1c1b19": "ink", "#0161bd": "py", "#ef6505": "accent"}
dots = [(float(x), float(y), float(r), CLASS[c]) for x, y, r, c in re.findall(r'cx="([^"]+)" cy="([^"]+)" r="([^"]+)" fill="([^"]+)"', open("source-mark.svg").read())]

def draw(circles):
    return "".join(f'<circle class="{c}" cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"/>' for x, y, r, c in circles)

def bounds(circles, pad=1):
    left = min(x - r for x, y, r, c in circles) - pad; right = max(x + r for x, y, r, c in circles) + pad
    top = min(y - r for x, y, r, c in circles) - pad; bottom = max(y + r for x, y, r, c in circles) + pad
    side = max(right - left, bottom - top)
    return f"{(left + right - side) / 2:.1f} {(top + bottom - side) / 2:.1f} {side:.1f} {side:.1f}"

def polar(radius, angle):
    return 60 + radius * math.cos(math.radians(angle)), 60 + radius * math.sin(math.radians(angle))

# favicon: nine large cells and a few companions, legible at 16px
favicon = [(*polar(41, a), r, c) for a, r, c in (
    (-48, 11, "accent"), (-82, 13, "accent"), (-119, 12, "accent"), (-155, 13, "py"), (168, 14, "py"),
    (131, 12.5, "py"), (96, 13, "ink"), (63, 12, "ink"), (36, 9, "ink"))]

# wordmarks: Space Grotesk, weight 600, tracking -0.03em (the datavil.org wordmark),
# baked to paths by bake.py on the old grid: baseline y=90, x-height 40..90
WORD = Path("wordmark-cellestial.svgfrag").read_text().strip()
WORD_AFTER_C = Path("wordmark-ellestial.svgfrag").read_text().strip()

def write(name, box, body):
    for suffix, colors in THEMES.items():
        text = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}" role="img" aria-label="cellestial">{STYLE}{body}</svg>'
        if colors:
            ink, py, accent = colors
            text = text.replace(STYLE, "").replace('class="ink"', f'fill="{ink}"').replace('class="py"', f'fill="{py}"')
            text = text.replace('class="accent"', f'fill="{accent}"').replace('class="line"', f'stroke="{ink}"')
        open(f"{name}{suffix}.svg", "w").write(text)

write("cellestial-mark", bounds(dots), draw(dots))
write("cellestial-favicon", bounds(favicon), draw(favicon))
write("cellestial-logo", "0 0 542 120", f'<g>{draw(dots)}</g><g transform="translate(130 7)">{WORD}</g>')

# alternative lockup where the mark itself is the initial C
write("cellestial-logo-initial", "0 0 482 120", f'<g>{draw(dots)}</g><g transform="translate(127.5 7)">{WORD_AFTER_C}</g>')

sheet = '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="1100"><rect width="1100" height="550" fill="#f7f5f0"/><rect y="550" width="1100" height="550" fill="#161513"/>'
for y, theme in ((0, "-light"), (550, "-dark")):
    for name, x, top, w, h in (("cellestial-logo", 60, 40, 980, 216), ("cellestial-mark", 60, 300, 200, 200),
                               ("cellestial-favicon", 330, 368, 64, 64), ("cellestial-favicon", 450, 384, 32, 32), ("cellestial-favicon", 540, 392, 16, 16)):
        sheet += open(f"{name}{theme}.svg").read().replace("<svg ", f'<svg x="{x}" y="{y + top}" width="{w}" height="{h}" ', 1)
open("preview.svg", "w").write(sheet + "</svg>")
