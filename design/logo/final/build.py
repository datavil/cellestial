import math, re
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

# monoline lowercase, same construction as the framex wordmark: x-height 40..90, ascender 16
E = "M{0} 65H{1}Q{1} 45 {2} 45Q{0} 45 {0} 65Q{0} 85 {3} 85H{4}"
def e(x): return E.format(x, x + 41, x + 21, x + 22, x + 39)
LETTERS = (
    "M44 49Q37 45 27 45Q7 45 7 65Q7 85 27 85Q37 85 44 81"      # c
    + e(61)                                                     # e
    + "M121 16V74Q121 85 134 85M147 16V74Q147 85 160 85"        # l l
    + e(176)                                                    # e
    + "M268 48Q261 45 251 45Q236 45 236 55Q236 64 251 65Q268 66 268 75Q268 85 251 85Q240 85 233 81"  # s
    + "M287 24V72Q287 85 302 85M276 45H304"                     # t
    + "M320 40V90M320 20V31"                                    # i
    + "M339 45H358Q371 45 371 59V90M371 65H351Q338 65 338 75Q338 85 351 85H371"  # a
    + "M391 16V74Q391 85 404 85"                                # l
)
WORD = f'<path class="line" fill="none" stroke-width="11" stroke-linejoin="round" d="{LETTERS}"/>'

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
write("cellestial-logo", "0 0 545 120", f'<g>{draw(dots)}</g><g transform="translate(128 7)">{WORD}</g>')

# alternative lockup where the mark itself is the initial C
write("cellestial-logo-initial", "0 0 490 120", f'<g>{draw(dots)}</g><g transform="translate(72 7)"><path class="line" fill="none" stroke-width="11" stroke-linejoin="round" d="{LETTERS.split("Q37 85 44 81",1)[1]}"/></g>')

sheet = '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="1100"><rect width="1100" height="550" fill="#f7f5f0"/><rect y="550" width="1100" height="550" fill="#161513"/>'
for y, theme in ((0, "-light"), (550, "-dark")):
    for name, x, top, w, h in (("cellestial-logo", 60, 40, 980, 216), ("cellestial-mark", 60, 300, 200, 200),
                               ("cellestial-favicon", 330, 368, 64, 64), ("cellestial-favicon", 450, 384, 32, 32), ("cellestial-favicon", 540, 392, 16, 16)):
        sheet += open(f"{name}{theme}.svg").read().replace("<svg ", f'<svg x="{x}" y="{y + top}" width="{w}" height="{h}" ', 1)
open("preview.svg", "w").write(sheet + "</svg>")
