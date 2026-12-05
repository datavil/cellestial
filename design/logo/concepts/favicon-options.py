import re
F = "/Users/zaf4/datavil/cellestial/design/logo/final/"
dots = [(float(x), float(y), float(r), c) for x, y, r, c in re.findall(r'cx="([^"]+)" cy="([^"]+)" r="([^"]+)" fill="([^"]+)"', open(F + "source-mark.svg").read())]
INK = {"light": {"#1c1b19": "#1c1b19", "#0161bd": "#0161bd", "#ef6505": "#ef6505"},
       "dark":  {"#1c1b19": "#f7f5f0", "#0161bd": "#047df1", "#ef6505": "#ff772f"}}
BOX = "0.6 7.2 105.5 105.5"
def svg(circles, theme, box=BOX):
    body = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{INK[theme][c]}"/>' for x, y, r, c in circles)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}">{body}</svg>'
options = {
    "a-full-mark": dots,                                              # all 75 dots, nothing dropped
    "b-full-thicker": [(x, y, r + 0.9, c) for x, y, r, c in dots],    # all 75, every dot grown a little
    "c-big-dots": [d for d in dots if d[2] >= 3],                     # the 31 dots of radius >= 3
}
for name, circles in options.items():
    for theme in ("light", "dark"):
        open(f"{name}-{theme}.svg", "w").write(svg(circles, theme))
for theme in ("light", "dark"):
    open(f"d-current-{theme}.svg", "w").write(open(F + f"cellestial-favicon-{theme}.svg").read())
