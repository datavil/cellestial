import math
INK,BLUE,RED,BG="#1c1b19","#2485f1","#e4572e","#f7f5f0"
def c(x,y,r,color): return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"/>'
def polar(r,a): return 60+r*math.cos(math.radians(a)), 60+r*math.sin(math.radians(a))
# A: a cell as a planet: nucleus, membrane orbit, one satellite
orbit=(f'<g transform="rotate(-28 60 60)"><ellipse cx="60" cy="60" rx="52" ry="24" fill="none" stroke="{INK}" stroke-width="7"/></g>'
       f'<circle cx="60" cy="60" r="27" fill="{BLUE}" stroke="{BG}" stroke-width="6"/>'+c(99,31,11,RED))
# B: cells arranged as a C, like a constellation
const="".join(c(*polar(43,a),r,col) for a,r,col in ((-48,10,RED),(-96,8,INK),(-144,12,INK),(168,9,BLUE),(120,13,BLUE),(72,8,INK),(34,11,INK)))
# C: four pointed cells making a star, sibling of the framex x
kite="M60 53L48 38L60 6L72 38Z"
star="".join(f'<path d="{kite}" transform="rotate({a} 60 60)" fill="{col}"/>' for a,col in ((0,RED),(90,INK),(180,BLUE),(270,INK)))
# D: spatial hex spots forming a C, one spot highlighted
def hexagon(x,y,col,r=15.5):
    return '<path fill="%s" d="M%sZ"/>'%(col,"L".join("%.1f %.1f"%(x+r*math.cos(math.radians(a)),y+r*math.sin(math.radians(a))) for a in range(-90,270,60)))
hexes="".join(hexagon(x,y,col,21) for x,y,col in ((53,27,INK),(91,27,RED),(34,60,BLUE),(53,93,INK),(91,93,INK)))
hexes=f'<g transform="translate(-2 0)">{hexes}</g>'
V={"a-orbit":orbit,"b-constellation":const,"c-star":star,"d-spatial":hexes}
s=f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1200" font-family="Helvetica" fill="{INK}"><rect width="1200" height="1200" fill="{BG}"/>'
for i,(n,b) in enumerate(V.items()):
    open(n+".svg","w").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">{b}</svg>')
    x,y=(i%2)*600+180,(i//2)*600
    s+=f'<svg x="{x}" y="{y+60}" width="240" height="240" viewBox="0 0 120 120">{b}</svg><text x="{x+120}" y="{y+350}" text-anchor="middle" font-size="22">{n[0].upper()}</text><text x="{x+120}" y="{y+410}" text-anchor="middle" font-size="40" font-weight="bold">cellestial</text>'
    for k,z in enumerate((48,32,16)): s+=f'<svg x="{x+50+k*68}" y="{y+450}" width="{z}" height="{z}" viewBox="0 0 120 120">{b}</svg>'
open("sheet.svg","w").write(s+"</svg>")
