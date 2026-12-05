import math
INK,BLUE,RED,LIGHT,DARK="#1c1b19","#2485f1","#e4572e","#f7f5f0","#161513"
def polar(r,a): return 60+r*math.cos(math.radians(a)), 60+r*math.sin(math.radians(a))
def circle(x,y,r,col): return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{col}"/>'
def hexagon(x,y,r,col):
    return f'<path fill="{col}" d="M'+"L".join(f"{x+r*math.cos(math.radians(a)):.1f} {y+r*math.sin(math.radians(a)):.1f}" for a in range(-90,270,60))+'Z"/>'
def lattice(step,inner,outer,opening):
    for row in range(-8,9):
        for column in range(-10,11):
            x=(column+(row%2)/2)*step; y=row*step*math.sqrt(3)/2
            if inner<=math.hypot(x,y)<=outer and abs(math.degrees(math.atan2(y,x)))>opening: yield x,y
def colour(x,y,ink):
    a=math.degrees(math.atan2(y,x))
    if -100<a<0: return RED
    if a>=100 or a<=-160: return BLUE
    return ink
def growing(ink):
    # cells grow along the C, from a faint tail to a bright leading cell
    angles=(48,76,105,137,172,211,254,308); radii=(4,5,6,7.2,8.4,9.8,11.2,13)
    cols=(ink,ink,ink,BLUE,BLUE,ink,ink,RED)
    return "".join(circle(*polar(44,a),r,c) for a,r,c in zip(angles,radii,cols))
def linked(ink):
    pts=[polar(43,a) for a in (-48,-96,-144,168,120,72,34)]
    line=f'<path d="M'+"L".join(f"{x:.1f} {y:.1f}" for x,y in pts)+f'" fill="none" stroke="{ink}" stroke-width="3"/>'
    return line+"".join(circle(x,y,r,c) for (x,y),r,c in zip(pts,(12,8,11,9,12,8,10),(RED,ink,ink,BLUE,BLUE,ink,ink)))
def hexes(ink,step,inner,outer,opening,shape,size):
    return "".join(shape(60+x,60+y,size,colour(x,y,ink)) for x,y in lattice(step,inner,outer,opening))
def rings(ink):
    # two concentric arcs of cells, sizes swelling toward the middle of the C
    out=""
    for radius,count,base in ((49,13,5.6),(31,9,4.6)):
        for k in range(count):
            a=46+k*(268/(count-1)); r=base*(0.7+0.45*math.sin(math.pi*k/(count-1)))
            x,y=polar(radius,a); out+=circle(x,y,r,colour(x-60,y-60,ink))
    return out
import random
def pack(seed,largest,smallest,gap,thick,thin):
    """Greedy circle packing inside a C that is thick at the spine and thin at the tips."""
    rng=random.Random(seed); placed=[]; radius=largest
    while radius>=smallest:
        for _ in range(2500):
            angle=rng.uniform(42,318); closeness=1-abs(angle-180)/138
            width=thin+(thick-thin)*closeness**0.8
            if 2*radius>width*1.05: continue
            slack=max(width/2-radius,0)
            x,y=polar(52-thick/2+rng.uniform(-slack,slack),angle)
            if all(math.hypot(x-u,y-v)>=radius+w+gap for u,v,w,_ in placed): placed.append((x,y,radius,angle))
        radius*=0.86
    return placed
def swirl(ink,mixed=False,**settings):
    rng=random.Random(5); out=""
    for x,y,r,a in pack(**settings):
        col=rng.choice((ink,BLUE,BLUE,RED)) if mixed else sector(a+rng.uniform(-14,14),ink)
        out+=circle(x,y,r,col)
    return out
def sector(a,ink):
    return RED if a>=225 else (BLUE if a>=135 else ink)
base=dict(seed=3,largest=9.5,smallest=1.8,gap=1.1,thick=26,thin=23)
V={"g1-sectors":lambda i:swirl(i,**base),
   "g2-dense":lambda i:swirl(i,**{**base,"seed":21,"largest":8.5,"smallest":1.5,"gap":0.9,"thick":28,"thin":26}),
   "g3-bold":lambda i:swirl(i,**{**base,"seed":11,"largest":11,"smallest":3.2,"thick":25,"thin":23}),
   "g4-mixed":lambda i:swirl(i,mixed=True,**{**base,"seed":21,"largest":8.5,"smallest":1.5,"gap":0.9,"thick":28,"thin":26})}
H=1200
s=f'<svg xmlns="http://www.w3.org/2000/svg" width="{H}" height="{H}" font-family="Helvetica"><rect width="{H}" height="{H}" fill="{LIGHT}"/>'
left=H/2
for n,(name,f) in enumerate(V.items()):
    y=n*300
    for suffix,x,ink,bg in (("",0,INK,LIGHT),("-dark",left,LIGHT,DARK)):
        m=f(ink); open(f"{name}{suffix}.svg","w").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">{m}</svg>')
        s+=f'<rect x="{x}" y="{y}" width="{left}" height="300" fill="{bg}"/><svg x="{x+40}" y="{y+45}" width="180" height="180" viewBox="0 0 120 120">{m}</svg><text x="{x+260}" y="{y+135}" font-size="62" font-weight="bold" fill="{ink}">cellestial</text>'
        for j,z in enumerate((48,32,16)): s+=f'<svg x="{x+265+j*68}" y="{y+170}" width="{z}" height="{z}" viewBox="0 0 120 120">{m}</svg>'
    s+=f'<text x="15" y="{y+30}" font-size="20" fill="{INK}">{name}</text>'
open("even.svg","w").write(s+"</svg>")
