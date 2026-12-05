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
def graded(seed,top,low,gap,thick,count):
    """Pack radii spread evenly from top to low, then fill leftover holes."""
    rng=random.Random(seed); placed=[]
    wanted=sorted((low+(top-low)*(k/(count-1))**1.15 for k in range(count)),reverse=True)
    def place(radius,tries):
        best=None
        for _ in range(tries):
            angle=rng.uniform(43,317); slack=max(thick/2-radius,0)
            x,y=polar(52-thick/2+rng.uniform(-slack,slack),angle)
            clearance=min((math.hypot(x-u,y-v)-radius-w for u,v,w in placed),default=99)
            # prefer snug positions so the band fills without large holes
            if clearance>=gap and (best is None or clearance<best[0]): best=(clearance,x,y)
        if best: placed.append((best[1],best[2],radius))
    for radius in wanted: place(radius,700)
    for radius in (3.2,2.6,2.1,1.7):
        for _ in range(8): place(radius,900)
    return placed
def spread(ink,seed,**settings):
    """Give each dot the colour that is rarest among its neighbours and overall."""
    rng=random.Random(seed+1); done=[]; area={ink:0,BLUE:0,RED:0}; out=""
    for x,y,r in sorted(graded(seed,**settings),key=lambda d:-d[2]):
        def cost(col):
            near=sum(w*w/max(math.hypot(x-u,y-v),1)**2 for u,v,w,c in done if c==col)
            return near+area[col]/(sum(area.values())+1)+rng.random()*0.15
        col=min(area,key=cost); area[col]+=r*r; done.append((x,y,r,col)); out+=circle(x,y,r,col)
    return out
dense=dict(top=8,low=2.4,gap=0.9,thick=27,count=44)
open_=dict(top=8.2,low=2.4,gap=1.4,thick=27,count=36)
def blend(ink,seed,softness):
    """Colour zones with soft borders: each dot's angle is jittered before picking a zone."""
    rng=random.Random(seed*7); out=""
    for x,y,r in graded(seed,**dense):
        angle=math.degrees(math.atan2(y-60,x-60))%360
        out+=circle(x,y,r,sector(angle+rng.gauss(0,softness),ink))
    return out
def mixed_share(ink,seed,share):
    """Keep colour zones, but give an exact, evenly spread share of each zone a visiting colour."""
    rng=random.Random(seed+int(share*100)); zones={ink:[],BLUE:[],RED:[]}; out=""
    for x,y,r in graded(seed,**dense):
        angle=math.degrees(math.atan2(y-60,x-60))%360
        zones[sector(angle+rng.gauss(0,10),ink)].append((angle,x,y,r))
    for home,dots in zones.items():
        dots.sort(); others=[c for c in zones if c!=home]; carry=0.5; visits=0
        for _,x,y,r in dots:
            carry+=share; col=home
            if carry>=1: carry-=1; col=others[visits%2]; visits+=1
            out+=circle(x,y,r,col)
    return out
from statistics import NormalDist
def graded(seed,mean,deviation,count,gap,thick):
    """Pack dots whose radii are exact quantiles of a normal distribution, largest first."""
    wanted=sorted((min(max(NormalDist(mean,deviation).inv_cdf((k+0.5)/count),1.5),6.4) for k in range(count)),reverse=True)
    best=[]
    # try several layouts and keep the one that fits the most of the distribution
    for attempt in range(25):
        rng=random.Random(seed*100+attempt); placed=[]
        for radius in wanted:
            found=None
            spreading=len(placed)<12  # keep the largest dots apart, then fill snugly
            for _ in range(900):
                inset=max(radius-3.4,0)  # bigger dots stay deeper inside the band and away from the tips
                angle=rng.uniform(43+inset*7,317-inset*7); slack=max(thick/2-radius-inset*2.2,0)
                x,y=polar(52-thick/2+rng.uniform(-slack,slack),angle)
                clearance=min((math.hypot(x-u,y-v)-radius-w for u,v,w in placed),default=99)
                if clearance>=gap and (found is None or (clearance>found[0] if spreading else clearance<found[0])): found=(clearance,x,y)
            if found: placed.append((found[1],found[2],radius))
        if len(placed)>len(best): best=placed
        if len(best)==count: break
    return best
dense=dict(mean=4.5,deviation=1.35,count=46,gap=0.8,thick=27)
for seed in (4,17,29):
    radii=[r for *_,r in graded(seed,**dense)]
    print(seed,len(radii),[sum(low<=r<low+1 for r in radii) for low in range(1,9)])
def smooth(ink,seed,share,sizes,gap=0.7):
    """The normal-distributed dots, plus small ones that trace both edges and plug holes."""
    big=graded(seed,**dense); base=mixed_share(ink,seed,share)
    colours=[part.split('"')[0] for part in base.split('fill="')[1:]]
    # mixed_share emits zone by zone, so read positions back from its own markup
    placed=[(float(p.split('cx="')[1].split('"')[0]),float(p.split('cy="')[1].split('"')[0]),float(p.split(' r="')[1].split('"')[0])) for p in base.split("<circle")[1:]]
    coloured=list(zip(placed,colours)); taken=list(placed); out=base; rng=random.Random(seed+99)
    def add(x,y,r):
        nonlocal out
        if any(math.hypot(x-u,y-v)<r+w+gap for u,v,w in taken): return
        near=sorted(coloured,key=lambda d:math.hypot(x-d[0][0],y-d[0][1]))[:3]
        taken.append((x,y,r)); out+=circle(x,y,r,rng.choice(near)[1])
    for r in sizes:
        # edges first, so the outline of the C becomes continuous
        for radius in (52-r,25+r):
            for step in range(430,3171,4): add(*polar(radius,step/10),r)
    for r in sizes:
        for _ in range(2500): add(*polar(rng.uniform(25+r,52-r),rng.uniform(43,317)),r)
    return out
import re
def halved(ink,seed,share,sizes,bigger=1.0):
    """Keep every main dot and half of the small ones, chosen to stay evenly spread."""
    circles=re.findall(r'<circle [^>]*/>',smooth(ink,seed,share,sizes))
    main=len(re.findall(r'<circle ',mixed_share(ink,seed,share)))
    def point(c): return tuple(float(re.search(rf' {k}="([^"]+)"',c).group(1)) for k in ("cx","cy","r"))
    small=circles[main:]; chosen=[]; rest=list(small)
    while len(chosen)<len(small)//2:
        # farthest-point sampling, slightly favouring the larger of the small dots
        def score(c):
            x,y,r=point(c)
            return min((math.dist((x,y),point(k)[:2]) for k in chosen),default=99)+0.8*r
        pick=max(rest,key=score); rest.remove(pick); chosen.append(pick)
    if ink==INK: print(seed,sizes,"main",main,"small",len(small),"->",len(chosen))
    grown=[re.sub(r' r="([^"]+)"',lambda m:f' r="{float(m.group(1))*bigger:.2f}"',c) for c in chosen]
    return "".join(circles[:main]+grown)
V={"u1-full-halved":lambda i:halved(i,4,0.28,(2.3,1.6,1.1)),
   "u1-light-halved":lambda i:halved(i,4,0.28,(1.9,)),
   "u1-full-halved-plump":lambda i:halved(i,4,0.28,(2.3,1.6,1.1),1.12),
   "u2-full-halved":lambda i:halved(i,17,0.28,(2.3,1.6,1.1))}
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
open("halved.svg","w").write(s+"</svg>")
