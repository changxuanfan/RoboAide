import mujoco as mj

from benchmark.home.service import configure

from .apartment import CHAIR
from .apartment_x_lounge import Apartment
from .reading import joint, upright

SCENE_STATE = "x02"
OPTIONS = {}
SETUP = {"settle_s": .6}
D = "s02/dishwasher_door"
R = "s02/dishwasher_rack_up"
TOP = "s02/west_carcass"
DRY = "s02/bowl_drying_1_body"
ISLAND = "s02/peninsula_carcass"
BOWLS = ("s02/dw_bowl_1_body","s02/dw_bowl_2_body")
CUPS = ("s03/ct_cup_a_body","s03/ct_cup_b_body","s02/teacup_sb_1_body")


def prepare(b,setup):
    stage = {DRY:[-5.465,6.13,.902],CUPS[1]:[-3.712,5.022,.903], CUPS[2]:[-3.71,5.203,.903]}
    for k in BOWLS:
        xyz=b.data.body(k).xpos.copy()
        xyz[0]+=.384
        stage[k]=xyz.tolist()
    configure(b,setup,dict(seat_origin=CHAIR,stage=stage,opening={D:1.55,R:.384},
                           keep=[D,R,CUPS[0],"s03/ct_tray_wood_body"]))


def still_borne(state, ratios, eligible, dt):
    # A soft-close transient can redistribute reactions in a single tick.
    # Demand continuous positive contact AND at least 80 percent of weight
    # in signed vertical impulse over each complete 20 ms interval per cup.
    window = state.setdefault('rack_load', [])
    if not eligible or not all(q > 0. for q in ratios):
        window.clear()
        return False
    n = max(1, round(.020 / dt))
    window.append([float(q) for q in ratios])
    del window[:-n]
    return len(window) == n and all(sum(rows) >= .8 * n - 1.e-12 for rows in zip(*window, strict=True))


def change(a,b):
    s=b.sim.rooms['s02'].behaviors["s02/dishwasher"].s
    d=b.data
    bad=s["state"]!="off" or any(d.body(k).xipos[2]<.25 for k in CUPS+BOWLS+(DRY,)) or intrusion(a,b)
    extension = joint(b, R)
    # Do not let a closing front or a lower rack support or trap a cup.
    eligible = all(upright(b, k) < -.90 and not b.robot.holds(k)
                   and not a.touching(b, k, 's02/dishwasher_rack_low')
                   and not a.touching(b, k, D) for k in CUPS)
    loaded = still_borne(a.state, [a.fraction(b, k, R) for k in CUPS], eligible, b.dt)
    if extension < a.state['start'] - .025:
        a.state['retracting'] = True
    if a.state.get('retracting') and not loaded:
        bad = True
    if s["door_open"] or extension > .016:
        return False,bad
    ok = upright(b,DRY)>.91 and a.resting(b,DRY,ISLAND) and d.body(DRY).xpos[2]>.895
    ok=ok and all(upright(b,k)<-.90 and a.resting(b,k,R) for k in CUPS)
    for k in BOWLS:
        x,y,z=d.body(k).xipos
        ok=ok and 5.68<y<6.32 and -5.70<x<-5.08 and z>.90 and upright(b,k)<-.90 and a.resting(b,k,TOP)
    bad |= any(a.touching(b, k, 's02/dishwasher_rack_low') or a.touching(b, k, D) for k in CUPS)
    return ok,bad


def begin(b,setup):
    return Apartment(b, change, .45, anchors=(TOP, ISLAND), cargo=CUPS+BOWLS+(DRY,), start=joint(b, R))


def intrusion(a,b):
    # These native bodies are filtered from one another. Check box surfaces
    # directly to reject door-through-rack closures while allowing contact.
    q=(joint(b,D),joint(b,R),joint(b,"s02/dishwasher_rack_low"))
    if getattr(a,"checked",None)==q:
        return a.intersects
    if not hasattr(a,"pairs"):
        m=b.model
        bars=[]
        for k in (R,"s02/dishwasher_rack_low"):
            body=m.body(k).id
            start=int(m.body_geomadr[body])
            bars.extend(x for x in range(start,start+int(m.body_geomnum[body]))
                        if m.geom_contype[x] or m.geom_conaffinity[x])
        a.pairs=[(m.geom(f"{D}_prim{i}").id,x) for i in range(2) for x in bars]
    a.checked=q
    a.intersects=any(mj.mj_geomDistance(b.model,b.data,i,j,.002,None)<-.002 for i,j in a.pairs)
    return a.intersects
