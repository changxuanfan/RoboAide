"""S06 crib: the published asset `crib` (built by the S06 asset builder crib) with a spring-column mattress, and its behaviour.
Drop side with two concealed catches, four base heights on spring pins (mechanism geometry as in the functional prototype).

Crib frame (origin at the floor centre, x along the 1.26 m length, y across, z up): outside 1.305 x 0.785 m, top rail 0.87 m
(reference board: cot 74 x 126 x 87 cm). The frame is one free body (floor furniture is pushable by its real weight).

Drop side (front, -y). One slide joint `<p>_rail` (0 lowered, 0.20 m raised). Each end stile has a notch; a small spring tongue in
each end post (`<p>_catch_head`, `<p>_catch_foot`, slide, 0 = out) presses on the stile and snaps into the notch when the side reaches
the top, so the side rests on both tongues. To lower it, both tongues must be pulled back (each by a 8 x 16 mm tab on the post's front
face, about 3 N) at the same time: with one tongue out the side stays up. Nothing scripted holds the side: the notch and the tongues
are contact. The catches are 12 x 10 mm tongues inside the posts.

Base heights. The base (deck + mattress, 7.5 kg) hangs from two spring pins, one at each end (`<p>_pin_head`, `<p>_pin_foot`, slide,
0 = out). Each pin runs in a channel in the end panel with four holes (deck at 0.12 / 0.22 / 0.32 / 0.42 m; mattress top 0.109 m
higher). The base has a lift slide `<p>_base_z` and a tilt hinge `<p>_base_tilt` (about y), so one end can be moved at a time, as one
does with a real crib: press the pin, lift or lower that end, let the pin snap into the next hole, then the other end.

Behaviour `S06Crib` reads the state: rail_up, catch_head, catch_foot, secured; base_head_idx, base_foot_idx, base_idx, base_level_mm,
base_locked. It writes nothing.
"""
import math

from roboaide.behaviors.core import Behavior, In, Obs, register
from roboaide.physics import materials as _MT

from .common import published

L2, W2 = 0.63, 0.37                 # post centres
POST = 0.0225                       # post half-size
PANEL_X = 0.63                      # end panel centre plane; inner face at 0.612
RAIL_TRAVEL = 0.20
CATCH_Z = 0.60                      # tongue height (fixed in the post)
NOTCH_Z_LOWERED = CATCH_Z - RAIL_TRAVEL
NOTCH_HALF = 0.009                  # notch half-height (tongue 0.005 + 4 mm)
TONGUE_IN = 0.012                   # tongue travel back into the post
DECK_Z0, PITCH, N_HEIGHTS = 0.12, 0.10, 4
HOLE_HALF = 0.009                   # hole half-height around a 6 mm pin radius
PIN_X, PIN_Y, PIN_R = 0.606, 0.30, 0.006
BASE_HALF = (0.604, 0.33, 0.009)
MATTRESS_HALF = (0.600, 0.325, 0.050)
BASE_MASS, RAIL_MASS, FRAME_MASS = 7.5, 3.0, 22.0
# Drop-side counterbalance (so every robot can raise the side): a constant-force spring carries 70 % of the 3 kg side
# (gravcomp on <p>_rail): lifting it takes 0.3 x 29.4 N + 0.5 N friction = 9.3 N (G1 12.6 N); unlatched it still falls (8.3 N net).
RAIL_CB = 0.7


ASSET = "crib"
# Spring-column mattress: 12 x 7 columns of 10 x 9.3 cm, 10 cm deep, priority 1 over people.
# k_area 6e4 N/m^3 with couple 2 (S01's coupling): 1.5x S01's domestic-mattress middle (4e4, where a 50 N palm sinks 20.7 mm), a firm
# infant mattress: measured 50 N palm and 8.5 kg infant sinks are in tests/scenes/s06/test_crib.py (k_area 2.5e5 gave 2.9 mm under the palm:
# the coupling tendons spread the load over the neighbours).
MATTRESS = dict(k_area=6.0e4, tau=0.03, mass_area=3.0, couple=2.0, couple_tau=0.03, travel=0.08, ny=7, pitch_x=0.10,
                friction=_MT.friction("cover_spring_surface"))     # named material, friction 0.65
MATTRESS_TOP = DECK_Z0 + BASE_HALF[2] + 2 * MATTRESS_HALF[2]          # unloaded top, base at height 0 (asset frame)


def mattress(p="crib"):
    """column_surface fragments of the mattress, hung on the deck (body frame = the asset frame)."""
    from roboaide.physics import soft_surface as SS
    m = MATTRESS
    return SS.column_surface(f"{p}_mattress", [dict(body=f"{p}_deck", pos=(0.0, 0.0, MATTRESS_TOP), quat=(1.0, 0.0, 0.0, 0.0),
                                                    x=(-MATTRESS_HALF[0], MATTRESS_HALF[0]), y=(-MATTRESS_HALF[1], MATTRESS_HALF[1]),
                                                    depth=2 * MATTRESS_HALF[2])],
                             m["ny"], m["pitch_x"], m["k_area"], tau=m["tau"], mass_area=m["mass_area"], couple=0.0, travel=m["travel"],
                             friction=m["friction"], priority=1, condim=3)


def _tendons(info):
    from .common import column_tendons
    return column_tendons(info, MATTRESS["couple"], MATTRESS["couple_tau"])


def parts(p="crib", pos=(0, 0, 0), yaw=0.0, fixed=False):
    """(world fragment, mesh assets, contact) of the crib with its mattress columns. The columns' coupling tendons travel in the
    contact string (</contact><tendon>..</tendon><contact>, as S01's soft.py does: the room model has no tendon slot)."""
    from roboaide.physics import soft_surface as SS
    frag, mesh, contact = published(ASSET, p, pos, yaw, fixed)
    tag = f'<body name="{p}_rail"'
    i = frag.index(tag) + len(tag)
    frag = frag[:i] + f' gravcomp="{RAIL_CB:g}"' + frag[i:]                 # the drop side's counterbalance
    from .common import columns_on, slab_geom
    if not columns_on():
        tag = f'<body name="{p}_deck"'
        i = frag.index(tag)
        k = frag.index(">", i) + 1
        frag = frag[:k] + slab_geom(f"{p}_mattress_slab", (0.0, 0.0, MATTRESS_TOP), (MATTRESS_HALF[0], MATTRESS_HALF[1], MATTRESS_HALF[2]),
                                    MATTRESS["friction"]) + frag[k:]
        return frag, mesh, contact
    col = mattress(p)
    tag = f'<body name="{p}_deck"'
    i = frag.index(tag)
    k = frag.index(">", i) + 1
    frag = frag[:k] + col["inserts"][f"{p}_deck"] + frag[k:]
    contact += SS.column_excludes(col["info"], [f"{p}_deck", f"{p}_pin_head", f"{p}_pin_foot"])
    contact += _tendons(col["info"])
    return frag, mesh + col["asset"], contact


def xml(p="crib", pos=(0, 0, 0), yaw=0.0, free=True):
    return parts(p, pos, yaw, fixed=not free)[0]


def set_state(model, data, p="crib", rail_up=True, base_idx=2):
    """Write a consistent opening: drop side raised on its catches (or lowered with the tongues pressed by the stiles); base at a height."""
    import mujoco
    q = lambda j: model.jnt_qposadr[model.joint(f"{p}_{j}").id]
    if rail_up:
        data.qpos[q("rail")] = RAIL_TRAVEL - (NOTCH_HALF - 0.005)
        tongue = 0.0
    else:
        data.qpos[q("rail")] = 0.0
        tongue = -(0.604 - (L2 - POST - 0.012))      # pressed back to the stile face
    data.qpos[q("catch_head")] = data.qpos[q("catch_foot")] = tongue
    data.qpos[q("base_z")] = PITCH * base_idx - (HOLE_HALF - PIN_R)    # resting on the lower edge of the hole
    data.qpos[q("base_tilt")] = 0.0
    data.qpos[q("pin_head")] = data.qpos[q("pin_foot")] = 0.0
    mujoco.mj_forward(model, data)


def bindings(p="crib"):
    j = lambda n: f"{p}_{n}"
    return [dict(name=p, type="S06Crib", bind=dict(rail=j("rail"), catch_head=j("catch_head"), catch_foot=j("catch_foot"),
                                                   base_z=j("base_z"), base_tilt=j("base_tilt"), pin_head=j("pin_head"), pin_foot=j("pin_foot")))], {}


@register
class S06Crib(Behavior):
    """Reads the crib's drop side, its two catches and the base height from the joints (state only; the mechanism is contact)."""
    every_s = 0.01
    contract = "Joints <p>_rail, <p>_catch_head/foot, <p>_base_z, <p>_base_tilt, <p>_pin_head/foot as built by benchmark/s06/devices/crib.py."
    inputs = dict(rail=In("joint_pos", "drop side slide"), catch_head=In("joint_pos", "head-end tongue"), catch_foot=In("joint_pos", "foot-end tongue"),
                  base_z=In("joint_pos", "base lift"), base_tilt=In("joint_pos", "base tilt"), pin_head=In("joint_pos", "head-end pin"),
                  pin_foot=In("joint_pos", "foot-end pin"))
    params = dict(up_tol=(0.012, "m", "the side counts as up within this of full travel"),
                  hole_tol=(0.006, "m", "an end within this of a hole centre is at that height"))
    observables = dict(rail_up=Obs("bool", "", "drop side raised"), rail_height_m=Obs("float", "m", "drop side travel (0 lowered, 0.20 raised)"),
                       catch_head=Obs("bool", "", "head-end catch engaged (tongue out and in the notch)"),
                       catch_foot=Obs("bool", "", "foot-end catch engaged"), secured=Obs("bool", "", "side up and both catches engaged"),
                       base_head_idx=Obs("int", "", "head-end height 0 (lowest) to 3, -1 between holes"),
                       base_foot_idx=Obs("int", "", "foot-end height, -1 between holes"),
                       base_idx=Obs("int", "", "base height when both ends agree, else -1"),
                       base_level_mm=Obs("float", "mm", "head-end minus foot-end height"),
                       base_locked=Obs("bool", "", "both pins out and in holes"))

    def setup(self, info):
        # engaged: a tongue or pin pressed back by less than half its travel (its joint range; 0 = out) is still in its notch or hole
        self.engaged_q = {k: 0.5 * min(info[k]["range"]) for k in ("catch_head", "catch_foot", "pin_head", "pin_foot")}
        self.s.update(rail_up=False, rail_height_m=0.0, catch_head=False, catch_foot=False, secured=False, base_head_idx=-1,
                      base_foot_idx=-1, base_idx=-1, base_level_mm=0.0, base_locked=False)

    def _end(self, z, tilt, sx, pin, pin_role):
        h = z - sx * PIN_X * math.sin(tilt)            # rotation about +y lowers the +x end
        k = round((h + (HOLE_HALF - PIN_R)) / PITCH)
        at = 0 <= k < N_HEIGHTS and abs(h + (HOLE_HALF - PIN_R) - k * PITCH) <= self.p["hole_tol"]
        return (k if at else -1), h, (pin > self.engaged_q[pin_role] and at)

    def step(self, inp, dt):
        p, s = self.p, self.s
        r = inp["rail"]
        up = r >= RAIL_TRAVEL - p["up_tol"]
        ch, cf = (up and inp[k] > self.engaged_q[k] for k in ("catch_head", "catch_foot"))
        hi, hh, ph = self._end(inp["base_z"], inp["base_tilt"], 1, inp["pin_head"], "pin_head")
        fi, hf, pf = self._end(inp["base_z"], inp["base_tilt"], -1, inp["pin_foot"], "pin_foot")
        s.update(rail_up=bool(up), rail_height_m=float(r), catch_head=bool(ch), catch_foot=bool(cf), secured=bool(up and ch and cf),
                 base_head_idx=int(hi), base_foot_idx=int(fi), base_idx=int(hi) if hi == fi else -1,
                 base_level_mm=float((hh - hf) * 1000.0), base_locked=bool(ph and pf))


def contact(p="crib", free=True):
    return parts(p, fixed=not free)[2]
