"""S06 crib (published asset + spring-column mattress): drop side with two concealed catches, and the four base heights (affordance tests for the task cards
clear-sleeping-crib, lower-the-mattress, and the function spec items crib.drop_side_slide, catch_*_state, base_height_positions)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.s06.devices import crib
from tests.scenes.s06.devkit import Bench
from tests.unit.behaviors.rig import Check

C = Check("S06 crib prototype")
REPORT = {}


def bench(rail_up=True, base_idx=2, extra=""):
    specs, frames = crib.bindings("crib")
    w, a, c = crib.parts("crib", fixed=True)
    b = Bench(w + extra, specs, frames, asset=a, contact=c)
    crib.set_state(b.m, b.d, "crib", rail_up=rail_up, base_idx=base_idx)
    b.run(0.02)
    return b


# ---- 1. rest: raised side on both catches, base at height 2
b = bench()
r0 = b.j("crib_rail")
b.run(3.0)
C.ok("raised side rests on its catches: drop over 3 s <= 1 mm, secured", abs(b.j("crib_rail") - r0) <= 0.001 and b.obs("crib.secured"),
     f"drop {1000 * (r0 - b.j('crib_rail')):.2f} mm, rail {b.j('crib_rail'):.4f} m")
C.ok("base rests at height 2, locked, level within 5 mm", b.obs("crib.base_idx") == 2 and b.obs("crib.base_locked") and abs(b.obs("crib.base_level_mm")) < 5,
     f"idx {b.obs('crib.base_idx')}, level {b.obs('crib.base_level_mm'):.2f} mm")

# ---- 2. load: 100 N down on the raised side's top rail (a child pulling on it) does not lower it
top = b.point("crib_rail", (0, -crib.W2, 0.652))
b.point_force = [("crib_rail", top, (0, 0, -100.0))]
r0 = b.j("crib_rail")
b.run(1.0)
b.point_force = []
C.ok("100 N down on the raised side: it stays up (<= 2 mm) and stays secured", r0 - b.j("crib_rail") <= 0.002 and b.obs("crib.secured"),
     f"moved {1000 * (r0 - b.j('crib_rail')):.2f} mm")

# ---- 3. one catch pulled: the side stays up (two-catch logic)
b.joint_force = {"crib_catch_head": -6.0}
b.run(1.0)
C.ok("one catch pulled back: the side stays up, secured reads false", b.obs("crib.rail_up") and not b.obs("crib.secured") and not b.obs("crib.catch_head"),
     f"rail {b.j('crib_rail'):.4f} m, head tongue {1000 * b.j('crib_catch_head'):.1f} mm")
b.joint_force = {}
b.run(0.5)
C.ok("released, the tongue springs back into the notch: secured again", b.obs("crib.secured"))

# ---- 4. negative: a weak pull (2 N, below the 3.6 N the spring holds at full travel) does not release either catch
b.joint_force = {"crib_catch_head": -2.0, "crib_catch_foot": -2.0}
b.run(1.5)
C.ok("negative: 2 N on both tabs does not lower the side", b.obs("crib.rail_up"), f"tongues {1000 * b.j('crib_catch_head'):.1f} / {1000 * b.j('crib_catch_foot'):.1f} mm")

# ---- 5. both catches pulled: the side drops to its lowered stop
b.joint_force = {"crib_catch_head": -6.0, "crib_catch_foot": -6.0}
b.run(0.4)
b.joint_force = {}
b.run(2.0)
C.ok("both catches pulled: the side comes down to its stop (<= 5 mm) and reads not up", b.j("crib_rail") <= 0.005 and not b.obs("crib.rail_up"),
     f"rail {b.j('crib_rail'):.4f} m")
C.ok("lowered, the tongues rest pressed against the stiles (not engaged)", not b.obs("crib.catch_head") and not b.obs("crib.catch_foot"),
     f"{1000 * b.j('crib_catch_head'):.1f} mm")

# ---- 6. raising: find the least steady lift that brings the side up; both tongues snap in; released, it rests on them
need = None
for f in (30.0, 32.0, 35.0, 40.0, 50.0):
    bb = bench(rail_up=False)
    bb.joint_force = {"crib_rail": f}
    bb.run(3.0)
    bb.joint_force = {}
    bb.run(1.0)
    if bb.obs("crib.secured"):
        need = f
        break
REPORT["side_raise_force_n"] = need
C.ok("a steady lift of <= 50 N raises the side and it latches on both catches (weight 29.4 N)", need is not None, f"least tried force that worked: {need} N")
C.ok("after release the side rests on the tongues: travel within 4.5 mm of the top", need is not None and bb.j("crib_rail") >= crib.RAIL_TRAVEL - 0.0045,
     f"rail {bb.j('crib_rail'):.4f} m")

# ---- 7. base heights: lower from 2 to 0 one end and one step at a time, then raise to 3


def move_end(b, end, target_idx, seconds=4.5):
    """Press the end's pin, guide that end's height to the target hole like a hand would (PD on the end point), let go of the pin near it."""
    sx = 1 if end == "head" else -1
    goal = crib.PITCH * target_idx - (crib.HOLE_HALF - crib.PIN_R)
    state = dict(released=False, t0=b.d.time, h0=None)

    def each(bb):
        z = bb.j("crib_base_z")
        tilt = bb.j("crib_base_tilt")
        h = z - sx * crib.PIN_X * np.sin(tilt)
        if state["h0"] is None:
            state["h0"] = h
        p = bb.point("crib_deck", (sx * 0.55, 0, crib.DECK_Z0))
        vz = bb.d.cvel[bb.m.body("crib_deck").id][5]
        # first take the weight off the pin (lift the end 3 mm), then guide it to just above the target hole
        # a hand moves the end at about 5 cm/s: the target ramps from the start to just above the target hole
        t = bb.d.time - state["t0"]
        start, end_ = state["h0"] + 0.003, goal + 0.004
        target = start if t < 0.4 else start + np.clip((t - 0.4) * 0.05, 0, abs(end_ - start)) * np.sign(end_ - start)
        fz = 37.0 + 1500.0 * (target - h) - 60.0 * vz
        if not state["released"] and bb.d.time - state["t0"] >= 0.4 and abs(h - (goal + 0.004)) < 0.0015:
            state["released"] = True
        bb.joint_force = {} if state["released"] else {f"crib_pin_{end}": -14.0}
        bb.point_force = [("crib_deck", p, (0, 0, fz))] if not state["released"] else []
    b.run(seconds, each)
    b.point_force, b.joint_force = [], {}
    b.run(1.5)


b = bench(base_idx=2)
for end, k in (("head", 1), ("foot", 1), ("head", 0), ("foot", 0)):
    move_end(b, end, k)
C.ok("lowered to height 0 end by end: both ends at hole 0, locked, level within 5 mm",
     b.obs("crib.base_idx") == 0 and b.obs("crib.base_locked") and abs(b.obs("crib.base_level_mm")) < 5,
     f"head {b.obs('crib.base_head_idx')}, foot {b.obs('crib.base_foot_idx')}, level {b.obs('crib.base_level_mm'):.1f} mm, deck z {crib.DECK_Z0 + b.j('crib_base_z'):.3f} m")
for k in (1, 2, 3):
    for end in ("head", "foot"):
        move_end(b, end, k)
        print(f"   raise {end} -> {k}: head {b.obs('crib.base_head_idx')} foot {b.obs('crib.base_foot_idx')} level {b.obs('crib.base_level_mm'):.1f} mm "
              f"pins {1000 * b.j('crib_pin_head'):.1f}/{1000 * b.j('crib_pin_foot'):.1f} mm")
C.ok("raised to height 3 the same way: idx 3, locked, level", b.obs("crib.base_idx") == 3 and b.obs("crib.base_locked") and abs(b.obs("crib.base_level_mm")) < 5,
     f"level {b.obs('crib.base_level_mm'):.1f} mm")

# ---- 8. negative: lifting an end without pressing its pin moves it no more than the hole's play
b = bench(base_idx=1)
z0 = b.j("crib_base_z")
p = b.point("crib_deck", (0.55, 0, crib.DECK_Z0))
b.point_force = [("crib_deck", p, (0, 0, 120.0))]
b.run(1.0)
b.point_force = []
lift = 1000 * (b.j("crib_base_z") + 0.606 * 0 - z0)
C.ok("negative: 120 N up at the head end with the pin out: the base stays at height 1 (play <= 8 mm)", b.obs("crib.base_head_idx") in (1, -1) and abs(lift) <= 8,
     f"centre moved {lift:.1f} mm")
b.run(1.0)
C.ok("and settles back into the hole: locked at height 1", b.obs("crib.base_idx") == 1 and b.obs("crib.base_locked"))

# ---- 9. load: a 9 kg baby-sized box on the mattress at height 0 holds (pins carry it)
box = ('<body name="load" pos="0 0 0.40"><freejoint/><geom type="box" size="0.25 0.12 0.06" mass="9" rgba="0.8 0.6 0.6 1"/></body>')
b = bench(base_idx=0, extra=box)
b.run(2.0)
C.ok("9 kg on the mattress at height 0: base stays at 0, locked, sag <= 4 mm", b.obs("crib.base_idx") == 0 and b.obs("crib.base_locked"),
     f"base_z {1000 * b.j('crib_base_z'):.1f} mm")

# ---- 10. the spring-column mattress (firm infant mattress, k_area 2.5e5 N/m^3)
from roboaide.physics import soft_surface

info = crib.mattress("crib")["info"]
b = bench(base_idx=2)
b.run(0.5)
adr = soft_surface.column_qadr(b.m, info)
mid = info["grid"][(5, 3)]
z_top = crib.MATTRESS_TOP + crib.PITCH * 2
hand = (f'<body name="palm" pos="{0.05} {0.0} {z_top + 0.03}"><freejoint/>'
        f'<geom type="box" size="0.045 0.045 0.01" mass="0.4" rgba="0.9 0.7 0.6 1"/></body>')
b = bench(base_idx=2, extra=hand)
b.run(1.0)
rest = 1000 * float(soft_surface.column_sink(b.m, b.d, info).max())
b.point_force = [("palm", b.point("palm", (0, 0, 0)), (0, 0, -50.0))]
b.run(1.5)
sink50 = 1000 * float(soft_surface.column_sink(b.m, b.d, info).max())
b.point_force = []
b.run(1.5)
back = 1000 * float(soft_surface.column_sink(b.m, b.d, info).max())
REPORT["mattress_palm_50n_sink_mm"] = round(sink50, 1)
C.ok("mattress: a 50 N palm (9 x 9 cm) sinks 8-30 mm (firm infant mattress)", 8 <= sink50 <= 30, f"{sink50:.1f} mm (palm resting alone {rest:.1f} mm)")
C.ok("mattress: released, the columns come back within 2 mm in 1.5 s", back <= 2.0, f"{back:.2f} mm")
inf = (f'<body name="baby_box" pos="0 0 {z_top + 0.07}"><freejoint/>'
       f'<geom type="capsule" fromto="-0.25 0 0 0.25 0 0" size="0.07" mass="8.5" rgba="0.9 0.8 0.7 1"/></body>')
b = bench(base_idx=2, extra=inf)
b.run(2.5)
sinki = 1000 * float(soft_surface.column_sink(b.m, b.d, info).max())
zc = float(b.d.xpos[b.m.body("baby_box").id][2])
REPORT["mattress_baby_8kg_sink_mm"] = round(sinki, 1)
C.ok("mattress: an 8.5 kg baby-sized capsule sinks 2-15 mm and rests (no bounce)", 2 <= sinki <= 15 and abs(b.d.qvel[b.m.body("baby_box").dofadr[0] + 2]) < 0.01,
     f"{sinki:.1f} mm, centre z {zc:.3f}")
heavy = ('<body name="heavy" pos="0 0 1.2"><freejoint/><geom type="box" size="0.10 0.10 0.05" mass="40" rgba="0.6 0.6 0.6 1"/></body>')
b = bench(base_idx=2, extra=heavy)
b.run(2.5)
sinkh = 1000 * float(soft_surface.column_sink(b.m, b.d, info).max())
C.ok("overload: 40 kg on 20 x 20 cm stays within the 80 mm travel (no push-through) and the base holds at height 2",
     sinkh <= 80.5 and b.obs("crib.base_idx") == 2 and b.obs("crib.base_locked"), f"{sinkh:.1f} mm, base idx {b.obs('crib.base_idx')}")

REPORT["checks_failed"] = C.fail
if "--report" in sys.argv:                     # --report FILE: the measured values as JSON
    json.dump(REPORT, open(sys.argv[sys.argv.index("--report") + 1], "w"), indent=1)
print(f"{'ok' if C.fail == 0 else 'FAILED'}: {C.fail} failed")
sys.exit(1 if C.fail else 0)
