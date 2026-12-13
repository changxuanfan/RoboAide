"""S06 zone furniture: affordance tests of the published pieces (function spec items glider.glide / glide_lock, ottoman.glide,
feeding_cabinet drawers + doors, wardrobe doors + drawers, changing pad and play mat sink, play gym and rug at rest)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.s06.devices import dresser, glider, play_mat
from benchmark.s06.devices.common import published
from tests.scenes.s06.devkit import Bench
from tests.unit.behaviors.rig import Check

C = Check("S06 zone furniture")


def obj(name, p, pos=(0, 0, 0), yaw=0.0, fixed=False, extra=""):
    w, a, c = published(name, p, pos, yaw, fixed)
    return Bench(w + extra, [], {}, asset=a, contact=c)


def box_load(name, pos, half, mass):
    return (f'<body name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}"><freejoint/><geom type="box" size="{half[0]} {half[1]} {half[2]}" '
            f'mass="{mass}" rgba="0.8 0.7 0.6 1" friction="0.8 0.005 0.0001" condim="4"/></body>')


def pull_joint(b, joint, force, seconds):
    b.joint_force = {joint: force}
    b.run(seconds)
    b.joint_force = {}
    return b.j(joint)


# ---- 1. nursing glider: glides under a push, centres when let go, the lock holds it
specs, frames = glider.bindings("gl")
w, a, c = glider.parts("gl")
b = Bench(w, specs, frames, asset=a, contact=c, equality=glider.equality("gl"))
b.run(1.0)
C.ok("glider at rest: glide centred within 3 mm, unlocked", abs(b.j("gl_glide")) < 0.003 and not b.obs("gl.locked"), f"{1000 * b.j('gl_glide'):.1f} mm")
x = pull_joint(b, "gl_glide", 25.0, 1.5)
C.ok("a 25 N push glides the seat 30-60 mm", 0.03 <= x <= 0.061, f"{1000 * x:.1f} mm")
b.run(2.0)
C.ok("let go, it glides back to within 5 mm of the centre", abs(b.j("gl_glide")) < 0.005, f"{1000 * b.j('gl_glide'):.1f} mm")
b.turn("gl_lock", math.radians(40.0), "gl_lock_lever", gain=2.0, tmax=0.6, seconds=1.5)    # 5 N on the knob
b.run(0.5)
C.ok("lock lever pushed down stays at its locked stop, locked reads true", b.obs("gl.locked") and math.degrees(b.j("gl_lock")) > 30,
     f"lever {math.degrees(b.j('gl_lock')):.1f} deg")
x = pull_joint(b, "gl_glide", 25.0, 1.0)
C.ok("locked: the same 25 N push moves the seat under 3 mm", abs(x) < 0.003, f"{1000 * x:.2f} mm")
b.turn("gl_lock", 0.0, "gl_lock_lever", gain=2.0, tmax=0.6, seconds=1.5)
b.run(0.5)
x = pull_joint(b, "gl_glide", 25.0, 1.5)
C.ok("unlocked again: it glides", not b.obs("gl.locked") and x > 0.03, f"{1000 * x:.1f} mm")
# a 70 kg sitter (a block on the cushion columns) sinks the cushion 10-50 mm, the glider stays upright on its runners
b2 = Bench(w + box_load("sitter", (0.0, 0.0, 0.55), (0.18, 0.18, 0.08), 70.0), specs, frames, asset=a, contact=c, equality=glider.equality("gl"))
b2.run(2.5)
z = b2.d.xpos[b2.m.body("sitter").id][2] - 0.08
tilt = math.degrees(math.acos(min(1.0, b2.d.xmat[b2.m.body("gl_base").id][8])))
C.ok("70 kg on the seat: cushion sinks 10-50 mm, base tilt < 1 deg", 0.40 <= z <= 0.44 and tilt < 1.0, f"seat {1000 * (0.45 - z):.1f} mm, tilt {tilt:.2f} deg")

# ---- 2. ottoman glides
b = obj("glider_ottoman", "ot")
b.run(0.5)
x = pull_joint(b, "ot_glide", 10.0, 1.0)
C.ok("ottoman top glides 20-50 mm under 10 N", 0.02 <= x <= 0.051, f"{1000 * x:.1f} mm")

# ---- 3. feeding cabinet and wardrobe: every drawer and door opens to its stop and closes
for name, p, joints in (("feeding_cabinet", "fc", [("drawer_low", 0.34), ("drawer_high", 0.34), ("door_l", 105), ("door_r", 105)]),
                        ("wardrobe_oak", "wr", [("drawer_l", 0.40), ("drawer_r", 0.40), ("door_l", 110), ("door_r", 110)])):
    b = obj(name, p, fixed=True)
    b.run(0.3)
    for j, stop in joints:
        jn = f"{p}_{j}"
        hinge = stop > 1
        f = 3.0 if hinge else 30.0
        x = pull_joint(b, jn, f, 2.5)
        v = math.degrees(x) if hinge else x
        C.ok(f"{name} {j} opens to its stop", abs(v - stop) <= (3.0 if hinge else 0.006), f"{v:.3f}")
        x = pull_joint(b, jn, -f, 3.0)
        v = math.degrees(x) if hinge else x
        C.ok(f"{name} {j} pushed shut", abs(v) <= (1.0 if hinge else 0.003), f"{v:.4f}")

# ---- 4. changing pad and play mat: an 8.5 kg infant (a block) sinks a few mm and stays between the pad edges
w, a, c = dresser.parts("dr")
b = Bench(w + box_load("baby", (-0.205, 0.0, 0.96), (0.30, 0.10, 0.05), 8.5), *dresser.bindings("dr"), asset=a, contact=c)
b.run(2.0)
sink = 0.90 - (b.d.xpos[b.m.body("baby").id][2] - 0.05)
C.ok("changing pad: 8.5 kg infant sinks 1-15 mm", 0.001 <= sink <= 0.015, f"{1000 * sink:.1f} mm")
w, a, c = play_mat.parts("pm")
b = Bench(w + box_load("sitter", (0.0, 0.0, 0.10), (0.20, 0.20, 0.06), 60.0), [], {}, asset=a, contact=c)
b.run(2.0)
sink = 0.020 - (b.d.xpos[b.m.body("sitter").id][2] - 0.06)
C.ok("play mat: a 60 kg sitter sinks 3-14 mm (20 mm quilt)", 0.003 <= sink <= 0.0145, f"{1000 * sink:.1f} mm")

# ---- 5. rest: gym, rug, toy shelf, peg rail stand still (2 s)
for name in ("play_gym", "play_rug", "toy_shelf"):
    b = obj(name, name)
    b.run(0.2)
    p0 = b.d.xpos[1:].copy()
    b.run(2.0)
    mv = float(np.abs(b.d.xpos[1:] - p0).max())
    C.ok(f"{name} at rest: moves < 1 mm in 2 s", mv < 0.001, f"{1000 * mv:.2f} mm")
# ---- 6. curtains: a hand on the leading panel draws the whole drape (slides coupled), friction keeps it where it is left
from benchmark.s06.devices import curtain

w, a, c = curtain.parts("cs", asset="curtain_south")
b = Bench(w, [], {}, asset=a, contact=c, equality=curtain.equality("cs", asset="curtain_south"))
b.run(0.3)
C.ok("curtain at rest: gathered (slides at 0)", all(abs(b.j(f"cs_a_slide{k}")) < 0.005 for k in (1, 2)), f"{b.j('cs_a_slide1'):.3f}")
x = pull_joint(b, "cs_a_slide1", 4.0, 4.0)   # 4 N against about 2.6 N of runner friction (the curtain band): about 0.25 m/s
s2 = b.j("cs_a_slide2")
C.ok("a 4 N pull draws drape a to its stop, the panels spread evenly (slide2 = slide1 within 1 cm)", x > 0.55 and abs(s2 - x) < 0.01,
     f"slide1 {x:.3f} m, slide2 {s2:.3f} m")
b.run(1.0)
C.ok("let go, the drape stays drawn (friction)", b.j("cs_a_slide1") > 0.54, f"{b.j('cs_a_slide1'):.3f} m")
x = pull_joint(b, "cs_a_slide1", -4.0, 4.0)
C.ok("pushed back, it gathers again", abs(x) < 0.01, f"{x:.3f} m")
C.done()
