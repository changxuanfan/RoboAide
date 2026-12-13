"""S06 changing dresser (published asset + pad columns): loaded drawers and the bottom drawer's child latch (task cards restock-changing-station,
changing-assist, drawer-latch, fold-onesies; function spec changing_dresser.drawer_*_slide, child_latch)."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.s06.devices import dresser as dr
from tests.scenes.s06.devkit import Bench
from tests.unit.behaviors.rig import Check

C = Check("S06 changing dresser")


def load_xml():
    """Contents: three boxes (0.3-0.6 kg: diaper packs, folded clothes) in each drawer, on its 15 mm bottom."""
    out = []
    for name, (z0, _) in dr.DRAWERS.items():
        for i, (x, y, hx, hy, hz, m) in enumerate(((-0.3, -0.05, 0.12, 0.09, 0.05, 0.6), (0.05, 0.0, 0.10, 0.08, 0.03, 0.3),
                                                   (0.33, 0.08, 0.09, 0.09, 0.04, 0.45))):
            out.append(f'<body name="{name}_item{i}" pos="{x} {y} {z0 + dr.DRAWER_FLOOR + hz + 0.002}"><freejoint/>'
                       f'<geom type="box" size="{hx} {hy} {hz}" mass="{m}" rgba="0.7 0.75 0.8 1" friction="0.5 0.005 0.0001" condim="4"/></body>')
    return "".join(out)


def bench(load=True):
    specs, frames = dr.bindings("dr")
    w, a, c = dr.parts("dr")
    b = Bench(w + (load_xml() if load else ""), specs, frames, asset=a, contact=c)
    b.run(1.0)
    return b


def item_offsets(b, name):
    """Item positions relative to their drawer (for 'contents ride along')."""
    yd = b.j(f"dr_drawer_{name}")
    return [b.d.xpos[b.m.body(f"{name}_item{i}").id][1] + yd for i in range(3)]


b = bench()
C.ok("closed at rest, latched", all(b.obs(f"dr.{k}_closed") for k in ("top", "mid", "bottom")) and b.obs("dr.latched"))

# ---- breakaway: the least steady pull that opens the loaded top drawer
need = None
for f in (2.0, 3.0, 4.0, 6.0, 8.0):
    bb = bench()
    bb.joint_force = {"dr_drawer_top": f}
    bb.run(2.0)
    if bb.j("dr_drawer_top") > 0.05:
        need = f
        break
C.ok("a loaded drawer opens with a steady pull of 3-8 N (ball-bearing runners)", need is not None and 3.0 <= need <= 8.0, f"{need} N")

# ---- full travel under load, contents ride along, stop holds
def pull(b, joint, speed, fmax, seconds):
    """A hand pulling a handle at a steady speed (force capped at fmax), as people open drawers (about 0.2-0.4 m/s). The hand is stiff
    (400 N per m/s of speed error), so it keeps close to the speed against the runners' dry friction (6.8 N on this asset)."""
    dof = b.m.jnt_dofadr[b.m.joint(joint).id]

    def each(bb):
        v = bb.d.qvel[dof]
        bb.joint_force = {joint: max(-fmax, min(fmax, 400.0 * (speed - v)))}
    b.run(seconds, each)
    b.joint_force = {}


for name in ("top", "mid"):
    y0 = item_offsets(b, name)
    pull(b, f"dr_drawer_{name}", 0.3, 20.0, 2.0)
    b.run(0.5)
    y1 = item_offsets(b, name)
    shift = max(abs(a - c) for a, c in zip(y0, y1))
    C.ok(f"{name} drawer pulled at 0.3 m/s (<= 20 N) opens to its stop (0.415-0.425 m) with contents moved <= 10 mm in it",
         0.415 <= b.j(f"dr_drawer_{name}") <= 0.425 and shift <= 0.010, f"open {b.j(f'dr_drawer_{name}'):.3f} m, contents shift {1000 * shift:.1f} mm")
    b.joint_force = {f"dr_drawer_{name}": -15.0}
    b.run(2.5)
    b.joint_force = {}
    b.run(0.5)
    C.ok(f"{name} drawer pushed shut at 15 N reads closed", b.obs(f"dr.{name}_closed"), f"{1000 * b.j(f'dr_drawer_{name}'):.1f} mm")

# ---- child latch: blocked after a small opening
b.joint_force = {"dr_drawer_bottom": 30.0}
b.run(1.5)
blocked = b.j("dr_drawer_bottom")
b.joint_force = {}
b.run(0.3)
C.ok("child latch: a 30 N pull opens the bottom drawer only 1-3 cm", 0.01 <= blocked <= 0.03, f"{1000 * blocked:.1f} mm")
# as one does: ease the drawer back a little (a push above the runners' 6.8 N friction, so the strike leaves the hook), press the tab
# (lift the hook: 0.1 N·m, 2.8 N at the hook's grip, inside the safety-catch band 2-30 N), then pull while holding it
b.joint_force = {"dr_drawer_bottom": -10.0}
b.run(0.3)
b.joint_force = {"dr_latch": 0.1}
b.run(0.3)
b.joint_force = {"dr_latch": 0.1, "dr_drawer_bottom": 15.0}
b.run(0.6)
b.joint_force = {"dr_drawer_bottom": 15.0}
b.run(2.0)
b.joint_force = {}
b.run(0.5)
C.ok("tab pressed (0.1 N·m on the hook) and pulled: opens to the stop; latched reads false",
     b.j("dr_drawer_bottom") >= 0.40 and not b.obs("dr.latched"), f"open {b.j('dr_drawer_bottom'):.3f} m")
C.ok("released, the hook hangs again", abs(math.degrees(b.j("dr_latch"))) < 8, f"{math.degrees(b.j('dr_latch')):.1f} deg")
b.joint_force = {"dr_drawer_bottom": -15.0}
b.run(3.0)
b.joint_force = {}
b.run(0.5)
C.ok("pushed shut: the strike lifts the hook and it drops behind it again: latched", b.obs("dr.latched"),
     f"{1000 * b.j('dr_drawer_bottom'):.1f} mm, hook {math.degrees(b.j('dr_latch')):.1f} deg")
b.joint_force = {"dr_drawer_bottom": 30.0}
b.run(1.5)
C.ok("and holds again against a 30 N pull", b.j("dr_drawer_bottom") <= 0.03, f"{1000 * b.j('dr_drawer_bottom'):.1f} mm")

print(f"{'ok' if C.fail == 0 else 'FAILED'}: {C.fail} failed")
sys.exit(1 if C.fail else 0)
