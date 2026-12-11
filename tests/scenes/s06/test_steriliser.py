"""S06 steriliser prototype (task cards load-steriliser, dry-the-bottles, dropped-dummy; function spec steriliser.lid_hinge,
start_button, cycle_state, water_level, basket_slots)."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.s06.devices import steriliser as st
from benchmark.s06.devices.common import ring
from tests.scenes.s06.devkit import Bench
from tests.unit.behaviors.rig import Check

C = Check("S06 steriliser prototype")


def part_xml(name, x, y, z):
    """A bottle body stand-in, mouth down: an open tube (r 30 mm, 0.15 m) that goes over a rack peg."""
    return (f'<body name="{name}" pos="{x} {y} {z}" quat="0 1 0 0"><freejoint/>'
            f'<inertial pos="0 0 0.06" mass="0.045" diaginertia="4e-5 4e-5 2e-5"/>'
            + ring(f"{name}_wall", (0, 0), 0.016, 0.002, 0.0, 0.12, n=10, rgba="0.9 0.9 0.95 0.6") + "</body>")


def bench(cycle_s=360.0, extra=""):
    specs, frames = st.bindings("ster", cycle_s=cycle_s)
    w, a, c = st.parts("ster")
    b = Bench(w + extra, specs, frames, asset=a, contact=c)
    b.run(0.5)
    return b


def press(b):
    b.joint_force = {"ster_button": 3.0}
    b.run(0.25)
    b.joint_force = {}
    b.run(0.25)


def hood(b, open_):
    """A hand turns the hood (an outside torque about the hinge axis on the hood alone, eased off near the end of travel)."""
    axis = b.d.xmat[b.m.body("ster_hood_body").id].reshape(3, 3) @ (-1.0, 0.0, 0.0)
    tgt = math.radians(95.0 if open_ else 0.0)

    def each(bb):
        err = tgt - bb.j("ster_hood")
        tau = max(-1.0, min(1.0, 3.0 * err)) - 0.2 * bb.d.qvel[bb.m.jnt_dofadr[bb.m.joint("ster_hood").id]]
        bb.body_torque = [("ster_hood_body", axis * tau)] if abs(err) > math.radians(3) else []
    b.run(1.5, each)
    b.body_torque = []
    b.run(0.5)


b = bench()
C.ok("starts shut, empty, idle", b.obs("ster.hood_shut") and not b.obs("ster.water_ok") and not b.obs("ster.running"))
press(b)
C.ok("press with an empty reservoir: refused, says no_water", not b.obs("ster.running") and b.obs("ster.refused") == "no_water")
hood(b, True)
C.ok("hood opens to its stay and holds open (90-96 deg)", 90 <= math.degrees(b.j("ster_hood")) <= 96 and not b.obs("ster.hood_shut"),
     f"{math.degrees(b.j('ster_hood')):.1f} deg")
b.run(2.0)
C.ok("open hood stays open for 2 s (rests on its stop)", 90 <= math.degrees(b.j("ster_hood")) <= 96, f"{math.degrees(b.j('ster_hood')):.1f} deg")
b.w.command("ster_reservoir", "fill", liters=0.09, temp_c=20.0)
b.run(0.2)
C.ok("water to the 90 ml line reads water_ok", b.obs("ster.water_ok"), f"{b.w.behaviors['ster_reservoir'].s['volume_l']:.3f} L")
press(b)
C.ok("press with the hood open: refused, says hood_open", not b.obs("ster.running") and b.obs("ster.refused") == "hood_open")
hood(b, False)
C.ok("hood shuts and reads shut", b.obs("ster.hood_shut"), f"{math.degrees(b.j('ster_hood')):.2f} deg")
C.ok("opening and shutting the hood by hand spills no water (base stays level)", abs(b.w.behaviors["ster_reservoir"].s["volume_l"] - 0.09) < 0.001,
     f"{b.w.behaviors['ster_reservoir'].s['volume_l']:.4f} L")
press(b)
C.ok("press with hood shut and water: cycle runs, indicator on", b.obs("ster.running") and b.obs("ster.started_count") == 1)
press(b)
C.ok("a second press while running changes nothing (refused: running)", b.obs("ster.running") and b.obs("ster.started_count") == 1 and b.obs("ster.refused") == "running")
hood(b, True)
C.ok("opening the hood aborts the cycle", not b.obs("ster.running") and not b.obs("ster.done"))
hood(b, False)
press(b)
print("   restart:", b.obs("ster.running"), b.obs("ster.refused"), b.obs("ster.hood_shut"), b.obs("ster.water_ok"), round(math.degrees(b.j("ster_hood")), 2))
b.run(359.0)
C.ok("restarted: still running at 359 s", b.obs("ster.running"), f"remaining {b.obs('ster.remaining_s'):.1f} s")
b.run(2.0)
C.ok("after 360 s: done, not running", b.obs("ster.done") and not b.obs("ster.running"))
hood(b, True)
C.ok("opening after the cycle clears done", not b.obs("ster.done"))

# ---- battery powered: a mains power cut does not stop it
b = bench()
b.w.command("ster_reservoir", "fill", liters=0.09, temp_c=20.0)
b.w.fields["power"].set_on("mains", False)
b.run(0.2)
press(b)
C.ok("battery powered: with the mains off a press still starts it (no no_power refusal)", b.obs("ster.running") and b.obs("ster.refused") != "no_power",
     b.obs("ster.refused"))

# ---- basket: bottle bodies mouth-down over the pegs stay on their pegs with the hood shut over them
pegs = st.PEGS[:2]
z = st.BASE_H + st.RES_DEPTH + 0.13
extra = "".join(part_xml(f"part{i}", x + 0.006, y - 0.004, z) for i, (x, y) in enumerate(pegs))
b = bench(extra=extra)
b.run(2.0)
ok, info = True, []
for i, (x, y) in enumerate(pegs):
    p = b.d.xpos[b.m.body(f"part{i}").id]
    d = math.hypot(p[0] - x, p[1] - y)
    info.append(f"{1000 * d:.1f} mm")
    ok = ok and d < 0.012
C.ok("two bottle bodies dropped mouth-down 7 mm off the pegs settle over them (centre within 12 mm of the peg)", ok, ", ".join(info))
hood(b, False)
C.ok("hood shuts over them (no part in the way)", b.obs("ster.hood_shut"), f"{math.degrees(b.j('ster_hood')):.2f} deg")

print(f"{'ok' if C.fail == 0 else 'FAILED'}: {C.fail} failed")
sys.exit(1 if C.fail else 0)
