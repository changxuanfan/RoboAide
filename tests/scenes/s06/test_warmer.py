"""S06 bottle warmer, published asset (task cards warm-a-bottle, warmer-left-on, power-cut-reset; function spec bottle_warmer.chamber,
dial_detents, ready_ring, power_state; bottle_a.content_temperature)."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.s06.devices import warmer
from benchmark.s06.devices.common import ring
from tests.scenes.s06.devkit import Bench
from tests.unit.behaviors.rig import Check

C = Check("S06 bottle-warmer prototype")
BOTTLE_R, BOTTLE_H = 0.030, 0.150


def bottle_xml(name, pos):
    """A 150 ml feeding bottle stand-in: thin walls, a base, an opening frame at the top (filled through the liquid field)."""
    return (f'<body name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}"><freejoint/>'
            f'<inertial pos="0 0 0.05" mass="0.06" diaginertia="5e-5 5e-5 3e-5"/>'
            f'<geom type="cylinder" pos="0 0 0.002" size="{BOTTLE_R} 0.002" rgba="0.9 0.9 0.95 1"/>'
            + ring(f"{name}_wall", (0, 0), BOTTLE_R - 0.002, 0.002, 0.0, BOTTLE_H, n=10, rgba="0.9 0.9 0.95 0.6") + "</body>")


def bench(with_bottle=True, temp=5.0):
    specs, frames = warmer.bindings("warmer")
    extra = ""
    if with_bottle:
        extra = bottle_xml("bottle", (0, 0, warmer.FLOOR_Z + 0.001))
        frames["bottle_opening"] = dict(body="bottle", pos=(0, 0, BOTTLE_H))
        specs = specs + [dict(name="bottle", type="LiquidContainer", bind=dict(opening="bottle_opening"),
                              params=dict(radius=BOTTLE_R - 0.002, height=BOTTLE_H, capacity_l=0.26, volume_l=0.15, temp_c=temp))]
    w, a, c = warmer.parts("warmer")
    b = Bench(w + extra, specs, frames, asset=a, contact=c)
    b.run(0.2)
    return b


def set_mode(b, idx):
    """Turn the dial like fingers would: a torque towards the stop, then let the detent spring settle it."""
    tgt = math.radians(warmer.STOPS_DEG[idx])
    b.joint_force = {"warmer_dial": 0.08 if tgt > b.j("warmer_dial") else -0.08}
    def each(bb):
        if abs(bb.j("warmer_dial") - tgt) < math.radians(12):
            bb.joint_force = {}
    b.run(0.6, each)
    b.joint_force = {}
    b.run(0.4)


# ---- dial detents
b = bench()
C.ok("dial starts at off, ring off, heater off", b.obs("warmer_dial.label") == "off" and b.obs("warmer.ring") == "off" and not b.obs("warmer.heat_on"))
set_mode(b, 1)
C.ok("turning the dial clicks into 'warm' and stays there", b.obs("warmer_dial.label") == "warm" and b.obs("warmer_dial.settled"),
     f"{math.degrees(b.j('warmer_dial')):.1f} deg")
C.ok("a bottle in the chamber is seen and heated (ring amber)", b.obs("warmer.occupied") and b.obs("warmer.heat_on") and b.obs("warmer.ring") == "amber")

# ---- heating to ready
t0 = b.d.time
ready_t = None
for _ in range(60):
    b.run(10.0)
    if b.obs("warmer.ready"):
        ready_t = b.d.time - t0
        break
temp = b.w.behaviors["bottle"].s["temp_c"]
C.ok("150 ml from 5 C reaches ready (36.5-37.5 C) in 2-6 minutes (design: typical warmers 3-6 min)",
     ready_t is not None and 120 <= ready_t <= 360 and 36.5 <= temp <= 37.5, f"ready after {ready_t} s at {temp:.2f} C")
C.ok("ready ring is green", b.obs("warmer.ring") == "green")
tmax = temp
for _ in range(12):
    b.run(10.0)
    tmax = max(tmax, b.w.behaviors["bottle"].s["temp_c"])
C.ok("thermostat holds: 2 more minutes stay at or below 38 C and ready", tmax <= 38.0 and b.obs("warmer.ready"), f"max {tmax:.2f} C")

# ---- taking the bottle out: ring turns amber/empty; heater off when switched off
b.w.behaviors["bottle"]  # (removal is a robot action; here the bottle is lifted out by a teleport of its free joint)
adr = b.m.jnt_qposadr[b.m.body("bottle").jntadr[0]]
b.d.qpos[adr:adr + 3] = (0.3, 0.0, 0.0)
b.run(1.0)
C.ok("bottle lifted out: chamber reads empty, not ready", not b.obs("warmer.occupied") and not b.obs("warmer.ready"))
b.run(20.0)
C.ok("left on empty: on_empty_s counts (warmer-left-on is readable)", b.obs("warmer.on_empty_s") >= 15.0, f"{b.obs('warmer.on_empty_s'):.1f} s")
set_mode(b, 0)
C.ok("dial back to off: heater off, ring off, empty timer reset", not b.obs("warmer.heat_on") and b.obs("warmer.ring") == "off" and b.obs("warmer.on_empty_s") == 0)

# ---- battery powered (no cords or plugs): a mains power cut does not stop it heating in 'warm'
b = bench()
b.w.fields["power"].set_on("mains", False)
t_start = b.w.behaviors["bottle"].s["temp_c"]
set_mode(b, 1)
b.run(60.0)
temp = b.w.behaviors["bottle"].s["temp_c"]
C.ok("battery powered: mains off, dial at warm: it heats and the bottle warms (+1 C in 60 s)", b.obs("warmer.heat_on") and temp > t_start + 1.0,
     f"{temp:.2f} C")

# ---- negative: a bottle beside the warmer (not in the chamber) is not heated
b = bench(with_bottle=False)
specs, frames = warmer.bindings("warmer")
frames["bottle_opening"] = dict(body="bottle", pos=(0, 0, BOTTLE_H))
specs = specs + [dict(name="bottle", type="LiquidContainer", bind=dict(opening="bottle_opening"),
                      params=dict(radius=BOTTLE_R - 0.002, height=BOTTLE_H, capacity_l=0.26, volume_l=0.15, temp_c=5.0))]
w, a, c = warmer.parts("warmer")
b = Bench(w + bottle_xml("bottle", (0.2, 0, 0.001)), specs, frames, asset=a, contact=c)
set_mode(b, 1)
b.run(120.0)
C.ok("negative: a bottle standing next to the warmer does not warm (beyond the room drift)", b.w.behaviors["bottle"].s["temp_c"] < 10.0,
     f"{b.w.behaviors['bottle'].s['temp_c']:.2f} C after 120 s")

print(f"{'ok' if C.fail == 0 else 'FAILED'}: {C.fail} failed")
sys.exit(1 if C.fail else 0)
