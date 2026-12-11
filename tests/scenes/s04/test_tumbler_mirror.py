"""S04 generated rinse tumbler (tumbler_rinse_celadon) and the recessed mirror cabinet (mirror_cabinet_round_af2, A-final2: one rounded mirror door hinged on its west edge): rest, drop, container
probes (ball test), liquid fill / pour / spill when knocked over, and the cabinet doors under load with a negative case.
Receipts: <temp>/roboaide-tests/scenes/s04/tumbler_mirror.json."""
import json
import math
import os
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from roboaide.physics.asset import Asset
from tests.scenes.s04.devkit import Bench, Placed
from tests.unit.behaviors.rig import Check

C = Check("S04 tumbler and mirror cabinet")
R = {}
TM = Asset("tumbler_rinse_celadon").meta
LQ = TM["liquid"]


def tumbler_bench(pos=(0, 0, 0.002), quat=(1, 0, 0, 0), extra="", specs=()):
    t = Placed("tumbler_rinse_celadon", "cup", fixed=False)
    t.xml = t.a.body_xml(pos=pos, fixed=False, prefix="cup", root_pose={"cup_tumbler": list(pos) + list(quat)})
    sp = [dict(name="cup", type="LiquidContainer", bind=dict(opening="cup/opening"),
               params=dict(radius=LQ["radius"], height=LQ["height"], capacity_l=LQ["capacity_l"]))] + list(specs)
    b = Bench([t], sp, extra_xml=extra)
    return b


# ---- rest and mass
b = tumbler_bench()
R["mass_kg"] = round(float(b.m.body_subtreemass[b.m.body("cup_tumbler").id]), 4)
b.run(0.5)
p0 = b.free_pos("cup_tumbler")
q0 = b.d.xquat[b.m.body("cup_tumbler").id].copy()
b.run(10.0)
dq = Rotation.from_quat(b.d.xquat[b.m.body("cup_tumbler").id], scalar_first=True) * Rotation.from_quat(q0, scalar_first=True).inv()
R["rest_10s_mm"] = round(1000 * float(np.linalg.norm(b.free_pos("cup_tumbler") - p0)), 3)
R["rest_10s_deg"] = round(math.degrees(dq.magnitude()), 3)
C.ok("rest 10 s on the floor: moves <= 5 mm and <= 20 deg", R["rest_10s_mm"] <= 5 and R["rest_10s_deg"] <= 20, (R["rest_10s_mm"], R["rest_10s_deg"]))
C.ok("mass is a real stoneware tumbler's (0.08-0.30 kg; reference 150-220 g)", 0.08 <= R["mass_kg"] <= 0.30, R["mass_kg"])

# ---- drop from 0.4 m tilted: no explosion, comes to rest
b = tumbler_bench(pos=(0, 0, 0.4), quat=tuple(Rotation.from_euler("x", 35, degrees=True).as_quat(scalar_first=True)))
b.run(3.0)
v = float(np.linalg.norm(b.d.qvel[:6]))
R["drop_rest_speed"] = round(v, 5)
R["drop_max_pen_mm"] = round(1000 * b.max_penetration(), 3)
C.ok("dropped from 0.4 m it lands and rests (speed < 1 cm/s, penetration < 3 mm)", v < 0.01 and b.max_penetration() < 0.003, (R["drop_rest_speed"], R["drop_max_pen_mm"]))

# ---- ball test: a 15 mm ball dropped in reaches the bottom; turned over, the ball falls out
ball = '<body name="ball" pos="0 0 0.13"><freejoint/><geom type="sphere" size="0.0075" mass="0.01" rgba="0.8 0.2 0.2 1"/></body>'
b = tumbler_bench(extra=ball)
b.run(1.5)
zb = float(b.free_pos("ball")[2])
R["ball_rest_z_mm"] = round(1000 * zb, 2)
C.ok("ball test: the ball reaches the inside floor (centre <= 12 mm)", zb <= 0.012, R["ball_rest_z_mm"])
b = tumbler_bench(pos=(0, 0, 0.12), quat=(0, 1, 0, 0), extra='<body name="ball" pos="0 0 0.08"><freejoint/><geom type="sphere" size="0.0075" mass="0.01"/></body>')
b.run(1.5)
C.ok("upside down the ball falls out (ball on the floor below)", b.free_pos("ball")[2] < 0.02, f"{1000 * b.free_pos('ball')[2]:.1f} mm")

# ---- liquid: filled from a tap stream, then knocked over it pours / spills
b = tumbler_bench()
lq = b.w.fields["liquid"]
b.run(0.3)
for _ in range(60):
    lq.stream([0.0, 0.0, 0.25], 0.003, 30.0)
    b.run(0.02)
R["filled_l"] = round(b.obs("cup.volume_l"), 4)
C.ok("a stream into the opening fills the tumbler (0.18 L in, capacity %.3f L)" % LQ["capacity_l"], abs(R["filled_l"] - min(0.18, LQ["capacity_l"])) < 0.005, R["filled_l"])
cup = b.m.body("cup_tumbler").id
b.point_force = [("cup_tumbler", (0.0, 0.0, 0.080), (2.5, 0.0, 0.0))]
b.run(0.4)
b.release()
b.run(2.0)
R["after_knock_l"] = round(b.obs("cup.volume_l"), 4)
R["after_knock_tilt_deg"] = round(b.obs("cup.tilt_deg"), 1)
C.ok("negative: knocked over at the rim (2.5 N) it tips and the water pours out onto the floor", R["after_knock_tilt_deg"] > 60 and R["after_knock_l"] < 0.05
     and len(lq.s["patches"]) >= 1, (R["after_knock_tilt_deg"], R["after_knock_l"]))

# ---- mirror cabinet doors: closed at rest, a 1 N touch does not swing them (negative), 8 N at the finger pull opens past 90 deg,
#      the soft-close hinge holds a door where it is left, pushed shut it closes
mc = Asset("mirror_cabinet_round_af2").meta
b = Bench([Placed("mirror_cabinet_round_af2", "mc")], [])
b.run(0.5)
C.ok("door rests shut (< 0.3 deg)", abs(b.jdeg("mc_door")) < 0.3)
pull = mc["frames"]["door_pull"]["pos"]
b.point_force = [("mc_door", pull, (1.0, 0, 0))]
b.run(0.5)
b.release()
R["door_1N_deg"] = round(b.jdeg("mc_door"), 2)
C.ok("negative: a 1 N touch at the pull does not swing the door open (< 2 deg)", R["door_1N_deg"] < 2.0, R["door_1N_deg"])
b.point_force = [("mc_door", pull, (8.0, 0, 0))]
t_end = b.d.time + 2.0
while b.d.time < t_end and b.jdeg("mc_door") < 95:
    b.run(0.02)
b.release()
b.run(0.5)
R["door_open_deg"] = round(b.jdeg("mc_door"), 1)
C.ok("8 N at the finger pull opens the mirror door past 90 deg", R["door_open_deg"] > 90, R["door_open_deg"])
b.setq("mc_door", math.radians(45))
b.run(2.0)
R["door_hold_drift_deg"] = round(abs(b.jdeg("mc_door") - 45), 3)
C.ok("a door left at 45 deg stays (hinge friction, < 1 deg in 2 s)", R["door_hold_drift_deg"] < 1.0, R["door_hold_drift_deg"])
pw = mc["frames"]["door_pull"]["pos"]
t_end = b.d.time + 4.0
while b.d.time < t_end and b.jdeg("mc_door") > 1.0:          # a hand pushing the door face shut (force along its normal)
    a = math.radians(b.jdeg("mc_door"))
    b.point_force = [("mc_door", pw, (-6.0 * math.cos(a), -6.0 * math.sin(a), 0.0))]
    b.run(0.02)
b.release()
b.run(0.3)
R["door_closed_deg"] = round(b.jdeg("mc_door"), 2)
C.ok("pushed back it shuts (< 1.5 deg)", R["door_closed_deg"] < 1.5, R["door_closed_deg"])
# a jar on the glass shelf (a 0.2 kg box standing in) stays while the doors move
sh = mc["frames"]["shelf0"]["pos"]
jar = f'<body name="jar" pos="{sh[0]} 0.1 {sh[2] + 0.031}"><freejoint/><geom type="cylinder" size="0.03 0.03" mass="0.2" friction="0.6 0.01 0.001"/></body>'
b = Bench([Placed("mirror_cabinet_round_af2", "mc")], [], extra_xml=jar)
b.run(1.0)
z0 = b.free_pos("jar")[2]
b.setq("mc_door", math.radians(100))
b.run(1.0)
R["jar_on_shelf_dz_mm"] = round(1000 * (b.free_pos("jar")[2] - z0), 3)
C.ok("a 0.2 kg jar rests on the glass shelf (no sinking, < 0.5 mm)", abs(R["jar_on_shelf_dz_mm"]) < 0.5, R["jar_on_shelf_dz_mm"])

AFFORDANCE = os.path.join(tempfile.gettempdir(), "roboaide-tests", "s04")
os.makedirs(AFFORDANCE, exist_ok=True)
json.dump(dict(R, fails=C.fail), open(os.path.join(AFFORDANCE, "tumbler_mirror.json"), "w"), indent=1, default=str)
C.done()
