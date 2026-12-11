"""S04 shower column sample: thermostatic mixer bar with the 38 °C scald stop (S04ThermoShower), flow/diverter lever, slide holder, hand
shower on the hose chain; published assets shower_column_thermostatic and shower_hand_slim. Affordance tests and deliberate failure
cases. Function spec: thermo dial °C readable, 38 °C safety stop (button to pass), flow on/off + L/s, diverter
hand/overhead, slide holder height with friction, hand shower in holder readable, water_fx streams (hand and overhead), hose chain.
Writes <temp>/roboaide-tests/scenes/s04/column.json."""
import json
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from roboaide.physics.asset import Asset
from tests.scenes.s04.devkit import Bench, Placed
from tests.unit.behaviors.rig import Check

C = Check("S04 shower column: scald stop, diverter, slide holder, hand shower and hose")
R = {}
META = Asset("shower_column_thermostatic").meta
DOCK = META["docked"]
SPEC = [dict(name="shower", type="S04ThermoShower",
             bind=dict(dial="column_dial", button="column_button", lever="column_lever", head="column/head_spray", hand="shower_hand/spray",
                       dock="shower_hand/dock", cradle="column/cradle", dial_range="column_dial"))]
WALL = '<geom name="wall" type="box" pos="-0.05 0 1.2" size="0.05 1.5 1.2" rgba="0.8 0.8 0.8 1"/>'


def bench():
    col = Placed("shower_column_thermostatic", "column")
    hand = Placed("shower_hand_slim", "shower_hand", pos=DOCK["cradle"], fixed=False)
    hand.xml = hand.a.body_xml(pos=DOCK["cradle"], fixed=False, prefix="shower_hand",
                               root_pose={"shower_hand_hand": DOCK["cradle"] + DOCK["quat"]})
    last = max(k for k in META["bodies"] if k.startswith("hose_"))
    prev = f"hose_{int(last[5:]) - 1:02d}"
    hand.contact += f'<exclude body1="column_{last}" body2="shower_hand_hand"/><exclude body1="column_{prev}" body2="shower_hand_hand"/>'
    hand.equality = META["hand_tether"].replace("{P}", "column_")
    b = Bench([col, hand], SPEC, extra_xml=WALL)
    b.run(0.2)
    return b


def hose_speed(b):
    ids = [b.m.body(f"column_{k}").id for k in META["bodies"] if k.startswith("hose_")]
    return float(max(np.linalg.norm(b.d.cvel[i, 3:]) for i in ids))


def dock_dist(b):
    return float(np.linalg.norm(b.frame("shower_hand_hand", (0, 0, 0)) - b.frame("column_holder", DOCK["cradle"])))


# ---- rest: docked hand shower, hanging hose, holder and dial stay put
b = bench()
p0, h0 = b.free_pos("shower_hand_hand"), b.j("column_holder")
b.run(3.0)
R["rest_hand_move_mm"] = round(1000 * float(np.linalg.norm(b.free_pos("shower_hand_hand") - p0)), 2)
R["rest_holder_mm"] = round(1000 * abs(b.j("column_holder") - h0), 3)
R["rest_hose_speed_mps"] = round(hose_speed(b), 5)
C.ok("rest 3 s: hand shower stays in the cradle (< 3 mm), holder < 1 mm, hose still (< 5 mm/s)",
     R["rest_hand_move_mm"] < 3 and R["rest_holder_mm"] < 1 and R["rest_hose_speed_mps"] < 0.005, R)
C.ok("hand shower reads docked; dial starts at 20 C with the stop engaged; water off",
     b.obs("shower.hand_docked") and abs(b.obs("shower.set_c") - 20.0) < 0.3 and b.obs("shower.stop_engaged") and not b.obs("shower.water_on"))
C.ok("no penetration over 3 mm at rest", b.max_penetration() < 0.003, f"{1000 * b.max_penetration():.2f} mm")

# ---- scald guard: turning hotter without the button stops at 38 C (negative), with the button held it passes
b.joint_force = {"column_dial": 0.15}
b.run(1.5)
b.release()
b.run(0.5)
R["no_button_c"] = round(b.obs("shower.set_c"), 2)
C.ok("negative: 0.15 N m (a firm twist) on the dial without the button stops it at the 38 C stop", 37.5 <= R["no_button_c"] <= 38.3 and b.obs("shower.stop_engaged"),
     f"{R['no_button_c']} C")
BTN = ("column_button", (0.065, 0.200, 1.0))
b.point_force = [(BTN[0], BTN[1], (0, -8.0, 0))]
b.joint_force = {"column_dial": 0.15}
t_end = b.d.time + 2.0
while b.d.time < t_end and b.obs("shower.set_c") < 42.0:
    b.run(0.02)
b.release()
b.joint_force = {}
b.run(0.8)
R["override_c"] = round(b.obs("shower.set_c"), 2)
C.ok("with the red button held (8 N) the dial turns past 38 C; let go it stays (thermostat friction)",
     R["override_c"] > 40.0 and b.obs("shower.past_stop") and b.obs("shower.override_count") == 1, f"{R['override_c']} C")
b.joint_force = {"column_dial": -0.15}
t_end = b.d.time + 2.0
while b.d.time < t_end and b.obs("shower.set_c") > 36.0:
    b.run(0.02)
b.release()
b.run(0.5)
b.joint_force = {"column_dial": 0.15}
b.run(1.5)
b.release()
b.run(0.3)
R["reengaged_c"] = round(b.obs("shower.set_c"), 2)
C.ok("turned back below 38 C the stop re-engages: hotter again without the button stops at 38 C", 37.5 <= R["reengaged_c"] <= 38.3, f"{R['reengaged_c']} C")

# ---- lever: down = hand shower, up = rain head; flows, jets, temperature; holds where left
b.joint_force = {"column_lever": 0.6}
b.run(0.8)
b.release()
b.run(0.5)
s = [x for x in b.w.fields["liquid"].shapes() if x["shape"] == "jet"]
R["hand_flow_lps"], R["hand_jet"] = round(b.obs("shower.flow_lps"), 4), s
C.ok("lever down: hand shower runs 0.15 L/s at the set 38 C, one spray jet from the hand shower",
     b.obs("shower.outlet") == "hand" and abs(b.obs("shower.flow_lps") - 0.15) < 0.005 and abs(b.obs("shower.water_c") - 38) < 0.5
     and len(s) == 1 and s[0]["pattern"] == "spray", R["hand_flow_lps"])
wet = len(b.w.fields["liquid"].s["patches"])
C.ok("its water lands on the floor (a wet patch)", wet >= 1 and b.obs("shower.landed") == "", f"{wet} patches")
b.joint_force = {"column_lever": -0.6}
b.run(1.2)
b.release()
b.run(0.5)
s = [x for x in b.w.fields["liquid"].shapes() if x["shape"] == "jet"]
R["head_flow_lps"] = round(b.obs("shower.flow_lps"), 4)
C.ok("lever up: the rain head runs 0.20 L/s as a bundle jet; the hand shower stops", b.obs("shower.outlet") == "overhead"
     and abs(b.obs("shower.flow_lps") - 0.20) < 0.005 and len(s) == 1 and s[0]["pattern"] == "bundle", R["head_flow_lps"])
b.setq("column_lever", math.radians(30.0))
b.run(2.0)
R["lever_hold_drift_deg"] = round(abs(b.jdeg("column_lever") - 30.0), 3)
C.ok("lever left half way stays (< 0.5 deg in 2 s) and gives part flow", R["lever_hold_drift_deg"] < 0.5 and 0.04 < b.obs("shower.flow_lps") < 0.08,
     f"{R['lever_hold_drift_deg']} deg, {b.obs('shower.flow_lps'):.3f} L/s")
b.setq("column_lever", 0.0)
b.run(0.3)
C.ok("lever back to off: no water, no jets", not b.obs("shower.water_on") and not [x for x in b.w.fields["liquid"].shapes() if x["shape"] == "jet"])

# ---- slide holder: a 3 N push does not move it (negative), 18 N lowers it to seated height, it holds there with the hand shower
b = bench()
HG = ("column_holder", (0.0665, 0.0, 1.40))
b.point_force = [(HG[0], HG[1], (0, 0, -3.0))]
b.run(1.0)
b.release()
R["holder_3N_mm"] = round(1000 * abs(b.j("column_holder")), 3)
C.ok("negative: a 3 N push down on the loaded holder does not move it (< 1 mm)", R["holder_3N_mm"] < 1.0, f"{R['holder_3N_mm']} mm")
b.point_force = [(HG[0], HG[1], (0, 0, -18.0))]
t_end = b.d.time + 3.0
while b.d.time < t_end and b.j("column_holder") > -0.20:
    b.run(0.02)
b.release()
b.run(0.5)
z1 = b.j("column_holder")
b.run(2.0)
R["holder_lowered_m"] = round(1.40 + z1, 3)
R["holder_hold_drift_mm"] = round(1000 * abs(b.j("column_holder") - z1), 3)
C.ok("18 N down lowers the holder to seated reach (<= 1.22 m) and it holds there (< 1 mm in 2 s)", R["holder_lowered_m"] <= 1.22 and R["holder_hold_drift_mm"] < 1.0,
     f"{R['holder_lowered_m']} m, drift {R['holder_hold_drift_mm']} mm")
R["dock_after_move_mm"] = round(1000 * dock_dist(b), 2)
C.ok("the hand shower rode down in the cradle and still reads docked", b.obs("shower.hand_docked"), f"{R['dock_after_move_mm']} mm")

# ---- taking the hand shower out of the holder: lift along the cradle axis; the hose keeps it tethered
U = np.array(META["frames"]["cradle"]["axis"])
z0 = b.free_pos("shower_hand_hand")[2]
b.point_force = [("shower_hand_hand", (0.0, 0.0, -0.03), tuple(U * 12.0))]      # lifts the hand shower and the hose hanging from it
t_end = b.d.time + 2.0
while b.d.time < t_end and b.free_pos("shower_hand_hand")[2] < z0 + 0.15:
    b.run(0.02)
b.point_force = [("shower_hand_hand", (0.0, 0.0, -0.03), (5.0, 0.0, 2.9))]       # carried forward, its weight held
b.run(0.7)
b.release()
b.run(0.1)
R["out_dist_m"] = round(dock_dist(b), 3)
C.ok("lifted out, the hand shower reads not docked", not b.obs("shower.hand_docked"), f"{R['out_dist_m']} m from the cradle")
b.run(3.0)
end = b.frame("column_" + max(k for k in META["bodies"] if k.startswith("hose_")), META["docked"]["port"])
port = b.frame("shower_hand_hand", (0.0, 0.0, -0.105))
R["tether_gap_mm"] = round(1000 * float(np.linalg.norm(end - port)), 2)
R["hand_z_after_drop_m"] = round(float(b.free_pos("shower_hand_hand")[2]), 3)
C.ok("let go, it hangs on the hose: tether holds (gap < 3 mm), the hand shower stays off the floor", R["tether_gap_mm"] < 3.0 and R["hand_z_after_drop_m"] > 0.25,
     f"gap {R['tether_gap_mm']} mm, z {R['hand_z_after_drop_m']} m")
C.ok("the hose chain stays bounded (no link faster than 2 m/s after the drop settles)", hose_speed(b) < 2.0, f"{hose_speed(b):.3f} m/s")
b.setq("column_lever", math.radians(60.0))
b.run(0.5)
C.ok("hand shower out and lever down: it sprays from where it hangs (water lands on the floor)", b.obs("shower.outlet") == "hand" and b.obs("shower.water_on"))
C.ok("no penetration over 3 mm in the hand shower tests", b.max_penetration() < 0.003, f"{1000 * b.max_penetration():.2f} mm")

AFFORDANCE = os.path.join(tempfile.gettempdir(), "roboaide-tests", "s04")
os.makedirs(AFFORDANCE, exist_ok=True)
json.dump(dict(R, fails=C.fail), open(os.path.join(AFFORDANCE, "column.json"), "w"), indent=1, default=str)
C.done()
