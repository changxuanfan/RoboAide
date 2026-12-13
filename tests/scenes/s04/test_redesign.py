"""S04 redesign mechanisms on small benches: each published object alone on a floor with
its behaviours, driven by forces at its named frames like a hand would, with a negative test where one makes sense.

  mirror_cabinet_round_af2 pill drawer: shut at rest, a 0.3 N touch does not move it (negative), 7 N at the lip pulls it out > 60 mm (drawer start force 5-12 N)
  cabinet_linen_builtin    lock: locked (90 deg) the upper west door does not open under 15 N (< 4 deg); unlocked it opens > 60 deg;
                           the astragal holds the east door while the west is shut (negative)
  bar_grab_fold            parked up the room's catch holds it (< 2 deg in 2 s), a 2 N touch does not release it, a push of <= 15 N at
                           its free end does, and it falls to its down stop (> 85 deg) and stays there
  mirror_magnifier_arm     friction holds a swung-out arm (< 1 deg in 2 s)
  rail_towel_heated        a 4 N press on the rocker's on face switches it on, a 2 N brush does not (BistableRocker, on = low end, the
                           room's torque: about 3.5 N at the face)
  shower_column + twin     the rain head unscrews: after 3 turns ThreadedCap releases it to the free twin (c55 descale)
  cord_pull_emergency      a 6 N pull at the bead pulls the switch > 8 mm and counts a press (SpringReturnButton)

    PYTHONPATH=. .venv/bin/python tests/scenes/s04/test_redesign.py        (receipt <temp>/roboaide-tests/scenes/s04/redesign.json)
"""
import json
import math
import os
import sys
import tempfile

sys.path.insert(0, os.getcwd())
from roboaide.physics.asset import Asset
from tests.scenes.s04.devkit import Bench, Placed
from tests.unit.behaviors.rig import Check

C = Check("s04 redesign")
R = {}

# ---- pill drawer in the mirror cabinet
mc = Asset("mirror_cabinet_round_af2").meta
b = Bench([Placed("mirror_cabinet_round_af2", "mc")], [])
b.setq("mc_door", math.radians(100))
b.run(0.5)
C.ok("pill drawer rests shut (< 1 mm)", b.j("mc_pill_drawer") < 0.001, b.j("mc_pill_drawer"))
lip = mc["frames"]["pill_drawer_pull"]["pos"]
b.point_force = [("mc_pill_drawer", lip, (0.3, 0, 0))]
b.run(0.5)
b.release()
R["pill_drawer_0p3N_mm"] = round(1000 * b.j("mc_pill_drawer"), 2)
C.ok("negative: a 0.3 N touch does not slide the drawer (< 2 mm)", R["pill_drawer_0p3N_mm"] < 2.0, R["pill_drawer_0p3N_mm"])
b.point_force = [("mc_pill_drawer", lip, (7.0, 0, 0))]       # drawers start at 5 N + 0.4 N/kg: 5.13 N here
b.run(1.0)
b.release()
b.run(0.3)
R["pill_drawer_open_mm"] = round(1000 * b.j("mc_pill_drawer"), 1)
C.ok("7 N at the lip pulls the pill drawer out > 60 mm and it stays", R["pill_drawer_open_mm"] > 60, R["pill_drawer_open_mm"])

# ---- linen cabinet lock and astragal
lc = Asset("cabinet_linen_builtin").meta
pw = lc["frames"]["door_uw_pull"]["pos"]
pe = lc["frames"]["door_ue_pull"]["pos"]
b = Bench([Placed("cabinet_linen_builtin", "lc")], [])
b.setq("lc_lock", math.radians(90))
b.run(0.3)
b.point_force = [("lc_door_uw", pw, (15.0, 0, 0))]
b.run(1.0)
b.release()
R["locked_door_deg"] = round(b.jdeg("lc_door_uw"), 2)
C.ok("locked: 15 N at the pull does not open the upper west door (< 4 deg)", R["locked_door_deg"] < 4.0, R["locked_door_deg"])
b.point_force = [("lc_door_ue", pe, (15.0, 0, 0))]
b.run(1.0)
b.release()
R["astragal_east_deg"] = round(b.jdeg("lc_door_ue"), 2)
C.ok("negative: the east door is held by the west door's astragal (< 4 deg)", R["astragal_east_deg"] < 4.0, R["astragal_east_deg"])
b.setq("lc_lock", 0.0)
b.run(0.3)
t_end = b.d.time + 2.0
while b.d.time < t_end and b.jdeg("lc_door_uw") < 70:
    b.point_force = [("lc_door_uw", pw, (15.0, 0, 0))]
    b.run(0.02)
b.release()
R["unlocked_door_deg"] = round(b.jdeg("lc_door_uw"), 1)
C.ok("unlocked: the door opens > 60 deg", R["unlocked_door_deg"] > 60, R["unlocked_door_deg"])

# ---- fold-down grab bar: parked up it is held by the room's parking catch (bindings.CATCHES: Latch magnetic catch on the fold joint);
# a light touch does not release it, a hand pushing the free end down (<= 15 N) does, and then it falls to its down stop by itself
from benchmark.s04 import bindings

fb = Asset("bar_grab_fold").meta
tq, rng = next((t, r) for j, t, r in bindings.CATCHES if j == "wc_bar_fold_fold")
catch = [dict(name="fb_catch", type="Latch", bind=dict(door="fb_fold", door_spring="fb_fold"), params=dict(magnet_torque=tq, magnet_range=rng, closed="lo"))]
b = Bench([Placed("bar_grab_fold", "fb", pos=(0, 0, 0.78))], catch)
b.run(2.0)
R["parked_drift_deg"] = round(abs(b.jdeg("fb_fold")), 3)
C.ok("parked up, the bar stays (< 2 deg in 2 s)", R["parked_drift_deg"] < 2.0, R["parked_drift_deg"])
end = fb["frames"]["rail_end"]["pos"]
b.point_force = [("fb_rail", end, (2.0, 0, 0))]
b.run(1.0)
b.release()
b.run(0.5)
R["touch_2N_deg"] = round(b.jdeg("fb_fold"), 2)
C.ok("negative: a 2 N touch at the free end does not release it (< 3 deg)", R["touch_2N_deg"] < 3.0, R["touch_2N_deg"])
f, t_end = 0.0, b.d.time + 4.0                  # a hand pushing the free end down, force rising 5 N/s, until the catch lets go
while b.d.time < t_end and b.jdeg("fb_fold") < 6.0:
    f += 5.0 * 0.02
    a = math.radians(b.jdeg("fb_fold"))
    b.point_force = [("fb_rail", end, (f * math.cos(a), 0, -f * math.sin(a)))]
    b.run(0.02)
b.release()
R["release_force_N"] = round(f, 1)
C.ok("released by a push at the free end of <= 15 N", b.jdeg("fb_fold") >= 6.0 and f <= 15.0, R["release_force_N"])
b.run(3.0)
R["down_deg"] = round(b.jdeg("fb_fold"), 1)
C.ok("let go, it falls to its down stop and rests there (> 85 deg)", R["down_deg"] > 85, R["down_deg"])

# ---- magnifier arm holds its pose
b = Bench([Placed("mirror_magnifier_arm", "mg", pos=(0, 0, 1.2))], [])
b.setq("mg_arm1", math.radians(70))
b.setq("mg_arm2", math.radians(120))
b.run(2.0)
R["magnifier_drift_deg"] = round(max(abs(b.jdeg("mg_arm1") - 70), abs(b.jdeg("mg_arm2") - 120)), 3)
C.ok("the swung-out arm holds its pose (< 1 deg in 2 s)", R["magnifier_drift_deg"] < 1.0, R["magnifier_drift_deg"])

# ---- towel rail rocker
tr = Asset("rail_towel_heated").meta
spec = [dict(name="rail", type="BistableRocker", bind=dict(joint="tr_rocker", spring="tr_rocker", damping="tr_rocker", frictionloss="tr_rocker"),
             params=dict(initial="off", torque=bindings.SMALL_ROCKER_TORQUE["rail_heat"], on_side=bindings.ROCKER_ON_SIDE["rail_heat"]))]  # as the room binds it
b = Bench([Placed("rail_towel_heated", "tr")], spec)
b.run(0.3)
C.ok("rail rocker starts off", not b.obs("rail.on"))
face = tr["frames"]["rocker_on_face"]["pos"]
b.point_force = [("tr_rocker", face, (-4.0, 0, 0))]
b.run(0.3)
b.release()
b.run(0.3)
R["rail_on"] = bool(b.obs("rail.on"))
C.ok("a 4 N press on the rocker switches the heating on", R["rail_on"])
b = Bench([Placed("rail_towel_heated", "tr")], spec)
b.run(0.3)
b.point_force = [("tr_rocker", face, (-2.0, 0, 0))]
b.run(0.3)
b.release()
b.run(0.3)
R["rail_on_2N"] = bool(b.obs("rail.on"))
C.ok("a 2 N brush does not switch it (rocker band 1.5-5 N at the hand's lever)", not R["rail_on_2N"])

# ---- rain head unscrews to its free twin (ThreadedCap)
spec = [dict(name="thread", type="ThreadedCap",
             bind=dict(turn="col_head_turn", cap="col_head", base="col_bar", free="tw_head", cap_collide="col_head", free_collide="tw_head",
                       free_qpos="tw_head_free", turn_qpos="col_head_turn", rise_spring="col_head_rise", rise_range="col_head_rise"),
             params=dict(turns=3.0, pitch=0.0015, rise_stiffness=2000.0, tol=0.008, tol_deg=20.0, rise_margin=0.0001))]
b = Bench([Placed("shower_column_thermostatic", "col"), Placed("head_rain_twin", "tw", fixed=False)], spec)
b.run(0.2)
C.ok("rain head engaged at rest", bool(b.obs("thread.engaged")))
b.setq("col_head_turn", 3.05 * 2 * math.pi)
b.run(0.2)
R["head_released"] = not b.obs("thread.engaged")
C.ok("after 3 turns the rain head comes off (twin free)", R["head_released"], b.obs("thread.turns"))

# ---- pull cord
pc = Asset("cord_pull_emergency").meta
spec = [dict(name="call", type="SpringReturnButton", bind=dict(joint="pc_pull"))]
b = Bench([Placed("cord_pull_emergency", "pc", pos=(0, 0, 2.4))], spec)
b.run(1.0)
bead = pc["frames"]["bead"]
b.point_force = [(f"pc_{bead['body']}", bead["pos"], (0, 0, -6.0))]
b.run(0.6)
R["cord_pull_mm"] = round(1000 * b.j("pc_pull"), 2)
b.release()
b.run(0.6)
R["cord_presses"] = b.obs("call.press_count")
C.ok("a 6 N pull at the bead pulls the switch > 8 mm", R["cord_pull_mm"] > 8.0, R["cord_pull_mm"])
C.ok("the pull counts one call", R["cord_presses"] >= 1, R["cord_presses"])

AFFORDANCE = os.path.join(tempfile.gettempdir(), "roboaide-tests", "s04")
os.makedirs(AFFORDANCE, exist_ok=True)
json.dump(dict(R, fails=C.fail), open(os.path.join(AFFORDANCE, "redesign.json"), "w"), indent=1, default=str)
C.done()
