"""S04 opening checks of the library.bathroom_water behaviours bound on S04's own pieces: WC flush counts and the
soft-close seat and lid (ToiletFlush, SoftClose on wc_wallhung_smart / plate_flush_dual), the linear drain blocked by the hair clump
(FloorDrain on drain_linear_serviced), the pedal-bin lid damper (SoftClose). Bindings as in benchmark/s04/bindings.py.
Writes <temp>/roboaide-tests/scenes/s04/fx_behaviours.json."""
import json
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import roboaide.behaviors.library  # noqa: F401
from benchmark.s04.bindings import SHOWER_ZONE
from tests.scenes.s04.devkit import Bench, Placed
from tests.unit.behaviors.rig import Check

C = Check("S04 fx behaviours: flush, soft-close seat/lid, floor drain + hair clump, pedal-bin lid")
R = {}

# ---- WC: flush counts, soft-close seat and lid
WC = [dict(name="wc_tank", type="LiquidContainer", bind=dict(opening="wc_flush_plate_tank_opening"),
           params=dict(capacity_l=7.0, radius=0.12, height=0.16, volume_l=6.0, temp_c=15.0, c_dry=6000.0, loss_w_per_k=1.0, q_max=0.5)),
      dict(name="wc_bowl", type="LiquidContainer", bind=dict(opening="toilet_bowl_opening", lid="toilet_lid"),
           params=dict(capacity_l=6.5, radius=0.14, height=0.107, volume_l=1.6, temp_c=18.0, c_dry=8000.0, loss_w_per_k=1.0, q_max=0.5, lid_tol=0.08)),
      dict(name="wc", type="ToiletFlush", bind=dict(btn_full="wc_flush_plate_btn_full", btn_half="wc_flush_plate_btn_small"),
           params=dict(tank="wc_tank", bowl="wc_bowl", tank_full_l=6.0, resid_l=0.8, seal_l=1.6, full_l=4.5, half_l=3.0)),
      dict(name="wc_seat", type="SoftClose", bind=dict(joint="toilet_seat", vel="toilet_seat", damping="toilet_seat"), params=dict(close_damping=2.6, open_damping=0.05)),
      dict(name="wc_lid", type="SoftClose", bind=dict(joint="toilet_lid", vel="toilet_lid", damping="toilet_lid"), params=dict(close_damping=2.2, open_damping=0.05))]
FR = {"toilet_bowl_opening": dict(body="toilet_pan", pos=[0.0, -0.412, 0.42], quat=[1, 0, 0, 0]),
      "wc_flush_plate_tank_opening": dict(body="wc_flush_plate_plate", pos=[-0.08, 0.0, 0.10], quat=[1, 0, 0, 0])}
b = Bench([Placed("wc_wallhung_smart", "toilet", pos=(0, 0, 0)), Placed("plate_flush_dual", "wc_flush_plate", pos=(0.0, 0.05, 1.0))], WC, extra_frames=FR)
b.run(0.3)
f0 = b.obs("wc.flush_count")


def press(j, s=0.5):
    b.joint_force = {j: 15.0}          # a finger's push on the button (slide 0-4 mm), then let go
    b.run(s)
    R.setdefault("pressed_mm", {})[j] = round(1000 * b.j(j), 2)
    b.release()
    b.run(1.5)


press("wc_flush_plate_btn_full")
R["after_full"] = dict(flush=b.obs("wc.flush_count"), full=b.obs("wc.full_count"))
C.ok("full button pressed and released: one full flush counted", b.obs("wc.flush_count") == f0 + 1 and b.obs("wc.full_count") >= 1, str(R["after_full"]))
# a fresh WC for the half flush (the tank refills slowly after a full flush; the check is not about the refill time)
b = Bench([Placed("wc_wallhung_smart", "toilet", pos=(0, 0, 0)), Placed("plate_flush_dual", "wc_flush_plate", pos=(0.0, 0.05, 1.0))], WC, extra_frames=FR)
b.run(0.3)
f0 = b.obs("wc.flush_count") - 1
press("wc_flush_plate_btn_small")
R["after_half"] = dict(flush=b.obs("wc.flush_count"), half=b.obs("wc.half_count"))
C.ok("small button: one half flush counted", b.obs("wc.flush_count") == f0 + 2 and b.obs("wc.half_count") >= 1, str(R["after_half"]))
for j, name in (("toilet_seat", "seat"), ("toilet_lid", "lid")):
    b.setq(j, math.radians(75))
    b.run(0.4)
    a1 = b.jdeg(j)
    b.run(6.0)
    a2 = b.jdeg(j)
    R[f"{name}_deg_0.4s_6.4s"] = [round(a1, 1), round(a2, 1)]
    C.ok(f"{name} let go at 75 deg: still above 35 deg after 0.4 s (soft-close), down below 5 deg after 6.4 s", a1 > 35 and a2 < 5, str(R[f"{name}_deg_0.4s_6.4s"]))

# ---- linear drain: blocked while the hair clump lies on the grate, free once it is lifted off
DR = [dict(name="shower_grate", type="LiquidContainer", bind=dict(opening="shower_drain/grate"), params=dict(capacity_l=0.39, radius=0.05, height=0.05, drain=True)),
      dict(name="shower_floor", type="FloorDrain", bind=dict(zone="s04_shower_zone", grate="shower_drain/grate", hair={"hair": "hair_clump_clump"}),
           params=dict(half_x=SHOWER_ZONE["half_x"], half_y=SHOWER_ZONE["half_y"], grate_hx=0.035, grate_hy=0.300, hold_l=3.0, clog_lps=0.01))]
pd = Placed("drain_linear_serviced", "shower_drain", pos=(0, 0, 0))
grate = dict(pd.a.meta["frames"]["grate"])
FRD = {"shower_drain/grate": dict(grate, body="shower_drain_" + grate["body"]), "s04_shower_zone": dict(body="world", pos=[0, 0, 0], quat=[1, 0, 0, 0])}
b = Bench([pd, Placed("hair_clump_drain", "hair_clump", pos=(0.0, 0.0, 0.02), fixed=False)], DR, extra_frames=FRD)
b.run(1.0)
R["clump_on"] = dict(hair_on=b.obs("shower_floor.hair_on"), blocked=b.obs("shower_floor.blocked"))
C.ok("hair clump lying on the grate: hair_on and blocked", R["clump_on"]["hair_on"] and R["clump_on"]["blocked"], str(R["clump_on"]))
b.teleport("hair_clump_clump", (0.5, 0.5, 0.02))
b.run(1.0)
R["clump_off"] = dict(hair_on=b.obs("shower_floor.hair_on"), blocked=b.obs("shower_floor.blocked"))
C.ok("negative: clump lifted off the grate: not blocked", not R["clump_off"]["hair_on"] and not R["clump_off"]["blocked"], str(R["clump_off"]))

# ---- pedal bin: the damper slows the lid's fall when the pedal is released (vs the same bin unbound)
BIN = [dict(name="bin_soft", type="SoftClose", bind=dict(joint="bin_lid_hinge", vel="bin_lid_hinge", damping="bin_lid_hinge"), params=dict(close_damping=0.35, open_damping=0.12))]
fall = {}
for label, specs in (("damped", BIN), ("bare", [])):
    b = Bench([Placed("pedal_bin", "bin", pos=(0, 0, 0))], specs)
    b.run(0.2)
    b.setq("bin_lid_hinge", math.radians(70))
    b.run(0.25)
    fall[label] = round(b.jdeg("bin_lid_hinge"), 1)
R["bin_lid_deg_after_0.25s"] = fall
C.ok("pedal-bin lid let go at 70 deg: the damped lid is still higher after 0.25 s than the unbound one", fall["damped"] > fall["bare"] + 5, str(fall))

AFFORDANCE = os.path.join(tempfile.gettempdir(), "roboaide-tests", "s04")
os.makedirs(AFFORDANCE, exist_ok=True)
json.dump(R, open(os.path.join(AFFORDANCE, "fx_behaviours.json"), "w"), indent=1)
C.done()
