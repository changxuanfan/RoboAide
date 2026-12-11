"""S04 vanity sample: terrazzo vanity + lever tap + press stopper + basin metering (S04VanityBasin, PushLatch), published assets
vanity_terrazzo_accessible and tap_basin_lever. Affordance tests (state settable and readable, mechanism under load) and the
deliberate failure cases. Function spec: vanity drawers (slide), basin press stopper, metered volume and fill
mark, drain, tap lift = flow / turn = temperature, water_fx stream. Receipts: <temp>/roboaide-tests/scenes/s04/vanity.json."""
import json
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from tests.scenes.s04.devkit import Bench, Placed, box_xml
from tests.unit.behaviors.rig import Check

C = Check("S04 vanity: drawers, press stopper, tap, basin metering")
R = {}
TAP = (0.072, 0.135, 0.840)


def specs(extra=()):
    return [dict(name="vanity_stopper_latch", type="PushLatch", bind=dict(door="vanity_stopper", door_range="vanity_stopper", door_spring="vanity_stopper"),
                 params=dict(over=0.002, eject=0.010, push_torque=4.0, hold_torque=8.0, eject_torque=3.0, tol=0.001, open_tol=0.004)),
            dict(name="vanity_basin", type="S04VanityBasin",
                 bind=dict(swivel="tap_swivel", lift="tap_lift", plug="vanity_stopper", mouth="vanity/opening", outlet="tap/outlet",
                           load="vanity_stopper", level="vanity_water", water="vanity_water"))] + list(extra)


def bench(extra_xml="", extra_specs=(), extra_frames=None):
    b = Bench([Placed("vanity_terrazzo_accessible", "vanity"), Placed("tap_basin_lever", "tap", pos=TAP)], specs(extra_specs),
              extra_xml=extra_xml, extra_frames=extra_frames)
    b.run(0.3)
    return b


# ---- rest: everything still, stopper sealed
b = bench(box_xml("load_box", (0.27, -0.395, 0.69), (0.10, 0.08, 0.04), 1.5))
d0 = {j: b.j(j) for j in ("vanity_drawer_top", "vanity_drawer_bottom", "tap_lift", "tap_swivel")}
b.run(2.0)
drift = {j: abs(b.j(j) - v) for j, v in d0.items()}
R["rest_drift"] = {k: round(v * (1000 if "drawer" in k else 57.2958), 3) for k, v in drift.items()}
C.ok("rest 2 s: drawers move < 0.5 mm, tap lever < 0.5 deg", all(drift[j] < 5e-4 for j in d0 if "drawer" in j) and all(drift[j] < math.radians(0.5) for j in d0 if "tap" in j), R["rest_drift"])
C.ok("stopper starts sealed (latched)", b.obs("vanity_stopper_latch.latched") and b.obs("vanity_basin.sealed"))
C.ok("1.5 kg box in the top drawer rests in it", abs(b.free_pos("load_box")[2] - 0.69) < 0.03, f"z {b.free_pos('load_box')[2]:.3f}")

# ---- drawer: negative case (1.5 N, below the runners' dry friction) then a round trip with the 1.5 kg load
PULL = ("vanity_drawer_top", (0.552, -0.395, 0.712))
b.point_force = [(PULL[0], PULL[1], (1.5, 0, 0))]
b.run(1.0)
b.release()
R["drawer_top_1N5_mm"] = round(1000 * b.j("vanity_drawer_top"), 2)
C.ok("negative: a 1.5 N tug does not open the loaded drawer (< 2 mm)", b.j("vanity_drawer_top") < 0.002, f"{R['drawer_top_1N5_mm']} mm")
b.point_force = [(PULL[0], PULL[1], (15.0, 0, 0))]
b.run(1.5)
b.release()
b.run(0.5)
R["drawer_top_open_m"] = round(b.j("vanity_drawer_top"), 4)
C.ok("15 N on the pull opens the loaded top drawer to its stop (>= 0.34 m)", b.j("vanity_drawer_top") >= 0.34, f"{R['drawer_top_open_m']} m")
C.ok("the load rides out with the drawer", b.free_pos("load_box")[0] > 0.55, f"box x {b.free_pos('load_box')[0]:.3f}")
b.point_force = [(PULL[0], PULL[1], (-15.0, 0, 0))]
b.run(2.0)
b.release()
b.run(0.5)
R["drawer_top_closed_mm"] = round(1000 * b.j("vanity_drawer_top"), 2)
C.ok("pushed back with 15 N it shuts (< 2 mm)", b.j("vanity_drawer_top") < 0.002, f"{R['drawer_top_closed_mm']} mm")
b.setq("vanity_drawer_bottom", 0.20)
b.run(2.0)
R["drawer_bottom_hold_drift_mm"] = round(1000 * abs(b.j("vanity_drawer_bottom") - 0.20), 3)
C.ok("bottom drawer left half open stays (< 1 mm in 2 s)", abs(b.j("vanity_drawer_bottom") - 0.20) < 0.001, f"{R['drawer_bottom_hold_drift_mm']} mm")
C.ok("no penetration over 3 mm during the drawer tests", b.max_penetration() < 0.003, f"{1000 * b.max_penetration():.2f} mm")

# ---- press stopper: press -> open; negative: a 1 N touch does nothing; press again -> sealed
b = bench()
ST = ("vanity_stopper", (0.205, 0.135, 0.725))
b.point_force = [(ST[0], ST[1], (0, 0, -1.0))]
b.run(0.4)
b.release()
b.run(0.6)
C.ok("negative: a 1 N touch on the stopper leaves it sealed", b.obs("vanity_stopper_latch.latched") and b.obs("vanity_basin.sealed"))
b.point_force = [(ST[0], ST[1], (0, 0, -6.0))]
b.run(0.3)
b.release()
b.run(1.0)
R["stopper_open_mm"] = round(1000 * b.j("vanity_stopper"), 2)
C.ok("a 6 N press releases the stopper: it springs up and the drain is open", (not b.obs("vanity_basin.sealed")) and b.j("vanity_stopper") > 0.006, f"{R['stopper_open_mm']} mm")
b.point_force = [(ST[0], ST[1], (0, 0, -6.0))]
b.run(0.5)
b.release()
b.run(1.0)
C.ok("a second press latches it sealed again", b.obs("vanity_stopper_latch.latched") and b.obs("vanity_basin.sealed"), f"{1000 * b.j('vanity_stopper'):.2f} mm")

# ---- tap: lever lifted by a fingertip torque holds; swivel sets the mix
b.joint_force = {"tap_lift": 0.25, "tap_swivel": -0.12}
b.run(0.6)
b.release()
b.run(1.0)
R["tap_lift_deg"], R["tap_swivel_deg"] = round(b.jdeg("tap_lift"), 2), round(b.jdeg("tap_swivel"), 2)
C.ok("lever lifted to full (22 deg) and turned to hot stays there when let go", b.jdeg("tap_lift") > 21.0 and b.jdeg("tap_swivel") < -50,
     f"lift {R['tap_lift_deg']} swivel {R['tap_swivel_deg']}")
C.ok("full lift = 0.12 L/s, hot side mixes 45 C", abs(b.obs("vanity_basin.flow_lps") - 0.12) < 1e-3 and abs(b.obs("vanity_basin.mix_c") - 45.0) < 0.5,
     f"{b.obs('vanity_basin.flow_lps')} L/s {b.obs('vanity_basin.mix_c'):.1f} C")
jets = b.w.fields["liquid"].shapes()
jet = [s for s in jets if s["shape"] == "jet"]
C.ok("water_fx: the running tap publishes a laminar jet landing in the bowl", len(jet) == 1 and jet[0]["pattern"] == "laminar" and abs(jet[0]["z"] - 0.715) < 0.01,
     jet[0] if jet else "none")
R["jet"] = jet[0] if jet else None

# ---- fill to the mark with the stopper sealed; stop; hold; temperature; overfill flag; drain
b.setq("tap_swivel", 0.0)
t0, t_mark = b.d.time, None
while b.d.time - t0 < 90:
    b.run(0.5)
    if t_mark is None and b.obs("vanity_basin.at_mark"):
        t_mark = b.d.time - t0
        b.setq("tap_lift", 0.0)
        break
b.run(0.5)
R["fill_to_mark_s"] = round(t_mark, 2) if t_mark else None
R["volume_at_mark_l"] = round(b.obs("vanity_basin.volume_l"), 3)
R["level_mm"] = round(b.obs("vanity_basin.level_mm"), 2)
C.ok("sealed basin fills to the engraved mark (36 mm, ~5.1 L) in 40-50 s", t_mark is not None and 38 <= t_mark <= 52 and b.obs("vanity_basin.at_mark"),
     f"{R['fill_to_mark_s']} s, {R['volume_at_mark_l']} L, {R['level_mm']} mm")
C.ok("tap shut: no flow, no jet", not b.obs("vanity_basin.tap_open") and not [s for s in b.w.fields["liquid"].shapes() if s["shape"] == "jet"])
v1 = b.obs("vanity_basin.volume_l")
b.run(5.0)
C.ok("sealed: the water stays (5 s, < 1 mL lost)", abs(b.obs("vanity_basin.volume_l") - v1) < 0.001)
C.ok("water body target: level output = depth fraction, visible", abs(b.w.visual_state.get("value:vanity_water", -1) - R["level_mm"] / 125.0) < 0.01
     and b.w.visual_state.get("visible:vanity_water") is True, {k: v for k, v in b.w.visual_state.items() if "vanity_water" in k})
C.ok("mixed lever (0 deg) gives 30 C water in the bowl", 28.0 <= b.obs("vanity_basin.water_temp_c") <= 31.0, f"{b.obs('vanity_basin.water_temp_c'):.1f} C")
C.ok("stopper carries the water load while sealed (~0.6 N)", 0.3 < b.obs("vanity_basin.pressure_n") < 1.0, f"{b.obs('vanity_basin.pressure_n'):.2f} N")
b.setq("tap_lift", math.radians(22))
b.run(12.0)
b.setq("tap_lift", 0.0)
C.ok("negative: filled past the mark it reads above_mark (overfilled)", b.obs("vanity_basin.above_mark") and not b.obs("vanity_basin.at_mark"),
     f"{b.obs('vanity_basin.level_mm'):.1f} mm")
b.point_force = [(ST[0], ST[1], (0, 0, -6.0))]
b.run(0.3)
b.release()
t0 = b.d.time
while b.d.time - t0 < 60 and b.obs("vanity_basin.volume_l") > 0.01:
    b.run(0.5)
R["drain_s"] = round(b.d.time - t0, 1)
C.ok("press to open: the basin drains (< 10 mL left) within 60 s", b.obs("vanity_basin.volume_l") < 0.01, f"{R['drain_s']} s")
C.ok("water accounted: supplied = drained + left (within 1 %)",
     abs(b.obs("vanity_basin.supplied_l") - b.obs("vanity_basin.drained_l") - b.obs("vanity_basin.volume_l")) < 0.01 * b.obs("vanity_basin.supplied_l"),
     f"{b.obs('vanity_basin.supplied_l'):.3f} / {b.obs('vanity_basin.drained_l'):.3f}")
# negative: tap running with the stopper open never fills
b.setq("tap_lift", math.radians(22))
b.run(20.0)
R["open_drain_level_mm"] = round(b.obs("vanity_basin.level_mm"), 2)
C.ok("negative: tap full on with the drain open: the level stays low (< 15 mm, drain > tap)", b.obs("vanity_basin.level_mm") < 15.0, f"{R['open_drain_level_mm']} mm")

# ---- a cup held under the aerator catches the water instead of the bowl
cup = ('<body name="cup" pos="0.218 0.135 0.78"><inertial pos="0 0 0.04" mass="0.3" diaginertia="4e-4 4e-4 3e-4"/>'
       '<geom type="cylinder" size="0.036 0.004" pos="0 0 0.004"/></body>')      # held still by a hand (no joint)
b = bench(cup, extra_specs=[dict(name="cup", type="LiquidContainer", bind=dict(opening="cup_opening"),
                                 params=dict(radius=0.033, height=0.085, capacity_l=0.28))],
          extra_frames={"cup_opening": dict(body="cup", pos=[0, 0, 0.088])})
b.setq("tap_lift", math.radians(22))
b.run(1.5)
b.setq("tap_lift", 0.0)
b.run(0.3)
R["cup_l"] = round(b.w.behaviors["cup"].s["volume_l"], 4)
C.ok("a cup held under the tap catches the water (bowl stays empty)", R["cup_l"] > 0.1 and b.obs("vanity_basin.volume_l") < 1e-4, f"cup {R['cup_l']} L")

AFFORDANCE = os.path.join(tempfile.gettempdir(), "roboaide-tests", "s04")
os.makedirs(AFFORDANCE, exist_ok=True)
json.dump(dict(R, fails=C.fail), open(os.path.join(AFFORDANCE, "vanity.json"), "w"), indent=1, default=str)
C.done()
