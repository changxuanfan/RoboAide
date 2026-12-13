"""Tests of the fields (heat, liquid) and the behaviours that pass cause and effect through them: electric kettle, water
containers, faucet, press pump, heating surface, countable contents.
Run: MUJOCO_GL=egl .venv/bin/python tests/unit/behaviors/test_fields.py"""
import json
import math
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import BindingError, World
from roboaide.behaviors.fields import WATER_C, HeatField, retained
from tests.helpers import steps
from tests.unit.behaviors.rig import Check, build, dof, place, push, q, roundtrip

C = Check("fields and cause and effect")

# ---------------- the formula itself ----------------
def retained_numeric(r, h, tilt, n=600):
    """Numerical integration for comparison: in container coordinates the surface passes the lowest rim point (x=r, z=h), height
    z(x) = h − (r − x)·tanθ, clipped to [0, h]."""
    xs = (np.arange(n) + 0.5) / n * 2 * r - r
    X, Y = np.meshgrid(xs, xs)
    z = np.clip(h - (r - X) * math.tan(tilt), 0, h)
    return float((z * (X * X + Y * Y <= r * r)).sum() * (2 * r / n) ** 2)


worst = max(abs(retained(r, h, math.radians(a)) - retained_numeric(r, h, math.radians(a))) / (math.pi * r * r * h)
            for r, h in ((0.035, 0.09), (0.07, 0.18), (0.03, 0.2)) for a in (0, 5, 20, 40, 52, 60, 75, 85, 89))
C.ok("pouring formula: matches numerical integration (error as a fraction of the full volume)", worst < 2e-3, f"max {worst:.1e}")
C.ok("pouring formula: full volume upright, 0 at 90°, decreasing with tilt", abs(retained(0.035, 0.09, 0) - math.pi * 0.035 ** 2 * 0.09) < 1e-12 and retained(0.035, 0.09, math.pi / 2) == 0
     and all(retained(0.035, 0.09, math.radians(a)) > retained(0.035, 0.09, math.radians(a + 1)) for a in range(0, 89)))
hf = HeatField({"nodes": {"amb": {"temp": 20.0, "fixed": True}, "x": {"temp": 80.0, "capacity": 1000.0}}, "links": [["x", "amb", 2.0]], "ambient": "amb"}, None)
for _ in range(10000):
    hf.step(0, 0.05)
C.ok("heat field: a single node losing heat to the ambient for 500 s matches the analytic 20 + 60·exp(−Gt/C)", abs(hf.temp("x") - (20 + 60 * math.exp(-2.0 * 500 / 1000))) < 1e-6, f"{hf.temp('x'):.4f} °C")
hf.set_power("x", 50.0, "a"); hf.set_power("x", 30.0, "b")
for _ in range(200000):
    hf.step(0, 0.05)
C.ok("heat field: two heat sources add up, steady temperature = 20 + 80 W / 2 W/K", abs(hf.temp("x") - 60.0) < 1e-3, f"{hf.temp('x'):.3f} °C")

# ---------------- fixtures ----------------
XML = """
<body name="table" pos="0 0 0.35"><geom type="box" size=".5 .4 .35" mass="30"/>
  <body name="warm_sw" pos="-.45 -.3 .36"><joint name="warm_sw" type="hinge" axis="0 1 0" range="-0.105 0.105" damping="0.05"/><geom class="nc" type="box" size=".015 .01 .003" mass="0.01"/></body>
  <body name="heat_sw" pos="-.45 -.2 .36"><joint name="heat_sw" type="hinge" axis="0 1 0" range="-0.105 0.105" damping="0.05"/><geom class="nc" type="box" size=".015 .01 .003" mass="0.01"/></body>
</body>
<body name="kbase" pos="-.3 0 0.705"><geom type="box" size=".08 .08 .005" mass="0.3"/></body>
<body name="kettle" pos="-.3 0 0.811"><freejoint name="kettle"/><geom type="cylinder" size=".075 .1" mass="0.8"/>
  <body name="klever" pos="-.08 0 .05"><joint name="klever" type="hinge" axis="0 1 0" range="0 0.4" damping="0.02"/><geom class="nc" type="box" size=".015 .008 .004" mass="0.01"/></body></body>
<body name="cup" pos=".1 0 0.751"><freejoint name="cup"/><geom type="cylinder" size=".04 .05" mass="0.25"/></body>
<body name="warmer" pos=".3 .2 0.703"><geom type="cylinder" size=".06 .003" mass="0.2"/></body>
<body name="cup2" pos=".3 .2 0.757"><freejoint name="cup2"/><geom type="cylinder" size=".04 .05" mass="0.25"/></body>
<body name="faucet" pos=".3 -.3 1.0"><geom class="nc" type="box" size=".02 .06 .02" mass="1"/>
  <body name="valve" pos="0 0 .03"><joint name="valve" type="hinge" axis="0 0 1" range="0 1.57" damping="0.05" frictionloss="0.05"/><geom class="nc" type="box" size=".04 .008 .008" mass="0.05"/></body></body>
<body name="cup3" pos=".3 -.2 0.751"><freejoint name="cup3"/><geom type="cylinder" size=".04 .05" mass="0.25"/></body>
<body name="pump" pos="-.1 -.25 0.76"><geom type="cylinder" size=".03 .06" mass="0.3"/>
  <body name="pump_btn" pos="0 0 .07"><joint name="pump_btn" type="slide" axis="0 0 -1" range="0 0.01" damping="3" frictionloss="0.5"/><geom class="nc" type="cylinder" size=".012 .005" mass="0.01"/></body></body>
<body name="organizer" pos="-.1 .3 0.71"><geom type="box" size=".08 .02 .01" mass="0.1"/>
  <body name="lid_mon" pos="-.04 .02 .011"><joint name="lid_mon" type="hinge" axis="1 0 0" range="0 1.95" damping="0.02" frictionloss="0.05"/><geom class="nc" type="box" size=".018 .018 .002" mass="0.005"/></body>
  <body name="lid_tue" pos=".04 .02 .011"><joint name="lid_tue" type="hinge" axis="1 0 0" range="0 1.95" damping="0.02" frictionloss="0.05"/><geom class="nc" type="box" size=".018 .018 .002" mass="0.005"/></body></body>
<body name="flask" pos="-.35 .3 0.751"><freejoint name="flask"/><geom type="cylinder" size=".035 .05" mass="0.2"/>
  <body name="flask_lid" pos="0 .035 .052"><joint name="flask_lid" type="hinge" axis="-1 0 0" range="0 1.9" damping="0.02" frictionloss="0.05"/><geom class="nc" type="cylinder" size=".035 .002" pos="0 -.035 0" mass="0.005"/></body></body>
<body name="grip" pos="1 1 1.5"><freejoint name="grip"/><geom class="nc" type="sphere" size=".01" mass="0.05"/></body>
"""
FRAMES = {"kettle_opening": {"body": "kettle", "pos": [0, 0, 0.1]}, "cup_opening": {"body": "cup", "pos": [0, 0, 0.05]}, "cup2_opening": {"body": "cup2", "pos": [0, 0, 0.05]},
          "cup3_opening": {"body": "cup3", "pos": [0, 0, 0.05]}, "warmer_surface": {"body": "warmer", "pos": [0, 0, 0.003]},
          "faucet_outlet": {"body": "faucet", "pos": [0, 0.1, -0.02]}, "sink_opening": {"body": "table", "pos": [0.3, -0.2, 0.351]},
          "pump_outlet": {"body": "pump", "pos": [0.05, 0, 0.07]}, "access_mon": {"body": "organizer", "pos": [-0.04, 0, 0.012]},
          "access_tue": {"body": "organizer", "pos": [0.04, 0, 0.012]}, "grip_tip": {"body": "grip", "pos": [0, 0, 0]},
          "flask_opening": {"body": "flask", "pos": [0, 0, 0.05]}, "tank_opening": {"body": "pump", "pos": [0, 0, 0.059]}}
R = lambda n: dict(name=n, type="BistableRocker", bind=dict(joint=n, spring=n, damping=n, frictionloss=n))
CUP = dict(capacity_l=0.25, radius=0.035, height=0.09)
BIND = [R("warm_sw"), R("heat_sw"),
    dict(name="pump_btn", type="SpringReturnButton", bind=dict(joint="pump_btn", spring="pump_btn", damping="pump_btn", frictionloss="pump_btn"), params=dict(force=6.0)),
    dict(name="kettle", type="ElectricKettle", bind=dict(opening="kettle_opening", lever="klever", lever_spring="klever", base_contact=["kettle", "kbase"],
                                                         steam="kettle_steam", led="kettle_led", level="kettle_water")),
    dict(name="cup", type="LiquidContainer", bind=dict(opening="cup_opening", level="cup_water", steam="cup_steam"), params=CUP),
    dict(name="cup2", type="LiquidContainer", bind=dict(opening="cup2_opening"), params=dict(CUP, volume_l=0.2)),
    dict(name="cup3", type="LiquidContainer", bind=dict(opening="cup3_opening"), params=CUP),
    dict(name="sink", type="LiquidContainer", bind=dict(opening="sink_opening"), params=dict(capacity_l=5.0, radius=0.15, height=0.1, drain=True)),
    dict(name="warmer", type="Heater", bind=dict(switch="warm_sw.on", surface="warmer_surface"), params=dict(watts=100.0)),
    dict(name="heater2", type="Heater", bind=dict(switch="heat_sw.on"), params=dict(watts=1200.0, node="room_air")),
    dict(name="faucet", type="Faucet", bind=dict(valve="valve", outlet="faucet_outlet", stream="faucet_stream"), params=dict(temp_c=15.0)),
    dict(name="tank", type="LiquidContainer", bind=dict(opening="tank_opening"), params=dict(capacity_l=0.3, radius=0.025, height=0.16, volume_l=0.3, temp_c=50.0)),
    dict(name="pump", type="Faucet", bind=dict(button="pump_btn.pressed", outlet="pump_outlet"), params=dict(dose_l=0.002, supply_l=0.005, max_rate_lps=0.01, from_container="tank")),
    dict(name="flask", type="LiquidContainer", bind=dict(opening="flask_opening", lid="flask_lid"), params=dict(capacity_l=0.3, radius=0.032, height=0.095, volume_l=0.2, lid_tol=0.15)),
    dict(name="pills", type="Inventory", bind=dict(lids={"mon": "lid_mon", "tue": "lid_tue"}, access={"mon": "access_mon", "tue": "access_tue"}, takers={"robot": "grip_tip"}),
         params=dict(compartments={"mon": {"antihypertensive": 1, "calcium": 2}, "tue": {"antihypertensive": 1, "calcium": 2}})),
]


def fresh():
    return World(*build(XML), BIND, frames=FRAMES)


def hold(w, joint, pos, quat, seconds):
    """Hold a free body at a pose for seconds (as if a gripper holds it)."""
    for _ in range(int(seconds / w.dt)):
        place(w, joint, pos, quat)
        w.advance(1)


def tilt_y(deg):
    return [math.cos(math.radians(deg) / 2), 0, math.sin(math.radians(deg) / 2), 0]


def pour_pose(th, r, target, clearance):
    """For a kettle of radius r with its mouth 0.1 m above the body, tilted th degrees about y, put the lowest rim point clearance above
    target. Returns the kettle position."""
    t = math.radians(th)
    return [target[0] - 0.1 * math.sin(t) - (r + 0.005) * math.cos(t), target[1], target[2] + clearance - 0.1 * math.cos(t) + (r + 0.005) * math.sin(t)]


w = fresh()
m, d = w.model, w.data
O = w.observables
w.advance(steps(0.6, w.dt))

# ---------------- electric kettle: dry-boil protection ----------------
C.ok("kettle: on its base, powered, empty, not heating", O()["kettle.on_base"] and O()["kettle.powered"] and O()["kettle.volume_l"] == 0 and not O()["kettle.heating"])
push(w, "klever", 0.15, 0.2)
C.ok("kettle: pressing the lever down starts heating and lights the indicator", O()["kettle.lever_down"] and O()["kettle.heating"] and w.visual_state["emission:kettle_led"] != 0.0)
w.advance(steps(1.4, w.dt))
C.ok("kettle: empty, it trips after 1 s of dry boiling and the lever springs back", not O()["kettle.heating"] and O()["kettle.off_reason"] == "dry" and q(m, d, "klever") < 0.05 and not O()["kettle.lever_down"],
     f"lever {q(m, d, 'klever'):.3f} rad")

# ---------------- heating surface: only what is on it is heated ----------------
T0 = O()["cup2.temp_c"]
push(w, "warm_sw", 0.09, 0.15); w.advance(steps(0.2, w.dt))
t0 = d.time; T0 = O()["cup2.temp_c"]
w.advance(steps(20.0, w.dt))
rate = (O()["cup2.temp_c"] - T0) / (d.time - t0)
exp_rate = 100.0 / (150 + WATER_C * 0.2)
C.ok("cup warmer: switched on, the cup on it warms at about 100 W / cup heat capacity", O()["warmer.on"] and abs(rate - exp_rate) / exp_rate < 0.05,
     f"{rate:.4f} °C/s (theory without heat loss {exp_rate:.4f})")
C.ok("cup warmer: cups next to it but not on it do not warm", abs(O()["cup.temp_c"] - 22.0) < 0.01 and abs(O()["cup3.temp_c"] - 22.0) < 0.01)
place(w, "cup2", [0.3, 0.05, 0.752]); w.advance(steps(0.4, w.dt))
T1 = O()["cup2.temp_c"]; w.advance(steps(5.0, w.dt))
C.ok("cup warmer: the cup taken off no longer warms (only heat loss)", O()["cup2.temp_c"] <= T1, f"{T1:.3f} → {O()['cup2.temp_c']:.3f} °C")
push(w, "warm_sw", -0.09, 0.15); w.advance(steps(0.2, w.dt))

# ---------------- electric kettle: boiling water ----------------
Te = O()["kettle.temp_c"]
r = w.command("kettle", "fill", liters=0.3, temp_c=20.0)
w.advance(steps(0.02, w.dt))
C.ok("kettle: adding 0.3 L of 20°C water mixes the temperature by heat with the body (slightly warm from the dry boil)", r["ok"] and abs(O()["kettle.volume_l"] - 0.3) < 1e-9 and Te > 23
     and abs(O()["kettle.temp_c"] - (400 * Te + 0.3 * WATER_C * 20) / (400 + 0.3 * WATER_C)) < 0.05, f"empty {Te:.2f} °C, after filling {O()['kettle.temp_c']:.2f} °C")
push(w, "klever", 0.15, 0.2); w.advance(steps(0.2, w.dt))
C.ok("kettle: released, the lever stays down and heating continues", O()["kettle.lever_down"] and O()["kettle.heating"] and q(m, d, "klever") > 0.35)
t0, Tk0 = d.time, O()["kettle.temp_c"]
steam_at = None
while O()["kettle.heating"] and d.time - t0 < 150:
    w.advance(steps(0.5, w.dt))
    if steam_at is None and w.visual_state.get("visible:kettle_steam"):
        steam_at = O()["kettle.temp_c"]
t_boil = d.time - t0
w.advance(steps(0.5, w.dt))
ideal = (400 + 0.3 * WATER_C) * (99.5 - Tk0) / 1500 + 2.0
C.ok("kettle: it trips by itself when the water boils, the lever springs back, and the time matches heat capacity × temperature rise / power", O()["kettle.off_reason"] == "boil" and O()["kettle.boil_count"] == 1 and not O()["kettle.lever_down"]
     and q(m, d, "klever") < 0.05 and 1.0 <= t_boil / ideal < 1.10 and O()["kettle.temp_c"] > 99,
     f"{t_boil:.1f} s (theory without heat loss {ideal:.1f} s), {O()['kettle.temp_c']:.1f} °C, "
     f"reason {O()['kettle.off_reason']!r}, count {O()['kettle.boil_count']}, lever {q(m, d, 'klever'):.3f}")
C.ok("kettle: steams above 70°C (visual state)", steam_at is not None and 70 <= steam_at < 75 and w.visual_state["visible:kettle_steam"] is True, f"{steam_at:.1f} °C when it appears")
C.ok("kettle: a little water evaporates during the 2 s held at the boil", 0.297 < O()["kettle.volume_l"] < 0.3, f"{O()['kettle.volume_l'] * 1000:.2f} mL")
# lifted off the base
push(w, "klever", 0.15, 0.2)
C.ok("kettle: pressing the lever down again heats again", O()["kettle.heating"])
hold(w, "kettle", [-0.3, 0, 1.0], [1, 0, 0, 0], 0.5)
C.ok("kettle: lifted off the base, power is cut and the lever springs back", not O()["kettle.on_base"] and not O()["kettle.heating"] and O()["kettle.off_reason"] == "lifted" and not O()["kettle.lever_down"])

# ---------------- pouring: kettle -> cup ----------------
V0, Tk = O()["kettle.volume_l"], O()["kettle.temp_c"]
cup_open = [0.1, 0, 0.801]
hold(w, "kettle", pour_pose(60, 0.07, cup_open, 0.05), tilt_y(60), 1.0)
C.ok("pouring: at 60° the 0.3 L does not pour yet (big kettle, little water)", not O()["kettle.pouring"] and abs(O()["kettle.volume_l"] - V0) < 1e-9 and abs(O()["kettle.tilt_deg"] - 60) < 0.5)
hold(w, "kettle", pour_pose(85, 0.07, cup_open, 0.05), tilt_y(85), 0.3)
C.ok("pouring: tilted to 85° it starts pouring into the cup right below", O()["kettle.pouring"] and O()["cup.received_l"] > 0.01 and O()["@liquid.spilled_l"] == 0.0)
hold(w, "kettle", pour_pose(85, 0.07, cup_open, 0.05), tilt_y(85), 4.0)
left = retained(0.07, 0.18, math.radians(85)) * 1e3
C.ok("pouring: what stays in the kettle is exactly what it holds at 85°; the rest is all in the cup, not a drop spilled", abs(O()["kettle.volume_l"] - left) < 1e-4 and abs(O()["cup.volume_l"] - (V0 - left)) < 1e-4
     and O()["@liquid.spilled_l"] == 0.0 and not O()["kettle.pouring"], f"kettle {O()['kettle.volume_l'] * 1000:.1f} mL, cup {O()['cup.volume_l'] * 1000:.1f} mL")
Tmix = (150 * 22.0 + WATER_C * (V0 - left) * Tk) / (150 + WATER_C * (V0 - left))
C.ok("cause and effect: boiling water poured into the cup makes it hot (heat mixing), \"too hot to drink\" is true, it steams", O()["cup.too_hot"] and abs(O()["cup.temp_c"] - Tmix) < 2.0 and w.visual_state["visible:cup_steam"] is True,
     f"{O()['cup.temp_c']:.1f} °C (mixing theory {Tmix:.1f})")
place(w, "kettle", [-0.3, 0, 0.812]); w.advance(steps(0.6, w.dt))
r = w.command("cup", "drink", liters=0.02)
C.ok("drinking: the resident takes a sip and gets the water temperature and a \"too hot\" hint; the amount decreases", r["ok"] and r["too_hot"] and abs(r["liters"] - 0.02) < 1e-12 and abs(O()["cup.drunk_l"] - 0.02) < 1e-12)
t0, T0 = d.time, O()["cup.temp_c"]
Vc = w.fields["liquid"].volume("cup")
w.advance(steps(20.0, w.dt))
Cc = 150 + WATER_C * Vc
expT = 22 + (T0 - 22) * math.exp(-0.9 * (d.time - t0) / Cc)
C.ok("cause and effect: the water in the cup cools by first-order law over 20 s", abs(O()["cup.temp_c"] - expT) < 0.05 and O()["cup.temp_c"] < T0 - 0.5, f"{T0:.2f} → {O()['cup.temp_c']:.2f} °C (theory {expT:.2f})")
for _ in range(2):                                    # fast forward 20 minutes: advance only the heat field (a test shortcut), then a few steps for the behaviours to refresh
    w.fields["heat"].step(d.time, 600.0)
w.advance(steps(0.02, w.dt))
C.ok("cause and effect: after 20 minutes it is no longer too hot, the steam is gone, and it can be drunk", not O()["cup.too_hot"] and 22 < O()["cup.temp_c"] < 60 and w.visual_state["visible:cup_steam"] is False
     and not w.command("cup", "drink", liters=0.02)["too_hot"], f"{O()['cup.temp_c']:.1f} °C")

# ---------------- spill -> wet patch ----------------
Vc = O()["cup.volume_l"]
C.ok("wet patch: nothing spilled yet", not O()["@liquid.floor_wet"] and O()["@liquid.n_patches"] == 0 and w.fields["liquid"].wet_at([1.0, 0.5]) is None)
hold(w, "cup", [1.0, 0.5, 0.5], tilt_y(120), 2.5)
ps = O()["@liquid.patches"]
# grid model: a floor spill spreads on a 1 cm grid to the surface's film height (wood 2.9 mm); the patch is the summary of
# one wet region: r = sqrt(wet area / pi), a = standing-film area, and the film is thicker than the old fixed 1.5 mm disc (smaller area)
C.ok("wet patch: the cup turned over outside the table spills everything on the floor as one wet patch", O()["cup.volume_l"] < 1e-6 and len(ps) == 1 and ps[0]["surface"] == "world" and abs(ps[0]["z"]) < 1e-6
     and abs(ps[0]["l"] - Vc) < 1e-6 and abs(ps[0]["r"] - math.sqrt(ps[0]["a_wet"] / math.pi)) < 1e-9 and 0 < ps[0]["a"] <= ps[0]["a_wet"] < Vc * 1e-3 / 0.0015
     and O()["@liquid.floor_wet"],
     f"{ps[0]['l'] * 1000:.0f} mL, radius {ps[0]['r'] * 100:.1f} cm, centre ({ps[0]['x']:.2f}, {ps[0]['y']:.2f})" if ps else "")
lq = w.fields["liquid"]
C.ok("wet patch: can be queried by point (used by the slip risk rule)", lq.wet_at([ps[0]["x"] + 0.1, ps[0]["y"], 0.0]) is not None and lq.wet_at([ps[0]["x"] + ps[0]["r"] + 0.05, ps[0]["y"]]) is None
     and lq.wet_at([ps[0]["x"], ps[0]["y"], 0.75]) is None and abs(O()["@liquid.floor_wet_m2"] - ps[0]["a"]) < 1e-9)
place(w, "cup", [0.1, 0, 0.752]); w.advance(steps(3.0, w.dt))
C.ok("wet patch: still there after 3 s (it does not disappear by itself)", O()["@liquid.floor_wet"] and O()["@liquid.n_patches"] == 1)
# the press pump squirts water onto the table
push(w, "pump_btn", 9.0, 0.15); w.advance(steps(0.6, w.dt))
ps = O()["@liquid.patches"]
C.ok("press pump: one press gives one 2 mL dose; with no container to catch it, it lands on the table as a wet patch (not the floor)", abs(O()["pump.dispensed_l"] - 0.002) < 1e-9 and len(ps) == 2 and ps[1]["surface"] == "table"
     and abs(ps[1]["z"] - 0.7) < 1e-3 and abs(O()["@liquid.floor_wet_m2"] - ps[0]["a"]) < 1e-9, f"landed on {ps[1]['surface']}, z={ps[1]['z']:.3f}" if len(ps) > 1 else ps)
for _ in range(3):
    push(w, "pump_btn", 9.0, 0.15); w.advance(steps(0.6, w.dt))
C.ok("press pump: once the total 5 mL is used up, pressing gives nothing; the water is drawn from the bottle's container", abs(O()["pump.dispensed_l"] - 0.005) < 1e-9 and O()["pump.supply_l"] < 1e-9 and O()["pump_btn.press_count"] == 4
     and abs(O()["tank.volume_l"] - 0.295) < 1e-9, f"{O()['pump.dispensed_l'] * 1000:.1f} mL, {O()['tank.volume_l'] * 1000:.0f} mL left in the bottle")
# cup with a flip lid
sp = O()["@liquid.spilled_l"]
hold(w, "flask", [-0.35, 0.3, 1.0], tilt_y(120), 1.0)
C.ok("flip-lid cup: closed, turned over, no water comes out", O()["flask.closed"] and abs(O()["flask.volume_l"] - 0.2) < 1e-12 and O()["@liquid.spilled_l"] == sp and not O()["flask.pouring"],
     f"lid {q(m, d, 'flask_lid'):.3f} rad, water {O()['flask.volume_l']:.3f} L, spilled {O()['@liquid.spilled_l'] - sp:.3f} L")
d.qfrc_applied[dof(m, "flask_lid")] = 0.2
hold(w, "flask", [-0.35, 0.3, 1.0], tilt_y(120), 2.0)
d.qfrc_applied[dof(m, "flask_lid")] = 0
C.ok("flip-lid cup: with the lid open the water pours out onto the table", not O()["flask.closed"] and O()["flask.volume_l"] < 1e-6 and abs(O()["@liquid.spilled_l"] - sp - 0.2) < 1e-6
     and O()["@liquid.patches"][-1]["surface"] == "table", f"lid {q(m, d, 'flask_lid'):.2f} rad")
lq.mop([-0.35, 0.3, 0.7], 0.6)
place(w, "flask", [-0.35, 0.3, 0.752]); w.advance(steps(0.2, w.dt))
gone = lq.mop([1.0, 0.5, 0.0], 0.4)
C.ok("wet patch: after wiping the one on the floor the floor is dry; the press pump patch on the table remains", abs(gone - Vc) < 1e-6 and not O()["@liquid.floor_wet"] and O()["@liquid.n_patches"] == 1 and O()["@liquid.patches"][0]["surface"] == "table")

# ---------------- faucet ----------------
sp0 = O()["@liquid.spilled_l"]
push(w, "valve", 0.5, 0.5)
C.ok("faucet: turned on, water flows into the cup below", O()["faucet.flowing"] and O()["faucet.into"] == "cup3" and abs(O()["faucet.rate_lps"] - 0.1) < 1e-6 and w.visual_state["visible:faucet_stream"] is True,
     f"{O()['faucet.rate_lps']:.3f} L/s, {O()['cup3.volume_l'] * 1000:.0f} mL in the cup")
w.advance(steps(3.0, w.dt))
C.ok("faucet: once the cup is full it overflows and spills outside", abs(O()["cup3.volume_l"] - 0.25) < 1e-9 and O()["@liquid.spilled_l"] > sp0 + 0.05 and abs(O()["cup3.temp_c"] - 15) < 1.5,
     f"overflow {(O()['@liquid.spilled_l'] - sp0) * 1000:.0f} mL, water {O()['cup3.temp_c']:.1f} °C")
place(w, "cup3", [0.0, -0.2, 0.752]); w.advance(steps(0.2, w.dt))
sp1 = O()["@liquid.spilled_l"]; w.advance(steps(1.0, w.dt))
C.ok("faucet: with the cup moved away the water goes straight into the drain, no more spilling", O()["faucet.into"] == "sink" and O()["@liquid.spilled_l"] == sp1 and O()["sink.volume_l"] == 0.0 and O()["sink.received_l"] > 0.05)
push(w, "valve", -0.5, 0.5); w.advance(steps(0.1, w.dt))
C.ok("faucet: turned off, no water", not O()["faucet.flowing"] and w.visual_state["visible:faucet_stream"] is False)

# ---------------- always powered: no overload ----------------
w.command("kettle", "fill", liters=0.5, temp_c=20.0)
push(w, "klever", 0.15, 0.2); w.advance(steps(0.2, w.dt))
C.ok("power: the kettle heats (always powered)", O()["kettle.heating"] and O()["kettle.powered"])
push(w, "heat_sw", 0.09, 0.15); w.advance(steps(0.2, w.dt))
Tk = O()["kettle.temp_c"]; w.advance(steps(2.0, w.dt))
C.ok("power: a 1200 W heater switched on as well trips nothing; the kettle keeps heating", O()["kettle.powered"] and O()["kettle.heating"]
     and O()["kettle.lever_down"] and O()["heater2.on"] and O()["kettle.temp_c"] > Tk, f"{Tk:.2f} → {O()['kettle.temp_c']:.2f} °C")
push(w, "heat_sw", -0.09, 0.15); w.advance(steps(0.1, w.dt))
w.advance(steps(0.2, w.dt))
C.ok("power: with the heater off the kettle still heats", O()["kettle.heating"] and not O()["heater2.on"])

# ---------------- countable contents ----------------
r = w.command("pills", "take", compartment="mon", item="antihypertensive", by="robot")
C.ok("pill box: nothing can be taken with the lid closed", not r["ok"] and r["reason"] == "lid_closed" and O()["pills.total"] == 6)
push(w, "lid_mon", 0.3, 0.3); w.advance(steps(0.2, w.dt))
r = w.command("pills", "take", compartment="mon", item="antihypertensive", by="robot")
C.ok("pill box: lid open but the gripper is too far away to take anything", O()["pills.open"] == {"mon": True, "tue": False} and not r["ok"] and r["reason"] == "out_of_reach", f"lid {q(m, d, 'lid_mon'):.2f} rad")
hold(w, "grip", [-0.14, 0.3, 0.74], [1, 0, 0, 0], 0.05)
r = w.command("pills", "take", compartment="mon", item="antihypertensive", by="robot")
r2 = w.command("pills", "take", compartment="mon", item="antihypertensive", by="robot")
C.ok("pill box: the gripper above the cell opening takes 1 antihypertensive pill; taking again finds none", r["ok"] and not r2["ok"] and r2["reason"] == "empty" and O()["pills.counts"]["mon"] == {"antihypertensive": 0, "calcium": 2}
     and O()["pills.taken"] == {"robot": {"antihypertensive": 1}} and O()["pills.total"] == 5)
r = w.command("pills", "take", compartment="tue", by="robot")
r3 = w.command("pills", "take", compartment="mon", item="calcium", n=2, by="resident")
C.ok("pill box: Tuesday's cell is not open, nothing taken; the resident (no hand frame bound, so no distance check) takes 2 calcium pills from Monday", not r["ok"] and r["reason"] == "lid_closed" and r3["ok"]
     and O()["pills.taken"]["resident"] == {"calcium": 2} and O()["pills.total"] == 3 and len(O()["pills.log"]) == 6)
r = w.command("pills", "put", compartment="mon", item="calcium", n=1, by="resident")
C.ok("pill box: put 1 back", r["ok"] and O()["pills.counts"]["mon"]["calcium"] == 1 and O()["pills.total"] == 4)

# ---------------- wet patch evaporation (optional) ----------------
we = World(*build(XML), BIND, frames=FRAMES, fields={"liquid": {"evap_l_per_m2_h": 3600.0}})
we.fields["liquid"].spill([1.0, 0.5, 0.3], 0.01)
l0 = we.observables()["@liquid.patches"][0]["l"]
we.advance(steps(0.2, we.dt))
l1 = we.observables()["@liquid.patches"][0]["l"]
exp_l = l0 * math.exp(-3600.0 / 3600.0 * (1e-3 / 0.0015) * 0.2)           # dl/dt = −rate·area, area = l / film thickness
we.fields["liquid"].step(we.data.time, 60.0)                               # fast forward one minute
C.ok("wet patch: with an evaporation rate it dries by area and disappears when dry", abs(l1 - exp_l) / exp_l < 0.02 and we.observables()["@liquid.n_patches"] == 0, f"after 0.2 s {l1 * 1000:.2f} mL (theory {exp_l * 1000:.2f})")

# ---------------- binding errors ----------------
mk = lambda b: World(*build(XML), b, frames=FRAMES)
C.raises("binding: capacity larger than the cavity volume", lambda: mk([dict(name="c", type="LiquidContainer", bind=dict(opening="cup_opening"), params=dict(capacity_l=1.0))]), BindingError, ["capacity", "cavity"])
C.raises("binding: a kettle without an opening frame explains the contract", lambda: mk([dict(name="k", type="ElectricKettle", bind=dict(lever="klever", lever_spring="klever"))]), BindingError, ["opening", "frame"])

# ---------------- snapshot/restore ----------------
w = fresh()
m, d = w.model, w.data
w.advance(steps(0.4, w.dt))
w.command("kettle", "fill", liters=0.3, temp_c=90.0)
w.command("cup3", "fill", liters=0.2, temp_c=40.0)


def script(k):
    ts = k * w.dt + 1e-9            # seconds since the script started (+1e-9: a step on a boundary counts as reached)
    f = d.qfrc_applied
    f[dof(m, "klever")] = 0.15 if 0.1 <= ts < 0.3 else 0.0
    f[dof(m, "warm_sw")] = 0.09 if 0.2 <= ts < 0.36 else 0.0
    f[dof(m, "valve")] = 0.5 if 0.6 <= ts < 1 else -0.5 if 1.8 <= ts < 2.2 else 0.0
    f[dof(m, "pump_btn")] = 9.0 if 0.8 <= ts < 0.96 else 0.0
    f[dof(m, "lid_mon")] = 0.3 if 0.4 <= ts < 0.7 else 0.0
    if 1.2 <= ts < 2.6:                                # pick up the kettle and pour into the cup
        place(w, "kettle", pour_pose(85, 0.07, [0.1, 0, 0.801], 0.05), tilt_y(85))
    if 2.6 <= ts < 3.4:                               # then take the cup outside the table and empty it
        place(w, "cup", [1.0, 0.5, 0.5], tilt_y(120))
    if k == steps(1, w.dt):
        w.command("pills", "take", compartment="mon", by="resident")


K0 = steps(0.24, w.dt)
for k in range(K0):
    script(k); w.advance(1)
obs_same, qpos_same, back_same = roundtrip(w, lambda k: script(k + K0), steps(3.6, w.dt))
o = w.observables()
C.ok("replay: the events in the script actually happened", o["kettle.off_reason"] == "lifted" and o["cup.received_l"] > 0.1 and o["@liquid.floor_wet"] and o["pump.dispensed_l"] > 0 and o["pills.total"] == 5
     and o["cup3.volume_l"] == 0.25 and o["warmer.on"], dict(received=round(o["cup.received_l"], 3), patches=o["@liquid.n_patches"], spilled=round(o["@liquid.spilled_l"], 3)))
C.ok("replay: after restore, identical to the snapshot moment", back_same)
C.ok("replay: snapshot -> 3.6 s -> restore -> 3.6 s, public state and visual timeline bit-identical", obs_same)
C.ok("replay: qpos bit-identical", qpos_same)
# ---------------- contents carried by the flow (mix / attrs / kind) ----------------
XML2 = XML + """
<body name="apump" pos=".1 .1 0.95"><geom class="nc" type="box" size=".02 .02 .02" mass="1"/>
  <body name="apump_btn" pos="0 0 .03"><joint name="apump_btn" type="slide" axis="0 0 -1" range="0 0.02" stiffness="300" damping="3"/><geom class="nc" type="cylinder" size=".012 .005" mass="0.01"/></body></body>
"""
FRAMES2 = dict(FRAMES, apump_outlet={"body": "apump", "pos": [0, -0.1, 0]})
BIND2 = BIND + [dict(name="apump", type="AirPump", bind=dict(pump="apump_btn", outlet="apump_outlet"), params=dict(source="tank"))]
msum = lambda c: sum(c["mix"].values())


def fresh2(**kw):
    return World(*build(XML2), BIND2, frames=FRAMES2, **kw)


w = fresh2()
m, d = w.model, w.data
O = w.observables
lq = w.fields["liquid"]
cc = lq.s["c"]
w.advance(steps(0.1, w.dt))
C.ok("contents: a container starting with water is water, an empty container's mix is empty", O()["cup2.kind"] == "water" and O()["cup2.mix_ml"] == {"water": 200.0} and O()["cup2.attrs"] == {}
     and O()["cup.mix_ml"] == {} and O()["cup.attrs"] == {} and O()["cup.kind"] == "water")
lq.add("cup", 0.1, 60.0, kind="tea", attrs={"steep_s": 70.0})
w.advance(steps(0.01, w.dt))
C.ok("contents: 100 mL of tea (steep_s 70) added to an empty cup", O()["cup.kind"] == "tea" and O()["cup.mix_ml"] == {"tea": 100.0} and abs(O()["cup.attrs"]["steep_s"] - 70.0) < 1e-12)
T0 = O()["cup.temp_c"]
r = w.command("cup", "fill", liters=0.1, temp_c=22.0)
o = O()
C.ok("contents: adding 100 mL of plain water -> tea 100, water 100, steep_s volume weighted to 35; with equal amounts kind is the one there first (tea); amount and temperature computed as before",
     r["ok"] and abs(o["cup.mix_ml"]["tea"] - 100) < 1e-9 and abs(o["cup.mix_ml"]["water"] - 100) < 1e-9 and abs(o["cup.attrs"]["steep_s"] - 35.0) < 1e-9 and o["cup.kind"] == "tea"
     and abs(o["cup.volume_l"] - 0.2) < 1e-12 and list(o["cup.mix_ml"]) == ["tea", "water"] and o["cup.temp_c"] < T0,
     f"mix_ml={ {k: round(v, 3) for k, v in o['cup.mix_ml'].items()} }, steep_s={o['cup.attrs']['steep_s']:.3f}, kind={o['cup.kind']}")
r = w.command("cup3", "fill", liters=0.1, kind="juice")
C.ok("contents: the kind parameter of the fill command", O()["cup3.kind"] == "juice" and O()["cup3.mix_ml"] == {"juice": 100.0})
lq.remove("cup3", 1.0); w.advance(steps(0.01, w.dt))
C.ok("contents: once emptied, mix is empty and kind keeps its last value", O()["cup3.mix_ml"] == {} and O()["cup3.attrs"] == {} and O()["cup3.kind"] == "juice" and O()["cup3.volume_l"] == 0.0)
# after adding, removing and overflowing, sum(mix) == V
errs = [abs(msum(cc["cup"]) - cc["cup"]["V"])]
got = lq.remove("cup", 0.03); errs.append(abs(msum(cc["cup"]) - cc["cup"]["V"]))
ratio = cc["cup"]["mix"]["tea"] / cc["cup"]["mix"]["water"]
over = lq.add("cup", 0.2, 30.0, mix={"tea": 1.0, "milk": 3.0}, attrs={"steep_s": 10.0}); errs.append(abs(msum(cc["cup"]) - cc["cup"]["V"]))
mx = dict(cc["cup"]["mix"])
C.ok("contents: removal shrinks in proportion (attrs unchanged); mix is added in proportion and the overflow that does not fit is not counted; sum(mix) equals the amount at every step",
     max(errs) < 1e-9 and abs(got - 0.03) < 1e-12 and abs(ratio - 1.0) < 1e-9 and abs(over - 0.12) < 1e-9 and abs(cc["cup"]["V"] - 0.25) < 1e-12
     and abs(mx["tea"] - 0.105) < 1e-9 and abs(mx["water"] - 0.085) < 1e-9 and abs(mx["milk"] - 0.06) < 1e-9
     and abs(cc["cup"]["attrs"]["steep_s"] - (35.0 * 0.17 + 10.0 * 0.08) / 0.25) < 1e-9 and cc["cup"]["kind"] == "tea",
     f"largest error {max(errs):.1e}; mix={ {k: round(v * 1e3, 2) for k, v in mx.items()} } mL, steep_s={cc['cup']['attrs']['steep_s']:.2f}, overflow {over * 1e3:.0f} mL")
# boiling dry
lq.remove("cup", 0.22)
w.fields["heat"].set_power("cup", 4000.0, "test")
mid = None
for _ in range(400):
    w.advance(steps(0.1, w.dt))
    if mid is None and 0 < cc["cup"]["V"] < 0.02:
        mid = (abs(msum(cc["cup"]) - cc["cup"]["V"]), cc["cup"]["mix"]["tea"] / cc["cup"]["V"], cc["cup"]["V"])
    if cc["cup"]["V"] <= 0:
        break
w.fields["heat"].set_power("cup", 0.0, "test")
C.ok("contents: while boiling dry sum(mix) always equals the amount and the proportions stay; once dry, mix is empty", mid is not None and mid[0] < 1e-9 and abs(mid[1] - 0.42) < 1e-9 and cc["cup"]["V"] == 0.0 and cc["cup"]["mix"] == {}
     and w.advance(steps(0.01, w.dt)) is None and O()["cup.mix_ml"] == {} and O()["cup.attrs"] == {}, f"boiled down to {mid[2] * 1e3:.1f} mL: error {mid[0]:.1e}, tea fraction {mid[1]:.3f}" if mid else "intermediate state not seen")

# a teapot poured into two cups
w = fresh2()
m, d = w.model, w.data
O = w.observables
lq = w.fields["liquid"]
cc = lq.s["c"]
w.advance(steps(0.1, w.dt))
lq.add("kettle", 0.3, 80.0, kind="tea", attrs={"steep_s": 70.0})
hold(w, "kettle", pour_pose(85, 0.07, [0.1, 0, 0.801], 0.05), tilt_y(85), 1.2)
hold(w, "kettle", pour_pose(85, 0.07, [0.3, -0.2, 0.801], 0.05), tilt_y(85), 4.0)
place(w, "kettle", [-0.3, 0, 0.812]); w.advance(steps(0.2, w.dt))
o = O()
C.ok("contents: a pot of tea (steep_s 70) poured into two cups: both cups are tea with steep_s 70, and so is what stays in the pot; no water lost",
     o["cup.volume_l"] > 0.03 and o["cup3.volume_l"] > 0.03 and all(o[f"{n}.kind"] == "tea" and list(o[f"{n}.mix_ml"]) == ["tea"] and abs(o[f"{n}.attrs"]["steep_s"] - 70.0) < 1e-9
                                                                and abs(o[f"{n}.mix_ml"]["tea"] - o[f"{n}.volume_l"] * 1e3) < 1e-6 for n in ("cup", "cup3", "kettle"))
     and abs(o["cup.volume_l"] + o["cup3.volume_l"] + o["kettle.volume_l"] - 0.3) < 1e-9 and o["@liquid.spilled_l"] == 0.0,
     f"cup {o['cup.volume_l'] * 1e3:.0f} mL, cup 3 {o['cup3.volume_l'] * 1e3:.0f} mL, left in the pot {o['kettle.volume_l'] * 1e3:.0f} mL; steep_s = {o['cup.attrs'].get('steep_s')}, {o['cup3.attrs'].get('steep_s')}")
# air pump (AirPump): the water it gives is what is in its source
lq.remove("cup", 1.0)
push(w, "apump_btn", 9.0, 0.3); w.advance(steps(0.6, w.dt))
o = O()
C.ok("contents: water pressed by AirPump out of a container of plain water goes into the cup, and the cup holds water", abs(o["apump.dispensed_l"] - 0.07) < 1e-6 and o["apump.into"] == "cup" and o["cup.kind"] == "water"
     and list(o["cup.mix_ml"]) == ["water"] and abs(o["cup.mix_ml"]["water"] - 70.0) < 1e-3 and o["cup.attrs"] == {} and abs(o["tank.volume_l"] - 0.23) < 1e-6,
     f"output {o['apump.dispensed_l'] * 1e3:.1f} mL, in the cup {o['cup.mix_ml']}")
lq.set_contents("tank", {"tea": 1.0}, {"steep_s": 50.0})
push(w, "apump_btn", 9.0, 0.3); w.advance(steps(0.6, w.dt))
o = O()
C.ok("contents: with the source changed to tea (steep_s 50) and pressed again, the cup holds "
     "water 70 + tea 70, steep_s 25 (existing calls carry contents without changes)",
     abs(o["cup.mix_ml"]["water"] - 70.0) < 1e-3 and abs(o["cup.mix_ml"]["tea"] - 70.0) < 1e-3
     and abs(o["cup.attrs"]["steep_s"] - 25.0) < 1e-3 and o["tank.kind"] == "tea", f"in the cup { {k: round(v, 2) for k, v in o['cup.mix_ml'].items()} }, steep_s={o['cup.attrs']['steep_s']:.2f}")

# contents of wet patches: spilling, merging, evaporating
we = World(*build(XML), BIND, frames=FRAMES, fields={"liquid": {"evap_l_per_m2_h": 3600.0}})
le = we.fields["liquid"]
le.spill([1.0, 0.5, 0.3], 0.01, kind="tea", attrs={"steep_s": 70.0})
le.spill([1.0, 0.5, 0.3], 0.01)
ps = we.observables()["@liquid.patches"]
C.ok("patch contents: 10 mL of tea then 10 mL of plain water spilled at the same place merge into one patch: tea 10, water 10, steep_s 35", len(ps) == 1 and abs(ps[0]["l"] - 0.02) < 1e-12 and abs(ps[0]["mix"]["tea"] - 0.01) < 1e-12
     and abs(ps[0]["mix"]["water"] - 0.01) < 1e-12 and abs(ps[0]["attrs"]["steep_s"] - 35.0) < 1e-9, ps)
we.advance(steps(0.2, we.dt))
ps = we.observables()["@liquid.patches"]
C.ok("patch contents: after evaporation sum(mix) still equals the patch amount, proportions and attrs unchanged", len(ps) == 1 and ps[0]["l"] < 0.0199 and abs(sum(ps[0]["mix"].values()) - ps[0]["l"]) < 1e-12
     and abs(ps[0]["mix"]["tea"] - ps[0]["mix"]["water"]) < 1e-12 and abs(ps[0]["attrs"]["steep_s"] - 35.0) < 1e-9, f"left {ps[0]['l'] * 1e3:.2f} mL, mix={ps[0]['mix']}" if ps else "")
wp = fresh2()
wp.advance(steps(0.04, wp.dt))
lp = wp.fields["liquid"]
lp.add("cup", 0.1, 60.0, kind="tea", attrs={"steep_s": 70.0})
lp.add("cup", 0.1, 22.0)
hold(wp, "cup", [1.0, 0.5, 0.5], tilt_y(120), 2.5)
ps = wp.observables()["@liquid.patches"]
C.ok("patch contents: a half tea, half water cup emptied on the floor leaves a wet patch with the same contents", len(ps) == 1 and abs(ps[0]["l"] - 0.2) < 1e-6 and abs(ps[0]["mix"]["tea"] - 0.1) < 1e-6 and abs(ps[0]["mix"]["water"] - 0.1) < 1e-6
     and abs(sum(ps[0]["mix"].values()) - ps[0]["l"]) < 1e-9 and abs(ps[0]["attrs"]["steep_s"] - 35.0) < 1e-6, f"{ps[0]['l'] * 1e3:.0f} mL, mix={ps[0]['mix']}, attrs={ps[0]['attrs']}" if ps else "")

# ---------------- absorb: take part of a wet patch ----------------
wa = fresh2()
wa.advance(steps(0.04, wa.dt))
la = wa.fields["liquid"]
la.spill([2.0, 2.0, 0.3], 0.03, kind="tea", attrs={"steep_s": 60.0})          # A: radius 8 cm
la.spill([2.3, 2.0, 0.3], 0.01)                                               # B
la.spill([3.5, 2.0, 0.3], 0.02)                                               # C: out of range
la.spill([0.0, 0.2, 0.9], 0.005)                                              # D: on the table
ps = wa.observables()["@liquid.patches"]
sp0 = wa.observables()["@liquid.spilled_l"]
C.ok("absorb: fixture with three patches on the floor and one on the table, none merged", len(ps) == 4 and [q["surface"] for q in ps] == ["world", "world", "world", "table"], [(q["surface"], round(q["l"], 3)) for q in ps])
got, gmix, gattr = la.absorb([2.1, 2.0, 0.0], 0.35, 0.02)
ps = wa.observables()["@liquid.patches"]
film = 0.0015
C.ok("absorb: two patches in range hold 40 mL, limit 20 mL -> absorbed in proportion to their amounts (A gives 15, B 5); returns litres and contents (tea 15, water 5, steep_s weighted by the amount absorbed, 45)",
     abs(got - 0.02) < 1e-12 and abs(gmix["tea"] - 0.015) < 1e-12 and abs(gmix["water"] - 0.005) < 1e-12 and abs(gattr["steep_s"] - 45.0) < 1e-9
     and abs(ps[0]["l"] - 0.015) < 1e-12 and abs(ps[1]["l"] - 0.005) < 1e-12, f"absorbed {got * 1e3:.1f} mL, contents { {k: round(v * 1e3, 2) for k, v in gmix.items()} } mL, attrs={gattr}")
# grid model: floor patches report r = sqrt(wet area / pi) of their cells; the table patch is still a 1.5 mm disc
C.ok("absorb: absorbed patches get their radius recomputed from the water left and their contents reduced; patches out of range and on the table are untouched; the total spilled does not decrease",
     all(abs(q["r"] - (math.sqrt(q["a_wet"] / math.pi) if "gid" in q else math.sqrt(q["l"] * 1e-3 / (math.pi * film)))) < 1e-12 and abs(sum(q["mix"].values()) - q["l"]) < 1e-12 for q in ps) and ps[0]["mix"] == {"tea": ps[0]["l"]}
     and abs(ps[2]["l"] - 0.02) < 1e-15 and abs(ps[3]["l"] - 0.005) < 1e-15 and wa.observables()["@liquid.spilled_l"] == sp0 and abs(ps[0]["attrs"]["steep_s"] - 60.0) < 1e-12,
     f"radii {[round(q['r'] * 100, 2) for q in ps]} cm")
z0 = la.absorb([0.0, 0.2, 0.0], 0.3, 1.0)
far = la.absorb([5.0, 5.0, 0.0], 0.3, 1.0)
none = la.absorb([2.1, 2.0, 0.0], 0.35, 0.0)
C.ok("absorb: with z given, nothing more than 15 cm off in height is absorbed; no patch in range or a limit of 0 both return 0", z0 == (0.0, {}, {}) and far == (0.0, {}, {}) and none == (0.0, {}, {}) and wa.observables()["@liquid.n_patches"] == 4)
got2, gmix2, _ = la.absorb([2.1, 2.0, 0.0], 0.35, 1.0)
got3, gmix3, _ = la.absorb([0.0, 0.2], 0.3, 1.0)
ps = wa.observables()["@liquid.patches"]
C.ok("absorb: a limit above what is there -> everything is absorbed and emptied patches are deleted; without z the one on the table is absorbed too", abs(got2 - 0.02) < 1e-12 and abs(gmix2["tea"] - 0.015) < 1e-12 and abs(gmix2["water"] - 0.005) < 1e-12
     and abs(got3 - 0.005) < 1e-15 and len(ps) == 1 and abs(ps[0]["x"] - 3.5) < 1e-9 and abs(ps[0]["l"] - 0.02) < 1e-15, f"left: {len(ps)} patches")
la.spill([3.5, 2.0, 0.3], 0.0000005 + 0.01)
got4 = la.absorb([3.5, 2.0, 0.0], 0.1, 0.03 - 0.0000002)[0]
C.ok("absorb: a patch absorbed down to less than 0.001 mL is deleted", abs(got4 - (0.03 - 0.0000002)) < 1e-12 and wa.observables()["@liquid.n_patches"] == 0 and not wa.observables()["@liquid.floor_wet"])

# ---------------- snapshot replay with contents; old snapshots (without mix) ----------------
w = fresh2()
m, d = w.model, w.data
w.advance(steps(0.4, w.dt))
lq = w.fields["liquid"]
lq.add("kettle", 0.3, 90.0, kind="tea", attrs={"steep_s": 70.0})
w.command("cup", "fill", liters=0.05, temp_c=40.0)


def script2(k):
    ts = k * w.dt + 1e-9            # seconds since the script started (+1e-9: a step on a boundary counts as reached)
    f = d.qfrc_applied
    f[dof(m, "apump_btn")] = 9.0 if 0.2 <= ts < 0.5 else 0.0          # the air pump presses plain water into the cup once
    f[dof(m, "pump_btn")] = 9.0 if 0.8 <= ts < 0.96 else 0.0           # the press pump squirts onto the table
    if 1 <= ts < 2.2:                                              # the teapot pours into the cup
        place(w, "kettle", pour_pose(85, 0.07, [0.1, 0, 0.801], 0.05), tilt_y(85))
    if 2.2 <= ts < 3:                                             # the cup is taken outside the table and emptied
        place(w, "cup", [1.0, 0.5, 0.5], tilt_y(120))
    if k == steps(2.6, w.dt):
        lq.absorb([1.0, 0.5, 0.0], 0.5, 0.01)


K0 = steps(0.12, w.dt)
for k in range(K0):
    script2(k); w.advance(1)
obs_same, qpos_same, back_same = roundtrip(w, lambda k: script2(k + K0), steps(3.2, w.dt))
o = w.observables()
fl = [q for q in o["@liquid.patches"] if q["surface"] == "world"]
C.ok("replay (with contents): the events in the script actually happened: the cup gets water first and "
     "then tea, the wet patch on the floor holds tea and water, 10 mL of it absorbed",
     len(fl) >= 1 and fl[0]["mix"].get("tea", 0) > 0.05 and fl[0]["mix"].get("water", 0) > 0.05
     and abs(sum(fl[0]["mix"].values()) - fl[0]["l"]) < 1e-9 and 0 < fl[0]["attrs"]["steep_s"] < 70 and o["apump.dispensed_l"] > 0.05 and o["kettle.kind"] == "tea"
     and abs(o["@liquid.spilled_l"] - sum(q["l"] for q in o["@liquid.patches"]) - 0.01) < 1e-9,
     f"on the floor {fl[0]['l'] * 1e3:.0f} mL, mix={ {k: round(v * 1e3, 1) for k, v in fl[0]['mix'].items()} } mL, steep_s={fl[0]['attrs']['steep_s']:.1f}" if fl else "")
C.ok("replay (with contents): after restore, identical to the snapshot moment", back_same)
C.ok("replay (with contents): snapshot -> 3.2 s -> restore -> 3.2 s, public state (including kind / mix_ml / attrs and patch mix) and visual timeline bit-identical", obs_same)
C.ok("replay (with contents): qpos bit-identical", qpos_same)
st = w.capture_state()
before = w.observables()
for c in st["fields"]["liquid"]["c"].values():                       # fake an old snapshot from before contents existed: containers, patches and LiquidContainer's public state lack these items
    for k in ("mix", "attrs", "last_mix"):
        del c[k]
for q_ in st["fields"]["liquid"]["patches"]:
    del q_["mix"], q_["attrs"]
for n, b in st["behaviors"].items():
    if "mix_ml" in b:
        del b["kind"], b["mix_ml"], b["attrs"]
w.advance(steps(0.6, w.dt))
w.restore_state(st)
o0 = w.observables()                                                 # readable right after restore without a step
cc = w.fields["liquid"].s["c"]
filled = (all(c["mix"] == ({c["kind"]: c["V"]} if c["V"] > 0 else {}) and c["attrs"] == {} for c in cc.values())
          and all(q_["mix"] == {"water": q_["l"]} and q_["attrs"] == {} for q_ in o0["@liquid.patches"]))
w.advance(steps(0.01, w.dt))
o = w.observables()
C.ok("old snapshot (without mix): it restores and the public state is readable at once; each container's mix is filled in as {kind: amount}, patches as water; amounts, temperatures and patches as at snapshot time",
     all(o0[k] == before[k] for k in before if k.split(".")[-1] in ("volume_l", "temp_c", "received_l", "poured_out_l")) and o0["@liquid.spilled_l"] == before["@liquid.spilled_l"]
     and [(q_["x"], q_["y"], q_["l"], q_["r"]) for q_ in o0["@liquid.patches"]] == [(q_["x"], q_["y"], q_["l"], q_["r"]) for q_ in before["@liquid.patches"]]
     and filled
     and o["kettle.kind"] == "tea" and abs(o["kettle.mix_ml"]["tea"] - o["kettle.volume_l"] * 1e3) < 1e-9 and o0["kettle.mix_ml"] == {},
     f"kettle after restore: kind={o['kettle.kind']}, mix_ml={ {k: round(v, 1) for k, v in o['kettle.mix_ml'].items()} }; {len(o['@liquid.patches'])} wet patches")
# ---------------- weight of the liquid ----------------
# The liquid's mass (volume × density) is added live to the body holding the container: mass, CoM, inertia; the framework then brings
# MuJoCo's derived quantities up to date (World._flush_inertial).
import copy as _copy

from roboaide.behaviors.fields import DENSITY

G0 = 9.81
XM = """
<body name="mtable" pos="0 0 0.35"><geom type="box" size=".4 .4 .35" mass="30"/></body>
<body name="jug" pos="0 0 0.8005"><freejoint name="jug"/><geom type="cylinder" size=".06 .1" mass="0.5"/>
  <geom type="box" pos=".09 0 .03" size=".01 .01 .04" mass="0.05"/>
  <body name="jug_lid" pos="0 .06 .1"><joint name="jug_lid" type="hinge" axis="-1 0 0" range="0 2" damping="0.02"/><geom class="nc" type="cylinder" size=".06 .003" pos="0 -.06 .003" mass="0.02"/></body></body>
<body name="hand" mocap="true" pos="1.09 0 1.03"/>
<body name="jug2" pos="1 0 1"><freejoint name="jug2"/><geom type="cylinder" size=".06 .1" mass="0.5"/>
  <geom class="nc" type="box" pos=".09 0 .03" size=".01 .01 .04" mass="0.05"/></body>
<body name="plug" pos="-.3 0 0.715"><freejoint name="plug"/><geom type="box" size=".02 .02 .015" mass="0.03"/></body>
"""
FM = {"jug_opening": {"body": "jug", "pos": [0, 0, 0.1]}, "jug2_opening": {"body": "jug2", "pos": [0, 0, 0.1]}}
JUG = dict(capacity_l=1.8, radius=0.055, height=0.19)
BM = [dict(name="jug", type="LiquidContainer", bind=dict(opening="jug_opening"), params=JUG),
      dict(name="jug2", type="LiquidContainer", bind=dict(opening="jug2_opening"), params=JUG)]
wm = World(*build(XM, equality='<weld body1="hand" body2="jug2" anchor=".09 0 .03"/>', actuator='<motor joint="jug_lid" gear="2"/>'), BM, frames=FM)
m, d = wm.model, wm.data
lq = wm.fields["liquid"]
bj, bj2, bt = m.body("jug").id, m.body("jug2").id, m.body("mtable").id
M_EMPTY = 0.55
mass0 = m.body_mass.copy()


def support(w, body, other, n=200):
    """Normal contact force of body on other at rest (N), averaged over the last n steps."""
    mm, dd = w.model, w.data
    b, o = mm.body(body).id, mm.body(other).id
    buf, tot = np.zeros(6), 0.0
    for _ in range(n):
        w.advance(1)
        for i in range(dd.ncon):
            c = dd.contact[i]
            if {mm.geom_bodyid[c.geom1], mm.geom_bodyid[c.geom2]} == {b, o}:
                mujoco.mj_contactForce(mm, dd, i, buf)
                tot += buf[0]
    return tot / n


def grip(w, body, h_local):
    """Force the fixture applies to a free body held still by a weld (world frame, N) and torque about the handle point G (N·m), from
    qfrc_constraint: the three translations of the free joint are a world-frame force, the three rotations a torque about the body
    origin in body coordinates; τ_G = τ_O + (O − G) × F."""
    mm, dd = w.model, w.data
    b = mm.body(body).id
    v = int(mm.jnt_dofadr[mm.body_jntadr[b]])
    R = dd.xmat[b].reshape(3, 3)
    Gp = dd.xpos[b] + R @ np.asarray(h_local, float)
    F = dd.qfrc_constraint[v:v + 3].copy()
    return F, R @ dd.qfrc_constraint[v + 3:v + 6] + np.cross(dd.xpos[b] - Gp, F), Gp, R


def liquid_com_world(w, body, V_l, r=0.055, h=0.19, top_z=0.1):
    """Theory: CoM (world frame) of V_l litres of water in the cavity, upright: the cavity bottom is h below the mouth, the level is V/(πr²)."""
    b = w.model.body(body).id
    R = w.data.xmat[b].reshape(3, 3)
    lvl = V_l * 1e-3 / (math.pi * r * r)
    return w.data.xpos[b] + R @ np.array([0.0, 0.0, top_z - h + lvl / 2])


def mass_consistent(w):
    """For each body holding water: mass = empty original + the liquid mass of every container on it (bit-identical)."""
    f = w.fields["liquid"]
    return all(w.model.body_mass[e["bid"]] == e["orig"][0] + sum(f.liquid_kg(n) for n in e["names"]) if any(f.liquid_kg(n) > 0 for n in e["names"])
               else w.model.body_mass[e["bid"]] == e["orig"][0] for e in f._mb.values())


wm.advance(steps(1.0, wm.dt))
F_empty = support(wm, "jug", "mtable")
Fg0, Tg0, _, _ = grip(wm, "jug2", [.09, 0, .03])
C.ok("weight: the support force of the empty jug = weight of the empty jug and lid", abs(F_empty - (M_EMPTY + 0.02) * G0) / ((M_EMPTY + 0.02) * G0) < 0.02 and m.body_mass[bj] == mass0[bj],
     f"{F_empty:.3f} N (theory {(M_EMPTY + 0.02) * G0:.3f} N)")
wm.command("jug", "fill", liters=1.0, temp_c=20.0)
wm.command("jug2", "fill", liters=1.0, temp_c=20.0)
C.ok("weight: adding 1 L of water adds 1 kg to the body mass at once (written before the command returns)", abs(m.body_mass[bj] - (mass0[bj] + 1.0)) < 1e-12 and abs(m.body_mass[bj2] - (mass0[bj2] + 1.0)) < 1e-12,
     f"{mass0[bj]:.3f} → {m.body_mass[bj]:.3f} kg")
# derived quantities compared with the engine's own mj_setConst (computed on a copy of the model)
mc = _copy.deepcopy(m)
mujoco.mj_setConst(mc, mujoco.MjData(mc))
rel = {a: float(np.max(np.abs(getattr(m, a) - getattr(mc, a)) / np.maximum(np.abs(getattr(mc, a)), 1e-12)))
       for a in ("body_subtreemass", "body_invweight0", "dof_M0", "dof_invweight0", "dof_length", "actuator_acc0")}
bvh_err = float(np.abs(m.bvh_aabb - mc.bvh_aabb).max())
C.ok("weight: incrementally recomputed derived quantities (subtree mass, inverse weights, M0, dof_length, actuator_acc0, bounding volume tree) match mj_setConst", max(rel.values()) < 1e-9 and bvh_err < 1e-12,
     f"largest relative difference {max(rel.values()):.1e}, largest bounding box difference {bvh_err:.1e} m")
F_full = support(wm, "jug", "mtable")
C.ok("weight: a resting container with 1 L of water added pushes 9.81 N more on the table (±2%)", abs((F_full - F_empty) - 1.0 * G0) / G0 < 0.02, f"{F_empty:.3f} → {F_full:.3f} N, up {F_full - F_empty:.3f} N")
Fg1, Tg1, Gp, R2 = grip(wm, "jug2", [.09, 0, .03])
cl = liquid_com_world(wm, "jug2", 1.0)
dT_th = -np.cross(cl - Gp, np.array([0.0, 0.0, -1.0 * G0]))
dT = Tg1 - Tg0
C.ok("weight: held by the handle in a fixture, the grip torque difference between full and empty = water weight × horizontal distance from the water's CoM to the handle (±2%), and the force difference = 9.81 N",
     np.linalg.norm(dT - dT_th) / np.linalg.norm(dT_th) < 0.02 and abs((Fg1 - Fg0)[2] - G0) / G0 < 0.02,
     f"torque difference {np.linalg.norm(dT):.4f} N·m (theory {np.linalg.norm(dT_th):.4f}, horizontal distance {math.hypot(*(cl - Gp)[:2]) * 100:.1f} cm), force difference {(Fg1 - Fg0)[2]:.3f} N")
# When the CoM moves up or down a lot the bounding volume tree must follow: a stopper (a 4×4×3 cm block) put on the full jug's mouth must stay on the mouth, not sink in
wm.data.qpos[m.jnt_qposadr[m.joint("plug").id]:][:3] = [0, 0, 0.8005 + 0.1 + 0.015 + 0.01]
wm.data.qvel[m.jnt_dofadr[m.joint("plug").id]:][:6] = 0
mujoco.mj_forward(m, d)
wm.advance(steps(1.0, wm.dt))
pz = float(d.xpos[m.body("plug").id][2])
top = float(d.xpos[bj][2]) + 0.1
C.ok("weight: after the CoM changed, the collision bounding volume tree is recomputed: a "
     "stopper on the full jug's mouth stays there (does not sink into the body)",
     abs(pz - 0.015 - top) < 0.002, f"stopper bottom {(pz - 0.015 - top) * 1000:.2f} mm above the mouth")
d.qpos[m.jnt_qposadr[m.joint("plug").id]:][:3] = [-0.3, 0, 0.716]
mujoco.mj_forward(m, d)
# pour out half: hold at the tilt that "holds exactly 0.5 L" for 3 s, then put it back on the table
lo_, hi_ = 0.0, math.pi / 2
for _ in range(60):
    mid = (lo_ + hi_) / 2
    lo_, hi_ = (mid, hi_) if retained(0.055, 0.19, mid) * 1e3 > 0.5 else (lo_, mid)
th = hi_
hold(wm, "jug", [0, 0, 1.15], [math.cos(th / 2), 0, math.sin(th / 2), 0], 3.0)
place(wm, "jug", [0, 0, 0.8005])
wm.advance(steps(0.6, wm.dt))
V = lq.volume("jug")
F_half = support(wm, "jug", "mtable")
C.ok("weight: after pouring out half, the liquid mass halves and the support force exceeds the empty jug's only by half the water weight (±2%)",
     abs(V - 0.5) < 0.002 and abs(m.body_mass[bj] - (mass0[bj] + V)) < 1e-12 and abs((F_half - F_empty) - V * G0) / (V * G0) < 0.02,
     f"left {V * 1000:.1f} mL, body {m.body_mass[bj]:.4f} kg, support force {F_half - F_empty:.3f} N above empty (theory {V * G0:.3f})")
spill = sum(q_["l"] for q_ in lq.s["patches"])
C.ok("weight: poured water becomes wet patches, which add no mass: total model mass = original + water in the two jugs",
     spill > 0.45 and abs(m.body_mass.sum() - (mass0.sum() + lq.liquid_kg("jug") + lq.liquid_kg("jug2"))) < 1e-9 and mass_consistent(wm),
     f"wet patches {spill * 1000:.0f} mL")
r_ = wm.command("jug", "drink", liters=V)
C.ok("weight: once drunk empty, body mass, CoM and inertia return bit for bit to the empty jug's original values", lq.volume("jug") == 0 and m.body_mass[bj] == mass0[bj]
     and np.array_equal(m.body_ipos[bj], build(XM)[0].body_ipos[bj]) and np.array_equal(m.body_inertia[bj], build(XM)[0].body_inertia[bj]))
wm.command("jug", "fill", liters=0.5, temp_c=20.0, kind="milk")
C.ok("weight: density follows the contents: adding 0.5 L of milk adds 0.515 kg", abs(m.body_mass[bj] - mass0[bj] - 0.5 * DENSITY["milk"] * 1e-3) < 1e-12, f"{m.body_mass[bj] - mass0[bj]:.4f} kg")
# Dynamics: a cup with water added at run time and a cup compiled from XML with the same mass, CoM and inertia tumble for 1 s in
# zero gravity along the same trajectory.
# By default a cup whose CoM is at the origin and whose inertia axes align with the body frame compiles as a "simple body" (the engine
# compiles its M into a diagonal sparse structure that cannot change at run time): such a cup gets only mass and principal inertia, its
# CoM stays (approximation); a cup with simple="false" in the model has its CoM follow the water. Both match their compiled counterparts
def tumble(simple_attr):
    XD = f'<body name="c" pos="0 0 1" {simple_attr}><freejoint name="c"/><geom type="cylinder" size=".04 .05" mass=".25"/></body>'
    ma, da = build(XD)
    simple0 = int(ma.body_simple[1])
    World(ma, da, [dict(name="c", type="LiquidContainer", bind=dict(opening="c_opening"), params=dict(capacity_l=0.3, radius=0.035, height=0.09, volume_l=0.15))],
          frames={"c_opening": {"body": "c", "pos": [0, 0, 0.05]}})
    fmt = lambda a: " ".join(repr(float(x)) for x in a)
    mb, db = build(XD.replace('<freejoint name="c"/>', f'<freejoint name="c"/><inertial mass="{float(ma.body_mass[1])!r}" pos="{fmt(ma.body_ipos[1])}" '
                                                        f'quat="{fmt(ma.body_iquat[1])}" diaginertia="{fmt(ma.body_inertia[1])}"/>'))
    mc = _copy.deepcopy(ma)
    mujoco.mj_setConst(mc, mujoco.MjData(mc))
    rel = max(float(np.max(np.abs(getattr(ma, a) - getattr(mc, a)) / np.maximum(np.abs(getattr(mc, a)), 1e-12)))
              for a in ("body_subtreemass", "body_invweight0", "dof_M0", "dof_invweight0", "dof_length", "bvh_aabb"))
    for mm, dd in ((ma, da), (mb, db)):
        mm.opt.gravity[:] = 0
        dd.qvel[:] = [0.3, 0.0, 1.0, 2.0, -3.0, 5.0]
        mujoco.mj_forward(mm, dd)
    for _ in range(steps(1.0, ma.opt.timestep)):
        mujoco.mj_step(ma, da)
        mujoco.mj_step(mb, db)
    return max(float(np.abs(da.qpos - db.qpos).max()), rel), simple0, float(ma.body_mass[1]), float(ma.body_ipos[1][2])


e1, s1, m1, z1 = tumble("")
e2, s2, m2, z2 = tumble('simple="false"')
C.ok("weight: dynamics match a model compiled with the same inertial parameters in XML (a half-full cup tumbling 1 s in zero gravity, "
     "pose difference < 1e-9; derived quantities vs mj_setConst relative difference < 1e-9); a simple-body cup keeps its CoM, "
     "a simple=\"false\" cup's CoM moves down with the water",
     e1 < 1e-9 and e2 < 1e-9 and s1 == 1 and s2 == 0 and abs(m1 - 0.4) < 1e-12 and abs(m2 - 0.4) < 1e-12 and z1 == 0.0 and z2 < -0.005,
     f"simple body: difference {e1:.1e}, CoM z {z1 * 1000:.1f} mm; simple=false: difference {e2:.1e}, CoM z {z2 * 1000:.1f} mm")
# Snapshot replay: pouring, filling and drinking included; inertial parameters and derived quantities are bit-identical too
wr = World(*build(XM, equality='<weld body1="hand" body2="jug2" anchor=".09 0 .03"/>', actuator='<motor joint="jug_lid" gear="2"/>'), BM, frames=FM)
wr.advance(steps(0.2, wr.dt))
wr.command("jug", "fill", liters=1.2, temp_c=60.0)
IA = ("body_mass", "body_ipos", "body_iquat", "body_inertia", "body_subtreemass", "body_invweight0", "dof_M0", "dof_invweight0", "dof_length", "actuator_acc0", "bvh_aabb")
grab = lambda: {a: getattr(wr.model, a).copy() for a in IA}


def mscript(k):
    ts = k * wr.dt + 1e-9            # seconds since the script started (+1e-9: a step on a boundary counts as reached)
    if k == steps(0.1, wr.dt):
        wr.command("jug2", "fill", liters=0.7, temp_c=30.0)
    if 0.2 <= ts < 1.4:
        place(wr, "jug", [0, 0, 1.15], tilt_y(70))
    if k == steps(1.4, wr.dt):
        place(wr, "jug", [0, 0, 0.8005])
    if k == steps(1.8, wr.dt):
        wr.command("jug2", "drink", liters=0.3)


st = wr.capture_state()
A0 = grab()
for k in range(steps(2.4, wr.dt)):
    mscript(k); wr.advance(1)
A1, q1, o1 = grab(), wr.data.qpos.copy(), json.dumps(wr.observables(), sort_keys=True, default=float)
wr.restore_state(st)
A0b = grab()
for k in range(steps(2.4, wr.dt)):
    mscript(k); wr.advance(1)
A2, q2, o2 = grab(), wr.data.qpos.copy(), json.dumps(wr.observables(), sort_keys=True, default=float)
C.ok("weight: snapshot -> pour/fill/drink for 2.4 s -> restore -> run again: inertial parameters and derived quantities after restore are bit-identical to the snapshot, both runs end bit-identical, and so do qpos and public state",
     all(np.array_equal(A0[a], A0b[a]) and np.array_equal(A1[a], A2[a]) for a in IA) and np.array_equal(q1, q2) and o1 == o2 and A1["body_mass"][bj] != A0["body_mass"][bj],
     f"jug {A0['body_mass'][bj]:.3f} → {A1['body_mass'][bj]:.3f} kg")
C.ok("weight: in the replayed world the mass is consistent at every step of pouring", mass_consistent(wr))

# Whole S01 room: the existing water containers gain weight without changing their bindings; with sleep on, resting water containers still fall asleep
from benchmark.s01 import bindings, room
from roboaide.physics import speed
from roboaide.physics.model import build as build_world

scene = room.build(state="lying")
resident = room.make_resident("lying")
ms, ds = build_world(scene, [resident])
room.apply_state(ms, ds, resident, "lying")
mujoco.mj_forward(ms, ds)
bnd, frs, fls, _ = bindings.make(ms, ds)
ws = World(ms, ds, bnd, frames=frs, fields=fls)
lqs = ws.fields["liquid"]
rows = []
for body, e in lqs._mb.items():
    for n in e["names"]:
        cap = ws.behaviors[n].p["capacity_l"]
        rows.append((n, e["orig"][0], lqs.s["c"][n]["V"], float(ms.body_mass[e["bid"]]), e["orig"][0] + cap * lqs.rho.get(lqs.s["c"][n]["kind"], 1000.0) * 1e-3, cap))
reg = {n for e in lqs._mb.values() for n in e["names"]}
C.ok("weight (S01): every existing water container automatically gains weight by its water amount (no binding changes)", len(rows) >= 4 and reg == {n for n in lqs.static if not lqs.static[n]["drain"]} and mass_consistent(ws),
     "; ".join(f"{n} empty {m0_:.3f} / now {v_:.2f} L {mn_:.3f} / full {c_:.1f} L {mf_:.3f} kg" for n, m0_, v_, mn_, mf_, c_ in rows))
speed.setup(ms, ds)
ms.opt.sleep_tolerance = speed.SLEEP_TOL
for _ in range(steps(3.0, ms.opt.timestep)):
    resident.hold(); room.hold(ms, ds); speed.step(ms, ds); ws.step()
C.ok("weight (S01): with sleep on for 3 s, the resting water containers are all asleep", all(int(ds.body_awake[e["bid"]]) == 0 for e in lqs._mb.values()),
     f"awake kinematic trees {int(ds.ntree_awake)} (of {ms.ntree})")

# body_collide and mj_setConst: if someone calls mj_setConst while collision is off (e.g. a full recompute when a tree has actuators),
# the body-level collision masks are recomputed to 0; switching collision on again must restore the body-level ones too, or nothing collides
mk_, dk_ = build('<body name="slab" pos="0 0 0.3"><geom type="box" size=".2 .2 .02" mass="1"/></body>'
                 '<body name="blk" pos="0 0 0.5"><freejoint name="blk"/><geom type="box" size=".03 .03 .03" mass=".2"/></body>')
wk = World(mk_, dk_, [])
coll = wk.writer("body_collide", "blk", "test")
coll(False)
mujoco.mj_setConst(mk_, mujoco.MjData(mk_))
zeroed = int(mk_.body_contype[mk_.body("blk").id]) == 0
coll(True)
wk.advance(steps(1.2, wk.dt))
zb = float(dk_.xpos[mk_.body("blk").id][2])
C.ok("body_collide: after mj_setConst with collision off (body-level masks recomputed to 0), switching it on again still gives contact: the block lands on the slab", zeroed and abs(zb - (0.32 + 0.03)) < 0.002,
     f"block centre z = {zb:.4f} m (slab top 0.32 m + half height 0.03 m)")

C.done()
