"""Battery power (no cords or plugs in the home; every device is battery-powered and only its switch matters).
The power field always has the source "battery": a root with no rating, so it never trips and has no load_w / tripped quantities.
FanHeater, Lamp, OxygenConcentrator, ElectricKettle and Television connect to it by default; a device on it is powered exactly while
its own switch is on, whatever happens to the mains. socket=None still means "through a Plug" and the mains, Socket and Plug types
stay as library types (tests/unit/behaviors/test_electrical.py).
Run: MUJOCO_GL=egl .venv/bin/python tests/unit/behaviors/test_battery_power.py"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import World
from roboaide.behaviors import devices as T
from roboaide.behaviors.fields import BATTERY
from tests.unit.behaviors.rig import Check, build, push

C = Check("battery power")
XML = """
<body name="wall" pos="0 0 1"><geom class="nc" type="box" size=".05 .5 .5" mass="1"/>
  <body name="rocker" pos=".06 0 0"><joint name="rocker" type="hinge" axis="0 1 0" range="-0.105 0.105" damping="0.05" frictionloss="0.02"/><geom class="nc" type="box" size=".003 .01 .015" mass="0.01"/></body>
  <body name="rocker_m" pos=".06 .2 0"><joint name="rocker_m" type="hinge" axis="0 1 0" range="-0.105 0.105" damping="0.05" frictionloss="0.02"/><geom class="nc" type="box" size=".003 .01 .015" mass="0.01"/></body>
</body>
"""
R = lambda n: dict(name=n, type="BistableRocker", bind=dict(joint=n, spring=n, damping=n, frictionloss=n))
BIND = [R("rocker"), R("rocker_m"),
        # default socket: battery. Three 5 kW "lamps" on one switch: 15 kW, far past the 8 kW mains rating
        *[dict(name=f"lamp{i}", type="Lamp", bind=dict(switch=["rocker.on"], light=f"bulb{i}"), params=dict(zones={"room": 50.0}, watts=5000.0)) for i in range(3)],
        dict(name="lamp_m", type="Lamp", bind=dict(switch=["rocker_m.on"], light="bulb_m"), params=dict(socket="mains", zones={"room": 50.0}, watts=10.0))]

C.ok("defaults: FanHeater, Lamp, OxygenConcentrator, ElectricKettle and Television connect to the battery",
     all(getattr(T, c).params["socket"][0] == BATTERY for c in ("FanHeater", "Lamp", "OxygenConcentrator", "ElectricKettle", "Television")),
     {c: getattr(T, c).params["socket"][0] for c in ("FanHeater", "Lamp", "OxygenConcentrator", "ElectricKettle", "Television")})
h = {b["type"]: b for b in T.bindings_heater()}
o = {b["type"]: b for b in T.bindings_oxygen(bottle=None, cannula=None)}
C.ok("binding helpers: heater and oxygen concentrator default to the battery and bind no Plug",
     h["FanHeater"]["params"]["socket"] == BATTERY and "Plug" not in h and o["OxygenConcentrator"]["params"]["socket"] == BATTERY and "Plug" not in o)
fx = [dict(node="s1", face="s1_face", seat="s1_seat", weld="w1")]
hp = {b["type"]: b for b in T.bindings_heater(fixtures=fx)}
C.ok("binding helpers: with plug fixtures the heater goes through its Plug (socket None), as before", hp["FanHeater"]["params"]["socket"] is None and "Plug" in hp)

m, d = build(XML)
w = World(m, d, BIND)
O, pw = w.observables, w.fields["power"]
w.advance(100)
C.ok("the power field has the battery source: a root with no rating and no load / trip quantities",
     BATTERY in pw.s["n"] and pw.parent(BATTERY) is None and pw.s["n"][BATTERY][3] is None
     and "@power.battery.powered" in O() and "@power.battery.load_w" not in O() and "@power.battery.tripped" not in O())
C.ok("switched off, battery lamps are powered but dark, and nothing is on the mains",
     all(O()[f"lamp{i}.powered"] and not O()[f"lamp{i}.lit"] for i in range(3)) and O()["@power.mains.load_w"] == 0.0)
push(w, "rocker", 0.09, 0.15); w.advance(300)
C.ok("switched on, the three 5 kW battery lamps light and nothing trips (15 kW, mains rated 8 kW)",
     all(O()[f"lamp{i}.lit"] for i in range(3)) and not O()["@power.mains.tripped"] and O()["@power.mains.load_w"] == 0.0)
push(w, "rocker_m", 0.09, 0.15); w.advance(300)
C.ok("a lamp bound to the mains still counts on the mains", O()["lamp_m.lit"] and abs(O()["@power.mains.load_w"] - 10.0) < 1e-6, O()["@power.mains.load_w"])
pw.set_on("mains", False); w.advance(300)
C.ok("a mains power cut leaves the battery lamps lit and darkens the mains lamp",
     all(O()[f"lamp{i}.lit"] for i in range(3)) and not O()["lamp_m.lit"] and not O()["lamp_m.powered"])
pw.set_on("mains", True)
push(w, "rocker", -0.09, 0.15); w.advance(300)
C.ok("switched off again, the battery lamps go dark: only the switch matters", all(not O()[f"lamp{i}.lit"] and O()[f"lamp{i}.powered"] for i in range(3)))

w2 = World(*build(XML), BIND[:3], fields={"power": {"sources": {"mains": {"max_w": 3000.0}}}})
w2.advance(10)
C.ok("a configuration that names only its own sources still has the battery", BATTERY in w2.fields["power"].s["n"] and w2.observables()["lamp0.powered"])
C.done()
