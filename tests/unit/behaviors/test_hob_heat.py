"""Hob zone heat (functional plan step 5): a Heater with power_level reads an induction hob's zone level (0-9) and pan detection from
list observables (index = zone), heats the pot standing on that zone through the heat field, draws its watts, and its glow follows
the level.
Run: MUJOCO_GL=egl .venv/bin/python tests/unit/behaviors/test_hob_heat.py"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import BindingError, World
from roboaide.behaviors.core import Behavior, Obs, register
from tests.helpers import steps
from tests.unit.behaviors.rig import Check, build

C = Check("hob zone heat (Heater with power_level)")


@register
class _TestHob(Behavior):
    """stand-in for a room's hob: level and pan-detected lists, set by the test"""
    inputs, outputs, params = {}, {}, {}
    observables = dict(levels=Obs("list", "", "zone levels 0-9"), active=Obs("list", "", "zone heating (pan found)"))

    def setup(self, info):
        self.s.update(levels=[0, 0, 0, 0], active=[False] * 4)

    def step(self, inp, dt):
        return {}


XML = """
<body name="hob" pos="0 0 0.9"><geom type="box" size=".3 .25 .003" mass="5"/></body>
<body name="pot" pos="-.15 -.1 0.9555"><freejoint name="pot"/><geom type="cylinder" size=".09 .052" mass="1.0"/></body>
<body name="pot2" pos=".15 .1 0.9555"><freejoint name="pot2"/><geom type="cylinder" size=".09 .052" mass="1.0"/></body>
"""
FRAMES = {"zone0": {"body": "hob", "pos": [-0.15, -0.1, 0.003]}, "zone3": {"body": "hob", "pos": [0.15, 0.1, 0.003]},
          "pot_opening": {"body": "pot", "pos": [0, 0, 0.052]}, "pot2_opening": {"body": "pot2", "pos": [0, 0, 0.052]}}
POT = dict(capacity_l=2.0, radius=0.085, height=0.1, volume_l=1.0, temp_c=20.0)
ZONE = lambda k: dict(name=f"hob_zone{k}", type="Heater", bind=dict(power_level="hob.levels", switch="hob.active", surface=f"zone{k}"),
                      params=dict(watts=1800.0, radius=0.1, height=0.03, index=k))
B = [dict(name="hob", type="_TestHob"), ZONE(0), ZONE(3),
     dict(name="pot", type="LiquidContainer", bind=dict(opening="pot_opening"), params=POT),
     dict(name="pot2", type="LiquidContainer", bind=dict(opening="pot2_opening"), params=POT)]
m, d = build(XML)
w = World(m, d, B, frames=FRAMES)
O, hob = w.observables, w.behaviors["hob"]
w.advance(steps(1.0, w.dt))
C.ok("all zones at 0: no output, no draw, no glow", O()["hob_zone0.output_w"] == 0.0 and O()["hob_zone3.output_w"] == 0.0
     and w.visual_state.get("emission:hob_zone0", 0.0) in (0.0, [0.0]))
hob.s["levels"][0], hob.s["active"][0] = 9, True
w.advance(steps(0.2, w.dt))
T0 = O()["pot.temp_c"]
w.advance(int(30.0 / m.opt.timestep))
dT = O()["pot.temp_c"] - T0
C.ok("zone 0 at level 9 with a pan: 1800 W, glow 1.0, the pot on it warms; the other pot does not",
     abs(O()["hob_zone0.output_w"] - 1800.0) < 1e-6 and abs(O()["hob_zone0.level"] - 1.0) < 1e-9 and dT > 5.0 and abs(O()["pot2.temp_c"] - 20.0) < 0.05,
     f"+{dT:.1f} °C in 30 s, pot2 {O()['pot2.temp_c']:.2f} °C")
hob.s["levels"][0] = 3
w.advance(steps(0.2, w.dt))
C.ok("level 3: a third of the power (600 W), glow 0.33", abs(O()["hob_zone0.output_w"] - 600.0) < 1e-6 and abs(O()["hob_zone0.level"] - 1 / 3) < 1e-9)
hob.s["active"][0] = False
w.advance(steps(0.2, w.dt))
C.ok("pan lifted (zone not active): no output although the level is still set", O()["hob_zone0.output_w"] == 0.0 and not O()["hob_zone0.on"])
hob.s["levels"][3], hob.s["active"][3] = 5, True
w.advance(steps(0.2, w.dt))
C.ok("zone 3 reads its own list position (index 3): 1000 W", abs(O()["hob_zone3.output_w"] - 1000.0) < 1e-6 and O()["hob_zone0.output_w"] == 0.0)
bad = [dict(name="hob", type="_TestHob"), dict(name="z", type="Heater", bind=dict(power_level="hob.levels", surface="zone0"), params=dict(watts=100.0))]
C.raises("a list observable without index: binding error", lambda: World(*build(XML), bad, frames=FRAMES).advance(50), BindingError, ["index"])
C.done()
