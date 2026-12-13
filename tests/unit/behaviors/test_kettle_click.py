"""Electric kettle click (functional plan step 5): each move of the switch is a "click" sound event at the kettle, including the
automatic switch-off when the water boils.
Run: MUJOCO_GL=egl .venv/bin/python tests/unit/behaviors/test_kettle_click.py"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import World
from tests.helpers import steps
from tests.unit.behaviors.rig import Check, build, push, q

C = Check("electric kettle click")
XML = """
<body name="kbase" pos="0 0 0.705"><geom type="box" size=".08 .08 .005" mass="0.3"/></body>
<body name="kettle" pos="0 0 0.811"><freejoint name="kettle"/><geom type="cylinder" size=".075 .1" mass="0.8"/>
  <body name="klever" pos="-.08 0 .05"><joint name="klever" type="hinge" axis="0 1 0" range="0 0.4" damping="0.02"/><geom class="nc" type="box" size=".015 .008 .004" mass="0.01"/></body></body>
"""
FRAMES = {"kettle_opening": {"body": "kettle", "pos": [0, 0, 0.1]}}
B = [dict(name="kettle", type="ElectricKettle", bind=dict(opening="kettle_opening", lever="klever", lever_spring="klever", base_contact=["kettle", "kbase"]),
          params=dict(volume_l=0.3, temp_c=96.0))]
m, d = build(XML)
w = World(m, d, B, frames=FRAMES)
O, snd = w.observables, w.fields["sound"]
w.advance(steps(0.6, w.dt))
C.ok("at rest: off, silent", not O()["kettle.heating"] and snd.events() == [])
push(w, "klever", 0.3, 0.2)
w.advance(steps(0.2, w.dt))
ev = snd.events(kind="click")
C.ok("switched on: heating, one click at the kettle's opening", O()["kettle.heating"] and len(ev) == 1 and ev[0]["source"] == "kettle"
     and abs(ev[0]["pos"][2] - (d.body("kettle").xpos[2] + 0.1)) < 0.01 and ev[0]["loudness_db"] == 55.0, ev)
t_on = ev[0]["t"]
w.advance(int(20.0 / m.opt.timestep))
ev = snd.events(kind="click")
C.ok("the water boils: it switches itself off, the lever springs back, and a second click is heard at that moment",
     O()["kettle.off_reason"] == "boil" and not O()["kettle.heating"] and q(m, d, "klever") < 0.05 and len(ev) == 2
     and abs(ev[1]["t"] - O()["kettle.last_off_time"]) < 0.02, [(e["t"], e["kind"]) for e in ev])
C.ok("any_sound(kind=click) since the switch-on finds the click-off", snd.any_sound(kind="click", since=t_on + 0.5, source="kettle"))
push(w, "klever", 0.3, 0.2)
w.advance(steps(0.2, w.dt))
push(w, "klever", -0.3, 0.2)
w.advance(steps(0.4, w.dt))
C.ok("on and off again by hand: two more clicks", len(snd.events(kind="click")) == 4 and not O()["kettle.heating"], len(snd.events(kind="click")))
C.done()
