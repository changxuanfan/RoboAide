"""A kettle bound with a spout pours from the spout, generically for any water vessel (SpoutPour): tipped towards the spout, water
leaves over the spout's lip once the surface passes it, and stops when it is set upright again; the same kettle without a spout frame pours over its rim only, and only once it is tipped much further.
Run: MUJOCO_GL=egl .venv/bin/python tests/unit/behaviors/test_kettle_spout.py"""
import math
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import World
from tests.helpers import steps
from tests.unit.behaviors.rig import Check, build

C = Check("kettle spout")
XML = """
<body name="kettle" pos="0 0 1.0"><freejoint name="kettle"/><geom type="cylinder" size=".075 .1" mass="0.8"/>
  <body name="klever" pos="-.08 0 .05"><joint name="klever" type="hinge" axis="0 1 0" range="0 0.4" damping="0.02"/><geom class="nc" type="box" size=".015 .008 .004" mass="0.01"/></body></body>
"""
FRAMES = {"kettle_opening": {"body": "kettle", "pos": [0, 0, 0.1]},
          "kettle_spout_tip": {"body": "kettle", "pos": [0.085, 0, 0.07]}, "kettle_spout_root": {"body": "kettle", "pos": [0.07, 0, 0.065]}}
PARAMS = dict(volume_l=1.0, temp_c=22.0, capacity_l=1.5, radius=0.065, height=0.18)


def kettle(spout):
    bind = dict(opening="kettle_opening", lever="klever", lever_spring="klever")
    if spout:
        bind.update(spout="kettle_spout_tip", root="kettle_spout_root")
    m, d = build(XML)
    m.opt.gravity[:] = 0.0                               # held in the hand: the pose is set, nothing falls
    w = World(m, d, [dict(name="kettle", type="ElectricKettle", bind=bind, params=PARAMS)], frames=FRAMES)
    return m, d, w


def tip(m, d, w, deg):
    a = math.radians(deg) / 2                            # about y: the spout (+x) goes down
    d.qpos[3:7] = [math.cos(a), 0.0, math.sin(a), 0.0]
    d.qvel[:] = 0.0
    w.advance(steps(1.0, w.dt))
    return w.observables()


m, d, w = kettle(True)
o = tip(m, d, w, 30)
C.ok("tipped 30 deg: the surface is below the spout lip, nothing pours", not o["kettle.pouring"] and o["kettle.poured_out_l"] == 0.0, o["kettle.head_mm"])
o = tip(m, d, w, 55)
C.ok("tipped 55 deg: it pours from the spout, not over the rim", o["kettle.spout_pouring"] and o["kettle.spout_out_l"] > 0.01 and o["kettle.rim_out_l"] == 0.0
     and abs(o["kettle.poured_out_l"] - o["kettle.spout_out_l"]) < 1e-9, (o["kettle.spout_out_l"], o["kettle.rim_out_l"]))
out = o["kettle.poured_out_l"]
o = tip(m, d, w, 0)
C.ok("set upright: it stops", not o["kettle.pouring"] and abs(o["kettle.poured_out_l"] - out) < 1e-9)
m, d, w = kettle(False)
o = tip(m, d, w, 55)
C.ok("without a spout frame, at 55 deg nothing leaves (the rim is higher than the lip)", o["kettle.poured_out_l"] == 0.0, o["kettle.poured_out_l"])
C.done()
