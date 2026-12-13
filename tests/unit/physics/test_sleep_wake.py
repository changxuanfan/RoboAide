"""Nothing stays asleep in mid-air after its pose was written (MuJoCo 4.1, body sleep on). MuJoCo wakes a sleeping tree, and its island,
when a write changes its qpos or qvel; a hold does not: a pose written back unchanged every step at zero velocity lets the tree fall
asleep under it, and when the writing stops the tree stays asleep where it was held. physics.speed.wake is the one wake-up for code
that writes the state and steps on; the behaviour layer calls it when a joint_qpos hold ends. A box held 5 cm above a table and let go
must land within 0.5 s.
Run: .venv/bin/python tests/unit/physics/test_sleep_wake.py"""
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import World
from roboaide.behaviors.core import Behavior, Out, register
from roboaide.physics import speed
from tests.unit.behaviors.rig import Check

C = Check("woken after a state write: nothing hovers asleep")
DT = 0.001
REST_Z = 0.47           # the box's centre resting on the table (table top 0.42, half height 0.05)
HELD_Z = REST_Z + 0.05
XML = f"""<mujoco><option timestep="{DT}"><flag sleep="enable"/></option><worldbody>
<geom name="table" type="box" size="0.5 0.5 0.02" pos="0 0 0.4"/>
<body name="box" pos="0 0 {REST_Z}"><freejoint name="box_free"/><geom type="box" size="0.05 0.05 0.05" mass="0.5"/></body>
</worldbody></mujoco>"""


def world():
    m = mujoco.MjModel.from_xml_string(XML)
    return m, mujoco.MjData(m)


def steps(m, d, seconds, w=None, write=None):
    for _ in range(int(round(seconds / DT))):
        if write is not None:
            write(d)
        mujoco.mj_step(m, d)
        if w is not None:
            w.step()


def hold(d):                                    # the box held 5 cm above the table at zero velocity
    d.qpos[2] = HELD_Z
    d.qvel[:] = 0.0


def landed(d):
    return abs(float(d.qpos[2]) - REST_Z) < 0.002


# what MuJoCo does by itself
m, d = world()
steps(m, d, 2.0)
C.ok("the box falls asleep on the table", d.tree_asleep[0] >= 0, int(d.tree_asleep[0]))
d.qpos[2] = HELD_Z
d.qvel[:] = 0.0
steps(m, d, 0.5)
C.ok("one write to a sleeping box wakes it (MuJoCo): it lands", landed(d), float(d.qpos[2]))
steps(m, d, 2.0)
steps(m, d, 0.5, write=hold)
C.ok("held 0.5 s at zero velocity, it falls asleep under the hold", d.tree_asleep[0] >= 0, int(d.tree_asleep[0]))
steps(m, d, 0.5)
C.ok("let go without a wake-up it hovers (the case speed.wake is for)", abs(float(d.qpos[2]) - HELD_Z) < 1e-6, float(d.qpos[2]))

# the shared helper
m, d = world()
steps(m, d, 2.0)
steps(m, d, 0.5, write=hold)
C.ok("speed.wake on the held tree wakes it", speed.wake(m, d, [0]) and d.tree_asleep[0] < 0, int(d.tree_asleep[0]))
steps(m, d, 0.5)
C.ok("placed 5 cm above the table with qvel 0, let go, woken: landed within 0.5 s", landed(d), float(d.qpos[2]))
m, d = world()
d.qpos[2] = HELD_Z
steps(m, d, 0.05)                               # falling: awake
before = np.array(d.tree_asleep).copy()
C.ok("speed.wake with every tree awake does nothing (results unchanged)", not speed.wake(m, d) and np.array_equal(before, d.tree_asleep),
     (before, np.array(d.tree_asleep)))


@register
class TestHoldPose(Behavior):
    """Test only: holds a free joint at a pose (joint_qpos at every step) while s["hold"]; leaves it out once let go."""
    every_s = 0.0
    outputs = dict(free=Out("joint_qpos", "the held free joint"))

    def setup(self, info):
        self.s["hold"] = True

    def step(self, inp, dt):
        return dict(free=[0.0, 0.0, HELD_Z, 1.0, 0.0, 0.0, 0.0]) if self.s["hold"] else None


def held_world():
    m, d = world()
    w = World(m, d, [dict(name="holder", type="TestHoldPose", bind=dict(free="box_free"))])
    steps(m, d, 1.0, w)
    return m, d, w


m, d, w = held_world()
C.ok("behaviour layer: the box falls asleep under a joint_qpos hold", d.tree_asleep[0] >= 0 and abs(float(d.qpos[2]) - HELD_Z) < 1e-6,
     (int(d.tree_asleep[0]), float(d.qpos[2])))
w.behaviors["holder"].s["hold"] = False
steps(m, d, 0.5, w)
C.ok("behaviour layer: the hold ends, the box is woken and lands within 0.5 s", landed(d), float(d.qpos[2]))

m, d, w = held_world()
snap = w.capture_state()
steps(m, d, 0.2, w)
w.restore_state(snap)
w.behaviors["holder"].s["hold"] = False
steps(m, d, 0.5, w)
C.ok("behaviour layer: a snapshot keeps the hold; let go after a restore, the box lands", landed(d), float(d.qpos[2]))

C.done()
