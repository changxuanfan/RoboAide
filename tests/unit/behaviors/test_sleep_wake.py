"""A device's write to a model parameter and sleeping bodies (World._waking): the room is woken only when the body the write acts on
is asleep. A hinged flap with a spring, a box at rest and a static shelf, sleeping on.
Run: .venv/bin/python tests/unit/behaviors/test_sleep_wake.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import mujoco

from roboaide.behaviors.core import World
from roboaide.physics import speed
from tests.helpers import steps
from tests.unit.behaviors.rig import Check, build

c = Check("device writes and sleeping bodies")
m, d = build('<body name="flap" pos="0 0 1"><joint name="hinge" type="hinge" axis="0 1 0" stiffness="2" damping="0.05"/>'
             '<geom class="nc" type="box" size=".1 .02 .005" pos=".1 0 0" mass="0.1"/></body>'
             '<body name="box" pos="1 0 .05"><freejoint/><geom type="box" size=".05 .05 .05"/></body>'
             '<body name="shelf" pos="-1 0 .3"><geom type="box" size=".2 .2 .01"/></body>')
speed.enable_sleep(m, 5e-3)
w = World(m, d, [])
spring = w.writer("joint_spring", "hinge", "test")
shelf = w.writer("body_collide", "shelf", "test")
flap, box = int(m.body_treeid[m.body("flap").id]), int(m.body_treeid[m.body("box").id])
asleep = lambda t: int(d.tree_asleep[t]) >= 0
FRESH = -(1 + int(mujoco.mjMINAWAKE))

spring((2.0, 0.0))
shelf(True)
w.advance(steps(6.0, w.dt))
c.ok("left alone, the flap and the box fall asleep", asleep(flap) and asleep(box), d.tree_asleep.tolist())

n, q = w.wake_count, float(d.qpos[0])
spring((2.0, 0.0))
w.advance(1)
c.ok("writing the value it already has changes nothing", w.wake_count == n and asleep(flap) and asleep(box))

spring((2.0, 0.3))
w.advance(1)
c.ok("a new value written to a sleeping body wakes the room once", w.wake_count == n + 1 and not asleep(flap) and not asleep(box), (w.wake_count - n, d.tree_asleep.tolist()))
w.advance(steps(3.0, w.dt))
c.ok("... and the flap follows its spring to the new rest angle", abs(float(d.qpos[0]) - q - 0.3) < 0.01, round(float(d.qpos[0]) - q, 4))

# the louvre case: a value written again and again while the body it acts on is awake
spring((2.0, 0.31))                                  # the flap had come to rest and slept: this one wakes the room
w.advance(steps(0.05, w.dt))
n = w.wake_count
box_slept = True
for i in range(20):
    spring((2.0, 0.31 + 0.01 * (i + 1)))
    w.advance(steps(0.01, w.dt))
    box_slept = box_slept and asleep(box)            # a woken room keeps the box awake for at least ten steps
    w.advance(steps(0.04, w.dt))
c.ok("further values written while the flap is awake wake nothing else: the box sleeps on", w.wake_count == n and box_slept, (w.wake_count - n, box_slept))
c.ok("... and the flap is at the last value", abs(float(d.qpos[0]) - q - 0.51) < 0.02, round(float(d.qpos[0]) - q, 4))

# a write in the last awake step before sleeping: the count towards sleep starts again
w.advance(steps(6.0, w.dt))
spring((2.0, 0.8))
w.advance(steps(0.12, w.dt))
while int(d.tree_asleep[flap]) != -2 and not asleep(flap):
    w.advance(1)
at = int(d.tree_asleep[flap])
q1 = float(d.qpos[0])
spring((2.0, 0.6))
count = int(d.tree_asleep[flap])
w.advance(steps(3.0, w.dt))
c.ok("a value written in the flap's last awake step is still followed (its count towards sleep starts again)", at == -2 and count == FRESH and abs(float(d.qpos[0]) - q - 0.6) < 0.02,
     (at, count, round(float(d.qpos[0]) - q, 4)))

# a static body is in no tree: what rests on it could be asleep, so the room is woken
w.advance(steps(6.0, w.dt))
n = w.wake_count
shelf(False)
w.advance(1)
c.ok("switching the collision of a static body wakes the room", w.wake_count == n + 1 and not asleep(box), (w.wake_count - n, d.tree_asleep.tolist()))

speed.disable_sleep(m, d)
n = w.wake_count
spring((2.0, 0.0))
w.advance(1)
c.ok("with sleeping off a write wakes nothing", w.wake_count == n)

# a joint_force output of -0.0 (a behaviour returning -load with no load) must let the tree sleep: MuJoCo's sleep test reads
# qfrc_applied by its bytes, and a negative zero kept the S04 vanity stopper awake for good; the writer adds + 0.0
m2, d2 = build('<body name="plug" pos="0 0 1"><joint name="plug" type="slide" axis="0 0 1" range="-0.002 0.01" stiffness="2000" damping="0.4"/>'
               '<geom class="nc" type="cylinder" size=".02 .005" mass="0.065"/></body>')
speed.enable_sleep(m2, 5e-3)
w2 = World(m2, d2, [])
load = w2.writer("joint_force", "plug", "test")
for _ in range(400):
    load(-0.0)
    w2.advance(steps(0.01, w2.dt))
plug = int(m2.body_treeid[m2.body("plug").id])
c.ok("a joint_force of -0.0 written every 5 steps lets the tree sleep (stored as +0.0)",
     int(d2.tree_asleep[plug]) >= 0 and str(float(d2.qfrc_applied[0])) == "0.0", (int(d2.tree_asleep[plug]), float(d2.qfrc_applied[0])))
c.done()
