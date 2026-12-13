"""ThreadedCap release does not kick the bottle: a gripper holds a free bottle and drives the cap with a constant torque until the
thread lets go (the cap is spinning fast by then), then lets go of the bottle. The jointed cap must be stopped on release (turn and
rise velocity zeroed), so the bottle stays put (<= 1 mm). Without that a torque-driven cap kicks its bottle 8-34 mm in the rooms.
Run: MUJOCO_GL=egl .venv/bin/python tests/unit/behaviors/test_threaded_cap_release.py"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import World
from tests.helpers import steps
from tests.unit.behaviors.rig import Check, build, dof

C = Check("threaded cap release")
XML = """
<body name="bottle" pos="0 0 0.05"><freejoint name="bottle"/><geom type="cylinder" size=".03 .05" mass="0.15"/>
  <body name="cap" pos="0 0 .058"><joint name="cap_rise" type="slide" axis="0 0 1" range="0 0.02" damping="2"/>
    <joint name="cap_turn" type="hinge" axis="0 0 1" damping="0.002" frictionloss="0.08"/><geom name="cap" type="cylinder" size=".02 .008" mass="0.03"/></body>
</body>
<body name="capfree" pos="1 1 0.5"><freejoint name="capfree"/><geom name="capfree" type="cylinder" size=".02 .008" mass="0.03"/></body>
"""
EQ = '<weld name="grip" body1="world" body2="bottle" active="false"/>'
BIND = [dict(name="cap", type="ThreadedCap", bind=dict(turn="cap_turn", cap="cap", base="bottle", free="capfree", cap_collide="cap",
                                                       free_collide="capfree", free_qpos="capfree", turn_qpos="cap_turn", rise_spring="cap_rise"))]
m, d = build(XML, EQ)
w = World(m, d, BIND)
O = w.observables
C.ok("rise binding defaults to the rise_spring joint", w.behaviors["cap"]._bind.get("rise_qpos") == "cap_rise" and w.behaviors["cap"]._bind.get("rise") == "cap_rise")
w.advance(steps(0.4, w.dt))
grip = m.equality("grip").id
d.eq_active[grip] = 1                                   # the hand holds the bottle
t = 0
d.qfrc_applied[dof(m, "cap_turn")] = 0.3                # constant-torque unscrew (the reaction goes to the held bottle)
while O()["cap.engaged"] and t < 5000:
    w.advance(1); t += 1
spin = abs(float(d.qvel[dof(m, "cap_turn")]))
d.qfrc_applied[dof(m, "cap_turn")] = 0                  # the gripper now holds the twin, not the jointed cap
C.ok("constant torque unscrews the cap", not O()["cap.engaged"] and O()["cap.release_count"] == 1, f"{t * m.opt.timestep:.2f} s")
C.ok("the jointed cap is stopped on release (turn and rise velocity zeroed)", spin < 1e-6 and abs(float(d.qvel[dof(m, "cap_rise")])) < 1e-6,
     f"turn {spin:.3g} rad/s")
d.eq_active[grip] = 0                                   # the hand lets go of the bottle
b = m.body("bottle").id
RIM = np.array([0.03, 0.0, 0.05])                       # a point on the bottle's top rim: catches spin and tipping as well as sliding


def rim():
    return d.xpos[b] + d.xmat[b].reshape(3, 3) @ RIM


r0 = rim()
jump = 0.0
for _ in range(250):
    w.advance(1)
    jump = max(jump, float(np.linalg.norm(rim() - r0)))
C.ok("letting go of the bottle after release does not kick it (rim moves <= 1 mm in 0.5 s)", jump <= 0.001, f"{jump * 1000:.2f} mm")
C.done()
