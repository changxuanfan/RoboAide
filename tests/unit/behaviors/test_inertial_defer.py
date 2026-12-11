"""World._flush_inertial deferral (core World.inertial_due): with sleep on, a mass change on a sleeping body is not brought
into the derived constants until the body is in an awake tree; it is flushed at the end of the step in which the body wakes, and the
constants then equal an immediate mj_setConst. With sleep off the flush is immediate, as before. The model has a stiff fixed tendon, so
every flush takes the full mj_setConst path (the expensive case: 93 ms in S01, 3.6 s in the home).
Run: .venv/bin/python tests/unit/behaviors/test_inertial_defer.py"""
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import World
from roboaide.behaviors.core import Behavior, Out, register
from tests.unit.behaviors.rig import Check, build

C = Check("deferred mass flush (World.inertial_due)")


@register
class TestSetMass(Behavior):
    """Test only: from the step counter `at` on, sets the bound body's mass to `mass` (CoM and inertia unchanged)."""
    outputs = dict(body=Out("body_inertial", "body"))
    params = dict(mass=(1.0, "kg", ""), at=(10 ** 9, "", "step"), com=([0.0, 0.0, 0.0], "m", ""), quat=([1.0, 0.0, 0.0, 0.0], "", ""),
                  inertia=([1e-3, 1e-3, 1e-3], "kg m2", ""))

    def setup(self, info):
        self.s["k"] = 0

    def step(self, inp, dt):
        self.s["k"] += 1
        if self.s["k"] >= self.p["at"]:
            return dict(body=(float(self.p["mass"]), self.p["com"], self.p["quat"], self.p["inertia"]))


WORLD = """
<body name="box" pos="0 0 0.05"><freejoint/><geom type="box" size="0.05 0.05 0.05" mass="0.5"/></body>
<body name="arm_a" pos="1 0 0.5"><joint name="ja" type="hinge" axis="0 1 0" range="-0.1 0.1"/><geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/></body>
<body name="arm_b" pos="1 0.5 0.5"><joint name="jb" type="hinge" axis="0 1 0" range="-0.1 0.1"/><geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/></body>
<body name="knock" pos="0.6 0.6 0.03"><freejoint/><geom type="sphere" size="0.03" mass="0.3"/></body>
"""
TENDON = '</contact><tendon><fixed name="couple" stiffness="5"><joint joint="ja" coef="1"/><joint joint="jb" coef="-1"/></fixed></tendon><contact>'
SLEEP = int(mujoco.mjtEnableBit.mjENBL_SLEEP)


def setup(sleep):
    m, d = build(WORLD, contact=TENDON)
    if sleep:
        m.opt.enableflags |= SLEEP
        m.opt.sleep_tolerance = 5e-3
    b = m.body("box").id                                  # mass doubled with the inertia scaled alike (CoM and axes unchanged: a simple body)
    w = World(m, d, [dict(name="mass", type="TestSetMass", bind=dict(body="box"),
                          params=dict(mass=2.0, com=m.body_ipos[b].tolist(), quat=m.body_iquat[b].tolist(), inertia=(m.body_inertia[b] * 4.0).tolist()))])
    return m, d, w


def advance(m, d, w, n):
    for _ in range(n):
        mujoco.mj_step(m, d)
        w.step()


def reference_constants():
    m, d = build(WORLD, contact=TENDON)
    b = m.body("box").id
    m.body_mass[b] = 2.0
    m.body_inertia[b] *= 4.0
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return m.body_invweight0[b].copy(), m.dof_invweight0[m.body_dofadr[b]:m.body_dofadr[b] + 6].copy()


ref_bw, ref_dw = reference_constants()

# ---- sleep on: the box sleeps, its mass changes, the flush waits until it wakes
m, d, w = setup(True)
b, t = m.body("box").id, m.body_treeid[m.body("box").id]
C.ok("model has a tendon (full mj_setConst path)", m.ntendon == 1)
for _ in range(4000):
    advance(m, d, w, 1)
    if not d.tree_awake[t]:
        break
asleep = not d.tree_awake[t]
C.ok("the box falls asleep", asleep, f"t = {d.time:.2f} s")
bw0 = m.body_invweight0[b].copy()
w.behaviors["mass"].p["at"] = w.behaviors["mass"].s["k"] + 1
advance(m, d, w, 50)
C.ok("mass written while asleep: pending, derived constants not flushed",
     float(m.body_mass[b]) == 2.0 and b in w._idirty and np.array_equal(m.body_invweight0[b], bw0) and not d.tree_awake[t])
j = m.body_jntadr[m.body("knock").id]; a = m.jnt_qposadr[j]
d.qpos[a:a + 3] = (0.0, 0.0, 0.25); d.qvel[m.jnt_dofadr[j]:m.jnt_dofadr[j] + 6] = 0.0
mujoco.mj_forward(m, d)
woke = False
for _ in range(400):
    advance(m, d, w, 1)
    if d.tree_awake[t]:
        woke = True
        break
C.ok("a sphere dropped on it wakes the box", woke, f"t = {d.time:.2f} s")
C.ok("flushed at the end of the waking step: nothing pending", not w._idirty)
C.ok("derived constants equal an immediate mj_setConst (body and dof invweight0)",
     np.allclose(m.body_invweight0[b], ref_bw, rtol=1e-9, atol=1e-12)
     and np.allclose(m.dof_invweight0[m.body_dofadr[b]:m.body_dofadr[b] + 6], ref_dw, rtol=1e-9, atol=1e-12),
     f"{m.body_invweight0[b]} vs {ref_bw}")

# ---- sleep off: immediate, as before
m, d, w = setup(False)
b = m.body("box").id
w.behaviors["mass"].p["at"] = 5
advance(m, d, w, 5)
C.ok("sleep off: flushed in the same step", not w._idirty and np.allclose(m.body_invweight0[b], ref_bw, rtol=1e-9, atol=1e-12))
C.done()
