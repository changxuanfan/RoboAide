"""A parked body stays exactly where it is parked (roboaide.behaviors.core.park_body), no room build:

1. A free body with collision off, parked, does not move over 10 s of plain mj_step (no behaviour writes): its position bit for bit,
   every coordinate within TOL (rounding of the weight's moment against the applied force: 1e-14 over 10 s). Damping alone let it sink
   at m g / c (1e-7 m in 10 s).
2. A parked body with a child: the child's weight is carried back too.
3. Parked again at a new qpos it holds that pose; releasing it (_hold off, as the body_collide writer does) gives back the applied forces
   recorded at the first park, and it falls.
4. The hold lives in data.xfrc_applied, which mjSTATE_INTEGRATION (checkpoints, replay) saves and restores.
5. With sleeping on (roboaide.physics.speed) nothing is applied: the parked tree falls asleep within the engine's minimum awake steps
   (moving less than 1e-9 m first) and then does not move; switching sleeping off puts the weight back.

    PYTHONPATH=. .venv/bin/python tests/unit/behaviors/test_park_hold.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import mujoco
import numpy as np

from roboaide.behaviors import core
from roboaide.physics import speed

TOL = 1e-12

XML = """<mujoco><option timestep="0.001"/><worldbody>
  <body name="twin" pos="0.3 -1.2 0.9" euler="20 40 70"><freejoint/>
    <geom type="box" size=".01 .02 .005" pos=".004 -.003 .002" mass=".0123" contype="0" conaffinity="0"/>
    <body name="tip" pos="0 0 .02"><joint type="hinge" axis="1 0 0"/><geom size=".005" pos="0 .01 0" mass=".003" contype="0" conaffinity="0"/></body>
  </body></worldbody></mujoco>"""


def _run(m, d, sec):
    for _ in range(int(round(sec / m.opt.timestep))):
        mujoco.mj_step(m, d)


def test_parked_body_stays_exactly():
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    core.park_body(m, d, "twin")
    q0 = d.qpos.copy()
    _run(m, d, 10.0)
    assert np.array_equal(d.qpos[:3], q0[:3]) and np.abs(d.qpos - q0).max() < TOL, np.abs(d.qpos - q0).max()
    assert np.abs(d.qvel).max() < TOL


def test_repark_release_and_state():
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    b = core.park_body(m, d, "twin")
    pose = [0.1, 0.2, 1.1, 1.0, 0.0, 0.0, 0.0]
    core.park_body(m, d, "twin", qpos=pose)
    q0 = d.qpos.copy()
    _run(m, d, 2.0)
    assert np.array_equal(d.qpos[:3], q0[:3]) and np.abs(d.qpos - q0).max() < TOL and np.allclose(d.qpos[:7], pose)
    spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    st = np.empty(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, st, spec)
    d2 = mujoco.MjData(m)
    mujoco.mj_setState(m, d2, st, spec)
    assert np.array_equal(d2.xfrc_applied, d.xfrc_applied) and np.any(d2.xfrc_applied)
    P = core.parked(m, b)
    m.dof_damping[P["dofs"]] = P["damp"]
    core._hold(m, d, P, False)
    assert not np.any(d.xfrc_applied)
    _run(m, d, 0.1)
    assert d.qpos[2] < q0[2] - 0.04            # released: it falls (g t^2 / 2 = 49 mm)


def test_sleep_on():
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    speed.setup(m, d)
    core.park_body(m, d, "twin")
    assert not np.any(d.xfrc_applied)
    q0 = d.qpos.copy()
    speed.step(m, d, 200)
    tree = int(m.body_treeid[m.body("twin").id])
    assert d.tree_asleep[tree] >= 0
    q1 = d.qpos.copy()
    speed.step(m, d, 5000)
    assert np.array_equal(d.qpos, q1) and np.abs(q1 - q0).max() < 1e-9, np.abs(q1 - q0).max()
    speed.disable_sleep(m, d)
    assert np.any(d.xfrc_applied)


if __name__ == "__main__":
    test_parked_body_stays_exactly()
    test_repark_release_and_state()
    test_sleep_on()
    print("PASS")
