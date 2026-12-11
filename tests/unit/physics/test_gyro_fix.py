"""stepper.gyro_fix: the implicit gyroscopic step for fast-spinning free bodies with joints.

1. A remote control (25 slide joints for keys + battery cover) spinning weightless at 95 rad/s: with the correction its kinetic
   energy does not grow within 1 s (uncorrected it diverges at 0.38 s), and it matches the engine's own full-derivative
   integration (integrator="implicit") segment by segment.
2. When no tree spins faster than the gate, corrected and uncorrected are bit for bit identical (a remote lying still on the
   floor).

    PYTHONPATH=. .venv/bin/python tests/unit/physics/test_gyro_fix.py
"""
import os
import re

import mujoco
import numpy as np

from roboaide.physics import model as world
from roboaide.physics import step as stepper
from roboaide.physics.asset import Asset

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _model(integrator=None, floor=False):
    a = Asset("remote_tv")
    head = world.HEAD
    if integrator:
        head = re.sub(r'integrator="[a-zA-Z]+"', f'integrator="{integrator}"', head)
    ground = '<geom name="floor" type="plane" size="1 1 0.1"/>' if floor else ""
    xml = (head + "<asset>" + a.asset_xml + "</asset><worldbody>" + ground + a.body_xml(pos=(0, 0, 0.0 if floor else 1.0), fixed=False, prefix="o")
           + "</worldbody><contact>" + a.contact_xml() + "</contact></mujoco>")
    m = mujoco.MjModel.from_xml_string(xml)
    return m, mujoco.MjData(m)


def _spin(integrator=None, on=True, w0=(-15.0, 95.0, 15.0), T=1.0):
    m, d = _model(integrator)
    m.opt.gravity[:] = 0
    m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    j = [i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE][0]
    d.qvel[m.jnt_dofadr[j] + 3:m.jnt_dofadr[j] + 6] = w0
    mujoco.mj_forward(m, d)
    e0 = d.energy[1]
    old = stepper.GYRO_FIX
    stepper.GYRO_FIX = on
    try:
        out = []
        for n in range(int(T / m.opt.timestep)):
            stepper.step(m, d)
            if (n + 1) % 50 == 0:
                out.append(d.energy[1] / e0 if np.isfinite(d.energy[1]) else np.inf)
    finally:
        stepper.GYRO_FIX = old
    return np.array(out)


def test_spinning_jointed_body_does_not_gain_energy():
    fixed = _spin(on=True)
    assert np.isfinite(fixed).all() and fixed.max() <= 1.0 + 1e-6, fixed
    ref = _spin(integrator="implicit", on=False)
    assert np.abs(fixed - ref).max() < 0.02, (fixed, ref)


def test_bit_identical_below_gate():
    res = []
    for on in (False, True):
        m, d = _model(floor=True)
        old = stepper.GYRO_FIX
        stepper.GYRO_FIX = on
        try:
            for _ in range(500):
                stepper.step(m, d)
        finally:
            stepper.GYRO_FIX = old
        res.append(d.qpos.copy())
    assert np.array_equal(res[0], res[1])


if __name__ == "__main__":
    test_spinning_jointed_body_does_not_gain_energy()
    print("PASS  a spinning body with a joint does not gain energy, and stays within 2 % of the implicit integrator's result")
    test_bit_identical_below_gate()
    print("PASS  below the spin rate at which the correction starts, results are bit-identical with and without it")
