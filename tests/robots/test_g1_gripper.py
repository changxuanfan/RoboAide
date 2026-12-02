"""Dex3 grip force and pressure points: the grip force command becomes the actual thumb-side normal force via the calibration table;
the readings of the 9 pressure points match the finger contact forces; opening commands are reached. About half a minute.

    .venv/bin/python tests/robots/test_g1_gripper.py
"""
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from tests.behaviors.rig import Check  # noqa: E402
from tests.robots.rig_g1 import Sim, grip_scene, contact_force  # noqa: E402


def squeeze(force):
    m, d, drv, block, fingers = grip_scene()
    drv.robot.mode = "zero_torque"
    r = drv.gripper("left", 0.0, force)
    s, pads = [], []
    for i in range(500):
        drv.step()
        mujoco.mj_step(m, d)
        if i > 350:
            s.append(contact_force(m, d, block, fingers, split=True))
            pads.append(drv.robot.pad_forces("left").sum())
    th, fi, pa = np.mean(s, axis=0)
    return r, th, fi, pa, float(np.mean(pads))


def main():
    c = Check("Dex3 grip force and pressure points")
    for f in (2.0, 5.0, 8.0, 10.0):
        r, th, fi, pa, pads = squeeze(f)
        c.ok(f"grip force command {f} N: thumb side measured within ±1.5 N", abs(th - f) < 1.5, f"thumb side {th:.2f}, two-finger side {fi:.2f}, palm {pa:.2f}; limit per joint {r['applied']['finger_torque_cap_nm']} N·m")
        c.ok(f"grip force command {f} N: sum of the 9 pressure points = sum of the contact forces between hand and block (difference < 5%)", abs(pads - (th + fi + pa)) < 0.05 * (th + fi + pa) + 0.05, f"{pads:.2f} vs {th + fi + pa:.2f}")
    sim = Sim()
    sim.run(0.5)
    for o in (0.056, 0.04, 0.0):
        sim.drv.gripper("left", o, 2.0)
        sim.run(1.0)
        got = sim.drv.opening("left")
        c.ok(f"opening command {o * 1000:.0f} mm: measured difference < 5 mm", abs(got - o) < 0.005, f"{got * 1000:.1f} mm")
    c.done()


if __name__ == "__main__":
    main()
