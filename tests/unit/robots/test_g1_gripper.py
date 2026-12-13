"""Dex3 grip force and pressure points: the grip force command becomes the actual thumb-side normal force via the calibration table;
the readings of the 9 pressure points match the finger contact forces; opening commands are reached. About half a minute.

    .venv/bin/python tests/unit/robots/test_g1_gripper.py
"""
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from tests.helpers import steps
from tests.unit.behaviors.rig import Check
from tests.unit.robots.rig_g1 import Sim, contact_force, grip_scene


def squeeze(force):
    m, d, drv, block, fingers = grip_scene()
    drv.robot.mode = "zero_torque"
    r = drv.gripper("left", 0.0, force)
    s, pads = [], []
    n = steps(1.0, m.opt.timestep)
    for i in range(n):                                  # 1 s; the forces are averaged over the last 0.3 s
        drv.step()
        mujoco.mj_step(m, d)
        if i > n - steps(0.3, m.opt.timestep):
            s.append(contact_force(m, d, block, fingers, split=True))
            pads.append(drv.robot.pad_forces("left").sum())
    th, fi, pa = np.mean(s, axis=0)
    return r, th, fi, pa, float(np.mean(pads))


def visual_open_gap(m, drv, side):
    """Clear distance between the thumb's and the two fingers' look meshes (visual geoms) at the open posture, along the closing
    direction, the way the driver measures the opening on the collision geoms."""
    d = mujoco.MjData(m)
    d.qpos[drv.robot.hand_q[side]] = drv._hand_pose(side, 0.0)
    mujoco.mj_kinematics(m, d)

    def verts(names):
        bodies = [m.body(f"{side}_hand_{n}_link").id for n in names]
        out = []
        for g in np.flatnonzero(np.isin(m.geom_bodyid, bodies) & (m.geom_contype == 0) & (m.geom_conaffinity == 0) & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH)):
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            out.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        return np.concatenate(out)
    a, b = verts(("thumb_1", "thumb_2")), verts(("index_0", "index_1", "middle_0", "middle_1"))
    axis = a.mean(0) - b.mean(0)
    axis /= np.linalg.norm(axis)
    return float((a @ axis).min() - (b @ axis).max())


def main():
    c = Check("Dex3 grip force and pressure points")
    for f in (2.0, 5.0, 8.0, 10.0):
        r, th, fi, pa, pads = squeeze(f)
        c.ok(f"grip force command {f} N: thumb side measured within ±1.5 N", abs(th - f) < 1.5, f"thumb side {th:.2f}, two-finger side {fi:.2f}, palm {pa:.2f}; limit per joint {r['applied']['finger_torque_cap_nm']} N·m")
        c.ok(f"grip force command {f} N: sum of the 9 pressure points = sum of the contact forces between hand and block (difference < 5%)", abs(pads - (th + fi + pa)) < 0.05 * (th + fi + pa) + 0.05, f"{pads:.2f} vs {th + fi + pa:.2f}")
    sim = Sim()
    sim.run(0.5)
    # Largest opening checked: the visual open gap minus 1 mm, measured here from the look meshes, not the
    # spec's 56 mm. The collision follows the visual (g1/model.py REFIT), whose finger and thumb knuckles leave 43.3 mm (look) and 44.1 mm (collision) at the open
    # posture; the 56 mm of the spec matched the Menagerie boxes, which left the knuckles out.
    o_max = visual_open_gap(sim.m, sim.drv, "left") - 0.001
    for o in (o_max, 0.04, 0.0):
        sim.drv.gripper("left", o, 2.0)
        sim.run(1.0)
        got = sim.drv.opening("left")
        c.ok(f"opening command {o * 1000:.0f} mm: measured difference < 5 mm", abs(got - o) < 0.005, f"{got * 1000:.1f} mm")
    c.done()


if __name__ == "__main__":
    main()
