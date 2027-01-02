"""Reproduce the neutral G1 placement from six seconds on a flat floor.

Run from the repository root with python -m tools.calibrate_g1_stance.
The explicit starting height selects the legacy cold start for calibration.
No room, person, rendering or real robot is involved.
"""

import argparse
import json

from robocare import acceleration


def calibrate(engine="rm"):
    runtime = acceleration.configure(engine)
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation

    from robocare.robots import interface

    m, d, robot = interface.build_lineup_empty("g1", settle_s=0.0)
    low = robot.driver.robot
    low.place(z=0.79)
    for _ in range(round(6.0 / m.opt.timestep)):
        robot.step()
        mujoco.mj_step(m, d)
    if low.fallen or np.linalg.norm(d.qvel[robot.free_v : robot.free_v + 3]) > 0.01:
        raise RuntimeError("G1 did not settle")
    base = d.qpos[robot.free_q : robot.free_q + 7]
    roll, pitch, _ = Rotation.from_quat(base[3:], scalar_first=True).as_euler("xyz")
    quat = Rotation.from_euler("xyz", [roll, pitch, 0.0]).as_quat(scalar_first=True)
    feet = [m.body(robot.prefix + s + "_ankle_roll_link").id for s in ("left", "right")]
    pads = np.flatnonzero(np.isin(m.geom_bodyid, feet) & (m.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))
    if len(pads) != 8:
        raise RuntimeError("Expected four sole spheres per foot")
    # Place the lowest sphere 50 micrometres into the compliant contact.
    base[3:] = quat
    mujoco.mj_kinematics(m, d)
    height = float(base[2] - min(d.geom_xpos[pads, 2] - m.geom_size[pads, 0]) - 0.00005)
    return dict(
        engine=runtime["engine"],
        timestep=m.opt.timestep,
        height_m=round(height, 8),
        quat_wxyz=quat.tolist(),
        body_joints=d.qpos[low.body_q].round(7).tolist(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine", choices=acceleration.ENGINES, default="rm")
    print(json.dumps(calibrate(cli.parse_args().engine), indent=2))
