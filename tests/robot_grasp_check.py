"""Offline test of grasping, carrying and releasing free 50 g plates.

Run with python -m tests.robot_grasp_check --engine rm from the checkout.
Each trial starts with a fresh robot on the development floor. A compliant
fixture supports the plate during closure only. The arm then moves with
no fixture. A trial without closure checks that the plate can fall away.
"""

import argparse
import copy
import json

import numpy as np
from scipy.spatial.transform import Rotation

from robocare import acceleration

MASS = 0.05
ROBOTS = ("g1", "tiago_dual", "rby1a")


def squeeze(m, d, plate, name):
    """Sum contact normals per side and return the weaker side in newtons."""
    import mujoco

    force, sums = np.zeros(6), np.zeros(2)
    for i in np.flatnonzero((d.contact.geom == plate).any(axis=1)):
        a, b = d.contact[i].geom
        link = m.body(m.geom_bodyid[b if a == plate else a]).name
        if "finger" not in link and "_hand_" not in link:
            continue
        if name == "rby1a":
            second = link.endswith("2")
        elif name == "tiago_dual":
            second = "right_finger_link" in link
        else:
            second = "thumb" in link
        mujoco.mj_contactForce(m, d, i, force)
        sums[int(second)] += force[0]
    return float(min(sums))


def plate_xml(name, i, width):
    half = width / 2
    size = f"{half} .04 .012" if name == "rby1a" else f".04 {half} .012"
    return (
        f'<body name="block{i}" pos="{4 + i} 0 1"><freejoint name="free{i}"/>'
        f'<geom name="plate{i}" type="box" size="{size}" mass="{MASS}" friction=".6 .005 .0001"/></body>'
    )


def placement(name, side, width):
    """Centre and local x rotation relative to the open hand, in metres and radians."""
    if name != "g1":
        return [0.0, 0.0, 0.0], 0.0
    if width <= 0.020:
        z = 0.021 if width == 0.010 and side == "right" else 0.018
        return [0.0, 0.012, z], 0.3
    return [0.0, 0.006, 0.018], 0.0


def trial(model, name, side, i, width, close):
    import mujoco

    from robocare.robots import interface, tool_layer

    m = copy.copy(model)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    robot = interface.Robot(name, m, d, prefix="robot/")
    robot.place()
    mujoco.mj_forward(m, d)
    layer = tool_layer.LineupLayer(robot)
    driver = robot.driver
    dt = m.opt.timestep

    def run(seconds, fixture=None):
        for _ in range(round(seconds / dt)):
            if fixture:
                fixture()
            layer.step(dt)
            mujoco.mj_step(m, d)

    def issue(cid, op, **data):
        ok, error = layer.start("robot", dict(op=op, call_id=cid, data=dict(data, wait=False)))
        if not ok or not layer.result()["ok"]:
            raise RuntimeError(error or layer.result())

    def grip(cid, gap):
        issue(cid, "gripper", side=side, opening_m=gap, force_n=10.0)

    run(0.45)
    grip("open", 0.1)
    run(0.8)
    if name == "g1":
        site = driver.ee[side]
    elif name == "rby1a":
        site = driver.site["ee_" + side]
    else:
        site = driver.ee_site[side]
    plate = m.geom(f"plate{i}").id
    bid = m.body(f"block{i}").id
    obj = d.joint(f"free{i}")
    offset, angle = placement(name, side, width)
    axes = d.site_xmat[site].reshape(3, 3)
    centre = d.site_xpos[site] + axes @ offset
    target = axes @ Rotation.from_euler("x", angle).as_matrix()
    obj.qpos[:3] = centre
    mujoco.mju_mat2Quat(obj.qpos[3:], target.ravel())
    obj.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    # Compliant jig with gravity compensation. Use the smallest principal
    # inertia to keep the explicit angular damping stable for thin plates.
    kp, kr = 4000.0, 0.08
    kd, dr = 2 * np.sqrt(kp * MASS), 2 * np.sqrt(kr * m.body_inertia[bid].min())

    def support():
        R = d.xmat[bid].reshape(3, 3)
        d.xfrc_applied[bid, :3] = kp * (centre - obj.qpos[:3]) - kd * obj.qvel[:3] - MASS * m.opt.gravity
        rotation_error = Rotation.from_matrix(target @ R.T).as_rotvec()
        d.xfrc_applied[bid, 3:] = kr * rotation_error - dr * (R @ obj.qvel[3:])

    def reading():
        return dict(
            offset_mm=float(np.linalg.norm(obj.qpos[:3] - d.site_xpos[site]) * 1000),
            squeeze_n=squeeze(m, d, plate, name),
        )

    before = reading()
    if close:
        grip("close", 0.0)
    run(2.0, support)
    d.xfrc_applied[bid] = 0.0
    run(1.0)
    held = reading()
    if close:
        grip("repeat", 0.0)
        run(0.3)
    repeated = reading()
    start = d.site_xpos[site].copy()
    group = "arm_" + side
    q = [float(d.joint("robot/" + n).qpos[0]) for n in layer._group_joints(group)]
    q[0] -= 0.15
    issue("arm", "joints", group=group, positions=q, duration=1.0)
    run(1.5)
    moved = reading()
    travel = float(np.linalg.norm(d.site_xpos[site] - start) * 1000)
    grip("release", 0.1)
    run(1.5)
    released = reading()
    jobs = {cid: rec["execution_status"] for cid, rec in layer.actions.items()}
    samples = (held, repeated, moved)
    retained = all(s["squeeze_n"] > 0.1 and s["offset_mm"] < 50.0 for s in samples)
    passed = (
        retained == close
        and travel > 5.0
        and before["squeeze_n"] == 0.0
        and released["squeeze_n"] == 0.0
        and all(s == "completed" for s in jobs.values())
        and not np.any(d.warning.number)
    )
    return dict(
        robot=name,
        side=side,
        width_mm=1000 * width,
        close=close,
        offset_m=offset,
        roll_rad=angle,
        travel_mm=travel,
        initial=before,
        held=held,
        repeated=repeated,
        moved=moved,
        released=released,
        jobs=jobs,
        passed=bool(passed),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("rm", "official"), default="rm")
    parser.add_argument("--robot", choices=ROBOTS)
    args = parser.parse_args()
    acceleration.configure(args.engine)
    from robocare.robots import interface

    failures = 0
    for name in [args.robot] if args.robot else ROBOTS:
        widths = [0.010, 0.020, 0.0308, 0.040]
        if name != "g1":
            widths.extend([0.060, 0.080])
        world = "".join(plate_xml(name, i, width) for i, width in enumerate(widths))
        model = interface.build_lineup_empty(name, extra_world=world, settle_s=0.0)[0]
        for side in ("left", "right"):
            for i, width in enumerate(widths):
                for close in (True, False) if i == 1 and side == "left" else (True,):
                    result = trial(model, name, side, i, width, close)
                    print(json.dumps(result, allow_nan=False), flush=True)
                    failures += not result["passed"]
    if failures:
        raise SystemExit(f"{failures} grasp checks failed")


if __name__ == "__main__":
    main()
