"""Check inertial frames after attachment and scene compilation."""

import numpy as np
import pytest


@pytest.mark.stress
@pytest.mark.parametrize("robot", ["rby1a", "tiago_dual", "g1"])
def test_attachment_centres_are_body_local(robot):
    from robocare.robots.interface import build_lineup_empty

    model, _, _ = build_lineup_empty(robot, settle_s=0.0)
    parts = ["wrist_left_cam", "wrist_right_cam"]
    if robot == "tiago_dual":
        rgb = model.camera("robot/head_front_camera")
        depth = model.camera("robot/head_depth")
        np.testing.assert_allclose([rgb.fovy[0], depth.fovy[0]], [42.5, 58.0])
        np.testing.assert_allclose(rgb.pos, [0.105, 0.07, 0.0])
        np.testing.assert_allclose(depth.pos - rgb.pos, [0.0, 0.0, 0.015], atol=1e-12)
        np.testing.assert_allclose(depth.quat, rgb.quat)
        for end, front in (("front", 1), ("rear", -1)):
            for side, lateral in (("left", 1), ("right", -1)):
                body = model.body(f"robot/suspension_{end}_{side}_link")
                np.testing.assert_allclose(body.ipos, [-front * 0.0043908, -lateral * 0.108857, -0.0057695])
                assert np.all(body.inertia > 0)
    if robot == "rby1a":
        parts.extend(["head_cam_body", "ft_sensor_left", "ft_sensor_right"])
        parts.extend(f"caster_{side}_wheel{i}" for side in "lr" for i in (0, 1))
    for name in parts:
        body = model.body("robot/" + name)
        assert body.mass[0] > 0
        np.testing.assert_allclose(body.ipos, 0, atol=1e-9, err_msg=name)
        np.testing.assert_allclose(body.iquat[1:], 0, atol=1e-9, err_msg=name)


@pytest.mark.stress
@pytest.mark.parametrize("name", ["rby1a", "tiago_dual"])
def test_uncommanded_wheels_stay_balanced(name):
    import mujoco

    from robocare.robots.interface import build_lineup_empty

    m, d, robot = build_lineup_empty(name)
    base = m.body("robot/base").id
    start = d.xpos[base].copy()
    for _ in range(round(5 / m.opt.timestep)):
        robot.step()
        mujoco.mj_step(m, d)
    assert not d.warning.number.any()
    assert np.linalg.norm(d.xpos[base] - start) < 0.0001


@pytest.mark.stress
def test_rby1_wrist_optics_share_the_grasp_view():
    import mujoco

    from robocare.robots.interface import build_lineup_empty

    model, data, _ = build_lineup_empty("rby1a", settle_s=0.0)
    mujoco.mj_forward(model, data)
    for side in ("left", "right"):
        rgb = model.camera(f"robot/wrist_{side}_rgb")
        depth = model.camera(f"robot/wrist_{side}_depth")
        np.testing.assert_array_equal(rgb.pos, depth.pos)
        np.testing.assert_array_equal(rgb.quat, depth.quat)
        np.testing.assert_allclose(rgb.pos, [-0.009, 0.018, -0.0125])
        # In camera housing coordinates the optical axis still reaches the
        # original point 140 mm in front of the centreline of the old lens.
        axis = np.empty(3)
        mujoco.mju_rotVecQuat(axis, np.array([0.0, 0.0, -1.0]), rgb.quat)
        np.testing.assert_allclose(rgb.pos + axis * np.hypot(0.018, 0.14), [-0.009, 0.0, -0.1525], atol=1e-10)
