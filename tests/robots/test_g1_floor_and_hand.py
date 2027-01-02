"""Physical placement and Dex3 checks on the isolated G1 model."""

import mujoco
import numpy as np
import pytest

from robocare.robots import interface


@pytest.fixture(scope="module", autouse=True)
def installed():
    try:
        interface.source_files("g1")
    except FileNotFoundError:
        pytest.skip("G1 sources are not installed")


def step(robot, duration):
    for _ in range(round(duration / robot.m.opt.timestep)):
        robot.step()
        mujoco.mj_step(robot.m, robot.d)


@pytest.mark.parametrize("height", [0.0, 0.012])
def test_loaded_stance_and_drift(height):
    support = '<geom name="platform" type="box" size=".9 .7 .006" pos="0 0 .006"/>' if height else ""
    m, d, robot = interface.build_lineup_empty("g1", base_pose=(0.0, 0.0, 90.0), extra_world=support, settle_s=0.0)
    low = robot.driver.robot
    assert low.in_standard_stance()[0]
    assert abs(low.pelvis_height() - height - 0.74808354) < 0.0005
    assert d.time == 0.0
    for _ in range(10):
        step(robot, 0.1)
        assert np.linalg.norm(d.qpos[robot.free_q : robot.free_q + 2]) < 0.002
        assert low.in_standard_stance()[0]
    d.qpos[robot.free_q + 2] += 0.005
    mujoco.mj_forward(m, d)
    assert not low.in_standard_stance()[0]


def test_zero_force_and_calibrated_range():
    m, d, robot = interface.build_lineup_empty("g1", settle_s=0.45)
    gripper = robot.capabilities()["gripper"]
    for side in ("left", "right"):
        opened = robot.gripper(side, 0.056, 10.0)
        assert opened["status"] == "clipped"
        assert abs(opened["applied"]["opening_m"] - gripper["max_opening_by_side_m"][side]) < 0.0001
    step(robot, 0.75)
    for side in ("left", "right"):
        active = robot.state()["grippers"][side]["opening_m"]
        assert abs(active - gripper["max_opening_by_side_m"][side]) < 0.002
        assert robot.gripper(side, 0.0, 0.0)["applied"]["finger_torque_cap_nm"] == 0.0
    step(robot, 0.4)
    for side in ("left", "right"):
        ids = robot.driver.robot.hand_act[side]
        np.testing.assert_array_equal(d.actuator_force[ids], 0.0)
        assert robot.state()["grippers"][side]["opening_m"] > 0.035


@pytest.mark.filterwarnings("error:Attach conflict")
def test_scene_integrator_matches_development_floor():
    from robocare.robots import tool_layer

    standalone = interface.build("g1")
    empty = interface.build_lineup_empty("g1", settle_s=0.0)[0]
    scene = tool_layer.build(dict(assets="", world=interface.EMPTY["world"]), (), "g1", (0.0, 0.0, 0.0))[0]
    assert standalone.option.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert empty.opt.integrator == scene.opt.integrator == mujoco.mjtIntegrator.mjINT_DISCRETE


def test_unexpected_g1_integrator_conflict_remains_visible(monkeypatch):
    from robocare.robots import tool_layer

    child = interface.build("g1")
    child.option.integrator = mujoco.mjtIntegrator.mjINT_RK4
    monkeypatch.setattr(interface, "build", lambda name: child)
    with pytest.warns(UserWarning, match="Attach conflict.*g1"):
        tool_layer.build(dict(assets="", world=interface.EMPTY["world"]), (), "g1", (0.0, 0.0, 0.0))
