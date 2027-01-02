"""Encoder integration must match the original per-step wheel kinematics."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from robocare.robots.tiago_dual.controllers import OmniDriveController
from robocare.robots.tool_layer import WheelOdom


@pytest.mark.parametrize("name", ["tiago_dual", "rby1a", "stretch3"])
def test_encoder_updates_match_vector_kinematics(name):
    rng = np.random.default_rng(2026)
    base = OmniDriveController(lambda: 0.0)
    data = SimpleNamespace(time=0.0, qpos=rng.normal(size=12))
    indices = iter([8, 1, 5, 3])
    model = SimpleNamespace(
        jnt_qposadr=np.arange(12, dtype=np.int32), joint=lambda _: SimpleNamespace(id=next(indices))
    )
    odom = WheelOdom(SimpleNamespace(name=name, prefix="", m=model, d=data, driver=SimpleNamespace(base_ctrl=base)))
    q = data.qpos[odom.qadr]
    x = y = yaw = t = 0.0
    velocity = np.zeros(3)
    for step in range(400):
        # Include repeated timestamps, wheel reversals and yaw wrapping.
        data.time += 0.001 if step % 9 else 0.0
        data.qpos[:] += rng.normal(size=12)
        delta = data.qpos[odom.qadr] - q
        q = data.qpos[odom.qadr]
        if name == "tiago_dual":
            c = base.config
            k = c["wheel_pair_separation"] / 2 + c["wheel_separation"] / 2
            fl, fr, rl, rr = delta
            expected = (
                np.array([(fl + fr + rl + rr) / 4, (-fl + fr + rl - rr) / 4, (-fl + fr - rl + rr) / (4 * k)])
                * c["wheel_radius"]
            )
            np.testing.assert_array_equal(base.forward(delta), expected)
            dx, dy, dyaw = expected
        else:
            left, right = delta * odom.r
            dx, dy, dyaw = (left + right) / 2.0, 0.0, (right - left) / odom.sep
        mid = yaw + dyaw / 2.0
        x += math.cos(mid) * dx - math.sin(mid) * dy
        y += math.sin(mid) * dx + math.cos(mid) * dy
        yaw = (yaw + dyaw + math.pi) % (2 * math.pi) - math.pi
        if data.time > t:
            velocity = np.array([dx, dy, dyaw]) / (data.time - t)
        t = data.time
        odom.update()
        np.testing.assert_array_equal([odom.x, odom.y, odom.yaw], [x, y, yaw])
        np.testing.assert_array_equal(odom.v, velocity)
        np.testing.assert_array_equal(odom.q_prev, q)


def test_omni_axis_limits_and_watchdog_match_native():
    from robocare import acceleration

    pytest.importorskip("robocare.physics._accelerated")
    controllers = [OmniDriveController(lambda: t, wheel_max=17.0) for _ in range(2)]
    for t, cmd in (
        (0.0, (0.0, 1.0, -1.0)),
        (0.001, (1.0, 1.0, 1.0)),
        (0.002, (1e-9, -0.25, 1.0)),
        (0.003, (np.nextafter(1e-9, 1.0), -0.25, 1.0)),
        (0.253, None),
        (0.254, None),
    ):
        samples = []
        for fast, controller in enumerate(controllers):
            with acceleration.fast_devices(bool(fast)):
                if cmd:
                    controller.cmd_vel(*cmd)
                wheels = controller.update(0.001)
                samples.append([v.tobytes() for v in (controller.current, controller.limited, wheels)])
        assert samples[0] == samples[1]
    assert not controllers[1].limited.any()


@pytest.mark.parametrize("cubic", [False, True])
def test_trajectory_limit_and_waypoint_edges_match_native(cubic):
    from robocare import acceleration
    from robocare.robots.tiago_dual.controllers import JointTrajectoryController

    native = pytest.importorskip("robocare.physics._accelerated")
    points = [
        dict(positions=[p, -p], velocities=[-0.5, 0.5] if cubic else None, time_from_start=t)
        for p, t in ((0.1, 0.003), (-0.1, 0.005))
    ]
    controllers = [
        JointTrajectoryController(
            "arm",
            ["a", "b"],
            [[-1.0, 1.0]] * 2,
            [1.0, 0.5],
            dict(goal=0.001, goal_time=0.006, stopped_velocity_tolerance=0.001),
            lambda: t,
        )
        for _ in range(2)
    ]
    zero = np.zeros(2)
    t = 0.0
    for c in controllers:
        c.update(zero, zero, 0.001)
        assert c.follow_joint_trajectory(points)["accepted"]
    for t in (0.001, np.nextafter(0.003, 0.0), 0.003, 0.004, 0.005, 0.012):
        pairs = []
        for fast, c in enumerate(controllers):
            with acceleration.fast_devices(bool(fast)):
                pairs.append([x.tobytes() for x in c.update(zero, zero, 0.001)])
        assert pairs[0] == pairs[1]
        assert controllers[0].result == controllers[1].result
    limit = 0.001 + 1e-12
    target = np.array([limit, np.nextafter(limit, 1.0)])
    _, velocity = native.limit_joints(zero, target, zero, np.ones(2), 0.001)
    np.testing.assert_array_equal(velocity, [0.0, 1.0])
