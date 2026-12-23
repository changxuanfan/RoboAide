"""Encoder integration must match the original per-step wheel kinematics."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from roboaide.robots.tiago_dual.controllers import OmniDriveController
from roboaide.robots.tool_layer import WheelOdom


@pytest.mark.parametrize("name", ["tiago_dual", "rby1a", "stretch3"])
def test_encoder_updates_match_vector_kinematics(name):
    rng = np.random.default_rng(2026)
    base = OmniDriveController(lambda: 0.)
    data = SimpleNamespace(time=0., qpos=rng.normal(size=12))
    indices = iter([8, 1, 5, 3])
    model = SimpleNamespace(jnt_qposadr=np.arange(12, dtype=np.int32),
                            joint=lambda _: SimpleNamespace(id=next(indices)))
    odom = WheelOdom(SimpleNamespace(name=name, prefix="", m=model, d=data, driver=SimpleNamespace(base_ctrl=base)))
    q = data.qpos[odom.qadr]
    x = y = yaw = t = 0.
    velocity = np.zeros(3)
    for step in range(400):
        # Include repeated timestamps, wheel reversals and yaw wrapping.
        data.time += .001 if step % 9 else 0.
        data.qpos[:] += rng.normal(size=12)
        delta = data.qpos[odom.qadr] - q
        q = data.qpos[odom.qadr]
        if name == "tiago_dual":
            c = base.config
            k = c["wheel_pair_separation"] / 2 + c["wheel_separation"] / 2
            fl, fr, rl, rr = delta
            expected = np.array([(fl + fr + rl + rr) / 4, (-fl + fr + rl - rr) / 4,
                                 (-fl + fr - rl + rr) / (4 * k)]) * c["wheel_radius"]
            np.testing.assert_array_equal(base.forward(delta), expected)
            dx, dy, dyaw = expected
        else:
            left, right = delta * odom.r
            dx, dy, dyaw = (left + right) / 2., 0., (right - left) / odom.sep
        mid = yaw + dyaw / 2.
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
