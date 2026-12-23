"""Motor kernels must preserve the drivers' update order, clipping and live inputs."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from roboaide import acceleration

native = pytest.importorskip("roboaide.physics._accelerated")


def test_group_feed_forward_uses_current_bias_and_damping():
    rng = np.random.default_rng(6503)
    for n in (1, 2, 7):
        dofs = rng.permutation(n).astype(np.int32)
        slots = rng.permutation(n).astype(np.int64)
        ctrl = np.zeros(n)
        bias, damping, target, velocity, kp, kv = rng.random((6, n))
        for _ in range(3):
            bias *= -2.
            damping += .01
            native.position_group(ctrl, bias, damping, dofs, slots, target, velocity, kp, kv)
            ff = bias[dofs] + damping[dofs] * velocity
            np.testing.assert_array_equal(ctrl[slots], target + (kv * velocity + ff) / kp)


def test_body_mode_and_hand_backdrive_use_different_limits():
    commands = [SimpleNamespace(q=0., dq=0., kp=0., kd=0., tau=x, mode=i % 2)
                for i, x in enumerate([4., 4., 4., -4., -4., -4.])]
    q, v = np.zeros(6), np.array([-1., -2., 2., 1., 2., -2.])
    dofs = np.arange(6, dtype=np.int32)
    slots = np.arange(6, dtype=np.int64)[::-1].copy()
    ctrl = q.copy()
    native.motor_pd(ctrl, q, v, dofs, dofs, slots, commands)
    np.testing.assert_array_equal(ctrl[slots], [0., 4., 0., -4., 0., -4.])
    args = np.ones(6), np.full(6, 3.), np.array([2., 2., 2., 2., 4., .5]), 1.
    native.motor_pd(ctrl, q, v, dofs, dofs, slots, commands, *args)
    np.testing.assert_array_equal(ctrl[slots], [1., 2., 1., -1., -3., -.5])
    native.motor_pd(ctrl, q, v, dofs, dofs, slots, None, *args)
    assert not ctrl.any()


def test_hold_integral_limits_and_mode_switch_match_python():
    from roboaide.robots.rby1a.driver import Driver

    d = SimpleNamespace(ctrl=np.zeros(2), qpos=np.zeros(1), qfrc_bias=np.ones(1))
    reference = SimpleNamespace(data=d, dt=.001, jid=["arm"], mode={"g": "position"}, group_of={"arm": "g"},
                                integ={"arm": 0.}, limits={"arm": {"effort": 3.}}, gains={"arm": (55., .5)},
                                hold={"arm": .25}, qadr={"arm": 0}, vadr={"arm": 0}, apos={"arm": 0}, aff={"arm": 1})
    candidate = copy.deepcopy(reference)
    for tick in range(64):
        for driver, fast in ((reference, False), (candidate, True)):
            driver.mode["g"] = "relaxed" if tick % 3 == 2 else "position"
            driver.data.qpos[0] = 100. if tick < 30 else -100.
            with acceleration.fast_devices(fast):
                Driver._write_hold(driver, {"arm": -6.}, {"arm": .125})
        assert reference.integ == candidate.integ
        np.testing.assert_array_equal(d.ctrl, candidate.data.ctrl)
