"""Motor kernels must preserve the drivers' update order, clipping and live inputs."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from robocare import acceleration

native = pytest.importorskip("robocare.physics._accelerated")


def test_group_feed_forward_uses_current_bias_and_damping():
    rng = np.random.default_rng(6503)
    for n in (1, 2, 7):
        dofs = rng.permutation(n).astype(np.int32)
        slots = rng.permutation(n).astype(np.int64)
        ctrl = np.zeros(n)
        bias, damping, target, velocity, kp, kv = rng.random((6, n))
        for _ in range(3):
            bias *= -2.0
            damping += 0.01
            native.position_group(ctrl, bias, damping, dofs, slots, target, velocity, kp, kv)
            ff = bias[dofs] + damping[dofs] * velocity
            np.testing.assert_array_equal(ctrl[slots], target + (kv * velocity + ff) / kp)


def test_body_mode_and_hand_backdrive_use_different_limits():
    commands = [
        SimpleNamespace(q=0.0, dq=0.0, kp=0.0, kd=0.0, tau=x, mode=i % 2)
        for i, x in enumerate([4.0, 4.0, 4.0, -4.0, -4.0, -4.0])
    ]
    q, v = np.zeros(6), np.array([-1.0, -2.0, 2.0, 1.0, 2.0, -2.0])
    dofs = np.arange(6, dtype=np.int32)
    slots = np.arange(6, dtype=np.int64)[::-1].copy()
    ctrl = q.copy()
    native.motor_pd(ctrl, q, v, dofs, dofs, slots, commands)
    np.testing.assert_array_equal(ctrl[slots], [0.0, 4.0, 0.0, -4.0, 0.0, -4.0])
    args = np.ones(6), np.full(6, 3.0), np.array([2.0, 2.0, 2.0, 2.0, 4.0, 0.5]), 1.0
    native.motor_pd(ctrl, q, v, dofs, dofs, slots, commands, *args)
    np.testing.assert_array_equal(ctrl[slots], [1.0, 2.0, 1.0, -1.0, -3.0, -0.5])
    native.motor_pd(ctrl, q, v, dofs, dofs, slots, None, *args)
    assert not ctrl.any()


def test_hold_integral_limits_and_mode_switch_match_python():
    from robocare.robots.rby1a.driver import Driver

    d = SimpleNamespace(ctrl=np.zeros(2), qpos=np.zeros(1), qfrc_bias=np.ones(1))
    reference = SimpleNamespace(
        data=d,
        dt=0.001,
        jid=["arm"],
        mode={"g": "position"},
        group_of={"arm": "g"},
        integ={"arm": 0.0},
        limits={"arm": {"effort": 3.0}},
        gains={"arm": (55.0, 0.5)},
        hold={"arm": 0.25},
        qadr={"arm": 0},
        vadr={"arm": 0},
        apos={"arm": 0},
        aff={"arm": 1},
    )
    candidate = copy.deepcopy(reference)
    for tick in range(64):
        for driver, fast in ((reference, False), (candidate, True)):
            driver.mode["g"] = "relaxed" if tick % 3 == 2 else "position"
            driver.data.qpos[0] = 100.0 if tick < 30 else -100.0
            with acceleration.fast_devices(fast):
                Driver._write_hold(driver, {"arm": -6.0}, {"arm": 0.125})
        assert reference.integ == candidate.integ
        np.testing.assert_array_equal(d.ctrl, candidate.data.ctrl)


def test_base_arrival_and_scalar_ramp_follow_vector_rules():
    from robocare.robots.rby1a.driver import _base_reached, _ramp

    rng = np.random.default_rng(47991)
    target = rng.standard_normal((192, 2))
    target[:2] = [[0.0, -0.0], [-1.0, 1.0]]
    limit = 1e-9 + 1e-5 * np.abs(target)
    for sign in (-1, 1):
        edge = target + sign * limit
        for cur in (edge, np.nextafter(edge, target), np.nextafter(edge, sign * np.inf)):
            close = np.isclose(cur, target, atol=1e-9).all(axis=1)
            np.testing.assert_array_equal([_base_reached(a, b) for a, b in zip(cur, target)], close)
    step = rng.uniform(1e-8, 0.02, size=target.shape)
    for cur in (target, target + step, target - step, rng.standard_normal(target.shape)):
        expected = cur + np.clip(target - cur, -step, step)
        actual = np.array([_ramp(a, b, c) for a, b, c in zip(cur.flat, target.flat, step.flat)])
        np.testing.assert_array_equal(actual.view(np.uint64), expected.ravel().view(np.uint64))
    assert not _base_reached([np.nan, 0.0], [0.0, 0.0])
    assert not _base_reached([0.0, 0.0], [np.inf, 0.0])
    assert np.isnan(_ramp(np.nan, 0.0, 1.0))
