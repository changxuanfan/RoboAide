"""Sensor readings are sampled every tick, independently of reporting and tare commands."""

from collections import deque
from types import SimpleNamespace as NS

import numpy as np

from robocare.robots.interface import Robot

SIDES = ("left", "right")


def _robot(name, driver, window):
    robot = Robot.__new__(Robot)
    robot.name, robot.driver = name, driver
    robot.d = NS(actuator_force=np.zeros(120), qfrc_actuator=np.zeros(100), sensordata=np.zeros(50))
    robot.n_avg = window
    robot._hist = deque(maxlen=window)
    return robot


def test_window_uses_individual_finger_minimum_before_averaging():
    groups = {"hand_" + s: dict(act=[i, i + 1], names=[s + "_a", s + "_b"]) for s, i in zip(SIDES, [0, 2])}
    sensor = {(s, k): (12 * i + 4 * j, 3) for i, s in enumerate(SIDES) for j, k in enumerate(("force", "torque"))}
    r = _robot("tiago_dual", NS(groups=groups, sensor=sensor), 3)
    for forces in ((300.0, 300.0), (-1.0, 9.0), (7.0, -2.0)):
        r.d.actuator_force[:2] = forces
        r.d.sensordata[:] = abs(forces[0])
        r._hist.append(r._force_sample())
    r.d.actuator_force[:2] = -3.0, -5.0
    r.d.sensordata[:] = np.arange(50)
    raw, avg = r._force_window()
    assert raw["joints", "left_a"] == -3.0
    assert avg["joints", "left_a"] == 1.0
    assert raw["grippers", "left"] == 3.0
    assert avg["grippers", "left"] == 2.0
    ft = np.array([0.0, 1.0, 2.0, 4.0, 5.0, 6.0])
    np.testing.assert_array_equal(raw["ft", "left"], ft)
    np.testing.assert_array_equal(avg["ft", "left"], (ft + 8) / 3)
    assert len(r._hist) == 3


def test_tare_does_not_change_prior_samples():
    driver = NS(jid=["arm"], vadr={"arm": 14}, wheel_v=[90, 91], finger_act={"left": 7, "right": 9})
    r = _robot("rby1a", driver, 2)
    bias = np.zeros(6)
    driver.ft = lambda side: r.d.sensordata[:6] - bias
    r.d.sensordata[:] = 10.0
    r.d.qfrc_actuator[90] = 5.0
    r._hist.append(r._force_sample())
    bias[:] = 10.0
    r.d.qfrc_actuator[90] = -3.0
    raw, avg = r._force_window()
    assert avg["joints", "left_wheel"] == 1.0
    np.testing.assert_array_equal(raw["ft", "right"], np.zeros(6))
    np.testing.assert_array_equal(avg["ft", "right"], np.full(6, 5.0))


def test_g1_pad_force_is_zero_without_opposition():
    from robocare.robots.g1.model import BODY_JOINTS, HAND_JOINTS, PAD_NAMES

    pads = {s: np.arange(len(PAD_NAMES)) + 20 * i for i, s in enumerate(SIDES)}
    hardware = NS(
        body_act=np.arange(len(BODY_JOINTS)), hand_act={s: np.arange(len(HAND_JOINTS[s])) for s in SIDES}, pad_adr=pads
    )
    r = _robot("g1", NS(robot=hardware), 1)
    r.d.sensordata[PAD_NAMES.index("thumb_tip")] = 6.0
    r._hist.append(r._force_sample())
    assert r._force_window()[0]["grippers", "left"] == 0.0
    r.d.sensordata[PAD_NAMES.index("middle_pad")] = 4.0
    raw, avg = r._force_window()
    assert raw["grippers", "left"] == avg["grippers", "left"] == 4.0
    assert raw["grippers", "right"] == 0.0
