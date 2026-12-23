"""Rejecting one unsupported placement must leave the rest of the search intact."""
from types import SimpleNamespace

import numpy as np
import pytest

from roboaide.robots import clearance, interface


def test_skip_unsupported_pose(monkeypatch):
    d = SimpleNamespace(qpos=np.zeros(2), qvel=np.zeros(2))
    tried = []

    def place(x, y, yaw):
        tried.append((x, y))
        np.testing.assert_array_equal(d.qpos, 0.)
        d.qpos[:] = [x, y]
        if len(tried) == 1:
            raise interface.PlacementRejected("unloaded foot")

    robot = SimpleNamespace(name="g1", place=place)
    monkeypatch.setattr(interface.mujoco, "mj_forward", lambda *_: None)
    monkeypatch.setattr(clearance, "clearance", lambda *_: (.11, "", ""))
    spec = (robot, None, d, (1., 0., 0.), {}, .10)
    placed, _ = clearance.free_pose(*spec, step=.05, reach=.05, disc=True)
    assert tried == [(1., 0.), (.95, 0.)]
    assert placed == (.95, 0., 0.)

    def fail(*args):
        raise RuntimeError("unexpected simulation failure")

    robot.place = fail
    with pytest.raises(RuntimeError, match="unexpected simulation failure"):
        clearance.free_pose(*spec, step=.05, reach=.05, disc=True)
