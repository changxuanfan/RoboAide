"""Rejecting one unsupported placement must leave the rest of the search intact."""

from types import SimpleNamespace

import numpy as np
import pytest

from robocare.robots import clearance, interface


def test_skip_unsupported_pose(monkeypatch):
    d = SimpleNamespace(qpos=np.zeros(2), qvel=np.zeros(2))
    tried = []

    def place(x, y, yaw):
        tried.append((x, y))
        np.testing.assert_array_equal(d.qpos, 0.0)
        d.qpos[:] = [x, y]
        if len(tried) == 1:
            raise interface.PlacementRejected("unloaded foot")

    robot = SimpleNamespace(name="g1", place=place)
    monkeypatch.setattr(interface.mujoco, "mj_forward", lambda *_: None)
    monkeypatch.setattr(clearance, "clearance", lambda *_: (0.11, "", ""))
    spec = (robot, None, d, (1.0, 0.0, 0.0), {}, 0.10)
    placed, _ = clearance.free_pose(*spec, step=0.05, reach=0.05, disc=True)
    assert tried == [(1.0, 0.0), (0.95, 0.0)]
    assert placed == (0.95, 0.0, 0.0)

    def fail(*args):
        raise RuntimeError("unexpected simulation failure")

    robot.place = fail
    with pytest.raises(RuntimeError, match="unexpected simulation failure"):
        clearance.free_pose(*spec, step=0.05, reach=0.05, disc=True)


@pytest.mark.parametrize("name", ["s03/floor_cushion", "s05/p3_rugby_ball", "s05/rug_railway", "s06/floor_lamp"])
def test_name_of_obstacle_does_not_hide_penetration(name):
    import mujoco

    model = mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody>
        <body name="robot/base" pos="0 0 1"><freejoint/><geom size=".1"/></body>
        <body name="{name}" pos=".19 0 1"><freejoint/><geom size=".1"/></body>
    </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    with pytest.raises(ValueError, match="-0.0100 m"):
        clearance.check_fixed(model, data, "test", "staged")


def test_only_low_horizontal_supports_and_known_rugs_are_exempt():
    import mujoco

    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <geom name="plane" type="plane" size="1 1 .1"/>
        <geom name="wall" type="plane" size="1 1 .1" euler="90 0 0"/>
        <geom name="slab" type="box" size="1 1 .04" pos="0 0 -.04"/>
        <body name="s03/runner_foyer_rug"><freejoint/><geom name="carpet" type="box" size=".5 .4 .004"/></body>
        <body name="s05/rug_rug" pos="0 0 .2"><freejoint/><geom name="lifted" type="box" size=".5 .4 .004"/></body>
    </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert {model.geom(i).name for i in clearance.floor_geoms(model, data)} == {"plane", "slab", "carpet"}
