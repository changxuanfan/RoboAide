"""roboaide.robots.clearance: a robot placed into a free object is reported, and free_pose moves it to the nearest clear pose."""
import math

import mujoco

from roboaide.robots import clearance

XML = """<mujoco><worldbody>
  <geom name="floor" type="plane" size="5 5 0.1"/>
  <body name="robot/base" pos="0 0 0.2"><freejoint name="robot/root"/><geom type="box" size="0.25 0.25 0.2"/></body>
  <body name="cushion" pos="0.4 0 0.1"><freejoint/><geom type="box" size="0.2 0.2 0.1"/></body>
</worldbody></mujoco>"""


class Rob:
    name = "box"

    def __init__(self, m, d):
        self.d = d

    def place(self, x, y, yaw):
        self.d.qpos[0:7] = [x, y, 0.2, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]


def test_overlap_reported_and_moved():
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    rob = Rob(m, d)
    rob.place(0.0, 0.0, 0.0)
    dist, rb, other = clearance.clearance(m, d, 0.12, floors=("floor",))
    assert dist < -0.04 and rb == "robot/base" and other == "cushion"
    keep = m.geom_margin.copy()
    pose, c = clearance.free_pose(rob, m, d, (0.0, 0.0, 0.0), {}, 0.10, floors=("floor",))
    assert c[0] >= 0.10 and (m.geom_margin == keep).all()
    # the nearest clear pose: the gap to the cushion's near face (x 0.2) from the base's far face is 0.10 m
    assert math.isclose(pose[0], -0.15, abs_tol=1e-9) and pose[1] == 0.0
    assert math.isclose(d.qpos[0], pose[0], abs_tol=1e-9)        # the robot is left at the returned pose


def test_spawn_never_moves_further_than_reach():
    m = mujoco.MjModel.from_xml_string(XML.replace('pos="0.4 0 0.1"', 'pos="0.1 0 0.1"').replace('size="0.2 0.2 0.1"', 'size="0.5 0.5 0.1"'))
    d = mujoco.MjData(m)
    rob = Rob(m, d)
    try:
        clearance.spawn_pose(rob, m, d, (0.0, 0.0, 0.0), ("floor",), "test_place")
    except RuntimeError as e:
        assert "test_place" in str(e) and "box" in str(e)
    else:
        raise AssertionError("a start 0.85 m from any clear pose was accepted")
    pose, c = clearance.spawn_pose(rob, m, d, (0.0, 0.0, 0.0), ("floor",), "test_place", reach=1.0)
    assert c[0] >= clearance.CLEAR_M and math.hypot(pose[0], pose[1]) <= 1.0


def test_pose_option():
    places = {"a": (1.0, 2.0, 90.0)}
    assert clearance.pose_option(None, places, "a") == ("a", (1.0, 2.0, 90.0))
    assert clearance.pose_option("a", places, None) == ("a", (1.0, 2.0, 90.0))
    assert clearance.pose_option([3, 4, 0], places, "a") == (None, (3, 4, 0))
    try:
        clearance.pose_option("b", places, "a")
    except KeyError:
        pass
    else:
        raise AssertionError("an unknown place name was accepted")
