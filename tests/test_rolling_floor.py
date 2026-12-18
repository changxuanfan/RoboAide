"""Room and home floors must support the rear tyres of the wheelchair."""
import mujoco

from benchmark.common import wheel_rolling
from benchmark.home.build import ROLLING_BIT, rolling_floors


def _model():
    return mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <geom name="s04/floor" type="box" size="2 1 .05" pos="0 0 -.05"/>
        <geom name="s04/floor_plane" type="plane" size="1 1 .1" pos="0 0 -2"/>
        <geom name="s04/floor_decoration" type="sphere" size=".05" pos="5 1 .2"/>
        <geom name="s04/floor_off" type="box" size=".05 .05 .05" pos="5 1 .2"
              contype="0" conaffinity="0"/>
        <geom name="s04/table" type="box" size=".1 .1 .05" pos="4 4 .7"/>
        <body pos="0 0 .29999">
          <freejoint/>
          <geom name="wheelchair_wheel_l_prim0" type="cylinder" size=".30 .02" euler="90 0 0"/>
        </body>
      </worldbody>
    </mujoco>""")


def _check(model):
    assert int(model.geom("s04/floor").conaffinity[0]) == 1 | ROLLING_BIT
    assert int(model.geom("s04/floor_plane").conaffinity[0]) == 1 | ROLLING_BIT
    for key in ("s04/floor_decoration", "s04/floor_off", "s04/table"):
        assert not int(model.geom(key).conaffinity[0]) & ROLLING_BIT
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    assert d.ncon > 0
    for row in d.contact:
        assert {model.geom(i).name for i in row.geom} == {"s04/floor", "wheelchair_wheel_l_prim0"}


def test_room_rolling_contact():
    m = _model()
    floors = ("s04/floor", "s04/floor_plane", "s04/floor_off", "s04/floor_decoration")
    assert wheel_rolling(m, floors) == (1, 2)
    _check(m)


def test_home_namespaced_floor_and_repeated_setup():
    m = _model()
    wheel_rolling(m, ())
    assert rolling_floors(m) == 2
    assert rolling_floors(m) == 0
    _check(m)
