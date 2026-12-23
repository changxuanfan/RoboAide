"""Regression tests with measured motion, without relying on solver internals."""
import mujoco
import pytest

from roboaide.behaviors.core import World
from roboaide.behaviors.liquid_grid import SpillGrid
from roboaide.physics import speed, wet
from roboaide.physics.model import head


def slide(initial, final, load):
    floor = '<geom type="box" size="1 1 .01" pos="0 0 -.01" friction=".5 .001 .001"/>'
    if load is not None:
        floor = f'<body>{floor}</body>'
    other = (f'<body pos="-.5 0 .1"><freejoint/><geom type="box" size=".1 .1 .1" mass="{load}"/></body>'
             if load else '')
    model = mujoco.MjModel.from_xml_string(head() + f"""<worldbody>{floor}
        <body name="cup" pos="0 0 .019999"><freejoint/>
        <geom type="box" size=".05 .05 .02" mass="{initial}" friction=".5 .001 .001"/></body>
        {other}</worldbody></mujoco>""")
    data = mujoco.MjData(model)
    world = World(model, data, [])
    speed.step(model, data, 200)
    if initial != final:
        data.qvel[0] = .2
        speed.step(model, data, 3)
        write = world.writer("body_inertial", "cup", "test", "mass")
        write((final, model.body_ipos[1].copy(), model.body_iquat[1].copy(), model.body_inertia[1] * final / initial))
        world._flush_inertial()
    data.qvel[0] = 1.
    x = data.qpos[0]
    peak = 0.
    for _ in range(300):
        speed.step(model, data)
        peak = max(peak, data.qpos[2] - .02)
    return data.qpos[0] - x, peak


def test_mass_change_preserves_coulomb_stopping_distance():
    distance, _ = slide(1., .2, None)
    assert distance == pytest.approx(1. / (2 * .5 * 9.81), abs=.003)


def test_remote_load_on_fixed_support_does_not_lift_slider():
    assert slide(1., 1., 30) == pytest.approx(slide(1., 1., None), abs=1.e-6)


def test_water_film_releases_a_sleeping_load():
    model = mujoco.MjModel.from_xml_string(head() + """<worldbody>
        <geom name="floor" type="plane" size="1 1 .1" friction=".5 .001 .001"/>
        <body name="load" pos="0 0 .02">
          <joint type="slide" axis="1 0 0" stiffness="4" springref="1"/>
          <joint type="slide" axis="0 0 1"/>
          <geom type="box" size=".05 .05 .02" mass="1" friction=".7 .001 .001"/>
        </body></worldbody></mujoco>""")
    speed.enable_sleep(model, .005)
    data = mujoco.MjData(model)
    data.qpos[1] = .2
    mujoco.mj_forward(model, data)
    grid = SpillGrid(model, data, 0, 0, 0, half=.5)
    data.qpos[1] = 0
    mujoco.mj_forward(model, data)
    wet.attach(data, grid)
    speed.step(model, data, 500)
    assert not data.ntree_awake
    grid.dump(0, 0, 1, .4)
    grid._refresh()
    speed.step(model, data, 500)
    assert data.qpos[0] == pytest.approx(.178, abs=.002)
