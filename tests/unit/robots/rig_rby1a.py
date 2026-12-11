"""Small test rig: the room's engine settings (HEAD of tests/unit/behaviors/rig.py, i.e. PHYSICS of roboaide/physics/model.py) + a floor +
this robot. The floor has the friction of laminate flooring (laminate_floor in materials.py), as in S01."""
import warnings

import mujoco
from scipy.spatial.transform import Rotation

from roboaide.physics import materials
from tests.unit.behaviors import rig as testkit

PREFIX = "rby1a/"


def floor_xml(size=20.0):
    mu, tors, roll = materials.friction(materials.FLOOR)
    return f'<geom name="floor" type="plane" size="{size} {size} .1" friction="{mu} {tors} {roll}"/><light pos="0 0 4" dir="0 0 -1"/>'


def scene(extra_world="", extra_asset="", pose=(0.0, 0.0, 0.0), prefix=PREFIX, home=True, robot_spec=None):
    """Returns (model, data, driver). pose = (x, y, heading in degrees). extra_world is extra content for <worldbody>."""
    from roboaide.robots.rby1a import Driver, build, patch
    xml = (testkit.HEAD + "<asset>" + extra_asset + "</asset><worldbody>" + floor_xml() + extra_world + "</worldbody></mujoco>")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = mujoco.MjSpec.from_string(xml)
        rs = robot_spec if robot_spec is not None else build()
        frame = spec.worldbody.add_frame(pos=[pose[0], pose[1], 0.0],
                                         quat=Rotation.from_euler("z", pose[2], degrees=True).as_quat(scalar_first=True))
        from roboaide.robots import meshpack
        meshpack.attach(spec, rs, prefix=prefix, frame=frame)
        model = spec.compile()
    data = mujoco.MjData(model)
    driver = Driver(model, data, prefix=prefix)
    if home:
        driver.set_pose(patch.HOME)
    mujoco.mj_forward(model, data)
    return model, data, driver


def run(model, data, driver, seconds, each=None):
    for _ in range(int(round(seconds / model.opt.timestep))):
        driver.step()
        mujoco.mj_step(model, data)
        if each is not None:
            each()
