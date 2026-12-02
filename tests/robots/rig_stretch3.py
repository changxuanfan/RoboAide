"""Small model: a floor (laminate floor friction) plus Stretch 3, optionally with a few more things. Engine settings from PHYSICS of
roboaide/physics/model.py (as in the room)."""
import warnings

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from roboaide.physics import model as W
from roboaide.physics import materials as MAT
from roboaide.robots.stretch3.patch import build

PREFIX = "robot/"
FLOOR_MU = MAT.friction(MAT.FLOOR)


def scene(world_xml="", asset_xml="", pose=(0.0, 0.0, 0.0), prefix=PREFIX, mass_kg=None, physics=None, edit=None):
    """Returns (model, data). pose = (x, y, heading in degrees). edit(robot_spec) changes the robot before attaching (e.g. hangs a load
    at the grasp centre)."""
    mu, tors, roll = FLOOR_MU
    xml = (W.head(physics).replace("<mujoco>", '<mujoco><compiler angle="radian"/>', 1) + "<asset>" + asset_xml + "</asset><worldbody>"
           + f'<geom name="floor" type="plane" size="10 10 .1" friction="{mu} {tors} {roll}"/><light pos="0 0 3" dir="0 0 -1"/>'
           + world_xml + "</worldbody></mujoco>")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = mujoco.MjSpec.from_string(xml)
        robot = build() if mass_kg is None else build(mass_kg)
        if edit is not None:
            edit(robot)
        frame = spec.worldbody.add_frame(pos=[pose[0], pose[1], 0.0], quat=Rotation.from_euler("z", pose[2], degrees=True).as_quat(scalar_first=True))
        spec.attach(robot, prefix=prefix, frame=frame)
        model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def settle(model, data, driver, seconds=0.5):
    for _ in range(int(round(seconds / model.opt.timestep))):
        driver.step()
        mujoco.mj_step(model, data)


def run(model, data, driver, seconds, each=None):
    n = int(round(seconds / model.opt.timestep))
    for _ in range(n):
        driver.step()
        mujoco.mj_step(model, data)
        if each is not None:
            each()


def payload(kg, body="link_grasp_center"):
    """For edit: hangs a non-colliding mass at the grasp centre (rated load test)."""
    def edit(spec):
        spec.body(body).add_geom(name="payload", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.03, 0, 0], mass=kg, contype=0, conaffinity=0, rgba=[1, 0.5, 0, 1])
    return edit


# ---------------------------------------------------------------------------------- a fixed block between the finger pads
PFX = "robot/"


def gripper_scene(world_xml="", pct=110.0):
    """The whole robot with the arm out 0.2 m, the lift at 0.6 m and the wrist pointing outward; returns (model, data, driver)."""
    import mujoco
    from roboaide.robots.stretch3 import Driver, place
    m, d = scene(world_xml=world_xml)
    place(m, d, PFX, (0, 0, 0), gripper_pct=pct)
    q = lambda n: m.jnt_qposadr[m.joint(PFX + n).id]
    d.qpos[q("joint_lift")] = 0.6
    for n in ("joint_arm_l0", "joint_arm_l1", "joint_arm_l2", "joint_arm_l3"):
        d.qpos[q(n)] = 0.05
    d.qpos[q("joint_wrist_yaw")] = 0.0
    mujoco.mj_forward(m, d)
    drv = Driver(m, d, PFX)
    settle(m, d, drv, 0.3)
    return m, d, drv


def block_xml(width):
    """A rigid block of this width fixed in the world between the two finger pads."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    m, d, drv = gripper_scene(pct=120)
    drv.native.end_of_arm.move_to("stretch_gripper", 120)
    run(m, d, drv, 1.5)
    tl, tr = ([g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == PFX + f"rubber_tip_{s}" and m.geom_contype[g]][0] for s in ("left", "right"))
    pl, pr = d.geom_xpos[tl].copy(), d.geom_xpos[tr].copy()
    center, axis = (pl + pr) / 2, (pl - pr) / np.linalg.norm(pl - pr)
    z = np.array([0, 0, 1.0]) - axis * axis[2]
    z /= np.linalg.norm(z)
    quat = Rotation.from_matrix(np.c_[axis, np.cross(z, axis), z]).as_quat(scalar_first=True)
    return (f'<body name="blk" pos="{center[0]} {center[1]} {center[2]}" quat="{quat[0]} {quat[1]} {quat[2]} {quat[3]}">'
            f'<geom name="blk" type="box" size="{width / 2} 0.03 0.03"/></body>')


def squeeze(width, cap=None, force_n=None, seconds=1.5):
    """Close on a fixed block of this width, with the overload protection off. `cap`: the slide's force limit in N, the calibration
    table not used (this is how the table is measured); or `force_n`: through the gripper interface (this is how the table is checked).
    Returns (mean normal force of the two sides, slide position, the force limit in effect)."""
    import mujoco
    import numpy as np
    from roboaide.robots.stretch3 import params as P
    m, d, drv = gripper_scene(block_xml(width), pct=120)
    g = drv.native.end_of_arm.get_joint("stretch_gripper")
    g.overload_sentry = False
    if cap is not None:
        from roboaide.robots.stretch3.patch import GRIP_SLIDE_FORCE_MAX
        g.calibrated = False                     # no table lookup: force limit = full scale × force_limit_n / 33
        g.force_limit_n = cap * P.GRIPPER["grip_force_max_n"] / GRIP_SLIDE_FORCE_MAX
        g.move_to(-100)
    else:
        drv.gripper("right", 0.0, force_n)
    run(m, d, drv, seconds)
    blk = m.geom("blk").id
    f = np.zeros(6)
    per = {"left": 0.0, "right": 0.0}
    for i in range(d.ncon):
        c = d.contact[i]
        if blk in (c.geom1, c.geom2):
            other = c.geom2 if c.geom1 == blk else c.geom1
            mujoco.mj_contactForce(m, d, i, f)
            per["left" if "left" in m.body(m.geom_bodyid[other]).name else "right"] += f[0]
    return (per["left"] + per["right"]) / 2, float(d.qpos[g.qa]), float(m.actuator_forcerange[g.a][1])
