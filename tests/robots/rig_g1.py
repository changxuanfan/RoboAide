"""Test rig of the G1 tests: the robot alone on a floor with its driver (Sim), and a velocity measurement."""
import mujoco
import numpy as np
from roboaide.robots.g1.driver import Driver
from roboaide.robots.g1.model import standalone


class Sim:
    def __init__(self, extra=None, x=0.0, y=0.0, yaw=0.0):
        self.m, self.d = standalone(extra=extra)
        self.drv = Driver(self.m, self.d)
        self.drv.place(x, y, yaw)
        self.peak = {}

    def run(self, seconds, each=None):
        m, d, drv = self.m, self.d, self.drv
        for _ in range(int(round(seconds / m.opt.timestep))):
            drv.step()
            mujoco.mj_step(m, d)
            if each:
                each()
            if drv.robot.fallen:
                return False
        return True

    def tilt(self):
        return self.drv.robot.tilt_deg()


def body_velocity(sim, seconds):
    """Mean body-frame velocity (vx, vy) and yaw rate."""
    m, d, r = sim.m, sim.d, sim.drv.robot
    rows = []

    def each():
        rot = d.xmat[r.base].reshape(3, 3)
        v = rot.T @ d.qvel[r.walker.free_v:r.walker.free_v + 3]
        rows.append([v[0], v[1], d.qvel[r.walker.free_v + 5]])
    ok = sim.run(seconds, each)
    return ok, np.mean(rows, axis=0) if rows else np.full(3, np.nan)


# ---------------------------------------------------------------------------------- a fixed block in the Dex3 hand
def grip_scene(width=None, side="left"):
    """The whole robot without gravity, pelvis and wrist welded to the world, one hand around a fixed block.
    Returns (model, data, driver, the block's body id, the set of the hand's bodies). The block is 55% of the largest opening wide
    by default. It is fixed because the three fingers have their own motors and no linkage: the thumb side and the two-finger side
    press as hard as their own joint torques allow, and are measured separately; the grip on a movable object is the smaller of the two."""
    import mujoco
    import numpy as np
    from roboaide.robots.g1.driver import Driver
    from roboaide.robots.g1.model import build, apply_physics
    width = width or 0.55 * 0.056
    first = apply_physics(build())
    first.option.gravity = [0, 0, 0]
    m0 = first.compile()
    d0 = mujoco.MjData(m0)
    drv = Driver(m0, d0)
    pose = drv._hand_pose(side, 0.0)
    d0.qpos[drv.robot.hand_q[side]] = pose
    mujoco.mj_forward(m0, d0)
    site = m0.site(f"{side}_ee").id
    pos, rot = d0.site_xpos[site].copy(), d0.site_xmat[site].reshape(3, 3).copy()
    spec = apply_physics(build())
    spec.option.gravity = [0, 0, 0]
    spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1="base", objtype=mujoco.mjtObj.mjOBJ_BODY)
    spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1=f"{side}_wrist_yaw_link", objtype=mujoco.mjtObj.mjOBJ_BODY)     # the arm motors do no work here
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.flatten())
    blk = spec.worldbody.add_body(name="calib_block", pos=list(pos), quat=list(quat))
    blk.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.04, width / 2, 0.012], mass=0.2, friction=[1.0, 0.005, 0.0001])
    m = spec.compile()
    d = mujoco.MjData(m)
    drv = Driver(m, d)
    d.qpos[drv.robot.hand_q[side]] = pose
    mujoco.mj_forward(m, d)
    fingers = {b for b in range(m.nbody) if f"{side}_hand_" in m.body(b).name or m.body(b).name == f"{side}_wrist_yaw_link"}
    return m, d, drv, m.body("calib_block").id, fingers


def contact_force(m, d, block, fingers, split=False):
    """Sum of the normal forces between the fingers and the block; split=True: (thumb side, two-finger side, other)."""
    import mujoco
    import numpy as np
    out = np.zeros(3)
    w = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        a, b = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if (a == block and b in fingers) or (b == block and a in fingers):
            mujoco.mj_contactForce(m, d, i, w)
            name = m.body(b if a == block else a).name
            out[0 if "thumb" in name else 1 if ("index" in name or "middle" in name) else 2] += w[0]
    return out if split else float(out.sum())
