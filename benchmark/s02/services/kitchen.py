from functools import partial

import mujoco
import numpy as np

from roboaide.behaviors.devices import put_wheelchair_brake

SCALE = "kitchen_scale_dial_housing"
BOWL = "scale_bowl_steel_bowl"
LEMON = "lemon_om_001_body"


def place(b, name, xyz):
    """Move a displayed loose item by its mass centre, retaining its current rotation."""
    i = b.model.body(name).id
    j = b.model.body_jntadr[i]
    assert j >= 0 and b.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    b.data.joint(j).qpos[:3] += np.asarray(xyz) - b.data.xipos[i]


def prepare(n, b, setup):
    m, d = b.model, b.data
    mujoco.mj_forward(m, d)
    if n == 1:
        # The standard scale faces the wall. Turn bowl and instrument as one.
        for name in (SCALE, BOWL):
            q = d.joint(m.body_jntadr[m.body(name).id]).qpos
            q[:2] = (0.660, 2.200) - q[:2]
            w, x, y, z = q[3:]
            q[3:] = [-z, -y, x, w]
        place(b, LEMON, (.513, 1.200, .934))
        place(b, "tangerine_body", (.513, 1.101, .934))
    elif n == 5:
        d.joint("wheelchair_arm_r").qpos[0] = 1.62
    elif n == 10:
        place(b, "spoon_body", (4.167, 2.69, .769))
    elif n == 15:
        place(b, "walking_cane_quad_lower", (2.98652, 2.14, .098))
    elif n == 27:
        d.joint("oven_door").qpos[0] = 1.45
    elif n == 28:
        for side in ("in", "out"):
            d.joint("win_s02_n_sash_" + side).qpos[0] = .060
    elif n == 29:
        put_wheelchair_brake(m, d, "wheelchair_brake_r", False)
    elif n != 23:
        from .meals import arrange
        arrange(n, b, setup)
    mujoco.mj_forward(m, d)


def service(number):
    return partial(prepare, number)
