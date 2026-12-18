import mujoco

from .geometry import bounds, collider_bounds

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": 1.5}
TEAL = "wash_brush_teal_body"
PASTE = "wash_toothpaste_body"
TRAY = "daily_rinse_dish_body"


def prepare(b, setup):
    m, d = b.model, b.data
    d.joint(TRAY + "_free").qpos[:2] = [2.805, .388]
    d.joint(PASTE + "_free").qpos[:3] = [3.04, .365, .8403]
    q = d.joint(TEAL + "_free").qpos
    q[:3] = [2.785, .205, .860]
    q[3:] = [.5**.5, 0., .5**.5, 0.]
    d.joint("tap_lift").qpos[0] = .292
    mujoco.mj_forward(m, d)
    q[2] += .84035 - bounds(b, collider_bounds(b, TEAL))[0][2]
