import mujoco
import numpy as np

from .geometry import bounds, collider_bounds

PACK = "f_lc_band2_4_body"
CLEAN = "f_ledge_s_1_body"
USED = "f_ledge_s_7_body"


def lay(b, positions):
    """Centre each loose item over its indicated opening support, with 0.4 mm air."""
    m, d = b.model, b.data
    for n, (x, y, z) in positions.items():
        i = m.body(n).id
        j = int(m.body_jntadr[i])
        if j < 0 or m.jnt_type[j] != 0:
            raise ValueError(f"Expected a free object {n}")
        bottom = bounds(b, collider_bounds(b, n))[0][2]
        d.joint(j).qpos[:3] += np.r_[x - d.xipos[i, 0], y - d.xipos[i, 1], z + .0004 - bottom]


TISSUES = "f_wc_shelf_high_4_body"
LOTION = "f_shelf_e0_0_body"
STOOL = "shower_stool_stool"
TRAY = "daily_rinse_dish_body"
PASTE = "wash_toothpaste_body"
SHORT = "f_shower_sh0_3_body"
OVAL = "f_v_drawer_top_5_body"


def stool(b, x, y):
    b.data.joint(STOOL + "_free").qpos[:] = [x, y, .0006, 1., 0., 0., 0.]


def footrests(b, setup):
    # Keep the laundry and its loaded basket together behind the chair.
    b.data.joint("f_floor_10_body_free").qpos[0] += .084
    lay(b, {CLEAN: (2.415, .789, 0.), TISSUES: (2.685, .789, 0.)})


def cleaning(b, setup):
    sponge, brush, jug = ("f_lc_band0_" + n + "_body" for n in ("5", "9", "11"))
    lay(b, {PACK: (2.558, 2.722, 1.319), sponge: (2.81, .389, .84),
            brush: (2.938, .39, .84), jug: (3.057, .255, .84)})


def lotion(b, setup):
    stool(b, 1.955, 1.02)
    lay(b, {PACK: (1.875, 1.015, .451), TRAY: (2.043, 1.02, .451),
            PASTE: (3.04, .242, .84), SHORT: (2.814, .421, .84), OVAL: (2.941, .412, .84)})


def warmer(b, setup):
    # The blue hand towel starts off its rail. Leave its native release and
    # recapture model enabled so a return to the rail can attach it again.
    name = "hang_rail_towel_hand"
    b.data.eq_active[b.model.equality(name).id] = False
    b.sim.behaviors[name].s.update(hanging=False, hook="")
    q = b.data.joint("rail_towel_hand_towel_free").qpos
    q[:] = [2.938, .537, .872, .5, .5, .5, -.5]
    mujoco.mj_forward(b.model, b.data)
    lay(b, {"rail_towel_hand_towel": (2.939, .34, .84), USED: (.225, 1.72, .451),
            TRAY: (3.332, 1.142, 1.05), PASTE: (3.337, 1.143, 1.057)})


def bin_lid(b, setup):
    lay(b, {TISSUES: (3.308, .797, .471), "f_shower_sh0_0_0_body": (2.94, .415, .84)})


def cases(b, setup):
    lay(b, {LOTION: (2.928, .421, .84)})


def side_access(b, setup):
    stool(b, 1.533, .91)
