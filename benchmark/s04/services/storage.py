import numpy as np

from .geometry import bounds, collider_bounds

PACK = "f_lc_band2_4_body"
CLEAN = "f_ledge_s_1_body"
USED = "f_ledge_s_7_body"
JAR = "f_shelf_e0_1_body"
BALM = "f_shelf_e0_2_body"
CUP = "f_v_deck_e2_0_body"
SPONGE = "f_shower_sh1_2_body"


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
