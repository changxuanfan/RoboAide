"""Place loose objects by readable opening landmarks and assess their independent support."""
import numpy as np

from benchmark.services.measure import mask

from .checks import Monitor
from .geometry import Bearing, bodies, bounds, collider_bounds

TOP = "vanity_top"
EAST = "shelves_east_shelf"
RACK = "shower_shelves_shelf"
BASKET = "f_floor_10_body"
PACK = "f_lc_band2_4_body"
CLEAN = "f_ledge_s_1_body"
USED = "f_ledge_s_7_body"
JAR = "f_shelf_e0_1_body"
BALM = "f_shelf_e0_2_body"
BOWL = "f_lc_band2_6_body"
CUP = "f_v_deck_e2_0_body"
BRUSH = "f_shower_sh0_3_body"
ROUND = "f_shower_sh2_1_body"
SPONGE = "f_shower_sh1_2_body"
THERMO = "f_shower_sh0_2_body"
BOTTLE = "f_shower_sh1_0_body"
DRAWER = "vanity_drawer_top"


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


class Places(Monitor):
    slots = {}

    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.supports = {}
        for n, (name, limits) in self.slots.items():
            if isinstance(name, tuple):
                surface = mask(b.model, *name)
            elif name in (TOP, RACK, EAST):
                surface = bodies(b.model, name)
            else:
                surface = mask(b.model, name, subtree=True)
            self.supports[n] = Bearing(b, n, surface)

    def check(self, b):
        good = []
        for n, support in self.supports.items():
            c = b.data.xipos[support.body]
            lo, hi = self.slots[n][1]
            if (np.all(c >= lo) and np.all(c <= hi) and support.supported(b)
                    and not b.robot.holds(n.removesuffix("_body"))):
                good.append(n)
        self.readings["placed"] = good
        return len(good) == len(self.slots)
