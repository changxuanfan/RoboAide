"""Restore the drain basket and clear the vanity for the dry travel kit."""
import numpy as np

from benchmark.services.measure import joint, upright

from .care import guarded
from .checks import device
from .geometry import bodies
from .grooming import DRY
from .storage import CUP, Places, lay

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": .8}
DRAIN = "f_mc_floor_w_1_basket"
POUCH = "f_lc_drawer_a_6_body"


def prepare(b, setup):
    lay(b, {DRAIN: (2.979, .379, .84), POUCH: (2.996, .435, .667), CUP: (3.335, 1.14, 1.05)})


class Travel(Places):
    slots = {CUP: DRY, POUCH: DRY,
             DRAIN: ("mirror_cabinet_carcass", ([2.45, -.17, 1.215], [2.61, 0, 1.3]))}

    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.protected = bodies(b.model, ("f_mc_floor_w_0_", "f_mc_floor_w_2_", "f_mc_floor_w_3_"))
        self.state["origin"] = b.data.xipos[self.protected].tolist()

    def check(self, b):
        self.veto(np.linalg.norm(b.data.xipos[self.protected] - self.state["origin"], axis=1).max() > .012)
        self.veto(joint(b,"f_mc_floor_w_0_lid")>.09)
        for door in ("mirror_cabinet_door","vanity_drawer_top"):
            if not device(b, "catch_"+door)["latched"] and abs(joint(b, door))>.012:
                self.state[door]=True
        accessed=self.state.get("mirror_cabinet_door") and self.state.get("vanity_drawer_top")
        xy = b.data.body(POUCH).xipos[:2]
        placed=super().check(b)
        self.veto(placed and not accessed)
        return (placed and np.linalg.norm(xy-[2.979,.379])<.09
                and np.linalg.norm(xy-b.data.body(CUP).xipos[:2])<.29 and upright(b, CUP) > .94 and upright(b, DRAIN) > .94
                and device(b, "catch_mirror_cabinet_door")["latched"]
                and device(b, "catch_vanity_drawer_top")["latched"])


@guarded
def begin(b, setup):
    return Travel(b, setup)
