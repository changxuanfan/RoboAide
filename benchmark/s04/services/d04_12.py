"""Recover the two closed cases while preserving medication and the lower case."""
import numpy as np

from benchmark.services.measure import joint

from .care import guarded
from .checks import device
from .geometry import Bearing, bodies
from .grooming import DRY, LOTION, LOW
from .storage import BALM, PACK, Places, lay

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": .8}
CASES = ("f_mc_shelf2_e_4", "f_mc_shelf2_e_5")
MIRROR = "mirror_cabinet_door"


def prepare(b, setup):
    lay(b, {PACK: (2.8, .376, .84), LOTION: (2.954, .374, .84), BALM: (3.068, .245, .84)})


class Private(Places):
    slots = {PACK: LOW, LOTION: LOW,
             BALM: ("mirror_cabinet_carcass", ([2.21, -.18, 1.215], [2.89, .008, 1.996]))}

    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.pair = [Bearing(b, name + "_base", bodies(b.model, "vanity_top"), subtree=True) for name in CASES]
        self.private = bodies(b.model, ("f_mc_shelf1_e_1", "f_mc_pill_", "f_mc_shelf1_e_0",
                                        "f_mc_shelf1_w_0", "f_mc_shelf1_w_1", "f_mc_floor_e_"))
        self.neighbor = bodies(b.model, "f_mc_shelf2_e_0")
        self.state["levels"] = b.data.xipos[self.neighbor, 2].tolist()
        self.state["protected"] = b.data.xipos[self.private].tolist()

    def check(self, b):
        self.veto(joint(b, "f_mc_shelf1_e_1_lid") > .09 or
                  any(joint(b, n + "_lid_hinge") > .09 for n in CASES))
        self.veto(np.max(np.linalg.norm(b.data.xipos[self.private] - self.state["protected"], axis=1)) > .018)
        # Guard against knocking the neighboring cosmetic bottle off the shelf.
        self.veto(np.any(b.data.xipos[self.neighbor, 2] < np.array(self.state["levels"]) - .10))
        if not device(b,"catch_" + MIRROR)["latched"]:
            self.state["accessed"]=True
        for name, bearing in zip(CASES, self.pair):
            c = b.data.xipos[bearing.body]
            if (not np.all(c >= DRY[1][0]) or not np.all(c <= DRY[1][1])
                    or not bearing.supported(b) or b.robot.holds(name)):
                return False
        return super().check(b) and self.state.get("accessed") and device(b, "catch_" + MIRROR)["latched"]


@guarded
def begin(b, setup):
    return Private(b, setup)
