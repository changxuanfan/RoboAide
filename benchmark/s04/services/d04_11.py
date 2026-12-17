"""Recover mixed cleaning equipment without disturbing the medical section."""
import numpy as np

from benchmark.services.measure import joint

from .care import guarded
from .checks import device
from .geometry import bodies
from .grooming import LOW
from .storage import PACK, Places, lay

SCENE_STATE = "wheelchair"
OPTIONS = {"robot_pose": [3.05, 2.2, 180.]}
SETUP = {"settle_s": .8}
DOOR = "linen_cabinet_door_ue"
KIT = tuple("f_lc_band0_" + n + "_body" for n in ("5", "8", "9", "11"))
SECTION = ("linen_cabinet_carcass", ([2.48, 2.62, 1.32], [3., 2.98, 1.46]))


def prepare(b, setup):
    lay(b, {PACK: (2.558, 2.722, 1.319), KIT[0]: (2.81, .389, .84),
            KIT[1]: (2.94, .387, .84), KIT[2]: (3.053, .388, .84), KIT[3]: (3.055, .228, .84)})


class Reset(Places):
    slots = {PACK: LOW, **{n: SECTION for n in KIT}}

    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.care = bodies(b.model, ("f_lc_band1_low", "f_lc_band1_tall", "f_lc_band0_2_", "f_lc_band0_3_"))
        self.state["protected"] = b.data.xipos[self.care].tolist()

    def check(self, b):
        self.veto(np.max(np.linalg.norm(b.data.xipos[self.care] - self.state["protected"], axis=1)) > .025)
        opened = not device(b,"catch_" + DOOR)["latched"]
        if opened:
            self.state["accessed"]=True
        return (super().check(b) and self.state.get("accessed") and not opened
                and abs(joint(b, DOOR)) < .02)


@guarded
def begin(b, setup):
    return Reset(b, setup)
