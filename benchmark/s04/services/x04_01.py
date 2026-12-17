"""Set a clean cup beside the seated resident."""
import numpy as np

from benchmark.home.service import configure
from benchmark.services.equipment import released

from .apartment_x import Seat
from .checks import Monitor
from .geometry import Bearing

SCENE_STATE = "x04"
SETUP = {"settle_s": .7}
ITEM = "on_shoe_bench_tooth_mug_body"
STOOL = "s04/shower_stool_stool"
PACK = "kept_on_bedside_table_00_tissue_pack_1_body"


def prepare(b, setup):
    configure(b, setup, {"stage": {STOOL: [-3.191, 1.034, .0006]}, "keep": [ITEM]})


class Offer(Monitor):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.station = Seat(b, STOOL)
        self.cup = Bearing(b, ITEM, STOOL)
        self.state["pack"] = b.data.body(PACK).xipos.tolist()
        self.state["up"] = b.data.body(ITEM).xmat.reshape(3, 3)[2].tolist()

    def check(self, b):
        d = b.data
        self.station.check(self, b)
        cup = d.body(ITEM)
        self.veto(np.linalg.norm(d.body(PACK).xipos - self.state["pack"]) > .04)
        gap = np.linalg.norm(cup.xipos - d.body("p_wrist.L").xpos)
        self.readings["wrist_distance_m"] = float(gap)
        return (gap <= .225 and np.linalg.norm(cup.xipos - self.station.wrist) <= .225
                and self.station.clear(b, ITEM) and released(b) and cup.xmat.reshape(3, 3)[2] @ self.state["up"] > .97
                and not b.robot.holds(ITEM.removesuffix("_body")) and self.cup.supported(b))


def begin(b, setup):
    return Offer(b, setup)
