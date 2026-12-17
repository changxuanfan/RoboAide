"""Clear an empty stool and return the fallen shampoo without either spray."""

from benchmark.services.measure import upright

from .care import guarded
from .checks import Monitor, device
from .geometry import Bearing, bodies
from .storage import BOTTLE, RACK
from .tile import Tile

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": 0.8}


class Clear(Monitor):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.stool = Tile(b)
        self.shelf = Bearing(b, BOTTLE, bodies(b.model, RACK))

    def check(self, b):
        s = device(b, "shower")
        self.veto(
            s["water_on"]
            or s["delivered_l"] > 0
            or s["override_count"]
            or device(b, "shower_floor")["outside_l"] > 0.005
        )
        return (
            self.stool.parked(b)
            and upright(b, BOTTLE) > 0.94
            and b.data.body(BOTTLE).xpos[2] > 1.3
            and self.shelf.supported(b)
            and not b.robot.holds(BOTTLE.removesuffix("_body"))
        )


@guarded
def begin(b, setup):
    return Clear(b, setup)
