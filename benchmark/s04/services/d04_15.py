"""Separate clean linen from used linen and make the clean shelf available."""
from .care import guarded
from .checks import device
from .geometry import Bearing, bodies
from .storage import BASKET, CLEAN, EAST, PACK, TOP, USED, Places, lay

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": .8}


def prepare(b, setup):
    lay(b, {PACK: (3.348, 1.13, 1.05), CLEAN: (3.026, .367, .84), USED: (.225, 1.72, .451)})


class Laundry(Places):
    slots = {CLEAN: (EAST, ([3.26, .78, 1.05], [3.5, 1.26, 1.16])),
             USED: (BASKET, ([2.10, 1.81, .01], [2.59, 2.27, .23])),
             PACK: (TOP, ([2.65, .01, .84], [3.13, .52, .94]))}

    def __init__(self,b,setup):
        super().__init__(b,setup)
        self.dirty=Bearing(b,USED,bodies(b.model,TOP))
        self.clean_laundry=Bearing(b,CLEAN,BASKET)
        self.used_shelf=Bearing(b,USED,bodies(b.model,EAST))

    def check(self, b):
        x,y,z = b.data.body(USED).xipos
        self.veto(2.645<x<3.14 and .02<y<.545 and .84<z<.99 and self.dirty.supported(b))
        self.veto(self.clean_laundry.supported(b) or self.used_shelf.supported(b))
        return super().check(b) and not device(b, "rail_heat_switch")["on"]


@guarded
def begin(b, setup):
    return Laundry(b, setup)
