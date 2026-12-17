"""Clear a seated shower for an assisted transfer."""
from benchmark.services.measure import joint

from .care import guarded
from .checks import device
from .handcare import Take

SCENE_STATE = "shower_seat_rx"
SETUP = {"settle_s": .8}
ITEM = "f_shower_sh0_3_body"


def prepare(b, setup):
    # Crosswise over the right metacarpals. The brush is free to settle;
    # neither fingers nor the wrist are posed by this service.
    b.data.joint(ITEM + "_free").qpos[:] = [.586969, 2.142571, .798129, .5**.5, 0., 0., .5**.5]


class ReturnBrush(Take):
    def check(self, b):
        s = device(b, "shower")
        self.veto(s["water_on"] or s["delivered_l"] > 0)
        return (self.returned(b, [1.10, 2.78, .97], [1.52, 3, 1.16])
                and s["hand_docked"] and joint(b, "shower_column_holder") > .22
                and device(b, "bath_fan")["running"] and not device(b, "rail_heat_switch")["on"])


@guarded
def begin(b, setup):
    return ReturnBrush(b, setup, ITEM, "shower_shelves_shelf")
