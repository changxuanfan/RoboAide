"""Stow both items and prepare the illuminated magnifier."""

from benchmark.services.measure import joint

from .care import guarded
from .checks import device
from .grooming import OVAL, Groom
from .storage import BALM, DRAWER, lay

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": 0.8}


def prepare(b, setup):
    # The room's all-on lighting preset must not solve the small lamp.
    b.set_switch("bath_magnifier_switch", "off")
    lay(b, {OVAL: (2.818, 0.392, 0.84), BALM: (2.936, 0.392, 0.84)})


class Magnifier(Groom):
    inside = (DRAWER, ([2.766, 0.05, 0.667], [3.128, 0.51, 0.783]))
    slots = {OVAL: inside, BALM: inside}

    def check(self, b):
        if joint(b, DRAWER) > 0.012 and not device(b, "catch_vanity_drawer_top")["latched"]:
            self.state["accessed"] = True
        placed = super().check(b)
        # Both items start outside. Housing them in an unopened drawer is
        # not an admissible transfer. No order relative to the mirror arm.
        self.veto(placed and not self.state.get("accessed"))
        return placed and device(b, "bath_magnifier_switch")["on"]


@guarded
def begin(b, setup):
    if device(b, "bath_magnifier_switch")["on"]:
        raise ValueError("The small mirror light must start off")
    return Magnifier(b, setup)
