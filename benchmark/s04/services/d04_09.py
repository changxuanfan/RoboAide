"""Dry, seated shower controls and extractor."""
from benchmark.services.measure import joint

from .care import guarded
from .checks import Monitor, device

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": .8}


class Shower(Monitor):
    def check(self, b):
        s = device(b, "shower")
        self.veto(s["water_on"] or s["override_count"] or s["delivered_l"] > 0)
        ready = b.obs("@s04.seat_ready")
        low = joint(b, "shower_column_holder") < -.145
        fan = device(b, "bath_fan")
        return (ready and low and s["hand_docked"] and 33 <= s["set_c"] <= 36
                and fan["running"] and fan["rpm"] > 1000)


@guarded
def begin(backend, setup):
    return Shower(backend, setup)
