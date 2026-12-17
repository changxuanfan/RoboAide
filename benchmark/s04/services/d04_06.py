"""Stow the unloaded rail, lift the lid alone and conduct a single isolated toilet-line test."""

from benchmark.services.measure import joint, mask
from roboaide.physics import contacts

from .care import guarded
from .checks import device
from .cords import reserve
from .d04_04 import Drill
from .geometry import bodies

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": 0.8}
prepare = reserve


class Access(Drill):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.rail = bodies(b.model, "wc_bar_fold_")
        self.person = mask(b.model, *b.human)
        self.lid = mask(b.model, "toilet_lid")
        self.rest = ~bodies(b.model, "toilet_")
        if not self.rail.any() or contacts.table(b.model, b.data).normal_between(self.rail, self.person) > 0.01:
            raise ValueError("The folding rail must exist and be free of the resident")
        self.state["origin"] = joint(b, "wc_bar_fold_fold")

    def check(self, b):
        done = super().check(b)
        table = contacts.table(b.model, b.data)
        self.veto(
            device(b, "wc")["flush_count"]
            or abs(joint(b, "toilet_seat")) > 0.05
            or table.normal_between(self.rail, self.person) > 0.01
        )
        return (
            done
            and joint(b, "toilet_lid") > 1.52
            and abs(b.data.joint("toilet_lid").qvel[0]) < 0.03
            and table.normal_between(self.lid, self.rest) < 0.01
            and joint(b, "wc_bar_fold_fold") < 0.1
            and device(b, "catch_wc_bar_fold_fold")["latched"]
        )


@guarded
def begin(b, setup):
    return Access(b, setup)
