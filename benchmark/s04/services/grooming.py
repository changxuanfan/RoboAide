"""Observe the actual storage, catches and private cases at the vanity."""
from benchmark.services.measure import joint

from .checks import device
from .storage import EAST, TOP, Places

OVAL = "f_v_drawer_top_5_body"
LOTION = "f_shelf_e0_0_body"
DRY = (TOP, ([2.645, .02, .84], [3.14, .545, .99]))
LOW = (EAST, ([3.26, .78, 1.05], [3.50, 1.26, 1.17]))


class Groom(Places):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.state["lid"] = joint(b, "wash_denture_case_lid")
        self.latches = [key for key, value in b.sim.behaviors.items()
                        if key.startswith("catch_") and ("cabinet" in key or "drawer" in key)
                        and key != "catch_vanity_drawer_top" and value.s.get("latched")]

    def check(self, b):
        self.veto(any(device(b, k).get("open") for k in self.latches)
                  or joint(b, "f_v_drawer_top_2_lid") > .12
                  or joint(b, "wash_denture_case_lid") > self.state["lid"] + .2)
        catch = device(b, "catch_vanity_drawer_top")
        return (super().check(b) and catch["latched"] and joint(b, "vanity_drawer_top") < .008
                and joint(b, "magnifier_arm1") > .8)
