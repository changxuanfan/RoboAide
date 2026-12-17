"""Attach both cups of the bar securely before lowering the empty seat."""

import numpy as np

from benchmark.services.measure import joint, local, mask
from roboaide.physics import contacts

from .care import guarded
from .checks import Monitor, device
from .geometry import bodies

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": 0.8}
OPTIONS = {"robot_pose": [3.05, 2.2, 180.0]}


class Mount(Monitor):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.bar = bodies(b.model, "shower_handle_")
        self.person = mask(b.model, *b.human)
        self.other = ~(self.bar | bodies(b.model, "shower_mount_"))
        self.state["spare"] = self.in_dish(b).tolist()
        self.state["seat"] = joint(b, "shower_seat_fold")
        self.state["secure_before"] = False
        if abs(self.state["seat"]) > 0.035 or not self.bar.any():
            raise ValueError("Expected a folded unoccupied seat and a separate double suction bar")

    @staticmethod
    def in_dish(b):
        return local(b, "f_shower_sh0_0_body", b.data.body("f_shower_sh0_0_0_body").xipos)

    def check(self, b):
        water = device(b, "shower")
        table = contacts.table(b.model, b.data)
        self.veto(
            water["water_on"]
            or water["delivered_l"] > 0
            or water["override_count"]
            or table.normal_between(self.bar, self.person) > 0.01
            or np.linalg.norm(self.in_dish(b) - self.state["spare"]) > 0.05
        )
        # Require both physical seals on valid tile, no robot or other props,
        # and a previous clear sample. A simultaneously teleported pair fails.
        secure = bool(b.obs("@s04.handle_secure") and table.normal_between(self.bar, self.other) < 0.01
                      and not np.any(b.data.xfrc_applied[self.bar]))
        if abs(joint(b, "shower_seat_fold") - self.state["seat"]) > 0.035:
            self.state["started"] = True
        if self.state.get("started"):
            self.veto(not self.state["secure_before"] or not secure)
        self.state["secure_before"] = secure
        return secure and b.obs("@s04.seat_ready")


@guarded
def begin(b, setup):
    return Mount(b, setup)
