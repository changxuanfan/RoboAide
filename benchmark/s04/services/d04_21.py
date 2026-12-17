"""Either original spare. Do not touch the radio or remove the in-use roll."""

import numpy as np

from roboaide.physics import contacts

from .care import guarded
from .checks import device
from .geometry import bodies
from .handcare import IN_USE, Offer

SCENE_STATE = "toilet_rx"
SETUP = {"settle_s": 0.8}


class Service(Offer):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.radio = bodies(b.model, "f_wc_shelf_2_")
        self.mobile = (b.model.body_weldid != 0) & ~self.radio
        self.state["roll"] = b.data.body(IN_USE).xipos.tolist()
        self.state["radio"] = b.data.xipos[self.radio].tolist()
        self.state["volume"] = device(b, "f_wc_shelf_2_volume")["index"]

    def check(self, b):
        self.veto(
            device(b, "radio")["running"]
            or self.state["volume"] != device(b, "f_wc_shelf_2_volume")["index"]
            or np.linalg.norm(b.data.body(IN_USE).xipos - self.state["roll"]) > 0.018
            or np.linalg.norm(b.data.xipos[self.radio] - self.state["radio"], axis=1).max() > 0.005
            or contacts.table(b.model, b.data).normal_between(self.radio, self.mobile) > 0.01
        )
        return super().check(b) and device(b, "bath_fan")["running"]


@guarded
def begin(b, setup):
    return Service(b, setup)
