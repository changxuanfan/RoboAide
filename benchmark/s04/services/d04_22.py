"""Return the original palm-held roll beside the other spare without interrupting path lighting."""

import numpy as np

from .care import guarded
from .checks import device
from .handcare import IN_USE, ROLLS, Take
from .return_item import position

SCENE_STATE = "toilet_rx"
SETUP = {"settle_s": 0.8}
ITEM = ROLLS[0]


def prepare(b, setup):
    position(b, ITEM, [1.085, 0.772, 0.818])


class ReturnRoll(Take):
    def __init__(self, b, setup):
        super().__init__(b, setup, ITEM, "room_shell")
        self.state["other"] = {k: b.data.body(k).xipos.tolist() for k in (ROLLS[1], IN_USE)}

    def check(self, b):
        self.veto(
            not device(b, "bath_path_switch")["on"]
            or any(np.linalg.norm(b.data.body(k).xipos - v) > 0.018 for k, v in self.state["other"].items())
        )
        return (
            self.returned(b, [0.7, 0, 1.20], [1.16, 0.25, 1.30])
            and device(b, "bath_fan")["running"]
            and not device(b, "bath_main_switch")["on"]
            and not device(b, "bath_mirror_switch")["on"]
        )


@guarded
def begin(b, setup):
    return ReturnRoll(b, setup)
