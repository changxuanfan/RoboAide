"""Free a blocked grooming station and secure the private drawer."""
import numpy as np

from benchmark.services.measure import joint, local

from .care import guarded
from .checks import device
from .grooming import DRY, LOW, OVAL, Groom
from .storage import BALM, CLEAN, PACK, lay

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": .8}


def prepare(b, setup):
    lay(b, {PACK: (2.852, .375, .84), OVAL: (2.818, .447, .667),
            CLEAN: (3.037, .397, .667), BALM: (2.936, .435, .667)})


class Grooming(Groom):
    slots = {PACK: LOW, OVAL: DRY, CLEAN: DRY, BALM: DRY}

    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.state["case"] = self.case_position(b).tolist()

    @staticmethod
    def case_position(b):
        return local(b, "vanity_drawer_top", b.data.body("wash_denture_case_body").xipos)

    def check(self, b):
        self.veto(np.linalg.norm(self.case_position(b) - self.state["case"]) > .045
                  or abs(joint(b, "wash_denture_case_lid") - self.state["lid"]) > .2)
        if not super().check(b):
            return False
        # All three must have distinct exposed positions, not one stack.
        xy = np.array([b.data.body(n).xipos[:2] for n in (OVAL, BALM, CLEAN)])
        clear = min(np.linalg.norm(xy[i]-xy[(i+1)%3]) for i in range(3)) > .025
        return clear and not device(b, "bath_mirror_switch")["on"]


@guarded
def begin(b, setup):
    return Grooming(b, setup)
