"""Prepare the pump and three products without dispensing soap."""
import numpy as np

from benchmark.services.measure import joint, upright

from .care import guarded
from .checks import device
from .grooming import DRY, LOTION, LOW
from .storage import BALM, JAR, PACK, Places, lay

SCENE_STATE = "wheelchair"
OPTIONS = {"robot_pose": [3.05, 2.2, 180.]}
SETUP = {"settle_s": .8}


def prepare(b, setup):
    lay(b, {PACK: (2.852, .375, .84)})


class Care(Places):
    slots = {PACK: LOW, JAR: DRY, BALM: DRY, LOTION: DRY}

    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.state["soap"] = b.data.body("wash_soap_bottle").xipos.tolist()

    def check(self, b):
        pump = device(b, "pump_counter")
        self.veto(pump["stroke_frac"]>.10 or abs(joint(b,"wash_soap_twist"))>.06
                  or joint(b,"wash_soap_press")>.001 or bool(b.sim.fields["liquid"].floor_patches()))
        self.veto(pump["dispensed_l"] > 0 or np.linalg.norm(
            b.data.body("wash_soap_bottle").xipos - self.state["soap"]) > .02)
        return (super().check(b) and not pump["locked"]
                and all(upright(b, name) > .94 for name in (LOTION, JAR)))


@guarded
def begin(b, setup):
    return Care(b, setup)
