"""Clear the door with the whole stool, preserving both low circuits."""

from benchmark.services.measure import joint

from .care import guarded
from .checks import Monitor, device
from .tile import STOOL, Tile

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": 0.8}
OPTIONS = {"robot_pose": [3.05, 2.2, 180.0]}


def prepare(b, setup):
    b.data.joint(STOOL + "_free").qpos[:3] = [3.11, 1.72, 0.0007]


class Exit(Monitor):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.stool = Tile(b)
        self.state["door"] = joint(b, "bath_door_door")

    def check(self, b):
        self.veto(not all(device(b, "bath_" + n + "_switch")["on"] for n in ("path", "night")))
        self.readings["bright"] = [bool(device(b, "bath_" + n + "_switch")["on"]) for n in ("main", "mirror", "sconce")]
        return (
            self.stool.parked(b)
            and not any(self.readings["bright"])
            and abs(joint(b, "bath_door_door") - self.state["door"]) < 0.05
        )


@guarded
def begin(b, setup):
    return Exit(b, setup)
