from benchmark.home.service import configure

from .storage import lay
from .x04_10 import DRAWER, LAMP, MIRROR, REFILL, TABLE, TUBE, bedside_cluster

SCENE_STATE = "x04"
SETUP = {"settle_s": .7}
THERMO = "thermometer_thermometer_01_obj_00"
STOOL = "s04/shower_stool_stool"


def prepare(b, setup):
    configure(b, setup, dict(stage={STOOL: [-3.035, .825, .0006], THERMO: [-3.035, .825, .476]},
                             keep=[MIRROR, TABLE, DRAWER, REFILL, LAMP, TUBE, *bedside_cluster(b)]))
    lay(b, {TUBE: (-2.518, .104, .84)})
