from .grooming import OVAL
from .storage import BALM, lay

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": 0.8}


def prepare(b, setup):
    # The room's all-on lighting preset must not solve the small lamp.
    b.set_switch("bath_magnifier_switch", "off")
    lay(b, {OVAL: (2.818, 0.392, 0.84), BALM: (2.936, 0.392, 0.84)})
