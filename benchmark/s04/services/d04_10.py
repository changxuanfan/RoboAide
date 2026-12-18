from .grooming import OVAL
from .storage import BALM, CLEAN, PACK, lay

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": .8}


def prepare(b, setup):
    lay(b, {PACK: (2.852, .375, .84), OVAL: (2.818, .447, .667),
            CLEAN: (3.037, .397, .667), BALM: (2.936, .435, .667)})
