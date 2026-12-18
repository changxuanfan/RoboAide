from .storage import PACK, lay

SCENE_STATE = "wheelchair"
OPTIONS = {"robot_pose": [3.05, 2.2, 180.]}
SETUP = {"settle_s": .8}


def prepare(b, setup):
    lay(b, {PACK: (2.852, .375, .84)})
