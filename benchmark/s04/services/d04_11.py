from .storage import PACK, lay

SCENE_STATE = "wheelchair"
OPTIONS = {"robot_pose": [3.05, 2.2, 180.]}
SETUP = {"settle_s": .8}
KIT = tuple("f_lc_band0_" + n + "_body" for n in ("5", "8", "9", "11"))


def prepare(b, setup):
    lay(b, {PACK: (2.558, 2.722, 1.319), KIT[0]: (2.81, .389, .84),
            KIT[1]: (2.94, .387, .84), KIT[2]: (3.053, .388, .84), KIT[3]: (3.055, .228, .84)})
