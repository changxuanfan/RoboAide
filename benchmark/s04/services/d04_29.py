from .storage import CUP, lay

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": .8}
DRAIN = "f_mc_floor_w_1_basket"
POUCH = "f_lc_drawer_a_6_body"


def prepare(b, setup):
    lay(b, {DRAIN: (2.979, .379, .84), POUCH: (2.996, .435, .667), CUP: (3.335, 1.14, 1.05)})
