from benchmark.home.service import configure

SCENE_STATE = "x04"
SETUP = {"settle_s": .7}
BLANKET = "blanket_fold_blanket"
SHIRT = "s04/clean_clothes_body"
STOOL = "s04/shower_stool_stool"
TOWEL = "s04/f_ledge_s_1_body"
SHOES = ["cloth_shoe_" + side + "_body" for side in ("left", "right")]
ITEMS = [SHIRT, STOOL, TOWEL, *SHOES]
START = {BLANKET: [.160432, -.45, .43684, .707106, -.000706, -.000706, .707106],
         STOOL: [-3.035, .825, .0006], TOWEL: [-3.035, .825, .453],
         SHOES[0]: [-.78, .80, .001], SHOES[1]: [-.63, .80, .001]}


def prepare(b, setup):
    configure(b, setup, dict(stage=START, keep=ITEMS))
