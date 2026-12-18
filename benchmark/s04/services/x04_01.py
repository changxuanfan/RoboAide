from benchmark.home.service import configure

SCENE_STATE = "x04"
SETUP = {"settle_s": .7}
ITEM = "on_shoe_bench_tooth_mug_body"
STOOL = "s04/shower_stool_stool"


def prepare(b, setup):
    configure(b, setup, {"stage": {STOOL: [-3.191, 1.034, .0006]}, "keep": [ITEM]})
