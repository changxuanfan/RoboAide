from benchmark.home.openings import configure

ITEM = "on_shoe_bench_tooth_mug_body"
STOOL = "s04/shower_stool_stool"


def prepare(b, setup):
    configure(b, setup, {"stage": {STOOL: [-3.191, 1.034, .0006]}, "keep": [ITEM]})
