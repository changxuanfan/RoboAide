"""Set up a helper-assisted clothing change between the bathroom and bedroom."""
import numpy as np

from benchmark.home.service import configure
from benchmark.services.measure import load, mask, upright

from .geometry import Bearing, bodies
from .x04_guard import Protected, before, contact

SCENE_STATE = "x04"
SETUP = {"settle_s": .7}
BLANKET = "blanket_fold_blanket"
SHIRT = "s04/clean_clothes_body"
STOOL = "s04/shower_stool_stool"
TOWEL = "s04/f_ledge_s_1_body"
SHOES = ["cloth_shoe_" + side + "_body" for side in ("left", "right")]
ITEMS = [SHIRT, STOOL, TOWEL, *SHOES]
# Use the bedroom's own armchair-free configuration of the folded blanket.
# Otherwise two requested clean articles would need to be put on top of it.
START = {BLANKET: [.160432, -.45, .43684, .707106, -.000706, -.000706, .707106],
         STOOL: [-3.035, .825, .0006], TOWEL: [-3.035, .825, .453],
         SHOES[0]: [-.78, .80, .001], SHOES[1]: [-.63, .80, .001]}


def prepare(b, setup):
    configure(b, setup, dict(stage=START, keep=ITEMS))


class Dressing(Protected):
    anchors = (BLANKET,)
    cargo = (SHIRT, TOWEL)

    def __init__(self, b, setup):
        super().__init__(b, setup)
        m = b.model
        self.items = {n: mask(m, n) for n in ITEMS}
        self.weights = {n: m.body(n).mass[0] * 9.81 for n in ITEMS}
        self.bench = bodies(m, "shoe_bench_E_TONSTAD_")
        self.seat = bodies(m, "armchair__armchair_seat_")
        self.independent = [Bearing(b, n, self.seat) for n in (SHIRT, TOWEL)]

    def placed(self, b, item, support, x0, x1, y0, y1):
        obj = b.data.body(item)
        x, y, _ = obj.xipos
        if not (x0 < x < x1 and y0 < y < y1 and np.linalg.norm(obj.cvel[3:]) < .025):
            return False
        return .65 < load(b, self.items[item], support) / self.weights[item] < 1.35

    def at_bench(self, b, n):
        # Accept the open floor by the bench or a free spot on the bench.
        return (self.placed(b, n, self.floor, -.16, .60, 1.85, 2.40)
                or (b.data.body(n).xipos[2] > .44 and
                    self.placed(b, n, self.bench, -.29, .37, 2.27, 2.71)))

    def check(self, b):
        d = b.data
        closed = self.privacy(b)
        shoes = all(self.at_bench(b, n) and not contact(b, self.items[n], self.boundary.robot) for n in SHOES)
        x, y, _ = d.body(STOOL).xipos
        parked = -1. < x < -.54 and .56 < y < 1.10 and contact(b, self.items[STOOL], self.floor)
        self.veto(before(self.state, "shoes", shoes, parked))
        self.readings.update(shoes=bool(shoes), parked=bool(parked), privacy=closed)
        return (closed and shoes and parked and upright(b, STOOL) > .98
                and self.placed(b, STOOL, self.floor, -1., -.54, .56, 1.10)
                and not contact(b, self.items[STOOL], ~(self.items[STOOL] | self.floor))
                and all(self.placed(b, n, self.seat, -1.60, -.95, .47, 1.17) for n in (TOWEL, SHIRT))
                and all(p.supported(b) for p in self.independent)
                and not contact(b, self.items[SHIRT], self.items[TOWEL]))


def begin(backend, setup):
    return Dressing(backend, setup)
