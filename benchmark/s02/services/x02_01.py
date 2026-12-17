"""Keep each dish at its own station and use the original dining apples."""
from benchmark.home.service import configure
from benchmark.services.measure import upright

from .apartment_x import paired
from .apartment_x_visit import Cargo
from .kitchen import place
from .visits import APPLES, DISHES, LOUNGE, MAT, ORANGE, PERSIMMON, PLATES, SET, TABLE

SCENE_STATE = 'x02'
SETUP = {'settle_s': .6}
FRUIT = (PERSIMMON, ORANGE)
PAIR = PLATES[:2]


def prepare(b, setup):
    for key in (*PAIR, *APPLES, *FRUIT):
        place(b, key, SET[1][key])
    # Both dishes already on the coffee table, not one on the balcony.
    configure(b, setup, {'stage': {DISHES[1]: [2.551, 4.331, .399]},
                         'keep': [*PAIR, *APPLES, *FRUIT, MAT, *DISHES, LOUNGE, TABLE]})


class Exchange(Cargo):
    items = (*APPLES, *FRUIT)

    def start(self, b):
        self.anchor(b, TABLE, LOUNGE, MAT, *DISHES, *PAIR)

    def check(self, b):
        on = lambda k, support: self.on(b, k, support)
        stable = (all(on(k, LOUNGE) for k in DISHES) and all(on(k, MAT) for k in PAIR)
                  and all(upright(b, k) > .94 for k in (*PAIR, *DISHES)) and on(MAT, TABLE))
        dropped = any(b.data.body(k).xipos[2] < .20 for k in (*APPLES, *FRUIT))
        return stable and paired(APPLES, DISHES, on) and paired(FRUIT, PAIR, on), dropped


begin = Exchange
