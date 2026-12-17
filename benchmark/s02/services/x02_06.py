"""Keep both original dining bowls upright at opposite ends of the lounge tabletop."""
from benchmark.home.service import configure
from benchmark.services.measure import upright

from .apartment_x import paired
from .apartment_x_visit import Cargo
from .kitchen import place
from .visits import APPLES, BUN, DISHES, DRY, LOUNGE, ROLL, SET, TABLE

SCENE_STATE = 'x02'
SETUP = {'settle_s': .6}


def prepare(b, setup):
    for key, value in SET[6].items():
        place(b, key, value)
    configure(b, setup, {'stage': {DISHES[1]: [2.551, 4.331, .399]},
                         'keep': [TABLE, LOUNGE, *SET[6], *DISHES]})


class Breakfast(Cargo):
    items = (*DRY, ROLL, BUN, *APPLES)

    def start(self, b):
        self.anchor(b, TABLE, LOUNGE)

    def check(self, b):
        where = lambda item, base: self.on(b, item, base)
        ends = [b.data.body(n).xipos[0] for n in DRY]
        ready = (min(ends) < 2.35 and max(ends) > 2.5 and all(upright(b, k) > .94 for k in (*DRY, *DISHES))
                 and all(self.top(b, k, LOUNGE) for k in (*DRY, *DISHES))
                 and paired(APPLES, DISHES, where) and paired((ROLL, BUN), DRY, where))
        return ready, any(b.data.body(n).xipos[2] < .25 for n in self.items)


begin = Breakfast
