from benchmark.home.service import configure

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
