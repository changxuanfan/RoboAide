from benchmark.home.openings import configure

from .kitchen import place
from .visits import DISHES, LOUNGE, SET, TABLE


def prepare(b, setup):
    for key, value in SET[6].items():
        place(b, key, value)
    configure(b, setup, {'stage': {DISHES[1]: [2.551, 4.331, .399]},
                         'keep': [TABLE, LOUNGE, *SET[6], *DISHES]})
