from .handcare import ROLLS
from .return_item import position

ITEM = ROLLS[0]


def prepare(b, setup):
    position(b, ITEM, [1.085, 0.772, 0.818])
