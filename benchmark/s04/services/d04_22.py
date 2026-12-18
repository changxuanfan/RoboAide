from .handcare import ROLLS
from .return_item import position

SCENE_STATE = "toilet_rx"
SETUP = {"settle_s": 0.8}
ITEM = ROLLS[0]


def prepare(b, setup):
    position(b, ITEM, [1.085, 0.772, 0.818])
