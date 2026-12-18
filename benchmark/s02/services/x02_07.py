from math import radians

from benchmark.home.service import configure

from .kitchen import place
from .visits import DESKBOOK, FLOORHEAT, LOUNGE, MAT, MODE, NOVEL, SET

SCENE_STATE = 'x02'
SETUP = {'settle_s': .6}
BOOKS = (DESKBOOK, NOVEL)
LAMP = 's03/side_lamp_lamp'


def prepare(b, setup):
    for key in BOOKS:
        place(b, key, SET[7][key])
    configure(b, setup, dict(opening={MODE: radians(50.)}, keep=[*BOOKS, MAT, LAMP, FLOORHEAT, LOUNGE]))
