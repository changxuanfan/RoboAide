from . import reading as r
from .s03_transfer import receiving

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.COFFEE)
SETUP = dict(settle_s=1.75)


def prepare(b, setup):
    q = 2**-0.5
    r.place(b, r.PENDANT, [3.39, 1.655, 0.398], [q, 0, 0, q])


def begin(b, setup):
    return receiving(b, r.PENDANT)
