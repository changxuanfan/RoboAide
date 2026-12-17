from . import reading as r
from .s03_transfer import receiving

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.COFFEE)
SETUP = dict(settle_s=1.75)


def prepare(b, setup):
    r.place(b, r.RED, [3.39, 1.67, 0.398])
    r.place(b, r.GREEN, [3.39, 1.597, 0.398])


def begin(b, setup):
    return receiving(b, r.RED, other=b.data.body(r.GREEN).xpos.tolist())
