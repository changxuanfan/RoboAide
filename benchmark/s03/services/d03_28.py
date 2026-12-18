from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.LAP)
SETUP = dict(settle_s=1.75)


def prepare(b, setup):
    r.place(b, r.CASE, [4.04, 1.54, 0.72])
