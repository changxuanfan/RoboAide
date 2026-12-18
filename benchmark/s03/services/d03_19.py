from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.92)
BASKET = "rollator_basket_hooked_basket"


def prepare(b, setup):
    r.place(b, BASKET, [7.796, 1.678, 0.453])
