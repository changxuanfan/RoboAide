from . import reading as r

BASKET = "rollator_basket_hooked_basket"


def prepare(b, setup):
    r.place(b, BASKET, [7.796, 1.678, 0.453])
