from . import reading as r


def prepare(b, setup):
    q = 2**-0.5
    r.place(b, r.PENDANT, [3.39, 1.655, 0.398], [q, 0, 0, q])
