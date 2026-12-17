"""Observe relative motion of the case against each loaded leg as well as the whole lap."""

import numpy as np

from benchmark.services.measure import local

from . import reading as r
from .s03_checks import clear, lost, touch, unsupported, who

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.LAP)
SETUP = dict(settle_s=1.75)
LEGS = ("p_upperleg01.L", "p_upperleg01.R")


def prepare(b, setup):
    r.place(b, r.CASE, [4.04, 1.54, 0.72])


def lift(a, b):
    ready, bad = r.lap(a, b)
    obj = b.data.body(r.CASE)
    for leg in LEGS:
        if a.fraction(b, r.CASE, leg) > 0.2:
            delta = local(b, leg, obj.xpos) - a.state[leg]
            horizontal = b.data.body(leg).xmat.reshape(3, 3) @ delta
            bad |= np.linalg.norm(horizontal[:2]) > 0.01
    bad |= touch(b, who(a, b, "person"), who(a, b, "robot")) or lost(b, r.CASE, 0.32)
    bad |= unsupported(a, b, r.CASE, "lap", r.TABLE) or r.upright(b, r.CASE) < 0.7
    return ready and clear(a, b, r.CASE), bad


def begin(b, setup):
    pos = b.data.body(r.CASE).xpos.copy()
    legs = {k: local(b, k, pos).tolist() for k in LEGS}
    return r.Monitor(b, lift, 0.5, initial=pos[:2].tolist(), **legs)
