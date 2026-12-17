"""Transport covered tea and seat each original cup on a separate small plate."""
import numpy as np

from benchmark.services.measure import local, upright

from .apartment_x import Transfer, paired
from .visits import HERE, LID, MAT, PLATES, POT, TABLE, TCUPS, visit

SCENE_STATE = 'x02'
SETUP = {'settle_s': .6}
prepare, _ = visit(4)
PAIR = PLATES[:2]


def _between(p, x, y):
    span = y - x
    if span @ span < .01:
        return False
    t = (p - x) @ span / (span @ span)
    return 0. < t < 1. and np.linalg.norm(x + t * span - p) < .08


class Tea(Transfer):
    def start(self, b):
        self.anchor(b, TABLE, MAT)
        self.lid = local(b, POT, b.data.body(LID).xipos)

    def check(self, b):
        top = local(b, POT, b.data.body(LID).xipos)
        bad = (np.linalg.norm(top - self.lid) > .01 or upright(b, POT) <= .94 or upright(b, LID) <= .94
               or not self.touches(b, LID, POT))
        xy = lambda k: b.data.body(k).xipos[:2]
        on = lambda k, support: self.on(b, k, support)
        ready = (on(MAT, TABLE) and on(LID, POT) and all(upright(b, k) > .94 for k in (*PAIR, *TCUPS))
                 and all(np.linalg.norm(xy(k) - HERE) < .296 and on(k, MAT) for k in (*PAIR, POT))
                 and paired(TCUPS, PAIR, on) and _between(xy(POT), *(xy(k) for k in TCUPS)))
        return ready, bad


begin = Tea
