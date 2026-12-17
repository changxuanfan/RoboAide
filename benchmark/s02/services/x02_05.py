"""Return the pendant without pressing it, after clearing the table for the two cases."""
import numpy as np

from benchmark.home.indirect import _bounds
from benchmark.services.measure import held, upright
from roboaide.resident import handover

from .apartment_x_visit import Cargo, clear_before
from .visits import CUPS, GLASSES, HEARING, HERE, MAT, PENDANT, TABLE, TEA, WEST, visit
from .x02_02 import SETTING, disjoint, outline

SCENE_STATE = 'x02'
SETUP = {'settle_s': .6}
prepare, _ = visit(5)
CASES = (GLASSES, HEARING)


def right_side(points, center, mat):
    return bool(points[:, 0].min() > mat[0]
                and np.linalg.norm(points[:, :2] - center[:2], axis=1).max() <= .520)


class Cases(Cargo):
    items = (*TEA, PENDANT, *CASES)

    def start(self, b):
        self.anchor(b, MAT, TABLE, WEST)
        self.press = b.sim.rooms['home'].behaviors['s03/alarm_pendant_call_press']
        self.line = b.sim.rooms['home'].behaviors['call']
        if self.press.s['press_count'] or self.line.s['active'] or self.line.s['log']:
            raise ValueError('A pendant transfer must start on a quiet line')
        self.shoulder = b.data.body('p_upperarm01.R').xpos.copy()
        self.reach = handover.arm_reach(b.resident.h, 'R')
        self.physical = np.flatnonzero(self.boundary.physical & ~self.group(b, PENDANT)[b.model.geom_bodyid])

    def shape(self, b, item):
        ids = np.flatnonzero(self.boundary.physical & self.group(b, item)[b.model.geom_bodyid])
        return np.vstack([outline(b.model, b.data, i) for i in ids])

    def available(self, b):
        d = b.data
        key = d.body(PENDANT)
        face = key.xpos + key.xmat.reshape(3, 3) @ np.array([0., -.012, .0195])
        if not all(np.linalg.norm(face - p) <= self.reach for p in (self.shoulder, d.body('p_upperarm01.R').xpos)):
            return False
        # Right of the seated place and fully inside the round table. The reachable
        # near arc is different for each object; a fixed y strip can exclude it all.
        points = self.shape(b, PENDANT)
        if not right_side(points, d.body(TABLE).xpos, d.body(SETTING[0]).xpos):
            return False
        if not all(disjoint(points, self.shape(b, item)) for item in SETTING):
            return False
        ids = self.physical
        close = np.linalg.norm(d.geom_xpos[ids] - face, axis=1) < b.model.geom_rbound[ids] + .10
        ids = ids[close]
        lo, hi = _bounds(b.model, d, ids)
        top, low = face + [.018, .018, .09], face - [.018, .018, 0.]
        for g in ids[np.all((lo < top) & (hi > low), axis=1)]:
            hull = outline(b.model, d, g)
            if np.all((hull.min(0) < top) & (hull.max(0) > low)):
                return False
        return True

    def check(self, b):
        d = b.data
        prep = all(self.on(b, k, WEST) and (k not in CUPS or upright(b, k) > .94)
                   and 4.55 < d.body(k).xipos[1] < 5.47 for k in TEA)
        ready = held(self.state, 'prep_since', prep, b.t, .04)
        cases = [self.on(b, n, MAT) and np.linalg.norm(d.body(n).xipos[:2] - HERE) < .296 for n in CASES]
        bad = clear_before(self.state, ready, any(cases))
        bad |= bool(self.press.s['press_count'] or self.line.s['active'] or self.line.s['log'])
        served = (upright(b, PENDANT) > .94
                  and self.on(b, PENDANT, TABLE) and self.available(b))
        return ready and all(cases) and served, bad


begin = Cases
