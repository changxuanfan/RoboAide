"""Read-only physical history for indirect jobs spanning the lounge and kitchen."""
import numpy as np

from benchmark.home.custody import Custody
from benchmark.home.indirect import Boundary, _bounds
from benchmark.services.equipment import released
from benchmark.services.measure import load
from roboaide.physics import contacts

from .reading import Monitor

FRAME = 'wheelchair_frame_r'


def _measure(a, b):
    ok, bad = a.inspect(a, b)
    d = b.data
    wc = b.sim.behaviors['wheelchair'].s
    seat = [load(b, a.people.people, mask) for mask in a.pads]
    a.state['seat'] = seat
    unsafe = (a.people.violation(b, a.state) or a.custody.violation(b, a.state)
              or seat[0] <= 240. or min(seat[1:]) <= 0. or not (wc['brake_l'] and wc['brake_r'])
              or np.linalg.norm(d.body(FRAME).xmat - a.axes) > .04
              or any(np.linalg.norm(d.body(name).xpos - xyz) > (.03 if name == FRAME else .015)
                     for name, xyz in a.state['anchors'].items()))
    return bool(ok and released(b)), bool(bad or unsafe)


class Apartment(Monitor):
    def __init__(self, b, check, seconds, *, anchors=(), cargo=(), **state):
        pos = {name: b.data.body(name).xpos.tolist() for name in (FRAME, *anchors)}
        super().__init__(b, _measure, seconds, anchors=pos, **state)
        self.inspect = check
        self.people = Boundary(b, 'p_')
        self.custody = Custody(b, cargo)
        self.axes = b.data.body(FRAME).xmat.copy()
        self.pads = [np.array([b.model.body(i).name.startswith(group) for i in range(b.model.nbody)])
                     for group in ('wheelchair_cushion', 'wheelchair_plate_r', 'wheelchair_plate_l')]
        self.cache = {}

    def edges(self, b, item):
        if item not in self.cache:
            self.cache[item] = np.flatnonzero(self.group(b, item)[b.model.geom_bodyid] & self.people.physical)
        lo, hi = _bounds(b.model, b.data, self.cache[item])
        return lo.min(axis=0), hi.max(axis=0)

    def touching(self, b, left, right):
        tab = contacts.table(b.model, b.data)
        return any(tab.active[j] and tab.dist[j] <= 0 for j in tab.rows_between(self.group(b, left), self.group(b, right)))


def disjoint(a, b):
    low, high = a
    lo, hi = b
    return bool(np.any(high[:2] < lo[:2]) or np.any(hi[:2] < low[:2]))


def slot(low, high, dividers):
    return next((n for n, (a, c) in enumerate(zip(dividers, dividers[1:])) if a < low < high < c), None)
