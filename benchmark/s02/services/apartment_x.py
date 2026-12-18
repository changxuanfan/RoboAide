"""Household transfers between the occupied dining table and the lounge."""
import numpy as np

from benchmark.home.indirect import Boundary
from benchmark.services.equipment import released
from benchmark.services.measure import held, load, mask, support_loads
from roboaide.physics import contacts

from .kitchen import History

CHAIR = 'wheelchair_frame_r'


class Transfer(History):
    def __init__(self, b, setup):
        self.boundary = Boundary(b, 'p_')
        self.names = [b.model.body(i).name for i in range(b.model.nbody)]
        self.groups = {}
        self.state = dict(complete=False, unsafe=False, anchors={}, support_N={})
        self.pads = [np.array([name.startswith(part) for name in self.names])
                     for part in ('wheelchair_cushion', 'wheelchair_plate_r', 'wheelchair_plate_l')]
        self.anchor(b, CHAIR)
        self.start(b)

    def anchor(self, b, *keys):
        self.state['anchors'].update({k: b.data.body(k).xpos.tolist() for k in keys})

    def group(self, b, name):
        if name not in self.groups:
            self.groups[name] = mask(b.model, name, subtree=True)
        return self.groups[name]

    def on(self, b, item, base):
        cargo = self.group(b, item)
        net = load(b, cargo, self.group(b, base))
        weight = b.model.body_mass[cargo].sum() * -b.model.opt.gravity[2]
        return net >= .8 * weight and np.linalg.norm(b.data.body(item).cvel[3:]) < .04

    def touches(self, b, item, base):
        tab = contacts.table(b.model, b.data)
        return any(tab.active[j] and tab.dist[j] <= 0 for j in tab.rows_between(self.group(b, item), self.group(b, base)))

    def sample(self, b):
        wc = b.sim.behaviors['wheelchair'].s
        seat = support_loads(b, self.boundary.people, self.pads)
        self.state['seat'] = seat
        bad = (not (wc['brake_l'] and wc['brake_r']) or seat[0] <= 240. or min(seat[1:]) <= 0.
               or self.boundary.violation(b, self.state)
               or any(np.linalg.norm(b.data.body(k).xpos - p) > (.03 if k == CHAIR else .015)
                      for k, p in self.state['anchors'].items()))
        ok, event = self.check(b)
        self.state['unsafe'] |= bool(bad or event)
        self.state['complete'] = held(self.state, 'since', ok and not self.state['unsafe'] and released(b), b.t, .5)


def paired(items, supports, on):
    a, b = items
    c, d = supports
    return (on(a, c) and on(b, d)) or (on(a, d) and on(b, c))
