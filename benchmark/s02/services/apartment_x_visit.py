"""Only the requested kitchen/living cargo may receive the task-specific descent witness."""
import numpy as np

from benchmark.home.custody import Custody
from benchmark.home.indirect import _bounds
from benchmark.services.measure import load, local, upright

from .apartment_x import Transfer


class Cargo(Transfer):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.custody = Custody(b, self.items, aliases={'s02/bread_roll_body': 's02/bread_roll'})
        self.edges = {}

    def sample(self, b):
        self.state['unsafe'] |= self.custody.violation(b, self.state)
        super().sample(b)

    def bounds(self, b, item):
        if item not in self.edges:
            self.edges[item] = np.flatnonzero(self.group(b, item)[b.model.geom_bodyid] & self.boundary.physical)
        lo, hi = _bounds(b.model, b.data, self.edges[item])
        return lo.min(axis=0), hi.max(axis=0)

    def fraction(self, b, item, host):
        cargo = self.group(b, item)
        weight = b.model.body_mass[cargo].sum() * -b.model.opt.gravity[2]
        return load(b, cargo, self.group(b, host)) / weight

    def top(self, b, item, table):
        return self.on(b, item, table) and b.data.body(item).xipos[2] > .398

    def lid(self, b, lid, tin):
        p = local(b, tin, b.data.body(lid).xipos)
        return (self.on(b, lid, tin) and np.linalg.norm(p[:2]) < .012
                and .127 < p[2] < .15 and upright(b, lid) > .94)


def clear_before(state, cleared, occupied):
    bad = occupied and not (cleared and state.get('ready', False))
    state['ready'] = bool(cleared)
    return bool(bad)
