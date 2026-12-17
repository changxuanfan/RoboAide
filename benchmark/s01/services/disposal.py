"""Monitor only the exact authorized scraps, not other property in the basket."""
from math import dist

import numpy as np

from .bedside_history import root_neighbors
from .care import position
from .hand_rows import reaction

BIN = 'wastebasket_basket'


def contained(b, name):
    p, center = b.data.body(name).xipos, position(b, BIN)
    return .001 < p[2] - center[2] < .28 and dist(p[:2], center[:2]) < .13


class Disposal:
    """Monitor floor and unsupported descent, even for explicitly requested items."""

    def __init__(self, b, scraps, floor_start=False):
        m = b.model
        self.scraps = scraps
        self.floor_start = floor_start
        self.floor = {0} | {i for i in range(m.nbody) if m.body(i).name.startswith('world__cell')}
        self.basket = m.body(BIN).id
        self.contents = [m.body(i).name for i in range(m.nbody)
                         if m.body(i).name.startswith('in_wastebasket_') and m.body_rootid[i] == i
                         and contained(b, m.body(i).name)]
        self.weight = {k: float(m.body_subtreemass[m.body(k).id]) * 9.81 for k in (*scraps, *self.contents)}

    def violation(self, b, d):
        for item in self.scraps:
            near = root_neighbors(b, item)
            if near.intersection(b.human):
                return True
            h = d.setdefault('transit', {}).setdefault(item, {})
            grounded = bool(near.intersection(self.floor))
            if grounded and (not self.floor_start or h.get('lifted')):
                return True
            if not grounded:
                h['lifted'] = True
            # A controlled lowering may descend more than 15 cm. A falling
            # paper ball accelerates instead; reject fast descent and impact
            # before contact can erase that history. Do not credit recovery.
            z = float(b.data.body(item).xipos[2])
            if 'last' in h:
                dt = float(b.data.time) - h['time']
                if dt > 0 and h['last'] - z > min(.025, .65 * dt):
                    return True
            h.update(last=z, time=float(b.data.time))
            if h.get('entered') and not contained(b, item):
                return True
            if contained(b, item) and self.basket in near:
                h['entered'] = True
        return False

    def supported(self, b, item, d):
        # A piece of refuse counts as an intermediate support only if already
        # present, still contained, still, and independently carried by the
        # basket. Do not substitute net contact normal or a geometric center.
        if not contained(b, item) or np.linalg.norm(b.data.body(item).cvel[3:]) >= .05:
            return False
        bearing = {self.basket}
        for k in self.contents:
            if (contained(b, k) and np.linalg.norm(b.data.body(k).cvel[3:]) < .05
                    and reaction(b, k, {self.basket}) >= .60 * self.weight[k]):
                bearing.add(b.model.body(k).id)
        fraction = reaction(b, item, bearing) / self.weight[item]
        direct = reaction(b, item, {self.basket}) / self.weight[item]
        d.setdefault('support_fractions', {})[item] = [float(direct), float(fraction)]
        return fraction >= .8 and not root_neighbors(b, item).difference(bearing)
