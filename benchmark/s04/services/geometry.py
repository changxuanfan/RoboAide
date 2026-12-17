"""Geometric and load checks shared between vanity services."""
import numpy as np

from benchmark.services.measure import load, mask


def bodies(m, prefix):
    return np.fromiter((m.body(i).name.startswith(prefix) for i in range(m.nbody)), bool, m.nbody)


def collider_bounds(b, *names):
    """Return body-local hull corners or mesh vertices from the active collision pieces."""
    m, d = b.model, b.data
    result = {}
    for name in names:
        body = m.body(name).id
        pieces = []
        for g in np.flatnonzero((m.geom_bodyid == body) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))):
            if m.geom_type[g] == 7:
                mesh = m.geom_dataid[g]
                ptr = m.mesh_vertadr[mesh]
                vertices = m.mesh_vert[ptr:ptr + m.mesh_vertnum[mesh]]
            else:
                center, half = np.split(m.geom_aabb[g], 2)
                corners = np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1
                vertices = center + corners * half
            world = vertices @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            pieces.append((world - d.xpos[body]) @ d.xmat[body].reshape(3, 3))
        result[body] = np.vstack(pieces)
    return result


def bounds(b, shapes):
    d = b.data
    points = np.vstack([v @ d.xmat[i].reshape(3, 3).T + d.xpos[i] for i, v in shapes.items()])
    return points.min(0), points.max(0)


class Bearing:
    def __init__(self, b, cargo, support, *, contents=(), subtree=False):
        m = b.model
        self.body = m.body(cargo).id
        self.cargo = mask(m, cargo, subtree=subtree)
        self.support = support if isinstance(support, np.ndarray) else mask(m, support, subtree=True)
        self.rest = ~(self.cargo | self.support | mask(m, *contents, subtree=True))
        self.weight = abs(float(m.opt.gravity[2])) * float(m.body_mass[self.cargo | mask(m, *contents, subtree=True)].sum())

    def supported(self, b):
        if np.linalg.norm(b.data.cvel[self.body, 3:]) > .025:
            return False
        return (.75 < load(b, self.cargo, self.support) / self.weight < 1.25
                and abs(load(b, self.cargo, self.rest)) < .07 * self.weight)
