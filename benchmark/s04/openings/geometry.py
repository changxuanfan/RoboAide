import numpy as np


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
                vertices = m.mesh_vert[ptr : ptr + m.mesh_vertnum[mesh]]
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
