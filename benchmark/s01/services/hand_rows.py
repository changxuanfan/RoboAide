"""Local support readings, preserving distinct mechanical contacts."""
from collections import Counter

import numpy as np

from roboaide.physics import contacts


def measured(table, ids):
    """Only match retained/live one-for-one and bit-for-bit, never proximity or pair alone."""
    rows = [(int(i), table.force(i)) for i in ids]
    if not rows or all(table.live[i] >= 0 for i, _ in rows) or all(table.live[i] < 0 for i, _ in rows):
        return rows, 0

    def stamp(i, force):
        fields = ('geom', 'body', 'tree', 'flex', 'vert', 'elem', 'dist', 'pos', 'frame')
        return tuple(getattr(table, field)[i].tobytes() for field in fields) + (force.tobytes(),)

    copies = Counter(stamp(i, f) for i, f in rows if table.live[i] >= 0)
    result = []
    for i, force in rows:
        if table.live[i] < 0 and copies[stamp(i, force)]:
            copies[stamp(i, force)] -= 1
        else:
            result.append((i, force))
    return result, len(rows) - len(result)


def cargo_rows(b, item, parts):
    """Read all contacts on the cargo subtree, not just the root shell."""
    t, m = contacts.table(b.model, b.data), b.model
    i = m.body(item).id
    a, c = t.body.T
    own_a, own_c = m.body_rootid[a] == i, m.body_rootid[c] == i
    hits = np.flatnonzero(t.active & (own_a ^ own_c))
    rows, removed = measured(t, [j for j in hits if (c[j] if own_a[j] else a[j]) in parts])
    return t, rows, removed


def hand_forces(b, item, parts):
    _, rows, removed = cargo_rows(b, item, parts)
    return sum(abs(float(f[0])) for _, f in rows), sum(float(np.linalg.norm(f[1:3])) for _, f in rows), removed


def contact_loads(b, item, parts):
    _, rows, _ = cargo_rows(b, item, parts)
    normal = [abs(float(f[0])) for _, f in rows]
    return sum(normal), sum(float(np.linalg.norm(f[1:3])) for _, f in rows), max(normal, default=0.)


def reaction(b, item, parts):
    t, rows, _ = cargo_rows(b, item, parts)
    root = b.model.body(item).id
    force = 0.
    for j, f in rows:
        sign = -1. if b.model.body_rootid[t.body[j, 0]] == root else 1.
        force += sign * float(f[:3] @ t.frame[j].reshape(3, 3)[:, 2])
    return force


def upward(b, item, names):
    return reaction(b, item, {b.model.body(k).id for k in names})


def takeover(b, item, weight):
    """A mere graze cannot establish control. Never infer a load from a pose."""
    return reaction(b, item, b.robot_bodies) >= .20 * weight
