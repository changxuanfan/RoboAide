"""Local evidence for S03 only. Keep historical vetoes and the global monitor live."""

import numpy as np

from roboaide.physics import contacts


def who(a, b, role):
    key = ("actor", role)
    if key not in a.masks:
        group = np.zeros(b.model.nbody, dtype=bool)
        group[list(b.robot_bodies if role == "robot" else b.human)] = True
        a.masks[key] = group
    return a.masks[key]


def touch(b, first, second):
    table = contacts.table(b.model, b.data)
    return any(table.active[k] for k in table.rows_between(first, second))


def clear(a, b, *items):
    robot = who(a, b, "robot")
    return not b.robot_state()["holding"] and not any(touch(b, robot, a.group(b, k)) for k in items)


def stationary(b, item, threshold=0.025):
    body = b.data.body(item)
    return np.linalg.norm(body.cvel[3:]) < threshold and np.linalg.norm(body.cvel[:3]) < 0.3


def box(a, b, item, frame=None):
    """Conservative projected bounds of actual collider boxes, optionally in support coordinates."""
    m, d = b.model, b.data
    key = ("solids", item)
    if key not in a.masks:
        group = a.group(b, item)
        ids = np.flatnonzero(group[m.geom_bodyid] & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))
        if not len(ids):
            raise ValueError(f"Missing collision shape for {item}")
        a.masks[key] = ids
    ids = a.masks[key]
    local = m.geom_aabb[ids]
    R = d.geom_xmat[ids].reshape(-1, 3, 3)
    xyz = d.geom_xpos[ids] + (R @ local[:, :3, None]).squeeze(-1)
    if frame is not None:
        support = d.body(frame)
        axes = support.xmat.reshape(3, 3)
        xyz = (xyz - support.xpos) @ axes
        R = axes.T @ R
    h = (abs(R) @ local[:, 3:, None]).squeeze(-1)
    return (xyz - h).min(axis=0), (xyz + h).max(axis=0)


def mark(b, items):
    return {k: [b.data.body(k).xpos.copy().tolist(), b.data.body(k).xquat.copy().tolist()] for k in items}


def disturbed(b, poses, tolerance=0.005, cosine=0.998):
    for k, (origin, rotation) in poses.items():
        body = b.data.body(k)
        if np.linalg.norm(body.xpos - origin) > tolerance or abs(body.xquat @ rotation) < cosine:
            return True
    return False


def lost(b, item, low):
    """Detect a prior drop or sustained rapid downward loss. Not proof of a controlled path."""
    body = b.data.body(item)
    return body.xpos[2] < low or body.cvel[5] < -1.0


def assisted(a, b, item):
    return touch(b, a.group(b, item), who(a, b, "robot"))


def unsupported(a, b, item, *surfaces):
    """Keep a 40 ms loss-of-support veto for items explicitly lowered in the request.

    The general end-height rule for unrelated objects cannot distinguish these
    transfers from dropping them. Count initial supports, handover, robot and
    target surfaces, never the floor or an unrelated prop.
    """
    from benchmark.services.measure import held, load

    cargo = a.group(b, item)
    key = ("supports", item, surfaces)
    if key not in a.masks:
        group = who(a, b, "robot").copy()
        for surface in surfaces:
            group |= a.group(b, surface)
        a.masks[key] = group
    weight = -b.model.opt.gravity[2] * b.model.body_mass[cargo].sum()
    if weight <= 0:
        raise ValueError("Expected positive cargo mass")
    short = load(b, cargo, a.masks[key]) < 0.15 * weight
    return held(a.state, "unloaded_" + item, short, b.t, 0.040)
