"""Read-only native measurements for scene service monitors.

Keep masks with one compiled model. Evaluate holds from initial time through
every native sample. Store their plain values with the monitor's state.
"""
import math
from numbers import Integral

import mujoco as mj
import numpy as np

from roboaide.physics import contacts


def _index(model, body):
    if isinstance(body, str):
        return model.body(body).id
    if not isinstance(body, Integral) or not 0 <= body < model.nbody:
        raise ValueError("Expected body name or valid body index")
    return int(body)


def mask(m, *bodies, subtree=False):
    """Build a body mask for one physical group. Descendants are opt-in."""
    result = np.zeros(m.nbody, dtype=bool)
    for body in bodies:
        result[_index(m, body)] = True
    if subtree:
        for i in range(1, m.nbody):
            if result[m.body_parentid[i]]:
                result[i] = True
    return result


def load(b, cargo_mask, support_mask):
    """Signed world Z contact force on cargo from support, in N.

    Include tangential contact force and the latest sleep records. Negative
    values are downward loads. Normal-force sums alone can count a pinch as
    supporting the whole weight. No minimum load or tolerance is implied.
    """
    m, d = b.model, b.data
    for group in (cargo_mask, support_mask):
        if group.shape != (m.nbody,) or group.dtype != bool:
            raise ValueError("Expected boolean masks for this model")
    if (cargo_mask & support_mask).any():
        raise ValueError("Support and cargo groups overlap")
    table = contacts.table(m, d)
    return _load_rows(table, cargo_mask, table.rows_between(cargo_mask, support_mask))


def support_loads(b, cargo_mask, supports):
    """One signed load per support in a single read-only observation.

    Select contacts once. Keep the original order within each group, including
    retained contacts. A row shared by two supports contributes to both.
    """
    supports = tuple(supports)
    union = np.zeros(b.model.nbody, dtype=bool)
    for group in (cargo_mask, *supports):
        if group.shape != union.shape or group.dtype != bool:
            raise ValueError("Expected boolean masks for this model")
    for group in supports:
        union |= group
    if (cargo_mask & union).any():
        raise ValueError("Support and cargo groups overlap")
    table = contacts.table(b.model, b.data)
    rows = table.rows_between(cargo_mask, union)
    first, second = table.body[rows].T
    other = np.where(cargo_mask[first], second, first)
    return [_load_rows(table, cargo_mask, rows[group[other]]) for group in supports]


def _load_rows(table, cargo_mask, rows):
    result = 0.0
    for i in rows:
        if table.active[i]:
            sign = 1 if cargo_mask[table.body[i, 1]] else -1
            result += sign * float(table.frame[i, 2::3] @ table.force(i)[:3])
    return result


def local(b, body, xyz):
    """Express one world point or a batch of points in body coordinates."""
    i = _index(b.model, body)
    return (np.asarray(xyz) - b.data.xpos[i]) @ b.data.xmat[i].reshape(3, 3)


def upright(b, body):
    """Cosine between the body's local Z axis and world up."""
    return float(b.data.xmat[_index(b.model, body), 8])


def joint(b, name):
    """Read a one-dimensional hinge or slide in radians or metres."""
    j = b.model.joint(name)
    if int(b.model.jnt_type[j.id]) not in (int(mj.mjtJoint.mjJNT_SLIDE), int(mj.mjtJoint.mjJNT_HINGE)):
        raise ValueError("Expected a slide or hinge")
    return float(b.data.qpos[b.model.jnt_qposadr[j.id]])


def held(state, key, ok, t, seconds):
    """Test uninterrupted dwell, assuming a call per tick including t0."""
    t = float(t)
    if not math.isfinite(t) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid dwell time")
    if not ok:
        state.pop(key, None)
        return False
    since = state.setdefault(key, t)
    if t < since:
        raise ValueError("Clock reversed without restoring the monitor")
    return t - since >= seconds - 1e-10


def latch(state, key, bad):
    """Remember a real violation even if the last sample is benign."""
    state[key] = bool(state.get(key, False) or bad)
    return state[key]
