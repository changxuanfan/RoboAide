"""Arrange loose cargo on the offered hand before the ordinary passive settle."""
import mujoco
import numpy as np

from roboaide.resident import handover


def seat(b, key, body):
    # Only the loose offered root changes. Never displace the person or set a
    # contact force. Align by the COM and stop just above first contact.
    m, d, actor = b.model, b.data, b.resident.R.h
    site = np.asarray(handover.sites(actor, d)['receive.R']['pos'])
    palm, fingers = handover.hand_geoms(m, actor, 'R')
    root = m.body(body).id
    qa, va = b.objects[key]['qadr'], b.objects[key]['dadr']
    d.qvel[va:va + 6] = 0
    d.qpos[qa:qa + 3] += site - d.subtree_com[root]
    start = float(d.qpos[qa + 2])
    geoms = np.flatnonzero((m.body_rootid[m.geom_bodyid] == root) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))

    def gap(dz):
        d.qpos[qa + 2] = start + dz
        mujoco.mj_fwdPosition(m, d)
        return min(mujoco.mj_geomDistance(m, d, int(a), int(c), .03, None) for a in geoms for c in palm | fingers)

    lo, hi = -.025, .12
    if gap(hi) <= 0. or gap(lo) > 0.:
        raise ValueError('Offered item is not above the expected support')
    for _ in range(17):
        mid = (lo + hi) / 2
        if gap(mid) < .00005:
            lo = mid
        else:
            hi = mid
    gap(hi)
    mujoco.mj_forward(m, d)
