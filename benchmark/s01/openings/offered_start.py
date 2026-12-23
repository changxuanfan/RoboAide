import mujoco
import numpy as np

from roboaide.resident import handover


def seat(b, key, body, *, actor=None):
    # Only the loose offered root changes. Never displace the person or set a
    # contact force. Align by the COM and stop just above first contact.
    m, d = b.model, b.data
    if actor is None:
        actor = b.resident.R.h
    site = np.asarray(handover.sites(actor, d)["receive.R"]["pos"])
    palm, fingers = handover.hand_geoms(m, actor, "R")
    root = m.body(body).id
    qa, va = b.objects[key]["qadr"], b.objects[key]["dadr"]
    d.qvel[va : va + 6] = 0
    d.qpos[qa : qa + 3] += site - d.subtree_com[root]
    start = float(d.qpos[qa + 2])
    geoms = np.flatnonzero((m.body_rootid[m.geom_bodyid] == root) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))

    def gap(dz):
        d.qpos[qa + 2] = start + dz
        mujoco.mj_fwdPosition(m, d)
        return min(mujoco.mj_geomDistance(m, d, int(a), int(c), 0.03, None) for a in geoms for c in palm | fingers)

    lo, hi = -0.025, 0.12
    if gap(hi) <= 0.0 or gap(lo) > 0.0:
        raise ValueError("Offered item is not above the expected support")
    for _ in range(17):
        mid = (lo + hi) / 2
        if gap(mid) < 0.00005:
            lo = mid
        else:
            hi = mid
    gap(hi)
    mujoco.mj_forward(m, d)
