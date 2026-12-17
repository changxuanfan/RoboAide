"""Native occupied reach and independently supported ottoman footprints."""
import numpy as np

from benchmark.home.indirect import _bounds, _overhead


def between(start, end, lower, upper, margin):
    first, last = np.zeros(len(lower)), np.ones(len(lower))
    compatible = np.ones(len(lower), bool)
    for axis, step in enumerate(end-start):
        lo = lower[:, axis] - start[axis] - margin
        hi = upper[:, axis] - start[axis] + margin
        if abs(step) <= 1e-10:
            compatible &= (lo <= 0) & (hi >= 0)
        else:
            first = np.maximum(first, np.minimum(lo / step, hi / step))
            last = np.minimum(last, np.maximum(lo / step, hi / step))
    return bool(np.any(compatible & (first <= last)))


class Landing:
    def __init__(self, b, guard, cargo):
        m = b.model
        self.wrist = b.data.body('ma_wrist.R').xpos.copy()
        self.others = {}
        self.geoms = {}
        for name in cargo:
            item = m.body_rootid[m.geom_bodyid] == m.body(name).id
            self.geoms[name] = np.flatnonzero(guard.physical & item)
            self.others[name] = np.flatnonzero(guard.physical & ~item & ~guard.people[m.geom_bodyid])
        self.items = np.concatenate(list(self.geoms.values()))
        self.infant = guard.baby_geoms

    def overhead(self, b):
        if not len(self.infant):
            return False
        lo, hi = _bounds(b.model, b.data, self.infant)
        return _overhead(lo.min(axis=0), hi.max(axis=0), *_bounds(b.model, b.data, self.items))

    def accessible(self, b, name):
        m, d = b.model, b.data
        seat = d.body('s06/ottoman_top')
        # The padded top is .50 m wide by .40 m deep. Project each collision
        # box onto the actual moving support; never infer inset from the COM.
        ids = self.geoms[name]
        transform = d.geom_xmat[ids].reshape((-1, 3, 3))
        local = seat.xmat.reshape(3, 3)
        box = m.geom_aabb[ids]
        centers = (d.geom_xpos[ids] - seat.xpos + np.einsum('ijk,ik->ij', transform, box[:, :3])) @ local
        span = np.einsum('ijk,ik->ij', np.abs(local.T @ transform), box[:, 3:])
        if np.any(np.abs(centers[:, :2]) + span[:, :2] > [.25, .20]):
            return False
        target = d.body(name).xipos
        current = d.body('ma_wrist.R').xpos
        if max(np.linalg.norm(target - p) for p in (current, self.wrist)) > .68:
            return False
        # Use an approach from above to avoid counting the supporting panel as
        # an obstruction to a low-profile object. The geometric test is not IK.
        goal = target.copy()
        goal[2] = _bounds(m, d, ids)[1][:, 2].max() + .025
        others = self.others[name]
        subset = np.linalg.norm(d.geom_xpos[others] - goal, axis=1) < m.geom_rbound[others] + .9
        lo, hi = _bounds(m, d, others[subset])
        return not any(between(p, goal, lo, hi, .018) for p in (current, self.wrist))
