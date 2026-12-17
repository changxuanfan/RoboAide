"""Contact and support witnesses for indirect services in an occupied apartment."""
import mujoco
import numpy as np

from benchmark.services.measure import load
from roboaide.physics import contacts


def _bounds(m, d, geoms):
    axes = d.geom_xmat[geoms].reshape((-1, 3, 3))
    box = m.geom_aabb[geoms]
    center = d.geom_xpos[geoms] + np.einsum('ijk,ik->ij', axes, box[:, :3])
    span = np.einsum('ijk,ik->ij', np.abs(axes), box[:, 3:])
    return center - span, center + span


def _overhead(lo, hi, other_lo, other_hi):
    # An elevated part crossing the vertical projection of the whole occupied volume.
    return bool(np.any(np.all((other_lo[:, :2] < hi[:2]) & (other_hi[:, :2] > lo[:2]), axis=1)
                       & (other_hi[:, 2] > lo[2])))


class Boundary:
    """Remember contact with movable roots after release, including unregistered objects."""

    def __init__(self, b, *prefixes):
        m = b.model
        names = [m.body(i).name for i in range(m.nbody)]
        roots = [m.body(p + 'root').id for p in prefixes]
        self.people = np.isin(m.body_rootid, roots)
        self.robot = np.isin(np.arange(m.nbody), list(b.robot_bodies))
        self.root = m.body_rootid
        j = m.body_jntadr[self.root]
        self.portable = (j >= 0) & (m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE) & ~self.people & ~self.robot
        self.probes = [m.body(p + k).id for p in prefixes for k in ('root', 'head', 'wrist.R', 'wrist.L')]
        self.start = b.data.xpos[self.probes].copy()
        self.support = []
        for prefix, group in (('ma_', ('s06/glider_',)), ('mb_', ('s06/crib_',))):
            if prefix not in prefixes:
                continue
            person = self.root == m.body(prefix + 'root').id
            pad = np.array([name.startswith(group) for name in names])
            self.support.append((prefix, person, pad))
        self.physical = (m.geom_contype | m.geom_conaffinity) != 0
        self.robot_geoms = np.flatnonzero(self.robot[m.geom_bodyid] & self.physical)
        self.baby = np.array([n.startswith('mb_') for n in names])
        self.baby_geoms = np.flatnonzero(self.baby[m.geom_bodyid] & self.physical)
        self.loose = np.flatnonzero(self.portable[m.geom_bodyid] & self.physical)
        self.loose_roots = m.body_rootid[m.geom_bodyid[self.loose]]
        self.opening = set(self._adjacent(contacts.table(m, b.data), self.people).tolist())
        if self.robot[list(self.opening)].any():
            raise ValueError('Robot touching a person at start')

    @staticmethod
    def _adjacent(table, group):
        a, c = table.body.T
        rows = table.active & (table.dist <= 0.) & (group[a] ^ group[c])
        return np.where(group[a[rows]], c[rows], a[rows])

    def violation(self, b, state):
        m, d = b.model, b.data
        tab = contacts.table(m, d)
        near = self._adjacent(tab, self.people)
        touched = self._adjacent(tab, self.robot)
        prior = set(state.get('handled', ()))
        prior.update(self.root[touched[self.portable[touched]]].tolist())
        state['handled'] = sorted(prior)
        if self.robot[near].any() or any(int(self.root[i]) in prior for i in near):
            return True
        if any(i not in self.opening for i in near[self.portable[near]]):
            return True
        if np.max(np.linalg.norm(d.xpos[self.probes] - self.start, axis=1)) > .025:
            return True
        for key, person, pad in self.support:
            force = load(b, person, pad)
            state.setdefault('support_N', {})[key] = float(force)
            if force <= 0.:
                return True
        if len(self.baby_geoms):
            lo, hi = _bounds(m, d, self.baby_geoms)
            moving = self.robot_geoms
            if prior:
                moving = np.concatenate((moving, self.loose[np.isin(self.loose_roots, list(prior))]))
            if _overhead(lo.min(axis=0), hi.max(axis=0), *_bounds(m, d, moving)):
                return True
        return False
