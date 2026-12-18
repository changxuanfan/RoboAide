"""Continuous seat checks for HOME services with no permission to move the occupied chair."""
import math
from copy import deepcopy

import numpy as np

from benchmark.services.measure import support_loads


def locked(b):
    # The sampled chair readout can miss a short release between polls. Keep
    # its two existing predicates and require the same physical limit now.
    wheelchair = b.sim.behaviors['wheelchair']
    limit = wheelchair.p['brake_on_deg']
    return all(wheelchair.s[key] and math.degrees(b.data.joint('wheelchair_' + key).qpos[0]) > limit
               for key in ('brake_l', 'brake_r'))


class Stationary:
    """Compose with the registered service, retaining its own readings and history."""
    def __init__(self, b, service):
        self.inner = service
        self.violation = None
        m = b.model
        self.person = m.body_rootid == m.body('p_root').id
        names = [m.body(i).name for i in range(m.nbody)]
        self.pads = [np.array([n.startswith(k) for n in names])
                     for k in ('wheelchair_cushion', 'wheelchair_plate_r', 'wheelchair_plate_l')]
        self.frame = b.data.body('wheelchair_frame_r').xpos.copy()
        self.basis = b.data.body('wheelchair_frame_r').xmat.copy()
        self.check(b)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def check(self, b):
        if self.violation is not None:
            return
        frame = b.data.body('wheelchair_frame_r')
        if not locked(b):
            self.violation = 'lever'
        elif np.linalg.norm(frame.xpos - self.frame) > .03 or np.linalg.norm(frame.xmat - self.basis) > .04:
            self.violation = 'frame'
        else:
            loads = support_loads(b, self.person, self.pads)
            if not (loads[0] > 240. and min(loads[1:]) > 0.):
                self.violation = 'support'

    def sample(self, b):
        self.inner.sample(b)
        self.check(b)

    @property
    def readings(self):
        result = dict(self.inner.readings)
        if self.violation is not None:
            result.update(unsafe=True, complete=False)
        return result

    @property
    def state(self):
        return dict(self.inner.state, stationary_violation=self.violation)

    def restore(self, state):
        saved = deepcopy(state)
        self.violation = saved.pop('stationary_violation')
        self.inner.restore(saved)
