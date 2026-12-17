"""Access to the basketball."""

import mujoco
import numpy as np

from benchmark.services.measure import load
from roboaide.physics import contacts

from .critical import Practice
from .local import prepare_case

SCENE_STATE = "standing"
OPTIONS = {"s05_child": True}
SETUP = {"settle_s": 2.2}


def prepare(backend, setup):
    prepare_case(backend, 12)


def obstructed(b):
    """Look for actual loaded footprints in the floor gap between the rug and wardrobe."""
    m = b.model
    t = contacts.table(m, b.data)
    x, y = t.pos[:, 0], t.pos[:, 1]
    # Fixed opening edges in room coordinates. The table ends at x=1.62.
    # The wardrobe corner is (2.30, 2.981) and the rug ends at y=1.616.
    inside = (1.62 < x) & (x < 2.30) & (1.616 < y) & (y < 2.981)
    pairs = t.body[t.active & inside & (t.body == 0).any(axis=1)]
    for root in np.unique(m.body_rootid[pairs[pairs != 0]]):
        j = m.body_jntadr[root]
        if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE or root in b.human or root in b.robot_bodies:
            continue
        floor = np.zeros(m.nbody, dtype=bool)
        floor[0] = True
        if load(b, m.body_rootid == root, floor) >= 0.8 * m.body_subtreemass[root] * -m.opt.gravity[2]:
            return True
    return False


class PracticeService(Practice):
    def sample(self, b):
        super().sample(b)
        if "since" in self.state and obstructed(b):
            self.state.pop("since", None)
            self.state["complete"] = False


def begin(backend, setup):
    return PracticeService(backend, 12)
