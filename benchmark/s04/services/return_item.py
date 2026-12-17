"""Initial supported grasp and assisted shelf return."""
import numpy as np

from benchmark.services.measure import load

from .checks import Monitor, hand
from .geometry import Bearing, bodies


def position(b, item, center):
    i = b.model.body(item).id
    b.data.joint(int(b.model.body_jntadr[i])).qpos[:3] += center - b.data.xipos[i]


class Return(Monitor):
    def __init__(self, b, setup, item, where):
        super().__init__(b, setup)
        self.shelf = Bearing(b, item, bodies(b.model, where))
        self.item = item
        self.state["wrist"] = b.data.body("p_wrist.R").xpos.tolist()
        self.readings["opening_palm_N"] = load(b, self.shelf.cargo, hand(b, "R"))

    def returned(self, b, low, high):
        self.veto(np.linalg.norm(b.data.body("p_wrist.R").xpos - self.state["wrist"]) > .02)
        c = b.data.body(self.item).xipos
        return (np.all(c >= low) and np.all(c <= high) and not b.robot.holds(self.item.removesuffix("_body"))
                and self.shelf.supported(b))
