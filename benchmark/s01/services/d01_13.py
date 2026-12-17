"""Both slippers point away from the seated resident; no foot adjustment."""
import numpy as np

from benchmark.services.equipment import released

from .bedside_history import neighbors, skin
from .care import position, resting
from .comfort import INITIAL as INITIAL
from .comfort import OPTIONS as OPTIONS
from .comfort import Comfort

SCENE_STATE = 'armchair'
PAIR = [('slipper_left_body', 'p_foot.L'), ('slipper_right_body', 'p_foot.R')]


class Footwear(Comfort):
    seconds = .5

    def start(self, b, setup):
        self.remember(b, 'p_root', 'p_foot.L', 'p_foot.R')
        # Forward is perpendicular to the opening foot baseline and goes away from the chair.
        left = position(b, 'p_foot.L')[:2] - position(b, 'p_foot.R')[:2]
        lateral = left / np.linalg.norm(left)
        forward = np.array([lateral[1], -lateral[0]])
        self.guard((position(b, 'p_foot.L')[:2] - position(b, 'p_root')[:2]) @ forward > 0.)
        self.data.update(lateral=lateral.tolist(), forward=forward.tolist())

    def ready(self, b, d):
        for key in d['initial']:
            self.fixed(b, key, .015)
        self.guard(not skin(b))
        for name, _ in PAIR:
            self.guard(not neighbors(b, name).intersection(b.human))
        for name, foot in PAIR:
            delta = position(b, name)[:2] - d['initial'][foot][:2]
            # In both mesh frames +Y is the heel opening and -Y the covered toe.
            rot = b.data.body(name).xmat.reshape(3, 3)
            if not (.22 < delta @ d['forward'] < .48 and abs(delta @ d['lateral']) < .13
                    and -rot[:2, 1] @ d['forward'] > .85 and rot[2, 2] > .92
                    and resting(b, name, 'world') and not neighbors(b, name).difference({0})):
                return False
        return d['floor'] and .12 < d['right'] < .39 and released(b)


begin = Footwear

OPTIONS = dict(OPTIONS, robot_pose='aisle_north')
