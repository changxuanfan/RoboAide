"""A seated person's original reference frame must not drift into a scoring region."""
import numpy as np

from benchmark.home.indirect import Boundary, _bounds
from benchmark.services.measure import load, mask, support_loads, upright

CHAIR = 'wheelchair_frame_r'
WRIST = 'p_wrist.L'


def intersects(start, end, lower, upper, radius):
    """Segment against expanded boxes. Parallel axes cannot be handled by a small denominator."""
    enter = np.zeros(len(lower))
    leave = np.ones(len(lower))
    possible = np.ones(len(lower), bool)
    for axis, delta in enumerate(end - start):
        a, b = lower[:, axis] - start[axis] - radius, upper[:, axis] - start[axis] + radius
        if abs(delta) < 1e-10:
            possible &= (a <= 0) & (b >= 0)
        else:
            enter = np.maximum(enter, np.minimum(a / delta, b / delta))
            leave = np.minimum(leave, np.maximum(a / delta, b / delta))
    return bool(np.any(possible & (enter <= leave)))


class Seat:
    def __init__(self, b, stool=None, permitted=None):
        m, d = b.model, b.data
        self.people = Boundary(b, 'p_')
        self.person = self.people.people
        self.names = [m.body(i).name for i in range(m.nbody)]
        self.frame = d.body(CHAIR).xpos.copy()
        self.axis = d.body(CHAIR).xmat.copy()
        self.wrist = d.body(WRIST).xpos.copy()
        self.pads = [np.array([n.startswith(p) for n in self.names])
                     for p in ('wheelchair_cushion', 'wheelchair_plate_r', 'wheelchair_plate_l')]
        self.stool = stool
        if stool:
            self.spot = d.body(stool).xpos.copy()
            self.cargo = mask(m, stool, subtree=True)
            self.floor = np.array([i == 0 or n.startswith('world__cell') for i, n in enumerate(self.names)])
            self.weight = float(m.body_mass[self.cargo].sum() * -m.opt.gravity[2])
        self.other = []
        if permitted is not None:
            for j in range(m.njnt):
                k = m.joint(j).name
                if m.jnt_type[j] < 2 or k in permitted or ('/' in k and not k.startswith('s04/')):
                    continue
                if any(tag in k.lower() for tag in ('drawer', 'prismaticjoint', 'cabinet', 'wardrobe')):
                    self.other.append((j, float(d.joint(j).qpos[0]), .005 if m.jnt_type[j] == 2 else .02))

    def check(self, a, b):
        d = b.data
        wc = b.sim.behaviors['wheelchair'].s
        loads = support_loads(b, self.person, self.pads)
        a.state['seat'] = loads
        a.veto(self.people.violation(b, a.state) or not (wc['brake_l'] and wc['brake_r'])
               or loads[0] <= 240 or min(loads[1:]) <= 0 or np.linalg.norm(d.body(CHAIR).xpos - self.frame) > .01
               or np.linalg.norm(d.body(CHAIR).xmat - self.axis) > .04)
        if self.stool:
            a.veto(np.linalg.norm(d.body(self.stool).xpos - self.spot) > .02 or upright(b, self.stool) < .97
                   or load(b, self.cargo, self.floor) < .6 * self.weight)
        a.veto(any(abs(float(d.joint(j).qpos[0]) - start) > tolerance for j, start, tolerance in self.other))

    def clear(self, b, item):
        m, d = b.model, b.data
        start = d.body(WRIST).xpos
        target = d.body(item).xipos
        # Screen occupied hand access, not a grasp or a claim that the person can perform it.
        body = m.geom_bodyid
        exclude = self.person | (m.body_rootid == m.body(item).id)
        reach = np.linalg.norm(d.geom_xpos - target, axis=1) < m.geom_rbound + .28
        nearby = np.flatnonzero(self.people.physical & ~exclude[body] & reach)
        lo, hi = _bounds(m, d, nearby)
        return not intersects(start, target, lo, hi, .018)
