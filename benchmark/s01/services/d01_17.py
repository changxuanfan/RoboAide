"""Place three distinct items for writing and dialing, not the old tape task."""
from math import dist

import mujoco
import numpy as np

from benchmark.s01.setups import move_opening_objects, penetration
from benchmark.services.equipment import released
from benchmark.services.measure import mask
from roboaide.physics import contacts

from .bedside_history import neighbors, root_neighbors, skin
from .care import Monitor, joint, position
from .disposal import Disposal
from .table_history import inside
from .trolley import OPTIONS, SETUP, TABLE, brakes, on_table

__all__ = ['SETUP', 'OPTIONS', 'SCENE_STATE', 'prepare', 'begin']

SCENE_STATE = 'wheelchair'
TAPE = 'adhesive_tape_body'
PHONE = 'keypad_phone_phone'
BOOK = 'notebook_body'
PENCIL = 'kept_in_desk_drawer_left_03_pencil_blue_body'
PEN = 'in_desk_drawer_right_01_metal_pen_body'


def prepare(b, setup):
    # The incidental candy previously sat on top of the only notebook.
    # Preserve the same item on the same desktop, on a clear side patch.
    name = 'on_desk_11_candy'
    m, d = b.model, b.data
    lo, hi = b.aabb(name)
    center = np.array([*(lo[:2] + hi[:2]) / 2, lo[2]])
    for x in (1.69, 1.74, 1.79, 1.84, 1.89, 1.66):
        for y in (-2.4, -2.45, -2.35, -2.30, -2.26, -2.51, -2.20, -1.98, -1.91, -1.88, -1.61, -1.56):
            hit = np.array([-1], dtype=np.int32)
            length = mujoco.mj_ray(m, d, np.array([x, y, .82]), np.array([0., 0., -1.]),
                                   None, 1, -1, hit)
            if not .062 < length < .078:
                continue
            offset = np.array([x, y, .752]) - center
            move_opening_objects(b, (name,), offset)
            if penetration(b, (name,)) >= -.0001:
                return
            move_opening_objects(b, (name,), -offset)
    raise ValueError('A clear, supported desk patch for the loose candy is required')


def side_by_side(b):
    """The tape and handset span at most two phone lengths on the sorting card."""
    tape = b.data.body(TAPE).xipos
    phone = b.data.body(PHONE).xipos
    return dist(tape[:2], phone[:2]) <= 2 * .176


class Writing(Monitor):
    seconds = .5

    def start(self, b, setup):
        self.remember(b, TABLE, PEN, 'p_wrist.R', 'wheelchair_frame_r', 'on_desk_11_candy_body')
        self.guard(brakes(b) and all(abs(joint(b, 'desk_PrismaticJoint_' + side)) < .005 for side in ('left', 'right')))
        self.guard(b.model.body('desk_E_drawer2_54').id in neighbors(b, PENCIL))
        self.guard(b.model.body('desk_E_MICKE_109').id in neighbors(b, 'on_desk_11_candy_body'))
        right = b.model.joint('desk_PrismaticJoint_right').id
        self.other_drawer = mask(b.model, b.model.jnt_bodyid[right], subtree=True)
        self.robot = mask(b.model, *b.robot_bodies)
        self.transit = Disposal(b, (PENCIL,))
        self.data.update(accessed=False)

    def measure(self, b):
        self.guard(not self.transit.violation(b, self.data))
        self.guard(not skin(b) and brakes(b))
        for item in self.data['initial']:
            self.fixed(b, item, .015)
        self.guard(not any(o.s.get('press_count', 0) for k, o in b.sim.behaviors.items() if k.startswith('keypad_phone_')))
        self.guard(abs(joint(b, 'desk_PrismaticJoint_right')) < .005)
        # Contact is forbidden even when the drawer never opens. Use the same
        # active, non-margin contacts as the other bedside history checks.
        table = contacts.table(b.model, b.data)
        rows = table.rows_between(self.robot, self.other_drawer)
        self.guard(not np.any(table.active[rows] & (table.dist[rows] <= 0)))
        left = joint(b, 'desk_PrismaticJoint_left')
        self.data['accessed'] |= left < -.01
        if not self.data['accessed']:
            self.guard(b.model.body('desk_E_drawer2_54').id in neighbors(b, PENCIL))
        wrist = self.data['initial']['p_wrist.R']
        for name in (BOOK, PHONE, PENCIL):
            self.guard(not root_neighbors(b, name).intersection(b.human))
        for name in (BOOK, PHONE, PENCIL):
            if not (on_table(b, name) and inside(b, name) and dist(position(b, name), wrist) < .55
                    and not root_neighbors(b, name).difference({b.model.body(TABLE).id})):
                return False
        return (self.data['accessed'] and abs(left) < .01 and b.data.body(PHONE).xmat[8] > .8
                and abs(b.data.body(BOOK).xmat[8]) > .95 and released(b))


begin = Writing

OPTIONS = dict(OPTIONS, robot_pose='door')
