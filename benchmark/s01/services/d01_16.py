"""Compare three original reels without disturbing the preplaced reel."""
from itertools import combinations
from math import dist

import mujoco
import numpy as np

from benchmark.s01.setups import TABLE_BOARD, OverbedTable
from benchmark.services.equipment import released

from .bedside_history import neighbors, skin
from .care import Monitor, joint, place, position
from .comfort import INITIAL as INITIAL
from .comfort import OPTIONS as OPTIONS
from .table_history import inside
from .trolley import TABLE, brakes, on_table

SCENE_STATE = 'wheelchair'
SETUP = {'settle_s': .9}
REELS = ('in_wardrobe_basket_04_thread_spool_1', 'in_wardrobe_basket_01_thread_spool_2',
         'in_wardrobe_basket_00_thread_spool_3')
BODIES = tuple(n + '_body' for n in REELS)


def prepare(b, setup):
    OverbedTable.put_breakfast_on_cabinet(b)
    place(b, 'egg', [.195, -2.4, .774])
    place(b, 'bread_roll', [.474, -2.406, .773])
    for key, x, y, z in zip(REELS, (.226, 1.13, 1.13), (-2.178, -1.34, -1.51), (.741, 0., 0.)):
        place(b, key, [x, y, z + .08, 1., 0., 0., 0.])
        lo, _ = b.aabb(key)
        place(b, key, [x, y, 2 * z + .0806 - float(lo[2])])


def near_half(b, key):
    g = b.model.geom(TABLE_BOARD).id
    # Only the short board axis splits near from far; no arbitrary left/right order.
    box = b.model.geom_aabb[g]
    matrix = b.data.geom_xmat[g].reshape(3, 3)
    axis = matrix[:, np.argsort(box[3:])[1]]
    origin = b.data.geom_xpos[g] + matrix @ box[:3]
    return (position(b, 'p_root') - origin) @ axis * ((position(b, key) - origin) @ axis) > 0


def exposed(b, name):
    # Geometrical readback. Appearance and color still need a seated view audit.
    m, d = b.model, b.data
    head, item = m.body('p_head').id, m.body(name).id
    eye = d.xpos[head]
    for dz in (-.004, .004):
        ray = d.xipos[item] + [0., 0., dz] - eye
        ray /= np.linalg.norm(ray)
        hit = np.array([-1], dtype=np.int32)
        length = mujoco.mj_ray(m, d, eye + .11 * ray, ray, None, True, head, hit)
        if length < 0 or hit[0] < 0 or m.geom_bodyid[hit[0]] != item:
            return False
    return True


class Reels(Monitor):
    seconds = .5

    def start(self, b, setup):
        self.remember(b, BODIES[0], TABLE, 'p_root', 'wheelchair_frame_r')
        self.data.update(original_supported=bool(on_table(b, BODIES[0])), near=bool(near_half(b, BODIES[0])),
                         unlocked=not brakes(b), floor=[float(position(b, k)[2]) for k in BODIES[1:]])
        self.guard(self.data['original_supported'] and self.data['near'] and self.data['unlocked'])
        self.guard(all(position(b, k)[2] < .05 for k in BODIES[1:]))
        self.data.update(locked=False, loaded=False, preplaced=b.data.body(BODIES[0]).xquat.tolist())

    def measure(self, b):
        d = self.data
        for name in d['initial']:
            self.fixed(b, name, .005 if name == BODIES[0] else .015)
        self.guard(not skin(b) and on_table(b, BODIES[0]) and not neighbors(b, BODIES[0]).intersection(b.robot_bodies))
        self.guard(abs(b.data.body(BODIES[0]).xquat @ d['preplaced']) > .999)
        self.guard(all(abs(joint(b, 'desk_PrismaticJoint_' + k)) < .005 for k in ('left', 'right')))
        if any(b.model.body(TABLE).id in neighbors(b, k) for k in BODIES[1:]):
            self.guard(d['locked'])
            d['loaded'] = True
        d['locked'] = bool(brakes(b))
        if d['loaded']:
            self.guard(d['locked'])
        if not d['loaded'] or not all(on_table(b, k) and near_half(b, k) and inside(b, k) for k in BODIES):
            return False
        distances = sorted(dist(position(b, a)[:2], position(b, c)[:2]) for a, c in combinations(BODIES, 2))
        d['clear'] = [exposed(b, k) for k in BODIES]
        return .13 < distances[0] and distances[1] < .27 and all(d['clear']) and released(b)


begin = Reels

OPTIONS = dict(OPTIONS, robot_pose='aisle_north')
