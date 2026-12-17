"""Clear scraps from two open drawers and the supply landing, then restore access."""
from math import dist

import mujoco
import numpy as np

from benchmark.services.equipment import released

from .bedside_history import neighbors, skin
from .care import Monitor, joint, load, place, position
from .d01_17 import side_by_side
from .disposal import Disposal
from .trolley import OPTIONS, SETUP, TABLE, brakes, on_table

__all__ = ['SETUP', 'OPTIONS', 'SCENE_STATE', 'prepare', 'begin']

SCENE_STATE = 'armchair'
PAPER = 'newspaper0_paper'
BIN = 'wastebasket_basket'
SCRAPS = tuple(f'paper_ball{i}_body' for i in range(3))
DRAWERS = ('desk_PrismaticJoint_left', 'desk_PrismaticJoint_right')


def open_desk(b):
    for k in DRAWERS:
        q = b.data.joint(k).qpos
        side = k.split('_')[-1]
        offset = -.213 - float(q[0])
        for key, info in b.objects.items():
            if f'desk_drawer_{side}_' in key:
                b.data.qpos[info['qadr']] += offset
        q[0] = -.213
    mujoco.mj_forward(b.model, b.data)


def prepare(b, setup):
    open_desk(b)
    place(b, 'paper_ball0', [1.36, -2.15, .657, 1., 0., 0., 0.])
    place(b, 'paper_ball1', [1.334, -1.625, .642, 1., 0., 0., 0.])
    place(b, 'paper_ball2', [.223, -2.20, .742, 1., 0., 0., 0.])
    place(b, 'egg', [.195, -2.4, .774])
    place(b, 'bread_roll', [.474, -2.406, .773])


class Sort(Monitor):
    def start(self, b, setup):
        self.remember(b, PAPER, TABLE, BIN)
        self.disposal = Disposal(b, SCRAPS)
        self.data.update(cleared=False, placed=False)
        self.guard(all(joint(b, k) < -.14 for k in DRAWERS) and on_table(b, SCRAPS[2]))
        self.data['spot'] = position(b, SCRAPS[2]).tolist()
        # An occupied basket may support a scrap through existing refuse.
        self.data['contents'] = [b.model.body(i).name for i in range(b.model.nbody)
                                 if b.model.body(i).name.startswith('in_wastebasket_')
                                 and dist(position(b, BIN)[:2], b.data.xipos[i, :2]) < .13]

    def measure(self, b):
        self.guard(not self.disposal.violation(b, self.data))
        self.fixed(b, PAPER, .025)
        self.fixed(b, TABLE, .015)
        self.fixed(b, BIN, .02)
        self.guard(not skin(b) and brakes(b) and b.data.body(BIN).xmat[8] > .95)
        p = position(b, BIN)
        d = self.data
        supports = [BIN, *SCRAPS]
        for name in d['contents']:
            x = b.data.body(name).xipos
            if 0. < x[2] - p[2] < .275 and dist(x[:2], p[:2]) < .13:
                supports.append(name)
        # A wedged scrap can bear sideways on its neighbours. Containment,
        # stable release and a real support reaction are all required.
        held = set(b.robot.state().get('holding', ()))
        d['support_N'] = [load(b, k, supports, normal=True) for k in SCRAPS]
        d.update(shut=[joint(b, k) > -.01 for k in DRAWERS],
                 inside=[bool(.006 < b.data.body(k).xipos[2]-p[2] < .275
                              and dist(b.data.body(k).xipos[:2], p[:2]) < .119
                              and b.data.body(BIN).xmat[8] > .95
                              and k.removesuffix('_body') not in held
                              and np.linalg.norm(b.data.body(k).cvel[3:]) < .035
                              and f > .005) for k, f in zip(SCRAPS, d['support_N'])],
                 kit=[on_table(b, k) for k in ('adhesive_tape_body', 'keypad_phone_phone')])
        self.guard(not any(v.s.get('press_count', 0) for k, v in b.sim.behaviors.items()
                           if k.startswith('keypad_phone_')))
        if any(b.model.body(TABLE).id in neighbors(b, k) for k in ('adhesive_tape_body', 'keypad_phone_phone')):
            self.guard(d['cleared'])
            d['placed'] = True
        d['cleared'] = all(d['inside']) and all(d['shut'])
        if d['placed']:
            self.guard(d['cleared'])
        return (d['placed'] and d['cleared'] and all(d['kit']) and released(b)
                and dist(position(b, 'adhesive_tape_body')[:2], d['spot'][:2]) < .095
                and b.data.body('keypad_phone_phone').xmat[8] > .80 and side_by_side(b))


begin = Sort

OPTIONS = dict(OPTIONS, robot_pose='aisle_north')
