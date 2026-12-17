"""Preserve the drawer liner through transport and the closing stroke."""

from math import dist

import numpy as np

from benchmark.home.custody import Custody
from benchmark.home.service import configure
from benchmark.s04.services.geometry import collider_bounds
from benchmark.services.equipment import released
from benchmark.services.measure import local

from .apartment_x import DRAWER, Stand, at, inside, storage
from .care import joint, resting
from .x01_03 import BENCH, DOOR, DRAWERS, PURSE

SCENE_STATE = 'x01'
SETUP = {'settle_s': .6}
STAND_DRAWER = 'shoe_bench_PrismaticJoint'
TOWEL = 'dish_towel_body'
CONTENTS = ('shoe_bench_E_drawer_2', 'pack_soap_pack', 'in_shoe_bench_drawer_01_sponge_3_body',
            'in_shoe_bench_drawer_06_sponge_2_body')
BRUSH = 's04/f_v_drawer_top_5_body'
CREAM = 's04/f_mc_shelf1_w_3_body'


def prepare(b, setup):
    configure(b, setup, dict(stage={BRUSH: [-2.46, .116, .842], CREAM: [-2.61, .128, .841]},
                             opening={'s04/bath_door_door': [1.45]},
                             keep=[*CONTENTS, TOWEL, *DRAWERS, DOOR, 's04/bath_door_leaf']))


def liner_ok(point, relative):
    # Rigidly fitted to this slider in HOME: require the original COM in
    # drawer coordinates instead of an impossible force between welded bodies.
    return (dist(point, [.1184, .16166, .04252]) < .005 and np.linalg.norm(relative - np.eye(3)) < .04)


class Grooming(Stand):
    def start(self, b, setup):
        super().start(b, setup)
        self.center = at(b, TOWEL, DRAWER).copy()
        m, d = b.model, b.data
        towel = m.body(TOWEL).id
        drawer = m.body(DRAWER).id
        if m.body_jntnum[towel] or m.body_parentid[towel] != drawer or m.body_weldid[towel] != m.body_weldid[drawer]:
            raise ValueError('Expected the original fitted drawer liner')
        self.custody = Custody(b, [BRUSH, CREAM])
        self.liner = d.body(DRAWER).xmat.reshape(3, 3).T @ d.body(TOWEL).xmat.reshape(3, 3)
        self.store = [(k, joint(b, k), limit) for k, limit in storage(b.model, STAND_DRAWER)]
        self.shape = collider_bounds(b, BRUSH)[b.model.body(BRUSH).id]
        if not liner_ok(self.center, self.liner):
            raise ValueError('Missing the right-hand liner')

    def measure(self, b):
        self.safe(b)
        self.guard(not self.custody.violation(b, self.data))
        relative = b.data.body(DRAWER).xmat.reshape(3, 3).T @ b.data.body(TOWEL).xmat.reshape(3, 3)
        self.guard(liner_ok(at(b, TOWEL, DRAWER), relative) and dist(at(b, TOWEL, DRAWER), self.center) < .001
                   and np.linalg.norm(relative - self.liner) < .001)
        self.guard(all(abs(joint(b, k) - start) <= limit for k, start, limit in self.store))
        brush = b.data.body(BRUSH)
        points = local(b, DRAWER, self.shape @ brush.xmat.reshape(3, 3).T + brush.xpos)
        contained = inside(points.min(axis=0), points.max(axis=0))
        if b.data.joint(STAND_DRAWER).qvel[0] > .005 and points[:, 2].min() < .128:
            near = bool(np.all(points.max(axis=0) > [-.277, 0., 0.]) and np.all(points.min(axis=0) < [.277, .339, .128]))
            self.guard(not near or contained)
        return (contained and abs(joint(b, STAND_DRAWER)) < .01 and resting(b, BRUSH, TOWEL)
                and resting(b, CREAM, BENCH)
                and b.data.body(CREAM).xmat[8] > .95 and dist(at(b, CREAM)[:2], at(b, PURSE)[:2]) <= .24
                and released(b))


begin = Grooming
