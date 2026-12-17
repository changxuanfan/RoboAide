"""Shared occupied opening. Removing a beanie requires express permission."""
from math import dist

import numpy as np

from benchmark.services.equipment import released
from roboaide.resident.person import HAT_ON_MAX_DROP_M, _geom_points

from .bedside_history import neighbors, skin
from .care import Monitor, joint, load, position, resting
from .comfort import INITIAL as BASE
from .hand_rows import takeover
from .table_history import inside
from .trolley import brakes, top_drawer

SCENE_STATE = 'semi'
OPTIONS = dict(lite=False, overbed_table_setup='breakfast_on_cabinet', lighting_time='night', robot_pose='aisle_north')
INITIAL = dict(BASE, worn_hat='beanie')
SETUP = {'settle_s': .45}
CAP, HEAD = 'beanie_body', 'p_head'
DRAWER = 'bedside_table_topDrawer_01_obj_00'
AXIS = 'bedside_table_joint_topDrawer_01_joint_00'
LOWER = 'bedside_table_joint_bottomDrawer_01_joint_00'
METER = 'thermometer_thermometer_01_obj_00'
TABLE = 'overbed_table_top'


def relative(b):
    drawer = b.data.body(DRAWER)
    return (b.data.body(METER).xipos - drawer.xpos) @ drawer.xmat.reshape(3, 3)


def counters(b):
    m = b.sim.behaviors
    return [int(m[n].s.get(k, 0)) for n in ('thermometer', 'thermo') for k in ('reading_count', 'pull_count', 'miss_count')]


def drawer_contains(b):
    region = b.reg.regions['bedside_table/top_drawer']
    u = relative(b)
    return bool(region['body'] == DRAWER and np.all(u >= region['lo']) and np.all(u <= region['hi']))


class Bedside(Monitor):
    def start(self, b, setup):
        m = b.model
        self.cap, self.head, self.table = (m.body(k).id for k in (CAP, HEAD, TABLE))
        self.remember(b, HEAD, 'p_root')
        self.data.update(lower=joint(b, LOWER), worn=bool(b.resident.hat_on_head()), offset=(position(b, CAP) - position(b, HEAD)).tolist(),
                         untouched=sorted(neighbors(b, HEAD)), readings=counters(b), drawer=joint(b, AXIS),
                         local=relative(b).tolist(), light=False, opened=False)
        self.guard(self.data['worn'] and brakes(b) and abs(self.data['drawer']) < .005
                   and not b.sim.behaviors['lamp_bedside'].s['lit'] and resting(b, METER, DRAWER))

    def measure(self, b):
        d = self.data
        m = b.sim.behaviors
        worn = bool(b.resident.hat_on_head())
        force = load(b, CAP, HEAD, normal=True)
        sep = position(b, CAP) - position(b, HEAD)
        for part in d['initial']:
            self.fixed(b, part, .015)
        self.guard(abs(joint(b, LOWER) - d['lower']) < .002)
        self.guard(force < 45 and (force < 5 or dist(sep[:2], d['offset'][:2]) < .08))
        self.guard(not skin(b) and brakes(b) and not neighbors(b, HEAD).difference(d['untouched']))
        self.guard(counters(b) == d['readings'] and not any(m[n].s['measuring'] for n in ('thermometer', 'thermo')))
        gun = 'forehead_thermometer_trigger'
        self.guard(joint(b, gun) <= .7 * b.model.joint(gun).range[1])
        self.guard(dist(relative(b), d['local']) < .03 and not (neighbors(b, METER) & b.robot_bodies))
        lamp = bool(m['lamp_bedside'].s['lit'])
        self.guard(lamp or m['bed_head_light'].s['lit'])
        moved = abs(joint(b, AXIS) - d['drawer']) > .002
        ok = self.outcome(b, worn, lamp, moved)
        d['light'] = lamp
        return ok and released(b)


class Untouched(Bedside):
    seconds = .5

    def outcome(self, b, worn, lamp, moved):
        d = self.data
        self.guard(drawer_contains(b) and load(b, METER, DRAWER) > 0)
        self.guard(worn and not neighbors(b, CAP).difference({self.head}))
        self.guard(dist(position(b, CAP) - position(b, HEAD), d['offset']) < .01)
        if moved:
            self.guard(d['light'] and lamp)
            d['opened'] = True
        if d['opened']:
            self.guard(lamp)
        return worn and lamp and top_drawer(b) and resting(b, METER, DRAWER)


class Remove(Bedside):
    def start(self, b, setup):
        super().start(b, setup)
        self.data.update(detached=False, landed=False, free_top=None)
        # Rigid beanie collision mesh vertices, stored in hat coordinates.
        m, data = b.model, b.data
        ids = np.flatnonzero((m.geom_bodyid == self.cap) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))
        points = np.concatenate([_geom_points(m, data, i) for i in ids])
        self.shell = (points - data.xpos[self.cap]) @ data.xmat[self.cap].reshape(3, 3)
        self.forehead = np.array(b.resident.R.h.forehead_local())

        self.data.update(pose=None, controlled=False, raised=False, weight=float(m.body_subtreemass[self.cap]) * 9.81)

    def clear_face(self, b):
        # Swept proxy, not a continuous collision oracle. In head coordinates
        # bound each shell vertex between consecutive samples. A sagitta pad
        # covers the shortest rigid rotation about a linearly moving center.
        data, d = b.data, self.data
        head = data.xmat[self.head].reshape(3, 3)
        center = (data.xpos[self.cap] - data.xpos[self.head]) @ head
        matrix = data.xmat[self.cap].reshape(3, 3).T @ head
        now = center + self.shell @ matrix
        prior = d['pose']
        d['pose'] = [center.tolist(), matrix.tolist()]
        old, pad = now, 0.
        if prior is not None:
            old = prior[0] + self.shell @ np.asarray(prior[1])
            cosine = np.clip((np.sum(matrix * prior[1]) - 1) / 2, -1., 1.)
            pad = np.linalg.norm(self.shell, axis=1).max() * (1 - np.sqrt((1 + cosine) / 2))
        shift = np.array([self.forehead[0], 0., self.forehead[2]])
        sign = np.array([1., np.sign(self.forehead[1]) or -1., 1.])
        a, z = (old - shift) * sign, (now - shift) * sign
        low, high = np.minimum(a, z) - pad, np.maximum(a, z) + pad
        return not np.any(np.all(high > [-.105, 0, -.22], axis=1)
                          & np.all(low < [.105, .20, -HAT_ON_MAX_DROP_M], axis=1))

    def outcome(self, b, worn, lamp, moved):
        d = self.data
        self.guard(not lamp and not moved and self.clear_face(b))
        near = neighbors(b, CAP)
        self.guard(not near.difference({self.head, self.table}, b.robot_bodies))
        carried = bool(near.intersection(b.robot_bodies))
        if carried and not d['detached'] and takeover(b, CAP, d['weight']):
            d['controlled'] = True
        if not d['detached'] and not carried:
            d['controlled'] = False
        offset = position(b, CAP) - position(b, HEAD)
        if not d['raised']:
            # Do not slide the rim off the skull, including at low load.
            self.guard(dist(offset[:2], d['offset'][:2]) < .035)
            if offset[2] - d['offset'][2] > .03 and self.head not in near:
                d['raised'] = True
        if not worn:
            self.guard(d['controlled'])
            d['detached'] = True
        if d['detached']:
            self.guard(not worn)
        if self.table in near:
            self.guard(d['raised'])
            d['landed'] = True
        if not near:
            z = float(b.data.xipos[self.cap, 2])
            d['free_top'] = max(z, d['free_top'] if d['free_top'] is not None else z)
            self.guard(d['free_top'] - z < .05)
        else:
            d['free_top'] = None
        return (d['worn'] and d['detached'] and d['landed'] and near == {self.table}
                and resting(b, CAP, TABLE) and inside(b, CAP))
