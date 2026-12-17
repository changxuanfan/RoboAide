"""Let the seated reader see the original package and reach the magnifier."""
import mujoco
import numpy as np

from benchmark.home.indirect import _bounds
from benchmark.home.service import configure
from benchmark.services.measure import upright
from roboaide.physics import contacts
from roboaide.resident import handover

from .apartment_x_visit import Cargo
from .visits import LENS, LOUNGE, OATS, TABLE

SCENE_STATE = 'x02'
OPTIONS = {}
EPISODES = 1
INITIAL = {}
SETUP = {'settle_s': .6}
SETTING = tuple('s02/' + k + '_old_person_body' for k in ('mat', 'bowl', 'spoon', 'glass')) + (
    's02/chopstick_g1_stick', 's02/chopstick_g2_stick')


def prepare(b, setup):
    configure(b, setup, {'stage': {OATS: [-1.88, 5.755, .761, 0., 0., 0., 1.]},
                         'keep': [LENS, LOUNGE, OATS, TABLE, *SETTING]})


def faces(axes, position, eye):
    # The illustrated oats panel faces local -Y. +Y has nutrition text and a barcode.
    view = eye[:2] - position[:2]
    return bool(-axes[:2, 1] @ view >= .9 * np.linalg.norm(view) > .001)


def protected(already, xyz, origin, rotation, initial, touched):
    return bool(already and (touched or np.linalg.norm(xyz - origin) > .003
                             or np.linalg.norm(rotation - initial) > .025))


def handle(center, axes):
    # The molded stem is on local +X, not at the COM of the optical element.
    return center + axes @ [.050, 0., .0085]


def outline(m, d, geom):
    # A rotated box around a circular mesh overstates its true width.
    if m.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
        index = m.geom_dataid[geom]
        first = m.mesh_vertadr[index]
        points = m.mesh_vert[first:first + m.mesh_vertnum[index]]
    else:
        center, half = np.split(m.geom_aabb[geom], 2)
        points = center + (np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1) * half
    return points @ d.geom_xmat[geom].reshape(3, 3).T + d.geom_xpos[geom]


def disjoint(first, second, margin=.003):
    # A gap on any tested horizontal axis proves separate projected footprints.
    angles = np.arange(16) * np.pi / 16
    axes = np.array([np.cos(angles), np.sin(angles)])
    a, b = first[:, :2] @ axes, second[:, :2] @ axes
    return bool(np.any((a.max(0) + margin < b.min(0)) | (b.max(0) + margin < a.min(0))))


class Reader(Cargo):
    items = (OATS, LENS)

    def start(self, b):
        self.anchor(b, TABLE, LOUNGE, *SETTING)
        m, d = b.model, b.data
        self.up = d.body('p_upperarm01.R').xpos.copy()
        self.reach = handover.arm_reach(b.resident.h, 'R')
        self.head = d.body('p_head').xipos.copy()
        self.head_axes = d.body('p_head').xmat.reshape(3, 3).copy()
        self.initial = {k: d.body(k).xmat.copy() for k in (*SETTING, OATS, TABLE)}
        self.origin = d.body(OATS).xpos.copy()
        self.surround = np.flatnonzero(self.boundary.physical & ~self.group(b, LENS)[m.geom_bodyid])
        self.setting = np.logical_or.reduce([self.group(b, k) for k in SETTING])
        self.hulls = {}
        for name in (LENS, *SETTING):
            obj = d.body(name)
            ids = np.flatnonzero(self.boundary.physical & self.group(b, name)[m.geom_bodyid])
            world = np.vstack([outline(m, d, i) for i in ids])
            self.hulls[name] = (world - obj.xpos) @ obj.xmat.reshape(3, 3)
        self.eyes = np.array([[-.03, .105, .032], [.03, .105, .032]])
        self.initially_facing = faces(self.initial[OATS].reshape(3, 3), self.origin, self.head)
        if not (upright(b, OATS) > .96 and self.on(b, OATS, TABLE) and self.on(b, LENS, LOUNGE)):
            raise ValueError('Missing supported upright packet or lounge magnifier')

    def visible(self, b):
        m, d = b.model, b.data
        head = d.body('p_head')
        obj = d.body(OATS)
        axes = obj.xmat.reshape(3, 3)
        if not (faces(axes, obj.xpos, self.head) and faces(axes, obj.xpos, head.xipos)):
            return False
        for eye in head.xipos + self.eyes @ self.head_axes @ head.xmat.reshape(3, 3).T:
            for x, z in ((-.035, .09), (.035, .09), (0., .14)):
                target = obj.xpos + axes @ [x, 0., z]
                sight = target - eye
                hit = np.empty(1, dtype=np.int32)
                length = mujoco.mj_ray(m, d, eye, sight / np.linalg.norm(sight), None, True, -1, hit)
                if length < 0 or m.geom_bodyid[hit[0]] != m.body(OATS).id:
                    return False
        return True

    def footprint(self, b, name):
        obj = b.data.body(name)
        return self.hulls[name] @ obj.xmat.reshape(3, 3).T + obj.xpos

    def clear(self, b):
        d, m = b.data, b.model
        lens = d.body(LENS)
        grip = handle(lens.xpos, lens.xmat.reshape(3, 3))
        if any(np.linalg.norm(grip - p) > self.reach for p in (self.up, d.body('p_upperarm01.R').xpos)):
            return False
        points = self.footprint(b, LENS)
        # The entire magnifier must lie to the reader's right and inside the oak rim.
        if (points[:, 0].min() <= d.body(SETTING[0]).xpos[0]
                or np.max(np.linalg.norm(points[:, :2] - d.body(TABLE).xpos[:2], axis=1)) > .520):
            return False
        if not all(disjoint(points, self.footprint(b, name)) for name in SETTING):
            return False
        ids = self.surround
        near = np.linalg.norm(d.geom_xpos[ids] - grip, axis=1) < m.geom_rbound[ids] + .18
        ids = ids[near]
        lo, hi = _bounds(m, d, ids)
        top, bottom = grip + [.025, .025, .12], grip - [.025, .025, 0.]
        for geom in ids[np.all((lo < top) & (hi > bottom), axis=1)]:
            vertices = outline(m, d, geom)
            if np.all((vertices.min(0) < top) & (vertices.max(0) > bottom)):
                return False
        return True

    def check(self, b):
        m, d = b.model, b.data
        packet = d.body(OATS)
        tab = contacts.table(m, d)
        touched = any(tab.active[j] and tab.dist[j] <= 0 for j in tab.rows_between(self.group(b, OATS), self.boundary.robot))
        bad = protected(self.initially_facing, packet.xpos, self.origin, packet.xmat, self.initial[OATS], touched)
        bad |= any(np.linalg.norm(d.body(k).xmat - self.initial[k]) > .04 for k in (*SETTING, TABLE))
        guests = self.boundary.robot | self.group(b, LENS) | self.group(b, OATS)
        bad |= any(tab.active[j] and tab.dist[j] <= 0. for j in tab.rows_between(guests, self.setting))
        ok = (self.on(b, OATS, TABLE) and upright(b, OATS) > .96 and np.linalg.norm(packet.xpos - self.origin) < .05
              and self.on(b, LENS, TABLE) and abs(upright(b, LENS)) > .96 and self.clear(b) and self.visible(b))
        return bool(ok), bool(bad)


begin = Reader
