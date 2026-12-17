"""Occupied-room measurements, shared by the local and adjoining-room services."""

from copy import deepcopy
from math import dist

import mujoco
import numpy as np

from roboaide.physics import contacts


def position(b, name):
    return b.data.xpos[b.model.body(name).id]


def joint(b, name):
    return float(b.data.joint(name).qpos[0])


def place(b, name, values):
    """Set a loose prop's authored pose before initial settling only."""
    obj = b.objects[name]
    start = obj['qadr']
    b.data.qpos[start:start+len(values)] = values
    b.data.qvel[obj['dadr']:obj['dadr']+6] = 0.0
    mujoco.mj_forward(b.model, b.data)


def offer(b, pose):
    """An already offered hand, using a native seated opening and unchanged passive dynamics."""
    from roboaide.resident import resident_in_home

    model, data, resident = b.model, b.data, b.resident.R
    resident_in_home.apply_old_person_opening(resident.h, 'old_person/' + pose)
    mujoco.mj_forward(model, data)
    resident.body = resident_in_home.old_person_body(model, data, resident.h)
    resident.body.update_shape(force=True)
    mujoco.mj_forward(model, data)


def load(b, name, support, normal=False):
    """Net upward support on the cargo, including friction and retained sleeping rows."""
    m = b.model
    table = contacts.table(m, b.data)
    roots = m.body_rootid
    cargo = int(m.body(name).id)
    sup = {m.body(k).id for k in support} if not isinstance(support, str) else {m.body(support).id}
    first, second = table.body.T
    a, c = roots[first] == cargo, roots[second] == cargo
    value = 0.
    for i in np.flatnonzero(table.active & (a ^ c)):
        if (second[i] if a[i] else first[i]) not in sup:
            continue
        if normal:
            value += float(table.normal(i))
        else:
            up = table.force(i)[:3] @ table.frame[i].reshape(3, 3)[:, 2]
            value += float(-up if a[i] else up)
    return value


def resting(b, name, support, fraction=0.6):
    body = b.model.body(name).id
    # A resident, tray or bin must actually bear the object after release.
    robot = getattr(b, 'robot', None)
    if robot is not None:
        # This check needs the current grip, not every link velocity and smoothed joint sensor.
        held_objects = getattr(robot, 'held_objects', None)
        for held in (held_objects() if held_objects is not None else robot.state().get('holding', ())):
            geoms = b.objects[held]['geoms']
            if any(b.model.body_rootid[b.model.geom_bodyid[g]] == body for g in geoms):
                return False
    amount = float(b.model.body_subtreemass[body]) * 9.81
    return (np.linalg.norm(b.data.cvel[body, 3:]) < .05
            and load(b, name, support) >= fraction * amount)


def palm(b, name):
    from roboaide.resident import handover

    model, data, h = b.model, b.data, b.resident.R.h
    if not handover.in_grasp_zone(model, data, h, "R", name)["ok"]:
        return False
    hand, fingers = handover.hand_geoms(model, h, 'R')
    parts = {model.body(model.geom_bodyid[j]).name for j in hand | fingers}
    return resting(b, name, parts, .7)


class Monitor:
    seconds = .4

    def __init__(self, backend, setup):
        self.data = dict(initial={}, since=None, unsafe=False, complete=False)
        self.start(backend, setup)
        self.sample(backend)

    def start(self, b, setup):
        pass

    def sample(self, b):
        ok = self.measure(b)
        now = float(b.data.time)
        d = self.data
        if not ok or d['unsafe']:
            d['since'] = None
        elif d['since'] is None:
            d['since'] = now
        d['complete'] = bool(d['since'] is not None and now - d['since'] >= self.seconds - 1e-9)

    def guard(self, condition):
        if not condition:
            self.data['unsafe'] = True

    def remember(self, b, *names):
        self.data['initial'].update({n: position(b, n).tolist() for n in names})

    def fixed(self, b, name, tolerance):
        self.guard(dist(position(b, name), self.data['initial'][name]) <= tolerance)

    @property
    def readings(self):
        return {k: self.data[k] for k in ('complete', 'unsafe')}

    @property
    def state(self):
        return deepcopy(self.data)

    def restore(self, state):
        self.data = deepcopy(state)
