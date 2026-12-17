"""Raise the lid alone without changing the adjacent support rail."""
import numpy as np

from benchmark.services.equipment import released, robot_contact_rows
from benchmark.services.measure import joint
from roboaide.physics import contacts

from .checks import Monitor, device

SCENE_STATE = 'wheelchair'
SETUP = {'settle_s': .8}
OPTIONS = {'robot_pose': [3.05, 2.2, 180.]}

# A wheel parked on the bathroom mat is floor support, not a prop for the lid.
# Only TIAGo's rolling elements qualify; never the hub, base shell or grippers.
WHEELS = tuple(f'robot/wheel_{end}_{side}' for end in ('front', 'rear') for side in ('left', 'right'))
ROLLERS = frozenset(f'{wheel}_link_r{i}' for wheel in WHEELS for i in range(9))
FLOOR = {'floor', 'floor_west', 'floor_slot_south', 'floor_slot_north'}


def _parked(b, table, state):
    if b.robot_state()['holding']:
        return False
    d, m = b.data, b.model
    try:
        mat, base = m.body('bath_mat_mat').id, m.body('robot/base').id
        if any(d.ctrl[m.actuator(w + '_joint_velocity').id] != 0 for w in WHEELS):
            return False
    except KeyError:
        return False
    # Rolling on a still mat is not parking. Check speed and accumulated pose
    # change of both bodies throughout this dwell, including across restore.
    anchors = state.setdefault('mat_window', {})
    for name, i in (('base', base), ('mat', mat)):
        p, q = d.xpos[i], d.xquat[i]
        x, rot = anchors.setdefault(name, (p.tolist(), q.tolist()))
        if not (d.xmat[i, 8] > .99 and np.linalg.norm(d.cvel[i, 3:]) < .025
                and np.linalg.norm(p - x) < .002 and abs(q @ rot) > .999997):
            return False
    floor = wheels = shear = 0.
    mu = np.inf
    for k, i, j in robot_contact_rows(table, b.robot_bodies, include_body=mat):
        if mat not in (i, j):
            # All remaining rows cross the robot boundary. Only the world is exempt.
            if i and j:
                return False
            continue
        other = j if i == mat else i
        if not (-.002 <= table.dist[k] <= 0 and min(table.geom[k]) >= 0):
            return False
        # World force on the mat. Reject shear per contact, not by net force:
        # two opposing pushes should not look like a resting wheel.
        frame = table.frame[k].reshape(3, 3)
        f = (frame.T @ table.force(k)[:3]) * (1 if j == mat else -1)
        z = table.pos[k, 2]
        if other == 0:
            geom = table.geom[k, 0 if i == 0 else 1]
            if m.geom(geom).name not in FLOOR or not (abs(z) < .002 and f[2] >= 0):
                return False
            floor += f[2]
            mu = min(mu, *m.geom_friction[table.geom[k], 0])
        else:
            if other not in b.robot_bodies or m.body(other).name not in ROLLERS:
                return False
            if not (.002 < z < .025 and abs(frame[0, 2]) > .99 and np.linalg.norm(f[:2]) < -.07 * f[2]):
                return False
            wheels -= f[2]
            shear += np.linalg.norm(f[:2])
    # The floor carries the mat and the wheel load, not an additional squeeze.
    weight = -m.opt.gravity[2] * m.body_mass[mat]
    robot_weight = -m.opt.gravity[2] * sum(m.body_mass[i] for i in b.robot_bodies)
    # Do not let robot downforce enlarge the shear allowance. Compare total
    # unsigned wheel shear with the unladen mat's conservative friction budget.
    return (0 < wheels < 1.25 * robot_weight and .75 < floor / (weight + wheels) < 1.25
            and np.isfinite(mu) and shear < mu * weight)


class Lid(Monitor):
    def check(self, b):
        rail = joint(b, 'wc_bar_fold_fold')
        latch = device(b, 'catch_wc_bar_fold_fold')['latched']
        self.veto(abs(rail - self.state.setdefault('rail', rail)) > .05
                  or self.state.setdefault('latched', latch) != latch)
        self.veto(abs(joint(b, 'toilet_seat')) > .05 or device(b, 'wc')['flush_count'])
        if joint(b, 'toilet_lid') <= 1.52 or abs(b.data.joint('toilet_lid').qvel[0]) >= .03:
            return False
        table = contacts.table(b.model, b.data)
        on_mat = not released(b)
        # Never credit the other branch's dwell. Monitor.sample restarts the
        # same clock after a mode switch or any failed check.
        if on_mat != ('mat_window' in self.state):
            self.state.pop('stable', None)
        if 'stable' not in self.state:
            self.state.pop('mat_window', None)
        if on_mat and not _parked(b, table, self.state):
            return False
        # A propped lid is not an unsupported endpoint. Only the toilet
        # assembly itself may touch it during the dwell.
        lid = b.model.body('toilet_lid').id
        first, second = table.body.T
        for i, j in table.body[table.active & ((first == lid) | (second == lid))]:
            if not b.model.body(j if i == lid else i).name.startswith('toilet_'):
                return False
        return True


def begin(backend, setup):
    return Lid(backend, setup)
