"""Independent deliveries, ordered presentations, and storage in the nursery."""
import mujoco
import numpy as np

from benchmark.home.custody import Custody
from benchmark.home.indirect import Boundary, _bounds
from benchmark.s04.services.geometry import collider_bounds
from benchmark.services.equipment import released
from benchmark.services.measure import local, mask
from roboaide.physics import contacts

from .apartment import Transfer
from .apartment_x import TISSUES, Mother
from .apartment_x_reach import Landing

BIRD = 's06/rattle_bird_body'
CHEST = 's06/toy_chest_box'
LID = 's06/toy_chest_lid'
BRUSH = 's06/hairbrush_baby_body'
FRAME = 's06/shelf_photo_frame'
CALENDAR = 's03/console_calendar_body'


def overlap(state, delivered, globe, floor):
    if delivered and globe != floor:
        state['comparison'] = True
    return bool(state.get('comparison') and globe and floor)


class Quiet(Transfer):
    def initialize(self, b):
        super().initialize(b)
        if set(b.home['people']) != {'mother', 'baby'}:
            raise ValueError('Expected the infant and mother')
        self.guard = Boundary(b, 'ma_', 'mb_')
        self.custody = Custody(b, self.setup['deliver'])
        self.landing = Landing(b, self.guard, self.setup['deliver'])
        self.origins = {n: b.data.body(n).xpos.copy() for n in self.setup['deliver'].values()}
        self.initial_devices = self.devices()
        if 's06/white_noise.running' not in self.initial_devices or 's06/night_light_lamp.lit' not in self.initial_devices:
            raise ValueError('Missing monitored equipment')

    def devices(self):
        fields = {}
        for name, device in self.room.units.items():
            for key in ('lit', 'brightness', 'running', 'volume', 'mode'):
                if key in device.s and (key in ('lit', 'brightness') or name in ('s06/white_noise', 's06/mobile')):
                    fields[name + '.' + key] = device.s[key]
        return fields

    def evaluate(self, b):
        ok, bad = super().evaluate(b)
        bad |= self.guard.violation(b, self.state) or self.custody.violation(b, self.state)
        bad |= self.initial_devices != self.devices()
        bad |= any(np.linalg.norm(b.data.body(k).xpos - p) > .04 for k, p in self.origins.items())
        bad |= self.landing.overhead(b)
        ok = ok and self.landing.accessible(b, TISSUES)
        return bool(ok and released(b)), bool(bad)


def within(lo, hi):
    # The oak chest's internal deck is at .076, below the .405 lid underside.
    return bool(np.all(lo >= [-.384, -.184, .074]) and np.all(hi <= [.384, .184, .404]))


class Tidy(Mother):
    def initialize(self, b):
        super().initialize(b)
        self.bird = mask(b.model, BIRD, subtree=True)
        self.lid = mask(b.model, LID, subtree=True)
        pieces = np.unique(b.model.geom_bodyid[self.geom[BIRD]])
        self.outline = collider_bounds(b, *(b.model.body(i).name for i in pieces))
        if self.room.obs('toy_chest_lid.open') or abs(b.data.joint(LID).qpos[0]) > .012:
            raise ValueError('Expected the chest closed')

    def evaluate(self, b):
        ok, bad = super().evaluate(b)
        m, d = b.model, b.data
        # Test every active hull in the chest frame. Transforming axis-aligned
        # boxes twice invents corners below the deck for tilted round pieces.
        world = np.vstack([pts @ d.xmat[i].reshape(3, 3).T + d.xpos[i] for i, pts in self.outline.items()])
        vertices = local(b, CHEST, world)
        inside = within(vertices.min(axis=0), vertices.max(axis=0))
        joint = d.joint(LID)
        shut = abs(joint.qpos[0]) < .012 and abs(joint.qvel[0]) < .015
        tab = contacts.table(m, d)
        bad |= any(tab.active[r] and tab.dist[r] <= 0. for r in tab.rows_between(self.bird, self.lid))
        if self.room.obs('toy_chest_lid.open'):
            self.state['opened'] = True
        if inside and self.state.get('opened') and not shut:
            self.state['stored'] = True
        return bool(ok and inside and shut and self.state.get('stored')), bool(bad)


def front(mat, name):
    # Standing frame: photograph on the positive X side of its backing.
    # Calendar: page faces local -Y, hanging strip and rear cover face +Y.
    return mat[:, 0] if name == FRAME else -mat[:, 1]


def eye_points(head, offsets):
    # ma_head.xpos is a joint at the neck, not an optical origin. Carry the
    # cast's actual left/right eye landmarks with the moving head frame.
    return head.xpos + offsets @ head.xmat.reshape(3, 3).T


class Display(Mother):
    def initialize(self, b):
        super().initialize(b)
        human = b.home['people']['mother']['human']
        self.offsets = np.array([human.heads[human.idx(name)] - human.heads[human.idx('head')]
                                 for name in ('eye.L', 'eye.R')])
        self.head = eye_points(b.data.body('ma_head'), self.offsets).mean(axis=0)
        self.faces = {FRAME: (0, .067), CALENDAR: (1, .095)}
        ends = []
        for name in self.setup['preserve'][:2]:
            group = mask(b.model, name, subtree=True)
            idx = np.flatnonzero(group[b.model.geom_bodyid] & self.guard.physical)
            low, high = _bounds(b.model, b.data, idx)
            ends.append((low[:, 0].min(), high[:, 0].max()))
        self.left, self.right = sorted(ends)[0][1], sorted(ends)[1][0]

    def visible(self, b, name):
        m, d = b.model, b.data
        body = d.body(name)
        axis, height = self.faces[name]
        mat = body.xmat.reshape(3, 3)
        normal = front(mat, name)
        center = body.xpos + mat[:, 2] * height
        for eye in eye_points(d.body('ma_head'), self.offsets):
            direction = eye - center
            if normal[:2] @ direction[:2] < .8 * np.linalg.norm(direction[:2]):
                return False
            for offset in (-.035, 0., .035):
                aim = center + offset * mat[:, 1-axis]
                ray = aim - eye
                hit = np.empty(1, dtype=np.int32)
                length = mujoco.mj_ray(m, d, eye, ray / np.linalg.norm(ray), None, True, m.body('ma_head').id, hit)
                if length < 0 or m.body_rootid[m.geom_bodyid[hit[0]]] != m.body(name).id:
                    return False
        return True

    def evaluate(self, b):
        ok, bad = super().evaluate(b)
        met = self.state['met']
        bad |= any(met[n] for n in self.faces) and not self.state.get('cleared', False)
        if met[BRUSH]:
            self.state['cleared'] = True
        if not ok:
            return False, bool(bad)
        one, two = (b.data.body(n).xipos[0] for n in self.faces)
        for n in self.faces:
            low, high = _bounds(b.model, b.data, self.geom[n])
            if low[:, 0].min() <= self.left or high[:, 0].max() >= self.right or not self.visible(b, n):
                return False, bool(bad)
        return bool(abs(one - two) > .10), bool(bad)
