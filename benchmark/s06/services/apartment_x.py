"""Nursery deliveries to the mother's furniture, with an explicit household roster."""
import numpy as np

from benchmark.home.custody import Custody
from benchmark.home.indirect import Boundary, _bounds
from benchmark.services import measure
from benchmark.services.equipment import released
from roboaide.harness.rules import CONSTANTS
from roboaide.physics import contacts

from .apartment import Transfer, _Nursery
from .apartment_x_reach import Landing

FOOTSTOOL = 's06/ottoman_top'
TISSUES = 's03/console_tissues_body'
BOX = 's03/console_tiffin_body'
JAR = 's06/cart_cream_jar_body'
TOP = 's06/cart_diaper_2_body'
PAD = 's06/changing_dresser_pad_c2_2'


def _separate(a, b):
    alo, ahi = a
    blo, bhi = b
    return bool(np.any((ahi.max(axis=0)[:2] < blo.min(axis=0)[:2]) | (bhi.max(axis=0)[:2] < alo.min(axis=0)[:2])))


class Mother(Transfer):
    """No infant in this opening. Reject other casts rather than assuming who is present."""
    def initialize(self, b):
        if set(b.home['people']) != {'mother'} or b.home['people']['mother']['prefix'] != 'ma_':
            raise ValueError('Expected mother only')
        m, d = b.model, b.data
        names = [m.body(i).name for i in range(m.nbody)]
        if any(n.startswith('mb_') for n in names):
            raise ValueError('Infant in a mother-only opening')
        self.room = _Nursery(b)
        self.guard = Boundary(b, 'ma_')
        self.custody = Custody(b, self.setup['deliver'])
        self.landing = Landing(b, self.guard, self.setup['deliver'])
        self.people = self.guard.people
        self.baby_bodies = self.guard.baby
        self.wrist = d.body('ma_wrist.R').xpos.copy()
        self.cells = np.array([n.startswith('s06/changing_dresser_pad_c') for n in names])
        if not self.cells.any():
            raise ValueError('Missing changing pad')
        self.groups = []
        self.geom = {}
        self.anchors = {}
        for item, goal in self.setup['deliver'].items():
            i = m.body(item).id
            mask = measure.mask(m, i, subtree=True)
            dst = self.cells if goal == PAD else measure.mask(m, goal)
            self.groups.append((item, i, mask, dst, m.body_subtreemass[i] * -m.opt.gravity[2], b._body_owner.get(i)))
            self.geom[item] = np.flatnonzero(mask[m.geom_bodyid] & self.guard.physical)
            self.anchors[goal] = d.body(goal).xpos.copy()
        self.spares = {m.body(k).id: d.body(k).xpos.copy() for k in self.setup.get('preserve', ())}

    def unsafe_room(self, b, table):
        mother = b.resident_state()
        return (mother['posture'] == 'floor' or mother['tilt_deg'] > CONSTANTS['resident_tilt_max_deg'][0]
                or self.guard.violation(b, self.state) or not self.room.obs('crib.secured'))

    def evaluate(self, b):
        ok, bad = super().evaluate(b)
        m, d = b.model, b.data
        bad |= self.custody.violation(b, self.state)
        met = self.state['met']
        bad |= any(np.linalg.norm(d.body(k).xpos - p) > .04 for k, p in self.anchors.items())
        for k in self.setup.get('near', ()):
            met[k] &= np.linalg.norm(d.body(k).xipos - self.wrist) <= .68
            met[k] = bool(met[k] and self.landing.accessible(b, k))
        if JAR in self.geom and TOP in self.geom:
            gap = np.linalg.norm(d.body(JAR).xipos[:2] - d.body(TOP).xipos[:2])
            met['separate'] = bool(gap > .08 and _separate(*(_bounds(m, d, self.geom[k]) for k in (JAR, TOP))))
        if BOX in self.geom:
            table = contacts.table(m, d)
            cargo = m.body_rootid == m.body(BOX).id
            bad |= any(table.active[j] and table.dist[j] <= 0. for j in table.rows_between(cargo, self.cells))
        return bool(ok and all(met.values()) and released(b)), bool(bad)
