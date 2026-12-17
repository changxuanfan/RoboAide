"""Distinguish all four dining tins from the cart's supply. Either matching lid is acceptable."""
import numpy as np

from benchmark.home.service import configure
from benchmark.services.measure import local, upright
from roboaide.behaviors.devices import PressFitPlug
from roboaide.physics import contacts

from .apartment_x import paired
from .apartment_x_visit import Cargo
from .visits import LIDS, LOUNGE, ROUND, TABLE, TALL, TIN_LID, TOP, TROLLEY, WEST, visit

SCENE_STATE = 'x02'
SETUP = {'settle_s': .6}
_dining, _ = visit(8)


def plug(b, lid):
    fit = b.model.equality(lid + '_fit').id
    tin = TALL[LIDS.index(lid)]
    unit = b.sim.rooms[lid.split('/')[0]].behaviors[lid]
    if (not isinstance(unit, PressFitPlug) or b.model.eq_obj1id[fit] != b.model.body(tin).id
            or b.model.eq_obj2id[fit] != b.model.body(lid).id):
        raise ValueError('Unmatched tin and removable cover')
    return fit, unit


def prepare(b, setup):
    if b.t:
        raise ValueError('An uncovered tin is an opening, not a reset action')
    _dining(b, setup)
    # This opening needs two loose, supported lids. Only initialize the two
    # corresponding physical catches, before settling. No fit geometry, forces,
    # trigger thresholds or model properties are changed. The cart is untouched.
    staged = {}
    for lid, y in zip(LIDS, (5.961, 6.132), strict=True):
        fit, unit = plug(b, lid)
        if unit.s['detach_count'] or unit.s['attach_count']:
            raise ValueError('Expected an unused fit at setup')
        b.data.eq_active[fit] = False
        unit.s.update(attached=False, seated=False)
        staged[lid] = [-1.824, y, .779, 1., 0., 0., 0.]
    configure(b, setup, {'stage': staged})


def cover_support(own, active, fitted, weld_n, weight, contact_n):
    # A released lid can rest on either tin. An engaged press-fit counts only
    # for its actual pair. Net signed load includes any vertical rim reaction.
    if active and not (own and fitted):
        return False
    if not active and fitted:
        return False
    return bool(.8 * weight <= contact_n + (weld_n if active else 0.) <= 1.25 * weight)


class Tins(Cargo):
    items = (*ROUND, *TALL, *LIDS)

    def start(self, b):
        self.anchor(b, TABLE, WEST, LOUNGE, TROLLEY, *TOP, TIN_LID)
        self.origins = np.array([b.data.body(k).xipos[:2] for k in (*ROUND, *TALL)])
        self.spares = [i for i in range(b.model.nbody) if b.model.body_rootid[i] == i and self.boundary.portable[i]]
        self.present = self.old_spots(b)
        self.fits = {lid: plug(b, lid) for lid in LIDS}
        for lid, (fit, unit) in self.fits.items():
            if (b.data.eq_active[fit] or unit.s['attached'] or not self.on(b, lid, 's02/mat_n_body')):
                raise ValueError('The two separate removable lids must start on the opposite mat')

    def lid(self, b, lid, tin):
        m, d = b.model, b.data
        fit, unit = self.fits[lid]
        point = local(b, tin, d.body(lid).xipos)
        if (np.linalg.norm(point[:2]) >= .012 or not .127 < point[2] < .15 or upright(b, lid) <= .94
                or np.linalg.norm(d.body(lid).cvel[3:]) >= .04):
            return False
        weight = m.body_subtreemass[m.body(lid).id] * -m.opt.gravity[2]
        active = bool(d.eq_active[fit])
        if active != unit.s['attached']:
            return False
        upward = contacts.weld_force(m, d, fit)[2] if active else 0.
        return cover_support(m.eq_obj1id[fit] == m.body(tin).id, active,
                             unit.s['attached'] and unit.s['seated'], upward, weight,
                             self.fraction(b, lid, tin) * weight)

    def old_spots(self, b):
        xyz = b.data.xipos[self.spares]
        d = np.linalg.norm(xyz[:, None, :2] - self.origins[None, :, :], axis=2)
        return set(np.flatnonzero((d.min(axis=1) < .05) & (xyz[:, 2] > .76) & (xyz[:, 2] < 1.1)))

    def check(self, b):
        upright_tins = all(upright(b, k) > .94 for k in (*ROUND, *TALL))
        tall = all(self.on(b, k, WEST) and 4.55 < b.data.body(k).xipos[1] < 5.47 for k in TALL)
        short = all(self.top(b, k, LOUNGE) for k in ROUND)
        lids = paired(LIDS, TALL, lambda lid, tin: self.lid(b, lid, tin))
        empty = not (self.old_spots(b) - self.present)
        return upright_tins and tall and short and lids and empty, any(b.data.body(k).xipos[2] < .25 for k in self.items)


begin = Tins
