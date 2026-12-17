"""Protected transfers and access for the occupied bedroom in the assembled home."""
import numpy as np

from benchmark.home.custody import Custody
from benchmark.home.indirect import Boundary
from benchmark.services.equipment import released
from benchmark.services.measure import load, mask
from roboaide.physics import contacts

from .care import Monitor, joint, resting

BATH = 's04/bath_door_door'
PRIVACY = 's04/bath_door_privacy'
STAND = 'shoe_bench_PrismaticJoint'
DRAWER = 'shoe_bench_E_drawer_2'


def touching(b, item, support):
    m, tab = b.model, contacts.table(b.model, b.data)
    first, second = tab.body.T
    r, s = m.body(item).id, m.body(support).id
    return bool(np.any(tab.active & (tab.dist <= 0.) & (((m.body_rootid[first] == r) & (second == s))
                                                       | ((m.body_rootid[second] == r) & (first == s)))))


KEYS = ('keys_keys', 's03/foyer_keys_keys')


def keypad_idle(b):
    return not any(v.s.get('press_count', 0) or v.s.get('pressed', False)
                   for k, v in b.home['worlds']['s01'].behaviors.items() if k.startswith('keypad_phone_'))


def fixed_liner(m, liner, drawer):
    # In the assembled apartment the towel is an authored rigid child of the
    # drawer. A parent/child weld does not generate a contact with itself.
    child = m.body(liner).id
    parent = m.body(drawer).id
    return bool(child != parent and m.body_parentid[child] == parent and m.body_weldid[child] == parent)


class Delivery(Monitor):
    seconds = .5
    cargo = ()
    protected = ()
    passage = False

    def start(self, b, setup):
        m = b.model
        self.person = Boundary(b, 'p_')
        self.resident_mask = mask(m, 'p_root', subtree=True)
        self.seat_mask = np.array([m.body(i).name.startswith('armchair') for i in range(m.nbody)])
        self.initial_load = float(load(b, self.resident_mask, self.seat_mask))
        self.guard(self.initial_load > 0.)
        self.custody = Custody(b, self.cargo)
        self.remember(b, *self.protected)
        self.rotation = {name: b.data.body(name).xquat.copy() for name in self.protected}
        self.untouched = np.zeros(m.nbody, dtype=bool)
        self.untouched[[m.body(k).id for k in self.protected]] = True
        self.configure(b)

    def configure(self, b):
        pass

    def measure(self, b):
        d = self.data
        self.guard(not self.person.violation(b, d) and not self.custody.violation(b, d))
        d['seated_N'] = float(load(b, self.resident_mask, self.seat_mask))
        self.guard(d['seated_N'] > .5 * self.initial_load)
        for name in self.protected:
            self.fixed(b, name, .02)
            self.guard(abs(float(self.rotation[name] @ b.data.body(name).xquat)) > .995)
        if self.protected:
            tab = contacts.table(b.model, b.data)
            rows = tab.rows_between(self.person.robot, self.untouched)
            self.guard(not any(tab.active[i] and tab.dist[i] <= 0 for i in rows))
        if self.passage:
            bath = b.home['worlds']['s04'].behaviors
            d['door'] = joint(b, BATH)
            d['path'] = bool(bath['s04/bath_path_glow'].s['lit'] and joint(b, 's04/bath_path_light_rocker0') > .10)
            self.guard(d['door'] > 1.10 and d['path'])
            self.guard(abs(joint(b, PRIVACY)) < .05)
        return self.ready(b, d) and released(b)

    def starts_on(self, b, item, base):
        m = b.model
        body, support = m.body(item).id, m.body(base).id
        bearing = float(load(b, mask(m, body, subtree=True), mask(m, support)))
        self.data.setdefault('sources', {})[item] = dict(force=bearing, weight=float(m.body_subtreemass[body] * 9.81),
                                                        speed=float(np.linalg.norm(b.data.cvel[body, 3:])),
                                                        active=touching(b, item, base))
        self.guard(resting(b, item, base))

    def source(self, b, item, base):
        # Keep the same article in the original closed drawer. If its liner
        # carries it, require a physical connection back to that drawer.
        m = b.model
        origin = b.data.body(base).xipos
        offset = b.data.body(item).xipos - origin
        self.guard(abs(offset[0]) < .285 and abs(offset[1]) < .155 and -.02 < offset[2] < .065)
        self.data['source_offset'] = offset.tolist()
        liner = 'dish_towel_body'
        self.guard(abs(joint(b, STAND)) < .01)
        if touching(b, item, base):
            self.starts_on(b, item, base)
        else:
            self.starts_on(b, item, liner)
            self.data['liner'] = fixed_liner(m, liner, base)
            self.guard(self.data['liner'] and m.body(liner).id != m.body(item).id)

    def confirm_drawer(self, b, item, name, joint_name):
        progress = joint(b, joint_name) * (-1 if joint_name == STAND else 1)
        self.data['peak_access'] = max(self.data.get('peak_access', 0.), progress)
        if progress > (.19 if joint_name == STAND else .12):
            self.data['accessed'] = True
        if not touching(b, item, name) and not (self.data.get('liner') and touching(b, item, 'dish_towel_body')):
            self.guard(self.data.get('accessed', False))
