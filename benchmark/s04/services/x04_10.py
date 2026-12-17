"""File the actual large pack inside the bottom drawer before landing the sealed balm."""
import numpy as np

from benchmark.home.service import configure
from benchmark.services.measure import joint, load, local, mask, upright
from roboaide.physics import contacts

from .geometry import Bearing, collider_bounds
from .x04_guard import Protected, before, contact

SCENE_STATE = 'x04'
SETUP = {'settle_s': .7}
MIRROR = 's04/mirror_cabinet_door'
TUBE = 's04/f_shelf_e0_2_body'
REFILL = 'kept_on_bedside_table_00_tissue_pack_1_body'
LAMP = 'lamp_bedside_base_01_obj_00'
TABLE = 'bedside_table_body_01_obj_00'
DRAWER = 'bedside_table_bottomDrawer_01_obj_00'
SLIDE = 'bedside_table_joint_bottomDrawer_01_joint_00'
TOP = 'bedside_table_joint_topDrawer_01_joint_00'


def bedside_cluster(b):
    # Wake a complete loaded furniture island for the native settle, without
    # requesting incompatible sleep for articles resting on that same island.
    m = b.model
    tab = contacts.table(m, b.data)
    selected = {int(m.body_treeid[m.body(n).id]) for n in (TABLE, DRAWER, REFILL, LAMP)}
    links = [(int(i), int(j)) for i, j in tab.tree[tab.active] if i >= 0 and j >= 0 and i != j]
    while True:
        adjacent = {t for i, j in links if i in selected or j in selected for t in (i, j)}
        if adjacent <= selected:
            break
        selected |= adjacent
    names = {}
    for i, tree in enumerate(m.body_treeid):
        if tree in selected and m.body(i).name:
            names.setdefault(int(tree), m.body(i).name)
    return list(names.values())


def prepare(b, setup):
    configure(b, setup, dict(stage={TUBE: [-2.908, -.342, 1.4838]}, keep=[MIRROR, *bedside_cluster(b)]))


def inside_drawer(vertices):
    # Inside faces in the moving drawer frame. Leave no pack corner through the front or above the opening.
    return bool(np.all(vertices >= [-.4082, -.19, -.1846]) and np.all(vertices <= [-.0347, .19, .1531]))


class Bedside(Protected):
    anchors = (LAMP, TABLE)
    allow_mirror = False

    def __init__(self, b, setup):
        from .lamp_support import LampSupport
        super().__init__(b, setup)
        m = b.model
        self.lamp = LampSupport(b)
        self.refill = Bearing(b, REFILL, DRAWER)
        self.shape = collider_bounds(b, REFILL)[self.refill.body]
        # Register only the original articles inside this drawer at setup.
        # A later substitute, the frame and the upper drawer cannot bear a pack.
        allowed = ('in_bedside_drawer_bottom_', 'in_bedside_drawer_toiletries_', 'wet_wipes_', 'towel_drawer_')
        self.roots = np.array([i for i in range(1, m.nbody) if m.body_rootid[i] == i
                               and m.body(i).name.startswith(allowed)
                               and inside_drawer(local(b, DRAWER, b.data.xipos[i]))], dtype=int)
        self.contents = np.isin(m.body_rootid, self.roots)
        self.ids = m.body_rootid.copy()
        self.ids[self.refill.support] = m.body(DRAWER).id
        self.storage = {}
        for i in range(m.njnt):
            n = m.joint(i).name
            if n == SLIDE or (self.allow_mirror and n == MIRROR):
                continue
            if n.startswith(('s04/vanity_drawer_', 's04/linen_cabinet_', 's04/mirror_cabinet_',
                             's04/wc_unit_door_', 's04/side_cabinet_door_', 'wardrobe_white_RevoluteJoint_',
                             'desk_PrismaticJoint_', 'desk_RevoluteJoint_', 'shoe_bench_PrismaticJoint',
                             'cube_cabinet_RevoluteJoint_', 'bedside_table_joint_supportTable_', TOP)):
                self.storage[n] = (int(m.jnt_qposadr[i]), .005 if m.jnt_type[i] == 2 else .02)
        self.state['storage'] = {k: float(b.data.qpos[j]) for k, (j, _) in self.storage.items()}
        self.catches = [k for k, v in b.sim.behaviors.items() if (k.startswith('s04/catch_') or k == 'bedside_drawer_top')
                        and v.s.get('latched') and not (self.allow_mirror and k == 's04/catch_mirror_cabinet_door')]

    def filed(self, b):
        body = b.data.body(REFILL)
        vertices = self.shape @ body.xmat.reshape(3, 3).T + body.xpos
        if not inside_drawer(local(b, DRAWER, vertices)) or np.linalg.norm(body.cvel[3:]) >= .02:
            return False
        # A pack may be supported by the opening drawer contents only if the drawer supports them too.
        r = self.refill
        support = r.support | self.contents
        if not (.75 < load(b, r.cargo, support) / r.weight < 1.25
                and abs(load(b, r.cargo, ~(r.cargo | support))) < .07 * r.weight):
            return False
        if contact(b, r.cargo, self.boundary.robot) or b.robot.holds(REFILL):
            return False
        if r.supported(b):
            return True
        if contact(b, self.contents, self.boundary.robot):
            return False
        # Follow signed, upward-bearing edges through the contents to the
        # drawer. A separate item on its floor does not validate this pack.
        tab = contacts.table(b.model, b.data)
        a, c = tab.body.T
        relevant = r.cargo | support
        rows = np.flatnonzero(tab.active & (a >= 0) & (c >= 0) & relevant[a] & relevant[c] & (self.ids[a] != self.ids[c]))
        forces = {}
        for row in rows:
            i, j = self.ids[tab.body[row]]
            force = float(tab.frame[row, 2::3] @ tab.force(row)[:3])
            if j < i:
                i, j, force = j, i, -force
            forces[i, j] = forces.get((i, j), 0.) + force
        rooted = {b.model.body(DRAWER).id}
        current = {i for i in self.roots if inside_drawer(local(b, DRAWER, b.data.xipos[i]))}
        while current:
            added = {j if f > 0 else i for (i, j), f in forces.items()
                     if abs(f) > 1.e-5 and (i if f > 0 else j) in rooted} & current
            if not added:
                break
            rooted |= added
            current -= added
        bearing = np.isin(self.ids, list(rooted))
        return bool(.75 < load(b, r.cargo, bearing) / r.weight < 1.25
                    and abs(load(b, r.cargo, ~(bearing | r.cargo))) < .07 * r.weight)

    def drawer(self, b):
        self.veto(any(abs(b.data.qpos[j] - self.state['storage'][k]) > tol for k, (j, tol) in self.storage.items())
                  or any(not b.sim.behaviors[k].s['latched'] for k in self.catches))
        if joint(b, SLIDE) > .005:
            self.state['opened'] = True
        r = self.readings
        r['filed'] = bool(self.state.get('opened') and self.filed(b))
        r['drawer'] = bool(abs(joint(b, SLIDE)) < .005 and b.sim.behaviors['bedside_drawer_bottom'].s['latched'])
        if r['filed'] and not r['drawer']:
            self.state['loaded_open'] = True
        return self.lamp.check(self, b) and r['filed'] and r['drawer'] and self.state.get('loaded_open', False)


class Nightstand(Bedside):
    cargo = (REFILL, TUBE)
    allow_mirror = True

    def __init__(self, b, setup):
        super().__init__(b, setup)
        # The sealed tube has a single rigid body; it has no independent cap actuator or loose lid.
        self.tube = Bearing(b, TUBE, mask(b.model, TABLE))

    def check(self, b):
        d = b.data
        ready = self.drawer(b)
        if abs(joint(b, MIRROR)) >= .02:
            self.state['mirror_opened'] = True
        landed = contact(b, self.tube.cargo, self.tube.support)
        landing = landed and not self.state.get('on_table')
        self.veto(before(self.state, 'filed_before', self.readings['filed'], landing)
                  or (landing and not self.readings['filed']))
        self.state['on_table'] = landed
        near = np.linalg.norm((d.body(LAMP).xipos - d.body(TUBE).xipos)[:2]) < .30
        closed = abs(joint(b, MIRROR)) < .02 and b.sim.behaviors['s04/catch_mirror_cabinet_door'].s['latched']
        return (ready and self.state.get('mirror_opened') and near and closed and upright(b, TUBE) > .93
                and self.tube.supported(b))


def begin(b, setup):
    return Nightstand(b, setup)
