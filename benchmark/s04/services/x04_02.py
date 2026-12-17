"""Finish a temperature check and restore both private compartments."""
import numpy as np

from benchmark.home.custody import Custody
from benchmark.home.service import configure
from benchmark.services.equipment import released
from benchmark.services.measure import joint, load, local, mask
from roboaide.physics import contacts

from .apartment_x import Seat
from .checks import Monitor
from .geometry import Bearing, bounds, collider_bounds
from .lamp_support import LampSupport
from .storage import lay
from .x04_10 import DRAWER, LAMP, MIRROR, REFILL, SLIDE, TABLE, TUBE, bedside_cluster, inside_drawer

SCENE_STATE = "x04"
SETUP = {"settle_s": .7}
THERMO = "thermometer_thermometer_01_obj_00"
STOOL = "s04/shower_stool_stool"
SMALL = "on_shoe_bench_seat_01_tissue_pocket_pack_body"


def prepare(b, setup):
    configure(b, setup, dict(stage={STOOL: [-3.035, .825, .0006], THERMO: [-3.035, .825, .476]},
                             keep=[MIRROR, TABLE, DRAWER, REFILL, LAMP, TUBE, *bedside_cluster(b)]))
    lay(b, {TUBE: (-2.518, .104, .84)})


def rooted(drawer, present, forces):
    connected = {drawer}
    while True:
        added = {j if f > 0 else i for (i, j), f in forces.items()
                 if abs(f) > 1.e-5 and (i if f > 0 else j) in connected} & present
        if added <= connected:
            return connected
        connected |= added


class AfterCheck(Monitor):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.custody = Custody(b, [REFILL, THERMO])
        self.station = Seat(b, STOOL, (MIRROR, SLIDE))
        self.outline = collider_bounds(b, THERMO)
        # Include the physical child liner only while rigidly joined to this exact drawer.
        m = b.model
        self.support = mask(m, DRAWER, subtree=True) & (m.body_weldid == m.body_weldid[m.body(DRAWER).id])
        self.state['table'] = b.data.body(TABLE).xpos.tolist()
        self.pouch = Bearing(b, REFILL, STOOL)
        self.cream = Bearing(b, TUBE, "s04/mirror_cabinet_carcass")
        self.cargo = mask(b.model, THERMO, subtree=True)
        self.weight = float(b.model.body_mass[self.cargo].sum()) * 9.81
        self.lamp = LampSupport(b)
        # As for bedside filing, register only originally enclosed articles.
        allowed = ('in_bedside_drawer_bottom_', 'in_bedside_drawer_toiletries_', 'wet_wipes_', 'towel_drawer_')
        self.roots = tuple(i for i in range(1, m.nbody) if m.body_rootid[i] == i
                           and m.body(i).name.startswith(allowed)
                           and inside_drawer(local(b, DRAWER, b.data.xipos[i])))
        self.ids = m.body_rootid.copy()
        self.ids[self.support] = m.body(DRAWER).id
        self.drawer_id = m.body(DRAWER).id
        self.contents = np.isin(self.ids, self.roots)
        self.state["protected"] = b.data.body(SMALL).xipos.tolist()

    def supported(self, b):
        m, d = b.model, b.data
        # Build only the signed, upward-bearing path connected to this drawer.
        # A new prop, a lodged object, any robot contact or a different drawer
        # cannot complete a chain. Never accept a floating object by position.
        tab = contacts.table(m, d)
        allowed = self.support | self.contents
        if any(tab.active[i] and tab.dist[i] <= 0.
               for i in tab.rows_between(self.cargo | self.contents, self.station.people.robot)):
            return False
        a, c = tab.body.T
        rows = np.flatnonzero(tab.active & (a >= 0) & (c >= 0) & allowed[a] & allowed[c]
                              & (self.ids[a] != self.ids[c]))
        forces = {}
        for row in rows:
            i, j = self.ids[tab.body[row]]
            f = float(tab.frame[row, 2::3] @ tab.force(row)[:3])
            if j < i:
                i, j, f = j, i, -f
            forces[i, j] = forces.get((i, j), 0.) + f
        present = {n for n in self.roots if inside_drawer(local(b, DRAWER, d.xipos[n]))}
        bearing = np.isin(self.ids, list(rooted(self.drawer_id, present, forces)))
        return bool(.75 < load(b, self.cargo, bearing) / self.weight < 1.25
                    and abs(load(b, self.cargo, ~(bearing | self.cargo))) < .07 * self.weight)

    def check(self, b):
        d = b.data
        self.veto(np.linalg.norm(d.body(SMALL).xipos - self.state["protected"]) > .025)
        self.station.check(self, b)
        self.veto(self.custody.violation(b, self.state))
        self.veto(np.linalg.norm(d.body(TABLE).xpos - self.state['table']) > .015)
        lamp_ok = self.lamp.check(self, b)
        x, y, z = d.body(THERMO).xipos
        rooms = b.sim.rooms
        self.readings["drawer"] = bool(-1.617 < x < -1.25 and -1.645 < y < -1.275 and .25 < z < .51
                                       and rooms["s01"].behaviors["bedside_drawer_bottom"].s["latched"]
                                       and abs(joint(b, SLIDE)) < .006 and not b.robot.holds("thermometer")
                                       and np.linalg.norm(d.body(THERMO).cvel[3:]) < .02
                                       and .75 < load(b, self.cargo, ~self.cargo) / self.weight < 1.25)
        self.readings["cabinet"] = bool(rooms["s04"].behaviors["s04/catch_mirror_cabinet_door"].s["latched"]
                                        and self.cream.supported(b) and d.body(TUBE).xipos[1] < -.30)
        lo, hi = bounds(b, self.outline)
        contained = bool(np.all(lo >= [-1.617, -1.645, .25]) and np.all(hi <= [-1.25, -1.275, .51]))
        if joint(b, SLIDE) > .005:
            self.state['opened'] = True
        # Require a stable, released placement in its own moving compartment.
        # Do not require the drawer already closed before the tissue transfer.
        body = d.body(THERMO)
        shape = self.outline[body.id] @ body.xmat.reshape(3, 3).T + body.xpos
        filed = (self.state.get('opened', False) and inside_drawer(local(b, DRAWER, shape))
                 and np.linalg.norm(body.cvel[3:]) < .02 and not b.robot.holds("thermometer")
                 and self.supported(b))
        placed = contained and filed
        if self.pouch.supported(b):
            self.veto(not self.state.get('filed', False))
        self.state['filed'] = bool(self.state.get('filed') or filed)
        return (placed and released(b) and lamp_ok and self.readings["drawer"] and self.readings["cabinet"] and self.pouch.supported(b)
                and not any(b.robot.holds(n.removesuffix("_body")) for n in (REFILL, TUBE)))


def begin(b, setup):
    return AfterCheck(b, setup)
