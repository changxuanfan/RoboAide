"""Clear the bathroom turn without opening the service with a blocked threshold."""
import numpy as np

from benchmark.home.service import configure
from benchmark.services.measure import joint, upright
from roboaide.physics import contacts

from .geometry import Bearing, bodies, bounds, collider_bounds
from .x04_guard import DOOR, Protected, before, contact, floor_contact

SCENE_STATE = 'x04'
SETUP = {'settle_s': .7}
STOOL = 's04/shower_stool_stool'
SHOES = ['cloth_shoe_' + side + '_body' for side in ('left', 'right')]
SLIP = ['slipper_' + side + '_body' for side in ('left', 'right')]
START = {STOOL: [-2.65, 1.17, .0006], SHOES[0]: [-.84, 1.47, .001], SHOES[1]: [-.70, 1.47, .001],
         SLIP[0]: [-.43, .90, .001], SLIP[1]: [-.20, .96, .001]}


GROCERIES = ('shopping_bag_body', 'in_shopping_bag_00_drink_box_1_body',
             'in_shopping_bag_01_bread_brioche_body', 'in_shopping_bag_02_apple_green_body')


def beside_stool():
    # Keep the loaded floor arrangement from the real bedroom wheelchair
    # opening. The default HOME unload puts this group at the vacated seat,
    # inside the very turn the resident is asking us to reopen.
    from benchmark.s01 import room
    floor = room.settled('wheelchair')
    return {n: list(floor[n + '_free'][1]) for n in GROCERIES}


def prepare(b, setup):
    joints = ['switch_door_rocker1', 'switch_door_rocker0', 'switch_bath_rocker0',
              's04/bath_switch_rocker0', 's04/mirror_switch_rocker0', 'bed_head_light_rocker']
    configure(b, setup, dict(stage={**START, **beside_stool()}, keep=joints, opening={joints[0]: 0.}))


def intrudes(lo, hi, a, c):
    return bool(np.all(lo[:2] < c) and np.all(hi[:2] > a))


class Route(Protected):
    anchors = GROCERIES

    def __init__(self, b, setup):
        super().__init__(b, setup)
        face = bodies(b.model, 'shoe_bench_E_TONSTAD_')
        self.bench = {n: Bearing(b, n, face) for n in SHOES}
        self.bases = {n: Bearing(b, n, self.floor) for n in START}
        self.boxes = {n: collider_bounds(b, n) for n in START}

    def clear(self, b):
        for hull in self.boxes.values():
            lo, hi = bounds(b, hull)
            # Include the turns into and out of the connecting strip, not just the door centre.
            if (intrudes(lo, hi, [-2.96, .91], [-2.33, 1.98]) or intrudes(lo, hi, [-2.93, 1.66], [-.48, 2.34])
                    or intrudes(lo, hi, [-.63, .34], [-.22, 1.92])):
                return False
        return joint(b, DOOR) > 1.45

    def check(self, b):
        def lit(name):
            return bool(b.sim.rooms['s04' if name.startswith('s04/') else 's01'].behaviors[name].s['lit'])

        entry = lit('ceiling_entry')
        bright = lit('ceiling_main'), lit('s04/bath_main'), lit('s04/bath_mirror_halo')
        self.readings['entry'] = entry
        self.readings['bright'] = list(bright)
        early = before(self.state, 'lit_before', entry, not all(bright))
        self.veto(not lit('bed_head_light') or not lit('s04/bath_path_glow') or early or (not entry and not all(bright)))

        def placed(n, x0, x1, y0, y1):
            x, y, _ = b.data.body(n).xipos
            return (x0 < x < x1 and y0 < y < y1 and not b.robot.holds(n.removesuffix('_body'))
                    and floor_contact(contacts.table(b.model, b.data), self.bases[n].cargo, self.floor)
                    and self.bases[n].supported(b))

        def at_bench(n):
            return (placed(n, -.08, .55, 1.87, 2.38)
                    or (b.data.body(n).xipos[2] > .44 and self.bench[n].supported(b)))

        x, y, _ = b.data.body(STOOL).xipos
        shoes = all(at_bench(n) and not contact(b, self.bases[n].cargo, self.boundary.robot) for n in SHOES)
        parked = -1.28 < x < -.68 and 1.35 < y < 1.56 and contact(b, self.bases[STOOL].cargo, self.floor)
        self.veto(before(self.state, 'shoes_ready', shoes, parked))
        self.readings.update(shoes=shoes, parked=bool(parked), clear=bool(self.clear(b)))
        return (entry and not any(bright) and shoes and parked and self.readings['clear']
                and upright(b, STOOL) > .97 and placed(STOOL, -1.28, -.68, 1.35, 1.56)
                and all(placed(n, -.68, .06, .05, .23) for n in SLIP)
                and np.linalg.norm(b.data.body(SLIP[0]).xipos - b.data.body(SLIP[1]).xipos) < .38)


def begin(b, setup):
    return Route(b, setup)
