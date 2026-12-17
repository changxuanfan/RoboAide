"""Get the lit washroom ready without starting the water."""
from math import dist

from benchmark.common import load_home
from benchmark.home.custody import Custody
from benchmark.home.service import configure
from benchmark.s04.services.geometry import bounds, collider_bounds
from benchmark.services.equipment import released

from .apartment_x import MAIN, Stand
from .care import joint, resting
from .x01_03 import PASTE

SCENE_STATE = 'x01'
SETUP = {'settle_s': .6}
HAND = 's04/shower_hand_hand'
HOLDER = 's04/shower_column_holder'
SOAP = 'pack_soap_pack'
DISH = 's04/daily_rinse_dish_body'
SWITCHES = ('s04/bath_switch_rocker0',)
DRAWER = 'shoe_bench_PrismaticJoint'
CONTENTS = ('shoe_bench_E_drawer_2', 'dish_towel_body', SOAP,
            'in_shoe_bench_drawer_01_sponge_3_body', 'in_shoe_bench_drawer_06_sponge_2_body')


def prepare(b, setup):
    configure(b, setup, dict(opening={**dict.fromkeys(SWITCHES, [0.]),
                                      's04/bath_door_door': [1.45]},
                             keep=[*CONTENTS, *SWITCHES, DISH, PASTE, HAND, HOLDER, 's04/bath_door_leaf']))


def dock_error(b):
    # Positions of the real dock/cradle frames for the slim hand shower and
    # the thermostatic column; retain the device's own acceptance tolerance.
    holder = b.data.body(HOLDER)
    cradle = holder.xpos + holder.xmat.reshape(3, 3) @ [.125, 0., 1.4]
    return dist(cradle, b.data.body(HAND).xpos)


class Wash(Stand):
    def start(self, b, setup):
        super().start(b, setup)
        self.remember(b, PASTE)
        self.outline = collider_bounds(b, SOAP)
        self.origin = load_home()['rooms']['s04']['origin']
        self.shower = b.sim.rooms['s04'].behaviors['s04/shower']
        self.water = self.shower.s['delivered_l']
        self.custody = Custody(b, [HAND])
        if not self.shower.s['hand_docked'] or dock_error(b) >= self.shower.p['dock_tol']:
            raise ValueError('Expected the hand shower in its holder')

    def measure(self, b):
        self.safe(b)
        self.fixed(b, PASTE, .02)
        self.guard(not self.custody.violation(b, self.data) and self.shower.s['hand_docked']
                   and dock_error(b) < self.shower.p['dock_tol'])
        devices = b.sim.rooms['s04'].behaviors
        tap, shower = devices['s04/vanity_basin'].s, self.shower.s
        self.guard(abs(joint(b, 's04/tap_lift')) < .025 and abs(joint(b, 's04/shower_column_lever')) < .025
                   and not (tap['tap_open'] or tap['flow_lps'] > 0 or shower['water_on'])
                   and shower['delivered_l'] <= self.water)
        lo, hi = bounds(b, self.outline)
        lo[:2] -= self.origin
        hi[:2] -= self.origin
        # Use the dry right-hand deck, excluding the basin cutout and overhangs.
        deck = lo[0] >= 2.645 and hi[0] <= 3.14 and lo[1] >= .02 and hi[1] <= .545
        self.guard(not (lo[2] < .83 and 1.90 < hi[0] and lo[0] < 2.645 and .02 < hi[1] and lo[1] < .545))
        return (all(devices[k].s['lit'] for k in MAIN) and abs(joint(b, DRAWER)) < .01
                and devices['s04/bath_fan'].s['running'] and joint(b, HOLDER) < -.14
                and joint(b, 's04/vanity_stopper') > .005 and deck
                and dist(b.data.body(SOAP).xipos[:2], b.data.body(DISH).xipos[:2]) < .34
                and resting(b, SOAP, ('s04/vanity_top__split0', 's04/vanity_top__split1')) and released(b))


begin = Wash
