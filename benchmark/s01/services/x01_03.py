"""Leave a safe dry washroom and gather the requested toiletry for travel."""
from math import dist

from benchmark.home.custody import Custody
from benchmark.home.service import configure
from benchmark.services.equipment import released
from benchmark.services.measure import held

from .apartment_x import DISH, MAIN, MIRROR, WALL, Stand, at
from .care import joint, resting

SCENE_STATE = 'x01'
TISSUE = 'on_shoe_bench_seat_01_tissue_pocket_pack_body'
SETUP = {'settle_s': .6}
DRAWERS = ('s04/vanity_drawer_top', 's04/vanity_drawer_bottom')
DOOR = 's04/mirror_cabinet_door'
PASTE = 's04/wash_toothpaste_body'
BENCH = 'shoe_bench_E_TONSTAD_Side_table_off_white_64x40cm_1'
PURSE = 'on_shoe_bench_seat_00_coin_purse_2_body'
LAMPS = ('s04/bath_dl_centre', 's04/bath_mirror_halo', 's04/bath_sconce_w')


def prepare(b, setup):
    contents = {TISSUE: [.264, 2.35, .451]}
    for i in range(b.model.njnt):
        name = b.model.joint(i).name
        if name.startswith('s04/f_v_drawer_') and name.endswith('_free'):
            q = b.data.joint(i).qpos.copy()
            q[1] += .045
            contents[b.model.body(b.model.jnt_bodyid[i]).name] = q.tolist()
    configure(b, setup, dict(stage=contents, opening={**dict.fromkeys(DRAWERS, [.045]), DOOR: [.35],
                                      's04/bath_door_door': [1.45]},
                             keep=[*DRAWERS, DOOR, DISH, PASTE, 's04/bath_door_leaf']))


class Departure(Stand):
    def start(self, b, setup):
        super().start(b, setup)
        self.custody = Custody(b, [PASTE])
        self.corner = at(b, TISSUE).copy()
        self.center = (.036, -.14)
        self.data['ready'] = False

    def measure(self, b):
        self.safe(b)
        self.guard(not self.custody.violation(b, self.data))
        tissue = (dist(at(b, TISSUE)[:2], self.center) < .075 and resting(b, TISSUE, BENCH))
        paste = dist(at(b, PASTE)[:2], self.corner[:2]) < .07 and resting(b, PASTE, BENCH)
        if paste and not self.data.get('landed'):
            self.guard(self.data['ready'] and tissue)
            self.data['landed'] = True
        self.data['ready'] = held(self.data, 'cleared', tissue, b.t, .04)
        bath = b.sim.rooms['s04'].behaviors
        return (tissue and paste and b.data.body(PASTE).xmat[8] > .95
                and all(not bath[k].s['lit'] for k in (*MAIN, *MIRROR)) and all(bath[k].s['lit'] for k in WALL)
                and all(joint(b, k) < .008 for k in DRAWERS) and joint(b, DOOR) < .05 and released(b))


begin = Departure
