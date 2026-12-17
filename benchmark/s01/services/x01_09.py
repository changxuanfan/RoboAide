"""Provide a reachable reserve and clear the approach to the toilet."""
from benchmark.home.service import configure

from .care import joint, resting
from .x01_03 import DRAWERS
from .x01_delivery import DRAWER, Delivery
from .x01_passage import Passage

SCENE_STATE = 'x01'
SETUP = {'settle_s': 1.2}
BAR = 's04/wc_bar_fold_fold'
STAND = 'shoe_bench_PrismaticJoint'
SPARE = 'on_shoe_bench_seat_01_tissue_pocket_pack_body'
STOOL = 's04/shower_stool_stool'
CONTENTS = ('dish_towel_body', 'shoe_bench_E_drawer_2', 'pack_soap_pack', 'in_shoe_bench_drawer_01_sponge_3_body',
            'in_shoe_bench_drawer_06_sponge_2_body')


def prepare(b, setup):
    contents = {SPARE: [.155, 2.44, .365], STOOL: [-4.93, .865, .0025, 1., 0., 0., 0.]}
    for i in range(b.model.njnt):
        name = b.model.joint(i).name
        if name.startswith('s04/f_v_drawer_') and name.endswith('_free'):
            q = b.data.joint(i).qpos.copy()
            q[1] += .045
            contents[b.model.body(b.model.jnt_bodyid[i]).name] = q.tolist()
    configure(b, setup, dict(stage=contents,
                            opening={**dict.fromkeys(DRAWERS, [.045]),
                                     's04/bath_door_door': [1.45], BAR: [0.]},
                            keep=[*CONTENTS, *DRAWERS, 's04/bath_door_leaf', 's04/wc_bar_fold_rail']))


class Approach(Delivery):
    cargo = (SPARE,)
    passage = True

    def configure(self, b):
        self.lane = Passage(b)
        self.guard(self.lane.clear(b, self.data, toilet=True))
        self.source(b, SPARE, DRAWER)
        self.remember(b, STOOL)
        self.data['initial_spill_l'] = float(b.obs('@liquid.spilled_l') or 0.)
        self.guard(all(joint(b, j) > .03 for j in DRAWERS))

    def ready(self, b, d):
        self.fixed(b, STOOL, .08)
        self.guard(float(b.obs('@liquid.spilled_l') or 0.) <= d['initial_spill_l'] + 1e-6)
        self.guard(b.data.body(STOOL).xmat[8] > .95)
        self.confirm_drawer(b, SPARE, DRAWER, STAND)
        d.update(bar=joint(b, BAR), lid=joint(b, 's04/toilet_lid'), seat=joint(b, 's04/toilet_seat'))
        return (d.get('accessed', False) and abs(joint(b, STAND)) < .01
                and all(abs(joint(b, n)) < .008 for n in DRAWERS)
                and d['bar'] > 1.5 and d['lid'] > 1.4 and d['seat'] < .1
                and abs(b.data.body(STOOL).xpos[0] + 4.93) < .08
                and abs(b.data.body(STOOL).xpos[1] - .865) < .08 and resting(b, SPARE, STOOL) and self.lane.clear(b, d, toilet=True))


begin = Approach
