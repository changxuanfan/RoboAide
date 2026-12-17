"""Bring the named personal things into easy reach for an evening read."""
from math import dist

from benchmark.home.service import configure

from .care import joint, resting
from .x01_03 import BENCH
from .x01_delivery import DRAWER, KEYS, STAND, Delivery, keypad_idle, touching

SCENE_STATE = 'x01'
SETUP = {'settle_s': 1.2}
PHONE = 'keypad_phone_phone'
CASE = 's03/f_glasses_case_0_body'
TABLE = 's03/coffee_table_table'
BOWL = 's03/ct_fruit_bowl_bowl'


def prepare(b, setup):
    configure(b, setup, dict(stage={PHONE: [.264, 2.373, .45476],
                                    CASE: [.157, 2.446, .369, .7071067811865476, 0., 0., .7071067811865475]},
                             keep=['dish_towel_body', 'shoe_bench_E_drawer_2', 'pack_soap_pack',
                                   'in_shoe_bench_drawer_01_sponge_3_body',
                                   'in_shoe_bench_drawer_06_sponge_2_body'], hinge=1.62))


class Evening(Delivery):
    cargo = (PHONE, CASE)
    protected = (TABLE, BOWL, *KEYS)

    def configure(self, b):
        self.starts_on(b, PHONE, BENCH)
        self.source(b, CASE, DRAWER)
        self.guard(abs(joint(b, STAND)) < .01)

    def ready(self, b, d):
        m = b.home['worlds']['s03'].behaviors
        self.guard(keypad_idle(b))
        self.confirm_drawer(b, CASE, DRAWER, STAND)
        d.update(face=float(b.data.body(PHONE).xmat[8]),
                 reading=m['s03/reading_lamp'].s['lit'],
                 spots=[m[f's03/downlights_living_{side}_{i}'].s['lit'] for side in 'we' for i in range(1, 5)])
        return (d.get('accessed', False) and abs(joint(b, STAND)) < .01
                and d['reading'] and not any(d['spots'])
                and dist(b.data.body(PHONE).xipos[:2], (1.977, 4.703)) < .105
                and dist(b.data.body(CASE).xipos[:2], (1.956, 4.37)) < .105
                and d['face'] > .8 and not touching(b, PHONE, CASE)
                and resting(b, PHONE, TABLE) and resting(b, CASE, TABLE))


begin = Evening
