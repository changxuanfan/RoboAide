from benchmark.home.service import configure

from .x01_03 import DOOR, DRAWERS

SCENE_STATE = 'x01'
SETUP = {'settle_s': .6}
TOWEL = 'dish_towel_body'
CONTENTS = ('shoe_bench_E_drawer_2', 'pack_soap_pack', 'in_shoe_bench_drawer_01_sponge_3_body',
            'in_shoe_bench_drawer_06_sponge_2_body')


BRUSH = 's04/f_v_drawer_top_5_body'
CREAM = 's04/f_mc_shelf1_w_3_body'


def prepare(b, setup):
    configure(b, setup, dict(stage={BRUSH: [-2.46, .116, .842], CREAM: [-2.61, .128, .841]},
                             opening={'s04/bath_door_door': [1.45]},
                             keep=[*CONTENTS, TOWEL, *DRAWERS, DOOR, 's04/bath_door_leaf']))
