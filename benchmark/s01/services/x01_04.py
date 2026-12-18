from benchmark.home.service import configure

from .x01_03 import PASTE

SCENE_STATE = 'x01'
SETUP = {'settle_s': .6}
HAND = 's04/shower_hand_hand'
HOLDER = 's04/shower_column_holder'
SOAP = 'pack_soap_pack'
DISH = 's04/daily_rinse_dish_body'
SWITCHES = ('s04/bath_switch_rocker0',)
CONTENTS = ('shoe_bench_E_drawer_2', 'dish_towel_body', SOAP,
            'in_shoe_bench_drawer_01_sponge_3_body', 'in_shoe_bench_drawer_06_sponge_2_body')


def prepare(b, setup):
    configure(b, setup, dict(opening={**dict.fromkeys(SWITCHES, [0.]),
                                      's04/bath_door_door': [1.45]},
                             keep=[*CONTENTS, *SWITCHES, DISH, PASTE, HAND, HOLDER, 's04/bath_door_leaf']))
