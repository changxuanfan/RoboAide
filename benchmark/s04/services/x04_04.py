from benchmark.home.service import configure

from .x04_guard import LAUNDRY, ORIGINAL

SCENE_STATE = 'x04'
SETUP = {'settle_s': .7}
DRYER = 'hair_dryer_body'
STOOL = 's04/shower_stool_stool'
TOWEL = 's04/f_ledge_s_7_body'
BASKET = 'storage_basket_basket'
FABRICS = ('towel_crumpled_body', 'towel_crumpled2_body', 'in_laundry_basket_00_towel_crumpled_3_body')


def prepare(b, setup):
    configure(b, setup, dict(stage={STOOL: [-3.035, .825, .0006], DRYER: [-3.09, .979, .4162],
                                    TOWEL: [-1.637, .212, .115]}, keep=[BASKET, *FABRICS, LAUNDRY, ORIGINAL]))
