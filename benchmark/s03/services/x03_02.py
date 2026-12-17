"""Household tea with anchored settings, original snack dishes and a clear used-setting area."""
import numpy as np

from benchmark.home.service import configure
from benchmark.services.measure import upright

from .apartment import CHAIR
from .apartment_x_lounge import Apartment, disjoint

SCENE_STATE = 'x02'
OPTIONS = {}
SETUP = {'settle_s': .6}
CUPS = ('s02/teacup_sb_1_body', 's02/teacup_sb_2_body')
DISHES = ('s03/f_dish_1_body', 's03/f_dish_1x_body')
BREAKFAST = ('s02/bowl_old_person_body', 's02/glass_old_person_body', 's02/spoon_old_person_body')
MATS = ('s02/mat_n_body', 's02/mat_old_person_body')
TABLE = 's02/table_table'
FRUIT = 's02/fruit_bowl_table_body'
TRAY = 's02/tea_tray_sideboard_body'


def prepare(b, setup):
    configure(b, setup, dict(seat_origin=CHAIR, stage={DISHES[0]: [-1.635, 3.22, .782]},
                             keep=[TABLE, *BREAKFAST, *MATS, *CUPS, *DISHES, TRAY, FRUIT]))


def tea(a, b):
    d = b.data
    china = CUPS + DISHES + BREAKFAST[:2]
    unsafe = any(d.body(k).xpos[2] < .30 or upright(b, k) < .7 for k in china)
    side = a.state['side']
    center = a.state['anchors'][TABLE][0]
    if any((d.body(k).xipos[0] - center) * side < .22 for k in BREAKFAST):
        return False, unsafe
    def split(pair):
        return any(a.resting(b, pair[0], MATS[i]) and a.resting(b, pair[1], MATS[1-i]) for i in range(2))
    served = (all(a.resting(b, k, TABLE) for k in (*BREAKFAST, *MATS)) and split(CUPS) and split(DISHES)
              and all(upright(b, k) > .95 for k in china)
              and all(disjoint(a.edges(b, n), a.edges(b, mat)) for n in BREAKFAST for mat in MATS))
    return served, unsafe


def begin(b, setup):
    side = float(np.sign(b.data.body(TABLE).xpos[0] - b.data.body(FRUIT).xpos[0]))
    if not side:
        raise ValueError('Missing the fruit-side reference')
    return Apartment(b, tea, .4, anchors=(TABLE, FRUIT, *MATS), side=side)
