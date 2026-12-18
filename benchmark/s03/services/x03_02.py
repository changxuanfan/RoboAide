from benchmark.home.service import configure

from .apartment import CHAIR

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
