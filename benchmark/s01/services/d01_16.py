from benchmark.s01.setups import OverbedTable

from .care import place
from .comfort import INITIAL as INITIAL
from .comfort import OPTIONS as OPTIONS

SCENE_STATE = 'wheelchair'
SETUP = {'settle_s': .9}
REELS = ('in_wardrobe_basket_04_thread_spool_1', 'in_wardrobe_basket_01_thread_spool_2',
         'in_wardrobe_basket_00_thread_spool_3')


def prepare(b, setup):
    OverbedTable.put_breakfast_on_cabinet(b)
    place(b, 'egg', [.195, -2.4, .774])
    place(b, 'bread_roll', [.474, -2.406, .773])
    for key, x, y, z in zip(REELS, (.226, 1.13, 1.13), (-2.178, -1.34, -1.51), (.741, 0., 0.)):
        place(b, key, [x, y, z + .08, 1., 0., 0., 0.])
        lo, _ = b.aabb(key)
        place(b, key, [x, y, 2 * z + .0806 - float(lo[2])])


OPTIONS = dict(OPTIONS, robot_pose='aisle_north')
