from benchmark.home.service import configure

from .storage import lay
from .x04_guard import LAUNDRY, ORIGINAL

SCENE_STATE = 'x04'
SETUP = {'settle_s': .7}
STOOL = 's04/shower_stool_stool'
DISH = 'on_shoe_bench_soap_dish_body'
MUG = 'on_shoe_bench_tooth_mug_body'
DIRTY = 's04/f_ledge_s_7_body'
DRY = 's04/f_ledge_s_1_body'


def prepare(b, setup):
    configure(b, setup, dict(stage={STOOL: [-3.035, .825, .0006]}, keep=[DISH, MUG, DIRTY, DRY, LAUNDRY, ORIGINAL]))
    lay(b, {DIRTY: (-3.035, .8, .451), DRY: (-2.62, .112, .84)})
