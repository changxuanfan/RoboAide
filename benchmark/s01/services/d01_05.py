from .care import place
from .comfort import INITIAL as INITIAL
from .comfort import OPTIONS as OPTIONS
from .trolley import SETUP as SETUP

SCENE_STATE = 'lying'


def prepare(b, setup):
    from benchmark.s01.setups import OverbedTable
    OverbedTable.put_breakfast_on_cabinet(b)
    place(b, 'egg', [.195, -2.4, .774])
    # Reserve the work surface without deleting or moving props in the episode.
    place(b, 'milk_box', [.096, -2.39, .742, 1., 0., 0., 0.])
    place(b, 'bread_roll', [.439, -2.395, .742, .7071067811865476, 0., 0., .7071067811865476])
    place(b, 'newspaper1', [1.11, -1.23, .002, 1., 0., 0., 0.])


OPTIONS = dict(OPTIONS, robot_pose='aisle_north')
