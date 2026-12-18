from .care import place
from .comfort import INITIAL as INITIAL
from .comfort import OPTIONS as OPTIONS
from .trolley import SETUP as SETUP

SCENE_STATE = 'wheelchair'


def prepare(b, setup):
    from benchmark.s01.setups import OverbedTable
    OverbedTable.put_breakfast_on_cabinet(b)
    place(b, 'egg', [.195, -2.4, .774])
    place(b, 'bread_roll', [.474, -2.406, .773])
