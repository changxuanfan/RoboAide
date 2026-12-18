from .care import offer, place
from .offered_start import seat

OPTIONS = {'lite': False}
SCENE_STATE = 'wheelchair'
SETUP = {'settle_s': 1.25}


def prepare(b, setup):
    from benchmark.s01.setups import OverbedTable
    OverbedTable.put_breakfast_on_cabinet(b)
    offer(b, 'wc_cupped_rx')
    seat(b, 'tangerine1', 'tangerine1_body')
    place(b, 'in_fruit_bowl_01_walnut', [1.673631, -1.723604, .8052, .267795, -.770833, .560117, -.142727])
