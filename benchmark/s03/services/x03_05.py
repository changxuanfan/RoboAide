from benchmark.home.service import configure

from .apartment import CHAIR

SCENE_STATE = "x02"
OPTIONS = {}
SETUP = {"settle_s": .6}
BOX = 's02/display_cab_carcass'
LEDGE = 's02/north_carcass'
BRUSH = 's02/brush_sink_body'
DISH = 's02/soap_dish_sink_body'
SPONGE = 's02/sponge_sink_body'
PACKS = ('s02/pack_oats_pack','s02/pack_sesame_pack')
STAGE = {
    PACKS[0]:[-1.635,3.237,.784],
    PACKS[1]:[1.949,4.536,.401],
    BRUSH:[-3.731,4.954,.898],
    DISH:[-3.628,5.193,.901],
    SPONGE:[-3.632,5.043,.902]
}


def prepare(b,setup):
    configure(b,setup,dict(seat_origin=CHAIR,stage=STAGE,keep=[BOX,LEDGE]))
