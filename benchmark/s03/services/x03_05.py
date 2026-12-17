import numpy as np

from benchmark.home.service import configure
from benchmark.s04.services.geometry import collider_bounds
from benchmark.services.measure import local

from .apartment import CHAIR
from .apartment_x_lounge import Apartment
from .reading import joint, upright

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


def seated(center, base):
    # The folded sponge rests on the recessed support within the shallow dish.
    # Its center can stand proud of the lip, but its lower face must sit inside.
    return bool(np.all(np.abs(center[:2]) < [.025, .018]) and -.002 <= base < .045 and center[2] > 0.)


def unpack(a,b):
    def inside(k):
        x,y,z = b.data.body(k).xipos
        return -2.114<x<-1.048 and 2.91<y<3.20 and 1.367<z<2.13
    def sink(k):
        x,y,z = b.data.body(k).xipos
        return -4.95<x<-3.82 and y>6.31 and z<1.3
    bad = any(inside(k) for k in (DISH,BRUSH,SPONGE)) or any(sink(k) for k in PACKS)
    ok = (all(inside(k) and upright(b,k)>.9 and a.resting(b,k,BOX) for k in PACKS)
          and all(joint(b,"s02/display_cab_door_"+s)<.025 for s in 'lr')
          and upright(b,DISH)>.9 and all(sink(k) and b.data.body(k).xipos[2] > .9 and a.resting(b,k,LEDGE) for k in (DISH,BRUSH))
          and a.resting(b,SPONGE,DISH))
    bad |= (any(a.touching(b, k, LEDGE) for k in PACKS)
            or any(a.touching(b, k, BOX) for k in (DISH, BRUSH, SPONGE)))
    # Check the sponge in the dish's moving frame, not a world-axis distance alone.
    p = local(b, DISH, b.data.body(SPONGE).xipos)
    if not hasattr(a, 'sponge'):
        a.sponge = collider_bounds(b, SPONGE)[b.model.body(SPONGE).id]
    sponge = b.data.body(SPONGE)
    vertices = a.sponge @ sponge.xmat.reshape(3, 3).T + sponge.xpos
    fitted = seated(p, local(b, DISH, vertices)[:, 2].min())
    empty = all(not a.touching(b, k, 's02/peninsula_carcass') for k in (DISH, BRUSH, SPONGE))
    return bool(ok and fitted and empty), bool(bad)


def begin(b,setup):
    return Apartment(b, unpack, .45, anchors=(BOX, LEDGE, 's02/peninsula_carcass'))
