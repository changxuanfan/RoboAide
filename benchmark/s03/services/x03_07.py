from benchmark.home.service import configure

from .apartment import CHAIR

SCENE_STATE = 'x02'
OPTIONS = {}
SETUP = dict(settle_s=.6)
DOORS = ('s02/north_sink_door_l', 's02/north_sink_door_r')
GLASS = 'shell_balcony_slider_door'
TAPS = ('s02/tap_lever', 's03/utility_basin_lever')
WASHER = ('s03/bal_washer_door', 's03/bal_washer_drawer')
INITIAL_JOINTS = {TAPS[0]: .75, TAPS[1]: 1.12, DOORS[0]: .74, DOORS[1]: .68,
                  WASHER[0]: .72, WASHER[1]: .12, GLASS: 1.51}


def prepare(b, setup):
    keep = [b.model.body(b.model.jnt_bodyid[b.model.joint(j).id]).name for j in INITIAL_JOINTS]
    configure(b, setup, dict(seat_origin=CHAIR, opening=INITIAL_JOINTS, keep=keep))
