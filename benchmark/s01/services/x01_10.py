from benchmark.home.service import configure

from .x01_03 import DOOR
from .x01_05 import PHONE

SCENE_STATE = 'x01'
SETUP = {'settle_s': .6}
CUP = 's04/f_v_deck_e2_0_body'


def prepare(b, setup):
    configure(b, setup, dict(stage={CUP: [-2.46, .116, .841], PHONE: [.264, 2.373, .45476]},
                            opening={DOOR: [.35], 's04/bath_door_door': [1.45]},
                            keep=[DOOR, 's04/bath_door_leaf']))
