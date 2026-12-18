from benchmark.home.service import configure

from .apartment import CHAIR

SCENE_STATE = "x02"
OPTIONS = {}
SETUP = {"settle_s": .6}
K = "s02/sideboard_drawer_1"
H = "s03/console_drawer"
SPARE = "s03/key_tagged_door_spare_key"
FORK = "s02/fork_nv_a012_body"
SPOON = "s02/spoon_2_body"
Q = 2**-.5
STAGE = {SPARE:[-2.068,3.18,.622,Q,Q,0,0],
         FORK:[-3.706,5.005,.902,Q,0,0,Q],SPOON:[-3.591,5.03,.902,Q,0,0,Q]}


def prepare(b,setup):
    configure(b,setup,dict(seat_origin=CHAIR,stage=STAGE,keep=[K,H]))
