from benchmark.home.service import configure

from .apartment import CHAIR

SCENE_STATE = "x02"
OPTIONS = {}
SETUP = {"settle_s": .6}
D = "s02/dishwasher_door"
R = "s02/dishwasher_rack_up"
DRY = "s02/bowl_drying_1_body"
BOWLS = ("s02/dw_bowl_1_body","s02/dw_bowl_2_body")
CUPS = ("s03/ct_cup_a_body","s03/ct_cup_b_body","s02/teacup_sb_1_body")


def prepare(b,setup):
    stage = {DRY:[-5.465,6.13,.902],CUPS[1]:[-3.712,5.022,.903], CUPS[2]:[-3.71,5.203,.903]}
    for k in BOWLS:
        xyz=b.data.body(k).xpos.copy()
        xyz[0]+=.384
        stage[k]=xyz.tolist()
    configure(b,setup,dict(seat_origin=CHAIR,stage=stage,opening={D:1.55,R:.384},
                           keep=[D,R,CUPS[0],"s03/ct_tray_wood_body"]))
