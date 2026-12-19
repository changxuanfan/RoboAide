from functools import partial

import mujoco
import numpy as np

from benchmark.home.openings import configure

PENDANT="s03/alarm_pendant_pendant"
LIVE=("s03/reading_lamp_body","s03/side_lamp_lamp",PENDANT)
SET={9:{}}
KEEP={9:LIVE}


def prepare(n,b,setup):
    m,d=b.model,b.data
    mujoco.mj_forward(m,d)
    staged={}
    for name,xyz in SET[n].items():
        key=m.body_jntadr[m.body(name).id]
        staged[name]=(d.joint(key).qpos[:3]+np.array(xyz)-d.body(name).xipos).tolist()
    configure(b,setup,dict(stage=staged,keep=KEEP[n],opening=OPEN.get(n,{})))


def visit(n):
    return partial(prepare, n)


OPEN={}
TABLE="s02/table_table"
MAT="s02/mat_n_body"
LOUNGE="s03/coffee_table_table"
LENS="s03/f_magnifier_1_body"
OATS="s02/pack_oats_pack"
STIR="s02/spoon_2_body"
CUP="s02/tea_cup_nv_a01_body"
GLASSES="s03/f_glasses_case_0_body"
HEARING="s03/ctable_hearing_case_base"
CUPS=[CUP]+["s02/tea_cup_nv_a01_"+i+"_body" for i in "234"]
SPOONS=[STIR,"s02/spoon_3_body","s02/spoon_4_body","s02/spoon_body"]
TEA={CUPS[0]:(-1.993,6.064,.834),CUPS[1]:(-1.651,6.064,.834),
     SPOONS[0]:(-1.95,5.944,.795),SPOONS[1]:(-1.679,5.944,.795)}


SET.update({2:{OATS:(-1.88,5.765,.846),CUP:(-1.52,5.782,.823),STIR:(-1.889,5.626,.787)},
            5:{**TEA,GLASSES:(-1.872,5.718,.793),HEARING:(-1.517,5.821,.793)}})


KEEP.update({2:[LENS,MAT],5:[PENDANT,MAT]})
DESKBOOK="s03/f_book_0_body"
NOVEL="s03/reading_book_body"
MODE="s03/living_fan_heater_mode"
FLOORHEAT="s03/living_fan_heater_base"
DISHES=["s03/f_dish_1x_body","s03/f_dish_1_body"]
APPLES=["s03/f_apple_0_body","s03/f_apple_0x_body"]
OPEN[7]={MODE:2.617}
SET[7]={DESKBOOK:(-1.992,6.064,.873),NOVEL:(-1.66,6.064,.890),
        APPLES[0]:(2.142,4.35,.44),APPLES[1]:(2.84,4.385,.445)}


KEEP[7]=[*LIVE[:2],FLOORHEAT,LOUNGE,*DISHES]
ORANGE="s03/ct_tangerine_body"
PERSIMMON="s03/ct_persimmon_body"
BISCUIT="s02/cracker_body"
CAKE="s02/mooncake_om_001_body"
PLATES=["s02/plate_small_nv_b01_"+k+"_body" for k in "65432"]+["s02/plate_small_nv_b01_body"]
BUFFET={PLATES[0]:(-2.,6.04,.789),PLATES[1]:(-1.65,6.04,.789)}
SET[1]={**BUFFET,APPLES[0]:(-1.88,5.748,.829),APPLES[1]:(-1.507,5.75,.828),
        ORANGE:(2.551,4.331,.472),PERSIMMON:(2.042,4.35,.483),
        CAKE:(-1.468,5.611,.799),BISCUIT:(-1.94,5.652,.782),CUP:(-1.517,5.482,.825)}


KEEP[1]=[MAT,*DISHES,LOUNGE]
HONEY="s02/honey_jar_honey_glass"
CAB="s02/display_cab_door_"
COFFEE_TRAY="s03/ct_tray_wood_body"
POT="s03/teapot_body"
LID="s03/teapot_lid"
TCUPS=("s03/ct_cup_a_body","s03/ct_cup_b_body")
OPEN[3]={CAB+"l":1.34,CAB+"r":1.34}
SET[3]={HONEY:(-1.274,3.07,1.438),OATS:(-1.873,3.07,1.449)}
KEEP[3]=[MAT,LENS,DESKBOOK,NOVEL,CAB+"l",CAB+"r"]
SET[4]={PLATES[0]:(-1.844,5.765,.785),PLATES[1]:(-1.46,5.756,.785),
        SPOONS[0]:(-1.89,5.606,.787),SPOONS[1]:(-1.505,5.591,.787)}


KEEP[4]=[MAT,*TCUPS,POT,LID,COFFEE_TRAY]
ROLL="s02/bread_roll_body"
BUN="s02/plain_bun_om_001_body"
DRY=("s02/bowl_drying_1_body","s02/bowl_drying_2_body")
TALL=["s02/tea_tin_body_01_obj_00","s03/bs_tea_tin_body_01_obj_00"]
LIDS=[k.replace("_body_","_lid_") for k in TALL]
ROUND=["s02/tea_tin_round_tin","s03/bs_tea_tin_round_tin"]
TROLLEY="s02/trolley_trolley"
TIN_LID="s02/tea_tin_s2_lid_01_obj_00"
from .meals import CARGO as KITCHEN_CARGO

LOADED=["s02/"+k for k in KITCHEN_CARGO]
SET[6]={DRY[0]:(-1.999,6.056,.812),DRY[1]:(-1.65,6.055,.815),
        ROLL:(-1.871,5.747,.802),BUN:(-1.49,5.749,.825),
        APPLES[0]:(2.144,4.351,.441),APPLES[1]:(2.839,4.386,.444),
        DESKBOOK:(-5.34,5.288,1.012),NOVEL:(-5.34,5.063,1.019),
        LENS:(-1.472,5.553,.777)}


KEEP[6]=[LOUNGE,*DISHES,"s03/side_lamp_lamp"]
SET[8]={TALL[0]:(-1.994,6.064,.85),TALL[1]:(-1.649,6.06,.85),
        LIDS[0]:(-1.994,6.064,.923),LIDS[1]:(-1.649,6.06,.923),
        ROUND[0]:(-1.872,5.745,.844),ROUND[1]:(-1.487,5.743,.842)}


KEEP[8]=[MAT,LOUNGE,DESKBOOK,NOVEL,LENS]
SET[10]={DESKBOOK:(-1.991,6.06,.876),LENS:(-1.67,6.065,.797)}
KEEP[10]=[MAT,TROLLEY,*LOADED,TIN_LID,*TCUPS,POT,LID,COFFEE_TRAY,LOUNGE]
