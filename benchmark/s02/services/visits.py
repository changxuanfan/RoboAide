"""Kitchen requests spanning the actual dining and sitting rooms."""
from functools import partial

import mujoco
import numpy as np

from benchmark.home.service import configure

from .kitchen import History

PENDANT="s03/alarm_pendant_pendant"
LIGHTS=["s03/reading_lamp","s03/side_lamp"]
LIVE=("s03/reading_lamp_body","s03/side_lamp_lamp",PENDANT)
TEST=[["call","s03/alarm_pendant/call_press"],["cancel","s02/s02_call_panel/panel_cancel"]]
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

def lab(b):
    worlds=b.home["worlds"]
    call=worlds["home"].behaviors['call'].s
    return dict(line=bool(call['active']),log=[v[1:]for v in call["log"]],
                reading=bool(worlds["s03"].behaviors[LIGHTS[0]].s["lit"]),
                side=bool(worlds["s03"].behaviors[LIGHTS[1]].s["lit"]))

class Visit(History):
    def __init__(self,n,b,setup):
        self.n=n
        self.state=dict(unsafe=False,since=None,complete=False)
        self.sample(b)
    def check(self,b):
        s=lab(b)
        if self.n==9:
            valid=[event for event in s["log"] if event!=["repeat",TEST[0][1]]]
            return (not s["line"] and valid==TEST and s["reading"] and s["side"]),any(
                   entry not in TEST for entry in valid)
        return finish(self,b,s)


def visit(n):
    return partial(prepare,n),partial(Visit,n)

OPEN={}
TABLE="s02/table_table"
MAT="s02/mat_n_body"
WEST="s02/west_carcass"
LOUNGE="s03/coffee_table_table"
LENS="s03/f_magnifier_1_body"
OATS="s02/pack_oats_pack"
STIR="s02/spoon_2_body"
CUP="s02/tea_cup_nv_a01_body"
GLASSES="s03/f_glasses_case_0_body"
HEARING="s03/ctable_hearing_case_base"
HERE=(-1.825,6.04)
CUPS=[CUP]+["s02/tea_cup_nv_a01_"+i+"_body" for i in "234"]
SPOONS=[STIR,"s02/spoon_3_body","s02/spoon_4_body","s02/spoon_body"]
TEA={CUPS[0]:(-1.993,6.064,.834),CUPS[1]:(-1.651,6.064,.834),
     SPOONS[0]:(-1.95,5.944,.795),SPOONS[1]:(-1.679,5.944,.795)}
SET.update({2:{OATS:(-1.88,5.765,.846),CUP:(-1.52,5.782,.823),STIR:(-1.889,5.626,.787)},
            5:{**TEA,GLASSES:(-1.872,5.718,.793),HEARING:(-1.517,5.821,.793)}})
KEEP.update({2:[LENS,MAT],5:[PENDANT,MAT]})

def finish(h,b,s):
    d=b.data
    def x(k):
        return d.body(k).xipos
    def on(k,where,up=False):
        return (not up or d.body(k).xmat[8]>.94) and h.supported(b,k,[where])
    def mat(k,up=False):
        return np.linalg.norm(x(k)[:2]-HERE)<.296 and on(k,MAT,up)
    def right(k):
        return (-1.601<x(k)[0]<-1.38 and 5.42<x(k)[1]<5.8 and on(k,TABLE)
                and d.body(k).xmat[8]>.94)
    def fruit():
        return any(i!=j and on(APPLES[i],DISHES[0]) and on(APPLES[j],DISHES[1]) for i in (0,1) for j in (0,1))
    if h.n==2:
        return (right(LENS) and mat(OATS,True) and any(mat(k) for k in SPOONS)
                and any(mat(k,True) for k in CUPS)),False
    if h.n==5:
        return (right(PENDANT) and mat(GLASSES) and mat(HEARING)
                and all(on(k,WEST,k in CUPS) and 4.55 < x(k)[1] < 5.47 for k in TEA)),bool(s["log"])
    if h.n==1:
        if not fruit() or not all(on(p,LOUNGE) for p in DISHES):
            return False,False
        plates=[p for p in PLATES if mat(p)]
        return (any(p!=q and on(PERSIMMON,p) and on(CAKE,p) and on(ORANGE,q) and on(BISCUIT,q)
                for p in plates for q in plates) and any(mat(k,True) for k in CUPS)),False
    if h.n==3:
        return (right(LENS) and all(mat(k) for k in [DESKBOOK,NOVEL])
            and all(abs(d.joint(CAB+i).qpos[0])<.02 for i in "lr")
            and all(on(k,TABLE,True) and -2.04<x(k)[0]<-1.4 and 5.54<x(k)[1]<5.88
                    for k in (HONEY,OATS))), False
    if h.n==4:
        plates=[k for k in PLATES if mat(k,True)]
        return (mat(POT,True) and on(LID,POT)
            and all(any(mat(k) and (x(k)[0]+1.825)*sign>.045 for k in SPOONS) for sign in (-1,1))
            and all(any(on(c,p,True) and (x(c)[0]-x(POT)[0])*sign>.06 for c in TCUPS for p in plates)
                    for sign in (-1,1))),False
    if h.n==7:
        heater=b.home["worlds"]["s03"].behaviors["s03/fan_heater"].s
        return (heater["level"]==0 and not heater["fan_on"] and heater["tip_switch"]
                and s["reading"] and s["side"] and all(on(k,LOUNGE) for k in [DESKBOOK,NOVEL])
                and min(x(DESKBOOK)[2],x(NOVEL)[2])>.40 and min(x(DESKBOOK)[0],x(NOVEL)[0])<2.35
                and max(x(DESKBOOK)[0],x(NOVEL)[0])>2.50 and fruit()),False
    if h.n==6:
        return (s["side"] and fruit() and all(on(p,LOUNGE) for p in DISHES)
                and all(on(k,LOUNGE,True) for k in DRY)
                and min(x(k)[0] for k in DRY)<2.35 and max(x(k)[0] for k in DRY)>2.5
                and any(on(ROLL,a) and on(BUN,c) for a,c in (DRY,DRY[::-1]))),False
    if h.n==8:
        return (all(on(k,WEST,True) and 4.55<x(k)[1]<5.47 for k in TALL)
                and all(any(on(lid,tin) for lid in LIDS) for tin in TALL)
                and all(on(k,LOUNGE,True) and x(k)[2]>.4 for k in ROUND)
                and all(mat(k) for k in [DESKBOOK,NOVEL]) and right(LENS)),False
    if h.n==10:
        return (x(TROLLEY)[0]<-2.9 and all(on(k,TROLLEY,True) for k in (*TCUPS,POT)) and on(LID,POT)
                and all(on(k,TROLLEY) for k in LOADED) and on(TIN_LID,TOP[0]) and mat(COFFEE_TRAY)
                and all(on(k,LOUNGE) and x(k)[2]>.4 for k in [DESKBOOK,LENS])),False
    raise ValueError(h.n)

DESKBOOK="s03/f_book_0_body"
NOVEL="s03/reading_book_body"
PAPER="s03/ct_paper_paper"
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
TOP=["s02/tea_tin_s2_body_01_obj_00","s02/tea_tin_round_s2_tin","s02/pack_tea_s2_pack"]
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
