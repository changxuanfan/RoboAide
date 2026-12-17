"""Native kitchen openings and released outcomes for longer requests."""
import numpy as np

from .kitchen import place

CHAIR = "wheelchair_frame_r"
TABLE = ("table_table", "mat_n_body", "mat_old_person_body")
SPOONS = ("spoon_body", "spoon_2_body", "spoon_3_body", "spoon_4_body", "spoon_old_person_body")
CUPS = tuple("tea_cup_nv_a01" + k + "_body" for k in ("", "_2", "_3", "_4"))
NORTH = "north_carcass"
POT = "rc_pot_pot"
TEA = "tea_tray_sideboard_body"
JAM = "hawthorn_jam_jar_jar"
LEAF = "display_cab_door_"
SINK = "north_sink_door_"
GLASS = {LEAF+"l": .68, LEAF+"r": .44}
BELOW = {SINK+"l": .96, SINK+"r": .78}
COLD = {"fridge_door_l": .57, "fridge_door_r": .45}
ROLL = "bread_roll_body"
DUMPLING = "open_dumpling_om_001_body"
BOWL = "bowl_rice_body"
CUP_START = (4.095, 2.905, .823)
SPOON_START = (3.810, 2.818, .780)
CUP_PAIR = {CUPS[0]: (4.095, 2.905, .823), CUPS[1]: (3.814, 2.865, .823)}
FAR = (3.88, 3.152)
SINK_TOOLS = ("sponge_sink_body", "brush_sink_body")

# Assembly quantities are set only before settling. Each opening has a single resident.
OPEN = {
    2: {}, 3: BELOW, 6: COLD, 7: {}, 11: {},
    16: {"oven_door":1.45, **GLASS}, 21: GLASS,
    26: {"tap_lever":.55, SINK+"l":.96},
}
STAGE = {
    2: {ROLL:(3.62, 2.525, .788), CUPS[0]:CUP_START, SPOONS[1]:SPOON_START},
    3: {POT:(1.32,3.69,.725)},
    6: {**CUP_PAIR},
    7: {POT:(2.444,3.11,.945)},
    11: {**CUP_PAIR, DUMPLING:(3.990,2.451,.833), BOWL:(3.765,2.636,.792), SPOONS[1]:(3.63,3.027,.78)},
    16: {}, 21:CUP_PAIR, 26:{},
}


def arrange(n,b,setup):
    for j,value in OPEN[n].items():
        b.data.joint(j).qpos[0]=value
    move_contents(b,n)
    for name,p in STAGE[n].items():
        place(b,name,p)
    if n==14:
        for name in SLICES:
            b.data.joint(name+"_free").qpos[:] = (2.29, 2.54, .922, 1.,0.,0.,0.)
    if n==20:
        b.sim.behaviors["tea_press_upper"].set_initial_liquid(.04,22.)
    if n==7:
        for k in ("airpot_pump_base","stopper_airpot_stopper"):
            place(b,k,b.data.body(k).xipos.copy()-[.19,0.,0.])
        b.sim.behaviors["airpot"].set_initial_liquid(2.4,22.)


def endpoint(h,b):
    n=h.n
    d=b.data
    def xyz(name):
        return d.body(name).xipos
    def dev(name):
        return b.sim.behaviors[name].s
    def j(name):
        return d.joint(name).qpos[0]
    def rests(name, supports, area=None, upright=False):
        x,y,z=xyz(name)
        if area:
            a,c,e,f=area
            if not (a<x<c and e<y<f):
                return False
        if upright and d.body(name).xmat[8]<.96:
            return False
        return h.supported(b,name,[k for k in supports if k!="mat_old_person_body" or n!=11])
    def guest(name):
        return rests(name,['mat_n_body'],(3.61,4.14,3.00,3.29),name in CUPS)
    def closed(prefix,side):
        return abs(j(prefix+side))<.02 and dev(prefix+side+"_catch")["latched"]
    def cupboard():
        return closed(LEAF,"l") and closed(LEAF,"r")
    def pair():
        here=[xyz(k) for k in CUPS if guest(k)]
        return any(np.linalg.norm(a[:2]-z[:2])>.14 for a in here for z in here)
    if n==2:
        jam=dev("hawthorn_jam_jar_seal")
        return (jam["loosened"] and dev("hawthorn_jam_jar")["engaged"] and d.body(JAM).xmat[8]>.97
                and rests(ROLL,["bowl_old_person_body"]) and any(guest(k) for k in CUPS)
                and any(guest(k) for k in SPOONS)), not dev("hawthorn_jam_jar")["engaged"]
    if n==3:
        return (abs(dev("rc_pot")["volume_l"]-.30)<.040 and not dev("tap")["flowing"]
                and rests(POT,["west_carcass"],(.13,.53,1.98,2.48),True)
                and closed(SINK,"l") and closed(SINK,"r")), b.sim.fields["liquid"].s["spilled_l"]>.002
    if n==6:
        return (dev("fridge")["sealed"] and all(abs(j(k)) < .02 for k in OPEN[n]) and all(rests(k, ["fridge_drawer_1"]) for k in [DUMPLING,RICE])), False
    if n==7:
        a=dev("airpot_pump")
        return (a["locked"] and a["sealed"] and a["press_count"]==1 and a["caught_l"]>.068
                and .068<=dev("rc_pot")["volume_l"]<=.072 and dev("rc_pot")["temp_c"]<30
                and rests(POT,["west_carcass"],(.13,.53,1.98,2.48),True)), a["missed_l"]>.001
    if n==11:
        return (pair() and rests(DUMPLING,[BOWL]) and rests(BOWL,["table_table"],(3.5,3.85,2.41,2.84),True)
                and any(guest(k) for k in SPOONS if k!="spoon_old_person_body")), False
    if n==16:
        return (j("microwave_door")>.88 and abs(j("oven_door"))<.02 and cupboard(),
                dev("microwave")["energy_j"]>0 or dev("oven")["mode"]!="off")
    if n==21:
        return cupboard() and pair(), False
    if n==26:
        return (not dev("tap")["flowing"] and closed(SINK,"l")
                and rests(SINK_TOOLS[0],[NORTH],(.60,1.025,3.38,3.99))
                and rests(SINK_TOOLS[1],[NORTH],(2.31,2.65,3.38,3.99))),False
    if n==4:
        return (rests(TREAT,["bowl_old_person_body"]) and any(guest(p) and rests(ROLL,[p]) for p in PLATES)
                and any(guest(k) for k in CUPS) and any(rests(k,TABLE,(3.48,4.3,2.38,2.78),True) for k in CUPS)),False
    if n==12:
        return any(xyz(left)[0]<xyz(right)[0] and guest(left) and guest(right)
                   and rests(RED,[left]) and rests(CRACKER,[left])
                   and rests(SUN,[right]) and rests(CAKE,[right]) for left in PLATES for right in PLATES),False
    if n==19:
        return (xyz(TROLLEY)[0]<2.80 and xyz(TROLLEY)[1]<1.84 and closed(SINK,"l") and closed(SINK,"r")
                and abs(j("oven_door"))<.02 and all(rests(k,[TROLLEY]) for k in CARGO)
                and rests(TIN_LID,["tea_tin_s2_body_01_obj_00"])),(dev("oven")["mode"]!="off"
                or np.linalg.norm(xyz(CHAIR) - h.state["chair"])>.012
                or any(j("wheelchair_brake_"+i)<.88 for i in "lr"))
    if n==22:
        return (rests(GARLIC,["board_west_body"]) and rests(PRESS,["west_carcass"],(.12,.58,1.,1.9))
                and abs(j("west_drawer_a2"))<.024 and abs(j("west_drawer_b1"))<.024),False
    if n==24:
        return (pair() and all(any(guest(k) and (xyz(k)[0]-3.875)*sign>.035 for k in names)
                  for sign in (1,-1) for names in [CUPS,SPOONS])),any(
                  np.linalg.norm(xyz(k)-p)>.035 for k,p in h.state["setting"].items())
    def work(k):
        return rests(k,["west_carcass"],(.1,.58,1.65,2.57))
    if n==8:
        return (dev("rice_cooker")["pot_seated"] and dev("rice_cooker")["lid_closed"]
                and .26<=dev("rc_pot")["volume_l"]<=.34 and not dev("tap")["flowing"]
                and dev("rice_cooker_lid_latch")["latched"] and d.body(POT).xmat[8]>.98
                and work(PADDLE) and work(BOWL) and d.body(BOWL).xmat[8]>.96
                and any(xyz(PADDLE)[1]<xyz(k)[1]<xyz(BOWL)[1] and work(k) for k in SPOONS)),(
                b.sim.fields["liquid"].s["spilled_l"]>.002 or dev("rice_cooker")["mode"]!="off")
    if n==14:
        if dev("boiled_egg_peeled")["piece_count"]!=7 or abs(j("egg_slicer_wire_frame"))>.05:
            return False,False
        valid=[p for p in PLATES if guest(p)]
        from .kitchen import vertical
        # A thin slice may rest on another slice. Check the full portion against
        # the named plate, accounting for the vertical load of the stack.
        def burden(plate):
            portion=[x for x in SLICES if np.linalg.norm(xyz(x)[:2]-xyz(plate)[:2])<.090
                     and -.007<xyz(x)[2]-xyz(plate)[2]<.102]
            mass=sum(float(b.model.body(x).mass[0]) for x in portion)
            force=sum(vertical(b,x,[plate]) for x in portion)
            return len(portion) if force>=.93*mass*9.81 and all(
                h.supported(b,x,[plate]+[k for k in portion if k!=x]) for x in portion) else 0
        load={p:burden(p) for p in valid}
        return (dev("egg_slicer")["cut_count"]==1 and all(abs(j(k))<.02 for k in OPEN[n])
                and any(load[p]==4 and load[q]==3 and xyz(p)[0]<xyz(q)[0] for p in valid for q in valid)
                and all(any(guest(k) and (xyz(k)[0]-3.875)*side>.02 for k in SPOONS) for side in (-1,1))),False
    if n==20:
        press=dev("tea_press")
        return (press["lower_ml"]>=39 and press["upper_ml"]<1 and press["seated"] and not press["valve_open"]
                and cupboard() and all(guest(k) for k in CUPS[:2]) and pair() and all(any(guest(k) and (xyz(k)[0]-3.875)*side>.02 for k in names)
                for side in (-1,1) for names in [CUPS,SPOONS])),press["missed_ml"]>1
    if n==25:
        return (all(abs(j(k))<.02 for k in OPEN[n]) and dev("fridge")["freezer_sealed"]
                and all(rests(k,["fridge_drawer_1"]) for k in (DUMPLING,RICE))),False
    if n==9:
        return (not dev("kettle")["closed"] and dev("kettle")["on_base"]
            and any(work(p) and rests(CITRUS,[p]) for p in PLATES) and work(HONEY) and d.body(HONEY).xmat[8]>.94
            and sum(work(k) and d.body(k).xmat[8]>.96 for k in CUPS)>=2
            and any(work(k) for k in SPOONS)),(dev("kettle")["heating"] or dev("kettle")["volume_l"]<.59)
    if n==13:
        return (xyz(TROLLEY)[0]<2.8 and rests(BOWL,[TROLLEY]) and rests(ROLL,[BOWL])
            and any(rests(k,[TROLLEY]) for k in SPOONS)
            and all(work(k) for k in TINS)
            and rests(TIN_LID,[TINS[0]]) and all(rests(k,[TROLLEY]) for k in CARGO if k not in TINS)),False
    if n==17:
        return (abs(j("dishwasher_rack_up"))<.022 and abs(j("dishwasher_door"))<.03
            and all(work(k) for k in DW)
            and all(rests(k,[NORTH],(.62,1.045,3.40,3.96)) for k in (SPARE,SECOND))
            and all(rests(k,[NORTH],(2.31,2.65,3.38,3.99)) for k in SINK_TOOLS)),dev("dishwasher")["state"]!="off"
    if n==18:
        return (dev("fridge")["fridge_sealed"] and all(guest(k) and d.body(k).xmat[8]>.94 for k in (HONEY,MILK,OATS,BOWL))
                and any(guest(k) for k in SPOONS)),False
    if n==30:
        return (all(abs(j(k))<.02 for k in OPEN[n]) and dev("fridge")["sealed"]
                and rests(RICE,["fridge_drawer_1"]) and rests(DUMPLING,["fridge_drawer_3"])
                and work(BOARD_TOOL) and work(PADDLE)),False
    raise ValueError(n)

CAB = ("dishwasher_door", "oven_door")
GARLIC="garlic_board_body"
PRESS="garlic_press_steel_body"
RICE="rice_dumpling_om_001_body"
TROLLEY="trolley_trolley"
FROZEN={"fridge_drawer_1":.21,"fridge_drawer_3":.16}
PLATES=["plate_small_nv_b01_"+i+"_body" for i in ("6","5","4","3")]
SLICES=["boiled_egg_peeled_"+i for i in ("p0","p1","p2","core","p4","p5","p6")]
TREAT="bread_roll_nv_a012_body"
BUN="plain_bun_om_001_body"
CAKE="mooncake_om_001_body"
SPARE="bowl_drying_1_body"
SECOND="bowl_drying_2_body"
SUN="tangerine_body"
RED="apple_nv_a01_body"
CRACKER="cracker_body"
PORTIONS={PLATES[0]:(3.70,3.14,.789),PLATES[1]:(4.05,3.14,.789)}
CENTRE={CUPS[0]:(3.820,2.865,.825),CUPS[1]:(4.18,2.882,.825)}
OPEN.update({
    4:{},6:{**COLD,**FROZEN},12:{},19:{**BELOW,"oven_door":1.45},
    22:{"west_drawer_a2":.22,"west_drawer_b1":.23},24:{},25:{},
})
STAGE.update({
    4:{**CENTRE,ROLL:(3.62,2.56,.79), TREAT:(4.225,2.763,.79),PLATES[0]:(4.044,3.185,.787)},
    6:{},12:{**PORTIONS,RED:(3.82,2.848,.83),SUN:(4.189,2.85,.807),CRACKER:(3.715,2.748,.77),CAKE:(4.25,2.716,.792)},
    19:{},22:{GARLIC:(3.995,2.454,.845),PRESS:(.365,1.967,.951)},
    24:{CUPS[0]:CUP_START,SPOONS[1]:SPOON_START,CUPS[1]:(4.17,2.77,.823),SPOONS[2]:(3.807,2.91,.787)},
    25:{**PORTIONS,CRACKER:(3.815,2.871,.77),CAKE:(4.25,2.716,.792),CUPS[0]:(4.17,2.925,.825),CUPS[1]:(3.60,2.60,.825)}
})


def move_contents(b,n):
    """Set the loose contents consistently with their open supports before the simulation."""
    import json
    from pathlib import Path

    import mujoco
    from scipy.spatial.transform import Rotation
    d=b.data
    groups={6:{"fridge_door_l":"fridge_door_l","fridge_door_r":"fridge_door_r","fridge_drawer_1":"freezer_1"},
            22:{"west_drawer_a2":"west_a2","west_drawer_b1":"west_b1"}}
    groups[14]=groups[18]=groups[30]=dict(list(groups[6].items())[:2])
    groups[17]={"dishwasher_rack_up":"dishwasher"}
    if n not in groups:return
    rows=json.loads((Path(__file__).parents[1]/"data/layout.json").read_text())["rows"]
    before={k:(d.body(k).xpos.copy(),d.body(k).xmat.reshape(3,3).copy()) for k in groups[n]}
    mujoco.mj_forward(b.model,d)
    for body,zone in groups[n].items():
        v,r=before[body]
        rot=Rotation.from_matrix(d.body(body).xmat.reshape(3,3)@r.T)
        for row in rows:
            if not row.get("zone","").startswith(zone):continue
            for part in row.get("poses",{}):
                name=row["name"]+"_"+part
                if name in STAGE[n]:continue
                i=mujoco.mj_name2id(b.model,mujoco.mjtObj.mjOBJ_BODY,name)
                if i<0:continue
                j=b.model.body_jntadr[i]
                if j<0 or b.model.jnt_type[j]!=0:continue
                q=d.joint(j).qpos
                q[:3]=d.body(body).xpos+rot.apply(q[:3]-v)
                q[3:]=(rot*Rotation.from_quat(q[3:],scalar_first=True)).as_quat(scalar_first=True)

CARGO=("sweet_potato_nv_a01_s2_body","sweet_potato_nv_a01_2_body","garlic_bulb_s2_body","garlic_bulb_2_s2_body","garlic_bulb_3_body","storage_jar_nv_a012_s2_body","storage_jar_nv_a012_2_body","jujube_1_s2_body","jujube_1_2_s2_body","jujube_1_3_s2_body","tea_tin_s2_body_01_obj_00","tea_tin_round_s2_tin","pack_tea_s2_pack")
TIN_LID="tea_tin_s2_lid_01_obj_00"

PADDLE="rice_paddle_white_body"
OPEN.update({8:{},14:{"egg_slicer_wire_frame":1.6,**COLD},20:{LEAF+"l":1.34,LEAF+"r":1.34},25:{"fridge_drawer_1":.403,"fridge_drawer_3":.12}})
STAGE.update({8:{**STAGE[3],PADDLE:(.825,3.66,.946),SPOONS[1]:(.832,3.848,.925)},
              14:{**PORTIONS,SPOONS[1]:SPOON_START,SPOONS[2]:(4.17,2.88,.785)},
              20:{**STAGE[24],CUPS[0]:(4.426,.17,1.438),CUPS[1]:(3.827,.17,1.438)},25:{DUMPLING:(2.31,2.082,.94),RICE:(2.44,2.082,.963)}})

CITRUS="lemon_om_001_body"
HONEY="honey_jar_honey_glass"
OATS="pack_oats_pack"
MILK="pack_milk_pack"
DW=("dw_bowl_1_body","dw_bowl_2_body")
TINS=CARGO[-3:]
BOARD_TOOL="garlic_press_steel_body"
OPEN.update({9:{},13:{},17:{"dishwasher_door":1.55,"dishwasher_rack_up":.392},18:COLD,
             30:{**COLD,"fridge_drawer_1":.404,"fridge_drawer_3":.41}})
STAGE.update({9:{CITRUS:(.876,3.55,.94),HONEY:(.846,3.804,.97),
                 CUPS[0]:(.76,3.51,.96),CUPS[1]:(.72,3.815,.96),SPOONS[1]:(.754,3.676,.92),PLATES[0]:(3.811,2.842,.794)},
              13:{SPOONS[1]:(2.414,2.052,.92)},17:{SINK_TOOLS[0]:(.784,3.763,.938), SINK_TOOLS[1]:(.79,3.553,.962)},18:{HONEY:(4.201,2.506,.832),OATS:(3.849,2.907,.858),
              MILK:(4.195,2.836,.83),BOWL:(4.209,2.676,.806),SPOONS[1]:(3.855,2.776,.796)},
              30:{**STAGE[25],PADDLE:(.82,3.66,.933),BOARD_TOOL:(.814,3.847,.948)}})
