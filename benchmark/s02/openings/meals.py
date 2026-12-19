from .kitchen import place

SPOONS = ("spoon_body", "spoon_2_body", "spoon_3_body", "spoon_4_body", "spoon_old_person_body")
CUPS = tuple("tea_cup_nv_a01" + k + "_body" for k in ("", "_2", "_3", "_4"))
POT = "rc_pot_pot"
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
SINK_TOOLS = ("sponge_sink_body", "brush_sink_body")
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


GARLIC="garlic_board_body"
PRESS="garlic_press_steel_body"
RICE="rice_dumpling_om_001_body"
FROZEN={"fridge_drawer_1":.21,"fridge_drawer_3":.16}
PLATES=["plate_small_nv_b01_"+i+"_body" for i in ("6","5","4","3")]
SLICES=["boiled_egg_peeled_"+i for i in ("p0","p1","p2","core","p4","p5","p6")]
TREAT="bread_roll_nv_a012_body"
CAKE="mooncake_om_001_body"
SPARE="bowl_drying_1_body"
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
    # Lift the loose bulb by the same millimetre as the change from rear rims to tyres.
    19:{},22:{GARLIC:(3.995,2.454,.846),PRESS:(.365,1.967,.951)},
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
PADDLE="rice_paddle_white_body"
OPEN.update({8:{},14:{"egg_slicer_wire_frame":1.6,**COLD},20:{LEAF+"l":1.34,LEAF+"r":1.34},25:{"fridge_drawer_1":.403,"fridge_drawer_3":.12}})
STAGE.update({8:{**STAGE[3],PADDLE:(.825,3.66,.946),SPOONS[1]:(.832,3.848,.925)},
              14:{**PORTIONS,SPOONS[1]:SPOON_START,SPOONS[2]:(4.17,2.88,.785)},
              20:{**STAGE[24],CUPS[0]:(4.426,.17,1.438),CUPS[1]:(3.827,.17,1.438)},25:{DUMPLING:(2.31,2.082,.94),RICE:(2.44,2.082,.963)}})


CITRUS="lemon_om_001_body"
HONEY="honey_jar_honey_glass"
OATS="pack_oats_pack"
MILK="pack_milk_pack"
BOARD_TOOL="garlic_press_steel_body"
OPEN.update({9:{},13:{},17:{"dishwasher_door":1.55,"dishwasher_rack_up":.392},18:COLD,
             30:{**COLD,"fridge_drawer_1":.404,"fridge_drawer_3":.41}})


STAGE.update({9:{CITRUS:(.876,3.55,.94),HONEY:(.846,3.804,.97),
                 CUPS[0]:(.76,3.51,.96),CUPS[1]:(.72,3.815,.96),SPOONS[1]:(.754,3.676,.92),PLATES[0]:(3.811,2.842,.794)},
              13:{SPOONS[1]:(2.414,2.052,.92)},17:{SINK_TOOLS[0]:(.784,3.763,.938), SINK_TOOLS[1]:(.79,3.553,.962)},18:{HONEY:(4.201,2.506,.832),OATS:(3.849,2.907,.858),
              MILK:(4.195,2.836,.83),BOWL:(4.209,2.676,.806),SPOONS[1]:(3.855,2.776,.796)},
              30:{**STAGE[25],PADDLE:(.82,3.66,.933),BOARD_TOOL:(.814,3.847,.948)}})
