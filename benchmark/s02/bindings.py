"""The behaviour bindings of S02: which device behaviour (roboaide/behaviors) drives which joints and bodies of the room.

The fridge-freezer (magnetic gaskets on the doors and freezer drawers, FridgeFreezer electronics), the peninsula's soft-close
drawers and the breakfast station's drawers and wall-cabinet catch. Parameters are the ones measured on the benches
(the room benches for the fridge, peninsula and station), plus the room's further appliances, furniture and small devices.
"""
import json
import os

import mujoco
import numpy as np

import roboaide.behaviors.library  # noqa: F401  fx behaviour types
from roboaide import paths
from roboaide.behaviors.library import jar_and_egg_tools, kitchen_aids, lidded_vessels

from .devices import appliances, filter_jug, fridge, microwave, rice_cooker  # noqa: F401  registers the S02 device types

DOOR_GASKET_NM, DRAWER_GASKET_N = 6.0, 25.0          # fridge: about 15 N at the bar pull; freezer drawer 25 N
SOFT_CLOSE_N, SOFT_CLOSE_M = 4.0, 0.03               # furniture drawers: pull-in over the last 30 mm; hold 4 N (20 N would be above
                                                     # every robot's pull; with the runners' friction a drawer starts at 5-12 N)
CATCH_NM = 2.4                                       # cabinet door magnetic catch: >= 2 N at the handle (0.4 held only 0.5-1.3 N)


def _has(model, joint):
    try:
        model.joint(joint)
        return True
    except KeyError:
        return False


# Drop-down doors (oven, dishwasher) need no Latch: they close over-centre on a front-edge hinge with balancing hinge springs and hinge
# friction (the assets' joints). A Latch magnet would take over the joint spring and drop the balance (measured on the bench).
SINK_RIM_Z, SINK_L = 0.87, 36.0                      # undermount basin 0.50 x 0.40 x 0.19 m, rim under the 30 mm stone
HOB_PANS = ("pan_nv_a01", "pan_nv_b01", "pan_nv_c01", "pan_nv_f01", "pan_nv_m01", "pan_nv_o01", "pan_nv_t01", "pan_nv_a012", "pan_nv_a03",
            "pot_nv_d01", "stove_kettle_nv_b01", "stove_kettle_nv_d01")
NON_MAGNETIC = ("pot_nv_d01",)                       # aluminium / ceramic bases: the hob shows "no pan"


JAR_CAP_NM = 0.25      # N m: screw caps a robot opens (G1 capability x 0.7 at a 40 mm grip)

def oven_rows(p, cavity, items=()):
    """Built-in oven: BuiltinOven electronics on the two knobs and the door."""
    B = [dict(name=p, type="BuiltinOven", bind=dict(func=f"{p}_knob_function", temp=f"{p}_knob_temperature", door=f"{p}_door", cavity=cavity)),
         dict(name=f"{p}_knob_hold", type="JointFriction", bind=dict(frictionloss=[f"{p}_knob_function", f"{p}_knob_temperature"]),
              params=dict(value=0.1))]          # knobs hold 0.05-0.3 N m (without it they turned at <= 0.025 N m)
    if items:
        B[0]["bind"]["items"] = list(items)
    return B


def microwave_rows(p, cavity, items=()):
    """Built-in microwave: spring keys, the door Latch released by its key, MicrowaveOven electronics (bench values)."""
    B = [dict(name=f"{p}_{k}_btn", type="SpringReturnButton", bind=dict(joint=f"{p}_{k}", spring=f"{p}_{k}", damping=f"{p}_{k}", frictionloss=f"{p}_{k}"),
              params=dict(force=4.5))       # the binding owns the key spring (the keys' own springs pressed at 1-2 N)
         for k in ("release", "start", "stop")]
    B.append(dict(name=f"{p}_dial_hold", type="JointFriction", bind=dict(frictionloss=[f"{p}_dial"]), params=dict(value=0.08)))   # timer dial turned at <0.01 N m
    B.append(dict(name=f"{p}_door_latch", type="Latch", bind=dict(door=f"{p}_door", handles=[f"{p}_release"], door_range=f"{p}_door"),
                  params=dict(release_angle=0.0028, tol=0.012)))
    B.append(dict(name=p, type="MicrowaveOven", bind=dict(door_open=f"{p}_door_latch.open", start=f"{p}_start_btn.pressed",
                                                          stop=f"{p}_stop_btn.pressed", dial=f"{p}_dial", cavity=cavity,
                                                          turntable=f"{p}_turntable")))
    if items:
        B[-1]["bind"]["items"] = list(items)
    return B


def dishwasher_rows(p, tub, items=()):
    """Integrated dishwasher: power and start keys, Dishwasher programme."""
    B = [dict(name=f"{p}_{k}_btn", type="SpringReturnButton", bind=dict(joint=f"{p}_{k}", spring=f"{p}_{k}", damping=f"{p}_{k}", frictionloss=f"{p}_{k}"),
              params=dict(force=4.5)) for k in ("power", "start")]          # the keys' own springs pressed at 1-2 N
    B.append(dict(name=p, type="Dishwasher", bind=dict(door=f"{p}_door", power=f"{p}_power_btn.pressed", start=f"{p}_start_btn.pressed", tub=tub)))
    if items:
        B[-1]["bind"]["items"] = list(items)
    return B


def tap_rows(p, outlet):
    """Pull-lever tap: Faucet with the shared running-water render effect (water_fx)."""
    return [dict(name=p, type="Faucet", bind=dict(valve=f"{p}_lever", outlet=outlet),
                 params=dict(max_rate_lps=0.1, temp_c=15.0, fx=True, fx_pattern="laminar", fx_radius=0.011)),
            dict(name=f"{p}_lever_hold", type="JointFriction", bind=dict(frictionloss=[f"{p}_lever"]), params=dict(value=0.12))]   # else it turns at <= 0.025 N m


def filter_jug_rows(j, carts, used_l=None, primed=None):
    """Filter jug instance j (s02_filter_jug: bodies j_jug, j_lid) with its cartridge instances (s02_filter_cartridge, body c_body), each
    seated by a press-fit weld named c_weld (room step "weld" / the bench's equality). Values as the bench (bench_filter_jug)."""
    B = [dict(name=f"{j}_res", type="LiquidContainer", bind=dict(opening=f"{j}_res_mouth", lid=f"{j}_lid"),
              params=dict(capacity_l=0.65, radius=0.047, height=0.10, q_max=0.03)),
         dict(name=f"{j}_lid_hold", type="JointFriction", bind=dict(frictionloss=[f"{j}_lid"]), params=dict(value=0.26)),   # 2 N at 131 mm
         dict(name=f"{j}_water", type="LiquidContainer", bind=dict(opening=f"{j}_spout"),
              params=dict(capacity_l=1.4, radius=0.058, height=0.135, q_max=0.06))]   # oval jug: area 0.011 m2 under the reservoir
    for c in carts:
        B.append(dict(name=f"{c}_fit", type="PressFitPlug", bind=dict(force=f"{c}_weld", lid=f"{c}_top", seat=f"{j}_socket", weld=f"{c}_weld",
                                                                       capture=f"{c}_weld"), params=dict(release_force=8.0, tol=0.006)))
    B.append(dict(name=j, type="FilterJug", bind=dict(seated=[f"{c}_fit.attached" for c in carts]),
                  params=dict(reservoir=f"{j}_res", jug=f"{j}_water", cartridges=[f"{c}_body" for c in carts], used_l=used_l or {},
                              primed=primed or {}, fill_l=0.5)))
    return B


def hob_rows(zones, pans):
    return [dict(name="hob", type="InductionHob", bind=dict(zones=list(zones), pans=list(pans)),
                 params=dict(magnetic=[b for b in pans if b[:-len("_body")] not in NON_MAGNETIC]))]


def rice_cooker_rows(p="rice_cooker", pot="rc_pot"):
    """Rice cooker (the bench's binding on the placed cooker): release paddle, Cook and Off keys (spring-return), the lid
    Latch released by the paddle, the inner pot as a LiquidContainer (water and rice volumes, heated through the heat field), and the
    RiceCooker programme (pot sensor, lid interlock, dry-pot cut-out, heat / simmer / keep warm)."""
    B = [dict(name=f"{p}_{k}_btn", type="SpringReturnButton", bind=dict(joint=f"{p}_{k}", spring=f"{p}_{k}", damping=f"{p}_{k}", frictionloss=f"{p}_{k}"),
              params=dict(force=4.5)) for k in ("paddle", "cook", "off")]   # the asset's own springs: paddle <= 0.5 N, keys 1-2 N
    B.append(dict(name=f"{p}_lid_latch", type="Latch", bind=dict(door=f"{p}_lid", handles=[f"{p}_paddle"], door_range=f"{p}_lid"),
                  params=dict(release_angle=0.0028, tol=0.02)))
    B.append(dict(name=pot, type="LiquidContainer", bind=dict(opening=f"{pot}_mouth"),
                  params=dict(capacity_l=1.8, radius=0.088, height=0.118, c_dry=0.38 * 900.0, loss_w_per_k=0.6, closed_loss_w_per_k=0.6)))
    B.append(dict(name=p, type="RiceCooker", bind=dict(lid_closed=f"{p}_lid_latch.latched", sensor=f"{p}_sensor", cook=f"{p}_cook_btn.pressed",
                                                       off=f"{p}_off_btn.pressed", water_l=f"{pot}.volume_l", pot_temp=f"{pot}.temp_c"),
                  params=dict(pot=pot)))
    return B


def top_frame(m, d, body, walls=None):
    """Copied from benchmark/s01/bindings.py: for a container without an opening frame, the centre of the top face of the bounding box
    of this body's own geoms, z up in the world (in body coordinates at binding time); walls: a pattern for the vessel's wall geoms."""
    import re
    b = m.body(body).id
    gs = np.flatnonzero(m.geom_bodyid == b)
    sgn = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    box = lambda ids: np.concatenate([d.geom_xpos[g] + (m.geom_aabb[g, :3] + sgn * m.geom_aabb[g, 3:]) @ d.geom_xmat[g].reshape(3, 3).T for g in ids])
    pts = box(gs)
    ws = [g for g in gs if walls and re.search(walls, m.geom(g).name)]
    mid = box(ws) if ws else pts
    top = np.array([(mid[:, 0].max() + mid[:, 0].min()) / 2, (mid[:, 1].max() + mid[:, 1].min()) / 2, pts[:, 2].max()])
    R = d.xmat[b].reshape(3, 3)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R.T).flatten())
    return dict(body=body, pos=(R.T @ (top - d.xpos[b])).tolist(), quat=q.tolist())


def make(model=None, data=None, lights=None, wiring=None):
    """Returns (bindings, frames, fields) for roboaide.behaviors.World. Only devices present in the model are bound.
    lights: names of the room's light rows; wiring: the shell's switch map ({switch id: [(plate instance, rocker joint suffix or
    'push', [circuit names])]}, room.provisional_shell), each circuit expanded to its lights through data/lights.json `switch`."""
    B = []
    if model is not None and _has(model, "fridge_door_l"):
        for side in ("l", "r"):
            j = f"fridge_door_{side}"
            B.append(dict(name=f"fridge_gasket_{side}", type="Latch", bind=dict(door=j, door_spring=j),
                          params=dict(magnet_torque=DOOR_GASKET_NM, magnet_range=0.02)))
        for i in (1, 2, 3):
            j = f"fridge_drawer_{i}"
            B.append(dict(name=f"freezer_gasket_{i}", type="Latch", bind=dict(door=j, door_spring=j),
                          params=dict(magnet_torque=DRAWER_GASKET_N, magnet_range=0.004)))
        B.append(dict(name="fridge", type="FridgeFreezer", bind=dict(doors=["fridge_door_l", "fridge_door_r"],
                                                                     drawers=[f"fridge_drawer_{i}" for i in (1, 2, 3)])))
    if model is not None and _has(model, "peninsula_drawer_a1"):
        for c in "ab":
            for r in (1, 2, 3):
                j = f"peninsula_drawer_{c}{r}"
                B.append(dict(name=f"peninsula_soft_{c}{r}", type="Latch", bind=dict(door=j, door_spring=j),
                              params=dict(magnet_torque=SOFT_CLOSE_N, magnet_range=SOFT_CLOSE_M)))
    if model is not None and _has(model, "station_door"):
        B.append(dict(name="station_catch", type="Latch", bind=dict(door="station_door", door_spring="station_door"),
                      params=dict(magnet_torque=CATCH_NM, magnet_range=0.02)))
        for i in (1, 2):
            j = f"station_drawer_{i}"
            B.append(dict(name=f"station_soft_{i}", type="Latch", bind=dict(door=j, door_spring=j),
                          params=dict(magnet_torque=SOFT_CLOSE_N, magnet_range=SOFT_CLOSE_M)))
    F = {}

    def frame(inst, asset, name, alias=None):
        """an asset frame (object.json) of a placed instance, on its body"""
        f = json.load(open(os.path.join(paths.object_dir(asset), "object.json")))["frames"][name]
        F[alias or f"{inst}_{name}"] = dict(body=f"{inst}_{f['body']}", pos=f["pos"])
        return alias or f"{inst}_{name}"

    def has_body(b):
        try:
            model.body(b)
            return True
        except KeyError:
            return False

    # appliances
    if model is not None and _has(model, "oven_knob_function"):
        B += oven_rows("oven", frame("oven", "oven_builtin", "cavity"))
    if model is not None and _has(model, "microwave_door"):
        B += microwave_rows("microwave", frame("microwave", "microwave_builtin", "cavity"))
    if model is not None and _has(model, "dishwasher_door"):
        B += dishwasher_rows("dishwasher", frame("dishwasher", "dishwasher_integrated", "tub"))
        for rk in ("dishwasher_rack_low", "dishwasher_rack_up"):        # racks rest shut behind the door (loaded plates lean on the tines)
            if _has(model, rk):
                B.append(dict(name=f"{rk}_catch", type="Latch", bind=dict(door=rk, door_spring=rk),
                              params=dict(magnet_torque=10.0, magnet_range=SOFT_CLOSE_M)))      # racks pull out at 5-12 N
    if model is not None and _has(model, "tap_lever"):
        B += tap_rows("tap", frame("tap", "tap_bronze", "outlet"))
        if has_body("north_carcass"):           # the fireclay basin catches the stream (LiquidContainer at its rim, under the stone)
            f = json.load(open(os.path.join(paths.object_dir("run_north_sink"), "object.json")))["frames"]["sink_basin"]
            F["north_sink_opening"] = dict(body=f"north_{f['body']}", pos=[f["pos"][0], f["pos"][1], SINK_RIM_Z])
            B.append(dict(name="sink", type="LiquidContainer", bind=dict(opening="north_sink_opening"),
                          params=dict(capacity_l=SINK_L, radius=0.25, height=0.19, drain=False)))
    if model is not None and has_body("fjug_jug"):          # filter jug on the north worktop with its seated cartridge and a spare
        for k in ("res_mouth", "spout", "socket"):
            frame("fjug", "filter_jug", k)
        carts = [c for c in ("fcart", "fcart_new") if has_body(f"{c}_body")]
        for c in carts:
            frame(c, "filter_cartridge", "top")
        B += filter_jug_rows("fjug", carts, used_l={"fcart_body": 150.5}, primed={"fcart_body": 2})   # red: S02-13
    if model is not None and has_body("peninsula_carcass"):
        zones = [frame("peninsula", "peninsula_walnut", f"hob_zone_{k}") for k in range(4)]
        pans = [f"{n}_body" for n in HOB_PANS if has_body(f"{n}_body")]
        B += hob_rows(zones, pans)
        # one Heater per zone puts the zone's power into the pot on it (heat field); the hob keeps
        # levels, pan detection and its display. Heat only while hob.active[k], at level/9 of the zone's watts
        for k, zf in enumerate(zones):
            B.append(dict(name=f"hob_heat_{k}", type="Heater", bind=dict(power_level="hob.levels", switch="hob.active", surface=zf),
                          params=dict(index=k, level_max=9, watts=(2000.0 if k < 2 else 1400.0), radius=0.1, height=0.03, electric=True)))
    if model is not None and has_body("print_e_frame"):      # the ink print hangs on its wall hook (breakable weld)
        lp = frame("print_e", "framed_print_persimmon", "loop")
        d0 = data if data is not None else mujoco.MjData(model)
        if data is None:
            mujoco.mj_kinematics(model, d0)
        b = d0.body("print_e_frame")
        F["print_e_hook"] = dict(body="world", pos=(b.xpos + b.xmat.reshape(3, 3) @ np.asarray(F[lp]["pos"])).round(5).tolist())
        B.append(dict(name="print_e_hanging", type="Hanging", bind=dict(force="print_e_hang", weld="print_e_hang", loop=lp, hooks=["print_e_hook"])))
    if model is not None and has_body("rail_west_rail"):     # real tools hanging on the bronze rail's S-hooks (breakable welds)
        for k in range(6):
            inst = f"rail_tool_{k}"
            if not has_body(f"{inst}_body"):
                continue
            hook = frame("rail_west", "utensil_rail_bronze", f"hook_{k}")
            d1 = data if data is not None else mujoco.MjData(model)
            if data is None:
                mujoco.mj_kinematics(model, d1)
            bh, bi = d1.body("rail_west_rail"), d1.body(f"{inst}_body")
            hp = bh.xpos + bh.xmat.reshape(3, 3) @ np.asarray(F[hook]["pos"])
            F[f"{inst}_loop"] = dict(body=f"{inst}_body", pos=(bi.xmat.reshape(3, 3).T @ (hp - bi.xpos)).round(5).tolist())
            B.append(dict(name=f"{inst}_hanging", type="Hanging",
                          bind=dict(force=f"{inst}_hang", weld=f"{inst}_hang", loop=f"{inst}_loop", hooks=[hook])))
    # every frame of each placed fx instance is registered as <instance>_<frame>
    if model is not None:
        def fx(inst, asset):
            if not has_body(f"{inst}_{next(iter(json.load(open(os.path.join(paths.object_dir(asset), 'object.json')))['bodies']))}"):
                return False
            for k in json.load(open(os.path.join(paths.object_dir(asset), "object.json"))).get("frames", {}):
                frame(inst, asset, k)
            return True
        opener = fx("jar_opener_wall", "jar_opener_wall")
        for jar, cap in (("sesame_oil_bottle", "bottle_cap_sesame_oil"), ("hawthorn_jam_jar", "jar_cap_hawthorn_jam"),
                         ("fermented_tofu_jar", "jar_cap_fermented_tofu")):
            if fx(jar, jar):
                fx(f"{jar}_cap", cap)
                jr = jar_and_egg_tools.bindings_jar(jar, liquid=(jar == "sesame_oil_bottle"), opener="jar_opener_wall" if opener else None)
                for r_ in jr:       # cap opening torque in G1's band (0.25 N m at a 40 mm grip); jar_and_egg_tools.JARS keeps 0.55-1.4
                    if r_.get("type") == "SealedCap":
                        pr = r_.setdefault("params", {})
                        pr["tight"] = min(pr.get("tight", JAR_CAP_NM), JAR_CAP_NM)
                        pr["hand_tight"] = min(pr.get("hand_tight", JAR_CAP_NM), JAR_CAP_NM)
                B += jr
        # the soy bottles' screw caps run their asset's own behaviours (ThreadedCap + SealedCap, {P} = instance prefix). Unbound,
        # the twin cap sits on the neck with collision on and the jointed cap floats on its rise slide: ~280 contacts that never sleep
        rows = json.load(open(os.path.join(os.path.dirname(__file__), "data", "layout.json")))["rows"]
        # the thermos too (its free stand-in cap would sit on the neck with collision on: 40-60 contacts up to 7.7 mm deep)
        for obj in ("soy_bottle_2", "thermos_green_2"):
            for inst in sorted({r["name"] for r in rows if r.get("object") == obj}):
                if fx(inst, obj):
                    for t in json.load(open(os.path.join(paths.object_dir(obj), "object.json"))).get("bindings", ()):
                        B.append(json.loads(json.dumps(t).replace("{P}", inst + "_")))
        if fx("egg_slicer_wire", "egg_slicer_wire"):
            eggs = tuple(e for e in ("boiled_egg_peeled", "boiled_egg_peeled_2") if fx(e, "boiled_egg_peeled"))
            B += jar_and_egg_tools.bindings_egg_slicer(P="egg_slicer_wire", eggs=eggs)
        if fx("tea_press_jug", "tea_press_jug") and fx("tea_press_infuser", "tea_press_infuser"):
            B += jar_and_egg_tools.bindings_tea_press(P="tea_press_jug", I="tea_press_infuser", leaves_g=3.0, upper_l=0.0, lower_l=0.0, temp_c=22.0)
        if fx("airpot_pump", "airpot_pump"):
            st = "stopper_airpot" if fx("stopper_airpot", "stopper_airpot") else None
            B += kitchen_aids.bindings_airpot(P="airpot_pump", stopper=st, volume_l=2.4, temp_c=92.0)
        if fx("kitchen_scale_dial", "kitchen_scale_dial"):
            fx("scale_bowl_steel", "scale_bowl_steel")
            B += kitchen_aids.bindings_kitchen_scale(P="kitchen_scale_dial")
        if fx("kettle_aluminium", "kettle_aluminium") and fx("kettle_lid_aluminium", "kettle_lid_aluminium"):
            # named stove_kettle: "kettle" is the electric kettle (the name tasks read: kettle.boil_count, click at kettle)
            B += lidded_vessels.bindings_kettle(P="kettle_aluminium", L="kettle_lid_aluminium", name="stove_kettle", volume_l=1.5)
        # the electric kettle (row "kettle", kettle_2), bound as S01 binds the same kettle; every lever move clicks
        KE = "kettle_joint_sm_kitchenware_kettle_n01_"
        if _has(model, KE + "switch_joint_00"):
            dk = data if data is not None else mujoco.MjData(model)
            if data is None:
                mujoco.mj_kinematics(model, dk)
            body = model.body(model.body_parentid[model.jnt_bodyid[model.joint(KE + "switch_joint_00").id]]).name
            F["kettle_opening"] = top_frame(model, dk, body)
            B.append(dict(name="kettle", type="ElectricKettle", bind=dict(opening="kettle_opening", lid=KE + "lid_joint_00", lever=KE + "switch_joint_00",
                                                                          lever_spring=KE + "switch_joint_00", lever_damping=KE + "switch_joint_00"),
                          params=dict(capacity_l=1.5, radius=0.065, height=0.17, volume_l=0.6, temp_c=22.0, lever_torque=0.02)))
            if _has(model, KE + "button_joint_00"):          # the lid would open at 0.2-0.5 N; bolted shut, its button releases it
                B.append(dict(name="kettle_lid_latch", type="Latch", bind=dict(door=KE + "lid_joint_00", handles=[KE + "button_joint_00"], door_range=KE + "lid_joint_00"),
                              params=dict(release_angle=0.0012, tol=0.03, play=0.004)))
        if fx("walking_cane_quad", "walking_cane_quad"):
            B += kitchen_aids.bindings_quad_cane(P="walking_cane_quad")
        if fx("rice_bin", "rice_bin_lever") and fx("rice_catch", "grain_catch_box"):    # the lever rice bin
            grains = [f"rice_clump_{k}_clump" for k in range(200) if has_body(f"rice_clump_{k}_clump")]
            rb = json.load(open(os.path.join(paths.object_dir("rice_bin_lever"), "object.json")))["regions"]
            cb = json.load(open(os.path.join(paths.object_dir("grain_catch_box"), "object.json")))["regions"]
            if grains:
                B += kitchen_aids.bindings_rice_bin(grains, P="rice_bin", drawer="rice_catch",
                                               half=dict(hopper=rb["hopper"], chamber=rb["chamber"], drawer=cb["inside"]))
        if _has(model, "rice_cooker_lid") and has_body("rc_pot_pot"):
            frame("rc_pot", "rice_cooker_pot", "mouth")
            for k in ("paddle_face", "cook_face", "off_face", "pot_seat"):
                frame("rice_cooker", "rice_cooker_cream", k)
            B += rice_cooker_rows("rice_cooker", "rc_pot")
        # cookie tin and tea caddy (SeatedLid each), weekly pill organizer (Inventory of 7 lids)
        for P, L, a, al in (("cookie_tin", "cookie_tin_lid", "cookie_tin_round", "tin_lid_cookie_round"),
                            ("tea_caddy", "tea_caddy_lid", "tea_caddy_tin", "tin_lid_tea_caddy")):
            if fx(P, a) and fx(L, al):
                B += lidded_vessels.bindings_tin(P, L, P)
        days = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
        lids = {d: f"pill_organizer_{d}_hinge" for d in days}
        if all(_has(model, j) for j in lids.values()):
            B.append(dict(name="pill_organizer", type="Inventory", bind=dict(lids=lids),
                          params=dict(compartments={d: {"blood pressure pill": 1, "calcium tablet": 1} for d in days})))
    # soft-close drawers and door catches of the furniture (bench values)
    if model is not None:
        for j in range(model.njnt):
            n = model.joint(j).name
            if any(n.startswith(p) for p in ("west_drawer_", "west_waste", "west_trays", "north_towel", "column_drawer_", "larder_pullout", "sideboard_drawer_")):
                B.append(dict(name=f"{n}_soft", type="Latch", bind=dict(door=n, door_spring=n), params=dict(magnet_torque=SOFT_CLOSE_N, magnet_range=SOFT_CLOSE_M)))
            elif any(n.startswith(p) for p in ("north_sink_door_", "column_door", "sideboard_door_", "wall_cab_door_", "display_cab_door_")):
                B.append(dict(name=f"{n}_catch", type="Latch", bind=dict(door=n, door_spring=n), params=dict(magnet_torque=CATCH_NM, magnet_range=0.02)))
    if model is not None:
        B += _electrical(model, lights or [], wiring or {})
        # the call system (s02_call_panel by the dining table) and the window locks
        from roboaide.behaviors.devices import bindings_call_system, bindings_window
        B += [b for b, _ in bindings_call_system(model, name="call")]
        for w in ("win_s02_n", "win_s02_w"):
            B += [b for b, _ in bindings_window(model, w)]
        # read-only knobs and hands without a behaviour hold with friction (clock hands, scale tare knob, the sideboard
        # radio's volume / tuning knobs: that radio has no behaviour, its knobs only turn)
        for j, v in (("clock_sideboard_RevoluteJoint_clock007_middle", 0.05), ("clock_sideboard_RevoluteJoint_clock007_middle1", 0.05),
                     ("table_clock_RevoluteJoint_clock007_middle", 0.05), ("table_clock_RevoluteJoint_clock007_middle1", 0.05),
                     ("kitchen_scale_dial_knob", 0.08), ("radio_sideboard_volume", 0.08), ("radio_sideboard_tuning", 0.08)):
            if _has(model, j):
                B.append(dict(name=f"{j}_hold", type="JointFriction", bind=dict(frictionloss=[j]), params=dict(value=v)))
        if _has(model, "tea_press_infuser_lid"):          # the infuser lid fell open at 0.6-1.3 N: 2 N at its 77 mm edge
            B.append(dict(name="tea_press_infuser_lid_hold", type="JointFriction", bind=dict(frictionloss=["tea_press_infuser_lid"]), params=dict(value=0.15)))
        from roboaide.behaviors.devices import tune_keys
        tune_keys(B)                                      # the call panel's keys (1-2 N before) own a 4.5 N spring
    return B, F, {}


LAMP_W = {"sideboard_strip": 3.0, "dining_pendant": 13.0, "niche_led": 3.0, "display_cab_led": 3.0, "shelf_light": 4.0}    # LED, 10 W otherwise


def _electrical(model, lights, wiring):
    """Electrical: a BistableRocker per wall-plate rocker and a Lamp per light on it; the niche touch key; the display
    cabinet LED on while a door is open. The kitchen has no ceiling hood, so no hood light or fan key."""
    spec = json.load(open(os.path.join(os.path.dirname(__file__), "data", "lights.json")))["lights"]
    circuit = {}
    for ln, L in spec.items():
        circuit.setdefault(L.get("switch"), []).append(ln)
    B, switch_of = [], {}
    for sid, gangs in sorted(wiring.items()):
        for inst, jn, names in gangs:
            j = f"{inst}_{jn}"
            if not _has(model, j):
                continue
            mine = [ln for c in names for ln in circuit.get(c, [c])]
            if jn == "push":
                B.append(dict(name=j, type="SpringReturnButton", bind=dict(joint=j)))
                for ln in mine:
                    switch_of[ln] = ("button", f"{j}.press_count")
            else:
                B.append(dict(name=j, type="BistableRocker", bind=dict(joint=j, spring=j, damping=j, frictionloss=j),
                              params=dict(initial="off", torque=0.06)))      # 2.5 N at the 24.1 mm press face
                for ln in mine:
                    switch_of[ln] = ("switch", [f"{j}.on"])
    for key, ln in (("station_niche_touch", "niche_led"),):
        if _has(model, key):
            B.append(dict(name=key, type="SpringReturnButton", bind=dict(joint=key, spring=key, damping=key, frictionloss=key), params=dict(force=4.5)))
            switch_of[ln] = ("button", f"{key}.press_count")
    doors = [d for d in ("display_cab_door_l", "display_cab_door_r") if _has(model, d)]
    if doors:
        B.append(dict(name="display_cab_doors", type="DoorContacts", bind=dict(doors=doors)))
        switch_of["display_cab_led"] = ("switch", ["display_cab_doors.on"])
    for ln, (kind, src) in sorted(switch_of.items()):
        if ln in lights:
            B.append(dict(name=ln, type="Lamp", bind={kind: src, "light": ln}, params=dict(watts=LAMP_W.get(ln, 10.0))))
    return B
