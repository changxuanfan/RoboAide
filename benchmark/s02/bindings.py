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
from benchmark.common import asset_rows
from benchmark.objects import appliances, filter_jug, fridge, microwave, rice_cooker  # noqa: F401  registers the S02 device types
from roboaide import paths, room_view
from roboaide.behaviors.library import jar_and_egg_tools, kitchen_aids, lidded_vessels
from roboaide.names import has

from .devices import indicators  # noqa: F401

DRAWER_GASKET_N = 25.0                               # fridge: the freezer drawer's gasket holds 25 N


# Drop-down doors (oven, dishwasher) need no Latch: they close over-centre on a front-edge hinge with balancing hinge springs and hinge
# friction (the assets' joints). A Latch magnet would take over the joint spring and drop the balance (measured on the bench).
SINK_RIM_Z, SINK_L = 0.87, 36.0                      # undermount basin 0.50 x 0.40 x 0.19 m, rim under the 30 mm stone
HOB_PANS = ("pan_nv_a01", "pan_nv_b01", "pan_nv_c01", "pan_nv_f01", "pan_nv_m01", "pan_nv_o01", "pan_nv_t01", "pan_nv_a012", "pan_nv_a03",
            "pot_nv_d01", "stove_kettle_nv_b01", "stove_kettle_nv_d01")
NON_MAGNETIC = ("pot_nv_d01",)                       # aluminium / ceramic bases: the hob shows "no pan"


JAR_CAP_NM = 0.25      # N m: screw caps a robot opens (G1 capability x 0.7 at a 40 mm grip)

def oven_rows(p, cavity, items=()):
    """Built-in oven: BuiltinOven electronics on the two knobs and the door."""
    B = [dict(name=p, type="BuiltinOven", bind=dict(func=f"{p}_knob_function", temp=f"{p}_knob_temperature", door=f"{p}_door", cavity=cavity,
                                                   lamp=f"{p}_cavity_lamp", display=f"{p}_display")),
         dict(name=f"{p}_knob_hold", type="JointFriction", bind=dict(frictionloss=[f"{p}_knob_function", f"{p}_knob_temperature"]),
              params=dict(value=0.1))]          # knobs hold 0.05-0.3 N m (without it they turned at <= 0.025 N m)
    if items:
        B[0]["bind"]["items"] = list(items)
    return B


def filter_jug_rows(j, carts, used_l=None, primed=None):
    """Filter jug instance j (s02_filter_jug: bodies j_jug, j_lid) with its cartridge instances (s02_filter_cartridge, body c_body), each
    seated by a press-fit weld named c_weld (room step "weld" / the bench's equality). Values as the bench (bench_filter_jug)."""
    B = []          # the jug's own rows (reservoir, jug, lid hold) are in filter_jug's object.json
    for c in carts:
        B.append(dict(name=f"{c}_fit", type="PressFitPlug", bind=dict(force=f"{c}_weld", lid=f"{c}_top", seat=f"{j}_socket", weld=f"{c}_weld",
                                                                       capture=f"{c}_weld"), params=dict(release_force=8.0, tol=0.006)))
    B.append(dict(name=j, type="FilterJug", bind=dict(seated=[f"{c}_fit.attached" for c in carts], indicator=f"{j}_indicator"),
                  params=dict(reservoir=f"{j}_res", jug=f"{j}_water", cartridges=[f"{c}_body" for c in carts], used_l=used_l or {},
                              primed=primed or {}, fill_l=0.5)))
    return B


# The pan origins include the handles. Centres of the contact rings in local metres,
# measured from the underside of each mesh, not the entire body's bounding box.
PAN_BASE_XY = {
    "pan_nv_a01": (0., .085), "pan_nv_b01": (0., .087), "pan_nv_c01": (0., .104),
    "pan_nv_f01": (0., .103), "pan_nv_m01": (0., .064), "pan_nv_o01": (0., .079),
    "pan_nv_t01": (0., .081), "pan_nv_a012": (-.076783, 0.), "pan_nv_a03": (-.076245, 0.),
}


def hob_rows(zones, pans):
    # Keep offsets in binding order so that HOME can prefix the body names unchanged.
    pans = list(pans)
    bases = [PAN_BASE_XY.get(b.removesuffix("_body"), (0., 0.)) for b in pans]
    return [dict(name="hob", type="InductionHob", bind=dict(zones=list(zones), pans=pans),
                 params=dict(base_xy=bases, magnetic=[b for b in pans if b.removesuffix("_body") not in NON_MAGNETIC]))]


def rice_cooker_rows(p="rice_cooker", pot="rc_pot"):
    """Rice cooker (the bench's binding on the placed cooker): release paddle, Cook and Off keys (spring-return), the lid
    Latch released by the paddle, the inner pot as a LiquidContainer (water and rice volumes, heated through the heat field), and the
    RiceCooker programme (pot sensor, lid interlock, dry-pot cut-out, heat / simmer / keep warm)."""
    B = []          # the paddle / Cook / Off key rows are in rice_cooker_cream's object.json
    B.append(dict(name=p, type="RiceCooker", bind=dict(lid_closed=f"{p}_lid_latch.latched", sensor=f"{p}_sensor", cook=f"{p}_cook_btn.pressed",
                                                       off=f"{p}_off_btn.pressed", water_l=f"{pot}.volume_l", pot_temp=f"{pot}.temp_c",
                                                       led_cook=f"{p}_led_cook", led_warm=f"{p}_led_off"),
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
    if model is not None and has(model, "joint", "fridge_door_l"):
        for side in ("l", "r"):
            j = f"fridge_door_{side}"
        for i in (1, 2, 3):
            j = f"fridge_drawer_{i}"
            B.append(dict(name=f"freezer_gasket_{i}", type="Latch", bind=dict(door=j, door_spring=j),
                          params=dict(magnet_torque=DRAWER_GASKET_N, magnet_range=0.004)))
    if model is not None and has(model, "joint", "peninsula_drawer_a1"):
        for c in "ab":
            for r in (1, 2, 3):
                j = f"peninsula_drawer_{c}{r}"
    if model is not None and has(model, "joint", "station_door"):
        for i in (1, 2):
            j = f"station_drawer_{i}"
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

    # Only known edible payloads and confirmed steel implements get microwave models.
    bread = [name + "_body" for name in ("bread_roll", "bun_1", "bun_2", "bread_roll_nv_a01", "bread_roll_nv_a012")
             if model is not None and has_body(name + "_body")]
    steel = [f"spoon_nv_{s}_body" for s in ("b01", "c01", "d01", "k01")
             if model is not None and has_body(f"spoon_nv_{s}_body")]
    # appliances
    if model is not None and has(model, "joint", "oven_knob_function"):
        B += oven_rows("oven", frame("oven", "oven_builtin", "cavity"), bread)
    if model is not None and has(model, "joint", "microwave_door"):
        frame("microwave", "microwave_builtin", "cavity")
    if model is not None and has(model, "joint", "dishwasher_door"):
        frame("dishwasher", "dishwasher_integrated", "tub")
    if model is not None and has(model, "joint", "tap_lever"):
        frame("tap", "tap_bronze", "outlet")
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
                          params=dict(index=k, level_max=9, watts=(2000.0 if k < 2 else 1400.0), radius=0.1, height=0.03)))
    if model is not None and has_body("print_e_frame"):      # the ink print hangs on its wall hook (breakable weld)
        lp = frame("print_e", "framed_print_persimmon", "loop")
        d0 = data if data is not None else room_view.make_data(model)
        if data is None:
            room_view.kinematics(model, d0)
        b = d0.body("print_e_frame")
        F["print_e_hook"] = dict(body="world", pos=(b.xpos + b.xmat.reshape(3, 3) @ np.asarray(F[lp]["pos"])).round(5).tolist())
        B.append(dict(name="print_e_hanging", type="Hanging", bind=dict(force="print_e_hang", weld="print_e_hang", loop=lp, hooks=["print_e_hook"])))
    if model is not None and has_body("rail_west_rail"):     # real tools hanging on the bronze rail's S-hooks (breakable welds)
        for k in range(6):
            inst = f"rail_tool_{k}"
            if not has_body(f"{inst}_body"):
                continue
            hook = frame("rail_west", "utensil_rail_bronze", f"hook_{k}")
            d1 = data if data is not None else room_view.make_data(model)
            if data is None:
                room_view.kinematics(model, d1)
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
        fx("jar_opener_wall", "jar_opener_wall")
        for jar, cap in (("sesame_oil_bottle", "bottle_cap_sesame_oil"), ("hawthorn_jam_jar", "jar_cap_hawthorn_jam"),
                         ("fermented_tofu_jar", "jar_cap_fermented_tofu")):
            if fx(jar, jar):
                fx(f"{jar}_cap", cap)
                jr = jar_and_egg_tools.bindings_jar(jar, liquid=(jar == "sesame_oil_bottle"), opener=None)
                for r_ in jr:       # cap opening torque in G1's band (0.25 N m at a 40 mm grip); jar_and_egg_tools.JARS keeps 0.55-1.4
                    if r_.get("type") == "SealedCap":
                        pr = r_.setdefault("params", {})
                        pr["tight"] = min(pr.get("tight", JAR_CAP_NM), JAR_CAP_NM)
                        pr["hand_tight"] = min(pr.get("hand_tight", JAR_CAP_NM), JAR_CAP_NM)
                B += jr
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
        if has(model, "joint", KE + "switch_joint_00"):
            dk = data if data is not None else room_view.make_data(model)
            if data is None:
                room_view.kinematics(model, dk)
            body = model.body(model.body_parentid[model.jnt_bodyid[model.joint(KE + "switch_joint_00").id]]).name
            F["kettle_opening"] = top_frame(model, dk, body)
            B.append(dict(name="kettle", type="ElectricKettle", bind=dict(opening="kettle_opening", lid=KE + "lid_joint_00", lever=KE + "switch_joint_00",
                                                                          lever_spring=KE + "switch_joint_00", lever_damping=KE + "switch_joint_00"),
                          params=dict(capacity_l=1.5, radius=0.065, height=0.17, volume_l=0.6, temp_c=22.0, lever_torque=0.02)))
            if has(model, "joint", KE + "button_joint_00"):          # the lid would open at 0.2-0.5 N; bolted shut, its button releases it
                B.append(dict(name="kettle_lid_latch", type="Latch", bind=dict(door=KE + "lid_joint_00", handles=[KE + "button_joint_00"], door_range=KE + "lid_joint_00"),
                              params=dict(release_angle=0.0012, tol=0.03, play=0.004)))
        if fx("walking_cane_quad", "walking_cane_quad"):
            B += kitchen_aids.bindings_quad_cane(P="walking_cane_quad")
        if has(model, "joint", "rice_cooker_lid") and has_body("rc_pot_pot"):
            frame("rc_pot", "rice_cooker_pot", "mouth")
            for k in ("paddle_face", "cook_face", "off_face", "pot_seat"):
                frame("rice_cooker", "rice_cooker_cream", k)
            B += rice_cooker_rows("rice_cooker", "rc_pot")
        # cookie tin and tea caddy (SeatedLid each), weekly pill organizer (Inventory of 7 lids)
        for P, L, a, al in (("cookie_tin", "cookie_tin_lid", "cookie_tin_round", "tin_lid_cookie_round"),
                            ("tea_caddy", "tea_caddy_lid", "tea_caddy_tin", "tin_lid_tea_caddy")):
            if fx(P, a) and fx(L, al):
                B += lidded_vessels.bindings_tin(P, L, P)
    # soft-close drawers and door catches of the furniture: rows in the furniture's object.json
    if model is not None:
        if has(model, "joint", "radio_sideboard_volume"):
            from benchmark.shared.table_radio import radio_bindings
            B.extend(radio_bindings("radio_sideboard"))
        if has(model, "joint", "rice_bin_meter"):
            B.append(dict(name="rice_bin", type="MeterCounter", bind=dict(meter="rice_bin_meter", display="rice_bin_counter")))
        for asset, instances in (("bowl_rice_decor", ("bowl_rice", "bowl_rice_shelf", "bowl_old_person")),
                                 ("bowl_side_decor", ("bowl_side",)), ("bowl_rice_oatmeal", ("porridge_bowl",)),
                                 ("bowl_side_tenmoku", ("side_dish",))):
            for key in instances:
                if has_body(key + "_body"):
                    with open(os.path.join(paths.object_dir(asset), "object.json")) as f:
                        vessel = json.load(f)["liquid"]
                    B.append(dict(name=key, type="LiquidContainer", bind=dict(opening=frame(key, asset, "opening")), params=vessel))
        B += _electrical(model, lights or [], wiring or {})
        # the call system (s02_call_panel by the dining table) and the window locks
        from roboaide.behaviors.devices import bindings_call_system, bindings_window
        B += [b for b, _ in bindings_call_system(model, name="call")]
        for w in ("win_s02_n", "win_s02_w"):
            B += [b for b, _ in bindings_window(model, w)]
        # read-only knobs and hands without a behaviour hold with friction (clock hands, scale tare knob, the sideboard
        # radio's volume / tuning knobs: that radio has no behaviour, its knobs only turn)
        for j, v in (("kitchen_scale_dial_knob", 0.08), ("radio_sideboard_volume", 0.08), ("radio_sideboard_tuning", 0.08)):
            if has(model, "joint", j):
                B.append(dict(name=f"{j}_hold", type="JointFriction", bind=dict(frictionloss=[j]), params=dict(value=v)))
        from roboaide.behaviors.devices import tune_keys
        tune_keys(B)                                      # the call panel's keys (1-2 N before) own a 4.5 N spring
    if model is not None:
        # every placed object's own behaviours, from its object.json (the soy bottles' and thermos' screw caps: unbound, the twin
        # cap sits on the neck with collision on), except the rows the room binds itself (benchmark.common.asset_rows)
        rows, fr, _ = asset_rows(model, B)
        # Bind the filter jug chambers and match appliance lamps to their named emissive meshes.
        for row in rows:
            if row["name"] == "fjug_res" and row["type"] == "LiquidContainer":
                row["type"] = "FilterReservoir"
            elif row["name"] == "fjug_water" and row["type"] == "LiquidContainer":
                # The 135 mm equivalent cylinder starts at the 3 mm base, below the insert at 140 mm.
                # The spout (74 mm off axis) is an outlet, not the centre of this volume.
                F["fjug_chamber"] = dict(body="fjug_jug", pos=[0., 0., .138])
                row.update(type="FilteredWater", bind=dict(opening="fjug_chamber", spout="fjug_spout"))
                row["params"]["spout_q_max"] = row["params"]["q_max"]
            elif row["type"] == "FridgeFreezer":
                row["bind"].setdefault("light", row["name"] + "_interior_light")
                row["bind"].setdefault("display", row["name"] + "_display")
            elif row["type"] == "Dishwasher":
                row["bind"].setdefault("led", row["name"] + "_program_led")
                dishes = [n + "_body" for n in ("dw_bowl_1", "dw_bowl_2", "blue_bowl", "blue_bowl_2",
                          "bowl_drying_1", "bowl_drying_2") if has_body(n + "_body")]
                if dishes:
                    row["bind"].setdefault("items", dishes)
            elif row["type"] == "MicrowaveOven":
                row["bind"].setdefault("lamp", row["name"] + "_cavity_lamp")
                row["bind"].setdefault("display", row["name"] + "_display")
                if bread or steel:
                    row["bind"].setdefault("items", bread + steel)
                    # Nominal bread heat capacity 2.5 kJ/(kg K). This is a lumped proxy only.
                    row.setdefault("params", {}).update(metal=steel,
                        heat_cap={n: 2500.0 * float(model.body(n).mass[0]) for n in bread})
        B += rows
        _illuminance(B)
        F.update({k: v for k, v in fr.items() if k not in F})
    return B, F, {}


def _illuminance(rows):
    # Same nominal 50% utilization convention as S04, averaged over the actual interior.
    # This is a scene-light field and not a measurement of a specific work surface.
    from .room import geometry
    width, depth = geometry()["size"]
    with open(os.path.join(os.path.dirname(__file__), "data", "lights.json")) as f:
        spec = json.load(f)["lights"]
    for row in rows:
        if row["type"] == "Lamp" and row["name"] in spec:
            lux = spec[row["name"]]["lm"] * 0.5 / (width * depth)
            row.setdefault("params", {}).setdefault("zones", {"room": lux})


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
            if not has(model, "joint", j):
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
    socket = "shell_so_dining_low_rocker0"
    if has(model, "joint", socket) and not any(row["name"] == socket for row in B):
        B.append(dict(name=socket, type="BistableRocker",
                      bind=dict(joint=socket, spring=socket, damping=socket, frictionloss=socket),
                      params=dict(initial="off", torque="band")))
    for j, lamp in [(r["name"], "shell_so_dining_low_live_led" if r["name"] == socket else r["name"] + "_led")
                    for r in B if r["type"] == "BistableRocker"]:
        B.append(dict(name=j + "_indicator", type="CircuitIndicator", bind=dict(live=j + ".on", led=lamp)))
    for key, ln in (("station_niche_touch", "niche_led"),):
        if has(model, "joint", key):
            switch_of[ln] = ("button", f"{key}.press_count")
    for ln, (kind, src) in sorted(switch_of.items()):
        if ln in lights:
            B.append(dict(name=ln, type="Lamp", bind={kind: src, "light": ln}))
    return B


def bind(m, d, loc, ctx):
    from benchmark.s02.devices import breakfast
    # as the S02 adapter calls it: the room's light rows and the shell's switch map (lamps, wall rockers, niche key, display LED)
    B, FR, FL = make(m, d, lights=ctx.get("light_names") or [], wiring=ctx.get("wiring"))
    bf, bff = breakfast.rows(m)
    return B + bf, {**FR, **bff}, FL
