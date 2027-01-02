"""Behaviour bindings and named frames of the S04 care bathroom.

Every device's state lives in the behaviour layer (robocare.behaviors); this table says which joints, frames and lights each
behaviour reads and writes. The legacy suction handle receives its forces through devices.shower.Shower.
"""

import math

import mujoco

import robocare.behaviors.library  # noqa: F401  (ToiletFlush, SoftClose, FloorDrain, SuctionCup, ...)
from benchmark.common import asset_rows, device_rows
from benchmark.objects import hardware  # noqa: F401
from benchmark.objects.bathroom import (
    column,  # noqa: F401  (registers S04ThermoShower)
    wash,  # noqa: F401  (registers S04VanityBasin)
)
from benchmark.objects.bathroom import soap as _soap  # noqa: F401  (registers S04HandSoap)
from robocare import room_view
from robocare.behaviors import devices
from robocare.physics.asset import description

# instance name -> published asset, for the frames the bindings read (vanity, tap, shower column and hand shower)
FRAMED = {
    "shower_drain": "drain_linear_serviced",
    "vanity": "vanity_terrazzo_accessible",
    "tap": "tap_basin_lever",
    "shower_column": "shower_column_thermostatic",
    "shower_hand": "shower_hand_slim",
    "rinse_tumbler": "tumbler_rinse_celadon",
}
SOAP_ASSET = "bottle_handsoap_lock"
SOAP_STREAM = "bath_soap_fresh_stream"
NIGHT_ROCKER = "bath_night_light_rocker"
# the landing tile's suction surface (grab_bar_suction, load_bearing_aids SuctionCup): one 384 x 150 mm smooth celadon tile in the landing panel,
# grout and edge all round, so a bar centred on it seals and a cup over the edge does not (prepare-shower's handle contract)
LANDING_SURFACE = dict(half=[0.192, 0.075], kind="tile", tile=[0.384, 0.15], grout=0.003, tile_origin=[-0.192, -0.075])


def landing_surface_frame(prefix="shower_mount"):
    """Surface frame on the landing panel: origin on its face (the panel's local x = 0 plane), z = its outward normal (+x), x / y along
    the tile edges (panel y / z)."""
    return dict(body=f"{prefix}_panel", pos=[0.0, 0.0, 0.0], quat=[0.5, 0.5, 0.5, 0.5])


# Room-local footprint from the screen at y=1.40 to the north wall at y=2.905.
SHOWER_ZONE = dict(centre=(0.70, 2.1525, 0.0), half_x=0.70, half_y=0.7525)
NIGHT_GLOW = "bath_night_light_glow"
UNDERBAR = "bath_night_underbar"
# light circuits (layout light rows name their circuit in `switch`) -> the rocker joint that switches them
CIRCUITS = {
    "bath_main": "bath_switch_rocker0",
    "bath_sconce": "mirror_switch_rocker1",
    "bath_mirror": "mirror_switch_rocker0",
    "bath_path": "bath_path_light_rocker0",
    "bath_magnifier": "magnifier_rocker",
    "rail_heat": "towel_rail_rocker",
}
LIGHT_ROCKERS = {"bath_path", "bath_magnifier", "rail_heat"}  # small rockers (light torque)
# Pressing the marked face of the rail or magnifier moves its rocker towards the low stop.
ROCKER_ON_SIDE = {
    "rail_heat": "lo",
    "bath_magnifier": "lo",
}  # the magnifier's on face (push up at the front edge) also turns it to lo
# wall rockers (kit switch plates): the press point is 23.7 mm from the pivot, so 0.09 N m needs 3.8 N + friction (a 3 N press does
# nothing); 0.045 N m switches at about 2 N and a 1 N brush does not
WALL_ROCKER_TORQUE = 0.060  # 2.5 N at the 24.1 mm press face (0.045 switches at ~1.9 N)
# the small rockers' torque = 2.5 N x their press lever (0.008 switches at 0.5-1.5 N; the towel rail at 0.5 N)
# bath_night 0.010: at 0.011 a 3 N press on the off face does not switch it back (6 N does);
# 0.010 switches both faces at 3 N (0.009 also does) and keeps ~2.4 N on the on face
SMALL_ROCKER_TORQUE = {"bath_night": 0.010, "bath_path": 0.014, "bath_magnifier": 0.025, "rail_heat": 0.040}


def rocker_switch(name, joint, on, torque, on_side="hi"):
    """Write damping after the spring even on the step that reverses the rocker."""
    return [
        dict(
            name=name,
            type="BistableRocker",
            bind=dict(joint=joint, spring=joint, frictionloss=joint),
            params=dict(initial="on" if on else "off", torque=torque, on_side=on_side),
        ),
        dict(
            name=name + "_damper",
            type="S04RailDamper",
            bind=dict(joint=joint, damping=joint, on=name + ".on"),
            params=dict(torque=torque, on_side=on_side),
        ),
    ]


def rail_switch(name, joint, on):
    return rocker_switch(name, joint, on, SMALL_ROCKER_TORQUE["rail_heat"], ROCKER_ON_SIDE["rail_heat"])


def frames(model=None, *, exclude=()):
    """Named frames the bindings use, from the published assets' own frames (instance prefix added). With the model, also the frames
    of every placed instance whose object.json has bindings (benchmark.common.asset_rows, '<prefix>_<frame>')."""
    soap = description(SOAP_ASSET)["frames"]["outlet"]
    out = {}
    for inst, asset in FRAMED.items():
        for key, f in description(asset)["frames"].items():
            out[f"{inst}/{key}"] = dict(f, body=f"{inst}_{f['body']}")
    out["wash_soap/outlet"] = dict(soap, body="wash_soap_head")
    out.update(hang_frames())
    out["hook_rain_twin"] = dict(
        body="shower_column_head", pos=[0.0, 0.0, 0.0]
    )  # the parked twin shares the jointed head's frame
    # library.bathroom_water: WC bowl water surface, concealed cistern behind the plate, the shower area for FloorDrain
    out["shower_mount/face"] = landing_surface_frame()
    for key, f in description("grab_bar_suction")["frames"].items():
        out[f"shower_handle_{key}"] = dict(f, body=f"shower_handle_{f['body']}")
    out["toilet_bowl_opening"] = dict(body="toilet_pan", pos=[0.0, -0.412, 0.42], quat=[1, 0, 0, 0])
    out["wc_flush_plate_tank_opening"] = dict(body="wc_flush_plate_plate", pos=[-0.08, 0.0, 0.10], quat=[1, 0, 0, 0])
    out["s04_shower_zone"] = dict(body="world", pos=list(SHOWER_ZONE["centre"]), quat=[1, 0, 0, 0])
    for obj, names in _instances().items():  # functional objects: "<instance>_<frame>" as S01 registers them
        if obj in FUNC_FRAMED:
            for inst in names:
                for key, f in description(obj)["frames"].items():
                    out[f"{inst}_{key}"] = dict(f, body=f"{inst}_{f['body']}")
    if model is not None:
        out.update({k: v for k, v in asset_rows(model, exclude=exclude)[1].items() if k not in out})
    return out


# ---- functional objects: S01's mechanisms on S04's own instances, found by object in the layout table
# (fill instance names are stable but positional, so the bindings never hard-code them)
FUNC_FRAMED = {
    "wet_wipes_2",
    "tissue_box",
    "hearing_aid_case",
    "glasses_case",
    "blister_card",
    "blister_box",
    "blister_box_drawer",
    "lotion_pump",
    "pump_bottle_counter",
    "paper_towel_dispenser",
}


def _instances():
    from . import room

    out = {}
    for r in room.layout()["rows"]:
        if "object" in r and r.get("name"):
            out.setdefault(r["object"], []).append(r["name"])
    return out


def _root(model, prefix):
    """The root body of an instance (its world child whose name starts with <prefix>_)."""
    for b in range(1, model.nbody):
        n = model.body(b).name
        if n.startswith(prefix + "_") and int(model.body_parentid[b]) == 0:
            return n
    return None


def functional(model):
    """Bindings of the functional items (each is skipped if its parts are not in the model)."""
    from robocare.behaviors.library import bathroom_water, care_aids, rehabilitation

    has_b = lambda n: room_view.name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) >= 0
    has_j = lambda n: room_view.name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0
    inst = _instances()
    first = lambda obj: (inst.get(obj) or [None])[0]
    out = []
    # wet wipes by the WC (side cabinet) and the WC shelf's tissue box: 60 sheets each, pulled one at a time from the slot (SheetDispenser;
    # the wipes' flip lid is a CaseLid)
    for obj, name in (("wet_wipes_2", "wipes"), ("tissue_box", "tissue_box")):
        P = first(obj)
        if P and has_b(f"{P}_s0_sheet"):
            out += devices.bindings_dispenser(obj, P=P, name=name, count=60)
    # blister card (mirror cabinet pill drawer) with 10 tablets; the press (vanity bottom drawer) pops them
    card, press = first("blister_card"), first("blister_box")
    if card and has_b(f"{card}_p0_pill"):
        out += devices.bindings_blister(
            card, press=press if press and has_b(f"{press}_plunger") else None, name="blister_pop"
        )
    # the pocket radio on the WC shelf (battery, no cord): red power key, 12-step volume knob
    if has_j("f_wc_shelf_2_power") and has_j("f_wc_shelf_2_volume"):
        out += [
            dict(
                name="f_wc_shelf_2_power",
                type="SpringReturnButton",
                bind=dict(joint="f_wc_shelf_2_power"),
                params=dict(force=4.5),
            ),
            dict(
                name="f_wc_shelf_2_volume_hold",
                type="JointFriction",
                bind=dict(frictionloss=["f_wc_shelf_2_volume"]),
                params=dict(value=0.08),
            ),
            dict(
                name="f_wc_shelf_2_volume",
                type="DetentIndex",
                bind=dict(joint="f_wc_shelf_2_volume"),
                params=dict(count=12),
            ),
            dict(
                name="radio",
                type="OnOffAppliance",
                bind=dict(
                    button="f_wc_shelf_2_power.press_count",
                    volume="f_wc_shelf_2_volume.angle_deg",
                    at="f_wc_shelf_2_body",
                ),
                params=dict(
                    watts=3,
                    sound_on="",
                    sound_off="",
                    sound_running="radio",
                    sound_period_s=5,
                    running_db=65,
                    running_db_min=35,
                    volume_max=270,
                ),
            ),
        ]
    # extractor fan over the shower on its own rocker (hardwired: no socket, always powered)
    if has_j("fan_switch_rocker0") and has_j("bath_fan_blades"):
        out.extend(rocker_switch("bath_fan_switch", "fan_switch_rocker0", False, WALL_ROCKER_TORQUE))
        out.append(
            dict(
                name="bath_fan",
                type="OnOffAppliance",
                bind=dict(
                    switch=["bath_fan_switch.on"],
                    spin_force="bath_fan_blades",
                    spin_vel="bath_fan_blades",
                    at="bath_fan_body",
                ),
                params=dict(
                    rpm=1500.0,
                    watts=8.0,
                    gain=0.005,
                    torque_max=0.05,
                    sound_on="",
                    sound_off="",
                    sound_running="fan",
                    sound_period_s=5.0,
                    running_db=40.0,
                    running_db_min=40.0,
                ),
            )
        )
    # body lotion pump (mirror cabinet): pump press doses (library.care_aids DosePump, no lock)
    P = first("lotion_pump")
    if P and has_j(f"{P}_press"):
        out.append(
            dict(
                name="lotion_pump",
                type="DosePump",
                bind=dict(pump=f"{P}_press", outlet=f"{P}_spout", stream=f"{P}_stream"),
                params=dict(dose_l=0.002, volume_l=0.25, kind="lotion"),
            )
        )
    # dose-counter pump bottle on the vanity deck (library.care_aids): lock twist, pump, counter wheel
    P = first("pump_bottle_counter")
    if P and has_j(f"{P}_pump"):
        lock, pump = care_aids.bindings_pump_bottle(P=P, name="pump_counter")
        twist = lock["bind"].pop("damping")
        out.extend(
            (
                lock,
                dict(
                    name="pump_counter_lock_damper",
                    type="S04RailDamper",
                    bind=dict(joint=twist, damping=twist, on="pump_counter_lock.on"),
                    params=dict(torque=lock["params"]["torque"], on_side=lock["params"]["on_side"]),
                ),
                pump,
            )
        )
    # wall paper towel dispenser (S01's): towels counted, refill with the cover open
    P = first("paper_towel_dispenser")
    if P and has_j(f"{P}_cover"):
        out.append(
            dict(
                name="paper_towel",
                type="S04PaperTowel",
                bind=dict(access={"box": f"{P}_access"}, lids={"box": f"{P}_cover"}, sheet=f"{P}_sheet"),
                params=dict(compartments={"box": {"paper towel": 200}}),
            )
        )
    # two-compartment pedal sorting bin at the WC: soft-close on both lids
    P = first("sorting_bin_pedal")
    if P and has_j(f"{P}_lid_l"):
        out += bathroom_water.bindings_sortbin(P=P, name="sortbin")
    # folding reacher by the east wall: trigger and jaws grip what the old person dropped
    P = first("reacher_folding")
    if P and has_j(f"{P}_trigger"):
        items = {}
        for obj in ("slipper_left", "slipper_right", "towel_crumpled_3", "reading_glasses"):
            for n in inst.get(obj, [obj] if obj == "reading_glasses" else []):
                r = _root(model, n)
                if r:
                    items[obj.replace("_c16", "")] = r
        out += rehabilitation.bindings_grabber(P=P, items=items, name="reacher")
    # the casement window (win_s04_w): handle and restrictor detents, an open reader per sash, as S02 / S03 / S05 bind theirs
    out += [b for b, _ in devices.bindings_window(model, "win_s04_w")]
    return out


def hang_frames():
    """The hook frame of each hung thing (layout weld rows hang_<inst>, body1 = the host's body): where the item's origin hangs, in
    the host body's frame (the host rows are raw and fixed, their root body at the row's pose), so taking the item off and bringing
    its origin back within the Hanging tolerance hangs it again."""
    import math
    import re

    from . import room

    rows = room.layout()["rows"]
    by_name = {r.get("name"): r for r in rows if "object" in r}
    out = {}
    for r in rows:
        m = re.match(r'<weld name="hang_([^"]+)" body1="([^"]+)" body2="([^"]+)"', r.get("xml", ""))
        if not m:
            continue
        inst, b1 = m.group(1), m.group(2)
        host = next((h for n, h in by_name.items() if n and b1.startswith(n + "_")), None)
        item = by_name.get(inst)
        if host is None or item is None:
            continue
        hx, hy, hz, yaw = host["xy"][0], host["xy"][1], host.get("z", 0.0), math.radians(host.get("yaw", 0.0))
        px, py, pz = item["pose"][:3]
        dx, dy = px - hx, py - hy
        out[f"hook_{inst}"] = dict(
            body=b1,
            pos=[
                round(math.cos(yaw) * dx + math.sin(yaw) * dy, 5),
                round(-math.sin(yaw) * dx + math.cos(yaw) * dy, 5),
                round(pz - hz, 5),
            ],
        )
    return out


CATCHES = (
    [(f"linen_cabinet_door_{d}", 1.2, 0.02) for d in ("le", "lw", "ue", "uw", "te", "tw")]
    + [(f"side_cabinet_door_{d}", 1.2, 0.02) for d in ("l", "u")]
    + [("mirror_cabinet_door", 2.8, 0.02)]  # one rounded-mirror door (west hinge); 0.8 held 1.1 N at 700 mm
    + [(f"wc_unit_door_{d}", 1.2, 0.02) for d in ("w", "e")]  # walnut WC unit
    # the WC fold-down bar's parking catch: parked up (fold 0) it is held by a spring catch over the first 0.05 rad, up to
    # 4 N m (about 6 N at the free end, 0.665 m out); pushed past it, the bar lets go and falls to its down stop (90 deg)
    + [("wc_bar_fold_fold", 4.0, 0.05)]
    + [
        (j, 4.0, 0.006)
        for j in (
            "linen_cabinet_drawer_a",
            "linen_cabinet_drawer_b",
            "mirror_cabinet_pill_drawer",
            "vanity_drawer_top",
            "vanity_drawer_bottom",
        )
    ]
)


def make(model, lighting_mode, preset=None, *, exclude=()):
    """The binding list for the room as built."""
    out = devices.bindings_wheelchair("wheelchair", cushion="wheelchair_cushion")
    door = dict(name="door_bath", type="Latch", bind=dict(door="bath_door_door"))
    if all(
        room_view.name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
        for name in ("bath_door_lever", "bath_door_latch")
    ):
        door["type"] = "S04BathroomDoor"
        door["bind"].update(lever="bath_door_lever", bolt="bath_door_latch")
    out.append(door)
    # library.bathroom_water on S04's own pieces: WC flush + soft-close seat and lid, shower floor drain,
    # pedal-bin soft-close lid
    if room_view.name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wc_flush_plate_btn_full") >= 0:
        out.extend(
            (
                dict(
                    name="wc_tank",
                    type="LiquidContainer",
                    bind=dict(opening="wc_flush_plate_tank_opening"),
                    params=dict(
                        capacity_l=7.0,
                        radius=0.12,
                        height=0.16,
                        volume_l=6.0,
                        temp_c=15.0,
                        c_dry=6000.0,
                        loss_w_per_k=1.0,
                        q_max=0.5,
                    ),
                ),
                dict(
                    name="wc_bowl",
                    type="LiquidContainer",
                    bind=dict(opening="toilet_bowl_opening", lid="toilet_lid"),
                    params=dict(
                        capacity_l=6.5,
                        radius=0.14,
                        height=0.107,
                        volume_l=1.6,
                        temp_c=18.0,
                        c_dry=8000.0,
                        loss_w_per_k=1.0,
                        q_max=0.5,
                        lid_tol=0.08,
                    ),
                ),
                dict(
                    name="wc",
                    type="ToiletFlush",
                    bind=dict(btn_full="wc_flush_plate_btn_full", btn_half="wc_flush_plate_btn_small"),
                    params=dict(
                        tank="wc_tank", bowl="wc_bowl", tank_full_l=6.0, resid_l=0.8, seal_l=1.6, full_l=4.5, half_l=3.0
                    ),
                ),
                dict(
                    name="wc_seat",
                    type="SoftClose",
                    bind=dict(joint="toilet_seat", vel="toilet_seat", damping="toilet_seat"),
                    params=dict(close_damping=2.6, open_damping=0.05),
                ),
                dict(
                    name="wc_lid",
                    type="SoftClose",
                    bind=dict(joint="toilet_lid", vel="toilet_lid", damping="toilet_lid"),
                    params=dict(close_damping=2.2, open_damping=0.05),
                ),
            )
        )
    if room_view.name2id(model, mujoco.mjtObj.mjOBJ_BODY, "shower_drain_grate") >= 0:
        hair = (
            {"hair": "hair_clump_clump"}
            if room_view.name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hair_clump_clump") >= 0
            else {}
        )
        out.extend(
            (
                dict(
                    name="shower_grate",
                    type="LiquidContainer",
                    bind=dict(opening="shower_drain/grate"),
                    params=dict(capacity_l=0.39, radius=0.05, height=0.05, drain=True),
                ),
                dict(
                    name="shower_floor",
                    type="FloorDrain",
                    bind=dict(zone="s04_shower_zone", grate="shower_drain/grate", **({"hair": hair} if hair else {})),
                    params=dict(
                        half_x=SHOWER_ZONE["half_x"],
                        half_y=SHOWER_ZONE["half_y"],
                        grate_hx=0.035,
                        grate_hy=0.300,
                        hold_l=3.0,
                        clog_lps=0.01,
                    ),
                ),
            )
        )
    if room_view.name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "f_floor_0_lid_hinge") >= 0:
        out.append(
            dict(
                name="bin_soft",
                type="SoftClose",
                bind=dict(joint="f_floor_0_lid_hinge", vel="f_floor_0_lid_hinge", damping="f_floor_0_lid_hinge"),
                params=dict(close_damping=0.35, open_damping=0.12),
            )
        )
    # the suction grab bar on the landing tile (two independent SuctionCup actuators)
    if room_view.name2id(model, mujoco.mjtObj.mjOBJ_BODY, "shower_handle_bar") >= 0:
        from robocare.behaviors.library import load_bearing_aids

        out.extend(
            load_bearing_aids.bindings_suction_bar(
                "shower_handle",
                surfaces={"landing": "shower_mount/face"},
                surface_specs={"landing": LANDING_SURFACE},
                name="shower_handle",
            )
        )
    # closed detent on every cabinet door and drawer: a magnetic catch holds each shut against small nudges
    # (doors 1.2 N m within 0.02 rad, drawers 4 N within 6 mm); a deliberate pull lets go
    for j, torque, rng in CATCHES:
        if room_view.name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) >= 0:
            out.append(
                dict(
                    name=f"catch_{j}",
                    type="Latch",
                    bind=dict(door=j, door_spring=j),
                    params=dict(magnet_torque=torque, magnet_range=rng, closed="lo"),
                )
            )
    if room_view.name2id(model, mujoco.mjtObj.mjOBJ_JOINT, NIGHT_ROCKER) >= 0:
        out.extend(
            rocker_switch(
                "bath_night_switch", NIGHT_ROCKER, lighting_mode == "night", SMALL_ROCKER_TORQUE["bath_night"]
            )
        )
        out.append(
            dict(
                name="bath_night_light",
                type="Lamp",
                bind=dict(switch=["bath_night_switch.on"], light=NIGHT_GLOW),
                params=dict(zones={"bath": 0.5}),
            )
        )
    # wall switches by the slider (kit double rocker: main circuit, mirror lights) and the path light's rocker: each rocker starts on
    # the side its circuit's presets give for this lighting mode, so the picture and the behaviour state agree from step 0
    from . import room

    lights = room.rows("light")
    for circuit, joint in CIRCUITS.items():
        if room_view.name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint) < 0:
            continue
        mine = [r for r in lights if r.get("switch") == circuit]
        on = any(
            room.light_on(r, lighting_mode, preset) > 0 for r in mine
        )  # the opening's preset (lights.json) or the time
        if circuit != "rail_heat":
            torque = SMALL_ROCKER_TORQUE[circuit] if circuit in LIGHT_ROCKERS else WALL_ROCKER_TORQUE
            out.extend(rocker_switch(f"{circuit}_switch", joint, on, torque, ROCKER_ON_SIDE.get(circuit, "hi")))
        else:
            out.extend(rail_switch("rail_heat_switch", joint, on))
            meta = description("rail_towel_heated")
            rail = meta["bodies"]["rail"]
            # Estimate 500 J/(kg K) for stainless steel and 10 W/(m² K) for combined
            # convection and radiation across the bare tubes. Sizes are radius and half-length in m.
            area = sum(4 * math.pi * p["size"][0] * p["size"][1] for p in rail["prims"] if p["type"] == "cylinder")
            out.append(
                dict(
                    name="towel_rail",
                    type="S04RailHeat",
                    bind=dict(switch="rail_heat_switch.on"),
                    params=dict(
                        watts=meta["heating"]["watts"], capacity=rail["mass"] * 500.0, loss=area * 10.0, initial_on=on
                    ),
                )
            )
        for r in mine:
            # illuminance added to the bath zone at full brightness: lumens x utilisation 0.5 / 10.5 m2
            out.append(
                dict(
                    name=r["light"],
                    type="Lamp",
                    bind=dict(switch=[f"{circuit}_switch.on"], light=r["light"]),
                    params=dict(zones={"bath": round(float(r["lumens"]) * 0.5 / 10.5, 1)}),
                )
            )
    out.extend(
        (
            dict(
                name="daily_soap",
                type="S04HandSoap",
                bind=dict(
                    press="wash_soap_press", twist="wash_soap_twist", outlet="wash_soap/outlet", stream=SOAP_STREAM
                ),
            ),
            # the press stopper (click-clack) and the basin with its lever tap; the water body vt_water of the vanity
            dict(
                name="vanity_stopper_latch",
                type="PushLatch",
                bind=dict(door="vanity_stopper", door_range="vanity_stopper", door_spring="vanity_stopper"),
                params=dict(
                    over=0.002,
                    eject=0.010,
                    push_torque=4.0,
                    hold_torque=8.0,
                    eject_torque=3.0,
                    tol=0.001,
                    open_tol=0.004,
                ),
            ),
            dict(
                name="vanity_basin",
                type="S04VanityBasin",
                bind=dict(
                    swivel="tap_swivel",
                    lift="tap_lift",
                    plug="vanity_stopper",
                    mouth="vanity/opening",
                    outlet="tap/outlet",
                    load="vanity_stopper",
                    level="vanity_water",
                    water="vanity_water",
                ),
            ),
            dict(
                name="rinse_tumbler",
                type="LiquidContainer",
                bind=dict(opening="rinse_tumbler/opening"),
                params={k: v for k, v in description("tumbler_rinse_celadon")["liquid"].items() if k != "opening"},
            ),
            # the thermostatic column: 38 C stop with the red button, flow lever / diverter, hand shower dock
            dict(
                name="shower",
                type="S04ThermoShower",
                bind=dict(
                    dial="shower_column_dial",
                    button="shower_column_button",
                    lever="shower_column_lever",
                    head="shower_column/head_spray",
                    hand="shower_hand/spray",
                    dock="shower_hand/dock",
                    cradle="shower_column/cradle",
                    dial_range="shower_column_dial",
                ),
            ),
        )
    )
    if (
        room_view.name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "shower_column_head_turn") >= 0
        and room_view.name2id(model, mujoco.mjtObj.mjOBJ_BODY, "shower_head_twin_head") >= 0
    ):
        # the rain head unscrews from its drop (c55 descale): 3 turns, then the free twin takes over
        out.append(
            dict(
                name="rain_head_thread",
                type="ThreadedCap",
                bind=dict(
                    turn="shower_column_head_turn",
                    cap="shower_column_head",
                    base="shower_column_bar",
                    free="shower_head_twin_head",
                    cap_collide="shower_column_head",
                    free_collide="shower_head_twin_head",
                    free_qpos="shower_head_twin_head_free",
                    turn_qpos="shower_column_head_turn",
                    rise_spring="shower_column_head_rise",
                    rise_range="shower_column_head_rise",
                ),
                params=dict(
                    turns=3.0, pitch=0.0015, rise_stiffness=2000.0, tol=0.008, tol_deg=20.0, rise_margin=0.0001
                ),
            )
        )
    # hung things (towels on the heated rail, the hand towel and the cardigan on hooks): a breakable weld each (layout hang_<inst>);
    # they come off when lifted and hang again when brought back to the hook (S01 / S03 pattern, lift 4 N)
    hooks = hang_frames()
    for e in range(model.neq):
        en = model.equality(e).name
        hooks.setdefault("hook_rain_twin", None)
        if (
            en.startswith("hang_")
            and f"hook_{en[5:]}" in hooks
            and int(model.eq_type[e]) == int(mujoco.mjtEq.mjEQ_WELD)
        ):
            out.append(
                dict(
                    name=en,
                    type="Hanging",
                    bind=dict(
                        force=en,
                        loop=model.body(model.eq_obj2id[e]).name,
                        hooks=[f"hook_{en[5:]}"],
                        weld=en,
                        capture=en,
                    ),
                    params=dict(lift_force=4.0, hold_s=0.15),
                )
            )

    # the pull cords call (spring-return pull switch); the towel rail is warm while its rocker is on (rail_heat circuit)
    def has_joint(j):
        return room_view.name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) >= 0

    call = {}
    for cord in ("cord_wc", "cord_shower"):
        if has_joint(f"{cord}_pull"):
            call[cord] = f"{cord}_call.pressed"
    # call system (bound the way S01 binds its own): a pull on either cord, or the panel's call key or
    # short cord, raises a call; the panel's cancel key resets it; the panel's red LED is the in-room indicator. The keys carry their
    # own return springs in the asset, so the bindings only read them. S04 has no corridor-side light (the slider opens into S01,
    # whose CallSystem drives its corridor_door_light).
    P = "bath_call_panel"
    if has_joint(f"{P}_panel_call") and has_joint(f"{P}_panel_cancel"):
        for k, j in (("call", "panel_call"), ("cancel", "panel_cancel"), ("pull", "pull_cord")):
            if has_joint(f"{P}_{j}"):
                out.append(dict(name=f"{P}_{k}", type="SpringReturnButton", bind=dict(joint=f"{P}_{j}")))
        call["panel"] = f"{P}_call.pressed"
        if has_joint(f"{P}_pull_cord"):
            call["panel_pull"] = f"{P}_pull.pressed"
        out.append(
            dict(
                name="bath_call",
                type="CallSystem",
                bind=dict(call=call, cancel={"panel": f"{P}_cancel.pressed"}, indicators=[f"{P}_led_call"]),
            )
        )
    # privacy hook lock of the slider (the same detent S01 binds): two positions, 0 = vacant,
    # 90 deg = occupied
    # hinged door: the privacy thumb-turn (0 = vacant, 90 deg = locked: its bolt drops into the strike pocket, a contact
    # lock); the same detent and observable name as the slider's hook lock. The door's latch is the asset's own geometric latch
    # (lever cam -> spring bolt), so door_bath stays an observer (open / latched) without a bolt of its own.
    if has_joint("bath_door_privacy"):
        out.append(
            dict(
                name="door_bath_lock",
                type="StopDetent",
                bind=dict(joint="bath_door_privacy", spring="bath_door_privacy", damping="bath_door_privacy"),
                params=dict(stops=[0.0, 1.5707963], labels=["vacant", "occupied"], torque=0.15),
            )
        )
    elif has_joint("bath_door_lock"):
        out.append(
            dict(
                name="door_bath_lock",
                type="StopDetent",
                bind=dict(joint="bath_door_lock", spring="bath_door_lock", damping="bath_door_lock"),
                params=dict(stops=[0.0, 1.5707963], labels=["vacant", "occupied"], torque=0.15),
            )
        )
    out.extend(functional(model))
    # ---- keys own a 3.5 N return spring (the call panel's own springs press at 1-2 N; the pull cords keep
    # the asset's cord spring), flip lids hold >= 2 N at the edge
    # every placed object's own behaviours, from its object.json (the lotion pump's screw cap: the head cannot be pressed with the
    # cap on), except the rows the room binds itself (benchmark.common.asset_rows; their frames come with frames(model))
    out += asset_rows(model, out, exclude=exclude)[0]
    from robocare.behaviors.devices import tune_keys

    tune_keys(out, keep=("pull", "cord"))
    for j, v in (
        ("f_mc_shelf1_e_1_lid", 0.14),  # hearing case 70 mm
        ("f_floor_3_zero_ring", 0.08),
    ):  # bathroom scale zero ring
        if has_joint(j):
            out.append(dict(name=f"{j}_hold", type="JointFriction", bind=dict(frictionloss=[j]), params=dict(value=v)))
    return device_rows(out)


def bind(m, d, loc, ctx):
    from . import room

    opening = ctx.get("opening", "wheelchair")
    lights = ctx.get("lights") if isinstance(ctx.get("lights"), str) else room.openings().get(opening, {}).get("lights")
    mode = room.lighting_mode(ctx.get("time", "day"))
    exclude = loc.get("instances", ())
    named = frames(m, exclude=exclude)
    if ctx.get("home"):
        from benchmark.home.openings.starts import xyz

        # The floor is attached to world, so it does not follow a translated fixture.
        zone = named["s04_shower_zone"]
        zone["pos"] = xyz("s04", zone["pos"])
    return (
        make(m, mode, lights, exclude=exclude),
        named,
        {"clock": {"start": "06:50"}, "liquid": {}, "light": {"zones": ["bath"]}},
    )
