"""Behaviour bindings of S03 (src/robocare/behaviors): which device behaviour drives which joints, and the named frames and fields.

Each delivered device adds its bindings here (the S01 pattern: benchmark/s01/bindings.py make()); bindings whose joints are not in
the model are skipped and listed, so an opening without a device still builds.

Shell fixtures (benchmark/home/shell; instance names `shell_<opening id>` and `shell_<switch id>[_<i>]`):
- doors and sliders: a Latch with only the door joint bound reads the open state (S01 pattern). The latch bolts, the entry door's
  deadbolt and the balcony slider's flush bolt are real parts that hold by contact, so no behaviour bolt is added on top;
- the entry door's deadbolt thumb-turn gets the kit's StopDetent (the click at 0 and 90 deg);
- switch plates: one BistableRocker per rocker, a SpringReturnButton on the dimmer's push stem; each light row the shell's wiring
  names gets a Lamp bound to its switch (the light must be a row of the room's layout).
"""

import math

import mujoco

from benchmark.common import asset_rows, device_rows
from benchmark.objects import tv  # noqa: F401  (register the Intercom and S03Television behaviour types)
from benchmark.objects.lounge import indicators, intercom  # noqa: F401
from benchmark.objects.lounge.tea import tea_set
from benchmark.shared.keypad import feedback
from benchmark.shared.table_radio import radio_bindings
from robocare.names import has

INTERCOM = "shell_intercom"  # instance names given by the shell (shell.json devices)
FRONT_DOOR = "shell_front_door"  # the kit-b entry door placed by the shell
DOORS = {
    "shell_front_door": "door",
    "shell_door_s05": "door",
    "shell_door_s06": "door",
    "shell_door_s01": "door",
    "shell_balcony_slider": "door",
    "shell_kitchen_opening": "leaf0",
    "shell_win_s03_foyer": "sash0",
}
# Lamp zones: the night strips add ~1 lx (a walking light, not a reading light). S03's light field
# has the one zone "room" (the whole home's living / foyer zones do not exist here; BindingError otherwise)
LAMP_ZONES = {"night_lights": {"room": 1.0}, "night_lights_foyer": {"room": 1.0}}
# battery lamps with a button on the lamp: instance -> (button joint, emitter target)


def make(model, data, lights=None, wiring=None, *, exclude=()):
    """(behaviours, frames, fields) for robocare.behaviors.World. lights: names of the room's light rows; wiring: the shell's switch map
    (shell meta["wiring"]: {switch id: [(instance, rocker joint or 'push', [light names])]})."""
    m = model
    B, frames = tea_set(m)
    _entry_and_furniture(data, m, B, frames)
    _appliances(m, B, frames)
    # ---- switches and lamps
    lights = set(lights or ())
    _household_devices(m, B, frames)
    dim_of = _light_switches(lights, wiring, m, B)
    _power_and_radios(lights, exclude, m, B, dim_of)
    tower = any(m.body(i).name.startswith(AC + "_") for i in range(m.nbody))
    rows, fr, _ = asset_rows(m, B, exclude=exclude, subs={"{AC}": AC + "_"} if tower else None)
    B += rows
    feedback(B, "mu_bay_old_phone")
    frames.update({k: v for k, v in fr.items() if k not in frames})
    # fields: the washer (and the fan heater, the tap) need liquid and heat
    fields = {"liquid": {}, "heat": {}} if has(m, "joint", "bal_washer_drum") else {}
    _tune_controls(m, B)
    return device_rows(B), frames, fields


def _entry_and_furniture(data, m, B, frames):
    keys = [k for k in ("key_talk", "key_unlock", "key_monitor") if has(m, "joint", f"{INTERCOM}_{k}")]
    for k in keys:  # the keys have their own return springs: the behaviour only reads them
        B.append(
            dict(
                name=f"intercom_{k}",
                type="SpringReturnButton",
                bind=dict(joint=f"{INTERCOM}_{k}"),
                params=dict(force=2.5),
            )
        )
    if len(keys) == 3:
        bind = dict(
            talk="intercom_key_talk.press_count",
            unlock="intercom_key_unlock.press_count",
            monitor="intercom_key_monitor.press_count",
            screen=f"{INTERCOM}_intercom_screen",
            status_led=f"{INTERCOM}_intercom_status_led",
        )
        if has(m, "joint", f"{FRONT_DOOR}_latch"):
            bind.update(latch=f"{FRONT_DOOR}_latch", latch_spring=f"{FRONT_DOOR}_latch")
        B.append(
            dict(name="intercom", type="Intercom", bind=bind, params=dict(release_to="hi"))
        )  # kit-b door_entry: latch 0 = thrown (its spring), 15.5 mm = drawn in
    # ---- doors, sliders, the foyer window: open-state readers (the bolts are real parts)
    for inst, jn in DOORS.items():
        j = f"{inst}_{jn}"
        if has(m, "joint", j):
            B.append(dict(name=inst.replace("shell_", ""), type="Latch", bind=dict(door=j)))
    if has(m, "joint", f"{FRONT_DOOR}_deadbolt"):
        j = f"{FRONT_DOOR}_deadbolt"
        B.append(
            dict(
                name="front_door_deadbolt",
                type="StopDetent",
                bind=dict(joint=j, spring=j, damping=j),
                params=dict(stops=[0.0, math.pi / 2], labels=["open", "locked"], torque=0.15),
            )
        )
    # ---- laundry on the crank rack (S01 garments): each hangs by a breakable weld to the rack carrier (layout `hang_<name>`); the hook
    #      frame sits on the carrier where the hanger's hook is, so the garment comes off when lifted and can be hung back (S01 pattern)
    for e in range(m.neq):
        en = m.equality(e).name
        if (
            en.startswith("hang_")
            and int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_WELD)
            and m.body(m.eq_obj1id[e]).name == "crank_rack_carrier"
        ):
            c, it = m.eq_obj1id[e], m.eq_obj2id[e]
            rel = data.xmat[c].reshape(3, 3).T @ (data.xpos[it] - data.xpos[c])
            frames[f"hook_{en[5:]}"] = dict(
                body="crank_rack_carrier", pos=[float(v) for v in rel], quat=[1.0, 0.0, 0.0, 0.0]
            )
            B.append(
                dict(
                    name=en,
                    type="Hanging",
                    bind=dict(force=en, loop=m.body(it).name, hooks=[f"hook_{en[5:]}"], weld=en, capture=en),
                    params=dict(lift_force=4.0, hold_s=0.15),
                )
            )
    # ---- shoe-cabinet screen: magnetic catches and the drawer detent are rows in shoe_cabinet_screen's object.json
    # ---- living-room joinery and furniture: magnetic catches on doors, closed detents on drawers (S01 cabinet pattern)
    for inst, parts in (
        ("media_unit", (("door_l", 1.5, 0.035), ("door_r", 1.5, 0.035), ("drawer", 4.0, 0.006))),
        ("bookshelf", (("door_l", 2.5, 0.035), ("door_r", 2.5, 0.035))),
        ("curio", (("door_l", 1.5, 0.035), ("door_r", 1.5, 0.035), ("glass_l", 1.2, 0.035), ("glass_r", 1.2, 0.035))),
    ):
        for jn, torque, rng in parts:
            j = f"{inst}_{jn}"
            if has(m, "joint", j):
                B.append(
                    dict(
                        name=j,
                        type="Latch",
                        bind=dict(door=j, door_spring=j),
                        params=dict(magnet_torque=torque, magnet_range=rng),
                    )
                )


def _appliances(m, B, frames):
    # ---- television (power key + remote + on-screen menu) and the S01 remote placed in the room
    # ---- balcony utility tap (S03-73): the quarter-turn lever is the valve; water falls from the outlet into whatever is below
    if has(m, "joint", "utility_basin_lever"):
        fr = _frame(m, "utility_basin", "basin_utility_tap", "outlet")
        if fr:
            # The outlet projects 69 mm from the drain onto the bowl floor. Use a catchment inside
            # both inner walls (155 mm to the nearer pair); a higher cup still intercepts the stream.
            drain = _frame(m, "utility_basin", "basin_utility_tap", "drain")
            if drain:
                frames["utility_basin_drain"] = drain
                B.append(
                    dict(
                        name="utility_drain",
                        type="LiquidContainer",
                        bind=dict(opening="utility_basin_drain"),
                        params=dict(capacity_l=12.0, radius=0.15, height=0.175, drain=True),
                    )
                )
            frames["utility_tap_outlet"] = fr
            B.append(
                dict(
                    name="utility_tap",
                    type="Faucet",
                    bind=dict(outlet="utility_tap_outlet", valve="utility_basin_lever"),
                    params=dict(max_rate_lps=0.12, temp_c=15.0),
                )
            )
    # ---- balcony insect-screen leaf (S03-75): its slide joint is read by a Latch: open = drawn across the opening (q > 0), closed =
    #      parked beside it (q = 0, the rest state; no catch: rollers + friction)
    if has(m, "joint", "insect_screen_slide"):
        B.append(dict(name="insect_screen", type="Latch", bind=dict(door="insect_screen_slide")))
    # ---- the living room fan heater (room-specific filter tab, FanHeater and mode detent, always powered
    #      like every device). Frames of the asset under the instance prefix.
    FH = "living_fan_heater"
    if has(m, "joint", f"{FH}_mode"):
        from robocare.behaviors import devices
        from robocare.physics.asset import Asset

        for k, fr in Asset("fan_heater_2").meta.get("frames", {}).items():
            if has(m, "body", f"{FH}_{fr['body']}"):
                frames[f"{FH}_{k}"] = dict(body=f"{FH}_{fr['body']}", pos=fr["pos"], quat=fr.get("quat", [1, 0, 0, 0]))
        B.extend(devices.bindings_heater(P=FH, name="fan_heater", scan_idle=False))
    if has(m, "joint", "tv_power_key"):
        bind = dict(screen="tv_tv_screen", led="tv_tv_led", osd="tv_tv_osd", key="tv_key.press_count")
        fr = _frame(m, "tv", "tv_wall_55", "receiver")
        if fr:
            frames["tv_receiver"] = fr
            bind["receiver"] = "tv_receiver"
    rkeys = ["power", "mute", "vol_up", "vol_down", "ch_up", "ch_down", "menu", "up", "down", "ok", "back"]
    extra = [str(i) for i in range(10)] + ["input", "home", "left", "right"]
    rkeys += [k for k in extra if has(m, "joint", f"remote_tv_key_{k}")]
    if all(has(m, "joint", f"remote_tv_key_{k}") for k in rkeys):
        for k in rkeys:
            B.append(dict(name=f"remote_tv_{k}", type="SpringReturnButton", bind=dict(joint=f"remote_tv_key_{k}")))
        rb = dict(buttons={k: f"remote_tv_{k}.pressed" for k in rkeys})
        fr = _frame(m, "remote_tv", "remote_tv", "emitter")
        if fr:
            frames["remote_tv_emitter"] = fr
            rb["emitter"] = "remote_tv_emitter"
        B.append(dict(name="remote_tv", type="RemoteControl", bind=rb, params=dict(channel="tv")))


def _household_devices(m, B, frames):
    from robocare.behaviors.library import entry_and_porch, laundry_and_plants
    from robocare.physics.asset import Asset

    for P in (
        "big_button_phone_corded",
        "phone_handset_big_button",
        "key_lockbox_combination",
        "key_tagged_mailbox",
        "mailbox_wall_lockable",
        "stick_umbrella_tartan",
        "laundry_liquid_bottle_lavender",
        "dosing_cap_laundry_liquid",
        "tap_balcony_hose",
        "blood_pressure_monitor_arm",
        "blood_pressure_cuff_tubed",
        "rollator_four_wheel",
        "rollator_basket_hooked",
        "walking_cane_folding",
        "mahjong_case_leather",
        "mahjong_tray",
        "laundry_bag_mesh",
        "portable_ramp_folding",
    ):
        for k, fr in Asset(P).meta.get("frames", {}).items():  # the assets' frames under their instance prefix
            if has(m, "body", f"{P}_{fr['body']}"):
                frames[f"{P}_{k}"] = dict(body=f"{P}_{fr['body']}", pos=fr["pos"], quat=fr.get("quat", [1, 0, 0, 0]))
    if has(m, "joint", "big_button_phone_corded_hook"):
        B.extend(entry_and_porch.bindings_phone())
    if has(m, "body", "key_lockbox_combination_housing"):
        B.extend(
            entry_and_porch.bindings_keybox(
                keys={"mailbox": "key_tagged_mailbox_key"} if has(m, "body", "key_tagged_mailbox_key") else None
            )
        )
    if has(m, "body", "mailbox_wall_lockable_box"):
        letters = {
            k: f"{k}_sheet"
            for k in ("mail_water_bill", "mail_grocery_flyer", "mail_parcel_notice")
            if has(m, "body", f"{k}_sheet")
        }
        B.extend(
            entry_and_porch.bindings_mailbox(
                keys={"mailbox": "key_tagged_mailbox"} if has(m, "body", "key_tagged_mailbox_key") else {},
                letters=letters or None,
            )
        )
    if has(m, "body", "stick_umbrella_tartan_shaft"):
        B.extend(entry_and_porch.bindings_umbrella())
    from robocare.behaviors.library import vital_signs, walking_aids

    if has(m, "body", "tap_balcony_hose_" + "body") or has(m, "joint", "tap_balcony_hose_valve_spout"):
        B.extend(laundry_and_plants.bindings_tap())
    if has(m, "joint", "bal_washer_drum"):
        laundry = {"laundry_bag_mesh": "bag"} if has(m, "body", "laundry_bag_mesh_bag") else {}
        B.extend(
            laundry_and_plants.bindings_washer(
                "bal_washer",
                tap="tap_balcony_hose" if has(m, "joint", "tap_balcony_hose_valve_washer") else None,
                laundry=laundry or None,
                names=laundry_and_plants.NAMES_S03,
                geom=laundry_and_plants.WASHER_S03,
            )
        )
        B.append(
            dict(
                name="washer_floordrain",
                type="LiquidContainer",
                bind=dict(opening="bal_washer_drain_out"),
                params=dict(capacity_l=1000.0, radius=0.06, height=100.0, drain=True),
            )
        )  # the balcony floor drain behind the washer
    if has(m, "body", "blood_pressure_monitor_arm_body"):
        B.extend(vital_signs.bindings_bp())
    if has(m, "body", "rollator_four_wheel_seat"):
        B.extend(
            walking_aids.bindings_rollator(
                basket="rollator_basket_hooked" if has(m, "body", "rollator_basket_hooked_basket") else None
            )
        )
    if has(m, "body", "walking_cane_folding_" + "upper") or any(
        m.body(i).name.startswith("walking_cane_folding_") for i in range(m.nbody)
    ):
        B.extend(walking_aids.bindings_fold_cane())
    if has(m, "body", "portable_ramp_folding_half_a"):  # folded ramp on the porch, deployed onto the front-door step
        B.extend(walking_aids.bindings_ramp())
    if any(m.body(i).name.startswith("mahjong_case_leather_") for i in range(m.nbody)):
        from robocare.behaviors.library import living_room_aids

        tiles = {
            t: f"mahjong_tile_{t}_tile"
            for t in ("red_dragon", "green_dragon", "white_dragon", "east")
            if has(m, "body", f"mahjong_tile_{t}_tile")
        }
        B.extend(
            living_room_aids.bindings_mahjong(
                tiles, trays={"tray": "mahjong_tray"} if has(m, "body", "mahjong_tray_tray") else None
            )
        )
    if has(m, "body", "laundry_liquid_bottle_lavender_jug"):
        B.extend(laundry_and_plants.bindings_detergent())


def _light_switches(lights, wiring, m, B):
    switch_of = {}
    dim_of = {}
    for sid, gangs in (wiring or {}).items():
        for inst, jn, names in gangs:
            if jn == "push":
                j = f"{inst}_push"
                if not has(m, "joint", j):
                    continue
                for ln in names:
                    switch_of[ln] = ("button", f"{inst}_push.press_count")
                # the dimmer plate (shared_elec_plates switch_plate_dimmer): the knob's angle sets the level
                kj = f"{inst}_knob"
                if has(m, "joint", kj):
                    for ln in names:
                        dim_of[ln] = f"{inst}_knob_idx.angle_deg"
            else:
                j = f"{inst}_{jn}"
                if not has(m, "joint", j):
                    continue
                bn = f"{inst}_{jn}"
                B.append(
                    dict(
                        name=bn,
                        type="BistableRocker",
                        bind=dict(joint=j, spring=j, damping=j, frictionloss=j),
                        params=dict(initial="off", torque=0.06),
                    )
                )  # 2.5 N at 24.1 mm
                for ln in names:
                    switch_of[ln] = ("switch", [f"{bn}.on"])
    for ln, (kind, src) in sorted(switch_of.items()):
        if ln in lights:
            bind, params = {kind: src, "light": ln}, {}
            if ln in dim_of:
                bind["dim"] = dim_of[ln]
                params.update(dim_max=270.0, dim_min=0.1)
            if ln in LAMP_ZONES:
                params["zones"] = LAMP_ZONES[ln]
            B.append(dict(name=ln, type="Lamp", bind=bind, params=params))
    return dim_of


def _power_and_radios(lights, exclude, m, B, dim_of):
    # ---- electrical: window locks, call system, pocket radio
    # The two switched outlets have integral local indicators. There is no
    # connected load, and they do not switch nearby appliances.
    outlets = ("shell_socket_ac", "shell_socket_balcony")
    for outlet in outlets:
        j = outlet + "_rocker0"
        if has(m, "joint", j) and not any(row["name"] == j for row in B):
            B.append(
                dict(
                    name=j,
                    type="BistableRocker",
                    params=dict(initial="off", torque="band"),
                    bind=dict(joint=j, spring=j, damping=j, frictionloss=j),
                )
            )
    for j in [row["name"] for row in B if row["type"] == "BistableRocker"]:
        prefix = j.rsplit("_", 1)[0]
        lens = prefix + "_live_led" if prefix in outlets else j + "_led"
        B.append(dict(name=j + "_indicator", type="PlateIndicator", bind=dict(level=j + ".on", lens=lens)))
    if "pendant_main" in dim_of and "pendant_main" in lights:
        B.append(
            dict(
                name="dimmer_level_indicator",
                type="PlateIndicator",
                bind=dict(level="pendant_main.brightness", lens="shell_switch_panel_living_2_level_led"),
            )
        )
    from robocare.behaviors.devices import bindings_call_system, bindings_window

    for b_, _j in bindings_window(
        m, "shell_win_s03_foyer", name="win_s03_foyer"
    ):  # handles / bolts / restrictor detents + sash readers
        B.append(b_)
    if has(m, "joint", "s03_call_panel_panel_call") or has(m, "joint", "alarm_pendant_call_press"):
        for b_, _j in bindings_call_system(
            m, name="call", exclude=exclude
        ):  # panel keys, the alarm pendant, LED s03_call_panel_led_call
            B.append(b_)
    if has(m, "joint", "bs_pocket_radio_power"):
        B.append(
            dict(
                name="bs_pocket_radio_power",
                type="SpringReturnButton",
                bind=dict(joint="bs_pocket_radio_power"),
                params=dict(force=2.0),
            )
        )
        B.append(
            dict(
                name="bs_pocket_radio_volume",
                type="DetentIndex",
                bind=dict(joint="bs_pocket_radio_volume"),
                params=dict(count=12),
            )
        )
        B.append(
            dict(
                name="radio",
                type="OnOffAppliance",
                bind=dict(
                    button="bs_pocket_radio_power.press_count",
                    volume="bs_pocket_radio_volume.angle_deg",
                    at="bs_pocket_radio_body",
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
            )
        )
    if all(has(m, "joint", "mu_radio_" + part) for part in ("volume", "pointer", "tuning", "band")):
        B.extend(radio_bindings("mu_radio"))
    # every placed object's own behaviours, from its object.json (zipped bags, the tower AC and its remote, the washer, the utility
    # cabinet), except the rows the room binds itself (benchmark.common.asset_rows). {AC} is the tower AC's prefix (the AC remote's
    # channel and its LCD source); without the tower the remote's rows are left out (nothing to drive)


def _tune_controls(m, B):
    # ---- realistic actuation forces
    from robocare.behaviors.devices import tune_keys

    tune_keys(
        B, keep=("pull", "remote_tv_up", "remote_tv_down", "remote_tv_left", "remote_tv_right", "remote_tv_ok")
    )  # read-only keys own a 4.5 N spring (~2.7 N); the nav ring keys already press at 3-5 N
    for b in B:
        if (
            b.get("type") == "Latch"
            and b["name"].startswith("bal_utility_cabinet_door")
            and b.get("params", {}).get("magnet_torque", 0) < 1.8
        ):
            b["params"]["magnet_torque"] = 1.8  # 0.4 N m held 1.0-1.7 N at the 297 mm handle
    holds = [(j, 0.1) for j in ("bs_pocket_radio_volume",) if has(m, "joint", j)]
    holds += [(j, v) for j, v in (("mu_radio_volume", 0.08), ("mu_radio_tuning", 0.08)) if has(m, "joint", j)]
    have = {b["name"] for b in B}
    for j, v in holds:  # an asset that holds its own joint (its object.json row) keeps that row
        if f"{j}_hold" not in have:
            B.append(dict(name=f"{j}_hold", type="JointFriction", bind=dict(frictionloss=[j]), params=dict(value=v)))


# the tower AC's instance: its remote's templates name it as {AC}
AC = "living_ac_tower"


def _frame(m, inst, asset, fname):
    """An asset's named frame as a behaviour frame of instance inst ({body, pos, quat}); None when absent."""
    from robocare.physics.asset import Asset

    try:
        fr = Asset(asset).meta.get("frames", {}).get(fname)
    except Exception:
        return None
    if not fr or not has(m, "body", f"{inst}_{fr['body']}"):
        return None
    return dict(body=f"{inst}_{fr['body']}", pos=fr["pos"], quat=fr["quat"])


def bind(m, d, loc, ctx):
    return make(m, d, exclude=loc.get("instances", ()), lights=ctx.get("light_names"), wiring=ctx.get("wiring"))
