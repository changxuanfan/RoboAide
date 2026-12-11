"""Behaviour bindings of S03 (roboaide/behaviors): which device behaviour drives which joints, and the named frames and fields.

Each delivered device adds its bindings here (the S01 pattern: benchmark/s01/bindings.py make()); bindings whose joints are not in
the model are skipped and listed, so an opening without a device still builds.

Shell fixtures (benchmark/home/shell; instance names `shell_<opening id>` and `shell_<switch id>[_<i>]`):
- doors and sliders: a Latch with only the door joint bound reads the open state (S01 pattern). The latch bolts, the entry door's
  deadbolt and the balcony slider's flush bolt are real parts that hold by contact, so no behaviour bolt is added on top;
- the entry door's deadbolt thumb-turn gets the kit's StopDetent (the click at 0 and 90 deg);
- switch plates: one BistableRocker per rocker, a SpringReturnButton on the dimmer's push stem; each light row the shell's wiring
  names gets a Lamp bound to its switch (the light must be a row of the room's layout).
"""
import json
import math

import mujoco

from .devices import crank_rack, intercom, tv  # noqa: F401  (register the CrankRack, Intercom and S03Television behaviour types)

INTERCOM = "shell_intercom"                 # instance names given by the shell (shell.json devices)
BELL = "shell_door_bell_button"
FRONT_DOOR = "shell_front_door"             # the kit-b entry door placed by the shell
DOORS = {"shell_front_door": "door", "shell_door_s05": "door", "shell_door_s06": "door", "shell_door_s01": "door",
         "shell_balcony_slider": "door", "shell_kitchen_opening": "leaf0", "shell_win_s03_foyer": "sash0"}
# living downlights: 8 kit downlights in two rocker groups; watts follow lumens from the old 14 W per 4050 lm half
LAMP_W = {**{f"downlights_living_w_{i}": 3.32 for i in range(1, 5)}, **{f"downlights_living_e_{i}": 3.8 for i in range(1, 5)}, "pendant_main": 35.0, "cove_living_n": 25.0, "foyer_downlight_console": 17.0,
          "foyer_downlight_bench": 20.0, "foyer_downlight_door": 24.0, "porch_lantern": 10.0, "balcony_ceiling": 20.0,
          "night_lights": 3.0, "night_lights_foyer": 2.5}
# Lamp zones: the night strips add ~1 lx (a walking light, not a reading light). S03's light field
# has the one zone "room" (the whole home's living / foyer zones do not exist here; BindingError otherwise)
LAMP_ZONES = {"night_lights": {"room": 1.0}, "night_lights_foyer": {"room": 1.0}}
# battery lamps with a button on the lamp: instance -> (button joint, emitter target)
BUTTON_LAMPS = {"side_lamp": ("side_lamp_button", "side_lamp_shade"), "reading_lamp": ("reading_lamp_foot_button", "reading_lamp")}


def _has(m, kind, name):
    return mujoco.mj_name2id(m, kind, name) >= 0


def make(model, data, lights=None, wiring=None):
    """(behaviours, frames, fields) for roboaide.behaviors.World. lights: names of the room's light rows; wiring: the shell's switch map
    (shell meta["wiring"]: {switch id: [(instance, rocker joint or 'push', [light names])]})."""
    m, J = model, mujoco.mjtObj.mjOBJ_JOINT
    B, frames = [], {}
    keys = [k for k in ("key_talk", "key_unlock", "key_monitor") if _has(m, J, f"{INTERCOM}_{k}")]
    for k in keys:                           # the keys have their own return springs: the behaviour only reads them
        B.append(dict(name=f"intercom_{k}", type="SpringReturnButton", bind=dict(joint=f"{INTERCOM}_{k}"), params=dict(force=2.5)))
    bell = _has(m, J, f"{BELL}_bell_button")
    if bell:
        B.append(dict(name="bell_push", type="SpringReturnButton", bind=dict(joint=f"{BELL}_bell_button"), params=dict(force=3.0)))
    if len(keys) == 3:
        bind = dict(talk="intercom_key_talk.press_count", unlock="intercom_key_unlock.press_count", monitor="intercom_key_monitor.press_count",
                    screen=f"{INTERCOM}_intercom_screen", status_led=f"{INTERCOM}_intercom_status_led")
        if bell:
            bind.update(bell="bell_push.press_count", ring_led=f"{BELL}_bell_ring_led")
        if _has(m, J, f"{FRONT_DOOR}_latch"):
            bind.update(latch=f"{FRONT_DOOR}_latch", latch_spring=f"{FRONT_DOOR}_latch")
        B.append(dict(name="intercom", type="Intercom", bind=bind, params=dict(release_to="hi")))      # kit-b door_entry: latch 0 = thrown (its spring), 15.5 mm = drawn in
    # ---- doors, sliders, the foyer window: open-state readers (the bolts are real parts)
    for inst, jn in DOORS.items():
        j = f"{inst}_{jn}"
        if _has(m, J, j):
            B.append(dict(name=inst.replace("shell_", ""), type="Latch", bind=dict(door=j)))
    if _has(m, J, f"{FRONT_DOOR}_deadbolt"):
        j = f"{FRONT_DOOR}_deadbolt"
        B.append(dict(name="front_door_deadbolt", type="StopDetent", bind=dict(joint=j, spring=j, damping=j),
                      params=dict(stops=[0.0, math.pi / 2], labels=["open", "locked"], torque=0.15)))
    # ---- balcony crank rack (the mechanism is real; this reads travel, height and turns)
    if _has(m, J, "crank_rack_carrier") and _has(m, J, "crank_rack_winch_crank"):
        B.append(dict(name="crank_rack", type="CrankRack", bind=dict(carrier="crank_rack_carrier", crank="crank_rack_winch_crank")))
    # ---- laundry on the crank rack (S01 garments): each hangs by a breakable weld to the rack carrier (layout `hang_<name>`); the hook
    #      frame sits on the carrier where the hanger's hook is, so the garment comes off when lifted and can be hung back (S01 pattern)
    for e in range(m.neq):
        en = m.equality(e).name
        if en.startswith("hang_") and int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_WELD) and m.body(m.eq_obj1id[e]).name == "crank_rack_carrier":
            c, it = m.eq_obj1id[e], m.eq_obj2id[e]
            rel = data.xmat[c].reshape(3, 3).T @ (data.xpos[it] - data.xpos[c])
            frames[f"hook_{en[5:]}"] = dict(body="crank_rack_carrier", pos=[float(v) for v in rel], quat=[1.0, 0.0, 0.0, 0.0])
            B.append(dict(name=en, type="Hanging", bind=dict(force=en, loop=m.body(it).name, hooks=[f"hook_{en[5:]}"], weld=en, capture=en),
                          params=dict(lift_force=4.0, hold_s=0.15)))
    # ---- shoe-cabinet screen: magnetic catches on the doors, a closed detent on the drawer (S01 cabinet pattern)
    # door catches 2.5 N m (about 6 N at the pull, 0.42 m from the hinge: a typical 3 kg magnetic catch near the hinge side)
    for jn, torque, rng in (("door_l", 2.5, 0.035), ("door_r", 2.5, 0.035), ("drawer", 4.0, 0.006)):
        j = f"shoe_cabinet_{jn}"
        if _has(m, J, j):
            B.append(dict(name=j, type="Latch", bind=dict(door=j, door_spring=j), params=dict(magnet_torque=torque, magnet_range=rng)))
    # ---- living-room joinery and furniture: magnetic catches on doors, closed detents on drawers (S01 cabinet pattern)
    for inst, parts in (("media_unit", (("door_l", 1.5, 0.035), ("door_r", 1.5, 0.035), ("drawer", 4.0, 0.006))),
                        ("bookshelf", (("door_l", 2.5, 0.035), ("door_r", 2.5, 0.035))), ("coffee_table", (("drawer", 2.0, 0.006),)),
                        ("curio", (("door_l", 1.5, 0.035), ("door_r", 1.5, 0.035), ("glass_l", 1.2, 0.035), ("glass_r", 1.2, 0.035)))):
        for jn, torque, rng in parts:
            j = f"{inst}_{jn}"
            if _has(m, J, j):
                B.append(dict(name=j, type="Latch", bind=dict(door=j, door_spring=j), params=dict(magnet_torque=torque, magnet_range=rng)))
    # ---- television (power key + remote + on-screen menu) and the S01 remote placed in the room
    # ---- balcony utility tap (S03-73): the quarter-turn lever is the valve; water falls from the outlet into whatever is below
    if _has(m, J, "utility_basin_lever"):
        fr = _frame(m, "utility_basin", "basin_utility_tap", "outlet")
        if fr:
            frames["utility_tap_outlet"] = fr
            B.append(dict(name="utility_tap", type="Faucet", bind=dict(outlet="utility_tap_outlet", valve="utility_basin_lever"),
                          params=dict(max_rate_lps=0.12, temp_c=15.0)))
    # ---- balcony insect-screen leaf (S03-75): its slide joint is read by a Latch: open = drawn across the opening (q > 0), closed =
    #      parked beside it (q = 0, the rest state; no catch: rollers + friction)
    if _has(m, J, "insect_screen_slide"):
        B.append(dict(name="insect_screen", type="Latch", bind=dict(door="insect_screen_slide")))
    # ---- the S01 fan heater placed in the living room (S01 asset reused unchanged; its own FanHeater + mode detent; battery powered
    #      like every device: bindings_heater's default battery source). Frames of the asset under the instance prefix.
    FH = "living_fan_heater"
    if _has(m, J, f"{FH}_mode"):
        from roboaide.behaviors import devices as types
        from roboaide.physics.asset import Asset
        for k, fr in Asset("fan_heater").meta.get("frames", {}).items():
            if _has(m, mujoco.mjtObj.mjOBJ_BODY, f"{FH}_{fr['body']}"):
                frames[f"{FH}_{k}"] = dict(body=f"{FH}_{fr['body']}", pos=fr["pos"], quat=fr.get("quat", [1, 0, 0, 0]))
        B.extend(types.bindings_heater(P=FH, name="fan_heater"))
    if _has(m, J, "tv_power_key"):
        B.append(dict(name="tv_key", type="SpringReturnButton", bind=dict(joint="tv_power_key"), params=dict(force=3.0)))
        bind = dict(screen="tv_tv_screen", led="tv_tv_led", osd="tv_tv_osd", key="tv_key.press_count")
        fr = _frame(m, "tv", "tv_wall_55", "receiver")
        if fr:
            frames["tv_receiver"] = fr
            bind["receiver"] = "tv_receiver"
        B.append(dict(name="tv", type="S03Television", bind=bind, params=dict(channels=["tv_news", "tv_weather"], start_on=False)))
    rkeys = ["power", "mute", "vol_up", "vol_down", "ch_up", "ch_down", "menu", "up", "down", "ok", "back"]
    if all(_has(m, J, f"remote_tv_key_{k}") for k in rkeys):
        for k in rkeys:
            B.append(dict(name=f"remote_tv_{k}", type="SpringReturnButton", bind=dict(joint=f"remote_tv_key_{k}")))
        rb = dict(buttons={k: f"remote_tv_{k}.pressed" for k in rkeys})
        fr = _frame(m, "remote_tv", "remote_tv", "emitter")
        if fr:
            frames["remote_tv_emitter"] = fr
            rb["emitter"] = "remote_tv_emitter"
        B.append(dict(name="remote_tv", type="RemoteControl", bind=rb, params=dict(channel="tv")))
    # ---- switches and lamps
    lights = set(lights or ())
    switch_of = {}
    # library.entry_and_porch and library.laundry_and_plants objects placed in S03 (rows named after their assets: the helpers' published-name defaults)
    from roboaide.behaviors.library import entry_and_porch, laundry_and_plants
    B_ = mujoco.mjtObj.mjOBJ_BODY
    from roboaide.physics.asset import Asset as _Asset
    for P in ("big_button_phone_corded", "phone_handset_big_button", "key_lockbox_combination", "key_tagged_mailbox", "mailbox_wall_lockable",
              "stick_umbrella_tartan", "laundry_liquid_bottle_lavender", "dosing_cap_laundry_liquid", "tap_balcony_hose",
              "blood_pressure_monitor_arm", "blood_pressure_cuff_tubed", "rollator_four_wheel", "rollator_basket_hooked", "walking_cane_folding",
              "mahjong_case_leather", "mahjong_tray", "laundry_bag_mesh", "portable_ramp_folding"):
        for k, fr in _Asset(P).meta.get("frames", {}).items():           # the assets' frames under their instance prefix
            if _has(m, B_, f"{P}_{fr['body']}"):
                frames[f"{P}_{k}"] = dict(body=f"{P}_{fr['body']}", pos=fr["pos"], quat=fr.get("quat", [1, 0, 0, 0]))
    if _has(m, J, "big_button_phone_corded_hook"):
        B.extend(entry_and_porch.bindings_phone())
    if _has(m, B_, "key_lockbox_combination_housing"):
        B.extend(entry_and_porch.bindings_keybox(keys={"mailbox": "key_tagged_mailbox_key"} if _has(m, B_, "key_tagged_mailbox_key") else None))
    if _has(m, B_, "mailbox_wall_lockable_box"):
        letters = {k: f"{k}_sheet" for k in ("mail_water_bill", "mail_grocery_flyer", "mail_parcel_notice") if _has(m, B_, f"{k}_sheet")}
        B.extend(entry_and_porch.bindings_mailbox(keys={"mailbox": "key_tagged_mailbox"} if _has(m, B_, "key_tagged_mailbox_key") else {}, letters=letters or None))
    if _has(m, B_, "stick_umbrella_tartan_shaft"):
        B.extend(entry_and_porch.bindings_umbrella())
    from roboaide.behaviors.library import vital_signs, walking_aids
    if _has(m, B_, "tap_balcony_hose_" + "body") or _has(m, J, "tap_balcony_hose_valve_spout"):
        B.extend(laundry_and_plants.bindings_tap())
    if _has(m, J, "bal_washer_drum"):
        laundry = {"laundry_bag_mesh": "bag"} if _has(m, B_, "laundry_bag_mesh_bag") else {}
        B.extend(laundry_and_plants.bindings_washer("bal_washer", tap="tap_balcony_hose" if _has(m, J, "tap_balcony_hose_valve_washer") else None,
                                      laundry=laundry or None, names=laundry_and_plants.NAMES_S03, geom=laundry_and_plants.WASHER_S03))
        B.append(dict(name="washer_floordrain", type="LiquidContainer", bind=dict(opening="bal_washer_drain_out"),
                      params=dict(capacity_l=1000.0, radius=0.06, height=100.0, drain=True)))     # the balcony floor drain behind the washer
    if _has(m, B_, "blood_pressure_monitor_arm_body"):
        B.extend(vital_signs.bindings_bp())
    if _has(m, B_, "rollator_four_wheel_seat"):
        B.extend(walking_aids.bindings_rollator(basket="rollator_basket_hooked" if _has(m, B_, "rollator_basket_hooked_basket") else None))
    if _has(m, B_, "walking_cane_folding_" + "upper") or any(m.body(i).name.startswith("walking_cane_folding_") for i in range(m.nbody)):
        B.extend(walking_aids.bindings_fold_cane())
    if _has(m, B_, "portable_ramp_folding_half_a"):          # folded ramp on the porch, deployed onto the front-door step
        B.extend(walking_aids.bindings_ramp())
    # the zipped bags bound as in S01 (the templates in each bag's description, {P} = instance prefix)
    for inst, asset in ZIPPED.items():
        meta = _Asset(asset).meta
        root = [k for k, b in meta["bodies"].items() if not b["parent"]][0]
        if _has(m, B_, f"{inst}_{root}"):
            for t in meta.get("bindings", ()):
                B.append(json.loads(json.dumps(t).replace("{P}", inst + "_")))
    if any(m.body(i).name.startswith("mahjong_case_leather_") for i in range(m.nbody)):
        from roboaide.behaviors.library import living_room_aids
        tiles = {t: f"mahjong_tile_{t}_tile" for t in ("red_dragon", "green_dragon", "white_dragon", "east") if _has(m, B_, f"mahjong_tile_{t}_tile")}
        B.extend(living_room_aids.bindings_mahjong(tiles, trays={"tray": "mahjong_tray"} if _has(m, B_, "mahjong_tray_tray") else None))
    if _has(m, B_, "laundry_liquid_bottle_lavender_jug"):
        B.extend(laundry_and_plants.bindings_detergent())
    dim_of = {}
    for sid, gangs in (wiring or {}).items():
        for inst, jn, names in gangs:
            if jn == "push":
                j = f"{inst}_push"
                if not _has(m, J, j):
                    continue
                B.append(dict(name=f"{inst}_push", type="SpringReturnButton", bind=dict(joint=j)))
                for ln in names:
                    switch_of[ln] = ("button", f"{inst}_push.press_count")
                # the dimmer plate (shared_elec_plates switch_plate_dimmer): the knob's angle sets the level
                kj = f"{inst}_knob"
                if _has(m, J, kj):
                    B.append(dict(name=f"{inst}_knob_idx", type="DetentIndex", bind=dict(joint=kj, vel=kj), params=dict(count=36)))
                    for ln in names:
                        dim_of[ln] = f"{inst}_knob_idx.angle_deg"
            else:
                j = f"{inst}_{jn}"
                if not _has(m, J, j):
                    continue
                bn = f"{inst}_{jn}"
                B.append(dict(name=bn, type="BistableRocker", bind=dict(joint=j, spring=j, damping=j, frictionloss=j), params=dict(initial="off", torque=0.06)))   # 2.5 N at 24.1 mm
                for ln in names:
                    switch_of[ln] = ("switch", [f"{bn}.on"])
    for ln, (kind, src) in sorted(switch_of.items()):
        if ln in lights:
            bind, params = {kind: src, "light": ln}, dict(watts=LAMP_W.get(ln, 10.0))
            if ln in dim_of:
                bind["dim"] = dim_of[ln]
                params.update(dim_max=270.0, dim_min=0.1)
            if ln in LAMP_ZONES:
                params["zones"] = LAMP_ZONES[ln]
            B.append(dict(name=ln, type="Lamp", bind=bind, params=params))
    # battery lamps switched on the lamp itself (lamp_table_2's >= 15 mm base button, floor_lamp_2's foot button)
    for inst, (bj, emitter) in BUTTON_LAMPS.items():
        if _has(m, J, bj):
            B.append(dict(name=f"{inst}_button", type="SpringReturnButton", bind=dict(joint=bj)))
            B.append(dict(name=inst, type="Lamp", bind=dict(button=f"{inst}_button.press_count", light=emitter),
                          params=dict(watts=5.0)))      # battery (Lamp's default socket)
    # ---- electrical: window locks, call system, pocket radio
    from roboaide.behaviors.devices import bindings_call_system, bindings_window
    for b_, _j in bindings_window(m, "shell_win_s03_foyer", name="win_s03_foyer"):   # handles / bolts / restrictor detents + sash readers
        B.append(b_)
    if _has(m, J, "s03_call_panel_panel_call") or _has(m, J, "alarm_pendant_call_press"):
        for b_, _j in bindings_call_system(m, name="call"):     # panel keys, the alarm pendant, LED s03_call_panel_led_call
            B.append(b_)
    if _has(m, J, "bs_pocket_radio_power"):
        B.append(dict(name="bs_pocket_radio_power", type="SpringReturnButton", bind=dict(joint="bs_pocket_radio_power"), params=dict(force=2.0)))
        B.append(dict(name="bs_pocket_radio_volume", type="DetentIndex", bind=dict(joint="bs_pocket_radio_volume"), params=dict(count=12)))
        B.append(dict(name="radio", type="OnOffAppliance",
                      bind=dict(button="bs_pocket_radio_power.press_count", volume="bs_pocket_radio_volume.angle_deg", at="bs_pocket_radio_body"),
                      params=dict(watts=3, sound_on="", sound_off="", sound_running="radio", sound_period_s=5, running_db=65,
                                  running_db_min=35, volume_max=270)))
    tb, tf = _templated(m)
    B += tb
    frames.update(tf)
    # fields: the washer (and the fan heater, the tap) need liquid, power (mains) and heat; the defaults are the house supply
    fields = {"liquid": {}, "power": {}, "heat": {}} if _has(m, J, "bal_washer_drum") else {}
    # ---- realistic actuation forces
    from roboaide.behaviors.devices import tune_keys
    tune_keys(B, keep=("pull", "remote_tv_up", "remote_tv_down", "remote_tv_left", "remote_tv_right", "remote_tv_ok"))   # read-only keys own a 4.5 N spring (~2.7 N); the nav ring keys already press at 3-5 N
    for b in B:
        if b.get("type") == "Latch" and b["name"].startswith("bal_utility_cabinet_door") and b.get("params", {}).get("magnet_torque", 0) < 1.8:
            b["params"]["magnet_torque"] = 1.8     # 0.4 N m held 1.0-1.7 N at the 297 mm handle
    holds = [(j, 0.06) for j in ("key_lockbox_combination_wheel0", "key_lockbox_combination_wheel1", "key_lockbox_combination_wheel2",
                                 "key_lockbox_combination_wheel3") if _has(m, J, j)]          # thumb wheels turned at <0.01 N m
    holds += [(j, 0.1) for j in ("key_lockbox_combination_cover", "bs_pocket_radio_volume") if _has(m, J, j)]
    holds += [(j, v) for j, v in (("mu_radio_volume", 0.08), ("mu_radio_tuning", 0.08), ("mu_clock_RevoluteJoint_clock007_middle", 0.05),
                                  ("mu_clock_RevoluteJoint_clock007_middle1", 0.05)) if _has(m, J, j)]     # no behaviour: hold only
    holds += [(b["bind"]["joint"], 0.08) for b in B if b.get("type") == "DetentIndex" and b["name"].endswith("_knob_idx")]   # dimmer knobs
    for j, v in holds:
        B.append(dict(name=f"{j}_hold", type="JointFriction", bind=dict(frictionloss=[j]), params=dict(value=v)))
    return B, frames, fields


# zipped bags: instance -> asset
ZIPPED = {"foyer_briefcase": "briefcase_2", "tote_bag": "tote_bag_2", "foyer_shoulder_bag": "shoulder_bag_2"}


# appliances with binding templates in their object.json: instance -> asset. {P} is the instance prefix; {AC} is the tower
# AC's prefix (the AC remote's channel and its LCD source), so the remote drives the tower on its own IR channel ({AC}ir)
TEMPLATED = {"living_ac_tower": "ac_tower_round", "mu_remote_ac": "remote_ac_wall", "bal_washer": "washer_front_load",
             "bal_utility_cabinet": "cabinet_wall_utility"}
AC = "living_ac_tower"


def _templated(m):
    import json

    from roboaide.physics.asset import Asset
    bodies = {m.body(i).name for i in range(m.nbody)}
    out, frames = [], {}
    for inst, asset in TEMPLATED.items():
        if not any(b.startswith(inst + "_") for b in bodies):
            continue
        if "{AC}" in json.dumps(Asset(asset).meta.get("bindings", [])) and not any(b.startswith(AC + "_") for b in bodies):
            continue                                       # the remote without its tower: nothing to drive
        txt = json.dumps(Asset(asset).meta.get("bindings", [])).replace("{P}", inst + "_").replace("{AC}", AC + "_")
        out += json.loads(txt)
        for fname in Asset(asset).meta.get("frames", {}):     # the templates name the asset's frames ({P}panel_emitter, ...)
            fr = _frame(m, inst, asset, fname)
            if fr:
                frames[f"{inst}_{fname}"] = fr
    return out, frames


def _frame(m, inst, asset, fname):
    """An asset's named frame as a behaviour frame of instance inst ({body, pos, quat}); None when absent."""
    from roboaide.physics.asset import Asset
    try:
        fr = Asset(asset).meta.get("frames", {}).get(fname)
    except Exception:
        return None
    if not fr or not _has(m, mujoco.mjtObj.mjOBJ_BODY, f"{inst}_{fr['body']}"):
        return None
    return dict(body=f"{inst}_{fr['body']}", pos=fr["pos"], quat=fr["quat"])
