"""The behaviours S01 binds, based on the joints, bodies and frames the model has.

make(model, data) returns (bindings, frames, fields, skipped): skipped is [(behaviour name, what is missing)] for the behaviours that
are not bound because something is missing in the model.
The target names of visual outputs (bulbs, screens) are provisional; they are aligned with the Blender object names when the renderer
reads the timeline.
"""
import json
import os

import mujoco
import numpy as np

from roboaide.behaviors import devices as types
from roboaide.physics.asset import description, folder

DISPENSER_HOLD_S = 0.01      # tissue box / wet wipes: how long a pull must exceed the release force (s); see _fx_s01


def asset_frames(asset):
    """Named frames from the object's description, {name: {body, pos, quat, ...}}; an empty dict when there is no such object."""
    return (_asset_meta(asset) or {}).get("frames", {})

FIELDS = {"clock": {"start": "07:12"},                                  # the wall clock shows 07:12
          "light": {"zones": ["room", "entry", "bath"], "windows": {"south_window": {"room": 0.025}}}}
DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def _has(m, obj, name):
    return mujoco.mj_name2id(m, obj, name) >= 0


def top_frame(m, d, body, walls=None):
    """For a container without an opening frame: the centre of the top face of the bounding box of this body's own geoms, z pointing
    up in the world (converted to body coordinates with the pose at binding time). `walls`: a pattern for the names of the geoms that
    form the vessel's wall; the centre is then taken from them alone (a handle or a hinge on one side would pull the centre of the
    whole bounding box off the vessel's axis: 12 mm on the lidded cup), the height still from all geoms."""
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


NAV_KEYS = {"remote_tv_up", "remote_tv_down", "remote_tv_left", "remote_tv_right", "remote_tv_ok"}


def make(model, data):
    m, d, O = model, data, mujoco.mjtObj
    B, frames, skipped = [], {}, []

    def add(b, joints=(), acts=(), eqs=(), bodies=()):
        miss = [j for j in joints if not _has(m, O.mjOBJ_JOINT, j)] + [a for a in acts if not _has(m, O.mjOBJ_ACTUATOR, a)] \
            + [e for e in eqs if not _has(m, O.mjOBJ_EQUALITY, e)] + [x for x in bodies if not _has(m, O.mjOBJ_BODY, x)]
        if miss:
            skipped.append((b["name"], miss))
            return False
        B.append(b)
        return True

    def button(name, joint, **params):
        return add(dict(name=name, type="SpringReturnButton", bind=dict(joint=joint, spring=joint, damping=joint, frictionloss=joint), params=params), [joint])

    def rocker(name, joint, **params):
        return add(dict(name=name, type="BistableRocker", bind=dict(joint=joint, spring=joint, damping=joint, frictionloss=joint), params=dict(initial="off", **params)), [joint])

    def key(name, joint, own=True, **params):
        """A key of a keypad / remote / handset. The assets' own key springs press at 0.5-2 N (remote_tv 0.5-1 N, rule
        2-5 N), so the binding owns the return spring: full press 4.5 N, counted pressed at 60 % travel (~2.7 N). own=False keeps the
        asset's spring and only reads the state (the call panel's pull cord)."""
        if not own or name in NAV_KEYS:          # the remote's nav ring keys already press at 3-5 N (ring contact): keep the asset spring
            return add(dict(name=name, type="SpringReturnButton", bind=dict(joint=joint), params=params), [joint])
        return add(dict(name=name, type="SpringReturnButton", bind=dict(joint=joint, spring=joint, damping=joint, frictionloss=joint),
                        params=dict(dict(force=4.5), **params)), [joint])

    def frame(name, prefix, asset, fname):
        """Register the asset's named frame fname as frames[name] (body name with the scene prefix). Not registered when the model has no
        such body."""
        fr = asset_frames(asset).get(fname)
        if fr is None or not _has(m, O.mjOBJ_BODY, f"{prefix}_{fr['body']}"):
            return False
        frames[name] = dict(body=f"{prefix}_{fr['body']}", pos=fr["pos"], quat=fr["quat"])
        return True

    names = {m.body(b).name for b in range(m.nbody)}
    has = lambda pre: any(n.startswith(pre + "_") for n in names)

    if all(_has(m, O.mjOBJ_JOINT, f"walker_{side}_fold_lock") for side in ("left", "right")):
        B.extend(types.bindings_walker_lock("walker"))

    # ---- wheelchair brakes: wheelchair_ph uses scripted brakes; on wheelchair the push-lock brake is a real contact mechanism, so no
    #      scripted brake is added on top and WheelchairState below reads its state
    for s in ("lr" if not _has(m, O.mjOBJ_BODY, "wheelchair_frame_r") else ""):
        add(dict(name=f"wheelchair_brake_{s}", type="WheelBrake", bind=dict(lever=f"wheelchair_brake_{s}", wheel=f"wheelchair_wheel_{s}", wheel_damping=f"wheelchair_wheel_{s}",
                                                                           wheel_frictionloss=f"wheelchair_wheel_{s}", lever_frictionloss=f"wheelchair_brake_{s}")),
            [f"wheelchair_brake_{s}", f"wheelchair_wheel_{s}"])
    if _has(m, O.mjOBJ_BODY, "wheelchair_frame_r"):              # full-function wheelchair (prefix wheelchair): brakes, armrests, footrests, folding, safe-transfer state
        for b in types.bindings_wheelchair("wheelchair", cushion="wheelchair_cushion"):
            add(b, [j for k, j in b["bind"].items() if k not in ("frame", "cushion")], bodies=[b["bind"]["frame"]])
    # ---- room door, bathroom door, window: latch bolts, crescent locks and stays are real parts that work by contact; here only the
    #      open state is read for scoring
    for name, j in (("door_room", "door_door"), ("door_bath", "bath_door_door"), ("window_sash", "window_sash_in"), ("window_screen", "window_screen")):
        add(dict(name=name, type="Latch", bind=dict(door=j)), [j])
    # the bathroom door's privacy lock (S04's hinged door door_bath_hinged_af2, also in S01's layout): the thumb-turn
    # bath_door_privacy, two positions, 0 = vacant, 90° = occupied (the same binding S04 makes, benchmark/s04/bindings.py)
    if _has(m, O.mjOBJ_JOINT, "bath_door_privacy"):
        add(dict(name="door_bath_lock", type="StopDetent", bind=dict(joint="bath_door_privacy", spring="bath_door_privacy", damping="bath_door_privacy"),
                 params=dict(stops=[0.0, 1.5707963], labels=["vacant", "occupied"], torque=0.15)), ["bath_door_privacy"])
    # ---- cabinet doors: magnetic catches
    for name, j in (("wardrobe_door_r", "wardrobe_white_RevoluteJoint_right"), ("wardrobe_door_l", "wardrobe_white_RevoluteJoint_left"),
                    ("desk_door", "desk_RevoluteJoint_down")):
        add(dict(name=name, type="Latch", bind=dict(door=j, door_spring=j), params=dict(magnet_torque=0.4, magnet_range=0.02)), [j])
    # ---- EKET cabinet door: push-to-open (press once to pop open, press again to latch)
    add(dict(name="eket_door", type="PushLatch", bind=dict(door="cube_cabinet_RevoluteJoint_middle", door_range="cube_cabinet_RevoluteJoint_middle", door_spring="cube_cabinet_RevoluteJoint_middle")),
        ["cube_cabinet_RevoluteJoint_middle"])
    # ---- closed detent of the two bedside drawers: a detent at the end of the runner, holding force 5 N over 6 mm (the drawers do not
    #      swing open when the cart is pushed; opening a drawer takes about 6.4 N in total)
    for name, j in (("bedside_drawer_top", "bedside_table_joint_topDrawer_01_joint_00"), ("bedside_drawer_bottom", "bedside_table_joint_bottomDrawer_01_joint_00")):
        add(dict(name=name, type="Latch", bind=dict(door=j, door_spring=j), params=dict(magnet_torque=5.0, magnet_range=0.006)), [j])
    # ---- rocker switches and lamps
    # wiring: ceiling_main is two-way (the door rocker and the bed
    # rocker); the bed head light has its own rocker on its end cap; switch_bath is the second switch of S04's bath_main, which the
    # home build wires (bath_main = S04's bath_switch rocker + this one), so S01 builds no bath light of its own in either mode
    # rocker torques (whole-home rocker audit: every press rocker switches at 3 N on / off /
    # on): the wall rockers' press point is 23.7 mm from the hinge, so 0.09 N·m needed 3.8 N and 3 N did nothing; 0.045 switches at about
    # 2 N, the same as S04's WALL_ROCKER_TORQUE. The bed head light's rocker has a 9 mm lever (stuck even at 6 N with 0.09): 0.018
    # tuned to 2.5 N at the press face (rule 2-4 N): wall rockers 24.1 mm -> 0.060, bed head light 10.8 mm -> 0.027
    WALL_ROCKER_TORQUE, HEAD_LIGHT_ROCKER_TORQUE = 0.060, 0.027
    rocker("switch_door_0", "switch_door_rocker0", torque=WALL_ROCKER_TORQUE)
    rocker("switch_bed", "switch_bed_rocker0", torque=WALL_ROCKER_TORQUE)
    on = [f"{sw}.on" for sw, j in (("switch_door_0", "switch_door_rocker0"), ("switch_bed", "switch_bed_rocker0")) if _has(m, O.mjOBJ_JOINT, j)]
    if on:
        # lighting: ceiling_main 4800 lm, and two more lamps on the same circuit (recessed downlights) (bed 1500 lm, armchair
        # 3500 lm), switched together from the door and from the bed (zone lux scaled with the lumens: 180 lx per 3600 lm)
        B.append(dict(name="ceiling_main", type="Lamp", bind=dict(switch=on, light="ceiling_main"), params=dict(zones={"room": 240.0}, watts=48.0)))
        if _has(m, O.mjOBJ_BODY, "lamp_bed_trim"):
            B.append(dict(name="ceiling_bed", type="Lamp", bind=dict(switch=on, light="ceiling_bed"), params=dict(zones={"room": 75.0}, watts=15.0)))
        if _has(m, O.mjOBJ_BODY, "lamp_armchair_trim"):
            B.append(dict(name="ceiling_armchair", type="Lamp", bind=dict(switch=on, light="ceiling_armchair"), params=dict(zones={"room": 175.0}, watts=35.0)))
    if rocker("switch_door_1", "switch_door_rocker1", torque=WALL_ROCKER_TORQUE):
        B.append(dict(name="ceiling_entry", type="Lamp", bind=dict(switch=["switch_door_1.on"], light="ceiling_entry"), params=dict(zones={"entry": 120.0, "room": 15.0}, watts=12.0)))
    if rocker("bed_head_light_rocker", "bed_head_light_rocker", torque=HEAD_LIGHT_ROCKER_TORQUE):
        B.append(dict(name="bed_head_light", type="Lamp", bind=dict(switch=["bed_head_light_rocker.on"], light="bed_head_light"), params=dict(zones={"room": 80.0}, watts=10.0)))
    rocker("switch_bath", "switch_bath_rocker0", torque=WALL_ROCKER_TORQUE)
    # floor lamp: the foot button on its base (press to toggle)
    if button("floor_lamp_button", "floor_lamp_foot_button", force=4.5):
        B.append(dict(name="floor_lamp", type="Lamp", bind=dict(button="floor_lamp_button.press_count", light="floor_lamp_bulb"), params=dict(zones={"room": 6.0}, watts=8.0)))
    if has("lamp2") and has("switch_door"):       # second ceiling lamp in the west half of the entry, on the same switch as the entry lamp (switch_door_1)
        B.append(dict(name="ceiling_entry2", type="Lamp", bind=dict(switch=["switch_door_1.on"], light="ceiling_entry2"), params=dict(zones={"entry": 80.0, "room": 10.0}, watts=12.0)))
    # this button weighs 0.12 kg in the asset with its axis pointing down, so its own weight is 1.2 N and the return force must be 6 N;
    # it can go back to 1.5 N once the asset's button mass is a few grams
    if button("lamp_bedside_button", "lamp_bedside_joint_powerButton_01_joint_00", force=6.0):
        B.append(dict(name="lamp_bedside", type="Lamp", bind=dict(button="lamp_bedside_button.press_count", light="lamp_bedside_bulb"), params=dict(zones={"room": 5.0}, watts=7.0)))
    # the pocket radio on the wall shelf (battery, no cord): red power key on top, volume knob
    R = "on_wall_shelf_pocket_radio"
    if button(f"{R}_power", f"{R}_power", force=4.5):
        vol = add(dict(name=f"{R}_volume", type="DetentIndex", bind=dict(joint=f"{R}_volume", vel=f"{R}_volume"), params=dict(count=12)), [f"{R}_volume"])
        add(dict(name=f"{R}_volume_hold", type="JointFriction", bind=dict(frictionloss=[f"{R}_volume"]), params=dict(value=0.08)), [f"{R}_volume"])
        B.append(dict(name="radio", type="OnOffAppliance",
                      bind=dict(button=f"{R}_power.press_count", at=f"{R}_body", **({"volume": f"{R}_volume.angle_deg"} if vol else {})),
                      params=dict(watts=3.0, sound_on="", sound_off="", sound_running="radio", sound_period_s=5.0, running_db=65.0,
                                  running_db_min=35.0, volume_max=270.0)))
    # ---- the resident's phone: the 19 keys only read state; the screen shows the time; the SOS key on the back joins the call system
    for k in ["call", "hangup", "up", "down", "star", "hash", "vol_up", "vol_down", "sos"] + [str(i) for i in range(10)]:
        key(f"keypad_phone_{k}", f"keypad_phone_key_{k}")
    if has("keypad_phone"):
        B.append(dict(name="keypad_phone_screen", type="Clock", bind=dict(text="keypad_phone_screen"), params=dict(offset_min=0.0)))
    # ---- call system: bedside pendant, the call key and pull cord of the wall panel, the phone's SOS key
    ok = [key("call_button", "call_button_call_press"), key("call_panel_call", "call_panel_panel_call"), key("call_panel_cancel", "call_panel_panel_cancel")]
    for i in (1, 2):
        button(f"head_unit_button_{i}", f"bed_head_unit_joint_button_0{i}_joint_00", force=0.075)      # 3.5 N at 22 mm
    if all(ok):
        call = {"pendant": "call_button.pressed", "panel": "call_panel_call.pressed"}
        if key("call_panel_pull", "call_panel_pull_cord", own=False):
            call["pull"] = "call_panel_pull.pressed"
        if _has(m, O.mjOBJ_JOINT, "keypad_phone_key_sos"):
            call["phone_sos"] = "keypad_phone_sos.pressed"
        B.append(dict(name="call", type="CallSystem", bind=dict(call=call, cancel={"panel": "call_panel_cancel.pressed"},
                                                                indicators=["call_panel_led_call", "head_unit_call_led", "corridor_door_light"])))
    # ---- nursing bed handset: the bed axis moves while its key is held
    HS, AX = "bed_handset", ("backrest", "knee", "height")
    hs_ok = [key(f"{HS}_{k}", f"{HS}_key_{k}") for k in [f"{a}_{dd}" for a in AX for dd in ("up", "down")] + ["flat", "chair"]]
    if all(hs_ok):
        add(dict(name="bed_control", type="BedHandset",
                 bind=dict(buttons={f"{a}_{dd}": f"{HS}_{a}_{dd}.pressed" for a in AX for dd in ("up", "down")}, joints={a: f"bed_{a}" for a in AX},
                           actuators={a: f"bed_{a}_hold" for a in AX}),
                 params=dict(speeds={"backrest": 0.05, "knee": 0.04, "height": 0.0182})),       # lift 18.2 mm/s: the maximum speed of a Linak LA 24
            [f"bed_{a}" for a in AX], [f"bed_{a}_hold" for a in AX])
    # ---- linkages: pedal bin, lift lever of the overbed table
    # Pedal bin: pedal and lid are coupled by the object's own joint equality (meta equality pedal_bin_pedal_lid, added by Scene.put);
    # with the long lever a foot opens it with 24-26 N. With that equality present CoupledJoints is not bound: it would add a 20 N·m/rad
    # following spring to the lid, which together with the equality locks the pedal (on the single object even 8 N·m does not move it).
    if not _has(m, O.mjOBJ_EQUALITY, "pedal_bin_pedal_lid"):
        add(dict(name="pedal_bin", type="CoupledJoints", bind=dict(leader="pedal_bin_pedal_hinge", follower="pedal_bin_lid_hinge", follower_spring="pedal_bin_lid_hinge")),
            ["pedal_bin_pedal_hinge", "pedal_bin_lid_hinge"])
    add(dict(name="overbed_table_lift", type="CoupledJoints", bind=dict(leader="overbed_table_table_lever", follower="overbed_table_table_lift",
                                                                        follower_actuator="overbed_table_table_lift_hold"), params=dict(mode="release")),
        ["overbed_table_table_lever", "overbed_table_table_lift"], ["overbed_table_table_lift_hold"])
    # ---- the two braked casters of the overbed table: pressing the tab more than 12° locks rolling and swivel
    for i in (0, 1):
        add(dict(name=f"overbed_table_brake{i}", type="WheelBrake", bind=dict(lever=f"overbed_table_caster{i}_brake", wheel=f"overbed_table_caster{i}_roll", wheel_damping=f"overbed_table_caster{i}_roll",
                                                                              wheel_frictionloss=f"overbed_table_caster{i}_roll", lever_frictionloss=f"overbed_table_caster{i}_brake"),
                 params=dict(engage_deg=12.0, damping=0.05, frictionloss=2.0, lever_friction=0.15)), [f"overbed_table_caster{i}_brake", f"overbed_table_caster{i}_roll"])
        add(dict(name=f"overbed_table_brake{i}_swivel", type="WheelBrake", bind=dict(lever=f"overbed_table_caster{i}_brake", wheel=f"overbed_table_caster{i}_swivel", wheel_damping=f"overbed_table_caster{i}_swivel",
                                                                                     wheel_frictionloss=f"overbed_table_caster{i}_swivel"),
                 params=dict(engage_deg=12.0, damping=0.05, frictionloss=1.5)), [f"overbed_table_caster{i}_brake", f"overbed_table_caster{i}_swivel"])
    # ---- the two front braked casters of the bedside table: pressing the tab (brake_0 / brake_1) more than 12° locks rolling and swivel
    for k, n in ((0, "01"), (1, "05")):
        lever, roll, swivel = f"bedside_table_brake_{k}_lever", f"bedside_table_joint_wheel_{n}_joint_00", f"bedside_table_joint_wheelAttachment_{n}_joint_00"
        add(dict(name=f"bedside_table_brake{k}", type="WheelBrake", bind=dict(lever=lever, wheel=roll, wheel_damping=roll, wheel_frictionloss=roll, lever_frictionloss=lever),
                 params=dict(engage_deg=12.0, damping=0.05, frictionloss=2.0, lever_friction=0.15)), [lever, roll])
        add(dict(name=f"bedside_table_brake{k}_swivel", type="WheelBrake", bind=dict(lever=lever, wheel=swivel, wheel_damping=swivel, wheel_frictionloss=swivel),
                 params=dict(engage_deg=12.0, damping=0.05, frictionloss=1.5)), [lever, swivel])
    # ---- hanging things: one per hang_* equality in the scene. The hook frame is the object's position while hanging (the assets have
    #      no hook/loop frames)
    for e in range(m.neq):
        en = m.equality(e).name
        if en == "hang_keys" and frame("keys_loop", "keys", "keys", "loop") and all([frame(f"key_hook_hook{i}", "key_hook", "key_hook", f"hook{i}") for i in range(5)]):
            B.append(dict(name=en, type="Hanging", bind=dict(force=en, loop="keys_loop", hooks=[f"key_hook_hook{i}" for i in range(5)], weld=en, capture=en),
                          # the whole bunch weighs only 0.39 N, but the ring presses on the hook and the equality carries a steady
                          # ~1.4 N; a 1 N threshold would let it drop by itself
                          params=dict(lift_force=4.0, hold_s=0.15)))
            continue
        if en.startswith("hang_") and int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_WELD) and m.eq_obj1id[e] == 0:
            item = m.body(m.eq_obj2id[e]).name
            frames[f"hook_{en[5:]}"] = dict(body="world", pos=d.xpos[m.eq_obj2id[e]].tolist())
            B.append(dict(name=en, type="Hanging", bind=dict(force=en, loop=item, hooks=[f"hook_{en[5:]}"], weld=en, capture=en),
                          # hangers press on the rail and on neighbouring clothes with a few N already; a lower threshold would
                          # unhook them by themselves
                          params=dict(lift_force=4.0, hold_s=0.15)))
    # ---- radiator, air conditioner, TV, clocks, readouts
    # the valve creeps under MuJoCo's soft friction and any opening would read "on": TRV detents 0-5 and a 10 % dead band
    add(dict(name="radiator_valve", type="StopDetent", bind=dict(joint="radiator_radiator_valve", spring="radiator_radiator_valve"),
             params=dict(stops=[round(4.71238898 * k / 5, 6) for k in range(6)], labels=["0", "1", "2", "3", "4", "5"], torque=0.1)), ["radiator_radiator_valve"])
    add(dict(name="radiator", type="Heater", bind=dict(valve="radiator_radiator_valve", glow="radiator_glow"), params=dict(node="room_air", watts=800.0, min_level=0.1)), ["radiator_radiator_valve"])
    # air conditioner: ac_split_wall placed as "ac"; the asset's own binding, named "ac" on channel "ac" (the S01 tasks read ac.*)
    frame("ac_receiver", "ac", "ac_split_wall", "receiver")
    add(dict(name="ac", type="AirConditioner", bind=dict(louvre="ac_flap", louvre_spring="ac_flap", display="ac_display", led="ac_led",
                                                          **({"receiver": "ac_receiver"} if "ac_receiver" in frames else {})),
             params=dict(channel="ac", thermal_w=3500.0, elec_w=1000.0, fan_w=25.0, setpoint=26.0, open_frac=0.75, louvre_stiffness=12.0,
                         louvre_rate=0.3)), ["ac_flap"])
    if has("tv"):
        B.append(dict(name="tv", type="Television", bind=dict(screen="tv_screen", led="tv_led", osd="tv_osd"), params=dict(start_on=True, channels=["tv_news", "tv_opera", "tv_weather"])))
    # ---- remote controls: one button per key; the commands Television and AirConditioner understand go through RemoteControl, the
    #      other keys only have state
    TV_KEYS = ["power", "mute", "vol_up", "vol_down", "ch_up", "ch_down"] + [str(i) for i in range(10)]
    tv_ok = [key(f"remote_tv_{k}", f"remote_tv_key_{k}") for k in TV_KEYS + ["input", "menu", "back", "ok", "up", "down", "left", "right", "home"]]
    if all(tv_ok):
        frame("remote_tv_emitter", "remote_tv", "remote_tv", "emitter")
        B.append(dict(name="remote_tv", type="RemoteControl", bind=dict(buttons={k: f"remote_tv_{k}.pressed" for k in TV_KEYS},
                                                                        **({"emitter": "remote_tv_emitter"} if "remote_tv_emitter" in frames else {})), params=dict(channel="tv")))
    AC_KEYS = ["power", "mode", "temp_up", "temp_down", "swing"]
    # remote_ac_wall placed as "remote_ac" (5 keys; no fan, timer, sleep or light keys)
    ac_ok = [key(f"remote_ac_{k}", f"remote_ac_{k}") for k in AC_KEYS]
    if all(ac_ok):
        frame("remote_ac_emitter", "remote_ac", "remote_ac_wall", "emitter")
        B.append(dict(name="remote_ac", type="RemoteControl", bind=dict(buttons={k: f"remote_ac_{k}.pressed" for k in AC_KEYS},
                                                                        **({"emitter": "remote_ac_emitter"} if "remote_ac_emitter" in frames else {})), params=dict(channel="ac")))
        if any(b["name"] == "ac" for b in B):
            B.append(dict(name="remote_ac_lcd", type="Display", bind=dict(source="ac.setpoint_c", screen="remote_ac_lcd"), params=dict(fmt="{:.0f}°C", period_s=0.5)))
    # ---- set-top box: each press of the power key toggles on/off and the indicator follows (there is no set-top box type; it is bound as
    #      an indicator lamp)
    if key("set_top_box_power", "set_top_box_key_power"):
        B.append(dict(name="set_top_box", type="Lamp", bind=dict(button="set_top_box_power.press_count", light="set_top_box_led_power"), params=dict(zones={}, watts=8.0, initial_on=True)))
    # ---- the night light (battery powered like every device: no cords or plugs; the wall sockets are decor)
    # rocker torque 0.0095 N m: both faces toggle at 2.75 N (on and off; none at <= 2.5 N), so the 3 N rocker audit and a
    # 2-4 N press work both ways; 0.011 left the off face at 3.25 N (stuck at 3 N)
    if _has(m, O.mjOBJ_JOINT, "night_light_rocker") and rocker("night_light_switch", "night_light_rocker", torque=0.0095):
        B.append(dict(name="night_light", type="Lamp", bind=dict(switch=["night_light_switch.on"], light="night_light_glow"), params=dict(zones={"room": 0.5}, watts=0.5)))
    # ---- contents that are only counted: paper towel dispenser (refill only with the cover open; the slot always dispenses), mask box
    if _has(m, O.mjOBJ_JOINT, "paper_towel_box_cover") and frame("paper_towel_box_access", "paper_towel_box", "paper_towel_dispenser", "access"):
        B.append(dict(name="paper_towel", type="Inventory", bind=dict(access={"box": "paper_towel_box_access"}), params=dict(compartments={"box": {"paper towel": 200}})))
    if frame("mask_box_opening", "mask_box", "mask_box", "opening"):
        B.append(dict(name="mask_box", type="Inventory", bind=dict(access={"box": "mask_box_opening"}), params=dict(compartments={"box": {"mask": 50}})))
    for pre, off in (("wall_clock", 0.0), ("alarm_clock", 0.0), ("watch", 0.0)):
        if has(pre):
            B.append(dict(name=f"clock_{pre}", type="Clock", bind=dict(hour_hand=f"{pre}_hour", minute_hand=f"{pre}_minute", text=f"{pre}_text"), params=dict(offset_min=off)))
    if has("hygrometer"):
        B.append(dict(name="hygrometer", type="Display", bind=dict(source="@heat.room_air.temp_c", screen="hygrometer_lcd"), params=dict(fmt="{:.1f}°C", period_s=5.0)))
    if has("thermometer"):
        B.append(dict(name="thermometer", type="Display", bind=dict(screen="thermometer_lcd"), params=dict(fmt="{:.1f}°C", measure_s=10.0, value=36.5)))
    if has("glucometer"):
        B.append(dict(name="glucometer", type="Display", bind=dict(screen="glucometer_lcd"), params=dict(fmt="{:.1f} mmol/L", measure_s=5.0, value=6.1)))
    # ---- weekly pill organiser: the flip lids of the seven compartments are real joints, the pills are only counted
    lids = {dname: f"pill_organizer_{dname}_hinge" for dname in DAYS}
    add(dict(name="pill_organizer", type="Inventory", bind=dict(lids=lids), params=dict(compartments={dname: {"blood pressure pill": 1, "calcium tablet": 1} for dname in DAYS})), list(lids.values()))
    # ---- water containers (the opening frame is estimated from the top centre of the bounding box, centred on the vessel's wall; the inner
    #      dimensions are estimates)
    cups = (("lidded_cup", "lidded_cup_cup_lid", dict(capacity_l=0.2, radius=0.03, height=0.08, volume_l=0.15, temp_c=45.0)),)
    for name, lid, params in cups:
        if _has(m, O.mjOBJ_JOINT, lid):
            body = m.body(m.body_parentid[m.jnt_bodyid[m.joint(lid).id]]).name
            frames[f"{name}_opening"] = top_frame(m, d, body, walls=r"_w\d+$")           # the 16 boxes of the cup's wall
            B.append(dict(name=f"{name}_lid", type="Latch", bind=dict(door=lid, door_spring=lid), params=dict(magnet_torque=0.4, magnet_range=0.05)))  # magnetic hold >= 2 N at the 88 mm rim
            B.append(dict(name=name, type="LiquidContainer", bind=dict(opening=f"{name}_opening", lid=lid, level=f"{name}_water", steam=f"{name}_steam"), params=params))
        else:
            skipped.append((name, [lid]))
    # ---- thermos flask: the cork is a free body and counts as closed when seated in the neck (PressFitPlug); the aluminium cap sits
    #      loosely on the shoulder (SeatedLid) and does not affect the water
    if _has(m, O.mjOBJ_EQUALITY, "thermos_red_cork_fit") and all([frame(f"thermos_red_{f}", "thermos_red", "thermos_red", f) for f in ("opening", "cork_seat", "cork_ref", "cap_seat", "cap_ref")]):
        B.append(dict(name="thermos_red_cork", type="PressFitPlug", bind=dict(force="thermos_red_cork_fit", lid="thermos_red_cork_ref", seat="thermos_red_cork_seat", weld="thermos_red_cork_fit", capture="thermos_red_cork_fit"),
                      params=dict(release_force=8.0, tol=0.010, tol_deg=15.0)))
        B.append(dict(name="thermos_red_cap", type="SeatedLid", bind=dict(lid="thermos_red_cap_ref", seat="thermos_red_cap_seat"), params=dict(tol=0.006, tol_deg=12.0)))
        B.append(dict(name="thermos", type="LiquidContainer", bind=dict(opening="thermos_red_opening", closed="thermos_red_cork.seated", level="thermos_red_water", steam="thermos_red_steam"),
                      params=dict(capacity_l=2.0, radius=0.05, height=0.26, volume_l=1.5, temp_c=85.0, c_dry=300.0, loss_w_per_k=0.5, closed_loss_w_per_k=0.03, q_max=0.06)))
    # ---- two lidded teacups: the lid is a free body; only whether it is seated is observed
    for tc in ("teacup_white", "teacup_blue"):
        if _has(m, O.mjOBJ_BODY, f"{tc}_lid") and frame(f"{tc}_seat", tc, tc, "seat") and frame(f"{tc}_lid_seat", tc, tc, "lid_seat"):
            B.append(dict(name=f"{tc}_lid", type="SeatedLid", bind=dict(lid=f"{tc}_seat", seat=f"{tc}_lid_seat"), params=dict(tol=0.006, tol_deg=12.0)))
    # ---- electric kettle: jug and base are one body in the asset, so whether it sits on the base is not checked; the opening frame is
    #      estimated from the top of the bounding box (above the lid, not at the spout)
    KE = "kettle_joint_sm_kitchenware_kettle_n01_"
    if _has(m, O.mjOBJ_JOINT, KE + "switch_joint_00"):
        body = m.body(m.body_parentid[m.jnt_bodyid[m.joint(KE + "switch_joint_00").id]]).name
        frames["kettle_opening"] = top_frame(m, d, body)
        B.append(dict(name="kettle", type="ElectricKettle", bind=dict(opening="kettle_opening", lid=KE + "lid_joint_00", lever=KE + "switch_joint_00", lever_spring=KE + "switch_joint_00", lever_damping=KE + "switch_joint_00",
                                                                      level="kettle_water", steam="kettle_steam", led="kettle_led"),
                      params=dict(capacity_l=1.5, radius=0.065, height=0.17, volume_l=0.6, temp_c=22.0, lever_torque=0.02)))
        # the asset's lid opens at 0.2-0.5 N, so it is bolted shut and released by its button (slide -2.31..-0.31 mm, rest at
        # the -0.31 end: pressed 1.2 mm counts), like the microwave door; the bolt stays out while the lid is open
        if _has(m, O.mjOBJ_JOINT, KE + "button_joint_00"):
            B.append(dict(name="kettle_lid_latch", type="Latch", bind=dict(door=KE + "lid_joint_00", handles=[KE + "button_joint_00"], door_range=KE + "lid_joint_00"),
                          params=dict(release_angle=0.0012, tol=0.03, play=0.004)))
    # ---- procedurally built functional devices
    for j in range(m.njnt):                                        # rotary weekly pillbox: the day it is set to (placed with a random prefix, found by suffix)
        jn = m.joint(j).name
        if jn.endswith("pillbox_rotary_carousel"):
            B.append(dict(name="pillbox_day", type="DetentIndex", bind=dict(joint=jn, vel=jn), params=dict(count=7, sign=-1, labels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])))
            break
    # ---- two blackout curtains: joint 0 is drawn (closed), the hi end is gathered (open), so closed="lo"; open_frac ~0.98 at the start.
    #      Each covers half of the south window (daylight factor 0.0125 each, together the south_window 0.025 of FIELDS); when both
    #      are bound, the light field has no fixed window.
    #      Kit curtain: the drape panels a / b are bound by their lead slide joint (0 = drawn across the window,
    #      top = gathered at the side: closed="lo"; measured: the panels meet at x 0 at slide 0); the sheer
    #      panels s / t are not bound (no task reads them; they let daylight through)
    curtains = [add(dict(name=f"curtain_drape_{s}", type="Curtain", bind=dict(joint=f"curtains_{p}_seg4_slide"), params=dict(zones={"room": 0.0125}, closed="lo")),
                    [f"curtains_{p}_seg4_slide"]) for s, p in (("l", "a"), ("r", "b"))]
    fields = FIELDS
    if all(curtains):
        fields = dict(FIELDS, light=dict(FIELDS["light"], windows={}))
    _fx_s01(m, d, B, frames, skipped, names)
    _capped(m, B, frames, skipped, names)
    # ---- four zipped bags: zips closed at the start, the mouths not spread. The templates are the bindings in each bag's description
    #      (Zipper; the cosmetic bag also has ZipRail)
    for asset, pres in ZIPPED.items():
        meta = _asset_meta(asset)
        if not meta or not meta.get("bindings"):
            continue
        root = [k for k, b in meta["bodies"].items() if not b["parent"]][0]
        for pre in pres:
            if f"{pre}_{root}" not in names:
                continue
            for b in meta["bindings"]:
                b2 = json.loads(json.dumps(b).replace("{P}", pre + "_"))
                bd = b2["bind"]
                add(b2, [bd["slider"], *(bd.get("lips") or [])] if b2["type"] == "Zipper" else [bd["slider"]])
    return B, frames, fields, skipped


ZIPPED = {"tote_bag": ("tote_bag",), "briefcase": ("briefcase",), "handbag": ("handbag",), "shoulder_bag": ("shoulder_bag",)}


# ---- objects whose cap is a separate part: the behaviour templates are the bindings in each object's description ({P} is the scene
# prefix) and are bound as they are. Each instance in the scene is recognised by its prefix: the object name, the
# "<two letters><two digits>_<object name>" of a thing packed into a container, or a name listed in CAPPED_ALIASES. Body names alone are
# ambiguous (toothpaste_1 and toothpaste_2, tea_tin and tea_tin_round have the same body names with different parameters), so
# the prefix must contain the object name. The weld equalities of slip-on and snap caps are added by the scene (Scene.put, from the
# meta equality); without the binding the stand-in cap and the jointed cap rest in the same place and push each other apart, so
# they must be merged together with the object.
CAPPED = ("thermos_steel", "soy_bottle", "toothpaste_1", "face_cream_2",
          "thermos_cup", "toothpaste_2", "tea_tin_round", "tea_tin", "coffee_cup",
          "thermos_green", "lotion_pump", "dropper_bottle",
          "pack_milkpowder", "pack_tea", "pack_swabs", "glue_bottle",
          "pill_bottle", "pill_bottle_small", "water_bottle", "floral_water", "medicated_oil",                          # procedural, stand-in cap_free
          "face_cream", "honey_jar", "peanut_butter", "nasal_spray",                             # converted
          "contact_lens_case")                                                                      # two screw caps pressed on (weld + PressFitPlug)
CAPPED_ALIASES = {"soy_bottle": ("soy_bottle",), "lotion_pump": ("on_shoe_bench_lotion_pump",), "water_bottle": ("water_spare0", "water_spare1", "water_spare2"),
                  "pack_swabs": ("swabs_shelf",), "tea_tin": ("tea_tin_wshelf",),
                  "tea_tin_round": ("on_wall_shelf_tea_tin_round",)}


def _asset_meta(asset):
    return description(asset) if os.path.isdir(folder(asset)) else None


def _capped_instances(names):
    """Every instance of a capped object in the scene, as (object name, meta, prefix, missing bodies). _capped (binds behaviours) and
    park_twins (parks the stand-ins when the scene is built) share this recognition."""
    import re
    for asset in CAPPED:
        meta = _asset_meta(asset)
        if not meta or not meta.get("bindings"):
            continue
        bodies = list(meta["bodies"])
        pat = re.compile(r"^(?:" + "|".join(re.escape(p) for p in (asset,) + CAPPED_ALIASES.get(asset, ())) + r"|(?:in|on)_[a-z_]+_\d\d_" + re.escape(asset) + r")$")          # an instance put by a fill group: <place>_<NN>_<object>
        for pre in sorted({n[: -len(bodies[0]) - 1] for n in names if n.endswith("_" + bodies[0])}):
            if pat.match(pre):
                yield asset, meta, pre, [k for k in bodies if f"{pre}_{k}" not in names]


def _pinned(m, meta, pre):
    """The root bodies of an instance placed fixed (lite mode places everything not in the task list with fixed=True, so no root body
    has a free joint)."""
    return [k for k, b in meta["bodies"].items() if not b.get("parent") and m.body(f"{pre}_{k}").jntnum == 0]


def _capped(m, B, frames, skipped, names):
    for asset, meta, pre, miss in _capped_instances(names):
        if miss:
            skipped.append((f"{pre}_caps", [f"{pre}_{k}" for k in miss]))
            continue
        for k, fr in (meta.get("frames") or {}).items():
            frames[f"{pre}_{k}"] = dict(body=f"{pre}_{fr['body']}", pos=fr["pos"], quat=fr.get("quat", [1, 0, 0, 0]))
        # An instance placed fixed: the stand-in cap has no free joint and behaviours such as ThreadedCap cannot connect (free_qpos
        # would point to a missing '<prefix>_cap_free_free'). The whole object is immovable, so the cap mechanism is not bound (the
        # named frames are still registered) and it goes into skipped. park_twins turns off collision and display of its stand-in
        # cap when the scene is built. Binding it anyway would raise BindingError in a lite scene.
        pinned = _pinned(m, meta, pre)
        if pinned:
            skipped.append((f"{pre}_caps", [f"{pre}_{k} (placed fixed, no free joint; stand-in cap collision off)" for k in pinned]))
            continue
        B.extend(json.loads(json.dumps(meta["bindings"]).replace("{P}", pre + "_")))


def park_twins(m, d):
    """Park all stand-in caps when the scene is built (s01.apply_state calls it after applying the settled poses; xpos/xquat must be
    current): turn off collision and display, hold them with large damping and put them at the pose of their jointed cap (which is
    also how ThreadedCap carries the position over on release), so that without a bound behaviour they are neither pushed away nor
    drawn. core.park_body records the compiled values, and a ThreadedCap bound later restores those values when it releases the cap.
    The list of stand-ins is the ThreadedCap bindings that make() produces (the same as for binding behaviours); instances placed
    fixed are added with the recognition of _capped. Returns the names of the parked stand-in bodies."""
    from roboaide.behaviors.core import park_body
    names = {m.body(i).name for i in range(m.nbody)}
    out = []
    for b in make(m, d)[0]:
        if b["type"] != "ThreadedCap":
            continue
        bd = b["bind"]
        cap = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bd["cap"])
        park_body(m, d, bd["free_collide"], qpos=np.concatenate([d.xpos[cap], d.xquat[cap]]) if cap >= 0 else None)
        out.append(bd["free_collide"])
    for asset, meta, pre, miss in _capped_instances(names):
        if miss or not _pinned(m, meta, pre):
            continue
        for b in meta["bindings"]:
            if b["type"] == "ThreadedCap" and b["bind"].get("free_collide"):
                park_body(m, d, b["bind"]["free_collide"].replace("{P}", pre + "_"))
                out.append(b["bind"]["free_collide"].replace("{P}", pre + "_"))
    return out


def _fx_s01(m, d, B, frames, skipped, names):
    """Functional devices placed with (benchmark/s01/room.py). Each is bound only when its bodies are in the model; the
    default scene has none of them and nothing is added. The forehead thermometer uses the resident's forehead site; fingertips and
    the hand that takes tissues are registered by the motion layer."""
    O = mujoco.mjtObj
    body = lambda n: _has(m, O.mjOBJ_BODY, n)

    def reg(prefix, asset):
        """Register all named frames in the object's description as '<prefix>_<name>'."""
        for k, fr in asset_frames(asset).items():
            if body(f"{prefix}_{fr['body']}"):
                frames[f"{prefix}_{k}"] = dict(body=f"{prefix}_{fr['body']}", pos=fr["pos"], quat=fr.get("quat", [1, 0, 0, 0]))

    def add(bs, need):
        miss = [n for n in need if not body(n)]
        if miss:
            skipped.extend((b["name"], miss) for b in bs)
        else:
            B.extend(bs)

    if body("mop_bucket_bucket") and body("mop_pole"):
        reg("mop_bucket", "mop_bucket")
        reg("mop", "mop")
        B.extend(types.bindings_bucket())
        B.extend(types.bindings_mop(wetness0=0.30))
    if body("oxygen_concentrator_body"):                                   # oxygen concentrator: switch, flow knob and float, humidifier bottle, nasal cannula
        reg("oxygen_concentrator", "oxygen_concentrator")
        reg("oxygen_humidifier_bottle", "oxygen_humidifier_bottle")
        if body("worn_cannula_head"):
            from .room import prongs_frame
            reg("nasal_cannula", "nasal_cannula_worn")
            frames["nasal_cannula_prongs"] = prongs_frame()
        else:
            reg("nasal_cannula", "nasal_cannula")
        # battery-powered, no cord or plug: the power field's battery source (the default), no Plug behaviour
        add(types.bindings_oxygen(name="oxy", water_l=0.15, on=False), ["oxygen_humidifier_bottle_cup", "nasal_cannula_cannula"])
        # the screwed-on humidifier cup: held by the layout's oxygen_humidifier_hold weld, released by a 6 N pull and caught again when
        # put back on the seat (the same DetachableLid as the cannula's connector)
        if _has(m, O.mjOBJ_EQUALITY, "oxygen_humidifier_hold"):
            add([dict(name="oxy_cup", type="DetachableLid", bind=dict(force="oxygen_humidifier_hold", lid="oxygen_humidifier_bottle_seat",
                                                                     seat="oxygen_concentrator_cup_seat", weld="oxygen_humidifier_hold",
                                                                     capture="oxygen_humidifier_hold"),
                      params=dict(release_force=6.0, tol=0.008, tol_deg=30.0, rearm=0.025, max_speed=0.12))], ["oxygen_humidifier_bottle_cup"])
    if body("fan_heater_base"):                                   # fan heater: settings, thermostat, tip-over switch
        reg("fan_heater", "fan_heater")
        # battery-powered, no cord or plug: battery source (the default; powered stays True), the mode knob (index 0 off) is its on/off
        B.extend(types.bindings_heater(name="heater"))
    if body("commode_frame"):                                    # commode chair: leg height pins, seat ring, armrests, pail and lid (empty)
        for p, a in (("commode", "commode"), ("commode_pail", "commode_pail"), ("commode_pail_lid", "commode_pail_lid")):
            reg(p, a)
        bs, _init = types.bindings_commode(P="commode", pail="commode_pail", pail_lid="commode_pail_lid", floor="world", name="commode", volume_l=0.0)
        add(bs, ["commode_pail_pail", "commode_pail_lid_lid"])
    if body("thermos_flask_shell"):                              # steel-cased thermos flask: 1.6 L, 88 °C, cork in, cup cap on; behaviour name thermos
        for p in ("thermos_flask", "thermos_flask_cork", "thermos_flask_cap"):
            reg(p, p)
        B.extend(types.bindings_flask("iron", volume_l=1.6, temp_c=88.0, name="thermos"))
    if body("enamel_mug_lidded_cup"):                                # lidded enamel mug: 0.3 L of warm water at 45 °C, lid on
        reg("enamel_mug_lidded", "enamel_mug_lidded"); reg("enamel_mug_lid", "enamel_mug_lid")
        B.extend(types.bindings_mug(P="enamel_mug_lidded", L="enamel_mug_lid", name="mug", volume_l=0.3, temp_c=45.0))
    if body("spittoon_body"):                                 # spittoon: 0.2 L of clean water, lid on
        reg("spittoon", "spittoon"); reg("spittoon_lid", "spittoon_lid")
        B.extend(types.bindings_spittoon(P="spittoon", L="spittoon_lid", name="spittoon", volume_l=0.2))
    if body("glasses_case_base"):                             # glasses case: closed; the reading glasses eyeglasses are on the desk, not in the case
        reg("glasses_case", "glasses_case")
        gl = [m.body(b).name for b in range(m.nbody) if m.body(b).name.startswith("eyeglasses_") and m.body_parentid[b] == 0]
        B.extend(types.bindings_glasses_case(P="glasses_case", name="glasses_case", glasses={"glasses": gl[0]} if gl else None))
    if body("hearing_aid_case_base"):                             # hearing aid case: both hearing aids inside, lid closed
        reg("hearing_aid_case", "hearing_aid_case")
        add(types.bindings_hearing_case(), ["hearing_aid_left_aid", "hearing_aid_right_aid"])
        add([dict(name="hearing_case_lid_hold", type="JointFriction", bind=dict(frictionloss=["hearing_aid_case_lid"]), params=dict(value=0.14))], ["hearing_aid_case_base"])   # 2 N at 70 mm
    for P, asset, name in (("tissue_box", "tissue_box", "tissue_box"), ("wet_wipes", "wet_wipes", "wipes")):      # tissue box and wet wipes pack, 60 sheets left in each
        if body(f"{P}_{'box' if asset == 'tissue_box' else 'pack'}"):
            reg(P, asset)
            # hold_s 0.01 (default one step): a pull must last 10 ms to take a sheet. A book dropped on the box knocked the exposed sheet
            # free in most drops (impact spikes of 12-334 N for 1-3 steps); the loose 1.8 g sheet was then pressed up to 7.9 mm into the
            # box top under the book. A real pull still takes the sheet at the same force.
            B.extend(types.bindings_dispenser(asset, P=P, name=name, count=60, hold_s=DISPENSER_HOLD_S))
            if asset == "wet_wipes" and _has(m, mujoco.mjtObj.mjOBJ_JOINT, f"{P}_lid"):
                B.append(dict(name=f"{name}_lid_hold", type="JointFriction", bind=dict(frictionloss=[f"{P}_lid"]), params=dict(value=0.18)))   # 2 N at 91 mm
    if body("oximeter_base"):                                 # fingertip pulse oximeter: off; reads 96 % / 74 bpm on the resident
        reg("oximeter", "oximeter")
        B.extend(types.bindings_oximeter(values={"resident": [96, 74]}))
    if body("blister_a_card"):                                   # blister press: all 10 pills of card A in place, the catch drawer empty
        reg("blister_box", "blister_box"); reg("blister_box_drawer", "blister_box_drawer"); reg("blister_a", "blister_card")
        pills = [f"blister_a_p{i}_pill" for i in range(10)]
        add(types.bindings_blister("blister_a", press="blister_box") + types.bindings_drawer_count(pills), ["blister_box_base", "blister_box_drawer_drawer"] + pills)
    if body("forehead_thermometer_gun"):
        reg("forehead_thermometer", "forehead_thermometer"); reg("forehead_thermometer_dock", "forehead_thermometer_dock")
        targets = {"forehead": "p_forehead"} if _has(m, O.mjOBJ_SITE, "p_forehead") else {}
        values = {"forehead": 36.6} if targets else {}
        covers = {"forehead": ["p_forehead", "beanie_body"]} if targets and body("beanie_body") else {}
        B.extend(types.bindings_thermo(targets, values=values, covers=covers))
    if body("grip_dynamometer_dial_frame"):                           # rehab: dial grip dynamometer (library.vital_signs GripDyno, peak hold); its grip frame `hand` is the palm grip
        from roboaide.behaviors.library import vital_signs
        reg("grip_dynamometer_dial", "grip_dynamometer_dial")
        if "grip_dynamometer_dial_palm_grip" in frames:
            frames["grip_dynamometer_dial_hand"] = dict(frames["grip_dynamometer_dial_palm_grip"])
            add(vital_signs.bindings_grip("grip_dynamometer_dial", name="grip"), ["grip_dynamometer_dial_frame", "grip_dynamometer_dial_carriage", "grip_dynamometer_dial_pointer"])
    if body("pillbox_rotary_base"):                                  # rotary weekly pillbox: one tablet and one capsule in each of the seven cells; pillbox_day is bound above by joint suffix
        reg("pillbox_rotary", "pillbox_rotary")
        pills = {n[:-5]: n for n in sorted(names) if n.startswith("pillbox_day") and n.endswith("_pill")}   # sorted: a set's order changes per process
        if pills:
            regions = description("pillbox_rotary")["regions"]
            B.append(dict(name="pillbox_pills", type="RegionCount", every=10, bind=dict(frames=dict(carousel="pillbox_rotary_carousel"), items=pills),
                          params=dict(regions=regions, class_prefix=dict(tab="tab", cap="cap", gel="gel"))))
