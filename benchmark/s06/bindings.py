"""Connect nursery devices and wall switches in standalone and apartment scenes."""

import json
import os

SHELL = os.path.join(os.path.dirname(__file__), "data", "shell.json")
# shell.json switch controls -> the light rows they switch (data/layout.json)
# downlight_4 / _5 on the same two-way circuit, and the round main light ceiling_main on it too (its light row names this circuit;
# without a Lamp here the wall rockers would not switch it)
CONTROLS = {"ceiling_dimmable": [f"downlight_{i}" for i in range(6)] + ["ceiling_main"]}


def wiring(spec=None):
    """{switch id: [(instance, rocker joint suffix, [light names])]} as the shell generator (fixtures.devices) builds it: one single
    plate per switch with `gangs: 1` (instance shell_<id>, rocker0), its controls resolved to light rows."""
    spec = spec if spec is not None else json.load(open(SHELL, encoding="utf-8"))
    out = {}
    for sw in spec.get("switches", []):
        ctl = sw.get("controls", [])
        if sw.get("gangs", 1) != 1 or sw.get("plates"):
            continue
        out[sw["id"]] = [("shell_" + sw["id"], "rocker0", [ln for c in ctl for ln in CONTROLS.get(c, [c])])]
    return out


def wall_switches(model, lights, spec=None, glows=()):
    """One BistableRocker per shell rocker present in the model and one Lamp per light row, its rockers appended (not overwritten), so
    the two-way downlights list both rockers and the Lamp XORs them: switch=[shell_sw_entry_rocker0.on, shell_sw_crib_rocker0.on].
    In single-room mode the stand-in enclosure has no plates and this adds nothing; in home mode the shell places them."""
    joints = {model.joint(i).name for i in range(model.njnt)}
    B, switch_of = [], {}
    for gangs in wiring(spec).values():
        for inst, jn, names in gangs:
            j = f"{inst}_{jn}"
            if j not in joints:
                continue
            B.append(
                dict(
                    name=j,
                    type="BistableRocker",
                    bind=dict(joint=j, spring=j, damping=j, frictionloss=j),
                    params=dict(initial="off", torque=0.06),
                )
            )  # 2.5 N at 24.1 mm
            for ln in names:
                if ln in lights:
                    switch_of.setdefault(ln, []).append(f"{j}.on")
    for ln, src in sorted(switch_of.items()):
        tgt = (
            f"{ln}_glow" if f"{ln}_glow" in glows else ln
        )  # the downlight_<i>_glow target (room.light: presets.downlight_lens) drives the light and its lens
        B.append(dict(name=f"{ln}_lamp", type="Lamp", bind=dict(switch=src, light=tgt)))
    return B


TOY_CHEST_STOP_DEG = 90.0


def toy_chest_stop(model):
    """The toy chest's lid stop at 90 deg (the asset's hinge opens 0-100 deg). The chest stands with its hinge
    about 40 mm from the south wall; stopped at 90 deg the opened lid stands clear of the wall and stays open (its weight leans it on
    the stop). Any joint named ...toy_chest_lid (room and home builds)."""
    import math

    for j in range(model.njnt):
        if (model.joint(j).name or "").endswith("toy_chest_lid") and model.jnt_range[j][1] > math.radians(
            TOY_CHEST_STOP_DEG
        ):
            model.jnt_range[j][1] = math.radians(TOY_CHEST_STOP_DEG)


def make(model, data, scene):
    """(behaviours, frames) of the room: the binding specs and frames each device step added to the scene, and the wall switches."""
    from benchmark.objects import nursery as devices  # noqa: F401  registers the S06 behaviour types
    from robocare.behaviors.library import care_aids, living_room_aids  # noqa: F401  DosePump (caddy pump) and WaterDispenser

    toy_chest_stop(model)
    lights = {L["name"] for L in (scene.get("look") or {}).get("lights", [])} | set(
        getattr(scene.get("scene"), "light_rows", {}) or {}
    )
    glows = set(((scene.get("look") or {}).get("targets") or {}).keys())
    wall = wall_switches(model, lights, glows=glows)
    # The same fixture is switched by the apartment's wall plate and fixed in a standalone nursery.
    driven = {s["bind"]["light"]: s for s in wall if s.get("type") == "Lamp"}
    for row in scene["bindings"]:
        if row["type"] == "S06FixedLight" and row["bind"]["light"] in driven:
            driven[row["bind"]["light"]]["params"] = {"color": row["params"]["color"]}
    base = [s for s in scene["bindings"] if not (s.get("type") == "S06FixedLight" and s["bind"]["light"] in driven)]
    # the casement window (win_s06_e): handle and restrictor detents, an open reader per sash, as S02 / S03 / S05 bind theirs
    from robocare.behaviors.devices import bindings_window

    windows = [b for b, _ in bindings_window(model, "win_s06_e")]
    return tune_bindings(model, base + wall) + windows, dict(scene["frames"])


# whole-home functional audit: rule forces and the furniture that had no catch
CATCH_DOORS = (
    "wardrobe_door_l",
    "wardrobe_door_r",
    "feeding_cabinet_door_l",
    "feeding_cabinet_door_r",
)  # magnetic catch 2.4 N m
CATCH_DRAWERS = (
    "wardrobe_drawer_l",
    "wardrobe_drawer_r",
    "feeding_cabinet_drawer_low",
    "feeding_cabinet_drawer_high",
)  # closed detent 10 N
DETENT_TORQUE = {"bottle_warmer_dial": 0.08, "humidifier_knob": 0.08}
HOLDS = {
    "dispenser_tank_lid": 0.13,
    "mobile_knob": 0.08,
}  # tank lid 2 N at 67 mm; the mobile's clamp knob (loosened at <0.025 N m)


def tune_bindings(model, rows):
    """In place; returns rows. Keys own a 4.5 N return spring (pressed at about 2.7 N); spring-bound lamp / appliance buttons at least
    4.5 N     (the floor lamp's foot switch 6 N: 12 N needed 5-8 N); the changing-sconce rocker 2.5 N at its 8.1 mm press point; the warmer and
    humidifier dials 0.08 N m; holding friction on the dispenser tank lid and the mobile's clamp knob; catches on the wardrobe and
    feeding-cabinet doors and drawers; the toy-chest lid holds where it is put (soft stay: friction half its gravity torque, it stays put beyond 60 deg open)."""
    import mujoco
    import numpy as np

    from robocare import room_view
    from robocare.behaviors.devices import tune_keys

    J = mujoco.mjtObj.mjOBJ_JOINT
    has = lambda j: room_view.name2id(model, J, j) >= 0
    tune_keys(rows)
    for b in rows:
        t, n, p = b.get("type"), b.get("name", ""), b.setdefault("params", {})
        if t == "SpringReturnButton" and "spring" in b.get("bind", {}):
            b["bind"].setdefault(
                "damping", b["bind"]["joint"]
            )  # critically damped (light keys overshot to the press point)
            if n == "floor_lamp_foot_button":
                p["force"] = 6.0
            elif p.get("force", 2.5) < 4.5:
                p["force"] = 4.5
        elif t == "BistableRocker" and n == "thermo_mode" and p.get("torque", 0) < 2.5:
            p["torque"] = 2.5  # thermometer mode slide (asset template 1.2 N switched at 1-2 N)
        elif t == "BistableRocker" and n == "changing_sconce_rocker":
            p["torque"] = 0.020
        elif (
            t == "BistableRocker"
            and str(b.get("bind", {}).get("joint", "")).endswith("_twist")
            and p.get("torque", 0) < 0.08
        ):
            p["torque"] = 0.08  # pump twist lock (asset template 0.035 twisted at <0.05 N m)
        if t == "BistableRocker" and str(b.get("bind", {}).get("joint", "")).endswith("_twist"):
            p.setdefault(
                "role", "knob"
            )  # a twist head is turned like a knob: its band is a torque (0.05-0.3 N m), not a press
        elif t == "StopDetent" and n in DETENT_TORQUE:
            p["torque"] = DETENT_TORQUE[n]
    bound = {v for b in rows for v in (b.get("bind") or {}).values() if isinstance(v, str)}
    for j, v in HOLDS.items():
        if has(j):
            rows.append(dict(name=f"{j}_hold", type="JointFriction", bind=dict(frictionloss=[j]), params=dict(value=v)))
    for j in CATCH_DOORS:
        if has(j) and j not in bound:
            rows.append(
                dict(
                    name=f"{j}_catch",
                    type="Latch",
                    bind=dict(door=j, door_spring=j),
                    params=dict(magnet_torque=2.4, magnet_range=0.02),
                )
            )
    for j in CATCH_DRAWERS:
        if has(j) and j not in bound:
            rows.append(
                dict(
                    name=f"{j}_catch",
                    type="Latch",
                    bind=dict(door=j, door_spring=j),
                    params=dict(magnet_torque=10.0, magnet_range=0.006),
                )
            )
    if has("toy_chest_lid") and "toy_chest_lid" not in bound:
        jid = model.joint("toy_chest_lid").id
        bd = int(model.jnt_bodyid[jid])
        sub = [b for b in range(model.nbody) if b == bd or model.body_parentid[b] == bd]
        mass = float(sum(model.body_mass[b] for b in sub))
        ax = model.jnt_axis[jid] / np.linalg.norm(model.jnt_axis[jid])
        v = model.body_ipos[bd] - model.jnt_pos[jid]
        lever = float(np.linalg.norm(v - ax * (v @ ax))) or 0.2
        rows.append(
            dict(
                name="toy_chest_lid_stay",
                type="JointFriction",
                bind=dict(frictionloss=["toy_chest_lid"]),
                params=dict(value=round(max(0.3, 0.5 * mass * 9.81 * lever), 3)),
            )
        )
        rows.append(dict(name="toy_chest_lid", type="Latch", bind=dict(door="toy_chest_lid")))  # reads open / closed
    return rows


def bind(m, d, loc, ctx):
    import types

    # bindings.make finds S06's lights in the look's light list or in the room's Scene (scene.light_rows); the home's look does not list
    # them under these names, so the rows are passed here, or the rockers would bind but their Lamps would never be made
    if ctx.get("home"):
        loc = dict(loc, scene=types.SimpleNamespace(light_rows=dict.fromkeys(loc.get("light_rows") or [])))
    B, FR = make(m, d, loc)
    start = {"night": "20:00", "evening": "18:30"}.get(ctx.get("time", "day"), "10:00")
    return B, FR, {"clock": {"start": start}, "liquid": {}, "light": {}, "heat": {}}
