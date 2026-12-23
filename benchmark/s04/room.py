"""Build the S04 care bathroom from its layout table (layout v2, room local frame) and its published assets.

The table is written by the room's private layout generator; this module only reads it. Row kinds: object, xml, camera,
step (code-built fixtures, STEPS) and light (renderer lights with fixture, switch and presets). A `zone` key names the room
zone a row belongs to; `purpose` marks review and storage cameras.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import mujoco
import numpy as np

from benchmark.common import wheel_rolling
from benchmark.objects.bathroom import column, shower
from benchmark.shared import care, pump
from roboaide.physics import selfcollide, table_rules
from roboaide.resident.person import Resident

DATA = Path(__file__).resolve().parent / "data"
LAYOUT = DATA / "layout.json"
OPENINGS = DATA / "openings.json"
SETTLED = DATA / "room_state.json"
RESIDENT_OPENINGS = DATA / "room_state.json"        # its "people" "openings"     # the resident seated on the toilet / on the shower seat (S01 format)
LIGHTING_MODES = ("day", "evening", "night", "off")
OPTIONS = {"lighting": list(LIGHTING_MODES)}
LIGHT_EXPOSURE = 1.5            # S01's day base exposure (presets.DAY); review cameras are metered from it
NIGHT_GLOW = "bath_night_light_glow"
ROCKER_LIGHTS = ()             # every lamp starts as its row's preset says; the switches' bindings (bindings.make) start on the same side
# (no CEILING_BASE -> ceiling_lamp_diffuser look swap: no row builds that body,
# the ceiling lights are the 4 kit downlights and the vanity slot)
SOAP_PAIR = ("wash_soap_bottle_prim0", "wash_soap_head_prim1")
# Joints of the settled opening may differ from the table's start values by this much and still take the settled value.
SETTLED_ATOL = 1e-5


def layout():
    return json.loads(LAYOUT.read_text(encoding="utf-8"))


def openings():
    return json.loads(OPENINGS.read_text(encoding="utf-8"))


def rows(kind):
    return [r for r in layout()["rows"] if kind in r]


def lighting_mode(mode):
    mode = {"morning": "day"}.get(mode, mode)
    if mode not in LIGHTING_MODES:
        raise ValueError(f"S04 lighting must be one of {LIGHTING_MODES}, got {mode!r}")
    return mode


def lamp(row):
    """A light row's power and colour by S01's photometry: rows give lumens and a colour temperature, converted
    by presets.power_from_lumens (the same conversion as presets.lamp_power, white balance 4000 K) and CCT_RGB; the visible glowing
    part gets L = lumens / (pi * glow area) (as presets.lamp_emit)."""
    from roboaide.render import presets
    color = presets.CCT_RGB[int(row["cct"])]
    power = presets.power_from_lumens(row["lumens"], row["cct"])
    emit = power / (3.14159 * float(row["glow_area_m2"]))
    if row["light"] in NIGHT_GLOWS:
        return power, list(color), NIGHT_GLOW                # night lights: a fixed soft glow, not the lumen rule (S01's value)
    if row["light"] in NIGHT_STRIPS:
        return power, list(color), min(emit, NIGHT_STRIP_MAX)   # night-route LED strips: soft, never clipped
    kind = lights_spec()["lights"].get(row["light"], {}).get("kind")
    if kind in SHADE_CAPS:
        # home glow rule: a shade is lit, never blown out. Each kind has a cap and the lumens at which it was set;
        # below those lumens the capped strength follows them (dimming a local lamp dims its glow too)
        cap, ref = SHADE_CAPS[kind]
        emit = min(emit, cap * min(1.0, float(row["lumens"]) / ref))
    if kind in SHADE_KINDS:                                  # wall lamps' shades at most the local-lamp shade cap
        from roboaide.render import presets
        emit = min(emit, presets.SHADE_GLOW_MAX)
    return power, list(color), emit


# Home glow rule: a lamp shade's emission follows its lumens up to strength 1.0 (~700 cd/m2); the light
# object keeps the full power. S04's shades: the two opal sconces (300 lm on 0.045 m2 would be 4.56).
# kind: (cap, lumens at which the cap was set). Strength 1.0 is about 700 cd/m2. sconce: the opal shades (1.0 at 300 lm);
# niche: the linen cabinet's accent strip, kept soft (0.5 at 180 lm; uncapped it measured 3303 cd/m2, 0.9 % clipped);
# task: the magnifier's ring (1.0 at its 60 lm; uncapped: 2527 cd/m2, 1.8 % clipped)
# ceiling: the round opal main light (1.0 at its 1500 lm, as S01's dome);
# mirror: the mirror cabinet's halo and under-light diffusers (a glow >= 0.6 stood out; 0.6 at 220 lm);
# task: capped at 0.6 too, so the magnifier ring reads 0.5 at its 50 lm
# night lights (S01 values): the plug-in night light (6 lm, 2200 K) and the path light's lens glow at a fixed 0.25
# (about 100 cd/m2 amber, the dimmest glow in the room); the lumen rule gave 1.34 and 16.8, near-white on the face
NIGHT_GLOW, NIGHT_GLOWS = 0.25, ("bath_night_light_glow", "bath_path_glow")
# night-route LED strips keep their lumens for the route; their visible glow is capped like a dim LED strip (the lumen rule gives
# plinth 7.3, toe-kick 3.2, WC niche 1.6)
NIGHT_STRIP_MAX, NIGHT_STRIPS = 0.4, ("bath_linen_plinth", "bath_toekick", "bath_wc_niche")
SHADE_KINDS = ("sconce",)        # local (wall) lamps: presets.SHADE_GLOW_MAX
SHADE_CAPS = {"ceiling": (1.0, 1500.0), "sconce": (1.0, 300.0), "niche": (0.5, 180.0), "task": (0.6, 60.0), "mirror": (0.6, 220.0)}


LIGHTS = DATA / "lights.json"          # the lights spec: lights, presets all_on / one_on, glows


def lights_spec():
    return json.loads(LIGHTS.read_text()) if LIGHTS.exists() else dict(lights={}, presets=dict(one_on=[]))


def light_on(row, mode, preset=None):
    """Is the light of this row on: preset None = the row's time-of-day preset (review renders); "all_on" = every light
    of the spec on, plus lights.json all_on_also (the night route and the glows: every light on); "one_on:<light>" = only
    that light of the spec. Otherwise glows (not in the spec) keep their time-of-day preset."""
    mode = lighting_mode(mode)
    if mode == "off":
        return 0.0
    ls = lights_spec()
    spec = ls["lights"]
    if preset == "all_on" and (row["light"] in spec or row["light"] in ls.get("all_on_also", ())):
        return 1.0                                   # ALL lights on, the night route and the glows included
    if preset is None or row["light"] not in spec:
        from benchmark.composition import lamp_on
        return lamp_on(row, mode, {})                  # by day on; S04's default otherwise: a light without a preset is off
    if preset == "all_on":
        return 1.0
    if preset.startswith("one_on:"):
        name = preset.split(":", 1)[1]
        if [name] not in lights_spec()["presets"]["one_on"]:
            raise ValueError(f"S04 lights: {name} is not a one_on choice of lights.json")
        return 1.0 if row["light"] == name else 0.0
    raise ValueError(f"S04 lights preset must be all_on or one_on:<light>, got {preset!r}")


def lighting(assets, mode, preset=None):
    """The look's lights from the table's light rows (lumens and colour temperature, S01's conversion); a light is on when its
    preset for this mode is on. Sky, sun, backdrop and the base exposure are S01's presets unchanged; the
    review renderer meters each camera within S01's auto-exposure limits (ae_limits)."""
    from roboaide.render import presets

    mode = lighting_mode(mode)
    present = {a["body"] for a in assets}
    lights, targets, state = [], {}, {}
    for r in rows("light"):
        if r["fixture"] not in present:
            raise ValueError(f"S04 light {r['light']} is missing its fixture {r['fixture']}")
        on = 0.0 if r["light"] in ROCKER_LIGHTS else light_on(r, mode, preset)
        power, color, emit = lamp(r)
        light = dict(name=r["light"], type="AREA", parent=r["fixture"], pos=r["pos"], dir=r["dir"], shape=r["shape"],
                     size=r["size"], power=power, color=color, on=on, glossy=False, lumens=r["lumens"], cct=r["cct"])
        if "spread_deg" in r:
            light["spread"] = r["spread_deg"]
        lights.append(light)
        if lights_spec()["lights"].get(r["light"], {}).get("kind") == "downlight":
            # the kit downlight's lens glow from presets.downlight_lens (lens strength from the
            # lumens, not capped; look only, so the cone mirrors it), on <light>_trim
            from roboaide.render import presets
            targets[r["light"]] = [presets.downlight_lens(t["body"], float(r["lumens"]), int(r["cct"])) if t.get("object") == "lens" else t
                                   for t in r["targets"]]
        else:
            targets[r["light"]] = [dict(t, emit=round(emit, 3), color=color) if t.get("look_only") else t for t in r["targets"]]
        state[f"emission:{r['light']}"] = on
    look = dict(assets=assets, lights=lights, targets=targets, state0=state, ambient=0., glass_shadows=True)
    # Sky and sun are S01's presets unchanged; S01's projected backdrop is not used in the home: the camera
    # sees the HDRI as the infinite world (the single-room shell of the bathroom has no window).
    if mode in ("night", "off"):
        P = presets.NIGHT
        presets._sky(look, P["sky"], (.30, .42, 1.0), portal=False)
    elif mode == "evening":
        P = presets.EVENING
        presets._sky(look, P["sky"], (.45, .60, 1.0), portal=False)
    else:
        P = presets.DAY
        look["sun"] = dict(dir=(-0.33, 0.86, -0.43), strength=P["sun"], color=(1.0, 0.90, 0.76), angle=1.2)
        presets._sky(look, P["sky"], (.92, .96, 1.05), portal=False)
    look["exposure"] = P["exposure"]
    look["ae_limits"] = dict(P["ae"])
    return look


class Scene(care.CareScene):
    """S01's scene builder plus the S04 row kinds (step rows with arguments, light rows read by lighting())."""

    def add(self, row):
        if "light" in row:
            return
        if "step" in row:
            STEPS[row["step"]](self, row)
            return
        if "camera" in row:
            self.camera(row["camera"], row["pos"], row["target"], row.get("fovy", 60))
            return
        start = len(self.world)
        super().add(row)
        if row.get("object") == "door_bath_hinged_af2":
            fragment, pair = _cam_follower(self.world[start:], row["name"])
            self.world = self.world[:start] + fragment
            self.contact += pair
        if row.get("object") == "pump_bottle_counter":
            fragment, stop = pump.install(self.world[start:], row["name"])
            self.world = self.world[:start] + fragment
            self.contact += stop
        if row.get("object") == "wheelchair_pad_offset":
            _wheelchair_contacts(self, row, start)


def _cam_follower(fragment, key):
    """Bridge the missing tail of the bolt inside the hinged door's lock case.

    The published lever has a 3 mm cam pin 24 mm above its pivot. The bolt's
    collision hull ends at the nose, beyond the pin's arc. Supply only the
    follower face and only its contact with the pin. At rest it has 0.45 mm
    clearance. The return spring and the roller at the jamb remain physical.
    """
    root = ElementTree.fromstring(f"<root>{fragment}</root>")
    latch = root.find(f".//body[@name='{key}_latch']")
    ElementTree.SubElement(latch, "geom", name=f"{key}_follower", type="box", group="3",
                           pos=".50555 -.02 1.022", size=".003 .005 .008",
                           mass="0", contype="0", conaffinity="0", rgba="0 0 0 0")
    pair = (f'<pair geom1="{key}_lever_c20" geom2="{key}_follower" condim="1" '
            'solref=".002 1" solimp=".95 .99 .00025 .5 2"/>')
    return "".join(ElementTree.tostring(c, encoding="unicode") for c in root), pair


def _wheelchair_contacts(scene, row, start):
    """The wheelchair derivative keeps S01's wheelchair collision pieces: reuse the reviewed pair rules of S01's wheelchair."""
    if row.get("name") != "wheelchair" or row.get("fixed", True) or not row.get("raw"):
        raise ValueError("The S04 wheelchair derivative needs the raw, movable wheelchair instance.")
    asset = scene.used["wheelchair"]
    policy = selfcollide.table()["assets"]["wheelchair"]
    if not asset.meta.get("self_collide") or selfcollide.signature(asset.meta) != policy["signature"]:
        raise ValueError("The S04 wheelchair derivative changed the reviewed contact structure.")
    scene.contact += selfcollide.contact_xml(SimpleNamespace(name="wheelchair", meta=asset.meta), "wheelchair",
                                             body_xml=scene.world[start:])


def place_shower(scene, row):
    """Folding seat, suction handle on its panel, and the thermostatic mixer at the shower wall."""
    parts = shower.shower_fragments(origin=row["origin"], yaw_deg=row.get("yaw_deg", 0.0), panel=row.get("panel"),
                                           assets=row.get("assets"))
    for key in ("world", "contact", "actuator"):
        setattr(scene, key, getattr(scene, key) + parts.get(key, ""))
    scene.mesh += parts["assets"]
    scene.looks.extend(parts["look"]["assets"])
    scene.used.update(parts["used"])
    scene.info.update(parts["info"])


def place_shell(scene, row):
    """The interim enclosure from shell.json (single-room mode; the whole home uses the home shell): kit-a finishes by id."""
    from . import shell_standin
    world, assets, finishes = shell_standin.build()
    scene.world += world
    scene.mesh += assets
    scene.shell_finishes = finishes


def place_context(scene, row):
    """S01 beyond the hinged door (render-only context box) for the room's own views through the door. Room mode only: the layout row is
    marked room_only, and the home build (S01 itself stands there) leaves it out."""
    from . import shell_standin
    have = list(getattr(scene, "shell_finishes", None) or [])
    world, assets, finishes = shell_standin.build_context(have=have)
    scene.world += world
    scene.mesh += assets
    scene.shell_finishes = sorted(set(have) | set(finishes))


STEPS = {"shower": place_shower, "column": column.place_column, "shell_standin": place_shell, "shell_context": place_context}


def _pair(params, first, second):
    p = selfcollide.mix(params[first], params[second])

    def values(name):
        return " ".join(f"{x:.7g}" for x in p[name])
    return (f'<pair geom1="{first}" geom2="{second}" condim="{p["condim"]}" friction="{values("friction")}" '
            f'solref="{values("solref")}" solimp="{values("solimp")}" margin="0" gap="0"/>')


SOFTFIX = DATA / "soft.json"
SOFTFIX_ON = True        # False: the room before the attachments (for re-running the softfix tool)
SOFTFIX_PENDING = ("bath_towel", "clean_clothes")     # prepare-shower provisions: free and task-handled, pending task finalisation (main)


ATTACHED = {}            # body -> {"joint": its free joint's name, "start": [x y z qw qx qy qz]}: the bodies attach_static fixed in the last
                         # build, with the free pose the table gives them (the settled record stores their pose under that joint so a
                         # build without the attachments, e.g. the home build, starts them where the room shows them)


def attach_static(world):
    """Soft goods in storage and decor become static children of their support (S06's method):
    each row of data/soft.json (softfix tool output, curated) moves the item's root body under its support body at the settled pose
    in the support's frame and removes its free joint; names are kept. Rows whose body or support is absent are skipped."""
    import xml.etree.ElementTree as ET
    if not SOFTFIX.exists() or not SOFTFIX_ON:
        return world, 0
    ATTACHED.clear()
    rows = [r for r in json.loads(SOFTFIX.read_text())["rows"] if r.get("proposal") == "attach" and r["instance"] not in SOFTFIX_PENDING]
    if not rows:
        return world, 0
    root = ET.fromstring("<w>" + world + "</w>")
    parent, byname = {}, {}
    for el in root.iter():
        for ch in el:
            parent[ch] = el
            if ch.tag == "body" and ch.get("name"):
                byname[ch.get("name")] = ch
    moved = 0
    for r in rows:
        body = byname.get(r["body"])
        sup = root if r["support"] == "world" else byname.get(r["support"])
        if body is None or sup is None:
            continue
        for ch in list(body):
            if ch.tag == "freejoint" or (ch.tag == "joint" and ch.get("type") == "free"):
                if ch.get("name") and not any(body.get(k) for k in ("euler", "axisangle", "xyaxes", "zaxis")):
                    pos = [float(v) for v in (body.get("pos") or "0 0 0").split()]
                    quat = [float(v) for v in (body.get("quat") or "1 0 0 0").split()]
                    ATTACHED[r["body"]] = dict(joint=ch.get("name"), start=pos + quat)
                body.remove(ch)
        for k in ("euler", "axisangle", "xyaxes", "zaxis"):
            body.attrib.pop(k, None)
        body.set("pos", " ".join(f"{v:.6f}" for v in r["pos"]))
        body.set("quat", " ".join(f"{v:.7f}" for v in r["quat"]))
        parent[body].remove(body)
        sup.append(body)
        parent[body] = sup
        moved += 1
    return "".join(ET.tostring(ch, encoding="unicode") for ch in root), moved


def _omitted(row, omit):
    """A layout row an opening leaves out (openings.json `omit`: instance names): the object row and its xml rows (welds, excludes)."""
    if row.get("name") in omit:
        return True
    return "xml" in row and any(f'"{o}_' in row["xml"] for o in omit)


@table_rules.room_build("s04")
def build(lighting_time="day", omit=(), lights=None):
    scene = Scene(meta_equality=True)
    scene.state = "wheelchair"
    for row in layout()["rows"]:
        if omit and _omitted(row, omit):
            continue
        scene.add(row)
    # the legacy slider's soft-close actuator; the hinged door (door_bath_hinged_af2) has none (light interior door, no closer)
    if scene.used["bath_door"].meta.get("actuator"):
        scene.actuator += scene.used["bath_door"].meta["actuator"].replace("{P}", "bath_door_")
    # the folding reacher's magnet (adhesion actuator, driven by its Reacher behaviour; 0 N until it touches iron)
    for prefix, a in scene.used.items():
        if a.name in META_ACTUATED and a.meta.get("actuator"):
            scene.actuator += a.meta["actuator"].replace("{P}", prefix + "_")
    # Parent-child parts that must block each other: the soap bottle and its pump head. (The vanity's press stopper is held by its
    # joint limits and PushLatch; it needs no seat contact.)
    scene.world, scene.softfix_attached = attach_static(scene.world)
    params = selfcollide._geom_params(scene.world)
    scene.contact += _pair(params, *SOAP_PAIR)
    look = lighting(scene.looks, lighting_time, lights)
    if getattr(scene, "shell_finishes", None):
        from . import shell_standin
        look.setdefault("textures", {}).update(shell_standin.textures(scene.shell_finishes))
    look["targets"]["bath_soap_fresh_stream"] = [dict(body="wash_soap_head", object="Soap falling at outlet")]
    look["state0"]["visible:bath_soap_fresh_stream"] = False
    return dict(assets=scene.mesh, world=scene.world, contact=scene.contact, equality=scene.equality,
                actuator=scene.actuator, used=scene.used, info=scene.info, look=look,
                soft_mounts=dict(getattr(scene, "soft_mounts", None) or {}),
                soft_proxies=list(getattr(scene, "soft_proxies", None) or []))


SLEEP_ALLOWED = ("shower_handle_bar",          # the parked suction grab bar: its cups' adhesion is 0 while parked
                 "f_floor_15_handle")          # the folding reacher on the floor: its magnet is an adhesion actuator at ctrl 0
                                               # while parked, no force; a touch wakes it, a ctrl change wakes everything (speed.step)
META_ACTUATED = {"reacher_folding"}      # objects whose published actuators the room adds (the bath door's is added by name above)       # trees the engine keeps awake only because they carry an actuator (the parked grab bar's
                                            # adhesion cups); they still wake on contact (0 trees awake 3 s after the start)


def allow_sleep(model):
    """Let the parked suction grab bar sleep (the engine never sleeps a tree with actuators; its cups' adhesion is 0 while parked).
    Call after sleep is enabled."""
    n = 0
    for name in SLEEP_ALLOWED:
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if b >= 0 and model.body_treeid[b] >= 0:
            model.tree_sleep_policy[model.body_treeid[b]] = int(mujoco.mjtSleepPolicy.mjSLEEP_ALLOWED)
            n += 1
    return n


def _move_wheelchair(model, data, dx, dy, dyaw_deg=0.0):
    """Park the wheelchair (and its cushion) elsewhere for an opening (the carer parks the chair beside the basin so a
    robot can reach the mirror cabinet): the chair and its separate cushion is turned by dyaw about the chair's
    root and shifted by (dx, dy), before the resident is posed relative to the chair."""
    from scipy.spatial.transform import Rotation
    free = [j for j in range(model.njnt) if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
            and model.body(model.jnt_bodyid[j]).name in ("wheelchair_frame_r", "wheelchair_cushion_cushion")]
    if not free:
        return
    root = min(free, key=lambda j: len(model.body(model.jnt_bodyid[j]).name))
    c = data.qpos[model.jnt_qposadr[root]:model.jnt_qposadr[root] + 3].copy()
    R = Rotation.from_euler("z", dyaw_deg, degrees=True)
    for j in free:
        a = model.jnt_qposadr[j]
        p, q = data.qpos[a:a + 3].copy(), data.qpos[a + 3:a + 7].copy()
        data.qpos[a:a + 3] = c + R.apply(p - c) + np.array([dx, dy, 0.0])
        data.qpos[a + 3:a + 7] = (R * Rotation.from_quat(q, scalar_first=True)).as_quat(scalar_first=True)
    mujoco.mj_kinematics(model, data)




def compile_occupied(*, robot=None, robot_pose=None, hands=("R",), asleep=False, use_settled=True, standin=False,
                     lighting_time="day", opening="wheelchair", lights=None, objects=()):
    """Compile the bathroom with S01's published passive resident in his braked wheelchair. lights: the opening's light preset
    (all_on | one_on:<light>; default: the opening's `lights`, else the time-of-day presets)."""
    from roboaide.physics.model import build as build_model
    from roboaide.robots import tool_layer

    spec = openings()[opening]
    scene = build(lighting_time=lighting_time, omit=tuple(spec.get("omit", ())), lights=lights or spec.get("lights"))
    from benchmark.objects import place
    place(scene, objects)
    if spec.get("flex_towel"):                  # the cloth task's flex towel: only in the openings that name it (towel.py)
        from benchmark.objects.bathroom import towel
        scene["hooks"] = {r["name"]: r for r in layout()["rows"] if "name" in r}
        towel.install(scene, spec["flex_towel"])
    if standin:
        x, y, _ = spec["approach"][0]
        from roboaide.harness.stand_in import mocap_xml
        scene["world"] += mocap_xml(x, y)
    human = care.make_resident("wheelchair", asleep=asleep)
    driver = None
    if robot is None:
        model, data = build_model(scene, [human])
    else:
        pose = robot_pose if robot_pose is not None else spec["approach"][0]
        model, data, driver = tool_layer.build(scene, [human], robot, pose)
    wheel_rolling(model, ("floor", "floor_west", "floor_slot_south", "floor_slot_north"))
    if spec.get("flex_towel"):
        from benchmark.objects.bathroom import towel
        towel.air_damping(model, towel.definition(spec["flex_towel"].get("definition", "towel_hand_flex")))
    care.set_wheelchair(model, data, "lying")          # S01's published locked-brake configuration
    if spec.get("wheelchair_move"):
        _move_wheelchair(model, data, *spec["wheelchair_move"])
    if spec.get("door_open", True):
        door = model.joint("bath_door_door")
        hinged = int(model.jnt_type[door.id]) == int(mujoco.mjtJoint.mjJNT_HINGE)
        # the hinged door (door_bath_hinged_af2, joint "door") parks at 90 deg against its stop; the
        # legacy slider opened to its travel end and drove its rollers through the couplings
        data.qpos[door.qposadr[0]] = min(door.range[1], np.pi / 2) if hinged else door.range[1]
        for end in ("n", "s"):
            for wheel in (0, 1):
                try:
                    roller = model.joint(f"bath_door_wheel_{end}{wheel}")
                    coupling = model.equality(f"bath_door_roll_{end}{wheel}")
                except KeyError:
                    continue                   # hinged door: no rollers
                slide = data.qpos[door.qposadr[0]] - model.qpos0[door.qposadr[0]]
                qa = roller.qposadr[0]
                data.qpos[qa] = model.qpos0[qa] + np.polynomial.polynomial.polyval(slide, coupling.data[:5])
    posture = spec.get("resident", "wheelchair")
    if posture == "wheelchair":
        human._state = "wheelchair"
        care.pose_wheelchair(human)
    else:
        # seated on a fixture: the fixture's joints first (seat down and pinned, lid up), then the published opening placed
        # relative to its anchor body; the record names its tone posture ("edge": seated, no backrest, feet on the floor)
        from roboaide.resident import joints
        for name, value in spec.get("joints", {}).items():
            data.qpos[model.joint(name).qposadr[0]] = value
        mujoco.mj_kinematics(model, data)
        joints.apply_opening(human, posture, path=str(RESIDENT_OPENINGS))
        human.freeze()
        human._state = human._opening["state"]
    mujoco.mj_forward(model, data)
    body = care.resident_stepper(model, data, human).body
    if use_settled:
        apply_settled(model, data, opening)
    seat_pool_sheets(model, data)
    mujoco.mj_forward(model, data)
    resident = Resident(model, data, human, body, posture, hands=hands, asleep=asleep)
    return model, data, resident, scene, driver


def seat_pool_sheets(model, data):
    """The dispensers' pooled sheets (<P>_s<i>_sheet, held by the weld <P>_hold<i>) start exactly at their weld pose on the
    (settled) pack. The settle tool runs without behaviours, so there all pooled sheets collide and push each other; in an episode the
    SheetDispenser keeps only the presented sheet colliding, and settled sheet poses then relax back by 1-2 cm. The pooled
    sheets behind the exposed one are parked (no collision, hidden) as the behaviour does at step 0 (r3g: shared set 4's tissue sheets
    overlapped each other by 4.9 mm in the behaviour-less check)."""
    import re
    mujoco.mj_kinematics(model, data)
    for e in range(model.neq):
        name = model.equality(e).name
        if not re.search(r"_hold\d+$", name) or int(model.eq_type[e]) != int(mujoco.mjtEq.mjEQ_WELD):
            continue
        b1, b2 = int(model.eq_obj1id[e]), int(model.eq_obj2id[e])
        j = int(model.body_jntadr[b2])
        if j < 0 or int(model.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        rp, rq = model.eq_data[e, 3:6], model.eq_data[e, 6:10]
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, data.xquat[b1], rq)
        a = int(model.jnt_qposadr[j])
        data.qpos[a:a + 3] = data.xpos[b1] + data.xmat[b1].reshape(3, 3) @ rp
        data.qpos[a + 3:a + 7] = q
        data.qvel[int(model.jnt_dofadr[j]):int(model.jnt_dofadr[j]) + 6] = 0.0
        if int(re.search(r"_hold(\d+)$", name).group(1)) != 0:
            # only the exposed sheet (index 0 at the start) collides and shows: the SheetDispenser's own step-0 state (collide = [i == 0]),
            # set here so that tools running without behaviours (check, stress, settle) see the same scene; the behaviour restores the
            # compile-time collision values of a sheet when it becomes exposed (core.parked)
            from roboaide.behaviors.core import park_body
            park_body(model, data, b2)


def joint_slices(model):
    for joint_id in range(model.njnt):
        joint = model.joint(joint_id)
        if joint.name and not joint.name.startswith("robot/"):
            start = int(joint.qposadr[0])
            end = int(model.jnt_qposadr[joint_id + 1]) if joint_id + 1 < model.njnt else model.nq
            yield joint.name, slice(start, end)


# The current wheelchair: entries of a record settled with the older chair that the settle tool does
# not resume: the brake, its new shoe arm and roller, the pad (now its spring compression), the chair's internals and the cushion
# (set_wheelchair locks the brakes at WC_LOCK in qpos0; the cushion stays at its layout pose, centred on the seat rails)
CHAIR_STALE = ("wheelchair_brake_", "wheelchair_shoe_", "wheelchair_shoearm_", "wheelchair_roller_", "wheelchair_fold",
               "wheelchair_brace_", "wheelchair_sling_", "wheelchair_back_", "wheelchair_cushion")


def apply_settled(model, data, opening="wheelchair", check_layout=True, skip=()):
    """Apply the settled opening to every joint whose start value matches the table. Returns the joints that were not applied
    (missing from the record, or a start value that no longer matches): a non-empty list means the room must be settled again.
    check_layout=False is for the settle tool only (it resumes from the previous record after a change to the table); skip: joint name
    prefixes the settle tool does not resume (the older chair's entries, CHAIR_STALE)."""
    if not SETTLED.exists():
        return None
    record = json.loads(SETTLED.read_text(encoding="utf-8"))
    if check_layout and record["layout_sha256"] != hashlib.sha256(LAYOUT.read_bytes()).hexdigest():
        raise ValueError("S04 layout changed. Settle the room again with its settle tool.")
    if opening not in record:
        if check_layout or "wheelchair" not in record:
            return [name for name, _ in joint_slices(model)]
        opening = "wheelchair"          # settle tool, new opening: resume the room from the wheelchair opening's record
    poses = record[opening]
    stale = []
    # free roots first, then every other joint; a joint inside a free object's tree (lid, cap, cord, jaw, ...) is applied only when
    # its tree's root was (S02's rule: a tree joint settled with one root pose is wrong with another)
    applied_roots = set()
    free = int(mujoco.mjtJoint.mjJNT_FREE)
    slices = sorted(joint_slices(model), key=lambda js: int(model.jnt_type[model.joint(js[0]).id]) != free)
    for name, sl in slices:
        j = model.joint(name).id
        root = int(model.body_rootid[model.jnt_bodyid[j]])
        rj = int(model.body_jntadr[root])
        in_free_tree = rj >= 0 and int(model.jnt_type[rj]) == free
        if in_free_tree and int(model.jnt_type[j]) != free and root not in applied_roots:
            stale.append(name)
            continue
        if name not in poses or (skip and name.startswith(tuple(skip))):
            stale.append(name)
            continue
        start, end = poses[name]
        if len(start) != sl.stop - sl.start or not np.allclose(data.qpos[sl], start, rtol=0.0, atol=SETTLED_ATOL):
            stale.append(name)
            continue
        data.qpos[sl] = end
        if int(model.jnt_type[j]) == free:
            applied_roots.add(int(model.jnt_bodyid[j]))
    return stale
