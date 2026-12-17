"""Each room as home mode takes it: the room built in its own local frame by its own builder, without its stand-in enclosure (the
shell builds the real one), plus its look (lamps, targets, textures) in the room's frame and names.

    local(room, time="day") -> dict(scene=dict(assets, world, contact, equality, actuator), look=..., qinit={joint: value}, gaps=[...],
                                    skipped=[...], cameras={...})

Contract for rooms (docs/home-mode.md): a room module benchmark/<room>/room.py may define

    home_scene(time="day") -> the same dict as local() returns

and home mode uses it as it is. Until a room has one, the adapters below build it from the room's public pieces (its Scene class,
layout(), STEPS, lamp conversion) and leave out the rows of its stand-in enclosure: S02 provisional_shell / massing, S03 the shell
step, S04 the S01 room_shell copy, S01's bath door and its floor boxes, S05 standin_shell, S06 temp_enclosure. Home mode never edits a
room's files: what does not fit is listed in `gaps`.
"""
import importlib
import json
import os
import re

from roboaide import paths

ENCLOSURE_STEPS = {"provisional_shell", "standin_shell", "temp_enclosure", "shell", "massing"}


def _module(room):
    return importlib.import_module(f"benchmark.{room}.room")


ALL_ON = dict(evening=1.0, night=1.0)     # a lamp without a preset for the time: on in the evening and at night


def lamp_on(row, time="day", default=ALL_ON):
    """The on factor (0 = off, else a dimming factor) of a layout `light` row at a time of day. By day every lamp is on at full level
    (the home keeps its lights on by day, as S01's care room; the exposure is calibrated for it), whatever the row's day preset says.
    Evening and night: the row's `presets` {evening|night: bool or factor} over `default` (each room keeps its own default for rows
    without a preset). "morning" is the day."""
    if time in ("day", "morning"):
        return 1.0
    on = dict(default)
    for k, v in (row.get("presets") or {}).items():
        on[k] = float(v) if not isinstance(v, bool) else (1.0 if v else 0.0)
    return on.get(time, 0.0)


def lamp_row(row, time="day", default_kelvin=3000, lm_per_w=90.0):
    """A layout v2 `light` row as a renderer light with S01's conversion (presets.power_from_lumens, CCT_RGB; white balance 4000 K).
    Keys accepted: lm | lumens | power_w (x lm_per_w), kelvin | cct, kind area|spot|point, size, dir, presets {day|evening|night}.
    By day every lamp is on (lamp_on)."""
    from roboaide.render import presets
    f = lamp_on(row, time)
    if f <= 0:
        return None
    k = int(row.get("kelvin", row.get("cct", default_kelvin)))
    k = min(presets.CCT_RGB, key=lambda c: abs(c - k))
    lm = float(row.get("lm") or row.get("lumens") or float(row.get("power_w", 10.0)) * lm_per_w)
    kind = str(row.get("kind", "area")).upper()
    cone = float(row.get("spot_deg", 60.0)) if kind == "SPOT" else None            # a spot's lumens leave through its cone (presets)
    L = dict(name=row.get("light") or row.get("name"), pos=tuple(row["pos"]), power=presets.power_from_lumens(lm * f, k, cone=cone, blend=0.5),
             color=tuple(presets.CCT_RGB[k]), type=kind if kind in ("AREA", "SPOT", "POINT") else "AREA", lumens=round(lm * f, 1), kelvin=k)
    if row.get("fixture") and row.get("parent_relative"):
        L["parent"] = row["fixture"]
    if L["type"] == "AREA":
        s = row.get("size", (0.3, 0.3))
        L["size"] = tuple(s) if isinstance(s, (list, tuple)) and len(s) == 2 else (float(s if not isinstance(s, (list, tuple)) else s[0]),) * 2
        L["dir"] = tuple(row.get("dir", (0.0, 0.0, -1.0)))
    else:
        s = row.get("size") or [0.05]
        L["radius"] = float(s[0] if isinstance(s, (list, tuple)) else s) / 2
        L["dir"] = tuple(row.get("dir", (0.0, 0.0, -1.0)))
        if L["type"] == "SPOT":
            L["spot"], L["blend"] = cone, 0.5
    return L


def _sky_free(lights):
    return [L for L in lights if not L.get("portal") and not str(L.get("name", "")).startswith("sky_portal")]


def _scene(S):
    eq, dup = _dedupe_named(getattr(S, "equality", ""))
    if dup:
        MISSING.setdefault("_dup_equality", []).extend(dup)
    return dict(assets=S.mesh, world=S.world, contact=S.contact, equality=eq, actuator=getattr(S, "actuator", ""))


MISSING = {}


def _dedupe_named(xml):
    """Equality elements with a repeated name (a room that adds an object's meta equality twice): keep the first, list the rest."""
    import re
    seen, out, dup = set(), [], []
    for m in re.finditer(r"<[a-z]+\b[^<>]*/>", xml):
        el = m.group(0)
        n = re.search(r'\bname="([^"]+)"', el)
        if n and n.group(1) in seen:
            dup.append(n.group(1))
            continue
        if n:
            seen.add(n.group(1))
        out.append(el)
    return "".join(out), dup


def _add(S, row, skipped):
    """Add a row; a row whose object is not in the pack (a layout ahead of its publishing) is left out and listed."""
    if row.get("resident_only"):                         # a room's own copy of the old person's things (S04's chair and cushion):
        skipped.append(f"object {row.get('name') or row.get('object')} ({row.get('object')}): resident_only; the old person's one "
                       "wheelchair is S01's in home mode")
        return
    try:
        S.add(row)
    except FileNotFoundError as e:
        obj = row.get("object") or row.get("step")
        skipped.append(f"not in the pack: {obj} ({os.path.basename(os.path.dirname(str(e.filename or '')))})")


# ------------------------------------------------------------------------------------------------------------------------- adapters
S01_HOME_DROP = {"corridor"}      # S01's single-room context outside its walls (x -3.4..4.4, y 2.9..4.9): the home's living room and kitchen
HOME_SHELL = "room_shell_home"   # S01's room_shell replaced in home mode by the published variant
                                 # (S04's room_shell_shower + the win_s04_w opening); S01's single-room build is unchanged


PLAN_CUT = None                  # set by benchmark/home/build.build(plan_cut=...) for plan renders


def home_shell_available():
    return os.path.exists(os.path.join(paths.object_dir(HOME_SHELL), "object.json"))


LEGACY_BATH_DOOR = "door_bath_sliding"      # S01's barn slider (S01's layout row "bath_door")


def bath_door_owner():
    """(room, object) of the bath door in home mode, from the rooms' own layouts: S04's door when S04's layout places its own
    (door_bath_hinged_af2, joints bath_door_door / _privacy, no rollers, no bath_door_lock), otherwise S01's slider.
    The other room's row is left out, so the opening slider_s01_s04 has one door."""
    try:
        row = next((r for r in _module("s04").layout()["rows"] if r.get("name") == "bath_door" and r.get("object")), None)
    except Exception:
        row = None
    if row and row["object"] != LEGACY_BATH_DOOR:
        return "s04", row["object"]
    return "s01", LEGACY_BATH_DOOR


def bath_door_prefix():
    """The joint-name prefix of the bath door in the home model: "s04/bath_door_" or "bath_door_" (S01's, unprefixed)."""
    return "s04/bath_door_" if bath_door_owner()[0] == "s04" else "bath_door_"


def _s01(time="day", state="lying", lights=None):
    """S01 as its build() makes it (default opening: lying, lite off, TV on), row for row, with one exception: the `corridor` row, the
    stand-in corridor that S01's single-room mode puts outside its north wall, lies in the home's living room and kitchen; in home
    mode the shell builds what is outside S01's walls, so that row is left out. Nothing inside S01 changes."""

    from benchmark.s01 import room
    from roboaide.render import presets
    S = room.Scene(meta_equality=True)
    preset = lights                                       # the task-opening light preset (the name `lights` is reused below)
    S.state, S.lite = state, False
    skipped = []
    variant = home_shell_available()
    door_owner, door_obj = bath_door_owner()
    for row in room.layout(state=state, lite=False, tv_on=True, walker_folded=False, worn_cannula=False):
        if row.get("object") in S01_HOME_DROP:
            skipped.append(f"object {row['object']}: S01's single-room corridor (outside its walls; the shell builds the living room)")
            continue
        if door_owner != "s01" and row.get("name") == "bath_door" and row.get("object"):
            skipped.append(f"object bath_door ({row['object']}): the bath door is {door_owner.upper()}'s {door_obj} in home mode")
            continue
        if door_owner != "s01" and "xml" in row and '"bath_door_' in row["xml"]:
            # S01's xml rows naming its slider (the pull/damper actuators beside the entry door's closer): those elements only
            xml, n = re.subn(r'<[a-z]+\b[^<>]*"bath_door_[^"]*"[^<>]*/>', "", row["xml"])
            skipped.append(f"{n} xml element(s) of S01's bath slider ({row.get('into', 'xml')}): the bath door is {door_owner.upper()}'s")
            if not xml.strip():
                continue
            row = dict(row, xml=xml)
        if variant and row.get("object") == "room_shell":
            plan = PLAN_CUT and os.path.exists(os.path.join(paths.object_dir(HOME_SHELL + "_plan"), "object.json"))
            row = dict(row, object=HOME_SHELL + "_plan" if plan else HOME_SHELL)       # plan renders: walls cut at the plan height
            skipped.append(f"room_shell -> {HOME_SHELL} (home mode: the bath window cut, the S04 floor look)")
        if variant and "xml" in row and 'name="floor"' in row["xml"] and 'type="plane"' in row["xml"]:
            # the infinite plane would close S04's drain slot: the same geom (name, group, friction, top at z 0) as a box over S01's own
            # room (x -2.0..2.2, y -2.9..2.9); the bath's floor is S04's floor boxes (x -5.5..-2.0) with the slot
            xml = re.sub(r'type="plane" pos="[^"]*" size="[^"]*"', 'type="box" pos="0.1 0 -0.05" size="2.1 2.9 0.05"', row["xml"])
            assert 'type="box"' in xml, row["xml"]
            row = dict(row, xml=xml)
            skipped.append("S01's floor plane -> the same geom as a box over S01's room (the S04 drain slot stays open)")
        S.add(row)
    decor_textures = {}
    try:                                                 # S01's decor (benchmark/s01/decor.py), as room.build_room adds it:
        from benchmark.s01 import (
            decor as s01_decor,  # code-built mural, wainscot, rail, pinboard, painting + their textures
        )
    except ImportError:
        s01_decor = None
    if s01_decor is not None:
        d_assets, d_world = s01_decor.xml()
        S.mesh += d_assets
        S.world += d_world
        decor_textures = s01_decor.textures()
        skipped.append(f"S01 decor added as build_room adds it ({len(decor_textures)} textures)")
    lights = [dict(pos=(x, y, room.H - 0.06), size=(0.3, 0.3), power=p, color=(1.0, 0.95, 0.88)) for (x, y), p in zip(room.LAMPS, (55, 40))]
    look = dict(lights=lights, ambient=0.0, assets=S.looks, exposure=0.8, hidden=room.quilt_hidden(state, room.STATES[state][1]))
    look["sun"] = dict(dir=(0.35, 0.80, -0.48), strength=4.0, color=(1.0, 0.93, 0.82), angle=1.0)
    look = presets.s01_look(look, "standard", time=time)
    look.pop("backdrop", None)                           # no projected backdrop in the home
    if decor_textures:
        look.setdefault("textures", {}).update(decor_textures)
    if preset == "all_on":
        from benchmark.s01.devices import lights as s01_lights
        look.setdefault("state0", {}).update(s01_lights.visual_state("all_on"))
    return dict(scene=dict(assets=S.mesh, world=S.world, contact=S.contact, equality=S.equality, actuator=S.actuator),
                look=look, qinit={}, gaps=[], skipped=skipped, cameras={}, build=dict(info=S.info, used=S.used), lights=lights_check("s01", look, preset))


def _kit_fixture_rows():
    """{opening id: kit object}: rows of a room that place a kit door or window in a home opening are the shell's in home mode."""
    kit = json.load(open(_os_path("benchmark", "home", "data", "kit.json")))
    return {oid: obj for oid, obj in kit.get("openings", {}).items()}


def _os_path(*p):
    return os.path.join(paths.ROOT, *p)


def _shell_owned(row):
    """A room row that places the kit fixture of a home opening (S05, S06 place their own until they use the shell)."""
    fx = _kit_fixture_rows()
    o, n = row.get("object"), row.get("name")
    return bool(o) and (fx.get(n) == o or (o in fx.values() and n in fx))


def spec_lights(room):
    """The room's task-opening lights (benchmark/<room>/data/lights.json "lights"; about 90 % of openings have all on)."""
    p = _os_path("benchmark", room, "data", "lights.json")
    return list(json.load(open(p, encoding="utf-8"))["lights"]) if os.path.exists(p) else []


def _force_on(rows, names):
    """Light rows of the spec switched on at every time of day (the all_on preset); returns the names forced."""
    out = []
    for r in rows:
        n = r.get("light") or r.get("name")
        if n in names:
            r["presets"] = dict(r.get("presets") or {}, day=1.0, morning=1.0, evening=1.0, night=1.0)
            out.append(n)
    return out


# A light's glow targets whose names do not start with the light's name (S05's lamps write their own emission names: LAMP_TARGETS)
GLOW_ALIAS = {"s05": {"bed_wall_light": ("bed_wall_lamp_bulb",), "lamp_bedside_bulb": ("lamp_bedside_glow",)}}


def glow_targets(room, name, look):
    """The look targets a light's switch drives: a target holding the light object itself (dict(light=name)), a target named as the
    light or <light>_<part> (unless that name is another light of the look), and the room's GLOW_ALIAS names."""
    targets = look.get("targets") or {}
    others = {str(L.get("name")) for L in look.get("lights", [])} - {name}
    out = set()
    for k, specs in targets.items():
        specs = specs if isinstance(specs, list) else [specs]
        if any(isinstance(sp, dict) and sp.get("light") == name for sp in specs):
            out.add(k)
        elif (k == name or k.startswith(name + "_")) and k not in others:
            out.add(k)
    pre = name[: name.rfind("/") + 1]                  # home names: "<room>/<light>"; the alias table is in the room's own names
    out |= {pre + k for k in GLOW_ALIAS.get(room, {}).get(name[len(pre):], ()) if pre + k in targets}
    return sorted(out)


def glow_state(room, look):
    """Every lit light's glow targets start lit ("emission:<target>" 1 in look["state0"]); a target the room already set keeps its
    value. S05 and S06 give home mode their glow targets but no visual state, and the renderer starts a target without one dark,
    so S05's ceiling_main dome (and S06's downlight lenses, sconce and lamps) would render off under lights=all_on (the Lamp
    behaviours that write these states in room mode do not run for a still render). S02, S03 and S04 set them themselves."""
    st = look.setdefault("state0", {})
    for L in look.get("lights", []):
        if L.get("portal") or float(L.get("power", 1.0) or 0.0) <= 0 or float(L.get("on", 1.0)) <= 0:
            continue
        for k in glow_targets(room, str(L.get("name", "")), look):
            st.setdefault(f"emission:{k}", 1.0)
    return look


def lights_check(room, look, lights):
    """Which of the room's spec lights light in this look: a light source with power > 0 and/or a glowing target switched on.
    {"preset", "spec": [...], "lit": [...], "dark": [...], "source": {name: bool}, "emission": {name: bool}}"""
    names = spec_lights(room)
    src = {}
    for L in look.get("lights", []):
        n = str(L.get("name", ""))
        if not L.get("portal") and float(L.get("power", 1.0) or 0.0) > 0 and float(L.get("on", 1.0)) > 0:
            src[n] = True
    st = look.get("state0") or {}
    out = dict(preset=lights, spec=names, source={}, emission={}, lit=[], dark=[])
    tg = set(look.get("targets") or {}) | {k[9:] for k in st if k.startswith("emission:")}
    for n in names:
        s_ = any(k == n or k.startswith(n + "_") or k.endswith("/" + n) for k in src)
        mine = sorted(set(k for k in tg if k == n or k.startswith(n + "_")) | set(glow_targets(room, n, look)))
        e_ = any(float(st.get("emission:" + k, 0.0)) > 0 for k in mine)
        out["source"][n], out["emission"][n] = s_, (e_ if mine else None)
        ok = s_ and (e_ or not mine)                     # a switched glowing part must be on too (its light follows the switch)
        (out["lit"] if ok else out["dark"]).append(n)
    return out


def _s02(time="day", opening="empty", lights=None, drop_objects=()):
    """drop_objects: layout objects left out (the old person's one chair is S01's: S02's chair rows of his openings)."""
    m = _module("s02")
    S = m.Scene()
    skipped = []
    for row in m.layout(opening=opening, massing=False, gate=False):
        if row.get("step") in ENCLOSURE_STEPS:
            skipped.append(row["step"])
            continue
        if _shell_owned(row):
            skipped.append(f"object {row['name']} ({row['object']}): the shell places the kit fixture of this opening")
            continue
        if row.get("object") in drop_objects:
            skipped.append(f"object {row.get('name') or row['object']}: the old person's one wheelchair is S01's (moved here)")
            continue
        _add(S, row, skipped)
    if lights == "all_on":
        _force_on(S.lights, spec_lights("s02"))
    look = m.make_look(S, time)
    look = dict(assets=look["assets"], lights=_sky_free(look["lights"]), targets=look.get("targets", {}), state0=look.get("state0", {}))
    st = {}
    sf = getattr(m, "SETTLED_FILE", None)
    if sf and os.path.exists(sf):                        # the room's settled poses of this opening ({joint: [qpos0 then, settled qpos]})
        st = json.load(open(sf, encoding="utf-8")).get(opening, {})
    return dict(scene=_scene(S), look=look, qinit={}, gaps=[], skipped=skipped, cameras=S.cameras, settled=st,
                lights=lights_check("s02", look, lights), light_names=[L.get("name") for L in S.lights if isinstance(L, dict)])


def _s03(time="day", state="empty", raining=False, lights=None, drop=()):
    """drop: layout row names left out (benchmark/s03/devices/people.cleared: the loose things where an opening's person goes)."""
    m = _module("s03")
    S = m.make_scene()
    S.meta_equality = True                               # room.build: objects' meta equalities, the opening state
    S.state = state
    skipped = []
    for row in m.layout(**dict(m.DEFAULT_OPENING, time=time, state=state, raining=raining)):
        if row.get("step") in ENCLOSURE_STEPS:
            skipped.append(row["step"])
            continue
        if _shell_owned(row):
            skipped.append(f"object {row['name']} ({row['object']}): the shell places the kit fixture of this opening")
            continue
        if row.get("name") in drop:
            skipped.append(f"object {row['name']}: cleared for the old person (benchmark/s03/devices/people.CLEAR)")
            continue
        _add(S, row, skipped)
    _s03_after_rows(m, S)
    if lights == "all_on":
        _force_on(S.lights, spec_lights("s03"))
    look = dict(assets=S.looks, lights=[L for L in (m.lamp(l, time) for l in S.lights) if L], images=m.screen_images())
    if hasattr(m, "lamp_targets"):                       # S03 room.py: the lit lights' glow targets start lit ("emission:<light>" 1)
        glow = m.lamp_targets(S.lights, look["lights"])
        if glow:
            look["targets"] = glow
            look["state0"] = {f"emission:{n}": 1.0 for n in glow}
    q = {}
    st = getattr(m, "settled", None)
    return dict(scene=_scene(S), look=look, qinit=q, gaps=[], skipped=skipped, cameras=dict(S.cameras), settled=(st(f"{state}|{'wet' if raining else 'dry'}") if st else {}),
                lights=lights_check("s03", look, lights), light_names=[l.get("name") for l in S.lights if isinstance(l, dict)])


def _s03_after_rows(m, S):
    """benchmark/s03/room.build after its rows (parity, read only): fx equalities (phone cord, mailbox key, BP cuff, washer laundry),
    soft goods attached to their supports, hanger/pole exclusions, the wheelchair cushion's spring columns."""
    from roboaide.behaviors.library import entry_and_porch, laundry_and_plants, vital_signs
    if "big_button_phone_corded" in S.used and "phone_handset_big_button" in S.used:
        S.equality += entry_and_porch.phone_equality()
    if "mailbox_wall_lockable" in S.used and "key_tagged_mailbox" in S.used:
        S.equality += entry_and_porch.mailbox_equality()
    if "blood_pressure_monitor_arm" in S.used and "blood_pressure_cuff_tubed" in S.used:
        S.equality += vital_signs.bp_equality()
    laundry = {"laundry_bag_mesh": "bag"} if "laundry_bag_mesh" in S.used else {}
    if "bal_washer" in S.used and laundry:
        S.equality += laundry_and_plants.washer_equality("bal_washer", laundry, names=laundry_and_plants.NAMES_S03)
    S.soft_attached = m.attach_soft(S)
    from benchmark.shared.scissors import add_grips
    S.world = add_grips(S.world)
    if '<body name="crank_rack_carrier"' in S.world:
        for inst in sorted(S.used):
            if inst.startswith("laundry_") and f'<body name="{inst}_hanger"' in S.world:
                S.contact += f'<exclude body1="crank_rack_carrier" body2="{inst}_hanger"/>'
    if "wheelchair_cushion" in S.used:
        from benchmark.s01.devices import soft
        soft.after_put(S, S.used["wheelchair_cushion"], "wheelchair_cushion")


S04_DROP_OBJECTS = {"room_shell_shower", "room_shell", LEGACY_BATH_DOOR}


# The old person is one person with one wheelchair: S04's layout places its own empty chair and cushion in every
# opening (zone resident); the home drops them until S04 gates them by opening and the home wires him into S04 (people.py).
S04_HOME_SKIP = ("wheelchair_pad_offset", "wheelchair_cushion")


def _s04(time="day", opening="wheelchair", lights=None):
    m = _module("s04")
    S = m.Scene(meta_equality=True)
    S.state = "wheelchair"
    skipped, gaps = [], []
    door_owner, door_obj = bath_door_owner()
    for row in m.layout()["rows"]:
        if row.get("name") == "bath_door" and row.get("object") and door_owner != "s04":
            skipped.append(f"object bath_door ({row['object']}): the bath door is S01's {door_obj} in home mode")
            continue
        if row.get("object") in S04_DROP_OBJECTS:
            skipped.append(f"object {row.get('name') or row['object']} ({row['object']}): S01's room_shell and bath door are S01's, placed by S01")
            continue
        if "xml" in row and 'name="floor' in row["xml"] and not home_shell_available():
            skipped.append("xml floor boxes (S01's floor plane is the floor in home mode)")
            continue
        if _shell_owned(row):
            skipped.append(f"object {row['name']} ({row['object']}): the shell places the kit fixture of this opening")
            continue
        if row.get("object") in S04_HOME_SKIP and "resident_only" not in row:     # fallback until S04's resident_only flag is merged
            skipped.append(f"object {row.get('name') or row['object']} ({row['object']}): the old person's one wheelchair is S01's; "
                           "S04's copy is dropped in home mode (home skip list, until S04 gates it by opening)")
            continue
        _add(S, row, skipped)
    for prefix, a in S.used.items():                     # room.build: published actuators (the folding reacher's magnet)
        if a.name in getattr(m, "META_ACTUATED", ()) and a.meta.get("actuator"):
            S.actuator += a.meta["actuator"].replace("{P}", prefix + "_")
    S.world, S.softfix_attached = m.attach_static(S.world)   # room.build: soft goods static on their supports (data/soft.json)
    n_ctx = len(re.findall(r'<geom\b[^>]*\bname="shell_ctx_[^"]*"[^>]*/>', S.world))
    if n_ctx:                                            # shell_standin's "S01 beyond the slider" context box (render-only floor, walls,
        # wainscot, ceiling at S04-local x 3.7..6.1): in the home it stands inside S01 and the living room (S03's diag_sw camera saw
        # only its wall); S04's own floor boxes, walls and wall niche stay (the home shell builds no floor or niche for S04)
        S.world = re.sub(r'<geom\b[^>]*\bname="shell_ctx_[^"]*"[^>]*/>', "", S.world)
        skipped.append(f"{n_ctx} shell_standin context geoms (S01 beyond the slider): the home has S01 itself")
    # S04's own enclosure (shell_standin, from S04's shell.json) is the bath's interior in home mode, clipped to the bath layer box
    # (benchmark/home/shell/bath.py); room_shell_home is cut back by the same box
    from benchmark.home.shell import bath
    box = bath.layer_box()
    S.world, clip = bath.clip_standin(S.world, box, plan_cut=PLAN_CUT)
    skipped.append(f"S04 standin clipped to the bath layer box {box['depth']}: {clip['clipped']} clipped, {clip['dropped']} dropped, "
                   f"{clip['kept']} unchanged")
    if clip.get("missing_body"):
        gaps.append("S04's standin body room_shell not found: the bath interior surfaces are missing in home mode")
    if home_shell_available():
        why = bath.stale(json.load(open(os.path.join(paths.object_dir(HOME_SHELL), "object.json"), encoding="utf-8")), box)
        if why:
            gaps.append(why + " (the room's home shell must be rebuilt)")
    for entry in S.looks:
        if entry["body"] == getattr(m, "CEILING_BASE", None):
            from roboaide.physics.asset import Asset
            entry.update(Asset("ceiling_lamp_diffuser").look_entry(m.CEILING_BASE, entry["part"]))
    try:
        from roboaide.physics import selfcollide
        params = selfcollide._geom_params(S.world)
        S.contact += m._pair(params, *m.SOAP_PAIR)
    except Exception as e:
        gaps.append(f"soap pair contact not added: {e}")
    look = m.lighting(S.looks, time, lights) if lights else m.lighting(S.looks, time)
    look = dict(assets=look["assets"], lights=_sky_free(look["lights"]), targets=look.get("targets", {}), state0=look.get("state0", {}))
    if getattr(S, "shell_finishes", None):               # room.build: the standin's kit finishes (travertine, marble, limestone, glass)
        from benchmark.s04.devices import shell_standin
        try:
            look["textures"] = shell_standin.textures(S.shell_finishes)
        except (OSError, KeyError) as e:
            gaps.append(f"S04 shell finish textures not bound: {e}")
    st = {}
    try:
        st = (json.load(open(m.SETTLED)) if os.path.exists(m.SETTLED) else {}).get(opening, {})
    except Exception:
        pass
    if not home_shell_available():
        gaps.append("S04 is built on room_shell_shower (its variant of S01's room_shell with the shower slot); home mode places S01's own "
                    "room_shell, so the variant's differences (drain slot, its floor boxes) are not in the home; S01's floor plane closes the slot")
    return dict(scene=_scene(S), look=look, qinit={}, gaps=gaps, skipped=skipped, cameras={}, settled=st, lights=lights_check("s04", look, lights))


def _s05(time="day", posture="absent", adult=False, lights=None):
    m = _module("s05")
    S = m.Scene()
    S.posture = posture                                  # room.build: the opening's posture
    skipped = []
    for row in m.layout(posture=posture, time=time, adult=adult):
        if row.get("step") in ENCLOSURE_STEPS:
            skipped.append(row["step"])
            continue
        if _shell_owned(row):
            skipped.append(f"object {row['name']} ({row['object']}): the shell places the kit fixture of this opening")
            continue
        _add(S, row, skipped)
    if lights == "all_on":
        _force_on(S.lights, spec_lights("s05"))
    look = dict(assets=S.looks, lights=[L for L in (lamp_row(r, time) for r in S.lights) if L])
    if hasattr(m, "lamp_targets"):                       # room.build: each lamp's glow targets (the Lamp behaviours drive them)
        look["targets"] = m.lamp_targets({r.get("name") for r in m.layout(posture=posture, time=time, adult=adult)})
    gaps = ["s05 child_room build() raises NotImplementedError once benchmark.home.shell is importable (its single-room mode must switch to "
            "shell.build('single:s05')); home mode builds it from its Scene/layout here"]
    return dict(scene=_scene(S), look=look, qinit=dict(S.qinit), gaps=gaps, skipped=skipped, cameras=S.cameras, lights=lights_check("s05", look, lights),
                bindings=list(S.bindings), frames=dict(S.frames))       # the adapter's World rows (benchmark/home/behaviors.py)


def _s06(time="day", **opening):
    m = _module("s06")
    op = dict(m.DEFAULT_OPENING, time=time, **opening)
    S = m.Scene(op)
    from benchmark.s06.devices import common  # room.build: spring columns per opening
    common.COLUMNS = op.get("columns", "on") == "on"
    skipped = []
    rows = list(m.layout(**op))
    if hasattr(S, "light_rows"):                         # room.build: rows whose values follow a light ("if_lit": the lamp glows)
        S.light_rows = {r["light"]: r for r in rows if "light" in r}
    for row in rows:
        if row.get("step") in ENCLOSURE_STEPS:
            skipped.append(row["step"])
            continue
        if _shell_owned(row):
            skipped.append(f"object {row['name']} ({row['object']}): the shell places the kit fixture of this opening")
            continue
        _add(S, row, skipped)
    S.world, S.attached = m.attach_static(S.world, enabled=op.get("softfix", "on") == "on")   # room.build: soft goods static on their supports
    look = dict(assets=S.looks, lights=_sky_free(S.lights), textures={k: v for k, v in S.textures.items() if not k.startswith("s06_shell")})
    if getattr(S, "targets", None):                      # room.build: the lamp shades' glow targets (emission:<light>_glow)
        look["targets"] = dict(S.targets)
    st = {}
    sf = os.path.join(m.DATA, "room_state.json")
    if op.get("roomstate", "settled") == "settled" and os.path.exists(sf):   # adapter.apply_room_state: the room's settled poses (default opening)
        st = {jn: q for jn, q in json.load(open(sf)).get("default", {}).items() if len(q) in (1, 7)}
    return dict(scene=_scene(S), look=look, qinit=dict(S.qinit), gaps=[], skipped=skipped, cameras=S.cameras, settled=st,
                devices=dict(S.devices), device_module="benchmark.s06.devices", lights=lights_check("s06", look, op.get("lights")),
                bindings=list(S.bindings), frames=dict(S.frames),       # bindings.make(model, data, scene) reads these
                light_rows=sorted(getattr(S, "light_rows", {}) or {}))


ADAPTERS = dict(s01=_s01, s02=_s02, s03=_s03, s04=_s04, s05=_s05, s06=_s06)


def local(room, time="day", **opening):
    """The room's scene in home mode, made with the room's own physics rule switches on (room_state.json "physics_rules")."""
    from roboaide.physics import table_rules
    rules = table_rules.room_rules(room)
    with table_rules.scoped(rules):
        out = _local(room, time, **opening)
    if rules and isinstance(out, dict) and isinstance(out.get("scene"), dict):
        table_rules.tag_scene(out["scene"], rules)
    return out


def _local(room, time="day", **opening):
    try:
        m = _module(room)
    except ImportError as e:
        return dict(error=f"no benchmark.{room}.room: {e}")
    if hasattr(m, "home_scene"):
        return m.home_scene(time=time)
    MISSING.clear()
    out = ADAPTERS[room](time=time, **opening)
    if isinstance(out.get("look"), dict) and out["look"].get("targets"):     # lit lights' glows start lit (glow_state)
        glow_state(room, out["look"])
        if "lights" in out:
            out["lights"] = lights_check(room, out["look"], opening.get("lights"))
    _drop_dangling_contacts(out)
    if MISSING.get("_dup_equality"):
        out.setdefault("gaps", []).append(f"repeated equality names dropped (room code adds them twice): {sorted(set(MISSING['_dup_equality']))[:8]}")
    miss = [x for x in out.get("skipped", []) if x.startswith("not in the pack")]
    if miss:
        out.setdefault("gaps", []).append(f"{len(miss)} layout rows name objects that are not published yet: {miss[:8]}")
    return out


def _drop_dangling_contacts(out):
    """Contact exclusions and pairs naming a body that home mode left out (a room's own copy of a kit fixture the shell places,
    a stand-in enclosure) would stop the compile: drop them and list them."""
    sc = out.get("scene")
    if not sc or not sc.get("contact"):
        return
    world = sc.get("world", "")
    world = world if isinstance(world, str) else "".join(world)
    bodies = set(re.findall(r'<body[^>]*\sname="([^"]+)"', world))
    dropped = []

    def keep(mo):
        el = mo.group(0)
        if all(r in bodies for r in re.findall(r'body[12]="([^"]+)"', el)):
            return el
        dropped.append(el)
        return ""
    pat = r"<(?:exclude|pair)\b[^>]*/>"
    c = sc["contact"]
    sc["contact"] = re.sub(pat, keep, c) if isinstance(c, str) else [re.sub(pat, keep, x) for x in c]
    # an exclusion against a room's own copy of a shell fixture (row `<opening id>`, bodies `<opening id>_<part>`) is carried over to
    # the shell's instance (`shell_<opening id>_<part>`, unprefixed) by build.py after the attach
    out["home_excludes"] = []
    for el in dropped:
        refs = re.findall(r'body[12]="([^"]+)"', el)
        if len(refs) == 2:
            a, b = refs
            if a in bodies and b not in bodies:
                out["home_excludes"].append((a, "shell_" + b))
            elif b in bodies and a not in bodies:
                out["home_excludes"].append((b, "shell_" + a))
    if dropped:
        out.setdefault("skipped", []).append(f"{len(dropped)} contact exclusions naming bodies left out in home mode: "
                                             + "; ".join(re.sub(r"\s+", " ", d)[:120] for d in dropped[:6]))


# ------------------------------------------------------------------------------------------------------------- look: prefix + offset
def prefix_look(look, prefix, offset):
    """A room's look in home names and frame: bodies, lights, targets, states, textures get the room prefix (as MjSpec.attach gives the
    model); lights without a parent body move by the room's offset."""
    ox, oy = offset
    p = prefix
    out = {}
    out["assets"] = []
    for a in look.get("assets", []):
        a = dict(a, body=p + a["body"])
        if a.get("states"):
            a["states"] = [dict(e, joint=p + e["joint"]) if e.get("joint") else e for e in a["states"]]
        out["assets"].append(a)
    out["lights"] = []
    for L in look.get("lights", []):
        L = dict(L, name=p + str(L.get("name", "light")), _offset=(ox, oy))     # build.resolve_lights(): body-relative or shifted
        if L.get("parent"):
            L["parent"] = p + L["parent"]
        if L.get("unblock"):
            L["unblock"] = p + L["unblock"]
        out["lights"].append(L)
    out["targets"] = {}
    for name, specs in (look.get("targets") or {}).items():
        out["targets"][p + name] = [dict(s, **({"body": p + s["body"]} if s.get("body") else {}), **({"light": p + s["light"]} if s.get("light") else {}))
                                    for s in specs]
    out["state0"] = {}
    for k, v in (look.get("state0") or {}).items():
        kind, _, name = k.partition(":")
        out["state0"][f"{kind}:{p}{name}" if name else k] = v
    out["textures"] = {p + k: v for k, v in (look.get("textures") or {}).items()}
    out["images"] = dict(look.get("images") or {})
    out["material_fx"] = [dict(f, body=p + f["body"]) if f.get("body") else f for f in look.get("material_fx", [])]
    out["hidden"] = [p + h for h in look.get("hidden", [])]
    return out
