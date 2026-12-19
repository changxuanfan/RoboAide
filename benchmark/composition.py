"""Shared layout, fixture, lighting and namespace operations for room composition."""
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


def _kit_fixture_rows():
    """{opening id: kit object}: rows of a room that place a kit door or window in a home opening are the shell's in home mode."""
    with open(_os_path("benchmark", "home", "data", "kit.json"), encoding="utf-8") as stream:
        kit = json.load(stream)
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
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as stream:
        return list(json.load(stream)["lights"])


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
    MISSING.clear()
    out = importlib.import_module(f"benchmark.{room}.assembly").compose(time=time, **opening)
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
