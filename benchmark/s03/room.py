"""S03: the living room, the foyer, the balcony and the covered entry porch of the whole home (plan v3.3).

The room is the layout table benchmark/s03/data/layout.json (layout v2 rows, docs/home-layout.md) in the room's local frame: the
origin is the south-west interior floor corner of the living room (home x -0.5, y 2.9; benchmark/home/data/home.json), axes
parallel to the home frame. build() adds the rows that belong to one opening, in order. Rows of kind `light` become the
renderer's lights; `camera` rows are named cameras (purpose review / storage / robot_check).

The enclosure (walls, floors, ceilings, trims, balcony, porch, near exterior) is the step `shell`: the shell generator's rows for
mode single:s03 (benchmark/home/shell), built through the room-neutral row builder roboaide/layout/rows.py.

Data read at run time, in benchmark/s03/data/:
    layout.json       the contents of the room (written by the room's layout tool)
    shell.json        what the room asks of the shell (finishes, switches, sockets, reserved zones)
    room_state.json   settled poses of free bodies per opening (written by the settle tool), optional
"""
import json
import os

from roboaide import paths
from roboaide.physics import table_rules as _rule_switches

DATA = os.path.join(paths.ROOT, "benchmark", "s03", "data")
LAYOUT = os.path.join(DATA, "layout.json")
from benchmark.common import load_home

HDRI_DIR = os.path.join(paths.LIBRARY, "polyhaven", "hdris")

OPTIONS = dict(state=("empty", "entry_bench", "sofa", "lounge_chair", "balcony_chair"), raining=(False, True),
               time=("day", "evening", "night"))
DEFAULT_OPENING = dict(state="empty", raining=False, time="day")


LM_PER_W_LED = 90.0          # typical efficacy of the home's LED fittings (kit-b downlights 7 W ~ 630 lm); a row may give "lm" instead


def lamp(row, time="day", lights=None):
    """A layout `light` row as a renderer light, converted like S01's lamps (presets.power_from_lumens, CCT_RGB, white
    balance 4000 K). By day a home's lamps are off unless the row's `presets` says otherwise (S01 keeps its care-room lamps on);
    evening and night they are on. `presets`: {"day"|"evening"|"night": on (bool) or a dimming factor}."""
    from roboaide.render import presets as P
    on = dict(day=0.0, evening=1.0, night=1.0)
    on.update({k: float(v) for k, v in (row.get("presets") or {}).items()})
    f = on.get("day" if time in ("day", "morning") else time, 0.0)
    if lights == "all_on":                         # phaseB2 §24: review sheets are day + every light on (data/lights.json "all_on")
        f = max(f, 1.0)
    if f <= 0:
        return None
    k = int(row.get("kelvin", 3000))
    k = min(P.CCT_RGB, key=lambda c: abs(c - k))
    lm = float(row.get("lm") or float(row.get("power_w", 10.0)) * LM_PER_W_LED)
    kind = row.get("kind", "area")
    cone = float(row.get("spot_deg", 60.0)) if kind == "spot" else None             # a spot's lumens leave through its cone (presets)
    L = dict(name=row["name"], pos=tuple(row["pos"]), power=P.power_from_lumens(lm * f, k, cone=cone, blend=0.5), color=tuple(P.CCT_RGB[k]),
             type={"area": "AREA", "spot": "SPOT", "point": "POINT"}.get(kind, "AREA"), lumens=round(lm * f, 1), kelvin=k)
    if L["type"] == "AREA":
        L["size"] = tuple(row.get("size", (0.3, 0.3)))
        if row.get("dir"):                         # a tilted area light (the night-light skirting strips wash the floor in front)
            L["dir"] = tuple(row["dir"])
    else:
        L["radius"] = float((row.get("size") or [0.05])[0]) / 2
        L["dir"] = tuple(row.get("dir", (0.0, 0.0, -1.0)))
        if L["type"] == "SPOT":
            L["spot"], L["blend"] = cone, 0.5
    if row.get("visible"):                         # the emitter itself is seen (a strip with no mesh of its own)
        L["visible"] = True
    if row.get("parent"):                          # a lamp's own light follows its body (a moved table lamp takes it along; S01's
        pre = _prefix(row)                         # S01_LAMP_LIGHTS): pos in the body's frame (parent_pos: rows shift pos in home mode)
        L["parent"], L["pos"] = pre + row["parent"], tuple(row["parent_pos"])
        if row.get("unblock"):
            L["unblock"] = pre + row["unblock"]
        for k in ("unblock_object", "glossy"):
            if k in row:
                L[k] = row[k]
    return L


def _prefix(row):
    """The home-mode prefix of a light row ("" in room mode): the row's name is prefix + its `light`."""
    n, ln = row.get("name", ""), row.get("light", "")
    return n[: len(n) - len(ln)] if ln and n.endswith(ln) else ""


def lamp_targets(rows, lights):
    """Glow targets of the lit lamps whose row names a `glow` ({body, object}): the fixture's visible emitting part (a downlight's
    lens) glows with its lamp, for the eye only (look_only "camera": the light object does the lighting, as S01's lamp targets).
    The target carries the light's name, so whatever switches the light switches its glow. Emission strength from the lamp's
    lumens: kit downlights via presets.downlight_lens (42.8 mm lens), shades / globes by area, capped at GLOW_MAX."""
    import math
    out = {}
    for r in rows:
        g = r.get("glow")
        L = next((x for x in lights if x["name"] == r.get("name")), None)
        if not g or L is None:
            continue
        if g.get("area"):                          # a lamp's shade or globe (glow rule): strength from the
            from roboaide.render import (
                presets as P,  # lumens over the glowing area, L / 683 / Y, capped at GLOW_MAX (shade never blown out)
            )
            pre = _prefix(r)
            emit = min(float(g.get("cap", P.GLOW_MAX)), P.GLOW_MAX, L["lumens"] / (math.pi * float(g["area"])) / P.LM_PER_W / P._Y(L["color"]))   # cap: a lower ceiling for a small bright diffuser (no clipping at night)
            spec = dict(body=pre + g["body"], look_only="camera", emit=round(emit, 3), color=L["color"])
            spec.update({k: g[k] for k in ("object", "material", "mask") if k in g})
            out[r["name"]] = [dict(light=r["name"]), spec]
            continue
        from roboaide.render import presets as P  # a kit downlight's lens: the shared lens glow,
        out[r["name"]] = [dict(light=r["name"]), P.downlight_lens(_prefix(r) + g["body"], L["lumens"], L["kelvin"], obj=g.get("object", "lens*"))]
    return out


# S03's local finish tints (look only; the exterior read overexposed): the kit's exterior render ext_render_warm
# (Poly Haven white_stucco_02) averages sRGB 0.885 (linear 0.709), a fresh bright white; an off-white plaster of sRGB ~0.70
# (linear 0.448) needs x 0.632 on the linear texture. The texture "tint" multiplies the linear texel (blender_worker). Applies to
# every shell face finished render_stucco_warm in S03's build (facade, balcony parapet and soffit, porch roof and columns).
# The home build mirrors it in home mode (benchmark/home/shell/home.py, as its lawn/paving tints).
FINISH_TINTS = {"shell_render_stucco_warm": [0.632, 0.632, 0.632]}


def local_finishes(look):
    tex = look.get("textures") or {}
    for k, t in FINISH_TINTS.items():
        if k in tex:
            tex[k] = dict(tex[k], tint=list(t))
    return look


# joint states of the room at the start of every opening unless the opening says otherwise: the kitchen's glass stack is normally open
# (home.json kitchen_opening note), parked on the living-room face toward the balcony; "hi"/"lo" are the joint's limits
JOINT_DEFAULTS = {"shell_kitchen_opening_leaf0": "hi", "shell_kitchen_opening_leaf1": "hi", "shell_kitchen_opening_leaf2": "hi",
}                    # the insect screen's rest (q = 0) is parked (balcony passage open)


def apply_joint_defaults(model, data, overrides=None):
    import mujoco
    for jn, v in dict(JOINT_DEFAULTS, **(overrides or {})).items():
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if j < 0:
            continue
        lo, hi = model.jnt_range[j]
        data.qpos[model.jnt_qposadr[j]] = hi if v == "hi" else lo if v == "lo" else float(v)


home = load_home


def origin():
    """The room's local origin in the home frame (x, y)."""
    return tuple(home()["rooms"]["s03"]["origin"])


def local(xy):
    """Home-frame (x, y) -> this room's local frame."""
    ox, oy = origin()
    return (xy[0] - ox, xy[1] - oy)


def shell_step(S, mode="single:s03", **_):
    """The enclosure from the shell generator (benchmark/home/shell): its rows go through this scene; its look fragment is kept
    for build() to merge into the room's look."""
    from benchmark.home import shell
    out = shell.build(mode, materials=getattr(S, "materials_root", None), hdri=getattr(S, "hdri_file", None))
    for row in out["rows"]:
        S.add(row)
    S.shell_look, S.shell_meta = out["look"], out["meta"]


STEPS = dict(shell=shell_step)


def layout(**opening):
    """The rows of the layout table that belong to one opening (a value for every key of OPTIONS), in order."""
    with open(LAYOUT, encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    op = dict(DEFAULT_OPENING, **opening)
    return [row for row in rows if all(op[k] in v for k, v in row.get("when", {}).items())]


def make_scene(materials_root=None, hdri_file=None):
    from roboaide.layout.rows import RowScene
    # S03's own rows, then the fx assets' table (benchmark/shared/data)
    S = RowScene(steps=STEPS, selfcollide=[os.path.join(DATA, "selfcollide.json"),
                                           os.path.join(paths.ROOT, "benchmark", "shared", "data", "selfcollide.json")])
    S.materials_root, S.hdri_file = materials_root, hdri_file
    return S


def _block_end(text, i):
    """End index (exclusive) of the <body ...> block that starts at i."""
    depth, k = 0, i
    while True:
        o, c = text.find("<body", k + 1), text.find("</body>", k + 1)
        if o != -1 and o < c:
            depth, k = depth + 1, o
        elif depth == 0:
            return c + len("</body>")
        else:
            depth, k = depth - 1, c


def _static_contact(frag, asset, body):
    """Contact attributes of a body that became fixed (the friction table and its checker): no movable-body condim 4
    (MuJoCo's 3), and the light-object stiffness replaced by the material's own tier (the light rule is for free bodies only)."""
    from roboaide.physics import materials as MT
    frag = frag.replace(' condim="4"', "")
    mat = ((asset.meta["bodies"].get(body) or {}).get("material") if asset is not None else None) or MT.DEFAULT
    L = MT.LIGHT_CONTACT
    cls = MT.CONTACT_OF.get(mat if mat in MT.MATERIALS else MT.DEFAULT)
    light = f' solref="{L["solref"]}" solimp="{L["solimp"]}" solmix="{L["solmix"]:g}"'
    own = f' solref="{MT.CONTACT[cls]["solref"]}" solimp="{MT.CONTACT[cls]["solimp"]}" solmix="{MT.CONTACT[cls]["solmix"]}"' if cls else ""
    return frag.replace(light, own)

def attach_soft(S):
    """Soft goods as static decor (soft-goods rule category 1): each listed item's free body becomes a fixed child of
    its support body at its settled pose (data/soft.json, made by the softfix tool), so it moves with a drawer,
    a cushion or a door and never creeps."""
    import re
    p = os.path.join(DATA, "soft.json")
    if not os.path.exists(p):
        return []
    done = []
    pre, off = getattr(S, "prefix", ""), getattr(S, "offset", (0.0, 0.0))   # home mode: "s03/" names, the home-frame offset (unprefixed
    for e in json.load(open(p))["items"]:                                    # lookups skipped all 14 items)
        body, support, inst = pre + e["body"], (pre + e["support"]) if e["support"] != "world" else "world", pre + e["instance"]
        i = S.world.find(f'<body name="{body}"')
        if i < 0:
            continue
        j = _block_end(S.world, i)
        frag = S.world[i:j]
        k0 = S.world.find(f'<body name="{support}"') if support != "world" else 0
        if support != "world" and (k0 < 0 or i <= k0 < j):
            continue
        frag = re.sub(r"<freejoint[^>]*/>", "", frag, count=1)
        frag = _static_contact(frag, S.used.get(inst), e["body"][len(e["instance"]) + 1:])
        h = frag.index(">")
        xyz = list(e["pos"])
        if support == "world":
            xyz[0] += off[0]; xyz[1] += off[1]
        pos = " ".join(f"{v:.5f}" for v in xyz); quat = " ".join(f"{v:.6f}" for v in e["quat"])
        head = re.sub(r' quat="[^"]*"', f' quat="{quat}"', re.sub(r' pos="[^"]*"', f' pos="{pos}"', frag[:h], count=1), count=1)
        frag = head + frag[h:]
        S.world = S.world[:i] + S.world[j:]
        if support == "world":
            S.world += frag
        else:
            k = S.world.find(f'<body name="{support}"')
            end = _block_end(S.world, k) - len("</body>")
            S.world = S.world[:end] + frag + S.world[end:]
        done.append(inst)
    return done

@_rule_switches.room_build("s03")
def build(state="empty", raining=False, time="day", hdri="xiequ_yuan", hdri_rot=120.0, hdri_strength=1.6, exposure=0.8, sun=True,
          materials_root=None, hdri_file=None, meta_equality=True, extra_rows=(), drop=(), wet_garment=False, lights=None):
    """The room of one opening, from the layout table. Exterior: S01's panorama, rotation and strength (home.json `exterior`).
    materials_root: folder of the design kit's library materials (default: the pack's assets/library/materials); hdri_file: the
    exterior panorama file when it is not yet in the pack (preview)."""
    S = make_scene(materials_root, hdri_file)
    S.meta_equality = meta_equality
    S.state = state
    for row in list(layout(state=state, raining=raining, time=time)) + list(extra_rows):     # extra_rows: an opening's people furniture
        if row.get("name") in drop:                      # drop: rows an opening's person displaced (benchmark/s03/people.CLEAR)
            continue
        S.add(row)
    # library.entry_and_porch constraints (roboaide.behaviors.library.entry_and_porch): the phone cord pinned to the base socket, the mailbox key welds (inactive)
    from roboaide.behaviors.library import entry_and_porch
    if "big_button_phone_corded" in S.used and "phone_handset_big_button" in S.used:
        S.equality += entry_and_porch.phone_equality()
    if "mailbox_wall_lockable" in S.used and "key_tagged_mailbox" in S.used:
        S.equality += entry_and_porch.mailbox_equality()
    from roboaide.behaviors.library import laundry_and_plants, vital_signs
    if "blood_pressure_monitor_arm" in S.used and "blood_pressure_cuff_tubed" in S.used:
        S.equality += vital_signs.bp_equality()
    LAUNDRY_S03 = {"laundry_bag_mesh": "bag"} if "laundry_bag_mesh" in S.used else {}
    if "bal_washer" in S.used and LAUNDRY_S03:                 # rigid laundry: inactive welds drum <-> item, switched by LaundryLoad
        S.equality += laundry_and_plants.washer_equality("bal_washer", LAUNDRY_S03, names=laundry_and_plants.NAMES_S03)
    S.soft_attached = attach_soft(S)
    # hung laundry: a hanger's hook hull is the convex hull of the hook, so it contains the drying pole it hangs on (14.6 mm overlap
    # with the pole cylinders); the Hanging behaviour's weld holds it, so the hook and the carrier do not collide (the wet garment does)
    if '<body name="crank_rack_carrier"' in S.world:
        for inst in sorted(S.used):
            if inst.startswith("laundry_") and f'<body name="{inst}_hanger"' in S.world:
                S.contact += f'<exclude body1="crank_rack_carrier" body2="{inst}_hanger"/>'
    if wet_garment:                                      # the drying-pole task's flex garment (benchmark/s03/devices/flexcloth.py), that opening only
        from .devices import flexcloth
        S.world += flexcloth.xml()
    if "wheelchair_cushion" in S.used:                   # the old person's S01 wheelchair cushion: S01's spring columns (benchmark/s01/devices/soft.py, read only)
        from benchmark.s01.devices import soft as s01_soft
        s01_soft.after_put(S, S.used["wheelchair_cushion"], "wheelchair_cushion")
    lamps_preset = lights
    lights = [L for L in (lamp(l, time, lamps_preset) for l in S.lights) if L]
    look = dict(lights=lights, ambient=0.0, assets=S.looks, exposure=exposure, hdri=os.path.join(HDRI_DIR, hdri + ".hdr"),
                hdri_strength=hdri_strength, hdri_rot=hdri_rot, hdri_view=3.0, hdri_hsv=(0.43, 0.80, 1.0))
    glow = lamp_targets(S.lights, lights)
    if glow:
        look["targets"] = glow
    if sun:
        look["sun"] = dict(dir=(0.35, 0.80, -0.48), strength=4.0, color=(1.0, 0.93, 0.82), angle=1.0)
    from roboaide.render import presets
    # the glow targets start lit with their lights (otherwise the lit downlights read as dark holes at night): the renderer switches a
    # target only through the visual state ("emission:<light>"), and S03's look had none for its own lights, so every lens, shade
    # and diffuser glow stayed at its asset's rest (0) while the light objects shone. As S01's review (ALL_LAMPS_ON) and S02's room
    # look (state0): each lit light with a glow target starts at 1 (its lumens, dimming included, are already in the target's emit).
    look = presets.s01_look(look, "standard", time=time, state={f"emission:{n}": 1.0 for n in (glow or {})})
    if getattr(S, "shell_look", None):
        from benchmark.home.shell.look import merge
        look = merge(look, S.shell_look)
        look = local_finishes(look)
    look.setdefault("images", {}).update(screen_images())
    return dict(assets=S.mesh, world=S.world, look=look, contact=S.contact, equality=S.equality, actuator=S.actuator, used=S.used,
                info=S.info, scene=S, cameras=_cameras(), shell=getattr(S, "shell_meta", None),
                shell_look=getattr(S, "shell_look", None))


def screen_images():
    """Screen key -> picture of the intercom (assets/prints/intercom/index.json, written with the screen pictures)."""
    p = os.path.join(paths.ASSETS, "prints", "intercom", "index.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return {k: os.path.join(paths.ASSETS, v) for k, v in json.load(f)["images"].items()}


def _cameras():
    with open(LAYOUT, encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    return {r["camera"]: dict(pos=r["pos"], look_at=r["target"], fovy=r.get("fovy", 60), purpose=r.get("purpose", "review"))
            for r in rows if "camera" in r}


def tree_joints(model, free):
    """The non-free joints of the trees whose root has one of the free joints `free` (ids): hinges / slides / balls of lids, cords,
    jaws ... of free objects, whose settled position is stored with the root (the settle tool; ported from S02)."""
    import mujoco
    roots = {int(model.jnt_bodyid[j]) for j in free}
    return [j for j in range(model.njnt) if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
            and int(model.body_rootid[model.jnt_bodyid[j]]) in roots]


def settled(opening_key):
    """Settled free-body poses of one opening from room_state.json ({root joint: qpos}), or {} when the room has not been settled."""
    p = os.path.join(DATA, "room_state.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    return data.get(opening_key, {})


def preset_look(scene_look, shell_look, preset="standard", time="day"):
    """A render preset applied to the room's look (presets.s01_look), then the shell's fragment again: the preset re-adds S01's
    window portal and panorama backdrop, which the shell's portals and world environment replace."""
    from roboaide.render import presets
    look = presets.s01_look(scene_look, preset, time=time, state=scene_look.get("state0"))   # keeps the room's lit glows (state0)
    if shell_look:
        from benchmark.home.shell.look import merge
        look = merge(look, shell_look)
        look = local_finishes(look)
    look["thin_glass"] = True                    # panes and screens pass diffuse light and shadow
    return look
