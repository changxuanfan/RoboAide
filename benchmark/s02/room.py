"""S02: the kitchen and dining room of the whole home, 4.5 x 4.4 m, ceiling 2.7 m.

The room is built in its local frame: origin at the interior south-west floor corner, +x east, +y north (toward the balcony side
of the home), +z up (docs/home-layout.md). Its place in the home, its windows and its opening toward the living room come from
benchmark/home/data/home.json, shared by every room.

What is in the room is the table benchmark/s02/data/layout.json (layout v2 rows: object, xml, step, camera, light), written by the
private layout tool. build() adds the rows that belong to one opening, in order; nothing is measured or decided here.

When the room is built alone, the step "provisional_shell" builds a plain enclosure (floor, walls cut for the windows and the
opening, ceiling) so that it can be looked at alone; the whole home uses the shared shell generator (benchmark/home/shell)
instead. It is architecture, not part of the room's contents.
"""
import json
import os
from functools import lru_cache

import numpy as np

from roboaide import paths
from roboaide.physics import materials, selfcollide, table_rules
from roboaide.physics.asset import Asset

ROOM_ID = "s02"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
LAYOUT = os.path.join(DATA, "layout.json")
SELFCOLLIDE = os.path.join(DATA, "selfcollide.json")
# S01's own assets placed here as they are in S01 (the old person's wheelchair and cushion): S01's self-collision rows and soft handling
S01_ASSETS = ("wheelchair", "wheelchair_cushion")
S01_SELFCOLLIDE = paths.room_data("s01", "selfcollide.json")
from benchmark.common import load_home

HDRI_DIR = os.path.join(paths.LIBRARY, "polyhaven", "hdris")

# what a row's "when" can name, and the values of each (docs/home-layout.md)
OPENINGS_FILE = os.path.join(DATA, "openings.json")
SETTLED_FILE = os.path.join(DATA, "room_state.json")


def apply_settled(model, data, key="empty"):
    """The poses found by settling the room offline (the room settle tool) as the initial positions, as S01 does: an
    entry is used only while the object's placement is the one it was settled from (qpos0 unchanged). Every opening shares the room's
    settled poses (the old person's wheelchair is not in them). Returns (used, stale)."""
    import mujoco
    if not os.path.exists(SETTLED_FILE):
        return 0, 0
    with open(SETTLED_FILE, encoding="utf-8") as f:
        entries = json.load(f).get(key, {})
    ok = stale = 0
    applied = set()
    # free roots first, then the other joints of free-object trees (lids, cords, jaws: a settle that keeps only the root
    # restarts them from their design pose); a tree joint is used only when its tree's root entry was used
    for name, (init, q) in sorted(entries.items(), key=lambda kv: len(kv[1][1]) != 7):
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j < 0:
            continue
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            root = int(model.body_rootid[model.jnt_bodyid[j]])
            rj = int(model.body_jntadr[root])
            if rj < 0 or model.joint(rj).name not in applied:
                stale += 1
                continue
        a, n = model.jnt_qposadr[j], len(q)
        if np.abs(model.qpos0[a:a + n] - np.asarray(init)).max() > 1e-4:
            stale += 1
            continue
        data.qpos[a:a + n] = q
        applied.add(name)
        ok += 1
    if ok:
        mujoco.mj_forward(model, data)
    return ok, stale


def openings():
    """{scene state: record} of data/openings.json: "empty" and the old person's wheelchair openings (place, published opening, frame)."""
    with open(OPENINGS_FILE, encoding="utf-8") as f:
        return json.load(f)["openings"]


OPTIONS = dict(opening=tuple(openings()), massing=(False, True), gate=(False, True))   # gate: design-gate block-out


@lru_cache(maxsize=1)
def home():
    return load_home()


@lru_cache(maxsize=1)
def geometry():
    """The room's box, windows and openings in the local frame, from home.json (one source of truth)."""
    h = home()
    r = h["rooms"][ROOM_ID]
    (x0, y0), (x1, y1) = r["interior"]
    ox, oy = r["origin"]
    wall = h["wall"]
    out = dict(size=(x1 - x0, y1 - y0), height=r["ceiling_m"], origin=(ox, oy), wall_in=wall["interior_m"], wall_out=wall["exterior_m"],
               door_head=wall["door_head_m"], windows=[], openings=[])

    def side(axis, at):
        """Which wall of the room a home-frame line x=at or y=at lies on, and the local coordinate of that wall."""
        if axis == "x":
            return ("west", 0.0) if abs(at - x0) < abs(at - x1) else ("east", x1 - x0)
        return ("south", 0.0) if abs(at - y0) < abs(at - y1) else ("north", y1 - y0)

    for w in h["windows"]:
        if w.get("room") != ROOM_ID:
            continue
        wall_name, _ = side(w["wall"], w["at"])
        off = oy if w["wall"] == "x" else ox
        span = (w["span"][0] - off, w["span"][1] - off)
        if wall_name == "north" and NORTH_WINDOW_SPAN and abs(span[1] - NORTH_WINDOW_SPAN[1]) > 1e-6:
            span = (max(span[0], NORTH_WINDOW_SPAN[0]), NORTH_WINDOW_SPAN[1])
        out["windows"].append(dict(id=w["id"], wall=wall_name, span=span, sill=w["sill_m"], head=w["head_m"]))
    for o in h["openings"]:
        if ROOM_ID not in o.get("between", ()):
            continue
        wall_name, _ = side(o["wall"], o["at"])
        off = oy if o["wall"] == "x" else ox
        out["openings"].append(dict(id=o["id"], kind=o["kind"], wall=wall_name, span=(o["span"][0] - off, o["span"][1] - off), head=wall["door_head_m"]))
    return out


class Scene:
    """What MuJoCo and Blender each need of the room, collected row by row."""

    def __init__(self):
        self.world, self.mesh, self.contact, self.equality, self.actuator = "", "", "", "", ""
        self.looks, self.lights, self.cameras = [], [], {}
        self.used, self.info, self._seen = {}, {}, set()
        self.fixtures = []

    def put(self, row):
        a = Asset(row["object"])
        name = row.get("name") or a.name
        fixed = row.get("fixed", False)
        if row.get("attach"):          # softfix: static decor, a fixed child of its support body at the settled pose (that body's frame)
            at = row["attach"]
            frag = a.body_xml(pos=(0.0, 0.0, 0.0), fixed=True, prefix=name, mass=row.get("mass"),
                              root_pose={f"{name}_{_root(a)}": list(at["pos"]) + list(at["quat"])})
            tag = f'<body name="{at["support"]}"'
            i = self.world.find(tag)
            if i < 0:
                raise KeyError(f"softfix: support body {at['support']!r} of {name!r} is not in the scene yet")
            j = self.world.find(">", i) + 1
            if self.world[j - 2] == "/":                   # a self-closing support body: open it
                self.world = self.world[:j - 2] + ">" + frag + "</body>" + self.world[j:]
            else:
                self.world = self.world[:j] + frag + self.world[j:]
            fixed = True
        elif row.get("raw"):
            frag = a.body_xml(pos=(*row.get("xy", (0.0, 0.0)), row.get("z", 0.0)), yaw=row.get("yaw", 0.0), fixed=fixed, prefix=name,
                              mass=row.get("mass"), root_pose=_poses(a, name, row))
        else:
            frag = a.placed(tuple(row.get("xy", (0.0, 0.0))), yaw=row.get("yaw", 0.0), z=row.get("z", 0.0), fixed=fixed, mass=row.get("mass"),
                            prefix=name, root_pose=_poses(a, name, row))
        if not row.get("collide", True):
            frag = frag.replace('group="3"', 'group="3" contype="0" conaffinity="0"')
        if not row.get("attach"):
            self.world += frag
        if a.name not in self._seen:
            self.mesh += a.asset_xml
            self._seen.add(a.name)
        self.used[name] = a
        self.info[name] = dict(asset=a.name, fixed=fixed, zone=row.get("zone"))
        self.contact += a.contact_xml()
        self.contact += selfcollide.contact_xml(a, name, fixed=fixed, body_xml=frag, path=S01_SELFCOLLIDE if a.name in S01_ASSETS else None)   # None: the union of every room's table (one row per object)
        eq = a.meta.get("equality")
        if eq:
            self.equality += eq.replace("{P}", name + "_")
        self.looks.extend(a.look_assets())
        if a.name in S01_ASSETS:                   # the old person's wheelchair cushion -> S01's spring columns (benchmark/s01/devices/soft.py), unchanged
            from benchmark.s01.devices import soft
            soft.after_put(self, a, name)
        if fixed:
            self.fixtures.append(name)

    def camera(self, row):
        name, pos, target, fovy = row["camera"], row["pos"], row["target"], row.get("fovy", 60.0)
        self.world += (f'<body name="camera_target_{name}" pos="{target[0]} {target[1]} {target[2]}"/>'
                       f'<camera name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}" mode="targetbody" target="camera_target_{name}" fovy="{fovy}"/>')
        self.cameras[name] = dict(pos=list(pos), look_at=list(target), fovy=fovy, purpose=row.get("purpose", "review"), desc=row.get("desc", ""),
                                  shift_y=float(row.get("shift_y", 0.0)))

    def light(self, row):
        from roboaide.render import presets
        cct = int(row.get("kelvin", 3000))
        spot = row["kind"].upper() == "SPOT"                    # a spot's lumens leave through its cone (presets.power_from_lumens)
        cone = float(row.get("spot", presets.SPOT_CONE_DEFAULT)) if spot else None
        blend = float(row.get("blend", presets.SPOT_BLEND_DEFAULT))
        L = dict(name=row["light"], type=row["kind"].upper(), pos=tuple(row["pos"]), color=presets.CCT_RGB[cct],
                 power=presets.power_from_lumens(row["lm"], cct, cone=cone, blend=blend) if "lm" in row else float(row.get("power_w", 20.0)))
        for key in ("size", "dir", "radius", "spot", "blend", "shape", "spread", "visible"):
            if key in row:
                L[key] = row[key]
        if row.get("fixture"):
            L["parent"] = row["fixture"]
        L["switch"], L["presets"] = row.get("switch"), row.get("presets", {})
        if row.get("glow") and "lm" in row:                   # the fitting's visible glowing part (look only), S01's luminance rule
            Y = 0.2126 * L["color"][0] + 0.7152 * L["color"][1] + 0.0722 * L["color"][2]
            gl = []
            g2 = row.get("glow2") or []
            for g in [row["glow"]] + (g2 if isinstance(g2, list) else [g2]):
                if g.get("preset") == "downlight_lens":      # a kit downlight's lens: the shared preset
                    from roboaide.render import presets
                    t_ = presets.downlight_lens(g["body"], row["lm"], row.get("kelvin", 3000))
                    if g.get("cap") is not None:              # an accent spot's lens capped so it does not clip
                        t_["emit"] = min(t_["emit"], float(g["cap"]))
                    gl.append(t_)
                    continue
                e = row["lm"] / (3.14159 * g["area"]) / 683.0 / Y
                if g.get("cap") is not None:                  # a large lit surface (a shade's inside) capped so it does not bloom
                    e = min(e, float(g["cap"]))
                gl.append(dict(body=g["body"], object=g["object"], look_only=True, color=L["color"], emit=round(e, 3)))
            L["glow"] = gl[0]
            if len(gl) > 1:
                L["glows"] = gl                               # every glowing part (render targets); "glow" stays the first
        self.lights.append(L)

    def add(self, row):
        if "object" in row:
            self.put(row)
        elif "camera" in row:
            self.camera(row)
        elif "light" in row:
            self.light(row)
        elif "xml" in row:
            setattr(self, row.get("into", "world"), getattr(self, row.get("into", "world")) + row["xml"])
        else:
            STEPS[row["step"]](self, **{k: v for k, v in row.items() if k not in ("step", "when", "zone")})


def _root(a):
    return next(k for k, b in a.meta["bodies"].items() if not b["parent"])


def _poses(a, name, row):
    """Rest poses of a row's free roots, stored with the row after a settle: "poses" {root body: pose} (every root, a screw cap's free twin too), or the
    older single "pose" of the asset's root."""
    if row.get("poses"):
        return {f"{name}_{k}": p for k, p in row["poses"].items()}
    return {f"{name}_{_root(a)}": row["pose"]} if row.get("pose") else None


# ------------------------------------------------------------------------------------------------------------ steps (code-built rows)
SHELL_RGBA = dict(floor="0.62 0.52 0.40 1", floor_work="0.80 0.78 0.74 1", floor_strip="0.45 0.36 0.25 1", wall="0.90 0.88 0.84 1", ceiling="0.95 0.94 0.92 1", reveal="0.86 0.84 0.80 1", mural="0.80 0.80 0.78 1")
# kit-a finishes of the provisional shell, by kit id (shell.json): textures are referenced from assets/library/materials, never copied
FLOOR_ZONE_X = 2.70          # the work zone / dining zone line (local x), just east of the peninsula (east face x 2.65)
SHELL_FINISH = dict(floor="oak_plank", floor_work="terrazzo_fine", floor_strip="bronze_brushed", wall="paint_warm_white", ceiling="paint_white", mural="mural_inkwash")
MURAL = dict(wall="north", span=(2.85, 5.00), z=(0.0, 2.70),     # the home's feature wall: ink-wash mural behind the dining table
             origin=(2.315, 0.45))   # (tile start x, z): the peak group over the round table (x 3.875), clear of the chair backs   # where the 2.6 m tile starts (x, z): its peak group behind the table centre, above the banquette
NORTH_WINDOW_SPAN = None      # (the 2.6 m mirror is gone: home.json from home/whole 4628794 carries the north window x 0.85-2.85)


def kit_textures(kit_id, space="world"):
    """The renderer's texture entry for a kit-a material: its look_textures (index.json) with absolute paths."""
    lt = json.load(open(os.path.join(paths.LIBRARY, "materials", kit_id, "material.json")))["look_textures"]
    out = {k: os.path.join(paths.ASSETS, v) for k, v in lt.items() if k in ("diff", "rough", "nor")}
    out.update(scale=lt.get("scale", 1.0), normal=lt.get("normal", 0.6), space=space)
    return out


# wall thickness per side as home.json's `wall` block gives it (exterior 0.30: west and north, with the kit windows' 0.28-0.32 linings;
# interior 0.20: south to S01, east with the glass slider to the living room)
WALL_T = dict(west=0.30, north=0.30, south=0.20, east=0.20)


def provisional_shell(S, thickness=0.12):
    """A plain enclosure for single-room work (the whole home uses benchmark/home/shell): floor slab, ceiling slab, four walls with the
    windows and the opening of home.json cut out. Static boxes (architecture). Named s02_shell_*; census counts it as architecture."""
    g = geometry()
    W, D = g["size"]
    H = g["height"]
    t = thickness
    geoms = []

    def box(name, lo, hi, rgba, finish):
        c = [(a + b) / 2 for a, b in zip(lo, hi)]
        s = [max((b - a) / 2, 1e-4) for a, b in zip(lo, hi)]
        # shell walls/ceiling take an explicit friction (MuJoCo's default mu is 1.0): painted wall from the material table
        geoms.append(f'<geom name="{name}" type="box" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" size="{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}" '
                     f'rgba="{rgba}" group="3"{materials.geom_attr("painted_wall")}/>')
        geoms.append(f'<geom name="{name}_vis" type="box" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" size="{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}" '
                     f'material="s02_{finish}" group="1" contype="0" conaffinity="0"/>')

    for part, kid in SHELL_FINISH.items():
        S.mesh += f'<material name="s02_{part}" rgba="{SHELL_RGBA[part]}"/>'
    # floor: terrazzo in the work zone up to the zone line x = FLOOR_ZONE_X, a flush 6 mm bronze strip at
    # the joint, oak in the dining zone (as shell.json "floor" zones for the home shell). One collision slab, three visual cells.
    # the slab takes an explicit friction (with MuJoCo's default mu 1.0 every object on the S02 floor stopped ~3x short):
    # laminate_floor (mu 0.35, as the other rooms' floors; terrazzo/oak 0.35-0.40)
    geoms.append(f'<geom name="s02_shell_floor" type="box" pos="{W / 2:.4f} {D / 2:.4f} -0.05" size="{W / 2 + t:.4f} {D / 2 + t:.4f} 0.05" '
                 f'rgba="{SHELL_RGBA["floor"]}" group="3"{materials.geom_attr("laminate_floor")}/>')
    for k, (x0, x1, part) in enumerate(((-t, FLOOR_ZONE_X - 0.006, "floor_work"), (FLOOR_ZONE_X - 0.006, FLOOR_ZONE_X, "floor_strip"),
                                        (FLOOR_ZONE_X, W + t, "floor"))):
        geoms.append(f'<geom name="s02_shell_floor_vis{k}" type="box" pos="{(x0 + x1) / 2:.4f} {D / 2:.4f} -0.01" '
                     f'size="{(x1 - x0) / 2:.4f} {D / 2 + t:.4f} 0.01" material="s02_{part}" group="1" contype="0" conaffinity="0"/>')
    box("s02_shell_ceiling", (-t, -t, H), (W + t, D + t, H + 0.10), SHELL_RGBA["ceiling"], "ceiling")
    holes = {"west": [], "east": [], "south": [], "north": []}
    for w in g["windows"]:
        holes[w["wall"]].append((w["span"][0], w["span"][1], w["sill"], w["head"]))
    for o in g["openings"]:
        holes[o["wall"]].append((o["span"][0], o["span"][1], 0.0, o["head"]))
    for wall, length in (("west", D), ("east", D), ("south", W), ("north", W)):
        segs = _wall_pieces(length, H, holes[wall])
        t = WALL_T[wall]
        for i, (a, b, z0, z1) in enumerate(segs):
            if wall == "west":
                lo, hi = (-t, a, z0), (0.0, b, z1)
            elif wall == "east":
                lo, hi = (W, a, z0), (W + t, b, z1)
            elif wall == "south":
                lo, hi = (a, -t, z0), (b, 0.0, z1)
            else:
                lo, hi = (a, D, z0), (b, D + t, z1)
            box(f"s02_shell_{wall}_{i}", lo, hi, SHELL_RGBA["wall"], "wall")
    a, b = MURAL["span"]                         # mural finish panel: 2 mm on the north wall face, look only (architecture)
    geoms.append(f'<geom name="s02_shell_mural_vis" type="box" pos="{(a + b) / 2:.4f} {D - 0.001:.4f} {sum(MURAL["z"]) / 2:.4f}" '
                 f'size="{(b - a) / 2:.4f} 0.0010 {(MURAL["z"][1] - MURAL["z"][0]) / 2:.4f}" material="s02_mural" group="1" contype="0" '
                 f'conaffinity="0"/>')
    S.world += '<body name="s02_shell">' + "".join(geoms) + "</body>"
    S.fixtures.append("s02_shell")
    # the shell's switch and socket plates (data/shell.json, kit plates) placed as the shell generator places them,
    # and its switch map for the bindings (adapter -> bindings.make(wiring=...)). The whole-home build skips this step:
    # its shell places them there.
    from benchmark.home import shell
    from benchmark.home.shell import fixtures, plan2d
    home = load_home()
    rows, wiring = fixtures.devices(shell.load_shell("s02"), plan2d.runs(home, "s02"), tuple(home["rooms"]["s02"]["origin"]))
    for r in rows:
        S.add(r)
    S.shell_meta = dict(wiring=wiring, devices=[r["name"] for r in rows])


def _wall_pieces(length, height, holes):
    """Rectangles (a, b, z0, z1) along a wall that leave the holes (a, b, sill, head) open."""
    holes = sorted(holes)
    out, x = [], 0.0
    for a, b, sill, head in holes:
        a, b = max(0.0, a), min(length, b)
        if a > x:
            out.append((x, a, 0.0, height))
        if sill > 0:
            out.append((a, b, 0.0, sill))
        if head < height:
            out.append((a, b, head, height))
        x = b
    if x < length:
        out.append((x, length, 0.0, height))
    return out


def massing(S, blocks):
    """Planning blocks of the proposed layout (not furniture): translucent boxes that show the footprint of each planned piece in
    the review cameras. Only in the opening option massing=true; never collide."""
    geoms = []
    for b in blocks:
        lo, hi = b["lo"], b["hi"]
        c = [(p + q) / 2 for p, q in zip(lo, hi)]
        s = [(q - p) / 2 for p, q in zip(lo, hi)]
        geoms.append(f'<geom name="s02_massing_{b["name"]}" type="box" pos="{c[0]:.3f} {c[1]:.3f} {c[2]:.3f}" size="{s[0]:.3f} {s[1]:.3f} {s[2]:.3f}" '
                     f'rgba="{b.get("rgba", "0.7 0.6 0.5 1")}" group="1" contype="0" conaffinity="0"/>')
    S.world += '<body name="s02_massing">' + "".join(geoms) + "</body>"


def weld(S, name, body1, body2, solref=(0.005, 1.0), active=True):
    """A weld between two placed objects (a press-fit seat: the filter cartridge in its jug), at their placed relative pose."""
    S.equality += (f'<weld name="{name}" body1="{body1}" body2="{body2}" solref="{solref[0]} {solref[1]}" '
                   f'active="{"true" if active else "false"}"/>')


STEPS = dict(provisional_shell=provisional_shell, massing=massing, weld=weld)


# ------------------------------------------------------------------------------------------------------------------------- build
@lru_cache(maxsize=1)
def _rows():
    with open(LAYOUT, encoding="utf-8") as f:
        return json.load(f)["rows"]


def layout(**opening):
    """The rows of the layout table that belong to one opening (a value for every key of OPTIONS), in order."""
    for k, v in opening.items():
        if v not in OPTIONS[k]:
            raise ValueError(f"S02 option {k}={v!r}; allowed: {OPTIONS[k]}")
    return [r for r in _rows() if all(opening[k] in vals for k, vals in r.get("when", {}).items())]


@table_rules.room_build("s02")
def build(opening="empty", massing=False, time="day", gate=False, lights=None):
    """The room of one opening, from the layout table. Returns the scene dictionary physics.model.build reads, plus the look."""
    S = Scene()
    for row in layout(opening=opening, massing=massing, gate=gate):
        S.add(row)
    look = make_look(S, time, lights)
    return dict(assets=S.mesh, world=S.world, contact=S.contact, equality=S.equality, actuator=S.actuator, look=look, used=S.used,
                info=S.info, cameras=S.cameras, fixtures=S.fixtures, scene=S, shell=getattr(S, "shell_meta", None))


# Daylight as S01 (morning sun from the south-east, the garden sky), with sky portals in this room's windows.
from roboaide.render import presets

DAY, EVENING, NIGHT = presets.DAY, presets.EVENING, presets.NIGHT     # S01's light unchanged; exposure metered per
#                                       camera; the HDRI is the infinite world environment seen through the windows, no backdrop
SKY_TINT = dict(day=(0.92, 0.96, 1.05), evening=(0.45, 0.60, 1.0), night=(0.30, 0.42, 1.0))        # S01's _day / _evening / _night


def make_look(S, time="day", preset=None):
    """preset None: every light by its time-of-day preset; "all_on": every light of data/lights.json on at any time
    (the task-opening lighting; review sheets are day + all on); "one_on:<light>": only that light of the spec on.
    Lights outside the spec (the toe-kick night glow) keep their time-of-day preset."""
    g = geometry()
    W, D = g["size"]
    spec = set(json.load(open(os.path.join(os.path.dirname(__file__), "data", "lights.json")))["lights"]) if preset else set()
    if preset and preset != "all_on" and not (preset.startswith("one_on:") and preset[7:] in spec):
        raise ValueError(f"S02 lights preset must be all_on or one_on:<light of lights.json>, got {preset!r}")
    lights, targets, state0 = [], {}, {}
    presets.kettle_pilot(targets, (a["body"] for a in S.looks), "kettle.led")
    # Only the actual digit faces. The built-in column faces local +Y,
    # so text generated along X needs reversing for a viewer at the front.
    for key, body, face, width, flip in (
            ("oven_display", "oven_housing", "display", 256, True),
            ("microwave_display", "microwave_housing", "display", 320, True),
            ("fridge_display", "fridge_housing", "display_face", 420, True),
            ("rice_bin_counter", "rice_bin_body", "counter_digits", 224, False)):
        if any(asset["body"] == body for asset in S.looks):
            fg = [1.0, 0.50, 0.10, 1.0] if key.startswith(("oven", "microwave")) else [0.78, 0.92, 1.0, 1.0]
            targets[key] = [dict(body=body, object=face, flip_u=flip, emit=1.0,
                                 text=dict(size=[width, 96], fg=fg, bg=[0.01, 0.01, 0.01, 1.0]))]
    from benchmark.home.rooms import lamp_on
    for L in S.lights:
        on = lamp_on(L, time)                          # by day on; S02's default otherwise: a light without a preset is on
        if L["name"] in spec:
            on = 1.0 if preset == "all_on" or preset == "one_on:" + L["name"] else 0.0
        if L["name"] in spec or L.get("glow"):
            targets[L["name"]] = [dict(light=L["name"])] + [dict(g) for g in (L.get("glows") or ([L["glow"]] if L.get("glow") else []))]
            state0[f"emission:{L['name']}"] = float(on)
        if on or L["name"] in spec or L.get("glow"):
            lights.append(dict({k: v for k, v in L.items() if k not in ("presets", "switch", "glow", "glows")}, on=float(on)))
    for w in g["windows"]:
        a, b = w["span"]
        zc, zs = (w["sill"] + w["head"]) / 2, w["head"] - w["sill"]
        if w["wall"] == "west":
            pos, d = (-0.01, (a + b) / 2, zc), (1.0, 0.0, 0.0)
        elif w["wall"] == "east":
            pos, d = (W + 0.01, (a + b) / 2, zc), (-1.0, 0.0, 0.0)
        elif w["wall"] == "north":
            pos, d = ((a + b) / 2, D + 0.01, zc), (0.0, -1.0, 0.0)
        else:
            pos, d = ((a + b) / 2, -0.01, zc), (0.0, 1.0, 0.0)
        lights.append(dict(name=f"sky_portal_{w['id']}", type="AREA", portal=True, pos=pos, dir=d, size=(b - a, zs), power=1.0))
    preset = dict(day=DAY, evening=EVENING, night=NIGHT)[time]
    look = dict(assets=S.looks, lights=lights, ambient=0.0, exposure=preset["exposure"],
                hdri=os.path.join(HDRI_DIR, "residential_garden.exr"), hdri_rot=200.0, hdri_strength=preset["sky"], hdri_view=1.0,
                hdri_hsv=(0.47, 0.85, 1.0), hdri_tint=SKY_TINT[time], state0=state0, targets=targets, glass_shadows=True, thin_glass=True,
                textures={f"s02_{part}": kit_textures(kid) for part, kid in SHELL_FINISH.items()})
    m = look["textures"]["s02_mural"]                 # compose the mural on its wall (tile origin MURAL["origin"], texture units)
    m["loc"] = (-MURAL["origin"][0] * m["scale"], 0.0, -MURAL["origin"][1] * m["scale"])
    if time == "day":
        look["sun"] = dict(dir=(-0.33, 0.86, -0.43), strength=DAY["sun"], color=(1.0, 0.90, 0.76), angle=1.2)
        look["ae_limits"] = dict(presets.DAY["ae"])
    else:
        look["ae_limits"] = dict(preset["ae"])
    look["render"] = dict(presets.PRESETS["standard"])
    return look
