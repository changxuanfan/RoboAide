"""Assemble the child's room from the ordered rows in data/layout.json.

The apartment places the room at the origin in benchmark/home/data/home.json.
Standalone builds use the same shell when available, with a simple enclosure as a fallback.
"""

import json
import os

import robocare.behaviors.library  # noqa: F401  (registers the fx behaviour types: abacus reading, sorter ratchet)
from benchmark.common import load_home
from robocare import paths
from robocare.physics import selfcollide, table_rules
from robocare.physics.asset import Asset

ROOM_ID = "s05"
DATA = paths.room_data("s05")
LAYOUT = os.path.join(DATA, "layout.json")
SHELL = os.path.join(DATA, "shell.json")
SELFCOLLIDE = os.path.join(DATA, "selfcollide.json")
SELFCOLLIDE_READ = None  # scenes read the union of every room's table (S01's and fx rows included); S05 writes its own


def _local_geometry():
    """Room size, door and window in the local frame, read from home.json (the one cross-room source)."""
    h = load_home()
    r = h["rooms"][ROOM_ID]
    (x0, y0), (x1, y1) = r["interior"]
    ox, oy = r["origin"]
    door = next(o for o in h["openings"] if ROOM_ID in o.get("between", ()))
    win = next(w for w in h["windows"] if w["room"] == ROOM_ID)
    geo = dict(
        origin=(ox, oy),
        size=(x1 - x0, y1 - y0),
        height=float(r["ceiling_m"]),
        door=dict(
            id=door["id"],
            x=(door["span"][0] - ox, door["span"][1] - ox),
            wall="north",
            head=h["wall"]["door_head_m"],
            clear=door.get("clear_m"),
        ),
        window=dict(
            id=win["id"],
            x=(win["span"][0] - ox, win["span"][1] - ox),
            wall="south",
            sill=win["sill_m"],
            head=win["head_m"],
        ),
        wall=h["wall"],
    )
    return geo


GEO = _local_geometry()
W, D = GEO["size"]  # 3.9 (x, west to east) x 3.6 (y, south to north)
H = GEO["height"]  # 2.6

# Zones of the room (local frame, metres; boxes on the floor plan). They drive the registry regions, the census report by zone,
# the review cameras and the active sets of the openings. Design targets from the zone plan.
ZONES = {
    "study": dict(
        lo=(0.00, 0.15), hi=(1.30, 1.50), desc="desk with shelf and pegboard on the west wall, chair, lamp, globe"
    ),
    "craft": dict(
        lo=(0.00, 1.50), hi=(0.95, 2.30), desc="craft cabinet with the latched drawer, art line above, drying rack"
    ),
    "nook": dict(lo=(0.00, 2.30), hi=(1.05, 3.15), desc="reading nook: face-out book wall and bean bag"),
    "aquarium": dict(
        lo=(0.00, 3.15), hi=(1.05, 3.60), desc="low cabinet on the north wall with the aquarium, feeder and care caddy"
    ),
    "entry": dict(lo=(1.05, 2.60), hi=(3.30, 3.60), desc="door swing, schoolbag bench, hooks, hamper, switches"),
    "wardrobe": dict(lo=(3.30, 2.40), hi=(3.90, 3.60), desc="sliding-door wardrobe on the east wall"),
    "sleep": dict(
        lo=(2.85, 0.10),
        hi=(3.90, 2.40),
        desc="solid-wood bed with under-bed drawers on the east wall, wall lamp, star projector",
    ),
    "play": dict(lo=(0.95, 0.40), hi=(2.85, 2.60), desc="rug, wooden railway, dollhouse, floor play"),
    "window": dict(
        lo=(0.95, 0.00),
        hi=(2.95, 0.40),
        desc="window with limiter and curtain, low toy bench with labelled bins under the sill",
    ),
}

# Options of an opening; a layout row's "when" names some of them. posture: where the child is ("absent" until the household
# child body is delivered, see out/requests); time: lighting preset; adult: whether a parent is in the opening.
OPTIONS = dict(
    posture=("absent", "desk", "bed", "standing", "floor"), time=("day", "evening", "night"), adult=(False, True)
)
DEFAULT_OPENING = dict(posture="absent", time="day", adult=False)


class Scene:
    """What MuJoCo and the renderer each need of the room, collected row by row (the S01 pattern, without S01's own steps)."""

    def __init__(self):
        self.world, self.mesh, self.contact, self.equality, self.actuator = "", "", "", "", ""
        self.looks, self.used, self.info, self.lights, self.cameras = [], {}, {}, [], {}
        self.bindings, self.frames = [], {}
        self._seen = set()
        self.posture = "absent"
        self.qinit = {}  # opening joint values, hinges in degrees and slides in metres

    def put(
        self,
        a,
        xy=(0, 0),
        yaw=0.0,
        z=0.0,
        fixed=True,
        mass=None,
        prefix=None,
        raw=False,
        pose=None,
        collide=True,
        scale=None,
    ):
        if scale not in (None, 1, 1.0):
            raise NotImplementedError("scaled placement: publish the object at its true size instead")
        if isinstance(a, str):
            a = Asset(a)
        roots = [k for k, b in a.meta["bodies"].items() if not b["parent"]]
        rp = {(prefix or a.name) + "_" + roots[0]: list(pose)} if pose is not None else None
        n0 = len(self.world)
        frag = (
            a.body_xml(pos=(xy[0], xy[1], z), yaw=yaw, fixed=fixed, prefix=prefix, mass=mass, root_pose=rp)
            if raw
            else a.placed(xy, yaw=yaw, z=z, fixed=fixed, mass=mass, prefix=prefix, root_pose=rp)
        )
        self.world += frag
        if a.name not in self._seen:
            self.mesh += a.asset_xml
            self._seen.add(a.name)
        name = prefix or a.name
        self.used[name] = a
        self.info[name] = dict(asset=a.name, mass=mass, fixed=fixed, z=float(z), xy=[float(xy[0]), float(xy[1])])
        self.contact += a.contact_xml()
        eq = a.meta.get("equality")
        if eq:
            self.equality += eq.replace("{P}", name + "_")
        act = a.meta.get(
            "actuator"
        )  # scene actuators an asset declares (the door_room closer's spring and dampers), as
        if act:  # robocare/layout/rows.py does for S01/S03; without them the closer did not close
            self.actuator += act.replace("{P}", name + "_")
        self.contact += selfcollide.contact_xml(a, name, fixed=fixed, body_xml=frag, path=SELFCOLLIDE_READ)
        self.looks.extend(a.look_assets())
        if not collide:
            self.world = self.world[:n0] + self.world[n0:].replace('group="3"', 'group="3" contype="0" conaffinity="0"')

    def bind_templates(self, row):
        name = row.get("name") or row["object"]
        a = self.used[name]
        from benchmark.common import templates

        rows, frames = templates(a.meta, name, {"{" + k + "}": v for k, v in row["bind"].items()})
        self.bindings.extend(rows)
        self.frames.update(frames)

    def camera(self, row):
        name, pos, target = row["camera"], row["pos"], row["target"]
        fovy = row.get("fovy", 60)
        self.world += (
            f'<body name="camera_target_{name}" pos="{target[0]} {target[1]} {target[2]}"/>'
            f'<camera name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}" mode="targetbody" target="camera_target_{name}" fovy="{fovy}"/>'
        )
        self.cameras[name] = dict(
            pos=list(pos),
            look_at=list(target),
            fovy=float(fovy),
            purpose=row.get("purpose", "review"),
            desc=row.get("desc", ""),
            **{k: float(row[k]) for k in ("shift_x", "shift_y") if row.get(k)},
        )

    def add(self, row):
        if "census" in row:  # an instance a device row builds (listed for the census only)
            return
        if "step" in row:  # device rows also name their asset under "object" (for the census)
            kw = {k: v for k, v in row.items() if k not in ("step", "when", "zone", "object")}
            if (
                kw.get("bedding") == "by_posture"
            ):  # the made quilt; folded at the foot while the child is in bed (bed openings)
                kw["bedding"] = "folded" if self.posture == "bed" else True
            STEPS[row["step"]](self, **kw)
        elif "object" in row:
            self.put(
                row["object"],
                tuple(row.get("xy", (0.0, 0.0))),
                row.get("yaw", 0.0),
                row.get("z", 0.0),
                row.get("fixed", False),
                row.get("mass"),
                row.get("name"),
                row.get("raw", False),
                row.get("pose"),
                row.get("collide", True),
                row.get("scale"),
            )
            if row.get("q"):  # opening values of slide joints (the kit curtain open by day): see open_slides
                self.world = open_slides(self.world, row.get("name") or row["object"], row["q"])
            if (
                row.get("bind") is not None
            ):  # the asset's behaviour templates (object.json "bindings"): {P} = this instance's prefix,
                self.bind_templates(
                    row
                )  # other {KEY} placeholders from the row's bind map (e.g. a remote's {AC} = its unit)
        elif "camera" in row:
            self.camera(row)
        elif "light" in row:
            self.lights.append(dict(row))
        elif "xml" in row:
            into = row.get("into", "world")
            setattr(self, into, getattr(self, into) + row["xml"])


def open_slides(world, prefix, q):
    """Start slide joints at an opening value v without a post-compile step: the joint's body is moved by v along the joint axis and the
    joint gets ref = v, so qpos0 = v is that pose and q = 0 is still the published rest pose (range, limits and the polynomial couplings,
    which act on q - qpos0 with a zero constant term, are unchanged). Only for bodies at their parent's origin with an identity quat
    (the kit curtain's segments)."""
    import re

    for jn, v in q.items():
        jm = re.search(r'<joint name="%s_%s"[^>]*?axis="([^"]+)"' % (re.escape(prefix), re.escape(jn)), world)
        if jm is None:
            raise KeyError(f"open_slides: no joint {prefix}_{jn}")
        bm = None
        for bm in re.finditer(r'<body name="[^"]+" pos="([^"]+)" quat="([^"]+)">', world[: jm.start()]):
            pass
        quat = [float(x) for x in bm.group(2).split()]
        if abs(quat[0] - 1.0) > 1e-6:
            raise ValueError(f"open_slides: {prefix}_{jn}: the body is turned in its parent; not supported")
        ax = [float(x) for x in jm.group(1).split()]
        p0 = [float(x) for x in bm.group(1).split()]
        pos = " ".join(f"{p0[i] + ax[i] * v:.6f}" for i in range(3))
        world = world[: bm.start(1)] + pos + world[bm.end(1) :]
        jm = re.search(r'<joint name="%s_%s"' % (re.escape(prefix), re.escape(jn)), world)
        world = world[: jm.end()] + f' ref="{v:.6f}"' + world[jm.end() :]
    return world


# Finishes of the stand-in enclosure: design-kit materials by reference (shell.json names the same for the real shell); world-space
# mapping so the wall pieces split by openings share one pattern origin.
SHELL_FINISHES = {
    "s05_shell_paint": "paint_sage",
    "s05_shell_feature": "wallpaper_s05_sage",
    "s05_shell_floor": "oak_herringbone",
    "s05_shell_ceiling": "paint_white",
}


def shell_textures():
    out = {}
    for mname, kid in SHELL_FINISHES.items():
        with open(os.path.join(paths.LIBRARY, "materials", kid, "material.json"), encoding="utf-8") as f:
            lt = dict(json.load(f)["look_textures"])
        for k in ("diff", "rough", "nor"):
            lt[k] = os.path.join(paths.ASSETS, lt[k])
        out[mname] = dict(lt, space="world")
    return out


def standin_shell(S):
    """Plain enclosure for single-room work (the whole home uses benchmark/home/shell/): floor, ceiling, four walls of the home's wall thickness with the door
    and window openings cut out at their home.json positions. Architecture: fixed, box collision, neutral colours."""
    t = GEO["wall"]["interior_m"]
    dx0, dx1 = GEO["door"]["x"]
    dh = GEO["door"]["head"]
    wx0, wx1 = GEO["window"]["x"]
    ws, wh = GEO["window"]["sill"], GEO["window"]["head"]
    wall = 'rgba="0.86 0.88 0.83 1" material="s05_shell_paint"'  # pale sage paint (kit paint_sage, SHELL_FINISHES)
    boxes = []

    def box(name, lo, hi, rgba=wall):
        c = [(a + b) / 2 for a, b in zip(lo, hi)]
        s = [max((b - a) / 2, 1e-4) for a, b in zip(lo, hi)]
        boxes.append(
            f'<geom name="standin_shell_{name}" type="box" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" '
            f'size="{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}" {rgba} group="0"/>'
        )

    box("floor", (-t, -t, -0.05), (W + t, D + t, 0.0), 'rgba="0.62 0.50 0.38 1" material="s05_shell_floor"')
    box("ceiling", (-t, -t, H), (W + t, D + t, H + 0.05), 'rgba="0.95 0.95 0.93 1" material="s05_shell_ceiling"')
    box("wall_west", (-t, -t, 0), (0, D + t, H), 'rgba="0.88 0.87 0.83 1" material="s05_shell_feature"')
    box("wall_east", (W, -t, 0), (W + t, D + t, H))
    # north wall with the door opening
    box("wall_north_w", (0, D, 0), (dx0, D + t, H))
    box("wall_north_e", (dx1, D, 0), (W, D + t, H))
    box("wall_north_head", (dx0, D, dh), (dx1, D + t, H))
    # south wall with the window opening
    box("wall_south_w", (0, -t, 0), (wx0, 0, H))
    box("wall_south_e", (wx1, -t, 0), (W, 0, H))
    box("wall_south_sill", (wx0, -t, 0), (wx1, 0, ws))
    box("wall_south_head", (wx0, -t, wh), (wx1, 0, H))
    S.world += '<body name="standin_shell">' + "".join(boxes) + "</body>"
    S.mesh += "".join(f'<material name="{m}" rgba="1 1 1 1"/>' for m in SHELL_FINISHES)
    S.info["standin_shell"] = dict(asset=None, fixed=True, architecture=True)


def device(S, fn, name, xy, yaw=0.0, z=0.0, q=None, **kw):
    """A finished device with its mechanism (benchmark/objects/children/mechanisms.py): the published asset placed under the instance name, plus
    what the description cannot carry (spring-column mattress, behaviour bindings, named frames)."""
    from benchmark.objects.children import mechanisms

    p = getattr(mechanisms, fn)(name, pos=(xy[0], xy[1], z), yaw=yaw, **kw)
    a = Asset(p.info["asset"])
    if a.name not in S._seen:
        S._seen.add(a.name)
    else:
        raise NotImplementedError(f"{a.name} placed twice: collision meshes would be declared twice")
    S.world += p.world
    S.mesh += p.assets
    S.contact += p.contact
    S.equality += p.equality
    S.actuator += getattr(p, "actuator", "") or ""
    S.bindings += p.bindings
    S.frames.update(p.frames)
    S.looks.extend(p.info["looks"] if "looks" in p.info else mechanisms.LOOKS[name])
    S.used[name] = a
    S.qinit.update({f"{name}_{joint}": value for joint, value in (q or {}).items()})
    S.info[name] = dict(
        asset=a.name, fixed=p.info.get("fixed", True), z=float(z), xy=[float(xy[0]), float(xy[1])], device=fn
    )


def temp_box(S, name, pos, half, kind="box", rgba=(0.80, 0.70, 0.58, 1)):
    """Design-gate massing: a plain block for a piece still to come, rendered but without collision (it must never
    hold or push anything); removed zone by zone as the real pieces land."""
    size = " ".join(f"{h:.4f}" for h in half[: dict(box=3, ellipsoid=3, cylinder=2, sphere=1)[kind]])
    S.world += (
        f'<geom name="{name}" type="{kind}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" size="{size}" '
        f'rgba="{" ".join(map(str, rgba))}" group="0" contype="0" conaffinity="0"/>'
    )
    S.info[name] = dict(asset=None, fixed=True, massing=True)


def bindings(S, items, **kw):
    """Behaviour bindings of loose objects placed by plain rows (library.counting_sorting: the abacus reading, the bean sorter's crank and drawer
    counts); the objects themselves are ordinary layout rows."""
    S.bindings += list(items)


STEPS = dict(standin_shell=standin_shell, device=device, temp_box=temp_box, bindings=bindings)


def layout(**opening):
    """The rows of the layout table that belong to one opening, in order."""
    if not hasattr(layout, "rows"):
        with open(LAYOUT, encoding="utf-8") as f:
            layout.rows = json.load(f)["rows"]
    op = dict(DEFAULT_OPENING, **opening)
    return [row for row in layout.rows if all(op.get(k) in vals for k, vals in row.get("when", {}).items())]


SHELL_FIXTURES = ("win_s05_s", "door_s05")  # placed by the shell generator in single:s05 / home mode


def shell_available():
    try:
        import benchmark.home.shell  # noqa: F401

        return True
    except ImportError:
        return False


# What each lamp's switch lights (S01's pattern, presets.S01_TARGETS): the Lamp behaviour outputs one emission name; these look targets
# make that name drive every glowing part of the fixture (and, for the ceiling lamp, its light object), in the room and in home mode
# (benchmark/composition.py prefixes them). Without them the shades of the desk lamp and the bed wall lamp stay dark.
# The downlights (kit asset "downlight", deep anti-glare: the 43 mm lens 45 mm up a cone): their lens glow is the shared
# presets.downlight_lens (the kit trim is open, asset set downlight_trim_open), its strength from the light's
# lumens and CCT in data/lights.json.
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "lights.json"), encoding="utf-8") as _stream:
    _LIGHTS = json.load(_stream)["lights"]


def _dl_lens(light, body):
    from robocare.render import presets

    return presets.downlight_lens(body, _LIGHTS[light]["lm"], _LIGHTS[light]["kelvin"])


def _dome(body):
    """The flush lamp's opal dome: S01's glow rule for the same fitting (presets._lamp_targets): look only (the light object does
    the lighting) at the cap presets.GLOW_MAX, as its 2500 lm lumen-rule glow is far above it, in the lamp's 3000 K colour. Without
    an emit the renderer gave the dome strength 5.0: a white disc, 1.3 % of showcase_stars clipped."""
    from robocare.render import presets

    return dict(
        body=body,
        object="diffuser",
        look_only="camera",
        emit=presets.GLOW_MAX,
        color=tuple(presets.CCT_RGB[_LIGHTS["ceiling_main"]["kelvin"]]),
    )


def _shade_cap():
    from robocare.render import presets

    return presets.SHADE_GLOW_MAX


_SHADE = _shade_cap()
LAMP_TARGETS = {
    "ceiling_lamp": {"ceiling_main": [dict(light="ceiling_main"), _dome("ceiling_lamp_lamp")]},
    "downlight_w": {"ceiling_w": [dict(light="ceiling_w"), _dl_lens("ceiling_w", "downlight_w_trim")]},
    "downlight_e": {"ceiling_e": [dict(light="ceiling_e"), _dl_lens("ceiling_e", "downlight_e_trim")]},
    # local lamps: their shades glow at most presets.SHADE_GLOW_MAX; without an emit the renderer uses the
    # material's own strength (the bedside lamp: 3.4 % of its shade >= 240 at the metered night exposure, 13 % on review_entry)
    "desk_lamp": {
        "desk_lamp_bulb": [
            dict(light="desk_lamp"),
            dict(body="desk_lamp_head", object="bulb", emit=_SHADE),
            dict(body="desk_lamp_head", object="shade_reflector", emit=_SHADE),
        ]
    },
    "bed_wall_lamp": {
        "bed_wall_lamp_bulb": [
            dict(light="bed_wall_light"),
            dict(body="bed_wall_lamp_arm", object="bulb", emit=_SHADE),
            dict(body="bed_wall_lamp_arm", object="shade", emit=_SHADE),
        ]
    },
    # Switch the area light together with the lid strip and its moving pilot lens.
    "aquarium": {
        "aquarium_light": [
            dict(light="aquarium_light"),
            dict(body="aquarium_lid", object="led_bar", emit=_SHADE, look_only=True),
            dict(
                body="aquarium_light_button",
                object="light_button_sun_lens",
                color=(1.0, 0.52, 0.12),
                emit=_SHADE,
                look_only=True,
            ),
        ]
    },
    "star_projector": {
        "star_projector_led": [dict(light="star_projector"), dict(body="star_projector_base", object="led")]
    },
    "night_light": {
        "night_light_glow": [dict(light="night_light_glow"), dict(body="night_light_plate", object="lens", emit=_SHADE)]
    },
    "lamp_bedside": {
        "lamp_bedside_bulb": [
            dict(light="lamp_bedside_bulb"),
            dict(body="lamp_bedside_base_01_obj_00", material="m_opaque__plastic__emissive_white_a01*", emit=_SHADE),
        ]
    },
}


def wiring_bindings(wiring, world):
    """Behaviours of the wall switches (the same wiring loop as S03): one BistableRocker per rocker of the shell's wiring and
    one Lamp per light, its switches appended, not overwritten, so a two-way light lists both rockers (Lamp XORs them); plus the bed
    wall lamp's own rocker. A Lamp's light is its emission target (LAMP_TARGETS)."""
    B, switch_of = [], {}
    rockers = [
        (f"{inst}_{jn}", names) for gangs in (wiring or {}).values() for inst, jn, names in gangs if jn != "push"
    ]
    rockers.append(("bed_wall_lamp_rocker0", ["bed_wall_lamp_bulb"]))
    for j, names in rockers:
        if f'name="{j}"' not in world:
            continue
        # rocker torque: the wall lamp's (lamp_wall) press point is 7 mm from its pivot, so 0.05 N m needed 7 N; 0.012 switches at
        # about 1.7 N and a 1 N brush does not
        B.append(
            dict(
                name=j,
                type="BistableRocker",
                bind=dict(joint=j, spring=j, damping=j, frictionloss=j),
                params=dict(initial="off", torque=0.012 if j == "bed_wall_lamp_rocker0" else 0.05),
            )
        )
        for ln in names:
            switch_of.setdefault(ln, []).append(f"{j}.on")
    for ln, src in sorted(switch_of.items()):
        B.append(dict(name=ln, type="Lamp", bind=dict(switch=src, light=ln)))
    return B


def lamp_targets(placed):
    out = {}
    for row, t in LAMP_TARGETS.items():
        if row in placed:
            out.update(t)
    return out


@table_rules.room_build("s05")
def build(posture="absent", time="day", adult=False):
    """The room of one opening, from the layout table, in single-room mode."""
    for k, v in dict(posture=posture, time=time, adult=adult).items():
        if v not in OPTIONS[k]:
            raise ValueError(f"S05 option {k}={v!r}; allowed: {OPTIONS[k]}")
    S = Scene()
    S.posture = posture
    shell_look = shell_meta = None
    if shell_available():
        from benchmark.home import shell

        out = shell.build("single:s05")
        for row in out["rows"]:
            S.add(row)
        shell_look, shell_meta = out["look"], out["meta"]
    else:
        standin_shell(S)
    placed = set()
    for row in layout(posture=posture, time=time, adult=adult):
        if shell_look is not None and row.get("name") in SHELL_FIXTURES:
            continue  # the shell places the room's window (and door) itself
        S.add(row)
        placed.add(row.get("name"))
    if shell_meta is not None:
        S.bindings += wiring_bindings(shell_meta.get("wiring"), S.world)
    from benchmark.composition import lamp_row

    lights = [
        L for L in (lamp_row(r, time) for r in S.lights) if L
    ]  # each row's time-of-day preset (lamp_on: by day every lamp is on)
    look = dict(lights=lights, assets=S.looks, time=time, textures=shell_textures(), targets=lamp_targets(placed))
    if shell_look is not None:
        from benchmark.home.shell.look import merge

        look = merge(look, shell_look)
    look["thin_glass"] = True  # thin-glass shading for windows, tank and glass props
    S.bindings = tune_bindings(S.bindings)  # functional tuning: actuation forces, read-only holds, the radio
    return dict(
        assets=S.mesh,
        world=S.world,
        look=look,
        contact=S.contact,
        equality=S.equality,
        actuator=S.actuator,
        used=S.used,
        info=S.info,
        cameras=S.cameras,
        bindings=S.bindings,
        frames=S.frames,
        scene=S,
        qinit=S.qinit,
        shell=shell_meta,
        shell_look=shell_look,
    )


# whole-home functional rule forces (buttons 2-5 N, rockers 2-4 N at the press face, knobs 0.05-0.3 N m)
ROCKER_TORQUE = {"bed_wall_lamp_rocker0": 0.020, "night_light_switch": 0.014}  # 2.5 N x press lever (8.1 mm, 5.5 mm)
DETENT_TORQUE = {"radio_volume": 0.08, "radio_tuning": 0.08, "railway_points_e": 0.05, "railway_points_w": 0.05}


def tune_bindings(rows):
    """In place on the room's binding rows; returns them. Keys own a 3.5 N return spring (AC remote keys 1-2 N before); the lamp buttons
    3.5 N; wall rockers 0.06 N m (24.1 mm press face) and the small rockers by press lever; radio and railway detents; the craft
    cabinet's crossbolt holds 3 N; and the bedside radio gets its S05Radio state (power by the volume knob, band, station, sound)."""
    from benchmark.objects.children import room_behaviors  # noqa: F401  registers S05Radio
    from robocare.behaviors.devices import tune_keys

    tune_keys(rows)
    names = {b.get("name") for b in rows}
    for b in rows:
        t, n, p = b.get("type"), b.get("name", ""), b.setdefault("params", {})
        if t == "SpringReturnButton" and "spring" in b.get("bind", {}):
            if p.get("force", 2.5) < 4.5:
                p["force"] = 4.5
            b["bind"].setdefault(
                "damping", b["bind"]["joint"]
            )  # critically damped (the 0.09-damped key overshot to the press point at 2 N)
        elif t == "BistableRocker":
            if n == "thermo_mode" and p.get("torque", 0) < 2.5:
                p["torque"] = 2.5  # thermometer mode slide (asset template 1.2 N switched at 1-2 N)
            elif n in ROCKER_TORQUE:
                p["torque"] = ROCKER_TORQUE[n]
            elif n.startswith("shell_sw_") and p.get("torque", 0.05) < 0.06:
                p["torque"] = 0.06
        elif t == "StopDetent" and n in DETENT_TORQUE:
            p["torque"] = DETENT_TORQUE[n]
        elif t == "S05BoltLatch":
            rows.append(
                dict(
                    name=f"{n}_bolt_hold",
                    type="JointFriction",
                    bind=dict(frictionloss=[b["bind"]["bolt"]]),
                    params=dict(value=3.0),
                )
            )
    if {"radio_volume", "radio_band", "radio_tuning"} <= names and "radio" not in names:
        rows.append(
            dict(
                name="radio",
                type="S05Radio",
                bind=dict(
                    volume="radio_volume.index",
                    band="radio_band.label",
                    station="radio_tuning.label",
                    indicator="bedside_radio_led_tune",
                ),
            )
        )
    if "radio_tuning" in names and "radio_dial" not in names:
        # The radio asset declares a one-way linkage between these two limited joints.
        rows.append(
            dict(
                name="radio_dial",
                type="CoupledJoints",
                bind=dict(
                    leader="bedside_radio_tuning",
                    follower="bedside_radio_pointer",
                    follower_spring="bedside_radio_pointer",
                ),
                params=dict(deadband_frac=0.0, stiffness=80.0),
            )
        )
    return rows
