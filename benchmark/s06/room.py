"""Assemble a nursery opening from data/layout.json.

Positions use metres from the southwest interior floor corner, with +x east and +y north.
The apartment adds rooms.s06.origin and supplies the walls and switch plates.
"""

import json
import os
import re

from benchmark.common import load_home
from robocare import paths
from robocare.physics import materials, selfcollide, table_rules
from robocare.physics.asset import Asset

DATA = paths.room_data("s06")
LAYOUT = os.path.join(DATA, "layout.json")


def _geometry():
    """Room size, door and windows in the local frame, from the home table (the only source)."""
    home = load_home()
    r = home["rooms"]["s06"]
    (x0, y0), (x1, y1) = r["interior"]
    ox, oy = r["origin"]
    g = dict(
        W=round(x1 - x0, 4),
        D=round(y1 - y0, 4),
        H=r["ceiling_m"],
        origin=(ox, oy),
        door_head=home["wall"]["door_head_m"],
    )
    door = next(o for o in home["openings"] if o["id"] == "door_s06")
    g["door"] = dict(x=(round(door["span"][0] - ox, 4), round(door["span"][1] - ox, 4)), wall="north")
    wins = {}
    for w in home["windows"]:
        if w.get("room") != "s06":
            continue
        if w["wall"] == "y":  # a window in a wall of constant y: span is along x
            wins[w["id"]] = dict(
                wall="south" if w["at"] < oy else "north",
                span=(round(w["span"][0] - ox, 4), round(w["span"][1] - ox, 4)),
                z=(w["sill_m"], w["head_m"]),
            )
        else:
            wins[w["id"]] = dict(
                wall="east" if w["at"] > ox else "west",
                span=(round(w["span"][0] - oy, 4), round(w["span"][1] - oy, 4)),
                z=(w["sill_m"], w["head_m"]),
            )
    g["windows"] = wins
    return g


GEOM = _geometry()
W, D, H = GEOM["W"], GEOM["D"], GEOM["H"]

# What a row's `when` can name, and the values of each (layout v2). `time` drives the light presets; `baby` and `mother` are the
# places of the two household members in an opening (their bodies come from src/robocare/resident/household.py when it lands).
OPTIONS = dict(
    time=("day", "evening", "night"),
    baby=("crib", "play_mat", "mat_sitting", "changing", "arms", "lap", "stroller", "bath"),
    mother=(
        "standing",
        "glider",
        "kneeling_crib",
        "changing",
        "walking",
        "door",
        "glider_rx",
        "stand_rx",
        "changing_rx",
        "kneel_mat",
        "glider_shoulder_rx",
        "stand_basket",
    ),
    lights=("time", "all_on", "changing_sconce", "floor_lamp"),
    # build switches (options, never the environment): the top-down review leaves the ceiling out; softfix off = soft goods
    # free; columns off = rigid slabs for the spring columns (cost measurement); roomstate layout = the layout poses
    # instead of the settled room_state (the settle itself); people_sink off = people as household places them (the people settle)
    top_view=("off", "on"),
    softfix=("on", "off"),
    columns=("on", "off"),
    roomstate=("settled", "layout"),
    people_sink=("on", "off"),
)
DEFAULT_OPENING = dict(
    time="day",
    baby="crib",
    mother="glider",
    lights="time",
    top_view="off",
    softfix="on",
    columns="on",
    roomstate="settled",
    people_sink="on",
)
# Task-opening lighting (spec data/lights.json): "time" = the time-of-day presets of the light rows
# (by day every lamp is on, benchmark.composition.lamp_on), "all_on" = every light of the spec on, or the name of the one light that
# is on alone. The moon night light is in the spec (every render has ALL lights on, night-route lights
# included); its Lamp follows with "all_on" in its initial state.
SPEC_LIGHTS = (
    "ceiling_main",
    "downlight_0",
    "downlight_1",
    "downlight_2",
    "downlight_3",
    "downlight_4",
    "downlight_5",
    "changing_sconce",
    "floor_lamp",
    "night_light",
)
# Lamp fixtures whose shade glows when lit (without this the two shades stay dark under all_on). The light row's lamp
# behaviour (data/layout.json: the sconce's rocker, the floor lamp's foot button) writes emission:<light>_glow; that target drives the light
# object and the fixture's own shade and bulb at the kit's emit_max (the linen shade's) times the row's preset factor.
# shade / bulb emission strength at full brightness follows the lamp's lumens (the glow rule): emit x lumens / lm_ref, at most
# 1.0 (shade luminance <= ~700 cd/m2, below clip at the night review exposure). lm_ref is the lumens where the shade reaches the cap
# (sconce 250 lm, floor lamp 400 lm: strength 1.0); the spec's sconce 60 lm and floor lamp 110 lm give 0.24 / 0.275 (brighter
# shades read as blown-out white on s06_night), and every local lamp's shade is held at presets.SHADE_GLOW_MAX (0.4) as well
GLOW_FIXTURES = dict(
    lamp_wall=dict(body="arm", emit=1.0, lm_ref=250.0), lamp_floor=dict(body="lamp", emit=1.0, lm_ref=400.0)
)
GLOW_MAX = 1.0
# the moon night light's opal cover (object nl_moon on night_light_body): S01's night light values:
# 6 lm, 2200 K, a fixed cover glow 0.25 (about 100 cd/m2 amber), not the lumen rule
NIGHT_GLOW = 0.25


def options(opening):
    """The opening over the defaults."""
    return dict(DEFAULT_OPENING, **(opening or {}))


class Scene:
    """Physics and rendering inputs of the room, collected row by row (the S01 pattern, without S01's own soft-goods hooks)."""

    def __init__(self, opening):
        self.opening = opening
        self.world, self.mesh, self.contact, self.equality, self.actuator = "", "", "", "", ""
        self.looks, self.lights, self.used, self.info, self.cameras = [], [], {}, {}, {}
        self.bindings, self.frames, self.devices = [], {}, {}
        self.textures = {}
        self.qinit = {}
        self._seen = set()
        self.light_rows, self.targets = {}, {}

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
        zone=None,
    ):
        n0 = len(self.world)
        a = Asset(a) if isinstance(a, str) else a
        rp = None
        if pose is not None:
            roots = [k for k, b in a.meta["bodies"].items() if not b["parent"]]
            if len(roots) > 1:
                raise ValueError(f"{a.name}: pose= for a multi-root object is not supported in S06 yet")
            rp = {(prefix or a.name) + "_" + roots[0]: list(pose)}
        if raw:
            frag = a.body_xml(pos=(xy[0], xy[1], z), yaw=yaw, fixed=fixed, prefix=prefix, mass=mass, root_pose=rp)
        else:
            frag = a.placed(xy, yaw=yaw, z=z, fixed=fixed, mass=mass, prefix=prefix, root_pose=rp)
        if a.name == "teacup_white_2":
            from benchmark.objects.nursery import cup

            frag = cup.split_wall(frag, prefix or a.name)
        if a.name == "pump_bottle_counter":
            from benchmark.shared import pump

            frag, pair = pump.install(frag, prefix or a.name)
            self.contact += pair
        self.world += frag
        if a.name not in self._seen:
            self.mesh += a.asset_xml
            self._seen.add(a.name)
        key = prefix or a.name
        self.used[key] = a
        self.info[key] = dict(
            asset=a.name, mass=mass, fixed=fixed, z=float(z), xy=[float(xy[0]), float(xy[1])], zone=zone
        )
        self.contact += a.contact_xml()
        eq = a.meta.get("equality")
        if eq and not re.search(r"\{(?!P\})[A-Z]+\}", eq):
            self.equality += eq.replace("{P}", key + "_")
        act = a.meta.get("actuator")  # scene actuators an asset declares (the door closer's spring and dampers,
        if act:  # for example), as robocare/layout/rows.py and S05 do; without them it does not close
            self.actuator += act.replace("{P}", key + "_")
        self.contact += selfcollide.contact_xml(a, key, fixed=fixed, body_xml=frag)
        self.looks.extend(a.look_assets())
        for fname, f in (
            a.meta.get("frames") or {}
        ).items():  # the asset's named frames (an AC's IR receiver, a remote's emitter)
            if f.get("body") in a.meta["bodies"]:
                self.frames.setdefault(
                    f"{key}_{fname}",
                    dict(
                        body=f"{key}_{f['body']}",
                        pos=[float(v) for v in f["pos"]],
                        quat=[float(v) for v in f.get("quat", (1.0, 0.0, 0.0, 0.0))],
                    ),
                )
        if not collide:
            self.world = self.world[:n0] + self.world[n0:].replace('group="3"', 'group="3" contype="0" conaffinity="0"')

    def _bind_spec(self, spec, n):
        """A binding spec of an object row: "{n}" in names and binding values is the row's name; a parameter given as
        {"by_time": {time: value}} takes this opening's value (e.g. the night light on at night)."""

        def sub(v):
            if isinstance(v, str):
                return v.replace("{n}", n)
            if isinstance(v, dict) and "by_time" in v:  # "all_on": the value under lights=all_on (every render has
                if (
                    "all_on" in v and self.opening.get("lights") == "all_on"
                ):  # all lights on, night-route lights included)
                    return v["all_on"]
                return v["by_time"].get(self.opening.get("time", "day"), v.get("default"))
            if (
                isinstance(v, dict) and "if_lit" in v
            ):  # whether a light row is on in this opening (time preset or lights=)
                return v["then"] if self.light_factor(self.light_rows[v["if_lit"]]) > 0 else v["else"]
            if isinstance(v, dict):
                return {k: sub(x) for k, x in v.items()}
            if isinstance(v, list):
                return [sub(x) for x in v]
            return v

        return sub(dict(spec))

    def hang(self, row):
        """A hung item (hung items are breakable welds): a weld `hang_<name>` from the holder (`on`: a body name, default the
        world) to the item's root body, and the engine's Hanging behaviour on it (lifted or yanked it comes off, brought back to the hook
        it hangs again). hang = dict(on=<body>, hook=<frame name> | [x, y, z] in the holder's frame (default: where the item is placed),
        break_force=N)."""
        h = row["hang"]
        key = row.get("name") or row["object"]
        a = self.used[key]
        root = next(k for k, b in a.meta["bodies"].items() if not b["parent"])
        item, on, weld = f"{key}_{root}", h.get("on", "world"), f"hang_{key}"
        self.equality += f'<weld name="{weld}" body1="{on}" body2="{item}" solref="0.02 1"/>'
        hook = h.get("hook")
        if not isinstance(hook, str):
            pos = hook if hook is not None else [row["xy"][0], row["xy"][1], row.get("z", 0.0)]
            hook = f"hook_{key}"
            self.frames[hook] = dict(body=on, pos=tuple(float(v) for v in pos))
        self.bindings.append(
            dict(
                name=weld,
                type="Hanging",
                bind=dict(force=weld, loop=item, hooks=[hook], weld=weld, capture=weld),
                params=dict(break_force=float(h.get("break_force", 25.0))),
            )
        )

    def camera(self, name, pos, target, fovy=55, purpose="review", shift_x=0.0, shift_y=0.0):
        self.world += (
            f'<body name="camera_target_{name}" pos="{target[0]} {target[1]} {target[2]}"/>'
            f'<camera name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}" mode="targetbody" target="camera_target_{name}" fovy="{fovy}"/>'
        )
        self.cameras[name] = dict(
            pos=list(pos), target=list(target), fovy=fovy, purpose=purpose, shift_x=shift_x, shift_y=shift_y
        )

    def light(self, row):
        """A lamp row: on in this opening's time of day at its preset factor (by day every lamp is on). Written
        in the renderer's light format: power from the row's lumens and CCT as S01's lamps (presets.power_from_lumens, white balance
        4000 K), colour CCT_RGB."""
        from robocare.render import presets

        factor = self.light_factor(row)
        if row.get("fixture") == "downlight":  # kit downlight lens (shared): registered even when off
            n = row["light"]
            lm_on = float(row.get("lumens", 900.0)) * (factor or 1.0)
            self.targets[f"{n}_glow"] = [
                dict(light=n),
                presets.downlight_lens(f"{n}_trim", lm_on, int(row.get("kelvin", 4000))),
            ]
            kc = min(presets.CCT_RGB, key=lambda c: abs(c - int(row.get("kelvin", 4000))))
            self.bindings.append(
                dict(
                    name=f"{n}_fixed",
                    type="S06FixedLight",
                    bind=dict(light=f"{n}_glow"),  # room mode: no plates
                    params=dict(level=float(factor or 0.0), color=list(presets.CCT_RGB[kc])),
                )
            )
        if row.get("fixture") == "ceiling_lamp_flush":  # the round opal main light (S05's flush lamp); its
            n = row["light"]  # dome glows for the eye only, capped at GLOW_MAX like every shade
            self.targets[f"{n}_glow"] = [
                dict(light=n),
                dict(body=f"{n}_lamp", object="diffuser", look_only=True, emit=presets.GLOW_MAX),
            ]
            kc = min(presets.CCT_RGB, key=lambda c: abs(c - int(row.get("kelvin", 3000))))
            self.bindings.append(
                dict(
                    name=f"{n}_fixed",
                    type="S06FixedLight",
                    bind=dict(light=f"{n}_glow"),  # room mode: as the downlights
                    params=dict(level=float(factor or 0.0), color=list(presets.CCT_RGB[kc])),
                )
            )
        if row.get("fixture") == "night_light_moon":  # registered even when off: its button drives <light>_glow
            n = row["light"]
            k = min(presets.CCT_RGB, key=lambda c: abs(c - int(row.get("kelvin", 2200))))
            self.targets[f"{n}_glow"] = [
                dict(light=n),
                dict(
                    body=f"{n}_body",
                    object="nl_moon",
                    look_only=True,
                    emit=round(NIGHT_GLOW * (self.light_factor(row) or 1.0), 3),
                    color=tuple(presets.CCT_RGB[k]),
                ),
            ]
        g = GLOW_FIXTURES.get(row.get("fixture"))
        if g:  # registered even when off, so switching the lamp on lights the shade
            n, body = row["light"], f"{row['light']}_{g['body']}"
            full = min(
                GLOW_MAX, presets.SHADE_GLOW_MAX, g["emit"] * float(row.get("lumens", g["lm_ref"])) / g["lm_ref"]
            )  # shade cap
            e = round(full * (factor or 1.0), 3)
            self.targets[f"{n}_glow"] = [
                dict(light=n),
                dict(body=body, object="shade", emit=e),
                dict(body=body, object="bulb", emit=e),
            ]
        if not factor:
            return
        k = int(row.get("kelvin", 2700))
        col = presets.CCT_RGB[min(presets.CCT_RGB, key=lambda c: abs(c - k))]
        kind = dict(area="AREA", spot="SPOT", point="POINT")[row["kind"]]
        cone = (
            float(row.get("spot_deg", 70.0)) if kind == "SPOT" else None
        )  # a spot's lumens leave through its cone (presets)
        power = (
            presets.power_from_lumens(
                row["lumens"],
                min(presets.CCT_RGB, key=lambda c: abs(c - k)),
                cone=cone,
                blend=presets.SPOT_BLEND_DEFAULT,
            )
            if "lumens" in row
            else row.get("power_w", 20.0)
        )
        L = dict(
            name=row["light"],
            type=kind,
            pos=tuple(row["pos"]),
            power=power * factor,
            color=col,
            fixture=row.get("fixture"),
            switch=row.get("switch"),
        )
        if kind == "AREA":
            L.update(dir=tuple(row.get("dir") or (0.0, 0.0, -1.0)), size=tuple(row.get("size", (0.2, 0.2))))
            if row.get("shape"):  # a round fitting's disc
                L["shape"] = row["shape"]
        elif kind == "SPOT":
            # the renderer reads "spot" (full cone, degrees) and "blend"; "spot_deg" alone was ignored (every spot rendered at 90°)
            L.update(
                dir=tuple(row.get("dir") or (0.0, 0.0, -1.0)),
                spot=cone,
                blend=presets.SPOT_BLEND_DEFAULT,
                size=float(row.get("size", (0.04,))[0]),
            )
        else:
            L.update(size=float(row.get("size", (0.04,))[0]))
        self.lights.append(L)

    def _projector_light(self, name):
        """Use the asset's point source inside the moving perforated dome."""
        from robocare.render import presets

        meta = self.used[name].meta
        (source,) = meta["light_rows"]
        target = meta["targets"][source["target"]]
        key = f"{name}_{source['target']}"
        base = f"{name}_{target['body']}"
        k = source["kelvin"]
        color = presets.CCT_RGB[k]
        # The power button starts off even in an all-on room. Only the LED
        # itself is exempt from shadowing the point source inside it.
        self.lights.append(
            dict(
                name=name,
                parent=base,
                type="POINT",
                pos=source["pos"],
                radius=source["radius"],
                power=presets.power_from_lumens(source["lumens"], k),
                on=0.0,
                color=color,
                unblock=base,
                unblock_object=target["object"],
            )
        )
        self.targets[key] = [dict(light=name), dict(body=base, object=target["object"], color=color, look_only=True)]

    def light_factor(self, row):
        """The preset factor of a light row in this opening: 0 when off."""
        from benchmark.composition import lamp_on

        preset = lamp_on(row, self.opening.get("time", "day"))  # by day on; S06's default otherwise: on
        mode = self.opening.get("lights", "time")
        if mode != "time" and row["light"] in SPEC_LIGHTS:
            preset = True if (mode == "all_on" or mode == row["light"]) else False
        if preset is False or preset == 0:
            return 0.0
        return 1.0 if preset is True else float(preset)

    def add(self, row):
        if "object" in row:
            self.put(
                row["object"],
                tuple(row.get("xy", (0.0, 0.0))),
                row.get("yaw", 0.0),
                row.get("z", 0.0),
                row.get("fixed", True),
                row.get("mass"),
                row.get("name"),
                row.get("raw", False),
                row.get("pose"),
                row.get("collide", True),
                row.get("zone"),
            )
            if row["object"] == "star_projector":
                self._projector_light(row.get("name") or row["object"])
            for j, val in (
                row.get("q") or {}
            ).items():  # opening values of the object's joints (hinges in degrees, slides in m)
                if (
                    isinstance(val, dict) and "by_time" in val
                ):  # {"by_time": {time: value}, "default": value} (the curtains by day)
                    val = val["by_time"].get(self.opening.get("time", "day"), val.get("default"))
                self.qinit[f"{row.get('name') or row['object']}_{j}"] = val
            if row.get("hang"):
                self.hang(row)
            for spec in row.get("bind", ()):  # behaviours of a published object (switch, lamp, display)
                self.bindings.append(self._bind_spec(spec, row.get("name") or row["object"]))
            for tname, specs in (
                row.get("glow") or {}
            ).items():  # emission targets a row's Lamp writes (the globe table lamp)
                n = row.get("name") or row["object"]
                self.targets[tname.replace("{n}", n)] = json.loads(json.dumps(specs).replace("{n}", n))
        elif "camera" in row:
            self.camera(
                row["camera"],
                row["pos"],
                row["target"],
                row.get("fovy", 55),
                row.get("purpose", "review"),
                row.get("shift_x", 0.0),
                row.get("shift_y", 0.0),
            )
        elif "light" in row:
            self.light(row)
        elif "xml" in row:
            into = row.get("into", "world")
            setattr(self, into, getattr(self, into) + row["xml"])
        else:
            STEPS[row["step"]](self, **{k: v for k, v in row.items() if k not in ("step", "when", "zone", "note")})


SHELL = os.path.join(DATA, "shell.json")


def _finish(S, kit_id, rgba):
    """A design-kit finish by reference: an MJCF material named s06_<kit id> on the stand-in geoms, and the renderer's texture entry
    (look["textures"], box projection in world space so wall pieces split by openings line up) pointing at the kit's maps."""
    name = f"s06_{kit_id}"
    if name not in S.textures:
        meta = json.load(open(os.path.join(paths.LIBRARY, "materials", kit_id, "material.json"), encoding="utf-8"))
        lt = dict(meta["look_textures"])
        for k in ("diff", "rough", "nor"):
            if k in lt:
                lt[k] = os.path.join(paths.ASSETS, lt[k])
        lt["space"] = "world"
        S.textures[name] = lt
        S.mesh += f'<material name="{name}" rgba="{" ".join(map(str, rgba))}"/>'
    return name


# wall thickness per side (home.json wall: interior partitions 0.2 m; exterior 0.3 m growing outward): S05 to the west and the foyer
# to the north are interior partitions, the south and east walls (the windows) are exterior
WALLS = dict(north=0.2, west=0.2, south=0.3, east=0.3)


def temp_enclosure(S, wall=None, plaster=(0.93, 0.88, 0.84, 1), floor=(0.72, 0.58, 0.43, 1)):
    """Stand-in for the shared shell (`benchmark/home/shell/`) when the room is built alone: a floor slab, a ceiling and four walls of
    plain boxes with the door and the two windows cut out (sill and head kept). Static world geometry, architecture only. The pieces
    wear the finishes S06 asks of the shell (data/shell.json: kit-a materials by reference) and are visible to the renderer."""
    from benchmark.home import shell

    shell.add_neighbours(S, "s06")
    S.textures.update(S.context_textures)
    g = GEOM
    with open(SHELL, encoding="utf-8") as f:
        fin = json.load(f)
    th = dict(WALLS, **(wall or {}))
    x0, x1, y0, y1 = -th["west"], W + th["east"], -th["south"], D + th["north"]
    slab = ((x0 + x1) / 2, (y0 + y1) / 2), ((x1 - x0) / 2, (y1 - y0) / 2)
    boxes = [("tmp_shell_floor", (*slab[0], -0.05), (*slab[1], 0.05), floor)]
    if S.opening.get("top_view", "off") != "on":  # the top-down review render leaves the ceiling out
        boxes.append(("tmp_shell_ceiling", (*slab[0], H + 0.05), (*slab[1], 0.05), plaster))

    def wall_run(side, length, cuts):
        """Pieces of one wall between its openings: cuts = [(a, b, z_lo, z_hi)] along the wall."""
        pieces, s = [], 0.0
        for a, b, zl, zh in sorted(cuts):
            if a > s:
                pieces.append((s, a, 0.0, H))
            if zl > 0:
                pieces.append((a, b, 0.0, zl))
            pieces.append((a, b, zh, H))
            s = b
        if s < length:
            pieces.append((s, length, 0.0, H))
        out = []
        for i, (a, b, zl, zh) in enumerate(pieces):
            c, h, z = (a + b) / 2, (b - a) / 2, (zl + zh) / 2
            t = th[side]
            if side in ("south", "north"):
                y = -t / 2 if side == "south" else D + t / 2
                ext = (
                    th["west"] if a == 0.0 else 0.0,
                    th["east"] if b == length else 0.0,
                )  # corners: the y walls run through
                out.append(
                    (
                        f"tmp_shell_{side}_{i}",
                        (c + (ext[1] - ext[0]) / 2, y, z),
                        (h + sum(ext) / 2, t / 2, (zh - zl) / 2),
                        plaster,
                    )
                )
            else:
                x = -t / 2 if side == "west" else W + t / 2
                out.append((f"tmp_shell_{side}_{i}", (x, c, z), (t / 2, h, (zh - zl) / 2), plaster))
        return out

    cuts = {"north": [(*g["door"]["x"], 0.0, g["door_head"])], "south": [], "east": [], "west": []}
    for w in g["windows"].values():
        cuts[w["wall"]].append((*w["span"], *w["z"]))
    boxes += wall_run("south", W, cuts["south"]) + wall_run("north", W, cuts["north"])
    boxes += wall_run("west", D, cuts["west"]) + wall_run("east", D, cuts["east"])
    for name, pos, size, rgba in boxes:
        if name == "tmp_shell_floor":
            kit = fin["floor"]
        elif name == "tmp_shell_ceiling":
            kit = fin["ceiling"]["finish"]
        else:
            kit = fin["walls"][name.split("_")[2]]["finish"]
        mat = _finish(S, kit, rgba)
        # friction of the material class: the floor laminate (0.35), walls and ceiling painted wall (0.50)
        mu = " ".join(
            f"{v:g}" for v in materials.friction(materials.FLOOR if name == "tmp_shell_floor" else materials.WALL)
        )
        S.world += (
            f'<geom name="{name}" type="box" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
            f'size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}" material="{mat}" group="1" '
            f'friction="{mu}"/>'
        )


def device(S, kind, name, pos, yaw=0.0, state=None, xml_opts=None, bind_opts=None, eq_opts=None):
    """Add a nursery device and its contacts, constraints, bindings, frames and initial state."""
    from benchmark.objects import nursery as devices

    mod = getattr(devices, kind)
    if hasattr(mod, "parts"):  # final look: published asset(s) (joint names unchanged)
        frag, mesh, contact = mod.parts(name, pos=pos, yaw=yaw, **(xml_opts or {}))
        names = (
            [xml_opts["asset"]]
            if xml_opts and "asset" in xml_opts  # one module, several assets (curtains per window)
            else [mod.ASSET]
            if isinstance(mod.ASSET, str)
            else list(mod.ASSET)
        )
        S.world += frag
        S.contact += contact
        if not any(n in S._seen for n in names):  # mesh assets once per object (parts() returns them together)
            S.mesh += mesh
        S._seen.update(names)
        S.used[name] = Asset(names[0])
        S.looks.extend(mod.looks(name) if hasattr(mod, "looks") else _looks(names[0], name))
    else:
        S.world += mod.xml(name, pos=pos, yaw=yaw, **(xml_opts or {}))
        if hasattr(mod, "contact"):
            S.contact += mod.contact(name)
    if hasattr(mod, "equality"):
        S.equality += mod.equality(name, **(eq_opts or {}))
    if hasattr(mod, "bindings"):
        specs, frames = mod.bindings(name, **(bind_opts or {}))
        S.bindings += specs
        S.frames.update(frames)
    S.devices[name] = dict(kind=kind, state=state or {})
    S.info[name] = dict(
        asset=(xml_opts or {}).get("asset") or getattr(mod, "ASSET", None) or f"prototype:{kind}",
        xy=list(pos[:2]),
        zone=None,
        fixed=kind == "dresser",
    )


def _looks(asset_name, prefix):
    a = Asset(asset_name)
    a.prefix = prefix + "_"
    return a.look_assets()


def temp_box(S, name, pos, half, rgba=(0.80, 0.70, 0.58, 1), visible=False):
    """Add a fixed support box, hidden from the renderer unless visible is set."""
    S.world += (
        f'<geom name="{name}" type="box" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}" '
        f'rgba="{" ".join(map(str, rgba))}" group="{0 if visible else 3}" friction="0.4 0.005 0.0001"/>'
    )


STEPS = dict(temp_enclosure=temp_enclosure, device=device, temp_box=temp_box)


def layout(**opening):
    """The rows of the layout table that belong to one opening, in order (a row's `when` must allow the opening's value)."""
    if not hasattr(layout, "rows"):
        with open(LAYOUT, encoding="utf-8") as f:
            layout.rows = json.load(f)["rows"]
    op = options(opening)
    return [row for row in layout.rows if all(op[k] in values for k, values in row.get("when", {}).items())]


# Light is shared, never tuned per room: S01's presets.DAY / EVENING / NIGHT and _day() sun and tint, the HDRI
# residential_garden at 200 deg as an infinite world environment (no projected backdrop), sky portals on S06's own windows.
# The exposure is metered per camera (agent_view auto exposure) from the base e of the time of day (S01's auto-exposure limits).
SKY_TINT = dict(day=(0.92, 0.96, 1.05), evening=(0.45, 0.60, 1.0), night=(0.30, 0.42, 1.0))


def _preset(time):
    from robocare.render import presets

    return dict(day=presets.DAY, evening=presets.EVENING, night=presets.NIGHT)[time]


LIGHT_EXPOSURE = 1.5  # S01 day base e (presets.DAY["exposure"])


def daylight(look, time):
    from robocare.render import presets

    k = _preset(time)
    look["hdri"] = os.path.join(presets.HDRI_DIR, "residential_garden.exr")
    look["hdri_rot"], look["hdri_strength"], look["hdri_tint"], look["hdri_view"] = 200.0, k["sky"], SKY_TINT[time], 1.0
    look["hdri_hsv"] = (0.47, 0.85, 1.0)
    look["exposure"] = k["exposure"]
    look["thin_glass"] = True  # panes and screens pass diffuse and shadow light
    look["ae_limits"] = k["ae"]
    if time == "day":
        look["sun"] = dict(dir=(-0.33, 0.86, -0.43), strength=k["sun"], color=(1.0, 0.90, 0.76), angle=1.2)
    for wid, w in GEOM["windows"].items():
        (a, b), (z0, z1) = w["span"], w["z"]
        c, zc, size = (a + b) / 2, (z0 + z1) / 2, (b - a, z1 - z0)
        t = WALLS[w["wall"]] + 0.01  # the portal covers the hole at the wall's outer face (outside the window frame)
        if w["wall"] == "south":
            pos, d = (c, -t, zc), (0.0, 1.0, 0.0)
        elif w["wall"] == "north":
            pos, d = (c, D + t, zc), (0.0, -1.0, 0.0)
        elif w["wall"] == "east":
            pos, d = (W + t, c, zc), (-1.0, 0.0, 0.0)
        else:
            pos, d = (-t, c, zc), (1.0, 0.0, 0.0)
        look["lights"].append(
            dict(name=f"sky_portal_{wid}", type="AREA", portal=True, pos=pos, dir=d, size=size, power=1.0)
        )
    return look


def host_poses(rows):
    """{row name: (x, y, z, yaw deg)} of every object and device row: the hosts anchored rows are placed on."""
    out = {}
    for r in rows:
        if "object" in r and "xy" in r and not r.get("on"):
            out[r.get("name") or r["object"]] = (r["xy"][0], r["xy"][1], r.get("z", 0.0), r.get("yaw", 0.0))
        elif r.get("step") == "device":
            out[r["name"]] = (r["pos"][0], r["pos"][1], r["pos"][2], r.get("yaw", 0.0))
    return out


def anchor(rows, hosts=None):
    """Rows placed on a host (fill moves with its host): a row with on=dict(host, at=[u, v], tier, yaw) gets its room
    xy / z / yaw from the host's pose: xy = host xy + R(host yaw) (u, v), z = host z + tier, yaw = host yaw + yaw. Hosts may be
    anchored themselves (resolved in order). hosts: extra host poses (a task set-up's rows on the layout's furniture)."""
    import math

    poses = dict(hosts or {})
    poses.update(host_poses(rows))
    out = []
    for r in rows:
        a = r.get("on")
        if a:
            hx, hy, hz, hyaw = poses[a["host"]]
            c, s_ = math.cos(math.radians(hyaw)), math.sin(math.radians(hyaw))
            u, v = a["at"]
            r = dict(
                r,
                xy=[round(hx + c * u - s_ * v, 4), round(hy + s_ * u + c * v, 4)],
                z=round(hz + a["tier"], 4),
                yaw=round(hyaw + a.get("yaw", 0.0), 3),
            )
            poses[r.get("name") or r["object"]] = (r["xy"][0], r["xy"][1], r["z"], r["yaw"])
        out.append(r)
    return out


SOFTFIX = os.path.join(DATA, "soft.json")


def attached_instances():
    """Rows that are static children of their support (data/soft.json): no free body of their own."""
    if not os.path.exists(SOFTFIX):
        return set()
    return {r["instance"] for r in json.load(open(SOFTFIX))["rows"]}


def attach_static(world, rows=None, enabled=True):
    """Soft goods in storage and decor become static children of their support (folded and
    stacked clothes, towels and blankets are fixed decor on the furniture that carries them, moving with a drawer or a carried
    basket; no task touches them). Each row of data/soft.json moves the item's body under its support body at the settled pose in
    the support's frame and removes its free joint; names are kept (contact exclusions and self-collision rows still name them).
    A row whose body or support is not in this opening's world is skipped."""
    import xml.etree.ElementTree as ET

    if rows is None:
        if not os.path.exists(SOFTFIX) or not enabled:  # opening softfix=off: the room before (comparisons)
            return world, 0
        rows = json.load(open(SOFTFIX))["rows"]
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
        body, sup = byname.get(r["body"]), byname.get(r["support"])
        if body is None or sup is None:
            continue
        for ch in list(body):
            if ch.tag == "freejoint" or (ch.tag == "joint" and ch.get("type") == "free"):
                body.remove(ch)
        for k in ("euler", "axisangle", "xyaxes", "zaxis"):
            body.attrib.pop(k, None)
        hard = materials.CONTACT["hard"]  # static decor cloth: the hard contact class (the soft fabric tier let drops
        for g in body.findall("geom"):  # through); from the class table, so it follows the 4 ms default
            for k in ("solref", "solimp"):
                g.set(k, str(hard[k]))
        if r.get("collide") is False:  # thin cloth laid in a drawer: decor only, things rest on the drawer floor
            for g in body.iter("geom"):
                g.set("contype", "0")
                g.set("conaffinity", "0")
        body.set("pos", " ".join(f"{v:.6f}" for v in r["pos"]))
        body.set("quat", " ".join(f"{v:.7f}" for v in r["quat"]))
        parent[body].remove(body)
        sup.append(body)
        parent[body] = sup
        moved += 1
    out = "".join(ET.tostring(ch, encoding="unicode") for ch in root)
    return out, moved


@table_rules.room_build("s06")
def build(extra_rows=(), states=None, **opening):
    """The room of one opening: fragments for the model compiler and the look for the renderer. extra_rows: a task set-up's own
    rows (setups.py: the things it puts in the room); states: {device: state} over the opening's (e.g. the crib side lowered)."""
    op = options(opening)
    for k, v in op.items():
        if k not in OPTIONS or v not in OPTIONS[k]:
            raise ValueError(f"S06 opening option {k}={v!r}; allowed: {OPTIONS.get(k)}")
    S = Scene(op)
    from benchmark.objects.nursery import common

    common.COLUMNS = op["columns"] == "on"
    base = list(layout(**op))
    S.light_rows = {r["light"]: r for r in base if "light" in r}
    for row in base + anchor(list(extra_rows), host_poses(base)):
        S.add(row)
    for name, st in (states or {}).items():
        S.devices[name]["state"] = dict(S.devices[name]["state"] or {}, **st)
    spares = [key + "_body" for key, obj in S.used.items() if obj.name == "bottle_spare"]
    for spec in S.bindings:
        if spec["type"] == "S06BottleWarmer" and spares:
            spec["bind"]["dry"] = spares
    S.world, S.attached = attach_static(S.world, enabled=op["softfix"] == "on")
    look = daylight(
        dict(lights=S.lights, ambient=0.0, assets=S.looks, exposure=0.8, textures=S.textures, targets=dict(S.targets)),
        op["time"],
    )
    return dict(
        assets=S.mesh,
        world=S.world,
        look=look,
        contact=S.contact,
        equality=S.equality,
        actuator=S.actuator,
        qinit=S.qinit,
        used=S.used,
        info=S.info,
        cameras=S.cameras,
        bindings=S.bindings,
        frames=S.frames,
        devices=S.devices,
        scene=S,
        task_states=sorted(states or {}),
    )


def apply_device_states(model, data, scene, only=None):
    """Write the opening state of each mechanism prototype (crib side up and base height, ...) after compiling. only: these devices
    alone, and not the qinit table (a task set-up's states, written again over the settled room poses, which were settled in the base
    opening: the crib side lowered for clear-sleeping-crib, not the base room's raised side)."""
    import math

    import mujoco

    from benchmark.objects import nursery as devices

    for jn, val in (scene.get("qinit") or {}).items() if only is None else ():
        j = model.joint(jn).id
        data.qpos[model.jnt_qposadr[j]] = (
            math.radians(val) if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE) else val
        )
    if scene.get("qinit") and only is None:
        mujoco.mj_forward(model, data)
    for name, d in scene["devices"].items():
        if only is not None and name not in only:
            continue
        mod = getattr(devices, d["kind"])
        if hasattr(mod, "set_state") and d["state"] is not None:
            mod.set_state(model, data, name, **d["state"])
