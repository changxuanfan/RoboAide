"""The S04 enclosure in single-room mode, built from the room's shell request (data/shell.json) and benchmark/home/data/home.json
(a stand-in for the home shell generator, benchmark/home/shell, when the room is built alone).

Walls, floor and ceiling carry kit-a materials by id (assets/library/materials/<id>, textures mapped in world space like the home
shell does), so the finishes here are the ones the home shell will build from the same request:
  - walls: each wall is split into cells on its openings, niches and finish panels; a cell takes the panel's finish when its centre
    lies in a panel, the wall's finish otherwise (a hidden corner cell takes the wall's finish);
  - west (exterior) wall 0.30 m with the window hole (win_s04_w) through it and the shower niche in its inner 0.10 m layer;
  - east wall with S04's door opening (door_s01_s04); the hinged door and the window are kit fixtures placed by layout rows;
  - floor: fine terrazzo, level everywhere, with the linear drain's slot left open (shell.json floor_details drain_slot);
  - ceiling at 2.40 with the vanity's light slot (shell.json ceiling.slots);
  - S01 beyond the hinged door as plain context (floor, far wall) for the views through the door: build_context, its own layout step
    (shell_context, room_only), never in the home build.

Collision: the visual cells are render-only (contype 0); every cell has a collision twin in group 3. The floor's collision boxes keep
the legacy names (floor, floor_west, floor_slot_south, floor_slot_north) that the adapter treats as floor.
"""

import json
import os

from robocare import paths
from robocare.physics import materials

SPEC = paths.room_data("s04", "shell.json")
HOME = paths.room_data("home", "home.json")
ROOM = "s04"
T_WEST, T = 0.30, 0.20  # exterior west wall, the other walls
NORTH_TILE = 0.006  # S01's 6 mm tile layer on the wall it shares with the bath (room_shell room_a1_2, face at local
# y 2.994): room mode builds the same face so wall-mounted items clear it in both modes
FLOOR_T, CEIL_T = 0.10, 0.10


def _fr(name):
    """Friction triple of a named material (src/robocare/physics/materials.py), no literals."""
    M = materials.MATERIALS[name]
    return f"{M['mu']} {M['tors']} {M['roll']}"


FLOOR_FRICTION = _fr("tile_antislip")  # bathroom terrazzo, anti-slip R10/R11
WALL_FRICTION = {"tile": _fr("ceramic"), "": _fr("painted_wall")}  # glazed tile 0.3, paint 0.5


def _wall_fr(finish):
    return WALL_FRICTION["tile"] if (finish or "").startswith("tile") else WALL_FRICTION[""]


# fallback colours for MuJoCo's own renderer (the look binds the kit textures)
RGBA = {
    "decor_s04_slab_travertine": "0.86 0.80 0.70 1",
    "decor_s04_floor_limestone": "0.85 0.82 0.76 1",
    "decor_s04_marble_bm": "0.92 0.91 0.89 1",
    "glass_clear": "0.86 0.95 0.91 0.25",
    "bronze_brushed": "0.60 0.47 0.32 1",
    "tile_greige_60x120": "0.84 0.81 0.76 1",
    "tile_porcelain_60x120": "0.80 0.78 0.74 1",
    "tile_celadon": "0.62 0.72 0.64 1",
    "terrazzo_fine": "0.82 0.80 0.76 1",
    "paint_white": "0.94 0.94 0.92 1",
    "oak_plank": "0.66 0.52 0.38 1",
    "paint_warm_white": "0.92 0.90 0.85 1",
    "paint_mint": "0.74 0.84 0.78 1",
}


def spec():
    with open(SPEC, encoding="utf-8") as f:
        return json.load(f)


def home_items():
    """(window, door) of S04 from home.json in the room's local frame: dict(y=(a, b), sill, head) / dict(y=(a, b), head)."""
    with open(HOME, encoding="utf-8") as f:
        home = json.load(f)
    ox, oy = home["rooms"][ROOM]["origin"]
    win = next(w for w in home["windows"] if w["room"] == ROOM)
    door = next(o for o in home["openings"] if ROOM in o.get("between", []))
    return (
        dict(
            y=(win["span"][0] - oy, win["span"][1] - oy),
            pier=win["pier_m"],
            sill=float(win["sill_m"]),
            head=float(win["head_m"]),
        ),
        dict(y=(door["span"][0] - oy, door["span"][1] - oy), head=2.10),
    )


class _G:
    def __init__(self):
        self.vis, self.col, self.mats, self.n = [], [], set(), 0

    def name(self, tag):
        self.n += 1
        return f"shell_{tag}_{self.n}"

    def box(self, tag, lo, hi, finish, collide=True, cname=None, friction=None):
        c = [(a + b) / 2 for a, b in zip(lo, hi)]
        s = [max(abs(b - a) / 2, 1e-4) for a, b in zip(lo, hi)]
        p = f'pos="{c[0]:.5f} {c[1]:.5f} {c[2]:.5f}" size="{s[0]:.5f} {s[1]:.5f} {s[2]:.5f}"'
        if finish:
            self.mats.add(finish)
            self.vis.append(
                f'<geom name="{self.name(tag)}" type="box" {p} group="0" material="shell_{finish}" contype="0" conaffinity="0"/>'
            )
        if collide:
            fr = f' friction="{friction or _wall_fr(finish)}"'
            self.col.append(f'<geom name="{cname or self.name(tag + "_c")}" type="box" {p} group="3"{fr}/>')


def _cells(u, z, cuts_u, cuts_z, holes):
    us = sorted({u[0], u[1], *[v for v in cuts_u if u[0] < v < u[1]]})
    zs = sorted({z[0], z[1], *[v for v in cuts_z if z[0] < v < z[1]]})
    for i in range(len(us) - 1):
        for k in range(len(zs) - 1):
            cu, cz = (us[i] + us[i + 1]) / 2, (zs[k] + zs[k + 1]) / 2
            if any(h[0][0] <= cu <= h[0][1] and h[1][0] <= cz <= h[1][1] for h in holes):
                continue
            yield (us[i], us[i + 1]), (zs[k], zs[k + 1]), (cu, cz)


def _wall(G, side, axis, fixed, u, H, holes, wall):
    """One wall layer: axis = the wall's normal axis ('x' or 'y'), fixed = its extent along that axis, u = along the wall."""
    panels = [(p["from"], p["to"], p["z"][0], p["z"][1], p["finish"]) for p in wall.get("panels", [])]
    cuts_u = [v for h in holes for v in h[0]] + [v for p in panels for v in p[:2]]
    cuts_z = [v for h in holes for v in h[1]] + [v for p in panels for v in p[2:4]]
    for (u0, u1), (z0, z1), (cu, cz) in _cells(u, (0.0, H), cuts_u, cuts_z, holes):
        fin = next((p[4] for p in panels if p[0] <= cu <= p[1] and p[2] <= cz <= p[3]), wall["finish"])
        if axis == "x":
            G.box(f"wall_{side}", (fixed[0], u0, z0), (fixed[1], u1, z1), fin)
        else:
            G.box(f"wall_{side}", (u0, fixed[0], z0), (u1, fixed[1], z1), fin)


def build(W=3.5, D=3.0):
    """(world xml, asset xml, finishes used) of the interim enclosure."""
    S = spec()
    H = float(S["ceiling"]["height_m"])
    win, door = home_items()
    walls = S["walls"]
    G = _G()
    wh = (win["y"], (win["sill"], win["head"]))
    niches = [n for n in S.get("niches", []) if n.get("wall") == "west" and "from" in n]
    nh = [((n["from"], n["to"]), tuple(n["z"])) for n in niches]
    depth = max([n["depth_m"] for n in niches] or [0.10])
    # west: outer layer with the window hole, inner layer (niche depth) with the window and the niches
    _wall(G, "west", "x", (-T_WEST, -depth), (-T, D + T), H, [wh], walls["west"])
    _wall(G, "west", "x", (-depth, 0.0), (-T, D + T), H, [wh] + nh, walls["west"])
    _wall(G, "north", "y", (D - NORTH_TILE, D + T), (-T_WEST, W + T), H, [], walls["north"])
    # south: recessed mirror cabinet (shell.json niches on the south wall): a back layer and a front layer (recess depth) cut
    sn = [n for n in S.get("niches", []) if n.get("wall") == "south" and "from" in n]
    if sn:
        sd = max(n["depth_m"] for n in sn)
        _wall(G, "south", "y", (-T, -sd), (-T_WEST, W + T), H, [], walls["south"])
        _wall(
            G,
            "south",
            "y",
            (-sd, 0.0),
            (-T_WEST, W + T),
            H,
            [((n["from"], n["to"]), tuple(n["z"])) for n in sn],
            walls["south"],
        )
    else:
        _wall(G, "south", "y", (-T, 0.0), (-T_WEST, W + T), H, [], walls["south"])
    _wall(G, "east", "x", (W, W + T), (-T, D + T), H, [(door["y"], (0.0, door["head"]))], walls["east"])
    # furring walls (the WC's full-height concealed-cistern wall with its lit niche): a front layer cut by the niche, a back layer
    for fw in S.get("furring", []):
        (fx0, fy0), (fx1, fy1) = fw["box"]
        z0, z1 = fw["z"]
        n = fw.get("niche")
        if n:
            nd = n["depth_m"]
            for (u0, u1), (c0, c1), _ in _cells((fx0, fx1), (z0, z1), n["x"], n["z"], [(tuple(n["x"]), tuple(n["z"]))]):
                G.box("furring", (u0, fy1 - nd, c0), (u1, fy1, c1), fw["finish"])
            G.box("furring", (fx0, fy0, z0), (fx1, fy1 - nd, z1), n.get("finish", fw["finish"]))
        else:
            G.box("furring", (fx0, fy0, z0), (fx1, fy1, z1), fw["finish"])
    # The structural opening stays unchanged. Both casements have separate
    # sills and jambs either side of the central, full-depth tiled pier.
    wy = sum(win["y"]) / 2
    half_pier = win["pier"] / 2
    for fg in S["fixed_glass"]:
        gx0, gx1 = fg["x"]
        gy, ht = fg["y"], fg["thickness_m"] / 2
        gz0, gz1 = fg["z"]
        ch = fg["channel"]
        chh, chw = ch["height_m"], ch["width_m"] / 2
        wall = gx0 + ch["wall_depth_m"]
        if abs(gy - wy) + ch["clamp_width_m"] / 2 >= half_pier:
            raise ValueError("Shower screen must be mounted on the window pier")
        G.box("glass", (wall, gy - ht, gz0 + chh), (gx1, gy + ht, gz1 - chh), fg["finish"], friction=_fr("glass"))
        G.box(
            "window_pier",
            (-T_WEST, wy - half_pier, win["sill"]),
            (0, wy + half_pier, win["head"]),
            walls["west"]["finish"],
        )
        # The tiled infill below both stone stools shares the pier mesh.
        for side, (a, b) in enumerate(((win["y"][0], wy - half_pier), (wy + half_pier, win["y"][1]))):
            G.box(
                "upstand",
                (-T_WEST, a, win["sill"]),
                (0.0, b, win["sill"] + 0.115),
                None,
                cname=f"shell_window_pier_base_{side}",
                friction=_wall_fr(walls["west"]["finish"]),
            )
        G.box(
            "fg_wall", (gx0, gy - chw, gz0 + chh), (wall, gy + chw, gz1 - chh), ch["finish"], friction=_fr("stainless")
        )
        for z0, z1 in ((gz0, gz0 + chh), (gz1 - chh, gz1)):
            G.box(
                "fg_channel", (gx0, gy - chw, z0), (gx1 + 0.005, gy + chw, z1), ch["finish"], friction=_fr("stainless")
            )
        # The six jaws are part of the wall channel mesh in Lumen. Each
        # contact box ends at the glass face, leaving the pane continuous.
        h, w = ch["clamp_height_m"] / 2, ch["clamp_width_m"] / 2
        for i, z in enumerate(ch["clamp_centres_m"]):
            for side, (y0, y1) in enumerate(((gy - w, gy - ht), (gy + ht, gy + w))):
                G.box(
                    "fg_clip",
                    (wall, y0, z - h),
                    (wall + ch["clamp_length_m"], y1, z + h),
                    None,
                    cname=f"shell_fg_clip_{i}_{side}",
                    friction=_fr("stainless"),
                )
    # floor: terrazzo, level, the drain slot open (visual cells around the slot; collision boxes with the legacy names)
    slot = next(d for d in S["floor_details"] if d["kind"] == "drain_slot")
    sx, sy, half_l, half_w = slot["at"][0], slot["at"][1], slot["length_m"] / 2, slot["width_m"] / 2
    x0, x1, y0, y1 = sx - half_w, sx + half_w, sy - half_l, sy + half_l
    fl = S["floor"]
    for (a, b), (c, d) in (
        ((-T_WEST, x0), (-T, D + T)),
        ((x1, W + T), (-T, D + T)),
        ((x0, x1), (-T, y0)),
        ((x0, x1), (y1, D + T)),
    ):
        G.box("floor", (a, c, -FLOOR_T), (b, d, 0.0), fl, collide=False)
    G.box("floor", (x1, -2.0, -FLOOR_T), (6.4, 5.0, 0.0), None, cname="floor", friction=FLOOR_FRICTION)
    G.box("floor", (-T_WEST - 0.2, -2.0, -FLOOR_T), (x0, 5.0, 0.0), None, cname="floor_west", friction=FLOOR_FRICTION)
    G.box("floor", (x0, -2.0, -FLOOR_T), (x1, y0, 0.0), None, cname="floor_slot_south", friction=FLOOR_FRICTION)
    G.box("floor", (x0, y1, -FLOOR_T), (x1, 5.0, 0.0), None, cname="floor_slot_north", friction=FLOOR_FRICTION)
    # ceiling with its light slots (recess back 'depth_m' above the ceiling plane)
    ce = S["ceiling"]
    slots = [((s["x"][0], s["x"][1]), (s["y"][0], s["y"][1]), s["depth_m"]) for s in ce.get("slots", [])]
    xs = sorted({-T_WEST, W + T, *[v for s in slots for v in s[0]]})
    ys = sorted({-T, D + T, *[v for s in slots for v in s[1]]})
    for i in range(len(xs) - 1):
        for k in range(len(ys) - 1):
            cx, cy = (xs[i] + xs[i + 1]) / 2, (ys[k] + ys[k + 1]) / 2
            if any(s[0][0] <= cx <= s[0][1] and s[1][0] <= cy <= s[1][1] for s in slots):
                continue
            G.box("ceiling", (xs[i], ys[k], H), (xs[i + 1], ys[k + 1], H + CEIL_T), ce["finish"], collide=False)
    for sx_, sy_, dz in slots:
        G.box("ceiling_slot", (sx_[0], sy_[0], H + dz), (sx_[1], sy_[1], H + CEIL_T), ce["finish"], collide=False)
    G.box("ceiling", (-T_WEST, -T, H), (W + T, D + T, H + CEIL_T), None)
    floor_names = {"floor", "floor_west", "floor_slot_south", "floor_slot_north"}
    world_floor = "".join(c for c in G.col if any(f'name="{n}"' in c for n in floor_names))
    rest = "".join(c for c in G.col if not any(f'name="{n}"' in c for n in floor_names))
    world = world_floor + '<body name="room_shell">' + "".join(G.vis) + rest + "</body>"
    assets = "".join(f'<material name="shell_{m}" rgba="{RGBA.get(m, "0.85 0.85 0.85 1")}"/>' for m in sorted(G.mats))
    return world, assets, sorted(G.mats)


def build_context(W=3.5, have=()):
    """Finish the bedroom alcove beyond the bath. The bath slab already extends underneath it."""
    G = _G()
    # Continue the bath roof over this alcove. A higher bedroom ceiling
    # would leave a daylight gap above the short shared wall.
    height = float(spec()["ceiling"]["height_m"])
    G.box("ctx_floor", (W + T, 0.0, -FLOOR_T), (W + 2.4, 3.0, 0.0), "oak_plank", collide=False)
    G.box("ctx_wall", (W + 2.4, 0, -0.02), (W + 2.6, 3.0, height + CEIL_T), "paint_warm_white")
    G.box("ctx_wainscot", (W + 2.39, 0, 0.0), (W + 2.4, 3.0, 0.9), "paint_mint")
    G.box("ctx_ceiling", (W + T, -0.05, height), (W + 2.5, 3.05, height + CEIL_T), "paint_white")
    for y in (-0.1, 3.0):
        G.box("ctx_wall", (W + T, y, -0.02), (W + 2.6, y + 0.1, height + CEIL_T), "paint_warm_white")
    world = '<body name="room_context">' + "".join(G.vis + G.col) + "</body>"
    assets = "".join(
        f'<material name="shell_{m}" rgba="{RGBA.get(m, "0.85 0.85 0.85 1")}"/>'
        for m in sorted(G.mats)
        if m not in set(have)
    )
    return world, assets, sorted(G.mats)


def textures(finishes):
    """look["textures"] entries for the shell's materials (kit-a look_textures, world-space mapping as in the home shell)."""
    root = os.path.join(paths.LIBRARY, "materials")
    base = os.path.dirname(paths.LIBRARY)
    out = {}
    for mid in finishes:
        if mid.startswith("glass"):
            # clear glass gets no image texture: the renderer's procedural clear glass (transmission 1, IOR 1.45, roughness 0.02,
            # tinted by the material colour, low-iron green) and the review's thin-glass pass apply; with the kit's diffuse maps the
            # fixed pane renders as an opaque white stripe
            continue
        with open(os.path.join(root, mid, "material.json"), encoding="utf-8") as f:
            t = dict(json.load(f)["look_textures"])
        for k in ("diff", "rough", "nor"):
            if k in t and not os.path.isabs(t[k]):
                t[k] = os.path.join(base, t[k])
        t["space"] = "world"
        out["shell_" + mid] = t
    return out
