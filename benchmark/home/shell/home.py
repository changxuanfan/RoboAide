"""Home mode of the shell (docs/home-mode.md): the whole apartment's enclosure once, in the home frame, around S01 as it is published.

    from benchmark.home import shell
    out = shell.build("home")         # {"rows", "look", "meta", "runs", "plan"}

What it builds (home.json is the only source of geometry):
- walls of every built room (s02, s03 living + foyer, s05, s06) once, on one plan grid (homeplan.Plan): exterior 0.3 m, partitions 0.2 m,
  every opening and window cut to its span (the rough opening), finishes per face from the rooms' shell.json (public walls default to
  paint_warm_white, the façade to the kit's warm render), panels (the S02 mural_inkwash wall, splash bands) as proud finish layers;
- the fixed rooms (S01 and its S04 bath, one published room_shell) are placed by S01 itself, unchanged: the shell only skins their outer
  faces (living room, kitchen, façade), fills above their walls to the structural slab, and lays the threshold outside S01's door;
- floors (shell.json floor, zones), ceilings at each room's height with S02's bulkhead, the structural slab, flush thresholds;
- kit fixtures (kit.json openings) in every opening that has one; S01's door, slider and window are S01's own;
- skirting (published kit runs where a room has them, otherwise 80 x 12 mm oak pieces), switches, sockets and wall devices per room
  (instances named "<room>/shell_<id>", the room's prefix in home mode);
- the building: plinth, the façade in the kit's warm render, a white fascia at the slab and a stone coping (single storey: the
  design rule allows no stand-in masses; `upper=True` keeps the earlier two storeys for comparison only), the balcony with its
  canopy and the covered porch;
- near field (real 3D only): a round lawn of LAWN_R, stone paving, the porch path, rows of low shrubs (published
  Poly Haven plants, below every sill), no planted courtyard south-west of S01/S04, garden trees more than 2 m from every window;
  beyond the lawn the HDRI photo is the view (its ground continues the lawn at about the same viewing height).
"""
import json
import math
import os

from benchmark.common import load_home
from roboaide import paths

from . import fixtures as FX
from . import geometry, homeplan, plan2d
from .look import environment, fragment

WALL_TOP = 2.82            # top of every shell wall: the public ceiling (2.70) + its slab (0.12); the structural slab sits on it
SLAB_TOP = 3.00            # structural slab 2.82..3.00 (the upper storey's floor)
STOREY = 2.90              # floor-to-floor height of the building
UPPER = 2                  # storeys above the apartment (garden-style compound: 3-storey blocks)
FACADE = "render_stucco_warm"
PUBLIC_WALL = "paint_warm_white"
REVEAL = "paint_warm_white"
WALL_FALLBACK = "paint_warm_white"
FIXED_SKIN_TOP = WALL_TOP
PLAN_CUT = None            # plan renders (home_plan_top): every wall, skin, panel and fill capped at this height, so the plan
                           # camera above sees clean cut tops (white wall cores, a thin rim of each room's finish) instead of wall interiors


def _cap(z1):
    return min(z1, PLAN_CUT) if PLAN_CUT else z1
CONTEXT_OPENINGS = {"door_s01", "slider_s01_s04", "win_s01_s"}      # S01's own fixtures, placed by S01's layout

geometry.RGBA.update({"ext_render_warm": (0.80, 0.77, 0.72), "upper_window": (0.10, 0.11, 0.12), "band_white": (0.90, 0.89, 0.86),
                "roof_cap": (0.35, 0.35, 0.34), "neighbour_render": (0.82, 0.80, 0.76), "neighbour_window": (0.20, 0.22, 0.24),
                "bark": (0.30, 0.24, 0.18), "planter_render": (0.74, 0.72, 0.68), "gravel": (0.62, 0.60, 0.56),
                "paint_sage": (0.80, 0.84, 0.78), "wallpaper_s05_sage": (0.80, 0.84, 0.78), "wallpaper_s06_apricot": (0.93, 0.85, 0.78),
                "terrazzo_fine": (0.86, 0.84, 0.80), "oak_herringbone": (0.64, 0.49, 0.34), "mural_inkwash": (0.86, 0.85, 0.80),
                "travertine_honed": (0.86, 0.82, 0.74)})


def built_rooms(home):
    return [k for k, r in home["rooms"].items() if not r.get("fixed") and not r.get("exterior")]


# ------------------------------------------------------------------------------------------------------------ finishes from shell.json
def wall_finish(spec, room, zone, side):
    """The finish a room asks for on one of its walls (shell.json walls: {side: {...}} or {zone: {side: {...}}})."""
    walls = (spec or {}).get("walls", {})
    w = walls.get(side)
    if not isinstance(w, dict) or "finish" not in w:
        w = (walls.get(zone) or {}).get(side) if isinstance(walls.get(zone), dict) else None
    if isinstance(w, dict) and w.get("finish"):
        return w["finish"]
    return PUBLIC_WALL


def floor_spec(spec):
    f = (spec or {}).get("floor")
    if isinstance(f, str):
        return f, []
    if isinstance(f, dict):
        return f.get("default", "oak_plank"), f.get("zones", [])
    return "oak_plank", []


def panels_of(spec):
    """Partial finishes on a room's walls in one form: [dict(side, a, b, z0, z1, finish)] in the room's local frame (a, b along the wall).
    Accepts home-layout.md (`panels`: wall, at, width, z0, z1), S02's (panels: wall, from_x, to_x, z; walls.<side>.splash) and S04's
    (walls.<side>.panels: from, to, z)."""
    out = []
    for p in (spec or {}).get("panels", []) or []:
        side = p.get("wall")
        if "at" in p:
            a, b = p["at"], p["at"] + p.get("width", 0.0)
        else:
            a, b = p.get("from_x", p.get("from", p.get("from_y"))), p.get("to_x", p.get("to", p.get("to_y")))
        z0, z1 = (p["z"] if "z" in p else (p.get("z0", 0.0), p.get("z1", 2.7)))
        out.append(dict(side=side, a=float(a), b=float(b), z0=float(z0), z1=float(z1), finish=p["finish"]))
    for side, w in ((spec or {}).get("walls") or {}).items():
        if not isinstance(w, dict):
            continue
        for key in ("splash",):
            p = w.get(key)
            if isinstance(p, dict) and p.get("finish"):
                out.append(dict(side=side, a=float(p.get("from_x", p.get("from", 0))), b=float(p.get("to_x", p.get("to", 0))),
                                z0=float(p["z"][0]), z1=float(p["z"][1]), finish=p["finish"]))
        for p in w.get("panels") or []:
            out.append(dict(side=side, a=float(p.get("from", p.get("from_x", 0))), b=float(p.get("to", p.get("to_x", 0))),
                            z0=float(p["z"][0]), z1=float(p["z"][1]), finish=p["finish"]))
    return out


# ------------------------------------------------------------------------------------------------------------------------------ build
def build_home(materials=None, hdri=None, specs=None, near_field=True, upper=False, ceilings=True, ground=None, plan_cut=None):
    from . import load_shell
    global PLAN_CUT
    PLAN_CUT = plan_cut
    if plan_cut:
        ceilings = False
    ground = dict(GROUND, **(ground or {}))
    home = load_home()
    kit = FX.load_kit()
    rooms = built_rooms(home)
    specs = specs or {r: load_shell(r) for r in home["rooms"] if not home["rooms"][r].get("exterior")}
    G = geometry.Geo(0.0, 0.0, prefix="shell")
    allb = plan2d.boxes(home)
    runs_by = {r: plan2d.runs(home, r) for r in rooms}
    notes, pending, blocked = [], [], []
    # ---- fixtures: one per opening (the first room that sees it places it); S01's own stay S01's
    fixtures, seen = [], set()
    for r in rooms:
        for f in FX.place(home, r, runs_by[r], kit):
            oid = f["opening"]
            if oid in seen or oid in CONTEXT_OPENINGS:
                continue
            seen.add(oid)
            meta = FX._obj(f["object"]) or {}
            ro = ((meta.get("opening") or {}).get("rough_opening_m"))
            span = f["hole"].b - f["hole"].a
            if ro and abs(float(ro[0]) - span) > 0.015:
                pending.append(dict(opening=oid, fixture=f["object"], reason=f"fixture rough width {ro[0]} m != span {round(span, 3)} m",
                                    by="kit-b (republish for the span)"))
                continue
            fixtures.append(f)
    fx = {f["opening"]: f for f in fixtures}
    for f in fixtures:                               # a fixture lower than home.json's head: the wall closes down to its rough height
        h = f["hole"]
        if f["rough_h"] and h.sill == 0 and f["rough_h"] < h.head - 1e-6:
            notes.append(dict(opening=h.id, head_home_m=h.head, fixture=f["object"], fixture_rough_h_m=f["rough_h"],
                              note="wall closed down to the fixture's rough height (home.json head and the kit fixture disagree)"))
            for rr in runs_by.values():
                for run in rr:
                    for hh in run.holes:
                        if hh.id == h.id:
                            hh.head = f["rough_h"]
    # openings with a kit fixture named in kit.json that the shell did not place, and openings blocked by the fixed rooms
    for o in home["windows"] + home["openings"]:
        if o["id"] in fx or o["id"] in CONTEXT_OPENINGS or any(p["opening"] == o["id"] for p in pending):
            continue
        room_of = o.get("room") or next((b for b in o.get("between", []) if b in rooms), None)
        if o["id"] == "win_s04_w" and _home_shell_variant() and o["id"] in kit.get("openings", {}):
            f = _fixed_window(o, kit["openings"][o["id"]])
            if f:
                fixtures.append(f)
                fx[o["id"]] = f
                continue
        if home["rooms"].get(room_of or "", {}).get("fixed"):
            blocked.append(dict(opening=o["id"], reason="in the wall of S01's published room_shell (S01 and the S04 bath enclosure), which is "
                                                       "solid there; S01 is placed unchanged, so the shell cannot cut it"))
        elif o["id"] in kit.get("openings", {}):
            pending.append(dict(opening=o["id"], fixture=kit["openings"][o["id"]], reason="fixture not in the pack", by="kit-b"))
        else:
            pending.append(dict(opening=o["id"], fixture=None, reason="no fixture in kit.json", by="kit-b"))
    all_runs = [run for r in rooms for run in runs_by[r]]
    P = homeplan.Plan(home, all_runs, allb, -geometry.FLOOR_T, WALL_TOP)
    # ---- walls
    nwall = _walls(G, P, home, specs)
    _fixed_skins(G, P, home, specs, cut_bath_window=_home_shell_variant())
    # ---- panels (proud finish layers on the room faces)
    for r in rooms:
        _panels(G, home, r, specs.get(r), runs_by[r])
    # ---- thresholds: every floor-level opening of the built rooms, through the wall depth, flush under fixtures; S01's door on the
    # living-room side of S01's own door sill
    done = set()
    for run in all_runs:
        for h in run.holes:
            if h.sill == 0 and h.id not in done and h.id not in CONTEXT_OPENINGS:
                done.add(h.id)
                geometry.threshold(G, run, h, flush=h.id in fx)
    _s01_threshold(G, home)
    # ---- floors and ceilings
    for r in rooms:
        R = home["rooms"][r]
        ox, oy = R["origin"]
        default, zones = floor_spec(specs.get(r))
        zl = [((z["box"][0][0] + ox, z["box"][0][1] + oy), (z["box"][1][0] + ox, z["box"][1][1] + oy), z["material"]) for z in zones]
        ceil_fin = ((specs.get(r) or {}).get("ceiling") or {}).get("finish", "paint_white")
        for b in [b for b in allb if b.room == r]:
            geometry.floor(G, b.lo, b.hi, default, zl, tag=f"floor_{r}")
            if ceilings:
                geometry.ceiling(G, b.lo, b.hi, R.get("ceiling_m") or 2.7, ceil_fin, tag=f"ceiling_{r}")
                G.box(f"ceilfill_{r}", (b.lo[0], b.lo[1], (R.get("ceiling_m") or 2.7) + geometry.CEIL_T), (b.hi[0], b.hi[1], WALL_TOP), collide=False,
                      finish="paint_white")
        bh = ((specs.get(r) or {}).get("ceiling") or {}).get("bulkhead")
        if bh and ceilings:
            (x0, y0, z0), (x1, y1, z1) = bh["box"]
            G.box(f"bulkhead_{r}", (x0 + ox, y0 + oy, z0), (x1 + ox, y1 + oy, z1), finish=ceil_fin)
    # ---- the ground outside, collision only, everywhere (S01's infinite floor plane is a box over S01's room in home mode): a body
    # that falls or is thrown out of the building lands on the garden and goes to sleep instead of falling for ever
    geometry.ground_catch(G)
    # ---- the structural slab over the whole footprint (walls, rooms, the fixed rooms)
    foot = _footprint(P, home, rooms, allb)
    for lo, hi in (foot if ceilings else []):
        G.box("slab", (lo[0], lo[1], WALL_TOP), (hi[0], hi[1], SLAB_TOP), finish="band_white", collide=False)
    # ---- exterior spaces of the ground floor, plinth, the building above, near field
    from . import _balcony
    _balcony(G, home, soffit=ceilings)
    _porch_home(G, home, roof=ceilings)
    _plinth(G, foot, home)
    if upper:
        _upper_storeys(G, P, home, foot)
    elif ceilings:                                     # the roof edge: a white fascia band on the slab's outer faces, a stone coping
        for lo, hi in foot:
            for side in SIDES:
                _band(G, P, lo, hi, side, WALL_TOP, SLAB_TOP + 0.05, foot)
        for lo, hi in foot:
            G.box("roof", (lo[0], lo[1], SLAB_TOP), (hi[0], hi[1], SLAB_TOP + 0.05), finish="stone_sill", collide=False)
    plants = _near_field(G, home, foot, ground) if near_field else []
    plant_rows, missing_plants = [], []
    for i, (obj, xy, z, yaw, h, r) in enumerate(plants):
        if PLAN_CUT:                                     # the plan view shows only the house: no exterior plants
            continue
        if os.path.isdir(paths.object_dir(obj)):
            plant_rows.append(dict(object=obj, name=f"shell_plant_{i}", xy=list(xy), z=z, yaw=yaw, raw=True, fixed=True, collide=False))
        else:
            missing_plants.append(obj)
    # ---- rows: fixtures, skirting, devices
    fixture_rows = [dict(object=f["object"], name="shell_" + f["opening"], xy=list(f["xy"]), z=f["z"], yaw=f["yaw"], raw=True, fixed=True)
                    for f in fixtures]
    skirt_rows, skirt_missing, skirt_meta = [], [], []
    from . import published_skirting
    for r in rooms:
        mine = [b for b in allb if b.room == r and not b.exterior]
        rfx = [f for f in fixtures if any(h.id == f["opening"] for run in runs_by[r] for h in run.holes)]
        for i, sk in enumerate(FX.skirting_runs(runs_by[r], mine, rfx)):
            if _skirting_hidden(sk, home):
                continue
            name = FX.skirting_name(sk["length"], sk["end_a"], sk["end_b"])
            skirt_meta.append(dict(room=r, name=name, length=sk["length"], ends=[sk["end_a"], sk["end_b"]],
                                   build=FX.skirting_build_name(sk["length"], sk["end_a"], sk["end_b"]).replace("s03_", "home_", 1)))
            if (name in published_skirting(r) or name in _home_skirting()) and os.path.exists(os.path.join(paths.object_dir(name), "object.json")):
                skirt_rows.append(dict(object=name, name=f"shell_skirting_{r}_{i}", xy=list(sk["start"]), z=0.0, yaw=FX.yaw_dir(sk["dir"]),
                                       raw=True, fixed=True))
            else:
                skirt_missing.append(f"{r}:{name}")
                geometry.skirting_piece(G, sk, "oak_oiled")
    dev_rows, wiring = [], {}
    for r in rooms:
        R = home["rooms"][r]
        try:
            rows, wr = FX.devices(specs.get(r) or {}, runs_by[r], tuple(R["origin"]))
        except KeyError as e:
            notes.append(dict(room=r, note=f"shell.json device not placed: {e}"))
            continue
        for row in rows:
            row = dict(row, name=f"{r}/{row['name']}", xy=[row["xy"][0] + R["origin"][0], row["xy"][1] + R["origin"][1]])
            dev_rows.append(row)
        wiring[r] = wr
    portals = _portals_home(P, home, all_runs)
    env = environment(home, hdri)
    look = fragment(G.mats, portals, offset=(0.0, 0.0), materials=materials, env=env)
    for fin, key in (("shell_lawn", "lawn_tint"), ("shell_paving_stone", "paving_tint"), ("shell_gravel", "gravel_tint")):
        if fin in look.get("textures", {}) and tuple(ground[key]) != (1.0, 1.0, 1.0):
            look["textures"][fin]["tint"] = list(ground[key])
    try:                                                   # S03's facade finish tints (look only: stucco sRGB 0.885 -> ~0.70);
        from benchmark.s03.room import FINISH_TINTS  # S03's table is the one source, so home renders match S03's
    except Exception:
        FINISH_TINTS = {}
    for fin, t in FINISH_TINTS.items():
        if fin in look.get("textures", {}):
            look["textures"][fin]["tint"] = list(t)
    rows = [dict(xml=G.assets(), into="mesh", note="shell materials"),
            dict(xml=G.xml(), into="world", note="shell home: walls, floors, ceilings, thresholds, building, balcony, porch, near field")] \
        + fixture_rows + skirt_rows + dev_rows + plant_rows
    meta = dict(mode="home", origin=[0.0, 0.0], rooms=rooms, cells=len(P.cells), wall_geoms=nwall,
                fixtures=[dict(opening=f["opening"], object=f["object"], instance="shell_" + f["opening"], xy=[round(f["xy"][0], 4), round(f["xy"][1], 4)],
                               yaw=f["yaw"], z=f["z"], face_room=f["face_room"], context=None) for f in fixtures],
                skirting=skirt_meta, skirting_missing=skirt_missing, wiring=wiring, notes=notes, pending_fixtures=pending,
                blocked_openings=blocked, missing_plants=sorted(set(missing_plants)), materials=sorted(G.mats), missing_textures=look.pop("_missing"), environment=env, geoms=G.n,
                footprint=[[list(lo), list(hi)] for lo, hi in foot])
    return dict(rows=rows, look=look, meta=meta, runs=all_runs, plan=P)


# ------------------------------------------------------------------------------------------------------------------------------ walls
SIDES = ("west", "east", "south", "north")
OPP = dict(west="east", east="west", south="north", north="south")


def _space_finish(P, home, specs, cell, side):
    """Finish of the face of `cell` on `side`, by the space it sees: a room's wall (its shell.json), the façade, or a reveal."""
    p = homeplan._beyond(cell, side)
    sp = P.space_at(p)
    k = P.cells.get(_idx(P, p))
    if k is not None:                                  # another wall cell (seen through a hole: the reveal)
        return REVEAL
    label, room, ext = sp
    if ext:
        return FACADE
    spec = specs.get(room)
    # the face of the room's wall: a wall on the room's `OPP[side]`... a cell east of a room is that room's east wall
    return wall_finish(spec, room, label, OPP[side])


def _idx(P, p):
    import bisect
    i = bisect.bisect_right(P.xs, p[0]) - 1
    j = bisect.bisect_right(P.ys, p[1]) - 1
    return (i, j)


def _walls(G, P, home, specs):
    n0 = G.n
    for (i, j), c in sorted(P.cells.items()):
        for z0, z1 in c.pieces:
            z1 = _cap(z1)
            if z1 <= z0 + 1e-6:
                continue
            G.box("wall", (c.x0, c.y0, z0), (c.x1, c.y1, z1), collide=True, visual=False)
            vis = {s: P.visible(i, j, s, z0, z1) for s in SIDES}
            dx, dy = c.x1 - c.x0, c.y1 - c.y0
            dsx, dsy = min(homeplan.SKIN, dx / 2), min(homeplan.SKIN, dy / 2)        # skin depth on x-normal faces (across dx) / y-normal faces
            core = [c.x0, c.y0, c.x1, c.y1]
            for s in SIDES:
                for a, b in vis[s]:
                    fin = _space_finish(P, home, specs, c, s)
                    if s in ("south", "north"):               # y-normal skins run the full cell length
                        y0, y1 = (c.y0, c.y0 + dsy) if s == "south" else (c.y1 - dsy, c.y1)
                        G.box("wall_skin", (c.x0, y0, a), (c.x1, y1, b), finish=fin, collide=False)
                    else:                                     # x-normal skins stop short of the y-normal skins at the corners
                        ys0 = c.y0 + (dsy if _overlaps(vis["south"], a, b) else 0.0)
                        ys1 = c.y1 - (dsy if _overlaps(vis["north"], a, b) else 0.0)
                        x0, x1 = (c.x0, c.x0 + dsx) if s == "west" else (c.x1 - dsx, c.x1)
                        G.box("wall_skin", (x0, ys0, a), (x1, ys1, b), finish=fin, collide=False)
                if vis[s]:
                    if s == "west":
                        core[0] = c.x0 + dsx
                    elif s == "east":
                        core[2] = c.x1 - dsx
                    elif s == "south":
                        core[1] = c.y0 + dsy
                    else:
                        core[3] = c.y1 - dsy
            if core[2] - core[0] > 1e-4 and core[3] - core[1] > 1e-4:
                fin = FACADE if all(_space_finish(P, home, specs, c, s) == FACADE for s in SIDES if vis[s]) and any(vis.values()) else REVEAL
                G.box("wall_core", (core[0], core[1], z0), (core[2], core[3], z1), finish=fin, collide=False)
    return G.n - n0


def _overlaps(ivs, a, b):
    return any(x < b - 1e-6 and y > a + 1e-6 for x, y in ivs)


def _home_shell_variant():
    from benchmark.home.rooms import home_shell_available
    return home_shell_available()


def _fixed_window(o, obj):
    """The kit window of an opening in the fixed rooms' walls (room_shell_home: win_s04_w in the bath's west wall, x -5.7..-5.5): origin
    on the room-side face at the opening's centre, asset +y into the room, on the sill."""
    meta = FX._obj(obj)
    if meta is None:
        return None
    a, b = o["span"]
    (rx0, ry0), (rx1, ry1) = load_home()["rooms"][o["room"]]["interior"]
    if o["wall"] != "x":
        return None
    face = rx0 if o["at"] < rx0 else rx1                              # the room-side face of the wall (the room's interior edge)
    yaw = -90.0 if o["at"] < rx0 else 90.0                            # asset +y into the room
    hole = plan2d.Hole(o["id"], "window", a, b, o["sill_m"], o["head_m"])
    return dict(opening=o["id"], object=obj, xy=(face, (a + b) / 2), yaw=yaw, z=float(o["sill_m"]), run=None, hole=hole,
                casing_side=0.0, rough_h=None, context=None, face_room=o["room"])


def _fixed_skins(G, P, home, specs, cut_bath_window=False):
    """Proud skins on the outer faces of the fixed rooms' footprint (S01 room_shell) where they face a built room or the outside, cut
    for S01's door and window; fill above the fixed walls up to the slab; nothing inside the fixed rooms."""
    cuts = []
    for o in home["openings"] + home["windows"]:
        if o["id"] in ("door_s01", "win_s01_s") or (cut_bath_window and o["id"] == "win_s04_w"):
            sill = o.get("sill_m", 0.0)
            head = o.get("head_m") or home["wall"]["door_head_m"]
            cuts.append((o["wall"], o["at"], o["span"], sill, head))
    for lo, hi, rid in P.F:
        edges = (("south", "x", lo[1], lo[0], hi[0], -1), ("north", "x", hi[1], lo[0], hi[0], +1),
                 ("west", "y", lo[0], lo[1], hi[1], -1), ("east", "y", hi[0], lo[1], hi[1], +1))
        for side, along, line, t0, t1, sgn in edges:
            grid = P.xs if along == "x" else P.ys
            ts = sorted({t0, t1, *[g for g in grid if t0 < g < t1]})
            for a, b in zip(ts, ts[1:]):
                tm = (a + b) / 2
                p = (tm, line + sgn * 0.01) if along == "x" else (line + sgn * 0.01, tm)
                if P.cells.get(_idx(P, p)) is not None:
                    continue
                sp = P.space_at(p)
                if sp[0] == "fixed":
                    continue
                label, room, ext = sp
                fin = FACADE if ext else wall_finish(specs.get(room), room, label, OPP[side])
                z0 = -geometry.FLOOR_T if ext else 0.0
                n0, n1 = (line, line + sgn * homeplan.PROUD) if sgn > 0 else (line + sgn * homeplan.PROUD, line)
                pieces = [(a, b, z0, _cap(FIXED_SKIN_TOP))]
                for w, at, span, sill, head in cuts:
                    if (w == "y") != (along == "x") or abs(at - (line - sgn * 0.1)) > 0.11:
                        continue
                    nxt = []
                    for pa, pb, za, zb in pieces:
                        ca, cb = max(pa, span[0]), min(pb, span[1])
                        if cb <= ca + 1e-6:
                            nxt.append((pa, pb, za, zb))
                            continue
                        if ca > pa:
                            nxt.append((pa, ca, za, zb))
                        if cb < pb:
                            nxt.append((cb, pb, za, zb))
                        if sill > za:
                            nxt.append((ca, cb, za, sill))
                        if head < zb:
                            nxt.append((ca, cb, head, zb))
                    pieces = nxt
                for pa, pb, za, zb in pieces:
                    if along == "x":
                        G.box("fixed_skin", (pa, n0, za), (pb, n1, zb), finish=fin, collide=False)
                    else:
                        G.box("fixed_skin", (n0, pa, za), (n1, pb, zb), finish=fin, collide=False)
    # fill above the published walls up to the slab (S01: walls + its ceiling reach 2.70; the bath walls stop at 2.60)
    if PLAN_CUT:
        return
    s01 = home["rooms"]["s01"]["interior"]
    (x0, y0), (x1, y1) = s01
    t = homeplan.FIXED_WALL
    G.box("fixed_fill", (x0 - t, y0 - t, 2.70), (x1 + t, y1 + t, WALL_TOP), finish=REVEAL, collide=False)
    for lo, hi, rid in P.F:
        if rid == "s01":
            continue
        (bx0, by0), (bx1, by1) = lo, hi
        for a, b in (((bx0, by0), (bx0 + t, by1)), ((bx0, by0), (bx1, by0 + t)), ((bx0, by1 - t), (bx1, by1))):
            ax0 = a[0]
            bx = min(b[0], x0 - t) if b[0] > x0 - t else b[0]        # S01's fill covers x >= x0 - t
            if bx - ax0 > 1e-4:
                G.box("fixed_fill", (ax0, a[1], 2.60), (bx, b[1], WALL_TOP), finish=REVEAL, collide=False)


def _s01_threshold(G, home):
    """The floor junction outside S01's door: a flush strip from S01's own door sill (y 2.763) to the living-room floor (y 2.9)."""
    o = next(o for o in home["openings"] if o["id"] == "door_s01")
    a, b = o["span"]
    y1 = home["rooms"]["s01"]["interior"][1][1] + homeplan.FIXED_WALL
    G.box("threshold_s01", (a, 2.763, -0.006), (b, y1, 0.0005), finish="bronze_brushed", material="stainless")


def _home_skirting():
    """Skirting runs published by the home shell itself (benchmark/home/data/skirting.json; built with the design kit's trims): the runs of
    the rooms that publish none of their own, built with kit-b's trims builder from home.json (R-HOME-04 item 4)."""
    p = paths.room_data("home", "skirting.json")
    if not os.path.exists(p):
        return set()
    return set(json.load(open(p, encoding="utf-8"))["runs"])


def _skirting_hidden(sk, home):
    return False


def _panels(G, home, room, spec, runs):
    R = home["rooms"][room]
    ox, oy = R["origin"]
    boxes = [b for b in plan2d.boxes(home) if b.room == room and not b.exterior]
    if not boxes:
        return
    lo = (min(b.lo[0] for b in boxes), min(b.lo[1] for b in boxes))
    hi = (max(b.hi[0] for b in boxes), max(b.hi[1] for b in boxes))
    d = 0.002
    for p in panels_of(spec):
        side = p["side"]
        holes = [h for r in runs if r.side == side for h in r.holes]
        if side in ("north", "south"):
            a, b = p["a"] + ox, p["b"] + ox
            yf = hi[1] if side == "north" else lo[1]
            n0, n1 = (yf - d, yf) if side == "north" else (yf, yf + d)
        else:
            a, b = p["a"] + oy, p["b"] + oy
            xf = hi[0] if side == "east" else lo[0]
            n0, n1 = (xf - d, xf) if side == "east" else (xf, xf + d)
        pieces = [(a, b, p["z0"], _cap(p["z1"]))]
        for h in holes:
            nxt = []
            for pa, pb, za, zb in pieces:
                ca, cb = max(pa, h.a), min(pb, h.b)
                hz0 = h.sill if h.sill > 0 else -1
                if cb <= ca or h.head <= za or hz0 >= zb:
                    nxt.append((pa, pb, za, zb))
                    continue
                if ca > pa:
                    nxt.append((pa, ca, za, zb))
                if cb < pb:
                    nxt.append((cb, pb, za, zb))
                if hz0 > za:
                    nxt.append((ca, cb, za, hz0))
                if h.head < zb:
                    nxt.append((ca, cb, h.head, zb))
            pieces = nxt
        for pa, pb, za, zb in pieces:
            if side in ("north", "south"):
                G.box(f"panel_{room}", (pa, n0, za), (pb, n1, zb), finish=p["finish"], collide=False)
            else:
                G.box(f"panel_{room}", (n0, pa, za), (n1, pb, zb), finish=p["finish"], collide=False)


# ------------------------------------------------------------------------------------------------------------------------- building
def _footprint(P, home, rooms, allb):
    """Rectangles covering the building (wall cells, built rooms' boxes, fixed rooms' footprint), without overlaps."""
    out = [((c.x0, c.y0), (c.x1, c.y1)) for c in P.cells.values()]
    out += [(b.lo, b.hi) for b in allb if b.room in rooms and not b.exterior]
    out += [(lo, hi) for lo, hi, _ in P.F]
    return _merge_rects(out)


def _merge_rects(rects):
    """Merge rectangles that share a full edge (fewer boxes, identical union)."""
    rs = [((round(a[0], 5), round(a[1], 5)), (round(b[0], 5), round(b[1], 5))) for a, b in rects]
    changed = True
    while changed:
        changed = False
        rs.sort()
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                (a0, a1), (b0, b1) = rs[i], rs[j]
                if abs(a0[1] - b0[1]) < 1e-6 and abs(a1[1] - b1[1]) < 1e-6 and (abs(a1[0] - b0[0]) < 1e-6 or abs(b1[0] - a0[0]) < 1e-6):
                    rs[i] = ((min(a0[0], b0[0]), a0[1]), (max(a1[0], b1[0]), a1[1]))
                elif abs(a0[0] - b0[0]) < 1e-6 and abs(a1[0] - b1[0]) < 1e-6 and (abs(a1[1] - b0[1]) < 1e-6 or abs(b1[1] - a0[1]) < 1e-6):
                    rs[i] = ((a0[0], min(a0[1], b0[1])), (a1[0], max(a1[1], b1[1])))
                else:
                    continue
                rs.pop(j)
                changed = True
                break
            if changed:
                break
    return rs


def _porch_home(G, home, roof=True):
    """The covered entry porch (home.json `porch`): roof, columns, steps; its south side is S06's exterior wall (built as a wall here)."""
    p = home["rooms"].get("porch")
    if not p:
        return
    (x0, y0), (x1, y1) = p["interior"]
    h = p.get("ceiling_m") or 2.7
    if roof:
        geometry.ceiling(G, (x0 - 0.15, y0 - 0.3), (x1 + 0.15, y1 + 0.15), h, FACADE, tag="roof_porch")
    for cx, cy in ((x1, y0), (x1, y1)):
        G.box("porch_column", (cx - 0.12, cy - 0.06, 0.0), (cx, cy + 0.06, _cap(h)), finish=FACADE, material="painted_wall")
    for i in range(3):
        G.box("porch_step", (x1 + i * 0.3, y0 + 0.3, geometry.PLINTH_Z), (x1 + (i + 1) * 0.3, y1 - 0.3, -0.15 * (i + 1)), finish="paving_stone", material="stone")
    G.box("floor_porch", (x0, y0, -geometry.FLOOR_T), (x1, y1, 0.0), finish="paving_stone", material="stone")


def _plinth(G, foot, home):
    for lo, hi in foot:
        G.box("plinth", (lo[0], lo[1], geometry.PLINTH_Z), (hi[0], hi[1], -geometry.FLOOR_T), finish=FACADE, collide=False)
    for key in ("balcony", "porch"):
        b = home["rooms"].get(key)
        if b:
            (x0, y0), (x1, y1) = b["interior"]
            e = 0.12 if key == "balcony" else 0.0
            G.box("plinth", (x0 - e, y0, geometry.PLINTH_Z), (x1 + e, y1 + e, -geometry.FLOOR_T), finish=FACADE, collide=False)
            if key == "balcony":
                G.box("floor_balcony", (x0, y0, -geometry.FLOOR_T), (x1, y1, 0.0), collide=True, visual=False, material="stone")
                G.box("floor_balcony_v", (x0, y0, -0.02), (x1, y1, 0.0), finish="tile_outdoor_terracotta", collide=False)


def _exterior_openings(P, home, all_runs):
    """Openings in exterior walls: (run, hole) once each."""
    out, seen = [], set()
    for r in all_runs:
        if r.kind != "exterior":
            continue
        for h in r.holes:
            if h.id not in seen:
                seen.add(h.id)
                out.append((r, h))
    return out


def _upper_storeys(G, P, home, foot):
    """Two storeys above: the footprint extruded with the façade finish, the ground floor's windows repeated (dark glass in a 0.1 m reveal,
    a stone sill), a white storey band at every slab, the balcony repeated, a roof parapet with a dark cap."""
    top = SLAB_TOP + UPPER * STOREY
    for lo, hi in foot:
        G.box("upper", (lo[0], lo[1], SLAB_TOP), (hi[0], hi[1], top - 0.0), finish=FACADE, collide=False)
        G.box("parapet_roof", (lo[0], lo[1], top), (hi[0], hi[1], top + 0.6), finish=FACADE, collide=False)
    # outline faces for windows and bands: the outer edges of the footprint
    wins = []
    for w in home["windows"]:
        wins.append((w["wall"], w["at"], w["span"], w["sill_m"], w["head_m"]))
    for o in home["openings"]:
        if o["kind"].startswith("glass_slider") and any(home["rooms"].get(b, {}).get("exterior") for b in o["between"]):
            wins.append((o["wall"], o["at"], o["span"], 0.0, 2.4))
    for k in range(1, UPPER + 1):
        dz = k * STOREY
        for lo, hi in foot:                                      # storey band: 30 mm proud at the slab level, on the outer faces only
            for side in SIDES:
                _band(G, P, lo, hi, side, SLAB_TOP + dz - STOREY - 0.18 + 0.0, SLAB_TOP + dz - STOREY, foot)
        for wall, at, span, sill, head in wins:
            face = _outer_face(foot, wall, at, span)
            if face is None:
                continue
            line, sgn = face
            z0, z1 = sill + dz + (0.0 if sill > 0 else 0.0), head + dz
            if sill == 0:
                z0 = dz + 0.1                                   # a french window above: low sill, railing
            if wall == "y":
                G.box("upper_window", (span[0], line - sgn * 0.10, z0), (span[1], line + sgn * 0.001, z1), finish="upper_window", collide=False)
                G.box("upper_sill", (span[0] - 0.03, line - sgn * 0.02, z0 - 0.04), (span[1] + 0.03, line + sgn * 0.04, z0), finish="stone_sill", collide=False)
            else:
                G.box("upper_window", (line - sgn * 0.10, span[0], z0), (line + sgn * 0.001, span[1], z1), finish="upper_window", collide=False)
                G.box("upper_sill", (line - sgn * 0.02, span[0] - 0.03, z0 - 0.04), (line + sgn * 0.04, span[1] + 0.03, z0), finish="stone_sill", collide=False)
    # balconies above (slab, parapet, railing) and the roof's cap
    b = home["rooms"].get("balcony")
    if b:
        (x0, y0), (x1, y1) = b["interior"]
        for k in range(1, UPPER + 1):
            dz = k * STOREY
            G.box("upper_balcony_parapet", (x0 - 0.12, y1, dz), (x1 + 0.12, y1 + 0.12, dz + 0.5), finish=FACADE, collide=False)
            for xa, xb in ((x0 - 0.12, x0), (x1, x1 + 0.12)):
                G.box("upper_balcony_parapet", (xa, y0, dz), (xb, y1, dz + 0.5), finish=FACADE, collide=False)
            G.box("upper_balcony_rail", (x0 - 0.12, y1 + 0.03, dz + 1.07), (x1 + 0.12, y1 + 0.09, dz + 1.10), finish="black_satin", collide=False)
            G.box("upper_balcony_glass", (x0 - 0.12, y1 + 0.055, dz + 0.5), (x1 + 0.12, y1 + 0.065, dz + 1.07), finish="black_satin", collide=False)
            G.box("upper_balcony_slab", (x0 - 0.3, y0, dz + 2.75), (x1 + 0.3, y1 + 0.3, dz + 2.87), finish=FACADE, collide=False)
    for lo, hi in foot:
        G.box("roof_cap", (lo[0], lo[1], top + 0.6), (hi[0], hi[1], top + 0.64), finish="roof_cap", collide=False)


def _outer_face(foot, wall, at, span):
    """(line, outward sign) of the footprint's outer face nearest to an opening line `at` (wall 'y': a face of constant y)."""
    best = None
    for lo, hi in foot:
        if wall == "y":
            if hi[0] < span[0] + 0.05 or lo[0] > span[1] - 0.05:
                continue
            for line, sgn in ((lo[1], -1), (hi[1], +1)):
                dd = abs(line - at)
                if dd < 0.2 and not _covered(foot, ((span[0] + span[1]) / 2, line + sgn * 0.01)) and (best is None or dd < best[0]):
                    best = (dd, line, sgn)
        else:
            if hi[1] < span[0] + 0.05 or lo[1] > span[1] - 0.05:
                continue
            for line, sgn in ((lo[0], -1), (hi[0], +1)):
                dd = abs(line - at)
                if dd < 0.2 and not _covered(foot, (line + sgn * 0.01, (span[0] + span[1]) / 2)) and (best is None or dd < best[0]):
                    best = (dd, line, sgn)
    return (best[1], best[2]) if best else None


def _covered(foot, p):
    return any(lo[0] - 1e-6 <= p[0] <= hi[0] + 1e-6 and lo[1] - 1e-6 <= p[1] <= hi[1] + 1e-6 for lo, hi in foot)


def _band(G, P, lo, hi, side, z0, z1, foot):
    """A 30 mm proud band on one outer edge of a footprint rectangle (only where the edge is an outer face of the building)."""
    d = 0.03
    if side in ("south", "north"):
        line, sgn = (lo[1], -1) if side == "south" else (hi[1], 1)
        if _covered(foot, ((lo[0] + hi[0]) / 2, line + sgn * 0.01)):
            return
        y0, y1 = (line, line + sgn * d) if sgn > 0 else (line - d, line)
        G.box("band", (lo[0] - d, y0, z0), (hi[0] + d, y1, z1), finish="band_white", collide=False)
    else:
        line, sgn = (lo[0], -1) if side == "west" else (hi[0], 1)
        if _covered(foot, (line + sgn * 0.01, (lo[1] + hi[1]) / 2)):
            return
        x0, x1 = (line, line + sgn * d) if sgn > 0 else (line - d, line)
        G.box("band", (x0, lo[1], z0), (x1, hi[1], z1), finish="band_white", collide=False)


# ------------------------------------------------------------------------------------------------------------------------ near field
# lawn albedo: the Poly Haven leafy_grass map averages linear (0.14, 0.21, 0.06), luminance 0.18 and strongly green; the tint (multiply)
# brings it to a mown lawn's ~0.10 with less saturation (green bounce through the windows read the white walls mint)
# chosen by A/B comparison: linear (0.087, 0.103, 0.079), luminance 0.098; ceilings C*ab 5-8 (a* -0.9..+0.5,
# the rest is the oak floors' and the sun's warmth: a neutral grey lawn still gives 4-6), warm-white walls 4-6.5; the garden still reads green
# The ground of the garden: mostly stone paving and gravel near the house, planting beds, smaller scattered lawn
# patches of healthy green; the far lawn stays green so the photo's ground continues it. Less grass near the windows means less green
# bounce into the rooms, so the grass keeps its natural colour. Every value is a parameter (GROUND, the default look);
# randomized_ground(seed) returns a domain-randomised set for training.
GROUND = dict(
    seed=20261206,
    lawn_tint=(0.85, 0.85, 0.85),      # the Poly Haven leafy_grass hue, slightly darker (linear mean about 0.12 / 0.18 / 0.05)
    paving_tint=(1.0, 1.0, 1.0),
    gravel_tint=(1.0, 1.0, 1.0),
    apron_m=2.5,                       # paved terrace around the building, from the façade
    plaza_m=9.0,                       # gravel yard: the building's rectangle grown by this margin; lawn beyond
    patches=7,                         # scattered lawn patches on the plaza
    patch_r=(1.2, 2.6),
    patch_keepout_m=2.0,               # extra distance beyond the terrace (the ground the windows see most)
    beds=True,                         # mulch beds under the shrub rows
)
LAWN_TINT = GROUND["lawn_tint"]        # kept for older callers
APRON_M = GROUND["apron_m"]


def randomized_ground(seed):
    """A domain-randomised ground parameter set (training): lawn hue and brightness, patch layout, paving and gravel tones, terrace
    and plaza size. The default look is GROUND."""
    import random
    r = random.Random(seed)
    k = r.uniform(0.7, 1.05)
    lawn = (k * r.uniform(0.85, 1.1), k, k * r.uniform(0.7, 1.15))
    pav = r.uniform(0.85, 1.12)
    grv = r.uniform(0.8, 1.15)
    return dict(GROUND, seed=seed, lawn_tint=lawn, paving_tint=(pav, pav * r.uniform(0.97, 1.03), pav * r.uniform(0.95, 1.03)),
                gravel_tint=(grv, grv * r.uniform(0.96, 1.03), grv * r.uniform(0.92, 1.03)), apron_m=r.uniform(1.8, 3.5),
                plaza_m=r.uniform(6.5, 12.0), patches=r.randint(4, 10), patch_r=(r.uniform(0.9, 1.4), r.uniform(2.0, 3.2)),
                patch_keepout_m=r.uniform(1.2, 3.0), beds=r.random() < 0.85)
LAWN_R = 32.0          # radius of the real lawn; beyond it the HDRI photo is the view (no stand-in masses anywhere)
SHRUB_STEP = 1.5


def _near_field(G, home, foot, ground=None):
    """The near field: real 3D only, at real scale - the lawn, paving, the porch path, rows of low shrubs, the planted
    garden trees (no planted courtyard south-west of S01/S04), all published library plants or kit materials; no neighbour masses and no stand-in
    geometry: beyond LAWN_R the HDRI (residential_garden at 200 deg, infinite world) is the view.
    Ground line: the photo was taken about 1.6 m above its lawn and the windows look out about 1.85 m above ours (floor +0.45 m), so the
    photo's own ground continues the real lawn at its edge (a ground point d metres away is seen at nearly the same angle in both);
    the photo's near objects (planters, the pergola's base, within ~25 m of its camera) fall below the lawn's edge and stay hidden.
    Look only (no collision). Returns the plant placements [(object, xy, z, yaw, h, r)]."""
    import random
    ground = dict(GROUND, **(ground or {}))
    rnd = random.Random(ground["seed"])
    apron = ground["apron_m"]
    X0 = min(lo[0] for lo, hi in foot)
    X1 = max(hi[0] for lo, hi in foot)
    Y0 = min(lo[1] for lo, hi in foot)
    Y1 = max(hi[1] for lo, hi in foot)
    cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
    Z = geometry.PLINTH_Z
    G.prim("ground", "cylinder", (cx, cy, Z - 0.15), (LAWN_R, 0.15), finish="lawn")
    # the plaza: gravel near the house (less green bounce into the rooms), scattered lawn patches on it, the paved terrace around the
    # building and the porch path on top
    pm = ground["plaza_m"]
    G.box("plaza", (X0 - pm, Y0 - pm, Z), (X1 + pm, Y1 + pm, Z + 0.004), finish="gravel", collide=False)
    keep = apron + ground["patch_keepout_m"]
    placed = []
    for _ in range(400):
        if len(placed) >= ground["patches"]:
            break
        r_ = rnd.uniform(*ground["patch_r"])
        px = rnd.uniform(X0 - pm + r_ + 0.3, X1 + pm - r_ - 0.3)
        py = rnd.uniform(Y0 - pm + r_ + 0.3, Y1 + pm - r_ - 0.3)
        dx = max(X0 - px, 0.0, px - X1)
        dy = max(Y0 - py, 0.0, py - Y1)
        if math.hypot(dx, dy) < keep + r_:                         # away from the terrace and the windows
            continue
        if any(math.hypot(px - qx, py - qy) < r_ + qr + 0.6 for qx, qy, qr in placed):
            continue
        placed.append((px, py, r_))
        if not PLAN_CUT:                                         # plan view: plain grey-white ground only
            G.prim("lawn_patch", "cylinder", (px, py, Z + 0.006), (r_, 0.002), finish="lawn")
    G.box("apron", (X0 - apron, Y0 - apron, Z), (X1 + apron, Y1 + apron, Z + 0.015), finish="paving_stone", collide=False)
    p = home["rooms"].get("porch")
    plants = []
    path = []
    if p:
        (px0, py0), (px1, py1) = p["interior"]
        G.box("path", (px1 + 0.9, py0 + 0.3, Z + 0.015), (X1 + 14.0, py1 - 0.3, Z + 0.03), finish="paving_stone", collide=False)
        path = [((px1 + 0.9, py0 + 0.3), (X1 + 14.0, py1 - 0.3))]
    # collision-only ground (robots go outside only at the doors): the paved terrace and the porch path fitted
    # to their visible tops (the porch, the mailbox, the front door and the balcony slider lie within 2 m of the terrace); beyond
    # them the catch plane at the lawn's level (ground_catch), at most 30 mm below the gravel, the lawn patches and the beds
    holes = [tuple(map(tuple, r)) for r in foot] + _exterior_holes(home)
    geometry.ground(G, "terrace", (X0 - apron, Y0 - apron), (X1 + apron, Y1 + apron), Z + 0.015, holes=holes + path)
    for lo, hi in path:
        geometry.ground(G, "path", lo, hi, Z + 0.03, holes=holes)

    def row(a, b, kinds, gap=None):
        """Low shrubs along a line from a to b (garden plants 0.5-0.6 m tall: below every sill seen from inside)."""
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(1, int(L / SHRUB_STEP))
        for k in range(n + 1):
            t = k / n
            x, y = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
            if gap and gap[0][0] <= x <= gap[1][0] and gap[0][1] <= y <= gap[1][1]:
                continue
            if any(math.hypot(x - q[1][0], y - q[1][1]) < 0.9 for q in plants):   # a corner both rows reach: planted once
                continue
            across = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) + 90.0      # the shrub's long axis across the row, so neighbours'
            plants.append((kinds[k % len(kinds)], (x + rnd.uniform(-0.15, 0.15), y + rnd.uniform(-0.15, 0.15)), Z + bed_top,   # stems never meet
                           across + rnd.uniform(-25.0, 25.0), 0.6, 0.5))
    low = ("shrub_garden_low", "shrub_garden_low", "groundcover_garden_periwinkle")      # 0.54 m / 0.41 m tall (measured)
    bed_top = 0.03 if ground["beds"] else 0.0                       # the row shrubs stand on their mulch bed (plant_check: no sinking)
    e = max(1.6, apron + 0.6)
    if ground["beds"] and not PLAN_CUT:                              # mulch beds under the shrub rows, just beyond the terrace
        for lo_, hi_ in (((X0 - e - 0.45, Y1 + e - 0.45), (X1 + e + 0.45, Y1 + e + 0.45)),
                         ((X0 - e - 0.45, Y0 - e - 0.45), (X0 - e + 0.45, Y1 + e + 0.45)),
                         ((X0 - e - 0.45, Y0 - e - 0.45), (X1 + e + 0.45, Y0 - e + 0.45)),
                         ((X1 + e - 0.45, Y0 - e - 0.45), (X1 + e + 0.45, Y1 + e + 0.45))):
            G.box("bed_mulch", (lo_[0], lo_[1], Z + 0.004), (hi_[0], hi_[1], Z + 0.03), finish="bark", collide=False)
    gap = ((X1 + 0.5, py0 + 0.3 - 1.5), (X1 + e + 1.0, py1 - 0.3 + 1.5)) if p else None   # the porch path (y py0+0.3..py1-0.3) kept clear
                                                                     # of the row shrubs' 1.3 m reach (plant_check: routes)
    row((X0 - e, Y1 + e), (X1 + e, Y1 + e), low)                     # garden side, in front of the balcony
    row((X0 - e, Y0 - e), (X0 - e, Y1 + e), low)
    row((X0 - e, Y0 - e), (X1 + e, Y0 - e), low)
    row((X1 + e, Y0 - e), (X1 + e, Y1 + e), low, gap=gap)
    # (no planted courtyard south-west of S01/S04: its tree reached through S01's walls; the ground there is the plain plaza)
    # garden trees and taller shrubs, all more than 2 m from every window, each on lawn
    used = {}
    for obj, (tx, ty), yaw in (
            ("tree_garden_broad", (X0 + 1.0, Y1 + 6.5), 0.0), ("tree_garden_small", (X1 - 2.0, Y1 + 7.5), 70.0),
            ("tree_garden_small", (cx - 1.5, Y0 - 7.0), 200.0), ("tree_garden_broad", (X1 + 6.0, Y0 - 3.0), 120.0),
            ("tree_garden_open", (X0 - 6.0, cy + 2.0), 300.0), ("tree_garden_small", (X1 + 7.0, Y1 + 3.0), 15.0),
            ("tree_garden_broad", (cx + 4.0, Y1 + 12.0), 250.0), ("tree_garden_open", (X0 + 6.0, Y1 + 11.0), 90.0),
            ("shrub_garden_evergreen", (X0 - 3.2, Y1 + 3.5), 0.0), ("shrub_garden_flowering", (X1 + 3.5, Y1 + 2.8), 40.0),
            ("shrub_garden_evergreen", (X1 + 3.8, Y0 - 3.4), 160.0), ("shrub_garden_flowering", (X0 - 3.0, Y0 - 3.0), 220.0),
            ("shrub_garden_mound", (X0 + 3.0, Y1 + 9.0), 30.0), ("shrub_garden_spreading", (X1 + 4.5, Y1 + 8.0), 110.0),
            ("shrub_garden_mound", (cx + 2.0, Y0 - 5.0), 280.0), ("shrub_garden_spreading", (X0 - 5.0, Y0 + 1.0), 200.0)):
        plants.append(_on_lawn(obj, (tx, ty), placed, (X0 - pm, Y0 - pm, X1 + pm, Y1 + pm), Z, yaw, used))
    return plants


def _exterior_holes(home):
    """Where the exterior ground must not reach (it would overlap the shell): the balcony's and the porch's plinths, the porch steps
    (two 0.3 m treads east of the porch; their own collision)."""
    out = []
    b = home["rooms"].get("balcony")
    if b:
        (x0, y0), (x1, y1) = b["interior"]
        out.append(((x0 - 0.12, y0), (x1 + 0.12, y1 + 0.12)))
    p = home["rooms"].get("porch")
    if p:
        (x0, y0), (x1, y1) = p["interior"]
        out.append(((x0, y0), (x1, y1)))
        out.append(((x1, y0 + 0.3), (x1 + 0.6, y1 - 0.3)))
    return out


def _on_lawn(obj, xy, patches, plaza, Z, yaw, used, margin=0.6):
    """A garden tree or shrub on planted ground: kept where it is when that is lawn (beyond the
    gravel plaza), else moved to the nearest free lawn patch within 5 m (trunk >= margin inside it), else straight out from the
    house to just beyond the plaza's edge."""
    x, y = xy
    x0, y0, x1, y1 = plaza
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        return (obj, (x, y), Z, yaw, 4.0, 1.5)
    best = None
    for k, (px, py, r) in enumerate(patches):
        d = math.hypot(px - x, py - y)
        if k not in used.setdefault("patches", set()) and r >= margin + 0.2 and d <= 5.0 and (best is None or d < best[0]):
            best = (d, k, px, py)
    if best:
        used["patches"].add(best[1])
        return (obj, (best[2], best[3]), Z + 0.006, yaw, 4.0, 1.5)       # on the patch's top
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    dx, dy = x - cx, y - cy
    tx = (x1 - x) if dx > 0 else (x - x0)
    ty = (y1 - y) if dy > 0 else (y - y0)
    along = (0.0, 1.0) if tx <= ty else (1.0, 0.0)
    if tx <= ty:
        x = (x1 + 1.0) if dx > 0 else (x0 - 1.0)
    else:
        y = (y1 + 1.0) if dy > 0 else (y0 - 1.0)
    while any(math.hypot(x - qx, y - qy) < 3.5 for qx, qy in used.setdefault("edge", [])):   # two moved to one spot: spread along the edge
        x, y = x + 3.5 * along[0], y + 3.5 * along[1]
    used["edge"].append((x, y))
    return (obj, (x, y), Z, yaw, 4.0, 1.5)


def _portals_home(P, home, all_runs):
    """Sky portals: one per glazed opening of an exterior wall (windows and glazed sliders of every built room, S01's window), on the
    outer face."""
    out = []
    for r, h in _exterior_openings(P, home, all_runs):
        if h.kind not in ("window", "glass_slider", "glass_slider_2"):
            continue
        face = r.face(False) - 0.02 * r.inward
        zc = (h.sill + h.head) / 2
        tc = (h.a + h.b) / 2
        pos = (tc, face, zc) if r.axis == "x" else (face, tc, zc)
        d = (0.0, float(r.inward), 0.0) if r.axis == "x" else (float(r.inward), 0.0, 0.0)
        out.append(dict(name=f"sky_portal_{h.id}", type="AREA", portal=True, pos=pos, dir=d, size=(h.b - h.a, h.head - h.sill), power=1.0))
    return out
