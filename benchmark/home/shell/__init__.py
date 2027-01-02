"""The apartment shell (docs/home-layout.md "The shell generator"): walls, floors, ceilings, trims, thresholds, the balcony and
porch envelope and the near-field exterior, generated from benchmark/home/data/home.json and the rooms' shell.json files.

    from benchmark.home import shell
    out = shell.build("single:s03")          # {"rows": [layout v2 rows], "look": {...}, "meta": {...}}

Mode `single:<room>` builds that room's enclosure in the room's local frame, plus plain context rooms behind its openings so a
review camera sees a room, not the sky; mode `home` builds every enclosure once in the home frame around S01 as published
(home.py, homeplan.py; docs/home-mode.md).
The look fragment binds the shell's materials to the design kit's textures and gives one sky portal per exterior glazed
opening; `look.merge(look, fragment)` applies it to a room's look.

Doors, sliders and windows are the design kit's published fixtures (benchmark/home/data/kit.json `openings`, placed by fixtures.py;
S01's own door as context in single:s03); the shell cuts exactly each opening's span. Skirting runs are kit trims (one published run
per straight piece), switches, sockets and wall devices come from the room's shell.json. An opening without a fixture stays open
with the shell's own casing and is listed in meta["pending_fixtures"].
"""

import json
import os

from benchmark.common import load_home
from robocare import paths

from . import fixtures as FX
from . import geometry, plan2d
from .look import environment, fragment

OWNED_EXTERIOR = {"s03": ("balcony", "porch")}  # exterior spaces a room builds (home.json: "built by s03")
HINGED = ("door_hinged", "door_hinged_entry")


def published_skirting(room):
    """Names of the skirting runs published for this room (benchmark/<room>/data/shell.json "skirting")."""
    p = paths.room_data(room, "shell.json")
    if not os.path.exists(p):
        return set()
    with open(p, encoding="utf-8") as f:
        return set((json.load(f).get("skirting") or {}).get("runs", {}))


def load_shell(room):
    p = paths.room_data(room, "shell.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _wall_finish(spec, room, zone, side):
    from .home import wall_finish

    return wall_finish(spec, room, zone, side)


def _floor_spec(spec):
    from .home import floor_spec

    return floor_spec(spec)


def build(mode, materials=None, hdri=None, **kw):
    if mode == "home":
        from .home import build_home

        return build_home(materials=materials, hdri=hdri, **kw)
    if not mode.startswith("single:"):
        raise ValueError(f"shell mode {mode!r}: 'home' or 'single:<room>'")
    room = mode.split(":", 1)[1]
    home = load_home()
    kit = FX.load_kit()
    spec = load_shell(room)
    R = home["rooms"][room]
    ox, oy = R["origin"]
    G = geometry.Geo(ox, oy, prefix="shell")
    rs = plan2d.runs(home, room)
    allb = plan2d.boxes(home)
    mine = [b for b in allb if b.room == room and not b.exterior]
    pending, notes = [], []
    fixtures = FX.place(home, room, rs, kit)
    fx = {f["opening"]: f for f in fixtures}
    # the shell cuts exactly the rough opening (span); a fixture lower than home.json's head gets the wall down to its rough height
    for f in fixtures:
        h = f["hole"]
        if f["rough_h"] and h.sill == 0 and f["rough_h"] < h.head - 1e-6:
            notes.append(
                dict(
                    opening=h.id,
                    head_home_m=h.head,
                    fixture=f["object"],
                    fixture_rough_h_m=f["rough_h"],
                    note="wall closed down to the fixture's rough height; home.json head and the kit fixture disagree",
                )
            )
            for r in rs:
                for hh in r.holes:
                    if hh.id == h.id:
                        hh.head = f["rough_h"]
    for r in rs:
        fin_in = _wall_finish(spec, room, r.zone, r.side)
        fin_out = "render_stucco_warm" if r.kind == "exterior" else "paint_warm_white"
        top = (R.get("ceiling_m") or 2.7) + geometry.CEIL_T
        if r.kind == "exterior":
            top = max(top, 2.9)
        geometry.wall(G, r, top, fin_in, fin_out)
        for h in r.holes:
            if h.sill == 0:
                geometry.threshold(G, r, h, flush=h.id in fx)
            if h.id in fx:
                continue
            if h.kind in HINGED:
                geometry.casing(G, r, h, "oak_oiled", both=False)
                pending.append(
                    dict(
                        opening=h.id,
                        fixture="door_entry" if h.kind == "door_hinged_entry" else "door_interior_*",
                        by="kit-b",
                    )
                )
            elif h.kind == "window":
                geometry.sill(G, r, h)
                pending.append(dict(opening=h.id, fixture="window (kit-b B.2)", by="kit-b"))
            elif h.kind.startswith("glass_slider"):
                pending.append(dict(opening=h.id, fixture="glass slider (kit-b B.1)", by="kit-b"))
    # skirting: one kit trims run per straight piece, published per room and listed in benchmark/<room>/data/shell.json (skirting); a run whose
    # asset is not listed (or not in the pack) falls back to a plain box and is reported in meta["skirting_missing"]
    skirt_rows, skirt_missing = [], []
    runs_sk = FX.skirting_runs(rs, mine, fixtures)
    for i, sk in enumerate(runs_sk):
        name = FX.skirting_name(sk["length"], sk["end_a"], sk["end_b"])
        if name in published_skirting(room) and os.path.isdir(paths.object_dir(name)):
            skirt_rows.append(
                dict(
                    object=name,
                    name=f"shell_skirting_{i}",
                    xy=[sk["start"][0] - ox, sk["start"][1] - oy],
                    z=0.0,
                    yaw=FX.yaw_dir(sk["dir"]),
                    raw=True,
                    fixed=True,
                )
            )
        else:
            skirt_missing.append(name)
            geometry.skirting_piece(G, sk, "oak_oiled")
    # floors (zones in the room's local frame in shell.json -> home frame)
    default_floor, fzones = _floor_spec(spec)
    zones = [
        ((z["box"][0][0] + ox, z["box"][0][1] + oy), (z["box"][1][0] + ox, z["box"][1][1] + oy), z["material"])
        for z in fzones
    ]
    ceil_fin = (spec.get("ceiling") or {}).get("finish", "paint_white")
    for b in mine:
        geometry.floor(G, b.lo, b.hi, default_floor, zones)
        geometry.ceiling(G, b.lo, b.hi, R.get("ceiling_m") or 2.7, ceil_fin)
    bh = (spec.get("ceiling") or {}).get("bulkhead")
    if bh:
        (x0, y0, z0), (x1, y1, z1) = bh["box"]
        G.box("bulkhead", (x0 + ox, y0 + oy, z0), (x1 + ox, y1 + oy, z1), finish=ceil_fin)
    from .home import _panels

    _panels(G, home, room, spec, rs)  # partial finishes (the S02 mural, splash bands, tiled zones)
    # exterior spaces this room builds
    ext = [b for b in allb if b.room in OWNED_EXTERIOR.get(room, ())]
    for b in ext:
        geometry.floor(
            G,
            b.lo,
            b.hi,
            "paving_stone" if b.room == "porch" else "tile_outdoor_terracotta",
            zones,
            tag="floor_" + b.room,
        )
    fixture_rows = [
        dict(
            object=f["object"],
            name="shell_" + f["opening"],
            xy=[f["xy"][0] - ox, f["xy"][1] - oy],
            z=f["z"],
            yaw=f["yaw"],
            raw=True,
            fixed=True,
        )
        for f in fixtures
    ]
    dev_rows, wiring = FX.devices(spec, rs, (ox, oy))
    _balcony(G, home)
    _porch(G, home)
    _plinth_and_ground(G, home, room)
    ctx = _context_rooms(G, home, rs)
    portals = _portals(rs, home, ox, oy)
    env = environment(home, hdri)
    look = fragment(G.mats, portals, offset=(-ox, -oy), materials=materials, env=env)
    rows = (
        [
            dict(xml=G.assets(), into="mesh", note="shell materials"),
            dict(
                xml=G.xml(),
                into="world",
                note=f"shell {mode}: walls, floors, ceilings, thresholds, balcony, porch, exterior, context rooms",
            ),
        ]
        + fixture_rows
        + skirt_rows
        + dev_rows
    )
    meta = dict(
        mode=mode,
        origin=[ox, oy],
        runs=[
            dict(
                zone=r.zone,
                side=r.side,
                axis=r.axis,
                t=[round(r.t0, 3), round(r.t1, 3)],
                n=[round(r.n0, 3), round(r.n1, 3)],
                kind=r.kind,
                neighbour=r.neighbour,
                holes=[h.id for h in r.holes],
            )
            for r in rs
        ],
        fixtures=[
            dict(
                opening=f["opening"],
                object=f["object"],
                instance="shell_" + f["opening"],
                xy_local=[round(f["xy"][0] - ox, 4), round(f["xy"][1] - oy, 4)],
                yaw=f["yaw"],
                z=f["z"],
                face_room=f["face_room"],
                context=f["context"],
            )
            for f in fixtures
        ],
        skirting=[
            dict(
                name=FX.skirting_name(s["length"], s["end_a"], s["end_b"]),
                build=FX.skirting_build_name(s["length"], s["end_a"], s["end_b"]),
                length=s["length"],
                ends=[s["end_a"], s["end_b"]],
            )
            for s in runs_sk
        ],
        skirting_missing=skirt_missing,
        wiring=wiring,
        notes=notes,
        pending_fixtures=pending,
        context_rooms=ctx,
        materials=sorted(G.mats),
        missing_textures=look.pop("_missing"),
        environment=env,
        geoms=G.n,
    )
    return dict(rows=rows, look=look, meta=meta, runs=rs)


def _balcony(G, home, soffit=True):
    b = home["rooms"].get("balcony")
    if not b:
        return
    (x0, y0), (x1, y1) = b["interior"]
    soff = b.get("ceiling_m") or 2.75
    t = 0.12
    # soffit: the upper floor's balcony slab, 0.3 m beyond the parapet
    if soffit:
        geometry.ceiling(G, (x0 - 0.3, y0), (x1 + 0.3, y1 + 0.3), soff, "render_stucco_warm", tag="soffit_balcony")
    # parapet: 0.5 m rendered upstand, steel railing to 1.1 m (pickets 0.11 m apart, top rail); collision panel for the railing
    sw = b.get("side_wall") or {}  # home.json: a solid side wall (floor to soffit) where the room hangs things
    if sw.get("side") in ("west", "east"):
        wx0, wx1 = (x0 - t, x0) if sw["side"] == "west" else (x1, x1 + t)
        from . import home as _H

        G.box(
            "balcony_side_wall",
            (wx0, y0, 0.0),
            (wx1, y1 + t, _H._cap(soff)),
            finish=sw.get("finish", "render_stucco_warm"),
            material="painted_wall",
        )
    sides = (
        ((x0 - t, y1, 0.0), (x1 + t, y1 + t, 0.5), "x", "north"),
        ((x0 - t, y0, 0.0), (x0, y1, 0.5), "y", "west"),
        ((x1, y0, 0.0), (x1 + t, y1, 0.5), "y", "east"),
    )
    for lo, hi, along in [(lo, hi, al) for lo, hi, al, side in sides if side != sw.get("side")]:
        G.box("parapet", lo, hi, finish="render_stucco_warm", material="painted_wall")
        cx0, cy0, cx1, cy1 = lo[0], lo[1], hi[0], hi[1]
        G.box("railing_panel", (cx0, cy0, 0.5), (cx1, cy1, 1.1), collide=True, visual=False, material="painted_steel")
        G.box(
            "railing_top",
            (cx0 + 0.04, cy0 + 0.04, 1.08) if along == "y" else (cx0, cy0 + 0.04, 1.08),
            (cx1 - 0.04, cy1 - 0.04, 1.11) if along == "y" else (cx1, cy1 - 0.04, 1.11),
            finish="black_satin",
            collide=False,
        )
        n = int(((cx1 - cx0) if along == "x" else (cy1 - cy0)) / 0.11)
        for i in range(1, n):
            if along == "x":
                px = cx0 + i * (cx1 - cx0) / n
                G.box(
                    "picket",
                    (px - 0.008, (cy0 + cy1) / 2 - 0.008, 0.5),
                    (px + 0.008, (cy0 + cy1) / 2 + 0.008, 1.08),
                    finish="black_satin",
                    collide=False,
                )
            else:
                py = cy0 + i * (cy1 - cy0) / n
                G.box(
                    "picket",
                    ((cx0 + cx1) / 2 - 0.008, py - 0.008, 0.5),
                    ((cx0 + cx1) / 2 + 0.008, py + 0.008, 1.08),
                    finish="black_satin",
                    collide=False,
                )
    # floor drain along the parapet (linear, stainless)
    G.box("drain", (x0 + 0.2, y1 - 0.08, -0.004), (x1 - 0.2, y1 - 0.02, 0.0005), finish="bronze_brushed", collide=False)


def _porch(G, home):
    p = home["rooms"].get("porch")
    if not p:
        return
    (x0, y0), (x1, y1) = p["interior"]
    h = p.get("ceiling_m") or 2.7
    geometry.ceiling(G, (x0, y0 - 0.2), (x1 + 0.15, y1 + 0.15), h, "render_stucco_warm", tag="roof_porch")
    for cx, cy in ((x1, y0), (x1, y1)):
        G.box(
            "porch_column",
            (cx - 0.12, cy - 0.06 if cy == y0 else cy - 0.06, 0.0),
            (cx + 0.0, cy + 0.06, h),
            finish="render_stucco_warm",
            material="painted_wall",
        )
    # the nursery's exterior wall bounds the porch on the south (context; S06's own shell builds it in home mode)
    G.box("context_s06_north", (x0, y0 - 0.2, -0.1), (x1, y0, h), finish="render_stucco_warm", material="painted_wall")
    # three steps down to the garden on the east side (0.15 m risers)
    for i in range(3):
        G.box(
            "porch_step",
            (x1 + i * 0.3, y0 + 0.3, geometry.PLINTH_Z),
            (x1 + (i + 1) * 0.3, y1 - 0.3, -0.15 * (i + 1) + 0.0),
            finish="paving_stone",
            material="stone",
        )


def _plinth_and_ground(G, home, room):
    bx = [b for b in plan2d.boxes(home)]
    X0 = min(b.lo[0] for b in bx) - 0.4
    X1 = max(b.hi[0] for b in bx) + 0.4
    Y0 = min(b.lo[1] for b in bx) - 0.4
    Y1 = max(b.hi[1] for b in bx) + 0.4
    G.box(
        "plinth", (X0, Y0, geometry.PLINTH_Z), (X1, Y1, -geometry.FLOOR_T), finish="render_stucco_warm", collide=False
    )
    # near-field ground (lawn) 8 m around the building, slightly above the backdrop's ground to avoid z-fighting
    G.box(
        "ground",
        (X0 - 8, Y0 - 8, geometry.PLINTH_Z - 0.05),
        (X1 + 8, Y1 + 8, geometry.PLINTH_Z + 0.01),
        finish="lawn",
        collide=False,
    )
    p = home["rooms"].get("porch")
    if p:
        (px0, py0), (px1, py1) = p["interior"]
        G.box(
            "path",
            (px1 + 0.9, py0 + 0.3, geometry.PLINTH_Z + 0.01),
            (px1 + 7.0, py1 - 0.3, geometry.PLINTH_Z + 0.02),
            finish="paving_stone",
            collide=False,
        )
    # collision-only ground (robots go outside only at the doors): the plinth's ledge, the near-field lawn and
    # the path fitted to their visible tops, the porch steps (two 0.3 m treads, their own collision) cut out; beyond the 8 m lawn the
    # catch plane at the garden's level
    steps = [((px1, py0 + 0.3), (px1 + 0.6, py1 - 0.3))] if p else []
    path = [((px1 + 0.9, py0 + 0.3), (px1 + 7.0, py1 - 0.3))] if p else []
    geometry.ground(G, "plinth", (X0, Y0), (X1, Y1), -geometry.FLOOR_T, holes=steps, bottom=geometry.PLINTH_Z)
    if p:  # the plinth's ledge drawn over the treads it covers: from each tread's top up to the ledge
        for i in range(2):
            a, b = (px1 + i * 0.3, py0 + 0.3), (min(px1 + (i + 1) * 0.3, X1), py1 - 0.3)
            if b[0] > a[0]:
                geometry.ground(G, "plinth", a, b, -geometry.FLOOR_T, bottom=-0.15 * (i + 1))
    geometry.ground(
        G,
        "lawn",
        (X0 - 8, Y0 - 8),
        (X1 + 8, Y1 + 8),
        geometry.PLINTH_Z + 0.01,
        holes=[((X0, Y0), (X1, Y1))] + steps + path,
        material="painted_wall",
    )
    for lo, hi in path:
        geometry.ground(G, "path", lo, hi, geometry.PLINTH_Z + 0.02)
    geometry.ground_catch(G)
    # a hedge in front of the foyer window, shrubs beside the porch (no hedge in front of the balcony: from the
    # balcony it read as a leaf privacy screen on the railing)
    G.box(
        "hedge", (4.9, 5.7, geometry.PLINTH_Z), (7.7, 6.3, geometry.PLINTH_Z + 1.1), finish="hedge_leaf", collide=False
    )
    if p:
        G.box(
            "shrub",
            (px1 + 0.95, py1 - 0.1, geometry.PLINTH_Z),
            (px1 + 1.8, py1 + 0.7, geometry.PLINTH_Z + 0.9),
            finish="hedge_leaf",
            collide=False,
        )


def _context_rooms(G, home, rs):
    """Finish each interior doorway with the adjoining floor-plan cell, without furnishing it."""
    out = []
    for cell in plan2d.boxes(home):
        if cell.exterior:
            continue
        # The living room and foyer form an L. Only build the cell actually
        # touching this doorway, and seal its perimeter past the shared wall.
        adjacent = []
        for r in rs:
            if r.kind != "partition" or r.neighbour != cell.room:
                continue
            axis = 0 if r.axis == "x" else 1
            normal = 1 - axis
            if min(abs(r.face(False) - bound[normal]) for bound in (cell.lo, cell.hi)) > 1e-5:
                continue
            if any(h.sill == 0 and cell.lo[axis] <= (h.a + h.b) / 2 <= cell.hi[axis] for h in r.holes):
                adjacent.append(r)
        if not adjacent:
            continue
        out.append(cell.room)
        tag = "context_" + cell.room
        h = cell.ceiling
        G.box(
            tag + "_floor",
            (*cell.lo, -geometry.FLOOR_T),
            (*cell.hi, 0.0),
            finish="oak_plank",
            material="laminate_floor",
        )
        G.box(tag + "_ceiling", (*cell.lo, h), (*cell.hi, h + 0.06), finish="paint_white")
        for axis, normal, bound, sign in plan2d.EDGES.values():
            t = 1 - normal
            edge = getattr(cell, bound)[normal]
            spans = [(cell.lo[t], cell.hi[t])]
            # An existing partition already supplies the wall over this interval.
            for r in rs:
                if r.axis != axis or r.neighbour != cell.room or abs(r.face(False) - edge) > 1e-5:
                    continue
                spans = [(u, v) for a, b in spans for u, v in ((a, min(b, r.t0)), (max(a, r.t1), b)) if v - u > 1e-5]
            for a, b in spans:
                lo, hi = list(cell.lo), list(cell.hi)
                lo[t], hi[t] = a - 0.01, b + 0.01
                lo[normal], hi[normal] = sorted((edge, edge + sign * 0.05))
                G.box(tag + "_wall", (*lo, -0.02), (*hi, h + 0.06), finish="paint_warm_white")
    return out


def add_neighbours(scene, room):
    """Use the same physical and visual boundary for the compact local enclosures."""
    home = load_home()
    g = geometry.Geo(*home["rooms"][room]["origin"])
    runs = plan2d.runs(home, room)
    _context_rooms(g, home, runs)
    scene.mesh += g.assets()
    scene.world += g.xml()
    scene.context_textures = fragment(g.mats, ())["textures"]


def _portals(rs, home, ox, oy):
    out = []
    for r in rs:
        if r.kind != "exterior":
            continue
        for h in r.holes:
            if h.kind not in ("window", "glass_slider", "glass_slider_2"):
                continue
            face = r.face(True) + 0.02 * r.inward
            zc = (h.sill + h.head) / 2
            tc = (h.a + h.b) / 2
            pos = (tc - ox, face - oy, zc) if r.axis == "x" else (face - ox, tc - oy, zc)
            d = (0.0, float(r.inward), 0.0) if r.axis == "x" else (float(r.inward), 0.0, 0.0)
            out.append(
                dict(
                    name=f"sky_portal_{h.id}",
                    type="AREA",
                    portal=True,
                    pos=pos,
                    dir=d,
                    size=(h.b - h.a, h.head - h.sill),
                    power=1.0,
                )
            )
    return out
