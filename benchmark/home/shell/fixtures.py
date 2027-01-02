"""Kit fixtures in the shell: doors, sliders and windows from benchmark/home/data/kit.json (`openings`), skirting runs built with
the kit's trims builder, and the switches, sockets and wall devices a room declares in its shell.json.

Fixture frame (the kit's convention, docs/home-layout.md "Openings"): the asset's origin is the centre of the opening on the floor
(windows: on the sill, z = sill_m); the wall it sits in occupies asset y in [-t, 0]; asset +y points to the *face side*: the swing
side of a hinged door, the leaf and rail side of a slider, the room side of a window. The shell cuts exactly the opening's `span`
(the rough opening); the fixture's lining fills it and its casings overlap the wall faces.

Face side of an opening (which space the asset's +y faces):
    hinged door      `swing: outward` -> the exterior space of `between`; otherwise the first room of `between` (doors swing into
                     the private room: s01, s05, s06)
    glazed slider    `stack_park.face` when given, else the interior room of `between`
    window           its room
"""

import json
import math
import os

from robocare import paths

KIT = paths.room_data("home", "kit.json")
S01_LAYOUT = paths.room_data("s01", "layout.json")
# openings whose fixture belongs to another room and is placed by the shell only as context in single-room mode
CONTEXT = {"door_s01": "s01"}

# switch / socket kinds of shell.json -> kit plates (kit.json switches_sockets)
SWITCH_PLATES = {1: "switch_plate_single", 2: "switch_plate_double", "dimmer": "switch_plate_dimmer"}
SOCKET_PLATES = {
    "double": "socket_plate_five",
    "single": "socket_plate_switched",
    "double_weatherproof": "socket_plate_switched",
}
PLATE_W = 0.086
PLATE_GAP = 0.004


def load_kit():
    with open(KIT, encoding="utf-8") as f:
        return json.load(f)


def _obj(name):
    p = os.path.join(paths.object_dir(name), "object.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _s01_fixture(oid):
    """S01's own door, as S01's layout places it (S01 local = home frame): (object, xy, yaw)."""
    if oid != "door_s01" or not os.path.exists(S01_LAYOUT):
        return None
    with open(S01_LAYOUT, encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    r = next((r for r in rows if r.get("object") == "door_room"), None)
    return r and (r["object"], r["xy"], r.get("yaw", 0.0))


def fixture_of(oid, kit):
    if oid in kit.get("openings", {}):
        return kit["openings"][oid]
    s = _s01_fixture(oid)
    return s[0] if s else None


def face_room(o, home, room_of_window=None):
    """The space the fixture's +y faces (module doc)."""
    if room_of_window:
        return room_of_window
    btw = o["between"]
    ext = [r for r in btw if home["rooms"].get(r, {}).get("exterior")]
    if o["kind"].startswith("door_hinged"):
        if o.get("swing") == "outward" and ext:
            return ext[0]
        return btw[0]
    if "stack_park" in o:
        return o["stack_park"]["face"]
    inner = [r for r in btw if r not in ext]
    return inner[0] if inner else btw[0]


def opening_info(meta):
    """(casing overlap beyond the span along the wall, rough height or None) from a fixture's object.json."""
    op = (meta or {}).get("opening") or {}
    co = op.get("casing_overlap_m")
    if isinstance(co, dict):
        side = float(co.get("sides", 0.0))
    elif isinstance(co, (int, float)):
        side = float(co)
    elif meta and op == {}:  # no opening block (S01's door_room): casing from the bounds
        lo, hi = meta["bounds"]
        side = max(0.0, max(abs(lo[0]), abs(hi[0])) - 0.5)
    else:
        side = 0.0
    ro = op.get("rough_opening_m")
    return side, (float(ro[1]) if ro else None)


def place(home, room, runs, kit):
    """Fixture placements for the openings and windows on `room`'s walls: [dict(opening, object, xy (home), yaw, z, run, hole,
    casing_side, rough_h, context)]. Openings without a fixture in the kit are left out (the caller lists them as pending)."""
    out = []
    items = {o["id"]: o for o in home["openings"]}
    wins = {w["id"]: w for w in home["windows"]}
    for r in runs:
        for h in r.holes:
            if any(p["opening"] == h.id for p in out):
                continue
            obj = fixture_of(h.id, kit)
            meta = _obj(obj) if obj else None
            if meta is None:
                continue
            if h.id in wins:
                o, side_room, z = wins[h.id], wins[h.id]["room"], wins[h.id]["sill_m"]
            else:
                o, z = items[h.id], 0.0
                side_room = face_room(o, home)
            mine = side_room == r.room
            face = r.face(mine)
            sgn = r.inward if mine else -r.inward  # direction (along the wall's normal axis) of asset +y
            c = (h.a + h.b) / 2
            if r.axis == "x":  # wall of constant y
                xy, yaw = (c, face), (0.0 if sgn > 0 else 180.0)
            else:
                xy, yaw = (face, c), (-90.0 if sgn > 0 else 90.0)
            s01 = _s01_fixture(h.id)
            if s01:  # S01's door exactly where S01 has it
                xy, yaw = tuple(s01[1]), float(s01[2])
            side, rough_h = opening_info(meta)
            out.append(
                dict(
                    opening=h.id,
                    object=obj,
                    xy=xy,
                    yaw=yaw,
                    z=float(z),
                    run=r,
                    hole=h,
                    casing_side=side,
                    rough_h=rough_h,
                    context=CONTEXT.get(h.id),
                    face_room=side_room,
                )
            )
    return out


# ------------------------------------------------------------------ skirting runs (kit-b trims builder: one asset per run)
END_CODE = {"square": "s", "mitre_in": "i", "mitre_out": "o"}


def skirting_name(length, end_a, end_b):
    """Published name of a skirting run (names.d/s03.json rows `s03_skirting_<mm>_<ab>`)."""
    return f"skirting_oak_run_{int(round(length * 1000)):04d}{END_CODE[end_a]}{END_CODE[end_b]}"


def skirting_build_name(length, end_a, end_b):
    return f"s03_skirting_{int(round(length * 1000)):04d}_{END_CODE[end_a]}{END_CODE[end_b]}"


def skirting_runs(runs, boxes, fixtures, casing_w=0.07):
    """Skirting runs along the inside faces of `runs` (one room), as dicts: start (x, y home), dir (dx, dy), length, end_a, end_b.

    Faces of the room's boxes that line up (the living room's and the foyer's south faces) are merged; a run breaks at every
    floor-level opening, ending square against the fixture's casing (or at the span when the fixture has none); at a wall corner it
    is mitred: inside corners `mitre_in`, outside corners (the room continues past the end) `mitre_out`. The run's frame (kit trims):
    x along the run with the room on its left, so the piece's +y points into the room."""
    fx = {f["opening"]: f for f in fixtures}
    faces = {}
    for r in runs:
        box = next(b for b in boxes if b.zone == r.zone)
        ti = 0 if r.axis == "x" else 1
        lo, hi = max(r.t0, box.lo[ti]), min(r.t1, box.hi[ti])
        if hi - lo < 1e-4:
            continue
        key = (r.axis, round(r.face(True), 4), r.inward)
        f = faces.setdefault(key, dict(segs=[], holes=[]))
        f["segs"].append([lo, hi])
        for h in r.holes:
            if h.sill > 0:
                continue
            if h.id in fx:
                side = fx[h.id]["casing_side"]
            else:
                side = casing_w
            f["holes"].append((h.a - side, h.b + side))

    def inside(p):
        return any(b.lo[0] - 1e-6 <= p[0] <= b.hi[0] + 1e-6 and b.lo[1] - 1e-6 <= p[1] <= b.hi[1] + 1e-6 for b in boxes)

    out = []
    for (axis, fc, inward), f in faces.items():
        segs = sorted(f["segs"])
        merged = [segs[0]]
        for a, b in segs[1:]:
            if a <= merged[-1][1] + 1e-4:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        # direction of the run (room on the left): normal into the room n; d = n rotated by -90 deg
        n = (0.0, float(inward)) if axis == "x" else (float(inward), 0.0)
        d = (n[1], -n[0])
        sgn = d[0] if axis == "x" else d[1]  # +1: the run goes toward +t
        for a, b in merged:

            def pt(t):
                return (t, fc) if axis == "x" else (fc, t)

            def corner(t, beyond):
                p = pt(t)
                q = (p[0] + beyond * d[0] * 0.05 + n[0] * 0.05, p[1] + beyond * d[1] * 0.05 + n[1] * 0.05)
                return "mitre_out" if inside(q) else "mitre_in"

            pieces, cur = [], [a, corner(a, -sgn)]
            for h0, h1 in sorted(f["holes"]):
                if h1 <= a or h0 >= b:
                    continue
                if h0 > cur[0] + 0.01:
                    pieces.append((cur[0], h0, cur[1], "square"))
                cur = [max(h1, cur[0]), "square"]
            if b > cur[0] + 0.01:
                pieces.append((cur[0], b, cur[1], corner(b, sgn)))
            for t0, t1, e0, e1 in pieces:  # e0 at t0, e1 at t1 (t ascending)
                if sgn > 0:
                    start, ea, eb = t0, e0, e1
                else:
                    start, ea, eb = t1, e1, e0
                out.append(
                    dict(start=pt(start), dir=d, length=round(t1 - t0, 3), end_a=ea, end_b=eb, axis=axis, face=fc)
                )
    return out


# ------------------------------------------------------------------ switches, sockets and wall devices (shell.json)
def _wall_run(wall, at, runs, origin):
    """'<side>[_<zone>][_outer]' -> (run, outer). Without a zone, the run of that side whose extent (local frame) contains `at`."""
    parts = wall.split("_")
    outer = parts[-1] == "outer"
    if outer:
        parts = parts[:-1]
    side, zone = parts[0], (parts[1] if len(parts) > 1 else None)
    ox, oy = origin
    cands = [r for r in runs if r.side == side and (zone is None or r.zone == zone)]
    for r in cands:
        t = at + (ox if r.axis == "x" else oy)
        if r.t0 - 1e-6 <= t <= r.t1 + 1e-6:
            return r, outer
    raise KeyError(f"shell.json: no {side} wall{' of ' + zone if zone else ''} at {at}")


def wall_object(obj, name, wall, at, z, runs, origin):
    """An object row for a wall-mounted asset whose back is its asset x = 0 and which faces asset +x (kit plates, intercom)."""
    r, outer = _wall_run(wall, at, runs, origin)
    ox, oy = origin
    face = r.face(not outer)
    n_out = r.inward if not outer else -r.inward
    if r.axis == "y":
        pos, yaw = [face - ox, at], (0.0 if n_out > 0 else 180.0)
    else:
        pos, yaw = [at, face - oy], (90.0 if n_out > 0 else -90.0)
    return dict(object=obj, name=name, xy=pos, z=z, yaw=yaw, raw=True, fixed=True)


def devices(spec, runs, origin):
    """Rows for shell.json switches (one plate per gang group; a dimmer gang is its own plate), sockets and devices with an object.
    Also returns the switch map {switch id: [(instance, rocker joint suffix or 'push', [lights])]} for the behaviour bindings."""
    rows, wiring = [], {}
    for sw in spec.get("switches", []):
        groups = sw.get("plates") or [
            dict(
                kind=("dimmer" if "dimmer" in sw.get("kind", "") else sw.get("gangs", 1)),
                controls=sw.get("controls", []),
            )
        ]
        if len(groups) == 1 and isinstance(groups[0]["kind"], int) and groups[0]["kind"] > 1:
            # `gangs: n` with one light name per gang: the kit has single and double plates, so a bank of n gangs is doubles then a
            # single, the controls taken one per gang in order
            k_, ctl = groups[0]["kind"], list(groups[0]["controls"])
            if ctl and all(isinstance(c, str) for c in ctl):
                per = [[c] for c in ctl] + [[] for _ in range(max(0, k_ - len(ctl)))]
                groups = [dict(kind=min(2, k_ - k), controls=per[k : k + 2]) for k in range(0, k_, 2)]
        n = len(groups)
        x0 = sw["at"] - (n - 1) * (PLATE_W + PLATE_GAP) / 2
        for i, g in enumerate(groups):
            obj = SWITCH_PLATES[g["kind"]]
            inst = "shell_" + sw["id"] + (f"_{i}" if n > 1 else "")
            rows.append(wall_object(obj, inst, sw["wall"], x0 + i * (PLATE_W + PLATE_GAP), sw["z"], runs, origin))
            ctl = g.get("controls", [])
            if g["kind"] == "dimmer":
                wiring.setdefault(sw["id"], []).append(
                    (inst, "push", list(ctl if ctl and isinstance(ctl[0], str) else [x for c in ctl for x in c]))
                )
            else:
                gangs = ctl if ctl and isinstance(ctl[0], list) else [ctl]
                for k, lights in enumerate(gangs):
                    wiring.setdefault(sw["id"], []).append((inst, f"rocker{k}", list(lights)))
    for so in spec.get("sockets", []):
        rows.append(
            wall_object(
                SOCKET_PLATES[so.get("kind", "double")],
                "shell_" + so["id"],
                so["wall"],
                so["at"],
                so["z"],
                runs,
                origin,
            )
        )
    for dv in spec.get("devices", []):
        if dv.get("object") and "wall" in dv:
            rows.append(wall_object(dv["object"], "shell_" + dv["id"], dv["wall"], dv["at"], dv["z"], runs, origin))
    return rows, wiring


def yaw_dir(d):
    return math.degrees(math.atan2(d[1], d[0]))
