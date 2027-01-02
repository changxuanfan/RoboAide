"""The S04 bath in home mode: one rule for where S04's own enclosure ends and S01's published room_shell begins.

The bath's walls are part of S01's room_shell (the fixed rooms). S04 builds its own interior surfaces from its shell.json in its own code
(benchmark/s04/shell_standin.py: finishes, panels, niches and recesses, the cistern furring with its niche, fixed glass, the floor
with the drain slot and its anti-slip friction, the ceiling with its light slot). Home mode keeps S04's surfaces, so the home always shows
what S04's room shows, and nothing is copied into home code by hand:

- layer box: S04's interior grown into each wall by that wall's deepest recess (shell.json niches with a "from") + MARGIN, at least
  MIN_LAYER (the finish skin). For the current shell.json: west 0.11 (shower niche 0.10), south 0.19 (mirror-cabinet recess 0.18),
  north and east MIN_LAYER;
- S04's walls, furring and glass are clipped to the layer box; its floor and ceiling to the interior (S01's floor and ceiling own the
  doorway); S04's room-mode context geoms (shell_ctx_*) are not in the home at all;
- the bath's home shell (asset room_shell_home) has the same layer box cut out of the bath walls (look and collision) and
  carries none of the bath's own finish layers (tiles, floor, ceiling); it records the box it was cut for (object.json "home_cut"), and
  stale() says when S04's shell.json has moved on since.

Every value comes from benchmark/home/data/home.json (interior, origin) and benchmark/s04/data/shell.json.
"""

import json
import re

from robocare import paths

ROOM = "s04"
MARGIN = (
    0.01  # layer depth beyond a wall's deepest recess: the recess back stays S04's finish, the shell's wall behind it
)
MIN_LAYER = 0.012  # the shell's finish skin depth (homeplan.SKIN)
SIDES = ("west", "east", "south", "north")


def _home():
    with open(paths.room_data("home", "home.json"), encoding="utf-8") as f:
        return json.load(f)


def _spec():
    p = paths.room_data(ROOM, "shell.json")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def layer_box(home=None, spec=None):
    """dict(local=((x0, y0, z0), (x1, y1, z1)), home=..., interior_local=..., interior_home=..., depth={side: m}, height=H, origin=(ox, oy),
    recesses=[...]). The box is S04's interior grown by depth[side] on each side, z from the floor (0) to the ceiling height."""
    home = home or _home()
    spec = spec if spec is not None else _spec()
    R = home["rooms"][ROOM]
    ox, oy = R["origin"]
    (hx0, hy0), (hx1, hy1) = R["interior"]
    W, D = hx1 - hx0, hy1 - hy0
    H = float((spec.get("ceiling") or {}).get("height_m") or R.get("ceiling_m") or 2.4)
    depth, rec = {}, []
    for side in SIDES:
        ds = [float(n["depth_m"]) for n in spec.get("niches", []) or [] if n.get("wall") == side and "from" in n]
        depth[side] = round(max([MIN_LAYER] + [d + MARGIN for d in ds]), 4)
        rec += [
            dict(side=side, id=n.get("id"), depth=n["depth_m"])
            for n in spec.get("niches", []) or []
            if n.get("wall") == side and "from" in n
        ]
    lo = (-depth["west"], -depth["south"], 0.0)
    hi = (W + depth["east"], D + depth["north"], H)
    sh = lambda p: (round(p[0] + ox, 5), round(p[1] + oy, 5), p[2])
    return dict(
        local=(lo, hi),
        home=(sh(lo), sh(hi)),
        interior_local=((0.0, 0.0, 0.0), (W, D, H)),
        interior_home=((hx0, hy0, 0.0), (hx1, hy1, H)),
        depth=depth,
        height=H,
        origin=(ox, oy),
        recesses=rec,
    )


def signature(box):
    """What room_shell_home records in object.json["home_cut"] and what stale() compares (rounded to 0.1 mm)."""
    r = lambda v: [round(float(x), 4) for x in v]
    return dict(
        box_home=[r(box["home"][0]), r(box["home"][1])], depth={k: round(v, 4) for k, v in box["depth"].items()}
    )


def stale(meta, box=None):
    """None when room_shell_home (its object.json dict) was cut for the current S04 shell.json, otherwise the reason."""
    want = signature(box or layer_box())
    have = (meta or {}).get("home_cut")
    if not have:
        return "room_shell_home has no home_cut record (published before the bath layer rule): rebuild it"
    if have.get("box_home") != want["box_home"] or have.get("depth") != want["depth"]:
        return f"room_shell_home was cut for {have} but S04's shell.json now asks for {want}: rebuild it"
    return None


# ------------------------------------------------------------------------------------------------------------- S04's standin, clipped
_GEOM = re.compile(r"<geom\b[^>]*/>")
_ATTR = lambda el, k: (re.search(rf'\b{k}="([^"]*)"', el) or [None, None])[1]
FLOOR_COLLISION = ("floor", "floor_west", "floor_slot_south", "floor_slot_north")  # shell_standin's legacy floor names


def _region(name, box):
    """The clip region of one standin geom: floors and ceilings to the interior, everything else (walls, furring, glass) to the layer
    box; None for geoms that are not the standin's."""
    base = name.split("/")[-1]
    # The paired casements fill an existing full-depth hole in room_shell_home.
    # Their central pier continues all the way to the exterior.
    if base.startswith("shell_window_pier_"):
        return None
    if base in FLOOR_COLLISION or base.startswith(("shell_floor_", "shell_ceiling_")):
        return box["interior_local"]
    if base.startswith("shell_ctx_"):
        return "drop"
    if base.startswith("shell_"):
        return box["local"]
    return None


def clip_standin(world, box, plan_cut=None):
    """S04's world xml with its standin geoms clipped (local frame, before the attach). Returns (xml, stats). plan_cut: plan renders,
    walls capped there and the ceiling left out."""
    st = dict(clipped=0, dropped=0, kept=0, names_dropped=[])
    if plan_cut:
        (bx0, by0, bz0), (bx1, by1, bz1) = box["local"]
        box = dict(box, local=((bx0, by0, bz0), (bx1, by1, min(bz1, plan_cut))))

    def fix(m):
        el = m.group(0)
        name = _ATTR(el, "name") or ""
        reg = _region(name, box)
        if reg is None:
            return el
        if plan_cut and name.split("/")[-1].startswith("shell_ceiling"):
            st["dropped"] += 1
            return ""
        if reg == "drop":
            st["dropped"] += 1
            st["names_dropped"].append(name)
            return ""
        if _ATTR(el, "type") != "box":
            st["kept"] += 1
            return el
        c = [float(v) for v in _ATTR(el, "pos").split()]
        s = [float(v) for v in _ATTR(el, "size").split()]
        lo = [c[k] - s[k] for k in range(3)]
        hi = [c[k] + s[k] for k in range(3)]
        (rx0, ry0, rz0), (rx1, ry1, rz1) = reg
        # z is clipped only for walls (floor boxes sit below 0, the ceiling above H)
        is_fc = reg is box["interior_local"]
        nlo = [max(lo[0], rx0), max(lo[1], ry0), lo[2] if is_fc else max(lo[2], rz0 - 1e-9)]
        nhi = [min(hi[0], rx1), min(hi[1], ry1), hi[2] if is_fc else min(hi[2], rz1 + 1e-9)]
        if any(nhi[k] - nlo[k] < 1e-5 for k in range(3)):
            st["dropped"] += 1
            st["names_dropped"].append(name)
            return ""
        if all(abs(nlo[k] - lo[k]) < 1e-7 and abs(nhi[k] - hi[k]) < 1e-7 for k in range(3)):
            st["kept"] += 1
            return el
        st["clipped"] += 1
        nc = [(nlo[k] + nhi[k]) / 2 for k in range(3)]
        ns = [(nhi[k] - nlo[k]) / 2 for k in range(3)]
        el = re.sub(r'\bpos="[^"]*"', f'pos="{nc[0]:.5f} {nc[1]:.5f} {nc[2]:.5f}"', el, count=1)
        return re.sub(r'\bsize="[^"]*"', f'size="{ns[0]:.5f} {ns[1]:.5f} {ns[2]:.5f}"', el, count=1)

    # only the standin's own geoms: the flat <body name="room_shell"> it writes and its four world-level floor boxes (exact names);
    # an object's geom that happens to be called shell_* (body-relative) is never touched
    i = world.find('<body name="room_shell">')
    j = world.find("</body>", i) if i >= 0 else -1
    if i < 0 or j < 0:
        st["missing_body"] = True
        return world, st
    head, body, tail = world[:i], world[i:j], world[j:]
    floors = lambda m: fix(m) if (_ATTR(m.group(0), "name") or "") in FLOOR_COLLISION else m.group(0)
    return _GEOM.sub(floors, head) + _GEOM.sub(fix, body) + _GEOM.sub(floors, tail), st
