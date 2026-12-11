"""The walls of the whole home as one plan (home mode): every wall is built once, whatever rooms it separates.

plan2d.runs() gives each room its own wall runs (with corner fills), so in home mode the runs of neighbouring rooms overlap: the
partition between the living room and S05 is a run of both, and the corner fills of one room reach into the T-junctions of another.
Building every run would draw coplanar faces with different finishes (flicker in Cycles) and duplicate collision. Here the union of
all runs is cut by a global grid (every run, room, hole and fixed-room edge) into cells; a cell is wall when a run covers it, it lies in
no room and outside the fixed rooms' footprint (S01's room_shell, which also holds the S04 bath enclosure: S01 is placed as it is).

Per cell and per height piece (holes cut the cell in z):
    collision   one exact box (group 3)
    look        a skin of SKIN m on every face that sees a space (room, exterior space, outside, or an opening's reveal) with that space's
                finish; the rest of the cell is a core box (never seen except at reveals). Skins along x run the full cell length; skins
                along y stop short of them at corners, so no two visible faces are ever coplanar.
The fixed rooms' footprint gets proud skins (PROUD m, look only) on its outer faces where they face a built room or the outside, the
fill above its walls up to the slab, and nothing inside (S01's own walls, door, window and the bath stay exactly as published).
"""
from dataclasses import dataclass, field

EPS = 1e-6
SKIN = 0.012            # skin depth into the wall (finish layer)
PROUD = 0.003           # skins on the fixed rooms' outer faces stand this far proud (look only; S01's own face stays behind them)
FIXED_WALL = 0.2        # S01's wall thickness (benchmark/s01/room.py TW); the S04 bath walls of room_shell have the same


@dataclass
class Cell:
    x0: float
    x1: float
    y0: float
    y1: float
    runs: list = field(default_factory=list)
    holes: list = field(default_factory=list)       # Hole objects cutting this cell
    pieces: list = field(default_factory=list)      # [(z0, z1)] solid height pieces


def _in(p, lo, hi, e=EPS):
    return lo[0] - e <= p[0] <= hi[0] + e and lo[1] - e <= p[1] <= hi[1] + e


def _in_open(p, lo, hi, e=1e-5):
    return lo[0] + e < p[0] < hi[0] - e and lo[1] + e < p[1] < hi[1] - e


def fixed_footprint(home):
    """Rectangles of the fixed rooms (S01 and the S04 bath) including their 0.2 m walls: the published room_shell's extent."""
    out = []
    for rid, r in home["rooms"].items():
        if not r.get("fixed"):
            continue
        (x0, y0), (x1, y1) = r["interior"]
        lo, hi = [x0 - FIXED_WALL, y0 - FIXED_WALL], [x1 + FIXED_WALL, y1 + FIXED_WALL]
        for plo, phi, _ in out:                  # a shared wall belongs to the room listed first (S01): trim the overlap off this one
            ox0, ox1 = max(lo[0], plo[0]), min(hi[0], phi[0])
            oy0, oy1 = max(lo[1], plo[1]), min(hi[1], phi[1])
            if ox1 <= ox0 + 1e-9 or oy1 <= oy0 + 1e-9:
                continue
            if oy0 <= lo[1] + 1e-9 and oy1 >= hi[1] - 1e-9:          # the overlap spans this rectangle's full height: trim in x
                if abs(ox0 - lo[0]) < 1e-9:
                    lo[0] = ox1
                else:
                    hi[0] = ox0
            elif ox0 <= lo[0] + 1e-9 and ox1 >= hi[0] - 1e-9:
                if abs(oy0 - lo[1]) < 1e-9:
                    lo[1] = oy1
                else:
                    hi[1] = oy0
        out.append((tuple(lo), tuple(hi), rid))
    return out


def run_rect(r):
    if r.axis == "x":
        return (r.t0, r.n0), (r.t1, r.n1)
    return (r.n0, r.t0), (r.n1, r.t1)


class Plan:
    """The grid of wall cells of the home. spaces: [(lo, hi, label, room or None, exterior)] (interior boxes of every room, exterior
    spaces); anything else outside is 'outside'."""

    def __init__(self, home, runs, boxes, z_bot, z_top):
        self.home, self.runs, self.boxes = home, runs, boxes
        self.F = fixed_footprint(home)
        xs, ys = set(), set()
        for r in runs:
            (a, b), (c, d) = run_rect(r)
            xs |= {a, c}
            ys |= {b, d}
            for h in r.holes:
                (xs if r.axis == "x" else ys).update({h.a, h.b})
        for b in boxes:
            xs |= {b.lo[0], b.hi[0]}
            ys |= {b.lo[1], b.hi[1]}
        for lo, hi, _ in self.F:
            xs |= {lo[0], hi[0]}
            ys |= {lo[1], hi[1]}
        self.xs = sorted(_dedupe(xs))
        self.ys = sorted(_dedupe(ys))
        self.z_bot, self.z_top = z_bot, z_top
        self.cells = {}
        for i, (x0, x1) in enumerate(zip(self.xs, self.xs[1:])):
            for j, (y0, y1) in enumerate(zip(self.ys, self.ys[1:])):
                c = ((x0 + x1) / 2, (y0 + y1) / 2)
                if any(_in(c, lo, hi) for lo, hi, _ in self.F):
                    continue
                if any(_in_open(c, b.lo, b.hi) for b in boxes):
                    continue
                own = [r for r in runs if _in_open(c, *run_rect(r))]
                if not own:
                    continue
                cell = Cell(x0, x1, y0, y1, own)
                for r in own:
                    t = c[0] if r.axis == "x" else c[1]
                    for h in r.holes:
                        if h.a - EPS <= t <= h.b + EPS and h not in cell.holes:
                            cell.holes.append(h)
                cell.pieces = _pieces(z_bot, z_top, cell.holes)
                self.cells[(i, j)] = cell

    def space_at(self, p):
        """(label, room, exterior) of the space containing plan point p, or None for wall/fixed footprint."""
        for lo, hi, rid in self.F:
            if _in(p, lo, hi, 0):
                return ("fixed", rid, False)
        for b in self.boxes:
            if _in(p, b.lo, b.hi, 0):
                return (b.zone, b.room, b.exterior)
        return ("outside", None, True)

    def neighbour(self, i, j, side):
        di, dj = dict(west=(-1, 0), east=(1, 0), south=(0, -1), north=(0, 1))[side]
        return (i + di, j + dj)

    def visible(self, i, j, side, z0, z1):
        """Height intervals of the face `side` of cell (i, j) within [z0, z1] that see a space (not another wall cell's solid)."""
        nk = self.neighbour(i, j, side)
        n = self.cells.get(nk)
        if n is None:
            c = self.cells[(i, j)]
            p = _beyond(c, side)
            sp = self.space_at(p)
            if sp and sp[0] == "fixed":                       # abuts S01's room_shell: hidden
                return []
            return [(z0, z1)]
        out, cur = [], z0
        for a, b in n.pieces:                                # the neighbour's solid pieces hide the face where they overlap
            if b <= cur or a >= z1:
                continue
            if a > cur:
                out.append((cur, min(a, z1)))
            cur = max(cur, b)
        if cur < z1:
            out.append((cur, z1))
        return [(a, b) for a, b in out if b - a > 1e-4]


def _beyond(c, side, e=0.01):
    cx, cy = (c.x0 + c.x1) / 2, (c.y0 + c.y1) / 2
    return dict(west=(c.x0 - e, cy), east=(c.x1 + e, cy), south=(cx, c.y0 - e), north=(cx, c.y1 + e))[side]


def _dedupe(vals, tol=1e-4):
    out = []
    for v in sorted(vals):
        if not out or v - out[-1] > tol:
            out.append(round(v, 5))
    return out


def _pieces(z0, z1, holes):
    cur = [(z0, z1)]
    for h in holes:
        lo = h.sill if h.sill > 0 else z0 - 1.0
        nxt = []
        for a, b in cur:
            if h.head <= a or lo >= b:
                nxt.append((a, b))
                continue
            if lo > a:
                nxt.append((a, lo))
            if h.head < b:
                nxt.append((h.head, b))
        cur = nxt
    return [(a, b) for a, b in cur if b - a > 1e-4]
