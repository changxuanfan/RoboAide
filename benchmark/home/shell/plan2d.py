"""The wall graph of the home (home frame, metres): which edge of which interior box carries which wall, with what thickness, and
which openings cut it.

Rules (docs/home-layout.md, home.json `wall`):
- an edge shared by two boxes of the same room (the living room and its foyer) has no wall;
- an edge facing another interior room's box across the interior thickness (0.2 m) is a partition, centred in the gap; other
  rooms' boxes are dilated by the interior thickness along the edge so that the short wall stubs where three rooms meet
  (S01 / S05, S05 / S06) count as partition, not exterior;
- every other edge is exterior: 0.3 m growing outward from the interior bounds (also toward the balcony and the porch);
- a run that ends at a corner of its box is extended by the thickness of the wall on the perpendicular edge there, so outer
  corners are filled (no gap at any joint).
"""

from dataclasses import dataclass, field

EPS = 1e-6


@dataclass
class Box:
    room: str
    zone: str
    lo: tuple
    hi: tuple
    exterior: bool = False
    ceiling: float = 2.7


@dataclass
class Hole:
    id: str
    kind: str
    a: float
    b: float
    sill: float
    head: float


@dataclass
class Run:
    """A straight wall: along `axis` ('x': the wall runs along x at y = line) from t0 to t1; the wall body spans [n0, n1] across."""

    room: str
    zone: str
    side: str  # the edge of the owning box: north / south / east / west
    axis: str
    t0: float
    t1: float
    n0: float
    n1: float
    kind: str  # partition / exterior
    neighbour: str  # the room or exterior space on the other side, or "outside"
    inward: int  # +1 when the owning box lies on the +n side of the wall, -1 otherwise
    holes: list = field(default_factory=list)

    @property
    def thickness(self):
        return self.n1 - self.n0

    def face(self, inside=True):
        """Coordinate of the face toward the owning box (inside=True) or the other side."""
        return (self.n1 if self.inward > 0 else self.n0) if inside else (self.n0 if self.inward > 0 else self.n1)


def boxes(home):
    out = []
    for rid, r in home["rooms"].items():
        inter = r["interior"]
        groups = inter if isinstance(inter[0][0], list) else [inter]
        zones = list(r.get("zones", {}).keys()) or [rid]
        for i, (lo, hi) in enumerate(groups):
            out.append(
                Box(
                    rid,
                    zones[i] if i < len(zones) else rid,
                    tuple(lo),
                    tuple(hi),
                    bool(r.get("exterior")),
                    r.get("ceiling_m") or 2.7,
                )
            )
    return out


EDGES = {  # side: (axis along the wall, coordinate index across, which bound, outward sign)
    "south": ("x", 1, "lo", -1),
    "north": ("x", 1, "hi", +1),
    "west": ("y", 0, "lo", -1),
    "east": ("y", 0, "hi", +1),
}


def _along(axis):
    return 0 if axis == "x" else 1


def _classify(b, side, t, allb, home):
    """(kind, neighbour) of the edge of box b at tangent position t."""
    axis, ni, bound, sgn = EDGES[side]
    ti = _along(axis)
    line = (b.lo if bound == "lo" else b.hi)[ni]
    w_in, w_ex = home["wall"]["interior_m"], home["wall"]["exterior_m"]
    for o in allb:
        if o is b:
            continue
        o_line = (o.hi if sgn < 0 else o.lo)[ni]  # the facing edge of o
        if o.room == b.room and abs(o_line - line) < EPS and o.lo[ti] - EPS <= t <= o.hi[ti] + EPS:
            return "none", o.room
    for o in allb:
        if o is b or o.exterior or o.room == b.room:
            continue
        o_line = (o.hi if sgn < 0 else o.lo)[ni]
        if abs((o_line - line) * sgn - w_in) < 0.02 and o.lo[ti] - w_in - EPS <= t <= o.hi[ti] + w_in + EPS:
            return "partition", o.room
    for o in allb:
        if o is b or not o.exterior:
            continue
        o_line = (o.hi if sgn < 0 else o.lo)[ni]
        if abs((o_line - line) * sgn - w_ex) < 0.02 and o.lo[ti] - EPS <= t <= o.hi[ti] + EPS:
            return "exterior", o.room
    return "exterior", "outside"


def runs(home, room, extra_boxes=()):
    """Wall runs of the interior boxes of `room` (home frame), with their openings."""
    allb = boxes(home) + list(extra_boxes)
    mine = [b for b in allb if b.room == room and not b.exterior]
    w_in, w_ex = home["wall"]["interior_m"], home["wall"]["exterior_m"]
    out = []
    for b in mine:
        for side, (axis, ni, bound, sgn) in EDGES.items():
            ti = _along(axis)
            t0, t1 = b.lo[ti], b.hi[ti]
            line = (b.lo if bound == "lo" else b.hi)[ni]
            cuts = {t0, t1}
            for o in allb:
                for v in (o.lo[ti], o.hi[ti], o.lo[ti] - w_in, o.hi[ti] + w_in):
                    if t0 < v < t1:
                        cuts.add(v)
            cuts = sorted(cuts)
            segs = []
            for a, c in zip(cuts, cuts[1:]):
                if c - a < 1e-4:
                    continue
                kind, nb = _classify(b, side, (a + c) / 2, allb, home)
                if segs and segs[-1][2] == kind and segs[-1][3] == nb and abs(segs[-1][1] - a) < EPS:
                    segs[-1][1] = c
                else:
                    segs.append([a, c, kind, nb])
            for a, c, kind, nb in segs:
                if kind == "none":
                    continue
                th = (
                    w_in
                    if kind == "partition"
                    else float((home["rooms"][b.room].get("exterior_wall_m") or {}).get(side, w_ex))
                )
                if kind == "partition":
                    n0, n1 = (line - th, line) if sgn < 0 else (line, line + th)
                else:
                    n0, n1 = (line - th, line) if sgn < 0 else (line, line + th)
                # corner fill: extend by the perpendicular wall's thickness where the run ends at a corner of its box
                ea = eb = 0.0
                for end, tt in (("a", a), ("b", c)):
                    if abs(tt - t0) > EPS and abs(tt - t1) > EPS:
                        continue
                    perp = (
                        ("west" if abs(tt - t0) < EPS else "east")
                        if axis == "x"
                        else ("south" if abs(tt - t0) < EPS else "north")
                    )
                    pk, _ = _classify(b, perp, line - sgn * 0.01, allb, home)
                    ext = (
                        0.0
                        if pk == "none"
                        else (
                            w_in
                            if pk == "partition"
                            else float((home["rooms"][b.room].get("exterior_wall_m") or {}).get(perp, w_ex))
                        )
                    )
                    if end == "a":
                        ea = ext
                    else:
                        eb = ext
                out.append(Run(b.room, b.zone, side, axis, a - ea, c + eb, n0, n1, kind, nb, -sgn))
    _holes(home, out)
    return out


GLAZED = ("glass_slider", "glass_slider_2")


def _holes(home, rs):
    items = []
    for o in home["openings"]:
        head = (
            o.get("head_m")
            or (home["wall"].get("glazed_slider_head_m") if o["kind"] in GLAZED else None)
            or home["wall"]["door_head_m"]
        )
        items.append((o["id"], o["kind"], o["wall"], o["at"], o["span"], 0.0, head))
    for w in home["windows"]:
        items.append((w["id"], "window", w["wall"], w["at"], w["span"], w["sill_m"], w["head_m"]))
    for r in rs:
        for oid, kind, wall, at, span, sill, head in items:
            # "wall": "y" = a wall of constant y, i.e. running along x
            if (wall == "y") != (r.axis == "x"):
                continue
            if not (r.n0 - 0.02 <= at <= r.n1 + 0.02):
                continue
            a, b = max(span[0], r.t0), min(span[1], r.t1)
            if b - a > 0.05:
                r.holes.append(Hole(oid, kind, span[0], span[1], sill, head))
