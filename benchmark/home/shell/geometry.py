"""Shell geometry as MJCF text: walls with thickness and openings, skirting, door casings, window sills, floors with zones and
flush thresholds, ceilings and soffits, balcony parapet and railing, porch roof and steps, near-field exterior, and context
rooms behind the openings in single-room mode.

Collision: walls, floors, ceilings, thresholds, skirting, casings and sills are boxes (exact). Every surface that carries a
finish is a visual box (group 0, no collision) on top of a collision box (group 3, invisible), so a partition shows one finish
per side and the collision stays one exact box. Material names are `shell_<kit material>`; the look fragment binds them to the
design kit's textures (look.py).
"""

from robocare.physics.materials import geom_attr

SKIRT_H, SKIRT_D = 0.08, 0.012
CASING_W, CASING_D = 0.07, 0.018
CEIL_T = 0.12
FLOOR_T = 0.10
PLINTH_Z = -0.45  # ground level outside (S01's backdrop ground): the ground floor sits 0.45 m above the garden
GROUND_DEPTH = 0.10  # collision-only exterior ground: boxes from the visible top down this far

# placeholder colours (linear-ish sRGB) until the kit's textures are bound by the look
RGBA = {
    "limewash_warm": (0.90, 0.87, 0.82),
    "paint_warm_white": (0.91, 0.89, 0.85),
    "paint_white": (0.94, 0.94, 0.93),
    "microcement_warm": (0.80, 0.77, 0.72),
    "oak_plank": (0.66, 0.50, 0.35),
    "oak_oiled": (0.70, 0.54, 0.38),
    "terrazzo_light": (0.85, 0.83, 0.79),
    "bronze_brushed": (0.55, 0.42, 0.28),
    "black_satin": (0.08, 0.08, 0.08),
    "render_stucco_warm": (0.78, 0.76, 0.72),
    "tile_outdoor_terracotta": (0.66, 0.42, 0.30),
    "paving_stone": (0.62, 0.60, 0.56),
    "lawn": (0.32, 0.45, 0.22),
    "hedge_leaf": (0.20, 0.33, 0.16),
    "stone_sill": (0.86, 0.84, 0.80),
    "context_paint": (0.88, 0.87, 0.84),
}


class Geo:
    def __init__(self, ox=0.0, oy=0.0, prefix="shell"):
        self.ox, self.oy, self.prefix = ox, oy, prefix
        self.parts, self.mats, self._serial = [], set(), 0

    @property
    def n(self):
        return len(self.parts)

    def _name(self, tag):
        self._serial += 1
        return f"{self.prefix}_{tag}_{self._serial}"

    def box(self, tag, lo, hi, finish=None, collide=True, material="painted_wall", visual=True):
        """An axis-aligned box in the home frame (shifted to the output frame). collide: an invisible exact collision box;
        visual: a rendered box with the finish."""
        lo = (lo[0] - self.ox, lo[1] - self.oy, lo[2])
        hi = (hi[0] - self.ox, hi[1] - self.oy, hi[2])
        if any(h - l < 1e-5 for l, h in zip(lo, hi)):
            return
        c = [(a + b) / 2 for a, b in zip(lo, hi)]
        s = [(b - a) / 2 for a, b in zip(lo, hi)]
        p = f'pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" size="{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}"'
        if collide:
            self.parts.append(
                f'<geom name="{self._name(tag + "_c")}" type="box" {p} group="3" rgba="0.5 0.5 0.5 1" {geom_attr(material)}/>'
            )
        if visual and finish:
            self.mats.add(finish)
            self.parts.append(
                f'<geom name="{self._name(tag)}" type="box" {p} group="0" material="shell_{finish}" contype="0" conaffinity="0"/>'
            )

    def prim(self, tag, gtype, pos, size, finish, collide=False, material="painted_wall"):
        """A look-only primitive (cylinder, ellipsoid, sphere) at pos (home frame, shifted to the output frame); size as MuJoCo's."""
        p = f'pos="{pos[0] - self.ox:.4f} {pos[1] - self.oy:.4f} {pos[2]:.4f}" size="{" ".join(f"{v:.4f}" for v in size)}"'
        if collide:
            self.parts.append(
                f'<geom name="{self._name(tag + "_c")}" type="{gtype}" {p} group="3" rgba="0.5 0.5 0.5 1" {geom_attr(material)}/>'
            )
        self.mats.add(finish)
        self.parts.append(
            f'<geom name="{self._name(tag)}" type="{gtype}" {p} group="0" material="shell_{finish}" contype="0" conaffinity="0"/>'
        )

    def xml(self):
        return "".join(self.parts)

    def assets(self):
        return "".join(
            f'<material name="shell_{m}" rgba="{RGBA.get(m, (0.8, 0.8, 0.8))[0]} {RGBA.get(m, (0.8, 0.8, 0.8))[1]} '
            f'{RGBA.get(m, (0.8, 0.8, 0.8))[2]} 1"/>'
            for m in sorted(self.mats)
        )


def rect_minus(rect, holes):
    """The rectangle ((x0, y0), (x1, y1)) minus the holes: disjoint rectangles covering the rest."""
    out = [rect]
    for (hx0, hy0), (hx1, hy1) in holes:
        nxt = []
        for (x0, y0), (x1, y1) in out:
            if hx0 >= x1 or hx1 <= x0 or hy0 >= y1 or hy1 <= y0:
                nxt.append(((x0, y0), (x1, y1)))
                continue
            if hx0 > x0:
                nxt.append(((x0, y0), (hx0, y1)))
            if hx1 < x1:
                nxt.append(((hx1, y0), (x1, y1)))
            ix0, ix1 = max(x0, hx0), min(x1, hx1)
            if hy0 > y0:
                nxt.append(((ix0, y0), (ix1, hy0)))
            if hy1 < y1:
                nxt.append(((ix0, hy1), (ix1, y1)))
        out = nxt
    return out


def ground(G, tag, lo, hi, top, holes=(), bottom=None, material="stone"):
    """Collision only (the exterior ground the renders show, no look change): invisible exact boxes with their
    top at the visible ground's top, over lo..hi minus the holes (the building, its plinths, the porch steps: no ground piece
    overlaps the shell). Geoms <prefix>_xground_<tag>_c_<n>."""
    z0 = top - GROUND_DEPTH if bottom is None else bottom
    for a, b in rect_minus((lo, hi), holes):
        G.box("xground_" + tag, (a[0], a[1], z0), (b[0], b[1], top), collide=True, visual=False, material=material)


def ground_catch(G, z=PLINTH_Z):
    """The catch ground beyond the fitted pieces: an infinite plane at the garden's level (at or below every visible ground top
    outside), collision only, so nothing thrown out of the building falls for ever."""
    G.parts.append(
        f'<geom name="{G._name("ground_catch")}" type="plane" pos="0 0 {z:.4f}" size="0 0 0.1" group="3" '
        f'rgba="0.5 0.5 0.5 1" {geom_attr("painted_wall")}/>'
    )


def _rect(run, t0, t1, n0, n1, z0, z1):
    if run.axis == "x":
        return (t0, n0, z0), (t1, n1, z1)
    return (n0, t0, z0), (n1, t1, z1)


def wall(G, run, height, fin_in, fin_out):
    """A wall run with its holes; visual halves carry the inside and outside finish."""
    z_bot = -FLOOR_T
    mid = (run.n0 + run.n1) / 2
    inner = (mid, run.n1) if run.inward > 0 else (run.n0, mid)
    outer = (run.n0, mid) if run.inward > 0 else (mid, run.n1)
    pieces = []  # (t0, t1, z0, z1)
    cur = run.t0
    for h in sorted(run.holes, key=lambda h: h.a):
        a, b = max(h.a, run.t0), min(h.b, run.t1)
        if a > cur:
            pieces.append((cur, a, z_bot, height))
        if h.sill > 0:
            pieces.append((a, b, z_bot, h.sill))
        if h.head < height:
            pieces.append((a, b, h.head, height))
        cur = max(cur, b)
    if cur < run.t1:
        pieces.append((cur, run.t1, z_bot, height))
    for t0, t1, z0, z1 in pieces:
        G.box("wall", *_rect(run, t0, t1, run.n0, run.n1, z0, z1), collide=True, visual=False)
        G.box("wall_in", *_rect(run, t0, t1, *inner, z0, z1), finish=fin_in, collide=False)
        G.box("wall_out", *_rect(run, t0, t1, *outer, z0, z1), finish=fin_out, collide=False)


def skirting(G, run, fin, box_lo, box_hi):
    """80 mm skirting on the inside face, clipped to the owning box, broken at floor-level openings."""
    ti = 0 if run.axis == "x" else 1
    lo_t, hi_t = max(run.t0, box_lo[ti]), min(run.t1, box_hi[ti])
    face = run.face(True)
    n0, n1 = (face, face + SKIRT_D) if run.inward > 0 else (face - SKIRT_D, face)
    cur = lo_t
    for h in sorted([h for h in run.holes if h.sill == 0], key=lambda h: h.a):
        if h.a > cur:
            G.box(
                "skirting", *_rect(run, cur, min(h.a, hi_t), n0, n1, 0.0, SKIRT_H), finish=fin, material="wood_finished"
            )
        cur = max(cur, h.b)
    if cur < hi_t:
        G.box("skirting", *_rect(run, cur, hi_t, n0, n1, 0.0, SKIRT_H), finish=fin, material="wood_finished")


def casing(G, run, h, fin, both=False):
    """Door casing (two jambs and a head) on the inside face; both=True also on the other face."""
    for inside in (True, False) if both else (True,):
        face = run.face(inside)
        out = run.inward if inside else -run.inward
        n0, n1 = (face, face + CASING_D) if out > 0 else (face - CASING_D, face)
        G.box(
            "casing",
            *_rect(run, h.a - CASING_W, h.a, n0, n1, 0.0, h.head + CASING_W),
            finish=fin,
            material="wood_finished",
        )
        G.box(
            "casing",
            *_rect(run, h.b, h.b + CASING_W, n0, n1, 0.0, h.head + CASING_W),
            finish=fin,
            material="wood_finished",
        )
        G.box("casing", *_rect(run, h.a, h.b, n0, n1, h.head, h.head + CASING_W), finish=fin, material="wood_finished")
    # jamb linings in the reveal (the wall thickness), so the reveal reads as joinery
    G.box("lining", *_rect(run, h.a - 0.0005, h.a + 0.018, run.n0, run.n1, 0.0, h.head), finish=fin, collide=False)
    G.box("lining", *_rect(run, h.b - 0.018, h.b + 0.0005, run.n0, run.n1, 0.0, h.head), finish=fin, collide=False)
    G.box("lining", *_rect(run, h.a, h.b, run.n0, run.n1, h.head - 0.018, h.head + 0.0005), finish=fin, collide=False)


def sill(G, run, h, fin="stone_sill"):
    face = run.face(True)
    if run.inward > 0:
        n0, n1 = run.n0, face + 0.025
    else:
        n0, n1 = face - 0.025, run.n1
    G.box("sill", *_rect(run, h.a - 0.03, h.b + 0.03, n0, n1, h.sill - 0.02, h.sill), finish=fin, material="stone")


def threshold(G, run, h, fin="bronze_brushed", flush=False):
    """Threshold strip across a floor-level opening through the wall's thickness: 1 mm proud without a fixture; flush (top at the
    floor) under a kit fixture, whose own sill or floor guide sits on it."""
    lo, hi = _rect(run, h.a, h.b, run.n0, run.n1, -0.006, 0.0 if flush else 0.001)
    holes = []
    if flush and h.id == "balcony_slider":
        # Match the foot bolt receiver in door_glass_balcony. The 9 mm bolt centres 60 mm from the west end
        # and 63 mm out from the inner face, and travels 13.5 mm below the top of the threshold.
        x, y = lo[0] + 0.060, lo[1] + 0.063
        holes.append(((x - 0.007, y - 0.007), (x + 0.007, y + 0.007)))
    strips = rect_minus((lo[:2], hi[:2]), holes)
    # Keep the original threshold name on its main strip. Name the small socket pieces independently
    # so that making this opening leaves all the other floor and ceiling names alone.
    strips.sort(key=lambda r: r[1][0] - r[0][0], reverse=True)
    a, b = strips[0]
    G.box("threshold", (*a, lo[2]), (*b, hi[2]), finish=fin, material="stainless")
    if len(strips) > 1:
        socket = Geo(G.ox, G.oy, prefix=f"{G.prefix}_threshold")
        for a, b in strips[1:]:
            socket.box(h.id, (*a, lo[2]), (*b, hi[2]), finish=fin, material="stainless")
        G.parts.extend(socket.parts)


def skirting_piece(G, sk, fin):
    """Fallback for a skirting run whose kit asset is not in the pack: an 80 x 12 mm box along the run (fixtures.skirting_runs)."""
    (x, y), (dx, dy), L = sk["start"], sk["dir"], sk["length"]
    nx, ny = -dy, dx  # into the room
    xs = [x, x + dx * L, x + nx * SKIRT_D]
    ys = [y, y + dy * L, y + ny * SKIRT_D]
    G.box("skirting", (min(xs), min(ys), 0.0), (max(xs), max(ys), SKIRT_H), finish=fin, material="wood_finished")


def floor(G, lo, hi, default, zones, tag="floor"):
    """Floor of one box: collision slab (top at 0) plus visual cells, split by the zones that overlap it."""
    G.box(tag, (lo[0], lo[1], -FLOOR_T), (hi[0], hi[1], 0.0), collide=True, visual=False, material="laminate_floor")
    xs = sorted(
        {
            lo[0],
            hi[0],
            *[min(max(z[0][0], lo[0]), hi[0]) for z in zones],
            *[min(max(z[1][0], lo[0]), hi[0]) for z in zones],
        }
    )
    ys = sorted(
        {
            lo[1],
            hi[1],
            *[min(max(z[0][1], lo[1]), hi[1]) for z in zones],
            *[min(max(z[1][1], lo[1]), hi[1]) for z in zones],
        }
    )
    for x0, x1 in zip(xs, xs[1:]):
        for y0, y1 in zip(ys, ys[1:]):
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            fin = default
            for (zlo, zhi), m in [((z[0], z[1]), z[2]) for z in zones]:
                if zlo[0] <= cx <= zhi[0] and zlo[1] <= cy <= zhi[1]:
                    fin = m
            G.box(tag + "_v", (x0, y0, -0.02), (x1, y1, 0.0), finish=fin, collide=False)


def ceiling(G, lo, hi, z, fin, tag="ceiling"):
    """Exactly the box's extent: neighbouring ceilings at one height must not overlap (coplanar faces flicker); the walls run up
    to the top of the slab, so the joint at the walls stays closed."""
    G.box(tag, (lo[0], lo[1], z), (hi[0], hi[1], z + CEIL_T), finish=fin, material="painted_wall")
