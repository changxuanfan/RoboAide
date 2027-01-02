"""Floor spills on a 2-D height-field grid.

The liquid field (fields.LiquidField, grid=True) hands every spill that lands on the floor (hit height below floor_z) to one SpillGrid,
created lazily at the first such spill. Elevated surfaces (tables, trays, seats) keep the field's disc patches.

State per cell (size dx, 1 cm; 2 cm once the window exceeds about 1 m^2): material code (0 = blocked), surface height z, surface geom,
film depth h (m, standing water), absorbed depth ab (m of water held inside an absorbing surface). Volume of a cell = (h + ab) dx^2.

Flow, per face between two open cells, donor = the cell with the higher free surface eta = z + h:
  depth-averaged velocity  u = min( g h^2 |grad eta| / (3 nu),  Fr sqrt(g h) )
    first term: viscous-gravity (lubrication) flux g h^3 grad(eta) / (3 nu) of Huppert 1982 (J. Fluid Mech. 121, 43-58);
    second term: inertial front law (gravity-current / dam-break front speed Fr sqrt(g h), Fr 1.2; Benjamin 1968, Huppert & Simpson
    1980), which bounds the early inertia-dominated phase where the viscous velocity would be unphysically large.
  volume through a face in a sub-step dV = u h dx dt, limited to |d eta| dx^2 / 4 (monotone, no overshoot) and, per donor, to its mobile
  volume max(h - h_s, 0) dx^2: retention, a cell at or below its surface's retention film h_s passes nothing (puddles stop spreading).
  Faces touching a blocked cell carry nothing (water pools and runs along walls, around legs). Absorbing surfaces (rugs, mats, cloths)
  soak water up to their capacity and never release it; above that they carry a film with their own h_s.
  Sub-step dt = min(remaining, 0.5 dx / u_max, max(dmin_dt, dx^2 / (4 D_eff))) with D_eff = u h dx / |d eta| on flowing faces.
  Transfers are antisymmetric (added to one cell, removed from its neighbour): volume is conserved to rounding.
  The grid sleeps when no cell holds more than 20 um above its retention film; asleep it costs nothing.

Validation of the model (prototype, same equations): 200 mL on open floor reaches 90 % of its final area in 0.3-0.5 s (dump) or 1.4-1.5 s
(0.15 L/s pour); final area within 6-7 % of V/h_s; late spreading slope 0.122 against Huppert's 1/8 with h_s = 0; nothing enters blocked
cells; a rug takes 1.5 L/m^2 and nothing passes through.

Occupancy (raster): no rays. For the cells of the window, from the colliding geoms' oriented local boxes (geom_aabb) at the current pose:
  surface  the topmost thin layer under the cell (top within 3 cm of the floor level: floor slabs, planes, rugs, mats, thin objects);
           water cannot climb a step higher than its own depth, so a thin object acts as a low wall;
  blocked  a taller colliding geom whose box reaches into the slab 5 / 12 / 19 mm above the floor (walls, cabinet plinths, legs),
           or no surface below. Robot and people geoms never block (they move; robot/resident names: prefixes robot / p_).
  Mesh geoms use their local bounding box, so concave bases over-block slightly. The window is rasterised when created and when it grows;
  cells already holding water are never re-blocked.

Wet friction: the per-cell wet coefficient (SURFACES mu_wet) where the film is deeper than min_film, read by robocare.physics.wet."""

import math

import mujoco
import numba
import numpy as np

G, NU = 9.81, 1.0e-6  # m/s^2; kinematic viscosity of water at 20 C, m^2/s
GAMMA, RHO = 0.072, 1000.0  # surface tension of water N/m (20-25 C), density kg/m^3
L_C = math.sqrt(GAMMA / (RHO * G))  # capillary length of water, 2.71 mm


def h_ret(theta_deg):
    """Retention (static puddle) thickness from the advancing contact angle theta: h = 2 l_c sin(theta / 2) (de Gennes, Brochard-Wyart
    & Quere, "Capillarity and Wetting Phenomena", 2004, ch. 2: thickness of a large puddle)."""
    return 2.0 * L_C * math.sin(math.radians(theta_deg) / 2.0)


# Surface classes. h_s retention film (m); cap absorbing capacity (m of water = L/m^2 / 1000); mu_wet sliding friction on the wet film
# (None: water does not change friction there); src: sources.
SURFACES = {
    "blocked": dict(code=0, h_s=0.0, cap=0.0, mu_wet=None, src="no flow"),
    "tile_glazed": dict(
        code=1,
        h_s=h_ret(40.0),
        cap=0.0,
        mu_wet=0.25,
        src="advancing angle of water on glazed ceramic ~40 deg -> 1.85 mm; wet glazed tile pendulum PTV 10-25 (UK Slip "
        "Resistance Group guidelines 2016; HSE 'Assessing the slip resistance of flooring' 2012: PTV < 25 high slip "
        "potential), mu ~0.1-0.25 -> 0.25",
    ),
    "tile_r10": dict(
        code=2,
        h_s=h_ret(50.0),
        cap=0.0,
        mu_wet=0.40,
        src="R10/R11 textured tile (dry 0.6-0.8, materials.tile_antislip), advancing angle ~50 deg -> 2.29 mm; wet DCOF "
        ">= 0.42 required for level interior wet floors (ANSI A326.3-2017), R10 ramp 10-19 deg (DIN 51130) -> 0.40",
    ),
    "wood_sealed": dict(
        code=3,
        h_s=h_ret(65.0),
        cap=0.0,
        mu_wet=0.25,
        src="sealed wood / laminate (dry 0.3-0.4), lacquer advancing angle ~65 deg -> 2.91 mm; wet laminate / varnished "
        "wood with shoe or hard object 0.2-0.3 (HSE slip assessment tool data; Chang et al. 2001, Ergonomics 44(13)) "
        "-> 0.25",
    ),
    "stone": dict(
        code=4,
        h_s=h_ret(45.0),
        cap=0.0,
        mu_wet=0.25,
        src="polished stone / terrazzo (dry 0.35-0.5), advancing angle ~45 deg -> 2.07 mm; wet polished stone PTV "
        "10-30 (UKSRG 2016) -> 0.25, estimate",
    ),
    "carpet": dict(
        code=5,
        h_s=2.0e-3,
        cap=1.5e-3,
        mu_wet=None,
        src="rug / bath mat / cloth: soaks 1.5 L/m^2 (low-pile rug and cotton bath mat retention 1-5 L/m^2, low end; "
        "phase-1 report), never released; then a 2 mm film on the saturated pile; friction of fabric unchanged",
    ),
    "other": dict(
        code=6,
        h_s=h_ret(60.0),
        cap=0.0,
        mu_wet=None,
        src="other hard surfaces at floor level (thin objects, plates): 60 deg -> 2.71 mm; friction unchanged",
    ),
}
BY_CODE = {v["code"]: k for k, v in SURFACES.items()}
NCODE = max(BY_CODE) + 1
_LUT_HS = np.array([SURFACES[BY_CODE[c]]["h_s"] for c in range(NCODE)])
_LUT_CAP = np.array([SURFACES[BY_CODE[c]]["cap"] for c in range(NCODE)])
_LUT_MU = np.array(
    [np.nan if SURFACES[BY_CODE[c]]["mu_wet"] is None else SURFACES[BY_CODE[c]]["mu_wet"] for c in range(NCODE)]
)

THIN = 0.03  # m: a layer whose top is within this of the floor level is a surface (rug, mat, slab), not a blocker
PROBES = (0.005, 0.012, 0.019)  # m above the floor level: a taller geom whose box reaches into these blocks the cell
NOBLOCK_PREFIXES = ("robot/", "robot_dummy", "robot_gripper", "p_", "ma_", "mb_", "mc_")


def classify(model, g, overrides=None):
    """Surface class of geom g (see SURFACES). overrides: {geom or body name prefix: class name}, longest prefix first.
    Static floor geoms (planes, world-welded slabs) by their dry friction: >= 0.6 R10 tile (materials.tile_antislip 0.70), 0.38-0.6 stone /
    other hard, 0.31-0.38 sealed wood / laminate (laminate_floor, wood_finished 0.35), below glazed tile / metal. Soft thin layers with
    fabric-like friction (0.45-0.85; contact time constant >= 8 ms or direct form) absorb (rugs, mats, cloths). Anything else: other."""
    if overrides:
        gn, bn = model.geom(g).name, model.body(int(model.geom_bodyid[g])).name
        for k in sorted(overrides, key=len, reverse=True):
            if gn.startswith(k) or bn.startswith(k):
                return overrides[k]
    mu = float(model.geom_friction[g, 0])
    sr = float(model.geom_solref[g, 0])
    soft = sr < 0 or sr >= 0.008
    if soft and 0.45 <= mu < 0.85:
        return "carpet"
    static = model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE or int(model.body_weldid[int(model.geom_bodyid[g])]) == 0
    if not static:
        return "other"
    if mu >= 0.6:
        return "tile_r10"
    if mu >= 0.38:
        return "stone"
    if mu >= 0.31:
        return "wood_sealed"
    return "tile_glazed"


def raster(model, data, x0, y0, nx, ny, dx, zf, overrides=None, noblock=None):
    """Occupancy of the window (x0, y0, nx, ny, dx) around floor level zf: (code int8, z float, surface geom int32), each (ny, nx)."""
    xs = x0 + (np.arange(nx) + 0.5) * dx
    ys = y0 + (np.arange(ny) + 0.5) * dx
    x1, y1 = x0 + nx * dx, y0 + ny * dx
    R = data.geom_xmat.reshape(-1, 3, 3)
    c_loc, h_loc = model.geom_aabb[:, :3], model.geom_aabb[:, 3:]
    cw = data.geom_xpos + np.einsum("gij,gj->gi", R, c_loc)
    hw = np.einsum("gij,gj->gi", np.abs(R), h_loc)
    lo, hi = cw - hw, cw + hw
    coll = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    if noblock is not None:
        coll = coll & ~noblock
    plane = model.geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE)
    z = np.full((ny, nx), np.nan)
    sg = np.full((ny, nx), -1, np.int32)
    for g in np.flatnonzero(coll & plane & (R[:, 2, 2] > 0.999) & (np.abs(data.geom_xpos[:, 2] - zf) < THIN)):
        zz = float(data.geom_xpos[g, 2])
        m = np.isnan(z) | (z < zz)
        z[m], sg[m] = zz, g
    win = ~plane & (hi[:, 0] > x0) & (lo[:, 0] < x1) & (hi[:, 1] > y0) & (lo[:, 1] < y1)
    X, Y = np.meshgrid(xs, ys)

    def inside(g, zc, tol=0.0):
        i0, i1 = max(0, int((lo[g, 0] - x0) / dx)), min(nx, int((hi[g, 0] - x0) / dx) + 1)
        j0, j1 = max(0, int((lo[g, 1] - y0) / dx)), min(ny, int((hi[g, 1] - y0) / dx) + 1)
        if i1 <= i0 or j1 <= j0:
            return None, None
        P = np.stack([X[j0:j1, i0:i1], Y[j0:j1, i0:i1], np.full((j1 - j0, i1 - i0), zc)], -1) - data.geom_xpos[g]
        L = P @ R[g] - c_loc[g]
        return (slice(j0, j1), slice(i0, i1)), (np.abs(L) <= h_loc[g] + tol).all(-1)

    surf = np.flatnonzero(coll & win & (hi[:, 2] <= zf + THIN) & (hi[:, 2] >= zf - THIN))
    for g in surf[np.argsort(hi[surf, 2], kind="stable")]:  # ascending top: the topmost layer wins
        W, m = inside(g, cw[g, 2], 1e-9)
        if W is None or not m.any():
            continue
        zz = float(hi[g, 2])
        sub, sgs = z[W], sg[W]
        put = m & (np.isnan(sub) | (sub <= zz))
        sub[put], sgs[put] = zz, g
    code = np.zeros((ny, nx), np.int8)
    for g in np.unique(sg[sg >= 0]):
        code[sg == g] = SURFACES[classify(model, int(g), overrides)]["code"]
    blocked = np.isnan(z)
    for g in np.flatnonzero(coll & win & (hi[:, 2] > zf + THIN) & (lo[:, 2] < zf + PROBES[-1] + 1e-3)):
        hit = None
        for dz in PROBES:
            W, m = inside(g, zf + dz)
            if W is None:
                break
            hit = m if hit is None else (hit | m)
        if hit is not None and hit.any():
            blocked[W] |= hit
    code[blocked] = 0
    z[np.isnan(z)] = zf
    return code, z, sg


@numba.njit(cache=True, boundscheck=True)
def _film(mu, previous, h, mat, lut, threshold, j0, j1, i0, i1):
    """Compute the new film and flag only changes that could wake a load."""
    wet = reduced = False
    for j in range(j0, j1):
        for i in range(i0, i1):
            if h[j, i] > threshold:
                friction = lut[mat[j, i]]
                mu[j, i] = friction
                if math.isfinite(friction):
                    wet = True
                    old = previous[j, i]
                    if not math.isfinite(old) or friction < old:
                        reduced = True
    return wet, reduced


@numba.njit(cache=True, boundscheck=True)
def _extent(h, ab, hs, j0, j1, i0, i1):
    """Reduce film height and occupied bounds without materializing cell indices."""
    asleep = True
    top, bottom, left, right = j1, j0, i1, i0
    for j in range(j0, j1):
        for i in range(i0, i1):
            height = h[j, i]
            if not height - hs[j, i] < 2e-5:
                asleep = False
            if height > 0 or ab[j, i] > 0:
                top, bottom = min(top, j), max(bottom, j + 1)
                left, right = min(left, i), max(right, i + 1)
    return asleep, top, bottom, left, right


@numba.njit(cache=True)
def _flow(h, ab, z, hs, cap, opened, dx, fr, cfl, dmin_dt, dt, max_sub, j0, j1, i0, i1):
    """Advance the conservative face fluxes inside the growing wet window.

    Store each face once (right and down). Sum outgoing flux and volume
    changes in right, left, down, up order to keep rounding reproducible.
    """
    ny, nx = h.shape
    # Only cells within one hop per sub-step can be reached.
    top, left = max(0, j0 - max_sub), max(0, i0 - max_sub)
    rows, cols = min(ny, j1 + max_sub) - top, min(nx, i1 + max_sub) - left
    rate = np.empty((rows, cols, 2))
    limit = np.empty_like(rate)
    scale = np.empty((rows, cols))
    lo, hi = np.empty(ny, np.int64), np.empty(ny, np.int64)
    done = 0.0
    n = 0
    while done < dt - 1e-12 and n < max_sub:
        j0, j1 = max(0, j0 - 1), min(ny, j1 + 1)
        i0, i1 = max(0, i0 - 1), min(nx, i1 + 1)
        # A nonzero face requires a donor above its retention depth.
        # Keep the donor and all four receivers, plus local absorption.
        # Each unvisited face has zero transfer. Its old rate slot is
        # undefined, so guard incoming fluxes by the *source* row bounds.
        for j in range(j0, j1):
            lo[j], hi[j] = i1, i0
        for j in range(j0, j1):
            start, stop = i1, i0
            for i in range(i0, i1):
                if not h[j, i] <= hs[j, i] or (cap[j, i] > 0 and h[j, i] != 0):
                    start, stop = min(start, i), i + 1
            if stop > start:
                lo[j] = min(lo[j], max(i0, start - 1))
                hi[j] = max(hi[j], min(i1, stop + 1))
                if j > j0:
                    lo[j - 1], hi[j - 1] = min(lo[j - 1], start), max(hi[j - 1], stop)
                if j + 1 < j1:
                    lo[j + 1], hi[j + 1] = start, stop
        umax = dmax = 0.0
        for j in range(j0, j1):
            for i in range(lo[j], hi[j]):
                y, x = j - top, i - left
                for k in range(2):
                    jj, ii = j + k, i + (1 - k)
                    rate[y, x, k] = limit[y, x, k] = 0.0
                    if jj >= j1 or ii >= i1 or not (opened[j, i] and opened[jj, ii]):
                        continue
                    diff = (z[j, i] + h[j, i]) - (z[jj, ii] + h[jj, ii])
                    a, b = (j, i) if diff > 0 else (jj, ii)
                    depth = h[a, b]
                    if depth <= hs[a, b]:
                        continue
                    slope = abs(diff)
                    u = min(G * (depth**2) * slope / (3 * NU * dx), fr * math.sqrt(G * depth))
                    umax = max(umax, u)
                    flux = u * depth * dx
                    if slope > 1e-5:
                        dmax = max(dmax, flux / slope)
                    rate[y, x, k] = flux if diff > 0 else -flux
                    limit[y, x, k] = slope * dx * dx / 4
        step = dt - done
        if umax > 0:
            step = min(step, cfl * dx / umax)
        if dmax > 0:
            step = min(step, max(dmin_dt, 0.25 * dx * dx / dmax))
        for j in range(j0, j1):
            for i in range(lo[j], hi[j]):
                y, x = j - top, i - left
                for k in range(2):
                    r = rate[y, x, k]
                    rate[y, x, k] = math.copysign(min(abs(r) * step, limit[y, x, k]), r)
                out = max(0.0, rate[y, x, 0])
                if i > lo[j]:
                    out -= min(0.0, rate[y, x - 1, 0])
                out += max(0.0, rate[y, x, 1])
                if j > j0 and lo[j - 1] <= i < hi[j - 1]:
                    out -= min(0.0, rate[y - 1, x, 1])
                avail = max(h[j, i] - hs[j, i], 0.0) * dx * dx
                scale[y, x] = avail / max(out, 1e-30) if out > avail else 1.0
        for j in range(j0, j1):
            for i in range(lo[j], hi[j]):
                y, x = j - top, i - left
                for k in range(2):
                    r = rate[y, x, k]
                    if r != 0:
                        rate[y, x, k] *= scale[y, x] if r > 0 else scale[y + k, x + 1 - k]
                volume = -rate[y, x, 0]
                if i > lo[j]:
                    volume += rate[y, x - 1, 0]
                volume -= rate[y, x, 1]
                if j > j0 and lo[j - 1] <= i < hi[j - 1]:
                    volume += rate[y - 1, x, 1]
                h[j, i] += volume / (dx * dx)
                if cap[j, i] > 0:
                    take = min(h[j, i], max(cap[j, i] - ab[j, i], 0.0))
                    ab[j, i] += take
                    h[j, i] -= take
        done += step
        n += 1
        if umax <= 0:
            break
    return n, j0, j1, i0, i1


@numba.njit(cache=True)
def _region_stats(lab, n, h, ab, cap, z, surface, old, x0, y0, dx, film_limit, wet_limit, bounds):
    """Reduce in the same row order as bincount. The last deepest cell wins ties."""
    total = np.zeros((7, n + 1))
    deepest = np.zeros(n + 1)
    hit = np.full(n + 1, -1, np.int32)
    # Nonzero previous patch ids are sparse and need not be consecutive.
    overlap = {}
    j0, j1, i0, i1 = bounds
    for j in range(j0, j1):
        y = y0 + (j + 0.5) * dx
        for i in range(i0, i1):
            c = lab[j, i]
            if not c:
                continue
            a, b = h[j, i], ab[j, i]
            v = a + b
            total[0, c] += v
            total[1, c] += v * (x0 + (i + 0.5) * dx)
            total[2, c] += v * y
            total[3, c] += v * z[j, i]
            total[4, c] += a > film_limit and cap[j, i] == 0
            total[5, c] += a > wet_limit or b > wet_limit
            total[6, c] += b
            if v >= deepest[c]:
                deepest[c] = v
                hit[c] = surface[j, i]
            gid = old[j, i]
            if gid > 0:
                key = (c, gid)
                if key in overlap:
                    overlap[key] += v
                else:
                    overlap[key] = v
    dx2 = dx * dx
    for c in range(1, n + 1):
        for k in range(1, 4):
            total[k, c] /= max(total[0, c], 1e-300)
        for k in range(4, 7):
            total[k, c] *= dx2
        total[6, c] *= 1e3
    return total, hit, list(overlap.items())


def prewarm():
    """Load the default spill kernels on private arrays before the live clock starts."""
    from scipy import ndimage

    h = np.full((2, 2), 0.001)
    ab, floor = np.zeros_like(h), np.zeros_like(h)
    bounds = (0, 2, 0, 2)
    _flow(h, ab, floor, floor, floor, np.ones(h.shape, bool), 0.01, 1.2, 0.5, 1e-3, 0.02, 1, *bounds)
    _extent(h, ab, floor, *bounds)
    _film(np.empty_like(h), floor, h, np.zeros(h.shape, np.int8), _LUT_MU, 5e-5, *bounds)
    labels, n = ndimage.label(h > 0)
    ids = np.zeros(h.shape, np.int32)
    _region_stats(labels, n, h, ab, floor, floor, ids, ids, 0.0, 0.0, 0.01, 5e-5, 1e-5, bounds)


class SpillGrid:
    """The floor water of one room (see the module docstring). Coordinates: cell (j, i) has centre (x0 + (i + 0.5) dx, y0 + (j + 0.5) dx)."""

    def __init__(
        self,
        model,
        data,
        x,
        y,
        zf,
        half=0.3,
        dx=0.01,
        dx_big=0.02,
        big_m2=1.0,
        max_m2=40.0,
        fr=1.2,
        cfl=0.5,
        dmin_dt=1e-3,
        wet_eps=1e-5,
        min_film=5e-5,
        overrides=None,
    ):
        self.model, self.data = model, data
        self.zf, self.dx, self.dx_big, self.big_m2, self.max_m2 = (
            float(zf),
            float(dx),
            float(dx_big),
            float(big_m2),
            float(max_m2),
        )
        self.fr, self.cfl, self.dmin_dt, self.wet_eps, self.min_film = fr, cfl, dmin_dt, wet_eps, min_film
        self.overrides = dict(overrides or {})
        nb = np.array(
            [model.body(int(model.geom_bodyid[g])).name.startswith(NOBLOCK_PREFIXES) for g in range(model.ngeom)], bool
        )
        self.noblock = nb
        self.added, self.t, self.nsub, self.asleep = 0.0, 0.0, 0, True
        self.bbox = None
        k = max(2, int(math.ceil(half / self.dx)))
        i, j = int(math.floor(x / self.dx)), int(math.floor(y / self.dx))
        self._alloc((j - k) * self.dx, (i - k) * self.dx, 2 * k + 1, 2 * k + 1)  # lattice anchored at multiples of dx
        self._refresh()

    # ------------------------------------------------------------------ window
    def _alloc(self, y0, x0, ny, nx):
        self.x0, self.y0, self.nx, self.ny = float(x0), float(y0), int(nx), int(ny)
        self.mat, self.z, self.sg = raster(
            self.model, self.data, self.x0, self.y0, self.nx, self.ny, self.dx, self.zf, self.overrides, self.noblock
        )
        self.h = np.zeros((self.ny, self.nx))
        self.ab = np.zeros((self.ny, self.nx))
        self.lab = np.zeros((self.ny, self.nx), np.int32)
        self._luts()

    def _luts(self):
        self._last_drop = self._prepared = None
        self.open = self.mat > 0
        self.hs = _LUT_HS[self.mat]
        self.cap = _LUT_CAP[self.mat]
        gm = np.zeros(self.model.ngeom + 1, bool)  # +1: index -1 (flex contacts) reads False
        for g in np.unique(self.sg[self.open & np.isfinite(_LUT_MU[self.mat])]):
            gm[int(g)] = True
        self.gmask = gm

    def area_m2(self):
        return self.nx * self.ny * self.dx * self.dx

    def covers(self, x, y, margin=0.0):
        return (self.x0 + margin <= x < self.x0 + self.nx * self.dx - margin) and (
            self.y0 + margin <= y < self.y0 + self.ny * self.dx - margin
        )

    def grow(self, x0, y0, x1, y1):
        """Enlarge the window to cover [x0, x1] x [y0, y1] (snapped to the lattice); new cells are rasterised, old ones keep their
        occupancy and water. Returns False when the window would exceed max_m2."""
        dx = self.dx
        i0 = min(0, int(math.floor((x0 - self.x0) / dx)))
        j0 = min(0, int(math.floor((y0 - self.y0) / dx)))
        i1 = max(self.nx, int(math.ceil((x1 - self.x0) / dx)))
        j1 = max(self.ny, int(math.ceil((y1 - self.y0) / dx)))
        if (i1 - i0) * (j1 - j0) * dx * dx > self.max_m2:
            return False
        if i0 == 0 and j0 == 0 and i1 == self.nx and j1 == self.ny:
            return True
        old = (self.mat, self.z, self.sg, self.h, self.ab, self.lab)
        oy, ox, ony, onx = -j0, -i0, self.ny, self.nx
        self._alloc(self.y0 + j0 * dx, self.x0 + i0 * dx, j1 - j0, i1 - i0)
        W = (slice(oy, oy + ony), slice(ox, ox + onx))
        for a, b in zip((self.mat, self.z, self.sg, self.h, self.ab, self.lab), old):
            a[W] = b
        self._luts()
        if self.bbox is not None:
            b = self.bbox
            self.bbox = [b[0] + oy, b[1] + oy, b[2] + ox, b[3] + ox]
        if self.dx < self.dx_big and self.area_m2() > self.big_m2:
            self.coarsen()
        self._refresh()
        return True

    def coarsen(self):
        """Switch to dx_big (an integer multiple of dx): the window is rasterised again at the coarse size; water volumes of the fine cells
        are summed into the coarse cell (volume exact); a coarse cell that came out blocked but holds water is opened with the material
        of its wettest fine cell."""
        f = int(round(self.dx_big / self.dx))
        ny, nx = -(-self.ny // f) * f, -(-self.nx // f) * f
        pad = lambda a: np.pad(a, ((0, ny - self.ny), (0, nx - self.nx)))
        Vh = pad(self.h).reshape(ny // f, f, nx // f, f).sum((1, 3)) * self.dx**2
        Va = pad(self.ab).reshape(ny // f, f, nx // f, f).sum((1, 3)) * self.dx**2
        L = pad(self.lab).reshape(ny // f, f, nx // f, f).max((1, 3))
        fm = pad(self.mat.astype(np.int32)).reshape(ny // f, f, nx // f, f)
        wv = pad(self.h + self.ab).reshape(ny // f, f, nx // f, f)
        self.dx = self.dx * f
        self.mat, self.z, self.sg = raster(
            self.model, self.data, self.x0, self.y0, nx // f, ny // f, self.dx, self.zf, self.overrides, self.noblock
        )
        self.nx, self.ny = nx // f, ny // f
        wet = (Vh + Va) > 0
        fix = wet & (self.mat == 0)
        if fix.any():
            k = wv.transpose(0, 2, 1, 3).reshape(self.ny, self.nx, f * f).argmax(-1)
            sub = fm.transpose(0, 2, 1, 3).reshape(self.ny, self.nx, f * f)
            mm = np.take_along_axis(sub, k[..., None], -1)[..., 0]
            self.mat[fix] = np.where(mm[fix] > 0, mm[fix], SURFACES["other"]["code"])
        self.h, self.ab, self.lab = Vh / self.dx**2, Va / self.dx**2, np.where(wet, L, 0).astype(np.int32)
        self._luts()
        self.bbox = None
        if wet.any():
            nz = np.nonzero(wet)
            self.bbox = [int(nz[0].min()), int(nz[0].max()) + 1, int(nz[1].min()), int(nz[1].max()) + 1]

    def edge_need(self, edge=3, step=0.3):
        """Bounds the window should grow to when water came within `edge` cells of its border, or None."""
        if self.bbox is None:
            return None
        j0, j1, i0, i1 = self.bbox
        if j0 > edge and i0 > edge and j1 < self.ny - edge and i1 < self.nx - edge:
            return None
        x0, y0 = self.x0 + i0 * self.dx, self.y0 + j0 * self.dx
        x1, y1 = self.x0 + i1 * self.dx, self.y0 + j1 * self.dx
        return (
            x0 - step if i0 <= edge else self.x0,
            y0 - step if j0 <= edge else self.y0,
            x1 + step if i1 >= self.nx - edge else self.x0 + self.nx * self.dx,
            y1 + step if j1 >= self.ny - edge else self.y0 + self.ny * self.dx,
        )

    # ------------------------------------------------------------------ input
    def cell(self, x, y):
        return int(math.floor((y - self.y0) / self.dx)), int(math.floor((x - self.x0) / self.dx))

    def open_near(self, x, y, reach=0.06):
        """The open cell at (x, y), or the nearest open one within reach (m); None if there is none."""
        j, i = self.cell(x, y)
        if 0 <= j < self.ny and 0 <= i < self.nx and self.open[j, i]:
            return j, i
        k = int(math.ceil(reach / self.dx))
        j0, j1, i0, i1 = max(0, j - k), min(self.ny, j + k + 1), max(0, i - k), min(self.nx, i + k + 1)
        if j1 <= j0 or i1 <= i0:
            return None
        sub = self.open[j0:j1, i0:i1]
        if not sub.any():
            return None
        J, I = np.nonzero(sub)
        d2 = (J + j0 - j) ** 2 + (I + i0 - i) ** 2
        n = int(np.argmin(d2))
        if d2[n] > k * k:
            return None
        return int(J[n] + j0), int(I[n] + i0)

    _disc = None

    def dump(self, x, y, liters, radius=0.01):
        """Put liters as a uniform column on the open cells of a disc of radius (m) at (x, y) (at least the nearest open cell).
        Returns the (window, mask) written, or None when no open cell is near."""
        c = self.open_near(x, y)
        if c is None:
            return None
        j, i = c
        k = max(0, int(math.ceil(radius / self.dx)))
        j0, j1, i0, i1 = max(0, j - k), min(self.ny, j + k + 1), max(0, i - k), min(self.nx, i + k + 1)
        W = (slice(j0, j1), slice(i0, i1))
        # A stationary outlet usually hits the same small disc. Include
        # the exact live openings, even when the grid dimensions agree.
        key = (j, i, j0, j1, i0, i1, self.dx, radius, self.open[W].tobytes())
        if self._disc is None or self._disc[0] != key:
            Y, X = np.mgrid[j0:j1, i0:i1]
            m = (((X - i) ** 2 + (Y - j) ** 2) * self.dx**2 <= max(radius, 0.5 * self.dx) ** 2) & self.open[W]
            m[j - j0, i - i0] = True
            self._disc = key, m.copy(), int(m.sum()) * self.dx**2
        else:
            m = self._disc[1].copy()
        amount = liters * 1e-3 / self._disc[2]
        self.h[W][m] += amount
        self._last_drop = W, self._disc[1], amount
        self.added += liters * 1e-3
        b = self.bbox
        self.bbox = [j0, j1, i0, i1] if b is None else [min(b[0], j0), max(b[1], j1), min(b[2], i0), max(b[3], i1)]
        self.asleep = False
        return W, m

    _last_drop = _prepared = None

    def _flow_key(self, h, dt):
        arrays = h, self.ab, self.z, self.hs, self.cap, self.open
        return (
            self.dx,
            self.fr,
            self.cfl,
            self.dmin_dt,
            dt,
            tuple(self.bbox),
            tuple((a.shape, a.dtype, a.tobytes()) for a in arrays),
        )

    def _prepare_flow(self, dt):
        """Off the liquid tick, solve one candidate using the last drop.
        Read geometry synchronously, write only private depth arrays.
        """
        self._prepared = None
        # Keep at most one small candidate (~230 KiB for 64 by 64).
        # A window that may grow is best solved at its normal deadline.
        if self.asleep or self.bbox is None or self.h.size > 4096 or self.edge_need() is not None:
            return
        h, ab = self.h.copy(), self.ab.copy()
        if self._last_drop is not None:
            region, mask, amount = self._last_drop
            h[region][mask] += amount
        key = self._flow_key(h, dt)
        result = _flow(
            h, ab, self.z, self.hs, self.cap, self.open, self.dx, self.fr, self.cfl, self.dmin_dt, dt, 1000, *self.bbox
        )
        self._prepared = key, h, ab, result

    # ------------------------------------------------------------------ dynamics
    def step(self, dt, max_sub=1000):
        """Advance dt seconds with limited sub-steps. Returns the number of sub-steps (0 when asleep)."""
        candidate = self._prepared
        self._prepared = self._last_drop = None
        if self.asleep or self.bbox is None:
            self.t += dt
            return 0
        # Transfers, wiping, geometry edits or a different time budget
        # invalidate the private result. Always keep the live array objects.
        if candidate is not None and max_sub == 1000 and self._flow_key(self.h, dt) == candidate[0]:
            self.h[:] = candidate[1]
            self.ab[:] = candidate[2]
            n, j0, j1, i0, i1 = candidate[3]
        else:
            n, j0, j1, i0, i1 = _flow(
                self.h,
                self.ab,
                self.z,
                self.hs,
                self.cap,
                self.open,
                self.dx,
                self.fr,
                self.cfl,
                self.dmin_dt,
                dt,
                int(max_sub),
                *self.bbox,
            )
        self.t += dt
        self.nsub += n
        if n > 0:
            asleep, top, bottom, left, right = _extent(self.h, self.ab, self.hs, j0, j1, i0, i1)
            self.bbox = [top, bottom, left, right] if top < bottom else None
            self.asleep = asleep or self.bbox is None
        return n

    def evaporate(self, m_per_s, dt):
        """Evaporation from the wet surface (standing film first, then what a rug holds), m of water per second."""
        if self.bbox is None or m_per_s <= 0:
            return 0.0
        j0, j1, i0, i1 = self.bbox
        W = (slice(j0, j1), slice(i0, i1))
        h, ab = self.h[W], self.ab[W]
        wet = (h > 0) | (ab > 0)
        e = m_per_s * dt
        v0 = float(h.sum() + ab.sum())
        th = np.minimum(h, e)
        h -= th
        ab -= np.minimum(ab, np.where(wet, e - th, 0.0))
        h[h < 1e-12] = 0.0
        ab[ab < 1e-12] = 0.0
        gone = (v0 - float(h.sum() + ab.sum())) * self.dx**2
        self.added -= gone
        return gone

    # ------------------------------------------------------------------ outputs
    def volume(self):
        """(standing m^3, absorbed m^3, net m^3 put in: dumped minus taken out and evaporated; standing + absorbed equals it to rounding)."""
        return float(self.h.sum()) * self.dx**2, float(self.ab.sum()) * self.dx**2, self.added

    def _w(self):
        j0, j1, i0, i1 = self.bbox
        return (slice(j0, j1), slice(i0, i1))

    def _refresh(self):
        """Per-cell wet friction (nan: dry or unchanged) and the wet flag, read by the contact hook. Called after every change."""
        mu = np.full((self.ny, self.nx), np.nan)
        old_mu = getattr(self, "mu", None)
        self.wet = reduced = False
        if self.bbox is not None:
            same = old_mu is not None and old_mu.shape == mu.shape
            self.wet, reduced = _film(mu, old_mu if same else mu, self.h, self.mat, _LUT_MU, self.min_film, *self.bbox)
            reduced = reduced or (self.wet and not same)
        self.mu = mu
        if reduced and old_mu is not None:
            from robocare.physics import wet

            wet.film_changed(self, old_mu)

    def mu_wet_at(self, xyz):
        """Wet friction under contact points xyz (n, 3): the cell's mu_wet where its film is deeper than min_film and the point is within
        2 cm of the surface; nan elsewhere (dry, rug, blocked, off the grid)."""
        p = np.asarray(xyz, float).reshape(-1, 3)
        i = np.floor((p[:, 0] - self.x0) / self.dx).astype(int)
        j = np.floor((p[:, 1] - self.y0) / self.dx).astype(int)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        out = np.full(len(p), np.nan)
        k = np.flatnonzero(ok)
        if len(k):
            jj, ii = j[k], i[k]
            near = np.abs(p[k, 2] - self.z[jj, ii]) < 0.02
            out[k[near]] = self.mu[jj[near], ii[near]]
        return out

    def apply_wet_friction(self, model, data, others=()):
        """Contact hook body (robocare.physics.wet): mu = min(mu_pair, mu_wet) for contacts touching a wettable floor geom inside the film.
        Writes both sliding coefficients (friction[0:2]; torsion and rolling unchanged). Returns the number of contacts changed."""
        if not self.wet or data.ncon == 0:
            return 0
        con = data.contact
        g = con.geom
        if not others and type(self) is SpillGrid and "mu_wet_at" not in vars(self):
            from robocare import acceleration

            native = acceleration.current()
            if native is not None:
                return native.wet_contacts(
                    g, con.pos, con.friction, self.gmask.view(np.uint8), self.z, self.mu, self.x0, self.y0, self.dx
                )
        # Include a grid only where its own wettable geom mask and film both apply. A dry cell
        # (NaN) in one room must not erase another room's cap. Never multiply friction reductions.
        valid = g >= 0
        ids = np.maximum(g, 0)
        cap = np.full(len(g), np.nan)
        for grid in (self, *others):
            wet = grid.gmask[ids] & valid
            sel = np.flatnonzero(wet[:, 0] | wet[:, 1])
            if len(sel):
                cap[sel] = np.fmin(cap[sel], grid.mu_wet_at(con.pos[sel]))
        f = con.friction
        idx = np.flatnonzero(np.isfinite(cap) & ((cap < f[:, 0]) | (cap < f[:, 1])))
        if len(idx):
            f[idx, :2] = np.minimum(f[idx, :2], cap[idx, None])
        return int(len(idx))

    def components(self):
        """Connected regions of cells holding any water (4-connected; every drop belongs to one, so the patches' litres add up to the
        grid's volume). Returns (labels (ny, nx) int32 with 1..n, n)."""
        from scipy import ndimage

        if self.bbox is None:
            return np.zeros((self.ny, self.nx), np.int32), 0
        W = self._w()
        wet = (self.h[W] > 0) | (self.ab[W] > 0)
        sub, n = ndimage.label(wet)
        lab = np.zeros((self.ny, self.nx), np.int32)
        lab[W] = sub
        return lab, int(n)

    def take(self, mask, liters):
        """Remove liters (at most what is there) from the cells of mask (standing water and what rugs hold, in proportion).
        Returns the litres removed."""
        v = self.h[mask] + self.ab[mask]
        tot = float(v.sum()) * self.dx**2 * 1e3
        if tot <= 0 or liters <= 0:
            return 0.0
        f = min(1.0, liters / tot)
        if f >= 1.0:
            self.h[mask] = 0.0
            self.ab[mask] = 0.0
        else:
            self.h[mask] *= 1.0 - f
            self.ab[mask] *= 1.0 - f
        self.added -= tot * f * 1e-3
        self._refresh()  # A wipe can precede both a contact and the next scheduled field update.
        if f < 1.0:
            self.asleep = False if (self.h[mask] > self.hs[mask] + 2e-5).any() else self.asleep
        return tot * f

    # ------------------------------------------------------------------ snapshot
    def state(self):
        return dict(
            x0=self.x0,
            y0=self.y0,
            nx=self.nx,
            ny=self.ny,
            dx=self.dx,
            zf=self.zf,
            mat=self.mat.copy(),
            z=self.z.copy(),
            sg=self.sg.copy(),
            h=self.h.copy(),
            ab=self.ab.copy(),
            lab=self.lab.copy(),
            added=self.added,
            t=self.t,
            nsub=self.nsub,
            asleep=self.asleep,
            bbox=None if self.bbox is None else list(self.bbox),
        )

    @classmethod
    def from_state(cls, model, data, st, **kw):
        g = cls.__new__(cls)
        g.model, g.data = model, data
        g.zf, g.dx = float(st["zf"]), float(st["dx"])
        g.dx_big, g.big_m2, g.max_m2 = (
            float(kw.get("dx_big", 0.02)),
            float(kw.get("big_m2", 1.0)),
            float(kw.get("max_m2", 40.0)),
        )
        g.fr, g.cfl, g.dmin_dt = kw.get("fr", 1.2), kw.get("cfl", 0.5), kw.get("dmin_dt", 1e-3)
        g.wet_eps, g.min_film = kw.get("wet_eps", 1e-5), kw.get("min_film", 5e-5)
        g.overrides = dict(kw.get("overrides") or {})
        g.noblock = np.array(
            [model.body(int(model.geom_bodyid[q])).name.startswith(NOBLOCK_PREFIXES) for q in range(model.ngeom)], bool
        )
        g.x0, g.y0, g.nx, g.ny = float(st["x0"]), float(st["y0"]), int(st["nx"]), int(st["ny"])
        for k in ("mat", "z", "sg", "h", "ab", "lab"):
            setattr(g, k, np.array(st[k]))
        g.added, g.t, g.nsub, g.asleep = float(st["added"]), float(st["t"]), int(st["nsub"]), bool(st["asleep"])
        g.bbox = None if st["bbox"] is None else list(st["bbox"])
        g._luts()
        g._refresh()
        return g
