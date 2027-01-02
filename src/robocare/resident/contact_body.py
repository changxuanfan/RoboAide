"""The resident's collision geoms: combinations of capsules and ellipsoids fitted to the skin (the Anny body mesh of
src/robocare/resident/body_model.py), in place of the 17 coarse capsules.

Why: the 17 capsules (Human._fit_capsules) are meant for geometric distances: the hand is one thin capsule through the palm with no
fingers, the trunk three crosswise capsules, the foot one slanted capsule, off from the skin by several centimetres. Here every bone
gets 1-3 primitives fitted to the patch of skin it "dominates" (the bone with the largest skin weight):

    trunk, pelvis, head        ellipsoids (flat cross-section, narrowing up and down; ellipsoids fit better than capsules)
    neck, upper arm, forearm,  capsules (two segments of different thickness, following the taper of the limb)
    thigh, lower leg
    palm                       ellipsoid; one capsule per metacarpal and per phalanx
    foot                       two or three ellipsoids plus a capsule (heel, arch, forefoot and toes)

The fit is done in the rest pose (A pose): each primitive hangs on its own bone and follows it when the pose changes; the skin follows
several bones by linear blending, so where joints bend a lot (back of the knee, crook of the elbow) the deviation is larger than at
rest; measure() can measure in any pose.

Deviations (returned by measure, in metres):
    inside    signed distance from the skin vertices to the surface of the union of geoms: positive = skin outside the geoms (not
              covered), negative = skin inside the geoms (geoms bulging beyond the skin)
    outside   how far sample points on the union's surface stick out of the skin (only those sticking out; dents into the skin are
              already measured by inside)
Grouped by part: torso (pelvis, spine, clavicle, shoulder, neck, head), limbs (upper arm, forearm, thigh, lower leg), hands
(wrist, metacarpals, fingers), feet.

Use (before building the model):
    from robocare.resident import contact_body
    contact_body.install(human)          # human.body_xml() then has these geoms (and the self-collision proxies),
                                         # not colliding by default (contype=conaffinity=0)
    model, data = build(scene, [human])
    ... robocare.resident.body.Body(model, data, human) switches them on (contact parameters: apply_contact)

The fitted shapes are stored in src/robocare/resident/data/contact_shapes.json with the hash of the body mesh they belong to (published data under version control, not a cache; see SHAPES).
"""

import hashlib
import json
import os
import weakref

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

from robocare import acceleration, paths

# Published data, not a cache: the fitted shapes are part of the resident (the openings and the settled room were made with exactly these).
# Refitting from the current code does not reproduce them (a fresh fit in another checkout gave seated shapes centimetres away and
# the wheelchair opening blew up), so the file is tracked in git and only written when a part is missing for a new body mesh.
# One file, three parts: "rest" (fit), "seated" (fit_sit), "palm_pads" (palm_pads), each with the version of its fitting method; the
# key "body_hash" (_skin_hash) says which body mesh they were fitted to. A part is used only when the hash and its version match.
SHAPES = os.path.join(paths.PACKAGE, "resident", "data", "contact_shapes.json")


# Further bodies (household members) and the S01 tight set: one file, one row per body, keyed by the body's quantized hash
# (and "s01_tight"). The published rows are read only; a part missing for a new body is fitted once and stored in the user cache
# (DERIVED: read-modify-write under a lock, atomic replace), never in the package.
BODIES = os.path.join(paths.PACKAGE, "resident", "data", "contact_shapes_bodies.json")
DERIVED = os.path.join(paths.USER_CACHE, "resident", "contact_shapes_bodies.json")


def _read(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def body_record(key):
    """The published row of a household member (its quantized hash) or of the tight set ("s01_tight"), or None."""
    return _read(BODIES).get(key)


# The resident's pressure pads replace his symmetric baseline pads when enabled. The older indexed trims
# apply only to unblended bones. Both forms of override are keyed to the fitted anatomy.
TIGHT_SET = "s01_tight"


def _tight_overrides(human):
    if not TIGHT_SET:
        return {}
    rec = body_record(TIGHT_SET)
    if rec is None:
        return {}
    try:
        if _files(human)[0] != SHAPES:  # another body (a household member): not his shapes
            return {}
        if rec.get("body_qhash") != _skin_qhash(human):  # an older elder fit can refer to different blocks by index
            return {}
    except Exception:
        return {}
    return rec.get("geoms", {})


class UnpublishedBody(RuntimeError):
    """A body mesh with no published contact shapes, where fitting was not asked for."""


# The exact hash (_skin_hash) also sees floating-point noise: anny builds its model data into ~/.cache/anny on first use, and
# the last bits depend on the thread count of that build (meshes differ by at most ~5e-14 m). Bodies are therefore identified
# by the quantized hash (_skin_qhash: vertices and bone heads rounded to a 2**-17 m grid, about 7.6 micrometres). The step is a
# power of two because bone heads sit on round decimal values: with a decimal step (1e-5) some of them fall exactly half way
# between two grid points, and noise flips their rounding. The published S01 file keeps its exact hash from the machine it was
# fitted on; this table gives its quantized hash, the same for anny caches built with 8 and with 24 threads.
PUBLISHED_QHASH = {"b6387f40930a51e6": "4fc75b6c621875a7"}
Q_STEP_M = 2.0**-17


def _skin_qhash(human):
    h = hashlib.sha256()
    for a in (np.asarray(human.Vf)[: len(human.V)], human.heads):
        h.update(np.ascontiguousarray(np.round(np.asarray(a, float) / Q_STEP_M)).astype(np.int64).tobytes())
    h.update(str(VERSION).encode())
    return h.hexdigest()[:16]


def _files(human):
    """(where to read, where to write) for this body: (SHAPES, None), the S01 resident's published file, when the body matches it
    (exact hash, quantized hash, or a declared compatible hash), otherwise (BODIES, <quantized hash>) twice, its row of
    contact_shapes_bodies.json. The published S01 file is never written from here."""
    skin_hash, qhash = _skin_hash(human), _skin_qhash(human)
    if os.path.exists(SHAPES):
        with open(SHAPES) as f:
            published = json.load(f).get("body_hash")
        if (
            published == skin_hash
            or PUBLISHED_QHASH.get(published) == qhash
            or (published, skin_hash) in getattr(human, "compatible_contact_fits", ())
        ):
            return SHAPES, None
    return (BODIES, qhash), (BODIES, qhash)


def _stored(human, part, version):
    """The stored part ("rest" | "seated" | "palm_pads", a dict with version, bones, ...) for this body mesh and this version of the
    method; otherwise None."""
    where, _ = _files(human)
    if where == SHAPES:
        if not os.path.exists(SHAPES):
            return None
        with open(SHAPES) as f:
            rec = json.load(f)
    else:
        rec = body_record(where[1]) or {}
    got = rec.get(part)
    if got and got.get("version") == version:
        return got
    # Fitting a new body is the only operation that may read unpublished parts. A stale local fit, even one keyed to the
    # right body and method, must never replace the shapes used to settle a published opening.
    if where != SHAPES and getattr(human, "allow_contact_fit", False):
        got = _read(DERIVED).get(where[1], {}).get(part)
        if got and got.get("version") == version:
            return got
    return None


def _may_fit(human, part):
    """Fitting is allowed only for a body declared new (human.allow_contact_fit = True: a household member being made). Any other
    body without published shapes is an error: for the S01 resident it means the environment produces a different body mesh than
    the one the published shapes were fitted to (package versions), and a silent refit would change S01."""
    if not getattr(human, "allow_contact_fit", False):
        raise UnpublishedBody(
            f"no published contact shapes ({part}) for body mesh {_skin_qhash(human)} (prefix {human.prefix!r}); the S01 resident's "
            f"published shapes are for {json.load(open(SHAPES)).get('body_hash') if os.path.exists(SHAPES) else None}. Check the "
            f"environment (torch / anny / numpy versions) instead of refitting; a new body sets human.allow_contact_fit = True"
        )


def _store(human, part, value):
    """Store one fitted part of this body in the user cache's row file (read-modify-write, atomic replace). Never a published file."""
    import fcntl
    import tempfile

    _, where = _files(human)
    if where is None:
        raise RuntimeError(
            "refusing to rewrite the published S01 contact shapes (src/robocare/resident/data/contact_shapes.json)"
        )
    key = where[1]
    os.makedirs(os.path.dirname(DERIVED), exist_ok=True)
    lock = os.path.join(
        tempfile.gettempdir(), "robocare-contact-shapes-" + hashlib.sha256(DERIVED.encode()).hexdigest()[:12] + ".lock"
    )
    with open(lock, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)  # several household builds may add bodies at once
        derived = _read(DERIVED)
        rec = derived.get(key) or {"body_qhash": key, "body_hash": _skin_hash(human), "prefix": human.prefix}
        rec[part] = value
        derived[key] = rec
        tmp = DERIVED + f".{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(dict(sorted(derived.items())), f)
        os.replace(tmp, DERIVED)


def publish_row(human):
    """Publish the member's contact parts as loaded by the fit, keeping published parts of the requested version.
    Returns the row key. Used by `python -m robocare.resident.household fit`."""
    _, where = _files(human)
    if where is None:
        raise RuntimeError("the S01 resident's shapes are published in contact_shapes.json, not as a row")
    key = where[1]
    rows = _read(BODIES)
    rec = rows.setdefault(key, dict(body_qhash=key, body_hash=_skin_hash(human), prefix=human.prefix))
    for part, version in (
        ("rest", VERSION),
        ("seated", SIT_VERSION),
        ("palm_pads", PALM_VERSION),
        ("self_contact", human.self_contact["version"]),
    ):
        fitted = _stored(human, part, version)
        if fitted is None:
            raise RuntimeError(f"no fitted {part} for row {key} to publish")
        rec[part] = fitted
    tmp = BODIES + f".{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(dict(sorted(rows.items())), f)
    os.replace(tmp, BODIES)
    return key


# Bump when the fitting method changes. Version 7 bounds the shape by its own segment and includes fitted bearing pads.
VERSION = 7

# Primitives per bone. c = capsule, e = ellipsoid. Bones not listed (clavicle, shoulder) get no geoms: the skin they dominate is
# only a few vertices, covered by the trunk and the upper arm.
SPEC = [
    (r"^head$", "eee"),
    (r"^neck01$", "c"),
    (r"^spine01$", "eee"),
    (r"^spine03$", "ee"),
    (r"^spine05$", "ee"),
    (r"^root$", "e"),
    (r"^upperarm01\.", "cc"),
    (r"^lowerarm01\.", "cc"),
    (r"^wrist\.", "e"),
    (r"^metacarpal\d\.", "c"),
    (r"^finger\d-\d\.", "c"),
    (r"^upperleg01\.", "cce"),
    (r"^lowerleg01\.", "cc"),
    (r"^foot\.", "eec"),
]
GROUPS = [
    ("hands", (r"^wrist\.", r"^metacarpal", r"^finger")),
    ("feet", (r"^foot\.",)),
    ("limbs", (r"^upperarm01\.", r"^lowerarm01\.", r"^upperleg01\.", r"^lowerleg01\.")),
    ("torso", (r"^root$", r"^spine", r"^clavicle", r"^shoulder01", r"^neck01$", r"^head$")),
]
LIMIT_M = {
    "torso": 0.015,
    "limbs": 0.015,
    "hands": 0.010,
    "feet": 0.010,
}  # acceptance: trunk and limbs 1.5 cm, hands and feet 1 cm
MIN_RADIUS = 0.004


def group_of(bone):
    import re

    for g, pats in GROUPS:
        if any(re.search(p, bone) for p in pats):
            return g
    return "torso"


# ---------------------------------------------------------------- signed distances
def sd_capsule(P, a, b, r):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1) - r


def sd_ellipsoid_approx(P, c, Rm, s):
    """Approximation accurate enough near the surface (Quilez): k0 (k0 - 1) / k1. Used for fitting."""
    q = (P - c) @ Rm
    k0 = np.linalg.norm(q / s, axis=1)
    k1 = np.linalg.norm(q / (s * s), axis=1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-12)


def sd_ellipsoid(P, c, Rm, s, iters=64):
    """Exact signed distance from points to the ellipsoid surface (bisection on t: x_i = s_i^2 y_i / (t + s_i^2)). Used for measuring
    deviations."""
    y = (P - c) @ Rm
    s2 = s * s
    f = lambda t: (((s * y) / (t[:, None] + s2)) ** 2).sum(1) - 1.0
    inside = f(np.zeros(len(y))) < 0
    lo = np.where(inside, -s2.min() + 1e-12, 0.0)
    hi = np.where(inside, 0.0, np.linalg.norm(y, axis=1) * s.max() + 1e-9)
    for _ in range(iters):
        mid = (lo + hi) / 2
        g = f(mid)
        lo = np.where(g > 0, mid, lo)
        hi = np.where(g > 0, hi, mid)
    t = (lo + hi) / 2
    x = s2 * y / (t[:, None] + s2)
    d = np.linalg.norm(x - y, axis=1)
    return np.where(inside, -d, d)


def prim_sd(P, prim, exact=True):
    if prim["type"] == "capsule":
        return sd_capsule(P, np.asarray(prim["a"]), np.asarray(prim["b"]), prim["r"])
    # primitives used repeatedly in fitting carry their rotation matrix (from_quat took 30% of the seated fit's time)
    Rm = prim.get("_Rm")
    if Rm is None:
        Rm = R.from_quat(prim["quat"], scalar_first=True).as_matrix()
    f = sd_ellipsoid if exact else sd_ellipsoid_approx
    return f(P, np.asarray(prim["c"]), Rm, np.asarray(prim["size"]))


def prim_surface(prim, n=400, rng=None):
    """Roughly uniform sample points on the primitive's surface (local coordinates)."""
    rng = rng or np.random.default_rng(0)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    if prim["type"] == "capsule":
        a, b, r = np.asarray(prim["a"]), np.asarray(prim["b"]), prim["r"]
        L = np.linalg.norm(b - a)
        k = max(int(n * L / (L + 2 * r)), 0)
        ax = (b - a) / max(L, 1e-12)
        side = u[:k] - (u[:k] @ ax)[:, None] * ax
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
        t = rng.uniform(0, 1, k)[:, None]
        cyl = a + t * (b - a) + r * side
        caps = u[k:] * r + np.where(((u[k:] @ ax) > 0)[:, None], b, a)
        return np.vstack([cyl, caps])
    Rm = R.from_quat(prim["quat"], scalar_first=True).as_matrix()
    return np.asarray(prim["c"]) + (u * np.asarray(prim["size"])) @ Rm.T


# ---------------------------------------------------------------- parametrization
def _pack(prim):
    if prim["type"] == "capsule":
        return np.r_[prim["a"], prim["b"], np.log(prim["r"])]
    return np.r_[prim["c"], R.from_quat(prim["quat"], scalar_first=True).as_rotvec(), np.log(prim["size"])]


def _unpack(kind, x):
    if kind == "c":
        return dict(type="capsule", a=x[0:3], b=x[3:6], r=float(np.exp(x[6])))
    rot = R.from_rotvec(x[3:6])
    return dict(
        type="ellipsoid", c=x[0:3], quat=rot.as_quat(scalar_first=True), size=np.exp(x[6:9]), _Rm=rot.as_matrix()
    )


def _init(kind, V):
    c = V.mean(0)
    U, S, Wt = np.linalg.svd(V - c, full_matrices=False)
    axes = Wt  # rows are the principal axes
    proj = (V - c) @ axes.T
    if kind == "c":
        ax = axes[0]
        t = proj[:, 0]
        radial = np.linalg.norm(proj[:, 1:], axis=1)
        r = max(float(np.median(radial)), MIN_RADIUS * 2)
        lo, hi = np.percentile(t, 2) + r, np.percentile(t, 98) - r
        if hi < lo:
            lo = hi = (lo + hi) / 2
        return dict(type="capsule", a=c + ax * lo, b=c + ax * hi, r=r)
    size = np.maximum(np.percentile(np.abs(proj), 97, axis=0), 0.006)
    Rm = axes.T.copy()
    if np.linalg.det(Rm) < 0:
        Rm[:, 2] *= -1
    return dict(type="ellipsoid", c=c, quat=R.from_matrix(Rm).as_quat(scalar_first=True), size=size)


def _clusters(V, k, seed=0):
    """Initial values by cutting into k pieces along the principal axis (more stable than k-means: limbs are elongated)."""
    if k == 1:
        return [V]
    c = V.mean(0)
    ax = np.linalg.svd(V - c, full_matrices=False)[2][0]
    t = (V - c) @ ax
    edges = np.quantile(t, np.linspace(0, 1, k + 1))
    return [V[(t >= edges[i]) & (t <= edges[i + 1])] for i in range(k)]


# ---------------------------------------------------------------- skin
_CAV_CHUNK = 16  # vertices per batch of rays
_CAV_CELL = 0.03  # m: grid the rays' origins are ordered by, so that a batch covers a small region
_CAV_MARGIN = 1e-4  # m: a triangle is tested only when its box comes this close to a batch's box of ray segments


def _cavity(V, F, N, sel, reach=0.06):
    """Vertices inside cavities such as mouth, nostrils and ear canals: a ray cast outward along the normal hits skin again within
    6 cm. Only for sel (the head); gaps between fingers and the armpits do not count.
    The rays are cast in batches of neighbouring vertices, each against the triangles whose box meets the box of the batch's ray
    segments (a hit lies on the segment and in the triangle, so no other triangle can be hit); each ray and triangle are tested with
    the same arithmetic as when every ray met every triangle."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    lo, hi = V[sel].min(0) - reach, V[sel].max(0) + reach
    near = ((np.minimum(np.minimum(A, B), C) <= hi) & (np.maximum(np.maximum(A, B), C) >= lo)).all(1)
    A, B, C = A[near], B[near], C[near]
    tlo, thi = np.minimum(np.minimum(A, B), C), np.maximum(np.maximum(A, B), C)
    e1, e2 = B - A, C - A
    hit = np.zeros(len(sel), bool)
    cell = np.floor((V[sel] - V[sel].min(0)) / _CAV_CELL).astype(np.int64)
    order = np.lexsort((cell[:, 2], cell[:, 1], cell[:, 0]))
    for k0 in range(0, len(sel), _CAV_CHUNK):
        pos = order[k0 : k0 + _CAV_CHUNK]
        idx = sel[pos]
        o2 = V[idx] + N[idx] * 1e-4
        end = o2 + N[idx] * reach
        blo, bhi = np.minimum(o2, end).min(0) - _CAV_MARGIN, np.maximum(o2, end).max(0) + _CAV_MARGIN
        tri = np.flatnonzero(((tlo <= bhi) & (thi >= blo)).all(1))
        if not tri.size:
            continue
        At, e1t, e2t = A[tri], e1[tri], e2[tri]
        o = V[idx][:, None, :] + N[idx][:, None, :] * 1e-4
        d = np.broadcast_to(N[idx][:, None, :], (len(idx), len(At), 3))
        p = np.cross(d, e2t[None])
        det = np.einsum("ijk,jk->ij", p, e1t)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - At[None]
        u = np.einsum("ijk,ijk->ij", tv, p) * inv
        q = np.cross(tv, e1t[None])
        v = np.einsum("ijk,ijk->ij", d, q) * inv
        t = np.einsum("jk,ijk->ij", e2t, q) * inv
        h = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-3) & (t < reach)
        hit[pos] = h.any(1)
    return sel[hit]


def skin_surface(human):
    """Body mesh (no eyeballs, no clothes): vertices (rest pose), triangles, vertex normals, the skin weights of each vertex.
    used = vertices of the outer surface (referenced by faces and not inside cavities such as mouth, nostrils or ear canals)."""
    cached = getattr(human, "_skin_surface", None)
    if cached is not None:
        return cached
    from .body_model import _anny

    nb = len(human.V)
    # faces of the whole body mesh (not hidden by clothes or shoes: the geoms fit the body under the clothes)
    Q = _anny().faces.numpy()
    F = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    F = F[(F < nb).all(1)]
    used = np.unique(F)
    V = np.asarray(human.Vf)[:nb]
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    W = np.asarray(human.W)
    head = np.intersect1d(np.nonzero(W.argmax(1) == human.idx("head"))[0], used)
    cav = _cavity(V, F, n, head)
    out = dict(V=V, F=F, N=n, used=np.setdiff1d(used, cav), cavity=cav, W=W)
    human._skin_surface = out
    return out


def _skin_hash(human):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.asarray(human.Vf)[: len(human.V)], dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(human.heads, dtype=np.float32).tobytes())
    h.update(str(VERSION).encode())
    return h.hexdigest()[:16]


class _SkinTree:
    """Nearest-neighbour queries on the skin surface: vertices plus triangle centroids with normals, to tell whether a point is
    outside or inside the skin."""

    def __init__(self, V, F, N, vmask=None):
        """vmask: use only these vertices (and triangles with all three vertices in it); the seated fit drops the skin of
        non-adjacent parts this way."""
        if vmask is not None:
            F = F[vmask[F].all(1)]
        cen = V[F].mean(1)
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        self.V, self.F = V, F
        self.P = np.vstack([V if vmask is None else V[vmask], cen])
        self.N = np.vstack([N if vmask is None else N[vmask], fn])
        self.tree = cKDTree(self.P)

    def outside(self, Q):
        """How far Q sticks out of the skin (0 when inside)."""
        d, i = self.tree.query(Q)
        s = np.einsum("ij,ij->i", Q - self.P[i], self.N[i])
        return np.where(s > 0, d, 0.0)

    def winding(self, Q, chunk=64):
        """Generalised winding number of the skin triangles about each point of Q (about 1 inside the body, 0 outside; robust to the
        small openings of the mesh): the sum of the triangles' signed solid angles / 4 pi (Van Oosterom & Strackee 1983)."""
        A, B, C = (self.V[self.F[:, k]] for k in range(3))
        out = np.empty(len(Q))
        for s in range(0, len(Q), chunk):
            q = Q[s : s + chunk, None, :]
            a, b, c = A[None] - q, B[None] - q, C[None] - q
            la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
            num = np.einsum("pfi,pfi->pf", a, np.cross(b, c))
            den = (
                la * lb * lc
                + np.einsum("pfi,pfi->pf", a, b) * lc
                + np.einsum("pfi,pfi->pf", b, c) * la
                + np.einsum("pfi,pfi->pf", c, a) * lb
            )
            out[s : s + chunk] = 2.0 * np.arctan2(num, den).sum(1) / (4 * np.pi)
        return out

    def outside_checked(self, Q, depth=0.003):
        """outside(), with every point judged more than `depth` outside checked by its winding number: the nearest surface point's
        normal misjudges points deep in the body whose nearest skin is a facing surface across a fold (the inner upper arm seen
        from inside the infant's chest read as 49 mm outside); those count as inside."""
        o = self.outside(Q)
        k = np.nonzero(o > depth)[0]
        if len(k):
            w = self.winding(Q[k])
            o[k[np.abs(w) > 0.5]] = 0.0
        return o


# ---------------------------------------------------------------- fitting
_U = np.random.default_rng(1).normal(size=(160, 3))
_U /= np.linalg.norm(_U, axis=1, keepdims=True)


def _surface_probe(p):
    if p["type"] == "capsule":
        a, b, r = p["a"], p["b"], p["r"]
        return np.vstack([a + _U * r, b + _U * r, (a + b) / 2 + _U * r])
    Rm = p.get("_Rm")
    if Rm is None:
        Rm = R.from_quat(p["quat"], scalar_first=True).as_matrix()
    return p["c"] + (_U * p["size"]) @ Rm.T


def _optimize(
    prims, kinds, Vfit, tree, fixed, rounds=3, weight_out=3.0, extra=(), max_nfev=None, max_aspect=None, support=None
):
    """Optimize several primitives together: the distance from Vfit to the union of "these + the fixed neighbours" as small as
    possible (large deviations weighted up round by round), with no surface sticking out of the skin.
    extra: other poses [(this bone's skin vertices taken back to rest coordinates, that pose's skin tree, (R, p, head))], which
    must also fit and not stick out (without neighbours)."""
    sizes = [7 if k == "c" else 9 for k in kinds]
    fixed = [
        dict(q, _Rm=R.from_quat(q["quat"], scalar_first=True).as_matrix()) if q["type"] == "ellipsoid" else q
        for q in fixed
    ]
    x = np.concatenate([_pack(p) for p in prims])
    fixed_sd = np.min([prim_sd(Vfit, q, exact=False) for q in fixed], axis=0) if fixed else np.full(len(Vfit), np.inf)
    w = np.ones(len(Vfit))

    def unpack(x):
        out, i = [], 0
        for k, n in zip(kinds, sizes):
            out.append(_unpack(k, x[i : i + n]))
            i += n
        return out

    def union(ps):
        return np.minimum(np.min([prim_sd(Vfit, p, exact=False) for p in ps], axis=0), fixed_sd)

    wx = [np.ones(len(e[0])) for e in extra]

    def residual(x):
        ps = unpack(x)
        res = [union(ps) * w]
        for (Ve, te, (Rb, pb, hb)), we in zip(extra, wx):
            res.append(np.min([prim_sd(Ve, p, exact=False) for p in ps], axis=0) * we)
            for p in ps:
                res.append(te.outside((_surface_probe(p) - hb) @ Rb.T + pb) * weight_out)
        # ellipsoid aspect ratio at most max_aspect (the approximate distance used for fitting badly underestimates very flat ellipsoids,
        # and the optimizer grows 4 x 231 mm "sheets" that pretend to cover the skin)
        if max_aspect:
            for p in ps:
                if p["type"] == "ellipsoid":
                    sz = np.asarray(p["size"])
                    res.append(
                        np.array([max(0.0, np.log(sz.max() / sz.min()) - np.log(max_aspect))])
                        * 0.05
                        * np.sqrt(len(Vfit))
                    )
        for p in ps:
            Q = _surface_probe(p)
            if fixed:  # surface points inside a neighbour's geom do not count as sticking out
                inside = np.min([prim_sd(Q, q, exact=False) for q in fixed], axis=0) < 0
                res.append(np.where(inside, 0.0, tree.outside(Q)) * weight_out)
            else:
                res.append(tree.outside(Q) * weight_out)
        return np.concatenate(res)

    # Restrict centres and both capsule endpoints to the skin belonging to this segment. The second pass and the sitting
    # fit include neighbouring skin in Vfit, but those neighbours can be far away when the joint bends.
    own = Vfit if support is None else support
    low, high = own.min(0) - MIN_RADIUS, own.max(0) + MIN_RADIUS
    max_radius = min(0.30, np.linalg.norm(high - low) / 2)
    lb, ub = [], []
    for k in kinds:
        lb.extend([*low, *low, np.log(0.003)] if k == "c" else [*low, *([-np.inf] * 3), *([np.log(0.003)] * 3)])
        ub.extend(
            [*high, *high, np.log(max_radius)] if k == "c" else [*high, *([np.inf] * 3), *([np.log(max_radius)] * 3)]
        )
    lb, ub = np.array(lb), np.array(ub)
    x = np.clip(x, lb + 1e-9, ub - 1e-9)
    for _ in range(rounds):
        x = least_squares(residual, x, method="trf", x_scale="jac", max_nfev=max_nfev or 40 * len(x), bounds=(lb, ub)).x
        # vertices with large deviation weigh more next round, pressing down the "largest deviation"
        w = 1.0 + (np.abs(union(unpack(x))) / 0.006) ** 2
        wx = [
            1.0 + (np.abs(np.min([prim_sd(e[0], p, exact=False) for p in unpack(x)], axis=0)) / 0.006) ** 2
            for e in extra
        ]
    ps = unpack(x)
    return ps, union(ps)


def _tolist(p):
    q = {
        k: (np.asarray(v).tolist() if isinstance(v, (np.ndarray, list, tuple)) else float(v))
        for k, v in p.items()
        if k != "type" and not k.startswith("_")
    }
    q["type"] = p["type"]
    if q["type"] == "capsule":
        q["r"] = max(q["r"], MIN_RADIUS)
    else:
        q["size"] = [max(s, MIN_RADIUS) for s in q["size"]]
    return q


def _as_np(p):
    return {k: (np.asarray(v, float) if isinstance(v, list) else v) for k, v in p.items()}


def _patch_init(P, N):
    """Grow a new ellipsoid from an uncovered patch of skin: centre one radius inward from the patch."""
    c = P.mean(0)
    ext = max(float(np.percentile(np.linalg.norm(P - c, axis=1), 90)), 0.01)
    n = N.mean(0)
    n /= max(np.linalg.norm(n), 1e-9)
    r = ext * 0.8
    U, S, Wt = np.linalg.svd(P - c, full_matrices=True)
    Rm = Wt.T.copy()
    if np.linalg.det(Rm) < 0:
        Rm[:, 2] *= -1
    return dict(
        type="ellipsoid",
        c=c - n * r,
        quat=R.from_matrix(Rm).as_quat(scalar_first=True),
        size=np.array([ext, ext, r]) + 0.003,
    )


MULTI_POSE = (
    None  # Fitting pelvis and legs to the sitting pose at the same time made the rest-pose deviations larger (trunk p98
)
#                     15.9, limbs 17.8 mm, over the limit) and below the seated pelvis it was even worse (geoms 19 mm under the skin).
#                     The linear blend skinning deformation at 86 deg hip flexion cannot be followed by rigid geoms, so it is off


def _pose_sets(human, skin, poses=None):
    """Pose and skinned skin of every bone in the given poses (default SIT of src/robocare/resident/body_model.py; poses = [(name,
    dict for human.set_pose), ...]). Computed with a temporary model holding only this person."""
    import mujoco

    from robocare.physics.model import build

    from .body_model import SIT

    poses = poses or [("sit", SIT)]
    model, data = build(dict(assets="", world=""), [human])
    F = skin["F"]
    out = []
    for name, pose in poses:
        human.reset_pose()
        human.set_pose(pose)
        mujoco.mj_kinematics(model, data)
        V = posed_skin(human, model, data, skin)
        n = np.zeros_like(V)
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        for k in range(3):
            np.add.at(n, F[:, k], fn)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        T = {
            human.labels[i]: (
                data.xmat[human.bid(human.labels[i])].reshape(3, 3).copy(),
                data.xpos[human.bid(human.labels[i])].copy(),
            )
            for i in human.kept
        }
        out.append(dict(name=name, V=V, tree=_SkinTree(V, F, n), T=T))
    human.reset_pose()
    return out


# at most this many extra ellipsoids on uncovered skin; 3 for bones not listed
EXTRA = [(r"^head$", 8), (r"^foot\.", 5), (r"^root$", 4), (r"^spine", 4)]


MIDLINE = r"^(root|spine\d+|neck\d+|head)$"  # midline bones: geoms symmetric about the sagittal plane (rest coordinates x = 0)
# primitives whose centre is closer than this to the sagittal plane are projected to be symmetric (otherwise they get a mirror partner)
SYM_CENTER_M = 0.003


def _sym_project(p):
    """Project a primitive straddling the sagittal plane to be symmetric in itself (absolute rest coordinates): centre x = 0; an
    ellipsoid gets one principal axis turned onto the x axis, a capsule's axis goes into the yz plane or along the x axis."""
    q = _as_np(dict(p))
    if q["type"] == "capsule":
        a, b = np.asarray(q["a"], float).copy(), np.asarray(q["b"], float).copy()
        ax = (b - a) / max(np.linalg.norm(b - a), 1e-12)
        if abs(ax[0]) > 0.7:  # crosswise: both ends symmetric about x = 0
            mid = (a + b) / 2
            half = abs(b[0] - a[0]) / 2
            mid[0] = 0.0
            a, b = mid - [half, 0, 0], mid + [half, 0, 0]
        else:
            a[0] = b[0] = 0.0
        q["a"], q["b"] = a, b
        return q
    Rm = R.from_quat(q["quat"], scalar_first=True).as_matrix()
    k = int(np.argmax(np.abs(Rm[0, :])))  # the principal axis closest to the x axis
    cols = [Rm[:, i] for i in range(3)]
    cols[k] = np.array([1.0, 0, 0]) * np.sign(Rm[0, k] or 1.0)
    others = [i for i in range(3) if i != k]
    u = cols[others[0]].copy()
    u[0] = 0.0
    u /= max(np.linalg.norm(u), 1e-12)
    cols[others[0]] = u
    cols[others[1]] = np.cross(cols[(others[1] + 1) % 3], cols[(others[1] + 2) % 3])
    M = np.c_[cols[0], cols[1], cols[2]]
    if np.linalg.det(M) < 0:
        M[:, others[1]] *= -1
    c = np.asarray(q["c"], float).copy()
    c[0] = 0.0
    q["c"], q["quat"] = c, R.from_matrix(M).as_quat(scalar_first=True)
    return q


def symmetrize(prims):
    """Turn a list of primitives (absolute rest coordinates) into one symmetric about the sagittal plane: those with the centre
    closer than SYM_CENTER_M to the plane are projected to be symmetric in themselves, every other one gets a mirror copy (right
    after it)."""
    out = []
    for p in prims:
        c = np.asarray(p["c"]) if p["type"] == "ellipsoid" else (np.asarray(p["a"]) + np.asarray(p["b"])) / 2
        if abs(c[0]) < SYM_CENTER_M:
            out.append(_sym_project(p))
        else:
            out += [_as_np(dict(p)), _mirror(p)]
    return out


def sym_partner(prims, tol=1e-6):
    """For each primitive of a symmetric list, the index of its mirror (a self-symmetric one points to itself)."""
    key = lambda q: np.r_[np.asarray(q["c"]) if q["type"] == "ellipsoid" else np.r_[q["a"], q["b"]]]
    out = []
    for i, p in enumerate(prims):
        m = key(_mirror(p))
        j = next(
            (
                j
                for j, q in enumerate(prims)
                if q["type"] == p["type"]
                and len(key(q)) == len(m)
                and (
                    np.abs(key(q) - m).max() < tol
                    or (q["type"] == "capsule" and np.abs(np.r_[q["b"], q["a"]] - m).max() < tol)
                )
            ),
            i,
        )
        out.append(j)
    return out


def symmetry_report(human, bones):
    """Left-right symmetry of the geoms (rest coordinates): each block of a midline bone is paired with the closest mirror in its own
    list, and left and right bones of the same name are compared block by block after mirroring.
    Returns {"midline": {bone: largest difference m}, "pairs": {bone.L: largest difference m (inf for different block counts)}}.
    Difference = the larger of the centre / end position difference and the size difference."""

    def absolute(bone):
        hd = np.asarray(human.heads[human.idx(bone)], float)
        out = []
        for q in bones[bone]:
            w = _as_np(dict(q))
            for k in ("a", "b", "c"):
                if k in w:
                    w[k] = np.asarray(w[k], float) + hd
            out.append(w)
        return out

    def diff(p, q):
        if p["type"] != q["type"]:
            return np.inf
        if p["type"] == "capsule":
            d1 = max(np.abs(p["a"] - q["a"]).max(), np.abs(p["b"] - q["b"]).max())
            d2 = max(np.abs(p["a"] - q["b"]).max(), np.abs(p["b"] - q["a"]).max())
            return max(min(d1, d2), abs(float(p["r"]) - float(q["r"])))

        def shape(x):  # R diag(semi-axes) R^T: independent of the order and signs of the principal axes
            Rm = R.from_quat(x["quat"], scalar_first=True).as_matrix()
            return Rm @ np.diag(np.asarray(x["size"], float)) @ Rm.T

        return max(
            float(np.abs(np.asarray(p["c"]) - np.asarray(q["c"])).max()), float(np.abs(shape(p) - shape(q)).max())
        )

    import re

    rep = {"midline": {}, "pairs": {}}
    for bone in bones:
        if re.search(MIDLINE, bone):
            ps = absolute(bone)
            rep["midline"][bone] = max((min(diff(_mirror(p), q) for q in ps) for p in ps), default=0.0)
        elif bone.endswith(".L") and bone[:-2] + ".R" in bones:
            L, Rr = absolute(bone), absolute(bone[:-2] + ".R")
            rep["pairs"][bone] = (
                np.inf if len(L) != len(Rr) else max((diff(_mirror(p), q) for p, q in zip(L, Rr)), default=0.0)
            )
    return rep


def _mirror(p):
    """Mirror a left primitive to the right (x -> -x). Ellipsoid rotation: quaternion (w, x, y, z) -> (w, x, -y, -z)."""
    q = dict(p)
    for k in ("a", "b", "c"):
        if k in q:
            q[k] = np.asarray(q[k], float) * [-1, 1, 1]
    if q["type"] == "ellipsoid":
        w, x, y, z = q["quat"]
        q["quat"] = np.array([w, x, -y, -z])
    return q


def fit(human, cache=True, verbose=False, refit=False):
    """Returns {bone name: [primitive, ...]} in rest-pose coordinates relative to the bone head (= body local coordinates).
    First pass: fit each bone by SPEC; while the deviation is still above 80% of the target, add ellipsoids on the largest uncovered
    patch of skin (at most max_extra).
    Second pass: optimize each bone again together with the skin of neighbouring bones (pulling back what bulged into the
    neighbour's skin)."""
    import re

    got = _stored(human, "rest", VERSION) if cache and not refit else None
    if got is not None:
        return got["bones"]
    _may_fit(human, "rest")
    skin = skin_surface(human)
    tree = _SkinTree(skin["V"], skin["F"], skin["N"])
    dom = skin["W"].argmax(1)
    used = skin["used"]
    mirror = lambda n: n[:-2] + ".R" if n.endswith(".L") else None
    poses = _pose_sets(human, skin) if MULTI_POSE else []
    V, N = skin["V"], skin["N"]
    order = [i for i in human.kept if re.search(r"^(root|spine|upperleg|lowerleg|foot)", human.labels[i])]
    order += [i for i in human.kept if i not in order]
    bones = {}  # name -> (kinds, prims (absolute coordinates))
    for i in order:
        name = human.labels[i]
        kinds = next((k for p, k in SPEC if re.search(p, name)), None)
        if not kinds or name.endswith(
            ".R"
        ):  # the right side is mirrored from the left (the body mesh is left-right symmetric)
            continue
        sel = np.intersect1d(np.nonzero(dom == i)[0], used)
        if len(sel) < 6:
            continue
        max_extra = next((k for p, k in EXTRA if re.search(p, name)), 3)
        Vb = V[sel]
        lo, hi = Vb.min(0) - 0.08, Vb.max(0) + 0.08
        fixed = [p for _, ps in bones.values() for p in ps if _near(p, lo, hi)]
        kinds = list(kinds)
        extra = _extra_poses(human, poses, name, sel) if MULTI_POSE and re.search(MULTI_POSE, name) else ()
        prims = [_init(k, part) for k, part in zip(kinds, _clusters(Vb, len(kinds)))]
        prims, sd = _optimize(prims, kinds, Vb, tree, fixed, extra=extra)
        limit = LIMIT_M[group_of(name)]
        for _ in range(max_extra):
            if np.percentile(np.abs(sd), 98) <= 0.8 * limit:
                break
            worst = int(np.argmax(sd))
            if sd[worst] <= 0.6 * limit:
                break
            dist = np.linalg.norm(Vb - Vb[worst], axis=1)
            patch = (dist < 0.05) & (sd > 0.4 * limit)
            if patch.sum() < 12:
                patch = dist <= np.sort(dist)[min(11, len(dist) - 1)]
            prims.append(_patch_init(Vb[patch], N[sel][patch]))
            kinds.append("e")
            prims, sd = _optimize(prims, kinds, Vb, tree, fixed, extra=extra)
        bones[name] = (kinds, prims)
        if mirror(name):
            bones[mirror(name)] = (list(kinds), [_mirror(p) for p in prims])
        if verbose:
            print(name, len(sel), "".join(kinds), "p98 %.1f mm" % (np.percentile(np.abs(sd), 98) * 1000), flush=True)
    for name, (kinds, prims) in list(bones.items()):  # second pass: with the neighbours' skin
        if name.endswith(".R"):
            continue
        i = human.idx(name)
        sel = np.intersect1d(np.nonzero(dom == i)[0], used)
        Vb = V[sel]
        lo, hi = Vb.min(0) - 0.04, Vb.max(0) + 0.04
        box = used[((V[used] >= lo) & (V[used] <= hi)).all(1)]
        fixed = [p for n, (_, ps) in bones.items() if n != name for p in ps if _near(p, lo - 0.04, hi + 0.04)]
        extra = _extra_poses(human, poses, name, sel) if MULTI_POSE and re.search(MULTI_POSE, name) else ()
        prims2, sd2 = _optimize(prims, kinds, V[box], tree, fixed, rounds=2, extra=extra, support=Vb)
        bones[name] = (kinds, prims2)
        if mirror(name):
            bones[mirror(name)] = (list(kinds), [_mirror(p) for p in prims2])
        if verbose:
            print(
                "  pass2", name, "p98 %.1f mm" % (np.percentile(np.abs(sd2[np.isin(box, sel)]), 98) * 1000), flush=True
            )
    for name in list(bones):  # midline bones (pelvis, spine, neck, head): symmetric about the sagittal plane
        if VERSION >= 6 and re.search(MIDLINE, name):
            kinds, prims = bones[name]
            sym = symmetrize([_as_np(_tolist(p)) for p in prims])
            bones[name] = (["c" if q["type"] == "capsule" else "e" for q in sym], sym)
    out = {}
    for name, (kinds, prims) in bones.items():
        head = human.heads[human.idx(name)]
        ps = []
        for p in prims:
            q = _tolist(p)
            for k in ("a", "b", "c"):
                if k in q:
                    q[k] = (np.asarray(q[k]) - head).tolist()
            ps.append(q)
        out[name] = ps
    if cache:
        _store(human, "rest", dict(version=VERSION, bones=out))
    return out


def _extra_poses(human, poses, name, sel):
    head = human.heads[human.idx(name)]
    out = []
    for ps in poses:
        Rb, pb = ps["T"][name]
        out.append(((ps["V"][sel] - pb) @ Rb + head, ps["tree"], (Rb, pb, head)))
    return out


def _near(p, lo, hi):
    if p["type"] == "capsule":
        c, r = (
            (np.asarray(p["a"]) + np.asarray(p["b"])) / 2,
            np.linalg.norm(np.asarray(p["b"]) - np.asarray(p["a"])) / 2 + p["r"],
        )
    else:
        c, r = np.asarray(p["c"]), float(np.max(p["size"]))
    return bool(((c + r) >= lo).all() and ((c - r) <= hi).all())


# ---------------------------------------------------------------- palm pads
# Why: a hand resting on the bed or on a thigh bears weight only on fingertips and knuckles (the metacarpal capsules sit 4-6 mm
# deeper than the palm skin), and slides in steps at the friction limit. Anatomically a hand laid flat bears weight on the thenar
# and hypothenar eminences and the finger pads. Each hand gets three flat ellipsoids:
#   thenar, hypothenar, palm (distal palm, the strip under the metacarpal heads, the third bearing point when laid flat).
# Fit: in the rest pose take the patch of palm skin (vertices facing palmward that belong to the palm bones, split into three by
#   position in the palm frame); the top of each ellipsoid sits PAD_GAP under the skin, no skin vertex enters the ellipsoid and its
#   surface does not stick out of the skin (no bulge); it hangs on the bone with the largest summed skin weight over the patch and
#   follows it. Fitted on the left hand and mirrored to the right (as in fit; the body mesh is left-right symmetric). Geom names
#   stay <prefix>col_<bone>_<index>, so they fall into self_contact group a and the "hand" tissue parameters by themselves.
# Contact: palm pads and fingertips (the finger*-3 capsules) use condim 4 with torsional friction PAD_TORSION (official
#   documentation, Modeling, "Preventing slip") - see grip_contact().
PALM_PADS = True
# 4: wrist not trimmed; 3: palm pad moved to the distal palm, the original blocks trimmed to 1.2 mm under the skin; 2: the parts of the
# original palm blocks sticking out trimmed (_palm_trim)
PALM_VERSION = 5
PAD_GAP = 0.0005  # top surface this much below the skin (m); required 0-1 mm
PAD_THICK = (0.004, 0.014)  # the flat semi-axis (m); lower bound = MIN_RADIUS (_tolist raises anything smaller to 4 mm)
PAD_SPAN = (0.006, 0.025)  # the two semi-axes within the palm plane (m)
PAD_U0 = 0.25  # thenar and hypothenar start here (palm coordinate u: wrist 0, middle finger MCP 1)
PAD_FACING = 0.6  # skin taken as palm surface: lower bound of the cosine between its normal and the palm normal
PAD_COVER = 0.004  # 80% of the patch's vertices are within this distance of the pad (m)
PAD_CONDIM = 4
PAD_TORSION = (
    0.008  # torsional friction (m): of the order of the contact patch radius; the documentation suggests 0.005-0.01
)
TIP_TORSION = 0.005  # fingertip pads


def _palm_frame(human, s):
    """Palm frame of the rest pose: along points to the middle finger MCP joint, nrm out of the palm, across = along x nrm."""
    H = lambda n: np.asarray(human.heads[human.idx(n)], float)
    unit = lambda v: v / np.linalg.norm(v)
    w, k3 = H(f"wrist.{s}"), H(f"finger3-1.{s}")
    along = unit(k3 - w)
    nrm = unit(np.cross(along, H(f"finger5-1.{s}") - H(f"finger2-1.{s}"))) * (-1 if s == "L" else 1)
    nrm = unit(nrm - (nrm @ along) * along)
    return w, along, nrm, np.cross(along, nrm), float((k3 - w) @ along)


def _pad_regions(human, skin, s="L"):
    """Palm skin split into three patches: {name: vertex indices}. Coordinates u = along the palm (wrist 0, middle finger MCP 1),
    v = across (index and little finger MCP at -1 and +1, the thumb side negative)."""
    import re

    w, along, nrm, across, L = _palm_frame(human, s)
    H = lambda n: np.asarray(human.heads[human.idx(n)], float)
    v2, v5 = (H(f"finger2-1.{s}") - w) @ across, (H(f"finger5-1.{s}") - w) @ across
    sign = 1.0 if v5 > v2 else -1.0  # little finger side positive
    mid, half = (v2 + v5) / 2, abs(v5 - v2) / 2
    palm_bones = [human.idx(n) for n in human.labels if re.search(rf"^(wrist|metacarpal\d|finger1-1)\.{s}$", n)]
    V, N, W, used = skin["V"], skin["N"], skin["W"], skin["used"]
    dom = W.argmax(1)
    sel = used[np.isin(dom[used], palm_bones) & ((N[used] @ nrm) > PAD_FACING)]
    u = (V[sel] - w) @ along / L
    v = sign * ((V[sel] - w) @ across - mid) / half
    # from the distal wrist crease (u below 0.25 is the wrist)
    regions = dict(
        thenar=sel[(v < -0.55) & (u > PAD_U0) & (u < 0.70)],
        hypothenar=sel[(v > 0.45) & (u > PAD_U0) & (u < 0.80)],
        # distal palm, the strip under the metacarpal heads (the middle of the palm is hollow and does not touch down when laid
        # flat)
        palm=sel[(v > -0.85) & (v < 0.85) & (u > 0.78) & (u < 1.02)],
    )
    return regions, (w, along, nrm, across, L)


def _fit_pad(P, Np, Vnear, tree, span=None, thick=None, step=0.001, normal=None):
    """A flat ellipsoid under a patch of skin P (vertices, normals Np). Axes: the flat one = the mean normal of the patch, the two in
    the palm plane = the principal directions of the patch.
    The two in-plane semi-axes and the thickness are picked from a small grid (within the 85th percentile extent of the patch); for
    each size the ellipsoid is pushed outward along the normal until it is "PAD_GAP from the nearest skin" or "its surface starts
    to stick out / a skin vertex enters it" (whichever comes first).
    Criterion: the smallest mean distance from the top patch (vertices projecting within 70% of the footprint) to the pad, with as
    large a share of the patch as possible within PAD_COVER of the pad."""
    # a given normal is used as the flat direction (seat pads: the vertical when actually sitting, bottom horizontal)
    n = Np.mean(0) if normal is None else np.asarray(normal, float)
    n /= np.linalg.norm(n)
    c0 = P.mean(0)
    Q = (P - c0) - np.outer((P - c0) @ n, n)
    e1 = np.linalg.svd(Q, full_matrices=False)[2][0]
    e1 = e1 - (e1 @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    Rm = np.c_[e1, e2, n]  # third axis = skin normal (the flat direction)
    if np.linalg.det(Rm) < 0:
        Rm[:, 1] *= -1
    ext = np.percentile(np.abs(np.c_[Q @ e1, Q @ e2]), 85, axis=0)
    rng = np.random.default_rng(3)
    U = _unit_sphere(rng, 4000)
    top = P @ n
    best = None
    for fa in (0.55, 0.7, 0.85, 1.0):
        for fb in (0.55, 0.7, 0.85, 1.0):
            sz_ab = np.clip(ext * [fa, fb], *(span or PAD_SPAN))
            for t in np.arange((thick or PAD_THICK)[0], (thick or PAD_THICK)[1] + 1e-9, step):
                sz = np.r_[sz_ab, t]

                # centre at the projection of c0 + n*h: no sticking out, no skin vertex inside, at least PAD_GAP from the skin
                def ok(h):
                    c = c0 + n * (h - c0 @ n)
                    if tree.outside(c + (U * sz) @ Rm.T).max() > 0:
                        return False, c
                    return bool(sd_ellipsoid(Vnear, c, Rm, sz, iters=40).min() >= PAD_GAP), c

                hi = float(top.max())  # centre at the highest skin point: certainly bulging
                # a valid start with the top surface 1-12 mm under the skin
                lo = next((h for h in float(top.mean()) - t - 0.001 * np.arange(1, 13) if ok(h)[0]), None)
                if lo is None:
                    continue
                for _ in range(22):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if ok(mid)[0] else (lo, mid)
                c = ok(lo)[1]
                sd = sd_ellipsoid(P, c, Rm, sz)
                q = (P - c) @ Rm
                foot = np.hypot(q[:, 0] / sz[0], q[:, 1] / sz[1]) < 0.7
                score = (float(sd[foot].mean()) if foot.any() else 0.01) + 0.01 * (
                    1.0 - float((sd <= PAD_COVER).mean())
                )
                if best is None or score < best[0]:
                    best = (score, c, sz.copy())
    if best is None:
        return None
    _, c, sz = best
    return dict(type="ellipsoid", c=c, quat=R.from_matrix(Rm).as_quat(scalar_first=True), size=sz)


def _unit_sphere(rng, n):
    u = rng.normal(size=(n, 3))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def palm_pads(human, cache=True, refit=False):
    """Palm pads of both hands: {bone name: [primitives (with role), ...]}, coordinates relative to the bone head (written like the
    result of fit). Cached by body mesh hash."""
    got = _stored(human, "palm_pads", PALM_VERSION) if cache and not refit else None
    if got is not None:
        return got["bones"]
    _may_fit(human, "palm_pads")
    skin = skin_surface(human)
    tree = _SkinTree(skin["V"], skin["F"], skin["N"])
    regions, (w, along, nrm, across, L) = _pad_regions(human, skin, "L")
    trim = _palm_trim(human, fit(human), tree, nrm)
    V, N, W = skin["V"], skin["N"], skin["W"]
    import re

    hand = [human.idx(n) for n in human.labels if re.search(r"^(wrist|metacarpal\d|finger\d-\d)\.L$", n)]
    near = skin["used"][np.isin(W[skin["used"]].argmax(1), hand)]
    out = {}
    for role in ("thenar", "hypothenar", "palm"):
        sel = regions[role]
        if len(sel) < 4:
            continue
        p = _fit_pad(V[sel], N[sel], V[near], tree)
        if p is None:
            continue
        wsum = W[sel][:, hand].sum(0)
        bone = human.labels[hand[int(np.argmax(wsum))]]  # the bone with the largest summed skin weight over this patch
        for b, q in ((bone, p), (bone[:-2] + ".R", _mirror(p))):
            head = np.asarray(human.heads[human.idx(b)], float)
            d = _tolist(q)
            d["c"] = (np.asarray(d["c"]) - head).tolist()
            d["role"] = role
            out.setdefault(b, []).append(d)
    if cache:
        _store(human, "palm_pads", dict(version=PALM_VERSION, bones=out, trim=trim))
    human._palm_trim = trim
    return out


# the original palm blocks at least this much deeper than the skin (m); palm pad tops are PAD_GAP = 0.5 mm under the skin
TRIM_DEPTH = 0.0012
# the original palm blocks (four metacarpal capsules, the two thumb carpometacarpal blocks); the wrist ellipsoid is not trimmed (trimmed, 15
# mm of wrist skin is uncovered, over the limit)
PALM_TRIM = r"^(metacarpal\d|finger1-1)\.L$"


def _palm_trim(human, bones, tree, nrm):
    """Trim the parts of the original palm blocks sticking out of the palm skin (capsules lose radius, ellipsoids lose the semi-axis
    most aligned with the palm normal) so they do not touch down before the palm pads.
    The fit compromises between deviations on both sides, so the metacarpal capsules and the two thumb carpometacarpal blocks stuck
    out of the palm by 2.5-4.6 mm. Only the palmward half is considered (surface normal within 72 deg of the palm normal).
    Returns {bone: [trimmed primitives (one per original)]}, both sides."""
    import re

    out = {}
    rng = np.random.default_rng(7)
    for bone, ps in bones.items():
        if not re.search(PALM_TRIM, bone):
            continue
        head = np.asarray(human.heads[human.idx(bone)], float)
        new = []
        for p in ps:
            q = _as_np(dict(p))
            for k in ("a", "b", "c"):
                if k in q:
                    q[k] = np.asarray(q[k], float) + head
            # trim once and measure again (trimming one ellipsoid axis changes other directions too)
            for _ in range(4):
                S = prim_surface(q, 3000, rng)
                if q["type"] == "capsule":
                    a, b = q["a"], q["b"]
                    t = np.clip(((S - a) @ (b - a)) / max((b - a) @ (b - a), 1e-12), 0, 1)
                    nS = S - (a + t[:, None] * (b - a))
                else:
                    Rm = R.from_quat(q["quat"], scalar_first=True).as_matrix()
                    nS = ((S - q["c"]) @ Rm / np.asarray(q["size"]) ** 2) @ Rm.T
                nS /= np.maximum(np.linalg.norm(nS, axis=1, keepdims=True), 1e-12)
                face = (nS @ nrm) > 0.3
                # must be TRIM_DEPTH deeper than the skin so the palm pads touch down first
                poke = float(tree.outside(S[face] + nS[face] * TRIM_DEPTH).max()) if face.any() else 0.0
                if poke <= 2e-4:
                    break
                if q["type"] == "capsule":
                    q["r"] = max(float(q["r"]) - poke, MIN_RADIUS)
                else:
                    Rm = R.from_quat(q["quat"], scalar_first=True).as_matrix()
                    k = int(np.argmax(np.abs(Rm.T @ nrm)))
                    sz = np.asarray(q["size"], float).copy()
                    sz[k] = max(sz[k] - poke, MIN_RADIUS)
                    q["size"] = sz
            for k in ("a", "b", "c"):
                if k in q:
                    q[k] = q[k] - head
            new.append(_tolist(q))
        out[bone] = new
        rb = bone[:-2] + ".R"
        hr = np.asarray(human.heads[human.idx(rb)], float)
        mir = []
        for p in new:
            q = _as_np(dict(p))
            for k in ("a", "b", "c"):
                if k in q:
                    q[k] = np.asarray(q[k]) + head
            q = _mirror(q)
            for k in ("a", "b", "c"):
                if k in q:
                    q[k] = np.asarray(q[k]) - hr
            mir.append(_tolist(q))
        out[rb] = mir
    return out


def palm_trim(human):
    """The "palm edge trim" computed together with the palm pads by palm_pads (same cache)."""
    if getattr(human, "_palm_trim", None) is not None:
        return human._palm_trim
    palm_pads(human)
    got = _stored(human, "palm_pads", PALM_VERSION)
    return got.get("trim", {}) if got is not None else getattr(human, "_palm_trim", {})


def grip_geoms(model, prefix):
    """{geom id: 'pad' | 'tip'}: palm and sole pads, and fingertips (finger*-3). Pads are recognised by the role in the set of
    primitives recorded by install."""
    import re

    import mujoco

    rest = (_INSTALLED.get(prefix) or ({}, {}))[0]
    out = {}
    for g, bone in geoms_of(model, prefix).items():
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
        k = int(name.rsplit("_", 1)[1])
        ps = rest.get(bone) or []
        if k < len(ps) and "role" in ps[k]:
            out[g] = "pad"
        elif re.search(r"^finger\d-3\.", bone):
            out[g] = "tip"
    return out


def grip_contact(model, prefix):
    """Switch palm pad, sole pad and fingertip contacts to condim 4 (adds torsional friction). Call after dynamic.Body has set the contact
    parameters (_contact_params sets every resident geom to condim 3).
    When two MuJoCo geoms touch, condim is the larger of the two (at equal priority) and friction the element-wise maximum. Returns
    the number changed."""
    gs = grip_geoms(model, prefix)
    for g, kind in gs.items():
        model.geom_condim[g] = PAD_CONDIM
        model.geom_friction[g][1] = PAD_TORSION if kind == "pad" else TIP_TORSION
    # tissue contact: the last step of _contact_params is here, overriding the tissue parameters and the self-collision after it
    apply_contact(model, prefix)
    return len(gs)


# ---------------------------------------------------------------- bearing surface of the sole
# Why: sitting on the bed edge, the settled foot bears all its load on the round bottom of one large ellipsoid (col_foot.L_0); the
# thin shoe-sole plate (_1) sits about 1 cm higher and never reaches the floor, so the foot everts as soon as it is released
# (subtalar -14 to -19 deg).
# Approach: each foot gets flat ellipsoids - heel, medial and lateral forefoot (under the metatarsal heads) - with their bottoms at
# the lowest point of the outer surface (the shoe sole with shoes on, the sole skin barefoot) in their own patch: a multi-point
# support whose width covers the forefoot; the bottoms of the original foot blocks are raised FOOT_CLEAR above this plane (like the
# palm trim). Fitted on the left foot, mirrored to the right.
# The shoe sole is about 16 mm below the sole skin and one set of geoms cannot serve both, so it follows what this person wears
# now (computed at install, not cached; the mesh hash is unchanged).
FOOT_SOLE = True  # bearing pads under the feet
# Front pads at +-0.62; the heel pad is split into medial and lateral (each pad is a flat ellipsoid with a single touchdown point;
# with a single heel pad the support is a triangle, the lower leg's load falls on the medial heel outside it, and the foot rolls
# inward). The first three define the bearing plane: keep the order.
FOOT_PADS = {
    "heel_med": (-0.38, 0.88, 0.013, 0.026),
    "ball_med": (-0.62, 0.22, 0.016, 0.024),
    "ball_lat": (0.62, 0.22, 0.016, 0.024),
    "heel_lat": (0.38, 0.88, 0.013, 0.026),
}
#   name: (lateral position: -1 medial ~ +1 lateral (relative to the centre and half width of the sole patch), front-back position:
#          0 toe ~ 1 heel (relative to the length of the sole patch), lateral semi-axis, front-back semi-axis)
FOOT_PAD_THICK = 0.006  # vertical semi-axis (m)
FOOT_CLEAR = 0.002  # bottoms of the original foot blocks at least this much above the bearing plane (m)
# pad bottoms at most this far above the lowest point of the outer surface (shoe sole / sole) (m): the visible lowest surface and the lowest
# collision surface must differ by <= 3 mm
FOOT_LEVEL_M = 0.002


def _wears_shoes(human):
    return any("shoe" in str(p.get("name", "")) for p in getattr(human, "parts", []))


def foot_sole(human, bones):
    """{"foot.L": [...], "foot.R": [...]}: the original blocks with trimmed bottoms + the bearing pads (role="sole"), relative to
    the bone head."""
    import re

    skin = skin_surface(human)
    V, W, used = skin["V"], skin["W"], skin["used"]
    dom = W.argmax(1)
    ids = [human.idx(n) for n in human.labels if re.search(r"^(foot|toe\d-\d)\.L$", n)]
    fv = V[used[np.isin(dom[used], ids)]]
    outer = fv
    shod = _wears_shoes(human)
    if shod:
        sh = [p for p in human.parts if "shoe" in str(p.get("name", ""))]
        Vs = np.concatenate([p["V"][np.unique(p["F"])] for p in sh])
        outer = Vs[Vs[:, 0] > 0]  # the left shoe
    z0 = float(fv[:, 2].min())
    # the skin patch that touches the floor barefoot: sets length and width of the sole
    low = fv[fv[:, 2] < z0 + 0.006]
    x_mid, x_half = 0.5 * (low[:, 0].min() + low[:, 0].max()), 0.5 * (low[:, 0].max() - low[:, 0].min())
    y_toe, y_heel = float(low[:, 1].min()), float(low[:, 1].max())
    toward_mid = -1.0 if np.mean(fv[:, 0]) > 0 else 1.0  # the left foot is at +x: medial is the smaller-x side
    head = np.asarray(human.heads[human.idx("foot.L")], float)
    pads = []
    for name, (u, v, ax, ay) in FOOT_PADS.items():
        # Scale the barefoot footprint down for a small heel. Keep the measured support height.
        if not shod:
            ax = min(ax, 0.40 * x_half)
            ay = min(ay, 0.075 * (y_heel - y_toe))
        cx = x_mid - toward_mid * u * x_half  # u < 0 medial
        cy = y_toe + v * (y_heel - y_toe)
        band = outer[(np.abs(outer[:, 1] - cy) <= ay) & (outer[:, 2] < float(outer[:, 2].min()) + 0.03)]
        # not beyond the outline of the sole / shoe sole in this stretch (1 mm margin): the shoe heel is narrower than the heel, so the two
        # heel pads shrink with shoes on
        if len(band):
            lo_x, hi_x = max(cx - ax, float(band[:, 0].min()) + 0.001), min(cx + ax, float(band[:, 0].max()) - 0.001)
            if hi_x - lo_x >= 0.012:
                cx, ax = 0.5 * (lo_x + hi_x), 0.5 * (hi_x - lo_x)
        # bottom height from the lowest point of a slightly larger surrounding patch (the lowest point of the shoe forefoot often lies just
        # ahead of the pad)
        m = (np.abs(outer[:, 0] - cx) <= 1.5 * ax) & (np.abs(outer[:, 1] - cy) <= 1.8 * ay)
        # the bottoms of all pads within FOOT_LEVEL_M above the lowest point of the outer surface
        zb = min(float(outer[m][:, 2].min()) if m.any() else 1.0, float(outer[:, 2].min()) + FOOT_LEVEL_M)
        pads.append(
            dict(
                type="ellipsoid",
                c=[cx - head[0], cy - head[1], zb + FOOT_PAD_THICK - head[2]],
                quat=[1.0, 0, 0, 0],
                size=[ax, ay, FOOT_PAD_THICK],
                role="sole",
            )
        )
    # bearing plane: the plane through the bottoms of the first three pads (absolute rest coordinates); the lowest points of the
    # original blocks are raised FOOT_CLEAR above it
    B = np.array([np.asarray(p["c"]) + head - [0, 0, FOOT_PAD_THICK] for p in pads])
    nrm = np.cross(B[1] - B[0], B[2] - B[0])
    nrm /= np.linalg.norm(nrm)
    nrm = nrm if nrm[2] > 0 else -nrm  # pointing up
    # from the fourth pad on, placed on the plane of the first three (two heel pads each placed at their own patch's lowest point differ
    # from the first three by a few millimetres)
    for p in pads[3:]:
        bx, by = p["c"][0] + head[0], p["c"][1] + head[1]
        zb = B[0][2] - (nrm[0] * (bx - B[0][0]) + nrm[1] * (by - B[0][1])) / nrm[2]
        p["c"][2] = zb + FOOT_PAD_THICK - head[2]

    def height(x):
        return float((np.asarray(x) - B[0]) @ nrm)

    out = []
    for q in bones["foot.L"]:
        if "role" in q:
            continue
        w = _as_np(dict(q))
        for k in ("a", "b", "c"):
            if k in w:
                w[k] = np.asarray(w[k], float) + head
        for _ in range(3):
            if w["type"] == "capsule":
                lowp = min(height(w["a"]), height(w["b"])) - float(w["r"])
                dz = FOOT_CLEAR - lowp
                if dz <= 1e-5:
                    break
                w["r"] = max(float(w["r"]) - dz / 2, MIN_RADIUS)
                w["a"], w["b"] = w["a"] + nrm * dz / 2, w["b"] + nrm * dz / 2
            else:
                Rm = R.from_quat(w["quat"], scalar_first=True).as_matrix()
                sz = np.asarray(w["size"], float).copy()
                ext = float(np.sqrt(((Rm.T @ nrm) ** 2 * sz**2).sum()))
                dz = FOOT_CLEAR - (height(w["c"]) - ext)
                if dz <= 1e-5:
                    break
                k = int(np.argmax(np.abs(Rm.T @ nrm)))
                shrink = min(dz / max(abs(float(Rm[:, k] @ nrm)), 0.3), sz[k] - MIN_RADIUS)
                sz[k] -= shrink
                w["size"] = sz
                w["c"] = np.asarray(w["c"]) + nrm * dz / 2
        for k in ("a", "b", "c"):
            if k in w:
                w[k] = np.asarray(w[k]) - head
        out.append(_tolist(w))
    left = out + pads
    hr = np.asarray(human.heads[human.idx("foot.R")], float)
    right = []
    for q in left:
        w = _as_np({k: v for k, v in q.items() if k != "role"})
        for k in ("a", "b", "c"):
            if k in w:
                w[k] = np.asarray(w[k]) + head
        m = _mirror(w)
        for k in ("a", "b", "c"):
            if k in m:
                m[k] = np.asarray(m[k]) - hr
        d = _tolist(m)
        if "role" in q:
            d["role"] = q["role"]
        right.append(d)
    for q, src in zip(left, out + pads):
        if "role" in src:
            q["role"] = src["role"]
    return {"foot.L": left, "foot.R": right}


# ---------------------------------------------------------------- into the model
def geom_xml(prefix, bone, prims, enabled=False):
    """The collision geoms of one bone (local coordinates). Not colliding by default; Body switches them on."""
    from robocare.physics.materials import geom_attr

    attr = geom_attr("skin")
    on = 'contype="0" conaffinity="1"' if enabled else 'contype="0" conaffinity="0"'
    s = ""
    for k, p in enumerate(prims):
        name = f"{prefix}col_{bone}_{k}"
        if p["type"] == "capsule":
            a, b = p["a"], p["b"]
            s += (
                f'<geom name="{name}" type="capsule" size="{p["r"]:.5f}" fromto="{a[0]:.5f} {a[1]:.5f} {a[2]:.5f} {b[0]:.5f} {b[1]:.5f} {b[2]:.5f}" '
                f'{on} group="3" rgba="0.3 0.6 1 0.4" density="0"{attr}/>'
            )
        else:
            c, q, z = p["c"], p["quat"], p["size"]
            s += (
                f'<geom name="{name}" type="ellipsoid" size="{z[0]:.5f} {z[1]:.5f} {z[2]:.5f}" pos="{c[0]:.5f} {c[1]:.5f} {c[2]:.5f}" '
                f'quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}" {on} group="3" rgba="0.3 0.6 1 0.4" density="0"{attr}/>'
            )
    return s


def _register_contact_hook():
    """Hook the friction reference of the resident's body contacts into the contact hook of the room-wide step function
    (robocare.physics.step.step): called every step after mj_step1 and before mj_step2.
    The hook function is looked up by the name CONTACT_HOOK in this module and skipped if missing; with FRICTION_REF None (off by
    default) friction_reference does nothing but track contact durations every step (min_age needs a call every step)."""
    fn = globals().get(CONTACT_HOOK)
    if fn is None:
        return
    from robocare.physics import step as sim_contact

    if hasattr(sim_contact, "register_contact_hook"):
        sim_contact.register_contact_hook(fn)
    sim_contact.register_state("resident_contact_age", _capture_contact_age, _restore_contact_age)


CONTACT_HOOK = "friction_reference"


def _split_overrides(over):
    """A nonempty tight bearing map replaces all baseline pads. Indexed edits are separate, even on the same bone."""
    edits = {bone: {k: v for k, v in rows.items() if k != "bearing"} for bone, rows in over.items()}
    return {b: rows for b, rows in edits.items() if rows}, {
        b: rows["bearing"] for b, rows in over.items() if "bearing" in rows
    }


def _add_bearing(rest, seated, pads):
    """Append the calibrated pads after all indexed edits. A blending bone needs matching shapes at both endpoints."""
    rest, seated = dict(rest), dict(seated)
    for bone, rows in pads.items():
        if bone not in rest or any(("seated" in row) != (bone in seated) for row in rows):
            raise ValueError(f"bearing pads do not match the fitted bone {bone}")
        rest[bone] = rest[bone] + [row["rest"] for row in rows]
        if bone in seated:
            if any(row["rest"]["type"] != row["seated"]["type"] for row in rows):
                raise ValueError(f"bearing pads on {bone} cannot change type during a blend")
            seated[bone] = seated[bone] + [row["seated"] for row in rows]
    return rest, seated


def install(human, bones=None):
    """Make human.body_xml() add the fitted collision geoms to every bone body. Call before building the model. The 17 original
    capsules (cap_*) stay and still do not collide; the posing tools (rest_on, min_distance etc.) keep using them. Returns the
    fit."""
    if bones is None and getattr(human, "_contact_body", None) is not None:
        # Already installed (e.g. once by s01.make_resident and again by the test rig): return it as is. Refitting here would overwrite
        # the rest set and lose the small spheres and ischial pads that match the sitting set one to one; the blend would then be
        # misaligned (sitting set p98 of the limbs 76 mm on the bed edge / in the wheelchair)
        return human._contact_body
    fitted = bones is None
    bones = bones if bones is not None else fit(human)
    # the sitting set (fit_sit) is fitted to this copy without palm pads: palm pad entries carry a role (a string) that fit_sit does not
    # understand
    raw = bones
    # palm pads: appended after the bone's list of primitives, so the indices of the original geoms do not change
    if fitted and PALM_PADS:
        bones = dict(bones)
        pads = palm_pads(human)
        for b, ps in palm_trim(human).items():  # palm edge trim of the original blocks (one to one, indices unchanged)
            bones[b] = ps
        for b, ps in pads.items():
            bones[b] = list(bones.get(b, [])) + ps
    if (
        fitted and FOOT_SOLE and "foot.L" in bones
    ):  # bearing pads under the feet: by what this person wears now (shoe sole / sole skin)
        bones = dict(bones)
        bones.update(foot_sole(human, bones))
    if getattr(human, "_contact_body", None) is not None:
        human._contact_body = bones
        return bones
    human._contact_body = bones
    try:
        human._contact_body_sit = fit_sit(human, raw)
        # the rest set gets the matching small spheres, so the two sets correspond one to one
        for b, extra in sit_rest_extra(human).items():
            bones = dict(bones)
            bones[b] = list(bones[b]) + extra
        if USE_ISCHIAL_PADS:
            rest_pad, sit_pad = ischial_pads(
                human, human._contact_body_sit
            )  # ischial pads (two in each set, one to one)
            bones = dict(bones)
            bones["root"] = list(bones["root"]) + rest_pad
            human._contact_body_sit = dict(human._contact_body_sit)
            human._contact_body_sit["root"] = list(human._contact_body_sit["root"]) + sit_pad
        human._contact_body = bones
    except UnpublishedBody:
        raise
    except Exception as e:
        # if the sitting set cannot be computed only the rest set is used (no blending in Body)
        human._contact_body_sit = {}
        print(f"[contact_body] sitting collision geoms could not be computed: {e}")
    over = _tight_overrides(human) if fitted else {}
    pads = {}
    if over:
        import re as _re

        sit = _re.compile(SIT_BONES)
        bones = {b: list(ps) for b, ps in human._contact_body.items()}
        edits, pads = _split_overrides(over)
        for b, rows in edits.items():
            if b not in bones or sit.match(b):
                continue
            if "replace" in rows:  # the bone's primitives replaced as a whole (the head refit as K ellipsoids)
                bones[b] = [dict(p) for p in rows["replace"]]
                continue
            for k, prim in sorted(rows.items(), key=lambda kv: (kv[0].startswith("append"), kv[0])):
                if k.startswith("append"):  # a primitive added to the bone (a block split in two), after the others
                    bones[b].append(dict(prim))
                    continue
                k = int(k)
                if k < len(bones[b]) and bones[b][k].get("type") == prim["type"]:
                    bones[b][k] = dict(bones[b][k], **{kk: vv for kk, vv in prim.items()})
        human._contact_body = bones
        human._contact_body_tight = TIGHT_SET
    if fitted:
        if not pads:
            row = _stored(human, "rest", VERSION) or {}
            pads = row.get("bearing", {})
            # The dorsal toe box carries load with the ankle pointed. A barefoot variant has no shoe shell.
            if row.get("shoe_tips") and _wears_shoes(human):
                pads = dict(pads)
                for bone, tips in row["shoe_tips"].items():
                    pads[bone] = pads.get(bone, []) + tips
        # The raised tread follows the shoe outline. Bare feet have no outsole there.
        if over and not _wears_shoes(human):
            pads = {bone: [pad for pad in rows if not pad["rest"].get("tread")] for bone, rows in pads.items()}
        if pads:
            human._contact_body, human._contact_body_sit = _add_bearing(
                human._contact_body, human._contact_body_sit, pads
            )
    _INSTALLED[human.prefix] = (human._contact_body, human._contact_body_sit)
    _register_contact_hook()
    original = human.body_xml

    def body_xml():
        xml = original()
        P = human.prefix
        for bone, prims in human._contact_body.items():
            tag = f'<body name="{P}{bone}" '
            i = xml.index(tag)
            j = (
                xml.index(">", i) + 1
            )  # right after <body ...>: MJCF does not constrain the order of elements within a body
            xml = xml[:j] + geom_xml(P, bone, prims) + proxy_xml(P, bone, prims) + xml[j:]
        return xml

    human.body_xml = body_xml
    return bones


# ---------------------------------------------------------------- friction direction reference (every step, between mj_step1 and mj_step2)
# Why: the normal of the tissue contact uses the direct form (two negative solref values, the tissue entry of body.yaml), and
# MuJoCo's friction rows have only damping (reference acceleration -b*v); without a separate setting the friction direction uses
# the damping of that direct form too, b = 2*zeta*sqrt(k/m_ref), only a few tens per second: a hand or forearm resting on a thigh
# slowly creeps under a static load.
# In MJCF the friction-direction parameters (solreffriction) can only be written on explicit pairs; but after mj_step1 every
# contact in data.contact has a solreffriction, and with the discrete integrator the constraint rows take their parameters from it
# only in mj_step2 (measured; mj_step1 + mj_step2 is bit-identical to mj_step).
# So every step, in between, the contacts involving the resident's body get solreffriction set to the standard form (time constant,
# damping ratio 1): friction direction b = 2/(dmax*tc); the normal is unchanged.
FRICTION_REF = None  # Off by default (switched on, the thumb of the lying opening gets pinned in the quilt, and the
#                                    semi-reclined hand still slides). To switch on: (time constant s, damping ratio); the best
#                                    setting tried is (0.004, 1.0) (tried at the former 2 ms step, where 0.004 = 2 x timestep; MuJoCo's
#                                    refsafe floor is timestep / damping ratio, not 2 x timestep; in the positive form the damping
#                                    ratio has no effect)
# Only for "quasi-static" contacts (set on all contacts involving the resident, the friction direction turns very stiff at once on
# curved surfaces such as an impactor hitting the head or the fingers: the peak of a 3 kg impactor on the head goes from 164 N to
# 644-1570 N):
# the geom pair has been in contact this long (s): impact pulses last 15-80 ms, resting and leaning contacts stay
FRICTION_REF_MIN_AGE = 0.1
# speed gate (m/s): if given, only contacts with normal and tangential relative speed both below it. Unused by default: pushing the whole
# body across the bed would drop the hard reference and leave soft damping dragging (semi-reclined, 100 N on the chest slides the whole body
# 411 mm without returning); sliding contacts are left to cap_regulate
FRICTION_REF_VMAX = None
# and penetration at most this (m): contacts "being pushed out", such as fingers sunk into the quilt at the opening, are left alone (set,
# the thumb stays pinned in the quilt for 10 s at 9 mm penetration)
FRICTION_REF_MAX_DEPTH = 0.002
_FREF_MASK = weakref.WeakKeyDictionary()
_FREF_AGE = weakref.WeakKeyDictionary()  # data -> (sorted pairs, first contact times, sample time)


def _capture_contact_age(data):
    """For checkpoints (physics.step.register_state): since when each pair touching the body has been in contact."""
    st = _FREF_AGE.get(data)
    return None if st is None else (st[0].copy(), st[1].copy(), float(st[2]))


def _restore_contact_age(data, saved):
    if saved is None:
        _FREF_AGE.pop(data, None)
    else:
        _FREF_AGE[data] = (saved[0].copy(), saved[1].copy(), saved[2])


def resident_geom_mask(model, prefixes=None):
    """bool[ngeom]: the fitted collision geoms of the resident's body (<prefix>col_* added by install). Without prefixes the prefixes
    installed with install are used, else "p_". Cached per model.
    A model without install (the 17 original capsules, skin in the rubber-grade time-constant form) is all False: left alone."""
    if prefixes is None and (hit := _FREF_MASK.get(model)) is not None:
        return hit
    mask = np.zeros(model.ngeom, bool)
    for P in prefixes or list(_INSTALLED) or ["p_"]:
        for g in geoms_of(model, P):
            mask[g] = True
    if prefixes is None:
        _FREF_MASK[model] = mask
    return mask


def friction_reference(model, data, ref=None, mask=None, v_max=None, min_age=None):
    """Call after mj_step1 and before mj_step2: contacts involving the resident's body (resident and things in the room, his own
    hand <-> leg) get their friction direction reference set to the standard form ref = (time constant, damping ratio), default
    FRICTION_REF. Only solreffriction of data.contact changes; the normal (solref, solimp) does not.
    Contacts whose solreffriction other code has already set (non-zero) are not overwritten.
    v_max (default FRICTION_REF_VMAX): if given, only contacts with normal and tangential relative speed both below it (efc_vel is
    computed by mj_step1); impacts and fast slides are left alone.
    min_age (default FRICTION_REF_MIN_AGE): a geom pair must have been in contact this long (must be called every step; a single
    step apart restarts the clock; cleared when data.time goes back).
    Returns the number of contacts changed."""
    n = data.ncon
    if ref is None and FRICTION_REF is None:
        return 0
    mask = resident_geom_mask(model) if mask is None else mask
    if n == 0 or not mask.any():
        _FREF_AGE.pop(data, None)
        return 0
    con = data.contact
    g = con.geom
    own = (g >= 0) & mask[np.maximum(g, 0)]
    sel = (own[:, 0] | own[:, 1]) & (con.dim >= 3) & (con.solreffriction[:, 0] == 0) & (con.solreffriction[:, 1] == 0)
    if FRICTION_REF_MAX_DEPTH is not None:
        sel &= con.dist > -FRICTION_REF_MAX_DEPTH
    min_age = FRICTION_REF_MIN_AGE if min_age is None else min_age
    if min_age:  # how long each geom pair has been in contact
        keys = np.minimum(g[:, 0], g[:, 1]).astype(np.int64) * (model.ngeom + 1) + np.maximum(g[:, 0], g[:, 1])
        st = _FREF_AGE.get(data)
        uk = np.unique(keys[sel])
        t_first = np.full(len(uk), data.time)
        if st is not None and data.time >= st[2] and len(st[0]):
            previous, times, _ = st
            pos = np.minimum(np.searchsorted(previous, uk), len(previous) - 1)
            seen = previous[pos] == uk
            t_first[seen] = times[pos[seen]]
        _FREF_AGE[data] = (uk, t_first, data.time)
        age = data.time - t_first[np.searchsorted(uk, keys[sel])]
        sel[np.flatnonzero(sel)[age < min_age - 1e-9]] = False
    if not sel.any():
        return 0
    idx = np.flatnonzero(sel)
    v_max = FRICTION_REF_VMAX if v_max is None else v_max
    if v_max is not None:
        adr = con.efc_address[idx]
        idx, adr = idx[adr >= 0], adr[adr >= 0]
        ev = data.efc_vel
        slow = (np.abs(ev[adr]) < v_max) & (np.hypot(ev[adr + 1], ev[adr + 2]) < v_max)
        idx = idx[slow]
        if not len(idx):
            return 0
    tc, dr = FRICTION_REF if ref is None else ref
    con.solreffriction[idx, 0] = tc
    con.solreffriction[idx, 1] = dr
    return int(len(idx))


def step(model, data, n=1, ref=None):
    """Stand-in for mj_step: mj_step1 -> friction_reference -> mj_step2. Called like mj_step."""
    import mujoco

    for _ in range(n):
        mujoco.mj_step1(model, data)
        friction_reference(model, data, ref)
        mujoco.mj_step2(model, data)


def geoms_of(model, prefix="p_"):
    """{geom id: bone name}: the resident's fitted collision geoms in the model. Empty for a model without install."""
    import mujoco

    out = {}
    tag = prefix + "col_"
    for g in range(model.ngeom):
        n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if n.startswith(tag):
            out[g] = n[len(tag) :].rsplit("_", 1)[0]
    return out


# ---------------------------------------------------------------- measuring deviations
def posed_skin(human, model, data, skin=None):
    """Linear blend skinning by the current MuJoCo body poses (the same algorithm as MuJoCo skin: bindpos = bone head,
    bindquat = identity)."""
    skin = skin or skin_surface(human)
    V0, W = skin["V"], skin["W"]
    out = np.zeros_like(V0)
    for i in human.kept:
        w = W[:, i]
        nz = w > 1e-6
        if not nz.any():
            continue
        b = human.bid(human.labels[i])
        Rm = data.xmat[b].reshape(3, 3)
        out[nz] += w[nz, None] * ((V0[nz] - human.heads[i]) @ Rm.T + data.xpos[b])
    return out


def _world_prims(human, model, data, bones):
    out = []
    for bone, prims in bones.items():
        b = human.bid(bone)
        Rm, p = data.xmat[b].reshape(3, 3), data.xpos[b]
        for q in prims:
            w = dict(q)
            if q["type"] == "capsule":
                w["a"], w["b"] = Rm @ np.asarray(q["a"]) + p, Rm @ np.asarray(q["b"]) + p
            else:
                w["c"] = Rm @ np.asarray(q["c"]) + p
                w["quat"] = (R.from_matrix(Rm) * R.from_quat(q["quat"], scalar_first=True)).as_quat(scalar_first=True)
            out.append((bone, w))
    return out


def measure(human, model=None, data=None, bones=None, samples=300):
    """Deviation between collision geoms and skin. With model/data given it is measured in the current pose, otherwise in the rest
    pose. Returns {group: dict(inside_p95, inside_p98, inside_max, outside_p95, outside_p98, outside_max, n)} in metres, and the per-bone details."""
    bones = bones if bones is not None else getattr(human, "_contact_body", None) or fit(human)
    skin = skin_surface(human)
    if model is not None:
        V = posed_skin(human, model, data, skin)
        prims = _world_prims(human, model, data, bones)
    else:
        V = skin["V"]
        prims = []
        for bone, ps in bones.items():
            h = human.heads[human.idx(bone)]
            for q in ps:
                w = dict(q)
                for k in ("a", "b", "c"):
                    if k in q:
                        w[k] = np.asarray(q[k]) + h
                prims.append((bone, w))
    F = skin["F"]
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    tree = _SkinTree(V, F, n)
    used = skin["used"]
    P = V[used]
    # Each skin vertex is compared only with the geoms of the bones that move it (skin weight > 2%) and of bones within two steps of
    # its dominant bone in the skeleton: once posed, with a hand resting on a thigh or a leg bent up in front of the belly, geoms of
    # other parts overlap this skin; that is self-contact of the pose, not a fitting error
    names = [human.labels[i] for i in human.kept]
    col = {n: k for k, n in enumerate(names)}
    per_bone_sd = np.full((len(P), len(names)), np.inf)
    for bone, q in prims:
        k = col[bone]
        per_bone_sd[:, k] = np.minimum(per_bone_sd[:, k], prim_sd(P, q))
    Wu = skin["W"][used][:, human.kept]
    dom = skin["W"][used].argmax(1)
    allow = Wu > 0.02
    kept_index = {i: k for k, i in enumerate(human.kept)}
    adj = {i: set() for i in human.kept}  # neighbours in the skeleton
    for j in human.kept:
        if human.parent[j] >= 0:
            adj[j].add(human.parent[j])
            adj[human.parent[j]].add(j)
    # bones within two steps in the skeleton count (thigh -> pelvis -> lower trunk: sitting, the buttocks rest on the geoms of pelvis and
    # lower trunk)
    for i in human.kept:
        near = {i} | adj[i] | {k for j in adj[i] for k in adj[j]}
        rows = dom == i
        for k in near:
            allow[rows, kept_index[k]] = True
    sd = np.where(allow, per_bone_sd, np.inf).min(1)
    sd = np.where(np.isfinite(sd), sd, per_bone_sd.min(1))
    groups = {}
    per_bone = {}
    import zlib

    # A sample can only lie in another primitive if their bounding spheres touch.
    # Use the primitives in the measured pose, including the current blend and any bearing pads.
    bounds = [compiled(p) for _, p in prims]
    centres = np.asarray([b[0] for b in bounds])
    radii = np.asarray([b[3] for b in bounds])
    surf = []
    seen = {}
    for k, (bone, q) in enumerate(prims):
        j = seen[bone] = seen.get(bone, -1) + 1
        # the bearing pads under the feet are placed by the shoe sole / sole plane and lie outside the skin with shoes on (the sole's
        # thickness): not "sticking out"
        if q.get("role") == "sole":
            continue
        # each block takes its own random seed from (bone, index within the bone): with one stream shared by a list, one more block in
        # front (even a hidden small sphere) changes the sample points of every block after it, and the "outside" p98 jumps +-4 mm
        S = prim_surface(q, samples, np.random.default_rng(zlib.crc32(f"{bone}:{j}".encode())))
        near = np.flatnonzero(np.linalg.norm(centres - centres[k], axis=1) <= radii + radii[k] + 1e-9)
        others = [prim_sd(S, prims[j][1]) for j in near if j != k]
        keep = (
            np.min(others, axis=0) > 0 if others else np.ones(len(S), bool)
        )  # only points on the outer surface of the union
        surf.append((bone, tree.outside_checked(S[keep])))
    for i in human.kept:
        bone = human.labels[i]
        g = group_of(bone)
        m = dom == i
        if not m.any():
            continue
        groups.setdefault(g, dict(inside=[], outside=[]))["inside"].append(sd[m])
        per_bone[bone] = dict(
            n=int(m.sum()),
            inside_p95=float(np.percentile(np.abs(sd[m]), 95)),
            inside_p98=float(np.percentile(np.abs(sd[m]), 98)),
            inside_max=float(np.abs(sd[m]).max()),
        )
    for bone, o in surf:
        groups.setdefault(group_of(bone), dict(inside=[], outside=[]))["outside"].append(o)
        if bone in per_bone and len(o):
            per_bone[bone].update(
                outside_p95=float(np.percentile(o, 95)),
                outside_p98=float(np.percentile(o, 98)),
                outside_max=float(o.max()),
            )
    out = {}
    for g, v in groups.items():
        a = np.abs(np.concatenate(v["inside"])) if v["inside"] else np.zeros(1)
        o = np.concatenate(v["outside"]) if v["outside"] else np.zeros(1)
        out[g] = dict(
            n=int(len(a)),
            inside_p95=float(np.percentile(a, 95)),
            inside_p98=float(np.percentile(a, 98)),
            inside_max=float(a.max()),
            inside_frac_over=float((a > LIMIT_M[g]).mean()),
            outside_p95=float(np.percentile(o, 95)),
            outside_p98=float(np.percentile(o, 98)),
            outside_max=float(o.max()),
            outside_frac_over=float((o > LIMIT_M[g]).mean()),
            limit=LIMIT_M[g],
        )
    return out, per_bone


# ---------------------------------------------------------------- sitting: a second set of parameters for pelvis, lower trunk and thighs
# With linear blend skinning at 86-90 deg hip flexion, the skin of the buttocks and the back of the thighs moves as a blend of
# several bones, which rigid geoms hanging on single bones cannot follow: with the set fitted in the rest pose, one lower-trunk
# ellipsoid sits 12-16 mm below the skin after sitting down, so he sits on a single point with the thighs hanging. These bones get a
# second set fitted to the skin of a sitting pose, matching the rest set one to one in number and kind; at run time the shapes are
# blended continuously between the two sets by hip flexion (dynamic.Body.step), never switched in one step, so there is no
# switching impact.
# lower legs blend by knee flexion, upper arm and forearm by the elbow, the rest by the hip
SIT_BONES = r"^(root|spine05|spine03|upperleg01|lowerleg01|upperarm01|lowerarm01)"
# 6: preserve the segment bounds when fitting the flexed joints and any additional seat pads.
SIT_VERSION = 6
# at most this many extra ellipsoids per bone in the sitting set (their counterparts in the rest set are 4 mm spheres hidden at the bone
# centre, not changing the rest shape)
SIT_EXTRA = 5
SIT_BLEND_DEG = (
    48.0,
    66.0,
)  # hip (knee) flexion below 48 deg uses the rest set, above 66 deg the sitting set, smoothstep in
#                                       between (with knee flexion 68 deg in the wheelchair a 50-80 deg band blends only to 0.67, a shape
#                                       like neither set; the semi-reclined hip at about 46 deg stays out of the transition)
# elbow: below 20 deg flexion the rest (straight arm) set, above 60 deg the flexed-elbow set (lying 11 deg, semi 59-64 deg, sitting postures
# 66-98 deg)
ELBOW_BLEND_DEG = (20.0, 60.0)
# Poses for fitting the sitting set (as for human.set_pose: local Euler angles in degrees; left-right symmetric, mirrored
# automatically). Taken from the actual S01 opening postures (measured local rotations):
#   edge = sitting on the bed edge, wheelchair = in the wheelchair,
#   armchair = in the armchair (posed as in s01.STATES, without the chair).
#   The first is the main pose (fitted together with the neighbouring bones' geoms, with ellipsoids added on uncovered skin); the
#   others contribute to the deviation.
SIT_FIT_POSES = [
    (
        "edge",
        {
            "spine03": (2, 0, 0),
            "spine01": (4, 0, 0),
            "upperleg01": (-74, 0, 0),
            "lowerleg01": (88, 0, 0),
            "upperarm01": (18.3, 27.4, -17.8),
            "lowerarm01": (46.1, -59.3, -80.5),
            "wrist": (-4.3, -4.9, 4.8),
        },
    ),
    (
        "wheelchair",
        {
            "spine05": (2, 0, 0),
            "spine03": (2, 0, 0),
            "spine01": (4, 0, 0),
            "upperleg01": (-74.2, -0.9, -6.2),
            "lowerleg01": (59.6, -1.0, 3.8),
            "foot": (26.3, -3.4, 3.5),
            "upperarm01": (18.7, 28.6, -22.8),
            "lowerarm01": (47.2, -61.9, -80.9),
            "wrist": (-4.3, -4.9, 4.8),
        },
    ),
    (
        "armchair",
        {
            "spine05": (-12, 0, 0),
            "spine03": (4, 0, 0),
            "spine01": (6, 0, 0),
            "upperleg01": (-71, 0, 0),
            "lowerleg01": (88, 0, 0),
            "foot": (25, 0, 0),
            "upperarm01": (6.5, 30.6, -22.9),
            "lowerarm01": (43.8, -46.7, -64.9),
            "wrist": (-2.6, -3.1, 3.0),
        },
    ),
]
SIT_EXTRA_SOLO = (
    True  # extra ellipsoids optimized on their own (fast); False = re-optimize everything after each addition
)
SIT_MAX_ASPECT = 5.0  # upper bound of the ellipsoid aspect ratio in the sitting set
# at most this many evaluations per least_squares call in the sitting fit (40 x parameter count takes an hour per bone with several poses
# and a dozen ellipsoids)
SIT_MAX_NFEV = 30
SIT_ARM_SKIN = r"^(upperarm01|lowerarm01|wrist|metacarpal|finger)"  # skin not used when fitting the sitting blocks of legs and trunk
SIT_LEG_SKIN = r"^(upperleg01|lowerleg01|foot|toe)"  # skin not used when fitting the sitting blocks of the arms
# fitted to the main sitting pose only (bed edge): fitting other sitting poses together, with only this bone's blocks (no neighbours),
# bloats the blocks and swallows the belly patch (measured spine03 skin 48 mm inside)
SIT_FIT_USE = 1
# the flexed-elbow set (upperarm01.L, lowerarm01.L) is not used: its fitted blocks bulge 30-55 mm out of the top in the sitting pose
SIT_ORDER = ("root", "spine05", "spine03", "upperleg01.L", "lowerleg01.L")
_INSTALLED = {}  # prefix -> (rest set, sitting set): for Body when it has no human


def _xform_prim(p, Rm, t):
    """Rigid transform of a whole primitive x -> Rm x + t."""
    q = dict(p)
    for k in ("a", "b", "c"):
        if k in q:
            q[k] = Rm @ np.asarray(q[k], float) + t
    if q["type"] == "ellipsoid":
        q["quat"] = (R.from_matrix(Rm) * R.from_quat(q["quat"], scalar_first=True)).as_quat(scalar_first=True)
    return q


def fit_sit(human, rest=None, cache=True, refit=False, verbose=False):
    """Parameters of the sitting set: {bone name: [primitive, ...]} (local coordinates relative to the bone head, one to one with the
    primitives of the same bone in rest)."""
    import re

    rest = rest if rest is not None else fit(human)
    got = _stored(human, "seated", SIT_VERSION) if cache and not refit else None
    if got is not None:
        return got["bones"]
    _may_fit(human, "seated")
    skin = skin_surface(human)
    poses = _pose_sets(human, skin, SIT_FIT_POSES[:SIT_FIT_USE])
    pose = poses[0]
    Vs, T = pose["V"], pose["T"]
    F = skin["F"]
    Ns = pose["tree"].N[: len(Vs)]
    dom = skin["W"].argmax(1)
    used = skin["used"]
    absolute = {
        b: [
            _as_np(
                _tolist(dict(q, **{k: np.asarray(q[k]) + human.heads[human.idx(b)] for k in ("a", "b", "c") if k in q}))
            )
            for q in ps
        ]
        for b, ps in rest.items()
    }  # rest coordinates (= each bone's local coordinates + bone head)
    sit, extra_rest = {}, {}
    order = [n for n in SIT_ORDER if n in rest]

    adj = {human.labels[i]: set() for i in human.kept}
    for j in human.kept:
        if human.parent[j] >= 0:
            a, b = human.labels[j], human.labels[human.parent[j]]
            adj[a].add(b)
            adj[b].add(a)

    def within_two_steps(name):
        return {name} | adj[name] | {k for j in adj[name] for k in adj[j]}

    def setup(name):
        i = human.idx(name)
        Rb, pb = T[name]
        hb = human.heads[i]
        Vloc = (Vs - pb) @ Rb + hb  # sitting world coordinates -> this bone's rest coordinates
        # Only the skin of adjacent parts: legs and trunk without the skin of hands, forearms and upper arms, arms without the leg
        # skin. With all skin, a thigh block bulging up into the skin of a hand resting on the thigh would not count as "sticking
        # out" (the nearest skin is the palm, normal outward); the fitted thigh block's top bulged 4 cm and showed as soon as the hand
        # moved away
        other = SIT_ARM_SKIN if not re.search(SIT_ARM_SKIN, name) else SIT_LEG_SKIN
        okv = ~np.isin(dom, [k for k in range(len(human.labels)) if re.search(other, human.labels[k])])
        tree = _SkinTree(Vloc, F, Ns @ Rb, vmask=okv)
        sel = np.intersect1d(np.nonzero(dom == i)[0], used)
        lo, hi = Vloc[sel].min(0) - 0.04, Vloc[sel].max(0) + 0.04
        box = used[((Vloc[used] >= lo) & (Vloc[used] <= hi)).all(1) & okv[used]]
        fixed = []
        # other bones' geoms (at their sitting positions) taken to this bone's rest coordinates
        for other, ps in absolute.items():
            # only those within two steps in the skeleton (as in measure; a hanging hand does not count)
            if other == name or other not in within_two_steps(name):
                continue
            Ro, po = T[other]
            ho = human.heads[human.idx(other)]
            for q in sit.get(other, ps):
                w = _xform_prim(q, Rb.T @ Ro, Rb.T @ (po - Ro @ ho - pb) + hb)
                if _near(w, lo - 0.04, hi + 0.04):
                    fixed.append(_as_np(w))
        return Vloc, tree, sel, box, fixed

    # second pass: all other bones already use the sitting set; optimize each once more
    for rnd in range(2):
        for name in order:
            Vloc, tree, sel, box, fixed = setup(name)
            prims = [dict(q) for q in (sit.get(name) or absolute[name])]
            kinds = ["c" if q["type"] == "capsule" else "e" for q in prims]
            # the other sitting poses: this bone's own skin must fit there too and not stick out
            extra = _extra_poses(human, poses[1:], name, sel)
            prims, sd = _optimize(
                prims,
                kinds,
                Vloc[box],
                tree,
                fixed,
                rounds=3 if rnd == 0 else 2,
                extra=extra,
                max_nfev=SIT_MAX_NFEV,
                max_aspect=SIT_MAX_ASPECT,
                support=Vloc[sel],
            )
            own = np.isin(box, sel)
            limit = LIMIT_M[group_of(name)]
            kinds_before = list(kinds)
            # if still not enough, add ellipsoids on the uncovered patch of sitting skin; their counterparts in the rest set are small
            # spheres hidden in the bone
            for _ in range(SIT_EXTRA if rnd == 0 else 0):
                if np.percentile(np.abs(sd[own]), 98) <= 0.8 * limit:
                    break
                sdo = np.where(own, sd, -np.inf)
                worst = int(np.argmax(sdo))
                if sdo[worst] <= 0.6 * limit:
                    break
                Vb = Vloc[box]
                dist = np.linalg.norm(Vb - Vb[worst], axis=1)
                patch = (dist < 0.05) & (sd > 0.4 * limit) & own
                if patch.sum() < 12:
                    patch = dist <= np.sort(dist)[min(11, len(dist) - 1)]
                # the all-together approach: re-optimize everything after each added block
                if not SIT_EXTRA_SOLO:
                    prims.append(_patch_init(Vb[patch], (Ns @ T[name][0])[box][patch]))
                    kinds.append("e")
                    prims, sd = _optimize(
                        prims,
                        kinds,
                        Vloc[box],
                        tree,
                        fixed,
                        rounds=3,
                        extra=extra,
                        max_nfev=SIT_MAX_NFEV,
                        max_aspect=SIT_MAX_ASPECT,
                        support=Vloc[sel],
                    )
                    continue
                # optimize the new block alone (the others fixed) and everything together once at the end: optimizing a dozen blocks
                # together each time (finite-difference Jacobian over a hundred parameters) takes an hour per bone
                new, _ = _optimize(
                    [_patch_init(Vb[patch], (Ns @ T[name][0])[box][patch])],
                    ["e"],
                    Vloc[box],
                    tree,
                    fixed + [_as_np(q) for q in prims],
                    rounds=2,
                    max_nfev=SIT_MAX_NFEV,
                    max_aspect=SIT_MAX_ASPECT,
                    support=Vloc[sel],
                )
                prims.append(new[0])
                kinds.append("e")
                sd = np.minimum(sd, prim_sd(Vloc[box], new[0], exact=False))
            if SIT_EXTRA_SOLO and rnd == 0 and len(prims) > len(kinds_before):
                prims, sd = _optimize(
                    prims,
                    kinds,
                    Vloc[box],
                    tree,
                    fixed,
                    rounds=2,
                    extra=extra,
                    max_nfev=SIT_MAX_NFEV,
                    max_aspect=SIT_MAX_ASPECT,
                    support=Vloc[sel],
                )
            sit[name] = prims
            if name.endswith(".L"):
                sit[name[:-2] + ".R"] = [_mirror(p) for p in prims]
            if verbose:
                print(
                    "sit",
                    rnd,
                    name,
                    len(prims),
                    "p98 %.1f mm" % (np.percentile(np.abs(sd[np.isin(box, sel)]), 98) * 1000),
                    flush=True,
                )
    # midline bones symmetric about the sagittal plane: the part matching the rest set uses the rest set's pairing, extra blocks get mirrors
    if VERSION >= 6:
        for name in list(sit):
            if not re.search(MIDLINE, name):
                continue
            n0 = len(rest[name])
            part = sym_partner(absolute[name])
            ps = [_as_np(_tolist(p)) for p in sit[name]]
            base = []
            for i in range(n0):
                j = part[i]
                base.append(_sym_project(ps[i]) if j == i else ps[i] if i < j else _mirror(ps[j]))
            sit[name] = base + symmetrize(ps[n0:])
    # seat pads: a pair under the pelvis and one at the root of each thigh, against the underside of the sitting skin
    if SEAT_PADS and SIT_VERSION >= 5:
        for bone, ps in seat_pads(human, skin, pose).items():
            if bone in sit:
                sit[bone] = list(sit[bone]) + ps
    out = {}
    for name, prims in sit.items():
        head = human.heads[human.idx(name)]
        n0 = len(rest[name])
        # extra blocks: the rest set gets a small sphere hidden in the bone (at the centre of the nearest rest primitive)
        if len(prims) > n0:
            extra_rest[name] = []
            for p in prims[n0:]:
                c = np.asarray(p["c"] if "c" in p else (np.asarray(p["a"]) + np.asarray(p["b"])) / 2) - head
                extra_rest[name].append(rest_anchor_sphere(rest[name], c))
        ps = []
        for p in prims:
            q = _tolist(p)
            for k in ("a", "b", "c"):
                if k in q:
                    q[k] = (np.asarray(q[k]) - head).tolist()
            ps.append(q)
        out[name] = ps
    if cache:
        _store(human, "seated", dict(version=SIT_VERSION, bones=out, rest_extra=extra_rest))
    return out


# Seat pads. Why: in the sitting set the round bottom of the pelvis touched the seat first at a single point, with the buttocks and
# the back of the thighs 3-13 mm above it, so a small left-right difference tipped him to one side.
# A person sitting bears weight on both ischial tuberosities plus the soft tissue of the buttocks and the back of the thighs. On the
# skin of the main sitting pose (SIT_FIT_POSES[0]) the downward-facing patch (under the buttocks, back of the thighs; Anny's buttock
# skin belongs to upperleg01) is used to fit flat ellipsoids as for the palm pads, bottoms PAD_GAP under the skin: a pair for the
# pelvis (on root, mirrored) and one at the root of each thigh (on upperleg01).
# Both patches include the lowest vertices on the seat, so the bottoms of the pelvis and thigh pads are level (within 1 mm). Their
# counterparts in the rest set are small spheres hidden in the bones (no effect standing or lying).
SEAT_PADS = True
# region on the left for the lowest point of the seat: front-back u (from the pelvis origin toward the knee), left-right v (to the left),
# metres
SEAT_REGION = (-0.03, 0.20, 0.02, 0.16)
SEAT_SPAN = (0.012, 0.035)  # range of the two horizontal semi-axes of a seat pad (m)
SEAT_THICK = 0.010  # vertical semi-axis (m)
SEAT_PATCH_M = 0.004  # skin this close to the lowest point counts as the bearing patch
SEAT_POKE_M = 0.0015  # surface sticks out of the skin by at most this (m)
SEAT_THIGH_STRETCH = 1.6  # the thigh pad is this many times longer than the pelvis pad along the thigh
# posterior pelvic tilt in the main sitting pose (measured 11 deg on the bed edge and in the wheelchair): "down" is taken at this tilt in
# the pelvis frame, so the seat is horizontal when actually sitting
SEAT_PELVIS_TILT_DEG = 11.0


def seat_pads(human, skin, pose):
    """Seat pads: {bone: [primitives (absolute rest coordinates)]}. pose is one sitting pose from _pose_sets.
    On each side the lowest skin patch on the seat under the buttocks (downward-facing vertices within SEAT_PATCH_M of the lowest
    point) is found; pelvis and thigh pads are both placed at its centre, bottom horizontal, the bottom PAD_GAP inward from the
    lowest point: both bottoms at the same height (equal by construction). The thigh pad is longer along the thigh (covering the
    start of the back of the thigh).
    Sizes start from the extent of the patch and shrink until the surface sticks out of the skin by no more than SEAT_POKE_M."""
    T, V, tree = pose["T"], pose["V"], pose["tree"]
    N = tree.N[: len(V)]
    Rr, pr = T["root"]
    a = np.radians(SEAT_PELVIS_TILT_DEG)
    # +y of the pelvis frame points back: with posterior tilt "down" points slightly back
    down = Rr @ np.array([0.0, np.sin(a), -np.cos(a)])
    knee = (T["lowerleg01.L"][1] + T["lowerleg01.R"][1]) / 2
    fwd = knee - pr
    fwd = fwd - (fwd @ down) * down
    fwd /= np.linalg.norm(fwd)
    lat = np.cross(down, fwd)
    lat = lat if lat @ Rr[:, 0] > 0 else -lat  # toward the person's left
    dom, used = skin["W"].argmax(1), skin["used"]
    ids = [human.idx(n) for n in ("root", "spine05", "upperleg01.L", "upperleg01.R")]
    cand = used[np.isin(dom[used], ids)]
    u, v = (V[cand] - pr) @ fwd, (V[cand] - pr) @ lat
    (u0, u1, v0, v1) = SEAT_REGION
    side = cand[((N[cand] @ down) > 0.5) & (u >= u0) & (u <= u1) & (v >= v0) & (v <= v1)]
    if len(side) < 6:
        return {}
    depth = V[side] @ down
    hmax = float(depth.max())  # the lowest vertex on the seat (farthest along "down")
    patch = side[depth >= hmax - SEAT_PATCH_M]
    lowest = V[side][int(np.argmax(depth))]
    # between the lowest point and the patch centre (at the patch centre alone the skin is a few millimetres above the lowest point and the
    # pad would poke through)
    cen = 0.5 * lowest + 0.5 * V[patch].mean(0)
    cen = cen - (cen @ down - hmax) * down  # projected onto the horizontal plane of the lowest point
    near = side[np.linalg.norm((V[side] - cen) - np.outer((V[side] - cen) @ down, down), axis=1) < 0.006]
    # bottom height from the skin right above the centre (bottom PAD_GAP inside the skin)
    if len(near):
        hmax = float((V[near] @ down).max())
        cen = cen - (cen @ down - hmax) * down
    Rm = np.c_[fwd, lat, down]  # principal axes: front-back, left-right, vertical (bottom horizontal)
    rng = np.random.default_rng(11)
    U = _unit_sphere(rng, 3000)
    du, dv = np.abs((V[patch] - cen) @ fwd), np.abs((V[patch] - cen) @ lat)
    base = np.clip([np.percentile(du, 90) + 0.01, np.percentile(dv, 90) + 0.01], SEAT_SPAN[0], SEAT_SPAN[1])
    out = {}
    for bone, stretch in (("root", 1.0), ("upperleg01", SEAT_THIGH_STRETCH)):
        ab = np.clip(base * [stretch, 1.0], SEAT_SPAN[0], SEAT_SPAN[1] * stretch)
        c_th = SEAT_THICK
        # shrink while sticking out of the skin too much (bottom height unchanged)
        for _ in range(30):
            sz = np.r_[ab, c_th]
            c = cen - down * (PAD_GAP + c_th)
            # the thigh pad moves forward: its back end level with the pelvis pad, its front covering the start of the back of the thigh
            # (bottoms level)
            if bone == "upperleg01":
                c = c + fwd * max(ab[0] - base[0], 0.0)
            if tree.outside(c + (U * sz) @ Rm.T).max() <= SEAT_POKE_M:
                break
            ab = np.maximum(ab * 0.92, SEAT_SPAN[0])
        p = dict(
            type="ellipsoid",
            c=c,
            quat=R.from_matrix(Rm if np.linalg.det(Rm) > 0 else Rm * [1, -1, 1]).as_quat(scalar_first=True),
            size=np.r_[ab, c_th],
        )
        b = "root" if bone == "root" else "upperleg01.L"
        Rb, pb = T[b]
        hb = np.asarray(human.heads[human.idx(b)], float)
        pl = _as_np(_xform_prim(p, Rb.T, hb - Rb.T @ pb))  # sitting world coordinates -> this bone's rest coordinates
        if bone == "root":
            out["root"] = [pl, _mirror(pl)]
        else:
            out["upperleg01.L"] = [pl]
            out["upperleg01.R"] = [_mirror(pl)]
    return out


def rest_anchor_sphere(rest_prims, c):
    """Counterpart in the rest set of an extra block of the sitting set: a sphere of radius MIN_RADIUS at the centre of the rest
    primitive nearest to c that is thick enough (thinnest semi-axis >= 2.5 x MIN_RADIUS), hidden entirely inside it - standing or
    lying, shape, mass and fit measures are as without it (at the centre of a very thin block the sphere would show, adding 4 mm to
    the lying "outside" p98)."""

    def thick(q):
        return float(q["r"]) if q["type"] == "capsule" else float(np.min(q["size"]))

    def cen(q):
        return np.asarray(q["c"]) if q["type"] == "ellipsoid" else (np.asarray(q["a"]) + np.asarray(q["b"])) / 2

    cands = [q for q in rest_prims if "role" not in q and thick(q) >= 2.5 * MIN_RADIUS] or list(rest_prims)
    a = min((cen(q) for q in cands), key=lambda x: np.linalg.norm(x - np.asarray(c)))
    return dict(type="ellipsoid", c=[float(v) for v in a], quat=[1.0, 0, 0, 0], size=[MIN_RADIUS] * 3)


def sit_rest_extra(human):
    """Counterparts in the rest set of the extra primitives of the sitting set (small spheres hidden in the bones)."""
    got = _stored(human, "seated", SIT_VERSION)
    return got.get("rest_extra", {}) if got is not None else {}


def blend_weight(flex_deg, deg=None):
    lo, hi = deg or SIT_BLEND_DEG
    t = float((flex_deg - lo) / (hi - lo))
    if t < 0.0:
        return 0.0
    if t > 1.0:
        return 1.0
    return t * t * (3 - 2 * t)


# lower leg (knee): below 35 deg flexion the rest set, above 50 deg the sitting set (the current wheelchair, unfolded: knee flexion 52 deg in the
# wheelchair, with the swing-away footrests; the earlier 62 deg came from a half-folded chair; semi 15 deg and lying 9 deg stay out of
# the transition)
KNEE_BLEND_DEG = (35.0, 50.0)


def knee_weight(flex_deg):
    """Blend weight of the lower leg's sitting set (knee flexion, deg)."""
    return blend_weight(flex_deg, KNEE_BLEND_DEG)


def elbow_weight(flex_deg):
    """Blend weight of the flexed-elbow set (elbow flexion, deg). The skin deforms earlier when the elbow flexes than when the hip
    does (ELBOW_BLEND_DEG)."""
    return blend_weight(flex_deg, ELBOW_BLEND_DEG)


def joint_flex_deg(lim, qpos):
    """Flexion of hip, knee or elbow (deg); the blend weights of the sitting / flexed-elbow sets all come from here
    (dynamic.Body.sit_weights). lim is a HingeFlex (made for single-axis joints by dynamic.Body._setup_blend): the value of that
    flexion axis in qpos is the anatomical flexion angle."""
    return float(np.degrees(qpos[lim.hinge_qadr]))


elbow_flex_deg = joint_flex_deg


class HingeFlex:
    """The "flexion axis" of a single-axis joint, for joint_flex_deg (name = bone name, hinge_qadr = that axis's index in qpos)."""

    def __init__(self, name, hinge_qadr):
        self.name, self.hinge_qadr = name, int(hinge_qadr)


def blend_prim(a, b, w):
    """Blend one corresponding primitive of the two sets by w (0 = a, 1 = b)."""
    if w <= 0:
        return dict(a)
    if w >= 1:
        return dict(b)
    q = dict(a)
    if a["type"] == "capsule":
        for k in ("a", "b"):
            q[k] = ((1 - w) * np.asarray(a[k]) + w * np.asarray(b[k])).tolist()
        q["r"] = (1 - w) * a["r"] + w * b["r"]
    else:
        q["c"] = ((1 - w) * np.asarray(a["c"]) + w * np.asarray(b["c"])).tolist()
        from scipy.spatial.transform import Slerp

        rots = R.from_quat([a["quat"], b["quat"]], scalar_first=True)
        q["quat"] = Slerp([0, 1], rots)([w]).as_quat(scalar_first=True)[0].tolist()
        q["size"] = ((1 - w) * np.asarray(a["size"]) + w * np.asarray(b["size"])).tolist()
    return q


def blended(rest, sit, weights):
    """weights: {bone name: w}. Bones not given use the rest set."""
    out = {}
    for bone, ps in rest.items():
        w = weights.get(bone, 0.0)
        out[bone] = [blend_prim(p, s, w) for p, s in zip(ps, sit[bone])] if bone in sit and w > 0 else ps
    return out


def compiled(p):
    """Primitive -> MuJoCo geom parameters (pos, quat, size[3], rbound, aabb[6]), matching what geom_xml compiles to."""
    if p["type"] == "capsule":
        a, b = np.asarray(p["a"], float), np.asarray(p["b"], float)
        ax = b - a
        L = float(np.linalg.norm(ax))
        quat = np.zeros(4)
        mujoco_quat_from_z(ax / max(L, 1e-12), quat)
        r = float(p["r"])
        return (a + b) / 2, quat, np.array([r, L / 2, 0.0]), L / 2 + r, np.array([0, 0, 0, r, r, L / 2 + r])
    s = np.asarray(p["size"], float)
    return np.asarray(p["c"], float), np.asarray(p["quat"], float), s, float(s.max()), np.r_[0, 0, 0, s]


def mujoco_quat_from_z(z, out):
    import mujoco

    mujoco.mju_quatZ2Vec(out, z)


# ---------------------------------------------------------------- ischial pads: carried by the pelvis when sitting
ISCHIAL = dict(half_spacing=0.06, behind=0.02, size=(0.04, 0.05, 0.03))
# Not added by default (measured): on a hard platform, ischial pads level with the thigh geoms bear almost no load (support is at
# the thigh roots and buttocks), yet sit about 5 cm below the sitting skin, raising the "geoms outside the skin" p98 of the trunk
# group when sitting from 11.9 mm to 53 mm, over the limit. Sitting stably comes from the sitting set of geoms and the posture tone,
# not from them.
USE_ISCHIAL_PADS = False


def ischial_pads(human, sit):
    """Ischial tuberosities: two flat ellipsoids on the pelvis (root), present only in the sitting set (in the rest set they are
    small spheres hidden in the pelvis that grow by blending with hip flexion).
    Why: with linear blend skinning the buttock skin is lifted by the thighs when sitting, so geoms fitted to the skin seat only on
    the back of the thighs; the pelvis hangs, and he sits on a line along the back of the thighs and tips backward.
    A seated person's weight rests mainly on both ischial tuberosities and the back of the thighs (seated pressure peaks under the
    ischial tuberosities). Position: half_spacing from the midline on each side (the ischial tuberosities of women are about 12 cm
    apart), behind the hip joint centres by behind, the bottom level with the lowest point of the seated thigh geoms (seating
    together with the thighs). Returns (to add to the rest set, to add to the sitting set), both in root local coordinates."""
    skin = skin_surface(human)
    pose = _pose_sets(human, skin)[0]
    T, _Vs = pose["T"], pose["V"]
    # lowest point of the seated thigh geoms (sitting set): the ischial pads are level with it and seat together
    z_seat = 1e9
    rng = np.random.default_rng(0)
    for side in "LR":
        name = f"upperleg01.{side}"
        Rb, pb = T[name]
        hb = human.heads[human.idx(name)]
        for q in sit[name]:
            S = prim_surface(_as_np(dict(q, **{k: np.asarray(q[k]) + hb for k in ("a", "b", "c") if k in q})), 600, rng)
            z_seat = min(z_seat, float(((S - hb) @ Rb.T + pb)[:, 2].min()))
    Rr, pr = T["root"]
    hr = human.heads[human.idx("root")]
    hipL, hipR = T["upperleg01.L"][1], T["upperleg01.R"][1]
    mid = (hipL + hipR) / 2
    back = Rr[:, 1] * np.array([1, 1, 0])
    back /= np.linalg.norm(back)
    lat = Rr[:, 0]
    sx, sy, sz = ISCHIAL["size"]
    rest_add, sit_add = [], []
    for side in (1, -1):
        cw = mid + lat * side * ISCHIAL["half_spacing"] + back * ISCHIAL["behind"]
        cw[2] = z_seat + sz
        c_local = Rr.T @ (cw - pr) + hr
        q = R.from_matrix(Rr.T).as_quat(
            scalar_first=True
        )  # axis-aligned in the world (x left-right, y front-back, z up-down)
        sit_add.append(dict(type="ellipsoid", c=c_local.tolist(), quat=q.tolist(), size=[sx, sy, sz]))
        rest_add.append(dict(type="ellipsoid", c=c_local.tolist(), quat=q.tolist(), size=[MIN_RADIUS] * 3))
    return rest_add, sit_add


# ---------------------------------------------------------------- tissue contact
# Why:
#   1. With tissue solref in the "direct stiffness" form (-k/m_ref, -b), the spring acts in acceleration terms: whatever hits it,
#      the deepest penetration is ~ v/sqrt(k/m_ref), so a 0.5 m drop onto the belly sinks 7-9 cm; past the outer layer it meets
#      overlapping ellipsoids inside the head and trunk, with single-step forces from thousands of newtons up to meganewtons that
#      fling things away. At rest solimp 0.99-0.999 hardly lets anything in, so the "softness" is invisible statically and only
#      harmful on impact.
#   2. The self-collision partner table was incomplete (82 of 194 part pairs never collided), with nearly half the upper arm
#      removed wholesale and overlapping blocks excluded wholesale.
# Approach:
#   a. Tissue uses the time-constant form solref = (tc, zeta), tc = 2 timesteps (the stiffest the engine allows), zeta = 1
#      (critically damped, no rebound); contact stiffness does not depend on how heavy the impactor is, and the impact
#      penetration is ~ the distance covered in one timestep (2 ms x v, set by the discrete time, not by contact parameters),
#      pushed out within a few steps. The per-part tissue stiffness (body.yaml tissue) does not enter the contact parameters; it
#      only feeds contact_force's tissue spring estimate of the impact force (tissue_est_n).
#   b. Ellipsoids added inside only to fit the outer shape and fully enclosed by other blocks (body.yaml contact.internal) do not
#      meet other things.
#   c. Self-collision by class (SELF3_CLASSES: head-neck, chest (spine01, 03), pelvis and lower belly (spine05, root), upper arm,
#      hand-forearm, five fingers, leg) pairwise (SELF3_PARTNERS); wholesale exclusion is replaced by "cut-down blocks used only for
#      collision" (proxies, <prefix>scol_<bone>_<index>): blocks that already overlap in the rest pose and the five openings get the
#      overlapping face cut inward (body.yaml contact.proxy, millimetres cut per face) until they no longer overlap (2 mm
#      margin); blocks cut too small do not take part in self-collision ("drop"). Proxies meet only the resident himself (no bit 0)
#      and follow the sitting blend of their original blocks (sync_proxies).
#      Parent-child bodies (pelvis-thigh, thigh-lower leg, adjacent spine segments) are still filtered by the engine: they overlap
#      at the joints by design, which the joint limits handle.
SELF3_CLASSES = [
    ("head", r"^(neck01|head)$"),
    ("chest", r"^(spine01|spine03)$"),
    ("pelvis", r"^(spine05|root)$"),
    ("uarm", r"^upperarm01\.[LR]$"),
    ("hand", r"^(lowerarm01|wrist|metacarpal\d)\.[LR]$"),
    ("f1", r"^finger1-\d\.[LR]$"),
    ("f2", r"^finger2-\d\.[LR]$"),
    ("f3", r"^finger3-\d\.[LR]$"),
    ("f4", r"^finger4-\d\.[LR]$"),
    ("f5", r"^finger5-\d\.[LR]$"),
    ("leg", r"^(upperleg01|lowerleg01|foot)\.[LR]$"),
]
SELF3_BITS = {
    "head": 9,
    "chest": 10,
    "pelvis": 22,
    "uarm.L": 11,
    "uarm.R": 12,
    "hand.L": 13,
    "hand.R": 14,
    "leg.L": 15,
    "leg.R": 16,
    "f1.L": 17,
    "f2.L": 18,
    "f3.L": 19,
    "f4.L": 20,
    "f5.L": 21,
    "f1.R": 24,
    "f2.R": 25,
    "f3.R": 26,
    "f4.R": 27,
    "f5.R": 28,
    "headp": 4,
    "uarmp.L": 5,
    "uarmp.R": 6,
    "legp.L": 29,
    "legp.R": 30,
}  # bit 23 is used by the glasses
# Two-layer self-collision for head/neck, upper arms and legs. Hands, forearms and fingers rest on the thighs and the belly in the
# openings and reach the face, the neck and the other shoulder, so the hand/finger contacts of these classes stay on their ORIGINAL
# blocks (key "head", "uarm.X", "leg.X": the same surface as version 2), while every other partner (trunk, the other limbs, the head)
# meets the cut proxy of the block (key "headp", "uarmp.X", "legp.X"). A proxy cut or dropped to clear a joint or an opening therefore
# never opens a hole for the hands, and never lowers a hand that rests on the thigh.
TWO_LAYER = ("head", "uarm", "leg")
HANDISH = ("hand", "f1", "f2", "f3", "f4", "f5")
LEG_PELVIS = False  # thigh proxies vs pelvis / lower trunk (spine05, root): off (the blocks around the hip joint overlap by design; joint limits handle it)
ADJACENT_FINGERS = ({"f2", "f3"}, {"f3", "f4"}, {"f4", "f5"})
SELF3_VARIANT_BITS = (
    7,
    8,
)  # bits for blocks with an exclusion list (bits used elsewhere in the room: 0, 1 (a robot), 2, 3, 23)


def _self3_split(k):
    kind, side = (k.split(".") + [""])[:2]
    proxy = kind.endswith("p") and kind[:-1] in TWO_LAYER
    return (kind[:-1] if proxy else kind), side, proxy


def _self3_rule(a, b):
    """Whether two classes collide (symmetric): the same class does not (segments of one finger, trunk segments and the two
    head-neck segments are left to parent-child filtering and joint limits); the palm (with forearm) and fingers of the same hand do
    not (they touch anyway when making a fist or opposing); adjacent fingers of the same hand (index-middle, middle-ring,
    ring-little) do not (they touch anyway when closed); the thumb with other fingers, non-adjacent fingers, the two hands, and all
    other classes do.
    Layers (TWO_LAYER): an original-block key meets only hands and fingers; a proxy key meets everything else.
    Legs do not meet the pelvis unless LEG_PELVIS."""
    ka, sa, pa = _self3_split(a)
    kb, sb, pb = _self3_split(b)
    for k1, p1, k2, p2 in ((ka, pa, kb, pb), (kb, pb, ka, pa)):
        if k1 in TWO_LAYER and not p1 and k2 not in HANDISH:
            return False
        if p1 and k2 in HANDISH:
            return False
    # trunk segments do not collide with each other (adjacent parent-child pairs are filtered by the engine, the ones further apart rely on
    # the spine limits)
    if (ka, sa) == (kb, sb) or {ka, kb} == {"chest", "pelvis"}:
        return False
    if {ka, kb} == {"leg", "pelvis"} and not LEG_PELVIS:
        return False
    fa, fb = ka.startswith("f"), kb.startswith("f")
    if sa and sa == sb and ((fa and kb == "hand") or (fb and ka == "hand")):
        return False
    if fa and fb and sa == sb and {ka, kb} in ADJACENT_FINGERS:
        return False
    return True


SELF3_PARTNERS = {a: tuple(b for b in SELF3_BITS if _self3_rule(a, b)) for a in SELF3_BITS}
# proxy name: <prefix>scol_<bone>_<index> (same index as the original); geoms_of recognises only col_, so proxies stay out of mass, forces
# and blending
PROXY_TAG = "scol_"
PROXY_MIN = 0.002  # each semi-axis / radius of a proxy is at least this after cutting (m)
_CONTACT = weakref.WeakKeyDictionary()  # Keep only detached arrays in the per-model proxy records.
# Per-body contact tables (internal blocks, exclusions, proxy cuts) for bodies other than the S01 resident: prefix -> the "contact"
# section to use instead of body.yaml's (whose block names and cuts belong to the S01 resident's fit). Household members register
# theirs here (src/robocare/resident/household.py) before install; a prefix not listed uses body.yaml.
PREFIX_CONTACT = {}


def contact_cfg(prefix=None):
    if prefix is not None and prefix in PREFIX_CONTACT:
        return PREFIX_CONTACT[prefix]
    from .body import config

    return config().get("contact") or {}


def self3_class(bone):
    import re

    for c, pat in SELF3_CLASSES:
        if re.search(pat, bone):
            return c if c in ("head", "chest", "pelvis") else f"{c}.{bone[-1]}"
    return None


def self3_keys(cls):
    """(key on the original block, key on the proxy-or-original block) for a base class. Only legs have the extra original layer."""
    if cls is None:
        return None, None
    kind, side = (cls.split(".") + [""])[:2]
    if kind in TWO_LAYER:
        return cls, kind + "p" + ("." + side if side else "")
    return None, cls


def self3_layer(a, b):
    """Which layer two base classes (self3_class) collide on: "orig" (leg vs hand / finger: the original leg block against the
    hand side's collision block), "proxy" (proxy-or-original blocks on both sides), or None for no class-level contact.
    Foot against pelvis and own thigh is selected separately on original foot blocks in apply_contact, before any proxy
    drops. check_heel_pairs verifies the resulting masks and actual clearance in rest and seated poses."""
    if a is None or b is None:
        return None
    oa, pa = self3_keys(a)
    ob, pb = self3_keys(b)
    if (oa and pb in SELF3_PARTNERS[oa]) or (ob and pa in SELF3_PARTNERS[ob]):
        return "orig"
    return "proxy" if pb in SELF3_PARTNERS[pa] else None


def self3_partner(a, b):
    return self3_layer(a, b) is not None


def cut_prim(p, cut):
    """Cut primitive p (a dict in bone local coordinates) by cut: for an ellipsoid cut = 6 values (m), how far each face -x, +x, -y,
    +y, -z, +z moves inward (the geom's own principal axes); for a capsule cut = 3 values, how much the radius, the a end and the b
    end shrink. Returns a new dict; dimensions cut below PROXY_MIN are set to PROXY_MIN."""
    q = _as_np(dict(p))
    c = np.asarray(cut, float)
    if q["type"] == "capsule":
        a, b = np.asarray(q["a"], float), np.asarray(q["b"], float)
        L = float(np.linalg.norm(b - a))
        u = (b - a) / max(L, 1e-12)
        rn, rp = min(c[1], L / 2), min(c[2], L / 2)
        q["a"], q["b"] = a + u * rn, b - u * rp
        if np.linalg.norm(q["b"] - q["a"]) < 1e-5:
            q["b"] = q["a"] + u * 1e-5
        q["r"] = max(float(q["r"]) - c[0], PROXY_MIN)
    else:
        Rm = R.from_quat(q["quat"], scalar_first=True).as_matrix()
        sz = np.asarray(q["size"], float)
        # each face moves in at most to the centre (when the sitting blend shrinks this block, proportional cuts never cut through)
        rn, rp = np.minimum(c[0::2], sz), np.minimum(c[1::2], sz)
        new = np.maximum(sz - (rn + rp) / 2, PROXY_MIN)
        shift = (rn - rp) / 2
        q["size"], q["c"] = new, np.asarray(q["c"], float) + Rm @ shift
    for k in ("a", "b", "c", "size", "quat"):
        if k in q:
            q[k] = [float(v) for v in q[k]]
    q.pop("role", None)
    return q


def proxy_table(prefix=None):
    """{original block name (without prefix and col_, e.g. "upperarm01.L_0"): cut list or "drop"}, from body.yaml contact.proxy
    (or the body's own table, PREFIX_CONTACT)."""
    return dict(contact_cfg(prefix).get("proxy") or {})


def proxy_xml(prefix, bone, prims):
    """The proxies of one bone (not colliding by default; apply_contact switches them on). Only for blocks in the proxy table that
    are not drop."""
    tab = proxy_table(prefix)
    s = ""
    for k, p in enumerate(prims):
        cut = tab.get(f"{bone}_{k}")
        if cut is None or cut == "drop":
            continue
        q = cut_prim(p, cut)
        name = f"{prefix}{PROXY_TAG}{bone}_{k}"
        if q["type"] == "capsule":
            a, b = q["a"], q["b"]
            s += (
                f'<geom name="{name}" type="capsule" size="{q["r"]:.5f}" fromto="{a[0]:.5f} {a[1]:.5f} {a[2]:.5f} {b[0]:.5f} {b[1]:.5f} {b[2]:.5f}" '
                f'contype="0" conaffinity="0" group="5" rgba="1 0.6 0.2 0.3" density="0"/>'
            )
        else:
            c, qq, z = q["c"], q["quat"], q["size"]
            s += (
                f'<geom name="{name}" type="ellipsoid" size="{z[0]:.5f} {z[1]:.5f} {z[2]:.5f}" pos="{c[0]:.5f} {c[1]:.5f} {c[2]:.5f}" '
                f'quat="{qq[0]:.6f} {qq[1]:.6f} {qq[2]:.6f} {qq[3]:.6f}" contype="0" conaffinity="0" group="5" rgba="1 0.6 0.2 0.3" density="0"/>'
            )
    return s


def proxies_of(model, prefix="p_"):
    """{proxy geom id: original geom id}."""
    import mujoco

    tag, ptag = prefix + "col_", prefix + PROXY_TAG
    names = {}
    for g in range(model.ngeom):
        n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if n.startswith(tag) or n.startswith(ptag):
            names[n] = g
    out = {}
    for n, g in names.items():
        if n.startswith(ptag):
            src = names.get(tag + n[len(ptag) :])
            if src is not None:
                out[g] = src
    return out


def apply_contact(model, prefix="p_"):
    """The tissue contact parameters: called after dynamic.Body._contact_params sets the basic contact parameters (via
    grip_contact); Body's mj_setConst then recomputes the body masks.
    Original blocks: solref / solimp of the skin material's contact class (materials.SPECIAL "tissue"); they meet only other things (contype 0, conaffinity 1), and those in
    the internal table meet nothing;
    self-collision: each block is classified by SELF3_CLASSES and gets its own class bit and its partner classes' bits; where the
    proxy table gives a cut, the proxy takes part instead of the original, and drop blocks do not take part.
    Returns dict(n_geoms, n_internal, n_proxy, n_drop, n_self)."""
    cfg = contact_cfg(prefix)
    from robocare.physics.materials import contact_class, contact_of

    tissue = contact_class(contact_of("skin"))  # the skin material's class (SPECIAL "tissue"): the single source
    sr = np.asarray([float(x) for x in tissue["solref"].split()], float)
    si = np.asarray([float(x) for x in tissue["solimp"].split()], float)
    internal = set(cfg.get("internal") or ())
    excl_tab = {k: frozenset(v) for k, v in (cfg.get("exclude") or {}).items()}
    tab = proxy_table(prefix)
    tag = prefix + "col_"
    gs = geoms_of(model, prefix)
    prox = proxies_of(model, prefix)
    src2prox = {s: p for p, s in prox.items()}
    import mujoco

    n_int = n_self = n_drop = 0

    # Self-collision bits: one per class; blocks in the exclude table (those that can neither be cut nor removed: resting against
    # another part in an opening while overlapping a whole class) take one extra bit per (class, classes not met) (a variant).
    # Exclusions only apply to the proxy-or-original key (for legs: the "legp" layer); names in the table are base classes.
    def base(k):
        kind, side, _ = _self3_split(k)
        return kind + ("." + side if side else "")

    combos = set()
    for g, bone in gs.items():
        nm = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "")[len(tag) :]
        c = self3_class(bone)
        if c is not None and excl_tab.get(nm):
            combos.add((self3_keys(c)[1], excl_tab[nm]))
    vbit = {(c, frozenset()): b for c, b in SELF3_BITS.items()}
    for c, e in sorted(combos, key=lambda x: (x[0], sorted(x[1]))):
        if len(vbit) - len(SELF3_BITS) >= len(SELF3_VARIANT_BITS):
            raise ValueError("too many self-collision exclusion variants for the free collision bits")
        vbit[(c, e)] = SELF3_VARIANT_BITS[len(vbit) - len(SELF3_BITS)]

    def masks(c, e):
        ca = 0
        for (c2, e2), b in vbit.items():
            if c2 in SELF3_PARTNERS[c] and base(c2) not in e and base(c) not in e2:
                ca |= 1 << b
        return 1 << vbit[(c, e)], ca

    for g, bone in gs.items():
        name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "")[len(tag) :]
        model.geom_solref[g] = sr
        model.geom_solimp[g] = si
        model.geom_contype[g] = 0
        model.geom_conaffinity[g] = 0 if name in internal else 1
        n_int += name in internal
        cls = self3_class(bone)
        if cls is None or name in internal:
            continue
        okey, pkey = self3_keys(cls)
        if okey is not None:  # two-layer classes: hand / finger contacts stay on the original block
            ct, ca = masks(okey, frozenset())
            if bone.startswith("foot."):
                # Only the foot accepts the pelvis and its own leg's original blocks. This lets a heel meet the
                # buttocks or the back of the thigh. MuJoCo filters the same foot and its direct parent (shin).
                ca |= (1 << SELF3_BITS[okey]) | (1 << SELF3_BITS["pelvis"])
            model.geom_contype[g] = int(model.geom_contype[g]) | ct
            model.geom_conaffinity[g] = int(model.geom_conaffinity[g]) | ca
        t = tab.get(name)
        if t == "drop":
            n_drop += 1
            continue
        tgt = src2prox.get(g) if t is not None else g
        if tgt is None:
            continue
        ct, ca = masks(pkey, excl_tab.get(name, frozenset()))
        model.geom_contype[tgt] = int(model.geom_contype[tgt]) | ct
        model.geom_conaffinity[tgt] = int(model.geom_conaffinity[tgt]) | ca
        n_self += 1
    # proxies: the same contact parameters as the originals
    for p, s in prox.items():
        model.geom_solref[p] = sr
        model.geom_solimp[p] = si
        model.geom_friction[p] = model.geom_friction[s]
        model.geom_condim[p] = 3
        if hasattr(model, "geom_sameframe"):
            model.geom_sameframe[p] = 0  # must follow the original block's pose at run time
    P = np.array(sorted(prox), int)
    S = np.array([prox[p] for p in P], int)
    tag_p = prefix + PROXY_TAG
    cut = np.zeros((len(P), 6))
    for i, p in enumerate(P):
        c = tab.get((mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(p)) or "")[len(tag_p) :])
        c = np.asarray(c, float)
        cut[i, : len(c)] = c
    st = _CONTACT.setdefault(model, {})
    st[prefix] = dict(dst=P, src=S, cap=model.geom_type[S] == mujoco.mjtGeom.mjGEOM_CAPSULE, cut=cut)
    _FREF_MASK.pop(model, None)
    sync_proxies(model)
    return dict(n_geoms=len(gs), n_internal=n_int, n_proxy=len(P), n_drop=n_drop, n_self=n_self)


def cut_geom(pos, quat, size, cap, cut):
    """Geom-frame form of cut_prim for compiled geoms (arrays of n geoms: geom_pos, geom_quat, geom_size, capsule mask, cuts n x 6):
    the cut geoms' (pos, size). Ellipsoids: each face moves inward along the geom's own axes, at most to the centre; capsules (local z
    is the axis, -z the a end): the radius and both ends shrink."""
    from scipy.spatial.transform import Rotation as _R

    pos, size, cut = np.atleast_2d(pos), np.atleast_2d(size), np.atleast_2d(cut)
    cap = np.atleast_1d(cap)
    Rm = _R.from_quat(np.atleast_2d(quat), scalar_first=True).as_matrix()
    new_pos = pos.copy()
    new_size = size.copy()
    e = ~cap
    if e.any():
        rn, rp = np.minimum(cut[e][:, 0::2], size[e]), np.minimum(cut[e][:, 1::2], size[e])
        new_size[e] = np.maximum(size[e] - (rn + rp) / 2, PROXY_MIN)
        new_pos[e] = pos[e] + np.einsum("nij,nj->ni", Rm[e], (rn - rp) / 2)
    if cap.any():
        half = size[cap][:, 1]
        rn, rp = np.minimum(cut[cap][:, 1], half), np.minimum(cut[cap][:, 2], half)
        new_size[cap, 0] = np.maximum(size[cap][:, 0] - cut[cap][:, 0], PROXY_MIN)
        new_size[cap, 1] = np.maximum(half - (rn + rp) / 2, 1e-5)
        new_pos[cap] = pos[cap] + Rm[cap][:, :, 2] * ((rn - rp) / 2)[:, None]
    return new_pos, new_size


def sync_proxies(model):
    """Proxies follow their originals (after the sitting blend changes the originals' geom_pos / quat / size): pose and size
    recomputed with the same cuts. Does nothing without proxies. Called after dynamic.Body.update_shape."""
    try:
        records = _CONTACT.get(model)
    except TypeError:
        # Standalone shape arrays cannot be registered as MuJoCo models.
        return
    if records:
        for st in records.values():
            _sync_proxies(model, st)


def _sync_proxies(model, st):
    if not len(st["dst"]):
        return
    P, S, cap, cut = st["dst"], st["src"], st["cap"], st["cut"]
    last = st.get("last")
    fast = acceleration.current()
    if (
        fast is not None
        and last is not None
        and hasattr(model, "geom_sameframe")
        and fast.proxies_current(S, P, model.geom_pos, model.geom_quat, model.geom_size, model.geom_sameframe, last)
    ):
        return
    pos, quat, size = model.geom_pos[S], model.geom_quat[S], model.geom_size[S]
    key = np.concatenate([pos.ravel(), quat.ravel(), size.ravel()])
    if (
        last is not None
        and np.array_equal(last, key)
        and not (hasattr(model, "geom_sameframe") and model.geom_sameframe[P].any())
    ):
        return  # sources unchanged since the last sync (update_shape runs every step)
    st["last"] = key
    new_pos, new_size = cut_geom(pos, quat, size, cap, cut)
    model.geom_pos[P] = new_pos
    model.geom_quat[P] = quat
    model.geom_size[P] = new_size
    if hasattr(
        model, "geom_sameframe"
    ):  # the compiler may have marked a proxy "same frame as the body" (e.g. a sitting
        model.geom_sameframe[P] = 0  # block that is a small axis-aligned sphere at rest); keep it following geom_quat
    rb = np.where(cap, new_size[:, 0] + new_size[:, 1], new_size.max(1))
    model.geom_rbound[P] = rb
    aabb = np.zeros((len(P), 6))
    aabb[:, 3:] = np.where(
        cap[:, None], np.c_[new_size[:, 0], new_size[:, 0], new_size[:, 0] + new_size[:, 1]], new_size
    )
    model.geom_aabb[P] = aabb
