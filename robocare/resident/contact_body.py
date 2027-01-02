"""The resident's collision geoms: combinations of capsules and ellipsoids fitted to the skin (the Anny body mesh of
robocare/resident/body_model.py), in place of the 17 coarse capsules.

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
rest.

Use (before building the model):
    from robocare.resident import contact_body
    contact_body.install(human)          # human.body_xml() then has these geoms (and the self-collision proxies),
                                         # not colliding by default (contype=conaffinity=0)
    model, data = build(scene, [human])
    ... robocare.resident.body.Body(model, data, human) switches them on (contact parameters: apply_contact)

The fitted shapes are stored in robocare/resident/data/contact_shapes.json with the hash of the body mesh they belong to. They come
from internal tools that are not part of this repository.
"""

import hashlib
import json
import os
import weakref

import numpy as np
from scipy.spatial.transform import Rotation as R

from robocare import acceleration, paths

# The fitted shapes belong to the resident: the openings and the settled rooms were made with exactly these. One file, three parts:
# "rest" (rest_shapes), "seated" (seated_shapes) and "palm_pads" (palm_pads), each with the version of its method; the key "body_hash"
# (_skin_hash) says which body mesh they belong to. A part is used only when the hash and its version match.
SHAPES = os.path.join(paths.PACKAGE, "resident", "data", "contact_shapes.json")


# Further bodies (household members) and the S01 tight set: one file, one row per body, keyed by the body's quantized hash
# (and "s01_tight"). Read only.
BODIES = os.path.join(paths.PACKAGE, "resident", "data", "contact_shapes_bodies.json")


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
    if _file(human)[0] != SHAPES:  # another body (a household member): not his shapes
        return {}
    if rec.get("body_qhash") != _skin_qhash(human):  # an older elder fit can refer to different blocks by index
        return {}
    return rec.get("geoms", {})


class UnpublishedBody(RuntimeError):
    """A body mesh with no published contact shapes."""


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


def _file(human):
    """(file, row) with the shapes of this body: (SHAPES, None), the S01 resident's own file, when the body matches it (exact hash,
    quantized hash, or a declared compatible hash), otherwise (BODIES, <quantized hash>), its row of contact_shapes_bodies.json."""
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
    return BODIES, qhash


def _stored(human, part, version):
    """The stored part ("rest" | "seated" | "palm_pads", a dict with version, bones, ...) for this body mesh and this version of the
    method; otherwise None."""
    where, row = _file(human)
    got = (_read(SHAPES) if where == SHAPES else body_record(row) or {}).get(part)
    return got if got and got.get("version") == version else None


def _published(human, part, version):
    """The stored part, or an error that names the body. For the S01 resident a missing part means the environment produces another
    body mesh than the one his shapes belong to (package versions)."""
    got = _stored(human, part, version)
    if got is None:
        raise UnpublishedBody(
            f"no published contact shapes ({part}) for body mesh {_skin_qhash(human)} (prefix {human.prefix!r}); the S01 resident's "
            f"published shapes are for {_read(SHAPES).get('body_hash')}. Check the environment (torch / anny / numpy versions)"
        )
    return got


# The version of the published shapes. Version 7 bounds the shape by its own segment and includes fitted bearing pads.
VERSION = 7

MIN_RADIUS = 0.004


# ---------------------------------------------------------------- signed distances
def sd_capsule(P, a, b, r):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1) - r


def sd_ellipsoid_approx(P, c, Rm, s):
    """Approximation accurate enough near the surface (Quilez): k0 (k0 - 1) / k1."""
    q = (P - c) @ Rm
    k0 = np.linalg.norm(q / s, axis=1)
    k1 = np.linalg.norm(q / (s * s), axis=1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-12)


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


#                     15.9, limbs 17.8 mm, over the limit) and below the seated pelvis it was even worse (geoms 19 mm under the skin).
#                     The linear blend skinning deformation at 86 deg hip flexion cannot be followed by rigid geoms, so it is off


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


def rest_shapes(human):
    """The published shapes {bone name: [primitive, ...]} in rest-pose coordinates relative to the bone head (= body local
    coordinates)."""
    return _published(human, "rest", VERSION)["bones"]


# ---------------------------------------------------------------- palm pads
# Why: a hand resting on the bed or on a thigh bears weight only on fingertips and knuckles (the metacarpal capsules sit 4-6 mm
# deeper than the palm skin), and slides in steps at the friction limit. Anatomically a hand laid flat bears weight on the thenar
# and hypothenar eminences and the finger pads. Each hand gets three flat ellipsoids:
#   thenar, hypothenar, palm (distal palm, the strip under the metacarpal heads, the third bearing point when laid flat).
# Fit: in the rest pose take the patch of palm skin (vertices facing palmward that belong to the palm bones, split into three by
#   position in the palm frame); the top of each ellipsoid sits just under the skin, no skin vertex enters the ellipsoid and its
#   surface does not stick out of the skin (no bulge); it hangs on the bone with the largest summed skin weight over the patch and
#   follows it. Fitted on the left hand and mirrored to the right (the body mesh is left-right symmetric). Geom names
#   stay <prefix>col_<bone>_<index>, so they fall into self_contact group a and the "hand" tissue parameters by themselves.
# Contact: palm pads and fingertips (the finger*-3 capsules) use condim 4 with torsional friction PAD_TORSION (official
#   documentation, Modeling, "Preventing slip") - see grip_contact().
PALM_PADS = True
PALM_VERSION = 5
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


def palm_pads(human):
    """Palm pads of both hands: {bone name: [primitives (with role), ...]}, coordinates relative to the bone head (written like
    rest_shapes)."""
    return _published(human, "palm_pads", PALM_VERSION)["bones"]


def palm_trim(human):
    """The palm edge trim that belongs to the palm pads (one to one with the original blocks)."""
    return _published(human, "palm_pads", PALM_VERSION).get("trim", {})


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
    """Switch palm pad, sole pad and fingertip contacts to condim 4 (adds torsional friction). Call after body.Body has set the contact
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
    bones = bones if bones is not None else rest_shapes(human)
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
    human._contact_body_sit = seated_shapes(human)
    # the rest set gets the matching small spheres, so the two sets correspond one to one
    for b, extra in sit_rest_extra(human).items():
        bones = dict(bones)
        bones[b] = list(bones[b]) + extra
    human._contact_body = bones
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


# ---------------------------------------------------------------- sitting: a second set of parameters for pelvis, lower trunk and thighs
# With linear blend skinning at 86-90 deg hip flexion, the skin of the buttocks and the back of the thighs moves as a blend of
# several bones, which rigid geoms hanging on single bones cannot follow: with the set fitted in the rest pose, one lower-trunk
# ellipsoid sits 12-16 mm below the skin after sitting down, so he sits on a single point with the thighs hanging. These bones get a
# second set fitted to the skin of a sitting pose, matching the rest set one to one in number and kind; at run time the shapes are
# blended continuously between the two sets by hip flexion (body.Body.step), never switched in one step, so there is no
# switching impact.
# lower legs blend by knee flexion, upper arm and forearm by the elbow, the rest by the hip
SIT_BONES = r"^(root|spine05|spine03|upperleg01|lowerleg01|upperarm01|lowerarm01)"
# 6: preserve the segment bounds when fitting the flexed joints and any additional seat pads.
SIT_VERSION = 6
SIT_BLEND_DEG = (
    48.0,
    66.0,
)  # hip (knee) flexion below 48 deg uses the rest set, above 66 deg the sitting set, smoothstep in
#                                       between (with knee flexion 68 deg in the wheelchair a 50-80 deg band blends only to 0.67, a shape
#                                       like neither set; the semi-reclined hip at about 46 deg stays out of the transition)
# elbow: below 20 deg flexion the rest (straight arm) set, above 60 deg the flexed-elbow set (lying 11 deg, semi 59-64 deg, sitting postures
# 66-98 deg)
ELBOW_BLEND_DEG = (20.0, 60.0)
_INSTALLED = {}  # prefix -> (rest set, sitting set): for Body when it has no human


def seated_shapes(human):
    """The sitting set {bone name: [primitive, ...]} (local coordinates relative to the bone head, one to one with the primitives of
    the same bone in rest)."""
    return _published(human, "seated", SIT_VERSION)["bones"]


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
    (body.Body.sit_weights). lim is a HingeFlex (made for single-axis joints by body.Body._setup_blend): the value of that
    flexion axis in qpos is the anatomical flexion angle."""
    return float(np.degrees(qpos[lim.hinge_qadr]))


class HingeFlex:
    """The "flexion axis" of a single-axis joint, for joint_flex_deg (name = bone name, hinge_qadr = that axis's index in qpos)."""

    def __init__(self, name, hinge_qadr):
        self.name, self.hinge_qadr = name, int(hinge_qadr)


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
# theirs here (robocare/resident/household.py) before install; a prefix not listed uses body.yaml.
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
    """The tissue contact parameters: called after body.Body._contact_params sets the basic contact parameters (via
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
    recomputed with the same cuts. Does nothing without proxies. Called after body.Body.update_shape."""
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
