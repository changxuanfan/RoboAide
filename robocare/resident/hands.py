"""Surface relief of the drawn hands after garment layering.

The hand scales from the wrist to the end of the middle finger. All relief parameters are modelling
choices in millimetres at adult size. The rest mesh, skeleton and fitted contacts keep their original
values. Fairing opens sharp folds in the base skin, then age controls the prominence of the knuckles,
metacarpal hollows and dorsal pads. Palm creases only displace inwards.
"""

import numpy as np

KNUCKLE_MM = (1.4, 1.6, 1.3, 1.0)
PIP_MM = 0.5
HOLLOW_MM = 0.9
FLAT_MM = (0.7, 0.5)
ADULT_HAND_M = 0.178
#                 Anny age: 0 (birth) 0.05 (1 y) 0.215 (4 y) 0.415 (11 y) 0.77 (18 y) 0.83 (64 y) 1.0 (110 y)
_AGE = (0.0, 0.05, 0.215, 0.415, 0.77, 0.83, 1.0)
_BONY = (-0.9, -0.8, 0.0, 0.5, 1.0, 1.0, 1.4)  # knuckles (negative: dimples)
_HOLLOW = (0.0, 0.0, 0.1, 0.5, 1.0, 1.0, 1.6)
_FLAT = (0.0, 0.0, 0.2, 0.55, 1.0, 1.0, 1.6)
_FAT = (1.0, 1.0, 0.6, 0.15, 0.0, 0.0, 0.0)  # infant character: dorsal fat pad, palm creases, wrist rolls
FAT_PAD_MM = 4.5
CREASE_MM = 1.8
ROLL_MM = 2.0
# palm creases in palm coordinates (u: wrist 0 -> middle finger MCP 1; v: index MCP -1 -> little finger MCP +1)
CREASES = (
    ((1.25, 0.70), (0.80, 0.72), (0.30, 0.80), (-0.25, 0.86), (-0.55, 0.92)),  # distal transverse ("heart line")
    ((-1.15, 0.74), (-0.60, 0.70), (0.00, 0.64), (0.60, 0.58)),  # proximal transverse ("head line")
    ((-1.15, 0.74), (-1.05, 0.55), (-0.85, 0.38), (-0.60, 0.22), (-0.35, 0.10)),
)  # thenar ("life line")


def _unit(v):
    return v / np.linalg.norm(v)


def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


FAIR_DEG = 48.0  # sharp creases at the fingertips, webs and thenar patch
FAIR_ITERS = 15
FAIR_RELIEF_M = 0.0014  # combined displacement at a faired vertex
FAIR_MAX_M = 0.00070


def _unit_rows(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True))


def _normal(V, F):
    return np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])


def fair_set(h, V, F):
    """Return hinges (shared edge, opposite vertices) of the hand triangles meeting at a sharp angle."""
    ids = [i for i, n in enumerate(h.labels) if n.startswith(("wrist", "metacarpal", "finger"))]
    F = F[(F < len(h.W)).all(1)]
    F = F[np.isin(h.W.argmax(1)[F], ids).all(1)]
    N = _unit_rows(_normal(V, F))
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    order = np.lexsort((E[:, 1], E[:, 0]))
    if not len(E):
        return np.empty((0, 4), dtype=int)
    E = E[order]
    both = (E[:-1] == E[1:]).all(1)
    i, j = order[:-1][both] % len(F), order[1:][both] % len(F)
    sel = (N[i] * N[j]).sum(1) < np.cos(np.radians(FAIR_DEG))
    edge = E[:-1][both][sel]
    return np.column_stack((edge, F[i[sel]].sum(1) - edge.sum(1), F[j[sel]].sum(1) - edge.sum(1)))


def _fair(V, F, hinges):
    """Open only sharp dihedrals by rotating their two sides apart, with the shared edge receiving the counter-motion."""
    if not len(hinges):
        return V.copy()
    # Only faces touching a moved vertex can change shape.
    F = F[np.isin(F, hinges).any(1)]
    idx, inv = np.unique(np.r_[F.ravel(), hinges.ravel()], return_inverse=True)
    F, H = inv[: F.size].reshape(-1, 3), inv[F.size :].reshape(-1, 4)
    rest = V[idx]
    P = rest.copy()
    N = _normal(P, F)
    limit = 0.25 * (N * N).sum(1)
    weights = np.sqrt(np.maximum(1, np.bincount(H.ravel(), minlength=len(P))))[:, None]
    for _ in range(FAIR_ITERS):
        p, q, u, v = P[H].transpose(1, 0, 2)
        edge = _unit_rows(q - p)
        a = u - p - ((u - p) * edge).sum(1, keepdims=True) * edge
        b = v - p - ((v - p) * edge).sum(1, keepdims=True) * edge
        length = np.minimum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
        a, b = _unit_rows(a), _unit_rows(b)
        dot = (a * b).sum(1, keepdims=True)
        excess = np.maximum(0.0, np.arccos(np.clip(-dot, -1, 1)) - np.radians(35))
        # Both incident triangles rotate, each taking half of a damped angular correction.
        step = 0.175 * length[:, None] * excess
        du, dv = step * _unit_rows(dot * a - b), step * _unit_rows(dot * b - a)
        mid = -0.5 * (du + dv)
        shift = np.zeros_like(P)
        np.add.at(shift, H, np.stack((mid, mid, du, dv), axis=1))
        delta = P + shift / weights - rest
        trial = rest + delta * np.minimum(
            1.0, FAIR_MAX_M / np.maximum(1e-12, np.linalg.norm(delta, axis=1, keepdims=True))
        )
        # A narrow triangle next to a nail can invert even under a small displacement. Keep its signed area.
        for _ in range(8):
            bad = (_normal(trial, F) * N).sum(1) < limit
            if not bad.any():
                P = trial
                break
            i = np.unique(F[bad])
            trial[i] = (trial[i] + P[i]) / 2
    out = V.copy()
    out[idx] = P
    return out


def sculpt(h, V, F, age):
    """The drawn skin's vertices V (Human.parts[0]["V"]; returns a new array) with the back-of-hand relief added to both hands.
    F: the skin's faces (vertex normals); age: Anny's age parameter."""
    from .contact_body import _palm_frame
    from .makehuman import vnormals

    n_body = len(h.W)
    hinges = fair_set(h, V, F)
    out = _fair(np.asarray(V, float), F, hinges)
    P = out[:n_body]
    N = vnormals(out, F)[:n_body]
    dom = h.W.argmax(1)
    bony, hollow, flat, fat = (float(np.interp(age, _AGE, t)) for t in (_BONY, _HOLLOW, _FLAT, _FAT))
    H = lambda n: np.asarray(h.heads[h.idx(n)], float)
    T = lambda n: np.asarray(h.tails[h.idx(n)], float)
    for s in "LR":
        w, along, nrm, across, _ = _palm_frame(h, s)
        hand = [
            h.idx(n)
            for n in h.labels
            if n.endswith("." + s) and (n.startswith(("wrist", "metacarpal", "finger", "lowerarm")))
        ]
        sel = np.flatnonzero(np.isin(dom, hand))
        k = 1e-3 * np.linalg.norm(T(f"finger3-3.{s}") - w) / ADULT_HAND_M  # mm at this hand's size, in m
        X, Nn = P[sel], N[sel]
        d = np.zeros(len(sel))

        def dorsal(axis):  # the back of the hand seen from a segment with this axis
            return _unit(-(nrm - (nrm @ axis) * axis))

        def facing(D, lo=0.25, hi=0.75):  # 0 on the palmar side and the flanks, 1 on the back
            return _smooth(Nn @ D, lo, hi)

        for i, f in enumerate((2, 3, 4, 5)):
            j = H(f"finger{f}-1.{s}")  # MCP joint centre
            m = _unit(j - H(f"metacarpal{f - 1}.{s}"))  # metacarpal axis
            D = dorsal(m)
            c = _unit(np.cross(m, D))
            r = X - j
            ra, rc = r @ m + 1.5 * k, r @ c  # centred 1.5 mm proximal: the metacarpal head
            d += (
                bony
                * KNUCKLE_MM[i]
                * k
                * np.exp(-(ra**2) / (2 * (5.5 * k) ** 2) - rc**2 / (2 * (4.5 * k) ** 2))
                * facing(D)
            )
            # proximal interphalangeal joint
            a1 = _unit(T(f"finger{f}-1.{s}") - j)
            D1 = dorsal(a1)
            r = X - H(f"finger{f}-2.{s}")
            d += (
                bony
                * PIP_MM
                * k
                * np.exp(
                    -(((r @ a1) + 1.0 * k) ** 2) / (2 * (4.0 * k) ** 2)
                    - (r @ _unit(np.cross(a1, D1))) ** 2 / (2 * (3.5 * k) ** 2)
                )
                * facing(D1)
            )
            # dorsal flattening of the proximal and middle phalanges (none at the joints)
            for seg, amt in zip((1, 2), FLAT_MM):
                a, b = H(f"finger{f}-{seg}.{s}"), T(f"finger{f}-{seg}.{s}")
                ax = _unit(b - a)
                t = ((X - a) @ ax) / np.linalg.norm(b - a)
                own = dom[sel] == h.idx(f"finger{f}-{seg}.{s}")
                prof = np.sin(np.pi * np.clip((t - 0.12) / 0.76, 0, 1)) ** 1.5
                d -= flat * amt * k * prof * facing(dorsal(ax), 0.2, 0.9) * own
        # hollows between neighbouring metacarpals
        for f in (2, 3, 4):
            p0 = (H(f"finger{f}-1.{s}") + H(f"finger{f + 1}-1.{s}")) / 2
            p1 = (H(f"metacarpal{f - 1}.{s}") + H(f"metacarpal{f}.{s}")) / 2
            ax = p1 - p0
            ln = np.linalg.norm(ax)
            ax = ax / ln
            D = dorsal(ax)
            c = _unit(np.cross(ax, D))
            r = X - p0
            u = (r @ ax) / ln
            prof = _smooth(u, 0.10, 0.30) * (1 - _smooth(u, 0.60, 0.88))
            d -= hollow * HOLLOW_MM * k * np.exp(-((r @ c) ** 2) / (2 * (4.0 * k) ** 2)) * prof * facing(D)
        # the thumb: a small knuckle at its MCP joint
        j = H(f"finger1-2.{s}")
        a1 = _unit(T(f"finger1-2.{s}") - j)
        r = X - j
        D = dorsal(a1)
        d += (
            bony
            * 0.6
            * k
            * np.exp(
                -((r @ a1 + 1.0 * k) ** 2) / (2 * (5.0 * k) ** 2)
                - (r @ _unit(np.cross(a1, D))) ** 2 / (2 * (4.0 * k) ** 2)
            )
            * facing(D)
        )
        if fat > 0:
            d += _infant(h, s, X, Nn, dom[sel], k, w, along, nrm, across, H, fat)
        P[sel] += d[:, None] * Nn
    # Keep the combined relief and fairing displacement small near the contact-bearing pads.
    ix = np.unique(hinges)
    delta = out[ix] - V[ix]
    out[ix] = V[ix] + delta * np.minimum(
        1.0, FAIR_RELIEF_M / np.maximum(1e-12, np.linalg.norm(delta, axis=1, keepdims=True))
    )
    return out


def _seg_dist(P, A, B):
    """Distance of points P from the segment A-B."""
    ab = B - A
    t = np.clip(((P - A) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(P - (A + t[:, None] * ab), axis=1)


def _infant(h, s, X, Nn, dom, k, w, along, nrm, across, H, fat):
    """Dorsal pads, palmar creases and a wrist roll for the youngest hands. Return normal displacements in metres."""
    d = np.zeros(len(X))
    back, palm = _smooth(Nn @ -nrm, 0.0, 0.6), _smooth(Nn @ nrm, 0.2, 0.7)
    L = (H(f"finger3-1.{s}") - w) @ along
    u = ((X - w) @ along) / L
    q2, q5 = (H(f"finger2-1.{s}") - w) @ across, (H(f"finger5-1.{s}") - w) @ across
    v = ((X - w) @ across - (q2 + q5) / 2) / ((q5 - q2) / 2)
    hand_bones = [h.idx(f"{b}.{s}") for b in ("wrist", "metacarpal1", "metacarpal2", "metacarpal3", "metacarpal4")]
    on_hand = np.isin(dom, hand_bones)
    # dorsal fat pad: a broad dome over the metacarpals
    d += (
        FAT_PAD_MM
        * k
        * np.exp(-(((u - 0.55) / 0.35) ** 2) - (v / 1.1) ** 2)
        * back
        * on_hand
        * (1 - _smooth(u, 0.70, 0.97))
    )
    # palm creases: grooves along three lines in palm coordinates
    half = (q5 - q2) / 2
    Pm = np.c_[v * half, u * L]
    dist = np.full(len(X), np.inf)
    for line in CREASES:
        pts = np.array([(a * half, b * L) for a, b in line])
        for a, b in zip(pts[:-1], pts[1:]):
            dist = np.minimum(dist, _seg_dist(Pm, a, b))
    d -= CREASE_MM * k * np.exp(-((dist / (3.0 * k)) ** 2)) * palm * on_hand * (1 - _smooth(u, 0.78, 0.95))
    # Spread the wrist roll over several rings. The crease fades to 30% depth on the back.
    fa = _unit(w - H(f"lowerarm01.{s}"))
    x = ((X - w) @ fa) / k  # adult-equivalent mm along the forearm (+ = into the hand)
    arm = np.isin(dom, [h.idx(n) for n in h.labels if n.endswith("." + s) and n.startswith(("lowerarm", "wrist"))])
    depth = 0.3 + 0.7 * _smooth(Nn @ nrm, -0.6, 0.6)
    g = lambda c, sg: np.exp(-(((x - c) / sg) ** 2))
    d *= fat
    roll = max(0.0, (fat - 0.5) / 0.5)
    d += roll * ROLL_MM * k * (0.8 * g(-16.0, 10.0) - depth * g(1.5, 6.5)) * arm
    return d


# Joint angles in degrees using joints.yaml. The unloaded cascade follows the spring zeros, with slight
# abduction for finger clearance. The infant's wider finger bases need more separation and a gentler bend.
ADULT = dict(mcp=(30, 35, 40, 45), pip=(30, 34, 38, 42), dip=(10, 12, 15, 20), abd=(2, 1, -2, -2))
REST_CURL = {
    "mother": ADULT,
    "child": ADULT,
    "elder": ADULT,
    "baby": dict(ADULT, abd=(2, 3, -5, -4), pip=(28, 32, 36, 38)),
}


def relax(h, side, role=None):
    """Pose one unloaded hand on a bound human. This sets positions only and leaves the spring references alone."""
    if side not in ("L", "R"):
        raise ValueError("expected L or R")
    role = role or getattr(h, "role", None)
    sp = REST_CURL["elder" if role in (None, "old_person") else role]
    io = h.jio

    def pose(bone, flex, abd=0):
        name = f"{bone}.{side}"
        e = io.bones[name]
        values = {"flex": flex, "abd": abd}
        q = np.radians([values[axis] for axis in e["names"]])
        io.set_angles(name, np.clip(q, e["ranges"][:, 0], e["ranges"][:, 1]))

    # A slight palmar arch at the mobile fourth and fifth carpometacarpal joints.
    pose("metacarpal3", 2)
    pose("metacarpal4", 4)
    pose("finger1-1", 12, -8)
    pose("finger1-2", 15)
    pose("finger1-3", 10)
    for i in range(4):
        pose(f"finger{i + 2}-1", sp["mcp"][i], sp["abd"][i])
        pose(f"finger{i + 2}-2", sp["pip"][i])
        pose(f"finger{i + 2}-3", sp["dip"][i])
    h.mj.mj_kinematics(h.model, h.data)
