"""Render detail of the resident's head and skin: hair strands, eyebrows, eyelashes, a relaxed expression, skin region masks, eye
texture.

For Blender rendering only, not MuJoCo: the puppet, skinned mesh and collision shapes of the simulation are unchanged (MuJoCo's own
view still shows the textured-shell hair).

How
- Generation (main environment, numpy/scipy): `head_fx(human, cache_dir)` computes everything on the skinned mesh in the rest pose
  and saves one .npz (mode 644), whose path goes into the skin's look parameter `head_fx`. Everything is procedural; no external
  models or textures are read (the eye texture is painted on the UV layout of the MakeHuman eyeball).
- Rendering (Blender side, `blender_worker.py` calls the `bl_*` functions of this file): hair, eyebrows and eyelashes are Blender
  hair curves with geometry fixed in the head's rest coordinates; every frame a rigid registration (Kabsch) of head anchors
  (vertices driven only by the head bone and not moved by the expression) gives the head pose, set as the curve objects'
  matrix_world, so the hair moves with the head. The expression is a vertex displacement in rest coordinates, rotated to the
  head's orientation and added to the skin vertices every frame. Lying flat, the hair facing down (pressed into the pillow) is
  flattened against the scalp according to the head's orientation, so it does not poke out of the pillow.

At the top level this module depends only on numpy (Blender's interpreter must be able to import it).
"""
import hashlib
import json
import os

import numpy as np

VERSION = "ap2-1"

# expression (Anny's facial actions, ARKit names, CC0 MakeHuman Face Units; 0–1): neutral. The earlier slight smile (smile 0.22,
# frown -0.15) pushed the elder's upper lip out and lifted one corner more than the other at the face close-up (a crooked,
# puckered mouth); the smile target alone does it, the neutral face is level and symmetric
EXPRESSION = {}

HAIR = dict(n=39000, guides=550, pts=9, radius=(5.0e-5, 2.0e-5),   # strands, guide strands, points per strand, root and tip radius (m)
            grey_frac=0.45, dark_frac=0.20,                    # fractions of grey and dark hair (the rest is white)
            clump=(0.55, 0.9), front_el=35)                    # how far tips gather towards their guide; elevation of the front hairline (degrees)
BROW = dict(n=650, pts=6, radius=(4.5e-5, 1.5e-5))
# skin tones in the room (hue / saturation / value in the skin material, applied to the texture; the texture's cheek albedo is
# about sRGB 167/98/70). a: about 175/112/85 at the cheek; b: about 185/135/110; c: about 198/155/130. Derived from HSV of linear RGB.
SKIN_TONE = dict(a=(0.5, 0.86, 1.05), b=(0.512, 0.805, 1.257), c=(0.52, 0.719, 1.464))
# closed eyes: the upper lid comes down, the lower lid rises a little (Anny's eyeBlink at 1 overshoots and bulges the upper lid; 0.72
# just closes)
BLINK = dict(eyeBlinkLeft=0.72, eyeBlinkRight=0.72, eyeSquintLeft=0.1, eyeSquintRight=0.1)
LASH = dict(upper=70, lower=22, pts=6, radius=(4.0e-5, 1.2e-5))


def _anny_dir():
    import importlib.util  # where Anny is, without importing it (and torch)
    return os.path.dirname(importlib.util.find_spec("anny").origin)


def _load_target(name, nv):
    """Read one of Anny's facial actions (MakeHuman coordinates, decimetres, Y up) -> project coordinates (metres, Z up, the person
    facing -Y)."""
    D = np.zeros((nv, 3))
    with open(os.path.join(_anny_dir(), "data/faceunits01/targets/faceunits", name + ".target")) as f:
        for line in f:
            s = line.split()
            if len(s) == 4 and not s[0].startswith("#"):
                D[int(s[0])] = [float(x) for x in s[1:]]
    return 0.1 * np.stack([D[:, 0], -D[:, 2], D[:, 1]], 1)


def _load_modelling_target(name, nv):
    """One of Anny's MakeHuman modelling targets (mpfb2, gzip text, decimetres, Y up) -> project coordinates (metres, Z up)."""
    import gzip
    D = np.zeros((nv, 3))
    with gzip.open(os.path.join(_anny_dir(), "data/mpfb2/targets", name + ".target.gz"), "rt") as f:
        for line in f:
            s = line.split()
            if len(s) == 4 and not s[0].startswith("#") and int(s[0]) < nv:
                D[int(s[0])] = [float(x) for x in s[1:]]
    return 0.1 * np.stack([D[:, 0], -D[:, 2], D[:, 1]], 1)


def _smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _vnormals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    return N / np.clip(np.linalg.norm(N, axis=1, keepdims=True), 1e-12, None)


def _sample_tris(V, F, w, n, rng):
    """Scatter points on triangles by area x weight. w: weight per vertex. Returns the points, their triangles and barycentric
    coordinates."""
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    p = a * w[F].mean(1)
    p = p / p.sum()
    t = rng.choice(len(F), n, p=p)
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    b = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    return (V[F[t]] * b[:, :, None]).sum(1), t, b


class _Surf:
    """Approximation of the scalp surface: dense sample points + normals, used to place hair points at a given height above the
    scalp."""

    def __init__(self, V, F, N, rng):
        from scipy.spatial import cKDTree
        P, t, b = _sample_tris(V, F, np.ones(len(V)), 60000, rng)
        self.P = P
        n = (N[F[t]] * b[:, :, None]).sum(1)
        self.N = n / np.linalg.norm(n, axis=1, keepdims=True)
        self.tree = cKDTree(P)

    def project(self, X, k=6):
        d, i = self.tree.query(X, k)
        w = 1.0 / (d + 1e-4)
        w /= w.sum(1, keepdims=True)
        q = (self.P[i] * w[..., None]).sum(1)
        n = (self.N[i] * w[..., None]).sum(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        return q, n


def _grow(roots, nrm, dirs, length, height, pts, surf, rng, curl=0.15):
    """Grow strands from the roots along a direction field: each step advances along the current direction, then the point is
    placed at the given height above the scalp. Returns (n, pts, 3)."""
    n = len(roots)
    out = np.zeros((n, pts, 3))
    out[:, 0] = roots + nrm * 2e-4
    p, d = roots.copy(), dirs.copy()
    step = length / (pts - 1)
    for k in range(1, pts):
        s = k / (pts - 1)
        q, nn = surf.project(p)
        d = d - (d * nn).sum(1, keepdims=True) * nn                # keep the direction in the tangent plane
        d += rng.normal(0, curl, d.shape) * (1 - (d * nn).sum(1, keepdims=True) ** 2)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        p = p + d * step[:, None] + nn * (height[:, None] * (1.4 if k == 1 else 0.0))
        q, nn = surf.project(p)
        h = height * (np.sin(np.pi * min(s, 0.75) / 1.5) ** 0.7)   # roots stay close to the scalp; once lifted the height is kept
        p = q + nn * h[:, None] + (p - q - ((p - q) * nn).sum(1, keepdims=True) * nn)
        out[:, k] = p
    return out


def _hair(V, F, N, Wh, lm, rng, P=HAIR):
    """Hair: hairline, density and length are all computed from positions on the rest mesh (not hand-painted).
    Returns dict(pts, root, rn, mel, rad)."""
    c = lm["skull"]
    d = V - c
    az = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))             # 0 = front, ±90 = sides, ±180 = back
    el = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    A = np.abs(az)
    # the hairline (elevation on the scalp where hair starts) varies with azimuth: receding at the forehead, deeper at the temples
    # (M shape), sideburns a short way down, around above the ears, the nape ending below the occiput
    knots = [0, 12, 24, 34, 44, 56, 64, 72, 80, 95, 118, 140, 180]
    elmin = [P["front_el"], P["front_el"] + 3, P["front_el"] + 14, P["front_el"] + 19, P["front_el"] + 12, 30, 8, -6, 20, 22, 4, -26, -38]
    jitter = 2.0 * np.sin(np.radians(az) * 9 + 1.3) + 1.2 * np.sin(np.radians(az) * 17 + 0.4) + 1.5 * np.sin(np.radians(az) * 31 + el * 0.2)
    jitter += np.exp(-(A / 45) ** 2) * (2.5 * np.sin(np.radians(az) * 23 + el * 0.5) + 1.5 * np.sin(np.radians(az) * 41 + 2.0))   # the front hairline is more irregular
    e0 = np.interp(A, knots, elmin) + jitter
    fade = np.interp(A, [0, 40, 70, 180], [16, 12, 5, 7])
    dens = _smoothstep(el - e0, 0, fade) * (Wh > 0.6)
    q = (V - c) * 120.0                                          # uneven thinning: low-frequency patches
    patch = (np.sin(q[:, 0] * 0.9 + 1.1) * np.sin(q[:, 1] * 1.1 + 0.3) + np.sin(q[:, 2] * 1.3 + q[:, 0] * 0.5 + 2.0)) / 2
    dens *= 0.78 + 0.22 * patch
    dens *= 1 - 0.45 * np.exp(-((el - 78) / 11) ** 2)           # thinner on the crown (scalp faintly visible)
    ear = (A > 62) & (A < 125) & (el < 24) & (np.abs(V[:, 0]) > lm["ear_x"])   # none on the ears themselves
    dens[ear] = 0
    # length (m): longest on top, combed back; short at the sides; shortest at the sideburns and nape
    L = np.interp(el, [-40, -25, -5, 15, 35, 55, 90], [0.005, 0.007, 0.010, 0.016, 0.028, 0.052, 0.056])
    L *= np.interp(A, [0, 50, 80, 120, 180], [1.0, 0.95, 0.6, 0.75, 0.75])
    L[(A > 55) & (A < 78) & (el < 15)] = 0.007                  # sideburns
    Fh = F[(dens[F] > 0.02).any(1)]
    surf = _Surf(V, Fh, N, rng)

    def roots_of(n):
        r, t, b = _sample_tris(V, Fh, dens, n, rng)
        rn = (N[Fh[t]] * b[:, :, None]).sum(1)
        rn /= np.linalg.norm(rn, axis=1, keepdims=True)
        return r, rn, (L[Fh[t]] * b).sum(1), (A[Fh[t]] * b).sum(1), (el[Fh[t]] * b).sum(1)

    # first grow the guide strands (the combed locks), then let every strand follow its nearest guide with the tip gathering
    # towards it (clump)
    gr, gn, gL, ga, ge = roots_of(P["guides"])
    down = np.interp(ga, [0, 50, 90, 140, 180], [0.1, 0.5, 1.1, 2.0, 3.0]) * np.interp(ge, [-30, 30, 70], [2.0, 1.0, 0.25])
    sx = np.sign((gr - c)[:, 0])
    gd = np.stack([0.18 * sx * np.interp(ga, [0, 60, 180], [1, 0.3, 0]), np.ones(len(gr)), -down], 1)
    gd += rng.normal(0, 0.10, gd.shape)
    gL = gL * rng.uniform(0.85, 1.1, len(gr))
    gh = 0.0006 + gL * rng.uniform(0.04, 0.09, len(gr))
    G = _grow(gr, gn, gd, gL, gh, P["pts"], surf, rng, curl=0.06)
    from scipy.spatial import cKDTree
    roots, rn, Lr, ar, er = roots_of(P["n"])
    gi = cKDTree(gr).query(roots, k=2)[1]
    pick = np.where(rng.random(len(roots)) < 0.75, gi[:, 0], gi[:, 1])
    k = P["pts"]
    s = np.linspace(0, 1, k)[None, :, None]
    off = (roots - gr[pick])[:, None, :]
    lr = np.clip(Lr / gL[pick] * rng.uniform(0.8, 1.15, len(roots)), 0.5, 1.3)[:, None, None]
    clump = rng.uniform(P["clump"][0], P["clump"][1], len(roots))[:, None, None]
    # Start at the guide. The offset already includes the full distance to the strand root.
    pts = gr[pick][:, None, :] + (G[pick] - gr[pick][:, None, :]) * lr + off * (1 - clump * s ** 1.3)
    pts += rng.normal(0, 4e-4, pts.shape) * s                      # stray and flyaway hairs
    # keep everything above the scalp: points too low are pushed out
    flat = pts.reshape(-1, 3)
    q, nn = surf.project(flat)
    h = ((flat - q) * nn).sum(1)
    need = np.maximum(0.0004 - h, 0)
    flat += nn * need[:, None]
    pts = flat.reshape(pts.shape)
    pts[:, 0] = roots + rn * 2e-4
    u = rng.random(len(roots))
    lowback = np.clip(np.interp(ar, [0, 60, 120, 180], [0.3, 0.8, 1.0, 1.0]) * np.interp(er, [-30, 0, 30, 60], [1.0, 1.0, 0.5, 0.15]), 0, 1)
    df = P["dark_frac"] * (0.4 + 1.6 * lowback)                  # dark grey hair: more at the back and lower sideburns (about 20%), less on top
    mel = np.where(u < df, rng.uniform(0.45, 0.75, len(u)),
                   np.where(u < df + P["grey_frac"], rng.uniform(0.2, 0.4, len(u)), rng.uniform(0.02, 0.10, len(u))))
    return dict(pts=pts, root=roots, rn=rn, mel=mel, rad=P["radius"], dens=_smoothstep(el - e0, -np.interp(A, [0, 50, 90, 180], [0.5, 2, 8, 12]), fade) * (Wh > 0.6) * ~ear)


# ---- household members' hair (roboaide/resident/household.py HEAD_STYLE): the same scalp density and hairline as _hair, with
# the member's own lengths, hairline, density and colour; long styles drape: each guide strand advances along a combing direction
# plus gravity and is pushed out of the head, neck and shoulders (never pulled in), so hair lies over the skull and falls onto the
# shoulders; a ponytail combs every guide to a gathering point at the back of the head and hangs from there.
def _hair_member(V, F, N, Wh, lm, rng, S, vertex_ids=None):
    P = dict(HAIR, **{k: v for k, v in S.items() if k in HAIR})
    c = lm["skull"]
    d = V - c
    az = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))
    el = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    A = np.abs(az)
    knots = [0, 12, 24, 34, 44, 56, 64, 72, 80, 95, 118, 140, 180]
    fe = P["front_el"]
    elmin = [fe, fe + 2, fe + 6, fe + 8, fe + 4, 26, 8, -6, 20, 22, 4, -26, -38]
    td = float(S.get("temple_drop", 0.0))                       # a lower hairline at the temples and above the ears (women, children)
    elmin = [e - td * w for e, w in zip(elmin, [0, 0, 0.3, 0.7, 1.0, 1.0, 0.6, 0.2, 0, 0, 0, 0, 0])]
    ear_drop = float(S.get("ear_drop", 0.0))
    elmin[8] -= ear_drop
    elmin[9] -= ear_drop
    jitter = 1.5 * np.sin(np.radians(az) * 9 + 1.3) + 1.0 * np.sin(np.radians(az) * 17 + 0.4) + 1.0 * np.sin(np.radians(az) * 31 + el * 0.2)
    jitter = jitter * float(S.get("line_jitter", 1.0))
    e0 = np.interp(A, knots, elmin) + jitter
    if S.get("line_noise"):                  # an irregular hairline (small-scale noise, its own generator)
        # Clothing can hide distant vertices. Keep each hairline sample tied to the original skin index.
        ids = np.arange(len(V)) if vertex_ids is None else vertex_ids
        nz = np.random.default_rng(11).normal(0, 1, int(ids.max()) + 1)[ids]
        e0 = e0 + float(S["line_noise"]) * nz
    fade = np.interp(A, [0, 40, 70, 180], [10, 8, 5, 7]) * float(S.get("line_fade", 1.0))    # < 1: a fuller, crisper hairline
    dens = _smoothstep(el - e0, 0, fade) * (Wh > 0.6)
    if S.get("part") is not None:            # a side parting: a narrow bare line from the hairline back towards the crown
        px = float(S["part"])
        onp = (d[:, 1] < 0.02) & (el > 25)
        dens = np.where(onp, dens * _smoothstep(np.abs(V[:, 0] - px), 0.0003, 0.0016), dens)
    ear = (A > 62) & (A < 125) & (el < 24 - ear_drop) & (np.abs(V[:, 0]) > lm["ear_x"])
    dens[ear] = 0
    style = S.get("style", "short")
    L = np.interp(el, [-40, -25, -5, 15, 35, 55, 90], [0.005, 0.007, 0.010, 0.016, 0.028, 0.052, 0.056])
    L *= np.interp(A, [0, 50, 80, 120, 180], [1.0, 0.95, 0.6, 0.75, 0.75])
    L = L * float(S.get("len_scale", 1.0))
    Fh = F[(dens[F] > 0.02).any(1)]
    scalp = _Surf(V, Fh, N, rng)
    near = np.linalg.norm(V - c, axis=1) < float(S.get("drape_reach", 0.45))
    body = _Surf(V, F[near[F].all(1)], N, rng)

    def roots_of(n):
        r, t, b = _sample_tris(V, Fh, dens, n, rng)
        rn = (N[Fh[t]] * b[:, :, None]).sum(1)
        rn /= np.linalg.norm(rn, axis=1, keepdims=True)
        return r, rn, (L[Fh[t]] * b).sum(1), (A[Fh[t]] * b).sum(1), (el[Fh[t]] * b).sum(1)
    k = int(S.get("pts", P["pts"]))
    gr, gn, gL, ga, ge = roots_of(P["guides"])
    sx = np.sign((gr - c)[:, 0])
    if style == "short":
        down = np.interp(ga, [0, 50, 90, 140, 180], [0.1, 0.5, 1.1, 2.0, 3.0]) * np.interp(ge, [-30, 30, 70], [2.0, 1.0, 0.25])
        gd = np.stack([0.18 * sx * np.interp(ga, [0, 60, 180], [1, 0.3, 0]) + float(S.get("side_sweep", 0.0)), np.ones(len(gr)) * float(S.get("back", 1.0)), -down], 1)
        gd += rng.normal(0, 0.10, gd.shape)
        gL = gL * rng.uniform(0.85, 1.1, len(gr))
        gh = 0.0006 + gL * rng.uniform(0.04, 0.09, len(gr))
        G = _grow(gr, gn, gd, gL, gh, k, scalp, rng, curl=float(S.get("curl", 0.06)))
    else:
        G = _drape(gr, gn, ga, ge, sx, lm, body, rng, S, k)
        gL = np.linalg.norm(np.diff(G, axis=1), axis=2).sum(1)
    from scipy.spatial import cKDTree
    roots, rn, Lr, ar, er = roots_of(P["n"])
    gi = cKDTree(gr).query(roots, k=2)[1]
    pick = np.where(rng.random(len(roots)) < 0.75, gi[:, 0], gi[:, 1])
    s_ = np.linspace(0, 1, k)[None, :, None]
    off = (roots - gr[pick])[:, None, :]
    if style == "short":
        lr = np.clip(Lr / gL[pick] * rng.uniform(0.8, 1.15, len(roots)), 0.5, 1.3)[:, None, None]
    else:
        lr = rng.uniform(0.94, 1.03, len(roots))[:, None, None]
    cl = S.get("clump", P["clump"])
    clump = rng.uniform(cl[0], cl[1], len(roots))[:, None, None]
    # Start at the guide. The offset already includes the full distance to the strand root.
    pts = gr[pick][:, None, :] + (G[pick] - gr[pick][:, None, :]) * lr + off * (1 - clump * s_ ** 1.3)
    pts += rng.normal(0, float(S.get("fly", 4e-4)), pts.shape) * s_
    flat = pts.reshape(-1, 3)
    q, nn = body.project(flat)
    h = ((flat - q) * nn).sum(1)
    flat += nn * np.maximum(0.0004 - h, 0)[:, None]
    pts = flat.reshape(pts.shape)
    pts[:, 0] = roots + rn * 2e-4
    lo, hi = S.get("mel", (0.8, 0.95))
    mel = rng.uniform(lo, hi, len(roots))
    if S.get("baby"):
        # fine short hairs along the front hairline and at the temples: rooted in the fade band, 4-14 mm, lying on
        # the skin up and back; their own generator
        rb = np.random.default_rng(23)
        band = _smoothstep(el - e0, -0.5 * fade, 0.2 * fade) * (1 - _smoothstep(el - e0, 0.5 * fade, 1.2 * fade)) * (A < 85) * (Wh > 0.3) * ~ear
        Fb = F[(band[F] > 0.02).all(1)]
        if len(Fb):
            br, bt, bb = _sample_tris(V, Fb, band, int(S["baby"]), rb)
            bn = (N[Fb[bt]] * bb[:, :, None]).sum(1)
            bn /= np.linalg.norm(bn, axis=1, keepdims=True)
            up = np.array([0.0, 0.5, 1.0]) + rb.normal(0, 0.35, (len(br), 3))
            up -= bn * (up * bn).sum(1, keepdims=True)
            up /= np.linalg.norm(up, axis=1, keepdims=True)
            bl = rb.uniform(0.003, 0.009, len(br))
            t = np.linspace(0, 1, k)[None, :, None]
            bend = rb.normal(0, 0.12, (len(br), 1, 3)) * t ** 2
            bp = br[:, None, :] + (up[:, None, :] + bend) * (bl[:, None, None] * t)
            flat = bp.reshape(-1, 3)
            q, nn = body.project(flat)
            # Preserve tangential travel. A scalp sample can be farther away than one short growth step.
            flat += nn * (0.0003 - ((flat - q) * nn).sum(1, keepdims=True))
            bp = flat.reshape(bp.shape)
            bp[:, 0] = br + bn * 2e-4
            pts = np.concatenate([pts, bp])
            roots = np.concatenate([roots, br])
            rn = np.concatenate([rn, bn])
            mel = np.concatenate([mel, rb.uniform(lo, hi, len(br)) * 0.75])     # fine hairs look lighter
    return dict(pts=pts, root=roots, rn=rn, mel=mel, rad=P["radius"], dens=_smoothstep(el - e0, -np.interp(A, [0, 50, 90, 180], [0.5, 2, 8, 12]), fade) * (Wh > 0.6) * ~ear)


def _drape(gr, gn, ga, ge, sx, lm, body, rng, S, k):
    """Guide strands of a long style: (n, k, 3). bob: from a centre parting, combed out and down, length S["length"] (m) with the
    ends at about chin level; ponytail: combed to the gathering point then hanging S["tail"] m."""
    style = S["style"]
    c = lm["skull"]
    n = len(gr)
    out = np.zeros((n, k, 3))
    out[:, 0] = gr + gn * 3e-4
    p = gr + gn * 0.002
    face_half = float(S.get("face_half", 0.075))
    nose_y = float(lm["nose"][1])
    brow_z = float(lm["eyeL"][2]) + 0.02
    back = np.array([0.0, 1.0, 0.0])
    if style in ("ponytail", "bun"):
        Gp = np.array([0.0, c[1] + float(S.get("gather_back", 0.085)), c[2] + float(S.get("gather_up", -0.035))])
        dist0 = np.linalg.norm(Gp - gr, axis=1)
        length = dist0 * 1.35 + float(S.get("tail", 0.14)) * rng.uniform(0.75, 1.05, n)
    else:
        length = float(S.get("length", 0.20)) * rng.uniform(0.92, 1.04, n) * np.interp(ge, [-20, 20, 60, 90], [0.55, 0.85, 1.0, 1.0])
    step = length / (k - 1)
    if S.get("part_x"):                                       # a side parting: strands fall to either side of x = part_x
        sx = np.where(gr[:, 0] > float(S["part_x"]), 1.0, -1.0)
    d = np.stack([sx * np.interp(ga, [0, 30, 90, 180], [1.2, 0.9, 0.3, 0.0]), np.interp(ga, [0, 60, 180], [0.2, 0.5, 1.0]), -np.ones(n) * 0.4], 1)
    if S.get("front_back"):                                   # front strands combed further back off the face (no clump pushed out sideways)
        d[:, 1] = np.maximum(d[:, 1], float(S["front_back"]))
    if style in ("ponytail", "bun"):
        # combed straight back to the tie from the hairline (no parting): towards the gathering point, only a slight sideways sweep
        toG0 = Gp - gr
        toG0 /= np.maximum(np.linalg.norm(toG0, axis=1, keepdims=True), 1e-9)
        d = toG0 + np.stack([sx * 0.12 * np.interp(ga, [0, 60, 180], [1.0, 0.5, 0.0]), np.zeros(n), np.zeros(n)], 1)
    d += rng.normal(0, 0.08, d.shape)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    reached = np.zeros(n, bool)
    if style == "bun":
        # the tie on the back of the head (the gathering point projected onto the scalp, 4 mm out): strands lying on the scalp reach it
        _gq, _gn = body.project(Gp[None, :])
        Gp = _gq[0] + _gn[0] * 0.004
        # a low bun: past the tie each strand winds round a ball behind the gathering point (a helix on a sphere, random phase)
        bc = Gp + _gn[0] * float(S.get("bun_r", 0.032)) * 0.95
        bun_r = float(S.get("bun_r", 0.032)) * rng.uniform(0.8, 1.06, n)
        ph0 = rng.uniform(0, 2 * np.pi, n)
        lat0 = rng.uniform(-0.9, 0.9, n)
        turns = rng.uniform(0.7, 1.1, n)
        e1, e2, e3 = np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), back
        at = np.full(n, -1)
        lift_k = np.ones(n)
        if S.get("lift_var"):                 # strands at different heights over the scalp (no shell of equal lift)
            lift_k = np.random.default_rng(5).uniform(1 - float(S["lift_var"]), 1 + float(S["lift_var"]), n)
        lift_k = lift_k[:, None]
        part_side = np.where(gr[:, 0] > float(S.get("part") or 0.0), 1.0, -1.0)
    for j in range(1, k):
        s = j / (k - 1)
        if style == "bun":
            toG = Gp - p
            dist = np.linalg.norm(toG, axis=1)
            newly = (~reached) & (dist < 0.026)
            at[newly] = j
            reached |= newly
            # strands from the front half are combed up over the crown first (straight towards a low tie they slid down the forehead
            # over the face), then down the back to the tie
            _q, nn0 = body.project(p)
            front = (nn0[:, 1] < -0.3) & (np.abs(p[:, 0]) < 0.045) & ~reached   # on the forehead (its surface faces forwards): up first
            aim = np.where(front[:, None], np.array([0.0, 0.45, 1.0]), toG)
            if S.get("part") is not None:     # combed away from the parting first, over the top of the head, then back to the tie
                aim = aim / np.maximum(np.linalg.norm(aim, axis=1, keepdims=True), 1e-6)
                ws = np.clip((c[1] + 0.03 - p[:, 1]) / 0.08, 0, 1) * (p[:, 2] > c[2] + 0.02) * ~reached
                aim = aim + (part_side * 0.9 * ws)[:, None] * np.array([1.0, 0.0, 0.0])
            aim /= np.maximum(np.linalg.norm(aim, axis=1, keepdims=True), 1e-6)
            d = 0.35 * d + 0.65 * aim
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            pn = p + d * step[:, None]
            q, nn = body.project(pn)
            # until the tie the strands lie on the head at the lift height (no strand stands off the scalp)
            lift = float(S.get("lift", 0.003)) * (0.6 + 0.4 * s) * lift_k
            pn = np.where(reached[:, None], pn, q + nn * lift)
            w = reached & (at < j)
            if w.any():
                u = (j - at[w]) / np.maximum(k - 1 - at[w], 1)
                phi = ph0[w] + 2 * np.pi * turns[w] * u
                lat = lat0[w] * (1 - 0.5 * u)
                rr = bun_r[w][:, None]
                pn[w] = bc + rr * (np.cos(lat)[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
                                   + np.sin(lat)[:, None] * e3 * 0.8)
            p = pn
            out[:, j] = p
            continue
        if style == "ponytail":
            toG = Gp - p
            dist = np.linalg.norm(toG, axis=1)
            reached |= dist < 0.016
            tgt = np.where(reached[:, None], np.array([0.0, 0.35, -1.0]) + rng.normal(0, 0.06, (n, 3)), toG / np.maximum(dist, 1e-6)[:, None])
            tgt /= np.linalg.norm(tgt, axis=1, keepdims=True)
            d = 0.35 * d + 0.65 * tgt
        else:
            d = d + np.array([0.0, 0.0, -float(S.get("gravity", 0.55))]) + rng.normal(0, 0.04, d.shape)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        pn = p + d * step[:, None]
        hmin = 0.002 + float(S.get("volume", 0.012)) * min(1.0, s * 2.0)
        if style == "ponytail":
            hmin = np.where(reached, 0.004, 0.0015)
        q, nn = body.project(pn)
        sd = ((pn - q) * nn).sum(1)
        pn = pn + nn * np.maximum(hmin - sd, 0.0)[:, None]
        # keep the face clear: in front of the ears and below the brows, hair is pushed out to the side of the face
        fr = (pn[:, 1] < nose_y + 0.07) & (pn[:, 2] < brow_z) & (np.abs(pn[:, 0]) < face_half)
        pn[fr, 0] = np.sign(pn[fr, 0] + 1e-9) * face_half
        d = pn - p
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        p = pn
        out[:, j] = p
    return out


def _brows(card, V, F, N, lm, rng, P=BROW):
    from scipy.spatial import cKDTree
    Vc, Fc = card
    near = cKDTree(V).query(Vc)[0] < 0.012
    Fk = Fc[near[Fc].all(1)] if near[Fc].all(1).any() else Fc
    # only the skin near the eyebrows is the projection surface
    ctr = Vc.mean(0)
    sel = np.linalg.norm(V - ctr, axis=1) < 0.09
    Fs = F[sel[F].all(1)]
    surf = _Surf(V, Fs, N, rng)
    roots, t, b = _sample_tris(Vc, Fk, np.ones(len(Vc)), P["n"], rng)
    q, rn = surf.project(roots)
    sx = np.sign(q[:, 0])
    # hairs at the inner end point up and out, at the tail out and slightly down (interpolated by distance from the midline)
    ax = np.abs(q[:, 0])
    x0, x1 = np.percentile(np.abs(Vc[:, 0]), [3, 97])
    s = np.clip((ax - x0) / (x1 - x0), 0, 1)
    dirs = np.stack([sx * (0.6 + 0.9 * s), np.zeros(len(q)), 0.7 - 1.0 * s], 1) + rng.normal(0, 0.15, (len(q), 3))
    L = rng.uniform(0.005, 0.009, len(q))
    wild = rng.random(len(q)) < 0.06                         # long brow hairs: a few long, stiff ones
    L[wild] = rng.uniform(0.012, 0.02, wild.sum())
    height = np.where(wild, 0.0009, 0.00035) + rng.uniform(0, 0.0003, len(q))
    pts = _grow(q, rn, dirs, L, height, P["pts"], surf, rng, curl=0.07)
    u = rng.random(len(q))
    mel = np.where(u < 0.5, rng.uniform(0.55, 0.85, len(u)), np.where(u < 0.8, rng.uniform(0.25, 0.45, len(u)), rng.uniform(0.02, 0.1, len(u))))
    return dict(pts=pts, root=q, rn=rn, mel=mel, rad=P["radius"])


def _lashes(card, V, F, lid, rng, P=LASH, shift=None):
    """Eyelashes: the card vertices nearest the skin are the lash roots (the lid margin), the farthest the tips; points are
    scattered on the root line and grow towards the tips with a slight curl.
    V anchors the card before the blink. Attach the strands to the actual drawn surface lid, including expressions.
    shift: displacement of each card vertex with the lid when the eyes close (when given, this is the closed-eye set: roots come
    down with the lid, upper lashes point forward and down with the tips curling slightly up)."""
    from scipy.spatial import cKDTree

    from roboaide.resident.garments import closest_on_mesh
    Vc, _ = card
    dist = cKDTree(V).query(Vc)[0]
    if shift is not None:
        Vc = Vc + shift
    out = []
    for sx in (-1, 1):
        for upper in (True, False):
            m = (np.sign(Vc[:, 0]) == sx)
            zc = np.median(Vc[m, 2])
            m &= (Vc[:, 2] >= zc) if upper else (Vc[:, 2] < zc)
            idx = np.nonzero(m)[0]
            if len(idx) < 4:
                continue
            dd = dist[idx]
            root_i = idx[dd <= np.percentile(dd, 35)]
            tip_i = idx[dd >= np.percentile(dd, 65)]
            R = Vc[root_i][np.argsort(Vc[root_i, 0])]
            n = P["upper"] if upper else P["lower"]
            # scatter evenly along the root line (a polyline sorted by x), sparser at both ends
            seg = np.linalg.norm(np.diff(R, axis=0), axis=1)
            cum = np.concatenate([[0], np.cumsum(seg)])
            s = np.sort(rng.beta(1.4, 1.4, n)) * cum[-1]
            roots = np.stack([np.interp(s, cum, R[:, k]) for k in range(3)], 1)
            tt = cKDTree(Vc[tip_i]).query(roots)[1]
            dirs = Vc[tip_i][tt] - roots
            Lc = np.linalg.norm(dirs, axis=1)
            dirs /= Lc[:, None]
            # Anchor to the lid. Taper the correction to zero at the tip to preserve the silhouette.
            face, bary = closest_on_mesh(roots, lid, F, k=32)
            anchored = (lid[F[face]] * bary[:, :, None]).sum(1)
            frac = s / cum[-1]
            L = (0.0065 if upper else 0.003) * (0.6 + 0.4 * np.sin(np.pi * frac)) * rng.uniform(0.8, 1.1, n)
            if shift is not None and upper:                         # closed, the lashes lie on the lid and the upper lid hides part of them; a little longer keeps them as visible as when open
                L = L * 1.25
            curl = np.array([0, 0, 1.0 if upper else -1.0])
            if shift is not None and upper:                         # closed: upper lashes forward and down, tips curling slightly up
                dirs = dirs * np.array([1.0, 0.3, 0.0]) + np.array([0, -0.85, -0.45])     # forward and down, away from the lid surface (too close and they are buried)
                dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
                curl = np.array([0, -0.3, 0.6])
            pts = np.zeros((n, P["pts"], 3))
            for k in range(P["pts"]):
                f = k / (P["pts"] - 1)
                origin = anchored + f * (roots - anchored)
                pts[:, k] = origin + dirs * (L * f)[:, None] + curl * (L * 0.45 * f * f)[:, None] + rng.normal(0, 1.5e-4, (n, 3)) * f
            out.append(dict(pts=pts, root=anchored, rn=np.tile(np.array([0, -1.0, 0]), (n, 1)),
                            mel=rng.uniform(0.5, 0.85, n) if shift is None else rng.uniform(0.8, 0.95, n)))
    return dict(pts=np.concatenate([o["pts"] for o in out]), root=np.concatenate([o["root"] for o in out]),
                rn=np.concatenate([o["rn"] for o in out]), mel=np.concatenate([o["mel"] for o in out]), rad=P["radius"])


def _lenses(Vg, Fg, eyeL, eyeR, nbin=72):
    """Seat a thin, slightly convex lens on the inner edge of each spectacle rim."""
    edges = np.concatenate([Fg[:, [0, 1]], Fg[:, [1, 2]], Fg[:, [2, 0]]])
    edges = Vg[edges]
    theta = np.arange(nbin) * (2 * np.pi / nbin)
    dirs = np.stack([np.cos(theta), np.sin(theta)], 1)
    Vs, Fs = [], []
    for ec in (eyeR, eyeL):
        # Project the front edges into each radial direction from the eye. Sampling
        # only vertices misses long edges and leaves the lens suspended inside the rim.
        front = edges[(edges[:, :, 1] < ec[1] - 0.004).all(1)]
        frame = Vg[(np.abs(Vg[:, 0] - ec[0]) < 0.03) & (Vg[:, 1] < ec[1] - 0.004)]
        if not len(front) or len(frame) < 3:
            return None
        rel = front[:, :, [0, 2]] - ec[[0, 2]]
        across = rel @ np.stack([-dirs[:, 1], dirs[:, 0]])
        a, b = across[:, 0], across[:, 1]
        t = np.divide(a, a - b, out=np.full_like(a, -1), where=np.abs(a - b) > 1e-10)
        d = rel @ dirs.T
        radius = d[:, 0] * (1 - t) + d[:, 1] * t
        radius[(t < 0) | (t > 1) | (radius < 0.004)] = np.inf
        rad = radius.min(0)
        if not np.isfinite(rad).all():
            return None
        # Follow the frame's pitch. Seat the polygon edges as well as the corners by allowing 1 mm for the rim.
        slope, y0 = np.polyfit(frame[:, 2] - ec[2], frame[:, 1], 1)
        x, z = (dirs * (rad + 0.001)[:, None]).T
        ring = np.stack([ec[0] + x, y0 + slope * z, ec[2] + z], 1)
        base = sum(map(len, Vs))
        ctr = np.array([ec[0], y0 - 0.0015, ec[2]])              # the middle bulges 1.5 mm forward
        mid = 0.5 * (ring + ctr) + np.array([0, -0.0006, 0])
        V = np.concatenate([[ctr], mid, ring])
        F = []
        for k in range(nbin):
            k1 = (k + 1) % nbin
            F.append([0, 1 + k, 1 + k1])
            F.append([1 + k, 1 + nbin + k, 1 + nbin + k1])
            F.append([1 + k, 1 + nbin + k1, 1 + k1])
        Vs.append(V)
        Fs.append(np.array(F) + base)
    return np.concatenate(Vs), np.concatenate(Fs)


def _eye_texture(src, out):
    """Paint the resident's eye on the UV layout of the MakeHuman eyeball: dark brown iris (radial fibres, crypts, collarette, dark
    outer rim, arcus senilis), a yellowish sclera with fine veins, slightly darker towards the edges. Only the positions of the two
    pupils and the iris size are taken from the original; all colours are repainted."""
    from PIL import Image
    a = np.asarray(Image.open(src).convert("RGB"), float) / 255
    H, W = a.shape[:2]
    lum = a.mean(2)
    yy, xx = np.mgrid[0:H, 0:W]
    rng = np.random.default_rng(7)
    img = np.ones((H, W, 3))
    # sclera base: slightly yellowish ivory with low-frequency mottling
    def fbm(scale, octaves=4, seed=0):
        r = np.random.default_rng(seed)
        acc = np.zeros((H, W))
        amp = 1.0
        for o in range(octaves):
            s = max(2, int(scale * 2 ** o))
            g = r.random((s + 1, s + 1))
            from PIL import Image as _I
            acc += amp * np.asarray(_I.fromarray((g * 255).astype(np.uint8)).resize((W, H), _I.BICUBIC), float) / 255
            amp *= 0.5
        return acc / (2 - 2 ** (1 - octaves))
    n1 = fbm(6, 4, 1)
    img[:] = np.array([0.95, 0.92, 0.88])
    img *= (0.94 + 0.08 * n1)[..., None]
    # both eyes: find the pupils
    dark = lum < 0.08
    dark[int(H * 0.8):, int(W * 0.8):] = False
    for half in (xx > yy, xx <= yy):                          # the two eyes are at the top right and bottom left of the texture
        m = dark & half
        cx, cy, rp = xx[m].mean(), yy[m].mean(), np.sqrt(m.sum() / np.pi)
        r = np.hypot(xx - cx, yy - cy)
        th = np.arctan2(yy - cy, xx - cx)
        # iris radius of the original: the reddish region
        red = (a[..., 0] > a[..., 2] * 1.4) & (r < rp * 6)
        ri = np.percentile(r[red], 97) if red.any() else rp * 3
        rs = r / ri                                              # 0 centre, 1 outer edge of the iris
        # veins: fine lines from the edge of the eyeball towards the iris (noise ridges in polar coordinates)
        vein = np.zeros((H, W))
        for k in range(14):
            phi = rng.uniform(-np.pi, np.pi)
            wob = 0.18 * np.sin(rs * rng.uniform(3, 7) + rng.uniform(0, 6))
            dth = np.angle(np.exp(1j * (th - phi - wob * 0.25)))
            w = rng.uniform(0.002, 0.005)
            vein = np.maximum(vein, np.exp(-(dth / w) ** 2) * _smoothstep(rs, 1.35, 2.6) * rng.uniform(0.2, 0.55))
        # Keep each eye's sclera treatment on its own UV island. Otherwise the second pass darkens the first iris.
        vein *= half
        img = img * (1 - 0.35 * vein[..., None]) + np.array([0.70, 0.18, 0.15]) * (0.35 * vein[..., None])
        img *= (1 - 0.22 * half * _smoothstep(rs, 1.6, 3.2))[..., None]   # a little darker and yellower towards the corners
        img[..., 2] *= 1 - 0.10 * half * _smoothstep(rs, 1.4, 3.0)
        # iris
        m = rs < 1.08
        fib = np.zeros((H, W))
        for f, w in ((40, 0.5), (90, 0.3), (170, 0.2)):
            ph = rng.uniform(0, 2 * np.pi, 8)
            fib += w * (0.5 + 0.5 * np.sin(th * f + ph[0] + 2.0 * np.sin(rs * 9 + ph[1])))
        crypt = fbm(28, 3, int(cx))
        # brown, lighter than before (0.23 / 0.125 / 0.055 read as a black hole at robot-view distance): the iris stays distinct from
        # the black pupil and the dark limbus
        base = np.array([0.36, 0.21, 0.10])
        col = base[None, None, :] * (0.55 + 0.75 * fib[..., None]) * (0.75 + 0.5 * crypt[..., None])
        coll = np.exp(-((rs - 0.42) / 0.06) ** 2)                # collarette (a slightly brighter ring around the pupil)
        col = col + np.array([0.10, 0.06, 0.025]) * coll[..., None]
        col *= (1 - 0.45 * _smoothstep(rs, 0.82, 1.0))[..., None]    # dark limbus at the outer edge
        arcus = np.exp(-((rs - 1.0) / 0.022) ** 2) * (0.5 + 0.5 * np.abs(np.sin(th)))   # arcus senilis: a very narrow greyish-white ring at the limbus, stronger top and bottom
        col = col * (1 - 0.35 * arcus[..., None]) + np.array([0.55, 0.54, 0.52]) * (0.35 * arcus[..., None])
        pr = 0.27                                                # pupil: small (the original's dark area merges with the iris and cannot be copied)
        pup = _smoothstep(rs, pr * 0.92, pr * 1.08)
        col = col * pup[..., None] + np.array([0.01, 0.01, 0.012]) * (1 - pup[..., None])
        wgt = (1 - _smoothstep(rs, 1.0, 1.08))[..., None]
        img = np.where(m[..., None], col * wgt + img * (1 - wgt), img)
    # the corner with the cornea card stays as it is (replaced by a transparent cornea through a mask in Blender)
    corner = (yy > H * 0.86) & (xx > W * 0.86)
    img[corner] = a[corner]
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(out)
    os.chmod(out, 0o644)


def _raster(F, UV, w, size, blur=0):
    """Paint the per-vertex weight w into texture space triangle by triangle (the face takes the mean of its three vertices);
    returns a float image in 0–1."""
    from PIL import Image, ImageDraw, ImageFilter
    W, H = size
    im = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(im)
    fw = w[F].mean(1)
    for k in np.nonzero(fw > 0.01)[0]:
        dr.polygon([(float(u * W), float((1 - v) * H)) for u, v in UV[k]], fill=int(255 * min(1.0, fw[k])))
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(im, float) / 255


def _forehead_wrinkles(F, UV, V, size, sel, brow_z, rng):
    """Horizontal forehead lines and vertical frown lines (procedural), instead of the two hand-painted lines of the original
    texture. The 3-D position (rest pose, with expression) is interpolated per pixel in texture space and the relief computed from
    it: 3–4 nearly horizontal, slightly arched fine lines fading at both ends (about 1 mm wide, unevenly spaced, varying in depth
    along their length), and two short vertical lines between the brows. sel: the triangles involved (forehead and glabella).
    Returns a height in the same units as dl in _rebuild_skin_texture (negative = furrow)."""
    W, H = size
    out = np.zeros((H, W))
    zs = brow_z + np.array([0.012, 0.0205, 0.0300, 0.0395]) + rng.uniform(-0.0015, 0.0015, 4)
    half = np.array([0.034, 0.042, 0.045, 0.036]) * rng.uniform(0.9, 1.1, 4)
    depth = np.array([0.75, 1.0, 0.85, 0.55])
    arc = rng.uniform(0.0010, 0.0022, 4)
    ph = rng.uniform(0, 2 * np.pi, (4, 3))
    for t in np.nonzero(sel)[0]:
        uv = UV[t] * np.array([W, H])
        uv[:, 1] = H - uv[:, 1]
        x0, y0 = np.floor(uv.min(0)).astype(int)
        x1, y1 = np.ceil(uv.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
        if x1 < x0 or y1 < y0:
            continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        P = np.stack([xx.ravel() + 0.5, yy.ravel() + 0.5], 1)
        A, B, C = uv
        M = np.array([[B[0] - A[0], C[0] - A[0]], [B[1] - A[1], C[1] - A[1]]])
        if abs(np.linalg.det(M)) < 1e-9:
            continue
        lb = np.linalg.solve(M, (P - A).T).T
        b = np.stack([1 - lb.sum(1), lb[:, 0], lb[:, 1]], 1)
        ok = (b > -0.02).all(1)
        if not ok.any():
            continue
        X = b[ok] @ V[F[t]]
        x, z = X[:, 0], X[:, 2]
        h = np.zeros(len(X))
        for i in range(4):
            zl = zs[i] + arc[i] * (1 - (x / half[i]) ** 2) + 0.0005 * np.sin(x * 140 + ph[i, 0])
            along = (1 - _smoothstep(np.abs(x), half[i] * 0.6, half[i])) * (0.7 + 0.3 * np.sin(x * 90 + ph[i, 1])) * (0.8 + 0.2 * np.sin(x * 260 + ph[i, 2]))
            h -= depth[i] * along * np.exp(-0.5 * ((z - zl) / 0.00045) ** 2)
        for sx in (-1, 1):                                     # two short vertical lines between the brows
            xl = sx * 0.0055 + 0.0006 * np.sin(z * 300)
            along = _smoothstep(z, brow_z - 0.009, brow_z - 0.004) * (1 - _smoothstep(z, brow_z + 0.006, brow_z + 0.012))
            h -= 0.55 * along * np.exp(-0.5 * ((x - xl) / 0.00040) ** 2)
        out[yy.ravel()[ok], xx.ravel()[ok]] = np.minimum(out[yy.ravel()[ok], xx.ravel()[ok]], h)
    return out * 10.0


def _rebuild_skin_texture(orig, painted, out_col, out_h, F, UV, head, keep_spot, glabella, rng, fh_mask=None, fh_height=None):
    """Rebuild the skin texture. The painted texture = the MakeHuman original + hand-painted changes; the changes are separated and
    layered again:
    - the large brightened scalp area (its edge is a hard vertical line, and at the temples it looks like a patch of skin stuck
      on): dropped; the scalp colour comes from the scalp mask in the material instead;
    - spots (dark blobs that survive an opening): on the face about a third are kept at random, at half contrast, with edges made
      irregular by noise and in varying sizes; none in the middle of the forehead; all on the hands;
    - wrinkles (thin dark lines): only 30% stays in the colour, the rest becomes a bump map (out_h, mid grey = flat, dark =
      furrow); the vertical frown lines are reduced further.
    keep_spot: per-pixel weight map of "a spot may stay on the face" (0 in the middle of the forehead); head: the head region;
    glabella: between the brows."""
    from PIL import Image
    from scipy import ndimage as nd
    o = np.asarray(Image.open(orig).convert("RGB"), float)
    a = np.asarray(Image.open(painted).convert("RGB"), float)
    H, W = o.shape[:2]
    d = a - o                                                   # the hand-painted changes (RGB)
    dl = d.mean(2)
    big = nd.gaussian_filter(dl, 18)
    scalp = big > 6                                             # the large brightened area
    dark = (dl < -4) & ~scalp
    lab0, n0 = nd.label(dark)
    kind = np.zeros(n0 + 1, int)                                # 0 background, 1 spot, 2 wrinkle line, 3 large shadow (eye bags)
    for k, sli in enumerate(nd.find_objects(lab0)):
        yy, xx = np.nonzero(lab0[sli] == k + 1)
        if len(yy) < 4:
            continue
        ev = np.sort(np.linalg.eigvalsh(np.cov(np.stack([yy, xx]).astype(float)) + 1e-6 * np.eye(2)))
        elong = np.sqrt(ev[1] / ev[0])
        length = 4 * np.sqrt(ev[1])
        kind[k + 1] = 2 if (elong > 3.0 and length > 18) else (3 if len(yy) > 500 else 1)   # long and thin: wrinkle; compact: spot; large: shadow
    km = kind[lab0]
    spots = nd.binary_dilation(km == 1, iterations=3) & (dl < -1.5)
    shade = nd.binary_dilation(km == 3, iterations=4) & (dl < -1.0) & ~spots
    lines = nd.binary_dilation(km == 2, iterations=2) & (dl < -1.0) & ~scalp
    lab, n = nd.label(spots)
    # each spot: on the face about a third are kept at random, weighted by keep_spot; on the hands (outside the head region) all
    keep = np.zeros(n + 1)
    if n:
        idx = np.arange(1, n + 1)
        hv = nd.mean(head, lab, idx)
        kv = nd.mean(keep_spot, lab, idx)
        u = rng.random(n)
        keep[1:] = np.where(hv < 0.3, 1.0, np.where(u < 0.33 * np.clip(kv * 1.4, 0, 1), rng.uniform(0.45, 0.6, n), 0.0))
    kmap = keep[lab]
    # irregular edges: noise modulation, then a slight blur
    noise = nd.gaussian_filter(rng.random((H, W)), 3)
    noise = (noise - noise.mean()) / (noise.std() + 1e-9)
    irr = np.clip(0.75 + 0.45 * noise, 0, 1.2)
    spot_d = d * (kmap * np.where(head > 0.3, irr, 1.0))[..., None]
    spot_d = nd.gaussian_filter(spot_d, (1.2, 1.2, 0))
    thick = nd.binary_dilation(nd.binary_opening(dl < -4, structure=np.ones((8, 8))), iterations=2)   # thick blobs stuck on the lines (painted spots)
    line_d = d * (lines & ~thick)[..., None] + 0.3 * d * (lines & thick)[..., None]   # continuous darkness along lines; stuck blobs keep only 30% of their colour
    line_w = 1 - 0.6 * glabella                                  # vertical frown lines reduced further
    if fh_mask is not None:                                     # forehead, glabella: the hand-painted lines are dropped (colour and relief) in favour of the procedural fine lines (relief only)
        line_w = line_w * (1 - fh_mask)
    col = o + spot_d + 0.5 * line_d * line_w[..., None] + 0.6 * d * shade[..., None]
    if fh_height is not None:                                   # the procedural lines leave only a faint trace in the colour (about 4% darker at the deepest)
        col = col * (1 + 0.004 * nd.gaussian_filter(fh_height, 0.6))[..., None]
    # changes outside the head (hands etc.) are kept as they are
    rest = (head < 0.3)[..., None]
    col = np.where(rest, a, col)
    Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).save(out_col)
    os.chmod(out_col, 0o644)
    thin = lines & ~thick                                       # thick blobs on the lines (painted spots) are not pressed in as blobs: the line on either side fills that stretch
    base = np.where(thin, np.maximum(np.minimum(dl, 0.0), -12.0), 0.0)
    num, den = nd.gaussian_filter(base, 3.0), nd.gaussian_filter(thin.astype(float), 3.0)
    fill = (lines & thick) & nd.binary_dilation(thin, iterations=4)
    base = np.where(fill, num / np.maximum(den, 1e-3) * np.clip(den * 3, 0, 1), base)
    hgt = nd.gaussian_filter(base * line_w, 1.5)
    if fh_height is not None:
        hgt = hgt + nd.gaussian_filter(fh_height, 0.6)
    hgt = np.clip(0.5 + hgt / 50.0, 0, 1)
    Image.fromarray((hgt * 255).astype(np.uint8)).save(out_h)
    os.chmod(out_h, 0o644)


def _soften_skin_texture(src, out, V, F, UV, wmask):
    """Skin texture: the forehead lines and frown lines are painted too heavily (they look stern), so the texture is moved part of
    the way towards a blurred version under a mask from the mesh. Everything else is untouched (age spots on the backs of the hands
    stay)."""
    from PIL import Image, ImageDraw, ImageFilter
    im = Image.open(src).convert("RGB")
    W, H = im.size
    mask = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(mask)
    fw = wmask[F].mean(1)
    for k in np.nonzero(fw > 0.02)[0]:
        uv = UV[k]
        dr.polygon([(float(u * W), float((1 - v) * H)) for u, v in uv], fill=int(255 * min(1.0, fw[k])))
    mask = mask.filter(ImageFilter.GaussianBlur(W / 400))
    blur = im.filter(ImageFilter.GaussianBlur(W / 260))
    # only lighten dark fine lines: the brighter of original and blur, mixed by the mask
    a, b = np.asarray(im, float), np.asarray(blur, float)
    lifted = np.maximum(a, b * 0.99)
    m = np.asarray(mask, float)[..., None] / 255 * 0.4             # remove only 40%: 60% of the wrinkles stay
    res = a * (1 - m) + lifted * m
    Image.fromarray(np.clip(res, 0, 255).astype(np.uint8)).save(out)
    os.chmod(out, 0o644)


def _original_skin(diffuse):
    """The MakeHuman original of an aged skin texture "<skin>_aged.png" (its .mhmat diffuse), or None when there is none."""
    from glob import glob as _glob

    from roboaide.resident import makehuman
    try:
        base = os.path.basename(diffuse).replace("_aged.png", "")
        orig = makehuman._mhmat(_glob(os.path.join(makehuman.find(base), "*.mhmat"))[0]).get("diffuse")
    except Exception:
        return None
    return orig if orig and os.path.exists(orig) else None


def head_fx(h, cache_dir):
    """Generate the head look data for Human h; returns dict(head_fx=npz path, diffuse=modified skin texture, eye_diffuse=eye
    texture, hide=[names of card parts to hide]). Results are cached by mesh content."""
    parts = {p["name"]: p for p in h.parts}
    sk = parts["skin"]
    look = sk["look"]
    style = getattr(h, "head_style", None)                      # household members: their own hair, brow colour and palette
    expr = dict(style["expression"]) if style and style.get("expression") is not None else dict(EXPRESSION)   # members: per opening
    key = hashlib.sha256(VERSION.encode())
    key.update(open(__file__, "rb").read())                     # a change to the generating code invalidates the cache
    face = dict((style or {}).get("face") or {})   # additional drawn targets only. The resident's lips follow his rest mesh.
    key.update(json.dumps([expr, HAIR, BROW, LASH, BLINK, face], sort_keys=True).encode())
    if style:
        key.update(json.dumps(style, sort_keys=True, default=str).encode())
    # glasses are in the fingerprint too: without glasses (asleep) the cache with lenses must not be used
    for n in ["skin", "eyebrow001", "eyelashes01", "eyes"] + sorted(n for n in parts if "glasses" in n):
        if n in parts:
            key.update(n.encode())
            key.update(np.ascontiguousarray(parts[n]["V"], np.float32).tobytes())
            # faces are in the fingerprint too: different clothes hide different skin faces, so the set of skin vertices exported to
            # MuJoCo / Blender (np.unique(F)) differs, and the per-vertex masks, anchors and expression indices are numbered by that
            # set (one outfit gives 9845 vertices, another 9864; a shared cache would not match)
            key.update(np.ascontiguousarray(parts[n]["F"], np.int32).tobytes())
    key.update(str(look.get("diffuse")).encode())
    key.update(b"strands")
    tag = key.hexdigest()[:24]
    path = os.path.join(cache_dir, f"headfx_{tag}.npz")
    skin_png = os.path.join(cache_dir, f"skin_soft_{tag}.png")
    eye_png = os.path.join(cache_dir, f"eye_resident_{tag}.png")
    wrinkle_png = os.path.join(cache_dir, f"skin_wrinkle_{tag}.png")
    hide = [n for n in parts if n.startswith("short0") or n.startswith("eyebrow") or n.startswith("eyelashes")]      # hair, brows and lashes are strands
    res = dict(head_fx=path, diffuse=skin_png, eye_diffuse=eye_png, wrinkle=wrinkle_png, hide=sorted(set(hide)))
    nused = len(np.unique(sk["F"]))
    orig = _original_skin(look["diffuse"])
    # the wrinkle height map is written only on the rebuild path (orig found); the soften path has none, and requiring it there made
    # every build a cache miss (~7 s)
    if all(os.path.isfile(f) for f in (path, skin_png, eye_png) + ((wrinkle_png,) if orig else ())):
        try:                                                    # safety check: per-vertex arrays must have as many rows as the current skin vertices, otherwise the cache is invalid and recomputed
            with np.load(path) as z0:
                ok = len(z0["masks"]) == nused and (len(z0["anchor_idx"]) == 0 or int(z0["anchor_idx"].max()) < nused)
        except Exception:
            ok = False
        if ok:
            return res
    rng = np.random.default_rng(20261127)
    hi = h.labels.index("head")
    F = sk["F"]
    used = np.unique(F)
    remap = -np.ones(len(sk["V"]), int)
    remap[used] = np.arange(len(used))
    Fu = remap[F]
    V0 = sk["V"][used]
    W = sk["W"][used]
    Wh = W[:, hi]
    # ---- expression ----
    nv = len(sk["V"])
    delta = np.zeros((nv, 3))
    for k, v in expr.items():
        if v:
            delta += v * _load_target(k, nv)
    if any(face.values()):                                     # faded to 0 within 1.6-2.5 cm of the eyeballs and above the brows,
        fd = np.zeros((nv, 3))                                 # so lids, eyes and hair roots stay where they are
        for k, v in face.items():
            if v:
                fd += v * _load_modelling_target(k, nv)
        Ve_ = parts["eyes"]["V"][np.unique(parts["eyes"]["F"])]
        eL, eR = Ve_[Ve_[:, 0] > 0].mean(0), Ve_[Ve_[:, 0] < 0].mean(0)
        de = np.minimum(np.linalg.norm(sk["V"] - eL, axis=1), np.linalg.norm(sk["V"] - eR, axis=1))
        top = sk["V"][:, 2] - 0.5 * (eL[2] + eR[2])
        delta += fd * (_smoothstep(de, 0.016, 0.025) * (1 - _smoothstep(top, 0.0, 0.02)))[:, None]
    dU = delta[used]
    # closed eyes (used while asleep): a separate displacement, scaled at render time by the eyes state (0 open – 1 closed)
    bdelta = np.zeros((nv, 3))
    asleep = min(expr.get("eyeBlinkLeft", 0), expr.get("eyeBlinkRight", 0)) >= 0.5
    if not asleep:                              # the opening expression itself can already have closed the lids
        for k, v in BLINK.items():
            if v:
                bdelta += v * _load_target(k, nv)
    dB = bdelta[used]
    moved = (np.linalg.norm(dU, axis=1) > 1e-6) | (np.linalg.norm(dB, axis=1) > 1e-6)
    blinked = np.nonzero(np.linalg.norm(dB, axis=1) > 1e-6)[0]
    V = V0 + dU
    N = _vnormals(V, Fu)
    anchors = np.nonzero((Wh > 0.999) & ~moved & (V0[:, 2] > np.percentile(V0[Wh > 0.999, 2], 30)))[0]
    # ---- facial landmarks ----
    eyes = parts["eyes"]
    Ve = eyes["V"][np.unique(eyes["F"])]
    eyeL, eyeR = Ve[Ve[:, 0] > 0].mean(0), Ve[Ve[:, 0] < 0].mean(0)
    hv = V[Wh > 0.99]
    nose = hv[hv[:, 1].argmin()]
    back_y = hv[:, 1].max()
    skull = np.array([0.0, 0.5 * (nose[1] + back_y) + 0.01, eyeL[2] + 0.012])
    # ears: the outermost part on each side; the skull's half width at eye height from a percentile within 1 cm
    zb = np.abs(hv[:, 2] - eyeL[2] + 0.005) < 0.02
    ear_x = np.percentile(np.abs(hv[zb, 0]), 80) - 0.004
    lm = dict(skull=skull, ear_x=ear_x, nose=nose, eyeL=eyeL, eyeR=eyeR)
    # ---- strands ----
    groups = {"hair": _hair(V, Fu, N, Wh, lm, rng) if not style else _hair_member(V, Fu, N, Wh, lm, rng, style["hair"], used)}
    if "eyebrow001" in parts:
        p = parts["eyebrow001"]
        groups["brow"] = _brows((p["V"], p["F"]), V, Fu, N, lm, rng, P=dict(BROW, **((style or {}).get("brow") or {})))   # members: own count and fineness
    if "eyelashes01" in parts:
        p = parts["eyelashes01"]
        from scipy.spatial import cKDTree as _T
        card = p["V"], p["F"]
        # A sleeping infant has closed eyes in the opening expression itself. The resident can also blink at render time.
        shift = dU[_T(V0).query(p["V"])[1]] if asleep else None
        groups["lash"] = _lashes(card, V0 if asleep else V, Fu, V, rng, shift=shift)
        if asleep:
            groups["lashc"] = groups["lash"]
        else:
            shift = dB[_T(V).query(p["V"])[1]]
            groups["lashc"] = _lashes(card, V, Fu, V + dB, np.random.default_rng(5), shift=shift,
                                      P=dict(LASH, upper=85, radius=(5.5e-5, 1.8e-5)))   # a few more, thicker on the closed lids
    if style:
        for g, rng_mel in (("brow", style.get("brow_mel")), ("lash", style.get("lash_mel")), ("lashc", style.get("lash_mel"))):
            if rng_mel and g in groups:
                groups[g]["mel"] = np.random.default_rng(7).uniform(rng_mel[0], rng_mel[1], len(groups[g]["mel"]))
    # ---- skin region masks (per vertex, colour attributes in Blender) ----
    lab = h.labels
    def bw(pred):
        cols = [i for i, n in enumerate(lab) if pred(n)]
        return W[:, cols].sum(1) if cols else np.zeros(len(V))
    hand = bw(lambda n: n.startswith(("wrist", "finger", "metacarpal", "thumb")))
    neck = bw(lambda n: n.startswith("neck"))
    face = Wh * (V[:, 1] < skull[1] - 0.02)
    g = lambda c, s: np.exp(-np.sum((V - c) ** 2, 1) / (2 * s * s))
    cheekL = eyeL + np.array([0.012, -0.012, -0.03])
    cheekR = eyeR + np.array([-0.012, -0.012, -0.03])
    red = 0.9 * (g(cheekL, 0.014) + g(cheekR, 0.014)) + 1.0 * g(nose + np.array([0, 0.004, 0.0]), 0.009)
    # lips: the lips themselves move most in the two "lip roll" actions
    roll = np.linalg.norm(_load_target("mouthRollUpper", nv)[used], axis=1) + np.linalg.norm(_load_target("mouthRollLower", nv)[used], axis=1)
    lip = _smoothstep(roll / max(roll.max(), 1e-9), 0.35, 0.7)
    # forehead and glabella: texture lines lightened, relief reduced
    brow_z = eyeL[2] + 0.018
    forehead = Wh * _smoothstep(V[:, 2], brow_z - 0.006, brow_z + 0.004) * (V[:, 1] < skull[1] - 0.045) * (1 - _smoothstep(V[:, 2], brow_z + 0.06, brow_z + 0.075))
    glabella = g(np.array([0.0, nose[1] + 0.018, brow_z]), 0.012)
    soft = np.clip(0.6 * forehead + 1.0 * glabella, 0, 1)
    # lid margins, caruncle: within 2 mm of the eyeball
    from scipy.spatial import cKDTree
    # only the exposed front of the eyeball (within 45° forward of its centre): the lower half lies under the cheek skin, and using
    # the whole ball would make a patch on the cheekbone wet too (a white spot in lying-down images)
    front = np.zeros(len(Ve), bool)
    for ec in (eyeL, eyeR):
        dv = Ve - ec
        side = np.sign(dv[:, 0]) == np.sign(ec[0])
        front |= side & ((-dv[:, 1]) / np.maximum(np.linalg.norm(dv, axis=1), 1e-9) > 0.7)
    de = cKDTree(Ve[front]).query(V)[0]
    wet = 1 - _smoothstep(de, 0.0006, 0.0022)
    # nails: last segment of each finger, on the back of the hand side, towards the tip
    nail = np.zeros(len(V))
    luna = np.zeros(len(V))
    for i, n in enumerate(lab):
        if n.startswith("finger") and n.endswith(("-3.L", "-3.R")):
            m = W[:, i] > 0.5
            if m.sum() < 5:
                continue
            hd, tl = h.heads[i], h.tails[i]
            ax = (tl - hd) / np.linalg.norm(tl - hd)
            s = ((V - hd) @ ax) / np.linalg.norm(tl - hd)
            if n.startswith("finger1"):
                c = V[m].mean(0)
                # thumbnail direction: the direction farthest from the palm centre in the cross-section of the last segment
                palm = np.array([h.heads[lab.index(f"finger3-1.{n[-1]}")]]).ravel()
                dors = c - palm
                dors -= (dors @ ax) * ax
                dors = -dors / np.linalg.norm(dors)
                dors = np.cross(ax, dors)
                dors = dors if dors[2] > 0 else -dors
            else:
                dors = np.array([0, 0, 1.0]) - ax * ax[2]
                dors /= np.linalg.norm(dors)
            up = N @ dors
            nm = m & (up > 0.5) & (s > 0.4)
            nail[nm] = _smoothstep(up[nm], 0.5, 0.72) * _smoothstep(s[nm], 0.4, 0.5)       # the nail is on the tip half of the last segment
            luna[nm] = 1 - _smoothstep(s[nm], 0.47, 0.58)
    pore = np.clip(0.45 + 0.55 * face + 0.25 * g(nose, 0.02) + 0.15 * neck + 0.35 * hand, 0, 1.4) * (1 - nail)
    lens = None
    gl = [n for n in parts if "glasses" in n]
    if gl:
        lens = _lenses(parts[gl[0]]["V"], parts[gl[0]]["F"], eyeL, eyeR)
    scalp = groups["hair"]["dens"] if "hair" in groups else np.zeros(len(V))     # scalp where hair grows: the texture colour is reddish, moved towards a light scalp colour
    masks = np.stack([pore, np.clip(red, 0, 1), lip, soft, wet, nail, luna, scalp], 1).astype(np.float32)
    # texture coordinate density (UV units per metre, median over the face), which sets the scale of the procedural pores
    UVf = sk["UV"].reshape(len(F), 3, 2)
    a3 = 0.5 * np.linalg.norm(np.cross(V[Fu[:, 1]] - V[Fu[:, 0]], V[Fu[:, 2]] - V[Fu[:, 0]]), axis=1)
    e1, e2 = UVf[:, 1] - UVf[:, 0], UVf[:, 2] - UVf[:, 0]
    auv = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    fm = (face[Fu].mean(1) > 0.5) & (a3 > 0)
    upm = float(np.sqrt(np.median(auv[fm] / a3[fm])))
    # ---- save ----
    out = dict(anchor_idx=anchors.astype(np.int32), anchor_rest=V0[anchors].astype(np.float32),
               expr_idx=np.nonzero(moved)[0].astype(np.int32), expr_delta=dU[moved].astype(np.float32),
               blink_idx=blinked.astype(np.int32), blink_delta=dB[blinked].astype(np.float32),
               masks=masks, uv_per_m=np.float32(upm), mask_names=np.array(["pore", "red", "lip", "soft", "wet", "nail", "luna", "scalp"]))
    for gname, G in groups.items():
        n, k = G["pts"].shape[:2]
        r0, r1 = G["rad"]
        out[f"{gname}_pts"] = G["pts"].reshape(-1, 3).astype(np.float32)
        out[f"{gname}_k"] = np.int32(k)
        out[f"{gname}_rad"] = np.tile(np.linspace(r0, r1, k), n).astype(np.float32)
        out[f"{gname}_mel"] = G["mel"].astype(np.float32)
        out[f"{gname}_root"] = G["root"].astype(np.float32)
        out[f"{gname}_rn"] = G["rn"].astype(np.float32)
    if lens is not None:
        out["lens_V"], out["lens_F"] = lens[0].astype(np.float32), lens[1].astype(np.int32)
    if style and style.get("palette"):                         # strand colour ramp [(position, (r, g, b)), ...] (linear)
        out["palette"] = np.array([[p_] + list(c_) for p_, c_ in style["palette"]], np.float32)
    os.makedirs(cache_dir, exist_ok=True)
    tmp = path + f".tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **out)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)
    # skin texture: forehead and glabella lines lightened
    if orig:
        from PIL import Image as _I
        size = _I.open(look["diffuse"]).size
        head = _raster(Fu, UVf, (Wh > 0.5).astype(float), size, blur=4)
        fc = g(np.array([0.0, nose[1] + 0.02, brow_z + 0.03]), 0.028)        # middle of the forehead: no spots
        keep_spot = _raster(Fu, UVf, np.clip(1 - 1.6 * fc, 0, 1), size, blur=6)
        glab = _raster(Fu, UVf, glabella, size, blur=6)
        fhw = np.clip(_smoothstep(V[:, 2], brow_z - 0.012, brow_z - 0.004) * Wh * (V[:, 1] < skull[1] - 0.03)
                      * (1 - _smoothstep(V[:, 2], brow_z + 0.055, brow_z + 0.07)), 0, 1)
        fh_mask = _raster(Fu, UVf, fhw, size, blur=5)
        fh_h = _forehead_wrinkles(Fu, UVf, V, size, (fhw[Fu].max(1) > 0.02), brow_z, np.random.default_rng(31))
        _rebuild_skin_texture(orig, look["diffuse"], skin_png, wrinkle_png, Fu, UVf, head, keep_spot, glab, np.random.default_rng(11),
                              fh_mask=fh_mask, fh_height=fh_h)
    else:
        _soften_skin_texture(look["diffuse"], skin_png, V, Fu, UVf, soft)
    _eye_texture(eyes["look"]["diffuse"], eye_png)
    return res


def set_eye_state(heads, skins, name, value):
    """Apply a visual eye command to its named skin. A legacy unnamed command requires a single head."""
    for i, head in heads.items():
        if (name and skins[i]["name"] == name) or (not name and len(heads) == 1):
            head.set_eyes(float(value))
            return True
    return False


def with_eyes(backend, state=None):
    """Add the resident's closed-eye state to the visual state of a render request: "eyes:<prefix>skin" = 1 (closed, asleep at
    the start) or 0 (open). Taken from the scene's resident adapter (human and eyes_closed of ResidentPort in
    benchmark/s01/adapter.py). Returned unchanged when there is no resident."""
    el = getattr(backend, "resident", None)
    h = getattr(el, "human", None)
    if h is None:
        return state
    st = dict(state or {})
    st[f"eyes:{h.prefix}skin"] = 1.0 if getattr(el, "eyes_closed", False) else 0.0
    return st


# ======================== Blender side ========================

def kabsch(A, B):
    """Find R, t with R @ A + t ≈ B (A, B are (n,3))."""
    ca, cb = A.mean(0), B.mean(0)
    Hm = (A - ca).T @ (B - cb)
    U, S, Vt = np.linalg.svd(Hm)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


class BlenderHeadFx:
    """Per frame: head registration, expression displacement, pose of the strand objects, flattening the downward hair when
    lying flat."""

    def __init__(self, npz, curve_objs):
        z = np.load(npz)
        self.ai, self.ar = z["anchor_idx"], z["anchor_rest"].astype(float)
        self.ei, self.ed = z["expr_idx"], z["expr_delta"].astype(float)
        self.bi = z["blink_idx"] if "blink_idx" in z else np.zeros(0, int)
        self.bd = z["blink_delta"].astype(float) if "blink_delta" in z else np.zeros((0, 3))
        self.eyes = None
        self.objs = curve_objs                 # {group name: object}
        self.rest = {}
        for g, ob in curve_objs.items():
            if f"{g}_pts" in z:
                k = int(z[f"{g}_k"])
                P = z[f"{g}_pts"].astype(float).reshape(-1, k, 3)
                self.rest[g] = (P, z[f"{g}_rn"].astype(float))
        self.lastR = None
        self.set_eyes(0.0)

    def set_eyes(self, v):
        """v: 0 eyes open, 1 eyes closed (asleep). Switches to the matching set of lashes."""
        v = float(np.clip(v, 0, 1))
        if v == self.eyes:
            return
        self.eyes = v
        for g, show in (("lash", v < 0.5), ("lashc", v >= 0.5)):
            if g in self.objs:
                self.objs[g].hide_render = not show

    def apply(self, seg):
        """seg: this skin's vertices in this frame (flat array). Returns the vertices with the expression added and puts the strand
        objects at the head pose."""
        from mathutils import Matrix
        X = seg.reshape(-1, 3)
        R, t = kabsch(self.ar, X[self.ai].astype(float))
        X = X.copy()
        X[self.ei] += (self.ed @ R.T).astype(X.dtype)
        if self.eyes:
            X[self.bi] += (self.eyes * self.bd @ R.T).astype(X.dtype)
        M = Matrix(np.block([[R, t[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]).tolist())
        for ob in self.objs.values():
            ob.matrix_world = M
        if self.lastR is None or np.abs(R - self.lastR).max() > 0.02:
            self._press(R)
            self.lastR = R
        return X.ravel()

    def _press(self, R):
        """Hair on downward-facing scalp (normal towards -z) is flattened against the scalp: its height above the scalp is reduced
        to a tenth according to how far it faces down."""
        if "hair" not in self.rest:
            return
        P, rn = self.rest["hair"]
        nz = rn @ R.T[:, 2]                                  # z component of the root normal in world coordinates
        s = np.clip((-nz - 0.25) / 0.45, 0, 1) ** 1.5 * 0.9
        root = P[:, :1]
        off = P - root
        h = (off * rn[:, None]).sum(2, keepdims=True)
        Q = P - s[:, None, None] * h * rn[:, None]
        cv = self.objs["hair"].data
        cv.position_data.foreach_set("vector", Q.astype(np.float32).ravel())
        cv.update_tag() if hasattr(cv, "update_tag") else None


def _locks(roots, cell=0.006, seed=5):
    """A value 0-1 per strand, shared by strands whose roots are near each other: random seed points about `cell` apart, each with
    its own value (a lock), plus a smooth wave so the locks shade into each other. Numpy only (runs in Blender)."""
    rng = np.random.default_rng(seed)
    lo, hi_ = roots.min(0), roots.max(0)
    ns = int(np.clip(np.prod(np.maximum(hi_ - lo, cell)) / cell ** 3, 50, 4000))
    seeds = lo + rng.random((ns, 3)) * (hi_ - lo)
    val = rng.random(ns)
    out = np.empty(len(roots))
    for i in range(0, len(roots), 8192):
        d = ((roots[i:i + 8192, None, :] - seeds[None]) ** 2).sum(-1)
        out[i:i + 8192] = val[d.argmin(1)]
    w = np.zeros(len(roots))
    for _ in range(6):
        k_ = rng.normal(size=3)
        k_ *= 2 * np.pi / (np.linalg.norm(k_) * rng.uniform(0.01, 0.03))
        w += np.sin(roots @ k_ + rng.uniform(0, 2 * np.pi))
    return np.clip(0.7 * out + 0.3 * (0.5 + w / 6), 0, 1)


# strand colour variation per group: (spread of the per-strand random brightness factor, root-to-tip lightening)
HAIR_VARY = {"hair": (0.3, 0.4), "brow": (0.35, 0.1), "lash": (0.2, 0.0), "lashc": (0.2, 0.0)}
HAIR_LOCK = 0.6            # brightness spread between locks (x 0.4 - 1.6): what survives the denoiser at robot-view distance


def _hair_material(name, group, palette=None):
    """Strand material: each strand's colour from the point attribute melanin through a colour ramp (0 white -> 0.3 dark grey -> 0.75
    nearly black, or the member's palette), varied per strand, per lock and from root to tip; Principled BSDF."""
    import bpy
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_type = "GEOMETRY"
    at.attribute_name = "melanin"
    ramp = nt.nodes.new("ShaderNodeValToRGB")                  # per-strand colour: white -> grey -> dark grey-black
    cr = ramp.color_ramp
    cr.elements[0].position, cr.elements[0].color = 0.0, (0.76, 0.75, 0.73, 1)
    cr.elements[1].position, cr.elements[1].color = 0.75, (0.05, 0.045, 0.04, 1)
    e = cr.elements.new(0.3)
    e.color = (0.17, 0.165, 0.16, 1)
    if palette is not None:                                     # a member's own hair colour ramp (household members)
        pal = [tuple(float(x) for x in row) for row in palette]
        while len(cr.elements) > len(pal):
            cr.elements.remove(cr.elements[-1])
        while len(cr.elements) < len(pal):
            cr.elements.new(0.5)
        for el_, row in zip(cr.elements, pal):
            el_.position, el_.color = row[0], (row[1], row[2], row[3], 1)
    nt.links.new(at.outputs["Fac"], ramp.inputs["Fac"])
    # strand-to-strand and root-to-tip variation (Hair Info: Random per strand, Intercept 0 root - 1 tip): at 6 samples the
    # denoiser smooths a uniform strand colour into a shell; varied strand albedo survives it (the albedo pass guides the denoiser)
    # and reads as hair
    hi = nt.nodes.new("ShaderNodeHairInfo")
    var = _math(nt, "MULTIPLY_ADD", hi.outputs["Random"], HAIR_VARY[group][0], c=1.0 - 0.5 * HAIR_VARY[group][0])
    tip = _math(nt, "MULTIPLY_ADD", hi.outputs["Intercept"], HAIR_VARY[group][1], c=1.0)
    fac = _math(nt, "MULTIPLY", var, tip)
    if group == "hair":                                         # locks (bl_build): brightness shared by neighbouring strands
        amp = HAIR_LOCK if palette is not None else 0.5 * HAIR_LOCK          # the resident's grizzled hair: half (its grey mix already varies)
        lock = _math(nt, "MULTIPLY_ADD", _attr(nt, "lock"), 2 * amp, c=1.0 - amp)
        fac = _math(nt, "MULTIPLY", fac, lock)
    col = _mix(nt, 1.0, ramp.outputs["Color"], _comb(nt, fac), "MULTIPLY")
    # plain Principled: with Cycles' Principled Hair (Chiang) the dark strands among thin dense hair are washed out by multiple
    # scattering and highlights, so grizzled hair turns white as a whole and dark eyebrows go pale; the members' dark hair turned
    # brown and see-through (the scalp glowed through it); with Principled each strand's shade is kept
    hb = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(col, hb.inputs["Base Color"])
    rough = 0.46 if group == "hair" else 0.45                   # hair 0.38 gave one broad sheen over a dark crown (a glossy cap)
    if group == "hair":                                         # some locks a little glossier than others
        nt.links.new(_math(nt, "MULTIPLY_ADD", _attr(nt, "lock"), -0.3, c=rough + 0.15), hb.inputs["Roughness"])
    else:
        hb.inputs["Roughness"].default_value = rough
    hb.inputs["Specular IOR Level"].default_value = 0.55 if group == "hair" else 0.3
    out = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
    nt.links.new(hb.outputs[0], out.inputs["Surface"])
    return mat


def bl_build(ob, L, skin_index, coll):
    """Called while building the scene: add the region mask attributes to the skin mesh and create the strand curve objects
    (tagged hair_skin = skin index, hair_group = group name)."""
    import bpy
    z = np.load(L["head_fx"])
    M = z["masks"]
    if len(M) != len(ob.data.vertices):                         # safety check: nothing is built when the cache does not match this skin; bl_setup does the fallback and flag
        return
    for j, nm in enumerate(z["mask_names"]):
        a = ob.data.attributes.new("skin_" + str(nm), "FLOAT", "POINT")
        a.data.foreach_set("value", M[:, j].astype(np.float32))
    for g in ("hair", "brow", "lash", "lashc"):
        if f"{g}_pts" not in z:
            continue
        k = int(z[f"{g}_k"])
        P = z[f"{g}_pts"]
        n = len(P) // k
        cv = bpy.data.hair_curves.new(f"{ob.name}_{g}")
        cv.add_curves([k] * n)
        cv.position_data.foreach_set("vector", P.ravel())
        r = cv.attributes.get("radius") or cv.attributes.new("radius", "FLOAT", "POINT")
        r.data.foreach_set("value", z[f"{g}_rad"])
        if g == "hair":                                             # locks: neighbouring strands share a brightness (streaks along the hair)
            lk = cv.attributes.new("lock", "FLOAT", "POINT")
            lk.data.foreach_set("value", np.repeat(_locks(P.reshape(n, k, 3)[:, 0]), k).astype(np.float32))
        m = cv.attributes.new("melanin", "FLOAT", "POINT")           # per-strand colour (on the points: Cycles does not read curve-domain attributes reliably)
        m.data.foreach_set("value", np.repeat(z[f"{g}_mel"], k).astype(np.float32))
        cv.materials.append(_hair_material(f"{ob.name}_{g}_mat", g, z["palette"] if "palette" in z else None))
        co = bpy.data.objects.new(f"{ob.name}_{g}", cv)
        co["hair_skin"], co["hair_group"] = skin_index, g
        coll.objects.link(co)
    if "lens_V" in z and L.get("lenses", True):
        me = bpy.data.meshes.new(f"{ob.name}_lens")
        me.from_pydata(z["lens_V"].tolist(), [], z["lens_F"].tolist())
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.materials.append(_lens_material(f"{ob.name}_lens_mat"))
        lo = bpy.data.objects.new(f"{ob.name}_lens", me)
        lo["hair_skin"], lo["hair_group"] = skin_index, "lens"
        lo.visible_shadow = False
        coll.objects.link(lo)


def _lens_material(name):
    """Lenses: transparent + Fresnel reflection (no refraction, the eyes stay visible), with a faint cool anti-reflection coating
    sheen."""
    import bpy
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    gl = nt.nodes.new("ShaderNodeBsdfGlossy")
    gl.inputs["Roughness"].default_value = 0.03
    gl.inputs["Color"].default_value = (0.95, 0.97, 1.0, 1)
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.12
    mx = nt.nodes.new("ShaderNodeMixShader")
    fr = nt.nodes.new("ShaderNodeMath")
    fr.operation = "MULTIPLY"
    fr.inputs[1].default_value = 0.3                          # reflection reduced to barely visible
    nt.links.new(lw.outputs["Fresnel"], fr.inputs[0])
    nt.links.new(fr.outputs[0], mx.inputs["Fac"])
    nt.links.new(tr.outputs[0], mx.inputs[1])
    nt.links.new(gl.outputs[0], mx.inputs[2])
    out = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
    nt.links.new(mx.outputs[0], out.inputs["Surface"])
    return mat


FALLBACK = []          # names of skins that fell back to the plain look (reported in the render process's @@STAT every frame: headfx_fallback)


def bl_fallback(name, skins, skin_look, why):
    """When the head detail cannot be used, fall back to the complete plain look: the textured-shell hair and the eyebrow and lash
    cards are shown again, strands and lenses hidden; prints a line with the fixed marker HEADFX_FALLBACK."""
    import bpy
    FALLBACK.append(name)
    print(f"HEADFX_FALLBACK {name}: {why}; falling back to the textured-shell hair and the eyebrow and lash cards", flush=True)
    for ob, nv in skins:
        Lk = skin_look.get(ob.name) or {}
        if Lk.get("hide_render"):
            ob.hide_render = False
    for o in bpy.data.objects:
        if "hair_skin" in o:
            o.hide_render = True


def bl_setup(skins, skin_look):
    """Called after the scene is built or read back from the cache: returns {skin index: BlenderHeadFx}. skins: [(object, vertex
    count)]."""
    import bpy
    curves = {}
    for o in bpy.data.objects:
        if "hair_skin" in o:
            curves.setdefault(int(o["hair_skin"]), {})[str(o["hair_group"])] = o
    fx = {}
    for i, (ob, nv) in enumerate(skins):
        L = skin_look.get(ob.name.split(".")[0]) or skin_look.get(ob.name)
        if L and L.get("head_fx") and os.path.exists(L["head_fx"]):
            with np.load(L["head_fx"]) as z:
                if len(z["masks"]) != nv:                       # safety check: when the cache does not match this skin (different vertex count), fall back and flag
                    bl_fallback(ob.name, skins, skin_look, f"the head detail cache has {len(z['masks'])} vertices, the skin {nv} vertices")
                    continue
            try:
                fx[i] = BlenderHeadFx(L["head_fx"], curves.get(i, {}))
            except Exception as e:                              # likewise when it cannot be read
                bl_fallback(ob.name, skins, skin_look, f"error reading the head detail: {e!r}"[:300])
    return fx


def _attr(nt, name):
    a = nt.nodes.new("ShaderNodeAttribute")
    a.attribute_type = "GEOMETRY"
    a.attribute_name = name
    return a.outputs["Fac"]


def _math(nt, op, a, b=None, clamp=False, c=None):
    m = nt.nodes.new("ShaderNodeMath")
    m.operation = op
    m.use_clamp = clamp
    for k, v in enumerate((a, b, c)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            m.inputs[k].default_value = v
        else:
            nt.links.new(v, m.inputs[k])
    return m.outputs[0]


def _mix(nt, fac, a, b, blend="MIX"):
    m = nt.nodes.new("ShaderNodeMix")
    m.data_type, m.blend_type = "RGBA", blend
    for sock, v in ((m.inputs["Factor"], fac), (m.inputs["A"], a), (m.inputs["B"], b)):
        if isinstance(v, (int, float)):
            sock.default_value = v
        elif isinstance(v, tuple):
            sock.default_value = v
        else:
            nt.links.new(v, sock)
    return m.outputs["Result"]


def _comb(nt, v):
    """A grey colour from a value socket."""
    c = nt.nodes.new("ShaderNodeCombineColor")
    for k in ("Red", "Green", "Blue"):
        nt.links.new(v, c.inputs[k])
    return c.outputs["Color"]


def _lin(c):
    """sRGB (0–255) -> linear, with alpha."""
    c = [x / 255.0 for x in c[:3]]
    return tuple(((x / 12.92) if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4) for x in c) + (1.0,)


def bl_skin_material(mat, L):
    """Detail of the skin material (called after skin_material has built the basic nodes): flush on cheekbones and nose tip, lip
    colour, nails (gloss and lunula), weaker relief of forehead and frown lines, procedural relief of pores and fine lines
    (different strengths on face, neck and back of the hands), moist lid margins, subsurface scattering."""
    nt = mat.node_tree
    b = nt.nodes["Principled BSDF"]
    z = np.load(L["head_fx"])
    upm = float(z["uv_per_m"]) if "uv_per_m" in z else 1.0
    pore, red, lip, soft, wet, nail, luna, scalp = (_attr(nt, "skin_" + n) for n in ("pore", "red", "lip", "soft", "wet", "nail", "luna", "scalp"))
    # ---- colour ----
    base_links = [l for l in nt.links if l.to_socket == b.inputs["Base Color"]]
    mm = None
    if base_links:
        col = base_links[0].from_socket
        # the texture's own skin tone is saturated and dark (cheek albedo about sRGB 167/98/70, R/G 1.7): under the room's modest
        # lighting and the AgX tone mapping it turns deep orange. A little less saturation and a little more value move it towards
        # the resident's skin tone (about 185/130/105)
        sk = nt.nodes.new("ShaderNodeHueSaturation")
        sk.name = "skin_tone"
        tone = L.get("skin_tone", "b")
        tone = SKIN_TONE[tone] if isinstance(tone, str) else tuple(tone)        # household members give (hue, saturation, value) for their own texture
        sk.inputs["Hue"].default_value, sk.inputs["Saturation"].default_value, sk.inputs["Value"].default_value = tone
        nt.links.new(col, sk.inputs["Color"])
        col = sk.outputs["Color"]
        mt = nt.nodes.new("ShaderNodeTexNoise")                       # low-frequency mottling (old skin is uneven: yellowish and brownish patches)
        mt.inputs["Scale"].default_value = 1.0 / (0.012 * upm)
        mt.inputs["Detail"].default_value = 4.0
        uvm = nt.nodes.new("ShaderNodeUVMap")
        uvm.uv_map = "uv"
        nt.links.new(uvm.outputs["UV"], mt.inputs["Vector"])
        mm = nt.nodes.new("ShaderNodeMapRange")
        mm.inputs["From Min"].default_value, mm.inputs["From Max"].default_value = 0.35, 0.65
        nt.links.new(mt.outputs["Fac"], mm.inputs["Value"])
        col = _mix(nt, _math(nt, "MULTIPLY", mm.outputs["Result"], 0.35), col, _mix(nt, 1.0, col, _lin((236, 214, 190)), "MULTIPLY"))
        col = _mix(nt, _math(nt, "MULTIPLY", scalp, L.get("scalp_mix", 0.5)), col, _lin(tuple(L.get("scalp_tint", (214, 186, 172)))))   # members: the infant's scalp an even hair-coloured cap under its fine hair (the painted texture showed through, mottled)
        col = _mix(nt, _math(nt, "MULTIPLY", red, 0.55), col, _mix(nt, 1.0, col, _lin((255, 196, 188)), "MULTIPLY"))
        hs = nt.nodes.new("ShaderNodeHueSaturation")                  # lip colour: towards the skin tone, less saturated (the texture's lips are too pink and vivid)
        hs.inputs["Saturation"].default_value = L.get("lip_sat", 0.75)       # household members: their own lip tint (skin_look)
        hs.inputs["Value"].default_value = L.get("lip_val", 0.96)
        nt.links.new(col, hs.inputs["Color"])
        col = _mix(nt, _math(nt, "MULTIPLY", lip, L.get("lip_mix", 0.6)), col,
                   _mix(nt, 1.0, hs.outputs["Color"], _lin(L.get("lip_tint", (236, 214, 200))), "MULTIPLY"))
        col = _mix(nt, _math(nt, "MULTIPLY", nail, 0.45), col, _mix(nt, 1.0, col, _lin((246, 222, 218)), "MULTIPLY"))
        col = _mix(nt, _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", nail, luna), 0.45), col, _lin((232, 214, 206)))
        nt.links.new(col, b.inputs["Base Color"])
    # ---- relief: the texture-derived relief is weakened on forehead and glabella; pores (Voronoi) and fine lines (stretched noise) on top ----
    nrm = None
    for l in list(nt.links):
        if l.to_socket == b.inputs["Normal"]:
            nrm = l.from_socket
            bn = l.from_node
            if bn.type == "BUMP":
                s = _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", 1.0, _math(nt, "MULTIPLY", soft, 0.35)), bn.inputs["Strength"].default_value)
                nt.links.new(s, bn.inputs["Strength"])
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "uv"
    if L.get("wrinkle") and os.path.exists(L["wrinkle"]):         # wrinkles are mostly relief (only very faint dark lines in the colour)
        wi = nt.nodes.new("ShaderNodeTexImage")
        import bpy
        wi.image = bpy.data.images.load(L["wrinkle"], check_existing=True)
        wi.image.colorspace_settings.name = "Non-Color"
        wi.interpolation = "Cubic"
        nt.links.new(uv.outputs["UV"], wi.inputs["Vector"])
        wb = nt.nodes.new("ShaderNodeBump")
        wb.inputs["Strength"].default_value = L.get("wrinkle_strength", 0.8)
        wb.inputs["Distance"].default_value = 0.005
        nt.links.new(wi.outputs["Color"], wb.inputs["Height"])
        if nrm is not None:
            nt.links.new(nrm, wb.inputs["Normal"])
        nrm = wb.outputs["Normal"]
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "F1"
    vor.inputs["Scale"].default_value = 1.0 / (0.00055 * upm)            # pore spacing about 0.55 mm
    vor.inputs["Randomness"].default_value = 0.9
    nt.links.new(uv.outputs["UV"], vor.inputs["Vector"])
    pr = _math(nt, "POWER", vor.outputs["Distance"], 0.5)
    b2 = nt.nodes.new("ShaderNodeBump")
    b2.inputs["Distance"].default_value = 0.0004          # 0.0003 left close-ups smooth and plastic after the denoiser
    nt.links.new(pr, b2.inputs["Height"])
    nt.links.new(_math(nt, "MULTIPLY", pore, L.get("pore", 0.4)), b2.inputs["Strength"])
    if nrm is not None:
        nt.links.new(nrm, b2.inputs["Normal"])
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 6.0, 1.0)
    nt.links.new(uv.outputs["UV"], mp.inputs["Vector"])
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 1.0 / (0.006 * upm)
    nz.inputs["Detail"].default_value = 6.0
    nz.inputs["Roughness"].default_value = 0.65
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    b3 = nt.nodes.new("ShaderNodeBump")
    b3.inputs["Distance"].default_value = 0.0004
    nt.links.new(nz.outputs["Fac"], b3.inputs["Height"])
    nt.links.new(_math(nt, "MULTIPLY", pore, L.get("fine_lines", 0.2)), b3.inputs["Strength"])
    nt.links.new(b2.outputs["Normal"], b3.inputs["Normal"])
    nt.links.new(b3.outputs["Normal"], b.inputs["Normal"])
    # ---- roughness: base 0.56, varying with the pore noise; moist lid margins, glossy nails ----
    r = _math(nt, "ADD", L.get("skin_rough", 0.56), _math(nt, "MULTIPLY", nz.outputs["Fac"], L.get("rough_var", 0.12)))
    r = _math(nt, "SUBTRACT", r, _math(nt, "MULTIPLY", wet, 0.38))
    r = _math(nt, "SUBTRACT", r, _math(nt, "MULTIPLY", nail, 0.28), clamp=True)
    nt.links.new(r, b.inputs["Roughness"])
    b.inputs["Specular IOR Level"].default_value = 0.3
    nt.links.new(_math(nt, "ADD", _math(nt, "MULTIPLY", nail, 0.7), _math(nt, "MULTIPLY", wet, 0.6)), b.inputs["Coat Weight"])
    b.inputs["Coat Roughness"].default_value = 0.12
    # ---- subsurface scattering: like skin (red light travels far), not like wax (moderate weight, small radius) ----
    try:
        b.subsurface_method = "RANDOM_WALK_SKIN"
    except Exception:
        pass
    b.inputs["Subsurface Weight"].default_value = L.get("sss", 0.22)
    b.inputs["Subsurface Radius"].default_value = (1.0, 0.40, 0.22)
    # scattering distance varying +-20 % with the low-frequency mottling (thinner and thicker skin; one uniform radius reads as wax)
    sss = L.get("sss_scale", 0.0025)
    if mm is not None:                                            # mm: the mottling map range above
        nt.links.new(_math(nt, "MULTIPLY_ADD", mm.outputs["Result"], 0.4 * sss, c=0.8 * sss), b.inputs["Subsurface Scale"])
    else:
        b.inputs["Subsurface Scale"].default_value = sss


def bl_eye_material(mat, L):
    """Eyes: the cornea shell (the bottom-right patch of the texture) is fully transparent, the moist eyeball surface (coat layer,
    IOR 1.376) gives highlights; AO darkens the area near the lids so no gap shows between eyeball and lids."""
    nt = mat.node_tree
    b = nt.nodes["Principled BSDF"]
    for l in list(nt.links):
        if l.to_socket == b.inputs["Alpha"]:
            nt.links.remove(l)
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "uv"
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])
    corn = _math(nt, "MULTIPLY", _math(nt, "GREATER_THAN", sep.outputs["X"], 0.86), _math(nt, "LESS_THAN", sep.outputs["Y"], 0.14))
    base_links = [l for l in nt.links if l.to_socket == b.inputs["Base Color"]]
    if base_links:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.inputs["Distance"].default_value = 0.006
        ao.only_local = True
        f = nt.nodes.new("ShaderNodeMapRange")
        f.inputs["To Min"].default_value = 0.75                   # 0.55 greyed the whole visible sclera in a narrow opening
        nt.links.new(ao.outputs["AO"], f.inputs["Value"])
        col = _mix(nt, 1.0, base_links[0].from_socket, f.outputs["Result"], "MULTIPLY")
        col = _mix(nt, corn, col, (1.0, 1.0, 1.0, 1.0))
        nt.links.new(col, b.inputs["Base Color"])
    nt.links.new(_math(nt, "SUBTRACT", 1.0, corn), b.inputs["Alpha"])
    # cornea: the model's cornea shell is a single-sided surface (inconsistent normals); refracting at the real IOR gives total
    # internal reflection and the whole patch turns grey like a mirror over the iris; non-refracting transmission still darkens the
    # iris by half. So the cornea shell is fully transparent and the moist highlight comes from the coat layer (IOR 1.376) of the
    # eyeball surface beneath.
    b.inputs["IOR"].default_value = 1.376
    b.inputs["Roughness"].default_value = 0.18
    nt.links.new(_math(nt, "SUBTRACT", 0.18, _math(nt, "MULTIPLY", corn, 0.18)), b.inputs["Roughness"])
    # Keep the reflection mostly in the corneal coat. A second broad window highlight from the iris obscures
    # the pupil at room-camera resolution, particularly when only one eye faces the window.
    b.inputs["Specular IOR Level"].default_value = 0.05
    b.inputs["Coat Weight"].default_value = 0.68
    b.inputs["Coat Roughness"].default_value = 0.07
    b.inputs["Coat IOR"].default_value = 1.376
