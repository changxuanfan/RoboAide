"""Tailoring the built garments (assets/resident/clothes: sweater, ribbing, trousers) to a household member's body.

The built garments were made for the S01 resident (an 82-year-old man) by a cloth simulation and are stored bound to his skin by
triangle (makehuman.fit_built: barycentric point + offset in the bound triangle's frame). Carried over to another body that way,
the triangle frames turn with the new body's curvature (breasts, a slimmer belly, a child's or an infant's proportions) and the
offsets swing sideways: knots of cloth on the chest, a ballooning hem and crumpled trouser legs.

The tailor re-derives each garment for the member instead (appearance only; no simulation number depends on it):
  1. transfer: every garment vertex as its closest point on the S01 skin (barycentric, the meshes share Anny's topology) plus a
     signed distance along the smooth skin normal there; on the member the same skin point and its normal, at the distance
     remapped for this body: ease(d) = gap + scale * (d - gap), clipped to [gap, max_ease] (a younger, fitted cut: less ease than
     the resident's loose clothes; children and infants scale the distance with their size);
  2. smooth: a few Taubin passes (shrink-free smoothing) of the garment surface with a push-out to `gap` from the skin after each
     pass: the cloth bridges hollows (between the breasts, the small of the back, the crotch) instead of following every dip, and
     any remaining crease from the transfer is evened out;
  3. folds: the high-frequency part of the S01 distance field (what a 15-pass Laplacian of it removes) is added back at
     `fold` x its size, so the garment keeps soft cloth folds at elbows, knees and hem without the lumps.
The result is stored as tailored_<hash>.npz by body mesh, garment and parameters (like the layer cache): read from the pack's
assets/resident/ when published there, otherwise derived once in process-local scratch space.
"""

import hashlib
import os
import tempfile

import numpy as np
from scipy.spatial import cKDTree

VERSION = "tailor-v9"


def vertex_normals(V, F):
    N = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    n = np.linalg.norm(N, axis=1, keepdims=True)
    return np.where(n > 1e-12, N / np.maximum(n, 1e-12), 0.0)


def closest_on_mesh(P, V, F, k=12):
    """Closest point of each P on the triangle mesh (V, F): (face index, barycentric (n, 3)). Candidates: the k faces with the
    nearest centroids (exact point-triangle distance among them)."""
    C = V[F].mean(1)
    _, cand = cKDTree(C).query(P, k)
    A, B, Cc = V[F[cand, 0]], V[F[cand, 1]], V[F[cand, 2]]
    bc = _closest_bary(P[:, None, :], A, B, Cc)
    Q = bc[..., :1] * A + bc[..., 1:2] * B + bc[..., 2:] * Cc
    d = np.linalg.norm(Q - P[:, None, :], axis=2)
    j = d.argmin(1)
    r = np.arange(len(P))
    return cand[r, j], bc[r, j]


def _closest_bary(P, A, B, C):
    """Barycentric coordinates of the closest point on triangles ABC to P (Ericson, Real-Time Collision Detection 5.1.5),
    vectorised over any leading shape."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = P - B
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = P - C
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) > 1e-18, va + vb + vc, 1e-18)
    v, w = vb / den, vc / den
    out = np.stack([1 - v - w, v, w], -1)

    # regions (in reverse priority so the earlier tests win)
    def put(mask, bary):
        nonlocal out
        out = np.where(mask[..., None], bary, out)

    # edge BC
    t = np.clip((d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-18, (d4 - d3) + (d5 - d6), 1e-18), 0, 1)
    put((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), np.stack([0 * t, 1 - t, t], -1))
    # edge AC
    t = np.clip(d2 / np.where(np.abs(d2 - d6) > 1e-18, d2 - d6, 1e-18), 0, 1)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.stack([1 - t, 0 * t, t], -1))
    # edge AB
    t = np.clip(d1 / np.where(np.abs(d1 - d3) > 1e-18, d1 - d3, 1e-18), 0, 1)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.stack([1 - t, t, 0 * t], -1))
    one = np.ones_like(d1)
    zero = np.zeros_like(d1)
    put((d6 >= 0) & (d5 <= d6), np.stack([zero, zero, one], -1))
    put((d3 >= 0) & (d4 <= d3), np.stack([zero, one, zero], -1))
    put((d1 <= 0) & (d2 <= 0), np.stack([one, zero, zero], -1))
    return out


def _neighbours(F, n):
    """Sparse uniform Laplacian (row-normalised adjacency) of a triangle mesh with n vertices."""
    from scipy.sparse import coo_matrix

    i = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    j = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    from scipy.sparse import diags

    return diags(1.0 / np.maximum(deg, 1)) @ A


def _push_out(P, Vs, Ns, tree, gap):
    """Move points that are closer than gap to the skin (point-to-plane against the nearest 4 skin vertices) out along the normal."""
    d, i = tree.query(P, 4)
    w = 1.0 / np.maximum(d, 1e-5)
    w /= w.sum(1, keepdims=True)
    n = (Ns[i] * w[..., None]).sum(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    sd = (((P[:, None, :] - Vs[i]) * Ns[i]).sum(2) * w).sum(1)
    short = np.maximum(gap - sd, 0.0)
    return P + short[:, None] * n, sd


def tailor(Pg, Fg, V_src, V_dst, F_skin, params):
    """Pg: the garment on the source (S01) body (n, 3); Fg its faces; V_src / V_dst: the source and member skin vertices (same
    topology); F_skin: skin triangles (body vertices only). params: gap, scale, max_ease (metres), fold, smooth (passes), size
    (distance scale for small bodies). Returns the garment vertices for the member."""
    gap, scale, max_ease = (
        float(params.get("gap", 0.003)),
        float(params.get("scale", 0.7)),
        float(params.get("max_ease", 0.03)),
    )
    fold, passes, size = float(params.get("fold", 0.5)), int(params.get("smooth", 6)), float(params.get("size", 1.0))
    used = np.unique(F_skin)
    Ns_src, Ns_dst = vertex_normals(V_src, F_skin), vertex_normals(V_dst, F_skin)
    # 1. transfer by closest skin point
    fi, bc = closest_on_mesh(Pg, V_src, F_skin)
    tri = F_skin[fi]
    foot_s = (bc[..., None] * V_src[tri]).sum(1)
    n_s = (bc[..., None] * Ns_src[tri]).sum(1)
    n_s /= np.maximum(np.linalg.norm(n_s, axis=1, keepdims=True), 1e-9)
    d0 = ((Pg - foot_s) * n_s).sum(1)
    L = _neighbours(Fg, len(Pg))
    # low-pass of the distance field: the overall cut; the rest: folds
    dl = d0.copy()
    for _ in range(15):
        dl = 0.5 * dl + 0.5 * (L @ dl)
    hi = d0 - dl
    d_cut = np.clip(gap + scale * (dl - gap), gap, max_ease) * size
    if params.get("tight_top"):
        # an elastic waistband hugs the body: within band metres below the garment's top opening the ease is at most cap (the resident's
        # loose waist would otherwise stand off the skin and push the top out into a ridge)
        from .makehuman import boundary_verts

        band, cap = params["tight_top"]
        bv = np.nonzero(boundary_verts(Fg, len(Pg)))[0]
        ztop = np.percentile(Pg[bv, 2], 90)
        w = np.clip(1.0 - (ztop - Pg[:, 2]) / band, 0.0, 1.0)
        d_cut = (1 - w) * d_cut + w * np.minimum(d_cut, cap * size)
        hi = hi * (1 - w)  # no gathers standing off the band either
    d_new = np.maximum(d_cut + fold * size * hi, gap * size)
    foot_d = (bc[..., None] * V_dst[tri]).sum(1)
    n_d = (bc[..., None] * Ns_dst[tri]).sum(1)
    n_d /= np.maximum(np.linalg.norm(n_d, axis=1, keepdims=True), 1e-9)
    P = foot_d + d_new[:, None] * n_d
    # 2. Taubin smoothing with push-out
    Vs, Ns = V_dst[used], Ns_dst[used]
    tree = cKDTree(Vs)
    g = max(gap * size, 0.0015)
    # openings (hem, cuffs, neckline, trouser legs) are not smoothed: a uniform Laplacian pulls an open edge inwards and crinkles it,
    # and the ribbing sewn onto it would no longer cover it (a frayed band showed under the hem)
    from .makehuman import boundary_verts

    free = np.ones(len(P), bool)
    free[boundary_verts(Fg, len(P))] = False
    free = free[:, None]
    for _ in range(passes):
        P = P + 0.5 * free * (L @ P - P)
        P = P - 0.53 * free * (L @ P - P)
        P, _ = _push_out(P, Vs, Ns, tree, g)
    if params.get("chest_folds"):
        P = chest_folds(P, Fg, V_dst[used], params["chest_folds"], size)
        P, _ = _push_out(P, Vs, Ns, tree, g)
    if params.get("hang"):
        P = hang(P, Fg, V_dst[used], params["hang"])
        P, _ = _push_out(P, Vs, Ns, tree, g)
    return P


def hang(P, Fg, Vb, spec):
    """Household members: cloth hangs off the body instead of clinging to it. Around a vertical axis (the torso's, or each
    leg's), every garment vertex below spec["top"] (fraction of the body's height) is pushed out to at least the "curtain" falling
    from the cloth above it within spec["drop"] metres, narrowing by spec["taper"] per metre of fall: the top falls straight from the
    bust over the under-bust, the waist and the navel; trouser legs fall from the seat and thigh. spec["ease"] adds an even ease
    (metres) in that band. The displacement is smoothed over the garment. kind "top": the torso (sleeves left alone: a vertex is torso
    when it lies within the body's torso width at its height); kind "legs": each leg below spec["top"]."""
    kind, drop, taper = spec["kind"], float(spec["drop"]), float(spec["taper"])
    ease = float(spec.get("ease", 0.0))
    z0, z1 = Vb[:, 2].min(), Vb[:, 2].max()
    ztop = z0 + float(spec["top"]) * (z1 - z0)
    zbot = z0 + float(spec.get("bottom", 0.0)) * (z1 - z0)
    dz = 0.005
    nb = 64
    D = np.zeros_like(P)
    cand = np.nonzero((P[:, 2] < ztop) & (P[:, 2] > zbot))[0]
    groups = []
    if kind == "top":
        cx = np.zeros(len(cand))
        cy = np.zeros(len(cand))
        ok = np.zeros(len(cand), bool)
        side_w = np.ones(len(P))
        zpit = np.inf
        for zi in np.unique(np.floor(P[cand, 2] / 0.01)):
            m = np.floor(P[cand, 2] / 0.01) == zi
            sl = Vb[np.abs(Vb[:, 2] - (zi + 0.5) * 0.01) < 0.008]
            if len(sl) < 10:
                continue
            ax = np.sort(np.abs(sl[:, 0]))
            gaps = np.nonzero(np.diff(ax) > 0.02)[0]
            hw = ax[gaps[0]] if len(gaps) else ax[-1]
            core = sl[np.abs(sl[:, 0]) <= hw]
            cy[m] = 0.5 * (core[:, 1].min() + core[:, 1].max())
            if len(gaps):
                ok[m] = np.abs(P[cand[m], 0]) <= hw + 0.015  # not the inner sleeve hanging beside the torso
                side_w[cand[m]] = np.abs(P[cand[m], 0]) / max(hw, 1e-3)
            else:
                zpit = min(zpit, (zi + 0.5) * 0.01)
                # above the armpits (no gap between arm and torso): only the front and the back; the sides there are sleeve and
                # shoulder, and hanging from them pushed the waist out at the sides
                ok[m] = np.abs(P[cand[m], 0]) < 0.6 * hw
        cy[:] = np.median(
            cy[ok]
        )  # one vertical axis: per-slice centres made the curtains of different heights disagree
        # the sides fade out towards the armpit (the curtain there met the shoulder and raised lumps at the armholes)
        sw = np.clip((side_w - 0.6) / 0.4, 0, 1) * np.clip(1 - (zpit - P[:, 2]) / 0.08, 0, 1)
        side_w = 1 - sw
        groups.append((cand[ok], cx[ok], cy[ok]))
    else:
        for sgn in (1.0, -1.0):
            g = cand[np.sign(P[cand, 0]) == sgn]
            cx, cy = np.zeros(len(g)), np.zeros(len(g))
            keep = np.zeros(len(g), bool)
            for zi in np.unique(np.floor(P[g, 2] / 0.01)):
                m = np.floor(P[g, 2] / 0.01) == zi
                sl = Vb[
                    (np.abs(Vb[:, 2] - (zi + 0.5) * 0.01) < 0.008)
                    & (np.sign(Vb[:, 0]) == sgn)
                    & (np.abs(Vb[:, 0]) < 0.2)
                ]
                if len(sl) < 6:
                    continue
                cx[m], cy[m] = 0.5 * (sl[:, 0].min() + sl[:, 0].max()), 0.5 * (sl[:, 1].min() + sl[:, 1].max())
                keep[m] = True
            groups.append((g[keep], cx[keep], cy[keep]))
    for idx, cx, cy in groups:
        if len(idx) < 50:
            continue
        x, y, z = P[idx, 0] - cx, P[idx, 1] - cy, P[idx, 2]
        r = np.hypot(x, y)
        th = ((np.arctan2(x, -y) + np.pi) / (2 * np.pi) * nb).astype(int) % nb
        zb = np.floor((z - zbot) / dz).astype(int)
        nz = zb.max() + 1
        R = np.full((nb, nz), -np.inf)
        np.maximum.at(R, (th, zb), r)
        span = int(round(drop / dz))
        C = np.full((nb, nz), -np.inf)
        for j in range(nz):
            hi = min(nz, j + span + 1)
            C[:, j] = (R[:, j:hi] - taper * dz * np.arange(hi - j)[None, :]).max(1)
        C = np.maximum(C, np.roll(C, 1, 0) - 0.002)  # neighbouring directions hang together
        C = np.maximum(C, np.roll(C, -1, 0) - 0.002)
        if spec.get("hull"):  # the cloth spans hollows (between the breasts): each row's convex hull
            from scipy.spatial import ConvexHull

            ang = (np.arange(nb) + 0.5) / nb * 2 * np.pi - np.pi
            U = np.stack([np.sin(ang), np.cos(ang)], 1)
            sector = np.abs(ang) < np.radians(float(spec["hull"]))  # only the front (the sleeves lie at the sides)
            for j in range(nz):
                ok = np.isfinite(C[:, j]) & sector
                if ok.sum() < 4:
                    continue
                Q = C[ok, j][:, None] * U[ok]
                try:
                    eq = ConvexHull(Q).equations
                except Exception:
                    continue
                nu = U @ eq[:, :2].T
                t = np.where(nu > 1e-9, -eq[None, :, 2] / np.maximum(nu, 1e-9), np.inf).min(1)
                C[ok, j] = np.maximum(C[ok, j], t[ok])
        w = np.clip((ztop - z) / float(spec.get("fade", 0.05)), 0.0, 1.0)  # fades in below the top of the band
        if kind == "top":
            w = w * side_w[idx]
        tgt = np.maximum(C[th, zb], r) + ease
        if spec.get("radial_smooth"):
            # the cloth's radius itself smoothed over the garment (not its displacement): the curtain stays a floor, but points and
            # dimples of the garment underneath (the bust, the navel) are not carried into the drape
            rt = np.zeros(len(P))
            fl = np.zeros(len(P))
            ing = np.zeros(len(P), bool)
            rt[idx], fl[idx], ing[idx] = tgt, C[th, zb] + ease, True
            Lg = _neighbours(Fg, len(P))
            for _ in range(int(spec["radial_smooth"])):
                rs = Lg @ rt
                rt = np.where(ing, np.maximum(0.5 * rt + 0.5 * rs, fl), rt)
            tgt = rt[idx]
        dr = np.clip(tgt - r, -0.01, float(spec.get("max_push", 1.0))) * w
        u = np.stack([x, y], 1) / np.maximum(r, 1e-6)[:, None]
        D[idx, 0] += u[:, 0] * dr
        D[idx, 1] += u[:, 1] * dr
    L = _neighbours(Fg, len(P))
    D0 = D.copy()
    need = np.linalg.norm(D0, axis=1)
    for _ in range(int(spec.get("smooth", 12))):
        D = 0.5 * D + 0.5 * (L @ D)
        if spec.get("keep"):  # smoothing never takes the cloth back inside the curtain
            short = np.linalg.norm(D, axis=1) < need
            D[short] = D0[short]
    for _ in range(int(spec.get("relax", 0))):  # then a few free passes (no edges left from the constraint)
        D = 0.5 * D + 0.5 * (L @ D)
    P = P + D
    if spec.get("close") and kind == "top":
        P = _close_front(P, Fg, L, z0, z1, groups[0], spec["close"])
    return P


def _close_front(P, Fg, L, z0, z1, group, cs):
    """Morphological closing of the torso's radius over the bust band (cs: lo / hi fractions of the body height, rings, smooth):
    the radius is raised to the largest within `rings` neighbours, then smoothed, and the cloth only ever moves out - the cloth spans
    the chest without a point or a hollow showing through (S06's still showed the body's shape through the jersey)."""
    idx, cx, cy = group
    if len(idx) == 0:
        return P
    lo, hi = z0 + cs["lo"] * (z1 - z0), z0 + cs["hi"] * (z1 - z0)
    band = np.zeros(len(P), bool)
    band[idx] = True
    band &= (P[:, 2] > lo - 0.04) & (P[:, 2] < hi + 0.04)
    c = np.array([cx[0], cy[0]])
    xy = P[:, :2] - c
    r = np.hypot(xy[:, 0], xy[:, 1])
    rr = np.where(band, r, 0.0)
    Lb = (L != 0).tocsr() if hasattr(L, "tocsr") else L
    for _ in range(int(cs.get("rings", 6))):
        nb = Lb.multiply(rr[None, :]).max(1).toarray().ravel()
        rr = np.where(band, np.maximum(rr, nb), 0.0)
    for _ in range(int(cs.get("smooth", 10))):
        rr = np.where(band, 0.5 * rr + 0.5 * (L @ rr), 0.0)
    w = np.clip(np.minimum(P[:, 2] - (lo - 0.04), (hi + 0.04) - P[:, 2]) / 0.04, 0, 1) * band
    dr = np.maximum(rr - r, 0.0) * w + float(cs.get("ease", 0.0)) * w
    u = xy / np.maximum(r, 1e-6)[:, None]
    D = np.zeros_like(P)
    D[:, :2] = u * dr[:, None]
    for _ in range(int(cs.get("relax", 6))):
        D = 0.5 * D + 0.5 * (L @ D)
    P = P + D
    # then the surface itself smoothed over the band (Taubin, no shrinking): the curtain, the hull and the transferred folds left
    # centimetre ripples - creases and points across the chest; the cloth stands 3-6 cm off the skin there
    wb = w[:, None]
    for _ in range(int(cs.get("smooth_pos", 0))):
        P = P + 0.5 * wb * (L @ P - P)
        P = P - 0.53 * wb * (L @ P - P)
    return P


def chest_folds(P, Fg, Vbody, spec, size=1.0):
    """Soft drape folds of a knit top below the bust (the S01 garment, made for a man, has none there, and a fitted top over a bust
    hangs in a few shallow horizontal folds from it): on the front of the torso (outward normal within 65 deg of -y) between
    spec z0..z1 (fractions of the body's height), an outward ridge profile amp * sin^2 of the height with the given period, the fold
    lines bowed a little across the body and faded at both ends and towards the sides. spec: (amp m, period m, z0, z1)."""
    amp, period, z0f, z1f = spec
    zmin, zmax = float(Vbody[:, 2].min()), float(Vbody[:, 2].max())
    H = zmax - zmin
    z0, z1 = zmin + z0f * H, zmin + z1f * H
    N = vertex_normals(P, Fg)
    front = np.clip((-N[:, 1] - 0.42) / 0.4, 0.0, 1.0)
    cx = float(np.median(P[:, 0]))
    z = P[:, 2] + 0.012 * size * np.cos((P[:, 0] - cx) / (0.06 * size))  # fold lines bow a little across the body
    band = np.clip((z - z0) / (0.25 * (z1 - z0)), 0, 1) * np.clip((z1 - z) / (0.25 * (z1 - z0)), 0, 1)
    side = np.clip(1.0 - np.abs(P[:, 0] - cx) / (0.16 * size), 0.0, 1.0)
    ridge = np.sin(np.pi * (z - z0) / (period * size)) ** 2
    return P + (amp * size * ridge * band * side * front)[:, None] * N


def follow(R0, S0, S1, size=1.0, k=6):
    """A part sewn onto a tailored garment (the ribbing on the top's neckline, cuffs and hem): each vertex keeps its offset from the
    k nearest garment vertices (inverse-distance weights), scaled by size, so the seam does not open."""
    d, i = cKDTree(S0).query(R0, k)
    w = 1.0 / np.maximum(d, 1e-5) ** 2
    w /= w.sum(1, keepdims=True)
    return (w[..., None] * (S1[i] + size * (R0[:, None, :] - S0[i]))).sum(1)


def over(P, inner, skin, gap=0.003, reach=0.03):
    """An outer garment (top and ribbing) kept outside an inner one (the trousers' waist and hips): every vertex within `reach` of the
    inner garment and not at least `gap` outside it is moved out along the skin's outward normal there (the inner garment's own normals
    point up along its open waistband edge and missed it). inner: [(V, F)] (tailored); skin: (V, F) of the body.
    (Pulling the trousers in instead met the skin: the top sits only a few millimetres off the hips.)"""
    Vi = np.vstack([v for v, _ in inner])
    Vs, Fs = skin
    used = np.unique(Fs)
    Ns = vertex_normals(Vs, Fs)[used]
    ds, js = cKDTree(Vs[used]).query(P, 4)
    ws = 1.0 / np.maximum(ds, 1e-5)
    n = (Ns[js] * ws[..., None]).sum(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    d, i = cKDTree(Vi).query(P, 6)
    sd = ((P[:, None, :] - Vi[i]) * n[:, None, :]).sum(2).min(1)  # > 0: outside every nearby inner vertex
    move = (d[:, 0] < reach) & (sd < gap)
    P = P.copy()
    P[move] += (gap - sd[move])[:, None] * n[move]
    return P


def garment_vertex_key(vertices):
    """For cache keys only. Use a fixed 0.24 micrometre grid because float32 preserves Anny's thread-dependent noise near zero."""
    return np.rint(np.asarray(vertices, float) * 2**22).astype("<i4").tobytes()


def cached_tailor(name, Pg, Fg, V_src, V_dst, F_skin, params, cache_dirs, host=None, inner=None):
    """cache_dirs: (published folder, read only; folder to write). host: (source, tailored) vertices of the garment this one is sewn onto (params["follow"]): follow() instead of tailor().
    inner: [(V, F)] of the tailored garments this one is worn over (params["over"]): over() after tailoring."""
    h = hashlib.sha256(VERSION.encode())  # VERSION names the method: raise it with any change to what tailor() computes
    h.update(name.encode())
    h.update(repr(sorted(params.items())).encode())
    for a in (Pg, V_src, V_dst) + (tuple(host) if host is not None else ()) + tuple(v for v, _ in (inner or ())):
        h.update(garment_vertex_key(a))
    h.update(np.ascontiguousarray(Fg, np.int32).tobytes())
    published, cache_dir = cache_dirs
    fname = f"tailored_{h.hexdigest()[:32]}.npz"
    for path in (os.path.join(published, fname), os.path.join(cache_dir, fname)):
        if os.path.isfile(path):
            return np.load(path)["P"].astype(float)
    path = os.path.join(cache_dir, fname)
    P = (
        follow(Pg, host[0], host[1], float(params.get("size", 1.0)))
        if host is not None
        else tailor(Pg, Fg, V_src, V_dst, F_skin, params)
    )
    if inner:
        # the push spread smoothly over the garment (a bare push leaves a ridge along the trousers' waistband), then exact
        g_ = 0.003 * max(float(params.get("size", 1.0)), 0.6)
        L = _neighbours(Fg, len(P))
        for _ in range(4):
            D = over(P, inner, (V_dst, F_skin), gap=g_ * 1.5) - P
            for _ in range(25):
                D = 0.5 * D + 0.5 * (L @ D)
            P = P + 1.6 * D
        P = over(P, inner, (V_dst, F_skin), gap=g_)
    if params.get("skin_gap"):
        # a garment sewn onto another (follow) kept this far outside the skin too (a collar band following a close-cut top dipped
        # into the neck); only garments that ask for it, so no other tailored result changes
        used = np.unique(F_skin)
        P = _push_out(
            P, V_dst[used], vertex_normals(V_dst, F_skin)[used], cKDTree(V_dst[used]), float(params["skin_gap"])
        )[0]
    os.makedirs(cache_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=cache_dir, suffix=".npz")
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(fh, P=P.astype(np.float32))
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return P.astype(np.float32).astype(
        float
    )  # what the stored copy gives: a cold build and a cached one are the same mesh
