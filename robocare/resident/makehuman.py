"""Fitting MakeHuman assets (clothes, hair, eyebrows, eyelashes, glasses) to the Anny body.

Anny keeps all 19158 vertices of the MakeHuman hm08 base mesh (helper vertices included), and an .mhclo file writes every garment
vertex as "a weighted sum of three base-mesh vertices + an offset", so the garment follows a change of body shape, and its skin
weights can be interpolated from those three vertices.

Coordinates: MakeHuman is Y up with the person facing +Z; Anny is Z up facing -Y.
"""

import glob
import os

import numpy as np

from robocare import paths

ROOT = os.path.join(paths.LIBRARY, "makehuman", "x")


def to_mh(v):
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)


def from_mh(v):
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)


def find(name):
    """Find an asset by folder name in all asset packs; returns the folder path."""
    hits = glob.glob(os.path.join(ROOT, "*", "*", name))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def _mhmat(path):
    out = {}
    if not path or not os.path.exists(path):
        return out
    for line in open(path, errors="ignore"):
        p = line.split()
        if len(p) >= 2 and p[0] in ("diffuseTexture", "normalmapTexture", "aomapTexture", "bumpmapTexture"):
            f = os.path.join(os.path.dirname(path), os.path.basename(p[1]))
            if os.path.exists(f):
                out[p[0][:-7].replace("map", "")] = f
        elif len(p) == 4 and p[0] == "diffuseColor":
            out["color"] = [float(x) for x in p[1:]]
    return out


def _obj(path):
    v, vt, faces, fuv = [], [], [], []
    for line in open(path, errors="ignore"):
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            vt.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            idx = [p.split("/") for p in line.split()[1:]]
            vi = [int(p[0]) - 1 for p in idx]
            ti = [int(p[1]) - 1 if len(p) > 1 and p[1] else 0 for p in idx]
            for k in range(1, len(vi) - 1):
                faces.append([vi[0], vi[k], vi[k + 1]])
                fuv.append([ti[0], ti[k], ti[k + 1]])
    vt = np.array(vt) if vt else np.zeros((1, 2))
    return np.array(v), np.array(faces), vt[np.array(fuv)]


def load(folder):
    """Read one asset. folder is a folder name or a path."""
    if not os.path.isdir(folder):
        folder = find(folder)
    path = glob.glob(os.path.join(folder, "*.mhclo"))[0]
    c = dict(name=os.path.basename(folder), scale={}, delete=np.zeros(19158, bool))
    idx, w, off = [], [], []
    mode = None
    for line in open(path, errors="ignore"):
        p = line.split()
        if not p or p[0].startswith("#"):
            continue
        if p[0] == "verts":
            mode = "verts"
        elif p[0] == "delete_verts":
            mode = "delete"
        elif p[0] in ("weights", "delete_faces"):
            mode = None
        elif mode == "verts" and (p[0].lstrip("-").isdigit()):
            if len(p) == 1:
                idx.append([int(p[0])] * 3)
                w.append([1, 0, 0])
                off.append([0, 0, 0])
            else:
                idx.append([int(x) for x in p[:3]])
                w.append([float(x) for x in p[3:6]])
                off.append([float(x) for x in p[6:9]])
        elif mode == "delete":
            i = 0
            while i < len(p):
                if i + 2 < len(p) and p[i + 1] == "-":
                    c["delete"][int(p[i]) : int(p[i + 2]) + 1] = True
                    i += 3
                else:
                    c["delete"][int(p[i])] = True
                    i += 1
        elif p[0] in ("x_scale", "y_scale", "z_scale"):
            c["scale"][p[0][0]] = (int(p[1]), int(p[2]), float(p[3]))
        elif p[0] == "obj_file":
            c["obj"] = os.path.join(folder, p[1])
        elif p[0] == "material":
            c["mat"] = _mhmat(os.path.join(folder, p[1]))
    c["idx"], c["w"], c["off"] = np.array(idx), np.array(w), np.array(off)
    _, c["faces"], c["uv"] = _obj(c["obj"])
    c.setdefault("mat", {})
    return c


def fit(c, V):
    """V: Anny's 19158 rest vertices (Anny coordinates). Returns the garment vertices (Anny coordinates)."""
    M = to_mh(V)
    s = np.ones(3)
    for k, ax in enumerate("xyz"):
        if ax in c["scale"]:
            a, b, den = c["scale"][ax]
            s[k] = abs(M[a, k] - M[b, k]) / den
    P = (M[c["idx"]] * c["w"][:, :, None]).sum(1) + c["off"] * s
    return from_mh(P)


def weights(c, W):
    """Interpolate the garment's skin weights from those of the base mesh."""
    w = np.clip(c["w"], 0, None)
    w = w / np.clip(w.sum(1, keepdims=True), 1e-9, None)
    out = sum(W[c["idx"][:, k]] * w[:, k : k + 1] for k in range(3))
    return out / np.clip(out.sum(1, keepdims=True), 1e-9, None)


# ---------------- garments built for this body ----------------
# Each vertex records the body triangle it was bound to (three vertex indices + barycentric weights) and an offset in that
# triangle's local frame: the garment follows a change of body shape. Skin weights are stored by bone name (smoothed along the
# garment at build time) and mapped by name onto this body's bone columns when loaded.
CLOTHES = os.path.join(paths.ASSETS, "resident", "clothes")


def load_built(name, folder=CLOTHES):
    z = np.load(os.path.join(folder, name + ".npz"))
    meta = __import__("json").load(open(os.path.join(folder, "clothes.json")))
    tex = meta["parts"][name]["texture"]
    mat = {
        k: os.path.join(folder, f"{tex}_{s}.png")
        for k, s in (("diffuse", "color"), ("normal", "normal"), ("rough_map", "rough"))
    }
    return dict(
        name=name,
        built=True,
        faces=z["F"].astype(int),
        uv=z["UV"].astype(float),
        Wn=z["W"].astype(float),
        bones=meta["bones"],
        vid=z["bind_vid"].astype(int),
        bc=z["bind_bc"].astype(float),
        off=z["bind_off"].astype(float),
        open=z["open"] if z["open"].any() else None,
        outer=z["outer"],
        delete=np.isin(np.arange(19158), z["hide"]) if "hide" in z else np.zeros(19158, bool),
        mat={k: v for k, v in mat.items() if os.path.exists(v)},
    )


def fit_built(c, V):
    """V: Anny's rest vertices. The bound triangle's local frame (e1 along the first edge, n the face normal, e2 = n x e1) plus the
    offset."""
    A, B, C = V[c["vid"][:, 0]], V[c["vid"][:, 1]], V[c["vid"][:, 2]]
    o = A * c["bc"][:, :1] + B * c["bc"][:, 1:2] + C * c["bc"][:, 2:]
    e1 = (B - A) / np.linalg.norm(B - A, axis=1, keepdims=True)
    n = np.cross(B - A, C - A)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    e2 = np.cross(n, e1)
    return o + e1 * c["off"][:, :1] + e2 * c["off"][:, 1:2] + n * c["off"][:, 2:]


def weights_built(c, labels):
    W = np.zeros((len(c["Wn"]), len(labels)))
    for j, b in enumerate(c["bones"]):
        W[:, labels.index(b)] += c["Wn"][:, j]
    return W / np.clip(W.sum(1, keepdims=True), 1e-9, None)


# ---------------- garment layering (appearance only) ----------------
# None of these .mhclo files has delete_verts, and the sweater and trousers have the same z_depth; stacked as they are, the whole
# body under the clothes is drawn and pokes through as soon as the skin bends, and the 11 cm of waistband above the sweater hem
# bulge out more than the sweater, showing dark grey patches even at rest.
# The usual approach (MakeHuman's delete_verts, "hide under clothing" in games), computed on the rest pose: inner faces covered by
# an outer layer and farther than margin from the outer layer's openings (hem, cuffs, neckline, trouser legs) are not drawn; inner
# parts still visible near an opening are pulled in to sit gap below the outer layer; where garment overlaps garment, the inner
# layer's skin weights are replaced by the outer layer's weights at the same place, so both layers follow the same bones and do not
# shear apart when bending forward or flexing the hips. Only the skinned (drawn) mesh changes; bones, capsules and simulation are
# untouched.
# Cache tag for the fitted layers. Use shallow rays for shoes and reject cuffs nearer the opposite skin wall.
LAYER_VERSION = "layer-v16"


def vnormals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.clip(np.linalg.norm(n, axis=1, keepdims=True), 1e-12, None)


def boundary_verts(F, nv):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    uniq, cnt = np.unique(e, axis=0, return_counts=True)
    b = np.zeros(nv, bool)
    b[uniq[cnt == 1].ravel()] = True
    return b


def raycast(O, D, V, F, tmax, chunk=192):
    """O, D: ray origins and unit directions; nearest hit (two-sided) on the triangle mesh (V, F). Returns t (inf for a miss), the
    triangle index and the barycentric coordinates (u, v)."""
    n = len(O)
    T, I = np.full(n, np.inf), -np.ones(n, int)
    U, Vb = np.zeros(n), np.zeros(n)
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    E1, E2 = B - A, C - A
    lo, hi = np.minimum(np.minimum(A, B), C), np.maximum(np.maximum(A, B), C)
    # sorted by position so each chunk has a small bounding box; triangles are culled by bounding box first
    order = np.lexsort((O[:, 0], O[:, 1], O[:, 2]))
    for s in range(0, n, chunk):
        ids = order[s : s + chunk]
        o, dd = O[ids], D[ids]
        e = np.concatenate([o, o + dd * tmax])
        sel = np.nonzero(np.all(hi >= e.min(0) - 1e-6, 1) & np.all(lo <= e.max(0) + 1e-6, 1))[0]
        if not len(sel):
            continue
        e1, e2, a = E1[sel], E2[sel], A[sel]
        p = np.cross(dd[:, None, :], e2[None])  # (r, t, 3)
        det = (e1[None] * p).sum(-1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o[:, None, :] - a[None]
        u = (tv * p).sum(-1) * inv
        q = np.cross(tv, e1[None])
        v = (dd[:, None, :] * q).sum(-1) * inv
        t = (e2[None] * q).sum(-1) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= tmax)
        t = np.where(hit, t, np.inf)
        k = t.argmin(1)
        r = np.arange(len(ids))
        T[ids], I[ids] = t[r, k], np.where(np.isfinite(t[r, k]), sel[k], -1)
        U[ids], Vb[ids] = u[r, k], v[r, k]
    return T, I, U, Vb


def _smooth(x, F, nv, iters, fixed=None):
    """Average the per-vertex quantity x (nv, ...) over mesh neighbours iters times; vertices in fixed stay."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    deg = np.bincount(e[:, 0], minlength=nv).astype(float)
    for _ in range(iters):
        acc = np.zeros_like(x)
        np.add.at(acc, e[:, 0], x[e[:, 1]])
        m = deg > 0
        y = x.copy()
        y[m] = 0.5 * x[m] + 0.5 * acc[m] / deg[m].reshape((-1,) + (1,) * (x.ndim - 1))
        if fixed is not None:
            y[fixed] = x[fixed]
        x = y
    return x


def layer_fix(
    parts,
    margin=0.035,
    margin_cloth=0.025,
    reach=0.06,
    reach_body=0.10,
    back_body=0.02,
    back_cloth=0.045,
    gap_cloth=0.006,
    gap_body=0.003,
):
    """parts: [dict(V, F, W, layer, rigid)], layer 0 is the body, larger is farther out (only parts with a layer are handled); rigid: an
    item the layers over it leave as it is (shoes). Returns for
    each part dict(keep=faces kept, dV=rest vertex displacement, Wset=(vertex indices, new weights)). Computed once on the rest pose
    (the caller caches the result)."""
    res = [dict(keep=np.ones(len(p["F"]), bool), dV=np.zeros_like(p["V"]), Wset=None) for p in parts]
    order = sorted(range(len(parts)), key=lambda i: parts[i]["layer"])
    geo = {}
    for i in order:
        p = parts[i]
        used = np.unique(p["F"])
        # built garments give their real openings (double-layer ribbing, so the mesh boundary is inside)
        b = boundary_verts(p["F"], len(p["V"])) if p.get("open") is None else np.asarray(p["open"], bool)
        bd = np.full(len(p["V"]), np.inf)
        if b.any():
            from scipy.spatial import cKDTree

            bd[used] = cKDTree(p["V"][b]).query(p["V"][used])[0]
        geo[i] = dict(N=vnormals(p["V"], p["F"]), bd=bd)
    for oi in order:  # outer layer
        O = parts[oi]
        if O["layer"] <= 0:
            continue
        for ii in order:  # every layer inside it
            I = parts[ii]
            if I["layer"] >= O["layer"]:
                continue
            # a rigid item under a garment (shoes under the trouser hem) keeps its own faces, shape and skin weights: given the hem's shin
            # weights and pulled in under it, the shoe's upper followed the shin, tore open wherever the ankle bent and showed the foot
            if I["layer"] > 0 and I.get("rigid"):
                continue
            # The outer layer says it neither hides nor pulls in the garment under it (the built sweater: the trousers already have a
            # gap at build time): only step 3, the weight swap (both layers follow the same bones)
            wonly = I["layer"] > 0 and O.get("margin_cloth") is not None and O["margin_cloth"] <= 0
            Fk = I["F"][res[ii]["keep"]]
            used = np.unique(Fk)
            n = geo[ii]["N"][used]
            P0 = I["V"][used] + res[ii]["dV"][used]
            # rays start a little inside the inner vertex so that vertices already poking through the outer layer (the waistband up to 3 cm)
            # still hit
            back = back_body if I["layer"] <= 0 else back_cloth
            # At a thin toe the usual offset can start outside the shoe, hit the opposite wall first and fold the toe
            # through the foot. Allow for shallow protrusions while keeping the ray origin close to the skin.
            if I["layer"] <= 0 and O.get("rigid"):
                back = min(back, gap_body)
            rr = reach_body if I["layer"] <= 0 else reach
            t, tri, u, v = raycast(P0 - n * back, n, O["V"], O["F"], back + rr)
            Dall = geo[ii]["N"].copy()  # outward direction of each inner vertex (pulling in goes against it)
            if I["layer"] > 0 and (tri < 0).any():
                # the waistband's inward-folded facing has normals toward the body and misses the outer layer along them: cast again
                # reversed
                k = np.nonzero(tri < 0)[0]
                t2, tri2, u2, v2 = raycast(P0[k] + n[k] * back, -n[k], O["V"], O["F"], back + rr)
                t[k], tri[k], u[k], v[k] = t2, tri2, u2, v2
                Dall[used[k[tri2 >= 0]]] *= -1
            hit = tri >= 0
            g = np.full(len(used), np.inf)
            g[hit] = t[hit] - back  # distance from inner vertex to outer layer (negative: already poking through)
            if I["layer"] <= 0 and back > gap_body:
                # A cuff hit closer to the instep than to the sole belongs to the instep.
                # The sole stays visible instead of being pulled through the foot.
                k = np.flatnonzero(g < -gap_body)
                if len(k):
                    depth = raycast(P0[k] - n[k] * 1e-6, -n[k], I["V"] + res[ii]["dV"], I["F"], 2 * back)[0]
                    hit[k[depth + 1e-6 < -2 * g[k]]] = False
            fv = O["F"][tri[hit]]
            w3 = np.stack([1 - u[hit] - v[hit], u[hit], v[hit]], 1)
            bdh = np.zeros(len(used))
            bdh[hit] = (geo[oi]["bd"][fv] * w3).sum(1)
            deep = np.zeros(len(I["V"]), bool)
            # the outer layer may set how wide a band of inner layer near its openings stays visible (the built sweater's neckline sits
            # farther from the neck and needs more)
            mo = O.get("margin") or margin
            # garment over garment: the outer layer may set this too (under the sweater hem the waistband is hidden only from 12 cm above
            # the hem)
            mc = O.get("margin_cloth") or max(margin_cloth, O.get("margin") or 0)
            deep[used[hit & (bdh >= (mo if I["layer"] <= 0 else mc))]] = True
            if I["layer"] > 0 and (~hit).any():
                # missed in both directions (the top ring of the waistband, normals up and parallel to the sweater): use the nearest outer
                # vertex; inside the outer layer and far enough from an opening counts as covered
                from scipy.spatial import cKDTree

                ou = np.unique(O["F"])
                k = np.nonzero(~hit)[0]
                dd, j = cKDTree(O["V"][ou]).query(P0[k])
                j = ou[j]
                s3 = ((P0[k] - O["V"][j]) * geo[oi]["N"][j]).sum(1)
                deep[
                    used[
                        k[
                            (dd < 0.05)
                            & (s3 < 0)
                            & (geo[oi]["bd"][j] >= (O.get("margin_cloth") or max(margin_cloth, O.get("margin") or 0)))
                        ]
                    ]
                ] = True
            # covered by two garments at once (waistband top tucked under the sweater, sweater hem over the trousers): the two openings
            # are offset and nothing can be seen from either side, so it is not drawn either. Counted by layer (several parts of one
            # layer, such as sweater body and ribbing, count once; otherwise the inside of the neckline and hem would count as covered
            # twice and not be drawn, showing a black hole)
            covl = res[ii].setdefault("covl", {})
            cm = covl.setdefault(O["layer"], np.zeros(len(I["V"]), bool))
            cm[used[hit]] = True
            cov = res[ii]["cov"] = sum(x.astype(int) for x in covl.values())
            if I["layer"] <= 0 and (tri < 0).any():
                # Only true misses qualify here. A rejected hit belongs to the opposite skin wall.
                # body: missed along the normal (the trouser crotch is much looser than the body): use the nearest outer vertex; inside the
                # outer layer counts as covered (used only for the "distance from exposed skin" hiding below)
                from scipy.spatial import cKDTree

                ou = np.unique(O["F"])
                k = np.nonzero(tri < 0)[0]
                dd, j = cKDTree(O["V"][ou]).query(P0[k])
                j = ou[j]
                s4 = ((P0[k] - O["V"][j]) * geo[oi]["N"][j]).sum(1)
                inside = res[ii].setdefault("inside", np.zeros(len(I["V"]), bool))
                inside[used[k[(dd < 0.12) & (s4 < 0)]]] = True
            deep |= cov >= 2
            # 1) faces covered and far enough from an opening are not drawn
            keep = res[ii]["keep"].copy()
            if not wonly:
                keep[np.nonzero(keep)[0][deep[Fk].all(1)]] = False
            res[ii]["keep"] = keep
            # 2) inner vertices still visible near an opening but closer than gap to the outer layer are pulled in (along the normal),
            # the displacement smoothed over the inner layer
            gap = gap_body if I["layer"] <= 0 else gap_cloth
            need = np.zeros(len(I["V"]))
            sel = hit & (g < gap)
            need[used[sel]] = np.minimum(gap - g[sel], 0.05)
            if I["layer"] > 0:
                # garment over garment: rays from inner vertices right next to an outer opening (the hem) may graze past its edge; judge
                # again by the normal of the nearest outer vertex near the opening
                from scipy.spatial import cKDTree

                ou = np.unique(O["F"])
                ob = ou[geo[oi]["bd"][ou] < margin]
                miss = ~hit
                if len(ob) and miss.any():
                    dd, j = cKDTree(O["V"][ob]).query(P0[miss])
                    j = ob[j]
                    s2 = ((P0[miss] - O["V"][j]) * geo[oi]["N"][j]).sum(1)
                    m2 = (dd < 0.025) & (s2 > -gap)
                    idx = used[np.nonzero(miss)[0][m2]]
                    need[idx] = np.maximum(need[idx], np.minimum(s2[m2] + gap, 0.03))
            if need.any() and not wonly:
                sm = _smooth(need[:, None], Fk, len(I["V"]), 6)[:, 0]
                need = np.maximum(need, sm)
                need[used[(tri >= 0) & ~hit]] = 0  # keep smoothing from restoring pressure on the opposite wall
                res[ii]["dV"] -= Dall * need[:, None]
            # 3) garment over garment: the covered band of the inner layer takes the outer layer's weights at the same place (fading
            # outward), so both layers follow the same bones
            if I["layer"] > 0 and hit.any():
                hm = np.zeros(len(I["V"]), bool)
                hm[used[hit]] = True
                Wo = np.zeros((len(I["V"]), O["W"].shape[1] + 1))
                Wo[used[hit], :-1] = (O["W"][fv] * w3[:, :, None]).sum(1)
                Wo[hm, -1] = 1.0
                # extend the outer weights a few rings past the opening (weighted mean of known points)
                Wo = _smooth(Wo, Fk, len(I["V"]), 4, fixed=hm)
                f = Wo[:, -1].copy()  # 1 where covered, fading outward to 0
                ext = f > 1e-6
                Wo = Wo[:, :-1]
                Wo[ext] /= f[ext, None]
                f = np.clip(f, 0, 1)
                Wi = I["W"] if res[ii]["Wset"] is None else res[ii]["Wset"]
                Wn = Wi * (1 - f[:, None]) + Wo * f[:, None]
                res[ii]["Wset"] = Wn / np.clip(Wn.sum(1, keepdims=True), 1e-9, None)
    # The body is hidden once more by distance from exposed skin: faces covered by any layer and farther than margin from the nearest
    # exposed skin are not drawn (where two garments meet, both openings are nearby, and judging by one garment's opening leaves a
    # ring of body that shows under the hem when sitting deep in the armchair)
    from scipy.spatial import cKDTree

    for i in order:
        if parts[i]["layer"] > 0 or "cov" not in res[i]:
            continue
        p, r = parts[i], res[i]
        F0 = p["F"]
        used = np.unique(F0)
        covered = (r["cov"] > 0) | r.get("inside", np.zeros(len(p["V"]), bool))
        exposed = used[~covered[used]]
        if not len(exposed):
            continue
        dist = np.full(len(p["V"]), np.inf)
        dist[used] = cKDTree(p["V"][exposed]).query(p["V"][used])[0]
        mb = max([margin] + [q.get("margin_exposed") or 0 for q in parts if q["layer"] > 0])
        hide = covered & (dist >= mb)
        r["keep"] &= ~hide[F0].all(1)
    return res


def smooth_crotch(V, F, W, li, ri, rings=4, iters=24):
    """Trouser crotch: vertices hanging on both thigh bones switch weights abruptly between left and right, and the crotch folds into
    a sharp ridge when the hips flex. Smooth the weights of this patch (grown by rings rings) along the mesh; outside it nothing moves.
    li, ri: the columns of the left and right thigh bones in W."""
    m = (W[:, li] > 0.02) & (W[:, ri] > 0.02)
    if not m.any():
        return W
    for _ in range(rings):
        m = m | np.isin(np.arange(len(V)), F[m[F].any(1)].ravel())
    Wn = _smooth(W.copy(), F, len(V), iters, fixed=~m)
    return Wn / np.clip(Wn.sum(1, keepdims=True), 1e-9, None)
