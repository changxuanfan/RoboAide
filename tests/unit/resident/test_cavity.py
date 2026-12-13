"""contact_body._cavity (rays cast in batches of neighbouring vertices, each batch against the triangles near its ray segments) gives
the same vertices as casting every ray against every triangle (the first version, kept below). Synthetic heads: a UV sphere with
pits pressed in (mouth, nostrils, ear canals), turned, scaled and moved; with sel the whole sphere, the pits' rims, and a random
part. The real residents' heads of every scene are compared the same way when the change is made (all equal).
Run: .venv/bin/python tests/unit/resident/test_cavity.py
"""
import numpy as np

from roboaide.resident.contact_body import _cavity
from tests.helpers import Check


def reference(V, F, N, sel, reach=0.06):
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    lo, hi = V[sel].min(0) - reach, V[sel].max(0) + reach
    near = ((np.minimum(np.minimum(A, B), C) <= hi) & (np.maximum(np.maximum(A, B), C) >= lo)).all(1)
    A, B, C = A[near], B[near], C[near]
    e1, e2 = B - A, C - A
    hit = np.zeros(len(sel), bool)
    for k0 in range(0, len(sel), 256):
        idx = sel[k0:k0 + 256]
        o = V[idx][:, None, :] + N[idx][:, None, :] * 1e-4
        d = np.broadcast_to(N[idx][:, None, :], (len(idx), len(A), 3))
        p = np.cross(d, e2[None])
        det = np.einsum("ijk,jk->ij", p, e1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - A[None]
        u = np.einsum("ijk,ijk->ij", tv, p) * inv
        q = np.cross(tv, e1[None])
        v = np.einsum("ijk,ijk->ij", d, q) * inv
        t = np.einsum("jk,ijk->ij", e2, q) * inv
        h = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-3) & (t < reach)
        hit[k0:k0 + 256] = h.any(1)
    return sel[hit]


def head(nu=90, nv=60, r=0.1, pits=((0.0, -0.4, 0.04), (0.5, -0.15, 0.03), (-0.5, -0.15, 0.03), (1.57, 0.0, 0.04), (-1.57, 0.0, 0.04))):
    """A sphere of radius r with narrow pits (azimuth, elevation, depth): vertices, triangles, vertex normals."""
    az, el = np.meshgrid(np.linspace(-np.pi, np.pi, nu, endpoint=False), np.linspace(-1.5, 1.5, nv))
    rad = np.full(az.shape, r)
    for a, e, depth in pits:
        ang = np.arccos(np.clip(np.cos(el) * np.cos(e) * np.cos(az - a) + np.sin(el) * np.sin(e), -1, 1))
        rad -= depth * np.exp(-(ang / 0.15) ** 2)
    V = np.stack([rad * np.cos(el) * np.cos(az), rad * np.cos(el) * np.sin(az), rad * np.sin(el)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nv - 1), np.arange(nu), indexing="ij")
    a, b, c, d = i * nu + j, i * nu + (j + 1) % nu, (i + 1) * nu + j, (i + 1) * nu + (j + 1) % nu
    F = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])
    N = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return V, F, N


c = Check("_cavity: batches near their rays = every ray against every triangle")
rng = np.random.default_rng(0)
V0, F, N0 = head()
n = bad = found = 0
for trial in range(6):
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    s = rng.uniform(0.8, 1.3)
    V, N = (V0 @ Q.T) * s + rng.normal(size=3), N0 @ Q.T
    for sel in (np.arange(len(V)), np.sort(rng.choice(len(V), 700, replace=False)), np.arange(0, len(V), 7)):
        a, b = reference(V, F, N, sel), _cavity(V, F, N, sel)
        n += 1
        bad += not (np.array_equal(a, b) and a.dtype == b.dtype)
        found += len(a)
c.ok(f"{n} heads and selections: the same vertices", bad == 0, bad)
c.ok("the pits are found (the comparison is not between two empty answers)", found >= n, found)
c.done()
