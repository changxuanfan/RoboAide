"""Nearest-surface queries for posed clothing. Only the first draw compiles the motion kernel."""

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from ..cores import render_threads
from .garments import _closest_bary, vertex_normals


@njit(cache=True)
def _safe(x):
    return x if abs(x) > 1.0e-18 else 1.0e-18


@njit(cache=True)
def _coords(d1, d2, d3, d4, d5, d6):
    """Triangle regions in the same priority order as garments._closest_bary, including ties."""
    if d1 <= 0 and d2 <= 0:
        return 1.0, 0.0, 0.0
    if d3 >= 0 and d4 <= d3:
        return 0.0, 1.0, 0.0
    if d6 >= 0 and d5 <= d6:
        return 0.0, 0.0, 1.0
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        t = d1 / _safe(d1 - d3)
        return 1 - t, t, 0.0
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        t = d2 / _safe(d2 - d6)
        return 1 - t, 0.0, t
    va = d3 * d6 - d5 * d4
    if va <= 0 and d4 >= d3 and d5 >= d6:
        t = (d4 - d3) / _safe((d4 - d3) + (d5 - d6))
        return 0.0, 1 - t, t
    den = _safe(va + vb + vc)
    v, w = vb / den, vc / den
    return 1 - v - w, v, w


@njit(nogil=True, cache=True)
def _project(P, V, F):
    """Evaluate only the occupied region per point in the moving mesh. Keep float operation order,
    including summation of each dot product, for exact agreement with the batched calculation."""
    weights = np.empty(F.shape)
    Q = np.empty(F.shape)
    sq = np.empty((len(F), F.shape[1]))
    for i in range(len(F)):
        for j in range(F.shape[1]):
            a, b, c = F[i, j]
            d1 = d2 = d3 = d4 = d5 = d6 = 0.0
            for k in range(3):
                p = P[i, k]
                ab = V[b, k] - V[a, k]
                ac = V[c, k] - V[a, k]
                d1 += ab * (p - V[a, k])
                d2 += ac * (p - V[a, k])
                d3 += ab * (p - V[b, k])
                d4 += ac * (p - V[b, k])
                d5 += ab * (p - V[c, k])
                d6 += ac * (p - V[c, k])
            x, y, z = _coords(d1, d2, d3, d4, d5, d6)
            weights[i, j, 0] = x
            weights[i, j, 1] = y
            weights[i, j, 2] = z
            ds = 0.0
            for k in range(3):
                v = x * V[a, k] + y * V[b, k] + z * V[c, k]
                Q[i, j, k] = v
                ds += (v - P[i, k]) ** 2
            sq[i, j] = ds
    return weights, Q, sq


@njit(nogil=True, cache=True)
def _pressure(points, vertices, normals, faces, weights, projected, squared):
    """Reduce candidate triangles in place without materializing the full normal and centre tensors."""
    pressure = np.zeros(len(points))
    for i in range(len(points)):
        closest = np.sqrt(squared[i].min())
        outer = 0.0
        for j in range(faces.shape[1] - 1, -1, -1):
            near = min(1.0, 1 - (np.sqrt(squared[i, j]) - closest - 0.0003) / 0.006)
            if near <= 0 and j != faces.shape[1] - 1:
                continue
            h = length = radius = 0.0
            for d in range(3):
                n = center = 0.0
                for k in range(3):
                    vertex = faces[i, j, k]
                    n += weights[i, j, k] * normals[vertex, d]
                    center += vertices[vertex, d]
                h += (points[i, d] - projected[i, j, d]) * n
                length += n * n
                radius += (points[i, d] - center / 3) ** 2
            if j == faces.shape[1] - 1:
                outer = np.sqrt(radius)
                continue
            taper = min(1.0, max(0.0, (outer - np.sqrt(radius)) / 0.003))
            height = h / max(np.sqrt(length), 1e-12)
            pressure[i] = max(pressure[i], near * taper * min(1.0, max(0.0, (0.0018 - height) / 0.002)))
    return pressure


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class _Surface:
    def __init__(self, V, F, *, compiled=True):
        self.compiled = compiled
        self.workers = render_threads(1) if compiled else 1
        self.V, self.F = V, F
        self.N = vertex_normals(V, F)
        self.tree = cKDTree(V[F].mean(1))

    def candidates(self, P):
        _, cand = self.tree.query(P, 16, workers=self.workers if len(P) >= 2048 else 1)
        F = self.F[cand]
        if self.compiled and P.dtype == self.V.dtype == np.float64:
            return F, *_project(P, self.V, F)
        # Static apron fitting can run during model construction without drawing the person.
        A, B, C = self.V[F[..., 0]], self.V[F[..., 1]], self.V[F[..., 2]]
        bc = _closest_bary(P[:, None], A, B, C)
        Q = bc[..., :1] * A + bc[..., 1:2] * B + bc[..., 2:] * C
        sq = ((Q - P[:, None]) ** 2).sum(2)
        return F, bc, Q, sq

    def nearest(self, P, *, tolerance=0.0):
        """Closest point and outward normal on the full skin, including skin hidden beneath garments."""
        F, bc, Q, sq = self.candidates(P)
        r, j = np.arange(len(P)), sq.argmin(1)
        if tolerance:
            # At a medial axis, two limbs can be equally close to one point on a fold. Resolve ties against
            # the penetrating side as sub-mm rounding of bone weights can change the nearest triangle at draw time.
            a, b = np.nonzero(sq <= (np.sqrt(sq[r, j])[:, None] + tolerance) ** 2)
            nr = (bc[a, b, :, None] * self.N[F[a, b]]).sum(1)
            inside = ((P[a] - Q[a, b]) * nr).sum(1) < 0
            score = np.full_like(sq, np.inf)
            score[a[inside], b[inside]] = sq[a[inside], b[inside]]
            j = np.where(np.isfinite(score).any(1), score.argmin(1), j)
        f, w = F[r, j], bc[r, j]
        x = Q[r, j]
        n = _unit((w[..., None] * self.N[f]).sum(1))
        d = np.sqrt(sq[r, j]) * np.sign(((P - x) * n).sum(1))
        return d, x, n, f, w

    def compress(self, X, anchor, L):
        """Under pressure the cloth rests against its own patch of skin. Blend contact over nearby triangles
        so that switching the closest limb (especially at a seated hip crease) does not flip the attachment."""
        faces, weights, Q, sq = self.candidates(X)
        pressure = _pressure(X, self.V, self.N, faces, weights, Q, sq)
        for _ in range(4):
            pressure = np.maximum(pressure, 0.5 * (pressure + L @ pressure))
        return X + pressure[:, None] * (anchor - X)

    def space(self, points, clearance):
        for _ in range(3):
            d, _, n, _, _ = self.nearest(points)
            points += np.maximum(clearance - d, 0)[:, None] * n
        return points

    def clear(self, P, L, gap=0.0016, fold=None):
        """Project points that meet the skin and spread each correction to the two neighbouring rings. Finish with
        point contact at sharp creases, where maintaining the full air gap on both sides of a fold may be impossible."""
        X = P.copy()
        active = np.arange(len(X))
        for k in range(9):
            if not len(active):
                break
            d, q, n, _, _ = self.nearest(X[active], tolerance=0.00025)
            margin = gap if k < 4 else 0.00035 if k < 7 else 0.0001
            sel = d < margin
            idx = active[sel]
            if k < 4:
                shift = np.zeros_like(X)
                shift[idx] = q[sel] + margin * n[sel] - X[idx]
                if fold is not None:
                    if k == 0:
                        pressure = np.clip((0.002 - d) / 0.009, 0, 1)
                        for _ in range(5):
                            pressure = np.maximum(pressure, 0.5 * (pressure + L @ pressure))
                    # Release excess slack accumulated at compressed bends.
                    far = d > 0.013
                    loose = active[far]
                    # In a fold shared by both legs, avoid snapping to one side or the other.
                    direction = _unit(X[loose] - q[far])
                    direction += fold[0][loose, None] * (fold[1][loose] - direction)
                    shift[loose] = -(d[far] - 0.013)[:, None] * direction
                for _ in range(2):
                    shift = 0.5 * (shift + L @ shift)
                X += shift
                if fold is not None:
                    for _ in range(4):
                        X += 0.5 * pressure[:, None] * (L @ X - X)
                    active = np.flatnonzero(shift.any(1) | (pressure > 0))
                else:
                    active = np.flatnonzero(shift.any(1))
            else:
                X[idx] = q[sel] + margin * n[sel]
                active = idx
        if len(active):
            d, q, _, _, _ = self.nearest(X[active])
            X[active[d < -0.00045]] = q[d < -0.00045]
        return X


def _body_triangles():
    from .body_model import _anny

    q = _anny().faces.numpy()
    f = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    return f[(f < 13380).all(1)]
