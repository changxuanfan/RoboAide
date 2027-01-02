"""Bend a fitted garment over the exterior of a folded body, including sharp seated hip and elbow creases.

A local normal can point out of one limb but into another. Count intersections with the closed skin to find
affected cloth. A smoothed volume over those regions gives neighbouring points a consistent release direction.
The calculation uses the current pose only and has no simulation or rendering state.
"""

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from scipy.special import ndtri

from .garment_surface import _unit


@njit(inline="always")
def _edge(i, j, ax, ay, bx, by, x, y, positive):
    """Use one arithmetic order per shared edge. A half-open test admits exactly one of two
    adjacent coplanar triangles even if the projected ray falls on their common diagonal."""
    if i < j:
        side = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
    else:
        side = (bx - ax) * (y - by) - (by - ay) * (x - bx)
    if side == 0:
        return (by > ay or (by == ay and bx < ax)) == positive
    return (side > 0) == positive


@njit(inline="always")
def _covers(i, j, k, ax, ay, bx, by, cx, cy, x, y, positive):
    return (
        _edge(i, j, ax, ay, bx, by, x, y, positive)
        and _edge(j, k, bx, by, cx, cy, x, y, positive)
        and _edge(k, i, cx, cy, ax, ay, x, y, positive)
    )


@njit(nogil=True, cache=True)
def _inside(vertices, faces, points):
    """Winding by parallel oblique rays. Bin the queries so each face touches only the relevant rays."""
    x0, y0 = points[:, 0].min(), points[:, 1].min()
    cell = max(points[:, 0].max() - x0, points[:, 1].max() - y0) / 160 + 1e-9
    heads = np.full((161, 161), -1, np.int32)
    following = np.empty(len(points), np.int32)
    for i in range(len(points)):
        ix = int((points[i, 0] - x0) / cell)
        iy = int((points[i, 1] - y0) / cell)
        following[i] = heads[ix, iy]
        heads[ix, iy] = i
    winding = np.zeros(len(points), np.int32)
    for i, j, k in faces:
        ax, ay, az = vertices[i]
        bx, by, bz = vertices[j]
        cx, cy, cz = vertices[k]
        ex, ey, fx, fy = bx - ax, by - ay, cx - ax, cy - ay
        det = ex * fy - ey * fx
        if abs(det) < 1e-16:
            continue
        lo = max(0, int((min(ax, bx, cx) - x0) / cell))
        hi = min(160, int((max(ax, bx, cx) - x0) / cell))
        bottom = max(0, int((min(ay, by, cy) - y0) / cell))
        top = min(160, int((max(ay, by, cy) - y0) / cell))
        for r in range(lo, hi + 1):
            for t in range(bottom, top + 1):
                p = heads[r, t]
                while p != -1:
                    x, y = points[p, 0] - ax, points[p, 1] - ay
                    u = (x * fy - y * fx) / det
                    v = (y * ex - x * ey) / det
                    if (
                        _covers(i, j, k, ax, ay, bx, by, cx, cy, points[p, 0], points[p, 1], det > 0)
                        and az + u * (bz - az) + v * (cz - az) > points[p, 2]
                    ):
                        winding[p] += 1 if det > 0 else -1
                    p = following[p]
    return winding != 0


def _buried(vertices, faces, points):
    # Fixed shear avoids rays on common model axes and mesh seams.
    shear = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.157392, -0.129846, 1.0]])
    return _inside(vertices @ shear, faces, points @ shear)


@njit(nogil=True, cache=True)
def _occupancy(vertices, faces, nx, ny, nz):
    """Rasterize fractional body occupancy by depositing signed crossings between successive depth slices."""
    density = np.zeros((nx, ny, nz), np.float32)
    for i, j, k in faces:
        ax, ay, az = vertices[i]
        bx, by, bz = vertices[j]
        cx, cy, cz = vertices[k]
        ex, ey, fx, fy = bx - ax, by - ay, cx - ax, cy - ay
        det = ex * fy - ey * fx
        if abs(det) < 1e-14:
            continue
        lo = max(0, int(np.ceil(min(ax, bx, cx))))
        hi = min(nx - 1, int(max(ax, bx, cx)))
        bottom = max(0, int(np.ceil(min(ay, by, cy))))
        top = min(ny - 1, int(max(ay, by, cy)))
        for r in range(lo, hi + 1):
            for t in range(bottom, top + 1):
                x, y = r - ax, t - ay
                u = (x * fy - y * fx) / det
                v = (y * ex - x * ey) / det
                if not _covers(i, j, k, ax, ay, bx, by, cx, cy, r, t, det > 0):
                    continue
                z = az + u * (bz - az) + v * (cz - az)
                if z >= nz - 1:
                    continue
                a = int(max(0.0, np.floor(z)))
                weight = max(0.0, z) - a
                sign = 1.0 if det < 0 else -1.0
                density[r, t, a] += sign * (1 - weight)
                density[r, t, a + 1] += sign * weight
    for i in range(nx):
        for j in range(ny):
            count = 0.0
            for k in range(nz):
                count += density[i, j, k]
                density[i, j, k] = min(1.0, abs(count))
    return density


def _grid(trapped, length):
    spacing, padding = max(0.002, 0.004 * length), 0.16 * length
    # Bound memory even if the assembly has separated limbs. Account for rounding at each end.
    spacing = max(spacing, (np.ptp(trapped, axis=0).max() + 2 * padding) / 254)
    low = np.floor((trapped.min(0) - padding) / spacing) * spacing
    shape = np.maximum(2, np.ceil((trapped.max(0) + padding - low) / spacing).astype(int))
    return spacing, low, shape


@njit(inline="always")
def _linear(field, x, y, z):
    # Trilinear interpolation with constant extension of the outermost samples.
    x = min(max(0.0, x), field.shape[0] - 1.0)
    y = min(max(0.0, y), field.shape[1] - 1.0)
    z = min(max(0.0, z), field.shape[2] - 1.0)
    a, b, c = int(x), int(y), int(z)
    total = 0.0
    for u in range(2):
        for v in range(2):
            for w in range(2):
                value = field[
                    min(a + u, field.shape[0] - 1), min(b + v, field.shape[1] - 1), min(c + w, field.shape[2] - 1)
                ]
                value *= (x - a) if u else 1 - (x - a)
                value *= (y - b) if v else 1 - (y - b)
                value *= (z - c) if w else 1 - (z - c)
                total += value
    return total


@njit(nogil=True, cache=True)
def _relax(cloth, ids, strength, rest, offsets, columns, weights, low, spacing, field, dx, dy, dz):
    """Preserve simultaneous sparse updates. Gather neighbours before writing any vertex."""
    updates = np.empty_like(rest)
    for step in range(121):
        for k, i in enumerate(ids):
            for d in range(3):
                mean = 0.0
                for j in range(offsets[k], offsets[k + 1]):
                    mean += weights[j] * cloth[columns[j], d]
                updates[k, d] = 0.65 * strength[k] * (mean - cloth[i, d] + rest[k, d])
        for k, i in enumerate(ids):
            for d in range(3):
                cloth[i, d] += updates[k, d]
            if step % 8 != 7:
                continue
            x = (cloth[i, 0] - low[0]) / spacing
            y = (cloth[i, 1] - low[1]) / spacing
            z = (cloth[i, 2] - low[2]) / spacing
            depth = _linear(field, x, y, z)
            gx, gy, gz = _linear(dx, x, y, z), _linear(dy, x, y, z), _linear(dz, x, y, z)
            norm = max(0.25, np.sqrt(gx * gx + gy * gy + gz * gz))
            scale = strength[k] * min(0.012, max(0.0, depth * spacing + 0.003))
            cloth[i, 0] -= (gx / norm) * scale
            cloth[i, 1] -= (gy / norm) * scale
            cloth[i, 2] -= (gz / norm) * scale


def _release(skin, faces, cloth, graph, length):
    """Relax only the region of a closed fold. Work in the pelvis frame so the grid follows the person."""
    valid = np.diff(graph.indptr) > 0
    trapped = cloth[valid & _buried(skin, faces, cloth)]
    if not len(trapped):
        return cloth
    spacing, low, shape = _grid(trapped, length)
    # Average the three sweep directions. Each grid index is the centre of its cell.
    xyz = (skin - low) / spacing
    volume = _occupancy(xyz + [0, 0, 0.5], faces, *shape)
    for axes, order in (([1, 2, 0], (2, 0, 1)), ([2, 0, 1], (1, 2, 0))):
        rotated = np.ascontiguousarray(xyz[:, axes] + [0, 0, 0.5])
        volume += _occupancy(rotated, faces, *shape[axes]).transpose(order)
    # On a flat boundary the Gaussian-smoothed occupancy is the normal CDF of signed depth.
    # Clamp at saturation and use its gradient to guide release through the mouth of a crease.
    radius = 0.005 * length / spacing
    volume /= 3
    level = gaussian_filter(volume, sigma=1.35 * radius, mode="nearest")
    field = gaussian_filter(ndtri(np.clip(level, 0.46, 0.99999)) * radius * 1.35, sigma=0.85)
    gradient = np.gradient(field)
    points = ((cloth - low) / spacing).T
    depth = map_coordinates(field, points, order=1, mode="constant", cval=-10) * spacing
    t = np.clip((depth - 0.0007) / 0.009, 0, 1)
    pressure = t * t * (3 - 2 * t) * valid
    for _ in range(64):
        pressure = np.maximum(pressure, 0.5 * (pressure + graph @ pressure))
    strength = np.minimum(1, 8 * pressure)
    i = np.flatnonzero(strength > 1e-5)
    neighbours = graph[i]
    rest = 0.01 * (cloth[i] - neighbours @ cloth)
    _relax(
        cloth,
        i,
        strength[i],
        rest,
        neighbours.indptr,
        neighbours.indices,
        neighbours.data,
        low,
        spacing,
        field,
        *gradient,
    )
    return cloth


def _waist(c, xyz, skin, cloth, length, parts):
    """Keep a ribbed waistband over the lap. A continuous suit has no lower rib to gather."""
    hip = 0.5 * (xyz["upperleg01.L"] + xyz["upperleg01.R"])
    up = _unit(xyz["spine03"] - hip)
    left = _unit(xyz["upperleg01.L"] - xyz["upperleg01.R"])
    back = _unit(np.cross(up, left))
    axes = np.array([_unit(np.cross(back, up)), back, up])
    legs = np.array([_unit(xyz["lowerleg01." + side] - xyz["upperleg01." + side]) for side in "LR"])
    bend = np.clip((legs @ up + 0.8) / 0.7, 0, 1)
    bend = bend * bend * (3 - 2 * bend)
    if not bend.any():
        return None

    rest, weights = (np.concatenate([c.parts[name][i] for name in parts]) for i in (0, 2))
    a, b = c.sewn
    rest[b], weights[b] = rest[a], weights[a]
    pelvis = 0.5 * (c.rest["upperleg01.L"] + c.rest["upperleg01.R"])
    rest = (rest - pelvis) / length
    torso = np.array([label.startswith(("root", "pelvis", "spine", "breast")) for label in c.labels])
    valid = np.diff(c.L.indptr) > 0
    end = c.split[1]
    knit = valid[:end] & (weights[:end, torso].sum(1) > 0.5)
    index = np.flatnonzero(knit & (rest[:end, 2] < 0.35))
    if not np.any(index >= c.split[0]):
        return None
    angle = _unit(rest[index, :2])
    height = rest[index, 2]
    low = height.min()
    lift = 0.5 * (bend[0] * (1 + angle[:, 0]) + bend[1] * (1 - angle[:, 0]))
    t = np.clip((0.35 - height) / 0.21, 0, 1)
    gain = t * t * (3 - 2 * t) * lift
    floor = 0.01 + 0.063 * np.clip((0.65 - angle[:, 1]) / 1.25, 0, 1)
    z = height + (1 - np.clip((height - low) / (0.35 - low), 0, 1)) * (floor - low)

    # Envelope in angle and material height. A parabola in radial distance turns the maximum
    # radius at each sample into one nearest-neighbour query on the torso and upper trousers.
    source = np.unique(c.faces)
    source = source[c.parts["skin"][2][source][:, torso].sum(1) > 0.45]
    pants = cloth[end:][(rest[end:, 2] > -0.04) & valid[end:]]
    local = (np.vstack([skin[source], pants]) - hip) @ axes.T / length
    radius = np.linalg.norm(local[:, :2], axis=1)
    bank = np.c_[0.15 * _unit(local[:, :2]), local[:, 2], np.sqrt((radius.max() - radius) * 0.05)]
    distance = cKDTree(bank).query(np.c_[0.15 * angle, z, np.zeros(len(z))])[0]
    envelope = radius.max() - distance**2 / 0.05 + 0.006 / length
    target = np.c_[angle * envelope[:, None], z] @ axes * length + hip
    cloth[index] += gain[:, None] * (target - cloth[index])
    mix = np.clip((height - low) / 0.08, 0, 1) * np.minimum(1, 3 * gain)
    for _ in range(2):
        cloth[index] += 0.45 * mix[:, None] * ((c.L @ cloth)[index] - cloth[index])
    cloth[b] = cloth[a]
    if c.apron:
        return None
    # Interpolating between the relaxed and lifted cuts loses clearance over a curved waist.
    # Restore it inside their overlap and let it vanish at either endpoint.
    top = rest[end:, 2][valid[end:]].max()
    overlap = np.clip((top - height) / 0.08, 0, 1)
    return index, overlap * gain * (1 - lift), hip, axes[:2]


def _exterior(surface, cloth, valid):
    """Find exposed samples near remaining enclosed points, then bisect to the local skin boundary."""
    skin, faces = surface.V, surface.F
    i = np.flatnonzero(valid & _buried(skin, faces, cloth))
    if not len(i):
        return
    distance = np.abs(surface.nearest(cloth[i])[0])
    keep = distance > 0.00065
    i, distance = i[keep], distance[keep]
    if not len(i):
        return
    a, b, c = (skin[faces[:, j]] for j in range(3))
    used = np.unique(faces)
    normals = np.vstack([_unit(np.cross(b - a, c - a)), surface.N[used]])
    samples = np.vstack([(a + b + c) / 3, skin[used]]) + 0.0004 * normals
    good = ~_buried(skin, faces, samples)
    samples, normals = samples[good], normals[good]
    start = cloth[i]
    d, j = cKDTree(samples).query(start, 32)
    w = np.exp(-(d - d[:, :1]) / 0.003)
    w /= w.sum(1)[:, None]
    target = np.sum(w[:, :, None] * samples[j], axis=1)
    outward = _unit(np.sum(w[:, :, None] * normals[j], axis=1))
    delta = start - target
    target += 0.5 * (delta - outward * (outward * delta).sum(1)[:, None])
    inside = _buried(skin, faces, target)
    for offset in (0.001, 0.003, 0.006):
        if not inside.any():
            break
        candidate = target + offset * outward
        accept = inside & ~_buried(skin, faces, candidate)
        target[accept] = candidate[accept]
        inside[accept] = False
    target[inside] = samples[j[inside, 0]]
    lower = start.copy()
    for _ in range(5):
        mid = 0.5 * (lower + target)
        inside = _buried(skin, faces, mid)
        lower[inside], target[~inside] = mid[inside], mid[~inside]
    # Fade sub-mm adjustments near grazing contact. A partial step can traverse another
    # nearby limb, in which case use the known exterior end point.
    t = np.clip((distance - 0.00065) / 0.00025, 0, 1)
    cloth[i] += (t * t * (3 - 2 * t))[:, None] * (target - start)
    inside = _buried(skin, faces, cloth[i])
    deep = inside & (np.abs(surface.nearest(cloth[i])[0]) > 0.0008)
    cloth[i[deep]] = target[deep]


def fit(c, shell, xyz, rotations, cloth, anchor, normal, parts):
    length = np.ptp(c.parts["pants"][0][:, 2])
    waist = _waist(c, xyz, shell.V, cloth, length, parts)
    root = list(c.kept).index(c.labels.index("root"))
    origin, rot = xyz["root"], rotations[root]
    local = _release((shell.V - origin) @ rot, shell.F, (cloth - origin) @ rot, c.L, length)
    cloth = local @ rot.T + origin
    valid = np.diff(c.L.indptr) > 0
    active = np.flatnonzero(valid)
    for _ in range(4):
        d, p, n, _, _ = shell.nearest(cloth[active])
        inside = d < -0.00005
        if not inside.any():
            break
        active = active[inside]
        cloth[active] = p[inside] + 0.0001 * n[inside]
    # Resting forearms can touch the raised waistband. Flatten the knit over the
    # forearm's own skin attachment before testing for remaining enclosed material.
    weights = np.concatenate([c.parts[name][2] for name in parts])
    bones = np.asarray(c.labels)[c.kept[weights[:, c.kept].argmax(1)]]
    sleeve = np.flatnonzero(np.char.startswith(bones, "lowerarm") & valid)
    torso = np.char.startswith(bones, "spine") | np.char.startswith(bones, "pelvis") | (bones == "root")
    torso &= valid & (np.arange(len(cloth)) < c.split[1])
    gap = cKDTree(cloth[torso]).query(cloth[sleeve])[0]
    pressure = np.clip((0.014 - gap) / 0.008, 0, 1)
    cloth[sleeve] += pressure[:, None] * (anchor[sleeve] + 0.00045 * normal[sleeve] - cloth[sleeve])
    cloth[sleeve] = shell.space(cloth[sleeve], 0.0001)
    # Fold relaxation brings both layers towards the abdomen. Restore a small allowance
    # for the outer rib, tapering to zero towards the backrest. Keep the fitted sleeves fixed.
    if waist is not None:
        index, gain, hip, axes = waist
        radial = _unit((cloth[index] - hip) @ axes.T)
        t = np.clip((0.55 - radial[:, 1]) / 0.33, 0, 1)
        cloth[index] += (0.008 * gain * t * t * (3 - 2 * t))[:, None] * (radial @ axes)
    return cloth
