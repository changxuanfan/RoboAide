"""Follow bearing body surfaces as they approach a seat, floor or other object."""

import threading

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from .contact_body import geoms_of

REACH = 0.008
# NumPy falls back to per-element Python comparison for pybind enums.
# Keep the large geometry masks numeric, including on the camera thread.
_BOX = int(mujoco.mjtGeom.mjGEOM_BOX)
_PLANE = int(mujoco.mjtGeom.mjGEOM_PLANE)
_MESH = int(mujoco.mjtGeom.mjGEOM_MESH)
_DIRECTIONS = np.concatenate([np.eye(3), -np.eye(3)])


def _outward(points, sizes, kind):
    """Direction and distance from an interior point to a capsule or ellipsoid boundary, in local coordinates."""
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        points[:, 2] -= np.clip(points[:, 2], -sizes[1], sizes[1])
        length = np.linalg.norm(points, axis=1)
        return points / np.maximum(length[:, None], 1e-12), sizes[0] - length
    # Intersect the ellipsoid with the ray along the local gradient of its quadratic form.
    normal = points / sizes**2
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    a = ((normal / sizes) ** 2).sum(1)
    b = (normal * points / sizes**2).sum(1)
    c = ((points / sizes) ** 2).sum(1) - 1
    return normal, -c / np.maximum(b + np.sqrt(np.maximum(0, b * b - a * c)), 1e-12)


def _bounds_mask(centers, radii, lower, upper):
    """Test one axis at a time to keep temporaries linear in the world size."""
    inside = np.ones(len(centers), dtype=bool)
    for j in range(3):
        inside &= centers[:, j] + radii >= lower[j]
        inside &= centers[:, j] - radii <= upper[j]
    return inside


class Support:
    """Keep indices only, never a reference back to the model."""

    def __init__(self, model, prefix):
        self.lock = threading.Lock()
        self.hulls = {}
        self.mesh_clearance = {}
        self.ids = np.array(sorted(geoms_of(model, prefix)), int)
        root = model.body_rootid[model.body(prefix + "root").id]
        other = model.body_rootid[model.geom_bodyid] != root
        # The contact model can activate external blocks after construction. A model reloaded
        # from an MJB already has those flags, so use the live collision masks in both paths.
        self.other = np.flatnonzero(other)

    def gaps(self, data, external=None):
        """Continuous approach to contact. Using only active contact IDs pops when the load changes pads."""
        m, d = data.model, data
        gaps = np.full(len(self.ids), REACH)
        if not len(self.ids) or not len(self.other):
            return gaps
        # Cull distant room geometry, then test each body sphere against the remaining world bounds.
        p = d.geom_xpos[self.ids]
        r = m.geom_rbound[self.ids, None] + REACH
        typ = np.bitwise_or.reduce(m.geom_contype[self.ids])
        affinity = np.bitwise_or.reduce(m.geom_conaffinity[self.ids])
        enabled = (typ & m.geom_conaffinity) | (affinity & m.geom_contype)
        lower, upper = (p - r).min(0), (p + r).max(0)
        nearby = _bounds_mask(d.geom_xpos, m.geom_rbound, lower, upper)
        nearby |= m.geom_type == _PLANE
        nearby &= enabled != 0
        other = self.other if external is None else external
        targets = other[nearby[other]]
        box = m.geom_aabb[targets]
        rotations = d.geom_xmat[targets].reshape(-1, 3, 3)
        centers = d.geom_xpos[targets] + np.einsum("ijk,ik->ij", rotations, box[:, :3])
        half = np.einsum("ijk,ik->ij", np.abs(rotations), box[:, 3:])
        # Reject whole columns before forming the pad by target matrix. Planes
        # have no finite extent and must reach the exact distance calculation.
        planes = m.geom_type[targets] == _PLANE
        keep = ((centers + half >= lower - 1e-9) & (centers - half <= upper + 1e-9)).all(1)
        keep |= planes
        targets, centers, half = targets[keep], centers[keep], half[keep]
        overlap = np.ones((len(p), len(targets)), bool)
        for axis in range(3):
            overlap &= np.abs(p[:, axis, None] - centers[:, axis]) <= half[:, axis] + r
        overlap[:, planes[keep]] = True
        i, j = np.nonzero(overlap)
        a, b = self.ids[i], targets[j]
        possible = (m.geom_contype[a] & m.geom_conaffinity[b]) | (m.geom_contype[b] & m.geom_conaffinity[a])
        # Only the distance queries can use MuJoCo scratch space. Two cameras can share the same MjData.
        with self.lock:
            for k in np.flatnonzero(possible):
                gap = mujoco.mj_geomDistance(m, d, a[k], b[k], REACH, None)
                gaps[i[k]] = min(gaps[i[k]], gap)
        return gaps

    def obstacles(self, data):
        """Collidable solid supports near this person, including furniture near loose fabric."""
        if not len(self.ids):
            return self.ids
        m = data.model
        walls = (m.geom_type == _BOX) | (m.geom_type == _PLANE)
        walls |= m.geom_type == _MESH
        typ = np.bitwise_or.reduce(m.geom_contype[self.ids])
        affinity = np.bitwise_or.reduce(m.geom_conaffinity[self.ids])
        enabled = (typ & m.geom_conaffinity) | (affinity & m.geom_contype)
        p = data.geom_xpos[self.ids]
        r = m.geom_rbound[self.ids, None] + 0.08
        lower, upper = (p - r).min(0), (p + r).max(0)
        # Cull before gathering rotations. The sum of the local absolute
        # offsets and half extents bounds every axis after rotation, even
        # for an off-centre mesh. Boxes can be resized by a device.
        box = m.geom_aabb
        radius = np.zeros(len(box))
        rigid = m.geom_type == _BOX
        for axis in range(3):
            radius += np.abs(box[:, axis]) + np.where(rigid, m.geom_size[:, axis], box[:, 3 + axis])
        near = _bounds_mask(data.geom_xpos, radius + 1e-9, lower, upper)
        near |= m.geom_type == _PLANE
        ids = self.other[(near & walls & (enabled != 0))[self.other]]
        box = m.geom_aabb[ids]
        rotation = data.geom_xmat[ids].reshape(-1, 3, 3)
        c = data.geom_xpos[ids] + np.einsum("ijk,ik->ij", rotation, box[:, :3])
        half = np.einsum("ijk,ik->ij", np.abs(rotation), box[:, 3:])
        rigid = m.geom_type[ids] == _BOX
        half[rigid] = np.einsum("ijk,ik->ij", np.abs(rotation[rigid]), m.geom_size[ids[rigid]])
        overlap = ((c + half >= lower) & (c - half <= upper)).all(1)
        return ids[overlap | (m.geom_type[ids] == _PLANE)]

    def cache_key(self, data, gaps, obstacles):
        # A prop can press on the fabric before reaching a collision pad. Track obstacle
        # transforms independently of gaps, as well as the live size of each near pad.
        ids = self.ids[gaps < REACH]
        if len(obstacles):
            ids = np.r_[ids, obstacles]
        return (
            gaps.tobytes(),
            ids.tobytes(),
            data.geom_xpos[ids].tobytes(),
            data.geom_xmat[ids].tobytes(),
            data.model.geom_size[ids].tobytes(),
        )

    def prepare(self, names, parts, sewn):
        """Keep together vertices that share an edge even when the trim has its own draw mesh."""
        self.names = names
        self.sewn = sewn
        self.spans = {}
        offset, faces = 0, []
        for name in names:
            vertices, triangles, _ = parts[name]
            self.spans[name] = slice(offset, offset + len(vertices))
            faces.append(triangles + offset)
            offset += len(vertices)
        self.faces = np.concatenate(faces)
        from .garments import _neighbours

        self.adj = _neighbours(self.faces, offset)
        self.soft = np.ones(offset)
        for name, span in self.spans.items():
            if "shoe" in name:
                self.soft[span] = 0.0
        self.shoe_faces = self.faces[self.soft[self.faces[:, 0]] == 0]

    def thickness(self, x):
        """Leave room for the apron between the knit and the outer contact face."""
        margin = np.full(len(x), 0.0001)
        if "apron" in self.spans:
            layers = [self.spans[key] for key in self.names if key.startswith("apron")]
            apron = cKDTree(np.concatenate([x[span] for span in layers]))
            for span in layers:
                margin[(span.start + span.stop) // 2 : span.stop] += 0.0003
            for name in ("sweater", "sweater_rib", "pants"):
                span = self.spans[name]
                distance = apron.query(x[span], distance_upper_bound=0.045)[0]
                thickness = 0.004 if name == "pants" else 0.003
                margin[span] += thickness * np.clip((0.045 - distance) / 0.025, 0, 1)
        return margin

    def box_pressure(self, x, surface, center, rot, size, margin):
        """Find a separating plane per triangle. Testing only vertices can push one corner through
        a thin support to the other side, leaving most of the triangle inside the obstacle."""
        local = (x - center) @ rot
        # Reject a triangle only when all three vertices lie beyond the same slab.
        # An edge can cut a thin obstacle even when no vertex lies inside its expanded box.
        outside = np.packbits(np.column_stack((local <= -size - 0.025, local >= size + 0.025)), axis=1)[:, 0]
        faces = self.faces[np.bitwise_and.reduce(outside[self.faces], axis=1) == 0]
        if not len(faces):
            return np.empty(0, int)
        vertices = np.unique(faces)
        # Prefer the face on the wearer's side. Neighbouring triangles can take different
        # sides at a corner, but all lifts at a shared vertex must be applied together.
        _, points, n, _, _ = surface.nearest(x[vertices])
        inward = (points - 0.010 * n - center) @ rot
        anchor = inward[np.searchsorted(vertices, faces)]
        half = np.tile(size, 2)
        required = np.maximum(half + margin[faces, None] - local[faces] @ _DIRECTIONS.T, 0)
        depth = np.maximum(half - anchor @ _DIRECTIONS.T, 0)
        score = (required**2 + 2 * depth**2).sum(1)
        weights = np.exp((score.min(1)[:, None] - score) / 0.006**2)
        shift = np.zeros((len(x), 6))
        np.maximum.at(shift, faces, required * weights[:, None])
        a, b = self.sewn
        shift[a] = shift[b] = np.maximum(shift[a], shift[b])
        i = np.flatnonzero(shift.max(1) > 1e-9)
        x[i] += (shift[i] @ _DIRECTIONS) @ rot.T
        return i

    def mesh_planes(self, model, mesh):
        """Immutable compiled convex mesh. Keep plane heights per binding rather than per camera."""
        if mesh not in self.hulls:
            first = model.mesh_polyadr[mesh]
            n = model.mesh_polynum[mesh]
            normals = model.mesh_polynormal[first : first + n].copy()
            start = model.mesh_vertadr[mesh]
            corners = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
            # A representative polygon may not be the support point of the full collision hull.
            # Compute all maxima once in bounded tiles, including ties and duplicate vertices.
            heights = np.full(n, -np.inf)
            for i in range(0, n, 256):
                window = slice(i, i + 256)
                for j in range(0, len(corners), 1024):
                    z = (corners[j : j + 1024] @ normals[window].T).max(0)
                    heights[window] = np.maximum(heights[window], z)
            self.hulls.setdefault(mesh, (normals, heights))
        return self.hulls[mesh]

    def mesh_pressure(self, data, ids, x, surface):
        """Compress the air gap where the garment meets a convex support, including spring columns."""
        m = data.model
        rot = data.geom_xmat[ids].reshape(-1, 3, 3)
        box = m.geom_aabb[ids]
        center = data.geom_xpos[ids] + np.einsum("ijk,ik->ij", rot, box[:, :3])
        tri = x[self.faces]
        hi, lo = tri.max(1), tri.min(1)
        mid = 0.5 * (hi + lo)
        radius = np.linalg.norm(hi - mid, axis=1)
        reach = 0.020
        tree = cKDTree(mid)
        radii = np.linalg.norm(box[:, 3:], axis=1) + radius.max() + reach
        if hasattr(self, "mesh_clearance"):
            # A moving mesh still has an empty query if its centre moves
            # less than the unused radius from this exact fit. The radius
            # bounds every rotation. Keep only the scalar margin per mesh.
            clearance = tree.query(center)[0] - radii
            self.mesh_clearance.update(
                (int(ids[i]), (center[i].copy(), box[i, :3].copy(), clearance[i]))
                for i in np.flatnonzero(clearance > 0)
            )
        pressure = np.zeros(len(x))
        tread = np.zeros(len(x))
        for t, g in enumerate(ids):
            subset = tree.query_ball_point(center[t], radii[t])
            if not subset:
                continue
            ii = np.asarray(subset)
            local = (mid[ii] - center[t]) @ rot[t]
            candidates = self.faces[ii[(np.abs(local) < box[t, 3:] + radius[ii, None] + reach).all(1)]]
            if not len(candidates):
                continue
            mesh = m.geom_dataid[g]
            if m.mesh_polynum[mesh] < 4:
                continue
            normals, heights = self.mesh_planes(m, mesh)
            used, indices = np.unique(candidates, return_inverse=True)
            v = (x[used] - data.geom_xpos[g]) @ rot[t]
            # Test whole triangles with a bounded number of plane/point distances at once.
            width = max(1, 262144 // (len(used) + 3 * len(candidates)))
            distance = np.full(len(candidates), -np.inf)
            vertex_gap = np.full(len(used), -np.inf)
            for j in range(0, len(heights), width):
                band = slice(j, j + width)
                signed = v @ normals[band].T - heights[band]
                np.maximum(vertex_gap, signed.max(1), out=vertex_gap)
                d = signed[indices.reshape(-1, 3)].min(1).max(1)
                distance = np.maximum(distance, d)
            tread[used] = np.maximum(tread[used], -vertex_gap - 0.00125)
            # Start taking up slack within a fold width of a support. Avoid late
            # snap-through as neighbouring spring columns catch up with each other.
            np.maximum.at(pressure, candidates, np.clip((reach - distance[:, None]) / (reach - 0.006), 0, 1))
        if not pressure.any():
            return False
        for _ in range(8):
            pressure = np.maximum(pressure, 0.5 * (pressure + self.adj @ pressure))
        a, b = self.sewn
        pressure[a] = pressure[b] = np.maximum(pressure[a], pressure[b])
        # The sole gives far less than knit. Actual contact can compress a fraction of a mm.
        # Spread that displacement over the incident triangles so a rug edge cannot cut between vertices.
        tread[self.soft != 0] = 0
        shoe = tread > 0
        if shoe.any():
            reached = self.faces[shoe[self.faces].any(1)]
            np.maximum.at(tread, reached, tread[reached].max(1)[:, None])
            j = np.flatnonzero(tread > 0)
            d, _, n, _, _ = surface.nearest(x[j])
            give = np.minimum(tread[j], np.clip(d - 0.0001, 0, 0.00085))
            x[j] -= give[:, None] * n
        i = np.flatnonzero(pressure * self.soft > 1e-6)
        if not len(i):
            return shoe.any()
        d, q, n, _, _ = surface.nearest(x[i])
        t = pressure[i] * np.clip((d - 0.0001) / 0.0005, 0, 1)
        if len(self.shoe_faces) and "pants" in self.spans:
            # Let the shoe upper bear part of the load before pressing the cuff down onto the foot.
            span = self.spans["pants"]
            cuff = (i >= span.start) & (i < span.stop)
            if cuff.any():
                upper = np.vstack((x[self.soft == 0], x[self.shoe_faces].mean(1)))
                gap = cKDTree(upper).query(x[i[cuff]])[0]
                t[cuff] *= 1 - 0.35 * np.clip((0.015 - gap) / 0.010, 0, 1)
        x[i] += (q + 0.00005 * n - x[i]) * t[:, None]
        return True

    def compress(self, data, obstacles, x, surface):
        """Press cloth against the body where a table, seat or floor takes up the air gap."""
        m = data.model
        lo, hi = x.min(0), x.max(0)
        moved = np.zeros(len(x), bool)
        margin = None
        for g in obstacles:
            rot = data.geom_xmat[g].reshape(3, 3)
            center = data.geom_xpos[g]
            if m.geom_type[g] == _PLANE:
                distance = (x - center) @ rot[:, 2]
                i = np.flatnonzero(distance < 0.0001)
                x[i] += (0.0001 - distance[i, None]) * rot[:, 2]
            else:
                size = m.geom_size[g]
                half = np.abs(rot) @ size + 0.025
                if (lo > center + half).any() or (hi < center - half).any():
                    # Bound the rotated box on every axis by its half diagonal.
                    # Keep the same 25 mm pad as the rejection above. This
                    # clearance is valid only for an unchanged garment pose.
                    clearance = np.maximum(lo - center, center - hi).max() - np.linalg.norm(size) - 0.025
                    if clearance > 0:
                        self.mesh_clearance[g] = (center.copy(), None, clearance)
                    continue
                if margin is None:
                    margin = self.thickness(x)
                i = self.box_pressure(x, surface, center, rot, size, margin)
            moved[i] = True
        if moved.any():
            x[moved] = surface.space(x[moved], 0.00005)

    def active(self, gaps):
        near = gaps < REACH
        room = np.clip((gaps[near] - 0.00025) / (REACH - 0.00025), 0, 1)
        return self.ids[near], 0.0003 - 0.040 * room

    def finish(self, data, gaps, surface, rest, x, faces, *, mesh=False):
        """Preserve signed face area when pressure on a short, curved sole or cuff inverts a triangle.
        Apply the minimum linearized area correction and recheck contact after each pass."""
        if np.array_equal(x, rest):
            return
        if mesh:
            # Allow the neighbors of compressed triangles to give a little, monitoring every incident face.
            left, right = self.sewn
            free = (x != rest).any(1)
            free[left] = free[right] = free[left] | free[right]
            for _ in range(2):
                free[faces[free[faces].any(1)]] = True
            # A seam shares displacement. Lock both sides if only one lies in the two free rings.
            free[left] = free[right] = free[left] & free[right]
            faces = faces[free[faces].any(1)]
            away = rest - x
            away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 0.001)
            pressed = x.copy()
            changed = np.zeros(len(x), bool)
        a, b, c = rest[faces].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        area = (n * n).sum(1)
        n /= np.maximum(1e-20, area[:, None])
        # A collapsed triangle has no useful area derivative. Bound the update on the scale of its rest edges.
        edges = (b - a) ** 2 + (c - b) ** 2 + (a - c) ** 2
        floor = 3.0 / np.maximum(edges.sum(1), 1e-20)
        ids, margin = self.active(gaps)
        for step in range(60 if mesh else 12):
            q = x[faces]
            a, b, c = q.transpose(1, 0, 2)
            ratio = (n * np.cross(b - a, c - a)).sum(1)
            weak = (ratio < 0.35) & (area > 1e-20)
            if not weak.any():
                break
            opposite = np.roll(q[weak], -1, axis=1) - np.roll(q[weak], 1, axis=1)
            grad = np.cross(opposite, n[weak, None])
            shift = (0.35 - ratio[weak]) / np.maximum(floor[weak], (grad * grad).sum((1, 2)))
            np.add.at(x, faces[weak], 0.65 * shift[:, None, None] * grad)
            if not mesh:
                self.bearing(data, ids, margin, surface, x)
                continue
            i = np.unique(faces[weak])
            changed[i] = free[i]
            # First relax tangentially against the obstacle. Let stubborn creases release gradually.
            if step < 24:
                rise = ((x[i] - pressed[i]) * away[i]).sum(1, keepdims=True)
                x[i] -= np.maximum(rise - 0.00005, 0) * away[i]
            x[~free] = rest[~free]
            x[left] = x[right] = 0.5 * (x[left] + x[right])
            if (step + 1) % 12 == 0:
                y = surface.space(x[changed], 0.00005)
                self.bearing(data, ids, margin, surface, y)
                x[changed] = y
                changed[:] = False
                x[left] = x[right] = 0.5 * (x[left] + x[right])

    def fit(self, data, gaps, surface, clothing, obstacles=()):
        """Alternate pressure against the contact shell and the anatomical skin on the affected vertices."""
        ids, margin = self.active(gaps)
        if not len(ids) and not len(obstacles):
            return
        m = data.model
        pieces = [clothing[name] for name in self.names]
        x = np.concatenate(pieces)
        mesh = obstacles[m.geom_type[obstacles] == _MESH] if len(obstacles) else ()
        if len(obstacles):
            self.compress(data, obstacles[m.geom_type[obstacles] != _MESH], x, surface)
        self.bearing(data, ids, margin, surface, x)
        if len(mesh):
            rest = x.copy()
            if self.mesh_pressure(data, mesh, x, surface):
                self.bearing(data, ids, margin, surface, x)
                self.finish(data, gaps, surface, rest, x, self.faces, mesh=True)
                moved = np.flatnonzero((x != rest).any(1))
                if len(moved):
                    x[moved] = surface.space(x[moved], 0.00005)
                    self.bearing(data, ids, margin, surface, x)
        clothing.update(zip(self.names, np.split(x, np.cumsum([len(p) for p in pieces])[:-1])))

    def bearing(self, data, ids, margin, surface, x):
        m = data.model
        active = np.arange(len(x))
        for _ in range(18 if len(ids) else 0):
            tree = cKDTree(x[active])
            candidates = tree.query_ball_point(data.geom_xpos[ids], m.geom_rbound[ids] + 0.002)
            moved = []
            for g, offset, rows in zip(ids, margin, candidates):
                if not rows:
                    continue
                idx = active[rows]
                rotation = data.geom_xmat[g].reshape(3, 3)
                points = (x[idx] - data.geom_xpos[g]) @ rotation
                sizes = m.geom_size[g]
                kind = m.geom_type[g]
                if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                    close = ((points / (sizes + 0.0005)) ** 2).sum(1) < 1
                    if not close.any():
                        continue
                    idx, points = idx[close], points[close]
                direction, depth = _outward(points, sizes, kind)
                move = depth + offset > 1e-6
                if move.any():
                    x[idx[move]] += ((depth[move] + offset)[:, None] * direction[move]) @ rotation.T
                    moved.append(idx[move])
            if not moved:
                break
            active = np.unique(np.concatenate(moved))
            d, _, n, _, _ = surface.nearest(x[active], tolerance=0.00025)
            x[active] += np.maximum(0.0001 - d, 0)[:, None] * n
