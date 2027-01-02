"""Fit clothing to the moving skin and write world-space geometry into a camera's MuJoCo scene."""

import threading
import weakref

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .garment_surface import _body_triangles, _Surface, _unit
from .garments import _neighbours, vertex_normals

# Posed cloth. The fitted cut belongs to the rest body. In particular the hip crease bends far enough to put the
# waistband inside a thigh if the original bone weights alone are used. Carry the cut on the actual deforming surface,
# then resolve folds and contact. Only the vertices supplied to scene drawing change.
_FITTED = ("sweater", "sweater_rib", "pants")
_APRON = ("apron", "apron_strap", "apron_tie", "apron_bow")
_bound = weakref.WeakKeyDictionary()


def _outside_clothing(old, current, clearance):
    """Reuse only if every moving obstacle still misses the last garment query."""
    pose, (gaps, ids, pos, rot, sizes), others = current
    last, (g0, ids0, p0, r0, sizes0), previous = old
    if (pose, gaps, ids, sizes, others) != (last, g0, ids0, sizes0, previous):
        return False
    moved = (np.frombuffer(pos) != np.frombuffer(p0)).reshape(-1, 3).any(1)
    moved |= (np.frombuffer(rot) != np.frombuffer(r0)).reshape(-1, 9).any(1)
    for i in np.flatnonzero(moved):
        info = clearance.get(np.frombuffer(ids, dtype=int)[i])
        if info is None:
            return False
        center, offset, margin = info
        now = np.frombuffer(pos).reshape(-1, 3)[i]
        if offset is not None:
            now = now + np.frombuffer(rot).reshape(-1, 3, 3)[i] @ offset
        if not np.linalg.norm(now - center) + 1e-9 < margin:
            return False
    return True


def _same_camera_fit(old, current):
    """Ignore small settling motions on the private camera copy only.

    Compare against the last *solved* pose so sub-threshold movement accumulates.
    Require the same contact side, pads, obstacle set, sizes and other actors.
    Transforms and support gaps are float64 in the MuJoCo binding.
    """
    pose, (gaps, ids, pos, rot, sizes), others = current
    last, (g0, ids0, p0, r0, sizes0), previous = old
    if ids != ids0 or sizes != sizes0 or previous != others:
        return False

    def close(a, b, tolerance):
        return len(a) == len(b) and np.max(abs(np.frombuffer(a) - np.frombuffer(b)), initial=0) <= tolerance

    def same_gaps():
        if len(gaps) != len(g0):
            return False
        current, solved = np.frombuffer(gaps), np.frombuffer(g0)
        if not np.array_equal(current <= 0, solved <= 0):
            return False
        # Keep the one-micron threshold within a pad's position tolerance
        # of contact. Elsewhere Support.active amplifies gap changes by at
        # most 40 / 7.75, so 3.75 microns moves its margin under 20 microns.
        near = np.minimum(np.abs(current), np.abs(solved)) <= 2e-5
        return np.all(np.abs(current - solved) <= np.where(near, 1e-6, 3.75e-6))

    return close(pose, last, 5e-5) and close(pos, p0, 2e-5) and close(rot, r0, 1.5e-4) and same_gaps()


class _Clothing:
    """Rest bindings for one person. Keep arrays only, never a reference to the owning model or its data."""

    def __init__(self, human, model):
        from .garment_support import Support

        self.support = Support(model, human.prefix)
        self.prefix = human.prefix
        self.labels, self.kept = tuple(human.labels), np.asarray(human.kept)
        self.ids = np.array([model.body(human.prefix + human.labels[i]).id for i in human.kept])
        self.heads = np.asarray(human.heads)[self.kept]
        self.rest = {self.labels[i]: v for i, v in zip(self.kept, self.heads)}
        self.shoes = next((p["name"] for p in human.parts if "shoe" in p["name"]), None)
        self.parts = {
            p["name"]: (p["V"], p["F"], p["W"])
            for p in human.parts
            if p["name"] in ("skin", "socks", self.shoes, *_FITTED, *_APRON)
        }
        self.apron = all(n in self.parts for n in _APRON)
        self.names = _FITTED + (_APRON if self.apron else ())
        if self.shoes and len(self.support.ids):
            self.names += (self.shoes,)
        if "socks" in self.parts and len(self.support.ids):
            self.names += ("socks",)
        self.ready = False
        self.prepare_lock = threading.Lock()
        self.last = (None, None)
        self.body_fit = (None, None)
        self.draw = (None, None)
        self.layout = {}
        for name in self.names:
            s = model.skin(human.prefix + name).id
            a, n = int(model.skin_vertadr[s]), int(model.skin_vertnum[s])
            first, count = int(model.skin_faceadr[s]), int(model.skin_facenum[s])
            used = np.unique(self.parts[name][1])
            faces = model.skin_face[first : first + count].reshape(-1, 3).copy()
            if len(used) != n or not np.array_equal(np.searchsorted(used, self.parts[name][1]), faces):
                raise ValueError(f"Wrong garment topology for {human.prefix}{name}")
            self.layout[name] = (slice(a, a + n), used, faces)

    def prepare(self):
        """Pair vertices with rest skin triangles and transfer their normal offsets. A waistband fits under the
        sweater, the bottom rib sits over it. Folds on the sleeves and legs keep their original local variation."""
        from scipy.sparse import block_diag, csr_matrix

        self.faces = _body_triangles()
        base = _Surface(self.parts["skin"][0], self.faces)
        P = np.concatenate([self.parts[n][0] for n in _FITTED])
        self.split = np.cumsum([len(self.parts[n][0]) for n in _FITTED])[:-1]
        adj = {n: _neighbours(self.parts[n][1], len(self.parts[n][0])) for n in self.names}
        self.L = block_diag([adj[n] for n in _FITTED], format="csr")
        d, _, _, self.tri, self.bc = base.nearest(P)
        self.ease = np.clip(d, 0.002, 0.014)
        z0 = self.parts["sweater"][0][:, 2].min()
        height = self.parts["sweater"][0][:, 2].max() - z0
        u = (P[:, 2] - z0) / height
        idx = np.arange(len(P))
        rib = (idx >= self.split[0]) & (idx < self.split[1]) & (u < 0.1)
        tuck = np.clip((u + 0.18) / 0.14, 0, 1) * (idx >= self.split[1])
        hem = np.clip((0.16 - u) / 0.14, 0, 1) * (idx < self.split[0])
        self.ease += tuck * (0.0035 - self.ease) + hem * (0.0075 - self.ease)
        self.ease[rib] = 0.011 + np.clip(d[rib], 0.0, 0.02) * 0.12

        # Knit and ribbing have separate draw meshes, but share a sewn edge. Couple those
        # vertices during contact and smoothing to keep the collar, cuffs and waistband closed.
        def boundary(name):
            faces = self.parts[name][1]
            edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
            edges, counts = np.unique(edges, axis=0, return_counts=True)
            return np.unique(edges[counts == 1])

        knit = boundary("sweater")
        trim = boundary("sweater_rib") + self.split[0]
        distance, match = cKDTree(P[trim]).query(P[knit])
        # Some cuts have no waist band. Never pull an unmatched edge to a distant opening.
        a, b = knit[distance < 0.010], trim[match[distance < 0.010]]
        if len(np.unique(b)) != len(b):
            raise ValueError("Ambiguous sweater rib attachment")
        self.sewn = a, b
        self.tri[b], self.bc[b] = self.tri[a], self.bc[a]
        self.ease[b] = self.ease[a] = 0.5 * (self.ease[a] + self.ease[b])
        swap = np.arange(len(P))
        swap[a], swap[b] = b, a
        self.L = 0.5 * (self.L + self.L[swap])
        # Across the trouser saddle one side can bind to the opposite thigh (particularly on a small body).
        # Blend along the continuous fabric over this strip before fitting the contact surface.
        pants = self.parts["pants"][0]
        depth = np.ptp(pants[:, 2])
        self.saddle = ((np.abs(pants[:, 0]) < 0.055 * depth) & (pants[:, 2] > pants[:, 2].max() - 0.50 * depth)).astype(
            float
        )
        self.trousers = adj["pants"]
        for _ in range(15):
            self.saddle = 0.5 * (self.saddle + self.trousers @ self.saddle)
        hip = 0.5 * (self.rest["upperleg01.L"] + self.rest["upperleg01.R"])
        x, y, z = ((pants - hip) / depth).T
        self.crease = np.zeros(len(P))
        self.crease[self.split[-1] :] = (
            np.clip((0.08 - np.abs(x)) / 0.04, 0, 1)
            * np.clip((0.015 - z) / 0.055, 0, 1)
            * np.clip((z + 0.36) / 0.10, 0, 1)
        )
        self.arc = np.flatnonzero(self.crease)
        self.rear = np.clip((y + 0.08) / 0.10, 0, 1)[self.arc - self.split[-1]]
        self.radius = min(0.065, 0.12 * depth)
        used = np.unique(self.faces)
        self.pelvis = used[np.linalg.norm(self.parts["skin"][0][used] - hip, axis=1) < 0.38 * depth]
        hand = [i for i, b in enumerate(self.labels) if b.startswith(("wrist", "metacarpal", "finger", "thumb"))]
        self.hands = np.flatnonzero(self.parts["skin"][2][:, hand].sum(1) > 0.5)
        lower = np.array([b.startswith(("root", "pelvis", "spine", "upperleg", "lowerleg")) for b in self.labels])
        body = lower[self.parts["skin"][2].argmax(1)]
        self.lower_faces = self.faces[body[self.faces].all(1)]
        self.weight = {}
        for name, (_, _, W) in self.parts.items():
            w = W[:, self.kept].astype(float)
            w[w <= 1e-4] = 0
            w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
            self.weight[name] = csr_matrix(w)
        if self.apron:
            self.bands = {n: adj[n] for n in _APRON}
            self.outer = {
                n: self.parts[n][1][np.all(self.parts[n][1] < len(self.parts[n][0]) // 2, 1)] for n in _APRON[1:]
            }
            self.front = self.parts["apron"][1][: (len(self.parts["apron"][0]) // 62 - 1) * 60]
            self.panel = _neighbours(self.front, len(self.parts["apron"][0]) // 2)

            def influences(part, names):
                cols = [i for i, b in enumerate(self.labels) if b.startswith(names)]
                return part[2][:, cols].sum(1)

            self.torso, self.arms = {}, {}
            for n in ("skin", *_FITTED):
                used = np.unique(self.faces if n == "skin" else self.parts[n][1])
                w = influences(self.parts[n], ("upperarm", "lowerarm", "finger", "metacarpal", "wrist", "hand"))[used]
                support = influences(self.parts[n], ("root", "pelvis", "spine", "upperleg", "clavicle"))[used]
                self.torso[n] = used[(w < 0.3) & (support > 0.35)]
                self.arms[n] = used[w > 0.65]
            # The band runs around the waist, never over a bent knee. The ends of the bow lie lower.
            waist = self.parts["apron_tie"][0][:, 2].mean()
            self.band = {
                name: v[np.abs(self.parts[name][0][v, 2] - waist) < 0.085]
                for name, v in self.torso.items()
                if name in _FITTED
            }
            support = np.concatenate([self.parts[name][0][self.torso[name]] for name in _FITTED])
            self.collar = np.flatnonzero(np.linalg.norm(support - self.rest["neck01"], axis=1) < 0.18)
            bow = self.parts["apron_bow"][0].reshape(2, -1, 3).mean(0)
            self.bow = cKDTree(support).query(bow, 96)[1]
        if self.shoes:
            shoe, faces, _ = self.parts[self.shoes]
            self.cuffs = []
            for sign, side in ((1, ".L"), (-1, ".R")):
                ankle = self.rest["foot" + side]
                ids = np.flatnonzero((sign * pants[:, 0] > 0) & (pants[:, 2] < ankle[2] + 0.16))
                f = faces[np.all(sign * shoe[faces, 0] > 0, 1)]
                edges = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
                self.cuffs.append((side, ids, np.unique(f), np.unique(np.sort(edges, axis=1), axis=0), f))
        else:
            ankle = min(self.rest["foot" + side][2] for side in (".L", ".R"))
            self.hems = np.flatnonzero(pants[:, 2] < ankle + 0.04)
        self.support.prepare(self.names, self.parts, self.sewn)
        self.ready = True

    def ensure_ready(self):
        if not self.ready:
            with self.prepare_lock:
                if not self.ready:
                    self.prepare()

    def transforms(self, data):
        rotations = data.xmat[self.ids].reshape(-1, 3, 3)
        return np.c_[rotations.reshape(-1, 9), data.xpos[self.ids] - np.einsum("ijk,ik->ij", rotations, self.heads)]

    def interacting_surfaces(self, shell, others, *, padding=0.15):
        """Use only the other actor's bone transforms, so a pair never recursively dresses one another."""
        for actor, pose in others:
            actor.ensure_ready()
            t = actor.weight["skin"] @ pose
            v = np.einsum("ijk,ik->ij", t[:, :9].reshape(-1, 3, 3), actor.parts["skin"][0]) + t[:, 9:]
            if np.any(v.min(0) > shell.V.max(0) + padding) or np.any(v.max(0) < shell.V.min(0) - padding):
                continue
            yield _Surface(v, actor.faces)

    def share_gap(self, out, shell, other):
        """Allow both people to wear clothes between adjacent skin surfaces."""
        x = np.concatenate([out[n] for n in _FITTED])
        distance = other.nearest(x)[0]
        i = np.flatnonzero(distance < 0.036)
        if not len(i):
            return
        d, q, n, _, _ = shell.nearest(x[i])
        free = other.nearest(q)[0]
        # Retain a thin knit under compression. The trousers lie underneath the sweater.
        keep = np.where(i < self.split[1], 0.17, 0.05) * np.maximum(free, 0)
        clearance = np.minimum(np.minimum(keep, np.maximum(0, d)), 0.0006)
        pressure = np.clip((0.036 - distance[i]) / 0.022, 0, 1)
        x[i] += pressure[:, None] * (q + clearance[:, None] * n - x[i])
        out.update(zip(_FITTED, np.split(x, self.split)))

    def gather_panel(self, apron, own, other):
        """Shorten the free skirt where another limb passes through the span between the thighs.
        Then distribute contact through the material before both surfaces are sewn to the straps."""
        from scipy.ndimage import gaussian_filter1d, map_coordinates

        panel = apron.reshape(2, -1, 31, 3)
        grid = panel.mean(0)
        normal = _unit(panel[0] - panel[1])
        # Pressure through the sheet can be invisible from its front, so sample a second layer behind it.
        length = min(30, len(grid))
        probe = grid[:length] - 0.05 * normal[:length]
        d = other.nearest(probe.reshape(-1, 3))[0].reshape(length, -1)
        u = np.arange(len(grid))[:, None]
        v = np.arange(grid.shape[1])
        retreat = (np.clip((0.005 - d) / 0.012, 0, 1) * (u[:length] + 9)).max(0)
        # Limit the slope of the hem across the weft. Keep at least a fifth of the material span.
        retreat = np.maximum(0, np.max(retreat[:, None] - np.abs(v[:, None] - v) * 0.35, axis=0))
        retreat = np.minimum(gaussian_filter1d(retreat, 1.5), length * 0.8)
        row = u + np.maximum(1 - u / length, 0) * retreat
        coord = np.stack([row, np.broadcast_to(v, row.shape)])
        x = np.stack([map_coordinates(grid[:, :, i], coord, order=1) for i in range(3)], axis=2).reshape(-1, 3)
        pressure = np.clip((0.06 - other.nearest(x)[0]) / 0.04, 0, 1)
        if not pressure.any():
            return
        L = self.panel

        def smooth(values, passes):
            for _ in range(passes):
                values = 0.5 * (values + L @ values)
            return values

        for _ in range(8):
            pressure = np.maximum(pressure, smooth(pressure, 1))
        internal, anchor, _, _, _ = own.nearest(x)
        amount = np.minimum(1, 0.06 / np.maximum(internal, 0.001))
        target = anchor - x
        # Average the direction before projecting. Snapping to individual thighs would split a shared edge.
        delta = _unit(smooth(target, 6)) * np.linalg.norm(target, axis=1)[:, None]
        y = x + smooth(delta * (amount * pressure)[:, None], 8)
        j = np.flatnonzero(pressure)
        H = L[j]
        rest = 0.25 * (H @ x - x[j])
        # Leave room for both wearers. At the waistband the apron lies above
        # a ribbed top and trousers, each with its own modelling ease.
        for step in range(36):
            y[j] += 0.6 * pressure[j, None] * (H @ y - y[j] - rest)
            if step % 3 != 2 and step < 32:
                continue
            d = own.nearest(y[j])[0]
            e, _, m, _, _ = other.nearest(y[j])
            keep = np.clip((d + e) * 0.61, 0.0001, 0.018)
            y[j] += np.clip(keep - e, 0, 0.015)[:, None] * m
            d, _, n, _, _ = own.nearest(y[j])
            y[j] += np.maximum(np.clip((d + e) * 0.37, 0.0001, 0.015) - d, 0)[:, None] * n
        direction = _unit(smooth(_unit(vertex_normals(y, self.front)), 2))
        width = 0.00125 * (1 - 0.93 * pressure)
        half = 0.5 * (panel[0] - panel[1]).reshape(-1, 3)
        half += np.minimum(1, 10 * pressure[:, None]) * (width[:, None] * direction - half)
        apron[:] = np.concatenate([y + half, y - half])

    def _settling(self, data, old, key, matrices, gaps, obstacles, cached, others=()):
        """Carry a single wearer's last solved folds through sub-mm settling on a camera copy."""
        limit = 0.00075  # metres, measured from the last full fit
        pose, (before, ids, pos, rot, sizes), people = old
        if pose == key[0] or key[1][1] != ids or key[1][4] != sizes:
            return None
        if people or key[2]:
            if not others or not people or not key[2]:
                return None
            # Include the maximum allowed motion of this wearer when testing
            # the new neighbour pose against the last fully fitted shell.
            _, fit = self.body_fit
            if (
                not fit
                or fit[2]
                or next(self.interacting_surfaces(fit[0], others, padding=0.15 + limit), None) is not None
            ):
                return None
        previous = np.frombuffer(before)
        if not np.array_equal(gaps <= 0, previous <= 0) or np.max(abs(gaps - previous), initial=0) > 0.00025:
            return None
        # The obstacle transforms follow pad transforms in Support.cache_key.
        # Bound the surface travel including rotation. A moving mesh can be
        # ignored if its conservative clearance also covers the cloth motion.
        if len(obstacles):
            n = len(obstacles)
            translation = np.frombuffer(pos).reshape(-1, 3)[-n:] - data.geom_xpos[obstacles]
            rotation = np.frombuffer(rot).reshape(-1, 9)[-n:] - data.geom_xmat[obstacles]
            travel = np.linalg.norm(translation, axis=1) + data.model.geom_rbound[obstacles] * np.linalg.norm(
                rotation, axis=1
            )
            for i in obstacles[travel > limit]:
                margin = self.support.mesh_clearance.get(i)
                if margin is None:
                    return None
                center, offset, clearance = margin
                if offset is None:  # Box bounds were recorded before the final fit.
                    return None
                now = data.geom_xpos[i] + data.geom_xmat[i].reshape(3, 3) @ offset
                if np.linalg.norm(now - center) + 0.001 >= clearance:
                    return None
        # Apply bone deltas to the rest vertices. Keep the previous solution
        # as the anchor, so repeated small steps cannot accumulate drift.
        delta = matrices - np.frombuffer(pose).reshape(matrices.shape)
        if np.max(abs(delta)) > 0.02:
            return None
        moved = {}
        for name in ("skin", *cached):
            w = self.weight[name] @ delta
            dv = np.einsum("ijk,ik->ij", w[:, :9].reshape(-1, 3, 3), self.parts[name][0]) + w[:, 9:]
            if not np.all(np.sum(dv * dv, axis=1) <= limit**2):
                return None
            if name != "skin":
                moved[name] = cached[name] + dv
        a, b = self.sewn
        moved["sweater_rib"][b - self.split[0]] = moved["sweater"][a]
        for vertices in moved.values():
            vertices.setflags(write=False)
        return moved

    def posed(self, data):
        self.ensure_ready()
        matrices = self.transforms(data)
        others = [(actor, actor.transforms(data)) for actor in _bound[data.model].values() if actor is not self]
        # A scene can be observed by many cameras at one instant. Cache only an exact transform match
        # and keep the cached result immutable. A distinct model has its own binding even with the same prefix.
        gaps = self.support.gaps(data)
        obstacles = self.support.obstacles(data)
        constraint = self.support.cache_key(data, gaps, obstacles)
        key = matrices.tobytes(), constraint, tuple((actor.prefix, pose.tobytes()) for actor, pose in others)
        old, cached = self.last
        if key == old:
            return cached
        if old is not None:
            # Replay can also reuse an exact fit when the only motion was
            # outside the previous triangle query. Keep settling live-only.
            if _outside_clothing(old, key, self.support.mesh_clearance):
                return cached
            if getattr(self, "camera_copy", False):
                if _same_camera_fit(old, key):
                    return cached
                adjusted = self._settling(data, old, key, matrices, gaps, obstacles, cached, others)
                if adjusted is not None:
                    return adjusted
        # A moving nearby prop invalidates pressure against furniture, but
        # the body fit only depends on the actors and loaded contact pads.
        # Keep one immutable intermediate result, never views into MjData.
        fit_key = key[0], data.xpos[self.ids].tobytes(), key[2], self.support.cache_key(data, gaps, ())
        previous, fit = self.body_fit
        # A different resident moved. Reuse this person's exact solution only
        # when neither pose has a neighbour inside the fitter's interaction
        # bounds. Use the same skin test as _body_fit, including its padding.
        if (
            old is not None
            and key[:2] == old[:2]
            and previous == (fit_key[0], fit_key[1], old[2], fit_key[3])
            and not fit[2]
            and next(self.interacting_surfaces(fit[0], others), None) is None
        ):
            self.body_fit = fit_key, fit
            self.last = key, cached
            return cached
        self.support.mesh_clearance = {}
        if fit_key != previous:
            fit = self._body_fit(data, matrices, others, gaps)
            self.body_fit = fit_key, fit
        shell, xyz, nearby, initial, shoes, foot_up = fit
        out = {name: vertices.copy() for name, vertices in initial.items()}
        self.support.fit(data, gaps, shell, out, obstacles)
        if self.shoes in out:
            # Pressure changes the ankle profile. Drape the hem once more, allowing a little vertical give.
            self.support.finish(data, gaps, shell, shoes, out[self.shoes], self.parts[self.shoes][1])
            rest = out["pants"].copy()
            self.cuff_pressure(shell, out[self.shoes], out["pants"], xyz, foot_up, compressed=True)
            self.support.finish(data, gaps, shell, rest, out["pants"], self.parts["pants"][1])
        for other in nearby:
            self.share_gap(out, shell, other)
        if nearby and len(obstacles):
            # A palm pressing the front of the torso can reach the far side of a back support.
            # Recheck furniture pressure here, leaving contact against that palm to the shared fit.
            ids, margin = self.support.active(self.support.gaps(data, obstacles))
            if len(ids):
                pressed = np.concatenate([out[n] for n in _FITTED])
                self.support.bearing(data, ids, margin, shell, pressed)
                out.update(zip(_FITTED, np.split(pressed, self.split)))
        for v in out.values():
            v.setflags(write=False)
        self.last = key, out
        return out

    def _body_fit(self, data, matrices, others, gaps):
        rotations = matrices[:, :9].reshape(-1, 3, 3)
        foot_up = None
        world = {}
        for n, w in self.weight.items():
            t = w @ matrices
            world[n] = np.einsum("ijk,ik->ij", t[:, :9].reshape(-1, 3, 3), self.parts[n][0]) + t[:, 9:]
        shell = _Surface(world["skin"], self.faces)
        q = (self.bc[..., None] * shell.V[self.tri]).sum(1)
        n = _unit((self.bc[..., None] * shell.N[self.tri]).sum(1))
        P = np.concatenate([world[name] for name in _FITTED])
        a, b = self.sewn
        P[b] = P[a]
        # When facing another limb, share the available gap with that limb's own cloth.
        _, j = shell.tree.query(q + 0.022 * n)
        other = shell.F[j]
        opposite = np.sum(shell.N[other].mean(1) * n, 1) < -0.15
        distance = np.sum((shell.V[other].mean(1) - q) * n, 1)
        ease = np.where(opposite, np.clip(0.27 * distance, 0.0006, self.ease), self.ease)
        for _ in range(4):
            ease = np.minimum(self.ease, 0.5 * (ease + self.L @ ease))
        D = q + ease[:, None] * n - P
        for _ in range(4):
            D = 0.5 * (D + self.L @ D)
        X = shell.compress(P + D, q + 0.00035 * n, self.L)
        saddle = X[self.split[1] :]
        for _ in range(64):
            saddle += 0.65 * self.saddle[:, None] * (self.trousers @ saddle - saddle)
        xyz = {self.labels[i]: data.xpos[b].copy() for i, b in zip(self.kept, self.ids)}
        # Bridge the central crease over a local arc. The depth of the foremost skin point less a
        # quadratic distance penalty is a single closest-point query at half the support radius.
        hip = 0.5 * (xyz["upperleg01.L"] + xyz["upperleg01.R"])
        direction = _unit(X - hip)
        i = self.arc
        dist, _ = cKDTree(shell.V[self.pelvis]).query(X[i] + 0.5 * self.radius * direction[i])
        lift = np.maximum(0.25 * self.radius - dist**2 / self.radius + 0.003, 0)
        X[i] += direction[i] * (self.crease[i] * self.rear * lift)[:, None]
        cloth = shell.clear(X, self.L, gap=0.0008, fold=(self.crease, direction))
        from . import garment_folds

        cloth = garment_folds.fit(self, shell, xyz, rotations, cloth, q, n, _FITTED)
        out = dict(zip(_FITTED, np.split(cloth, self.split)))
        # Flatten the fabric under a resting hand, including the gaps between fingers. A point
        # may be outside the hand while the cloth triangles on either side still cut through it.
        pants = out["pants"]
        gap = cKDTree(shell.V[self.hands]).query(pants)[0]
        i = np.flatnonzero(gap < 0.022)
        if len(i):
            pressure = np.clip((0.022 - gap[i]) / 0.014, 0, 1)
            anchor = q[self.split[1] + i] + 0.00035 * n[self.split[1] + i]
            pants[i] += pressure[:, None] * (anchor - pants[i])
            pants[i] = shell.space(pants[i], 0.0001)
        if self.shoes:
            foot_up = {
                self.labels[i]: r[:, 2] for i, r in zip(self.kept, rotations) if self.labels[i].startswith("foot.")
            }
            if "socks" in self.names:
                socks = world["socks"]
                knit = socks.copy()
                self.support.bearing(data, *self.support.active(gaps), shell, knit)
                # Spread instep pressure onto the nearby soft upper. Weight vanishes at the edge of the knit.
                if not np.array_equal(knit, socks):
                    upper = world[self.shoes]
                    w = np.clip(1.0 - cdist(upper, socks, "sqeuclidean") / 0.016**2, 0, 1) ** 2
                    upper += (w @ (knit - socks)) / np.maximum(w.sum(1, keepdims=True), 1.0)
            self.cuff_pressure(shell, world[self.shoes], out["pants"], xyz, foot_up)
        else:
            # Over an unshod foot leave enough room for the panels between vertices to clear the instep.
            out["pants"][self.hems] = shell.space(out["pants"][self.hems], 0.0015)
        garment_folds._exterior(shell, cloth, np.diff(self.L.indptr) > 0)
        # The fold correction can lift a corner of a compressed trouser triangle back
        # toward a resting finger. Press down only the remaining air gap, relative to
        # the current leg surface so a distant rest attachment cannot pull across a crease.
        gap = cKDTree(shell.V[self.hands]).query(pants, distance_upper_bound=0.022)[0]
        i = np.flatnonzero(np.isfinite(gap))
        if len(i):
            leg = _Surface(shell.V, self.lower_faces)
            d, _, n, _, _ = leg.nearest(pants[i])
            pressure = np.clip((0.022 - gap[i]) / 0.014, 0, 1)
            pants[i] += (pressure * np.clip(0.001 - d, -0.00075, 0))[:, None] * n
        nearby = tuple(self.interacting_surfaces(shell, others))
        if self.apron:
            out.update(self.drape(shell, world, out, xyz, nearby))
        if self.shoes and len(self.support.ids):
            out[self.shoes] = world[self.shoes]
        if "socks" in self.names:
            out["socks"] = world["socks"]
        for vertices in out.values():
            vertices.setflags(write=False)
        return shell, xyz, nearby, out, world.get(self.shoes), foot_up

    def buffers(self, data):
        """Cache the last pose's float32 draw buffers. Readers in other cameras retain their own local reference."""
        world = self.posed(data)
        last, buffers = self.draw
        if last is not world:
            buffers = []
            for name, (span, used, faces) in self.layout.items():
                vertices = world[name][used].astype(np.float32)
                # MuJoCo accumulates unnormalised face normals in face order before normalising each vertex.
                a, b, c = (vertices[faces[:, i]] for i in range(3))
                normal = np.cross(b - a, c - a)
                total = np.zeros_like(vertices)
                np.add.at(total, faces.ravel(), np.repeat(normal, 3, axis=0))
                buffers.append((span, vertices, _unit(total)))
            self.draw = world, buffers
        return buffers

    def cuff_pressure(self, shell, shoes, pants, xyz, foot_up, compressed=False):
        """Drape the ankle fabric over each slipper. In a cylindrical chart, lift it obliquely up and out.
        A purely vertical lift exposes the missing skin under the trousers. Pure expansion runs into the toe."""
        slope = 0.8
        scale = 1 / np.sqrt(1 + slope * slope)

        def chart(X):
            v = X - ankle
            z = v @ axis
            radial = v - z[:, None] * axis
            r = np.linalg.norm(radial, axis=1)
            u = _unit(radial)
            return np.c_[0.035 * u, (slope * r - z) * scale], (r + slope * z) * scale, u

        for side, idx, vertices, edges, faces in self.cuffs:
            ankle = xyz["foot" + side]
            # The cuff spans the bend between shoe and shin. The bisector stays clear of a pointed instep.
            axis = _unit(_unit(xyz["lowerleg01" + side] - ankle) + foot_up["foot" + side])
            A = pants[idx]
            # Use the full shoe envelope. Truncating to k neighbours can drop a raised lip without warning.
            support = np.vstack([shoes[vertices], shoes[edges].mean(1), shoes[faces].mean(1)])
            pos, depth, direction = chart(A)
            src, height, _ = chart(support)
            envelope = np.concatenate(
                [(height - cdist(batch, src, "sqeuclidean") / 0.013).max(1) for batch in np.array_split(pos, 8)]
            )
            lift = np.maximum(envelope + (0.0 if compressed else 0.005) - depth, 0)
            neighbour = self.trousers[idx][:, idx]
            for _ in range(4):
                lift = np.maximum(lift, 0.5 * (lift + neighbour @ lift))
            if compressed:
                direction = 0.75 * direction + (0.25 / slope) * axis
            A += (scale * lift[:, None]) * (direction + slope * axis)
            # Leave room for the knit between skin and cuff.
            pants[idx] = shell.space(A, 0.00005 if compressed else 0.002)

    def drape(self, shell, world, clothes, xyz, nearby):
        """Sample the dressed front along the angle bisector of chest and thighs. Join the two sides across each
        transverse section so that the skirt spans the lap. Distance down the cloth is measured along the curve."""
        from scipy.interpolate import CubicSpline, RegularGridInterpolator
        from scipy.ndimage import gaussian_filter, gaussian_filter1d

        def mid(b):
            return 0.5 * (xyz[b + ".L"] + xyz[b + ".R"])

        origin = mid("upperleg01")
        up, down = _unit(xyz["neck01"] - origin), _unit(mid("lowerleg01") - origin)
        left = _unit(xyz["upperarm01.L"] - xyz["upperarm01.R"] + xyz["upperleg01.L"] - xyz["upperleg01.R"])
        front = _unit(np.cross(left, up - down))
        axis = _unit(np.cross(front, left))
        frame = np.array([left, front, axis])

        def project(groups):
            V = np.concatenate([clothes.get(n, world[n])[v] for n, v in groups.items()])
            return ((V - origin) @ frame.T).T

        # Exponential depth splats approximate the foremost surface. Bilinear weights keep the chart continuous
        # through subpixel motion, including each shoulder and the upper outline of the thighs.
        x, y, z = project(self.torso)
        step = 0.005
        xs, zs = np.arange(-0.20, 0.205, step), np.arange(-0.50, 0.55, step)
        sel = (np.abs(x) < 0.19) & (z >= zs[0]) & (z < zs[-1])
        depth = 0.003
        # Taper splats near the side boundary. A knee moving across it should not pull a whole corner
        # of the hem forward by one grid cell.
        penalty = np.maximum(np.abs(x[sel]) - 0.155, 0) ** 2 / 0.004
        values = np.exp((y[sel] - penalty) / depth)
        rz, rx = ((v[sel] - a[0]) / step for v, a in ((z, zs), (x, xs)))
        iz, ix = rz.astype(int), rx.astype(int)
        height = np.zeros((len(zs), len(xs)))
        for i in (0, 1):
            for j in (0, 1):
                w = (1 - np.abs(rz - iz - i)) * (1 - np.abs(rx - ix - j))
                np.add.at(height, (iz + i, ix + j), w * values)
        height = gaussian_filter(height, 1.5, truncate=14.0)
        height = depth * np.log(np.maximum(height, 1e-90))
        valid = np.any(height > -0.50, 1)
        # Below the last supported section the skirt hangs free. Keep the full domain so no rows can
        # collapse together if a deeply flexed hip shortens the span available on the thighs.
        rows = np.flatnonzero(valid)
        height[: rows[0]] = height[rows[0]]
        height[rows[-1] + 1 :] = height[rows[-1]]
        bridge = np.minimum(np.maximum.accumulate(height, 1), np.maximum.accumulate(height[:, ::-1], 1)[:, ::-1])
        # A transverse tension bound prevents unsupported sides from dropping vertically off the thighs.
        for _ in range(len(xs) // 2):
            bridge[:, 1:] = np.maximum(bridge[:, 1:], bridge[:, :-1] - step)
            bridge[:, :-1] = np.maximum(bridge[:, :-1], bridge[:, 1:] - step)
        smooth = gaussian_filter(bridge, (3, 3))
        for _ in range(3):
            smooth = gaussian_filter(np.maximum(smooth, bridge), (1.5, 1.5))
        # When the thighs separate, end the support above the knees and continue as a suspended panel.
        end = (mid("lowerleg01") - origin) @ axis + 0.035
        edge = np.array([np.interp(end, zs, v) for v in smooth.T])
        smooth = np.where(zs[:, None] < end, edge + 0.70 * (zs[:, None] - end), smooth)
        smooth = gaussian_filter1d(smooth, 1.5, axis=0)
        surface = RegularGridInterpolator((zs, xs), smooth, bounds_error=False, fill_value=None)
        ax, ay, az = project(self.arms)
        touch = np.abs(ay - surface((az, ax)))
        base = world["apron"][: len(world["apron"]) // 2].reshape(-1, 31, 3)
        top = (base[-1, 12:19].mean(0) - origin) @ axis
        slope = np.gradient(smooth[:, np.abs(xs) < 0.08].mean(1), zs)
        arc = np.cumsum(step * np.sqrt(1 + slope * slope))
        length = 0.61 - 0.085 * (1 - np.clip(-up @ down, 0, 1))  # gathered at the waist as the hips flex
        # If the hands bear on the lap, gather the hem clear of their contact patch.
        at = np.interp(top, zs, arc) - np.interp(az, zs, arc)
        stop = at - 0.018 + 5 * np.maximum(0, touch - 0.018) + 9 * np.maximum(0, np.abs(ax) - 0.070)
        # The front hangs freely below the waist when the thighs are vertical.
        gather = np.clip((up @ down + 0.75) / 0.50, 0, 1)
        length += gather * (np.clip(stop.min(initial=length), 0.365, length) - length)
        t = np.linspace(length, 0, len(base))
        z = np.interp(np.interp(top, zs, arc) - t, arc, zs)
        u = np.linspace(-1, 1, 31)
        half = np.interp(t, [0, 0.10, 0.20, 0.32, 0.40, 0.55, 0.61], [0.103, 0.12, 0.14, 0.137, 0.147, 0.158, 0.154])
        # Gather the edges between the forearms with linear release beyond the contact patch.
        widths = []
        for sign in (-1, 1):
            use = (sign * ax >= 0) & (sign * ax < 0.19) & (touch < 0.075)
            bound = np.abs(ax[use]) + np.maximum(0, touch[use] - 0.016) - 0.016
            limits = np.min(bound[None] + 0.75 * np.abs(az[use] - z[:, None]), axis=1, initial=0.20)
            widths.append(gaussian_filter1d(np.clip(limits, 0.068, half), 2))
        X = np.minimum(u, 0) * widths[0][:, None] + np.maximum(u, 0) * widths[1][:, None]
        Z = z[:, None] + 0.004 * np.sin(2 * np.pi * X / 0.08) * np.clip((t - length + 0.04) / 0.04, 0, 1)[:, None]
        Y = surface((Z, X))
        amp = np.interp(t, [0, 0.25, 0.3, 0.61], [0.002, 0.001, 0.002, 0.007])[:, None]
        phase = 2 * np.pi * X / 0.085 + 0.7 * np.sin(6 * Z + X * 17)
        Y += 0.009 + amp * (0.7 + 0.55 * np.sin(phase) + 0.2 * np.sin(phase * 1.75 + 11 * Z))
        panel = np.stack([X, Y, Z], 2).reshape(-1, 3) @ frame + origin
        # Release tension on the skirt over the knees, take it up near the waist.
        if gather < 1:
            knit = np.vstack((clothes["sweater"], clothes["sweater_rib"]))
            faces = np.vstack((self.parts["sweater"][1], self.parts["sweater_rib"][1] + self.split[0]))
            d, q, *_ = _Surface(knit, faces).nearest(panel)
            z = (panel - origin) @ up
            w = (1 - gather) * np.clip((0.12 - abs(X.ravel())) / 0.065, 0, 1)
            w *= np.clip((0.08 - z) / 0.07, 0, 1) * np.clip((z + 0.21) / 0.07, 0, 1)
            bias = _unit(q - panel) * (w * np.clip(abs(d) - 0.022, 0, 0.033))[:, None]
            for _ in range(6):
                bias = 0.5 * (bias + self.panel @ bias)
            panel += bias
        panel = shell.clear(panel, self.panel, 0.003)
        n = vertex_normals(panel, self.front)
        A = np.concatenate([panel + 0.00125 * n, panel - 0.00125 * n])
        result = {"apron": shell.clear(A, self.bands["apron"], 0.0005)}
        grid = panel.reshape(-1, 31, 3)
        # The strap passes over the shoulders and round the nape. Its ends follow the corners of the bib.
        neck = xyz["neck01"]
        back = _unit(np.cross(up, left))
        vertical = _unit(np.cross(left, back))
        anchors = np.array(
            [
                [0.094, -0.082, -0.045],
                [0.083, -0.046, -0.008],
                [0.077, -0.006, 0.010],
                [0.061, 0.038, 0.019],
                [0.031, 0.058, 0.018],
                [0.0, 0.064, 0.016],
            ]
        )
        offset = np.array(
            [
                [0.011, 0, 0],
                [0.011, 0, 0],
                [0.010, 0.003, -0.004],
                [0.007, 0.006, -0.006],
                [0.003, 0.005, -0.009],
                [0, 0.003, -0.010],
            ]
        )
        edges = []
        for sign, j in ((-1, 3), (1, 0)):
            path = anchors + sign * offset
            path = np.vstack([path, path[-2::-1] * [-1, 1, 1]]) @ np.array([left, back, vertical]) + neck
            path = np.vstack([grid[-1, -1 - j], path, grid[-1, j]])
            edges.append(
                CubicSpline(np.linspace(0, 1, len(path)), path)(np.linspace(0, 1, len(world["apron_strap"]) // 4))
            )
        bands = {name: P.reshape(2, -1, 3).mean(0) for name, P in world.items() if name in self.outer}
        bands["apron_strap"] = np.stack(edges, axis=1).reshape(-1, 3)
        tie = bands["apron_tie"].reshape(-1, 2, 3)
        # Interpolate the attachment along the cloth so gathering the skirt cannot jump a row.
        row = np.interp(0.28, t[::-1], np.arange(len(t))[::-1])
        lower = int(row)
        waist = grid[lower] + (row - lower) * (grid[lower + 1] - grid[lower])
        s = np.linspace(0, 1, len(tie))
        for idx, w in ((0, s), (-1, 1 - s)):
            shift = waist[idx] - tie[idx].mean(0)
            tie += np.clip(1 - w / 0.20, 0, 1)[:, None, None] ** 2 * shift

        def cylinder(points):
            v = points - origin
            z = v @ up
            radial = v - z[:, None] * up
            u = _unit(radial)
            return np.c_[0.13 * u, z], np.linalg.norm(radial, axis=1), u

        # Drape the outer belt on the dressed waist, keeping the width of the strip intact. A bare-skin
        # clearance check alone lets the sweater obscure entire segments of the belt.
        support = np.concatenate([clothes[n][v] for n, v in self.band.items()])
        src, height, _ = cylinder(support)
        pos, radius, direction = cylinder(bands["apron_tie"])
        top = (height - cdist(pos, src, "sqeuclidean") / 0.028).max(1)
        extra = np.maximum(top + 0.004 - radius, 0).reshape(-1, 2).max(1)
        bands["apron_tie"] += direction * np.repeat(extra, 2)[:, None]
        # Settle the rear strap on the nape. Both edges lift together over the dressed collar.
        support = np.concatenate([clothes[n][self.torso[n]] for n in _FITTED])
        axes = np.array([left, back, vertical])
        anchor = (bands["apron_strap"] - neck) @ axes.T
        anchor[:, 2] -= 0.018 * np.clip((anchor[:, 1] + 0.010) / 0.060, 0, 1)
        anchor[:, 1] -= 0.009 * np.clip((anchor[:, 1] - 0.020) / 0.035, 0, 1)
        shoulder = np.clip((anchor[:, 1] + 0.080) / 0.055, 0, 1) * np.clip((0.055 - anchor[:, 1]) / 0.028, 0, 1)
        anchor[:, 0] *= 1 - 0.16 * shoulder
        strap = anchor @ axes + neck
        direction = (
            _unit(np.c_[0.55 * anchor[:, 0], np.maximum(0.8 * anchor[:, 1], 0), np.full(len(anchor), 0.052)]) @ axes
        )
        delta = support[self.collar][None] - strap[:, None]
        height = (delta * direction[:, None]).sum(2)
        across = (delta * delta).sum(2) - height**2
        lift = np.maximum(0, (height - across / 0.025).max(1) + 0.007).reshape(-1, 2).max(1)
        bands["apron_strap"] = strap + direction * np.repeat(lift, 2)[:, None]
        bow = bands["apron_bow"]
        _, _, direction = cylinder(bow)
        delta = support[self.bow] - bow[:, None]
        height = (delta * direction[:, None]).sum(2)
        across = (delta * delta).sum(2) - height**2
        top = (height - across / 0.028).max(1)
        bow += direction * np.maximum(top + 0.004, 0)[:, None]
        for name, P in bands.items():
            offset = 0.0006 * vertex_normals(P, self.outer[name])
            result[name] = shell.clear(np.vstack([P + offset, P - offset]), self.bands[name], 0.007)
        for other in nearby:
            self.gather_panel(result["apron"], shell, other)
        # Pressure can separate a strip from its seam. Join both layers of the shoulder straps and
        # waistband to the final panel, releasing the correction gradually along the first few stitches.
        bib = result["apron"].reshape(2, -1, 31, 3)
        strip = result["apron_strap"].reshape(2, -1, 2, 3)
        belt = result["apron_tie"].reshape(2, -1, 2, 3)
        rows = np.interp([0.290, 0.270], t[::-1], np.arange(len(t))[::-1])
        i = rows.astype(int)
        ends = bib[:, i] + (rows - i)[None, :, None, None] * (bib[:, i + 1] - bib[:, i])
        for span, corner, side in ((1, [-4, -1], 0), (-1, [3, 0], -1)):
            for band, target in ((strip, bib[:, -1, corner]), (belt, ends[:, :, side])):
                edge = band[:, ::span]
                shift = target - edge[:, 0]
                edge[:, 1] += 0.5 * shift
                edge[:, 2] += 0.15 * shift
                edge[:, 0] = target
        return result


def bind(human, model):
    """Register the drawn clothing of this person against this model only. Also usable after loading a compiled model."""
    if not model.nskin:
        return
    names = {p["name"] for p in human.parts}
    compiled = {model.skin(i).name for i in range(model.nskin)}
    if all(n in names for n in ("skin", *_FITTED)) and all(
        human.prefix + n in compiled for n in names.intersection(_FITTED + _APRON)
    ):
        _bound.setdefault(model, {})[human.prefix] = _Clothing(human, model)


def posed_garments(human):
    """World-space vertices by garment name at the current pose, including vertices omitted from the draw mesh."""
    clothing = _bound.get(human.model, {}).get(human.prefix)
    return {} if clothing is None else {n: v.copy() for n, v in clothing.posed(human.data).items()}


def bind_camera_copy(model, camera_model):
    """Share rest bindings but keep the camera's pose caches private."""
    import copy

    if model in _bound:
        copies = {}
        for prefix, cloth in _bound[model].items():
            clone = copy.copy(cloth)
            clone.camera_copy = True
            clone.support = copy.copy(cloth.support)
            clone.support.hulls = {}
            clone.support.mesh_clearance = {}
            clone.support.lock = threading.Lock()
            clone.prepare_lock = threading.Lock()
            clone.last = clone.draw = clone.body_fit = (None, None)
            copies[prefix] = clone
        _bound[camera_model] = copies


def update_skin_scene(model, data, scene):
    """Apply the prepared world geometry to a camera. Nothing is written to the model or its simulation data."""
    bindings = _bound.get(model)
    if not bindings:
        return
    # Solve all residents before writing anything, so a failed fit leaves the original scene intact.
    meshes = [mesh for clothing in bindings.values() for mesh in clothing.buffers(data)]
    points = scene.skinvert.reshape(-1, 3)
    normals = scene.skinnormal.reshape(-1, 3)
    for span, vertices, normal in meshes:
        points[span] = vertices
        normals[span] = normal
