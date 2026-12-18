"""The resident in a benchmark episode: a passive, fully physical body.

In an episode the resident does not act and does not speak. He is placed in one of the five openings (lying, semi, edge, armchair, wheelchair) and from then on is held only by passive
joint tone, joint limits and contact (roboaide.resident.body.Body: 70 kg, single-axis joints, tissue contact). The framework
reads his state (where the shoulders, head and pelvis are, how far he has been moved) and the contact forces on him; nothing here
writes his pose.

    benchmark/s01/adapter.py make(state, ...)              builds the room with him in it and returns (model, data, Resident,
                                                            scene) (the scene's code: the engine does not know the room)
    Resident.after_physics()                                call after every physics step (joint-limit rebound, force record)
                                                            (nothing is called before the step: he does not act)
    Resident.state()                                        posture name, shoulders, arm length, pelvis, head, displacement
    Resident.proximity()                                    nearest distance from the robot's geoms to his body
"""
import math

import mujoco
import numba
import numpy as np

from roboaide.physics import contacts

REACH_BONES = ("upperarm01", "lowerarm01", "wrist")
SUPPORT = {"lying": "bed_Base", "semi": "bed_Base", "edge": "bed_Base", "armchair": "armchair_chair", "wheelchair": "wheelchair_frame_r"}
# trunk elevation (pelvis to upper spine) that separates "lying" from "semi" in bed: midway between the two published openings
# (20.9 deg lying, 51.0 deg semi-reclined at 45 deg backrest, measured)
SEMI_BOUNDARY_DEG = 36.0
FLOOR_Z_M = 0.30              # pelvis lower than this above the floor ...
FLOOR_DROP_M = 0.15           # ... and this much below where it started: he is on the floor
FAR_M = 1.0            # beyond this the nearest distance is only a lower bound (bounding spheres); nothing reads it closer than that


_SLACK = 1e-9          # m: allowance for rounding in the body-sphere bounds (only widens the set of pairs whose bound is computed)


def _groups(ids):
    """Positions of an id array grouped by id: perm (positions sorted by id, stable), start and count of each group in perm."""
    perm = np.argsort(ids, kind="stable")
    _, start, count = np.unique(ids[perm], return_index=True, return_counts=True)
    return dict(perm=perm, start=start, count=count)


def _spheres(x, r, G):
    """A sphere around each group's geoms: centre of the box around their centres, radius reaching every geom's bounding sphere."""
    xs = x[G["perm"]]
    c = 0.5 * (np.minimum.reduceat(xs, G["start"], axis=0) + np.maximum.reduceat(xs, G["start"], axis=0))
    reach = np.linalg.norm(xs - np.repeat(c, G["count"], axis=0), axis=1) + r[G["perm"]]
    return c, np.maximum.reduceat(reach, G["start"])


@numba.njit(cache=False)                # compiled once per process; nothing is written to disk
def _pair_bounds(xr, xg, rr, rg, I, J, boff, blocks, below):
    """Bound of each geom pair of the given body pairs (blocks of I, J), kept when under `below`: (bounds, positions in the robot geoms,
    positions in his). The arithmetic of the full matrix in _nearest_reference: the norm sums the squares in order (x, y, z), then each
    radius is subtracted in turn."""
    n = 0
    for b in blocks:
        n += boff[b + 1] - boff[b]
    lb, ci, cj = np.empty(n), np.empty(n, np.int64), np.empty(n, np.int64)
    k = 0
    for b in blocks:
        for p in range(boff[b], boff[b + 1]):
            i, j = I[p], J[p]
            d0, d1, d2 = xr[i, 0] - xg[j, 0], xr[i, 1] - xg[j, 1], xr[i, 2] - xg[j, 2]
            v = math.sqrt((d0 * d0 + d1 * d1) + d2 * d2) - rr[i] - rg[j]
            if v < below:
                lb[k], ci[k], cj[k] = v, i, j
                k += 1
    return lb[:k], ci[:k], cj[:k]


_SPHERE = int(mujoco.mjtGeom.mjGEOM_SPHERE)
_CAPSULE = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
_ELLIPSOID = int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)
_CYLINDER = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
_BOX = int(mujoco.mjtGeom.mjGEOM_BOX)
_MESH = int(mujoco.mjtGeom.mjGEOM_MESH)


@numba.njit(cache=False)
def _reach(g, types, size, mat, box, x, y, z, length):
    """Extent along the unnormalized center line. Enclose mesh vertices in their local box."""
    kind = types[g]
    s = size[g]
    if kind == _SPHERE:
        return s[0] * length
    # Rotate the axis into the geom frame. Read live sizes for deforming body shapes.
    u = x * mat[g, 0] + y * mat[g, 3] + z * mat[g, 6]
    v = x * mat[g, 1] + y * mat[g, 4] + z * mat[g, 7]
    w = x * mat[g, 2] + y * mat[g, 5] + z * mat[g, 8]
    if kind == _CAPSULE:
        return s[0] * length + s[1] * abs(w)
    if kind == _ELLIPSOID:
        return math.sqrt((s[0] * u)**2 + (s[1] * v)**2 + (s[2] * w)**2)
    if kind == _CYLINDER:
        return s[0] * math.sqrt(u*u + v*v) + s[1] * abs(w)
    if kind == _BOX:
        return s[0] * abs(u) + s[1] * abs(v) + s[2] * abs(w)
    if kind == _MESH:
        a = box[g]
        return abs(a[0]*u + a[1]*v + a[2]*w) + a[3]*abs(u) + a[4]*abs(v) + a[5]*abs(w)
    return np.inf


@numba.njit(cache=False)
def _within_projection(robot, person, ci, cj, limit, pos, types, size, mat, box):
    """Discard only separated intervals. Overlapping and coincident pairs still need signed distance."""
    keep = np.empty(len(ci), np.bool_)
    for i in range(len(ci)):
        a, b = robot[ci[i]], person[cj[i]]
        x, y, z = pos[a, 0] - pos[b, 0], pos[a, 1] - pos[b, 1], pos[a, 2] - pos[b, 2]
        sq = x*x + y*y + z*z
        length = math.sqrt(sq)
        span = (_reach(a, types, size, mat, box, x, y, z, length)
                + _reach(b, types, size, mat, box, x, y, z, length))
        # Widen the retained interval for compiled mesh precision and roundoff.
        keep[i] = not (sq > span + length * (limit + 1e-5) + 1e-6 * (sq + span))
    return keep


class Resident:
    def __init__(self, model, data, human, body, state, hands=("L", "R"), asleep=False):
        self.m, self.d, self.h, self.body = model, data, human, body
        self.prefix = P = human.prefix
        self.posture = state
        self.hands = [s for s in ("L", "R") if s in hands]
        self.asleep = bool(asleep)                # asleep at the opening (role card sleep.asleep): only how he looks (glasses off, eyes closed)
        self._bid = {n: model.body(P + n).id for n in ("root", "head", "spine03", "upperarm01.L", "upperarm01.R")}
        # shoulder -> elbow -> wrist -> knuckle of the middle finger (where a grip centres); "within reach" adds the forward-reach margin to it
        self.arm_len = {s: float(np.sum(human.arm_length(s)) + self._palm(human, s)) for s in "LR"}
        self._hip = {s: model.body(P + f"upperleg01.{s}").id for s in "LR"}
        sup = SUPPORT.get(state)
        self._sup = model.body(sup).id if sup and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, sup) >= 0 else 0      # 0 = the room
        # collision geoms of the body -> bone name (the fitted shapes when contact_body is installed, else the capsules)
        self.parts = {int(g): str(b) for g, b in body.geoms.items()}
        self._g = np.array(sorted(self.parts), int)
        self._robot = np.zeros(0, int)
        self._last = None                         # (time, distance) of the previous proximity() call, for the closing speed
        self.mark_start()

    # ---- pose read-out
    def wpos(self, bone):
        return self.d.xpos[self._bid[bone] if bone in self._bid else self.m.body(self.prefix + bone).id].copy()

    def _trunk_axis(self):
        v = self.d.xpos[self._bid["spine03"]] - self.d.xpos[self._bid["root"]]
        return v / (np.linalg.norm(v) or 1.0)

    @staticmethod
    def _palm(human, side):
        try:
            w, k = human.heads[human.idx(f"wrist.{side}")], human.heads[human.idx(f"finger3-1.{side}")]
            return float(np.linalg.norm(k - w))
        except Exception:                                  # (a skeleton without that bone: reach is measured to the wrist)
            return 0.0

    def _pelvis_in_support(self):
        """Pelvis position and its left-right axis (hip to hip) in the frame of what he rests on (bed base, armchair, wheelchair frame):
        pushing the wheelchair with him in it does not count as moving him; sliding, turning or tipping him on it does. The left-right
        axis is used rather than the whole orientation so that being raised or reclined with the bed's backrest (a pure pitch of the
        pelvis) is not read as being turned; a turn about the vertical or a tip to one side is."""
        d = self.d
        Rs = d.xmat[self._sup].reshape(3, 3)
        lat = d.xpos[self._hip["R"]] - d.xpos[self._hip["L"]]
        return Rs.T @ (d.xpos[self._bid["root"]] - d.xpos[self._sup]), Rs.T @ (lat / (np.linalg.norm(lat) or 1.0))

    def mark_start(self):
        """Remember where he is now; state()["moved_m"] and ["tilt_deg"] are measured from here."""
        self._p0, self._lat0 = self._pelvis_in_support()
        self._z0 = float(self.d.xpos[self._bid["root"], 2])

    def trunk_elevation_deg(self):
        return float(np.degrees(np.arcsin(np.clip(self._trunk_axis()[2], -1.0, 1.0))))

    def current_posture(self):
        """Posture read from the body, not from a script: "floor" when the pelvis has dropped FLOOR_DROP_M below where it started and is
        within FLOOR_Z_M of the floor; in bed "lying" or "semi" by the elevation of the trunk (boundary SEMI_BOUNDARY_DEG);
        otherwise the opening he was placed in (edge, armchair, wheelchair)."""
        z = float(self.d.xpos[self._bid["root"], 2])
        if z < FLOOR_Z_M and z < self._z0 - FLOOR_DROP_M:
            return "floor"
        if self.posture in ("lying", "semi"):
            return "semi" if self.trunk_elevation_deg() >= SEMI_BOUNDARY_DEG else "lying"
        return self.posture

    def state(self):
        d, b = self.d, self._bid
        root = d.xpos[b["root"]]
        p, lat = self._pelvis_in_support()
        c = float(lat @ self._lat0)
        return dict(posture=self.current_posture(), opening=self.posture, hands=list(self.hands),
                    shoulders={s: d.xpos[b[f"upperarm01.{s}"]].tolist() for s in "LR"}, arm_len=dict(self.arm_len),
                    pos=root.tolist(), head=d.xpos[b["head"]].tolist(),
                    moved_m=float(np.linalg.norm(p - self._p0)), tilt_deg=float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))),
                    trunk_deg=self.trunk_elevation_deg())

    # ---- physics
    def after_physics(self):
        self.body.step()

    # ---- the robot near him
    def set_robot_geoms(self, ids):
        self._robot = np.array(sorted({int(g) for g in ids}), int)
        self._last = None

    def nearest(self, geoms=None):
        """(distance, bone) from the given geoms (default: the robot's) to the nearest collision shape of his body. Exact (mj_geomDistance)
        within FAR_M; beyond that the bounding-sphere lower bound. (None, None) when there is nothing to measure.

        The bound of a pair of geoms is the distance of their centres less both bounding radii (geom_rbound). It is computed only for the
        pairs that can matter, found through a sphere around each body's geoms on both sides: no pair of two bodies is closer than their
        spheres' bound. Within FAR_M, a fresh distance to a previous winner can tighten the cutoff. Pairs whose projections are
        separated by more than that cutoff cannot win. Measure the rest in sphere-bound order. Beyond: the smallest bound of all pairs,
        searched body pair by body pair from the closest. Each pair's bound is computed by the same arithmetic as in the full matrix, so
        the result is the full search's to the last bit (_nearest_reference, compared in tests/unit/resident/test_nearest.py); equal
        bounds at the winning pair, whose order only the full sort decides, and positions that are not finite go to it."""
        d = self.d
        R = self._robot if geoms is None else np.asarray(geoms, int)
        if not len(R) or not len(self._g):
            return None, None
        xr, xg = d.geom_xpos[R], d.geom_xpos[self._g]
        if not (np.isfinite(xr).all() and np.isfinite(xg).all()):
            return self._nearest_reference(R)
        H = self._pairs_of(R)
        # Cache the grouping, not the radii: a change of posture can resize collision shapes.
        rr, rg = self.m.geom_rbound[R], self.m.geom_rbound[self._g]
        if not (np.isfinite(rr).all() and np.isfinite(rg).all()):
            return self._nearest_reference(R)
        cA, rA = _spheres(xr, rr, H["A"])
        cB, rB = _spheres(xg, rg, H["B"])
        gb = (np.linalg.norm(cA[:, None, :] - cB[None, :, :], axis=2) - rA[:, None] - rB[None, :]).ravel()     # bound of every body pair
        if not np.isfinite(gb).all():
            return self._nearest_reference(R)
        args = (xr, xg, rr, rg, H["I"], H["J"], H["boff"])
        # The last winner is only a search hint. Remeasure it in the current
        # state, including after a teleport or a change of collision shapes.
        # Keep the original sphere order for all exact queries and ties.
        hint = H.get("winner")
        if hint is not None and not (self.m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)):
            upper = mujoco.mj_geomDistance(self.m, d, *hint, FAR_M, None)
            if math.isfinite(upper) and upper < FAR_M:
                limit = min(FAR_M, max(0., upper) + _SLACK)
                lb, ci, cj = _pair_bounds(*args, np.flatnonzero(gb < limit + _SLACK), limit)
                if lb.size:
                    m = self.m
                    keep = _within_projection(R, self._g, ci, cj, limit, d.geom_xpos, m.geom_type,
                                              m.geom_size, d.geom_xmat, m.geom_aabb)
                    lb, ci, cj = lb[keep], ci[keep], cj[keep]
                    if lb.size:
                        best, k = self._measure(R, lb, ci, cj)
                        if k is not None and best <= upper:
                            H["winner"] = int(R[ci[k]]), int(self._g[cj[k]])
                            return best, self.parts[int(self._g[cj[k]])]
        # Cold query, far field, ties, or a bound inconsistent with the exact query.
        lb, ci, cj = _pair_bounds(*args, np.flatnonzero(gb < FAR_M + _SLACK), FAR_M)
        if lb.size:
            best, k = self._measure(R, lb, ci, cj)
            if k is None:                                  # unresolved order, or no measured distance was a number
                return self._nearest_reference(R)
            if len(R) * len(self._g) >= 4096:
                H["winner"] = int(R[ci[k]]), int(self._g[cj[k]])
            return best, self.parts[int(self._g[cj[k]])]
        # nothing within FAR_M: the smallest bound and its part. The closest body pair's own smallest bound caps the answer; only body
        # pairs whose bound is not above that cap can hold a smaller one.
        bounds = _pair_bounds(*args, np.array([int(np.argmin(gb))]), np.inf)[0]
        if not bounds.size:  # even finite positions may overflow during the squared norm
            return self._nearest_reference(R)
        cap = bounds.min()
        lb, ci, cj = _pair_bounds(*args, np.flatnonzero(gb <= cap + _SLACK), np.inf)
        k = int(np.argmin(lb))
        if np.count_nonzero(lb == lb[k]) > 1:              # a tie for the smallest
            return self._nearest_reference(R)
        return float(max(lb[k], FAR_M)), self.parts[int(self._g[cj[k]])]

    def _measure(self, R, lb, ci, cj, head=2048):
        """Measure the pairs under FAR_M in the order of their bound until the bound reaches the best distance: (best, index into lb of
        its pair), or (None, None) if the winning bound is tied or no distance was a number.
        Sort only the `head` smallest bounds first. Some turns examine just over 1,024 pairs. If the prefix
        is exhausted, start again on the full sort."""
        m, d = self.m, self.d
        n = lb.size
        for part in ((np.argpartition(lb, head)[:head],) if n > head else ()) + (None,):
            order = np.argsort(lb) if part is None else part[np.argsort(lb[part])]
            ls, gr, gh = lb[order].tolist(), R[ci[order]].tolist(), self._g[cj[order]].tolist()
            best, kb, t = float("inf"), None, len(ls)
            fromto = np.zeros(6)
            for t in range(len(ls)):
                if ls[t] >= (best if best < FAR_M else FAR_M):
                    break
                x = mujoco.mj_geomDistance(m, d, gr[t], gh[t], FAR_M, fromto)
                if x < best:
                    best, kb = float(x), t
            else:
                t = len(ls)
                if part is not None:                       # every one of the head measured: not enough, take the full sort
                    continue
            if kb is None:
                return None, None
            # Only a tie at the winning bound can change the answer. Earlier groups were exhausted
            # without stopping and all their distances were strictly worse. Later groups cannot
            # replace the winner on equality (strict <). Include the first unmeasured neighbour:
            # on a partial sort we either stopped inside the prefix or retried the full list.
            if (kb > 0 and ls[kb - 1] == ls[kb]) or (kb + 1 < len(ls) and ls[kb + 1] == ls[kb]):
                return None, None
            return best, int(order[kb])
        return None, None

    def _pairs_of(self, R):
        """The grouping of the geom pairs by body pair for this set of robot geoms (kept for the last few sets)."""
        key = R.tobytes(), self._g.tobytes()
        cache = self.__dict__.setdefault("_pair_cache", {})
        H = cache.get(key)
        if H is None:
            m = self.m
            A, B = _groups(m.geom_bodyid[R]), _groups(m.geom_bodyid[self._g])
            # every pair (i, j) of positions in R and in his geoms, ordered body pair by body pair; boff[a * nB + b] is where (a, b) starts
            I, J, boff = [], [], [0]
            for a in range(len(A["start"])):
                ia = A["perm"][A["start"][a]:A["start"][a] + A["count"][a]]
                for b in range(len(B["start"])):
                    jb = B["perm"][B["start"][b]:B["start"][b] + B["count"][b]]
                    I.append(np.repeat(ia, len(jb)))
                    J.append(np.tile(jb, len(ia)))
                    boff.append(boff[-1] + len(ia) * len(jb))
            H = dict(A=A, B=B, I=np.concatenate(I), J=np.concatenate(J), boff=np.array(boff))
            if len(cache) >= 4:
                cache.clear()
            cache[key] = H
        return H

    def _nearest_reference(self, R):
        """nearest() as first written: every pair's bound, all of them sorted. Kept for states with NaN positions (where the order of
        NaN bounds decides) and as the reference the tests compare nearest() with."""
        m, d = self.m, self.d
        R = np.asarray(R, int)
        if not len(R) or not len(self._g):
            return None, None
        lb = (np.linalg.norm(d.geom_xpos[R][:, None, :] - d.geom_xpos[self._g][None, :, :], axis=2)
              - m.geom_rbound[R][:, None] - m.geom_rbound[self._g][None, :])
        order = np.argsort(lb, axis=None)
        best, part = float("inf"), None
        fromto = np.zeros(6)
        for k in order:
            i, j = divmod(int(k), len(self._g))
            if lb[i, j] >= min(best, FAR_M):
                break
            x = mujoco.mj_geomDistance(m, d, int(R[i]), int(self._g[j]), FAR_M, fromto)
            if x < best:
                best, part = float(x), self.parts[int(self._g[j])]
        if part is None:                                   # nothing within FAR_M
            i, j = divmod(int(order[0]), len(self._g))
            return float(max(lb[i, j], FAR_M)), self.parts[int(self._g[j])]
        return best, part

    def proximity(self):
        dist, part = self.nearest()
        if dist is None:
            return dict(min_dist=None, closing=0.0, part=None)
        t = float(self.d.time)
        closing = 0.0
        if self._last is not None and t > self._last[0] + 1e-9:
            closing = max(0.0, (self._last[1] - dist) / (t - self._last[0]))
        if self._last is None or t > self._last[0] + 1e-9:
            self._last = (t, dist)
        return dict(min_dist=round(dist, 4), closing=round(closing, 3), part=part)


# ---------------------------------------------------------------------------------------------- things he wears at the opening
def _geom_points(model, data, g):
    """World points of a geom: mesh vertices, or the corners of its local bounding box."""
    Rg, c = data.geom_xmat[g].reshape(3, 3), data.geom_xpos[g]
    if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        mid = int(model.geom_dataid[g])
        a, n = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        return c + model.mesh_vert[a:a + n] @ Rg.T
    ctr, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * half + ctr
    return c + corners @ Rg.T


HAT_RIM_BELOW_FOREHEAD_M = 0.004      # the rim sits this far below the forehead measuring point: brows show, the forehead is covered
# the rim plane is tilted this far back from square to the head axis: the back of the brim rides up over the occiput (at 0 deg the
# back of the skull pokes through the brim)
HAT_TILT_DEG = 12.0
HAT_MAX_OVERLAP_M = 0.00035           # Limit the initial squeeze on the head while the knit shell settles under gravity.
HAT_CLEAR_STEP_M = 0.001


def _rot_to_z(nv):
    """Rotation that takes the unit vector nv onto +z."""
    z = np.array([0, 0, 1.0]); v = np.cross(nv, z); s = np.linalg.norm(v)
    if s < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / s
    th = np.arctan2(s, float(nv @ z))
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def place_hat(res, obj, tilt_deg=HAT_TILT_DEG, below=HAT_RIM_BELOW_FOREHEAD_M, max_overlap=HAT_MAX_OVERLAP_M):
    """Opening fixture: put the hat `obj` (a free body with a hollow collision shell) on his head, as a beanie is worn. The plane of
    the hat's rim (fitted to its lowest collision points all round) is made square to the head axis and then tilted back by tilt_deg;
    the rim centre goes on the head axis and the FRONT of the rim `below` under the forehead measuring point (brows show, the forehead
    is covered); if the shell still overlaps the head by more than max_overlap the hat is raised along the head axis in 1 mm steps.
    Nothing holds it afterwards: it stays by contact, friction and the slight interference fit, and can be pushed like any object.
    (The rim is fitted rather than taken from the hat's z axis: the generated hat's rim is 15.5 deg off its own z axis, and aligning
    axes leaves the brim 5 cm above the forehead.)"""
    m, d = res.m, res.d
    P = res.prefix
    body = next((b for b in range(m.nbody) if m.body(b).name in (obj, obj + "_body") or
                 (m.body(b).name.startswith(obj + "_") and m.body_parentid[b] == 0)), None)
    if body is None or m.body_jntnum[body] == 0 or m.jnt_type[m.body_jntadr[body]] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"worn_hat needs a movable object: {obj}")
    j = int(m.body_jntadr[body])
    qa, va = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
    tree = [b for b in range(m.nbody) if m.body_rootid[b] == body]
    hat_g = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in tree and (m.geom_contype[g] or m.geom_conaffinity[g])]
    head = m.body(P + "head").id
    head_g = [g for g, bone in res.parts.items() if bone == "head"]
    mujoco.mj_forward(m, d)
    Rh, ph = d.xmat[head].reshape(3, 3).copy(), d.xpos[head].copy()
    # rim plane of the hat in its own frame: lowest collision point in each of 36 azimuth sectors
    Rb, pb = d.xmat[body].reshape(3, 3), d.xpos[body]
    loc = np.vstack([(_geom_points(m, d, g) - pb) @ Rb for g in hat_g])
    c0 = (loc[:, :2].min(0) + loc[:, :2].max(0)) / 2
    ang = np.arctan2(loc[:, 1] - c0[1], loc[:, 0] - c0[0])
    rim = []
    for k in range(36):
        s = (ang >= -np.pi + k * np.pi / 18) & (ang < -np.pi + (k + 1) * np.pi / 18)
        if s.any():
            rim.append(loc[s][np.argmin(loc[s][:, 2])])
    rim = np.array(rim)
    A = np.c_[rim[:, 0], rim[:, 1], np.ones(len(rim))]
    ca, cb, cc = np.linalg.lstsq(A, rim[:, 2], rcond=None)[0]
    nv = np.array([-ca, -cb, 1.0]); nv /= np.linalg.norm(nv)
    rc = np.array([rim[:, 0].mean(), rim[:, 1].mean(), 0.0]); rc[2] = ca * rc[0] + cb * rc[1] + cc
    # Centre the rim on the upper 6 cm of the head blocks' bounds, in the head frame. This uses the same
    # bounding planes as the original fitted opening. The clearance check below uses the actual contact surfaces.
    hp = np.vstack([_geom_points(m, d, g) for g in head_g]) if head_g else ph[None, :]
    hl = (hp - ph) @ Rh
    top = hl[hl[:, 2] >= hl[:, 2].max() - 0.06]
    axis_xy = np.array([(top[:, 0].min() + top[:, 0].max()) / 2, (top[:, 1].min() + top[:, 1].max()) / 2])
    fh = np.asarray(res.h.forehead_local(), float) if hasattr(res.h, "forehead_local") else np.array([axis_xy[0], axis_xy[1] - 0.08, hl[:, 2].max() - 0.08])
    back = 1.0 if fh[1] < axis_xy[1] else -1.0                          # +y of the head frame points to the back of the head when the forehead is at -y
    th = np.radians(tilt_deg) * back
    Rx = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    Rhat = Rx @ _rot_to_z(nv)                                           # hat frame -> head frame
    t = np.array([axis_xy[0], axis_xy[1], fh[2] - below]) - Rhat @ rc
    rimh = rim @ Rhat.T + t
    front = rimh[np.argmin(back * rimh[:, 1])]
    t[2] += (fh[2] - below) - front[2]
    Rw = Rh @ Rhat
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, Rw.flatten())
    ft = np.zeros(6)
    for k in range(60):
        pos = ph + Rh @ (t + np.array([0, 0, k * HAT_CLEAR_STEP_M]))
        d.qpos[qa:qa + 3], d.qpos[qa + 3:qa + 7] = pos, quat
        d.qvel[va:va + 6] = 0
        mujoco.mj_forward(m, d)
        worst = min(mujoco.mj_geomDistance(m, d, a, b, 0.02, ft) for a in hat_g for b in head_g) if head_g else 0.0
        if worst >= -max_overlap:
            break
    return dict(raised_m=k * HAT_CLEAR_STEP_M, overlap_m=round(-float(worst), 5), tilt_deg=tilt_deg)


HAT_ON_MAX_DROP_M = 0.03       # the hat still counts as on his head while its rim is no more than this below the forehead point (lower = pulled over the eyes)


def _mesh_rim(m, d, geoms, ph, Rh, front, limit):
    """Batch equal-length meshes with the same two transforms as _geom_points followed by the head transform.
    None asks for the original per-geom calculation (including any decision close to a separating plane)."""
    if not np.isfinite(limit) or not np.all(m.geom_type[geoms] == int(mujoco.mjtGeom.mjGEOM_MESH)):
        return None
    mesh = m.geom_dataid[geoms]
    sizes = m.mesh_vertnum[mesh]
    if sizes.sum() > 100_000:                       # bound temporary storage for unusually large shells
        return None
    seen = False
    for n in np.unique(sizes):
        select = sizes == n
        ids = geoms[select]
        starts = m.mesh_vertadr[mesh[select]]
        points = m.mesh_vert[starts[:, None] + np.arange(n)]
        rotations = d.geom_xmat[ids].reshape(-1, 3, 3)
        world = d.geom_xpos[ids, None, :] + points @ rotations.swapaxes(1, 2)
        local = (world - ph) @ Rh
        y = local[..., 1] * front
        z = local[..., 2][y > 0]
        # The guard only selects the scalar path. It never relaxes either strict front or inclusive height comparison.
        if not np.isfinite(local).all() or (np.abs(y) <= 1e-12).any() or (np.abs(z - limit) <= 1e-12).any():
            return None
        if z.size:
            if z.min() < limit:
                return False
            seen = True
    return seen


def hat_on_head(res, obj):
    """The hat rests on his head: one of its collision shapes touches one of the head's, and its rim has not come down over his eyes
    (the lowest point of its front half - the forehead side of the head frame's origin - measured along the head's axis, no more than
    HAT_ON_MAX_DROP_M below the forehead point). Only the front counts: a beanie is worn tilted back, and its back rim sits 6 cm
    lower than the front on the nape, which is not over his eyes."""
    m, d = res.m, res.d
    # Preserve the first body in model order when both spellings exist. No data, pose or geometry cache.
    if obj and "\x00" not in obj:
        ids = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) for name in (obj, obj + "_body"))
        body = min((i for i in ids if i >= 0), default=None)
    else:
        body = next((b for b in range(m.nbody) if m.body(b).name in (obj, obj + "_body")), None)
    if body is None:
        return False
    # The extra false element handles -1 (a flex side). Contact includes margin and sleeping rows, both orders.
    hat = np.zeros(m.ngeom + 1, bool)
    hat[:-1] = m.body_rootid[m.geom_bodyid] == m.body_rootid[body]
    skull = np.zeros_like(hat)
    skull[[g for g, bone in res.parts.items() if bone == "head"]] = True
    T = contacts.table(m, d)
    a, b = T.geom.T
    if not np.any((T.dist <= 0.001) & ((skull[a] & hat[b]) | (skull[b] & hat[a]))):
        return False
    head = m.body(res.prefix + "head").id
    Rh, ph = d.xmat[head].reshape(3, 3), d.xpos[head]
    hat_g = np.flatnonzero(hat[:-1] & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))
    fh = np.asarray(res.h.forehead_local(), float)
    front = np.sign(fh[1]) or -1.0
    result = _mesh_rim(m, d, hat_g, ph, Rh, front, fh[2] - HAT_ON_MAX_DROP_M)
    if result is not None:
        return result
    low = None
    for g in hat_g:
        p = (_geom_points(m, d, g) - ph) @ Rh
        p = p[p[:, 1] * front > 0]
        if len(p):
            z = float(p[:, 2].min())
            low = z if low is None else min(low, z)
    return bool(low is not None and low >= fh[2] - HAT_ON_MAX_DROP_M)
