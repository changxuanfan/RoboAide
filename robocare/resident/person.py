"""Passive physical resident, opening pose, collision shape updates and wearable placement."""

import mujoco
import numpy as np

# trunk elevation (pelvis to upper spine) that separates "lying" from "semi" in bed: midway between the two published openings
# (20.9 deg lying, 51.0 deg semi-reclined at 45 deg backrest, measured)
SEMI_BOUNDARY_DEG = 36.0
FLOOR_Z_M = 0.30  # pelvis lower than this above the floor ...
FLOOR_DROP_M = 0.15  # ... and this much below where it started: he is on the floor


class Resident:
    def __init__(self, model, data, human, body, state, hands=("L", "R"), asleep=False):
        self.m, self.d, self.h, self.body = model, data, human, body
        self.prefix = P = human.prefix
        self.posture = state
        self.hands = [s for s in ("L", "R") if s in hands]
        self.asleep = bool(
            asleep
        )  # asleep at the opening (role card sleep.asleep): only how he looks (glasses off, eyes closed)
        self._bid = {n: model.body(P + n).id for n in ("root", "head", "spine03", "upperarm01.L", "upperarm01.R")}
        # collision geoms of the body -> bone name (the fitted shapes when contact_body is installed, else the capsules)
        self.parts = {int(g): str(b) for g, b in body.geoms.items()}
        self.mark_start()

    # ---- pose read-out
    def _trunk_axis(self):
        v = self.d.xpos[self._bid["spine03"]] - self.d.xpos[self._bid["root"]]
        return v / (np.linalg.norm(v) or 1.0)

    def mark_start(self):
        """Anchor the initial height used by the posture readout."""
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
        return dict(
            posture=self.current_posture(),
            opening=self.posture,
            hands=list(self.hands),
            shoulders={s: d.xpos[b[f"upperarm01.{s}"]].tolist() for s in "LR"},
            pos=root.tolist(),
            head=d.xpos[b["head"]].tolist(),
        )

    # ---- physics
    def after_physics(self):
        self.body.step()


# ---------------------------------------------------------------------------------------------- things he wears at the opening
def _geom_points(model, data, g):
    """World points of a geom: mesh vertices, or the corners of its local bounding box."""
    Rg, c = data.geom_xmat[g].reshape(3, 3), data.geom_xpos[g]
    if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        mid = int(model.geom_dataid[g])
        a, n = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        return c + model.mesh_vert[a : a + n] @ Rg.T
    ctr, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * half + ctr
    return c + corners @ Rg.T


HAT_RIM_BELOW_FOREHEAD_M = (
    0.004  # the rim sits this far below the forehead measuring point: brows show, the forehead is covered
)
# the rim plane is tilted this far back from square to the head axis: the back of the brim rides up over the occiput (at 0 deg the
# back of the skull pokes through the brim)
HAT_TILT_DEG = 12.0
HAT_MAX_OVERLAP_M = 0.00035  # Limit the initial squeeze on the head while the knit shell settles under gravity.
HAT_CLEAR_STEP_M = 0.001


def _rot_to_z(nv):
    """Rotation that takes the unit vector nv onto +z."""
    z = np.array([0, 0, 1.0])
    v = np.cross(nv, z)
    s = np.linalg.norm(v)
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
    body = next(
        (
            b
            for b in range(m.nbody)
            if m.body(b).name in (obj, obj + "_body")
            or (m.body(b).name.startswith(obj + "_") and m.body_parentid[b] == 0)
        ),
        None,
    )
    if body is None or m.body_jntnum[body] == 0 or m.jnt_type[m.body_jntadr[body]] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"worn_hat needs a movable object: {obj}")
    j = int(m.body_jntadr[body])
    qa, va = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
    tree = [b for b in range(m.nbody) if m.body_rootid[b] == body]
    hat_g = [
        g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in tree and (m.geom_contype[g] or m.geom_conaffinity[g])
    ]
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
    nv = np.array([-ca, -cb, 1.0])
    nv /= np.linalg.norm(nv)
    rc = np.array([rim[:, 0].mean(), rim[:, 1].mean(), 0.0])
    rc[2] = ca * rc[0] + cb * rc[1] + cc
    # Centre the rim on the upper 6 cm of the head blocks' bounds, in the head frame. This uses the same
    # bounding planes as the original fitted opening. The clearance check below uses the actual contact surfaces.
    hp = np.vstack([_geom_points(m, d, g) for g in head_g]) if head_g else ph[None, :]
    hl = (hp - ph) @ Rh
    top = hl[hl[:, 2] >= hl[:, 2].max() - 0.06]
    axis_xy = np.array([(top[:, 0].min() + top[:, 0].max()) / 2, (top[:, 1].min() + top[:, 1].max()) / 2])
    fh = (
        np.asarray(res.h.forehead_local(), float)
        if hasattr(res.h, "forehead_local")
        else np.array([axis_xy[0], axis_xy[1] - 0.08, hl[:, 2].max() - 0.08])
    )
    back = (
        1.0 if fh[1] < axis_xy[1] else -1.0
    )  # +y of the head frame points to the back of the head when the forehead is at -y
    th = np.radians(tilt_deg) * back
    Rx = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    Rhat = Rx @ _rot_to_z(nv)  # hat frame -> head frame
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
        d.qpos[qa : qa + 3], d.qpos[qa + 3 : qa + 7] = pos, quat
        d.qvel[va : va + 6] = 0
        mujoco.mj_forward(m, d)
        worst = min(mujoco.mj_geomDistance(m, d, a, b, 0.02, ft) for a in hat_g for b in head_g) if head_g else 0.0
        if worst >= -max_overlap:
            break
    return dict(raised_m=k * HAT_CLEAR_STEP_M, overlap_m=round(-float(worst), 5), tilt_deg=tilt_deg)
