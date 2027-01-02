"""Geometry helpers for putting the physical resident on what supports him (used when a task's opening is built and checked).

Body(model, data, human)   geoms, joints and keypoints of the resident in a compiled model.
lift_out / lower_onto      move the whole body clear of (or down onto) its supports: bed, pillow, wheelchair, armchair, floor.
rom_check                  joint angles against the range of motion of the hinges (MJCF range).
"""

import re

import mujoco
import numpy as np

# Keypoints: name -> (body name, capsule name). With a capsule the capsule centre is used (hand = palm to the middle finger root,
# foot = heel to toe), otherwise the body origin.
KEYPOINTS = {
    "head": ("head", "cap_head"),
    "pelvis": ("root", None),
    "hand_L": ("wrist.L", "cap_wrist.L"),
    "hand_R": ("wrist.R", "cap_wrist.R"),
    "foot_L": ("foot.L", "cap_foot.L"),
    "foot_R": ("foot.R", "cap_foot.R"),
}

# How the other side of a resident contact is classified (by the name of its "object": the root body of its kinematic tree, or the
# flex name). support: what the body must clear when lifted out; cover: lies on the body (quilt, blanket), ignored when lifting;
# anything else is other (small items, devices).
SUPPORT = r"^(world|bed_|pillow|mattress|wheelchair|armchair|floor|s01_room|room|commode|stool|chair|sofa)"
COVER = r"(quilt|blanket|duvet|altquilt)"


class Body:
    """Geometry and joint indices of the dynamic resident in the model."""

    def __init__(self, model, data, human):
        m = model
        self.m, self.d, self.h = model, data, human
        self.prefix = human.prefix
        root = m.body(self.prefix + "root").id
        self.root = root
        self.bodies = np.flatnonzero(m.body_rootid == m.body_rootid[root])
        self.inside = set(int(b) for b in self.bodies)
        self.geoms = np.array([g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in self.inside], int)
        self.geomset = set(int(g) for g in self.geoms)
        j = m.joint(self.prefix + "root").id
        self.qadr, self.dadr = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        NQ, NV = (
            {0: 7, 1: 4, 2: 1, 3: 1},
            {0: 6, 1: 3, 2: 1, 3: 1},
        )  # free, ball, slide, hinge (single-axis joints: 1 value)
        self.nq = int(sum(NQ[int(m.jnt_type[k])] for k in range(m.njnt) if int(m.jnt_bodyid[k]) in self.inside))
        self.nv = int(sum(NV[int(m.jnt_type[k])] for k in range(m.njnt) if int(m.jnt_bodyid[k]) in self.inside))
        self.q = slice(self.qadr, self.qadr + self.nq)
        self.v = slice(self.dadr, self.dadr + self.nv)
        self.kp = {}
        for k, (body, cap) in KEYPOINTS.items():
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, self.prefix + cap) if cap else -1
            self.kp[k] = ("geom", g) if g >= 0 else ("body", m.body(self.prefix + body).id)

    def keypoints(self):
        d = self.d
        return {k: (d.geom_xpos[i] if kind == "geom" else d.xpos[i]).copy() for k, (kind, i) in self.kp.items()}

    def part(self, geom):
        """Name of the body part that holds the capsule (prefix removed)."""
        return self.m.body(int(self.m.geom_bodyid[geom])).name[len(self.prefix) :]

    def mass(self):
        return float(self.m.body_mass[self.bodies].sum())


def owner_name(model, geom=-1, flex=-1):
    """The "object" name of a contact partner: for a geom the root body of its kinematic tree (bodies fixed to the world use their own
    name), for a flex the flex name."""
    if geom >= 0:
        b = int(model.geom_bodyid[geom])
        r = int(model.body_rootid[b])
        return model.body(r).name if r > 0 else (model.body(b).name or "world")
    if flex >= 0:
        # MuJoCo 4.0.1's MjModel has no flex() accessor
        return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, int(flex)) or f"flex{flex}"
    return "?"


def classify(name, support=SUPPORT, cover=COVER):
    if re.search(cover, name):
        return "cover"
    if re.search(support, name):
        return "support"
    return "other"


def resident_contacts(model, data, body, support=SUPPORT, cover=COVER):
    """All contacts of the resident at this moment: [(contact index, resident geom, partner name, class, dist, outward normal (the
    direction that pushes the resident out))]. The resident's contacts are picked with arrays first (a whole-room step has thousands
    of contacts; looking at each in Python is too slow)."""
    n = data.ncon
    if n == 0:
        return []
    con = data.contact
    geom = np.asarray(con.geom[:n])
    mine1 = np.isin(geom[:, 0], body.geoms)
    mine2 = np.isin(geom[:, 1], body.geoms)
    idx = np.flatnonzero(mine1 ^ mine2)
    if not len(idx):
        return []
    flex = np.asarray(con.flex[:n])
    frame = np.asarray(con.frame[:n])
    dist = np.asarray(con.dist[:n])
    out = []
    names = body.__dict__.setdefault("_names", {})
    for i in idx:
        if mine1[i]:
            mine, other, sign, of = int(geom[i, 0]), int(geom[i, 1]), -1.0, int(flex[i, 1])
        else:
            mine, other, sign, of = int(geom[i, 1]), int(geom[i, 0]), 1.0, int(flex[i, 0])
        key = (other, of)
        if key not in names:
            names[key] = owner_name(model, other, of)
        nm = names[key]
        kind = classify(nm, support, cover)
        # frame[0:3] points from geom1 to geom2; when the resident is geom2 the normal pushes him away
        out.append((int(i), mine, nm, kind, float(dist[i]), frame[i, :3] * sign))
    return out


# ---------------------------------------------------------------- lifting out
LIFT_MIN_MASS_KG = 5.0  # when lifting out, only fixed supports and supports at least this heavy are cleared


def lift_out(model, data, body, clear=0.002, iters=6, support=SUPPORT, cover=COVER, max_lift=0.15, with_cover=True):
    """Translate the whole resident so that every contact with a support is at least clear apart along its normal. Returns the total
    translation (m, world frame) and the deepest penetration of each iteration.
    with_cover (default on): what lies on the body (the quilt) also counts, and its normal pushes the resident down. The quilt is a thin
    shell fixed to the world (1400 convex hulls 4 mm thick, no joints); lifting only away from the supports raises the body 14-30 mm,
    which pushes the torso 14-36 mm into the quilt and traps fingers between the shell and the thigh or bed; with the pelvis pinned
    during calibration those overlaps cannot resolve, the trapped phalanges pass through the thin shell within a few steps under
    kN-level contact forces, and the whole body diverges (BADQACC).
    Clearing both the supports and the quilt may be impossible: the minimal translation under hard constraints is tried first, and if
    there is none, the compromise with the least sum of squared violations on both sides (physics resolves the rest after release).
    Each iteration records the deepest of the supports and the quilt."""
    total = np.zeros(3)
    log = []
    kinds = ("support", "cover") if with_cover else ("support",)
    best = None

    def anchored(i, mine):
        """The partner is fixed to the world, or its kinematic tree is heavy enough (bed, wheelchair, armchair); the body does not
        move for light loose items (the pillow, 0.6 kg, when lying): they get pushed away after release."""
        if not with_cover:
            return True
        c = data.contact[i]
        other = int(c.geom[0]) if int(c.geom[1]) == mine else int(c.geom[1])
        if other < 0:
            return True
        r = int(model.body_rootid[model.geom_bodyid[other]])
        return r == 0 or float(model.body_subtreemass[r]) >= LIFT_MIN_MASS_KG

    for _ in range(iters):
        mujoco.mj_forward(model, data)
        rows = [
            r
            for r in resident_contacts(model, data, body, support, cover)
            if r[3] in kinds and r[4] < clear and anchored(r[0], r[1])
        ]
        worst = min([r[4] for r in rows], default=clear)
        log.append(round(worst * 1000, 2))
        if best is None or worst > best[0] + 1e-6:
            best = (worst, total.copy())
        if not rows:
            break
        # supports: clear as far as possible (least sum of squared violations); quilt is a hard constraint: overlaps must not deepen
        if with_cover:
            sup = [r for r in rows if r[3] == "support"]
            cov = [r for r in rows if r[3] == "cover"]
            if not sup:
                break
            # no quilt contact: minimal translation under hard constraints (the small scenes have no quilt)
            if not cov:
                t = _min_norm_cover(np.array([r[5] for r in sup]), np.array([clear - r[4] for r in sup]))
            else:
                t = _lift_under_cover(
                    np.array([r[5] for r in sup]),
                    np.array([clear - r[4] for r in sup]),
                    np.array([r[5] for r in cov]).reshape(-1, 3),
                )
        else:
            N = np.array([r[5] for r in rows])
            need = np.array([clear - r[4] for r in rows])
            t = _min_norm_cover(N, need)
        if np.linalg.norm(t) < 1e-5:
            break
        if np.linalg.norm(total + t) > max_lift:
            break
        total += t
        data.qpos[body.qadr : body.qadr + 3] += t
    # squeezed between both sides the iteration may oscillate: fall back to the point with the shallowest deepest overlap
    if with_cover and best is not None:
        mujoco.mj_forward(model, data)
        rows = [
            r
            for r in resident_contacts(model, data, body, support, cover)
            if r[3] in kinds and r[4] < clear and anchored(r[0], r[1])
        ]
        if min([r[4] for r in rows], default=clear) < best[0] - 1e-6:
            data.qpos[body.qadr : body.qadr + 3] += best[1] - total
            total = best[1]
            log.append(round(best[0] * 1000, 2))
    mujoco.mj_forward(model, data)
    return total, log


def lower_onto(model, data, body, clear=0.002, step=0.002, max_drop=0.15, support=SUPPORT, cover=COVER):
    """An opening posture that hangs in the air (e.g. semi-reclined with the pelvis a few centimetres above the bed) is first lowered
    vertically as a whole until it just touches a support (clear apart), which softens the impact on release.
    Returns how far it was lowered, in metres."""
    z0 = data.qpos[body.qadr + 2]
    moved = 0.0
    while moved < max_drop:
        data.qpos[body.qadr + 2] = z0 - moved - step
        mujoco.mj_forward(model, data)
        if any(r[3] == "support" and r[4] < clear for r in resident_contacts(model, data, body, support, cover)):
            break
        moved += step
    data.qpos[body.qadr + 2] = z0 - moved
    mujoco.mj_forward(model, data)
    return moved


def _lift_under_cover(Ns, need, Nc):
    """Support rows: least sum of squared violations (plus a tiny |t|^2 for a unique solution); quilt rows (normals push the body
    down): Nc @ t >= 0, overlaps must not deepen."""
    from scipy.optimize import minimize

    eps = 1e-4

    def f(t):
        v = np.maximum(need - Ns @ t, 0.0)
        return float(v @ v + eps * t @ t), -2.0 * Ns.T @ v + 2 * eps * t

    cons = [dict(type="ineq", fun=lambda t: Nc @ t, jac=lambda t: Nc)] if len(Nc) else []
    # one translation step is at most the deepest clearance needed (the shell is thin; with unreliable normals SLSQP gives absurd solutions,
    # 36 mm measured)
    lim = float(need.max()) if len(need) else 0.0
    try:
        r = minimize(
            f,
            np.zeros(3),
            jac=True,
            method="SLSQP",
            constraints=cons,
            bounds=[(-lim, lim)] * 3,
            options=dict(maxiter=200),
        )
        if np.all(np.isfinite(r.x)) and (not len(Nc) or (Nc @ r.x).min() > -1e-5):
            return r.x
    except Exception:
        pass
    return np.zeros(3)


def _min_norm_cover(N, need, soft=False):
    """The smallest translation t with N @ t >= need (per contact), by SLSQP. On failure: with soft, the least sum of squared
    violations (plus a tiny |t|^2 for a unique solution); otherwise move along the mean normal until the deepest one is satisfied."""
    from scipy.optimize import minimize

    t0 = np.zeros(3)
    try:
        r = minimize(
            lambda t: t @ t,
            t0,
            jac=lambda t: 2 * t,
            method="SLSQP",
            constraints=[dict(type="ineq", fun=lambda t: N @ t - need, jac=lambda t: N)],
            options=dict(maxiter=200),
        )
        if r.success and (N @ r.x - need).min() > -1e-5:
            return r.x
    except Exception:
        pass
    if soft:
        eps = 1e-4

        def f(t):
            v = np.maximum(need - N @ t, 0.0)
            return float(v @ v + eps * t @ t), -2.0 * N.T @ v + 2 * eps * t

        r = minimize(f, t0, jac=True, method="L-BFGS-B")
        return r.x
    a = N.mean(0)
    a = a / max(np.linalg.norm(a), 1e-9)
    s = np.max(need / np.clip(N @ a, 0.2, None))
    return a * s


# ---------------------------------------------------------------- stepping, measuring


def rom_check(model, data, prefix, near_deg=5.0):
    """The resident's joints at this moment against their range of motion (single-axis joints: qpos is the anatomical angle, the range
    is the MJCF range; name = bone_axis).
    Returns dict(over={joint: {axis: degrees beyond}}, near=[(joint, axis_end, angle, degrees from the limit)] (those closer than
    near_deg; the straight end of the elbow and knee does not count), finger_min_deg (the smallest flexion angle of the MCP and
    interphalangeal joints of fingers 2-5; straight is 0, flexion toward the palm positive, negative is bent back toward the dorsum),
    finger_neg={joint: degrees} (those < 0))."""
    over, near = {}, []
    for j in range(model.njnt):
        name = model.joint(j).name
        if (
            not name.startswith(prefix)
            or int(model.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_HINGE)
            or not model.jnt_limited[j]
        ):
            continue
        if not model.body(int(model.jnt_bodyid[j])).name.startswith(prefix):
            continue
        bone, comp = name[len(prefix) :].rsplit("_", 1)
        base = bone[:-2] if bone[-2:] in (".L", ".R") else bone
        v = float(data.qpos[model.jnt_qposadr[j]])
        lo, hi = model.jnt_range[j]
        e = v - hi if v > hi else v - lo if v < lo else 0.0
        if e:
            over.setdefault(bone, {})[comp] = round(float(np.degrees(e)), 2)
            continue
        # elbow and knee rest against the straight end when naturally extended: not counted
        straight = base in ("lowerarm01", "lowerleg01") and comp == "flex"
        for end, bound in (("lo", lo), ("hi", hi)):
            if straight and end == "lo":
                continue
            m_deg = float(np.degrees(abs(v - bound)))
            if m_deg < near_deg:
                near.append((bone, f"{comp}_{end}", round(float(np.degrees(v)), 1), round(m_deg, 1)))
    # Fingers: segment directions are the lines between adjacent body origins (the distal segment uses the direction of the middle
    # segment in its own frame); the flexion axis is the transverse palm axis (index root -> little finger root), flexion toward the
    # palm positive.
    fmin, fneg = None, {}
    for s in ".L", ".R":
        try:
            idx = model.body(f"{prefix}finger2-1{s}").id
            lit = model.body(f"{prefix}finger5-1{s}").id
        except KeyError:
            continue
        across = data.xpos[lit] - data.xpos[idx]
        across /= np.linalg.norm(across)
        for f in (2, 3, 4, 5):
            chain = [model.body(f"{prefix}finger{f}-{k}{s}").id for k in (1, 2, 3)]
            # metacarpal (the little finger hangs on the fourth metacarpal)
            chain = [int(model.body_parentid[chain[0]])] + chain
            dirs = []
            for k, bid in enumerate(chain):
                if k + 1 < len(chain):
                    v = data.xpos[chain[k + 1]] - data.xpos[bid]
                else:
                    v = data.xmat[bid].reshape(3, 3) @ model.body_pos[bid]
                dirs.append(v / np.linalg.norm(v))
            for k in (1, 2, 3):
                p_, c_ = dirs[k - 1], dirs[k]
                ang = float(np.degrees(np.arctan2(np.cross(p_, c_) @ across, p_ @ c_)))
                # sign chosen so the rest pose (Anny's half-closed hand) reads positive (rest pose: smallest of the four fingers +19.6 deg)
                ang = ang if s == ".L" else -ang
                key = f"finger{f}-{k}{s}"
                fneg_v = ang
                fmin = fneg_v if fmin is None else min(fmin, fneg_v)
                if fneg_v < 0:
                    fneg[key] = round(fneg_v, 1)
    return dict(over=over, near=near, finger_min_deg=None if fmin is None else round(fmin, 1), finger_neg=fneg)
