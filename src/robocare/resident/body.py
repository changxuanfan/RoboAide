"""The resident as a passive physical body (parameters and their sources in src/robocare/resident/data/body.yaml).

    mass        body.yaml mass_kg split over the segments (de Leva 1996 x the age correction of body.yaml), within a segment by collision volume;
                centre of mass and inertia of every bone from its own collision shapes, limb segments moved to anthropometric COM and
                radius of gyration
    collision   the fitted capsules and ellipsoids of src/robocare/resident/contact_body.py, contact parameters from body.yaml (contact)
                (contact_body.apply_contact: time-constant tissue contact, self-collision by body class)
    joints      the single-axis joints of src/robocare/resident/joints.py: range, limit softness, stiffness, couplings are in the MJCF and
                handled by the engine; Body scales the stiffness (tone_scale, posture tone), sets the spring zero points (from the published
                opening, or target + offset) and the damping (damping ratio x per-axis effective inertia)

Use:
    contact_body.install(human) before building the model; after building and posing
        body = Body(model, data, human=human)          # posture="semi" etc. names the opening; "auto" recognises it
        every physics step: body.physics_step()        # = mj_step1, contact_body.friction_reference, mj_step2, body.step()
    Calibration helpers include calibrate and calibrate_here.
"""

import os
import weakref

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from robocare.paths import CACHE, PACKAGE
from robocare.physics import contacts
from robocare.physics.materials import spring_damping
from robocare.resident.joints import _side

BODY_YAML = os.path.join(PACKAGE, "resident", "data", "body.yaml")
# body mass always comes from body.yaml mass_kg; None is the default of assign_mass so that it never overrides body.yaml
MASS = None
_CFG = None
_BODIES = weakref.WeakValueDictionary()  # The scene owns the body and its physics state.


def config(path=BODY_YAML):
    global _CFG
    if _CFG is None or path != BODY_YAML:
        import yaml

        cfg = yaml.safe_load(open(path))
        if path != BODY_YAML:
            return cfg
        _CFG = cfg
    return _CFG


def _match(bone, prefixes):
    return any(bone == p or bone.startswith(p) for p in prefixes)


# ---------------------------------------------------------------- mass
def _geom_volume_samples(model, geoms, n=6000, seed=0):
    """Uniform random points in the union of one bone's collision geoms (body-local coordinates)."""
    from .contact_body import sd_capsule, sd_ellipsoid_approx

    prims = []
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in geoms:
        p, Rm, s = model.geom_pos[g], R.from_quat(model.geom_quat[g], scalar_first=True).as_matrix(), model.geom_size[g]
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            a, b, r = p - Rm[:, 2] * s[1], p + Rm[:, 2] * s[1], s[0]
            prims.append(("c", a, b, r))
            lo, hi = np.minimum(lo, np.minimum(a, b) - r), np.maximum(hi, np.maximum(a, b) + r)
        elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            prims.append(("e", p, Rm, s.copy()))
            ext = np.abs(Rm) @ s
            lo, hi = np.minimum(lo, p - ext), np.maximum(hi, p + ext)
        elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
            prims.append(("c", p, p, s[0]))
            lo, hi = np.minimum(lo, p - s[0]), np.maximum(hi, p + s[0])
    if not prims:
        return None, 0.0
    rng = np.random.default_rng(seed)
    P = rng.uniform(lo, hi, size=(n, 3))
    inside = np.zeros(n, bool)
    for k in prims:
        if k[0] == "c":
            inside |= sd_capsule(P, k[1], k[2], k[3]) < 0
        else:
            inside |= sd_ellipsoid_approx(P, k[1], k[2], k[3]) < 0
    vol = float(np.prod(hi - lo) * inside.mean())
    return P[inside], vol


def _mass_props(points, mass):
    c = points.mean(0)
    X = points - c
    I = mass * (np.eye(3) * (X * X).sum(1).mean() - (X.T @ X) / len(X))
    w, V = np.linalg.eigh(I)
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1
    return c, np.maximum(w, 1e-7), R.from_matrix(V).as_quat(scalar_first=True)


def _rest_pos(model, b):
    """Position of a body origin in the rest pose (all body frames aligned with the world; body_pos summed along the chain)."""
    p = np.zeros(3)
    while b > 0:
        p += model.body_pos[b]
        b = model.body_parentid[b]
    return p


def _seg_frame(model, prefix, side, c):
    """The segment frame described by the com field of segments (rest coordinates): prox, dist (proximal and distal points), L
    (segment length), long (longitudinal axis), ap (anterior-posterior axis, pointing forward), ml (medial-lateral axis, pointing
    laterally).
    limb: long points from the distal joint to the proximal joint, ap = forward (-y) orthogonalized, ml = lateral (sign by side);
    foot: long = horizontal direction ankle -> metatarsophalangeal joint (forward), ap = sole normal (up)."""
    prox = _rest_pos(model, model.body(prefix + c["proximal"] + side).id)
    d = c["distal"]
    if d.startswith("cap:"):  # foot: the forward end of the foot capsule (heel -> second toe root)
        g = model.geom(f"{prefix}cap_{d[4:]}{side}").id
        ax = R.from_quat(model.geom_quat[g], scalar_first=True).apply([0, 0, 1.0])
        ends = [model.geom_pos[g] + k * model.geom_size[g][1] * ax for k in (1, -1)]
        dist = _rest_pos(model, model.geom_bodyid[g]) + min(ends, key=lambda e: e[1])
    else:
        dist = _rest_pos(model, model.body(prefix + d + side).id)
    L = float(np.linalg.norm(dist - prox))
    lat_sign = 1.0 if side == ".R" else -1.0
    if c.get("frame", "limb") == "foot":
        up = np.array([0, 0, 1.0])
        fwd = dist - prox
        fwd = fwd - (fwd @ up) * up
        fwd /= np.linalg.norm(fwd)
        # cross(forward, up) points right; negated on the left = lateral
        return dict(prox=prox, dist=dist, L=L, long=fwd, ap=up, ml=np.cross(fwd, up) * lat_sign)
    y = (prox - dist) / L
    fwd = np.array([0, -1.0, 0])  # -y in rest coordinates is the person's front
    x = fwd - (fwd @ y) * y
    x /= np.linalg.norm(x)
    return dict(
        prox=prox, dist=dist, L=L, long=y, ap=x, ml=np.cross(x, y) * lat_sign
    )  # cross(forward, up) points right


def _com_target(model, prefix, side, c):
    """com field of segments -> target position of the segment's combined centre of mass (rest coordinates). Segment frames follow
    Dumas 2007 (see _seg_frame).
    limb: proximal + L*(-along*long + ant*front + lat*lateral); foot: ankle + L*(fwd*front + up*up + lat*lateral)."""
    f = _seg_frame(model, prefix, side, c)
    if c.get("frame", "limb") == "foot":
        return f["prox"] + f["L"] * (c["fwd"] * f["long"] + c["up"] * f["ap"] + c["lat"] * f["ml"])
    return f["prox"] + f["L"] * (-c["along"] * f["long"] + c["ant"] * f["ap"] + c["lat"] * f["ml"])


def _geom_extent(model, geoms, u):
    """Total length of several collision geoms (capsules, ellipsoids, spheres) along direction u (rest coordinates; exact geometry,
    no sampling)."""
    lo, hi = np.inf, -np.inf
    for g in geoms:
        p = _rest_pos(model, model.geom_bodyid[g]) + model.geom_pos[g]
        Rm, sz = R.from_quat(model.geom_quat[g], scalar_first=True).as_matrix(), model.geom_size[g]
        t = model.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            c, h = p @ u, abs(Rm[:, 2] @ u) * sz[1] + sz[0]
        elif t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            c, h = p @ u, float(np.sqrt(np.sum((sz * (Rm.T @ u)) ** 2)))
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            c, h = p @ u, sz[0]
        else:
            continue
        lo, hi = min(lo, c - h), max(hi, c + h)
    return float(hi - lo)


GYRATION_CLAMPED = []  # bodies whose scaled inertia broke the triangle inequality and was clamped (reset by every assign_mass call)


def _seg_inertia(model, members, com):
    """Inertia tensor of the whole segment about its combined centre of mass (rest coordinates): each member's inertia about its own
    centre of mass + parallel-axis terms."""
    I = np.zeros((3, 3))
    for b in members:
        Rm = R.from_quat(model.body_iquat[b], scalar_first=True).as_matrix()
        r = _rest_pos(model, b) + model.body_ipos[b] - com
        I += Rm @ np.diag(model.body_inertia[b]) @ Rm.T + model.body_mass[b] * (np.eye(3) * (r @ r) - np.outer(r, r))
    return I


def _scale_gyration(model, members, prefix, side, c, geoms_by_body):
    """Scale the segment's radii of gyration about its combined centre of mass to c["gyration"] = [sagittal (anterior-posterior),
    transverse (medial-lateral), longitudinal] (fractions of the gyration length).
    Segment frame S = [ap, ml, long]; each member's inertia about its own centre of mass is transformed by congruence D*I*D in the
    segment frame (D = diag(sqrt(f)): each diagonal element times f, still positive definite); the combined radii are checked again
    and the loop repeats until the error is < 0.5% (at most 6 times). gyration_length: joints = segment length (the same end points
    as the centre of mass); extent = length of the collision geoms along the long axis (exact geometry; foot: de Leva's foot length
    is heel to toe tip). Returns (target, result) radii of gyration."""
    f = _seg_frame(model, prefix, side, c)
    S = np.stack([f["ap"], f["ml"], f["long"]], 1)
    if c.get("gyration_length", "joints") == "extent":
        Lg = _geom_extent(model, [g for b in members for g in geoms_by_body.get(b, [])], f["long"])
    else:
        Lg = f["L"]
    msum = sum(model.body_mass[b] for b in members)
    target = np.asarray(c["gyration"], float) * Lg
    for _ in range(6):
        com = sum(model.body_mass[b] * (_rest_pos(model, b) + model.body_ipos[b]) for b in members) / msum
        Is = S.T @ _seg_inertia(model, members, com) @ S
        rg = np.sqrt(np.diag(Is) / msum)
        if np.all(np.abs(rg / target - 1) < 0.005):
            break
        D = np.diag(target / rg)  # congruence: each diagonal element times (r_target / r_now)^2
        for b in members:
            Rm = R.from_quat(model.body_iquat[b], scalar_first=True).as_matrix()
            Ib = S.T @ (Rm @ np.diag(model.body_inertia[b]) @ Rm.T) @ S
            Ib = S @ (D @ Ib @ D) @ S.T
            w, V = np.linalg.eigh((Ib + Ib.T) / 2)
            if np.linalg.det(V) < 0:
                V[:, 2] *= -1
            # triangle inequality (checked by MuJoCo at compile time, not when body_inertia is changed at run time, so ensured here)
            for k in range(3):
                o = [w[j] for j in range(3) if j != k]
                if w[k] > o[0] + o[1]:
                    GYRATION_CLAMPED.append((model.body(b).name, k, float(w[k]), float(o[0] + o[1])))
                    w[k] = o[0] + o[1]
            model.body_inertia[b] = np.maximum(w, 1e-7)
            model.body_iquat[b] = R.from_matrix(V).as_quat(scalar_first=True)
    com = sum(model.body_mass[b] * (_rest_pos(model, b) + model.body_ipos[b]) for b in members) / msum
    rg = np.sqrt(np.diag(S.T @ _seg_inertia(model, members, com) @ S) / msum)
    return target / Lg, rg / Lg


def bone_seed(name):
    """Keep the shape sampling independent of IDs assigned to other objects."""
    import zlib

    return zlib.crc32(name.encode("utf-8"))


def assign_mass(model, bodies, geoms_by_body, prefix, mass=MASS, cfg=None):
    """Distribute the mass by the segments of body.yaml, centre of mass and inertia by collision volume. Returns {bone: mass}."""
    cfg = cfg or config()
    mass = mass or cfg["mass_kg"]  # not given: taken from body.yaml
    segs = cfg["segments"]
    total_frac = sum(s["fraction"] * (2 if s.get("per_side") else 1) for s in segs.values())
    names = {b: model.body(b).name[len(prefix) :] for b in bodies}
    samples = {b: _geom_volume_samples(model, geoms_by_body.get(b, []), seed=bone_seed(names[b])) for b in bodies}
    GYRATION_CLAMPED.clear()
    out = {}
    for seg, s in segs.items():
        sides = (".L", ".R") if s.get("per_side") else ("",)
        for side in sides:
            members = [b for b in bodies if _match(names[b], s["bones"]) and (_side(names[b]) == side or not side)]
            seg_mass = mass * s["fraction"] / total_frac
            vols = {b: samples[b][1] for b in members}
            fixed = [b for b in members if vols[b] <= 0]
            # bones without collision geoms (clavicle, shoulder; with the fallback capsules also metacarpals and phalanges) get min_kg
            # each, but together no more than half of the segment
            each = min(cfg.get("min_kg", 0.05), 0.5 * seg_mass / len(fixed)) if fixed else 0.0
            rest = seg_mass - each * len(fixed)
            vsum = sum(v for v in vols.values() if v > 0)
            for b in members:
                mb = each if vols[b] <= 0 or vsum <= 0 else rest * vols[b] / vsum
                if vsum <= 0:
                    mb = seg_mass / len(members)
                model.body_mass[b] = mb
                pts = samples[b][0]
                if pts is not None and len(pts) > 50:
                    c, I, q = _mass_props(pts, mb)
                    model.body_ipos[b], model.body_inertia[b], model.body_iquat[b] = c, I, q
                else:
                    model.body_ipos[b] = 0
                    model.body_iquat[b] = [1, 0, 0, 0]
                    model.body_inertia[b] = [mb * 0.02**2 * 0.4] * 3
                out[names[b]] = mb
            # The combined centre of mass of each limb segment is moved to its anthropometric position (the com field of segments),
            # by shifting only the body_ipos of the members; the mass split and the inertia about each centre of mass stay.
            if s.get("com") and members:
                tgt = _com_target(model, prefix, side, s["com"])
                msum = sum(model.body_mass[b] for b in members)
                cur = sum(model.body_mass[b] * (_rest_pos(model, b) + model.body_ipos[b]) for b in members) / msum
                for b in members:
                    model.body_ipos[b] = model.body_ipos[b] + (tgt - cur)
                # inertia about the combined centre of mass scaled to de Leva's radii of gyration
                if s["com"].get("gyration"):
                    _scale_gyration(model, members, prefix, side, s["com"], geoms_by_body)
    missing = [names[b] for b in bodies if names[b] not in out]
    if missing:
        raise ValueError(f"the segments of body.yaml do not cover these bones: {missing}")
    return out


def _qexp(v):
    """Rotation vector(s) -> unit quaternion(s) (w, x, y, z), row-wise."""
    a = np.linalg.norm(v, axis=-1, keepdims=True)
    ax = np.where(a > 1e-12, v / np.maximum(a, 1e-12), 0.0)
    return np.concatenate([np.cos(a / 2), ax * np.sin(a / 2)], -1)


# ---------------------------------------------------------------- body
class Body:
    """The dynamic resident. The constructor modifies model in place (mass, inertia, tone, collision); the pose is unchanged. Call
    step() after every step."""

    def __init__(
        self, model, data, human=None, prefix=None, mass=None, posture="auto", tone_scale=1.0, cfg=None, openings=None
    ):
        self.m, self.d = model, data
        self.openings = openings  # the scene's published openings file (joints.opening_if_at), or None
        self.prefix = prefix if prefix is not None else (human.prefix if human is not None else "p_")
        self.cfg = cfg or config()
        P = self.prefix
        root = model.body(P + "root").id
        self.bodies = [b for b in range(model.nbody) if model.body_rootid[b] == model.body_rootid[root]]
        from .contact_body import geoms_of

        self.geoms = geoms_of(model, P)  # the fitted collision geoms
        if not self.geoms:
            raise RuntimeError(
                f"the model has no fitted collision geoms for the body {P!r} (contact_body.install was not applied)"
            )
        by_body = {}
        for g in self.geoms:
            by_body.setdefault(int(model.geom_bodyid[g]), []).append(g)
        self.masses = assign_mass(model, self.bodies, by_body, P, mass or self.cfg["mass_kg"], self.cfg)
        # the framework gives every DOF of the resident 2000 armature when robots are attached (so a kinematic resident acts like a wall);
        # zero it on the root joint
        rj = model.body_jntadr[root]
        if rj >= 0:
            rd = model.jnt_dofadr[rj]
            model.dof_armature[rd : rd + 6] = 0.0
        self.total_mass = float(sum(self.masses.values()))
        self._contact_params()
        self.target = {}  # bone -> spring target angles (filled by _setup_hinges)
        self.posture = self._pick_posture(posture)
        # joints this posture must actively hold (the hips when sitting) use the posture tone
        over = (self.cfg.get("posture_tone") or {}).get(self.posture) or {}
        self._setup_hinges(human, tone_scale, over)
        self.set_spring(self.posture)
        keep = data.qpos.copy(), data.qvel.copy(), data.act.copy() if model.na else None
        # uses data for scratch computations and changes the pose: qpos, qvel saved and restored around it
        from robocare.physics import drag  # re-masks the air-drag rows setConst recomputes

        drag.set_const(model, data)
        data.qpos[:], data.qvel[:] = keep[0], keep[1]
        if model.na:
            data.act[:] = keep[2]
        mujoco.mj_forward(model, data)
        self._damping()
        # Range of motion, couplings and passive resistance are in the MJCF (the joints.yaml definition table) and handled by the
        # engine: Body adds no Python rebound and writes no qfrc_applied
        self._tree = int(model.body_treeid[self.bodies[0]])  # the resident's kinematic tree (for the sleep check)
        self._setup_blend(human)
        self.update_shape(force=True)
        mujoco.mj_forward(model, data)
        _BODIES[id(model)] = self

    # ---- parameters
    def _contact_params(self):
        # every geom: the "skin" material's friction and contact class (materials: contact="tissue"); contact_body.apply_contact
        # (via grip_contact below) then sets the fitted blocks' collision bits and self-collision classes
        from robocare.physics.materials import MATERIALS, contact_class, contact_of

        mat = MATERIALS["skin"]
        cls = contact_class(contact_of("skin"))
        solref = [float(x) for x in cls["solref"].split()]
        solimp = [float(x) for x in cls["solimp"].split()]
        for g in self.geoms:
            self.m.geom_contype[g] = 0  # no collisions among his own geoms
            self.m.geom_conaffinity[g] = 1
            self.m.geom_friction[g] = (mat["mu"], mat["tors"], mat["roll"])
            self.m.geom_solref[g] = solref
            self.m.geom_solimp[g] = solimp
            self.m.geom_condim[g] = 3
        # Palm pads and fingertips get condim 4 (torsional friction; everything was set to condim 3 above, so this comes after);
        # then the tissue contact (contact_body.apply_contact): the bits for contact with other things and the self-collision classes
        # and bits
        from .contact_body import grip_contact

        self.n_grip = grip_contact(self.m, self.prefix)

    def _damping(self):
        """Damping c = 2*zeta*sqrt(k*I), with I of each axis the diagonal element of the current mass matrix (effective inertia)."""
        m, d = self.m, self.d
        zeta = self.cfg["damping_ratio"]
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        self.inertia = {}
        from . import joints

        spec_bones = joints.load_spec().get("bones") or {}
        for name, qi, di, k in self.hinges:  # each axis by its own effective inertia
            I = np.diag(M)[di].copy()
            self.inertia[name] = I
            # damping ratio from damping.ratio of this axis in the definition table (fingers have 3, overdamped); otherwise the
            # damping_ratio of body.yaml (every other part has 0.7 = the default)
            ax = (spec_bones.get(name[:-2] if _side(name) else name) or {}).get("axes", [])
            z = (
                np.array(
                    [
                        float((a.get("damping") or {}).get("ratio") or zeta)
                        if isinstance(a.get("damping"), dict)
                        else zeta
                        for a in ax
                    ]
                )
                if len(ax) == len(di)
                else zeta
            )
            m.dof_damping[di] = spring_damping(2 * z * np.sqrt(k * I), k, m.opt.timestep)  # less the step's k·dt

    # ---- joints (src/robocare/resident/joints.py): single-axis joints and welded bones
    # Range, limit softness, tone and couplings are in the MJCF (the joints.yaml definition table) and handled by the engine: no
    # Python rebound here, no qfrc_applied.
    # Body does three things: scales the stiffness by tone_scale / posture_tone, records the target angles (spring zero = target +
    # offset, offsets per axis), and sets damping by each axis's effective inertia.
    # id(model) -> stiffness of the definition table (tone_scale always multiplies from it, so building Body twice does not apply it twice)
    _K0 = {}

    def _setup_hinges(self, human, tone_scale, over):
        m, P = self.m, self.prefix
        root = m.body(P + "root").id
        HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)
        hb = [
            b
            for b in self.bodies
            if b != root
            and m.body(b).name.startswith(P)
            and (m.body_jntnum[b] == 0 or int(m.jnt_type[m.body_jntadr[b]]) == HINGE)
        ]
        self.hinges, self.fixed, self.jio = [], [], None
        if not hb:
            return
        from . import joints

        self.jio = joints.JointIO(human, m, self.d, P)
        op = getattr(human, "_opening", None) if human is not None else None
        # the opening left on human belongs to another posture (e.g. a lying task where the posture layer precomputed semi nodes and
        # _opening still points to semi.json): ignore it and recognise the current posture
        if op and isinstance(self.posture, str) and op.get("state") not in (None, self.posture):
            op = None
        # no opening from the human but the body sits in this posture's opening of the scene's file: use its spring zeros anyway
        if not op and self.openings and isinstance(self.posture, str):
            op = joints.opening_if_at(self.jio, self.posture, self.openings)
        # kept when the spring zeros come from the opening file (settle2.settle_in_scene's from_opening uses it by default)
        self.v2_opening = op or None
        # opening produced by settling (joints.apply_opening): spring zeros from the file, not the per-posture offsets of body.yaml
        if op:
            self.cfg = dict(self.cfg, posture_offsets={})
        k0 = Body._K0.setdefault(id(m), m.jnt_stiffness.copy())
        # scaled by opening posture (trunk: lying, semi x 0.15)
        pscale = (joints.load_spec().get("posture_tone_scale") or {}).get(self.posture, {})
        for name in self.jio.order:
            e = self.jio.bones[name]
            if e["kind"] == "fixed":
                self.fixed.append(name)
                continue
            if e["kind"] != "hinge":
                continue
            jids = np.array(e["jids"])
            base = name[:-2] if _side(name) else name
            k = (
                np.full(len(jids), float(over[base])) if base in over else k0[jids] * float(pscale.get(base, 1.0))
            ) * tone_scale
            m.jnt_stiffness[jids] = k
            self.hinges.append((name, np.array(e["qidx"]), np.array(e["didx"]), k))
            self.target[name] = self.d.qpos[e["qidx"]].copy()
            if op and name in op["spring"]:
                self.target[name] = np.asarray(op["spring"][name], float).copy()

    def _hinge_offset(self, name, off):
        """Offset of a single-axis joint (per axis, radians). off is either a per-axis vector or a 3-D rotation vector from body.yaml
        posture_offsets (child frame), which is then projected onto the axes."""
        e = self.jio.bones[name]
        n = len(e["qidx"])
        if off is None:
            return np.zeros(n)
        off = np.asarray(off, float)
        if off.shape == (n,):
            return off
        from . import joints

        q = joints.qmul(joints.quat_of(e["axes"], e["refs"], self.target[name]), _qexp(off[None])[0])
        return self.jio.angles_from_quat(name, q, init=self.target[name])[0] - self.target[name]

    def joint_names(self):
        """Bone names of the single-axis joints (welded ones are not included)."""
        return [h[0] for h in self.hinges]

    def retarget(self, names=None):
        """Set the target pose of these joints (default: all) to the current pose and reset the springs with the current offsets.
        Returns the names changed."""
        names = set(self.joint_names() if names is None else names)
        done = []
        for name, qi, _, _ in self.hinges:
            if name in names:
                self.target[name] = self.d.qpos[qi].copy()
                done.append(name)
        self.set_spring(offsets=self.offsets)
        return done

    def _pick_posture(self, posture):
        offsets = self.cfg.get("posture_offsets") or {}
        self.posture_unknown = False
        # posture given: use the name even without calibrated offsets (posture_tone still applies)
        if posture != "auto":
            return posture
        best, best_err = None, np.radians(8.0)
        closest = None
        self.posture_unknown = False
        # compare each bone's parent->child rotation with the target quaternions stored in body.yaml posture_offsets
        io = None
        for name, cal in offsets.items():
            errs = []
            for j, q in cal["target"].items():
                if j.startswith(("finger", "metacarpal")):
                    # the hand shape has nothing to do with the posture (the relaxed hand differs a lot from the stored one and would
                    # mislead the match)
                    continue
                if mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, self.prefix + j) >= 0:
                    if io is None:
                        from . import joints

                        io = joints.JointIO(None, self.m, self.d, self.prefix)
                    if j in io.bones:
                        dq = np.zeros(3)
                        mujoco.mju_subQuat(dq, np.asarray(q, float), io.get_quat(j))
                        errs.append(np.linalg.norm(dq))
            if errs and np.mean(errs) < best_err:
                best, best_err = name, float(np.mean(errs))
            if errs and (closest is None or np.mean(errs) < closest[1]):
                closest = (name, float(np.mean(errs)))
        # an unrecognised posture must not pass silently: a tagged warning, and a flag on Body that makes tests fail
        if best is None:
            import warnings

            msg = (
                f'POSTURE_UNKNOWN: posture="auto" found no opening posture (closest {closest[0] if closest else None}, mean diff '
                f"{np.degrees(closest[1]) if closest else float('nan'):.1f} deg); pass posture explicitly where a state name is known"
            )
            warnings.warn(msg, stacklevel=2)
            print(msg, flush=True)
            self.posture_unknown = True
        return best

    def set_spring(self, posture=None, offsets=None):
        """Spring equilibrium = current target pose (x) exp(offset). offsets gives {joint: rotation vector} directly; otherwise the
        calibrated offsets of body.yaml for posture."""
        if offsets is None:
            cal = (self.cfg.get("posture_offsets") or {}).get(posture) if posture else None
            offsets = cal["offsets"] if cal else {}
        self.offsets = {k: np.asarray(v, float) for k, v in offsets.items()}
        # qpos_spring = target angle + offset (per axis), clamped to the range of motion
        for name, qi, _, _ in self.hinges:
            # (on low-tone axes, the legs, calibration drives offsets several times beyond the range; a spring zero outside the range means
            # nothing)
            e = self.jio.bones[name]
            self.m.qpos_spring[qi] = np.clip(
                self.target[name] + self._hinge_offset(name, self.offsets.get(name)),
                e["ranges"][:, 0],
                e["ranges"][:, 1],
            )
        # what follows the spring zeros (zeros of the trunk's coupling tendons etc., joints.register_spring_hook)
        if self.hinges:
            from . import joints

            joints.run_spring_hooks(self.m, self.prefix)

    # ---- continuous blending of the sitting collision geoms (contact_body.fit_sit)
    def _setup_blend(self, human):
        from . import contact_body

        self._blend, self._w = [], {}
        if human is not None and getattr(human, "_contact_body_sit", None):
            rest, sit = human._contact_body, human._contact_body_sit
        else:
            rest, sit = contact_body._INSTALLED.get(self.prefix, ({}, {}))
        if not sit:
            return
        names = {mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g): g for g in self.geoms}
        for bone, ps in sit.items():
            for k, (a, b) in enumerate(zip(rest[bone], ps)):
                g = names.get(f"{self.prefix}col_{bone}_{k}")
                if g is not None:
                    self._blend.append((g, bone, contact_body.compiled(a), contact_body.compiled(b)))
                    if hasattr(self.m, "geom_sameframe"):
                        # Geoms whose compiled pose coincides with the body (small spheres of the rest set) are marked "same frame as
                        # the body" and their own pose is skipped in kinematics; to change the pose at run time this flag must be
                        # cleared, otherwise a changed geom_quat has no effect
                        self.m.geom_sameframe[g] = 0
        if self._blend:
            # Slerp with two keyframes is one rotation followed by a fraction of
            # the relative rotation. All endpoints are fixed for this body.
            ids, _, start, end = zip(*self._blend)
            # _setup_blend emits one contiguous run per bone. Each normal
            # update starts from equal weights within that run. A checkpoint
            # with different weights must retain per-geom threshold checks.
            self._blend_runs = []
            self._uniform_blend = False
            for i, (_, bone, _, _) in enumerate(self._blend):
                if not i or self._blend[i - 1][1] != bone:
                    self._blend_runs.append((i, bone))
            self._blend_ids = np.asarray(ids)
            self._blend_start = R.from_quat([a[1] for a in start], scalar_first=True)
            finish = R.from_quat([b[1] for b in end], scalar_first=True)
            self._blend_rotation = (self._blend_start.inv() * finish).as_rotvec()
            self._blend_linear = [
                (np.array([a[j] for a in start]), np.array([b[j] for b in end]))
                for j in (0, 2, 3, 4)  # position, size, bounding radius and AABB
            ]
        self._hips, self._knees, self._elbows = {}, {}, {}  # for the flexed-elbow set
        for name, qi, _d, _k in self.hinges:  # hips, knees, elbows use the flexion axis (contact_body.HingeFlex)
            nm = list(self.jio.dof_names(name))
            tab = {"upperleg01": self._hips, "lowerleg01": self._knees, "lowerarm01": self._elbows}.get(name[:-2])
            if tab is not None and "flex" in nm:
                tab[name[-1]] = contact_body.HingeFlex(name, qi[nm.index("flex")])

    def sit_weights(self):
        """{bone: w}: each thigh by its own hip flexion, pelvis and lower trunk by the mean of both sides, lower legs by knee
        flexion."""
        from .contact_body import blend_weight, elbow_weight, joint_flex_deg, knee_weight

        d = self.d
        flex = {}
        for side, lim in self._hips.items():  # flexion angles always come from contact_body.joint_flex_deg
            flex[side] = joint_flex_deg(lim, d.qpos)
        w = {f"upperleg01.{s}": blend_weight(f) for s, f in flex.items()}
        mean = blend_weight(sum(flex.values()) / len(flex)) if flex else 0.0
        w["root"] = w["spine05"] = w["spine03"] = mean  # spine03: the belly skin also deforms when sitting down
        for side, lim in self._knees.items():  # lower legs by knee flexion
            # the knee has its own thresholds (knee flexion is 62 deg in the wheelchair; the hip's 48-66 deg would blend only to 0.87)
            w[f"lowerleg01.{side}"] = knee_weight(joint_flex_deg(lim, d.qpos))
        for side, lim in getattr(self, "_elbows", {}).items():  # upper arm and forearm by elbow flexion
            w[f"upperarm01.{side}"] = w[f"lowerarm01.{side}"] = elbow_weight(joint_flex_deg(lim, d.qpos))
        return w

    def update_shape(self, force=False, saved=None):
        """Move the collision geoms of pelvis, lower trunk and thighs to the positions for the current hip flexion. Does nothing while
        the hip angles do not change. A checkpoint replays the exact weights last written to the model: the threshold below
        can leave them slightly different from the weights calculated from the current joint angles."""
        if not self._blend:
            return
        w = self.sit_weights() if saved is None else None
        m = self.m
        changed, weights = [], []
        if saved is None and self._uniform_blend:
            for k, (start, bone) in enumerate(self._blend_runs):
                wb = w.get(bone, 0.0)
                if not force and abs(wb - self._w[self._blend[start][0]]) < 1e-4:
                    continue
                stop = self._blend_runs[k + 1][0] if k + 1 < len(self._blend_runs) else len(self._blend)
                changed.extend(range(start, stop))
                weights.extend([wb] * (stop - start))
        else:
            for i, (g, bone, _, _) in enumerate(self._blend):
                wb = w.get(bone, 0.0) if saved is None else saved[g]
                if saved is not None and not 0 <= wb <= 1:
                    raise ValueError("blend weights must lie in [0, 1]")
                if not force and abs(wb - self._w.get(g, -1.0)) < 1e-4:
                    continue
                changed.append(i)
                weights.append(wb)
        if changed:
            ids = self._blend_ids[changed]
            t = np.asarray(weights)[:, None]
            turn = R.from_rotvec(t * self._blend_rotation[changed])
            m.geom_quat[ids] = (self._blend_start[changed] * turn).as_quat(scalar_first=True)
            fields = (m.geom_pos, m.geom_size, m.geom_rbound, m.geom_aabb)
            for field, (a, b) in zip(fields, self._blend_linear):
                u = t[:, 0] if field.ndim == 1 else t
                field[ids] = (1 - u) * a[changed] + u * b[changed]
            self._w.update(zip(ids.tolist(), weights))
            if saved is not None or not self._uniform_blend:
                self._uniform_blend = all(
                    self._w[g] == self._w[self._blend[i - 1][0]]
                    for i, (g, bone, _, _) in enumerate(self._blend)
                    if i and self._blend[i - 1][1] == bone
                )
        from .contact_body import sync_proxies

        sync_proxies(m)  # the self-collision proxies follow the sitting blend

    # ---- every step
    def physics_step(self, n=1):
        """Take n physics steps: mj_step1 -> contact_body.friction_reference (contacts involving the resident get the standard hard
        reference for the friction direction) -> mj_step2 -> step(). Replaces "mujoco.mj_step(model, data); body.step()". Changing
        contact parameters after step1 only takes effect with the discrete integrator (world.PHYSICS defaults to discrete)."""
        from robocare.physics import step as sim_contact

        from .contact_body import friction_reference

        # not registered twice; the room-wide step function (with the friction cap) calls it between step1 and step2
        sim_contact.register_contact_hook(friction_reference)
        m, d = self.m, self.d
        for _ in range(n):
            sim_contact.step(m, d)
            self.step()

    def step(self):
        """Update the posture-dependent collision geometry after each awake step."""
        if not self._asleep():
            self.update_shape()

    def _asleep(self):
        """Whether the resident's tree is asleep now (sleep enabled and d.tree_asleep[tree] >= 0; MuJoCo 4: < 0 = awake)."""
        if not (self.m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_SLEEP)):
            return False
        return int(self.d.tree_asleep[self._tree]) >= 0

    def rom_report(self, qpos=None):
        """Each joint's current per-axis angles (degrees; qpos is the anatomical angle) and whether it is within its range of motion
        (range = the MJCF range)."""
        qpos = self.d.qpos if qpos is None else qpos
        out = {}
        for name, qi, _, _ in self.hinges:
            e = self.jio.bones[name]
            v = qpos[qi]
            rec = {ax: round(float(np.degrees(x)), 1) for ax, x in zip(e["names"], v)}
            rec["within"] = bool(np.all((v >= e["ranges"][:, 0] - 1e-6) & (v <= e["ranges"][:, 1] + 1e-6)))
            out[name] = rec
        return out


def body_of(model):
    return _BODIES.get(id(model))


# ---------------------------------------------------------------- posture calibration
def calibrate(
    body,
    advance,
    seconds=1.5,
    iters=5,
    gain=1.0,
    track=("root", "head", "wrist.L", "wrist.R", "foot.L", "foot.R"),
    pin_root=True,
):
    """Iterate the spring offsets in the current scene: release the
    resident from the opening pose for `seconds`, measure where every joint ends up, add the deviation back to its offset, iters times.
    advance() takes one physics step (including body.step() and whatever the scene needs). Returns (offsets {joint: per-axis vector}, log).
    The whole data is restored to the opening state before every round. pin_root: the pelvis is pinned to its opening pose (written back
    every step) so only the joints find their balance under gravity and support.
    Low-tone axes (LOW_TONE_K, LOW_TONE_BONES: legs, hand) are not pushed: first the body is released with the pelvis free for `seconds`,
    their zero point is the settled angle, and the other joints are then calibrated with the pelvis and those axes pinned there."""
    m, d = body.m, body.d
    j = m.body_jntadr[m.body(body.prefix + "root").id]
    ra, rv = m.jnt_qposadr[j], m.jnt_dofadr[j]
    root_q = d.qpos[ra : ra + 7].copy()
    # the original step without the pinned pelvis (the legs are first settled with it)
    advance_free = advance
    if pin_root:
        step = advance

        def advance():
            step()
            d.qpos[ra : ra + 7] = root_q
            d.qvel[rv : rv + 6] = 0

    snap = mujoco.MjData(m)
    mujoco.mj_copyData(snap, m, d)
    P = body.prefix
    ids = {k: m.body(P + k).id for k in track}
    p0 = {k: d.xpos[b].copy() for k, b in ids.items()}
    # continue from the current offsets (per axis); iters=0 only verifies once
    offsets = {n: body._hinge_offset(n, body.offsets.get(n)) for n, qi, _, _ in body.hinges}
    log = []
    lowmask, settled = {}, {}
    steps = int(round(seconds / m.opt.timestep))
    # Low-tone axes (legs, hands): first release for `seconds` without pinning the pelvis so they settle (with the pelvis pinned,
    # writing its pose and velocity back each step is an impulse per step, and leg springs of only 1-4 N*m/rad get slowly "lifted"
    # off the bed: measured lying for 1 s, the knee rises 13 cm and the hip flexes to 25 deg); their zero is the settled angle.
    # The other joints are then calibrated with the pelvis pinned and these axes pinned at their settled angles (they are left out of
    # the "stays in the opening posture" judgement; settled angles and deviations are recorded separately).
    low_rec, low_out, tv, leg_q, leg_x = {}, [], [], np.zeros(0, int), np.zeros(0)
    low_bones = [
        (n, qi, k)
        for n, qi, _d, k in body.hinges
        if n.startswith(LOW_TONE_BONES) and np.any(np.asarray(k) < LOW_TONE_K)
    ]
    if low_bones:
        mujoco.mj_copyData(d, m, snap)
        body.set_spring(offsets=offsets)
        mujoco.mj_forward(m, d)
        for _ in range(steps):
            advance_free()
        mujoco.mj_forward(m, d)
        lq, lx = [], []
        for name, qi, k in low_bones:
            low = np.asarray(k) < LOW_TONE_K
            e = body.jio.bones[name]
            x = d.qpos[qi].copy()
            low_rec[name] = {
                e["names"][j]: dict(
                    settled_deg=round(float(np.degrees(x[j])), 2),
                    dev_deg=round(float(np.degrees(x[j] - body.target[name][j])), 2),
                )
                for j in np.nonzero(low)[0]
            }
            low_out += [
                f"{name}_{e['names'][j]}"
                for j in np.nonzero(low)[0]
                if not (e["ranges"][j, 0] - 1e-3 <= x[j] <= e["ranges"][j, 1] + 1e-3)
            ]
            lowmask[name], settled[name] = low, x
            offsets[name] = np.where(low, x - body.target[name], offsets[name])
            lq += list(np.asarray(qi)[low])
            lx += list(x[low])
        for t in range(m.ntendon):  # whether the tendon limits (non-box ranges) are exceeded after settling
            tn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TENDON, t) or ""
            if tn.startswith(body.prefix) and m.tendon_limited[t]:
                L, (lo_, hi_) = float(d.ten_length[t]), m.tendon_range[t]
                if L < lo_ - 1e-3 or L > hi_ + 1e-3:
                    tv.append((tn[len(body.prefix) :], round(float(np.degrees(max(lo_ - L, L - hi_))), 2)))
        leg_q, leg_x = np.array(lq, int), np.array(lx)
        # the other joints are calibrated on the settled pelvis pose too (leg angles settled relative to it; pinned back at the opening
        # pelvis pose the legs sink into the bed, measured 20 deg errors all over)
        root_q = d.qpos[ra : ra + 7].copy()
        leg_v = np.array([int(m.jnt_dofadr[j]) for j in range(m.njnt) if int(m.jnt_qposadr[j]) in set(lq)], int)
        step_l = advance

        def advance():
            step_l()
            d.qpos[leg_q] = leg_x
            d.qvel[leg_v] = 0

    for it in range(iters + 1):
        mujoco.mj_copyData(d, m, snap)
        body.set_spring(offsets=offsets)
        if len(leg_q):
            d.qpos[leg_q] = leg_x
            d.qpos[ra : ra + 7] = root_q
        mujoco.mj_forward(m, d)
        for _ in range(steps):
            advance()
        dev = {}
        for name, qi, _, k in body.hinges:
            dv = body.target[name] - d.qpos[qi]
            # legs: these axes are pinned at their settled angles and left out of the judgement (settled angles in low_rec)
            if name in lowmask:
                dv = np.where(lowmask[name], 0.0, dv)
            dev[name] = dv
        move = {k: float(np.linalg.norm(d.xpos[b] - p0[k])) for k, b in ids.items()}
        global LAST_CALIB_DEV
        # for debugging: per-joint deviations of the last round (radians, per axis)
        LAST_CALIB_DEV = {n: np.asarray(v).copy() for n, v in dev.items()}
        worst = max(dev, key=lambda n: np.linalg.norm(dev[n]))
        held = contact_held(body)
        free = [n for n in dev if n not in held]
        fw = max(free, key=lambda n: np.linalg.norm(dev[n])) if free else None
        log.append(
            dict(
                iter=it,
                max_joint_dev_deg=round(float(np.degrees(np.linalg.norm(dev[worst]))), 2),
                worst=worst,
                free_max_dev_deg=round(float(np.degrees(np.linalg.norm(dev[fw]))), 2) if fw else 0.0,
                free_worst=fw,
                held_over_2deg={
                    n: round(float(np.degrees(np.linalg.norm(dev[n]))), 1)
                    for n in sorted(held)
                    if np.degrees(np.linalg.norm(dev[n])) > 2.0
                },
                move_mm={k: round(v * 1000, 1) for k, v in move.items()},
                **({"low_tone": low_rec, "low_tone_out_of_range": low_out, "tendon_over_deg": tv} if low_rec else {}),
            )
        )
        if it == iters:
            break
        # push the spring equilibrium a little further toward where the joint did not reach
        for name in offsets:
            offsets[name] = offsets[name] + gain * dev[name]
            if name in lowmask:  # low-tone axes: the zero is the settled angle (offset = settled - target)
                offsets[name] = np.where(lowmask[name], settled[name] - body.target[name], offsets[name])
    mujoco.mj_copyData(d, m, snap)
    body.set_spring(offsets=offsets)
    mujoco.mj_forward(m, d)
    return {n: v for n, v in offsets.items() if np.linalg.norm(v) > np.radians(0.2)}, log


HELD_MIN_N = 0.5  # contacts with less normal force do not count as "held by contact" (grazing, just touching)
LOW_TONE_K = (
    10.0  # N*m/rad. Axes with less tone (legs) get no pushed offsets in calibration; their zero is the settled angle
)
# Legs, not arms: without pushed offsets the forearm drops somewhere meaningless (measured elbow flexion 62 deg). Fingers and
# metacarpals: tone 0.05-2 N*m/rad; pushed offsets make the fingers splay wildly (lying with hands: finger5-2.L off by 23.7 deg), so
# they are treated like the legs.
LOW_TONE_BONES = ("upperleg01", "lowerleg01", "foot", "metacarpal", "finger")
# version of the calibration procedure; bump it when the procedure changes (part of scene_key, invalidates old caches). Since 3: legs settle
# with the pelvis free, then the other joints are calibrated with pelvis and legs pinned
CALIB_REV = 4


def contact_held(body, min_n=HELD_MIN_N):
    """Joints held by contact at this moment (used to judge calibration convergence): the segment the joint turns (the joint's
    body) or the next one (a direct child body) presses on something else (a support or object in the room, or the self_contact
    group of body.yaml) with a normal force >= min_n.
    Why: when calibrating with the pelvis pinned, where such a joint stops is set by the contact surface (palm pressed on the thigh,
    foot on the footrest, fingers on the bed); pushing the spring offset toward where it did not reach only presses harder (larger
    contact force, larger friction) and the deviation does not shrink; only for joints free of contact does the stopping point
    follow from tone and gravity, so only their deviation means "tone badly calibrated".
    Returns the set of joint names."""
    m, d = body.m, body.d
    touched = set()
    geoms = body.geoms
    T = contacts.table(m, d)
    for i in range(T.n):
        if not T.active[i]:
            continue
        g1, g2 = int(T.geom[i, 0]), int(T.geom[i, 1])
        in1, in2 = g1 in geoms, g2 in geoms
        if not (in1 or in2):
            continue
        f6 = T.force(i)
        if f6[0] < min_n:
            continue
        if in1:
            touched.add(int(m.geom_bodyid[g1]))
        if in2:
            touched.add(int(m.geom_bodyid[g2]))
    if not touched:
        return set()
    held = set()
    for name, _a, _d, _k in body.hinges:
        b = m.body(body.prefix + name).id
        if b in touched or any(int(m.body_parentid[t]) == b for t in touched):
            held.add(name)
    return held


CALIB_CACHE = os.path.join(CACHE, "resident_calib")


def scene_key(body, extra=""):
    """Fingerprint of the current opening: the whole data.qpos (the resident's opening posture, bed sections, quilt, pillow,
    wheelchair ...), positions and sizes of all geoms and bodies, the body.yaml parameters that affect balance (tone, posture tone,
    tissue contact, damping, limits), the friction direction reference, the engine settings. A different bed, bed height, or a
    re-settled quilt all change it."""
    import hashlib
    import json as _json

    from . import contact_body

    m, d, cfg = body.m, body.d, body.cfg
    h = hashlib.sha256()
    for a in (
        np.round(d.qpos, 5),
        np.round(m.geom_pos, 5),
        np.round(m.geom_size, 5),
        np.round(m.body_pos, 5),
        np.round(m.body_quat, 5),
        np.round(m.body_mass, 5),
        m.geom_type,
        m.geom_contype,
        m.geom_conaffinity,
        np.round(m.geom_friction, 5),
        np.round(m.geom_solref, 5),
    ):
        h.update(np.ascontiguousarray(a).tobytes())
    keep = {
        k: cfg.get(k)
        for k in (
            "tone",
            "posture_tone",
            "damping_ratio",
            "armature",
            "tissue",
            "tissue_ref_mass_kg",
            "tissue_damping_ratio",
            "limit_gain",
            "rom",
            "rom_stiffness",
            "self_contact",
            "mass_kg",
            "segments",
        )
    }
    h.update(_json.dumps(keep, sort_keys=True, default=str).encode())
    from . import joints  # the joint definition table affects balance too

    spec = joints.load_spec()
    h.update(
        _json.dumps(
            {
                k: spec.get(k)
                for k in ("defaults", "bones", "couplings", "tendon_limits", "passive", "posture_tone_scale")
            },
            sort_keys=True,
            default=str,
        ).encode()
    )
    # calibration algorithm version (low-tone axes take the settled angle as zero); a change of algorithm must invalidate the cache
    h.update(f"calib-v2-lowtone-{LOW_TONE_K}-{LOW_TONE_BONES}-r{CALIB_REV}".encode())
    # segment centres of mass and inertia are part of the fingerprint too
    for a_ in (np.round(m.body_ipos, 5), np.round(m.body_inertia, 7), np.round(m.body_iquat, 5)):
        h.update(np.ascontiguousarray(a_).tobytes())
    h.update(
        repr(
            (
                body.posture,
                contact_body.FRICTION_REF,
                contact_body.FRICTION_REF_MIN_AGE,
                contact_body.FRICTION_REF_VMAX,
                contact_body.FRICTION_REF_MAX_DEPTH,
                float(m.opt.timestep),
                int(m.opt.integrator),
                float(m.opt.impratio),
                extra,
            )
        ).encode()
    )
    return h.hexdigest()[:20]


def scene_key_offsets(offsets):
    import hashlib

    h = hashlib.sha256()
    for k in sorted(offsets):
        h.update(k.encode() + np.round(np.asarray(offsets[k], float), 6).tobytes())
    return h.hexdigest()[:12]


def calibrate_here(
    body,
    advance,
    seconds=1.0,
    iters=6,
    cache=True,
    refit=False,
    start="stored",
    extra_rounds=3,
    good_deg=1.0,
    accept_deg=None,
    pin_root=True,
):
    """Compute the per-posture spring offsets for the current opening, independent of the posture_offsets table of body.yaml
    (calibrated on a frozen baseline bed; a different bed, bed height, or re-settled quilt and pillow need a new calibration).
    Same procedure as calibrate(): the pelvis is pinned at the opening pose and the body released for `seconds`; each joint's
    deviation is added back to its spring equilibrium, iters times; the last round only verifies.
    start: the offsets to start from - "stored" (the set of the same posture in body.yaml, only as initial value) or "zero".
    The result is cached under CALIB_CACHE as <scene_key>.json; a different scene recomputes. Returns (offsets, per-round log,
    whether from the cache).
    start may also be a set of offsets (dict); accept_deg: verify one round first and stop if the initial value is already
    <= accept_deg (one round takes a minute or two in the whole room); pin_root=False: no pinned pelvis, the body falls freely each
    round (used by the whole-room settle: with the pelvis pinned, local overlaps in the quilt shell and mattress blocks cannot
    resolve and trapped phalanges diverge within a few steps).
    Afterwards the springs are set (body.set_spring) and data is back to its state before the call."""
    import json as _json

    tag = "dict:" + scene_key_offsets(start) if isinstance(start, dict) else start
    import hashlib

    # the damping setting also affects the free fall without a pinned pelvis
    damp = hashlib.sha256(np.round(body.m.dof_damping, 6).tobytes()).hexdigest()[:12]
    key = scene_key(body, f"{seconds}|{iters}|{tag}|{extra_rounds}|{good_deg}|{accept_deg}|{pin_root}|{damp}")
    path = os.path.join(CALIB_CACHE, f"{key}.json")
    if cache and not refit and os.path.exists(path):
        rec = _json.load(open(path))
        body.set_spring(offsets=rec["offsets"])
        mujoco.mj_forward(body.m, body.d)
        return {k: np.asarray(v) for k, v in rec["offsets"].items()}, rec["log"], True
    if start == "zero":
        body.set_spring(offsets={})
    elif isinstance(start, dict):
        # initial value given directly (e.g. calibrated for the same posture in the small scene)
        body.set_spring(offsets=start)
    log = []
    # verify one round first: if the initial value is already good enough in this scene (<= accept_deg), stop (one 1 s round takes a minute
    # or two in the whole room)
    if accept_deg is not None:
        _, log = calibrate(body, advance, seconds=seconds, iters=0, pin_root=pin_root)
        if log[-1]["max_joint_dev_deg"] <= accept_deg:
            offsets = dict(body.offsets)
            if cache:
                os.makedirs(CALIB_CACHE, exist_ok=True)
                tmp = path + f".{os.getpid()}.tmp"
                _json.dump(
                    dict(
                        posture=body.posture, offsets={k: np.round(v, 6).tolist() for k, v in offsets.items()}, log=log
                    ),
                    open(tmp, "w"),
                    ensure_ascii=False,
                )
                os.replace(tmp, path)
            return {k: np.asarray(v) for k, v in offsets.items()}, log, False
    _, more = calibrate(body, advance, seconds=seconds, iters=iters, pin_root=pin_root)
    log = log + more
    # the last round only verifies: its deviation is the deviation of this set of offsets
    best = (log[-1]["max_joint_dev_deg"], dict(body.offsets), list(log))
    # with hands and fingers resting on something the deviation oscillates: a few more rounds, keep the best verified set
    for _ in range(extra_rounds):
        if best[0] <= good_deg:
            break
        _, more = calibrate(body, advance, seconds=seconds, iters=3, pin_root=pin_root)
        log = log + more
        if more[-1]["max_joint_dev_deg"] < best[0]:
            best = (more[-1]["max_joint_dev_deg"], dict(body.offsets), list(log))
    body.set_spring(offsets=best[1])
    mujoco.mj_forward(body.m, body.d)
    offsets = {k: np.asarray(v) for k, v in best[1].items()}
    log = best[2]
    if cache:
        os.makedirs(CALIB_CACHE, exist_ok=True)
        tmp = path + f".{os.getpid()}.tmp"
        _json.dump(
            dict(posture=body.posture, offsets={k: np.round(v, 6).tolist() for k, v in offsets.items()}, log=log),
            open(tmp, "w"),
            ensure_ascii=False,
        )
        os.replace(tmp, path)
    return offsets, log, False
