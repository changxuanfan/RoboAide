"""The room's step function: MuJoCo's step with corrections for sliding friction, fast-spinning articulated bodies and
predicted contacts. Use it like mujoco.mj_step:

    from roboaide.physics import step as sim_contact
    sim_contact.step(model, data)            # instead of mujoco.mj_step(model, data)
    sim_contact.step(model, data, n=10)

The problem with sliding: in MuJoCo's convex soft contacts, once friction reaches the surface of the elliptic cone (that is, the
contact slides), the solved contact velocity must lie in the dual cone, so the normal direction needs a separation velocity
proportional to the slip speed (docs computation/index.rst: "the only way to initiate slip is to generate some motion in the normal
direction"). An object that keeps sliding is therefore on the ground for one step and off it for several, the normal force jumps
between 0 and several times the static load, and tall thin things are pushed over at a height where they should be pushed along.
Softening the friction directions (solreffriction) reduces the jumping, but then friction never reaches μN.

The step (step_capped) keeps friction in the cone and limits, per sliding contact, the deceleration the friction directions may
demand (the cap, below); it corrects the gyroscopic term of fast-spinning free bodies with joints; and it switches the engine's
predicted contacts on only in the steps that need them. Contacts that do not slide (static friction, creep, grasping, rolling
wheels) are bit for bit those of mj_step. The cap works only with the discrete integrator (a change to a contact after mj_step1
takes effect under it); with another integrator mj_step is called directly.
"""
import copy
import weakref

import mujoco
import numpy as np

ELLIPTIC = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)
DISCRETE = int(mujoco.mjtIntegrator.mjINT_DISCRETE)

_INVM = {}


def _inv_root_mass(model):
    """Inverse of the total mass of the root body of each body's kinematic tree; 0 when the root is the world (fixed) or mocap.
    The cache is keyed by id(model) and also holds the model itself, checked to be the same object: keyed by id alone, a new model
    can get the id of a collected old one and read another model's masses (measured: in a regression test a 1 kg box read the mass
    of an earlier 0.2 kg flat box, the cap failed and the lift-off grew from 0.01 mm to 0.1 mm)."""
    k = id(model)
    if k not in _INVM or _INVM[k][0]() is not model:
        for dead in [q for q, v in _INVM.items() if v[0]() is None]:
            del _INVM[dead]
        root = model.body_rootid
        m = model.body_subtreemass[root]
        inv = np.where((root > 0) & (m > 0), 1.0 / np.maximum(m, 1e-12), 0.0)
        inv[model.body_mocapid >= 0] = 0.0
        _INVM[k] = (weakref.ref(model), inv)
    return _INVM[k][1]


# ================================================================== the capped step (fully implicit, cheap)
# Friction stays in the cone; after mj_step1 only contact.solreffriction is changed, in bulk: for a sliding contact, the deceleration
# demanded in the friction directions is at most κ x the Coulomb deceleration of the contact pair a_c = μ·N̄·(1/m1 + 1/m2).
# N̄: exponential average of the pair's normal force (time constant CAP_TAU_N); steps off the ground count as 0 and the history is
# kept (the normal force of a sliding object comes in bursts; only the average is the static load); m: total mass of the root body
# of each side's kinematic tree. New contact pairs (no history), contacts slower than CAP_V_STICK and contacts whose demand is
# already within κ·a_c are untouched: static friction, creep and grasping are unchanged bit for bit.
# (The capacity is in fact accumulated per kinematic tree rather than per geom pair; see _cap_remember.)
CAP_KAPPA = 2.0
CAP_V_STICK = 1e-3
CAP_TAU_N = 0.02
_CAP_STATE = {}


def _cap_remember(model, data):
    """After mj_step2: for each kinematic tree, "how much force Coulomb friction can give in total" C = Σ μ·N (over all frictional
    contacts the tree takes part in), exponentially averaged.
    Steps without contact count as 0 in the average and the history is kept: the bursty normal force of a sliding object then
    averages to the static load, rather than averaging only the peaks of the steps on the ground (dropping the history at lift-off
    estimates 2–6 times the static load, and the cap never takes effect).
    Why per tree and not per geom pair: an object's collision shape is usually split into many convex pieces, each forming its own
    pair with the support and getting only N/k; estimated per pair the cap is k times too small, friction is too weak and objects
    slide too far. Measured: a 1 kg box split into 4 / 10 / 30 pieces coasted 1.7 / 4.5 / 13 times the theoretical distance, which
    is why things "slid more and collided more" with the whole room tilted 10°. All contact points of one body demand the same
    deceleration, so the bound is the whole tree's Σ μN ÷ mass."""
    st = _CAP_STATE.get(id(data))
    if st is None or st["ref"]() is not data:                          # history keyed by id must be checked to belong to this data
        for k in [k for k, v in _CAP_STATE.items() if v["ref"]() is None]:   # drop the history of collected data on the way
            del _CAP_STATE[k]
        st = _CAP_STATE[id(data)] = {"ref": weakref.ref(data)}             # weak reference only: rebuilding scenes does not keep old data alive
    w = min(1.0, model.opt.timestep / CAP_TAU_N)
    prev = st.get("C")
    if prev is None or len(prev) != model.nbody:
        prev = np.zeros(model.nbody)
    cur = np.zeros(model.nbody)
    if data.ncon:
        con = data.contact
        adr = con.efc_address
        g = con.geom
        ok = (adr >= 0) & (con.dim >= 3) & (g[:, 0] >= 0) & (g[:, 1] >= 0)       # flex contacts have geom -1 and are not counted
        if ok.any():
            cap = np.maximum(data.efc_force[adr[ok]], 0.0) * con.friction[ok, 0]
            root = model.body_rootid[model.geom_bodyid[g[ok]]]
            np.add.at(cur, root[:, 0], cap)
            np.add.at(cur, root[:, 1], cap)
    new = np.where(prev > 0, (1 - w) * prev + w * cur, cur)             # a tree with a new contact starts from the current value, not from 0
    new[(new < 1e-9) & (cur == 0)] = 0.0
    st["C"] = new


# The cap leaves PREDICTED contacts alone. With speculative contacts on, the engine adds a contact before two surfaces touch
# and gives it an effective distance of -0.1 to -0.3 m, so that the solver stops the approach within the step (documentation,
# Computation chapter). Softening the friction of such a contact, as the cap does for sliding contacts, let the solver's huge normal
# force act with almost no tangential resistance: an eyeglass case falling askew into the wastebasket threw the 600 g basket
# (25.8 J in one step, 33.6 J in three; objects flew 3 m). From the identical state 0.02 s before the event: with the cap on predicted
# contacts 3 events, with the cap leaving them alone 0, without any cap 0.
# A contact counts as predicted when the engine reports it deeper than 2 mm while the two shapes are in fact not touching.
CAP_SKIP_SPECULATIVE = True
# ... unless no light object takes part. When a heavy object lands on one of its own small jointed parts (the 14 kg oxygen concentrator
# on a caster, its knob, its cord), the engine's predicted contact stops the whole machine within one step through that part, and
# with the engine's full friction the part is flung about its own joint (caster swivel at 377 rad/s, then NaN: one of 32 drop cases).
# With the cap's softer friction on those contacts that does not happen. So the cap keeps regulating a predicted contact when every
# object in it is heavier than this, or is the world; it leaves the contact alone as soon as a light object takes part (the eyeglass
# case, the wastebasket). The value is the same 5 kg below which the gyroscopic correction applies.
CAP_SKIP_MAX_MASS = 5.0
CAP_SKIP_DEPTH = 0.002          # m: a predicted contact is left alone when the engine reports it deeper than this
CAP_SKIPPED = [0]               # predicted contacts left alone so far (diagnostics)


def friction_b0(sr, dw):
    """The engine's friction-row damping b for contacts with reference sr (n x 2: solreffriction, or solref when that is 0) and maximal
    impedance dw (n): (b0, direct). Standard form: 2 / (dw · time constant) with the time constant as written; direct form (negative
    numbers): damping / dw. MuJoCo 4.0.1 applies refsafe to the normal row only (materials.refsafe_tc), never to the friction rows:
    measured from efc_KBIP in tests/unit/physics/test_contact_table.py (0.001 1.5 and 0.003 0.5 give friction b 2002 and 667 at the 2 ms
    step, the written 1 ms and 3 ms, with refsafe on or off)."""
    sr = np.asarray(sr, float)
    direct = sr[:, 0] < 0
    tc = np.maximum(sr[:, 0], 1e-6)
    return np.where(direct, -sr[:, 1] / dw, 2.0 / (dw * tc)), direct


def cap_regulate(model, data, kappa=None, v_stick=None):
    """Call after mj_step1, before mj_step2: set the friction-direction damping of sliding contacts. Returns how many contacts
    were changed."""
    kappa = CAP_KAPPA if kappa is None else kappa
    v_stick = CAP_V_STICK if v_stick is None else v_stick
    n = data.ncon
    st = _CAP_STATE.get(id(data))
    if st is not None and st["ref"]() is not data:
        st = None
    if n == 0 or not st or st.get("C") is None or len(st["C"]) != model.nbody:
        return 0
    con = data.contact
    adr = con.efc_address
    dim = con.dim
    ok = (adr >= 0) & (dim >= 3)
    if not ok.any():
        return 0
    idx = np.flatnonzero(ok)
    a = adr[idx]
    ok2 = data.efc_type[a] == ELLIPTIC
    idx, a = idx[ok2], a[ok2]
    if not len(idx):
        return 0
    vt = np.hypot(data.efc_vel[a + 1], data.efc_vel[a + 2])
    sliding = vt > v_stick
    if not sliding.any():
        return 0
    idx, a, vt = idx[sliding], a[sliding], vt[sliding]
    g = con.geom[idx]
    real = (g[:, 0] >= 0) & (g[:, 1] >= 0)                              # flex contacts are not capped
    if not real.any():
        return 0
    idx, a, vt, g = idx[real], a[real], vt[real], g[real]
    if CAP_SKIP_SPECULATIVE:                                         # predicted contacts keep the engine's friction (see above)
        deep = np.flatnonzero(con.dist[idx] < -CAP_SKIP_DEPTH)
        if len(deep):
            keep = np.ones(len(idx), bool)
            heavy = None
            if CAP_SKIP_MAX_MASS is not None:                       # see above: keep the cap when no light object takes part
                rt = model.body_rootid[model.geom_bodyid[g[deep]]]
                heavy = ((model.body_subtreemass[rt] > CAP_SKIP_MAX_MASS) | (rt == 0)).all(axis=1)      # no light object takes part
            for n_, k in enumerate(deep):
                if heavy is not None and heavy[n_]:
                    continue
                if mujoco.mj_geomDistance(model, data, int(g[k, 0]), int(g[k, 1]), 0.05, None) >= -1e-4:
                    keep[k] = False
            if not keep.all():
                CAP_SKIPPED[0] += int((~keep).sum())
                idx, a, vt, g = idx[keep], a[keep], vt[keep], g[keep]
                if not len(idx):
                    return 0
    body = model.geom_bodyid[g]
    root = model.body_rootid[body]
    invm = _inv_root_mass(model)
    # Upper bound of the relative deceleration Coulomb friction can give this contact: the sum over both sides of "the whole tree's
    # Σ μN ÷ the whole tree's mass" (0 for a side fixed to the world).
    # All contact points of one body demand the same deceleration, so the tree total is used, not this geom pair's own normal force.
    ac = st["C"][root[:, 0]] * invm[body[:, 0]] + st["C"][root[:, 1]] * invm[body[:, 1]]
    x = kappa * ac                                                   # desired deceleration
    h = model.opt.timestep
    # The original friction damping b0 (MuJoCo docs modeling.rst "Solver parameters"); the time constant is solreffriction when
    # nonzero, otherwise solref:
    #   standard form (first number > 0): b = 2 / (d_w · time constant), the time constant as written: MuJoCo 4.0.1 applies
    #   refsafe to the normal row only, not to friction rows (measured, friction_b0); a 2-timestep floor here would
    #   halve b0 of the 2 ms rollator seat and under-estimate every contact below 4 ms;
    #   direct form (first number < 0, i.e. (−stiffness, −damping)): b = damping / d_w; friction rows use only the damping, not
    #   the stiffness.
    # Both forms must be handled: computing every contact in the standard form treats the negative first number of direct-form
    # contacts (the resident's soft tissue, fabric on finger pads, the bed deck) as a 1e-6 time constant, b0 becomes two million,
    # "only ever lower" fails and the cap raises the friction damping of those contacts 4–25 times. In the room this made the
    # resident diverge 0.4–0.5 s into settling at the start and the oxygen concentrator's power cord diverge with the room tilted
    # 10°, while the engine's own step was fine.
    sr = np.where(con.solreffriction[idx, 0:1] != 0, con.solreffriction[idx], con.solref[idx])
    dw = con.solimp[idx, 1]
    b0, direct = friction_b0(sr, dw)
    room = vt - h * x
    b_cap = np.where(room > 1e-9, x / np.maximum(room, 1e-9), np.inf)   # solution of b·v/(1+h·b) = x; no cap when the demand exceeds stopping within one step
    use = (ac > 0) & (b_cap < b0) & (b_cap > 0)                         # only ever lower
    if not use.any():
        return 0
    idx, b, dw, direct, stiff = idx[use], b_cap[use], dw[use], direct[use], sr[use, 0]
    # write back in the contact's original form: standard form (2 / (d_w·b), 1); direct form (the original −stiffness, −b·d_w)
    con.solreffriction[idx, 0] = np.where(direct, stiff, 2.0 / (dw * b))
    con.solreffriction[idx, 1] = np.where(direct, -b * dw, 1.0)
    return int(len(idx))


_CONTACT_HOOKS = []


def register_contact_hook(fn):
    """Register a function fn(model, data) called after mj_step1 and before mj_step2; it may change solreffriction / friction /
    solref etc. of data.contact (for example a stiff friction reference for contacts of the resident's body, or parameters for
    fabric contacts). Order: the cap (cap_regulate) first, then the hooks in registration order; the hooks have the final say, and
    contacts a hook wrote are not changed back by the cap. Under the discrete integrator these fields are folded into the
    constraint rows only in step2 (see the module docstring), so changes made here take effect. Returns fn."""
    if fn not in _CONTACT_HOOKS:
        _CONTACT_HOOKS.append(fn)
    return fn


def unregister_contact_hook(fn):
    if fn in _CONTACT_HOOKS:
        _CONTACT_HOOKS.remove(fn)


_POST_HOOKS = []


def register_post_hook(fn):
    """Register a function fn(model, data) called at the end of each step of step_capped, after mj_step2 and the cap's record of the
    normal forces (discrete integrator only, like the contact hooks). It may change data.qvel (physics/restitution.py applies its impact
    impulses here). Without registered post hooks the step is unchanged bit for bit. Returns fn."""
    if fn not in _POST_HOOKS:
        _POST_HOOKS.append(fn)
    return fn


def unregister_post_hook(fn):
    if fn in _POST_HOOKS:
        _POST_HOOKS.remove(fn)


# ================================================================== gyroscopic term of fast-spinning free bodies with joints (always on)
# The engine (4.0.1, computation/index.rst "Gyroscopic derivatives for free bodies") adds the exact derivative of the gyroscopic
# force under discrete / implicitfast only for "independent free bodies" (no jointed descendants under the free root,
# tree_dofnum == 6). When the tree has joints (the keys of a remote control, the lever of a nail clipper, glasses temples) the
# gyroscopic term is explicit: spinning fast about the axis of least or greatest inertia, any wobble grows by about (h·Ω)²/2 per
# step (Ω ≈ the wobble frequency, of the order of the spin rate): a remote at 95 rad/s doubles its kinetic energy (x2.2) every
# 0.1 s and diverges in 0.4 s.
# For such trees this applies the same linearised implicit step to the tree as one rigid body (data.cinert summed, about the tree's
# centre of mass): g = ω×Iω (already in qfrc_bias), (I + hJ)·Δω = −h·g, J = [ω]×I − [Iω]×; the correction torque
# τ = g − I(I + hJ)⁻¹g is applied as a pure torque on the root body (Jᵀτ subtracted from qfrc_bias, landing only on the root's
# three rotational dofs).
# Only done when the root spins faster than GYRO_GATE and the tree weighs at most GYRO_MAX_MASS; steps in which no tree exceeds the
# gate are bit for bit identical to the switch being off. Treating the whole tree as rigid is an approximation: while the joints
# move, only the overall part is corrected.
# Three safeguards (see gyro_fix): when the correction torque would do positive work, is larger than the gyroscopic torque it
# corrects, or is not finite, the tree is not corrected in that step.
# Checks: a remote spinning weightless at 95 rad/s; with the correction, the ratio of kinetic energy per 0.1 s matches both
# integrator="implicit" (the engine's own full derivative) and an independent rigid body without the key joints, segment by segment
# (0.747/0.689/... against 0.741/0.691/...); uncorrected it diverges at 0.38 s. In the whole room, five states of 1500 steps each are
# bit for bit identical with the switch on and off (the fastest root at rest spins at 3.0 rad/s, below the gate); when not
# triggered it costs 9 µs per step.
GYRO_FIX = True             # always on; tests/unit/physics/test_gyro_fix.py switches it off in-process to compare
GYRO_GATE = 5.0             # rad/s; at 5 rad/s and 2 ms the explicit growth is about 5e-5 per step and can be ignored
GYRO_MAX_MASS = 5.0         # kg; hand-held items. Robots, the resident and furniture are excluded (they rarely spin this fast)
GYRO_COUNT = [0, 0]         # corrections applied, corrections skipped by the safeguards (diagnostics)
_GYRO_MODEL = {}            # id(model) -> (weakref(model), (root bodies, [(root, first body of the tree, body count)]))


def _gyro_pre(model):
    k = id(model)
    hit = _GYRO_MODEL.get(k)
    if hit is not None and hit[0]() is model:
        return hit[1]
    for dead in [q for q, v in _GYRO_MODEL.items() if v[0]() is None]:
        del _GYRO_MODEL[dead]
    roots, trees = [], []
    free = int(mujoco.mjtJoint.mjJNT_FREE)
    for j in np.flatnonzero(model.jnt_type == free):
        b = int(model.jnt_bodyid[j])
        if model.body_parentid[b] != 0 or model.dof_damping[model.jnt_dofadr[j]] >= 1e6:     # parked screw-cap stand-ins (PARK_DAMPING) are skipped
            continue
        t = int(model.body_treeid[b])
        if t < 0 or model.tree_dofnum[t] <= 6 or float(model.body_subtreemass[b]) > GYRO_MAX_MASS:
            continue
        roots.append(b)
        trees.append((b, int(model.tree_bodyadr[t]), int(model.tree_bodynum[t])))
    pre = (np.array(roots, int), trees)
    _GYRO_MODEL[k] = (weakref.ref(model), pre)
    return pre


def gyro_fix(model, data):
    """Call after mj_step1, before mj_step2: apply the implicit gyroscopic step to fast-spinning free bodies with joints (see
    above). Returns the number of trees above the gate in this step (including those skipped by the safeguards)."""
    roots, trees = _gyro_pre(model)
    if not len(roots):
        return 0
    W = data.cvel[roots, :3]
    hot = np.flatnonzero((W * W).sum(1) > GYRO_GATE * GYRO_GATE)
    if not len(hot):
        return 0
    h = model.opt.timestep
    q = np.zeros(model.nv)
    zero = np.zeros(3)
    for i in hot:
        b, a0, nb = trees[i]
        w = W[i]
        ci = data.cinert[a0:a0 + nb].sum(0)
        I = np.array([[ci[0], ci[3], ci[4]], [ci[3], ci[1], ci[5]], [ci[4], ci[5], ci[2]]])
        Iw = I @ w
        g = np.cross(w, Iw)
        J = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]]) @ I \
            - np.array([[0.0, -Iw[2], Iw[1]], [Iw[2], 0.0, -Iw[0]], [-Iw[1], Iw[0], 0.0]])
        tau = g - I @ np.linalg.solve(I + h * J, g)
        # Safeguards. A gyroscopic torque does no work, and the implicit step can only take energy out. The linearised
        # system I + hJ is close to singular when the tree tumbles fast (h|w| near 1) or its joints swing against the root, and the
        # "correction" then feeds energy in: in the 10-degree room tilt a lamp and a lidded cup knocked into the wastebasket gave
        # the basket 25.8 J in one step. So the correction is skipped for a tree in a
        # step where it would do positive work, where it is larger than the gyroscopic torque it corrects, or where it is not finite.
        if not np.isfinite(tau).all() or float(w @ tau) > 0.0 or float(tau @ tau) > float(g @ g):
            GYRO_COUNT[1] += 1
            continue
        GYRO_COUNT[0] += 1
        q[:] = 0.0
        mujoco.mj_applyFT(model, data, zero, tau, data.xipos[b], b, q)
        data.qfrc_bias[:] -= q
    return len(hot)


# ================================================================== predicted contacts switched on when needed (always on)
# In the engine (4.0.1 engine_collision_driver.c) speculative contacts only take effect when "some geom's sweep in one step s ≥ the
# half-size of the thinnest geom in its body pair":
#   - bodyPairHasFastGeom: such body pairs skip the BVH and test all against all; mj_filterSphere: the bounding spheres grow by the
#     sweep; narrow phase: pairs without contact get conservative advancement;
#   - sweep s = |v_g|·h + |ω|·h·rbound (mjc_geomStepMotion; the velocity is computed from the qvel and cdof at the start of the
#     step, not from the cvel left by the previous step);
#   - the only effect independent of "fast" is that the broad-phase boxes grow by the displacement, which only adds body pairs
#     without contacts (body pairs are processed in index order, so the contact order is unchanged).
# So when no body pair is "fast", the results with the flag on and off are bit for bit identical; the only difference is the
# bookkeeping of sweeping both sides' geoms twice per body pair (10–13 ms for the whole room at rest).
# Before each mj_step1 this estimates the same quantity: the largest sweep S_b of every moving body (current qvel; cdof and
# positions from the previous step, the one-step rotation is negligible), compared with the thinnest half-size among the bodies it
# may pair with; if S_b ≥ SPEC_SAFETY x that half-size the flag is on for the whole step, otherwise it is off for this step (and
# restored right after the step).
# The factor leaves a margin of one half, so the decision can only err towards "on". Models with speculative off are left alone.
# When data does not continue from the previous step (time does not match, qpos changed a lot, first time seen), the step counts
# as "on".
SPEC_AUTO = True            # always on
SPEC_SAFETY = 0.5           # threshold for "fast" = 0.5 x the thinnest half-size (the engine uses 1x)
SPEC_PAD = 0.01             # extra distance (m) between bounding spheres when judging "may pair"
_SPEC_BIT = int(mujoco.mjtEnableBit.mjENBL_SPECULATIVE)
_NCCD_BIT = int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
_SPEC_MODEL = {}            # id(model) -> (weakref(model), precomputed data)
_SPEC_DATA = {}             # id(data) -> dict(ref, t, q, on, steps, on_steps)


def _spec_pre(model):
    k = id(model)
    hit = _SPEC_MODEL.get(k)
    if hit is not None and hit[0]() is model:
        return hit[1]
    for dead in [q for q, v in _SPEC_MODEL.items() if v[0]() is None]:
        del _SPEC_MODEL[dead]
    import scipy.sparse as sp
    G = mujoco.mjtGeom
    gt = model.geom_type
    ok = (gt == G.mjGEOM_SPHERE) | (gt == G.mjGEOM_CAPSULE) | (gt == G.mjGEOM_ELLIPSOID) | (gt == G.mjGEOM_CYLINDER) | (gt == G.mjGEOM_BOX) | (gt == G.mjGEOM_MESH)
    gb = model.geom_bodyid
    ms_g = model.geom_aabb[:, 3:].min(1)
    nb = model.nbody
    ms_b = np.full(nb, np.inf)
    np.minimum.at(ms_b, gb[ok], ms_g[ok])
    has = np.isfinite(ms_b)
    canc = (model.body_contype != 0) | (model.body_conaffinity != 0)
    if model.npair:                                                  # explicit <pair> geoms collide regardless of contype / conaffinity
        canc[gb[model.pair_geom1]] = True
        canc[gb[model.pair_geom2]] = True
    weld = model.body_weldid
    plane = np.zeros(nb, bool)
    plane[gb[gt == G.mjGEOM_PLANE]] = True
    # bodies that pair with every body: the world body with geoms, bodies without dofs that carry a plane (the first part of the
    # broad phase)
    always = canc & (((np.arange(nb) == 0) & (model.body_geomnum > 0)) | ((model.body_dofnum[weld] == 0) & plane))
    ms_always = float(ms_b[always & has].min()) if (always & has).any() else np.inf
    # bounding sphere of each body (centre and radius in the body frame, non-plane geoms only)
    cen = np.zeros((nb, 3))
    rad = np.zeros(nb)
    for b in np.flatnonzero(has):
        g = np.flatnonzero((gb == b) & ok)
        p = model.geom_pos[g]
        c = 0.5 * (p.min(0) + p.max(0))
        cen[b] = c
        rad[b] = float((np.linalg.norm(p - c, axis=1) + model.geom_rbound[g]).max())
    # Moving bodies that can be in a body pair at all: a body without any colliding geom (body_contype = body_conaffinity = 0,
    # e.g. the kinematic resident's shapes) never reaches bodyPairHasFastGeom, so its sweep cannot switch anything on.
    dyn = np.flatnonzero(has & (weld != 0) & canc)                   # moving bodies (the engine counts 0 sweep for geoms with weldid 0; mocap included)
    cand_pair = np.flatnonzero(has & canc)                           # bodies that may pair with others
    # 6-d velocity of each moving body = Σ cdof·qvel (from its weld root up to the root of the tree), as a sparse matrix
    rows, cols = [], []
    for i, b in enumerate(dyn):
        a = int(weld[b])
        while a > 0:
            n = int(model.body_dofnum[a])
            if n:
                d0 = int(model.body_dofadr[a])
                rows.extend([i] * n)
                cols.extend(range(d0, d0 + n))
            a = int(model.body_parentid[a])
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(dyn), model.nv))
    # geoms of the moving bodies (for the exact check)
    gsel = np.flatnonzero(ok & (weld[gb] != 0) & canc[gb])
    pre = dict(dyn=dyn, A=A, cen=cen, rad=rad, ms_b=ms_b, ms_always=ms_always, root=model.body_rootid[dyn],
               ms_global=float(ms_b[has].min()) if has.any() else np.inf, cand_pair=cand_pair, always=always,
               gsel=gsel, gsel_body=gb[gsel], gsel_sphere=(gt[gsel] == G.mjGEOM_SPHERE), gsel_rb=model.geom_rbound[gsel],
               pos_of_dyn=np.full(nb, -1, np.int64))
    pre["pos_of_dyn"][dyn] = np.arange(len(dyn))
    # bodies whose threshold is 0 (a zero-thickness geom in the body, e.g. a decal mesh): any motion of them is "fast" for the
    # engine, so checking their dofs first answers the common robot case without the full computation
    zero = np.minimum(ms_b[dyn], ms_always) <= 0
    pre["zero_dofs"] = np.unique(A[np.flatnonzero(zero)].indices) if zero.any() else np.zeros(0, np.int64)
    pre["cen_dyn"], pre["rad_dyn"] = cen[dyn].copy(), rad[dyn].copy()
    # geoms grouped by moving body (position in dyn), for the exact per-geom sweep of candidate bodies without isin / maximum.at
    k_of = pre["pos_of_dyn"][gb[gsel]]
    order = np.argsort(k_of, kind="stable")
    pre["g_sorted"] = gsel[order]
    pre["g_sorted_sphere"] = pre["gsel_sphere"][order]
    pre["g_sorted_rb"] = pre["gsel_rb"][order]
    cnt = np.bincount(k_of, minlength=len(dyn))
    pre["g_count"] = cnt
    pre["g_start"] = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64)
    # possible partners sorted by thinness, so the pair check only looks at partners thin enough to matter
    cp_order = np.argsort(ms_b[pre["cand_pair"]], kind="stable")
    pre["cp_sorted"] = pre["cand_pair"][cp_order]
    pre["cp_sorted_ms"] = ms_b[pre["cp_sorted"]]
    # the "continues from the previous step" check looks only at the qpos of trees with colliding geoms (a kinematic resident has
    # its pose written back every step and its shapes do not collide, so it is not counted)
    coll = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    trees = np.unique(model.body_treeid[gb[coll]])
    trees = trees[trees >= 0]
    qidx = []
    for j in range(model.njnt):
        if model.body_treeid[model.jnt_bodyid[j]] in trees:
            a0 = int(model.jnt_qposadr[j])
            a1 = int(model.jnt_qposadr[j + 1]) if j + 1 < model.njnt else model.nq
            qidx.extend(range(a0, a1))
    pre["qidx"] = np.array(qidx, np.int64)
    _SPEC_MODEL[k] = (weakref.ref(model), pre)
    return pre


def _cross(a, b):
    return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2], a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1)


def spec_needed(model, data):
    """Whether speculative contacts are needed in this step (by the measure above; errs only towards on). Returns bool."""
    P = _spec_pre(model)
    dyn = P["dyn"]
    if not len(dyn) or not np.isfinite(P["ms_global"]):
        return False
    h = model.opt.timestep
    qv = data.qvel
    if not qv.any():
        return False
    if len(P["zero_dofs"]) and qv[P["zero_dofs"]].any():
        return True
    cv = P["A"] @ (data.cdof * qv[:, None])                         # (body, 6): [ω, v], reference point is the subtree_com of the tree root
    w = cv[:, :3]
    wn = np.sqrt((w * w).sum(1))
    xm = data.xmat[dyn].reshape(-1, 3, 3)
    pc = data.xpos[dyn] + np.einsum("bij,bj->bi", xm, P["cen_dyn"])   # bounding sphere centre (world frame)
    vp = cv[:, 3:] + _cross(w, pc - data.subtree_com[P["root"]])
    s_ub = (np.sqrt((vp * vp).sum(1)) + wn * P["rad_dyn"]) * h          # upper bound of the sweep of any geom in the body
    thr0 = SPEC_SAFETY * P["ms_global"]
    c = np.flatnonzero((s_ub >= thr0) & (s_ub > 0))                  # the engine needs sweep >= min half-size AND sweep > 0
    if not len(c):
        return False
    # exact: the sweep of each geom of the candidate bodies by the engine's formula

    def exact(ci):
        cnt = P["g_count"][ci]
        tot = int(cnt.sum())
        off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        gi = np.repeat(P["g_start"][ci] - off, cnt) + np.arange(tot)
        k = np.repeat(ci, cnt)
        g = P["g_sorted"][gi]
        vg = cv[k, 3:] + _cross(w[k], data.geom_xpos[g] - data.subtree_com[P["root"][k]])
        sg = np.sqrt((vg * vg).sum(1)) * h + np.where(P["g_sorted_sphere"][gi], 0.0, wn[k] * P["g_sorted_rb"][gi] * h)
        return np.maximum.reduceat(sg, off)
    own_all = SPEC_SAFETY * np.minimum(P["ms_b"][dyn[c]], P["ms_always"])
    if len(c) > 8:                                                   # many things moving (disturbed): check the likeliest "fast" ones first and stop when enough
        top = np.argsort(-(s_ub[c] / own_all))[:8]
        St = exact(c[top])
        if ((St >= own_all[top]) & (St > 0)).any():
            return True
    S = exact(c)
    b = dyn[c]
    if ((S >= own_all) & (S > 0)).any():
        return True
    keep = (S >= thr0) & (S > 0)
    if not keep.any():
        return False
    S, b, pcb = S[keep], b[keep], pc[c[keep]]
    # the thinnest half-size among the bodies that may pair with it (bounding spheres, grown by both sweeps and the margin, intersect)
    # Only partners with SPEC_SAFETY * thinness <= max sweep can change the answer (the own / always-thin test above already failed).
    npart = int(np.searchsorted(P["cp_sorted_ms"], S.max() / SPEC_SAFETY, side="right"))
    if not npart:
        return False
    cp = P["cp_sorted"][:npart]
    xmc = data.xmat[cp].reshape(-1, 3, 3)
    pcp = data.xpos[cp] + np.einsum("bij,bj->bi", xmc, P["cen"][cp])
    dist = np.linalg.norm(pcb[:, None, :] - pcp[None, :, :], axis=2)
    reach = P["rad"][b][:, None] + P["rad"][cp][None, :] + S[:, None] + thr0 + SPEC_PAD
    near = (dist <= reach) & (cp[None, :] != b[:, None])
    msn = np.where(near, P["ms_b"][cp][None, :], np.inf).min(axis=1)
    return bool((S >= SPEC_SAFETY * np.minimum(msn, P["ms_b"][b])).any())


def _spec_begin(model, data):
    """Call before mj_step1: switch speculative contacts off when not needed. Returns the enableflags to restore (None when
    unchanged)."""
    flags = int(model.opt.enableflags)
    if not (flags & _SPEC_BIT) or (int(model.opt.disableflags) & _NCCD_BIT):
        return None
    st = _SPEC_DATA.get(id(data))
    if st is None or st["ref"]() is not data:
        for dead in [q for q, v in _SPEC_DATA.items() if v["ref"]() is None]:
            del _SPEC_DATA[dead]
        st = _SPEC_DATA[id(data)] = dict(ref=weakref.ref(data), t=None, q=None, steps=0, on_steps=0)
    qi = _spec_pre(model)["qidx"]
    fresh = (st["t"] is not None and st["t"] == data.time and st["q"] is not None and len(st["q"]) == len(qi)
             and float(np.abs(data.qpos[qi] - st["q"]).max(initial=0.0)) < 1e-3)
    on = (not fresh) or spec_needed(model, data)
    st["steps"] += 1
    st["on_steps"] += int(on)
    if on:
        return None
    model.opt.enableflags = flags & ~_SPEC_BIT
    return flags


def _spec_end(model, data, flags):
    if flags is not None:
        model.opt.enableflags = flags
    st = _SPEC_DATA.get(id(data))
    if st is not None:
        st["t"] = data.time
        st["q"] = data.qpos[_spec_pre(model)["qidx"]]


def spec_stats(data):
    """Statistics of the on-demand switch: dict(steps stepped, on_steps of which with speculative contacts on)."""
    st = _SPEC_DATA.get(id(data))
    return dict(steps=st["steps"], on_steps=st["on_steps"]) if st else dict(steps=0, on_steps=0)


# ================================================================== the history this module keeps per room, for checkpoints
# Two things here depend on what happened before the present step and live outside the engine's state: the running average of each
# tree's friction capacity that the cap uses (_CAP_STATE), and the record by which predicted contacts are switched on only when
# needed (_SPEC_DATA). A room restored from a
# checkpoint must get them back, or its sliding contacts are regulated from a different history than the room that went on
# (without them, two robots differed by 1e-9 to 1e-7 from the first sliding wheel contact on). Other modules that keep
# such history register theirs with register_state.
_EXTRA_STATE = {}           # name -> (capture(data) -> picklable or None, restore(data, saved))


def register_state(name, capture, restore):
    _EXTRA_STATE[name] = (capture, restore)


def _plain_copy(d):
    return {k: (v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v)) for k, v in (d or {}).items() if k != "ref"}


def capture_state(data):
    """Everything the physics modules remember about this room besides the engine's own state."""
    return dict(cap=_plain_copy(_CAP_STATE.get(id(data))), spec=_plain_copy(_SPEC_DATA.get(id(data))),
                extra={name: cap(data) for name, (cap, _) in _EXTRA_STATE.items()})


def restore_state(data, saved):
    k = id(data)
    for store, key in ((_CAP_STATE, "cap"), (_SPEC_DATA, "spec")):
        got = _plain_copy(saved.get(key))
        if not got:
            store.pop(k, None)
        else:
            store[k] = dict(ref=weakref.ref(data), **got)
    for name, (_, rest) in _EXTRA_STATE.items():
        rest(data, (saved.get("extra") or {}).get(name))


def step_capped(model, data, n=1, kappa=None):
    """The capped step (used like mujoco.mj_step). Each step: mj_step1 -> cap -> registered hooks -> gyroscopic correction ->
    mj_step2 -> record normal forces -> registered post-step hooks. Without registered hooks it is bit for bit the cap alone. With an
    integrator other than discrete, mj_step is called directly (no hooks).
    Each step first decides whether speculative contacts are needed (see above); if not, they are off for this step's collision
    detection only."""
    auto = SPEC_AUTO
    if model.opt.integrator != DISCRETE:
        if not auto:
            mujoco.mj_step(model, data, n)
            return
        for _ in range(n):
            f = _spec_begin(model, data)
            try:
                mujoco.mj_step(model, data)
            finally:
                _spec_end(model, data, f)
        return
    for _ in range(n):
        if auto:
            f = _spec_begin(model, data)
            try:
                mujoco.mj_step1(model, data)
            finally:
                _spec_end(model, data, f)
        else:
            mujoco.mj_step1(model, data)
        cap_regulate(model, data, kappa)
        for fn in tuple(_CONTACT_HOOKS):
            fn(model, data)
        if GYRO_FIX:
            gyro_fix(model, data)
        mujoco.mj_step2(model, data)
        _cap_remember(model, data)
        if _POST_HOOKS:                                              # post-step hooks (register_post_hook); none: unchanged
            for fn in tuple(_POST_HOOKS):
                fn(model, data)
        if auto:
            st = _SPEC_DATA.get(id(data))
            if st is not None:
                st["t"] = data.time
                st["q"] = data.qpos[_spec_pre(model)["qidx"]]


# The step: the one step function for the whole room. Used like mujoco.mj_step(model, data, n).
step = step_capped
