"""The room's step function: MuJoCo's step with corrections for sliding friction, fast-spinning articulated bodies and
predicted contacts. Use it like mujoco.mj_step:

    from robocare.physics import step as sim_contact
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
import math
import weakref

import mujoco
import numba
import numpy as np

from robocare.physics.model import SLEEP_TAG

ELLIPTIC = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)
DISCRETE = int(mujoco.mjtIntegrator.mjINT_DISCRETE)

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


def _history(store, data):
    """This data's entry in a per-room history store (id(data) -> dict with "ref", a weak reference to the data), or None. An entry
    whose id now belongs to another MjData (the old one was collected) is not returned."""
    st = store.get(id(data))
    return st if st is not None and st["ref"]() is data else None


def _new_history(store, data, **fields):
    """A new entry for data in a history store. Its weak reference removes the entry when the data is collected, so a store holds the
    history of live rooms only (rebuilding scenes does not keep old data alive or let the store grow)."""
    k = id(data)

    def gone(ref, k=k, store=store):
        if store.get(k, {}).get("ref") is ref:
            del store[k]

    st = store[k] = dict(ref=weakref.ref(data, gone), **fields)
    return st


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
    st = _history(_CAP_STATE, data)
    if st is None:
        st = _new_history(_CAP_STATE, data)
    w = min(1.0, model.opt.timestep / CAP_TAU_N)
    prev = st.get("C")
    if prev is None or len(prev) != model.nbody:
        prev = np.zeros(model.nbody)
    con = data.contact
    st["C"] = _capacity(
        prev, w, con.efc_address, con.dim, con.geom, con.friction, data.efc_force, model.geom_bodyid, model.body_rootid
    )


@numba.njit(cache=True, boundscheck=True)
def _capacity(prev, w, adr, dim, geom, friction, force, body, root):
    """Preserve the two np.add.at passes in order, including contacts on the same root."""
    cur = np.zeros(len(prev))
    for side in range(2):
        for j in range(len(adr)):
            # Ignore inactive, frictionless and flex contacts.
            if adr[j] >= 0 and dim[j] >= 3 and geom[j, 0] >= 0 and geom[j, 1] >= 0:
                cur[root[body[geom[j, side]]]] += max(force[adr[j]], 0.0) * friction[j, 0]
    for i in range(len(prev)):
        value = cur[i]
        if prev[i] > 0.0:
            value = (1.0 - w) * prev[i] + w * value
        cur[i] = 0.0 if value < 1e-9 and cur[i] == 0.0 else value
    return cur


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
CAP_SKIP_DEPTH = 0.002  # m: a predicted contact is left alone when the engine reports it deeper than this
CAP_SKIPPED = [0]  # predicted contacts left alone so far (diagnostics)


def friction_b0(sr, dw):
    """The engine's friction-row damping b for contacts with reference sr (n x 2: solreffriction, or solref when that is 0) and maximal
    impedance dw (n): (b0, direct). Standard form: 2 / (dw · time constant) with the time constant as written; direct form (negative
    numbers): damping / dw. MuJoCo 4.0.1 applies refsafe to the normal row only (materials.refsafe_tc), never to the friction rows:
    measured from efc_KBIP (0.001 1.5 and 0.003 0.5 give friction b 2002 and 667 at the 2 ms
    step, the written 1 ms and 3 ms, with refsafe on or off)."""
    sr = np.asarray(sr, float)
    direct = sr[:, 0] < 0
    tc = np.maximum(sr[:, 0], 1e-6)
    return np.where(direct, -sr[:, 1] / dw, 2.0 / (dw * tc)), direct


@numba.njit(cache=True, boundscheck=True)
def _sliding_candidates(address, dimension, kind, velocity, threshold, dist, depth):
    """Collect potentially sliding rows in contact order. Preserve NumPy hypot at the boundary."""
    out = np.empty(len(address), np.int64)
    n = 0
    # Gather just the surviving tangents while their contact rows are live.
    # Keep the ordered NumPy hypot below for the final threshold and speed.
    pairs = np.empty((2, len(address)))
    deep = False
    half = threshold * 0.5
    for i, a in enumerate(address):
        if a < 0 or dimension[i] < 3 or kind[a] != ELLIPTIC:
            continue
        # If both tangential components are below half the threshold,
        # the Euclidean norm cannot exceed it. For NaNs fall through.
        if abs(velocity[a + 1]) < half and abs(velocity[a + 2]) < half:
            continue

        pairs[0, n] = velocity[a + 1]
        pairs[1, n] = velocity[a + 2]
        deep |= dist[i] < -depth
        out[n] = i
        n += 1
    return out[:n], pairs, deep


def cap_regulate(model, data, kappa=None, v_stick=None):
    """Call after mj_step1, before mj_step2: set the friction-direction damping of sliding contacts. Returns how many contacts
    were changed."""
    kappa = CAP_KAPPA if kappa is None else kappa
    v_stick = CAP_V_STICK if v_stick is None else v_stick
    n = data.ncon
    st = _history(_CAP_STATE, data)
    if n == 0 or not st or st.get("C") is None or len(st["C"]) != model.nbody:
        return 0
    con = data.contact
    adr = con.efc_address
    idx, pairs, deep = _sliding_candidates(adr, con.dim, data.efc_type, data.efc_vel, v_stick, con.dist, CAP_SKIP_DEPTH)
    n = len(idx)
    if not n:
        return 0
    vt = np.hypot(pairs[0, :n], pairs[1, :n])
    sliding = vt > v_stick
    if not sliding.any():
        return 0
    # Keep NumPy hypot at the strict sliding threshold. Deep contacts
    # still need the engine's true distance test before changing damping.
    skip = 0
    if CAP_SKIP_SPECULATIVE and deep:
        for j in np.flatnonzero(sliding & (con.dist[idx] < -CAP_SKIP_DEPTH)):
            first, second = con.geom[idx[j]]
            if first < 0 or second < 0:
                continue
            roots = model.body_rootid[model.geom_bodyid[[first, second]]]
            if CAP_SKIP_MAX_MASS is not None and all(
                r == 0 or model.body_subtreemass[r] > CAP_SKIP_MAX_MASS for r in roots
            ):
                continue
            if mujoco.mj_geomDistance(model, data, int(first), int(second), 0.05, None) >= -1e-4:
                sliding[j] = False
                skip += 1
        CAP_SKIPPED[0] += skip
    return _limit_friction(
        idx,
        sliding,
        vt,
        con.geom,
        con.solref,
        con.solreffriction,
        con.solimp,
        model.geom_bodyid,
        model.body_rootid,
        model.body_weldid,
        model.body_mocapid,
        model.body_subtreemass,
        st["C"],
        kappa,
        model.opt.timestep,
    )


@numba.njit(cache=True, boundscheck=True, error_model="numpy")
def _limit_friction(
    idx, sliding, vt, geom, normal, friction, impedance, body, roots, weld, mocap, mass, capacity, kappa, h
):
    """Fuse gather, cap and scatter. Preserve both solver reference formats and contact order."""
    changed = 0
    for j, i in enumerate(idx):
        if not sliding[j] or geom[i, 0] < 0 or geom[i, 1] < 0:
            continue
        ac = 0.0
        for side in range(2):
            b = body[geom[i, side]]
            root = roots[b]
            # A support welded to the world contributes no acceleration.
            if weld[b] != 0 and mocap[root] < 0 and mass[root] > 0:
                ac += capacity[root] * (1.0 / max(mass[root], 1e-12))
        x = kappa * ac
        room = vt[j] - h * x
        if not (ac > 0 and room > 1e-9):
            continue
        # As in friction_b0, refsafe applies to the normal row only.
        # The direct form stores negative stiffness and damping.
        ref = friction if friction[i, 0] != 0.0 else normal
        stiff = ref[i, 0]
        dw = impedance[i, 1]
        direct = stiff < 0
        b0 = -ref[i, 1] / dw if direct else 2.0 / (dw * max(stiff, 1e-6))
        limit = x / room
        if 0 < limit < b0:
            friction[i, 0] = stiff if direct else 2.0 / (dw * limit)
            friction[i, 1] = -limit * dw if direct else 1.0
            changed += 1
    return changed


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
# integrator="implicit" (the engine's own full derivative) and an independent rigid body without the key joints, segment by segment.
# Uncorrected, the high-speed rotation diverges. The correction leaves motion below the gate unchanged.
GYRO_FIX = True  # always enabled in the benchmark
GYRO_GATE = 5.0  # rad/s; at 5 rad/s the explicit growth (h·Ω)²/2 is about 1.25e-5 per step at 1 ms (5e-5 at the former
#                             2 ms) and can be ignored; the gate could be 10 rad/s at 1 ms, but the check costs 9 µs when not triggered
GYRO_MAX_MASS = 5.0  # kg; hand-held items. Robots, the resident and furniture are excluded (they rarely spin this fast)
GYRO_COUNT = [0, 0]  # corrections applied, corrections skipped by the safeguards (diagnostics)
_GYRO_MODEL = {}  # id(model) -> (weakref(model), (root bodies, [(root, first body of the tree, body count)]))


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
        if (
            model.body_parentid[b] != 0 or model.dof_damping[model.jnt_dofadr[j]] >= 1e6
        ):  # parked screw-cap stand-ins (PARK_DAMPING) are skipped
            continue
        t = int(model.body_treeid[b])
        if t < 0 or model.tree_dofnum[t] <= 6 or float(model.body_subtreemass[b]) > GYRO_MAX_MASS:
            continue
        roots.append(b)
        trees.append((b, int(model.tree_bodyadr[t]), int(model.tree_bodynum[t])))
    pre = (np.array(roots, int), trees)
    _GYRO_MODEL[k] = (weakref.ref(model), pre)
    return pre


@numba.njit(cache=True)
def _any_fast_spin(roots, velocity, gate2):
    """Check the same three terms before gathering a full array of angular velocities."""
    for b in roots:
        x, y, z = velocity[b, 0], velocity[b, 1], velocity[b, 2]
        if (x * x + y * y) + z * z > gate2:
            return True
    return False


def gyro_fix(model, data):
    """Call after mj_step1, before mj_step2: apply the implicit gyroscopic step to fast-spinning free bodies with joints (see
    above). Returns the number of trees above the gate in this step (including those skipped by the safeguards)."""
    roots, trees = _gyro_pre(model)
    if not len(roots) or not _any_fast_spin(roots, data.cvel, GYRO_GATE * GYRO_GATE):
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
        ci = data.cinert[a0 : a0 + nb].sum(0)
        I = np.array([[ci[0], ci[3], ci[4]], [ci[3], ci[1], ci[5]], [ci[4], ci[5], ci[2]]])
        Iw = I @ w
        g = np.cross(w, Iw)
        J = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]]) @ I - np.array(
            [[0.0, -Iw[2], Iw[1]], [Iw[2], 0.0, -Iw[0]], [-Iw[1], Iw[0], 0.0]]
        )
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
# Skip the detailed geom sweep when no body pair can reach the threshold.
# Before each mj_step1 this estimates the same quantity: the largest sweep S_b of every moving body (current qvel; cdof and
# positions from the previous step, the one-step rotation is negligible), compared with the thinnest half-size among the bodies it
# may pair with; if S_b ≥ SPEC_SAFETY x that half-size the flag is on for the whole step, otherwise it is off for this step (and
# restored right after the step).
# The factor leaves a margin of one half, so the decision can only err towards "on". Models with speculative off are left alone.
# When data does not continue from the previous step (time does not match, qpos changed a lot, first time seen), the step counts
# as "on".
SPEC_AUTO = True  # always on
SPEC_SAFETY = 0.5  # threshold for "fast" = 0.5 x the thinnest half-size (the engine uses 1x)
SPEC_PAD = 0.01  # extra distance (m) between bounding spheres when judging "may pair"
_SPEC_BIT = int(mujoco.mjtEnableBit.mjENBL_SPECULATIVE)
_NCCD_BIT = int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
_SPEC_MODEL = {}  # id(model) -> (weakref(model), precomputed data)
_SPEC_DATA = {}  # id(data) -> dict(ref, t, q, on, steps, on_steps)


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
    ok = (
        (gt == int(G.mjGEOM_SPHERE))
        | (gt == int(G.mjGEOM_CAPSULE))
        | (gt == int(G.mjGEOM_ELLIPSOID))
        | (gt == int(G.mjGEOM_CYLINDER))
        | (gt == int(G.mjGEOM_BOX))
        | (gt == int(G.mjGEOM_MESH))
    )
    gb = model.geom_bodyid
    ms_g = model.geom_aabb[:, 3:].min(1)
    nb = model.nbody
    ms_b = np.full(nb, np.inf)
    np.minimum.at(ms_b, gb[ok], ms_g[ok])
    has = np.isfinite(ms_b)
    canc = (model.body_contype != 0) | (model.body_conaffinity != 0)
    if model.npair:  # explicit <pair> geoms collide regardless of contype / conaffinity
        canc[gb[model.pair_geom1]] = True
        canc[gb[model.pair_geom2]] = True
    weld = model.body_weldid
    plane = np.zeros(nb, bool)
    plane[gb[gt == int(G.mjGEOM_PLANE)]] = True
    # bodies that pair with every body: the world body with geoms, bodies without dofs that carry a plane (the first part of the
    # broad phase)
    always = canc & (((np.arange(nb) == 0) & (model.body_geomnum > 0)) | ((model.body_dofnum[weld] == 0) & plane))
    ms_always = float(ms_b[always & has].min()) if (always & has).any() else np.inf
    # bounding sphere of each body (centre and radius in the body frame, non-plane geoms only)
    cen = np.zeros((nb, 3))
    rad = np.zeros(nb)
    for b in np.flatnonzero(has):
        # A body's geoms are contiguous. Scanning all scene geoms here is quadratic.
        first = model.body_geomadr[b]
        g = first + np.flatnonzero(ok[first : first + model.body_geomnum[b]])
        p = model.geom_pos[g]
        c = 0.5 * (p.min(0) + p.max(0))
        cen[b] = c
        rad[b] = float((np.linalg.norm(p - c, axis=1) + model.geom_rbound[g]).max())
    # Moving bodies that can be in a body pair at all: a body without any colliding geom (body_contype = body_conaffinity = 0,
    # e.g. the kinematic resident's shapes) never reaches bodyPairHasFastGeom, so its sweep cannot switch anything on.
    dyn = np.flatnonzero(
        has & (weld != 0) & canc
    )  # moving bodies (the engine counts 0 sweep for geoms with weldid 0; mocap included)
    cand_pair = np.flatnonzero(has & canc)  # bodies that may pair with others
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
    pre = dict(
        dyn=dyn,
        A=A,
        cen=cen,
        rad=rad,
        ms_b=ms_b,
        ms_always=ms_always,
        root=model.body_rootid[dyn],
        ms_global=float(ms_b[has].min()) if has.any() else np.inf,
        cand_pair=cand_pair,
        always=always,
        gsel=gsel,
        gsel_body=gb[gsel],
        gsel_sphere=(gt[gsel] == int(G.mjGEOM_SPHERE)),
        gsel_rb=model.geom_rbound[gsel],
        pos_of_dyn=np.full(nb, -1, np.int64),
    )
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
    tracked = np.zeros(model.nq, dtype=np.bool_)
    trees = set(trees)
    for j in range(model.njnt):
        if model.body_treeid[model.jnt_bodyid[j]] in trees:
            a0 = int(model.jnt_qposadr[j])
            a1 = int(model.jnt_qposadr[j + 1]) if j + 1 < model.njnt else model.nq
            tracked[a0:a1] = True
    pre["tracked"] = tracked
    _SPEC_MODEL[k] = (weakref.ref(model), pre)
    return pre


def _cross(a, b):
    return np.stack(
        [
            a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
            a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
        ],
        1,
    )


def _velocity_blocks(chains):
    """Bound every velocity column read by a consecutive block of body chains."""
    blocks = []
    for start in range(0, chains.shape[0], 32):
        stop = min(start + 32, chains.shape[0])
        cols = chains.indices[chains.indptr[start] : chains.indptr[stop]]
        if cols.size:
            blocks.append((start, stop, cols.min(), cols.max() + 1))
    return np.array(blocks, np.int64).reshape(-1, 4)


def spec_needed(model, data):
    """Whether speculative contacts are needed in this step (by the measure above; errs only towards on). Returns bool.
    One compiled pass (_spec_kernel) over the moving bodies; the same answer as _spec_needed_reference."""
    P = _spec_pre(model)
    if not len(P["dyn"]) or not np.isfinite(P["ms_global"]):
        return False
    K = P.get("kernel_args")
    if K is None:
        i64, f64 = (lambda a: np.ascontiguousarray(a, np.int64)), (lambda a: np.ascontiguousarray(a, np.float64))
        A = P["A"]
        K = P["kernel_args"] = (
            i64(A.indptr),
            i64(A.indices),
            i64(P["dyn"]),
            f64(P["cen_dyn"]),
            f64(P["rad_dyn"]),
            i64(P["root"]),
            f64(P["ms_b"]),
            float(P["ms_always"]),
            float(P["ms_global"]),
            i64(P["zero_dofs"]),
            i64(P["g_start"]),
            i64(P["g_count"]),
            i64(P["g_sorted"]),
            np.ascontiguousarray(P["g_sorted_sphere"], np.bool_),
            f64(P["g_sorted_rb"]),
            i64(P["cp_sorted"]),
            f64(P["cp_sorted_ms"]),
            f64(P["cen"]),
            f64(P["rad"]),
            _velocity_blocks(A),
        )
    return bool(
        _spec_kernel(
            float(model.opt.timestep), data.qvel, data.cdof, data.xmat, data.xpos, data.subtree_com, data.geom_xpos, *K
        )
    )


@numba.njit(cache=True)
def _spec_kernel(
    h,
    qv,
    cdof,
    xmat,
    xpos,
    scom,
    gxpos,
    indptr,
    indices,
    dyn,
    cen_dyn,
    rad_dyn,
    root,
    ms_b,
    ms_always,
    ms_global,
    zero_dofs,
    g_start,
    g_count,
    g_sorted,
    g_sphere,
    g_rb,
    cp_sorted,
    cp_ms,
    cen,
    rad,
    blocks,
):
    """spec_needed's measure, body by body. Every quantity is computed with the operations of _spec_needed_reference in its order
    (sums over the dofs in the order of the sparse matrix A, the three-term sums of the frame rotation as (x + z) + y, as the numpy
    einsum there does; no fused multiply-add), so the sweeps are the same to the last bit. The reference's early look at the 8
    likeliest bodies only shortens its search; the answer does not depend on it."""
    for j in zero_dofs:
        if qv[j] != 0.0:
            return True
    thr0 = SPEC_SAFETY * ms_global
    cv = np.empty(6)
    # Resolve a candidate while its velocity is live. Only survivors of the
    # exact sweep need a second pass over possible collision partners.
    kept = []
    smax = -np.inf
    # Skip whole spans of stationary bodies with a contiguous velocity
    # scan. An unrelated moving dof inside a span only causes extra work.
    for start, stop, lo, hi in blocks:
        moving = False
        for j in range(lo, hi):
            moving |= qv[j] != 0.0
        if not moving:
            continue
        for i in range(start, stop):
            # Skip the six component sums for a body whose entire chain is at rest.
            for jj in range(indptr[i], indptr[i + 1]):
                if qv[indices[jj]] != 0.0:
                    break
            else:
                continue
            for k in range(6):
                cv[k] = 0.0
            for jj in range(indptr[i], indptr[i + 1]):
                j = indices[jj]
                for k in range(6):
                    cv[k] += cdof[j, k] * qv[j]
            if cv[0] == 0.0 and cv[1] == 0.0 and cv[2] == 0.0 and cv[3] == 0.0 and cv[4] == 0.0 and cv[5] == 0.0:
                continue  # at rest up to its tree's root: a sweep bound of exactly 0 is never a candidate
            b, r = dyn[i], root[i]
            wn = math.sqrt((cv[0] * cv[0] + cv[1] * cv[1]) + cv[2] * cv[2])
            p0 = xpos[b, 0] + ((xmat[b, 0] * cen_dyn[i, 0] + xmat[b, 2] * cen_dyn[i, 2]) + xmat[b, 1] * cen_dyn[i, 1])
            p1 = xpos[b, 1] + ((xmat[b, 3] * cen_dyn[i, 0] + xmat[b, 5] * cen_dyn[i, 2]) + xmat[b, 4] * cen_dyn[i, 1])
            p2 = xpos[b, 2] + ((xmat[b, 6] * cen_dyn[i, 0] + xmat[b, 8] * cen_dyn[i, 2]) + xmat[b, 7] * cen_dyn[i, 1])
            d0, d1, d2 = p0 - scom[r, 0], p1 - scom[r, 1], p2 - scom[r, 2]
            v0 = cv[3] + (cv[1] * d2 - cv[2] * d1)
            v1 = cv[4] + (cv[2] * d0 - cv[0] * d2)
            v2 = cv[5] + (cv[0] * d1 - cv[1] * d0)
            s_ub = (math.sqrt((v0 * v0 + v1 * v1) + v2 * v2) + wn * rad_dyn[i]) * h
            if not (s_ub >= thr0 and s_ub > 0):
                continue
            s = -np.inf
            for q in range(g_start[i], g_start[i] + g_count[i]):
                g = g_sorted[q]
                d0, d1, d2 = gxpos[g, 0] - scom[r, 0], gxpos[g, 1] - scom[r, 1], gxpos[g, 2] - scom[r, 2]
                v0 = cv[3] + (cv[1] * d2 - cv[2] * d1)
                v1 = cv[4] + (cv[2] * d0 - cv[0] * d2)
                v2 = cv[5] + (cv[0] * d1 - cv[1] * d0)
                sg = math.sqrt((v0 * v0 + v1 * v1) + v2 * v2) * h + (0.0 if g_sphere[q] else wn * g_rb[q] * h)
                if s == s and (sg > s or sg != sg):  # as np.maximum: a NaN is kept
                    s = sg
            if s >= SPEC_SAFETY * min(ms_b[b], ms_always) and s > 0:
                return True
            if s >= thr0 and s > 0:
                kept.append((b, p0, p1, p2, s))
                smax = max(smax, s)
    if not kept:
        return False
    lim = smax / SPEC_SAFETY  # partners thin enough to matter: cp_ms is sorted (np.searchsorted, side right)
    npart = np.searchsorted(cp_ms, lim, side="right")
    if npart == 0:
        return False
    # A single conservative box bounds all movers. Reject distant
    # partners before the per-mover loop. The extra padding is for
    # this prefilter only; the original distance test is unchanged.
    xmin = ymin = zmin = np.inf
    xmax = ymax = zmax = -np.inf
    for b, p0, p1, p2, s in kept:
        r = rad[b] + s + thr0 + 2 * SPEC_PAD
        xmin, xmax = min(xmin, p0 - r), max(xmax, p0 + r)
        ymin, ymax = min(ymin, p1 - r), max(ymax, p1 + r)
        zmin, zmax = min(zmin, p2 - r), max(zmax, p2 + r)
    # Share each partner transform across all moving candidates. Only
    # partners thin enough for the current candidate can change the answer.
    for t in range(npart):
        p = cp_sorted[t]
        q0 = xpos[p, 0] + ((xmat[p, 0] * cen[p, 0] + xmat[p, 2] * cen[p, 2]) + xmat[p, 1] * cen[p, 1])
        if q0 + rad[p] < xmin or q0 - rad[p] > xmax:
            continue
        q1 = xpos[p, 1] + ((xmat[p, 3] * cen[p, 0] + xmat[p, 5] * cen[p, 2]) + xmat[p, 4] * cen[p, 1])
        if q1 + rad[p] < ymin or q1 - rad[p] > ymax:
            continue
        q2 = xpos[p, 2] + ((xmat[p, 6] * cen[p, 0] + xmat[p, 8] * cen[p, 2]) + xmat[p, 7] * cen[p, 1])
        if q2 + rad[p] < zmin or q2 - rad[p] > zmax:
            continue
        threshold = SPEC_SAFETY * cp_ms[t]
        for b, p0, p1, p2, s in kept:
            if p == b or s < threshold:
                continue
            e0, e1, e2 = p0 - q0, p1 - q1, p2 - q2
            if math.sqrt((e0 * e0 + e1 * e1) + e2 * e2) <= rad[b] + rad[p] + s + thr0 + SPEC_PAD:
                return True
    return False


def _spec_needed_reference(model, data):
    """spec_needed as it was before it skipped the bodies at rest and kept the index arrays: kept only for the comparison test (the same
    answer at every step)."""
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
    cv = P["A"] @ (data.cdof * qv[:, None])  # (body, 6): [ω, v], reference point is the subtree_com of the tree root
    w = cv[:, :3]
    wn = np.sqrt((w * w).sum(1))
    xm = data.xmat[dyn].reshape(-1, 3, 3)
    pc = data.xpos[dyn] + np.einsum("bij,bj->bi", xm, P["cen_dyn"])  # bounding sphere centre (world frame)
    vp = cv[:, 3:] + _cross(w, pc - data.subtree_com[P["root"]])
    s_ub = (np.sqrt((vp * vp).sum(1)) + wn * P["rad_dyn"]) * h  # upper bound of the sweep of any geom in the body
    thr0 = SPEC_SAFETY * P["ms_global"]
    c = np.flatnonzero((s_ub >= thr0) & (s_ub > 0))  # the engine needs sweep >= min half-size AND sweep > 0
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
    if len(c) > 8:  # many things moving (disturbed): check the likeliest "fast" ones first and stop when enough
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


@numba.njit(cache=True)
def _continuous(qpos, last, tracked):
    valid = True
    for j in range(len(qpos)):
        valid &= (not tracked[j]) | (abs(qpos[j] - last[j]) < 1e-3)
    return valid


def _spec_begin(model, data):
    """Call before mj_step1: switch speculative contacts off when not needed. Returns the enableflags to restore (None when
    unchanged)."""
    flags = int(model.opt.enableflags)
    if not (flags & _SPEC_BIT) or (int(model.opt.disableflags) & _NCCD_BIT):
        return None
    st = _history(_SPEC_DATA, data)
    if st is None:
        st = _new_history(_SPEC_DATA, data, t=None, q=None, steps=0, on_steps=0)
    # Copy qpos as one contiguous block at each boundary. Only the original
    # collidable coordinates participate in the continuity test.
    tracked = _spec_pre(model)["tracked"]
    fresh = (
        st["t"] is not None
        and st["t"] == data.time
        and st["q"] is not None
        and len(st["q"]) == len(tracked)
        and _continuous(data.qpos, st["q"], tracked)
    )
    on = (not fresh) or spec_needed(model, data)
    st["steps"] += 1
    st["on_steps"] += int(on)
    if on:
        return None
    model.opt.enableflags = flags & ~_SPEC_BIT  # one thread per model assumed (see physics/contacts.py, Contacts._seed)
    return flags


def _remember_position(data):
    # Histories are private to each MjData. Snapshots and restores copy the
    # array, so both boundaries can reuse one owned buffer without aliasing.
    st = _history(_SPEC_DATA, data)
    if st is not None:
        st["t"] = data.time
        q = data.qpos
        buf = st["q"]
        if buf is None or buf.shape != q.shape or buf.dtype != q.dtype:
            st["q"] = q.copy()
        else:
            buf[:] = q


def _spec_end(model, data, flags):
    if flags is not None:
        model.opt.enableflags = flags
    _remember_position(data)


def spec_stats(data):
    """Statistics of the on-demand switch: dict(steps stepped, on_steps of which with speculative contacts on)."""
    st = _history(_SPEC_DATA, data)
    return dict(steps=st["steps"], on_steps=st["on_steps"]) if st else dict(steps=0, on_steps=0)


# ================================================================== the history this module keeps per room, for checkpoints
# Two things here depend on what happened before the present step and live outside the engine's state: the running average of each
# tree's friction capacity that the cap uses (_CAP_STATE), and the record by which predicted contacts are switched on only when
# needed (_SPEC_DATA). A room restored from a
# checkpoint must get them back, or its sliding contacts are regulated from a different history than the room that went on
# (without them, two robots differed by 1e-9 to 1e-7 from the first sliding wheel contact on). Other modules that keep
# such history register theirs with register_state.
_EXTRA_STATE = {}  # name -> (capture(data) -> picklable or None, restore(data, saved))


def register_state(name, capture, restore):
    _EXTRA_STATE[name] = (capture, restore)


def _plain_copy(d):
    return {
        k: (v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v)) for k, v in (d or {}).items() if k != "ref"
    }


def capture_state(data):
    """Everything the physics modules remember about this room besides the engine's own state."""
    return dict(
        cap=_plain_copy(_history(_CAP_STATE, data)),
        spec=_plain_copy(_history(_SPEC_DATA, data)),
        extra={name: cap(data) for name, (cap, _) in _EXTRA_STATE.items()},
    )


def restore_state(data, saved):
    k = id(data)
    for store, key in ((_CAP_STATE, "cap"), (_SPEC_DATA, "spec")):
        got = _plain_copy(saved.get(key))
        if not got:
            store.pop(k, None)
        else:
            _new_history(store, data, **got)
    for name, (_, rest) in _EXTRA_STATE.items():
        rest(data, (saved.get("extra") or {}).get(name))


@numba.njit(cache=True, boundscheck=True)
def _panel_row(start, geom, adr, velocity, ref, dist, users, bounds, body, counts, onset, limits):
    """Inspect only this step's active, approaching contacts. No allocation on a quiet step."""
    for i in range(start, len(adr)):
        a = adr[i]
        if a < 0 or velocity[a] >= -0.3 or ref[i, 0] <= 0 or ref[i, 1] <= 0:
            continue
        left, right = geom[i, 0], geom[i, 1]
        if left < 0 or right < 0:
            continue
        for g, p in ((left, right), (right, left)):
            if users[g, 0] != onset or users[g, 1] not in limits:
                continue
            half = min(bounds[g, 3], bounds[g, 4], bounds[g, 5])
            # A thin piece can be entirely inside a marked panel well
            # before reaching its midplane. Start damping within one
            # piece thickness, but never earlier than half the normal
            # threshold. A small part of a compound object (e.g. a
            # planter foot) gives no bound on the whole object's size.
            if users[g, 1] == limits[0] and counts[body[p]] == 1:
                thickness = 2.0 * min(bounds[p, 3], bounds[p, 4], bounds[p, 5])
                half = min(half, max(0.5 * half, thickness))
            travel = max(0.0, -dist[i]) - velocity[a] * ref[i, 0] * 0.5
            if half > 0 and travel > onset * half:
                u = min(1.0, (travel / half - onset) / (1.0 - onset))
                return i, g, p, u * u * (3.0 - 2.0 * u)
    return -1, -1, -1, 0.0


def _damp_panel(model, data):
    """Retain ordinary contact until the estimated stopping distance approaches half the panel thickness.

    For normal viscous damping b = 2/tc, free decay from speed v travels v/b.
    As compression plus that travel reaches the panel's midplane, blend into
    stronger damping while retaining the pair's reference spring (tc * ratio).
    The solver still resolves the contact and integrates the complete motion.
    """
    from . import materials

    onset = materials.PANEL_RESPONSE[0]
    c = data.contact
    i = -1
    while True:
        i, g, p, weight = _panel_row(
            i + 1,
            c.geom,
            c.efc_address,
            data.efc_vel,
            c.solref,
            c.dist,
            model.geom_user,
            model.geom_aabb,
            model.geom_bodyid,
            model.body_geomnum,
            onset,
            materials.PANEL_LIMITS,
        )
        if i < 0:
            return
        if model.geom_priority[g] != model.geom_priority[p]:
            continue
        if c.dist[i] < -CAP_SKIP_DEPTH and mujoco.mj_geomDistance(model, data, g, p, 0.1, None) > c.dist[i] + 0.0001:
            continue  # leave speculative stopping constraints alone
        tc, ratio = c.solref[i]
        own_tc, own_ratio = model.geom_solref[g]
        limit = model.geom_user[g, 1]
        fast_tc, fast_ratio = materials.series_solref((limit, own_tc * own_ratio / limit), model.geom_solref[p])
        if not 0 < fast_tc < tc or fast_ratio <= ratio:
            continue
        zeta = ratio + weight * (fast_ratio - ratio)
        c.solref[i] = tc * ratio / zeta, zeta


_FREE = int(mujoco.mjtJoint.mjJNT_FREE)
_BALL = int(mujoco.mjtJoint.mjJNT_BALL)
_SPHERE = int(mujoco.mjtGeom.mjGEOM_SPHERE)
_CYLINDER = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
_SLEEP = int(mujoco.mjtEnableBit.mjENBL_SLEEP)
_FRESH = -(1 + int(mujoco.mjMINAWAKE))


# A swinging chain can pass through an entire 10 ms sleep window near a
# turning point. In S04 a .2 mm/s limit kept the extra link displacement
# in the 3 s after sleeping below .5 mm for a .05–1 N lateral pulse sweep.
_LINK_SPEED = 0.0002
_SLEEP_SHAPES = weakref.WeakKeyDictionary()


def _sleep_shapes(model):
    """Classify by topology once. The marked thresholds remain live model inputs."""
    shapes = _SLEEP_SHAPES.get(model)
    if shapes is None:
        # Consecutive ball-jointed links can accumulate angular velocity.
        # Telescoping rigid sections with separate pivots do not form such a chain.
        ball = np.zeros(model.nbody, bool)
        ball[model.jnt_bodyid[model.jnt_type == _BALL]] = True
        chains = np.zeros(model.ntree, bool)
        chains[model.body_treeid[ball & ball[model.body_parentid]]] = True
        roots = model.tree_bodyadr
        free = model.jnt_type[model.body_jntadr[roots]] == _FREE
        single = np.flatnonzero(free & (model.tree_bodynum == 1) & (model.body_geomnum[roots] == 1))
        g = model.body_geomadr[roots[single]]
        rolling = np.full(model.ntree, -1, np.int32)
        kind = model.geom_type[g]
        rolling[single] = np.where((kind == _SPHERE) | (kind == _CYLINDER), g, -1)
        _SLEEP_SHAPES[model] = shapes = free, chains, rolling
    return shapes


@numba.njit(cache=True, boundscheck=True)
def _links_moving(root, count, cvel, xipos, com, tol):
    # A chain of ball joints can still swing quickly even when the weighted
    # speed of each joint in isolation is small. Shift each link's spatial
    # velocity from the root subtree CoM to the link's own CoM.
    for b in range(root, root + count):
        x = xipos[b, 0] - com[0]
        y = xipos[b, 1] - com[1]
        z = xipos[b, 2] - com[2]
        vx = cvel[b, 3] + cvel[b, 1] * z - cvel[b, 2] * y
        vy = cvel[b, 4] + cvel[b, 2] * x - cvel[b, 0] * z
        vz = cvel[b, 5] + cvel[b, 0] * y - cvel[b, 1] * x
        if vx * vx + vy * vy + vz * vz >= tol * tol:
            return True
    return False


@numba.njit(cache=True, boundscheck=True)
def _defer_rolling(countdown, candidates, kind, size, xmat, cvel, gravity, geom, address, frame, dim, friction):
    # A ball or a round body on its side can spend the whole sleep window
    # accelerating slowly downhill. On a single supporting plane the torque
    # per unit mass about the contact is r * (n x g). Rolling friction can
    # balance up to mu_roll * |n . g| (mu_roll is a length, zero for dim < 6).
    gx, gy, gz = gravity
    for tree, g, body in candidates:
        spin = math.sqrt(cvel[body, 0] ** 2 + cvel[body, 1] ** 2 + cvel[body, 2] ** 2) * size[g, 0]
        if spin < 1e-6:  # no response, e.g. welded to the support
            continue
        found = False
        nx = ny = nz = lever = 0.0
        for i in range(len(address)):
            if address[i] < 0 or (geom[i, 0] != g and geom[i, 1] != g):
                continue
            sign = 1.0 if geom[i, 1] == g else -1.0
            x, y, z = sign * frame[i, 0], sign * frame[i, 1], sign * frame[i, 2]
            if found and x * nx + y * ny + z * nz < 1.0 - 1e-6:
                found = False  # multiple supports can brace the body
                break
            found = True
            nx, ny, nz = x, y, z
            if dim[i] == 6:
                lever = max(lever, friction[i, 3], friction[i, 4])
        load = -(nx * gx + ny * gy + nz * gz)
        if not found or load <= 0:
            continue
        x, y, z = ny * gz - nz * gy, nz * gx - nx * gz, nx * gy - ny * gx
        if kind[g] == _CYLINDER:
            # Only the torque about the cylinder's own axis drives a roll.
            if abs(nx * xmat[g, 2] + ny * xmat[g, 5] + nz * xmat[g, 8]) > 0.001:
                continue  # standing on an end or rocking on an edge
            drive = abs(x * xmat[g, 2] + y * xmat[g, 5] + z * xmat[g, 8])
        else:
            drive = math.sqrt(x * x + y * y + z * z)
        # Ignore a residual drive below 1 mm/s². A pushed roller can
        # still coast on the incline just below breakaway.
        if drive > 0.001 and (drive > load * lever / size[g, 0] + 0.001 or spin >= 0.001):
            countdown[tree] = _FRESH


@numba.njit(cache=True, boundscheck=True)
def _defer_slow_roots(
    countdown,
    awake_dofs,
    nv,
    dof_tree,
    tree_size,
    qvel,
    length,
    roots,
    body_user,
    scene_tol,
    sizes,
    cvel,
    xipos,
    subtree_com,
    body_root,
    free,
    chains,
    rolling,
):
    candidates = []
    # mj_step1 has updated the active DOFs after contact and equality wakes.
    # These are in model order, and a tree's DOFs are active as a unit.
    k = 0
    while k < nv:
        first = awake_dofs[k]
        tree = dof_tree[first]
        k += tree_size[tree]
        if not _FRESH < countdown[tree] < 0:
            continue
        body = roots[tree]
        if chains[tree] and _links_moving(
            body, sizes[tree], cvel, xipos, subtree_com[body_root[body]], min(scene_tol, _LINK_SPEED)
        ):
            countdown[tree] = _FRESH
            continue
        if not free[tree]:
            continue
        if countdown[tree] >= -2 and rolling[tree] >= 0:
            candidates.append((tree, rolling[tree], body))
        if body_user.shape[1] < 2 or body_user[body, 0] != SLEEP_TAG:
            continue
        tol = body_user[body, 1]
        if not 0 < tol < scene_tol:
            continue
        for i in range(first, first + 6):
            if abs(qvel[i]) * length[i] >= tol:
                countdown[tree] = _FRESH
                break
    if candidates:
        return np.array(candidates)


def prewarm_contacts(model):
    """Compile both contact layouts before timing a discrete episode.

    A view into a contact struct is contiguous at length one and strided
    at length two. Settling may exercise only one layout. Inactive rows
    and empty indices keep every write on private arrays.
    """
    if model.opt.integrator != DISCRETE:
        return
    from . import materials

    empty = np.empty(0)
    for n in (1, 2):
        indices = np.full((n, 4), -1, np.int32)
        address, dim, geom = indices[:, 0], indices[:, 1], indices[:, 2:]
        rows = np.zeros((n, 16))
        ref, friction = rows[:, :2], rows[:, 2:7]
        idx, _, _ = _sliding_candidates(address, dim, np.empty(0, np.int32), empty, 0.0, rows[:, 14], CAP_SKIP_DEPTH)
        _limit_friction(
            idx,
            np.empty(0, bool),
            empty,
            geom,
            ref,
            rows[:, 7:9],
            rows[:, 9:14],
            model.geom_bodyid,
            model.body_rootid,
            model.body_weldid,
            model.body_mocapid,
            model.body_subtreemass,
            empty,
            CAP_KAPPA,
            model.opt.timestep,
        )
        _capacity(empty, 1.0, address, dim, geom, friction, empty, model.geom_bodyid, model.body_rootid)
        _panel_row(
            0,
            geom,
            address,
            empty,
            ref,
            rows[:, 14],
            model.geom_user,
            model.geom_aabb,
            model.geom_bodyid,
            model.body_geomnum,
            materials.PANEL_RESPONSE[0],
            materials.PANEL_LIMITS,
        )
        _defer_rolling(
            np.empty(0, np.int32),
            np.empty((0, 3), np.int32),
            model.geom_type,
            model.geom_size,
            np.empty((0, 9)),
            np.empty((0, 6)),
            model.opt.gravity,
            geom,
            address,
            rows[:, :9],
            dim,
            friction,
        )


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
                if f is not None:
                    model.opt.enableflags = f
            # A hook can take a snapshot between the two half steps.
            # Otherwise only the integrated state is observed next tick.
            if _CONTACT_HOOKS or _POST_HOOKS:
                _remember_position(data)
        else:
            mujoco.mj_step1(model, data)
        cap_regulate(model, data, kappa)
        if model.nuser_geom >= 2 and data.ncon:
            _damp_panel(model, data)
        for fn in tuple(_CONTACT_HOOKS):
            fn(model, data)
        if GYRO_FIX:
            gyro_fix(model, data)
        if data.ntree_awake and model.opt.enableflags & _SLEEP:
            check = _defer_slow_roots(
                data.tree_asleep,
                data.dof_awake_ind,
                data.nv_awake,
                model.dof_treeid,
                model.tree_dofnum,
                data.qvel,
                model.dof_length,
                model.tree_bodyadr,
                model.body_user,
                model.opt.sleep_tolerance,
                model.tree_bodynum,
                data.cvel,
                data.xipos,
                data.subtree_com,
                model.body_rootid,
                *_sleep_shapes(model),
            )
            if check is not None and data.ncon:
                c = data.contact
                _defer_rolling(
                    data.tree_asleep,
                    check,
                    model.geom_type,
                    model.geom_size,
                    data.geom_xmat,
                    data.cvel,
                    model.opt.gravity,
                    c.geom,
                    c.efc_address,
                    c.frame,
                    c.dim,
                    c.friction,
                )
        mujoco.mj_step2(model, data)
        _cap_remember(model, data)
        if _POST_HOOKS:  # post-step hooks (register_post_hook); none: unchanged
            for fn in tuple(_POST_HOOKS):
                fn(model, data)
        if auto:
            _remember_position(data)


# The step: the one step function for the whole room. Used like mujoco.mj_step(model, data, n).
step = step_capped
