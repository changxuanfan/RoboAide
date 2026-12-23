"""Air drag on light, large-area items (paper, tissues, letters, bags, wrappers) and on nothing else.

An item gets drag by carrying a fluid proxy in its object description: the body field "fluid" (asset.py) makes the asset emit a
non-colliding, massless box geom "<prefix><body>_fluid" with fluidshape="ellipsoid" and fluidcoef (blunt, slender, angular, Kutta,
Magnus). Sheets/paper/tissue/letters "1.3 0.25 1.5 1.0 1.0" (flutter-equivalent Cd 2.04: A4 1 m in 1.31 s, tissue 2.27 s), bags and
wrappers "0.745 0.25 1.5 1.0 1.0" (Cd 1.17), from measured drop times.

MuJoCo has no per-body switch for the medium: once opt.density > 0, every body with mass gets fluid forces, the ellipsoid model if one
of its geoms has geom_fluid[0] (interaction) > 0, else the inertia-box model (a curtain segment 43 % g at 1 m/s). So install() masks
every other body exactly:
  - each moving body (body_weldid != 0) without a proxy: all its geom_fluid rows zero, interaction 1 on one geom (the ellipsoid model
    with zero coefficients and zero virtual mass gives exactly 0 force; viscosity is 0, so there is no Stokes term either);
  - a moving body with mass but no geom cannot be masked after compiling: prepare_spec() gives it a non-colliding, massless filler
    sphere (radius 1e-5 m at its CoM, group 5) before compiling, only when the spec has a proxy. Static bodies need nothing (no dof receives their force).
  - mj_setConst recomputes the virtual mass of every interaction > 0 geom, so every setConst caller must call set_const() here (or
    reapply() right after its own mj_setConst): roboaide/behaviors/core.py, resident/body.py, resident/household.py.
Switch: ENABLED (default True). OFF, or a model without proxies: nothing is touched (density stays 0, bit-identical to base). The
proxies themselves change nothing while the medium is off (non-colliding, massless, never thinner than the body's thinnest collision
geom, so the on-demand speculative threshold is unchanged).
AWAKE_ONLY: a post-step hook (physics/step.py register_post_hook) keeps opt.density at 0 while every proxy body sleeps, so a resting
room pays nothing (measured S01/S03/S05 idle -0.2..+0.5 %, an item falling +0.6..+5 % over 3 s; always-on: +2.5..+4.8 % idle).
The switch is history (the hook sets it after each step for the next one) and lives in the model, outside the engine's state: install()
registers it with step.register_state, so a room restored from a checkpoint steps with the medium the saved room had.
Use: spec -> prepare_spec(spec) -> compile -> install(model, data) (harness: Backend.__init__)."""
import weakref

import mujoco
import numpy as np

ENABLED = True
DENSITY = 1.2               # kg/m^3, air at 20 C
VISCOSITY = 0.0             # 1.8e-5 changes sheets < 0.1 % but would leave a Stokes force on the masked bodies
SUFFIX = "_fluid"           # proxy geom name suffix (asset.py)
FILLER_NAME = "_fluidfill"  # filler geom name suffix (prepare_spec)
MOVING_ONLY = True          # ... and only while one of them moves (|v| > V_ON or |w| > W_ON on its tree's free joint).
                            # A paper item lying awake gets ~0 drag anyway (quadratic, no viscosity); the medium costs ~1.4 ms/step in
                            # S05 with every tree awake (inertia-box/ellipsoid evaluation on every body), so it stays off until a proxy moves.
                            # Onset: a released sheet reaches V_ON after two 1 ms steps (g dt = 0.0098 m/s per step), then drag applies.
V_ON = 0.01                 # m/s
W_ON = 0.1                  # rad/s
AWAKE_ONLY = True           # the medium is on only while a proxy body is awake (post-step hook): idle rooms pay nothing. Exact:
                            # sleeping bodies get no fluid force anyway and every other body is masked to exactly 0
MASK_STATIC = False         # also mask static bodies (they never receive a force; only a speed choice)
FILLER_RADIUS = 1e-5        # at the body's CoM: dof_length (sleep criterion) = max(1e-5, |geom - CoM| + rbound, ...) stays unchanged
                            # (a 1 mm sphere at the body origin changed it and with it when S06's lotion pump slept)

def _on():
    return ENABLED


_STATE = weakref.WeakKeyDictionary()     # model -> dict(rows=geom ids zeroed, heads=geom ids with interaction 1, result=str)
_ROOMS = {}                              # id(data) -> (weakref data, weakref model): the rooms whose medium switch goes into checkpoints


def _spec_geoms(spec):
    """Every geom of the spec, by walking the body tree (each body's own geoms and child bodies). MjSpec.geoms builds its list with
    a linear search per element (quadratic: 20.3 s for the home's 50,515 geoms); the walk takes 0.07 s and finds
    the same geoms (in another order)."""
    out, todo = [], [spec.worldbody]
    while todo:
        b = todo.pop()
        out.extend(b.geoms)
        todo.extend(b.bodies)
    return out


def _spec_has_proxy(spec):
    return any(g.name.endswith(SUFFIX) and g.fluid_ellipsoid > 0 and not g.contype and not g.conaffinity for g in _spec_geoms(spec))


def prepare_spec(spec):
    """Before compiling: a filler geom on every moving body that has an explicit mass but no geom, only if ENABLED and the spec has a
    fluid proxy (else the spec is untouched). Idempotent. Returns the number of fillers added."""
    if not _on() or not _spec_has_proxy(spec):
        return 0
    n = 0
    for b in spec.bodies:
        if b is spec.worldbody or len(b.geoms) or not (b.explicitinertial and b.mass > 0):
            continue
        x, moving = b, False
        while x is not None and x is not spec.worldbody and not moving:
            moving = len(x.joints) > 0
            x = x.parent
        if not moving:
            continue
        g = b.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_SPHERE
        g.size = [FILLER_RADIUS, 0, 0]
        ip = [float(x) for x in b.ipos]
        g.pos = ip if all(np.isfinite(ip)) else [0.0, 0.0, 0.0]   # unset inertial position (NaN in the spec): the compiler uses the origin
        g.contype = g.conaffinity = 0
        g.density = 0
        g.mass = 0
        g.group = 5
        g.rgba = [0, 0, 0, 0]
        g.fluid_ellipsoid = 1
        g.fluid_coefs = [0, 0, 0, 0, 0]
        if b.name:
            g.name = b.name + FILLER_NAME
        n += 1
    return n


def proxies(model):
    """Geom ids of the fluid proxies: name ends in _fluid, non-colliding, ellipsoid model."""
    out = []
    for g in np.flatnonzero(model.geom_fluid[:, 0] > 0):
        g = int(g)
        if model.geom_contype[g] or model.geom_conaffinity[g]:
            continue
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").endswith(SUFFIX):
            out.append(g)
    return out


def install(model, data=None):
    """Turn the medium on for the proxies only. Nothing happens when ENABLED is off or the model has no proxy. Idempotent (a second
    call returns the first result). data, when given, is the room whose medium switch is saved in checkpoints. Returns a short result
    text."""
    if not _on():
        return "off"
    st = _STATE.get(model)
    if st is not None:
        _remember(model, data)
        return st["result"]
    prox = proxies(model)
    if not prox:
        return "no proxies"
    own = {int(model.geom_bodyid[g]) for g in prox}
    rows, heads, bare = [], [], []
    for b in range(1, model.nbody):
        if b in own or (model.body_weldid[b] == 0 and not MASK_STATIC):   # proxy bodies keep their rows; static bodies move no dof
            continue
        a, n = int(model.body_geomadr[b]), int(model.body_geomnum[b])
        if n == 0:
            if model.body_mass[b] >= mujoco.mjMINVAL and model.body_weldid[b] != 0:
                bare.append(b)
            continue
        rows.extend(range(a, a + n))
        # interaction on the geom with the largest smallest half-extent (no degenerate zero-thickness ellipsoid)
        heads.append(a + int(np.argmax(model.geom_aabb[a:a + n, 3:].min(axis=1))))
    if bare:                                                  # cannot be masked: leave the medium off (bit-identical to base)
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"#{b}" for b in bare[:5]]
        return f"refused: {len(bare)} moving bodies with mass and no geom (prepare_spec not run?), e.g. {names}"
    st = dict(rows=np.array(rows, dtype=int), heads=np.array(heads, dtype=int), bodies=np.array(sorted(own), dtype=int))
    dofs = []                                                 # free-joint dof address of each proxy body's tree (-1: none)
    for b in st["bodies"]:
        r = int(model.body_rootid[b]); j = int(model.body_jntadr[r])
        dofs.append(int(model.jnt_dofadr[j]) if j >= 0 and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else -1)
    st["free_dofs"] = np.array(sorted({d for d in dofs if d >= 0}), dtype=int)
    st["all_free"] = all(d >= 0 for d in dofs)
    _STATE[model] = st
    reapply(model)
    model.opt.density, model.opt.viscosity = DENSITY, VISCOSITY
    if AWAKE_ONLY:
        from roboaide.physics import step
        step.register_post_hook(_awake_hook)
    st["result"] = f"on: {len(prox)} proxies, {len(heads)} bodies masked"
    _remember(model, data)
    return st["result"]


def _remember(model, data):
    if data is None or not AWAKE_ONLY:
        return
    for k in [k for k, (d, m) in _ROOMS.items() if d() is None or m() is None]:
        del _ROOMS[k]
    _ROOMS[id(data)] = (weakref.ref(data), weakref.ref(model))
    from roboaide.physics import step
    step.register_state("drag_medium", _capture, _restore)


def _room_model(data):
    r = _ROOMS.get(id(data))
    return r[1]() if r is not None and r[0]() is data else None


def _capture(data):
    """Checkpoint item: the medium switch (opt.density) the next step will use."""
    m = _room_model(data)
    return None if m is None else float(m.opt.density)


def _restore(data, saved):
    m = _room_model(data)
    if m is not None and saved is not None:
        m.opt.density = saved


def _awake_hook(model, data):
    """Post-step hook (physics/step.py): medium on for the next step only if a proxy body is awake. Other models: untouched."""
    st = _STATE.get(model)
    if st is not None and AWAKE_ONLY:
        on = bool(data.body_awake[st["bodies"]].any())
        if on and MOVING_ONLY and st["all_free"] and len(st["free_dofs"]):
            fd = st["free_dofs"]
            v = data.qvel[fd[:, None] + np.arange(6)]
            on = bool((np.linalg.norm(v[:, :3], axis=1) > V_ON).any() or (np.linalg.norm(v[:, 3:], axis=1) > W_ON).any())
        model.opt.density = DENSITY if on else 0.0


def reapply(model):
    """Re-mask after mj_setConst (it recomputes the virtual mass of every interaction > 0 geom). No-op on a model without install."""
    st = _STATE.get(model)
    if st is None:
        return
    model.geom_fluid[st["rows"], :] = 0.0
    model.geom_fluid[st["heads"], 0] = 1.0


def set_const(model, data):
    """mujoco.mj_setConst followed by reapply: the one way the engine code calls setConst."""
    mujoco.mj_setConst(model, data)
    reapply(model)


after_setconst = reapply
