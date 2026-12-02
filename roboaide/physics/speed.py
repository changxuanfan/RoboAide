"""Simulation speed-ups. Only the thread pool (threads) leaves the results unchanged; sleeping (setup + step) is much faster but
changes the results for small objects, and is only for previews and debugging.

Usage (after the scene is built and the settled poses are set):
    from roboaide.physics import speed as sim_speed
    sim_speed.setup(model, data)                  # switch sleeping on, and let furniture held by position actuators sleep too
    ...
    sim_speed.step(model, data)                   # instead of mujoco.mj_step(model, data)
Note: on the whole of S01 the results with and without sleeping **do not match**: directly driven things (drawers, doors, bed,
overbed table) agree, but the final positions of a dozen small objects differ by 1 mm to 6 cm, while in a control run that moves
an unrelated object by 1 micrometre nothing differs by as much as 1 mm.
So sleeping is only for previews, debugging and looking at results; settling, checks and real evaluation must not use it. The only
speed-up that leaves results unchanged is threads().

1. Sleeping (built into MuJoCo 4; off by default in the model's PHYSICS, switched on by setup())
  A kinematic tree (a free object, or a piece of jointed furniture) whose speed stays below sleep_tolerance for a short while "falls
  asleep": its collisions, constraints and integration are no longer computed and its position stays as it is. Of the 190 trees of
  S01 with the resident lying down, only about 40 are awake at rest, and a physics step drops from 5 ms to 2 ms.
  The engine decides when to wake a tree; measured on the whole room:
    - an awake object touches it (a robot hand, something pushed against it); if one tree of a constraint island is awake, the whole
      island wakes;
    - data.xfrc_applied / data.qfrc_applied apply a force to it;
    - its qvel or qpos is changed directly;
    - a weld or other constraint attached to it is switched on or off;
    - trees with actuators (bed, overbed table lift, door with a closer) never sleep.
  The engine does not wake trees in these two cases; call wake_all() yourself:
    - the direction or size of gravity changed (model.opt.gravity);
    - model parameters changed so that something at rest should move (for example lowering a joint's frictionloss to release a
      brake, changing geom_friction or body_mass).
2. Several steps at once
  step(model, data, n) takes n steps in C, saving the return to Python after every step; per-step Python code (behaviours, holding
  the resident) goes into the callback.
"""
import os

import mujoco

SLEEP = int(mujoco.mjtEnableBit.mjENBL_SLEEP)


def sleep_enabled(model):
    return bool(model.opt.enableflags & SLEEP)


def enable_sleep(model, tolerance=None):
    """Switch sleeping on. Without tolerance the model's own value is used (set from PHYSICS)."""
    model.opt.enableflags |= SLEEP
    if tolerance is not None:
        model.opt.sleep_tolerance = tolerance


def disable_sleep(model, data=None):
    """Switch sleeping off (for comparison runs, or when every object must be computed every step). With data, everything is
    woken as well."""
    model.opt.enableflags &= ~SLEEP
    if data is not None:
        mujoco.mj_forward(model, data)


def wake_all(model, data):
    """Wake everything that sleeps. Call once after changing things the engine does not see, such as gravity, friction, mass or
    brakes."""
    if not sleep_enabled(model):
        return
    model.opt.enableflags &= ~SLEEP
    mujoco.mj_forward(model, data)                 # one pass with sleeping off returns every tree to the awake state
    model.opt.enableflags |= SLEEP


_WATCH = {}      # id(model) -> dict(act indices of the watched actuators, last ctrl of the previous step)


def setup(model, data=None, hold_suffix="_hold", extra_trees=()):
    """Switch sleeping on and let furniture that is "only held by position actuators" sleep too. Call once after the scene is
    built, then step with this module's step().

    The engine's default rule: trees with actuators never sleep (it cannot know when the controls will change). In S01 such trees
    are the care bed, the overbed table, the walker (all position holds added by Scene.hold(), names ending in _hold) and the room
    door with its closer. When they stay awake, so does everything touching them: the bedside cabinet stands against the bed, so the
    twenty-odd small things on top of it and in its drawers stay awake; so does the whole breakfast on the overbed table.
    This marks those trees as "allowed to sleep" and watches their controls in step(): as soon as a ctrl changes (bed adjusted,
    table raised) everything is woken once.
    The door with the closer has no actuator ending in _hold and is left alone by default; to include it, put the door's body name
    in extra_trees.
    Returns the number of trees changed."""
    import numpy as np
    enable_sleep(model)
    P = mujoco.mjtSleepPolicy
    acts = [a for a in range(model.nu) if model.actuator(a).name.endswith(hold_suffix)]
    trees = {}
    for a in range(model.nu):
        if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
            trees.setdefault(int(model.body_treeid[model.jnt_bodyid[model.actuator_trnid[a, 0]]]), []).append(a)
    n = 0
    for t, al in trees.items():
        if t >= 0 and all(a in acts for a in al) and model.tree_sleep_policy[t] == int(P.mjSLEEP_AUTO_NEVER):
            model.tree_sleep_policy[t] = int(P.mjSLEEP_ALLOWED)
            n += 1
    # S01 bathroom sliding door: the leaf and the two dampers carry actuators (pull-in spring,
    # one-way damping) and are allowed to sleep too; skipped when the model has no such bodies
    auto = [n for n in ("bath_door_leaf", "bath_door_damper_n", "bath_door_damper_s") if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) >= 0]
    for name in list(extra_trees) + [n for n in auto if n not in extra_trees]:
        t = int(model.body_treeid[model.body(name).id])
        if t >= 0:
            model.tree_sleep_policy[t] = int(P.mjSLEEP_ALLOWED)
            n += 1
    _WATCH[id(model)] = dict(act=np.array(acts, int), last=None)
    return n


def _ctrl_changed(model, data):
    w = _WATCH.get(id(model))
    if w is None or not len(w["act"]):
        return False
    cur = data.ctrl[w["act"]].copy()
    changed = w["last"] is not None and bool((cur != w["last"]).any())
    w["last"] = cur
    return changed


def step(model, data, n=1, each=None):
    """Take n physics steps. each is a function called after every step (behaviours, holding the resident).
    For a model that went through setup(), every step first checks whether the controls of the held furniture changed, and wakes
    everything if so.
    Each step is the room's common roboaide.physics.step.step (the capped step), not mujoco.mj_step directly."""
    from . import step as sim_contact
    if _ctrl_changed(model, data):
        wake_all(model, data)
    if each is None:
        sim_contact.step(model, data, n)
        return
    for i in range(n):
        if i and _ctrl_changed(model, data):
            wake_all(model, data)
        sim_contact.step(model, data)
        each()


THREADS = 1                 # default thread count of threads(); callers pass their own (the scene option `threads`)


def threads(data, n=None):
    """Create a thread pool for this data: constraint islands and collisions are computed in parallel, bit for bit identical to a
    single thread. Single-threaded by default (without n, THREADS = 1 and no pool is created): for the room's rigid bodies 4 threads
    are only 1.4–1.5 times faster and more threads add nothing, and connected flex bodies do not benefit at all; spare cores are
    better used to run several episodes at once. Call once per MjData; no need to call again after mj_resetData."""
    n = THREADS if n is None else int(n)
    if n > 1:
        mujoco.mju_threadpool(data, n)


def stats(model, data):
    """How many trees are awake now, how many contacts and constraints (to see the effect of the speed-ups)."""
    return dict(trees=int(model.ntree), awake=int(data.ntree_awake), contacts=int(data.ncon), constraints=int(data.nefc), islands=int(data.nisland))


# ================================================================== Split big static bodies (always on)
# Broad phase and the speculative bookkeeping work per body pair: an object next to a static body with hundreds of geoms (TV, room
# details, armchair, umbrella stand) makes that body pair scan all geoms of both bodies every step (bodyPairHasFastGeom), and go
# all-to-all once something is fast. Such a body is cut by position into pieces of <= MAX_GEOMS colliding geoms, each a new static
# body with the same pose, so an object only pairs with the piece next to it. Physics is unchanged (static bodies never collide with
# each other; contacts with other bodies depend only on the geoms); only the contact order changes, i.e. round-off.
# Only split: direct children of worldbody without joints, not mocap, without child bodies (a child would start colliding with its
# parent once its geoms move), not named in <exclude>/<pair>, and with more than MIN_GEOMS colliding geoms.
# How: every colliding geom is copied (all attributes, same name) into a new body <name>__split<k> appended at the end of worldbody;
# the original geom stays where it was, renamed <name>__off and with contype = conaffinity = 0 (spec.delete costs ~0.2 s per geom on
# the room spec, ~100 s in total, so nothing is deleted). Existing body and geom ids therefore do not change; the original body keeps
# its visual geoms. Done on the MjSpec right after the room spec is created (model.scene_spec).
MAX_GEOMS = 32
MIN_GEOMS = 48
_GEOM_COPY = ("type", "size", "meshname", "pos", "quat", "fromto", "friction", "solref", "solimp", "condim", "contype", "conaffinity", "group",
              "priority", "solmix", "margin", "gap", "rgba", "material", "density", "mass", "typeinertia", "fluid_coefs", "fluid_ellipsoid",
              "fitscale", "adhesion", "castshadow", "hfieldname", "userdata", "surfacevel")
_ALT_COPY = ("type", "axisangle", "xyaxes", "zaxis", "euler")
_OBJ_CACHE = {}


def _obj_centroid(path):
    c = _OBJ_CACHE.get(path)
    if c is None:
        import numpy as np
        v = []
        with open(path) as f:
            for line in f:
                if line.startswith("v "):
                    v.append([float(x) for x in line.split()[1:4]])
        c = _OBJ_CACHE[path] = np.mean(v, axis=0) if v else np.zeros(3)
    return c


def _geom_center(spec, g, meshes):
    """Approximate centre of a geom in the body frame (only for splitting by position): for meshes the mean of the vertices (from
    the .obj for file meshes, uservert for inline meshes), transformed by the geom's pose."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    p = np.array(g.pos, float)
    if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname in meshes:
        m = meshes[g.meshname]
        if len(m.uservert):
            c = np.asarray(m.uservert, float).reshape(-1, 3).mean(0)
        elif m.file:
            path = m.file if os.path.isabs(m.file) else os.path.join(spec.meshdir or "", m.file)
            try:
                c = _obj_centroid(path)
            except OSError:
                c = np.zeros(3)
        else:
            c = np.zeros(3)
        c = c * np.asarray(m.scale, float)
        q = np.array(g.quat, float)
        if g.alt.type == mujoco.mjtOrientation.mjORIENTATION_QUAT and np.linalg.norm(q) > 0:
            c = Rotation.from_quat(q / np.linalg.norm(q), scalar_first=True).apply(c)
        p = p + c
    return p


def _chunks(idx, pts, cap):
    """Split recursively in half at the median of the longest axis until every piece has ≤ cap (deterministic, even piece sizes,
    spatially compact)."""
    import numpy as np
    if len(idx) <= cap:
        return [idx]
    ext = pts[idx].max(0) - pts[idx].min(0)
    ax = int(np.argmax(ext))
    order = idx[np.argsort(pts[idx, ax], kind="stable")]
    h = len(order) // 2
    return _chunks(order[:h], pts, cap) + _chunks(order[h:], pts, cap)


def split_static(spec, max_geoms=None, min_geoms=None):
    """Split the big static bodies of a room MjSpec before compiling (see above). Returns {original body name: number of pieces}."""
    import numpy as np
    max_geoms = max_geoms or MAX_GEOMS
    min_geoms = min_geoms or MIN_GEOMS
    named = set()
    for e in spec.excludes:
        named.update((e.bodyname1, e.bodyname2))
    for p in spec.pairs:
        named.update((p.geomname1, p.geomname2))
    meshes = {m.name: m for m in spec.meshes}
    info = {}
    for b in list(spec.worldbody.bodies):
        if b.name in named or b.mocap or len(b.joints) or len(b.bodies) or b.first_frame() is not None:
            continue
        geoms = [g for g in b.geoms if (g.contype or g.conaffinity)]
        if len(geoms) <= min_geoms or any(g.name in named for g in geoms):
            continue
        pts = np.array([_geom_center(spec, g, meshes) for g in geoms])
        parts = _chunks(np.arange(len(geoms)), pts, max_geoms)
        if len(parts) < 2:
            continue
        for k, part in enumerate(parts):
            nb = spec.worldbody.add_body()
            nb.name = f"{b.name}__split{k}"
            nb.pos = list(b.pos)
            nb.quat = list(b.quat)
            for a in _ALT_COPY:
                setattr(nb.alt, a, getattr(b.alt, a))
            for i in part:
                g = geoms[int(i)]
                ng = nb.add_geom()
                for a in _GEOM_COPY:
                    v = getattr(g, a)
                    setattr(ng, a, v.copy() if hasattr(v, "copy") and not isinstance(v, str) else v)
                for a in _ALT_COPY:
                    setattr(ng.alt, a, getattr(g.alt, a))
                name = g.name
                g.contype, g.conaffinity = 0, 0
                if name:
                    g.name = name + "__off"
                    ng.name = name
        info[b.name] = len(parts)
    return info
