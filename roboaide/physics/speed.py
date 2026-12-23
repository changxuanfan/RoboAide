"""Simulation speed-ups: sleeping and the thread pool. Episodes with a real robot run with sleeping on (the adapters switch it on
with SLEEP_TOL); stand-in tests, settling, the opening builder and checks run with it off. Threads leave results bit for bit unchanged.

Usage (after the scene is built and the settled poses are set):
    from roboaide.physics import speed as sim_speed
    sim_speed.setup(model, data)                  # switch sleeping on, and let furniture held by position actuators sleep too
    ...
    sim_speed.step(model, data)                   # instead of mujoco.mj_step(model, data)
What sleeping changes: a sleeping object does not creep. With sleeping off, objects at rest drift slowly (a wheelchair wheel 10 mm,
a window handle 2 mm over an episode); with it on they stay where they settled. Trajectories after a disturbance are chaotic either
way (moving one unrelated object by 1 micrometre changes final positions by as much as sleeping does), so an episode with sleeping
on is a different but equally valid run, and it is deterministic: the same episode gives the same result bit for bit.
What sleeping must not change: what the task observes. A sleeping tree has no rows in data.contact, so code that reads the engine's
contact table directly would see a cup resting on a table as unsupported. Every observation, grade and sensor therefore reads contacts
through roboaide.physics.contacts, which keeps the contacts and forces of a tree from the step it fell asleep (see that module; a test
forbids direct reads elsewhere).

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
import weakref

import mujoco

from roboaide.names import resolve

SLEEP = int(mujoco.mjtEnableBit.mjENBL_SLEEP)
# The sleep tolerance of play (episodes, the bench backend, the home; the rooms' adapters pass none and get this). Measured against
# 1e-3 (2026-12-13): on the s05 opening (8 seeds, 5 s asleep, then woken and run 1 s) 5e-3 froze a tree more than 1 mm from rest
# on every seed (max 6.6 mm, bed_puppets), 1e-3 on none (max 0.43 mm); idle stepping at 1e-3 costs s01 +2.5 %, s02 -0.9 %,
# s03 +0.1 %, s04 +1.1 %, s05 +19.1 %, s06 +1.0 %. 1e-3 is held back by what stays awake longer at it: 14 assets fail the settle
# lint (not asleep in its window), ReadingStand's cover chatters, and in the walker room a used tissue creeps 1.8 mm in 10 s.
# The compiled model keeps PHYSICS["sleep_tolerance"] (1e-3) and sleep off; whoever switches sleep on for play passes this,
# not a literal.
SLEEP_TOL = 5e-3


def passive_trees_may_sleep(model):
    """Trees whose actuators are all passive (gainprm 0: a door closer, a slider pull-in spring, a one-way damper; they never read ctrl)
    may sleep; a touch still wakes them. The engine keeps every actuated tree awake, and with it everything it touches. One rule for
    every room and HOME (it was copied into the S01, S03, S05 and S06 adapters and HOME's build.allow_sleep). Returns the number of
    trees changed."""
    import numpy as np
    P = mujoco.mjtSleepPolicy
    trees = {}
    for a in range(model.nu):
        if model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        t = int(model.body_treeid[model.jnt_bodyid[model.actuator_trnid[a, 0]]])
        trees.setdefault(t, []).append(not np.any(model.actuator_gainprm[a]))
    # Guard: never allow a tree that a stiff or damped tendon joins to another tree (MuJoCo refuses sleep there: FatalError in
    # setFixed when the World is built; e.g. the S06 changing-pad columns).
    tied = set()
    for k in range(model.ntendon):
        a0, nw = model.tendon_adr[k], model.tendon_num[k]
        tt = {int(model.body_treeid[model.jnt_bodyid[model.wrap_objid[a0 + i]]]) for i in range(nw)
              if model.wrap_type[a0 + i] == mujoco.mjtWrap.mjWRAP_JOINT}
        if len(tt) > 1 and (np.any(model.tendon_stiffness[k]) or np.any(model.tendon_damping[k])):
            tied |= tt
    n = 0
    for t, passive in trees.items():
        if t >= 0 and t not in tied and all(passive) and model.tree_sleep_policy[t] == int(P.mjSLEEP_AUTO_NEVER):
            model.tree_sleep_policy[t] = int(P.mjSLEEP_ALLOWED)
            n += 1
    return n


def sleep_enabled(model):
    return bool(model.opt.enableflags & SLEEP)


def enable_sleep(model, tolerance=None, *, data=None):
    """Switch sleeping on. Without tolerance the model's own value is used (set from PHYSICS).

    Enable before creating MjData, or pass an existing data object if it
    has not yet been through mj_forward. Sleeping skips static geometry
    updates, so the engine first needs valid transforms for those geoms.
    """
    if data is not None and not sleep_enabled(model):
        if data.model is not model:
            raise ValueError("data must belong to the model being put to sleep")
        # Fresh or reset data has zero transforms, even for the world.
        if not data.xquat[0, 0] or (model.ngeom and not data.geom_xmat[0].any()):
            mujoco.mj_forward(model, data)
    model.opt.enableflags |= SLEEP
    if tolerance is not None:
        model.opt.sleep_tolerance = tolerance


def disable_sleep(model, data=None):
    """Switch sleeping off (for comparison runs, or when every object must be computed every step). With data, everything is
    woken as well."""
    model.opt.enableflags &= ~SLEEP
    if data is not None:
        apply_holds(model, data)
        mujoco.mj_forward(model, data)


def _forward_awake(model, data):
    """Rebuild the derived awake indexes before processing live contacts."""
    import ctypes

    # The pinned MuJoCo wheels export mj_updateSleep in C but omit its Python binding.
    update = ctypes.CDLL(mujoco._functions.__file__).mj_updateSleep
    update.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    update.restype = None
    update(model._address, data._address)
    mujoco.mj_forward(model, data)


def wake_islands(model, data, trees):
    """Refresh both endpoints and their full sleeping islands after a local constraint edit."""
    import ctypes

    # Both pinned MuJoCo 4.1 builds expose this routine in C only.
    wake = ctypes.CDLL(mujoco._functions.__file__).mj_wakeIsland
    wake.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_double)
    wake.restype = ctypes.c_int
    for tree in sorted(trees):
        wake(data.tree_asleep.ctypes.data, model.ntree, tree, -(1 + mujoco.mjMINAWAKE), None, data.time)
    _forward_awake(model, data)


def approach_guard(model, bodies, movers, clearance=.06):
    """Wake a sensitive load before a moving collider touches it.

    Only registered pairs are tested. Body-centred spheres are conservative
    for the rigid colliders. The ordinary engine contact wake remains active.
    There is no history to restore beyond the existing sleep counters.
    """
    import numpy as np

    targets = np.array(sorted(bodies), dtype=int)
    moving = np.array(sorted(movers), dtype=int)
    trees = model.body_treeid[targets]
    if not len(moving) or not len(targets) or (trees < 0).any():
        raise ValueError("Approach guard requires dynamic targets and moving colliders")

    def radius(i):
        start = model.body_geomadr[i]
        ids = slice(start, start + model.body_geomnum[i])
        collides = (model.geom_contype[ids] | model.geom_conaffinity[ids]) != 0
        extent = np.linalg.norm(model.geom_pos[ids], axis=1) + model.geom_rbound[ids]
        return extent[collides].max(initial=0.)

    reach = np.array([radius(i) for i in targets])[:, None] + np.array([radius(i) for i in moving])
    limit = (reach + clearance) ** 2

    def before_step(data):
        delta = data.xpos[targets, None, :] - data.xpos[moving]
        near = np.einsum("ijk,ijk->ij", delta, delta) <= limit
        if not near.any():
            return
        local = trees[near.any(axis=1)]
        if (data.tree_asleep[local] >= 0).any():
            wake_islands(model, data, local)
        else:
            data.tree_asleep[local] = -(1 + mujoco.mjMINAWAKE)

    return before_step


def restore_sleep(model, data, asleep, previous):
    """Rebuild all sleep indexes before forward dynamics can wake a restored tree."""
    data.tree_asleep[:] = asleep
    _forward_awake(model, data)
    if id(model) in _WATCH:
        _WATCH[id(model)]["last"][data] = previous


def wake_all(model, data):
    """Wake everything that sleeps. Call once after changing things the engine does not see, such as gravity, friction, mass or
    brakes. Every tree leaves in the same state, just woken (tree_asleep = -mjMINAWAKE): the pass with sleeping off wakes the sleeping
    trees but leaves each awake tree's countdown to sleep where its history put it, so two rooms with the same qpos and qvel (one of them
    restored from a checkpoint) would fall asleep on different steps."""
    if not sleep_enabled(model):
        return
    model.opt.enableflags &= ~SLEEP
    mujoco.mj_forward(model, data)                 # one pass with sleeping off returns every tree to the awake state
    model.opt.enableflags |= SLEEP
    ta = data.tree_asleep
    ta[ta < 0] = -mujoco.mjMINAWAKE


def wake(model, data, trees=None):
    """The one wake-up for code that writes the state (qpos, qvel) and then steps on: wakes everything (wake_all) when one of `trees`
    (kinematic tree ids; None: any tree) is asleep, else does nothing. Returns whether it woke.
    MuJoCo 4.1 wakes a sleeping tree, and its island, by itself when a write changes its qpos or qvel (measured down to 1e-6). What it
    cannot see is a hold: a pose written back unchanged every step at zero velocity lets the tree fall asleep under it, and when the
    writing stops nothing changes, so the tree stays asleep where it was held (a box held 5 cm above a table and let go hovers there).
    A writer calls this when its hold ends, and every path that places things calls it before stepping on; when MuJoCo has already
    woken what was written, this does nothing (results unchanged bit for bit)."""
    if not sleep_enabled(model):
        return False
    asleep = data.tree_asleep
    if not (bool((asleep >= 0).any()) if trees is None else any(asleep[t] >= 0 for t in trees)):
        return False
    wake_all(model, data)
    return True


# Parked bodies (behaviors.core.park_body: collision off, PARK_DAMPING, velocity zeroed) are held still by one rule that depends on
# sleeping. Sleep on: nothing is applied; the damped, contact-free tree falls asleep within the engine's minimum awake steps (it moves
# about 5e-11 m first) and a sleeping tree is not integrated, so it then stays exactly where it is. Sleep off (checks, settling,
# stand-in tests): each held body carries its own weight back through data.xfrc_applied (-mass x gravity at its centre of mass, the
# point gravity acts at), so its acceleration is 0 and it does not move at all (damping alone let it sink at m g / c, 1e-7 m in 10 s).
# An applied force would keep the tree awake, hence the split. model.body_gravcomp cannot do this at run time: the engine computes
# gravity compensation only when the compiled model has a gravcomp body. The force is in mjSTATE_INTEGRATION (checkpoints, replay).
# Re-applied whenever the sleep switch differs from the last application: hold(), setup(data), disable_sleep(data) and every step().
_HELD = weakref.WeakKeyDictionary()     # model -> dict(f={body: weight force}, sleep=the sleep switch last applied)


def hold(model, data, bodies, on=True):
    """Hold (on) or let go (off) of parked bodies, by the rule above. Letting go only stops holding; the caller restores what was applied
    before (behaviors.core keeps it)."""
    H = _HELD.setdefault(model, dict(f={}, sleep=None))
    for b in bodies:
        if on:
            H["f"][int(b)] = -float(model.body_mass[b]) * model.opt.gravity.copy()
        else:
            H["f"].pop(int(b), None)
    H["sleep"] = None
    apply_holds(model, data)


def apply_holds(model, data):
    H = _HELD.get(model)
    if not H or not H["f"]:
        return
    s = sleep_enabled(model)
    if H["sleep"] is s:
        return
    H["sleep"] = s
    for b, f in H["f"].items():
        data.xfrc_applied[b, :3] = 0.0 if s else f
        data.xfrc_applied[b, 3:] = 0.0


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
    enable_sleep(model, data=data)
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
    for name in extra_trees:
        t = int(model.body_treeid[resolve(model, "body", name)])
        if t >= 0:
            model.tree_sleep_policy[t] = int(P.mjSLEEP_ALLOWED)
            n += 1
    # Keep the hot lookup by id, but never let a later model inherit
    # actuator indices when Python reuses an address.
    key = id(model)
    ref = weakref.ref(model, lambda _, key=key: _WATCH.pop(key, None))
    _WATCH[key] = dict(ref=ref, act=np.array(acts, int), last=weakref.WeakKeyDictionary())
    if data is not None:
        apply_holds(model, data)
    return n


def previous_control(model, data):
    """Snapshot the watch for this particular simulation, not its siblings."""
    watch = _WATCH.get(id(model))
    return watch["last"].get(data) if watch is not None else None


def _ctrl_changed(model, data):
    w = _WATCH.get(id(model))
    if w is None or not len(w["act"]):
        return False
    cur = data.ctrl[w["act"]]
    last = w["last"].get(data)
    changed = last is not None and bool((cur != last).any())
    w["last"][data] = cur
    return changed


def step(model, data, n=1, each=None):
    """Take n physics steps. each is a function called after every step (behaviours, holding the resident).
    For a model that went through setup(), every step first checks whether the controls of the held furniture changed, and wakes
    everything if so.
    Each step is the room's common roboaide.physics.step.step (the capped step), not mujoco.mj_step directly."""
    from . import step as sim_contact
    apply_holds(model, data)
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


_workers = weakref.WeakKeyDictionary()


def worker_count(data):
    return _workers.get(data, 1)


def threads(data, n=None):
    """Create a thread pool for this data: constraint islands and collisions are computed in parallel, bit for bit identical to a
    single thread. Single-threaded by default (without n, THREADS = 1 and no pool is created); the scene option `threads` sets more.
    Measured on S01 (MuJoCo 4.1, fetch-cup with TIAGo): while the room sleeps 4 threads gain nothing (2.29 vs 2.26 ms per step); with
    every body awake (2192 contacts) 37.3 -> 27.6 ms per step for 1.43 cores, and 8 threads add little (26.3 ms): the broad phase is
    serial. Spare cores are usually better used to run several episodes at once. Call once per MjData; no need to call again after
    mj_resetData."""
    n = THREADS if n is None else int(n)
    if n > 1:
        mujoco.mju_threadpool(data, n)
        _workers[data] = n


def stats(model, data):
    """How many trees are awake now, how many contacts and constraints (to see the effect of the speed-ups)."""
    return dict(trees=int(model.ntree), awake=int(data.ntree_awake), contacts=int(data.ncon), constraints=int(data.nefc), islands=int(data.nisland))


# ================================================================== Split big static bodies (always on)
# Broad phase and the speculative bookkeeping work per body pair: an object next to a static body with hundreds of geoms (TV, room
# details, armchair, umbrella stand) makes that body pair scan all geoms of both bodies every step (bodyPairHasFastGeom), and go
# all-to-all once something is fast. Such a body is cut by position into pieces of <= MAX_GEOMS colliding geoms, each a new static
# body with the same pose, so an object only pairs with the piece next to it. Physics is unchanged (static bodies never collide with
# each other; contacts with other bodies depend only on the geoms); only the contact order changes, i.e. round-off.
# Split: direct children of worldbody (or of one of its frames) without joints, not mocap (geoms in the body's own frames are copied
# into the same frames, recreated in each piece), with more
# than MIN_GEOMS colliding geoms, none of them named in a <pair> unless SPLIT_PAIRED (a pair names its geoms and the copy carries the
# name, so the explicit pair then acts on the copy; S01's bed head unit and wardrobe are skipped for theirs). A body named in an <exclude> is split too: every exclude naming
# it is repeated for each piece (otherwise S01's quilt, 1400 pieces, is skipped for its exclude and costs a working arm 450k
# geom pairs a step). A body with child bodies is split too: a jointed child of a static body is not parent-filtered (MuJoCo's parent
# filter skips the world weld, and a static body belongs to it), so the child already collides with the parent's geoms and goes on
# colliding with the same geoms in the pieces (checked on a two-body model: 4 contacts before and after).
# How: every colliding geom is copied (all attributes, same name) into a new body <name>__split<k> appended at the end of worldbody;
# the original geom stays where it was, renamed <name>__off and with contype = conaffinity = 0 (spec.delete costs ~0.2 s per geom on
# the room spec, ~100 s in total, so nothing is deleted). Existing body and geom ids therefore do not change; the original body keeps
# its visual geoms. Done on the MjSpec right after the room spec is created (model.scene_spec).
#
# The world body's own geoms (split_world, also in model.scene_spec): the world body pairs with every body, and a body pair is "fast"
# for the engine when a geom's sweep in one step reaches the thinnest geom of the two bodies, visual geoms included. The world body
# carried the shell's 1-2 mm look skins, so a TIAGo wheel hub (sweep ~1 mm at 0.2 m/s) and Stretch's base were tested all against
# all over every collision box of the world (90k geom pairs a step while TIAGo drives, ~6 ms). So
#   - thin look geoms of the world body (non-colliding boxes under WORLD_THIN half-size, non-colliding meshes) move into one static
#     body "<frame>world_look" that has no colliding geom and never enters a body pair (MjSpec.delete: a few dozen geoms);
#   - colliding world geoms other than planes, floors and thresholds move into static bodies "world__cell<k>" by a WORLD_CELL plan
#     grid of their centres, at most MAX_GEOMS each (copied, originals <name>__off as above); the floors stay in the world body so a
#     robot standing on them adds no extra mid-phase pair.
# Same geoms, names and poses; look and collision unchanged.
SPLIT_EXCLUDED = True       # split_static also splits bodies named in <exclude> and bodies with children
SPLIT_WORLD = True          # split_world in model.scene_spec
SPLIT_FRAMED = True         # split_static also splits bodies whose geoms sit in frames (frames copied into each piece)
SPLIT_PAIRED = False        # ... and bodies with geoms named in a <pair> (the pair names the geom, the copy carries the name). Off:
                            # tested (pairs identical), but S01's wardrobe / bed head unit / shoe bench split this way gave no gain at the
                            # S01 bed or entrance (TIAGo +0-9 %, Stretch +-4 %) and moved shoe-bench items by 0.04 mm
WORLD_CELL = 2.5            # plan grid of the world's collision cells (m)
WORLD_THIN = 0.003          # a look geom of the world body thinner than this (half-size) moves to the look body
MAX_GEOMS = 32
MIN_GEOMS = 48
_GEOM_COPY = ("type", "size", "meshname", "pos", "quat", "fromto", "friction", "solref", "solimp", "condim", "contype", "conaffinity", "group",
              "priority", "margin", "gap", "rgba", "material", "density", "mass", "typeinertia", "fluid_coefs", "fluid_ellipsoid",
              "fitscale", "adhesion", "castshadow", "hfieldname", "userdata", "surfacevel")
_ALT_COPY = ("type", "axisangle", "xyaxes", "zaxis", "euler")
_OBJ_CACHE = {}


def _obj_centroid(path):
    c = _OBJ_CACHE.get(path)
    if c is None:
        import numpy as np

        from roboaide.robots import (
            meshpack,  # robot pieces live in collision.npz archives (served under their file paths)
        )
        v = []
        for line in meshpack.read(path).decode().splitlines():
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
            from .asset import inline_center

            c = inline_center(m.name, m.uservert)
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


def _copy_geom(nb, g):
    """Copy geom g (all attributes, not the name) into nb: a body or a frame."""
    ng = nb.add_geom()
    for a in _GEOM_COPY:
        v = getattr(g, a)
        setattr(ng, a, v.copy() if hasattr(v, "copy") and not isinstance(v, str) else v)
    for a in _ALT_COPY:
        setattr(ng.alt, a, getattr(g.alt, a))
    return ng


def _move_off(nb, g):
    """Copy a colliding geom into nb (a body or a frame) under its own name; the original stays, renamed <name>__off, without
    collision."""
    ng = _copy_geom(nb, g)
    name = g.name
    g.contype, g.conaffinity = 0, 0
    if name:
        g.name = name + "__off"
        ng.name = name
    return ng


def split_static(spec, max_geoms=None, min_geoms=None):
    """Split the big static bodies of a room MjSpec before compiling (see above). Returns {original body name: number of pieces}."""
    import numpy as np
    max_geoms = max_geoms or MAX_GEOMS
    min_geoms = min_geoms or MIN_GEOMS
    excl, pair_geoms = {}, set()
    for e in spec.excludes:
        excl.setdefault(e.bodyname1, []).append(e.bodyname2)
        excl.setdefault(e.bodyname2, []).append(e.bodyname1)
    for p in spec.pairs:
        pair_geoms.update((p.geomname1, p.geomname2))
    meshes = {m.name: m for m in spec.meshes}
    info = {}
    for b in list(spec.worldbody.bodies):
        if b.mocap or len(b.joints) or (not SPLIT_FRAMED and b.first_frame() is not None):
            continue
        if not SPLIT_EXCLUDED and (b.name in excl or len(b.bodies)):
            continue
        geoms = [g for g in b.geoms if (g.contype or g.conaffinity)]
        if len(geoms) <= min_geoms or (not SPLIT_PAIRED and any(g.name in pair_geoms for g in geoms)):
            continue
        pts = np.array([_frame_point(g.frame, _geom_center(spec, g, meshes)) for g in geoms])
        parts = _chunks(np.arange(len(geoms)), pts, max_geoms)
        if len(parts) < 2:
            continue
        for k, part in enumerate(parts):
            nb = b.frame.add_body() if b.frame is not None else spec.worldbody.add_body()   # in a frame: the same frame, same pose
            nb.name = f"{b.name}__split{k}"
            nb.pos = list(b.pos)
            nb.quat = list(b.quat)
            for a in _ALT_COPY:
                setattr(nb.alt, a, getattr(b.alt, a))
            made = {}
            for i in part:
                g = geoms[int(i)]
                _move_off(_frame_copy(nb, g.frame, made), g)
            for other in excl.get(b.name, []):
                e = spec.add_exclude()
                e.bodyname1, e.bodyname2 = nb.name, other
        info[b.name] = len(parts)
    return info


_FRAME_COPY = ("pos", "quat")


def _frame_copy(nb, fr, made):
    """The copy, inside piece body nb, of frame fr of the original body (and of the frames it sits in), made once per piece: a geom
    placed in it keeps its pose relative to the body. fr None: nb itself."""
    if fr is None:
        return nb
    k = id(fr)
    if k not in made:
        parent = _frame_copy(nb, fr.frame, made)
        nf = parent.add_frame()
        for a in _FRAME_COPY:
            v = getattr(fr, a)
            setattr(nf, a, v.copy() if hasattr(v, "copy") else v)
        for a in _ALT_COPY:
            setattr(nf.alt, a, getattr(fr.alt, a))
        made[k] = nf
    return made[k]


def _frame_point(fr, p):
    """A point given in frame fr expressed in its body's frame (frames given as pos + quat; any other orientation form is taken as
    no rotation: the result only sorts geoms into pieces by position)."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    p = np.asarray(p, float)
    while fr is not None:
        q = np.array(fr.quat, float)
        if fr.alt.type == mujoco.mjtOrientation.mjORIENTATION_QUAT and np.linalg.norm(q) > 0:
            p = Rotation.from_quat(q / np.linalg.norm(q), scalar_first=True).apply(p)
        p = p + np.asarray(fr.pos, float)
        fr = fr.frame
    return p


def body_geoms(model, body):
    """The geoms of a body together with the colliding geoms split_static moved into its pieces (<name>__split<k>): what a switch of
    a body's collision or display must act on (behaviors.core.park_body, the body_collide writer). body: name or id."""
    import numpy as np
    b = body if isinstance(body, (int, np.integer)) else resolve(model, "body", body)
    ids = [int(b)]
    name = model.body(int(b)).name
    if name and int(model.body_weldid[int(b)]) == 0:
        k = 0
        while True:
            p = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{name}__split{k}")
            if p < 0:
                break
            ids.append(p)
            k += 1
    return np.flatnonzero(np.isin(model.geom_bodyid, ids))


def _is_floor(name):
    base = name.split("/", 1)[1] if "/" in name else name
    return base == "floor" or base.startswith(("floor_", "shell_floor_", "shell_threshold"))


def _can_group_look(spec, geoms, pair_geoms):
    # Removing a frame also removes references to its contents. A single geom
    # deletion does not, so stay on that path when a reference could be lost.
    # Frame deletion also stores keyframes against the current DOF count;
    # their vectors may already include a robot that will be attached later.
    if (mujoco.__version__ != "4.1.0" or len(geoms) < 2 or spec.sensors or spec.tuples or spec.keys
            or spec.plugins or spec.hasImplicitPluginElem):
        return False
    if any(w.type != mujoco.mjtWrap.mjWRAP_JOINT for t in spec.tendons for w in t.path):
        return False
    return all(g.frame is None and g.name and g.name not in pair_geoms and spec.geom(g.name) is g for g in geoms)


def split_world(spec, cell=None, max_geoms=None):
    """The world body's thin look geoms into a non-colliding look body and its collision (but planes, floors and thresholds) into
    plan-grid cells (see above). Returns dict(look=geoms moved, cells=bodies made, moved=collision geoms moved)."""
    import numpy as np
    cell = cell or WORLD_CELL
    max_geoms = max_geoms or MAX_GEOMS
    G = mujoco.mjtGeom
    pair_geoms = set()
    for p in spec.pairs:
        pair_geoms.update((p.geomname1, p.geomname2))
    world_ex = [(e.bodyname1 if e.bodyname2 == "world" else e.bodyname2) for e in spec.excludes if "world" in (e.bodyname1, e.bodyname2)]
    meshes = {m.name: m for m in spec.meshes}
    look, cells = {}, {}
    for g in spec.worldbody.geoms:
        key = id(g.frame) if g.frame is not None else None
        if not (g.contype or g.conaffinity):
            if (g.type == G.mjGEOM_BOX and min(g.size) < WORLD_THIN) or g.type == G.mjGEOM_MESH:
                look.setdefault(key, (g.frame, []))[1].append(g)
            continue
        if g.type == G.mjGEOM_PLANE or g.name in pair_geoms or _is_floor(g.name):
            continue
        c = _geom_center(spec, g, meshes)
        k = (key, int(np.floor(c[0] / cell)), int(np.floor(c[1] / cell)))
        cells.setdefault(k, (g.frame, [], []))
        cells[k][1].append(g)
        cells[k][2].append(c)
    nlook = 0
    for j, (fr, gs) in enumerate(look.values()):
        nb = fr.add_body() if fr is not None else spec.worldbody.add_body()
        nb.name = "world_look" if j == 0 else f"world_look{j}"
        # Deleting one geom at a time rechecks the entire spec each time. Move
        # only the unframed originals into a disposable frame, then delete that
        # frame and its contents together. Copy first; publish the names only
        # after the originals and their references are gone. Existing frames
        # keep the single-geom path, including all their siblings and children.
        if fr is None and _can_group_look(spec, gs, pair_geoms):
            copies = [(_copy_geom(nb, g), g.name) for g in gs]
            discard = spec.worldbody.add_frame()
            for g in gs:
                g.set_frame(discard)
                if g.frame is not discard:
                    raise RuntimeError("Could not isolate visual geometry for removal")
            spec.delete(discard)
            for ng, name in copies:
                ng.name = name
            nlook += len(copies)
            continue
        for g in gs:
            name = g.name
            ng = _copy_geom(nb, g)
            spec.delete(g)
            ng.name = name
            nlook += 1
    k = moved = 0
    for fr, gs, pts in cells.values():
        pts = np.array(pts)
        for part in _chunks(np.arange(len(gs)), pts, max_geoms):
            nb = fr.add_body() if fr is not None else spec.worldbody.add_body()
            nb.name = f"world__cell{k}"
            k += 1
            for i in part:
                _move_off(nb, gs[int(i)])
                moved += 1
            for other in world_ex:
                e = spec.add_exclude()
                e.bodyname1, e.bodyname2 = nb.name, other
    return dict(look=nlook, cells=k, moved=moved)
