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
# The sleep tolerance of play (episodes, the bench backend, the home): 5e-3 was 14.2x faster than no sleep, and 1e-3 let 2 items move over
# 1 mm. The compiled model keeps PHYSICS["sleep_tolerance"] (1e-3) and sleep
# off; whoever switches sleep on for play passes this, not a literal.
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
              "priority", "solmix", "margin", "gap", "rgba", "material", "density", "mass", "typeinertia", "fluid_coefs", "fluid_ellipsoid",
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
    b = body if isinstance(body, (int, np.integer)) else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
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
