"""Start-pose clearance for lineup robots: how close the placed robot is to everything else, and the nearest start pose that is clear.

A robot placed overlapping a free object throws it at the first step (S03's living_centre put the TIAGo base 50 mm into the floor
cushion; the cushion then rolled for seconds). The registered benchmark uses fixed poses. Development scenes can use spawn_pose
to search for a candidate before recording it in a task."""
import math

import numpy as np

SPAWN_REACH_M = 0.30      # a start never moves further than this from its named point
CLEAR_M = 0.10            # a lineup robot starts at least this far from furniture, things and people (floors and rugs aside)


def clearance(model, data, cutoff, floors=()):
    """(distance m, robot body, other body) of the closest pair between the robot's colliding geoms and anything else that collides,
    the geoms in floors (names or geom ids) aside; cutoff when nothing is nearer. The robot geoms' margin is raised to cutoff for one collision pass
    (restored)."""
    import mujoco
    rg = np.array([model.body(int(model.geom_bodyid[g])).name.startswith("robot/") for g in range(model.ngeom)])
    fl = np.array([g in floors or model.geom(g).name in floors for g in range(model.ngeom)])
    keep = model.geom_margin.copy()
    model.geom_margin[rg] = np.maximum(model.geom_margin[rg], cutoff)
    try:
        mujoco.mj_forward(model, data)
        best = (cutoff, "", "")
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            if min(g1, g2) < 0 or rg[g1] == rg[g2] or fl[g1] or fl[g2]:
                continue
            dist = float(mujoco.mj_geomDistance(model, data, g1, g2, cutoff, None))
            if dist < best[0]:
                r, o = (g1, g2) if rg[g1] else (g2, g1)
                best = (dist, model.body(int(model.geom_bodyid[r])).name, model.body(int(model.geom_bodyid[o])).name)
    finally:
        model.geom_margin[:] = keep
        mujoco.mj_forward(model, data)
    return best


def require_fixed_pose(service, pose):
    """Registered HOME starts resolve a room-local anchor. Other starts use local coordinates."""
    if service.startswith("H"):
        if pose == service.lower():
            return
    elif (isinstance(pose, (list, tuple)) and len(pose) == 3
          and all(type(x) in (int, float) and math.isfinite(x) for x in pose)):
        return
    raise ValueError(f"{service} needs a fixed robot_pose. Use the task's HOME key or three room coordinates.")


def check_fixed(model, data, service, phase):
    """Validate a staged or settled start without forwarding or waking the live world."""
    import mujoco

    probe = mujoco.MjData(model)
    for name in ("qpos", "qvel", "ctrl", "act", "mocap_pos", "mocap_quat", "eq_active"):
        getattr(probe, name)[:] = getattr(data, name)
    mujoco.mj_forward(model, probe)
    gap, robot, other = clearance(model, probe, CLEAR_M + .02, floor_geoms(model, probe))
    if gap < CLEAR_M:
        raise ValueError(f"{service} {phase} fixed start: {robot} is {gap:.4f} m from {other}, "
                         f"requires {CLEAR_M:.2f} m clearance. Revise the opening.")


def free_pose(rob, model, data, pose, places, clear_m, floors=(), bounds=None, step=0.05, reach=2.0, disc=False):
    """The nearest start pose to `pose` (same heading) where the robot is clear_m clear of everything (clearance): the pose itself,
    then the named places (dict name -> (x, y, ...)), then rings of `step` around it, inside bounds ((x0, y0, x1, y1)) when given
    (disc: only ring points within reach of the pose, not the whole square).
    Places the robot there; returns (pose, clearance)."""
    import mujoco

    from .interface import PlacementRejected
    cands = [tuple(pose)] + sorted((tuple(p[:2]) + (pose[2],) for p in places.values()),
                                   key=lambda p: math.hypot(p[0] - pose[0], p[1] - pose[1]))
    n = int(round(reach / step))
    ring = sorted(((i * step, j * step) for i in range(-n, n + 1) for j in range(-n, n + 1) if (i or j)), key=lambda v: math.hypot(*v))
    if disc:
        ring = [v for v in ring if math.hypot(*v) <= reach + 1e-9]
    x0, y0, x1, y1 = bounds if bounds is not None else (-math.inf, -math.inf, math.inf, math.inf)
    cands += [(pose[0] + dx, pose[1] + dy, pose[2]) for dx, dy in ring
              if x0 <= pose[0] + dx <= x1 and y0 <= pose[1] + dy <= y1]
    q0, v0 = data.qpos.copy(), data.qvel.copy()
    for p in cands:
        data.qpos[:], data.qvel[:] = q0, v0
        try:
            rob.place(p[0], p[1], math.radians(p[2]))
        except PlacementRejected:
            # An obstacle may unload a foot at this candidate only. Keep looking
            # within the same search radius and require the same clearance.
            continue
        mujoco.mj_forward(model, data)
        c = clearance(model, data, clear_m + 0.02, floors)
        if c[0] >= clear_m:
            return tuple(round(float(x), 4) for x in p), c
    raise RuntimeError(f"no start pose within {reach} m of {pose} is {clear_m} m clear for robot {rob.name}")


def floor_geoms(model, data, top=0.03):
    """Geom ids a robot may stand on: geoms or bodies named floor or rug, and static planes and static level boxes at most `top` m high
    whose footprint is at least 0.3 m on each side (floor slabs, thresholds, mats). data must be forwarded."""
    out = []
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        nm, bn = model.geom(g).name, model.body(b).name
        static = int(model.body_weldid[b]) == 0
        if "floor" in nm or "rug" in nm or "rug" in bn or "floor" in bn:
            out.append(g)
        elif static and model.geom_type[g] == 0:                     # mjGEOM_PLANE
            out.append(g)
        elif static and model.geom_type[g] == 6:                     # mjGEOM_BOX
            R = data.geom_xmat[g].reshape(3, 3)
            sz = model.geom_size[g]
            if abs(R[2, 2]) > 0.999 and data.geom_xpos[g][2] + sz[2] <= top and min(sz[0], sz[1]) >= 0.15:
                out.append(g)
    return tuple(out)


def spawn_pose(rob, model, data, pose, floors=None, name=None, clear_m=CLEAR_M, reach=SPAWN_REACH_M, step=0.05):
    """The start for a default or named place: the nearest pose within `reach` of `pose` (same heading) that is clear_m clear
    (free_pose over a disc, no other places). Places the robot there; returns (pose, clearance). Raises naming the place and the robot
    when there is none: a start is never moved further than reach. floors: the geoms the start may touch (default floor_geoms:
    floors, rugs and mats; a scene with other floors passes its own, e.g. S02's floor slab)."""
    if floors is None:
        floors = floor_geoms(model, data)
    try:
        return free_pose(rob, model, data, pose, {}, clear_m, floors=floors, step=step, reach=reach, disc=True)
    except RuntimeError:
        raise RuntimeError(f"robot place {name or ''!s} {tuple(pose)}: no pose within {reach} m is {clear_m} m clear for robot "
                           f"{rob.name}; correct the place's coordinates") from None


def pose_option(robot_pose, places, default):
    """(name, (x, y, heading)) of a robot_pose option: None -> the default place, a str -> that named place, else explicit
    coordinates (name None; these are used as given)."""
    if robot_pose is None:
        return default, tuple(places[default])
    if isinstance(robot_pose, str):
        if robot_pose not in places:
            raise KeyError(f"unknown robot place {robot_pose!r}; known: {sorted(places)}")
        return robot_pose, tuple(places[robot_pose])
    return None, tuple(robot_pose)
