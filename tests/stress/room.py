"""Every movable object of the room dropped onto every support of the real room: table tops, shelves, the bottoms of the opened
drawers, seats. One opening is built per process as an episode builds it (the backend's own step, sleeping on); the drawers are
pulled open; the supports are found by casting rays down a 4 cm grid; then in each round one object is released over each support,
tilted, from three heights, all supports at once.

    PYTHONPATH=. .venv/bin/python tests/stress/room.py [-j N] [--rounds R] [--heights 0.5,1.0,1.5] [--room sNN|home] [--state S]
                                                                    ->  <temp>/roboaide-stress/room.json, exit 1 on a severe finding
                                                                        (another room: <temp>/roboaide-stress/<room>/room.json)
Any room: --room builds that room's default opening with its own adapter (tests/stress/common.py); S01 is the default and unchanged.
A kinetic energy rise of more than 5 J in one step (the room's total) is a numerical finding too.

The heights are 0.5, 1.0 and 1.5 m. Up to 1 m nothing may pass or sink into a support. From 1.5 m (5.4 m/s) some things do; those
are listed, in the output and in docs/physics.md, and do not fail the test. A numerical failure fails it at any height.

Severe: a numerical failure or an engine warning, a speed above 30 m/s, a step that stalls, an object that ends underneath the piece
of furniture it was dropped on (it went through), an object that ends more than 3 mm inside something at rest (both the dropped object
and the thing it is in: a neighbour still moving at the end of the round, e.g. a book knocked over and sliding, is passing through
the overlap, not resting in it). Objects that an equality, a
tendon or a bound behaviour ties to something else are not dropped here (the test moves an object by writing its pose, which would
tear such a tie); they are examined alone in objects.py. About fifteen minutes on 24 cores.

Rules (RULES; "new" is the default, "old" is the original rule set, kept as the baseline for replays):
  new  energy: per free body (a kinematic tree rooted at a free joint, not actuated), KE + gravitational PE may not rise in one step by
       more than max(0.1 J, 25 % of m g 1.5 m) (passive impacts only lose energy; the old whole-model KE +5 J counted the free fall of
       ~95 simultaneous drops). NaN, > 30 m/s and slow steps stay. Sunk: judged only at rest: the window runs on after the 0.6 s up to
       3 s after landing until every dropped object is below 0.05 m/s through the last 0.1 s; depth by mj_geomDistance; > 1.0 mm
       severe (drops up to 1 m), 0.5-1.0 mm minor (1.5 m: listed, minor). Every finding carries value + unit (J, mm, m/s, s).
       At rest = linear < 0.05 m/s AND angular < 0.5 rad/s through the last 0.1 s; a body not at rest at
       the end of the window is "not_settled" (speeds, contacts, depth; minor, severe if > 5 mm deep or > 1 m/s / > 50 rad/s).
       through = it ends below the support's top AND (its centre crossed the top face of one of the support's geoms inside that
       geom's own extent - through the material, a tunnel included - or it ends inside one of them); falling through an opening
       between the support's geoms is "fell_through_gap" and leaving over the edge is "left_support" (both info: support, landing
       body, final position), not faults.
  old  whole-model KE +5 J in one step; sunk > 3 mm at the end of the 0.6 s window (replays of runs made under the old rules).
Skips (both rules): a placement released inside something (deeper than 2 mm) is not made; it is counted per support x height with the
reason (the other thing: another dropped object, an item already on the support, furniture above, furniture at the support, the shell).
"""
import collections
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

OUT = os.path.join(tempfile.gettempdir(), "roboaide-stress")
TASK = "fetch-cup-right-hand"
ROOM, STATE = "s01", None                  # --room / --state (set before the worker processes are forked)
ENERGY_JUMP_J = 5.0                    # old rules: whole-model kinetic energy rise in one step
RULES = "new"                    # "old": the original rules (replays of old runs; --rules)
ENERGY_MIN_J, ENERGY_FRACTION, ENERGY_REF_M = 0.1, 0.25, 1.5     # per-body variant: max(0.1 J, 25 % of m g 1.5 m) per step
# the energy rule (replaces the per-body rule, which counted the energy a struck body legitimately
# receives): per CONTACT ISLAND, the bodies connected through contacts in this step or the previous one; the island's total
# KE + gravitational PE may not rise in one step by more than max(0.1 J, 2 % of its KE before the step). "body" = the per-body rule.
# "island_peak" (default): the same islands and limit, but the rise is measured against the island's
# highest KE + PE over the last ISLAND_WINDOW_S: a soft contact stores energy during an impact (KE + PE dips) and gives it back on the
# rebound, which the one-step "island" comparison read as a gain (clean single drops: 0.1-0.8 J just after landing, s02 s03 s05
# s06); a passive island never rises above its own recent level, an injection does.
ENERGY_RULE = "island_peak"
ISLAND_MIN_J, ISLAND_FRACTION, ISLAND_WINDOW_S = 0.1, 0.02, 0.1
SUNK_SEVERE_MM, SUNK_MINOR_MM, OLD_SUNK_MM = 1.0, 0.5, 3.0
REST_SPEED, REST_WAIT_S, REST_SPAN_S = 0.05, 3.0, 0.1             # new: judged at rest, waiting up to 3 s after landing
# at rest also needs a slow rotation (a 4 mm bingo chip tilted 5.9 deg, spinning 12-18 rad/s on one rim contact at
# 0.03 m/s passed the linear test and was read as sunk 1.4-1.5 mm). 0.5 rad/s: a point 10 cm from the centre then moves 5 cm/s, the
# linear tolerance, so for objects up to ~20 cm across the two tests agree; the chip's 12-18 rad/s is 24-36x above it.
REST_ANG = 0.5
# a body not at rest at the end of the window is its own finding, "not_settled" (not "sunk"): minor, severe when it is more than
# 5 mm inside something (deeper than any contact of a body at rest) or still fast 3 s after landing (> 1 m/s or > 50 rad/s: a
# slowly rolling ball stays minor, a body that jitters or spins up is severe)
NOT_SETTLED_DEPTH_MM, NOT_SETTLED_FAST_MPS, NOT_SETTLED_FAST_RADS = 5.0, 1.0, 50.0
# how a round starts: "snapshot" = tests/stress/snapshot.py, the whole room exactly as after the build
# (engine data, model fields, physics history, the adapter's backend checkpoint), so a round gives the same result whatever ran
# before it; "state" = the original behaviour (mjSTATE_FULLPHYSICS only). Default: snapshot with the new rules, state with the old.
CHECKPOINTS = None               # the folder of the per-worker checkpoints (--checkpoints); None: out_dir()
ROUND_RESET = None               # "state" / "snapshot": how a round is reset (--reset); None: by RULES
GRID, HEIGHTS, MUST_HOLD = 0.04, (0.5, 1.0, 1.5), 1.0      # drops from up to MUST_HOLD metres may not pass a support
AFTER_LANDING = 0.6                    # seconds simulated after the time a free fall from the height takes
MAX_KG, MAX_SIZE = 3.0, 0.45           # what a hand would carry and drop
SLOW_STEP_S, MAX_CONTACTS = 3.0, 30000  # a step slower or fuller than this is a failure of its own (an episode would stall)
TILT = Rotation.from_euler("xyz", (20, 10, 0), degrees=True)


def energy_limit(mass_kg, g=9.81):
    """New rule: the largest rise of a free body's KE + gravitational PE allowed in one step (J)."""
    return max(ENERGY_MIN_J, ENERGY_FRACTION * float(mass_kg) * g * ENERGY_REF_M)


def sunk_severity(depth_mm, height):
    """New rule: severity of an object at rest depth_mm inside something (None: not a finding)."""
    if depth_mm <= SUNK_MINOR_MM:
        return None
    return "severe" if depth_mm > SUNK_SEVERE_MM and height <= MUST_HOLD + 1e-9 else "minor"


def tree_label(m, b):
    """A report name for the kinematic tree of body b (geom -> body -> object). A tree starts at its first moving body
    (m.tree_bodyadr), which is not always a root: a drawer or door on a fixed carcass starts a tree under that carcass. The label
    is the first named body of the tree, else its first named geom, else "<nearest named ancestor>/#body<first>", else
    "#body<first>". tree_body_of finds the tree again from the label in the same build (triage replays look it up by it).
    Using the name of a body that is both a root and in the tree instead would report every tree hanging under a fixed body
    (unnamed drawers among them) as body ''."""
    b = int(b)
    t = int(m.body_treeid[b])
    if t < 0:
        return m.body(b).name or f"#body{b}"
    first = int(m.tree_bodyadr[t])
    sub = [i for i in range(first, m.nbody) if int(m.body_treeid[i]) == t]
    for i in sub:
        if m.body(i).name:
            return m.body(i).name
    for i in sub:
        for g in range(int(m.body_geomadr[i]), int(m.body_geomadr[i]) + int(m.body_geomnum[i])):
            if m.geom(g).name:
                return m.geom(g).name
    p = int(m.body_parentid[first])
    while p > 0 and not m.body(p).name:
        p = int(m.body_parentid[p])
    return f"{m.body(p).name}/#body{first}" if p > 0 else f"#body{first}"


def tree_body_of(m, name):
    """A body of the tree a report name (tree_label) belongs to, or -1: a body name, a geom name, "#body<id>" or
    "<ancestor>/#body<id>"."""
    if not name:
        return -1
    if "#body" in name:
        tail = name.rsplit("#body", 1)[1]
        return int(tail) if tail.isdigit() and 0 < int(tail) < m.nbody else -1
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    if b >= 0:
        return int(b)
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
    return int(m.geom_bodyid[g]) if g >= 0 else -1


# ---- floors and room exits ---------------------------------------------------------------------------------------------------
# A dropped object that ends under a floor, or that leaves the room, is not merely left_support (info): a room built alone has only
# its own floor slab, so anything leaving through the kitchen opening or off the exterior window sill could fall forever (s02 once
# gave hundreds of findings 24-44 m below the room). So:
#   fell_through_floor (severe): the object's centre ends more than FLOOR_UNDER_MM below the top of a floor that a ray straight up
#       from it meets first (floor = a wide, thin, static, colliding geom: floor_geoms);
#   left the room: it was released over an interior floor (top within FLOOR_TOP_TOL of 0) and ends over none. Where it crossed the
#       edge of the interior floors (trajectory samples every TRAJ_EVERY steps): a ray from the last sample over a floor to the first
#       one past it meets a static geom -> through_wall (severe: it passed a wall, a frame or glass); else the gap it used is a window
#       when it crossed more than OPENING_SILL_M above the floor (windows have sills, doors and room openings start at the floor:
#       severe through_window, since a closed window must hold it; the glazing has no collision in the build) or a door / room opening
#       (left_room, info); a gap whose bottom is a railing under a roof overhang with nothing in it (no glass look, sash or frame:
#       open_side_under_roof) is the open side of a balcony or porch: over_railing (info: an item going over an
#       open balcony rail is a real-world event, not a penetration);
#   dropped_outside_room (info): released over no interior floor (a support outside the room, e.g. the exterior window sill).
# tests/stress/common.build adds a catch ground at floor level under a room built alone that has none (as the home's ground), so an
# object leaving the room lands instead of falling forever.
FLOOR_UNDER_MM, FLOOR_TOP_TOL, FLOOR_MIN_AREA, FLOOR_MAX_HALF_H, FLOOR_MAX_TOP = 50.0, 0.01, 1.0, 0.4, 0.02
OPENING_SILL_M, TRAJ_EVERY, EDGE_TOL = 0.3, 5, 0.12
ROOF_MIN_M, GAP_STEP_M, GAP_SCAN_M, GAP_REACH_M = 0.5, 0.1, 1.5, 0.2      # over_railing (open_side_under_roof)


def ray_colliding(m, d, p, v, exclude=-1):
    """mj_ray that sees colliding geoms only: (distance, geom) or (-1.0, -1). mj_ray itself also returns look geoms (S04's shell wall
    head and ceiling are look-only boxes; a window check would hit the sashes' glass look, not their collision). Stepping past
    a look hit does not work: a ray that starts inside a box misses it, and the home shell's look skins wrap its collision walls. So
    for the call the geom groups are swapped (colliding -> 0, look -> 5) and the ray sees group 0 only."""
    # the groups are derived per call (O(ngeom)); a cache keyed on id(m) handed a freed model's groups to a new model
    # that reused its address (wrong length: a ValueError; same length: wrong rays)
    coll = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    groups = np.where(coll, 0, 5).astype(m.geom_group.dtype)
    orig = m.geom_group.copy()
    m.geom_group[:] = groups
    try:
        gid = np.zeros(1, np.int32)
        dist = mujoco.mj_ray(m, d, np.asarray(p, float), np.asarray(v, float), np.array([1, 0, 0, 0, 0, 0], np.uint8), 1, int(exclude), gid)
    finally:
        m.geom_group[:] = orig
    if dist < 0 or int(gid[0]) < 0:
        return -1.0, -1
    return float(dist), int(gid[0])


def floor_geoms(m, d):
    """Static colliding geoms that are floors or ground: planes, and boxes / meshes wider than FLOOR_MIN_AREA m2 (axis-aligned
    footprint) and thinner than 2 x FLOOR_MAX_HALF_H, whose top is at most FLOOR_MAX_TOP (ceilings, worktops and cabinet bases are
    wide thin static boxes too, but nothing ends "under" them by falling: the first Cfull3 replay read every object on a worktop as
    2 m under the S02 ceiling). -> {geom: (top z, xmin, xmax, ymin, ymax, interior)}: interior = its top
    is within FLOOR_TOP_TOL of z 0 (a room, porch or balcony floor; ground, plinth and lawn lie lower)."""
    out = {}
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if int(m.body_treeid[b]) >= 0 or not (int(m.geom_contype[g]) or int(m.geom_conaffinity[g])):
            continue
        if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            z = float(d.geom_xpos[g][2])                 # the harness's catch ground (common.add_catch_ground) is ground, not a room floor
            out[g] = (z, -np.inf, np.inf, -np.inf, np.inf, abs(z) <= FLOOR_TOP_TOL and m.geom(g).name != "stress_catch_ground")
            continue
        Rm = d.geom_xmat[g].reshape(3, 3)
        c = d.geom_xpos[g] + Rm @ m.geom_aabb[g][:3]
        h = np.abs(Rm) @ m.geom_aabb[g][3:]
        top = float(c[2] + h[2])
        if 4.0 * h[0] * h[1] > FLOOR_MIN_AREA and h[2] < FLOOR_MAX_HALF_H and top <= FLOOR_MAX_TOP:
            out[g] = (top, float(c[0] - h[0]), float(c[0] + h[0]), float(c[1] - h[1]), float(c[1] + h[1]), abs(top) <= FLOOR_TOP_TOL)
    return out


def over_interior(floors, xy, tol=0.0):
    """Is the point (x, y) over an interior floor (floor_geoms), its footprint grown by tol? -> that floor's top or None."""
    for top, x0, x1, y0, y1, inner in floors.values():
        if inner and x0 - tol <= xy[0] <= x1 + tol and y0 - tol <= xy[1] <= y1 + tol:
            return top
    return None


def _static_hit(m, d, p, v, root):
    """Distance along v from p to the first static colliding geom (the body's tree excluded), or None."""
    p, gone = np.asarray(p, float), 0.0
    for _ in range(64):
        dist, g = ray_colliding(m, d, p, v, root)
        if dist < 0:
            return None
        if int(m.body_treeid[m.geom_bodyid[g]]) < 0:
            return gone + dist
        p = p + np.asarray(v, float) * (dist + 1e-4)         # a moving body (another object, a sash leaf): look past it
        gone += dist + 1e-4
    return None


def floor_above(m, d, floors, root, p):
    """The floor a ray straight up from p meets first (the body's own tree excluded): (geom, its top) or (None, None)."""
    dist, g = ray_colliding(m, d, p, [0.0, 0.0, 1.0], root)
    if dist < 0 or g not in floors:
        return None, None
    return g, floors[g][0]


OVERHEAD_Z, RELEASE_MARGIN = 1.9, 0.05
MIN_HEADROOM, HEAD_CLEAR = 0.1, 0.02           # release_height


def overhead_head(m, d, x, y, z, reach):
    """The lowest fixed high geom over a support point within reach above it (hit point above OVERHEAD_Z: a ceiling, the wall head over
    a window, a lintel) -> (name, hit z), else None. Shelves and wall cabinets over a support (lower than OVERHEAD_Z) are left to the
    contact skip."""
    p = np.array([x, y, z + 0.005])
    for _ in range(64):
        dist, g = ray_colliding(m, d, p, [0.0, 0.0, 1.0])
        if dist < 0 or p[2] + dist > z + reach:
            return None
        if int(m.body_treeid[m.geom_bodyid[g]]) < 0 and p[2] + dist > OVERHEAD_Z:
            return m.geom(g).name or m.body(m.geom_bodyid[g]).name, float(p[2] + dist)
        p = p + np.array([0.0, 0.0, dist + 1e-4])
    return None


def overhead_block(m, d, x, y, z, height):
    """The fixed high geom that a release height + RELEASE_MARGIN above a support point would pass -> its name, else None. Without it
    the S04 window sill (1.52 m) and the S05 wall cubby (1.75 m) were dropped onto from 1.5 m, i.e. from 3.0-3.25 m, above the 2.4 m
    ceiling and the wall head; the objects started outside the room."""
    h = overhead_head(m, d, x, y, z, height + RELEASE_MARGIN)
    return h[0] if h else None


def release_height(height, headroom, obj_h):
    """The drop height under a head (lower the release, don't skip it): min(requested, headroom - object height - 20 mm),
    i.e. the object's top stays HEAD_CLEAR under the head (the object's half-height above its centre, the centre half-height above its
    bottom). None (skip) only when the headroom is under MIN_HEADROOM, or the object itself does not fit under the head."""
    if headroom is None:
        return height
    if headroom < MIN_HEADROOM:
        return None
    h = min(height, headroom - obj_h - HEAD_CLEAR)
    return round(h, 4) if h >= 0.0 else None


def supports_inside(supports, floors):
    """Split find_supports' [(name, x, y, z)] into (kept, outside): a drop point is kept when it lies over an interior floor (a
    room, porch or balcony floor: floor_geoms' interior, top at z 0). Example: S02's west window has an exterior sill (frame_c5,
    x -0.336..-0.115, outside the wall face at -0.12) that a ray from above reaches; drops released there fell outside the house and
    were read as room failures. Rooms whose only floor is an infinite plane (S01) keep every point."""
    kept, outside = [], []
    for s in supports:
        (kept if over_interior(floors, s[1:3]) is not None else outside).append(s)
    return kept, outside


def _static_geom(m, d, p, v, root):
    """(distance, geom) along v from p to the first static colliding geom (the body's tree excluded), or (None, -1)."""
    p, gone = np.asarray(p, float), 0.0
    for _ in range(64):
        dist, g = ray_colliding(m, d, p, v, root)
        if dist < 0:
            return None, -1
        if int(m.body_treeid[m.geom_bodyid[g]]) < 0:
            return gone + dist, g
        p = p + np.asarray(v, float) * (dist + 1e-4)
        gone += dist + 1e-4
    return None, -1


def open_side_under_roof(m, d, root, mid, seg, gap_bottom_z):
    """Is the gap an item crossed at `mid` the open side of a balcony / porch (a railing under a roof overhang, nothing in between)
    rather than a window? By mechanism: (1) what is over the crossing is a roof, soffit or ceiling: its extent
    along the crossing's horizontal direction is at least ROOF_MIN_M (a window head / lintel is a wall's thickness); (2) the gap is
    empty: horizontal rays along the crossing direction, every GAP_STEP_M from just over the gap bottom up to just under that roof
    (at most GAP_SCAN_M), meet no geom of ANY group (collision or look: glazing has a look but no collision, sashes and frames have
    both) within GAP_REACH_M on either side of the crossing. A window (glass look, frame, sash) or a wall opening with a lintel stays
    a window. -> bool"""
    h = np.array([float(seg[0]), float(seg[1]), 0.0])
    n = float(np.linalg.norm(h))
    if n < 1e-9:
        return False
    h /= n
    up, g = _static_geom(m, d, mid, [0.0, 0.0, 1.0], root)
    if g < 0:
        return False
    Rm = d.geom_xmat[g].reshape(3, 3)
    half = np.abs(Rm) @ m.geom_aabb[g][3:]
    if 2.0 * float(abs(h[0]) * half[0] + abs(h[1]) * half[1]) < ROOF_MIN_M:
        return False
    top = float(mid[2]) + float(up)
    tree = int(m.body_treeid[root]) if root >= 0 else -2
    gid = np.zeros(1, np.int32)
    z = gap_bottom_z + 0.03
    while z <= min(top - 0.03, gap_bottom_z + GAP_SCAN_M):
        p = np.array([float(mid[0]), float(mid[1]), z]) - h * GAP_REACH_M
        gone = 0.0
        for _ in range(16):
            dist = mujoco.mj_ray(m, d, p, h, None, 1, int(root), gid)
            if dist < 0 or int(gid[0]) < 0 or gone + dist > 2.0 * GAP_REACH_M:
                break
            b = int(m.geom_bodyid[int(gid[0])])
            r = int(m.body_rootid[b])
            loose = int(m.body_jntadr[r]) >= 0 and int(m.jnt_type[int(m.body_jntadr[r])]) == int(mujoco.mjtJoint.mjJNT_FREE)
            if not (loose or (tree >= 0 and int(m.body_treeid[b]) == tree)):
                return False                                 # glass, a sash, a frame, a wall: not an open side (loose items are passed)
            p = p + h * (dist + 1e-4)
            gone += dist + 1e-4
        z += GAP_STEP_M
    return True


def exit_verdict(m, d, floors, root, release, traj):
    """Floor / room-exit verdict of one dropped object at the end of its window (see the block comment), or None. release: its
    centre at release; traj: its centre every TRAJ_EVERY steps (oldest first, the end last)."""
    end = np.asarray(traj[-1], float)
    g, top = floor_above(m, d, floors, root, end)
    if g is None:                                    # a ray that starts inside the slab meets nothing: the floor under its footprint
        top = over_interior(floors, end[:2])
        g = next((k for k, v in floors.items() if v[5] and v[0] == top and v[1] <= end[0] <= v[2] and v[3] <= end[1] <= v[4]), None)
    if g is not None and (top - end[2]) * 1000.0 > FLOOR_UNDER_MM:
        return dict(kind="fell_through_floor", severity="severe", floor=m.geom(g).name, under_mm=round((top - end[2]) * 1000.0, 1))
    if over_interior(floors, release[:2]) is None:
        return dict(kind="dropped_outside_room", severity="info")
    if over_interior(floors, end[:2], EDGE_TOL) is not None:       # against a wall, on a skirting or a balcony rail: still in
        return None
    last = max((i for i, p in enumerate(traj) if over_interior(floors, p[:2]) is not None), default=0)
    p0, p1 = np.asarray(traj[last], float), np.asarray(traj[min(last + 1, len(traj) - 1)], float)
    seg = p1 - p0
    n = float(np.linalg.norm(seg))
    hit = _static_hit(m, d, p0, seg / n, root) if n > 1e-9 else None
    if hit is not None and hit <= n:
        _, g = ray_colliding(m, d, p0 + seg / n * max(hit - 1e-3, 0.0), seg / n, root)
        return dict(kind="through_wall", severity="severe", wall=m.geom(g).name if g >= 0 else "", at=[round(float(v), 3) for v in p0 + seg * (hit / n)])
    # an open gap: what is under and over the crossing tells what it was. The bottom of the gap is the first static geom under it
    # (a sill or wall top; a threshold, floor, porch edge or ground for a door, a room opening or an open edge); a lintel or ceiling
    # over it closes a window. Gap bottom above OPENING_SILL_M: with something over it a window (a closed window must hold:
    # severe), with nothing over it the object went over the wall top (a room built alone has no ceiling, or the drop started
    # above the walls: info, harness); else a door / opening / open porch or balcony edge (info).
    floor_top = over_interior(floors, p0[:2])
    floor_top = floor_top if floor_top is not None else 0.0
    bottom, mid, down = -np.inf, (p0 + p1) / 2, None         # the highest static top under the path between the two samples
    for f in np.linspace(0.0, 1.0, 11):
        q = p0 + (p1 - p0) * f
        h = _static_hit(m, d, q, [0.0, 0.0, -1.0], root)
        if h is not None and float(q[2] - h) - floor_top > bottom:
            bottom, mid, down = float(q[2] - h) - floor_top, q, h
    where = [round(float(v), 3) for v in mid]
    over = _static_hit(m, d, mid, [0.0, 0.0, 1.0], root)
    info = dict(crossed_at=where, above_floor_m=round(float(mid[2]) - floor_top, 3), gap_bottom_m=round(bottom, 3) if down is not None else None)
    if bottom > OPENING_SILL_M:
        if over is not None:
            if open_side_under_roof(m, d, root, mid, p1 - p0, floor_top + bottom):
                return dict(kind="over_railing", severity="info", **info)
            return dict(kind="through_window", severity="severe", **info)
        return dict(kind="over_wall_top", severity="info", **info)
    return dict(kind="left_room", severity="info", **info)


class BodyEnergy:
    """KE + gravitational PE of every kinematic tree, at the start of a step: call with the qvel saved before mj_step, after it (d.qM
    and d.xipos are then those of the state the step started from, the same instant as d.energy). KE of a tree = 1/2 sum over its
    dofs of qvel (M qvel) (M is block-diagonal by tree). `check` marks the trees the energy rule applies to: rooted at a free joint
    and not actuated (an actuator may do work)."""

    def __init__(self, m):
        self.m = m
        self.g = -float(m.opt.gravity[2])
        self.nt = int(m.ntree)
        self.body_tree, self.dof_tree = np.asarray(m.body_treeid), np.asarray(m.dof_treeid)
        ok = self.body_tree >= 0
        self.ok, self.wmass = ok, np.asarray(m.body_mass)[ok] * self.g
        self.mass = np.bincount(self.body_tree[ok], weights=np.asarray(m.body_mass)[ok], minlength=self.nt)
        self.limit = np.array([energy_limit(x, self.g) for x in self.mass]) if self.nt else np.zeros(0)
        self.names = [""] * self.nt
        self.check = np.zeros(self.nt, bool)
        for b in range(1, m.nbody):
            t = int(m.body_treeid[b])
            if t >= 0 and int(m.body_rootid[b]) == b and not self.names[t]:
                self.check[t] = m.body_jntnum[b] > 0 and int(m.jnt_type[m.body_jntadr[b]]) == int(mujoco.mjtJoint.mjJNT_FREE)
        for t in range(self.nt):                                  # every tree, also those under a fixed body (tree_label)
            self.names[t] = tree_label(m, int(m.tree_bodyadr[t]))
        for a in range(m.nu):
            if int(m.actuator_trntype[a]) in (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)):
                t = int(m.dof_treeid[m.jnt_dofadr[m.actuator_trnid[a, 0]]])
                if t >= 0:
                    self.check[t] = False
        self.Mv = np.zeros(m.nv)

        self.actuated = np.zeros(self.nt, bool)
        for a in range(m.nu):
            if int(m.actuator_trntype[a]) in (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)):
                t = int(m.dof_treeid[m.jnt_dofadr[m.actuator_trnid[a, 0]]])
                if t >= 0:
                    self.actuated[t] = True
        self.geom_tree = np.asarray(m.body_treeid)[np.asarray(m.geom_bodyid)]
        # joint springs (hinge / slide with stiffness): their potential energy belongs to the tree's mechanical energy; without it a
        # spring-loaded part (S02 kitchen scale: its stage spring under the steel bowl) released on waking reads as a gain
        sj = [j for j in range(m.njnt) if float(m.jnt_stiffness[j]) > 0 and int(m.jnt_type[j]) in
              (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)) and int(m.dof_treeid[m.jnt_dofadr[j]]) >= 0]
        self.sj_q = np.array([int(m.jnt_qposadr[j]) for j in sj], int)
        self.sj_k = np.array([float(m.jnt_stiffness[j]) for j in sj])
        self.sj_ref = np.array([float(m.qpos_spring[m.jnt_qposadr[j]]) for j in sj])
        self.sj_tree = np.array([int(m.dof_treeid[m.jnt_dofadr[j]]) for j in sj], int)

    def parts(self, d, qvel, qpos=None):
        """(KE, potential energy: gravity + joint springs) per tree; qpos: the positions of the same instant (default d.qpos)."""
        mujoco.mj_mulM(self.m, d, self.Mv, qvel)
        ke = 0.5 * np.bincount(self.dof_tree, weights=qvel * self.Mv, minlength=self.nt)
        pe = np.bincount(self.body_tree[self.ok], weights=self.wmass * d.xipos[self.ok, 2], minlength=self.nt)
        if len(self.sj_q):
            q = (d.qpos if qpos is None else qpos)[self.sj_q]
            pe = pe + np.bincount(self.sj_tree, weights=0.5 * self.sj_k * (q - self.sj_ref) ** 2, minlength=self.nt)
        return ke, pe

    def __call__(self, d, qvel):
        ke, pe = self.parts(d, qvel)
        return ke + pe

    def edges(self, d):
        """Tree pairs in contact now (both dynamic, different trees): int array (k, 2)."""
        if d.ncon == 0 or self.nt == 0:
            return np.zeros((0, 2), int)
        t = self.geom_tree[np.asarray(d.contact.geom)[:d.ncon]]
        t = t[(t[:, 0] >= 0) & (t[:, 1] >= 0) & (t[:, 0] != t[:, 1])]
        return t

    def islands(self, edges):
        """Component label per tree from contact pairs."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        if len(edges) == 0:
            return np.arange(self.nt)
        g = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(self.nt, self.nt))
        return connected_components(g, directed=False)[1]

    def island_peaks(self, gain, ke_before, edges, e_now, hist_e, hist_k):
        """island_peak: of the islands whose one-step gain passes the limit, those whose KE + PE now exceeds their highest total
        over the window (hist_e / hist_k: per-tree energy and KE of the earlier steps, oldest first) by more than
        max(ISLAND_MIN_J, ISLAND_FRACTION x their highest KE in the window): [(culprit, rise over the peak, limit, peak KE, members)]."""
        out = []
        if not hist_e:
            return out
        H, K = np.array(hist_e), np.array(hist_k)
        for cul, ig, lim, ik, mem in self.island_gains(gain, ke_before, edges):
            peak = float(H[:, mem].sum(axis=1).max())
            kpk = float(K[:, mem].sum(axis=1).max())
            lim2 = max(ISLAND_MIN_J, ISLAND_FRACTION * kpk)
            rise = float(e_now[mem].sum()) - peak
            if rise > lim2:
                out.append((cul, rise, lim2, kpk, mem))
        return out

    def island_gains(self, gain, ke_before, edges):
        """Islands whose KE + PE rose beyond max(ISLAND_MIN_J, ISLAND_FRACTION x their KE before the step): [(culprit tree,
        island gain, limit, island KE, member trees)]; islands with an actuated tree are left out (an actuator may do work)."""
        lab = self.islands(edges)
        ig = np.bincount(lab, weights=gain, minlength=lab.max() + 1)
        ik = np.bincount(lab, weights=ke_before, minlength=lab.max() + 1)
        act = np.bincount(lab, weights=self.actuated.astype(float), minlength=lab.max() + 1) > 0
        lim = np.maximum(ISLAND_MIN_J, ISLAND_FRACTION * ik)
        out = []
        for c in np.nonzero((ig > lim) & ~act)[0]:
            mem = np.nonzero(lab == c)[0]
            cul = int(mem[np.argmax(gain[mem])])
            out.append((cul, float(ig[c]), float(lim[c]), float(ik[c]), mem))
        return out


def body_at_rest(m, d, b, vel6=None):
    """Body b moves slower than the rest tolerances (linear REST_SPEED at its centre of mass, angular REST_ANG). A body without
    degrees of freedom is at rest."""
    if int(m.body_dofnum[b]) == 0 and int(m.body_treeid[b]) < 0:
        return True
    vel6 = np.zeros(6) if vel6 is None else vel6
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, vel6, 0)
    return float(np.abs(vel6[3:]).max()) <= REST_SPEED and float(np.linalg.norm(vel6[:3])) <= REST_ANG


def rest_finding(m, d, kind, sname, geoms, height, lin, ang, settle_s=None):
    """New rules: the verdict on one dropped object at the end of its window. lin / ang: its largest linear (m/s, centre of mass) and
    angular (rad/s) speed through the last 0.1 s. At rest (lin <= REST_SPEED and ang <= REST_ANG): "sunk" when more than 0.5 mm
    inside something that is at rest too (depth by mj_geomDistance; sunk_severity), else None. Not at rest: "not_settled" with its
    speeds, contacts and depth (severity: NOT_SETTLED_* above)."""
    mine = set(geoms)
    rest = lin <= REST_SPEED and ang <= REST_ANG
    deep, other, n, others = 0.0, "", 0, []
    for i in range(d.ncon):
        c = d.contact[i]
        if (c.geom1 in mine) == (c.geom2 in mine):
            continue
        g = int(c.geom2 if c.geom1 in mine else c.geom1)
        n += 1
        nb = m.body(m.body_rootid[m.geom_bodyid[g]]).name
        if nb not in others:
            others.append(nb)
        if c.dist >= -SUNK_MINOR_MM / 1000.0:
            continue
        if rest and not body_at_rest(m, d, int(m.geom_bodyid[g])):
            continue                                    # the neighbour is still moving: a pair is judged only when both are at rest
        real = float(mujoco.mj_geomDistance(m, d, int(c.geom1), int(c.geom2), 0.0, None))
        if real < deep:
            deep, other = real, nb
    mm = round(-deep * 1000, 2)
    if not rest:
        sev = "severe" if (mm > NOT_SETTLED_DEPTH_MM or lin > NOT_SETTLED_FAST_MPS or ang > NOT_SETTLED_FAST_RADS) else "minor"
        return dict(kind="not_settled", severity=sev, object=kind, support=sname, height=height, lin_mps=round(float(lin), 3),
                    ang_rads=round(float(ang), 2), contacts=n, touching=others[:5], depth_mm=mm, into=other, value=mm, unit="mm")
    sev = sunk_severity(mm, height)
    if not sev:
        return None
    return dict(kind="sunk", severity=sev, object=kind, support=sname, into=other, height=height, depth_mm=mm, value=mm, unit="mm",
                **(dict(settle_s=settle_s) if settle_s is not None else {}))


def support_footprint(m, d, body, z, tol=0.015, geoms=None):
    """The horizontal footprint of a support at its surface: the xy boxes of the support body's colliding geoms whose top is within
    tol of the surface height z (all its colliding geoms when none is)."""
    gs = [g for g in (range(m.ngeom) if geoms is None else geoms) if int(m.geom_bodyid[g]) == body and (m.geom_contype[g] or m.geom_conaffinity[g])]
    boxes, alls = [], []
    for g in gs:
        R = d.geom_xmat[g].reshape(3, 3)
        c = d.geom_xpos[g] + R @ m.geom_aabb[g, :3]
        h = np.abs(R) @ m.geom_aabb[g, 3:]
        b = (c[0] - h[0], c[1] - h[1], c[0] + h[0], c[1] + h[1])
        alls.append(b)
        if abs(c[2] + h[2] - z) <= tol:
            boxes.append(b)
    return boxes or alls


def _inside(boxes, xy):
    return any(b[0] <= xy[0] <= b[2] and b[1] <= xy[1] <= b[3] for b in boxes)


def ray_geom(m, d, g, p, v):
    """Distance along p + x v (in units of v) to geom g, -1 if none; from inside a convex geom it meets the way out."""
    p, v = np.asarray(p, float), np.asarray(v, float)
    t = int(m.geom_type[g])
    if t == int(mujoco.mjtGeom.mjGEOM_MESH):
        return float(mujoco.mj_rayMesh(m, d, g, p, v))
    if t == int(mujoco.mjtGeom.mjGEOM_HFIELD):
        return float(mujoco.mj_rayHfield(m, d, g, p, v))
    return float(mujoco.mju_rayGeom(d.geom_xpos[g], d.geom_xmat[g], m.geom_size[g], p, v, t))


class ThroughTracker:
    """New rules: is a dropped object that ends below its support's top a "through"?
    through: its centre crossed the top face of one of the support's geoms and the centre's path in that step meets the geom itself
    (exact ray test on the primitive / convex mesh; the geom's box only preselects), a tunnel included, or it ends inside one of the
    support's geoms (rays up and down from its centre both meet the geom). Otherwise it fell through an
    opening between the support's geoms (fell_through_gap: ends inside the support's footprint) or left over its edge (left_support:
    ends outside it); both are info, not faults. A grazing contact with an edge on the way past is neither.
    Bottom-exit rule: a crossing of the top face only counts once the centre also leaves that geom through its
    BOTTOM face while inside the geom's footprint at that step (a one-step tunnel included). A centre that dips below the top face
    on impact (soft light contact) and then leaves the support over its edge is dip_then_off_edge (info), not a through.
    Material rule (for example the s02 ladle on trolley prim18): the centre is a proxy. A concave object (ladle, mug, basket) has its
    centre in air, outside its own hulls, and its centre can pass through a thin plate while its material goes round the plate's edge.
    A bottom exit therefore counts only with material evidence on the crossed geom between the top-face crossing and the bottom exit:
    (1) press-through: some object geom went >= MATERIAL_MM into it (mj_geomDistance, signed), or
    (2) tunnel: the object's material was wholly above the geom's top face at one step and wholly below its bottom face at the next
        (geom-aabb corners of the object in the geom's frame).
    Without either it is a centre-only crossing: not a through (dip_then_off_edge, info, says so). Objects with no listed geoms keep
    the centre-only rule.
    objs: [(its geoms, support body id, support surface z)]; update(d, bodies) after every step."""

    MATERIAL_MM = 1.0

    def __init__(self, m, d, objs, body_geoms=None):
        self.m, self.n = m, len(objs)
        self.sup = np.array([sb for _, sb, _ in objs], int)
        self.og = [np.array([g for g in (gs or []) if m.geom_contype[g] or m.geom_conaffinity[g]], int) for gs, _, _ in objs]
        self.pen = [dict() for _ in objs]      # support-geom index -> deepest material reach into it (m, signed) while pending
        self.side = [dict() for _ in objs]     # support-geom index -> (step, side) of the object's material: +1 above, -1 below, 0
        self.flip = [set() for _ in objs]      # support-geom indices the material jumped across (+1 -> -1 on consecutive steps)
        self.centre_only = [None] * len(objs)  # a bottom exit without material evidence (trace)
        self.z = np.array([z for _, _, z in objs], float)
        bg = body_geoms or {}
        self.sg = []
        for _, sb, _ in objs:
            gs = bg.get(sb) if bg else None
            gs = [g for g in (range(m.ngeom) if gs is None else gs) if int(m.geom_bodyid[g]) == sb and (m.geom_contype[g] or m.geom_conaffinity[g])]
            self.sg.append(np.array(gs, int))
        self.boxes = [support_footprint(m, d, sb, z, geoms=bg.get(sb) if bg else None) for _, sb, z in objs]
        # the support's outline: the rectangle around its surface pieces (an opening between pieces is inside it, the edge is its border)
        self.hull = [[(min(b[0] for b in bx), min(b[1] for b in bx), max(b[2] for b in bx), max(b[3] for b in bx))] if bx else [] for bx in self.boxes]
        self.left = np.zeros(self.n, bool)
        self.crossed = [None] * self.n     # the geom whose bottom face the centre left through (a through)
        self.dipped = [None] * self.n      # the geom whose top face the centre crossed (pending until it leaves the bottom face)
        self.dip = [None] * self.n         # at the first top-face crossing: step, centre speed, local centre (as trace)
        self.trace = [None] * self.n       # at the crossing: step, centre speed (m/s), the centre in the crossed geom's frame
        self.prev, self.steps = None, 0

    def _local(self, d, k, p):
        """Object k's centre p in the frames of its support's geoms: (local xyz - aabb centre) and the aabb half sizes."""
        gs = self.sg[k]
        R = d.geom_xmat[gs].reshape(-1, 3, 3)
        loc = np.einsum("gji,gj->gi", R, p[None, :] - d.geom_xpos[gs]) - self.m.geom_aabb[gs, :3]
        return loc, self.m.geom_aabb[gs, 3:]

    def update(self, d, bodies):
        self.steps += 1
        p = d.xipos[bodies].copy()
        for k in range(self.n):
            if self.crossed[k] is not None or not len(self.sg[k]):
                continue
            if p[k, 2] >= self.z[k] - 0.003 and not self.left[k] and not _inside(self.hull[k], p[k, :2]):
                self.left[k] = True
            if self.prev is None:
                continue
            now, h = self._local(d, k, p[k])
            was, _ = self._local(d, k, self.prev[k])
            inside_xy = (np.abs(now[:, 0]) <= h[:, 0]) & (np.abs(now[:, 1]) <= h[:, 1])
            crossing = (was[:, 2] >= h[:, 2]) & (now[:, 2] < h[:, 2])           # through the top face this step
            cand = np.nonzero(crossing & inside_xy)[0]                          # the geom's box: candidates only
            seg = p[k] - self.prev[k]
            hit = [i for i in cand if 0.0 <= ray_geom(self.m, d, int(self.sg[k][i]), self.prev[k], seg) <= 1.0]   # the path meets the geom itself
            v = (p[k] - self.prev[k]) / max(float(self.m.opt.timestep), 1e-9)
            rec = lambda i: dict(step=self.steps, speed_mps=round(float(np.linalg.norm(v)), 2),
                                 local_mm=[round(float(x) * 1000, 1) for x in now[i]], half_mm=[round(float(x) * 1000, 1) for x in h[i]])
            if len(hit) and self.dipped[k] is None:
                self.dipped[k], self.dip[k] = int(hit[0]), rec(hit[0])
            # the bottom face: below it now, not below it before (or a top crossing in this same step), inside the footprint now
            pend = set(hit) | ({self.dipped[k]} if self.dipped[k] is not None else set())
            if len(self.og[k]):
                near = set(np.nonzero(inside_xy & (np.abs(now[:, 2]) <= h[:, 2] + 0.25))[0].tolist()) | pend
                self._material(d, k, near, pend)
            out_ = [i for i in sorted(pend) if now[i, 2] < -h[i, 2] and (was[i, 2] >= -h[i, 2] or i in hit) and inside_xy[i]]
            if out_ and len(self.og[k]):
                ok = [i for i in out_ if self.pen[k].get(i, 1.0) <= -self.MATERIAL_MM / 1000 or i in self.flip[k]]
                if not ok and self.centre_only[k] is None:
                    i = out_[0]
                    self.centre_only[k] = dict(rec(i), entered=self.dip[k], geom=int(self.sg[k][i]),
                                               material_min_mm=round(1000 * self.pen[k].get(i, float("nan")), 2))
                out_ = ok
            if out_:
                self.crossed[k] = int(self.sg[k][out_[0]])
                self.trace[k] = dict(rec(out_[0]), entered=self.dip[k])
                if len(self.og[k]):
                    i = out_[0]
                    self.trace[k]["material"] = "tunnel" if i in self.flip[k] else "press"
                    self.trace[k]["material_min_mm"] = round(1000 * self.pen[k].get(i, float("nan")), 2)
        self.prev = p

    def _material(self, d, k, near, pend):
        """Material evidence for object k against its support's geoms `near` (side, for tunnels) and `pend` (signed depth)."""
        m, og = self.m, self.og[k]
        # the object's geom-aabb corners in world
        sgn = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        R = d.geom_xmat[og].reshape(-1, 3, 3)
        loc = m.geom_aabb[og, None, :3] + sgn[None] * m.geom_aabb[og, None, 3:]                     # (n, 8, 3) geom frame
        pts = (np.einsum("gij,gkj->gki", R, loc) + d.geom_xpos[og, None, :]).reshape(-1, 3)
        for i in near:
            g = int(self.sg[k][i])
            Rg = d.geom_xmat[g].reshape(3, 3)
            q = (pts - d.geom_xpos[g]) @ Rg - m.geom_aabb[g, :3]                 # the corners in the geom's (aabb-centred) frame
            hx, hy, hz = m.geom_aabb[g, 3:]
            over = q[:, 0].min() < hx and q[:, 0].max() > -hx and q[:, 1].min() < hy and q[:, 1].max() > -hy
            side = None if not over else (1 if q[:, 2].min() > hz else (-1 if q[:, 2].max() < -hz else 0))
            last = self.side[k].get(i)
            if last is not None and last[0] == self.steps - 1 and last[1] == 1 and side == -1:
                self.flip[k].add(i)
            self.side[k][i] = (self.steps, side)
        for i in pend:
            if self.pen[k].get(i, 1.0) <= -self.MATERIAL_MM / 1000:
                continue
            g = int(self.sg[k][i])
            best = self.pen[k].get(i, 1.0)
            for a in og:
                v = mujoco.mj_geomDistance(m, d, int(a), g, 0.01, None)
                if v < best:
                    best = v
                    if best <= -self.MATERIAL_MM / 1000:
                        break
            self.pen[k][i] = best

    def verdict(self, k, xy, d=None, centre=None):
        m = self.m
        if self.crossed[k] is not None:
            return "through", f"crossed the material of {m.geom(self.crossed[k]).name or m.body(m.geom_bodyid[self.crossed[k]]).name} (centre in through its top face and out through its bottom face inside its extent)"
        if d is not None and centre is not None and len(self.sg[k]):
            loc, h = self._local(d, k, np.asarray(centre, float))
            ins = [i for i in np.nonzero(np.all(np.abs(loc) <= h, axis=1))[0]            # in the box, and really inside: rays up and down
                   if ray_geom(m, d, int(self.sg[k][i]), centre, (0, 0, 1.0)) >= 0 and ray_geom(m, d, int(self.sg[k][i]), centre, (0, 0, -1.0)) >= 0]
            if len(ins):
                g = int(self.sg[k][ins[0]])
                return "through", f"ends inside {m.geom(g).name or m.body(m.geom_bodyid[g]).name}"
        if self.centre_only[k] is not None:     # the centre crossed the board, the material went round it (concave object)
            c = self.centre_only[k]
            g = c["geom"]
            return "dip_then_off_edge", (f"centre-only crossing of {m.geom(g).name or m.body(m.geom_bodyid[g]).name}: the centre "
                                         f"went in through its top face and out through its bottom face (step {c['step']}) but no "
                                         f"material crossed it (nearest material {'>= +10' if c['material_min_mm'] >= 9.99 else format(c['material_min_mm'], '+.2f')} "
                                         f"mm signed, {-self.MATERIAL_MM:g} mm needed; no "
                                         f"tunnel): the object went round it")
        if self.dipped[k] is not None:          # into the top face, never out of the bottom face inside the footprint
            g = int(self.sg[k][self.dipped[k]])
            return "dip_then_off_edge", (f"centre dipped below the top of {m.geom(g).name or m.body(m.geom_bodyid[g]).name} (entry "
                                         f"{self.dip[k]}) and came out of it other than through its bottom face, then left the support")
        if _inside(self.hull[k], xy) and not self.left[k]:
            return "fell_through_gap", "fell through an opening between the support's geoms (ends inside its outline)"
        return "left_support", "left over the support's edge" if self.left[k] else "ends outside the support's outline"


def skip_reason(m, other, placed_roots, free_roots, contact_z, support_z):
    """Why a placement released inside something is not made, from the root body of the deepest other thing."""
    if other in placed_roots:
        return "overlaps the object dropped at a neighbouring support"
    if other in free_roots:
        return "overlaps an item already on the support"
    if other == 0:
        return "inside the shell (wall, floor, ceiling)"
    return "furniture above (shelf, lid, frame)" if contact_z > support_z + 0.005 else "furniture at the support (edge, side, tilt)"


LIGHT_ROOMS = ("s01", "s02", "s03", "s04", "s05", "s06")


def layout_light_bodies(rooms=LIGHT_ROOMS):
    """{room: emitting body names} from the rooms' layout light rows, whatever the time of day (a row's glow / glow2 body, its
    parent, its targets' bodies; not `fixture`, which names an asset or the furniture a strip is set in), and S01's lamp lights
    (roboaide/render/presets.S01_LAMP_LIGHTS parents)."""
    out = {}
    for r in rooms:
        p = os.path.join(ROOT, "benchmark", r, "data", "layout.json")
        rows = json.load(open(p)).get("rows", []) if os.path.exists(p) else []
        names = set()
        for row in rows:
            if not isinstance(row, dict) or "light" not in row:
                continue
            for g in [row.get("glow")] + list(row.get("glow2") or []) + list(row.get("targets") or []):
                if isinstance(g, dict) and g.get("body"):
                    names.add(g["body"])
            if row.get("parent"):
                names.add(row["parent"])
        out[r] = names
    if "s01" in out:
        from roboaide.render import presets
        out["s01"] |= {L["parent"] for L in presets.S01_LAMP_LIGHTS if L.get("parent")}
    return out


def fixture_bodies(m, look, bindings=None, rows=None):
    """Body ids of the light fixtures, by mechanism (not by name, so a fixture such as the S02 hood counts with its behaviours): the
    emitting body of every light of the rooms' layout light rows (layout_light_bodies: independent of the time of day; in a home
    build under the room's prefix "sNN/"), plus, from the build's look, a body a lit light hangs from (parent) and the body of an
    emission target a light switches (a target holding a {light} entry, or one a Lamp binding's light names). The emitting body
    only, not its children. find_supports leaves them out."""
    look = look or {}
    lamp_lights = set()
    for b in bindings or ():
        b = b if isinstance(b, dict) else getattr(b, "__dict__", {})
        if b.get("type") == "Lamp":
            v = (b.get("bind") or {}).get("light")
            lamp_lights |= set(v if isinstance(v, (list, tuple)) else [v] if v else [])
    names = {L["parent"] for L in look.get("lights") or () if isinstance(L, dict) and L.get("parent")}
    for key, specs in (look.get("targets") or {}).items():
        specs = [s for s in specs or () if isinstance(s, dict)]
        if key in lamp_lights or any(s.get("light") for s in specs):
            names |= {s["body"] for s in specs if s.get("body")}
    for r, ns in (layout_light_bodies() if rows is None else rows).items():
        names |= ns | {f"{r}/{n}" for n in ns}
    # the named body only, not its children: a light may hang from a piece of furniture (S04's vanity top, S02's station carcass)
    # whose drawers stay supports
    return {i for i in (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in names) if i > 0}


class Room:
    def __init__(self, room=None, state=None):
        from tests.stress import common
        self.B = common.build(room or ROOM, state=state if state is not None else STATE, task=TASK)
        self.b = self.B                                 # model, data, step(), enable_sleep(), bindings
        self.used = self.B.used                         # {instance prefix: Asset}, recorded while the room was assembled
        self.m, self.d = self.B.model, self.B.data
        m, d = self.m, self.d
        self.b.enable_sleep()
        self.free = {b for b in range(m.nbody) if b and m.body_jntnum[m.body_rootid[b]] == 1
                     and m.jnt_type[m.body_jntadr[m.body_rootid[b]]] == mujoco.mjtJoint.mjJNT_FREE}
        self.open_drawers()
        self.supports, self.supports_outside = supports_inside(self.find_supports(), floor_geoms(m, d))   # no exterior sills
        self.objects = self.find_objects()
        self.state = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        self._wake()
        mujoco.mj_getState(m, d, self.state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.qpos0, self.skipped, self.broken = d.qpos.copy(), 0, False
        self.energy = BodyEnergy(m)
        mujoco.mj_forward(m, d)
        self.floors = floor_geoms(m, d)                 # fell_through_floor / room exits (exit_verdict)
        self.body_geoms = collections.defaultdict(list)
        for g in range(m.ngeom):
            self.body_geoms[int(m.geom_bodyid[g])].append(g)
        self.free_roots = {int(m.body_rootid[b]) for b in self.free}
        self.attempts, self.skips, self.unsettled = collections.Counter(), collections.Counter(), 0
        self.clamped = collections.Counter()              # (support, height) -> drops released lower under a ceiling / wall head
        self.ctrl0, self.mocap0 = d.ctrl.copy(), (d.mocap_pos.copy(), d.mocap_quat.copy())
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)        # a numerical failure must stay visible, not reset the room
        self.reset = ROUND_RESET or ("state" if RULES == "old" else "snapshot")
        self.snap = None
        if self.reset == "snapshot":
            from tests.stress.snapshot import Snapshot
            self.snap = Snapshot(m, d, hooks=[getattr(self.B, "backend", None)])

    def _wake(self):
        from roboaide.physics import speed
        speed.wake_all(self.m, self.d)

    def open_drawers(self):
        m, d = self.m, self.d
        pulls = []
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE and "drawer" in m.body(m.jnt_bodyid[j]).name.lower() and m.jnt_limited[j]:
                lo, hi = m.jnt_range[j]
                pulls.append((m.jnt_dofadr[j], 1.0 if abs(hi) > abs(lo) else -1.0))
        self._wake()
        for k in range(1500):
            for dof, sign in pulls:
                d.qfrc_applied[dof] = 25.0 * sign if k < 1000 else 0.0
            self.b.step()
        self.drawers = len(pulls)

    def find_supports(self):
        """[(name, x, y, z)]: up to two interior points of every piece of furniture a ray from above reaches."""
        m, d = self.m, self.d
        mujoco.mj_forward(m, d)
        lo, hi = d.geom_xpos.min(0), d.geom_xpos.max(0)
        xs, ys = np.arange(lo[0], hi[0], GRID), np.arange(lo[1], hi[1], GRID)
        gid = np.zeros(1, np.int32)
        grid = {}
        big = {int(t) for t in np.flatnonzero(np.bincount(m.body_treeid[m.body_treeid >= 0]) > 30)}      # the resident
        weight = np.bincount(m.body_rootid, weights=m.body_mass, minlength=m.nbody)
        light = {b for b in self.free if weight[m.body_rootid[b]] < 5.0}                                   # furniture on casters is a support too
        light |= fixture_bodies(m, getattr(self.B, "look", None), getattr(self.B, "bindings", None))      # a lamp is no shelf
        for ix, x in enumerate(xs):
            for iy, y in enumerate(ys):
                dist = mujoco.mj_ray(m, d, np.array([x, y, 2.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, gid)
                g = int(gid[0])
                if dist < 0 or g < 0 or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                    continue
                body = int(m.geom_bodyid[g])
                z = 2.0 - dist
                if z < 0.08 or z > 1.8 or body in light or int(m.body_treeid[body]) in big:
                    continue
                grid[(ix, iy)] = (body, z)
        by = {}
        for (ix, iy), (body, z) in grid.items():
            near = [grid.get((ix + a, iy + b)) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            if all(n is not None and n[0] == body and abs(n[1] - z) < 0.005 for n in near):
                by.setdefault((body, round(z, 2)), []).append((xs[ix], ys[iy], z))
        out = []
        for (body, _), pts in sorted(by.items()):
            p = np.array(pts)
            first = p[np.argmin(np.linalg.norm(p[:, :2] - p[:, :2].mean(0), axis=1))]
            out.append((m.body(body).name, *map(float, first)))
            far = p[np.argmax(np.linalg.norm(p[:, :2] - first[:2], axis=1))]
            if np.linalg.norm(far[:2] - first[:2]) > 0.25:
                out.append((m.body(body).name, *map(float, far)))
        return out

    def find_objects(self):
        """[(kind, root body, qpos address, dof address, geoms)]: one instance of every kind of small free object that nothing ties."""
        m = self.m
        # tied: whatever an equality (active or not: a behaviour may switch it on) or a tendon connects to something else
        tied = set()
        for e in range(m.neq):
            kind = int(m.eq_type[e])
            ends = []
            for i in (int(m.eq_obj1id[e]), int(m.eq_obj2id[e])):
                if i < 0:
                    continue
                if kind in (int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD)):
                    ends.append(int(m.site_bodyid[i]) if int(m.eq_objtype[e]) == int(mujoco.mjtObj.mjOBJ_SITE) else i)
                elif kind == int(mujoco.mjtEq.mjEQ_JOINT):
                    ends.append(int(m.jnt_bodyid[i]))
            roots = {int(m.body_rootid[b]) for b in ends}
            if len(roots) > 1 or len(ends) == 1:
                tied |= roots
        for t in range(m.ntendon):
            roots = set()
            for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
                kind, i = int(m.wrap_type[w]), int(m.wrap_objid[w])
                if kind == int(mujoco.mjtWrap.mjWRAP_JOINT):
                    roots.add(int(m.body_rootid[m.jnt_bodyid[i]]))
                elif kind == int(mujoco.mjtWrap.mjWRAP_SITE):
                    roots.add(int(m.body_rootid[m.site_bodyid[i]]))
                elif kind in (int(mujoco.mjtWrap.mjWRAP_SPHERE), int(mujoco.mjtWrap.mjWRAP_CYLINDER)):
                    roots.add(int(m.body_rootid[m.geom_bodyid[i]]))
            if len(roots) > 1:
                tied |= roots
        # a thing with a bound behaviour (a blister card holding its pills, a lid seated on its pot) cannot be moved by hand of the
        # test without tearing what the behaviour holds; those are examined alone in objects.py
        named = {m.body(i).name: i for i in range(m.nbody)}
        for kind, ids in ((mujoco.mjtObj.mjOBJ_JOINT, m.jnt_bodyid), (mujoco.mjtObj.mjOBJ_GEOM, m.geom_bodyid), (mujoco.mjtObj.mjOBJ_SITE, m.site_bodyid)):
            for i in range(len(ids)):
                named.setdefault(mujoco.mj_id2name(m, kind, i) or "", int(ids[i]))
        def walk(x):
            if isinstance(x, str):
                if x in named:
                    tied.add(int(m.body_rootid[named[x]]))
            else:
                for v in (x.values() if isinstance(x, dict) else x if isinstance(x, (list, tuple)) else ()):
                    walk(v)
        for b in self.B.bindings:
            walk(b.get("bind"))
        out, seen = [], set()
        for prefix, a in self.used.items():
            if isinstance(a, str) or a.name in seen or "bodies" not in a.meta:
                continue
            roots = [k for k, v in a.meta["bodies"].items() if not v["parent"]]
            if len(roots) != 1:
                continue
            root = self.B.root_body(prefix, roots[0])
            if root < 0 or root not in self.free or root in tied:
                continue
            bodies = [b for b in range(m.nbody) if m.body_rootid[b] == root]
            size = np.array(a.meta["bounds"][1], float) - np.array(a.meta["bounds"][0], float)
            if m.body_mass[bodies].sum() > MAX_KG or size.max() > MAX_SIZE:
                continue
            geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and (m.geom_contype[g] or m.geom_conaffinity[g])]
            if geoms:
                seen.add(a.name)
                out.append((a.name, root, int(m.jnt_qposadr[m.body_jntadr[root]]), int(m.jnt_dofadr[m.body_jntadr[root]]), geoms))
        return out

    def box(self, geoms):
        """(lowest z, centre x, centre y) of geoms: mesh collision hulls exactly, other shapes by their boxes."""
        m, d = self.m, self.d
        lo, hi = np.full(3, 1e9), np.full(3, -1e9)
        for g in geoms:
            R = d.geom_xmat[g].reshape(3, 3)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                from tests.stress.objects import hull_vertices
                v = hull_vertices(m, m.geom_dataid[g]) @ R.T + d.geom_xpos[g]      # the collision hull, not every vertex
                lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
            else:
                c = d.geom_xpos[g] + R @ m.geom_aabb[g, :3]
                h = np.abs(R) @ m.geom_aabb[g, 3:]
                if int(m.geom_type[g]) in (mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_SPHERE):
                    h = np.sqrt((R * R) @ (m.geom_size[g] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_ELLIPSOID else np.full(3, m.geom_size[g, 0])) ** 2)
                lo, hi = np.minimum(lo, c - h), np.maximum(hi, c + h)
        self.top = float(hi[2])
        return float(lo[2]), float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2)

    def round(self, r, height, pairs=None):
        """Release object (i + r) over support i for every support, step, and report what went wrong. pairs: [(support index,
        object index)] released together instead (a batch of an explicit case list, case_batches; r is then only a label)."""
        m, d = self.m, self.d
        if self.snap is not None:                         # the room exactly as after the build (whatever ran before)
            self.snap.restore()
            self.broken = False
        else:
            if self.broken:                               # the round before failed numerically: nothing of it may stay in the data
                mujoco.mj_resetData(m, d)
                d.ctrl[:], d.mocap_pos[:], d.mocap_quat[:] = self.ctrl0, *self.mocap0
                self.broken = False
            mujoco.mj_setState(m, d, self.state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
            d.qfrc_applied[:] = 0
        warn0 = np.array([w.number for w in d.warning])
        placed = []
        self.last_skipped = []                            # (support, object) of the placements not made (released inside something)
        self.last_clamped = {}                            # (support, object) -> release height, when lowered under a head
        n = len(self.objects)
        if pairs is None:
            pairs = [(i, (i + r) % n) for i in range(len(self.supports))]
        for i, k in pairs:
            sname, x, y, z = self.supports[i]
            kind, root, qadr, dadr, geoms = self.objects[k]
            if any(p[0] == kind for p in placed):
                continue
            q = d.qpos[qadr + 3:qadr + 7].copy()
            d.qpos[qadr + 3:qadr + 7] = (TILT * Rotation.from_quat(q, scalar_first=True)).as_quat(scalar_first=True)
            d.qvel[dadr:dadr + 6] = 0
            mujoco.mj_kinematics(m, d)
            low, cx, cy = self.box(geoms)
            obj_h = self.top - low
            head = overhead_head(m, d, x, y, z, height + obj_h + RELEASE_MARGIN)    # a ceiling / wall head over the release
            h_eff = release_height(height, None if head is None else head[1] - z, obj_h)
            if h_eff is None:                             # under 0.1 m of headroom, or the object does not fit under the head
                d.qpos[qadr + 3:qadr + 7] = q
                mujoco.mj_kinematics(m, d)
                self.attempts[(sname, height)] += 1
                self.skipped += 1
                self.skips[(sname, height, "no headroom under the ceiling or a wall head")] += 1
                self.last_skipped.append((sname, kind))
                continue
            if h_eff < height:
                self.clamped[(sname, height)] += 1
                self.last_clamped[(sname, kind)] = h_eff
            d.qpos[qadr:qadr + 3] += (x - cx, y - cy, z + h_eff - low)
            placed.append((kind, root, geoms, sname, x, y, z, dadr, qadr, h_eff))
        # a thing released inside another thing would be thrown out by the contact: such drops are not made
        # (everything is woken first: the engine does not look for contacts between two sleeping things)
        self._wake()
        inside, why = set(), {}
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist < -0.002:
                r1, r2 = int(m.body_rootid[m.geom_bodyid[c.geom1]]), int(m.body_rootid[m.geom_bodyid[c.geom2]])
                inside |= {r1, r2}
                for a_, b_ in ((r1, r2), (r2, r1)):
                    if c.dist < why.get(a_, (0.0,))[0]:
                        why[a_] = (float(c.dist), b_, float(c.pos[2]))
        roots = {p[1] for p in placed}
        for p in placed:
            self.attempts[(p[3], height)] += 1
        for p in [p for p in placed if p[1] in inside]:
            d.qpos[p[8]:p[8] + 7] = self.qpos0[p[8]:p[8] + 7]
            placed.remove(p)
            self.skipped += 1
            self.last_skipped.append((p[3], p[0]))
            w = why.get(p[1], (0.0, -1, 0.0))
            self.skips[(p[3], height, skip_reason(m, w[1], roots - {p[1]}, self.free_roots, w[2], p[6]))] += 1
        if not placed:
            return 0, []
        mujoco.mj_forward(m, d)
        from roboaide.physics.monitor import com_velocity
        bodies, dofs = np.array([p[1] for p in placed]), np.array([p[7] for p in placed])
        failed, top, fastest = "", 0.0, ""
        host = {}                                       # host load when a step was slow (drops_triage.classify_slow_step)
        # where each object's centre of mass crosses the level of its support: straight down (through it) or off to the side (past it)
        surface, start = np.array([p[6] for p in placed]), d.xipos[bodies, :2].copy()
        tracker = None
        if RULES != "old":                              # through vs left_support
            sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p[3]) for p in placed]
            tracker = ThroughTracker(m, d, [(p[2], max(sb, 0), p[6]) for p, sb in zip(placed, sids)], self.body_geoms)
        sideways = np.full(len(placed), np.inf)
        traj = [d.xipos[bodies].copy()]                 # centres every TRAJ_EVERY steps (exit_verdict)
        steps = int((math.sqrt(2 * height / 9.81) + AFTER_LANDING) / m.opt.timestep)
        new = RULES != "old"
        cap = int((math.sqrt(2 * height / 9.81) + REST_WAIT_S) / m.opt.timestep) if new else steps
        recent = collections.deque(maxlen=max(1, int(round(REST_SPAN_S / m.opt.timestep))))
        recent_w = collections.deque(maxlen=recent.maxlen)            # angular speeds (rad/s) of the dropped objects
        E, eprev, over, keprev, eprev_edges = self.energy, None, {}, None, np.zeros((0, 2), int)
        win = max(1, int(round(ISLAND_WINDOW_S / m.opt.timestep)))
        hist_e, hist_k = collections.deque(maxlen=win), collections.deque(maxlen=win)
        late = np.zeros(len(placed))                    # each object's largest speed in the last 0.1 s
        m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
        mujoco.mj_energyVel(m, d)
        ke, jump, step_jump, who = float(d.energy[1]), 0.0, 0.0, ""
        vprev = np.zeros(len(placed))
        step = -1
        while step + 1 < cap:
            step += 1
            clock = time.perf_counter()
            qv = d.qvel.copy() if new else None
            qp = d.qpos.copy() if new else None
            try:
                self.b.step()
            except Exception as e:
                failed = f"{type(e).__name__}: {e}"[:160]
                break
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qacc).all():
                failed = "not finite"
                break
            step_jump, ke = float(d.energy[1]) - ke, float(d.energy[1])
            if time.perf_counter() - clock > SLOW_STEP_S or d.ncon > MAX_CONTACTS:
                k = int(np.abs(d.qvel).argmax())
                failed = (f"a step took {time.perf_counter() - clock:.1f} s with {d.ncon} contacts; fastest: "
                          f"{tree_label(m, m.dof_bodyid[k])} at {abs(d.qvel[k]):.0f}")
                host = dict(host_load_1m=round(os.getloadavg()[0], 1), host_cores=os.cpu_count())
                break
            if new:                                     # energy: KE + PE at the start of this step vs the last
                ke_, pe_ = E.parts(d, qv, qp)
                e = ke_ + pe_
                ed = E.edges(d) if ENERGY_RULE in ("island", "island_peak") else None
                if eprev is not None:
                    gain = e - eprev
                    if ENERGY_RULE in ("island", "island_peak"):
                        both = np.concatenate((eprev_edges, ed))
                        hits = (E.island_peaks(gain, keprev, both, e, hist_e, hist_k) if ENERGY_RULE == "island_peak"
                                else E.island_gains(gain, keprev, both))
                        for cul, ig, lim, ik, mem in hits:
                            if cul not in over or ig / lim > over[cul][0] / over[cul][2]:
                                over[cul] = (ig, step - 1, lim, ik, [E.names[t] for t in mem[np.argsort(-gain[mem])][:10]], len(mem),
                                             float(gain[cul]))
                    else:
                        for t in np.nonzero(E.check & (gain > E.limit))[0]:
                            if int(t) not in over or gain[t] > over[int(t)][0]:
                                over[int(t)] = (float(gain[t]), step - 1)
                if eprev is not None:
                    hist_e.append(eprev)
                    hist_k.append(keprev)
                eprev, keprev, eprev_edges = e, ke_, (ed if ed is not None else eprev_edges)
            if tracker is not None:
                tracker.update(d, bodies)
            if new and step % TRAJ_EVERY == 0:
                traj.append(d.xipos[bodies].copy())
            under = (d.xipos[bodies, 2] < surface - 0.003) & np.isinf(sideways)
            sideways[under] = np.linalg.norm(d.xipos[bodies[under], :2] - start[under], axis=1)
            v = np.abs(com_velocity(m, d, bodies, dofs)).max(axis=1)
            if step_jump > jump:
                jump = step_jump
                k = int(np.argmax(v - vprev))
                who = f"{placed[k][0]} on {placed[k][3]} ({vprev[k]:.1f} -> {v[k]:.1f} m/s)"
            vprev = v
            if not new and step >= steps - int(0.1 / m.opt.timestep):
                late = np.maximum(late, v)
            if v.max() > top:
                top, fastest = float(v.max()), placed[int(v.argmax())][0] + " on " + placed[int(v.argmax())][3]
            if new:
                recent.append(v)
                recent_w.append(np.array([float(np.linalg.norm(d.qvel[k_ + 3:k_ + 6])) for k_ in dofs]))
                if (step + 1 >= steps and len(recent) == recent.maxlen and float(np.max(recent)) <= REST_SPEED
                        and float(np.max(recent_w)) <= REST_ANG):
                    break                               # everything dropped is at rest: judge now
        late_w = np.zeros(len(placed))
        if new and recent:
            late = np.max(np.array(recent), axis=0)
            late_w = np.max(np.array(recent_w), axis=0)
        found = []
        self.broken = bool(failed)
        if failed or top > 30.0:
            val = (dict(value=round(top, 1), unit="m/s") if not failed else
                   dict(value=float(failed.split("took ")[1].split(" s")[0]), unit="s") if "took " in failed else dict(value=None, unit=None))
            found.append(dict(kind="numerical", what=failed or f"{top:.0f} m/s: {fastest}", height=height, objects=[p[0] for p in placed],
                              **(val if new else {}), **host))
        elif not new and jump > ENERGY_JUMP_J:
            found.append(dict(kind="numerical", what=f"kinetic energy rose {jump:.1f} J in one step; fastest gain: {who}", height=height, objects=[p[0] for p in placed]))
        if new and not failed and ENERGY_RULE in ("island", "island_peak"):
            worst = sorted(over.items(), key=lambda kv: -kv[1][0] / kv[1][2])
            for t, (g_, st, lim, ik, mem, nmem, cg) in worst[:10]:
                found.append(dict(kind="energy", severity="severe", rule=ENERGY_RULE, body=E.names[t], mass_kg=round(float(E.mass[t]), 3),
                                  value=round(g_, 3), unit="J", limit_J=round(lim, 3), island_ke_J=round(ik, 3), culprit_gain_J=round(cg, 3),
                                  members=mem, n_members=nmem, t_s=round(st * m.opt.timestep, 3), height=height, islands_over=len(over),
                                  objects=[p[0] for p in placed]))
        elif new and not failed:
            worst = sorted(over.items(), key=lambda kv: -kv[1][0] / E.limit[kv[0]])
            for t, (g_, st) in worst[:10]:
                found.append(dict(kind="energy", severity="severe", rule="body", body=E.names[t], mass_kg=round(float(E.mass[t]), 3),
                                  limit_J=round(float(E.limit[t]), 3), value=round(g_, 3), unit="J", t_s=round(st * m.opt.timestep, 3),
                                  height=height, bodies_over=len(over), objects=[p[0] for p in placed]))
        warned = {mujoco.mjtWarning(w).name: int(d.warning[w].number - warn0[w]) for w in range(len(warn0)) if d.warning[w].number > warn0[w]}
        if warned:
            found.append(dict(kind="warning", what=warned, objects=[p[0] for p in placed]))
        if not failed:
            mujoco.mj_kinematics(m, d)
            speed = np.abs(com_velocity(m, d, bodies, dofs)).max(axis=1)
            vel6 = np.zeros(6)

            def at_rest(g):
                """The body of geom g moves slower than the dropped objects' rest speed (0.05 m/s, linear, at its centre of mass;
                d.cvel of the last step). A body without degrees of freedom is at rest."""
                b = int(m.geom_bodyid[g])
                if int(m.body_dofnum[b]) == 0 and int(m.body_treeid[b]) < 0:
                    return True
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, vel6, 0)
                return float(np.abs(vel6[3:]).max()) <= 0.05
            if new:
                traj.append(d.xipos[bodies].copy())
            for k, (kind, root, geoms, sname, x, y, z, *_) in enumerate(placed):
                if new:                                 # floors and room exits first: wherever it was dropped
                    ev = exit_verdict(m, d, self.floors, root, traj[0][k], [t_[k] for t_ in traj])
                    if ev is not None and ev["kind"] != "dropped_outside_room":
                        found.append(dict(ev, object=kind, support=sname, at=[round(x, 2), round(y, 2), round(z, 3)], height=height,
                                          end=[round(float(v_), 3) for v_ in d.xipos[root]],
                                          **({"value": ev["under_mm"], "unit": "mm"} if "under_mm" in ev else {})))
                        continue
                    if ev is not None:
                        found.append(dict(ev, object=kind, support=sname, at=[round(x, 2), round(y, 2), round(z, 3)], height=height,
                                          end=[round(float(v_), 3) for v_ in d.xipos[root]]))
                low, cx, cy = self.box(geoms)
                mid = (low + self.top) / 2
                # through: its centre went below the surface within 2 cm of where it was released, all of it is below now, and that
                # piece of furniture is right above it
                if new and self.top < z + 0.001:        # all of it is below the support's top
                    gdn = np.zeros(1, np.int32)
                    dn = mujoco.mj_ray(m, d, np.array([cx, cy, mid]), np.array([0.0, 0.0, -1.0]), None, 1, root, gdn)
                    on_it = 0 <= dn < (mid - low) + 0.005 and gdn[0] >= 0 and m.body(m.geom_bodyid[gdn[0]]).name == sname
                    if not on_it:                       # resting on the support's own lower panel is neither
                        verdict, why = tracker.verdict(k, d.xipos[root, :2], d, d.xipos[root])
                        # the old rule on the same trajectory (calibration): centre below the surface within 2 cm of the release,
                        # all of it below, the support right above it
                        gup = np.zeros(1, np.int32)
                        up_ = mujoco.mj_ray(m, d, np.array([cx, cy, mid]), np.array([0.0, 0.0, 1.0]), None, 1, root, gup)
                        old_thr = bool(sideways[k] < 0.02 and 0 <= up_ < 0.3 and gup[0] >= 0 and m.body(m.geom_bodyid[gup[0]]).name == sname)
                        land = m.body(m.body_rootid[m.geom_bodyid[gdn[0]]]).name if gdn[0] >= 0 else ""
                        if verdict == "through":
                            found.append(dict(kind="through", object=kind, support=sname, at=[round(x, 2), round(y, 2), round(z, 3)], height=height,
                                              ends_mm=round((mid - z) * 1000, 1), value=round((mid - z) * 1000, 1), unit="mm", why=why,
                                              trace=tracker.trace[k], old_rule_through=old_thr))
                        else:
                            found.append(dict(kind=verdict, severity="info", object=kind, support=sname, landed_on=land, old_rule_through=old_thr,
                                              at=[round(x, 2), round(y, 2), round(z, 3)], end=[round(float(v_), 3) for v_ in d.xipos[root]],
                                              height=height, ends_mm=round((mid - z) * 1000, 1), why=why))
                        continue
                elif not new and sideways[k] < 0.02 and self.top < z + 0.001:          # all of it is below the surface
                    gid = np.zeros(1, np.int32)
                    up = mujoco.mj_ray(m, d, np.array([cx, cy, mid]), np.array([0.0, 0.0, 1.0]), None, 1, root, gid)
                    above = 0 <= up < 0.3 and gid[0] >= 0 and m.body(m.geom_bodyid[gid[0]]).name == sname
                    # resting ON that support (a lower panel between raised rails, a recessed lid): a ray down from its middle meets the
                    # same support right under it. The drop spot's height may come from the rails (S05: a book on the aquarium lid's
                    # panel, 8 mm below its rails, read as "through" 6 mm low)
                    gdn = np.zeros(1, np.int32)
                    dn = mujoco.mj_ray(m, d, np.array([cx, cy, mid]), np.array([0.0, 0.0, -1.0]), None, 1, root, gdn)
                    on_it = 0 <= dn < (mid - low) + 0.005 and gdn[0] >= 0 and m.body(m.geom_bodyid[gdn[0]]).name == sname
                    if above and not on_it:
                        found.append(dict(kind="through", object=kind, support=sname, at=[round(x, 2), round(y, 2), round(z, 3)], height=height, ends_mm=round((mid - z) * 1000, 1),
                                          **(dict(value=round((mid - z) * 1000, 1), unit="mm") if new else {})))
                        continue
                if new:                                 # at rest: sunk or nothing; not at rest: not_settled
                    w_end = float(np.linalg.norm(d.qvel[placed[k][7] + 3:placed[k][7] + 6]))
                    f_ = rest_finding(m, d, kind, sname, geoms, height, max(float(speed[k]), float(late[k])), max(w_end, float(late_w[k])),
                                      settle_s=round((step + 1) * m.opt.timestep - math.sqrt(2 * height / 9.81), 2))
                    if f_ is not None:
                        if f_["kind"] == "not_settled":
                            self.unsettled += 1
                        found.append(f_)
                    continue
                # sunk in: at rest with a real overlap of more than 3 mm with anything. At rest means slow through the last 0.1 s:
                # a thing is also slow for an instant at the deepest point of its impact, and that is not rest
                if max(speed[k], late[k]) > 0.05:
                    if new:
                        self.unsettled += 1             # still moving 3 s after landing: not judged
                    continue
                deep, other = 0.0, ""
                mine = set(geoms)
                screen = (SUNK_MINOR_MM if new else OLD_SUNK_MM) / 1000.0
                for i in range(d.ncon):
                    c = d.contact[i]
                    if c.dist < -screen and ((c.geom1 in mine) != (c.geom2 in mine)):
                        if not at_rest(int(c.geom2 if c.geom1 in mine else c.geom1)):
                            continue                    # the neighbour is still moving: a pair is judged only when both are at rest
                        real = float(mujoco.mj_geomDistance(m, d, int(c.geom1), int(c.geom2), 0.0, None))
                        if real < deep:
                            deep, other = real, m.body(m.body_rootid[m.geom_bodyid[c.geom2 if c.geom1 in mine else c.geom1]]).name
                if new:
                    sev = sunk_severity(-deep * 1000, height)
                    if sev:
                        found.append(dict(kind="sunk", severity=sev, object=kind, support=sname, into=other, height=height,
                                          depth_mm=round(-deep * 1000, 2), value=round(-deep * 1000, 2), unit="mm",
                                          settle_s=round((step + 1) * m.opt.timestep - math.sqrt(2 * height / 9.81), 2)))
                elif deep < -0.003:
                    found.append(dict(kind="sunk", object=kind, support=sname, into=other, height=height, depth_mm=round(-deep * 1000, 1)))
        lowered = {p[0]: p[9] for p in placed if p[9] < height}       # the clamped release height goes with the case
        for f_ in found:
            if f_.get("object") in lowered:
                f_["release_m"] = lowered[f_["object"]]
        return len(placed), found


def support_keys(supports):
    """[(support name, point)] for a room's supports: point = 0 for the first point find_supports gives a body at a height, 1 for the
    next, ... (a support is named by body and point, never by its index: the index moves when other geometry changes the ray grid)."""
    seen, out = collections.Counter(), []
    for s in supports:
        out.append((s[0], seen[s[0]]))
        seen[s[0]] += 1
    return out


def case_batches(objects, supports, cases, max_batch=None):
    """An explicit case list (a drop-test budget, made by a development tool not in this repository) as batches a Room releases together.
    objects: the room's object kinds; supports: its [(name, point)] (support_keys); cases: [{object, support, point, height, ...}].
    A batch is one height, at most one case per support and per object (as a round). Cases keep their list order (first fit).
    max_batch: at most this many cases in a batch (fast gate: a stratum split into enough batches to fill the lanes;
    the same cases, each in exactly one batch, whatever the cap).
    Returns (batches [(height, [(support index, object index)], [case index])], unresolved [(case index, why)])."""
    obj = {o: k for k, o in enumerate(objects)}
    sup = {s: i for i, s in enumerate(supports)}
    cap = int(max_batch) if max_batch else None
    batches, open_, unresolved = [], {}, []
    for c, case in enumerate(cases):
        k = obj.get(case["object"])
        i = sup.get((case["support"], int(case.get("point", 0))))
        if k is None or i is None:
            unresolved.append((c, "object not in this room" if k is None else "support not in this room"))
            continue
        h = float(case["height"])
        for b in open_.setdefault(h, []):
            height, pairs, ids = batches[b]
            if (cap is None or len(pairs) < cap) and all(p[0] != i and p[1] != k for p in pairs):
                pairs.append((i, k))
                ids.append(c)
                break
        else:
            open_[h].append(len(batches))
            batches.append((h, [(i, k)], [c]))
    return batches, unresolved


def plan_batches(cases, max_batch=None):
    """The number of batches of a case list, from the list alone (no room built): case_batches over the objects and (support, point)
    keys the cases name (the batching depends only on which cases share an object or a support, so a built room gives the same
    count when every case resolves). stress --lanes auto sizes the lanes with it."""
    objs = sorted({c["object"] for c in cases})
    sups = sorted({(c["support"], int(c.get("point", 0))) for c in cases})
    return len(case_batches(objs, sups, cases, max_batch)[0])


def room_cases(room, rname, sample):
    """The batches of an explicit case list (sample["cases"][rname]) for a built Room, cached on it (sample["max_batch"]: the cap)."""
    if getattr(room, "batches", None) is None:
        cases = ((sample or {}).get("cases") or {}).get(rname) or []
        room.case_list = cases
        room.batches, room.unresolved = case_batches([o[0] for o in room.objects], support_keys(room.supports), cases,
                                                     max_batch=(sample or {}).get("max_batch"))
    return room.batches


def run_batch(room, b):
    """Batch b of the room's case list: (cases made, findings), each finding marked with its batch and the batch's cases."""
    h, pairs, ids = room.batches[b]
    k, f = room.round(b, h, pairs=pairs)
    tags = [[c, room.case_list[c]["object"], room.case_list[c]["support"], int(room.case_list[c].get("point", 0))] for c in ids]
    skipped = set(room.last_skipped)
    off = [c for c, (i, o) in zip(ids, pairs) if (room.supports[i][0], room.objects[o][0]) in skipped]
    low = [[c, room.last_clamped[(room.supports[i][0], room.objects[o][0])]] for c, (i, o) in zip(ids, pairs)
           if (room.supports[i][0], room.objects[o][0]) in room.last_clamped]          # [case, release height]
    run = dict(part="drops", kind="cases_run", severity="info", batch=b, height=h, made=[c for c in ids if c not in off], skipped=off,
               lowered=low)
    return k, [dict(x, batch=b, batch_cases=tags) for x in f] + [run]


def sample_rounds(room, rounds, spec):
    """--sample: of the rounds r < rounds, those holding a changed object (spec["objects"]:
    object names; round r drops object (i + r) % n over support i), those of past findings (spec["findings"]: {room: [rounds]} or
    [rounds]), plus spec["pct"] % of the rest at random (spec["seed"]). A changed support is in every round: any sampled round
    covers it. Returns (kept rounds, {round: why})."""
    import random as _random
    if not spec:
        return list(range(rounds)), {}
    n, ns = len(room.objects), len(room.supports)
    names = {o[0]: k for k, o in enumerate(room.objects)}
    why = {}
    for name in spec.get("objects") or ():
        k = names.get(name)
        if k is None:
            continue
        for i in range(ns):
            r = (k - i) % n
            if r < rounds:
                why.setdefault(r, "changed object " + name)
    past = spec.get("findings") or ()
    if isinstance(past, dict):
        past = past.get(ROOM, ())
    for r in past:
        if int(r) < rounds:
            why.setdefault(int(r), "past finding")
    rest = [r for r in range(rounds) if r not in why]
    rng = _random.Random(spec.get("seed", 0))
    for r in rng.sample(rest, int(round(len(rest) * float(spec.get("pct", 0.0)) / 100.0))):
        why[r] = "random sample"
    return sorted(why), why


def work_rooms(args):
    """Per-room drops: (worker, workers, rooms, heights, shared, sample, done). Each room is built alone (its own
    adapter, its own supports and objects; about 5x cheaper per step than the whole home). Worker k starts on room k % len(rooms) and
    builds it; the first worker with a built room fills that room's queue (longest first is not known per room: round order); a
    worker whose room is empty moves to the room with the most rounds left per worker on it, if more than STEAL_MIN rounds are left
    there (a build costs about as much as a few rounds). Every round starts from the room's snapshot. Checkpoint rooms_worker_NN.json:
    the log with the room of each round, so a stopped run resumes (done = {(room, round)} to skip)."""
    import gc
    import queue as _q
    worker, workers, rooms, heights, shared, sample, done = args
    global ROOM, STATE, HEIGHTS
    if heights:
        HEIGHTS = tuple(heights)
    t0 = time.time()
    ck = CHECKPOINTS or out_dir()
    os.makedirs(ck, exist_ok=True)
    cur, room, log, found, cases, builds, seq = None, None, [], [], 0, [], 0
    attempts, skips, unsettled, info = collections.Counter(), collections.Counter(), 0, {}

    def build(rname):
        nonlocal room, cur, unsettled
        if room is not None:
            attempts.update({(cur,) + k: v for k, v in room.attempts.items()})
            skips.update({(cur,) + k: v for k, v in room.skips.items()})
            unsettled += room.unsettled
            room = None
            gc.collect()
        global ROOM, STATE
        ROOM, STATE, cur = rname, None, rname
        b0 = time.time()
        room = Room(rname)
        builds.append(dict(room=rname, start=round(b0 - t0, 1), seconds=round(time.time() - b0, 1)))
        with shared["lock"]:
            f = shared["filled"]
            if rname not in f:
                n = len(room.objects)
                if (sample or {}).get("cases") is not None:           # an explicit case list: the queue holds its batches
                    keep, why = list(range(len(room_cases(room, rname, sample)))), {}
                else:
                    keep, why = sample_rounds(room, n, sample)
                todo = [r for r in keep if (rname, r) not in (done or set())]
                for r in todo:
                    shared["q_" + rname].put(r)
                f[rname] = len(todo)
                shared["left"][rname] = len(todo)
                info[rname] = dict(objects=n, supports=len(room.supports), rounds=n, kept=len(keep), sampled=bool(sample),
                                   why=dict(collections.Counter(why.values())) if why else None)
                if (sample or {}).get("cases") is not None:
                    info[rname].update(cases=len(room.case_list), batches=len(room.batches), unresolved=room.unresolved)
            else:
                info.setdefault(rname, dict(objects=len(room.objects), supports=len(room.supports)))

    def pick():
        """The room to go to next: most rounds left per worker on it (filled rooms), else an unfilled room."""
        with shared["lock"]:
            on = shared["on"]
            best, score = None, 0.0
            for rn in rooms:
                if rn not in shared["filled"]:
                    return rn
                left = shared["left"].get(rn, 0)
                if left > STEAL_MIN:
                    sc = left / (1 + on.get(rn, 0))
                    if sc > score:
                        best, score = rn, sc
            return best

    target = rooms[worker % len(rooms)]
    while target is not None:
        with shared["lock"]:
            shared["on"][target] = shared["on"].get(target, 0) + 1
        build(target)
        while True:
            try:
                r = shared["q_" + cur].get_nowait()
            except _q.Empty:
                break
            with shared["lock"]:
                shared["left"][cur] = shared["left"].get(cur, 1) - 1
            s0 = time.time()
            k_r, f_r = 0, []
            if (sample or {}).get("cases") is not None:                # batch r of the room's case list, at its own height
                room_cases(room, cur, sample)
                k_r, f = run_batch(room, r)
                f_r = [dict(x, room=cur, round=r, worker=worker, workers=workers, seq=seq, queue=True) for x in f]
            for h in (HEIGHTS if (sample or {}).get("cases") is None else ()):
                k, f = room.round(r, h)
                k_r += k
                f_r += [dict(x, room=cur, round=r, worker=worker, workers=workers, seq=seq, queue=True) for x in f]
            cases += k_r
            found += f_r
            log.append(dict(seq=seq, room=cur, round=r, start=round(s0 - t0, 2), end=round(time.time() - t0, 2),
                            seconds=round(time.time() - s0, 2), cases=k_r, findings=len(f_r)))
            seq += 1
            tmp = os.path.join(ck, f".rooms_worker_{worker:02d}.tmp")
            json.dump(dict(worker=worker, workers=workers, per_room=True, rooms=list(rooms), builds=builds, log=log,
                           done=[[x["room"], x["round"]] for x in log], cases=cases, found=found, heights=list(HEIGHTS), rules=RULES,
                           reset=room.reset), open(tmp, "w"))
            os.replace(tmp, os.path.join(ck, f"rooms_worker_{worker:02d}.json"))
        with shared["lock"]:
            shared["on"][cur] = shared["on"].get(cur, 1) - 1
        target = pick()
    if room is not None:
        attempts.update({(cur,) + k: v for k, v in room.attempts.items()})
        skips.update({(cur,) + k: v for k, v in room.skips.items()})
        unsettled += room.unsettled
    busy = sum(x["seconds"] for x in log)
    return dict(lane=worker, seconds=round(time.time() - t0), cases=cases, found=found, skipped=sum(skips.values()), supports=[],
                objects=[], drawers=0, log=log, builds=builds, rooms_info=info, build_s=round(sum(b["seconds"] for b in builds), 1),
                busy_s=round(busy, 1), end_s=round(time.time() - t0, 1),
                attempts=[[f"{rn}:{s_}", h, n] for (rn, s_, h), n in sorted(attempts.items())],
                skips=[[f"{rn}:{s_}", h, w, n] for (rn, s_, h, w), n in sorted(skips.items())], unsettled=unsettled)


STEAL_MIN = 3


def skip_table(room):
    """Placements tried and not made, per support x height (with the reason), and objects not at rest 3 s after landing (new rules)."""
    return dict(attempts=[[s, h, n] for (s, h), n in sorted(room.attempts.items())],
                skips=[[s, h, why, n] for (s, h, why), n in sorted(room.skips.items())], unsettled=room.unsettled,
                clamped=[[s, h, n] for (s, h), n in sorted(room.clamped.items())])


def out_dir(room=None):
    room = room or ROOM
    return OUT if room == "s01" else os.path.join(OUT, room)


def work(args):
    """args (lane, lanes, rounds[, room, state[, only]]): build the room once and run, in this one room, the rounds r < (rounds or
    the number of objects) with r % lanes == lane, in increasing order; only (a list of round indices) runs exactly those, in that
    order, instead (a replay). Every finding records its round, lane and lanes, and the lane file the rounds it ran, so that a
    finding can be replayed with the same rounds before it in the same room (stress.py --replay) or alone in a fresh room (--fresh)."""
    lane, lanes, rounds = args[:3]
    global ROOM, STATE
    if len(args) > 3:
        ROOM, STATE = args[3], args[4]
    only = args[5] if len(args) > 5 else None
    keep = args[6] if len(args) > 6 else None       # resume (stress.py --only / --resume): the rounds this run may do (None: all)
    skip = args[7] if len(args) > 7 else None       # ... and the rounds already done (a stopped run's checkpoints)
    respread = args[8] if len(args) > 8 else False  # True: the remaining rounds spread anew over the lanes (another lane count)
    t0 = time.time()
    ck = CHECKPOINTS or out_dir()  # a driver points this at <out>/checkpoints, so a stopped run keeps its rounds
    os.makedirs(ck, exist_ok=True)
    room = Room()
    n = len(room.objects)
    if only is not None:
        todo = list(only)
    elif keep is not None or skip:
        left = [r for r in range(rounds or n) if (keep is None or r in keep) and not (skip and r in skip)]
        todo = [r for i, r in enumerate(left) if i % lanes == lane] if respread else [r for r in left if r % lanes == lane]
    else:
        todo = [r for r in range(rounds or n) if r % lanes == lane]
    cases, found = 0, []
    for r in todo:
        for h in HEIGHTS:
            k, f = room.round(r, h)
            cases += k
            found += [dict(x, round=r, lane=lane, lanes=lanes) for x in f]
        tmp = os.path.join(ck, f".room_lane_{lane:02d}.tmp")
        json.dump(dict(lane=lane, lanes=lanes, rounds=todo, done=todo.index(r) + 1, of=len(todo), done_rounds=todo[:todo.index(r) + 1],
                       cases=cases, found=found, heights=list(HEIGHTS), rules=RULES, **skip_table(room)), open(tmp, "w"))
        os.replace(tmp, os.path.join(ck, f"room_lane_{lane:02d}.json" if only is None else f"room_replay_{todo[-1]:03d}_{len(todo)}.json"))
        if lane == 0:
            print(f"   lane 0: round {todo.index(r) + 1} of {len(todo)}, {time.time() - t0:.0f} s, {len(found)} findings", flush=True)
    return dict(lane=lane, seconds=round(time.time() - t0), cases=cases, found=found, skipped=room.skipped, supports=room.supports, objects=[o[0] for o in room.objects], drawers=room.drawers,
                **skip_table(room))


def work_queue(args):
    """Pull-queue worker (parallel work must be balanced across workers): (worker, workers, rounds, room, state, shared,
    keep, skip, times). Builds the room once, then pulls the next round from the shared queue until it is empty. The first worker
    with a built room fills the queue: every round r < (rounds or objects), within keep, not in skip, longest first by times (seconds
    per round from earlier checkpoints; unknown rounds get the median). Every assignment is logged (worker, seq, round, start, end) in
    this worker's checkpoint room_worker_NN.json, so stress.py --replay-log can rebuild a round's exact context (the rounds before it
    on the same worker, in the same order)."""
    import queue as _q
    worker, workers, rounds = args[:3]
    global ROOM, STATE
    ROOM, STATE = args[3], args[4]
    shared, keep, skip, times = args[5], args[6], args[7], args[8] or {}
    sample = args[9] if len(args) > 9 else None
    t0 = time.time()
    ck = CHECKPOINTS or out_dir()
    os.makedirs(ck, exist_ok=True)
    if shared["filled"].is_set() and shared["q"].empty():       # nothing left to pull: do not build a room for nothing
        return dict(lane=worker, seconds=0, cases=0, found=[], skipped=[], supports=[], objects=[], drawers=0, log=[], build_s=0.0,
                    busy_s=0.0, end_s=0.0, attempts=[], skips=[], unsettled=0)
    room = Room()
    n = len(room.objects)
    built = time.time()
    with shared["lock"]:
        if not shared["filled"].is_set():
            if (sample or {}).get("cases") is not None:                 # an explicit case list: the queue holds its batches
                pool_ = range(len(room_cases(room, ROOM, sample)))
            else:
                pool_ = sample_rounds(room, rounds or n, sample)[0] if sample else range(rounds or n)
            left = [r for r in pool_ if (keep is None or r in keep) and not (skip and r in skip)]
            known = sorted(times.values())
            med = known[len(known) // 2] if known else 0.0
            for r in sorted(left, key=lambda r: (-times.get(str(r), times.get(r, med)), r)):
                shared["q"].put(r)
            shared["filled"].set()
    shared["filled"].wait()
    cases, found, log, seq = 0, [], [], 0
    while True:
        try:
            r = shared["q"].get_nowait()
        except _q.Empty:
            break
        s0 = time.time()
        k_r, f_r = 0, []
        if (sample or {}).get("cases") is not None:                    # batch r of the case list, at its own height
            room_cases(room, ROOM, sample)
            k_r, f = run_batch(room, r)
            f_r = [dict(x, round=r, worker=worker, workers=workers, seq=seq, queue=True) for x in f]
        for h in (HEIGHTS if (sample or {}).get("cases") is None else ()):
            k, f = room.round(r, h)
            k_r += k
            f_r += [dict(x, round=r, worker=worker, workers=workers, seq=seq, queue=True) for x in f]
        cases += k_r
        found += f_r
        log.append(dict(seq=seq, round=r, start=round(s0 - t0, 2), end=round(time.time() - t0, 2), seconds=round(time.time() - s0, 2),
                        cases=k_r, findings=len(f_r)))
        seq += 1
        tmp = os.path.join(ck, f".room_worker_{worker:02d}.tmp")
        json.dump(dict(worker=worker, workers=workers, queue=True, build_s=round(built - t0, 1), log=log, done_rounds=[x["round"] for x in log],
                       cases=cases, found=found, heights=list(HEIGHTS), rules=RULES, **skip_table(room)), open(tmp, "w"))
        os.replace(tmp, os.path.join(ck, f"room_worker_{worker:02d}.json"))
    busy = sum(x["seconds"] for x in log)
    return dict(lane=worker, seconds=round(time.time() - t0), cases=cases, found=found, skipped=room.skipped, supports=room.supports,
                objects=[o[0] for o in room.objects], drawers=room.drawers, log=log, build_s=round(built - t0, 1), busy_s=round(busy, 1),
                end_s=round(time.time() - t0, 1), **skip_table(room))


def main():
    global HEIGHTS, ROOM, STATE, RULES, ROUND_RESET, CHECKPOINTS
    argv = sys.argv[1:]
    if "--room" in argv:
        ROOM = argv[argv.index("--room") + 1]
    if "--state" in argv:
        STATE = argv[argv.index("--state") + 1]
    if "--heights" in argv:
        HEIGHTS = tuple(float(x) for x in argv[argv.index("--heights") + 1].split(","))      # the worker processes are forked after this
    if "--rules" in argv:
        RULES = argv[argv.index("--rules") + 1]
    if "--reset" in argv:
        ROUND_RESET = argv[argv.index("--reset") + 1]
    if "--checkpoints" in argv:
        CHECKPOINTS = argv[argv.index("--checkpoints") + 1]
    jobs = int(argv[argv.index("-j") + 1]) if "-j" in argv else 22
    rounds = int(argv[argv.index("--rounds") + 1]) if "--rounds" in argv else 0
    t0 = time.time()
    with ProcessPoolExecutor(jobs) as pool:
        parts = list(pool.map(work, [(k, jobs, rounds) for k in range(jobs)]))
    found = [f for p in parts for f in p["found"]]
    os.makedirs(out_dir(), exist_ok=True)
    json.dump(dict(supports=parts[0]["supports"], objects=parts[0]["objects"], drawers=parts[0]["drawers"], cases=sum(p["cases"] for p in parts), found=found),
              open(os.path.join(out_dir(), "room.json"), "w"), indent=0)
    print(f"== {len(parts[0]['objects'])} kinds of object on {len(parts[0]['supports'])} supports ({parts[0]['drawers']} drawers pulled open), "
          f"{sum(p['cases'] for p in parts)} drops in {time.time() - t0:.0f} s ({sum(p['skipped'] for p in parts)} not made, no room at that place): {len(found)} findings")
    listed = lambda f: f["kind"] in ("through", "sunk") and f.get("height", 0.0) > MUST_HOLD + 1e-9
    severe = [f for f in found if not listed(f)]
    for f in severe[:80]:
        print("SEVERE ", json.dumps(f, ensure_ascii=False)[:260])
    for f in [f for f in found if listed(f)][:80]:
        print("LISTED ", json.dumps(f, ensure_ascii=False)[:260])
    print(f"== {len(severe)} severe (up to {MUST_HOLD} m, or numerical), {len(found) - len(severe)} listed (above {MUST_HOLD} m)")
    sys.exit(1 if severe else 0)


if __name__ == "__main__":
    main()
