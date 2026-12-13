"""Layout lint: the drawers and doors of every room open all the way.

For each room (benchmark.<room>.adapter.build, default opening) and each joint whose role is a drawer or a door (SWEPT_ROLES) on a
fixed root, the moving part is swept over its whole range (SAMPLES positions; a slide on past its open end by a hand's clearance
HAND, the hand pulling in front of the drawer; a hinged door's handle stays inside the swept arc). No collision piece of it may
enter a piece of other furniture by more than DEPTH (mj_geomDistance, exact for the convex pieces). Furniture: a root body without
a free joint, placed as an asset (the room's look entries), whose parts weigh at least FURNITURE_KG, so a hand does not push it
aside; the room's world body and the static cells it is split into are not, nor are small things kept still in a drawer or on a
shelf. An under-bed drawer pulled 0.6 m into a bedside cabinet stopped at 8 % of its
travel in S05 although it ran its whole travel on the bench (FUNCAUDIT defects_stream LAYOUT). A finding is fixed in the room's
layout (move the blocking piece of furniture), not by shortening the travel. Loose objects are not checked: a hand moves them.
Their own openings are (OBJ_ROLES: a lid, a flap, a small door or drawer of a loose object): each swept against the furniture from
its settled pose, its containing articulated parent first opened to full travel (the drawer it lies in, carrying it, or the doors
of the cabinet it stands in), since it is opened in use, out of a closed container. A finding there is LAYOUT: the object cannot
open even with its container open (s04 denture case in the vanity drawer, FUNCAUDIT METHOD). An object stored inside a container
(carried by a drawer, or under a shelf or top of the furniture it rests on) is not a finding when its lid meets the container: a
task takes it out first, and its full range is the asset lint's sweep, out of the container.

    PYTHONPATH=. .venv/bin/python tests/system/test_room_swept.py [room ...]
"""
import importlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import numpy as np
import pytest

ROOMS = ("s01", "s02", "s03", "s04", "s05", "s06")
SWEPT_ROLES = ("drawer", "door", "cabinet_door")
OBJ_ROLES = ("lid_hold", "lid_fall", "lift_lid", "cover_snap", "light_flap", "cabinet_door", "door", "drawer")
HAND = 0.10                 # m: room for the hand at the handle beyond the open end
DEPTH = 0.001               # m
SAMPLES = 24
FURNITURE_KG = 5.0
FREE, MESH, BOX, CYL, CAPSULE, SPHERE = 0, 7, 6, 5, 3, 2


def _roles(b):
    """({body id: role} of the bodies whose own joint is a drawer or door, {body ids of placed assets}), from the assets' descriptions
    (the room's look entries name the asset and part of each body)."""
    import mujoco

    from roboaide.physics.asset import Asset
    m, metas, out, placed = b.model, {}, {}, set()
    look = getattr(b, "scene_look", None) or {}
    for e in look.get("assets", []):
        if "object" not in e or "part" not in e:
            continue
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, e["body"])
        if bid < 0:
            continue
        placed.add(bid)
        if e["object"] not in metas:
            try:
                metas[e["object"]] = Asset(e["object"]).meta
            except Exception:
                metas[e["object"]] = None
        meta = metas[e["object"]]
        j = ((meta or {}).get("bodies", {}).get(e["part"]) or {}).get("joint") or {}
        if j.get("role") in SWEPT_ROLES + OBJ_ROLES:
            out[bid] = j["role"]
    return out, placed


def _points(m, d, g):
    c, R = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
    t, s = int(m.geom_type[g]), m.geom_size[g]
    if t == MESH:
        a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
        return m.mesh_vert[a:a + n] @ R.T + c
    half = {BOX: s, CYL: np.array([s[0], s[0], s[1]]), CAPSULE: np.array([s[0], s[0], s[1] + s[0]]), SPHERE: np.full(3, s[0])}.get(t)
    if half is None:
        return None
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    return corners @ R.T + c


def _colliding(m, g):
    return m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0


def _free_root(m, r):
    return m.body_jntnum[r] > 0 and int(m.jnt_type[m.body_jntadr[r]]) == FREE


def lint_swept(room):
    """[(joint, role, other furniture body, depth m, fraction of the swept path)] of one room."""
    import mujoco
    A = importlib.import_module(f"benchmark.{room}.adapter")
    b = A.build()
    m, d = b.model, b.data
    settled = d.qpos.copy()             # the settled room (room_state), as built: the loose objects are swept from it
    d.qpos[:] = m.qpos0
    mujoco.mj_kinematics(m, d)
    roles, placed = _roles(b)
    root = m.body_rootid
    tree_mass = np.zeros(m.nbody)
    for k in range(1, m.nbody):
        tree_mass[root[k]] += m.body_mass[k]
    furn = [g for g in range(m.ngeom) if _colliding(m, g) and root[m.geom_bodyid[g]] != 0 and not _free_root(m, root[m.geom_bodyid[g]])
            and tree_mass[root[m.geom_bodyid[g]]] >= FURNITURE_KG and int(root[m.geom_bodyid[g]]) in placed]
    box = {}
    for g in furn:
        P = _points(m, d, g)
        if P is not None:
            box[g] = (P.min(0), P.max(0))
    bad = []
    for j in range(m.njnt):
        bid = int(m.jnt_bodyid[j])
        t = int(m.jnt_type[j])
        if bid not in roles or roles[bid] not in SWEPT_ROLES or t not in (2, 3) or not m.jnt_limited[j] or _free_root(m, root[bid]) \
                or root[bid] == 0:
            continue
        sub = {k for k in range(m.nbody) if _under(m, k, bid)}
        mov = [g for g in range(m.ngeom) if m.geom_bodyid[g] in sub and _colliding(m, g)]
        other = [g for g in box if root[m.geom_bodyid[g]] != root[bid]]
        lo, hi = m.jnt_range[j]
        q0 = m.qpos0[m.jnt_qposadr[j]]
        end = hi if abs(hi - q0) >= abs(lo - q0) else lo
        ext = HAND if t == 2 else 0.0
        stop = end + (ext if end >= q0 else -ext)
        worst = {}
        for f in np.linspace(0.0, 1.0, SAMPLES + 1)[1:]:
            d.qpos[:] = m.qpos0
            d.qpos[m.jnt_qposadr[j]] = q0 + f * (stop - q0)
            mujoco.mj_kinematics(m, d)
            for g in mov:
                P = _points(m, d, g)
                if P is None:
                    continue
                a0, a1 = P.min(0) - DEPTH, P.max(0) + DEPTH
                for o in other:
                    b0, b1 = box[o]
                    if np.any(a1 < b0) or np.any(b1 < a0):
                        continue
                    dep = -float(mujoco.mj_geomDistance(m, d, g, o, DEPTH, None))
                    if dep > DEPTH:
                        rn = m.body(int(root[m.geom_bodyid[o]])).name
                        if dep > worst.get(rn, (0.0, 0.0))[0]:
                            worst[rn] = (dep, float(f))
        bad += [(m.joint(j).name, roles[bid], rn, round(dp, 4), round(fr, 3)) for rn, (dp, fr) in sorted(worst.items())]
    d.qpos[:] = m.qpos0                 # every furniture joint back at its start before the loose objects
    bad += _objects(m, d, settled, roles, furn)
    d.qpos[:] = m.qpos0
    return bad


def _end(m, j, ext):
    lo, hi = m.jnt_range[j]
    q0 = m.qpos0[m.jnt_qposadr[j]]
    end = hi if abs(hi - q0) >= abs(lo - q0) else lo
    return q0, end + ((ext if end >= q0 else -ext) if int(m.jnt_type[j]) == 2 else 0.0)


def _objects(m, d, settled, roles, furn):
    """Findings for the openings of loose objects (OBJ_ROLES), each swept from the settled room with its container open."""
    import mujoco
    root = m.body_rootid
    d.qpos[:] = settled
    mujoco.mj_forward(m, d)
    rest = d.qpos.copy()
    fset = set(furn)
    swept_of = {}                       # furniture root -> its drawer/door joints
    for j in range(m.njnt):
        bid = int(m.jnt_bodyid[j])
        if roles.get(bid) in SWEPT_ROLES and int(m.jnt_type[j]) in (2, 3) and m.jnt_limited[j] and not _free_root(m, root[bid]) \
                and root[bid] != 0:
            swept_of.setdefault(int(root[bid]), []).append(j)
    support = {}                        # free root -> set of furniture bodies it rests on or in
    for c in d.contact[:d.ncon]:
        for a, o in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            ra, bo = int(root[m.geom_bodyid[a]]), int(m.geom_bodyid[o])
            if _free_root(m, ra) and o in fset:
                support.setdefault(ra, set()).add(bo)
    bad = []
    for j in range(m.njnt):
        bid = int(m.jnt_bodyid[j])
        r = int(root[bid])
        if roles.get(bid) not in OBJ_ROLES or int(m.jnt_type[j]) not in (2, 3) or not m.jnt_limited[j] or not _free_root(m, r):
            continue
        # the containing articulated parent: every drawer/door of the furniture the object rests on or in, opened to full travel;
        # a drawer carries the object (its free joint follows the drawer body it rests on)
        d.qpos[:] = rest
        mujoco.mj_kinematics(m, d)
        opened, carry = [], None
        for sb in support.get(r, ()):
            for fj in swept_of.get(int(root[sb]), ()):
                if fj not in opened:
                    opened.append(fj)
                if _under(m, sb, int(m.jnt_bodyid[fj])) and carry is None:
                    carry = sb
        a = m.jnt_qposadr[m.body_jntadr[r]]
        if carry is not None:
            p0, R0 = d.xpos[carry].copy(), d.xmat[carry].reshape(3, 3).copy()
            rel_p = R0.T @ (d.qpos[a:a + 3] - p0)
            q_obj = d.qpos[a + 3:a + 7].copy()
            Rq = np.zeros(9); mujoco.mju_quat2Mat(Rq, q_obj); rel_R = R0.T @ Rq.reshape(3, 3)
        for fj in opened:
            d.qpos[m.jnt_qposadr[fj]] = _end(m, fj, 0.0)[1]
        mujoco.mj_kinematics(m, d)
        if carry is not None:
            p1, R1 = d.xpos[carry], d.xmat[carry].reshape(3, 3)
            d.qpos[a:a + 3] = p1 + R1 @ rel_p
            qn = np.zeros(4); mujoco.mju_mat2Quat(qn, (R1 @ rel_R).ravel()); d.qpos[a + 3:a + 7] = qn
        base = d.qpos.copy()
        sub = {k for k in range(m.nbody) if _under(m, k, bid)}
        mov = [g for g in range(m.ngeom) if m.geom_bodyid[g] in sub and _colliding(m, g)]
        q0, stop = _end(m, j, HAND)
        q0 = base[m.jnt_qposadr[j]]
        worst, start = {}, {}
        for f in np.linspace(0.0, 1.0, SAMPLES + 1):
            d.qpos[:] = base
            d.qpos[m.jnt_qposadr[j]] = q0 + f * (stop - q0)
            mujoco.mj_kinematics(m, d)
            for g in mov:
                P = _points(m, d, g)
                if P is None:
                    continue
                a0, a1 = P.min(0) - DEPTH, P.max(0) + DEPTH
                c = 0.5 * (a0 + a1)
                for o in furn:
                    if np.linalg.norm(d.geom_xpos[o] - c) > m.geom_rbound[o] + 0.5 * np.linalg.norm(a1 - a0):
                        continue
                    dep = -float(mujoco.mj_geomDistance(m, d, g, o, DEPTH, None))
                    rn = m.body(int(root[m.geom_bodyid[o]])).name
                    if f == 0.0:
                        start[rn] = max(start.get(rn, 0.0), dep)
                    elif dep - start.get(rn, 0.0) > DEPTH and dep > worst.get(rn, (0.0, 0.0))[0]:
                        worst[rn] = (dep, float(f))
        if _stored(m, d, rest, r, carry, support.get(r, ())):
            continue                    # stored: swept up to first contact only, not a finding (the asset lint sweeps it alone)
        tag = roles[bid] + (" (container open)" if opened else "")
        bad += [(m.joint(j).name, tag, rn, round(dp, 4), round(fr, 3)) for rn, (dp, fr) in sorted(worst.items())]
    return bad


def _stored(m, d, rest, r, carry, sup):
    """Whether a loose object lies inside a container: in a drawer (carried by it) or under a part of the furniture it rests on
    (a shelf above, a cabinet top): straight up from its centre the first thing met belongs to that furniture."""
    import mujoco
    if carry is not None:
        return True
    roots = {int(m.body_rootid[b]) for b in sup}
    if not roots:
        return False
    d.qpos[:] = rest                    # the room at rest, every container closed
    mujoco.mj_kinematics(m, d)
    p, gid = d.xipos[r].copy(), np.array([-1], np.int32)
    for _ in range(50):                 # step past the object's own geoms and the non-colliding ones
        dist = mujoco.mj_ray(m, d, p, np.array([0.0, 0.0, 1.0]), None, 1, -1, gid)
        if dist < 0 or dist > 1.5:
            return False
        g = int(gid[0])
        ro = int(m.body_rootid[m.geom_bodyid[g]])
        if ro != r and _colliding(m, g):
            return ro in roots
        p = p + [0.0, 0.0, dist + 1e-4]
    return False


def _under(m, k, anc):
    while k > 0:
        if k == anc:
            return True
        k = int(m.body_parentid[k])
    return False


# Findings kept as they are, each with its reason (room, joint): the test reports them as xfail; any other finding fails.
RESIDUALS = {
    ("s01", "bedside_table_joint_supportTable_01_joint_00"): "the flap's upward swing ends at 12.5 deg on the bed frame; it rests "
                                                             "closed and no orientation keeps the drawers facing the aisle",
    ("s05", "desk_lamp_shoulder"): "the lamp arm's joint range reaches past the desk top it stands on",
    ("s06", "wardrobe_door_r"): "the wardrobe's right door opens to 101.75 deg before the window frame in the corner",
}


@pytest.mark.parametrize("room", ROOMS)
def test_room_swept(room):
    bad = lint_swept(room)
    new = [r for r in bad if (room, r[0]) not in RESIDUALS]
    assert not new, new
    if bad:
        pytest.xfail("; ".join(sorted({RESIDUALS[(room, r[0])] for r in bad})))


def main():
    for room in sys.argv[1:] or ROOMS:
        bad = lint_swept(room)
        print(room, "ok" if not bad else f"{len(bad)} findings")
        for r in bad:
            print("   ", *r)


if __name__ == "__main__":
    main()
