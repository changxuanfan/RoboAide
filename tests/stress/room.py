"""Every movable object of the room dropped onto every support of the real room: table tops, shelves, the bottoms of the opened
drawers, seats. One opening is built per process as an episode builds it (the backend's own step, sleeping on); the drawers are
pulled open; the supports are found by casting rays down a 4 cm grid; then in each round one object is released over each support,
tilted, from three heights, all supports at once.

    PYTHONPATH=. .venv/bin/python tests/stress/room.py [-j N] [--rounds R] [--heights 0.5,1.0,1.5]
                                                                    ->  out/stress/room.json, exit 1 on a severe finding

The heights are 0.5, 1.0 and 1.5 m. Up to 1 m nothing may pass or sink into a support. From 1.5 m (5.4 m/s) some things do; those
are listed, in the output and in docs/physics.md, and do not fail the test. A numerical failure fails it at any height.

Severe: a numerical failure or an engine warning, a speed above 30 m/s, a step that stalls, an object that ends underneath the piece
of furniture it was dropped on (it went through), an object that ends more than 3 mm inside something. Objects that an equality, a
tendon or a bound behaviour ties to something else are not dropped here (the test moves an object by writing its pose, which would
tear such a tie); they are examined alone in objects.py. About fifteen minutes on 24 cores.
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco                                                   # noqa: E402
import numpy as np                                              # noqa: E402
from scipy.spatial.transform import Rotation                    # noqa: E402

OUT = os.path.join(ROOT, "out", "stress")
TASK = "fetch-cup-right-hand"
GRID, HEIGHTS, MUST_HOLD = 0.04, (0.5, 1.0, 1.5), 1.0      # drops from up to MUST_HOLD metres may not pass a support
AFTER_LANDING = 0.6                    # seconds simulated after the time a free fall from the height takes
MAX_KG, MAX_SIZE = 3.0, 0.45           # what a hand would carry and drop
SLOW_STEP_S, MAX_CONTACTS = 3.0, 30000  # a step slower or fuller than this is a failure of its own (an episode would stall)
TILT = Rotation.from_euler("xyz", (20, 10, 0), degrees=True)


class Room:
    def __init__(self):
        from benchmark.s01 import adapter
        kept, make = {}, adapter.room_with_resident
        def keep(*args, **kwargs):                      # the backend does not keep the list of objects the room was built from
            out = make(*args, **kwargs)
            kept["used"] = out[3]["scene"].used
            return out
        adapter.room_with_resident = keep
        try:
            self.b, _, _ = adapter.build_opening(TASK)
        finally:
            adapter.room_with_resident = make
        self.used = kept["used"]
        self.m, self.d = self.b.model, self.b.data
        m, d = self.m, self.d
        self.b.enable_sleep()
        self.free = {b for b in range(m.nbody) if b and m.body_jntnum[m.body_rootid[b]] == 1
                     and m.jnt_type[m.body_jntadr[m.body_rootid[b]]] == mujoco.mjtJoint.mjJNT_FREE}
        self.open_drawers()
        self.supports = self.find_supports()
        self.objects = self.find_objects()
        self.state = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        self._wake()
        mujoco.mj_getState(m, d, self.state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.qpos0, self.skipped, self.broken = d.qpos.copy(), 0, False
        self.ctrl0, self.mocap0 = d.ctrl.copy(), (d.mocap_pos.copy(), d.mocap_quat.copy())
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)        # a numerical failure must stay visible, not reset the room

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
        for b in self.b.sim.bindings:
            walk(b.get("bind"))
        out, seen = [], set()
        for prefix, a in self.used.items():
            if isinstance(a, str) or a.name in seen or "bodies" not in a.meta:
                continue
            roots = [k for k, v in a.meta["bodies"].items() if not v["parent"]]
            if len(roots) != 1:
                continue
            root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_{roots[0]}")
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
        """(lowest z, centre x, centre y) of geoms: mesh vertices exactly, other shapes by their boxes."""
        m, d = self.m, self.d
        lo, hi = np.full(3, 1e9), np.full(3, -1e9)
        for g in geoms:
            R = d.geom_xmat[g].reshape(3, 3)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]] @ R.T + d.geom_xpos[g]
                lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
            else:
                c = d.geom_xpos[g] + R @ m.geom_aabb[g, :3]
                h = np.abs(R) @ m.geom_aabb[g, 3:]
                if m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_SPHERE):
                    h = np.sqrt((R * R) @ (m.geom_size[g] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_ELLIPSOID else np.full(3, m.geom_size[g, 0])) ** 2)
                lo, hi = np.minimum(lo, c - h), np.maximum(hi, c + h)
        self.top = float(hi[2])
        return float(lo[2]), float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2)

    def round(self, r, height):
        """Release object (i + r) over support i for every support, step, and report what went wrong."""
        m, d = self.m, self.d
        if self.broken:                                   # the round before failed numerically: nothing of it may stay in the data
            mujoco.mj_resetData(m, d)
            d.ctrl[:], d.mocap_pos[:], d.mocap_quat[:] = self.ctrl0, *self.mocap0
            self.broken = False
        mujoco.mj_setState(m, d, self.state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        d.qfrc_applied[:] = 0
        warn0 = np.array([w.number for w in d.warning])
        placed = []
        n = len(self.objects)
        for i, (sname, x, y, z) in enumerate(self.supports):
            kind, root, qadr, dadr, geoms = self.objects[(i + r) % n]
            if any(p[0] == kind for p in placed):
                continue
            q = d.qpos[qadr + 3:qadr + 7].copy()
            d.qpos[qadr + 3:qadr + 7] = (TILT * Rotation.from_quat(q, scalar_first=True)).as_quat(scalar_first=True)
            d.qvel[dadr:dadr + 6] = 0
            mujoco.mj_kinematics(m, d)
            low, cx, cy = self.box(geoms)
            d.qpos[qadr:qadr + 3] += (x - cx, y - cy, z + height - low)
            placed.append((kind, root, geoms, sname, x, y, z, dadr, qadr))
        # a thing released inside another thing would be thrown out by the contact: such drops are not made
        # (everything is woken first: the engine does not look for contacts between two sleeping things)
        self._wake()
        inside = set()
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist < -0.002:
                inside |= {int(m.body_rootid[m.geom_bodyid[c.geom1]]), int(m.body_rootid[m.geom_bodyid[c.geom2]])}
        for p in [p for p in placed if p[1] in inside]:
            d.qpos[p[8]:p[8] + 7] = self.qpos0[p[8]:p[8] + 7]
            placed.remove(p)
            self.skipped += 1
        if not placed:
            return 0, []
        mujoco.mj_forward(m, d)
        from roboaide.physics.monitor import com_velocity
        bodies, dofs = np.array([p[1] for p in placed]), np.array([p[7] for p in placed])
        failed, top, fastest = "", 0.0, ""
        # where each object's centre of mass crosses the level of its support: straight down (through it) or off to the side (past it)
        surface, start = np.array([p[6] for p in placed]), d.xipos[bodies, :2].copy()
        sideways = np.full(len(placed), np.inf)
        steps = int((math.sqrt(2 * height / 9.81) + AFTER_LANDING) / m.opt.timestep)
        late = np.zeros(len(placed))                    # each object's largest speed in the last 0.1 s
        for step in range(steps):
            clock = time.perf_counter()
            try:
                self.b.step()
            except Exception as e:
                failed = f"{type(e).__name__}: {e}"[:160]
                break
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qacc).all():
                failed = "not finite"
                break
            if time.perf_counter() - clock > SLOW_STEP_S or d.ncon > MAX_CONTACTS:
                k = int(np.abs(d.qvel).argmax())
                failed = (f"a step took {time.perf_counter() - clock:.1f} s with {d.ncon} contacts; fastest: "
                          f"{m.body(m.body_rootid[m.dof_bodyid[k]]).name} at {abs(d.qvel[k]):.0f}")
                break
            under = (d.xipos[bodies, 2] < surface - 0.003) & np.isinf(sideways)
            sideways[under] = np.linalg.norm(d.xipos[bodies[under], :2] - start[under], axis=1)
            v = np.abs(com_velocity(m, d, bodies, dofs)).max(axis=1)
            if step >= steps - int(0.1 / m.opt.timestep):
                late = np.maximum(late, v)
            if v.max() > top:
                top, fastest = float(v.max()), placed[int(v.argmax())][0] + " on " + placed[int(v.argmax())][3]
        found = []
        self.broken = bool(failed)
        if failed or top > 30.0:
            found.append(dict(kind="numerical", what=failed or f"{top:.0f} m/s: {fastest}", height=height, objects=[p[0] for p in placed]))
        warned = {mujoco.mjtWarning(w).name: int(d.warning[w].number - warn0[w]) for w in range(len(warn0)) if d.warning[w].number > warn0[w]}
        if warned:
            found.append(dict(kind="warning", what=warned, objects=[p[0] for p in placed]))
        if not failed:
            mujoco.mj_kinematics(m, d)
            speed = np.abs(com_velocity(m, d, bodies, dofs)).max(axis=1)
            for k, (kind, root, geoms, sname, x, y, z, _, _) in enumerate(placed):
                low, cx, cy = self.box(geoms)
                mid = (low + self.top) / 2
                # through: its centre went below the surface within 2 cm of where it was released, all of it is below now, and that
                # piece of furniture is right above it
                if sideways[k] < 0.02 and self.top < z + 0.001:          # all of it is below the surface
                    gid = np.zeros(1, np.int32)
                    up = mujoco.mj_ray(m, d, np.array([cx, cy, mid]), np.array([0.0, 0.0, 1.0]), None, 1, root, gid)
                    if 0 <= up < 0.3 and gid[0] >= 0 and m.body(m.geom_bodyid[gid[0]]).name == sname:
                        found.append(dict(kind="through", object=kind, support=sname, at=[round(x, 2), round(y, 2), round(z, 3)], height=height, ends_mm=round((mid - z) * 1000, 1)))
                        continue
                # sunk in: at rest with a real overlap of more than 3 mm with anything. At rest means slow through the last 0.1 s:
                # a thing is also slow for an instant at the deepest point of its impact, and that is not rest
                if max(speed[k], late[k]) > 0.05:
                    continue
                deep, other = 0.0, ""
                mine = set(geoms)
                for i in range(d.ncon):
                    c = d.contact[i]
                    if c.dist < -0.003 and ((c.geom1 in mine) != (c.geom2 in mine)):
                        real = float(mujoco.mj_geomDistance(m, d, int(c.geom1), int(c.geom2), 0.0, None))
                        if real < deep:
                            deep, other = real, m.body(m.body_rootid[m.geom_bodyid[c.geom2 if c.geom1 in mine else c.geom1]]).name
                if deep < -0.003:
                    found.append(dict(kind="sunk", object=kind, support=sname, into=other, height=height, depth_mm=round(-deep * 1000, 1)))
        return len(placed), found


def work(args):
    lane, lanes, rounds = args
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    room = Room()
    n = len(room.objects)
    todo = [r for r in range(rounds or n) if r % lanes == lane]
    cases, found = 0, []
    for r in todo:
        for h in HEIGHTS:
            k, f = room.round(r, h)
            cases += k
            found += f
        json.dump(dict(lane=lane, done=todo.index(r) + 1, of=len(todo), cases=cases, found=found), open(os.path.join(OUT, f"room_lane_{lane:02d}.json"), "w"))
        if lane == 0:
            print(f"   lane 0: round {todo.index(r) + 1} of {len(todo)}, {time.time() - t0:.0f} s, {len(found)} findings", flush=True)
    return dict(lane=lane, seconds=round(time.time() - t0), cases=cases, found=found, skipped=room.skipped, supports=room.supports, objects=[o[0] for o in room.objects], drawers=room.drawers)


def main():
    global HEIGHTS
    argv = sys.argv[1:]
    if "--heights" in argv:
        HEIGHTS = tuple(float(x) for x in argv[argv.index("--heights") + 1].split(","))      # the worker processes are forked after this
    jobs = int(argv[argv.index("-j") + 1]) if "-j" in argv else 22
    rounds = int(argv[argv.index("--rounds") + 1]) if "--rounds" in argv else 0
    t0 = time.time()
    with ProcessPoolExecutor(jobs) as pool:
        parts = list(pool.map(work, [(k, jobs, rounds) for k in range(jobs)]))
    found = [f for p in parts for f in p["found"]]
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(supports=parts[0]["supports"], objects=parts[0]["objects"], drawers=parts[0]["drawers"], cases=sum(p["cases"] for p in parts), found=found),
              open(os.path.join(OUT, "room.json"), "w"), indent=0)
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
