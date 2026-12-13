"""Every movable object of the room, alone, put through the things that go wrong in a simulation: resting, being dropped in several
orientations, landing on a board, being pressed, being squeezed between two pads and lifted, being hit, and lying on a copy of
itself. Each case runs with the room's own physics settings and step function, watched by the episode's monitor.

    PYTHONPATH=. .venv/bin/python tests/stress/objects.py [-j N] [--room sNN|home] [object ...]
                                                            ->  <temp>/roboaide-stress/objects.json (another room: <temp>/roboaide-stress/<room>/objects.json),
                                                                exit 1 on a severe finding

A finding is severe when an episode would be void or visibly wrong (the thresholds of docs/testing.md): a numerical failure or an
engine warning, a speed above 30 m/s, more than 5 J gained from nothing in one step, a penetration deeper than 10 mm held for
0.2 s, a pass through the floor, an object that does not come to rest. It is noticeable above 1 J or 3 mm.
The drops are from 0.5, 1.0 and 1.5 m onto the floor. The board case (0.5 m, corner and edge first, onto a free 12 mm board) measures
how deep a thing sinks; passing that board is noticeable, not severe: the real supports of the room are examined in room.py.
The whole run takes about six minutes on 24 cores: 22 processes, up to 19 cases of 2 to 4 simulated seconds for each object.
"""
import json
import math
import os
import re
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

from roboaide import paths
from roboaide.physics import materials, model, step
from roboaide.physics.asset import Asset
from roboaide.physics.monitor import Monitor

OUT = os.path.join(tempfile.gettempdir(), "roboaide-stress")
BOARD_M = 0.012                    # the thinnest shelf of the room
PAD = dict(size=(0.004, 0.012, 0.018), force=15.0, friction="1.0 0.005 0.0001")        # a fingertip pad: 24 x 36 mm, rubber
GRASP_MASS, GRASP_WIDTH, DROP_MASS = 1.5, 0.11, 6.0
SEVERE = dict(energy_j=5.0, held_mm=10.0, rest_mm=5.0)
NOTICE = dict(energy_j=1.0, held_mm=3.0, rest_mm=1.0)


def out_dir(room="s01"):
    return OUT if room == "s01" else os.path.join(OUT, room)


def movable_objects(room="s01", state=None):
    """{object: mass in the room} of every object the room holds as a free body (the full room, built once and remembered).
    S01: the full room in the lying opening (as always); another room: its default opening (tests/stress/common.py)."""
    cache = os.path.join(out_dir(room), "movable.json")
    if room == "s01":
        stamp = [os.path.getmtime(os.path.join(paths.ASSETS, "objects_index.json")), os.path.getmtime(os.path.join(ROOT, "benchmark", "s01", "room.py"))]
    else:
        from tests.stress import common
        stamp = common.stamp(room) + [state]
    if os.path.isfile(cache) and json.load(open(cache)).get("stamp") == stamp:
        return json.load(open(cache))["objects"]
    if room == "s01":
        from benchmark.s01 import adapter
        m, d, _, scene = adapter.room_with_resident(state="lying", lite=False)
        used, name_of = scene["scene"].used, (lambda prefix, k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_{k}"))
    else:
        from tests.stress import common
        B = common.build(room, state=state)
        m, used, name_of = B.model, B.used, B.root_body
    out = {}
    for prefix, a in used.items():
        if isinstance(a, str) or "bodies" not in a.meta:
            continue
        roots = [k for k, b in a.meta["bodies"].items() if not b["parent"]]
        ids = [name_of(prefix, k) for k in a.meta["bodies"]]
        root_ids = [name_of(prefix, k) for k in roots]
        free = [i for i in root_ids if i >= 0 and m.body_jntnum[i] == 1 and m.jnt_type[m.body_jntadr[i]] == mujoco.mjtJoint.mjJNT_FREE]
        if free and a.name not in out:
            out[a.name] = round(float(sum(m.body_mass[i] for i in ids if i >= 0)), 4)
    os.makedirs(out_dir(room), exist_ok=True)
    json.dump(dict(stamp=stamp, objects=out), open(cache, "w"), indent=0)
    return out


def hull_vertices(m, mid):
    """The vertices of a mesh's collision hull (mesh_graph: numvert, numface, vert_edgeadr[numvert], vert_globalid[numvert], ...);
    all vertices when the mesh has no hull."""
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    adr = int(m.mesh_graphadr[mid])
    if adr < 0:
        return v
    nv = int(m.mesh_graph[adr])
    ids = m.mesh_graph[adr + 2 + nv:adr + 2 + 2 * nv]
    return v[ids]


class Case:
    """One small scene: the floor, the object as a free body, and whatever the case adds."""

    def __init__(self, name, mass, extra_body="", extra_asset="", extra_tail="", z=0.0, gravity=True):
        a = Asset(name)
        self.a = a
        lo, hi = np.array(a.meta["bounds"], float)
        self.lo, self.hi = lo, hi
        eq = a.meta.get("equality") or ""
        eq = "".join(eq.replace("{P}", p) for p in ("o_",) + (("u_",) if 'name="u_' in extra_body else ())) if not re.search(r"\{(?!P\})[A-Z]+\}", eq) else ""
        xml = (model.HEAD + '<size memory="1G"/>' + "<asset>" + a.asset_xml + extra_asset + "</asset><worldbody>"
               + '<geom name="floor" type="plane" size="4 4 0.1" friction="0.5 0.005 0.0001"/>'
               + a.body_xml(pos=(0, 0, z - lo[2] + 0.001), fixed=False, prefix="o", mass=mass) + extra_body
               + "</worldbody><contact>" + a.contact_xml() + "</contact><equality>" + eq + "</equality>" + extra_tail + "</mujoco>")
        self.m = mujoco.MjModel.from_xml_string(xml)
        materials.constraint_floor(self.m)          # as a room's compile (model.compile_scene)
        self.m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
        self.d = mujoco.MjData(self.m)
        m = self.m
        mujoco.mj_forward(m, self.d)
        self.park_twins()
        self.obj = [b for b in range(m.nbody) if m.body(b).name.startswith("o_") and b not in self.parked]
        floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.solid = [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.obj and
                      ((m.geom_contype[g] & m.geom_conaffinity[floor]) or (m.geom_conaffinity[g] & m.geom_contype[floor]))]
        self.roots = [b for b in self.obj if m.body_parentid[b] == 0]
        self.parked = {b for b in self.parked if m.body(b).name.startswith("o_")}
        self.mass = float(m.body_mass[self.obj].sum())
        mujoco.mj_forward(m, self.d)
        self.mon = None                    # made at the first step: the case may still move the object to its start
        self.gain, self.top_speed, self.failed, self.contacts = 0.0, 0.0, "", 0
        self.watch, self.deepest = None, 1e9          # watch: height of a surface; deepest: lowest point reached while watching

    def park_twins(self):
        """A screw cap has a free stand-in that takes its place once it is unscrewed. Until then the room parks it (no collision,
        held at the cap); the same is done here, since no behaviour is bound in these small scenes."""
        from roboaide.behaviors.core import park_body
        m, d = self.m, self.d
        self.parked = set()
        for b in self.a.meta.get("bindings") or []:
            twin = b["bind"].get("free_collide") if b["type"] == "ThreadedCap" else None
            for prefix in ("o_", "u_"):
                body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, (twin or "").replace("{P}", prefix))
                cap = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b["bind"]["cap"].replace("{P}", prefix)) if twin else -1
                if twin and body >= 0:
                    park_body(m, d, m.body(body).name, qpos=np.concatenate([d.xpos[cap], d.xquat[cap]]) if cap >= 0 else None)
                    self.parked.add(body)

    def turn(self, rot, lift):
        """Rotate the whole object about its origin and put its lowest point `lift` above the floor."""
        m, d = self.m, self.d
        R = Rotation.from_euler("xyz", rot, degrees=True)
        for b in self.roots + sorted(self.parked):
            adr = m.jnt_qposadr[m.body_jntadr[b]]
            d.qpos[adr:adr + 3] = R.apply(d.qpos[adr:adr + 3])
            q = d.qpos[adr + 3:adr + 7]
            d.qpos[adr + 3:adr + 7] = (R * Rotation.from_quat(q, scalar_first=True)).as_quat(scalar_first=True)
        mujoco.mj_forward(m, d)
        bottom = self.lowest() or 0.0
        for b in self.roots + sorted(self.parked):
            d.qpos[m.jnt_qposadr[m.body_jntadr[b]] + 2] += lift - bottom
        mujoco.mj_forward(m, d)

    def lowest(self):
        """Height of the lowest point of the object's collision shapes (mesh vertices; boxes, spheres, capsules, cylinders and ellipsoids exactly)."""
        m, d = self.m, self.d
        low = None
        for g in self.solid:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                v = hull_vertices(m, m.geom_dataid[g])           # what collides: the mesh's convex hull (maxhullvert), not every vertex
                z = float((v @ d.geom_xmat[g].reshape(3, 3)[2]).min() + d.geom_xpos[g][2])
            else:
                up, size, kind = np.abs(d.geom_xmat[g].reshape(3, 3)[2]), m.geom_size[g], m.geom_type[g]
                if kind == mujoco.mjtGeom.mjGEOM_BOX:
                    reach = float(up @ size)
                elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                    reach = float(size[0])
                elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    reach = float(up[2] * size[1] + size[0])
                elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    reach = float(up[2] * size[1] + size[0] * math.sqrt(max(0.0, 1.0 - up[2] ** 2)))
                elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                    reach = float(np.linalg.norm(up * size))
                else:
                    reach = float(m.geom_rbound[g])
                z = float(d.geom_xpos[g][2] - reach)
            low = z if low is None else min(low, z)
        return low

    def run(self, seconds, each=None):
        m, d = self.m, self.d
        if self.mon is None:
            mujoco.mj_forward(m, d)
            self.mon = Monitor(m, d, lambda b: "object" if m.body(b).name.startswith("o_") else "copy" if m.body(b).name.startswith("u_") else (m.body(b).name or "floor"))
        e0 = float(d.energy[0] + d.energy[1])
        for k in range(int(seconds / m.opt.timestep)):
            work = each(k) if each else 0.0
            try:
                step.step(m, d)
            except Exception as e:
                self.failed = f"{type(e).__name__}: {e}"[:160]
                return
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                self.failed = "not finite"
                return
            self.mon.step()
            self.contacts = max(self.contacts, int(d.ncon))
            if self.watch is not None:
                self.deepest = min(self.deepest, self.lowest())
            e1 = float(d.energy[0] + d.energy[1])
            if not work:
                self.gain = max(self.gain, e1 - e0)
            e0 = e1
            self.top_speed = max(self.top_speed, float(np.abs(d.cvel[self.obj, 3:]).max()))

    def result(self, extra=None):
        m, d = self.m, self.d
        r = self.mon.report()
        held = [h for h in r["worst_held"]]
        limits = 0.0
        for j in range(m.njnt):
            if m.jnt_limited[j] and int(m.jnt_type[j]) in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                q = d.qpos[m.jnt_qposadr[j]]
                over = max(m.jnt_range[j][0] - q, q - m.jnt_range[j][1], 0.0)
                limits = max(limits, math.degrees(over) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE else over * 1000)
        out = dict(failed=self.failed, warnings=r["warnings"], blowups=len(r["blowups"]), tunnels=r["tunnels"], held_mm=round(-min([h[2] for h in held] + [0.0]), 2),
                   held_pair=held[0][:2] if held else None, gain_j=round(self.gain, 3), top_speed=round(self.top_speed, 2),
                   speed_end=round(float(np.abs(d.cvel[self.obj, 3:]).max()), 4), contacts=self.contacts, lowest_mm=round((self.lowest() or 0.0) * 1000, 2), over_limit=round(limits, 2))
        out.update(extra or {})
        return out


def judge(case, r):
    """(severity, reason) of one case's result."""
    sev, why = "", []
    def mark(level, text):
        nonlocal sev
        why.append(text)
        sev = "severe" if "severe" in (sev, level) else level
    if r["failed"] or r["warnings"] or r["blowups"]:
        mark("severe", f"numerical failure ({r['failed'] or list(r['warnings']) or 'speed above 30 m/s'})")
    on_board = "through_board" in r
    if r.get("through_board") or (on_board and r["held_mm"] > SEVERE["held_mm"]):
        mark("noticeable", f"passes or stays in a free {BOARD_M * 1000:.0f} mm board (lowest point {r['lowest_mm']} mm, {r['held_mm']} mm held)")
    elif r["tunnels"] or r["lowest_mm"] < -5.0:
        mark("severe", f"passes through its support (lowest point {r['lowest_mm']} mm)")
    elif r.get("sink_mm", 0.0) > BOARD_M * 1000:
        mark("noticeable", f"sinks {r['sink_mm']} mm into the board on impact and comes back")
    for key, unit, label in (("gain_j", "energy_j", "J gained in one step"), ("held_mm", "held_mm", "mm held penetration")):
        if on_board and key == "held_mm":                 # judged above
            continue
        if r[key] > SEVERE[unit]:
            mark("severe", f"{r[key]} {label}")
        elif r[key] > NOTICE[unit]:
            mark("noticeable", f"{r[key]} {label}")
    if r.get("moved_mm") is not None:
        if r["moved_mm"] > SEVERE["rest_mm"] or r["speed_end"] > 0.05:
            mark("severe", f"does not rest: moved {r['moved_mm']} mm in two seconds, still at {r['speed_end']} m/s")
        elif r["moved_mm"] > NOTICE["rest_mm"]:
            mark("noticeable", f"moved {r['moved_mm']} mm at rest")
    if r.get("slipped_mm") is not None and r["slipped_mm"] > 30.0:
        mark("noticeable", f"slips {r['slipped_mm']} mm out of the pads")
    if r["over_limit"] > 3.0:
        mark("noticeable", f"a joint {r['over_limit']} deg or mm past its limit at the end")
    return sev, "; ".join(why)


def pads_xml(half_gap, z, axis_y=False):
    """Two pads on a carriage: the carriage rises on a position servo, the pads close with a constant force."""
    sx, sy, sz = PAD["size"]
    rot = ' euler="0 0 90"' if axis_y else ""
    body = (f'<body name="carriage" pos="0 0 {z}"{rot}><joint name="lift" type="slide" axis="0 0 1" damping="200"/><inertial pos="0 0 0" mass="2" diaginertia="0.01 0.01 0.01"/>'
            + "".join(f'<body name="pad{k}" pos="{s * half_gap} 0 0"><joint name="close{k}" type="slide" axis="{-s} 0 0" damping="20"/>'
                      f'<geom name="pad{k}" type="box" size="{sx} {sy} {sz}" mass="0.05" friction="{PAD["friction"]}" condim="4" rgba="0.2 0.2 0.2 1"/></body>' for k, s in ((0, 1), (1, -1)))
            + "</body>")
    tail = ('<actuator><position name="lift" joint="lift" kp="4000" ctrlrange="-1 1"/>'
            + "".join(f'<motor name="close{k}" joint="close{k}" ctrlrange="0 {PAD["force"]}"/>' for k in (0, 1)) + "</actuator>")
    return body, tail


def examine(args):
    name, mass = args
    t0 = time.time()
    rows = {}
    blank = dict(warnings={}, blowups=0, tunnels=0, held_mm=0, held_pair=None, gain_j=0, top_speed=0, speed_end=0, contacts=0, lowest_mm=0, over_limit=0)

    def case(label, make, seconds, before=None, each=None, extra=None):
        try:
            c = make()
            if before:
                before(c)
            c.run(seconds, each=each)
            rows[label] = c.result(extra(c) if extra else None)
        except Exception as e:
            rows[label] = dict(blank, failed=f"{type(e).__name__}: {e}"[:200])

    try:
        base = Case(name, mass)
    except Exception as e:
        rows["build"] = dict(blank, failed=f"{type(e).__name__}: {e}"[:200])
        base = None
    if base is not None:
        size, total, lo = base.hi - base.lo, base.mass, base.lo
        # 1. rest: two seconds to find its resting pose, then two seconds in which it must not move
        mark = {}
        def settle(c):
            c.run(2.0)
            mark["p"] = c.d.xipos[c.obj].copy()
        case("rest", lambda: base, 2.0, before=settle,
             extra=lambda c: dict(moved_mm=round(float(np.linalg.norm(c.d.xipos[c.obj] - mark["p"], axis=1).max()) * 1000, 2)))
        if total <= DROP_MASS:
            # 2. drops: two heights, several orientations
            for h in (0.5, 1.0, 1.5):
                for label, rot in (("upright", (0, 0, 0)), ("side", (90, 0, 20)), ("upside_down", (180, 0, 0)), ("tilted", (35, 25, 0))):
                    if h > 0.5 and label == "upside_down":
                        continue
                    case(f"drop_{h}_{label}", lambda: Case(name, mass), 4.0, before=lambda c, rot=rot, h=h: c.turn(rot, h))
            # 3. onto a free 12 mm board 0.4 m above the floor, corner and edge first, from 0.5 m (3.1 m/s): how deep it sinks
            board = f'<body name="board" pos="0 0 0.4"><geom name="board" type="box" size="3.9 3.9 {BOARD_M / 2}" friction="0.5 0.005 0.0001"/></body>'
            top = 0.4 + BOARD_M / 2
            for h in (0.5,):
                for label, rot in (("corner", (20, 10, 0)), ("edge", (70, 15, 0))):
                    def start(c, rot=rot, h=h):
                        c.turn(rot, top + h)
                        c.watch = top
                    case(f"board_{h}_{label}", lambda: Case(name, mass, extra_body=board), 2.0, before=start,
                         extra=lambda c: dict(through_board=bool((c.lowest() or 1.0) < top - BOARD_M - 0.002), sink_mm=round((top - c.deepest) * 1000, 1)))
            # 4. dropped 5 cm onto a copy of itself
            def two():
                a2 = Asset(name)
                body = a2.body_xml(pos=(0.004, 0.003, 0.001 - lo[2]), fixed=False, prefix="u", mass=mass)
                return Case(name, mass, extra_body=body, extra_tail="<contact>" + a2.contact_xml() + "</contact>")
            case("on_copy", two, 3.0, before=lambda c: c.turn((0, 0, 35), float(size[2]) + 0.05))
        # 5. pressed from above with 20 N by a flat block
        top = float(size[2]) + 0.03
        press = (f'<body name="press" pos="0 0 {top + 0.02}"><joint type="slide" axis="0 0 1" damping="30"/>'
                 f'<geom name="press" type="box" size="0.03 0.03 0.01" mass="{20.0 / 9.81:.3f}" friction="1.0 0.005 0.0001" condim="4"/></body>')
        case("pressed_20N", lambda: Case(name, mass, extra_body=press), 2.5)
        # 6. hit by 1 kg at 0.5 m/s
        zc = max(0.02, float(size[2]) / 2)
        hit = (f'<body name="hit" pos="{-float(size[0]) / 2 - 0.08} 0 {zc}"><joint name="hit" type="slide" axis="1 0 0"/>'
               f'<geom name="hit" type="box" size="0.02 0.04 {min(zc - 0.002, 0.04):.4f}" mass="1" friction="0.6 0.005 0.0001"/></body>')
        def push(c):
            c.d.qvel[c.m.jnt_dofadr[mujoco.mj_name2id(c.m, mujoco.mjtObj.mjOBJ_JOINT, "hit")]] = 0.5
        case("hit_0.5", lambda: Case(name, mass, extra_body=hit), 2.5, before=push)
        # 7. squeezed between two pads across its narrower side, lifted 10 cm, held
        narrow = int(size[1] < size[0])
        if total <= GRASP_MASS and size[narrow] <= GRASP_WIDTH:
            zg = float(np.clip(size[2] / 2, PAD["size"][2] + 0.004, 0.25))
            body, tail = pads_xml(float(size[narrow]) / 2 + 0.02, zg, axis_y=bool(narrow))
            z0 = {}
            def centre(c):
                mid = (c.lo[:2] + c.hi[:2]) / 2
                for b in c.roots:
                    adr = c.m.jnt_qposadr[c.m.body_jntadr[b]]
                    c.d.qpos[adr:adr + 2] -= mid
                mujoco.mj_forward(c.m, c.d)
                z0["z"] = float(c.d.xipos[c.obj[0]][2])
                c.drive = lambda k: drive(c, k)
            def drive(c, k):
                t = k * c.m.opt.timestep
                c.d.ctrl[1:3] = PAD["force"] if t > 0.3 else 0.0
                c.d.ctrl[0] = 0.10 * float(np.clip((t - 1.0) / 1.0, 0.0, 1.0))
                return 1.0
            def grasp():
                c = Case(name, mass, extra_body=body, extra_tail=tail)
                centre(c)
                c.run(4.0, each=lambda k: drive(c, k))
                return c
            def rose(c):
                up = float(c.d.xipos[c.obj[0]][2]) - z0["z"]
                return dict(slipped_mm=round((0.10 - up) * 1000, 1), lifted=bool(up > 0.07))
            case("squeezed_lifted", grasp, 0.0, extra=rose)
            if "lifted" in rows["squeezed_lifted"]:
                rows["squeezed_lifted"]["lowest_mm"] = max(rows["squeezed_lifted"]["lowest_mm"], 0.0)
    found = {}
    for label, r in rows.items():
        sev, why = judge(label, r)
        if sev:
            found[label] = dict(severity=sev, why=why)
    return name, dict(mass_kg=mass, seconds=round(time.time() - t0, 1), cases=rows, findings=found)


def main():
    argv = sys.argv[1:]
    jobs = int(argv[argv.index("-j") + 1]) if "-j" in argv else 22
    room = argv[argv.index("--room") + 1] if "--room" in argv else "s01"
    names = [a for k, a in enumerate(argv) if not a.startswith("-") and (k == 0 or argv[k - 1] not in ("-j", "--room"))]
    objects = movable_objects(room)
    todo = [(n, objects[n]) for n in (names or sorted(objects))]
    t0 = time.time()
    with ProcessPoolExecutor(jobs) as pool:
        results = dict(pool.map(examine, todo, chunksize=2))
    os.makedirs(out_dir(room), exist_ok=True)
    json.dump(results, open(os.path.join(out_dir(room), "objects.json"), "w"), indent=0)
    severe = {n: r["findings"] for n, r in results.items() if any(f["severity"] == "severe" for f in r["findings"].values())}
    notice = {n: r["findings"] for n, r in results.items() if r["findings"] and n not in severe}
    cases = sum(len(r["cases"]) for r in results.values())
    print(f"== {len(results)} objects, {cases} cases in {time.time() - t0:.0f} s: {len(severe)} objects with a severe finding, {len(notice)} with a noticeable one, "
          f"{len(results) - len(severe) - len(notice)} clean")
    for n in sorted(severe):
        for case, f in severe[n].items():
            if f["severity"] == "severe":
                print(f"SEVERE  {n} / {case}: {f['why']}")
    sys.exit(1 if severe else 0)


if __name__ == "__main__":
    main()
