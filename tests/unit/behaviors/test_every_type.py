"""Every registered behaviour type, one case each, in a room that binds it, driven by an ideal operator.

Types: everything roboaide.behaviors.core.TYPES holds once roboaide.behaviors, roboaide.behaviors.library and every
benchmark/<scene>/devices module are imported. Cases: the first binding row of the type in the first source that binds it, sources in
a fixed order: each scene's default opening (adapter.build(), the full room), then each task's opening (runner.build_backend,
randomisation 0), both with sleeping on as in episodes. A type that no source binds fails: nothing in the benchmark exercises it.

The operator works only from the row's own bindings (no per-type knowledge):
  joints   the row's joint_pos / joint_vel inputs (its joint outputs when it reads none), and those of the behaviours whose observables
           it reads or that name it (a remote naming its set), three levels away: a force-limited PD with a step force (F_HAND for a
           slide, F_HAND x the part's reach for a hinge) to the far end of each limited joint, a force up to the hand speed V_HAND for an unlimited one;
  bodies   the movable (free-rooted) bodies its body_pose / frame_pose / mesh_ray_distance / constraint_force / contact_force inputs are
           on: lifted (2 m g, at most F_HAND), pulled off the body a weld holds them to, pushed onto the other body of a contact pair
           (F_HAND); put back at their starting pose in the back phase. A pushed body whose row also binds frames on the other body
           (the way in: a jar opener's mouth and narrow end) is guided along them instead: brought to the first frame, 2 mm off the
           level of the frames on the side it comes from (under an opener), held there upright (at most T_MIN), then pressed towards
           that level like a lift and pushed towards the last frame (F_HAND, falling to nothing at V_HAND), the way a hand slides a
           cap into a V;
  places   bring phase: the movable bodies go 1 cm above the first bound frame on a fixed tree; with none, a thing (body_pose, else
           the first frame_pose) is put on a frame on another movable tree (seat, region, drum) and both stay there;
  commands a type with nothing to move gets the verbs its own command() accepts.
Timeline: settle 0.3 s, bring 0.5 s, far 1.0 s, release 0.5 s, back (joints to their starting position, bodies put back, a joint
that went home by itself pressed once more as a toggle is, unlimited joints the other way) 1.0 s, release 3.0 s. Checks:
  fires      some public state quantity of the behaviour differs from its value after the settle (n/a without inputs); a type that
             names the quantities that show it acted (fires_on: a jar opener's gripped, not the forces a touch already changes)
             fires only on those;
  stable     qpos, qvel and every numeric quantity finite, the engine never diverged; in the last 0.5 s no bool / str quantity
             changes and the bound limited joints are at rest (|qvel| < VREST), except those a behaviour still drives (their spring's rest
             position, applied force or actuator control changing in that window: a swinging louvre);
  snapshot   capture in the middle of the far phase, 0.2 s, restore, the same 0.2 s again: quantities and qpos bit-identical.
Recorded, not failed: bool quantities that never flip back (a release, a cook cycle may be one-way by design).
The timestep is the room's (1 ms).
    PYTHONPATH=. .venv/bin/python tests/unit/behaviors/test_every_type.py [--lane i/n] [--types A,B] [--json out.json]"""
import ast
import importlib
import inspect
import json
import math
import os
import pkgutil
import sys
import textwrap
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

F_HAND = 119.0          # N: the ideal operator's hand force (the parts audit's limit)
T_MIN = 2.4             # N·m: smallest torque limit (a knob turned by the fingers)
V_HAND = 1.0            # m/s: the hand's top speed (an unlimited joint is turned at most at V_HAND over the part's reach)
VREST = 0.05            # rad/s or m/s: a bound limited joint faster than this at the end is not at rest
PHASES = (("settle", 0.3), ("bring", 0.5), ("far", 1.0), ("release", 0.5), ("back", 1.0), ("release2", 3.0))
SNAP_AT, SNAP_LEN = 0.4, 0.2   # s into the far phase; length of the replayed stretch
TAIL = 0.5              # s: the stability window at the end
J, G = mujoco.mjtObj, 9.81
SLIDE, HINGE = int(mujoco.mjtJoint.mjJNT_SLIDE), int(mujoco.mjtJoint.mjJNT_HINGE)


# ------------------------------------------------------------------------------------------------ registry and sources
def types():
    """{type name: class} of every registered behaviour type."""
    import roboaide.behaviors
    import roboaide.behaviors.library  # noqa: F401
    from roboaide.behaviors.core import TYPES
    for scene in sorted(os.listdir(os.path.join(ROOT, "benchmark"))):
        d = os.path.join(ROOT, "benchmark", scene, "devices")
        if os.path.isdir(d):
            for m in pkgutil.iter_modules([d]):
                importlib.import_module(f"benchmark.{scene}.devices.{m.name}")
    return dict(TYPES)


def sources():
    """[(label, builder)] in the fixed order: scene default openings (the full room: option lite off, where a scene has the lean
    variant that freezes what no task moves), then task openings."""
    out = []
    scenes = sorted(s for s in os.listdir(os.path.join(ROOT, "benchmark")) if os.path.isfile(os.path.join(ROOT, "benchmark", s, "adapter.py")))
    for s in scenes:
        out.append((f"{s} default", lambda s=s: importlib.import_module(f"benchmark.{s}.adapter").build(options=dict(sleep=True, lite=False))))
    for s in scenes:
        tdir = os.path.join(ROOT, "benchmark", s, "tasks")
        for t in sorted(os.listdir(tdir)) if os.path.isdir(tdir) else ():
            out.append((f"{s}/{t}", lambda p=os.path.join(tdir, t): _task_backend(p)))
    return out


def _task_backend(path):
    from roboaide.harness.runner import build_backend, realize
    from roboaide.harness.task import Task
    task = Task(path)
    return build_backend(task, realize(task, 0), dict(task.meta.get("scene_options", {}), sleep=True))[0]


# ------------------------------------------------------------------------------------------------ handles of a binding row
def _flat(v):
    if isinstance(v, dict):
        return [x for u in v.values() for x in _flat(u)]
    if isinstance(v, (list, tuple)):
        return [x for u in v for x in _flat(u)]
    return [v]


def _values(port, v):
    """The binding value(s) of one port as a list of single targets (a pair stays a pair for contact_force / mesh_ray_distance)."""
    if not port.many:
        return [v]
    return list(v.values()) if isinstance(v, dict) else list(v)


def _root(m, b):
    """The free-jointed root body above b (b included), or -1 when b is fixed to the world."""
    while b > 0:
        if m.body_jntnum[b] and int(m.jnt_type[m.body_jntadr[b]]) == int(mujoco.mjtJoint.mjJNT_FREE):
            return b
        b = int(m.body_parentid[b])
    return -1


def _bounded(m, j):
    """A joint with an end to push to: limited, and for a hinge less than a full turn (a clutch or a reel given a huge range turns freely)."""
    return bool(m.jnt_limited[j]) and (int(m.jnt_type[j]) == SLIDE or float(m.jnt_range[j, 1] - m.jnt_range[j, 0]) <= 2 * math.pi)


def _eq_bodies(m, e):
    """The two bodies a connect / weld constraint ties together (none for joint, tendon and flex constraints)."""
    if int(m.eq_type[e]) not in (int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD)):
        return ()
    ids = (int(m.eq_obj1id[e]), int(m.eq_obj2id[e]))
    return tuple(int(m.site_bodyid[i]) for i in ids) if int(m.eq_objtype[e]) == int(J.mjOBJ_SITE) else ids


def _mentions(v, name):
    return any(isinstance(t, str) and (t == name or t.startswith(name + ".")) for t in _flat(v))


def handles(w, name, depth=3):
    """(joint ids, body actions, target frames) the operator drives for behaviour `name`. Body actions are (kind, root body, other
    body, the bound body itself); target frames are frame names on other trees, where the bring phase puts the movable bodies. Behaviours it reads
    (observable inputs) and behaviours that name it (a remote control naming its set) are driven too, `depth` levels away."""
    m = w.model
    beh = w.behaviors[name]
    bind = beh._bind
    joints, bodies, frames, ups = [], [], [], []

    def jid(t):
        return mujoco.mj_name2id(m, J.mjOBJ_JOINT, t) if isinstance(t, str) else -1

    def body_of(t):
        try:
            return int(w._frame(t, "")[1])
        except Exception:
            return -1
    for r, p in beh.inputs.items():
        if r not in bind:
            continue
        for v in _values(p, bind[r]):
            if p.kind in ("joint_pos", "joint_vel"):
                joints += [jid(t) for t in _flat(v)]
            elif p.kind == "observable":
                ups += [t.split(".")[0] for t in _flat(v) if isinstance(t, str) and not t.startswith("@") and t.split(".")[0] in w.behaviors]
            elif p.kind in ("body_pose", "frame_pose"):
                for t in _flat(v):
                    bodies.append(("lift", body_of(t), -1))
                    if p.kind == "frame_pose":
                        frames.append(t)
            elif p.kind == "mesh_ray_distance":
                bodies.append(("lift", body_of(v[0]), -1))
            elif p.kind == "constraint_force":
                e = mujoco.mj_name2id(m, J.mjOBJ_EQUALITY, v)
                if e >= 0:
                    b1, b2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
                    bodies.append(("pull", b2, b1) if _root(m, b2) > 0 else ("pull", b1, b2))
            elif p.kind == "contact_force":
                a, b = (body_of(v[0]), body_of(v[1])) if isinstance(v, (list, tuple)) and len(v) == 2 else (-1, -1)
                bodies.append(("push", a, b) if _root(m, a) > 0 else ("push", b, a))
    if not joints:
        for r, p in beh.outputs.items():
            if r in bind and p.kind.startswith("joint_") and p.kind != "joint_qpos":
                joints += [jid(t) for v in _values(p, bind[r]) for t in _flat(v)]
    if depth > 0:
        ups += [row["name"] for row in w.bindings if row["name"] != name and (_mentions(row.get("bind"), name) or _mentions(row.get("params"), name))]
        for u in dict.fromkeys(ups):
            if u != name:
                uj, ub, uf = handles(w, u, depth - 1)
                joints += uj
                bodies += [(k, rt, o) for k, rt, o, _ in ub]
                frames += [f for f in uf if isinstance(f, str)]
    joints = list(dict.fromkeys(j for j in joints if j >= 0 and int(m.jnt_type[j]) in (SLIDE, HINGE)))
    acts = []
    for kind, b, other in bodies:
        rt = _root(m, b) if b >= 0 else -1
        if rt > 0 and rt not in [a[1] for a in acts]:
            acts.append((kind, rt, other, b))
    roots = {a[1] for a in acts}
    fixed = [f for f in dict.fromkeys(frames) if _root(m, body_of(f)) not in roots]
    if not fixed:                                             # a thing and a place (seat, region, drum) on two movable trees: put it there
        own = {k: [t for r, p in beh.inputs.items() if r in bind and p.kind == k for v in _values(p, bind[r]) for t in _flat(v)]
               for k in ("body_pose", "frame_pose")}
        mov = next((t for t in own["body_pose"] + own["frame_pose"] if _root(m, body_of(t)) > 0), None)
        tgt = next((t for t in reversed(own["frame_pose"]) if mov and _root(m, body_of(t)) not in (-1, _root(m, body_of(mov)))), None)
        if tgt:
            return joints, acts, [(mov, tgt, mov in own["frame_pose"])]
    return joints, acts, fixed


# ------------------------------------------------------------------------------------------------ the operator
def _extent(m, d, g, e):
    """How far primitive geom g reaches from its centre along the unit vector e (or its bounding radius for other types)."""
    t, sz, R = int(m.geom_type[g]), m.geom_size[g], d.geom_xmat[g].reshape(3, 3)
    c = np.abs(R.T @ e)                                       # |cosine| of e with each geom axis
    if t == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return float(sz[0])
    if t == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        return float(sz[0] + sz[1] * c[2])
    if t == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        return float(sz[1] * c[2] + sz[0] * math.sqrt(max(1.0 - c[2] ** 2, 0.0)))
    if t == int(mujoco.mjtGeom.mjGEOM_BOX):
        return float(sz @ c)
    if t == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        return float(np.linalg.norm(sz * c))
    return float(m.geom_rbound[g])


def _hand(v, v_top):
    """The share of the hand force left at speed v along the force: the force falls linearly to nothing at the hand's top speed
    v_top (a hand pushes no faster than it moves; without this, a light free body pushed at F_HAND for a whole phase is flung)."""
    return float(np.clip(1.0 - v / v_top, 0.0, 1.0))


class Operator:
    """Force-limited holds applied as internal couples through xfrc_applied (behaviours keep qfrc_applied); body forces at the root's CoM.
    Its state is the phase and the step index in it, so a restored room replays bit for bit."""

    def __init__(self, b, joints, acts, frames=()):
        self.b, self.m, self.d = b, b.model, b.data
        m, d = self.m, self.d
        self.joints, self.acts, self.frames = joints, acts, list(frames)
        self.q0 = {j: float(d.qpos[m.jnt_qposadr[j]]) for j in joints}
        # the moved roots and every free root a live connect / weld ties to them (pills welded into a card): the back phase puts all of
        # them back together, or the constraint yanks a body put back alone towards partners left where they fell
        roots = {a[1] for a in acts}
        while True:
            more = {r for e in range(m.neq) if d.eq_active[e] and roots & {_root(m, b) for b in _eq_bodies(m, e)}
                    for r in (_root(m, b) for b in _eq_bodies(m, e)) if r > 0} - roots
            if not more:
                break
            roots |= more
        self.pose0 = {rt: d.qpos[m.jnt_qposadr[m.body_jntadr[rt]]:m.jnt_qposadr[m.body_jntadr[rt]] + 7].copy() for rt in roots}
        self.lim = {j: self._lim(j) for j in joints}
        self.phase, self.k, self.crossed, self.qs, self.repress, self.keep = "settle", 0, set(), dict(self.q0), set(), set()
        # pushed bodies with a way in: frames bound on the other body of their contact pair (rt -> (pushed body, [frames], upright pose))
        on = {f: int(b.sim._frame(f, "")[1]) for f in self.frames if isinstance(f, str)}
        self.guide = {rt: (pb, [f for f in self.frames if isinstance(f, str) and on[f] == other], None,
                           1.0 if d.xipos[pb][2] > b.sim._frame(self.frames[0], "")[0]()[0][2] else -1.0)
                      for kind, rt, other, pb in acts if kind == "push" and other >= 0 and other in on.values()}

    def _lim(self, j):
        m, d = self.m, self.d
        if int(m.jnt_type[j]) == SLIDE:
            return F_HAND
        bb = int(m.jnt_bodyid[j])
        sub = np.zeros(m.nbody, bool)
        sub[bb] = True
        for i in range(bb + 1, m.nbody):
            sub[i] = sub[m.body_parentid[i]]
        a, ax, r = d.xanchor[j], d.xaxis[j], 0.0
        for g in np.nonzero(sub[m.geom_bodyid])[0]:
            if m.geom_contype[g] or m.geom_conaffinity[g]:
                v = d.geom_xpos[g] - a
                r = max(r, float(np.linalg.norm(v - np.dot(v, ax) * ax) + m.geom_rbound[g]))
        return float(np.clip(F_HAND * min(r, 1.0), T_MIN, F_HAND))

    def _target(self, j):
        """(target, goal the step force pushes to): the far end, or back the starting position; the goal is the target, or 5 % of the
        travel past it when the target is a limit (so the hold keeps pushing there). None for an unlimited joint."""
        m = self.m
        lo, hi = (float(x) for x in m.jnt_range[j])
        q0 = self.q0[j]
        if not _bounded(m, j):
            return None
        far = hi if hi - q0 >= q0 - lo else lo
        tgt = far if (self.phase == "far" or j in self.repress) else q0
        at_end = min(abs(tgt - lo), abs(tgt - hi)) < 0.01 * (hi - lo)
        return tgt, tgt + (0.05 * (hi - lo) * math.copysign(1.0, tgt - self.qs[j]) if at_end and tgt != self.qs[j] else 0.0)

    def __call__(self):
        m, d = self.m, self.d
        d.xfrc_applied[:] = 0.0
        self.k += 1
        if self.phase == "bring":
            for rt in self.guide:                              # a guided body is held where it was brought, upright, until the push
                self._guided(rt, float(m.body_subtreemass[rt]), 1.0, push=False)
        if self.phase not in ("far", "back"):
            return
        ramp = min(1.0, self.k * m.opt.timestep / 0.2)
        for j in self.joints:
            qa, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
            lim, tg = self.lim[j], self._target(j)
            if tg is None:
                sgn = 1.0 if self.phase == "far" else -1.0     # reach = lim / F_HAND, so the top speed is V_HAND F_HAND / lim
                f = sgn * lim * _hand(sgn * d.qvel[v], V_HAND * F_HAND / lim)
            else:
                tgt, goal = tg
                Ie = max(1.0 / max(float(m.dof_invweight0[v]), 1e-9), 1e-6)
                span = max(float(m.jnt_range[j, 1] - m.jnt_range[j, 0]), 1e-3)
                kp = min(lim / (0.02 * span), 0.2 * Ie / m.opt.timestep ** 2)
                kd = min(2.0 * math.sqrt(kp * Ie), 0.5 * Ie / m.opt.timestep)
                sgn = math.copysign(1.0, goal - self.qs[j]) if goal != self.qs[j] else 0.0
                if j not in self.crossed and (goal - d.qpos[qa]) * sgn > 0:
                    ff = lim * sgn                             # the step: full force towards the goal until it is passed
                else:
                    self.crossed.add(j)
                    ff = 0.0
                f = float(np.clip(kp * (tgt - d.qpos[qa]) + ff - kd * d.qvel[v], -lim, lim))
            f *= ramp
            bb, pb = int(m.jnt_bodyid[j]), int(m.body_parentid[m.jnt_bodyid[j]])
            ax = d.xaxis[j]
            if int(m.jnt_type[j]) == SLIDE:
                F = f * ax
                d.xfrc_applied[bb, :3] += F
                if pb > 0:
                    d.xfrc_applied[pb, :3] -= F
                    d.xfrc_applied[pb, 3:] -= np.cross(d.xipos[bb] - d.xipos[pb], F)
            else:
                d.xfrc_applied[bb, 3:] += f * ax
                if pb > 0:
                    d.xfrc_applied[pb, 3:] -= f * ax
        if self.phase == "far":
            for kind, rt, other, _ in self.acts:
                if rt in self.keep and kind == "lift":
                    continue
                mass = float(m.body_subtreemass[rt])
                if rt in self.guide:
                    self._guided(rt, mass, ramp)
                    continue
                if kind == "lift":
                    F = np.array([0.0, 0.0, min(2.0 * mass * G, F_HAND)])
                else:
                    dirn = (d.xipos[other] - d.xipos[rt]) if other >= 0 else np.array([0.0, 0.0, -1.0])
                    dirn = -dirn if kind == "pull" else dirn
                    n = float(np.linalg.norm(dirn))
                    u = dirn / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])
                    vel = np.zeros(6)
                    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, rt, vel, 0)
                    F = F_HAND * _hand(float(np.dot(vel[3:], u)), V_HAND) * u
                d.xfrc_applied[rt, :3] += ramp * F

    def start(self, phase):
        m, d = self.m, self.d
        self.phase, self.k, self.crossed = phase, 0, set()
        self.qs = {j: float(d.qpos[m.jnt_qposadr[j]]) for j in self.joints}
        # back: a joint that went home by itself (a spring-return button) is pressed once more, the way a toggle is switched back
        self.repress = {j for j in self.joints if phase == "back" and _bounded(m, j)
                        and abs(self.qs[j] - self.q0[j]) < 0.02 * float(m.jnt_range[j, 1] - m.jnt_range[j, 0])}
        if phase == "bring" and self.frames and isinstance(self.frames[0], tuple):
            self._seat(*self.frames[0])
        elif phase == "bring" and self.frames:                 # each movable body put 1 cm above the first target frame, at rest
            p = np.array(self.b.sim._frame(self.frames[0], "")[0]()[0], float)
            tied = {_root(m, b) for e in range(m.neq) if d.eq_active[e] for b in _eq_bodies(m, e)}
            for a_ in self.acts:
                rt = a_[1]
                if rt in self.guide:
                    self._bring_guided(rt)
                    continue
                if rt in tied:                                 # held by a constraint (a hose, a weld): carried, not teleported
                    continue
                j = int(m.body_jntadr[rt])
                a, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
                d.qpos[a:a + 3] += p + [0.0, 0.0, 0.01] - d.xipos[rt]
                d.qvel[v:v + 6] = 0.0
            mujoco.mj_forward(m, d)
        if phase == "back":
            for rt in self.pose0:                              # put the bodies back where they started, at rest
                j = int(m.body_jntadr[rt])
                a, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
                d.qpos[a:a + 7], d.qvel[v:v + 6] = self.pose0[rt], 0.0
            if self.acts:
                mujoco.mj_forward(m, d)

    def _way(self, rt):
        """(first frame position, last frame position, normal of the level the way runs on: vertical, pointing to the side the pushed
        body was brought from) of a guided body's way in."""
        w = self.b.sim
        p0, p1 = (np.asarray(w._frame(f, "")[0]()[0], float) for f in (self.guide[rt][1][0], self.guide[rt][1][-1]))
        return p0, p1, np.array([0.0, 0.0, self.guide[rt][3]])

    def _bring_guided(self, rt):
        """Put the guided tree, as it is turned, so that the pushed body is centred on the first frame and lies 2 mm off the frames'
        level (all its collision geometry on the side it came from), at rest; the upright pose to hold is the one it has then."""
        m, d = self.m, self.d
        pb, way = self.guide[rt][:2]
        p0, _, n = self._way(rt)
        reach = -1e9
        for g in np.flatnonzero(m.geom_bodyid == pb):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                k = int(m.geom_dataid[g])
                v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                reach = max(reach, float((((d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T) - p0) @ -n).max()))
            else:
                reach = max(reach, float((d.geom_xpos[g] - p0) @ -n) + _extent(m, d, g, n))
        c = d.xipos[pb] - p0
        shift = -(c - (c @ n) * n) - (reach + 0.002) * -n     # centre on the frame in the face plane, then 2 mm clear of the face
        j = int(m.body_jntadr[rt])
        a, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        d.qpos[a:a + 3] += shift
        d.qvel[v:v + 6] = 0.0
        mujoco.mj_forward(m, d)
        self.guide[rt] = (pb, way, d.xmat[rt].reshape(3, 3).copy(), self.guide[rt][3])

    def _guided(self, rt, mass, ramp, push=True):
        """Far phase of a guided body: pressed onto the face (2 m g along -normal, at most F_HAND, as a lift), pushed in the face plane
        towards the last frame (F_HAND, falling to nothing at V_HAND), and held in its upright pose by a torque of at most T_MIN.
        push=False (the bring phase): only its weight carried and the pose held, so it waits off the face at the first frame."""
        m, d = self.m, self.d
        p0, p1, n = self._way(rt)
        u = (p1 - p0) - ((p1 - p0) @ n) * n
        u /= max(float(np.linalg.norm(u)), 1e-9)
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, rt, vel, 0)
        F = (-min(2.0 * mass * G, F_HAND) * n + F_HAND * _hand(float(vel[3:] @ u), V_HAND) * u if push
             else np.array([0.0, 0.0, mass * G]))
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (d.xmat[rt].reshape(3, 3) @ self.guide[rt][2].T).ravel())
        rv = np.zeros(3)
        mujoco.mju_quat2Vel(rv, q, 1.0)
        v0 = int(m.jnt_dofadr[m.body_jntadr[rt]])
        Ie = float(m.dof_M0[v0 + 3:v0 + 6].max())
        kp = min(T_MIN / 0.02, 0.2 * Ie / m.opt.timestep ** 2)
        kd = min(2.0 * math.sqrt(kp * Ie), 0.5 * Ie / m.opt.timestep)
        tau = -kp * rv - kd * vel[:3]
        nt = float(np.linalg.norm(tau))
        carry = np.array([0.0, 0.0, mass * G])                # the weight stays carried while the push ramps up
        d.xfrc_applied[rt, :3] += carry + ramp * (F - carry)
        d.xfrc_applied[rt, 3:] += tau * min(1.0, T_MIN / nt) if nt > 0 else tau

    def _seat(self, item, seat, align):
        """Put the item's tree so that the item frame (a body: its origin) lies 2 mm above the seat frame, at rest, a frame in the seat
        frame's orientation; both trees then stay where they are in the far phase (no lift)."""
        m, d, w = self.m, self.d, self.b.sim
        (fi, bi), (fs, bs) = w._frame(item, ""), w._frame(seat, "")
        (pi, Ri), (ps, Rs) = fi(), fs()
        rt = _root(m, bi)
        R = np.asarray(Rs) @ np.asarray(Ri).T if align else np.eye(3)
        j = int(m.body_jntadr[rt])
        a, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (R @ d.xmat[rt].reshape(3, 3)).ravel())
        d.qpos[a:a + 3] = np.asarray(ps) + R @ (d.xpos[rt] - np.asarray(pi)) + [0.0, 0.0, 0.002]
        d.qpos[a + 3:a + 7], d.qvel[v:v + 6] = q, 0.0
        self.keep = {rt, _root(m, bs)}
        mujoco.mj_forward(m, d)

    def state(self):
        return (self.phase, self.k, set(self.crossed), dict(self.qs), set(self.repress))

    def set_state(self, st):
        self.phase, self.k, self.crossed, self.qs, self.repress = st[0], st[1], set(st[2]), dict(st[3]), set(st[4])


# ------------------------------------------------------------------------------------------------ one case
def _obs(w, name):
    beh = w.behaviors[name]
    return {k: beh.s[k] for k in beh.observables}


def _finite(v):
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return True
    if isinstance(v, (int, float, np.floating, np.integer)):
        return math.isfinite(float(v))
    if isinstance(v, dict):
        return all(_finite(x) for x in v.values())
    if isinstance(v, (list, tuple, np.ndarray)):
        return all(_finite(x) for x in v)
    return True


def _key(v):
    return json.dumps(v, sort_keys=True, default=float)


def run_case(b, name, how="drive", keys=None):
    """Drive behaviour `name` of backend b; returns a dict of check results. how: "drive" (joints and bodies), "place" (also put a
    thing on its place on another movable tree), "command" (also the type's own command verbs). keys: drive these joints one after
    another, each alone, without going back to the start in between (the keys of a panel: pressed together, power and set point
    change in the same instant, so the set point key meets a device that is still off; up and down cancel out)."""
    m, d, w = b.model, b.data, b.sim
    tname = type(w.behaviors[name]).__name__
    joints, acts, frames = handles(w, name)
    if keys:
        joints, acts = list(keys), []
    if (how == "place") != bool(frames and isinstance(frames[0], tuple)):
        frames = [] if how != "place" else None
    if frames is None:
        return None
    st0 = b.capture()
    for k in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC):
        d.warning[int(k)].number = 0                            # the backend's flag reads the engine's running counts: a case starts clean
    b.unstable = False
    old_hold = b.hold
    ops = [Operator(b, [j], [], frames) for j in keys] if keys else [Operator(b, joints, acts, frames)]
    cur = [ops[0]]

    def hold():
        if old_hold is not None:
            old_hold()
        cur[0]()
    b.hold = hold
    dt = float(m.opt.timestep)
    res = dict(type=tname, binding=name, joints=[m.joint(j).name for j in joints], bodies=[(a[0], m.body(a[1]).name) for a in acts],
               dt=dt, unstable=False, finite=True)
    obs_types = {k: o.type for k, o in w.behaviors[name].observables.items()}
    discrete = [k for k, t in obs_types.items() if t in ("bool", "str")]
    o0, hist, snap, tail0 = None, [], None, None
    try:
        # keys in turn: each key is pressed and let go (bring, far, release); only the last one is also pressed back (a toggle such
        # as power, switched back before the next key, would leave the device off for it)
        seq = [(p, s, o) for k, o in enumerate(ops) for p, s in PHASES[(0 if k == 0 else 1):(None if k == len(ops) - 1 else 4)]]
        for phase, sec, op in seq:
            cur[0] = op
            op.start(phase)
            if phase == "far" and how == "command":
                for v in _verbs(type(w.behaviors[name])):
                    try:
                        w.command(name, v)
                    except Exception:
                        pass
            for i in range(int(round(sec / dt))):
                if phase == PHASES[-1][0] and i == int(round((sec - TAIL) / dt)):
                    tail0 = (m.qpos_spring.copy(), d.qfrc_applied.copy(), d.ctrl.copy())
                if phase == "far" and i == int(round(SNAP_AT / dt)) and op is ops[0]:
                    snap = _roundtrip(b, w, name, op, int(round(SNAP_LEN / dt)))
                b.step()
                if b.unstable or not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                    res["unstable"] = True
                    raise RuntimeError("unstable")
                if i % 10 == 9 or i == int(round(sec / dt)) - 1:
                    ob = _obs(w, name)
                    if not _finite(list(ob.values())):
                        res["finite"] = False
                    hist.append((phase, round(float(d.time), 3), {k: _key(v) for k, v in ob.items()}))
            if phase == "settle":
                o0 = {k: _key(v) for k, v in _obs(w, name).items()}
    except RuntimeError:
        pass
    finally:
        b.hold = old_hold
    driven = _driven(m, d, joints, tail0)
    vend = {m.joint(j).name: float(d.qvel[m.jnt_dofadr[j]]) for j in joints if _bounded(m, j) and j not in driven}
    b.restore(st0)
    later = [h for h in hist if h[0] != "settle"]
    changed = sorted({k for _, _, ob in later for k, v in ob.items() if o0 is not None and v != o0[k]})
    disc_changed = [k for k in changed if obs_types[k] == "bool"]
    t_end = hist[-1][1] if hist else 0.0
    tail = [ob for _, t, ob in later if t > t_end - TAIL]
    drivable = any(p.kind != "time" for p in w.behaviors[name].inputs.values()) or _verbs(type(w.behaviors[name]))
    on = getattr(type(w.behaviors[name]), "fires_on", None)
    res.update(fires=bool([k for k in changed if on is None or k in on]) or not obs_types or not drivable, changed=changed, frames=frames,
               one_way=[k for k in disc_changed if not _returns([ob[k] for _, _, ob in later], o0[k])],
               chatter=sorted({k for k in discrete if len({ob[k] for ob in tail}) > 1}),
               moving={k: v for k, v in vend.items() if abs(v) > VREST},
               snapshot=snap)
    res["ok"] = bool(res["fires"] and not res["chatter"] and not res["moving"] and not res["unstable"]
                     and res["finite"] and snap is not None and all(snap.values()) and abs(dt - 0.001) < 1e-12)
    return res


def _driven(m, d, joints, tail0):
    """The joints a behaviour still drives at the end: their spring's rest position, the force applied on them or the control of an
    actuator on them changed in the stability window (a louvre swinging, a motor running), so they need not be at rest."""
    if tail0 is None:
        return set()
    spring0, frc0, ctrl0 = tail0
    act_ctrl = {}
    for a in range(m.nu):
        if int(m.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT) and d.ctrl[a] != ctrl0[a]:
            act_ctrl[int(m.actuator_trnid[a, 0])] = True
    return {j for j in joints if m.qpos_spring[m.jnt_qposadr[j]] != spring0[m.jnt_qposadr[j]]
            or d.qfrc_applied[m.jnt_dofadr[j]] != frc0[m.jnt_dofadr[j]] or j in act_ctrl}


def _verbs(cls):
    """The command verbs a type's own command() accepts: the strings it compares `verb` with."""
    from roboaide.behaviors.core import Behavior
    if cls.command is Behavior.command:
        return []
    tree = ast.parse(textwrap.dedent(inspect.getsource(cls.command)))
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare) and isinstance(n.left, ast.Name) and n.left.id == "verb":
            for c in n.comparators:
                out += [k.value for k in ast.walk(c) if isinstance(k, ast.Constant) and isinstance(k.value, str)]
    return list(dict.fromkeys(out))


def _returns(seq, v0):
    """Whether a sequence that leaves v0 comes back to it."""
    i = next(i for i, v in enumerate(seq) if v != v0)
    return any(v == v0 for v in seq[i + 1:])


def _roundtrip(b, w, name, op, n):
    """Capture, n steps, restore, the same n steps: public quantities of the behaviour, the whole room's observables and qpos equal."""
    st, ost = b.capture(), op.state()

    def run():
        for _ in range(n):
            b.step()
        return _key(_obs(w, name)), _key(w.observables()), b.data.qpos.copy()
    a = run()
    b.restore(st)
    op.set_state(ost)
    c = run()
    return dict(behaviour=a[0] == c[0], world=a[1] == c[1], qpos=bool(np.array_equal(a[2], c[2])))


# ------------------------------------------------------------------------------------------------ driver
def main(argv):
    lane, only, out = (0, 1), None, None
    if "--lane" in argv:
        i, n = argv[argv.index("--lane") + 1].split("/")
        lane = (int(i), int(n))
    if "--types" in argv:
        only = set(argv[argv.index("--types") + 1].split(","))
    if "--json" in argv:
        out = argv[argv.index("--json") + 1]
    T = types()
    want = [t for k, t in enumerate(sorted(T)) if k % lane[1] == lane[0] and (only is None or t in only)]
    todo, results = set(want), {}
    for label, build in sources():
        if not todo:
            break
        t0 = time.time()
        try:
            b = build()
        except Exception as e:
            print(f"NOTE  source {label} does not build: {type(e).__name__}: {str(e)[:200]}")
            continue
        found = {}
        for row in b.sim.bindings:
            if row["type"] in todo and row["type"] not in found:
                found[row["type"]] = row["name"]
        print(f"NOTE  source {label}: built in {time.time() - t0:.0f} s, {len(found)} of {len(todo)} remaining types", flush=True)
        for t, name in sorted(found.items()):
            t1 = time.time()
            try:
                for how in ("drive", "place", "command"):         # the plain drive first; the others only when it does not fire
                    if how == "command" and not _verbs(T[t]):
                        break
                    got = run_case(b, name, how)
                    if got is not None:
                        r = dict(got, how=how)
                        if r["fires"]:
                            break
                js = handles(b.sim, name)[0]
                if not r["fires"] and len(js) > 1:              # then the keys one at a time, in turn
                    r = dict(run_case(b, name, "drive", keys=js), how="keys in turn")
            except Exception as e:
                r = dict(type=t, binding=name, ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
            r.update(source=label, seconds=round(time.time() - t1, 1))
            results[t] = r
            todo.discard(t)
            print(("PASS" if r["ok"] else "FAIL") + f"  {t} ({label}: {name})  " + json.dumps({k: v for k, v in r.items() if k not in ("type", "binding", "source")}, default=str), flush=True)
        del b
    for t in sorted(todo):
        results[t] = dict(type=t, ok=False, error="no source binds it")
        print(f"FAIL  {t}  no scene opening or task opening binds this type")
    if out:
        json.dump(results, open(out, "w"), indent=1, default=str)
    nf = sum(not r["ok"] for r in results.values())
    print(f"== {len(results)} types, {len(results) - nf} passed, {nf} failed")
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
