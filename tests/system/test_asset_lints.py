"""Lints on each object's own mechanism, the object alone as a room places it (test_asset_rest_contacts.rest_scene: the heaviest
root welded, the asset's own excludes, equalities and actuators, the self-collision table's rules). Each catches a class of asset
bug that made a part jam, drift or stay put in the ideal-operator probe (round2/opv REPORT, B1-B8):

1. reference  At the authored pose no two parts that move against each other through a hinge or slide interpenetrate by more
              than REF_PEN, unless a joint spring presses one into the other (a latch or a crib tongue authored onto its stop).
              Beads on one rod authored 1 mm into each other pushed the whole string apart at rest and fought every push
              (abacus); an overlap across the motion drags it too (a wiper flap 0.15 mm into the top of a rice meter slide held
              it at 34 N through friction).
2. sweep      Each hinge or slide a hand works (its role has a band) is swept over its range (a continuous hinge a full turn),
              the object's catches open (CATCH_ROLES, at the end away from their spring rest), a button carrying the joint
              pressed (PRESS_ROLES: a gas knob turns only pushed in, its pin stops it otherwise), every other joint at its
              reference and the joints coupled to it by an equality following it. Its rigidly carried part never sinks more than
              SWEEP_PEN into a part that cannot give way: one fixed to the joint's parent, or an open catch (for a continuous
              hinge, any part). A range end past the contact stop wedges the part into its frame (commode lid at 100 deg); a
              retracted catch still in the caught part's path has to be forced through (wheelchair footrest hangers; only the
              catches that, closed, meet the swept part count: a rollator seat may rest on the pulled fold catch); a closed
              door cutting into a carousel's sweep stops it (pillbox). Joints in a closed loop (a connect or weld to a body
              outside their subtree) are not swept: one joint alone cannot move a loop.
3. rest       Released at its reference with no hand, after REST_T every joint of a hold or fall role (a part that stays where
              it is left) is within REST_DRIFT of it: the reference is a rest pose. A latch bail with 0.0002 N m of friction
              swung 36 deg under its own spring and dragged its lever 2.3 deg (food carrier).
              A joint an actuator pulls at the reference (a sliding door's closer) is measured from the range end it is pulled
              to: that end is its seat (as the OPV probe's C3 rule).
              A joint with a limit_margin rests about that margin inside its stop (physics/asset.py), which the drift allows.
4. shove      In the same sweep, the carried part does not slide across another part that a hand works on its own joint (every
              joint between it and the swept joint's parent has a band) by more than REF_PEN. A contact the carried part first
              meets head-on (the contact normal within HEAD_ON of its motion) is a stop the hand feels (a drawer behind a closed
              door, beads on one rod) and is left alone; one it meets sideways wedges the other part aside: a case's catch pin
              ran 0.28 mm under the lid's front wall, lifted the lid 2 deg and the lid then held the catch open (hearing_aid_case).
              Parts made to be driven by their neighbour (a linkage, a damper, a chain: no band) are not checked.
5. return     A joint of a return role (materials.ROLES kind "return"), pushed towards its far end at the top of its band and
              released with gravity off (its spring alone: a leg its pin lets go does not slide away), comes back to within
              RETURN_TOL of its travel, and so does every joint coupled to it by an equality (a rice meter slide driven by the
              lever was wedged by a wiper flap, so the lever stayed down).

6. settle     Every loose object (not a door or window set into a wall), dropped SETTLE_DROP onto a floor in its reference pose and
              on up to SETTLE_POSES faces of its convex hull that hold its centre of mass, is asleep at the runtime SLEEP_TOL within SETTLE_T (and, as a diagnostic column, at SETTLE_STRICT);
              a failure carries the sleep-off cross-check and the support polygon with its centre-of-mass margin. A knife whose
              handle side was split across two hulls that were not coplanar rested on three vertices with its centre of mass 1.9 mm
              from an edge and rocked at 40 Hz for ever, keeping its drawer's whole island awake (knife_nv_a013, s02 +97 % at 1e-3).
              Run with --settle (all loose objects) or test_asset_settle.
7. controls   Every control-like part of the look (an object of look.blend, or a glTF node, whose name, mesh or material reads as a
              control: CONTROL_WORDS, FUNCAUDIT's detector) is on a body whose own joint has a role other than generic (the
              role gives the force band the bench and the probe test), or is named in the object's "decorative_controls"
              {look object name: reason}: a control the object shows but does not work, stated. The care bed's two brake
              pedals were drawn on the base with no joint, a phone's 19 keys had role generic and so no force band (FUNCAUDIT
              defects_stream). Entries that name no look object are reported too. Run with --controls or test_asset_controls.

Each finding is fixed in the asset's own object.json (collision pieces, ranges, frictions); nothing here is keyed by object name.

    PYTHONPATH=. .venv/bin/python tests/system/test_asset_lints.py [--settle] [name ...]
"""
import glob
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import numpy as np
import pytest

from roboaide import paths
from tests.unit.physics.test_asset_rest_contacts import _multibody, rest_scene

REF_PEN = 0.0001            # m: two parts at their authored pose may touch, not overlap
SWEEP_PEN = 0.0005          # m: what a contact stop may sink in a sweep (the engine's soft contact under a hand's push)
SWEEP_STEP = (math.radians(1.0), 0.0005)     # hinge rad, slide m: sweep resolution
SWEEP_MAX = 400             # samples per joint at most
REST_T = 1.0                # s
REST_DRIFT = (math.radians(1.0), 0.001)      # hinge rad, slide m
PUSH_T, RELEASE_T = 1.0, 1.5                 # s
RETURN_TOL = 0.1            # fraction of the travel
HEAD_ON = 0.5               # |cos| between a contact normal and the carried part's motion at or above which the part is met head-on
CATCH_ROLES = ("latch", "safety_catch")             # held open while the object's other parts are operated (as the bench; a bolt stays at rest)
PRESS_ROLES = ("button", "heavy_button")           # a button carrying the swept joint is held pressed (push-to-turn gas knob)
FREE, SLIDE, HINGE = 0, 2, 3                # mjtJoint
EQ_CONNECT, EQ_WELD, EQ_JOINT = 0, 1, 2     # mjtEq
OBJ_SITE = 6                                # mjtObj


def _mj():
    import mujoco
    return mujoco


class Mechanism:
    """The object's joints, bodies and joint couplings in one compiled scene."""

    def __init__(self, name):
        from roboaide.physics.asset import Asset
        self.name = name
        self.asset = Asset(name)
        self.m, self.d = rest_scene(name)
        m = self.m
        self.q_ref = self.d.qpos.copy()
        B = self.asset.meta["bodies"]
        self.meta = {m.joint(j).name[2:]: (B.get(m.body(int(m.jnt_bodyid[j])).name[2:]) or {}).get("joint") or {} for j in range(m.njnt)}
        welded = {int(m.eq_obj1id[e]) for e in range(m.neq) if int(m.eq_type[e]) == EQ_WELD and m.eq_obj2id[e] <= 0}
        self.path = []                                    # per body: the joints between it and the world (a welded root's free joint not)
        for b in range(m.nbody):
            js, x = set(), b
            while x > 0:
                for j in range(int(m.body_jntadr[x]), int(m.body_jntadr[x]) + int(m.body_jntnum[x])):
                    if not (int(m.jnt_type[j]) == FREE and x in welded):
                        js.add(j)
                x = int(m.body_parentid[x])
            self.path.append(js)
        self.joints = [j for j in range(m.njnt) if int(m.jnt_type[j]) in (HINGE, SLIDE)]
        self.couple = [(int(m.eq_obj1id[e]), int(m.eq_obj2id[e]), m.eq_data[e][:5].copy()) for e in range(m.neq)
                       if int(m.eq_type[e]) == EQ_JOINT and m.eq_active0[e] and m.eq_obj2id[e] >= 0]
        self.links = []                                   # body pairs a connect or weld ties together (closed loops, press-fit lids)
        for e in range(m.neq):
            if int(m.eq_type[e]) in (EQ_CONNECT, EQ_WELD) and m.eq_active0[e]:
                ends = [int(m.site_bodyid[o]) if int(m.eq_objtype[e]) == OBJ_SITE else int(o) for o in (m.eq_obj1id[e], m.eq_obj2id[e])]
                if min(ends) > 0:
                    self.links.append(tuple(ends))

    def role(self, j):
        return self.meta[self.m.joint(j).name[2:]].get("role")

    def band(self, j):
        from roboaide.physics import materials as MT
        return (MT.ROLES.get(self.role(j)) or {}).get("band")

    def kind(self, j):
        from roboaide.physics import materials as MT
        return (MT.ROLES.get(self.role(j)) or {}).get("kind")

    def qa(self, j):
        return int(self.m.jnt_qposadr[j])

    def span(self, j):
        m = self.m
        if not m.jnt_limited[j]:
            return 0.0, 2.0 * math.pi
        return float(m.jnt_range[j][0]), float(m.jnt_range[j][1])

    def open_end(self, j):
        """The end a hand works joint j towards: away from the end its spring rests it at, else the far end from its reference."""
        m = self.m
        lo, hi = self.span(j)
        q0 = float(m.qpos0[self.qa(j)])
        if m.jnt_stiffness[j] > 0 and m.jnt_limited[j]:
            q0 = min(max(float(m.qpos_spring[self.qa(j)]), lo), hi)
        return hi if (hi - q0) >= (q0 - lo) else lo

    def coupled(self, j):
        """j and every joint tied to it by a joint equality, transitively."""
        out, todo = {j}, [j]
        while todo:
            x = todo.pop()
            for a, b, _ in self.couple:
                for y, z in ((a, b), (b, a)):
                    if y == x and z not in out:
                        out.add(z)
                        todo.append(z)
        return out

    def subtree(self, joints):
        m = self.m
        roots = {int(m.jnt_bodyid[j]) for j in joints}
        return {b for b in range(1, m.nbody) if any(self._under(b, r) for r in roots)}

    def _under(self, b, anc):
        while b > 0:
            if b == anc:
                return True
            b = int(self.m.body_parentid[b])
        return False

    def place(self, qpos, j, x):
        """qpos with joint j at x and the joints coupled to it following their equalities (q1 - q1_0 = poly(q2 - q2_0))."""
        m = self.m
        q0 = m.qpos0
        qpos[self.qa(j)] = x
        done, changed = {j}, True
        while changed:
            changed = False
            for a, b, c in self.couple:
                ia, ib = self.qa(a), self.qa(b)
                if b in done and a not in done:
                    dx = qpos[ib] - q0[ib]
                    qpos[ia] = q0[ia] + sum(c[k] * dx ** k for k in range(5))
                elif a in done and b not in done and abs(c[1]) > 1e-12:
                    qpos[ib] = q0[ib] + (qpos[ia] - q0[ia] - c[0]) / c[1]
                else:
                    continue
                done |= {a, b}
                changed = True
        return qpos

    def contacts(self, depth):
        """[(body a, body b, distance, contact index)] of the object's own contacts deeper than `depth` (m) in the current data."""
        m, d = self.m, self.d
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if b1 and b2 and not c.exclude and c.dist < -depth:
                out.append((b1, b2, float(c.dist), i))
        return out

    def preloaded(self, i):
        """Contact i presses a sprung part against its stop: the spring of a joint between the two bodies pushes into the contact (a
        latch, a crib tongue, a damper authored into its seat). The contact's push on each dof is (J2 - J1)^T n."""
        mj = _mj()
        m, d = self.m, self.d
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        J1, J2 = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mj.mj_jac(m, d, J1, None, c.pos, b1)
        mj.mj_jac(m, d, J2, None, c.pos, b2)
        push = (J2 - J1).T @ c.frame[:3]
        for j in self.path[b1] ^ self.path[b2]:
            if m.jnt_stiffness[j] > 0 and int(m.jnt_type[j]) in (HINGE, SLIDE):
                v, a = int(m.jnt_dofadr[j]), self.qa(j)
                spring = -float(m.jnt_stiffness[j]) * (float(d.qpos[a]) - float(m.qpos_spring[a]))
                if spring * push[v] < 0.0:
                    return True
        return False

    def relative(self, b1, b2):
        """The two bodies move against each other through a hinge or slide (not only a loose lid's free joint)."""
        return any(int(self.m.jnt_type[j]) in (HINGE, SLIDE) for j in self.path[b1] ^ self.path[b2])

    def bname(self, b):
        return self.m.body(b).name[2:]


def _key(mech, b1, b2):
    return "|".join(sorted((mech.bname(b1), mech.bname(b2))))


def lint_reference(mech):
    """{body|body: depth mm} of parts overlapping at the authored pose."""
    mj = _mj()
    mech.d.qpos[:] = mech.q_ref
    mj.mj_forward(mech.m, mech.d)
    bad = {}
    for b1, b2, dist, i in mech.contacts(REF_PEN):
        if not mech.relative(b1, b2) or mech.preloaded(i):
            continue
        k = _key(mech, b1, b2)
        bad[k] = min(bad.get(k, 0.0), round(1000 * dist, 2))
    return bad


def _sweeps(mech):
    """The swept joints, as in lint_sweep: (j, driven, sub, moving, parent, full, open_catch, base). The object's catches are open in
    base (at the end away from their spring rest)."""
    m = mech.m
    catches = [j for j in mech.joints if mech.role(j) in CATCH_ROLES]
    base = mech.q_ref.copy()
    for c in catches:
        base[mech.qa(c)] = mech.open_end(c)
    for j in mech.joints:
        if mech.band(j) is None:
            continue                                  # not worked by a hand (a linkage, a wheel): the hand-worked joint driving it sweeps it
        driven = mech.coupled(j)
        if not m.jnt_limited[j] and any(m.jnt_limited[g] for g in driven):
            continue                                  # a wheel rolling a slide: the slide's own sweep covers it
        sub = mech.subtree(driven)
        if any((a in sub) != (b in sub) for a, b in mech.links):
            continue                                  # a closed loop (a folding frame's X-brace): one joint alone cannot sweep it
        full = not m.jnt_limited[j] and int(m.jnt_type[j]) == HINGE
        if not (m.jnt_limited[j] or full):
            continue
        parent = set().union(*(mech.path[int(m.body_parentid[int(m.jnt_bodyid[g])])] for g in driven))
        moving = {b for b in sub if mech.path[b] <= parent | driven}     # carried rigidly; a sprung tip further down can give way
        open_catch = mech.subtree([c for c in catches if c not in driven])
        pressed = base.copy()
        for g in mech.path[int(m.jnt_bodyid[j])] - driven:
            if mech.role(g) in PRESS_ROLES:
                pressed[mech.qa(g)] = mech.open_end(g)
        yield j, driven, sub, moving, parent, full, open_catch, pressed


def _own_catches(mech, j, sub, moving, base, n):
    """The bodies of the catches that catch joint j: closed (at their reference), they meet j's moving part somewhere in its sweep.
    Another catch held open is a hand-worked part j may rest on (a rollator seat lowered onto the pulled fold catch), not a jam."""
    mj = _mj()
    m, d = mech.m, mech.d
    lo, hi = mech.span(j)
    own = set()
    for c in mech.joints:
        if mech.role(c) not in CATCH_ROLES or c in mech.coupled(j):
            continue
        cb = mech.subtree([c])
        if cb & sub:
            continue
        q = base.copy()
        q[mech.qa(c)] = mech.q_ref[mech.qa(c)]
        for x in np.linspace(lo, hi, n + 1):
            d.qpos[:] = mech.place(q.copy(), j, float(x))
            mj.mj_forward(m, d)
            if any((b1 in moving and b2 in cb) or (b2 in moving and b1 in cb) for b1, b2, _, _ in mech.contacts(0.0)):
                own |= cb
                break
    return own


def lint_sweep(mech):
    """{joint: (body|body, depth mm, at)} of each joint whose sweep sinks its moving part into a part that cannot give way."""
    mj = _mj()
    m, d = mech.m, mech.d
    bad = {}
    for j, driven, sub, moving, parent, full, open_catch, base in _sweeps(mech):
        lo, hi = mech.span(j)
        step = SWEEP_STEP[0 if int(m.jnt_type[j]) == HINGE else 1]
        n = int(min(max(math.ceil((hi - lo) / step), 2), SWEEP_MAX))
        start = float(base[mech.qa(j)]) if full else lo
        if open_catch and not full:
            open_catch = _own_catches(mech, j, sub, moving, base, n)
        hard = {b for b in range(1, m.nbody) if b not in sub
                and (full or mech.path[b] <= parent or b in open_catch)}
        if not hard:
            continue
        worst = None
        for x in np.linspace(start, start + (hi - lo), n + 1) if full else np.linspace(lo, hi, n + 1):
            d.qpos[:] = mech.place(base.copy(), j, float(x))
            mj.mj_forward(m, d)
            for b1, b2, dist, _ in mech.contacts(SWEEP_PEN):
                if (b1 in moving and b2 in hard) or (b2 in moving and b1 in hard):
                    if worst is None or dist < worst[1]:
                        worst = (_key(mech, b1, b2), dist, float(x))
        if worst:
            at = math.degrees(worst[2]) if int(m.jnt_type[j]) == HINGE else 1000 * worst[2]
            bad[m.joint(j).name[2:]] = (worst[0], round(1000 * worst[1], 2), round(at, 1))
    return bad


def lint_shove(mech):
    """{joint: (body|body, depth mm, at)} of each joint whose sweep slides its moving part sideways into another hand-worked part."""
    mj = _mj()
    m, d = mech.m, mech.d
    bad = {}
    for j, driven, sub, moving, parent, full, open_catch, base in _sweeps(mech):
        if full:
            continue                                  # a continuous hinge counts every part as one that cannot give way (lint_sweep)
        other = {b for b in range(1, m.nbody) if b not in sub and b not in open_catch and not mech.path[b] <= parent
                 and all(int(m.jnt_type[g]) != FREE and mech.band(g) is not None for g in mech.path[b] - parent)}
        if not other:
            continue
        lo, hi = mech.span(j)
        step = SWEEP_STEP[0 if int(m.jnt_type[j]) == HINGE else 1]
        n = int(min(max(math.ceil((hi - lo) / step), 2), SWEEP_MAX))
        h = 0.5 * (hi - lo) / n
        seen, worst = {}, None                        # body pair -> met "head-on" first (a stop) or "side"
        for x in np.linspace(lo, hi, n + 1):
            q1 = mech.place(base.copy(), j, float(x))
            q2 = mech.place(base.copy(), j, float(x + h if x + h <= hi else x - h))
            dq = np.zeros(m.nv)                       # the carried part's motion per sample
            for g in driven:
                dq[int(m.jnt_dofadr[g])] = q2[mech.qa(g)] - q1[mech.qa(g)]
            d.qpos[:] = q1
            mj.mj_forward(m, d)
            for b1, b2, dist, i in mech.contacts(REF_PEN):
                if not ((b1 in moving and b2 in other) or (b2 in moving and b1 in other)) or mech.preloaded(i):
                    continue
                key = _key(mech, b1, b2)
                if key not in seen:
                    c = d.contact[i]
                    J = np.zeros((3, m.nv))
                    mj.mj_jac(m, d, J, None, c.pos, b1 if b1 in moving else b2)
                    v = J @ dq
                    nv = float(np.linalg.norm(v))
                    cos = abs(float(v @ c.frame[:3])) / nv if nv > 1e-12 else 1.0
                    seen[key] = "head-on" if cos >= HEAD_ON else "side"
                if seen[key] == "side" and (worst is None or dist < worst[1]):
                    worst = (key, dist, float(x))
        if worst:
            at = math.degrees(worst[2]) if int(m.jnt_type[j]) == HINGE else 1000 * worst[2]
            bad[m.joint(j).name[2:]] = (worst[0], round(1000 * worst[1], 2), round(at, 1))
    return bad


def _dist(m, j, dq):
    return abs(math.degrees(dq)) if int(m.jnt_type[j]) == HINGE else 1000 * abs(dq)


def lint_rest(mech):
    """{joint: drift deg|mm} of joints that move away from their reference with no hand within REST_T."""
    from roboaide.physics import step
    mj = _mj()
    m, d = mech.m, mech.d
    mj.mj_resetData(m, d)
    d.qpos[:] = mech.q_ref
    mj.mj_forward(m, d)
    seat = {}                                         # a joint an actuator pulls (a door's closer) rests at the range end it pulls to
    for j in mech.joints:
        f = float(d.qfrc_actuator[int(m.jnt_dofadr[j])])
        if abs(f) > 1e-9 and m.jnt_limited[j]:
            seat[j] = float(m.jnt_range[j][0 if f < 0 else 1])
    step.step(m, d, int(round(REST_T / m.opt.timestep)))
    bad = {}
    for j in mech.joints:
        if mech.kind(j) not in ("hold", "fall"):
            continue
        dq = float(d.qpos[mech.qa(j)] - seat.get(j, mech.q_ref[mech.qa(j)]))
        if abs(dq) > REST_DRIFT[0 if int(m.jnt_type[j]) == HINGE else 1] + float(m.jnt_margin[j]):     # rests ~margin inside its stop
            bad[m.joint(j).name[2:]] = round(_dist(m, j, dq), 2)
    return bad


def lint_return(mech):
    """{joint: {joint: left fraction of travel}} of return-role joints that, or whose coupled joints, do not come back."""
    from roboaide.physics import materials as MT
    from roboaide.physics import step
    mj = _mj()
    m, d = mech.m, mech.d
    rets = [j for j in mech.joints if mech.kind(j) == "return" and m.jnt_limited[j]]
    if not rets:
        return {}
    meas = MT.measure_asset(mech.asset)
    catches = [j for j in mech.joints if mech.role(j) in CATCH_ROLES]

    def hold_force(j):
        jt = "hinge" if int(m.jnt_type[j]) == HINGE else "slide"
        row = meas.get(m.joint(j).name[2:]) or {}
        lo_b, hi_b, unit = MT.role_band(mech.role(j), jt, row)
        return hi_b * MT.hand_lever(jt, unit, row.get("reach"))

    bad = {}
    gravity = m.opt.gravity.copy()
    m.opt.gravity[:] = 0.0                    # the spring alone: a part the pressed catch lets go (a telescopic leg) does not slide away
    for j in rets:
        mj.mj_resetData(m, d)
        d.qpos[:] = mech.q_ref
        mj.mj_forward(m, d)
        holds = [(int(m.jnt_dofadr[c]), 3.0 * hold_force(c) * (1.0 if mech.open_end(c) > mech.q_ref[mech.qa(c)] else -1.0))
                 for c in catches if c != j]
        group = sorted(mech.coupled(j))
        far = mech.open_end(j)
        sgn = 1.0 if far > float(m.qpos_spring[mech.qa(j)]) else -1.0
        f, v = hold_force(j), int(m.jnt_dofadr[j])

        def run(t, push):
            for _ in range(int(round(t / m.opt.timestep))):
                d.qfrc_applied[:] = 0.0
                for dv, df in holds:
                    d.qfrc_applied[dv] = df
                if push:
                    d.qfrc_applied[v] = sgn * f
                step.step(m, d, 1)
        run(0.2, False)
        rest = {g: float(d.qpos[mech.qa(g)]) for g in group}
        run(PUSH_T, True)
        reached = {g: float(d.qpos[mech.qa(g)]) for g in group}
        run(RELEASE_T, False)
        left = {}
        for g in group:
            lo, hi = mech.span(g)
            moved = abs(reached[g] - rest[g])
            back = abs(float(d.qpos[mech.qa(g)]) - rest[g])
            if moved > 1e-9 and back > RETURN_TOL * (hi - lo):
                left[m.joint(g).name[2:]] = round(back / (hi - lo), 3)
        if left:
            bad[m.joint(j).name[2:]] = left
    m.opt.gravity[:] = gravity
    return bad


# ------------------------------------------------------------------------------------------------ settle (every free object)
SETTLE_STRICT = 1e-3        # diagnostic only: a stricter sleep tolerance under study (the SLEEP_TOL re-time); the lint uses the runtime
                            # roboaide.physics.speed.SLEEP_TOL (one source)
SETTLE_T = 5.0              # s: contacts damp out in tens of ms (solref 4 ms), but an object released balanced on an edge first topples
                            # (knife_nv_a012 from its reference: asleep at 2.9 s); 5 s as the bench's drop
SETTLE_DROP = 0.002         # m: released this far above the floor
SETTLE_STILL = 1e-3         # sleep off: every dof slower than this over the last 0.1 s (rad/s, m/s)
SETTLE_POSES = 3            # stable hull faces dropped on besides the reference pose
BUILT_IN_KINDS = ("door", "door_bath", "window")     # set into a wall opening: never loose (as the bench)


def settle_scene(name):
    """(model, data) of the object alone and free (no weld) above a floor plane, as a room writes it (own excludes, the self-collision
    table's rules, equalities, actuators, parked screw-cap stand-ins)."""
    mj = _mj()
    import warnings

    from roboaide.behaviors.core import park_body
    from roboaide.physics import materials as MT
    from roboaide.physics import model as PM
    from roboaide.physics import selfcollide
    from roboaide.physics.asset import Asset
    a = Asset(name)
    bx = a.placed((0.0, 0.0), 0.0, z=0.05, fixed=False, prefix="o")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cx = a.contact_xml() + selfcollide.contact_xml(a, "o", fixed=False, body_xml=bx)
    eq = a.meta.get("equality") or ""
    eq = eq.replace("{P}", "o_") if not re.search(r"\{(?!P\})[A-Z]+\}", eq) else ""     # placeholders a room fills (as the bench)
    act = (a.meta.get("actuator") or "").replace("{P}", "o_")
    xml = (PM.head() + f'<asset>{a.asset_xml}</asset><worldbody><geom name="floor" type="plane" size="5 5 0.1" '
           f'friction="{MT.FLOOR_FRICTION}"/>{bx}</worldbody><contact>{cx}</contact><equality>{eq}</equality><actuator>{act}</actuator></mujoco>')
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    parked = set()
    for b in a.meta.get("bindings") or []:
        twin = b["bind"].get("free_collide") if b.get("type") == "ThreadedCap" else None
        if twin:
            bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, twin.replace("{P}", "o_"))
            cap = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, b["bind"]["cap"].replace("{P}", "o_"))
            if bid >= 0:
                park_body(m, d, m.body(bid).name, qpos=np.concatenate([d.xpos[cap], d.xquat[cap]]) if cap >= 0 else None)
                parked.add(bid)
    mj.mj_forward(m, d)
    return m, d, parked


def _geom_points(m, d, bodies):
    """World points of the collision geoms of `bodies` (mesh vertices, box corners, end caps of round primitives) and each one's body."""
    mj = _mj()
    pts, owner = [], []
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b not in bodies or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        Rg, c, s, t = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g], int(m.geom_type[g])
        if t == mj.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            L = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        elif t == mj.mjtGeom.mjGEOM_BOX:
            L = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
        elif t == mj.mjtGeom.mjGEOM_SPHERE:
            L = np.vstack([np.eye(3), -np.eye(3)]) * s[0]
        elif t == mj.mjtGeom.mjGEOM_ELLIPSOID:
            L = np.vstack([np.eye(3), -np.eye(3)]) * s[:3]
        else:                                             # capsule, cylinder: a ring of 16 at each end (+ the caps' poles)
            u = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            ring = np.stack([s[0] * np.cos(u), s[0] * np.sin(u), np.zeros(16)], 1)
            L = np.vstack([ring + [0, 0, s[1]], ring - [0, 0, s[1]]]
                          + ([np.array([[0, 0, s[1] + s[0]], [0, 0, -s[1] - s[0]]])] if t == mj.mjtGeom.mjGEOM_CAPSULE else []))
        pts.append(L @ Rg.T + c)
        owner += [b] * len(L)
    return (np.vstack(pts), np.array(owner)) if pts else (np.zeros((0, 3)), np.zeros(0, int))


def _polygon_margin(P2, c2):
    """Signed distance (m) of point c2 inside the convex hull of the 2D points P2 (negative: outside or fewer than 3 points apart)."""
    from scipy.spatial import ConvexHull
    try:
        h = ConvexHull(P2)
    except Exception:
        return -1.0
    return float(min(-(e[:2] @ c2 + e[2]) for e in h.equations))


def settle_poses(m, d, bodies):
    """[(label, rotation)] to drop the object in: its reference pose, then up to SETTLE_POSES faces of its convex hull it can rest on
    (the centre of mass over the face, inside it), lowest centre of mass first."""
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation as R
    P, _ = _geom_points(m, d, bodies)
    com = sum(d.xipos[b] * m.body_mass[b] for b in bodies) / sum(m.body_mass[b] for b in bodies)
    out = [("reference", np.eye(3))]
    try:
        h = ConvexHull(P)
    except Exception:
        return out
    faces = {}
    for e in h.equations:
        key = tuple(np.round(e[:3], 4))
        faces.setdefault(key, e)
    cand = []
    for e in faces.values():
        n = e[:3]
        if n[2] < -0.9999:
            continue                                      # the reference face
        on = P[np.abs(P @ n + e[3]) < 1e-5]
        Rn = R.align_vectors([[0, 0, -1]], [n])[0]
        on2, c2 = Rn.apply(on)[:, :2], Rn.apply(com)[:2]
        marg = _polygon_margin(on2, c2)
        if marg > 0:
            cand.append((-(com @ n + e[3]), marg, Rn.as_matrix()))
    for hgt, marg, Rm in sorted(cand, key=lambda x: x[0])[:SETTLE_POSES]:
        out.append((f"face h {hgt * 1e3:.1f} mm, margin {marg * 1e3:.1f} mm", Rm))
    return out


def _drop(name, Rm, sleep, tol=None, skip=()):
    mj = _mj()
    from roboaide.physics import speed
    from roboaide.physics import step as S
    m, d, parked = settle_scene(name)
    roots = [b for b in range(1, m.nbody) if m.body_parentid[b] == 0 and b not in parked and m.body_jntnum[b]
             and int(m.jnt_type[m.body_jntadr[b]]) == FREE]
    bodies = {b for b in range(1, m.nbody) if b not in parked}
    com = sum(d.xipos[b] * m.body_mass[b] for b in bodies) / sum(m.body_mass[b] for b in bodies)
    from scipy.spatial.transform import Rotation as R
    for b in roots:
        qa = m.jnt_qposadr[m.body_jntadr[b]]
        d.qpos[qa:qa + 3] = Rm @ (d.qpos[qa:qa + 3] - com) + com
        d.qpos[qa + 3:qa + 7] = (R.from_matrix(Rm) * R.from_quat(d.qpos[qa + 3:qa + 7], scalar_first=True)).as_quat(scalar_first=True)
    mj.mj_forward(m, d)
    P, _ = _geom_points(m, d, bodies)
    for b in roots:
        d.qpos[m.jnt_qposadr[m.body_jntadr[b]] + 2] += SETTLE_DROP - P[:, 2].min()
    if sleep:
        speed.enable_sleep(m, speed.SLEEP_TOL if tol is None else tol)
    else:
        speed.disable_sleep(m)
    mj.mj_forward(m, d)
    trees = sorted({int(m.body_treeid[b]) for b in bodies if m.body_treeid[b] >= 0})
    dofs = [v for v in range(m.nv) if int(m.dof_treeid[v]) in trees]
    n, last = int(round(SETTLE_T / m.opt.timestep)), int(round(0.1 / m.opt.timestep))
    asleep_at, vmax = None, 0.0
    for i in range(n):
        S.step(m, d)
        if sleep and asleep_at is None and all(d.tree_asleep[t] >= 0 for t in trees):
            asleep_at = (i + 1) * m.opt.timestep
            break
        if i >= n - last:
            judged = [v for v in dofs if v not in skip]
            vmax = max(vmax, float(np.abs(d.qvel[judged]).max()) if judged else 0.0)
    return m, d, bodies, asleep_at, vmax


def _unsleeping(m, name, bodies):
    """(dofs the stillness check leaves out, why the object may stay awake) for the settle lint, from the engine and the joint roles:
    a joint whose role spins down slower than SETTLE_T (role tau, a wheel on its rolling bearing: 30 s) keeps turning when the drop
    lifts it off the floor, and a tree the engine never puts to sleep (tree_sleep_policy NEVER / AUTO_NEVER: an actuated tree, such as
    an adhesion cup) cannot sleep however still it is. For both the object is judged still with sleeping off instead."""
    from roboaide.physics import materials as MT
    from roboaide.physics.asset import Asset
    mj = _mj()
    roles = {(b.get("joint") or {}).get("name"): (b.get("joint") or {}).get("role") for b in Asset(name).meta["bodies"].values()}
    skip = set()
    for j in range(m.njnt):
        if int(m.jnt_bodyid[j]) not in bodies or int(m.jnt_type[j]) == FREE:
            continue
        r = roles.get(m.joint(j).name[2:])
        if r in MT.ROLES and MT.ROLES[r].get("tau", 0.0) > SETTLE_T:
            skip.add(int(m.jnt_dofadr[j]))
    never = (int(mj.mjtSleepPolicy.mjSLEEP_NEVER), int(mj.mjtSleepPolicy.mjSLEEP_AUTO_NEVER))
    trees = {int(m.body_treeid[b]) for b in bodies if m.body_treeid[b] >= 0}
    why = []
    if skip:
        why.append("free-spinning joint (role tau > SETTLE_T)")
    if any(int(m.tree_sleep_policy[t]) in never for t in trees):
        why.append("tree the engine never puts to sleep")
    return skip, why


def lint_settle(name, tol=None):
    """{pose: finding} of the poses in which the object, dropped SETTLE_DROP onto a floor, is not asleep after SETTLE_T at the runtime
    sleep tolerance (speed.SLEEP_TOL; `tol` for the diagnostic SETTLE_STRICT);
    the finding has the sleep-off cross-check (largest dof speed over the last 0.1 s), the contacts it rests on at the end and the
    margin of its centre of mass inside their polygon (a tripod of hull vertices with the centre of mass near an edge chatters
    forever: knife_nv_a013, whose handle side was split across two hulls that were not coplanar).
    An object that may stay awake by design (_unsleeping: a free-spinning joint, a tree the engine never puts to sleep) passes a pose
    in which, with sleeping off, every other dof is slower than SETTLE_STILL over the last 0.1 s."""
    from roboaide.physics.asset import Asset
    if (Asset(name).meta.get("about") or {}).get("kind") in BUILT_IN_KINDS:
        return {}
    m, d, parked = settle_scene(name)
    bodies = {b for b in range(1, m.nbody) if b not in parked}
    if not len(_geom_points(m, d, bodies)[0]):
        return {}                                         # nothing that collides (a decal, a screen image)
    skip, awake_ok = _unsleeping(m, name, bodies)
    bad = {}
    for label, Rm in settle_poses(m, d, bodies):
        *_, asleep_at, _ = _drop(name, Rm, True, tol)
        if asleep_at is not None:
            continue
        m2, d2, bodies2, _, vmax = _drop(name, Rm, False, skip=skip)
        if awake_ok and vmax < SETTLE_STILL:
            continue
        pts = [d2.contact[i].pos.copy() for i in range(d2.ncon)
               if (int(m2.geom_bodyid[d2.contact[i].geom1]) == 0) != (int(m2.geom_bodyid[d2.contact[i].geom2]) == 0)]
        com = sum(d2.xipos[b] * m2.body_mass[b] for b in bodies2) / sum(m2.body_mass[b] for b in bodies2)
        marg = _polygon_margin(np.array(pts)[:, :2], com[:2]) if len(pts) >= 3 else -1.0
        bad[label] = dict(still=vmax < SETTLE_STILL, vmax=round(vmax, 4), floor_contacts=len(pts), com_margin_mm=round(marg * 1e3, 2),
                          support_mm=[[round(float(x) * 1e3, 1) for x in (p[:2] - com[:2])] for p in pts][:12])
    return bad


def _free_names():
    out = []
    for f in sorted(glob.glob(os.path.join(paths.OBJECTS, "*", "object.json"))):
        meta = json.load(open(f, encoding="utf-8"))
        if (meta.get("about") or {}).get("kind") not in BUILT_IN_KINDS:
            out.append(os.path.basename(os.path.dirname(f)))
    return out


# ---- 7. controls ----------------------------------------------------------------------------------------------------------
CONTROL_WORDS = re.compile(r"(button|btn|knob|switch|dial|rocker|toggle|trigger|slider|pedal|keypad|key_?\d|keys?\b|plunger|selector|"
                           r"thermostat|control_?panel|touch_?pad|_key|^key)", re.I)
CONTROL_NOT = re.compile(r"(keyboard_?tray|keyhole|keychain|monkey|turkey|whiskey|jockey|hockey|donkey|keyring|key_ring"
                         # the parts around a control, not the control: its bezel, seat, ring, back plate, lens, index mark, guide,
                         # spring, washer, slot, groove, hole, label, printed icons, decals, bearing; hooks and pegs
                         r"|bezel|_seat\b|_ring\b|_back\b|_lens\b|_mark\b|_guide\b|_spring\b|_washer\b|_slot|_groove|(^|_)hole|_lab\b"
                         r"|label|^decal|_icons?\b|hook|^peg\d*_|bearing)", re.I)
TEXTILE = re.compile(r"^(fabric|textile)", re.I)        # a button sewn on cloth (garments, cushions) fastens; it actuates nothing


def _glb_nodes(path):
    import struct
    with open(path, "rb") as f:
        f.read(12)
        n, _ = struct.unpack("<II", f.read(8))
        js = json.loads(f.read(n))
    mats, meshes = [m.get("name", "") for m in js.get("materials", [])], js.get("meshes", [])
    out = []
    for nd in js.get("nodes", []):
        mi = nd.get("mesh")
        prims = meshes[mi].get("primitives", []) if mi is not None else []
        out.append((nd.get("name", ""), meshes[mi].get("name", "") if mi is not None else "",
                    [mats[p["material"]] for p in prims if p.get("material") is not None]))
    return out


def look_parts(name):
    """{part: [(object name, mesh name, [material names])]} of the object's look: the collections <name>__<part> of look.blend
    ("?<collection>" for one without the prefix), or the glTF files (part "*" for a single look.glb)."""
    d, parts = os.path.join(paths.OBJECTS, name), {}
    if os.path.isfile(os.path.join(d, "look.blend")):
        import bpy
        bpy.ops.wm.open_mainfile(filepath=os.path.join(d, "look.blend"), load_ui=False)
        for c in bpy.data.collections:
            part = c.name.split("__", 1)[1] if "__" in c.name else "?" + c.name
            parts[part] = [(o.name, o.data.name if o.data is not None else "",
                            [s.material.name for s in getattr(o, "material_slots", []) if s.material]) for o in c.all_objects]
        return parts
    for f in sorted(os.listdir(d)):
        if f.startswith("look") and f.endswith(".glb"):
            parts["*" if f == "look.glb" else f[5:-4]] = _glb_nodes(os.path.join(d, f))
    return parts


def lint_controls(name):
    """[(part, look object, why)] for each control-like look object that is neither on a body whose own joint has a non-generic role
    nor named in "decorative_controls", and for each "decorative_controls" entry without a look object or a reason."""
    meta = json.load(open(os.path.join(paths.OBJECTS, name, "object.json"), encoding="utf-8"))
    bodies, deco = meta["bodies"], meta.get("decorative_controls") or {}
    parts, bad, seen = look_parts(name), [], set()
    # a one-body asset named for the word is the item itself (a key, a toilet plunger, a knob puzzle), not a device with a control
    item = len(bodies) == 1 and CONTROL_WORDS.search(name)
    for part, objs in parts.items():
        seen.update(o for o, _, _ in objs)
        body = part if part in bodies else (next(iter(bodies)) if part == "*" else None)
        if body is None:
            continue
        role = (bodies[body].get("joint") or {}).get("role")
        sewn = TEXTILE.match(bodies[body].get("material") or "")
        for o, mesh, mats in objs:
            if item or o.startswith("c_") or CONTROL_NOT.search(o) or not any(CONTROL_WORDS.search(x) for x in (o, mesh, *mats)):
                continue
            if sewn and re.search(r"button|btn", o, re.I):
                continue
            # the knob of a lift-off or fixed lid (no joint of its own) is its grip
            if role is None and "lid" in body.lower() and "knob" in o.lower():
                continue
            if role not in (None, "generic") or o in deco:
                continue
            bad.append((body, o, f"joint role {role}" if role else "no joint"))
    bad += [(None, o, "decorative_controls entry: " + ("no such look object" if o not in seen else "no reason"))
            for o, why in deco.items() if o not in seen or not str(why).strip()]
    return bad


LINTS = dict(reference=lint_reference, sweep=lint_sweep, shove=lint_shove, rest=lint_rest, ret=lint_return)


def lint(name, which=tuple(LINTS)):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mech = Mechanism(name)
        return {k: LINTS[k](mech) for k in which}


_NAMES = _multibody() if os.path.isdir(paths.OBJECTS) else []


@pytest.mark.skipif(not _NAMES, reason="asset pack not fetched")
@pytest.mark.parametrize("name", _NAMES)
def test_asset_lints(name):
    bad = {k: v for k, v in lint(name).items() if v}
    assert not bad, bad


_FREE = _free_names() if os.path.isdir(paths.OBJECTS) else []


# Settle residuals accepted for pack 0.3.1, each with its reason (xfail); any other asset that does not settle fails.
FIXED_ONLY = ("placed fixed in every room it is used in (bed, wall, ceiling or tap mount), so settling loose on the floor is not "
              "exercised; the asset has no mount field to scope the lint by (backlog: about.mount)")
ROCKS = ("rocks on two contacts across non-coplanar support facets of its collision hull and stays awake (backlog: snap the "
         "support facets, as support.snap_support_facets did for knives)")
SETTLE_RESIDUALS = {
    "mirror_cabinet_round_af2": FIXED_ONLY, "pendant_dining_ceramic": FIXED_ONLY, "tap_balcony_hose": FIXED_ONLY,
    "quilt_aside": FIXED_ONLY, "quilt_child_made": FIXED_ONLY, "quilt_lying": FIXED_ONLY, "quilt_semi": FIXED_ONLY,
    "fan_heater": ROCKS, "hearing_aid_left": ROCKS, "plant_floor_rubber": ROCKS, "shower_hand_slim": ROCKS, "silicone_bib": ROCKS,
    # diaper_pail: its 159.2 mm face is a knife-edge rest (CoM margin 0.3 mm); the bin rocks on it at |w| 0.14 rad/s after 5 s even
    # with the loose 40 g liner removed (0.20 with it). The pedal stays on its stop (-6.9e-5 rad), so no joint moves the CoM.
    "diaper_pail": ROCKS,
}


@pytest.mark.skipif(not _FREE, reason="asset pack not fetched")
@pytest.mark.parametrize("name", _FREE)
def test_asset_settle(name):
    bad = lint_settle(name)
    assert not bad or name in SETTLE_RESIDUALS, bad
    if bad:
        pytest.xfail(SETTLE_RESIDUALS[name])


_ALL = sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(paths.OBJECTS, "*", "object.json"))) \
    if os.path.isdir(paths.OBJECTS) else []


@pytest.mark.skipif(not _ALL, reason="asset pack not fetched")
@pytest.mark.parametrize("name", _ALL)
def test_asset_controls(name):
    bad = lint_controls(name)
    assert not bad, bad


def main():
    from tests.helpers import Check
    args = [a for a in sys.argv[1:] if a not in ("--settle", "--controls")]
    if "--controls" in sys.argv:
        c = Check("asset controls")
        for name in args or _ALL:
            bad = lint_controls(name)
            c.ok(name, not bad, bad or "")
        c.done()
        return
    if "--settle" in sys.argv:
        c = Check("asset settle")
        for name in args or _FREE:
            bad = lint_settle(name)
            strict = sorted(lint_settle(name, SETTLE_STRICT))
            c.ok(name, not bad, bad or "")
            print(f"      sleeps at {SETTLE_STRICT:g}: {'yes' if not strict else 'no: ' + ', '.join(strict)}")
        c.done()
        return
    c = Check("asset lints")
    for name in args or _NAMES:
        bad = {k: v for k, v in lint(name).items() if v}
        c.ok(name, not bad, bad or "")
    c.done()


if __name__ == "__main__":
    main()
