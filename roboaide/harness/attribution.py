"""Who did it: attributes changes of state in the world to the robot or to physics, so that a score can say whose work it is. The resident is
a passive body, not a party.

What is tracked ("things"):
  - objects: the displacement and rotation of every free rigid body (MujocoBackend.objects);
  - joints: the change of every hinge and slide joint of the scene (doors, drawers, buttons, the bed's backrest...; the robot's and the
    resident's own joints do not count);
  - state quantities: the scalars (bool, int, float, str) among the public state quantities of the behavior layer ('behavior.key', '@field.key').

Attribution rules. Every 10 ms (5 physics steps) the ledger settles, and each thing that moved during that span gets "who made it move in this
span":
  1. Direct action: during the span the robot touched it (a contact between the robot's own geoms and it), grips it, or wrote its pose directly
     in the robot layer's step (the test stand-in) -> robot.
     Recent touch: touched by a party within 0.2 s before it started moving (a short tap, whose displacement shows only afterwards) also counts
     as direct action.
  2. Driven: a joint driven by an actuator or a behavior (the bed's backrest is driven by a motor of the handset behavior) goes to "the party
     that last changed this actuator or behavior": who last wrote the actuator's control; who last changed the behavior's inputs (button
     joints, body poses, state quantities of other behaviors).
  3. Chain: in contact with something a party is moving in this span (or being its part or its parent) -> that party (the first mover). When
     both parties reach it at the same level, the one that started moving first.
  4. Inertia: nobody touches it in this span, but it is still in its last motion (stopped for less than 0.5 s) -> the last party that acted on
     it in this motion ("who last set it moving"); things attributed by inertia spread further by rule 3.
  5. The rest -> physics (settling, jitter on waking from sleep, sliding off by itself, quantities that drift while nobody touches anything).

State quantities:
  - the behavior received a command from the robot in this span (World.command, called in the robot's step) -> robot;
  - otherwise, its inputs (bound joints, bodies, contact pairs, state quantities of other behaviors) were changed by a party in this span ->
    that party;
  - otherwise, discrete quantities (switches, levels, counts) go to the party that last changed their inputs (the robot flipped the lever, so
    a kettle tripping when it boils is the robot's too); continuous quantities (temperature, amount of water) changing by themselves over time
    go to physics;
  - '@field.key' goes to the party of the behaviors whose state quantities changed within the last 0.2 s (a light turned on -> the
    illuminance changed; a cup tipped over -> water spilled).

Shares: objects are booked by displacement vector: each span's displacement is added under the party of that moment, so the parties' vectors
add up exactly to the total displacement. A party's share = its displacement projected on the direction of the total displacement / the length
of the total displacement (it can be negative: moving the thing back). When the total displacement is too small (< 2 cm), the share of the
path length (rotation included, 0.1 m/rad) is used instead. Joints and numeric state quantities work the same way (in one dimension). Boolean
and string state quantities only record "who changed it last".
"""
import copy

import mujoco
import numpy as np

from roboaide.physics import contacts

AGENTS = ("robot", "physics")
R, P = 0, 1
AG = {"robot": R, "physics": P}
NA = len(AGENTS)

EPS_POS = 2e-4          # m: a thing must move this much from where it was at the last settlement to count as "moved" (jitter below it is not booked)
EPS_ROT = 2e-3          # rad
EPS_SLIDE = 2e-4        # m
EPS_HINGE = 2e-3        # rad
REST_S = 0.5            # s: stopped for this long, the motion is over
TOUCH_MEM_S = 0.2       # s: touched within this long before it started moving, the motion belongs to that touch
FIELD_LAG_S = 0.2       # s: field state quantities (illuminance, wet patches) change a little later than the behaviors
NET_MIN_M = 0.02        # m: when the total displacement is below this, shares go by path length
NET_MIN_RAD = 0.035     # rad: the same for joints (about 2 deg)
ROT_W = 0.1             # m/rad: how many meters a radian of rotation counts for in the path length
MAX_EPISODES = 3000
MAX_TRANSITIONS = 40


def _first_mover(cands):
    """[(order, party)] -> the party that started moving first. On a tie the robot comes first (a fixed order, reproducible)."""
    return min(cands)[1] if cands else None


class Attribution:
    """The attribution ledger of one episode. MujocoBackend feeds it in every physics step (pre / mark / contacts / tick); Episode.begin calls
    start(). All state is in self.s (can be saved)."""

    def __init__(self, b, every_s=0.01):
        from roboaide.behaviors.core import steps_of
        self.b = b
        self._whole = True                          # take the robot's whole state() at the next settlement (tick)
        m = b.model
        self.dt = float(m.opt.timestep)
        self.every = steps_of(every_s, self.dt)        # steps between ticks: every_s of simulated time at any timestep
        human, robotb = set(b.human), set(b.robot_bodies)
        # ---- things: objects first, then joints
        self.names, self.kind = [], []
        self.obj_index, self.joint_index = {}, {}
        for n in b.objects:
            self.obj_index[n] = len(self.names)
            self.names.append(n)
            self.kind.append("object")
        self.n_obj = len(self.names)
        jt = {}
        for j in range(m.njnt):
            if int(m.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_SLIDE), int(mujoco.mjtJoint.mjJNT_HINGE)):
                continue
            bj = int(m.jnt_bodyid[j])
            nm = m.joint(j).name
            if bj in human or bj in robotb or not nm or nm in self.joint_index:
                continue
            jt[j] = len(self.names)
            self.joint_index[nm] = len(self.names)
            self.names.append(nm)
            self.kind.append("joint")
        self.n = len(self.names)
        self.obj_body = np.asarray([b.objects[n]["body"] for n in b.objects], int)
        self.jid = np.asarray(sorted(jt), int)
        self.j_qadr = np.asarray([int(m.jnt_qposadr[j]) for j in self.jid], int)
        self.j_eps = np.asarray([EPS_SLIDE if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_SLIDE) else EPS_HINGE for j in self.jid])
        # ---- body -> innermost thing; a thing's "group" (joints on the same body + the parents above it)
        body_j = {}
        for j in sorted(jt):
            body_j.setdefault(int(m.jnt_bodyid[j]), []).append(jt[j])
        owner = {bb: self.obj_index[nm] for nm, o in b.objects.items() for bb in o["bodies"]}
        self.leaf = np.full(m.nbody, -1, int)
        parent = {}
        for bb in range(1, m.nbody):
            if bb in human or bb in robotb:
                continue
            x = bb
            while x > 0 and x not in body_j:
                x = int(m.body_parentid[x])
            if x > 0:
                self.leaf[bb] = body_j[x][0]
            elif bb in owner:
                self.leaf[bb] = owner[bb]
        for bb, ts in body_j.items():                  # a joint's parent: the nearest body above with a joint, else the object it belongs to
            x = int(m.body_parentid[bb])
            while x > 0 and x not in body_j:
                x = int(m.body_parentid[x])
            par = body_j[x][0] if x > 0 else owner.get(bb, -1)
            for t in ts:
                parent[t] = par
        self.group = {}
        for bb, ts in body_j.items():
            for t in ts:
                g, p = list(ts), parent.get(t, -1)
                while p >= 0:
                    g.append(p)
                    sib = next((v for v in body_j.values() if p in v), [p])
                    g.extend(x for x in sib if x != p)
                    p = parent.get(p, -1)
                self.group[t] = sorted(set(g))
        self.struct = np.asarray([(t, p) for t, p in parent.items() if p >= 0], int).reshape(-1, 2)
        self.grob = np.isin(m.geom_bodyid, list(robotb)) if robotb else np.zeros(m.ngeom, bool)
        self._contact_leaf = np.append(self.leaf, -1)
        self._contact_robot = np.append(self.grob, False)
        # ---- qpos / qvel / ctrl index -> thing
        self.q2t = np.full(m.nq, -1, int)
        self.v2t = np.full(m.nv, -1, int)
        for n, i in self.obj_index.items():
            o = b.objects[n]
            self.q2t[o["qadr"]:o["qadr"] + 7] = i
            self.v2t[o["dadr"]:o["dadr"] + 6] = i
        for j, t in jt.items():
            self.q2t[int(m.jnt_qposadr[j])] = t
            self.v2t[int(m.jnt_dofadr[j])] = t
        self.act2t = {}
        for a in range(m.nu):
            if int(m.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT) and int(m.actuator_trnid[a, 0]) in jt:
                self.act2t[a] = jt[int(m.actuator_trnid[a, 0])]
        self.t2act = {}
        for a, t in self.act2t.items():
            self.t2act.setdefault(t, []).append(a)
        self._wire_behaviours()
        self.on = False
        self.phase = None
        self.wall, self.steps = 0.0, 0                      # wall time the ledger itself spent (s) and steps it booked (performance figures, not saved)
        self._wrap_command()

    # ---------------- inputs and outputs of behaviors -> things ----------------
    def _body_thing(self, name):
        m = self.b.model
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) if isinstance(name, str) else -1
        return int(self.leaf[i]) if i >= 0 else -1

    def _frame_thing(self, sim, t):
        m = self.b.model
        if t in getattr(sim, "frames", {}):
            return self._body_thing(sim.frames[t].get("body"))
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, t) if isinstance(t, str) else -1
        if i >= 0:
            return int(self.leaf[int(m.site_bodyid[i])])
        return self._body_thing(t)

    def _wire_behaviours(self):
        """Reads the binding table of the behavior layer: which things each behavior's inputs fall on (joints, bodies, contact pairs, constraints),
        which behaviors' state quantities it depends on, and which joints its outputs drive."""
        sim, m = self.b.sim, self.b.model
        self.beh_in, self.beh_dep, self.drv = {}, {}, {}
        self.act_beh = {}
        for bd in getattr(sim, "bindings", ()):
            name = bd["name"]
            beh = sim.behaviors.get(name)
            if beh is None:
                continue
            ins, deps = set(), set()
            vals = lambda v: (list(v.values()) if isinstance(v, dict) else list(v) if isinstance(v, (list, tuple)) else [v])
            for r, p in type(beh).inputs.items():
                if r not in bd.get("bind", {}):
                    continue
                targets = vals(bd["bind"][r]) if p.many else [bd["bind"][r]]
                for tg in targets:
                    if p.kind in ("joint_pos", "joint_vel"):
                        ins.add(self.joint_index.get(tg, -1))
                    elif p.kind == "body_pose":
                        ins.add(self._body_thing(tg))
                    elif p.kind == "frame_pose":
                        ins.add(self._frame_thing(sim, tg))
                    elif p.kind == "contact_force" and isinstance(tg, (list, tuple)):
                        ins.update(self._body_thing(x) for x in tg)
                    elif p.kind == "constraint_force":
                        e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, tg)
                        if e >= 0:
                            ins.update((int(self.leaf[m.eq_obj1id[e]]), int(self.leaf[m.eq_obj2id[e]])))
                    elif p.kind == "observable" and isinstance(tg, str) and not tg.startswith("@"):
                        deps.add(tg.rsplit(".", 1)[0])
            self.beh_in[name] = sorted(x for x in ins if x >= 0)
            self.beh_dep[name] = sorted(deps)
            for r, p in type(beh).outputs.items():
                if r not in bd.get("bind", {}):
                    continue
                targets = vals(bd["bind"][r]) if p.many else [bd["bind"][r]]
                for tg in targets:
                    t = -1
                    if p.kind == "actuator_target":
                        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, tg) if isinstance(tg, str) else -1
                        if a >= 0:
                            self.act_beh[a] = name
                            t = self.act2t.get(a, -1)
                    elif p.kind in ("joint_spring", "joint_force", "joint_qpos", "joint_range", "joint_damping", "joint_frictionloss"):
                        t = self.joint_index.get(tg, -1)
                    elif p.kind in ("equality_active", "equality_capture"):
                        e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, tg) if isinstance(tg, str) else -1
                        t = int(self.leaf[m.eq_obj2id[e]]) if e >= 0 else -1
                    if t >= 0:
                        self.drv.setdefault(t, set()).add(name)
        self.drv = {t: sorted(v) for t, v in self.drv.items()}
        # actuators that drive scene joints or are written by behaviors (the robot's own actuators are ignored)
        self.act_scene = np.zeros(m.nu, bool)
        self.act_scene[[a for a in set(self.act2t) | set(self.act_beh)]] = True

    def _wrap_command(self):
        """Records in whose step the discrete commands of the behavior layer (add water, switch...) were sent. Wraps only this World instance's
        method; the behavior layer's code is not changed."""
        sim = self.b.sim
        if not hasattr(sim, "command") or getattr(sim, "_attr_wrapped", False):
            return
        orig = sim.command
        A = self

        def command(name, verb, **kw):
            if A.on:
                A.s["cmd"].append([name, A.phase])
            return orig(name, verb, **kw)
        sim.command = command
        sim._attr_wrapped = True

    # ---------------- start ----------------
    def start(self, t):
        d = self.b.data
        n = self.n
        self.s = dict(
            t0=float(t), k=0,
            anchor_p=d.xpos[self.obj_body].copy() if self.n_obj else np.zeros((0, 3)), anchor_q=d.xquat[self.obj_body].copy() if self.n_obj else np.zeros((0, 4)),
            anchor_j=d.qpos[self.j_qadr].copy(),
            net=np.zeros((n, NA, 3)),               # [thing, party, xyz]; joints use only component 0
            path=np.zeros((n, NA)), rot=np.zeros((n, NA)),
            last_agent=np.full(n, -1, int), last_agent_t=np.full(n, -1e9), first_t=np.full(n, -1.0),
            touch=np.full(n, -1e9),                 # the last time the robot acted on it directly
            act_writer={}, act_writer_t={},         # actuator -> (the party that last wrote its control, the name of the writing behavior)
            ep={}, episodes=[],
            cmd=[], obs_prev={}, obs={}, beh_last={}, beh_recent=[],
            dirR=np.zeros(n, bool), edges=[])
        self.s["hot"] = np.zeros(n, bool)
        self.on = True
        self._whole = True
        self.moved_now = {}
        self._snap()
        self.obs_tick(t, first=True)

    # ---------------- every physics step ----------------
    def _snap(self):
        d = self.b.data
        self._q, self._v, self._c = d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()

    def begin_phase(self, who):
        """who: 'robot' / 'beh' / None. The state before this span is the baseline."""
        self.phase = who
        if who == "beh":  # end_phase checks direct pose and velocity writes only for the robot
            self._c = self.b.data.ctrl.copy()
        else:
            self._snap()

    def end_phase(self):
        """Which things' qpos, qvel and actuator controls this span (robot.step / sim.step) wrote directly."""
        d, s, who = self.b.data, self.s, self.phase
        if who == "robot":
            ch = np.flatnonzero(d.qpos != self._q)
            t = self.q2t[ch]
            t = t[t >= 0]
            dv = np.flatnonzero(d.qvel != self._v)
            t2 = self.v2t[dv]
            t2 = t2[t2 >= 0]
            hit = np.unique(np.concatenate([t, t2]))
            if hit.size:
                s["dirR"][hit] = True
        dc = np.flatnonzero((d.ctrl != self._c) & self.act_scene)
        for a in dc:
            a = int(a)
            if who == "robot":
                s["act_writer"][a] = [R, None]
            elif who == "beh" and a in self.act_beh:
                s["act_writer"][a] = [None, self.act_beh[a]]
        self.phase = None

    def contacts(self):
        """The contacts of this step: which things the robot's own body touched; contacts between things (only those where at least one side
        "is moving", for chain attribution)."""
        s = self.s
        T = contacts.table(self.b.model, self.b.data)
        if not T.n:
            return
        g, bd = T.geom, T.body
        # Table uses -1 for an absent body or a flex geom. The extra last entries map both
        # sentinels without constructing clipped copies or dropping flex-side body evidence.
        from roboaide import acceleration
        native = acceleration.current()
        if native is not None and g.dtype == np.dtype('long'):
            robot = np.asarray(native.robot_sides(g, self._contact_robot.view('u1')), dtype=np.intp)
        else:
            robot = np.flatnonzero(self._contact_robot[g])
        hits, chain = robot.size, s["hot"].any()
        if not (hits or chain):
            return
        if hits:
            opposite = self._contact_leaf[bd.ravel()[robot ^ 1]]
            for x in np.unique(opposite[opposite >= 0]):
                s["dirR"][self.group.get(int(x), [int(x)])] = True
        if chain:
            leaf = self._contact_leaf[bd]
            a, b = leaf[:, 0], leaf[:, 1]
            # Both endpoints must be tracked. Negative indices cannot contribute to the result.
            mk = (a >= 0) & (b >= 0) & (a != b) & (s["hot"][a] | s["hot"][b])
            if mk.any():
                s["edges"].append(leaf[np.flatnonzero(mk)])

    # ---------------- settlement every 10 ms ----------------
    def tick(self, t):
        s, d, b = self.s, self.b.data, self.b
        s["k"] += 1
        # gripped or held: direct action (a real robot layer grasps through contacts and constraints, the stand-in by writing poses; both are
        # added once more here). Only what it holds is read: the line-up layer's _holding() is what its state() gives as "holding", without
        # the rest of the state. The whole state() is still taken once, at the first settlement after start or restore, as it always was:
        # the first state() fills a robot's lazily computed tables (the G1 hand's opening table), whose last bits depend on the pose they
        # are computed in. After that state() changes nothing anyone reads (tests/unit/harness/test_holding_read.py).
        try:
            if self._whole or not hasattr(b.robot, "_holding"):
                held = b.robot.state().get("holding", ())
                self._whole = False
            else:
                held = b.robot._holding()
            for nm in held:
                if nm in self.obj_index:
                    s["dirR"][self.obj_index[nm]] = True
        except Exception:                                       # the robot layer sometimes cannot give its state from a tool thread; next time
            pass
        s["touch"][s["dirR"]] = t
        # things that moved
        mv = np.zeros(self.n, bool)
        if self.n_obj:
            pos, quat = d.xpos[self.obj_body], d.xquat[self.obj_body]
            dp = pos - s["anchor_p"]
            dist = np.linalg.norm(dp, axis=1)
            dot = np.clip(np.abs(np.sum(quat * s["anchor_q"], 1)), 0.0, 1.0)
            ang = 2.0 * np.arccos(dot)
            mv[:self.n_obj] = (dist > EPS_POS) | (ang > EPS_ROT)
        jq = d.qpos[self.j_qadr]
        dj = jq - s["anchor_j"]
        mv[self.n_obj:] = np.abs(dj) > self.j_eps
        s["hot"] = mv | s["dirR"]
        idx = np.flatnonzero(mv)
        cause = {}
        if idx.size:
            cause = self._causes(t, idx, mv)
            for i, c in cause.items():
                i = int(i)
                if i < self.n_obj:
                    v = dp[i]
                    s["net"][i, c] += v
                    s["path"][i, c] += float(np.linalg.norm(v))
                    s["rot"][i, c] += float(ang[i])
                    s["anchor_p"][i], s["anchor_q"][i] = pos[i], quat[i]
                else:
                    k = i - self.n_obj
                    s["net"][i, c, 0] += float(dj[k])
                    s["path"][i, c] += abs(float(dj[k]))
                    s["anchor_j"][k] = jq[k]
                if s["first_t"][i] < 0:
                    s["first_t"][i] = t
                if c != P:
                    s["last_agent"][i], s["last_agent_t"][i] = c, t
                ep = s["ep"].get(i)
                if ep is None:
                    ep = s["ep"][i] = dict(t0=round(t, 3), starter=c, agent=(c if c != P else None), last=t, path=[0.0] * NA,
                                           z0=float(s["anchor_p"][i][2] - (dp[i][2] if i < self.n_obj else 0.0)) if i < self.n_obj else None, vmax=0.0)
                ep["last"] = t
                if c != P:
                    ep["agent"] = c
                ep["path"][c] += float(np.linalg.norm(dp[i])) if i < self.n_obj else abs(float(dj[i - self.n_obj]))
                if i < self.n_obj:
                    ep["vmax"] = max(ep["vmax"], float(dist[i]) / (self.every * self.dt))
        for i in [i for i, ep in s["ep"].items() if t - ep["last"] > REST_S]:
            ep = s["ep"].pop(i)
            rec = dict(thing=self.names[i], kind=self.kind[i], t0=ep["t0"], t1=round(ep["last"], 3), starter=AGENTS[ep["starter"]],
                       last_agent=AGENTS[ep["agent"]] if ep["agent"] is not None else None, path={AGENTS[a]: round(ep["path"][a], 4) for a in range(NA) if ep["path"][a] > 0})
            if i < self.n_obj:
                rec.update(z_drop=round(ep["z0"] - float(d.xpos[self.obj_body[i]][2]), 4), vmax=round(ep["vmax"], 3))
            if len(s["episodes"]) < MAX_EPISODES:
                s["episodes"].append(rec)
        self.moved_now = cause
        self.obs_tick(t, cause=cause)
        s["dirR"][:] = False
        s["edges"] = []
        s["cmd"] = []

    def _beh_cause(self, name, t, seen=None):
        """A behavior's "who last changed its inputs": (time, party) or None. Looks at the things it binds and the behaviors it depends on
        (recursively, one level at a time, guarding against loops)."""
        s = self.s
        seen = seen or set()
        if name in seen:
            return None
        seen.add(name)
        best = None
        for i in self.beh_in.get(name, ()):
            if s["last_agent"][i] >= 0 and (best is None or s["last_agent_t"][i] > best[0]):
                best = (float(s["last_agent_t"][i]), int(s["last_agent"][i]))
        for dep in self.beh_dep.get(name, ()):
            x = s["beh_last"].get(dep)
            if x is not None and (best is None or x[0] > best[0]):
                best = (x[0], x[1])
        x = s["beh_last"].get(name)                     # when a party last changed its own state quantities (a command, a lever)
        if x is not None and (best is None or x[0] > best[0]):
            best = (x[0], x[1])
        return best

    def _driven(self, i, t):
        """A joint driven by an actuator or a behavior: goes to the party that last changed what drives it."""
        s = self.s
        best = None
        for a in self.t2act.get(i, ()):
            w = s["act_writer"].get(a)
            if w is None:
                continue
            if w[0] is not None:
                return w[0]
            x = self._beh_cause(w[1], t)
            if x is not None and (best is None or x[0] > best[0]):
                best = x
        for name in self.drv.get(i, ()):
            x = self._beh_cause(name, t)
            if x is not None and (best is None or x[0] > best[0]):
                best = x
        return None if best is None else best[1]

    def _causes(self, t, idx, mv):
        s = self.s
        cause, prio = {}, {}
        start = lambda i: s["ep"][i]["t0"] if i in s["ep"] else t
        for i in idx:
            i = int(i)
            if s["dirR"][i] or t - s["touch"][i] <= TOUCH_MEM_S:
                cause[i] = R
            elif i >= self.n_obj:
                c = self._driven(i, t)
                if c is not None:
                    cause[i] = c
            if i in cause:
                prio[i] = start(i)
        # Neither pass can propagate anything without a seed. In a settling scene the only motion
        # is often passive: skip the full structural/contact graph, never the per-step evidence.
        if not cause and not any((ep := s["ep"].get(int(i))) is not None and ep["agent"] is not None
                                 and t - ep["last"] <= REST_S for i in idx):
            return dict.fromkeys(idx.tolist(), P)
        # chain: spreads only between things that "are moving in this span"
        ed = [self.struct] + list(s["edges"])
        e = np.concatenate([x for x in ed if len(x)]) if any(len(x) for x in ed) else np.zeros((0, 2), int)
        adj = {}
        if len(e):
            # contacts land on the innermost part (the geoms of a cup lid belong to the "lid joint"), but what really moves may be its parent
            # (the whole cup): both ends are replaced by "itself + parents", and edges join the moving ones
            for a, c in np.unique(e, axis=0).tolist():
                ga = [x for x in self.group.get(a, [a]) if mv[x]]
                gc = [x for x in self.group.get(c, [c]) if mv[x]]
                for x in ga:
                    for y in gc:
                        if x != y:
                            adj.setdefault(x, set()).add(y)
                            adj.setdefault(y, set()).add(x)

        def spread(seeds):
            front = sorted(seeds, key=lambda i: (prio[i], cause[i], i))
            while front:
                nxt = {}
                for i in front:
                    for j in sorted(adj.get(i, ())):
                        if j in cause:
                            continue
                        cand = (prio[i], cause[i])
                        if j not in nxt or cand < nxt[j]:
                            nxt[j] = cand
                for j, (pr, c) in nxt.items():
                    cause[j], prio[j] = c, pr
                front = sorted(nxt, key=lambda i: (prio[i], cause[i], i))
        spread([i for i in cause if cause[i] != P])
        late = []
        for i in idx:                                       # inertia: still in its last motion
            i = int(i)
            if i in cause:
                continue
            ep = s["ep"].get(i)
            if ep is not None and ep["agent"] is not None and t - ep["last"] <= REST_S:
                cause[i], prio[i] = ep["agent"], ep["t0"]
                late.append(i)
        spread(late)
        for i in idx:
            cause.setdefault(int(i), P)
        return cause

    # ---------------- state quantities ----------------
    def obs_tick(self, t, cause=None, first=False):
        s = self.s
        try:
            obs = self.b.sim.observables()
        except Exception:
            return
        prev = s["obs_prev"]
        if first:
            for k, v in obs.items():
                if isinstance(v, (bool, int, float, str)) or v is None:
                    prev[k] = v
            return
        cause = cause or {}
        cmd = {}
        for name, ph in s["cmd"]:
            if ph == "robot":
                cmd.setdefault(name, R)
        changed_field = []
        now_beh = []
        for k, v in obs.items():
            if not (isinstance(v, (bool, int, float, str)) or v is None):
                continue
            pv = prev.get(k, v)
            if k not in prev:
                prev[k] = v
                continue
            if v == pv or (isinstance(v, float) and isinstance(pv, (int, float)) and abs(v - pv) < 1e-9):
                continue
            prev[k] = v
            if k.startswith("@"):
                changed_field.append((k, pv, v))
                continue
            name = k.rsplit(".", 1)[0]
            discrete = not isinstance(v, float)
            c = cmd.get(name)
            if c is None:
                cands = []
                for i in self.beh_in.get(name, ()):
                    if cause.get(i, P) != P:
                        cands.append((s["ep"][i]["t0"] if i in s["ep"] else t, cause[i]))
                for dep in self.beh_dep.get(name, ()):
                    x = s["beh_last"].get(dep)
                    if x is not None and x[0] >= t - 1e-9:
                        cands.append((x[0], x[1]))
                c = _first_mover(cands)
            if c is None and discrete:
                x = self._beh_cause(name, t)
                c = x[1] if x is not None else None
            c = P if c is None else c
            self._record(k, t, c, pv, v)
            if c != P:
                now_beh.append((t, c))
                # when a party last changed this behavior's state quantities (downstream behaviors and fields are attributed by it)
                s["beh_last"][name] = (t, c)
        if now_beh:
            s["beh_recent"].append([t, _first_mover([(0.0, c) for _, c in now_beh])])
        s["beh_recent"] = [x for x in s["beh_recent"] if t - x[0] <= FIELD_LAG_S]
        for k, pv, v in changed_field:
            cands = [(x[0], x[1]) for x in s["beh_recent"]]
            if k.startswith("@liquid."):
                for name in getattr(self.b.sim.fields.get("liquid"), "s", {}).get("c", {}):
                    c = self.b.sim.fields["liquid"].s["c"][name]
                    if c.get("pouring"):
                        x = self._beh_cause(name, t)
                        if x is not None:
                            cands.append(x)
            c = _first_mover(cands)
            self._record(k, t, P if c is None else c, pv, v)

    def _record(self, k, t, c, pv, v):
        led = self.s["obs"]
        r = led.get(k)
        if r is None:
            r = led[k] = dict(first=[round(t, 3), AGENTS[c]], last=None, n=[0] * NA, delta=[0.0] * NA, transitions=[], numeric=isinstance(v, (int, float)) and not isinstance(v, bool))
        r["last"] = [round(t, 3), AGENTS[c], pv, v]
        r["n"][c] += 1
        if r["numeric"] and isinstance(pv, (int, float)) and not isinstance(pv, bool):
            r["delta"][c] += float(v) - float(pv)
        if not isinstance(v, float) and len(r["transitions"]) < MAX_TRANSITIONS:
            r["transitions"].append([round(t, 3), AGENTS[c], pv, v])

    # ---------------- queries (for predicates and grading) ----------------
    def thing(self, kind, name):
        if kind == "object":
            return self.obj_index.get(name)
        if kind == "joint":
            return self.joint_index.get(name)
        return None

    def shares(self, kind, name):
        """{party: share}; None when it never changed. Shares are described at the top of this file."""
        if not self.on:
            return None
        s = self.s
        if kind == "obs":
            r = s["obs"].get(name)
            if r is None:
                return None
            if not r["numeric"]:
                return {a: float(AGENTS[i] == r["last"][1]) for i, a in enumerate(AGENTS)}
            tot = sum(r["delta"])
            if abs(tot) < 1e-9:
                n = sum(r["n"])
                return {a: r["n"][i] / n for i, a in enumerate(AGENTS)} if n else None
            return {a: r["delta"][i] / tot for i, a in enumerate(AGENTS)}
        i = self.thing(kind, name)
        if i is None:
            return None
        path = s["path"][i] + ROT_W * s["rot"][i]
        if path.sum() <= 0:
            return None
        net = s["net"][i]
        D = net.sum(0)
        dd = float(D @ D)
        lim = NET_MIN_M if i < self.n_obj else NET_MIN_RAD
        if dd >= lim * lim:
            return {a: float(net[k] @ D) / dd for k, a in enumerate(AGENTS)}
        return {a: float(path[k] / path.sum()) for k, a in enumerate(AGENTS)}

    def path_shares(self, kind, name):
        """{party: share of the path length} (an object's path includes rotation, 0.1 m/rad; state quantities count changes); None when it never
        changed. Used to credit "keep" milestones (never tipped over)."""
        if not self.on:
            return None
        s = self.s
        if kind == "obs":
            r = s["obs"].get(name)
            n = sum(r["n"]) if r else 0
            return {a: r["n"][i] / n for i, a in enumerate(AGENTS)} if n else None
        i = self.thing(kind, name)
        if i is None:
            return None
        path = s["path"][i] + ROT_W * s["rot"][i]
        tot = float(path.sum())
        return {a: float(path[k]) / tot for k, a in enumerate(AGENTS)} if tot > 0 else None

    def last(self, kind, name):
        """Who changed it last (physics does not count); 'physics' when no party changed it but it moved by itself; None when it never changed."""
        s = self.s
        if kind == "obs":
            r = s["obs"].get(name)
            if r is None:
                return None
            for tr in reversed(r["transitions"]):
                if tr[1] != "physics":
                    return tr[1]
            return r["last"][1]
        i = self.thing(kind, name)
        if i is None or (s["path"][i].sum() + s["rot"][i].sum()) <= 0:
            return None
        return AGENTS[int(s["last_agent"][i])] if s["last_agent"][i] >= 0 else "physics"

    def anyone(self, kind, name, who):
        s = self.s
        k = AG[who]
        if kind == "obs":
            r = s["obs"].get(name)
            return bool(r and r["n"][k] > 0)
        i = self.thing(kind, name)
        return i is not None and (s["path"][i, k] + ROT_W * s["rot"][i, k]) > 1e-9

    # ---------------- report ----------------
    def report(self, watch=(), min_path=0.01):
        """The attribution section of grade.json: for each thing that moved, each party's path, the shares and who acted last; for state
        quantities, how many times each party changed them and the last change; plus a summary."""
        if not self.on:
            return None
        s = self.s
        things = []
        cnt = {a: 0 for a in AGENTS}
        for i in range(self.n):
            path = s["path"][i] + ROT_W * s["rot"][i]
            tot = float(path.sum())
            nm = self.names[i]
            if tot < (min_path if i < self.n_obj else 0.02) and nm not in watch:
                continue
            if tot <= 0:
                continue
            sh = self.shares(self.kind[i], nm) or {}
            row = dict(thing=nm, kind=self.kind[i], path={a: round(float(s["path"][i, k]), 4) for k, a in enumerate(AGENTS)},
                       share={a: round(v, 3) for a, v in sh.items()}, last_agent=self.last(self.kind[i], nm), first_t=round(float(s["first_t"][i]), 3))
            if i < self.n_obj:
                row["rot_rad"] = {a: round(float(s["rot"][i, k]), 3) for k, a in enumerate(AGENTS)}
                row["net_m"] = round(float(np.linalg.norm(s["net"][i].sum(0))), 4)
            else:
                row["net"] = round(float(s["net"][i, :, 0].sum()), 4)
            things.append(row)
            if i < self.n_obj:
                top = max(AGENTS, key=lambda a: float(s["path"][i, AG[a]] + ROT_W * s["rot"][i, AG[a]]))
                cnt[top] += 1
        obs = []
        for k, r in sorted(s["obs"].items()):
            if r["n"][R] or k in watch:
                obs.append(dict(key=k, changes={a: r["n"][i] for i, a in enumerate(AGENTS)}, last=r["last"], transitions=r["transitions"][-8:]))
        rp = lambda a: round(float(s["path"][:self.n_obj, AG[a]].sum()), 3)
        summary = dict(objects_moved_mostly_by=cnt, object_path_m={a: rp(a) for a in AGENTS},
                       obs_changes={a: int(sum(r["n"][AG[a]] for r in s["obs"].values())) for a in AGENTS}, episodes=len(s["episodes"]))
        return dict(summary=summary, things=things, obs=obs, episodes=s["episodes"][-200:])

    # ---------------- save ----------------
    def capture(self):
        return copy.deepcopy(self.s) if self.on else None

    def restore(self, st):
        if st is None:
            self.on = False
            return
        self.s = copy.deepcopy(st)
        for k in ("anchor_p", "anchor_q", "anchor_j", "net", "path", "rot", "last_agent", "last_agent_t", "first_t", "touch"):
            self.s[k] = np.asarray(self.s[k])
        self.s["dirR"] = np.asarray(self.s["dirR"], bool)
        self.s["ep"] = {int(k): v for k, v in self.s["ep"].items()}
        self.s["act_writer"] = {int(k): v for k, v in self.s["act_writer"].items()}
        self.s["hot"] = np.asarray(self.s["hot"], bool)
        self.on = True
        self._whole = True
        self.moved_now = {}
        self._snap()
