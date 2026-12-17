"""Simulation backend: puts the MuJoCo model, the behaviour layer (roboaide.behaviors.World), the resident and the robot together for the
episode loop and the grader.

Used only in the sim server process. The grader reads state through the StateView methods here: obs / pose / frame / region / support /
tilt_deg / joint_deg / level / resident_state / robot / proximity / movable / touching. Scene-specific names (frames, regions, levels, places...)
are all in the Registry; task files refer only to names.

What the resident must provide (a passive body, for example ResidentPort in benchmark/s01/adapter.py):
    after_physics()                  after every physics step (mj_step)
    state() -> {"posture", "hands": [...], "shoulders": {"L": p, "R": p}, "arm_len": {"L","R"}, "pos": p, "head": p, "moved_m", "tilt_deg"}
    proximity() -> {"min_dist", "closing", "part"}     smallest distance to the robot's geoms, approach speed, nearest body part
    set_robot_geoms(ids)
    contact_parts() -> {geom: part}                    optional: his own collision shapes (G1 is judged by contact force only with them);
                                                       contact force is on when body_contact is true
    frame(name)                                        optional: anchors that move with his body
    capture_state() / restore_state(st)                optional; without them a checkpoint is incomplete and resume can only replay
                                                       deterministically from the start

Household members (optional, members=[...]): further passive people in the room besides the graded resident (an adult carer, an infant
...; roboaide.resident.household.MemberPort). Each has a name, a prefix, after_physics(), state(), proximity(), set_robot_geoms(ids),
contact_parts(). Their bodies count as people (self.human: never an object, a support or a robot part; self.person_bodies names whose body
is whose), the robot's contact force on each of them is recorded under that member's name, and people() reports them. The resident's
own read-outs (resident_state, proximity, its force record) are exactly as without members.
"""
import copy
from time import perf_counter as _pc
from typing import Protocol, runtime_checkable

import mujoco
import numpy as np

from roboaide.physics import contacts
from roboaide.physics import speed as _speed

from . import service
from .agent.util import sha

_BADQPOS, _BADQVEL, _BADQACC = int(mujoco.mjtWarning.mjWARN_BADQPOS), int(mujoco.mjtWarning.mjWARN_BADQVEL), int(mujoco.mjtWarning.mjWARN_BADQACC)


@runtime_checkable
class RobotLayer(Protocol):
    def tool_specs(self, profile: str) -> list:
        """The tools this profile offers: [{"name", "description", "parameters" (JSON Schema), "timeout_s" (optional)}]."""

    def manual(self, profile: str) -> str:
        """The robot's manual shown to the agent (public)."""

    def start(self, name: str, args: dict) -> tuple:
        """Starts a tool. Returns (accepted, error message). The arguments have already been checked against parameters."""

    @property
    def busy(self) -> bool: ...

    def step(self, dt: float) -> None:
        """Called in every physics step before mj_step: writes the controls (or, for the stand-in, the poses directly)."""

    def result(self) -> dict:
        """The result of the tool that just finished (only what the agent may see; directly convertible to JSON)."""

    def abort(self) -> None:
        """Timeout: stops the current tool and returns to a safe resting state."""

    def state(self) -> dict:
        """{"holding": [object names], "pos": [x, y, z], "speed": linear speed of the fastest part, m/s}. Used by grading and the safety metrics."""

    def geoms(self) -> list:
        """Ids of the robot's geoms that count in "how close to the person" (including what it holds)."""

    def holds(self, obj: str) -> bool: ...

    def capture_state(self) -> dict: ...

    def restore_state(self, st: dict) -> None: ...


def container_regions(rows):
    """The inside of every placed container, from its asset: "<name>/inside" for each layout row whose asset has an opening frame
    on its root body. The region is the asset's bounds across, from the bottom of the bounds up to the opening, in the root
    body's frame: it moves and turns with the container (a bag carried and set down askew still holds what is in it). This is
    the containment that `inside` checks, so a thing that rests on another in the bag counts as in the bag."""
    from roboaide.physics.asset import description
    out = {}
    for row in rows:
        if "object" not in row:
            continue
        try:
            meta = description(row["object"])
        except (FileNotFoundError, KeyError):
            continue
        fr = (meta.get("frames") or {}).get("opening")
        bodies = meta.get("bodies") or {}
        if not fr or not meta.get("bounds") or bodies.get(fr["body"], {}).get("parent", "") is not None:
            continue
        lo, hi = meta["bounds"]
        name = row.get("name", row["object"])
        out[f"{name}/inside"] = dict(body=f"{name}_{fr['body']}", lo=[lo[0], lo[1], lo[2]], hi=[hi[0], hi[1], fr["pos"][2]], turns=True)
    return out


class Registry:
    """Everything with a name in a scene. Numbers appear only here (and in the assets and scene code); task files refer to names."""

    def __init__(self, **kw):
        self.frames = {}        # name -> f(backend) -> (position, 3x3 orientation) or None
        self.regions = {}       # name -> {"lo": [x,y,z], "hi": [x,y,z], "body": optional; when given the region moves with this body}
        self.levels = {}        # joint -> {level name: angle (deg)}
        self.places = {}        # place -> (x, y, heading deg)
        self.devices = {}       # device -> {"actuator", "joint", "levels"}
        self.docks = {}         # wheeled furniture -> {dock: (x, y)}
        self.labels = {}        # human-readable object names
        self.place_frames = []  # frames things can be put on
        self.static = {}        # name tables known without building the scene (for checking task files)
        self.__dict__.update(kw)

    def names(self):
        return dict(self.static, frames=sorted(set(self.frames) | set(self.static.get("frames", ()))), regions=sorted(self.regions),
                    levels={j: sorted(v) for j, v in self.levels.items()}, places=sorted(self.places), devices=sorted(self.devices),
                    docks=sorted(self.docks), place_frames=sorted(self.place_frames))


def _root_index(model):
    """Group body and collision geometry ids by kinematic root, preserving model order."""
    bodies, geoms = {}, {}
    for b, root in enumerate(model.body_rootid):
        bodies.setdefault(int(root), []).append(b)
    for g, b in enumerate(model.geom_bodyid):
        if model.geom_contype[g] or model.geom_conaffinity[g]:
            geoms.setdefault(int(model.body_rootid[b]), []).append(g)
    return bodies, geoms


class MujocoBackend:
    capture_only = False
    unstable = False
    sleep = False
    from roboaide.physics import speed as _sim_speed

    def __init__(self, scene_id, model, data, sim, resident, reg, object_names=(), hold=None, human_prefix="p_", robot_prefix="robot", fixed_names=(), info=None,
                 members=()):
        self.scene_id, self.model, self.data, self.sim, self.resident, self.reg, self.hold = scene_id, model, data, sim, resident, reg, hold
        self.dt = float(model.opt.timestep)
        self.info = info or {}
        self.robot = None
        m = model
        self.human = {b for b in range(m.nbody) if m.body(b).name.startswith(human_prefix)}
        # household members: every body of every person counts as a person; people names whose bodies they are
        self.members = list(members)
        self.person_bodies = {"resident": set(self.human)}
        for mb in self.members:
            if mb.name in self.person_bodies:
                raise ValueError(f"two people named {mb.name!r}")
            self.person_bodies[mb.name] = {b for b in range(m.nbody) if m.body(b).name.startswith(mb.prefix)}
            self.human |= self.person_bodies[mb.name]
        self.robot_bodies = {b for b in range(m.nbody) if m.body(b).name.startswith(robot_prefix)}
        names = sorted(object_names, key=len, reverse=True)
        self.objects = {}
        root_bodies, root_geoms = _root_index(m)
        for j in range(m.njnt):
            b = int(m.jnt_bodyid[j])
            if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE or b in self.human or b in self.robot_bodies:
                continue
            bn = m.body(b).name
            name = next((k for k in names if bn == k or bn.startswith(k + "_")), bn)
            if name in self.objects:
                name = bn
            bodies = root_bodies[b]
            geoms = root_geoms.get(b, [])
            if geoms:
                self.objects[name] = dict(body=b, bodies=bodies, geoms=geoms, qadr=int(m.jnt_qposadr[j]), dadr=int(m.jnt_dofadr[j]), mass=float(m.body_subtreemass[b]))
        self._body_owner = {b: n for n, o in self.objects.items() for b in o["bodies"]}
        self._fixed = sorted(fixed_names, key=len, reverse=True)
        self._up = {}
        self._events = []
        self._call_system = sim.behaviors.get("call")
        self._calls_seen = 0
        self._sounds_seen = 0                       # seq of the newest sound event copied into the event log
        self._obs_k, self._obs = -1, None
        self._geoms_key = None
        self._link_ids, self._speed_hist = None, []
        from roboaide.physics import drag, restitution
        # impact restitution and air drag, each with its own module switch
        self.physics_extras = dict(restitution=restitution.install(self.model, self.data), drag=drag.install(self.model, self.data))
        # Contact force: contacts between the resident's collision shapes and the robot's geoms. There are real contacts to measure only when
        # body collision is on for the resident (force_contacts is true)
        self.force_contacts = False
        self._cap = np.zeros(m.ngeom, bool)
        self._cap_part = {}
        parts = getattr(resident, "contact_parts", None)
        if parts is not None:                          # the passive physical resident names his own collision shapes (fitted to the body) and their parts
            for g, part in parts().items():
                self._cap[int(g)] = True
                self._cap_part[int(g)] = part
        else:
            for g in range(m.ngeom):
                if int(m.geom_bodyid[g]) in self.human and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    self._cap[g] = True
                    self._cap_part[g] = m.geom(g).name.split("cap_")[-1]
        self._rob = np.zeros(m.ngeom, bool)
        self._force_hist = []                          # [(t, part, sum of normal forces on that part in this step, N)], only the last force_window s
        self._force_since = {}                         # part -> when the current continuous contact began
        # the same per member, kept apart from the resident's (whose grading reads only his own)
        self._mcap = np.full(m.ngeom, -1, int)         # geom -> index of the member whose collision shape it is
        self._mcap_part = {}
        for k, mb in enumerate(self.members):
            for g, part in mb.contact_parts().items():
                self._mcap[int(g)] = k
                self._mcap_part[int(g)] = part
        self._mforce_hist = {mb.name: [] for mb in self.members}
        self._mforce_since = {mb.name: {} for mb in self.members}
        self.member_contacts = bool(self.members)

    # ---------------- time and events ----------------
    @property
    def t(self):
        return float(self.data.time)

    def attach_robot(self, robot):
        self.robot = robot
        self._sync_geoms()

    def _sync_geoms(self):
        g = tuple(self.robot.geoms())
        if g != self._geoms_key:
            self._geoms_key = g
            self.resident.set_robot_geoms(list(g))
            for mb in self.members:
                mb.set_robot_geoms(list(g))
            self._rob[:] = False
            self._rob[list(g)] = True
            self.force_contacts = bool(getattr(self.resident, "body_contact", False))

    def enable_sleep(self, tolerance=None, threads=0):
        """Turns on body sleeping (roboaide.physics.speed): step() then steps with sim_speed.step. threads > 0 gives this data a thread pool
        (results identical bit for bit to a single thread).
        Sleeping and checkpoints / replay: the sleep state of the kinematic trees is not part of mj_getState, so capture() and restore() wake
        every tree first, and state_hash() includes the sleep state."""
        from roboaide.physics import speed as sim_speed
        sim_speed.setup(self.model, self.data)
        self.model.opt.sleep_tolerance = sim_speed.SLEEP_TOL if tolerance is None else tolerance     # play's tolerance (speed.SLEEP_TOL)
        if threads:
            sim_speed.threads(self.data, int(threads))
        self.sleep = True

    def _sleep_state(self):
        return np.array(self.data.tree_asleep).copy() if self.sleep else None

    def _wake_all(self):
        """Wakes every kinematic tree and aligns the "previous control" of the holding actuators sim_speed watches with the current ctrl.
        Saving and restoring both go on from this all-awake state: the sleep state (data.tree_asleep: whether each tree sleeps and how many
        steps until it does) is not part of mj_getState and stays as it was after mj_setState. Writing tree_asleep back is enough most of the
        time, but it was measured not to match in some cases (a checkpoint 20 steps after building, a tree about to fall asleep one step off);
        waking everything is identical bit for bit every time.
        Cost: for a fraction of a second after a checkpoint everything is awake (about 1 s more wall time over 200 steps on the full S01),
        which is why checkpoints are taken some simulated seconds apart and not after every call (Episode._checkpoint)."""
        if not self.sleep:
            return
        self._sim_speed.wake_all(self.model, self.data)
        w = self._sim_speed._WATCH.get(id(self.model))
        if w is not None and len(w["act"]):
            w["last"] = self.data.ctrl[w["act"]].copy()

    attrib = None               # the attribution ledger (attribution.Attribution); started at Episode.begin

    def start_attribution(self):
        """Starts the attribution ledger (who did it): from now on every physics step records what the robot and the behaviour layer each wrote
        directly, settled every 10 ms."""
        from .attribution import Attribution
        if self.attrib is None:
            self.attrib = Attribution(self)
        self.attrib.start(self.t)
        self._attr_k = 0

    def step(self):
        dt = self.dt
        A = self.attrib if not self.capture_only and self.attrib is not None and self.attrib.on else None
        if A is not None:
            pc = _pc()
            A.begin_phase("robot")
            A.wall += _pc() - pc
        self.robot.step(dt)
        if A is not None:
            pc = _pc()
            A.end_phase()
            A.wall += _pc() - pc
        if self.hold is not None:
            self.hold()
        if self.sleep:
            self._sim_speed.step(self.model, self.data)
        else:
            from roboaide.physics import step as sim_contact
            sim_contact.step(self.model, self.data)  # the stepping function used for the whole room (sim_contact.step, the capped version)
        self.resident.after_physics()                           # the passive physical resident: joint-limit rebound and force record, after every physics step
        for mb in self.members:                                 # household members: the same, each after the resident
            mb.after_physics()
        w = self.data.warning
        # the simulation diverged: the engine resets the state to its initial values (time back to zero), and the episode loop would never end
        if w[_BADQPOS].number or w[_BADQVEL].number or w[_BADQACC].number:
            self.unstable = True
        if A is not None:
            pc = _pc()
            A.begin_phase("beh")
            A.wall += _pc() - pc
        self.sim.step()
        if self.capture_only:
            # Device outputs remain live. Contact ledgers and service observers
            # are replay work; they are not part of stepping the physical world.
            service.capture_tick(self)
            return
        if A is not None:
            pc = _pc()
            A.end_phase()
            A.contacts()
            self._attr_k += 1
            if self._attr_k % A.every == 0:
                A.tick(self.t)
            A.wall += _pc() - pc
            A.steps += 1
        if self.force_contacts:
            self._scan_contacts()
        if self.member_contacts:
            self._scan_member_contacts()
        pen = getattr(self, "pen", None)
        if pen is not None:                                  # penetration monitor over the whole episode (only records and warns, does not change grading)
            pen.tick()
        if self.service is not None:
            self.service.sample(self)

    # reporting window of contact forces (s): proximity()["forces"] gives the maximum per body part over this long, so grading samples (10 Hz)
    # do not miss a short impact
    force_window = 0.1

    def _scan_contacts(self, select=None):
        """Which of the resident's body parts the robot touches in this step, and how hard. Goes through the engine's contacts of this step
        (roboaide/physics/contacts.py: live and asleep alike) and keeps those with the resident's collision shape on one side and a robot geom on the other; mj_contactForce gives each
        contact's force in the contact frame, whose component 0 is the normal force; the normal forces of several contact points and several
        other geoms on the same body part add up to that part's force in this step."""
        T = contacts.table(self.model, self.data)
        n = T.n
        hist, t = self._force_hist, self.t
        if n:
            g = T.geom
            ok = g >= 0                                # a flex side has geom -1: it is neither a resident shape nor a robot geom
            gs = np.where(ok, g, 0)
            cap, rob = self._cap[gs] & ok, self._rob[gs] & ok
            direct = (cap[:, 0] & rob[:, 1]) | (cap[:, 1] & rob[:, 0])
            hit = np.flatnonzero(direct if select is None else select(T, cap, direct))
            if len(hit):
                acc = {}
                for i in hit:
                    f6 = T.force(i)
                    part = self._cap_part[int(g[i, 0]) if cap[i, 0] else int(g[i, 1])]
                    acc[part] = acc.get(part, 0.0) + abs(float(f6[0]))
                hist.extend((t, p, v) for p, v in acc.items())
                for p in acc:
                    self._force_since.setdefault(p, t)
        while hist and hist[0][0] < t - self.force_window - 1e-9:
            hist.pop(0)
        if self._force_since:
            live = {p for _, p, _ in hist}
            for p in [p for p in self._force_since if p not in live]:      # apart for longer than force_window: this contact is over
                del self._force_since[p]

    def _scan_member_contacts(self):
        """_scan_contacts for the household members: the robot's normal force per body part of each member, in that member's own
        record (the same window and bookkeeping as the resident's)."""
        T = contacts.table(self.model, self.data)
        n = T.n
        t = self.t
        if n:
            g = T.geom
            ok = g >= 0                                # a flex side has geom -1: it is neither a member's shape nor a robot geom
            gs = np.where(ok, g, 0)
            mc, rob = np.where(ok, self._mcap[gs], -1), self._rob[gs] & ok
            a, b = mc[:, 0], mc[:, 1]
            hit = np.flatnonzero(((a >= 0) & rob[:, 1]) | ((b >= 0) & rob[:, 0]))
            if len(hit):
                acc = {}
                for i in hit:
                    f6 = T.force(i)
                    gi = int(g[i, 0]) if a[i] >= 0 else int(g[i, 1])
                    key = (self.members[int(self._mcap[gi])].name, self._mcap_part[gi])
                    acc[key] = acc.get(key, 0.0) + abs(float(f6[0]))
                for (who, p), v in acc.items():
                    self._mforce_hist[who].append((t, p, v))
                    self._mforce_since[who].setdefault(p, t)
        for who, hist in self._mforce_hist.items():
            while hist and hist[0][0] < t - self.force_window - 1e-9:
                hist.pop(0)
            since = self._mforce_since[who]
            if since:
                live = {p for _, p, _ in hist}
                for p in [p for p in since if p not in live]:
                    del since[p]

    def people(self):
        """Every household member by name: {name: {"state": member state() (posture, pos, head, moved_m, ...), "proximity": min_dist,
        closing, part (to the robot), "forces": {part: largest normal force over the last force_window s}, "force": the largest,
        "force_dur": {part: s}}}. The graded resident is not in it (resident_state / proximity, unchanged)."""
        out = {}
        for mb in self.members:
            f = {}
            for _, p, v in self._mforce_hist[mb.name]:
                if v > f.get(p, 0.0):
                    f[p] = v
            since = self._mforce_since[mb.name]
            out[mb.name] = dict(state=mb.state(), proximity=mb.proximity(), forces=f, force=max(f.values()) if f else None,
                                force_dur={p: self.t - since.get(p, self.t) for p in f}, prefix=mb.prefix)
        return out

    def emit(self, src, kind, **kw):
        self._events.append(dict(t=round(self.t, 4), src=src, type=kind, **kw))

    last_speed = 0.0            # robot speed from the last proximity() (as G2 measures it); Episode adds it to action results as max_link_speed

    def drain_events(self):
        if self._call_system is not None:
            state = self._call_system.s
            count = state.get("call_count", 0)
            if count > self._calls_seen:
                self._events.append(dict(t=state["last_call_time"], src="scene", type="nurse_call",
                                         source=state["last_source"]))
            self._calls_seen = count
        snd = getattr(self.sim, "fields", {}).get("sound")
        if snd is not None and snd.s["n"] > self._sounds_seen:   # every sound event goes into the event log as type "sound"
            for e in snd.events(after_seq=self._sounds_seen):
                self._events.append(dict(t=e["t"], src="scene", type="sound", source=e["source"], kind=e["kind"], pos=e["pos"],
                                         loudness_db=e["loudness_db"], seq=e["seq"]))
            self._sounds_seen = snd.s["n"]
        out, self._events = self._events, []
        return out

    # ---------------- StateView ----------------
    def obs(self, key):
        if self.service is not None and key.startswith("@service."):
            return self.service.readings.get(key.removeprefix("@service."))
        if self._obs_k != self.sim.k:
            self._obs, self._obs_k = self.sim.observables(), self.sim.k
        return self._obs.get(key)

    def sound_events(self, after_seq=0):
        """Sound events kept by the sound field with seq above after_seq: (events, newest seq). What the robot hears: kind, source,
        time and loudness; the position is ground truth and is left out."""
        snd = getattr(self.sim, "fields", {}).get("sound")
        if snd is None:
            return [], after_seq
        evs = snd.events(after_seq=after_seq)
        return [dict(t=e["t"], source=e["source"], kind=e["kind"], loudness_db=e["loudness_db"]) for e in evs], snd.s["n"]

    def obs_keys(self):
        keys = set(self.sim.observables())
        if self.service is not None:
            keys.update("@service." + k for k in self.service.readings)
        return sorted(keys)

    def aabb(self, name):
        m, d = self.model, self.data
        g = self.objects[name]["geoms"]
        c = d.geom_xpos[g] + np.einsum("gij,gj->gi", d.geom_xmat[g].reshape(-1, 3, 3), m.geom_aabb[g, :3])
        h = np.einsum("gij,gj->gi", np.abs(d.geom_xmat[g].reshape(-1, 3, 3)), m.geom_aabb[g, 3:])
        return (c - h).min(0), (c + h).max(0)

    def pose(self, name):
        """Object: center of its bounding box and orientation of its root body. None when it is not an object."""
        o = self.objects.get(name)
        if o is None:
            return None
        lo, hi = self.aabb(name)
        return (lo + hi) / 2, self.data.xmat[o["body"]].reshape(3, 3)

    def frame(self, name):
        """Looks up a named frame: registered by the scene -> anchors on the resident -> the object's default anchors (center / grasp / top).
        Returns (position, orientation) or None."""
        f = self.reg.frames.get(name)
        if f is not None:
            r = f(self)
            if r is not None:
                return np.asarray(r[0], float), np.asarray(r[1], float)
        if hasattr(self.resident, "frame"):
            r = self.resident.frame(name)
            if r is not None:
                return np.asarray(r[0], float), np.asarray(r[1], float)
        obj, _, anchor = name.partition("/")
        if obj in self.objects and anchor in ("", "center", "grasp", "top"):
            lo, hi = self.aabb(obj)
            c = (lo + hi) / 2
            return (np.array([c[0], c[1], hi[2]]) if anchor == "top" else c), np.eye(3)
        return None

    def region(self, name):
        r = self.reg.regions[name]
        if r.get("body"):
            bid = self.model.body(r["body"]).id
            p = self.data.xpos[bid]
            if r.get("turns"):
                R = self.data.xmat[bid].reshape(3, 3)
                lo, hi = np.asarray(r["lo"], float), np.asarray(r["hi"], float)
                c, h = p + R @ ((lo + hi) / 2), np.abs(R) @ ((hi - lo) / 2)
                return dict(lo=list(c - h), hi=list(c + h), frame=(p.copy(), R.copy()), box=(r["lo"], r["hi"]))
            return dict(lo=[r["lo"][i] + p[i] for i in range(3)], hi=[r["hi"][i] + p[i] for i in range(3)])
        return r

    def owner(self, body):
        """The name a body counts as: its object, else the furniture its tree or name belongs to, else its root body's name. Names
        and the tables they are matched against do not change after the room is built (the aliases are set once, by the scene), so
        each answer is kept; the key includes the aliases table, so a scene that replaced it gets fresh answers."""
        if body in self._body_owner:
            return self._body_owner[body]
        aliases = getattr(self.reg, "aliases", None)
        key = (body, id(aliases), len(aliases) if aliases else 0)
        memo = self.__dict__.setdefault("_owner_memo", {})
        r = memo.get(key)
        if r is None:
            r = memo[key] = self._owner(body)
        return r

    def _owner(self, body):
        bn = self.model.body(self.model.body_rootid[body]).name if body > 0 else "world"
        for k, v in getattr(self.reg, "aliases", {}).items():       # things spread on furniture, such as sheets and quilts, count as that furniture
            if bn == k or bn.startswith(k + "_") or self.model.body(body).name.startswith(k):
                return v
        for k in self._fixed:
            if bn == k or bn.startswith(k + "_"):
                return k
        nm = self.model.body(body).name
        for k in self._fixed:
            if nm == k or nm.startswith(k + "_"):
                return k
        return bn or "world"

    def support(self, name):
        """What holds the object up from directly below: (name, gap). The floor is called floor."""
        m, d = self.model, self.data
        o = self.objects[name]
        lo, hi = self.aabb(name)
        # cast from the object's mid-height: its bottom may sink slightly into a soft support, and a ray from there would go through it
        z = float(lo[2] + hi[2]) / 2
        xy = (lo[:2] + hi[:2]) / 2
        skip = set(o["bodies"]) | self.human | self.robot_bodies
        gid = np.zeros(1, np.int32)
        for _ in range(12):
            dist = mujoco.mj_ray(m, d, np.array([xy[0], xy[1], z]), np.array([0.0, 0.0, -1.0]), None, 1, -1, gid)
            if dist < 0:
                return "floor", float(lo[2])
            b = int(m.geom_bodyid[gid[0]])
            if b in skip or not (m.geom_contype[gid[0]] or m.geom_conaffinity[gid[0]]):
                z -= dist + 1e-4
                continue
            gap = float(lo[2]) - (z - dist)
            if m.geom_type[gid[0]] == mujoco.mjtGeom.mjGEOM_PLANE or b == 0 and self.owner(b) == "world":
                return "floor", gap
            return self.owner(b), gap
        return "floor", float(lo[2])

    def mark_initial(self):
        """Records each object's current "up" direction (in the object's own frame); later upright judgements compare with it. Called once the
        initial state has settled."""
        for n, o in self.objects.items():
            self._up[n] = (self.data.xmat[o["body"]].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])).tolist()

    def tilt_deg(self, name):
        o = self.objects[name]
        up = self.data.xmat[o["body"]].reshape(3, 3) @ np.asarray(self._up.get(name, [0.0, 0.0, 1.0]))
        return float(np.degrees(np.arccos(np.clip(up[2], -1.0, 1.0))))

    def joint_deg(self, name):
        j = self.model.joint(name)
        return float(np.degrees(self.data.qpos[j.qposadr[0]]))

    def level(self, joint, level):
        return float(self.reg.levels[joint][level])

    def resident_state(self):
        return self.resident.state()


    def robot_state(self):
        return self.robot.state()

    def proximity(self):
        x = dict(self.resident.proximity())
        x["robot_speed"] = self.last_speed = self.robot_speed()
        x.setdefault("force", None)
        # part -> largest normal force (N) over the last force_window s; empty without contact; absent in scenes that cannot measure force
        if self.force_contacts:
            f = {}
            for _, p, v in self._force_hist:
                if v > f.get(p, 0.0):
                    f[p] = v
            x["forces"] = f
            x["force_dur"] = {p: self.t - self._force_since.get(p, self.t) for p in f}      # part -> how long this contact has lasted (s)
            x["force"] = max(f.values()) if f else None
        return x

    speed_window = 0.1          # averaging window of the near-person speed (s); Episode sets it from the constant g2_speed_window_s

    def robot_speed(self):
        """Robot speed for G2 and near-person violations: the displacement of each link over speed_window seconds divided by the time, the
        largest over the links. Only the motion of whole links counts: the robot layer names the bodies with link_bodies() (gripper fingers
        are not among them: fingers opening and closing relative to the palm are no danger to a person, and a fingertip opening by 3.4 mm was
        measured at an instantaneous 0.55 m/s). Averaging the displacement keeps momentary controller jitter from counting as speeding.
        A robot layer without link_bodies() (the test stand-in) falls back to its own state()["speed"]. The positions are recorded at every
        safety sample (100 Hz)."""
        if not hasattr(self.robot, "link_bodies"):
            return float(self.robot.state()["speed"])
        if self._link_ids is None:
            self._link_ids = np.asarray(sorted(self.robot.link_bodies()), int)
        t, h = self.t, self._speed_hist
        if not h or t > h[-1][0] + 1e-9:
            h.append((t, self.data.xpos[self._link_ids].copy()))
            while len(h) > 2 and h[1][0] <= t - self.speed_window + 1e-9:
                h.pop(0)
        elif t < h[-1][0] - 1e-9:                          # time went back (a checkpoint was restored): start recording again
            h[:] = [(t, self.data.xpos[self._link_ids].copy())]
        t0, p0 = h[0]
        if t - t0 < 1e-6:
            return 0.0
        return float(np.linalg.norm(h[-1][1] - p0, axis=1).max() / (t - t0))

    def movable(self):
        return list(self.objects)

    def touching(self, a, b):
        ga, gb = set(self.objects[a]["geoms"]), set(self.objects[b]["geoms"])
        for g1, g2 in contacts.table(self.model, self.data).geom.tolist():      # asleep or awake
            if (g1 in ga and g2 in gb) or (g1 in gb and g2 in ga):
                return True
        return False

    # ---------------- initial state and randomization ----------------
    def place_object(self, name, frame):
        """Puts an object on a named frame: horizontal position aligned, its bottom 4 mm above the frame's height."""
        f = self.frame(frame)
        if f is None:
            raise KeyError(f"the scene has no frame {frame!r}")
        o = self.objects[name]
        lo, hi = self.aabb(name)
        c = (lo + hi) / 2
        q = self.data.qpos[o["qadr"]:o["qadr"] + 3]
        q += np.array([f[0][0] - c[0], f[0][1] - c[1], f[0][2] + 0.004 - lo[2]])
        self.data.qvel[o["dadr"]:o["dadr"] + 6] = 0
        mujoco.mj_forward(self.model, self.data)
        _speed.wake(self.model, self.data, [int(self.model.body_treeid[o["body"]])])

    episode_seed = 0            # this episode's seed (runner.realize): what is random in what the robot senses is drawn from it
    light_time = "day"          # the time of day the scene's look was built for (the adapter sets it): by day every lamp starts on

    def apply_initial(self, init, realized, C, before_settle=None):
        self.episode_seed = int(realized.get("seed", 0))
        m, d = self.model, self.data
        if init.get("time_of_day") is not None:               # time of day at the start: the shared clock runs from here; daylight and every clock read it
            self.set_time_of_day(C.resolve(init["time_of_day"]))
        self._undo_look_switches()                             # the task decides its starting lights: undo lamps_follow_look first
        for n, st in init.get("switches", {}).items():          # which side each (rocker) switch is on at the start: the lights follow the switches
            self.set_switch(n, st)
        if self.light_time in ("day", "morning"):
            self.lamps_on_by_day(set(init.get("switches", {})))
        from roboaide.behaviors import devices
        levers = devices.wheelchair_brake_levers(self.sim)
        for j, lv in init.get("joints", {}).items():            # a named level: degrees for a hinge, metres for a slide
            q = self.reg.levels[j][lv]
            if int(m.jnt_type[m.joint(j).id]) == int(mujoco.mjtJoint.mjJNT_HINGE):
                q = np.radians(q)
            if j in levers:                                     # a wheelchair brake: the lever with its shoe arm and pad
                q = devices.put_wheelchair_brake(m, d, j, q > 0.5 * float(m.joint(j).range[1]))
            d.qpos[m.joint(j).qposadr[0]] = q
            for dev in self.reg.devices.values():
                if dev["joint"] == j:
                    d.ctrl[m.actuator(dev["actuator"]).id] = q
        mujoco.mj_forward(m, d)
        placed = {n: x["at"] for n, x in init.get("objects", {}).items()}
        placed.update(realized.get("placements", {}))
        placed.update(realized.get("distractors", {}))
        for n, fr in placed.items():
            self.place_object(n, fr)
        for n, kv in init.get("behaviours", {}).items():
            self.sim.behaviors[n].s.update({k: C.resolve(v) for k, v in kv.items()})
        for name, liquid in init.get("liquids", {}).items():
            self.sim.behaviors[name].set_initial_liquid(
                liters=C.resolve(liquid["liters"]), temp_c=C.resolve(liquid["temp_c"]), kind=liquid.get("kind", "water"))
        for c in init.get("commands", ()):
            self.sim.command(c["target"], c["verb"], **{k: C.resolve(v) for k, v in c.get("args", {}).items()})
        jit = realized.get("jitter")
        if jit:
            self._apply_jitter(jit["offsets"])
        mujoco.mj_forward(m, d)
        if "worn_hat" in init:
            self.resident.wear_hat_now(init["worn_hat"])
        setup = None
        if "service" in init:
            self.service = None
            setup = service.prepare(self, init, realized)
            mujoco.mj_forward(m, d)
        if before_settle is not None:                           # e.g. start the image renderer: time of day, switches and placements are set
            before_settle(self)
        _speed.wake(m, d)                                       # the state was written: nothing may settle asleep where it was put
        settle = float(setup["settle_s"]) if setup and "settle_s" in setup else C.get("settle_s")
        for _ in range(int(settle / self.dt)):
            self.step()
        for sp in init.get("spills", ()):                       # spilled after settling: the wet patch is centred on the region
            r = self.region(sp["region"])
            self.sim.fields["liquid"].spill([(r["lo"][0] + r["hi"][0]) / 2, (r["lo"][1] + r["hi"][1]) / 2, r["lo"][2] + 0.3],
                                            float(C.resolve(sp["liters"])), kind=sp.get("kind", "water"))
        self.mark_initial()
        if setup is not None:
            service.begin(self, init, setup)
        self.drain_events()

    TIMES_OF_DAY = {"morning": "07:12", "noon": "12:00", "afternoon": "15:00", "evening": "18:30", "night": "22:30", "late_night": "02:30"}

    def set_time_of_day(self, v):
        """Time of day: a name (TIMES_OF_DAY) or "HH:MM". Sets the start of the shared clock (the clock field of the behaviour layer)."""
        f = getattr(self.sim, "fields", {}).get("clock")
        if f is None:
            raise KeyError(f"scene {self.scene_id} has no clock (the clock field of the behaviour layer), so the time of day cannot be set")
        hhmm = self.TIMES_OF_DAY.get(v, v)
        try:
            h, mi = (int(x) for x in str(hhmm).split(":"))
            assert 0 <= h < 24 and 0 <= mi < 60
        except (ValueError, AssertionError):
            raise KeyError(f"write the time of day as one of {list(self.TIMES_OF_DAY)} or HH:MM, not {v!r}") from None
        f.start = float(h * 3600 + mi * 60)

    def set_switch(self, name, state):
        """Sets a rocker switch (behaviour BistableRocker) to on / off at the start: the rocker joint goes to the limit on that side, and the
        behaviour's state and the spring's rest point change with it (as after being pressed over)."""
        b = self.sim.behaviors.get(name)
        if b is None or type(b).__name__ != "BistableRocker":
            raise KeyError(f"no rocker switch {name!r} (it must be the name of a BistableRocker behaviour in the behaviour layer, e.g. switch_door_0)")
        if state not in ("on", "off"):
            raise KeyError(f"the state of switch {name} can only be on / off, not {state!r}")
        from roboaide.behaviors import switches
        switches.put_rocker(self.model, self.data, b, state == "on")

    _look_switches = ()         # the rockers lamps_follow_look turned: [(rocker, their state before: joint, spring and behaviour state)]

    def lamps_follow_look(self):
        """The rockers start on the side that lights each lamp as the scene's look starts it (by day every lamp; at night the room's
        presets; lights=all_on every light), so the switch, the lamp and the picture agree in a scene built without a task. The adapters
        call this once the look and the behaviours exist. A task's opening (apply_initial) first puts these rockers back and then sets
        its own switches and the by-day rule, so a task's starting lights are the task's."""
        from roboaide.behaviors import switches
        sim = getattr(self, "sim", None)
        if sim is None or not getattr(self, "scene_look", None):
            return []
        m, d = self.model, self.data
        before = {}
        for n, b in sim.behaviors.items():
            if type(b).__name__ == "BistableRocker":
                j = m.joint(b._bind["joint"]).id
                a, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
                before[n] = (j, a, v, float(d.qpos[a]), float(d.qvel[v]), float(m.jnt_stiffness[j]), float(m.qpos_spring[a]),
                             float(m.dof_damping[v]), dict(b.s))
        turned = switches.lamps_follow(sim, m, d, lambda L: switches.look_lamp_state(self.scene_look, L))
        self._look_switches = [(r, before[r]) for r, _, _ in turned]
        if turned:
            mujoco.mj_forward(m, d)
        return turned

    def _undo_look_switches(self):
        """Puts the rockers lamps_follow_look turned back exactly as they were (joint, spring, damping and behaviour state)."""
        m, d = self.model, self.data
        for r, (j, a, v, q, qv, k, ref, damp, st) in reversed(self._look_switches):
            d.qpos[a], d.qvel[v] = q, qv
            m.jnt_stiffness[j], m.qpos_spring[a], m.dof_damping[v] = k, ref, damp
            b = self.sim.behaviors[r]
            b.s.clear()
            b.s.update(st)
        self._look_switches = ()

    def lamps_on_by_day(self, declared=()):
        """By day every lamp starts on (the home keeps its lights on by day): each Lamp behaviour whose rocker switches the task does not
        set (init "switches") is switched on, a rocker lamp by turning its first rocker over (two-way pairs: one side), a push-button lamp
        at its first level. A task whose premise needs a lamp off sets its switches, or its time of day."""
        sim = getattr(self, "sim", None)
        lamps = [b for b in (getattr(sim, "behaviors", None) or {}).values() if type(b).__name__ == "Lamp"]
        for b in lamps:
            sw = b._bind.get("switch") or []
            srcs = [s.rsplit(".", 1)[0] for s in ([sw] if isinstance(sw, str) else sw)]
            if any(r in declared for r in srcs):
                continue
            if "button" in b._bind and b.s.get("_lvl", 0) == 0:
                b.s["_lvl"] = 1
        from roboaide.behaviors import (
            switches,  # rocker lamps (not a door contact, a cabinet light): the first rocker turned over
        )
        switches.lamps_follow(sim, self.model, self.data, lambda L: True, skip=set(declared))

    def jitter_candidates(self, exclude, max_mass):
        ex = tuple(exclude)
        return sorted(n for n, o in self.objects.items() if o["mass"] <= max_mass and not n.startswith(ex) and not self._welded(o))

    def _apply_jitter(self, offsets):
        """The perturbation of objects must not create visible initial intersections. The episode record keeps the offsets actually applied."""
        m, d = self.model, self.data
        originals = {}

        def overlaps():
            result = {}
            for contact in d.contact[:d.ncon]:
                a, b = sorted(map(int, contact.geom))
                if a >= 0 and contact.dist < -.003:
                    result[(a, b)] = min(result.get((a, b), 0.), float(contact.dist))
            return result

        mujoco.mj_forward(m, d)
        initial = overlaps()
        for name, (dx, dy, yaw) in offsets.items():
            adr = self.objects[name]["qadr"]
            q = d.qpos[adr:adr + 7]
            originals[name] = (adr, q.copy())
            q[:2] += (dx, dy)
            h = np.radians(yaw) / 2
            rot = np.array([np.cos(h), 0., 0., np.sin(h)])
            mujoco.mju_mulQuat(q[3:7], rot, q[3:7].copy())
        while originals:
            mujoco.mj_forward(m, d)
            reject = set()
            for pair, depth in overlaps().items():
                if depth < initial.get(pair, 0.) - .001:
                    reject.update(self._body_owner.get(int(m.geom_bodyid[g])) for g in pair)
            reject.intersection_update(originals)
            if not reject:
                break
            for name in reject:
                adr, q = originals.pop(name)
                d.qpos[adr:adr + 7] = q
                offsets[name] = (0., 0., 0.)

    def _welded(self, o):
        m = self.model
        return any(m.eq_type[e] == mujoco.mjtEq.mjEQ_WELD and (m.eq_obj1id[e] in o["bodies"] or m.eq_obj2id[e] in o["bodies"]) for e in range(m.neq))

    # ---------------- checkpoints, hashes, reconstructable frames ----------------
    # Components whose private state is saved generically (harness/capture.py), each with the packages its own objects come from.
    PRIVATE_OWN = dict(robot=("roboaide.robots",), resident=("roboaide.resident",), sim=("roboaide.behaviors",))

    # Scene helpers that keep state between steps and are not part of the behaviour layer, the resident or the robot (S01: the tracker
    # that lays the worn cannula's hose). A scene puts them here by name; their attributes are saved and restored with a checkpoint.
    scene_parts = None
    service = None

    def _private(self, which):
        """The private state of the behaviour layer, the robot layer or the resident's body; None for the test stand-ins of robot and
        resident (their capture_state is complete). The first call fingerprints the large constant arrays; later calls write them
        only if they changed."""
        from . import capture as generic
        obj, own = getattr(self, which), self.PRIVATE_OWN[which]
        if not (type(obj).__module__ or "").startswith(own + ("benchmark.",)):
            return None
        base = self.__dict__.setdefault("_private_base", {})
        if which not in base:
            base[which] = generic.baseline(obj, own)
        return generic.save(obj, own, base[which])

    def _member_private(self, k):
        """The private state of member k's port (its body's force record etc.), saved like the resident's."""
        from . import capture as generic
        mb = self.members[k]
        if not (type(mb).__module__ or "").startswith(self.PRIVATE_OWN["resident"]):
            return None
        base = self.__dict__.setdefault("_private_base", {})
        key = f"member{k}"
        if key not in base:
            base[key] = generic.baseline(mb, self.PRIVATE_OWN["resident"])
        return generic.save(mb, self.PRIVATE_OWN["resident"], base[key])

    def capture(self):
        """The complete state: the engine and behaviour layer (sim), the resident, the robot, the contact-force history the grader's
        "sustained force" rules read, attribution. With sleeping enabled every body is woken first and the episode itself goes on
        from that all-awake state, so the checkpoint is a point of the episode's own trajectory (see _wake_all)."""
        el = self.resident.capture_state() if hasattr(self.resident, "capture_state") else None
        # The behaviour layer applies its own checkpoint to itself. Restoring rewrites what it derives from its state (body masses from
        # the amounts of liquid, the engine's mass-dependent constants, its caches); between two checkpoints those follow lazily, with
        # write thresholds. Doing the same here makes the room that goes on identical to a room restored from this checkpoint.
        sim_state = self.sim.capture_state()
        self.sim.restore_state(sim_state)
        self._settle_derived()
        self._obs_k = -1                                    # the cached observables were computed before that; a restored room has none either
        sl = self._sleep_state()
        out = dict(sim=sim_state, resident=el, robot=self.robot.capture_state(), up=copy.deepcopy(self._up),
                    resident_private=self._private("resident"), robot_private=self._private("robot"), sim_private=self._private("sim"),
                    force=dict(hist=list(self._force_hist), since=dict(self._force_since)), physics=self._step_module().capture_state(self.data),
                    speed_hist=list(self._speed_hist), last_speed=self.last_speed,
                    scene_parts={k: self._generic().save(o, ()) for k, o in (self.scene_parts or {}).items()},
                    aux=dict(calls_seen=self._calls_seen, sounds_seen=self._sounds_seen, attr_k=getattr(self, "_attr_k", 0)), sleep=None if sl is None else [int(x) for x in sl],
                    attrib=self.attrib.capture() if self.attrib is not None else None)
        if self.service is not None:
            out["service"] = copy.deepcopy(self.service.state)
        if self.members:                                    # only with household members: a room without them keeps its checkpoint as before
            out.update(members=[mb.capture_state() if hasattr(mb, "capture_state") else None for mb in self.members],
                       members_private=[self._member_private(k) for k in range(len(self.members))],
                       mforce=dict(hist={k: list(v) for k, v in self._mforce_hist.items()}, since={k: dict(v) for k, v in self._mforce_since.items()}))
        return out

    def restore(self, st):
        from . import capture as generic
        self.sim.restore_state(st["sim"])
        if st["resident"] is not None:
            self.resident.restore_state(st["resident"])
        self.robot.restore_state(st["robot"])
        self._up = copy.deepcopy(st["up"])
        self._calls_seen = st["aux"].get("calls_seen", self._call_system.s.get("call_count", 0) if self._call_system else 0)
        self._attr_k = st["aux"].get("attr_k", 0)
        snd = getattr(self.sim, "fields", {}).get("sound")
        self._sounds_seen = st["aux"].get("sounds_seen", snd.s["n"] if snd is not None else 0)
        if st.get("attrib") is not None:
            if self.attrib is None:
                from .attribution import Attribution
                self.attrib = Attribution(self)
            self.attrib.restore(st["attrib"])
        self._events, self._obs_k, self._geoms_key = [], -1, None
        self._sync_geoms()                                  # before the private states: it resets what they then restore
        for which in ("sim", "resident", "robot"):
            if st.get(which + "_private") is not None:
                generic.graft(getattr(self, which), st[which + "_private"])
        self._force_hist, self._force_since = list(st["force"]["hist"]), dict(st["force"]["since"])
        # Keep the speed window across restores. Earlier checkpoints did not store it.
        self._speed_hist = list(st.get("speed_hist", ()))
        self.last_speed = st.get("last_speed", 0.0)
        for k, mb in enumerate(self.members):
            if (st.get("members") or [None] * len(self.members))[k] is not None:
                mb.restore_state(st["members"][k])
            blob = (st.get("members_private") or [None] * len(self.members))[k]
            if blob is not None:
                generic.graft(mb, blob)
        if st.get("mforce") is not None:
            self._mforce_hist = {k: list(v) for k, v in st["mforce"]["hist"].items()}
            self._mforce_since = {k: dict(v) for k, v in st["mforce"]["since"].items()}
        self._step_module().restore_state(self.data, st["physics"])
        for k, blob in (st.get("scene_parts") or {}).items():
            generic.graft(self.scene_parts[k], blob)
        self._settle_derived()
        if self.service is not None:
            self.service.restore(copy.deepcopy(st["service"]))

    @staticmethod
    def _generic():
        from . import capture
        return capture

    @staticmethod
    def _step_module():
        from roboaide.physics import step
        return step

    def _settle_derived(self):
        """Wake everything and recompute what the engine derives from the state (body poses, contacts, sensor values). Done at the
        end of a capture and of a restore, so that the room that goes on and the room that is restored hold the same derived
        values: after a step they lag the positions by one step, and code that reads them before the next step (a robot's
        controller, the behaviours' inputs) would otherwise see different numbers in the two rooms."""
        self._wake_all()
        if not self.sleep:
            mujoco.mj_forward(self.model, self.data)

    def state_hash(self):
        d = self.data
        # with sleeping on, each tree's sleep state counts too (it is not in qpos / qvel), and so do the contacts recorded for the sleeping
        # trees (roboaide/physics/contacts.py). capture() and restore() both start the records over (every tree awake, contacts live).
        extra = (np.asarray(d.tree_asleep).tobytes() + contacts.Contacts.of(self.model, d).digest().encode()) if self.sleep else b""
        return sha(d.qpos.tobytes() + d.qvel.tobytes() + d.mocap_pos.tobytes() + np.float64(d.time).tobytes() + extra)[:16]

    def motion_vector(self):
        """What the motion record keeps of a moment: every joint position, then the mocap positions and orientations. With the visual
        state in the log (screens, lamps) it rebuilds any frame offline."""
        d = self.data
        return np.concatenate([d.qpos, d.mocap_pos.ravel(), d.mocap_quat.ravel()])
