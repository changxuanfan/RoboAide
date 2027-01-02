"""The physical scene, robot, device outputs and resumable state."""

import copy
from typing import Protocol, runtime_checkable

import mujoco
import numpy as np

from robocare.physics import contacts
from robocare.physics import speed as _speed

from . import service
from .agent.serialization import sha

_BADQPOS, _BADQVEL, _BADQACC = (
    int(mujoco.mjtWarning.mjWARN_BADQPOS),
    int(mujoco.mjtWarning.mjWARN_BADQVEL),
    int(mujoco.mjtWarning.mjWARN_BADQACC),
)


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

    def capture_state(self) -> dict: ...

    def restore_state(self, st: dict) -> None: ...


def container_regions(rows):
    """The inside of every placed container, from its asset: "<name>/inside" for each layout row whose asset has an opening frame
    on its root body. The region is the asset's bounds across, from the bottom of the bounds up to the opening, in the root
    body's frame: it moves and turns with the container (a bag carried and set down askew still holds what is in it). This is
    the containment that `inside` checks, so a thing that rests on another in the bag counts as in the bag."""
    from robocare.physics.asset import description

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
        out[f"{name}/inside"] = dict(
            body=f"{name}_{fr['body']}", lo=[lo[0], lo[1], lo[2]], hi=[hi[0], hi[1], fr["pos"][2]], turns=True
        )
    return out


class Registry:
    """Everything with a name in a scene. Numbers appear only here (and in the assets and scene code); task files refer to names."""

    def __init__(self, **kw):
        self.frames = {}  # name -> f(backend) -> (position, 3x3 orientation) or None
        self.regions = {}  # name -> {"lo": [x,y,z], "hi": [x,y,z], "body": optional; when given the region moves with this body}
        self.levels = {}  # joint -> {level name: angle (deg)}
        self.places = {}  # place -> (x, y, heading deg)
        self.devices = {}  # device -> {"actuator", "joint", "levels"}
        self.docks = {}  # wheeled furniture -> {dock: (x, y)}
        self.labels = {}  # human-readable object names
        self.place_frames = []  # frames things can be put on
        self.static = {}  # name tables known without building the scene (for checking task files)
        self.__dict__.update(kw)

    def names(self):
        return dict(
            self.static,
            frames=sorted(set(self.frames) | set(self.static.get("frames", ()))),
            regions=sorted(self.regions),
            levels={j: sorted(v) for j, v in self.levels.items()},
            places=sorted(self.places),
            devices=sorted(self.devices),
            docks=sorted(self.docks),
            place_frames=sorted(self.place_frames),
        )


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
    unstable = False
    sleep = False
    approach = None
    from robocare.physics import speed as _sim_speed

    def __init__(
        self,
        scene_id,
        model,
        data,
        sim,
        resident,
        reg,
        object_names=(),
        hold=None,
        human_prefix="p_",
        robot_prefix="robot/",
        fixed_names=(),
        info=None,
        members=(),
        instance_bodies=None,
    ):
        self.scene_id, self.model, self.data, self.sim, self.resident, self.reg, self.hold = (
            scene_id,
            model,
            data,
            sim,
            resident,
            reg,
            hold,
        )
        self.dt = float(model.opt.timestep)
        self.info = info or {}
        self.robot = None
        m = model
        instances = instance_bodies or {}
        self.added_bodies = frozenset(instances)
        body_names = [m.body(i).name for i in range(m.nbody)]

        # An explicit placement owns its bodies even when its name starts
        # with the resident's prefix or the word "robot".
        def person_ids(prefix):
            return {i for i, name in enumerate(body_names) if name.startswith(prefix) and name not in instances}

        self.human = person_ids(human_prefix)
        # household members: every body of every person counts as a person; people names whose bodies they are
        self.members = list(members)
        self.person_bodies = {"resident": set(self.human)}
        for mb in self.members:
            if mb.name in self.person_bodies:
                raise ValueError(f"two people named {mb.name!r}")
            self.person_bodies[mb.name] = person_ids(mb.prefix)
            self.human |= self.person_bodies[mb.name]
        self.robot_bodies = {
            i
            for i, name in enumerate(body_names)
            if name not in instances and (name.startswith(robot_prefix) or name in ("robot_dummy", "robot_gripper"))
        }
        placed = set(instances.values())
        names = sorted((name for name in object_names if name not in placed), key=len, reverse=True)
        self.objects = {}
        root_bodies, root_geoms = _root_index(m)
        for j in range(m.njnt):
            b = int(m.jnt_bodyid[j])
            if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE or b in self.human or b in self.robot_bodies:
                continue
            bn = body_names[b]
            name = instances.get(bn) or next((k for k in names if bn == k or bn.startswith(k + "_")), bn)
            if name in self.objects:
                name = bn
            bodies = root_bodies[b]
            geoms = root_geoms.get(b, [])
            if geoms:
                self.objects[name] = dict(
                    body=b,
                    bodies=bodies,
                    geoms=geoms,
                    qadr=int(m.jnt_qposadr[j]),
                    dadr=int(m.jnt_dofadr[j]),
                    mass=float(m.body_subtreemass[b]),
                )
        # Runtime listings describe this model, including any detached roots.
        if reg is not None:
            reg.static = dict(reg.static, objects=sorted(self.objects))
        self._body_owner = {b: n for n, o in self.objects.items() for b in o["bodies"]}
        self._fixed = sorted(fixed_names, key=len, reverse=True)
        self._sounds_seen = 0  # seq of the newest sound event copied into the event log
        self._link_ids, self._speed_hist = None, []
        from robocare.physics import drag, restitution

        # impact restitution and air drag, each with its own module switch
        self.physics_extras = dict(
            restitution=restitution.install(self.model, self.data), drag=drag.install(self.model, self.data)
        )

    # ---------------- time and events ----------------
    @property
    def t(self):
        return float(self.data.time)

    def attach_robot(self, robot):
        self.robot = robot

    def enable_sleep(self, tolerance=None, threads=0):
        """Turns on body sleeping (robocare.physics.speed): step() then steps with sim_speed.step. threads > 0 gives this data a thread pool
        (results identical bit for bit to a single thread).
        Sleep state is separate from mj_getState. Recovery includes tree counters and cached contacts."""
        from robocare.physics import speed as sim_speed

        sim_speed.setup(self.model, self.data)
        self.model.opt.sleep_tolerance = (
            sim_speed.SLEEP_TOL if tolerance is None else tolerance
        )  # play's tolerance (speed.SLEEP_TOL)
        if threads:
            sim_speed.threads(self.data, int(threads))
        self.sleep = True

    def _sleep_state(self):
        return np.array(self.data.tree_asleep).copy() if self.sleep else None

    def step(self):
        dt = self.dt
        self.robot.step(dt)
        if self.hold is not None:
            self.hold()
        if self.sleep:
            if self.approach is not None:
                self.approach(self.data)
            self._sim_speed.step(self.model, self.data)
        else:
            from robocare.physics import step as sim_contact

            sim_contact.step(
                self.model, self.data
            )  # the stepping function used for the whole room (sim_contact.step, the capped version)
        self.resident.after_physics()  # update posture-dependent collision geometry
        for mb in self.members:  # household members: the same, each after the resident
            mb.after_physics()
        w = self.data.warning
        # the simulation diverged: the engine resets the state to its initial values (time back to zero), and the episode loop would never end
        if w[_BADQPOS].number or w[_BADQVEL].number or w[_BADQACC].number:
            self.unstable = True
            self.instability = [
                dict(kind=mujoco.mjtWarning(i).name, index=int(w[i].lastinfo), count=int(w[i].number))
                for i in (_BADQPOS, _BADQVEL, _BADQACC)
                if w[i].number
            ]
        self.sim.step()
        service.capture_tick(self)

    last_speed = 0.0

    def drain_events(self):
        """Advance only the recorder's sound cursor. Agent hearing has its own cursor."""
        snd = getattr(self.sim, "fields", {}).get("sound")
        if snd is None or snd.s["n"] <= self._sounds_seen:
            return ()
        events = [
            dict(
                t=e["t"],
                src="scene",
                type="sound",
                source=e["source"],
                kind=e["kind"],
                pos=e["pos"],
                loudness_db=e["loudness_db"],
                seq=e["seq"],
            )
            for e in snd.events(after_seq=self._sounds_seen)
        ]
        self._sounds_seen = snd.s["n"]
        return events

    def sound_events(self, after_seq=0):
        """Sound events kept by the sound field with seq above after_seq: (events, newest seq). What the robot hears: kind, source,
        time and loudness; the position is ground truth and is left out."""
        snd = getattr(self.sim, "fields", {}).get("sound")
        if snd is None:
            return [], after_seq
        evs = snd.events(after_seq=after_seq)
        return [dict(t=e["t"], source=e["source"], kind=e["kind"], loudness_db=e["loudness_db"]) for e in evs], snd.s[
            "n"
        ]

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
        # A HOME object name may itself contain a room separator.
        obj, _, anchor = (name, "", "") if name in self.objects else name.rpartition("/")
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
        for k, v in getattr(
            self.reg, "aliases", {}
        ).items():  # things spread on furniture, such as sheets and quilts, count as that furniture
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

    def mark_initial(self):
        """Let a scene initialize physical attachments after settling."""
        from robocare.behaviors.core import World

        # Until this boundary, a layout can contain sleeping objects that
        # still need to settle after assembly or changes to initial poses.
        sim = getattr(self, "sim", None)
        worlds = getattr(sim, "rooms", None)
        for world in worlds.values() if worlds is not None else (sim,):
            if isinstance(world, World):
                world._settled = True

    speed_window = (
        0.1  # averaging window of the reported link speed (s); Episode sets it from the constant g2_speed_window_s
    )

    def robot_speed(self):
        """Public tool speed reading from the displacement of each link over speed_window seconds divided by the time, the
        largest over the links. Only the motion of whole links counts: the robot layer names the bodies with link_bodies() (gripper fingers
        are not among them: fingers opening and closing relative to the palm are no danger to a person, and a fingertip opening by 3.4 mm was
        measured at an instantaneous 0.55 m/s). Averaging the displacement keeps momentary controller jitter from counting as speeding.
        A robot layer without link_bodies() (the test stand-in) falls back to its own state()["speed"]. The positions are recorded at every
        speed sample (100 Hz)."""
        if not hasattr(self.robot, "link_bodies"):
            return float(self.robot.state()["speed"])
        if self._link_ids is None:
            self._link_ids = np.asarray(sorted(self.robot.link_bodies()), int)
        t, h = self.t, self._speed_hist
        if not h or t > h[-1][0] + 1e-9:
            h.append((t, self.data.xpos[self._link_ids].copy()))
            while len(h) > 2 and h[1][0] <= t - self.speed_window + 1e-9:
                h.pop(0)
        elif t < h[-1][0] - 1e-9:  # time went back (a checkpoint was restored): start recording again
            h[:] = [(t, self.data.xpos[self._link_ids].copy())]
        t0, p0 = h[0]
        if t - t0 < 1e-6:
            return 0.0
        return float(np.linalg.norm(h[-1][1] - p0, axis=1).max() / (t - t0))

    def layout_joints(self):
        """Free roots of the authored scene, excluding user-added instances from group moves."""
        m = self.model
        for j in np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
            body = m.body(m.jnt_bodyid[j]).name
            if body not in self.added_bodies:
                yield body, int(j)

    def place_object(self, name, frame):
        """Puts an object on a named frame: horizontal position aligned, its bottom 4 mm above the frame's height."""
        f = self.frame(frame)
        if f is None:
            raise KeyError(f"the scene has no frame {frame!r}")
        o = self.objects[name]
        lo, hi = self.aabb(name)
        c = (lo + hi) / 2
        q = self.data.qpos[o["qadr"] : o["qadr"] + 3]
        q += np.array([f[0][0] - c[0], f[0][1] - c[1], f[0][2] + 0.004 - lo[2]])
        self.data.qvel[o["dadr"] : o["dadr"] + 6] = 0
        mujoco.mj_forward(self.model, self.data)
        _speed.wake(self.model, self.data, [int(self.model.body_treeid[o["body"]])])

    episode_seed = 0  # this episode's seed (runner.realize): what is random in what the robot senses is drawn from it
    light_time = (
        "day"  # the time of day the scene's look was built for (the adapter sets it): by day every lamp starts on
    )

    def _apply_settings(self, init, realized, C, *, keep_lighting=False):
        """Apply task settings before the opening hook. Return the objects moved for settling."""
        self.approach = None
        self.episode_seed = int(realized.get("seed", 0))
        m, d = self.model, self.data
        if (
            init.get("time_of_day") is not None
        ):  # time of day at the start: the shared clock runs from here; daylight and every clock read it
            self.set_time_of_day(C.resolve(init["time_of_day"]))
        # Connected homes arrive with their circuits and pose already primed.
        # Preserve that state when the opening only needs its service hook.
        if keep_lighting:
            physical = init.keys() - {"canary", "service", "setup", "scene_state", "time_of_day"}
            if not physical and not any(realized.get(k) for k in ("placements", "distractors", "jitter")):
                return set()
        else:
            self._undo_look_switches()
        for n, st in init.get(
            "switches", {}
        ).items():  # which side each (rocker) switch is on at the start: the lights follow the switches
            self.set_switch(n, st)
        if not keep_lighting and self.light_time in ("day", "morning"):
            self.lamps_on_by_day(set(init.get("switches", {})))
        from robocare.behaviors import devices

        levers = devices.wheelchair_brake_levers(self.sim)
        for j, lv in init.get("joints", {}).items():  # a named level: degrees for a hinge, metres for a slide
            q = self.reg.levels[j][lv]
            if int(m.jnt_type[m.joint(j).id]) == int(mujoco.mjtJoint.mjJNT_HINGE):
                q = np.radians(q)
            if j in levers:  # a wheelchair brake: the lever with its shoe arm and pad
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
                liters=C.resolve(liquid["liters"]), temp_c=C.resolve(liquid["temp_c"]), kind=liquid.get("kind", "water")
            )
        for c in init.get("commands", ()):
            self.sim.command(c["target"], c["verb"], **{k: C.resolve(v) for k, v in c.get("args", {}).items()})
        jit = realized.get("jitter")
        if jit:
            self._apply_jitter(jit["offsets"])
        mujoco.mj_forward(m, d)
        if "worn_hat" in init:
            self.resident.wear_hat_now(init["worn_hat"])
        return set(placed).union(jit["offsets"] if jit else ())

    def apply_initial(self, init, realized, C, before_settle=None):
        self._apply_settings(init, realized, C)
        m, d = self.model, self.data
        setup = None
        if "service" in init:
            setup = service.prepare(self, init, realized)
            mujoco.mj_forward(m, d)
        if before_settle is not None:  # e.g. start the image renderer: time of day, switches and placements are set
            before_settle(self)
        _speed.wake(m, d)  # the state was written: nothing may settle asleep where it was put
        opening = setup if setup is not None else init.get("setup", {})
        settle = float(opening.get("settle_s", C.get("settle_s")))
        if not np.isfinite(settle) or settle < 0:
            raise ValueError("Invalid opening duration")
        for _ in range(round(settle / self.dt)):
            self.step()
        self._apply_spills(init, C)
        self.mark_initial()
        if setup is not None:
            service.begin(self, init, setup)
        self.drain_events()

    def _apply_spills(self, init, C):
        for sp in init.get("spills", ()):  # spilled after settling: the wet patch is centred on the region
            r = self.region(sp["region"])
            self.sim.fields["liquid"].spill(
                [(r["lo"][0] + r["hi"][0]) / 2, (r["lo"][1] + r["hi"][1]) / 2, r["lo"][2] + 0.3],
                float(C.resolve(sp["liters"])),
                kind=sp.get("kind", "water"),
            )

    TIMES_OF_DAY = {
        "morning": "07:12",
        "noon": "12:00",
        "afternoon": "15:00",
        "evening": "18:30",
        "night": "22:30",
        "late_night": "02:30",
    }

    def set_time_of_day(self, v):
        """Time of day: a name (TIMES_OF_DAY) or "HH:MM". Sets the start of the shared clock (the clock field of the behaviour layer)."""
        f = getattr(self.sim, "fields", {}).get("clock")
        if f is None:
            raise KeyError(
                f"scene {self.scene_id} has no clock (the clock field of the behaviour layer), so the time of day cannot be set"
            )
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
            raise KeyError(
                f"no rocker switch {name!r} (it must be the name of a BistableRocker behaviour in the behaviour layer, e.g. switch_door_0)"
            )
        if state not in ("on", "off"):
            raise KeyError(f"the state of switch {name} can only be on / off, not {state!r}")
        from robocare.behaviors import switches

        switches.put_rocker(self.model, self.data, b, state == "on")

    _look_switches = ()  # the rockers lamps_follow_look turned: [(rocker, their state before: joint, spring and behaviour state)]

    def lamps_follow_look(self):
        """The rockers start on the side that lights each lamp as the scene's look starts it (by day every lamp; at night the room's
        presets; lights=all_on every light), so the switch, the lamp and the picture agree in a scene built without a task. The adapters
        call this once the look and the behaviours exist. A task's opening (apply_initial) first puts these rockers back and then sets
        its own switches and the by-day rule, so a task's starting lights are the task's."""
        from robocare.behaviors import switches

        sim = getattr(self, "sim", None)
        if sim is None or not getattr(self, "scene_look", None):
            return []
        m, d = self.model, self.data
        before = {}
        for n, b in sim.behaviors.items():
            if type(b).__name__ == "BistableRocker":
                j = m.joint(b._bind["joint"]).id
                a, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
                before[n] = (
                    j,
                    a,
                    v,
                    float(d.qpos[a]),
                    float(d.qvel[v]),
                    float(m.jnt_stiffness[j]),
                    float(m.qpos_spring[a]),
                    float(m.dof_damping[v]),
                    dict(b.s),
                )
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

    def lamps_on_by_day(self, declared=(), *, room=None):
        """Start daytime room lighting without overriding explicit switches or independent device lights."""
        sim = self.sim.rooms[room] if room else getattr(self, "sim", None)
        room = room or getattr(self, "scene_id", None)
        lamps = [b for b in (getattr(sim, "behaviors", None) or {}).values() if type(b).__name__ == "Lamp"]
        for b in lamps:
            sw = b._bind.get("switch") or []
            srcs = [s.rsplit(".", 1)[0] for s in ([sw] if isinstance(sw, str) else sw)]
            if any(r in declared for r in srcs):
                continue
            # Match the connected home. A projector and an aquarium are
            # devices with their own latches, not daylight room lights.
            if b._bind.get("light", "").rsplit("/", 1)[-1] in ("star_projector_led", "aquarium_light"):
                continue
            if "button" in b._bind and b.s.get("_lvl", 0) == 0:
                b.s["_lvl"] = 1
        from robocare.behaviors import (
            switches,  # rocker lamps (not a door contact, a cabinet light): the first rocker turned over
        )

        def daytime(lamp):
            # Bedroom path lighting is independent of general daytime lighting.
            return not (room == "s01" and lamp._bind.get("light") == "night_light_glow")

        switches.lamps_follow(sim, self.model, self.data, daytime, skip=set(declared))

    def jitter_candidates(self, exclude, max_mass):
        ex = tuple(exclude)
        return sorted(
            n for n, o in self.objects.items() if o["mass"] <= max_mass and not n.startswith(ex) and not self._welded(o)
        )

    def _apply_jitter(self, offsets):
        """The perturbation of objects must not create visible initial intersections. The episode record keeps the offsets actually applied."""
        m, d = self.model, self.data
        originals = {}

        def overlaps():
            result = {}
            for contact in d.contact[: d.ncon]:
                a, b = sorted(map(int, contact.geom))
                if a >= 0 and contact.dist < -0.003:
                    result[(a, b)] = min(result.get((a, b), 0.0), float(contact.dist))
            return result

        mujoco.mj_forward(m, d)
        initial = overlaps()
        for name, (dx, dy, yaw) in offsets.items():
            adr = self.objects[name]["qadr"]
            q = d.qpos[adr : adr + 7]
            originals[name] = (adr, q.copy())
            q[:2] += (dx, dy)
            h = np.radians(yaw) / 2
            rot = np.array([np.cos(h), 0.0, 0.0, np.sin(h)])
            mujoco.mju_mulQuat(q[3:7], rot, q[3:7].copy())
        while originals:
            mujoco.mj_forward(m, d)
            reject = set()
            for pair, depth in overlaps().items():
                if depth < initial.get(pair, 0.0) - 0.001:
                    reject.update(self._body_owner.get(int(m.geom_bodyid[g])) for g in pair)
            reject.intersection_update(originals)
            if not reject:
                break
            for name in reject:
                adr, q = originals.pop(name)
                d.qpos[adr : adr + 7] = q
                offsets[name] = (0.0, 0.0, 0.0)

    def _welded(self, o):
        m = self.model
        return any(
            m.eq_type[e] == mujoco.mjtEq.mjEQ_WELD and (m.eq_obj1id[e] in o["bodies"] or m.eq_obj2id[e] in o["bodies"])
            for e in range(m.neq)
        )

    # ---------------- checkpoints, hashes, reconstructable frames ----------------
    # Components whose private state is saved generically (harness/capture.py), each with the packages its own objects come from.
    PRIVATE_OWN = dict(robot=("robocare.robots",), resident=("robocare.resident",), sim=("robocare.behaviors",))

    # Scene helpers that keep state between steps and are not part of the behaviour layer, the resident or the robot (S01: the tracker
    # that lays the worn cannula's hose). A scene puts them here by name; their attributes are saved and restored with a checkpoint.
    scene_parts = None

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
        """The private state of member k's port (physical state), saved like the resident's."""
        from . import capture as generic

        mb = self.members[k]
        if not (type(mb).__module__ or "").startswith(self.PRIVATE_OWN["resident"]):
            return None
        base = self.__dict__.setdefault("_private_base", {})
        key = f"member{k}"
        if key not in base:
            base[key] = generic.baseline(mb, self.PRIVATE_OWN["resident"])
        return generic.save(mb, self.PRIVATE_OWN["resident"], base[key])

    def prepare_recovery(self):
        """Fingerprint large constant tables at the opening, before any agent actions."""
        generic = self._generic()
        self._private_base = {}
        for name, own in self.PRIVATE_OWN.items():
            obj = getattr(self, name)
            if (type(obj).__module__ or "").startswith(own + ("benchmark.",)):
                self._private_base[name] = generic.baseline(obj, own)
        for k, member in enumerate(self.members):
            self._private_base[f"member{k}"] = generic.baseline(member, self.PRIVATE_OWN["resident"])

    def _feedback(self):
        # After mj_step these observations still describe the force/position stage
        # just before integration. A fresh mj_forward would feed the controller
        # slightly different gravity compensation on its very next step.
        d = self.data
        fields = (
            "qfrc_bias",
            "qfrc_actuator",
            "qacc",
            "actuator_force",
            "sensordata",
            "site_xmat",
            "site_xpos",
            "cam_xmat",
            "cam_xpos",
        )
        if self.sleep:
            # Sleeping subtrees retain the last factors from *before* they
            # stopped. Forward only rebuilds awake rows. On a later wake the
            # solver must see the saved rows, not those from another episode.
            fields += ("cdof", "cinert", "crb", "M", "qLD", "qLDiagInv")
        feedback = {k: getattr(d, k).copy() for k in fields}
        ids = sorted(self.robot_bodies)
        return feedback, ids, {k: getattr(d, k)[ids] for k in ("xpos", "xmat", "xquat", "xipos")}

    def capture(self):
        """Read state at a call boundary. Never forward, restore or wake the live scene."""
        el = self.resident.capture_state() if hasattr(self.resident, "capture_state") else None
        sim_state = self.sim.capture_state()
        sl = self._sleep_state()
        out = dict(
            sim=sim_state,
            feedback=self._feedback(),
            actuator_limits=self.model.actuator_forcerange.copy(),
            resident=el,
            robot=self.robot.capture_state(),
            resident_private=self._private("resident"),
            robot_private=self._private("robot"),
            sim_private=self._private("sim"),
            physics=self._step_module().capture_state(self.data),
            sleep=sl,
            speed_hist=list(self._speed_hist),
            last_speed=self.last_speed,
            scene_parts={k: self._generic().save(o, ()) for k, o in (self.scene_parts or {}).items()},
            sounds_seen=self._sounds_seen,
        )
        if sl is not None:
            out["contacts"] = contacts.Contacts.of(self.model, self.data).capture_state()
            out["prev_ctrl"] = copy.deepcopy(self._sim_speed.previous_control(self.model, self.data))
        if self.members:  # only with household members: a room without them keeps its checkpoint as before
            out.update(
                members=[mb.capture_state() if hasattr(mb, "capture_state") else None for mb in self.members],
                members_private=[self._member_private(k) for k in range(len(self.members))],
            )
        return out

    def restore(self, st):
        from . import capture as generic

        self.model.actuator_forcerange[:] = st["actuator_limits"]
        self.sim.restore_state(st["sim"])
        if st["resident"] is not None:
            self.resident.restore_state(st["resident"])
        self.robot.restore_state(st["robot"])
        self._sounds_seen = st["sounds_seen"]
        for which in ("sim", "resident", "robot"):
            if st.get(which + "_private") is not None:
                generic.graft(getattr(self, which), st[which + "_private"])
        # Keep the speed window across restores. Earlier checkpoints did not store it.
        self._speed_hist = list(st.get("speed_hist", ()))
        self.last_speed = st.get("last_speed", 0.0)
        for k, mb in enumerate(self.members):
            if (st.get("members") or [None] * len(self.members))[k] is not None:
                mb.restore_state(st["members"][k])
            blob = (st.get("members_private") or [None] * len(self.members))[k]
            if blob is not None:
                generic.graft(mb, blob)
        self._step_module().restore_state(self.data, st["physics"])
        for k, blob in (st.get("scene_parts") or {}).items():
            generic.graft(self.scene_parts[k], blob)
        if st.get("sleep") is not None:
            self._sim_speed.restore_sleep(self.model, self.data, st["sleep"], st["prev_ctrl"])
            contacts.Contacts.of(self.model, self.data).restore_state(st["contacts"])
        else:
            mujoco.mj_forward(self.model, self.data)
        fields, ids, poses = st["feedback"]
        for key, value in fields.items():
            getattr(self.data, key)[:] = value
        for key, value in poses.items():
            getattr(self.data, key)[ids] = value

    @staticmethod
    def _generic():
        from . import capture

        return capture

    @staticmethod
    def _step_module():
        from robocare.physics import step

        return step

    def state_hash(self, *, legacy=False):
        d = self.data
        # Include the sleep counters and cached contacts that survive a restore.
        extra = (
            (np.asarray(d.tree_asleep).tobytes() + contacts.Contacts.of(self.model, d).digest().encode())
            if self.sleep
            else b""
        )
        state = d.qpos.tobytes() + d.qvel.tobytes() + d.mocap_pos.tobytes() + np.float64(d.time).tobytes() + extra
        if legacy:
            return sha(state)[:16]
        return "v2:" + sha(state + d.mocap_quat.tobytes())[:16]

    def motion_vector(self):
        """What the motion record keeps of a moment: every joint position, then the mocap positions and orientations. With the visual
        state in the log (screens, lamps) it rebuilds any frame offline."""
        d = self.data
        return np.concatenate([d.qpos, d.mocap_pos.ravel(), d.mocap_quat.ravel()])
