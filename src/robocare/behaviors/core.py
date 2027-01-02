"""Framework for stateful object behaviours: ports, the behaviour base class, World.

Three layers: the asset (MJCF) holds only joints, constraints and named frames; behaviour types are reusable mechanisms;
the scene supplies only a binding table (a plain list of dicts that can be written as YAML).
A behaviour's step(inputs, dt) receives only the inputs it declares and returns values for its declared outputs; the framework
writes them into MuJoCo or records them in the visual timeline.

Call order: every physics step runs mj_step first, then world.step(). Contact and constraint forces exist only after mj_step;
limits, springs and targets a behaviour writes take effect on the next physics step (one step late, 1 ms). Pose inputs are those at
the start of mj_step, so they are one step old as well.
"""

import bisect
import copy
import difflib
import json
import math
import weakref
from functools import partial

import mujoco
import numpy as np

from robocare import acceleration
from robocare.names import UnknownName, resolve
from robocare.physics import contacts, speed

from . import events
from . import fields as F
from .contracts import BindingError, Obs

# Preserve the public pickle path and share the module name with Port as before.
BindingError.__module__ = Obs.__module__ = __name__


def geometry_key(a):
    # MuJoCo reuses the same array views even across teleports and restores.
    a = np.asarray(a)
    return a.shape, a.dtype, a.strides, a.tobytes()


def _targets(binding):
    """The names in a port's binding value: one name, or the values of a list or dict (a many-port)."""
    return (
        list(binding.values())
        if isinstance(binding, dict)
        else list(binding)
        if isinstance(binding, (list, tuple))
        else [binding]
    )


def _reach(m, d, j):
    """A hinge's reach: the farthest point of the part it moves (its body and everything under it) from the axis, from the geoms' box
    corners (materials.joint_measure measures it the same way); None for other joints or a part without geoms."""
    if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
        return None
    under = np.zeros(m.nbody, bool)
    under[m.jnt_bodyid[j]] = True
    for b in range(int(m.jnt_bodyid[j]) + 1, m.nbody):  # a body's parent comes before it
        under[b] = under[m.body_parentid[b]]
    sub = np.flatnonzero(under[m.geom_bodyid])
    if not len(sub):
        return None
    ax, p = d.xaxis[j], d.xanchor[j]
    sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    box = m.geom_aabb[sub]
    loc = box[:, None, :3] + sg[None] * box[:, None, 3:]
    gp = np.einsum("gij,gkj->gki", d.geom_xmat[sub].reshape(-1, 3, 3), loc) + (d.geom_xpos[sub] - p)[:, None]
    return float(np.linalg.norm(gp - (gp @ ax)[..., None] * ax, axis=-1).max())


class Port:
    __slots__ = ("kind", "doc", "required", "many")

    def __init__(self, kind, doc="", required=True, many=False):
        self.kind, self.doc, self.required, self.many = kind, doc, required, many


In = Out = Port

# ---- Parked twins (the stand-in cap of a threaded cap, etc.): when the scene is set up (s01.apply_state -> s01_bindings.park_twins)
# their collision and display are switched off and a large damping holds them in place, so they are neither knocked away nor drawn
# even without a behaviour. The compile-time values are kept here (per model); a body_collide binding that takes "the original values"
# looks here first, so parking before binding still restores the compile-time values when the twin is released.
_PARKED = weakref.WeakKeyDictionary()
PARK_DAMPING = (
    1e7  # N·s/m (rotation N·m·s/rad): damping of a twin's free joint; it acts only on the twin's own degrees of freedom
)
# and couples to nothing else
# A parked body with degrees of freedom is also held still: its velocity is zeroed and robocare.physics.speed.hold keeps it where it
# is (asleep with sleeping on, its weight carried back with sleeping off); releasing it (body_collide on) gives back the applied forces
# recorded at the first park.


def _subtree(m, b):
    return [k for k in range(b, m.nbody) if k == b or _under(m, k, b)]


def _under(m, k, b):
    while k > 0:
        k = int(m.body_parentid[k])
        if k == b:
            return True
    return False


def _hold(m, d, P, on):
    """Hold the parked body of record P still (on) or let it go, giving back the applied forces recorded when it was first parked (off)."""
    if not len(P["dofs"]):
        return
    if on:
        d.qvel[P["dofs"]] = 0.0
        speed.hold(m, d, P["sub"], True)
    else:
        speed.hold(m, d, P["sub"], False)
        d.xfrc_applied[P["sub"]] = P["xfrc"]


def park_body(m, d, body, qpos=None):
    """Park body (name or id): zero its geoms' collision bits and alpha, add PARK_DAMPING to its degrees of freedom and hold it exactly
    in place (_hold: zero velocity, its weight carried back); with qpos (7 numbers) also put its free joint at that pose first. The first
    call records the compile-time values (calling again is fine). A body without degrees of freedom (an instance welded in place) only
    gets collision and display switched off."""
    b = body if isinstance(body, (int, np.integer)) else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    if b < 0:
        raise BindingError(f"park_body: no body {body!r}")
    gs = speed.body_geoms(m, b)  # with the pieces split_static cut off a static body (an instance welded in place)
    sub = np.array(_subtree(m, b), int)  # the body and what it carries: all of it is held still
    dofs = np.concatenate([np.arange(m.body_dofadr[k], m.body_dofadr[k] + m.body_dofnum[k]) for k in sub]).astype(int)
    reg = _PARKED.setdefault(m, {})
    if b not in reg:
        reg[b] = dict(
            gs=gs,
            ct=m.geom_contype[gs].copy(),
            ca=m.geom_conaffinity[gs].copy(),
            a=m.geom_rgba[gs, 3].copy(),
            bct=int(m.body_contype[b]),
            bca=int(m.body_conaffinity[b]),
            dofs=dofs,
            damp=m.dof_damping[dofs].copy(),
            sub=sub,
            xfrc=d.xfrc_applied[sub].copy(),
        )
    m.geom_contype[gs], m.geom_conaffinity[gs], m.geom_rgba[gs, 3] = 0, 0, 0
    m.dof_damping[dofs] = PARK_DAMPING
    if qpos is not None and m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE:
        j = m.body_jntadr[b]
        d.qpos[m.jnt_qposadr[j] : m.jnt_qposadr[j] + 7] = qpos
    _hold(m, d, reg[b], True)
    return b


def parked(m, b):
    """The compile-time values recorded by park_body (None for a body that was never parked)."""
    return _PARKED.get(m, {}).get(int(b))


IN_KINDS = {
    "joint_pos": "joint position (rad for hinge, m for slide); binding value: joint name",
    "joint_vel": "joint velocity (rad/s or m/s); binding value: joint name",
    "contact_force": "sum of normal contact forces between two bodies (each including its child bodies) (N); binding value: [body, body]",
    "constraint_force": "force a weld constraint applies to its body2 (world frame, N, three numbers); binding value: constraint name",
    "body_pose": "body pose (position, 3×3 rotation matrix); binding value: body name",
    "frame_pose": "pose of a named frame (position, 3×3 rotation matrix); binding value: name in the frames table, MuJoCo site name or body name",
    "mesh_ray_distance": "nearest distance along the frame's z axis to the collision mesh of a given body (m), -1 if no hit; "
    "binding value: [frame, body]",
    "observable": "public state quantity of another behaviour or field; binding value: 'behaviour.key' or '@field.key'",
    "time": "simulation time (s); needs no binding",
}
OUT_PHYS = {
    "joint_range": "joint limits (lower, upper), None restores the original; binding value: joint name",
    "joint_spring": "joint spring (stiffness, rest position); binding value: joint name",
    "joint_damping": "joint damping, None restores the original; binding value: joint name",
    "joint_frictionloss": "joint dry friction, None restores the original; binding value: joint name",
    "joint_force": "force/torque on the joint (writes qfrc_applied, overwriting it; no other code may write the same dof); binding value: joint name",
    "joint_qpos": "set the joint position directly and zero its velocity (only for discrete events such as a cap coming off); "
    "binding value: joint name",
    "actuator_target": "actuator target (ctrl); binding value: actuator name",
    "equality_active": "constraint on/off; binding value: constraint name",
    "equality_capture": "writing True sets the weld's relative pose to the two bodies' current relative pose (so switching it on does not jump); "
    "binding value: constraint name",
    "body_collide": "switches a body's collision and its MuJoCo visibility on/off together and records visible:<body> in the visual timeline; "
    "binding value: body name",
    "body_inertial": "body mass, centre of mass and inertia (mass kg, CoM in body coordinates [3], quaternion of the principal axes [4], "
    "principal inertia [3]), None restores the original; at the end of the step the framework recomputes MuJoCo's derived "
    "quantities (subtree mass, inverse weights, M0); does not wake anything, call World.wake() for that; binding value: body name",
}
OUT_VIS = {
    "visible": "shown/hidden (bool)",
    "emission": "intensity of a light or emissive material (a number 0–1, or [intensity, r, g, b])",
    "image": "key of a texture/picture (string)",
    "text": "displayed text (string)",
    "value": "a number interpreted by the renderer (needle angle, liquid level fraction and the like)",
}
# Model arrays a behaviour may change, by output kind; a snapshot stores only the ones in use
MODEL_ARRAYS = {
    "joint_range": ("jnt_range", "jnt_limited"),
    "joint_spring": ("jnt_stiffness", "qpos_spring", "dof_damping"),
    "joint_damping": ("dof_damping",),
    "joint_frictionloss": ("dof_frictionloss",),
    "equality_capture": ("eq_data",),
    "body_collide": ("geom_contype", "geom_conaffinity", "geom_rgba", "body_contype", "body_conaffinity"),
    "body_inertial": (
        "body_mass",
        "body_ipos",
        "body_iquat",
        "body_inertia",
    ),  # derived quantities (subtree mass, inverse weights, M0) are
    # recomputed from these by _flush_inertial on restore
}
STATE = mujoco.mjtState.mjSTATE_INTEGRATION


FEEDBACK_ALPHA = 0.5  # fraction of the stability limit a sampled feedback gain may use (see stable_gain)


def stable_gain(gain, m_eff, period, order=1, alpha=FEEDBACK_ALPHA):
    """The gain a feedback law on a joint may use: at most alpha x the stability limit of an explicit, sampled law. A torque
    g x (speed error) recomputed every period T on a joint of effective inertia M diverges when g T / M > 2 (each sample overshoots
    the target by more than it corrects); a stiffness k x (position error) when k T^2 / M exceeds about 2. So the gain is capped
    at alpha M / T (order 1, a speed gain) or alpha M / T^2 (order 2, a position gain): a motor controlled at a sample rate cannot
    have a bandwidth above what that rate allows. Continuous in M; a gain under the cap is returned unchanged (the same number).
    m_eff None (the joint not bound): gain unchanged."""
    if m_eff is None:
        return gain
    cap = alpha * float(m_eff) / float(period) ** order
    return gain if gain <= cap else cap


class Behavior:
    """Base class of behaviour types. A subclass defines:
    inputs / outputs: {role: Port}; observables: {key: Obs}; params: {name: (default, unit, description)}; fields: names of the fields used.
    All state that must persist across steps goes into self.s (numbers, strings, lists, dicts only); the framework snapshots and restores
    it from there. A public state quantity is the key of the same name in self.s.
    """

    inputs, outputs, observables, params, fields = {}, {}, {}, {}, ()
    name_params = ()  # parameters whose values refer to local bodies or behaviours, qualified on room attachment
    every_s = 0.0  # simulated seconds between computations (0: every physics step); see steps_of
    _ready = None  # optional local input subscription, bound once per World
    bind_defaults = {}  # optional role -> role whose binding value it takes when it is not bound itself (same joint, other kind)
    contract = ""  # requirements on the asset (which joints and frames), written into the generated documentation
    feedback = ()  # joint_force outputs computed by a feedback law (a torque from the joint's own speed or position): for each one
    # bound to a single joint, inp["<role>.m_eff"] is that joint's live effective inertia (mass matrix diagonal,
    # armature included) and inp["<role>.damping"] its viscous damping; see stable_gain

    def __init__(self, name, params):
        self.name, self.s, self.f = name, {}, {}
        unknown = set(params) - set(self.params)
        if unknown:
            raise BindingError(
                f"behaviour {name} ({type(self).__name__}) has no parameters {sorted(unknown)}; "
                f"available parameters: {sorted(self.params)}"
            )
        self.p = {k: copy.deepcopy(v[0]) for k, v in self.params.items()}
        self.p.update(params)

    def setup(self, info):
        """Called once after binding. info[role] is static information about the bound object (range/qpos0/pos of a joint, ctrl of an
        actuator, etc.). Initialise self.s here. May return {output role: value}, which the framework writes once right away (optional
        outputs that are not bound are skipped)."""

    def step(self, inp, dt):
        """inp: {role: value}. Returns {output role: value} or None."""

    def command(self, verb, inp, **kw):
        """Discrete interaction sent through World.command from outside (the robot tool layer, resident scripts); unsupported by default."""
        raise BindingError(f"behaviour {self.name} ({type(self).__name__}) does not support command {verb}")


TYPES = {}


def register(cls):
    TYPES[cls.__name__] = cls
    return cls


def _mat(quat):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(quat, float))
    return m.reshape(3, 3)


_BATCH = None  # the batch of batched_flushes while one is open


class batched_flushes:
    """While open, a World flush that takes the full mj_setConst path (a model with tendons: the whole home) only records the World;
    flush() / leaving runs ONE full setConst (on the last such World's scratch MjData). Without it, building the home's
    Worlds calls it once per World (7 calls x 3.1 s with nobody in the home, 14 x 3.6 s with the people); mj_setConst derives the
    model's constants from the model's current values (masses, inertias, geom masks and poses at qpos0), so the last call alone gives
    the result of the whole sequence as long as nothing between the calls reads those constants for a result that is kept. The caller
    places flush() right where the last call happened (benchmark/home/bindings.attach: before the last mj_forward); the built model, data and rollouts are
    bit-identical to the unbatched build's.
    Off (enabled False): nothing changes."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.calls = 0

    def __enter__(self):
        global _BATCH
        self.outer = _BATCH
        if self.enabled and _BATCH is None:
            _BATCH = self.pending = _Pending()
        else:
            self.pending = None
        return self

    def flush(self):
        if self.pending:
            w = self.pending.last
            self.pending.clear()
            w._full_set_const()
            self.calls += 1

    def __exit__(self, *exc):
        global _BATCH
        try:
            if exc[0] is None:
                self.flush()
        finally:
            if self.pending is not None:
                _BATCH = self.outer
        return False


class _Pending:
    def __init__(self):
        self.last, self.n = None, 0

    def add(self, w):
        self.last, self.n = w, self.n + 1

    def clear(self):
        self.last, self.n = None, 0

    def __bool__(self):
        return self.last is not None


_PORT_MASKS = (
    weakref.WeakKeyDictionary()
)  # World -> the body masks of its contact-force ports stacked (derived, not checkpointed)


def steps_of(every_s, dt):
    """The physics steps between two computations of a behaviour or field that runs every `every_s` simulated seconds: at least 1, so
    0 means every step. The cadence is the same in simulated time at any timestep (every_s = 0.05: 25 steps at 2 ms, 50 at 1 ms); the
    step itself is given the elapsed time (dt x steps)."""
    return max(1, int(round(float(every_s) / float(dt))))


# These fields use the current contact snapshot. Stock liquid updates
# defer all model changes to the two wake / inertial barriers below.
_PASSIVE_FIELDS = (F.ClockField, F.HeatField, F.LightField, F.LiquidField, F.SignalField, F.SoundField)


def finish_step(w, k, dt, checked=None):
    """Run the same post-device barriers in room and HOME mode.

    A HOME reader may carry a contact check into the next world only
    across stock fields. Custom fields can write to the model directly.
    """
    if w._wake:
        checked = None
        w._do_wake()
    t = w.data.time
    for field in w._fsteps:
        if k % field.every == 0:
            if checked is not None and (type(field) not in _PASSIVE_FIELDS or "step" in vars(field)):
                checked = None
            field.step(t, dt * field.every)
    if w._idirty and w.inertial_due():
        checked = None
        w._flush_inertial()
    if w._wake:
        checked = None
        w._do_wake()
    return checked


class World:
    """Connects a binding table to a compiled model.

    bindings: [{"name":..., "type":..., "bind": {role: target}, "params": {...}, "every_s": seconds}, ...]
    frames: {frame name: {"body": body name, "pos": [x,y,z], "quat": [w,x,y,z]}}, adds named frames to assets that have no site
    fields: {field name: config}, see fields.py
    """

    def __init__(self, model, data, bindings, frames=None, fields=None):
        self.model, self.data = model, data
        self.frames = dict(frames or {})
        self.k = 0
        self._event_epoch = object()
        self._clock = lambda: data.time
        self._settled = False
        self._wake, self._wlast, self.wake_count = False, {}, 0  # sleep handling: see _waking
        self._qheld = {}  # behaviour name -> its joint_qpos outputs written last time: see _hold_ended
        self.dt = float(model.opt.timestep)
        self.timeline = Timeline()
        self.visual_state = self.timeline.state
        self.fields = F.make(fields or {}, self)
        self._fsteps = list(self.fields.values())
        for f in self._fsteps:
            f.every = steps_of(f.every_s, self.dt)  # the field's cadence in steps at this timestep (read by step())
        self.behaviors, self.bindings = {}, []
        self._writers_seen, self._arrays, self._orig = {}, set(), {}
        self._cports = []
        self._idirty, self._imod, self._iorig, self._d0 = (
            set(),
            {},
            None,
            None,
        )  # changed body masses: see _flush_inertial
        self._iconst, self._igeo, self._need_full = {}, {}, False
        for b in bindings:
            self._construct(b)
        for b in self.bindings:
            self._wire(b)
        for beh in self.behaviors.values():
            missing = [k for k in beh.observables if k not in beh.s]
            if missing:
                raise BindingError(
                    f"behaviour type {type(beh).__name__} declares observables {missing} but setup() does not initialise them"
                )
        self._order = [(beh, beh._every, beh._readers, beh._writers, beh._inp) for beh in self.behaviors.values()]
        self._obs_keys = [(f"{n}.{k}", beh.s, k) for n, beh in self.behaviors.items() for k in beh.observables]
        self._flush_inertial()  # masses written in setup (containers that start with water)

    # ---------------- binding ----------------
    def _id(self, kind, name, who):
        try:
            return resolve(self.model, kind, name)
        except UnknownName as e:
            raise BindingError(f"{who}: {e}") from None

    def _construct(self, b):
        name, tname = b.get("name"), b.get("type")
        if not name or name in self.behaviors:
            raise BindingError(f"binding without a name or with a duplicate name: {b}")
        if tname not in TYPES:
            raise BindingError(f"behaviour {name}: no behaviour type {tname!r}; existing types: {sorted(TYPES)}")
        cls = TYPES[tname]
        beh = cls(name, b.get("params", {}))
        bind = b.get("bind", {})
        for r, src in cls.bind_defaults.items():
            if r not in bind and src in bind:
                bind = {**bind, r: bind[src]}
        roles = {**cls.inputs, **cls.outputs}
        unknown = set(bind) - set(roles)
        if unknown:
            raise BindingError(
                f"behaviour {name} ({tname}) has no binding roles {sorted(unknown)}; available roles: {sorted(roles)}"
            )
        for r, p in roles.items():
            if p.kind in OUT_VIS and not p.many:
                continue  # a visual output may stay unbound: behaviour.role is used as the target name
            if p.required and p.kind != "time" and r not in bind:
                raise BindingError(
                    f"behaviour {name} ({tname}) lacks the required binding {r!r} ({p.kind}: {p.doc}). {cls.contract}"
                )
        for fn in cls.fields:
            beh.f[fn] = self.fields[fn]
        if "every" in b:
            raise BindingError(
                f"behaviour {name} ({tname}): the binding key 'every' (a step count) is now 'every_s' (simulated seconds)"
            )
        beh._every = steps_of(b.get("every_s", cls.every_s), self.dt)
        beh._bind = bind
        self.behaviors[name] = beh
        self.bindings.append(b)

    def _each(self, port, target, fn):
        """The binding value of a many-port may be a list or a dict; apply fn to each element."""
        if not port.many:
            return fn(target)
        if isinstance(target, dict):
            return {k: fn(v) for k, v in target.items()}
        if isinstance(target, (list, tuple)):
            return [fn(v) for v in target]
        raise BindingError(f"the binding value of a multi-value port must be a list or a dict, got {target!r}")

    def _wire(self, b):
        name = b["name"]
        beh, bind = self.behaviors[name], self.behaviors[b["name"]]._bind
        who = f"behaviour {name} ({b['type']})"
        info, readers, writers, inp = {"dt": self.dt}, [], {}, {}
        # Only a concrete class may opt in: neither inherited policies nor scene options.
        # Skipped inputs become None. Both step and later commands must leave them unused.
        local = vars(type(beh))
        if derive := local.get("_derive_inputs"):
            bind = beh._bind = derive(beh, self, bind)
        contact_trees = set()
        frames, welds = local.get("_demand_frames", {}), local.get("_demand_welds", {})
        demand = local.get("_read_if", {})
        for r, p in beh.inputs.items():
            if p.kind == "time":
                readers.append((r, self._clock))
                continue
            if r not in bind:
                continue
            got = self._each(p, bind[r], lambda t, r=r, p=p: self._reader(p.kind, t, f"{who} input {r}"))
            info[r] = self._each(p, got, lambda x: x[1])
            fns = self._each(p, got, lambda x: x[0])
            if p.kind == "contact_force" and r in local.get("watch", ()):
                for read in _targets(fns) if p.many else (fns,):
                    contact_trees.update(getattr(read, "_trees", (-1,)))
            if not p.many:
                readers.append((r, fns))
            elif isinstance(fns, dict):
                readers.append((r, lambda fns=tuple(fns.items()): {k: f() for k, f in fns}))
            elif p.kind == "constraint_force" and r in welds and len(fns) > 1:
                readers.append((r, partial(self._selected_welds, tuple(fns), beh, welds[r])))
            else:
                readers.append((r, lambda fns=tuple(fns): [f() for f in fns]))
            if p.kind == "frame_pose" and r in frames:
                source, needed = frames[r]
                # The scheduler fills inp in declaration order, reusing the dict each tick.
                if not any(role == source for role, _ in readers[:-1]):
                    raise BindingError(f"{who}: {r} requires earlier input {source}")
                _, read = readers[-1]
                readers[-1] = (r, lambda read=read, needed=needed, src=source: read() if needed(inp[src]) else None)
            if r in demand:
                requires, needed = demand[r]
                if not set(requires).issubset(role for role, _ in readers[:-1]):
                    raise BindingError(f"{who}: {r} requires earlier inputs {requires}")
                _, read = readers[-1]
                readers[-1] = (r, lambda read=read, needed=needed: read() if needed(beh, inp) else None)
        for r, p in beh.outputs.items():
            if r not in bind:
                if (
                    p.kind in OUT_VIS and not p.many
                ):  # unbound visual output: behaviour.role is the key, still recorded in the timeline
                    writers[r] = self._writer(p.kind, f"{name}.{r}", who, r)
                continue
            got = self._each(p, bind[r], lambda t, r=r, p=p: self._writer(p.kind, t, who, r))
            if not p.many:
                writers[r] = got
            elif isinstance(got, dict):
                writers[r] = lambda v, got=got: [got[k](x) for k, x in v.items()]
            else:
                writers[r] = lambda v, got=got: [w(x) for w, x in zip(got, v)]
            info.setdefault(r, self._each(p, bind[r], lambda t, p=p: self._info(p.kind, t)))
        for r in beh.feedback:  # the live effective inertia of a feedback-driven joint: the diagonal of the mass
            p = beh.outputs[r]  # matrix (data.M, lower-triangular CSR: a row's last entry), armature included
            if r in bind and p.kind == "joint_force" and not p.many:
                j = self._id("joint", bind[r], f"{who} output {r}")
                v = int(self.model.jnt_dofadr[j])
                readers.append(
                    (f"{r}.m_eff", partial(self.data.M.item, int(self.model.M_rowadr[v] + self.model.M_rownnz[v] - 1)))
                )
                readers.append((f"{r}.damping", partial(self.model.dof_damping.item, v)))
        m = self.model
        beh._qtrees = {
            r: tuple(sorted({int(m.body_treeid[m.jnt_bodyid[self._id("joint", t, who)]]) for t in _targets(bind[r])}))
            for r, p in beh.outputs.items()
            if p.kind == "joint_qpos" and r in bind
        }
        beh._readers, beh._writers, beh._inp = readers, writers, inp
        for r, v in (
            beh.setup(info) or {}
        ).items():  # setup may return one-off static outputs (stiffness of a return spring and the like)
            if r in writers:
                writers[r](v)

        # Explicit opt-in on the concrete class only. A subclass may add
        # additional timers or writers which must run on every turn.
        if "ordered_inputs" in local:
            events.bind_presses(self, beh, local["ordered_inputs"])
        if "watch" in local and not beh._qtrees:
            beh._ready = events.subscribe(self, beh, local["watch"], tuple(sorted(contact_trees)))
        if "force" in bind or "forces" in bind:
            self._bind_weld_sleep(beh, info)

    def _bind_weld_sleep(self, beh, info):
        """Skip a settled attachment only while its entire set of inputs stays unchanged.

        Tree wake-up is the first check. The normal dispatch loop still runs a
        full step and compares state before sleeping, so grace/hold/settling
        timers finish even if the attached bodies have stopped moving.
        """
        from .devices import DetachableLid, Hanging, PressFitPlug, SheetDispenser

        if type(self) is not World or type(beh) not in (DetachableLid, Hanging, PressFitPlug, SheetDispenser):
            return
        m, d = self.model, self.data
        ids, bodies, geometry = set(), set(), []
        for role, port in beh.inputs.items():
            if role not in info:
                continue
            for item in _targets(info[role]) if port.many else (info[role],):
                name = item["name"]
                if port.kind == "constraint_force":
                    eid = m.equality(name).id
                    if int(m.eq_objtype[eid]) != int(mujoco.mjtObj.mjOBJ_BODY):
                        return
                    ids.add(eid)
                    bodies.update((int(m.eq_obj1id[eid]), int(m.eq_obj2id[eid])))
                    continue
                body = item.get("body", name)
                if not body:
                    return
                bid = m.body(body).id
                bodies.add(bid)
                if port.kind == "joint_pos":
                    adr = m.jnt_qposadr[m.joint(name).id]
                    geometry.append(d.qpos[adr : adr + 1])
                elif port.kind in ("body_pose", "frame_pose"):
                    if port.kind == "frame_pose":
                        # Match _frame's resolution order. An array offset may alias mutable input.
                        if name in self.frames:
                            if type(self.frames[name].get("pos", ())) not in (tuple, list):
                                return
                        elif (site := mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)) >= 0:
                            geometry.extend((d.site_xpos[site], d.site_xmat[site]))
                            continue
                    geometry.extend((d.xpos[bid], d.xmat[bid]))
                else:
                    return
        trees = tuple(sorted({int(m.body_treeid[i]) for i in bodies if i >= 0 and m.body_treeid[i] >= 0}))
        if not ids or not trees:
            return
        ids = tuple(sorted(ids))
        single = ids[0] if len(ids) == 1 else None
        active = d.eq_active
        native = acceleration.current()
        sample = native.WeldInputs(active, ids) if native is not None and single is None else None
        cs = contacts.Contacts.of(m, d)
        moved = events.watch_poses(geometry)
        saved = previous = None
        attached = {Hanging: "hanging", DetachableLid: "attached"}.get(type(beh))
        clock = dict(beh._readers).get("t")
        gate = dict(dormant=False)

        def changed():
            nonlocal saved, previous
            if cs.CHECK_HELD or "step" in vars(beh):
                return True
            # Keep the first synchronization after a writer. Compare the
            # recorded forces and actual frame inputs, even within a tick.
            if not cs._held:
                cs._sync()
            if cs._just is not None and any(t in trees for t in cs._just):
                return True  # live rows may still coexist with the new record
            if single is not None:
                forces = bool(active[single]), cs._eq.get(single)
            elif sample is not None:
                forces = sample(cs._eq)
            else:
                forces = tuple((bool(active[e]), cs._eq.get(e)) for e in ids)
            pose_changed = not (attached and beh.s[attached]) and moved()
            current = beh.s, beh.p, forces
            was = previous
            previous = self.k
            if pose_changed or was != self.k - beh._every or saved != current:
                saved = copy.deepcopy(current)
                return True
            # SheetDispenser uses its clock when logging a pull or a command.
            if clock is not None and gate["dormant"]:
                beh._inp["t"] = clock()
            return False

        if native is not None:
            # Always sample contact forces and geometry at the scheduled point.
            sample = sample if sample is not None else native.WeldInputs(active, ids)
            gate["external"] = native.WeldGate(self, beh, cs, trees, sample, moved, attached, clock, gate)
        else:
            gate["external"] = changed
        beh._weld_gate = trees, gate

    def _info(self, kind, t):
        m, d = self.model, self.data
        if kind.startswith("joint"):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, t)
            a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
            n = 7 if m.jnt_type[j] == 0 else 1
            return dict(
                name=t,
                type=("free", "ball", "slide", "hinge")[m.jnt_type[j]],
                range=(float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1])),
                limited=bool(m.jnt_limited[j]),
                qpos0=m.qpos0[a : a + n].tolist() if n > 1 else float(m.qpos0[a]),
                pos=d.qpos[a : a + n].tolist() if n > 1 else float(d.qpos[a]),
                damping=float(m.dof_damping[v]),
                frictionloss=float(m.dof_frictionloss[v]),
                stiffness=float(m.jnt_stiffness[j]),
                inertia=float(m.dof_M0[v]),
                axis=m.jnt_axis[j].tolist(),
                body=m.body(m.jnt_bodyid[j]).name,
                reach=_reach(m, d, j),
            )
        if kind == "actuator_target":
            a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, t)
            return dict(
                name=t,
                ctrl=float(d.ctrl[a]),
                ctrlrange=tuple(m.actuator_ctrlrange[a]),
                limited=bool(m.actuator_ctrllimited[a]),
            )
        if kind in ("constraint_force", "equality_active", "equality_capture"):
            e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, t)
            return dict(
                name=t,
                active=bool(d.eq_active[e]),
                body1=m.body(m.eq_obj1id[e]).name,
                body2=m.body(m.eq_obj2id[e]).name,
            )
        if kind in ("body_pose", "frame_pose"):
            p, R = self._frame(t, "")[0]()
            return dict(name=t, pos=np.array(p), mat=np.array(R))
        return dict(name=t)

    def _frame(self, t, who):
        """Named frame -> function that reads its pose. Looked up in the frames table, then MuJoCo sites, then body names."""
        m, d = self.model, self.data
        if t in self.frames:
            fr = self.frames[t]
            b = self._id("body", fr["body"], f"{who} (body that frame {t} is attached to)")
            lp, lR = np.asarray(fr.get("pos", (0, 0, 0)), float), _mat(fr.get("quat", (1, 0, 0, 0)))
            xp, xm = d.xpos[b], d.xmat[b].reshape(3, 3)
            # Cache just the last exact transform, not a simulation time. A pose can be
            # rewritten within a tick. Return new arrays as before, even on a hit.
            # A list or tuple offset is copied on binding. An ndarray may be
            # edited or reshaped by its owner, so keep the full key below.
            native = acceleration.current()
            if native is not None and type(fr.get("pos", ())) in (list, tuple) and lp.flags.c_contiguous:
                return native.FramePose(xp, xm, lp, lR), b
            key = pos = rot = None

            def pose():
                nonlocal key, pos, rot
                current = xp.tobytes(), xm.tobytes(), lp.shape, lp.dtype, lp.tobytes()
                if key != current:
                    pos, rot = xp + xm @ lp, xm @ lR
                    key = current
                return pos.copy(), rot.copy()

            return pose, b
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, t) if isinstance(t, str) else -1
        if i >= 0:
            tup = (d.site_xpos[i], d.site_xmat[i].reshape(3, 3))
            return (lambda: tup), int(m.site_bodyid[i])
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, t) if isinstance(t, str) else -1
        if i >= 0:
            tup = (d.xpos[i], d.xmat[i].reshape(3, 3))
            return (lambda: tup), i
        near = difflib.get_close_matches(str(t), list(self.frames) + [m.site(j).name for j in range(m.nsite)], 5, 0.5)
        raise BindingError(
            f"{who}: frame {t!r} not found (not in the frames table, sites or bodies)"
            + (f"; similar names: {near}" if near else "")
            + ". If the asset lacks this frame, add it in World(frames=...): {name: {'body': body, 'pos': [...], 'quat': [...]}}"
        )

    def _subtree(self, name, who):
        m = self.model
        b = self._id("body", name, who)
        mask = np.zeros(m.nbody, bool)
        mask[b] = True
        for i in range(b + 1, m.nbody):  # bodies are numbered depth first: every child has a larger id than its parent
            mask[i] = mask[m.body_parentid[i]]
        if b == 0:
            mask[:] = False
            mask[0] = True  # world counts only its own geoms (floor, walls)
        return mask

    def _reader(self, kind, t, who):
        m, d = self.model, self.data
        if kind == "joint_pos":
            j = self._id("joint", t, who)
            return partial(d.qpos.item, int(m.jnt_qposadr[j])), self._info(kind, t)
        if kind == "joint_vel":
            j = self._id("joint", t, who)
            return partial(d.qvel.item, int(m.jnt_dofadr[j])), self._info(kind, t)
        if kind == "body_pose":
            b = self._id("body", t, who)
            tup = (d.xpos[b], d.xmat[b].reshape(3, 3))
            return (lambda: tup), self._info(kind, t)
        if kind == "frame_pose":
            f, b = self._frame(t, who)
            p, R = f()
            return f, dict(name=t, body=m.body(b).name, pos=np.array(p), mat=np.array(R))
        if kind == "mesh_ray_distance":
            if not isinstance(t, (list, tuple)) or len(t) != 2:
                raise BindingError(f"{who}: mesh ray distance needs [frame, body]")
            frame, _ = self._frame(t[0], who)
            subtree = self._subtree(t[1], who)
            geoms = np.flatnonzero(
                subtree[m.geom_bodyid]
                & (m.geom_type == int(mujoco.mjtGeom.mjGEOM_MESH))
                & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
            )
            if not len(geoms):
                raise BindingError(f"{who}: {t[1]} has no collision mesh")

            def distance():
                pos, rot = frame()
                hits = (mujoco.mj_rayMesh(m, d, g, pos, rot[:, 2]) for g in geoms)
                return min((hit for hit in hits if hit >= 0), default=-1.0)

            return distance, dict(name=list(t))
        if kind == "observable":
            if not isinstance(t, str) or "." not in t:
                raise BindingError(f"{who}: an observable is written as 'behaviour.key' or '@field.key', got {t!r}")
            if t.startswith("@"):
                fn, key = t[1:].split(".", 1)
                if fn not in self.fields:
                    raise BindingError(f"{who}: no field {fn!r}; existing fields: {sorted(self.fields)}")
                return partial(self.fields[fn].observe, key), dict(name=t)
            bn, key = t.rsplit(".", 1)
            if bn not in self.behaviors:
                raise BindingError(
                    f"{who}: no behaviour {bn!r}"
                    + (f"; similar names: {difflib.get_close_matches(bn, list(self.behaviors), 5, 0.5)}")
                )
            src = self.behaviors[bn]
            if key not in src.observables:
                raise BindingError(
                    f"{who}: behaviour {bn} ({type(src).__name__}) has no observable {key!r}; it has: {sorted(src.observables)}"
                )
            return partial(src.s.__getitem__, key), dict(name=t)
        if kind == "contact_force":
            if not isinstance(t, (list, tuple)) or len(t) != 2:
                raise BindingError(f"{who}: a contact force port binds [body, body], got {t!r}")
            self._cports.append((self._subtree(t[0], who), self._subtree(t[1], who)))
            return self._contact_reader(len(self._cports) - 1), dict(name=list(t))
        if kind == "constraint_force":
            e = self._id("equality", t, who)
            if int(m.eq_type[e]) != int(mujoco.mjtEq.mjEQ_WELD):
                raise BindingError(f"{who}: constraint {t!r} is not a weld, so no 3-D constraint force can be read")
            return partial(self._eqforce, e), self._info(kind, t)
        raise BindingError(f"{who}: no input port kind {kind!r}; available: {sorted(IN_KINDS)}")

    def _contact_reader(self, i):
        """Skip only empty membership for two sleeping subtrees, never a force."""
        direct = partial(self._contact, i)
        if type(self) is not World:
            return direct
        m, d = self.model, self.data
        a, b = self._cports[i]
        tree = m.body_treeid
        trees = tuple(int(t) for t in np.unique(tree[a | b]) if t >= 0)
        # A fixed counterpart is fine, but mocap can move independently.
        static = (a | b) & (tree < 0)
        if not trees or ((a & static).any() and (b & static).any()):
            return direct
        if (m.body_mocapid[m.body_rootid[static]] >= 0).any():
            return direct
        cs, awake = contacts.Contacts.of(m, d), d.tree_awake
        empty = None

        def read():
            nonlocal empty
            if not cs._scope or cs.CHECK_HELD or any(awake[t] for t in trees):
                return direct()
            if not cs._held:
                cs._sync()
            # A transition can leave the final live rows in place for this tick.
            if cs._prev is None or cs._just is not None or cs._cache is not None:
                return direct()
            # Neither sleeping body can gain a live contact without waking.
            # Recorded row membership is invalidated by reset, restore and
            # any change of the sleeping contact records.
            if empty == cs._ver:
                return 0.0
            table = cs.table()
            if not table.n or not len(self._contact_rows(table)[i]):
                empty = cs._ver
                return 0.0
            return direct()

        read._trees = trees
        return read

    def _contact(self, i):
        T = contacts.table(self.model, self.data)  # live and asleep contacts alike (src/robocare/physics/contacts.py)
        if T.n == 0:
            return 0.0
        rows = self._contact_rows(T)
        f = 0.0  # as Table.normal_between: the rows in table order, summed one by one
        for r in rows[i]:
            f += T.normal(r)
        return float(f)

    def _contact_rows(self, T):
        held = T.__dict__.setdefault(
            "_port_rows", {}
        )  # kept on the table: valid for its step, never part of a checkpoint
        rows = held.get(id(self))
        if rows is None:
            rows = held[id(self)] = self._port_rows(T)
        return rows

    def _port_rows(self, T):
        """The contact rows of each contact-force port (Table.rows_between of its two body masks), for all ports in one pass: only the
        rows with a port body on either side are looked at, in table order, so each port gets the same rows in the same order."""
        masks = _PORT_MASKS.get(self)
        if masks is None or len(masks[0]) != len(self._cports):
            PA = np.array([a for a, _ in self._cports], bool)
            PB = np.array([b for _, b in self._cports], bool)
            masks = PA, PB, (PA | PB).any(0), None, None
        PA, PB, U, previous, rows = masks
        # A sleeping home can have thousands of unchanged body pairs. Only row membership
        # depends on these pairs; always read forces from the current table in _contact.
        pairs = (T.body.shape, T.body.dtype, T.body.tobytes())
        if pairs == previous:
            return rows
        select = getattr(acceleration.current(), "port_rows", None)
        if select is not None and T.body.dtype in (np.int32, np.int64):
            hits = select(T.body, PA.view(np.uint8), PB.view(np.uint8), U.view(np.uint8))
            rows = [np.asarray(hit, dtype=np.intp) for hit in hits]
        else:
            b0, b1 = T.body[:, 0], T.body[:, 1]
            ok = (b0 >= 0) & (b1 >= 0)
            b0, b1 = np.where(ok, b0, 0), np.where(ok, b1, 0)
            sel = np.flatnonzero(ok & (U[b0] | U[b1]))
            s0, s1 = b0[sel], b1[sel]
            M = (PA[:, s0] & PB[:, s1]) | (PB[:, s0] & PA[:, s1])
            rows = [sel[row] for row in M]
        _PORT_MASKS[self] = PA, PB, U, pairs, rows
        return rows

    def _selected_welds(self, reads, beh, key):
        # Keep the first query (contact synchronization after a writer), even if nothing
        # is exposed. Prime, standalone queries and held-query diagnostics stay eager.
        cs = contacts.Contacts.of(self.model, self.data)
        if not cs._scope or cs.CHECK_HELD:
            return [read() for read in reads]
        out = [None] * len(reads)
        out[0] = reads[0]()
        i = beh.s.get(key)
        if type(i) is not int or not -1 <= i < len(reads):  # preserve normal handling of invalid state
            out[1:] = [read() for read in reads[1:]]
        elif i > 0:
            out[i] = reads[i]()
        return out

    def _eqforce(self, e):
        return contacts.weld_force(self.model, self.data, e)

    def _keep(self, kind):
        for a in MODEL_ARRAYS.get(kind, ()):
            if a not in self._arrays:
                self._arrays.add(a)
                self._orig[a] = getattr(self.model, a).copy()

    def _writer(self, kind, t, who, role):
        w = self._writer0(kind, t, who, role)
        wid = f"{kind}|{t}|{who}|{role}"
        write = self._waking(kind, wid, w, self._trees_of(kind, t))
        if kind == "joint_damping" and hasattr(w, "_damping_slot"):
            # Both must agree before omitting a write. A spring can reset live damping
            # and a restore can change the previous value used to decide whether to wake.
            write._damping_slot = (self._wlast, wid, *w._damping_slot)
        # These stock outputs do not touch current positions, contact rows or
        # constraint forces. Wake requests take effect after the ordered pass.
        # Keep identity, so a wrapper or a replacement is always a barrier.
        if type(self) is World and (
            kind in OUT_VIS or kind in ("joint_damping", "joint_frictionloss", "joint_force", "actuator_target")
        ):
            write._contact_neutral = id(write)
        return write

    def _trees_of(self, kind, t):
        """The kinematic trees a write of this kind to target t acts on (see _waking), or None when they cannot be told: the collision
        of a static body (what rests on it is asleep and in no tree of its own), a constraint that is neither a connect, a weld nor a
        joint coupling."""
        if kind not in self.WAKE_KINDS:
            return None
        m, J, E = self.model, mujoco.mjtObj, mujoco.mjtEq
        if kind.startswith("joint_"):
            bodies = [int(m.jnt_bodyid[mujoco.mj_name2id(m, J.mjOBJ_JOINT, t)])]
        elif kind == "body_collide":
            bodies = [mujoco.mj_name2id(m, J.mjOBJ_BODY, t)]
            if m.body_treeid[bodies[0]] < 0:
                return None
        else:
            e = mujoco.mj_name2id(m, J.mjOBJ_EQUALITY, t)
            ids, of = [int(m.eq_obj1id[e]), int(m.eq_obj2id[e])], int(m.eq_objtype[e])
            if int(m.eq_type[e]) in (int(E.mjEQ_CONNECT), int(E.mjEQ_WELD)):
                bodies = [int(m.site_bodyid[i]) if of == int(J.mjOBJ_SITE) else i for i in ids if i >= 0]
            elif int(m.eq_type[e]) == int(E.mjEQ_JOINT):
                bodies = [int(m.jnt_bodyid[i]) for i in ids if i >= 0]
            else:
                return None
        trees = sorted({int(m.body_treeid[b]) for b in bodies if m.body_treeid[b] >= 0})
        return tuple(trees) or None

    def _writer0(self, kind, t, who, role):
        m, d = self.model, self.data
        if kind in OUT_VIS:
            if not isinstance(t, str):
                raise BindingError(f"{who} output {role}: the target of a visual output must be a name, got {t!r}")
            key = f"{kind}:{t}"
        else:
            key = (kind, str(t))
        if key in self._writers_seen and self._writers_seen[key] != who:
            raise BindingError(
                f"{who} output {role} and {self._writers_seen[key]} write the same target {key}; each output has only one writer"
            )
        self._writers_seen[key] = who
        self._keep(kind)
        who = f"{who} output {role}"
        if kind in OUT_VIS:
            rec = self.timeline.record
            native = acceleration.current()
            if (
                native is not None
                and type(self) is World
                and type(self.timeline) is Timeline
                and getattr(rec, "__func__", None) is _timeline_record
                and getattr(rec, "__self__", None) is self.timeline
            ):
                return native.VisualWriter(self.timeline, d, key)
            return lambda v: rec(d.time, key, v)
        if kind.startswith("joint_"):
            j = self._id("joint", t, who)
            a, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
            if kind == "joint_range":
                o = m.jnt_range[j].copy(), int(m.jnt_limited[j])

                def w(x):
                    m.jnt_range[j] = o[0] if x is None else x
                    m.jnt_limited[j] = o[1] if x is None else 1

                return w
            if kind == "joint_spring":
                if m.jnt_type[j] not in (2, 3):
                    raise BindingError(
                        f"{who}: joint {t!r} is neither a slide nor a hinge joint and cannot take a spring"
                    )
                from robocare.physics import materials

                return materials.spring_writer(
                    m, j
                )  # the spring's k·dt comes off the joint's damping (materials.spring_damping)
            if kind in ("joint_damping", "joint_frictionloss"):
                arr = m.dof_damping if kind == "joint_damping" else m.dof_frictionloss
                o = float(arr[v])

                def w(x):
                    arr[v] = o if x is None else x

                if kind == "joint_damping":
                    w._damping_slot = arr, int(v)
                return w
            if kind == "joint_force":

                def w(x):
                    # + 0.0: no negative zeros. MuJoCo's sleep test reads qfrc_applied by its bytes, so a -0.0 (a behaviour returning
                    # -load with no load) keeps the tree awake for good (seen on the S04 vanity stopper)
                    d.qfrc_applied[v] = x + 0.0

                w._force_slot = d.qfrc_applied, int(v)
                return w
            if kind == "joint_qpos":
                n, nv = (7, 6) if m.jnt_type[j] == 0 else (1, 1)

                def w(x):
                    d.qpos[a : a + n] = x
                    d.qvel[v : v + nv] = 0

                if n == 7:
                    w._free_slot = int(a), int(v)
                return w
        if kind == "actuator_target":
            i = self._id("actuator", t, who)

            def w(x):
                d.ctrl[i] = x

            return w
        if kind in ("equality_active", "equality_capture"):
            e = self._id("equality", t, who)
            if kind == "equality_active":

                def w(x):
                    d.eq_active[e] = 1 if x else 0

                w._active = lambda: bool(d.eq_active[e])
                return w
            if int(m.eq_type[e]) != int(mujoco.mjtEq.mjEQ_WELD):
                raise BindingError(f"{who}: constraint {t!r} is not a weld")
            b1, b2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])

            def w(x):
                if not x:
                    return
                R1, R2 = d.xmat[b1].reshape(3, 3), d.xmat[b2].reshape(3, 3)
                q = np.zeros(4)
                mujoco.mju_mat2Quat(q, (R1.T @ R2).flatten())
                # eq_data: [0:3] anchor in body2, [3:6] anchor in body1, [6:10] relative orientation
                m.eq_data[e, 3:6] = R1.T @ (d.xpos[b2] + R2 @ m.eq_data[e, 0:3] - d.xpos[b1])
                m.eq_data[e, 6:10] = q

            w._active = lambda: False  # capture is a command, not a stored flag
            return w
        if kind == "body_collide":
            b = self._id("body", t, who)
            gs = speed.body_geoms(m, b)  # with the pieces split_static cut off a static body
            P = parked(
                m, b
            )  # a twin parked during scene setup: take the values recorded before parking (compile time), not the current 0
            o = (
                (P["ct"], P["ca"], P["a"])
                if P
                else (m.geom_contype[gs].copy(), m.geom_conaffinity[gs].copy(), m.geom_rgba[gs, 3].copy())
            )
            ob = (P["bct"], P["bca"]) if P else (int(m.body_contype[b]), int(m.body_conaffinity[b]))
            rec, vkey = self.timeline.record, f"visible:{t}"

            def w(x):
                m.geom_contype[gs], m.geom_conaffinity[gs], m.geom_rgba[gs, 3] = o if x else (0, 0, 0)
                if (
                    P is not None
                ):  # parked twin: on restores the damping and the applied forces so it can fall freely; off parks it again
                    m.dof_damping[P["dofs"]] = P["damp"] if x else PARK_DAMPING
                    _hold(m, d, P, not x)
                if x:
                    # The broad phase uses the body-level masks (ORed from the body's own geoms at compile time). mj_setConst recomputes
                    # them from the geoms' current masks: if anyone calls it while collision is off, the body-level mask becomes 0, and a
                    # body whose geoms are switched on later collides with nothing. So switching on also ORs in the compile-time body masks
                    m.body_contype[b] = int(m.body_contype[b]) | ob[0]
                    m.body_conaffinity[b] = int(m.body_conaffinity[b]) | ob[1]
                rec(d.time, vkey, bool(x))

            w._active = lambda: bool(m.geom_contype[gs].any() or m.geom_conaffinity[gs].any())
            return w
        if kind == "body_inertial":
            b = self._id("body", t, who)
            if self._iorig is None:
                self._iorig = {
                    a: getattr(m, a).copy()
                    for a in (
                        "body_mass",
                        "body_subtreemass",
                        "body_invweight0",
                        "dof_invweight0",
                        "dof_M0",
                        "actuator_acc0",
                        "tendon_invweight0",
                    )
                }
            o = float(m.body_mass[b]), m.body_ipos[b].copy(), m.body_iquat[b].copy(), m.body_inertia[b].copy()
            # The compiler sets shortcut flags for things that coincide with the inertial frame, and later copies poses from that frame:
            # with body_sameframe=1, xipos is taken straight from xpos (a changed CoM has no effect); with geom/site_sameframe=2 (INERTIA)
            # or 4 (INERTIAROT) the geom follows the inertial frame (rotate the principal axes and the geom turns into the floor and the
            # object is thrown away). This body's inertial frame will change, so the flags are cleared to 0 at binding time (the general
            # algorithm, always correct, just without the shortcut).
            # The exception is a body compiled as a "simple body" (body_simple=1: CoM at the joint origin, principal axes aligned with the
            # body frame): the engine compiles its rows of M into a diagonal sparse structure (M_rownnz all 1), which cannot change at run
            # time. Its CoM and principal axes must not move (dynamics would be wrong and mj_setConst exits with an error); only the mass
            # and the three principal inertias may change. To let its CoM move, give the body simple="false" in the model (body.simple = 0
            # in MjSpec).
            simple = bool(m.body_simple[b])
            if not simple:
                m.body_sameframe[b] = 0
                for arr, owner in ((m.geom_sameframe, m.geom_bodyid), (m.site_sameframe, m.site_bodyid)):
                    sel = (owner == b) & np.isin(arr, (2, 4))
                    arr[sel] = 0
            self._iconst_bind(b)
            mod, dirty = self._imod, self._idirty

            def w(x):
                if x is None:
                    mod.pop(b, None)
                    x = o
                else:
                    if simple and not (
                        np.array_equal(np.asarray(x[1], float), o[1]) and np.array_equal(np.asarray(x[2], float), o[2])
                    ):
                        raise ValueError(
                            f"{who}: body {t!r} is compiled as a simple body (body_simple=1); its CoM and principal axes cannot "
                            f'change, only its mass and principal inertia. To allow it, give it simple="false" in the model'
                        )
                    mod[b] = True
                m.body_mass[b], m.body_ipos[b], m.body_iquat[b], m.body_inertia[b] = x
                dirty.add(b)

            return w
        raise BindingError(f"{who}: no output port kind {kind!r}; available: {sorted(OUT_PHYS) + sorted(OUT_VIS)}")

    @staticmethod
    def _qmat(q):
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(q, float))
        return R.reshape(3, 3)

    def _geo(self, b):
        """Bounding volume tree of body b and static geom data (computed once at binding; later recomputing the boxes and dof_length is
        vector arithmetic only)."""
        g = self._igeo.get(b)
        if g is not None:
            return g
        m = self.model
        a, n = int(m.body_bvhadr[b]), int(m.body_bvhnum[b])
        node = m.bvh_nodeid[a : a + n] if n else np.zeros(0, int)
        leaf = np.flatnonzero(node >= 0)
        gid = node[leaf].astype(int)
        Rg = np.array([self._qmat(m.geom_quat[i]) for i in gid]).reshape(-1, 3, 3)
        gc = np.einsum("lij,lj->li", Rg, m.geom_aabb[gid, :3]) + m.geom_pos[gid] if len(gid) else np.zeros((0, 3))
        levels = []
        if n:
            depth = m.bvh_depth[a : a + n]
            for dep in range(int(depth.max()), -1, -1):
                ks = np.flatnonzero((depth == dep) & (node < 0))
                if len(ks):
                    ch = m.bvh_child[a + ks].astype(int)
                    levels.append((ks, ch[:, 0], ch[:, 1]))
        gb = np.flatnonzero(m.geom_bodyid == b)
        kids = []
        for ch in np.flatnonzero(m.body_parentid == b):
            if ch != b:
                Rc = self._qmat(m.body_quat[ch])
                kids += [m.body_pos[ch] + Rc @ m.jnt_pos[k] for k in np.flatnonzero(m.jnt_bodyid == ch)]
        g = self._igeo[b] = dict(
            n=n,
            leaf=leaf,
            Rg=Rg,
            gc=gc,
            gh=m.geom_aabb[gid, 3:].copy(),
            levels=levels,
            gpos=m.geom_pos[gb].copy(),
            grb=m.geom_rbound[gb].copy(),
            kids=np.array(kids).reshape(-1, 3),
        )
        return g

    def _bvh_aabb(self, b):
        """Bounding boxes of the BVH nodes of body b (centre 3 + half sizes 3, in the body's inertial frame), recomputed for the current
        body_ipos / body_iquat: a leaf is the bounding box of the geom's own box (geom_aabb, in geom coordinates) after rotation into the
        inertial frame; an inner node is the union of its two children (from the deepest level up).
        Matches mj_setConst (checked in the tests, differences of order 1e-16 m)."""
        m, g = self.model, self._geo(b)
        out = np.zeros((g["n"], 6))
        Ri = self._qmat(m.body_iquat[b])
        if len(g["leaf"]):
            out[g["leaf"], :3] = (g["gc"] - m.body_ipos[b]) @ Ri
            out[g["leaf"], 3:] = np.einsum("lij,lj->li", np.abs(np.einsum("ji,ljk->lik", Ri, g["Rg"])), g["gh"])
        for ks, c1, c2 in g["levels"]:
            lo = np.minimum(out[c1, :3] - out[c1, 3:], out[c2, :3] - out[c2, 3:])
            hi = np.maximum(out[c1, :3] + out[c1, 3:], out[c2, :3] + out[c2, 3:])
            out[ks, :3], out[ks, 3:] = (lo + hi) / 2, (hi - lo) / 2
        return out

    def _dof_length(self, j):
        """Length scale of a rotational dof (dof_length, used by the sleep criterion to turn angular velocity into linear velocity): the
        largest distance from the body's CoM to the joint anchor, to the far side of the bounding sphere of each of the body's geoms, and to
        the joint anchors of child bodies. An empirical match to mj_setConst (checked in the tests); used only when the body's own CoM
        changed."""
        m = self.model
        b = int(m.jnt_bodyid[j])
        c, g = m.body_ipos[b], self._geo(b)
        L = float(np.linalg.norm(m.jnt_pos[j] - c))
        if len(g["gpos"]):
            L = max(L, float((np.linalg.norm(g["gpos"] - c, axis=1) + g["grb"]).max()))
        if len(g["kids"]):
            L = max(L, float(np.linalg.norm(g["kids"] - c, axis=1).max()))
        return L

    def _rot_dofs(self, b):
        """Rotational dofs of body b's own joints: [(joint, dof ids...)]."""
        m, out = self.model, []
        for j in np.flatnonzero(m.jnt_bodyid == b):
            t, v = int(m.jnt_type[j]), int(m.jnt_dofadr[j])
            if t == 0:
                out.append((int(j), (v + 3, v + 4, v + 5)))
            elif t == 1:
                out.append((int(j), (v, v + 1, v + 2)))
            elif t == 3:
                out.append((int(j), (v,)))
        return out

    def _iconst_bind(self, b):
        """At binding, record the original bounding boxes and rotational dof lengths of body b; also check that the two empirical
        algorithms above reproduce the compile-time values, and if they do not, use a full mj_setConst from then on."""
        m = self.model
        a, n = int(m.body_bvhadr[b]), int(m.body_bvhnum[b])
        bv = m.bvh_aabb[a : a + n].copy()
        ln = {v: float(m.dof_length[v]) for _, vs in self._rot_dofs(b) for v in vs}
        self._iconst[b] = (bv, ln)
        if m.body_simple[b] and not (m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] == 0):
            self._need_full = (
                True  # M diagonal is computed only for a simple body with one free joint; else full mj_setConst
            )
        if n and not np.allclose(self._bvh_aabb(b), bv, rtol=1e-9, atol=1e-12):
            self._need_full = True
        for j, vs in self._rot_dofs(b):
            if abs(self._dof_length(j) - m.dof_length[vs[0]]) > 1e-9 * max(1.0, abs(m.dof_length[vs[0]])):
                self._need_full = True

    def _iconst_update(self, bodies):
        """Recompute bounding boxes and rotational dof lengths of changed bodies for their current inertial frame; copy back the originals
        for bodies restored to their original values."""
        m = self.model
        for b in bodies:
            bv, ln = self._iconst[b]
            a, n = int(m.body_bvhadr[b]), int(m.body_bvhnum[b])
            if b not in self._imod or m.body_simple[b]:  # a simple body's inertial frame never moves
                m.bvh_aabb[a : a + n] = bv
                for v, x in ln.items():
                    m.dof_length[v] = x
                continue
            if n:
                m.bvh_aabb[a : a + n] = self._bvh_aabb(b)
            for j, vs in self._rot_dofs(b):
                L = self._dof_length(j)
                for v in vs:
                    m.dof_length[v] = L

    def body_simple(self, body):
        """Whether this body is compiled as a simple body (its CoM and principal axes cannot change at run time, see the body_inertial port)."""
        return bool(self.model.body_simple[self._id("body", body, "body_simple")])

    def writer(self, kind, target, who, role="out"):
        """For fields: a function that writes a physical output (same mechanism as behaviour output ports; one writer per target)."""
        return self._writer(kind, target, who, role)

    def wake(self):
        """Wake everything that is asleep once at the end of this step (does nothing when sleep is off)."""
        self._wake = True

    def body_asleep(self, body_id):
        """Sleep is on and the kinematic tree of this body is asleep."""
        return (
            bool(self.model.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_SLEEP))
            and int(self.data.body_awake[body_id]) == 0
        )

    def _flush_inertial(self):
        """After body_inertial writes, bring MuJoCo's model constants derived from mass up to date. Changing only body_mass / body_ipos /
        body_iquat / body_inertia is not enough: body_invweight0 / dof_invweight0 set how soft contacts and limits are (without the update a
        heavier object sinks deeper: a 0.27 kg cup with 1 kg added sinks 0.149 mm, 0.038 mm after the update), body_subtreemass is used for
        subtree centres of mass, dof_M0 is the inertia diagonal in the rest configuration, actuator_acc0 is the acceleration from a unit
        actuator force.
        The engine's own way is mj_setConst(m, d), but on the whole S01 room it takes 93 ms per call, sets d.qpos to qpos0 and wakes every
        sleeping tree. So this follows its algorithm but recomputes only the changed kinematic trees, on a separate MjData (held at qpos0),
        without touching the running one:
            dof_M0[i] = M[i,i]; dof_invweight0[i] = (M⁻¹)[i,i] (averaged over the three translations and the three rotations of a free
            joint, over the three dofs of a ball joint);
            body_invweight0[b] = (trace of the translational block of J M⁻¹ Jᵀ / 3, trace of the rotational block / 3), J the Jacobian of
            the body's CoM;
            actuator_acc0[u] = ‖M⁻¹ · moment arm‖ (joint transmission: the moment arm is only on that dof and equals gear[0]);
            bvh_aabb (the body's bounding volume tree, stored in the inertial frame; without a recompute the collision mid phase uses the
            old boxes and contacts at the end far from the new CoM are lost) and
            dof_length (rotational dof length used by the sleep criterion) are recomputed per changed body, see _bvh_aabb, _dof_length.
        Checked item by item against mj_setConst in the tests (relative error within 1e-9).
        The result depends only on the current masses, not on what was changed before or which trees are computed together (snapshot
        replay must be bit-identical):
        · when every body of a tree has its original values, the derived quantities are copied back from the compile-time values;
        · trees to compute get all their subtree masses written first, then M is computed once for all (mj_comPos uses the subtree mass
          to place the reference point of cinert; writing it late changes the floating-point result).
        Tendons and the other transmissions (tendon, site, body, slider-crank, actuators on free/ball joints) follow mj_setConst's own
        formulas for the ones whose Jacobian (moment arm) at qpos0 reaches a computed tree: tendon_invweight0 = J M⁻¹ Jᵀ, actuator_acc0 =
        ‖M⁻¹ · moment arm‖ (M is block diagonal by tree, so the others keep their values); copied back from the compile-time values when every
        tree they reach has its original values. A mass edit reaching a flex vertex or interpolation node
        (flexedge_invweight0), or an actuator with multiple outputs (nout != nu), still requires a full mj_setConst. A flex in
        a disjoint kinematic tree cannot contribute a Jacobian column on the edited tree.
        stat.meaninertia (scaling of the solver's convergence criterion) keeps its compile-time value: 1 L of water hardly affects it, and
        it must not depend on history.
        With sleep on, sleep is switched off temporarily while computing on the separate MjData, so sleeping trees are not skipped."""
        if not self._idirty:
            return
        m, O = self.model, self._iorig
        trees = sorted({int(m.body_treeid[b]) for b in self._idirty if m.body_treeid[b] >= 0})
        changed = sorted(self._idirty)
        self._idirty.clear()
        m.body_subtreemass[0] = O["body_subtreemass"][0] + sum(
            float(m.body_mass[b]) - float(O["body_mass"][b]) for b in sorted(self._imod)
        )
        if not trees:
            return
        if self._d0 is None:
            self._d0 = mujoco.MjData(m)
            self._full = int(m.nout) != m.nu
            self._flex_trees = {
                int(m.body_treeid[b]) for ids in (m.flex_vertbodyid, m.flex_nodebodyid) for b in ids if b >= 0
            }
            self._act_of_tree, self._ten_of_tree, self._gen_of_tree, self._reach = {}, {}, {}, {}
            if not self._full:
                dtree = m.body_treeid[m.dof_bodyid]
                plain = [
                    u
                    for u in range(m.nu)
                    if int(m.actuator_trntype[u]) in (0, 1) and int(m.jnt_type[m.actuator_trnid[u, 0]]) not in (0, 1)
                ]
                for u in plain:
                    self._act_of_tree.setdefault(int(m.body_treeid[m.jnt_bodyid[m.actuator_trnid[u, 0]]]), []).append(u)
                # the trees each tendon and each other actuator reaches: the columns of its Jacobian / moment arm at qpos0 (setConst's configuration)
                z = self._d0
                z.qpos[:] = m.qpos0
                mujoco.mj_kinematics(m, z)
                mujoco.mj_comPos(m, z)
                mujoco.mj_tendon(m, z)
                mujoco.mj_transmission(m, z)
                for i in range(m.ntendon):
                    a, n = int(m.ten_J_rowadr[i]), int(m.ten_J_rownnz[i])
                    self._reach[("t", i)] = R = sorted({int(t) for t in dtree[m.ten_J_colind[a : a + n]] if t >= 0})
                    for t in R:
                        self._ten_of_tree.setdefault(t, []).append(i)
                for u in sorted(set(range(m.nu)) - set(plain)):
                    a, n = int(z.moment_rowadr[u]), int(z.moment_rownnz[u])
                    self._reach[("u", u)] = R = sorted({int(t) for t in dtree[z.moment_colind[a : a + n]] if t >= 0})
                    for t in R:
                        self._gen_of_tree.setdefault(t, []).append(u)
        d0 = self._d0
        sleep = int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        flags = m.opt.enableflags
        m.opt.enableflags = flags & ~sleep  # one thread per model assumed (see physics/contacts.py, Contacts._seed)
        try:
            if self._full or self._need_full or not self._flex_trees.isdisjoint(trees):
                if _BATCH is not None:  # building: one full setConst at the end of the batch (batched_flushes)
                    _BATCH.add(self)
                    return
                self._full_set_const()
                return
            todo = []
            for T in trees:  # first write the subtree masses of all trees to compute
                bodies = np.flatnonzero(m.body_treeid == T)
                a, n = int(m.tree_dofadr[T]), int(m.tree_dofnum[T])
                acts = self._act_of_tree.get(T, [])
                if not any(int(b) in self._imod for b in bodies):
                    m.body_subtreemass[bodies], m.body_invweight0[bodies] = (
                        O["body_subtreemass"][bodies],
                        O["body_invweight0"][bodies],
                    )
                    m.dof_invweight0[a : a + n], m.dof_M0[a : a + n] = (
                        O["dof_invweight0"][a : a + n],
                        O["dof_M0"][a : a + n],
                    )
                    if acts:
                        m.actuator_acc0[acts] = O["actuator_acc0"][acts]
                    continue
                sub = {int(b): float(m.body_mass[b]) for b in bodies}
                for b in bodies[::-1]:  # every child body has a larger id than its parent
                    p = int(m.body_parentid[b])
                    if p in sub:
                        sub[p] += sub[int(b)]
                for b, v in sub.items():
                    m.body_subtreemass[b] = v
                # The engine takes a simple body's M diagonal straight from dof_M0: write it for the new mass first (otherwise mj_makeM
                # below reads the old one)
                for b in bodies:
                    if m.body_simple[b] and m.body_jntnum[b]:
                        v = int(m.jnt_dofadr[m.body_jntadr[b]])
                        m.dof_M0[v : v + 6] = np.r_[[m.body_mass[b]] * 3, m.body_inertia[b]] + m.dof_armature[v : v + 6]
                todo.append((T, bodies, a, n, acts))
            self._iconst_update(changed)
            # tendons and other actuators reaching a computed tree: copied back when every tree they reach has its original values
            modt = {int(m.body_treeid[b]) for b in self._imod}
            other = []
            for key in sorted(
                {("t", i) for T in trees for i in self._ten_of_tree.get(T, ())}
                | {("u", u) for T in trees for u in self._gen_of_tree.get(T, ())}
            ):
                if modt.isdisjoint(self._reach[key]):
                    if key[0] == "t":
                        m.tendon_invweight0[key[1]] = O["tendon_invweight0"][key[1]]
                    else:
                        m.actuator_acc0[key[1]] = O["actuator_acc0"][key[1]]
                else:
                    other.append(key)
            if not todo and not other:
                return
            d0.qpos[:] = m.qpos0
            mujoco.mj_kinematics(m, d0)
            mujoco.mj_comPos(m, d0)
            mujoco.mj_makeM(m, d0)
            mujoco.mj_factorM(m, d0)
            nv = m.nv
            if other:  # mj_setConst's formulas (engine_setconst.c setInertia0)
                mujoco.mj_tendon(m, d0)
                mujoco.mj_transmission(m, d0)
                Y = np.zeros((len(other), nv))
                for r, (kind, i) in enumerate(other):
                    if kind == "t":
                        a, n = int(m.ten_J_rowadr[i]), int(m.ten_J_rownnz[i])
                        Y[r, m.ten_J_colind[a : a + n]] = d0.ten_J[a : a + n]
                    else:
                        a, n = int(d0.moment_rowadr[i]), int(d0.moment_rownnz[i])
                        Y[r, d0.moment_colind[a : a + n]] = d0.actuator_moment[a : a + n]
                X = np.zeros_like(Y)
                mujoco.mj_solveM(m, d0, X, Y)
                for r, (kind, i) in enumerate(other):
                    if kind == "t":
                        m.tendon_invweight0[i] = float(np.dot(Y[r], X[r]))
                    else:
                        m.actuator_acc0[i] = float(np.linalg.norm(X[r]))
            res = np.zeros(nv)
            for T, bodies, a, n, acts in todo:
                nb, na = len(bodies), len(acts)
                Y = np.zeros((n + 6 * nb + na, nv))
                Y[np.arange(n), a + np.arange(n)] = 1.0
                jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
                for i, b in enumerate(bodies):
                    mujoco.mj_jacBodyCom(m, d0, jp, jr, int(b))
                    Y[n + 6 * i : n + 6 * i + 3], Y[n + 6 * i + 3 : n + 6 * i + 6] = jp, jr
                for i, u in enumerate(acts):
                    Y[n + 6 * nb + i, int(m.jnt_dofadr[m.actuator_trnid[u, 0]])] = m.actuator_gear[u, 0]
                X = np.zeros_like(Y)
                mujoco.mj_solveM(m, d0, X, Y)
                for k in range(n):
                    mujoco.mj_mulM(m, d0, res, Y[k])
                    m.dof_M0[a + k] = res[a + k]
                iw = X[np.arange(n), a + np.arange(n)].copy()
                for j in np.flatnonzero(m.body_treeid[m.jnt_bodyid] == T):
                    v, jt = int(m.jnt_dofadr[j]) - a, int(m.jnt_type[j])
                    if jt == 0:
                        iw[v : v + 3], iw[v + 3 : v + 6] = iw[v : v + 3].mean(), iw[v + 3 : v + 6].mean()
                    elif jt == 1:
                        iw[v : v + 3] = iw[v : v + 3].mean()
                m.dof_invweight0[a : a + n] = iw
                m.body_invweight0[bodies] = (
                    np.einsum("ij,ij->i", Y[n : n + 6 * nb], X[n : n + 6 * nb]).reshape(nb, 2, 3).mean(axis=2)
                )
                for i, u in enumerate(acts):
                    m.actuator_acc0[u] = np.linalg.norm(X[n + 6 * nb + i])
        finally:
            m.opt.enableflags = flags

    WAKE_KINDS = (
        "joint_range",
        "joint_spring",
        "joint_damping",
        "joint_frictionloss",
        "equality_active",
        "equality_capture",
        "body_collide",
    )

    def _waking(self, kind, wid, w, trees=None):
        """With body sleep on, the engine does not notice that model parameters changed (brake released, magnetic catch let go, hook
        unhooked, collision switched), so a sleeping object does not wake by itself. These writers are wrapped here: when the written value
        differs from the previous one, the trees it acts on (`trees`, from _trees_of) are looked at. When they are all awake nothing
        needs waking: they compute the next step with the new value, what touches them or is tied to them is awake with them (an
        island wakes and sleeps as a whole). Reset their sleep countdown for a changed load or constraint. Once the scene has
        settled, tiny changes of passive damping need not prolong motion in an already awake tree. When one of
        them sleeps, a first equality write or one after settling wakes both endpoints and their sleeping islands. During settling,
        subsequent edits or an explicit broader request keep the whole-scene wake. An unchanged value does nothing,
        so writing the same value every step costs nothing. The previous value is kept in self._wlast and saved and restored with
        snapshots, so all of this happens at the same moments on replay.
        Measured on MuJoCo 4.0.1: an awake tree counts data.tree_asleep from -(1 + mjMINAWAKE) up to -2 while it is slow and sleeps
        on the next step; the pass that wakes everything leaves every tree at -(1 + mjMINAWAKE). Why it matters: the air conditioner
        moves its louvre by a spring reference every 0.05 s for three seconds, and waking the room at each write would keep the
        whole room awake that long."""
        if kind not in self.WAKE_KINDS:
            return w
        L, m, d = self._wlast, self.model, self.data
        sleep, fresh = int(mujoco.mjtEnableBit.mjENBL_SLEEP), -(1 + int(mujoco.mjMINAWAKE))

        def w2(x):
            key = (
                None
                if x is None
                else (x if isinstance(x, (bool, int, float)) else tuple(np.ravel(np.asarray(x, float)).tolist()))
            )
            # A writer may be bound long before its first command. If it
            # releases a support, compare against the live collision/weld
            # state even without a previous write (also after a restore).
            first = wid not in L
            if first:
                previous = w._active() if hasattr(w, "_active") else key
            else:
                previous = L[wid]
            if key != previous and m.opt.enableflags & sleep:
                if trees is not None and all(d.tree_asleep[t] < 0 for t in trees):
                    # Viscous resistance vanishes at rest. Apply the exact
                    # coefficient, but ignore sub-ppm drift for the countdown
                    # only. Larger changes during a soft return keep it live.
                    passive = (
                        kind == "joint_damping"
                        and self._settled
                        and isinstance(key, (int, float))
                        and key >= 0
                        and isinstance(previous, (int, float))
                        and previous >= 0
                        and math.isclose(key, previous, rel_tol=1e-6)
                    )
                    if not passive:
                        for t in trees:
                            d.tree_asleep[t] = fresh
                elif (
                    (first or self._settled)
                    and trees
                    and kind in ("equality_active", "equality_capture")
                    and self._wake is not True
                ):
                    self._wake = set(self._wake or ()).union(trees)
                else:
                    self._wake = True
            L[wid] = key
            w(x)

        return w2

    # ---------------- every step ----------------
    def step(self):
        """Called once per physics step after mj_step."""
        cs = contacts.update(self.model, self.data)
        self.k = k = self.k + 1
        dt = self.dt
        cs._scope = cs._held = True  # the contact queries of the readers below sync once until a writer runs
        try:
            native = acceleration.current()
            if native is not None:
                plan = getattr(self, "_room_plan", None)
                if plan is None:
                    self._room_plan = plan = native.Plan(self, None)
                plan.run(self, None, cs)
            else:
                for beh, every, readers, writers, inp in self._order:
                    if k % every or ((ready := getattr(beh, "_ready", None)) is not None and not ready()):
                        continue
                    for r, f in readers:
                        inp[r] = f()
                    out = beh.step(inp, dt * every)
                    if out:
                        cs._held = False
                        for r, v in out.items():
                            writers[r](v)
                    if beh._qtrees:
                        self._hold_ended(beh, out or {})
        finally:
            cs._scope = cs._held = False
        finish_step(self, k, dt)

    def _full_set_const(self):
        """The full path of _flush_inertial: mj_setConst on this World's separate MjData (sleep off meanwhile), stat.meaninertia kept."""
        m = self.model
        if self._d0 is None:
            self._d0 = mujoco.MjData(m)
        sleep = int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        flags = m.opt.enableflags
        m.opt.enableflags = flags & ~sleep  # one thread per model assumed (see physics/contacts.py, Contacts._seed)
        try:
            mi = m.stat.meaninertia
            from robocare.physics import drag  # re-masks the air-drag rows setConst recomputes

            # Only the mass changed. Recomputing the initial kinematics can
            # otherwise replace an already captured weld with its qpos0 pose.
            anchors = m.eq_data.copy()
            try:
                drag.set_const(m, self._d0)
            finally:
                m.eq_data[:] = anchors
                m.stat.meaninertia = mi
        finally:
            m.opt.enableflags = flags

    def inertial_due(self):
        """Whether the pending mass changes (body_inertial writes) must be brought into the derived constants now: with sleep off always;
        with sleep on only once a changed body is static or in an awake tree. A sleeping body's derived constants (invweight0, M0,
        bvh) are not used while it sleeps, and its pending change is flushed at the end of the step in which it wakes (one step on the old
        constants). The flush order remains deterministic.
        The decision depends only on the state, so snapshot replay is unchanged (restore_state flushes everything anyway)."""
        m = self.model
        if not m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_SLEEP):
            return True
        tid, awake = m.body_treeid, self.data.tree_awake
        check = getattr(acceleration.current(), "pending_mass_awake", None)
        if check is not None:
            return check(self._idirty, tid, awake)
        return any(tid[b] < 0 or awake[tid[b]] for b in self._idirty)

    def _do_wake(self):
        request, self._wake = self._wake, False
        if speed.sleep_enabled(self.model):
            if isinstance(request, set):
                speed.wake_islands(self.model, self.data, request)
            else:
                speed.wake_all(self.model, self.data)
            self.wake_count += 1

    def _hold_ended(self, beh, out):
        """A joint_qpos output is a hold while the behaviour writes it at every one of its steps (a parked twin, a parked tablet): the
        tree can fall asleep under it. When the behaviour leaves it out, the hold ends; if a held tree sleeps then, it is woken
        (physics.speed.wake: MuJoCo does not notice an unchanged pose that stops being written). A hold that ends with a new pose
        (the cap let go where it is) was woken by MuJoCo already, and nothing happens."""
        now = tuple(r for r in beh._qtrees if r in out)
        was = self._qheld.get(beh.name, ())
        if now != was:
            self._qheld[beh.name] = now
            gone = [t for r in was if r not in now for t in beh._qtrees[r]]
            if gone and speed.wake(self.model, self.data, gone):
                # Ending a hold can run mj_forward without an output writer.
                # A subsequent force reader must synchronize again.
                contacts.Contacts.of(self.model, self.data)._held = False
                self.wake_count += 1

    def advance(self, n=1):
        """Take n room physics steps, running the behaviours after each, without the resident."""
        speed.step(self.model, self.data, n, each=self.step)

    def command(self, name, verb, **kw):
        """Discrete interaction (take a pill, take a sip): handed straight to the behaviour, returns a result dict. The behaviour can only
        decide from the inputs it read on the previous step."""
        beh = self.behaviors[name]
        out = beh.command(verb, beh._inp, **kw)
        if self._idirty:  # the command changed a water amount (fill, drink): the mass follows at once
            self._flush_inertial()
        return out

    def raycast_down(self, p, exclude=None, max_drop=3.0):
        """Cast a ray down from p; returns (height of the hit, name of the body hit), exclude is a body not counted (the pouring container
        itself); with no hit returns (0.0, 'world'). The liquid field uses it to decide where water is spilled."""
        gid = np.zeros(1, np.int32)
        ex = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, exclude) if exclude else -1
        dist = mujoco.mj_ray(self.model, self.data, np.asarray(p, float), np.array([0.0, 0.0, -1.0]), None, 1, ex, gid)
        if dist < 0 or dist > max_drop:
            return 0.0, "world"
        return float(p[2] - dist), self.model.body(self.model.geom_bodyid[gid[0]]).name

    # ---------------- public state ----------------
    def observables(self):
        """{'behaviour.key': value, '@field.key': value}."""
        out = {k: s[key] for k, s, key in self._obs_keys}
        for fn, f in self.fields.items():
            for k, v in f.observables().items():
                out[f"@{fn}.{k}"] = v
        return out

    def describe(self):
        """The full description table: each behaviour's type, bindings, parameters, and the type/unit/description of its observables, and
        the same for each field."""
        behs = {}
        for b in self.bindings:
            beh = self.behaviors[b["name"]]
            behs[b["name"]] = dict(
                type=b["type"],
                bind=b.get("bind", {}),
                params=beh.p,
                every_s=b.get("every_s", type(beh).every_s),
                every_steps=beh._every,
                observables={k: dict(type=o.type, unit=o.unit, doc=o.doc) for k, o in beh.observables.items()},
            )
        flds = {
            fn: dict(
                doc=(type(f).__doc__ or "").strip().split("\n")[0],
                params=f.p,
                observables={k: dict(type=o.type, unit=o.unit, doc=o.doc) for k, o in f.schema().items()},
            )
            for fn, f in self.fields.items()
        }
        return dict(behaviors=behs, fields=flds)

    # ---------------- snapshots ----------------
    def capture_state(self, shared=None):
        # HOME has multiple behavior worlds backed by one model and data.
        # Share immutable copies within this snapshot, never across calls.
        m, d = self.model, self.data
        if shared is None:
            shared = {}
        if "mj" not in shared:
            shared["mj"] = np.empty(mujoco.mj_stateSize(m, STATE))
            mujoco.mj_getState(m, d, shared["mj"], STATE)
        arrays = shared.setdefault("arrays", {})
        for a in self._arrays:
            if a not in arrays:
                arrays[a] = getattr(m, a).copy()
        # A sleeping load may still have a deferred mass update. Recomputing all
        # constants on restore would apply that change early. For models with
        # flexes mj_setConst can also rewrite live equality anchors. Preserve
        # the last published constants once per model, including pending work.
        if self._iorig is not None and "derived" not in shared:
            keys = (
                "body_subtreemass",
                "body_invweight0",
                "dof_invweight0",
                "dof_M0",
                "actuator_acc0",
                "tendon_invweight0",
                "flexedge_invweight0",
                "dof_length",
                "body_sameframe",
                "geom_sameframe",
                "site_sameframe",
            )
            shared["derived"] = {key: getattr(m, key).copy() for key in keys}
            # Mass changes refit rigid-body BVHs. The remaining nodes are
            # immutable mesh data, which can dwarf the entire dynamic state.
            end = int((m.body_bvhadr + m.body_bvhnum).max(initial=0))
            shared["derived"]["bvh_aabb"] = m.bvh_aabb[:end].copy()
        return dict(
            k=self.k,
            mj=shared["mj"],
            model={a: arrays[a] for a in self._arrays},
            derived=shared.get("derived") if self._iorig is not None else None,
            pending_mass=sorted(self._idirty),
            behaviors={
                n: b.capture_state() if hasattr(b, "capture_state") else copy.deepcopy(b.s)
                for n, b in self.behaviors.items()
            },
            # Commands can read the last sample before the next scheduled pass.
            command_inputs={
                n: copy.deepcopy(b._inp) for n, b in self.behaviors.items() if type(b).command is not Behavior.command
            },
            fields={n: f.capture_state() for n, f in self.fields.items()},
            # Timeline entries are append-only. Retain their prefix even if
            # another branch has since truncated the live event list.
            visual=copy.deepcopy(self.timeline.state),
            n_events=len(self.timeline.events),
            events=list(self.timeline.events),
            wlast=dict(self._wlast),
            qheld=dict(self._qheld),
            inertial=sorted(self._imod),
        )

    def restore_state(self, st):
        m, d = self.model, self.data
        mujoco.mj_setState(m, d, st["mj"], STATE)
        for a, v in st["model"].items():
            getattr(m, a)[:] = v
        derived = st.get("derived")
        if self._iorig is not None:
            if derived is not None:
                self._idirty.clear()
                self._idirty.update(st["pending_mass"])
                for key, value in derived.items():
                    if key == "bvh_aabb":
                        m.bvh_aabb[: len(value)] = value
                    else:
                        getattr(m, key)[:] = value
            else:  # Older snapshots did not store the derived quantities.
                self._idirty.update(self._imod)
            self._imod.clear()
            self._imod.update({int(b): True for b in st.get("inertial", [])})
            if derived is None:
                self._idirty.update(self._imod)
        for n, b in self.behaviors.items():
            if hasattr(b, "restore_state"):
                b.restore_state(st["behaviors"][n])
            else:
                b.s.clear()
                b.s.update(copy.deepcopy(st["behaviors"][n]))
        # Native plans, ordered rows and conditional readers all hold this dict.
        for n, sample in st.get("command_inputs", {}).items():
            inp = self.behaviors[n]._inp
            inp.clear()
            inp.update(copy.deepcopy(sample))
        for n, f in self.fields.items():
            if type(f) is F.LiquidField and "body_mass" in st["model"]:
                f.restore_state(st["fields"][n], model_restored=True)
            else:
                f.restore_state(st["fields"][n])
        self.k = st["k"]
        self._event_epoch = object()
        self._wlast.clear()
        self._wlast.update(st.get("wlast", {}))
        self._qheld = dict(st.get("qheld", {}))
        if derived is None:
            self._flush_inertial()
        self._wake = False
        self.timeline.state.clear()
        self.timeline.state.update(copy.deepcopy(st["visual"]))
        if "events" in st:
            self.timeline.events[:] = st["events"]
        else:
            del self.timeline.events[st["n_events"] :]
        mujoco.mj_forward(
            m, d
        )  # recompute only derived quantities such as poses and contacts; the integration state is untouched
        contacts.Contacts.of(
            m, d
        ).reset()  # a restored state: the contact records start over (backend.restore wakes every tree)


def describe_types():
    """Contract table of all behaviour types (needs no model); the documentation is generated from it."""
    out = {}
    for n, c in sorted(TYPES.items()):
        out[n] = dict(
            doc=(c.__doc__ or "").strip(),
            contract=c.contract,
            every_s=c.every_s,
            fields=list(c.fields),
            inputs={r: dict(kind=p.kind, required=p.required, many=p.many, doc=p.doc) for r, p in c.inputs.items()},
            outputs={r: dict(kind=p.kind, required=p.required, many=p.many, doc=p.doc) for r, p in c.outputs.items()},
            params={k: dict(default=v[0], unit=v[1], doc=v[2]) for k, v in c.params.items()},
            observables={k: dict(type=o.type, unit=o.unit, doc=o.doc) for k, o in c.observables.items()},
        )
    return out


# ---------------------------------------------------------------- helpers shared by behaviour types


def travel(j, rest="auto", who=""):
    """Rest position and fully pressed position of a joint. rest: 'auto' (qpos0 clamped into the limits; pressing goes towards the farther
    end), 'lo', 'hi' or a number."""
    lo, hi = j["range"]
    if not j["limited"] or hi - lo <= 0:
        raise BindingError(
            f"{who}: joint {j['name']!r} has no limits (range={j['range']}); this kind of behaviour needs a joint with a travel range"
        )
    r = {"auto": min(max(j["qpos0"], lo), hi), "lo": lo, "hi": hi}.get(rest, rest)
    end = hi if hi - r >= r - lo else lo
    return float(r), float(end)


def need_stable(who, j, k, dt, damping=None):
    """MuJoCo integrates joint springs explicitly: stiffness k, inertia I, damping c and step dt must satisfy k·dt² < I + c·dt, or light
    parts diverge. Raise an error that says how to fix it when they do not."""
    c = j["damping"] if damping is None else damping
    if k * dt * dt >= j["inertia"] + c * dt:
        raise BindingError(
            f"{who}: joint {j['name']!r} is too light (inertia {j['inertia']:.2e}); damping {c:.2e} cannot hold a spring of "
            f"stiffness {k:.3g} (step {dt} s). Raise the damping above {k * dt:.2e}: bind this behaviour's damping output "
            f"(same joint), or increase the joint damping in the asset"
        )


def _frac(x, a, b):
    return min(max((x - a) / (b - a), 0.0), 1.0)


def _local(pose, p):
    o, R = pose
    return R.T @ (np.asarray(p, float) - o)


def _deg(x):
    return math.degrees(x)


def _init(beh, **kw):
    """Fill every declared observable with its default first (the framework requires setup to initialise them all)."""
    dflt = dict(bool=False, int=0, float=0.0, str="", list=[])
    for k, o in beh.observables.items():
        beh.s[k] = list(dflt.get(o.type, None) or []) if o.type == "list" else dflt.get(o.type, None)
    beh.s.update(kw)


def _tilt(R, axis=2):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, axis])))))


# ---------------------------------------------------------------- binding templates
def _lid(name, P, L, tol, tol_deg, off=0.02):
    return dict(
        name=name,
        type="SeatedLid",
        bind=dict(lid=f"{L}_lid", seat=f"{P}_seat"),
        params=dict(tol=tol, tol_deg=tol_deg, off=off),
    )


G = 9.81


# ====================================================================================================
# Visual timeline: a behaviour's visual outputs do not touch physics; they are recorded as a sequence of (time, key, value) changes and
# replayed by the offline renderer.


class Timeline:
    def __init__(self, events=None):
        self.events = []  # [(t, key, value)]
        self.state = {}  # current values
        for t, k, v in events or []:
            self.record(t, k, v)

    def record(self, t, key, value):
        """Record only when the value changes."""
        if self.state.get(key, self) != value:
            self.state[key] = value
            self.events.append((float(t), key, value))

    def at(self, t):
        """The complete visual state {key: value} at time t."""
        n = bisect.bisect_right(self.events, float(t), key=lambda e: e[0])
        out = {}
        for _, k, v in self.events[:n]:
            out[k] = v
        return out

    def changes(self, t0, t1):
        """Changes in (t0, t1], used for frame-by-frame rendering."""
        a = bisect.bisect_right(self.events, float(t0), key=lambda e: e[0])
        b = bisect.bisect_right(self.events, float(t1), key=lambda e: e[0])
        return self.events[a:b]

    def to_json(self):
        return {"version": 1, "events": [[t, k, v] for t, k, v in self.events]}

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_json(), f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["events"])


# Replacements and custom timelines retain their Python writer.
_timeline_record = Timeline.record


def visual_state_at(timeline, t):
    """timeline may be a Timeline, a list of events or a JSON file path. Returns the visual state at time t."""
    if isinstance(timeline, str):
        timeline = Timeline.load(timeline)
    elif not isinstance(timeline, Timeline):
        timeline = Timeline(timeline)
    return timeline.at(t)
