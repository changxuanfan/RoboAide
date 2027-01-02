"""Ordered room and HOME dispatch. Keep the existing state, timing and writer protocol."""
import math
cimport cython
from copy import deepcopy
from functools import partial
from math import lcm
from cpython.pyport cimport PY_SSIZE_T_MAX
from cpython.bytes cimport PyBytes_AS_STRING, PyBytes_FromStringAndSize
from libc.math cimport isfinite, signbit
from libc.stdint cimport uint64_t
from libc.string cimport memcmp, memcpy

# A joint slot replaces only a stock scalar reader. Custom clocks, locks,
# handles and forces run at their original point in the loop.
def _joint(read, qpos):
    if (type(read) is partial and not read.keywords and len(read.args) == 1
            and type(read.args[0]) is int and getattr(read.func, '__self__', None) is qpos
            and read.func == qpos.item and 0 <= read.args[0] < qpos.size):
        return read.args[0]
    return -1


cdef class _PoseSlice:
    cdef const unsigned char[::1] live
    cdef unsigned char[::1] last

    def __init__(self, array):
        self.live = memoryview(array).cast("B")
        self.last = bytearray(self.live.shape[0])


cdef class PoseWatch:
    """Compare live pose slices in place. Do not allocate bytes on idle ticks."""
    cdef list slices
    cdef bint seen

    def __init__(self, arrays):
        self.slices = [_PoseSlice(a) for a in arrays]

    def __call__(self):
        return self.changed()

    cdef bint changed(self) except -1:
        cdef _PoseSlice part
        cdef Py_ssize_t n
        cdef bint changed = not self.seen
        for part in self.slices:
            n = part.live.shape[0]
            if n and (not self.seen or memcmp(&part.live[0], &part.last[0], n) != 0):
                memcpy(&part.last[0], &part.live[0], n)
                changed = True
        self.seen = True
        return changed


cdef class WeldInputs:
    """Reuse the attachment sample while every live flag and recorded force agrees."""
    cdef tuple ids, last
    cdef const unsigned char[::1] active

    def __init__(self, active, ids):
        self.active = memoryview(active).cast("B")
        self.ids = ids

    def __call__(self, dict records):
        cdef Py_ssize_t i, slot
        cdef tuple old
        cdef object key
        if self.last is not None:
            for i, key in enumerate(self.ids):
                slot = key
                old = self.last[i]
                if bool(self.active[slot]) != old[0] or records.get(key) != old[1]:
                    break
            else:
                return self.last
        # Contacts stores immutable force triples or None. Never retain the
        # dictionary itself, which can be replaced by a restore.
        self.last = tuple((bool(self.active[<Py_ssize_t>key]), records.get(key)) for key in self.ids)
        return self.last


cdef class FramePose:
    """Watch exact bytes, retaining NumPy's transform and fresh return values."""
    cdef object xp, xm, lp, local_rotation, pos, rot
    cdef double center_x, center_y
    cdef PoseWatch moved
    cdef tuple rim, frozen

    def __init__(self, xp, xm, lp, local_rotation):
        self.xp, self.xm, self.lp, self.local_rotation = xp, xm, lp, local_rotation
        self.moved = PoseWatch((xp, xm, lp))

    cdef void refresh(self) except *:
        if self.moved.changed() or self.pos is None:
            self.pos, self.rot = self.xp + self.xm @ self.lp, self.xm @ self.local_rotation
            self.rim = self.frozen = None
            self.center_x, self.center_y = self.pos[0], self.pos[1]

    def __call__(self):
        return self.read()

    cdef tuple read(self):
        self.refresh()
        return self.pos.copy(), self.rot.copy()

    cdef tuple vessel(self):
        # The stock vessel and its commands only read this private input.
        # Keep immutable backing storage. Public reader calls still return fresh snapshots.
        self.refresh()
        if self.frozen is None:
            import numpy as np
            self.frozen = (np.frombuffer(self.pos.tobytes(), dtype=self.pos.dtype),
                           np.frombuffer(self.rot.tobytes(), dtype=self.rot.dtype).reshape((3, 3)))
        return self.frozen

    cdef tuple opening(self):
        # Snapshot immutable scalars at the reader's slot. The publicly
        # exposed lists, heat offset and all field levels remain live.
        if self.rim is None:
            self.rim = (tuple(map(float, self.pos)), tuple(map(float, self.rot[:, 2])))
        return self.rim

    def near_stream(self, double x, double y, double radius):
        """Broad phase only. Keep the exact circular test in LiquidField."""
        self.refresh()
        if (abs(self.center_x - x) > 2 * radius or
                abs(self.center_y - y) > 2 * radius):
            return None
        return self.pos.copy(), self.rot.copy()


cdef class WeldGate:
    """Native counterpart to World._bind_weld_sleep's changed callback."""
    cdef object world, beh, cs, trees, moved, attached, clock, gate, saved, previous
    cdef WeldInputs sample

    def __init__(self, world, beh, cs, trees, sample, moved, attached, clock, gate):
        self.world, self.beh, self.cs, self.trees = world, beh, cs, trees
        self.sample, self.moved, self.attached, self.clock, self.gate = sample, moved, attached, clock, gate

    def __call__(self):
        return self.changed()

    cdef bint changed(self) except -1:
        cdef object cs = self.cs, b = self.beh, t, now, forces, state
        cdef bint changed
        if cs.CHECK_HELD or "step" in b.__dict__:
            return True
        if not cs._held:
            cs._sync()
        if cs._just is not None:
            for t in cs._just:
                if t in self.trees:
                    return True
        now = self.world.k
        forces = self.sample(cs._eq)
        state = b.s
        changed = not (self.attached and state[self.attached]) and self.moved()
        if (changed or self.previous != now - b._every or self.saved is None
                or self.saved[0] != state or self.saved[1] != b.p or self.saved[2] != forces):
            self.previous = now
            self.saved = deepcopy((state, b.p, forces))
            return True
        self.previous = now
        if self.clock is not None and self.gate["dormant"]:
            b._inp["t"] = self.clock()
        return False


# CPython publishes dictionary mutations while holding the GIL. Use one
# optional watcher per interpreter, not one per object. Each counter holds
# no object references. A slot collision just repeats the full idle check.
cdef extern from *:
    """
    #if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_GIL_DISABLED)
    // Mix arena and within-arena address bits so that edits in one room
    // rarely invalidate identical layouts in the others.
    static uint64_t revisions[65536];

    static inline unsigned revision_slot(PyObject* obj) {
        uintptr_t p = (uintptr_t)obj;
        return ((p >> 6) ^ (p >> 22)) & 65535;
    }

    static int invalidate_idle(PyDict_WatchEvent event, PyObject* mapping,
                               PyObject* key, PyObject* value) {
        revisions[revision_slot(mapping)]++;
        return 0;
    }

    static int watch_idle(PyObject* mapping) {
        static int watcher = -2;
        if (watcher == -2) {
            watcher = PyDict_AddWatcher(invalidate_idle);
            if (watcher < 0) PyErr_Clear();  // no free slot: use normal dispatch
        }
        if (watcher < 0) return 0;
        if (PyDict_Watch(watcher, mapping) < 0) return -1;
        return 1;
    }

    static inline uint64_t revision(PyObject* obj) {
        return revisions[revision_slot(obj)];
    }
    #else
    static int watch_idle(PyObject* mapping) { return 0; }
    static inline uint64_t revision(PyObject* obj) { return 0; }
    #endif
    """
    uint64_t revision(object mapping)
    int watch_idle(object mapping) except -1


# Stock subscriptions must also notice a wholesale replacement of __dict__.
# The dictionary itself has a watcher, the attribute lookup does not.
cdef extern from "Python.h":
    object PyObject_GenericGetDict(object, void*)


cdef class Row:
    cdef object beh, readers, writers, trees, gate, damping_writer, damping_slot
    cdef dict inp
    cdef bint stock_time, local_control, passive_output, container
    cdef object idle_check
    cdef dict attrs, bound_state, bound_params
    cdef uint64_t attr_version, state_version, param_version
    cdef double last_position, stop_value
    cdef const double[::1] damping
    cdef Py_ssize_t stop_index
    cdef object wake_log, wake_key, outputs
    cdef uint64_t bind_version
    cdef bint cached
    cdef VesselSample vessel
    cdef int policy, seal_joint
    cdef dict source
    cdef object field, engaged
    cdef object previous, params, values, park, external, ready, sample
    cdef Py_ssize_t pa, va
    cdef readonly int period, kind, joint

    def __init__(self, row, gate, qpos, clock):
        from robocare.behaviors.devices import (AirConditioner, CoupledJoints, PinLock,
            PushLatch, SealedCap, StopDetent, ThreadedCap, WheelBrake, Zipper)
        from robocare.behaviors.fields import SignalField
        self.beh, self.period, self.readers, self.writers, self.inp = row
        self.trees, self.gate = gate
        self.external = self.gate.get("external") if self.gate is not None else None
        self.kind = 0
        self.joint = self.seal_joint = -1
        b = self.beh
        if 'step' in vars(b):
            return
        from robocare.behaviors.devices.liquids import LiquidContainer
        from robocare.behaviors.fields import LiquidField, HeatField
        if type(b) is LiquidContainer and type(b.f.get("liquid")) is LiquidField:
            liquid = b.f["liquid"]
            self.container = (type(liquid.heat) is HeatField and "set_pose" not in vars(liquid)
                              and "set_pos" not in vars(liquid.heat) and "_mix" not in vars(b))
        self.ready = getattr(b, "_ready", None)
        # Concrete devices can select their ports for the current phase.
        # A subclass or a custom step must explicitly opt back in.
        select = vars(type(b)).get("_sample_ports")
        if select is not None:
            self.sample = select(b, self.readers)
        if (type(b) is AirConditioner and type(b.f.get("signal")) is SignalField
                and "_commands" not in vars(b) and "receive" not in vars(b.f["signal"])):
            self.policy = 1
        elif type(b) is ThreadedCap and self.trees is None:
            self.park = self.writers.get("free_qpos")
            slot = getattr(self.park, "_free_slot", None)
            if type(slot) is tuple and len(slot) == 2:
                self.pa, self.va = slot
                self.policy = 2
        elif (type(b) in (WheelBrake, Zipper, CoupledJoints, PinLock, PushLatch, SealedCap)
              and self.trees is None and not b._qtrees):
            # Scalar, deterministic devices without an integrator. For a
            # SealedCap the clock is consumed only at a threshold crossing.
            self.policy = 3
        if self.trees is not None:
            return
        roles = tuple(r for r, read in self.readers)
        # The common cap reads a screw joint and the attached flag from
        # another device. Only bind directly to the stock scalar readers.
        if (type(b) is SealedCap and self.policy == 3 and roles == ('turn', 'engaged', 't')
                and self.readers[2][1] is clock):
            read = self.readers[1][1]
            if (type(read) is partial and not read.keywords and len(read.args) == 1
                    and type(getattr(read.func, '__self__', None)) is dict and read.func == read.func.__self__.__getitem__):
                self.seal_joint = _joint(self.readers[0][1], qpos)
                self.source = read.func.__self__
                self.field = read.args[0]
        # An idle declaration only applies to the exact class and full
        # input signature. Additional handles, locks and timers stay live.
        options = vars(type(b))
        if roles == options.get("idle_inputs"):
            if roles == ('door',):
                self.kind = 2
            elif roles == ('joint', 't'):
                self.kind = 3 if options.get("idle_output") == "damping" else 1
            self.idle_check = b._idle
        elif type(b) is StopDetent and roles == ('joint', 't'):
            self.kind = 4
        if self.kind:
            self.joint = _joint(self.readers[0][1], qpos)
            self.stock_time = self.kind != 2 and self.readers[1][1] is clock
            if self.joint < 0:
                self.kind = 0
            elif self.kind == 3:
                self.damping_writer = self.writers.get('damping')
                self.damping_slot = getattr(self.damping_writer, '_damping_slot', None)
                if self.damping_slot is not None:
                    self.wake_log, self.wake_key, self.damping, self.stop_index = self.damping_slot
        self.local_control = ((self.kind == 2 or (self.kind in (1, 3) and self.stock_time))
                              and self.ready is None and not getattr(b, '_qtrees', True))


cdef inline bint unchanged(double a, double b):
    return a == b and (a != 0 or signbit(a) == signbit(b))


cdef inline void put_position(dict inp, object key, double q) except *:
    # Reuse the Python float only while it is the exact input, including
    # signed zero. Commands may also update inp between dispatches.
    cdef object previous = inp.get(key)
    if type(previous) is not float or not unchanged(previous, q):
        inp[key] = q


cdef inline bint detent_idle(Row row, double q):
    cdef object b = row.beh
    cdef dict s = b.s, p = b.p
    cdef double x, h, bound
    cdef int i
    cdef list stops
    # If neither adjacent threshold is crossed, the index cannot change.
    # A moving dial must still update its settled flag between stops.
    i = s['index']
    stops = b.stops
    x = stops[i]
    h = p['hyst']
    if i + 1 < len(stops):
        bound = stops[i + 1]
        if q > (x + bound) / 2 + h * (bound - x):
            return False
    if i > 0:
        bound = stops[i - 1]
        if q < (x + bound) / 2 - h * (x - bound):
            return False
    return (abs(q - x) < <double>p['settle_tol'] * <double>b.gap) == s['settled']


cdef inline bint dependencies_unchanged(Row row):
    return (row.cached and row.attrs is PyObject_GenericGetDict(row.beh, NULL) and revision(row.attrs) == row.attr_version
            and revision(row.bound_state) == row.state_version
            and revision(row.bound_params) == row.param_version)


cdef inline void subscribe(Row row, dict attrs, dict state, dict params) except *:
    if watch_idle(attrs) and watch_idle(state) and watch_idle(params):
        row.attrs, row.bound_state, row.bound_params = attrs, state, params
        row.attr_version = revision(attrs)
        row.state_version = revision(state)
        row.param_version = revision(params)
        row.cached = True


cdef inline void watch_scalars(Row row, dict state) except *:
    cdef dict attrs = row.beh.__dict__, params = attrs["p"]
    cdef object value
    for value in state.values():
        if type(value) not in (bool, int, float, str) and value is not None:
            return
    for value in params.values():
        if type(value) not in (bool, int, float, str) and value is not None:
            return
    subscribe(row, attrs, state, params)


cdef inline bint output_held(Row row):
    if row.kind != 3:
        return True
    # Another spring can rewrite damping without changing the joint angle.
    if revision(row.outputs) != row.bind_version:
        return False
    if row.passive_output:
        return True
    if row.writers.get('damping') is not row.damping_writer:
        return False
    cdef object last = row.wake_log.get(row.wake_key)
    return (type(last) is float and unchanged(last, row.stop_value)
            and unchanged(row.damping[row.stop_index], row.stop_value))


cdef inline void arm_control(Row row, double q, object out) except *:
    if "step" in vars(row.beh):
        row.local_control = False
        return
    if row.kind == 3:
        row.outputs = row.beh._bind
        row.passive_output = not out and 'damping' not in row.outputs
        if not row.passive_output:
            if (row.damping_slot is None or row.writers.get('damping') is not row.damping_writer
                    or not out or len(out) != 1 or type(out.get('damping')) is not float):
                return
            row.stop_value = out['damping']
        if not watch_idle(row.outputs):
            return
        row.bind_version = revision(row.outputs)
    elif out:
        return
    if row.idle_check():
        watch_scalars(row, row.beh.s)
        row.last_position = q


cdef inline bint same_values(dict current, dict saved, bint skip_clock):
    cdef object k, v, prev
    if len(current) != len(saved):
        return False
    for k, v in current.items():
        if skip_clock and k == 't':
            continue
        prev = saved.get(k)
        if v is prev and v is not None:
            continue
        if type(v) is not float or type(prev) is not float or not unchanged(v, prev):
            return False
    return True


cdef inline bint parked(Row row, object w, object cs, double[:] pos, double[:] vel):
    # A parked twin is still held. Reassert its pose and zero its velocity
    # even when another writer moved it earlier in the same tick.
    cdef object b = row.beh
    cdef dict s = b.s
    cdef double a, turns, rise
    cdef int k
    if not s['engaged'] or w._qheld.get(b.name) != ('free_qpos',):
        return False
    if row.writers['free_qpos'] is not row.park or type(b.parked) is not list or len(b.parked) != 7:
        return False
    a = row.inp['turn']
    if not abs(a) < <double>b.release:
        return False
    turns = abs(a) / 6.283185307179586
    rise = <double>b.p['pitch'] * turns
    if 'rise_spring' in b._bind and abs(rise - <double>s['_rise']) > 2e-5:
        return False
    s['turns'] = turns
    # A twin whose coordinates already match has not invalidated the
    # current contact snapshot. Preserve the held read until a real edit.
    for k in range(7):
        a = b.parked[k]
        if not unchanged(pos[row.pa+k], a):
            cs._held = False
            pos[row.pa+k] = a
    for k in range(6):
        if not unchanged(vel[row.va+k], 0.):
            cs._held = False
            vel[row.va+k] = 0.
    return True


cdef class VesselSample:
    """Immutable input values from the last successful stock vessel update."""
    cdef tuple rim, levels
    cdef list pos, axis, base
    cdef dict mix, public_mix, attrs
    cdef object height, output


cdef inline object container_step(Row row, dict inp, double dt, tuple rim):
    cdef object b = row.beh
    cdef dict state = b.s, params = b.p
    cdef object name = b.name, liquid = b.f["liquid"]
    cdef dict contents = liquid.s["c"][name]
    cdef object T, closed, volume, h
    cdef VesselSample sample = row.vessel
    cdef dict heat_pos = liquid.heat.s["pos"]
    cdef list loc, axis
    cdef tuple levels
    if rim is None or "_tea_target_s" in state or "step" in vars(b):
        return b.step(inp, dt)
    closed = b._closed(inp)
    T = liquid.temp(name)
    volume = contents["V"]
    h = liquid.static[name]["h"]
    if sample is None:
        sample = row.vessel = VesselSample()
    # A stable pose does not imply a stable liquid. Check the thermal and
    # transfer inputs separately, and repair any edits to the public lists.
    if (sample.rim is not rim or sample.height != h or contents["pos"] != sample.pos
            or contents["axis"] != sample.axis or heat_pos.get(name) != sample.base):
        loc, axis = list(rim[0]), list(rim[1])
        contents["pos"], contents["axis"] = loc, axis
        heat_pos[name] = [float(loc[0] - h * axis[0]), float(loc[1] - h * axis[1]),
                          float(loc[2] - h * axis[2])]
        sample.pos, sample.axis, sample.base = loc.copy(), axis.copy(), heat_pos[name].copy()
        sample.rim, sample.height = rim, h
    levels = (volume, T, closed, contents["tilt"], contents["pouring"],
              contents["out_l"], contents["in_l"], contents["kind"])
    if (dependencies_unchanged(row) and sample.levels == levels
            and contents["mix"] == sample.mix and state["mix_ml"] == sample.public_mix
            and contents["attrs"] == sample.attrs and state["attrs"] == sample.attrs):
        return sample.output
    row.cached = False
    if closed != state["closed"]:
        liquid.set_closed(name, closed)
        b.f["heat"].link(name, b.f["heat"].p["ambient"],
                         params["closed_loss_w_per_k"] if closed else params["loss_w_per_k"])
    state["volume_l"] = volume
    state["fill_frac"] = volume / params["capacity_l"]
    state["temp_c"] = T
    state["too_hot"] = volume > 1e-4 and T > params["hot_c"]
    state["tilt_deg"] = math.degrees(contents["tilt"])
    state["pouring"] = contents["pouring"]
    state["closed"] = closed
    state["poured_out_l"] = contents["out_l"]
    state["received_l"] = contents["in_l"]
    state["kind"] = contents["kind"]
    state["mix_ml"] = {k: v * 1e3 for k,v in contents["mix"].items()}
    state["attrs"] = dict(contents["attrs"]) if volume > 0 else {}
    sample.output = dict(level=round(state["fill_frac"], 2),
                         steam=volume > 1e-3 and T > params["steam_c"] and not closed)
    sample.levels = levels
    sample.mix = contents["mix"].copy()
    sample.public_mix = state["mix_ml"].copy()
    sample.attrs = state["attrs"].copy()
    subscribe(row, b.__dict__, state, params)
    return sample.output


cdef class VisualWriter:
    """Same equality and event order as Timeline.record, including after a restore."""
    cdef object timeline, data, key
    cdef public object _contact_neutral

    def __init__(self, timeline, data, key):
        self.timeline, self.data, self.key = timeline, data, key

    cdef inline void emit(self, object value) except *:
        cdef object timeline = self.timeline
        cdef object state = timeline.state
        if type(state) is not dict:
            timeline.record(self.data.time, self.key, value)
        elif (<dict>state).get(self.key, timeline) != value:
            state[self.key] = value
            timeline.events.append((float(self.data.time), self.key, value))

    def __call__(self, value):
        self.emit(value)


cdef class Plan:
    cdef object liquid
    cdef int liquid_period
    cdef list phases
    cdef int period
    cdef object order, gates, qpos, clock
    cdef double[:] positions
    cdef double[:] velocities
    cdef const int[:] tree_flags
    cdef object qvel, awake

    def __init__(self, w, gates):
        cdef Row row
        from robocare.behaviors.devices import JointFriction
        from robocare.behaviors.fields import LiquidField
        liquid = getattr(w, "fields", {}).get("liquid")
        if type(liquid) is LiquidField and liquid.every >= 5 and "step" not in vars(liquid):
            self.liquid = liquid
            self.liquid_period = liquid.every
        self.clock = getattr(w, '_clock', None)
        self.order, self.gates, self.qpos = w._order, gates, w.data.qpos
        # Each binding owns its data for the lifetime of the plan. Reuse
        # buffer views across ticks, still reading live values in row order.
        self.positions = self.qpos
        self.velocities = None
        self.tree_flags = None
        if gates is None:
            rows = [Row(entry, getattr(entry[0], "_weld_gate", (None, None)), self.qpos, self.clock) for entry in w._order]
        else:
            rows = [Row(entry, gate, self.qpos, self.clock) for entry, gate in zip(w._order, gates, strict=True)]
        # JointFriction only writes at setup. Keep the binding for snapshots.
        rows = [row for row in rows if not (type(row.beh) is JointFriction and
                'step' not in vars(row.beh) and not row.readers)]
        cycle = lcm(*(row.period for row in rows))
        # Never expand an unbounded least common multiple.
        self.period = cycle if cycle <= 200 else 0
        self.phases = [[row for row in rows if i % row.period == 0]
                       for i in range(self.period)] if self.period else [rows]

    def stats(self):
        return [sum(r.kind == k for r in self.phases[0]) for k in range(5)]

    def run(self, w, gates, cs):
        cdef Row row
        cdef tuple rim
        cdef long long k = w.k
        cdef double dt = w.dt, q
        cdef bint candidate, active, candidate_inputs
        # World.step advances no simulation time. Only share the stock clock,
        # and read custom clocks at their precise place in the device order.
        cdef object now = self.clock() if self.clock is not None else None
        cdef object awake = w.data.tree_awake
        cdef object qvel = getattr(w.data, 'qvel', None)
        cdef Py_ssize_t index
        cdef double[:] pos = self.positions
        if awake is not self.awake:
            self.tree_flags = awake if getattr(awake, 'dtype', None) == 'int32' else None
            self.awake = awake
        if qvel is not self.qvel:
            self.velocities = qvel
            self.qvel = qvel
        cdef const int[:] live = self.tree_flags
        cdef double[:] vel = self.velocities
        cdef double acc
        cdef object writer
        cdef dict state
        if w._order is not self.order or gates is not self.gates or w.data.qpos is not self.qpos:
            raise RuntimeError("HOME bindings changed, rebuild the dispatch plan")
        # Phase three avoids the 4/10/20-step device bursts. Stage only
        # private fluxes. The original field still decides when to publish.
        if self.liquid is not None and self.liquid._g is not None and k % self.liquid_period == 3:
            grid_time = self.liquid._gacc + self.liquid_period * dt
            if grid_time >= self.liquid.p["grid_update_s"] - 1e-9:
                from robocare.behaviors.liquid_grid import SpillGrid
                if type(self.liquid._g) is SpillGrid:
                    self.liquid._g._prepare_flow(grid_time)
        for row in self.phases[k % self.period if self.period else 0]:
            if not self.period and k % row.period:
                continue
            # The subscription was armed only after checking for an idle
            # control. Changed inputs and running timers fall through.
            if (row.local_control and row.cached and unchanged(pos[row.joint], row.last_position)
                    and dependencies_unchanged(row) and output_held(row)):
                if row.stock_time:
                    row.inp['t'] = now
                continue
            if type(row.ready) is InputEvents:
                if not (<InputEvents>row.ready).ready():
                    continue
            elif row.ready is not None and not row.ready():
                continue
            candidate = False
            if row.trees is not None:
                active = False
                for tree in row.trees:
                    index = tree
                    active = live[index] != 0 if live is not None else bool(awake[tree])
                    if active:
                        break
                if not active and row.external is not None:
                    active = ((<WeldGate>row.external).changed() if type(row.external) is WeldGate
                              else bool(row.external()))
                if active:
                    row.gate['dormant'] = False
                elif row.gate['dormant']:
                    continue
                else:
                    candidate = True
            before = deepcopy(row.beh.s) if candidate else None
            if row.policy == 1:
                # With no delivered signals only the accumulator changes
                # before the 50 ms deadline. Preserve its exact additions.
                if not row.beh.f['signal'].s['prev']:
                    state = row.beh.s
                    acc = <double>state['_acc'] + dt * row.period
                    if acc < 0.05:
                        state['_acc'] = acc
                        if 'receiver' in row.beh._bind:
                            row.inp['receiver'] = None
                        continue
            if (row.seal_joint >= 0 and row.cached and unchanged(row.last_position, pos[row.seal_joint])
                    and dependencies_unchanged(row)):
                if type(row.engaged) is bool and row.source[row.field] is row.engaged:
                    row.inp['t'] = now
                    continue
            if row.kind:
                q = pos[row.joint]
                if row.kind != 2:
                    put_position(row.inp, 'joint', q)
                    row.inp['t'] = now if row.stock_time else row.readers[1][1]()
                else:
                    put_position(row.inp, 'door', q)
                row.cached = False
                if row.kind == 4 and (gates is not None or not row.beh._qtrees) and detent_idle(row, q):
                    continue
            else:
                readers = row.readers if row.sample is None else row.sample()
                rim = None
                for role, read in readers:
                    if type(read) is FramePose:
                        if (row.container and role == "opening" and "step" not in vars(row.beh)
                                and "command" not in vars(row.beh)):
                            row.inp[role] = (<FramePose>read).vessel()
                            rim = (<FramePose>read).opening()
                        else:
                            row.inp[role] = (<FramePose>read).read()
                    else:
                        row.inp[role] = now if read is self.clock else read()
            if row.policy == 2 and gates is None and vel is not None:
                if parked(row, w, cs, pos, vel):
                    continue
            elif row.policy == 3:
                if row.seal_joint >= 0:
                    row.last_position = row.inp['turn']
                    row.engaged = row.inp['engaged']
                candidate_inputs = row.previous is not None and same_values(row.inp, row.values, True)
                if candidate_inputs and dependencies_unchanged(row):
                    continue
                row.cached = False
                state = row.beh.s
                if candidate_inputs and same_values(state, row.previous, False) and row.beh.p == row.params:
                    watch_scalars(row, state)
                    continue
                before = state.copy()
                row.previous = None
            if row.container:
                out = container_step(row, row.inp, dt * row.period, rim)
            else:
                out = row.beh.step(row.inp, dt * row.period)
            if row.local_control:
                if row.kind == 3 and out:
                    cs._held = False
                arm_control(row, q, out)
            if row.policy == 3 and not out and same_values(row.beh.s, before, False):
                row.previous, row.values, row.params = before, row.inp.copy(), row.beh.p.copy()
                watch_scalars(row, row.beh.s)
            if out:
                for role, value in out.items():
                    writer = row.writers[role]
                    if cs._held and getattr(writer, '_contact_neutral', None) != id(writer):
                        cs._held = False
                    if gates is not None:
                        cs._scope = False
                    if type(writer) is VisualWriter:
                        (<VisualWriter>writer).emit(value)
                    else:
                        writer(value)
                cs._scope = True
            if gates is None and row.beh._qtrees:
                w._hold_ended(row.beh, out or {})
            if candidate and row.beh.s == before:
                row.gate['dormant'] = True


def elliptic_forces(const long[::1] rows, const int[:] address, const int[:] dim,
                    const double[:] adhesion, const double[:] force, double[:, ::1] out):
    """Batch the elliptic branch of mj_contactForce into a zero-filled record."""
    cdef Py_ssize_t i, j, k, start
    if out.shape[0] != rows.shape[0] or out.shape[1] != 6:
        raise ValueError("Inconsistent force record layout")
    for i in range(rows.shape[0]):
        j = rows[i]
        start = address[j]
        if start >= 0:
            for k in range(dim[j]):
                out[i, k] = force[start + k]
            out[i, 0] -= adhesion[j]


@cython.boundscheck(False)
@cython.wraparound(False)
def recorded_change(const double[::1] pos, const double[::1] ref, const unsigned char[::1] recorded):
    """Common case: no sleeping joint was written. Keep the original fallback for changed trees."""
    cdef Py_ssize_t i, n = pos.shape[0]
    cdef int changed = 0
    if ref.shape[0] != n or recorded.shape[0] != n:
        raise ValueError("Inconsistent recorded joint layout")
    for i in range(n):
        changed |= recorded[i] & (pos[i] != ref[i])
    return changed != 0


ctypedef fused BodyId:
    int
    long


def port_rows(const BodyId[:, :] body, const unsigned char[:, :] left,
              const unsigned char[:, :] right, const unsigned char[:] used):
    """Group contact rows by port, preserving table order and both orientations."""
    cdef Py_ssize_t i, j, a, b
    cdef list rows = [[] for j in range(left.shape[0])]
    for i in range(body.shape[0]):
        a, b = body[i, 0], body[i, 1]
        if a < 0 or b < 0 or not (used[a] or used[b]):
            continue
        for j in range(left.shape[0]):
            if (left[j, a] and right[j, b]) or (left[j, b] and right[j, a]):
                rows[j].append(i)
    return rows


@cython.boundscheck(False)
@cython.wraparound(False)
def missing_records(const int[::1] awake, const unsigned char[::1] has):
    """Same-time read. Unlike an update, only sleeping trees need a record."""
    cdef Py_ssize_t t
    cdef int missing = 0
    if awake.shape[0] != has.shape[0]:
        raise ValueError("Inconsistent tree record layout")
    for t in range(awake.shape[0]):
        missing |= (awake[t] == 0) & (has[t] == 0)
    return missing != 0


@cython.boundscheck(False)
@cython.wraparound(False)
def sleep_records_match(const int[::1] awake, const unsigned char[::1] prev, const unsigned char[::1] has):
    """No transition, no missing record, and no awakened record pending removal."""
    cdef Py_ssize_t t
    cdef int changed = 0
    if awake.shape[0] != prev.shape[0] or awake.shape[0] != has.shape[0]:
        return False
    for t in range(awake.shape[0]):
        changed |= ((awake[t] != 0) != prev[t]) | (prev[t] == has[t])
    return changed == 0


def pending_mass_awake(dirty, const int[:] tree_ids, const int[:] awake):
    """Check only bodies whose mass changed. All tree indices are live."""
    cdef Py_ssize_t body, tree
    for body in dirty:
        tree = tree_ids[body]
        if tree < 0 or awake[tree]:
            return True
    return False


def contact_stamp(const double[:] dist, const int[:, :] geom, const double[:, :] pos):
    """Copy strided contacts once in row order, including signed zero and NaN payloads."""
    cdef Py_ssize_t i, j, n = dist.shape[0]
    if geom.shape[0] != n or geom.shape[1] != 2 or pos.shape[0] != n or pos.shape[1] != 3:
        raise ValueError("Inconsistent contact layout")
    cdef Py_ssize_t width = 4 * sizeof(double) + 2 * sizeof(int)
    if n > PY_SSIZE_T_MAX // width:
        raise OverflowError("Contact stamp too large")
    cdef bytes stamp = PyBytes_FromStringAndSize(NULL, n * width)
    cdef char* dst = PyBytes_AS_STRING(stamp)
    for i in range(n):
        memcpy(dst, &dist[i], sizeof(double))
        memcpy(dst + sizeof(double), &geom[i, 0], sizeof(int))
        memcpy(dst + sizeof(double) + sizeof(int), &geom[i, 1], sizeof(int))
        dst += sizeof(double) + 2 * sizeof(int)
        for j in range(3):
            memcpy(dst, &pos[i, j], sizeof(double))
            dst += sizeof(double)
    return stamp


def same_contacts(table, live):
    """Compare the live suffix in table order, including flex ids and solver addresses."""
    cdef const long[:, :] geom=table.geom, flex=table.flex, vert=table.vert, elem=table.elem
    cdef const int[:, :] g=live.geom, f=live.flex, v=live.vert, e=live.elem
    cdef const long[:] efc=table.efc
    cdef const int[:] adr=live.efc_address
    cdef const double[:] dist=table.dist, d=live.dist
    cdef const double[:, :] pos=table.pos, p=live.pos, frame=table.frame, r=live.frame
    cdef Py_ssize_t i, j, k, offset=table._nrec
    if d.shape[0] + offset != dist.shape[0]:
        return False
    for i in range(d.shape[0]):
        j = offset + i
        if d[i] != dist[j] or adr[i] != efc[j]:
            return False
        for k in range(2):
            if (g[i,k] != geom[j,k] or f[i,k] != flex[j,k] or
                    v[i,k] != vert[j,k] or e[i,k] != elem[j,k]):
                return False
        for k in range(3):
            if p[i,k] != pos[j,k]:
                return False
        for k in range(9):
            if r[i,k] != frame[j,k]:
                return False
    return True


cdef inline bint film_cell(const double[:, :] pos, Py_ssize_t k, const double[:, :] z,
                           const double[:, :] mu, double x0, double y0, double dx,
                           Py_ssize_t* i, Py_ssize_t* j) except -1:
    cdef double u = (pos[k, 0] - x0) / dx
    cdef double v = (pos[k, 1] - y0) / dx
    # For finite nonnegative offsets truncation is floor, including at cell edges.
    if not (0 <= u < mu.shape[1] and 0 <= v < mu.shape[0]):
        return False
    i[0], j[0] = <Py_ssize_t>u, <Py_ssize_t>v
    return isfinite(mu[j[0], i[0]]) and abs(pos[k, 2] - z[j[0], i[0]]) < .02


def wet_contacts(const int[:, :] geom, const double[:, :] pos, double[:, :] friction,
                 const unsigned char[:] mask, const double[:, :] z, const double[:, :] mu,
                 double x0, double y0, double dx):
    """Apply a single grid's film without per-step index or coefficient arrays."""
    cdef Py_ssize_t k, i = 0, j = 0, changed = 0
    cdef int a, b
    cdef double cap
    for k in range(geom.shape[0]):
        a, b = geom[k, 0], geom[k, 1]
        if not ((a >= 0 and mask[a]) or (b >= 0 and mask[b])):
            continue
        if not film_cell(pos, k, z, mu, x0, y0, dx, &i, &j):
            continue
        cap = mu[j, i]
        if cap < friction[k, 0] or cap < friction[k, 1]:
            if cap < friction[k, 0]:
                friction[k, 0] = cap
            if cap < friction[k, 1]:
                friction[k, 1] = cap
            changed += 1
    return changed


def wet_loads(const long[:, :] geom, const double[:, :] pos, const unsigned char[:] active,
              const unsigned char[:] mask, const double[:, :] z, const double[:, :] mu,
              const unsigned char[:, :] reduced, double x0, double y0, double dx):
    """Contact rows over a new or weaker film, including recorded sleeping contacts."""
    cdef Py_ssize_t k, i = 0, j = 0
    cdef long a, b
    cdef list hits = []
    for k in range(geom.shape[0]):
        if not active[k]:
            continue
        a, b = geom[k, 0], geom[k, 1]
        if not ((a >= 0 and mask[a]) or (b >= 0 and mask[b])):
            continue
        if film_cell(pos, k, z, mu, x0, y0, dx, &i, &j) and reduced[j, i]:
            hits.append(k)
    return hits


cdef class _Signal:
    cdef dict source
    cdef object key, last
    cdef const double[::1] coord
    cdef Py_ssize_t index
    cdef double previous

    def __init__(self, source, key):
        if type(source) is dict:
            self.source, self.key = source, key
        else:
            self.coord, self.index = source, key

    cdef bint changed(self) except -1:
        cdef object value
        cdef double q
        if self.source is not None:
            value = self.source[self.key]
            if self.last != value:
                self.last = value
                return True
        else:
            q = self.coord[self.index]
            if q != self.previous:
                self.previous = q
                return True
        return False


cdef class InputEvents:
    """Recheck changed scalar bindings, poses, clocks and deadlines in device order."""
    cdef list inputs
    cdef object active, moved, world, device, epoch, cs, version
    cdef tuple trees
    cdef const int[::1] awake
    cdef bint timed

    def __init__(self, world, device, slots, active, moved, timed, cs=None, trees=()):
        if cs is not None:
            self.cs, self.trees = cs, tuple(trees)
            self.awake = world.data.tree_awake
        self.world, self.device = world, device
        self.inputs = [_Signal(a, b) for a, b in slots]
        self.active, self.moved, self.timed = active, moved, timed

    def invalidate(self):
        self.epoch = None

    def __call__(self):
        return self.ready()

    cdef bint contact_changed(self) except -1:
        # Only an unchanged sleeping record can stand in for a contact
        # sample. A wake, fresh record, teleport or writer ends reuse.
        cdef object cs = self.cs, sample = None
        cdef Py_ssize_t tree
        cdef bint changed
        if not cs._held:
            cs._sync()
        if (cs._scope and not cs.CHECK_HELD and cs._prev is not None
                and cs._just is None and cs._cache is None):
            for tree in self.trees:
                if self.awake[tree]:
                    break
            else:
                sample = cs._ver
        changed = sample is None or sample != self.version
        self.version = sample
        return changed

    cdef bint ready(self) except -1:
        cdef object deadline, epoch = self.world._event_epoch
        cdef bint changed = self.epoch is not epoch
        cdef _Signal item
        self.epoch = epoch
        if self.timed:
            self.device._inp["t"] = self.world.data.time
        for item in self.inputs:
            if item.changed():
                changed = True
        if self.cs is not None and self.contact_changed():
            changed = True
        if type(self.moved) is PoseWatch:
            if (<PoseWatch>self.moved).changed():
                changed = True
        elif self.moved is not None and self.moved():
            changed = True
        if changed or (self.active is not None and self.active()):
            return True
        deadline = self.device.s.get("_wake_at")
        return deadline is not None and self.world.data.time + 1e-9 >= deadline


include "checks.pxi"
include "motors.pxi"
include "liquids.pxi"
