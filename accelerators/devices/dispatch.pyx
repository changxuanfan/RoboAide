"""Ordered room and HOME dispatch. Keep the existing state, timing and writer protocol."""
from copy import deepcopy
from functools import partial
from math import lcm
from libc.math cimport signbit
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


cdef class Row:
    cdef object beh, readers, writers, trees, gate, damping_writer, damping_slot
    cdef dict inp
    cdef int policy
    cdef object previous, params, values, park, external, ready
    cdef Py_ssize_t pa, va
    cdef readonly int period, kind, joint

    def __init__(self, row, gate, qpos):
        from roboaide.behaviors.devices import (AirConditioner, BistableRocker, CoupledJoints, Latch, PinLock,
            PushLatch, SealedCap, SpringReturnButton, StopDetent, ThreadedCap, WheelBrake, Zipper)
        from roboaide.behaviors.fields import SignalField
        self.beh, self.period, self.readers, self.writers, self.inp = row
        self.trees, self.gate = gate
        self.external = self.gate.get("external") if self.gate is not None else None
        self.kind = 0
        self.joint = -1
        b = self.beh
        if 'step' in vars(b):
            return
        self.ready = getattr(b, "_ready", None)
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
        if roles == ('joint', 't'):
            if type(b) is SpringReturnButton:
                self.kind = 1
            elif type(b) is BistableRocker:
                self.kind = 3
            elif type(b) is StopDetent:
                self.kind = 4
        elif type(b) is Latch and roles == ('door',) and not b.bolt:
            self.kind = 2
        if self.kind:
            self.joint = _joint(self.readers[0][1], qpos)
            if self.joint < 0:
                self.kind = 0
            elif self.kind == 3:
                self.damping_writer = self.writers.get('damping')
                self.damping_slot = getattr(self.damping_writer, '_damping_slot', None)


cdef inline bint unchanged(double a, double b):
    return a == b and (a != 0 or signbit(a) == signbit(b))


cdef inline bint idle(Row row, double q):
    # Read current dictionaries after readers. No stale references after
    # restores or earlier same-tick writes. Preserve signed zero.
    cdef object b = row.beh
    cdef dict s = b.s, p = b.p
    cdef double frac, x, rest, end
    cdef bint near
    cdef int i
    cdef double h, bound
    cdef list stops
    if row.kind == 4:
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
    if row.kind == 1:
        if s['pressed']:
            return False  # dwell and release always execute
        rest = b.rest
        end = b.end
        frac = (q - rest) / (end - rest)
        return frac <= <double>p['press_frac'] and unchanged(frac, s['travel_frac'])
    if b.bolt or p['closer_torque'] > 0:
        return False
    rest = b.closed
    end = b.far
    x = (q - rest) * <double>b.dir
    if p['magnet_torque'] > 0:
        near = x < <double>p['magnet_range']
        if near != s['_mag'] or near != s['latched']:
            return False
    return (x > <double>p['open_tol']) == s['open'] and unchanged(x / abs(end - rest), s['open_frac'])


cdef inline bint rocker_at_stop(Row row, double q, object gates, object cs):
    # On the compression plateau, an armed switch can only reassert its
    # damping. Check the live slot as well as the wake history before skipping.
    cdef object b = row.beh
    cdef dict s = b.s
    cdef double x, base, stop, value
    cdef object writer, previous, wid, array, index, last
    if not s['_armed']:
        return False
    x = (q - <double>b.mid) / <double>b.half
    if not ((abs(x) - 0.5) / 0.45 >= 1.0):
        return False
    if s['_hi']:
        if not (x >= -<double>b.p['hyst']):
            return False
    elif x > <double>b.p['hyst']:
        return False
    if 'damping' in b._bind:
        base = b.base_damping
        stop = b.stop_damping
        value = base + (stop - base)
        writer = row.writers['damping']
        if row.damping_slot is not None and writer is row.damping_writer:
            previous, wid, array, index = row.damping_slot
            last = previous.get(wid)
            if type(last) is float and unchanged(last, value) and unchanged(array.item(index), value):
                return True
        cs._held = False
        if gates is not None:
            cs._scope = False
        writer(value)
        cs._scope = True
    return True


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
    cs._held = False
    for k in range(7):
        pos[row.pa+k] = b.parked[k]
    for k in range(6):
        vel[row.va+k] = 0.
    return True


cdef class Plan:
    cdef list phases
    cdef int period
    cdef object order, gates, qpos, clock

    def __init__(self, w, gates):
        cdef Row row
        from roboaide.behaviors.devices import JointFriction
        self.clock = getattr(w, '_clock', None)
        self.order, self.gates, self.qpos = w._order, gates, w.data.qpos
        if gates is None:
            rows = [Row(entry, getattr(entry[0], "_weld_gate", (None, None)), self.qpos) for entry in w._order]
        else:
            rows = [Row(entry, gate, self.qpos) for entry, gate in zip(w._order, gates, strict=True)]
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
        cdef long long k = w.k
        cdef double dt = w.dt, q
        cdef bint candidate, active
        # World.step advances no simulation time. Only share the stock clock,
        # and read custom clocks at their precise place in the device order.
        cdef object now = self.clock() if self.clock is not None else None
        cdef object awake = w.data.tree_awake
        cdef double[:] pos = w.data.qpos
        cdef double[:] vel = getattr(w.data, 'qvel', None)
        cdef double acc
        cdef object writer
        cdef dict state
        if w._order is not self.order or gates is not self.gates or w.data.qpos is not self.qpos:
            raise RuntimeError("HOME bindings changed, rebuild the dispatch plan")
        for row in self.phases[k % self.period if self.period else 0]:
            if not self.period and k % row.period:
                continue
            if row.ready is not None and not row.ready():
                continue
            candidate = False
            if row.trees is not None:
                active = False
                for tree in row.trees:
                    if awake[tree]:
                        active = True
                        break
                if active or (row.external is not None and row.external()):
                    row.gate['dormant'] = False
                elif row.gate['dormant']:
                    continue
                else:
                    candidate = True
            before = deepcopy(row.beh.s) if candidate else None
            if row.kind:
                q = pos[row.joint]
                if row.kind != 2:
                    row.inp['joint'] = q
                    read = row.readers[1][1]
                    row.inp['t'] = now if read is self.clock else read()
                else:
                    row.inp['door'] = q
                if gates is not None or not row.beh._qtrees:
                    if row.kind == 3:
                        if rocker_at_stop(row, q, gates, cs):
                            continue
                    elif idle(row, q):
                        continue
            else:
                for role, read in row.readers:
                    row.inp[role] = now if read is self.clock else read()
            if row.policy == 1:
                # With no delivered signals only the accumulator changes
                # before the 50 ms deadline. Preserve its exact additions.
                if not row.beh.f['signal'].s['prev']:
                    state = row.beh.s
                    acc = <double>state['_acc'] + dt * row.period
                    if acc < 0.05:
                        state['_acc'] = acc
                        continue
            elif row.policy == 2 and gates is None and vel is not None:
                if parked(row, w, cs, pos, vel):
                    continue
            elif row.policy == 3:
                state = row.beh.s
                if (row.previous is not None and same_values(row.inp, row.values, True)
                        and same_values(state, row.previous, False) and row.beh.p == row.params):
                    continue
                before = state.copy()
                row.previous = None
            out = row.beh.step(row.inp, dt * row.period)
            if row.policy == 3 and not out and same_values(row.beh.s, before, False):
                row.previous, row.values, row.params = before, row.inp.copy(), row.beh.p.copy()
            if out:
                for role, value in out.items():
                    writer = row.writers[role]
                    if cs._held and getattr(writer, '_contact_neutral', None) != id(writer):
                        cs._held = False
                    if gates is not None:
                        cs._scope = False
                    writer(value)
                cs._scope = True
            if gates is None and row.beh._qtrees:
                w._hold_ended(row.beh, out or {})
            if candidate and row.beh.s == before:
                row.gate['dormant'] = True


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


def sleep_records_match(const int[:] awake, const unsigned char[:] prev, const unsigned char[:] has):
    """No transition, no missing record, and no awakened record pending removal."""
    cdef Py_ssize_t t
    if awake.shape[0] != prev.shape[0] or awake.shape[0] != has.shape[0]:
        return False
    for t in range(awake.shape[0]):
        if (awake[t] != 0) != prev[t] or prev[t] == has[t]:
            return False
    return True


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
