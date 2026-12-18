"""Ordered room and HOME dispatch. Keep the existing state, timing and writer protocol."""
from copy import deepcopy
from functools import partial
from math import lcm
from libc.math cimport signbit

# A joint slot replaces only a stock scalar reader. Custom clocks, locks,
# handles and forces run at their original point in the loop.
def _joint(read, qpos):
    if (type(read) is partial and not read.keywords and len(read.args) == 1
            and type(read.args[0]) is int and getattr(read.func, '__self__', None) is qpos
            and read.func == qpos.item and 0 <= read.args[0] < qpos.size):
        return read.args[0]
    return -1


cdef class Row:
    cdef object beh, readers, writers, trees, gate, damping_writer, damping_slot
    cdef dict inp
    cdef readonly int period, kind, joint

    def __init__(self, row, gate, qpos):
        from roboaide.behaviors.devices import BistableRocker, Latch, SpringReturnButton, StopDetent
        self.beh, self.period, self.readers, self.writers, self.inp = row
        self.trees, self.gate = gate
        self.kind = 0
        self.joint = -1
        b = self.beh
        if self.trees is not None or 'step' in vars(b):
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
            rows = [Row(entry, (None, None), self.qpos) for entry in w._order]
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
        cdef const double[:] pos = w.data.qpos
        if w._order is not self.order or gates is not self.gates or w.data.qpos is not self.qpos:
            raise RuntimeError("HOME bindings changed, rebuild the dispatch plan")
        for row in self.phases[k % self.period if self.period else 0]:
            if not self.period and k % row.period:
                continue
            candidate = False
            if row.trees is not None:
                active = False
                for tree in row.trees:
                    if awake[tree]:
                        active = True
                        break
                if active:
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
            out = row.beh.step(row.inp, dt * row.period)
            if out:
                cs._held = False
                if gates is not None:
                    cs._scope = False
                for role, value in out.items():
                    row.writers[role](value)
                cs._scope = True
            if gates is None and row.beh._qtrees:
                w._hold_ended(row.beh, out or {})
            if candidate and row.beh.s == before:
                row.gate['dormant'] = True


def touch_rows(const long[:, :] geom, const unsigned char[:] robot, const unsigned char[:] person):
    """Return ordered (row, person geom) pairs, skipping flex sentinels."""
    cdef Py_ssize_t i
    cdef long a, b
    cdef list hits = []
    for i in range(geom.shape[0]):
        a, b = geom[i, 0], geom[i, 1]
        if a < 0 or b < 0:
            continue
        if person[a] and robot[b]:
            hits.append((i, a))
        elif person[b] and robot[a]:
            hits.append((i, b))
    return hits


def robot_sides(const long[:, :] geom, const unsigned char[:] robot):
    """Flattened indices of robot sides in row order, including self contacts."""
    cdef Py_ssize_t i
    cdef long a, b
    cdef list sides = []
    for i in range(geom.shape[0]):
        a, b = geom[i, 0], geom[i, 1]
        if a >= 0 and robot[a]:
            sides.append(2*i)
        if b >= 0 and robot[b]:
            sides.append(2*i+1)
    return sides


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
