"""The one entry point for reading contacts and contact forces, correct whether or not the trees involved are asleep.

Why: with sleep on (real runs), MuJoCo skips the collision of sleeping trees ("sleeping islands behave like static bodies for collision:
all contacts within an island and between the island and static bodies are skipped", MuJoCo 4.1 sim.rst); a cup asleep on a table has
no row in data.contact and no contact force, so anything that judges support or touch from data.contact reads "not supported" as soon
as the cup falls asleep. MuJoCo has no API that keeps them (its sensors report the last awake value, but contact sensors are listed as
an exception), so this module keeps them.

How: a tree's contacts are recorded at the step it falls asleep. mj_sleep runs at the end of the step and is followed only by the
position stage (engine_forward.c: mj_forwardSkip(mjSTAGE_POS) then mj_updateSleep; collision is not rerun), so data.contact and the
constraint forces of that step still hold the tree's contacts (measured: the step a box falls asleep it has its 4 contacts with a total
normal force of 9.98 N for 9.81 N of weight; the next step none). While a tree sleeps, its recorded rows stand in for the live ones;
nothing moves while it sleeps, so they stay exact. They are dropped when the tree has been awake for a whole step (its contacts are
then in data.contact again). In the step a tree wakes (an awake body touched it, or something wrote to it), data.contact still lacks
its contacts with static and sleeping partners, so the recorded rows fill in the pairs data.contact does not have. A tree that sleeps
without a record (asleep from the start, or put to sleep by a state write) and a sleeping tree whose bodies moved since its record
(a pose written without waking it) get theirs from one forward pass with sleep off on a scratch MjData: the world is never woken.

Use: table(model, data) gives every current contact (live and recorded) as arrays; weld_force(model, data, e) the force of a weld.
Device and robot observations that need sleeping contacts must use this interface. Direct contact arrays
only contain contacts that MuJoCo evaluated on the current step.
Sleep transitions are detected with a single vectorized comparison per step."""

import copy
import hashlib
import weakref

import mujoco
import numpy as np

from robocare import acceleration

_SLEEP = int(mujoco.mjtEnableBit.mjENBL_SLEEP)
_EQ = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
_WELD = int(mujoco.mjtEq.mjEQ_WELD)
_FIELDS = ("geom", "flex", "vert", "elem", "body", "tree", "dist", "pos", "frame", "active", "force")


def sleep_on(model):
    return bool(model.opt.enableflags & _SLEEP)


class Table:
    """All current contacts. Row arrays: geom (n,2) geom ids (-1 for a flex side), flex/vert/elem (n,2) the flex side's flex and its
    vertex or, for a 2-D or 3-D flex colliding by its elements, its element (MuJoCo 4.1: vert -1, elem >= 0),
    body (n,2) (a flex side: its vertex's body, an element's first vertex's body), tree (n,2) (-1 static), dist (n,), pos (n,3), frame (n,9) (normal first, from side 0 to side 1), active (n,) (the contact
    has constraint rows: excluded/margin-only contacts have none), live (n,) the data.contact index or -1 for a recorded row, efc (n,)
    the first constraint row of a live contact (data.efc_*), -1 for a recorded row (a sleeping contact has no rows). Recorded rows come
    first, then the live ones (so the recorded part is copied only when the record changes). A table is valid for the step it was
    made in: its arrays are reused for the next step's table, so take a new one (table()) after every step instead of keeping one.
    force(i): the 6-vector of mj_contactForce for row i (normal first, in the contact frame)."""

    # Columns installed from the shared buffers below. The arrays are views.
    geom: np.ndarray
    flex: np.ndarray
    vert: np.ndarray
    elem: np.ndarray
    body: np.ndarray
    tree: np.ndarray
    dist: np.ndarray
    pos: np.ndarray
    frame: np.ndarray
    active: np.ndarray
    live: np.ndarray
    efc: np.ndarray

    def __init__(self, model, data, cols, nrec, rf):
        """cols: the row arrays (recorded rows first, then the live ones); nrec: number of recorded rows; rf: their forces."""
        self._m, self._dref, self._buf = model, weakref.ref(data), np.zeros(6)  # weak: the record keeps its last table
        for k, v in cols.items():
            setattr(self, k, v)
        self.n = len(self.dist)
        self._nrec = nrec
        self._rf = rf

    def force(self, i):
        i = int(i)
        if i >= self._nrec:
            mujoco.mj_contactForce(self._m, self._dref(), i - self._nrec, self._buf)
            return self._buf.copy()
        return self._rf[i].copy()

    def normal(self, i):
        return float(self.force(i)[0])

    def rows_between(self, a, b):
        """Rows with one side's body in mask a and the other's in mask b (boolean arrays over bodies)."""
        # A large sleeping prefix often survives many observations. Only membership
        # can be reused: forces, activation, frames and live rows are always current.
        memo = getattr(self, "_selection", None)
        n = self._nrec
        if (
            memo is not None
            and 1024 <= n <= 65536
            and n * 2 >= self.n
            and type(a) is type(b) is np.ndarray
            and a.dtype == b.dtype == bool
            and a.ndim == 1
            and a.shape == b.shape
            and a.size <= 16384
        ):
            prefix = self.body[:n]
            # Contact buffers and caller masks can change in place, even at one time.
            stamp = (prefix.shape, prefix.dtype, prefix.tobytes())
            if stamp != memo[0]:
                memo[0], memo[1] = stamp, {}
            cache = memo[1]
            key = a.tobytes(), b.tobytes()
            rows = cache.get(key)
            if rows is None:
                rows = self._between(self.body, a, b)
                if len(cache) >= 16:
                    cache.clear()
                cache[key] = rows[: rows.searchsorted(n)].copy()
                return rows
            if n == self.n:
                return rows.copy()
            live = self._between(self.body[n:], a, b)
            return np.concatenate((rows, live + n)) if live.size else rows.copy()
        return self._between(self.body, a, b)

    @staticmethod
    def _between(body, a, b):
        b0, b1 = body[:, 0], body[:, 1]
        ok = (b0 >= 0) & (b1 >= 0)
        b0, b1 = np.where(ok, b0, 0), np.where(ok, b1, 0)
        return np.flatnonzero(ok & ((a[b0] & b[b1]) | (b[b0] & a[b1])))

    def normal_between(self, a, b, active_only=True):
        """Sum of the normal forces between body masks a and b."""
        f = 0.0
        for i in self.rows_between(a, b):
            if not active_only or self.active[i]:
                f += self.normal(i)
        return float(f)


def _live(model, data):
    n = int(data.ncon)
    c = data.contact
    geom = np.array(c.geom[:n], dtype=int).reshape(n, 2)
    flex = np.array(c.flex[:n], dtype=int).reshape(n, 2)
    vert = np.array(c.vert[:n], dtype=int).reshape(n, 2)
    elem = np.array(c.elem[:n], dtype=int).reshape(n, 2)
    body = _bodies(model, geom, flex, vert, elem)
    tree = np.where(body >= 0, model.body_treeid[np.maximum(body, 0)], -1)
    return dict(
        n=n,
        geom=geom,
        flex=flex,
        vert=vert,
        elem=elem,
        body=body,
        tree=tree,
        dist=np.array(c.dist[:n], dtype=float),
        pos=np.array(c.pos[:n], dtype=float).reshape(n, 3),
        frame=np.array(c.frame[:n], dtype=float).reshape(n, 9),
        active=np.array(c.efc_address[:n]) >= 0,
        efc=np.array(c.efc_address[:n], dtype=int),
    )


def _bodies(model, geom, flex, vert, elem):
    """The body of each side: a geom's body; a flex vertex's body; for a flex element (vert -1, elem >= 0: how MuJoCo 4.1 reports the
    contacts of a 2-D or 3-D flex) the body of its first vertex. The vertices of one flex fall asleep and wake together (measured on a
    cloth with edge constraints and with elasticity: never one vertex tree awake while another sleeps), so the element's tree stands
    for all of them."""
    body = np.where(geom >= 0, model.geom_bodyid[np.maximum(geom, 0)], -1)
    fl = (geom < 0) & (flex >= 0) & ((vert >= 0) | (elem >= 0))
    if fl.any():
        f, v, e = flex[fl], vert[fl], elem[fl]
        first = model.flex_elem[
            model.flex_elemdataadr[f] + np.maximum(e, 0) * (model.flex_dim[f] + 1)
        ]  # local vertex id
        body[fl] = model.flex_vertbodyid[model.flex_vertadr[f] + np.where(v >= 0, v, first)]
    return body


class Contacts:
    """The contact record of one MjData (Contacts.of(model, data)); see the module docstring. The registry and the record hold the
    MjData only weakly, so a record goes away with its MjData."""

    _all = {}

    @classmethod
    def of(cls, model, data):
        key = id(data)
        hit = cls._all.get(key)
        if hit is not None and hit[0]() is data and hit[1].m is model:
            return hit[1]
        inst = cls(model, data)
        cls._all[key] = (weakref.ref(data, lambda _r, k=key: cls._all.pop(k, None)), inst)
        return inst

    # World.step holds the queries of its behaviour loop (hold): between two writes nothing there changes the state _sync looks at
    # (behaviour steps only read their inputs and return outputs), so after one sync the next queries skip it until a writer runs (release).
    CHECK_HELD = False  # tests: run the full check at every held query and fail if it would have acted
    _scope = _held = False

    def __init__(self, model, data):
        self.m, self._dref = model, weakref.ref(data)
        self.reset()

    @property
    def d(self):
        return self._dref()

    def reset(self):
        """Forget every record (a restored state: backend.restore wakes every tree)."""
        nt = int(self.m.ntree)
        self._prev = None  # tree_awake after the last update
        self._t = None  # data.time of the last update
        self._has = np.zeros(nt, bool)  # tree has a record
        self._digest_ver = None
        self._digest_prefix = None
        self._rows = None  # recorded rows (dict of arrays) or None
        self._ver = getattr(self, "_ver", 0) + 1  # bumped whenever _rows changes (the table buffers below follow it)
        self._tbuf, self._tver = None, None  # table assembly buffer: recorded part copied once per record version
        self._mver, self._mcand, self._maybe = None, None, None
        m = self.m
        qtree = np.full(m.nq, -1)
        for j in range(m.njnt):
            a = int(m.jnt_qposadr[j])
            n = {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}.get(int(m.jnt_type[j]), 1)
            qtree[a : a + n] = int(m.body_treeid[m.jnt_bodyid[j]])
        self._qtree = qtree  # qpos index -> tree
        self._qref = np.zeros(m.nq)  # qpos of each recorded tree at its record (where _qrec)
        self._qrec = np.zeros(m.nq, bool)
        self._selection = [None, {}]  # exact prefix and mask membership, never forces
        self._weld_rows = [None, {}]  # equality layout and row indexes, never forces
        self._eq = {}  # weld id -> recorded 3-force on body2
        self._just = None  # trees recorded at the last update (data.contact still holds their rows)
        self._fp = None  # _live_fp() at the last update
        self._cache = None

    # ------------------------------------------------------------------ bookkeeping, once per physics step
    def update(self):
        """Called after every mj_step (World.step does it; a query catches up by itself when the time moved, also after several
        steps without an update)."""
        m, d = self.m, self.d
        # A second update at the same time (the resident's force record asked for the table first, then World.step updates) changes
        # nothing when no tree fell asleep or woke and data.contact is the same: the table made after the first is then kept, as it is
        # exactly what would be made again (see _same_table).
        t = float(d.time)
        if (
            self._t is not None and t < self._t
        ):  # time went back (mj_resetData, a state set back): the records are of a later state
            self.reset()
        # More than one step since the last update (steps taken without it, e.g. speed.step(m, d, n)): a tree that fell asleep in an
        # earlier step of the gap has no contacts in data.contact any more, so it is not recorded from them; _seed records it from a
        # forward pass with sleep off instead.
        gap = self._t is not None and t - self._t > 1.5 * m.opt.timestep
        # A reader may publish the transition before World.step does. The last
        # live rows can coexist with their new records for this entire time,
        # not merely until the next call to update(). Still process state writes.
        just = self._just if self._t == t else None
        held = self._cache if (self._t == t and self._just is None) else None
        fingerprint = self._live_fp()
        if fingerprint != self._fp:
            held = None
        self._t = t
        self._fp = fingerprint
        self._cache = None
        if not sleep_on(m):
            if self._rows is not None or self._has.any():
                self.reset()
                self._t = float(d.time)
            return
        # A new time invalidates the live rows, but does not by itself
        # require rebuilding the sleep records. Check both transitions and
        # pose edits, including teleports at the same time as a previous read.
        if self._prev is not None:
            match = getattr(acceleration.current(), "sleep_records_match", None)
            if (
                match is not None
                and match(d.tree_awake, self._prev.view(np.uint8), self._has.view(np.uint8))
                and not self._moved()
            ):
                self._just = just
                if held is not None and self._same_table(held, self._prev):
                    self._cache = held
                return
        cur = np.array(d.tree_awake, dtype=bool)
        prev = self._prev
        self._prev = cur
        if prev is None:
            prev = cur
        slept = np.flatnonzero(prev & ~cur)
        if gap:
            slept = slept[:0]
        self._just = just
        if slept.size:
            self._just = slept if just is None else np.union1d(just, slept)
            self._record(slept, _live(m, d), d)
        done = np.flatnonzero(cur & prev & self._has)  # awake for a whole step: data.contact has them
        if done.size:
            self._drop(done)
        self._seed()
        if held is not None and self._just is None and self._same_table(held, cur):
            self._cache = held

    def _same_table(self, T, awake):
        """Whether table() would now make a table equal to T: the same record version, trees awake and live contacts."""
        key = getattr(T, "_key", None)
        if key is None or key[0] != self._ver or not np.array_equal(key[1], awake):
            return False
        d = self.d
        n = int(d.ncon)
        # Live rows are the contiguous suffix after the recorded sleeping rows.
        live = slice(T._nrec, None)
        if T.n - T._nrec != n:
            return False
        if not n:
            return True
        c = d.contact
        compare = getattr(acceleration.current(), "same_contacts", None)
        if compare is not None and T.geom.dtype == np.dtype("long") and c.geom.dtype == np.int32:
            return compare(T, c)
        return (
            np.array_equal(T.geom[live], np.asarray(c.geom[:n]).reshape(n, 2))
            and np.array_equal(T.dist[live], c.dist[:n])
            and np.array_equal(T.pos[live], np.asarray(c.pos[:n]).reshape(n, 3))
            and np.array_equal(T.frame[live], np.asarray(c.frame[:n]).reshape(n, 9))
            and np.array_equal(T.efc[live], c.efc_address[:n])
            and np.array_equal(T.flex[live], np.asarray(c.flex[:n]).reshape(n, 2))
            and np.array_equal(T.vert[live], np.asarray(c.vert[:n]).reshape(n, 2))
            and np.array_equal(T.elem[live], np.asarray(c.elem[:n]).reshape(n, 2))
        )

    def _record(self, trees, live, src):
        m = self.m
        trees = np.asarray(trees)
        # One mask for the whole transition. Reserve the final slot for
        # coordinates with no tree (_qtree == -1).
        tset = np.zeros(m.ntree + 1, bool)
        tset[trees] = True
        t = live["tree"]
        sel = np.zeros(0, int)
        if t.size:
            sel = np.flatnonzero(
                ((t[:, 0] >= 0) & tset[np.maximum(t[:, 0], 0)]) | ((t[:, 1] >= 0) & tset[np.maximum(t[:, 1], 0)])
            )
        if self._rows is not None and len(
            self._rows["dist"]
        ):  # a row already recorded for a partner tree: keep one copy
            self._drop_rows_of(trees)
        f = np.zeros((len(sel), 6))
        native = acceleration.current()
        if len(sel) >= 64 and native is not None and not mujoco.mj_isPyramidal(m):
            c = src.contact
            native.elliptic_forces(sel, c.efc_address, c.dim, c.adhesion, src.efc_force, f)
        else:
            for k, i in enumerate(sel):
                mujoco.mj_contactForce(m, src, int(i), f[k])
        new = {k: live[k][sel] for k in _FIELDS if k != "force"}
        new["force"] = f
        self._rows = new if self._rows is None else {k: np.concatenate([self._rows[k], new[k]]) for k in _FIELDS}
        self._ver += 1
        self._has[trees] = True
        q = tset[self._qtree]
        self._qref[q] = src.qpos[q]
        self._qrec[q] = True
        for e in range(m.neq):
            if int(m.eq_type[e]) == _WELD and (
                tset[max(int(m.body_treeid[m.eq_obj1id[e]]), 0)]
                and m.body_treeid[m.eq_obj1id[e]] >= 0
                or tset[max(int(m.body_treeid[m.eq_obj2id[e]]), 0)]
                and m.body_treeid[m.eq_obj2id[e]] >= 0
            ):
                self._eq[e] = _weld_live(m, src, e)
        self._cache = None

    def _drop_rows_of(self, trees):
        if self._rows is None:
            return
        t = self._rows["tree"]
        tset = np.zeros(self.m.ntree, bool)
        tset[np.asarray(trees)] = True
        hit = ((t[:, 0] >= 0) & tset[np.maximum(t[:, 0], 0)]) | ((t[:, 1] >= 0) & tset[np.maximum(t[:, 1], 0)])
        if hit.any():
            self._rows = {k: v[~hit] for k, v in self._rows.items()}
            self._ver += 1

    def _drop(self, trees):
        m = self.m
        self._drop_rows_of(trees)
        trees = np.asarray(trees)
        self._has[trees] = False
        self._qrec &= self._has[self._qtree]
        ts = set(trees.tolist())
        for e in list(self._eq):
            if int(m.body_treeid[m.eq_obj1id[e]]) in ts or int(m.body_treeid[m.eq_obj2id[e]]) in ts:
                self._eq.pop(e)
        self._cache = None

    def _moved(self):
        """Find recorded trees whose joint positions changed without waking them."""
        if self._rows is None:
            return []
        native = acceleration.current()
        if native is not None and not native.recorded_change(self.d.qpos, self._qref, self._qrec.view(np.uint8)):
            return []
        bad = (self.d.qpos != self._qref) & self._qrec
        return np.unique(self._qtree[bad]).tolist() if bad.any() else []

    def _seed(self):
        """Records for sleeping trees that have none (or a stale one), from one forward pass with sleep off on a scratch MjData."""
        m, d = self.m, self.d
        asleep = ~np.array(d.tree_awake, dtype=bool)
        moved = self._moved()
        if moved:
            self._drop(moved)
        need = np.flatnonzero(asleep & ~self._has)
        if not need.size:
            return
        scratch = getattr(self, "_scratch", None)
        if scratch is None:
            scratch = self._scratch = mujoco.MjData(m)
        mujoco.mj_copyData(scratch, m, d)
        # The model's option flags are switched for this one pass. That assumes one thread uses a model at a time: each episode has
        # its own model, MuJoCo's own thread pool works inside mj_step, and the depth-picture threads (robots/tool_layer.py) only cast
        # rays and are joined before the world steps again. A path that shared a model across threads would need a lock here (and at
        # the same switches in physics/step.py and behaviors/core.py).
        flags = m.opt.enableflags
        m.opt.enableflags = flags & ~_SLEEP
        try:
            mujoco.mj_forward(m, scratch)
        finally:
            m.opt.enableflags = flags
        self._record(need, _live(m, scratch), scratch)

    def _live_fp(self):
        """What data.contact holds, cheaply: the number of contacts, their positions, distances and geom pairs. A forward pass after a state
        write at the same time (a teleport, mj_resetData, setting up at t = 0) changes it; the time alone does not tell."""
        d = self.d
        n = int(d.ncon)
        if not n:
            return (0,)
        c = d.contact
        stamp = getattr(acceleration.current(), "contact_stamp", None)
        if stamp is not None and len(c.dist) == n:
            return n, stamp(c.dist, c.geom, c.pos)
        return (n, c.dist[:n].tobytes(), c.geom[:n].tobytes(), c.pos[:n].tobytes())

    # ------------------------------------------------------------------ queries
    def _stale(self):
        if self._t != float(self.d.time):
            return True
        if self._cache is None:
            return self._fp != self._live_fp()
        # A same-time forward can change constraint addresses and normals
        # without moving a contact. Compare every column we actually serve.
        return not self._same_table(self._cache, self.d.tree_awake)

    def _sync(self):
        if self._held:
            if self.CHECK_HELD:
                self._check_held()
            return
        if self._stale():
            self.update()
        elif sleep_on(self.m) and self._prev is not None:
            native = acceleration.current()
            awake = self.d.tree_awake
            missing = (
                native.missing_records(awake, self._has.view(np.uint8))
                if native is not None
                else (~np.array(awake, dtype=bool) & ~self._has).any()
            )
            if missing or self._moved():
                self._cache = None
                self._seed()
        self._held = self._scope

    def _check_held(self):
        stale = self._stale()
        if not stale and sleep_on(self.m) and self._prev is not None:
            stale = bool(self._moved()) or bool((~np.array(self.d.tree_awake, dtype=bool) & ~self._has).any())
        if stale:
            raise AssertionError(
                "contacts: a held query skipped a sync that had work to do (something changed the state inside the "
                "behaviour loop without a writer)"
            )

    def table(self):
        self._sync()
        if self._cache is not None:
            return self._cache
        T = self._table()
        T._selection = self._selection
        T._key = (self._ver, np.array(self.d.tree_awake, dtype=bool))
        return T

    def _table(self):
        m, d = self.m, self.d
        live = _live(m, d)
        rec = self._rows
        if rec is None or not len(rec["dist"]):
            cols = {k: live[k] for k in _FIELDS if k != "force"}
            cols["live"], cols["efc"] = np.arange(live["n"]), live["efc"]
            self._cache = Table(m, d, cols, 0, np.zeros((0, 6)))
            return self._cache
        if live["n"]:
            # rows that can also be live: trees awake now (the step they wake) and trees recorded at this very step (the step they fall
            # asleep, whose contacts data.contact still holds). Keep only the pairs data.contact does not have.
            cand = np.array(d.tree_awake, dtype=bool)
            if self._just is not None:
                cand[self._just] = True
            if self._mver != self._ver or not np.array_equal(cand, self._mcand):
                t = rec["tree"]
                self._maybe = ((t[:, 0] >= 0) & cand[np.maximum(t[:, 0], 0)]) | (
                    (t[:, 1] >= 0) & cand[np.maximum(t[:, 1], 0)]
                )
                self._mcand, self._mver = cand, self._ver
            maybe = self._maybe
            if maybe.any():
                dup = np.zeros(len(maybe), bool)
                dup[maybe] = np.isin(_keys(m, rec, maybe), _keys(m, live, slice(None)))
                if dup.any():
                    keep = {k: v[~dup] for k, v in rec.items()}
                    nr = len(keep["dist"])
                    cols = {k: np.concatenate([keep[k], live[k]]) for k in _FIELDS if k != "force"}
                    cols["live"] = np.concatenate([np.full(nr, -1), np.arange(live["n"])])
                    cols["efc"] = np.concatenate([np.full(nr, -1), live["efc"]])
                    self._cache = Table(m, d, cols, nr, keep["force"])
                    return self._cache
        nr, n = len(rec["dist"]), live["n"]
        buf = self._tbuf
        if buf is None or self._tver != self._ver or len(buf["dist"]) < nr + n:
            cap = nr + max(2 * n, 64)
            buf = {}
            for k in _FIELDS:
                if k == "force":
                    continue
                a0 = rec[k]
                buf[k] = np.empty((cap,) + a0.shape[1:], a0.dtype)
                buf[k][:nr] = a0
            buf["live"] = np.full(cap, -1)
            buf["efc"] = np.full(cap, -1)
            self._tbuf, self._tver = buf, self._ver
        cols = {}
        for k in _FIELDS:
            if k == "force":
                continue
            buf[k][nr : nr + n] = live[k]
            cols[k] = buf[k][: nr + n]
        buf["live"][nr : nr + n] = np.arange(n)
        buf["efc"][nr : nr + n] = live["efc"]
        cols["live"], cols["efc"] = buf["live"][: nr + n], buf["efc"][: nr + n]
        self._cache = Table(m, d, cols, nr, rec["force"])
        return self._cache

    def weld_force(self, e):
        """Force of weld e on its body2 (N, world frame), live or as recorded when its tree fell asleep; zeros if inactive."""
        self._sync()
        m, d = self.m, self.d
        if not d.eq_active[e]:
            return (0.0, 0.0, 0.0)
        live = _weld_live(m, d, e, self._weld_rows)
        if live is None and e in self._eq and self._eq[e] is not None:
            return self._eq[e]
        return live or (0.0, 0.0, 0.0)

    def capture_state(self):
        """Keep sleeping contacts and their forces, excluding derived table buffers."""
        return {
            k: copy.deepcopy(getattr(self, k))
            for k in ("_prev", "_t", "_has", "_rows", "_eq", "_just", "_qref", "_qrec")
        }

    def restore_state(self, state):
        self.reset()
        for key, value in state.items():
            if key != "_pose":  # Older snapshots copied body poses in addition to joint positions.
                # A wake mutates the saved-force and pose records in place.
                # A replay branch must own them independently of its checkpoint.
                setattr(self, key, copy.deepcopy(value))
        self._fp = self._live_fp()

    def digest(self):
        """A hash of the records (part of the simulation state when sleep is on)."""
        self._sync()
        # The recorded columns are replaced together on sleep/wake. Cache only their
        # invariant prefix, never a live measurement, a force buffer or the final digest.
        if self._digest_ver != self._ver:
            prefix = hashlib.sha256()
            if self._rows is not None:
                for k in _FIELDS[:-1]:
                    prefix.update(np.ascontiguousarray(self._rows[k]))
            self._digest_prefix, self._digest_ver = prefix, self._ver
        h = self._digest_prefix.copy()
        if self._rows is not None:
            h.update(np.ascontiguousarray(self._rows["force"]))
        for e in sorted(self._eq):
            h.update(np.asarray(self._eq[e] or (), float).tobytes())
        h.update(self._has.tobytes())
        return h.hexdigest()[:16]


def _keys(m, r, sel):
    """One integer per row for its (side 0, side 1) pair: a geom id; for a flex vertex side ngeom + the vertex's global index; for a
    flex element side ngeom + nflexvert + the element's global index."""
    g, f, v, e = r["geom"][sel], r["flex"][sel], r["vert"][sel], r["elem"][sel]
    if m.nflex:
        f0 = np.maximum(f, 0)
        fs = np.where(
            v >= 0, m.ngeom + m.flex_vertadr[f0] + v, m.ngeom + m.nflexvert + m.flex_elemadr[f0] + np.maximum(e, 0)
        )
    else:
        fs = np.zeros_like(g)
    side = np.where(g >= 0, g, fs).astype(np.int64)
    n = np.int64(m.ngeom + m.nflexvert + m.nflexelem + 1)
    return side[:, 0] * n + side[:, 1]


def _weld_live(m, d, e, cache=None):
    if not d.eq_active[e] or d.ne == 0:
        return None
    ids, types = d.efc_id[: d.ne], d.efc_type[: d.ne]
    # Only the integer IDs returned by mj_name2id use the row cache. Keep NumPy
    # indexing semantics for other inputs, and read scratch data directly.
    rows = None
    if cache is not None and type(e) is int:
        key = ids.tobytes(), types.tobytes()
        rows = cache[1]
        if cache[0] != key:
            cache[0] = key
            rows.clear()
    if rows is not None and e in rows:
        r = rows[e]
    else:
        match = np.flatnonzero((ids == e) & (types == _EQ))
        r = int(match[0]) if len(match) >= 3 else None
        if rows is not None:
            rows[e] = r
    if r is None:
        return None
    f = d.efc_force
    return (-f.item(r), -f.item(r + 1), -f.item(r + 2))  # efc_force acts on body1; negate it for the force on body2


def table(model, data):
    """Every current contact, live and recorded (see Table)."""
    return Contacts.of(model, data).table()


def weld_force(model, data, e):
    return Contacts.of(model, data).weld_force(e)


def update(model, data):
    """The per-step bookkeeping (World.step calls it after every mj_step). Returns the Contacts."""
    c = Contacts.of(model, data)
    c.update()
    return c
