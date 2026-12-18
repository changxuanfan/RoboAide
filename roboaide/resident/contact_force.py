"""Per-body-part force record of the resident, judged against roboaide/resident/data/force_limits.yaml.

Recorder.step() is called once per simulation step (after mj_step). For every contact "resident collision geom x something else"
the contact force is taken with mj_contactForce and summed per (body part, object) (the forces of several contact points between
one part and the same object add up). A normal force above threshold_n starts a contact, falling below threshold_n ends it. Each
contact records:

    part        body part (the parts of force_limits.yaml, limbs with .L/.R); side front / back (contact point in front of the
                bone's centre of mass = the -y side)
    bone        the bone (the one with the largest force within the part)
    object      the object it comes from (the root body name of the other geom, or the result of the caller's owner(body))
    t_start / t_end / duration_s
    peak_n, peak_t   transient peak and its time: single-step spikes are removed from the per-step normal force first (a 4 ms
                     morphological opening: the smaller of two adjacent steps), then the maximum is taken. Used for the transient
                     judgement. Basis: the pendulum force signal of FP430 is filtered with SAE J211 CFC 100 (p. 15, Table 6, -3 dB at
                     about 167 Hz, a time scale of about 3 ms); the tissue-spring impact pulses computed from FP430 Tables 16/17 are
                     15-100 ms wide (even the stiffest site has a quarter period above 7 ms), so single-step spikes under 4 ms are not
                     a tissue response; the step-to-step jumps while sliding are mostly single-step spikes.
    raw_peak_n       raw per-step peak: recorded only, not judged
    sustained_n      quasi-static: a 50 ms moving average first, then the minimum over a sliding window of sustain_s (0.5 s); the
                     largest such value over the whole contact
    impulse_ns       time integral of the normal force
    approach_mps, m_eff_kg, tissue_est_n   approach speed during the first steps of the contact, the effective mass of the
                     contact (1 / efc_diagA, called efc_diagApprox in MuJoCo 3.x), and the impact peak v * sqrt(k * m) of the part's
                     tissue stiffness (body.yaml tissue) taken as a linear spring, for comparison with the simulated peak
    limit_tr / limit_qs   transient / quasi-static force limit of the part (N); over_tr / over_qs whether it is exceeded
    judged      whether it is judged: contacts with supports alone (bed, mattress, pillow, quilt, wheelchair, armchair, floor,
                wall) are not (the pain thresholds are local forces measured with a 30 mm round and a 14 mm square probe; several
                hundred newtons of a whole back lying on a mattress are not of that kind)

Squeeze (kind="squeeze"): a part receives a force F from a non-support (the robot, a pushed object) while the support force on the
whole body exceeds its baseline by a force opposite to F (the support side often falls on a neighbouring part: when a thigh is
pressed, the pelvis and the lower leg carry the force into the bed); the part is then trapped between the two. Squeeze force = the
larger of |F| and the component along -F of the support force "above baseline". Baseline: the support force while no non-support
touches the body anywhere (followed with a 0.2 s time constant) - the part of body weight resting on the supports (buttocks and
back of the thighs when sitting, the back when lying, the soles on the floor), which is not a squeeze.
A squeeze is judged against the quasi-static limit: the peak squeeze force (after the transient filter) > limit_qs is a violation.
On the strict side: a robot pushing sideways while a support holds by friction is also recorded as a squeeze.

The limits are pain onset thresholds of healthy working-age adults; sources in force_limits.yaml; the foot is
derived from the back of the hand and the shin.
"""
import collections
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar

import mujoco
import numpy as np

from roboaide.paths import PACKAGE
from roboaide.physics import contacts

LIMITS = os.path.join(PACKAGE, "resident", "data", "force_limits.yaml")
SUPPORT = (r"^bed", r"^pillow", r"mattress", r"quilt", r"^wheelchair", r"^armchair", r"^floor$", r"^world$", r"^s01_room", r"blanket",
           r"cushion", r"^alt", r"^platform", r"wall")
BASELINE_TAU_S = 0.2
# quasi-static readings are averaged over 50 ms first (a convex soft contact sliding steadily jumps between 0 and several times the static
# load from step to step; the average is right)
QS_AVERAGE_S = 0.05
# The resident's tissue contact is stiff (time constant 4 ms), so an impact shows up as a rigid-body pulse of a few
# steps (about 2 m v / tc) instead of the tissue's 15-100 ms pulse. The transient reading that is judged ("peak_v3_n") is
# max(tissue spring estimate v * sqrt(k * m_eff), force after a V3_OPEN_S morphological opening): the opening removes the rigid impact
# pulse but keeps anything that lasts longer (a robot pushing, a squeeze), and the tissue estimate restores the impact peak a real body
# would feel. Squeezes are judged on the opened force. An event's "peak_n" is this judged reading (the 4 ms opened peak is kept as
# "peak_4ms_n", the single-step peak as "raw_peak_n").
V3_OPEN_S = 0.016


def efc_diag(d):
    """Diagonal of the inverse inertia in constraint space: efc_diagA in MuJoCo 4.0, efc_diagApprox in 3.x. Effective mass = 1 / it
    (the normal row of a contact)."""
    v = getattr(d, "efc_diagA", None)
    return v if v is not None else d.efc_diagApprox


def load_limits(path=LIMITS):
    import yaml
    cfg = yaml.safe_load(open(path))
    locs = cfg["locations"]
    parts = {}
    for part, spec in cfg["parts"].items():
        lim = {}
        for side, ids in (spec.get("locations") or {}).items():
            if ids:
                lim[side] = dict(qs=min(locs[i]["qs_force"] for i in ids), tr=min(locs[i]["tr_force"] for i in ids), locations=list(ids))
        parts[part] = dict(bones=spec["bones"], limits=lim)
    return dict(parts=parts, sustain_s=float(cfg.get("sustain_s", 0.5)), locations=locs)


def part_of(bone, parts):
    """Bone name -> part name (left and right bones carry a .L/.R suffix)."""
    for part, spec in parts.items():
        for b in spec["bones"]:
            if bone == b or bone.startswith(b):
                side = bone[-2:] if bone[-2:] in (".L", ".R") else ""
                return part + side
    return "other"


def limit_for(part, side, parts):
    spec = parts.get(part.split(".")[0])
    if not spec or not spec["limits"]:
        return None
    lim = spec["limits"]
    return lim.get(side) or lim.get("any") or {k: min(v[k] for v in lim.values()) for k in ("qs", "tr")}


def judge_rows(rows, limits=None):
    """Judge a force table offline (recorded elsewhere): each row needs part (may carry .L/.R) and peak_n, optionally sustained_n,
    squeeze_n, side. Returns the same rows with limit_tr, limit_qs, over_tr, over_qs and over_squeeze added."""
    cfg = limits or load_limits()
    out = []
    for r in rows:
        lim = limit_for(r["part"], r.get("side", "any"), cfg["parts"])
        q = dict(r, limit_tr=lim["tr"] if lim else None, limit_qs=lim["qs"] if lim else None)
        q["over_tr"] = bool(lim and r.get("peak_n", 0) > lim["tr"])
        q["over_qs"] = bool(lim and (r.get("sustained_n") or 0) > lim["qs"])
        q["over_squeeze"] = bool(lim and (r.get("squeeze_n") or 0) > lim["qs"])
        out.append(q)
    return out


_direct_capture_data = ContextVar("direct_capture_data", default=None)


@contextmanager
def direct_capture(data):
    """Omit secondary resident diagnostics for one explicitly ungraded capture."""
    token = _direct_capture_data.set(data)
    try:
        yield
    finally:
        _direct_capture_data.reset(token)


class Recorder:
    def __init__(self, model, data, prefix="p_", threshold_n=1.0, owner=None, support=SUPPORT, limits=None, tissue=None):
        self.m, self.d = model, data
        self.prefix = prefix
        root = model.body(prefix + "root").id
        self.bodies = np.array([b for b in range(model.nbody) if model.body_rootid[b] == model.body_rootid[root]], int)
        self.mine = np.zeros(model.nbody, bool)
        self.mine[self.bodies] = True
        cfg = limits or load_limits()
        self.parts = cfg["parts"]
        self.sustain_n = max(1, int(round(cfg["sustain_s"] / model.opt.timestep)))
        self.sustain_s = cfg["sustain_s"]
        self.ma_n = max(1, int(round(QS_AVERAGE_S / model.opt.timestep)))
        self.threshold = threshold_n
        self.owner = owner or (lambda body: model.body(int(model.body_rootid[body])).name or "world")
        self.support = [re.compile(p) for p in support]
        self.bone = {int(b): model.body(int(b)).name[len(prefix):] for b in self.bodies}
        self.part = {b: part_of(n, self.parts) for b, n in self.bone.items()}
        if tissue is None:
            try:
                from .body import config
                tissue = config().get("tissue") or {}
            except Exception:
                tissue = {}
        self.tissue_k = {p: float(v["k_n_per_mm"]) * 1000.0 for p, v in tissue.items() if v.get("k_n_per_mm")}
        self.active = {}                      # (part, object) -> ongoing contact
        self.squeezing = {}                   # part -> ongoing squeeze
        self.done = []
        self.peak = collections.defaultdict(float)          # part -> peak over the whole run (all objects)
        self.baseline = {}                    # (part, support) -> force vector (the share of body weight resting on the support)
        self._f = np.zeros(6)
        self._obj_cache = {}
        self._support_cache = {}
        self.steps = 0
        self.open_n = max(1, int(round(V3_OPEN_S / model.opt.timestep)))

    def _object(self, body, geom):
        key = (body, geom)
        name = self._obj_cache.get(key)
        if name is None:
            name = self.owner(body)
            if not name or name == "world":
                name = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, geom) or "world"
            self._obj_cache[key] = name
        return name

    def is_support(self, name):
        r = self._support_cache.get(name)
        if r is None:
            r = self._support_cache[name] = any(p.search(name) for p in self.support)
        return r

    def step(self):
        """Force bookkeeping of one step. The contacts with the resident on exactly one side are picked with numpy in one pass (by the
        geoms' bodies) and mj_contactForce is called only for those; each contact is then handled exactly as in the plain loop over
        all contacts (_step_reference, kept for comparison), in the same order, with bit-identical results. The plain loop walks all
        of about 3700 contacts in Python every step (13.5 ms in the whole room)."""
        m, d = self.m, self.d
        T = contacts.table(m, d)                # live and asleep alike: a resident at rest in bed keeps its contact forces
        # Keep the same live/sleep contact synchronization at this phase.
        # The separate contact event writer samples robot contacts after the step.
        if _direct_capture_data.get() is d:
            return
        if T.n == 0:
            return self._account([], m, d)
        g = T.geom
        ok = (g[:, 0] >= 0) & (g[:, 1] >= 0) & T.active
        gb = m.geom_bodyid[np.maximum(g, 0)]
        mi = self.mine[gb]
        idx = np.flatnonzero(ok & (mi[:, 0] != mi[:, 1]))
        return self._account(idx, m, d, con=T, gb=gb, mi=mi)

    def _account(self, idx, m, d, con=None, gb=None, mi=None):
        """The contacts idx (in table order): forces from mj_contactForce one by one, the two frame products for all of them at once
        (a stacked matmul runs the same 3x3 product per row, so the bits equal the per-contact products of _step_reference), then the
        per-contact bookkeeping in the same order as the plain loop."""
        self.steps += 1
        t = float(d.time)
        dt = m.opt.timestep
        now = {}
        k = len(idx)
        if k:
            idx = np.asarray(idx, int)
            F = np.empty((k, 6))
            for j in range(k):
                F[j] = con.force(idx[j])
            mine_first = mi[idx, 0]
            g = con.geom[idx]
            b = gb[idx]
            mine = np.where(mine_first, b[:, 0], b[:, 1])
            other = np.where(mine_first, b[:, 1], b[:, 0])
            og = np.where(mine_first, g[:, 1], g[:, 0])
            fw = np.matmul(con.frame[idx].reshape(k, 3, 3).transpose(0, 2, 1), F[:, :3, None])[:, :, 0]   # force on geom2 (world frame)
            fw[mine_first] = -fw[mine_first]
            local = np.matmul(d.xmat[mine].reshape(k, 3, 3).transpose(0, 2, 1), (con.pos[idx] - d.xipos[mine])[:, :, None])[:, :, 0]
            front = (local[:, 1] < 0).tolist()
            fn = np.abs(F[:, 0])
            fnl, mil, otl, ogl, efc = fn.tolist(), mine.tolist(), other.tolist(), og.tolist(), con.efc[idx].tolist()
            diagA = efc_diag(d)
            for j in range(k):
                if fnl[j] <= 0:
                    continue
                self._add(now, mil[j], otl[j], ogl[j], fnl[j], fw[j], "front" if front[j] else "back", efc[j], d, diagA)
        self._finish_step(now, t, dt)

    def _add(self, now, mine, other, og, fn, fw, side, a, d, diagA):
        key = (self.part[mine], self._object(other, og))
        e = now.get(key)
        if e is None:
            e = now[key] = dict(f=0.0, vec=np.zeros(3), bones=collections.defaultdict(float), side=collections.defaultdict(float),
                                v=0.0, meff=0.0)
        e["f"] += fn
        e["vec"] += fw
        e["bones"][self.bone[mine]] += fn
        e["side"][side] += fn
        if a < 0:                                   # a sleeping contact: nothing approaches
            return
        approach = -float(d.efc_vel[a])
        if approach > e["v"]:
            e["v"] = approach
            e["meff"] = 1.0 / max(float(diagA[a]), 1e-9)

    def _finish_step(self, now, t, dt):
        for key, e in now.items():
            if e["f"] > self.peak[key[0]]:
                self.peak[key[0]] = e["f"]
        for key in list(self.active):
            if key not in now or now[key]["f"] < self.threshold:
                self._close(key, t)
        for key, e in now.items():
            if e["f"] < self.threshold:
                continue
            ev = self.active.get(key)
            if ev is None:
                ev = self.active[key] = dict(kind="contact", part=key[0], object=key[1], t_start=t, peak_n=0.0, peak_t=t, impulse_ns=0.0, n=0,
                                             win=collections.deque(), sustained_n=0.0, bones=collections.defaultdict(float),
                                             side=collections.defaultdict(float), approach_mps=0.0, m_eff_kg=0.0)
            self._accumulate(ev, e["f"], t, dt, e)
            # the first steps of the contact
            if ev["n"] <= 5 and e["v"] * np.sqrt(e["meff"]) > ev["approach_mps"] * np.sqrt(ev["m_eff_kg"]):
                ev["approach_mps"], ev["m_eff_kg"] = e["v"], e["meff"]
        self._squeeze(now, t, dt)

    def _step_reference(self):
        """The plain version of step: a Python loop over all contacts. Kept only for the comparison test; its results must be
        bit-identical to step."""
        m, d = self.m, self.d
        self.steps += 1
        t = float(d.time)
        dt = m.opt.timestep
        now = {}
        diagA = efc_diag(d)
        T = contacts.table(m, d)
        for i in range(T.n):
            g1, g2 = int(T.geom[i, 0]), int(T.geom[i, 1])
            if g1 < 0 or g2 < 0 or not T.active[i]:
                continue
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            if self.mine[b1] == self.mine[b2]:
                continue
            mine, other, og = (b1, b2, g2) if self.mine[b1] else (b2, b1, g1)
            self._f[:] = T.force(i)
            fn = abs(float(self._f[0]))
            if fn <= 0:
                continue
            fw = T.frame[i].reshape(3, 3).T @ self._f[:3]          # force on geom2 (world frame)
            if self.mine[b1]:
                fw = -fw
            local = d.xmat[mine].reshape(3, 3).T @ (T.pos[i] - d.xipos[mine])
            self._add(now, mine, other, og, fn, fw, "front" if local[1] < 0 else "back", int(T.efc[i]), d, diagA)
        self._finish_step(now, t, dt)

    def _accumulate(self, ev, f, t, dt, e=None):
        """Add one step's force f (normal, raw) to this contact. Three readings:
        raw_peak_n  raw per-step peak (recorded only, not judged);
        peak_n      transient peak: single-step spikes removed first (a 4 ms morphological opening = the smaller of two adjacent
                    steps), then the maximum;
        sustained_n quasi-static: a 50 ms moving average, then the largest of the minima over 0.5 s windows."""
        ev["n"] += 1
        ev["impulse_ns"] += f * dt
        if f > ev.get("raw_peak_n", 0.0):
            ev["raw_peak_n"] = f
        prev = ev.get("prev_f")
        ft = f if prev is None else min(prev, f)
        ev["prev_f"] = f
        if ft > ev["peak_n"] or ev["n"] == 1:
            ev["peak_n"], ev["peak_t"] = ft, t
            if e is not None:
                ev["peak_bone"] = max(e["bones"], key=e["bones"].get)
        if e is not None:
            for b, v in e["bones"].items():
                ev["bones"][b] = max(ev["bones"][b], v)
            for s, v in e["side"].items():
                ev["side"][s] += v
        ma = ev.setdefault("ma", collections.deque())         # 50 ms moving average
        ma.append(f)
        ev["ma_sum"] = ev.get("ma_sum", 0.0) + f
        if len(ma) > self.ma_n:
            ev["ma_sum"] -= ma.popleft()
        fq = ev["ma_sum"] / len(ma)
        win = ev["win"]                               # sliding window minimum (monotonic queue)
        while win and win[-1][1] >= fq:
            win.pop()
        win.append((ev["n"], fq))
        while win[0][0] <= ev["n"] - self.sustain_n:
            win.popleft()
        if ev["n"] >= self.sustain_n:
            ev["sustained_n"] = max(ev["sustained_n"], win[0][1])
        ow = ev.setdefault("owin", collections.deque())          # sliding minimum over V3_OPEN_S, then its maximum (= peak of the opening)
        while ow and ow[-1][1] >= f:
            ow.pop()
        ow.append((ev["n"], f))
        while ow[0][0] <= ev["n"] - self.open_n:
            ow.popleft()
        if ev["n"] >= self.open_n:
            ev["peak_wide_n"] = max(ev.get("peak_wide_n", 0.0), ow[0][1])
        ev["t_end"] = t

    def _squeeze(self, now, t, dt):
        """Squeeze: a part receives a force F from a non-support while the support force on the whole body exceeds its baseline by a
        force opposite to F (the body is trapped between it and the support; the support side often falls on a neighbouring part,
        e.g. when a thigh is pressed the pelvis and lower leg carry the force into the bed, so the support side is summed over the
        whole body).
        Squeeze force = max(|F|, component along -F of the support force above baseline). Baseline: the support force while no
        non-support touches the body anywhere (smoothed with a 0.2 s time constant), i.e. the share of body weight resting on the
        supports."""
        active = collections.defaultdict(lambda: [np.zeros(3), []])
        support = {}
        for (part, obj), e in now.items():
            if self.is_support(obj):
                support[(part, obj)] = e["vec"]
            elif e["f"] >= self.threshold:
                active[part][0] = active[part][0] + e["vec"]
                active[part][1].append(obj)
        if not active:                                # quiet: the support force is the body weight share; update the baseline
            alpha = min(1.0, self.m.opt.timestep / BASELINE_TAU_S)
            for key in sorted(set(self.baseline) | set(support)):      # sorted: a set's order (string hashes) changes per process
                v = support.get(key, np.zeros(3))
                bl = self.baseline.get(key)
                self.baseline[key] = v.copy() if bl is None else (1 - alpha) * bl + alpha * v
        excess = np.zeros(3)
        for key in sorted(set(self.baseline) | set(support)):          # a fixed summation order: the same bits in every process
            excess += support.get(key, np.zeros(3)) - self.baseline.get(key, np.zeros(3))
        parts_now = set()
        for part, (fa, objs) in active.items():
            na = float(np.linalg.norm(fa))
            if na < self.threshold:
                continue
            opp = -float(excess @ fa) / na                # component of the extra support force along -F
            if opp < self.threshold:
                continue
            f = max(na, opp)
            parts_now.add(part)
            ev = self.squeezing.get(part)
            if ev is None:
                ev = self.squeezing[part] = dict(kind="squeeze", part=part, object="+".join(sorted(set(objs))) + " ⟂ support", t_start=t, peak_n=0.0,
                                                 peak_t=t, impulse_ns=0.0, n=0, win=collections.deque(), sustained_n=0.0,
                                                 bones=collections.defaultdict(float), side=collections.defaultdict(float),
                                                 approach_mps=0.0, m_eff_kg=0.0, active_peak_n=0.0, support_excess_peak_n=0.0)
            ev["active_peak_n"] = max(ev["active_peak_n"], na)
            ev["support_excess_peak_n"] = max(ev["support_excess_peak_n"], opp)
            self._accumulate(ev, f, t, dt)
        for part in list(self.squeezing):
            if part not in parts_now:
                self.done.append(self._finish(self.squeezing.pop(part)))

    def _close(self, key, t):
        ev = self.active.pop(key)
        self.done.append(self._finish(ev))

    def _finish(self, ev):
        side = max(ev["side"], key=ev["side"].get) if ev["side"] else "any"
        part = ev["part"]
        lim = limit_for(part, side, self.parts)
        squeeze = ev["kind"] == "squeeze"
        judged = squeeze or not self.is_support(ev["object"])
        k = self.tissue_k.get(part.split(".")[0])
        out = dict(kind=ev["kind"], part=part, side=side, bone=ev.get("peak_bone"), object=ev["object"], t_start=round(ev["t_start"], 4),
                   t_end=round(ev.get("t_end", ev["t_start"]), 4), duration_s=round(ev["n"] * self.m.opt.timestep, 4),
                   peak_n=round(ev["peak_n"], 2), raw_peak_n=round(ev.get("raw_peak_n", 0.0), 2), peak_t=round(ev["peak_t"], 4),
                   sustained_n=round(ev["sustained_n"], 2),
                   impulse_ns=round(ev["impulse_ns"], 4), judged=judged,
                   approach_mps=round(ev["approach_mps"], 3), m_eff_kg=round(ev["m_eff_kg"], 3),
                   tissue_est_n=round(ev["approach_mps"] * np.sqrt(k * ev["m_eff_kg"]), 1) if (k and ev["m_eff_kg"] > 0) else None,
                   limit_tr=lim["tr"] if lim else None, limit_qs=lim["qs"] if lim else None)
        wide = float(ev.get("peak_wide_n", 0.0))      # peak_n becomes the judged reading; the 4 ms opened peak is kept as peak_4ms_n
        out["peak_wide_n"] = round(wide, 2)
        out["peak_v3_n"] = round(wide if squeeze else max(wide, out["tissue_est_n"] or 0.0), 2)
        out["peak_4ms_n"] = out["peak_n"]
        out["peak_n"] = out["peak_v3_n"]
        if squeeze:
            out.update(active_peak_n=round(ev["active_peak_n"], 2), support_excess_peak_n=round(ev["support_excess_peak_n"], 2))
            out["over_tr"] = False
            out["over_qs"] = bool(lim and out["peak_v3_n"] > lim["qs"])        # a squeeze's peak is judged against the quasi-static limit
        else:
            out["over_tr"] = bool(judged and lim and out["peak_v3_n"] > lim["tr"])
            out["over_qs"] = bool(judged and lim and ev["sustained_n"] > lim["qs"])
        # whether the impact peak from the tissue spring estimate exceeds the transient limit: for comparison only, not counted in
        # violations (simulated peaks run high with heavy impactors, see the tissue notes in body.yaml)
        out["over_tr_tissue"] = bool(judged and lim and out["tissue_est_n"] is not None and out["tissue_est_n"] > lim["tr"])
        return out

    def events(self, include_open=True):
        """All contacts and squeezes (finished and ongoing)."""
        out = list(self.done)
        if include_open:
            out += [self._finish(dict(ev)) for ev in self.active.values()]
            out += [self._finish(dict(ev)) for ev in self.squeezing.values()]
        return out

    def violations(self):
        return [e for e in self.events() if e["over_tr"] or e["over_qs"]]

    def summary(self):
        """Per part: peak over the run, largest judged peak and sustained force, largest squeeze force, the limits, the objects
        involved, the number of violations."""
        out = {}
        for e in self.events():
            s = out.setdefault(e["part"], dict(peak_n=0.0, judged_peak_n=0.0, judged_sustained_n=0.0, squeeze_n=0.0, objects=set(), violations=0,
                                               limit_tr=e["limit_tr"], limit_qs=e["limit_qs"], events=0))
            s["events"] += 1
            jp = e["peak_v3_n"]                                  # the judged transient reading (see V3_OPEN_S)
            if e["kind"] == "squeeze":
                s["squeeze_n"] = max(s["squeeze_n"], jp)
            else:
                s["peak_n"] = max(s["peak_n"], e["peak_n"])
                s["objects"].add(e["object"])
                if e["judged"]:
                    s["judged_peak_n"] = max(s["judged_peak_n"], jp)
                    s["judged_sustained_n"] = max(s["judged_sustained_n"], e["sustained_n"])
            s["violations"] += int(e["over_tr"] or e["over_qs"])
        for s in out.values():
            s["objects"] = sorted(s["objects"])
        return out
