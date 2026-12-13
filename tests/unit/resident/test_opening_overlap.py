"""Regression check for objects sunk into each other at the moment a task opens.

Builds the task opening (benchmark.s01.adapter.build_opening) and keeps two copies of data: (1) before apply_initial (scene, the
task's extras and opening functions placed, the whole-room settle cache applied, stale items at their placement positions);
(2) after the task's own placements in apply_initial (place_object, perturbations, worn items), before the first step of the
opening rest - the task's actual starting point. In both, all contacts with dist < -1 mm are grouped by the root names of the two
bodies, keeping the deepest one.
  - pairs with the same root on both sides (parts of one object, e.g. a glasses frame and temple at the hinge) are listed
    separately as a whitelist with the reason and not counted;
  - the resident on what carries his weight (wheelchair, armchair, bed) rests a few millimetres deep, because seat pads are soft
    contacts under 70 kg; these pairs have their own limit of 10 mm;
  - everything else (object-object, object-furniture, object-floor, object-resident) is sinking in, and more than 1 mm fails.

Usage:
  .venv/bin/python tests/unit/resident/test_opening_overlap.py            # all tasks (4 processes in parallel, about 6 minutes)
  .venv/bin/python tests/unit/resident/test_opening_overlap.py task ...   # only these tasks
Environment as usual for tasks: MUJOCO_GL=egl. Run this again after the whole-room object settle
is rerun.
Second table: released from (2) (opening rest 0.4 s, then on to 3 s in total), the free objects (the resident excluded) that move
> 5 mm or tilt > 20 deg after evaluation time zero ((3), after the rest), with the total displacement from (2) as well (the drop
onto a support during the opening rest after the task's placement shows only in that column).
Third table: interpenetration watch - from evaluation time zero, sampled every 10 steps, pairs of things pressed into each other
> 3 mm for >= 0.1 s in a row.
Difference from the first table: the first looks only at the opening moment ((2) and (1)); what sinks in only during the opening
rest, or stays jammed (e.g. the call button cord trapped between the two mattress proxy blocks), shows in the third.
Exit code 0 means: the first and third tables are empty for every task (they must be), and the second has no items beyond the
known ones in KNOWN_MOVING with their reasons."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LIMIT = 0.001
SEAT_LIMIT = 0.010                       # the resident on a seat or the bed
SEATS = ("wheelchair", "armchair", "bed", "mattress")
# Named seat-contact rules beyond the resident's own body (same SEAT_LIMIT): (name, root prefixes of one side, root prefixes of the
# other side, the seat root the resident must be touching for the rule to apply, reason). Example: the wheelchair's
# soft seat cushion sinks into the chair frame's cross brace under a seated person (8.3 mm, the rubber contact class under ~70 kg);
# that is the seat carrying the resident, not two things sunk into each other.
# (name, side-1 prefixes, side-2 prefixes, seat root prefix, reason). Empty: the current wheelchair cushion's underside runners keep
# it on the seat rails, cushion~frame stays <= 0.4 mm seated, so no cushion rule is needed.
SEAT_CONTACT_RULES = []
# Named soft-surface rule: a hard item resting on a soft-class proxy - a piece whose contact time constant is >= 5 ms
# (solref[0]) and whose body is a mattress or a cushion - sinks a little into it at equilibrium (the bed remote: 1.1 mm into the semi
# mattress after 4 s at the runtime step). Only contacts with such a piece get SOFT_LIMIT; every other contact of the same pair keeps
# LIMIT. Not the resident's seat contact (SEAT_CONTACT_RULES / SEAT_LIMIT).
SOFT_SURFACE_RULE = ("item resting on a soft mattress or cushion", 0.005, ("mattress", "cushion"), 0.002,
                     "a hard item on a soft-class proxy sinks to its soft-contact equilibrium (up to 2 mm), not into another thing")
MOVE_LIMIT, TILT_LIMIT, RELEASE_S = 0.005, 20.0, 3.0
PERSIST_DEPTH, PERSIST_S = 0.003, 0.1    # criterion of the third table: pressed in > 3 mm for >= 0.1 s in a row (sampled every 10 steps)
# moved more than 5 cm from the start (2) (fell, rolled away) is listed too, even if it has stopped after evaluation time zero
FALL_LIMIT = 0.05
WHITELIST_REASON = "a pair of parts of one object (e.g. a glasses frame and temple at the hinge), not two things sunk into each other"
# Known items of the second table: listed as they are and marked "known"; items still moving after evaluation time zero are a
# separate investigation.
# (body name prefixes, tasks in which they count as known (None = all tasks), reason). Only new items not in the list fail. The
# first and third tables have no known list and must be empty.
KNOWN_MOVING = [
    (("in_net_bag_00_", "in_net_bag_01_", "in_net_bag_02_"), None,
     "three oranges in the net bag on the wardrobe hook move 16-35 mm in all five states (the hanging bag swings)"),
    (("beanie_",), ("forehead-temperature-fever", "forehead-temperature-mode"), "the knit hat worn on the head slides 26 mm (worn_hat)"),
    (("in_pedal_bin_04_tissue_used_1",), ("tidy-bedside-replace-tissues",),
     "the tissue ball the task puts on the glasses case rolls off 86 mm (place_object only translates, sets no orientation, "
     "and a crumpled ball rolls wherever it is put)"),
    (("in_wastebasket_01_", "in_wastebasket_02_"), ("tidy-bedside-replace-tissues",),
     "this task takes the paper cup out of the waste bin; the plaster and sweets on top of it sink 10-13 mm"),
    (("on_desk_00_coffee_cup",), None,
     "coffee cup on the desk: in the settle cache it rests on a single point on an apple, and after release it tips over and its lid "
     "slides off"),
    (("on_desk_03_peanut_1",), None, "a peanut nudged by the falling coffee cup"),
    (("in_wastebasket_rubbish_03_apple_core",), ("breakfast-table-cabinet",),
     "the apple core in the waste basket settles 5.1 mm / 16.6 deg under MuJoCo 4.1 (0 under 4.0.1): the settle data were made "
     "under 4.0.1; remove when they are regenerated under 4.1"),
]


def known_reason(task, name):
    for prefixes, tasks, reason in KNOWN_MOVING:
        if name.startswith(prefixes) and (tasks is None or task in tasks):
            return reason
    return None


def one(task):
    sys.path.insert(0, ROOT)
    import mujoco

    from benchmark.s01 import adapter
    from roboaide.harness import backend

    orig, orig_step = backend.MujocoBackend.apply_initial, backend.MujocoBackend.step
    snap = {}

    def copy(model, data):
        mujoco.mj_forward(model, data)
        out = mujoco.MjData(model)
        mujoco.mj_copyData(out, model, data)
        return out

    def wrap(self, *a, **k):                 # (1) before apply_initial: scene, extras, opening functions placed
        snap["pre"] = copy(self.model, self.data)
        snap["arm"] = True
        try:
            return orig(self, *a, **k)
        finally:
            snap["arm"] = False

    # (2) the task's placements in apply_initial (place_object, perturbations, worn items) done, before the first step of the opening rest
    def step(self, *a, **k):
        if snap.get("arm") and "start" not in snap:
            snap["start"] = copy(self.model, self.data)
        return orig_step(self, *a, **k)

    backend.MujocoBackend.apply_initial = wrap
    backend.MujocoBackend.step = step
    b, _, _ = adapter.build_opening(task)
    m = b.model
    d = snap.get("start", snap["pre"])
    root = lambda g: m.body(int(m.body_rootid[m.geom_bodyid[g]])).name
    pairs, soft_ok = {}, {}
    _sname, SOFT_TC, SOFT_BODIES, SOFT_LIMIT, _swhy = SOFT_SURFACE_RULE
    soft_piece = lambda g: m.geom_solref[g][0] >= SOFT_TC and any(w in m.body(int(m.geom_bodyid[g])).name for w in SOFT_BODIES)
    for dd in (snap["pre"], d):
        for i in range(dd.ncon):
            c = dd.contact[i]
            if c.dist < -LIMIT:
                k = tuple(sorted((root(c.geom1), root(c.geom2))))
                soft = soft_piece(c.geom1) != soft_piece(c.geom2) and c.dist >= -SOFT_LIMIT    # one side a soft-class proxy, within its depth
                if soft:
                    soft_ok[k] = min(soft_ok.get(k, 0.0), float(c.dist))
                else:
                    pairs[k] = min(pairs.get(k, 0.0), float(c.dist))
    on_seat = set()                          # seat roots the resident touches at the opening (for SEAT_CONTACT_RULES)
    for dd in (snap["pre"], d):
        for i in range(dd.ncon):
            r1, r2 = root(dd.contact[i].geom1), root(dd.contact[i].geom2)
            if r1.startswith("p_") != r2.startswith("p_"):
                on_seat.add(r2 if r1.startswith("p_") else r1)

    def seat_rule(a, b_):
        for _name, side1, side2, seat, _why in SEAT_CONTACT_RULES:
            if any(x.startswith(side1) and y.startswith(side2) and not y.startswith(side1) for x, y in ((a, b_), (b_, a))) \
                    and any(r.startswith(seat) for r in on_seat):
                return True
        return False
    seated = lambda a, b_: any(x.startswith("p_") and y.startswith(SEATS) for x, y in ((a, b_), (b_, a))) or seat_rule(a, b_)
    embeds = [(a, b_, round(v * 1000, 1)) for (a, b_), v in pairs.items() if a != b_ and not (seated(a, b_) and v >= -SEAT_LIMIT)]
    white = [(a, b_, round(v * 1000, 1), WHITELIST_REASON) for (a, b_), v in pairs.items() if a == b_]
    white += [(a, b_, round(v * 1000, 1), f"{_sname}: {_swhy}") for (a, b_), v in soft_ok.items() if a != b_ and (a, b_) not in pairs]
    import numpy as np
    d1 = b.data
    de = copy(m, d1)                         # (3) after the opening rest (settle_s 0.4 s), at evaluation time zero
    # Third table, interpenetration watch: during the first seconds after release, every 10 steps, how long two things (resident and
    # parts of one object excluded) stay pressed into each other > 3 mm
    run, worst_run, depth = {}, {}, {}
    n_rel = int((RELEASE_S - 0.4) / b.dt)
    for i in range(n_rel):
        orig_step(b)
        if i % 10:
            continue
        now = set()
        for k_ in range(d1.ncon):
            c = d1.contact[k_]
            if c.dist < -PERSIST_DEPTH:
                ra, rb = root(c.geom1), root(c.geom2)
                if ra == rb or ra.startswith("p_") or rb.startswith("p_"):
                    continue
                key = tuple(sorted((ra, rb)))
                now.add(key)
                depth[key] = min(depth.get(key, 0.0), float(c.dist))
        for key in now:
            run[key] = run.get(key, 0) + 1
            worst_run[key] = max(worst_run.get(key, 0), run[key])
        for key in list(run):
            if key not in now:
                run[key] = 0
    persist = sorted(((a_, b2, round(depth[(a_, b2)] * 1000, 1), round(worst_run[(a_, b2)] * 10 * b.dt, 2)) for (a_, b2) in worst_run
                      if worst_run[(a_, b2)] * 10 * b.dt >= PERSIST_S), key=lambda r: r[2])
    mujoco.mj_forward(m, d1)
    moved = []
    for r in range(1, m.nbody):
        if m.body_rootid[r] != r or m.body_jntnum[r] == 0 or m.jnt_type[m.body_jntadr[r]] != mujoco.mjtJoint.mjJNT_FREE or m.body(r).name.startswith("p_"):
            continue
        dp = float(np.linalg.norm(d1.xpos[r] - de.xpos[r]))                 # still moving after evaluation time zero
        tilt = float(np.degrees(np.arccos(np.clip(d1.xmat[r].reshape(3, 3)[:, 2] @ de.xmat[r].reshape(3, 3)[:, 2], -1, 1))))
        # from the start (2) (including the drop onto a support during the opening rest)
        d0 = float(np.linalg.norm(d1.xpos[r] - d.xpos[r]))
        if dp > MOVE_LIMIT or tilt > TILT_LIMIT or d0 > FALL_LIMIT:
            moved.append((m.body(r).name, round(dp * 1000, 1), round(tilt, 1), np.round(de.xpos[r], 3).tolist(), np.round(d1.xpos[r], 3).tolist(), round(d0 * 1000, 1)))
    moved.sort(key=lambda r: -r[1])
    print("E1K_RESULT " + json.dumps(dict(task=task, embeds=sorted(embeds, key=lambda r: r[2]), whitelist=white, moved=moved, persist=persist), ensure_ascii=False))


def run(task):
    env = dict(os.environ, PYTHONPATH=ROOT)
    env.setdefault("MUJOCO_GL", "egl")
    p = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "--one", task], cwd=ROOT, env=env, capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("E1K_RESULT "):
            return json.loads(line[len("E1K_RESULT "):])
    return dict(task=task, error=(p.stderr or p.stdout)[-2000:])


def main(tasks):
    if not tasks:
        base = os.path.join(ROOT, "benchmark", "s01", "tasks")
        tasks = sorted(t for t in os.listdir(base) if os.path.isfile(os.path.join(base, t, "private.yaml")))
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(run, tasks))
    bad = 0
    print(f"{'task':40s} embeds  deepest mm  whitelist")
    for r in res:
        if "error" in r:
            bad += 1
            print(f"{r['task']:40s} error: {r['error'].splitlines()[-1] if r['error'] else ''}")
            continue
        e, w = r["embeds"], r["whitelist"]
        worst = min((x[2] for x in e), default=0.0)
        print(f"{r['task']:40s} {len(e):4d}  {worst:9.1f}   " + ("; ".join(f"{x[0]} internal {x[2]} mm" for x in w) or "-"))
        for x in e:
            print(f"    {x[2]:7.1f} mm  {x[0]} ~ {x[1]}")
        new_moved = [x for x in r.get("moved", []) if not known_reason(r["task"], x[0])]
        bad += bool(e) or bool(new_moved) or bool(r.get("persist"))
    print(f"\nFrom evaluation time zero (after the 0.4 s opening rest) to {RELEASE_S:.0f} s after release, items (resident excluded) moved "
          f"> {MOVE_LIMIT * 1000:.0f} mm or tilted > {TILT_LIMIT:.0f} deg")
    for r in res:
        if "error" in r:
            continue
        kn = [x for x in r["moved"] if known_reason(r["task"], x[0])]
        print(f"{r['task']:40s} {len(r['moved']) - len(kn):3d} new (fail)  {len(kn)} known")
        for x in r["moved"]:
            why = known_reason(r["task"], x[0])
            print(f"    {x[1]:8.1f} mm  {x[2]:6.1f} deg  {x[0]}  {x[3]} -> {x[4]} ({x[5]} mm from the start)"
                  + (f"  [known: {why}]" if why else "  [new]"))
    print(f"\nFirst {RELEASE_S - 0.4:.1f} s after release (from evaluation time zero), pairs pressed into each other "
          f"> {PERSIST_DEPTH * 1000:.0f} mm for >= {PERSIST_S} s in a row (interpenetration watch, sampled every 10 steps)")
    for r in res:
        if "error" in r:
            continue
        print(f"{r['task']:40s} {len(r['persist']):3d} pairs"
              + "".join(f"\n    {x[2]:7.1f} mm  for {x[3]:.2f} s  {x[0]} ~ {x[1]}" for x in r["persist"]))
    if any(r.get("whitelist") for r in res):
        print("whitelist reason: " + WHITELIST_REASON)
    print()
    for r in res:                                               # one line per task that the test runner counts
        if "error" in r:
            print(f"FAIL  {r['task']}: the opening could not be examined  [{r['error'].splitlines()[-1] if r['error'] else ''}]")
            continue
        new_moved = [x for x in r["moved"] if not known_reason(r["task"], x[0])]
        ok = not r["embeds"] and not new_moved and not r["persist"]
        print(f"{'PASS' if ok else 'FAIL'}  {r['task']}: at the opening nothing is sunk into anything, nothing keeps pressing in, nothing moves  "
              f"[{len(r['embeds'])} sunk in, {len(r['persist'])} pressing in, {len(new_moved)} moving]")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        one(sys.argv[2])
    else:
        sys.exit(main(sys.argv[1:]))
