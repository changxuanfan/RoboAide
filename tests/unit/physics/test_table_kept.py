"""The contact table made before World.step's contacts.update (the resident's force record asks for it first) is kept by that update
only when it is exactly the table that would be made again (roboaide/physics/contacts.py, Contacts.update / _same_table). Each step of
a room with things thrown, falling asleep and waking: a table is taken, sometimes a body is moved and mj_forward run (data.contact
changes, the table must not be kept), then update(); the table it leaves must equal, column for column, one made from scratch.
    .venv/bin/python tests/unit/physics/test_table_kept.py
"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from roboaide.physics import contacts

FAIL = 0
COLS = ("geom", "flex", "vert", "elem", "body", "tree", "dist", "pos", "frame", "active", "live", "efc")


def check(name, ok, detail=""):
    global FAIL
    FAIL += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  [{detail}]")


def scene(seed=0, n=30):
    rng = np.random.default_rng(seed)
    bodies = []
    for i in range(n):
        x, y = rng.uniform(-1.0, 1.0, 2)
        g = (f'<geom type="box" size="{rng.uniform(0.03, 0.08):.3f} {rng.uniform(0.03, 0.08):.3f} 0.02"/>' if i % 2 else
             f'<geom type="sphere" size="{rng.uniform(0.02, 0.05):.3f}"/>')
        bodies.append(f'<body name="b{i}" pos="{x:.3f} {y:.3f} {rng.uniform(0.05, 0.6):.3f}"><freejoint/>{g}</body>')
    xml = (f'<mujoco><option timestep="0.001"><flag sleep="enable"/></option><worldbody><geom type="plane" size="5 5 .1"/>'
           f'<geom type="box" pos="0 0 0.2" size="0.5 0.5 0.01"/>{"".join(bodies)}</worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d, rng


def main():
    m, d, rng = scene()
    c = contacts.Contacts.of(m, d)
    kept = equal = moved = n = 0
    for k in range(5000):
        if k in (0, 2500):                                # throw a third of the bodies
            for j in rng.choice(m.njnt, m.njnt // 3, replace=False):
                a = m.jnt_dofadr[j]
                d.qvel[a:a + 6] = rng.normal(0, 1.0, 6)
        mujoco.mj_step(m, d)
        first = contacts.table(m, d)                             # as the resident's force record: the first query of the step
        if k % 97 == 50:                                  # a body moved in between: data.contact changes
            j = int(rng.integers(m.njnt))
            d.qpos[m.jnt_qposadr[j] + 2] += 0.01
            mujoco.mj_forward(m, d)
            moved += 1
        contacts.update(m, d)                                    # as World.step
        T = contacts.table(m, d)
        kept += T is first
        snap = {k2: np.array(getattr(T, k2), copy=True) for k2 in COLS}
        rf, nrec = np.array(T._rf, copy=True), T._nrec
        c._cache = None
        F = c._table()
        n += 1
        equal += (F.n == len(snap["dist"]) and F._nrec == nrec and np.array_equal(F._rf, rf)
                  and all(np.array_equal(snap[k2], getattr(F, k2)) for k2 in COLS))
    asleep = int((~np.array(d.tree_awake, bool)).sum())
    check("the table after update equals one made from scratch, every step", equal == n, f"{equal}/{n} equal")
    check("the table is kept in most steps, and not when a body was moved", n // 2 < kept <= n - moved,
          f"kept in {kept} of {n} steps; {moved} steps with a body moved; trees asleep at the end {asleep}")


if __name__ == "__main__":
    main()
    print("== all passed" if not FAIL else f"== {FAIL} failed")
    sys.exit(1 if FAIL else 0)
