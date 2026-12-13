"""S01 bedside table: a slammed bottom drawer keeps its contents (pack 0.3.0: the 0.2.0 drawer, 8.1 mm end walls).

The drawer is driven open and shut three times by a hand limited to 40 N (a brisk push; the drawer band is 1.5-15 N), and after each
cycle every content body that started inside its box is still inside it (centre within the drawer's collision bounds, in the
drawer's frame). Only bodies that collide count: a parked screw-cap stand-in has no contact and is not in the drawer physically.
Measured range (3 strokes of 1.5 s each way, func and phys-approved alike): 15 and 40 N close the drawer and nothing leaves it; 119 N
(the benchmark's robots reach it pushing with the base: 157-254 N from their wheel torques) still keeps every content body in the
drawer, but the drawer stops 22-23 mm short of closed and the contact transient is deep. The validity range of "closes" is <= 40 N.
    python tests/scenes/s01/test_drawer_slam.py"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.harness.records import EpisodeRecords
from roboaide.harness.runner import build_episode, realize
from roboaide.harness.task import Task
from tests.unit.behaviors.rig import Check

TASK = "benchmark/s01/tasks/tidy-bedside-replace-tissues"
HAND_N = 40.0
CONTENT = "in_bedside_drawer_bottom"


def main():
    C = Check("S01 bedside drawer slam")
    os.chdir(ROOT)
    task = Task(TASK)
    man = dict(task=dict(dir=TASK, hashes=dict(task=task.hashes()["task"])), randomization=realize(task, 0),
               scene=dict(options=task.meta.get("scene_options", {})), config=dict(overrides={}))
    ep = build_episode(None, man, log=EpisodeRecords(None))
    ep.begin()
    b = ep.b
    m, d = b.model, b.data
    j = next(i for i in range(m.njnt) if "bottomDrawer" in m.joint(i).name and m.jnt_type[i] == 2)
    qa, va, db = m.jnt_qposadr[j], m.jnt_dofadr[j], int(m.jnt_bodyid[j])
    lo, hi = m.jnt_range[j]
    box = np.vstack([(d.geom_xpos[g] - d.xpos[db]) @ d.xmat[db].reshape(3, 3) + s * m.geom_aabb[g][3:] @ np.abs(
        (d.xmat[db].reshape(3, 3).T @ d.geom_xmat[g].reshape(3, 3)).T)
        for g in range(m.ngeom) if m.geom_bodyid[g] == db for s in (-1, 1)])
    bmin, bmax = box.min(0), box.max(0)
    # a parked screw-cap stand-in (no contact: contype and conaffinity 0, park_twin_caps) is not in the drawer physically; the cap is
    # on its tube until unscrewed, so the stand-in is left out
    roots = {m.body(i).name: i for i in range(m.nbody) if m.body(i).name.startswith(CONTENT) and m.body_parentid[i] == 0
             and any(m.geom_contype[g] or m.geom_conaffinity[g] for g in range(m.ngeom) if m.geom_bodyid[g] == i)}

    def inside():
        R, p = d.xmat[db].reshape(3, 3), d.xpos[db]
        return {n for n, i in roots.items() if np.all(((d.xipos[i] - p) @ R)[:2] > bmin[:2]) and np.all(((d.xipos[i] - p) @ R)[:2] < bmax[:2])}

    def drive(target, sec):                              # a hand that pulls or pushes with at most HAND_N
        for _ in range(int(round(sec / b.dt))):
            d.qfrc_applied[va] = float(np.clip(2000.0 * (target - d.qpos[qa]) - 60.0 * d.qvel[va], -HAND_N, HAND_N))
            b.step()
        d.qfrc_applied[va] = 0.0

    start = inside()
    C.ok("the drawer holds its contents at the start", len(start) >= 3, ", ".join(sorted(start)))
    for cyc in range(3):
        drive(hi, 0.5)
        drive(lo, 0.5)
        drive(lo, 0.2)
        lost = sorted(start - inside())
        C.ok(f"slam {cyc + 1}: every content body is still in the drawer", not lost, ", ".join(lost))
    C.done()


if __name__ == "__main__":
    main()
