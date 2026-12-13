"""Resident.nearest against _nearest_reference (the first version: every pair's bound, all of them sorted) on the lean S01 room: the
same (distance, part) to the last bit, near (pairs measured with mj_geomDistance) and far (only bounds), for the stand-in robot, the
room's furniture and random sets of geoms, with the resident shifted over a grid of positions so the geoms pass through every range.
Run: .venv/bin/python tests/unit/resident/test_nearest.py
"""
import mujoco
import numpy as np

from benchmark.s01 import adapter
from roboaide.harness import rules
from roboaide.resident import person
from tests.helpers import Check

c = Check("Resident.nearest = the full-sort reference")
b = adapter.build("lying", persona=rules.persona("P3"), options=dict(lite=True))
R = b.resident.R
m, d = b.model, b.data
mujoco.mj_forward(m, d)
own = set(int(g) for g in R._g)
robot = [int(g) for g in R._robot]
other = [g for g in range(m.ngeom) if g not in own and (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
rng = np.random.default_rng(0)
sets = [robot, other] + [sorted(rng.choice(other, size=k, replace=False).tolist()) for k in (1, 3, 40, 300) if k <= len(other)]
c.ok("the room has the stand-in robot and furniture around him", len(robot) > 0 and len(other) > 100, (len(robot), len(other)))

FALLBACK = [0]
_ref = R._nearest_reference


def counted(G):
    FALLBACK[0] += 1
    return _ref(G)


R._nearest_reference = counted          # nearest() falls back to the full sort on tied bounds; the comparisons below call _ref directly
q = m.joint(R.prefix + "root").qposadr[0]
q0 = d.qpos.copy()
n = near = far = bad = 0
shown = []
for dx in np.linspace(-2.5, 2.5, 11):
    for dy in np.linspace(-2.5, 2.5, 11):
        d.qpos[:] = q0
        d.qpos[q] += dx
        d.qpos[q + 1] += dy
        mujoco.mj_forward(m, d)
        for G in sets:
            a, r = R.nearest(G), _ref(G)
            n += 1
            near += r[0] < person.FAR_M
            far += r[0] >= person.FAR_M
            if a != r or type(a[0]) is not type(r[0]):
                bad += 1
                if len(shown) < 5:
                    shown.append((dx, dy, len(G), a, r))
d.qpos[:] = q0
mujoco.mj_forward(m, d)
c.ok("the default (the robot's geoms) is the same as passing them", R.nearest() == _ref(R._robot))
c.ok("tied bounds (his mirror-image legs against the room) occur here and go to the full sort", FALLBACK[0] > 0, FALLBACK[0])
xp = d.geom_xpos[other[0]].copy()
d.geom_xpos[other[0]] = np.nan
a, r = R.nearest(other), _ref(other)
d.geom_xpos[other[0]] = xp
c.ok("a position that is not finite: the full sort's answer", repr(a) == repr(r), (a, r))
c.ok(f"{n} positions x geom sets: within FAR_M ({near}) and beyond ({far}) both covered", near > 100 and far > 100, (near, far))
c.ok("nearest() == reference, bit for bit, everywhere", bad == 0, shown)
c.ok("nothing to measure: (None, None)", R.nearest([]) == (None, None))
c.done()
