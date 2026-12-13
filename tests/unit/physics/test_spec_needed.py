"""spec_needed (roboaide/physics/step.py, one compiled pass over the moving bodies) must give the answer of the plain version
(_spec_needed_reference) at every step: thrown, falling, sliding, resting and sleeping bodies, thin plates among them, a hinged chain, and a few steps where everything stands still.
    .venv/bin/python tests/unit/physics/test_spec_needed.py
"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from roboaide.physics import step

FAIL = 0


def check(name, ok, detail=""):
    global FAIL
    FAIL += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  [{detail}]")


def scene(seed=0, n=36):
    rng = np.random.default_rng(seed)
    bodies = []
    for i in range(n):
        x, y = rng.uniform(-1.5, 1.5, 2)
        z = rng.uniform(0.05, 1.2)
        kind = i % 4
        if kind == 0:
            g = f'<geom type="box" size="{rng.uniform(0.04, 0.12):.3f} {rng.uniform(0.04, 0.12):.3f} 0.002"/>'      # thin plate
        elif kind == 1:
            g = f'<geom type="sphere" size="{rng.uniform(0.02, 0.06):.3f}"/>'
        elif kind == 2:
            g = f'<geom type="capsule" size="0.015 {rng.uniform(0.03, 0.1):.3f}"/>'
        else:
            g = '<geom type="box" size="0.05 0.03 0.02"/><geom type="cylinder" pos="0.07 0 0" size="0.02 0.01"/>'
        bodies.append(f'<body name="b{i}" pos="{x:.3f} {y:.3f} {z:.3f}"><freejoint/>{g}</body>')
    chain = ('<body name="arm0" pos="0 0 0.6"><joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02"/>'
             '<body pos="0.3 0 0"><joint type="hinge" axis="0 1 0"/><geom type="box" pos="0.1 0 0" size="0.1 0.04 0.003"/></body></body>')
    xml = (f'<mujoco><option timestep="0.001"><flag sleep="enable"/></option><worldbody><geom type="plane" size="5 5 .1"/>'
           f'<geom type="box" pos="0 0 0.3" size="0.4 0.4 0.01"/>{chain}{"".join(bodies)}</worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d, rng


def main():
    m, d, rng = scene()
    n = same = on = 0
    first = None
    for k in range(6000):
        if k in (0, 1500, 3000, 4500):                   # throw a third of the bodies, some fast
            for j in rng.choice(m.njnt - 2, m.njnt // 3, replace=False) + 2:
                a = m.jnt_dofadr[j]
                d.qvel[a:a + 3] = rng.normal(0, 3.0 if k % 3000 == 0 else 0.5, 3)
                d.qvel[a + 3:a + 6] = rng.normal(0, 10.0, 3)
        if k == 5990:                                     # everything at rest for a few steps
            d.qvel[:] = 0
        a, b = step.spec_needed(m, d), step._spec_needed_reference(m, d)
        n += 1
        same += a == b
        on += bool(b)
        if a != b and first is None:
            first = (k, a, b)
        mujoco.mj_step(m, d)
    asleep = int((d.tree_asleep >= 0).sum()) if hasattr(d, "tree_asleep") else -1
    check("spec_needed equals the plain version at every step", same == n, f"{same}/{n} steps equal; first difference {first}")
    check("both answers occur (the comparison covers on and off)", 0 < on < n, f"on in {on} of {n} steps; trees asleep at the end {asleep}")


if __name__ == "__main__":
    main()
    print("== all passed" if not FAIL else f"== {FAIL} failed")
    sys.exit(1 if FAIL else 0)
