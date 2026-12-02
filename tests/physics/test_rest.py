"""The room left alone, built and stepped exactly as in an episode: the task's opening, the backend's own step, sleeping set up as
the backend sets it up (furniture that is only held by a position hold may fall asleep too).

    MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python tests/physics/test_rest.py [task ...]

For each task (default: one opening for each of the resident's five postures) the room runs for 30 s. Checked: the engine reports
no warning; 20 s after the start nearly every kinematic tree is asleep; between 20 s and 30 s nothing moves, neither an object nor
the resident; the kinetic energy at the end is not above that at 20 s.

A rest test that only switches sleeping on, without the backend's set-up, keeps the bed awake, and everything that touches it
creeps (the half-reclined resident's head 0.7 mm per minute). That is a property of the test, not of an episode.
"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from benchmark.s01 import adapter  # noqa: E402
from tests.behaviors.rig import Check  # noqa: E402

DEFAULT = ("asleep-tv-ac-ceiling", "fetch-cup-right-hand", "walk-to-window-folded-walker", "find-glasses-empty-case", "wheelchair-out-the-door")
SETTLE_S, WATCH_S = 20.0, 10.0
AWAKE_MAX = 5              # trees still awake after SETTLE_S (measured: 1 of 413)
MOVE_MAX_MM = 0.5          # largest displacement of any body during WATCH_S (measured: 0.0)


def energy(m, d):
    v = d.qvel
    return float(0.5 * v @ (m.dof_M0 * v))


def run(task, c):
    b, _, _ = adapter.build_opening(task, options=dict(sleep=True))
    m, d = b.model, b.data
    sleeping = bool(m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_SLEEP))
    for _ in range(int(SETTLE_S / b.dt)):
        b.step()
    awake, pos0, e0 = int(d.ntree_awake), d.xpos.copy(), energy(m, d)
    for _ in range(int(WATCH_S / b.dt)):
        b.step()
    moved = np.linalg.norm(d.xpos - pos0, axis=1) * 1000
    k = int(np.argmax(moved))
    resident = [i for i in range(m.nbody) if m.body(i).name.startswith("p_")]
    warnings = {mujoco.mjtWarning(i).name: int(n) for i, n in enumerate(d.warning.number) if n}
    tag = task
    c.ok(f"{tag}: sleeping is on and the engine reports no warning", sleeping and not warnings and bool(np.isfinite(d.qpos).all()), warnings)
    c.ok(f"{tag}: {SETTLE_S:.0f} s after the start at most {AWAKE_MAX} of {m.ntree} kinematic trees are awake", awake <= AWAKE_MAX, awake)
    c.ok(f"{tag}: in the next {WATCH_S:.0f} s no body moves more than {MOVE_MAX_MM} mm", float(moved.max()) <= MOVE_MAX_MM, (m.body(k).name, round(float(moved[k]), 3)))
    c.ok(f"{tag}: the resident does not move (largest displacement of a body part, mm)", float(moved[resident].max()) <= MOVE_MAX_MM, round(float(moved[resident].max()), 4))
    c.ok(f"{tag}: the kinetic energy at the end is not above that at {SETTLE_S:.0f} s", energy(m, d) <= e0 + 1e-9, (e0, energy(m, d)))


if __name__ == "__main__":
    c = Check("The room at rest, set up and stepped as in an episode")
    for name in sys.argv[1:] or DEFAULT:
        run(name, c)
    c.done()
