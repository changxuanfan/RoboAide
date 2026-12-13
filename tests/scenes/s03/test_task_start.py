"""S03 bring-laundry-inside-when-it-rains starts with the balcony slider open as its task file says (joints: {door: open}).

A named level is degrees for a hinge and metres for a slide (adapter.LEVELS); the backend converted every level from degrees, so the
slider's 'open' (1.2 m) started at 21 mm, read closed, and the 'closed' milestone was done at t=0 (hang-wet-garment and
tap-left-running started with the same 21 mm gap instead of an open door). Checks: the slider starts at 1.2 m and stays there,
the 'closed' milestone's predicate is false; shut, it is true; open again, it is false.
    python tests/scenes/s03/test_task_start.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.harness.predicates import ATOMS
from roboaide.harness.records import EpisodeRecords
from roboaide.harness.runner import build_episode, realize
from roboaide.harness.task import Task
from tests.unit.behaviors.rig import Check

TASK = "benchmark/s03/tasks/bring-laundry-inside-when-it-rains"
DOOR = "shell_balcony_slider_door"


def main():
    C = Check("S03 balcony slider opening level")
    os.chdir(ROOT)
    task = Task(TASK)
    man = dict(task=dict(dir=TASK, hashes=dict(task=task.hashes()["task"])), randomization=realize(task, 0),
               scene=dict(options=task.meta.get("scene_options", {})), config=dict(overrides={}))
    ep = build_episode(None, man, log=EpisodeRecords(None))
    ep.begin()
    b = ep.b
    m, d = b.model, b.data
    qa = m.jnt_qposadr[m.joint(DOOR).id]

    def closed_done():                                   # the task's 'closed' milestone: {is_closed: {name: balcony_slider}}
        return bool(ATOMS["is_closed"]["fn"](b, {"name": "balcony_slider"}, ep.grader.C))

    def run(sec):
        for _ in range(int(round(sec / b.dt))):
            b.step()
    C.ok("the slider starts open (1.2 m)", abs(d.qpos[qa] - 1.2) < 1e-6, f"{d.qpos[qa]:.4f} m")
    C.ok("'closed' is not done at the start", not closed_done())
    run(0.5)
    C.ok("it stays open (0.5 s)", abs(d.qpos[qa] - 1.2) < 0.01, f"{d.qpos[qa]:.4f} m")
    d.qpos[qa] = 0.0
    d.qvel[m.jnt_dofadr[m.joint(DOOR).id]] = 0.0
    run(0.3)
    C.ok("shut, 'closed' is done", closed_done(), f"{d.qpos[qa]:.4f} m")
    d.qpos[qa] = 1.2
    run(0.3)
    C.ok("open again, 'closed' is not done", not closed_done(), f"{d.qpos[qa]:.4f} m")
    C.done()


if __name__ == "__main__":
    main()
