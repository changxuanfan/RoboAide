"""World.step holds the contact queries of its behaviour loop: after one sync, the next queries skip it until a writer runs
(roboaide/physics/contacts.py, Contacts._held). That is exact only if nothing inside the loop changes what _sync looks at (the time,
data.contact, the joint positions of recorded sleeping trees, which trees sleep) other than through a writer. With CHECK_HELD every
held query runs the full check and fails if it would have acted; three episodes with sleep on, welds and contact-force ports."""
import os
import tempfile

import pytest

from roboaide.physics import contacts

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CASES = [("benchmark/s01/tasks/fetch-cup-right-hand", "tiago_dual"), ("benchmark/s03/tasks/tap-left-running", "rby1a"),
         ("benchmark/s06/tasks/clear-sleeping-crib", "stretch3")]


@pytest.mark.parametrize("task,robot", CASES)
def test_held_queries_miss_nothing(task, robot, monkeypatch):
    from roboaide.harness import runner
    from roboaide.harness.task import Task
    os.chdir(ROOT)
    monkeypatch.setattr(contacts.Contacts, "CHECK_HELD", True)
    t = Task(task)
    man = dict(task=dict(dir=task, hashes=dict(task=t.hashes()["task"])), randomization=runner.realize(t, 0),
               scene=dict(options=runner.scene_options(t, dict(robot=robot, images="mujoco"))), config=dict(overrides={}), tool_profile=None)
    ep = runner.build_episode(tempfile.mkdtemp(), man)
    b = ep.backend if hasattr(ep, "backend") else ep.b
    for _ in range(1500):
        b.step()
