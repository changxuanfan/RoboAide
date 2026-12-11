"""Every S01 task builds and evaluates each of its predicates once (validate --deep), and every task's hand-written traces
give the grades they expect (synthetic)."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TASKS = os.path.join(ROOT, "benchmark", "s01", "tasks")


def _run(*args):
    env = dict(os.environ, PYTHONPATH=ROOT, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"), OMP_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-m", "roboaide.harness", *args], cwd=ROOT, env=env, capture_output=True, text=True,
                       timeout=3600)
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]


@pytest.mark.parametrize("task", sorted(os.listdir(TASKS)))
def test_validate_deep(task):
    _run("validate", "--deep", os.path.join(TASKS, task))


def test_synthetic():
    _run("synthetic", TASKS)
