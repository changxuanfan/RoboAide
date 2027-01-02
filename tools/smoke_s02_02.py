"""Verify S02-02's standalone kitchen opening and step its backend, without a policy or renderer."""

import json
import math
import sys
from pathlib import Path

import mujoco

_root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_root / "src"), str(_root)]

from robocare import catalog
from robocare.harness import runner
from robocare.harness.task import Task
from tools.smoke_tiago import MANIFEST, ROBOT, check_dynamics, check_inputs, require, state


def run():
    check_inputs()
    (row,) = (r for r in catalog.requests() if r["id"] == "S02-02")
    folder = (catalog.ROOT / row["file"]).parent
    task = Task(str(folder))
    options = runner.scene_options(task, {"full_home": False})
    require(task.scene == "s02" and task.init["service"] == "S02-02", "Wrong task definition")
    require(options["robot"] == row["robot"] == ROBOT and row["starts"] == 1, "Wrong assignment")
    b, _ = runner.build_backend(task, runner.realize(task, 0), options)
    require(
        not b.info["standin_robot"] and not b.info["massing"] and b.info["robot_pose"] == list(options["robot_pose"]),
        "Bad opening",
    )
    require(b.info["person"] == "old_person" and b.info["state"] == "old_person_table", "Missing resident")
    require(math.isclose(b.dt, 0.001) and math.isclose(b.t, 0.72), "Unexpected time at start")
    require(b.info["settled"][1] == 0, "Opening has stale saved poses")
    warnings = check_dynamics(b)
    start = state(b)
    counts = []
    for _ in range(10):
        b.step()
        warnings = check_dynamics(b)
        counts.append(b.data.ncon)
    end = state(b)
    require(math.isclose(end["time"] - start["time"], len(counts) * b.dt), "Wrong time increment")
    require(min(counts) > 0, "Missing room contacts")
    return dict(
        scope="Standalone S02-02 initialization only, no task outcome",
        mujoco=mujoco.__version__,
        manifest_sha256=MANIFEST,
        request_sha256=row["sha256"],
        scene=b.info,
        state_joints=len(end["joints"]),
        grippers=sorted(end["grippers"]),
        min_contacts=min(counts),
        max_contacts=max(counts),
        settle_s=round(start["time"], 6),
        steps=len(counts),
        final_s=round(b.t, 6),
        warnings=warnings,
        result="PASS",
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
