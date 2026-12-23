"""Compare the assigned catalog openings under RM and official MuJoCo on one host."""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roboaide import acceleration, catalog


def digest(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        h.update(array.tobytes())
    return h.hexdigest()


def _trajectory(ep, moving):
    yield 0
    if moving:
        # The three bases have different settling times. Keep each driver's
        # real motion duration and check its step count across the two runs.
        response = ep.robot_call("robot", dict(op="base_velocity", data=dict(vx=.04, vy=0., wz=.06, duration=.5)))
        ep.pause_clock(True)
        if not response["result"]["ok"] or ep.s["steps"] <= 0:
            raise RuntimeError(f"Base motion failed: {response}")
        yield ep.s["steps"]
    for count in ((800, 1300) if moving else (100, 900, 1000, 1000)):
        expected = ep.s["steps"] + count
        response = ep.robot_call("wait", dict(seconds=count / 1000))
        ep.pause_clock(True)
        if not response["result"]["ok"]:
            raise RuntimeError(f"Wait failed at {expected}: {response}")
        yield expected


def probe(task, engine, moving=False):
    acceleration.configure(engine)
    import numpy as np

    from roboaide.harness import offline, records, runner, server

    path, ordinal = offline._opening(task, None)
    with tempfile.TemporaryDirectory() as root:
        folder = runner.prepare_run(
            path, root, run_id="check", episode=ordinal, engine=engine, batch_run=True,
            robot_agent=dict(kind="codex", model="local-physics-check"), scene_options=dict(threads=4),
        )
        manifest = records.online_manifest(folder)
        ep = runner.build_episode(folder, manifest, prewarm=False)
        try:
            ep = server.start_episode(ep, manifest, False)
            ep.continuous = False
            ep.pause_clock(True)
            b = ep.b
            m, d = b.model, b.data
            model = digest(m.body_mass, m.body_pos, m.body_inertia, m.geom_pos, m.geom_size,
                           m.jnt_axis, m.jnt_range, m.geom_quat, m.dof_frictionloss)
            samples = {}
            start = ep.wall["loop"]
            for steps in _trajectory(ep, moving):
                arrays = d.qpos, d.qvel, d.qacc, d.ctrl, d.act, d.xpos, d.xquat
                if moving:
                    arrays += (d.tree_asleep, d.qfrc_constraint, d.contact.geom, d.contact.dist, d.contact.frame,
                               d.contact.pos, d.efc_force, d.sensordata)
                if (ep.s["steps"] != steps or b.unstable or d.warning.number.any()
                        or not all(np.isfinite(a).all() for a in arrays)):
                    raise RuntimeError(f"{task} {engine} invalid state at {steps}, warnings {d.warning.number}")
                samples[steps] = dict(state=b.state_hash(), physics=digest(*arrays))
            elapsed = ep.wall["loop"] - start
            ep.robot_call("done", {})
        finally:
            ep.cameras.close()
            ep.log.close()
        with Path(folder, "motion.bin").open("rb") as f:
            motion = hashlib.file_digest(f, "sha256").hexdigest()
        result = dict(task=task, ordinal=ordinal, robot=b.info["robot"], model=model, samples=samples, motion=motion)
        if moving:
            result["ms_per_step"] = 1000 * elapsed / steps
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=["S02-02"], help="Request IDs, or all")
    parser.add_argument("--jobs", type=int, default=1, help="Maximum simultaneous simulator processes")
    parser.add_argument("--move", action="store_true",
                        help="Drive the base, wait, compare contacts and sensors, and report loop milliseconds per step")
    args = parser.parse_args()
    ids = [row["id"] for row in catalog.requests()]
    tasks = ids if args.tasks == ["all"] else [task.upper() for task in args.tasks]
    if args.jobs < 1 or set(tasks) - set(ids) or len(set(tasks)) != len(tasks):
        parser.error("Use unique catalog IDs or all and a positive number of jobs")
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MUJOCO_GL="disable")
    # Engine selection is process-wide. Recycle workers after each opening to
    # keep interpreter state and native memory independent between trials.
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        pairs = [(pool.submit(probe, task, "rm", args.move), pool.submit(probe, task, "official", args.move))
                 for task in tasks]
        for left, right in pairs:
            rm, official = left.result(), right.result()
            if args.move:
                timings = {"rm": rm.pop("ms_per_step"), "official": official.pop("ms_per_step")}
            if rm != official:
                fields = [key for key in rm if rm[key] != official[key]]
                raise RuntimeError(f"{rm['task']} differs between RM and official MuJoCo in {fields}")
            if args.move:
                rm["ms_per_step"] = timings
            print(json.dumps(rm, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
