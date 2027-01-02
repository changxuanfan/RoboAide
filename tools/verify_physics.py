"""Compare the assigned catalog openings under RM and official MuJoCo on one host."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

if __name__ == "__main__":
    _root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_root))

from robocare import acceleration, catalog


def profile_ms(samples, phase, loop_s):
    """Summarize one run, keeping each device time paired with its own step."""
    import numpy as np

    backend, devices = samples.T / 1e6
    steps = len(backend)
    blocks = backend[: steps // 100 * 100].reshape(-1, 100).mean(axis=1)
    tenth = (phase + np.arange(1, steps + 1)) % 10 == 0
    median, p90, p95, p99 = np.percentile(backend, [50, 90, 95, 99])
    return dict(
        loop=loop_s * 1000 / steps,
        backend=backend.mean(),
        median=median,
        p90=p90,
        p95=p95,
        p99=p99,
        above_ms_fraction=np.mean(backend > 1),
        full_blocks_over_100_ms=int(np.count_nonzero(blocks > 1)),
        full_blocks=len(blocks),
        devices=devices.mean(),
        devices_tenth=devices[tenth].mean(),
        devices_other=devices[~tenth].mean(),
        devices_p90=np.percentile(devices, 90),
        outside_devices_p90=np.percentile(backend - devices, 90),
    )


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
        response = ep.robot_call("robot", dict(op="base_velocity", data=dict(vx=0.04, vy=0.0, wz=0.06, duration=0.5)))
        ep.pause_clock(True)
        if not response["result"]["ok"] or ep.s["steps"] <= 0:
            raise RuntimeError(f"Base motion failed: {response}")
        yield ep.s["steps"]
    for count in (800, 1300) if moving else (100, 900, 1000, 1000):
        expected = ep.s["steps"] + count
        response = ep.robot_call("wait", dict(seconds=count / 1000))
        ep.pause_clock(True)
        if not response["result"]["ok"]:
            raise RuntimeError(f"Wait failed at {expected}: {response}")
        yield expected


def probe(task, engine, moving=False, threads=acceleration.SUITE_THREADS, single_room=False, *, diagnostics=False):
    acceleration.configure(engine)
    import numpy as np

    from robocare.harness import offline, records, runner, server

    path, ordinal = offline._opening(task, None)
    options = dict(threads=threads)
    if single_room and task.startswith("S"):
        options["full_home"] = False
    with tempfile.TemporaryDirectory() as root:
        folder = runner.prepare_run(
            path,
            root,
            run_id="check",
            episode=ordinal,
            engine=engine,
            batch_run=True,
            robot_agent=dict(kind="codex", model="local-physics-check"),
            scene_options=options,
        )
        manifest = records.online_manifest(folder)
        ep = runner.build_episode(folder, manifest, prewarm=False)
        try:
            ep = server.start_episode(ep, manifest, False)
            ep.continuous = False
            ep.pause_clock(True)
            b = ep.b
            m, d = b.model, b.data
            model = digest(
                m.body_mass,
                m.body_pos,
                m.body_inertia,
                m.geom_pos,
                m.geom_size,
                m.jnt_axis,
                m.jnt_range,
                m.geom_quat,
                m.dof_frictionloss,
            )
            samples = {}
            snapshots = {}
            start = ep.wall["loop"]
            for steps in _trajectory(ep, moving):
                values = dict(qpos=d.qpos, qvel=d.qvel, qacc=d.qacc, ctrl=d.ctrl, act=d.act, xpos=d.xpos, xquat=d.xquat)
                if moving:
                    values.update(
                        tree_asleep=d.tree_asleep,
                        constraint=d.qfrc_constraint,
                        contact_geom=d.contact.geom,
                        contact_dist=d.contact.dist,
                        contact_frame=d.contact.frame,
                        contact_pos=d.contact.pos,
                        efc_force=d.efc_force,
                        sensors=d.sensordata,
                    )
                arrays = values.values()
                if diagnostics:
                    snapshots[steps] = {k: v.copy() for k, v in values.items()}
                if (
                    ep.s["steps"] != steps
                    or b.unstable
                    or d.warning.number.any()
                    or not all(np.isfinite(a).all() for a in arrays)
                ):
                    raise RuntimeError(f"{task} {engine} invalid state at {steps}, warnings {d.warning.number}")
                samples[steps] = dict(state=b.state_hash(), physics=digest(*arrays))
            elapsed = ep.wall["loop"] - start
            ep.robot_call("done", {"outcome": "completed"})
        finally:
            ep.cameras.close()
            ep.log.close()
        with Path(folder, "motion.bin").open("rb") as f:
            motion = hashlib.file_digest(f, "sha256").hexdigest()
        result = dict(
            task=task,
            ordinal=ordinal,
            threads=threads,
            full_home=options.get("full_home", True),
            robot=b.info["robot"],
            model=model,
            samples=samples,
            motion=motion,
        )
        if moving:
            result["ms_per_step"] = 1000 * elapsed / steps
        return (result, snapshots) if diagnostics else result


def sample_differences(left, right):
    """Describe discrepancies without weakening the exact engine comparison."""
    import numpy as np

    if left.keys() != right.keys():
        return {"steps": [list(left), list(right)]}
    report = {}
    for step, fields in left.items():
        for name, a in fields.items():
            b = right[step][name]
            if a.shape != b.shape:
                detail = dict(shapes=[a.shape, b.shape])
            elif a.tobytes() == b.tobytes():
                continue
            else:
                detail = dict(max_abs=float(np.max(np.abs(a.astype(float) - b.astype(float)), initial=0)))
            report.setdefault(step, {})[name] = detail
    return report


def compare(pair, moving):
    (rm, left), (official, right) = (future.result() for future in pair)
    if moving:
        timings = {"rm": rm.pop("ms_per_step"), "official": official.pop("ms_per_step")}
    if rm != official:
        fields = [key for key in rm if rm[key] != official[key]]
        delta = sample_differences(left, right)
        raise RuntimeError(f"{rm['task']} differs between RM and official MuJoCo in {fields}. Array deltas {delta}")
    if moving:
        rm["ms_per_step"] = timings
    return rm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=["S02-02"], help="Request IDs, or all")
    parser.add_argument("--jobs", type=int, default=1, help="Maximum simultaneous simulator processes")
    parser.add_argument(
        "--single-room", action="store_true", help="Test standalone S rooms. H requests always use HOME."
    )
    acceleration.add_thread_option(parser)
    parser.add_argument(
        "--move",
        action="store_true",
        help="Drive the base, wait, compare contacts and sensors, and report loop milliseconds per step",
    )
    args = parser.parse_args()
    ids = [row["id"] for row in catalog.requests()]
    tasks = ids if args.tasks == ["all"] else [task.upper() for task in args.tasks]
    if args.jobs < 1 or set(tasks) - set(ids) or len(set(tasks)) != len(tasks):
        parser.error("Use unique catalog IDs or all and a positive number of jobs")
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MUJOCO_GL="disable")
    # Engine selection is process-wide. Recycle workers after each opening to
    # keep interpreter state and native memory independent between trials.
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        # Bound the work queued ahead of a mismatch. A process pool waits
        # for submitted tasks even after the first failed comparison.
        pending = deque()
        remaining = iter(tasks)
        while True:
            while len(pending) < args.jobs and (task := next(remaining, None)) is not None:
                pending.append(
                    tuple(
                        pool.submit(probe, task, engine, args.move, args.threads, args.single_room, diagnostics=True)
                        for engine in ("rm", "official")
                    )
                )
            if not pending:
                break
            rm = compare(pending.popleft(), args.move)
            print(json.dumps(rm, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
