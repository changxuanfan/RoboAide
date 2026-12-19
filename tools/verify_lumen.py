"""Exercise the online UE camera and compare recorded motion with a no-camera control."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roboaide import acceleration

OPENINGS = ("d01-20", "d02-06", "d03-20", "d04-08", "d05-16", "d06-22", "x01-02")


def exercise(path, ordinal, root, online, seconds):
    from roboaide.harness import records, runner, server

    images = "lumen" if online else "blender"
    folder = runner.prepare_run(
        path,
        str(root),
        run_id=images,
        episode=ordinal,
        robot_agent=dict(kind="codex", model="local-camera-check"),
        scene_options=dict(images=images, threads=4, render_device="auto", render_cache=str(root / "libraries")),
        batch_run=True,
    )
    manifest = records.online_manifest(folder)
    ep = runner.build_episode(folder, manifest, prewarm=online)
    try:
        ep = server.start_episode(ep, manifest, False)
        ep.pause_clock(True)
        cam = ep.cameras
        backend = ep.b
        if online:
            before = backend.state_hash(), backend.t, ep.s["model_s"], cam.n
            server.prepare_camera(ep, manifest)
            if before != (backend.state_hash(), backend.t, ep.s["model_s"], cam.n):
                raise RuntimeError("Camera startup changed simulation state or counters")
            head = next(n for n in cam.robot if "head" in n)

        def call(name, args):
            response = ep.robot_call(name, args)
            ep.pause_clock(True)
            if not response.get("result", {}).get("ok") or backend.unstable:
                raise RuntimeError(f"Failed operation {name} {response}")

        if online:
            call("look", dict(cameras=[head]))
        for _ in range(2):
            if backend.info["robot"] == "tiago_dual":
                call("robot", dict(op="base_velocity", data=dict(vx=0.08, vy=0.0, wz=0.08, duration=0.65)))
            else:
                call("wait", dict(seconds=0.65))
            if online:
                call("look", dict(cameras=[head]))
        if seconds:
            call("wait", dict(seconds=seconds))
            if online:
                call("look", dict(cameras=[head]))
        report = dict(state=backend.state_hash(), steps=ep.s["steps"], simulated=ep.sim_time())
        if online:
            from roboaide.render.lumen import CAPACITY, WINDOW

            history = backend.images.stream.frames
            if (
                not history
                or history[-1][0][0] != backend.t
                or len(history) > CAPACITY
                or history[-1][0][0] - history[0][0][0] >= WINDOW
            ):
                raise RuntimeError("Stale or oversized frame history")
            report.update(
                retained=len(history),
                span=history[-1][0][0] - history[0][0][0],
                look_wall_s=list(cam.wall),
                stream=dict(backend.images.metrics),
                skipped=backend.images.stream.dropped,
            )
        ep.robot_call("done", {})
    finally:
        ep.cameras.close()
        ep.log.close()
    with (Path(folder) / "motion.bin").open("rb") as f:
        report["motion_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="d02-06", type=str.lower)
    parser.add_argument(
        "--wait", type=float, default=0.0, help="Additional simulated seconds for testing history eviction"
    )
    args = parser.parse_args()
    if not 0 <= args.wait <= 60:
        parser.error("Use a wait from 0 to 60 seconds")
    os.chdir(ROOT)
    acceleration.configure("rm")
    from roboaide.harness import offline
    from roboaide.render.lumen import installation

    installation()
    for key in OPENINGS if args.task == "all" else (args.task,):
        task, ordinal = offline._opening(key, None)
        with tempfile.TemporaryDirectory(prefix="lumen-check-") as tmp:
            print("Testing", key, flush=True)
            control = exercise(task, ordinal, Path(tmp), False, args.wait)
            actual = exercise(task, ordinal, Path(tmp), True, args.wait)
            if any(actual[k] != control[k] for k in ("motion_sha256", "steps", "state")):
                raise RuntimeError(f"Physics differs for {key}")
            print(json.dumps(dict(task=key, **actual)), flush=True)


if __name__ == "__main__":
    main()
