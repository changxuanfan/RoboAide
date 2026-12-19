"""Exercise the online UE camera and compare recorded motion with a no-camera control."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roboaide import acceleration

OPENINGS = ("d01-20", "d02-06", "d03-20", "d04-08", "d05-16", "d06-22", "x01-02")


def exercise(path, ordinal, root, online, seconds, *, prepare=False, robot=None, threads=4, cache_gib=64, readback="pipeline", realtime=False, export_dir=None):
    from roboaide.harness import records, runner, server

    images = "lumen" if online else "blender"
    folder = runner.prepare_run(
        path,
        str(root),
        run_id=images,
        episode=ordinal,
        robot_agent=dict(kind="codex", model="local-camera-check"),
        scene_options=dict(
            images=images,
            **({"realtime": realtime} if online else {}),
            threads=threads,
            render_device="auto",
            render_cache=str(root / "libraries"),
            **({"robot": robot} if robot else {}),
        ),
        batch_run=True,
    )
    manifest = records.online_manifest(folder)
    ep = runner.build_episode(folder, manifest, prewarm=online)
    try:
        ep = server.start_episode(ep, manifest, False)
        ep.continuous = False  # Identical simulated step counts for paired renderer trials.
        ep.pause_clock(True)
        cam = ep.cameras
        backend = ep.b
        if online:
            backend.images.allow_build = prepare
            backend.images.cache_gib = cache_gib
            before = backend.state_hash(), backend.t, ep.s["model_s"], cam.n
            if export_dir:
                backend.images.export_dir = export_dir
                backend.images.bind_opening(backend)
                # Optional prefetch hints live outside the immutable input index.
                hint = dict(scene=manifest["scene"]["id"], robot=backend.info["robot"])
                hints = export_dir / "hints"
                hints.mkdir(exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=hints, mode="w", delete=False) as temp:
                    json.dump(hint, temp)
                Path(temp.name).replace(hints / (backend.images.export_key + ".json"))
                return dict(exported=True, directory=str(export_dir))
            server.prepare_camera(ep, manifest)
            if before != (backend.state_hash(), backend.t, ep.s["model_s"], cam.n):
                raise RuntimeError("Camera startup changed simulation state or counters")
            if prepare:
                return dict(ready=True, assets=str(backend.images.pack))
            backend.images.pipeline = readback != "serial"
            backend.images.editor.asynchronous = readback == "async"
            head = next(n for n in cam.robot if "head" in n)
            if bool(ep._stream) != realtime:
                raise RuntimeError("Unexpected background camera producer")

        def call(name, args):
            response = ep.robot_call(name, args)
            ep.pause_clock(True)
            if not response.get("result", {}).get("ok") or backend.unstable:
                raise RuntimeError(f"Failed operation {name} {response}")

        if online:
            call("look", dict(cameras=[head]))
        start = time.monotonic()
        initial = backend.images.stream.complete if online else 0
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
            from roboaide.render.lumen import MAX_AGE

            history = backend.images.stream.frames
            latest, payload = backend.images.stream.latest()
            images = payload if isinstance(payload, tuple) else (payload,)
            delivered = backend.images.stream.complete - initial
            if not realtime and delivered != 2 + bool(seconds):
                raise RuntimeError("Unexpected unrequested camera work")
            if (
                not history
                or not 0 <= backend.t - latest.stamp <= MAX_AGE
                or len(history) != 1
                or len(images) != (len(cam.robot) if realtime else 1)
                or not all(image.startswith(b"\xff\xd8") for image in images)
                or not 0 <= backend.t - backend.images.observed_at <= MAX_AGE
            ):
                raise RuntimeError("Stale or oversized frame history")
            report.update(
                retained=len(history), cameras=len(images), realtime=realtime,
                wall_s=time.monotonic()-start,
                delivered=delivered,
                age=backend.t - backend.images.observed_at,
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
    parser.add_argument("--lumen-assets", type=Path, help="Read a published directory or export to it with --prepare")
    parser.add_argument("--no-lumen-cache", action="store_true", help="Build a disposable Lumen scene from source")
    parser.add_argument("--prepare", action="store_true", help="Only prebuild and warm the mounted cameras")
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--realtime", action="store_true", help="Exercise the optional three-camera stream")
    parser.add_argument("--robot")
    parser.add_argument("--episode", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cache-gib", type=int, default=64)
    parser.add_argument("--readback", choices=["serial", "pipeline", "async"], default="pipeline")
    args = parser.parse_args()
    if not 0 <= args.wait <= 60:
        parser.error("Use a wait from 0 to 60 seconds")
    if args.no_lumen_cache and args.prepare:
        parser.error("Choose --prepare or --no-lumen-cache")
    if args.lumen_assets and (args.no_lumen_cache or args.recording):
        parser.error("Use --lumen-assets with a task and omit --no-lumen-cache")
    from roboaide import paths
    export_dir = args.lumen_assets.resolve() if args.prepare and args.lumen_assets else None
    paths.configure_lumen_inputs(None if args.prepare else args.lumen_assets, args.no_lumen_cache)
    os.chdir(ROOT)
    if args.recording is not None:
        if not args.prepare:
            parser.error("--recording requires --prepare")
        from tools.motion_preview import prepare_lumen
        prepare_lumen(args.recording, args.cache_gib)
        return
    acceleration.configure("rm")
    from roboaide.harness import offline
    from roboaide.render.lumen import installation

    if not export_dir:
        installation()
    for key in OPENINGS if args.task == "all" else (args.task,):
        task, ordinal = offline._opening(key, args.episode)
        with tempfile.TemporaryDirectory(prefix="lumen-check-") as tmp:
            print("Testing", key, flush=True)
            options = dict(robot=args.robot, threads=args.threads, cache_gib=args.cache_gib, readback=args.readback, realtime=args.realtime)
            if args.prepare:
                print(exercise(task, ordinal, Path(tmp), True, 0, prepare=True, export_dir=export_dir, **options), flush=True)
                continue
            control = exercise(task, ordinal, Path(tmp), False, args.wait, **options)
            actual = exercise(task, ordinal, Path(tmp), True, args.wait, **options)
            if any(actual[k] != control[k] for k in ("motion_sha256", "steps", "state")):
                raise RuntimeError(f"Physics differs for {key}")
            print(json.dumps(dict(task=key, **actual)), flush=True)


if __name__ == "__main__":
    main()
