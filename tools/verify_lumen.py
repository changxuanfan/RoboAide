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

from robocare import acceleration
from robocare.render import DEFAULT_LUMEN_CACHE_GIB

OPENINGS = ("s01-01", "s02-02", "s03-01", "s04-01", "s05-01", "s06-04", "h01-02")


def latency_summary(values, limit_ms):
    """Pool single-camera calls. Use exact counts for the release gate and performance goal."""
    import numpy as np

    if not values or not all(np.isfinite(x) and x >= 0 for x in values):
        raise ValueError("Expected finite nonnegative camera timings")
    count = len(values)
    median, p95, p99 = map(float, np.percentile(values, [50, 95, 99]))
    over = streak = longest = 0
    excess = 0.0
    for ms in values:
        if ms > limit_ms:
            over += 1
            streak += 1
            longest = max(streak, longest)
            excess += ms - limit_ms
        else:
            streak = 0
    # Round for display only. A short smoke test does not estimate population coverage.
    coverage = ((count - over) * 10000 + count // 2) // count
    return dict(
        count=count,
        median_ms=median,
        p95_ms=p95,
        p99_ms=p99,
        max_ms=max(values),
        limit_ms=limit_ms,
        over_limit=over,
        within_limit_pct=coverage / 100,
        longest_over_limit_run=longest,
        excess_ms=excess,
        passed=p99 <= limit_ms and over * 200 <= count,
        target_met=p99 <= limit_ms and over * 1000 <= count,
    )


def measure_single(ep, count, limit_ms):
    """One fresh RGB per call, round-robin across mounts while physics continues."""
    from robocare.render.lumen import MAX_AGE

    names = list(ep.cameras.robot)
    if not names:
        raise RuntimeError("No mounted RGB cameras to measure")
    ep.continuous = True
    ep.pause_clock(False)
    samples = []
    for i in range(count * len(names)):
        camera = names[i % len(names)]
        ep.idle_step()
        metrics = ep.b.images.metrics
        pose = metrics.get("pose_ms", 0.0)
        frames = ep.b.images.editor.timings["frames"]
        start = time.perf_counter()
        response = ep.robot_call("look", dict(cameras=[camera]))
        ms = 1000 * (time.perf_counter() - start)
        pose_ms = metrics.get("pose_ms", 0.0) - pose
        result = response.get("result", {})
        images = result.get("images", [])
        captured = images[0] if len(images) == 1 else {}
        age = captured.get("age_s")
        delta = ep.b.images.editor.timings["frames"] - frames
        if (
            not result.get("ok")
            or captured.get("camera") != camera
            or type(age) not in (int, float)
            or not 0 <= age <= MAX_AGE
            or delta != 1
            or ep.b.unstable
        ):
            raise RuntimeError(
                f"Expected a fresh single-camera response from {camera} at request {i + 1}. "
                f"Received {len(images)} images, camera={captured.get('camera')!r}, age_s={age!r} "
                f"(limit {MAX_AGE}), frames={delta}, wall_ms={ms:.1f}, pose_ms={pose_ms:.1f}, "
                f"ok={result.get('ok')!r}, unstable={ep.b.unstable}"
            )
        samples.append(dict(camera=camera, ms=ms, age_s=age, pose_ms=pose_ms))
    ep.pause_clock(True)
    ep.robot_call("done", {"outcome": "completed"})
    return dict(samples=samples, **latency_summary([s["ms"] for s in samples], limit_ms))


def exercise(
    path,
    ordinal,
    root,
    online,
    seconds,
    *,
    prepare=False,
    robot=None,
    threads=acceleration.SUITE_THREADS,
    cache_gib=DEFAULT_LUMEN_CACHE_GIB,
    readback="auto",
    realtime=False,
    all_cameras=False,
    export_dir=None,
    single_samples=0,
    limit_ms=500.0,
    single_room=False,
):
    from robocare.harness import records, runner, server

    images = "lumen"
    folder = runner.prepare_run(
        path,
        str(root),
        run_id=images if online else "control",
        episode=ordinal,
        robot_agent=dict(kind="codex", model="local-camera-check"),
        scene_options=dict(
            images=images,
            **({"full_home": False} if single_room else {}),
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
            backend.images.allow_build = True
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
            begin = time.perf_counter()
            server.prepare_camera(ep, manifest)
            ready_s = time.perf_counter() - begin
            if before != (backend.state_hash(), backend.t, ep.s["model_s"], cam.n):
                raise RuntimeError("Camera startup changed simulation state or counters")
            if prepare:
                from tools.motion_preview import check_prepared_cache

                check_prepared_cache(backend.images)
                return dict(ready=True, assets=str(backend.images.pack))
            if readback != "auto":
                backend.images.pipeline = readback != "serial"
                backend.images.editor.asynchronous = readback == "async"
            if single_samples:
                return dict(
                    robot=backend.info["robot"],
                    threads=threads,
                    ready_s=ready_s,
                    **measure_single(ep, single_samples, limit_ms),
                )
            head = next(n for n in cam.robot if "head" in n)
            requested = list(cam.robot) if all_cameras else [head]
            look_ms = []
            if bool(ep._stream) != realtime:
                raise RuntimeError("Unexpected background camera producer")

        def call(name, args):
            begin = time.monotonic()
            response = ep.robot_call(name, args)
            elapsed = time.monotonic() - begin
            ep.pause_clock(True)
            if not response.get("result", {}).get("ok") or backend.unstable:
                raise RuntimeError(f"Failed operation {name} {response}")
            if name == "look":
                views = response["result"]["images"]
                if [v["camera"] for v in views] != requested or len({v["t"] for v in views}) != 1:
                    raise RuntimeError("Camera order or capture time differs within one look")
                look_ms.append(round(elapsed * 1000, 2))

        if online:
            call("look", dict(cameras=requested))
        start = time.monotonic()
        initial = backend.images.stream.complete if online else 0
        for _ in range(2):
            if backend.info["robot"] == "tiago_dual":
                call("robot", dict(op="base_velocity", data=dict(vx=0.08, vy=0.0, wz=0.08, duration=0.65)))
            else:
                call("wait", dict(seconds=0.65))
            if online:
                call("look", dict(cameras=requested))
        if seconds:
            call("wait", dict(seconds=seconds))
            if online:
                call("look", dict(cameras=requested))
        report = dict(state=backend.state_hash(), steps=ep.s["steps"], simulated=ep.sim_time())
        if online:
            from robocare.render.lumen import MAX_AGE
            from robocare.render.presets import SensorFrame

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
                or len(images) != (len(cam.robot) if realtime else len(requested))
                or not all(isinstance(image, SensorFrame) and image.jpeg.startswith(b"\xff\xd8") for image in images)
                or not 0 <= backend.t - backend.images.observed_at <= MAX_AGE
            ):
                raise RuntimeError("Stale or oversized frame history")
            report.update(
                retained=len(history),
                cameras=len(images),
                realtime=realtime,
                wall_s=time.monotonic() - start,
                delivered=delivered,
                age=backend.t - backend.images.observed_at,
                look_wall_s=list(cam.wall),
                look_call_ms=look_ms,
                stream=dict(backend.images.metrics),
                skipped=backend.images.stream.dropped,
            )
        ep.robot_call("done", {"outcome": "completed"})
    finally:
        ep.cameras.close()
        ep.log.close()
    with (Path(folder) / "motion.bin").open("rb") as f:
        report["motion_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", nargs="?", default="s02-02", type=str.lower, help="Request ID or all for a sample of seven scenes"
    )
    parser.add_argument(
        "--wait", type=float, default=0.0, help="Additional simulated seconds for testing history eviction"
    )
    parser.add_argument("--lumen-assets", type=Path, help="Read a published directory or export to it with --prepare")
    parser.add_argument("--no-lumen-cache", action="store_true", help="Build a disposable Lumen scene from source")
    parser.add_argument("--prepare", action="store_true", help="Only prebuild and warm the mounted cameras")
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--realtime", action="store_true", help="Exercise the optional three-camera stream")
    parser.add_argument(
        "--single-samples",
        type=int,
        help="Time this many single-view look calls per camera after warmup, without a model",
    )
    parser.add_argument(
        "--limit-ms", type=float, help="Single-view P99 and 99.5%% coverage threshold in milliseconds (default 500)"
    )
    parser.add_argument("--compatible", action="store_true", help="Checked cross-build preparation of a recording")
    parser.add_argument("--all-cameras", action="store_true", help="Request all mounted RGB views in one look")
    parser.add_argument("--robot")
    parser.add_argument("--episode", type=int)
    parser.add_argument("--single-room", action="store_true")
    acceleration.add_thread_option(parser)
    parser.add_argument("--cache-gib", type=int, default=DEFAULT_LUMEN_CACHE_GIB)
    parser.add_argument("--readback", choices=["auto", "serial", "pipeline", "async"], default="auto")
    args = parser.parse_args()
    if args.compatible and not (args.prepare and args.recording):
        parser.error("--compatible requires --prepare and --recording")
    if args.single_samples is not None and not 1 <= args.single_samples <= 1000:
        parser.error("--single-samples requires 1 to 1000 samples per camera")
    if args.limit_ms is None:
        args.limit_ms = 500.0
    elif args.single_samples is None or not 0 < args.limit_ms < float("inf"):
        parser.error("--limit-ms requires --single-samples and a positive finite latency limit")
    if args.single_samples and (args.all_cameras or args.prepare or args.realtime or args.wait):
        parser.error("--single-samples measures on-demand single-camera requests only")
    if not 0 <= args.wait <= 60:
        parser.error("Use a wait from 0 to 60 seconds")
    if args.no_lumen_cache and args.prepare:
        parser.error("Choose --prepare or --no-lumen-cache")
    if args.lumen_assets and (args.no_lumen_cache or args.recording):
        parser.error("Use --lumen-assets with a task and omit --no-lumen-cache")
    from robocare import paths

    export_dir = args.lumen_assets.resolve() if args.prepare and args.lumen_assets else None
    paths.configure_lumen_inputs(None if args.prepare else args.lumen_assets, args.no_lumen_cache)
    os.chdir(ROOT)
    if args.recording is not None:
        if not args.prepare:
            parser.error("--recording requires --prepare")
        from tools.motion_preview import prepare_lumen

        try:
            prepare_lumen(args.recording, args.cache_gib, compatible=args.compatible)
        except (OSError, ValueError, RuntimeError) as exc:
            raise SystemExit(f"Recording preparation failed. {exc}") from None
        return
    acceleration.configure("rm")
    from robocare.harness import offline
    from robocare.render.lumen import installation

    if not export_dir:
        installation()
    timings = []
    for key in OPENINGS if args.task == "all" else (args.task,):
        task, ordinal = offline._opening(key, args.episode)
        with tempfile.TemporaryDirectory(prefix="lumen-check-") as tmp:
            print("Testing", key, flush=True)
            options = dict(
                robot=args.robot,
                single_room=args.single_room,
                threads=args.threads,
                cache_gib=args.cache_gib,
                readback=args.readback,
                realtime=args.realtime,
                all_cameras=args.all_cameras,
            )
            if args.single_samples:
                result = exercise(
                    task,
                    ordinal,
                    Path(tmp),
                    True,
                    0,
                    single_samples=args.single_samples,
                    limit_ms=args.limit_ms,
                    **options,
                )
                print(json.dumps(dict(task=key, **result)), flush=True)
                timings.extend(sample["ms"] for sample in result["samples"])
                continue
            if args.prepare:
                print(
                    exercise(task, ordinal, Path(tmp), True, 0, prepare=True, export_dir=export_dir, **options),
                    flush=True,
                )
                continue
            control = exercise(task, ordinal, Path(tmp), False, args.wait, **options)
            actual = exercise(task, ordinal, Path(tmp), True, args.wait, **options)
            if any(actual[k] != control[k] for k in ("motion_sha256", "steps", "state")):
                raise RuntimeError(f"Physics differs for {key}")
            print(json.dumps(dict(task=key, **actual)), flush=True)

    if args.single_samples:
        summary = latency_summary(timings, args.limit_ms)
        print(json.dumps(dict(single_camera=summary)), flush=True)
        if not summary["passed"]:
            raise SystemExit(
                f"Single-camera P99 {summary['p99_ms']:.2f} ms, "
                f"{summary['within_limit_pct']:.2f}% within {args.limit_ms:g} ms "
                f"({summary['over_limit']} of {summary['count']} over limit)"
            )


if __name__ == "__main__":
    main()
