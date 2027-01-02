"""Matched Lumen camera trials with no model requests. Run on one visible NVIDIA GPU."""

import argparse
import copy
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

# A physical slot is sized for one image, not an entire batch of three.
PROFILES = {"A": (False, 2), "B": (False, 3), "C": (True, 2), "D": (True, 3), "E": (True, 4)}


def _pss(pid):
    path = Path(f"/proc/{pid}/smaps_rollup")
    return int(next(line for line in path.read_text().splitlines() if line.startswith("Pss:")).split()[1])


def resources(renderer):
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    memory = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    )
    return dict(host_gib=(_pss(os.getpid()) + _pss(renderer.editor.proc.pid)) / 2**20, card_gib=int(memory) / 1024)


def _rays(backend, name, width, height, fovy, near, far):
    from robocare.robots.depth import cast_rays, housing

    model, data = backend.model, backend.data
    index = model.camera(name).id
    # Sample actual sensor pixel centres. Exclude edges of the camera housing
    # via the same body list as the public depth tool, before adding noise.
    u, v = np.meshgrid(np.arange(2, width, 5) + 0.5, np.arange(2, height, 5) + 0.5)
    f = height / (2 * np.tan(np.deg2rad(fovy) / 2))
    local = np.stack([(u - width / 2) / f, (height / 2 - v) / f, -np.ones_like(v)], axis=-1).reshape(-1, 3)
    world = local @ data.cam_xmat[index].reshape(3, 3).T
    unit = np.ascontiguousarray(world / np.linalg.norm(world, axis=1)[:, None])
    origin = data.cam_xpos[index].copy()
    distance = cast_rays(
        model, data, origin, unit, housing(model, index), float(far) * np.linalg.norm(local, axis=1).max() + 0.01, 4
    )
    z = distance / np.linalg.norm(local, axis=1)
    return origin + distance[:, None] * unit, (z >= near) & (z <= far)


def depth_probe(backend, renderer, output):
    """Diagnostic only. Use exact surface correspondences to assess the best case.

    Even this comparison grants the reprojection the reference geometry. An
    online RGB-only implementation would not have this information.
    """
    from robocare.render.lumen import lens
    from robocare.robots import cameras
    from robocare.robots.tool_layer import PREFIX

    robot = backend.info["robot"]
    devices = {PREFIX + d["colour"]: d["depth"] for d in cameras.ROBOTS[robot]}
    capture = renderer._snapshot(backend, renderer.mounted)
    frame = renderer.poses.arrays(capture.pose, capture.lens, capture.size, capture.extra)
    packet = renderer.scene.packet(frame, capture.state)
    result = []
    for name, size, optics in capture.views:
        packet.update(
            lens(optics, size), view=name, probe_depth=True, wrist=name.removeprefix(PREFIX).startswith("wrist_")
        )
        raw = renderer.editor.capture(packet, raw=True)
        packet = dict(objects={}, layers={})
        w, h = size
        zfile = renderer.path / "depth.bin"
        z = np.fromfile(zfile, dtype="<f4").reshape(h, w)
        zfile.unlink()
        if not np.isfinite(z).all() or not np.any(z > 0):
            raise ValueError("Empty or corrupt GPU depth")
        label = name.removeprefix(PREFIX)
        raw.save(output / f"{label}.png")
        np.save(output / f"{label}.npy", z)
        dw, dh, near, far, _, fovy = cameras.depth_table(robot)[devices[name]]
        pts, valid = _rays(backend, PREFIX + devices[name], dw, dh, fovy, near, far)
        xyz = (pts - optics["pos"]) @ np.asarray(optics["mat"]).reshape(3, 3)
        expected = -xyz[:, 2]
        f = h / (2 * np.tan(np.deg2rad(optics["fovy"]) / 2))
        xy = xyz[:, :2] * [f, -f] / np.maximum(expected[:, None], 1e-8) + [w / 2, h / 2]
        u, v = np.floor(xy).astype(np.int64).T
        inside = valid & (expected > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        measured = z[v[inside], u[inside]]
        errors = np.abs(measured - expected[inside])
        good = (errors <= 0.02) & (measured > 0)
        result.append(
            dict(
                camera=label,
                samples=len(valid),
                physical=int(valid.sum()),
                inside=int(inside.sum()),
                within_2cm=int(good.sum()),
                median_m=float(np.median(errors)) if len(errors) else None,
                near_clipped=int((valid & (expected < 0.1)).sum()),
            )
        )
    return result


def _run(ep, renderer, profile, root, seconds):
    from robocare.harness import records

    b = ep.b
    stream = None
    if profile:
        renderer.all_views, slots = PROFILES[profile]
        renderer.stream.drain()
        renderer.editor.set_buffers(slots)
        renderer.start_stream(b)
        stream = renderer.stream
    ep._stream = renderer.submit if stream else None
    ep.log = records.EpisodeRecords(root)
    ep._frame(force=True)
    ep.pause_clock(True)
    stamps, latency, times = [], [], []
    begin = time.monotonic()
    if stream:
        initial = stream.complete
        initial_images = renderer.editor.timings["frames"]
        snapshot_ms = renderer.metrics["snapshot_ms"]
        sync_ms = renderer.metrics.get("sync_ms", 0)
        original = stream._publish
        draw = stream.draw
        starts = {}

        def submit(capture):
            starts[capture.stamp] = time.monotonic()
            return draw(capture)

        def publish(capture, result):
            now = time.monotonic()
            latency.append(1000 * (now - starts.pop(capture.stamp)))
            stamps.append(capture.stamp)
            times.append(now)
            original(capture, result)

        stream.draw, stream._publish = submit, publish

    def call(tool, args):
        reply = ep.robot_call(tool, args)
        ep.pause_clock(True)
        if not reply["result"].get("ok") or b.unstable:
            raise RuntimeError(f"Failed control: {reply}")

    # The same slow, short base command is issued to every robot.
    call("robot", dict(op="base_velocity", data=dict(vx=0.04, vy=0.0, wz=0.06, duration=0.5)))
    call("wait", dict(seconds=seconds))
    loop = time.monotonic() - begin
    if stream:
        renderer._push(b, True)
        stream.drain()
    elapsed = time.monotonic() - begin
    ep._frame(force=True)
    ep.log.close()
    result = dict(
        steps=ep.s["steps"],
        state=b.state_hash(),
        sim_s=ep.sim_time(),
        motion=hashlib.sha256((root / "motion.bin").read_bytes()).hexdigest(),
        loop_s=loop,
        wall_s=elapsed,
    )
    if stream:
        stream.draw, stream._publish = draw, original
        latest, jpg = stream.latest()
        assert len(stream.frames) == 1 and latest.stamp == b.t
        assert all(x < y for x, y in zip(stamps, stamps[1:]))
        images = jpg if latest.extra else (jpg,)
        count = stream.complete - initial
        assert len(stamps) == count and count > 0
        submitted = renderer.editor.timings["frames"] - initial_images
        assert submitted == count * len(images)
        for i, (image, (_, size, _)) in enumerate(zip(images, latest.views, strict=True)):
            delivered = size[::-1] if image.calibration["turned_quarters"] % 2 else size
            with Image.open(io.BytesIO(image.jpeg)) as im:
                assert im.size == delivered and np.asarray(im.convert("L")).std() > 2
            (root / f"view{i}.jpg").write_bytes(image.jpeg)
        t = time.monotonic()
        stamp, fetch = renderer.freeze(b, renderer.rig)
        assert tuple(fetch(i) for i in range(len(images))) == images and stamp == b.t
        result.update(
            lookup_ms=(time.monotonic() - t) * 1000,
            sets=count,
            fps=count / elapsed,
            frames=submitted,
            cameras=len(images),
            drops=stream.dropped,
            submit_ms=(renderer.metrics["snapshot_ms"] - snapshot_ms) / count,
            sync_ms=(renderer.metrics["sync_ms"] - sync_ms) / count,
            p95_ms=float(np.percentile(latency, 95)),
            max_ms=max(latency),
            gap_ms=float(1000 * np.diff([begin, *times]).max()),
            **resources(renderer),
        )
    return result


def measure(ep, output, seconds):
    import mujoco

    renderer = ep.b.images
    initial_log = ep.log
    checkpoint = ep.capture()
    # A portable recovery point reconstructs derived physics arrays. In a
    # same-process comparison also reset the solver scratch and sleeping data
    # before reconstruction, so trial order cannot change a last bit.
    initial_data = mujoco.MjData(ep.b.model)
    mujoco.mj_copyData(initial_data, ep.b.model, ep.b.data)
    ep._checkpoints = False
    table = {}
    # Rotate the order across tasks to spread startup and thermal effects.
    shift = sum(map(ord, output.name)) % 5
    profiles = list(PROFILES)
    try:
        for profile in [None, *profiles[shift:], *profiles[:shift]]:
            name = profile or "control"
            mujoco.mj_copyData(ep.b.data, ep.b.model, initial_data)
            ep.restore(copy.deepcopy(checkpoint))
            ep.pause_clock(True)
            folder = output / name
            folder.mkdir()
            row = _run(ep, renderer, profile, folder, seconds)
            if profile and any(row[k] != table["control"][k] for k in ("motion", "state", "steps")):
                raise RuntimeError(f"{name} physics differs from control")
            table[name] = row
            print(name, json.dumps(row), flush=True)
            (output / "profiles.json").write_text(json.dumps(table, indent=2))
        renderer.stream.drain()
        before = ep.b.state_hash()
        probes = depth_probe(ep.b, renderer, output)
        assert ep.b.state_hash() == before
        report = dict(task=output.name, robot=ep.b.info["robot"], profiles=table, depth=probes)
        (output / "result.json").write_text(json.dumps(report, indent=2))
        print("DONE", output.name, flush=True)
    finally:
        ep.log.close()
        ep.log = initial_log


def main():
    from robocare import acceleration, paths

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=str.lower)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wait", type=float, default=3.4)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--lumen-assets", type=Path, help="Prepared Lumen library")
    args = parser.parse_args()
    if not 0.1 <= args.wait <= 120:
        parser.error("Use a wait between 0.1 and 120 simulated seconds")
    if args.lumen_assets:
        paths.configure_lumen_inputs(args.lumen_assets, False)
    acceleration.configure("rm")
    from robocare.harness import offline, records, runner, server

    task, episode = offline._opening(args.task, None)
    target = args.output / args.task
    target.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        run = runner.prepare_run(
            task,
            tmp,
            episode=episode,
            robot_agent=dict(kind="codex", model="camera-test"),
            scene_options=dict(images="lumen", realtime=True, threads=4),
            batch_run=True,
        )
        manifest = records.online_manifest(run)
        # Allocate four slots before opening the editor, including with a prepared library.
        ep = runner.build_episode(run, manifest, prewarm=False)
        try:
            ep = server.start_episode(ep, manifest, False)
            ep.continuous = False
            ep.pause_clock(True)
            ep.b.images.buffers = 4
            ep.b.images.allow_build = args.prepare
            server.prepare_camera(ep, manifest)
            if len(ep.b.images.rig) != 3:
                raise RuntimeError("Expected a head and two wrist cameras")
            measure(ep, target, args.wait)
        finally:
            ep.cameras.close()
            ep.log.close()


if __name__ == "__main__":
    main()
