"""Render 20 fps Motion with Unreal."""

import argparse
import contextlib
import functools
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":
    _root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(_root / "src"), str(_root)]

from robocare.harness import records, review
from robocare.render import DEFAULT_LUMEN_CACHE_GIB
from robocare.render.presets import AGENT, jpeg_quality
from tools.video_segments import Segments, digest, fingerprint, journal

FPS = 20
STRIP_HEIGHT = 32


def _poses(model, samples, opening, start, steps, *, hz=10, terminal=False):
    """Stream poses on the display grid. Include the exact final pose for human review."""
    import mujoco
    import numpy as np

    if hz not in (10, 20) or (model.nmocap and hz != FPS):
        raise ValueError("Unsupported capture frequency")
    period = 1000 // int(hz)
    samples = iter(samples)
    first, left = next(samples, (None, None))
    if (
        first is None
        or left is None
        or not records.matches_tick(first, start, 0)
        or steps < 0
        or not np.array_equal(left, opening.astype("<f4"))
    ):
        raise ValueError("Missing or mismatched compact opening pose")
    mujoco.mj_normalizeQuat(model, left[: model.nq])
    delta = None if hz == FPS else np.empty(model.nv)
    frame = previous = 0
    for timestamp, right in samples:
        tick = min(previous + period, steps)
        if previous >= steps or not records.matches_tick(timestamp, start, tick):
            raise ValueError("Unexpected sample timestamp")
        mujoco.mj_normalizeQuat(model, right[: model.nq])
        yield frame, left.copy()
        frame += 1
        if frame * 1000 < tick * FPS:
            # Legacy 10 Hz input. Interpolate rotations in joint space.
            mujoco.mj_differentiatePos(model, delta, 1.0, left, right)
            fraction = (frame * 1000 - previous * FPS) / ((tick - previous) * FPS)
            pose = left.copy()
            mujoco.mj_integratePos(model, pose, delta, fraction)
            yield frame, pose
            frame += 1
        previous, left = tick, right
    if previous != steps:
        raise ValueError("Incomplete motion stream")
    if terminal:
        yield frame, left.copy()


def _compatible_runtime(manifest, current):
    # Read-only export only. Neither simulator recovery nor action replay uses this.
    expected = manifest.get("runtime", {})
    for key in ("engine", "core", "dispatch"):
        if not current.get(key) or current[key] != expected.get(key):
            raise ValueError(f"Different Motion runtime {key}. Use the original installation.")


def _inspect(source, *, compatible=False):
    """Verify data identity before importing a scene or opening a renderer."""
    from robocare import acceleration
    from robocare.harness import offline, runner
    from robocare.harness.task import Task

    if not source.is_file() and not (source / records.RESULT).is_file():
        raise ValueError("Expected a completed recording")
    timeline = review.inspect(source)
    m = records.read_json_member(source, records.MANIFEST)
    current = acceleration.configure(m["runtime"]["engine"])
    if compatible:
        _compatible_runtime(m, current)
    else:
        runner.verify_runtime(m)
    task, episode = offline._opening(timeline["task"], timeline["episode"])
    task = Task(task)
    if (
        task.id != m["task"]["id"]
        or task.scene != m["scene"]["id"]
        or task.hashes()["task"] != m["task"]["hashes"]["task"]
        or runner.realize(task, episode) != m["randomization"]
    ):
        raise ValueError("Mismatched task or opening")
    (start,) = [r for r in records.records(source, "note") if r["what"] == "start"]
    if compatible and "motion_binding" not in start:
        # Without named joints the original runtime must establish coordinate identity.
        runner.verify_runtime(m)
        print(
            "Legacy Motion lacks named joint bindings. Checking model, opening pose and display keys.", file=sys.stderr
        )
    return m, start, timeline, task


class _VisualPlayback:
    """Substitute only recorded display channels, retaining the live scene interface."""

    def __init__(self, sim, source):
        self._sim = sim
        self._events = records_iter = self._read(source)
        self._next = next(records_iter, None)
        self.visual_state = sim.visual_state
        self.temperatures = {}

    @staticmethod
    def _read(source):
        from robocare.harness import records

        yield from records.records(str(source), "visual")

    def close(self):
        self._events.close()

    def __getattr__(self, key):
        return getattr(self._sim, key)

    def advance(self, t):
        while self._next is not None and self._next["t"] <= t + records.CLOCK_TOLERANCE_S:
            state = self._next["state"]
            self.visual_state = {k: v for k, v in state.items() if not k.startswith("temperature:")}
            self.temperatures = {
                k.removeprefix("temperature:"): v for k, v in state.items() if k.startswith("temperature:")
            }
            self._next = next(self._events, None)


def _check_binding(source, note, backend):
    from robocare.harness import runner
    from robocare.render.visual_channels import frame_reader

    if "motion_binding" in note and note["motion_binding"] != runner.motion_binding(backend.model):
        raise ValueError("Motion joint order, camera mounts or asset release changed")
    with contextlib.closing(records.records(source, "visual")) as changes:
        opening = next(changes, None)
    if opening is None or opening["state"].keys() != (frame_reader(backend)() or {}).keys():
        raise ValueError("Motion opening display channels changed")


def _build(source, inspected, device, samples=None, renderer="lumen"):
    from robocare.harness import runner

    m, note, timeline, task = inspected
    if runner.assets_digest() != note["assets_digest"]:
        raise ValueError("Scene assets differ from the recording")
    options = dict(m["scene"]["options"], images="lumen", render_device=device, render_cache=None)
    options.pop("realtime", None)
    options.pop("rgb_samples", None)
    runner.fetch.require_robot_sources([options["robot"]])
    warm = runner.prewarm_images if renderer == "lumen" else None
    runner.apply_overrides(task, m)
    b, draw = runner.build_backend(task, m["randomization"], options, before_settle=warm)
    try:
        if renderer == "path-tracing":
            b.images.path_samples = samples
        if hasattr(b, "play_opening"):
            b.play_opening()
        if (
            b.info.get("standin_robot")
            or draw != note["randomization"]
            or runner.fingerprint(b.model) != note["model_fingerprint"]
        ):
            raise ValueError("Recording and reconstructed opening differ")
        _check_binding(source, note, b)
        b.sim = _VisualPlayback(b.sim, source)
        return b
    except Exception:
        b.images.close()
        raise


@contextlib.contextmanager
def _motion_stream(source, backend, motion):
    """Use identical pose layout and opening checks for preparation and export."""
    header, samples = records.read_motion(source)
    with contextlib.closing(samples):
        model = backend.model
        layout = f"qpos:{model.nq},mocap_pos:{3 * model.nmocap},mocap_quat:{4 * model.nmocap}"
        if header["layout"] != layout:
            raise ValueError("Motion joint and mocap dimensions changed")
        steps = round((motion["last_s"] - motion["first_s"]) * 1000)
        poses = _poses(model, samples, backend.motion_vector(), backend.t, steps, hz=header["fps"], terminal=True)
        yield steps, poses, header["fps"]


def check_prepared_cache(renderer):
    """A usable in-memory scene can outlive a failed save. Check the published packages."""
    root = renderer.editor.assets
    if root is None or not (root / "meshes.json").is_file():
        raise RuntimeError("Unreal did not save the local scene. Repeat preparation to retry.")
    meshes = json.loads((root / "meshes.json").read_bytes())
    packages = {
        f"/Game/{p.relative_to(root).with_suffix('').as_posix()}.{p.stem}"
        for p in (root / "Online").glob("*/StaticMeshes/*.uasset")
        if p.is_file() and p.stat().st_size
    }
    if not isinstance(meshes, dict) or not meshes or any(path not in packages for path in meshes.values()):
        raise RuntimeError("Prepared Lumen cache has missing mesh packages")


def prepare_lumen(recording, cache_gib=DEFAULT_LUMEN_CACHE_GIB, *, compatible=False):
    """Compile the opening referenced by a sealed archive without replaying its actions."""
    source = recording.resolve(strict=True)
    inspected = _inspect(source, compatible=compatible)
    backend = _build(source, inspected, "auto", renderer="lumen")
    with contextlib.closing(backend.sim), contextlib.closing(backend.images) as renderer:
        with _motion_stream(source, backend, inspected[2]["motion"]) as (_, poses, _):
            next(poses)  # Reject a mismatched opening before populating the cache.
        renderer.allow_build = True
        renderer.cache_gib = cache_gib
        _, camera, size = _camera(backend, None, None)
        renderer.prime(backend, camera, size)
        check_prepared_cache(renderer)
        print("Prepared", renderer.pack)


def _camera(b, camera, view):
    if view:
        pos, target = view[:3], view[3:]
        if list(pos) == list(target):
            raise ValueError("The camera and its target must differ")
        return "external", dict(pos=pos, look_at=target, fovy=60.0), AGENT["res"]
    cameras = b.robot.cameras()
    name = camera or next((k for k in cameras if "head" in k), next(iter(cameras), None))
    if name == "follow":
        head = next((k for k in cameras if "head" in k), next(iter(cameras)))
        return name, dict(mj_camera=cameras[head]), AGENT["res"]
    if name not in cameras:
        raise ValueError(f"Choose one of {list(cameras)} or use --view")
    return name, dict(mj_camera=cameras[name]), b.robot.colour_size(name)


def _canvas_size(robot, name, size):
    """Keep an entire portrait or landscape observation on one fixed video canvas."""
    if name in ("external", "follow"):
        return size
    if robot.moves_with_hand(name):
        return max(size), max(size)
    return size[::-1] if robot.upright_turns(name) % 2 else size


def _upright(robot, name, pixels):
    """Match the live camera at this recorded pose, before adding the review strip."""
    from PIL import Image

    if name in ("external", "follow"):
        return pixels
    turns = robot.picture_orientation(name)[0] % 4
    if not turns:
        return pixels
    return pixels.transpose(
        (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)[turns - 1]
    )


@functools.lru_cache(maxsize=8)
def _room_rectangles(scene):
    """Convert the furnished part of a standalone scene to its local frame."""
    from robocare import paths

    if not scene or scene == "home":
        return ()
    plan = json.loads((Path(paths.BENCHMARK) / "home/data/home.json").read_text())
    room = plan["rooms"].get(scene)
    if not room:
        return ()
    ox, oy = room["origin"]
    bounds = room["interior"]
    if isinstance(bounds[0][0], (int, float)):
        bounds = [bounds]
    if scene == "s03":
        # These exterior rooms and the thresholds belong to the standalone
        # living-room shell. A closed door still blocks the swept lens.
        bounds = list(bounds)
        for door in plan["openings"]:
            if scene not in door["between"]:
                continue
            other = next(k for k in door["between"] if k != scene)
            if not plan["rooms"][other].get("exterior"):
                continue
            bounds.append(plan["rooms"][other]["interior"])
            half = plan["wall"]["exterior_m"] / 2
            x, y = [door["at"] - half, door["at"] + half], door["span"]
            if door["wall"] == "y":
                x, y = y, x
            bounds.append(list(zip(x, y)))
    return tuple(((x0 - ox, y0 - oy), (x1 - ox, y1 - oy)) for (x0, y0), (x1, y1) in bounds)


def _inside_reach(rectangles, anchor, offset):
    """Clip the rear boom to the connected floor interval containing its anchor.
    Door openings have no triangle for the obstacle rays to hit.
    """
    intervals = []
    for lo, hi in rectangles:
        a, b = 0.0, 1.0
        for u, v, x, dx in zip(lo, hi, anchor[:2], offset[:2]):
            if abs(dx) < 1e-10:
                if not u <= x <= v:
                    b = -1.0
            else:
                t, w = sorted(((u - x) / dx, (v - x) / dx))
                a, b = max(a, t), min(b, w)
        if b >= a:
            intervals.append((a, b))
    end = 0.0
    for a, b in sorted(intervals):
        if a > end + 1e-8:
            break
        end = max(end, b)
    if end >= 1.0 or not rectangles:
        return 1.0
    return max(0.0, end - 0.18 / max(1e-8, math.hypot(*offset[:2])))


def _follow(b, head, reach, history=None):
    """Shorten the rear offset at walls and furniture in the current Motion pose."""
    import numpy as np

    camera = b.model.camera(head).id
    base = b.model.body_rootid[b.model.cam_bodyid[camera]]
    if not base:
        raise ValueError("Following a world-fixed camera is unsupported")
    axes = b.data.xmat[base].reshape(3, 3)
    yaw = math.atan2(axes[1, 0], axes[0, 0])
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    side = np.array([-fwd[1], fwd[0], 0.0])
    head_pos = b.data.cam_xpos[camera]
    anchor = head_pos + [0.0, 0.0, 0.22]
    offset = -1.25 * fwd + 0.85 * side + [0.0, 0.0, 0.38]
    scene = getattr(b, "scene_id", None)
    bounds = _room_rectangles(scene)

    def clearance(delta):
        return min(_inside_reach(bounds, anchor, delta), _follow_clearance(b.model, b.data, anchor, delta, base))

    limit = clearance(offset)
    if scene and limit < 0.62:
        # Prefer the usual shoulder unless it is cramped. Look for a
        # side view before moving above the head in a very narrow corner.
        best = limit
        for back, across, height, penalty in (
            (1.25, -0.85, 0.38, 0.07),
            (0.40, 1.43, 0.54, 0.13),
            (0.40, -1.43, 0.54, 0.14),
            (0.18, 0.86, 0.83, 0.25),
            (0.18, -0.86, 0.83, 0.26),
            (-0.43, 1.22, 0.52, 0.30),
            (-0.43, -1.22, 0.52, 0.31),
        ):
            trial = -back * fwd + across * side + [0.0, 0.0, height]
            allowed = clearance(trial)
            if allowed - penalty > best:
                best, offset, limit = allowed - penalty, trial, allowed
            if best >= 0.90:
                break
    if history is not None:
        # A bounded trailing filter can be reconstructed by export preroll.
        # Never interpolate through an obstacle between two safe endpoints.
        history.append(offset)
        del history[:-8]
        smooth = np.mean(history, axis=0)
        if len(history) > 1 and np.linalg.norm(smooth - offset) > 1.0e-5:
            limit = clearance(smooth)
            offset = smooth
    reach = min(limit, reach + 0.125)
    eye = anchor + reach * offset
    return dict(
        pos=eye.tolist(), look_at=(head_pos + 0.5 * fwd - [0.0, 0.0, 0.35]).tolist(), fovy=72.0, name="follow"
    ), reach


def _follow_clearance(model, data, anchor, offset, robot_root=None):
    """Keep the lens on the robot side of the nearest surface."""
    import mujoco
    import numpy as np

    # A centre ray alone can pass through a gap in a door or wardrobe.
    side = np.array([-offset[1], offset[0], 0.0])
    side *= 0.18 / max(1e-9, np.linalg.norm(side))
    up = np.array([0.0, 0.0, 0.14])
    hit = np.empty(1, dtype=np.int32)
    fraction = 1.0
    for ray in (
        offset,
        offset + side,
        offset - side,
        offset + up,
        offset - up,
        offset + side + up,
        offset + side - up,
        offset - side + up,
        offset - side - up,
    ):
        length = np.linalg.norm(ray)
        if length < 1.0e-8:
            return 0.0
        direction = ray / length
        travelled, exclude = 0.0, -1
        # A raised wrist may cross the camera boom. Continue the ray
        # beyond robot links without ignoring a wall directly behind them.
        for _ in range(32):
            hit[0] = -1
            step = mujoco.mj_ray(model, data, anchor + direction * travelled, direction, None, 1, exclude, hit)
            if step < 0 or travelled + step >= length + 0.15:
                break
            travelled += step
            body = model.geom_bodyid[hit[0]]
            if robot_root is None or model.body_rootid[body] != robot_root:
                fraction = min(fraction, max(0.0, travelled - 0.15) / length)
                break
            exclude = body
            travelled += 1.0e-5
        else:
            fraction = min(fraction, max(0.0, travelled - 0.15) / length)
    return fraction


def _apply_pose(b, pose, t):
    import mujoco

    m, d = b.model, b.data
    d.time = t
    d.qpos[:] = pose[: m.nq]
    if m.nmocap:
        k = m.nq + 3 * m.nmocap
        d.mocap_pos[:] = pose[m.nq : k].reshape(-1, 3)
        d.mocap_quat[:] = pose[k:].reshape(-1, 4)
    # No contact search, solver, behavior execution or time integration.
    mujoco.mj_fwdKinematics(m, d)
    b.sim.advance(t)


def _lumen_frame(impl, b, current, size, name, stamp):
    """One lossless-in-time request. Bypass the online producer."""
    from robocare.render.agent_view import look_at_matrix
    from robocare.render.lumen import Capture
    from robocare.render.scene_inputs import screen_images

    if "mj_camera" in current:
        lens = impl.exp.camera(b.data, current["mj_camera"])
    else:
        axes = look_at_matrix(current["pos"], current["look_at"])
        lens = dict(pos=list(current["pos"]), mat=axes.ravel().tolist(), fovy=current["fovy"])
    # The caller owns the pose until readback finishes. Use the full offline
    # garment fit, even when the resident is only visible in a reflection.
    arrays = impl.exp.frame_arrays(b.data)
    return impl._draw(Capture(stamp, name, tuple(size), arrays, lens, screen_images(b.sim.visual_state)), raw=True)


def _meter_opening(draw):
    """Measure local luminance at one frozen pose, including opposing light changes."""
    from PIL import Image

    stable = 0
    previous = None
    for i in range(49):
        image = draw()
        tiles = image.convert("L").resize((8, 6), Image.Resampling.BOX).tobytes()
        change = [abs(a - b) for a, b in zip(tiles, previous)] if previous is not None else []
        # Local changes can cancel out. Conversely a small change across
        # every tile can still produce a visible fade over the next second.
        if (
            change
            and max(change) <= 4
            and sum(change) <= len(change)
            and abs(sum(tiles) - sum(previous)) <= len(tiles) // 4
        ):
            stable += 1
            if stable == 2:
                break
        else:
            stable = 0
        previous = tiles
    return image, i


def _render(b, poses, output, camera, view, sounds, end, device, temperature, video, renderer="lumen"):
    from PIL import Image, ImageDraw, ImageFont

    from robocare.physics import speed

    impl = b.images
    from robocare.render.lumen import LumenImages

    if not isinstance(impl, LumenImages):
        raise ValueError("Expected a Lumen renderer")
    impl.start(b)
    name, cam, size = _camera(b, camera, view)
    width, height = _canvas_size(b.robot, name, size)
    font = ImageFont.load_default(size=15)
    start = b.t
    count = video.resume if video else 0
    opening_reads = None
    speed.disable_sleep(b.model, b.data)
    visible = []
    pending = next(sounds, None)
    # Move in immediately when blocked and ease out over at most eight
    # frames. Replaying the segment warmup reconstructs the same reach.
    reach = 1.0
    history = []
    for i, pose in poses:
        # Start exposure metering at the first pose of the retained preroll.
        # A long export may have moved into another room since frame zero.
        # Restore the trailing direction filter before the eight-frame
        # reach recovery. Only the last eight poses need actual rendering.
        preroll = 15 if name == "follow" else 8
        if video and i < video.offset + video.resume - preroll:
            continue
        t = min(start + i / FPS, end)
        _apply_pose(b, pose, t)
        if temperature and temperature not in b.sim.temperatures:
            raise ValueError(f"Choose a temperature node from {sorted(b.sim.temperatures)}")
        # Already projected at capture time. Recomputing from the opening
        # would overwrite liquid, eye and device states with stale values.
        current = cam
        if name == "follow":
            current, reach = _follow(b, cam["mj_camera"], reach, history)
            if video and i < video.offset + video.resume - 8:
                continue
        if renderer == "lumen" and opening_reads is None:
            pixels, opening_reads = _meter_opening(lambda: _lumen_frame(impl, b, current, size, name, t))
        else:
            pixels = _lumen_frame(impl, b, current, size, name, t)
        actual = "vulkan"
        if pixels.size != size:
            raise ValueError("Unexpected renderer output")
        if video and i < video.offset + video.resume:
            continue
        frame = Image.new("RGB", (width, height + STRIP_HEIGHT), "#17232b")
        pixels = _upright(b.robot, name, pixels)
        frame.paste(pixels, ((width - pixels.width) // 2, (height - pixels.height) // 2))
        while pending and pending["t"] <= t + records.CLOCK_TOLERANCE_S:
            if pending["t"] >= t - 1.0:
                visible.append(pending)
            pending = next(sounds, None)
        visible = [s for s in visible if s["t"] >= t - 1.0]
        caption = "  ".join(dict.fromkeys(s["kind"] for s in visible))
        label = f"{t - start:.3f} s   |   {name}   |   Motion reconstruction"
        if temperature:
            label += f"   |   {temperature}  {b.sim.temperatures[temperature]:.1f} °C"
        if caption:
            label += "   |   Sound  " + caption
        ImageDraw.Draw(frame).text((12, height + 5), label, fill="white", font=font)
        if video is not None:
            video.write(frame.tobytes())
        else:
            with (output / f"{i:06d}.jpg").open("xb") as stream:
                frame.save(stream, "JPEG", quality=jpeg_quality(size), subsampling=0)
        count += 1
    if not count:
        raise ValueError("Empty preview")
    return dict(
        camera=name,
        actual_device=actual,
        frames=count,
        extra_opening_reads=opening_reads or 0,
        sensor_size=list(size),
        size=[width, height + STRIP_HEIGHT],
        camera_crop=[0, 0, width, height],
    )


def _encoder():
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


def _first_frame(seconds, motion):
    duration = motion["last_s"] - motion["first_s"]
    if not math.isfinite(seconds) or seconds < 0 or seconds > duration + 1e-9:
        raise ValueError(f"Choose a start time between 0 and {duration:.3f} seconds")
    return max(0, math.ceil((seconds - 1e-9) * FPS))


@contextlib.contextmanager
def _staged_output(destination):
    """Publish frames and their manifest together, leaving a failed export retryable."""
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "frames"
        staged.mkdir(mode=0o700)
        yield staged
        if os.path.lexists(destination):
            raise FileExistsError("Choose a new output directory")
        staged.rename(destination)


@functools.cache
def render_revision():
    # Include post-processing, bridge source, clips and captions in segment and
    # finished-video identities, independently of the simulation fingerprint.
    root = Path(__file__).resolve().parents[1]
    inputs = [Path(__file__).resolve(), root / "tools/video_segments.py"]
    inputs.extend(sorted((root / "src/robocare/render").glob("*.py")))
    inputs.extend(sorted((root / "src/robocare/resident").glob("*garment*.py")))
    inputs.append(root / "src/robocare/render/detail_maps.json")
    inputs.extend(root / "benchmark" / f for f in ("home/data/home.json", "s03/data/layout.json"))
    inputs.extend(root / "src/robocare/robots" / f for f in ("cameras.py", "tool_layer.py"))
    bridge = root / "accelerators/lumen/RoboCareRenderer"
    inputs.append(bridge / "RoboCareRenderer.uproject")
    for folder in ("Config", "Source"):
        inputs.extend(sorted(f for f in (bridge / folder).rglob("*") if f.is_file()))
    return fingerprint({p.relative_to(root).as_posix(): digest(p) for p in inputs})


def _request(recording_sha256, renderer, samples, camera, view, start, limit, temperature, compatible=False):
    if renderer == "path-tracing" and samples is None:
        samples = 32
    return dict(
        recording_sha256=recording_sha256,
        renderer=renderer,
        samples=samples,
        requested_camera=camera,
        view=list(map(float, view)) if view is not None else None,
        requested_start_s=float(start),
        limit=limit,
        temperature=temperature,
        fps=FPS,
        schema=4,
        render_revision=render_revision(),
        compatible=compatible,
    )


def verify_existing(
    output,
    *,
    recording_sha256,
    renderer="lumen",
    samples=None,
    camera=None,
    view=None,
    start=0.0,
    limit=None,
    temperature=None,
    compatible=False,
):
    """Reuse only a complete export of the same recording and view. Never overwrite a suspect result."""
    output = Path(output)
    if not os.path.lexists(output):
        return False
    request = _request(recording_sha256, renderer, samples, camera, view, start, limit, temperature, compatible)
    manifest = output / "preview.json"
    video = output / "review.mp4"
    try:
        if output.is_symlink() or any(p.is_symlink() or not p.is_file() for p in (manifest, video)):
            raise ValueError("missing or linked output")
        report = json.loads(manifest.read_bytes())
        if not isinstance(report, dict) or report.pop("export_sha256", None) != fingerprint(report):
            raise ValueError("missing or corrupt export metadata")
        if any(k not in report or report[k] != v for k, v in request.items()):
            raise ValueError("recording or render options changed")
        # Only a fully decoded export receives this receipt. Checking its bytes
        # again is much cheaper than decoding every previous movie in a suite.
        if (
            report.get("format") != "mp4"
            or report.get("video") != video.name
            or type(report.get("frames")) is not int
            or report["frames"] < 1
            or not video.stat().st_size
            or report.get("video_sha256") != digest(video)
        ):
            raise ValueError("missing or corrupt video")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot reuse {output} ({exc}). Move it aside before retrying.") from exc
    return True


def preview(
    folder,
    output,
    *,
    limit=None,
    camera=None,
    view=None,
    mp4=False,
    device=None,
    temperature=None,
    start=0.0,
    samples=None,
    renderer="lumen",
    compatible=False,
):
    if device is None:
        device = "auto"
    if renderer not in ("lumen", "path-tracing"):
        raise ValueError("Expected lumen or path-tracing")
    if renderer == "path-tracing":
        samples = 32 if samples is None else samples
        if device != "auto" or type(samples) is not int or not 2 <= samples <= 1024:
            raise ValueError("Path tracing requires --device auto and 2 to 1024 samples")
    if renderer == "lumen" and (samples is not None or device != "auto"):
        raise ValueError("Lumen uses Vulkan. Omit --samples and use --device auto.")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Expected a positive frame limit")
    if view is not None and (camera is not None or len(view) != 6 or not all(map(math.isfinite, view))):
        raise ValueError("Choose a camera or supply six finite view coordinates")
    if folder.is_symlink() or output.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Use a local recording and a separate output directory")
    if os.path.lexists(output):
        raise FileExistsError("Choose a new output directory")
    folder, output = folder.resolve(strict=True), output.absolute()
    inspected = _inspect(folder, compatible=compatible)
    timeline = inspected[2]
    offset = _first_frame(start, timeline["motion"])
    if temperature and temperature not in timeline.get("temperatures", ()):
        raise ValueError(f"Choose a temperature node from {timeline.get('temperatures', [])}")
    if renderer in ("lumen", "path-tracing"):
        from robocare.render.lumen import installation

        installation()
    encoder = _encoder() if mp4 else None
    sounds = (r for r in records.records(folder, "event") if r["type"] == "sound")
    # For an unpacked run the verified result receipt already binds every member.
    recording_sha256 = digest(folder if folder.is_file() else folder / records.RESULT)
    identity = _request(recording_sha256, renderer, samples, camera, view, start, limit, temperature, compatible)
    output.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as resources:
        parts = resources.enter_context(journal(output, identity)) if encoder else None
        staged = resources.enter_context(_staged_output(output))
        with tempfile.TemporaryDirectory(dir=staged.parent) as tmp, contextlib.chdir(tmp), contextlib.closing(sounds):
            b = _build(folder, inspected, device, samples, renderer)
            with contextlib.closing(b.sim), contextlib.closing(b.images):
                m = timeline["motion"]
                with _motion_stream(folder, b, m) as (steps, poses, sample_hz):
                    name, _, sensor_size = _camera(b, camera, view)
                    size = _canvas_size(b.robot, name, sensor_size)
                    expected = (steps + 49) // 50 + 1 - offset
                    if limit is not None:
                        expected = min(expected, limit)
                    video = None
                    if encoder:
                        video = Segments(encoder, parts, (size[0], size[1] + STRIP_HEIGHT), FPS, seconds=240)
                        video.offset = offset
                        if video.resume > expected:
                            raise ValueError("Unexpected video progress")
                    with contextlib.closing(video) if video else contextlib.nullcontext():
                        clip = itertools.islice(poses, offset, offset + expected)
                        result = _render(
                            b, clip, staged, camera, view, sounds, m["last_s"], device, temperature, video, renderer
                        )
                        if video:
                            video.finish(staged / "review.mp4", expected)
                            result.update(resumed_frames=video.resume, segments=len(video.parts))
        report = dict(
            identity,
            task=timeline["task"],
            episode=timeline["episode"],
            original_rgb=False,
            visual_timeline=True,
            device=device,
            sample_hz=sample_hz,
            format="mp4" if encoder else "jpeg",
            jpeg_quality=None if encoder else jpeg_quality(result["sensor_size"]),
            video="review.mp4" if encoder else None,
            recording_s=steps / 1000,
            first_frame=offset,
            start_s=min(steps / 1000, offset / FPS),
            recorded_sounds=timeline["sounds"],
            **result,
        )
        if encoder:
            report["video_sha256"] = digest(staged / report["video"])
            report["export_sha256"] = fingerprint(report)
        with (staged / "preview.json").open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    if video:
        video.cleanup()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path, help="New directory outside the recording")
    parser.add_argument("--compatible", action="store_true", help="Allow checked cross-build video review only")
    parser.add_argument("--renderer", choices=["lumen", "path-tracing"], default="lumen")
    parser.add_argument("--device", choices=("auto",), default=None)
    parser.add_argument(
        "--start", type=float, default=0.0, help="Skip rendering before this many seconds into the recording"
    )
    parser.add_argument("--limit", type=int, help="Render at most N frames")
    parser.add_argument("--samples", type=int, help="Offline path tracing samples (2-1024)")
    parser.add_argument("--temperature", help="Include one recorded temperature in the caption strip")
    parser.add_argument("--mp4", action="store_true", help="Stream to review.mp4 with FFmpeg and skip JPEG files")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--camera", help="Robot camera name, or follow for a third-person view")
    group.add_argument(
        "--view",
        nargs=6,
        type=float,
        metavar=("X", "Y", "Z", "TX", "TY", "TZ"),
        help="Camera and target positions in world coordinates, metres",
    )
    from robocare import paths

    paths.add_lumen_options(parser)
    args = parser.parse_args()
    paths.configure_lumen_inputs(args.lumen_assets, args.no_lumen_cache)
    os.environ["MUJOCO_GL"] = "disable"
    if args.device is None:
        args.device = "auto"
    try:
        print(
            json.dumps(
                preview(
                    args.recording,
                    args.output,
                    limit=args.limit,
                    camera=args.camera,
                    view=args.view,
                    mp4=args.mp4,
                    device=args.device,
                    temperature=args.temperature,
                    start=args.start,
                    samples=args.samples,
                    renderer=args.renderer,
                    compatible=args.compatible,
                )
            )
        )
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
