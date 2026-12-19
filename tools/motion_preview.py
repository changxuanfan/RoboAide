"""Render 20 fps Motion with Unreal, or explicitly select legacy Cycles."""
import argparse
import contextlib
import io
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roboaide.harness import records, review
from tools.video_segments import Segments, journal

FPS = 20
STRIP_HEIGHT = 32
QUALITY = 85


def _poses(model, samples, opening, start, steps, *, hz=10, terminal=False):
    """Stream poses on the display grid. Include the exact final pose for human review."""
    import mujoco
    import numpy as np

    if hz not in (10, 20) or (model.nmocap and hz != FPS):
        raise ValueError('Unsupported capture frequency')
    period = 1000 // int(hz)
    samples = iter(samples)
    first, left = next(samples, (None, None))
    if (first is None or left is None or not records.matches_tick(first, start, 0) or steps < 0
            or not np.array_equal(left, opening.astype('<f4'))):
        raise ValueError('Missing or mismatched compact opening pose')
    mujoco.mj_normalizeQuat(model, left[:model.nq])
    delta = None if hz == FPS else np.empty(model.nv)
    frame = previous = 0
    for timestamp, right in samples:
        tick = min(previous + period, steps)
        if previous >= steps or not records.matches_tick(timestamp, start, tick):
            raise ValueError('Unexpected sample timestamp')
        mujoco.mj_normalizeQuat(model, right[:model.nq])
        yield frame, left.copy()
        frame += 1
        if frame * 1000 < tick * FPS:
            # Legacy 10 Hz input. Interpolate rotations in joint space.
            mujoco.mj_differentiatePos(model, delta, 1., left, right)
            fraction = (frame * 1000 - previous * FPS) / ((tick - previous) * FPS)
            pose = left.copy()
            mujoco.mj_integratePos(model, pose, delta, fraction)
            yield frame, pose
            frame += 1
        previous, left = tick, right
    if previous != steps:
        raise ValueError('Incomplete motion stream')
    if terminal:
        yield frame, left.copy()


def _inspect(source):
    """Verify data identity before importing a scene or opening a renderer."""
    from roboaide import acceleration
    from roboaide.harness import offline, runner
    from roboaide.harness.task import Task

    if not source.is_file() and not (source / records.RESULT).is_file():
        raise ValueError('Expected a completed recording')
    timeline = review.inspect(source)
    m = records.read_json_member(source, records.MANIFEST)
    acceleration.configure(m['runtime']['engine'])
    runner.verify_runtime(m)
    task, episode = offline._opening(timeline['task'], timeline['episode'])
    task = Task(task)
    if (task.id != m['task']['id'] or task.scene != m['scene']['id']
            or task.hashes()['task'] != m['task']['hashes']['task']
            or runner.realize(task, episode) != m['randomization']):
        raise ValueError('Mismatched task or opening')
    start, = [r for r in records.records(source, 'note') if r['what'] == 'start']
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
        from roboaide.harness import records
        yield from records.records(str(source), 'visual')

    def __getattr__(self, key):
        return getattr(self._sim, key)

    def advance(self, t):
        while self._next is not None and self._next['t'] <= t + records.CLOCK_TOLERANCE_S:
            state = self._next['state']
            self.visual_state = {k: v for k, v in state.items() if not k.startswith('temperature:')}
            self.temperatures = {k.removeprefix('temperature:'): v for k, v in state.items() if k.startswith('temperature:')}
            self._next = next(self._events, None)


def _build(source, inspected, device, cache=None, samples=None, renderer="lumen"):
    from roboaide.harness import runner

    m, note, timeline, task = inspected
    if runner.assets_digest() != note['assets_digest']:
        raise ValueError('Scene assets differ from the recording')
    options = dict(m['scene']['options'], images='blender' if renderer == "cycles" else 'lumen',
                   render_device=device, render_cache=cache if renderer == "cycles" else None)
    options.pop("realtime", None)
    if renderer != "cycles":
        options.pop("rgb_samples", None)
    if renderer == "cycles" and samples is not None:
        options["rgb_samples"] = samples
    runner.fetch.require_robot_sources([options['robot']])
    warm = runner.prewarm_images if renderer == "lumen" else None
    b, draw = runner.build_backend(task, m['randomization'], options, before_settle=warm)
    try:
        if renderer == "path-tracing":
            b.images.path_samples = samples
        if hasattr(b, 'play_opening'):
            b.play_opening()
        if (b.info.get('standin_robot') or draw != note['randomization']
                or runner.fingerprint(b.model) != note['model_fingerprint']):
            raise ValueError('Recording and reconstructed opening differ')
        b.sim = _VisualPlayback(b.sim, source)
        return b
    except Exception:
        b.images.close()
        raise


def prepare_lumen(recording, cache_gib=64):
    """Compile the opening referenced by a sealed archive without replaying its actions."""
    source = recording.resolve(strict=True)
    inspected = _inspect(source)
    backend = _build(source, inspected, "auto", renderer="lumen")
    with contextlib.closing(backend.images) as renderer:
        renderer.allow_build = True
        renderer.cache_gib = cache_gib
        _, camera, size = _camera(backend, None, None)
        renderer.prime(backend, camera, size)
        print("Prepared", renderer.pack)


def _camera(b, camera, view):
    if view:
        pos, target = view[:3], view[3:]
        if list(pos) == list(target):
            raise ValueError('The camera and its target must differ')
        return 'external', dict(pos=pos, look_at=target, fovy=60.), (960, 540)
    cameras = b.robot.cameras()
    name = camera or next((k for k in cameras if 'head' in k), next(iter(cameras), None))
    if name == "follow":
        head = next((k for k in cameras if "head" in k), next(iter(cameras)))
        return name, dict(mj_camera=cameras[head]), (960, 540)
    if name not in cameras:
        raise ValueError(f'Choose one of {list(cameras)} or use --view')
    return name, dict(mj_camera=cameras[name]), b.robot.colour_size(name)


def _follow(b, head):
    """Keep a fixed three-quarter offset in the robot base frame, independent of camera tilt."""
    import numpy as np
    camera = b.model.camera(head).id
    base = b.model.body_rootid[b.model.cam_bodyid[camera]]
    if not base:
        raise ValueError("Following a world-fixed camera is unsupported")
    axes = b.data.xmat[base].reshape(3, 3)
    yaw = math.atan2(axes[1, 0], axes[0, 0])
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0.])
    side = np.array([-fwd[1], fwd[0], 0.])
    head_pos = b.data.cam_xpos[camera]
    return dict(pos=(head_pos - 1.25*fwd + .85*side + [0., 0., .6]).tolist(),
                look_at=(head_pos + .5*fwd - [0., 0., .35]).tolist(), fovy=72., name="follow")


def _apply_pose(b, pose, t):
    import mujoco

    m, d = b.model, b.data
    d.time = t
    d.qpos[:] = pose[:m.nq]
    if m.nmocap:
        k = m.nq + 3*m.nmocap
        d.mocap_pos[:] = pose[m.nq:k].reshape(-1, 3)
        d.mocap_quat[:] = pose[k:].reshape(-1, 4)
    # No contact search, solver, behavior execution or time integration.
    mujoco.mj_fwdKinematics(m, d)
    b.sim.advance(t)


def _lumen_frame(impl, b, current, size, name, stamp):
    """One lossless-in-time request. Bypass the online producer."""
    from roboaide.render.agent_view import look_at_matrix
    from roboaide.render.lumen import Capture
    from roboaide.render.scene_inputs import screen_images

    if "mj_camera" in current:
        lens = impl.exp.camera(b.data, current["mj_camera"])
    else:
        axes = look_at_matrix(current["pos"], current["look_at"])
        lens = dict(pos=list(current["pos"]), mat=axes.ravel().tolist(), fovy=current["fovy"])
    # The caller owns the pose until readback finishes. Use the full offline
    # garment fit, even when the resident is only visible in a reflection.
    arrays = impl.exp.frame_arrays(b.data)
    return impl._draw(Capture(stamp, name, tuple(size), arrays, lens, screen_images(b.sim.visual_state)), raw=True)


def _render(b, poses, output, camera, view, sounds, end, device, temperature, video, renderer="lumen"):
    from PIL import Image, ImageDraw, ImageFont

    from roboaide.physics import speed

    impl = b.images
    if renderer in ("lumen", "path-tracing"):
        from roboaide.render.lumen import LumenImages
        if not isinstance(impl, LumenImages):
            raise ValueError("Expected a Lumen renderer")
        impl.start(b)
    else:
        from roboaide.harness.observe import BlenderImages
        from roboaide.render.agent_view import BlenderImages as Direct
        if isinstance(impl, BlenderImages):
            impl = impl._impl()
        if not isinstance(impl, Direct):
            raise ValueError('Expected a Cycles renderer')
    name, cam, size = _camera(b, camera, view)
    width, height = size
    font = ImageFont.load_default(size=15)
    start = b.t
    count = video.resume if video else 0
    speed.disable_sleep(b.model, b.data)
    visible = []
    pending = next(sounds, None)
    for i, pose in poses:
        # Re-meter the opening and rebuild recent temporal history after a restart.
        # Skip the rest of the committed prefix without submitting any render work.
        if video and video.offset < i < video.offset + video.resume - 8:
            continue
        t = min(start + i / FPS, end)
        _apply_pose(b, pose, t)
        if temperature and temperature not in b.sim.temperatures:
            raise ValueError(f'Choose a temperature node from {sorted(b.sim.temperatures)}')
        # Already projected at capture time. Recomputing from the opening
        # would overwrite liquid, eye and device states with stale values.
        current = _follow(b, cam["mj_camera"]) if name == "follow" else cam
        if renderer in ("lumen", "path-tracing"):
            pixels = _lumen_frame(impl, b, current, size, name, t)
            actual = "vulkan"
        else:
            av = impl._view(b)
            # Use the Blender display transform, without a lossy JPEG intermediate.
            png = av.render_many(b.data, [current], size, state=b.sim.visual_state, settings={"lossless_video": True})[0]
            with Image.open(io.BytesIO(png)) as im:
                if im.format != "PNG":
                    raise ValueError("Expected lossless Cycles output")
                pixels = im.convert("RGB")
            unresolved = (av.br.last_stat or {}).get('unresolved', ())
            actual = av.br.startup_stat['device'].lower()
            if actual != device and device != 'auto':
                raise RuntimeError(f'Requested {device} but Cycles selected {actual}')
            if unresolved:
                raise RuntimeError(f'Unresolved display channels {unresolved}')
        if pixels.size != size:
            raise ValueError("Unexpected renderer output")
        if video and i < video.offset + video.resume:
            continue
        frame = Image.new("RGB", (width, height + STRIP_HEIGHT), '#17232b')
        frame.paste(pixels)
        while pending and pending['t'] <= t + records.CLOCK_TOLERANCE_S:
            if pending["t"] >= t - 1.:
                visible.append(pending)
            pending = next(sounds, None)
        visible = [s for s in visible if s['t'] >= t - 1.]
        caption = '  '.join(dict.fromkeys(s['kind'] for s in visible))
        label = f'{t - start:.3f} s   |   {name}   |   Motion reconstruction'
        if temperature:
            label += f'   |   {temperature}  {b.sim.temperatures[temperature]:.1f} °C'
        if caption:
            label += '   |   Sound  ' + caption
        ImageDraw.Draw(frame).text((12, height + 5), label, fill='white', font=font)
        if video is not None:
            video.write(frame.tobytes())
        else:
            with (output / f'{i:06d}.jpg').open('xb') as stream:
                frame.save(stream, 'JPEG', quality=QUALITY)
        count += 1
    if not count:
        raise ValueError('Empty preview')
    return dict(camera=name, actual_device=actual, frames=count, size=[width, height + STRIP_HEIGHT], camera_crop=[0, 0, width, height])


def _encoder():
    binary = shutil.which('ffmpeg')
    if binary:
        return binary
    from imageio_ffmpeg import get_ffmpeg_exe
    return get_ffmpeg_exe()


def _first_frame(seconds, motion):
    duration = motion['last_s'] - motion['first_s']
    if not math.isfinite(seconds) or seconds < 0 or seconds > duration + 1e-9:
        raise ValueError(f'Choose a start time between 0 and {duration:.3f} seconds')
    return max(0, math.ceil((seconds - 1e-9) * FPS))


@contextlib.contextmanager
def _staged_output(destination):
    """Publish frames and their manifest together, leaving a failed export retryable."""
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / 'frames'
        staged.mkdir(mode=0o700)
        yield staged
        if os.path.lexists(destination):
            raise FileExistsError('Choose a new output directory')
        staged.rename(destination)


def preview(folder, output, *, limit=None, camera=None, view=None, mp4=False, device=None,
            temperature=None, start=0., samples=None, cache=None, renderer="lumen"):
    if device is None:
        device = "cpu" if renderer == "cycles" else "auto"
    if renderer not in ("lumen", "cycles", "path-tracing"):
        raise ValueError("Expected lumen, path-tracing or cycles")
    if renderer == "path-tracing":
        samples = 32 if samples is None else samples
        if device != "auto" or type(samples) is not int or not 2 <= samples <= 1024:
            raise ValueError("Path tracing requires --device auto and 2 to 1024 samples")
    if renderer == "lumen" and (samples is not None or device != "auto"):
        raise ValueError("Lumen uses Vulkan. Omit Cycles samples and use --device auto.")
    if renderer == "cycles" and samples is not None and (type(samples) is not int or not 1 <= samples <= 6):
        raise ValueError("Use 1 to 6 Cycles samples")
    if cache:
        cache = str(Path(cache).resolve())
    if device not in ('auto', 'cpu', 'optix', 'cuda'):
        raise ValueError('Unsupported Cycles device')
    if limit is not None and limit < 1:
        raise ValueError('Expected a positive frame limit')
    if folder.is_symlink() or output.resolve().is_relative_to(folder.resolve()):
        raise ValueError('Use a local recording and a separate output directory')
    if os.path.lexists(output):
        raise FileExistsError('Choose a new output directory')
    folder, output = folder.resolve(strict=True), output.absolute()
    inspected = _inspect(folder)
    timeline = inspected[2]
    offset = _first_frame(start, timeline["motion"])
    if temperature and temperature not in timeline.get('temperatures', ()):
        raise ValueError(f"Choose a temperature node from {timeline.get('temperatures', [])}")
    if renderer in ("lumen", "path-tracing"):
        from roboaide.render.lumen import installation
        installation()
    encoder = _encoder() if mp4 else None
    if renderer == "cycles":
        from roboaide.harness import observe
        observe.require_blender()
    sounds = (r for r in records.records(folder, 'event') if r['type'] == 'sound')
    identity = dict(files=records.read_result(folder)["files"], renderer=renderer, camera=camera,
                    view=view, offset=offset, limit=limit, device=device, samples=samples,
                    temperature=temperature, fps=FPS, schema=1)
    with contextlib.ExitStack() as resources:
        parts = resources.enter_context(journal(output, identity)) if encoder else None
        staged = resources.enter_context(_staged_output(output))
        with tempfile.TemporaryDirectory(dir=staged.parent) as tmp, contextlib.chdir(tmp), contextlib.closing(sounds):
            b = _build(folder, inspected, device, cache, samples, renderer)
            with contextlib.closing(b.images):
                header, poses_iter = records.read_motion(folder)
                with contextlib.closing(poses_iter):
                    m = timeline['motion']
                    steps = round((m['last_s'] - m['first_s'])*1000)
                    poses = _poses(b.model, poses_iter, b.motion_vector(), b.t, steps, hz=header['fps'], terminal=True)
                    size = _camera(b, camera, view)[2]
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
                        result = _render(b, clip, staged, camera, view, sounds,
                                         m['last_s'], device, temperature, video, renderer)
                        if video:
                            video.finish(staged / 'review.mp4', expected)
                            result.update(resumed_frames=video.resume, segments=len(video.parts))
        report = dict(task=timeline['task'], episode=timeline['episode'], original_rgb=False,
                      visual_timeline=True, renderer=renderer, device=device,
                      samples=None if renderer == 'lumen' else samples or inspected[0]['scene']['options'].get('rgb_samples', 6),
                      sample_hz=header['fps'],
                      fps=FPS, format='mp4' if encoder else 'jpeg', temperature=temperature,
                      jpeg_quality=None if encoder else QUALITY, video='review.mp4' if encoder else None,
                      recording_s=steps/1000, first_frame=offset, start_s=min(steps/1000, offset/FPS),
                      recorded_sounds=timeline['sounds'], view=view, **result)
        with (staged / 'preview.json').open('x', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
    if video:
        video.cleanup()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('recording', type=Path)
    parser.add_argument('output', type=Path, help='New directory outside the recording')
    parser.add_argument('--renderer', choices=['lumen', 'path-tracing', 'cycles'], default='lumen')
    parser.add_argument('--device', choices=('auto', 'cpu', 'optix', 'cuda'), default=None)
    parser.add_argument('--start', type=float, default=0., help='Skip rendering before this many seconds into the recording')
    parser.add_argument('--limit', type=int, help='Render at most N frames')
    parser.add_argument('--samples', type=int, help='Offline path tracing samples (2-1024) or legacy Cycles samples (1-6)')
    parser.add_argument('--cache', help='Local Blender asset library directory for repeated exports')
    parser.add_argument('--temperature', help='Include one recorded temperature in the caption strip')
    parser.add_argument('--mp4', action='store_true', help='Stream to review.mp4 with FFmpeg and skip JPEG files')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--camera', help='Robot camera name, or follow for a third-person view')
    group.add_argument('--view', nargs=6, type=float, metavar=('X', 'Y', 'Z', 'TX', 'TY', 'TZ'),
                       help='Camera and target positions in world coordinates, metres')
    from roboaide import paths
    paths.add_lumen_options(parser)
    args = parser.parse_args()
    paths.configure_lumen_inputs(args.lumen_assets, args.no_lumen_cache)
    os.environ['MUJOCO_GL'] = 'disable'
    if args.device is None:
        args.device = 'cpu' if args.renderer == 'cycles' else 'auto'
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    try:
        print(json.dumps(preview(args.recording, args.output, limit=args.limit, camera=args.camera,
                                 view=args.view, mp4=args.mp4, device=args.device, temperature=args.temperature, start=args.start,
                                 samples=args.samples, cache=args.cache, renderer=args.renderer)))
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
