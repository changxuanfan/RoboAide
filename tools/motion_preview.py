"""Render 20 fps TIAGo head-camera JPEGs from trusted local v2 motion using CPU Cycles. See docs/motion-preview.md."""
import argparse
import contextlib
import hashlib
import io
import itertools
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roboaide.harness import motion_review

FPS = 20
CAMERA = 'head_front_camera'
CAMERA_SIZE = (854, 640)
STRIP_HEIGHT = 32
QUALITY = 85


def _poses(model, samples, opening, start, steps, *, hz=10):
    """Stream the half-open recording interval. Work in integer milliseconds at the input boundary."""
    import mujoco
    import numpy as np

    if hz not in (10, 20):
        raise ValueError('Unsupported capture frequency')
    period = 1000 // int(hz)
    samples = iter(samples)
    first, left = next(samples, (None, None))
    if (model.nmocap or first is None or abs(first - start) > 1e-6 or steps <= 0
            or not np.array_equal(left, opening.astype('<f4'))):
        raise ValueError('Missing or mismatched compact opening pose')
    mujoco.mj_normalizeQuat(model, left)
    delta = None if hz == FPS else np.empty(model.nv)
    frame = previous = 0
    for timestamp, right in samples:
        tick = min(previous + period, steps)
        if previous >= steps or abs(timestamp - start - tick / 1000) > 1e-6:
            raise ValueError('Unexpected sample timestamp')
        mujoco.mj_normalizeQuat(model, right)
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


def _graded(source):
    """Inspect a finished, trusted compact run in place, without extracting its workspace."""
    from roboaide.harness import offline, records, runner
    from roboaide.harness.task import Task

    result = records.read_result(source)
    m = records.read_json_member(source, records.MANIFEST)
    runner.verify_runtime(m)
    if (not records.minimal(m) or result['state'] != 'finished' or m.get('capture_only')
            or m['records']['motion'] != 'compact' or m['host']['python'] != platform.python_version()
            or m['host']['mujoco'] != runner._mujoco_version()
            or m['code']['tree_sha'] != runner.code_version()['tree_sha']):
        raise ValueError('Expected a finished minimal run with the matching engine and source')
    for name in (records.LOG, records.MANIFEST, records.MOTION):
        with records._open_member(source, name) as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
            if result['files'][name] != dict(bytes=f.tell(), sha256=digest):
                raise ValueError(f'Changed recording member {name}')
    episode, task_id = m['randomization']['episode'], m['task']['calibration']
    task = Task(offline._task_path(task_id, episode))
    if (task.id != m['task']['id'] or task.scene != m['scene']['id']
            or task.hashes()['task'] != m['task']['hashes']['task']
            or runner.realize(task, episode) != m['randomization']):
        raise ValueError('Mismatched task or opening')
    start, = [r for r in records.records(str(source), 'note') if r['what'] == 'start']
    receipt = dict(files=result['files'], steps=records.outcome(result)['perf']['steps'])
    return m, start, receipt, task


class _VisualPlayback:
    """Substitute only recorded display channels, retaining the live scene interface."""
    def __init__(self, sim, source):
        self._sim = sim
        self._events = records_iter = self._read(source)
        self._next = next(records_iter, None)
        self.visual_state = sim.visual_state

    @staticmethod
    def _read(source):
        from roboaide.harness import records
        yield from records.records(str(source), 'visual')

    def __getattr__(self, key):
        return getattr(self._sim, key)

    def advance(self, t):
        while self._next is not None and self._next['t'] <= t + 1e-9:
            self.visual_state = self._next['state']
            self._next = next(self._events, None)


def _build_graded(source, inspected):
    from roboaide.harness import runner
    m, note, receipt, task = inspected
    options = m['scene']['options']
    if (task.scene not in ('s02', 's06', 'home') or options['robot'] != 'tiago_dual'
            or not receipt['steps'] or runner.assets_digest() != note['assets_digest']):
        raise ValueError('Expected supported TIAGo motion and matching assets')
    runner.fetch.require_robot_sources(['tiago_dual'])
    options = dict(options, images='blender', render_device='cpu', render_cache=None)
    b, draw = runner.build_backend(task, m['randomization'], options, deferred=m.get('grading') == 'offline')
    if hasattr(b, 'play_opening'):
        b.play_opening()
    if (b.model.nmocap or b.info['standin_robot'] or draw != note['randomization']
            or runner.fingerprint(b.model) != note['model_fingerprint']):
        raise ValueError('Recording and reconstructed opening differ')
    b.sim = _VisualPlayback(b.sim, source)
    return b, receipt


def _build(folder):
    from roboaide.harness import offline, offline_grade, runner
    from roboaide.harness.task import Task

    # Reuse the local replay gates (runtime, catalog, code, asset and log checks), not its action loop or grader.
    manifest, note, _, receipt = offline_grade._read_recording(folder)
    scene = manifest['scene']
    if (scene['id'] not in ('s02', 's06', 'home') or scene['options'].get('robot') != 'tiago_dual'
            or manifest['motion_index']['nmocap'] or not receipt['steps']):
        raise ValueError('Expected nonempty TIAGo Dual motion without mocap in S02, S06 or HOME')
    task = Task(offline._task_path(manifest['task']['calibration'], manifest['randomization']['episode']))
    runner.fetch.require_robot_sources(['tiago_dual'])
    options = dict(scene['options'], images='blender', render_device='cpu')
    b, draw = runner.build_backend(task, manifest['randomization'], options, capture_only=True)
    # Only the requested rendering backend may differ from the capture opening.
    expected = dict(note['scene'], images='blender')
    if (not b.capture_only or b.info['standin_robot'] or not offline_grade._same(expected, b.info)
            or not offline_grade._same(draw, note['randomization']) or len(b.obs_keys()) != note['obs_keys']
            or runner.fingerprint(b.model) != note['model_fingerprint'] or runner.assets_digest() != note['assets_digest']
            or not offline_grade._same(motion_review.build_index(b.model), manifest['motion_index'])):
        raise ValueError('Recording and reconstructed opening differ')
    return b, receipt


def _render(b, poses, output):
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    from roboaide.harness.observe import BlenderImages
    from roboaide.physics import speed

    if not isinstance(b.images, BlenderImages) or b.scene_look['machine']['device'] != 'cpu':
        raise ValueError('Expected CPU Cycles')
    cam = dict(mj_camera=b.robot.cameras()[CAMERA])
    if b.robot.colour_size(CAMERA) != CAMERA_SIZE:
        raise ValueError('Unexpected TIAGo head camera resolution')
    width, height = CAMERA_SIZE
    font = ImageFont.load_default(size=16)
    start = b.t
    count = 0
    for i, pose in poses:
        if not i:
            speed.disable_sleep(b.model, b.data)
        b.data.time = start + i / FPS
        b.data.qpos[:] = pose
        mujoco.mj_fwdPosition(b.model, b.data)
        if isinstance(getattr(b, "sim", None), _VisualPlayback):
            b.sim.advance(b.data.time)
        jpeg = b.images.render(b, cam, CAMERA_SIZE)
        if b.images.impl.av.br.startup_stat['device'] != 'CPU' or b.images.unresolved():
            raise RuntimeError('Expected CPU Cycles with resolved visual targets')
        with Image.open(io.BytesIO(jpeg)) as im:
            if im.format != 'JPEG' or im.size != CAMERA_SIZE:
                raise ValueError('Unexpected renderer output')
            frame = Image.new('RGB', (width, height + STRIP_HEIGHT), '#17232b')
            frame.paste(im)
        text = f'TIAGo head  |  Cycles materials  |  Reconstructed, not recorded RGB  |  {i / FPS:.3f} s'
        ImageDraw.Draw(frame).text((12, height + 5), text, fill='white', font=font)
        with (output / f'{i:06d}.jpg').open('xb') as stream:
            frame.save(stream, 'JPEG', quality=QUALITY)
        count += 1
    if not count:
        raise ValueError('Empty preview')
    return count


def preview(folder, output, *, limit=None):
    if limit is not None and limit < 1:
        raise ValueError('Expected a positive frame limit')
    if folder.is_symlink() or output.resolve().is_relative_to(folder.resolve()):
        raise ValueError('Use a local recording and a separate output directory')
    if os.path.lexists(output):
        raise FileExistsError('Choose a new output directory')
    folder, output = folder.resolve(strict=True), output.absolute()
    graded = folder.is_file() or (folder / 'result.json').is_file()
    if graded:
        inspected = _graded(folder)
        m = inspected[0]
        review = dict(task=m['task']['calibration'], episode=m['randomization']['episode'])
    else:
        review = motion_review.review_recording(folder)
    from roboaide.harness import observe, offline_grade, records

    observe.require_blender()
    # Redirect incidental engine logs away from the recording. No run writer is created.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp, contextlib.chdir(tmp):
        b, receipt = _build_graded(folder, inspected) if graded else _build(folder)
        with contextlib.closing(b.images):
            header, samples = records.read_motion(str(folder))
            with contextlib.closing(samples):
                review['sample_hz'] = header['fps']
                poses = _poses(b.model, samples, b.motion_vector(), b.t, receipt['steps'], hz=header['fps'])
                output.mkdir(mode=0o700)
                count = _render(b, itertools.islice(poses, limit), output)
    if not graded:
        offline_grade._read(folder, records.MOTION, seal=receipt['files'])
    width, height = CAMERA_SIZE
    report = dict(mode='diagnostic', task=review['task'], episode=review['episode'], graded=False,
                  original_rgb=False, visual_timeline=graded, renderer='cycles', device='cpu', camera=CAMERA,
                  motion_sha256=receipt['files'][records.MOTION]['sha256'], recording_s=receipt['steps'] / 1000,
                  sample_hz=review['sample_hz'], fps=FPS, frames=count, format='jpeg', jpeg_quality=QUALITY,
                  size=(width, height + STRIP_HEIGHT), camera_crop=(0, 0, width, height))
    with (output / 'preview.json').open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('recording', type=Path)
    parser.add_argument('output', type=Path, help='New directory outside the recording')
    parser.add_argument('--renderer', choices=['cycles'], default='cycles', help='CPU Cycles only; no fallback')
    parser.add_argument('--limit', type=int, help='Render only the first N display frames')
    parser.add_argument('--fast-devices', action='store_true', help='match an accelerated recording')
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='', MUJOCO_GL='disable')
    try:
        from roboaide.acceleration import fast_devices
        with fast_devices() if args.fast_devices else contextlib.nullcontext():
            print(json.dumps(preview(args.recording, args.output, limit=args.limit)))
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
