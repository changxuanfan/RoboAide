"""Render 30 Hz TIAGo head-camera JPEGs from trusted local v2 motion using CPU Cycles. See docs/motion-preview.md."""
import argparse
import contextlib
import io
import itertools
import json
import os
import sys
import tempfile
from pathlib import Path

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roboaide.harness import motion_review

FPS = 30
CAMERA = 'head_front_camera'
CAMERA_SIZE = (854, 640)
STRIP_HEIGHT = 32
QUALITY = 85


def _poses(model, samples, opening, start, steps):
    """Stream the half-open recording interval. Work in integer milliseconds at the input boundary."""
    import mujoco
    import numpy as np

    samples = iter(samples)
    first, left = next(samples, (None, None))
    if (model.nmocap or first is None or abs(first - start) > 1e-6 or steps <= 0
            or not np.array_equal(left, opening.astype('<f4'))):
        raise ValueError('Missing or mismatched compact opening pose')
    mujoco.mj_normalizeQuat(model, left)
    delta = np.empty(model.nv)
    frame = previous = 0
    for timestamp, right in samples:
        tick = min(previous + 100, steps)
        if previous >= steps or abs(timestamp - start - tick / 1000) > 1e-6:
            raise ValueError('Unexpected sample timestamp')
        mujoco.mj_normalizeQuat(model, right)
        # Free and ball joints use a relative rotation, not linear quaternion components.
        mujoco.mj_differentiatePos(model, delta, 1., left, right)
        while frame * 1000 < tick * FPS:
            fraction = (frame * 1000 - previous * FPS) / ((tick - previous) * FPS)
            pose = left.copy()
            mujoco.mj_integratePos(model, pose, delta, fraction)
            yield frame, pose
            frame += 1
        previous, left = tick, right
    if previous != steps:
        raise ValueError('Incomplete motion stream')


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
    review = motion_review.review_recording(folder)  # Check the entire stream even with --limit.
    from roboaide.harness import observe, offline_grade, records

    observe.require_blender()
    # Redirect incidental engine logs away from the recording. No run writer is created.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp, contextlib.chdir(tmp):
        b, receipt = _build(folder)
        with contextlib.closing(b.images):
            _, samples = records.read_motion(str(folder))
            with contextlib.closing(samples):
                poses = _poses(b.model, samples, b.motion_vector(), b.t, receipt['steps'])
                output.mkdir(mode=0o700)
                count = _render(b, itertools.islice(poses, limit), output)
    offline_grade._read(folder, records.MOTION, seal=receipt['files'])
    width, height = CAMERA_SIZE
    report = dict(mode='diagnostic', task=review['task'], episode=review['episode'], graded=False,
                  original_rgb=False, visual_timeline=False, renderer='cycles', device='cpu', camera=CAMERA,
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
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='', MUJOCO_GL='disable')
    try:
        print(json.dumps(preview(args.recording, args.output, limit=args.limit)))
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
