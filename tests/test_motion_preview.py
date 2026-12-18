"""Tiny local compact data. No assets, scene construction, GPU, Blender or grading."""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from tools import motion_preview as preview


class PreviewPaths(unittest.TestCase):
    def test_graded_visual_changes_are_applied_at_original_times(self):
        sim = NS(visual_state={}, fields={'liquid': 'unchanged'})
        rows = iter([{'t': .72, 'state': {'lamp': True}}, {'t': .92, 'state': {'lamp': False}}])
        with patch.object(preview._VisualPlayback, '_read', return_value=rows):
            playback = preview._VisualPlayback(sim, 'unused')
        self.assertEqual(playback.visual_state, {})
        playback.advance(.72)
        self.assertTrue(playback.visual_state['lamp'])
        playback.advance(.919)
        self.assertTrue(playback.visual_state['lamp'])
        playback.advance(.92)
        self.assertFalse(playback.visual_state['lamp'])
        self.assertIs(playback.fields, sim.fields)
        self.assertEqual(sim.visual_state, {})


    def test_no_overwrite_or_output_inside_recording(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = root / 'input'
        folder.mkdir()
        alias = root / 'alias'
        alias.symlink_to(folder, target_is_directory=True)
        for out in (root, folder, folder / 'frames', alias / 'frames'):
            with self.subTest(out=out), self.assertRaises((FileExistsError, ValueError)):
                preview.preview(folder, out)
        self.assertFalse(list(folder.iterdir()))

    def test_cli_rejects_invalid_modes_and_inputs(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder, out = root / 'input', root / 'frames'
        folder.mkdir()
        self.enterContext(patch.dict(os.environ))
        for options, reason in [(['--renderer', 'proxy'], 'invalid choice'), (['--mp4'], 'unrecognized'),
                                (['--limit', '0'], 'positive'), (['--renderer', 'cycles'], 'recording')]:
            error = io.StringIO()
            with self.subTest(options=options), patch.object(sys, 'stderr', error), \
                    patch.object(sys, 'argv', ['preview', str(folder), str(out), *options]):
                with self.assertRaises(SystemExit) as exc:
                    preview.main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(reason, error.getvalue())
                self.assertFalse(out.exists())

    def test_cli_limit_and_json(self):
        args = ['preview', 'input', 'frames', '--renderer', 'cycles', '--limit', '7']
        self.enterContext(patch.dict(os.environ))
        self.enterContext(patch.object(sys, 'argv', args))
        stdout = self.enterContext(patch.object(sys, 'stdout', io.StringIO()))
        with patch.object(preview, 'preview', return_value={'frames': 7}) as render:
            preview.main()
        render.assert_called_once_with(Path('input'), Path('frames'), limit=7)
        self.assertEqual(json.loads(stdout.getvalue()), {'frames': 7})


class Preview(unittest.TestCase):
    def setUp(self):
        try:
            import mujoco
            import numpy as np
            from PIL import Image
        except ImportError:
            self.skipTest('Requires MuJoCo, NumPy and Pillow')
        self.np = np
        self.model = mujoco.MjModel.from_xml_string('''<mujoco><option timestep="0.001"/><worldbody>
            <body name="base"><freejoint/><geom size=".1"/><camera name="head"/></body></worldbody></mujoco>''')
        self.data = mujoco.MjData(self.model)
        self.left = np.array([0., 0., 0., 1., 0., 0., 0.])
        self.right = np.array([.1, 0., 0., -.5, 0., 0., -np.sqrt(.75)])
        self.final = np.array([.145, 0., 0., .5, 0., 0., np.sqrt(.75)])
        self.samples = [(.72, self.left), (.82, self.right), (.865, self.final)]
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / 'preview'
        self.image = Image

    def test_partial_interval_quaternion_and_streaming(self):
        it = iter(self.samples)
        gen = preview._poses(self.model, it, self.left, .72, 145)
        self.assertEqual(next(gen)[0], 0)
        self.assertEqual(it.__length_hint__(), 1)
        rest = list(gen)
        self.assertEqual([i for i, _ in rest], [1, 2])
        for i, pose in rest:
            self.assertAlmostEqual(pose[0], i / 20)
            self.assertAlmostEqual(self.np.linalg.norm(pose[3:]), 1.)
            self.assertAlmostEqual(abs(pose[3]), self.np.cos(i * self.np.pi / 6))
        self.assertEqual(len(list(preview._poses(self.model, self.samples[:2], self.left, .72, 100))), 2)

    def test_native_rate_uses_recorded_poses(self):
        import mujoco
        samples = [(.72, self.left), (.77, self.right), (.82, self.left), (.865, self.final)]
        with patch.object(mujoco, 'mj_differentiatePos', side_effect=AssertionError), \
                patch.object(mujoco, 'mj_integratePos', side_effect=AssertionError):
            frames = list(preview._poses(self.model, samples, self.left, .72, 145, hz=20))
        self.assertEqual([i for i, _ in frames], [0, 1, 2])
        for i, pose in frames:
            self.np.testing.assert_array_equal(pose, samples[i][1])

    def test_reject_misaligned_or_incomplete_samples(self):
        for opening, samples in [(self.left, []), (self.left, self.samples[:-1]), (self.right, self.samples),
                                 (self.left, self.samples[::2]), (self.left, self.samples + self.samples[-1:])]:
            with self.assertRaises(ValueError):
                list(preview._poses(self.model, samples, opening, .72, 145))

    def test_render_through_verified_stream(self):
        from roboaide.harness import offline_grade
        from roboaide.harness.observe import BlenderImages
        from tests import test_motion_review

        fixture = test_motion_review.MotionReviewTests()
        self.addCleanup(fixture.doCleanups)
        folder = fixture._record('X01-01', self.model, [(0, self.left), (100, self.right), (145, self.final)])
        before = {f: f.read_bytes() for f in folder.iterdir()}
        receipt = json.loads((folder / 'recording.json').read_bytes())
        jpeg = io.BytesIO()
        self.image.new('RGB', (854, 640), 'white').save(jpeg, 'JPEG', quality=85)
        images = Mock(spec=BlenderImages)
        images.impl = NS(av=NS(br=NS(startup_stat={'device': 'CPU'})))
        images.render.return_value = jpeg.getvalue()
        images.unresolved.return_value = []
        robot = NS(cameras=lambda: {preview.CAMERA: 'head'}, colour_size=lambda _: (854, 640))
        b = NS(model=self.model, data=self.data, robot=robot, t=.72, motion_vector=lambda: self.left,
               scene_look={'machine': {'device': 'cpu'}}, images=images)
        self.enterContext(patch.object(preview, '_build', return_value=(b, receipt)))
        self.enterContext(patch('importlib.util.find_spec', return_value=object()))
        self.enterContext(patch.object(offline_grade, '_replay', side_effect=AssertionError('no replay')))
        result = preview.preview(folder, self.output, limit=2)
        self.assertEqual((result['frames'], result['size']), (2, (854, 672)))
        self.assertEqual(sorted(p.name for p in self.output.iterdir()), ['000000.jpg', '000001.jpg', 'preview.json'])
        self.assertFalse(result['original_rgb'] or result['graded'] or result['visual_timeline'])
        self.assertEqual(result['camera_crop'], (0, 0, 854, 640))
        self.assertEqual((result['sample_hz'], result['fps'], result['jpeg_quality']), (10, 20, 85))
        self.assertEqual(result['motion_sha256'], receipt['files']['motion.bin']['sha256'])
        with self.image.open(self.output / '000000.jpg') as frame, self.image.open(jpeg) as reference:
            self.assertEqual(frame.size, (854, 672))
            self.assertEqual(frame.quantization, reference.quantization)
            self.assertEqual(frame.getpixel((100, 100)), (255, 255, 255))
            self.assertLess(max(frame.getpixel((0, 660))), 100)
        self.assertEqual(self.output.stat().st_mode & 0o077, 0)
        self.assertEqual(images.render.call_count, 2)
        images.close.assert_called_once()
        images.impl.av.br.startup_stat['device'] = 'CUDA'
        with self.assertRaisesRegex(RuntimeError, 'CPU'):
            preview.preview(folder, self.root / 'wrong-device')
        self.assertFalse((self.root / 'wrong-device/preview.json').exists())
        images.impl.av.br.startup_stat['device'] = 'CPU'
        images.unresolved.return_value = ['missing']
        with self.assertRaisesRegex(RuntimeError, 'resolved'):
            preview.preview(folder, self.root / 'unresolved')
        self.assertFalse((self.root / 'unresolved/preview.json').exists())
        self.assertEqual(before, {f: f.read_bytes() for f in folder.iterdir()})

    def test_wrong_robot_or_changed_index_rejected(self):
        from roboaide.harness import offline_grade, runner

        manifest = dict(scene=dict(id='s02', options=dict(robot='g1')), motion_index={'nmocap': 0},
                        task=dict(calibration='D02-06'), randomization=dict(episode=0))
        scene = dict(standin_robot=False, images='mujoco')
        note = dict(scene=scene, randomization={}, obs_keys=0, model_fingerprint=runner.fingerprint(self.model), assets_digest='d')
        build = self.enterContext(patch.object(runner, 'build_backend'))
        self.enterContext(patch.object(offline_grade, '_read_recording', return_value=(manifest, note, [], dict(steps=1))))
        with self.assertRaisesRegex(ValueError, 'TIAGo'):
            preview._build(self.root)
        build.assert_not_called()
        manifest['scene']['options']['robot'] = 'tiago_dual'
        build.return_value = NS(model=self.model, capture_only=True, info=dict(scene, images='blender'), obs_keys=lambda: []), {}
        self.enterContext(patch('roboaide.harness.task.Task'))
        self.enterContext(patch.object(runner.fetch, 'require_robot_sources'))
        self.enterContext(patch.object(runner, 'assets_digest', return_value='d'))
        with self.assertRaisesRegex(ValueError, 'opening'):
            preview._build(self.root)
        self.assertEqual(build.call_args.args[2]['render_device'], 'cpu')
        self.assertEqual(build.call_args.args[2]['images'], 'blender')
        self.assertTrue(build.call_args.kwargs['capture_only'])
