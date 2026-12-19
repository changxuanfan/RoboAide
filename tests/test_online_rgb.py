"""Live camera routing: no assets, simulation, network, model or renderer."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import yaml

from roboaide import catalog
from roboaide.harness import batch, cli, config, observe, records, runner


class OnlineRGB(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.kitchen = catalog.ROOT / 's02/tasks/d02-06'
        self.enterContext(patch.object(runner.fetch, 'require_robot_sources'))
        self.enterContext(patch.object(runner, 'code_version', return_value={'tree_sha': 'test'}))
        self.enterContext(patch('roboaide.harness.task.Task._check_names'))
        self.enterContext(patch('roboaide.harness.task.scene_module', return_value=NS()))

    def test_catalog_and_overrides(self):
        rows = catalog.requests()
        self.assertEqual(len(rows), 240)
        for row in rows:
            meta = yaml.safe_load((catalog.ROOT / row['file']).with_name('private.yaml').read_bytes())['meta']
            task = NS(meta=meta, scene=meta['scene'])
            raw = runner.scene_options(task)
            self.assertEqual(raw['robot'], row['robot'])
            self.assertNotIn('images', raw)
            self.assertEqual(runner._online_options(task), raw | {'images': 'lumen', 'realtime': False})
            self.assertNotIn('images', runner._online_options(task, {'robot': 'standin'}))
        for scene in ('s02', 's06', 'home', 's04'):
            task = NS(meta={}, scene=scene)
            self.assertEqual(runner._online_options(task).get('images'), 'lumen' if scene in ('s04', 's06') else None)
            self.assertEqual(runner._online_options(task, {'robot': 'g1'}, formal=True)['images'], 'lumen')
            for choice in ('mujoco', 'mujoco_proxy', None, '', 'other'):
                override = dict(robot='g1', images=choice)
                with self.assertRaises(ValueError):
                    runner._online_options(task, override, formal=True)
                if choice == 'mujoco' or (choice == 'mujoco_proxy' and scene != 's04'):
                    self.assertEqual(runner._online_options(task, override), override)
                else:
                    with self.assertRaises(ValueError):
                        runner._online_options(task, override)

    def prepare(self, **kwargs):
        run = runner.prepare_run(self.kitchen, self.root, run_id='episode', **kwargs)
        return run, json.loads((Path(run) / records.MANIFEST).read_bytes())

    def test_lumen_realtime_is_frozen_independently_of_physics_clock(self):
        run, m = self.prepare(robot_agent={"kind": "codex"}, scene_options={"realtime": True})
        self.assertIs(m["scene"]["options"]["realtime"], True)
        self.assertEqual(m["clock"], "continuous")
        m["scene"]["options"]["realtime"] = False
        with self.assertRaises(records.RunModeError):
            runner.build_episode(run, m, log=Mock())

    def test_lumen_realtime_requires_lumen_and_boolean(self):
        task = NS(meta={}, scene="s04")
        for options in ({"images": "blender", "realtime": True}, {"realtime": "false"}):
            with self.assertRaises(ValueError):
                runner._online_options(task, options)

    def test_script_lazy_and_replay_keeps_missing_options(self):
        run, m = self.prepare(scene_options={'render_device': 'cpu'})
        opt = m['scene']['options']
        self.assertEqual(opt, dict(robot='tiago_dual', images='blender', render_device='cpu'))
        backend = NS(info={}, images=observe.BlenderImages(), model=None, obs_keys=list)
        with (patch.object(runner, 'build_backend', return_value=(backend, {})) as build,
              patch.object(runner, 'fingerprint'), patch.object(runner, 'assets_digest'),
              patch('roboaide.harness.episode.Episode') as episode, patch.object(observe, 'require_blender') as check):
            episode.return_value.cameras = NS()
            ep = runner.build_episode(run, m, log=Mock(), prewarm=True)
            self.assertIsNone(build.call_args.kwargs['before_settle'])
            self.assertEqual(ep.cameras.expected_images, 'blender')
            backend.images = None
            with self.assertRaisesRegex(RuntimeError, 'Expected blender'):
                runner.build_episode(run, m, log=Mock())
            del opt['images']
            with self.assertRaises(records.RunModeError):
                runner.build_episode(run, m, log=Mock())
            runner.build_episode(None, m, log=Mock(), prewarm=True)
            self.assertNotIn('images', build.call_args.args[2])
            self.assertIsNone(build.call_args.kwargs['before_settle'])
            check.assert_not_called()

    def test_resume_failures_before_rewind_and_model(self):
        run, m = self.prepare(robot_agent={'kind': 'codex'}, scene_options={'images':'blender'})
        path = Path(run) / records.MANIFEST
        options = m['scene']['options']
        with (patch.object(records.EpisodeRecords, 'rewind') as rewind, patch('importlib.util.find_spec', return_value=None),
              patch('roboaide.harness.agent.model_tools.make') as make):
            for start in (runner.run, runner.run_model_tool):
                with self.assertRaisesRegex(RuntimeError, 'requires bpy'):
                    start(run, resume=True)
            for choice in ('mujoco', None):
                m['formal'] = True
                if choice:
                    options['images'] = choice
                else:
                    del options['images']
                path.write_text(json.dumps(m))
                before = path.read_bytes()
                for start in (runner.run, runner.run_model_tool):
                    with self.assertRaises(ValueError):
                        start(run, resume=True)
                self.assertEqual(path.read_bytes(), before)
            rewind.assert_not_called()
            make.assert_not_called()

    def test_camera_gate_before_counter_and_pixels(self):
        ep = NS(b=NS(robot=NS(), reg=NS(cameras={}), record_view=Mock()), sim_time=lambda: 0,
                log=NS(dir=str(self.root), mute=False, image=Mock()), cur_call=1)
        for observation in ('camera', 'camera_lowres'):
            cameras = observe.Cameras(ep, observation)
            cameras.robot = {key: {'mj_camera': key} for key in ('head', 'wrist')}
            cameras.expected_images = 'blender'
            for images in (None, observe.MujocoImages(), observe.MujocoProxyImages()):
                cameras.images = images
                with self.assertRaisesRegex(RuntimeError, 'Expected blender'):
                    cameras.shoot(['head', 'wrist'])
            cameras.images = observe.BlenderImages()
            with patch('importlib.util.find_spec', return_value=None):
                with self.assertRaisesRegex(RuntimeError, 'requires bpy'):
                    cameras.shoot(['head'])
                self.assertEqual(cameras.n, 0)
                self.assertFalse((self.root / 'workspace').exists())
                ep.log.mute = True
                images, err = cameras.shoot(['head', 'wrist'])
                self.assertIsNone(err)
                self.assertEqual([i['id'] for i in images], [1, 2])
                ep.log.mute = False
        ep.b.record_view.assert_not_called()
        ep.log.image.assert_not_called()

    def test_batch_flags_and_early_dependency_check(self):
        for choice in config.IMAGE_MODES:
            with self.assertRaisesRegex(SystemExit, 'dev.images'):
                cli.main(['run', 'pilot.yaml', '--images', choice])
        raw = dict(name='test', scene='s02', select={'tasks': ['d02-06']}, models={'pilot': dict(harness='codex', model='unused')},
                   machine={'runs_dir': str(self.root)}, dev={'profile': 'standard', 'images': 'blender'})
        for choice in ('', None, 'unknown'):
            with self.assertRaisesRegex(config.ConfigError, 'dev.images'):
                config.validate(dict(raw, dev={'images': choice}), ['d02-06'], ['tiago_dual'])
        cfg = config.validate(raw, ['d02-06'], ['tiago_dual'])
        probe = Mock()
        with patch('importlib.util.find_spec', return_value=None), self.assertRaisesRegex(RuntimeError, 'requires bpy'):
            batch.run(cfg, self.kitchen.parent, before_start=probe)
        probe.assert_not_called()
