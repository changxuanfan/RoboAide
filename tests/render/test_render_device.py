"""Exercise renderer selection without Blender, a GPU, a model account, or scene downloads."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from robocare.harness import batch, cli, config, observe, runner
from robocare.render import DEFAULT_RENDER_CACHE, presets
from robocare.resident.render_look import for_scene


class RenderDeviceTest(unittest.TestCase):
    def test_scene_settings_reach_both_render_libraries_and_resident(self):
        original = {"machine": {"render_threads": 3}, "skins": {"existing": {}}}
        resident = Mock()
        resident.look.return_value = {"resident": {}}
        with tempfile.TemporaryDirectory() as cache:
            for device in config.RENDER_DEVICES:
                with self.subTest(device=device):
                    opts = dict(render_device=device, render_cache=cache, render_cache_gb=42.5)
                    look = for_scene(original, [resident], opts)
                    self.assertEqual(
                        look["machine"], dict(render_threads=3, device=device, cache_dir=cache, cache_gb=42.5)
                    )
                    self.assertEqual(set(look["skins"]), {"existing", "resident"})
                    resident.look.assert_called_with(cache_dir=str(Path(cache) / "skin_uv"))
        self.assertEqual(original, {"machine": {"render_threads": 3}, "skins": {"existing": {}}})
        empty = for_scene({}, [], {})
        self.assertEqual(empty["machine"], dict(device="auto", cache_dir=str(DEFAULT_RENDER_CACHE), cache_gb=64.0))

    def test_default_local_cache_budget_matches_the_renderer(self):
        from robocare.render.lumen import LumenImages

        self.assertEqual(config.MACHINE_DEFAULTS["render_cache_gb"], 64)
        self.assertEqual(LumenImages(None).cache_gib, 64)

    def test_scene_cache_limit_reaches_active_lumen_renderer(self):
        from robocare.render.lumen import LumenImages

        task = SimpleNamespace(scene="s02", meta={}, init={}, role={"posture": "standing"}, constants={})
        for early in (None, LumenImages(None)):
            scene = SimpleNamespace(images=LumenImages(None), info={}, apply_initial=Mock())
            builder = SimpleNamespace(build=Mock(return_value=scene))
            with patch("robocare.harness.task.scene_module", return_value=builder):
                backend, _ = runner._assemble_backend(
                    task, {"persona": "P1"}, {"images": "lumen", "render_cache_gb": 42.5}, None, early
                )
            self.assertEqual(backend.images.cache_gib, 42.5)

    def test_batch_shares_libraries_only_until_workers_finish(self):
        raw = dict(
            name="camera",
            scene="s02",
            select=dict(episodes=1),
            models={"local": {"harness": "codex", "model": "unused"}},
            dev={"images": "lumen"},
        )
        cfg = config.validate(raw, ["one", "two"], ["tiago_dual"])
        eps = config.episodes(cfg)
        locations, reused = [], []

        def worker(*args, extra_env, **kwargs):
            root = Path(extra_env[runner.BATCH_LIBRARIES])
            locations.append(root)
            if len(locations) == 1:
                (root / "prepared").touch()
                raise RuntimeError("interrupted episode")
            reused.append((root / "prepared").is_file())

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(batch, "run_episode", side_effect=worker),
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}),
        ):
            batch._run_pending(cfg, folder, folder, eps, {}, None, lambda _: None)
            self.assertEqual(len(locations), 2)
            self.assertEqual(reused, [True])
            self.assertEqual(locations[0], locations[1])
            self.assertFalse(locations[0].exists())
            for options, jobs in (
                (cfg, eps[:1]),
                (dict(cfg, formal=True), eps),
                (dict(cfg, machine=dict(cfg["machine"], render_cache=folder)), eps),
            ):
                with patch.object(batch, "run_episode", return_value=None) as launch:
                    batch._run_pending(options, folder, folder, jobs, {}, None, lambda _: None)
                    self.assertEqual(launch.call_count, len(jobs))
                    for call in launch.call_args_list:
                        self.assertNotIn(runner.BATCH_LIBRARIES, call.kwargs["extra_env"])

    def test_private_batch_library_never_enters_the_manifest(self):
        opts = dict(images="lumen", render_cache=None)
        manifest = dict(scene=dict(options=opts), formal=False, retention="minimal-batch")
        with patch.dict(os.environ, {runner.BATCH_LIBRARIES: "/temporary"}):
            self.assertEqual(runner._render_options(manifest, True)["render_cache"], "/temporary")
            self.assertIsNone(opts["render_cache"])
            self.assertIsNone(runner._render_options(manifest, False)["render_cache"])
            for changes in (dict(formal=True), dict(retention="minimal")):
                self.assertIsNone(runner._render_options(dict(manifest, **changes), True)["render_cache"])
            opts["render_cache"] = "/configured"
            self.assertEqual(runner._render_options(manifest, True)["render_cache"], "/configured")
            self.assertIsNone(runner._render_options(dict(manifest, formal=True), True)["render_cache"])

    def test_cli(self):
        with self.assertRaises(SystemExit):
            cli.main(["run", "example", "--images", "blender"])

    def test_batch(self):
        raw = dict(
            name="camera",
            scene="s02",
            select=dict(tasks=["example"], robots=["tiago_dual"], episodes=1),
            models={"example": {"harness": "codex", "model": "unused"}},
        )
        cfg = config.validate(raw, ["example"], ["tiago_dual"])
        self.assertEqual(cfg["machine"]["render_device"], "auto")
        with self.assertRaisesRegex(config.ConfigError, "render_device"):
            config.with_machine(cfg, {"render_device": "cpu"})
        raw["machine"] = {"render_device": "cpu"}
        with self.assertRaisesRegex(config.ConfigError, "render_device"):
            config.validate(raw, ["example"], ["tiago_dual"])
        with self.assertRaises(config.ConfigError):
            config.validate(dict(raw, dev={"images": "lumen"}), ["example"], ["tiago_dual"])

    def test_actual_device_only_in_image_log(self):
        camera = "head_front_camera"
        robot = SimpleNamespace(cameras=lambda: {}, ROBOT_CAMERAS_ONLY=True)
        with tempfile.TemporaryDirectory() as root:
            backend = SimpleNamespace(robot=robot)
            log = SimpleNamespace(dir=root, mute=False, image=Mock())
            ep = SimpleNamespace(b=backend, log=log, sim_time=lambda: 0.0, cur_call=1)
            for wrapped in (True, False):
                impl = SimpleNamespace(av=SimpleNamespace(br=SimpleNamespace(startup_stat={"device": "CPU"})))
                images = SimpleNamespace(impl=impl) if wrapped else impl
                images.render = Mock(return_value=b"test")
                cameras = observe.Cameras(ep, "camera", images=images)
                cameras.robot[camera] = {"mj_camera": camera}
                reply, error = cameras.shoot([camera])
                self.assertIsNone(error)
                self.assertEqual(log.image.call_args.args[0]["render_device"], "CPU")
                self.assertNotIn("render_device", reply[0])
        self.assertEqual((presets.AGENT["res"], presets.AGENT["jpeg_quality"]), ((1280, 720), 90))
