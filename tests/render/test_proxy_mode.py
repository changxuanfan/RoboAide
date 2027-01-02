"""Exercise diagnostic image selection without a renderer, assets or external processes."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from robocare.harness import batch, cli, config, observe, records, runner
from robocare.harness.agent.schema import check_json_schema
from robocare.harness.episode import HARNESS_TOOLS

SCENES = ("s02", "s06", "home")
OPTIONS = {"images": "mujoco_proxy"}


class ProxyModeTests(unittest.TestCase):
    def test_cli_explicit_only(self):
        with patch.object(cli, "cmd_run", side_effect=lambda args: args.images):
            self.assertIsNone(cli.main(["run", "example"]))
            self.assertEqual(cli.main(["run", "example", "--images", "mujoco_proxy"]), "mujoco_proxy")

    def test_no_silent_fallback_for_yaml(self):
        with self.assertRaisesRegex(SystemExit, "dev.images"):
            cli.main(["run", "example.yaml", "--images", "mujoco_proxy"])

    def test_look_cannot_switch_renderer(self):
        schema = next(t["parameters"] for t in HARNESS_TOOLS if t["name"] == "look")
        request = {"cameras": ["head_front_camera"]}
        self.assertFalse(check_json_schema(request, schema))
        for override in (OPTIONS, {"proxy": True}, {"scene_options": OPTIONS}):
            self.assertTrue(check_json_schema(request | override, schema))

    def test_guard(self):
        for scene in SCENES:
            runner._check_images(scene, OPTIONS, False)
            runner._check_recorded_images(dict(scene=dict(id=scene, options=OPTIONS), formal=False))
            for original in (None, {}, {"images": "blender"}, {"images": "mujoco"}):
                runner._check_images(scene, original, True)
        for scene in ("s01", "s03", "s04", "s05", "unknown"):
            with self.assertRaisesRegex(ValueError, "development"):
                runner._check_images(scene, OPTIONS, False)

    def test_formal_request_rejected_before_assets(self):
        for scene in SCENES:
            task = SimpleNamespace(id="example", scene=scene, calibration=None)
            with (
                patch("robocare.harness.task.Task", return_value=task),
                patch.object(runner, "scene_options", return_value=OPTIONS),
                self.assertRaisesRegex(ValueError, "never formal"),
            ):
                runner.prepare_run("unused", formal=True, scene_options=OPTIONS)

    def test_formal_resume_rejected_before_rewind_or_model(self):
        with tempfile.TemporaryDirectory() as folder:
            for scene in SCENES:
                saved = dict(scene=dict(id=scene, options=OPTIONS), formal=True)
                (Path(folder) / records.MANIFEST).write_text(json.dumps(saved))
                with self.assertRaisesRegex(ValueError, "never formal"):
                    runner.resume(folder)
                with self.assertRaisesRegex(ValueError, "never formal"):
                    runner.run_model_tool(folder, resume=True)
                with self.assertRaisesRegex(ValueError, "never formal"):
                    runner.build_episode(folder, saved)
                del saved["formal"]
                with self.assertRaisesRegex(ValueError, "never formal"):
                    runner._check_recorded_images(saved)

    def test_batch(self):
        raw = dict(
            name="camera",
            select=dict(tasks=["example"], robots=["tiago_dual"], episodes=1),
            models={"example": {"harness": "codex", "model": "unused"}},
            dev=OPTIONS,
        )
        for scene in SCENES:
            cfg = config.validate(dict(raw, scene=scene), ["example"], ["tiago_dual"])
            self.assertFalse(cfg["formal"])
            self.assertEqual(batch.gpu_notes(cfg, table={}), [])
        for scene in ("s01", "s03", "s04", "s05"):
            with self.assertRaisesRegex(config.ConfigError, "dev.images"):
                config.validate(dict(raw, scene=scene), ["example"], ["tiago_dual"])

    def test_local_only(self):
        self.assertNotIn("mujoco_proxy", observe.IMAGE_BACKENDS)
        self.assertFalse(observe.MujocoImages().proxy)
        images = observe.MujocoProxyImages()
        self.assertTrue(images.proxy)
        self.assertEqual(type(images).__name__, "MujocoProxyImages")
        images.close()
