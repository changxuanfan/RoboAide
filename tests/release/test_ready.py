"""Readiness, raw exposure reuse, and public suite planning without GPUs or model calls."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from robocare.harness import observe, server
from tools import suite


class CameraReady(unittest.TestCase):
    def test_uses_actual_resolution_without_capture(self):
        worker = Mock()
        camera = object.__new__(observe.Cameras)
        camera.images = worker
        camera.ep = NS(b=object())
        camera.observation = "camera"
        camera.robot = {"wrist": {}, "head_front_camera": {"mj_camera": "head"}}
        camera.sizes = {"head_front_camera": (1280, 720)}
        self.assertEqual(camera.prepare(), "head_front_camera")
        worker.prime.assert_called_once_with(camera.ep.b, camera.robot["head_front_camera"], (1280, 720))

    def test_server_gate(self):
        ep = NS(cameras=Mock(expected_images="lumen"), log=Mock(), s={"over": None}, _handed=123.0)
        ep.cameras.prepare.return_value = "head"
        for kind in ("scripted", "inproc"):
            server.prepare_camera(ep, {"agents": {"robot": {"kind": kind}}})
        ep.cameras.prepare.assert_not_called()
        manifest = {"agents": {"robot": {"kind": "codex"}}}
        server.prepare_camera(ep, manifest)
        self.assertIsNone(ep._handed)
        ep.cameras.prepare.assert_called_once()
        self.assertEqual(ep.log.note.call_args.args, ("camera_ready",))
        ep.cameras.prepare.side_effect = RuntimeError("broken")
        with self.assertRaisesRegex(RuntimeError, "broken"):
            server.prepare_camera(ep, manifest)
        ep.cameras.close.assert_called_once()
        ep.s["over"] = "done"
        server.prepare_camera(ep, manifest)
        self.assertEqual(ep.cameras.prepare.call_count, 2)


class PublicSuite(unittest.TestCase):
    def plan(self, name, samples=None):
        args = NS(
            action="plan",
            tasks=name,
            name=None,
            model=suite.MODEL,
            isolated=False,
            debug=False,
            samples=samples,
            threads=4,
            device="auto",
            jobs="1",
            renderer="lumen",
        )
        with patch.object(suite.batch, "gpu_table", return_value={0: (48, 48)}):
            return suite.plans(args)

    def test_lumen_batches_freeze_mode_and_select_correct_archive(self):
        args = NS(
            action="status",
            tasks="pilot",
            name=None,
            model=suite.MODEL,
            isolated=False,
            debug=False,
            samples=None,
            threads=4,
            jobs="1",
            renderer="lumen",
        )
        default, _ = suite.plans(args)[0]
        self.assertIs(default["dev"]["realtime"], False)
        args.realtime = True
        stream, _ = suite.plans(args)[0]
        self.assertIs(stream["dev"]["realtime"], True)
        self.assertNotEqual(default["name"], stream["name"])
        args.action = "render"
        with patch.object(suite, "resources", return_value=("auto", [0], 1)):
            export, _ = suite.plans(args)[0]
        self.assertEqual(stream["name"], export["name"])
        self.assertEqual(stream["dev"], export["dev"])

    def test_room_override_is_separate_and_does_not_split_cross_room_requests(self):
        args = NS(
            action="status",
            tasks="all",
            name=None,
            model=suite.MODEL,
            isolated=False,
            debug=False,
            threads=3,
            jobs="1",
            renderer="lumen",
        )
        default = suite.plans(args)
        args.single_room = True
        standalone = suite.plans(args)
        for (a, first), (b, second) in zip(default, standalone, strict=True):
            self.assertEqual(first, second)
            self.assertNotEqual(a["name"], b["name"])
            if a["scene"] == "home":
                self.assertNotIn("full_home", b["dev"])
            else:
                self.assertIs(a["dev"]["full_home"], True)
                self.assertIs(b["dev"]["full_home"], False)

    def test_catalog_complete(self):
        plan = self.plan("all")
        self.assertEqual([len(eps) for _, eps in plan], [15] * 6 + [30])
        self.assertFalse(any("rgb_samples" in raw["dev"] for raw, _ in plan))
        assignments = {e["task"]: (e["robot"], e["episode"]) for _, eps in plan for e in eps}
        expected = {r["id"].lower(): (r["robot"], r["ordinal"]) for r in suite.catalog.requests()}
        self.assertEqual(assignments, expected)
        for task in ("h01-01", "s06-12"):
            self.assertEqual(self.plan(task)[0][1][0]["episode"], 0)
        self.assertNotIn("rgb_samples", self.plan("pilot")[0][0]["dev"])

    def test_no_unintentional_usage(self):
        for cmd in ("run", "resume"):
            with self.assertRaises(SystemExit):
                suite.main([cmd])

    def test_tail_includes_exact_final_pose(self):
        for hz, frames in [(10, 56), (20, 111)]:
            motion = dict(first_s=0.72, last_s=6.18, hz=hz, frames=frames)
            self.assertAlmostEqual(suite.tail_start(motion, 2), 3.55)
            self.assertEqual(suite.tail_start(motion, 6), 0)

    def test_resume_unknown_batch_never_starts_a_client(self):
        plan = self.plan("pilot")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(suite, "ROOT", Path(tmp)),
            patch.object(suite.subprocess, "run") as run,
        ):
            with self.assertRaisesRegex(SystemExit, "No previous batch"):
                suite.launch(plan, NS(action="resume"))
            run.assert_not_called()

    def test_estimated_concurrency(self):
        with (
            patch.dict(suite.os.environ, {"CUDA_VISIBLE_DEVICES": "1,2"}),
            patch.object(suite.batch, "gpu_table", return_value={0: (40, 40), 1: (40, 20), 2: (40, 32)}),
            patch.object(suite.batch.cores_, "cores", return_value=16),
            patch.object(suite.batch.cores_, "memory_gib", return_value=48),
        ):
            self.assertEqual(suite.resources(NS(device="auto", jobs="auto", threads=4)), ("auto", [2, 1], 2))

    def test_explicit_parallel_jobs_share_only_visible_devices_with_capacity(self):
        options = NS(action="run", device="auto", jobs="5", threads=3)
        with (
            patch.dict(suite.os.environ, {"CUDA_VISIBLE_DEVICES": "1,2,3"}),
            patch.object(suite.batch, "gpu_table", return_value={0: (40, 40), 1: (40, 17), 2: (40, 25), 3: (40, 7)}),
        ):
            self.assertEqual(suite.resources(options), ("auto", [2, 1, 2, 1, 2], 5))
            options.jobs = "6"
            with self.assertRaises(ValueError):
                suite.resources(options)
            options.jobs = "3"
            options.action = "render"
            with self.assertRaises(ValueError):
                suite.resources(options)

    def test_throttle_is_per_batch_and_includes_failed_starts(self):
        gate = suite.batch._spaced_launches()
        with (
            patch.object(suite.batch.time, "monotonic", return_value=5),
            patch.object(suite.batch.time, "sleep") as sleep,
        ):
            with self.assertRaises(RuntimeError), gate():
                raise RuntimeError("mock launch error")
            with suite.batch._spaced_launches()():
                sleep.assert_not_called()
            with gate():
                sleep.assert_called_once_with(1.0)

    def test_debug_default_has_separate_name(self):
        args = NS(action="status", tasks="s02", name=None, model=suite.MODEL, debug=True, threads=3, isolated=False)
        debug = suite.plans(args)[0][0]
        args.debug = False
        standard = suite.plans(args)[0][0]
        self.assertNotEqual(standard["name"], debug["name"])
        self.assertEqual({**standard["dev"], "debug": True}, debug["dev"])

    def test_corrupt_existing_video_cannot_be_skipped_or_overwritten(self):
        items = [(Path("runs/test/example.tar"), {"sha256": "a" * 64})]
        args = NS(samples=None, camera=None, view=None, tail=None)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(suite, "ROOT", Path(tmp)),
            patch.object(suite, "resources", return_value=("auto", [0], 1)),
            patch.object(suite.subprocess, "run") as run,
        ):
            suite.export(args, items)
            output = Path(run.call_args.args[0][3])
            output.mkdir()
            (output / "preview.json").write_text("{}")
            (output / "review.mp4").write_bytes(b"x")
            with self.assertRaises(ValueError):
                suite.export(args, items)
            run.assert_called_once()

    def test_video_renderer_is_independent_of_online_camera(self):
        items = [(Path("runs/kitchen/a.tar"), {"sha256": "a" * 64, "terminated": "done"})]
        args = NS(
            action="render",
            renderer="lumen",
            video_renderer="path-tracing",
            samples=2,
            camera="follow",
            view=None,
            tail=None,
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(suite, "ROOT", Path(tmp)),
            patch.object(suite, "inventory", return_value=items),
            patch.object(suite, "resources", return_value=("auto", [3], 1)),
            patch.object(suite.subprocess, "run") as run,
        ):
            suite.report(args, [])
        run.assert_called_once()
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--renderer") + 1], "path-tracing")
        self.assertEqual(cmd[cmd.index("--samples") + 1], "2")
        self.assertIn("follow", cmd)

    def test_render_single_archive_needs_no_batch_lookup(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(suite, "plans", side_effect=AssertionError),
            patch.object(suite, "ROOT", Path(tmp)),
            patch.object(suite.review, "inspect", return_value={"terminated": "done"}),
            patch.object(suite, "export") as render,
        ):
            source = Path(tmp) / "one.tar"
            source.write_bytes(b"example")
            with patch("robocare.render.lumen.installation", return_value=None):
                suite.main(["render", "--recording", str(source)])
            self.assertEqual(render.call_args.args[1][0][0], source)
            self.assertEqual(render.call_args.args[2], "lumen")
            with patch("robocare.render.lumen.installation", return_value=None):
                suite.main(["render", "--recording", str(source), "--video-renderer", "path-tracing"])
            self.assertEqual(render.call_args.args[2], "path-tracing")

    def test_compatible_preparation_is_restricted_to_recordings(self):
        with (
            patch("robocare.render.lumen.installation"),
            patch.object(suite, "resources", return_value=("auto", [0], 1)),
            patch.object(suite.subprocess, "run") as run,
        ):
            for extra in ([], ["--compatible"]):
                suite.main(["prepare-lumen", "--recording", "example.tar", *extra])
                cmd = run.call_args.args[0]
                self.assertIn("--prepare", cmd)
                self.assertEqual("--compatible" in cmd, bool(extra))
            for args in (["prepare-lumen"], ["resume", "--live"], ["run", "--live"]):
                with self.assertRaises(SystemExit) as exc:
                    suite.main([*args, "--compatible"])
                self.assertEqual(exc.exception.code, 2)
            self.assertEqual(run.call_count, 2)


class SuiteInputValidation(unittest.TestCase):
    def test_reject_invalid_options_before_requiring_editor_or_model(self):
        invalid = [
            ["run", "--liv"],
            ["render", "--view", "nan", "0", "0", "1", "1", "1"],
            ["render", "--view", "1", "2", "3", "1", "2", "3"],
            ["render", "--tail", "0"],
            ["render", "--recording", "motion.tar", "--single-room"],
            ["prepare-lumen", "--recording", "motion.tar", "--single-room"],
        ]
        with (
            patch("robocare.render.lumen.installation", side_effect=AssertionError),
            patch.object(suite, "launch", side_effect=AssertionError),
        ):
            for argv in invalid:
                with self.subTest(argv=argv), self.assertRaises(SystemExit) as error:
                    suite.main(argv)
                self.assertEqual(error.exception.code, 2)

    def test_invalid_sections_are_not_treated_as_defaults(self):
        args = NS(
            action="status",
            tasks="pilot",
            name=None,
            model=suite.MODEL,
            isolated=False,
            debug=False,
            threads=3,
            jobs="1",
            renderer="lumen",
        )
        raw, _ = suite.plans(args)[0]
        for overrides in [dict(dev=[]), dict(machine=False), dict(machine=dict(render_cache_gb=float("inf")))]:
            with self.subTest(overrides=overrides), self.assertRaises(suite.config.ConfigError):
                suite.config.validate(raw | overrides, [f"s02-{i:02}" for i in range(1, 16)], ["tiago_dual"])
