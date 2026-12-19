"""Readiness, raw exposure reuse, and public suite planning without GPUs or model calls."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from roboaide.harness import config, observe, server
from roboaide.render import agent_view, repeat_view
from tools import suite


class CameraReady(unittest.TestCase):
    def test_uses_actual_resolution_without_capture(self):
        worker = Mock()
        camera = object.__new__(observe.Cameras)
        camera.images = worker
        camera.ep = NS(b=object())
        camera.observation = "camera"
        camera.robot = {"wrist": {}, "head_front_camera": {"mj_camera": "head"}}
        camera.sizes = {"head_front_camera": (854, 640)}
        self.assertEqual(camera.prepare(), "head_front_camera")
        worker.prime.assert_called_once_with(camera.ep.b, camera.robot["head_front_camera"], (854, 640))

    def test_no_exposure_side_effects(self):
        images = agent_view.BlenderImages()
        view = NS(ae_dv={}, ae_last=0., last_ae=[], br=NS(last_stat={}))
        view.br.wait_idle = lambda: view.ae_dv.update(wrist=1.)
        images._view = lambda b: view

        def render(*args):
            self.assertEqual(view.ae_dv, {"wrist": 1.})
            view.ae_dv["head"] = 2.
            view.ae_last = 2.
            return b"image"

        images.render = render
        images.prime(None, {}, (854, 640))
        self.assertEqual((view.ae_dv, view.ae_last), ({"wrist": 1.}, 0.))
        view.br.last_stat = {"unresolved": ["screen"]}
        with self.assertRaises(RuntimeError):
            images.prime(None, {}, (854, 640))
        self.assertEqual(view.ae_dv, {"wrist": 1.})

    def test_server_gate(self):
        ep = NS(cameras=Mock(expected_images="blender"), log=Mock(), s={"over": None}, _handed=123.)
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

    def test_linear_result_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame"
            path.write_bytes(b"one")
            row = dict(frame=path, views=[dict(camera={"pos": [1, 2, 3]})])
            settings = dict(engine="CYCLES", file_format="JPEG", samples=6, exposure=.5)
            def key():
                return repeat_view.linear_key(repeat_view.signature(row, settings), settings)
            first = key()
            self.assertIsNotNone(first)
            settings["exposure"] = 1.
            self.assertEqual(first, key())
            for k, value in (("samples", 3), ("grain", .1), ("vignette", .2), ("engine", "EEVEE")):
                with patch.dict(settings, {k: value}):
                    self.assertNotEqual(first, key())
            row["state"] = {"visible:light": True}
            self.assertNotEqual(first, key())
            row.pop("state")
            path.write_bytes(b"two")
            self.assertNotEqual(first, key())


class PublicSuite(unittest.TestCase):
    def plan(self, name, samples=None):
        args = NS(action="plan", tasks=name, name=None, model=suite.MODEL, isolated=False,
                  debug=False, samples=samples, threads=4, device="cpu", jobs="1", renderer="blender")
        with patch.object(suite.batch, "gpu_table", return_value={}):
            return suite.plans(args)

    def test_lumen_batches_freeze_mode_and_select_correct_archive(self):
        args = NS(action="status", tasks="pilot", name=None, model=suite.MODEL, isolated=False,
                  debug=False, samples=None, threads=4, jobs="1", renderer="lumen")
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

    def test_catalog_complete(self):
        plan = self.plan("all")
        self.assertEqual([len(eps) for _, eps in plan], [30]*6 + [60])
        self.assertFalse(any("rgb_samples" in raw["dev"] for raw, _ in plan))
        assignments = {e["task"]: (e["robot"], e["episode"]) for _, eps in plan for e in eps}
        expected = {r["id"].lower(): (r["robot"], r["ordinal"]) for r in suite.catalog.requests()}
        self.assertEqual(assignments, expected)
        for task in ("x01-01", "d06-22"):
            self.assertEqual(self.plan(task)[0][1][0]["episode"], 1)
        self.assertEqual(self.plan("pilot", 3)[0][0]["dev"]["rgb_samples"], 3)
        with self.assertRaises(config.ConfigError):
            self.plan("pilot", 7)

    def test_no_unintentional_usage(self):
        for cmd in ("run", "resume"):
            with self.assertRaises(SystemExit):
                suite.main([cmd])

    def test_tail_includes_exact_final_pose(self):
        for hz, frames in [(10, 56), (20, 111)]:
            motion = dict(first_s=.72, last_s=6.18, hz=hz, frames=frames)
            self.assertAlmostEqual(suite.tail_start(motion, 2), 3.55)
            self.assertEqual(suite.tail_start(motion, 6), 0)

    def test_resume_unknown_batch_never_starts_a_client(self):
        plan = self.plan("pilot")
        with tempfile.TemporaryDirectory() as tmp, patch.object(suite, "ROOT", Path(tmp)), \
                patch.object(suite.subprocess, "run") as run:
            with self.assertRaisesRegex(SystemExit, "No previous batch"):
                suite.launch(plan, NS(action="resume"))
            run.assert_not_called()

    def test_estimated_concurrency(self):
        with patch.dict(suite.os.environ, {"CUDA_VISIBLE_DEVICES": "1,2"}), \
                patch.object(suite.batch, "gpu_table", return_value={0: (40, 40), 1: (40, 20), 2: (40, 32)}), \
                patch.object(suite.batch.cores_, "cores", return_value=16):
            self.assertEqual(suite.resources(NS(device="auto", jobs="auto", threads=4)), ("auto", [2, 1], 2))

    def test_video_renderer_is_independent_of_online_camera(self):
        items = [(Path("runs/kitchen/a.tar"), {"sha256": "a" * 64, "terminated": "done"})]
        args = NS(action="render", renderer="blender", video_renderer="both", samples=2,
                  camera="follow", view=None, tail=None)
        with tempfile.TemporaryDirectory() as tmp, patch.object(suite, "ROOT", Path(tmp)), \
                patch.object(suite, "inventory", return_value=items), \
                patch.object(suite, "resources", return_value=("cuda", [3], 1)), \
                patch.object(suite.subprocess, "run") as run:
            suite.report(args, [])
        self.assertEqual(run.call_count, 2)
        cycles, lumen = [call.args[0] for call in run.call_args_list]
        self.assertEqual(cycles[2], lumen[2])
        self.assertNotEqual(cycles[3], lumen[3])
        self.assertEqual(cycles[cycles.index("--renderer")+1], "cycles")
        self.assertEqual(lumen[lumen.index("--renderer")+1], "lumen")
        self.assertEqual(lumen[lumen.index("--device")+1], "auto")
        self.assertNotIn("--samples", lumen)
        self.assertIn("--samples", cycles)
        self.assertIn("follow", lumen)

    def test_render_single_archive_needs_no_batch_lookup(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(suite, "plans", side_effect=AssertionError), \
                patch.object(suite.review, "inspect", return_value={"terminated": "done"}), \
                patch.object(suite, "export") as render:
            source = Path(tmp) / "one.tar"
            source.write_bytes(b"example")
            with patch("roboaide.render.lumen.installation", return_value=None):
                suite.main(["render", "--recording", str(source)])
            self.assertEqual(render.call_args.args[1][0][0], source)
            self.assertEqual(render.call_args.args[2], "lumen")
            suite.main(["render", "--recording", str(source), "--video-renderer", "cycles"])
            self.assertEqual(render.call_args.args[2], "cycles")
