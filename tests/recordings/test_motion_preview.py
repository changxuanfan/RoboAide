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
    def test_wrist_turns_follow_each_pose_on_a_fixed_canvas(self):
        from PIL import Image

        robot = NS(
            moves_with_hand=lambda _: True, picture_orientation=Mock(side_effect=[(k, 0.0) for k in (0, 1, 2, -1)])
        )
        raw = Image.new("L", (4, 2))
        raw.putpixel((0, 0), 255)
        for corner in [(0, 0), (0, 3), (3, 1), (1, 0)]:
            self.assertEqual(preview._canvas_size(robot, "wrist", raw.size), (4, 4))
            upright = preview._upright(robot, "wrist", raw)
            self.assertEqual(upright.getpixel(corner), 255)
            self.assertEqual(upright.width * upright.height, 8)

    def test_fixed_sideways_camera_and_unmounted_views(self):
        from PIL import Image

        robot = NS(moves_with_hand=lambda _: False, upright_turns=lambda _: 1, picture_orientation=lambda _: (1, 0.0))
        raw = Image.new("RGB", (8, 6))
        self.assertEqual(preview._canvas_size(robot, "side", raw.size), (6, 8))
        self.assertEqual(preview._upright(robot, "side", raw).size, (6, 8))
        for name in ("follow", "external"):
            self.assertEqual(preview._canvas_size(None, name, raw.size), raw.size)
            self.assertIs(preview._upright(None, name, raw), raw)

    def test_recorded_visual_changes_are_applied_at_original_times(self):
        sim = NS(visual_state={}, fields={"liquid": "unchanged"})
        rows = iter([{"t": 0.72, "state": {"lamp": True}}, {"t": 0.92, "state": {"lamp": False}}])
        with patch.object(preview._VisualPlayback, "_read", return_value=rows):
            playback = preview._VisualPlayback(sim, "unused")
        self.assertEqual(playback.visual_state, {})
        playback.advance(0.72)
        self.assertTrue(playback.visual_state["lamp"])
        playback.advance(0.919)
        self.assertTrue(playback.visual_state["lamp"])
        playback.advance(0.92)
        self.assertFalse(playback.visual_state["lamp"])
        self.assertIs(playback.fields, sim.fields)
        self.assertEqual(sim.visual_state, {})

    def test_failed_export_leaves_no_output_and_can_be_retried(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        out = root / "review"
        with self.assertRaisesRegex(RuntimeError, "renderer stopped"):
            with preview._staged_output(out) as stage:
                (stage / "000000.jpg").write_bytes(b"partial")
                self.assertFalse(out.exists())
                raise RuntimeError("renderer stopped")
        self.assertEqual(list(root.iterdir()), [])
        with preview._staged_output(out) as stage:
            (stage / "preview.json").write_text("{}")
            (stage / "review.mp4").write_bytes(b"movie")
            self.assertFalse(out.exists())
        self.assertEqual({p.name for p in out.iterdir()}, {"preview.json", "review.mp4"})

    def test_another_writer_creates_destination_during_export(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        out = root / "review"
        with self.assertRaises(FileExistsError):
            with preview._staged_output(out) as stage:
                (stage / "preview.json").write_text("{}")
                out.mkdir()
                (out / "mine").write_bytes(b"preserved")
        self.assertEqual(list(root.iterdir()), [out])
        self.assertEqual((out / "mine").read_bytes(), b"preserved")

    def test_no_overwrite_or_output_inside_recording(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = root / "input"
        folder.mkdir()
        alias = root / "alias"
        alias.symlink_to(folder, target_is_directory=True)
        for out in (root, folder, folder / "frames", alias / "frames"):
            with self.subTest(out=out), self.assertRaises((FileExistsError, ValueError)):
                preview.preview(folder, out)
        self.assertFalse(list(folder.iterdir()))

    def test_cli_rejects_invalid_modes_and_inputs(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder, out = root / "input", root / "frames"
        folder.mkdir()
        self.enterContext(patch.dict(os.environ))
        for options, reason in [
            (["--renderer", "proxy"], "invalid choice"),
            (["--bad-option"], "unrecognized"),
            (["--limit", "0"], "positive"),
            (["--renderer", "cycles"], "invalid choice"),
        ]:
            error = io.StringIO()
            with (
                self.subTest(options=options),
                patch.object(sys, "stderr", error),
                patch.object(sys, "argv", ["preview", str(folder), str(out), *options]),
            ):
                with self.assertRaises(SystemExit) as exc:
                    preview.main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(reason, error.getvalue())
                self.assertFalse(out.exists())

    def test_clip_starts_on_next_sample_including_off_grid_terminal_pose(self):
        m = dict(first_s=0.72, last_s=0.865)
        for seconds, index in ((0, 0), (0.05, 1), (0.0501, 2), (0.1, 2), (0.11, 3), (0.145, 3)):
            self.assertEqual(preview._first_frame(seconds, m), index)
        for invalid in (-1, float("nan"), float("inf"), 0.146):
            with self.assertRaises(ValueError):
                preview._first_frame(invalid, m)

    def test_cli_limit_and_json(self):
        args = ["preview", "input", "frames", "--renderer", "lumen", "--limit", "7"]
        self.enterContext(patch.dict(os.environ))
        self.enterContext(patch.object(sys, "argv", args))
        stdout = self.enterContext(patch.object(sys, "stdout", io.StringIO()))
        with patch.object(preview, "preview", return_value={"frames": 7}) as render:
            preview.main()
        render.assert_called_once_with(
            Path("input"),
            Path("frames"),
            limit=7,
            camera=None,
            view=None,
            mp4=False,
            device="auto",
            temperature=None,
            start=0.0,
            samples=None,
            renderer="lumen",
            compatible=False,
        )
        self.assertEqual(json.loads(stdout.getvalue()), {"frames": 7})


class Preview(unittest.TestCase):
    def setUp(self):
        try:
            import mujoco
            import numpy as np
            from PIL import Image
        except ImportError:
            self.skipTest("Requires MuJoCo, NumPy and Pillow")
        self.np = np
        self.model = mujoco.MjModel.from_xml_string("""<mujoco><option timestep="0.001"/><worldbody>
            <body name="base"><freejoint/><geom size=".1"/><camera name="head"/></body></worldbody></mujoco>""")
        self.data = mujoco.MjData(self.model)
        self.left = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        self.right = np.array([0.1, 0.0, 0.0, -0.5, 0.0, 0.0, -np.sqrt(0.75)])
        self.final = np.array([0.145, 0.0, 0.0, 0.5, 0.0, 0.0, np.sqrt(0.75)])
        self.samples = [(0.72, self.left), (0.82, self.right), (0.865, self.final)]
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "preview"
        self.image = Image

    def test_partial_interval_quaternion_and_streaming(self):
        it = iter(self.samples)
        gen = preview._poses(self.model, it, self.left, 0.72, 145)
        self.assertEqual(next(gen)[0], 0)
        self.assertEqual(it.__length_hint__(), 1)
        rest = list(gen)
        self.assertEqual([i for i, _ in rest], [1, 2])
        for i, pose in rest:
            self.assertAlmostEqual(pose[0], i / 20)
            self.assertAlmostEqual(self.np.linalg.norm(pose[3:]), 1.0)
            self.assertAlmostEqual(abs(pose[3]), self.np.cos(i * self.np.pi / 6))
        self.assertEqual(len(list(preview._poses(self.model, self.samples[:2], self.left, 0.72, 100))), 2)

    def test_native_rate_uses_recorded_poses(self):
        import mujoco

        samples = [(0.72, self.left), (0.77, self.right), (0.82, self.left), (0.865, self.final)]
        with (
            patch.object(mujoco, "mj_differentiatePos", side_effect=AssertionError),
            patch.object(mujoco, "mj_integratePos", side_effect=AssertionError),
        ):
            frames = list(preview._poses(self.model, samples, self.left, 0.72, 145, hz=20))
        self.assertEqual([i for i, _ in frames], [0, 1, 2])
        for i, pose in frames:
            self.np.testing.assert_array_equal(pose, samples[i][1])

    def test_reject_misaligned_or_incomplete_samples(self):
        for opening, samples in [
            (self.left, []),
            (self.left, self.samples[:-1]),
            (self.right, self.samples),
            (self.left, self.samples[::2]),
            (self.left, self.samples + self.samples[-1:]),
        ]:
            with self.assertRaises(ValueError):
                list(preview._poses(self.model, samples, opening, 0.72, 145))

    def test_exact_endpoint_and_empty_action(self):
        rows = [(0.72, self.left), (0.77, self.right), (0.82, self.left), (0.865, self.final)]
        poses = list(preview._poses(self.model, rows, self.left, 0.72, 145, hz=20, terminal=True))
        self.assertEqual(len(poses), 4)
        self.np.testing.assert_array_equal(poses[-1][1], self.final)
        opening = list(preview._poses(self.model, rows[:1], self.left, 0.72, 0, hz=20, terminal=True))
        self.assertEqual(len(opening), 1)

    def test_camera_selection_and_external_view(self):
        robot = NS(cameras=lambda: {"wrist": "x", "head_rgb": "y"}, colour_size=lambda n: (320, 240))
        backend = NS(robot=robot)
        self.assertEqual(preview._camera(backend, None, None), ("head_rgb", {"mj_camera": "y"}, (320, 240)))
        self.assertEqual(preview._camera(backend, "wrist", None)[0], "wrist")
        self.assertEqual(preview._camera(backend, "follow", None)[2], (1280, 720))
        self.assertEqual(preview._camera(backend, None, [0, 0, 1, 0, 0, 0])[2], (1280, 720))
        self.assertEqual(preview._camera(backend, None, [0, 0, 1, 0, 0, 0])[0], "external")
        with self.assertRaises(ValueError):
            preview._camera(backend, "unknown", None)

    def test_no_integrator_or_contact_search(self):
        import mujoco

        backend = NS(data=self.data, model=self.model, sim=Mock())
        with (
            patch.object(mujoco, "mj_step", side_effect=AssertionError),
            patch.object(mujoco, "mj_forward", side_effect=AssertionError),
            patch.object(mujoco, "mj_fwdPosition", side_effect=AssertionError),
        ):
            preview._apply_pose(backend, self.right, 0.74)
        self.assertAlmostEqual(self.data.body("base").xpos[0], 0.1)
        backend.sim.advance.assert_called_once_with(0.74)


class LumenPlayback(unittest.TestCase):
    def test_each_recorded_state_is_drawn_once_even_at_identical_pose(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        exp = Mock()
        exp.camera.return_value = dict(pos=[1, 2, 3])
        exp.frame_arrays.return_value = {"pose": 1}
        impl = NS(path=root, exp=exp, _draw=Mock(return_value=b"jpeg"))
        b = NS(data=object(), sim=NS(visual_state={}))
        for t, value in ((0.1, 1), (0.15, 0), (0.156, 1)):
            b.sim.visual_state = {"emission:lamp": value}
            result = preview._lumen_frame(impl, b, {"mj_camera": "head"}, (854, 480), "head", t)
            self.assertEqual(result, b"jpeg")
        captures = [call.args[0] for call in impl._draw.call_args_list]
        self.assertEqual([row.stamp for row in captures], [0.1, 0.15, 0.156])
        self.assertEqual([row.state["emission:lamp"] for row in captures], [1, 0, 1])
        self.assertFalse(list(root.iterdir()))
        impl._draw.side_effect = RuntimeError("readback")
        with self.assertRaisesRegex(RuntimeError, "readback"):
            preview._lumen_frame(
                impl, b, {"pos": [1, 2, 3], "look_at": [0, 0, 0], "fovy": 60}, (960, 540), "follow", 1.0
            )
        self.assertFalse(list(root.iterdir()))

    def test_lumen_rejects_cycles_settings(self):
        for options in (dict(device="cpu"), dict(samples=3)):
            with self.assertRaisesRegex(ValueError, "Vulkan"):
                preview.preview(Path("missing"), Path("output"), renderer="lumen", **options)


class FollowCameraTests(unittest.TestCase):
    def test_gap_moving_door_and_clear_path(self):
        import mujoco
        import numpy as np

        m = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody>
              <body pos="0.8 0.09 0">
                <joint type="slide" axis="0 1 0"/>
                <geom type="box" size=".02 .04 .3"/>
              </body>
            </worldbody></mujoco>""")
        d = mujoco.MjData(m)
        anchor = np.zeros(3)
        offset = np.array([1.6, 0.0, 0.0])
        # The centre misses the narrow door. A side probe should see it.
        for y, blocked in [(0.0, True), (0.8, False), (-0.09, True)]:
            d.qpos[0] = y
            mujoco.mj_fwdKinematics(m, d)
            before = d.qpos.copy()
            reach = preview._follow_clearance(m, d, anchor, offset)
            np.testing.assert_equal(d.qpos, before)
            if blocked:
                self.assertGreater(reach, 0.35)
                self.assertLess(reach, 0.42)
            else:
                self.assertEqual(reach, 1.0)

    def test_follow_pulls_in_now_and_recovers_in_eight_frames(self):
        import mujoco

        m = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody>
              <body pos="0 0 1">
                <freejoint/><geom size=".05"/><camera name="head"/>
              </body>
            </worldbody></mujoco>""")
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        backend = NS(model=m, data=d)
        with patch.object(preview, "_follow_clearance", side_effect=[0.0] + [1.0] * 8):
            _, reach = preview._follow(backend, "head", 1.0)
            self.assertEqual(reach, 0.0)
            for frame in range(1, 9):
                _, reach = preview._follow(backend, "head", reach)
                self.assertEqual(reach, frame / 8)


def test_follow_includes_balcony_porch_and_thresholds():
    import numpy as np

    bounds = preview._room_rectangles("s03")
    for origin, direction in [([1.5, 4.5], [0.0, -1.5]), ([7.9, 1.0], [0.8, 0.0])]:
        assert preview._inside_reach(bounds, origin, direction) == 1.0
    assert preview._inside_reach(bounds, [1.5, 4.5], [0.0, 1.8]) < 0.5
    assert np.isclose(preview._inside_reach(bounds, [7.9, 0.04], [1.0, 0.0]), 0.02)
    assert preview._inside_reach(bounds, [8.2, 0.04], [1.0, 0.0]) == 0.0


def test_follow_sees_wall_behind_robot_arm_without_mutating_geometry():
    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_string("""
      <mujoco><worldbody>
        <body name="robot"><freejoint/><geom size=".03" pos="0 0 -.5"/>
          <body name="arm"><geom pos=".32 0 0" size=".12"/></body>
        </body>
        <geom type="box" pos="1 0 0" size=".05 .8 .8"/>
      </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    old = model.geom_group.copy()
    args = (model, data, np.zeros(3), np.array([1.6, 0.0, 0.0]))
    assert preview._follow_clearance(*args) < 0.1
    assert abs(preview._follow_clearance(*args, model.body("robot").id) - 0.5) < 0.01
    np.testing.assert_array_equal(old, model.geom_group)
