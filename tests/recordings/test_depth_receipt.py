"""Real depth raycast on a tiny world; no model, external assets, or graphics context."""

import hashlib
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import mujoco
import numpy as np

from robocare.harness import episode, records
from robocare.robots.tool_layer import LineupLayer
from tests.recordings.test_record_episode import World, task

CAM = "head_front_camera"
DEPTH = {"op": "depth", "data": {"camera": CAM}}


class ReceiptTests(TestCase):
    def setUp(self):
        self.enterContext(patch("robocare.cores.usable_cores", return_value=1))  # machine-independent raycast

    def make_episode(self, mode="quantized", *, memory=False, capture=False, debug=False):
        b = World()
        b.checkpoints, b.depth_threads = False, 1
        b.model = m = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody><geom type="box" size=".05 .65 .60" pos="2 0 0"/>
            <body name="robot/base"><camera name="robot/head_front_camera" fovy="42.5" xyaxes="0 -1 0 0 0 1"/>
            <camera name="robot/head_depth" pos="0 -.015 0" xyaxes="0 -1 0 0 0 1" fovy="58"/>
            <camera name="robot/wrist_left_depth" xyaxes="0 0 1 0 1 0"/>
            </body></worldbody></mujoco>""")
        b.data = d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        layer = b.robot = LineupLayer.__new__(LineupLayer)
        layer.m, layer.d, layer.b = m, d, b
        layer.rob = NS(name="tiago_dual", base_body=m.body("robot/base").id)
        layer.actions, layer.order, layer.ops = {}, [], {}
        layer._n, layer._cur, layer._res = 0, None, None
        layer.manual = lambda _: ""
        folder = None if memory else self.enterContext(tempfile.TemporaryDirectory())
        ep = episode.Episode(task(), b, records.EpisodeRecords(folder), debug=debug)
        self.addCleanup(ep.log.close)
        ep.grader = Mock() if not capture else None
        if mode is not None:
            ep.depth_archive = mode
        return ep

    def call(self, ep, args=DEPTH, **kw):
        ep._handed = None  # fixed model time; compare whole public replies exactly
        reply = ep.robot_call("robot", args, **kw)
        rows = ep.log.mem["call"] if ep.log.dir is None else list(records.records(ep.log.dir, "call"))
        return reply, rows[-1]

    def test_tiago_diagnostic_depth_matches_agent_including_misses(self):
        from robocare.robots.tiago_dual import Driver

        ep = self.make_episode()
        ep.b.episode_seed = 31
        response, _ = self.call(ep)
        expected = np.load(Path(ep.b.workspace_robot, response["result"]["path"]))
        driver = NS(m=ep.b.model, d=ep.b.data, prefix="robot/")
        actual = Driver.camera_image(driver, depth=True, seed=ep.b.episode_seed)
        self.assertTrue(np.isfinite(actual).any() and np.isnan(actual).any())
        np.testing.assert_array_equal(actual, expected)

    def test_tiago_d435_streams_and_previous_depth_name(self):
        ep = self.make_episode()
        robot = ep.b.robot
        rgb = robot._camera_info("rgb", CAM)["cameras"][CAM]
        depth = robot._camera_info("depth", "head_depth")["cameras"]["head_depth"]
        for intrinsics, expected in [
            (rgb["rgb_intrinsics"], (1280, 720, 42.5)),
            (depth["depth_intrinsics"], (424, 240, 58.0)),
        ]:
            self.assertEqual((intrinsics["width"], intrinsics["height"], intrinsics["fovy_deg"]), expected)
        self.assertEqual(depth["depth_nearest_m"], 0.105)
        self.assertIn("D435", depth["depth_model"])
        offset = np.linalg.inv(rgb["T_base_cam"]) @ depth["T_base_cam"]
        np.testing.assert_allclose(offset[:3, 3], [0.015, 0, 0], atol=1e-9)
        current, row = self.call(ep, dict(op="depth", data={"camera": "head_depth"}))
        previous, legacy = self.call(ep)
        self.assertEqual(row["depth_sha256"], legacy["depth_sha256"])
        for response in (current, previous):
            self.assertEqual(response["result"]["T_base_cam"], depth["T_base_cam"])
            self.assertEqual(response["result"]["intrinsics"], depth["depth_intrinsics"])

    def test_exact_bytes_private_only_and_idempotent_retry(self):
        ep = self.make_episode()
        raw = self.make_episode(None)
        self.assertEqual(ep.tools, raw.tools)
        wrist = dict(op="depth", data={"camera": "wrist_left_depth"})
        for i, args in enumerate((dict(DEPTH, call_id="named"), wrist), 1):
            reply, row = self.call(ep, args, key=str(i))
            plain, old = self.call(raw, args, key=str(i))
            self.assertEqual(reply, plain)
            self.assertEqual(reply, row["response"])
            self.assertEqual(reply["result"]["call_id"], ("named", "c1")[i - 1])
            self.assertTrue(reply["result"]["ok"])
            self.assertEqual(reply["result"]["shape"], ([240, 424], [424, 240])[i - 1])
            self.assertNotIn("depth_sha256", old)
            self.assertEqual(set(row) - set(old), {"depth_sha256"})
            self.assertEqual(row["state_hash"], old["state_hash"])
            path = Path(ep.b.workspace_robot, reply["result"]["path"])
            self.assertEqual(row["depth_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(path.read_bytes(), Path(raw.b.workspace_robot, plain["result"]["path"]).read_bytes())
            with patch.object(episode, "_depth_receipt", side_effect=AssertionError("retry read")):
                self.assertEqual(ep.robot_call("robot", args, key=str(i)), reply)
            self.assertEqual(len(list(records.records(ep.log.dir, "call"))), i)

    def test_no_receipts_on_raw_capture_memory_or_replay(self):
        with patch.object(episode, "_depth_receipt", side_effect=AssertionError("unexpected depth read")):
            for ep in [
                self.make_episode(None),
                self.make_episode("raw"),
                self.make_episode("unknown"),
                self.make_episode(True),
                self.make_episode(memory=True),
            ]:
                reply, row = self.call(ep)
                self.assertNotIn("depth_sha256", row)
                if ep.log.dir is None:
                    self.assertFalse(reply["result"]["ok"])
            ep = self.make_episode()
            for mute in (False, True):
                audit = dict(call=1, tool="robot", args=DEPTH, state_hash=ep.b.state_hash())
                self.assertFalse(ep.fast_forward([audit], mute=mute))
            self.call(ep, dict(op="camera_info", data={"camera": CAM}))
        self.assertIn("depth_sha256", self.call(ep)[1])

    def test_unknown_or_inconsistent_metadata_never_opens_a_path(self):
        ep = self.make_episode()
        bad, row = self.call(ep, dict(op="depth", data={"camera": "unknown"}))
        self.assertFalse(bad["result"]["ok"])
        self.assertNotIn("depth_sha256", row)
        reply, _ = self.call(ep)
        result = reply["result"]
        for change in (
            dict(ok=1),
            dict(ok=False),
            dict(camera=["bad"]),
            dict(dtype="float64"),
            dict(unit="mm"),
            dict(turned_quarters=False),
            dict(shape=[240.0, 424]),
            dict(shape=[424, 240]),
            dict(path="images/other.npy"),
            dict(path="images/depth_0002_head_front_camera.npy"),
            dict(path="../images/file.npy"),
            dict(path="/unknown.npy"),
        ):
            with self.subTest(change=change), patch.object(os, "open", side_effect=AssertionError("invalid path read")):
                self.assertIsNone(episode._depth_receipt(ep.log.dir, ep.b, DEPTH, dict(result=dict(result, **change))))
        self.assertIsNone(episode._depth_receipt(ep.log.dir, ep.b, dict(data={"camera": "unknown"}), reply))

    def test_io_failure_does_not_change_successful_camera_response(self):
        ep, raw = self.make_episode(), self.make_episode(None)
        with patch.object(os, "fdopen", side_effect=OSError("measurement unavailable")):
            reply, row = self.call(ep)
        self.assertTrue(reply["result"]["ok"])
        self.assertEqual(reply, self.call(raw)[0])
        self.assertNotIn("depth_sha256", row)

    def test_same_path_is_rehashed_without_trusting_later_contents(self):
        ep = self.make_episode()
        reply, row = self.call(ep)
        path = Path(ep.b.workspace_robot, reply["result"]["path"])
        old = path.read_bytes()

        def digest():
            return episode._depth_receipt(ep.log.dir, ep.b, DEPTH, reply)

        path.write_bytes(old[:-1])
        self.assertIsNone(digest())
        np.save(path, np.zeros((240, 424), dtype="<i4"))
        self.assertIsNone(digest())
        np.save(path, np.zeros((240, 424), dtype="<f4"))
        self.assertNotEqual(digest(), row["depth_sha256"])
        self.assertEqual(digest(), hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(list(records.records(ep.log.dir, "call"))[0]["depth_sha256"], hashlib.sha256(old).hexdigest())
        copy = path.with_suffix(".other")
        path.rename(copy)
        self.assertIsNone(digest())
        path.symlink_to(copy)
        self.assertIsNone(digest())
        path.unlink()
        path.hardlink_to(copy)
        self.assertIsNone(digest())
        path.unlink()
        copy.rename(path)
        images = path.parent
        images.rename(images.with_name("other"))
        images.symlink_to(images.with_name("other"))
        self.assertIsNone(digest())

    def test_active_workspace_relocation(self):
        ep = self.make_episode()
        reply, row = self.call(ep)
        ws = Path(ep.b.workspace_robot)
        moved = ws.with_name("scratch")
        ws.rename(moved)
        ws.symlink_to(moved)
        self.assertIsNone(episode._depth_receipt(ep.log.dir, ep.b, DEPTH, reply))
        # Simulate the neutral workspace without creating anything outside this fixture.
        moved.chmod(0o700)
        real_open = os.open
        target = "/var/tmp/ws-abc12345"

        def redirect(path, *args, **kwargs):
            return real_open(moved if path == target else path, *args, **kwargs)

        with patch.object(os, "readlink", return_value=target), patch.object(os, "open", side_effect=redirect):
            self.assertEqual(episode._depth_receipt(ep.log.dir, ep.b, DEPTH, reply), row["depth_sha256"])

    def test_catch_up_keeps_the_logged_file_and_advances_the_camera_sequence(self):
        ep = self.make_episode()
        reply, row = self.call(ep, key="saved")
        path = Path(ep.b.workspace_robot, reply["result"]["path"])
        before = path.read_bytes()
        ep.b.robot._nd = ep.b.robot._n = 0  # pre-call camera and command counters
        ep.s.update(calls=0, last_key=None, last_resp=None)
        with patch.object(np, "save", side_effect=AssertionError("rewrote a retained file")):
            self.assertEqual(ep.catch_up([row]), [])
            self.assertEqual(ep.robot_call("robot", DEPTH, key="saved"), reply)
        self.assertEqual(path.read_bytes(), before)
        next_reply, next_row = self.call(ep)
        self.assertEqual(next_reply["result"]["call_id"], "c2")
        self.assertEqual(next_reply["result"]["path"], f"images/depth_0002_{CAM}.npy")
        self.assertEqual(next_row["call"], 2)
        self.assertEqual(next_row["depth_sha256"], row["depth_sha256"])

    def test_debug_recovery_uses_the_verified_original_even_after_workspace_cleanup(self):
        from robocare.harness import media

        ep = self.make_episode(debug=True)
        reply, row = self.call(ep)
        path = Path(ep.b.workspace_robot, reply["result"]["path"])
        path.unlink()
        ep.b.robot._nd = ep.b.robot._n = ep.s["calls"] = 0
        self.assertEqual(ep.catch_up([row]), [])
        self.assertFalse(path.exists())
        (Path(ep.log.dir) / media._STAGE / path.name).write_bytes(b"corrupt")
        ep.b.robot._nd = ep.b.robot._n = ep.s["calls"] = 0
        with self.assertRaisesRegex(RuntimeError, "depth"):
            ep.catch_up([row])

    def test_catch_up_rejects_mismatch_instead_of_repairing_history(self):
        for mode in ("changed", "missing", "sequence", "command", "receipt", "regenerated"):
            with self.subTest(mode=mode):
                ep = self.make_episode()
                reply, row = self.call(ep, dict(DEPTH, call_id="named"))
                path = Path(ep.b.workspace_robot, reply["result"]["path"])
                ep.b.robot._nd = int(mode == "sequence")
                ep.s["calls"] = 0
                if mode == "changed":
                    data = path.read_bytes()
                    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                elif mode == "missing":
                    path.unlink()
                elif mode == "command":
                    row["args"]["call_id"] = "different"
                elif mode == "receipt":
                    del row["depth_sha256"]
                elif mode == "regenerated":
                    ep.b.episode_seed = 42
                before = path.read_bytes() if path.exists() else None
                with (
                    patch.object(np, "save", side_effect=AssertionError("overwrote history")),
                    self.assertRaisesRegex(RuntimeError, "depth"),
                ):
                    ep.catch_up([row])
                self.assertFalse(ep.log.mute)
                self.assertFalse(hasattr(ep.b, "_verify_depth"))
                self.assertEqual(path.read_bytes() if path.exists() else None, before)

    def test_workspace_free_replay_does_not_require_the_retained_npy(self):
        _, row = self.call(self.make_episode())
        replay = self.make_episode(memory=True)
        with (
            patch.object(episode, "_depth_receipt", side_effect=AssertionError("unexpected historical read")),
            patch.object(np, "save", side_effect=AssertionError("unexpected replay file")),
        ):
            self.assertEqual(replay.catch_up([row]), [])
            self.assertEqual(replay.log.mem["call"], [])
