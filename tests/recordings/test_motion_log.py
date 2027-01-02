"""A common recorder for both modes. Only Debug has a camera archive."""

import io
import json
import os
import struct
import tarfile
import tempfile
import zlib
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np

from robocare.harness import media, records, review
from robocare.harness.episode import Episode
from tests.recordings.test_record_episode import World, task


class MotionLogTests(TestCase):
    def episode(self, debug, *, unstable=False):
        # Sealing stages and publishes the tar beside the run. Keep both
        # inside this test's directory, even with concurrent engine suites.
        folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / "run"
        folder.mkdir()
        (folder / "manifest.json").write_text(
            json.dumps(
                dict(
                    scene={"id": "s02"},
                    task={"id": task().id},
                    randomization={"episode": 0},
                    retention="minimal",
                    review="video",
                    debug=debug,
                )
            )
        )
        b = World()
        b.robot.abort = Mock()
        b.sim.visual_state = {"screen": "01", "lamp": True}
        b.robot.tool_specs = lambda _: [dict(name="robot", parameters={"type": "object"})]
        b.robot.result = lambda: dict(ok=True, sensor={"measured_n": [9876.543], "status": "±"})
        log = records.EpisodeRecords(folder)
        self.addCleanup(log.close)
        log.note("start")
        ep = Episode(task(), b, log, debug=debug)
        ep.begin()
        b.sim.visual_state.update(screen="02")
        del b.sim.visual_state["lamp"]
        b.drain_events = Mock(side_effect=lambda: [dict(type="sound", t=b.t, kind="bell")] if b.t == 0.05 else [])
        b.unstable = unstable
        return folder, ep

    def finish(self, folder, ep):
        command = dict(op="gripper", data=dict(force_n=12.5))
        result = ep.robot_call("robot", command)
        if not result.get("finished"):
            self.assertEqual(result["result"]["sensor"]["measured_n"], [9876.543])
            ep.robot_call("done", {"outcome": "completed"})
        ep.log.close()
        records.finish(folder)
        self.assertEqual(records.finish(folder), records.read_result(folder)["files"])
        return records.seal(folder)

    def test_end_flushes_sound_after_last_regular_sample(self):
        folder, ep = self.episode(False)
        ep.b.drain_events = Mock(return_value=[dict(t=ep.b.t, type="sound", kind="chime")])
        ep.robot_call("done", {"outcome": "completed"})
        ep.log.close()
        records.finish(folder)
        self.assertEqual([r["kind"] for r in records.records(folder, "event") if r["type"] == "sound"], ["chime"])

    def test_identical_trajectories_and_sparse_display_changes(self):
        saved = []
        for debug in (True, False):
            folder, ep = self.episode(debug)
            archive = self.finish(folder, ep)
            self.assertTrue(records.check_sealed(folder, archive))
            summary = review.inspect(archive)
            self.assertEqual(summary["sounds"], 1)
            self.assertEqual(summary["motion"]["frames"], 4)
            rows = list(records.read_log(folder))
            self.assertNotIn("9876.543", json.dumps(rows))
            self.assertEqual([r["change"] for r in rows if "change" in r], [{"screen": "02"}])
            self.assertTrue(all("evidence" not in r and "response" not in r for r in rows))
            self.assertNotIn("grade", records.read_result(folder))
            self.assertFalse((folder / media.ARCHIVE).exists())
            visuals = [r["state"] for r in records.records(archive, "visual")]
            self.assertEqual(visuals, [{"lamp": True, "screen": "01"}, {"screen": "02"}])
            saved.append((visuals, (folder / records.MOTION).read_bytes()))
        self.assertEqual(*saved)

    def test_archive_has_no_host_metadata(self):
        for debug in (True, False):
            folder, ep = self.episode(debug)
            manifest = records.online_manifest(folder)
            manifest["scene"]["options"] = dict(render_cache=str(folder / "local-library"), render_device="auto")
            (folder / records.MANIFEST).write_text(json.dumps(manifest))
            archive = Path(self.finish(folder, ep))
            options = records.read_json_member(archive, records.MANIFEST)["scene"]["options"]
            self.assertEqual(options, dict(render_cache=None, render_device="auto"))
            self.assertTrue(records.check_sealed(folder, archive))
            with tarfile.open(archive) as stream:
                for member in stream:
                    self.assertEqual((member.uid, member.gid, member.mtime), (0, 0, 0))
                    self.assertEqual((member.uname, member.gname), ("", ""))
                    self.assertNotIn("mtime", member.pax_headers)
                    self.assertFalse(Path(member.name).is_absolute())
            before = archive.read_bytes()
            for file in folder.iterdir():
                if file.is_file():
                    os.utime(file, (100, 100))
            records.seal(folder, archive)
            self.assertEqual(before, archive.read_bytes())

    def test_only_requested_camera_bytes_survive(self):
        folder, ep = self.episode(True)
        original = np.array([[0.1234, np.nan, 3.14]], dtype="<f4")
        ep.b.record_depth("images/depth_0001_head.npy", original, ep.b.t)
        media.capture(ep.log, "images/0001_head.jpg", b"original jpeg", ep.b.t)
        workspace = folder / "workspace" / "images"
        workspace.mkdir(parents=True)
        (workspace / "0001_head.jpg").write_bytes(b"changed by agent")
        (workspace / "other.jpg").write_bytes(b"unrelated")
        self.assertFalse((folder / media.ARCHIVE).exists())
        archive = self.finish(folder, ep)
        self.assertTrue(records.check_sealed(folder, archive))
        self.assertTrue(records.check_depth_archive(archive, "raw"))
        self.assertEqual(review.inspect(archive)["debug"], True)
        self.assertFalse(workspace.exists())
        with ZipFile(folder / media.ARCHIVE) as z:
            self.assertTrue(all(item.date_time == (1980, 1, 1, 0, 0, 0) for item in z.infolist()))
            self.assertEqual(set(z.namelist()), {"depth_0001_head.npy", "0001_head.jpg", "index.json"})
            self.assertEqual(z.read("0001_head.jpg"), b"original jpeg")
            arr = np.load(io.BytesIO(z.read("depth_0001_head.npy")), allow_pickle=False)
            np.testing.assert_array_equal(arr, original)

    def test_debug_missing_camera_refuses_cleanup(self):
        folder, ep = self.episode(True)
        media.capture(ep.log, "images/0001_head.jpg", b"first", ep.b.t)
        (folder / media._STAGE / "0001_head.jpg").write_bytes(b"second")
        with self.assertRaises(records.SealError):
            self.finish(folder, ep)
        self.assertTrue((folder / media._STAGE).exists())

    def test_divergence_keeps_last_good_motion(self):
        folder, ep = self.episode(False, unstable=True)
        archive = self.finish(folder, ep)
        info = review.inspect(archive)
        self.assertEqual(info["instability"]["step"], 1)
        self.assertEqual(info["motion"]["frames"], 1)

    def test_reject_corrupt_motion(self):
        folder, ep = self.episode(False)
        self.finish(folder, ep)
        with (folder / records.MOTION).open("ab") as f:
            f.write(b"torn")
        with self.assertRaises(records.RunModeError):
            review.inspect(folder)

    def test_clock_grid_survives_a_day_of_simulated_time(self):
        # Binary64 accumulation over 65.5 million additions of .001 s.
        t0, steps = 0.72, 65_536_000
        drifted = t0 + steps / 1000 - 0.0001063
        self.assertTrue(records.matches_tick(drifted, t0, steps))
        self.assertFalse(records.matches_tick(drifted, t0, steps - 1))
        self.assertFalse(records.matches_tick(drifted, t0, steps + 1))
        self.assertFalse(records.matches_tick(float("nan"), t0, steps))
        folder, ep = self.episode(False)
        ep.s.update(t0=t0, steps=steps)
        ep.b.t = drifted
        ep._frame()
        ep.log.commit()
        _, frames = records.read_motion(folder)
        self.assertEqual(list(frames)[-1][0], t0 + steps / 1000)
        ep.b.t += 0.001
        with self.assertRaisesRegex(ValueError, "Physics clock"):
            ep._frame(force=True)

    def test_reject_extra_frame_even_inside_roundoff_tolerance(self):
        folder, ep = self.episode(False)
        self.finish(folder, ep)
        receipt = records.read_result(folder)["recording"]
        path = folder / records.MOTION
        info = review._motion(folder, receipt, path.stat().st_size)
        with path.open("ab") as stream:
            stream.write(records._frame(2, struct.pack("<dI", info["last_s"] + 1e-8, 0)))
        with self.assertRaisesRegex(records.RunModeError, "Extra frame"):
            review._motion(folder, receipt, path.stat().st_size)

    def test_seal_spills_and_cleans_up_on_failure(self):
        folder, ep = self.episode(False)
        archive = Path(self.finish(folder, ep))
        original = archive.read_bytes()
        with patch.object(records, "SPOOL_BYTES", 1):
            records.seal(folder)
        self.assertEqual(archive.read_bytes(), original)
        with patch.object(tarfile.TarFile, "addfile", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                records.seal(folder)
        self.assertEqual(archive.read_bytes(), original)
        self.assertEqual(list(archive.parent.glob(".seal-*")), [])
        with self.assertRaises(records.SealError):
            records.seal(folder, folder / records.MOTION)
        self.assertTrue(records.check_sealed(folder, archive))

    def test_review_rejects_duplicate_member_even_if_bytes_match(self):
        folder, ep = self.episode(False)
        archive = self.finish(folder, ep)
        with tarfile.open(archive, "a") as duplicate:
            duplicate.add(folder / records.RESULT, arcname=records.RESULT)
        self.assertFalse(records.check_sealed(folder, archive))
        with self.assertRaisesRegex(records.RunModeError, "inventory"):
            review.inspect(archive)
        with self.assertRaisesRegex(records.SealError, "inventory"):
            records.check_depth_archive(archive, "raw")

    def test_receipt_must_match_counted_calls_and_termination(self):
        folder, ep = self.episode(False)
        self.finish(folder, ep)
        result = records.read_result(folder)
        for changes in (dict(calls=result["calls"] + 1), dict(reason="budget_time")):
            records.write_result(folder, dict(result, **changes))
            with self.assertRaisesRegex(records.RunModeError, "receipt"):
                review.inspect(folder)

    def test_reject_non_object_journal_records_even_with_valid_crc(self):
        folder, ep = self.episode(False)
        assert ep.log.log is not None
        with self.assertRaisesRegex(TypeError, "JSON object"):
            ep.log.log.append(["not a record"])
        for raw in (b"[]", b"1", b'"value"'):
            line = b'{"crc":"%08x","rec":%s}' % (zlib.crc32(raw), raw)
            self.assertIsNone(records._parse_line(line))

    def test_malformed_receipt_or_inventory(self):
        folder, ep = self.episode(False)
        self.finish(folder, ep)
        original = records.read_result(folder)
        for value in ([], dict(original, files=list(original["files"]))):
            (folder / records.RESULT).write_text(json.dumps(value))
            with self.assertRaises(records.RunModeError):
                review.inspect(folder)

    def test_invalid_sound_cannot_be_verified_for_playback(self):
        folder, ep = self.episode(False)
        ep.b.drain_events = Mock(return_value=[dict(type="sound", kind=1, t=0.0)])
        with self.assertRaisesRegex(records.RunModeError, "sound"):
            self.finish(folder, ep)
        self.assertNotIn("files", records.read_result(folder))


def test_two_rolling_snapshot_writes_keep_full_motion_and_device_history(tmp_path):
    """Ten simulated minutes fit in one timeline, independent of wall-clock recovery."""
    (tmp_path / "manifest.json").write_text(json.dumps(dict(scene={"id": "s02"}, retention="minimal", review="video")))
    writer = records.EpisodeRecords(tmp_path)
    try:
        for i in range(12001):
            writer.frame(
                i / 20, lambda: np.array([i], dtype=float), lambda: {"lamp": 5999 <= i < 6001, "screen": str(i // 6000)}
            )
            if i in (6000, 12000):
                writer.commit()
                records.write_checkpoint(tmp_path, str(i).encode())
    finally:
        writer.close()
    assert records.read_checkpoint(tmp_path) == b"12000"
    (tmp_path / records.RESUME).unlink()
    header, rows = records.read_motion(tmp_path)
    assert header["fps"] == 20
    assert [v[0] for t, v in rows] == list(range(12001))
    states = [(r["t"], r["state"]["lamp"], r["state"]["screen"]) for r in records.records(tmp_path, "visual")]
    assert states == [
        (0.0, False, "0"),
        (299.95, True, "0"),
        (300.0, True, "1"),
        (300.05, False, "1"),
        (600.0, False, "2"),
    ]
