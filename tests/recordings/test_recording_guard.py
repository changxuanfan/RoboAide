"""Online recovery must never repair or remove an offline transcript."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from robocare.harness import batch, cli, records, runner, server


def contents(folder):
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir() if p.is_file()}


class RecordingGuardTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.manifest = self.folder / records.MANIFEST
        self.receipt = self.folder / records.RECORDING
        self.saved = {"schema_version": 1, "scene": {"id": "s02"}, "formal": False, "capture_only": True}
        self.manifest.write_text(json.dumps(self.saved))
        log = records.EpisodeRecords(self.folder)
        log.note("start")
        log.frame(0.2, lambda: [0.3], force=True)
        log.close()
        self.receipt.write_text('{"complete":true,"graded":false}')
        self.enterContext(patch.object(runner, "boundary_probe", side_effect=AssertionError("probe")))
        self.enterContext(patch.object(runner, "neutral_dir", side_effect=AssertionError("workspace")))
        self.enterContext(patch.object(runner, "read_json", side_effect=AssertionError("agent settings")))
        self.enterContext(patch.object(runner.subprocess, "Popen", side_effect=AssertionError("process")))
        self.enterContext(patch.object(records, "read_checkpoint", side_effect=AssertionError("checkpoint")))

    def check_legacy(self):
        d = self.folder
        before = contents(d)
        for fn in (
            runner.resume,
            runner.run,
            runner.run_model_tool,
            runner.state,
            records.EpisodeRecords.rewind,
            records.finish,
            records.EpisodeRecords,
            records.fold_process_log,
            lambda p: records.append_note(p, "unexpected"),
            lambda p: records.write_checkpoint(p, b"test"),
            lambda p: records.write_result(p, {}),
            lambda p: records.Log(p / records.LOG),
            lambda p: records.MotionWriter(p / records.MOTION, 1),
            lambda p: runner.build_episode(p, {}),
            lambda p: batch.check_owner({}, {}, "", p),
        ):
            with self.assertRaises(records.RunModeError, msg=str(fn)):
                fn(d)
            self.assertEqual(contents(d), before)
        with (
            redirect_stderr(io.StringIO()) as stderr,
            patch("robocare.harness.agent.rpc.Channel.from_fd", side_effect=AssertionError("channel")),
        ):
            self.assertEqual(cli.main(["resume", str(d)]), 2)
            self.assertEqual(server.main(["--run-dir", str(d), "--robot-fd", "0", "--resume"]), 2)
            self.assertEqual(server.main(["--run-dir", str(d), "--listen", str(d / "socket")]), 2)
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertFalse((d / "socket").exists())
        self.assertEqual(contents(d), before)

    def test_sealed_and_unfinished(self):
        self.check_legacy()
        (self.folder / records.RESULT).write_text("{}")
        (self.folder / records.CHECKPOINT).write_bytes(b"untouched")
        self.check_legacy()
        self.receipt.unlink()
        # A partial capture may also look like a torn online log. No repair allowed.
        with (self.folder / records.LOG).open("ab") as f:
            f.write(b"{")
        (self.folder / records.PROCESS_LOG).write_bytes(b"untouched")
        self.check_legacy()

    def test_receipt_even_if_manifest_disagrees(self):
        self.manifest.write_text(json.dumps({**self.saved, "capture_only": False}))
        self.receipt.write_bytes(b"{")
        self.check_legacy()
        self.receipt.unlink()
        self.receipt.symlink_to("missing")
        self.check_legacy()

    def test_unidentified_folders_are_preserved(self):
        self.receipt.unlink()
        self.manifest.unlink()
        self.check_legacy()
        for malformed in (
            "{",
            "null",
            "{}",
            '{"schema_version":1}',
            '{"capture_only":0}',
            '{"capture_only":true,"capture_only":false}',
        ):
            self.manifest.write_text(malformed)
            self.check_legacy()

    def test_ordinary_run_still_recovers(self):
        self.receipt.unlink()
        del self.saved["capture_only"]
        self.manifest.write_text(json.dumps(self.saved))
        self.assertEqual(runner.state(self.folder), "interrupted")
        with patch.object(records, "read_checkpoint", return_value=(None, None)):
            self.assertIsNone(records.EpisodeRecords.rewind(self.folder))
        self.assertEqual(runner.state(self.folder), "prepared")
        self.assertFalse((self.folder / records.MOTION).exists())
        records.append_note(self.folder, "start")
        records.write_result(self.folder, {"state": "finished"})
        records.finish(self.folder)
        self.assertEqual(runner.state(self.folder), "finished")
