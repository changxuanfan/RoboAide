"""Completed artifacts can be replayed without temporary agent observations."""

import hashlib
import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from robocare.harness import offline, records, retention
from robocare.robots import tool_layer


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "episode"
        self.work = self.root / "workspace"
        self.work.mkdir(parents=True)
        (self.root / "egress").mkdir()
        (self.root / "egress/egress.jsonl").write_text("private proxy log")
        for name in ("head.jpg", "depth_0001_head.npy", "agent.json", "scratch.py"):
            (self.work / name).write_bytes(b"temporary")
        (self.root / records.MANIFEST).write_text(json.dumps(dict(scene=dict(id="s02"), retention="minimal")))
        (self.root / records.PROCESS_LOG).write_text("private transcript")
        log = records.EpisodeRecords(str(self.root))
        try:
            log.note("start")
            log.note("model_session", id="private session")
            log.frame(0.0, lambda: [0.0], lambda: {"lamp": True}, force=True)
            log.image(dict(path="head.jpg"))
            event = dict(type="tool_call", src="robot", tool="run_code", args=dict(code="print(42)"))
            log.event(event)
            log.call(
                dict(
                    call=1,
                    tool="run_code",
                    args=event["args"],
                    response=dict(result=dict(ok=True, exit_code=0, stdout="private reply", stderr="private warning")),
                )
            )
            log.call(dict(call=2, tool="robot", args=dict(op="joints", data={"q": [1]}), response={"state": [2]}))
            log.note("timeline", timeline=[])
            log.result(dict(state="finished", recording=dict(review="video")))
        finally:
            log.close()

    def test_cleanup_and_replay_evidence(self):
        self.assertTrue(self.work.exists())
        self.assertIn("private reply", (self.root / records.LOG).read_text())
        a = records.finish(self.root)
        self.assertEqual(records.finish(self.root), a)
        self.assertEqual({p.name for p in self.root.iterdir()}, set(records.CORE_FILES))
        self.assertNotIn("private", (self.root / records.LOG).read_text())
        arc = records.seal(self.root)
        self.assertTrue(records.check_sealed(self.root, arc))
        with tarfile.open(arc) as tar:
            self.assertEqual(sorted(tar.getnames()), ["log.jsonl.gz", "manifest.json", "motion.bin.gz", "result.json"])
        rows = list(records.read_log(arc))
        calls = list(records.records(arc, "call"))
        self.assertEqual(calls[-1]["args"], dict(op="joints", data={"q": [1]}))
        self.assertEqual(len(calls[-1]["response_sha256"]), 64)
        self.assertFalse(any("response" in r or r["k"] == "image" for r in rows))
        self.assertEqual(list(records.records(arc, "visual"))[0]["state"], {"lamp": True})
        self.assertNotIn("args", next(records.records(arc, "event")))
        with tarfile.open(arc, "a") as tar:
            tar.addfile(tarfile.TarInfo("workspace/depth.npy"))
        self.assertFalse(records.check_sealed(self.root, arc))

    def add_call(self, code, **result):
        log = records.Log(self.root / records.LOG)
        try:
            log.append(dict(k="call", tool="run_code", args=dict(code=code), response=dict(result=result)))
        finally:
            log.close()

    def test_python_shared_sources_retry_and_output_limits(self):
        self.add_call("print(42)", ok=True, exit_code=0, stdout="private" * 800)
        self.add_call(
            "fail()", ok=False, exit_code=1, stdout="private", stderr="private\nValueError: " + "\u9519" * 600
        )
        self.add_call("spin()", ok=False, error="stopped after 30.0 s")
        self.add_call("exit(2)", ok=False, exit_code=2)
        (self.work / "scratch.py").write_bytes(b"print(42)")
        helpers = self.work / "lib"
        helpers.mkdir()
        (helpers / "estimate.py").write_bytes(b"# helper\r\n")
        for folder in (".pkgs", ".cache", ".home", "tmp", ".venv", "vendor", "__pycache__"):
            (self.work / folder).mkdir()
            (self.work / folder / "ignore.py").write_text("private dependency")
        (self.work / "link.py").symlink_to(self.root / records.PROCESS_LOG)
        (self.work / "linked").symlink_to(self.work / ".pkgs")
        os.link(self.root / records.PROCESS_LOG, self.work / "hardlink.py")
        os.mkfifo(self.work / "pipe.py")
        retention.compact(self.root)
        before = (self.root / records.LOG).read_bytes()
        records.finish(self.root)
        self.assertEqual((self.root / records.LOG).read_bytes(), before)
        self.assertNotIn(b"private", before)
        self.assertEqual(before.count(b"print(42)"), 1)
        arc = records.seal(self.root)
        (table,) = [r for r in records.records(arc, "note") if r["what"] == "agent_python"]
        self.assertEqual(len(table["sources"]), 5)
        key = hashlib.sha256(b"print(42)").hexdigest()
        self.assertEqual(set(table["files"]), {"scratch.py", "lib/estimate.py"})
        self.assertEqual(table["files"]["scratch.py"], key)
        self.assertEqual(table["sources"][table["files"]["lib/estimate.py"]], "# helper\r\n")
        a, b, failed, timeout, exited = [r["python"] for r in records.records(arc, "call") if r["tool"] == "run_code"]
        self.assertEqual(a, b)
        self.assertEqual(a, dict(ok=True, exit_code=0, source_sha256=key))
        self.assertEqual(failed["exception_type"], "ValueError")
        self.assertEqual(failed["stderr_tail"], "\u9519" * 170)
        self.assertEqual(timeout["exception_type"], "TimeoutError")
        self.assertNotIn("exception_type", exited)

    def test_python_sensitive_data_and_oversized_file(self):
        secret = "sk-" + "a" * 40
        self.add_call(secret, ok=False, stderr="RuntimeError: " + secret)
        with (self.work / "huge.py").open("wb") as f:
            f.truncate(1 << 30)
        records.finish(self.root)
        arc = records.seal(self.root)
        self.assertNotIn(secret, (self.root / records.LOG).read_text())
        (table,) = [r for r in records.records(arc, "note") if r["what"] == "agent_python"]
        self.assertEqual(table["skipped"], {"huge.py": "size"})
        info = list(records.records(arc, "call"))[-1]["python"]
        self.assertEqual(table["sources"][info["source_sha256"]], dict(omitted="credential"))
        self.assertNotIn("stderr_tail", info)
        self.assertEqual(info["exception_type"], "RuntimeError")

    def test_credential_pattern_ignores_ordinary_words(self):
        for text in (
            b"task-check-the-refrigerator-drawer-and-close-it",
            b"risk-" + b"a" * 40,
            b"desk-ant-" + b"b" * 30,
        ):
            self.assertIsNone(records.SECRET_TEXT.search(text))
        for text in (b"key=sk-" + b"a" * 40, b'"sk-ant-' + b"b" * 30 + b'"', b"ghp_" + b"c" * 36):
            self.assertIsNotNone(records.SECRET_TEXT.search(text))

    def test_recovery_keeps_workspace_if_sources_missing(self):
        retention.compact(self.root)
        path = self.root / records.LOG
        path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:-1]))
        with self.assertRaisesRegex(records.SealError, "Broken Python source references"):
            records.finish(self.root)
        self.assertTrue(self.work.exists())

    def test_torn_log_blocks_cleanup(self):
        path = self.root / records.LOG
        original = path.read_bytes() + b"broken"
        path.write_bytes(original)
        with self.assertRaises(records.SealError):
            records.finish(self.root)
        self.assertEqual(path.read_bytes(), original)
        self.assertTrue(self.work.exists())

    def test_torn_motion_blocks_cleanup(self):
        path = self.root / records.MOTION
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(records.SealError, "Incomplete motion"):
            records.finish(self.root)
        self.assertTrue(self.work.exists())
        self.assertIn("private reply", (self.root / records.LOG).read_text())

    def test_old_runs_are_not_projected(self):
        (self.root / records.MANIFEST).write_text(json.dumps(dict(scene=dict(id="s02"))))
        records.finish(self.root)
        self.assertTrue(self.work.exists())
        self.assertIn("private reply", (self.root / records.LOG).read_text())

    def test_lidar_unavailable(self):
        rob = SimpleNamespace(
            name="tiago_dual",
            driver=SimpleNamespace(return_home=None),
            base_velocity=None,
            joints=None,
            gripper=None,
            estop=None,
        )
        with patch.object(tool_layer, "text", return_value=""):
            self.assertNotIn("laser_scan", tool_layer._ops(rob))
        for op in ("laser_scan", "lidar_scan"):
            with self.assertRaises(ValueError):
                offline.check_call("robot", {"op": op, "data": {}})
