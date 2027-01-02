"""Exercise the installed core in a fresh interpreter, independent of collection order."""

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from robocare import acceleration
from robocare.harness import config, records, runner


class RuntimeTests(TestCase):
    def test_thread_pool_matches_server(self):
        expected = acceleration.configure()
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(acceleration.configure, [None] * 4)), [expected] * 4)
        self.assertEqual(expected["dispatch"], "native" if expected["engine"] == "rm" else "python")

    def test_refuse_runtime_drift(self):
        selected = acceleration.configure()
        for key in ("native_sha256", "dispatch_sha256", "core", "dispatch", "engine"):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                runner.verify_runtime({"runtime": {**selected, key: "changed"}})
        with self.assertRaisesRegex(RuntimeError, "switch"):
            acceleration.configure("official" if selected["engine"] == "rm" else "rm")

    def test_configuration_frozen(self):
        raw = dict(name="run", select={}, models={"local": dict(harness="codex", model="local")})
        with self.assertRaisesRegex(config.ConfigError, "engine"):
            config.validate(dict(raw, engine="other"), ["demo"], ["tiago_dual"])
        cfg = config.validate(dict(raw, engine="rm"), ["demo"], ["tiago_dual"])
        with tempfile.TemporaryDirectory() as folder:
            config.freeze(cfg, folder)
            with self.assertRaisesRegex(config.ConfigError, "engine"):
                config.freeze(dict(cfg, engine="official"), folder)

    def test_motion_sync_retries_and_skips_clean_file(self):
        with tempfile.TemporaryDirectory() as folder, patch("os.fsync", side_effect=[OSError, None, None]) as sync:
            writer = records.MotionWriter(os.path.join(folder, "motion.bin"), 1)
            writer.add(0.0, [0.0])
            with self.assertRaises(OSError):
                writer.commit()
            writer.commit()
            writer.commit()
            self.assertEqual(sync.call_count, 2)
            writer.add(0.1, [1.0])
            writer.close()
            self.assertEqual(sync.call_count, 3)

    def test_clean_process_default(self):
        if not acceleration.LOCAL.is_dir():
            self.skipTest("Build and install RM to exercise the default runtime")
        code = """import json
from robocare.harness import runner
from robocare import acceleration
print(json.dumps(acceleration.configure()))
"""
        r = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(runner.ROOT),
            env=dict(os.environ, PYTHONPATH=runner.ROOT, MUJOCO_GL="disable"),
            check=True,
            text=True,
            capture_output=True,
        )
        runtime = json.loads(r.stdout)
        self.assertEqual((runtime["engine"], runtime["dispatch"]), ("rm", "native"))
        self.assertEqual(len(runtime["dispatch_sha256"]), 64)
