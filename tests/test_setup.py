"""The agent interpreter must be complete before setup runs a probe in it."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from roboaide.harness.run_code import env


class AgentEnvironmentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.folder = Path(env.env_dir(self.root))

    def test_missing_or_partial(self):
        self.assertFalse(env.check(self.root))
        self.folder.mkdir(mode=0o700)
        self.assertFalse(env.check(self.root))

    def test_environment_link(self):
        self.folder.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(SystemExit):
            env.build(self.root)
        self.assertFalse(env.check(self.root))

    def test_validate_before_invoking_python(self):
        for sub in ("bin", "lib", "python"):
            (self.folder / sub).mkdir(parents=True)
        manifest = self.folder / "MANIFEST.json"
        lock = hashlib.sha256(Path(env.LOCK).read_bytes()).hexdigest()
        local = self.folder / "python" / "python3"
        local.touch()
        executable = self.folder / "bin" / "python"
        self.addCleanup(self.folder.chmod, 0o700)
        self.addCleanup((self.folder / "lib").chmod, 0o700)
        with patch.object(env.subprocess, "run") as run:
            for expected, target, mode in (("old", local, 0o555), (lock, local, 0o755), (lock, Path(sys.executable), 0o555)):
                self.folder.chmod(0o700)
                manifest.write_text(json.dumps({"lock_sha256": expected}))
                executable.unlink(missing_ok=True)
                executable.symlink_to(target)
                (self.folder / "lib").chmod(mode)
                self.folder.chmod(mode)
                self.assertFalse(env.check(self.root))
                run.assert_not_called()

    def test_environment_is_per_owner_and_reuses_only_owned_legacy(self):
        lock = hashlib.sha256(Path(env.LOCK).read_bytes()).hexdigest()
        legacy = Path(self.root) / ("pyenv-" + lock[:12])
        legacy.mkdir(mode=0o700)
        (legacy / "MANIFEST.json").write_text("{}")
        self.assertEqual(Path(env.env_dir(self.root)), legacy)
        with patch.object(env.os, "getuid", return_value=legacy.stat().st_uid + 1):
            self.assertNotIn(Path(env.env_dir(self.root)), (legacy, self.folder))
