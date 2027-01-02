"""The agent interpreter must be complete before setup runs a probe in it."""

import fcntl
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from robocare.harness.run_code import env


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
            for expected, target, mode in (
                ("old", local, 0o555),
                (lock, local, 0o755),
                (lock, Path(sys.executable), 0o555),
            ):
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

    def test_locked_package_versions_are_checked(self):
        lock = "example-name==1.2.3\nsecond==1\n"
        packages = [dict(name="second", version="1"), dict(name="Example_Name", version="1.2.3")]
        self.assertTrue(env._inventory_matches(packages, lock))
        self.assertFalse(env._inventory_matches(packages[:1], lock))
        packages[0]["version"] = "2"
        self.assertFalse(env._inventory_matches(packages, lock))

    def test_reusing_the_interpreter_allows_concurrent_workers(self):
        self.folder.mkdir(mode=0o700)
        (self.folder / "MANIFEST.json").touch()

        def probe(root, *, quiet):
            fd = os.open(self.folder, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            finally:
                os.close(fd)
            return True

        with patch.object(env, "check", side_effect=probe), patch.object(env, "_install") as install:
            self.assertEqual(env.build(self.root), str(self.folder))
            install.assert_not_called()

    def test_recheck_after_upgrading_preserves_a_concurrent_repair(self):
        self.folder.mkdir(mode=0o700)
        marker = self.folder / "MANIFEST.json"
        marker.write_text("repaired")
        with patch.object(env, "check", side_effect=[False, True]), patch.object(env, "_install") as install:
            self.assertEqual(env.build(self.root), str(self.folder))
            install.assert_not_called()
        self.assertEqual(marker.read_text(), "repaired")

    def test_corrupt_or_partial_install_is_preserved_then_rebuilt(self):
        self.folder.mkdir(mode=0o700)
        marker = self.folder / "MANIFEST.json"
        marker.write_text("{")
        self.folder.chmod(0o500)

        def install(folder, target):
            fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
            try:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            finally:
                os.close(fd)
            self.assertFalse(any(folder.iterdir()))
            self.assertEqual(folder, self.folder)
            return target

        with patch.object(env, "_install", side_effect=install) as build:
            self.assertEqual(env.build(self.root), str(self.folder))
            build.assert_called_once()
        self.assertEqual(next(Path(self.root).glob("*.incomplete-*/MANIFEST.json")).read_text(), "{")

    def test_ready_flag_published_after_permissions(self):
        from subprocess import CalledProcessError

        self.folder.mkdir(mode=0o700)
        with (
            patch.object(env.glob, "glob", return_value=["python"]),
            patch.object(env, "manifest", return_value=[{"name": "offline"}]),
            patch.object(env.subprocess, "run", side_effect=[None, None, None, CalledProcessError(1, "chmod")]),
            self.assertRaises(CalledProcessError),
        ):
            env.build(self.root)
        self.assertFalse((self.folder / "MANIFEST.json").exists())
        self.assertTrue((self.folder / ".manifest.tmp").exists())
