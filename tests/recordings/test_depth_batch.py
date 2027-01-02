"""Synthetic batch archive lifecycle. No model, robot, scene files or network."""

import importlib.util
import json
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from robocare import acceleration
from robocare.harness import batch, config, records, runner

codec = unittest.skipUnless(importlib.util.find_spec("zstandard"), "Optional depth codec")


class DepthBatch(unittest.TestCase):
    def setUp(self):
        # This synthetic archive fixture has no physical device allocation.
        self.enterContext(patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.raw = dict(
            name="trial",
            select={},
            models={"demo": dict(harness="codex", model="unused")},
            machine={"runs_dir": str(self.root)},
        )
        self.cfg = self.setting(depth_archive="quantized")
        (self.ep,) = config.episodes(self.cfg)
        self.name = config.episode_name(self.ep)
        self.folder = self.root / "trial"
        self.original = self.folder / self.name
        self.tar = self.folder / (self.name + ".tar")
        self.index = self.folder / batch.INDEX
        task = SimpleNamespace(
            id="demo",
            scene="s01",
            dir=str(self.root),
            calibration=None,
            public={"tool_profile": "standard"},
            meta={"class": "demo", "split": "dev"},
            hashes=lambda: dict(task="example"),
        )
        self.enterContext(patch("robocare.harness.task.Task", return_value=task))
        self.enterContext(patch.object(runner, "realize", return_value={"episode": 0}))
        self.enterContext(patch.object(runner, "code_version", return_value={"tree_sha": "test"}))
        self.enterContext(patch.object(runner, "scene_options", return_value={"robot": "tiago_dual"}))
        self.enterContext(patch.object(runner.fetch, "require_robot_sources"))
        self.enterContext(patch.object(batch, "depth_threads", return_value=1))
        self.launch = self.enterContext(patch.object(runner, "run_model_tool", side_effect=self.finish))

    def setting(self, **dev):
        cfg = config.validate(dict(self.raw, dev=dev), ["demo"], ["tiago_dual"])
        runtime = acceleration.configure()
        return dict(cfg, runtime=runtime, engine=runtime["engine"])

    def finish(self, folder, **kwargs):
        self.assertFalse(self.tar.exists())
        log = records.EpisodeRecords(folder)
        try:
            log.note("start", assets_digest="example", model_fingerprint="test", randomization={})
            log.frame(0.0, lambda: [0.0], dict, layout="qpos:1,mocap_pos:0,mocap_quat:0", force=True)
            log.call(dict(call=1, calls=0, counted=False, tool="done", args={}, steps=0, over="done", elapsed_s=0.0))
            log.result(
                dict(
                    state="finished",
                    reason="done",
                    calls=0,
                    recording=dict(
                        task_id="demo",
                        review="video",
                        terminated="done",
                        images_taken=0,
                        perf=dict(
                            steps=0,
                            wall_step_s=0.0,
                            wall_loop_s=0.0,
                            step_ms=0.0,
                            images=dict(n=0),
                            target_wall_us_per_step=1000,
                            pacing=dict(live_s=0.0, sleep_s=0.0, slow_s=0.0, excess_s=0.0, realtime_factor=0.0),
                        ),
                        efficiency=dict(robot_calls=0, sim_time_s=0.0, model_time_s=0.0, elapsed_s=0.0),
                    ),
                )
            )
        finally:
            log.close()

    def execute(self, cfg=None):
        return batch.run(cfg or self.cfg, str(self.root), say=lambda _: None)

    def test_disk_full_during_preparation_can_retry(self):
        real_write = runner.write_json

        def write(path, *args, **kwargs):
            if Path(path).name == records.MANIFEST:
                raise OSError("no space")
            return real_write(path, *args, **kwargs)

        cfg = self.setting(profile="standard")
        with patch.object(runner, "write_json", write):
            try:
                self.execute(cfg)
            except OSError as error:
                self.assertIn("no space", str(error))
        self.assertFalse(self.original.exists())
        self.assertEqual(self.execute(cfg)["sealed"], 1)

    def test_opt_in_is_frozen_and_never_formal(self):
        self.assertTrue(self.setting()["formal"])
        self.assertNotIn("depth_archive", self.setting()["dev"])
        self.assertFalse(self.cfg["formal"])
        for mode in ("", None, True, "head", "lossless", "QUANTIZED"):
            with self.subTest(mode=mode), self.assertRaisesRegex(config.ConfigError, "dev.depth_archive"):
                self.setting(depth_archive=mode)
        for key, name in [("tasks", "demo"), ("models", "demo"), ("robots", "tiago_dual")]:
            with self.subTest(key=key), self.assertRaisesRegex(config.ConfigError, "twice"):
                config.validate(dict(self.raw, select={key: [name, name]}), ["demo"], ["tiago_dual"])
        with self.assertRaises(config.ConfigError):
            config.with_machine(self.cfg, {"depth_archive": "raw"})
        with self.assertRaises(config.ConfigError):
            batch.check_inputs(dict(self.cfg, formal=True))
        with self.assertRaises(ValueError):
            runner.prepare_run("demo", formal=True, depth_archive="quantized")
        for formal in (True, None):
            with self.assertRaises(ValueError):
                runner.build_episode(None, dict(formal=formal, depth_archive="quantized"))
        self.folder.mkdir()
        (self.folder / "legacy").touch()
        with self.assertRaises(config.ConfigError):
            config.freeze(self.cfg, self.folder)
        config.freeze(self.setting(depth_archive="raw"), self.folder)
        with self.assertRaises(config.ConfigError):
            config.freeze(self.cfg, self.folder)
        self.launch.assert_not_called()

    def test_raw_keeps_legacy_format_and_dependency_is_lazy(self):
        probe = Mock()
        with patch.dict(sys.modules, {"zstandard": None}):
            with self.assertRaisesRegex(config.ConfigError, "zstandard"):
                batch.run(self.cfg, str(self.root), before_start=probe)
            probe.assert_not_called()
            self.launch.assert_not_called()
            self.assertEqual(self.execute(self.setting(depth_archive="raw"))["sealed"], 1)
        self.assertNotIn("depth_archive", json.loads(self.index.read_text()))
        self.assertNotIn("depth_archive", records.read_json_member(self.tar, records.MANIFEST))
        with tarfile.open(self.tar) as arc:
            self.assertNotIn("depth_archive/index.json", arc.getnames())
        with self.assertRaises(records.SealError):
            batch.check_owner(self.cfg, self.ep, str(self.root), self.tar)

    @codec
    def test_verified_index_and_resume(self):
        self.assertEqual(self.execute()["sealed"], 1)
        self.assertFalse(self.original.exists())
        row = json.loads(self.index.read_text())
        self.assertEqual(row["depth_archive"], "quantized")
        m = records.read_json_member(self.tar, records.MANIFEST)
        self.assertEqual(m["depth_archive"], "quantized")
        self.assertIs(m["formal"], False)
        backend = SimpleNamespace(model=None, info={}, obs_keys=lambda: ())
        with (
            patch.object(runner, "build_backend", return_value=(backend, {})),
            patch("robocare.harness.episode.Episode", return_value=SimpleNamespace()),
            patch.object(runner, "fingerprint"),
            patch.object(runner, "motion_binding"),
            patch.object(runner, "assets_digest"),
        ):
            self.assertEqual(runner.build_episode(None, m).depth_archive, "quantized")
        with patch.object(records, "check_depth_archive", side_effect=records.SealError("corrupt")):
            for line in (json.dumps(row), ""):
                self.index.write_text(line)
                with self.assertRaisesRegex(records.SealError, "corrupt"):
                    self.execute()
        del row["depth_archive"]
        self.index.write_text(json.dumps(row))
        with self.assertRaisesRegex(records.SealError, "depth_archive"):
            self.execute()
        self.index.write_text("")
        self.assertEqual(self.execute()["sealed"], 1)
        self.tar.rename(self.root / "held.tar")
        with self.assertRaisesRegex(records.SealError, "missing indexed"):
            self.execute()
        self.launch.assert_called_once()

    @codec
    def test_legacy_folder_rejected_before_probe(self):
        duplicate = dict(self.cfg, select=dict(self.cfg["select"], models=["demo", "demo"]))
        with self.assertRaisesRegex(config.ConfigError, "distinct archive names"):
            batch.check_inputs(duplicate)
        config.freeze(self.cfg, self.folder, release="test")
        self.original.mkdir()
        manifest = self.original / records.MANIFEST
        manifest.write_text(json.dumps(dict(scene=dict(id="s01"), formal=False)))
        probe = Mock()
        with self.assertRaisesRegex(records.SealError, "depth_archive"):
            batch.run(self.cfg, str(self.root), before_start=probe)
        probe.assert_not_called()
        self.launch.assert_not_called()
        self.assertTrue(manifest.exists())

    @codec
    def test_round_trip_or_conversion_failure_keeps_original(self):
        with patch.object(records, "seal", side_effect=records.SealError("no conversion")):
            self.assertEqual(self.execute()["sealed"], 0)
        with patch.object(records, "check_sealed", return_value=False):
            self.assertEqual(self.execute()["sealed"], 0)
        with patch.object(records, "check_depth_archive", side_effect=records.SealError("bad payload")):
            self.assertEqual(self.execute()["sealed"], 0)
        self.assertTrue(self.tar.exists())
        with patch.object(records, "check_sealed", return_value=False):
            with self.assertRaises(records.SealError):
                self.execute()
        self.assertTrue((self.original / records.MOTION).exists())
        self.assertFalse(self.index.exists())
        self.launch.assert_called_once()

    @codec
    def test_failed_index_write_keeps_original(self):
        self.folder.mkdir()
        config.freeze(self.cfg, self.folder, release="test")
        self.index.mkdir()  # appending the index must fail
        with self.assertRaises(OSError):
            batch._run_pending(self.cfg, str(self.root), str(self.folder), [self.ep], {}, None, lambda _: None)
        self.assertTrue(self.tar.exists())
        self.assertTrue((self.original / records.MOTION).exists())

    def test_production_index_has_no_placeholder_score(self):
        cfg = self.setting(profile="standard")
        self.assertEqual(self.execute(cfg)["sealed"], 1)
        row = json.loads(self.index.read_bytes())
        self.assertEqual(row["review"], "video")
        for field in ("valid", "success", "milestone_score"):
            self.assertNotIn(field, row)
        self.assertEqual(self.execute(cfg)["sealed"], 1)
        self.launch.assert_called_once()

    def test_review_keeps_only_structured_client_versions(self):
        from robocare.harness import review

        def with_segments(folder, **kwargs):
            for version in ("codex-cli 1.23.0", "2.9.7 (Claude Code)", "unknown 2.1.8 secret"):
                records.append_note(folder, "segment", resume=True, cwd="/private", tool_version=version)
            self.finish(folder, **kwargs)

        self.launch.side_effect = with_segments
        self.assertEqual(self.execute(self.setting(profile="standard"))["sealed"], 1)
        report = review.inspect(str(self.tar))
        self.assertEqual(report["conditions"]["tool_versions"], ["1.23.0", "2.9.7", None])
        journal = str(list(records.read_log(str(self.tar))))
        self.assertNotIn("/private", journal)
        self.assertNotIn("secret", journal)

    def test_minimal_default_cleanup_after_index_recovery(self):
        cfg = self.setting(profile="standard")
        self.folder.mkdir()
        config.freeze(cfg, self.folder, release="test")
        self.index.mkdir()
        with self.assertRaises(OSError):
            batch._run_pending(cfg, str(self.root), str(self.folder), [self.ep], {}, None, lambda _: None)
        self.assertTrue((self.original / records.MANIFEST).exists())
        self.assertFalse((self.original / "workspace/agent.json").exists())
        with tarfile.open(self.tar) as tar:
            self.assertEqual(sorted(tar.getnames()), ["log.jsonl.gz", "manifest.json", "motion.bin.gz", "result.json"])
        self.index.rmdir()
        self.assertEqual(self.execute(cfg)["sealed"], 1)
        self.assertFalse(self.original.exists())
        self.launch.assert_called_once()

    def test_explicit_raw_missing_archive_stops_before_model_probe(self):
        cfg = self.setting(depth_archive="raw")
        self.assertEqual(self.execute(cfg)["sealed"], 1)
        original = self.index.read_bytes()
        self.tar.rename(self.root / "held.tar")
        probe = Mock()
        with self.assertRaisesRegex(records.SealError, "missing indexed"):
            batch.run(cfg, str(self.root), before_start=probe, say=lambda _: None)
        probe.assert_not_called()
        self.launch.assert_called_once()
        self.assertEqual(self.index.read_bytes(), original)

    def test_conflicting_index_rows_cannot_hide_a_checksum_mismatch(self):
        cfg = self.setting(profile="standard")
        self.execute(cfg)
        row = json.loads(self.index.read_bytes())
        damaged = dict(row, sha256="0" * 64)
        self.index.write_text(json.dumps(damaged) + "\n" + json.dumps(row) + "\n")
        original = self.index.read_bytes()
        with self.assertRaisesRegex(records.SealError, "conflicting index"):
            self.execute(cfg)
        self.launch.assert_called_once()
        self.assertEqual(self.index.read_bytes(), original)

    def test_foreign_index_rows_survive_failed_resume(self):
        cfg = self.setting(profile="standard")
        self.execute(cfg)
        row = json.loads(self.index.read_bytes())
        self.tar.rename(self.root / "held.tar")
        for change in (dict(name="foreign"), dict(task="other"), dict(file="other.tar")):
            original = json.dumps(dict(row, **change)).encode() + b"\n"
            self.index.write_bytes(original)
            with self.subTest(change=change), self.assertRaisesRegex(records.SealError, "identity"):
                self.execute(cfg)
            self.assertEqual(self.index.read_bytes(), original)
        self.launch.assert_called_once()

    def test_resume_rejects_links_in_place_of_regular_batch_files(self):
        cfg = self.setting(profile="standard")
        self.execute(cfg)
        for path in (self.index, self.tar):
            original = path.read_bytes()
            saved = path.rename(self.root / path.name)
            for target in (saved, self.root / "missing"):
                path.symlink_to(target)
                with self.subTest(path=path, target=target), self.assertRaisesRegex(records.SealError, "regular"):
                    self.execute(cfg)
                self.assertTrue(path.is_symlink())
                self.assertEqual(saved.read_bytes(), original)
                path.unlink()
            saved.rename(path)
        self.launch.assert_called_once()

    def test_repair_only_incomplete_trailing_index_writes(self):
        cfg = self.setting(depth_archive="raw")
        self.execute(cfg)
        row = self.index.read_bytes()
        for corrupt in (b"[1]\n", b'{"name":\n', b"{}\n"):
            self.index.write_bytes(corrupt + row)
            with self.assertRaisesRegex(records.SealError, "index line 1"):
                self.execute(cfg)
            self.assertEqual(self.index.read_bytes(), corrupt + row)
        self.index.write_bytes(row + row + b'{"name":')
        self.assertEqual(self.execute(cfg)["sealed"], 1)
        self.assertEqual(self.index.read_bytes(), row)
        self.launch.assert_called_once()


def test_saved_and_new_workers_share_actual_cpu_limit(tmp_path, monkeypatch):
    from robocare import cores

    monkeypatch.setattr(cores, "usable_cores", lambda: 8)
    monkeypatch.setattr(config, "episode_name", lambda ep: ep)
    cfg = {"machine": {"threads": 2, "parallel": 2}}
    saved = tmp_path / "saved"
    saved.mkdir()
    (saved / records.MANIFEST).write_text(json.dumps(dict(scene=dict(id="s02", options=dict(threads=7)), formal=False)))
    queues = [(cfg, tmp_path, ["saved"]), (cfg, tmp_path, ["new"])]
    with pytest.raises(ValueError, match="9 physics threads"):
        batch.check_queue_resources(queues)
    assert batch.check_queue_resources(queues, auto=True) == 1
    cfg["machine"]["parallel"] = 1
    batch.check_queue_resources(queues)
    monkeypatch.setattr(cores, "usable_cores", lambda: 2)
    with pytest.raises(ValueError, match="7 physics threads"):
        batch.check_queue_resources(queues)
    with pytest.raises(ValueError, match="7 physics threads"):
        batch.check_queue_resources(queues, auto=True)
    (saved / records.RESULT).touch()
    batch.check_queue_resources(queues)
