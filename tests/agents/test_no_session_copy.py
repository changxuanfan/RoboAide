"""Exercise model-tool finalization using only synthetic events in a temporary episode."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from robocare.harness import records, runner
from robocare.harness.agent import model_tools


class SessionRetentionTest(unittest.TestCase):
    def test_codex_keeps_id_and_usage_without_export(self):
        for resume in (False, True):
            with self.subTest(resume=resume), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / records.MANIFEST).write_text('{"scene":{"id":"s02"}}')
                (root / runner.WORKSPACE).mkdir()
                (root / runner.WORKSPACE / "agent.json").write_text('{"kind":"codex"}')
                export = root / "model_session"
                if resume:
                    records.append_note(tmp, "model_session", id="synthetic")
                    records.append_note(tmp, "usage", input=100, output=10)
                    export.mkdir()
                    (export / "existing").write_text("keep")

                tool, control, server, proc = Mock(), Mock(), Mock(), Mock()
                tool.name = "codex"
                tool.command.return_value = ["codex", "exec", "-"]
                tool.parse = json.loads
                tool.session_files.return_value = []
                control.hello.return_value = {}
                server.poll.return_value = proc.poll.return_value = 0
                proc.stdout = [b'{"event":"session","id":"synthetic"}', b'{"event":"usage","input":5,"output":3}']

                def launch(*args, **kwargs):
                    (root / records.RESULT).write_text('{"recording":{"review":"video"}}')
                    return proc

                with (
                    patch.object(model_tools, "make", return_value=tool),
                    patch.object(model_tools, "version", return_value="stub"),
                    patch.object(model_tools, "opening_texts", return_value=("", "")),
                    patch.object(model_tools, "resume_text"),
                    patch.object(records.EpisodeRecords, "rewind"),
                    patch.object(runner, "_start_server", return_value=server),
                    patch.object(runner, "_connect", return_value=control),
                    patch.object(runner.subprocess, "Popen", side_effect=launch),
                ):
                    self.assertEqual(runner.run_model_tool(tmp, resume=resume)["review"], "video")

                tool.account_names.assert_not_called()
                tool.session_files.assert_not_called()
                self.assertEqual(export.exists(), resume)
                if resume:
                    self.assertEqual((export / "existing").read_text(), "keep")
                else:
                    control.note.assert_any_call("model_session", id="synthetic", keep=True)
                self.assertEqual(tool.command.call_args.kwargs["session_id"], "synthetic" if resume else None)
                self.assertEqual(tool.command.call_args.kwargs["resume"], resume)
                note = next(n for n in records.records(tmp, "note") if n["what"] == "model_tool")
                self.assertEqual(
                    (note["session"], note["usage"]["input"], note["usage"]["output"]),
                    ("synthetic", 105, 13) if resume else ("synthetic", 5, 3),
                )

    def test_simulator_failure_keeps_an_interrupted_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / records.MANIFEST).write_text('{"scene":{"id":"s02"}}')
            (root / runner.WORKSPACE).mkdir()
            (root / runner.WORKSPACE / "agent.json").write_text('{"kind":"scripted"}')
            with (
                patch.object(runner, "boundary_probe", return_value={"passed": True}),
                patch.object(runner.jail, "spawn_agent", return_value=Mock()),
                patch.object(runner.subprocess, "Popen", return_value=Mock(returncode=1)),
            ):
                result = runner.run(tmp)
            self.assertEqual(result, {"state": "interrupted", "terminated": "sim_crash"})
            self.assertFalse((root / records.RESULT).exists())
            self.assertTrue((root / runner.WORKSPACE / "agent.json").exists())

    def test_terminal_recovery_skips_model_setup_and_launch(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / records.MANIFEST).write_text('{"scene":{"id":"s02"}}')
        (root / runner.WORKSPACE).mkdir()
        (root / runner.WORKSPACE / "agent.json").write_text('{"kind":"codex"}')
        records.append_note(str(root), "start")
        tool, server = Mock(), Mock()
        tool.name = "codex"
        server.poll.return_value = 0

        def recovered(*args):
            (root / records.RESULT).write_text('{"recording":{"review":"video"}}')

        with (
            patch.object(model_tools, "make", return_value=tool),
            patch.object(model_tools, "version", return_value="stub"),
            patch.object(records.EpisodeRecords, "rewind"),
            patch.object(runner, "_start_server", return_value=server),
            patch.object(runner, "_connect", side_effect=recovered),
            patch.object(runner.subprocess, "Popen") as launch,
        ):
            self.assertEqual(runner.run_model_tool(str(root), resume=True)["review"], "video")
        tool.prepare.assert_not_called()
        tool.command.assert_not_called()
        launch.assert_not_called()


def test_restarted_cli_accumulates_usage_and_preserves_private_ids_only_until_sealing(tmp_path):
    from robocare.harness import review, server, supervisor
    from robocare.harness.agent.stream import ClientStream
    from robocare.harness.episode import Episode
    from tests.recordings.test_record_episode import World, task
    from tests.recordings.test_recording_integrity import live, stop

    tool = model_tools.ClaudeCode({"model": "stub"})
    first = live(tmp_path)
    a = ClientStream(tool, None, first.log.note, paired=True)
    a.start_turn()
    first.robot_call("robot", {})
    a.accept(dict(event="usage", request="private-a", input=99, cached_input=900))
    a.accept(dict(event="end", totals=dict(input=100, cached_input=900)))
    first.log.close()
    records.EpisodeRecords.rewind(tmp_path)
    log = records.EpisodeRecords(tmp_path)
    manifest = records.online_manifest(tmp_path)
    resumed = server.start_episode(Episode(task(), World(), log), manifest, True)
    b = ClientStream(tool, "private-session", log.note, paired=True)
    b.restore(records.records(tmp_path, "note"))
    b.start_turn()
    b.accept(dict(event="usage", request="private-a", input=99, cached_input=900))
    b.accept(dict(event="usage", request="private-b", input=90, cached_input=10))
    b.accept(dict(event="end", totals=dict(input=190, cached_input=910)))
    stop(resumed)
    supervisor._publish_session(tmp_path, manifest, b, tool, "stub", tmp_path, 0, None, None)
    stats = review.inspect(tmp_path)["model_usage"]
    assert stats["total_input"] == 1100 and stats["requests"] == 2
    assert stats["cache_hit_rate"] == 910 / 1100
    assert stats["status"] == "partial"
    assert b"private-" not in (tmp_path / records.LOG).read_bytes()


def test_cli_usage_missing_and_incomplete_reports():
    from robocare.harness.agent.stream import ClientStream

    tool = model_tools.Codex({"model": "stub"})
    stream = ClientStream(tool, None, Mock(), paired=True)
    stream.start_turn()
    stream.accept(tool.parse('{"type":"turn.completed"}'))
    assert stream.report() == {}
    stream = ClientStream(tool, None, Mock(), paired=True)
    stream.start_turn()
    stream.accept(tool.parse('{"type":"turn.completed","usage":{"input_tokens":10}}'))
    assert stream.report()["complete"]
    stream.start_turn()
    assert stream.report()["usage"]["input"] == 10
    assert not stream.report()["complete"]


@pytest.mark.parametrize("provider", ["codex", "claude_code"])
@pytest.mark.parametrize("mode", ["missing", "retry", "published", "no_usage"])
def test_terminal_usage_recovery(tmp_path, provider, mode):
    from robocare.harness import review
    from robocare.harness.agent.stream import ClientStream
    from robocare.harness.episode import Episode
    from tests.recordings.test_record_episode import World, task

    manifest = dict(
        scene=dict(id="s02"),
        agents=dict(robot=dict(kind=provider)),
        retention="minimal-batch",
        review="video",
        task=dict(id=task().id),
        randomization=dict(episode=0),
    )
    (tmp_path / records.MANIFEST).write_text(json.dumps(manifest))
    ep = Episode(task(), World(), records.EpisodeRecords(tmp_path))
    ep.log.note("start")
    ep.begin()
    stream = ClientStream(None, None, ep.log.note, paired=False)
    stream.start_turn()
    if mode != "no_usage":
        if provider == "codex":
            stream.accept(dict(event="usage", input=100, cached_input=50, output=8, end=True))
        else:
            stream.accept(dict(event="usage", request="private-a", input=99, output=8))
            stream.accept(dict(event="end", totals=dict(input=100, cached_input=50, output=8)))
            stream.start_turn()
            stream.accept(dict(event="usage", request="private-a", input=99, output=8))
            stream.accept(dict(event="usage", request="private-b", input=25, output=2))
    ep.robot_call("done", {"outcome": "completed"})
    ep.log.close()
    assert runner.state(tmp_path) == "finished"
    # Only the normal path reaches the supervisor's final usage publication.
    if mode == "published":
        records.append_note(tmp_path, "model_tool", tool=provider, usage=dict(input=500), complete=True)
    if mode == "retry":
        with patch.object(records, "write_result", side_effect=OSError("receipt")), pytest.raises(OSError):
            records.finish(tmp_path)
    records.finish(tmp_path)
    archive = records.seal(tmp_path)
    stats = review.inspect(archive)["model_usage"]
    assert b"private-" not in (tmp_path / records.LOG).read_bytes()
    if mode == "no_usage":
        assert stats is None
        return
    assert sum(row["what"] == "model_tool" for row in records.records(archive, "note")) == 1
    assert stats["provider"] == provider
    if mode == "published":
        assert stats["status"] == "complete" and stats["input"] == 500
        return
    assert stats["status"] == "partial"
    assert stats["input"] == (100 if provider == "codex" else 125)
    assert stats["output"] == (8 if provider == "codex" else 10)
    assert stats["cached_input"] == 50
    assert stats["requests"] == (1 if provider == "codex" else 2)


@pytest.mark.parametrize("continuing", [True, False])
def test_client_restart_does_not_count_as_simulator_recovery(tmp_path, continuing):
    from robocare.harness import review
    from robocare.harness.episode import Episode
    from tests.recordings.test_record_episode import World, task

    manifest = dict(
        scene=dict(id="s02"),
        agents=dict(robot=dict(kind="codex")),
        retention="minimal-batch",
        review="video",
        task=dict(id=task().id),
        randomization=dict(episode=0),
    )
    (tmp_path / records.MANIFEST).write_text(json.dumps(manifest))
    ep = Episode(task(), World(), records.EpisodeRecords(tmp_path))
    ep.log.note("start")
    ep.begin()
    ep.log.note("model_running", continuing=False)
    ep.log.note("model_paused")
    ep.log.note("model_running", continuing=continuing)
    ep.robot_call("done", {"outcome": "completed"})
    ep.log.close()
    records.finish(tmp_path)
    info = review.inspect(records.seal(tmp_path))
    assert info["recovery"] == dict(crashes=0, resumes=0, client_pauses=1, client_restarts=1)
