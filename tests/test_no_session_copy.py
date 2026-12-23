"""Exercise model-tool finalization using only synthetic events in a temporary episode."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from roboaide.harness import records, runner
from roboaide.harness.agent import model_tools


class SessionRetentionTest(unittest.TestCase):
    def test_codex_keeps_id_and_usage_without_export(self):
        for resume in (False, True):
            with self.subTest(resume=resume), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / records.MANIFEST).write_text('{"scene":{"id":"s02"}}')
                (root / runner.WORKSPACE).mkdir()
                (root / runner.WORKSPACE / 'agent.json').write_text('{"kind":"codex"}')
                export = root / 'model_session'
                if resume:
                    records.append_note(tmp, 'model_session', id='synthetic')
                    export.mkdir()
                    (export / 'existing').write_text('keep')

                tool, control, server, proc = Mock(), Mock(), Mock(), Mock()
                tool.name = 'codex'
                tool.command.return_value = ['codex', 'exec', '-']
                tool.parse = json.loads
                tool.session_files.return_value = []
                control.hello.return_value = {}
                server.poll.return_value = proc.poll.return_value = 0
                proc.stdout = [b'{"event":"session","id":"synthetic"}', b'{"event":"usage","input":5,"output":3}']

                def launch(*args, **kwargs):
                    (root / records.RESULT).write_text('{"recording":{"review":"video"}}')
                    return proc

                with (patch.object(model_tools, 'make', return_value=tool), patch.object(model_tools, 'version', return_value='stub'),
                      patch.object(model_tools, 'opening_texts', return_value=('', '')), patch.object(model_tools, 'resume_text'),
                      patch.object(records.EpisodeRecords, 'rewind'), patch.object(runner, '_start_server', return_value=server),
                      patch.object(runner, '_connect', return_value=control), patch.object(runner.subprocess, 'Popen', side_effect=launch)):
                    self.assertEqual(runner.run_model_tool(tmp, resume=resume)['review'], 'video')

                tool.account_names.assert_not_called()
                tool.session_files.assert_not_called()
                self.assertEqual(export.exists(), resume)
                if resume:
                    self.assertEqual((export / 'existing').read_text(), 'keep')
                else:
                    control.note.assert_any_call('model_session', id='synthetic', keep=True)
                self.assertEqual(tool.command.call_args.kwargs['session_id'], 'synthetic' if resume else None)
                self.assertEqual(tool.command.call_args.kwargs['resume'], resume)
                note = next(n for n in records.records(tmp, 'note') if n['what'] == 'model_tool')
                self.assertEqual((note['session'], note['usage']['input'], note['usage']['output']), ('synthetic', 5, 3))

    def test_simulator_failure_keeps_an_interrupted_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / records.MANIFEST).write_text('{"scene":{"id":"s02"}}')
            (root / runner.WORKSPACE).mkdir()
            (root / runner.WORKSPACE / 'agent.json').write_text('{"kind":"scripted"}')
            with (patch.object(runner, "boundary_probe", return_value={"passed": True}),
                  patch.object(runner.jail, "spawn_agent", return_value=Mock()),
                  patch.object(runner.subprocess, "Popen", return_value=Mock(returncode=1))):
                result = runner.run(tmp)
            self.assertEqual(result, {"state": "interrupted", "terminated": "sim_crash"})
            self.assertFalse((root / records.RESULT).exists())
            self.assertTrue((root / runner.WORKSPACE / 'agent.json').exists())

    def test_terminal_recovery_skips_model_setup_and_launch(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / records.MANIFEST).write_text('{"scene":{"id":"s02"}}')
        (root / runner.WORKSPACE).mkdir()
        (root / runner.WORKSPACE / 'agent.json').write_text('{"kind":"codex"}')
        records.append_note(str(root), "start")
        tool, server = Mock(), Mock()
        tool.name = 'codex'
        server.poll.return_value = 0

        def recovered(*args):
            (root / records.RESULT).write_text('{"recording":{"review":"video"}}')

        with (patch.object(model_tools, 'make', return_value=tool), patch.object(model_tools, 'version', return_value='stub'),
              patch.object(records.EpisodeRecords, 'rewind'), patch.object(runner, '_start_server', return_value=server),
              patch.object(runner, '_connect', side_effect=recovered), patch.object(runner.subprocess, 'Popen') as launch):
            self.assertEqual(runner.run_model_tool(str(root), resume=True)['review'], 'video')
        tool.prepare.assert_not_called()
        tool.command.assert_not_called()
        launch.assert_not_called()
