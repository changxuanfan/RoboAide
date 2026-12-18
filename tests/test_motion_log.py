"""Action commands are reproducible; measured forces and other sensor outputs are not stored."""
import hashlib
import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

from roboaide.harness import config, records, runner
from roboaide.harness.episode import Episode
from tests.test_record_episode import World, task


def digest(reply):
    data = json.dumps(reply, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


class MotionLogTests(TestCase):
    def episode(self, *, capture):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        b = World()
        b.checkpoints = False
        b.sim.visual_state = {'screen': 'readout'}
        b.drain_events = Mock(return_value=[dict(t=0., src='scene', type='impact', force_n=9876.543)])
        b.robot.tool_specs = lambda _: [dict(name='robot', parameters={'type': 'object'})]
        b.robot.result = lambda: dict(ok=True, sensor={'measured_n': [9876.543], 'status': '±'})
        log = records.EpisodeRecords(folder)
        self.addCleanup(log.close)
        return Episode(task(), b, log, capture_only=capture)

    def test_only_digests_of_results_and_sounds_but_original_commands_and_motion(self):
        ep = self.episode(capture=True)
        ep.begin()
        client = runner.InprocClient(ep)
        command = dict(op='gripper', data=dict(force_n=12.5))
        result = client.call('robot', command)
        self.assertEqual(result['result']['sensor']['measured_n'], [9876.543])
        self.assertEqual(result['sound_events'][0]['kind'], 'beep')
        self.assertGreater(ep.b.drain_events.call_count, 1)
        reading = client.call('robot', dict(op='ft', data={}))
        self.assertTrue(reading['result']['ok'])
        client.bye(str(reading))  # Do not retain diagnostic text quoting a private reading.
        ep.log.close()
        first, second, stop, end = records.read_log(ep.log.dir)
        self.assertEqual((end['src'], end['type']), ('harness', 'episode_end'))
        self.assertEqual(first['args'], command)
        self.assertEqual((first['t0'], first['t1'], first['steps']), (0., .123, 123))
        self.assertEqual(first['state_hash'], '0:0.123')
        self.assertEqual(stop['args'], {'reason': 'agent_stopped', 'detail': ''})
        for row, reply in zip([first, second, stop], [result, reading, None], strict=True):
            self.assertEqual(row['k'], 'call')
            self.assertNotIn('response', row)
            self.assertEqual(row['response_sha256'], digest(reply))
        raw = Path(ep.log.dir, records.LOG).read_text()
        for marker in ('readout', '9876.543', 'measured_n', 'impact', 'beep'):
            self.assertNotIn(marker, raw)
        header, frames = records.read_motion(ep.log.dir)
        self.assertEqual(header['tier'], 'compact')
        self.assertEqual([round(t, 3) for t, _ in frames], [0., .05, .1, .124])

    def test_one_motion_format_across_modes_and_resume(self):
        self.assertNotIn("motion", config.MACHINE_DEFAULTS)
        for debug, capture in ((False, False), (True, False), (False, True)):
            with self.subTest(debug=debug, capture=capture), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                if not capture:
                    (root / records.MANIFEST).write_text(json.dumps(dict(scene=dict(id='s02'), debug=debug)))
                ep = Episode(task(), World(), records.EpisodeRecords(folder), debug=debug, capture_only=capture)
                try:
                    for tick in range(1043):
                        if tick == 455 and not capture:
                            ep.log.close()
                            ep.log = records.EpisodeRecords(folder)
                            ep.log.resumed({})
                        ep.b.t = tick / 1000
                        ep.b.data.qpos[0] = ep.b.t
                        ep._frame(force=tick in (0, 1042))
                finally:
                    ep.log.close()
                header, frames = records.read_motion(folder)
                self.assertEqual((header['fps'], header['dtype'], header['eps']), (20, '<f4', 1e-4))
                self.assertEqual([round(t * 1000) for t, _ in frames], [*range(0, 1001, 50), 1042])

    def test_online_logs_still_include_visual_events_and_full_response(self):
        ep = self.episode(capture=False)
        ep.grader.add_event = Mock()
        ep.b.robot.start = lambda *_: (True, None)  # Observation, no simulated step.
        ep._frame(force=True)
        ep.event('scene', 'door')
        reply = ep.robot_call('robot', {'op': 'ft', 'data': {}})
        ep.log.close()
        rows = list(records.read_log(ep.log.dir))
        self.assertEqual([r['state'] for r in rows if r['k'] == 'visual'], [ep.b.sim.visual_state])
        self.assertEqual([r['type'] for r in rows if r['k'] == 'event'], ['door', 'tool_call', 'tool_result'])
        self.assertEqual(rows[-1]['response'], reply)
        self.assertNotIn('response_sha256', rows[-1])
