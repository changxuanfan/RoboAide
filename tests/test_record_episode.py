"""Recording never evaluates a task. These controls need no assets or rendered pixels."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from roboaide.harness import records, rules, runner
from roboaide.harness.episode import Episode


def forbidden(*args, **kwargs):
    raise AssertionError('unexpected evaluation or external execution')


def task():
    return NS(id='s02-s02-02', scene='s02', calibration='S02-02', dir='s02-02', meta={'split': 'dev'},
              role={'posture': 'seated'}, init={'service': 'S02-02'}, public={'tool_profile': 'standard'},
              public_payload=dict, constants=rules.Constants())


class Robot:
    CODE_NET = True
    busy = False

    def tool_specs(self, profile):
        return [dict(name='robot', parameters={'type': 'object', 'properties': {}, 'additionalProperties': False})]

    def manual(self, profile):
        return ''

    def start(self, tool, args):
        self.busy = True
        self.received = args
        return True, None

    def result(self):
        return {'ok': True}


class World:
    dt = .001
    t = 0.
    unstable = False
    start_attribution = proximity = forbidden
    objects = {}
    info = {'robot': 'tiago_dual'}

    def __init__(self):
        self.robot = Robot()
        self.reg = NS(cameras={'head': {'pos': [0, 0, 0], 'look_at': [1, 0, 0]}})
        self.sim = NS(fields={}, visual_state={})
        self.data = NS(qpos=np.zeros(1), mocap_pos=np.zeros(0), mocap_quat=np.zeros(0))
        self.wakes, self.samples, self.receipts = [], [], []
        self.pen = NS(tick=forbidden, summary=forbidden)
        self.images = NS(close=Mock())

    def capture(self):
        self.wakes.append(self.t)

    def state_hash(self):
        return f'{len(self.wakes)}:{self.t:.3f}'

    def step(self):
        self.t = round(self.t + self.dt, 3)
        self.data.qpos[0] = self.t
        self.robot.busy = self.t < .123

    def motion_vector(self):
        return self.data.qpos

    def sound_events(self, seq):
        return ([{'t': .0801, 'kind': 'beep'}], 1) if self.t >= .081 and not seq else ([], seq)

    def accept_previous_sounds(self, *args):
        self.receipts.append(args)

    def _sync_geoms(self):
        pass

    def robot_speed(self):
        self.samples.append(self.t)
        return .5426 if self.t == .06 else .01

    def drain_events(self):
        return [{'type': 'door', 't': self.t, 'src': 'scene'}] if self.t == .08 else []


class RecordEpisodeTests(unittest.TestCase):
    def episode(self, folder=None):
        ep = Episode(task(), World(), records.EpisodeRecords(folder),
                     overrides={'checkpoint_every_s': 300})
        ep._safety = ep._sample = ep._finalize = ep.log.checkpoint = forbidden
        ep.log.result = Mock()
        ep.begin()
        return ep

    def test_trajectory_without_grade_or_checkpoint_files(self):
        with tempfile.TemporaryDirectory() as folder:
            ep = self.episode(folder)
            try:
                client = runner.InprocClient(ep)
                with patch('roboaide.harness.episode.time.time', return_value=1.123456789):
                    ep._handed = 1.
                    resp = ep.robot_call('robot', {}, key='motion')
                    self.assertEqual(ep.robot_call('robot', {}, key='motion'), resp)
                self.assertEqual(resp['result']['max_link_speed'], .543)
                self.assertEqual(resp['sound_events'], [{'t': .08, 'kind': 'beep'}])
                self.assertEqual(ep.b.samples, [i / 100 for i in range(13)])
                self.assertEqual(ep.b.wakes, [])
                self.assertEqual(ep.last_hash, '0:0.123')
                ep._handed = None
                self.assertTrue(client.call('report', {'quantity': 'temperature', 'value': 20})['result']['ok'])
                self.assertNotIn('truth', ep.s['reports'][0])
                self.assertEqual(ep.b.receipts, [(1, [.0801], 0., resp['sound_events'])])
                self.assertTrue(client.call('done', {})['finished'])
                self.assertEqual(ep.s['over'], 'done')
                self.assertEqual(ep.recording['review'], 'video')
                self.assertFalse(hasattr(ep, 'grader'))
                ep.b.images.close.assert_called_once()
            finally:
                ep.log.close()
            self.assertEqual({p.name for p in Path(folder).iterdir()}, {'motion.bin', 'log.jsonl'})
            log = list(records.read_log(folder))
            calls = [r for r in log if r['k'] == 'call']
            self.assertEqual([r['tool'] for r in calls], ['robot', 'report', 'done'])
            self.assertEqual(calls[0]['model_s'], 1.123456789 - 1.)
            self.assertEqual([r['state_hash'] for r in calls], ['0:0.123'] * 3)
            self.assertEqual([(r['src'], r['type']) for r in log if r['k'] == 'event'], [('harness', 'episode_end')])
            self.assertFalse(any(r.get('what') == 'grading_history' for r in log))
            _, frames = records.read_motion(folder)
            self.assertEqual([round(t, 3) for t, _ in frames], [0., .05, .1, .123])

    def test_camera_arguments_retained_without_rendering_in_memory(self):
        ep = self.episode()
        resp = ep.robot_call('robot', {'cameras': ['head']})
        self.assertEqual(resp['result']['images'][0]['camera'], 'head')
        self.assertEqual(ep.b.robot.received, {})
        self.assertEqual(ep.log.mem['call'][0]['args'], {'cameras': ['head']})
        ep.external_end('agent_stopped')
        self.assertEqual(ep.log.mem['call'][-1]['model_s'], ep.s['model_s'])

    def test_first_g1_hand_state_is_warmed_once(self):
        b = World()
        b.info = {'robot': 'g1'}
        warm = []
        b.robot._ee_world = lambda: warm.append(b.t)
        ep = Episode(task(), b)
        ep.begin()
        ep.robot_call('wait', {'seconds': .1})
        self.assertEqual(warm, [.01])

    def test_timeout_unstable_and_model_budget(self):
        for reason in ('budget_time', 'sim_unstable', 'wall_cap'):
            ep = self.episode()
            ep._handed = None
            if reason == 'budget_time':
                ep.budget['time_s'] = .031
            elif reason == 'sim_unstable':
                ep.b.unstable = True
            else:
                ep.wall['start'] -= ep.budget['wall_cap_s'] + 1
            self.assertTrue(ep.robot_call('wait', {'seconds': .1})['finished'])
            self.assertEqual(ep.log.mem['call'][-1]['over'], reason)
            self.assertFalse(hasattr(ep, 'grader'))
        ep = self.episode()
        ep.s['model_s'] = ep.budget['time_s'] + .123456
        ep._handed = None
        self.assertTrue(ep.robot_call('wait', {'seconds': .1})['finished'])
        row, = ep.log.mem['call']
        self.assertEqual((row['tool'], row['over'], row['model_s']), ('<external>', 'budget_time', ep.s['model_s']))
        self.assertEqual(row['steps'], 0)

    def test_controller_and_devices_without_observers(self):
        from roboaide.harness.backend import MujocoBackend
        world = MujocoBackend.__new__(MujocoBackend)
        world.sleep = True
        world.dt = .001
        events = []
        mark = lambda name: lambda *a: events.append(name)
        world.model, world.data = object(), NS(warning=[NS(number=0)]*16)
        world.robot = NS(step=mark('robot'))
        world.hold = mark('hold')
        world._sim_speed = NS(step=mark('physics'))
        world.resident = NS(after_physics=mark('person'))
        world.members = [NS(after_physics=mark('member'))]
        world.sim = NS(step=mark('behavior'))
        world.service, world.pen = NS(sample=forbidden), NS(tick=forbidden)
        world._scan_contacts = world._scan_member_contacts = forbidden
        with patch('roboaide.harness.service.capture_tick', mark('device'), create=True):
            world.step()
        self.assertEqual(events, ['robot', 'hold', 'physics', 'person', 'member', 'behavior', 'device'])
