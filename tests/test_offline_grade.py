"""Real record writers, episode, grader and replay; small clock instead of a furnished room."""
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from roboaide import paths
from roboaide.harness import cli, offline, production_grade, records, runner
from roboaide.harness.offline_grade import grade_recording


class _Room:
    checkpoints = unstable = False
    last_speed = 0.
    objects = {}
    info = {'scene': 's02', 'robot': 'tiago_dual'}
    model = NS(nq=1, njnt=1, nmocap=0, opt=NS(timestep=.001), jnt_type=[3], jnt_qposadr=[0],
               joint=lambda _: NS(name='clock'))

    def __init__(self, fail_at):
        self.tick = 0
        self.fail_at = fail_at
        self.robot = NS(tool_specs=lambda profile: [], manual=lambda profile: '')
        self.data = NS(qpos=np.zeros(1), mocap_pos=np.zeros(0), mocap_quat=np.zeros(0))
        self.reg = NS(cameras={})
        self.sim = NS(fields={}, visual_state={}, timeline=NS(to_json=dict))

    @property
    def t(self):
        return self.tick * .001

    def step(self):
        self.tick += 1
        self.data.qpos[0] = self.t

    def motion_vector(self):
        return self.data.qpos

    def state_hash(self):
        return f'{self.tick:016x}'

    def obs(self, key):
        return key == '@service.complete' and self.tick >= 200

    def resident_state(self):
        return {'posture': 'seated'}

    def robot_state(self):
        return dict(holding=[])

    def proximity(self):
        # A single over-limit safety sample interrupts an action, before a later successful endpoint.
        return dict(min_dist=.2, robot_speed=0., closing=0., forces={'head': 1000.} if self.tick == self.fail_at else {})

    def start_attribution(self):
        pass

    def _sync_geoms(self):
        pass

    def robot_speed(self):
        return self.last_speed

    def drain_events(self):
        return []

    movable = obs_keys = drain_events


class OfflineGradeTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.fail_at = None
        self.runs = []
        self.enterContext(patch.object(paths, 'check_pack', return_value='a' * 64))
        self.enterContext(patch.object(runner.fetch, 'require_robot_sources'))
        self.enterContext(patch.object(runner.fetch, 'check_manifest', return_value=[]))
        self.enterContext(patch.object(runner, 'scene_options', side_effect=lambda task, extra=None: {'robot': 'tiago_dual', **(extra or {})}))
        self.enterContext(patch.object(runner, 'fingerprint', return_value='b' * 20))
        self.enterContext(patch.object(runner, 'assets_digest', return_value='c' * 20))
        self.enterContext(patch.object(runner, 'build_backend', side_effect=self.build))
        self.enterContext(patch('roboaide.physics.monitor.BenchMonitor', return_value=NS(
            wall=0., summary=dict, tick=lambda force=False: None)))
        self.enterContext(patch.object(runner, 'prewarm_images', side_effect=AssertionError('renderer called')))
        code = runner.code_version()
        self.enterContext(patch.object(runner, 'code_version', return_value=code))

    def build(self, task, realized, options, before_settle, *, capture_only, deferred=False):
        self.assertIsNone(before_settle)
        world = _Room(self.fail_at)
        self.runs.append((capture_only or deferred, world))
        return world, realized

    def production(self, debug=False, external=False):
        def run(client):
            client.call('wait', {'seconds': .2})
            if not client.ep.s['over']:
                client.call('wait', {'seconds': .1})
                if not external:
                    client.call('done', {})
        result, ep, folder = runner.run_inproc(offline._task_path('D02-06', 0), NS(run=run),
                runs_root=self.root, run_id='debug' if debug else 'production', scene_options={'images': 'mujoco'}, debug=debug)
        self.assertEqual(ep.deferred, not debug)
        if not debug:
            self.assertFalse(getattr(ep.b, "capture_only", False))
            self.assertIsNone(ep.grader)
            self.assertIsNone(ep.grade)
            self.assertFalse(result['graded'])
            self.assertNotIn('success', result)
            self.assertNotIn('grade', records.read_result(folder))
            self.assertEqual(result['perf']['steps'], 300)
            self.assertFalse(any(n['what'] == 'grading_history' for n in records.records(folder, 'note')))
        return Path(folder), result

    def test_production_records_only_and_scores_sealed_archive(self):
        with patch.object(_Room, 'start_attribution', side_effect=AssertionError('online attribution')), \
                patch('roboaide.harness.grader.SafetyMonitor.tick', side_effect=AssertionError('online safety')), \
                patch('roboaide.harness.grader.Grader.sample', side_effect=AssertionError('online grade')), \
                patch('roboaide.physics.monitor.BenchMonitor', side_effect=AssertionError('online monitor')):
            folder, _ = self.production()
        self.assertEqual(len(self.runs), 1)
        arc = Path(records.seal(folder))
        before = arc.read_bytes()
        with patch.object(runner, 'build_episode', side_effect=AssertionError('physics')), \
                patch('roboaide.harness.task.scene_module', side_effect=AssertionError('adapter')), \
                patch.object(runner, 'verify_runtime', side_effect=AssertionError('runtime')):
            result = production_grade.grade(arc)
        self.assertFalse(result['physics_replayed'])
        self.assertIsNone(result['match'])
        self.assertIsNone(result['grade']['robot_part_score'])
        self.assertTrue(result['verified'] and result['grade']['success'])
        self.assertEqual(result['steps'], 300)
        self.assertEqual(before, arc.read_bytes())
        self.assertEqual(runner.replay(folder)['grade']['success'], result['grade']['success'])
        self.assertFalse((folder / 'workspace').exists())

    def test_review_skips_runtime_and_scene(self):
        event = dict(person='resident', part='arm', first_step=10, last_step=14, peak_n=9., peak_step=11)
        def run(client):
            client.call('wait', {'seconds': .3})
            client.ep.log.event(dict(src='physics', type='direct_contact', **event))
            client.call('done', {})
        _, _, folder = runner.run_inproc(offline._task_path('D02-06', 0), NS(run=run),
                                        runs_root=self.root, run_id='sample', scene_options={'images': 'mujoco'})
        arc = Path(records.seal(folder))
        output = self.root / 'review.jsonl'
        with patch.object(runner, 'verify_runtime', side_effect=AssertionError('runtime')), \
                patch.object(runner, 'build_episode', side_effect=AssertionError('replay')):
            self.assertEqual(cli.main(['review', str(arc), '--output', str(output)]), 0)
        report = json.loads(output.read_text())
        self.assertFalse(report['graded'])
        self.assertNotIn('grade', report)
        self.assertEqual(report['direct_contacts'], [event])
        self.assertEqual(report['motion']['frames'], 7)
        self.assertEqual(report['recorded_steps'], 300)

    def test_production_batch_cli(self):
        folder, _ = self.production()
        tar = Path(records.seal(folder))
        row = dict(file=tar.name, name='production', sha256=hashlib.sha256(tar.read_bytes()).hexdigest())
        (self.root / 'batch.json').write_text('{}')
        index = self.root / 'index.jsonl'
        index.write_text(json.dumps(row) + '\n')
        scores = self.root / 'scores.jsonl'
        self.assertEqual(cli.main(['grade', str(self.root), '--output', str(scores)]), 0)
        report = json.loads(scores.read_text())
        self.assertEqual(report['sha256'], row['sha256'])
        self.assertTrue(report['grade']['success'])
        with patch.object(production_grade, '_simulate', side_effect=AssertionError('replay')):
            previous = self.root / 'next.jsonl'
            self.assertEqual(cli.main(['grade', str(self.root), '--reuse', str(scores), '--output', str(previous)]), 0)
            self.assertEqual(json.loads(previous.read_text()), dict(report, reused=True))
            self.assertEqual(next(production_grade.reports(folder, reuse=previous))['grade'], report['grade'])
        index.write_text(json.dumps(dict(row, sha256='0' * 64)) + '\n')
        with self.assertRaisesRegex(records.RunModeError, 'Changed batch archive'):
            list(production_grade.reports(self.root))

    def test_reuse_checks_score_receipt_and_recording(self):
        folder, _ = self.production()
        report = production_grade.grade(folder)
        scores = self.root / 'scores.jsonl'
        scores.write_text(json.dumps(dict(report, grade=dict(report['grade'], success=False))) + '\n')
        with self.assertRaisesRegex(records.RunModeError, 'Invalid prior score'):
            list(production_grade.reports(folder, reuse=scores))
        scores.write_text(json.dumps(report) + '\n')
        receipt = records.read_result(folder)
        receipt['recording']['robot_truth_leaks'] = 1
        (folder / records.RESULT).write_text(json.dumps(receipt))
        revised = next(production_grade.reports(folder, reuse=scores))
        self.assertFalse(revised['reused'] or revised['grade']['valid'])
        with (folder / records.MOTION).open('ab') as stream:
            stream.write(b'corrupt')
        with self.assertRaisesRegex(records.RunModeError, 'Changed file'):
            next(production_grade.reports(folder, reuse=scores))

    def test_instability_reset_reports_invalid_without_claiming_verified(self):
        original = _Room.step

        def reset(room):
            original(room)
            if room.tick == 230:
                room.tick = 1
                room.unstable = True
                room.instability = [dict(kind='mjWARN_BADQVEL', index=0, count=1)]

        def run(client):
            client.call('wait', {'seconds': .2})
            client.call('wait', {'seconds': .1})

        with patch.object(_Room, 'step', reset):
            receipt, _, folder = runner.run_inproc(offline._task_path('D02-06', 0), NS(run=run),
                    runs_root=self.root, run_id='unstable', scene_options={'images': 'mujoco'})
        self.assertEqual(receipt['terminated'], 'sim_unstable')
        report = production_grade.grade(records.seal(folder))
        self.assertFalse(report['verified'] or report['graded'] or report['grade']['valid'])
        self.assertEqual(report['instability']['step'], 230)
        self.assertEqual(report['instability']['warnings'][0]['kind'], 'mjWARN_BADQVEL')
        rows = list(records.records(folder, 'call'))
        self.assertLess(rows[-1]['t1'], rows[-1]['t0'])
        with self.assertRaisesRegex(records.RunModeError, 'Invalid call clocks'):
            production_grade._validate(rows, dict(receipt, terminated='done'))

    def test_production_in_memory(self):
        receipt, ep, folder = runner.run_inproc(offline._task_path('D02-06', 0),
                NS(run=lambda c: c.call('wait', {'seconds': .2})), scene_options={'images': 'mujoco'})
        self.assertIsNone(folder)
        self.assertFalse(receipt['graded'])
        report = production_grade.grade(ep)
        self.assertTrue(report['verified'])
        self.assertEqual(report['steps'], 200)

    def test_production_terminal_stops_credit_and_verifies_tail(self):
        self.fail_at = 30
        folder, _ = self.production()
        report = production_grade.grade(folder)
        self.assertEqual(report['grade']['terminated'], 'fail_rule:G1')
        self.assertFalse(report['grade']['success'])
        self.assertEqual((report['steps'], report['unused_steps']), (30, 270))
        self.assertFalse(report['full_capture_rechecked'])
        self.assertEqual(len(self.runs), 1)
        audit = runner.replay(folder)
        self.assertTrue(audit['full_capture_rechecked'] and audit['physics_replayed'])
        self.assertEqual(audit['grade']['terminated'], report['grade']['terminated'])
        self.assertEqual([(flag, b.tick) for flag, b in self.runs], [(True, 300), (False, 300)])
        self.assertEqual(self.production(debug=True)[1]['terminated'], report['grade']['terminated'])

    def test_terminal_replay_detects_tail_divergence(self):
        self.fail_at = 30
        folder, _ = self.production()
        original = _Room.state_hash
        with patch.object(_Room, 'state_hash', lambda b: 'different' if b.tick > 200 else original(b)):
            with self.assertRaisesRegex(records.RunModeError, 'Physics mismatch at call 2'):
                runner.replay(folder)

    def test_terminal_at_opening_and_final_call(self):
        folder, _ = self.production()
        for self.fail_at in (0, 200, 300):
            with self.subTest(tick=self.fail_at):
                report = runner.replay(folder)
                self.assertEqual(report['steps'], self.fail_at)
                self.assertEqual(report['unused_steps'], 300 - self.fail_at)
                self.assertTrue(report['verified'])
                self.assertEqual(report['grade']['terminated'], 'fail_rule:G1')
                self.assertEqual(report['grade']['efficiency']['robot_calls'], report['calls'])
        self.assertEqual(len(self.runs), 4)

    def test_missing_measurements_never_fall_back_to_replay(self):
        _, ep, _ = runner.run_inproc(offline._task_path('D02-06', 0),
                NS(run=lambda c: c.call('wait', {'seconds': .2})), scene_options={'images': 'mujoco'})
        row = ep.log.mem['call'][0]
        with patch.object(runner, 'build_episode', side_effect=AssertionError('physics')):
            row['evidence']['samples'].pop()
            with self.assertRaisesRegex(records.RunModeError, 'Incomplete safety'):
                production_grade.grade(ep)
            del row['evidence']
            with self.assertRaisesRegex(records.RunModeError, 'No supported measurements'):
                production_grade.grade(ep)

    def test_production_rejects_torn_and_diverging_trajectories(self):
        folder, _ = self.production(external=True)
        self.assertEqual(production_grade.grade(folder)['grade']['terminated'], 'agent_stopped')
        with patch.object(_Room, 'state_hash', return_value='different'):
            with self.assertRaisesRegex(records.RunModeError, 'Physics mismatch'):
                runner.replay(folder)
        with (folder / records.MOTION).open('ab') as stream:
            stream.write(b'corrupt')
        with self.assertRaisesRegex(records.RunModeError, 'Changed file'):
            runner.replay(folder)

    def record(self, done=True):
        def run(client):
            client.call('wait', {'seconds': .2})
            client.call('wait', {'seconds': .1})
            if done:
                client.call('done', {})
        receipt, ep, folder = offline.record_inproc('D02-06', NS(run=run), runs_root=self.root)
        self.assertIsNone(ep.grade)
        self.assertEqual(receipt['steps'], 300)
        self.runs.clear()
        return Path(folder)

    def reseal(self, folder, member):
        p = folder / offline.RECORDING
        receipt = json.loads(p.read_bytes())
        data = (folder / member).read_bytes()
        receipt['files'][member] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        p.write_text(json.dumps(receipt))

    def change_call(self, folder, index, **changes):
        rows = list(records.read_log(str(folder)))
        [r for r in rows if r['k'] == 'call'][index].update(changes)
        self.rewrite_log(folder, rows)

    def rewrite_log(self, folder, rows):
        p = folder / records.LOG
        p.unlink()
        stream = records.Log(str(p))
        for row in rows:
            stream.append(row)
        stream.close()
        self.reseal(folder, records.LOG)

    def test_recompute_without_writes(self):
        folder = self.record()
        before = {p: p.read_bytes() for p in folder.rglob('*') if p.is_file()}
        report = grade_recording(folder)
        self.assertTrue(report['verified'] and report['grade']['success'])
        self.assertFalse(report['tail_unused'] or report['formal'])
        self.assertEqual((report['graded_calls'], report['graded_steps']), (2, 300))
        self.assertEqual([(flag, b.tick) for flag, b in self.runs], [(False, 300)])
        self.assertEqual(before, {p: p.read_bytes() for p in folder.rglob('*') if p.is_file()})

    def test_external_stop_is_not_done(self):
        report = grade_recording(self.record(done=False))
        self.assertEqual(report['grade']['terminated'], 'agent_stopped')
        self.assertFalse(report['grade']['success'])

    def test_terminal_during_wait_checks_tail_without_credit(self):
        folder = self.record()
        self.fail_at = 30
        report = grade_recording(folder)
        self.assertEqual(report['grade']['terminated'], 'fail_rule:G1')
        self.assertFalse(report['grade']['success'])
        self.assertTrue(report['tail_unused'] and report['full_capture_rechecked'])
        self.assertEqual((report['unused_calls'], report['unused_steps'], report['unused_rows']), (1, 270, 2))
        self.assertEqual([(flag, b.tick) for flag, b in self.runs], [(False, 30), (True, 300)])
        self.change_call(folder, 1, state_hash='f' * 16)
        with self.assertRaisesRegex(ValueError, 'state_hash'):
            grade_recording(folder)

    def test_reject_forbidden_or_damaged_tail_before_build(self):
        folder = self.record()
        for tool, args in [('run_code', {}), ('look', {}), ('unknown', {}), ('robot', {'op': 'depth', 'data': {}})]:
            self.change_call(folder, 1, tool=tool, args=args)
            with self.subTest(tool=tool), self.assertRaises(ValueError):
                grade_recording(folder)
        p = folder / records.LOG
        p.write_bytes(p.read_bytes()[:-2])
        self.reseal(folder, records.LOG)
        with self.assertRaises(ValueError):
            grade_recording(folder)
        self.assertFalse(self.runs)

    def test_reject_graded_legacy_changed_or_linked_run(self):
        folder = self.record()
        p = folder / records.RESULT
        p.write_text('{}')
        with self.assertRaises(ValueError):
            grade_recording(folder)
        p.unlink()
        p = folder / records.MANIFEST
        manifest = json.loads(p.read_bytes())
        for change in [dict(recording_version=1), dict(recording_version=2.), dict(capture_only=False),
                       dict(code={'tree_sha': 'e' * 64}), dict(formal=True),
                       dict(asset_manifest_sha256='d' * 64), dict(scene={'options': {'threads': -1}}),
                       dict(task=dict(manifest['task'], dir='../elsewhere')), dict(budget={'time_s': 1})]:
            p.write_text(json.dumps(dict(manifest, **change)))
            self.reseal(folder, records.MANIFEST)
            with self.subTest(change=change), self.assertRaises(ValueError):
                grade_recording(folder)
        p.rename(folder / 'original')
        p.symlink_to('original')
        with self.assertRaises(ValueError):
            grade_recording(folder)
        self.assertFalse(self.runs)

    def test_reject_resealed_divergence(self):
        folder = self.record()
        with patch.object(runner, 'fingerprint', return_value='changed'), self.assertRaisesRegex(ValueError, 'Opening'):
            grade_recording(folder)
        self.change_call(folder, 0, steps=199)
        with self.assertRaisesRegex(ValueError, 'steps'):
            grade_recording(folder)
        self.change_call(folder, 0, steps=200, response={'invented': True})
        with self.assertRaisesRegex(ValueError, 'response'):
            grade_recording(folder)

    def test_recompute_response_digests_even_for_interrupted_action_and_unused_tail(self):
        for failure, index in [(None, 0), (None, 2), (30, 0), (30, 1), (30, 2)]:
            with self.subTest(failure=failure, index=index):
                folder = self.record()
                self.fail_at = failure
                self.change_call(folder, index, response_sha256='a' * 64)
                with self.assertRaisesRegex(ValueError, f'Call {index + 1}: response digest'):
                    grade_recording(folder)

    def test_reject_resealed_extra_data_and_invalid_digests_before_build(self):
        folder = self.record(done=False)
        rows = list(records.read_log(str(folder)))
        for extra in [dict(k='visual', state={}), dict(k='event', src='scene', type='impact')]:
            self.rewrite_log(folder, rows[:1] + [extra] + rows[1:])
            with self.assertRaisesRegex(ValueError, 'Unexpected log record'):
                grade_recording(folder)
        for index, change in [(0, dict(response_sha256='BAD')), (0, dict(pressure=10)),
                              (-1, dict(response_sha256='f' * 64)),
                              (-1, dict(args={'reason': 'agent_stopped', 'detail': 'unexpected'}))]:
            self.rewrite_log(folder, rows)
            self.change_call(folder, index, **change)
            with self.assertRaises(ValueError):
                grade_recording(folder)
        self.assertFalse(self.runs)

    def test_rebuild_motion_index_before_replay(self):
        folder = self.record()
        p = folder / records.MANIFEST
        manifest = json.loads(p.read_bytes())
        manifest['motion_index']['nq'] += 1
        p.write_text(json.dumps(manifest))
        self.reseal(folder, records.MANIFEST)
        with self.assertRaisesRegex(ValueError, 'motion index'):
            grade_recording(folder)
        self.assertEqual(self.runs[0][1].tick, 0)

    def test_exhausted_budget_records_an_explicit_stop(self):
        def run(client):
            client.ep._handed = None
            client.ep.s['model_s'] = client.ep.budget['time_s']
            client.call('wait', {'seconds': .1})
        _, _, folder = offline.record_inproc('D02-06', NS(run=run), runs_root=self.root)
        report = grade_recording(folder)
        self.assertEqual(report['grade']['terminated'], 'budget_time')
        self.assertEqual((report['graded_calls'], report['graded_steps']), (0, 0))
        self.change_call(Path(folder), 0, model_s=0.)
        with self.assertRaisesRegex(ValueError, 'budget'):
            grade_recording(folder)

    def test_seal_and_call_chain(self):
        folder = self.record()
        p = folder / records.MOTION
        data = p.read_bytes()
        p.write_bytes(data[:-1])
        with self.assertRaisesRegex(ValueError, 'Seal'):
            grade_recording(folder)
        p.write_bytes(data)
        self.change_call(folder, 1, call=4)
        with self.assertRaisesRegex(ValueError, 'Call count'):
            grade_recording(folder)
        self.change_call(folder, 1, call=2, t0=.201)
        with self.assertRaisesRegex(ValueError, 'clock'):
            grade_recording(folder)
        self.assertFalse(self.runs)
