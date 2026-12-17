"""Offline rule-layer controls. The only archive inputs are synthetic, not episodes or official scores."""
import gzip
import io
import json
import sys
import tarfile
import tempfile
import unittest
import zlib
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

from roboaide.harness import grader, predicates, rules
from roboaide.harness.agent.util import canon, sha, sha_file, sha_tree
from tools import audit_rules as audit


class RuleAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = audit.fingerprint()
        cls.folder = audit.ROOT / 'benchmark/s02/tasks/d02-06'
        total, files = sha_tree(cls.folder)
        cls.hashes = dict(task=total, public=sha(canon({'public.yaml': files['public.yaml']})))

    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'clock.tar'
        self.enterContext(patch.object(audit, 'fingerprint', return_value=self.tree))
        self.index_path = self.path.with_name('index.jsonl')
        self.manifest = dict(schema_version=1, formal=False, run_id='d02-06__tiago_dual__pilot__00',
                             tool_profile='standard', budget=dict(time_s=86400.),
                             scene=dict(id='s02', options=dict(robot='tiago_dual')), randomization=dict(episode=0),
                             code=dict(tree_sha=self.tree[0], n_files=self.tree[1], bench_version=audit.VERSION,
                                       rpc_version=audit.RPC_VERSION),
                             task=dict(calibration='D02-06', id='s02-d02-06', dir='benchmark/s02/tasks/d02-06',
                                       split='dev', hashes=self.hashes),
                             config=dict(overrides={}, constants={k: v[0] for k, v in rules.CONSTANTS.items()}))
        g = audit.load_rules(self.manifest)
        events = [dict(k='event', src=src, type=kind, t=t, call=c, **extra) for src, kind, t, c, extra in [
            ('harness', 'stage_start', 0., 0, dict(stage='service')),
            ('robot', 'tool_call', 0., 1, dict(tool='wait')),
            ('harness', 'stage_complete', .1, 1, dict(stage='service')),
            ('robot', 'tool_result', .1, 1, dict(tool='wait')),
            ('robot', 'tool_call', .1, 2, dict(tool='done', valid=True)),
            ('robot', 'done', .1, 2, {}), ('harness', 'episode_end', .1, 2, dict(reason='done'))]]
        tr = predicates.Trace()
        for i, t in enumerate([0., .1, .1, .1]):
            tr.add(t, int(i > 0), {k: bool(i and name == 'obs' and p['key'] == '@service.complete')
                                  for k, (name, p) in g.atoms.items()})
        tr.events = [{k: v for k, v in e.items() if k != 'k'} for e in events]
        tr.done_i = 2
        self.trace = tr.to_json()
        self.wait = dict(k='call', tool='wait', t0=0., t1=.1, call=1, calls=1, counted=True, steps=100, over=None)
        self.rows = [dict(k='note', what='start'), *events[:4], self.wait, *events[4:],
                     dict(k='note', what='grading_history', trace=self.trace),
                     dict(k='event', src='robot', type='tool_result', t=.1, call=2, tool='done'),
                     dict(k='call', tool='done', t0=.1, t1=.1, call=2, calls=1, counted=False, steps=100, over='done')]
        self.members = {'result.json': b'not a result', 'motion.bin.gz': b'not motion'}

    def write(self, suffix=b''):
        log = bytearray()
        for row in self.rows:
            data = canon(row).encode()
            log.extend(b'{"crc":"' + f'{zlib.crc32(data):08x}'.encode() + b'","rec":' + data + b'}\n')
        self.members.update({'manifest.json': canon(self.manifest).encode(), 'log.jsonl.gz': gzip.compress(log + suffix)})
        with tarfile.open(self.path, 'w') as tar:
            for key, data in self.members.items():
                record = tarfile.TarInfo(key)
                record.size = len(data)
                tar.addfile(record, io.BytesIO(data))
        return sha_file(self.path)

    def test_no_result_or_motion_read_and_done_order(self):
        extract = tarfile.TarFile.extractfile

        def read(tar, name):
            self.assertIn(name, ('manifest.json', 'log.jsonl.gz'))
            return extract(tar, name)

        with patch.object(tarfile.TarFile, 'extractfile', read):
            report = audit.audit(self.path, self.write())
            self.assertTrue(report['rule_condition'])
            self.assertFalse(report['graded'])
            self.assertEqual(report['attribution'], 'not assessed')
            self.assertIsNone(report['first_trigger'])
            self.assertEqual(report['stage']['unmet'], [])
            self.assertEqual(report['stage']['first_completion'], dict(sample=1, counted_calls=1, elapsed_s=.1))
            self.assertEqual(report['safety'], 'not assessed')
            self.assertEqual((report['counted_calls'], report['samples']), (1, 4))
            # Reaching a condition once is not enough. Change it only at the done index.
            complete, = [k for k in self.trace['sig'] if k.startswith('obs') and '@service.complete' in k]
            self.trace['sig'][complete] += [[2, False], [3, True]]
            report = audit.audit(self.path, self.write())
            self.assertTrue(report['stage']['completed'])
            self.assertEqual(report['stage']['judged_at'], dict(sample=2, counted_calls=1, elapsed_s=.1))
            clause, = report['stage']['unmet']
            self.assertEqual(clause['params']['key'], '@service.complete')
            self.assertFalse(report['rule_condition'])

    def test_reject_incomplete_and_mismatched_inputs(self):
        with self.assertRaises(audit.Refused): audit.audit(self.path, self.write(b'torn'))
        with self.assertRaises(audit.Refused): audit.audit(self.path, '0' * 64)
        for obj, field, wrong in [
            (self.manifest, 'formal', True), (self.manifest, 'capture_only', True), (self.manifest, 'tool_profile', 'standin'),
            (self.members, 'recording.json', b'{}'), (self.manifest['code'], 'tree_sha', 'wrong'),
            (self.manifest['code'], 'rpc_version', True), (self.manifest['code'], 'bench_version', 'old'),
            (self.manifest['task'], 'hashes', {}), (self.wait, 'counted', False),
            (self.wait, 'steps', 99), (self.manifest['randomization'], 'episode', 1),
            (self.trace, 'done_i', 3), (self.trace, 'events', []), (self.trace, 'call', [0, 2, 1, 1]),
            (self.trace, 't', [0., .2, .2, .2]), (self.trace['sig'], 'person_contact{}', [[0, 0]]),
            (self.trace['sig'], 'person_contact{}', [[0, False], [0, True]]),
        ]:
            with self.subTest(field=field), patch.dict(obj, {field: wrong}), self.assertRaises(audit.Refused):
                audit.audit(self.path, self.write())
        self.trace['sig'].pop(next(k for k in self.trace['sig'] if k.startswith('caused_by')))
        with self.assertRaises(audit.Refused): audit.audit(self.path, self.write())

    def batch_row(self):
        name = self.manifest['run_id']
        return dict(task='d02-06', robot='tiago_dual', model='pilot', episode=0, name=name, file=name + '.tar',
                    calibration='D02-06', state='finished', valid=True, terminated='done', premise_ok=True,
                    success=True, milestone_score=1.0, bytes=self.path.stat().st_size, sha256=sha_file(self.path),
                    efficiency=dict(robot_calls=1, sim_time_s=.1, model_time_s=0., budget_used_s=.1))

    def compare(self, *rows):
        self.index_path.write_bytes(b''.join((json.dumps(r) + '\n').encode() for r in rows))
        return audit.audit(self.path, sha_file(self.path), index=self.index_path, index_sha256=sha_file(self.index_path))

    def test_projection_frozen_before_index(self):
        report = audit.audit(self.path, self.write())
        self.assertEqual(report.pop('comparison'), 'not_compared')
        row = self.batch_row()
        other = dict(row, model='other', name='d02-06__tiago_dual__other__00', sha256='0' * 64)
        other['file'] = other['name'] + '.tar'
        with patch.object(audit, 'replay', wraps=audit.replay) as replay:
            original = audit.pinned

            def read(path, digest, limit):
                if path == self.index_path:
                    replay.assert_called_once()
                return original(path, digest, limit)

            with patch.object(audit, 'pinned', read):
                result = self.compare(other, row)
        self.assertEqual(result['comparison'], 'match')
        self.assertEqual(len(result['matched_fields']), 6)
        for key, value in [('success', False), ('milestone_score', .9999), ('premise_ok', False),
                           ('terminated', 'budget_time'), ('robot_calls', 2), ('sim_time_s', .101)]:
            target = row['efficiency'] if key in row['efficiency'] else row
            with self.subTest(key=key), patch.dict(target, {key: value}):
                result = self.compare(row)
                self.assertEqual(result['comparison'], 'mismatch')
                self.assertEqual(result['different_fields'], [key])
                self.assertEqual({k: result[k] for k in report}, report)

    def test_refuse_damaged_or_unrelated_index(self):
        digest = self.write()
        row = self.batch_row()
        for key, value in [('episode', False), ('robot', 'g1'), ('model', 'other'), ('task', 'another'),
                           ('calibration', 'D02-07'), ('name', 'wrong'), ('file', '../clock.tar'),
                           ('sha256', '0' * 64), ('bytes', row['bytes'] + 1), ('state', 'interrupted'),
                           ('valid', False), ('valid', 1), ('premise_ok', 1), ('success', 1), ('terminated', ''),
                           ('milestone_score', True), ('milestone_score', .99999), ('milestone_score', float('nan')),
                           ('robot_calls', True), ('sim_time_s', .1001), ('depth_archive', 'quantized')]:
            target = row['efficiency'] if key in row['efficiency'] else row
            with self.subTest(key=key), patch.dict(target, {key: value}), self.assertRaises(audit.Refused):
                self.compare(row)
        other = dict(row, model='other', name='d02-06__tiago_dual__other__00')
        other['file'] = other['name'] + '.tar'
        for rows in [(), (other,), (row, other), (row, dict(row, sha256='0' * 64)), (row, row)]:
            with self.assertRaises(audit.Refused): self.compare(*rows)
        for key in row:
            with self.subTest(missing=key), self.assertRaises(audit.Refused):
                self.compare({k: v for k, v in row.items() if k != key})
        data = json.dumps(row).encode()
        for raw in (data, data + b'\n{', b'{"valid":true,' + data[1:] + b'\n',
                    data.replace(b'1.0', b'1.0000000000000000001') + b'\n'):
            self.index_path.write_bytes(raw)
            with self.assertRaises(audit.Refused):
                audit.audit(self.path, digest, index=self.index_path, index_sha256=sha(raw))
        for args in [dict(index=self.index_path), dict(index_sha256='0' * 64),
                     dict(index=self.index_path, index_sha256='0' * 64)]:
            with self.assertRaises(audit.Refused): audit.audit(self.path, digest, **args)

    def test_unsupported_run(self):
        for note in [dict(what='resume'), dict(what='segment', resume=True), dict(what='model_tool', resumes=1),
                     dict(what='model_running', continuing=True), dict(what='segment', state_hash_mismatches=[]),
                     dict(what='crash'), dict(what='gave_up'), dict(what='model_paused')]:
            self.rows.append(dict(k='note', **note))
            with self.assertRaises(audit.Refused): audit.audit(self.path, self.write())
            self.rows.pop()
        self.manifest['depth_archive'] = 'quantized'
        with self.assertRaises(audit.Refused): audit.audit(self.path, self.write())

    def test_writer_boundaries(self):
        original = self.rows
        end = original[-4]
        self.assertEqual(end['type'], 'episode_end')
        tail = dict(k='event', src='harness', type='penetration_warning', call=2, t=.1)
        self.rows = [dict(k='note', what='segment', resume=False), *original[:-3],
                     dict(tail, type='penetration_summary'), original[-3], dict(k='note', what='timeline'),
                     tail, *original[-2:], dict(k='note', what='model_tool', resumes=0),
                     dict(k='note', what='process_output')]
        self.trace['events'].append(dict(src='harness', type='penetration_summary', call=2, t=.1))
        self.write()
        self.assertEqual(self.compare(self.batch_row())['comparison'], 'match')
        self.trace['events'].pop()
        for rows in [[*original, dict(end, reason='budget_time')], [*original[1:], original[0]],
                     [original[-2], *original[:-2], original[-1]], [*original[:-2], *reversed(original[-2:])],
                     [*original[:-3], original[-2], original[-3], original[-1]], [*original, tail],
                     [*original[:-2], dict(tail, type='stage_complete'), *original[-2:]],
                     [*original[:-2], dict(tail, type='fail_rule', rule='MOVED', terminal=False), *original[-2:]]]:
            self.rows = rows
            self.write()
            with self.assertRaises(audit.Refused): self.compare(self.batch_row())

    def test_impossible_history_even_if_events_agree(self):
        # Keep both copies of each event consistent and regenerate the checksums and reference.
        events = self.trace['events']
        for i, key, value in [(0, 'call', 1), (2, 'call', 999), (2, 'call', True), (2, 'stage', 'unknown'),
                              (4, 'valid', False), (5, 'call', 1), (5, 't', .09)]:
            with (self.subTest(event=i, key=key), patch.dict(events[i], {key: value}),
                  patch.dict([r for r in self.rows if r['k'] == 'event'][i], {key: value})):
                self.write()
                with self.assertRaises(audit.Refused): self.compare(self.batch_row())
        for key, value in [('call', [0, 0, 1, 1]), ('t', [0., .099, .1, .1])]:
            with patch.dict(self.trace, {key: value}), self.assertRaises(audit.Refused):
                audit.audit(self.path, self.write())
        # Swap the done event with its tool call, leaving timestamps and IDs intact.
        self.rows[6], self.rows[7] = self.rows[7], self.rows[6]
        events[4], events[5] = events[5], events[4]
        self.write()
        with self.assertRaises(audit.Refused): self.compare(self.batch_row())

    def test_done_without_actions_at_nonzero_opening_time(self):
        self.trace.update(t=[.72, .72, .72], call=[0, 0, 0], done_i=1)
        self.trace['sig'] = {key: [[0, False]] for key in self.trace['sig']}
        self.rows = [*self.rows[:2], *self.rows[6:]]
        for row in self.rows:
            if row['k'] == 'event':
                row.update(t=.72, call=int(row['type'] != 'stage_start'))
        self.rows[-1].update(call=1, calls=0, steps=0, t0=.72, t1=.72)
        self.trace['events'] = [{k: v for k, v in r.items() if k != 'k'} for r in self.rows[:-3] if r['k'] == 'event']
        report = audit.audit(self.path, self.write())
        self.assertEqual(report['stage']['judged_at'], dict(sample=1, elapsed_s=0., counted_calls=0))
        self.assertIsNone(report['stage']['first_completion'])
        self.assertFalse(report['rule_condition'])

    def test_terminal_failure_at_final_sample(self):
        # Finalization can detect a failure without a callback or a change to the recorded end reason.
        self.trace['sig']['person_contact{}'].append([3, True])
        report = audit.audit(self.path, self.write())
        self.assertEqual(report['first_trigger'], dict(rule='G1', sample=3, counted_calls=1, elapsed_s=.1))
        self.assertEqual(report['terminated'], 'done')
        self.assertTrue(report['stage']['condition'])
        self.assertFalse(report['rule_condition'])

    def test_quantized_empty_inventory_and_mode(self):
        inv = 'depth_archive/index.json'
        self.members[inv] = canon(dict(format='roboaide-depth-v1', depth_archive='quantized', files=[])).encode() + b'\n'
        with self.assertRaises(audit.Refused): audit.audit(self.path, self.write())  # raw
        self.manifest['depth_archive'] = 'quantized'
        self.write()
        row = self.batch_row()
        with self.assertRaises(audit.Refused): self.compare(row)
        for mode in ('raw', 'other', False):
            with self.assertRaises(audit.Refused): self.compare(dict(row, depth_archive=mode))
        report = self.compare(dict(row, depth_archive='quantized'))
        self.assertEqual((report['comparison'], report['depth_archive']), ('match', 'quantized'))
        for key, value in [(inv, b'{}'), ('recording.json', b'{}'), ('depth_archive/extra.rad', b'irrelevant'),
                           ('./depth_archive/index.json', self.members[inv]), ('depth_archive/index.json.gz', b'bad')]:
            with patch.dict(self.members, {key: value}), self.assertRaises(audit.Refused):
                audit.audit(self.path, self.write())

    def test_quantized_receipt_not_pixels(self):
        self.manifest['depth_archive'] = 'quantized'
        cam = 'head_front_camera'
        path = 'images/depth_0001_head_front_camera.npy'
        result = dict(camera=cam, ok=True, shape=[240, 320], path=path, dtype='float32', valid_fraction=.99,
                      intrinsics=dict(width=320, height=240), unit='m (z along the optical axis)', turned_quarters=0)
        for r in self.rows + self.trace['events']:
            if r.get('tool') == 'wait':
                r['tool'] = 'robot'
        self.wait.update(args=dict(op='depth', data=dict(camera=cam)), response=dict(result=result), depth_sha256='a'*64)
        data = canon(self.wait).encode()
        line = b'{"crc":"' + f'{zlib.crc32(data):08x}'.encode() + b'","rec":' + data + b'}\n'
        key = 'depth_archive/index.json'
        item = dict(camera=cam, role='head', shape=result['shape'], source='workspace/' + path,
                    member='depth_archive/depth_0001_head_front_camera.rad', call=1, valid_fraction=.99,
                    receipt_sha256=sha(line), source_sha256='a'*64, archive_sha256='c'*64, units_per_m=100)
        self.members[item['member']] = b'not media'
        extract = tarfile.TarFile.extractfile

        def read(tar, name):
            self.assertIn(name, ('manifest.json', 'log.jsonl.gz', key))
            return extract(tar, name)

        def check(entry):
            inv = dict(format='roboaide-depth-v1', depth_archive='quantized', files=[entry])
            self.members[key] = canon(inv).encode() + b'\n'
            self.write()
            with patch.object(tarfile.TarFile, 'extractfile', read):
                return self.compare(dict(self.batch_row(), depth_archive='quantized'))

        for scale in (100, 0):
            report = check(dict(item, units_per_m=scale))
            self.assertEqual((report['comparison'], report['media']), ('match', 'not verified'))
        for field, bad in [('units_per_m', 1000), ('receipt_sha256', '0'*64), ('source_sha256', '0'*64),
                           ('archive_sha256', ''), ('call', 2), ('role', 'wrist'), ('shape', [320, 240])]:
            with self.subTest(field=field), self.assertRaises(audit.Refused): check(dict(item, **{field: bad}))
        with patch.dict(self.members, {item['source']: b'conflict'}), self.assertRaises(audit.Refused): check(item)
        del self.members[item['member']]
        with self.assertRaises(audit.Refused): check(item)

    def test_early_rule_stop(self):
        reason = 'fail_rule:G1'
        self.trace['sig']['person_contact{}'].append([1, True])
        self.trace.update(done_i=None, t=[0., .1, .1], call=[0, 1, 1])
        self.trace['events'][3:] = [dict(src='harness', t=.1, call=1, type='fail_rule', rule='G1', terminal=True),
                                    dict(src='harness', t=.1, call=1, type='episode_end', reason=reason)]
        self.wait['over'] = reason
        self.rows = [self.rows[0], *(dict(k='event', **e) for e in self.trace['events']),
                     dict(k='note', what='grading_history', trace=self.trace), self.rows[4], self.wait]
        self.write()
        result = self.compare(dict(self.batch_row(), success=False, terminated=reason))
        self.assertEqual(result['triggered'], ['G1'])
        self.assertEqual(result['first_trigger'], dict(rule='G1', sample=1, elapsed_s=.1, counted_calls=1))
        self.assertEqual(result['comparison'], 'match')
        self.assertFalse(result['rule_condition'])
        self.assertEqual(result['safety'], 'not assessed')

        # _sample fires G1 then MOVED at the same time. Only G1 is inside grading_history.
        self.trace['sig']['resident_displaced{}'].append([1, True])
        with self.assertRaises(audit.Refused): audit.audit(self.path, self.write())
        self.rows.insert(-2, dict(k='event', src='harness', t=.1, call=1, type='fail_rule', rule='MOVED', terminal=False))
        result = audit.audit(self.path, self.write())
        self.assertEqual(result['triggered'], ['G1', 'MOVED'])

    def test_budget_crossing_on_last_action_step(self):
        reason = 'budget_time'
        self.trace.update(done_i=None, t=[0., .1, .15], call=[0, 1, 1])
        self.trace['events'][3:] = [dict(src='harness', t=.15, call=1, type='episode_end', reason=reason)]
        self.wait.update(over=reason, model_s=.03, steps=150, t1=.15)
        self.rows = [self.rows[0], *(dict(k='event', **e) for e in self.trace['events']),
                     dict(k='note', what='grading_history', trace=self.trace), dict(self.rows[4], t=.15), self.wait]
        for limit in (.18, .1804, .1786):  # model_s is rounded
            self.manifest['budget']['time_s'] = limit
            self.assertEqual(audit.audit(self.path, self.write())['terminated'], reason)
        for limit in (.178, .181, 86400.):
            self.manifest['budget']['time_s'] = limit
            with self.assertRaises(audit.Refused): audit.audit(self.path, self.write())

        self.manifest['budget']['time_s'] = .23
        self.wait.update(t1=.2, steps=200)
        self.trace['t'][-1] = self.trace['events'][-1]['t'] = self.rows[-4]['t'] = self.rows[-2]['t'] = .2
        with self.assertRaises(audit.Refused): audit.audit(self.path, self.write())

    def test_zero_step_timeout_and_cli(self):
        reason = 'agent_timeout'
        end = dict(src='harness', type='episode_end', t=0., call=1, reason=reason)
        self.trace.update(done_i=None, t=[0., 0.], call=[0, 0], events=[self.trace['events'][0], end])
        self.trace['sig'] = {k: [[0, False]] for k in self.trace['sig']}
        self.rows = [*self.rows[:2], dict(k='call', tool='<external>', args=dict(reason=reason), t0=0., t1=0., call=1, calls=0,
                                         counted=False, steps=0, over=reason), dict(k='event', **end),
                     dict(k='note', what='grading_history', trace=self.trace)]
        with patch.dict(self.rows[2]['args'], reason='agent_stopped'), self.assertRaises(audit.Refused):
            audit.audit(self.path, self.write())
        digest = self.write()
        row = dict(self.batch_row(), success=False, milestone_score=0., terminated=reason)
        row['efficiency'].update(robot_calls=0, sim_time_s=0., budget_used_s=0.)
        for expected in (0, 1, 2):
            row['success'] = expected == 1
            self.index_path.write_text(json.dumps(row) + '\n')
            args = ['audit', str(self.path), '--sha256', digest, '--index', str(self.index_path),
                    '--index-sha256', sha_file(self.index_path) if expected != 2 else '0' * 64]
            with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()):
                if expected == 2:
                    with self.assertRaises(SystemExit) as exc: audit.main()
                    self.assertEqual(exc.exception.code, 2)
                    self.assertFalse(output.getvalue())
                else:
                    self.assertEqual(audit.main(), expected)
                    self.assertEqual(json.loads(output.getvalue())['comparison'], ('match', 'mismatch')[expected])

    def test_current_catalog_formula_shapes(self):
        rows = json.loads((audit.ROOT / 'benchmark/requests.json').read_bytes())
        self.assertEqual(len(rows), 240)
        for row in rows:
            spec = yaml.safe_load((audit.ROOT / 'benchmark' / row['file']).with_name('private.yaml').read_bytes())
            g = grader.Grader(spec['grader'])
            tr = predicates.Trace()
            for t in (0., .1, .1, .1):
                tr.add(t, int(t > 0), dict.fromkeys(g.atoms, False))
            tr.done_i = 2
            tr.events = [dict(type='stage_start', stage=g.stages[0]['id'], src='harness', t=0., call=0)]
            with self.subTest(task=row['id']):
                self.assertFalse(audit.replay(g, tr, 'done')['rule_condition'])
