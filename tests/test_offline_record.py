"""Recording lifecycle tests with real manifests and writers, no scenes or policy execution."""
import hashlib
import io
import json
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from roboaide import paths
from roboaide.harness import offline, records, runner
from roboaide.harness.episode import HARNESS_TOOLS


class _Capture:
    capture_only = True
    toolmap = {t['name']: t for t in HARNESS_TOOLS}
    grade = None
    start_info = {'model_fingerprint': 'example'}

    def __init__(self, folder):
        self.b = SimpleNamespace(model=object())
        self.log = records.EpisodeRecords(folder)
        self.s = dict(calls=0, steps=0, over=None, graded=False)

    def begin(self):
        self.manifest_at_begin = json.loads((Path(self.log.dir) / records.MANIFEST).read_bytes())
        self.log.frame(0., lambda: [0.], force=True)

    def hello(self):
        return {'finished': False, 'tools': list(self.toolmap.values())}

    def robot_call(self, tool, args):
        counted = tool not in ('done', '<external>')
        self.s['calls'] += int(counted)
        self.s['steps'] += 100 * int(tool == 'wait')
        if not counted:
            self.s['over'] = args.get('reason', 'done')
            self.log.event(dict(src='harness', type='episode_end', reason=self.s['over']))
        self.last_hash = str(self.s['steps'])
        self.log.call(dict(tool=tool, counted=counted, args=args, model_s=.123456789, state_hash=self.last_hash,
                           response_sha256='c' * 64, **self.s))
        return {'finished': not counted}

    def external_end(self, reason, detail=''):
        self.robot_call('<external>', dict(reason=reason, detail=detail))


class OfflineRecord(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(paths, 'check_pack', return_value='a' * 64))
        self.enterContext(patch.object(runner.fetch, 'require_robot_sources'))
        self.enterContext(patch.object(runner, 'scene_options', return_value={'robot': 'tiago_dual'}))
        self.enterContext(patch.object(runner, 'code_version', return_value={'tree_sha': 'b' * 64}))
        self.index = self.enterContext(patch('roboaide.harness.motion_review.build_index',
                                             return_value={'nq': 1, 'nmocap': 0}))
        self.build = self.enterContext(patch.object(runner, 'build_episode', side_effect=self.capture))

    def capture(self, folder, manifest, *, prewarm, capture_only):
        self.assertIs(prewarm, False)
        self.assertIs(capture_only, True)
        self.assertIs(manifest['capture_only'], True)
        self.assertEqual(manifest['recording_version'], 2)
        self.assertNotIn('motion_index', manifest)
        self.assertEqual(manifest['records'], {'motion': 'compact'})
        self.assertIs(manifest['formal'], False)
        self.assertFalse(manifest['code_tool'])
        self.assertEqual(manifest['asset_manifest_sha256'], 'a' * 64)
        self.ep = _Capture(folder)
        return self.ep

    def test_script_receipt_not_result(self):
        script = self.root / 'calls.json'
        script.write_text('[{"tool":"wait","args":{"seconds":0.1}},{"tool":"done"}]')
        with redirect_stdout(io.StringIO()) as out:
            code = offline.main(['record', 'D02-06', '--runs', str(self.root), '--run-id', 'a', '--script', str(script)])
        self.assertEqual(code, 0)
        folder = self.root / 'a'
        receipt = json.loads((folder / 'recording.json').read_bytes())
        self.assertEqual(json.loads(out.getvalue()), dict(receipt, run_dir=str(folder.resolve())))
        self.assertFalse((folder / records.RESULT).exists())
        self.assertEqual(receipt['format'], 'roboaide-recording-v2')
        self.index.assert_called_once_with(self.ep.b.model)
        manifest = json.loads((folder / records.MANIFEST).read_bytes())
        self.assertEqual(manifest, self.ep.manifest_at_begin)
        self.assertEqual(manifest['motion_index'], self.index.return_value)
        self.assertEqual({p.name for p in folder.iterdir() if p.is_file()}, set(receipt['files']) | {offline.RECORDING})
        self.assertFalse(receipt['graded'])
        self.assertTrue(receipt['complete'])
        self.assertEqual((receipt['calls'], receipt['steps'], receipt['reason']), (1, 100, 'done'))
        self.assertEqual(set(receipt['files']), {records.MANIFEST, records.LOG, records.MOTION})
        for name, info in receipt['files'].items():
            data = (folder / name).read_bytes()
            self.assertEqual(info, dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        self.assertEqual(next(records.read_log(str(folder)))['what'], 'start')
        self.assertTrue(self.ep.log.log._f.closed and self.ep.log.motion._f.closed)
        with self.assertRaises(FileExistsError):
            offline.record_inproc('D02-06', Mock(), runs_root=self.root, run_id='a')

    def test_catalog_default_and_explicit_zero(self):
        script = self.root / 'done.json'
        script.write_text('[{"tool":"done"}]')
        for request in ('X01-01', 'D06-22'):
            for expected, flags in [(1, []), (0, ['--episode', '0'])]:
                with self.subTest(request=request, expected=expected), redirect_stdout(io.StringIO()):
                    self.assertEqual(offline.main(['record', request, '--runs', str(self.root), '--script', str(script), *flags]), 0)
                    self.assertEqual(self.ep.manifest_at_begin['randomization']['episode'], expected)
        path = offline._task_path('X01-01', 0)
        offline.record_inproc(path, SimpleNamespace(run=lambda c: None), runs_root=self.root)
        self.assertEqual(self.ep.manifest_at_begin['randomization']['episode'], 1)
        with self.assertRaises(ValueError):
            offline._task_path('X01-01', None)

    def test_no_receipt_without_index_or_after_manifest_change(self):
        agent = SimpleNamespace(run=lambda c: None)
        self.index.return_value = None
        with self.assertRaisesRegex(ValueError, 'motion index'):
            offline.record_inproc('D02-06', agent, runs_root=self.root, run_id='missing')
        self.assertTrue(self.ep.log.log._f.closed)
        self.assertFalse((self.root / 'missing' / offline.RECORDING).exists())

        def alter(client):
            path = self.root / 'altered' / records.MANIFEST
            manifest = json.loads(path.read_bytes())
            manifest['motion_index']['nq'] = True  # not the integer 1
            path.write_text(json.dumps(manifest))

        self.index.return_value = {'nq': 1, 'nmocap': 1}
        with self.assertRaisesRegex(ValueError, 'model index'):
            offline.record_inproc('D02-06', agent, runs_root=self.root, run_id='mismatch')
        self.assertFalse((self.root / 'mismatch' / offline.RECORDING).exists())
        self.index.return_value = {'nq': 1, 'nmocap': 0}
        with self.assertRaisesRegex(ValueError, 'Manifest changed'):
            offline.record_inproc('D02-06', SimpleNamespace(run=alter), runs_root=self.root, run_id='altered')
        self.assertFalse((self.root / 'altered' / offline.RECORDING).exists())

    def test_recording_hello_only_advertises_callable_tools(self):
        cameras = {'type': 'array', 'items': {'type': 'string'}}
        ops = ['camera_info', 'depth', 'state', 'native', 'gripper', 'action_batch']
        props = {'op': {'type': 'string', 'enum': ops}, 'data': {'type': 'object'}, 'cameras': cameras}
        robot = {'name': 'robot', 'parameters': {'type': 'object', 'properties': props,
                                                  'required': ['op', 'data'], 'additionalProperties': False}}
        tools = [*HARNESS_TOOLS, {'name': 'run_code'}, robot]
        opening = {'tools': tools, 'task': {'cameras': {'robot': [{'name': 'head'}]}}, 'calls_done': 0}
        original = json.dumps(opening)

        def run(client):
            client.ep.toolmap = {t['name']: t for t in tools}
            client.ep.hello = lambda: opening
            hello = client.hello()
            visible = {t['name']: t for t in hello['tools']}
            self.assertEqual(set(visible), set(offline.TOOLS))
            self.assertEqual(hello['task'], opening['task'])
            schema = visible['robot']['parameters']
            self.assertNotIn('cameras', schema['properties'])
            self.assertEqual(schema['properties']['op']['enum'], ['camera_info', 'state', 'gripper', 'action_batch'])
            self.assertEqual(schema['required'], ['op', 'data'])
            self.assertEqual(client.hello(), hello)
            self.assertEqual(json.dumps(runner.InprocClient(client.ep).hello()), original)
            for name, args in [('look', {'cameras': ['head']}), ('run_code', {}), ('robot', {'op': 'depth', 'data': {}}),
                               ('robot', {'op': 'state', 'data': {}, 'cameras': ['head']}),
                               ('robot', {'op': 'action_batch', 'data': {'actions': [{'op': 'native'}]}})]:
                with self.subTest(name=name, args=args), self.assertRaises(ValueError):
                    client.call(name, args)
            client.call('robot', {'op': 'camera_info', 'data': {'camera': 'head'}})
            client.call('done', {})

        receipt, _, _ = offline.record_inproc('D02-06', SimpleNamespace(run=run), runs_root=self.root)
        self.assertEqual(receipt['calls'], 1)

    def test_stopped_and_failed_agents(self):
        receipt, _, folder = offline.record_inproc('D02-06', SimpleNamespace(run=lambda c: None), runs_root=self.root)
        self.assertEqual(receipt['reason'], 'agent_stopped')
        self.assertEqual(next(records.records(folder, 'call'))['tool'], '<external>')
        agent = SimpleNamespace(run=lambda c: c.call('run_code', {}))
        with self.assertRaises(ValueError):
            offline.record_inproc('D02-06', agent, runs_root=self.root, run_id='failed')
        self.assertTrue(self.ep.log.log._f.closed)
        self.assertFalse((self.root / 'failed' / 'recording.json').exists())

    def test_no_receipt_on_invalid_schema_or_torn_tail(self):
        with self.assertRaisesRegex(ValueError, 'Invalid recording arguments'):
            offline.record_inproc('D02-06', offline._Script([{'tool': 'done', 'args': {'extra': 1}}]),
                                  runs_root=self.root, run_id='invalid')
        self.assertFalse((self.root / 'invalid' / offline.RECORDING).exists())

        def damage(client):
            client.call('done', {})
            client.ep.log.commit()
            with (self.root / 'torn' / records.LOG).open('ab') as stream:
                stream.write(b'{')

        with self.assertRaisesRegex(ValueError, 'Incomplete recording'):
            offline.record_inproc('D02-06', SimpleNamespace(run=damage), runs_root=self.root, run_id='torn')
        self.assertFalse((self.root / 'torn' / offline.RECORDING).exists())

    def test_reject_before_capture(self):
        for opts in ({'run_id': '../elsewhere'}, {'run_id': str(self.root / 'elsewhere')}, {'episode': 1},
                     {'scene_options': {'threads': True}}, {'scene_options': {'render_cache': '/tmp'}}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                offline.record_inproc('D02-06', Mock(), runs_root=self.root, **opts)
        for row in ({'tool': 'run_code'}, {'tool': 'look'}, {'raw': 'x'}, {'tool': '__hang__'},
                    {'tool': 'robot', 'args': {'op': 'depth', 'data': {}}},
                    {'tool': 'robot', 'args': {'op': 'state', 'data': {}, 'cameras': []}},
                    {'tool': 'robot', 'args': {'op': 'action_batch', 'data': {'actions': [{'op': 'run_code'}]}}}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                offline._Script([{'tool': 'done'}, row])
        self.build.assert_not_called()

    def test_reject_raw_responses(self):
        def inject(client):
            client.ep.log.call({'response': {'sensor': [1.]}})
            client.call('done', {})

        with self.assertRaisesRegex(ValueError, 'response digests'):
            offline.record_inproc('D02-06', SimpleNamespace(run=inject), runs_root=self.root, run_id='raw')
        self.assertFalse((self.root / 'raw' / offline.RECORDING).exists())

    def test_grade_only_replays_on_request(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            offline.main(['grade', 'example', '--rep'])
        self.assertEqual(error.exception.code, 2)
        for flags, result in [([], {'verified': True, 'graded': False}),
                              (['--replay'], {'verified': True, 'grade': {'success': False}})]:
            target = Mock(return_value=result)
            modules = {'roboaide.harness.motion_review': None if flags else SimpleNamespace(review_recording=target),
                       'roboaide.harness.offline_grade': SimpleNamespace(grade_recording=target) if flags else None}
            with self.subTest(flags=flags), patch.dict(sys.modules, modules), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(offline.main(['grade', 'example', *flags]), 0)
                self.assertEqual(json.loads(out.getvalue()), result)
                target.assert_called_once_with('example')
        self.build.assert_not_called()
