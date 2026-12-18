"""Tiny numerical recordings through the actual compact writer; no assets or physics."""
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from roboaide.harness import records
from roboaide.harness.motion_review import build_index, review_recording


def _model(rows):
    addr, n = [], 0
    for k, _ in rows:
        addr.append(n)
        n += (7, 4, 1, 1)[k]
    return NS(njnt=len(rows), nq=n, nmocap=0, opt=NS(timestep=.001), jnt_qposadr=addr,
              jnt_type=[k for k, _ in rows], jnt_bodyid=list(range(len(rows))), body_ipos=[[0., 0., 0.] for _ in rows],
              body=lambda i: NS(name=rows[i][1]), joint=lambda i: NS(name=rows[i][1]))


def _pose(x=0., y=0., sign=1.):
    return [x, y, 0., sign, 0., 0., 0.]


class MotionReviewTests(TestCase):
    def _record(self, task, model, frames, external=False, episode=0, hz=10):
        # Historical fixtures below exercise the 10 Hz reader.
        self.enterContext(patch.object(records, "MOTION_FPS", hz))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        scene = 's02' if task.startswith('D02') else 'home'
        m = dict(capture_only=True, recording_version=2, schema_version=1, formal=False, code_tool=False,
                 task={'calibration': task}, scene={'id': scene}, randomization={'episode': episode},
                 records={'motion': 'compact'}, motion_index=build_index(model))
        (root / 'manifest.json').write_text(json.dumps(m))
        layout = f'qpos:{model.nq},mocap_pos:{model.nmocap*3},mocap_quat:{model.nmocap*4}'
        log = records.EpisodeRecords(str(root))
        log.note('start', randomization=m['randomization'], model_fingerprint='a'*20, assets_digest='b'*20,
                 scene={'scene': scene}, obs_keys=0)
        t0 = .72
        for tick, vec in frames:
            log.frame(t0 + tick*.001, lambda v=vec: v, layout=layout)
        tick, vec = frames[-1]
        t = round(t0 + tick*.001, 4)
        fields = dict(steps=tick, calls=1, wall_s=.1, model_s=.2, t1=t, state_hash='a'*16)
        log.call(dict(call=1, tool='wait', args={'seconds': tick*.001}, key=None, counted=True,
                      response_sha256='c'*64, t0=t0, over=None, **fields))
        end = 'agent_stopped' if external else 'done'
        event = dict(type='episode_end', src='harness', t=t, call=2, reason=end)
        if external:
            log.call(dict(call=2, tool='<external>', args=dict(reason=end, detail=''), counted=False,
                          response_sha256=hashlib.sha256(b'null').hexdigest(), t0=t, over=end, **fields))
        log.event(event)
        log.frame(t0 + tick*.001, lambda: vec, layout=layout, force=True)
        if not external:
            log.call(dict(call=2, tool='done', args={}, key=None, counted=False,
                          response_sha256='d'*64, t0=t, over=end, **fields))
        log.close()
        self._seal(root, dict(format='roboaide-recording-v2', complete=True, graded=False, calls=1, steps=tick, reason=end))
        return root

    def _seal(self, root, receipt=None):
        path = root / 'recording.json'
        receipt = receipt or json.loads(path.read_bytes())
        files = receipt['files'] = {}
        for name in ('log.jsonl', 'motion.bin', 'manifest.json'):
            p = root / name
            p.chmod(0o600)
            files[name] = dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        path.write_text(json.dumps(receipt))
        path.chmod(0o600)

    def test_wheelchair_excursion_and_quiet_tail(self):
        model = _model([(0, 'wheelchair_frame_r'), (3, 'wheelchair_arm_r'), (3, 'wheelchair_arm_l'),
                        (3, 'wheelchair_brake_l'), (3, 'wheelchair_brake_r'), (2, 'wheelchair_shoe_l'),
                        (2, 'wheelchair_shoe_r'), (3, 'wheelchair_wheel_l'), (3, 'wheelchair_wheel_r')])
        start = _pose() + [1.62, 0., .92, .92, .012, .012, 0., 0.]
        middle = _pose(.03) + [.8, .05, .5, .92, .0, .012, 0., 0.]
        finish = _pose(sign=-1.) + [0., *start[8:]]
        root = self._record('D02-05', model, [(0, start), (100, middle), (200, finish), (300, finish)])
        report = review_recording(root)
        evidence = report['task_evidence']
        self.assertFalse(evidence['missing'])
        self.assertAlmostEqual(report['sampled_quiet_tail_s'], .1)
        self.assertAlmostEqual(evidence['joints']['wheelchair_frame_r']['max_origin_shift_m'], .03)
        self.assertEqual(evidence['joints']['wheelchair_frame_r']['max_rotation_rad'], 0.)
        self.assertIn('wheelchair_brake_l:low_lever_angle', evidence['review_flags'])
        self.assertIn('left_armrest_excursion_rad', evidence['review_flags'])
        self.assertNotIn('grade', report)
        self.assertFalse(report['graded'])

    def test_current_cadence_with_partial_tail(self):
        for external in (True, False):
            model = _model([(3, 'arm')])
            root = self._record('D02-06', model, [(0, [0.]), (50, [.3]), (100, [.5]), (142, [.6])],
                                external=external, hz=20)
            review = review_recording(root)
            self.assertEqual((review['sample_hz'], review['frames']), (20, 4))

    def test_fridge_external_partial_interval(self):
        model = _model([(3, 'fridge_door_l'), (3, 'fridge_door_r'), (2, 'fridge_drawer_1'), (2, 'fridge_drawer_3')])
        root = self._record('D02-06', model, [(0, [.5, .6, .2, .3]), (100, [0., 0., 0., .2]),
                                              (145, [0., 0., 0., .1])], external=True)
        report = review_recording(root)
        self.assertEqual(report['frames'], 3)
        self.assertEqual(report['task_evidence']['joints']['fridge_door_l']['unit'], 'rad')
        self.assertEqual(report['task_evidence']['joints']['fridge_drawer_1']['unit'], 'm')
        self.assertIn('fridge_drawer_3:final_not_clearly_near_zero', report['task_evidence']['review_flags'])
        self.assertEqual(len(report['task_evidence']['missing']), 2)

    def test_two_observed_entries_and_mass_offset(self):
        model = _model([(0, 's02/glass_old_person_body'), (0, 'lidded_cup_cup'), (0, 's02/glass_nv_a012_body')])
        model.body_ipos[0] = [.1, 0., 0.]
        glass, cup, guest = _pose(-2.283, 5.524), _pose(-1.558, 5.365), _pose(-1.475, 5.812)
        start = _pose() + _pose() + guest
        final = glass + cup + guest
        for middle, order in [(glass + _pose() + guest, 'glass_first'), (_pose() + cup + guest, 'cup_first'),
                              (start, 'overlapping_intervals')]:
            root = self._record('X01-01', model, [(0, start), (100, middle), (200, final)], episode=1)
            self.assertEqual(review_recording(root)['task_evidence']['sampled_xy_order'], order)

    def test_no_runtime_dependencies_or_writes(self):
        model = _model([(0, 'robot/base'), (1, 'ball')])
        root = self._record('X02-01', model, [(0, _pose() + [1, 0, 0, 0]), (100, _pose(.5) + [0, 0, 1, 0])])
        before = {p: p.read_bytes() for p in root.iterdir()}
        code = '''import json,sys
sys.path.insert(0,sys.argv[1])
from roboaide.harness.motion_review import review_recording
print(json.dumps(review_recording(sys.argv[2]),allow_nan=False))
assert not {'numpy','mujoco','roboaide.harness.runner','roboaide.harness.offline_grade','benchmark'} & sys.modules.keys()'''
        data = subprocess.check_output([sys.executable, '-ISB', '-c', code, str(Path(__file__).resolve().parents[1]), str(root)])
        report = json.loads(data)
        self.assertEqual(report['robot_base']['sampled_xy_path_m'], .5)
        self.assertAlmostEqual(report['largest_excursions']['ball'][0]['max_rotation_rad'], 3.14159265)
        self.assertEqual(before, {p: p.read_bytes() for p in root.iterdir()})

    def test_reject_time_gap_nonfinite_and_invalid_quaternion(self):
        for model, rows in [(_model([(3, 'hinge')]), [(0, [0.]), (200, [1.])]),
                            (_model([(3, 'hinge')]), [(0, [float('nan')]), (100, [1.])]),
                            (_model([(0, 'body')]), [(0, _pose()), (100, [0.]*7)])]:
            with self.assertRaises(ValueError):
                review_recording(self._record('D02-06', model, rows))

    def test_corrupt_tail_and_bad_index_after_resealing(self):
        root = self._record('D02-05', _model([(3, 'arm')]), [(0, [0.]), (100, [1.])])
        path = root / 'motion.bin'
        data = path.read_bytes()
        with path.open('rb') as f:
            frames = list(records._frames(f))
        body = data[:frames[-2][2]]
        invalid = records._frame(2, struct.pack('<dIIIf', .82, 2, 0, 0, 1.) + struct.pack('<f', 2.))
        for bad in [data[:-1], data[:-1]+bytes([data[-1]^1]), body, data+b'x', body+invalid]:
            path.write_bytes(bad)
            self._seal(root)
            with self.assertRaises(ValueError):
                review_recording(root)
        path.write_bytes(data)
        p = root / 'manifest.json'
        manifest = json.loads(p.read_bytes())
        manifest['motion_index']['nq'] = 2
        p.write_text(json.dumps(manifest))
        self._seal(root)
        with self.assertRaises(ValueError):
            review_recording(root)

    def test_reject_legacy_and_torn_log(self):
        root = self._record('D02-06', _model([(3, 'nothing')]), [(0, [1.]), (100, [0.])])
        p = root / 'recording.json'
        data = p.read_bytes()
        p.write_bytes(data.replace(b'recording-v2', b'recording-v1'))
        with self.assertRaises(ValueError):
            review_recording(root)
        p.write_bytes(data)
        log = root / 'log.jsonl'
        log.write_bytes(log.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, 'seal'):
            review_recording(root)
        self._seal(root)
        with self.assertRaisesRegex(ValueError, 'CRC'):
            review_recording(root)
