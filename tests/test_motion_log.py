"""A common recorder for both modes. Only Debug has a camera archive."""
import io
import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np

from roboaide.harness import media, records, review
from roboaide.harness.episode import Episode
from tests.test_record_episode import World, task


class MotionLogTests(TestCase):
    def episode(self, debug, *, unstable=False):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder / 'manifest.json').write_text(json.dumps(dict(scene={'id': 's02'}, task={'id': task().id},
             randomization={'episode': 0}, retention='minimal', review='video', debug=debug)))
        b = World()
        b.robot.abort = Mock()
        b.sim.visual_state = {'screen': '01', 'lamp': True}
        b.robot.tool_specs = lambda _: [dict(name='robot', parameters={'type': 'object'})]
        b.robot.result = lambda: dict(ok=True, sensor={'measured_n': [9876.543], 'status': '±'})
        log = records.EpisodeRecords(folder)
        self.addCleanup(log.close)
        ep = Episode(task(), b, log, debug=debug)
        ep.begin()
        b.sim.visual_state.update(screen='02')
        del b.sim.visual_state['lamp']
        b.drain_events = Mock(side_effect=lambda: [dict(type='sound', t=b.t, kind='bell')] if b.t == .05 else [])
        b.unstable = unstable
        return folder, ep

    def finish(self, folder, ep):
        command = dict(op='gripper', data=dict(force_n=12.5))
        result = ep.robot_call('robot', command)
        if not result.get('finished'):
            self.assertEqual(result['result']['sensor']['measured_n'], [9876.543])
            ep.robot_call('done', {})
        ep.log.close()
        records.finish(folder)
        self.assertEqual(records.finish(folder), records.read_result(folder)["files"])
        return records.seal(folder)

    def test_end_flushes_sound_after_last_regular_sample(self):
        folder, ep = self.episode(False)
        ep.b.drain_events = Mock(return_value=[dict(t=ep.b.t, type='sound', kind='chime')])
        ep.robot_call('done', {})
        ep.log.close()
        records.finish(folder)
        self.assertEqual([r['kind'] for r in records.records(folder, 'event') if r['type'] == 'sound'], ['chime'])

    def test_identical_trajectories_and_sparse_display_changes(self):
        saved = []
        for debug in (True, False):
            folder, ep = self.episode(debug)
            archive = self.finish(folder, ep)
            self.assertTrue(records.check_sealed(folder, archive))
            summary = review.inspect(archive)
            self.assertEqual(summary['sounds'], 1)
            self.assertEqual(summary['motion']['frames'], 4)
            rows = list(records.read_log(folder))
            self.assertNotIn('9876.543', json.dumps(rows))
            self.assertEqual([r['change'] for r in rows if 'change' in r], [{'screen': '02'}])
            self.assertTrue(all('evidence' not in r and 'response' not in r for r in rows))
            self.assertNotIn('grade', records.read_result(folder))
            self.assertFalse((folder / media.ARCHIVE).exists())
            visuals = [r['state'] for r in records.records(archive, 'visual')]
            self.assertEqual(visuals, [{'lamp': True, 'screen': '01'}, {'screen': '02'}])
            saved.append((visuals, (folder / records.MOTION).read_bytes()))
        self.assertEqual(*saved)

    def test_only_requested_camera_bytes_survive(self):
        folder, ep = self.episode(True)
        original = np.array([[.1234, np.nan, 3.14]], dtype='<f4')
        ep.b.record_depth('images/depth_0001_head.npy', original, ep.b.t)
        media.capture(ep.log, 'images/0001_head.jpg', b'original jpeg', ep.b.t)
        workspace = folder / 'workspace' / 'images'
        workspace.mkdir(parents=True)
        (workspace / '0001_head.jpg').write_bytes(b'changed by agent')
        (workspace / 'other.jpg').write_bytes(b'unrelated')
        self.assertFalse((folder / media.ARCHIVE).exists())
        archive = self.finish(folder, ep)
        self.assertTrue(records.check_sealed(folder, archive))
        self.assertTrue(records.check_depth_archive(archive, 'raw'))
        self.assertEqual(review.inspect(archive)['debug'], True)
        self.assertFalse(workspace.exists())
        with ZipFile(folder / media.ARCHIVE) as z:
            self.assertEqual(set(z.namelist()), {'depth_0001_head.npy', '0001_head.jpg', 'index.json'})
            self.assertEqual(z.read('0001_head.jpg'), b'original jpeg')
            arr = np.load(io.BytesIO(z.read('depth_0001_head.npy')), allow_pickle=False)
            np.testing.assert_array_equal(arr, original)

    def test_debug_missing_camera_refuses_cleanup(self):
        folder, ep = self.episode(True)
        media.capture(ep.log, 'images/0001_head.jpg', b'first', ep.b.t)
        (folder / media._STAGE / '0001_head.jpg').write_bytes(b'second')
        with self.assertRaises(records.SealError):
            self.finish(folder, ep)
        self.assertTrue((folder / media._STAGE).exists())

    def test_divergence_keeps_last_good_motion(self):
        folder, ep = self.episode(False, unstable=True)
        archive = self.finish(folder, ep)
        info = review.inspect(archive)
        self.assertEqual(info['instability']['step'], 1)
        self.assertEqual(info['motion']['frames'], 1)

    def test_reject_corrupt_motion(self):
        folder, ep = self.episode(False)
        self.finish(folder, ep)
        with (folder / records.MOTION).open('ab') as f:
            f.write(b'torn')
        with self.assertRaises(records.RunModeError):
            review.inspect(folder)
