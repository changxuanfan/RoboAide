"""Repeated camera requests reuse pixels only with matching inputs."""
import tempfile
from pathlib import Path
from unittest import TestCase

from roboaide.render import repeat_view


class RepeatView(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.frame = self.root / 'pose.npz'
        self.frame.write_bytes(b'pose')
        self.settings = dict(file_format='JPEG', exposure=.0)
        self.row = dict(frame=str(self.frame), res=[640, 480], samples=6, settings=self.settings,
                        state={'visible:screen': True}, views=[dict(camera={'pos': [0, 1, 2]}, out='a.jpg')])

    def key(self):
        return repeat_view.signature(self.row, self.settings)

    def test_distinct_paths_and_overwritten_output(self):
        first, other = self.root / 'first.jpg', self.root / 'other.jpg'
        first.write_bytes(b'original')
        record = repeat_view.remember(self.key(), first, {})
        first.write_bytes(b'changed outside the renderer')
        self.row['views'][0]['out'] = str(other)
        self.assertTrue(repeat_view.repeat(record, self.key(), other))
        self.assertEqual(other.read_bytes(), b'original')

    def test_pose_light_lens_and_exposure(self):
        key = self.key()
        self.frame.write_bytes(b'poses')
        self.assertNotEqual(self.key(), key)
        self.frame.write_bytes(b'pose')
        for mapping, name, value in ((self.row['views'][0]['camera'], 'pos', [0, 1, 3]),
                                     (self.settings, 'exposure', .5),
                                     (self.row, 'res', [320, 240]),
                                     (self.row['state'], 'visible:screen', False)):
            old = mapping[name]
            mapping[name] = value
            self.assertNotEqual(self.key(), key)
            mapping[name] = old
            self.assertEqual(self.key(), key)

    def test_uncacheable(self):
        for key in ('unresolved', 'headfx_fallback'):
            self.assertIsNone(repeat_view.remember(self.key(), 'unused', {key: ['light']}))
        for key, value in (('file_format', 'PNG'), ('grain', .1), ('motion_blur', .1)):
            self.assertIsNone(repeat_view.signature(self.row, dict(self.settings, **{key: value})))
        self.row['views'] *= 2
        self.assertIsNone(self.key())

    def test_interleaved_eyes_use_their_own_pixels_and_expire_together(self):
        out = self.root / 'camera.jpg'
        old = None
        keys = []
        for i in range(3):
            self.row['views'][0]['camera']['pos'][0] = i
            keys.append(self.key())
            out.write_bytes(bytes([i]))
            old = repeat_view.remember(keys[-1], out, {}, old)
        for i, key in enumerate(keys):
            self.assertTrue(repeat_view.repeat(old, key, out))
            self.assertEqual(out.read_bytes(), bytes([i]))
        self.row['state']['visible:screen'] = False
        old = repeat_view.remember(self.key(), out, {}, old)
        for key in keys:
            self.assertFalse(repeat_view.repeat(old, key, out))

    def test_stills_share_one_bounded_budget(self):
        out = self.root / 'camera.jpg'
        first = self.key()
        out.write_bytes(b'a' * (repeat_view._LIMIT // 2 + 1))
        old = repeat_view.remember(first, out, {})
        self.settings['exposure'] = -.5
        current = self.key()
        old = repeat_view.remember(current, out, {}, old)
        self.assertFalse(repeat_view.repeat(old, first, out))
        self.assertTrue(repeat_view.repeat(old, current, out))
