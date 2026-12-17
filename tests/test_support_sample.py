"""A grip and row lookup belong to one measurement, not a timestamp or a contact count."""
from types import SimpleNamespace as Record
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from benchmark.s01.services import care


class SupportSampleTest(TestCase):
    def setUp(self):
        names = ['world', 'tray', 'cup', 'handle', 'desk']
        m = Record(body=lambda name: Record(id=names.index(name)), body_rootid=np.array([0, 1, 2, 2, 4]),
                   geom_bodyid=np.arange(5), body_subtreemass=np.ones(5))
        self.grip = Mock(return_value=[])
        self.b = Record(model=m, data=Record(time=1., cvel=np.zeros((5, 6))),
                        robot=Record(held_objects=self.grip), objects={'mug': {'geoms': [3]}})
        # Both orders, a descendant, internal contact, an inactive row and a different support.
        self.f = np.array([4., 3., 99., 99., 1.])
        self.tab = Record(body=np.array([[1, 2], [3, 1], [2, 3], [1, 2], [4, 3]]),
                          active=np.array([True, True, True, False, True]),
                          frame=np.array([[0., 0., z, 1., 0., 0., 0., z, 0.] for z in (1, -1, 1, 1, 1)]),
                          normal=lambda k: self.f[k], force=lambda k: np.array([self.f[k], 0., 0.]))
        self.table = self.enterContext(patch.object(care.contacts, 'table', return_value=self.tab))

    def test_one_grip_and_lookup_for_multiple_supports(self):
        b = self.b
        sample = care.SupportSample(b)
        self.assertTrue(care.resting(b, 'cup', 'tray', sample=sample))
        self.assertFalse(care.resting(b, 'cup', 'desk', sample=sample))
        self.assertEqual(care.load(b, 'cup', 'tray', sample=sample), 7.)
        self.assertEqual(care.load(b, 'cup', ['tray', 'desk'], normal=True, sample=sample), 8.)
        self.table.assert_called_once_with(b.model, b.data)
        self.grip.assert_called_once_with()

    def test_same_time_and_row_count_do_not_reuse_results(self):
        def supported():
            return care.resting(self.b, 'cup', 'tray', sample=care.SupportSample(self.b))

        self.assertTrue(supported())
        self.f[1] = 0.
        self.assertFalse(supported())
        self.f[1] = 3.
        self.grip.return_value = ['mug']
        self.assertFalse(supported())
        self.grip.return_value = []
        self.assertTrue(supported())
        self.tab.body[1] = [4, 1]
        self.assertFalse(supported())
        self.assertEqual(care.load(self.b, 'cup', 'tray'), 4.)
