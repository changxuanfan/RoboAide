"""One read per support observation, never one per clock tick or service stack."""
from types import SimpleNamespace as Record
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from benchmark.home.stationary import Stationary
from benchmark.services import measure
from roboaide.physics import contacts


class _Data(Record):
    """Table holds only a weak reference to the data."""


class SupportLoads(TestCase):
    def setUp(self):
        names = ('world', 'p_root', 'wheelchair_cushion', 'wheelchair_plate_r', 'wheelchair_plate_l', 'unrelated')
        model = Record(nbody=len(names), body_rootid=np.arange(len(names)),
                       body=lambda i: Record(id=names.index(i)) if isinstance(i, str) else Record(name=names[i]))
        wheelchair = Record(p={'brake_on_deg': 30.}, s={'brake_l': True, 'brake_r': True})
        frame = Record(xpos=np.zeros(3), xmat=np.eye(3).ravel())
        data = _Data(body=lambda name: frame, joint=lambda name: Record(qpos=[1.]), time=1.)
        self.b = Record(model=model, data=data, sim=Record(behaviors={'wheelchair': wheelchair}))
        self.person, *self.pads = [model.body_rootid == i for i in (1, 2, 3, 4)]
        # First two contacts retained; next three live. Ignore missing flex sides and inactive rows.
        body = np.array([[2, 1], [1, 3], [4, 1], [1, 2], [2, 1], [-1, 1], [1, 5]])
        self.force = np.array([[241., 0., 0.], [2., -3., 0.], [1., 0., 0.], [1., 0., 0.],
                               [99., 0., 0.], [99., 0., 0.], [99., 0., 0.]])
        axes = np.tile([0., 0., 1., 1., 0., 0., 0., 1., 0.], (len(body), 1))
        axes[1] = [1., 0., 0., 0., 0., 1., 0., -1., 0.]  # friction alone supports the right foot
        self.calls = []

        def read(i):
            self.calls.append(int(i))
            return self.force[i]

        cols = dict(body=body, active=np.arange(len(body)) != 4, dist=np.full(len(body), .001),
                    live=np.array([-1, -1, 0, 1, 2, 3, 4]), frame=axes)
        self.table = contacts.Table(model, data, cols, 2, self.force[:2])
        self.table.force = read
        self.lookup = self.enterContext(patch.object(contacts, 'table', return_value=self.table))

    def test_signed_rows_and_overlapping_supports(self):
        pads = [*self.pads, self.pads[0] | self.pads[1]]
        self.assertEqual(measure.support_loads(self.b, self.person, pads), [240., 3., 1., 243.])
        self.lookup.assert_called_once_with(self.b.model, self.b.data)
        self.assertEqual(self.calls, [0, 3, 1, 2, 0, 1, 3])
        self.table.active[:] = False
        self.assertEqual(measure.support_loads(self.b, self.person, pads), [0.] * 4)

    def test_bad_masks(self):
        for bad in (self.person, self.person[:-1], self.person.astype(int)):
            with self.subTest(mask=bad), self.assertRaises(ValueError):
                measure.support_loads(self.b, self.person, [*self.pads, bad])
        self.lookup.assert_not_called()

    def test_inner_and_outer_checks_are_independent(self):
        self.force[0, 0] = 242.

        def inner_sample(b):
            self.assertEqual(measure.support_loads(b, self.person, self.pads), [241., 3., 1.])
            self.force[0, 0] = 241.  # same time and row count, but now exactly 240 N at the cushion

        inner = Record(sample=inner_sample, readings={'unsafe': False, 'complete': True})
        guard = Stationary(self.b, inner)
        self.assertIsNone(guard.violation)
        self.lookup.reset_mock()
        guard.sample(self.b)
        self.assertEqual(self.lookup.call_count, 2)
        self.assertEqual(guard.violation, 'support')
        self.assertEqual(guard.readings, {'unsafe': True, 'complete': False})
