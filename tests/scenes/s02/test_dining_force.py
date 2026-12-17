"""Row-selection regressions. No robot, resident or task is started here."""
from types import SimpleNamespace as Record
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from benchmark.s02.adapter import KitchenBackend
from benchmark.s02.services._d02_access import Access
from roboaide.physics import contacts


class DiningForce(TestCase):
    def setUp(self):
        # One geom per body: 1 cap, 2 and 3 pad links, 4 finger, 5 protected bowl.
        b = self.b = KitchenBackend.__new__(KitchenBackend)
        b.model = Record(geom_bodyid=np.arange(6), opt=Record(timestep=.001))
        b.data = Record(time=.001)
        b.sim = Record(behaviors={'jar': Record(s=dict(engaged=True, release_count=1, attach_count=1))})
        b._cap = np.arange(6) == 4
        b._cap_part = {4: 'finger2-3.R'}
        b._rob = np.isin(np.arange(6), [2, 3])
        b._force_hist, b._force_since = [], {}
        s = b.service = Access.__new__(Access)
        s.state, s.twins, s.implements = {'free_caps': {'jar': [1, 0., 1]}}, {1: 'jar'}, {}
        s.pad_hand, s.no_touch = {2: 'left', 3: 'left'}, np.arange(6) >= 4

    def scan(self, edges, recorded=-1):
        rows = np.array(edges)
        n = len(rows)
        live = np.arange(n)
        if recorded >= 0:
            live[recorded] = -1
        table = Record(body=rows, geom=rows, n=n, live=live, active=np.ones(n, bool), dist=np.zeros(n),
                       force=lambda i: [i + 1.])
        with patch.object(contacts, 'table', return_value=table):
            self.b._scan_contacts()
            self.assertIn('free_caps', self.b.service.state)  # Only the service sample consumes this edge.
            return self.b.service.carried_contact(self.b)

    def check_force(self, expected):
        self.assertEqual(self.b._force_hist, [] if not expected else [(.001, 'finger2-3.R', expected)])

    def test_attachment_and_direct_on_same_part(self):
        self.assertTrue(self.scan([[2, 1], [1, 3], [1, 4], [4, 2]]))
        self.check_force(7.)

    def test_already_reported_geom(self):
        self.b._rob[1] = True
        self.assertTrue(self.scan([[2, 1], [1, 3], [4, 1]]))
        self.check_force(3.)

    def test_ordinary_implement(self):
        self.b.service.twins = {}
        self.b.service.implements = {1: 'spoon'}
        self.assertTrue(self.scan([[2, 1], [1, 3], [4, 1], [1, 4]]))
        self.check_force(7.)

    def test_spare_bowl_is_not_the_diner(self):
        self.assertTrue(self.scan([[2, 1], [1, 3], [1, 5]]))
        self.check_force(0.)

    def test_split_hands(self):
        self.b.service.pad_hand[3] = 'right'
        self.assertFalse(self.scan([[2, 1], [1, 3], [1, 4]]))
        self.check_force(0.)

    def test_attachment_is_not_inferred_from_a_sleeping_row(self):
        self.assertFalse(self.scan([[2, 1], [1, 3], [1, 4]], recorded=2))
        self.check_force(0.)
