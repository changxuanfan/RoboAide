"""Only membership is reusable. The current table still supplies each force."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from robocare.behaviors.core import World
from robocare.physics import contacts


class ForceMembership(TestCase):
    def setUp(self):
        self.w = object.__new__(World)
        self.w.model = self.w.data = None
        self.masks = np.eye(4, dtype=bool)
        self.w._cports = [(self.masks[0], self.masks[1]), (self.masks[1], self.masks[2])]

    def test_force_changes_even_with_identical_pairs(self):
        a = np.array([[0, 1], [1, 2], [1, 0]])
        for values in ([3.0, 5.0, 7.0], [2.0, 4.0, 6.0]):
            table = SimpleNamespace(n=len(a), body=a.copy(), normal=values.__getitem__)
            with patch.object(contacts, "table", return_value=table):
                self.assertEqual(self.w._contact(0), values[0] + values[2])
                self.assertEqual(self.w._contact(1), values[1])

    def test_reused_buffer_and_port_growth(self):
        rows = np.array([[0, 1], [2, 1], [-1, 0], [1, 0]])
        table = SimpleNamespace(body=rows)
        first = self.w._port_rows(table)
        self.assertEqual(first[0].tolist(), [0, 3])
        self.assertIs(self.w._port_rows(table), first)
        rows[:] = [[3, 0], [1, 2], [1, 0], [-1, 1]]
        self.assertEqual(self.w._port_rows(table)[0].tolist(), [2])
        self.w._cports.append((self.masks[0], self.masks[3]))
        self.assertEqual(self.w._port_rows(table)[2].tolist(), [0])
        table.body = rows[:0]
        self.assertTrue(all(not len(r) for r in self.w._port_rows(table)))
