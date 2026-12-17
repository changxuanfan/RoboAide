"""An object can be resting without the robot having made a clean release."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from benchmark.services import equipment


class EquipmentRelease(TestCase):
    def setUp(self):
        names = ('world', 'robot/base', 'robot/finger', 'runner_foyer_rug',
                 'rug_living_rug', 'world__cell_floor', 'cup', 'robot/link_left_wheel')
        self.lookup = []

        def body(i):
            self.lookup.append(int(i))
            return SimpleNamespace(name=names[i])

        self.b = SimpleNamespace(model=SimpleNamespace(body=body), data=object(), robot_bodies={1, 2, 7},
                                 robot_state=lambda: {'holding': []})

    def check(self, pairs, expected, *, living=False):
        for padding in (0, 256):
            with self.subTest(padding=padding, pairs=pairs, living=living):
                rows = [(3, 5, True)] * padding + pairs
                table = SimpleNamespace(body=np.array([r[:2] for r in rows], dtype=int).reshape(-1, 2),
                                        active=np.array([r[2] for r in rows], dtype=bool),
                                        live=np.full(len(rows), -1), dist=np.full(len(rows), .001))
                table.body.flags.writeable = table.active.flags.writeable = False
                self.lookup.clear()
                with patch.object(equipment.contacts, 'table', return_value=table):
                    self.assertIs(equipment.released(self.b, living=living), expected)

    def test_active_retained_rows_and_order(self):
        self.check([], True)
        self.check([(1, 2, True), (3, 5, True), (1, 0, True), (6, 2, False)], True)
        self.check([(3, 2, True), (1, 5, True), (6, 2, True), (2, 4, True)], False)
        self.assertEqual(self.lookup, [3, 5, 6])
        self.check([(2, 6, True)], False)
        self.check([(1, -1, True)], False)
        self.b.robot_bodies.clear()
        self.check([(2, 6, True)], True)

    def test_living_rug_requires_a_base_or_wheel(self):
        self.check([(1, 4, True)], False)
        self.check([(1, 4, True), (4, 7, True)], True, living=True)
        self.check([(4, 7, True), (2, 4, True)], False, living=True)

    def test_either_hand_still_holding(self):
        self.b.robot_state = lambda: {'holding': ['cup']}
        with patch.object(equipment.contacts, 'table', side_effect=AssertionError('unnecessary table read')):
            self.assertIs(equipment.released(self.b), False)
