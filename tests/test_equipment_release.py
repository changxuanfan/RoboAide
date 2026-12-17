"""An object can be resting without the robot having made a clean release."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from benchmark.s03.services.device_clear import clear_g1
from benchmark.services import equipment
from benchmark.services.drill import LineDrill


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

    def test_ordered_crossings_and_optional_support(self):
        pairs = [(1, 2), (6, 0), (1, 0), (6, 2), (6, 2), (0, 6), (3, 5)]
        for padding in (0, 121, 122, 250):
            table = SimpleNamespace(body=np.array(pairs + [(0, 0)] * padding),
                                    active=np.ones(len(pairs) + padding, dtype=bool))
            table.active[4] = False
            table.body.flags.writeable = table.active.flags.writeable = False
            with self.subTest(active=len(pairs) + padding - 1):
                self.assertEqual(list(equipment.robot_contact_rows(table, self.b.robot_bodies)),
                                 [(2, 1, 0), (3, 6, 2)])
                self.assertEqual(list(equipment.robot_contact_rows(table, self.b.robot_bodies, include_body=6)),
                                 [(1, 6, 0), (2, 1, 0), (3, 6, 2), (5, 0, 6)])

    def test_bedside_and_ankle_rules_are_distinct(self):
        names = ('world', 'robot/left_ankle_roll_link', 'robot/finger', 'runner_foyer_rug', 'keypad_phone_case')
        self.b.model.body = lambda i: SimpleNamespace(name=names[i])
        self.b.robot_bodies = {1, 2}
        drill = object.__new__(LineDrill)
        drill.bedside = True
        for n in (2, 256):
            t = SimpleNamespace(body=np.zeros((n, 2), dtype=int), active=np.ones(n, dtype=bool))
            with self.subTest(n=n), patch.object(equipment.contacts, 'table', return_value=t):
                t.body[-1] = (3, 1)
                self.assertTrue(clear_g1(self.b))
                t.body[-1] = (2, 3)
                self.assertFalse(clear_g1(self.b))
                self.assertFalse(drill.protected_contact(self.b))
                t.body[0] = (4, 2)
                self.assertTrue(drill.protected_contact(self.b))

    def test_either_hand_still_holding(self):
        self.b.robot_state = lambda: {'holding': ['cup']}
        with patch.object(equipment.contacts, 'table', side_effect=AssertionError('unnecessary table read')):
            self.assertIs(equipment.released(self.b), False)
