"""An item still held by two pads must not receive support credit."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from benchmark.s01.services import care
from roboaide.robots.tool_layer import LineupLayer


class SupportGrip(TestCase):
    def setUp(self):
        self.robot = r = object.__new__(LineupLayer)
        r._g2o = {3: 'cup', 4: 'cup', 5: 'tray'}
        r._pads = {'left': {0, 1}, 'right': {2}}
        r._st_cache = (0., {})
        r.rob = SimpleNamespace(base_body=0)
        r.robot_bodies = set()
        r.d = SimpleNamespace(time=0., xpos=np.zeros((6, 3)), cvel=np.zeros((6, 6)))
        r.m = SimpleNamespace(geom_bodyid=np.array([1, 2, 3, 4, 5, 0]),
                              body_rootid=np.array([0, 1, 2, 3, 4, 4]),
                              body=lambda name: SimpleNamespace(id=4),
                              body_subtreemass=np.ones(6))
        self.b = SimpleNamespace(robot=r, model=r.m, data=r.d, objects={'cup': {'geoms': [4]}})

    def test_per_hand_and_fresh_release(self):
        for pairs, expected in (([[0, 3], [3, 0]], []), ([[0, 3], [4, 2]], []),
                                ([[0, 3], [4, 1]], ['cup']), ([], [])):
            self.robot.d.time += .001
            self.robot._st_cache = (self.robot.d.time, {})
            table = SimpleNamespace(geom=np.array(pairs, dtype=int).reshape(-1, 2))
            with patch.object(care.contacts, 'table', return_value=table):
                self.assertEqual(self.robot.held_objects(), expected)
                self.assertEqual(self.robot.state()['holding'], expected)
                with patch.object(self.robot, 'state', side_effect=AssertionError('full state read')):
                    with patch.object(care, 'load', return_value=9.81):
                        self.assertEqual(care.resting(self.b, 'cup_body', 'desk'), not expected)

    def test_state_only_robot_and_no_robot(self):
        with patch.object(care, 'load', return_value=9.81):
            self.b.robot = SimpleNamespace(state=lambda: {'holding': ['cup']})
            self.assertFalse(care.resting(self.b, 'cup_body', 'desk'))
            self.b.robot = None
            self.assertTrue(care.resting(self.b, 'cup_body', 'desk'))

    def test_insufficient_load_and_motion(self):
        self.robot._pad_touch = lambda: {}
        with patch.object(care, 'load', return_value=5.88):
            self.assertFalse(care.resting(self.b, 'cup_body', 'desk'))
        with patch.object(care, 'load', return_value=9.81):
            self.b.data.cvel[4, 4] = .05
            self.assertFalse(care.resting(self.b, 'cup_body', 'desk'))
