"""D04-13 contact-table cases; measured force and joint inputs here are stipulated."""
from types import SimpleNamespace as Record
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from benchmark.s04.services import d04_13 as lid


class LidRelease(TestCase):
    def setUp(self):
        names = ['world', 'bath_mat_mat', 'robot/wheel_rear_left_link_r0',
                 'robot/wheel_rear_right_link_r5', 'robot/gripper', 'toilet_lid', 'basket', 'robot/base']
        motors = [f'robot/wheel_{e}_{s}_joint_velocity' for e in ('front', 'rear') for s in ('left', 'right')]
        m = Record(body=lambda i: Record(id=names.index(i) if isinstance(i, str) else i,
                                        name=i if isinstance(i, str) else names[i]),
                   geom=lambda i: Record(name='floor'), body_mass=np.array([0, .55, 24, 24, 0, 1, 1, 47]),
                   actuator=lambda key: Record(id=motors.index(key)), geom_friction=np.full((8, 3), .5),
                   opt=Record(gravity=[0, 0, -9.81]))
        d = Record(ctrl=np.zeros(4), xmat=np.tile(np.eye(3).ravel(), (8, 1)), xpos=np.zeros((8, 3)), cvel=np.zeros((8, 6)),
                   xquat=np.tile([1., 0., 0., 0.], (8, 1)), joint=lambda name: Record(qvel=[0.]))
        self.cargo = []
        self.b = Record(model=m, data=d, robot_bodies={2, 3, 4, 7}, t=0., robot_state=lambda: {'holding': self.cargo})
        self.f = np.array([[465., 0, 0], [230., 0, 0], [230., 0, 0], [1., 0, 0]])
        self.t = Record(geom=np.array([[0, 1], [1, 2], [3, 1], [1, 6]]), dist=np.zeros(4),
                        frame=np.array([[0., 0., z, 1., 0., 0., 0., z, 0.] for z in (1, 1, -1, 1)]),
                        force=lambda k: self.f[k], active=np.array([True, True, True, False]),
                        pos=np.array([[0., 0., z] for z in (0, .012, .012, .012)]))
        self.t.body = self.t.geom.copy()
        self.enterContext(patch.object(lid.contacts, 'table', return_value=self.t))
        self.enterContext(patch.object(lid, 'joint', side_effect=lambda _, name: 1.7 if name == 'toilet_lid' else 0.))
        self.enterContext(patch.object(lid, 'device', return_value={'latched': False, 'flush_count': 0}))
        self.watch = lid.Lid(self.b, {})

    def complete(self, t):
        self.b.t = t
        self.watch.sample(self.b)
        return self.watch.readings['complete']

    def test_support_is_not_a_prop(self):
        self.assertFalse(self.complete(0.))
        self.assertFalse(self.complete(.499))
        self.assertTrue(self.complete(.5))
        self.cargo.append('mat')
        self.assertFalse(self.complete(.501))
        self.cargo.clear()
        self.assertFalse(self.complete(.502))
        self.assertTrue(self.complete(1.002))

    def test_mat_and_lid_witnesses_in_a_large_table(self):
        # Keep the floor reaction and both wheel loads at their original row IDs.
        n = 160
        for key in ('body', 'geom', 'frame', 'pos', 'dist'):
            values = getattr(self.t, key)
            padding = np.zeros((n, *values.shape[1:]), dtype=values.dtype)
            setattr(self.t, key, np.concatenate((padding, values)))
        self.t.active = np.concatenate((np.ones(n, dtype=bool), self.t.active))
        calls = []

        def force(k):
            calls.append(k)
            return self.f[k - n]

        self.t.force = force
        self.assertFalse(self.complete(0.))
        self.assertTrue(self.complete(.5))
        self.assertEqual(calls, [n, n + 1, n + 2] * 2)
        self.t.body[-1] = (6, 5)  # A basket props the lid, without touching the robot.
        self.t.active[-1] = True
        self.assertFalse(self.complete(.501))

    def test_not_just_any_mat_contact(self):
        self.assertFalse(self.complete(0.))
        for pair in ((4, 1), (1, 6), (5, 6), (5, 4), (2, 6)):
            with self.subTest(pair=pair):
                self.t.body[3] = pair
                self.t.active[3] = True
                self.assertFalse(self.watch.check(self.b))

    def test_pinching_and_drag(self):
        self.assertTrue(self.watch.check(self.b))
        self.f[1:3, 1] = 10.  # Opposed shear below 7% per wheel, but beyond the unladen mat budget.
        self.assertFalse(self.watch.check(self.b))
        self.f[1:3, 1] = 0.
        self.t.dist[1] = -.004
        self.assertFalse(self.watch.check(self.b))
        self.t.dist[1] = 0.
        self.f[0, 0] = 0.
        self.assertFalse(self.watch.check(self.b))
        self.f[:3, 0] = [1505., 750., 750.]
        self.assertFalse(self.watch.check(self.b))

    def test_stationary_over_whole_dwell(self):
        self.assertFalse(self.complete(0.))
        self.b.data.xpos[1, 0] += .004
        self.assertFalse(self.complete(.5))
        self.assertFalse(self.complete(.501))
        self.b.data.cvel[1, 3] = .10
        self.assertFalse(self.complete(1.001))

    def test_separate_dwell_windows(self):
        self.t.active[1:3] = False
        self.assertFalse(self.complete(0.))
        self.assertFalse(self.complete(.499))
        self.t.active[1:3] = True
        self.assertFalse(self.complete(.500))  # First frame on the mat.
        self.assertFalse(self.complete(.999))
        self.assertTrue(self.complete(1.))
        self.t.active[1:3] = False
        self.assertFalse(self.complete(1.001))
        self.assertTrue(self.complete(1.501))

    def test_rolling_or_powered_does_not_qualify(self):
        self.assertFalse(self.complete(0.))
        self.b.data.cvel[7, 3] = .2
        self.assertFalse(self.complete(.5))
        self.b.data.cvel[7, 3] = 0.
        self.assertFalse(self.complete(.501))
        self.b.data.ctrl[2] = .01
        self.assertFalse(self.complete(1.001))
        self.t.active[1:3] = False  # Ordinary floor contact does not need the parking checks.
        self.assertFalse(self.complete(1.002))
        self.assertTrue(self.complete(1.502))

    def test_base_creep_and_motion_across_restore(self):
        import json

        self.assertFalse(self.complete(0.))
        self.watch.restore(json.loads(json.dumps(self.watch.state)))
        self.b.data.xpos[7, 0] += .004
        self.assertFalse(self.complete(.5))
        self.assertFalse(self.complete(.501))
        self.b.data.xquat[7] = [np.cos(.01), 0., 0., np.sin(.01)]
        self.assertFalse(self.complete(1.001))
