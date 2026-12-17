"""Exercise attribution on a tiny model, including contacts shorter than a settlement interval."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from roboaide.harness.attribution import Attribution, P, R
from roboaide.physics import contacts


def ledger(n=3):
    # The robot is the last body/geom so a missing (-1) endpoint must not alias it.
    parts = ''.join(f'<body pos="{i} 0 0"><freejoint/><geom size=".1"/></body>' for i in range(n))
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><worldbody>{parts}<body pos="-1 0 0"><geom size=".1"/></body></worldbody></mujoco>')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    objects = {str(i): dict(body=i + 1, bodies=[i + 1], qadr=7 * i, dadr=6 * i) for i in range(n)}
    b = SimpleNamespace(model=model, data=data, objects=objects, human=[], robot_bodies=[n + 1],
                        sim=SimpleNamespace(observables=dict), robot=SimpleNamespace(state=dict))
    a = Attribution(b)
    a.start(0.)
    return a


class AttributionTest(unittest.TestCase):
    def test_direct_chain_and_inertia(self):
        a = ledger()
        # Three passive movers prime the hot set. No robot or inertia seed yet.
        data = a.b.data
        data.xpos[1:4, 0] += .01
        a.tick(.01)
        self.assertEqual(a.moved_now, {0: P, 1: P, 2: P})
        table = SimpleNamespace(n=4, geom=np.array([[3, -1], [0, 1], [0, 1], [-1, 2]]),
                                body=np.array([[4, 1], [1, 2], [1, 2], [-1, 3]]))
        with patch.object(contacts, 'table', side_effect=[table, SimpleNamespace(n=0)]) as read:
            a.contacts()
            table.body[:] = -1  # the next step can overwrite table buffers
            a.contacts()
            self.assertEqual(read.call_count, 2)
        np.testing.assert_array_equal(a.s['edges'][0], [[0, 1], [0, 1]])
        np.testing.assert_array_equal(a.s['dirR'], [True, False, False])
        a.restore(a.capture())
        data.xpos[1:4, 0] += .02
        a.tick(.02)
        self.assertEqual(a.moved_now, {0: R, 1: R, 2: P})
        self.assertAlmostEqual(a.shares('object', '0')['robot'], 2 / 3)
        self.assertEqual(a.shares('object', '2')['robot'], 0.)
        # The touch has expired, but object 1 still has inertia and can pass it on.
        a.s['edges'] = [np.array([[1, 2]])]
        data.xpos[2:4, 0] += .01
        a.tick(.3)
        self.assertEqual(a.moved_now, {1: R, 2: R})
        data.xpos[1:4, 0] += .01
        a.tick(.9)
        self.assertEqual(a.moved_now, {0: P, 1: P, 2: P})

    def test_cold_contact_and_empty_scene(self):
        for n in (0, 3):
            a = ledger(n)
            table = SimpleNamespace(n=1, geom=np.array([[0 if n else -1, n]]), body=np.array([[1 if n else -1, n + 1]]))
            with patch.object(contacts, 'table', return_value=table) as read:
                a.contacts()
                read.assert_called_once_with(a.b.model, a.b.data)
            self.assertEqual(a.s['dirR'].tolist(), [i == 0 for i in range(n)])
            self.assertEqual(a.s['edges'], [])

    def test_same_time_forward_is_observed(self):
        a = ledger(1)
        m, d = a.b.model, a.b.data
        a.contacts()
        self.assertFalse(a.s['dirR'].any())
        # Force a new contact at the same simulation time, then remove it before settlement.
        d.qpos[0] = -.85
        mujoco.mj_forward(m, d)
        a.contacts()
        d.qpos[0] = 0.
        mujoco.mj_forward(m, d)
        a.contacts()
        self.assertTrue(a.s['dirR'][0])
        self.assertEqual(d.time, 0.)
        a.tick(.01)
        self.assertFalse(a.moved_now)
        d.qpos[0] = .05
        mujoco.mj_forward(m, d)
        a.tick(.02)
        self.assertEqual(a.moved_now, {0: R})

    def test_phase_snapshots(self):
        a = ledger()
        d = a.b.data
        ctrl = np.zeros(1)
        a.act_scene, a.act_beh = np.array([True]), {0: 'switch'}
        with patch.object(a.b, 'data', SimpleNamespace(ctrl=ctrl)):
            a.begin_phase('beh')  # No position or velocity baseline needed here.
            ctrl[0] = 1.
            a.end_phase()
        self.assertEqual(a.s['act_writer'], {0: [None, 'switch']})
        with patch.object(a.b, 'data', SimpleNamespace(qpos=d.qpos, qvel=d.qvel, ctrl=ctrl)):
            a.restore(a.capture())
            d.qpos[14] += .1  # Before the robot phase, not the robot's write.
            a.begin_phase('robot')
            d.qpos[0] += .1
            d.qvel[6] += .1
            ctrl[0] = 2.
            a.end_phase()
        self.assertEqual(a.s['act_writer'], {0: [R, None]})
        self.assertEqual(a.s['dirR'].tolist(), [True, True, False])

    def test_driven_joint_seeds_structural_chain(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
            <body><joint name="outer"/><geom size=".1"/>
              <body pos="0 0 1"><joint name="inner"/><geom size=".1"/></body>
            </body></worldbody><actuator><motor joint="outer"/></actuator></mujoco>''')
        data = mujoco.MjData(model)
        a = Attribution(SimpleNamespace(model=model, data=data, objects={}, human=[], robot_bodies=[],
                                        sim=SimpleNamespace(observables=dict), robot=SimpleNamespace(state=dict)))
        a.start(0.)
        a.begin_phase('robot')
        data.ctrl[0] = .1
        a.end_phase()
        data.qpos[:] = .05
        a.tick(.01)
        self.assertEqual(a.moved_now, {0: R, 1: R})
