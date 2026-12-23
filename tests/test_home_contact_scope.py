"""HOME may reuse a contact check between readers, never across a writer or room."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import mujoco

from benchmark.home import bindings as behaviors
from roboaide.physics import contacts


class HomeContactScope(TestCase):
    def setUp(self):
        m = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
            <geom type="plane" size="1 1 .1"/>
            <body pos="0 0 .09"><freejoint/><geom type="sphere" size=".1"/></body>
        </worldbody></mujoco>''')
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.m, self.d = m, d
        self.record = contacts.Contacts.of(m, d)

    def world(self, steps):
        order = [(SimpleNamespace(step=step), 1, [('n', self.read)], writers, {}) for step, writers in steps]
        return SimpleNamespace(model=self.m, data=self.d, k=0, dt=.001, _wake=False, _idirty=False,
                               _order=order, _home_gates=[(None, {}) for _ in order], _fsteps=[])

    def read(self):
        return contacts.table(self.m, self.d).n

    def clear(self):
        self.assertFalse(self.record._scope or self.record._held)

    def test_writer_changes_contacts_in_same_tick(self):
        seen = []

        def move(z):
            self.clear()
            self.d.qpos[2] = z
            mujoco.mj_forward(self.m, self.d)

        def keep(inp, dt):
            seen.append(inp['n'])

        w = self.world([(keep, {}), (lambda inp, dt: {'z': 1.}, {'z': move}), (keep, {})])
        w._fsteps.append(SimpleNamespace(every=1, step=lambda t, dt: self.clear()))
        with patch.object(self.record, 'CHECK_HELD', True), patch.object(
                self.record, '_check_held', wraps=self.record._check_held) as checked:
            behaviors.step({'a': w, 'b': self.world([(keep, {})])})
            self.assertEqual(checked.call_count, 1)
        self.assertEqual(seen, [1, 0, 0])
        self.clear()

    def test_failed_step_releases_scope(self):
        def fail(inp, dt):
            raise ValueError('no output')

        with self.assertRaisesRegex(ValueError, 'no output'):
            behaviors.step({'a': self.world([(fail, {})])})
        self.clear()
