"""Sleeping rows can repeat; live rows and support measurements still change."""

import hashlib
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from robocare.physics import contacts


@pytest.mark.parametrize("cone", ["elliptic", "pyramidal"])
def test_sleep_batch_matches_contact_force_and_survives_partial_wake(cone):
    bodies = "".join(
        f'<body pos="{i * 0.2} 0 .049"><freejoint/><geom size=".05" condim="{(1, 3, 4, 6)[i % 4]}"/></body>'
        for i in range(80)
    )
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><option cone="{cone}"/><worldbody><geom type="plane" size="0 0 .1" condim="1"/>'
        f"{bodies}</worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon == 80
    data.contact.adhesion[:] = np.arange(80) * 0.01
    data.contact.efc_address[5] = -1
    expected = np.zeros((80, 6))
    for i in range(80):
        mujoco.mj_contactForce(model, data, i, expected[i])

    record = contacts.Contacts(model, data)
    live = contacts._live(model, data)
    trees = np.flatnonzero(np.arange(80) % 8 != 0)
    record._record(trees[::-1], live, data)
    selected = np.isin(live["tree"], trees).any(axis=1)
    np.testing.assert_array_equal(record._rows["force"], expected[selected])
    saved = record.capture_state()
    assert "_pose" not in saved
    record._drop([1, 2])
    data.qpos[::7] += 0.01
    assert record._moved() == trees[2:].tolist()
    record.restore_state(dict(saved, _pose={}))
    assert record._moved() == trees.tolist()
    np.testing.assert_array_equal(record._rows["force"], expected[selected])


class _Data:
    time = 1.0
    tree_awake = np.ones(1, bool)
    ncon = 0


class ContactSelectionTest(TestCase):
    def setUp(self):
        self.data = _Data()
        self.model = SimpleNamespace(njnt=0, nq=0, ntree=1, opt=SimpleNamespace(enableflags=0))
        self.record = contacts.Contacts(self.model, self.data)
        self.record._t, self.record._fp = self.data.time, (0,)
        self.pairs = np.zeros((2050, 2), dtype=np.int32)
        self.pairs[:5] = [(1, 2), (-1, 1), (2, 1), (1, 2), (1, 3)]
        self.pairs[-2:] = [(1, 2), (3, 1)]
        self.a, self.b = np.arange(4) == 1, np.arange(4) == 2

    def table(self, recorded=2048):
        cols = dict(body=self.pairs, dist=np.zeros(2050), active=np.ones(2050, bool))
        table = contacts.Table(self.model, self.data, cols, recorded, np.zeros((recorded, 6)))
        self.record._cache = None
        with patch.object(self.record, "_table", return_value=table):
            return self.record.table()

    def test_digest_prefix_follows_row_changes_and_restore(self):
        r = self.record
        r._rows = {k: np.array([[0, 0]]) for k in contacts._FIELDS}
        r._has[0] = True

        def reference():
            h = hashlib.sha256()
            for k in contacts._FIELDS:
                h.update(r._rows[k].tobytes())
            h.update(r._has.tobytes())
            return h.hexdigest()[:16]

        self.assertEqual(r.digest(), reference())
        original = r.capture_state()
        prefix = r._digest_prefix
        r._rows["force"][0, 0] = 1
        self.assertEqual(r.digest(), reference())
        self.assertIs(r._digest_prefix, prefix)
        r._drop_rows_of([0])
        self.assertEqual(r.digest(), reference())
        self.assertIsNot(r._digest_prefix, prefix)
        r.restore_state(original)
        self.assertEqual(r.digest(), reference())

    def test_order_and_same_buffer_edits(self):
        table = self.table()
        rows = table.rows_between(self.a, self.b)
        self.assertEqual(rows.tolist(), [0, 2, 3, 2048])
        rows[:] = 8
        self.pairs[-2:] = [(3, 1), (1, 2)]
        self.assertEqual(self.table().rows_between(self.a, self.b).tolist(), [0, 2, 3, 2049])
        self.pairs[0] = (1, 3)
        self.assertEqual(table.rows_between(self.a, self.b).tolist(), [2, 3, 2049])
        self.b[2:] = [False, True]
        self.assertEqual(table.rows_between(self.a, self.b).tolist(), [0, 4, 2048])
        self.assertEqual(self.table(0).rows_between(self.a, self.b).tolist(), [0, 4, 2048])

    def test_force_and_active_flag_are_fresh(self):
        table = self.table(len(self.pairs))
        table._rf[[0, 2, 3, 2048], 0] = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(table.normal_between(self.a, self.b), 10.0)
        table.active[0] = False
        table._rf[2, 0] = 11.0
        self.assertEqual(table.normal_between(self.a, self.b), 18.0)
        self.assertEqual(table.normal_between(self.a, self.b, active_only=False), 19.0)
        rows = table.rows_between(self.a, self.b)
        rows[:] = 0
        self.assertEqual(table.rows_between(self.a, self.b).tolist(), [0, 2, 3, 2048])


def test_waking_restored_island_does_not_modify_the_checkpoint():
    import copy

    from robocare.physics import speed

    model = mujoco.MjModel.from_xml_string("""
        <mujoco><option timestep=".001" integrator="discrete"><flag sleep="enable"/></option>
          <worldbody>
            <geom type="plane" size="1 1 .05"/>
            <body name="tray" pos="0 0 .05"><freejoint/><geom size=".05" mass=".1"/></body>
          </worldbody>
          <equality><weld body1="tray"/></equality>
        </mujoco>
    """)
    data = mujoco.MjData(model)
    for _ in range(500):
        speed.step(model, data)
        record = contacts.update(model, data)
    assert not data.ntree_awake
    saved = record.capture_state()
    expected = record.digest()

    branch = copy.copy(data)
    contacts.Contacts.of(model, branch).restore_state(saved)
    speed.wake_all(model, branch)
    for _ in range(2):
        speed.step(model, branch)
        contacts.update(model, branch)
    assert branch.ntree_awake

    record.restore_state(saved)
    assert record.digest() == expected


@pytest.mark.parametrize("sleep", ["enable", "disable"])
def test_same_time_forward_refreshes_solver_rows_and_normals(sleep):
    m = mujoco.MjModel.from_xml_string(f"""<mujoco>
        <option timestep=".001" integrator="discrete" cone="elliptic"><flag sleep="{sleep}"/></option>
        <worldbody><geom type="plane" size="1 1 .1"/>
            <body name="ball" pos="0 0 .1005"><freejoint/><geom size=".1" mass="1" margin=".001" gap=".002"/></body>
        </worldbody>
        <equality><weld body1="ball" active="false"/></equality>
    </mujoco>""")
    d = mujoco.MjData(m)
    for weld, margin, expected in [(False, 0.001, 0), (True, 0.001, 6), (True, 0, -1), (False, 0.001, 0)]:
        d.eq_active[0] = weld
        m.geom_margin[1] = margin
        mujoco.mj_forward(m, d)
        t = contacts.table(m, d)
        assert d.time == 0 and d.ncon == 1
        assert t.efc[0] == d.contact.efc_address[0] == expected
        assert t.active[0] == (expected >= 0)
        np.testing.assert_array_equal(t.frame, d.contact.frame)
    d.contact.frame[0, 0] += 0.01
    np.testing.assert_array_equal(contacts.table(m, d).frame, d.contact.frame)
