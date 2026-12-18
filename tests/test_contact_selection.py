"""Sleeping rows can repeat; live rows and support measurements still change."""
import hashlib
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from roboaide.physics import contacts


class _Data:
    time = 1.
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
        with patch.object(self.record, '_table', return_value=table):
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
        r._rows['force'][0, 0] = 1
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
        table._rf[[0, 2, 3, 2048], 0] = [1., 2., 3., 4.]
        self.assertEqual(table.normal_between(self.a, self.b), 10.)
        table.active[0] = False
        table._rf[2, 0] = 11.
        self.assertEqual(table.normal_between(self.a, self.b), 18.)
        self.assertEqual(table.normal_between(self.a, self.b, active_only=False), 19.)
        rows = table.rows_between(self.a, self.b)
        rows[:] = 0
        self.assertEqual(table.rows_between(self.a, self.b).tolist(), [0, 2, 3, 2048])
