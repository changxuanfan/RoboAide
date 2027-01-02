"""A weld row lookup may be reused, never the force or activation state."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from robocare.physics import contacts


class WeldRows(TestCase):
    def test_array_indices_bypass_the_integer_cache(self):
        d = SimpleNamespace(
            ne=3,
            eq_active=np.ones(2, dtype=bool),
            efc_id=np.ones(3, dtype=np.int32),
            efc_type=np.full(3, contacts._EQ, dtype=np.int32),
            efc_force=np.arange(1.0, 4.0),
        )
        cache = [None, {}]
        for index in (np.array(1), np.array([1]), np.int64(1)):
            self.assertEqual(contacts._weld_live(None, d, index, cache), (-1.0, -2.0, -3.0))
        self.assertEqual(cache, [None, {}])
        self.assertEqual(contacts._weld_live(None, d, 1, cache), (-1.0, -2.0, -3.0))
        self.assertEqual(cache[1], {1: 0})

    def test_same_tick_row_edits_and_live_force(self):
        idx = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
        kind = np.full(6, contacts._EQ, dtype=np.int32)
        force = np.arange(1.0, 7.0)
        active = np.ones(2, dtype=bool)
        d = SimpleNamespace(ne=6, eq_active=active, efc_id=idx, efc_type=kind, efc_force=force)
        cache = [None, {}]

        def read():
            return contacts._weld_live(None, d, 1, cache)

        self.assertEqual(read(), (-4.0, -5.0, -6.0))
        force[3] = 8.0
        self.assertEqual(read(), (-8.0, -5.0, -6.0))
        active[1] = False
        self.assertIsNone(read())
        active[1] = True
        kind[4] += 1
        self.assertIsNone(read())
        idx[:] = idx[::-1]
        self.assertEqual(read(), (-1.0, -2.0, -3.0))
        d.ne = 2
        self.assertIsNone(read())
        d.ne = 6
        self.assertEqual(read(), (-1.0, -2.0, -3.0))
