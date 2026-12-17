"""Lineup grip contacts: preserve the complete ordered per-hand evidence."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from roboaide.robots import tool_layer


def reference(model, hands, pairs):
    out = {hand: {} for hand in hands}
    for hand, pads in hands.items():
        matches = np.isin(pairs, list(pads))
        for i in np.flatnonzero(matches.any(axis=1)):
            j = int(matches[i, 1])
            other = int(pairs[i, 1 - j])
            body = int(model.geom_bodyid[int(pairs[i, j])])
            out[hand].setdefault(other, set()).add(body)
    return out


class PadLookup(TestCase):
    def setUp(self):
        self.layer = layer = object.__new__(tool_layer.LineupLayer)
        layer.m = SimpleNamespace(geom_bodyid=np.array([1, 2, 3, 4, 5, 6, 6, 7]))
        layer.d = SimpleNamespace(time=0.)
        layer._pads = {'left': {0, 1}, 'right': {1, 2, 7}}

    def check_rows(self, rows):
        layer = self.layer
        table = SimpleNamespace(geom=np.asarray(rows).reshape(-1, 2))
        table.geom.flags.writeable = False
        expected = reference(layer.m, layer._pads, table.geom)
        layer.d.time += .001
        with patch.object(tool_layer.contacts, 'table', return_value=table) as fetch:
            actual = layer._pad_touch()
            self.assertIs(layer._pad_touch(), actual)
            fetch.assert_called_once_with(layer.m, layer.d)
        self.assertEqual(list(actual), list(expected))
        for hand in expected:
            self.assertEqual(list(actual[hand].items()), list(expected[hand].items()))

    def test_hand_overlap_and_flex(self):
        rows = [[0, 1], [1, 0], [0, 2], [2, 7], [-1, -1], [0, -1], [-1, 7], [2, 1], [7, 7], [1, 0]]
        self.check_rows(rows)
        self.check_rows(np.empty((0, 2), dtype=int))
        self.check_rows(np.tile([[3, 4], [6, -1]], (5500, 1)))
        self.check_rows(rows)

    def test_layout_and_model_changes(self):
        r = self.layer
        rows = [[1, 7], [0, 3], [3, 1], [4, 5]]
        self.check_rows(rows)
        r._pads['left'].add(4)
        self.check_rows(rows)
        r._pads = {'right': {1}, 'left': {7}}
        self.check_rows(rows)
        r.m = SimpleNamespace(geom_bodyid=np.arange(10, 19))
        self.check_rows(rows)
        r._pads = {'right': {8}}
        self.check_rows([[8, 0], [8, 8]])
        r._pads = {}
        self.check_rows(rows)

    def test_nonstandard_indices(self):
        self.check_rows([[-2, 4], [0, -2], [8, 3], [2, 42]])
        self.check_rows(np.array([[1, 3], [4, 2]], dtype=float))
        self.layer._pads = {'legacy': {-1}}
        self.check_rows([[2, -1]])
        self.layer._pads = {str(i): {i % 8} for i in range(9)}
        self.check_rows([[0, 3], [7, 1]])

    def test_varied_density_and_pair_order(self):
        rng = np.random.default_rng(240)
        for n in (1, 7, 128, 2048):
            self.check_rows(rng.integers(-1, 8, size=(n, 2)))
            self.check_rows(rng.integers(0, 3, size=(n, 2), dtype=np.int32))
