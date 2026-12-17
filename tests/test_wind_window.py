"""X03-10: the kitchen pane starts past the stop, not embedded in it."""
from math import cos, pi, sin
from unittest import TestCase
from unittest.mock import patch

from benchmark.s03.services import x03_10


class WindWindow(TestCase):
    def setUp(self):
        with patch.object(x03_10, 'configure') as configure:
            x03_10.prepare(None, {})
        self.opening = configure.call_args.args[2]['opening']

    def test_panes_remain_open_and_stop_folded(self):
        self.assertEqual([self.opening[k] for k in x03_10.PANES], [.18, .178])
        self.assertEqual(self.opening.get('shell_win_s02_n_stop', 0.), pi / 2)
        self.assertTrue(all(self.opening.get(k, 0.) == 0. for k in x03_10.LOCKS))

    def test_inner_sash_clearance(self):
        # data82 window_slider_s02n collision bounds, in window-local mm.
        # The sash slides along -X. Its bottom rail spans the whole stop in X.
        travel = 1000 * self.opening[x03_10.PANES[0]]
        self.assertLess(32 - travel, -144)
        self.assertGreater(888 - travel, -120)

        # The stop hinges around -X at y=-50, z=88. Project all four YZ
        # corners onto Y; the five main sash hulls end at or before y=-52.
        angle = self.opening.get('shell_win_s02_n_stop', 0.)
        nearest_y = min(-50 + dy * cos(angle) + dz * sin(angle) for dy in (-24, 0) for dz in (0, 32))
        self.assertGreater(nearest_y - (-52), 1.99)
        # The other two hulls protrude in Y but clear the stop on opposite sides in X.
        self.assertGreater(-144 - (12 - travel), 1.99)
        self.assertGreater((906 - travel) - (-120), 1.99)
