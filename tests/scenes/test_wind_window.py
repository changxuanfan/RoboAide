"""Check clearance when a kitchen pane is opened beyond its 100 mm safety stop."""

from math import cos, pi, sin
from types import SimpleNamespace
from unittest import TestCase

import mujoco

from benchmark.home.openings import configure

PANES = ("shell_win_s02_n_sash_in", "shell_win_s02_n_sash_out")
LOCKS = ("shell_win_s02_n_lock_in", "shell_win_s02_n_lock_out")
STOP = "shell_win_s02_n_stop"
# Also used for native collision and signed distance checks with the scene pack.
OPEN_WINDOW = {PANES[0]: 0.18, PANES[1]: 0.178, STOP: pi / 2, LOCKS[0]: 0.0, LOCKS[1]: 0.0}


def open_window(model, data):
    configure(SimpleNamespace(model=model, data=data, t=0), {}, {"opening": OPEN_WINDOW})


class WindWindow(TestCase):
    def setUp(self):
        bodies = "".join(f'<body><joint name="{name}"/><geom size=".01"/></body>' for name in OPEN_WINDOW)
        model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{bodies}</worldbody></mujoco>")
        data = mujoco.MjData(model)
        data.qpos[:] = 0.03
        open_window(model, data)
        self.opening = {name: data.joint(name).qpos[0] for name in OPEN_WINDOW}

    def test_home_stages_both_open_panes_with_stop_folded(self):
        self.assertEqual([self.opening[k] for k in PANES], [0.18, 0.178])
        self.assertEqual(self.opening[STOP], pi / 2)
        self.assertTrue(all(self.opening[k] == 0.0 for k in LOCKS))

    def test_inner_sash_clearance(self):
        # data82 window_slider_s02n collision bounds, in window-local mm.
        # The sash slides along -X. Its bottom rail spans the whole stop in X.
        travel = 1000 * self.opening[PANES[0]]
        self.assertLess(32 - travel, -144)
        self.assertGreater(888 - travel, -120)

        # The stop hinges around -X at y=-50, z=88. Project all four YZ
        # corners onto Y; the five main sash hulls end at or before y=-52.
        angle = self.opening[STOP]
        nearest_y = min(-50 + dy * cos(angle) + dz * sin(angle) for dy in (-24, 0) for dz in (0, 32))
        self.assertGreater(nearest_y - (-52), 1.99)
        # The other two hulls protrude in Y but clear the stop on opposite sides in X.
        self.assertGreater(-144 - (12 - travel), 1.99)
        self.assertGreater((906 - travel) - (-120), 1.99)
