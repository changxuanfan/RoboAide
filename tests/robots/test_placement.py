"""Placement without robot models, controller sessions or simulation steps."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(all(find_spec(m) for m in ("mujoco", "numpy", "scipy")), "requires simulator dependencies")
class Placement(unittest.TestCase):
    def test_g1_handoff(self):
        import numpy as np

        from robocare.robots import interface
        from robocare.robots.g1 import driver, sdk

        low = SimpleNamespace(
            fallen=False,
            walker=Mock(),
            rpy=np.zeros(3),
            body_q=np.arange(29),
            d=SimpleNamespace(qpos=np.arange(29.0)),
            in_standard_stance=Mock(return_value=(False, "tilt")),
        )
        low.place = Mock(side_effect=lambda *_: setattr(low, "mode", sdk.ACTIVE))
        drv = driver.Driver.__new__(driver.Driver)
        drv.robot, drv.groot = low, sdk.GrootWbc(low)
        robot = interface.Robot.__new__(interface.Robot)
        robot.name, robot.driver, robot.m, robot.d = "g1", drv, object(), low.d
        with patch.object(interface.speed, "wake") as wake:
            result = drv.place()
            self.assertEqual((result["status"], result["applied"]["mode"]), ("rejected", sdk.DAMP))
            with self.assertRaisesRegex(RuntimeError, "tilt"):
                robot.place()
            self.assertEqual(low.mode, sdk.DAMP)
            low.walker.reset.assert_not_called()
            wake.assert_not_called()

            low.in_standard_stance.return_value = (True, "")
            self.assertEqual(robot.place(1, 2, 0.3)["status"], "accepted")
            low.place.assert_called_with(1, 2, 0.3)
            self.assertEqual(low.mode, sdk.ACTIVE)
            low.walker.reset.assert_called_once_with()
            wake.assert_called_once_with(robot.m, robot.d)

    def test_non_g1_result_is_unchanged(self):
        from robocare.robots import interface

        robot = interface.Robot.__new__(interface.Robot)
        robot.name, robot.m, robot.d = "tiago_dual", object(), object()
        robot._place = Mock(return_value=None)
        with patch.object(interface.speed, "wake") as wake:
            self.assertIsNone(robot.place())
            wake.assert_called_once_with(robot.m, robot.d)

    def test_s05_shell_and_home_diagnostics(self):
        from benchmark.home import assembly as rooms
        from benchmark.home import shell
        from benchmark.s05 import room

        with (
            patch.object(room, "layout", return_value=[]) as layout,
            patch.object(room, "shell_textures", return_value={}),
        ):
            with patch.object(shell, "build", return_value=dict(rows=[], look={}, meta={})) as build:
                room.build()
                self.assertEqual(rooms.local("s05")["gaps"], [])
                build.assert_called_once_with("single:s05")
            layout.return_value = [dict(object="missing")]
            with patch.object(room.Scene, "add", side_effect=FileNotFoundError):
                self.assertIn("missing", rooms.local("s05")["gaps"][0])
