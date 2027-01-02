"""Room bindings retain physical controls, visible outputs and cross-device inputs."""

import unittest

from benchmark.common import _READOUTS, device_rows
from benchmark.objects.children import room_behaviors  # noqa: F401
from benchmark.s05 import room
from robocare.behaviors import TYPES, Behavior
from robocare.behaviors.library.load_bearing_aids import bindings_suction_bar


class SceneBindings(unittest.TestCase):
    def test_omitted_asset_readouts_have_no_outputs_fields_or_commands(self):
        for name in sorted(_READOUTS):
            with self.subTest(name=name):
                cls = TYPES[name]
                self.assertFalse(cls.outputs)
                self.assertFalse(cls.fields)
                self.assertIs(cls.command, Behavior.command)

    def test_both_cups_keep_suction_spring_and_flag_bindings(self):
        rows = device_rows(bindings_suction_bar(name="handle"))
        self.assertEqual([r["name"] for r in rows], ["handle_cup_l", "handle_cup_r"])
        for row in rows:
            self.assertEqual(row["type"], "SuctionCup")
            self.assertTrue({"suction", "flag", "lever_spring"} <= row["bind"].keys())

    def test_bolt_friction_is_calibrated_before_discarding_the_readout(self):
        bolt = dict(name="craft_cabinet_lock", type="S05BoltLatch", bind={"bolt": "bolt_slide"})
        (hold,) = device_rows(room.tune_bindings([bolt]))
        self.assertEqual(hold["type"], "JointFriction")
        self.assertEqual(hold["bind"]["frictionloss"], ["bolt_slide"])
        self.assertEqual(hold["params"]["value"], 3.0)

    def test_keep_delivery_and_control_dependencies_in_their_original_order(self):
        # Several devices without output ports still affect liquid, sound,
        # lighting, commands, switches or the opening's brake positions.
        kinds = [
            "Curtain",
            "RemoteControl",
            "SeatedLid",
            "LiquidContainer",
            "DetentIndex",
            "SpringReturnButton",
            "Inventory",
            "WheelchairState",
        ]
        devices = [dict(type=kind) for kind in kinds]
        rows = [dict(type="RegionCount"), *devices[:3], dict(type="BingoDraw"), *devices[3:]]
        self.assertEqual(device_rows(rows), devices)
