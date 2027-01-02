"""A small card and a free plunger; no room, controller or asset dependency."""

import math
import unittest
from unittest.mock import patch

import mujoco

from benchmark.home import bindings as behaviors
from robocare.behaviors import TYPES, BindingError, World, devices


def card(world=World):
    pills = "".join(
        f'<body name="p{i}" pos="{i * 0.012} 0 -.025"><freejoint/>'
        '<geom size=".003" contype="0" conaffinity="0"/></body>'
        for i in range(10)
    )
    welds = "".join(f'<weld name="pack_w{i}" body1="pack_card" body2="p{i}"/>' for i in range(10))
    model = mujoco.MjModel.from_xml_string(f"""<mujoco><option timestep=".001" gravity="0 0 0"/>
        <worldbody><body name="pack_card"><geom type="box" size=".2 .1 .01" solref=".003 1"/></body>
        <body name="tool_plunger" pos="0 0 .05"><freejoint/><geom size=".01" mass="1" solref=".003 1"/></body>
        {pills}</worldbody><equality>{welds}</equality></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    frames = {f"pack_cell{i}": dict(body="pack_card", pos=[i * 0.012, 0.0, 0.01]) for i in range(10)}
    frames["tool_pin_tip"] = dict(body="tool_plunger", pos=[0.0, 0.0, -0.008])
    return world(model, data, devices.bindings_blister("pack", press="tool"), frames)


class BlisterInputs(unittest.TestCase):
    def test_idle_then_press_and_restore_at_same_time(self):
        w = card()
        b = w.behaviors["pack_pop"]
        behaviors.prime(w)
        self.assertIsNone(b._inp["tips"])
        self.assertIsNone(b._inp["cells"])
        initial = w.capture_state()
        for cell in (0, 4):
            w.restore_state(initial)
            w.data.qpos[:3] = [0.012 * cell, 0.0, 0.018]
            mujoco.mj_forward(w.model, w.data)
            behaviors.step({"s04": w})
            self.assertEqual(b.s["pressing"], f"{cell}:press")
            self.assertGreater(b.s["_over"], 0.0)
            w.data.qpos[2] = 0.05
            mujoco.mj_forward(w.model, w.data)
            w.step()
            self.assertEqual((b.s["pressing"], b.s["_over"], b.s["_cell"]), ("", 0.0, -1))
            self.assertIsNone(b._inp["cells"])
        self.assertTrue(w.command("pack_pop", "pop", cell=3)["ok"])
        w.step()
        self.assertFalse(w.data.eq_active[3])
        self.assertEqual(b.s["log"], [[0.0, 3, "command"]])
        self.assertFalse(b.s["_dirty"])

    def test_hold_keeps_every_tick_across_restore(self):
        w = card()
        b = w.behaviors["pack_pop"]
        w.data.qpos[2] = 0.018
        mujoco.mj_forward(w.model, w.data)
        for i in range(1, 21):
            w.data.time = 0.001 * i
            w.step()
            if i == 8:
                held = w.capture_state()
                w.data.qpos[2] = 0.05
                mujoco.mj_forward(w.model, w.data)
                w.step()
                self.assertEqual(b.s["_over"], 0.0)
                w.restore_state(held)
            self.assertEqual(bool(w.data.eq_active[0]), i < 20)
        self.assertEqual(b.s["log"], [[0.02, 0, "press"]])

    def test_only_read_poses_when_a_presser_qualifies(self):
        class Counted(World):
            poses = 0
            pressure = (0.0, 0.0)

            def _contact(self, i):
                return self.pressure[i]

            def _reader(self, kind, target, who):
                read, info = super()._reader(kind, target, who)

                def count():
                    self.poses += 1
                    return read()

                return (count if kind == "frame_pose" else read), info

        w = card()
        spec = devices.bindings_blister("pack", press="tool", fingers={"other": ("tool_plunger", "tool_pin_tip")})
        w = Counted(w.model, w.data, spec, w.frames)
        for force, expected in [(0.5, 0), (math.nextafter(0.5, 1.0), 12), (0.0, 0), (math.nan, 12)]:
            w.poses, w.pressure = 0, (0.0, force)
            w.step()
            self.assertEqual(w.poses, expected)
        empty = Counted(w.model, w.data, devices.bindings_blister("pack", press=None), w.frames)
        empty.step()
        self.assertEqual(empty.poses, 0)
        self.assertTrue(empty.command("pack_pop", "pop", cell=0)["ok"])

    def test_binding_still_validates_frames_and_order(self):
        w = card()
        missing = dict(w.frames)
        del missing["pack_cell3"]
        with self.assertRaisesRegex(BindingError, "pack_cell3"):
            World(w.model, w.data, devices.bindings_blister("pack", press=None), missing)
        reversed_inputs = dict(reversed(devices.BlisterPop.inputs.items()))
        with (
            patch.object(devices.BlisterPop, "inputs", reversed_inputs),
            self.assertRaisesRegex(BindingError, "earlier input"),
        ):
            card()

    def test_same_name_or_inheritance_does_not_opt_in(self):
        class Replacement(devices.BlisterPop):
            pass

        with patch.dict(TYPES, BlisterPop=Replacement):
            w = card()
            w.step()
            self.assertEqual(len(w.behaviors["pack_pop"]._inp["cells"]), 10)
