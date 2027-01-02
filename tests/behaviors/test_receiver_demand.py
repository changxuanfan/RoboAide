"""A silent infrared channel needs no pose, but an arriving pulse needs the current pose."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np

from benchmark.objects.tv import S03Television
from robocare.behaviors.core import World
from robocare.behaviors.devices import FanHeater
from robocare.behaviors.fields import HeatField


def room():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep=".001"/>
      <worldbody>
        <body name="sensor">
          <joint name="track" type="slide" axis="1 0 0"/>
          <geom type="sphere" size=".01"/>
        </body>
        <body name="key">
          <joint name="press" type="slide" axis="0 0 1" range="0 .01"/>
          <geom type="sphere" size=".01"/>
        </body>
      </worldbody>
    </mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rows = [
        dict(name="switch", type="SpringReturnButton", bind=dict(joint="press")),
        dict(
            name="remote",
            type="RemoteControl",
            bind=dict(emitter="emitter", buttons={"vol_up": "switch.pressed"}),
            params=dict(repeat_s=0.02),
        ),
        dict(name="tv", type="Television", bind=dict(receiver="eye"), params=dict(start_on=True)),
        dict(name="lounge", type=S03Television.__name__, bind=dict(receiver="eye", key="switch.press_count")),
        dict(name="ac", type="AirConditioner", bind=dict(receiver="eye")),
    ]
    frames = {"eye": {"body": "sensor"}, "emitter": {"body": "key"}}
    return World(model, data, rows, frames=frames, fields={"signal": {}, "heat": {}})


class ReceiverDemand(unittest.TestCase):
    def setUp(self):
        self.world = room()
        self.inputs = {b.name: inp for b, _, _, _, inp in self.world._order}

    def step(self, count=1):
        w = self.world
        for _ in range(count):
            w.data.time += w.dt
            mujoco.mj_forward(w.model, w.data)
            w.step()

    def test_late_range_check_and_repeat(self):
        w = self.world
        self.step(10)
        for name in ("tv", "lounge", "ac"):
            self.assertIsNone(self.inputs[name]["receiver"])
        self.assertIsNone(self.inputs["remote"]["emitter"])

        w.data.joint("press").qpos[0] = 0.009
        self.step(10)
        self.assertTrue(w.behaviors["lounge"].s["on"])
        self.assertIsNotNone(self.inputs["remote"]["emitter"])
        start = w.behaviors["tv"].s["volume"]
        w.data.joint("track").qpos[0] = 8.001
        self.step()
        self.assertIsNotNone(self.inputs["tv"]["receiver"])
        self.assertEqual(w.behaviors["tv"].s["volume"], start)
        self.step(19)
        w.data.joint("track").qpos[0] = 7.999
        self.step()
        self.assertEqual(w.behaviors["tv"].s["volume"], start + 1)
        w.data.joint("press").qpos[0] = 0.0
        self.step(20)
        self.assertEqual(w.behaviors["remote"].s["command_count"], 2)
        self.assertIsNone(self.inputs["remote"]["emitter"])

    def test_command_survives_restore(self):
        w = self.world
        w.fields["signal"].emit("ac", "power", pos=(0, 0, 0))
        self.step()
        saved = w.capture_state()
        for _ in range(2):
            w.restore_state(saved)
            self.step()
            self.assertTrue(w.behaviors["ac"].s["on"])
            self.step()
            self.assertEqual(w.behaviors["ac"].s["command_count"], 1)
            self.assertIsNone(self.inputs["ac"]["receiver"])

    def test_custom_receiver_with_no_messages_still_gets_pose(self):
        w = self.world
        positions = []

        def receive(channel, pos, max_range):
            positions.append(tuple(pos))
            return []

        w.fields["signal"].receive = receive
        self.step()
        self.assertEqual(len(positions), 3)


class HeaterDemand(unittest.TestCase):
    def test_first_heating_tick_still_sees_an_obstruction(self):
        m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="heater"/></worldbody></mujoco>')
        info = dict(thermo=dict(range=(0.0, 1.0), qpos0=0.0, limited=True), outlet=dict(body="heater"))
        inp = dict(outlet=(np.zeros(3), np.eye(3)), tip=0.01, thermo=1.0, mode=0)
        diagnostics = {"clearance_m", "blocked_by", "blocked", "outlet_clear", "exposed"}
        heaters = []
        for options in ({}, {"scan_idle": False}):
            h = FanHeater("heater", dict(options, overheat_s=0.1, cool_s=0.1))
            h.f["heat"] = HeatField({}, SimpleNamespace(model=m, data=mujoco.MjData(m)))
            h.setup(info)
            h._scan = Mock(return_value=(0.02, "box", {"box": 0.02}))
            heaters.append(h)
        eager, lazy = heaters
        for mode, thermo, tip in ((0, 1, 0.01), (1, 1, 0.01), (3, 0, 0.01), (3, 1, 0.0)):
            inp.update(mode=mode, thermo=thermo, tip=tip)
            self.assertEqual(eager.step(inp, 0.05), lazy.step(inp, 0.05))
            self.assertTrue(all(lazy.s[k] is None for k in diagnostics))
        lazy._scan.assert_not_called()
        inp.update(mode=3, thermo=1.0, tip=0.01)
        for first in (True, False):
            self.assertEqual(eager.step(inp, 0.05), lazy.step(inp, 0.05))
            self.assertEqual(lazy.s, eager.s)
            self.assertEqual(lazy.f["heat"].s, eager.f["heat"].s)
            self.assertTrue(lazy.s["blocked"])
            self.assertEqual(lazy.s["heating"], first)
        self.assertTrue(lazy.s["overheat"])
        self.assertEqual(lazy._scan.call_count, 2)
        inp["mode"] = 0
        self.assertEqual(eager.step(inp, 0.05), lazy.step(inp, 0.05))
        self.assertTrue(all(lazy.s[k] is None for k in diagnostics))
