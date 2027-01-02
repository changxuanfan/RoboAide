"""Device dispatch on unchanged inputs, external events and same-tick edits."""

from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import mujoco
import numpy as np

from benchmark.home import bindings as behaviors
from benchmark.objects.bathroom.wash import S04VanityBasin
from benchmark.objects.children.room_behaviors import S05SlotIndex
from robocare.behaviors.core import World
from robocare.behaviors.devices import AirConditioner, SealedCap, ThreadedCap
from robocare.behaviors.fields import SignalField
from robocare.physics import contacts, speed

try:
    from robocare.physics import _accelerated as native
except ImportError:
    native = None


def scene():
    m = mujoco.MjModel.from_xml_string("""<mujoco><option timestep=".001"/><worldbody>
        <geom type="plane" size="1 1 .1"/>
        <body pos="0 0 .09"><freejoint name="free"/><geom type="sphere" size=".1"/></body>
        </worldbody></mujoco>""")
    speed.enable_sleep(m)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


class ExternalInputs(TestCase):
    def test_plate_views_restore_and_geometry(self):
        b = S05SlotIndex("seat", dict(grooves=[0.0, 0.1]))
        b.setup({})
        pos = np.zeros(3)
        inp = dict(frame=(np.zeros(3), np.eye(3)), plates={"board": (pos, np.eye(3))})
        b.step(inp, 0.001)
        b.s["slots"].clear()
        with patch("numpy.argmin", side_effect=AssertionError("unchanged")):
            b.step(inp, 0.001)
        self.assertEqual(b.s["slots"]["board"], 0)
        pos[2] = 0.1
        b.step(inp, 0.001)
        self.assertEqual(b.s["slots"]["board"], 1)
        b.p["under"]["board"] = -0.1
        b.step(inp, 0.001)
        self.assertEqual(b.s["slots"]["board"], 0)
        inp["plates"]["board"][1][:] = np.diag([1.0, -1.0, -1.0])
        b.step(inp, 0.001)
        self.assertEqual(b.s["slots"]["board"], -1)

    def test_external_pour_and_empty_transition(self):
        b = S04VanityBasin("sink", {})
        b.s.update(tap_open=False, volume_l=0.0)
        volume = 0.0
        b.f["liquid"] = SimpleNamespace(volume=lambda name: volume)
        self.assertFalse(b._external_active())
        volume = 0.1
        self.assertTrue(b._external_active())
        b.s["volume_l"], volume = volume, 0.0
        self.assertTrue(b._external_active())
        b.s.update(tap_open=True, volume_l=0.0)
        self.assertTrue(b._external_active())


@skipUnless(native, "Build the native scheduler first")
class DeviceEvents(TestCase):
    def setUp(self):
        self.m, self.d = scene()
        self.w = World(self.m, self.d, [])
        self.cs = contacts.Contacts.of(self.m, self.d)

    def plan(self, b, readers, writers):
        self.w._order = [(b, 1, readers, writers, {})]
        return native.Plan(self.w, None)

    def test_contact_suffix_and_fresh_forces(self):
        cs, d = self.cs, self.d
        table = cs.table()
        self.assertEqual(d.ncon, 1)
        cs.update()
        self.assertIs(cs.table(), table)
        for name in ("pos", "frame", "geom", "dist", "efc_address", "flex", "vert", "elem"):
            values = getattr(d.contact, name)
            orig = values.copy()
            values.flat[0] += 1
            self.assertFalse(native.same_contacts(table, d.contact), name)
            values[:] = orig
        d.contact.pos[0, 1] += 0.01
        cs.update()
        self.assertIsNot(cs.table(), table)
        d.qpos[2] = 0.8
        mujoco.mj_forward(self.m, d)
        cs.update()
        self.assertEqual(cs.table().n, 0)

    def test_silent_clock_and_early_remote(self):
        b = AirConditioner("ac", {})
        b._bind, b._qtrees = {}, {}
        calls = []
        signal = SignalField({}, self.w)
        b.f.update(signal=signal, heat=SimpleNamespace(temp=lambda n: 30.0, set_power=lambda *a: calls.append(a)))
        b.setup({})
        plan = self.plan(b, [], {"display": str, "led": str})
        for _ in range(49):
            plan.run(self.w, None, self.cs)
        self.assertEqual(calls, [])
        plan.run(self.w, None, self.cs)
        self.assertEqual(len(calls), 1)
        signal.emit("ac", "power")
        signal.step(0.051, 0.001)
        plan.run(self.w, None, self.cs)
        self.assertEqual(len(calls), 2)
        self.assertTrue(b.s["on"])
        self.assertEqual(b.s["_acc"], 0.0)

    def test_parked_twin_keeps_hold_until_release(self):
        w, d = self.w, self.d
        b = ThreadedCap("lid", {})
        b._bind = {}
        b._qtrees = {"free_qpos": (0,), "turn_qpos": (0,)}
        b.parked, b.release = d.qpos.tolist(), 3.0
        b.s.update(engaged=True, turns=0.0, _rise=0.0, release_count=0)
        turn = 0.0
        pose = lambda: (np.zeros(3), np.eye(3))
        free = w._writer("joint_qpos", "free", "lid", "free_qpos")
        writers = dict(free_qpos=free, turn_qpos=float, cap_collide=bool, free_collide=bool)
        plan = self.plan(b, [("turn", lambda: turn), ("base", pose), ("cap", pose)], writers)
        plan.run(w, None, self.cs)
        d.qpos[0], d.qvel[0] = 1.0, 2.0
        plan.run(w, None, self.cs)
        self.assertEqual(d.qpos.tolist(), b.parked)
        self.assertFalse(d.qvel.any())
        turn = b.release
        plan.run(w, None, self.cs)
        self.assertFalse(b.s["engaged"])
        self.assertEqual(b.s["release_count"], 1)

    def test_hold_release_invalidates_shared_contact_check(self):
        b = SimpleNamespace(name="cap", _qtrees={"free": (0,)})
        self.w._qheld[b.name] = ("free",)
        self.cs._held = True
        with patch.object(speed, "wake", return_value=True):
            self.w._hold_ended(b, {})
        self.assertFalse(self.cs._held)

    def test_inflow_wakes_a_dormant_receiver(self):
        w = self.w
        calls = []
        wet = False
        b = SimpleNamespace(s={}, step=lambda inp, dt: calls.append(w.k), _qtrees={})
        w._order = [(b, 1, [], {}, {})]
        w._home_gates = [((), dict(dormant=True, external=lambda: wet))]
        behaviors.step({"sink": w})
        wet = True
        behaviors.step({"sink": w})
        self.assertEqual(calls, [2])

    def test_cap_edge_clock_and_restore(self):
        b = SealedCap("seal", {})
        b._qtrees = {}
        b.setup({"turn": {"limited": False, "qpos0": 0.0}})
        turn = 0.0
        writers = {r: lambda x: None for r in b.outputs}
        plan = self.plan(b, [("turn", lambda: turn), ("t", self.w._clock)], writers)
        for i in range(3):
            self.d.time = i * 0.001
            plan.run(self.w, None, self.cs)
        self.assertEqual(self.w._order[0][-1]["t"], 0.002)
        turn = 0.4
        self.d.time = 0.003
        plan.run(self.w, None, self.cs)
        self.assertEqual(b.s["pop_time"], 0.003)
        plan.run(self.w, None, self.cs)
        b.s.update(tight_now=True, sealed=True)
        plan.run(self.w, None, self.cs)
        self.assertEqual(b.s["loosen_count"], 2)

    def test_stock_world_contact_barriers(self):
        w = self.w
        other = World(self.m, self.d, [])
        seen = []
        for room in (w, other):
            b = SimpleNamespace(step=lambda inp, dt: seen.append(inp["n"]), _qtrees={})
            room._order = [(b, 1, [("n", lambda: self.cs.table().n)], {}, {})]
            room._home_gates = [(None, {})]
        with patch.object(self.cs, "CHECK_HELD", True):
            behaviors.step({"a": w, "b": other})

            def move(*args):
                self.d.qpos[2] = 0.8
                mujoco.mj_forward(self.m, self.d)

            w._fsteps.append(SimpleNamespace(every=1, step=move))
            behaviors.step({"a": w, "b": other})
        self.assertEqual(seen, [1, 1, 1, 0])
        self.assertFalse(self.cs._held or self.cs._scope)
