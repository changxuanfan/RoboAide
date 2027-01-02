"""Sleeping welds must still respond on the original physics tick."""

import unittest
from unittest.mock import patch

import mujoco

from benchmark.home import bindings as behaviors
from robocare.behaviors import World
from robocare.physics import contacts, speed
from tests.behaviors.test_blister_inputs import card
from tests.behaviors.test_sheet_inputs import pack


def attachment(kind):
    m = mujoco.MjModel.from_xml_string("""<mujoco>
        <option timestep=".001"><flag sleep="enable"/></option>
        <worldbody>
          <body name="base"><geom size=".01" pos="0 0 -.5"/></body>
          <body name="cap"><freejoint/><geom type="box" size=".025 .025 .01" mass=".025"/></body>
          <body name="probe" mocap="true" pos="0 0 -.04"><geom type="box" size=".04 .04 .01" solref=".004 1"/></body>
        </worldbody>
        <equality><weld name="join" body1="base" body2="cap" solref=".003 1"/></equality>
    </mujoco>""")
    speed.enable_sleep(m)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    inputs = dict(loop="cap", hooks=["base"]) if kind == "Hanging" else dict(seat="base", lid="cap")
    bind = dict(force="join", weld="join", capture="join", **inputs)
    return World(m, d, [dict(type=kind, name="hook", bind=bind)])


def advance(w, home=True):
    mujoco.mj_step(w.model, w.data)
    if home:
        behaviors.step({"room": w})
    else:
        w.step()


class AttachmentSleep(unittest.TestCase):
    def hit(self, kind, home, eager):
        w = attachment(kind)
        b, d = w.behaviors["hook"], w.data
        if eager:
            del b._weld_gate
        trace = []
        first = released = None
        for k in range(400):
            if k == 300:
                self.assertFalse(d.tree_awake[0])
                if home and not eager:
                    self.assertTrue(b._weld_gate[1]["dormant"])
            # Actual collision with a rising plate wakes the item and loads the weld.
            d.mocap_pos[0, 2] = -0.04 + max(0.0, (k - 300) * 0.0005)
            advance(w, home)
            if first is None and d.ncon:
                first = k
            if released is None and not d.eq_active[0]:
                released = k
            trace.append((d.qpos.tobytes(), d.qvel.tobytes(), d.eq_active.tobytes(), b.s.copy()))
        self.assertIsNotNone(first)
        self.assertIsNotNone(released)
        self.assertLess(first, released)
        return trace

    def test_real_contact_release_matches_always_sampled_weld(self):
        for home in (False, True):
            for kind in ("Hanging", "PressFitPlug", "DetachableLid"):
                with self.subTest(home=home, kind=kind):
                    self.assertEqual(self.hit(kind, home, True), self.hit(kind, home, False))

    def test_state_edit_force_change_and_restore_while_asleep(self):
        w = attachment("Hanging")
        b = w.behaviors["hook"]
        for _ in range(200):
            advance(w)
        self.assertTrue(b._weld_gate[1]["dormant"])
        b.s["_grace"] = 0.04
        for _ in range(8):
            advance(w)
        self.assertAlmostEqual(b.s["_grace"], 0.032)
        saved = w.capture_state()
        for _ in range(60):
            advance(w)
        self.assertLessEqual(b.s["_grace"], 0)
        w.restore_state(saved)
        for _ in range(4):
            advance(w)
        self.assertAlmostEqual(b.s["_grace"], 0.028)
        for _ in range(60):
            advance(w)
        self.assertTrue(b._weld_gate[1]["dormant"])
        w.data.eq_active[0] = False
        for _ in range(4):
            advance(w)
        self.assertEqual(b._inp["force"], (0.0, 0.0, 0.0))

    def test_dormant_dispenser_command_and_diagnostics(self):
        w = pack(gravity=-9.81, lid=False)
        w.data.joint("lid").qpos[0] = 0.5  # move the test hand to the slot
        mujoco.mj_forward(w.model, w.data)
        speed.enable_sleep(w.model)
        b = w.behaviors["box"]
        for _ in range(250):
            advance(w)
        self.assertTrue(b._weld_gate[1]["dormant"])
        self.assertEqual(b._inp["t"], w.data.time)
        self.assertTrue(w.command("box", "take", compartment="box", item="wipe", n=5)["ok"])
        self.assertEqual(b.s["log"][-1][0], w.data.time)
        advance(w)
        self.assertFalse(b.s["exposed"])
        for _ in range(20):
            advance(w)
        self.assertTrue(b._weld_gate[1]["dormant"])
        with patch.object(contacts.Contacts, "CHECK_HELD", True):
            advance(w)
            self.assertNotIn(None, b._inp["forces"])

    def test_empty_pressure_cache_invalidates_on_contact_and_restore(self):
        for home in (False, True):
            with self.subTest(home=home):
                w = card()
                m, d = w.model, w.data
                speed.enable_sleep(m)
                b = w.behaviors["pack_pop"]
                cs = contacts.Contacts.of(m, d)
                for _ in range(250):
                    advance(w, home)
                self.assertFalse(d.tree_awake[0])
                self.assertIsNone(cs._cache)
                self.assertEqual(b._inp["press"]["press"], 0.0)
                before = w.capture_state()
                speed.wake(m, d)
                d.body("tool_plunger").xfrc_applied[2] = -40.0
                for _ in range(110):
                    advance(w, home)
                self.assertEqual(b.s["pop_count"], 1)
                self.assertFalse(d.eq_active[0])
                w.restore_state(before)
                self.assertEqual(b.s["pop_count"], 0)
                for _ in range(160):
                    advance(w, home)
                self.assertEqual(b._inp["press"]["press"], 0.0)
                self.assertTrue(d.eq_active[0])
                self.assertIsNone(cs._cache)
                # A forward pass can change contacts without advancing the clock.
                d.qpos[:3] = [0.0, 0.0, 0.018]
                mujoco.mj_forward(m, d)
                if home:
                    behaviors.step({"room": w})
                else:
                    w.step()
                self.assertGreater(b._inp["press"]["press"], b.p["force_n"])
