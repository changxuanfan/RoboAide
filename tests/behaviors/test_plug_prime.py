"""HOME startup refreshes the plug pose, but only scheduled updates earn time."""

from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from benchmark.home import bindings as behaviors
from robocare.behaviors.core import steps_of
from robocare.behaviors.devices import PressFitPlug
from robocare.physics.contacts import Contacts


class PlugPrime(TestCase):
    def start(self, primes, attached=True, **params):
        b = self.plug = PressFitPlug("lid", dict(release_force=6.0, **params))
        b._bind = {"capture": "fit"}
        self.pos = np.zeros(3)
        seat = dict(pos=np.zeros(3), mat=np.eye(3), body="jar")
        lid = dict(pos=self.pos, mat=np.eye(3), body="lid")
        b.setup(dict(lid=lid, seat=seat, force=dict(active=attached, body1="jar", body2="lid")))
        self.force = 7.0
        readers = [
            ("force", lambda: (self.force, 0.0, 0.0)),
            ("lid", lambda: (self.pos, lid["mat"])),
            ("seat", lambda: (seat["pos"], seat["mat"])),
        ]
        self.events = []
        writers = {k: lambda v, key=k: self.events.append((self.world.k, key, v)) for k in ("weld", "capture")}
        order = [(b, steps_of(b.every_s, 0.001), readers, writers, {})]
        self.world = SimpleNamespace(
            _order=order,
            k=0,
            dt=0.001,
            _idirty=False,
            _wake=False,
            _fsteps=[],
            model=None,
            data=SimpleNamespace(time=0.0, tree_awake=(), qpos=np.zeros(1)),
            _home_gates=[(None, {})],
        )
        for _ in range(primes):
            behaviors.prime(self.world)
        self.assertEqual((self.world.k, self.events), (0, []))

    def advance(self, ticks, *, advance_clock=True):
        # Run the normal HOME scheduler on controlled inputs, without a physics model.
        with patch.object(Contacts, "of", return_value=SimpleNamespace(_scope=False, _held=False)):
            for _ in range(ticks):
                if advance_clock:
                    self.world.data.time += self.world.dt
                behaviors.step({"test": self.world})

    def test_sustained_release(self):
        for n in (0, 1, 2):
            with self.subTest(primes=n):
                self.start(n)
                self.advance(19)
                self.assertEqual(self.events, [])
                self.advance(1)
                self.assertEqual(self.events, [(20, "weld", False)])

    def test_duration_and_pulse(self):
        for n in (0, 1, 2):
            with self.subTest(primes=n):
                self.start(n)
                self.advance(12)
                self.assertEqual(self.plug.s["_over"], 0.012)
                self.force = 6.0  # equality ends the pulse
                self.advance(4)
                self.assertEqual(self.plug.s["_over"], 0.0)
                self.force = 7.0
                self.advance(19)
                self.assertEqual(self.events, [])
                self.advance(1)
                self.assertEqual(self.events, [(36, "weld", False)])

    def test_restore_and_grace(self):
        self.start(2)
        self.advance(8)
        state = deepcopy(self.plug.s)
        for _ in range(2):
            self.plug.s = deepcopy(state)
            self.world.k, self.world.data.time = 8, 0.008
            self.events.clear()
            behaviors.prime(self.world)
            self.assertEqual(self.plug.s, state)
            self.advance(20 - 8 + 299)
            self.assertEqual(self.events, [(20, "weld", False)])
            self.advance(1)
            self.assertEqual(self.events[1:], [(320, "capture", True), (320, "weld", True)])
            behaviors.prime(self.world)
            self.assertEqual(self.plug.s["_grace"], 0.1)
            self.advance(119)
            self.assertTrue(self.plug.s["attached"])
            self.advance(1)
            self.assertEqual(self.events[-1], (440, "weld", False))

    def test_loose_pose_and_zero_time(self):
        self.start(1, attached=False)
        self.assertTrue(self.plug.s["seated"])
        self.pos[0] = self.plug.p["tol"]
        behaviors.prime(self.world)
        self.assertFalse(self.plug.s["seated"])
        self.assertEqual(self.plug.s["_lastrel"], self.pos.tolist())
        self.pos[0] = 0.0
        behaviors.prime(self.world)
        behaviors.prime(self.world)
        self.advance(299)
        self.assertEqual(self.events, [])
        self.advance(1)
        self.assertEqual(self.events, [(300, "capture", True), (300, "weld", True)])

    def test_same_time_refresh_is_not_a_scheduled_step(self):
        self.start(2, attached=False)
        self.advance(4, advance_clock=False)
        self.assertEqual(self.world.data.time, 0.0)
        self.assertEqual(self.plug.s["_still"], 0.004)
        behaviors.prime(self.world)
        self.assertEqual(self.plug.s["_still"], 0.004)
        self.pos[0] = 0.002
        behaviors.prime(self.world)
        self.assertTrue(self.plug.s["seated"])
        self.advance(4)
        self.assertEqual(self.plug.s["_still"], 0.008)  # comparison uses the refreshed position

    def test_no_transition_even_with_zero_threshold(self):
        for active in (False, True):
            self.start(2, attached=active, hold_s=0.0, settle_s=0.0)
            self.advance(4)
            self.assertEqual(self.plug.s["attached"], not active)

    def test_unrelated_device_and_reader_failure(self):
        self.start(0)
        peer, write = Mock(), Mock()
        peer.step.return_value = {"out": 5}
        self.world._order.append((peer, 10, [("sealed", lambda: self.plug.s["seated"])], {"out": write}, {}))
        self.pos[0] = 0.02
        behaviors.prime(self.world)
        peer.step.assert_called_once_with({"sealed": False}, 0.01)
        write.assert_called_once_with(5)
        self.world._order[0][2][0] = ("force", Mock(side_effect=ValueError("bad force")))
        with self.assertRaisesRegex(ValueError, "bad force"):
            behaviors.prime(self.world)
        self.assertEqual(self.events, [])
