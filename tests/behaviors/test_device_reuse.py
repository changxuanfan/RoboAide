"""Device queries must see same-tick edits and leave all time-dependent work active."""

from functools import partial
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import mujoco
import numpy as np

from benchmark.objects.appliances import Dishwasher, InductionHob
from benchmark.objects.microwave import MicrowaveOven
from robocare.behaviors.core import World
from robocare.behaviors.devices import BistableRocker

try:
    from robocare.physics import _accelerated
except ImportError:
    _accelerated = None


def pose(x=0.0):
    return np.array([x, 0.0, 0.0]), np.eye(3)


class DeviceGeometry(TestCase):
    def test_cavity_reuse_boundary_and_batch(self):
        d = Dishwasher("d", dict(half=[0.25, 0.4, 0.5], program_s=0.002))
        d._bind = {"items": ["cup"]}
        d.setup({})
        item = pose(0.25)
        inp = dict(tub=pose(), items=[item], door=0.0, power=True, start=True)
        d.step(inp, 0.001)
        self.assertEqual(d.s["_batch"], ["cup"])
        d.s["loaded"].clear()
        with patch("numpy.all", side_effect=AssertionError("repeated box test")):
            d.step(inp, 0.001)
        self.assertEqual((d.s["state"], d.s["clean"]), ("done", ["cup"]))
        item[0][0] = np.nextafter(0.25, 1.0)
        d.step(inp, 0.001)
        self.assertEqual(d.s["loaded"], [])
        inp["tub"][1][:] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        d.step(inp, 0.001)
        self.assertEqual(d.s["loaded"], ["cup"])
        d.p["half"][1] = 0.1
        d.step(inp, 0.001)
        self.assertEqual(d.s["loaded"], [])

    def test_microwave_running_and_fault(self):
        m = MicrowaveOven("m", dict(heat_cap={"food": 1000.0}, metal=["fork"]))
        m._bind = {"items": ["food", "fork"]}
        m.setup(dict(dial=dict(range=[0.0, 1.0])))
        inp = dict(cavity=pose(), items=[pose(), pose(1.0)], dial=0.1, start=True, stop=False, door_open=False)
        m.step(inp, 0.001)
        temp = m.s["temps_c"]["food"]
        m.step(inp, 0.001)
        self.assertGreater(m.s["temps_c"]["food"], temp)
        inp["items"][1][0][:] = 0.0
        m.step(inp, 0.001)
        self.assertTrue(m.s["metal_fault"])
        self.assertFalse(m.s["running"])

    def test_hob_motion_rotation_and_timeout(self):
        h = InductionHob("hob", dict(magnetic=["pan"], no_pan_s=0.002))
        h._bind = {"pans": ["pan"]}
        h.setup({})
        inp = dict(zones=[pose(x) for x in range(4)], pans=[pose()])
        h.command("set", inp, zone=0, level=7)
        h.step(inp, 0.001)
        temp = h.s["glass_c"][0]
        h.s["pan"][0] = "stale"
        h.step(inp, 0.001)
        self.assertEqual(h.s["pan"][0], "pan")
        self.assertGreater(h.s["glass_c"][0], temp)
        inp["pans"][0][1][:] = np.diag([1.0, -1.0, -1.0])
        h.step(inp, 0.001)
        self.assertTrue(h.s["no_pan"][0])
        h.step(inp, 0.001)
        self.assertEqual(h.s["levels"][0], 0)
        inp["pans"][0][1][:] = np.eye(3)
        inp["pans"][0][0][0] = 1.0
        h.step(inp, 0.001)
        self.assertEqual(h.s["pan"], ["", "pan", "", ""])


@skipUnless(_accelerated, "Build optional dispatch first")
class NativeReuse(TestCase):
    def test_damping_history_and_actual_value_must_agree(self):
        m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
            <body><joint name="hinge"/><geom type="sphere" size=".1"/></body>
            </worldbody></mujoco>""")
        d = mujoco.MjData(m)
        w = World(m, d, [])
        b = BistableRocker("b", {})
        b.mid, b.half, b.base_damping, b.stop_damping = 0.0, 1.0, 0.125, 0.25
        b._bind, b._qtrees = {"damping": "hinge"}, {}
        b.s.update(_armed=True, _hi=True)
        writer = w._writer("joint_damping", "hinge", "switch", "damping")
        reads = [("joint", partial(d.qpos.item, 0)), ("t", w._clock)]
        w._order = [(b, 1, reads, {"damping": writer}, {})]
        plan = _accelerated.Plan(w, None)
        cs = SimpleNamespace(_held=True, _scope=True)
        d.qpos[0] = 1.0
        plan.run(w, None, cs)
        self.assertFalse(cs._held)
        cs._held = True
        d.time = 0.42
        plan.run(w, None, cs)
        self.assertTrue(cs._held)
        self.assertEqual(w._order[0][-1]["t"], 0.42)
        m.dof_damping[0] = 0.0  # A spring wrote the same joint earlier in the tick.
        plan.run(w, None, cs)
        self.assertEqual(m.dof_damping[0], 0.25)
        w._wlast.clear()
        plan.run(w, None, cs)
        self.assertEqual(list(w._wlast.values()), [0.25])
