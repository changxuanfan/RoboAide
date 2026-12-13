"""Behaviour and field cadence in simulated time (every_s): a behaviour runs as often per simulated second at 1 ms as at 2 ms, gets the
elapsed time as its dt, a binding can override every_s, and the old step-count key 'every' is refused. Every library type's and field's
every_s is a whole number of 1 ms and 2 ms steps, so its cadence is exact at both.
Run: .venv/bin/python tests/unit/behaviors/test_cadence.py"""
import os
import sys

import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import roboaide.behaviors.library  # noqa: F401  every library type registered
from roboaide.behaviors import World
from roboaide.behaviors import fields as F
from roboaide.behaviors.core import TYPES, Behavior, BindingError, register, steps_of
from tests.unit.behaviors.rig import Check

C = Check("behaviour cadence in simulated time (every_s)")


@register
class TestTick(Behavior):
    """Test only: counts its steps and sums the dt it is given."""
    every_s = 0.05

    def setup(self, info):
        self.s["n"], self.s["t"] = 0, 0.0

    def step(self, inp, dt):
        self.s["n"] += 1
        self.s["t"] += dt


XML = '<mujoco><option timestep="{dt}"/><worldbody><body name="b"><freejoint/><geom type="sphere" size="0.05"/></body></worldbody></mujoco>'


def run(dt, rows, seconds=1.0, fields=None):
    m = mujoco.MjModel.from_xml_string(XML.format(dt=dt))
    d = mujoco.MjData(m)
    w = World(m, d, rows, fields=fields)
    for _ in range(int(round(seconds / dt))):
        mujoco.mj_step(m, d)
        w.step()
    return w


for dt in (0.002, 0.001):
    w = run(dt, [dict(name="a", type="TestTick"), dict(name="b", type="TestTick", every_s=0.0), dict(name="c", type="TestTick", every_s=0.02)])
    a, b, c = (w.behaviors[k].s for k in "abc")
    C.ok(f"dt {dt}: class default every_s 0.05 runs 20 times in 1 s, given 1 s in all", a["n"] == 20 and abs(a["t"] - 1.0) < 1e-9, a)
    C.ok(f"dt {dt}: every_s 0 runs every step", b["n"] == int(round(1 / dt)), b["n"])
    C.ok(f"dt {dt}: binding every_s 0.02 runs 50 times in 1 s", c["n"] == 50 and abs(c["t"] - 1.0) < 1e-9, c)
    C.ok(f"dt {dt}: describe gives every_s and the step count", w.describe()["behaviors"]["c"].get("every_s") == 0.02
         and w.describe()["behaviors"]["c"].get("every_steps") == steps_of(0.02, dt), w.describe()["behaviors"]["c"])
try:
    run(0.002, [dict(name="a", type="TestTick", every=10)], seconds=0.0)
    C.ok("the old step-count key 'every' is refused", False)
except BindingError as e:
    C.ok("the old step-count key 'every' is refused", "every_s" in str(e), str(e))

odd = {n: c.every_s for n, c in TYPES.items() if abs(c.every_s / 0.002 - round(c.every_s / 0.002)) > 1e-9}
C.ok(f"all {len(TYPES)} behaviour types: every_s is a whole number of 2 ms (and so 1 ms) steps", not odd, odd)
fl = {c.__name__: c.every_s for c in F.Field.__subclasses__()}
oddf = {n: v for n, v in fl.items() if abs(v / 0.002 - round(v / 0.002)) > 1e-9}
C.ok(f"all {len(fl)} field types: every_s is a whole number of 2 ms steps", not oddf and len(fl) >= 5, fl)
C.ok("steps_of: 0.05 s is 25 steps at 2 ms, 50 at 1 ms; 0 is 1 step", (steps_of(0.05, 0.002), steps_of(0.05, 0.001), steps_of(0.0, 0.001)) == (25, 50, 1))
for dt in (0.002, 0.001):
    w = run(dt, [], seconds=0.0, fields={"clock": {"start": "06:50"}})
    f = w.fields["clock"]
    C.ok(f"dt {dt}: a field's step count follows its every_s", f.every == steps_of(type(f).every_s, dt), (type(f).every_s, f.every))
C.done()
