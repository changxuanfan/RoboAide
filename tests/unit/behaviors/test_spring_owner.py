"""A behaviour that owns a joint's spring owns its dry friction too, and a bistable rocker's torque is checked against its role's band.

OPV B4: the oxygen concentrator's rocker was bound without its frictionloss port, so the joint kept the friction fitted for its role
(0.018 N m), as large as the snap torque: pushed past the middle it stopped wherever it was let go. BistableRocker, SpringReturnButton
and StopDetent now take their frictionloss binding from the spring's (bind_defaults). OPV B7: a rocker's torque at the hand's lever
(HAND_REACH x the rocker's reach) must lie in its role's press band (materials.ROLES); torque "band" derives it from the band's middle.
Run: .venv/bin/python tests/unit/behaviors/test_spring_owner.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import BindingError, World
from roboaide.behaviors.core import TYPES
from roboaide.physics.materials import HAND_REACH, ROLES
from tests.helpers import steps
from tests.unit.behaviors.rig import Check, build, push, q

C = Check("spring owners")

for name, cls in sorted(TYPES.items()):
    kinds = {r: p.kind for r, p in cls.outputs.items()}
    if kinds.get("spring") == "joint_spring" and kinds.get("frictionloss") == "joint_frictionloss":
        C.ok(f"{name}: an unbound frictionloss takes the spring's joint", cls.bind_defaults.get("frictionloss") == "spring")

# a rocker whose joint friction is as large as its snap torque (the fitted friction of B4), bound without the frictionloss port
XML = """
<body name="panel" pos="0 0 0.5"><geom class="nc" type="box" size=".04 .04 .01" mass="1"/>
  <body name="rocker" pos="0 0 .012"><joint name="rocker" type="hinge" axis="0 1 0" range="-0.105 0.105" damping="0.05" frictionloss="0.05"/><geom class="nc" type="box" size=".015 .01 .003" mass="0.01"/></body>
</body>
"""


def world(**params):
    return World(*build(XML), [dict(name="r", type="BistableRocker", bind=dict(joint="rocker", spring="rocker", damping="rocker"),
                                    params=dict(initial="off", **params))])


w = world(torque=0.05)
m, d = w.model, w.data
w.advance(steps(0.3, w.dt))
C.ok("joint friction is the behaviour's (1 % of the torque), not the model's 0.05", abs(m.dof_frictionloss[0] - 0.0005) < 1e-9, f"{m.dof_frictionloss[0]}")
push(w, "rocker", 0.09, 0.15)
w.advance(steps(0.4, w.dt))
C.ok("pushed past the middle it snaps to the far end and stays", abs(q(m, d, "rocker") - 0.105) < 0.01 and w.observables()["r.on"], f"q={q(m, d, 'rocker'):.3f}")

reach = (0.015 ** 2 + 0.003 ** 2) ** 0.5           # the farthest box corner from the axis
lo, hi, _ = ROLES["rocker"]["band"]
try:
    world(torque=0.3)
    C.ok("a torque that needs 22 N at a 15 mm rocker is a binding error", False)
except BindingError as e:
    C.ok("a torque that needs 22 N at a 15 mm rocker is a binding error", "band" in str(e), str(e)[:80])
wb = world(torque="band")
want = (lo + hi) / 2 * HAND_REACH * reach
C.ok("torque 'band' is the band's middle at the hand's lever", abs(wb.behaviors["r"].p["torque"] - want) < 0.002 * want + 1e-4,
     f"{wb.behaviors['r'].p['torque']:.4f} vs {want:.4f} N m")
wk = world(torque=0.08, role="knob")
C.ok("a role with a band in N m is checked against the torque itself (a twist head, 0.08 in 0.05-0.3 N m)", wk.behaviors["r"].p["torque"] == 0.08)
C.done()
