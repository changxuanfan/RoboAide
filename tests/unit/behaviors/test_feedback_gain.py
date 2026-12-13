"""Feedback laws on joints stay stable at their sample rate: every behaviour type that computes a joint torque from the joint's own speed or
position (Behavior.feedback) is driven on its asset for 2 s at the room's 1 ms step, and the joint's speed must stay finite and must not
flip sign step after step (the signature of a sampled gain past g T / M = 2). stable_gain caps each gain by the joint's live effective
inertia; the crib mobile's hanger (a few grams) is the case that needs it. Negative: the bare hanger (its geared role's motor armature
taken off) run with the uncapped law must oscillate, so the check above can fail.
Run: .venv/bin/python tests/unit/behaviors/test_feedback_gain.py"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import benchmark.s06.devices  # noqa: F401  registers the S06 behaviour types
from benchmark.s03 import bindings
from benchmark.s06.devices import crib, mobile
from roboaide.behaviors import World, core
from roboaide.behaviors.library import laundry_and_plants
from roboaide.physics.asset import Asset
from tests.helpers import steps
from tests.unit.behaviors.rig import Check, build, push

C = Check("feedback gains within the joint's sampled stability limit")
FLIPS_MAX = 6      # sign changes of the joint speed allowed in the 2 s window (a washer's tumble reverses about once a second)


def record(w, joint, seconds=2.0):
    """The joint's speed at every step for seconds."""
    m, d = w.model, w.data
    v = m.jnt_dofadr[m.joint(joint).id]
    out = np.empty(steps(seconds, m.opt.timestep))
    for i in range(len(out)):
        w.advance(1)
        out[i] = d.qvel[v]
    return out


def flips(v):
    """Sign changes of the speed, counting only samples above 1 % of its peak (rest jitter is not an oscillation)."""
    big = v[np.abs(v) > 0.01 * max(np.abs(v).max(), 1e-9)]
    return int((np.diff(np.sign(big)) != 0).sum())


def check(label, v, lo=None):
    C.ok(f"{label}: finite over 2 s at 1 ms", bool(np.isfinite(v).all()), f"{len(v)} steps")
    C.ok(f"{label}: no sign-flipping oscillation (<= {FLIPS_MAX} sign changes)", flips(v) <= FLIPS_MAX, f"{flips(v)} sign changes")
    if lo is not None:
        C.ok(f"{label}: turns (|speed| reaches {lo})", float(np.abs(v).max()) >= lo, f"max {np.abs(v).max():.3f}")


C.ok("stable_gain: a gain under the cap is unchanged", core.stable_gain(0.01, 1.0, 0.01) == 0.01)
C.ok("stable_gain: a gain over the cap is cut to alpha M / T", abs(core.stable_gain(500.0, 1.0, 0.01) - core.FEEDBACK_ALPHA / 0.01) < 1e-12)
C.ok("stable_gain: order 2 caps at alpha M / T^2", abs(core.stable_gain(1e9, 1.0, 0.01, order=2) - core.FEEDBACK_ALPHA / 1e-4) < 1e-6)
C.ok("stable_gain: no inertia (joint not bound): gain unchanged", core.stable_gain(7.0, None, 0.01) == 7.0)
C.ok("the room step is 1 ms", abs(build("")[0].opt.timestep - 0.001) < 1e-12)

# S06Mobile: the speed loop on the crib mobile's hanger
SEAT = (0.45, crib.W2, 0.8705)        # on the crib's fixed top rail, as in tests/scenes/s06/test_mobile.py


def mobile_world():
    from tests.scenes.s06.devkit import Bench
    cs, cf = crib.bindings("crib")
    ms, mf = mobile.bindings("mobile", seat_body="crib_frame", seat_pos=SEAT)
    w1, a1, c1 = crib.parts("crib", fixed=True)
    w2, a2, c2 = mobile.parts("mobile", pos=SEAT)
    b = Bench(w1 + w2, cs + ms, {**cf, **mf}, asset=a1 + a2, contact=c1 + c2, equality=mobile.equality("mobile", "crib_frame"))
    crib.set_state(b.m, b.d, "crib", rail_up=True, base_idx=2)
    b.run(1.0)
    b.joint_force = {"mobile_button": 4.0}
    b.run(0.3)
    b.joint_force = {}
    return b.w


w = mobile_world()
C.ok("mobile: the press starts it", w.behaviors["mobile"].s["running"])
check("S06Mobile (hanger speed loop)", record(w, "mobile_hanger"), lo=0.3)
real = mobile.stable_gain
mobile.stable_gain = lambda g, *a, **k: g                            # the uncapped law (bare hanger: g T / M of about 75)
try:
    w = mobile_world()
    # The geared role gives the hanger a motor armature (materials.ROLES["geared"]): with it, g T / M is about 0.5 and the uncapped law
    # is stable on its own. Without it (the bare hanger, a few grams) g T / M is about 75.
    w.model.dof_armature[w.model.jnt_dofadr[w.model.joint("mobile_hanger").id]] = 0.0
    C.ok("negative: the uncapped speed loop on the bare hanger oscillates", flips(record(w, "mobile_hanger")) > 50)
finally:
    mobile.stable_gain = real

# OnOffAppliance: the bath fan's speed loop on the exhaust fan asset (switched on by a rocker that starts on)
a = Asset("exhaust_fan")
rocker = ('<body name="sw" pos="1 0 1"><joint name="sw" type="hinge" axis="0 1 0" range="-6 6" damping="0.05"/>'
          '<geom class="nc" type="box" size=".003 .01 .015" mass="0.01"/></body>')
m, d = build(a.body_xml(pos=(0, 0, 1), fixed=True, prefix="bath_fan") + rocker, angle="degree", asset=a.asset_xml, contact=a.contact_xml())
w = World(m, d, [dict(name="sw", type="BistableRocker", bind=dict(joint="sw", spring="sw", damping="sw"), params=dict(initial="on")),
                 dict(name="bath_fan", type="OnOffAppliance", bind=dict(switch=["sw.on"], spin_force="bath_fan_blades", spin_vel="bath_fan_blades"),
                      params=dict(rpm=1500.0, watts=8.0, gain=0.005, torque_max=0.05))])
w.advance(steps(0.1, m.opt.timestep))
C.ok("fan: on", w.behaviors["bath_fan"].s.get("on"))
check("OnOffAppliance (fan speed loop)", record(w, "bath_fan_blades"), lo=1.0)

# FrontWasher: the drum's speed loop on the front-load washer, started from its keys (bench time running 20 x)
P = "bal_washer"
a = Asset("washer_front_load")
m, d = build(a.body_xml(pos=(0, 0, 0), fixed=True, prefix=P), angle="degree", asset=a.asset_xml, contact=a.contact_xml())
frames = {f"{P}_{fn}": fr for fn in a.meta.get("frames", {}) if (fr := bindings._frame(m, P, "washer_front_load", fn))}
w = World(m, d, laundry_and_plants.bindings_washer(P, tap=None, names=laundry_and_plants.NAMES_S03, geom=laundry_and_plants.WASHER_S03, speed=20.0), frames=frames,
          fields={"liquid": {}, "heat": {}})
key = lambda k: f"{P}_{laundry_and_plants.NAMES_S03[k]}"
w.advance(300)
for k in ("btn_power", "btn_start"):
    push(w, key(k), 20.0, 0.4)
    w.advance(300)
drum = m.jnt_dofadr[m.joint(key("drum")).id]
for _ in range(steps(6.0, m.opt.timestep)):                     # until the tumble starts
    w.advance(1)
    if abs(d.qvel[drum]) > 0.5:
        break
C.ok("washer: started and the drum turns", w.behaviors["washer"].s["running"] and abs(d.qvel[drum]) > 0.5, w.behaviors["washer"].s["phase"])
check("FrontWasher (drum motor)", record(w, key("drum")), lo=1.0)

C.done()
