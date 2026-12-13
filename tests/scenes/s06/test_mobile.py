"""S06 crib-mobile prototype (task cards remove-the-mobile, start-the-mobile; function spec mobile.clamp_latch, arm_detach, button,
rotation_state). The mobile is clamped on a crib prototype's fixed rail."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.s06.devices import crib, mobile
from tests.scenes.s06.devkit import Bench
from tests.unit.behaviors.rig import Check

C = Check("S06 crib-mobile prototype")
SEAT = (0.45, crib.W2, 0.8705)        # on the crib's fixed (rear) top rail, in the crib frame (crib at the origin)


def bench(run_s=None):
    cs, cf = crib.bindings("crib")
    ms, mf = mobile.bindings("mobile", seat_body="crib_frame", seat_pos=SEAT)
    if run_s:
        ms[1]["params"] = dict(run_s=run_s)
    w, a, c = crib.parts("crib", fixed=True)
    w2, a2, c2 = mobile.parts("mobile", pos=SEAT)
    b = Bench(w + w2, cs + ms, {**cf, **mf}, asset=a + a2, contact=c + c2,
              equality=mobile.equality("mobile", "crib_frame"))
    crib.set_state(b.m, b.d, "crib", rail_up=True, base_idx=2)
    b.run(1.0)
    return b


def press(b):
    b.joint_force = {"mobile_button": 4.0}
    b.run(0.25)
    b.joint_force = {}
    b.run(0.25)


R0 = {}


def grip(bb, bid, target, m):
    """A hand gripping the upright: PD on position (gravity carried) and on orientation (keeps the pose it was gripped in)."""
    if bid not in R0:
        R0[bid] = bb.d.xmat[bid].reshape(3, 3).copy()
    p, vel, w = bb.d.xpos[bid], bb.d.cvel[bid][3:], bb.d.cvel[bid][:3]
    R = bb.d.xmat[bid].reshape(3, 3)
    err = 0.5 * sum(np.cross(R[:, i], R0[bid][:, i]) for i in range(3))
    bb.point_force = [("mobile_base", bb.point("mobile_base", (0, 0, 0.25)), 300.0 * (np.asarray(target) - p) - 30.0 * vel + np.array([0, 0, 9.81 * m]))]
    return 20.0 * err - 1.0 * w


def hand_to(b, target, seconds):
    """A hand holding the mobile's upright and moving it to target."""
    bid = b.m.body("mobile_base").id
    m = b.m.body_subtreemass[bid]

    def each(bb):
        bb.body_torque = [("mobile_base", grip(bb, bid, target, m))]
    b.run(seconds, each)
    b.body_torque = []


b = bench()
p0 = b.d.xpos[b.m.body("mobile_base").id].copy()
b.run(2.0)
sag = float(np.linalg.norm(b.d.xpos[b.m.body("mobile_base").id] - p0))
C.ok("clamped on the rail: holds its arm out over the mattress (moves <= 1 mm in 2 s)", b.obs("mobile.clamped") and b.obs("mobile.on_crib") and sag <= 0.001,
     f"{1000 * sag:.2f} mm")
press(b)
b.run(3.0)
w = b.d.qvel[b.m.jnt_dofadr[b.m.joint("mobile_hanger").id]]
C.ok("button press: the hanger turns at about 0.6 rad/s (6 turns a minute) and the tune is on", b.obs("mobile.running") and 0.5 <= w <= 0.7, f"{w:.3f} rad/s")
press(b)
b.run(3.0)
w = b.d.qvel[b.m.jnt_dofadr[b.m.joint("mobile_hanger").id]]
C.ok("pressed again: stops", not b.obs("mobile.running") and abs(w) < 0.1, f"{w:.3f} rad/s")

# ---- removal
pc = b.d.xpos[b.m.body("mobile_base").id].copy()
hand_to(b, pc + (0, 0, 0.15), 1.5)
lift = b.d.xpos[b.m.body("mobile_base").id][2] - pc[2]
C.ok("negative: lifting with the clamp tight does not take it off (<= 3 mm), still clamped", lift <= 0.003 and b.obs("mobile.clamped"), f"{1000 * lift:.1f} mm")
b.point_force = []
b.run(0.5)
def hold_and_turn(b, where, knob_target, seconds=2.0):
    """One hand holds the mobile where it is, the other turns the clamp knob (an outside torque on the knob alone, up to 0.15 N m: the
    middle of the knob role's band 0.05-0.3 N m, whose friction floor is 0.06 N m)."""
    bid, jid = b.m.body("mobile_base").id, b.m.joint("mobile_knob").id
    m = b.m.body_subtreemass[bid]

    def each(bb):
        hold = grip(bb, bid, where, m)
        axis = bb.d.xmat[bb.m.body("mobile_knob_body").id].reshape(3, 3) @ bb.m.jnt_axis[jid]
        err = knob_target - bb.j("mobile_knob")
        tau = max(-0.15, min(0.15, 1.5 * err)) - 0.001 * bb.d.qvel[bb.m.jnt_dofadr[jid]]
        bb.body_torque = [("mobile_base", hold)] + ([("mobile_knob_body", axis * tau)] if abs(err) > math.radians(3) else [])
    b.run(seconds, each)
    b.body_torque = []


hold_and_turn(b, pc, math.radians(180))
C.ok("knob turned half a turn: loose, clamp released", not b.obs("mobile.knob_tight") and not b.obs("mobile.clamped"), f"knob {math.degrees(b.j('mobile_knob')):.0f} deg")
hand_to(b, pc + (0, 0, 0.15), 2.0)
C.ok("lifted off the rail: removed", b.obs("mobile.removed") and not b.obs("mobile.on_crib"))
hand_to(b, pc + (0, 0, 0.001), 2.5)
hold_and_turn(b, pc + (0, 0, 0.001), 0.0)
b.point_force = []
b.run(1.0)
C.ok("put back on the rail and tightened: clamped again", b.obs("mobile.clamped") and b.obs("mobile.on_crib"),
     f"seat distance {1000 * np.linalg.norm(b.d.xpos[b.m.body('mobile_base').id] - pc):.1f} mm")
b.run(2.0)
moved = float(np.linalg.norm(b.d.xpos[b.m.body("mobile_base").id] - pc))
C.ok("and holds there (<= 3 mm from where it was)", moved <= 0.003, f"{1000 * moved:.1f} mm")

# ---- auto stop (short run time for the test)
b = bench(run_s=5.0)
press(b)
b.run(6.0)
C.ok("the tune and the turning stop on their own after run_s", not b.obs("mobile.running"))
print(f"{'ok' if C.fail == 0 else 'FAILED'}: {C.fail} failed")
sys.exit(1 if C.fail else 0)
