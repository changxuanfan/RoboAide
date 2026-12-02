"""Step responses of every G1 interface (room engine settings, level floor): commanded speeds are reached, speeds beyond the limit
are not, output saturates at its limit, the rated load at full extension does not drop. About 1-2 minutes.

    .venv/bin/python tests/robots/test_g1_dynamics.py
"""
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from tests.behaviors.rig import Check  # noqa: E402
from roboaide.robots.g1 import sdk  # noqa: E402
from tests.robots.rig_g1 import Sim, body_velocity  # noqa: E402


def main():
    c = Check("G1 step responses")
    # stand
    sim = Sim()
    ok = sim.run(3.0)
    c.ok("stand 3 s: does not fall, tilt < 3°, pelvis near 0.74", ok and sim.tilt() < 3 and abs(sim.drv.robot.pelvis_height() - 0.747) < 0.02, f"{sim.tilt():.2f}°, {sim.drv.robot.pelvis_height():.3f} m")
    # walk: 0.5 is reached; commands beyond the GR00T range are clipped
    for cmd, lo, hi in (((0.5, 0, 0), 0.42, 0.55), ((1.5, 0, 0), 0.42, 0.55), ((0, 0, 1.0), 0.44, 0.52)):     # the last two exceed the GR00T range ±0.5 and are clipped to 0.5
        sim = Sim()
        sim.run(1.0)
        r = sim.drv.base_velocity(*cmd, 10.0)
        sim.run(3.0)
        ok, got = body_velocity(sim, 3.0)
        val = got[2] if cmd[2] else got[0]
        c.ok(f"velocity command {cmd}: {r['status']}, measured within [{lo}, {hi}]", ok and lo <= val <= hi, f"{np.round(got, 3).tolist()}")
    # stops by itself when the duration is over
    sim = Sim()
    sim.run(1.0)
    sim.drv.base_velocity(0.4, 0, 0, 1.5)
    sim.run(4.0)
    ok, got = body_velocity(sim, 1.0)
    c.ok("SetVelocity stops by itself when its duration is over (< 0.03 m/s)", ok and abs(got[0]) < 0.03 and not sim.drv.busy(), np.round(got, 3).tolist())
    # squat
    sim.drv.joints("torso", [0.3, 0, 0, 0], 1.0)
    sim.run(3.0)
    c.ok("pelvis command 0.30: measured 0.28-0.32, does not fall", not sim.drv.robot.fallen and 0.28 <= sim.drv.robot.pelvis_height() <= 0.32, f"{sim.drv.robot.pelvis_height():.3f}")
    sim.drv.joints("torso", [0.74, 0, 0, 0], 1.0)
    sim.run(3.0)
    c.ok("standing back at 0.74: pelvis > 0.72", sim.drv.robot.pelvis_height() > 0.72, f"{sim.drv.robot.pelvis_height():.3f}")
    # arm step
    target = [-0.8, 0.4, 0.2, 0.9, 0.3, 0.2, -0.2]
    sim.drv.joints("arm_left", target, 1.0)
    sim.run(2.5)
    got = np.array([sim.d.qpos[sim.drv.robot.body_q[k]] for k in range(15, 22)])
    err = np.abs(got - target).max()
    c.ok("left arm step (GR00T upper body: target angles only, kp 100, kd 0.5, no gravity feed-forward): arrives, largest static error < 0.1 rad (static error recorded)", err < 0.1 and not sim.drv.busy(), f"{err:.4f}")
    sim.drv.gravity_ff = True
    sim.drv.joints("arm_left", [0, 0, 0, 0, 0, 0, 0], 1.0)
    sim.run(2.0)
    sim.drv.joints("arm_left", target, 1.0)
    sim.run(2.5)
    got = np.array([sim.d.qpos[sim.drv.robot.body_q[k]] for k in range(15, 22)])
    c.ok("the same step with the Driver's gravity feed-forward for the arm's own links (gravity_ff=True): error < 0.01 rad", np.abs(got - target).max() < 0.01, f"{np.abs(got - target).max():.4f}")
    sim.drv.gravity_ff = False
    # output saturation
    msg = sdk.LowCmd()                                              # insert a frame into rt/lowcmd: take over the left elbow and left wrist pitch directly
    for k in (18, 20):
        mc = msg.motor_cmd[k]
        mc.mode, mc.q, mc.kp, mc.kd, mc.tau = 1, float(sim.d.qpos[sim.drv.robot.body_q[k]]), 60.0, 1.5, 200.0
    sim.drv.robot.write_lowcmd(msg)
    sim.run(0.01)
    f = sim.d.actuator_force[sim.drv.robot.body_act]
    c.ok("feed-forward 200 N·m: elbow stops at 25, wrist pitch at 5", abs(f[18] - 25) < 1e-6 and abs(f[20] - 5) < 1e-6, f"{f[18]:.2f} / {f[20]:.2f}")
    hand = sdk.HandCmd()
    for i, cmd in enumerate(hand.motor_cmd):
        cmd.tau = 5.0 if i == 0 else -5.0
    sim.drv.dex3["left"].Write(hand)
    sim.run(0.004)
    f = sim.d.actuator_force[sim.drv.robot.hand_act["left"]]
    c.ok("Dex3 feed-forward 5 N·m: active output stops at 0.86 (thumb base) / 0.49", np.allclose(np.abs(f), [0.86] + [0.49] * 6, atol=1e-6), np.round(f, 3).tolist())
    # rated load 2 kg, one arm stretched forward horizontally
    def extra(spec):
        b = spec.body("left_wrist_yaw_link").add_body(name="payload", pos=[0.10, 0, 0])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.03], mass=2.0, contype=0, conaffinity=0)
    sim = Sim(extra)
    sim.run(1.0)
    sim.drv.joints("arm_left", [-1.57, 0, 0, 0, 0, 0, 0], 2.0)
    ok = sim.run(10.0)
    z = sim.d.xpos[sim.m.body("payload").id][2]
    sag = sim.d.qpos[sim.drv.robot.body_q[15]] + 1.57
    c.ok("2 kg in the left hand, arm stretched forward horizontally, standing 10 s: does not fall, shoulder sag < 0.15 rad", ok and sag < 0.15, f"sag {sag:.3f} rad, load height {z:.3f} m")
    c.done()


if __name__ == "__main__":
    main()
