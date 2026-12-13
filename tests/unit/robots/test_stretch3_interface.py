"""Stretch 3 common interface: result format, groups, and clear reasons for malformed input. Small model, about 20 seconds.

    .venv/bin/python tests/unit/robots/test_stretch3_interface.py
"""
import inspect
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import mujoco
import numpy as np

from roboaide.robots import stretch3
from tests.helpers import steps
from tests.unit.behaviors import rig
from tests.unit.robots import rig_stretch3

PFX = "robot/"
STATUSES = {"accepted", "clipped", "unsupported", "rejected"}       # rejected only for "cannot be done in the current state"


def fresh():
    m, d = rig_stretch3.scene()
    stretch3.place(m, d, PFX, (0, 0, 0))
    drv = stretch3.Driver(m, d, PFX)
    rig_stretch3.settle(m, d, drv, 0.3)
    return m, d, drv


def shape(r):
    return isinstance(r, dict) and set(r) == {"status", "reason", "applied"} and r["status"] in STATUSES and isinstance(r["reason"], str) and isinstance(r["applied"], dict)


def main():
    c = rig.Check("Stretch 3: common interface")
    sig = {name: list(inspect.signature(getattr(stretch3.Driver, name)).parameters) for name in
           ("__init__", "step", "capabilities", "state", "base_velocity", "joints", "gripper", "busy")}
    want = {"__init__": ["self", "model", "data", "prefix"], "step": ["self"], "capabilities": ["self"], "state": ["self"],
            "base_velocity": ["self", "vx", "vy", "wz", "duration"], "joints": ["self", "group", "positions", "duration"],
            "gripper": ["self", "side", "opening_m", "force_n"], "busy": ["self"]}
    c.ok("method and parameter names of Driver as in the common interface", sig == want, str({k: v for k, v in sig.items() if v != want[k]}))
    c.ok("build() can be called without arguments and returns an MjSpec", isinstance(stretch3.build(), mujoco.MjSpec))
    m, d, drv = fresh()
    st = drv.state()
    c.ok("state() has base (pos, yaw, vel, wz), joints (q, qd, tau, plus the raw value tau_raw), grippers, ee", {"base", "joints", "grippers", "ee"} <= set(st)
         and {"pos", "yaw", "vel", "wz"} <= set(st["base"]) and all(set(v) == {"q", "qd", "tau", "tau_raw"} for v in st["joints"].values())
         and "right" in st["grippers"] and "right" in st["ee"], str(sorted(st["joints"])))
    # force readings are 50 ms moving averages: the raw wheel torque changes every step, the average equals the mean of the raw values of the steps of the last 50 ms
    raws, n = [], steps(0.05, m.opt.timestep)
    for _ in range(n + 5):
        rig_stretch3.run(m, d, drv, m.opt.timestep)
        raws.append(drv.state()["joints"]["joint_lift"]["tau_raw"])
    st = drv.state()
    c.ok("forces in state() are 50 ms moving averages (tau = mean of tau_raw over the steps of the last 50 ms; grip force and effort percentages also have *_raw)", abs(st["joints"]["joint_lift"]["tau"] - float(np.mean(raws[-n:]))) < 1e-6
         and "force_n_raw" in st["grippers"]["right"] and st.get("smoothing_s") == 0.05, f"{st['joints']['joint_lift']['tau']:.4f} vs {float(np.mean(raws[-n:])):.4f}")

    cases = [
        ("base_velocity normal", lambda: drv.base_velocity(0.1, 0, 0, 0.5), "accepted", ""),
        ("base_velocity sideways (a differential base cannot)", lambda: drv.base_velocity(0.1, 0.2, 0, 0.5), "clipped", "sideways"),
        ("base_velocity too fast", lambda: drv.base_velocity(2.0, 0, 0, 0.5), "clipped", "limit"),
        ("joints group missing (arm_left)", lambda: drv.joints("arm_left", [0] * 7, 1.0), "unsupported", "has no"),
        ("joints group missing (hand_left)", lambda: drv.joints("hand_left", [0.05], 1.0), "unsupported", "has no"),
        ("joints out of range (lift 1.5 m)", lambda: drv.joints("torso", [1.5], None), "clipped", "outside the range"),
        ("joints duration too short", lambda: drv.joints("torso", [1.0], 0.5), "clipped", "cannot cover"),
        ("joints normal (lift 0.5 m, 3 s)", lambda: drv.joints("torso", [0.5], 3.0), "accepted", ""),
        ("joints head", lambda: drv.joints("head", [-1.0, -0.5], None), "accepted", ""),
        ("joints head tilt out of range", lambda: drv.joints("head", [0.0, 1.2], None), "clipped", "outside the range"),
        ("gripper left (missing)", lambda: drv.gripper("left", 0.05, 10), "unsupported", "only one"),
        ("gripper opening above the maximum", lambda: drv.gripper("right", 0.30, None), "clipped", "opening"),
        ("gripper negative opening", lambda: drv.gripper("right", -0.01, None), "clipped", "opening"),
        ("gripper force above the specified 33 N", lambda: drv.gripper("right", 0.0, 80.0), "clipped", "grip force"),
        ("gripper normal", lambda: drv.gripper("right", 0.06, 20.0), "accepted", ""),
    ]
    for label, fn, status, word in cases:
        r = fn()
        c.ok(f"{label} → {status}" + (f", the reason contains \"{word}\"" if word else ""), shape(r) and r["status"] == status and (word in r["reason"] if word else r["reason"] == ""),
             f"{r['status']}: {r['reason'][:70]}")
    # malformed input: raises ValueError with a clear message
    bad = [
        ("base_velocity NaN", lambda: drv.base_velocity(float("nan"), 0, 0, 1), "finite"),
        ("base_velocity negative duration", lambda: drv.base_velocity(0.1, 0, 0, -1), "negative"),
        ("base_velocity string", lambda: drv.base_velocity("fast", 0, 0, 1), "finite"),
        ("joints misspelt group name", lambda: drv.joints("arm", [0.1], 1.0), "unknown group"),
        ("joints wrong count", lambda: drv.joints("arm_right", [0.1, 0.0], 1.0), "4 joints"),
        ("joints wrong joint name", lambda: drv.joints("torso", {"joint_arm": 0.3}, 1.0), "has no joints"),
        ("joints inf", lambda: drv.joints("head", [math.inf, 0.0], None), "finite"),
        ("joints negative duration", lambda: drv.joints("head", [0.0, 0.0], -2.0), "negative"),
        ("joints positions not a sequence", lambda: drv.joints("head", 3.0, None), "list"),
        ("gripper misspelt side", lambda: drv.gripper("middle", 0.05, 10), "side"),
        ("gripper opening is None", lambda: drv.gripper("right", None, 10), "finite"),
    ]
    for label, fn, word in bad:
        c.raises(f"{label} → ValueError, the message contains \"{word}\"", fn, ValueError, (word,))
    # not possible in the state: with the emergency stop pressed base and lift are rejected, wrist and head work as usual (the manufacturer's emergency stop halts only the three stepper-driven parts)
    drv.native.set_runstop(True)
    r1, r2, r3 = drv.base_velocity(0.1, 0, 0, 0.5), drv.joints("torso", [0.6], None), drv.joints("head", [0.0, 0.0], None)
    c.ok("emergency stop pressed: base_velocity, torso → rejected (the reason contains \"emergency stop\"); head accepted as usual", r1["status"] == "rejected" and "emergency stop" in r1["reason"]
         and r2["status"] == "rejected" and r3["status"] == "accepted", f"{r1['status']}/{r2['status']}/{r3['status']}")
    drv.native.set_runstop(False)
    fq = m.jnt_qposadr[m.joint(PFX + "base_free").id]
    keep = d.qpos.copy()
    d.qpos[fq + 3:fq + 7] = [math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0]          # lying on its side
    mujoco.mj_forward(m, d)
    r1, r2 = drv.base_velocity(0.1, 0, 0, 0.5), drv.gripper("right", 0.05, None)
    c.ok("fallen (base on its side): base_velocity, gripper → rejected, the reason contains \"fallen\"", r1["status"] == "rejected" and r2["status"] == "rejected" and "fallen" in r1["reason"], r1["reason"])
    d.qpos[:] = keep
    mujoco.mj_forward(m, d)
    r = drv.joints("torso", [1.5], None)
    c.ok("applied of clipped holds the values actually used (lift 1.10)", abs(r["applied"]["positions"]["joint_lift"] - 1.10) < 1e-9)
    r = drv.base_velocity(0.1, 0.2, 0, 0.5)
    c.ok("sideways motion removed: applied has vy = 0, vx = 0.1", r["applied"]["vy"] == 0.0 and abs(r["applied"]["vx"] - 0.1) < 1e-9)
    # busy and duration: first wait for the commands above to finish. The gripper closes back to 0 (in the stowed posture open
    # pads rub the mast, so the lift moving down gets dragged and triggers contact protection - a real contact)
    drv.native.end_of_arm.move_to("stretch_gripper", 0)
    t0 = d.time
    while drv.busy() and d.time - t0 < 20:
        rig_stretch3.run(m, d, drv, 0.1)
    c.ok("the commands above all finish (busy() back to false)", not drv.busy(), f"{d.time - t0:.1f} s")
    drv.base_velocity(0.2, 0, 0, 1.0)
    c.ok("busy() is true after base_velocity", drv.busy())
    rig_stretch3.run(m, d, drv, 4.0)
    c.ok("stops by itself when the duration is over (decelerating to 0), busy() back to false", not drv.busy() and abs(drv.state()["base"]["vel"][0]) < 1e-3, f"{drv.state()['base']['vel'][0]:.4f}")
    drv.joints("torso", [0.8], 4.0)
    t0 = d.time
    while drv.busy() and d.time - t0 < 10:
        rig_stretch3.run(m, d, drv, 0.02)
    dt = d.time - t0
    c.ok("joints(torso, [0.8], 4.0): completes in the duration (4 s ± 0.1) and arrives", abs(dt - 4.0) < 0.1 and abs(drv.state()["joints"]["joint_lift"]["q"] - 0.8) < 1e-3, f"{dt:.2f} s, lift {drv.state()['joints']['joint_lift']['q']:.4f}, contact events {drv.native.lift.status['guarded_event']}, effort {drv.native.lift.status.get('guard_effort_pct')}")
    caps = drv.capabilities()
    c.ok("capabilities() has the joints of each group, the cameras and the output limits", caps["groups"]["torso"] == ["joint_lift"] and caps["model"]["force_max_n"]["lift"] == 330.0 and len(caps["cameras_detail"]) == 5)
    c.done()


if __name__ == "__main__":
    main()
