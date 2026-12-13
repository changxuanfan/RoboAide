"""The per-step reading paths that skip work against the plain ones, every step while the robot moves (arm, gripper, base):
Robot._raw (TIAGo++ and RB-Y1: joint torques read in one indexed read) against the per-joint reads; Stretch's _force_raw against
_force_readings(_state_raw()) (same keys in the same order, same values); TIAGo++'s hand force range, written only when the limit
changes, equals the limit at every step, also across an emergency stop and its release.
Run: .venv/bin/python tests/unit/robots/test_reading_paths.py"""
import os
import sys
import warnings

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.physics import model as world
from roboaide.robots import interface

FAIL = 0


def check(name, ok, detail=""):
    global FAIL
    FAIL += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  [{detail}]", flush=True)


def scene(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = mujoco.MjSpec.from_string(world.HEAD + '<worldbody><geom name="floor" type="plane" size="20 20 .1" friction="0.5 0.005 0.0001"/>'
                                         '</worldbody></mujoco>')
        interface.attach(spec, name, prefix="robot/")
        model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rob = interface.Robot(name, model, data, prefix="robot/")
    rob.place(0.0, 0.0, 0.0)
    mujoco.mj_forward(model, data)
    return model, data, rob


def ref_joints(rob):
    """The joint torques as the per-joint reads gave them."""
    d, drv, out = rob.d, rob.driver, {}
    if rob.name == "tiago_dual":
        for G in drv.groups.values():
            for i, n in enumerate(G["names"]):
                out[("joints", n)] = float(d.actuator_force[G["act"][i]])
    else:
        for n in drv.jid:
            out[("joints", n)] = float(d.qfrc_actuator[drv.vadr[n]])
        for k, w in zip(("left_wheel", "right_wheel"), drv.wheel_v):
            out[("joints", k)] = float(d.qfrc_actuator[w])
    return out


def same(a, b):
    if list(a) != list(b):
        return False
    return all(np.array_equal(np.asarray(a[k]), np.asarray(b[k]), equal_nan=True) for k in a)


def drive(rob):
    arm = (rob.capabilities().get("groups") or {}).get("arm_right") or []
    arm = arm.get("joints", []) if isinstance(arm, dict) else arm
    names = {rob.m.joint(j).name for j in range(rob.m.njnt)}
    q = [float(rob.d.qpos[rob.m.jnt_qposadr[rob.m.joint("robot/" + n).id]]) + 0.15 if "robot/" + n in names else 0.1 for n in arm]   # Stretch's
    # telescoping arm is a sum of four joints: 0.1 m out
    r = rob.joints("arm_right", q, 1.0)
    print(f"  {rob.name}: arm_right {len(arm)} joints, {str(r)[:90]}")
    rob.gripper("right", 0.0, 20.0)
    rob.base_velocity(0.1, 0.0, 0.2, 1.0)


for name in ("tiago_dual", "rby1a", "stretch3"):
    m, d, rob = scene(name)
    drive(rob)
    bad, n = 0, int(round(1.5 / m.opt.timestep))
    for k in range(n):
        if name == "tiago_dual" and k == n // 2:
            rob.driver.emergency_stop(True)
        if name == "tiago_dual" and k == n // 2 + 50:
            rob.driver.emergency_stop(False)
        rob.step()
        mujoco.mj_step(m, d)
        if name == "stretch3":
            drv = rob.driver
            bad += not same(drv._force_raw(), drv._force_readings(drv._state_raw()))
        else:
            raw = rob._raw()
            ref = ref_joints(rob)
            bad += not (list(raw)[:len(ref)] == list(ref) and all(raw[key] == ref[key] for key in ref))
        if name == "tiago_dual" and not rob.driver.estopped:
            for g in ("hand_left", "hand_right"):
                G = rob.driver.groups[g]
                lim = rob.driver.current_limit[g.split("_")[1]].force_limit()
                fr = m.actuator_forcerange[G["act"]]
                bad += not (np.all(fr[:, 0] == -lim) and np.all(fr[:, 1] == lim))
    check(f"{name}: the fast reading path equals the plain one at all {n} steps" + (" (estop and release included)" if name == "tiago_dual" else ""),
          bad == 0, f"{bad} differing steps")
sys.exit(1 if FAIL else 0)
