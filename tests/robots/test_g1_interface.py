"""G1 interface: the configuration is "Unitree G1 + GR00T Decoupled WBC; at start-up MotionSwitcher releases the Unitree built-in
locomotion control, after which motor commands go through rt/lowcmd".
Checks the result format of the common interface, range clipping, unsupported, the reasons for malformed input; the low-level message
fields (per the official Basic Services Interface); the GR00T command interface and ranges; what is kept and what is not supported in
the Unitree LocoClient compatibility layer; start-up and shutdown in the standard stance; odometry not available; the policy controls
15 joints. Simulates only a few steps, a dozen seconds or so.

    .venv/bin/python tests/robots/test_g1_interface.py
"""
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from tests.behaviors.rig import Check  # noqa: E402
from roboaide.robots.g1 import Driver, standalone, sdk  # noqa: E402

STATUSES = {"accepted", "clipped", "unsupported", "rejected"}


def run(m, d, drv, seconds):
    for _ in range(int(seconds / m.opt.timestep)):
        drv.step()
        mujoco.mj_step(m, d)


def fmt(r):
    return isinstance(r, dict) and set(r) == {"status", "reason", "applied"} and r["status"] in STATUSES


def main():
    c = Check("G1 interface (GR00T, built-in locomotion control released, through rt/lowcmd)")
    m, d = standalone()
    drv = Driver(m, d)
    r0 = drv.place()
    c.ok("place(): standard stance, GR00T takes over", fmt(r0) and r0["status"] == "accepted" and drv.robot.mode == sdk.ACTIVE, r0)
    run(m, d, drv, 0.5)

    # capability card
    cap = drv.capabilities()
    c.ok("the capability card starts with the configuration: G1 + GR00T Decoupled WBC, through rt/lowcmd after releasing the built-in locomotion control, its functions not provided", list(cap)[0] == "config" and "GR00T Decoupled WBC" in cap["config"]
         and "rt/lowcmd" in cap["config"] and "release" in cap["config"] and "not provided" in cap["config"])
    c.ok("capability card: entries for activate, deactivate, emergency stop and releasing the built-in locomotion control", set(cap["controller"]["entry_points"]) == {"activate", "deactivate", "emergency_stop", "release_internal"})
    import onnxruntime as ort
    from roboaide.robots.g1.locomotion import GROOT_DIR
    outs = [ort.InferenceSession(os.path.join(GROOT_DIR, "policy", f), providers=["CPUExecutionProvider"]).get_outputs()[0].shape[1]
            for f in ("GR00T-WholeBodyControl-Balance.onnx", "GR00T-WholeBodyControl-Walk.onnx")]
    c.ok("both policy files we use output 15 values (12 legs + 3 waist, the waist belongs to the lower-body policy), stated in the capability card", outs == [15, 15] and "15" in cap["controller"]["actions"] and "waist belongs to the lower-body policy" in cap["controller"]["actions"], outs)
    c.ok("MotionSwitcher: CheckMode finds no active mode, ReleaseMode returns 0", drv.robot.motion_switcher.CheckMode() == (0, dict(form="", name="")) and drv.robot.motion_switcher.ReleaseMode() == 0)
    cmds = cap["controller"]["commands"]
    c.ok("capability card: GR00T command interface navigate_cmd / base_height_command / torso_orientation_rpy / target_upper_body_pose, marked vendor_source",
         {"navigate_cmd", "base_height_command", "torso_orientation_rpy", "target_upper_body_pose"} <= set(cmds) and cap["controller"]["status"] == "vendor_source")
    c.ok("capability card: navigation range ±0.5 m/s, ±0.5 rad/s (GR00T keyboard_navigation_policy.py)", cmds["navigate_cmd"]["range"] == dict(vx=[-0.5, 0.5], vy=[-0.5, 0.5], wz=[-0.5, 0.5])
         and "keyboard_navigation_policy.py" in cmds["navigate_cmd"]["source"])
    c.ok("capability card: the compatibility layer lists what is kept and what is not supported", set(cap["native"]["unitree_compat"]["kept"]) >= {"SetVelocity", "Move", "StopMove", "Damp", "ZeroTorque", "StandUp"}
         and "Squat" in cap["native"]["unitree_compat"]["unsupported"] and "Unitree's calling conventions" in cap["native"]["unitree_compat"]["note"])
    c.ok("capability card: body odometry is given as base.odom and said to be exact here, the source of base stated; taking over and handing over require the standard stance", "base.odom" in cap["sensors"]["odometry"] and "standard stance" in cap["controller"]["startup_shutdown"]
         and "standard stance" in cap["safety"]["handover"])
    c.ok("capability card: six groups, head is unsupported; cameras, lidar and pressure points present", set(cap["groups"]) == {"arm_left", "arm_right", "torso", "head", "hand_left", "hand_right"}
         and cap["groups"]["head"].startswith("unsupported") and set(cap["sensors"]["cameras"]) == {"head_rgb", "head_depth"} and cap["gripper"]["pressure_points"]["count_per_hand"] == 9)
    st = drv.state()
    c.ok("state: base, joints, grippers, ee; base labelled \"not available in this configuration of the real robot, the simulation gives ground truth\"; controller state active", {"base", "joints", "grippers", "ee"} <= set(st) and len(st["joints"]) == 43
         and "not available" in st["base"]["source"] and "ground truth" in st["base"]["source"] and st["controller"]["mode"] == "active")

    # common interface
    r = drv.base_velocity(0.3, 0.0, 0.0, 1.0)
    c.ok("base_velocity within range: accepted", fmt(r) and r["status"] == "accepted" and r["applied"]["vx"] == 0.3, r)
    r = drv.base_velocity(3.0, -2.0, 5.0, 1.0)
    c.ok("base_velocity beyond the GR00T range: clipped to ±0.5, the reason gives the source", fmt(r) and r["status"] == "clipped" and r["applied"]["vx"] == 0.5 and r["applied"]["vy"] == -0.5
         and r["applied"]["wz"] == 0.5 and "keyboard_navigation_policy" in r["reason"], r)
    drv.base_velocity(0, 0, 0, 0)
    r = drv.joints("head", [0.1, 0.2], 1.0)
    c.ok("head group: unsupported", fmt(r) and r["status"] == "unsupported", r)
    r = drv.joints("arm_left", [0, 0, 0, 5.0, 0, 0, 0], 1.0)
    c.ok("arm beyond the joint range: clipped, elbow clipped to 2.0944; gains GR00T's kp 100, kd 0.5", fmt(r) and r["status"] == "clipped" and abs(r["applied"]["positions"][3] - 2.0944) < 1e-3
         and r["applied"]["kp"] == 100.0, r["reason"])
    r = drv.joints("arm_right", [0, 0, 0, 1.0, 0, 0, 0], 0.0)
    c.ok("duration 0: as fast as the maximum joint speed of the official URDF allows", fmt(r) and r["status"] == "accepted" and r["applied"]["duration"] > 0, r["applied"])
    r = drv.joints("torso", [0.1, 0, 3.0, 0], 1.0)
    c.ok("torso out of range: clipped, pelvis height to the lower limit, pitch to the upper limit", fmt(r) and r["status"] == "clipped" and r["applied"]["positions"][0] == sdk.HEIGHT_RANGE[0]
         and r["applied"]["positions"][2] == sdk.RPY_RANGE["pitch"][1], r["reason"])
    drv.joints("torso", [0.74, 0, 0, 0], 0.5)
    r = drv.joints("hand_left", [0, 2.0, 0, 0, 0, 0, 0], 0.0)
    c.ok("hand out of range: clipped", fmt(r) and r["status"] == "clipped" and abs(r["applied"]["positions"][1] - 1.0472) < 1e-3, r["reason"])
    r = drv.gripper("right", 0.2, 100.0)
    top = float(drv.gspec["g1"]["grip_force_n"][1])
    c.ok(f"gripper out of range: clipped, opening to 56 mm, grip force to the spec sheet limit {top} N", fmt(r) and r["status"] == "clipped" and r["applied"]["opening_m"] == 0.056 and r["applied"]["force_n"] == top, r["reason"])
    c.raises("non-finite number: ValueError says so", lambda: drv.base_velocity(float("nan"), 0, 0, 1), ValueError, ("non-finite",))
    c.raises("wrong length: ValueError says so", lambda: drv.joints("arm_left", [0, 0, 0], 1), ValueError, ("needs 7 numbers",))
    c.raises("unknown group: ValueError lists the available groups", lambda: drv.joints("leg", [0], 1), ValueError, ("unknown group", "arm_left"))
    c.raises("unknown hand: ValueError", lambda: drv.gripper("middle", 0.02, 1), ValueError, ("left",))
    c.raises("negative duration: ValueError", lambda: drv.base_velocity(0.1, 0, 0, -1), ValueError, ("negative",))

    # low-level messages (official Basic Services Interface)
    msg = sdk.LowCmd()
    c.ok("LowCmd_: mode_pr 0, mode_machine 5 (29 DoF), 35 motor slots, crc", msg.mode_pr == 0 and msg.mode_machine == 5 and len(msg.motor_cmd) == 35 and hasattr(msg, "crc")
         and {"mode", "q", "dq", "tau", "kp", "kd"} <= set(vars(msg.motor_cmd[0])))
    ls = drv.robot.read_lowstate()
    c.ok("LowState_: tick, imu_state (quaternion, gyroscope, accelerometer, rpy), motor_state 35 (q, dq, ddq, tau_est, temperature, vol), wireless_remote 40",
         {"tick", "imu_state", "motor_state", "wireless_remote"} <= set(ls) and len(ls["motor_state"]) == 35 and len(ls["wireless_remote"]) == 40
         and set(ls["imu_state"]) == {"quaternion", "gyroscope", "accelerometer", "rpy"} and set(ls["motor_state"][0]) == {"q", "dq", "ddq", "tau_est", "temperature", "vol"})
    bad = sdk.LowCmd()
    bad.mode_machine = 4
    c.raises("rt/lowcmd: mode_machine not 5 → ValueError", lambda: drv.robot.write_lowcmd(bad), ValueError, ("mode_machine",))
    ab = sdk.LowCmd()
    ab.mode_pr = 1
    c.ok("rt/lowcmd: mode_pr 1 (AB) not modelled → 3205", drv.robot.write_lowcmd(ab) == sdk.ERR_REJECTED and "AB" in drv.loco.last_reason)
    neg = sdk.LowCmd()
    neg.motor_cmd[20].kp = -1.0
    c.raises("rt/lowcmd: negative kp → ValueError", lambda: drv.robot.write_lowcmd(neg), ValueError, ("negative",))
    hs = drv.dex3["left"].Read()
    c.ok("HandState_: motor_state 7, imu_state, press_sensor_state 9 (PressSensorState_ pressure 12, temperature 12), power_v, power_a",
         set(hs) == {"motor_state", "imu_state", "press_sensor_state", "power_v", "power_a"} and len(hs["motor_state"]) == 7 and len(hs["press_sensor_state"]) == 9
         and all(len(p["pressure"]) == 12 and len(p["temperature"]) == 12 for p in hs["press_sensor_state"]))
    c.ok("mode of HandCmd_: RIS_Mode encoding id | status<<4 | timeout<<7", sdk.ris_mode(3) == 0x13 and sdk.ris_mode(6, 1, 1) == 0x96)
    code, odo = drv.odom.Read()
    c.ok("odometry rt/odommodestate: not available (3205, the reason gives the official source and the GR00T real-robot branch setting it to zero)", code == sdk.ERR_REJECTED and odo is None and "development" in drv.loco.last_reason and "zero" in drv.loco.last_reason)
    c.ok("rt/arm_sdk weighted mixing: a function of the built-in locomotion control, 3205 unsupported", drv.arm_sdk.Write(sdk.LowCmd()) == sdk.ERR_REJECTED and "built-in locomotion control is not present" in drv.loco.last_reason)

    # GR00T command interface
    G = drv.groot
    st0, why, ap = G.navigate_cmd(0.2, 0.1, 0.3)
    c.ok("GrootWbc.navigate_cmd: valid for 1 s by default (teleoperation timeout)", st0 == "accepted" and ap["duration"] == sdk.NAV_TIMEOUT_S == 1.0)
    run(m, d, drv, 1.2)
    c.ok("no new navigation command after 1 s: back to zero", G.state()["navigate_cmd"] == [0.0, 0.0, 0.0])
    st1, _, ap = G.set_base_height(0.5, 0.5)
    st2, _, ap2 = G.set_torso_rpy(0.0, 0.3, 0.0, 0.5)
    c.ok("GrootWbc.set_base_height / set_torso_rpy: accepted", st1 == "accepted" and ap["height"] == 0.5 and st2 == "accepted" and ap2["pitch"] == 0.3)
    run(m, d, drv, 1.0)
    G.set_posture(0.74, [0, 0, 0], 0.5)
    run(m, d, drv, 1.5)

    # compatibility layer: kept
    L = drv.loco
    c.ok("SetVelocity out of range: returns 0 (official: clipped automatically), last_status clipped", L.SetVelocity(2.0, 0, 0) == 0 and L.last_status == "clipped" and L.last_applied["vx"] == 0.5
         and L.last_applied["duration"] == 1.0)
    c.ok("Move with three arguments: valid for only 1 s by default", L.Move(0.1, 0, 0) == 0 and L.last_applied["duration"] == 1.0)
    c.ok("Move with four arguments, continous_move=True: valid indefinitely (864000 s)", L.Move(0.1, 0, 0, True) == 0 and L.last_applied["duration"] == 864000.0)
    c.ok("after SwitchMoveMode(True), three-argument Move is valid indefinitely too", L.SwitchMoveMode(True) == 0 and L.Move(0.1, 0, 0) == 0 and L.last_applied["duration"] == 864000.0)
    L.SwitchMoveMode(False)
    c.ok("StopMove: velocity to zero", L.StopMove() == 0 and L.last_applied["vx"] == 0.0)
    run(m, d, drv, 1.5)
    c.ok("SetFsmId(1), the synonym of Damp, is in the kept list", "SetFsmId(1)" in L.KEPT)
    c.ok("StandUp (GR00T already running): stands back at 0.74, returns 0", L.StandUp() == 0)
    # compatibility layer: not supported
    for name, call in (("GetFsmId", lambda: L.GetFsmId()[0]), ("GetFsmMode", lambda: L.GetFsmMode()[0]), ("SwitchToUserCtrl", L.SwitchToUserCtrl), ("Start", L.Start), ("Squat", L.Squat), ("Sit", L.Sit), ("BalanceStand", L.BalanceStand), ("ContinuousGait", lambda: L.ContinuousGait(True)),
                       ("SetSpeedMode(3)", lambda: L.SetSpeedMode(3)), ("SwitchToInternalCtrl", lambda: L.SwitchToInternalCtrl("WALKRUN")),
                       ("SetStandHeight", lambda: L.SetStandHeight(0.5)), ("HighStand", L.HighStand), ("WaveHand", L.WaveHand),
                       ("SetFsmId(702) lie down / get up", lambda: L.SetFsmId(702)), ("SetFsmId(801) run", lambda: L.SetFsmId(801)), ("SetFsmId(706) balanced squat", lambda: L.SetFsmId(706)),
                       ("SetFsmId(550001) dance", lambda: L.SetFsmId(550001))):
        code = call()
        c.ok(f"{name}: 3205 unsupported, reason \"the built-in locomotion control is not present\"", code == sdk.ERR_REJECTED and L.last_status == "unsupported" and "built-in locomotion control is not present" in L.last_reason, L.last_reason[:60])
    c.ok("SetSpeedMode(7): parameter error 3204", L.SetSpeedMode(7) == sdk.ERR_PARAM)
    c.ok("SetFsmId(99): invalid id 7302", L.SetFsmId(99) == sdk.ERR_FSM)

    # restrictions while moving; leaving and taking over again must be in the standard stance
    drv.base_velocity(0.4, 0, 0, 3.0)
    run(m, d, drv, 1.5)
    c.ok("moving (the robot is walking)", drv.robot.moving())
    c.ok("ZeroTorque while moving: 3205 rejected (official: only damping can be entered at any time)", L.ZeroTorque() == sdk.ERR_REJECTED and "while moving" in L.last_reason)
    drv.base_velocity(0, 0, 0, 0)
    drv.joints("torso", [0.4, 0, 0, 0], 0.5)
    run(m, d, drv, 2.0)
    G.deactivate()                                               # no run given: the simulation does not advance, still squatting
    c.ok("deactivate while squatting: not in the standard stance, rejected, the controller keeps running", drv.robot.mode == sdk.ACTIVE)
    r = drv.shutdown(lambda s: run(m, d, drv, s))
    c.ok("shutdown: back to the standard stance first, then hands over control (the lower body holds its joint angles)", fmt(r) and r["status"] == "accepted" and drv.robot.mode == sdk.HOLD, r)
    r = drv.base_velocity(0.2, 0, 0, 1)
    c.ok("base_velocity after handing over control: rejected, the reason says GR00T is not running", fmt(r) and r["status"] == "rejected" and "not running" in r["reason"], r["reason"])
    st, why, _ = G.activate()
    c.ok("taking over again from the standard stance: accepted", st == "accepted" and drv.robot.mode == sdk.ACTIVE, why)

    # emergency stop, fallen
    st, why, _ = G.emergency_stop()
    c.ok("GrootWbc.emergency_stop: accepted, damping", st == "accepted" and drv.robot.mode == sdk.DAMP)
    run(m, d, drv, 3.0)
    c.ok("after Damp the robot collapses (pelvis < 0.5 m)", drv.robot.pelvis_height() < 0.5, f"pelvis {drv.robot.pelvis_height():.3f} m, judged fallen {drv.robot.fallen}")
    r = drv.base_velocity(0.3, 0, 0, 1)
    c.ok("base_velocity after collapsing: rejected", fmt(r) and r["status"] == "rejected", r["reason"])
    c.ok("StandUp after collapsing: 7301, saying GR00T does not get up by itself", L.StandUp() == sdk.ERR_STATE and ("get up" in L.last_reason or "stand-up" in L.last_reason), L.last_reason)
    st, why, _ = G.activate()
    c.ok("activate after collapsing: rejected (not in the standard stance, or fallen)", st == "rejected", why)
    c.ok("busy() is False after collapsing", drv.busy() is False)
    c.done()


if __name__ == "__main__":
    main()
