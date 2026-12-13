"""Step responses and malformed input of the RB-Y1 interface (common interface + rby1-sdk semantics).
Commanded speeds are reached, speeds beyond the limit are not, output saturates at its limit, malformed input gets a clear reason.

    MUJOCO_GL=egl .venv/bin/python tests/unit/robots/test_rby1a_interface.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import mujoco
import numpy as np

from roboaide.robots import rby1a
from roboaide.robots.rby1a import patch
from tests.unit.behaviors.rig import Check
from tests.unit.robots import rig_rby1a

P = rig_rby1a.PREFIX


def mean_after(m, d, drv, seconds, fn, settle, until=1e9):
    vals = []
    for k in range(int(round(seconds / m.opt.timestep))):
        drv.step()
        mujoco.mj_step(m, d)
        if settle <= d.time <= until:
            vals.append(fn())
    return float(np.mean(vals)) if vals else float("nan")


def base_tests(c):
    m, d, drv = rig_rby1a.scene()
    rig_rby1a.run(m, d, drv, 0.3)
    r = drv.base_velocity(1.5, 0.0, 0.0, 3.0)
    c.ok("base command 1.5 m/s accepted", r["status"] == "accepted", str(r))
    # default ramp 5 m/s², limited by the motor torque to about 2 m/s², at speed within 1 s; decelerates from 3.3 s
    v = mean_after(m, d, drv, 9.0, lambda: drv.state()["base"]["vx"], settle=2.0, until=3.2)
    c.ok("base top speed: command 1.5 m/s measured ≥ 1.47 (the original model cannot drive)", v >= 1.47, f"{v:.3f} m/s")
    c.ok("after the hold time it decelerates to a stop and is no longer busy", abs(drv.state()["base"]["vx"]) < 0.01 and not drv.busy(), f"{drv.state()['base']['vx']:.3f}")
    m, d, drv = rig_rby1a.scene()
    r = drv.base_velocity(2.5, 0.3, 0.0, 6.0)
    c.ok("excess speed and lateral velocity: status clipped, applied 1.5 and 0, reason given", r["status"] == "clipped" and r["applied"]["vx"] == 1.5 and r["applied"]["vy"] == 0.0
         and "lateral" in r["reason"] and "exceeds" in r["reason"], r["reason"])
    vmax, lat = [], []
    for k in range(int(9 / m.opt.timestep)):
        drv.step()
        mujoco.mj_step(m, d)
        st = drv.state()["base"]
        vmax.append(st["vx"])
        yaw = st["yaw"]
        lat.append(-np.sin(yaw) * st["vel"][0] + np.cos(yaw) * st["vel"][1])
    c.ok("beyond the limit is not reached: command 2.5 m/s measured at most 1.5 × 1.02", max(vmax) <= 1.53, f"maximum {max(vmax):.3f} m/s")
    c.ok("lateral component ignored: sideways velocity < 0.02 m/s", max(abs(x) for x in lat) < 0.02, f"{max(abs(x) for x in lat):.4f}")
    m, d, drv = rig_rby1a.scene()
    rig_rby1a.run(m, d, drv, 0.3)
    drv.base_velocity(0.0, 0.0, 2.0, 5.0)
    w = mean_after(m, d, drv, 5.0, lambda: drv.state()["base"]["wz"], settle=2.5)
    c.ok("turning in place at 2.0 rad/s (casters swivelling) measured ≥ 1.9", w >= 1.9, f"{w:.3f} rad/s")
    # wheel output saturates at its limit: driving against a wall
    m, d, drv = rig_rby1a.scene(extra_world='<geom name="wall" type="box" pos="0.55 0 0.5" size="0.05 1 0.5"/>')
    rig_rby1a.run(m, d, drv, 0.3)
    drv.base_velocity(1.0, 0.0, 0.0, 6.0)
    rig_rby1a.run(m, d, drv, 6.0)
    f = [abs(d.actuator_force[a]) for a in drv.wheel_act]
    c.ok("against the wall the wheel motor output saturates at 12.7 N·m (derived rated torque), not more", all(abs(x - patch.WHEEL_TORQUE) < 0.05 for x in f), f"{f}")
    # acceleration limit: SDK semantics, set by the caller; default as in the SDK (linear 5 m/s², angular 1 rad/s²); not clipped to the physical capability
    m, d, drv = rig_rby1a.scene()
    c.ok("default base acceleration limit = SDK default (angular 1.0 rad/s², linear 5.0 m/s²)", drv.base_acc == (1.0, 5.0), str(drv.base_acc))
    for bad in ((0, 1), (-1, 1), ("x", 1), (None, 1)):
        try:
            drv.set_base_acceleration(*bad)
            c.ok(f"invalid acceleration limit {bad}: raises ValueError", False)
        except ValueError:
            pass
    rig_rby1a.run(m, d, drv, 0.3)

    def time_to(v_goal, limit):
        drv.set_base_acceleration(limit, 1.0)
        r = drv.base_velocity(1.5, 0, 0, 2.0)
        t0 = d.time
        while drv.state()["base"]["vx"] < v_goal and d.time - t0 < 10:
            drv.step()
            mujoco.mj_step(m, d)
        return r, d.time - t0
    r, t = time_to(1.0, 0.5)
    c.ok("acceleration limit 0.5 m/s²: 0→1.0 m/s takes 1.9-2.3 s (the commanded ramp)", 1.9 <= t <= 2.3, f"{t:.2f} s")
    drv.base_velocity(0, 0, 0, 0.0)
    rig_rby1a.run(m, d, drv, 4.0)
    r, t = time_to(1.45, 5.0)
    c.ok("acceleration limit 5 m/s²: accepted as is (not clipped), actual 0→1.45 m/s takes ≥ 0.6 s (limited by the 12.7 N·m wheel motors, about 2 m/s²)",
         r["status"] == "accepted" and t >= 0.6, f"{r['status']}, {t:.2f} s, mean {1.45 / t:.2f} m/s²")


def joint_tests(c):
    m, d, drv = rig_rby1a.scene()
    rig_rby1a.run(m, d, drv, 0.3)
    target = [-1.2, -0.3, 0.2, -1.5, 0.3, 0.5, 0.2]
    r = drv.joints("arm_right", target, 0.2)
    c.ok("right arm joint command: too short a duration is extended, status accepted, reason given", r["status"] == "accepted" and "extended" in r["reason"] and r["applied"]["duration"] > 0.2, r["reason"])
    peak = 0.0
    names = patch.GROUPS["arm_right"]
    for k in range(int(3 / m.opt.timestep)):
        drv.step()
        mujoco.mj_step(m, d)
        peak = max(peak, max(abs(d.qvel[drv.vadr[n]]) / patch.JOINTS[n]["velocity"] for n in names))
    err = max(abs(d.qpos[drv.qadr[n]] - t) for n, t in zip(names, target))
    c.ok("right arm final error < 0.005 rad", err < 0.005, f"{err:.5f}")
    c.ok("joint speeds within the URDF limits (peak / limit ≤ 1.05)", peak <= 1.05, f"{peak:.3f}")
    c.ok("not busy after arriving", not drv.busy())
    r = drv.joints("torso", [0.0, 2.0, -1.0, 0.5, 0.0, 0.0], 2.0)
    c.ok("out of range: status clipped, applied clipped to 1.5708", r["status"] == "clipped" and abs(r["applied"]["positions"][1] - 1.5708) < 1e-4, r["reason"])
    # output saturates at its limit: the elbow pushes against a fixed block
    m, d, drv = rig_rby1a.scene(extra_world='<geom name="block" type="box" pos="0.25 -0.25 0.75" size="0.06 0.06 0.06"/>')
    rig_rby1a.run(m, d, drv, 0.3)
    drv.joints("arm_right", [-1.0, 0.0, 0.0, -0.3, 0.0, 0.0, 0.0], 1.0)
    rig_rby1a.run(m, d, drv, 4.0)
    tau = {n: float(d.qfrc_actuator[drv.vadr[n]]) for n in names}
    top = max(names[:4], key=lambda n: abs(tau[n]) / patch.JOINTS[n]["effort"])
    c.ok("arm pushing against an obstacle: the joint with the largest output saturates at the URDF torque limit (not more)", abs(abs(tau[top]) - patch.JOINTS[top]["effort"]) < 0.01 * patch.JOINTS[top]["effort"]
         and all(abs(tau[n]) <= patch.JOINTS[n]["effort"] + 1e-6 for n in names), f"{top} {tau[top]:.1f} N·m")
    t = drv.task["arm_right"]
    c.ok("the blocked command ends with UnexpectedState and gives the reason", t["done"] and t["code"].value == "kUnexpectedState" and "blocked" in t["reason"], t.get("reason", ""))


def abnormal_tests(c):
    """Malformed input raises ValueError; degrees of freedom this robot lacks are unsupported; what the state does not allow (emergency
    stop, fallen) is rejected."""
    m, d, drv = rig_rby1a.scene()
    cases = [
        ("NaN base velocity", lambda: drv.base_velocity(float("nan"), 0, 0, 1.0)),
        ("negative duration", lambda: drv.base_velocity(0.2, 0, 0, -1.0)),
        ("missing argument", lambda: drv.base_velocity(0.2, 0, 0)),
        ("velocity is a string", lambda: drv.base_velocity("fast", 0, 0, 1.0)),
        ("group does not exist", lambda: drv.joints("arm_middle", [0] * 7, 1.0)),
        ("wrong number of joints", lambda: drv.joints("arm_right", [0] * 6, 1.0)),
        ("NaN in the joints", lambda: drv.joints("head", [0, float("nan")], 1.0)),
        ("positions is not a list", lambda: drv.joints("head", 0.3, 1.0)),
        ("gripper side does not exist", lambda: drv.gripper("middle", 0.05, 10)),
        ("gripper argument is not a number", lambda: drv.gripper("left", "wide", 10)),
    ]
    for name, fn in cases:
        try:
            fn()
            c.ok(f"malformed input ({name}): raises ValueError", False, "not raised")
        except ValueError as e:
            c.ok(f"malformed input ({name}): raises ValueError with a reason", len(str(e)) > 3, str(e))
    r = drv.joints("hand_left", [0.05], 1.0)
    c.ok("missing degree of freedom (finger joint group): unsupported with a reason", r["status"] == "unsupported" and "gripper" in r["reason"], r["reason"])
    drv.estop(True)
    rs = [drv.base_velocity(0.3, 0, 0, 1.0), drv.joints("head", [0.2, 0.2], 1.0), drv.gripper("right", 0.02, 10)]
    c.ok("during the emergency stop all three kinds of command are rejected, the reason names the emergency stop", all(x["status"] == "rejected" and "emergency stop" in x["reason"] for x in rs), rs[0]["reason"])
    drv.estop(False)
    c.ok("after resetting the emergency stop commands are accepted as usual", drv.base_velocity(0.0, 0, 0.0, 0.1)["status"] == "accepted")
    drv.set_pose(patch.HOME, base=(0.0, 0.0, 0.0))
    d.qpos[drv.free_q + 3:drv.free_q + 7] = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]      # tipped over sideways 90°
    mujoco.mj_forward(m, d)
    r = drv.joints("arm_right", [0] * 7, 1.0)
    c.ok("fallen (tilt 90°): rejected, the reason gives the tilt", r["status"] == "rejected" and "tipped over" in r["reason"], r["reason"])
    m, d, drv = rig_rby1a.scene()
    r = drv.gripper("left", 0.15, 80)
    c.ok("gripper out of range: clipped, opening 0.1, grip force 49", r["status"] == "clipped" and r["applied"]["opening_m"] == 0.1 and r["applied"]["force_n"] == 49.0, r["reason"])
    caps = drv.capabilities()
    c.ok("capabilities taken from the spec sheet", caps["mass_kg"]["value"] == 131 and caps["base"]["max_speed_m_s"]["value"] == 1.5 and "arm_right" in caps["groups"])
    st = drv.state()
    c.ok("state() has base, joints, grippers, ee", all(k in st for k in ("base", "joints", "grippers", "ee")) and "right_arm_3" in st["joints"]
         and all(k in st["joints"]["torso_0"] for k in ("q", "dq", "tau")))


def native_tests(c):
    m, d, drv = rig_rby1a.scene()
    rig_rby1a.run(m, d, drv, 0.3)

    def step():
        drv.step()
        mujoco.mj_step(m, d)
    robot = rby1a.SimRobot(drv, step)
    rc = rby1a.RobotCommandBuilder().set_command(rby1a.ComponentBasedCommandBuilder().set_body_command(
        rby1a.BodyComponentBasedCommandBuilder()
        .set_torso_command(rby1a.JointPositionCommandBuilder().set_position([0, 0.1, -0.2, 0.1, 0, 0]).set_minimum_time(2))
        .set_right_arm_command(rby1a.JointPositionCommandBuilder().set_position([-0.6, -0.2, 0, -1.2, 0, 0.4, 0]).set_minimum_time(2)
                               .set_command_header(rby1a.CommandHeaderBuilder().set_control_hold_time(1.0)))))
    t0 = d.time
    fb = robot.send_command(rc, 10).get()
    c.ok("JointPositionCommand (torso + right arm) ends with kOk, taking ≈ minimum_time + hold", fb.finish_code.value == "kOk" and 2.9 < d.time - t0 < 3.3, f"{fb} {d.time - t0:.2f} s")
    p, Rm = drv._link_pose("ee_right")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rm, p + [0.05, 0.03, 0.06]
    rc = rby1a.RobotCommandBuilder().set_command(rby1a.ComponentBasedCommandBuilder().set_body_command(rby1a.BodyComponentBasedCommandBuilder().set_right_arm_command(
        rby1a.CartesianCommandBuilder().add_target("base", "ee_right", T, 1.5, np.pi * 1.5, 1.0).set_minimum_time(1.0))))
    fb = robot.send_command(rc).get()
    p2, _ = drv._link_pose("ee_right")
    c.ok("CartesianCommand arrives (kOk, error < 3 mm)", fb.finish_code.value == "kOk" and np.linalg.norm(p2 - T[:3, 3]) < 0.003, f"{np.linalg.norm(p2 - T[:3, 3]) * 1000:.2f} mm")
    T2 = T.copy()
    T2[:3, 3] += [1.5, 0, 0]
    rc = rby1a.RobotCommandBuilder().set_command(rby1a.ComponentBasedCommandBuilder().set_body_command(rby1a.BodyComponentBasedCommandBuilder().set_right_arm_command(
        rby1a.CartesianCommandBuilder().add_target("base", "ee_right", T2, 1.5, np.pi, 1.0).set_minimum_time(1.0))))
    fb = robot.send_command(rc).get()
    c.ok("unreachable Cartesian target: kUnexpectedState + remaining error", fb.finish_code.value == "kUnexpectedState" and "error" in fb.reason, fb.reason)
    rc = rby1a.RobotCommandBuilder().set_command(rby1a.ComponentBasedCommandBuilder().set_body_command(rby1a.BodyComponentBasedCommandBuilder().set_right_arm_command(
        rby1a.JointPositionCommandBuilder().set_position([-0.6, -0.2, 0, -1.2, 0, 0.4, 0]).set_minimum_time(1))))
    robot.send_command(rc).get()
    p, Rm = drv._link_pose("ee_right")
    T3 = np.eye(4)
    T3[:3, :3], T3[:3, 3] = Rm, p
    rc = rby1a.RobotCommandBuilder().set_command(rby1a.ComponentBasedCommandBuilder().set_body_command(rby1a.BodyComponentBasedCommandBuilder().set_right_arm_command(
        rby1a.ImpedanceControlCommandBuilder().set_reference_link_name("base").set_link_name("ee_right").set_transformation(T3)
        .set_translation_weight([1000, 1000, 1000]).set_rotation_weight([50, 50, 50]).set_damping_ratio(0.85)
        .set_command_header(rby1a.CommandHeaderBuilder().set_control_hold_time(3.0)))))
    h = robot.send_command(rc)
    for _ in range(int(0.5 / m.opt.timestep)):
        step()
    b = m.body(P + "EE_BODY_R").id
    d.xfrc_applied[b, :3] = [0, 0, -20]
    for _ in range(int(1.5 / m.opt.timestep)):
        step()
    pa, _ = drv._link_pose("ee_right")
    defl = (p - pa)[2]
    d.xfrc_applied[b, :3] = 0
    c.ok("impedance control: translational stiffness 1000 N/m, 20 N downwards sinks 14-26 mm", 0.014 < defl < 0.026, f"{defl * 1000:.1f} mm")
    c.ok("the impedance command ends with kOk at the hold time", h.get().finish_code.value == "kOk")
    rc = rby1a.RobotCommandBuilder().set_command(rby1a.ComponentBasedCommandBuilder().set_body_command(rby1a.BodyComponentBasedCommandBuilder().set_right_arm_command(
        rby1a.GravityCompensationCommandBuilder().set_on(True).set_command_header(rby1a.CommandHeaderBuilder().set_control_hold_time(1.0)))))
    h = robot.send_command(rc)
    p0, _ = drv._link_pose("ee_right")
    for _ in range(int(0.5 / m.opt.timestep)):
        step()
    p1, _ = drv._link_pose("ee_right")
    c.ok("gravity compensation: released, the arm does not drop (drift < 2 mm in 0.5 s)", np.linalg.norm(p1 - p0) < 0.002, f"{np.linalg.norm(p1 - p0) * 1000:.2f} mm")
    c.ok("the gravity compensation command ends with kOk", h.get().finish_code.value == "kOk")
    rc = rby1a.RobotCommandBuilder().set_command(rby1a.ComponentBasedCommandBuilder().set_mobility_command(
        rby1a.SE2VelocityCommandBuilder().set_minimum_time(2.5).set_velocity([0.3, 0.1], 0.0).set_command_header(rby1a.CommandHeaderBuilder().set_control_hold_time(1.0))))
    t0 = d.time
    fb = robot.send_command(rc).get()
    c.ok("SE2VelocityCommand: ramp of minimum_time 2.5 s + hold 1 s, kOk", fb.finish_code.value == "kOk" and 3.4 < d.time - t0 < 3.7, f"{d.time - t0:.2f} s")


def main():
    c = Check("RB-Y1 interface: step responses, saturation, malformed input, manufacturer semantics")
    base_tests(c)
    joint_tests(c)
    abnormal_tests(c)
    native_tests(c)
    c.done()


if __name__ == "__main__":
    main()
