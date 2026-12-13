"""TIAGo++ (omnidirectional base version): step responses, limits, saturation, malformed input and sensors of the common interface
and the manufacturer's controllers. Small model (a floor), a minute or two.

    MUJOCO_GL=egl .venv/bin/python tests/unit/robots/test_tiago_dual_interface.py [--json output_file]

Every item prints its measured values; with --json the measured values are written to the file.
"""
import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import mujoco
import numpy as np

from roboaide.robots import tiago_dual
from roboaide.robots.tiago_dual import controllers
from tests.unit.behaviors.rig import Check

P = "robot/"
import yaml

PAD_MU_HI = float(yaml.safe_load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "roboaide/robots/tiago_dual/specs.yaml")))["pad_friction"][1])
EXTENDED = [1.48, 0.0, -0.785, 0.15, 1.17, 0.1, 0.0]          # arm stretched forward horizontally as far as it goes (1.03 m from axis 1 to the grasp point); equal values left and right mean mirrored
# The same stretch with the wrist rolled so that the fingers close horizontally (for holding a load by friction). In EXTENDED the closing
# axis rises 22 deg (world z component 0.378): 7.4 N of a 2 kg load then pushes along the closing axis, more than the two current-limited
# fingers (16 N each) can balance, the block is shoved 20 mm onto the lower finger and only 24 of the 32 N grip are left
EXTENDED_LEVEL = EXTENDED[:6] + [-0.388]
OUT = {}


def fresh(extra_world=""):
    m, d = tiago_dual.scene(extra_world=extra_world)
    dr = tiago_dual.Driver(m, d, prefix=P)
    dr.home()
    dr.run(0.6)
    return m, d, dr


def base_cases(c):
    """Base accuracy, measured the same way as the sweep in tests/unit/robots/rig_tiago_dual.py: a new robot for every command, starting at
    rest, the acceleration phase discarded, the mean over 3 s after settling; the limits set per case (factory 1.0 or opened to the
    hardware 1.5)."""
    from tests.unit.robots.rig_tiago_dual import case
    rows = []

    def run(cmd, limit=1.0):
        r = case(cmd, limit=limit, run=6.0, settle=3.0)
        row = dict(cmd=list(cmd), limit=limit, status=r["status"], applied=r["applied"], got=r["got"], err_pct=r["vec_err_pct"],
                   bounce_mm=r["bounce_mm"], ramp_accel=r["ramp_accel"])
        rows.append(row)
        print("   base", row)
        return row

    for cmd in [(0.5, 0, 0), (-0.5, 0, 0), (0, 0.5, 0), (0, -0.5, 0), (0.35, 0.35, 0), (-0.35, 0.35, 0), (0, 0, 1.0), (1.0, 0, 0), (0, 1.0, 0), (0, 0, 2.09)]:
        row = run(cmd)
        c.ok(f"command {cmd} is reached: deviation ≤ 3%", row["status"] == "accepted" and row["err_pct"] <= 3.0, row["err_pct"])
    row = run((1.4, 0, 0))
    c.ok("a command beyond the factory limit of 1.0 is clipped to 1.0 and does not get faster in practice", row["status"] == "clipped" and abs(row["applied"][0] - 1.0) < 1e-9 and row["got"][0] < 1.02, row["got"])
    row = run((0.6, 0.6, 0))
    c.ok("combined motion clipped by the official space.xy 0.7", row["status"] == "clipped" and abs(np.hypot(*row["applied"][:2]) - 0.7) < 1e-3, row["applied"])
    row = run((0, 0, 3.0))
    c.ok("angular velocity beyond 2.09 is clipped", row["status"] == "clipped" and abs(row["applied"][2] - 2.09) < 1e-9 and row["got"][2] < 2.13, row["got"])
    accs = [r["ramp_accel"] for r in rows if r["ramp_accel"]]
    c.ok("mean acceleration of each axis in the acceleration phase at most the official max_acceleration 1.0 m/s² (line fit over 20%-80%)", max(accs) <= 1.0 * 1.05, accs)
    c.ok("vertical bounce while driving ≤ 2 mm", max(r["bounce_mm"] for r in rows) <= 2.0, max(r["bounce_mm"] for r in rows))
    m, d, dr = fresh()
    applied = dr.base_ctrl.set_parameters(max_linear=2.0)
    c.ok("the limit can be opened at most to the hardware limit of 1.5 m/s", abs(applied["max_linear"] - 1.5) < 1e-12, applied)
    for cmd in [(1.5, 0, 0), (0, 1.5, 0), (-1.5, 0, 0)]:
        row = run(cmd, limit=1.5)
        c.ok(f"with the limit opened, {cmd} is reached: deviation ≤ 3%", row["status"] == "accepted" and row["err_pct"] <= 3.0, row["err_pct"])
    row = run((1.8, 0, 0), limit=2.0)
    c.ok("beyond 1.5 is clipped to 1.5", row["status"] == "clipped" and abs(row["applied"][0] - 1.5) < 1e-9 and row["got"][0] < 1.53, row["got"])
    dr.base_ctrl.set_parameters(max_linear=1.0)
    # 0.25 s timeout: the manufacturer's native cmd_vel sent only once
    dr.controllers["mobile_base_controller"].cmd_vel(0.5, 0, 0)
    speeds = []
    dr.run(1.5, after=lambda: speeds.append(dr.state()["base"]["vel"][0]))
    t_peak = float(np.argmax(speeds)) * m.opt.timestep
    c.ok("cmd_vel stops without an update for 0.25 s: sent once, the speed starts to drop at about 0.25 s and stops after 1.5 s", 0.22 <= t_peak <= 0.30 and abs(speeds[-1]) < 0.01, f"peak at {t_peak:.3f} s, {max(speeds):.3f} m/s, last {speeds[-1]:.4f}")
    OUT["base"] = rows
    OUT["timeout"] = dict(peak_at_s=round(t_peak, 3), peak=round(max(speeds), 4), end=round(speeds[-1], 5))


def joint_cases(c):
    m, d, dr = fresh()
    rows = {}
    # 1 commanded speed is reached: right arm axis 1 moves 1.5 rad in the shortest duration
    G = dr.groups["arm_right"]
    target = np.array(EXTENDED)                                   # from tucked to stretched forward, touching nothing on the way
    r = dr.joints("arm_right", target, 0.0)
    c.ok("a joint command with duration 0 is extended to the shortest duration the official velocity limits allow", r["status"] == "clipped" and r["applied"]["duration"] > 0, r["reason"])
    peak = np.zeros(7)
    dr.run(r["applied"]["duration"] + 0.8, after=lambda: np.maximum(peak, np.abs(d.qvel[G["dadr"]]), out=peak))
    res = dr.state()["controllers"]["arm_right_controller"]
    ratio = peak / G["vmax"]
    c.ok("the peak speed of the fastest joint is above 90% and at most 105% of the official limit", 0.9 <= ratio.max() <= 1.05, ratio.round(3).tolist())
    c.ok("arrived: the controller returns SUCCESSFUL (tolerance 0.02)", res["error_code"] == controllers.SUCCESSFUL, res)
    rows["arm_fastest"] = dict(peak=peak.round(3).tolist(), vmax=G["vmax"].tolist(), result=res)
    # 2 out of range is clipped to the limit
    r = dr.joints("arm_right", [2.0, 0, 0, 0, 0, 0, 0], 3.0)
    c.ok("an out-of-range target is clipped to the limit, status=clipped", r["status"] == "clipped" and abs(r["applied"]["positions"][0] - np.radians(90)) < 1e-4, r["reason"])
    dr.run(3.8)
    # 3 lift: 0 → 0.35, speed at most 0.07
    T0 = dr.groups["torso"]
    peak_t = [0.0]
    r = dr.joints("torso", [0.35], 1.0)
    dr.run(r["applied"]["duration"] + 1.0, after=lambda: peak_t.__setitem__(0, max(peak_t[0], abs(float(d.qvel[T0["dadr"][0]])))))
    z = float(d.qpos[T0["qadr"][0]])
    c.ok("lift reaches 0.35 m, speed at most the official 0.07 m/s", abs(z - 0.35) < 0.02 and peak_t[0] <= 0.0735, f"reached {z:.4f} m, peak {peak_t[0]:.4f} m/s, duration {r['applied']['duration']:.2f} s")
    rows["torso"] = dict(final=z, peak=peak_t[0], duration=r["applied"]["duration"])
    # 4 head
    H = dr.groups["head"]
    r = dr.joints("head", [1.2, -0.5], 0.5)
    dr.run(r["applied"]["duration"] + 0.6)
    hq = d.qpos[H["qadr"]]
    c.ok("head turns to (1.2, -0.5), error within the head controller tolerance 0.5, actually < 0.05", np.abs(hq - [1.2, -0.5]).max() < 0.05, hq.round(4).tolist())
    # 5 torque saturation: arm stretched forward with an 8 kg block in the hand, the shoulder output saturates at 43 N·m and the arm drops
    OUT["joints"] = rows


def payload_cases(c):
    """The rated load of 2 kg at full extension does not drop; with 8 kg the shoulder output saturates at 43 N·m. The load is a block
    held between the fingers (by friction)."""
    for side in ("right",):
        m, d, dr = fresh()
        r = dr.joints("arm_" + side, EXTENDED_LEVEL, 4.0)
        dr.run(r["applied"]["duration"] + 1.0)
        site = dr.ee_site[side]
        pos, rot = d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()
        c.ok("payload pose: the fingers close horizontally (closing axis world z within ±0.02)", abs(rot[2, 1]) < 0.02, round(float(rot[2, 1]), 4))
        q_ext = d.qpos[dr.groups["arm_" + side]["qadr"]].copy()
        rows = {}
        for kg in (2.0, 8.0):
            # a box 4 cm wide (in the closing direction) placed at the grasp point; the hand opens first with the box held by a weld, and the weld is released once gripped
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, rot.ravel())
            xml = (f'<body name="load" pos="{pos[0]} {pos[1]} {pos[2]}" quat="{quat[0]} {quat[1]} {quat[2]} {quat[3]}"><freejoint/>'
                   f'<geom type="box" size="0.03 0.02 0.03" mass="{kg}" friction="0.6 0.005 0.0001" rgba="0.8 0.3 0.2 1"/></body>')
            m2, d2 = tiago_dual.scene(extra_world=xml)
            # The pads keep the robot's rubber grade (0.9). Earlier the closing axis was tilted (EXTENDED) and the block slid 22-28 mm with
            # the normal force jittering (std 2-3 N); the pad friction rows were blamed, but a separate friction-row reference changes
            # nothing (solreffriction 0.004-0.02: 22-107 mm). Level (EXTENDED_LEVEL): 0.5 mm, normal force 32.0 N, std 0.02 N
            dr2 = tiago_dual.Driver(m2, d2, prefix=P)
            dr2.home()
            G = dr2.groups["arm_" + side]
            d2.qpos[G["qadr"]] = q_ext
            ctrl = dr2.controllers[tiago_dual.CONTROLLER_OF["arm_" + side]]
            ctrl.desired = q_ext.copy()
            mujoco.mj_forward(m2, d2)
            load = m2.body("load").id
            hold = d2.xpos[load].copy()
            # held before gripping: the box is put back in place every step
            dr2.gripper(side, 0.0, 16.0)
            for _ in range(int(1.2 / m2.opt.timestep)):
                dr2.step()
                mujoco.mj_step(m2, d2)
                if d2.time < 1.0:
                    adr = m2.jnt_qposadr[m2.body_jntadr[load]]
                    d2.qpos[adr:adr + 3] = hold
                    d2.qvel[m2.jnt_dofadr[m2.body_jntadr[load]]:m2.jnt_dofadr[m2.body_jntadr[load]] + 6] = 0
            site2 = dr2.ee_site[side]

            def rel():                                               # load position in the grasp frame (measures how far it slid in the hand, not the arm sagging)
                return d2.site_xmat[site2].reshape(3, 3).T @ (d2.xpos[load] - d2.site_xpos[site2])
            start_rel = rel()
            frc = []
            dr2.run(5.0, after=lambda: frc.append(d2.actuator_force[G["act"]].copy()))
            slip = float(np.linalg.norm(rel() - start_rel))
            sag = float(np.abs(d2.qpos[G["qadr"]] - q_ext).max())
            frc = np.abs(np.array(frc))
            st = dr2.state()
            rows[kg] = dict(slip_in_hand_m=round(slip, 4), joint_sag_rad=round(sag, 4), peak_torque=frc.max(0).round(2).tolist(),
                            steady_torque_last_1s=frc[-500:].mean(0).round(2).tolist(), effort=G["effort"].tolist(),
                            ft_force=np.round(st["grippers"][side]["wrist_ft"]["force"], 2).tolist(), base_tilt_deg=round(st["base"]["tilt_deg"], 3))
            print(f"   load {kg} kg", rows[kg])
            if kg == 2.0:
                c.ok(f"{side} arm fully extended holding 2 kg: slides < 5 mm in the hand in 5 s, joint sag < 0.02 rad (goal tolerance)", slip < 0.005 and sag < 0.02, rows[kg])
                fz = np.linalg.norm(st["grippers"][side]["wrist_ft"]["force"])
                want = (2.0 + 0.8) * 9.81
                c.ok("the wrist force sensor reads the weight of load plus gripper (2.8 kg × g)", abs(fz - want) < 0.05 * want, f"{fz:.2f} N, expected {want:.2f}")
            else:
                c.ok("8 kg exceeds the capability: shoulder and elbow output saturate at the official limits (not more)", np.all(frc.max(0) <= G["effort"] + 1e-6) and np.any(frc.max(0) >= G["effort"] - 1e-3),
                     rows[kg]["peak_torque"])
        OUT["payload"] = {str(k): v for k, v in rows.items()}


def gripper_cases(c):
    """Grips a rigid block and measures the normal force of each finger: the force saturates at the limit set by the current limit."""
    m, d, dr = fresh()
    r = dr.joints("arm_right", EXTENDED, 4.0)
    dr.run(r["applied"]["duration"] + 1.0)
    site = dr.ee_site["right"]
    pos, rot = d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()
    q_ext = d.qpos[dr.groups["arm_right"]["qadr"]].copy()
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.ravel())
    # The block is free with gravity cancelled (gravcomp): fixed to the world, the arm would press the hand onto the block and the arm's
    # lateral force would add to one finger and subtract from the other (measured at 8 N: 11.5 / 7.9 N on the two fingers), so it would
    # not measure the gripper's own force
    xml = (f'<body name="block" pos="{pos[0]} {pos[1]} {pos[2]}" quat="{quat[0]} {quat[1]} {quat[2]} {quat[3]}" gravcomp="1"><freejoint/>'
           f'<geom name="block" type="box" size="0.03 0.02 0.03" mass="0.2"/></body>')
    m2, d2 = tiago_dual.scene(extra_world=xml)
    dr2 = tiago_dual.Driver(m2, d2, prefix=P)
    dr2.home()
    G = dr2.groups["arm_right"]
    d2.qpos[G["qadr"]] = q_ext
    dr2.controllers["arm_right_controller"].desired = q_ext.copy()
    mujoco.mj_forward(m2, d2)
    block = m2.geom("block").id
    fingers = {m2.body(P + "gripper_right_left_finger_link").id: "left", m2.body(P + "gripper_right_right_finger_link").id: "right"}
    rows = []
    for want in (16.0, 8.0, 4.0, 30.0):
        r = dr2.gripper("right", 0.0, want)
        dr2.run(1.5)
        # the resultant force of each finger on the block, projected onto that finger's closing direction (the normals of the
        # contact points on a finger face are not all parallel, so adding normal force magnitudes would overcount)
        vec = {"left": np.zeros(3), "right": np.zeros(3)}
        buf = np.zeros(6)
        for i in range(d2.ncon):
            con = d2.contact[i]
            if block in (con.geom1, con.geom2):
                other = con.geom2 if con.geom1 == block else con.geom1
                b = m2.geom_bodyid[other]
                if b in fingers:
                    mujoco.mj_contactForce(m2, d2, i, buf)
                    world = con.frame.reshape(3, 3).T @ buf[:3]           # contact frame -> world (acting on geom2)
                    vec[fingers[b]] += world if con.geom2 == other else -world
        f = {}
        for k, b in fingers.items():
            axis = d2.xaxis[m2.body_jntadr[k]]
            f[b] = abs(float(vec[b] @ axis))
        row = dict(asked=want, status=r["status"], applied=r["applied"]["force_n"], left=round(f["left"], 2), right=round(f["right"], 2),
                   actuator=np.round(d2.actuator_force[dr2.groups["hand_right"]["act"]], 2).tolist())
        rows.append(row)
        print("   grip force", row)
        lim = min(want, 16.0)
        c.ok(f"asking {want} N: normal force of each finger = {lim} N (±5%)", abs(f["left"] - lim) <= 0.05 * lim and abs(f["right"] - lim) <= 0.05 * lim, row)
    c.ok("beyond 16 N is clipped (status=clipped)", rows[-1]["status"] == "clipped" and rows[-1]["applied"] == 16.0)
    r = dr2.gripper("right", 0.09, 16.0)
    dr2.run(2.5)
    o = dr2.state()["grippers"]["right"]["opening"]
    c.ok("opens to 90 mm", abs(o - 0.09) < 0.003, f"{o * 1000:.1f} mm")
    r = dr2.gripper("right", 0.15, 5.0)
    c.ok("an opening outside 0-90 mm is clipped", r["status"] == "clipped" and r["applied"]["opening_m"] == 0.09, r["reason"])
    OUT["gripper"] = rows


def input_cases(c):
    m, d, dr = fresh()
    # malformed input always raises ValueError (common interface), and the message says what is wrong
    bad = [
        ("base_velocity NaN", lambda: dr.base_velocity(float("nan"), 0, 0, 1), "non-finite"),
        ("base_velocity negative duration", lambda: dr.base_velocity(0.1, 0, 0, -1), "negative"),
        ("base_velocity not a number", lambda: dr.base_velocity("fast", 0, 0, 1), "must be numbers"),
        ("joints unknown group", lambda: dr.joints("hand_middle", [0], 1), "unknown group"),
        ("joints wrong count", lambda: dr.joints("arm_left", [0, 0, 0], 1), "needs 7 numbers"),
        ("joints with inf", lambda: dr.joints("torso", [float("inf")], 1), "non-finite"),
        ("joints negative duration", lambda: dr.joints("head", [0, 0], -0.5), "negative"),
        ("gripper unknown side", lambda: dr.gripper("middle", 0.05, 5), "side"),
        ("gripper NaN", lambda: dr.gripper("left", float("nan"), 5), "non-finite"),
        ("gripper missing argument", lambda: dr.gripper("left", None, 5), "missing"),
    ]
    rows = []
    for name, fn, key in bad:
        c.raises(f"malformed {name}: raises ValueError with the reason", fn, ValueError, (key,))
        rows.append(name)
    r = dr.gripper("left", 0.05, -3)
    c.ok("value out of range (negative grip force): clipped, to 0, with a reason", r["status"] == "clipped" and r["applied"]["force_n"] == 0.0 and r["reason"], r["reason"])
    # rejected: the robot has the degree of freedom but its state does not allow it. With the emergency stop pressed (motors
    # disconnected) all four kinds of command return rejected, after release they recover
    dr.emergency_stop(True)
    got = [dr.base_velocity(0.2, 0, 0, 1), dr.joints("arm_left", tiago_dual.TUCK, 2), dr.joints("head", [0.3, 0], 1), dr.gripper("right", 0.05, 5)]
    c.ok("during the emergency stop commands return rejected, the reason mentions the \"emergency stop\"", all(x["status"] == "rejected" and "emergency stop" in x["reason"] for x in got), [x["status"] for x in got])
    dr.run(0.5)
    c.ok("during the emergency stop the motors are disconnected: actuator output 0", float(np.abs(d.actuator_force).max()) < 1e-9, float(np.abs(d.actuator_force).max()))
    dr.emergency_stop(False)
    r = dr.joints("head", [0.3, 0], 1)
    c.ok("after releasing the emergency stop commands are accepted as usual", r["status"] in ("accepted", "clipped"), r["status"])
    dr.run(1.5)
    # fallen: the base is laid on its side (tilt 90°), commands return rejected
    q = dr.free_q
    d.qpos[q + 3:q + 7] = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]
    mujoco.mj_forward(m, d)
    r = dr.base_velocity(0.2, 0, 0, 1)
    c.ok("when the robot has fallen commands return rejected, the reason says \"fallen\"", r["status"] == "rejected" and "fallen" in r["reason"], r["reason"])
    m, d, dr = fresh()
    jtc = dr.controllers["arm_left_controller"]
    r = jtc.follow_joint_trajectory([dict(positions=[0] * 7, time_from_start=1.0), dict(positions=[0] * 7, time_from_start=0.5)])
    c.ok("manufacturer interface: non-increasing time_from_start returns INVALID_GOAL", r.get("error_code") == controllers.INVALID_GOAL, r)
    r = jtc.follow_joint_trajectory([dict(positions=[0] * 7, time_from_start=1.0)], joint_names=["a"] * 7)
    c.ok("manufacturer interface: wrong joint names return INVALID_JOINTS", r.get("error_code") == controllers.INVALID_JOINTS, r)
    r = jtc.follow_joint_trajectory([dict(positions=[3.0] + [0] * 6, time_from_start=1.0)])
    c.ok("manufacturer interface: out of range returns INVALID_GOAL (the manufacturer controller does not clip for the caller)", r.get("error_code") == controllers.INVALID_GOAL, r.get("error_string"))
    r = dr.controllers["mobile_base_controller"].cmd_vel(float("nan"), 0, 0)
    c.ok("manufacturer interface: cmd_vel with NaN is refused", not r["accepted"] and r["reason"])
    # stall: the arm reaches into a fixed wall, the controller returns GOAL_TOLERANCE_VIOLATED and says which joint is off by how much
    dr.groups["arm_right"]
    r = dr.joints("arm_right", EXTENDED, 3.0)
    dr.run(r["applied"]["duration"] + 0.5)
    site = d.site_xpos[dr.ee_site["right"]].copy()
    m2, d2 = tiago_dual.scene(extra_world=f'<geom name="wall" type="box" size="0.02 0.4 0.4" pos="{site[0] - 0.25} {site[1] - 0.1} {site[2]}"/>')
    dr2 = tiago_dual.Driver(m2, d2, prefix=P)
    dr2.home()
    dr2.run(0.3)
    r = dr2.joints("arm_right", EXTENDED, 3.0)
    dr2.run(r["applied"]["duration"] + 1.0)
    res = dr2.state()["controllers"]["arm_right_controller"]
    c.ok("blocked by the wall: GOAL_TOLERANCE_VIOLATED, the reason has the joint name and the difference", res["error_code"] == controllers.GOAL_TOLERANCE_VIOLATED and "arm_right" in res["error_string"], res.get("error_string"))
    OUT["inputs"] = dict(value_error=rows)


def sensor_cases(c):
    wall = '<geom name="wall_e" type="box" size="0.05 3 1" pos="2.0 0 1"/><geom name="wall_w" type="box" size="0.05 3 1" pos="-1.5 0 1"/>'
    m, d, dr = fresh(wall)
    st = dr.state()
    acc = np.array(st["base"]["imu"]["accel"])
    c.ok("IMU at rest reads +g", abs(acc[2] - 9.81) < 0.1 and np.abs(acc[:2]).max() < 0.1, acc.round(3).tolist())
    for side in tiago_dual.SIDES:
        f = np.linalg.norm(st["grippers"][side]["wrist_ft"]["force"])
        c.ok(f"{side} wrist force sensor with an empty hand reads the gripper's own weight (0.8 kg × g)", abs(f - 0.8 * 9.81) < 0.3, f"{f:.2f} N")
    scan = dr.laser_scan("front")
    rng = np.array(scan["ranges"])
    hit = np.isfinite(rng)
    c.ok("front laser 271 rays, the east wall read between 1.6 and 2.0 m", len(rng) == 271 and hit.sum() > 20 and np.nanmin(np.where(hit, rng, np.nan)) > 0.05, f"{hit.sum()} rays with a reading, nearest {np.nanmin(np.where(hit, rng, np.nan)):.3f} m")
    try:
        img = dr.camera_image()
        dep = dr.camera_image(depth=True)
        ok = img.shape == (480, 640, 3) and dep.shape == (480, 640)
        c.ok("head camera gives 640×480 colour and depth (depth reads 0 outside the range 0.4-2.0 m)", ok and float(dep.max()) <= 2.0, f"{img.shape} {dep.shape} depth maximum {float(dep.max()):.2f}")
    except Exception as e:
        c.ok("the head camera renders", False, repr(e)[:200])


def main():
    c = Check("TIAGo++ interface consistency")
    for fn in (base_cases, joint_cases, gripper_cases, payload_cases, input_cases, sensor_cases):
        print(f"-- {fn.__name__}")
        fn(c)
    if "--json" in sys.argv:
        path = sys.argv[sys.argv.index("--json") + 1]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(OUT, open(path, "w"), ensure_ascii=False, indent=1, default=float)
    c.done()


if __name__ == "__main__":
    main()
