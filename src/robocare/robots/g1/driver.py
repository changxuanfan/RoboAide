"""The common interface shared by the four robots, for G1.

Configuration: hardware Unitree G1 (29 DoF, Dex3-1 hands), controller NVIDIA GR00T Decoupled WBC; following its source code, at
start-up MotionSwitcher releases the Unitree built-in locomotion control (debug mode), after which motor commands go directly through
rt/lowcmd. Functions of the Unitree built-in locomotion control are not provided.
Every command is a thin wrapper around sdk.py:

    base_velocity  → GrootWbc.navigate_cmd(vx, vy, wz), valid for duration seconds (GR00T navigation command range ±0.5 m/s, ±0.5 rad/s, vendor_source)
    joints         arm_left / arm_right → GrootWbc target_upper_body_pose (linear interpolation over duration; arm motors kp 100, kd 0.5,
                                         the values of the GR00T simulation script; the duration is extended when the joint
                                         speed would exceed the maximum of the official URDF)
                   torso                → GrootWbc [base_height_command m, torso_orientation_rpy roll, pitch, yaw rad], interpolated over duration
                   hand_left / hand_right → q of each Dex3 motor (rt/dex3/<side>/cmd, kp 1.5, kd 0.1, the grip values of the official example)
                   head                 → unsupported (G1 has no neck)
    gripper        → Dex3: opens to opening_m; when closing, each motor's torque limit is set from the "grip force → torque"
                     calibration table. Contact forces depend on geometry and dynamics. Zero force disconnects hand drive.

Start-up and shutdown follow the constraint of the official user development mode: the first and last action of a custom
controller must be the standard stance. place() puts the robot in the standard stance, then GR00T takes over; shutdown(run) returns
to the standard stance before handing over control.

Returns dict(status, reason, applied). status: accepted, clipped (out of range, clipped to the limit; applied holds the values
used), unsupported (no such degree of freedom), rejected (the robot cannot do it in its current state, e.g. fallen or controller not
running; reason says why). Malformed input (non-finite numbers, wrong length, unknown group or hand) raises ValueError.
"""

import json
import os
from functools import cache

import mujoco
import numpy as np
import yaml

from robocare.physics.serial_compile import compile_spec
from robocare.robots.hands import G1_CLOSE_S, dex3_gains
from robocare.robots.validation import vector

from . import sdk
from .model import BODY_JOINTS, CAMERAS, HAND_JOINTS, PAD_NAMES
from .sdk import HandCmd, ris_mode

SPECS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "specs.yaml"
)  # this robot's specs (robot and gripper sections)
ARM_GROUPS = {"arm_left": list(range(15, 22)), "arm_right": list(range(22, 29))}
HAND_GROUPS = {"hand_left": "left", "hand_right": "right"}
GROUPS = ["arm_left", "arm_right", "torso", "head", "hand_left", "hand_right"]
TORSO_NAMES = ["pelvis_height", "torso_roll", "torso_pitch", "torso_yaw"]
# Maximum joint speeds of the official URDF (unitree_ros g1_29dof_rev_1_0.urdf), rad/s
JOINT_VMAX = dict(
    shoulder_pitch=37, shoulder_roll=37, shoulder_yaw=37, elbow=37, wrist_roll=37, wrist_pitch=22, wrist_yaw=22
)
HAND_VMAX = [11.0] + [
    23.0
] * 6  # official Dex3-1 page: F-1515-214 11 rad/s (assumed for the thumb base), F-1515-108 23 rad/s
GRIP_CLOSE_RATE = 1.0 / G1_CLOSE_S
GRIP_FILTER_S = 0.020
GRIP_HOLD_FRACTION = 0.4  # allow for the lag between first contact and sustained load
_THUMB = tuple(PAD_NAMES.index(n) for n in ("thumb_pad", "thumb_tip"))
_FINGERS = tuple(PAD_NAMES.index(n) for n in ("index_pad", "index_tip", "middle_pad", "middle_tip"))
CONFIG = (
    "The hardware is Unitree G1 (29 DoF, Dex3-1 hands), the controller NVIDIA GR00T Decoupled WBC: at start-up MotionSwitcher releases the Unitree "
    "built-in locomotion control (debug mode), after which motor commands go directly through rt/lowcmd (NVIDIA source state_processor.py, "
    "command_sender.py); functions of the Unitree built-in locomotion control (Sport Services mode switching, running, lying down and getting up, "
    "sitting down, dancing, rt/arm_sdk, odometry) are not provided"
)


def _squeeze(pads):
    """Opposing normal load. Palm contact or pressure on just one side is insufficient."""
    return max(0.0, min(sum(pads[i] for i in _THUMB), sum(pads[i] for i in _FINGERS)))


def _load_specs():
    """(the robot section, {"g1": the gripper section, "pad_friction": ...}) of g1/specs.yaml; the second keeps the layout Driver.gspec had."""
    with open(SPECS, encoding="utf-8") as stream:
        s = yaml.safe_load(stream)
    return s["robot"], dict(g1=s["gripper"], pad_friction=s["pad_friction"])


def _result(status, reason="", applied=None):
    return dict(status=status, reason=reason, applied=applied)


class Driver:
    """The common interface of G1. model and data are already compiled (the whole robot alone or attached into a scene); prefix is the
    prefix given when attaching. At construction the robot keeps its current posture; place() puts it in the standard stance and
    GR00T takes over. With gravity_ff=True the Driver adds gravity feed-forward for the arms' own links (GR00T itself does not; off
    by default)."""

    def __init__(self, model, data, prefix="", gravity_ff=False):
        names = _robot_body_names()
        self.m, self.d, self.prefix = model, data, prefix
        self.robot = sdk.G1Robot(model, data, prefix)
        self.loco, self.groot, self.arm_sdk, self.dex3, self.odom = (
            self.robot.loco,
            self.robot.groot,
            self.robot.arm_sdk,
            self.robot.dex3,
            self.robot.odom,
        )
        self.spec, self.gspec = _load_specs()
        self.gravity_ff = gravity_ff
        self.jrange = {k: model.jnt_range[model.actuator_trnid[self.robot.body_act[k], 0]].copy() for k in range(29)}
        self.hrange = {
            s: model.jnt_range[model.actuator_trnid[self.robot.hand_act[s], 0]].copy() for s in ("left", "right")
        }
        self.grip_since = {"left": None, "right": None}
        self.grip_plan = {"left": None, "right": None}
        self.ee = {s: model.site(prefix + f"{s}_ee").id for s in ("left", "right")}
        self.robot_bodies = [
            b
            for b in range(model.nbody)
            if model.body(b).name[len(prefix) :] in names and model.body(b).name.startswith(prefix)
        ]
        self._scratch = mujoco.MjData(model)
        self._gap = {}
        self._arm_joint_names = {g: [BODY_JOINTS[k] for k in idx] for g, idx in ARM_GROUPS.items()}

    def place(self, x=0.0, y=0.0, yaw=0.0):
        """Places the robot in the standard stance at (x, y); GR00T takes over from the standard stance (official: the first action must
        be the standard stance)."""
        self.robot.place(x, y, yaw)
        self.robot.hand_cmd = {"left": None, "right": None}
        # Low-level placement resets the mode to ACTIVE even before the stance check.
        # Only a successful handoff may enable the policy for the next simulation step.
        self.robot.mode = sdk.DAMP
        status, reason, _ = self.groot.activate()
        if status == "accepted":
            # Prime the six-frame observation and previous-action feedback with
            # stationary measurements. No room time or motor state is advanced.
            self.robot.arm_target[:] = 0.0
            for _ in range(15):
                self.robot.walker._policy()
        return _result(status, reason, dict(mode=self.robot.mode))

    def shutdown(self, run):
        """Exit: velocity to zero, back to the standard stance (pelvis 0.74, torso upright, arms down), then GR00T hands over control
        (the lower body holds its joint angles). run(seconds) advances the simulation."""
        status, reason, applied = self.groot.deactivate(run=run)
        return _result(status, reason, applied)

    # ------------------------------------------------------------------------------------------ every step
    def step(self):
        if any(p and p["closing"] for p in self.grip_plan.values()):  # while closing
            self._grip_watch()
        self.robot.arm_ff = self._gravity_arm()[15:29] if self.gravity_ff else None
        was_fallen = self.robot.fallen
        self.robot.step()
        if self.robot.fallen and not was_fallen:
            self.emergency_stop()
            for indices in self.robot.hand_act.values():
                self.d.ctrl[indices] = 0.0

    def _gravity_arm(self):
        """Gravity torque of the robot's own links on the arm joints (not including what the hand holds)."""
        m, d = self.m, self.d
        out = np.zeros(29)
        g = m.opt.gravity
        for k, j, sub in self._arm_tree():
            axis, anchor = d.xaxis[j], d.xanchor[j]
            out[k] = sum(float(np.cross(d.xipos[b] - anchor, m.body_mass[b] * g) @ axis) for b in sub)
        return -out

    def _arm_tree(self):
        """Per arm joint k: its joint and the robot bodies below it, in robot_bodies order. The model's tree does not change; kept per
        model (masses and gravity are still read every step)."""
        m = self.m
        memo = self.__dict__.get("_arm_tree_memo")
        if memo is None or memo[0] is not m:
            rows = []
            for k in range(15, 29):
                j = int(m.actuator_trnid[self.robot.body_act[k], 0])
                body = m.jnt_bodyid[j]
                rows.append((k, j, [b for b in self.robot_bodies if _is_under(m, b, body)]))
            memo = self._arm_tree_memo = (m, rows)
        return memo[1]

    # ------------------------------------------------------------------------------------------ capability card
    def capabilities(self):
        spec, g = self.spec, self.gspec
        opening = {s: self._opening_limit(s) for s in ("left", "right")}
        joints = {}
        for group, idx in ARM_GROUPS.items():
            joints[group] = [
                dict(
                    name=BODY_JOINTS[k],
                    range_rad=[round(float(x), 4) for x in self.jrange[k]],
                    torque_nm=float(self.m.actuator_forcerange[self.robot.body_act[k], 1]),
                    vmax_rad_s=JOINT_VMAX[BODY_JOINTS[k].split("_", 1)[1].replace("_joint", "")],
                )
                for k in idx
            ]
        for group, side in HAND_GROUPS.items():
            joints[group] = [
                dict(
                    name=HAND_JOINTS[side][i],
                    range_rad=[round(float(x), 4) for x in self.hrange[side][i]],
                    torque_drive_nm=float(self.robot.limit_drive[side][i]),
                    torque_hold_nm=float(self.robot.limit_hard[side][i]),
                    vmax_rad_s=HAND_VMAX[i],
                )
                for i in range(7)
            ]
        joints["torso"] = [
            dict(
                name="pelvis_height",
                command="base_height_command",
                range=list(sdk.HEIGHT_RANGE),
                unit="m",
                default=sdk.HEIGHT_DEFAULT,
                status="vendor_source command; the range is measured by this project (the GR00T source does not clip)",
            )
        ] + [
            dict(
                name=f"torso_{k}",
                command="torso_orientation_rpy",
                range=list(v),
                unit="rad",
                status="vendor_source command; the range is measured by this project",
            )
            for k, v in sdk.RPY_RANGE.items()
        ]
        return dict(
            config=CONFIG,
            robot="g1",
            name=spec["name"],
            model=spec["model"],
            mass_kg=spec["mass_kg"],
            height_m=spec["height_m"],
            groups=dict(
                arm_left="supported",
                arm_right="supported",
                torso="supported (GR00T pelvis height and torso orientation commands)",
                head="unsupported (no neck; turn the waist to look elsewhere)",
                hand_left="supported",
                hand_right="supported",
            ),
            joints=joints,
            controller=dict(
                name="NVIDIA GR00T Decoupled WBC",
                repo="https://github.com/NVlabs/GR00T-WholeBodyControl (commit 1e1ec4f5)",
                status="vendor_source",
                mode="at start-up MotionSwitcherClient loops CheckMode / ReleaseMode to release the Unitree built-in locomotion control (debug mode), then motor "
                "commands go directly through rt/lowcmd (LowCmd_, one message for 29 motors, MODE_MACHINE 5, MODE_PR 0); state subscriptions rt/lowstate, "
                "rt/secondary_imu; once the built-in locomotion control is released, the Unitree high-level motion services do not work",
                actions="the two onnx files we use, Balance and Walk (sim2mujoco, num_actions 15), output 15 values: 12 leg joints + 3 waist joints, the waist "
                "belongs to the lower-body policy; the actions 12 in NVIDIA's real-robot configuration (waist with the upper body, 17 upper-body joints) "
                "is a different split, not these two files",
                entry_points=dict(
                    activate="GrootWbc.activate() (key ']' in the real-robot control loop)",
                    deactivate="GrootWbc.deactivate() (key 'o')",
                    emergency_stop="GrootWbc.emergency_stop() / LocoClient.Damp(): all body motors pure damping",
                    release_internal="MotionSwitcher.CheckMode / ReleaseMode",
                ),
                commands=dict(
                    navigate_cmd=dict(
                        fields=["vx m/s", "vy m/s", "wz rad/s"],
                        range=dict(
                            vx=list(sdk.NAV_RANGE["vx"]), vy=list(sdk.NAV_RANGE["vy"]), wz=list(sdk.NAV_RANGE["wz"])
                        ),
                        source=sdk.NAV_RANGE_STATUS,
                        cmd_scale=list(sdk.CMD_SCALE),
                        timeout_s=sdk.NAV_TIMEOUT_S,
                        note="g1_decoupled_whole_body_policy.py: if no new navigation command arrives within 1 s, a safe command (zero) is injected",
                    ),
                    base_height_command=dict(
                        unit="m",
                        default=sdk.HEIGHT_DEFAULT,
                        range=list(sdk.HEIGHT_RANGE),
                        source="constants.py DEFAULT_BASE_HEIGHT 0.74; the source does not clip, limits unknown, the range here is measured by this project",
                    ),
                    torso_orientation_rpy=dict(
                        unit="rad",
                        default=[0, 0, 0],
                        range=sdk.RPY_RANGE,
                        source="input of the lower-body policy; in NVIDIA's full stack it is computed from the upper-body target (waist), not given by the "
                        "user directly. The sim2mujoco run script we use changes rpy_cmd directly from the keyboard (3 to 8), so it may be given directly here; "
                        "the source does not clip, the range is measured by this project (roll follows only halfway, pitch 1.5 reaches 1.18)",
                    ),
                    target_upper_body_pose=dict(
                        joints=14,
                        interpolation="open-loop linear interpolation over target_time",
                        arm_gains=sdk.ARM_GAINS,
                        source="g1_decoupled_whole_body_policy.py; NVIDIA's real-robot configuration has NUM_UPPER_BODY_JOINTS 17 (including the waist); "
                        "our policy controls the waist, so only the 14 arm joints are given here; gains from run_mujoco_gear_wbc.py",
                    ),
                    toggle_policy_action="policy switch: when off, the lower body holds its current joint angles",
                    freq_cmd="not provided: g1_gear_wbc_policy.py has it (1.0-2.0), but that line of the observation is commented out, so it has no effect on the policy",
                ),
                policy_switch="‖navigate_cmd‖ < 0.05 uses the Balance policy, otherwise the Walk policy",
                rate_hz=50,
                gains=spec["controller"].get("gains"),
                measured=spec["controller"].get("measured"),
                startup_shutdown="official user development mode: the first and last action of a custom controller must be the standard stance. place() takes over "
                "from the standard stance; shutdown() returns to the standard stance before handing over",
            ),
            gripper=dict(
                model=g["g1"]["gripper"],
                opening_m=[0.0, min(opening.values())],
                max_opening_by_side_m=opening,
                nominal_opening_m=[x / 1000 for x in g["g1"]["opening_mm"]],
                force_n=list(g["g1"]["grip_force_n"]),
                force_note="Estimated from motor torque on a calibration block. Actual finger forces may exceed the request. "
                "Read pressure_n and force_n during contact. Zero force disables the hand drive.",
                opening_note="Projected clear gap. Wrapped fingers may report zero around an object. Use pressure to check contact.",
                grasp_note="For a flat part between the tips, start near [0, 0.006, 0.018] m in the end-effector frame, "
                "with the thickness along local y. Adjust for shape and hand pose.",
                full_close_s=G1_CLOSE_S,
                force_status=g["g1"]["status"],
                payload_kg=g["g1"]["payload_kg"],
                pad_friction=g["pad_friction"],
                pressure_points=dict(
                    count_per_hand=len(PAD_NAMES),
                    names=PAD_NAMES,
                    elements_per_hand=33,
                    unit="N (normal force per patch)",
                ),
            ),
            arm=dict(dof_per_arm=7, payload_kg=spec["arm"]["payload_kg"]),
            sensors=dict(
                cameras={k: dict(v, prefix_name=self.prefix + k) for k, v in CAMERAS.items()},
                imu=dict(pelvis="LowState_.imu_state", torso="corresponds to the official rt/secondary_imu"),
                pressure="9 patches per hand (PressSensorState_)",
                odometry="body odometry is given in the state as base.odom (pose and velocity relative to the start pose, fields as in the "
                "official rt/odommodestate). On the real robot it is an estimate from leg kinematics and the IMU; here it is exact",
            ),
            native=dict(
                low_level=[
                    "LowCmd_ (mode_pr 0 = PR; mode_machine 5; motor_cmd 35; crc) through rt/lowcmd",
                    "LowState_ (tick, imu_state, motor_state 35, wireless_remote 40)",
                    "MotorCmd_ (mode, q, dq, tau, kp, kd)",
                    "MotorState_ (q, dq, ddq, tau_est; temperature and voltage not modelled)",
                    "IMUState_ (pelvis: LowState_.imu_state; torso: rt/secondary_imu)",
                ],
                hand=[
                    "rt/dex3/<side>/cmd (HandCmd_, 7 motors, mode = RIS_Mode)",
                    "rt/dex3/<side>/state (HandState_: motor_state, imu_state, press_sensor_state 9 × PressSensorState_)",
                ],
                controller="GrootWbc: navigate_cmd, set_base_height, set_torso_rpy, set_upper_body_pose, activate, deactivate, emergency_stop",
                motion_switcher="MotionSwitcher.CheckMode / ReleaseMode (releases the built-in locomotion control at start-up)",
                unitree_compat=dict(
                    note="Unitree LocoClient names, kept for Unitree's calling conventions; on the real robot running GR00T these calls do not go "
                    "through Unitree's high-level services but are passed to GrootWbc internally",
                    kept=sdk.LocoClient.KEPT,
                    unsupported=sdk.LocoClient.UNSUPPORTED,
                    unsupported_code=sdk.ERR_REJECTED,
                ),
            ),
            capability_limits=spec["capability_limits"]
            + [
                "functions of the Unitree built-in locomotion control are not provided: running (801, SetSpeedMode), "
                "lying down and getting up (702), sitting down, position-controlled squatting, dancing, preset upper-body "
                "motions, rt/arm_sdk, odometry"
            ],
            safety=dict(
                contact=(
                    "no contact protection: under a velocity command GR00T keeps pushing forward when it hits something, it neither stops nor yields "
                    "(measured with a 1.0 m/s command against a bed, a wardrobe and the seated resident: it keeps pushing until the command "
                    "ends). It stops only when the navigation command expires"
                ),
                fall="when fallen (pelvis below 0.18 m or tilt above 60°) it switches to damping automatically, after which every command is rejected; GR00T does not get up by itself",
                arms="the arms follow the target angles by PD, torque limited only by the motor limits (arm 25, wrist pitch / yaw 5 N·m), no collision detection",
                handover="taking over and handing over both require the standard stance; outside the standard stance activate / deactivate return rejected",
            ),
        )

    # ------------------------------------------------------------------------------------------ state
    def state(self):
        d, r = self.d, self.robot
        b = r.base
        free_v = r.walker.free_v
        joints = {}
        for k, name in enumerate(BODY_JOINTS):
            joints[name] = dict(
                q=float(d.qpos[r.body_q[k]]), dq=float(d.qvel[r.body_v[k]]), tau=float(d.actuator_force[r.body_act[k]])
            )
        for side in ("left", "right"):
            for i, name in enumerate(HAND_JOINTS[side]):
                joints[name] = dict(
                    q=float(d.qpos[r.hand_q[side][i]]),
                    dq=float(d.qvel[r.hand_v[side][i]]),
                    tau=float(d.actuator_force[r.hand_act[side][i]]),
                )
        grippers = {}
        for side in ("left", "right"):
            pads = r.pad_forces(side)
            grippers[side] = dict(
                opening_m=round(self.opening(side), 4),
                force_n=round(float(_squeeze(pads)), 3),
                pressure_n={n: round(float(f), 3) for n, f in zip(PAD_NAMES, pads)},
            )
        ee = {}
        for side, site in self.ee.items():
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, d.site_xmat[site])
            ee[side] = dict(pos=d.site_xpos[site].round(4).tolist(), quat=q.round(5).tolist())
        quat = d.xquat[b].copy()
        return dict(
            time=float(d.time),
            base=dict(
                pos=d.xpos[b].round(4).tolist(),
                quat=quat.round(5).tolist(),
                yaw=float(
                    np.arctan2(2 * (quat[0] * quat[3] + quat[1] * quat[2]), 1 - 2 * (quat[2] ** 2 + quat[3] ** 2))
                ),
                lin_vel=d.qvel[free_v : free_v + 3].round(4).tolist(),
                ang_vel=d.qvel[free_v + 3 : free_v + 6].round(4).tolist(),
                tilt_deg=round(r.tilt_deg(), 2),
                pelvis_height=round(r.pelvis_height(), 4),
                source="not available in this configuration of the real robot (the GR00T real-robot branch sets the base position to zero, the "
                "official odometry depends on the built-in locomotion control); the simulation gives ground truth",
            ),
            joints=joints,
            grippers=grippers,
            ee=ee,
            controller=dict(
                self.groot.state(), fallen=r.fallen, fall=r.fall_info, internal="released (no Unitree state machine)"
            ),
        )

    # ------------------------------------------------------------------------------------------ base
    def base_velocity(self, vx, vy, wz, duration):
        v = vector("vx, vy, wz of base_velocity", [vx, vy, wz], 3)
        T = vector("duration", [duration], 1)[0]
        if T < 0:
            raise ValueError(f"duration must not be negative, got {T}")
        status, reason, applied = self.groot.navigate_cmd(float(v[0]), float(v[1]), float(v[2]), float(T))
        return _result(status, reason, applied)

    # ------------------------------------------------------------------------------------------ joints
    def joints(self, group, positions, duration):
        if group not in GROUPS:
            raise ValueError(f"unknown group {group!r}; available groups: {GROUPS}")
        if group == "head":
            return _result(
                "unsupported",
                "G1 has no neck joints; to look elsewhere, turn the waist (yaw of the torso group) or turn the body",
                None,
            )
        T = vector("duration", [duration], 1)[0]
        if T < 0:
            raise ValueError(f"duration must not be negative, got {T}")
        d, r = self.d, self.robot
        if group in ARM_GROUPS:
            idx = ARM_GROUPS[group]
            q1 = vector(f"{group} joint angles", positions, 7)
            lo, hi = np.array([self.jrange[k][0] for k in idx]), np.array([self.jrange[k][1] for k in idx])
            got = np.clip(q1, lo, hi)
            reasons = []
            if not np.allclose(got, q1):
                bad = [
                    f"{self._arm_joint_names[group][i]} {q1[i]:.3f} → {got[i]:.3f}" for i in range(7) if got[i] != q1[i]
                ]
                reasons.append("outside the joint range, clipped to the limit: " + "; ".join(bad))
            sub = [k - 15 for k in idx]
            q0 = r.arm_target[sub].copy()
            vmax = np.array([JOINT_VMAX[BODY_JOINTS[k].split("_", 1)[1].replace("_joint", "")] for k in idx], float)
            Tmin = float(np.max(np.abs(got - q0) / vmax))
            if T == 0:
                T = Tmin  # 0 means "as fast as the maximum joint speed allows"
            elif T < Tmin:
                reasons.append(
                    f"duration {T:.3f} s would exceed the maximum joint speed (official URDF), extended to {Tmin:.3f} s"
                )
                T = Tmin
            status, why, _ = self.groot.set_upper_body_pose(got, T, joints=sub)
            if status == "rejected":
                return _result("rejected", why)
            return _result(
                "clipped" if reasons else "accepted",
                "; ".join(reasons),
                dict(
                    positions=got.round(5).tolist(),
                    duration=round(float(T), 4),
                    kp=sdk.ARM_GAINS["kp"],
                    kd=sdk.ARM_GAINS["kd"],
                ),
            )
        if group == "torso":
            vals = vector("[pelvis height, roll, pitch, yaw] of torso", positions, 4)
            status, why, applied = self.groot.set_posture(vals[0], vals[1:], T)
            if status == "rejected":
                return _result("rejected", why)
            got = np.array([applied["height"], applied["roll"], applied["pitch"], applied["yaw"]])
            reasons = []
            if status == "clipped":
                rng = [sdk.HEIGHT_RANGE, sdk.RPY_RANGE["roll"], sdk.RPY_RANGE["pitch"], sdk.RPY_RANGE["yaw"]]
                reasons.append(
                    "out of range, clipped to the limit: "
                    + "; ".join(
                        f"{TORSO_NAMES[i]} {vals[i]:.3f} → {got[i]:.3f} (range {list(rng[i])})"
                        for i in range(4)
                        if got[i] != vals[i]
                    )
                )
            return _result(
                status,
                "; ".join(reasons),
                dict(positions=got.round(4).tolist(), names=TORSO_NAMES, duration=round(float(T), 4)),
            )
        if why := self.groot._ready():
            return _result("rejected", why)
        side = HAND_GROUPS[group]
        q1 = vector(f"{group}: 7 motor angles", positions, 7)
        lo, hi = self.hrange[side][:, 0], self.hrange[side][:, 1]
        got = np.clip(q1, lo, hi)
        msg = HandCmd()
        for i, c in enumerate(msg.motor_cmd):
            c.q, c.kp, c.kd, c.mode = float(got[i]), sdk.HAND_EXAMPLE["kp"], sdk.HAND_EXAMPLE["kd"], ris_mode(i)
        self.dex3[side].Write(msg)
        self.grip_plan[side] = None
        self.grip_since[side] = float(d.time)
        reason = (
            ""
            if np.allclose(got, q1)
            else "outside the Dex3 joint range, clipped to the limit: "
            + "; ".join(f"{HAND_JOINTS[side][i]} {q1[i]:.3f} → {got[i]:.3f}" for i in range(7) if got[i] != q1[i])
        )
        return _result(
            "clipped" if reason else "accepted",
            reason + ("; Dex3 moves directly by motor PD, duration is not used" if T else ""),
            dict(positions=got.round(5).tolist(), kp=sdk.HAND_EXAMPLE["kp"], kd=sdk.HAND_EXAMPLE["kd"]),
        )

    # ------------------------------------------------------------------------------------------ hands
    def _hand_pose(self, side, alpha):
        """alpha 0 = open, 1 = closed (the two postures checked in hands.py; the right hand is mirrored by joint direction)."""
        from robocare.robots.hands import HANDS

        opened, closed = np.array(HANDS["g1"]["ends"][0]), np.array(HANDS["g1"]["ends"][1])
        pose = opened + alpha * (closed - opened)
        # right hand: thumb 1, 2 and the four flexion joints have opposite directions; index and middle swap places in the motor
        # order (all flexion joints, same values)
        if side == "right":
            pose = pose * np.array([1, -1, -1, -1, -1, -1, -1])
        return pose

    def _gap_table(self, side):
        """Degree of closing → fingertip distance (clear distance between the thumb group and the other two fingers along the closing
        direction), measured kinematically, computed once per model."""
        if side in self._gap:
            return self._gap[side]
        m, sd = self.m, self._scratch
        r = self.robot
        sd.qpos[:] = self.d.qpos
        alphas = np.linspace(0, 1, 21)
        thumb = [m.body(self.prefix + f"{side}_hand_{n}_link").id for n in ("thumb_1", "thumb_2")]
        others = [
            m.body(self.prefix + f"{side}_hand_{n}_link").id for n in ("index_0", "index_1", "middle_0", "middle_1")
        ]
        gaps = []
        for a in alphas:
            sd.qpos[r.hand_q[side]] = self._hand_pose(side, a)
            mujoco.mj_kinematics(m, sd)
            gaps.append(_tip_gap(m, sd, thumb, others))
        self._gap[side] = (alphas, np.array(gaps), thumb, others)
        return self._gap[side]

    def opening(self, side):
        alphas, gaps, thumb, others = self._gap_table(side)
        return max(0.0, _tip_gap(self.m, self.d, thumb, others))

    def _opening_limit(self, side):
        nominal = self.gspec["g1"]["opening_mm"][1] / 1000
        return min(nominal, float(np.max(self._gap_table(side)[1])))

    def gripper(self, side, opening_m, force_n):
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        o = vector("opening_m", [opening_m], 1)[0]
        f = vector("force_n", [force_n], 1)[0]
        if why := self.groot._ready():
            return _result("rejected", why)
        g = self.gspec["g1"]
        o_lo, o_hi = g["opening_mm"][0] / 1000, self._opening_limit(side)
        f_lo, f_hi = float(g["grip_force_n"][0]), float(g["grip_force_n"][1])
        reasons = []
        o2, f2 = float(np.clip(o, o_lo, o_hi)), float(np.clip(f, f_lo, f_hi))
        if o2 != o:
            reasons.append(f"outside the calibrated {side} opening range, clipped to {o2 * 1000:.1f} mm")
        if f2 != f:
            reasons.append(
                f"grip force outside the spec sheet {g['grip_force_n']} N (status {g['status']}), clipped to {f2} N"
            )
        if f2 > 0:
            info = self.grip_raw(side, o2, torque_for_force(f2), hold_n=GRIP_HOLD_FRACTION * f2)
        else:
            self.grip_plan[side] = self.grip_since[side] = None
            self.robot.command_owners["hand_" + side] = None
            self.robot.hand_cmd[side] = self.robot.hand_cap[side] = None
            info = dict(finger_torque_cap_nm=0.0, kp=0.0, closing=False)
            reasons.append("zero force disables finger drive")
        return _result(
            "clipped" if o2 != o or f2 != f else "accepted",
            "; ".join(reasons),
            dict(opening_m=round(o2, 4), force_n=f2, **info),
        )

    def hold_current(self, group):
        r = self.robot
        if group.startswith("hand_"):
            self.hold_gripper(group[5:])
        elif group == "torso":
            # Freeze an interpolation at its current setpoint. A step command
            # can already be fully dispatched before the body has responded.
            if r.posture_plan is None:
                from scipy.spatial.transform import Rotation

                r.height = float(np.clip(r.pelvis_height(), *sdk.HEIGHT_RANGE))
                pelvis, torso = (self.d.site_xmat[r.imu_site[k]].reshape(3, 3) for k in ("pelvis", "torso"))
                measured = Rotation.from_matrix(pelvis.T @ torso).as_euler("xyz")
                r.rpy = np.array([np.clip(x, *sdk.RPY_RANGE[k]) for x, k in zip(measured, ("roll", "pitch", "yaw"))])
            r.posture_plan = None
            r.settling_posture = False
        else:
            indices = ARM_GROUPS[group]
            q = self.d.qpos[r.body_q[indices]]
            self.groot.set_upper_body_pose(q, 0.0, joints=[i - 15 for i in indices])

    def hold_gripper(self, side):
        r = self.robot
        cmd = r.hand_cmd[side]
        if cmd is not None:
            for c, q in zip(cmd.motor_cmd, self.d.qpos[r.hand_q[side]]):
                c.q = float(q)
        self.grip_plan[side] = self.grip_since[side] = None

    def emergency_stop(self):
        self.groot.emergency_stop()
        for side in self.grip_plan:
            self.grip_plan[side] = self.grip_since[side] = None
            self.robot.hand_cmd[side] = self.robot.hand_cap[side] = None

    def grip_raw(self, side, opening, cap, *, hold_n=None):
        """Ramp to the calibrated closing posture under a torque cap. A blocked
        finger keeps pressing toward its own target within that cap."""
        inertia = self.m.dof_armature[self.robot.hand_v[side]]
        kp, kd = dex3_gains(cap, np.max(inertia))
        command = self.robot.hand_cmd[side]
        plan = self.grip_plan[side]
        if plan and command is not None and plan.get("command") is command and plan["opening"] == opening:
            # A wrapped grasp can read zero clearance while exerting force.
            # Keep its live target and ramp clock on a reissue or force change.
            pose = [motor.q for motor in command.motor_cmd]
        else:
            alphas, gaps, _, _ = self._gap_table(side)
            order = np.argsort(gaps)
            alpha = float(np.interp(opening, gaps[order], alphas[order]))
            closing = opening < self.opening(side) - 1e-3
            opened, closed = self._hand_pose_ends()
            q = self.d.qpos[self.robot.hand_q[side]][1:]
            start = float(np.clip(np.min((q - opened[side][1:]) / (closed[side][1:] - opened[side][1:])), 0, 1))
            pose = self._hand_pose(side, start if closing else alpha)
            plan = dict(opening=opening, alpha=alpha, closing=closing, start=start, t0=float(self.d.time))
        self._hand_write(side, pose, kp, cap, kd)
        self.grip_plan[side] = dict(plan, kp=kp, cap=cap, hold_n=hold_n, command=self.robot.hand_cmd[side])
        self.grip_since[side] = float(self.d.time)
        return dict(
            finger_torque_cap_nm=round(cap, 4),
            kp=round(kp, 3),
            kd=round(kd, 3),
            target_pose=self._hand_pose(side, plan["alpha"]).round(4).tolist(),
            closing=plan["closing"],
        )

    def _hand_write(self, side, pose, kp, cap, kd):
        msg = HandCmd()
        for i, c in enumerate(msg.motor_cmd):
            c.q, c.kp, c.kd, c.mode = float(pose[i]), kp, kd, ris_mode(i)
        self.dex3[side].Write(msg)
        self.robot.hand_cap[side] = None if cap is None else np.full(7, cap)

    def _grip_watch(self):
        """Bound every finger by its requested posture, even if another lags."""
        for side, plan in self.grip_plan.items():
            if not plan or not plan["closing"]:
                continue
            command = self.robot.hand_cmd[side]
            if command is not plan.get("command", command):
                # A direct Dex3 message superseded this high-level trajectory.
                self.grip_plan[side] = self.grip_since[side] = None
                continue
            limit = plan["alpha"]
            if not plan["opening"]:
                # Stop advancing a full grasp once both sides carry load. Further
                # curling can roll a thin object out. Keep the live PD target
                # and torque cap. Never constrain the object or alter contacts.
                if plan["hold_n"] is not None:
                    pressure = _squeeze(self.robot.pad_forces(side))
                    previous = plan.get("squeeze_n", 0.0)
                    weight = min(1.0, self.m.opt.timestep / GRIP_FILTER_S)
                    plan["squeeze_n"] = previous + weight * (pressure - previous)
                    if plan["squeeze_n"] >= plan["hold_n"]:
                        plan["closing"] = False
                # In empty space keep the original zero-clearance limit.
                opened, closed = self._hand_pose_ends()
                o, c = opened[side][1:], closed[side][1:]
                q = self.d.qpos[self.robot.hand_q[side]][1:]
                if np.any((q - o) / (c - o) < limit - 0.01):
                    limit = 1.0
            goal = min(limit, plan["start"] + GRIP_CLOSE_RATE * (self.d.time - plan["t0"]))
            pose = self._hand_pose(side, goal)
            for i, cmd in enumerate(self.robot.hand_cmd[side].motor_cmd):
                cmd.q = float(pose[i])
            if limit == plan["alpha"] and goal >= limit:
                plan["closing"] = False

    def _hand_pose_ends(self):
        return (
            {s: self._hand_pose(s, 0.0) for s in ("left", "right")},
            {s: self._hand_pose(s, 1.0) for s in ("left", "right")},
        )

    # ------------------------------------------------------------------------------------------ busy
    def hand_busy(self, side):
        t0 = self.grip_since[side]
        if t0 is None:
            return False
        elapsed = self.d.time - t0
        plan = self.grip_plan[side]
        if plan and plan["closing"]:
            limit = plan["alpha"] if plan["opening"] else 1.0
            if plan["start"] + GRIP_CLOSE_RATE * (self.d.time - plan["t0"]) < limit:
                return True
        return elapsed < 0.1 or (elapsed < 2.0 and np.max(np.abs(self.d.qvel[self.robot.hand_v[side]])) > 0.05)

    def busy(self):
        d, r = self.d, self.robot
        if r.fallen:
            return False
        if d.time < r.nav_until and np.any(np.abs(r.nav) > 1e-6):
            return True
        if r.posture_plan is not None or getattr(r, "settling_posture", False):
            return True
        if r.arm_plan is not None:
            return True
        return any(self.hand_busy(side) for side in self.grip_since)


def _tip_gap(m, d, thumb, others):
    a = _verts(m, d, thumb)
    b = _verts(m, d, others)
    axis = a.mean(0) - b.mean(0)
    axis /= np.linalg.norm(axis)
    return float((a @ axis).min() - (b @ axis).max())


_SHAPES = {}  # (id of the model, bodies) -> [(geom, its vertices in its own frame)]


def _verts(m, d, bodies):
    """World positions of the vertices of the colliding geoms of `bodies` (mesh vertices; the eight corners of other shapes)."""
    key = (id(m), tuple(bodies))
    shapes = _SHAPES.get(key)
    if shapes is None:
        shapes = []
        for g in np.flatnonzero(
            np.isin(m.geom_bodyid, list(bodies)) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
        ):
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].copy()
            else:
                v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * m.geom_size[g]
            shapes.append((int(g), v))
        _SHAPES[key] = shapes
    return np.concatenate([v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, v in shapes])


def _is_under(m, body, top):
    while body > 0 and body != top:
        body = m.body_parentid[body]
    return body == top


@cache
def _robot_body_names():
    """Compile the optional model only when constructing the first driver, not on import."""
    import warnings

    from .model import _raw

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = compile_spec(_raw())
    names = {raw.body(b).name for b in range(1, raw.nbody)}
    names.discard("pelvis")
    names.add("base")
    return names


_GRIP_TABLE = None


def _grip_table():
    """The Dex3 grip calibration table g1/grip_table.json (written by the calibration tool), read once on first use."""
    global _GRIP_TABLE
    if _GRIP_TABLE is None:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grip_table.json")) as fh:
            _GRIP_TABLE = json.load(fh)
    return _GRIP_TABLE


def torque_for_force(force_n):
    """Normal force on one finger face → torque limit of each finger joint (interpolated in the calibration table; extrapolated
    proportionally outside it)."""
    if force_n <= 0:
        return 0.0
    GRIP = _grip_table()
    forces, torques = np.array(GRIP["force_n"]), np.array(GRIP["torque_nm"])
    if force_n < forces[0]:
        return float(torques[0] * force_n / forces[0])
    if force_n > forces[-1]:
        return float(torques[-1] * force_n / forces[-1])
    return float(np.interp(force_n, forces, torques))
