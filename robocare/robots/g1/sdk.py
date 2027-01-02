"""The manufacturer interface layer of G1. Configuration: hardware Unitree G1 (29 DoF, Dex3-1 hands), controller NVIDIA GR00T Decoupled
WBC, connected to the real robot as in the source code of NVIDIA's repository (NVlabs/GR00T-WholeBodyControl, decoupled_wbc folder):
    at start-up MotionSwitcherClient loops CheckMode() / ReleaseMode() to release the Unitree built-in locomotion control
    (state_processor.py: "Enter debug mode for real robot"), after which motor commands go directly through rt/lowcmd (unitree_hg
    LowCmd_, one message writes all 29 motors, with CRC; configuration MODE_MACHINE 5, MODE_PR 0) (command_sender.py); state
    subscriptions rt/lowstate and rt/secondary_imu; the hands use rt/dex3/(left|right)/cmd and state.
    The repository uses no LocoClient, sport services, SwitchToUserCtrl, rt/user_lowcmd or rt/arm_sdk; odometry is subscribed only in
    its simulation branch, and the real-robot branch sets the base position to zero.
Unitree's official documentation: once the built-in locomotion control exits, the high-level motion services stop working. Hence
three layers:

1. Low level and state (real whoever the controller is; fields as in the official Basic Services Interface, see
   basic_services_interface in official_docs.yaml)
    LowCmd_   mode_pr (0 = PR, 1 = AB; this model has only PR, AB is not supported), mode_machine (5 = 29 DoF), motor_cmd[35], crc
    MotorCmd_ mode (0 off, 1 on), q, dq, tau, kp, kd; motor torque = tau + kp·(q − angle) + kd·(dq − angular velocity), then clipped
              to the torque limit, computed every simulation step
    LowState_ tick (incremented every 1 ms), imu_state (IMUState_: quaternion w x y z, gyroscope, accelerometer, rpy), motor_state[35]
              (MotorState_: q, dq, ddq, tau_est, temperature[2], vol), wireless_remote[40]; the torso IMU corresponds to rt/secondary_imu
    HandCmd_ / HandState_ / PressSensorState_: rt/dex3/(left|right)/cmd, state; the mode byte of the hand motors follows RIS_Mode
              (id | status<<4 | timeout<<7); PressSensorState_ has pressure[12], temperature[12]
    Every step G1Robot has GR00T compute one LowCmd_ frame (equivalent to publishing it on rt/lowcmd), then executes it.
    Base position and velocity: not available on the real robot in this configuration (the GR00T real-robot branch sets them to
    zero, the official odometry depends on the built-in locomotion control). Odometer.Read() returns 3205; the base in
    Driver.state() is simulation ground truth and labelled as such.

2. Walking and whole-body commands (main interface): GrootWbc. Quantity names as in the NVIDIA source, status vendor_source:
    navigate_cmd = [vx, vy, wz]   m/s, m/s, rad/s; constants.py DEFAULT_NAV_CMD [0, 0, 0]; keyboard_navigation_policy.py:
                                  max_linear_velocity 0.5, max_angular_velocity 0.5, clipped beyond (the policy itself does not
                                  clip); multiplied by cmd_scale [2, 2, 0.5] in the observation
    base_height_command           pelvis height m, constants.py DEFAULT_BASE_HEIGHT 0.74; the source does not clip (limits unknown),
                                  this project clips to 0.24-0.74, measured to be stable
    target_upper_body_pose        upper-body target angles, the upper body interpolates linearly over target_time
                                  (g1_decoupled_whole_body_policy.py, open loop). Here 14 arm joints are given; the upper body in
                                  NVIDIA's real-robot configuration has 17 joints (NUM_UPPER_BODY_JOINTS 17, including 3 waist), see below
    torso_orientation_rpy         input of the lower-body policy (values 4-6 of the observation). In NVIDIA's full stack it is computed
                                  from the upper-body target (waist) (rpy.matrixToRpy(...)), not given by the user directly; we use
                                  the two policy files of sim2mujoco, whose run script run_mujoco_gear_wbc.py changes rpy_cmd directly
                                  from the keyboard (3 to 8), so it may be given directly here (set_torso_rpy); the range is measured by this project
    policy switch activate() / deactivate() (key ']' activates and 'o' deactivates in the real-robot control loop); emergency stop
    emergency_stop() (all body motors pure damping)
    policy selection: ‖navigate_cmd‖ < 0.05 uses the standing balance policy (Balance), otherwise the walking policy (Walk); 50 Hz
    (g1_gear_wbc.yaml: simulation_dt 0.005 × control_decimation 4)
    teleoperation timeout: if no new navigation command arrives within 1.0 s, a safe command (zero velocity) is injected - consistent
    with Unitree's Move, which is valid for 1 s by default
    freq_cmd (step frequency, 1.0-2.0): present in g1_gear_wbc_policy.py, but that line of the observation is commented out and has
    no effect on the policy; not provided here
    Which joints: the GR00T-WholeBodyControl-Balance.onnx and -Walk.onnx we use (sim2mujoco, g1_gear_wbc.yaml num_actions 15) output
    15 values = 12 leg joints + 3 waist joints (both files measured to output shape [batch, 15]): the waist belongs to the lower-body
    policy. The "actions: 12 # lower body actions" in NVIDIA's real-robot configuration is a different split (waist with the upper
    body, 17 upper-body joints), not the two files we use.
    Entering and leaving (Unitree's constraint for custom controllers): the first and last action must be the standard stance.
    activate() takes over only when the robot is in the standard stance; deactivate() first returns to the standard stance, then stops.

3. Unitree LocoClient names: a compatibility layer kept for Unitree's calling conventions; on the real robot running GR00T these calls
   do not go through Unitree's high-level services (the built-in locomotion control is released) but are passed to GrootWbc.
    Kept (same meaning as the GR00T commands): SetVelocity(vx, vy, omega, duration=1), Move(vx, vy, vyaw), Move(vx, vy, vyaw,
    continous_move), StopMove, SwitchMoveMode (client-side switch), Damp (= emergency_stop), ZeroTorque, StandUp (= activate from
    the standard stance).
    Not supported, returning 3205 (request rejected) with last_status unsupported and the reason "the built-in locomotion control is
    not present (the configuration is GR00T with the built-in locomotion control released, running through rt/lowcmd)":
    Start, Squat, Sit, SetFsmId (other than 0 and 1), GetFsmId, GetFsmMode, BalanceStand, ContinuousGait, SetBalanceMode,
    SetSpeedMode, SwitchToUserCtrl, SwitchToInternalCtrl, SetStandHeight / GetStandHeight / HighStand / LowStand (use
    GrootWbc.set_base_height for the standing height), WaveHand, ShakeHand, SetTaskId; likewise rt/arm_sdk (ArmSdk.Write) and odometry.
"""

from dataclasses import dataclass, field

import mujoco
import numpy as np

from robocare import acceleration
from robocare.robots.g1.locomotion import G1WalkerGroot
from robocare.robots.validation import number, vector

from .model import BODY_JOINTS, HAND_JOINTS, LIDAR, PAD_ELEMENTS, PAD_NAMES

# Return codes: 0 success; the generic error codes of DDS services (official DDS Services Interface); 7301-7303 of g1_loco_error.hpp
OK = 0
ERR_TIMEOUT, ERR_NOT_IMPLEMENTED, ERR_PARAM, ERR_REJECTED = 3104, 3203, 3204, 3205
ERR_STATE, ERR_FSM, ERR_TASK = 7301, 7302, 7303
NO_INTERNAL = "unsupported: the built-in locomotion control is not present (the configuration is GR00T with the built-in locomotion control released, running through rt/lowcmd)"

# Official state machine ids (expert section of the Sport Services Interface), only used to recognise an id and give a reason; this
# configuration has no state machine of the built-in locomotion control
FSM_IDS = {
    0: "zero torque",
    1: "damping",
    2: "position-controlled squat",
    3: "position-controlled sit",
    4: "locked stand",
    500: "walk",
    501: "walk (waist 3 DoF)",
    702: "lie down and get up",
    706: "balanced squat and rise",
    801: "run",
    802: "run (ai_sport 8.6 and later)",
    1000: "user control",
    1001: "adaptive stand-up",
}

# The controller's own states
ACTIVE, HOLD, DAMP, ZERO = "active", "hold", "damp", "zero_torque"

# GR00T command ranges
NAV_RANGE = dict(
    vx=(-0.5, 0.5), vy=(-0.5, 0.5), wz=(-0.5, 0.5)
)  # vendor_source: default limits of keyboard_navigation_policy.py
NAV_RANGE_STATUS = "vendor_source: GR00T keyboard_navigation_policy.py max_linear_velocity 0.5, max_angular_velocity 0.5 (the policy itself does not clip)"
CMD_SCALE = (2.0, 2.0, 0.5)
NAV_TIMEOUT_S = 1.0  # teleoperation timeout of g1_decoupled_whole_body_policy.py
HEIGHT_DEFAULT = 0.74
HEIGHT_RANGE = (0.24, 0.74)  # measured: 0.24 → pelvis 0.253, stable; the source does not clip
RPY_RANGE = dict(
    roll=(-0.6, 0.6), pitch=(-0.6, 1.5), yaw=(-1.0, 1.0)
)  # measured range in which the robot stands stably; the source does not clip
ARM_GAINS = dict(kp=100.0, kd=0.5)  # arm position-holding gains of GR00T sim2mujoco run_mujoco_gear_wbc.py
FALL_HEIGHT, FALL_TILT_DEG = 0.18, 60.0
STANCE_TOL = dict(
    tilt_deg=10.0, height_m=0.06
)  # test for the "standard stance": upright, pelvis near 0.747 m, both feet on the ground, still

HAND_EXAMPLE = dict(kp=1.5, kd=0.1)  # grip of g1_dex3_example.cpp
FINGER_DRIVE_MAX = 0.49  # N·m, F-1515-108 maximum when driving
THUMB0_DRIVE_MAX = 0.86  # N·m, F-1515-214 maximum when driving (assuming the thumb base uses this model)
BACKDRIVE_SPEED = 0.05
DAMP_KD = 2.0


# ---------------------------------------------------------------------------------------------------- low-level messages (unitree_hg IDL)
@dataclass
class MotorCmd:
    """MotorCmd_: mode 0 off, 1 on (hand motors use the RIS_Mode byte)."""

    mode: int = 1
    q: float = 0.0
    dq: float = 0.0
    tau: float = 0.0
    kp: float = 0.0
    kd: float = 0.0


@dataclass
class LowCmd:
    """LowCmd_: 35 motor slots; 0-28 are the body motors (Unitree order), 29-34 are unused on the 29-DoF model."""

    mode_pr: int = 0
    mode_machine: int = 5
    motor_cmd: list = field(default_factory=lambda: [MotorCmd(mode=0) for _ in range(35)])
    crc: int = 0


@dataclass
class HandCmd:
    motor_cmd: list = field(default_factory=lambda: [MotorCmd() for _ in range(7)])


def ris_mode(motor_id, status=0x01, timeout=0):
    return (motor_id & 0x0F) | ((status & 0x07) << 4) | ((timeout & 0x01) << 7)


def _check_cmds(cmds, where):
    for i, c in enumerate(cmds):
        if not all(np.isfinite([c.q, c.dq, c.tau, c.kp, c.kd])):
            raise ValueError(f"{where}[{i}] has non-finite numbers: q={c.q} dq={c.dq} tau={c.tau} kp={c.kp} kd={c.kd}")
        if c.kp < 0 or c.kd < 0:
            raise ValueError(f"{where}[{i}]: kp and kd must not be negative: kp={c.kp} kd={c.kd}")


# ---------------------------------------------------------------------------------------------------- one simulated G1
# Reference from 6 s of uncommanded balance with the 29-motor model on a level floor.
# Joint order is BODY_JOINTS. Remove global position and heading, retain the small
# residual roll and pitch. The arm target stays zero to support gravity at this pose.
BALANCED_JOINTS = (
    -0.4193515,
    0.0048934,
    -0.0008100,
    0.7312673,
    -0.3182104,
    -0.0071976,
    -0.4195002,
    -0.0033532,
    -0.0021920,
    0.7385703,
    -0.3253711,
    -0.0014021,
    0.0006986,
    -0.0084835,
    0.0586463,
    0.0320237,
    -0.0015272,
    0.0002748,
    0.0350392,
    0.0005609,
    0.0127734,
    0.0001203,
    0.0319152,
    0.0021120,
    0.0001436,
    0.0350410,
    -0.0005558,
    0.0127738,
    -0.0000346,
)
BALANCED_QUAT = np.array([0.99999410938693, 0.0014288967629, 0.0031208052801, -0.0000044593348])


class G1Robot:
    """Call step() every simulation step: the controller (GR00T, or damping, or zero torque) computes one LowCmd_ frame (equivalent
    to publishing on rt/lowcmd), then the motor PD torques are written into data.ctrl; the two Dex3 hands follow their own HandCmd_."""

    def __init__(self, model, data, prefix=""):
        self.m, self.d, self.prefix = model, data, prefix
        P = prefix
        self.body_act = np.array([model.actuator(P + j).id for j in BODY_JOINTS], int)
        self.hand_act = {
            s: np.array([model.actuator(P + j).id for j in HAND_JOINTS[s]], int) for s in ("left", "right")
        }
        jid = lambda a: model.actuator_trnid[a, 0]
        self.body_q = model.jnt_qposadr[[jid(a) for a in self.body_act]]
        self.body_v = model.jnt_dofadr[[jid(a) for a in self.body_act]]
        self.hand_q = {s: model.jnt_qposadr[[jid(a) for a in self.hand_act[s]]] for s in self.hand_act}
        self.hand_v = {s: model.jnt_dofadr[[jid(a) for a in self.hand_act[s]]] for s in self.hand_act}
        self.limit_hard = {s: model.actuator_forcerange[self.hand_act[s], 1].copy() for s in self.hand_act}
        self.limit_drive = {s: np.array([THUMB0_DRIVE_MAX] + [FINGER_DRIVE_MAX] * 6) for s in self.hand_act}
        self.walker = G1WalkerGroot(model, data, list(self.body_act), pelvis=P + "base")
        self.base = model.body(P + "base").id
        self.pads = {s: [model.sensor(f"{P}{s}_press_{p}").id for p in PAD_NAMES] for s in ("left", "right")}
        self.pad_adr = {s: model.sensor_adr[self.pads[s]] for s in self.pads}
        self.imu = {
            k: model.sensor_adr[model.sensor(P + f"imu-{k}").id]
            for k in (
                "pelvis-angular-velocity",
                "pelvis-linear-acceleration",
                "torso-angular-velocity",
                "torso-linear-acceleration",
            )
        }
        self.imu_site = {k: model.site(P + f"imu_in_{k}").id for k in ("pelvis", "torso")}
        self.mode = ACTIVE  # controller state
        self.fallen = False
        self.fall_info = None
        self.nav = np.zeros(3)
        self.nav_until = -1.0
        self.height = HEIGHT_DEFAULT
        self.rpy = np.zeros(3)  # roll, pitch, yaw (GR00T order)
        self.posture_plan = None  # dict(h0, h1, rpy0, rpy1, t0, T)
        self.settling_posture = False
        self.arm_plan = None  # dict(q0, q1, t0, T): upper-body interpolation
        self.arm_target = np.zeros(14)
        self.hold_q = None  # joint angles the lower body holds when the policy is off
        # motors the caller inserts into rt/lowcmd itself (LowCmd_; slots with mode 1 replace the controller's command in that
        # frame; only for tests and debugging)
        self.override = None
        self.lowcmd = LowCmd()  # the most recently sent LowCmd_
        self.hand_cmd = {"left": None, "right": None}
        self.hand_cap = {"left": None, "right": None}
        self.loco = LocoClient(self)
        self.groot = GrootWbc(self)
        self.arm_sdk = ArmSdk(self)
        self.dex3 = {s: Dex3(self, s) for s in ("left", "right")}
        self.odom = Odometer(self)
        self.motion_switcher = MotionSwitcher(self)
        self.steps = 0
        self.tick0 = 0.0

    # ---------------------------------------------------------------------------------------------- placement
    def place(self, x=0.0, y=0.0, yaw=0.0, z=None):
        """Puts the robot in the standard stance (balanced on both feet, arms down, hands open) at (x, y), heading
        yaw; GR00T takes over from this stance."""
        d, w = self.d, self.walker
        d.qpos[w.free_q : w.free_q + 3] = [x, y, 0.74808354 if z is None else z]
        heading = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        orientation = d.qpos[w.free_q + 3 : w.free_q + 7]
        if z is None:
            mujoco.mju_mulQuat(orientation, heading, BALANCED_QUAT)
        else:
            orientation[:] = heading
        d.qvel[w.free_v : w.free_v + 6] = 0
        d.qpos[self.body_q] = BALANCED_JOINTS if z is None else w.default_motor_pos()
        d.qvel[self.body_v] = 0
        for s in self.hand_q:
            d.qpos[self.hand_q[s]] = 0
            d.qvel[self.hand_v[s]] = 0
        mujoco.mj_forward(self.m, d)
        if z is None:
            # A low fixed slab can raise the supporting surface above world z=0.
            # Only consider broad, horizontal colliders that actually contact a
            # sole sphere. An embedded sphere may hit the underside first, so
            # use the box top instead of the signed penetration in that case.
            m = self.m
            feet = {m.body(self.prefix + s + "_ankle_roll_link").id for s in ("left", "right")}
            lift = 0.0
            for contact in d.contact:
                if contact.dist >= 0 or min(contact.geom) < 0:
                    continue
                for a, b in (contact.geom, contact.geom[::-1]):
                    if m.geom_bodyid[a] not in feet or m.geom_type[a] != mujoco.mjtGeom.mjGEOM_SPHERE:
                        continue
                    if (
                        m.body_weldid[m.geom_bodyid[b]] != 0
                        or m.geom_type[b] != mujoco.mjtGeom.mjGEOM_BOX
                        or abs(d.geom_xmat[b, 8]) < 0.999
                        or min(m.geom_size[b, :2]) < 0.15
                    ):
                        continue
                    top = d.geom_xpos[b, 2] + m.geom_size[b, 2]
                    if 0 < top <= 0.03:
                        lift = max(lift, top)
            if lift > 0:
                d.qpos[w.free_q + 2] += lift
                mujoco.mj_forward(m, d)
        w.reset()
        self.mode, self.fallen, self.fall_info = ACTIVE, False, None
        self.height, self.rpy[:] = HEIGHT_DEFAULT, 0
        self.nav[:], self.nav_until = 0, -1.0
        self.posture_plan = self.arm_plan = None
        self.settling_posture = False
        self.arm_target = np.zeros(14)
        self.override = None

    # ---------------------------------------------------------------------------------------------- state
    def tilt_deg(self):
        r = self.d.xmat[self.base].reshape(3, 3)
        return float(np.degrees(np.arccos(np.clip(r[2, 2], -1, 1))))

    @property
    def command_owners(self):
        # Created lazily so controllers loaded from older checkpoints work too.
        return self.__dict__.setdefault("_command_owners", {})

    def pelvis_height(self):
        return float(self.d.xpos[self.base][2])

    def pad_forces(self, side):
        return self.d.sensordata[self.pad_adr[side]].copy()

    def in_standard_stance(self):
        """Official (Unitree's notes on user development / debug mode): the first and last action of a custom controller must be the
        standard stance. Here the standard stance = upright (tilt < 10°), pelvis within 6 cm of the standing height 0.747 m, both feet
        on the ground (ankle height < 0.1 m and at least 10 N of support each), essentially still (horizontal speed < 0.1 m/s).
        Leg joint angles are not checked: when GR00T stands on its own, the knees bend about 0.44 rad more than the default angle, and
        that is also the standard stance."""
        d = self.d
        why = []
        if self.tilt_deg() > STANCE_TOL["tilt_deg"]:
            why.append(f"tilt {self.tilt_deg():.1f}° > {STANCE_TOL['tilt_deg']}°")
        if abs(self.pelvis_height() - 0.747) > STANCE_TOL["height_m"]:
            why.append(
                f"pelvis {self.pelvis_height():.3f} m, off the standing height 0.747 m by more than {STANCE_TOL['height_m']}"
            )
        ankles = [self.m.body(self.prefix + s + "_ankle_roll_link").id for s in ("left", "right")]
        feet = d.xpos[ankles, 2]
        loads = dict.fromkeys(ankles, 0.0)
        force = np.empty(6)
        for i, contact in enumerate(d.contact):
            if min(contact.geom) < 0 or contact.efc_address < 0:
                continue
            a, b = self.m.geom_bodyid[contact.geom]
            if a not in loads and b not in loads:
                continue
            support = b if a in loads else a
            normal_z = -contact.frame[2] if a in loads else contact.frame[2]
            if self.m.body_weldid[support] != 0 or normal_z < 0.99 or not -0.005 <= contact.pos[2] <= 0.03:
                continue
            mujoco.mj_contactForce(self.m, d, i, force)
            upward = contact.frame.reshape(3, 3)[:, 2] @ force[:3]
            if a in loads:
                loads[a] -= upward
            if b in loads:
                loads[b] += upward
        if min(loads.values()) < 10.0:
            why.append("both feet must carry at least 10 N of vertical load")
        if max(feet) > 0.1:
            why.append(f"not both feet on the ground (ankle height {max(feet):.3f} m)")
        v = d.qvel[self.walker.free_v : self.walker.free_v + 3]
        if np.linalg.norm(v[:2]) > 0.1:
            why.append(f"still moving ({np.linalg.norm(v[:2]):.2f} m/s)")
        return not why, "; ".join(why)

    def moving(self):
        v = self.d.qvel[self.walker.free_v : self.walker.free_v + 6]
        return bool(
            (self.d.time < self.nav_until and np.any(np.abs(self.nav) > 1e-6))
            or np.linalg.norm(v[:2]) > 0.1
            or abs(v[5]) > 0.2
        )

    # ---------------------------------------------------------------------------------------------- every step
    @staticmethod
    def _pd(cmd, q, v):
        return cmd.tau + cmd.kp * (cmd.q - q) + cmd.kd * (cmd.dq - v)

    def step(self):
        d = self.d
        self.steps += 1
        if not self.fallen and (self.pelvis_height() < FALL_HEIGHT or self.tilt_deg() > FALL_TILT_DEG):
            self.fallen = True
            self.fall_info = dict(
                t=round(float(d.time), 3),
                pos=[round(float(x), 3) for x in d.xpos[self.base]],
                tilt_deg=round(self.tilt_deg(), 1),
            )
            self.mode = DAMP  # damping after a fall (this project's protection; on the real robot the custom controller decides)
        cmd = self.lowcmd
        if self.mode == ACTIVE:
            self._groot_frame()
        elif self.mode == HOLD:
            for k in range(29):
                c = cmd.motor_cmd[k]
                c.mode, c.q, c.dq, c.tau = 1, float(self.hold_q[k]), 0.0, 0.0
                c.kp, c.kd = float(self.walker.kp[k]), float(self.walker.kd[k])
        else:
            for k in range(29):
                c = cmd.motor_cmd[k]
                c.mode = 1 if self.mode == DAMP else 0
                c.q, c.dq, c.tau, c.kp, c.kd = 0.0, 0.0, 0.0, 0.0, (DAMP_KD if self.mode == DAMP else 0.0)
        use = list(cmd.motor_cmd[:29])
        if (
            self.override is not None
        ):  # inserted mode-1 slots replace the same motor in the controller's frame (the controller's own message is unchanged)
            for k in range(29):
                if self.override.motor_cmd[k].mode == 1:
                    use[k] = self.override.motor_cmd[k]
        fast = acceleration.current()
        if fast is not None:
            fast.motor_pd(d.ctrl, d.qpos, d.qvel, self.body_q, self.body_v, self.body_act, use)
        else:
            q, v = d.qpos[self.body_q], d.qvel[self.body_v]
            tau = np.array([self._pd(use[k], q[k], v[k]) if use[k].mode == 1 else 0.0 for k in range(29)])
            d.ctrl[self.body_act] = tau  # the model applies the torque limit
        for side in ("left", "right"):
            self._hand_step(side)

    def _groot_frame(self):
        """One GR00T frame: the 15 lower-body joints (legs, waist) get the policy's target angles and gains; the 14 upper-body joints
        get the interpolated target angles with the arm-holding gains of the GR00T simulation script."""
        d, w = self.d, self.walker
        nav = self.nav if d.time < self.nav_until else np.zeros(3)
        p = self.posture_plan
        if p is not None:
            k = min(1.0, (d.time - p["t0"]) / p["T"]) if p["T"] > 0 else 1.0
            self.height = p["h0"] + k * (p["h1"] - p["h0"])
            self.rpy = p["rpy0"] + k * (p["rpy1"] - p["rpy0"])
            if k >= 1.0:
                self.posture_plan = None
        a = self.arm_plan
        dq_arm = np.zeros(14)
        if a is not None:  # each joint has its own start, end, start time and duration
            T = np.maximum(a["T"], 1e-9)
            k = np.clip((d.time - a["t0"]) / T, 0.0, 1.0)
            k[a["T"] <= 0] = 1.0
            self.arm_target = a["q0"] + k * (a["q1"] - a["q0"])
            dq_arm = np.where(k < 1.0, (a["q1"] - a["q0"]) / T, 0.0)
            if np.all(k >= 1.0):
                self.arm_plan = None
        w.cmd = nav.copy()
        w.height = self.height
        w.rpy = self.rpy.copy()
        if w.count % w.decimation == 0:
            w._policy()
            if self.posture_plan is None and getattr(self, "settling_posture", False):
                # Check at policy frequency for a sustained response. Legs are
                # expected to keep moving during a simultaneous walk command.
                if np.linalg.norm(nav) >= 0.05:
                    still = abs(self.pelvis_height() - self.height) < 0.06
                else:
                    still = (
                        np.linalg.norm(d.qvel[w.free_v : w.free_v + 2]) < 0.02
                        and abs(d.qvel[w.free_v + 2]) < 0.012
                        and np.max(np.abs(d.qvel[w.free_v + 3 : w.free_v + 6])) < 0.1
                        and np.max(np.abs(d.qvel[self.body_v[:15]])) < 0.05
                    )
                if not still:
                    self.still_since = None
                elif self.still_since is None:
                    self.still_since = d.time
                elif d.time - self.still_since >= 0.16:
                    self.settling_posture = False
        w.count += 1
        cmd = self.lowcmd
        for k in range(15):
            c = cmd.motor_cmd[k]
            c.mode, c.q, c.dq, c.tau, c.kp, c.kd = 1, float(w.target[k]), 0.0, 0.0, float(w.kp[k]), float(w.kd[k])
        for i, k in enumerate(range(15, 29)):
            c = cmd.motor_cmd[k]
            c.mode, c.q, c.dq, c.tau, c.kp, c.kd = (
                1,
                float(self.arm_target[i]),
                float(dq_arm[i]),
                float(self.arm_ff[i]) if self.arm_ff is not None else 0.0,
                ARM_GAINS["kp"],
                ARM_GAINS["kd"],
            )

    arm_ff = None  # arm feed-forward torques (14) from the caller, none by default (GR00T gives the upper body only target angles)

    def _hand_step(self, side):
        d = self.d
        cmd = self.hand_cmd[side]
        fast = acceleration.current()
        if fast is not None:
            fast.motor_pd(
                d.ctrl,
                d.qpos,
                d.qvel,
                self.hand_q[side],
                self.hand_v[side],
                self.hand_act[side],
                None if cmd is None else cmd.motor_cmd,
                self.limit_drive[side],
                self.limit_hard[side],
                self.hand_cap[side],
                BACKDRIVE_SPEED,
            )
            return
        q, v = d.qpos[self.hand_q[side]], d.qvel[self.hand_v[side]]
        tau = np.zeros(7) if cmd is None else np.array([self._pd(c, q[i], v[i]) for i, c in enumerate(cmd.motor_cmd)])
        top = np.where(
            tau * v < 0,
            np.where(np.abs(v) > BACKDRIVE_SPEED, self.limit_hard[side], self.limit_drive[side]),
            self.limit_drive[side],
        )
        if self.hand_cap[side] is not None:
            top = np.minimum(top, self.hand_cap[side])
        d.ctrl[self.hand_act[side]] = np.clip(tau, -top, top)

    # ---------------------------------------------------------------------------------------------- low level
    def write_lowcmd(self, msg):
        """Inserts a frame into rt/lowcmd: slots with mode 1 replace the same motor in GR00T's frame (on the real robot two processes
        publishing rt/lowcmd at once overwrite each other; this is only for tests and debugging). msg None withdraws it."""
        if msg is None:
            self.override = None
            return OK
        if len(msg.motor_cmd) != 35:
            raise ValueError(f"LowCmd_.motor_cmd needs 35 slots, got {len(msg.motor_cmd)} slots")
        if msg.mode_machine != 5:
            raise ValueError(f"mode_machine must be 5 (29 DoF), got {msg.mode_machine}")
        if msg.mode_pr != 0:
            self.loco.last_reason = "mode_pr = 1 (AB mode, direct control of the parallel-mechanism motors) is not modelled: ankles and waist have only the PR (pitch, roll) joint space"
            return ERR_REJECTED
        _check_cmds(msg.motor_cmd[:29], "motor_cmd")
        self.override = msg
        return OK

    def read_lowstate(self):
        """LowState_: tick, imu_state (pelvis IMU), motor_state[35] (0-28 valid), wireless_remote (40 zeros, no remote control)."""
        d = self.d
        motors = []
        for k in range(35):
            if k < 29:
                motors.append(
                    dict(
                        q=float(d.qpos[self.body_q[k]]),
                        dq=float(d.qvel[self.body_v[k]]),
                        ddq=float(d.qacc[self.body_v[k]]),
                        tau_est=float(d.actuator_force[self.body_act[k]]),
                        temperature=[None, None],
                        vol=None,
                    )
                )
            else:
                motors.append(dict(q=0.0, dq=0.0, ddq=0.0, tau_est=0.0, temperature=[None, None], vol=None))
        return dict(
            tick=int(round((d.time - self.tick0) * 1000)),
            mode_pr=0,
            mode_machine=5,
            imu_state=self.imu_state("pelvis"),
            motor_state=motors,
            wireless_remote=[0] * 40,
            note="temperature and voltage are not modelled, given as None",
        )

    def imu_state(self, where="pelvis"):
        """IMUState_: quaternion (w x y z), gyroscope, accelerometer, rpy. The torso one corresponds to the official rt/secondary_imu."""
        from scipy.spatial.transform import Rotation

        d = self.d
        mat = d.site_xmat[self.imu_site[where]].reshape(3, 3)
        quat = Rotation.from_matrix(mat).as_quat(scalar_first=True)
        g, a = self.imu[f"{where}-angular-velocity"], self.imu[f"{where}-linear-acceleration"]
        return dict(
            quaternion=quat.round(6).tolist(),
            gyroscope=d.sensordata[g : g + 3].round(6).tolist(),
            accelerometer=d.sensordata[a : a + 3].round(6).tolist(),
            rpy=Rotation.from_matrix(mat).as_euler("xyz").round(6).tolist(),
        )


# ---------------------------------------------------------------------------------------------------- 2. GR00T Decoupled WBC (main interface)
class GrootWbc:
    """The command interface of GR00T Decoupled WBC (names as the goal keys in its source). Returns (status, reason, applied): status is
    accepted / clipped / rejected."""

    def __init__(self, robot):
        self.r = robot

    def _ready(self):
        r = self.r
        if r.fallen:
            return f"the robot fell at {r.fall_info['t']} s (tilt {r.fall_info['tilt_deg']}°), the controller is damping; GR00T does not get up by itself"
        if r.mode != ACTIVE:
            return f"GR00T is not running (now {r.mode}); release an emergency stop with op=estop, pressed=false (requires the standard stance)"
        return None

    def navigate_cmd(self, vx, vy, wz, hold_s=NAV_TIMEOUT_S):
        """navigate_cmd = [vx, vy, wz]. GR00T's teleoperation timeout is 1 s: without a new command, the velocity returns to zero after
        hold_s seconds (hold_s defaults to 1 s; it is the duration of the compatibility layer)."""
        bad = self._ready()
        if bad:
            return "rejected", bad, None
        want = vector("navigation velocity", [vx, vy, wz], 3)
        hold_s = number("hold_s", hold_s)
        if hold_s < 0:
            raise ValueError("hold_s must be non-negative")
        lo = np.array([NAV_RANGE[k][0] for k in ("vx", "vy", "wz")])
        hi = np.array([NAV_RANGE[k][1] for k in ("vx", "vy", "wz")])
        got = np.clip(want, lo, hi) if hold_s else np.zeros(3)
        r = self.r
        r.command_owners["base"] = None
        r.nav = got
        r.nav_until = float(r.d.time) + max(0.0, float(hold_s))
        applied = dict(vx=float(got[0]), vy=float(got[1]), wz=float(got[2]), duration=float(hold_s))
        if not hold_s and np.any(want):
            return "clipped", "zero duration requests a stop", applied
        if np.allclose(got, want):
            return "accepted", "", applied
        return (
            "clipped",
            f"outside the GR00T navigation command range ({NAV_RANGE_STATUS}), clipped to {got.round(3).tolist()}",
            applied,
        )

    def set_posture(self, height=None, rpy=None, duration=0.0):
        """base_height_command (m) and torso_orientation_rpy (rad), interpolated linearly over duration."""
        bad = self._ready()
        if bad:
            return "rejected", bad, None
        r = self.r
        h1 = r.height if height is None else number("height", height)
        rpy1 = r.rpy.copy() if rpy is None else vector("rpy", rpy, 3)
        duration = number("duration", duration)
        if duration < 0:
            raise ValueError("posture needs a finite height, three finite angles and a non-negative duration")
        got_h = float(np.clip(h1, *HEIGHT_RANGE))
        got_rpy = np.array(
            [
                np.clip(rpy1[0], *RPY_RANGE["roll"]),
                np.clip(rpy1[1], *RPY_RANGE["pitch"]),
                np.clip(rpy1[2], *RPY_RANGE["yaw"]),
            ]
        )
        r.command_owners["torso"] = None
        r.posture_plan = dict(
            h0=float(r.height), h1=got_h, rpy0=r.rpy.copy(), rpy1=got_rpy, t0=float(r.d.time), T=float(duration)
        )
        r.settling_posture = True
        r.still_since = None
        applied = dict(
            height=got_h,
            roll=float(got_rpy[0]),
            pitch=float(got_rpy[1]),
            yaw=float(got_rpy[2]),
            duration=float(duration),
        )
        clipped = got_h != h1 or not np.allclose(got_rpy, rpy1)
        return (
            ("clipped" if clipped else "accepted"),
            (
                ""
                if not clipped
                else f"out of range, clipped to the limit (pelvis height {list(HEIGHT_RANGE)}, torso {RPY_RANGE}; the GR00T source does not clip, these are the ranges this project measured to stand stably)"
            ),
            applied,
        )

    def set_base_height(self, height, duration=0.0):
        return self.set_posture(height=height, duration=duration)

    def set_torso_rpy(self, roll, pitch, yaw, duration=0.0):
        return self.set_posture(rpy=[roll, pitch, yaw], duration=duration)

    def set_upper_body_pose(self, q14, target_time, joints=None):
        """target_upper_body_pose: target angles of the 14 arm joints (left 7, right 7, Unitree order), reached by linear interpolation
        over target_time seconds (open loop). With joints given as indices (0-13) only those joints change and the interpolation of the
        others continues (the two arms can move independently)."""
        bad = self._ready()
        if bad:
            return "rejected", bad, None
        r = self.r
        idx = np.arange(14) if joints is None else np.asarray(joints)
        if (
            idx.ndim != 1
            or not len(idx)
            or idx.dtype.kind not in "iu"
            or len(set(idx)) != len(idx)
            or np.any(idx < 0)
            or np.any(idx >= 14)
        ):
            raise ValueError("joints must contain distinct motor indices from 0 to 13")
        q1 = vector("arm targets", q14)
        if q1.size not in (idx.size, 14):
            raise ValueError("give one target per selected joint or all 14 arm targets")
        target_time = number("target_time", target_time)
        if target_time < 0:
            raise ValueError("target_time must be non-negative")
        if np.any(idx < 7):
            r.command_owners["arm_left"] = None
        if np.any(idx >= 7):
            r.command_owners["arm_right"] = None
        if r.arm_plan is None:
            r.arm_plan = dict(
                q0=r.arm_target.copy(), q1=r.arm_target.copy(), t0=np.full(14, float(r.d.time)), T=np.zeros(14)
            )
        a = r.arm_plan
        a["q0"][idx] = r.arm_target[idx]
        a["q1"][idx] = q1 if q1.size == idx.size else q1[idx]
        a["t0"][idx] = float(r.d.time)
        a["T"][idx] = float(target_time)
        return "accepted", "", dict(positions=a["q1"][idx].round(5).tolist(), target_time=float(target_time))

    def activate(self):
        """toggle_policy_action → on. Constraint of the official user development mode: the robot must be in the standard stance when
        taken over."""
        r = self.r
        if r.fallen:
            return "rejected", "the robot has fallen, cannot take over", None
        ok, why = r.in_standard_stance()
        if not ok:
            return (
                "rejected",
                f"not in the standard stance, cannot take over (official: the first action of a custom controller must be the standard stance): {why}",
                None,
            )
        r.walker.reset()
        r.mode = ACTIVE
        r.height, r.rpy[:] = HEIGHT_DEFAULT, 0
        r.arm_target = r.d.qpos[r.body_q[15:29]].copy()
        return "accepted", "", dict(mode=ACTIVE)

    def deactivate(self, settle_s=2.0, run=None):
        """toggle_policy_action → off. Official constraint: the last action must be the standard stance. First velocity to zero,
        pelvis back to 0.74, torso upright, arms down (zero angles); run(seconds) is given by the caller (advances the simulation); the
        policy switches off only once in the standard stance, after which the lower body holds its current joint angles."""
        r = self.r
        if r.mode != ACTIVE:
            return "rejected", f"GR00T is not running ({r.mode})", None
        r.nav[:], r.nav_until = 0, -1.0
        self.set_posture(HEIGHT_DEFAULT, [0, 0, 0], 1.0)
        self.set_upper_body_pose(np.zeros(14), 1.5)
        if run is not None:
            run(settle_s)
        ok, why = r.in_standard_stance()
        if not ok:
            return "rejected", f"did not return to the standard stance, control not handed over: {why}", None
        r.hold_q = r.d.qpos[r.body_q].copy()
        r.mode = HOLD
        return "accepted", "", dict(mode=HOLD)

    def emergency_stop(self):
        """Emergency stop: the policy stops, all body motors pure damping (kp 0, kd 2). Available at any time."""
        r = self.r
        r.mode = DAMP
        r.nav[:], r.nav_until = 0, -1.0
        r.posture_plan = r.arm_plan = r.override = None
        r.settling_posture = False
        return (
            "accepted",
            "emergency stop: all body motors output only damping torque, the robot slowly collapses",
            dict(mode=DAMP),
        )

    def state(self):
        r = self.r
        return dict(
            mode=r.mode,
            navigate_cmd=(r.nav if r.d.time < r.nav_until else np.zeros(3)).round(3).tolist(),
            base_height_command=round(r.height, 4),
            torso_orientation_rpy=r.rpy.round(4).tolist(),
            policy="Walk" if np.linalg.norm(r.walker.cmd) > 0.05 else "Balance",
        )


# ---------------------------------------------------------------------------------------------------- 3. Unitree LocoClient compatibility layer
class LocoClient:
    """The names of Unitree's g1::LocoClient, passed to GrootWbc. Returns 0 on success, otherwise an error code; the reason is in
    last_reason, the values used in last_applied."""

    PUBLISHED = [
        "Damp",
        "Start",
        "Squat",
        "Sit",
        "StandUp",
        "ZeroTorque",
        "Move(vx, vy, vyaw)",
        "Move(vx, vy, vyaw, continous_move)",
        "StopMove",
        "ContinuousGait",
        "BalanceStand",
        "GetFsmId",
        "SetFsmId",
        "GetFsmMode",
        "SetVelocity",
        "SetSpeedMode",
        "SwitchToUserCtrl",
        "SwitchToInternalCtrl",
    ]
    KEPT = [
        "SetVelocity",
        "Move",
        "StopMove",
        "SwitchMoveMode",
        "Damp",
        "ZeroTorque",
        "StandUp",
        "SetFsmId(0)",
        "SetFsmId(1)",
    ]
    UNSUPPORTED = [
        "Start",
        "Squat",
        "Sit",
        "SetFsmId (other than 0 and 1)",
        "GetFsmId",
        "GetFsmMode",
        "BalanceStand",
        "ContinuousGait",
        "SetBalanceMode",
        "SetSpeedMode",
        "SwitchToUserCtrl",
        "SwitchToInternalCtrl",
        "SetStandHeight",
        "GetStandHeight",
        "HighStand",
        "LowStand",
        "SetTaskId",
        "WaveHand",
        "ShakeHand",
        "rt/arm_sdk (ArmSdk.Write)",
    ]

    def __init__(self, robot):
        self.r = robot
        self.continous_move = False
        self.last_reason = ""
        self.last_applied = None
        self.last_status = None

    def _ok(self, reason="", applied=None, status="accepted"):
        self.last_reason, self.last_applied, self.last_status = reason, applied, status
        return OK

    def _err(self, code, reason):
        self.last_reason, self.last_applied, self.last_status = reason, None, "rejected"
        return code

    def _no(self, what):
        self.last_status = "unsupported"
        self.last_reason = f"{what}: {NO_INTERNAL}"
        self.last_applied = None
        return ERR_REJECTED

    # kept
    def SetVelocity(self, vx, vy, omega, duration=1.0):
        """Official: duration defaults to 1 s; out-of-range values are clipped automatically (here to the GR00T navigation command
        range, returning 0 with last_status clipped)."""
        status, reason, applied = self.r.groot.navigate_cmd(vx, vy, omega, duration)
        if status == "rejected":
            return self._err(ERR_STATE if self.r.fallen else ERR_REJECTED, reason)
        return self._ok(reason, applied, status)

    def Move(self, vx, vy, vyaw, continous_move=None):
        """Official: valid for only 1 s by default; valid indefinitely when continous_move is true (or continuous response was switched
        on with SwitchMoveMode(True))."""
        cont = self.continous_move if continous_move is None else bool(continous_move)
        return self.SetVelocity(vx, vy, vyaw, 864000.0 if cont else 1.0)

    def StopMove(self):
        return self.SetVelocity(0.0, 0.0, 0.0)

    def SwitchMoveMode(self, flag):
        """In the SDK this is a client-side switch (continous_move_) that decides whether the three-argument form of Move() stays valid
        indefinitely."""
        self.continous_move = bool(flag)
        return self._ok()

    def Damp(self):
        """Damping: GR00T stops, all body motors kp 0, kd 2 (a damping frame sent by the custom controller, same effect as the official
        damping mode; it is GrootWbc.emergency_stop). Can be entered at any time."""
        self.r.groot.emergency_stop()
        return self._ok("damping: all body motors output only damping torque, the robot slowly collapses")

    def ZeroTorque(self):
        """Zero torque: all body motors mode 0."""
        if self.r.moving():
            return self._err(
                ERR_REJECTED,
                "switching to zero torque is not allowed while moving (official: mode switches are restricted while moving; only damping can be entered at any time)",
            )
        self.r.mode = ZERO
        return self._ok("zero torque: all body motors output nothing, the robot falls")

    def StandUp(self):
        """Stand up: GR00T takes over and stands at 0.74 m. Requires being near the standard stance (GR00T does not get up from the
        floor; the official StandUp's locked stand, 702 get-up and 1001 adaptive stand-up all belong to the built-in locomotion control)."""
        r = self.r
        if r.fallen:
            return self._err(
                ERR_STATE,
                f"the robot fell at {r.fall_info['t']} s; the GR00T controller does not get up by itself (702 get-up and 1001 adaptive stand-up belong to the built-in locomotion control)",
            )
        if r.mode == ACTIVE:
            status, reason, applied = r.groot.set_posture(HEIGHT_DEFAULT, [0, 0, 0], 1.0)
            return self._ok("GR00T is already running: stands back up to 0.74 m", applied)
        status, reason, applied = r.groot.activate()
        if status != "accepted":
            return self._err(ERR_STATE, reason + "; GR00T does not get up from a collapsed or sitting posture")
        return self._ok("GR00T takes over from the standard stance", applied)

    def GetFsmId(self):
        """State machine id of the built-in locomotion control; released, so there is none. The controller's own state is in
        GrootWbc.state()."""
        return self._no(
            "GetFsmId (state machine of the built-in locomotion control; GR00T's state is in GrootWbc.state())"
        ), None

    def GetFsmMode(self):
        return self._no("GetFsmMode (standing / moving flag of the built-in locomotion control)"), None

    def SwitchToUserCtrl(self):
        return self._no(
            "SwitchToUserCtrl (GR00T does not use the user development mode; at start-up MotionSwitcher releases the built-in locomotion control and commands go through rt/lowcmd)"
        )

    # not supported (only the built-in locomotion control has these)
    def SetFsmId(self, fsm_id):
        if fsm_id == 0:
            return self.ZeroTorque()
        if fsm_id == 1:
            return self.Damp()
        if fsm_id not in FSM_IDS and not (550000 <= int(fsm_id) < 551000):
            self.last_reason = f"invalid FSM id {fsm_id}"
            self.last_status = "rejected"
            return ERR_FSM
        return self._no(f"SetFsmId({fsm_id}: {FSM_IDS.get(fsm_id, 'dance')})")

    def Start(self):
        return self._no(
            "Start (enter main locomotion control 500); once GR00T has taken over, just give a velocity to walk"
        )

    def Squat(self):
        return self._no("Squat (position-controlled squat 2); to squat use GrootWbc.set_base_height")

    def Sit(self):
        return self._no("Sit (position-controlled sit 3)")

    def BalanceStand(self):
        return self._no(
            "BalanceStand; GR00T uses the standing balance policy automatically when the velocity command norm is < 0.05"
        )

    def ContinuousGait(self, flag):
        return self._no("ContinuousGait (stepping in place at zero velocity)")

    def SetBalanceMode(self, mode):
        return self._no("SetBalanceMode")

    def SetSpeedMode(self, speed_mode):
        if speed_mode not in (0, 1, 2, 3):
            self.last_reason, self.last_status = f"speed_mode must be 0-3, got {speed_mode}", "rejected"
            return ERR_PARAM
        return self._no("SetSpeedMode (maximum speed 1.0 / 2.0 / 2.7 / 3.0 m/s of running mode 801)")

    def SwitchToInternalCtrl(self, mode="LAST"):
        return self._no(
            f"SwitchToInternalCtrl({mode}): this project does not model the Unitree built-in locomotion control"
        )

    def SetStandHeight(self, stand_height):
        return self._no(
            "SetStandHeight (the unit of Unitree's standing height parameter is unclear; HighStand / LowStand pass the uint32 maximum and minimum); use GrootWbc.set_base_height (m) for the standing height"
        )

    def GetStandHeight(self):
        return self._no("GetStandHeight"), None

    def HighStand(self):
        return self._no("HighStand")

    def LowStand(self):
        return self._no("LowStand")

    def SetTaskId(self, task_id):
        return self._no(f"SetTaskId({task_id}) (preset motions such as waving and shaking hands)")

    def WaveHand(self, turn_flag=False):
        return self._no("WaveHand")

    def ShakeHand(self, stage=-1):
        return self._no("ShakeHand")


class MotionSwitcher:
    """The two calls of Unitree's MotionSwitcherClient used when GR00T starts on the real robot: CheckMode() checks whether a mode of
    the built-in locomotion control is active, ReleaseMode() releases it. This simulated configuration starts in the released state:
    CheckMode returns an empty name, ReleaseMode returns 0."""

    def __init__(self, robot):
        self.r = robot

    def CheckMode(self):
        return OK, dict(form="", name="")

    def ReleaseMode(self):
        return OK


class ArmSdk:
    """rt/arm_sdk: while the built-in locomotion control runs, mixes upper-body motor commands in by weight. The built-in locomotion
    control is released, so this topic has no effect."""

    def __init__(self, robot):
        self.r = robot

    def Write(self, msg):
        self.r.loco.last_reason = f"rt/arm_sdk: {NO_INTERNAL}; use GrootWbc.set_upper_body_pose for the arms"
        self.r.loco.last_status = "unsupported"
        return ERR_REJECTED


class Dex3:
    """rt/dex3/<side>/cmd (HandCmd_) and rt/dex3/<side>/state (HandState_). Independent of the body controller; a real channel."""

    def __init__(self, robot, side):
        self.r, self.side = robot, side

    def Write(self, msg):
        if len(msg.motor_cmd) != 7:
            raise ValueError(f"Dex3 has 7 motors per hand, got {len(msg.motor_cmd)} motors")
        _check_cmds(msg.motor_cmd, "motor_cmd")
        self.r.command_owners["hand_" + self.side] = None
        self.r.hand_cmd[self.side] = msg
        self.r.hand_cap[self.side] = None
        return OK

    def Read(self):
        """HandState_: motor_state x 7 (q, dq, tau_est), imu_state (orientation and angular velocity of the palm link; acceleration not
        modelled), press_sensor_state x 9 (PressSensorState_: pressure 12 cells, temperature 12 cells; the normal force of the patch (N)
        is split evenly over its cells, 4 cells for palm and finger pads, 3 for fingertips), power_v, power_a (not modelled, None)."""
        r, side = self.r, self.side
        m, d = r.m, r.d
        motors = [
            dict(
                q=float(d.qpos[r.hand_q[side][i]]),
                dq=float(d.qvel[r.hand_v[side][i]]),
                tau_est=float(d.actuator_force[r.hand_act[side][i]]),
            )
            for i in range(7)
        ]
        forces = r.pad_forces(side)
        press = []
        for name, f in zip(PAD_NAMES, forces):
            n = PAD_ELEMENTS[name]
            press.append(
                dict(
                    name=name, force_n=float(f), pressure=[float(f) / n] * n + [0.0] * (12 - n), temperature=[None] * 12
                )
            )
        palm = m.body(r.prefix + f"{side}_wrist_yaw_link").id
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, palm, vel, 1)
        imu = dict(
            quaternion=d.xquat[palm].round(6).tolist(),
            gyroscope=vel[:3].round(6).tolist(),
            accelerometer=None,
            rpy=None,
        )
        return dict(motor_state=motors, imu_state=imu, press_sensor_state=press, power_v=None, power_a=None)


class Odometer:
    """rt/odommodestate (500 Hz), rt/lf/odommodestate (20 Hz). Official: depends on the locomotion control system, not available in
    development (low-level) mode."""

    def __init__(self, robot):
        self.r = robot

    def Read(self):
        self.r.loco.last_reason = (
            "rt/odommodestate is not available: it depends on the built-in locomotion control; the official Odometer Service "
            "Interface states that it is not available in development (low-level) mode, and in this configuration the built-in "
            "locomotion control is released; the GR00T real-robot branch also sets the base position to zero. In simulation the "
            "base in Driver.state() is ground truth, with its source labelled"
        )
        return ERR_REJECTED, None


def lidar_scan(model, data, prefix="", n_azimuth=360, n_elev=56, exclude_body=None):
    """One point cloud frame of the Livox MID-360: casts rays from the lidar mount (site mid360) on a grid of horizontal 360° ×
    vertical −7° to 52° (in the lidar's own frame). The real lidar scans non-repetitively, 200,000 points per second, 10 Hz; here each
    frame has n_azimuth × n_elev rays (20160 by default, about the number of points in one frame).
    Returns (N×3 world points, distance of each point); rays that hit nothing or fall outside 0.1-40 m are not returned."""
    site = model.site(prefix + "mid360").id
    pos, rot = data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3)
    az = np.radians(np.linspace(0, 360, n_azimuth, endpoint=False))
    el = np.radians(np.linspace(LIDAR["fov_deg"]["vertical"][0], LIDAR["fov_deg"]["vertical"][1], n_elev))
    A, E = np.meshgrid(az, el)
    local = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    vec = local @ rot.T
    n = len(vec)
    geomid = np.zeros(n, np.int32)
    dist = np.zeros(n)
    body = model.body(prefix + "torso_link").id if exclude_body is None else exclude_body
    mujoco.mj_multiRay(model, data, pos, vec.flatten(), None, 1, body, geomid, dist, None, n, LIDAR["range_m"][1])
    ok = (geomid >= 0) & (dist >= LIDAR["range_m"][0]) & (dist <= LIDAR["range_m"][1])
    return pos + vec[ok] * dist[ok, None], dist[ok]
