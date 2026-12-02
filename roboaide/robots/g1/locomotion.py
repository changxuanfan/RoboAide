"""Unitree G1 walking controller: NVIDIA GR00T Decoupled WBC, as run by roboaide/robots/g1/sdk.py (the G1 interface lives in
roboaide/robots/g1/: Driver, GrootWbc with navigate_cmd / base_height_command / torso_orientation_rpy / target_upper_body_pose).
Files: third_party/GR00T-WholeBodyControl (code Apache-2.0, weights NVIDIA Open Model License).

torque_motors turns position actuators into torque motors; it is kept for tools that build a G1 outside build().
"""
import os

import mujoco
import numpy as np
import yaml

from roboaide.paths import ROOT, THIRD_PARTY
ARM_MOTORS = list(range(15, 29))        # motor index: left arm 15-21, right arm 22-28


def torque_motors(spec, names):
    """Turns the position actuators names into motors that output torque directly (torque limits kept). Returns the names of the
    changed actuators."""
    done = []
    for a in spec.actuators:
        if a.name in names:
            a.gainprm[:3] = [1, 0, 0]
            a.biasprm[:3] = [0, 0, 0]
            a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            a.biastype = mujoco.mjtBias.mjBIAS_NONE
            a.ctrllimited = False
            a.ctrlrange = [0, 0]
            done.append(a.name)
    return done


GROOT_DIR = os.path.join(THIRD_PARTY, "GR00T-WholeBodyControl/decoupled_wbc/sim2mujoco/resources/robots/g1")


class G1WalkerGroot:
    """The Decoupled WBC of NVIDIA GR00T whole-body control (code Apache-2.0, weights NVIDIA Open Model License).
    The policy controls only the 12 leg joints and 3 waist joints; the arms are left to the user. The policy observes the angles and
    angular velocities of all 29 joints, so it knows whatever posture the arms are in.
    Reproduced after the official run_mujoco_gear_wbc.py:
        command, 7 values = [vx×2, vy×2, wz×0.5, pelvis height (m, default 0.74), torso roll, pitch, yaw]
        one observation frame, 86 values = command 7, pelvis angular velocity ×0.5, gravity direction 3, 29 joint angles minus
        default angles, 29 joint angular velocities ×0.05, previous action 15; 6 frames kept, oldest first
        a velocity command with norm at most 0.05 uses the Balance policy, otherwise the Walk policy; action 15 values,
        target angle = action × 0.25 + default angle, 50 Hz
        legs kp 150/150/150/200/40/40, kd 2/2/2/4/2/2; waist kp 250, kd 5; in the official simulation script the arms are held in
        position with kp 100, kd 0.5"""

    def __init__(self, model, data, motors, pelvis="pelvis", arm_kp=100.0, arm_kd=0.5):
        import onnxruntime as ort
        cfg = yaml.safe_load(open(os.path.join(GROOT_DIR, "g1_gear_wbc.yaml")))
        self.m, self.d = model, data
        self.kp = np.array(list(cfg["kps"]) + [arm_kp] * 14, float)
        self.kd = np.array(list(cfg["kds"]) + [arm_kd] * 14, float)
        self.low_default = np.array(cfg["default_angles"], float)
        self.cfg = cfg
        self.decimation = int(round(float(cfg["simulation_dt"]) * int(cfg["control_decimation"]) / model.opt.timestep))
        self.act = np.array(motors, int)
        joints = model.actuator_trnid[self.act, 0]
        self.qadr, self.vadr = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.pelvis = model.body(pelvis).id
        free = model.body_jntadr[self.pelvis]
        self.free_q, self.free_v = model.jnt_qposadr[free], model.jnt_dofadr[free]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 3
        self.balance = ort.InferenceSession(os.path.join(GROOT_DIR, "policy/GR00T-WholeBodyControl-Balance.onnx"), opts, providers=["CPUExecutionProvider"])
        self.walk = ort.InferenceSession(os.path.join(GROOT_DIR, "policy/GR00T-WholeBodyControl-Walk.onnx"), opts, providers=["CPUExecutionProvider"])
        self.cmd = np.zeros(3)
        self.height = float(cfg["height_cmd"])
        self.rpy = np.zeros(3)
        self.arm_override = None
        self.reset()

    def default_motor_pos(self):
        return np.concatenate([self.low_default, np.zeros(14)])

    def reset(self):
        self.last_action = np.zeros(15)
        self.target = self.default_motor_pos()
        self.history = [np.zeros(86, np.float32) for _ in range(int(self.cfg["obs_history_len"]))]
        self.count = 0

    def _policy(self):
        d, cfg = self.d, self.cfg
        quat = d.qpos[self.free_q + 3:self.free_q + 7]
        grav = np.zeros(3)
        mujoco.mju_rotVecQuat(grav, np.array([0.0, 0.0, -1.0]), np.array([quat[0], -quat[1], -quat[2], -quat[3]]))
        one = np.zeros(86, np.float32)
        one[0:3] = self.cmd * np.array(cfg["cmd_scale"], float)
        one[3] = self.height
        one[4:7] = self.rpy
        one[7:10] = d.qvel[self.free_v + 3:self.free_v + 6] * cfg["ang_vel_scale"]
        one[10:13] = grav
        one[13:42] = (d.qpos[self.qadr] - self.default_motor_pos()) * cfg["dof_pos_scale"]
        one[42:71] = d.qvel[self.vadr] * cfg["dof_vel_scale"]
        one[71:86] = self.last_action
        self.history.pop(0)
        self.history.append(one)
        obs = np.concatenate(self.history)[None]
        session = self.balance if np.linalg.norm(self.cmd) <= 0.05 else self.walk
        action = session.run(None, {session.get_inputs()[0].name: obs})[0][0].astype(float)
        self.last_action = action
        self.target = np.concatenate([action * cfg["action_scale"] + self.low_default, self.target[15:] if self.target.size == 29 else np.zeros(14)])
        self.target[15:] = 0.0

    def step(self):
        """Computes one step of motor torques and writes them into ctrl; when a policy period is due, runs the policy first. The caller
        then calls mj_step itself."""
        if self.count % self.decimation == 0:
            self._policy()
        self.count += 1
        target = self.target.copy()
        if self.arm_override:
            for k, v in self.arm_override.items():
                target[k] = v
        d = self.d
        tau = self.kp * (target - d.qpos[self.qadr]) - self.kd * d.qvel[self.vadr]
        d.ctrl[self.act] = tau

    def base_state(self):
        d = self.d
        rot = d.xmat[self.pelvis].reshape(3, 3)
        return dict(pos=d.xpos[self.pelvis].copy(), vel_body=rot.T @ d.qvel[self.free_v:self.free_v + 3], yaw_rate=float(d.qvel[self.free_v + 5]),
                    tilt_deg=float(np.degrees(np.arccos(np.clip(rot[2, 2], -1, 1)))))
