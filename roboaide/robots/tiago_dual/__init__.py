"""PAL TIAGo++ (omnidirectional base version): model patches, the semantics of the manufacturer's controllers and the common
interface shared by the four robots.

    build() -> mujoco.MjSpec          the patched whole robot (model.py), root body base, free joint reference
    Driver(model, data, prefix="")    common interface; the manufacturer's native controllers are in driver.controllers, named as in the official configuration:
        arm_left_controller, arm_right_controller, torso_controller, head_controller, gripper_left_controller, gripper_right_controller
            .follow_joint_trajectory([dict(positions=[...], velocities=[...] optional, time_from_start=seconds), ...], joint_names=None)
        gripper_left_current_limit_controller, gripper_right_current_limit_controller   .command(0-1)
        mobile_base_controller   .cmd_vel(vx, vy, wz), .set_parameters(max_linear=..., ...)
"""
import math
import os

import mujoco
import numpy as np

from roboaide.paths import ROOT

from . import controllers
from .model import (
    CAMERA,
    FT,
    JOINTS,
    LASER,
    PATCHES,
    PREFIX,
    PROJECT,
    SIDES,
    VENDOR,
    WHEEL_JOINTS,
    WHEEL_MAX_RAD_S,
    WHEELS,
    attach,
    build,
    limits,
    scene,
)

GROUPS = ("arm_left", "arm_right", "torso", "head", "hand_left", "hand_right")
CONTROLLER_OF = dict(arm_left="arm_left_controller", arm_right="arm_right_controller", torso="torso_controller", head="head_controller",
                     hand_left="gripper_left_controller", hand_right="gripper_right_controller")
CONSTRAINTS = dict(arm_left=controllers.ARM_CONSTRAINTS, arm_right=controllers.ARM_CONSTRAINTS, torso=controllers.TORSO_CONSTRAINTS, head=controllers.HEAD_CONSTRAINTS,
                   hand_left=controllers.GRIPPER_CONSTRAINTS, hand_right=controllers.GRIPPER_CONSTRAINTS)
# Tucked posture (for driving): both arms folded in front of the body with the hands above the base; plan outline x −0.36 to 0.36,
# y ±0.28 (set by the shoulder width; the base itself is ±0.25). A collision-free posture searched by the project on the model (the
# dual-arm values of the official play_motion home were not available); equal values left and right mean mirrored
TUCK = [1.570, -0.883, 0.008, 1.116, 2.09, -0.203, -2.09]      # the head can pan ±75° and tilt to either end without touching the arms
HOME = dict(arm_left=list(TUCK), arm_right=list(TUCK), torso=[0.15], head=[0.0, -0.3],
            hand_left=[0.044, 0.044], hand_right=[0.044, 0.044])
FINGER_TRAVEL = 0.045                       # travel per finger (URDF)
MAX_OPENING = 2 * FINGER_TRAVEL


def _status(clipped, reason, applied, unsupported=False):
    if unsupported:
        return dict(status="unsupported", reason=reason, applied=applied)
    return dict(status="clipped" if clipped else "accepted", reason=reason, applied=applied)


def _rejected(reason):
    """The robot has this degree of freedom but cannot do it in its current state (fallen, emergency stop)."""
    return dict(status="rejected", reason=reason, applied=None)


FALL_TILT_DEG = 30.0                        # a base tilt above this counts as fallen
# Wheel back-drive after an emergency stop (motors powered off): the hub motors have gearboxes, and without power turning them has to
# overcome the back-drive torque of gearbox and motor. status derived:
#   the friction of 2.0 N·m in the wheel joint dynamics of the official URDF (omni_base_description wheel.urdf.xacro; originally a
#   Gazebo value) is taken as the back-drive dry friction; 2.0 N·m is 1/3 of the rated output of 6 N·m, within the usual range of
#   back-drive torque relative to rated torque for geared hub motors (engineering experience, not checked against this motor's
#   datasheet). The damping of 1.0 N·m·s/rad given there is not used: at 1.5 m/s the wheel speed is 19.7 rad/s and the viscous torque
#   alone would be 19.7 N·m, more than the motor's rated 6 N·m, so even powered the robot could not reach 1.5 m/s, contradicting the
#   datasheet (the same kind of Gazebo parameter as the damping of 40 in the arm URDF).
#   While powered, this resistance is compensated by the velocity loop and not added; it is added only during an emergency stop.
#   Whether there is a mechanical brake during an emergency stop is not stated officially: unknown
ESTOP_WHEEL_DRAG = dict(friction_nm=2.0, damping_nms=0.0, status="derived", brake="unknown")
# Coasting distance after an emergency stop (measured on level floor)
ESTOP_COAST = {"from_0.5_m_s": dict(distance_m=0.09, time_s=0.38), "from_1.0_m_s": dict(distance_m=0.389, time_s=0.75),
               "from_1.5_m_s": dict(distance_m=0.847, time_s=1.17), "source": "measured in simulation on level floor: emergency stop while driving at constant speed"}


def _numbers(name, values, n=None):
    """Format check: not numbers, wrong count, NaN or infinity -> ValueError (common interface: malformed input always raises ValueError)."""
    flat = values if isinstance(values, (list, tuple)) else [values]
    if values is None or any(v is None for v in flat):
        raise ValueError(f"{name} is missing an argument (got None): {values!r}")
    try:
        arr = np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numbers, got {values!r}") from None
    if n is not None and arr.size != n:
        raise ValueError(f"{name} needs {n} numbers, got {arr.size}: {values!r}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite numbers (NaN or infinity): {arr.tolist()}")
    return arr


def _duration(duration):
    T = float(_numbers("duration", [duration], 1)[0])
    if T < 0:
        raise ValueError(f"duration must not be negative, got {T}")
    return T


class Driver:
    def __init__(self, model, data, prefix=""):
        self.m, self.d, self.prefix = model, data, prefix
        p = prefix
        self.base_body = model.body(p + "base").id
        self.free = model.joint(p + "reference").id
        self.free_q = int(model.jnt_qposadr[self.free])
        self.free_v = int(model.jnt_dofadr[self.free])
        self.groups = {}
        for g, names in JOINTS.items():
            jid = [model.joint(p + n).id for n in names]
            aid = [model.actuator(p + n + "_position").id for n in names]
            self.groups[g] = dict(names=names, qadr=np.array([model.jnt_qposadr[j] for j in jid]), dadr=np.array([model.jnt_dofadr[j] for j in jid]),
                                  act=np.array(aid), ranges=np.array([model.jnt_range[j] for j in jid]),
                                  vmax=np.array([limits(n)[1] for n in names]), effort=np.array([limits(n)[0] for n in names]))
        self.wheel_act = np.array([model.actuator(p + n + "_velocity").id for n in WHEEL_JOINTS])
        self.wheel_dof = np.array([model.jnt_dofadr[model.joint(p + n).id] for n in WHEEL_JOINTS])
        clock = lambda: float(self.d.time)
        self.controllers = {}
        for g in GROUPS:
            G = self.groups[g]
            self.controllers[CONTROLLER_OF[g]] = controllers.JointTrajectoryController(CONTROLLER_OF[g], [p + n for n in G["names"]], G["ranges"], G["vmax"], CONSTRAINTS[g], clock)
        self.base_ctrl = controllers.OmniDriveController(clock, wheel_max=WHEEL_MAX_RAD_S)
        self.controllers["mobile_base_controller"] = self.base_ctrl
        self.current_limit = {s: controllers.CurrentLimitController(f"gripper_{s}_current_limit_controller", VENDOR["gripper_effort_n"][0]) for s in SIDES}
        for s in SIDES:
            self.controllers[f"gripper_{s}_current_limit_controller"] = self.current_limit[s]
        self.sensor = {}
        for s in SIDES:
            for kind in ("force", "torque"):
                sid = model.sensor(p + f"wrist_ft_{s}_{kind}").id
                self.sensor[(s, kind)] = (int(model.sensor_adr[sid]), int(model.sensor_dim[sid]))
        for name in ("base_imu_accel", "base_imu_gyro"):
            sid = model.sensor(p + name).id
            self.sensor[name] = (int(model.sensor_adr[sid]), int(model.sensor_dim[sid]))
        self.ee_site = {s: model.site(p + f"gripper_{s}_grasping_frame").id for s in SIDES}
        self._hold = None                     # the sustained command of base_velocity in the common interface: (vx, vy, wz, end time)
        self._specs = None
        self.estopped = False
        self._forcerange = model.actuator_forcerange.copy()
        self._wheel_drag = None

    # ------------------------------------------------------------------ state
    def emergency_stop(self, pressed=True):
        """Emergency stop (on the real robot the red button on the base): pressed, the motors are disconnected (every actuator output
        limit set to 0, the arms sag under their own weight, the wheels turn freely) and all controllers are cancelled; released, it
        recovers with each controller's desired position = the actual position at that moment."""
        self.estopped = bool(pressed)
        self._limit_set.clear()                                 # the force ranges are rewritten below: the hand limits are written again
        m, d = self.m, self.d
        if self._wheel_drag is None:
            self._wheel_drag = (m.dof_frictionloss[self.wheel_dof].copy(), m.dof_damping[self.wheel_dof].copy())
        if self.estopped:                                       # gearbox back-drive without power: dry friction + viscous drag per wheel (ESTOP_WHEEL_DRAG)
            m.dof_frictionloss[self.wheel_dof] = ESTOP_WHEEL_DRAG["friction_nm"]
            m.dof_damping[self.wheel_dof] = self._wheel_drag[1] + ESTOP_WHEEL_DRAG["damping_nms"]
        else:
            m.dof_frictionloss[self.wheel_dof], m.dof_damping[self.wheel_dof] = self._wheel_drag
        if self.estopped:
            self._hold = None
            for c in self.controllers.values():
                if isinstance(c, controllers.JointTrajectoryController):
                    c.cancel()
            self.base_ctrl.target[:] = 0
            self.base_ctrl.current[:] = 0
            m.actuator_forcerange[:] = 0
        else:
            m.actuator_forcerange[:] = self._forcerange
            for g in GROUPS:
                c = self.controllers[CONTROLLER_OF[g]]
                c.desired = d.qpos[self.groups[g]["qadr"]].copy()
                c.desired_vel[:] = 0
        return dict(estopped=self.estopped)

    def fallen(self):
        rot = self.d.xmat[self.base_body].reshape(3, 3)
        return float(np.degrees(np.arccos(np.clip(rot[2, 2], -1, 1)))) > FALL_TILT_DEG

    def _blocked(self):
        if self.estopped:
            return "emergency stop pressed: motors disconnected; call emergency_stop(False) first"
        if self.fallen():
            return f"the robot has fallen (base tilt above {FALL_TILT_DEG:.0f}°)"
        return None

    def _gains(self, g, G):
        """kp and kv of a group's position actuators, read from the model once (nothing writes them while the robot runs)."""
        c = self.__dict__.setdefault("_gain_cache", {})
        if g not in c:
            m = self.m
            c[g] = (m.actuator_gainprm[G["act"], 0].copy(), -m.actuator_biasprm[G["act"], 2])
        return c[g]

    @property
    def _limit_set(self):
        return self.__dict__.setdefault("_limit_cache", {})

    # ------------------------------------------------------------------ every step
    def step(self):
        m, d = self.m, self.d
        dt = m.opt.timestep
        for g in GROUPS:
            G = self.groups[g]
            ctrl = self.controllers[CONTROLLER_OF[g]]
            q, qd = d.qpos[G["qadr"]], d.qvel[G["dadr"]]
            want, want_v = ctrl.update(q.copy(), qd.copy(), dt)
            kp, kv = self._gains(g, G)
            ff = d.qfrc_bias[G["dadr"]] + m.dof_damping[G["dadr"]] * want_v         # feed-forward of gravity and Coriolis forces and joint viscous damping
            if g.startswith("hand") and not self.estopped:
                limit = self.current_limit[g.split("_")[1]].force_limit()
                if self._limit_set.get(g) != limit:          # written when it changes (the same values every other step)
                    m.actuator_forcerange[G["act"]] = np.c_[-np.full(2, limit), np.full(2, limit)]
                    self._limit_set[g] = limit
            d.ctrl[G["act"]] = want + (kv * want_v + ff) / kp
        if self._hold is not None:
            vx, vy, wz, until = self._hold
            if d.time < until:
                self.base_ctrl.cmd_vel(vx, vy, wz)          # resent every step within the common interface's duration, so the 0.25 s timeout does not trigger
            else:
                self._hold = None
        d.ctrl[self.wheel_act] = self.base_ctrl.update(dt)

    # ------------------------------------------------------------------ common interface
    def capabilities(self):
        if self._specs is None:
            import yaml
            s = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "specs.yaml")))      # this robot's specs.yaml
            self._specs = (s["robot"], s["gripper"])
        specs, grip = self._specs
        groups = {}
        for g in GROUPS:
            G = self.groups[g]
            groups[g] = dict(joints=list(G["names"]), range=G["ranges"].round(4).tolist(), velocity=G["vmax"].tolist(), effort=G["effort"].tolist(),
                             controller=CONTROLLER_OF[g], goal_tolerance=CONSTRAINTS[g]["goal"], goal_time=CONSTRAINTS[g]["goal_time"])
        lo, hi, acc_lo, acc_hi = self.base_ctrl.limits()
        return dict(
            robot="tiago_dual", name=specs["name"], mass_kg=specs["mass_kg"], interface=specs["interface"],
            base=dict(drive="holonomic", controller="mobile_base_controller", max_speed_m_s=specs["base"]["max_speed_m_s"],
                      controller_limit_m_s=float(hi[0]), controller_default_limit_m_s=specs["base"]["controller_default_limit_m_s"],
                      max_accel_m_s2=float(acc_hi[0]), max_yaw_rate_rad_s=float(hi[2]), max_yaw_accel_rad_s2=float(acc_hi[2]),
                      space_limits=dict(self.base_ctrl.config["space"]), cmd_timeout_s=self.base_ctrl.config["cmd_vel_timeout"],
                      wheel_radius_m=VENDOR["wheel_radius"][0], payload_kg=specs["base"]["payload_kg"], traversable_gap_mm=specs["base"]["traversable_gap_mm"],
                      footprint_m=[0.717, 0.497], estop=dict(ESTOP_WHEEL_DRAG, coast=ESTOP_COAST,
                                                               note="the emergency stop powers the motors off (manufacturer semantics), no brake is applied; the wheels coast against the gearbox back-drive torque")),
            groups=groups,
            arm=dict(dof_per_arm=7, reach_m=specs["arm"]["reach_m"], payload_kg=specs["arm"]["payload_kg"]),
            gripper=dict(model=grip["gripper"], opening_m=[0.0, MAX_OPENING], force_n=list(grip["grip_force_n"]), finger_speed_m_s=grip["finger_speed_mm_s"] / 1000,
                         payload_kg=grip["payload_kg"], pad_friction=[0.6, 1.0], current_limit=dict(controller="gripper_<side>_current_limit_controller", type="pal_ros_controllers/CurrentLimitController", type_status="vendor_source",
                                            command="0-1, fraction of the maximum current (16 N)", command_status="unknown (not found in the source; an assumption of the project)")),
            sensors=dict(head_camera=dict(CAMERA, name=self.prefix + "head_front_camera"), wrist_ft=dict(FT, sites=[self.prefix + f"wrist_ft_{s}" for s in SIDES]),
                         base_laser=dict(LASER, sites=[self.prefix + "base_laser_front", self.prefix + "base_laser_rear"]), imu=self.prefix + "base_imu"),
            units=dict(length="m", angle="rad", time="s", force="N", torque="N·m"),
            model_patches=list(PATCHES),
        )

    def state(self):
        d = self.d
        pos = d.xpos[self.base_body].copy()
        rot = d.xmat[self.base_body].reshape(3, 3)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        v_world = d.qvel[self.free_v:self.free_v + 3].copy()
        w_world = d.qvel[self.free_v + 3:self.free_v + 6].copy()            # the free joint's angular velocity is in body coordinates
        v_body = rot.T @ v_world
        joints = {}
        for g in GROUPS:
            G = self.groups[g]
            for i, n in enumerate(G["names"]):
                joints[n] = dict(position=float(d.qpos[G["qadr"][i]]), velocity=float(d.qvel[G["dadr"][i]]), effort=float(d.actuator_force[G["act"][i]]))
        grippers, ee = {}, {}
        for s in SIDES:
            G = self.groups["hand_" + s]
            f = d.sensordata[slice(self.sensor[(s, "force")][0], sum(self.sensor[(s, "force")]))]
            t = d.sensordata[slice(self.sensor[(s, "torque")][0], sum(self.sensor[(s, "torque")]))]
            grippers[s] = dict(opening=float(d.qpos[G["qadr"]].sum()), finger_force=d.actuator_force[G["act"]].tolist(),
                               force_limit=self.current_limit[s].force_limit(), current_limit_ratio=self.current_limit[s].ratio,
                               wrist_ft=dict(force=f.tolist(), torque=t.tolist()))
            site = self.ee_site[s]
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, d.site_xmat[site])
            ee[s] = dict(pos=d.site_xpos[site].tolist(), quat=q.tolist())
        acc = d.sensordata[slice(self.sensor["base_imu_accel"][0], sum(self.sensor["base_imu_accel"]))]
        gyro = d.sensordata[slice(self.sensor["base_imu_gyro"][0], sum(self.sensor["base_imu_gyro"]))]
        wheel_w = d.qvel[self.wheel_dof]
        return dict(
            time=float(d.time),
            base=dict(pos=pos.tolist(), yaw=yaw, quat=d.xquat[self.base_body].tolist(), vel=[float(v_body[0]), float(v_body[1]), float(w_world[2])],
                      vel_world=v_world.tolist(), odom_vel=self.base_ctrl.forward(wheel_w).tolist(), wheel_velocity=wheel_w.tolist(),
                      imu=dict(accel=acc.tolist(), gyro=gyro.tolist()), tilt_deg=float(np.degrees(np.arccos(np.clip(rot[2, 2], -1, 1))))),
            joints=joints, grippers=grippers, ee=ee,
            controllers={n: dict(c.result) for n, c in self.controllers.items() if isinstance(c, controllers.JointTrajectoryController)},
        )

    def base_velocity(self, vx, vy, wz, duration):
        v = _numbers("vx, vy, wz", [vx, vy, wz], 3)
        duration = _duration(duration)
        why = self._blocked()
        if why:
            return _rejected(why)
        applied = self.base_ctrl.limit_command(v)
        clipped = not np.allclose(applied, v, atol=1e-9)
        lo, hi, _, _ = self.base_ctrl.limits()
        why = ""
        if clipped:
            why = (f"outside the limits of mobile_base_controller (per axis {hi.tolist()}, combined {self.base_ctrl.config['space']}; hardware limit {controllers.HARDWARE_MAX_LINEAR} m/s; "
                   f"to go faster call mobile_base_controller.set_parameters(max_linear=...) first)")
        self._hold = (float(applied[0]), float(applied[1]), float(applied[2]), self.d.time + float(duration))
        self.base_ctrl.cmd_vel(*applied)
        return _status(clipped, why, dict(vx=float(applied[0]), vy=float(applied[1]), wz=float(applied[2]), duration=float(duration)))

    def joints(self, group, positions, duration):
        if group not in GROUPS:                        # TIAGo++ has all six groups of the common interface, so there is no unsupported case
            raise ValueError(f"unknown group {group!r}; available groups: {list(GROUPS)}")
        G = self.groups[group]
        q = _numbers(f"{group} positions ({G['names']})", positions, len(G["names"]))
        duration = _duration(duration)
        why = self._blocked()
        if why:
            return _rejected(why)
        reasons = []
        target = np.clip(q, G["ranges"][:, 0], G["ranges"][:, 1])
        if not np.allclose(target, q, atol=1e-9):
            bad = [f"{n} {q[i]:.4f}→{target[i]:.4f}" for i, n in enumerate(G["names"]) if abs(target[i] - q[i]) > 1e-9]
            reasons.append("outside the joint range, clipped to the limit: " + ", ".join(bad))
        now = self.d.qpos[G["qadr"]]
        jtc = self.controllers[CONTROLLER_OF[group]]
        start = np.clip(jtc.desired if jtc.desired is not None else now, G["ranges"][:, 0], G["ranges"][:, 1])
        # smooth quintic (zero velocity and acceleration at both ends), peak velocity = 1.875 × distance ÷ duration; within the official URDF velocity limits
        need = float(np.max(1.875 * np.abs(target - start) / G["vmax"])) if len(target) else 0.0
        T = float(duration)
        if T < need - 1e-9:
            reasons.append(f"duration {T:.3f} s too short: the official velocity limits {G['vmax'].tolist()} need at least {need:.3f} s; extended")
            T = need
        T = max(T, self.m.opt.timestep)
        n = max(2, int(math.ceil(T / 0.05)))
        points = []
        for k in range(1, n + 1):
            s = k / n
            blend = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            dblend = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / T
            points.append(dict(positions=(start + blend * (target - start)).tolist(), velocities=(dblend * (target - start)).tolist(), time_from_start=s * T))
        res = jtc.follow_joint_trajectory(points)
        if not res.get("accepted"):
            raise ValueError(res.get("error_string", "rejected by the controller"))
        return _status(bool(reasons), "; ".join(reasons), dict(positions=target.tolist(), duration=T, controller=CONTROLLER_OF[group]))

    def gripper(self, side, opening_m, force_n):
        if side not in SIDES:
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        o, f = (float(x) for x in _numbers("opening_m, force_n", [opening_m, force_n], 2))
        why = self._blocked()
        if why:
            return _rejected(why)
        reasons = []
        o2 = min(max(o, 0.0), MAX_OPENING)
        if o2 != o:
            reasons.append(f"opening {o:.4f} m outside 0-{MAX_OPENING} m, clipped to {o2:.4f}")
        fmax = VENDOR["gripper_effort_n"][0]
        f2 = min(max(f, 0.0), fmax)
        if f2 != f:
            reasons.append(f"grip force {f:.2f} N outside 0-{fmax} N (one finger face), clipped to {f2:.2f}")
        self.current_limit[side].command(f2 / fmax)
        G = self.groups["hand_" + side]
        start = self.controllers[CONTROLLER_OF["hand_" + side]].desired
        start = np.clip(self.d.qpos[G["qadr"]] if start is None else start, G["ranges"][:, 0], G["ranges"][:, 1])
        target = np.full(2, o2 / 2)
        T = max(float(np.max(np.abs(target - start))) / VENDOR["gripper_velocity"][0], self.m.opt.timestep)
        res = self.controllers[CONTROLLER_OF["hand_" + side]].follow_joint_trajectory([dict(positions=target.tolist(), time_from_start=T)])
        if not res.get("accepted"):
            raise ValueError(res.get("error_string", "rejected by the controller"))
        return _status(bool(reasons), "; ".join(reasons), dict(opening_m=o2, force_n=f2, current_limit_ratio=f2 / fmax, duration=T))

    def busy(self):
        if self._hold is not None:
            return True
        if any(c.busy() for c in self.controllers.values() if isinstance(c, controllers.JointTrajectoryController)):
            return True
        return bool(np.any(np.abs(self.base_ctrl.current) > 1e-6))

    # ------------------------------------------------------------------ other
    def home(self, settle_steps=0):
        """Sets the joints directly to the tucked posture (only at the start); each controller's desired position = now."""
        for g, q in HOME.items():
            G = self.groups[g]
            self.d.qpos[G["qadr"]] = q
            ctrl = self.controllers[CONTROLLER_OF[g]]
            ctrl.desired = np.array(q, float)
            ctrl.desired_vel = np.zeros(len(q))
            ctrl.traj = None
        mujoco.mj_forward(self.m, self.d)
        for _ in range(settle_steps):
            self.step()
            mujoco.mj_step(self.m, self.d)

    def run(self, seconds, after=None):
        """Runs for seconds (each step step() then mj_step); after is a function called after each step. For tests."""
        for _ in range(int(round(seconds / self.m.opt.timestep))):
            self.step()
            mujoco.mj_step(self.m, self.d)
            if after is not None:
                after()

    def camera_image(self, renderer=None, depth=False):
        """One frame of the head camera (head_front_camera). Without renderer a new 640×480 one is created."""
        r = renderer or mujoco.Renderer(self.m, CAMERA["resolution"][1], CAMERA["resolution"][0])
        if depth:
            r.enable_depth_rendering()
        r.update_scene(self.d, camera=self.prefix + "head_front_camera")
        img = r.render()
        if depth:
            r.disable_depth_rendering()
            lo, hi = CAMERA["depth_range_m"]
            img = np.where((img >= lo) & (img <= hi), img, 0.0)                 # 0 outside the range (no reading, as on the real robot)
        return img

    def laser_scan(self, which="front"):
        """One sweep of the base laser (computed on demand, not every step). Returns dict(angles, ranges), inf outside the range."""
        m, d = self.m, self.d
        site = m.site(self.prefix + f"base_laser_{which}").id
        origin = d.site_xpos[site].copy()
        rot = d.site_xmat[site].reshape(3, 3)
        half = math.radians(LASER["fov_deg"] / 2)
        angles = np.arange(-half, half + 1e-9, math.radians(LASER["step_deg"]))
        dirs = (rot @ np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)])).T.copy()
        geomid = np.zeros(len(angles), np.int32)
        dist = np.zeros(len(angles))
        mujoco.mj_multiRay(m, d, origin, dirs.ravel(), None, 1, self.base_body, geomid, dist, None, len(angles), LASER["range_m"][1])
        # the robot's own bodies should be excluded: mj_multiRay excludes only one body, so hits on other parts of the robot (wheels, arms) count as blocked
        lo, hi = LASER["range_m"]
        dist = np.where((dist >= lo) & (dist <= hi), dist, np.inf)
        return dict(angles=angles.tolist(), ranges=dist.tolist())
