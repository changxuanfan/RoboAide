"""Semantics of the manufacturer's controllers (ROS 2 / ros2_control; ROS is not run, the classes and methods have the same names).
Sources:
    joint trajectory controllers   tiago_dual_controller_configuration/config/arm_{left,right}_controller.yaml, torso_controller.yaml,
                     tiago_controller_configuration/config/head_controller.yaml, pal_gripper_controller_configuration/config/gripper_controller.yaml
                     (type joint_trajectory_controller/JointTrajectoryController, command_interfaces [position], interpolate_from_desired_state true,
                      constraints.goal_time 0.6 (head 2.0), stopped_velocity_tolerance 5.0, goal 0.02 per joint (head 0.5))
    base             omni_base_controller_configuration/config/mobile_base_controller.yaml
                     (omni_drive_controller/OmniDriveController, cmd_vel_timeout 0.25, linear x/y ±1.0 m/s, ±1.0 m/s², angular z 2.09 rad/s, 2.09 rad/s²,
                      space: xy 0.7, xz 0.5, yz 0.5, xyz 0.4)
    gripper current limit   pal_gripper_controller_configuration/config/current_limit_controllers_{left,right}.yaml
                     (pal_ros_controllers/CurrentLimitController, two finger motors; type and motor names are vendor_source).
                     The meaning of the command as "a 0-1 fraction of the maximum current" was not found in the source; status unknown,
                     an assumption of the project based on the controller's name

Result codes as in control_msgs/FollowJointTrajectory: SUCCESSFUL 0, INVALID_GOAL -1, INVALID_JOINTS -2, PATH_TOLERANCE_VIOLATED -4,
GOAL_TOLERANCE_VIOLATED -5.
"""

import math
from bisect import bisect_right

import numpy as np

from robocare import acceleration
from robocare.robots.validation import number

SUCCESSFUL, INVALID_GOAL, INVALID_JOINTS, PATH_TOLERANCE_VIOLATED, GOAL_TOLERANCE_VIOLATED = 0, -1, -2, -4, -5
CODE_NAMES = {
    0: "SUCCESSFUL",
    -1: "INVALID_GOAL",
    -2: "INVALID_JOINTS",
    -4: "PATH_TOLERANCE_VIOLATED",
    -5: "GOAL_TOLERANCE_VIOLATED",
}

# official configuration (vendor_source)
ARM_CONSTRAINTS = dict(goal_time=0.6, stopped_velocity_tolerance=5.0, goal=0.02)
TORSO_CONSTRAINTS = dict(goal_time=0.6, stopped_velocity_tolerance=5.0, goal=0.02)
HEAD_CONSTRAINTS = dict(goal_time=2.0, stopped_velocity_tolerance=5.0, goal=0.5)
GRIPPER_CONSTRAINTS = dict(goal_time=0.6, stopped_velocity_tolerance=5.0, goal=0.02)
MOBILE_BASE = dict(
    wheel_radius=0.0762,
    wheel_separation=0.44715,
    wheel_pair_separation=0.488,
    cmd_vel_timeout=0.25,
    linear=dict(
        x=dict(max_velocity=1.0, min_velocity=-1.0, max_acceleration=1.0, min_acceleration=-1.0),
        y=dict(max_velocity=1.0, min_velocity=-1.0, max_acceleration=1.0, min_acceleration=-1.0),
    ),
    angular=dict(z=dict(max_velocity=2.09, min_velocity=-2.09, max_acceleration=2.09, min_acceleration=-2.09)),
    space=dict(xy=0.7, xz=0.5, yz=0.5, xyz=0.4),
)
HARDWARE_MAX_LINEAR = 1.5  # TIAGo OMNI Base datasheet (published); the controller limits can be raised at most to this


class JointTrajectoryController:
    """Semantics of joint_trajectory_controller/JointTrajectoryController:
    follow_joint_trajectory(points) takes a list of trajectory points, each with positions, optional velocities and time_from_start
    (seconds, relative to the start of execution). With positions only, linear interpolation between points; with velocities, cubic
    splines (as the spline interpolation of ros2_control). The first segment starts from the current desired state
    (interpolate_from_desired_state). If within goal_time seconds after the time of the last point all joints are within the goal
    tolerance and slower than stopped_velocity_tolerance, the result is SUCCESSFUL, otherwise GOAL_TOLERANCE_VIOLATED.
    Joint velocity limits per the official URDF: the interpolated desired point moves at most vmax·dt per step (the hardware limit);
    the controller itself does not change the timing for the caller."""

    def __init__(self, name, joints, ranges, vmax, constraints, clock):
        self.name = name
        self.joints = list(joints)
        self.ranges = np.asarray(ranges, float)
        self.vmax = np.asarray(vmax, float)
        self.constraints = dict(constraints)
        self.clock = clock
        self.desired = None
        self.desired_vel = np.zeros(len(joints))
        self.traj = None
        self.result = dict(error_code=SUCCESSFUL, error_string="", state="idle")

    # ---- action interface
    def follow_joint_trajectory(self, points, joint_names=None):
        if joint_names is not None and list(joint_names) != self.joints:
            if sorted(joint_names) != sorted(self.joints):
                return self._reject(
                    INVALID_JOINTS,
                    f"the joint names do not match controller {self.name}, which has {self.joints} (different names)",
                )
            order = [list(joint_names).index(j) for j in self.joints]
            points = [
                dict(
                    p,
                    positions=[p["positions"][i] for i in order],
                    velocities=None if p.get("velocities") is None else [p["velocities"][i] for i in order],
                )
                for p in points
            ]
        if not points:
            return self._reject(INVALID_GOAL, "the trajectory is empty")
        times, pos, vel = [], [], []
        for k, p in enumerate(points):
            q = np.asarray(p.get("positions", ()), float)
            if q.shape != (len(self.joints),) or not np.isfinite(q).all():
                return self._reject(
                    INVALID_GOAL,
                    f"point {k}: positions needs {len(self.joints)} finite numbers, got {p.get('positions')}",
                )
            if np.any(q < self.ranges[:, 0] - 1e-9) or np.any(q > self.ranges[:, 1] + 1e-9):
                bad = [
                    self.joints[i]
                    for i in range(len(q))
                    if not self.ranges[i, 0] - 1e-9 <= q[i] <= self.ranges[i, 1] + 1e-9
                ]
                return self._reject(INVALID_GOAL, f"point {k} is outside the joint range: {bad}")
            t = float(p.get("time_from_start", -1))
            if not math.isfinite(t) or t <= (times[-1] if times else 0.0) - 1e-12:
                return self._reject(
                    INVALID_GOAL, f"point {k}: time_from_start={t} is not an increasing positive number"
                )
            v = p.get("velocities")
            v = None if v is None else np.asarray(v, float)
            if v is not None and (v.shape != q.shape or not np.isfinite(v).all()):
                return self._reject(INVALID_GOAL, f"point {k}: invalid velocities")
            times.append(t)
            pos.append(q)
            vel.append(v)
        start = self.desired.copy()
        start_vel = self.desired_vel.copy()
        self.traj = dict(
            t0=self.clock(),
            times=[0.0] + times,
            pos=[start] + pos,
            vel=[start_vel] + vel,
            cubic=all(v is not None for v in vel),
        )
        self.owner = None
        self.result = dict(error_code=None, error_string="", state="executing")
        return dict(accepted=True)

    def cancel(self):
        if self.traj is not None:
            self.traj = None
            self.desired_vel[:] = 0
            self.result = dict(
                error_code=None, error_string="cancelled, holding the current desired position", state="canceled"
            )

    def _reject(self, code, why):
        self.result = dict(error_code=code, error_string=why, state="rejected")
        return dict(accepted=False, error_code=code, error_string=why)

    # ---- every step
    def sample(self, t):
        tr = self.traj
        times = tr["times"]
        if t >= times[-1]:
            return tr["pos"][-1], np.zeros(len(self.joints))
        k = bisect_right(times, t) - 1
        t0, t1 = times[k], times[k + 1]
        h = t1 - t0
        s = (t - t0) / h
        p0, p1 = tr["pos"][k], tr["pos"][k + 1]
        if tr["cubic"]:
            v0 = tr["vel"][k] if tr["vel"][k] is not None else np.zeros_like(p0)
            v1 = tr["vel"][k + 1]
            h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
            d00, d10 = 6 * s**2 - 6 * s, (3 * s**2 - 4 * s + 1) * h
            d01, d11 = -6 * s**2 + 6 * s, (3 * s**2 - 2 * s) * h
            fast = acceleration.current()
            if fast is not None and h > 0:
                return fast.cubic_sample(p0, v0, p1, v1, h, h00, h10 * h, h01, h11 * h, d00, d10, d01, d11)
            q = h00 * p0 + h10 * h * v0 + h01 * p1 + h11 * h * v1
            dq = (d00 * p0 + d10 * v0 + d01 * p1 + d11 * v1) / h
            return q, dq
        return p0 + s * (p1 - p0), (p1 - p0) / h

    def update(self, q, qd, dt):
        """q, qd: the current joint angles and angular velocities. Returns (desired position, desired velocity)."""
        if self.desired is None:
            self.desired = np.clip(np.asarray(q, float).copy(), self.ranges[:, 0], self.ranges[:, 1])
        if self.traj is not None:
            t = self.clock() - self.traj["t0"]
            want, want_v = self.sample(t)
            fast = acceleration.current()
            if fast is not None and dt > 0 and self.vmax.shape == want.shape:
                self.desired, self.desired_vel = fast.limit_joints(self.desired, want, want_v, self.vmax, dt)
            else:
                gap = want - self.desired
                limited = np.abs(gap) > self.vmax * dt + 1e-12
                step = np.clip(gap, -self.vmax * dt, self.vmax * dt)  # hardware velocity limit
                self.desired = self.desired + step
                self.desired_vel = np.where(limited, step / dt, np.clip(want_v, -self.vmax, self.vmax))
            end = self.traj["times"][-1]
            if t >= end:
                err = np.abs(np.asarray(q) - self.traj["pos"][-1])
                if np.all(err <= self.constraints["goal"]) and np.all(
                    np.abs(qd) <= self.constraints["stopped_velocity_tolerance"]
                ):
                    self.result = dict(
                        error_code=SUCCESSFUL,
                        error_string="",
                        state="succeeded",
                        settle_s=round(t - end, 3),
                        final_error=err.round(4).tolist(),
                    )
                    self.traj = None
                    self.desired_vel[:] = 0
                elif t > end + self.constraints["goal_time"]:
                    worst = int(np.argmax(err))
                    self.result = dict(
                        error_code=GOAL_TOLERANCE_VIOLATED,
                        state="aborted",
                        final_error=err.round(4).tolist(),
                        error_string=f"{self.constraints['goal_time']} s of goal_time passed without reaching the tolerance {self.constraints['goal']}: "
                        f"{self.joints[worst]} is off by {err[worst]:.4f} (whether the output hit its limit or the joint is blocked shows in the torques of state())",
                    )
                    self.traj = None
                    self.desired_vel[:] = 0
        return self.desired, self.desired_vel

    def busy(self):
        return self.traj is not None


class CurrentLimitController:
    """pal_ros_controllers/CurrentLimitController: the current limit of the two finger motors, commanded as a 0-1 fraction. Motor output
    is proportional to current, so this scales the output limit proportionally."""

    def __init__(self, name, max_force):
        self.name = name
        self.max_force = float(max_force)
        self.ratio = 1.0

    def command(self, ratio):
        r = float(ratio)
        if not math.isfinite(r):
            return dict(accepted=False, reason=f"current fraction {ratio} is not a finite number")
        clipped = min(1.0, max(0.0, r))
        self.ratio = clipped
        return dict(accepted=True, applied=clipped, clipped=clipped != r)

    def force_limit(self):
        return self.ratio * self.max_force


class OmniDriveController:
    """Semantics of omni_drive_controller/OmniDriveController (mobile_base_controller).
    cmd_vel(vx, vy, wz): velocity command in the body frame; without a new command for longer than cmd_vel_timeout (0.25 s) the target
    returns to zero. Every step: each axis is clipped to min/max_velocity and its rate of change limited by the acceleration limit; when
    two or three axes move at once, those components are scaled down together to the limit of the matching combination in space (the
    space entries of the official configuration have no comments; they are read from their names as "limit of the combined speed in
    combined motion"); then mecanum inverse kinematics gives the four wheel speeds, and if any wheel speed exceeds the hardware limit all
    four are scaled down together (direction unchanged)."""

    def __init__(self, clock, config=None, wheel_max=None):
        import copy

        self.clock = clock
        self.config = copy.deepcopy(config or MOBILE_BASE)
        self.wheel_max = wheel_max
        self.target = np.zeros(3)
        self.current = np.zeros(3)
        self.stamp = -1e9
        self.limited = np.zeros(3)

    # ---- parameters (the counterpart of ros2 param set)
    def set_parameters(self, max_linear=None, max_angular=None, max_linear_accel=None, space=None):
        """Changes the limits. max_linear above the hardware limit of 1.5 m/s is clipped to 1.5. Returns the values used."""

        def positive(name, value):
            x = number(name, value)
            if x <= 0:
                raise ValueError(f"{name} must be positive")
            return x

        # Validate the whole request before replacing any live limits.
        if max_linear is not None:
            max_linear = positive("max_linear", max_linear)
        if max_angular is not None:
            max_angular = positive("max_angular", max_angular)
        if max_linear_accel is not None:
            max_linear_accel = positive("max_linear_accel", max_linear_accel)
        if space is not None:
            if not isinstance(space, dict) or space.keys() - MOBILE_BASE["space"].keys():
                raise ValueError("space keys must be xy, xz, yz or xyz")
            space = {key: positive(f"space.{key}", value) for key, value in space.items()}

        out = {}
        if max_linear is not None:
            v = min(float(max_linear), HARDWARE_MAX_LINEAR)
            for ax in ("x", "y"):
                self.config["linear"][ax]["max_velocity"], self.config["linear"][ax]["min_velocity"] = v, -v
            out["max_linear"] = v
        if max_angular is not None:
            self.config["angular"]["z"]["max_velocity"], self.config["angular"]["z"]["min_velocity"] = (
                float(max_angular),
                -float(max_angular),
            )
            out["max_angular"] = float(max_angular)
        if max_linear_accel is not None:
            for ax in ("x", "y"):
                self.config["linear"][ax]["max_acceleration"], self.config["linear"][ax]["min_acceleration"] = (
                    float(max_linear_accel),
                    -float(max_linear_accel),
                )
            out["max_linear_accel"] = float(max_linear_accel)
        if space is not None:
            self.config["space"] = dict(space)
            out["space"] = dict(space)
        return out

    def cmd_vel(self, vx, vy, wz):
        v = np.array([vx, vy, wz], float)
        if not np.isfinite(v).all():
            return dict(accepted=False, reason=f"cmd_vel contains non-finite numbers: {v.tolist()}")
        self.target = v
        self.stamp = self.clock()
        return dict(accepted=True)

    def limits(self):
        c = self.config
        lo = np.array(
            [c["linear"]["x"]["min_velocity"], c["linear"]["y"]["min_velocity"], c["angular"]["z"]["min_velocity"]]
        )
        hi = np.array(
            [c["linear"]["x"]["max_velocity"], c["linear"]["y"]["max_velocity"], c["angular"]["z"]["max_velocity"]]
        )
        acc_lo = np.array(
            [
                c["linear"]["x"]["min_acceleration"],
                c["linear"]["y"]["min_acceleration"],
                c["angular"]["z"]["min_acceleration"],
            ]
        )
        acc_hi = np.array(
            [
                c["linear"]["x"]["max_acceleration"],
                c["linear"]["y"]["max_acceleration"],
                c["angular"]["z"]["max_acceleration"],
            ]
        )
        return lo, hi, acc_lo, acc_hi

    def limit_command(self, v):
        """Applies only the velocity limits (per axis + combined), not the acceleration limits. Returns the limited values."""
        lo, hi, _, _ = self.limits()
        return self._limit_velocity(v, lo, hi)

    def _limit_velocity(self, v, lo, hi):
        v = np.clip(np.asarray(v, float), lo, hi)
        moving = tuple(ax for ax, x in zip("xyz", v) if abs(x) > 1e-9)
        cap = self.config.get("space", {}).get("".join(moving)) if len(moving) >= 2 else None
        if cap:
            norm = float(np.linalg.norm(v))
            if norm > cap:
                v = v * (cap / norm)
        return v

    def timed_out(self):
        return self.clock() - self.stamp > self.config["cmd_vel_timeout"]

    def update(self, dt):
        """Returns the four wheel speeds (front left, front right, rear left, rear right, rad/s)."""
        target = np.zeros(3) if self.timed_out() else self.target
        lo, hi, acc_lo, acc_hi = self.limits()
        fast = acceleration.current()
        if (
            fast is not None
            and type(self) is OmniDriveController
            and "_limit_velocity" not in vars(self)
            and lo.dtype == hi.dtype == acc_lo.dtype == acc_hi.dtype == float
        ):
            self.limited, self.current = fast.limit_base(
                self.current, target, lo, hi, acc_lo, acc_hi, self.config.get("space", {}), dt
            )
        else:
            target = self._limit_velocity(target, lo, hi)
            self.limited = target
            self.current = self.current + np.clip(target - self.current, acc_lo * dt, acc_hi * dt)
        wheels = self.inverse(*self.current)
        if self.wheel_max is not None:
            peak = np.abs(wheels).max()
            if peak > self.wheel_max:
                wheels = wheels * (self.wheel_max / peak)
        return wheels

    def inverse(self, vx, vy, wz):
        c = self.config
        k = c["wheel_pair_separation"] / 2 + c["wheel_separation"] / 2
        r = c["wheel_radius"]
        return (
            np.array([vx - vy - k * wz, vx + vy + k * wz, vx + vy - k * wz, vx - vy + k * wz]) / r
        )  # front left, front right, rear left, rear right

    def forward(self, w):
        """Wheel speeds -> body velocity (odometry)."""
        return np.array(self.forward_components(w))

    def forward_components(self, w):
        """Same wheel order for encoder increments and wheel velocities."""
        c = self.config
        k = c["wheel_pair_separation"] / 2 + c["wheel_separation"] / 2
        r = c["wheel_radius"]
        fl, fr, rl, rr = w
        return (fl + fr + rl + rr) / 4 * r, (-fl + fr + rl - rr) / 4 * r, (-fl + fr - rl + rr) / (4 * k) * r

    def busy(self):
        return not self.timed_out() and bool(np.any(self.target != 0)) or bool(np.any(np.abs(self.current) > 1e-6))
