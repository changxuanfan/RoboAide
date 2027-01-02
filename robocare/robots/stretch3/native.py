"""The manufacturer interface layer of Stretch 3: stretch_body semantics implemented in simulation (names, parameters and units as
the manufacturer's).

    robot = StretchBody(model, data, prefix="robot/")
    robot.lift.move_to(0.8)                          # queued
    robot.arm.move_by(0.1, v_m=0.2)                  # queued
    robot.base.translate_by(0.5)                     # queued
    robot.push_command()                             # only now do base, lift and telescoping arm start moving
    robot.end_of_arm.move_to('wrist_yaw', 0.0)       # wrist, gripper and head execute immediately
    robot.end_of_arm.move_to('stretch_gripper', 50)  # gripper command: -100 fully closed ... 0 fingertips just touching ... positive open
    robot.head.move_to('head_pan', -1.0)
    every simulation step call robot.step(), then mj_step.

Manufacturer behaviour (source stretch_body: robot_params_SE3.py, prismatic_joint.py, base.py, stepper.py, stretch_gripper.py,
dynamixel_hello_XL430.py):
  - move_to / move_by: the target is clipped to the soft limits (range_m); v and a are taken as absolute values and clipped to
    motion['max']; if not given, motion['default'] is used.
  - trapezoidal velocity profile: the set point accelerates, cruises and decelerates with v and a (the manufacturer does this in the
    motor firmware; here it is computed every simulation step).
  - contact protection (guarded mode): effort percentage effort_pct = 100 × current / iMax. If during motion the effort rises above
    contact_thresh_pos (positive direction) or falls below contact_thresh_neg (negative direction), the joint stops where it is,
    status['in_guarded_event'] is set and the guarded_event count increases by one. The thresholds default to
    contact_thresh_default, clipped to contact_thresh_max. On by default for lift and telescoping arm; enable_guarded_mode of the
    two wheels is 0 (off) in the SE3 nominal parameters, so the base does not stop on effort by default; base.enable_guarded_mode()
    turns it on.
  - base sentry: with the lift above 0.3 m, the telescoping arm extended more than 0.03 m or the wrist yaw below 2.54 rad (not
    stowed), the velocity and acceleration of translate_by / rotate_by are clipped to 0.1 m/s and 0.15 m/s²; set_velocity is not
    affected (this is how the manufacturer's source does it).
  - gripper overload sentry: once the servo effort exceeds stall_max_effort (20%) with the velocity below stall_min_vel for
    stall_max_time (0.5 s), each sentry run backs off by stall_backoff (2 percentage points) in the opening direction until the
    effort is below the threshold. The manufacturer uses it to protect the servo; the result is a sustained grip force of about a
    fifth of the maximum.
Output: motor output = actuator_force of the MuJoCo actuator, full scale from the manufacturer's currents (params.py: lift 330 N,
telescoping arm 246 N, each wheel 93 N).
"""

import math

import numpy as np

from . import params
from .patch import ARM_JOINTS, DXL_JOINT, GRIP_CTRL, GRIP_FORCE_PER_SLIDE_N, GRIP_SLIDE_FORCE_MAX

STOW_WRIST_YAW = 3.45  # the manufacturer's stow is 3.4; at 3.4 this model's pads press 1.1 mm into the mast, between 3.43 and 3.46 they do not touch, so 3.45
# Lift feed-forward: a fixed value equal to the weight of the lifted part of the patched model (carriage, telescoping arm, wrist,
# gripper) 5.0755 kg × 9.81. The manufacturer's i_feedforward is 1.2 A (about 90 N), calibrated to the real robot's weight; here it is
# set from the model's weight, likewise a fixed value that "does not know what the hand holds".
LIFT_FEEDFORWARD_N = 49.79


def _grip_table():
    import json
    import os

    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grip_table.json")
    return json.load(open(p))["rows"] if os.path.exists(p) else []


GRIP_TABLE = _grip_table()  # grip force calibration table (written by the calibration tool)
VEL_TAU = 0.05  # averaging of the gripper servo velocity reading (s); set by the project
WHEEL_VEL_KV = 0.8  # wheel PI velocity loop (set by the project): proportional N·m·s/rad, on the actuator (implicit)
WHEEL_VEL_KI = 4.0  # integral N·m/rad (computed in Python every step): reaches full torque in about 0.2 s when stalled
WHEEL_J_EFF = (
    24.5 / 2 * 0.0508**2 + 6e-4
)  # whole-vehicle rotational inertia reflected to each wheel, used for acceleration feed-forward
EFFORT_TAU = 0.004  # low-pass of the effort percentage (s; four 1 ms steps, the filter is in time, alpha = dt/(tau+dt)): current sampling is filtered anyway; removes single-step spikes
SENTRY_PERIOD = 0.04  # period of the gripper sentry (the non-asyncio status thread of stretch_body runs at about 25 Hz); set by the project
# Gripper geometry (measured on the patched model): distance between the inner pad faces = APERTURE_AT_ZERO + APERTURE_PER_SLIDE × slide position
APERTURE_AT_ZERO = 0.0263
APERTURE_PER_SLIDE = 3.212
SLIDE_TOUCH = -APERTURE_AT_ZERO / APERTURE_PER_SLIDE  # slide position when the fingertips just touch
SLIDE_OPEN = GRIP_CTRL[1]  # upper limit of the slide joint, 0.04
SQUEEZE_PER_100 = SLIDE_TOUCH - GRIP_CTRL[0]  # slide travel "past closed" at command -100
MODEL_MAX_APERTURE = APERTURE_AT_ZERO + APERTURE_PER_SLIDE * SLIDE_OPEN  # fully open 155 mm
# Each of the two finger joints has a spring of stiffness 1 N·m/rad (in the original model: the spring-steel fingers); through the
# equality constraint (angle = 10 × slide) this is 2 × 1 × 10² = 200 N/m at the slide. The servo position control has to hold it,
# otherwise fully open is 5% short; a feed-forward for the spring force is added
FINGER_SPRING_N_PER_M = 200.0


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class Profile:
    """One-dimensional trapezoidal velocity profile (computed online): set point x with velocity v moves towards target, velocity at
    most vmax, acceleration at most amax, stopping at the target. With vel_mode=True the position is ignored and only the velocity is
    brought to v_target within the acceleration limit."""

    def __init__(self, x=0.0):
        self.x, self.v = float(x), 0.0
        self.target, self.vmax, self.amax = float(x), 0.0, 1.0
        self.active = False
        self.vel_mode = False
        self.v_target = 0.0

    def go(self, target, vmax, amax):
        self.target, self.vmax, self.amax = float(target), abs(float(vmax)), max(abs(float(amax)), 1e-9)
        self.vel_mode, self.active = False, True

    def velocity(self, v_target, amax):
        self.v_target, self.amax = float(v_target), max(abs(float(amax)), 1e-9)
        self.vel_mode, self.active = True, True

    def hold(self, x):
        self.x, self.v, self.target, self.active, self.vel_mode = float(x), 0.0, float(x), False, False

    def step(self, dt):
        if not self.active:
            self.v = 0.0
            return
        if self.vel_mode:
            self.v += _clip(self.v_target - self.v, -self.amax * dt, self.amax * dt)
            self.x += self.v * dt
            if self.v_target == 0.0 and self.v == 0.0:
                self.active = False
            return
        dx = self.target - self.x
        if abs(dx) < 1e-12 and abs(self.v) < self.amax * dt:
            self.hold(self.target)
            return
        # desired velocity limited by the braking distance; decelerate when faster, accelerate when slower
        vdes = math.copysign(min(self.vmax, math.sqrt(2.0 * self.amax * abs(dx))), dx)
        self.v += _clip(vdes - self.v, -self.amax * dt, self.amax * dt)
        nx = self.x + self.v * dt
        if (self.target - nx) * dx <= 0.0:  # passed the target: stop on the target
            self.hold(self.target)
        else:
            self.x = nx


class _Model:
    """Lookup from names to indices, with prefix."""

    def __init__(self, model, data, prefix):
        self.m, self.d, self.prefix = model, data, prefix

    def act(self, name):
        return self.m.actuator(self.prefix + name).id

    def jq(self, name):
        return int(self.m.jnt_qposadr[self.m.joint(self.prefix + name).id])

    def jv(self, name):
        return int(self.m.jnt_dofadr[self.m.joint(self.prefix + name).id])


class PrismaticJoint:
    """Lift and telescoping arm (arm): closed-loop stepper motors, trapezoidal position profile + feed-forward + contact protection on
    the effort percentage."""

    def __init__(self, robot, name, cfg, act, read_pos, read_vel, kp, kv, feedforward_n):
        self.robot, self.name, self.params = robot, name, cfg
        self.m, self.d = robot.m, robot.d
        self.a = act
        self._pos, self._vel = read_pos, read_vel
        self.kp0, self.kv0 = kp, kv
        self.force_max = cfg["force_max_n"]
        self.feedforward = feedforward_n
        self.vel_m, self.accel_m = cfg["motion"]["default"]
        self.soft_motion_limits = dict(hard=list(cfg["range_m"]), user=[None, None], current=list(cfg["range_m"]))
        self.guarded_enabled = bool(cfg["enable_guarded_mode"])
        self.profile = Profile(self._pos())
        self._pending = None
        self._thresh = tuple(cfg["contact_thresh_default"])
        self.stiffness = 1.0
        self._effort = 0.0
        self.status = dict(
            pos=self._pos(),
            vel=0.0,
            effort_pct=0.0,
            force=0.0,
            in_guarded_event=False,
            guarded_event=0,
            is_moving=False,
            motor=dict(in_guarded_event=False, guarded_event=0),
        )

    # ---------------------------------------------------------------- manufacturer calls
    def preset(self, name):
        """Switches the speed preset: slow / default / fast / max."""
        self.vel_m, self.accel_m = self.params["motion"][name]

    def _va(self, v_m, a_m):
        vmax, amax = self.params["motion"]["max"]
        v = self.vel_m if v_m is None else min(abs(v_m), vmax)
        a = self.accel_m if a_m is None else min(abs(a_m), amax)
        return v, a

    def _contact(self, pos, neg):
        dpos, dneg = self.params["contact_thresh_default"][1], self.params["contact_thresh_default"][0]
        mneg, mpos = self.params["contact_thresh_max"]
        p = dpos if pos is None else pos
        n = dneg if neg is None else neg
        return max(n, mneg), min(p, mpos)

    def move_to(
        self,
        x_m,
        v_m=None,
        a_m=None,
        stiffness=None,
        contact_thresh_pos_N=None,
        contact_thresh_neg_N=None,
        req_calibration=True,
        contact_thresh_pos=None,
        contact_thresh_neg=None,
    ):
        lo, hi = self.get_soft_motion_limits()
        x = _clip(float(x_m), lo, hi)
        v, a = self._va(v_m, a_m)
        self._pending = dict(
            kind="pos",
            x=x,
            v=v,
            a=a,
            stiffness=self.stiffness if stiffness is None else _clip(stiffness, 0.0, 1.0),
            thresh=self._contact(contact_thresh_pos, contact_thresh_neg),
        )
        return dict(x=x, v=v, a=a)

    def move_by(
        self,
        x_m,
        v_m=None,
        a_m=None,
        stiffness=None,
        contact_thresh_pos_N=None,
        contact_thresh_neg_N=None,
        req_calibration=True,
        contact_thresh_pos=None,
        contact_thresh_neg=None,
    ):
        base = self.profile.target if (self.profile.active and not self.profile.vel_mode) else self._pos()
        return self.move_to(
            base + float(x_m),
            v_m,
            a_m,
            stiffness,
            contact_thresh_pos_N,
            contact_thresh_neg_N,
            req_calibration,
            contact_thresh_pos,
            contact_thresh_neg,
        )

    def set_velocity(
        self,
        v_m,
        a_m=None,
        stiffness=None,
        contact_thresh_pos_N=None,
        contact_thresh_neg_N=None,
        req_calibration=True,
        contact_thresh_pos=None,
        contact_thresh_neg=None,
    ):
        vmax, amax = self.params["motion"]["max"]
        v = math.copysign(min(abs(v_m), vmax), v_m)
        a = self.accel_m if a_m is None else min(abs(a_m), amax)
        self._pending = dict(
            kind="vel",
            v=v,
            a=a,
            stiffness=self.stiffness if stiffness is None else _clip(stiffness, 0.0, 1.0),
            thresh=self._contact(contact_thresh_pos, contact_thresh_neg),
        )
        return dict(v=v, a=a)

    def stop(self):
        self._pending = None
        self.profile.hold(self._pos())

    def push_command(self):
        cmd, self._pending = self._pending, None
        if cmd is None:
            return
        if self.profile.active:
            pass  # continue from the current set point and velocity (the firmware trajectory continues the same way)
        else:
            self.profile.hold(self._pos())
        self.stiffness = cmd["stiffness"]
        self._thresh = cmd["thresh"]
        self.status["in_guarded_event"] = False
        if cmd["kind"] == "pos":
            self.profile.go(cmd["x"], cmd["v"], cmd["a"])
        else:
            self.profile.velocity(cmd["v"], cmd["a"])

    def get_soft_motion_limits(self):
        return self.soft_motion_limits["current"]

    def set_soft_motion_limit_min(self, x, limit_type="user"):
        self.soft_motion_limits[limit_type][0] = x
        self._update_limits()

    def set_soft_motion_limit_max(self, x, limit_type="user"):
        self.soft_motion_limits[limit_type][1] = x
        self._update_limits()

    def _update_limits(self):
        lo, hi = self.soft_motion_limits["hard"]
        u = self.soft_motion_limits["user"]
        self.soft_motion_limits["current"] = [
            max(lo, u[0]) if u[0] is not None else lo,
            min(hi, u[1]) if u[1] is not None else hi,
        ]

    def enable_guarded_mode(self):
        self.guarded_enabled = True

    def disable_guarded_mode(self):
        self.guarded_enabled = False

    def wait_for_contact(self):
        return self.status["in_guarded_event"]

    # ---------------------------------------------------------------- every simulation step
    def is_moving(self):
        return self.profile.active

    def step(self, dt):
        p = self.profile
        lo, hi = self.get_soft_motion_limits()
        p.step(dt)
        if p.vel_mode and (p.x <= lo and p.v < 0 or p.x >= hi and p.v > 0):
            p.hold(_clip(p.x, lo, hi))
        kp, kv = self.kp0 * self.stiffness, self.kv0 * self.stiffness
        self.m.actuator_gainprm[self.a, 0] = kp
        self.m.actuator_biasprm[self.a, 1:3] = [-kp, -kv]
        if kp > 0:
            self.d.ctrl[self.a] = p.x + (kv * p.v + self.feedforward) / kp
        else:
            self.d.ctrl[self.a] = 0.0
        force = float(self.d.actuator_force[self.a])
        alpha = dt / (EFFORT_TAU + dt)
        self._effort += alpha * (100.0 * force / self.force_max - self._effort)
        if self.guarded_enabled and p.active:
            neg, pos = self._thresh
            if self._effort > pos or self._effort < neg:
                p.hold(self._pos())
                self.status["in_guarded_event"] = True
                self.status["guarded_event"] += 1
                self.status["guard_effort_pct"] = round(self._effort, 1)
        self.status.update(pos=self._pos(), vel=self._vel(), effort_pct=self._effort, force=force, is_moving=p.active)
        self.status["motor"] = dict(
            in_guarded_event=self.status["in_guarded_event"], guarded_event=self.status["guarded_event"]
        )


class Base:
    """Differential-drive base: one closed-loop stepper motor per wheel (position servo); translate_by / rotate_by use a trapezoidal
    position profile, set_velocity a velocity ramp."""

    def __init__(self, robot):
        self.robot = robot
        self.m, self.d, self.n = robot.m, robot.d, robot.n
        self.params = params.BASE
        self.r = params.BASE["wheel_diameter_m"] / 2
        self.b = params.BASE["wheel_separation_m"]
        self.act = dict(left=self.n.act("left_wheel"), right=self.n.act("right_wheel"))
        self.q = dict(left=self.n.jq("joint_left_wheel"), right=self.n.jq("joint_right_wheel"))
        self.v = dict(left=self.n.jv("joint_left_wheel"), right=self.n.jv("joint_right_wheel"))
        self.kp = {k: float(self.m.actuator_gainprm[a, 0]) for k, a in self.act.items()}
        self.kv = {k: -float(self.m.actuator_biasprm[a, 2]) for k, a in self.act.items()}
        self.tmax = params.BASE["wheel_torque_max_nm"]
        self.profile = {k: Profile(self._dist(k)) for k in ("left", "right")}
        self.vel_m, self.accel_m = params.BASE["motion"]["default"]
        self.guarded_enabled = bool(params.BASE["enable_guarded_mode"])
        self.sentry_enabled = True
        self._pending = None
        self._thresh = (
            -params.BASE["contact_thresh"]["translate_default"],
            params.BASE["contact_thresh"]["translate_default"],
        )
        self._effort = dict(left=0.0, right=0.0)
        self._i_term = dict(left=0.0, right=0.0)
        self._v_prev = dict(left=0.0, right=0.0)
        self.status = dict(
            x=0.0,
            y=0.0,
            theta=0.0,
            x_vel=0.0,
            y_vel=0.0,
            theta_vel=0.0,
            in_guarded_event=False,
            guarded_event=0,
            left_wheel=dict(),
            right_wheel=dict(),
            fast_motion_allowed=True,
        )

    def _dist(self, side):
        return float(self.d.qpos[self.q[side]]) * self.r

    def preset(self, name):
        self.vel_m, self.accel_m = params.BASE["motion"][name]

    def _cap(self, v, a, use_sentry):
        vmax, amax = params.BASE["motion"]["max"]
        v = self.vel_m if v is None else min(abs(v), vmax)
        a = self.accel_m if a is None else min(abs(a), amax)
        if use_sentry and self.sentry_enabled and not self.robot.fast_motion_allowed():
            s = params.BASE["sentry"]
            v, a = min(v, s["limit_vel_m"]), min(a, s["limit_accel_m"])
        return v, a

    def _contact(self, contact_thresh, kind):
        c = params.BASE["contact_thresh"]
        t = c[f"{kind}_default"] if contact_thresh is None else abs(contact_thresh)
        t = min(t, c[f"{kind}_max"])
        return (-t, t)

    def translate_by(self, x_m, v_m=None, a_m=None, stiffness=None, contact_thresh_N=None, contact_thresh=None):
        v, a = self._cap(v_m, a_m, True)
        self._pending = dict(
            kind="pos",
            left=float(x_m),
            right=float(x_m),
            v=(v, v),
            a=(a, a),
            thresh=self._contact(contact_thresh, "translate"),
        )
        return dict(x_m=float(x_m), v_m=v, a_m=a)

    def rotate_by(self, x_r, v_r=None, a_r=None, stiffness=None, contact_thresh_N=None, contact_thresh=None):
        half = self.b / 2
        v = None if v_r is None else abs(v_r) * half
        a = None if a_r is None else abs(a_r) * half
        v, a = self._cap(v, a, True)
        arc = float(x_r) * half
        self._pending = dict(
            kind="pos", left=-arc, right=arc, v=(v, v), a=(a, a), thresh=self._contact(contact_thresh, "rotate")
        )
        return dict(x_r=float(x_r), v_r=v / half, a_r=a / half)

    def set_translate_velocity(self, v_m, a_m=None, stiffness=None, contact_thresh_N=None, contact_thresh=None):
        return self.set_velocity(v_m, 0.0, a_m, stiffness, contact_thresh_N, contact_thresh)

    def set_rotational_velocity(self, v_r, a_r=None, stiffness=None, contact_thresh_N=None, contact_thresh=None):
        a = None if a_r is None else abs(a_r) * self.b / 2
        return self.set_velocity(0.0, v_r, a, stiffness, contact_thresh_N, contact_thresh)

    def set_velocity(self, v_m, w_r, a=None, stiffness=None, contact_thresh_N=None, contact_thresh=None):
        """As the manufacturer does it: the linear velocities of the left and right wheels are computed with the unicycle model, then
        each is clipped to the velocity of motion['max'] separately (not both scaled together)."""
        vmax, amax = params.BASE["motion"]["max"]
        half = self.b / 2
        vl, vr = v_m - w_r * half, v_m + w_r * half
        vl_c, vr_c = math.copysign(min(abs(vl), vmax), vl), math.copysign(min(abs(vr), vmax), vr)
        acc = self.accel_m if a is None else min(abs(a), amax)
        # the accelerations of the two wheels are split in proportion to their velocity changes so that both reach speed together
        # (the manufacturer uses the same a for each wheel; here a is likewise the limit)
        dl, dr = abs(vl_c - self.profile["left"].v), abs(vr_c - self.profile["right"].v)
        big = max(dl, dr, 1e-9)
        self._pending = dict(
            kind="vel",
            left=vl_c,
            right=vr_c,
            a=(max(acc * dl / big, 1e-6), max(acc * dr / big, 1e-6)),
            thresh=self._contact(contact_thresh, "translate"),
        )
        return dict(v_left=vl_c, v_right=vr_c, a=acc, clipped=(vl_c != vl or vr_c != vr))

    def stop(self):
        self._pending = None
        for side in ("left", "right"):
            self.profile[side].hold(self._dist(side))

    def enable_guarded_mode(self):
        self.guarded_enabled = True

    def disable_guarded_mode(self):
        self.guarded_enabled = False

    def push_command(self):
        cmd, self._pending = self._pending, None
        if cmd is None:
            return
        self._thresh = cmd["thresh"]
        self.status["in_guarded_event"] = False
        for i, side in enumerate(("left", "right")):
            p = self.profile[side]
            if not p.active:
                p.hold(self._dist(side))
            if cmd["kind"] == "pos":
                start = p.target if (p.active and not p.vel_mode) else p.x
                p.go(start + cmd[side], cmd["v"][i], cmd["a"][i])
            else:
                p.velocity(cmd[side], cmd["a"][i])

    def is_moving(self):
        return any(p.active for p in self.profile.values())

    def step(self, dt):
        for side in ("left", "right"):
            p = self.profile[side]
            p.step(dt)
            a = self.act[side]
            q = float(self.d.qpos[self.q[side]])
            if p.vel_mode and not p.active:  # the velocity ramp reached 0: back to position hold (stop where it is)
                p.hold(q * self.r)
            if not p.vel_mode:
                self._i_term[side], self._v_prev[side] = 0.0, p.v
            if p.vel_mode:
                # velocity mode (the manufacturer's VEL_PID): the proportional term is on the actuator (force = WHEEL_VEL_KV × (ctrl - wheel
                # angular velocity), so the engine includes the velocity derivative in the implicit integration); the integral term and the
                # acceleration feed-forward are computed here every step and folded into ctrl, total torque limited to 4.73 N·m.
                # With a proportional gain of 5 and no integral, a wheel slipping against a wall saturates back and forth between ±4.73
                # (measured at the 2 ms step: 173 sign flips per second, the wheel speed oscillating at 85 Hz): when saturated the engine's
                # implicit term has no effect, the wheel has only 6e-4 kg·m² of inertia and its speed can change by more than 3 rad/s per
                # 2 ms step, far beyond the unsaturated band (0.95 rad/s). With a proportional gain of 0.8 (unsaturated band ±5.9 rad/s, so the torque while slipping stays in the
                # band, implicit and stable), the stall torque is supplied slowly by the integral term (integral limited to ±4.73 against saturation).
                # Slipping at friction 0.35 the torque sign still flips 115 times per second at 2 ms and 62 at 1 ms (0 at 0.5 ms)
                w_sp, w = p.v / self.r, float(self.d.qvel[self.v[side]])
                acc = (p.v - self._v_prev[side]) / dt
                self._v_prev[side] = p.v
                ff = WHEEL_J_EFF * acc / self.r
                self._i_term[side] = _clip(self._i_term[side] + WHEEL_VEL_KI * (w_sp - w) * dt, -self.tmax, self.tmax)
                self.m.actuator_gainprm[a, 0] = WHEEL_VEL_KV
                self.m.actuator_biasprm[a, 1:3] = [0.0, -WHEEL_VEL_KV]
                self.d.ctrl[a] = w_sp + (self._i_term[side] + ff) / WHEEL_VEL_KV
                p.x = q * self.r
            else:
                self.m.actuator_gainprm[a, 0] = self.kp[side]
                self.m.actuator_biasprm[a, 1:3] = [-self.kp[side], -self.kv[side]]
                self.d.ctrl[a] = p.x / self.r + self.kv[side] * (p.v / self.r) / self.kp[side]
            tau = float(self.d.actuator_force[a])
            alpha = dt / (EFFORT_TAU + dt)
            self._effort[side] += alpha * (100.0 * tau / self.tmax - self._effort[side])
        if self.guarded_enabled and self.is_moving():
            neg, pos = self._thresh
            if any(e > pos or e < neg for e in self._effort.values()):
                self.stop()
                self.status["in_guarded_event"] = True
                self.status["guarded_event"] += 1
        d = self.d
        body = self.robot.base_body
        pos = d.xpos[body]
        R = d.xmat[body].reshape(3, 3)
        theta = math.atan2(R[1, 0], R[0, 0])
        # free joint: the first three are the linear velocity in world coordinates, the last three the angular velocity in body
        # coordinates
        v_world = d.qvel[self.robot.free_dof : self.robot.free_dof + 3]
        v_body = R.T @ v_world
        w_world = R @ d.qvel[self.robot.free_dof + 3 : self.robot.free_dof + 6]
        self.status.update(
            x=float(pos[0]),
            y=float(pos[1]),
            theta=theta,
            x_vel=float(v_body[0]),
            y_vel=float(v_body[1]),
            theta_vel=float(w_world[2]),
        )
        for side in ("left", "right"):
            self.status[f"{side}_wheel"] = dict(
                pos=self._dist(side),
                vel=float(self.d.qvel[self.v[side]]) * self.r,
                effort_pct=self._effort[side],
                torque=float(self.d.actuator_force[self.act[side]]),
            )


class DynamixelJoint:
    """Wrist yaw, wrist pitch, wrist roll and the two head axes: servo position control, trapezoidal profile (Dynamixel profile velocity
    / acceleration), limited output. Executed immediately."""

    def __init__(self, robot, name, cfg):
        self.robot, self.name, self.params = robot, name, cfg
        self.m, self.d = robot.m, robot.d
        self.a = robot.n.act(name)
        self.qa = robot.n.jq(DXL_JOINT[name])
        self.va = robot.n.jv(DXL_JOINT[name])
        self.vel_r, self.accel_r = cfg["motion"]["default"]
        self.range = cfg["range_rad"]
        self.profile = Profile(self.d.qpos[self.qa])
        self.status = dict(pos=float(self.d.qpos[self.qa]), vel=0.0, effort=0.0, stall_overload=False)
        self._over_since = None

    def preset(self, name):
        self.vel_r, self.accel_r = self.params["motion"][name]

    def move_to(self, x_r, v_r=None, a_r=None):
        vmax, amax = self.params["motion"]["max"]
        x = _clip(float(x_r), *self.range)
        v = self.vel_r if v_r is None else min(abs(v_r), vmax)
        a = self.accel_r if a_r is None else min(abs(a_r), amax)
        if not self.profile.active:
            self.profile.hold(self.d.qpos[self.qa])
        self.profile.go(x, v, a)
        return dict(x_r=x, v_r=v, a_r=a)

    def move_by(self, x_r, v_r=None, a_r=None):
        start = self.profile.target if self.profile.active else float(self.d.qpos[self.qa])
        return self.move_to(start + float(x_r), v_r, a_r)

    def stop(self):
        self.profile.hold(self.d.qpos[self.qa])

    def is_moving(self):
        return self.profile.active

    def step(self, dt):
        self.profile.step(dt)
        self.d.ctrl[self.a] = self.profile.x
        tmax = self.m.actuator_forcerange[self.a, 1]
        self.status.update(
            pos=float(self.d.qpos[self.qa]),
            vel=float(self.d.qvel[self.va]),
            effort=100.0 * float(self.d.actuator_force[self.a]) / tmax,
        )


class StretchGripper:
    """SG3 gripper: the command is a percentage (pos_pct of stretch_body). -100 fully closed (past contact, maximum grip force), 0
    fingertips just touching, positive open; opening = 0.09 / 70 × command (GripperConversion). The servo velocity unit is rad/s, about
    19.9 percentage points per radian."""

    def __init__(self, robot):
        self.robot = robot
        self.m, self.d = robot.m, robot.d
        self.params = params.GRIPPER
        self.a = robot.n.act("gripper")
        self.kp = float(self.m.actuator_gainprm[self.a, 0])
        self.qa = robot.n.jq("joint_gripper_slide")
        self.va = robot.n.jv("joint_gripper_slide")
        self.vel_r, self.accel_r = params.GRIPPER["motion"]["default"]
        self.pct_max_open = min(params.GRIPPER["pct_max_open"], params.gripper_aperture_to_pct(MODEL_MAX_APERTURE))
        self.profile = Profile(self.slide_to_pct(float(self.d.qpos[self.qa])))
        self.poses = dict(zero=0.0, open=self.pct_max_open, close=-100.0)
        self.force_limit_n = params.GRIPPER["grip_force_max_n"]
        self.calibrated = True
        self.overload_sentry = params.GRIPPER["overload_sentry"]
        self._over_since = None
        self._vel = 0.0
        self._sentry_t = 0.0
        self.status = dict(
            pos_pct=self.profile.x,
            vel=0.0,
            effort=0.0,
            stall_overload=False,
            backoffs=0,
            gripper_conversion=dict(aperture_m=params.gripper_pct_to_aperture(self.profile.x)),
        )

    @staticmethod
    def pct_to_slide(pct):
        if pct >= 0:
            return _clip(
                SLIDE_TOUCH + params.gripper_pct_to_aperture(pct) / APERTURE_PER_SLIDE, SLIDE_TOUCH, SLIDE_OPEN
            )
        return SLIDE_TOUCH + max(pct, -100.0) / 100.0 * SQUEEZE_PER_100

    @staticmethod
    def slide_to_pct(s):
        if s >= SLIDE_TOUCH:
            return params.gripper_aperture_to_pct((s - SLIDE_TOUCH) * APERTURE_PER_SLIDE)
        return 100.0 * (s - SLIDE_TOUCH) / SQUEEZE_PER_100

    def preset(self, name):
        self.vel_r, self.accel_r = params.GRIPPER["motion"][name]

    def set_force_limit(self, force_n):
        """Not a manufacturer call: the manufacturer has no force command (the servo output limit is a PWM limit). force_n of the common
        interface goes here: the desired one-side force on a finger face. While closing, every step inverts the calibration table for
        the current opening (grip_table.json: finger face force = a(opening) × slide output limit + b(opening)) to get the slide output
        limit; while opening, full output is used (otherwise the finger springs cannot be pushed open)."""
        f = _clip(float(force_n), 0.0, params.GRIPPER["grip_force_max_n"])
        self.force_limit_n = f
        return f

    def _cap_for(self, slide):
        """The slide output limit needed for a one-side finger face force of force_limit_n at the current opening (clipped to the
        servo's maximum). Each row of the calibration table is one opening: output limit → finger face force (measured, piecewise
        linear); the two neighbouring rows are each inverted, then interpolated by slide position."""
        t = GRIP_TABLE
        if not (self.calibrated and t):
            return GRIP_SLIDE_FORCE_MAX * self.force_limit_n / params.GRIPPER["grip_force_max_n"]
        xs = [r["slide_m"] for r in t]
        caps = [float(np.interp(self.force_limit_n, r["forces"], r["caps"])) for r in t]
        return _clip(float(np.interp(slide, xs, caps)), 0.0, GRIP_SLIDE_FORCE_MAX)

    def max_force_at(self, slide):
        """The one-side finger face force at this opening with the servo at full output (calibration table)."""
        t = GRIP_TABLE
        if not t:
            return params.GRIPPER["grip_force_max_n"]
        return float(np.interp(slide, [r["slide_m"] for r in t], [r["forces"][-1] for r in t]))

    def move_to(self, pct, v_r=None, a_r=None):
        vmax, amax = params.GRIPPER["motion"]["max"]
        x = _clip(float(pct), -100.0, self.pct_max_open)
        v = (self.vel_r if v_r is None else min(abs(v_r), vmax)) * params.GRIPPER["pct_per_rad"]
        a = (self.accel_r if a_r is None else min(abs(a_r), amax)) * params.GRIPPER["pct_per_rad"]
        if not self.profile.active:
            self.profile.hold(self.slide_to_pct(float(self.d.qpos[self.qa])))
        self.profile.go(x, v, a)
        return dict(pct=x, v_r=v / params.GRIPPER["pct_per_rad"], a_r=a / params.GRIPPER["pct_per_rad"])

    def move_by(self, delta_pct, v_r=None, a_r=None):
        """Manufacturer: adds delta to the measured position pos_pct."""
        return self.move_to(self.slide_to_pct(float(self.d.qpos[self.qa])) + float(delta_pct), v_r, a_r)

    def stop(self):
        self.profile.hold(self.slide_to_pct(float(self.d.qpos[self.qa])))

    def is_moving(self):
        return self.profile.active

    def step(self, dt):
        self.profile.step(dt)
        target = self.pct_to_slide(self.profile.x)
        q = float(self.d.qpos[self.qa])
        cap = (
            self._cap_for(q) if target < q - 1e-4 else GRIP_SLIDE_FORCE_MAX
        )  # closing: limited to the desired grip force; opening: full output
        self.m.actuator_forcerange[self.a] = [-cap, cap]
        spring = FINGER_SPRING_N_PER_M * min(
            max(target, GRIP_CTRL[0]), SLIDE_OPEN
        )  # spring feed-forward (from the target position only; unchanged while holding an object)
        self.d.ctrl[self.a] = min(max(target + spring / self.kp, GRIP_CTRL[0]), GRIP_CTRL[1] + 0.005)
        frc = float(self.d.actuator_force[self.a])
        effort = 100.0 * frc / GRIP_SLIDE_FORCE_MAX  # servo effort percentage: full scale = maximum grip force
        vel_raw = (
            float(self.d.qvel[self.va])
            * APERTURE_PER_SLIDE
            / params.GRIPPER["aperture_per_pct"]
            / params.GRIPPER["pct_per_rad"]
        )
        self._vel += (
            dt / (VEL_TAU + dt) * (vel_raw - self._vel)
        )  # the servo reports an averaged velocity; while holding an object the slide jitters slightly by ±0.2 rad/s
        vel_rad = self._vel
        stalled = abs(vel_rad) < params.GRIPPER["stall_min_vel"]
        over = abs(effort) > params.GRIPPER["stall_max_effort"]
        t = float(self.d.time)
        if stalled and over:
            if self._over_since is None:
                self._over_since = t
        else:
            self._over_since = None
        overload = self._over_since is not None and t - self._over_since > params.GRIPPER["stall_max_time"]
        if self.overload_sentry and overload and t - self._sentry_t >= SENTRY_PERIOD:
            self._sentry_t = t
            if effort < 0:  # back off only when closing (manufacturer: Only backoff in open direction)
                # The manufacturer backs off 2 percentage points from the measured position: the real fingers are spring steel and the
                # servo has closed further than the fingertips, so a small back-off only relaxes a little bending. This model's fingers
                # are rigid (the servo stops turning once the fingertips touch), so copying that would release at once; backing off from
                # the current target instead has the same effect: loosening bit by bit until the effort is below the threshold
                self.profile.hold(self.profile.x)
                self.profile.go(self.profile.x + params.GRIPPER["stall_backoff"], 1e3, 1e5)
                self.status["backoffs"] += 1
        pos_pct = self.slide_to_pct(float(self.d.qpos[self.qa]))
        self.status.update(
            pos_pct=pos_pct,
            vel=vel_rad,
            effort=effort,
            stall_overload=overload,
            force_n=-frc * GRIP_FORCE_PER_SLIDE_N,
            gripper_conversion=dict(
                aperture_m=params.gripper_pct_to_aperture(pos_pct),
                finger_rad=params.gripper_pct_to_aperture(pos_pct) / 2 / params.GRIPPER["finger_length_m"],
            ),
        )


class EndOfArm:
    """tool eoa_wrist_dw3_tool_sg3: wrist_yaw, wrist_pitch, wrist_roll, stretch_gripper. Executed immediately."""

    def __init__(self, robot):
        self.joints = dict(
            wrist_yaw=DynamixelJoint(robot, "wrist_yaw", params.DXL["wrist_yaw"]),
            wrist_pitch=DynamixelJoint(robot, "wrist_pitch", params.DXL["wrist_pitch"]),
            wrist_roll=DynamixelJoint(robot, "wrist_roll", params.DXL["wrist_roll"]),
            stretch_gripper=StretchGripper(robot),
        )

    def get_joint(self, name):
        return self.joints[name]

    def move_to(self, joint, x_r, v_r=None, a_r=None):
        return self.joints[joint].move_to(x_r, v_r, a_r)

    def move_by(self, joint, x_r, v_r=None, a_r=None):
        return self.joints[joint].move_by(x_r, v_r, a_r)

    def pose(self, joint, p, v_r=None, a_r=None):
        j = self.joints[joint]
        return j.move_to(j.poses[p], v_r, a_r)

    def stow(self):
        self.move_to("wrist_yaw", STOW_WRIST_YAW)  # manufacturer stow: wrist_yaw 3.4, pitch 0, roll 0, gripper 0
        self.move_to("wrist_pitch", 0.0)
        self.move_to("wrist_roll", 0.0)
        self.move_to("stretch_gripper", 0.0)

    def step(self, dt):
        for j in self.joints.values():
            j.step(dt)


class Head:
    def __init__(self, robot):
        self.joints = dict(
            head_pan=DynamixelJoint(robot, "head_pan", params.DXL["head_pan"]),
            head_tilt=DynamixelJoint(robot, "head_tilt", params.DXL["head_tilt"]),
        )
        self.poses = dict(
            ahead=(0.0, 0.0),
            back=(-math.pi, 0.0),
            tool=(-math.pi / 2, -0.8),
            wheels=(0.0, -math.pi / 2),
            left=(math.pi / 2, 0.0),
            up=(0.0, 0.3),
        )

    def get_joint(self, name):
        return self.joints[name]

    def move_to(self, joint, x_r, v_r=None, a_r=None):
        return self.joints[joint].move_to(x_r, v_r, a_r)

    def move_by(self, joint, x_r, v_r=None, a_r=None):
        return self.joints[joint].move_by(x_r, v_r, a_r)

    def pose(self, p, v_r=None, a_r=None):
        pan, tilt = self.poses[p]
        self.move_to("head_pan", pan, v_r, a_r)
        self.move_to("head_tilt", tilt, v_r, a_r)

    def step(self, dt):
        for j in self.joints.values():
            j.step(dt)


class StretchBody:
    """Simulated version of stretch_body.robot.Robot."""

    def __init__(self, model, data, prefix=""):
        self.m, self.d, self.prefix = model, data, prefix
        self.n = _Model(model, data, prefix)
        self.base_body = model.body(prefix + "base").id
        self.free_dof = int(model.jnt_dofadr[model.joint(prefix + "base_free").id])
        lift_ff = LIFT_FEEDFORWARD_N
        arm_q = [self.n.jq(j) for j in ARM_JOINTS]
        arm_v = [self.n.jv(j) for j in ARM_JOINTS]
        lift_q, lift_v = self.n.jq("joint_lift"), self.n.jv("joint_lift")
        la, aa = self.n.act("lift"), self.n.act("arm")
        self.lift = PrismaticJoint(
            self,
            "lift",
            params.LIFT,
            la,
            lambda: float(data.qpos[lift_q]),
            lambda: float(data.qvel[lift_v]),
            float(model.actuator_gainprm[la, 0]),
            -float(model.actuator_biasprm[la, 2]),
            lift_ff,
        )
        self.arm = PrismaticJoint(
            self,
            "arm",
            params.ARM,
            aa,
            lambda: float(sum(data.qpos[i] for i in arm_q)),
            lambda: float(sum(data.qvel[i] for i in arm_v)),
            float(model.actuator_gainprm[aa, 0]),
            -float(model.actuator_biasprm[aa, 2]),
            0.0,
        )
        self.base = Base(self)
        self.end_of_arm = EndOfArm(self)
        self.head = Head(self)
        self.runstop = False

    def fast_motion_allowed(self):
        s = params.BASE["sentry"]
        return (
            self.lift.status["pos"] <= s["max_lift_height_m"]
            and self.arm.status["pos"] <= s["max_arm_extension_m"]
            and self.end_of_arm.joints["wrist_yaw"].status["pos"] >= s["min_wrist_yaw_rad"]
        )

    def push_command(self):
        if self.runstop:
            return
        self.base.push_command()
        self.lift.push_command()
        self.arm.push_command()

    def stop(self):
        self.base.stop()
        self.lift.stop()
        self.arm.stop()
        for j in list(self.end_of_arm.joints.values()) + list(self.head.joints.values()):
            j.stop()

    def set_sentry(self, name, on):
        """The switches in the manufacturer parameter robot_sentry (configured in robot_params in stretch_body). Supported:
        'stretch_gripper_overload' (gripper overload protection; on by default for the manufacturer, off by default in this project, see
        params.GRIPPER), 'base_max_velocity' (base speed limit when not stowed, on by default for the manufacturer)."""
        if name == "stretch_gripper_overload":
            self.end_of_arm.joints["stretch_gripper"].overload_sentry = bool(on)
        elif name == "base_max_velocity":
            self.base.sentry_enabled = bool(on)
        else:
            raise ValueError(f"unknown sentry: {name!r} (available: stretch_gripper_overload, base_max_velocity)")

    def set_runstop(self, on=True):
        """Emergency stop: base, lift and telescoping arm stop (manufacturer: the button on top of the head)."""
        self.runstop = bool(on)
        if on:
            self.base.stop()
            self.lift.stop()
            self.arm.stop()

    def stow(self):
        """The manufacturer's stow: telescoping arm 0, lift 0.23, wrist yaw 3.4 (3.45 in this model), the rest 0."""
        self.arm.move_to(0.0)
        self.lift.move_to(0.23)
        self.push_command()
        self.end_of_arm.stow()
        self.head.pose("ahead")

    def is_moving(self):
        return (
            self.base.is_moving()
            or self.lift.is_moving()
            or self.arm.is_moving()
            or any(j.is_moving() for j in self.end_of_arm.joints.values())
            or any(j.is_moving() for j in self.head.joints.values())
        )

    def step(self):
        dt = self.m.opt.timestep
        self.base.step(dt)
        self.lift.step(dt)
        self.arm.step(dt)
        self.end_of_arm.step(dt)
        self.head.step(dt)
