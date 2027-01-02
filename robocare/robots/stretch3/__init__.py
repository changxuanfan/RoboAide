"""Hello Robot Stretch 3: the patched whole-robot model, the manufacturer interface (stretch_body semantics) and the common interface
shared by the four robots.

    from robocare.robots import stretch3
    spec = stretch3.build()                         # MjSpec, root body base (free joint base_free), can be attached into a scene directly
    drv = stretch3.Driver(model, data, prefix="robot/")
    drv.native                                      # manufacturer interface: drv.native.lift.move_to(0.8); drv.native.push_command() ...
    drv.base_velocity(0.2, 0.0, 0.0, 2.0)           # common interface, every command returns dict(status, reason, applied)
    every simulation step: drv.step(); mujoco.mj_step(model, data)

Groups of the common interface: torso = [joint_lift]; arm_right = [joint_arm, joint_wrist_yaw, joint_wrist_pitch, joint_wrist_roll]
(the telescoping arm extends to the robot's right); head = [joint_head_pan, joint_head_tilt]; hand_right = [joint_gripper] (opening
between the inner faces of the two pads, metres). This robot has no arm_left or hand_left.
status: accepted / clipped (out of range, clipped to the limit; applied holds the values used) / unsupported (this robot has no such
degree of freedom) / rejected (the degree of freedom exists but the robot cannot do it in its current state: fallen, emergency stop
pressed; reason says why). Malformed input (non-finite numbers, negative duration, wrong count, unknown group or side, wrong joint
name) raises ValueError.
"""

import copy
import math

import mujoco
import numpy as np

from robocare.robots.validation import number, vector

from . import params
from .native import MODEL_MAX_APERTURE, StretchBody
from .patch import ARM_JOINTS, build

NAME = "stretch3"
GROUPS = dict(
    torso=["joint_lift"],
    arm_right=["joint_arm", "joint_wrist_yaw", "joint_wrist_pitch", "joint_wrist_roll"],
    head=["joint_head_pan", "joint_head_tilt"],
    hand_right=["joint_gripper"],
)
ALL_GROUPS = ("arm_left", "arm_right", "torso", "head", "hand_left", "hand_right")
SIDES = ("right",)
SMOOTH_S = 0.05  # length of the moving average of the force readings in state() (s)
STOW = dict(
    joint_lift=0.23,
    joint_arm=0.0,
    joint_wrist_yaw=3.45,
    joint_wrist_pitch=0.0,
    joint_wrist_roll=0.0,
    joint_head_pan=0.0,
    joint_head_tilt=0.0,
)

__all__ = ["build", "Driver", "NAME", "GROUPS", "place"]


def _result(status, reason="", **applied):
    return dict(status=status, reason=reason, applied=applied)


def joint_targets(group, positions):
    """Accept either a full vector or an explicit subset of the group's joints."""
    names = GROUPS[group]
    if isinstance(positions, dict):
        if not positions or positions.keys() - set(names):
            raise ValueError(f"{group} expects a nonempty subset of {names}")
        return {k: number(k, x) for k, x in positions.items()}
    return dict(zip(names, vector(f"{group} positions", positions, len(names)), strict=True))


def place(model, data, prefix="", pose=None, stow=True, gripper_pct=0.0):
    """Places the robot directly (for initialisation, like pushing the robot there before switching it on): pose = (x, y, heading in
    radians); with stow=True the joints go to the manufacturer's stowed posture and the gripper to gripper_pct. Does not advance the
    simulation."""
    m, d = model, data
    j = m.joint(prefix + "base_free").id
    a = m.jnt_qposadr[j]
    if pose is not None:
        d.qpos[a : a + 3] = [pose[0], pose[1], 0.0]
        d.qpos[a + 3 : a + 7] = [math.cos(pose[2] / 2), 0, 0, math.sin(pose[2] / 2)]
    d.qvel[m.jnt_dofadr[j] : m.jnt_dofadr[j] + 6] = 0
    if stow:
        for name, value in STOW.items():
            if name == "joint_arm":
                for n in ARM_JOINTS:
                    d.qpos[m.jnt_qposadr[m.joint(prefix + n).id]] = value / 4
            else:
                d.qpos[m.jnt_qposadr[m.joint(prefix + name).id]] = value
        from .native import (
            StretchGripper,  # gripper: angle of both fingers = 10 × slide (equality constraint in the model)
        )

        slide = StretchGripper.pct_to_slide(max(0.0, gripper_pct))
        d.qpos[m.jnt_qposadr[m.joint(prefix + "joint_gripper_slide").id]] = slide
        for f in ("joint_gripper_finger_left_open", "joint_gripper_finger_right_open"):
            d.qpos[m.jnt_qposadr[m.joint(prefix + f).id]] = 10 * slide
    mujoco.mj_forward(m, d)


class Driver:
    """The common interface, a thin wrapper around the manufacturer interface (self.native, stretch_body semantics)."""

    def __init__(self, model, data, prefix=""):
        self.m, self.d, self.prefix = model, data, prefix
        self.native = StretchBody(model, data, prefix)
        self.command_owners = {}
        self._vel_until = None
        self._ee = model.body(prefix + "link_grasp_center").id
        self._jq = {
            n: int(model.jnt_qposadr[model.joint(prefix + n).id])
            for n in [
                "joint_left_wheel",
                "joint_right_wheel",
                "joint_lift",
                "joint_wrist_yaw",
                "joint_wrist_pitch",
                "joint_wrist_roll",
                "joint_head_pan",
                "joint_head_tilt",
                "joint_gripper_slide",
            ]
            + ARM_JOINTS
        }
        self._jv = {n: int(model.jnt_dofadr[model.joint(prefix + n).id]) for n in self._jq}

    # ------------------------------------------------------------------ every simulation step
    def step(self):
        self._sample()
        if self._vel_until is not None and self.d.time >= self._vel_until - 1e-9:
            # Braking must leave a separately queued SDK command for its own push.
            base = self.native.base
            pending = base._pending
            base.set_velocity(0.0, 0.0)
            base.push_command()
            base._pending = pending
            self._vel_until = None
        self.native.step()

    # ------------------------------------------------------------------ capability card
    def capabilities(self):
        robot, gripper = params.specs()
        out = copy.deepcopy(robot)
        out.pop("model_gap", None)
        out["gripper"] = copy.deepcopy(gripper)
        out["name"] = NAME
        out["groups"] = {g: list(GROUPS.get(g, [])) for g in ALL_GROUPS}
        out["drive"] = "differential"
        out["sides"] = list(SIDES)
        out["cameras_detail"] = copy.deepcopy(params.CAMERAS)
        out["model"] = dict(
            mass_kg=float(self.m.body_subtreemass[self.native.base_body]),
            max_aperture_m=round(MODEL_MAX_APERTURE, 4),
            gripper_pct_max_open=round(self.native.end_of_arm.joints["stretch_gripper"].pct_max_open, 1),
            force_max_n=dict(
                lift=params.LIFT["force_max_n"], arm=params.ARM["force_max_n"], wheel=params.BASE["wheel_force_max_n"]
            ),
            torque_max_nm={k: v["torque_max_nm"] for k, v in params.DXL.items()},
        )
        return out

    # ------------------------------------------------------------------ state
    def _force_readings(self, st):
        """The force readings in state (joint torques, grip force, effort percentages), flattened to {key: value}."""
        out = {("joints", k, "tau"): v["tau"] for k, v in st["joints"].items()}
        out[("grippers", "right", "force_n")] = st["grippers"]["right"]["force_n"]
        out[("grippers", "right", "effort_pct")] = st["grippers"]["right"]["effort_pct"]
        for k, v in st["effort_pct"].items():
            out[("effort_pct", k)] = v
        return out

    def _sample(self):
        """Records the force readings every simulation step, keeping the last 50 ms (SMOOTH_S)."""
        import collections

        if not hasattr(self, "_hist"):
            self._hist = collections.deque(maxlen=max(1, int(round(SMOOTH_S / self.m.opt.timestep))))
        self._hist.append(self._force_raw())

    def _force_raw(self):
        """_force_readings(_state_raw()) without the rest of the state: the same keys in the same order, the same values."""
        d, n = self.d, self.native
        af = d.actuator_force
        b = n.base.status
        g = n.end_of_arm.joints["stretch_gripper"]
        fn = g.status.get("force_n", 0.0)
        out = {
            ("joints", "joint_left_wheel", "tau"): float(af[n.base.act["left"]]),
            ("joints", "joint_right_wheel", "tau"): float(af[n.base.act["right"]]),
            ("joints", "joint_lift", "tau"): float(n.lift.status["force"]),
            ("joints", "joint_arm", "tau"): float(n.arm.status["force"]),
        }
        for key in ("wrist_yaw", "wrist_pitch", "wrist_roll"):
            out[("joints", "joint_" + key, "tau")] = float(af[n.end_of_arm.joints[key].a])
        for key in ("head_pan", "head_tilt"):
            out[("joints", "joint_" + key, "tau")] = float(af[n.head.joints[key].a])
        out[("joints", "joint_gripper", "tau")] = float(fn)
        out[("grippers", "right", "force_n")] = fn
        out[("grippers", "right", "effort_pct")] = g.status["effort"]
        out[("effort_pct", "lift")] = n.lift.status["effort_pct"]
        out[("effort_pct", "arm")] = n.arm.status["effort_pct"]
        out[("effort_pct", "left_wheel")] = b["left_wheel"].get("effort_pct", 0.0)
        out[("effort_pct", "right_wheel")] = b["right_wheel"].get("effort_pct", 0.0)
        return out

    def state(self):
        """Force readings (joint torque tau, grip force force_n, effort percentages) are given as 50 ms moving averages, the raw values
        in *_raw fields at the same level. Reason: when the wheels keep slipping (pushing against something immovable), the per-step
        contact forces have spikes of several times the static load - a property of the engine's soft contact model - so force readings
        need an average over at least 50 ms."""
        st = self._state_raw()
        raw = self._force_readings(st)
        n = max(1, int(round(SMOOTH_S / self.m.opt.timestep)))
        # the value recorded at the start of each step is the one after the previous step; with the current one, exactly the last
        # n steps
        hist = list(getattr(self, "_hist", []))[-(n - 1) :] if n > 1 else []
        hist = hist + [raw]
        for key, value in raw.items():
            mean = float(np.mean([h.get(key, value) for h in hist]))
            node = st
            for k in key[:-1]:
                node = node[k]
            node[key[-1] + "_raw"] = value
            node[key[-1]] = mean
        st["smoothing_s"] = SMOOTH_S
        return st

    def _state_raw(self):
        d, n = self.d, self.native
        b = n.base.status
        body = n.base_body
        joints = {}

        def put(name, q, qd, tau):
            joints[name] = dict(q=float(q), qd=float(qd), tau=float(tau))

        for side in ("left", "right"):
            jn = f"joint_{side}_wheel"
            put(jn, d.qpos[self._jq[jn]], d.qvel[self._jv[jn]], d.actuator_force[n.base.act[side]])
        put("joint_lift", n.lift.status["pos"], n.lift.status["vel"], n.lift.status["force"])
        put("joint_arm", n.arm.status["pos"], n.arm.status["vel"], n.arm.status["force"])
        for key, jn in (
            ("wrist_yaw", "joint_wrist_yaw"),
            ("wrist_pitch", "joint_wrist_pitch"),
            ("wrist_roll", "joint_wrist_roll"),
        ):
            j = n.end_of_arm.joints[key]
            put(jn, d.qpos[self._jq[jn]], d.qvel[self._jv[jn]], d.actuator_force[j.a])
        for key in ("head_pan", "head_tilt"):
            j = n.head.joints[key]
            jn = "joint_" + key
            put(jn, d.qpos[self._jq[jn]], d.qvel[self._jv[jn]], d.actuator_force[j.a])
        g = n.end_of_arm.joints["stretch_gripper"]
        from .native import APERTURE_PER_SLIDE, SLIDE_TOUCH

        slide = float(d.qpos[self._jq["joint_gripper_slide"]])
        opening = max(0.0, (slide - SLIDE_TOUCH) * APERTURE_PER_SLIDE)
        put(
            "joint_gripper",
            opening,
            d.qvel[self._jv["joint_gripper_slide"]] * APERTURE_PER_SLIDE,
            g.status.get("force_n", 0.0),
        )
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, d.xmat[self._ee])
        bq = np.zeros(4)
        mujoco.mju_mat2Quat(bq, d.xmat[body])
        return dict(
            time=float(d.time),
            base=dict(
                pos=[float(x) for x in d.xpos[body]],
                yaw=b["theta"],
                quat=[float(x) for x in bq],
                vel=[b["x_vel"], b["y_vel"]],
                wz=b["theta_vel"],
                guarded_event=b["guarded_event"],
            ),
            joints=joints,
            grippers=dict(
                right=dict(
                    opening_m=opening,
                    force_n=g.status.get("force_n", 0.0),
                    pct=g.status["pos_pct"],
                    effort_pct=g.status["effort"],
                    stall_overload=g.status["stall_overload"],
                    force_limit_n=g.force_limit_n,
                    overload_sentry=dict(
                        enabled=bool(g.overload_sentry),
                        project_default=params.GRIPPER["overload_sentry"],
                        vendor_default=params.GRIPPER["overload_sentry_vendor_default"],
                        sustained_force_n=round(
                            params.GRIPPER["grip_force_max_n"] * params.GRIPPER["stall_max_effort"] / 100.0, 1
                        ),
                    ),
                )
            ),
            ee=dict(right=dict(pos=[float(x) for x in d.xpos[self._ee]], quat=[float(x) for x in quat])),
            contact_guard=dict(
                lift=n.lift.status["guarded_event"], arm=n.arm.status["guarded_event"], base=b["guarded_event"]
            ),
            effort_pct=dict(
                lift=n.lift.status["effort_pct"],
                arm=n.arm.status["effort_pct"],
                left_wheel=b["left_wheel"].get("effort_pct", 0.0),
                right_wheel=b["right_wheel"].get("effort_pct", 0.0),
            ),
        )

    # ------------------------------------------------------------------ base
    def base_velocity(self, vx, vy, wz, duration):
        vx, vy, wz = number("vx", vx), number("vy", vy), number("wz", wz)
        duration = number("duration", duration)
        if duration < 0:
            raise ValueError(f"duration must not be negative, got {duration}")
        why = self._cannot(("base",))
        if why:
            return _result("rejected", why, vx=vx, vy=vy, wz=wz, duration=duration)
        reasons = []
        if vy != 0.0:
            reasons.append(f"a differential-drive base cannot move sideways, vy={vy} executed as 0")
        got = self.native.base.set_velocity(vx, wz)
        self.native.base.push_command()
        half = params.BASE["wheel_separation_m"] / 2
        avx, awz = (got["v_left"] + got["v_right"]) / 2, (got["v_right"] - got["v_left"]) / (2 * half)
        if got["clipped"]:
            reasons.append(
                f"wheel speed exceeds the manufacturer limit {params.BASE['motion']['max'][0]} m/s (each wheel clipped separately, as stretch_body set_velocity does)"
            )
        self.command_owners["base"] = None
        self._vel_until = self.d.time + duration
        status = "clipped" if reasons else "accepted"
        return _result(status, "; ".join(reasons), vx=avx, vy=0.0, wz=awz, duration=duration, accel=got["a"])

    # ------------------------------------------------------------------ joints
    @staticmethod
    def _speed_for(delta, duration, vmax, amax):
        """Cruise speed of a trapezoidal profile (acceleration amax) that covers delta in duration; None if impossible."""
        d = abs(delta)
        if d == 0:
            return 0.0
        disc = (amax * duration) ** 2 - 4 * amax * d
        if disc < 0:
            return None
        v = (amax * duration - math.sqrt(disc)) / 2
        return v if v <= vmax + 1e-12 else None

    def joints(self, group, positions, duration):
        if group not in ALL_GROUPS:
            raise ValueError(f"unknown group {group!r}; available groups: {', '.join(ALL_GROUPS)}")
        if group not in GROUPS:
            return _result(
                "unsupported",
                f"Stretch 3 has no {group} (only one telescoping arm and one gripper, on the robot's right)",
                group=group,
            )
        targets = joint_targets(group, positions)
        if duration is not None and number("duration", duration) < 0:
            raise ValueError(f"duration must not be negative, got {duration}")
        why = self._cannot(("lift", "arm") if group in ("torso", "arm_right") else ())
        if why:
            return _result("rejected", why, group=group)
        n = self.native
        st = self.state()["joints"]
        reasons, applied = [], {}
        plan = {}
        for name, x in targets.items():
            x = float(x)
            if name == "joint_lift":
                lo, hi = n.lift.get_soft_motion_limits()
                vmax, amax = params.LIFT["motion"]["max"]
                v0, a0 = n.lift.vel_m, n.lift.accel_m
            elif name == "joint_arm":
                lo, hi = n.arm.get_soft_motion_limits()
                vmax, amax = params.ARM["motion"]["max"]
                v0, a0 = n.arm.vel_m, n.arm.accel_m
            elif name == "joint_gripper":
                lo, hi = 0.0, MODEL_MAX_APERTURE
                g = n.end_of_arm.joints["stretch_gripper"]
                k = params.GRIPPER["pct_per_rad"] * params.GRIPPER["aperture_per_pct"]
                vmax, amax = params.GRIPPER["motion"]["max"][0] * k, params.GRIPPER["motion"]["max"][1] * k
                v0, a0 = g.vel_r * k, g.accel_r * k
            else:
                key = name[len("joint_") :]
                lo, hi = params.DXL[key]["range_rad"]
                vmax, amax = params.DXL[key]["motion"]["max"]
                j = n.end_of_arm.joints.get(key) or n.head.joints.get(key)
                v0, a0 = j.vel_r, j.accel_r
            xc = min(max(x, lo), hi)
            if xc != x:
                reasons.append(f"{name} target {x:.4g} outside the range [{lo:.4g}, {hi:.4g}], clipped to {xc:.4g}")
            delta = xc - st[name]["q"]
            if duration is None or float(duration) == 0.0 or abs(delta) < 1e-6:
                v, a = v0, a0  # no duration (or already at the target): move with the current speed presets
            else:
                a = amax
                v = self._speed_for(delta, float(duration), vmax, amax)
                if v is None:
                    v = vmax
                    reasons.append(
                        f"{name} cannot cover in {float(duration):.3g} s the distance {abs(delta):.4g} (manufacturer speed limit {vmax:.3g}, acceleration limit {amax:.3g}); moving as fast as possible"
                    )
            plan[name] = (xc, v, a)
            applied[name] = xc
        for name, (x, v, a) in plan.items():
            if name == "joint_lift":
                n.lift.move_to(x, v_m=max(v, 1e-6), a_m=a)
            elif name == "joint_arm":
                n.arm.move_to(x, v_m=max(v, 1e-6), a_m=a)
            elif name == "joint_gripper":
                k = params.GRIPPER["pct_per_rad"] * params.GRIPPER["aperture_per_pct"]
                n.end_of_arm.move_to(
                    "stretch_gripper", params.gripper_aperture_to_pct(x), v_r=max(v, 1e-6) / k, a_r=a / k
                )
            else:
                key = name[len("joint_") :]
                (n.end_of_arm if key.startswith("wrist") else n.head).move_to(key, x, v_r=max(v, 1e-6), a_r=a)
        if "joint_lift" in targets:
            n.lift.push_command()
        if "joint_arm" in targets:
            n.arm.push_command()
        self.command_owners[group] = None
        return _result("clipped" if reasons else "accepted", "; ".join(reasons), positions=applied, duration=duration)

    # ------------------------------------------------------------------ gripper
    def gripper(self, side, opening_m, force_n):
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        if side not in SIDES:
            return _result("unsupported", "Stretch 3 has only one gripper, on the right (side='right')", side=side)
        opening_m = number("opening_m", opening_m)
        if force_n is not None:
            force_n = number("force_n", force_n)
        why = self._cannot(())
        if why:
            return _result("rejected", why, side=side)
        reasons = []
        opening = float(opening_m)
        hi = MODEL_MAX_APERTURE
        if opening < 0 or opening > hi:
            oc = min(max(opening, 0.0), hi)
            reasons.append(f"opening {opening:.4g} m outside [0, {hi:.4g}], clipped to {oc:.4g}")
            opening = oc
        g = self.native.end_of_arm.joints["stretch_gripper"]
        fmax = params.GRIPPER["grip_force_max_n"]
        if force_n is not None:
            f = float(force_n)
            if f < 0 or f > fmax:
                reasons.append(f"grip force {f:.4g} N outside the specified range [0, {fmax}], clipped to the limit")
            f = g.set_force_limit(f)
        else:
            f = g.force_limit_n
        # opening 0 = the manufacturer's 'close' (-100, closing past contact, grip force up to the output limit); otherwise converted to a percentage by GripperConversion
        pct = -100.0 if opening == 0.0 else params.gripper_aperture_to_pct(opening)
        g.move_to(pct)
        self.command_owners["hand_right"] = None
        # with the manufacturer's gripper overload protection (robot_sentry.stretch_gripper_overload) on: after 0.5 s of holding still it backs off until the output is below 20% of full scale
        sustained = min(f, fmax * params.GRIPPER["stall_max_effort"] / 100.0) if g.overload_sentry else f
        return _result(
            "clipped" if reasons else "accepted",
            "; ".join(reasons),
            side=side,
            opening_m=opening,
            force_n=f,
            pct=pct,
            sustained_force_n=sustained,
            overload_sentry=g.overload_sentry,
            note="force_n is converted to a servo output limit with the calibration table for the opening (grip_table.json); at some openings even full output does not reach it, see native.StretchGripper.max_force_at",
        )

    def group_controls(self, group):
        n = self.native
        if group == "base":
            return (n.base,)
        if group == "torso":
            return (n.lift,)
        if group == "head":
            return tuple(n.head.joints.values())
        if group == "hand_right":
            return (n.end_of_arm.joints["stretch_gripper"],)
        if group == "arm_right":
            return (n.arm, *(joint for name, joint in n.end_of_arm.joints.items() if name.startswith("wrist_")))
        raise ValueError(f"unknown group {group!r}")

    def hold_current(self, group):
        if group == "base":
            self._vel_until = None
        for control in self.group_controls(group):
            control.stop()

    def native_groups(self, component, method, args, *, batch=False):
        """Identify affected controllers before dispatch, including queued stepper commands."""
        n = self.native
        if method == "set_sentry":
            if args["name"] not in ("stretch_gripper_overload", "base_max_velocity"):
                raise ValueError("unknown sentry")
            return set()
        if method in ("is_moving", "enable_guarded_mode", "disable_guarded_mode"):
            return set()
        if method.startswith("set_soft_motion_limit_"):
            if args.get("limit_type", "user") != "user":
                raise ValueError("only user limits can be changed")
            return set()
        if component == "robot":
            if method == "stop":
                return {"base", *GROUPS}
            pending = {g for g in ("base", "arm_right", "torso") if self.group_controls(g)[0]._pending is not None}
            return pending | set(GROUPS) if method == "stow" else pending
        if component == "end_of_arm" and method == "stow":
            return {"hand_right", "arm_right"}
        if component in ("head", "end_of_arm"):
            joint = args["joint"]
            if joint not in getattr(n, component).joints:
                raise ValueError(f"unknown {component} joint {joint!r}")
            if joint == "stretch_gripper":
                return {"hand_right"}
            return {"head" if component == "head" else "arm_right"}
        # A queued command only takes ownership when push_command executes it.
        if not batch and method != "stop":
            return set()
        group = {"base": "base", "lift": "torso", "arm": "arm_right"}[component]
        return {group}

    def fallen(self):
        """A base tilt of more than 30° counts as fallen."""
        z = self.d.xmat[self.native.base_body].reshape(3, 3)[:, 2]
        return bool(z[2] < math.cos(math.radians(30)))

    def _cannot(self, stepper_parts):
        """Why the robot cannot do it in its current state (empty string if it can): fallen; emergency stop pressed (manufacturer: the
        emergency stop halts base, lift and telescoping arm; wrist, head and gripper keep working)."""
        if self.fallen():
            return "the robot has fallen (base tilted more than 30°)"
        if self.native.runstop and stepper_parts:
            return "emergency stop pressed: base, lift and telescoping arm do not move (manufacturer behaviour); release it with op=estop, pressed=false"
        return ""

    def busy(self):
        return self.native.is_moving() or self._vel_until is not None
